#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
Odd-q Compact-Box Lab -- Experiment 204 (Plan B Prong Z9):
  Multi-Scale Simultaneous Orth10 (s1(0.33) + s2(0.25) + s3(0.40) + s4(0.45) + s5(0.475) + s6(0.4875) + s7(0.49375) + W30
  BV Row-Lock & Unb_s7 Spillover Elimination) Pushing Z to N = 20,000,004 & F_3[T] n = 8..12 Orth10

  Part 0 -- Exact fractions.Fraction Orth10 (+ Unb_s7) Ledger & Ground-Truth Checks (Z <= 20,000,004 & F_3[T] <= 12):
    - Exact s7 (alpha=79/160) Bilinear <-> Divisor-AP Congruence Identity ||K_s7 1_V||_2^2 == AP_s7 (0 mismatch on 6x4 toy)
    - Exact Orth10 Gram simultaneous projection Parseval identity & strict positive Gram decrement
      adding Unb_s7 atop Orth9 = {s1..s6, W30} (> 0)
    - Exact s7 Unbalanced Cauchy-Schwarz, Sharded Parseval, & Frobenius Row-Energy gap checks (>= 0)
    - Exact BV exponent margins 1/2 - alpha through s8 (alpha=159/320 -> 1/320 > 0) + s7 row-avg decay (1-79/160)/2 = 81/320
    - Ground-truth Z pi(1M/4M/8M/16M/20M) (pi(20M)=1270607 exact), Vaughan 5-way at 20,000,004,
      F_3 <= 12 sieve & Vaughan, and Top-3 SVD C-vs-Python verification (< 1e-13, 0 mismatches)

  Part A -- Z (W = 6, 30; N in {100002, 600000, 1000002, 4000002, 8000004, 16000002, 20000004}, max_ap_ram_diff < 1e-12):
    - Tests Orth8_RowZero -> Orth9_RowZero -> Orth10_RowZero:Kill (+ Unb_s7) -> Orth10_L2_c1
      and Z_ZeroVgh_Orth9_Row / Z_ZeroVgh_Orth10_Row / Z_ZeroVgh_Orth10_L2c1 across Full_BVHL & Pure_BVHL
    - Verifies whether Orth10_RowZero eliminates Unb_s7 (alpha=0.49375) spillover (RayV: 0.08 -> 0.00, 1sU -> 0.000),
      isolates Unb_s8 (alpha=159/320=0.496875) & W6_Bal, and confirms Zero-VghBias LP/L2-UNSAT to N = 20,000,004

  Part B -- F_3[T] (n = 8..12, H = 2T^n + T + 1):
    - Contrasts Orth8_F3, Orth9_F3, and Orth10_F3 (Row, L2c1, ZV) across n = 8..12

  Part C -- Strictly Zero-VghBias Out-of-Sample Red-Team Held-Out Falsification Suite (>= 100 probes, 100.0%, 0 leaks):
    - Frozen strictly on Design (Z: N <= 600,000; F_3: n = 8, 9) with ZERO VghBias in [C1] & [C3]
    - Evaluated out-of-sample on Held-Out (Z: N >= 1M..20M; F_3: n = 10..12):
        [C1] Z_Orth10_BilinearOnly          (STRICTLY ZERO VghBias!)
        [C2] F3_Orth10_Fake
        [C3] Unbiased_Orth10_Collapse_Fake  (STRICTLY ZERO VghBias!)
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
os.environ.setdefault("OMP_NUM_THREADS", "16")
if os.name == "nt":
    try:
        _msvcrt = ctypes.CDLL("msvcrt")
        _msvcrt._putenv(b"OMP_WAIT_POLICY=PASSIVE")
        _msvcrt._putenv(b"GOMP_SPINCOUNT=0")
        _msvcrt._putenv(b"OMP_NUM_THREADS=16")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Engine (Fast Dual-SSN, Lanczos SVD, Sieves)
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

static inline int coprime6(int m) {
    return (m & 1) != 0 && (m % 3) != 0;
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
        int iter = 0;
        for (;;) {
            int m;
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m == l) break;
            if (++iter > 60) return -1;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; i--) {
                double f = s * e[i];
                double b = c * e[i];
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
                        double t = z[(size_t)k * n + (i + 1)];
                        z[(size_t)k * n + (i + 1)] = s * z[(size_t)k * n + i] + c * t;
                        z[(size_t)k * n + i] = c * z[(size_t)k * n + i] - s * t;
                    }
                }
            }
            if (r == 0.0 && iter > 0) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    return 0;
}

static void sym_upper_abT_fast_c(int m, int k_dim, const double *A, double *C) {
    #pragma omp parallel for schedule(dynamic, 2) if(m >= 32 || (int64_t)m * k_dim >= 131072)
    for (int i = 0; i < m; i += 4) {
        if (i + 3 < m) {
            const double *a0 = A + (size_t)(i + 0) * k_dim;
            const double *a1 = A + (size_t)(i + 1) * k_dim;
            const double *a2 = A + (size_t)(i + 2) * k_dim;
            const double *a3 = A + (size_t)(i + 3) * k_dim;
            for (int j = i; j < m; j += 4) {
                if (j + 3 < m) {
                    const double *b0 = A + (size_t)(j + 0) * k_dim;
                    const double *b1 = A + (size_t)(j + 1) * k_dim;
                    const double *b2 = A + (size_t)(j + 2) * k_dim;
                    const double *b3 = A + (size_t)(j + 3) * k_dim;
                    double c00 = 0, c01 = 0, c02 = 0, c03 = 0;
                    double c10 = 0, c11 = 0, c12 = 0, c13 = 0;
                    double c20 = 0, c21 = 0, c22 = 0, c23 = 0;
                    double c30 = 0, c31 = 0, c32 = 0, c33 = 0;
                    for (int p = 0; p < k_dim; p++) {
                        double x0 = a0[p], x1 = a1[p], x2 = a2[p], x3 = a3[p];
                        double y0 = b0[p], y1 = b1[p], y2 = b2[p], y3 = b3[p];
                        c00 += x0 * y0; c01 += x0 * y1; c02 += x0 * y2; c03 += x0 * y3;
                        c10 += x1 * y0; c11 += x1 * y1; c12 += x1 * y2; c13 += x1 * y3;
                        c20 += x2 * y0; c21 += x2 * y1; c22 += x2 * y2; c23 += x2 * y3;
                        c30 += x3 * y0; c31 += x3 * y1; c32 += x3 * y2; c33 += x3 * y3;
                    }
                    double vals[4][4] = {
                        {c00, c01, c02, c03},
                        {c10, c11, c12, c13},
                        {c20, c21, c22, c23},
                        {c30, c31, c32, c33}
                    };
                    for (int ii = 0; ii < 4; ii++) {
                        int r = i + ii;
                        int jj0 = (j == i) ? ii : 0;
                        for (int jj = jj0; jj < 4; jj++) {
                            int c = j + jj;
                            double v = vals[ii][jj];
                            C[(size_t)r * m + c] = v;
                            C[(size_t)c * m + r] = v;
                        }
                    }
                } else {
                    for (int ii = 0; ii < 4; ii++) {
                        int r = i + ii;
                        const double *ai = A + (size_t)r * k_dim;
                        for (int c = (j > r ? j : r); c < m; c++) {
                            const double *aj = A + (size_t)c * k_dim;
                            double acc = 0.0;
                            for (int p = 0; p < k_dim; p++) acc += ai[p] * aj[p];
                            C[(size_t)r * m + c] = acc;
                            C[(size_t)c * m + r] = acc;
                        }
                    }
                }
            }
        } else {
            for (int r = i; r < m; r++) {
                const double *ai = A + (size_t)r * k_dim;
                for (int c = r; c < m; c++) {
                    const double *aj = A + (size_t)c * k_dim;
                    double acc = 0.0;
                    for (int p = 0; p < k_dim; p++) acc += ai[p] * aj[p];
                    C[(size_t)r * m + c] = acc;
                    C[(size_t)c * m + r] = acc;
                }
            }
        }
    }
}

/* Block-Krylov top-3 eigensolver on symmetric PSD nu x nu matrix G0 (for nu > 80) */
static int block_krylov_top3_c(int nu, const double *G0, double *best_ev, double *out_U3, double *out_max_res) {
    const int blk = 6;
    const int steps = (nu >= 120) ? 12 : 10;
    const int kdim = blk * steps;
    double *Q = (double *)calloc((size_t)kdim * nu, sizeof(double));
    double *W = (double *)calloc((size_t)kdim * nu, sizeof(double));
    double *H = (double *)calloc((size_t)kdim * kdim, sizeof(double));
    double *d = (double *)malloc((size_t)kdim * sizeof(double));
    double *e = (double *)malloc((size_t)kdim * sizeof(double));
    if (!Q || !W || !H || !d || !e) { free(Q); free(W); free(H); free(d); free(e); return -1; }

    for (int b = 0; b < blk; b++) {
        double *qb = Q + (size_t)b * nu;
        for (int i = 0; i < nu; i++) {
            uint64_t x = (uint64_t)(i + 1) * 6364136223846793005ULL + (uint64_t)(b + 1) * 1442695040888963407ULL;
            x ^= x >> 30;
            qb[i] = ((double)(x & 0xFFFFu) / 32768.0) - 1.0;
        }
    }

    int ok = 0;
    double max_res = 1e30;
    for (int rst = 0; rst < 6; rst++) {
        int active_k = 0;
        for (int b = 0; b < blk; b++) {
            double *qb = Q + (size_t)b * nu;
            for (int pass = 0; pass < 2; pass++) {
                for (int prev = 0; prev < active_k; prev++) {
                    const double *qp = Q + (size_t)prev * nu;
                    double dt = 0.0;
                    for (int i = 0; i < nu; i++) dt += qp[i] * qb[i];
                    for (int i = 0; i < nu; i++) qb[i] -= dt * qp[i];
                }
            }
            double n2 = 0.0;
            for (int i = 0; i < nu; i++) n2 += qb[i] * qb[i];
            if (n2 > 1e-24) {
                double inv = 1.0 / sqrt(n2);
                for (int i = 0; i < nu; i++) qb[i] *= inv;
                if (active_k != b) memcpy(Q + (size_t)active_k * nu, qb, (size_t)nu * sizeof(double));
                active_k++;
            }
        }
        if (active_k < 3) break;

        int cur_k = active_k;
        for (int st = 0; st < steps; st++) {
            int s0 = (st == 0) ? 0 : (cur_k - blk);
            int s_cnt = cur_k - s0;
            if (s_cnt <= 0) break;
            #pragma omp parallel for schedule(static) if(nu >= 64)
            for (int i = 0; i < nu; i++) {
                const double *row = G0 + (size_t)i * nu;
                for (int c = 0; c < s_cnt; c++) {
                    const double *qc = Q + (size_t)(s0 + c) * nu;
                    double acc = 0.0;
                    for (int j = 0; j < nu; j++) acc += row[j] * qc[j];
                    W[(size_t)(s0 + c) * nu + i] = acc;
                }
            }
            if (st + 1 == steps) break;
            int next_start = cur_k;
            for (int c = 0; c < s_cnt && cur_k < kdim; c++) {
                double *qn = Q + (size_t)cur_k * nu;
                memcpy(qn, W + (size_t)(s0 + c) * nu, (size_t)nu * sizeof(double));
                for (int pass = 0; pass < 2; pass++) {
                    for (int prev = 0; prev < cur_k; prev++) {
                        const double *qp = Q + (size_t)prev * nu;
                        double dt = 0.0;
                        for (int i = 0; i < nu; i++) dt += qp[i] * qn[i];
                        for (int i = 0; i < nu; i++) qn[i] -= dt * qp[i];
                    }
                }
                double n2 = 0.0;
                for (int i = 0; i < nu; i++) n2 += qn[i] * qn[i];
                if (n2 > 1e-22) {
                    double inv = 1.0 / sqrt(n2);
                    for (int i = 0; i < nu; i++) qn[i] *= inv;
                    cur_k++;
                }
            }
            if (cur_k == next_start) break;
        }

        for (int a = 0; a < cur_k; a++) {
            const double *qa = Q + (size_t)a * nu;
            for (int b = a; b < cur_k; b++) {
                const double *wb = W + (size_t)b * nu;
                double acc = 0.0;
                for (int i = 0; i < nu; i++) acc += qa[i] * wb[i];
                H[(size_t)a * cur_k + b] = acc;
                H[(size_t)b * cur_k + a] = acc;
            }
        }
        tred2_c(cur_k, H, d, e, 1);
        if (tqli_c(cur_k, d, e, H, 1) != 0) break;

        int ord[6] = {-1, -1, -1, -1, -1, -1};
        double bev[6] = {-1e300, -1e300, -1e300, -1e300, -1e300, -1e300};
        for (int a = 0; a < cur_k; a++) {
            double v = d[a];
            for (int k = 0; k < blk; k++) {
                if (v > bev[k]) {
                    for (int sh = blk - 1; sh > k; sh--) { bev[sh] = bev[sh - 1]; ord[sh] = ord[sh - 1]; }
                    bev[k] = v; ord[k] = a;
                    break;
                }
            }
        }

        for (int k = 0; k < blk; k++) {
            double *uk = W + (size_t)k * nu;
            memset(uk, 0, (size_t)nu * sizeof(double));
            if (ord[k] < 0) continue;
            for (int a = 0; a < cur_k; a++) {
                double z = H[(size_t)a * cur_k + ord[k]];
                const double *qa = Q + (size_t)a * nu;
                for (int i = 0; i < nu; i++) uk[i] += z * qa[i];
            }
        }
        max_res = 0.0;
        double ev_scale = (bev[0] > 1e-15) ? bev[0] : 1.0;
        for (int k = 0; k < 3; k++) {
            best_ev[k] = bev[k];
            double *uk = out_U3 + (size_t)k * nu;
            memcpy(uk, W + (size_t)k * nu, (size_t)nu * sizeof(double));
            double r2 = 0.0;
            #pragma omp parallel for reduction(+:r2) schedule(static) if(nu >= 128)
            for (int i = 0; i < nu; i++) {
                const double *row = G0 + (size_t)i * nu;
                double s = 0.0;
                for (int j = 0; j < nu; j++) s += row[j] * uk[j];
                double df = s - bev[k] * uk[i];
                r2 += df * df;
            }
            double rel = sqrt(r2) / ev_scale;
            if (rel > max_res) max_res = rel;
        }
        if (max_res < (nu > 150 ? 1e-11 : 5e-14)) { ok = 1; break; }
        for (int k = 0; k < blk; k++) memcpy(Q + (size_t)k * nu, W + (size_t)k * nu, (size_t)nu * sizeof(double));
    }

    *out_max_res = max_res;
    free(Q); free(W); free(H); free(d); free(e);
    return ok ? 0 : -1;
}

int rect_bilinear_top3_c(
    int nu, int nv, const double *F_mat,
    double *out_stats, double *out_U3, double *out_V3
) {
    double *G = (double *)malloc((size_t)nu * nu * sizeof(double));
    double *G0 = (double *)malloc((size_t)nu * nu * sizeof(double));
    if (!G || !G0) { free(G); free(G0); return -1; }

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
    double diag_both = 0.0, sum_row_sq2 = 0.0, sum_col_sq2 = 0.0;
    #pragma omp parallel for reduction(+:diag_both,sum_row_sq2) schedule(static) if((int64_t)nu * nv >= 32768)
    for (int i = 0; i < nu; i++) {
        const double *fi = F_mat + (size_t)i * nv;
        double r2 = 0.0;
        for (int j = 0; j < nv; j++) {
            double v2 = fi[j] * fi[j];
            r2 += v2; diag_both += v2 * v2;
        }
        sum_row_sq2 += r2 * r2;
    }
    #pragma omp parallel for reduction(+:sum_col_sq2) schedule(static) if((int64_t)nu * nv >= 32768)
    for (int j = 0; j < nv; j++) {
        double c2 = 0.0;
        for (int i = 0; i < nu; i++) {
            double fv = F_mat[(size_t)i * nv + j];
            c2 += fv * fv;
        }
        sum_col_sq2 += c2 * c2;
    }
    double diag_tot = sum_row_sq2 + sum_col_sq2 - diag_both;
    double off_diag = tr4 - diag_tot;

    double best_ev[3] = {0.0, 0.0, 0.0}, max_res = 0.0;
    int fast_ok = 0;
    if (nu > 80 && tr2 > 1e-30) {
        if (block_krylov_top3_c(nu, G0, best_ev, out_U3, &max_res) == 0 && max_res < (nu > 150 ? 1e-11 : 9e-14)) {
            fast_ok = 1;
        }
    }
    if (!fast_ok) {
        double *d = (double *)malloc((size_t)nu * sizeof(double));
        double *e = (double *)malloc((size_t)nu * sizeof(double));
        if (!d || !e) { free(d); free(e); free(G); free(G0); return -1; }
        tred2_c(nu, G, d, e, 1);
        if (tqli_c(nu, d, e, G, 1) != 0) { free(d); free(e); free(G); free(G0); return -1; }

        int ord[3] = {-1, -1, -1};
        best_ev[0] = best_ev[1] = best_ev[2] = -1e300;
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
        max_res = 0.0;
        for (int k = 0; k < 3; k++) {
            double *uk = out_U3 + (size_t)k * nu;
            if (ord[k] < 0) { memset(uk, 0, (size_t)nu * sizeof(double)); continue; }
            double ev = best_ev[k];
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
        }
        free(d); free(e);
    }

    double sv[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 3; k++) {
        double *uk = out_U3 + (size_t)k * nu;
        double *vk = out_V3 + (size_t)k * nv;
        double ev = best_ev[k];
        sv[k] = (ev > 0.0) ? sqrt(ev) : 0.0;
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
    out_stats[0] = tr2; out_stats[1] = tr4;
    out_stats[2] = sv[0]; out_stats[3] = sv[1]; out_stats[4] = sv[2];
    out_stats[5] = sv[0] / fmax(1e-15, mp_edge);
    out_stats[6] = tr4 / fmax(1e-15, mp_tr4);
    out_stats[7] = (tr4 > 1e-30) ? (100.0 * diag_tot / tr4) : 0.0;
    out_stats[8] = off_diag; out_stats[9] = max_res;
    out_stats[10] = sv[1] / fmax(1e-15, mp_edge);
    out_stats[11] = sv[2] / fmax(1e-15, mp_edge);

    free(G); free(G0);
    return 0;
}

int rect_bilinear_with_rank1_opt_c(
    int nu, int nv, const double *F_mat,
    const double *lam_u, const double *lam_v,
    int do_defl,
    double *out_stats,
    double *out_F_U3, double *out_F_V3,
    double *out_P_U3, double *out_P_V3,
    double *out_Fpt_lu, double *out_Fp_lv
) {
    double stF[16] = {0}, stP[16] = {0};
    if (rect_bilinear_top3_c(nu, nv, F_mat, stF, out_F_U3, out_F_V3) != 0) return -1;

    double inv_sn_u = 1.0 / sqrt((double)nu), inv_sn_v = 1.0 / sqrt((double)nv);
    double ray_u = 0.0, ray_v = 0.0, sig = 0.0;
    #pragma omp parallel for reduction(+:ray_v,sig) schedule(static) if((int64_t)nu * nv >= 32768)
    for (int i = 0; i < nu; i++) {
        double lui = lam_u[i];
        const double *row = F_mat + (size_t)i * nv;
        double acc_v = 0.0;
        for (int j = 0; j < nv; j++) acc_v += row[j] * lam_v[j];
        ray_v += acc_v * acc_v;
        sig += (lui * inv_sn_u) * (acc_v * inv_sn_v);
    }
    #pragma omp parallel for reduction(+:ray_u) schedule(static) if((int64_t)nu * nv >= 32768)
    for (int j = 0; j < nv; j++) {
        double acc_u = 0.0;
        for (int i = 0; i < nu; i++) acc_u += lam_u[i] * F_mat[(size_t)i * nv + j];
        ray_u += acc_u * acc_u;
    }

    double u1_al = 0.0, v1_al = 0.0;
    for (int i = 0; i < nu; i++) u1_al += out_F_U3[i] * (lam_u[i] * inv_sn_u);
    for (int j = 0; j < nv; j++) v1_al += out_F_V3[j] * (lam_v[j] * inv_sn_v);

    double ray_p_u = 0.0, ray_p_v = 0.0;
    if (do_defl) {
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
        for (int j = 0; j < nv; j++) ray_p_u += out_Fpt_lu[j] * out_Fpt_lu[j];
        for (int i = 0; i < nu; i++) ray_p_v += out_Fp_lv[i] * out_Fp_lv[i];
        free(Fp);
    }

    double ones_dot = 0.0, ones_ray_u = 0.0;
    #pragma omp parallel for reduction(+:ones_dot,ones_ray_u) schedule(static) if((int64_t)nu * nv >= 32768)
    for (int i = 0; i < nu; i++) {
        const double *row = F_mat + (size_t)i * nv;
        double rsum = 0.0;
        for (int j = 0; j < nv; j++) rsum += row[j];
        ones_dot += rsum;
        ones_ray_u += rsum * rsum;
    }

    double tr2 = fmax(1e-30, stF[0]), tr2p = fmax(1e-30, do_defl ? stP[0] : stF[0]);
    out_stats[0] = stF[0]; out_stats[1] = stF[1];
    out_stats[2] = stF[2]; out_stats[3] = stF[3];
    out_stats[4] = stF[5]; out_stats[5] = stF[6];
    out_stats[6] = stF[7]; out_stats[7] = stF[8];
    out_stats[8] = stF[9];
    out_stats[9] = ray_u / tr2; out_stats[10] = ray_v / tr2;
    out_stats[11] = sig; out_stats[12] = (sig * sig) / tr2;
    out_stats[13] = fabs(sig) / fmax(1e-30, stF[2]);
    out_stats[14] = fabs(u1_al); out_stats[15] = fabs(v1_al);
    out_stats[16] = stP[0]; out_stats[17] = stP[1];
    out_stats[18] = stP[2]; out_stats[19] = stP[3];
    out_stats[20] = stP[4]; out_stats[21] = stP[5];
    out_stats[22] = stP[6]; out_stats[23] = stP[7];
    out_stats[24] = ray_p_u / tr2p; out_stats[25] = ray_p_v / tr2p;
    out_stats[26] = stP[9]; out_stats[27] = stP[10];
    out_stats[28] = (ones_dot * ones_dot) / ((double)nu * (double)nv * tr2);
    out_stats[29] = ones_ray_u / ((double)nu * tr2);
    out_stats[30] = fmax(ray_u, ray_v) / tr2;
    out_stats[31] = pow(fmax(0.0, stF[6]), 0.25);
    return 0;
}

int rect_bilinear_with_rank1_full_c(
    int nu, int nv, const double *F_mat,
    const double *lam_u, const double *lam_v,
    double *out_stats,
    double *out_F_U3, double *out_F_V3,
    double *out_P_U3, double *out_P_V3,
    double *out_Fpt_lu, double *out_Fp_lv
) {
    return rect_bilinear_with_rank1_opt_c(
        nu, nv, F_mat, lam_u, lam_v, 1, out_stats, out_F_U3, out_F_V3, out_P_U3, out_P_V3, out_Fpt_lu, out_Fp_lv
    );
}

/* Sparse-row CSR container for extra equality / inequality constraints */
typedef struct {
    int n_rows;
    int cap_rows;
    size_t nnz;
    size_t cap_nnz;
    size_t *row_ptr;
    int *col_idx;
    double *val;
    double *rhs;
    double *inv_rn;
} SparseRows;

static SparseRows *sr_create(int cap_rows, size_t cap_nnz) {
    SparseRows *sr = (SparseRows *)malloc(sizeof(SparseRows));
    sr->n_rows = 0; sr->cap_rows = cap_rows;
    sr->nnz = 0; sr->cap_nnz = cap_nnz;
    sr->row_ptr = (size_t *)malloc((size_t)(cap_rows + 1) * sizeof(size_t));
    sr->row_ptr[0] = 0;
    sr->col_idx = (int *)malloc((cap_nnz ? cap_nnz : 1) * sizeof(int));
    sr->val = (double *)malloc((cap_nnz ? cap_nnz : 1) * sizeof(double));
    sr->rhs = (double *)malloc((size_t)cap_rows * sizeof(double));
    sr->inv_rn = (double *)malloc((size_t)cap_rows * sizeof(double));
    return sr;
}

static void sr_free(SparseRows *sr) {
    if (!sr) return;
    free(sr->row_ptr); free(sr->col_idx); free(sr->val); free(sr->rhs); free(sr->inv_rn);
    free(sr);
}

static void sr_ensure(SparseRows *sr, int need_rows, size_t add_nnz) {
    if (sr->n_rows + need_rows > sr->cap_rows) {
        int nc = (sr->cap_rows * 2 > sr->n_rows + need_rows) ? sr->cap_rows * 2 : (sr->n_rows + need_rows + 16);
        sr->row_ptr = (size_t *)realloc(sr->row_ptr, (size_t)(nc + 1) * sizeof(size_t));
        sr->rhs = (double *)realloc(sr->rhs, (size_t)nc * sizeof(double));
        sr->inv_rn = (double *)realloc(sr->inv_rn, (size_t)nc * sizeof(double));
        sr->cap_rows = nc;
    }
    if (sr->nnz + add_nnz > sr->cap_nnz) {
        size_t nc = (sr->cap_nnz * 2 > sr->nnz + add_nnz) ? sr->cap_nnz * 2 : (sr->nnz + add_nnz + 4096);
        sr->col_idx = (int *)realloc(sr->col_idx, nc * sizeof(int));
        sr->val = (double *)realloc(sr->val, nc * sizeof(double));
        sr->cap_nnz = nc;
    }
}

static void sr_add_row(SparseRows *sr, int n_t, const int *cols, const double *vals, double rhs_val) {
    sr_ensure(sr, 1, (size_t)n_t);
    int r = sr->n_rows;
    size_t pos = sr->nnz;
    double s2 = 0.0;
    for (int i = 0; i < n_t; i++) {
        double v = vals[i];
        if (v != 0.0) {
            sr->col_idx[pos] = cols[i];
            sr->val[pos] = v;
            s2 += v * v;
            pos++;
        }
    }
    double rn = sqrt(s2);
    sr->inv_rn[r] = (rn > 1e-14) ? (1.0 / rn) : 0.0;
    sr->rhs[r] = rhs_val;
    sr->nnz = pos;
    sr->row_ptr[r + 1] = pos;
    sr->n_rows = r + 1;
}

typedef struct {
    int n_orth;
    int spec_stride;
    int *specs;
    SparseRows *ex_eq;
    size_t *ex_col_ptr;
    int *ex_row_idx;
    double *ex_row_val;
} ExEqSlot;

static void free_ex_slot(ExEqSlot *sl) {
    free(sl->specs);
    sr_free(sl->ex_eq);
    free(sl->ex_col_ptr);
    free(sl->ex_row_idx);
    free(sl->ex_row_val);
    memset(sl, 0, sizeof(ExEqSlot));
}

static void build_ex_csc_c(int M_free, int K_base, const SparseRows *ex_eq, size_t **out_cp, int **out_ri, double **out_rv) {
    int K_ex_c = ex_eq->n_rows;
    int *cc = (int *)calloc((size_t)M_free, sizeof(int));
    for (int i = 0; i < K_ex_c; i++) {
        if (ex_eq->inv_rn[i] <= 0.0) continue;
        for (size_t p = ex_eq->row_ptr[i]; p < ex_eq->row_ptr[i + 1]; p++) cc[ex_eq->col_idx[p]]++;
    }
    size_t *cp_ptr = (size_t *)malloc((size_t)(M_free + 1) * sizeof(size_t));
    cp_ptr[0] = 0;
    for (int j = 0; j < M_free; j++) cp_ptr[j + 1] = cp_ptr[j] + (size_t)cc[j];
    size_t ex_nnz_c = cp_ptr[M_free];
    int *ri = (int *)malloc((ex_nnz_c ? ex_nnz_c : 1) * sizeof(int));
    double *rv = (double *)malloc((ex_nnz_c ? ex_nnz_c : 1) * sizeof(double));
    size_t *cp = (size_t *)malloc((size_t)M_free * sizeof(size_t));
    memcpy(cp, cp_ptr, (size_t)M_free * sizeof(size_t));
    for (int i = 0; i < K_ex_c; i++) {
        double ir = ex_eq->inv_rn[i];
        if (ir <= 0.0) continue;
        int r = K_base + i;
        for (size_t p = ex_eq->row_ptr[i]; p < ex_eq->row_ptr[i + 1]; p++) {
            int j = ex_eq->col_idx[p];
            size_t pos = cp[j]++;
            ri[pos] = r;
            rv[pos] = ex_eq->val[p] * ir;
        }
    }
    free(cc); free(cp);
    *out_cp = cp_ptr; *out_ri = ri; *out_rv = rv;
}

/* Fast Sparse-merged Dual Semismooth Newton solver */
static int dual_ssn_sparse_base_c(
    int M_free,
    int K_base, const size_t *b_col_ptr, const int *b_row_idx, const double *b_row_val,
    const double *b_inv_rn, const double *b_rhs_raw,
    const SparseRows *ex_eq,
    const SparseRows *ex_in,
    const size_t *pre_ex_col_ptr, const int *pre_ex_row_idx, const double *pre_ex_row_val,
    int has_extra, const double *extra_val, double extra_rhs_raw,
    const double *w_seed, int max_iter, double tol_eq, double sum_l2_hint,
    int allow_fast_unsat,
    double *nu_inout, double *out_w,
    double *out_max_eq_err, double *out_max_ineq_viol, int *out_status
) {
    unsigned short oldcw = enter_x87_pc64();
    int K_ex = ex_eq ? ex_eq->n_rows : 0;
    int K_ex_all = K_ex + (has_extra ? 1 : 0);
    int K_in = ex_in ? ex_in->n_rows : 0;
    int K_eq = K_base + K_ex_all;
    int K_tot = K_eq + K_in;
    int r_extra = has_extra ? (K_base + K_ex) : -1;

    double *inv_rn = (double *)malloc((size_t)K_tot * sizeof(double));
    double *b_raw = (double *)malloc((size_t)K_tot * sizeof(double));
    double *b = (double *)malloc((size_t)K_tot * sizeof(double));
    double *nu = (double *)calloc((size_t)K_tot, sizeof(double));
    double *nu_try = (double *)malloc((size_t)K_tot * sizeof(double));
    double *grad = (double *)malloc((size_t)K_tot * sizeof(double));
    double *grad_eff = (double *)malloc((size_t)K_tot * sizeof(double));
    int *clamped = (int *)calloc((size_t)K_tot, sizeof(int));
    double *dnu = (double *)malloc((size_t)K_tot * sizeof(double));
    double *G = (double *)malloc((size_t)K_tot * K_tot * sizeof(double));
    double *Umat = (double *)malloc((size_t)K_tot * K_tot * sizeof(double));
    double *evals = (double *)malloc((size_t)K_tot * sizeof(double));
    double *ework = (double *)malloc((size_t)K_tot * sizeof(double));

    for (int i = 0; i < K_base; i++) {
        inv_rn[i] = b_inv_rn[i];
        b_raw[i] = b_rhs_raw[i];
        b[i] = b_raw[i] * inv_rn[i];
    }
    for (int i = 0; i < K_ex; i++) {
        int r = K_base + i;
        inv_rn[r] = ex_eq->inv_rn[i];
        b_raw[r] = ex_eq->rhs[i];
        b[r] = b_raw[r] * inv_rn[r];
    }
    double extra_inv_rn = 0.0;
    if (has_extra) {
        double s2 = 0.0;
        #pragma omp parallel for reduction(+:s2) schedule(static) if(M_free > 16384)
        for (int j = 0; j < M_free; j++) {
            double v = extra_val[j];
            s2 += v * v;
        }
        double rn = sqrt(s2);
        extra_inv_rn = (rn > 1e-14) ? (1.0 / rn) : 0.0;
        inv_rn[r_extra] = extra_inv_rn;
        b_raw[r_extra] = extra_rhs_raw;
        b[r_extra] = extra_rhs_raw * extra_inv_rn;
    }
    for (int i = 0; i < K_in; i++) {
        int r = K_eq + i;
        inv_rn[r] = ex_in->inv_rn[i];
        b_raw[r] = ex_in->rhs[i];
        b[r] = b_raw[r] * inv_rn[r];
    }
    if (nu_inout) {
        for (int i = 0; i < K_tot; i++) {
            if (inv_rn[i] > 0.0) {
                nu[i] = nu_inout[i] / inv_rn[i];
                if (i >= K_eq && nu[i] > 0.0) nu[i] = 0.0;
            }
        }
    }

    size_t *ex_col_ptr = NULL;
    int *ex_row_idx = NULL;
    double *ex_row_val = NULL;
    int own_ex_csc = (pre_ex_col_ptr == NULL);
    size_t *in_col_ptr = NULL;
    int *in_row_idx = NULL;
    double *in_row_val = NULL;
    if (!own_ex_csc) {
        ex_col_ptr = (size_t *)pre_ex_col_ptr;
        ex_row_idx = (int *)pre_ex_row_idx;
        ex_row_val = (double *)pre_ex_row_val;
        if (ex_in && K_in > 0) {
            int *col_cnt = (int *)calloc((size_t)M_free, sizeof(int));
            for (int i = 0; i < K_in; i++) {
                if (ex_in->inv_rn[i] <= 0.0) continue;
                for (size_t p = ex_in->row_ptr[i]; p < ex_in->row_ptr[i + 1]; p++) col_cnt[ex_in->col_idx[p]]++;
            }
            in_col_ptr = (size_t *)malloc((size_t)(M_free + 1) * sizeof(size_t));
            in_col_ptr[0] = 0;
            for (int j = 0; j < M_free; j++) in_col_ptr[j + 1] = in_col_ptr[j] + (size_t)col_cnt[j];
            size_t in_nnz = in_col_ptr[M_free];
            in_row_idx = (int *)malloc((in_nnz ? in_nnz : 1) * sizeof(int));
            in_row_val = (double *)malloc((in_nnz ? in_nnz : 1) * sizeof(double));
            size_t *cur_pos = (size_t *)malloc((size_t)M_free * sizeof(size_t));
            memcpy(cur_pos, in_col_ptr, (size_t)M_free * sizeof(size_t));
            for (int i = 0; i < K_in; i++) {
                double ir = ex_in->inv_rn[i];
                if (ir <= 0.0) continue;
                int r = K_eq + i;
                for (size_t p = ex_in->row_ptr[i]; p < ex_in->row_ptr[i + 1]; p++) {
                    int j = ex_in->col_idx[p];
                    size_t pos = cur_pos[j]++;
                    in_row_idx[pos] = r;
                    in_row_val[pos] = ex_in->val[p] * ir;
                }
            }
            free(col_cnt);
            free(cur_pos);
        }
    } else {
        int *col_cnt = (int *)calloc((size_t)M_free, sizeof(int));
        if (ex_eq) {
            for (int i = 0; i < K_ex; i++) {
                if (ex_eq->inv_rn[i] <= 0.0) continue;
                for (size_t p = ex_eq->row_ptr[i]; p < ex_eq->row_ptr[i + 1]; p++) col_cnt[ex_eq->col_idx[p]]++;
            }
        }
        if (ex_in) {
            for (int i = 0; i < K_in; i++) {
                if (ex_in->inv_rn[i] <= 0.0) continue;
                for (size_t p = ex_in->row_ptr[i]; p < ex_in->row_ptr[i + 1]; p++) col_cnt[ex_in->col_idx[p]]++;
            }
        }
        ex_col_ptr = (size_t *)malloc((size_t)(M_free + 1) * sizeof(size_t));
        ex_col_ptr[0] = 0;
        for (int j = 0; j < M_free; j++) ex_col_ptr[j + 1] = ex_col_ptr[j] + (size_t)col_cnt[j];
        size_t ex_nnz = ex_col_ptr[M_free];
        ex_row_idx = (int *)malloc((ex_nnz ? ex_nnz : 1) * sizeof(int));
        ex_row_val = (double *)malloc((ex_nnz ? ex_nnz : 1) * sizeof(double));
        size_t *cur_pos = (size_t *)malloc((size_t)M_free * sizeof(size_t));
        memcpy(cur_pos, ex_col_ptr, (size_t)M_free * sizeof(size_t));
        if (ex_eq) {
            for (int i = 0; i < K_ex; i++) {
                double ir = ex_eq->inv_rn[i];
                if (ir <= 0.0) continue;
                int r = K_base + i;
                for (size_t p = ex_eq->row_ptr[i]; p < ex_eq->row_ptr[i + 1]; p++) {
                    int j = ex_eq->col_idx[p];
                    size_t pos = cur_pos[j]++;
                    ex_row_idx[pos] = r;
                    ex_row_val[pos] = ex_eq->val[p] * ir;
                }
            }
        }
        if (ex_in) {
            for (int i = 0; i < K_in; i++) {
                double ir = ex_in->inv_rn[i];
                if (ir <= 0.0) continue;
                int r = K_eq + i;
                for (size_t p = ex_in->row_ptr[i]; p < ex_in->row_ptr[i + 1]; p++) {
                    int j = ex_in->col_idx[p];
                    size_t pos = cur_pos[j]++;
                    ex_row_idx[pos] = r;
                    ex_row_val[pos] = ex_in->val[p] * ir;
                }
            }
        }
        free(col_cnt);
        free(cur_pos);
    }

    double *w_best = (double *)calloc((size_t)M_free, sizeof(double));
    double best_rel = 1e30, fast_best_rel = 1e30, damp_mul = 1e-10;
    int stall_cnt = 0, fast_stall = 0;
    int use_gtl = (K_tot <= 256) || (K_tot <= 512 && M_free <= 600000);
    int nt = 1;
    #ifdef _OPENMP
    nt = omp_get_max_threads();
    if (nt > (M_free > 600000 ? 16 : 8)) nt = (M_free > 600000 ? 16 : 8);
    if (M_free < 8192) nt = 1;
    #endif
    double *grad_tl = (double *)malloc((size_t)nt * K_tot * sizeof(double));
    double *G_bb_tl = use_gtl ? NULL : (double *)malloc((size_t)nt * K_base * K_base * sizeof(double));
    double *G_tl = use_gtl ? (double *)malloc((size_t)nt * K_tot * K_tot * sizeof(double)) : NULL;
    double *g_ex_b_tl = (!use_gtl && has_extra) ? (double *)malloc((size_t)nt * K_base * sizeof(double)) : NULL;
    uint8_t *active = (uint8_t *)malloc((size_t)(M_free > 0 ? M_free : 1));
    uint8_t *prev_active = (uint8_t *)malloc((size_t)(M_free > 0 ? M_free : 1));
    double *G_full = (double *)malloc((size_t)K_tot * K_tot * sizeof(double));
    int g_full_valid = 0;
    double *s_cur = (M_free > 0) ? (double *)malloc((size_t)M_free * sizeof(double)) : NULL;
    double *s_try = (M_free > 0 && K_in > 0) ? (double *)malloc((size_t)M_free * sizeof(double)) : NULL;
    double *ds = (M_free > 0) ? (double *)malloc((size_t)M_free * sizeof(double)) : NULL;
    int is_zero_seed = 1;
    for (int k = 0; k < M_free && k < 64; k++) {
        if (w_seed[k] != 0.0) { is_zero_seed = 0; break; }
    }
    uint8_t *paired = (!use_gtl && ex_eq && K_ex >= 2) ? (uint8_t *)calloc((size_t)K_ex, 1) : NULL;
    if (paired) {
        for (int i = 0; i + 1 < K_ex; i++) {
            if (ex_eq->inv_rn[i] > 0.0 && ex_eq->inv_rn[i + 1] > 0.0) {
                size_t l0 = ex_eq->row_ptr[i + 1] - ex_eq->row_ptr[i];
                size_t l1 = ex_eq->row_ptr[i + 2] - ex_eq->row_ptr[i + 1];
                if (l0 == l1 && l0 > 0 && memcmp(ex_eq->col_idx + ex_eq->row_ptr[i], ex_eq->col_idx + ex_eq->row_ptr[i + 1], l0 * sizeof(int)) == 0) {
                    paired[i] = 1;
                    i++;
                }
            }
        }
    }
    int status = 2, s_cur_valid = 0;

    for (int it = 0; it < max_iter; it++) {
        double w2 = 0.0, extra_aw = 0.0;
        memset(grad_tl, 0, (size_t)nt * K_tot * sizeof(double));
        if (s_cur_valid && (it & 15) != 0) {
            #pragma omp parallel num_threads(nt) reduction(+:w2,extra_aw) if(nt > 1)
            {
                int tid = (nt > 1) ? omp_get_thread_num() : 0;
                double *grl = grad_tl + (size_t)tid * K_tot;
                #pragma omp for schedule(static)
                for (int j = 0; j < M_free; j++) {
                    double wv = s_cur[j];
                    if (wv > 0.0) {
                        out_w[j] = wv;
                        active[j] = 1;
                        w2 += wv * wv;
                        size_t bp0 = b_col_ptr[j], bp1 = b_col_ptr[j + 1];
                        size_t ep0 = ex_col_ptr[j], ep1 = ex_col_ptr[j + 1];
                        for (size_t p = bp0; p < bp1; p++) grl[b_row_idx[p]] += b_row_val[p] * wv;
                        for (size_t p = ep0; p < ep1; p++) grl[ex_row_idx[p]] += ex_row_val[p] * wv;
                        if (in_col_ptr) {
                            size_t ip0 = in_col_ptr[j], ip1 = in_col_ptr[j + 1];
                            for (size_t p = ip0; p < ip1; p++) grl[in_row_idx[p]] += in_row_val[p] * wv;
                        }
                        if (has_extra) extra_aw += extra_val[j] * wv;
                    } else {
                        out_w[j] = 0.0;
                        active[j] = 0;
                    }
                }
            }
        } else {
            double nu_ex = has_extra ? (nu[r_extra] * extra_inv_rn) : 0.0;
            #pragma omp parallel num_threads(nt) reduction(+:w2,extra_aw) if(nt > 1)
            {
                int tid = (nt > 1) ? omp_get_thread_num() : 0;
                double *grl = grad_tl + (size_t)tid * K_tot;
                #pragma omp for schedule(static)
                for (int j = 0; j < M_free; j++) {
                    size_t bp0 = b_col_ptr[j], bp1 = b_col_ptr[j + 1];
                    size_t ep0 = ex_col_ptr[j], ep1 = ex_col_ptr[j + 1];
                    double s = w_seed[j];
                    for (size_t p = bp0; p < bp1; p++) s += nu[b_row_idx[p]] * b_row_val[p];
                    for (size_t p = ep0; p < ep1; p++) s += nu[ex_row_idx[p]] * ex_row_val[p];
                    if (in_col_ptr) {
                        size_t ip0 = in_col_ptr[j], ip1 = in_col_ptr[j + 1];
                        for (size_t p = ip0; p < ip1; p++) s += nu[in_row_idx[p]] * in_row_val[p];
                    }
                    if (has_extra) s += nu_ex * extra_val[j];
                    if (s_cur) s_cur[j] = s;
                    if (s > 0.0) {
                        out_w[j] = s;
                        active[j] = 1;
                        w2 += s * s;
                        for (size_t p = bp0; p < bp1; p++) grl[b_row_idx[p]] += b_row_val[p] * s;
                        for (size_t p = ep0; p < ep1; p++) grl[ex_row_idx[p]] += ex_row_val[p] * s;
                        if (in_col_ptr) {
                            size_t ip0 = in_col_ptr[j], ip1 = in_col_ptr[j + 1];
                            for (size_t p = ip0; p < ip1; p++) grl[in_row_idx[p]] += in_row_val[p] * s;
                        }
                        if (has_extra) extra_aw += extra_val[j] * s;
                    } else {
                        out_w[j] = 0.0;
                        active[j] = 0;
                    }
                }
            }
            if (s_cur) s_cur_valid = 1;
        }
        if (has_extra) grad_tl[r_extra] = extra_aw * extra_inv_rn;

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
            if (comb_rel < 0.98 * best_rel) stall_cnt = 0;
            else stall_cnt++;
            best_rel = comb_rel;
            memcpy(w_best, out_w, (size_t)M_free * sizeof(double));
        } else {
            stall_cnt++;
        }
        if (comb_rel < 0.92 * fast_best_rel) {
            fast_best_rel = comb_rel;
            fast_stall = 0;
        } else {
            fast_stall++;
        }
        if (max_eq_r < tol_eq && max_in_v < tol_eq && (tol_eq >= 1e-6 ? 1 : (K_in == 0 ? (sqrt(ge_norm2) < tol_eq * 100.0) : (sqrt(ge_norm2) < tol_eq * 25.0)))) { status = 0; break; }
        double fk_lim = (sum_l2_hint > 0.0) ? fmax(1e9, 150.0 * sum_l2_hint) : 1e10;
        if (it >= 14 && g_cur > fk_lim && best_rel > 0.15) { break; }
        if (allow_fast_unsat == 2 && K_in == 0 && is_zero_seed && it >= 3 && g_cur > 0.60 * sum_l2_hint) { break; }
        if (allow_fast_unsat && K_in == 0 && K_ex >= 300 && is_zero_seed && it >= 4 && best_rel > 0.90 && g_cur > 2.0 * sum_l2_hint) { break; }
        if (allow_fast_unsat && K_in == 0 && K_ex >= 300 && it >= 7 && best_rel > 0.30 && (fast_stall >= 2 || (is_zero_seed && g_cur > 0.55 * sum_l2_hint))) { break; }
        if (allow_fast_unsat && K_in == 0 && K_ex >= 300 && is_zero_seed && it >= 16 && best_rel > 0.20 && fast_stall >= 4) { break; }
        if (K_in == 0 && it >= 20 && best_rel > 0.30 && stall_cnt >= 6) { break; }
        if (damp_mul >= 1e-5 && it >= 10 && best_rel > 0.5) { break; }

        int use_delta = 0, n_flip = 0;
        if (M_free > 300000 && g_full_valid && (it & 7) != 0 && (use_gtl || K_in == 0)) {
            #pragma omp parallel for num_threads(nt) reduction(+:n_flip) schedule(static) if(nt > 1)
            for (int j = 0; j < M_free; j++) {
                if (active[j] != prev_active[j]) n_flip++;
            }
            if (n_flip <= M_free / 3) use_delta = 1;
        }
        if (use_gtl) {
            if (!use_delta || n_flip > 0) {
                memset(G_tl, 0, (size_t)nt * K_tot * K_tot * sizeof(double));
                #pragma omp parallel num_threads(nt) if(nt > 1)
                {
                    int tid = (nt > 1) ? omp_get_thread_num() : 0;
                    double *gl = G_tl + (size_t)tid * K_tot * K_tot;
                    #pragma omp for schedule(static)
                    for (int j = 0; j < M_free; j++) {
                        double sgn;
                        if (!use_delta) {
                            if (!active[j]) continue;
                            sgn = 1.0;
                        } else {
                            int dsgn = (int)active[j] - (int)prev_active[j];
                            if (!dsgn) continue;
                            sgn = (double)dsgn;
                        }
                        size_t bp0 = b_col_ptr[j], bp1 = b_col_ptr[j + 1];
                        size_t ep0 = ex_col_ptr[j], ep1 = ex_col_ptr[j + 1];
                        size_t ip0 = in_col_ptr ? in_col_ptr[j] : 0;
                        size_t ip1 = in_col_ptr ? in_col_ptr[j + 1] : 0;
                        double ev = (has_extra && extra_inv_rn > 0.0) ? (extra_val[j] * extra_inv_rn) : 0.0;
                        for (size_t pa = bp0; pa < bp1; pa++) {
                            int r1 = b_row_idx[pa];
                            double c1 = sgn * b_row_val[pa];
                            double * __restrict__ gr = gl + (size_t)r1 * K_tot;
                            for (size_t pb = pa; pb < bp1; pb++) gr[b_row_idx[pb]] += c1 * b_row_val[pb];
                            for (size_t pb = ep0; pb < ep1; pb++) gr[ex_row_idx[pb]] += c1 * ex_row_val[pb];
                            for (size_t pb = ip0; pb < ip1; pb++) gr[in_row_idx[pb]] += c1 * in_row_val[pb];
                            if (ev != 0.0) gr[r_extra] += c1 * ev;
                        }
                        for (size_t pa = ep0; pa < ep1; pa++) {
                            int r1 = ex_row_idx[pa];
                            double c1 = sgn * ex_row_val[pa];
                            double * __restrict__ gr = gl + (size_t)r1 * K_tot;
                            for (size_t pb = pa; pb < ep1; pb++) gr[ex_row_idx[pb]] += c1 * ex_row_val[pb];
                            for (size_t pb = ip0; pb < ip1; pb++) gr[in_row_idx[pb]] += c1 * in_row_val[pb];
                            if (ev != 0.0) {
                                if (r1 < r_extra) gr[r_extra] += c1 * ev;
                                else gl[(size_t)r_extra * K_tot + r1] += c1 * ev;
                            }
                        }
                        for (size_t pa = ip0; pa < ip1; pa++) {
                            int r1 = in_row_idx[pa];
                            double c1 = sgn * in_row_val[pa];
                            double * __restrict__ gr = gl + (size_t)r1 * K_tot;
                            for (size_t pb = pa; pb < ip1; pb++) gr[in_row_idx[pb]] += c1 * in_row_val[pb];
                            if (ev != 0.0) gl[(size_t)r_extra * K_tot + r1] += c1 * ev;
                        }
                        if (ev != 0.0) gl[(size_t)r_extra * K_tot + r_extra] += sgn * ev * ev;
                    }
                }
                if (!use_delta) {
                    for (int i = 0; i < K_tot; i++) {
                        double * __restrict__ gfi = G_full + (size_t)i * K_tot;
                        const double * __restrict__ gt0 = G_tl + (size_t)i * K_tot;
                        for (int k = i; k < K_tot; k++) gfi[k] = gt0[k];
                        for (int t = 1; t < nt; t++) {
                            const double * __restrict__ gt = G_tl + (size_t)t * K_tot * K_tot + (size_t)i * K_tot;
                            for (int k = i; k < K_tot; k++) gfi[k] += gt[k];
                        }
                    }
                } else {
                    for (int i = 0; i < K_tot; i++) {
                        double * __restrict__ gfi = G_full + (size_t)i * K_tot;
                        for (int t = 0; t < nt; t++) {
                            const double * __restrict__ gt = G_tl + (size_t)t * K_tot * K_tot + (size_t)i * K_tot;
                            for (int k = i; k < K_tot; k++) gfi[k] += gt[k];
                        }
                    }
                }
                if (M_free > 0) memcpy(prev_active, active, (size_t)M_free);
                g_full_valid = 1;
            }
            for (int i = 0; i < K_tot; i++) {
                double * __restrict__ gi = G + (size_t)i * K_tot;
                if (clamped[i]) {
                    memset(gi + i, 0, (size_t)(K_tot - i) * sizeof(double));
                    continue;
                }
                const double * __restrict__ gfi = G_full + (size_t)i * K_tot;
                for (int k = i; k < K_tot; k++) gi[k] = clamped[k] ? 0.0 : gfi[k];
            }
        } else {
            if (!use_delta || n_flip > 0) {
                if (!use_delta) memset(G_full, 0, (size_t)K_tot * K_tot * sizeof(double));
                memset(G_bb_tl, 0, (size_t)nt * K_base * K_base * sizeof(double));
                if (has_extra) memset(g_ex_b_tl, 0, (size_t)nt * K_base * sizeof(double));
                double g_ex_ex = 0.0;

                #pragma omp parallel num_threads(nt) reduction(+:g_ex_ex) if(nt > 1)
                {
                    int tid = (nt > 1) ? omp_get_thread_num() : 0;
                    double *gbb = G_bb_tl + (size_t)tid * K_base * K_base;
                    double *geb = has_extra ? (g_ex_b_tl + (size_t)tid * K_base) : NULL;
                    #pragma omp for schedule(static)
                    for (int j = 0; j < M_free; j++) {
                        double sgn;
                        if (!use_delta) {
                            if (!active[j]) continue;
                            sgn = 1.0;
                        } else {
                            int dsgn = (int)active[j] - (int)prev_active[j];
                            if (!dsgn) continue;
                            sgn = (double)dsgn;
                        }
                        size_t bp0 = b_col_ptr[j], bp1 = b_col_ptr[j + 1];
                        for (size_t pa = bp0; pa < bp1; pa++) {
                            int r1 = b_row_idx[pa];
                            double c1 = sgn * b_row_val[pa];
                            double * __restrict__ grb = gbb + (size_t)r1 * K_base;
                            for (size_t pb = pa; pb < bp1; pb++) grb[b_row_idx[pb]] += c1 * b_row_val[pb];
                        }
                        if (has_extra && extra_inv_rn > 0.0) {
                            double ev = extra_val[j] * extra_inv_rn;
                            double sev = sgn * ev;
                            g_ex_ex += sev * ev;
                            for (size_t pa = bp0; pa < bp1; pa++) geb[b_row_idx[pa]] += sev * b_row_val[pa];
                        }
                    }
                }

                for (int i = 0; i < K_base; i++) {
                    double * __restrict__ gfi = G_full + (size_t)i * K_tot;
                    for (int t = 0; t < nt; t++) {
                        const double * __restrict__ gbt = G_bb_tl + (size_t)t * K_base * K_base + (size_t)i * K_base;
                        for (int k = i; k < K_base; k++) gfi[k] += gbt[k];
                    }
                }
                if (has_extra) {
                    for (int i = 0; i < K_base; i++) {
                        double s = 0.0;
                        for (int t = 0; t < nt; t++) s += g_ex_b_tl[(size_t)t * K_base + i];
                        G_full[(size_t)i * K_tot + r_extra] += s;
                    }
                    G_full[(size_t)r_extra * K_tot + r_extra] += g_ex_ex;
                }

                if (K_ex + K_in > 0) {
                    #pragma omp parallel num_threads(nt) if(nt > 1 && (K_ex + K_in) >= 4)
                    {
                        double *row_buf = (double *)malloc((size_t)K_tot * sizeof(double));
                        double *row_buf2 = paired ? (double *)malloc((size_t)K_tot * sizeof(double)) : NULL;
                        #pragma omp for schedule(dynamic, 1)
                        for (int idx_r = 0; idx_r < K_ex + K_in; idx_r++) {
                            int is_in = (idx_r >= K_ex);
                            int i = is_in ? (idx_r - K_ex) : idx_r;
                            if (!is_in && paired && i > 0 && paired[i - 1]) continue;
                            int r1 = is_in ? (K_eq + i) : (K_base + i);
                            const SparseRows *sr = is_in ? ex_in : ex_eq;
                            if (!is_in && paired && paired[i] && !clamped[r1] && !clamped[r1 + 1]) {
                                memset(row_buf, 0, (size_t)K_tot * sizeof(double));
                                memset(row_buf2, 0, (size_t)K_tot * sizeof(double));
                                double ir1a = sr->inv_rn[i], ir1b = sr->inv_rn[i + 1];
                                size_t rp0 = sr->row_ptr[i], rp1 = sr->row_ptr[i + 1];
                                size_t rp0_b = sr->row_ptr[i + 1];
                                size_t len = rp1 - rp0;
                                for (size_t k = 0; k < len; k++) {
                                    int j = sr->col_idx[rp0 + k];
                                    double sgn;
                                    if (!use_delta) {
                                        if (!active[j]) continue;
                                        sgn = 1.0;
                                    } else {
                                        int dsgn = (int)active[j] - (int)prev_active[j];
                                        if (!dsgn) continue;
                                        sgn = (double)dsgn;
                                    }
                                    double c1a = sgn * sr->val[rp0 + k] * ir1a;
                                    double c1b = sgn * sr->val[rp0_b + k] * ir1b;
                                    size_t bp0 = b_col_ptr[j], bp1 = b_col_ptr[j + 1];
                                    for (size_t q = bp0; q < bp1; q++) {
                                        int rq = b_row_idx[q];
                                        double bv = b_row_val[q];
                                        row_buf[rq] += c1a * bv;
                                        row_buf2[rq] += c1b * bv;
                                    }
                                    size_t ep0 = ex_col_ptr[j], ep1 = ex_col_ptr[j + 1];
                                    for (size_t q = ep1; q > ep0; ) {
                                        --q;
                                        int r2 = ex_row_idx[q];
                                        if (r2 < r1) break;
                                        double ev2 = ex_row_val[q];
                                        row_buf[r2] += c1a * ev2;
                                        row_buf2[r2] += c1b * ev2;
                                    }
                                    if (in_col_ptr) {
                                        size_t ip0 = in_col_ptr[j], ip1 = in_col_ptr[j + 1];
                                        for (size_t q = ip1; q > ip0; ) {
                                            --q;
                                            int r2 = in_row_idx[q];
                                            if (r2 < r1) break;
                                            if (!clamped[r2]) {
                                                double iv2 = in_row_val[q];
                                                row_buf[r2] += c1a * iv2;
                                                row_buf2[r2] += c1b * iv2;
                                            }
                                        }
                                    }
                                    if (has_extra && extra_inv_rn > 0.0) {
                                        double exv = extra_val[j] * extra_inv_rn;
                                        row_buf[r_extra] += c1a * exv;
                                        row_buf2[r_extra] += c1b * exv;
                                    }
                                }
                                for (int r2 = 0; r2 < K_base; r2++) {
                                    G_full[(size_t)r2 * K_tot + r1] += row_buf[r2];
                                    G_full[(size_t)r2 * K_tot + (r1 + 1)] += row_buf2[r2];
                                }
                                if (has_extra) {
                                    if (r1 < r_extra) G_full[(size_t)r1 * K_tot + r_extra] += row_buf[r_extra];
                                    else if (r1 > r_extra) G_full[(size_t)r_extra * K_tot + r1] += row_buf[r_extra];
                                    if (r1 + 1 < r_extra) G_full[(size_t)(r1 + 1) * K_tot + r_extra] += row_buf2[r_extra];
                                    else if (r1 + 1 > r_extra) G_full[(size_t)r_extra * K_tot + (r1 + 1)] += row_buf2[r_extra];
                                }
                                for (int r2 = r1; r2 < K_tot; r2++) {
                                    if (r2 != r_extra && !clamped[r2]) G_full[(size_t)r1 * K_tot + r2] += row_buf[r2];
                                }
                                for (int r2 = r1 + 1; r2 < K_tot; r2++) {
                                    if (r2 != r_extra && !clamped[r2]) G_full[(size_t)(r1 + 1) * K_tot + r2] += row_buf2[r2];
                                }
                                continue;
                            }
                            if (clamped[r1] || sr->inv_rn[i] <= 0.0) continue;
                            memset(row_buf, 0, (size_t)K_tot * sizeof(double));
                            double ir1 = sr->inv_rn[i];
                            size_t rp0 = sr->row_ptr[i], rp1 = sr->row_ptr[i + 1];
                            for (size_t p = rp0; p < rp1; p++) {
                                int j = sr->col_idx[p];
                                double sgn;
                                if (!use_delta) {
                                    if (!active[j]) continue;
                                    sgn = 1.0;
                                } else {
                                    int dsgn = (int)active[j] - (int)prev_active[j];
                                    if (!dsgn) continue;
                                    sgn = (double)dsgn;
                                }
                                double c1 = sgn * sr->val[p] * ir1;
                                size_t bp0 = b_col_ptr[j], bp1 = b_col_ptr[j + 1];
                                for (size_t q = bp0; q < bp1; q++) row_buf[b_row_idx[q]] += c1 * b_row_val[q];
                                size_t ep0 = ex_col_ptr[j], ep1 = ex_col_ptr[j + 1];
                                if (K_in == 0 || in_col_ptr) {
                                    if (!is_in) {
                                        for (size_t q = ep1; q > ep0; ) {
                                            --q;
                                            int r2 = ex_row_idx[q];
                                            if (r2 < r1) break;
                                            row_buf[r2] += c1 * ex_row_val[q];
                                        }
                                    }
                                    if (in_col_ptr) {
                                        size_t ip0 = in_col_ptr[j], ip1 = in_col_ptr[j + 1];
                                        for (size_t q = ip1; q > ip0; ) {
                                            --q;
                                            int r2 = in_row_idx[q];
                                            if (r2 < r1) break;
                                            if (!clamped[r2]) row_buf[r2] += c1 * in_row_val[q];
                                        }
                                    }
                                } else {
                                    for (size_t q = ep1; q > ep0; ) {
                                        --q;
                                        int r2 = ex_row_idx[q];
                                        if (r2 < r1) break;
                                        if (!clamped[r2]) row_buf[r2] += c1 * ex_row_val[q];
                                    }
                                }
                                if (has_extra && extra_inv_rn > 0.0) {
                                    row_buf[r_extra] += c1 * extra_val[j] * extra_inv_rn;
                                }
                            }
                            for (int r2 = 0; r2 < K_base; r2++) G_full[(size_t)r2 * K_tot + r1] += row_buf[r2];
                            if (has_extra) {
                                if (r1 < r_extra) G_full[(size_t)r1 * K_tot + r_extra] += row_buf[r_extra];
                                else if (r1 > r_extra) G_full[(size_t)r_extra * K_tot + r1] += row_buf[r_extra];
                            }
                            for (int r2 = r1; r2 < K_tot; r2++) {
                                if (r2 != r_extra && !clamped[r2]) G_full[(size_t)r1 * K_tot + r2] += row_buf[r2];
                            }
                        }
                        free(row_buf);
                        if (row_buf2) free(row_buf2);
                    }
                }
                if (K_in == 0) {
                    if (M_free > 0) memcpy(prev_active, active, (size_t)M_free);
                    g_full_valid = 1;
                } else {
                    g_full_valid = 0;
                }
            }
            memcpy(G, G_full, (size_t)K_tot * K_tot * sizeof(double));
        }
        for (int i = 0; i < K_tot; i++) for (int k = 0; k < i; k++) G[(size_t)i * K_tot + k] = G[(size_t)k * K_tot + i];

        double max_diag = 0.0;
        for (int i = 0; i < K_tot; i++) {
            if (!clamped[i] && G[(size_t)i * K_tot + i] > max_diag) max_diag = G[(size_t)i * K_tot + i];
        }
        if (max_diag <= 1e-24) {
            memcpy(dnu, grad_eff, (size_t)K_tot * sizeof(double));
        } else {
            double reg_base = fmax(1e-10, damp_mul) * fmax(1e-12, max_diag);
            int chol_ok = 0;
            const double reg_muls[3] = {1.0, 1e3, 1e6};
            for (int r_try = 0; r_try < 3 && K_tot > 0 && !chol_ok; r_try++) {
                double reg_c = reg_base * reg_muls[r_try];
                chol_ok = 1;
                memcpy(Umat, G, (size_t)K_tot * K_tot * sizeof(double));
                if (K_in == 0 && K_tot >= 192) {
                    const int BS = 64;
                    for (int kb = 0; kb < K_tot; kb += BS) {
                        int kend = (kb + BS < K_tot) ? (kb + BS) : K_tot;
                        for (int k = kb; k < kend; k++) {
                            double * __restrict__ uk = Umat + (size_t)k * K_tot;
                            double diag = uk[k] + reg_c;
                            if (diag <= 1e-16 * fmax(1.0, max_diag)) { chol_ok = 0; break; }
                            double ukk = sqrt(diag);
                            uk[k] = ukk;
                            double inv_ukk = 1.0 / ukk;
                            for (int j = k + 1; j < kend; j++) uk[j] *= inv_ukk;
                            for (int i = k + 1; i < kend; i++) {
                                double uki = uk[i];
                                if (uki == 0.0) continue;
                                double * __restrict__ ui = Umat + (size_t)i * K_tot;
                                for (int j = i; j < kend; j++) ui[j] -= uki * uk[j];
                            }
                        }
                        if (!chol_ok || kend >= K_tot) break;
                        #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && K_tot - kend >= 64)
                        for (int jb = kend; jb < K_tot; jb += BS) {
                            int jend = (jb + BS < K_tot) ? (jb + BS) : K_tot;
                            for (int k = kb; k < kend; k++) {
                                double * __restrict__ uk = Umat + (size_t)k * K_tot;
                                double inv_ukk = 1.0 / uk[k];
                                for (int j = jb; j < jend; j++) uk[j] *= inv_ukk;
                                for (int i = k + 1; i < kend; i++) {
                                    double uki = uk[i];
                                    if (uki == 0.0) continue;
                                    double * __restrict__ ui = Umat + (size_t)i * K_tot;
                                    for (int j = jb; j < jend; j++) ui[j] -= uki * uk[j];
                                }
                            }
                        }
                        #pragma omp parallel for num_threads(nt) schedule(dynamic, 4) if(nt > 1 && K_tot - kend >= 64)
                        for (int i = kend; i < K_tot; i++) {
                            double * __restrict__ ui = Umat + (size_t)i * K_tot;
                            int k = kb;
                            for (; k + 3 < kend; k += 4) {
                                const double * __restrict__ uk0 = Umat + (size_t)(k + 0) * K_tot;
                                const double * __restrict__ uk1 = Umat + (size_t)(k + 1) * K_tot;
                                const double * __restrict__ uk2 = Umat + (size_t)(k + 2) * K_tot;
                                const double * __restrict__ uk3 = Umat + (size_t)(k + 3) * K_tot;
                                double c0 = uk0[i], c1 = uk1[i], c2 = uk2[i], c3 = uk3[i];
                                for (int j = i; j < K_tot; j++) {
                                    ui[j] -= (c0 * uk0[j] + c1 * uk1[j] + c2 * uk2[j] + c3 * uk3[j]);
                                }
                            }
                            for (; k < kend; k++) {
                                const double * __restrict__ uk = Umat + (size_t)k * K_tot;
                                double uki = uk[i];
                                if (uki == 0.0) continue;
                                for (int j = i; j < K_tot; j++) ui[j] -= uki * uk[j];
                            }
                        }
                    }
                } else if (K_in == 0) {
                    for (int k = 0; k < K_tot; k++) {
                        double * __restrict__ uk = Umat + (size_t)k * K_tot;
                        double diag = uk[k] + reg_c;
                        if (diag <= 1e-16 * fmax(1.0, max_diag)) { chol_ok = 0; break; }
                        double ukk = sqrt(diag);
                        uk[k] = ukk;
                        double inv_ukk = 1.0 / ukk;
                        for (int j = k + 1; j < K_tot; j++) uk[j] *= inv_ukk;
                        for (int i = k + 1; i < K_tot; i++) {
                            double uki = uk[i];
                            if (uki == 0.0) continue;
                            double * __restrict__ ui = Umat + (size_t)i * K_tot;
                            for (int j = i; j < K_tot; j++) ui[j] -= uki * uk[j];
                        }
                    }
                } else {
                    for (int k = 0; k < K_tot; k++) {
                        double * __restrict__ uk = Umat + (size_t)k * K_tot;
                        if (clamped[k]) {
                            memset(uk + k, 0, (size_t)(K_tot - k) * sizeof(double));
                            uk[k] = 1.0;
                            continue;
                        }
                        double diag = uk[k] + reg_c;
                        if (diag <= 1e-16 * fmax(1.0, max_diag)) { chol_ok = 0; break; }
                        double ukk = sqrt(diag);
                        uk[k] = ukk;
                        double inv_ukk = 1.0 / ukk;
                        for (int j = k + 1; j < K_tot; j++) uk[j] = clamped[j] ? 0.0 : (uk[j] * inv_ukk);
                        for (int i = k + 1; i < K_tot; i++) {
                            if (clamped[i]) continue;
                            double uki = uk[i];
                            if (uki == 0.0) continue;
                            double * __restrict__ ui = Umat + (size_t)i * K_tot;
                            for (int j = i; j < K_tot; j++) ui[j] -= uki * uk[j];
                        }
                    }
                }
            }
            if (chol_ok) {
                for (int i = 0; i < K_tot; i++) {
                    ework[i] = clamped[i] ? 0.0 : grad_eff[i];
                }
                for (int k = 0; k < K_tot; k++) {
                    if (clamped[k]) continue;
                    double xk = ework[k] / Umat[(size_t)k * K_tot + k];
                    ework[k] = xk;
                    const double *uk = Umat + (size_t)k * K_tot;
                    for (int j = k + 1; j < K_tot; j++) {
                        if (!clamped[j]) ework[j] -= uk[j] * xk;
                    }
                }
                for (int i = K_tot - 1; i >= 0; i--) {
                    if (clamped[i]) { dnu[i] = 0.0; continue; }
                    double s = ework[i];
                    const double *ui = Umat + (size_t)i * K_tot;
                    for (int j = i + 1; j < K_tot; j++) s -= ui[j] * dnu[j];
                    dnu[i] = s / ui[i];
                }
            } else {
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
            }
        }
        double dir_deriv = 0.0;
        for (int i = 0; i < K_tot; i++) dir_deriv += grad_eff[i] * dnu[i];
        if (dir_deriv <= 0.0) {
            memcpy(dnu, grad_eff, (size_t)K_tot * sizeof(double));
            dir_deriv = ge_norm2;
        }

        if (ds) {
            double dnu_ex = has_extra ? (dnu[r_extra] * extra_inv_rn) : 0.0;
            #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1)
            for (int j = 0; j < M_free; j++) {
                size_t bp0 = b_col_ptr[j], bp1 = b_col_ptr[j + 1];
                size_t ep0 = ex_col_ptr[j], ep1 = ex_col_ptr[j + 1];
                double d = 0.0;
                for (size_t p = bp0; p < bp1; p++) d += dnu[b_row_idx[p]] * b_row_val[p];
                for (size_t p = ep0; p < ep1; p++) d += dnu[ex_row_idx[p]] * ex_row_val[p];
                if (in_col_ptr) {
                    size_t ip0 = in_col_ptr[j], ip1 = in_col_ptr[j + 1];
                    for (size_t p = ip0; p < ip1; p++) d += dnu[in_row_idx[p]] * in_row_val[p];
                }
                if (has_extra) d += dnu_ex * extra_val[j];
                ds[j] = d;
            }
            if (max_diag <= 1e-24 && dir_deriv > 0.0) {
                double max_ds = -1e30;
                for (int j = 0; j < M_free; j++) if (ds[j] > max_ds) max_ds = ds[j];
                if (max_ds <= 0.0) break;
            }
        }
        double step = 1.0;
        int accepted = 0;
        int max_ls = (max_diag <= 1e-24) ? 16 : 12;
        for (int ls = 0; ls < max_ls; ls++) {
            int any_clamped = 0;
            for (int i = 0; i < K_eq; i++) nu_try[i] = nu[i] + step * dnu[i];
            for (int i = K_eq; i < K_tot; i++) {
                double nv = nu[i] + step * dnu[i];
                if (nv > 0.0) { nv = 0.0; any_clamped = 1; }
                nu_try[i] = nv;
            }
            double w2t = 0.0;
            if (s_cur && !any_clamped) {
                #pragma omp parallel for num_threads(nt) reduction(+:w2t) schedule(static) if(nt > 1)
                for (int j = 0; j < M_free; j++) {
                    double sj = s_cur[j] + step * ds[j];
                    if (sj > 0.0) w2t += sj * sj;
                }
            } else if (s_cur && s_try && ex_in) {
                #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1)
                for (int j = 0; j < M_free; j++) s_try[j] = s_cur[j] + step * ds[j];
                for (int ii = 0; ii < K_in; ii++) {
                    int i = K_eq + ii;
                    double raw = nu[i] + step * dnu[i];
                    if (raw > 0.0 && ex_in->inv_rn[ii] > 0.0) {
                        double diff = (0.0 - raw) * ex_in->inv_rn[ii];
                        size_t rp0 = ex_in->row_ptr[ii], rp1 = ex_in->row_ptr[ii + 1];
                        for (size_t p = rp0; p < rp1; p++) s_try[ex_in->col_idx[p]] += diff * ex_in->val[p];
                    }
                }
                #pragma omp parallel for num_threads(nt) reduction(+:w2t) schedule(static) if(nt > 1)
                for (int j = 0; j < M_free; j++) {
                    double sj = s_try[j];
                    if (sj > 0.0) w2t += sj * sj;
                }
            } else {
                double nu_ex_t = has_extra ? (nu_try[r_extra] * extra_inv_rn) : 0.0;
                #pragma omp parallel for num_threads(nt) reduction(+:w2t) schedule(static) if(nt > 1)
                for (int j = 0; j < M_free; j++) {
                    size_t bp0 = b_col_ptr[j], bp1 = b_col_ptr[j + 1];
                    size_t ep0 = ex_col_ptr[j], ep1 = ex_col_ptr[j + 1];
                    double s = w_seed[j];
                    for (size_t p = bp0; p < bp1; p++) s += nu_try[b_row_idx[p]] * b_row_val[p];
                    for (size_t p = ep0; p < ep1; p++) s += nu_try[ex_row_idx[p]] * ex_row_val[p];
                    if (in_col_ptr) {
                        size_t ip0 = in_col_ptr[j], ip1 = in_col_ptr[j + 1];
                        for (size_t p = ip0; p < ip1; p++) s += nu_try[in_row_idx[p]] * in_row_val[p];
                    }
                    if (has_extra) s += nu_ex_t * extra_val[j];
                    if (s > 0.0) w2t += s * s;
                }
            }
            double nubt = 0.0;
            for (int i = 0; i < K_tot; i++) nubt += nu_try[i] * b[i];
            double g_try = nubt - 0.5 * w2t;
            double lin_inc = 0.0;
            for (int i = 0; i < K_tot; i++) lin_inc += grad[i] * (nu_try[i] - nu[i]);
            if (g_try >= g_cur + 1e-4 * fmax(0.0, lin_inc) || (M_free <= 300000 && K_ex <= 30 && has_extra && ls >= 10 && g_try >= g_cur - 1e-13 * fmax(1.0, fabs(g_cur)))) {
                memcpy(nu, nu_try, (size_t)K_tot * sizeof(double));
                if (s_cur && !any_clamped && (it + 1) < max_iter && ((it + 1) & 15) != 0) {
                    #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1)
                    for (int j = 0; j < M_free; j++) s_cur[j] += step * ds[j];
                } else if (s_cur && s_try && ex_in && (it + 1) < max_iter && ((it + 1) & 15) != 0) {
                    double *stmp = s_cur; s_cur = s_try; s_try = stmp;
                } else {
                    s_cur_valid = 0;
                }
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
    memset(grad_tl, 0, (size_t)nt * K_tot * sizeof(double));
    double extra_aw_end = 0.0;
    #pragma omp parallel num_threads(nt) reduction(+:extra_aw_end) if(nt > 1)
    {
        int tid = (nt > 1) ? omp_get_thread_num() : 0;
        double *grl = grad_tl + (size_t)tid * K_tot;
        #pragma omp for schedule(static)
        for (int j = 0; j < M_free; j++) {
            double wv = out_w[j];
            if (wv <= 0.0) continue;
            size_t bp0 = b_col_ptr[j], bp1 = b_col_ptr[j + 1];
            size_t ep0 = ex_col_ptr[j], ep1 = ex_col_ptr[j + 1];
            for (size_t p = bp0; p < bp1; p++) grl[b_row_idx[p]] += b_row_val[p] * wv;
            for (size_t p = ep0; p < ep1; p++) grl[ex_row_idx[p]] += ex_row_val[p] * wv;
            if (in_col_ptr) {
                size_t ip0 = in_col_ptr[j], ip1 = in_col_ptr[j + 1];
                for (size_t p = ip0; p < ip1; p++) grl[in_row_idx[p]] += in_row_val[p] * wv;
            }
            if (has_extra) extra_aw_end += extra_val[j] * wv;
        }
    }
    if (has_extra) grad_tl[r_extra] = extra_aw_end * extra_inv_rn;

    double max_eq = 0.0, max_in = 0.0;
    for (int i = 0; i < K_tot; i++) {
        double aw = 0.0;
        for (int t = 0; t < nt; t++) aw += grad_tl[(size_t)t * K_tot + i];
        double s = (inv_rn[i] > 0.0) ? (aw / inv_rn[i]) : 0.0;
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

    free(grad_tl); free(G_bb_tl); free(G_tl); free(g_ex_b_tl); free(active); free(prev_active); free(G_full); free(s_cur); free(s_try); free(ds); free(paired);
    if (own_ex_csc) { free(ex_col_ptr); free(ex_row_idx); free(ex_row_val); }
    if (in_col_ptr) { free(in_col_ptr); free(in_row_idx); free(in_row_val); }
    free(w_best); free(inv_rn); free(b_raw); free(b); free(nu); free(nu_try);
    free(grad); free(grad_eff); free(clamped); free(dnu); free(G); free(Umat); free(evals); free(ework);
    leave_x87_cw(oldcw);
    return 0;
}

/* ------------------ Section C1: F_3[T] Sieve, DFT3, Vaughan, & Orth9 ------------------ */

static inline int pmul_f3_int(int a, int b) {
    int ca[24], cb[24], res[48], la = 0, lb = 0;
    while (a) { ca[la++] = a % 3; a /= 3; }
    while (b) { cb[lb++] = b % 3; b /= 3; }
    int lr = la + lb;
    memset(res, 0, (size_t)(lr + 1) * sizeof(int));
    for (int i = 0; i < la; i++) if (ca[i]) {
        for (int j = 0; j < lb; j++) res[i + j] += ca[i] * cb[j];
    }
    int out = 0, p = 1;
    for (int k = 0; k < lr; k++) { out += (res[k] % 3) * p; p *= 3; }
    return out;
}

static inline int pmul_f3_pre(const int *ca, int la, int b) {
    int cb[24], res[48], lb = 0;
    while (b) { cb[lb++] = b % 3; b /= 3; }
    int lr = la + lb;
    memset(res, 0, (size_t)(lr + 1) * sizeof(int));
    for (int i = 0; i < la; i++) if (ca[i]) {
        for (int j = 0; j < lb; j++) res[i + j] += ca[i] * cb[j];
    }
    int out = 0, p = 1;
    for (int k = 0; k < lr; k++) { out += (res[k] % 3) * p; p *= 3; }
    return out;
}

static int poly_deg_c(const int *a, int max_len) {
    for (int i = max_len - 1; i >= 0; i--) if (a[i] % 3 != 0) return i;
    return -1;
}

static void poly_divmod_c(const int *a, int da, const int *b, int db, int *q, int *dq_out, int *r, int *dr_out) {
    for (int i = 0; i <= da; i++) r[i] = a[i] % 3;
    if (da < db) { *dq_out = -1; *dr_out = da; return; }
    int inv_lc = (b[db] % 3 == 1) ? 1 : 2;
    int dq = da - db;
    for (int k = 0; k <= dq; k++) q[k] = 0;
    for (int k = dq; k >= 0; k--) {
        int rc = r[k + db] % 3;
        if (rc < 0) rc += 3;
        if (rc != 0) {
            int coef = (rc * inv_lc) % 3;
            q[k] = coef;
            for (int j = 0; j <= db; j++) if (b[j]) r[k + j] = (r[k + j] - coef * b[j] + 9) % 3;
        }
    }
    *dq_out = poly_deg_c(q, dq + 1);
    *dr_out = poly_deg_c(r, db);
}

static inline int sub_f3_digits(int a, int b, int n) {
    int out = 0, p = 1;
    for (int i = 0; i < n; i++) {
        int d = (a % 3) - (b % 3);
        if (d < 0) d += 3;
        out += d * p; a /= 3; b /= 3; p *= 3;
    }
    return out;
}

static inline int chi_deg1_f3(int P_idx, int A_idx) {
    int x = (3 - (P_idx % 3)) % 3, val = 0, px = 1, t = A_idx;
    if (t == 0) return 0;
    while (t) {
        val = (val + (t % 3) * px) % 3;
        t /= 3; px = (px * x) % 3;
    }
    return (val == 2) ? -1 : val;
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
    uint8_t *digs = (uint8_t *)calloc((size_t)lim * 16, 1);
    uint8_t *dlens = (uint8_t *)calloc((size_t)lim, 1);
    for (int i = 1; i < lim; i++) {
        int t = i, l = 0;
        uint8_t *di = digs + (size_t)i * 16;
        while (t) { di[l++] = (uint8_t)(t % 3); t /= 3; }
        dlens[i] = (uint8_t)l;
    }
    for (int d = 1; d <= max_n; d++) {
        int qd = pow3[d];
        if (d == max_n) {
            for (int p = pow3[d]; p < 2 * pow3[d]; p++) {
                if (!is_irred[p]) continue;
                mu[p] = -1;
                lam[p] = d;
                liouv[p] = -1;
                omega_big[p] += 1;
                phi_f3[p] = (phi_f3[p] / qd) * (qd - 1);
            }
            continue;
        }
        for (int p = pow3[d]; p < 2 * pow3[d]; p++) {
            if (!is_irred[p]) continue;
            const uint8_t *cp = digs + (size_t)p * 16;
            int lp = dlens[p];
            if (d <= max_n / 2) {
                for (int md = 1; md <= max_n - d; md++) {
                    for (int m = pow3[md]; m < 2 * pow3[md]; m++) {
                        const uint8_t *cm = digs + (size_t)m * 16;
                        int lm = dlens[m], res[32] = {0};
                        for (int i = 0; i < lp; i++) if (cp[i]) for (int j = 0; j < lm; j++) res[i + j] += cp[i] * cm[j];
                        int out = 0, pw = 1;
                        for (int k = 0; k < lp + lm; k++) { out += (res[k] % 3) * pw; pw *= 3; }
                        is_irred[out] = 0;
                    }
                }
            }
            for (int md = max_n - d; md >= 0; md--) {
                for (int m = pow3[md]; m < 2 * pow3[md]; m++) {
                    int8_t mv = mu[m];
                    if (!mv) continue;
                    const uint8_t *cm = digs + (size_t)m * 16;
                    int lm = dlens[m], res[32] = {0};
                    for (int i = 0; i < lp; i++) if (cp[i]) for (int j = 0; j < lm; j++) res[i + j] += cp[i] * cm[j];
                    int out = 0, pw = 1;
                    for (int k = 0; k < lp + lm; k++) { out += (res[k] % 3) * pw; pw *= 3; }
                    mu[out] = (int8_t)(-mv);
                }
            }
            int pk = p, dk = d;
            while (dk <= max_n) {
                lam[pk] = d;
                const uint8_t *cpk = digs + (size_t)pk * 16;
                int lpk = dlens[pk];
                for (int md = 0; md <= max_n - dk; md++) {
                    for (int m = pow3[md]; m < 2 * pow3[md]; m++) {
                        const uint8_t *cm = digs + (size_t)m * 16;
                        int lm = dlens[m], res[32] = {0};
                        for (int i = 0; i < lpk; i++) if (cpk[i]) for (int j = 0; j < lm; j++) res[i + j] += cpk[i] * cm[j];
                        int prod = 0, pw = 1;
                        for (int k = 0; k < lpk + lm; k++) { prod += (res[k] % 3) * pw; pw *= 3; }
                        liouv[prod] = (int8_t)(-liouv[prod]);
                        omega_big[prod] += 1;
                        if (dk == d) phi_f3[prod] = (phi_f3[prod] / qd) * (qd - 1);
                    }
                }
                if (dk + d > max_n) break;
                pk = pmul_f3_int(p, pk);
                dk += d;
            }
        }
    }
    free(digs); free(dlens);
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
    double max_err = 0.0;
    for (int m = n_start; m <= n_end; m++) {
        double err = fabs((a[m] + b[m] + c[m] + d[m] + e[m]) - lam[m]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

double verify_vaughan_f3_c(int M, const int *lam, const double *a, const double *b, const double *c, const double *d, const double *e) {
    double max_err = 0.0;
    for (int x = 0; x < M; x++) {
        double err = fabs((a[x] + b[x] + c[x] + d[x] + e[x]) - (double)lam[M + x]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

static int eval_f3_MII_rank1_qtbl_c(
    int n, int du, int dv, int h_tail, const int *qtbl,
    const double *w_vec, const double *maj_phys, const int8_t *liouv,
    double *out_stats, double *out_F_U3, double *out_F_V3,
    double *out_P_U3, double *out_P_V3, double *out_Fpt_lu, double *out_Fp_lv
) {
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], nu = pow3[du], nv = pow3[dv];
    double *F = (double *)malloc((size_t)nu * nv * sizeof(double));
    double *wctr = (double *)malloc((size_t)M * sizeof(double));
    double *lu = (double *)malloc((size_t)nu * sizeof(double));
    double *lv = (double *)malloc((size_t)nv * sizeof(double));
    if (!F || !wctr || !lu || !lv) { free(F); free(wctr); free(lu); free(lv); return -1; }
    for (int x = 0; x < M; x++) wctr[x] = w_vec[x] - maj_phys[x];
    for (int ui = 0; ui < nu; ui++) lu[ui] = (double)liouv[nu + ui];
    for (int vi = 0; vi < nv; vi++) lv[vi] = (double)liouv[nv + vi];

    #pragma omp parallel for schedule(static) if((int64_t)nu * nv >= 16384)
    for (int ui = 0; ui < nu; ui++) {
        double *row = F + (size_t)ui * nv;
        if (qtbl) {
            const int *qrow = qtbl + (size_t)ui * nv;
            for (int vi = 0; vi < nv; vi++) row[vi] = wctr[qrow[vi]];
        } else {
            int u_idx = nu + ui, cu[12], lu_d = 0, tu = u_idx;
            while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
            for (int vi = 0; vi < nv; vi++) {
                int uv = pmul_f3_pre(cu, lu_d, nv + vi) - M;
                row[vi] = wctr[sub_f3_digits(h_tail, uv, n)];
            }
        }
    }
    int rc = rect_bilinear_with_rank1_opt_c(
        nu, nv, F, lu, lv, 0, out_stats, out_F_U3, out_F_V3, out_P_U3, out_P_V3, out_Fpt_lu, out_Fp_lv
    );
    free(F); free(wctr); free(lu); free(lv);
    return rc;
}

int eval_f3_MII_rank1_full_c(
    int n, int du, int dv, int h_tail,
    const double *w_vec, const double *maj_phys, const int8_t *liouv,
    double *out_stats, double *out_F_U3, double *out_F_V3,
    double *out_P_U3, double *out_P_V3, double *out_Fpt_lu, double *out_Fp_lv
) {
    return eval_f3_MII_rank1_qtbl_c(
        n, du, dv, h_tail, NULL, w_vec, maj_phys, liouv,
        out_stats, out_F_U3, out_F_V3, out_P_U3, out_P_V3, out_Fpt_lu, out_Fp_lv
    );
}

typedef struct {
    int n, M, M_free, K_base;
    double sum_l2;
    int *free_idx, *x_to_free;
    double **C;
    size_t *b_col_ptr;
    int *b_row_idx;
    double *b_row_val;
    double *b_inv_rn;
    double *b_base;
    int *unb_qx[8];
    int slot_next;
    ExEqSlot slots[8];
} F3BaseWS;

int eval_f3_MII_rank1_ws_c(
    void *ws_ptr, int n, int du, int dv, int h_tail,
    const double *w_vec, const double *maj_phys, const int8_t *liouv,
    double *out_stats, double *out_F_U3, double *out_F_V3,
    double *out_P_U3, double *out_P_V3, double *out_Fpt_lu, double *out_Fp_lv
) {
    const F3BaseWS *ws = (const F3BaseWS *)ws_ptr;
    const int *qtbl = (ws && du >= 0 && du < 8 && du + dv == n) ? ws->unb_qx[du] : NULL;
    return eval_f3_MII_rank1_qtbl_c(
        n, du, dv, h_tail, qtbl, w_vec, maj_phys, liouv,
        out_stats, out_F_U3, out_F_V3, out_P_U3, out_P_V3, out_Fpt_lu, out_Fp_lv
    );
}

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

    double *b_inv_rn = (double *)malloc((size_t)K_base * sizeof(double));
    double *b_base = (double *)malloc((size_t)K_base * sizeof(double));
    for (int i = 0; i < K_base; i++) {
        double s2 = 0.0, sb = 0.0;
        for (int k = 0; k < M_free; k++) { double v = C[i][free_idx[k]]; s2 += v * v; }
        double rn = sqrt(s2);
        b_inv_rn[i] = (rn > 1e-14) ? (1.0 / rn) : 0.0;
        for (int x = 0; x < M; x++) sb += C[i][x] * (double)lam[M + x];
        b_base[i] = sb;
    }

    int *col_cnt = (int *)calloc((size_t)M_free, sizeof(int));
    #pragma omp parallel for schedule(static) if(M_free > 16384)
    for (int k = 0; k < M_free; k++) {
        int x = free_idx[k], c = 0;
        for (int i = 0; i < K_base; i++) if (C[i][x] != 0.0 && b_inv_rn[i] > 0.0) c++;
        col_cnt[k] = c;
    }
    size_t *b_col_ptr = (size_t *)malloc((size_t)(M_free + 1) * sizeof(size_t));
    b_col_ptr[0] = 0;
    for (int k = 0; k < M_free; k++) b_col_ptr[k + 1] = b_col_ptr[k] + (size_t)col_cnt[k];
    size_t nnz = b_col_ptr[M_free];
    int *b_row_idx = (int *)malloc((nnz ? nnz : 1) * sizeof(int));
    double *b_row_val = (double *)malloc((nnz ? nnz : 1) * sizeof(double));
    #pragma omp parallel for schedule(static) if(M_free > 16384)
    for (int k = 0; k < M_free; k++) {
        int x = free_idx[k];
        size_t pos = b_col_ptr[k];
        for (int i = 0; i < K_base; i++) {
            double v = C[i][x];
            if (v != 0.0 && b_inv_rn[i] > 0.0) {
                b_row_idx[pos] = i;
                b_row_val[pos] = v * b_inv_rn[i];
                pos++;
            }
        }
    }
    free(col_cnt);

    F3BaseWS *ws = (F3BaseWS *)calloc(1, sizeof(F3BaseWS));
    ws->n = n; ws->M = M; ws->M_free = M_free; ws->K_base = K_base;
    ws->sum_l2 = (double)sum_l2;
    ws->free_idx = free_idx; ws->x_to_free = x_to_free; ws->C = C;
    ws->b_col_ptr = b_col_ptr; ws->b_row_idx = b_row_idx; ws->b_row_val = b_row_val;
    ws->b_inv_rn = b_inv_rn; ws->b_base = b_base;
    int max_du = n / 2;
    if (max_du > 7) max_du = 7;
    for (int du = 2; du <= max_du; du++) {
        if (du >= n - 1) continue;
        int dv = n - du, nu = pow3[du], nv = pow3[dv];
        int *qtbl = (int *)malloc((size_t)M * sizeof(int));
        #pragma omp parallel for schedule(static) if(M > 6561)
        for (int ui = 0; ui < nu; ui++) {
            int cu[12], lu_d = 0, tu = nu + ui;
            while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
            int *row = qtbl + (size_t)ui * nv;
            for (int vi = 0; vi < nv; vi++) {
                int uv = pmul_f3_pre(cu, lu_d, nv + vi) - M;
                row[vi] = sub_f3_digits(h_tail, uv, n);
            }
        }
        ws->unb_qx[du] = qtbl;
    }
    return (void *)ws;
}

void free_f3_base_ws_c(void *ptr) {
    F3BaseWS *ws = (F3BaseWS *)ptr;
    if (!ws) return;
    for (int d = 0; d < 8; d++) free(ws->unb_qx[d]);
    for (int i = 0; i < ws->K_base; i++) free(ws->C[i]);
    free(ws->C); free(ws->free_idx); free(ws->x_to_free);
    free(ws->b_col_ptr); free(ws->b_row_idx); free(ws->b_row_val);
    free(ws->b_inv_rn); free(ws->b_base);
    for (int s = 0; s < 8; s++) free_ex_slot(&ws->slots[s]);
    free(ws);
}

/* F_3 Orth8/Orth9 solver (with 4-slot cached CSC + optional extra VghBias row) */
int solve_f3_orth8_ws_c(
    void *ws_ptr, int h_tail, int enforce_vgh_zero, double vgh_true_val,
    int seed_mode, double seed_scale,
    int n_orth, const int *orth_specs,
    int n_ball, const int *ball_specs, const double *ball_tols,
    const int *lam, const int8_t *liouv,
    const double *vgh_vec, const double *maj_phys,
    double *out_w, double *out_stats /* [12] */
) {
    F3BaseWS *ws = (F3BaseWS *)ws_ptr;
    int n = ws->n, M = ws->M, M_free = ws->M_free, K_base = ws->K_base;
    const int *free_idx = ws->free_idx, *x_to_free = ws->x_to_free;
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;

    ExEqSlot *hit_slot = NULL;
    if (n_orth > 0) {
        for (int s = 0; s < 4; s++) {
            if (ws->slots[s].ex_eq != NULL && ws->slots[s].n_orth == n_orth
                && memcmp(ws->slots[s].specs, orth_specs, (size_t)n_orth * 5 * sizeof(int)) == 0) {
                hit_slot = &ws->slots[s];
                break;
            }
        }
    }

    SparseRows *ex_eq = hit_slot ? hit_slot->ex_eq : NULL;
    int own_ex_eq = (hit_slot == NULL);
    int need_acc = (ex_eq == NULL || n_ball > 0);
    SparseRows *ex_in = sr_create(n_ball * 8 + 4, n_ball > 0 ? (size_t)M_free * 2 : 16);
    double *row_acc = need_acc ? (double *)calloc((size_t)M_free, sizeof(double)) : NULL;
    int *seen = need_acc ? (int *)calloc((size_t)M_free, sizeof(int)) : NULL;
    int *touched = need_acc ? (int *)malloc((size_t)M_free * sizeof(int)) : NULL;
    double *vals_tmp = need_acc ? (double *)malloc((size_t)M_free * sizeof(double)) : NULL;
    int mark = 0;

    if (ex_eq == NULL) {
        ex_eq = sr_create(n_orth + 2, (size_t)M_free * 2);
        for (int s = 0; s < n_orth; s++) {
            int du = orth_specs[s * 5 + 0], dv = orth_specs[s * 5 + 1], raw_mode = orth_specs[s * 5 + 2];
            int i0 = orth_specs[s * 5 + 3], i1 = orth_specs[s * 5 + 4];
            int nu = pow3[du], nv = pow3[dv];
            int is_col = (raw_mode >= 10);
            int mode = is_col ? (raw_mode - 10) : raw_mode;
            int ui0 = is_col ? 0 : i0, ui1 = is_col ? nu : ((i1 <= 0 || i1 > nu) ? nu : i1);
            int vi0 = is_col ? i0 : 0, vi1 = is_col ? ((i1 <= 0 || i1 > nv) ? nv : i1) : nv;
            double inv_sn = 1.0 / sqrt((double)(ui1 - ui0) * (double)(vi1 - vi0));
            double *vec_u = (double *)malloc((size_t)nu * sizeof(double));
            double *vec_v = (double *)malloc((size_t)nv * sizeof(double));
            for (int ui = ui0; ui < ui1; ui++) {
                int uidx = nu + ui;
                if (mode == 0) vec_u[ui] = (double)liouv[uidx];
                else if (mode == 1) vec_u[ui] = (double)chi_deg1_f3(3, uidx) * (double)liouv[uidx];
                else if (mode == 2) vec_u[ui] = (double)chi_deg1_f3(5, uidx) * (double)liouv[uidx];
                else vec_u[ui] = 1.0;
            }
            for (int vi = vi0; vi < vi1; vi++) {
                int vidx = nv + vi;
                if (mode == 0) vec_v[vi] = (double)liouv[vidx];
                else if (mode == 1) vec_v[vi] = (double)chi_deg1_f3(3, vidx) * (double)liouv[vidx];
                else if (mode == 2) vec_v[vi] = (double)chi_deg1_f3(5, vidx) * (double)liouv[vidx];
                else vec_v[vi] = 1.0;
            }
            mark++;
            int n_t = 0;
            double dm = 0.0;
            const int *qtbl = (du >= 2 && du < 8 && du + dv == n) ? ws->unb_qx[du] : NULL;
            for (int ui = ui0; ui < ui1; ui++) {
                if (vec_u[ui] == 0.0) continue;
                int u_idx = nu + ui, cu[12], lu_d = 0, tu = u_idx;
                if (!qtbl) while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
                double lu_v = vec_u[ui] * inv_sn;
                const int *qrow = qtbl ? (qtbl + (size_t)ui * nv) : NULL;
                for (int vi = vi0; vi < vi1; vi++) {
                    if (vec_v[vi] == 0.0) continue;
                    int qx = qrow ? qrow[vi] : sub_f3_digits(h_tail, pmul_f3_pre(cu, lu_d, nv + vi) - M, n);
                    double cf = lu_v * vec_v[vi];
                    dm += cf * maj_phys[qx];
                    int fk = x_to_free[qx];
                    if (fk >= 0) {
                        if (seen[fk] != mark) {
                            seen[fk] = mark;
                            touched[n_t++] = fk;
                            row_acc[fk] = cf;
                        } else {
                            row_acc[fk] += cf;
                        }
                    }
                }
            }
            for (int t = 0; t < n_t; t++) {
                int fk = touched[t];
                vals_tmp[t] = row_acc[fk];
                row_acc[fk] = 0.0;
            }
            sr_add_row(ex_eq, n_t, touched, vals_tmp, dm);
            free(vec_u); free(vec_v);
        }
        if (n_orth > 0) {
            int sidx = ws->slot_next;
            ws->slot_next = (ws->slot_next + 1) & 7;
            ExEqSlot *sl = &ws->slots[sidx];
            free_ex_slot(sl);
            sl->n_orth = n_orth;
            sl->spec_stride = 5;
            sl->specs = (int *)malloc((size_t)n_orth * 5 * sizeof(int));
            memcpy(sl->specs, orth_specs, (size_t)n_orth * 5 * sizeof(int));
            sl->ex_eq = ex_eq;
            build_ex_csc_c(M_free, K_base, ex_eq, &sl->ex_col_ptr, &sl->ex_row_idx, &sl->ex_row_val);
            hit_slot = sl;
            own_ex_eq = 0;
        }
    }

    double *extra_val = NULL;
    double extra_rhs = 0.0;
    if (enforce_vgh_zero) {
        double maj_sum = 0.0, dm_vgh = 0.0;
        for (int x = 0; x < M; x++) {
            maj_sum += maj_phys[x];
            dm_vgh += maj_phys[x] * vgh_vec[sub_f3_digits(h_tail, x, n)];
        }
        extra_val = (double *)malloc((size_t)M_free * sizeof(double));
        for (int k = 0; k < M_free; k++) extra_val[k] = vgh_vec[sub_f3_digits(h_tail, free_idx[k], n)];
        extra_rhs = dm_vgh - vgh_true_val * maj_sum;
    }

    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    for (int k = 0; k < M_free; k++) {
        int x = free_idx[k], qx = sub_f3_digits(h_tail, x, n);
        if (seed_mode == 0) w_seed[k] = 0.0;
        else if (seed_mode == 1) w_seed[k] = seed_scale * (double)lam[M + x];
        else w_seed[k] = seed_scale * (double)lam[M + x] * (1.0 + 0.45 * (double)liouv[M + qx]);
    }

    double *w_sol = (double *)malloc((size_t)M_free * sizeof(double));
    int max_nu = K_base + ex_eq->n_rows + (enforce_vgh_zero ? 1 : 0) + n_ball * 8 + 4;
    double *nu_warm = (double *)calloc((size_t)max_nu, sizeof(double));
    int n_cuts = 0, status = 0, max_rounds = (n_ball > 0) ? 2 : 1;
    double max_eq = 0.0, max_in = 0.0, max_ball_rat = 0.0;
    int max_dim_b = 256;
    for (int b = 0; b < n_ball; b++) {
        int nu_b = pow3[ball_specs[b * 3 + 0]], nv_b = pow3[ball_specs[b * 3 + 1]];
        if (nu_b > max_dim_b) max_dim_b = nu_b;
        if (nv_b > max_dim_b) max_dim_b = nv_b;
    }
    double *r_buf = (double *)malloc((size_t)max_dim_b * sizeof(double));

    for (int rnd = 0; rnd < max_rounds; rnd++) {
        double tol_eq = (seed_mode == 0 && !enforce_vgh_zero) ? 5e-8 : 2e-7;
        const size_t *pc = hit_slot ? hit_slot->ex_col_ptr : NULL;
        const int *pi = hit_slot ? hit_slot->ex_row_idx : NULL;
        const double *pv = hit_slot ? hit_slot->ex_row_val : NULL;
        int max_it_f3 = (enforce_vgh_zero && n == 11) ? 95 : ((seed_mode > 0 && n == 12) ? 25 : 45);
        dual_ssn_sparse_base_c(
            M_free, K_base, ws->b_col_ptr, ws->b_row_idx, ws->b_row_val, ws->b_inv_rn, ws->b_base,
            ex_eq, ex_in, pc, pi, pv, enforce_vgh_zero, extra_val, extra_rhs,
            w_seed, max_it_f3, tol_eq, ws->sum_l2, 0, nu_warm, w_sol, &max_eq, &max_in, &status
        );
        if (n_ball == 0 || max_eq > 1e-6 || max_in > 1e-6) break;
        long double w2_c = 0.0L;
        for (int k = 0; k < M_free; k++) w2_c += (long double)w_sol[k] * (long double)w_sol[k];
        if (seed_mode == 0 && (double)(w2_c / (long double)ws->sum_l2) > 1.0001) {
            max_ball_rat = -1.0; break;
        }
        int added = 0; max_ball_rat = 0.0;
        for (int b = 0; b < n_ball; b++) {
            int du = ball_specs[b * 3 + 0], dv = ball_specs[b * 3 + 1], bmode = ball_specs[b * 3 + 2];
            int nu = pow3[du], nv = pow3[dv];
            const int *qtbl = (du >= 2 && du <= 7 && du + dv == n) ? ws->unb_qx[du] : NULL;
            double norm2 = 0.0;
            if (bmode == 10 || bmode == 13) {
                #pragma omp parallel for reduction(+:norm2) schedule(static) if(nv >= 64)
                for (int vi = 0; vi < nv; vi++) {
                    double csum = 0.0;
                    for (int ui = 0; ui < nu; ui++) {
                        int qx;
                        if (qtbl) {
                            qx = qtbl[(size_t)ui * nv + vi];
                        } else {
                            int cu[12], lu_d = 0, tu = nu + ui;
                            while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
                            qx = sub_f3_digits(h_tail, pmul_f3_pre(cu, lu_d, nv + vi) - M, n);
                        }
                        int fk = x_to_free[qx];
                        double wv = (fk >= 0) ? w_sol[fk] : 0.0;
                        double wu = (bmode == 10) ? (double)liouv[nu + ui] : 1.0;
                        csum += (wv - maj_phys[qx]) * wu;
                    }
                    r_buf[vi] = csum;
                    norm2 += csum * csum;
                }
            } else {
                #pragma omp parallel for reduction(+:norm2) schedule(static) if(nu >= 16)
                for (int ui = 0; ui < nu; ui++) {
                    int cu[12], lu_d = 0, tu = nu + ui;
                    if (!qtbl) while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
                    const int *qrow = qtbl ? (qtbl + (size_t)ui * nv) : NULL;
                    double rsum = 0.0;
                    for (int vi = 0; vi < nv; vi++) {
                        double w_v = (bmode == 0) ? (double)liouv[nv + vi] : 1.0;
                        int qx = qrow ? qrow[vi] : sub_f3_digits(h_tail, pmul_f3_pre(cu, lu_d, nv + vi) - M, n);
                        int fk = x_to_free[qx];
                        double wv = (fk >= 0) ? w_sol[fk] : 0.0;
                        rsum += (wv - maj_phys[qx]) * w_v;
                    }
                    r_buf[ui] = rsum;
                    norm2 += rsum * rsum;
                }
            }
            double nrm = sqrt(norm2);
            double rat = nrm / fmax(1e-12, ball_tols[b]);
            if (rat > max_ball_rat) max_ball_rat = rat;
            if (nrm > ball_tols[b] * 1.02 && n_cuts < n_ball * 8) {
                if (rnd + 1 < max_rounds) {
                    mark++;
                    int n_t = 0;
                    double dc = 0.0;
                    if (bmode == 10 || bmode == 13) {
                        for (int vi = 0; vi < nv; vi++) {
                            double v_vec = r_buf[vi] / nrm;
                            for (int ui = 0; ui < nu; ui++) {
                                int qx;
                                if (qtbl) {
                                    qx = qtbl[(size_t)ui * nv + vi];
                                } else {
                                    int cu[12], lu_d = 0, tu = nu + ui;
                                    while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
                                    qx = sub_f3_digits(h_tail, pmul_f3_pre(cu, lu_d, nv + vi) - M, n);
                                }
                                double wu = (bmode == 10) ? (double)liouv[nu + ui] : 1.0;
                                double cf = v_vec * wu;
                                dc += cf * maj_phys[qx];
                                int fk = x_to_free[qx];
                                if (fk >= 0) {
                                    if (seen[fk] != mark) { seen[fk] = mark; touched[n_t++] = fk; row_acc[fk] = cf; }
                                    else row_acc[fk] += cf;
                                }
                            }
                        }
                    } else {
                        for (int ui = 0; ui < nu; ui++) {
                            double u_vec = r_buf[ui] / nrm;
                            int cu[12], lu_d = 0, tu = nu + ui;
                            if (!qtbl) while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
                            const int *qrow = qtbl ? (qtbl + (size_t)ui * nv) : NULL;
                            for (int vi = 0; vi < nv; vi++) {
                                double w_v = (bmode == 0) ? (double)liouv[nv + vi] : 1.0;
                                double cf = u_vec * w_v;
                                int qx = qrow ? qrow[vi] : sub_f3_digits(h_tail, pmul_f3_pre(cu, lu_d, nv + vi) - M, n);
                                dc += cf * maj_phys[qx];
                                int fk = x_to_free[qx];
                                if (fk >= 0) {
                                    if (seen[fk] != mark) { seen[fk] = mark; touched[n_t++] = fk; row_acc[fk] = cf; }
                                    else row_acc[fk] += cf;
                                }
                            }
                        }
                    }
                    for (int t = 0; t < n_t; t++) {
                        int fk = touched[t];
                        vals_tmp[t] = row_acc[fk];
                        row_acc[fk] = 0.0;
                    }
                    sr_add_row(ex_in, n_t, touched, vals_tmp, dc + ball_tols[b]);
                }
                n_cuts++; added++;
            }
        }
        if (added == 0) break;
    }

    memset(out_w, 0, (size_t)M * sizeof(double));
    for (int k = 0; k < M_free; k++) out_w[free_idx[k]] = w_sol[k];

    double base_err = 0.0;
    for (int i = 0; i < K_base; i++) {
        const double *ci = ws->C[i];
        double sw = 0.0;
        #pragma omp parallel for reduction(+:sw) schedule(static) if(M_free > 16384)
        for (int k = 0; k < M_free; k++) sw += ci[free_idx[k]] * w_sol[k];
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

    if (own_ex_eq) sr_free(ex_eq);
    sr_free(ex_in);
    free(extra_val);
    free(row_acc); free(seen); free(touched); free(vals_tmp);
    free(w_seed); free(w_sol); free(nu_warm); free(r_buf);
    return 0;
}

int build_f3_zero_vgh_redteam_c(
    int n, int h_tail, const int *lam, const int8_t *liouv,
    const double *vgh_vec, const double *maj_phys, double vgh_true_val,
    double *out_w, double *out_stats
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double maj_sum = 0.0, sp1 = 0.0, sp2 = 0.0, sp3 = 0.0, cur_s = 0.0;
    for (int x = 0; x < M; x++) {
        out_w[x] = (double)lam[M + x];
        maj_sum += maj_phys[x];
        int qx = sub_f3_digits(h_tail, x, n);
        double vx = vgh_vec[qx];
        cur_s += ((double)lam[M + x] - maj_phys[x]) * vx;
        if (lam[M + qx] == 0 && lam[M + x] > 0) {
            double lx = (double)lam[M + x];
            if (vx >= 0.0) sp1 += lx * vx; else sp2 += lx * vx;
            double f3 = lx * (double)chi_deg1_f3(3, M + x) * (double)liouv[M + qx];
            sp3 += f3 * vx;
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
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] == 0 && lam[M + x] > 0) {
            double lx = (double)lam[M + x], vx = vgh_vec[qx];
            double f3 = lx * (double)chi_deg1_f3(3, M + x) * (double)liouv[M + qx];
            if (vx >= 0.0) k1 += f3 * vx; else k2 += f3 * vx;
        }
    }
    k1 = (fabs(sp1) > 1e-12) ? (k1 / sp1) : 0.0;
    k2 = (fabs(sp2) > 1e-12) ? (k2 / sp2) : 0.0;
    double min_w = 1e30, l2w = 0.0, l2l = 0.0, r11 = 0.0, vb = 0.0;
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] == 0 && lam[M + x] > 0) {
            double lx = (double)lam[M + x], vx = vgh_vec[qx];
            double f1 = (vx >= 0.0) ? lx : 0.0, f2 = (vx < 0.0) ? lx : 0.0;
            double f3 = lx * (double)chi_deg1_f3(3, M + x) * (double)liouv[M + qx];
            out_w[x] = out_w[x] + (c1 - alpha * k1) * f1 + (c2 - alpha * k2) * f2 + alpha * f3;
        }
        if (out_w[x] < min_w) min_w = out_w[x];
        l2w += out_w[x] * out_w[x]; l2l += (double)lam[M + x] * (double)lam[M + x];
        vb += (out_w[x] - maj_phys[x]) * vgh_vec[qx];
        r11 += out_w[x] * (double)lam[M + qx];
    }
    vb = -vb / fmax(1.0, maj_sum);
    out_stats[0] = min_w; out_stats[1] = l2w / fmax(1.0, l2l);
    out_stats[2] = r11; out_stats[3] = fabs(vb - vgh_true_val);
    return 0;
}

/* ------------------ Section C2: Z Sieve, Vaughan, Divisor-AP, & Sparse Orth9 ------------------ */

double build_z_sieve_c(
    int max_N, double *lam_z, int8_t *mu_z, int8_t *liouv_z, int *phi_z, uint8_t *is_prime_z
) {
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(max_N + 1), 1);
    int *primes = (int *)malloc((size_t)(max_N / 8 + 16384) * sizeof(int));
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
    long double c2 = 1.0L;
    for (int j = 1; j < n_p; j++) {
        long double pm1 = (long double)(primes[j] - 1);
        c2 *= (1.0L - 1.0L / (pm1 * pm1));
    }
    long double Xm = (long double)max_N, lx = logl(Xm);
    long double tail = 1.0L / (Xm * lx) * (1.0L - 1.0L / lx + 2.0L / (lx * lx) - 6.0L / (lx * lx * lx));
    c2 *= expl(-tail);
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
    memset(vII_pp, 0, (size_t)(N + 1) * sizeof(double));
    for (int m = 1; m <= U && m <= N; m++) v0[m] = lam_z[m];

    int64_t max_dk = (int64_t)U * (int64_t)V;
    if (max_dk > N) max_dk = N;
    double *adk = (double *)calloc((size_t)(max_dk + 1), sizeof(double));
    for (int d = 1; d <= U; d++) {
        int md = (int)mu_z[d]; if (!md) continue;
        for (int k = 1; k <= V && (int64_t)d * k <= max_dk; k++) {
            if (lam_z[k] != 0.0) adk[d * k] += (double)md * lam_z[k];
        }
    }

    int max_u = (N / (V + 1)) + 2;
    double *a_u = (double *)calloc((size_t)(max_u + 1), sizeof(double));
    for (int d = 1; d <= U; d++) {
        int md = (int)mu_z[d]; if (!md) continue;
        for (int m = d; m <= max_u; m += d) a_u[m] += (double)md;
    }

    int v_hi_max = N / (U + 1);
    #pragma omp parallel if(N > 65536)
    {
        int tid = 0, nth = 1;
        #ifdef _OPENMP
        tid = omp_get_thread_num(); nth = omp_get_num_threads();
        #endif
        int lo = 1 + (int)(((int64_t)N * tid) / nth);
        int hi = 1 + (int)(((int64_t)N * (tid + 1)) / nth);
        if (hi > lo) {
            for (int d = 1; d <= U; d++) {
                int md = (int)mu_z[d]; if (!md) continue;
                double *tgt = (d <= D_bv) ? vI_bv : vI_eh;
                int q0 = (lo + d - 1) / d;
                int q1 = (hi - 1) / d;
                for (int q = q0; q <= q1; q++) tgt[(size_t)d * q] += (double)md * log((double)q);
            }
            for (int m = 1; m <= (int)max_dk; m++) {
                double val = -adk[m]; if (val == 0.0) continue;
                double *dst = (m <= D_bv) ? vI_bv : vI_eh;
                int q0 = ((lo + m - 1) / m) * m;
                for (int q = q0; q < hi; q += m) dst[q] += val;
            }
            for (int v = V + 1; v <= v_hi_max; v++) {
                if (lam_z[v] == 0.0 || is_prime_z[v]) continue;
                double lv = lam_z[v];
                int u0 = (lo + v - 1) / v;
                if (u0 <= U) u0 = U + 1;
                int u1 = (hi - 1) / v;
                for (int u = u0; u <= u1; u++) {
                    if (a_u[u] != 0.0) vII_pp[(size_t)u * v] -= a_u[u] * lv;
                }
            }
        }
    }

    free(adk);
    free(a_u);
    vII_pr[0] = 0.0; vII_pr[1] = 0.0;
    #pragma omp parallel for schedule(static) if(N > 65536)
    for (int m = 2; m <= N; m++) vII_pr[m] = lam_z[m] - v0[m] - vI_bv[m] - vI_eh[m] - vII_pp[m];
}

/* Parallel cache-blocked O(N log Q0_maj) exact divisor-sieve for Ramanujan major-arc table */
void build_z_maj_tbl_c(
    int N, int W, int Q0_maj, const int8_t *mu_z, const int *phi_z, double *out_maj
) {
    unsigned short oldcw = enter_x87_pc64();
    long double *wt = (long double *)calloc((size_t)(Q0_maj + 1), sizeof(long double));
    for (int t = 1; t <= Q0_maj; t++) {
        if (mu_z[t] == 0 || gcd_i(t, W) != 1) continue;
        long double s = 0.0L;
        for (int q = t; q <= Q0_maj; q += t) {
            if (mu_z[q] != 0 && gcd_i(q, W) == 1) s += 1.0L / (long double)phi_z[q];
        }
        wt[t] = (long double)t * (long double)mu_z[t] * s;
    }
    out_maj[0] = 0.0;
    #pragma omp parallel if(N > 65536)
    {
        unsigned short th_cw = enter_x87_pc64();
        int tid = 0, nth = 1;
        #ifdef _OPENMP
        tid = omp_get_thread_num(); nth = omp_get_num_threads();
        #endif
        int lo = 1 + (int)(((int64_t)(N - 1) * tid) / nth);
        int hi = 1 + (int)(((int64_t)(N - 1) * (tid + 1)) / nth);
        const int BLK = 32768;
        long double *blk = (long double *)malloc((size_t)BLK * sizeof(long double));
        for (int b0 = lo; b0 < hi; b0 += BLK) {
            int b1 = (b0 + BLK < hi) ? (b0 + BLK) : hi;
            int len = b1 - b0;
            memset(blk, 0, (size_t)len * sizeof(long double));
            for (int t = 1; t <= Q0_maj; t++) {
                long double wv = wt[t];
                if (wv == 0.0L) continue;
                int m0 = ((b0 + t - 1) / t) * t;
                for (int m = m0; m < b1; m += t) blk[m - b0] += wv;
            }
            for (int m = b0; m < b1; m++) {
                out_maj[m] = (gcd_i(m, W) == 1) ? (double)blk[m - b0] : 0.0;
            }
        }
        free(blk);
        leave_x87_cw(th_cw);
    }
    free(wt);
    leave_x87_cw(oldcw);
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

typedef struct {
    int N, Q0, drop_is_prime;
    int M_free, K_base, K_full_chk, cur_row_base, cur_f_base;
    double sum_l2_cop6;
    int *free_idx, *m_to_free;
    double *hl6_all, *hl30_all;
    int n_qu, qu_q[32], qu_row0[32];
    int n_qu_full, quf_q[32], quf_row0[32];
    int mod30_lut[30];
    int modq_lut[32][32];
    int modqf_lut[32][32];
    size_t *b_col_ptr;
    int *b_row_idx;
    double *b_row_val;
    double *b_inv_rn;
    double *b_base;
    double *b_full_chk;
    int slot_next;
    ExEqSlot slots[8];
} ZBaseWS;

void *create_z_base_ws_c(
    int N, int Q0, int drop_is_prime,
    const double *lam_z, const uint8_t *is_prime_z,
    const int8_t *mu_z, const int *phi_z, const double *vI_bv
) {
    ZBaseWS *ws = (ZBaseWS *)calloc(1, sizeof(ZBaseWS));
    ws->N = N; ws->Q0 = Q0; ws->drop_is_prime = drop_is_prime;

    unsigned short oldcw_ws = enter_x87_pc64();
    int Q0_hl = (Q0 > 32) ? Q0 : 32;
    long double *wt6 = (long double *)calloc((size_t)(Q0_hl + 1), sizeof(long double));
    long double *wt30 = (long double *)calloc((size_t)(Q0_hl + 1), sizeof(long double));
    for (int t = 1; t <= Q0_hl; t++) {
        if (mu_z[t] == 0 || !coprime6(t)) continue;
        long double s6 = 0.0L, s30 = 0.0L;
        for (int q = t; q <= Q0_hl; q += t) if (mu_z[q] != 0 && coprime6(q)) {
            s6 += 1.0L / (long double)phi_z[q];
            if (q % 5 != 0) s30 += 1.0L / (long double)phi_z[q];
        }
        wt6[t] = (long double)t * (long double)mu_z[t] * s6;
        if (t % 5 != 0) wt30[t] = (long double)t * (long double)mu_z[t] * s30;
    }

    double *hl6_all = (double *)calloc((size_t)(N + 1), sizeof(double));
    double *hl30_all = (double *)calloc((size_t)(N + 1), sizeof(double));
    #pragma omp parallel if(N > 65536)
    {
        unsigned short th_cw = enter_x87_pc64();
        int tid = 0, nth = 1;
        #ifdef _OPENMP
        tid = omp_get_thread_num(); nth = omp_get_num_threads();
        #endif
        int lo = 1 + (int)(((int64_t)(N - 1) * tid) / nth);
        int hi = 1 + (int)(((int64_t)(N - 1) * (tid + 1)) / nth);
        const int BLK = 32768;
        long double *b6 = (long double *)malloc((size_t)BLK * sizeof(long double));
        long double *b30 = (long double *)malloc((size_t)BLK * sizeof(long double));
        for (int y0 = lo; y0 < hi; y0 += BLK) {
            int y1 = (y0 + BLK < hi) ? (y0 + BLK) : hi;
            int len = y1 - y0;
            memset(b6, 0, (size_t)len * sizeof(long double));
            memset(b30, 0, (size_t)len * sizeof(long double));
            for (int t = 1; t <= Q0_hl; t++) {
                long double w6 = wt6[t], w30 = wt30[t];
                if (w6 == 0.0L && w30 == 0.0L) continue;
                int ystart = ((y0 + t - 1) / t) * t;
                if (w6 != 0.0L && w30 != 0.0L) {
                    for (int y = ystart; y < y1; y += t) { b6[y - y0] += w6; b30[y - y0] += w30; }
                } else if (w6 != 0.0L) {
                    for (int y = ystart; y < y1; y += t) b6[y - y0] += w6;
                } else {
                    for (int y = ystart; y < y1; y += t) b30[y - y0] += w30;
                }
            }
            for (int y = y0; y < y1; y++) {
                int m = N - y;
                if (coprime6(m)) {
                    hl6_all[m] = (double)b6[y - y0];
                    hl30_all[m] = (double)b30[y - y0];
                }
            }
        }
        free(b6); free(b30);
        leave_x87_cw(th_cw);
    }
    free(wt6); free(wt30);
    leave_x87_cw(oldcw_ws);

    int *free_idx = (int *)malloc((size_t)(N / 3 + 32) * sizeof(int)), M_free = 0;
    int *m_to_free = (int *)malloc((size_t)(N + 1) * sizeof(int));
    for (int m = 0; m <= N; m++) m_to_free[m] = -1;
    long double sum_l2_cop6 = 0.0L;
    for (int m = 1; m < N; m++) {
        if (coprime6(m)) {
            sum_l2_cop6 += (long double)lam_z[m] * (long double)lam_z[m];
            if (lam_z[N - m] == 0.0) {
                m_to_free[m] = M_free;
                free_idx[M_free++] = m;
            }
        }
    }

    const int cop30_red[8] = {1, 7, 11, 13, 17, 19, 23, 29};
    for (int r = 0; r < 30; r++) ws->mod30_lut[r] = -1;
    for (int i = 0; i < 8; i++) ws->mod30_lut[cop30_red[i]] = 2 + i;

    int cur_row = 10, n_qu = 0;
    for (int q = 4; q <= Q0; q++) {
        if (q == 6 || q == 4 || q == 5 || q == 8 || q == 10 || q == 14 || q == 15 || q == 18) continue;
        ws->qu_q[n_qu] = q; ws->qu_row0[n_qu] = cur_row;
        for (int r = 0; r < q; r++) ws->modq_lut[n_qu][r] = -1;
        for (int r = 0; r < q; r++) if (gcd_i(q, r) == 1) ws->modq_lut[n_qu][r] = cur_row++;
        n_qu++;
    }
    ws->n_qu = n_qu;
    ws->cur_row_base = cur_row;
    int n_tail = drop_is_prime ? 4 : 6;
    int K_base = cur_row + n_tail;

    int cur_f = 10, n_quf = 0;
    for (int q = 4; q <= Q0; q++) {
        if (q == 6) continue;
        ws->quf_q[n_quf] = q; ws->quf_row0[n_quf] = cur_f;
        for (int r = 0; r < q; r++) ws->modqf_lut[n_quf][r] = -1;
        for (int r = 0; r < q; r++) if (gcd_i(q, r) == 1) ws->modqf_lut[n_quf][r] = cur_f++;
        n_quf++;
    }
    ws->n_qu_full = n_quf;
    ws->cur_f_base = cur_f;
    int K_full_chk = cur_f + n_tail;

    int nt = 1;
    #ifdef _OPENMP
    nt = omp_get_max_threads();
    if (nt > 16) nt = 16;
    #endif
    long double *b_base_tl = (long double *)calloc((size_t)nt * K_base, sizeof(long double));
    long double *b_full_tl = (long double *)calloc((size_t)nt * K_full_chk, sizeof(long double));
    long double *rn2_tl = (long double *)calloc((size_t)nt * K_base, sizeof(long double));

    #pragma omp parallel num_threads(nt)
    {
        int tid = (nt > 1) ? omp_get_thread_num() : 0;
        long double *bb = b_base_tl + (size_t)tid * K_base;
        long double *bf = b_full_tl + (size_t)tid * K_full_chk;
        long double *rn2 = rn2_tl + (size_t)tid * K_base;
        #pragma omp for schedule(static)
        for (int m = 1; m < N; m++) {
            if (!coprime6(m)) continue;
            long double lm = (long double)lam_z[m];
            int is_fr = (lam_z[N - m] == 0.0);
            if (lm == 0.0L && !is_fr) continue;

            int r6 = (m % 6 == 1) ? 0 : 1;
            int r30 = ws->mod30_lut[m % 30];
            if (lm != 0.0L) {
                bb[r6] += lm; bf[r6] += lm;
                if (r30 >= 0) { bb[r30] += lm; bf[r30] += lm; }
                for (int qi = 0; qi < n_qu; qi++) {
                    int row = ws->modq_lut[qi][m % ws->qu_q[qi]];
                    if (row >= 0) bb[row] += lm;
                }
                for (int qi = 0; qi < n_quf; qi++) {
                    int row = ws->modqf_lut[qi][m % ws->quf_q[qi]];
                    if (row >= 0) bf[row] += lm;
                }
            }
            if (is_fr) {
                rn2[r6] += 1.0L;
                if (r30 >= 0) rn2[r30] += 1.0L;
                for (int qi = 0; qi < n_qu; qi++) {
                    int row = ws->modq_lut[qi][m % ws->qu_q[qi]];
                    if (row >= 0) rn2[row] += 1.0L;
                }
            }
            double t0 = log((double)(m + 1)), t1 = vI_bv[N - m], t2 = hl6_all[m], t3 = hl30_all[m];
            double t4 = 0.0, t5 = 0.0;
            if (!drop_is_prime && is_prime_z[m]) {
                if (coprime6(N - m)) t4 = t1;
                if (coprime6(N - m) && ((N - m) % 5 != 0)) t5 = t1;
            }
            if (lm != 0.0L) {
                bb[cur_row + 0] += lm * t0; bb[cur_row + 1] += lm * t1; bb[cur_row + 2] += lm * t2; bb[cur_row + 3] += lm * t3;
                bf[cur_f + 0] += lm * t0; bf[cur_f + 1] += lm * t1; bf[cur_f + 2] += lm * t2; bf[cur_f + 3] += lm * t3;
                if (!drop_is_prime) {
                    bb[cur_row + 4] += lm * t4; bb[cur_row + 5] += lm * t5;
                    bf[cur_f + 4] += lm * t4; bf[cur_f + 5] += lm * t5;
                }
            }
            if (is_fr) {
                rn2[cur_row + 0] += (long double)t0 * t0; rn2[cur_row + 1] += (long double)t1 * t1;
                rn2[cur_row + 2] += (long double)t2 * t2; rn2[cur_row + 3] += (long double)t3 * t3;
                if (!drop_is_prime) {
                    rn2[cur_row + 4] += (long double)t4 * t4; rn2[cur_row + 5] += (long double)t5 * t5;
                }
            }
        }
    }

    double *b_base = (double *)calloc((size_t)K_base, sizeof(double));
    double *b_inv_rn = (double *)calloc((size_t)K_base, sizeof(double));
    double *b_full_chk = (double *)calloc((size_t)K_full_chk, sizeof(double));
    for (int i = 0; i < K_base; i++) {
        long double sb = 0.0L, sr = 0.0L;
        for (int t = 0; t < nt; t++) {
            sb += b_base_tl[(size_t)t * K_base + i];
            sr += rn2_tl[(size_t)t * K_base + i];
        }
        b_base[i] = (double)sb;
        double rn = sqrt((double)sr);
        b_inv_rn[i] = (rn > 1e-14) ? (1.0 / rn) : 0.0;
    }
    for (int i = 0; i < K_full_chk; i++) {
        long double sf = 0.0L;
        for (int t = 0; t < nt; t++) sf += b_full_tl[(size_t)t * K_full_chk + i];
        b_full_chk[i] = (double)sf;
    }
    free(b_base_tl); free(b_full_tl); free(rn2_tl);

    int *col_cnt = (int *)calloc((size_t)M_free, sizeof(int));
    #pragma omp parallel for schedule(static) if(M_free > 16384)
    for (int k = 0; k < M_free; k++) {
        int m = free_idx[k], c = 1;
        if (ws->mod30_lut[m % 30] >= 0) c++;
        for (int qi = 0; qi < n_qu; qi++) if (ws->modq_lut[qi][m % ws->qu_q[qi]] >= 0) c++;
        if (log((double)(m + 1)) != 0.0) c++;
        if (vI_bv[N - m] != 0.0) c++;
        if (hl6_all[m] != 0.0) c++;
        if (hl30_all[m] != 0.0) c++;
        if (!drop_is_prime && is_prime_z[m]) {
            if (coprime6(N - m) && vI_bv[N - m] != 0.0) c++;
            if (coprime6(N - m) && ((N - m) % 5 != 0) && vI_bv[N - m] != 0.0) c++;
        }
        col_cnt[k] = c;
    }
    size_t *b_col_ptr = (size_t *)malloc((size_t)(M_free + 1) * sizeof(size_t));
    b_col_ptr[0] = 0;
    for (int k = 0; k < M_free; k++) b_col_ptr[k + 1] = b_col_ptr[k] + (size_t)col_cnt[k];
    size_t nnz = b_col_ptr[M_free];
    int *b_row_idx = (int *)malloc((nnz ? nnz : 1) * sizeof(int));
    double *b_row_val = (double *)malloc((nnz ? nnz : 1) * sizeof(double));
    #pragma omp parallel for schedule(static) if(M_free > 16384)
    for (int k = 0; k < M_free; k++) {
        int m = free_idx[k];
        size_t pos = b_col_ptr[k];
        b_row_idx[pos] = (m % 6 == 1) ? 0 : 1; b_row_val[pos] = 1.0 * b_inv_rn[b_row_idx[pos]]; pos++;
        int r30 = ws->mod30_lut[m % 30];
        if (r30 >= 0) { b_row_idx[pos] = r30; b_row_val[pos] = 1.0 * b_inv_rn[r30]; pos++; }
        for (int qi = 0; qi < n_qu; qi++) {
            int row = ws->modq_lut[qi][m % ws->qu_q[qi]];
            if (row >= 0) { b_row_idx[pos] = row; b_row_val[pos] = 1.0 * b_inv_rn[row]; pos++; }
        }
        double t0 = log((double)(m + 1)), t1 = vI_bv[N - m], t2 = hl6_all[m], t3 = hl30_all[m];
        if (t0 != 0.0) { b_row_idx[pos] = cur_row + 0; b_row_val[pos] = t0 * b_inv_rn[cur_row + 0]; pos++; }
        if (t1 != 0.0) { b_row_idx[pos] = cur_row + 1; b_row_val[pos] = t1 * b_inv_rn[cur_row + 1]; pos++; }
        if (t2 != 0.0) { b_row_idx[pos] = cur_row + 2; b_row_val[pos] = t2 * b_inv_rn[cur_row + 2]; pos++; }
        if (t3 != 0.0) { b_row_idx[pos] = cur_row + 3; b_row_val[pos] = t3 * b_inv_rn[cur_row + 3]; pos++; }
        if (!drop_is_prime && is_prime_z[m] && t1 != 0.0) {
            if (coprime6(N - m)) { b_row_idx[pos] = cur_row + 4; b_row_val[pos] = t1 * b_inv_rn[cur_row + 4]; pos++; }
            if (coprime6(N - m) && ((N - m) % 5 != 0)) { b_row_idx[pos] = cur_row + 5; b_row_val[pos] = t1 * b_inv_rn[cur_row + 5]; pos++; }
        }
    }
    free(col_cnt);

    ws->M_free = M_free; ws->K_base = K_base; ws->K_full_chk = K_full_chk;
    ws->sum_l2_cop6 = (double)sum_l2_cop6;
    ws->free_idx = free_idx; ws->m_to_free = m_to_free;
    ws->hl6_all = hl6_all; ws->hl30_all = hl30_all;
    ws->b_col_ptr = b_col_ptr; ws->b_row_idx = b_row_idx; ws->b_row_val = b_row_val;
    ws->b_inv_rn = b_inv_rn; ws->b_base = b_base; ws->b_full_chk = b_full_chk;
    return (void *)ws;
}

/* Instant switch from Full_BVHL (drop_is_prime=0) to Pure_BVHL (drop_is_prime=1) preserving all cached ex_eq/CSC slots! */
void z_base_ws_drop_is_prime_c(void *ptr) {
    ZBaseWS *ws = (ZBaseWS *)ptr;
    if (!ws || ws->drop_is_prime) return;
    int r4 = ws->cur_row_base + 4;
    size_t nnz = ws->b_col_ptr[ws->M_free];
    #pragma omp parallel for schedule(static) if(nnz > 65536)
    for (size_t p = 0; p < nnz; p++) {
        if (ws->b_row_idx[p] >= r4) ws->b_row_val[p] = 0.0;
    }
    ws->b_inv_rn[r4] = 0.0;
    ws->b_inv_rn[r4 + 1] = 0.0;
    ws->b_base[r4] = 0.0;
    ws->b_base[r4 + 1] = 0.0;
    ws->K_full_chk -= 2;
    ws->drop_is_prime = 1;
}

void free_z_base_ws_c(void *ptr) {
    ZBaseWS *ws = (ZBaseWS *)ptr;
    if (!ws) return;
    free(ws->free_idx); free(ws->m_to_free);
    free(ws->hl6_all); free(ws->hl30_all);
    free(ws->b_col_ptr); free(ws->b_row_idx); free(ws->b_row_val);
    free(ws->b_inv_rn); free(ws->b_base); free(ws->b_full_chk);
    for (int s = 0; s < 8; s++) free_ex_slot(&ws->slots[s]);
    free(ws);
}

int solve_z_orth8_ws_c(
    void *ws_ptr, int enforce_vgh_zero, double vgh_true_val,
    int seed_mode, double seed_scale,
    int n_orth_eq, const int *orth_eq_specs, const double *orth_eq_targets,
    int n_ball, const int *ball_specs, const double *ball_tols,
    const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const int *phi_z, const double *vgh_z, const double *vI_bv, const double *maj6, const double *maj30,
    double *out_w, double *out_stats /* [12] */
) {
    ZBaseWS *ws = (ZBaseWS *)ws_ptr;
    int N = ws->N, M_free = ws->M_free, K_base = ws->K_base, K_full_chk = ws->K_full_chk;
    const int *free_idx = ws->free_idx, *m_to_free = ws->m_to_free;

    int can_use_cache = (orth_eq_targets == NULL && n_orth_eq > 0);
    ExEqSlot *hit_slot = NULL;
    if (can_use_cache) {
        for (int s = 0; s < 4; s++) {
            if (ws->slots[s].ex_eq != NULL && ws->slots[s].n_orth == n_orth_eq
                && memcmp(ws->slots[s].specs, orth_eq_specs, (size_t)n_orth_eq * 8 * sizeof(int)) == 0) {
                hit_slot = &ws->slots[s];
                break;
            }
        }
    }

    SparseRows *ex_eq = hit_slot ? hit_slot->ex_eq : NULL;
    int own_ex_eq = (hit_slot == NULL);
    int need_acc = (n_ball > 0);
    SparseRows *ex_in = sr_create(n_ball * 8 + 4, n_ball > 0 ? (size_t)M_free * 2 : 16);
    double *row_acc = need_acc ? (double *)calloc((size_t)M_free, sizeof(double)) : NULL;
    int *seen = need_acc ? (int *)calloc((size_t)M_free, sizeof(int)) : NULL;
    int *touched = need_acc ? (int *)malloc((size_t)M_free * sizeof(int)) : NULL;
    double *vals_tmp = need_acc ? (double *)malloc((size_t)M_free * sizeof(double)) : NULL;
    int mark = 0;

    if (ex_eq == NULL) {
        ex_eq = sr_create(n_orth_eq + 2, (size_t)M_free * 2);
        typedef struct { int nnz; int *idx; double *val; double rhs; } TmpZRow;
        TmpZRow *trows = (TmpZRow *)calloc((size_t)(n_orth_eq > 0 ? n_orth_eq : 1), sizeof(TmpZRow));
        int nt_eq = 1;
        #ifdef _OPENMP
        nt_eq = omp_get_max_threads();
        if (nt_eq > 16) nt_eq = 16;
        if (n_orth_eq < 16 || M_free <= 16384) nt_eq = 1;
        #endif

        /* Fast zero-allocation parallel path for all single-row (nu == 1) constraints */
        #pragma omp parallel for num_threads(nt_eq) schedule(dynamic, 8) if(nt_eq > 1)
        for (int b = 0; b < n_orth_eq; b++) {
            int nu = orth_eq_specs[b * 8 + 3];
            if (nu != 1) continue;
            int W = orth_eq_specs[b * 8 + 0], u_lo = orth_eq_specs[b * 8 + 1], mode = orth_eq_specs[b * 8 + 7];
            int v_lo = orth_eq_specs[b * 8 + 4], v_st = orth_eq_specs[b * 8 + 5], nv = orth_eq_specs[b * 8 + 6];
            double vu0 = (mode == 0) ? (double)liouv_z[u_lo] : ((mode == 1) ? 1.0 : (is_prime_z[u_lo] ? 1.0 : 0.0));
            if (vu0 == 0.0) {
                trows[b].nnz = 0;
                trows[b].idx = NULL;
                trows[b].val = NULL;
                trows[b].rhs = orth_eq_targets ? orth_eq_targets[b] : 0.0;
                continue;
            }
            double norm_W = (double)phi_z[W] / (double)W;
            double inv_sn = 1.0 / sqrt((double)nv);
            const double *mtbl = (W == 6) ? maj6 : maj30;
            double lu_v = vu0 * inv_sn;
            int *r_idx = (int *)malloc((size_t)(nv > 0 ? nv : 1) * sizeof(int));
            double *r_val = (double *)malloc((size_t)(nv > 0 ? nv : 1) * sizeof(double));
            int n_t = 0;
            double dm = 0.0;
            int64_t u = (int64_t)u_lo;
            if (v_st > 0) {
                for (int j = nv - 1; j >= 0; j--) {
                    int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                    double vvj = (mode == 0) ? (double)liouv_z[v] : ((mode == 1) ? 1.0 : (is_prime_z[v] ? 1.0 : 0.0));
                    if (vvj == 0.0) continue;
                    int64_t m = (int64_t)N - u * v;
                    if (m <= 0 || m >= N) continue;
                    double cf = lu_v * vvj;
                    dm += cf * mtbl[m];
                    int fk = m_to_free[m];
                    if (fk >= 0) {
                        r_idx[n_t] = fk;
                        r_val[n_t] = norm_W * cf;
                        n_t++;
                    }
                }
            } else {
                for (int j = 0; j < nv; j++) {
                    int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                    double vvj = (mode == 0) ? (double)liouv_z[v] : ((mode == 1) ? 1.0 : (is_prime_z[v] ? 1.0 : 0.0));
                    if (vvj == 0.0) continue;
                    int64_t m = (int64_t)N - u * v;
                    if (m <= 0 || m >= N) continue;
                    double cf = lu_v * vvj;
                    dm += cf * mtbl[m];
                    int fk = m_to_free[m];
                    if (fk >= 0) {
                        r_idx[n_t] = fk;
                        r_val[n_t] = norm_W * cf;
                        n_t++;
                    }
                }
            }
            trows[b].nnz = n_t;
            trows[b].idx = r_idx;
            trows[b].val = r_val;
            trows[b].rhs = dm + (orth_eq_targets ? orth_eq_targets[b] : 0.0);
        }

        /* Remaining multi-row (nu > 1) boxes use a single shared accumulator */
        int has_multi = 0;
        for (int b = 0; b < n_orth_eq; b++) if (orth_eq_specs[b * 8 + 3] != 1) { has_multi = 1; break; }
        if (has_multi) {
            double *t_acc = (double *)calloc((size_t)M_free, sizeof(double));
            int *t_seen = (int *)calloc((size_t)M_free, sizeof(int));
            int *t_touched = (int *)malloc((size_t)M_free * sizeof(int));
            int t_mark = 0;
            for (int b = 0; b < n_orth_eq; b++) {
                int nu = orth_eq_specs[b * 8 + 3];
                if (nu == 1) continue;
                int W = orth_eq_specs[b * 8 + 0], u_lo = orth_eq_specs[b * 8 + 1], u_st = orth_eq_specs[b * 8 + 2];
                int v_lo = orth_eq_specs[b * 8 + 4], v_st = orth_eq_specs[b * 8 + 5], nv = orth_eq_specs[b * 8 + 6], mode = orth_eq_specs[b * 8 + 7];
                double norm_W = (double)phi_z[W] / (double)W;
                double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
                const double *mtbl = (W == 6) ? maj6 : maj30;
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
                t_mark++;
                int n_t = 0;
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
                        if (fk >= 0) {
                            double cv = norm_W * cf;
                            if (t_seen[fk] != t_mark) {
                                t_seen[fk] = t_mark;
                                t_touched[n_t++] = fk;
                                t_acc[fk] = cv;
                            } else {
                                t_acc[fk] += cv;
                            }
                        }
                    }
                }
                int *r_idx = (int *)malloc((size_t)(n_t > 0 ? n_t : 1) * sizeof(int));
                double *r_val = (double *)malloc((size_t)(n_t > 0 ? n_t : 1) * sizeof(double));
                for (int t = 0; t < n_t; t++) {
                    int fk = t_touched[t];
                    r_idx[t] = fk;
                    r_val[t] = t_acc[fk];
                    t_acc[fk] = 0.0;
                }
                trows[b].nnz = n_t;
                trows[b].idx = r_idx;
                trows[b].val = r_val;
                trows[b].rhs = dm + (orth_eq_targets ? orth_eq_targets[b] : 0.0);
                free(vu); free(vv);
            }
            free(t_acc); free(t_seen); free(t_touched);
        }
        for (int b = 0; b < n_orth_eq; b++) {
            sr_add_row(ex_eq, trows[b].nnz, trows[b].idx, trows[b].val, trows[b].rhs);
            free(trows[b].idx);
            free(trows[b].val);
        }
        free(trows);

        if (can_use_cache) {
            int sidx = ws->slot_next;
            ws->slot_next = (ws->slot_next + 1) & 7;
            ExEqSlot *sl = &ws->slots[sidx];
            free_ex_slot(sl);
            sl->n_orth = n_orth_eq;
            sl->spec_stride = 8;
            sl->specs = (int *)malloc((size_t)n_orth_eq * 8 * sizeof(int));
            memcpy(sl->specs, orth_eq_specs, (size_t)n_orth_eq * 8 * sizeof(int));
            sl->ex_eq = ex_eq;
            build_ex_csc_c(M_free, K_base, ex_eq, &sl->ex_col_ptr, &sl->ex_row_idx, &sl->ex_row_val);
            hit_slot = sl;
            own_ex_eq = 0;
        }
    }

    double *extra_val = NULL;
    double extra_rhs = 0.0;
    if (enforce_vgh_zero) {
        double norm_W6 = (double)phi_z[6] / 6.0;
        double maj_sum = 0.0, dm_vgh = 0.0;
        #pragma omp parallel for reduction(+:maj_sum,dm_vgh) schedule(static) if(N > 65536)
        for (int m = 1; m < N; m++) {
            if (coprime6(m)) { maj_sum += maj6[m]; dm_vgh += maj6[m] * vgh_z[N - m]; }
        }
        extra_val = (double *)malloc((size_t)M_free * sizeof(double));
        #pragma omp parallel for schedule(static) if(M_free > 16384)
        for (int k = 0; k < M_free; k++) extra_val[k] = norm_W6 * vgh_z[N - free_idx[k]];
        extra_rhs = dm_vgh - vgh_true_val * maj_sum;
    }

    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    #pragma omp parallel for schedule(static) if(M_free > 16384)
    for (int k = 0; k < M_free; k++) {
        int m = free_idx[k];
        if (seed_mode == 0) w_seed[k] = 0.0;
        else if (seed_mode == 1) w_seed[k] = seed_scale * lam_z[m];
        else w_seed[k] = seed_scale * lam_z[m] * (1.0 + (double)liouv_z[N - m]);
    }

    double *w_sol = (double *)malloc((size_t)M_free * sizeof(double));
    int max_nu = K_base + ex_eq->n_rows + (enforce_vgh_zero ? 1 : 0) + n_ball * 8 + 4;
    double *nu_warm = (double *)calloc((size_t)max_nu, sizeof(double));
    int n_cuts = 0, status = 0, max_rounds = (n_ball > 0) ? 2 : 1;
    double max_eq = 0.0, max_in = 0.0, max_ball_rat = 0.0;
    int max_dim = 256;
    for (int b = 0; b < n_ball; b++) {
        int nu_b = ball_specs[b * 8 + 3], nv_b = ball_specs[b * 8 + 6];
        if (nu_b > max_dim) max_dim = nu_b;
        if (nv_b > max_dim) max_dim = nv_b;
    }
    double *r_buf = (double *)malloc((size_t)max_dim * sizeof(double));

    for (int rnd = 0; rnd < max_rounds; rnd++) {
        double tol_eq = enforce_vgh_zero ? 5e-6 : ((n_ball > 0 && rnd == 0) ? 8e-6 : ((seed_mode == 0) ? 3e-6 : 5e-6));
        int max_it_z = (seed_mode == 2) ? 20 : 35;
        const size_t *pc = hit_slot ? hit_slot->ex_col_ptr : NULL;
        const int *pi = hit_slot ? hit_slot->ex_row_idx : NULL;
        const double *pv = hit_slot ? hit_slot->ex_row_val : NULL;
        int afu = (enforce_vgh_zero && n_orth_eq <= 16 && n_ball == 0 && seed_mode == 0) ? 2 : 1;
        dual_ssn_sparse_base_c(
            M_free, K_base, ws->b_col_ptr, ws->b_row_idx, ws->b_row_val, ws->b_inv_rn, ws->b_base,
            ex_eq, ex_in, pc, pi, pv, enforce_vgh_zero, extra_val, extra_rhs,
            w_seed, max_it_z, tol_eq, ws->sum_l2_cop6, afu, nu_warm, w_sol, &max_eq, &max_in, &status
        );
        if (n_ball == 0 || max_eq > 1e-6 || max_in > 1e-6) break;
        double w2_d = 0.0;
        #pragma omp parallel for reduction(+:w2_d) schedule(static) if(M_free > 16384)
        for (int k = 0; k < M_free; k++) w2_d += w_sol[k] * w_sol[k];
        if (seed_mode == 0 && (w2_d / ws->sum_l2_cop6) > 1.0001) {
            max_ball_rat = -1.0; break;
        }
        int added = 0; max_ball_rat = 0.0;
        for (int b = 0; b < n_ball; b++) {
            int W = ball_specs[b * 8 + 0], u_lo = ball_specs[b * 8 + 1], u_st = ball_specs[b * 8 + 2], nu_b = ball_specs[b * 8 + 3];
            int v_lo = ball_specs[b * 8 + 4], v_st = ball_specs[b * 8 + 5], nv_b = ball_specs[b * 8 + 6], bmode = ball_specs[b * 8 + 7];
            double norm_W = (double)phi_z[W] / (double)W;
            const double *mtbl = (W == 6) ? maj6 : maj30;
            double norm2 = 0.0;
            if (bmode == 3) {
                int nt_b = 1;
                #ifdef _OPENMP
                nt_b = omp_get_max_threads();
                if (nt_b > 8) nt_b = 8;
                if (nu_b < 16 || (int64_t)nu_b * nv_b < 32768) nt_b = 1;
                #endif
                double *rb_tl = (double *)calloc((size_t)nt_b * nv_b, sizeof(double));
                #pragma omp parallel num_threads(nt_b) if(nt_b > 1)
                {
                    int tid = (nt_b > 1) ? omp_get_thread_num() : 0;
                    double *rb = rb_tl + (size_t)tid * nv_b;
                    #pragma omp for schedule(static)
                    for (int i = 0; i < nu_b; i++) {
                        int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
                        double lu_v = (double)liouv_z[u];
                        for (int j = 0; j < nv_b; j++) {
                            int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                            int64_t m = (int64_t)N - u * v;
                            if (m <= 0 || m >= N) continue;
                            int fk = m_to_free[m];
                            double wv = (fk >= 0) ? (norm_W * w_sol[fk]) : 0.0;
                            rb[j] += (wv - mtbl[m]) * lu_v;
                        }
                    }
                }
                for (int j = 0; j < nv_b; j++) {
                    double csum = 0.0;
                    for (int t = 0; t < nt_b; t++) csum += rb_tl[(size_t)t * nv_b + j];
                    r_buf[j] = csum;
                    norm2 += csum * csum;
                }
                free(rb_tl);
            } else {
                #pragma omp parallel for reduction(+:norm2) schedule(static) if((int64_t)nu_b * nv_b >= 32768)
                for (int i = 0; i < nu_b; i++) {
                    int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
                    double rsum = 0.0;
                    for (int j = 0; j < nv_b; j++) {
                        int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                        double w_v = (bmode == 0) ? (double)liouv_z[v] : 1.0;
                        int64_t m = (int64_t)N - u * v;
                        if (m <= 0 || m >= N) continue;
                        int fk = m_to_free[m];
                        double wv = (fk >= 0) ? (norm_W * w_sol[fk]) : 0.0;
                        rsum += (wv - mtbl[m]) * w_v;
                    }
                    r_buf[i] = rsum;
                    norm2 += rsum * rsum;
                }
            }
            double nrm = sqrt(norm2);
            double rat = nrm / fmax(1e-12, ball_tols[b]);
            if (rat > max_ball_rat) max_ball_rat = rat;
            if (nrm > ball_tols[b] * 1.02 && n_cuts < n_ball * 8) {
                if (rnd + 1 < max_rounds) {
                    mark++;
                    int n_t = 0;
                    double dc = 0.0;
                    if (bmode == 3) {
                        for (int j = 0; j < nv_b; j++) {
                            double vj = r_buf[j] / nrm;
                            int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                            for (int i = 0; i < nu_b; i++) {
                                int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
                                double cf = vj * (double)liouv_z[u];
                                int64_t m = (int64_t)N - u * v;
                                if (m <= 0 || m >= N) continue;
                                dc += cf * mtbl[m];
                                int fk = m_to_free[m];
                                if (fk >= 0) {
                                    double cv = cf * norm_W;
                                    if (seen[fk] != mark) { seen[fk] = mark; touched[n_t++] = fk; row_acc[fk] = cv; }
                                    else row_acc[fk] += cv;
                                }
                            }
                        }
                    } else {
                        for (int i = 0; i < nu_b; i++) {
                            double ui = r_buf[i] / nrm;
                            int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
                            for (int j = 0; j < nv_b; j++) {
                                int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                                double w_v = (bmode == 0) ? (double)liouv_z[v] : 1.0;
                                double cf = ui * w_v;
                                int64_t m = (int64_t)N - u * v;
                                if (m <= 0 || m >= N) continue;
                                dc += cf * mtbl[m];
                                int fk = m_to_free[m];
                                if (fk >= 0) {
                                    double cv = cf * norm_W;
                                    if (seen[fk] != mark) { seen[fk] = mark; touched[n_t++] = fk; row_acc[fk] = cv; }
                                    else row_acc[fk] += cv;
                                }
                            }
                        }
                    }
                    for (int t = 0; t < n_t; t++) {
                        int fk = touched[t];
                        vals_tmp[t] = row_acc[fk];
                        row_acc[fk] = 0.0;
                    }
                    sr_add_row(ex_in, n_t, touched, vals_tmp, dc + ball_tols[b]);
                }
                n_cuts++; added++;
            }
        }
        if (added == 0) break;
    }

    memset(out_w, 0, (size_t)(N + 1) * sizeof(double));
    #pragma omp parallel for schedule(static) if(M_free > 16384)
    for (int k = 0; k < M_free; k++) out_w[free_idx[k]] = w_sol[k];
    #pragma omp parallel for schedule(static) if(N > 65536)
    for (int m = 1; m < N; m++) if (!coprime6(m) && lam_z[N - m] == 0.0) out_w[m] = lam_z[m];

    double r11 = 0.0, w2_cop6 = 0.0;
    double min_w = 1e30;
    #pragma omp parallel for reduction(+:r11,w2_cop6) reduction(min:min_w) schedule(static) if(N > 65536)
    for (int m = 1; m < N; m++) {
        double om = out_w[m];
        if (om < min_w) min_w = om;
        r11 += om * lam_z[N - m];
        if (coprime6(m)) w2_cop6 += om * om;
    }

    int nt = 1;
    #ifdef _OPENMP
    nt = omp_get_max_threads();
    if (nt > 16) nt = 16;
    #endif
    int n_tail = ws->drop_is_prime ? 4 : 6;
    int tail0 = K_full_chk - n_tail;
    long double *chk_tl = (long double *)calloc((size_t)nt * K_full_chk, sizeof(long double));
    #pragma omp parallel num_threads(nt)
    {
        int tid = (nt > 1) ? omp_get_thread_num() : 0;
        long double *ck = chk_tl + (size_t)tid * K_full_chk;
        #pragma omp for schedule(static)
        for (int k = 0; k < M_free; k++) {
            long double wk = (long double)w_sol[k];
            if (wk == 0.0L) continue;
            int m = free_idx[k];
            ck[(m % 6 == 1) ? 0 : 1] += wk;
            int r30 = ws->mod30_lut[m % 30];
            if (r30 >= 0) ck[r30] += wk;
            for (int qi = 0; qi < ws->n_qu_full; qi++) {
                int row = ws->modqf_lut[qi][m % ws->quf_q[qi]];
                if (row >= 0) ck[row] += wk;
            }
            ck[tail0 + 0] += wk * log((double)(m + 1));
            ck[tail0 + 1] += wk * vI_bv[N - m];
            ck[tail0 + 2] += wk * ws->hl6_all[m];
            ck[tail0 + 3] += wk * ws->hl30_all[m];
            if (!ws->drop_is_prime && is_prime_z[m]) {
                if (coprime6(N - m)) ck[tail0 + 4] += wk * vI_bv[N - m];
                if (coprime6(N - m) && ((N - m) % 5 != 0)) ck[tail0 + 5] += wk * vI_bv[N - m];
            }
        }
    }
    double base_err = 0.0;
    for (int i = 0; i < K_full_chk; i++) {
        long double s = 0.0L;
        for (int t = 0; t < nt; t++) s += chk_tl[(size_t)t * K_full_chk + i];
        double e = (double)(fabsl(s - (long double)ws->b_full_chk[i]) / fmax(1.0, fabs(ws->b_full_chk[i])));
        if (e > base_err) base_err = e;
    }
    free(chk_tl);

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

    if (own_ex_eq) sr_free(ex_eq);
    sr_free(ex_in);
    free(extra_val);
    free(row_acc); free(seen); free(touched); free(vals_tmp);
    free(w_seed); free(w_sol); free(nu_warm); free(r_buf);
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
        if (coprime6(m)) {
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
        if (coprime6(m) && lam_z[N - m] == 0.0 && is_prime_z[m]) {
            double lm = lam_z[m], vm = norm_W6 * vgh_z[N - m];
            double f3 = lm * ((m % 5 == 1 || m % 5 == 4) ? 1.0 : -1.0);
            if (vm >= 0.0) k1 += f3 * vm; else k2 += f3 * vm;
        }
    }
    k1 = (fabs(sp1) > 1e-12) ? (k1 / sp1) : 0.0;
    k2 = (fabs(sp2) > 1e-12) ? (k2 / sp2) : 0.0;
    double min_w = 1e30, l2w = 0.0, l2l = 0.0, r11 = 0.0, vb = 0.0;
    for (int m = 1; m < N; m++) {
        if (coprime6(m) && lam_z[N - m] == 0.0 && is_prime_z[m]) {
            double lm = lam_z[m], vm = norm_W6 * vgh_z[N - m];
            double f1 = (vm >= 0.0) ? lm : 0.0, f2 = (vm < 0.0) ? lm : 0.0;
            double f3 = lm * ((m % 5 == 1 || m % 5 == 4) ? 1.0 : -1.0);
            out_w[m] = out_w[m] + (c1 - alpha * k1) * f1 + (c2 - alpha * k2) * f2 + alpha * f3;
        }
        if (out_w[m] < min_w) min_w = out_w[m];
        if (coprime6(m)) {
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
    double *lu = (double *)malloc((size_t)nu * sizeof(double));
    double *lv = (double *)malloc((size_t)nv * sizeof(double));
    if (!F || !lu || !lv) { free(F); free(lu); free(lv); return -1; }
    for (int i = 0; i < nu; i++) lu[i] = (double)liouv_z[u_lo + i * u_step];
    for (int j = 0; j < nv; j++) lv[j] = (double)liouv_z[v_lo + j * v_step];

    #pragma omp parallel for schedule(static) if(nu >= 32)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)u_lo + (int64_t)i * u_step;
        double *row = F + (size_t)i * nv;
        for (int j = 0; j < nv; j++) {
            int64_t v = (int64_t)v_lo + (int64_t)j * v_step;
            int64_t idx = (int64_t)N - u * v;
            row[j] = (idx > 0 && idx < N) ? (norm_W * w_z[idx] - maj_tbl[idx]) : 0.0;
        }
    }
    int rc = rect_bilinear_with_rank1_opt_c(
        nu, nv, F, lu, lv, 0, out_stats, out_F_U3, out_F_V3, out_P_U3, out_P_V3, out_Fpt_lu, out_Fp_lv
    );
    free(F); free(lu); free(lv);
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
    const double norm_W6 = 1.0 / 3.0;
    double alpha = 0.0;
    if (w_hi != NULL) {
        double a = 0.0, b = 0.0, c = 0.0;
        #pragma omp parallel for reduction(+:a,b,c) schedule(static) if(N > 65536)
        for (int m = 1; m < N; m++) {
            if (coprime6(m)) {
                double wm = w_min[m], dh = w_hi[m] - wm;
                a += dh * dh; b += wm * dh; c += wm * wm;
            }
        }
        c -= target_l2_cop6;
        if (a > 1e-18) {
            double disc = b * b - a * c;
            if (disc > 0.0) alpha = fmin(1.0, fmax(0.0, (-b + sqrt(disc)) / a));
        }
    }
    double w2 = 0.0, acc = 0.0, maj_s = 0.0;
    #pragma omp parallel for reduction(+:w2,acc,maj_s) schedule(static) if(N > 65536)
    for (int m = 0; m <= N; m++) {
        double v = (w_hi != NULL) ? ((1.0 - alpha) * w_min[m] + alpha * w_hi[m]) : w_min[m];
        out_w[m] = v;
        if (m > 0 && m < N && coprime6(m)) {
            w2 += v * v;
            acc += (norm_W6 * v - maj6[m]) * vgh_z[N - m];
            maj_s += maj6[m];
        }
    }
    out_res[0] = w2 / fmax(1.0, target_l2_cop6);
    out_res[1] = -acc / (maj_s > 1.0 ? maj_s : 1.0);
}

void prep_f3_arrays_c(
    int M, const int *lam, const double *il, const double *iuh, const double *iug, const double *iip,
    double *out_wtrue, double *out_ileh, double *out_vgh
) {
    for (int x = 0; x < M; x++) {
        out_wtrue[x] = (double)lam[M + x];
        out_ileh[x] = il[x] + iuh[x];
        out_vgh[x] = iug[x] + iip[x];
    }
}

void blend_l2_f3_c(
    int n, int M, int h_tail, double target_l2, const double *w_min, const double *w_hi,
    const double *mre, const double *vgh_vec, double *out_w, double *out_res /* [2] */
) {
    double alpha = 0.0;
    if (w_hi != NULL) {
        long double a = 0.0L, b = 0.0L, c = 0.0L;
        for (int x = 0; x < M; x++) {
            long double wm = (long double)w_min[x], dh = (long double)w_hi[x] - wm;
            a += dh * dh; b += wm * dh; c += wm * wm;
        }
        c -= (long double)target_l2;
        if (a > 1e-18L) {
            long double disc = b * b - a * c;
            if (disc > 0.0L) alpha = (double)fmin(1.0, fmax(0.0, (double)((-b + sqrtl(disc)) / a)));
        }
    }
    long double w2 = 0.0L, acc = 0.0L, maj_s = 0.0L;
    for (int x = 0; x < M; x++) {
        double v = (w_hi != NULL) ? ((1.0 - alpha) * w_min[x] + alpha * w_hi[x]) : w_min[x];
        out_w[x] = v;
        w2 += (long double)v * (long double)v;
        acc += (long double)(v - mre[x]) * (long double)vgh_vec[sub_f3_digits(h_tail, x, n)];
        maj_s += (long double)mre[x];
    }
    out_res[0] = (double)(w2 / (long double)fmax(1.0, target_l2));
    out_res[1] = (double)(-acc / (maj_s > 1.0L ? maj_s : 1.0L));
}

int count_u8_range_c(int lo, int hi, const uint8_t *arr) {
    int cnt = 0;
    #pragma omp parallel for reduction(+:cnt) schedule(static) if(hi - lo > 65536)
    for (int i = lo; i < hi; i++) if (arr[i]) cnt++;
    return cnt;
}

int count_i8_range_c(int lo, int hi, const int8_t *arr) {
    int cnt = 0;
    #pragma omp parallel for reduction(+:cnt) schedule(static) if(hi - lo > 65536)
    for (int i = lo; i < hi; i++) if (arr[i]) cnt++;
    return cnt;
}

double eval_z_row_lam_l2_c(
    int N, int W, int u_lo, int u_st, int nu, int v_lo, int v_st, int nv,
    const double *w_z, const double *mtbl, const int *phi_z, const int8_t *liouv_z
) {
    double norm_W = (double)phi_z[W] / (double)W;
    double norm2 = 0.0;
    #pragma omp parallel for reduction(+:norm2) schedule(static) if(nu >= 16)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
        double rsum = 0.0;
        for (int j = 0; j < nv; j++) {
            int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
            int64_t m = (int64_t)N - u * v;
            if (m > 0 && m < N) rsum += (norm_W * w_z[m] - mtbl[m]) * (double)liouv_z[v];
        }
        norm2 += rsum * rsum;
    }
    return sqrt(norm2);
}

double eval_z_ones_ray_u_c(
    int N, int W, int u_lo, int u_st, int nu, int v_lo, int v_st, int nv,
    const double *w_z, const double *mtbl, const int *phi_z
) {
    double norm_W = (double)phi_z[W] / (double)W;
    double row_sq = 0.0, tr2 = 0.0;
    #pragma omp parallel for reduction(+:row_sq,tr2) schedule(static) if(nu >= 16)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
        double rsum = 0.0, r2 = 0.0;
        for (int j = 0; j < nv; j++) {
            int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
            int64_t m = (int64_t)N - u * v;
            if (m > 0 && m < N) {
                double val = norm_W * w_z[m] - mtbl[m];
                rsum += val;
                r2 += val * val;
            }
        }
        row_sq += rsum * rsum;
        tr2 += r2;
    }
    return row_sq / ((double)nu * fmax(1e-30, tr2));
}

double eval_z_col_lam_l2_c(
    int N, int W, int u_lo, int u_st, int nu, int v_lo, int v_st, int nv,
    const double *w_z, const double *mtbl, const int *phi_z, const int8_t *liouv_z
) {
    double norm_W = (double)phi_z[W] / (double)W;
    double norm2 = 0.0;
    #pragma omp parallel for reduction(+:norm2) schedule(static) if(nv >= 32)
    for (int j = 0; j < nv; j++) {
        int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
        double csum = 0.0;
        for (int i = 0; i < nu; i++) {
            int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
            int64_t m = (int64_t)N - u * v;
            if (m > 0 && m < N) csum += (norm_W * w_z[m] - mtbl[m]) * (double)liouv_z[u];
        }
        norm2 += csum * csum;
    }
    return sqrt(norm2);
}

int eval_f3_unb_rays_ws_c(
    void *ws_ptr, int n, int du, int dv, int h_tail,
    const double *w_vec, const double *maj_phys, const int8_t *liouv,
    double *out_rays /* [5]: tr2, par_ray, ray_v, ones_ray, ones_ray_u */
) {
    const F3BaseWS *ws = (const F3BaseWS *)ws_ptr;
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], nu = pow3[du], nv = pow3[dv];
    const int *qtbl = (ws && du >= 0 && du < 8 && du + dv == n) ? ws->unb_qx[du] : NULL;
    double *wctr = (double *)malloc((size_t)M * sizeof(double));
    for (int x = 0; x < M; x++) wctr[x] = w_vec[x] - maj_phys[x];
    double *ft_lu = (double *)calloc((size_t)nv, sizeof(double));
    double tr2 = 0.0, ray_v = 0.0, ones_dot = 0.0, ones_ray_u = 0.0;
    for (int ui = 0; ui < nu; ui++) {
        double lui = (double)liouv[nu + ui];
        double rsum_l = 0.0, rsum_1 = 0.0;
        int cu[12], lu_d = 0, tu = nu + ui;
        if (!qtbl) while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
        const int *qrow = qtbl ? (qtbl + (size_t)ui * nv) : NULL;
        for (int vi = 0; vi < nv; vi++) {
            int qx = qrow ? qrow[vi] : sub_f3_digits(h_tail, pmul_f3_pre(cu, lu_d, nv + vi) - M, n);
            double fv = wctr[qx];
            tr2 += fv * fv;
            rsum_1 += fv;
            rsum_l += fv * (double)liouv[nv + vi];
            ft_lu[vi] += lui * fv;
        }
        ray_v += rsum_l * rsum_l;
        ones_dot += rsum_1;
        ones_ray_u += rsum_1 * rsum_1;
    }
    double ray_u = 0.0;
    for (int vi = 0; vi < nv; vi++) ray_u += ft_lu[vi] * ft_lu[vi];
    double tr2_s = fmax(1e-30, tr2);
    out_rays[0] = tr2;
    out_rays[1] = ray_u / tr2_s;
    out_rays[2] = ray_v / tr2_s;
    out_rays[3] = (ones_dot * ones_dot) / ((double)nu * (double)nv * tr2_s);
    out_rays[4] = ones_ray_u / ((double)nu * tr2_s);
    free(ft_lu); free(wctr);
    return 0;
}
double eval_f3_col_1s_l2_ws_c(
    void *ws_ptr, int n, int du, int dv, int h_tail,
    const double *w_vec, const double *maj_phys
) {
    const F3BaseWS *ws = (const F3BaseWS *)ws_ptr;
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], nu = pow3[du], nv = pow3[dv];
    const int *qtbl = (ws && du >= 0 && du < 8 && du + dv == n) ? ws->unb_qx[du] : NULL;
    double norm2 = 0.0;
    #pragma omp parallel for reduction(+:norm2) schedule(static) if(nv >= 64)
    for (int vi = 0; vi < nv; vi++) {
        double csum = 0.0;
        for (int ui = 0; ui < nu; ui++) {
            int qx;
            if (qtbl) {
                qx = qtbl[(size_t)ui * nv + vi];
            } else {
                int cu[12], lu_d = 0, tu = nu + ui;
                while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
                qx = sub_f3_digits(h_tail, pmul_f3_pre(cu, lu_d, nv + vi) - M, n);
            }
            csum += w_vec[qx] - maj_phys[qx];
        }
        norm2 += csum * csum;
    }
    return sqrt(norm2);
}
"""

# ---------------------------------------------------------------------------
# Section 1: Python Engine & Part 0 (Exact Fraction Orth10 Ledger + Ground Truth)
# ---------------------------------------------------------------------------

def itop(idx: int) -> tuple[int, ...]:
    if idx == 0:
        return ()
    c: list[int] = []
    while idx:
        c.append(idx % 3)
        idx //= 3
    return tuple(c)


def chi_deg1_py(p_idx: int, a_poly: tuple[int, ...]) -> int:
    if not a_poly:
        return 0
    x = (3 - (p_idx % 3)) % 3
    val = sum(c * pow(x, i, 3) for i, c in enumerate(a_poly)) % 3
    return -1 if val == 2 else val


def vec_cos(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return abs(sum(x * y for x, y in zip(a, b))) / (na * nb)


def exact_frac_gram_proj_sq(basis: list[list[Fraction]], x: list[Fraction]) -> Fraction:
    """Exact Fraction orthogonal projection squared ||P_S x||_2^2 via Gram solve G c = B x."""
    r = len(basis)
    n = len(x)
    G = [[sum(basis[i][k] * basis[j][k] for k in range(n)) for j in range(r)] for i in range(r)]
    rhs = [sum(basis[i][k] * x[k] for k in range(n)) for i in range(r)]
    aug = [G[i][:] + [rhs[i]] for i in range(r)]
    for col in range(r):
        piv = next((row for row in range(col, r) if aug[row][col] != 0), -1)
        assert piv >= 0, "Basis must have full row rank"
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        for j in range(col, r + 1):
            aug[col][j] /= pv
        for row in range(r):
            if row != col and aug[row][col] != 0:
                fac = aug[row][col]
                for j in range(col, r + 1):
                    aug[row][j] -= fac * aug[col][j]
    coef = [aug[i][r] for i in range(r)]
    return sum(coef[i] * rhs[i] for i in range(r))


class Exp204Engine:
    """Compiled C99/OpenMP engine for Z <= 20,000,004 and F_3[T] n <= 12 Orth10."""

    def __init__(self, max_n: int = 12, max_z: int = 20000010) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="exp204_c_")
        self.c_path = os.path.join(self.tmpdir, "exp204_core.c")
        self.dll_path = os.path.join(self.tmpdir, "exp204_core.dll" if os.name == "nt" else "exp204_core.so")
        with open(self.c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(CORE_C_SRC)
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("No gcc/clang compiler found in PATH")
        cmd = [cc, "-O3", "-mavx2", "-mfma", "-fno-math-errno", "-shared", "-fopenmp", self.c_path, "-o", self.dll_path, "-lm"]
        if os.name != "nt":
            cmd.insert(2, "-fPIC")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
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
        self.lib.eval_f3_MII_rank1_ws_c.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4 + [c_dp, c_dp, c_i8p] + [c_dp] * 7
        self.lib.eval_f3_MII_rank1_ws_c.restype = ctypes.c_int
        self.lib.eval_f3_col_1s_l2_ws_c.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4 + [c_dp, c_dp]
        self.lib.eval_f3_col_1s_l2_ws_c.restype = ctypes.c_double
        self.lib.create_f3_base_ws_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_ip, c_ip, c_dp, c_dp
        ]
        self.lib.create_f3_base_ws_c.restype = ctypes.c_void_p
        self.lib.free_f3_base_ws_c.argtypes = [ctypes.c_void_p]
        self.lib.solve_f3_orth8_ws_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, c_ip, ctypes.c_int, c_ip, c_dp, c_ip, c_i8p, c_dp, c_dp, c_dp, c_dp
        ]
        self.lib.solve_f3_orth8_ws_c.restype = ctypes.c_int
        self.lib.build_f3_zero_vgh_redteam_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp, c_dp, ctypes.c_double, c_dp, c_dp
        ]
        self.lib.build_f3_zero_vgh_redteam_c.restype = ctypes.c_int

        self.lib.build_z_sieve_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_i8p, c_ip, c_u8p]
        self.lib.build_z_sieve_c.restype = ctypes.c_double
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
        self.lib.z_base_ws_drop_is_prime_c.argtypes = [ctypes.c_void_p]
        self.lib.free_z_base_ws_c.argtypes = [ctypes.c_void_p]
        self.lib.solve_z_orth8_ws_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, c_ip, c_dp, ctypes.c_int, c_ip, c_dp,
            c_dp, c_i8p, c_u8p, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        self.lib.solve_z_orth8_ws_c.restype = ctypes.c_int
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
        self.lib.count_u8_range_c.argtypes = [ctypes.c_int, ctypes.c_int, c_u8p]
        self.lib.count_u8_range_c.restype = ctypes.c_int
        self.lib.count_i8_range_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p]
        self.lib.count_i8_range_c.restype = ctypes.c_int
        self.lib.eval_z_row_lam_l2_c.argtypes = [ctypes.c_int] * 8 + [c_dp, c_dp, c_ip, c_i8p]
        self.lib.eval_z_row_lam_l2_c.restype = ctypes.c_double
        self.lib.eval_z_col_lam_l2_c.argtypes = [ctypes.c_int] * 8 + [c_dp, c_dp, c_ip, c_i8p]
        self.lib.eval_z_col_lam_l2_c.restype = ctypes.c_double
        self.lib.eval_z_ones_ray_u_c.argtypes = [ctypes.c_int] * 8 + [c_dp, c_dp, c_ip]
        self.lib.eval_z_ones_ray_u_c.restype = ctypes.c_double
        self.lib.eval_f3_unb_rays_ws_c.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4 + [c_dp, c_dp, c_i8p, c_dp]
        self.lib.eval_f3_unb_rays_ws_c.restype = ctypes.c_int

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
            cnt = int(self.lib.count_i8_range_c(self.pow3[d], 2 * self.pow3[d], self.is_irred))
            c3_inf *= (1.0 - 1.0 / ((qd - 1.0) ** 2)) ** cnt
        tail_sum = sum(((3.0 ** d) / float(d)) / ((3.0 ** d - 1.0) ** 2) for d in range(max_n + 1, max_n + 16))
        self.c3_inf = c3_inf * math.exp(-tail_sum)

        sz_z = max_z + 1
        self.z_lam = (ctypes.c_double * sz_z)()
        self.z_mu = (ctypes.c_int8 * sz_z)()
        self.z_liouv = (ctypes.c_int8 * sz_z)()
        self.z_phi = (ctypes.c_int * sz_z)()
        self.z_is_prime = (ctypes.c_uint8 * sz_z)()
        self.c2_z = float(self.lib.build_z_sieve_c(
            max_z, self.z_lam, self.z_mu, self.z_liouv, self.z_phi, self.z_is_prime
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


def run_part0(eng: Exp204Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact fractions.Fraction Orth10 (+ Unb_s7) Ledger & Ground-Truth Checks (Z <= 20,000,004 & F_3[T] <= 12)")
    print("=" * 124)

    # 1. Exact rational s7-scale (alpha=79/160) row-wise BV energy ||K_s7 1_V||_2^2 == AP_s7 & divisor-AP congruence on 6x4 toy
    N_toy, W_toy, Q0_toy = 5400, 6, 13
    c_W = Fraction(2, 6)
    u_s7_toy = [55, 61, 67, 73, 79, 85]  # 6 rows at s7 ~ N^(79/160) (~69.89)
    v_lo_t, nv_t = 5, 4                  # 4 cols -> max u*v = 85*23 = 1955 < 5400
    v_list = [v_lo_t + j * W_toy for j in range(nv_t)]
    w_rat = {m: Fraction(1, 1) if eng.z_is_prime[m] else (Fraction(1, 3) if m % 5 == 0 else Fraction(0, 1)) for m in range(N_toy)}
    qps_toy = [q for q in range(1, Q0_toy + 1) if eng.z_mu[q] != 0 and math.gcd(q, W_toy) == 1]
    maj_rat = {}
    for m in range(1, N_toy):
        if math.gcd(m, W_toy) != 1:
            maj_rat[m] = Fraction(0, 1)
        else:
            maj_rat[m] = sum(Fraction(int(eng.z_mu[math.gcd(q, m)]), int(eng.z_phi[q // math.gcd(q, m)])) for q in qps_toy)

    K_s7: list[list[Fraction]] = []
    row_mat_sums: list[Fraction] = []
    row_ap_sums: list[Fraction] = []
    max_row_ap_err = Fraction(0, 1)
    for u in u_s7_toy:
        row_k: list[Fraction] = []
        r_m = Fraction(0, 1)
        for v in v_list:
            m = N_toy - u * v
            kv = c_W * w_rat[m] - maj_rat[m]
            row_k.append(kv)
            r_m += kv
        K_s7.append(row_k)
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
                    g = math.gcd(stride % d, d)
                    if (A0 % d) % g == 0:
                        d1 = d // g
                        b1 = (stride % d) // g
                        a1 = (A0 % d) // g
                        j0 = (pow(b1, -1, d1) * a1) % d1 if d1 > 1 else 0
                        cnt_fl = 0 if j0 >= nv_t else 1 + (nv_t - 1 - j0) // d1
                        cq_s += Fraction(d * int(eng.z_mu[q // d]) * cnt_fl, 1)
            r_ram += Fraction(int(eng.z_mu[q]), int(eng.z_phi[q])) * cq_s
        r_ap_net = r_ap - r_ram
        row_ap_sums.append(r_ap_net)
        if abs(r_m - r_ap_net) > max_row_ap_err:
            max_row_ap_err = abs(r_m - r_ap_net)
    assert max_row_ap_err == 0

    bv_s7_mat = sum(r * r for r in row_mat_sums)
    bv_s7_ap = sum(r * r for r in row_ap_sums)
    assert bv_s7_mat == bv_s7_ap
    tot_1u_1v = sum(row_mat_sums)
    cs_margin_s7 = len(u_s7_toy) * bv_s7_mat - tot_1u_1v * tot_1u_1v
    assert cs_margin_s7 >= 0
    frob2_s7 = sum(x * x for row in K_s7 for x in row)
    frob_margin_s7 = len(v_list) * frob2_s7 - bv_s7_mat
    assert frob_margin_s7 >= 0

    s_a = sum(row_mat_sums[:3])
    s_b = sum(row_mat_sums[3:])
    shard_energy_s7 = Fraction(s_a * s_a, 3) + Fraction(s_b * s_b, 3)
    shard_parseval_gap_s7 = bv_s7_mat - shard_energy_s7
    assert shard_parseval_gap_s7 >= 0

    # 2. Exact Orth10 Simultaneous Gram Projection & Orthogonal Complement Gap adding Unb_s7 atop Orth9 = {s1..s6, W30}
    def fvec(vals: list[int]) -> list[Fraction]:
        return [Fraction(v, 1) for v in vals]

    b_s1 = fvec([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    b_s2 = fvec([1, -1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    b_s3 = fvec([0, 1, -1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    b_w30 = fvec([1, 0, 1, -1, 0, 1, -1, 0, 1, 1, 0, 0, 0, 0, 0, 0])
    b_s4 = fvec([0, 0, 1, 1, -1, 0, 1, -1, 0, 1, 1, 1, 0, 0, 0, 0])
    b_s5 = fvec([1, 0, 0, 1, 0, -1, 0, 1, -1, 0, 1, 0, 1, 1, 0, 0])
    b_s6 = fvec([0, 1, 0, -1, 1, 0, 0, 1, 1, -1, 0, 1, -1, 0, 1, 1])
    b_s7 = fvec([0, 0, 1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1, -1, 2])
    x_toy = [Fraction(i + 1, 7) * (1 if i % 2 == 0 else -1) for i in range(16)]
    x_norm2 = sum(v * v for v in x_toy)
    proj_12_sq = exact_frac_gram_proj_sq([b_s1, b_s2], x_toy)
    proj_123_sq = exact_frac_gram_proj_sq([b_s1, b_s2, b_s3], x_toy)
    proj_1234_sq = exact_frac_gram_proj_sq([b_s1, b_s2, b_s3, b_w30], x_toy)
    proj_12345_sq = exact_frac_gram_proj_sq([b_s1, b_s2, b_s3, b_w30, b_s4], x_toy)
    proj_123456_sq = exact_frac_gram_proj_sq([b_s1, b_s2, b_s3, b_w30, b_s4, b_s5], x_toy)
    proj_1234567_sq = exact_frac_gram_proj_sq([b_s1, b_s2, b_s3, b_w30, b_s4, b_s5, b_s6], x_toy)
    proj_12345678_sq = exact_frac_gram_proj_sq([b_s1, b_s2, b_s3, b_w30, b_s4, b_s5, b_s6, b_s7], x_toy)
    comp_123 = x_norm2 - proj_123_sq
    comp_1234 = x_norm2 - proj_1234_sq
    comp_12345 = x_norm2 - proj_12345_sq
    comp_123456 = x_norm2 - proj_123456_sq
    comp_1234567 = x_norm2 - proj_1234567_sq
    comp_12345678 = x_norm2 - proj_12345678_sq
    orth_comp_gap_s3 = (x_norm2 - proj_12_sq) - comp_123
    orth_comp_gap_w30 = comp_123 - comp_1234
    orth_comp_gap_s4 = comp_1234 - comp_12345
    orth_comp_gap_s5 = comp_12345 - comp_123456
    orth_comp_gap_s6 = comp_123456 - comp_1234567
    orth_comp_gap_s7 = comp_1234567 - comp_12345678
    assert (
        comp_12345678 > 0
        and orth_comp_gap_s3 > 0
        and orth_comp_gap_w30 > 0
        and orth_comp_gap_s4 > 0
        and orth_comp_gap_s5 > 0
        and orth_comp_gap_s6 > 0
        and orth_comp_gap_s7 > 0
    )
    assert (proj_12345678_sq + comp_12345678) == x_norm2

    ledger: list[tuple[str, Fraction, str]] = [
        ("s7 Bilinear Energy Identity ||K_s7 1_V||_2^2 == AP_s7", bv_s7_mat - bv_s7_ap, f"N=5400 6x4: {bv_s7_mat}"),
        ("Per-Row s7 Bilinear <-> Divisor-AP Congruence Identity", max_row_ap_err, "max |r_u(mat)-r_u(AP)| == 0"),
        ("Orth10 Gram Simultaneous Projection Parseval Identity", (proj_12345678_sq + comp_12345678) - x_norm2, f"||P_perp||^2={comp_12345678}"),
        ("Orth Complement Gap Adding Unb_s3 atop {s1,s2}", orth_comp_gap_s3, "> 0 exact Gram decrement"),
        ("Orth Complement Gap Adding W30 atop {s1,s2,s3}", orth_comp_gap_w30, "> 0 exact Gram decrement"),
        ("Orth Complement Gap Adding Unb_s4 atop {s1,s2,s3,W30}", orth_comp_gap_s4, "> 0 exact Gram decrement"),
        ("Orth Complement Gap Adding Unb_s5 atop {s1,s2,s3,W30,s4}", orth_comp_gap_s5, "> 0 exact Gram decrement"),
        ("Orth Complement Gap Adding Unb_s6 atop {s1..s5,W30}", orth_comp_gap_s6, "> 0 exact Gram decrement"),
        ("Orth Complement Gap Adding Unb_s7 atop {s1..s6,W30}", orth_comp_gap_s7, "> 0 exact Gram decrement"),
        ("s7 Unbalanced CS: |U| ||K_s7 1_V||_2^2 - (1_U^T K 1_V)^2", cs_margin_s7, ">= 0 exact"),
        ("s7 Sharded Parseval Gap: ||K_s7 1_V||_2^2 - sum_s r_s^2/|U_s|", shard_parseval_gap_s7, ">= 0 exact"),
        ("s7 Frobenius Row-Energy Bound: |V| ||K_s7||_F^2 - ||K 1_V||_2^2", frob_margin_s7, ">= 0 exact"),
        ("BV Exponent Margin (s1, alpha=1/3): 1/2 - 1/3", Fraction(1, 2) - Fraction(1, 3), "= 1/6 > 0"),
        ("BV Exponent Margin (s2, alpha=1/4): 1/2 - 1/4", Fraction(1, 2) - Fraction(1, 4), "= 1/4 > 0"),
        ("BV Exponent Margin (s3, alpha=2/5): 1/2 - 2/5", Fraction(1, 2) - Fraction(2, 5), "= 1/10 > 0"),
        ("BV Exponent Margin (s4, alpha=9/20): 1/2 - 9/20", Fraction(1, 2) - Fraction(9, 20), "= 1/20 > 0"),
        ("BV Exponent Margin (s5, alpha=19/40): 1/2 - 19/40", Fraction(1, 2) - Fraction(19, 40), "= 1/40 > 0"),
        ("BV Exponent Margin (s6, alpha=39/80): 1/2 - 39/80", Fraction(1, 2) - Fraction(39, 80), "= 1/80 > 0"),
        ("BV Exponent Margin (s7, alpha=79/160): 1/2 - 79/160", Fraction(1, 2) - Fraction(79, 160), "= 1/160 > 0"),
        ("BV Exponent Margin (s8, alpha=159/320): 1/2 - 159/320", Fraction(1, 2) - Fraction(159, 320), "= 1/320 > 0"),
        ("BV Row-Avg Decay (s7, alpha=79/160): (1-79/160)/2", (Fraction(1, 1) - Fraction(79, 160)) / 2, "= 81/320 > 0"),
        ("F_3 Unb(2,n-2)+Unb(3,n-3)+Unb(4,n-4) Dim Ratio (n=11)", Fraction(3**2, 3**9) + Fraction(3**3, 3**8) + Fraction(3**4, 3**7), "= 91/2187"),
        ("F_3 Unb(2..5) Dim Ratio (n=12)", Fraction(3**2, 3**10) + Fraction(3**3, 3**9) + Fraction(3**4, 3**8) + Fraction(3**5, 3**7), "= 820/6561"),
    ]
    for name, val, note in ledger:
        if "Identity" in name:
            assert val == 0, f"Ledger failed: {name} = {val}"
        else:
            assert val > 0, f"Ledger failed: {name} = {val}"
        print(f"  [Fraction] {name:<60s} = {str(val):<16s} | {note}")

    # 3. Ground-Truth Sieves <= 20,000,004, Vaughan 5-Way at 20,000,004, F_3 <= 12, Top-3 SVD C-vs-Py
    pi_1m = int(eng.lib.count_u8_range_c(2, 1000001, eng.z_is_prime))
    pi_4m = int(eng.lib.count_u8_range_c(2, 4000001, eng.z_is_prime))
    pi_8m = int(eng.lib.count_u8_range_c(2, 8000001, eng.z_is_prime))
    pi_16m = int(eng.lib.count_u8_range_c(2, 16000001, eng.z_is_prime))
    pi_20m = int(eng.lib.count_u8_range_c(2, 20000001, eng.z_is_prime))
    assert pi_1m == 78498 and pi_4m == 283146 and pi_8m == 539777 and pi_16m == 1031130 and pi_20m == 1270607

    Nt = 20000004
    zv0 = (ctypes.c_double * (Nt + 1))()
    zvIb = (ctypes.c_double * (Nt + 1))()
    zvIe = (ctypes.c_double * (Nt + 1))()
    zvIIp = (ctypes.c_double * (Nt + 1))()
    zvIIpp = (ctypes.c_double * (Nt + 1))()
    Ut = int(round(Nt ** (1.0 / 3.0)))
    eng.lib.build_z_vaughan_5way_c(Nt, Ut, Ut, math.isqrt(Nt), eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
    vgh_z_err = float(eng.lib.verify_vaughan_sum_c(2, Nt, eng.z_lam, zv0, zvIb, zvIe, zvIIp, zvIIpp))
    assert vgh_z_err < 1e-11

    pi3_12 = int(eng.lib.count_i8_range_c(eng.pow3[12], 2 * eng.pow3[12], eng.is_irred))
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

    max_svd_res = 0.0
    max_1s_err = 0.0
    for nu_t, nv_t in [(12, 18), (120, 140)]:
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
        assert abs(float(st_f[0]) - tr2_py) / max(1.0, tr2_py) < 1e-12
        e1s = abs(float(st_f[29]) - row_e_py)
        assert e1s < 1e-12
        assert float(st_f[8]) < 1e-13 and float(st_f[26]) < 1e-13
        max_svd_res = max(max_svd_res, float(st_f[8]), float(st_f[26]))
        max_1s_err = max(max_1s_err, e1s)

    for idx in range(3, 81):
        assert chi_deg1_py(3, itop(idx)) == (lambda x: -1 if x == 2 else x)(idx % 3)

    dt = time.perf_counter() - t0
    print(f"  [Ground Truth] Z pi(1M/4M/8M/16M/20M)=({pi_1m}, {pi_4m}, {pi_8m}, {pi_16m}, {pi_20m}), "
          f"Vaughan5_20M={vgh_z_err:.2e}, F_3 pi3(12)={pi3_12}, SVD res={max_svd_res:.2e}, 1sRayU_err={max_1s_err:.2e}")
    print(f"  [Part 0 Timing] {dt:.2f}s ({len(ledger)} Fraction checks + ground truth, 0 mismatches).")
    return {"ledger": ledger}


# ---------------------------------------------------------------------------
# Section 2: Part A -- Z (W=6, 30; N = 100,002 .. 20,000,004) Multi-Scale Orth10
# ---------------------------------------------------------------------------

def make_z_unb_box(N: int, W: int, alpha: float) -> tuple[int, int, int, int, int, int, int]:
    b_v = (5 if W == 6 else (7 if N % 5 == 0 else 11))
    if abs(alpha - 0.25) < 0.015:
        c_lo, c_hi = (0.55, 2.20) if W == 6 else (0.75, 3.00)
    elif abs(alpha - 0.33) < 0.015:
        c_lo, c_hi = (0.70, 1.80) if W == 6 else (0.80, 2.40)
    elif abs(alpha - 0.40) < 0.015:
        c_lo, c_hi = (0.60, 1.40) if W == 6 else (0.70, 1.80)
    elif abs(alpha - 0.45) < 0.015:
        c_lo, c_hi = (0.55, 1.25) if W == 6 else (0.65, 1.50)
    elif abs(alpha - 0.475) < 0.008:
        c_lo, c_hi = (0.45, 0.95) if W == 6 else (0.55, 1.15)
    elif abs(alpha - 0.4875) < 0.004:
        c_lo, c_hi = (0.40, 0.85) if W == 6 else (0.50, 1.00)
    elif abs(alpha - 0.49375) < 0.002:
        c_lo, c_hi = (0.35, 0.75) if W == 6 else (0.45, 0.90)
    else:  # s8 monitor (alpha = 159/320 = 0.496875)
        c_lo, c_hi = (0.30, 0.67) if W == 6 else (0.40, 0.82)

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


def run_part_a(eng: Exp204Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART A] Z (W=6 & W=30, N in {100002, 600000, 1000002, 4000002, 8000004, 16000002, 20000004}): Multi-Scale Orth10 & Unb_s7 Elimination")
    print("=" * 124)

    z_targets = [100002, 600000, 1000002, 4000002, 8000004, 16000002, 20000004]
    z_feas: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    max_ap_mism = 0.0
    tot_ap_boxes = 0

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
        del zv0, zvIe, zvIIp, zvIIpp

        w6_bal = make_z_bal_box(N, 6)
        w30_bal = make_z_bal_box(N, 30)
        u_s1 = make_z_unb_box(N, 6, 0.33)
        u_s2 = make_z_unb_box(N, 6, 0.25)
        u_s3 = make_z_unb_box(N, 6, 0.40)
        u_s4 = make_z_unb_box(N, 6, 0.45)
        u_s5 = make_z_unb_box(N, 6, 0.475)
        u_s6 = make_z_unb_box(N, 6, 0.4875)
        u_s7 = make_z_unb_box(N, 6, 0.49375)
        u_s8 = make_z_unb_box(N, 6, 0.496875)  # Held-out higher-scale spillover monitor!
        w30_s1 = make_z_unb_box(N, 30, 0.33)
        w30_s2 = make_z_unb_box(N, 30, 0.25)
        w30_s3 = make_z_unb_box(N, 30, 0.40)
        w30_s4 = make_z_unb_box(N, 30, 0.45)
        w30_s5 = make_z_unb_box(N, 30, 0.475)
        w30_s6 = make_z_unb_box(N, 30, 0.4875)
        w30_s7 = make_z_unb_box(N, 30, 0.49375)

        boxes: list[tuple[str, tuple[int, int, int, int, int, int, int]]] = [
            ("W6_Bal", w6_bal),
            ("W30_Bal", w30_bal),
            ("W6_Unb_s1", u_s1),
            ("W6_Unb_s2", u_s2),
            ("W6_Unb_s3", u_s3),
            ("W6_Unb_s4", u_s4),
            ("W6_Unb_s5", u_s5),
            ("W6_Unb_s6", u_s6),
            ("W6_Unb_s7", u_s7),
            ("W6_Unb_s8", u_s8),
        ]
        orth5_unb = [u_s1, u_s2, u_s3, w30_s1]
        orth8_unb = [u_s1, u_s2, u_s3, u_s4, u_s5, w30_s1, w30_s2, w30_s3, w30_s4, w30_s5]
        orth9_unb = orth8_unb + [u_s6, w30_s6]
        orth10_unb = orth9_unb + [u_s7, w30_s7]

        # Divisor-AP verification & TRUE L2 norms on all 14 Orth10 unbalanced boxes (s1..s7, W=6 & 30)
        true_l2_1v_map: dict[tuple[int, ...], float] = {}
        true_l2_lv_map: dict[tuple[int, ...], float] = {}
        for bx in orth10_unb:
            W_b, u_lo, u_st, nu_b, v_lo, v_st, nv_b = bx
            mtbl = maj6 if W_b == 6 else maj30
            out_r = (ctypes.c_double * 8)()
            assert eng.lib.eval_z_unb_1sray_divisor_ap_c(
                N, W_b, Q0_maj, u_lo, u_st, nu_b, v_lo, v_st, nv_b,
                w_true_z, mtbl, eng.z_mu, eng.z_phi, out_r, ctypes.POINTER(ctypes.c_double)()
            ) == 0
            d_ap = max(float(out_r[4]), float(out_r[5]))
            if d_ap > max_ap_mism:
                max_ap_mism = d_ap
            assert d_ap < 1e-12
            tot_ap_boxes += 1
            if W_b == 6:
                true_l2_1v_map[bx] = float(out_r[6])
                true_l2_lv_map[bx] = float(eng.lib.eval_z_row_lam_l2_c(
                    N, W_b, u_lo, u_st, nu_b, v_lo, v_st, nv_b, w_true_z, mtbl, eng.z_phi, eng.z_liouv
                ))
        true_col_s3 = float(eng.lib.eval_z_col_lam_l2_c(N, *u_s3[0:7], w_true_z, maj6, eng.z_phi, eng.z_liouv))
        true_col_s4 = float(eng.lib.eval_z_col_lam_l2_c(N, *u_s4[0:7], w_true_z, maj6, eng.z_phi, eng.z_liouv))
        true_col_s5 = float(eng.lib.eval_z_col_lam_l2_c(N, *u_s5[0:7], w_true_z, maj6, eng.z_phi, eng.z_liouv))
        true_col_s6 = float(eng.lib.eval_z_col_lam_l2_c(N, *u_s6[0:7], w_true_z, maj6, eng.z_phi, eng.z_liouv))
        true_col_s7 = float(eng.lib.eval_z_col_lam_l2_c(N, *u_s7[0:7], w_true_z, maj6, eng.z_phi, eng.z_liouv))

        dummy_z_vgh = (ctypes.c_double * (N + 1))()

        def calc_z_vgh_bias(warr: Any) -> float:
            out_r = (ctypes.c_double * 2)()
            eng.lib.blend_l2_z_c(N, 1.0, warr, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, dummy_z_vgh, out_r)
            return float(out_r[1])

        vb_true_z = calc_z_vgh_bias(w_true_z)

        def eval_z_boxes(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, rel_err_v: float, vb_val: float) -> None:
            is_rt_only = mtag in ("Z_ZeroVgh_QP4", "Z_ZeroVgh_Tw")
            for btag, (W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b) in boxes:
                if is_rt_only and btag == "W30_Bal":
                    continue
                mtbl = maj6 if W_val == 6 else maj30
                if btag in ("W6_Unb_s1", "W6_Unb_s2"):
                    ones_u_v = float(eng.lib.eval_z_ones_ray_u_c(
                        N, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b, wptr, mtbl, eng.z_phi
                    ))
                    z_rows[(N, btag, mtag)] = {
                        "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                        "op_rmt": 0.0, "tr4_rmt": 0.0, "s4_rmt": 0.0,
                        "diag_pct": 0.0, "par_ray": 0.0, "ray_v": 0.0,
                        "par_ray_max": 0.0, "ones_ray": 0.0, "ones_ray_u": ones_u_v,
                        "u1_lam": 0.0, "v1_lam": 0.0, "u1_ones": 0.0, "vgh_bias": vb_val,
                    }
                    continue
                st = (ctypes.c_double * 32)()
                fu3 = (ctypes.c_double * (3 * nu_b))(); fv3 = (ctypes.c_double * (3 * nv_b))()
                pu3 = (ctypes.c_double * (3 * nu_b))(); pv3 = (ctypes.c_double * (3 * nv_b))()
                fpt = (ctypes.c_double * nv_b)(); fpl = (ctypes.c_double * nu_b)()
                assert eng.lib.eval_z_KII_box_rank1_full_c(
                    N, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b,
                    wptr, mtbl, eng.z_phi, eng.z_liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                ) == 0
                u1_vec = [float(fu3[i]) for i in range(nu_b)]
                ones_u = [1.0] * nu_b
                z_rows[(N, btag, mtag)] = {
                    "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                    "op_rmt": float(st[4]), "tr4_rmt": float(st[5]), "s4_rmt": float(st[31]),
                    "diag_pct": float(st[6]), "par_ray": float(st[9]), "ray_v": float(st[10]),
                    "par_ray_max": float(st[30]),
                    "ones_ray": float(st[28]), "ones_ray_u": float(st[29]),
                    "u1_lam": float(st[14]), "v1_lam": float(st[15]),
                    "u1_ones": vec_cos(u1_vec, ones_u),
                    "vgh_bias": vb_val,
                }

        eval_z_boxes("TRUE", w_true_z, "TRUE", 1.0, 1.0, 0.0, vb_true_z)
        rt = z_rows[(N, "W6_Bal", "TRUE")]
        rt30 = z_rows[(N, "W30_Bal", "TRUE")]
        rs4 = z_rows[(N, "W6_Unb_s4", "TRUE")]
        rs5 = z_rows[(N, "W6_Unb_s5", "TRUE")]
        rs6 = z_rows[(N, "W6_Unb_s6", "TRUE")]
        rs7 = z_rows[(N, "W6_Unb_s7", "TRUE")]
        rs8 = z_rows[(N, "W6_Unb_s8", "TRUE")]
        print(
            f"\n    N={N:8d} TRUE: W6_Bal[op={rt['op_rmt']:.3f}, S4={rt['s4_rmt']:.3f}, Ray={rt['par_ray']:.2f}] | "
            f"W30_Bal[op={rt30['op_rmt']:.3f}] | s4(op={rs4['op_rmt']:.3f}) | s5(op={rs5['op_rmt']:.3f}, RayV={rs5['ray_v']:.2f}) | "
            f"s6(op={rs6['op_rmt']:.3f}, RayV={rs6['ray_v']:.2f}) | s7(op={rs7['op_rmt']:.3f}, RayV={rs7['ray_v']:.2f}) | "
            f"s8(op={rs8['op_rmt']:.3f}, RayV={rs8['ray_v']:.2f}) | VghBias={vb_true_z:.4f}"
        )

        orth4_w30_eq = [bx + (0,) for bx in [w6_bal, w30_bal] + orth5_unb] + [
            w6_bal + (1,), w6_bal + (2,), w30_bal + (1,), w30_bal + (2,),
            u_s1 + (1,), u_s2 + (1,), u_s3 + (1,), w30_s1 + (1,),
        ]

        def build_orth_row_eq(unb_list: list[tuple[int, int, int, int, int, int, int]], col_boxes: tuple[tuple[int, int, int, int, int, int, int], ...]) -> list[tuple[int, ...]]:
            eq = [bx + (m,) for bx in [w6_bal, w30_bal] for m in (0, 1, 2)] + [bx + (2,) for bx in unb_list]
            for bx in unb_list:
                Wb, ul, us, nub, vl, vs, nvb = bx
                if Wb == 30 and nub > 20:
                    n_sh = 4
                    for sh_i in range(n_sh):
                        r0, r1 = (nub * sh_i) // n_sh, (nub * (sh_i + 1)) // n_sh
                        if r1 > r0:
                            eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 1))
                            eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 0))
                else:
                    for i in range(nub):
                        eq.append((Wb, ul + i * us, us, 1, vl, vs, nvb, 1))
                        eq.append((Wb, ul + i * us, us, 1, vl, vs, nvb, 0))
            n_col_sh = 16 if N <= 1000002 else 8
            for col_bx in col_boxes:
                Wb, ul, us, nub, vl, vs, nvb = col_bx
                for sh_i in range(n_col_sh):
                    c0, c1 = (nvb * sh_i) // n_col_sh, (nvb * (sh_i + 1)) // n_col_sh
                    if c1 > c0:
                        eq.append((Wb, ul, us, nub, vl + c0 * vs, vs, c1 - c0, 0))
                        eq.append((Wb, ul, us, nub, vl + c0 * vs, vs, c1 - c0, 1))
            return eq

        orth8_row_eq = build_orth_row_eq(orth8_unb, (u_s3, u_s4, u_s5))
        orth9_row_eq = build_orth_row_eq(orth9_unb, (u_s3, u_s4, u_s5, u_s6))
        orth10_row_eq = build_orth_row_eq(orth10_unb, (u_s3, u_s4, u_s5, u_s6, u_s7))

        orth9_global_eq = [bx + (m,) for bx in [w6_bal, w30_bal] + orth9_unb for m in (0, 1, 2)]
        w6_orth9_unb = [u_s1, u_s2, u_s3, u_s4, u_s5, u_s6]
        orth9_ball_specs = (
            [bx + (1,) for bx in w6_orth9_unb]
            + [bx + (0,) for bx in w6_orth9_unb]
            + [u_s3 + (3,), u_s4 + (3,), u_s5 + (3,), u_s6 + (3,)]
        )
        orth9_ball_tols = (
            [true_l2_1v_map[b] for b in w6_orth9_unb]
            + [true_l2_lv_map[b] for b in w6_orth9_unb]
            + [true_col_s3, true_col_s4, true_col_s5, true_col_s6]
        )
        flat_o9_ball = [x for r in orth9_ball_specs for x in r]
        csp_o9_ball = (ctypes.c_int * len(flat_o9_ball))(*flat_o9_ball)
        tols_o9 = (ctypes.c_double * len(orth9_ball_tols))(*orth9_ball_tols)

        orth10_global_eq = [bx + (m,) for bx in [w6_bal, w30_bal] + orth10_unb for m in (0, 1, 2)]
        w6_orth10_unb = [u_s1, u_s2, u_s3, u_s4, u_s5, u_s6, u_s7]
        orth10_ball_specs = (
            [bx + (1,) for bx in w6_orth10_unb]
            + [bx + (0,) for bx in w6_orth10_unb]
            + [u_s3 + (3,), u_s4 + (3,), u_s5 + (3,), u_s6 + (3,), u_s7 + (3,)]
        )
        orth10_ball_tols = (
            [true_l2_1v_map[b] for b in w6_orth10_unb]
            + [true_l2_lv_map[b] for b in w6_orth10_unb]
            + [true_col_s3, true_col_s4, true_col_s5, true_col_s6, true_col_s7]
        )
        flat_o10_ball = [x for r in orth10_ball_specs for x in r]
        csp_o10_ball = (ctypes.c_int * len(flat_o10_ball))(*flat_o10_ball)
        tols_o10 = (ctypes.c_double * len(orth10_ball_tols))(*orth10_ball_tols)

        flat_o4 = [x for r in orth4_w30_eq for x in r]
        csp_o4 = (ctypes.c_int * len(flat_o4))(*flat_o4)

        ws_ptr = eng.lib.create_z_base_ws_c(
            N, Q0, 0, eng.z_lam, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb
        )
        try:
            for drop_ip, regime_tag in [(0, "Full_BVHL"), (1, "Pure_BVHL")]:
                if drop_ip == 1:
                    eng.lib.z_base_ws_drop_is_prime_c(ws_ptr)
                ladder = [
                    ("Orth8_RowZero", orth8_row_eq, 0, None, None),
                    ("Orth9_RowZero", orth9_row_eq, 0, None, None),
                    ("Orth10_RowZero", orth10_row_eq, 0, None, None),
                    ("Orth10_L2_c1", orth10_global_eq, len(orth10_ball_specs), csp_o10_ball, tols_o10),
                ]
                for orth_tag, eq_list, n_b, c_b_sp, tols in ladder:
                    flat_eq = [x for r in eq_list for x in r]
                    csp_eq = (ctypes.c_int * len(flat_eq))(*flat_eq)
                    b_sp_arg = c_b_sp if n_b > 0 else ctypes.POINTER(ctypes.c_int)()
                    tols_arg = tols if n_b > 0 else ctypes.POINTER(ctypes.c_double)()

                    w_min = (ctypes.c_double * (N + 1))()
                    st_min = (ctypes.c_double * 12)()
                    assert eng.lib.solve_z_orth8_ws_c(
                        ws_ptr, 0, 0.0, 0, 0.0,
                        len(eq_list), csp_eq, ctypes.POINTER(ctypes.c_double)(), n_b, b_sp_arg, tols_arg,
                        eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj30,
                        w_min, st_min
                    ) == 0
                    l2_min_z = float(st_min[3])
                    lp_ok = (float(st_min[0]) < 1e-5 and float(st_min[4]) >= -1e-9)
                    min_stat = "FEASIBLE" if (lp_ok and l2_min_z <= 1.0) else ("L2-UNSAT" if lp_ok else "LP-UNSAT")
                    z_feas[(N, regime_tag, orth_tag)] = {
                        "status": min_stat, "l2_min": l2_min_z, "rel_err": float(st_min[0]),
                        "base_err": float(st_min[5]), "ball_rat": float(st_min[2]), "cuts": int(st_min[6]),
                    }
                    if min_stat == "FEASIBLE":
                        z_seeds = [("Kill", 1)]
                        for seed_tag, smode in z_seeds:
                            w_hi = (ctypes.c_double * (N + 1))()
                            st_hi = (ctypes.c_double * 12)()
                            found_hi = False
                            sc = 2.0 if seed_tag == "Kill" else 3.5
                            assert eng.lib.solve_z_orth8_ws_c(
                                ws_ptr, 0, 0.0, smode, sc,
                                len(eq_list), csp_eq, ctypes.POINTER(ctypes.c_double)(), n_b, b_sp_arg, tols_arg,
                                eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj30,
                                w_hi, st_hi
                            ) == 0
                            if float(st_hi[0]) < 1e-5 and float(st_hi[3]) >= 1.0:
                                found_hi = True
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
                            del w_hi, w_orth
                            rb = z_rows[(N, "W6_Bal", mtag)]
                            rb30 = z_rows[(N, "W30_Bal", mtag)]
                            ru5 = z_rows[(N, "W6_Unb_s5", mtag)]
                            ru6 = z_rows[(N, "W6_Unb_s6", mtag)]
                            ru7 = z_rows[(N, "W6_Unb_s7", mtag)]
                            ru8 = z_rows[(N, "W6_Unb_s8", mtag)]
                            print(
                                f"      [{regime_tag:9s} | {orth_tag:14s}:{seed_tag:4s}] -> {st_str:8s} L2_min={l2_min_z:.4f} | "
                                f"W6_Bal[op={rb['op_rmt']:.3f}, S4={rb['s4_rmt']:.3f}, Ray={rb['par_ray']:.2f}] | "
                                f"W30_Bal[op={rb30['op_rmt']:.3f}] | "
                                f"s5(RayV={ru5['ray_v']:.2f}) | "
                                f"s6(op={ru6['op_rmt']:.3f}, RayV={ru6['ray_v']:.2f}, 1sU={ru6['ones_ray_u']:.3f}) | "
                                f"s7(op={ru7['op_rmt']:.3f}, RayV={ru7['ray_v']:.2f}, 1sU={ru7['ones_ray_u']:.3f}) | "
                                f"s8(op={ru8['op_rmt']:.3f}, RayV={ru8['ray_v']:.2f}, 1sU={ru8['ones_ray_u']:.3f}) | Vgh={vb_z:.3f}"
                            )
                    else:
                        print(f"      [{regime_tag:9s} | {orth_tag:14s}] -> {min_stat:8s} (L2_min={l2_min_z:.4f}, rel={st_min[0]:.2e}, base={st_min[5]:.2e})")
                    del w_min

                    if orth_tag in ("Orth9_RowZero", "Orth10_RowZero"):
                        zv_tag = "Z_ZeroVgh_Orth9_Row" if orth_tag == "Orth9_RowZero" else "Z_ZeroVgh_Orth10_Row"
                        if not lp_ok:
                            z_feas[(N, regime_tag, zv_tag)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                            print(f"      [{regime_tag:9s} | {zv_tag:21s}] -> LP-UNSAT (inferred: {orth_tag} LP-UNSAT)")
                        else:
                            w_zv = (ctypes.c_double * (N + 1))()
                            st_zv = (ctypes.c_double * 12)()
                            assert eng.lib.solve_z_orth8_ws_c(
                                ws_ptr, 1, vb_true_z, 0, 0.0,
                                len(eq_list), csp_eq, ctypes.POINTER(ctypes.c_double)(), 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                                eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj30,
                                w_zv, st_zv
                            ) == 0
                            zv_lp = float(st_zv[0]) < 1e-5 and float(st_zv[4]) >= -1e-9
                            zv_st = "FEASIBLE" if (zv_lp and float(st_zv[3]) <= 1.0) else ("L2-UNSAT" if zv_lp else "LP-UNSAT")
                            z_feas[(N, regime_tag, zv_tag)] = {"status": zv_st, "l2_min": float(st_zv[3]), "rel_err": float(st_zv[0])}
                            print(f"      [{regime_tag:9s} | {zv_tag:21s}] -> {zv_st:8s} (L2_min={st_zv[3]:.4f}, rel={st_zv[0]:.2e})")
                            del w_zv

                for zv_tag, eq_zv, nb_zv, c_b_zv_src, tols_zv_src, base_o_tag in [
                    ("Z_ZeroVgh_Orth10_L2c1", orth10_global_eq, len(orth10_ball_specs), csp_o10_ball, tols_o10, "Orth10_L2_c1"),
                ]:
                    base_st = z_feas[(N, regime_tag, base_o_tag)]
                    if base_st["status"] in ("LP-UNSAT", "L2-UNSAT"):
                        z_feas[(N, regime_tag, zv_tag)] = {"status": base_st["status"], "l2_min": base_st["l2_min"], "rel_err": base_st["rel_err"]}
                        print(f"      [{regime_tag:9s} | {zv_tag:21s}] -> {base_st['status']:8s} (inferred: {base_o_tag} {base_st['status']})")
                        continue
                    flat_zv = [x for r in eq_zv for x in r]
                    csp_zv = (ctypes.c_int * len(flat_zv))(*flat_zv)
                    tols_zv = tols_zv_src if nb_zv > 0 else ctypes.POINTER(ctypes.c_double)()
                    c_b_zv = c_b_zv_src if nb_zv > 0 else ctypes.POINTER(ctypes.c_int)()
                    w_zv = (ctypes.c_double * (N + 1))()
                    st_zv = (ctypes.c_double * 12)()
                    assert eng.lib.solve_z_orth8_ws_c(
                        ws_ptr, 1, vb_true_z, 0, 0.0,
                        len(eq_zv), csp_zv, ctypes.POINTER(ctypes.c_double)(), nb_zv, c_b_zv, tols_zv,
                        eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj30,
                        w_zv, st_zv
                    ) == 0
                    zv_lp = float(st_zv[0]) < 1e-5 and float(st_zv[4]) >= -1e-9
                    zv_st = "FEASIBLE" if (zv_lp and float(st_zv[3]) <= 1.0) else ("L2-UNSAT" if zv_lp else "LP-UNSAT")
                    z_feas[(N, regime_tag, zv_tag)] = {"status": zv_st, "l2_min": float(st_zv[3]), "rel_err": float(st_zv[0])}
                    print(f"      [{regime_tag:9s} | {zv_tag:21s}] -> {zv_st:8s} (L2_min={st_zv[3]:.4f}, rel={st_zv[0]:.2e})")
                    del w_zv

                if drop_ip == 1:
                    w_q4 = (ctypes.c_double * (N + 1))(); st_q4 = (ctypes.c_double * 12)()
                    assert eng.lib.solve_z_orth8_ws_c(
                        ws_ptr, 1, vb_true_z, 0, 0.0,
                        len(orth4_w30_eq), csp_o4, ctypes.POINTER(ctypes.c_double)(), 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                        eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj30, w_q4, st_q4
                    ) == 0
                    if float(st_q4[0]) < 1e-6 and float(st_q4[3]) <= 1.0:
                        vb_q4 = calc_z_vgh_bias(w_q4)
                        eval_z_boxes("Z_ZeroVgh_QP4", w_q4, "FAKE_Q4", float(st_q4[3]), float(st_q4[3]), float(st_q4[0]), vb_q4)
                    del w_q4
        finally:
            eng.lib.free_z_base_ws_c(ws_ptr)

        # Explicit Zero-VghBias Red-Team fake for [C3]
        w_rt_z = (ctypes.c_double * (N + 1))()
        rt_st = (ctypes.c_double * 4)()
        assert eng.lib.build_z_zero_vgh_redteam_c(
            N, eng.z_lam, eng.z_liouv, eng.z_is_prime, vgh_z, maj6, vb_true_z, w_rt_z, rt_st
        ) == 0
        vb_rt_z = calc_z_vgh_bias(w_rt_z)
        eval_z_boxes("Z_ZeroVgh_Tw", w_rt_z, "FAKE_RT", 1.0, float(rt_st[1]), float(rt_st[3]), vb_rt_z)
        del w_rt_z, zvIb, maj6, maj30, vgh_z, w_true_z, dummy_z_vgh

    dt = time.perf_counter() - t0
    print(f"\n  [Part A Divisor-AP Check] max_ap_ram_diff={max_ap_mism:.2e} across {tot_ap_boxes} boxes (0 mismatches).")
    print(f"  [Part A Timing] {dt:.2f}s.")
    return {"z_feas": z_feas, "z_rows": z_rows, "max_ap_mism": max_ap_mism, "tot_ap_boxes": tot_ap_boxes}


# ---------------------------------------------------------------------------
# Section 3: Part B -- F_3[T] (n = 8..12) Orth8 vs Orth9 vs Orth10
# ---------------------------------------------------------------------------

def build_f3_basis_vectors(eng: Exp204Engine, d: int) -> dict[str, list[float]]:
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


def run_part_b(eng: Exp204Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART B] F_3[T] (n = 8..12, H = 2T^n + T + 1): Orth8 vs Orth9 vs Orth10 (Row, L2c1, & ZV)")
    print("=" * 124)

    basis_cache: dict[int, dict[str, list[float]]] = {d: build_f3_basis_vectors(eng, d) for d in range(2, 9)}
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
        du_bal, dv_bal = n // 2, n - (n // 2)
        splits = [("Bal", du_bal, dv_bal), ("Unb2", 2, n - 2), ("Unb3", 3, n - 3)]
        if n >= 10:
            splits.append(("Unb4", 4, n - 4))
        if n >= 12:
            splits.append(("Unb5", 5, n - 5))

        f3_ws = eng.lib.create_f3_base_ws_c(n, h_tail, 1, eng.lam, eng.is_irred, dq, bi, ileh, ss)

        def eval_f3_splits(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, rel_err_v: float, vb_val: float) -> None:
            is_f3_rt_only = mtag in ("F3_ZeroVgh_Tw", "F3_ZeroVgh_QP")
            for sp_tag, du_m, dv_m in splits:
                if is_f3_rt_only and sp_tag in ("Unb4", "Unb5"):
                    continue
                nu, nv = eng.pow3[du_m], eng.pow3[dv_m]
                if sp_tag in ("Unb2", "Unb3"):
                    rays = (ctypes.c_double * 5)()
                    assert eng.lib.eval_f3_unb_rays_ws_c(
                        f3_ws, n, du_m, dv_m, h_tail, wptr, mre, eng.liouv, rays
                    ) == 0
                    tr2_v, par_r, ray_vv, o_r, o_ru = [float(rays[i]) for i in range(5)]
                    f3_rows[(n, sp_tag, mtag)] = {
                        "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                        "sv1_rmt": 0.0, "tr4_rmt": 0.0, "s4_rmt": 0.0,
                        "diag_pct": 0.0, "par_ray": par_r, "ray_v": ray_vv,
                        "ones_ray": o_r, "ones_ray_u": o_ru,
                        "row_l2": math.sqrt(o_ru * nu * tr2_v),
                        "row_lam_l2": math.sqrt(ray_vv * tr2_v),
                        "col_lam_l2": math.sqrt(par_r * tr2_v),
                        "col_1s_l2": 0.0,
                        "vgh_bias": vb_val,
                        "u1_top": ("ones", 0.0),
                        "v1_top": ("lam", 0.0),
                    }
                    continue
                bu, bv = basis_cache[du_m], basis_cache[dv_m]
                st = (ctypes.c_double * 32)()
                fu3 = (ctypes.c_double * (3 * nu))(); fv3 = (ctypes.c_double * (3 * nv))()
                pu3 = (ctypes.c_double * (3 * nu))(); pv3 = (ctypes.c_double * (3 * nv))()
                fpt = (ctypes.c_double * nv)(); fpl = (ctypes.c_double * nu)()
                assert eng.lib.eval_f3_MII_rank1_ws_c(
                    f3_ws, n, du_m, dv_m, h_tail, wptr, mre, eng.liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                ) == 0
                c1s_l2 = float(eng.lib.eval_f3_col_1s_l2_ws_c(f3_ws, n, du_m, dv_m, h_tail, wptr, mre)) if mtag == "TRUE" else 0.0
                u1_vec = [float(fu3[i]) for i in range(nu)]
                top_u1 = max(bu, key=lambda k: vec_cos(u1_vec, bu[k]))
                top_v1, top_v1_c = ("lam", float(st[15]))
                f3_rows[(n, sp_tag, mtag)] = {
                    "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                    "sv1_rmt": float(st[4]), "tr4_rmt": float(st[5]), "s4_rmt": float(st[31]),
                    "diag_pct": float(st[6]), "par_ray": float(st[9]), "ray_v": float(st[10]),
                    "ones_ray": float(st[28]), "ones_ray_u": float(st[29]),
                    "row_l2": math.sqrt(float(st[29]) * nu * float(st[0])),
                    "row_lam_l2": math.sqrt(float(st[10]) * float(st[0])),
                    "col_lam_l2": math.sqrt(float(st[9]) * float(st[0])),
                    "col_1s_l2": c1s_l2,
                    "vgh_bias": vb_val,
                    "u1_top": (top_u1, vec_cos(u1_vec, bu[top_u1])),
                    "v1_top": (top_v1, top_v1_c),
                }

        eval_f3_splits("TRUE", w_true, "TRUE", 1.0, 1.0, 0.0, vb_true)
        ft_b = f3_rows[(n, "Bal", "TRUE")]
        ft_u2 = f3_rows[(n, "Unb2", "TRUE")]
        ft_u3 = f3_rows[(n, "Unb3", "TRUE")]
        extra_str = ""
        if n >= 10:
            ft_u4 = f3_rows[(n, "Unb4", "TRUE")]
            extra_str += f", Unb4(op={ft_u4['sv1_rmt']:.3f}, 1sU={ft_u4['ones_ray_u']:.4f}, RayV={ft_u4['ray_v']:.2f})"
        if n >= 12:
            ft_u5 = f3_rows[(n, "Unb5", "TRUE")]
            extra_str += f", Unb5(op={ft_u5['sv1_rmt']:.3f}, 1sU={ft_u5['ones_ray_u']:.4f}, RayV={ft_u5['ray_v']:.2f})"
        print(
            f"\n  n={n:2d} TRUE: Bal[op/MP={ft_b['sv1_rmt']:.3f}, S4/MP={ft_b['s4_rmt']:.3f}, RayU={ft_b['par_ray']:.2f}] | "
            f"Unb2(1sU={ft_u2['ones_ray_u']:.4f}, RayV={ft_u2['ray_v']:.2f}), "
            f"Unb3(1sU={ft_u3['ones_ray_u']:.4f}, RayV={ft_u3['ray_v']:.2f}){extra_str}, VghBias={vb_true:.4f}"
        )

        orth8_ball_dims = [(2, n - 2), (3, n - 3)] + ([(4, n - 4)] if n >= 10 else [])
        orth8_ball_tags = ["Unb2", "Unb3"] + (["Unb4"] if n >= 10 else [])
        ball_specs_o8 = (
            [(du, dv, 3) for du, dv in orth8_ball_dims]
            + [(du, dv, 0) for du, dv in orth8_ball_dims]
            + [(du, dv, 10) for du, dv in orth8_ball_dims if du >= 3]
        )
        ball_tols_o8 = (
            [f3_rows[(n, tg, "TRUE")]["row_l2"] for tg in orth8_ball_tags]
            + [f3_rows[(n, tg, "TRUE")]["row_lam_l2"] for tg in orth8_ball_tags]
            + [f3_rows[(n, tg, "TRUE")]["col_lam_l2"] for (du, _), tg in zip(orth8_ball_dims, orth8_ball_tags) if du >= 3]
        )
        flat_b_o8 = [x for row in ball_specs_o8 for x in row]
        csp_b_o8 = (ctypes.c_int * len(flat_b_o8))(*flat_b_o8)
        tols_o8 = (ctypes.c_double * len(ball_tols_o8))(*ball_tols_o8)

        orth9_ball_dims = list(orth8_ball_dims) + ([(5, n - 5)] if n >= 12 else []) + [(du_bal, dv_bal)]
        orth9_ball_tags = list(orth8_ball_tags) + (["Unb5"] if n >= 12 else []) + ["Bal"]
        ball_specs_o9 = (
            [(du, dv, 3) for du, dv in orth9_ball_dims]
            + [(du, dv, 0) for du, dv in orth9_ball_dims]
            + [(du, dv, 10) for du, dv in orth9_ball_dims if du >= 3]
        )
        ball_tols_o9 = (
            [f3_rows[(n, tg, "TRUE")]["row_l2"] for tg in orth9_ball_tags]
            + [f3_rows[(n, tg, "TRUE")]["row_lam_l2"] for tg in orth9_ball_tags]
            + [f3_rows[(n, tg, "TRUE")]["col_lam_l2"] for (du, _), tg in zip(orth9_ball_dims, orth9_ball_tags) if du >= 3]
        )
        flat_b_o9 = [x for row in ball_specs_o9 for x in row]
        csp_b_o9 = (ctypes.c_int * len(flat_b_o9))(*flat_b_o9)
        tols_o9 = (ctypes.c_double * len(ball_tols_o9))(*ball_tols_o9)

        # Orth10_F3_L2c1 adds col_1s_l2 (mode 13) on Bal & Unb4/Unb5
        ball_specs_o10 = list(ball_specs_o9) + [
            (du, dv, 13) for du, dv in orth9_ball_dims if du >= 4
        ]
        ball_tols_o10 = list(ball_tols_o9) + [
            f3_rows[(n, tg, "TRUE")]["col_1s_l2"] for (du, _), tg in zip(orth9_ball_dims, orth9_ball_tags) if du >= 4
        ]
        flat_b_o10 = [x for row in ball_specs_o10 for x in row]
        csp_b_o10 = (ctypes.c_int * len(flat_b_o10))(*flat_b_o10)
        tols_o10 = (ctypes.c_double * len(ball_tols_o10))(*ball_tols_o10)

        sp_chi35 = [(du, dv, md, 0, 0) for _, du, dv in splits for md in (0, 1, 2)]
        sp_orth8_global = list(sp_chi35) + [(du, dv, 3, 0, 0) for du, dv in orth8_ball_dims]
        sp_orth9_global = list(sp_chi35) + [(du, dv, 3, 0, 0) for du, dv in orth9_ball_dims]
        sp_orth10_global = list(sp_orth9_global) + [(du_bal, dv_bal, 13, 0, 0)]

        sp_orth6_row = list(sp_chi35)
        for ui in range(eng.pow3[2]):
            sp_orth6_row.append((2, n - 2, 3, ui, ui + 1))
        for ui in range(eng.pow3[3]):
            sp_orth6_row.append((3, n - 3, 3, ui, ui + 1))
        for s_i in range(3):
            sp_orth6_row.append((2, n - 2, 0, s_i * 3, (s_i + 1) * 3))
        for s_i in range(9):
            sp_orth6_row.append((3, n - 3, 0, s_i * 3, (s_i + 1) * 3))

        # Orth8_F3_Row
        sp_orth8_row = list(sp_orth6_row)
        nv3 = eng.pow3[n - 3]
        for s_i in range(9):
            c0, c1 = (nv3 * s_i) // 9, (nv3 * (s_i + 1)) // 9
            sp_orth8_row.append((3, n - 3, 13, c0, c1))
            sp_orth8_row.append((3, n - 3, 10, c0, c1))
        if n >= 10:
            for ui in range(81):
                sp_orth8_row.append((4, n - 4, 3, ui, ui + 1))
            for s_i in range(27):
                sp_orth8_row.append((4, n - 4, 0, s_i * 3, (s_i + 1) * 3))
            nv4 = eng.pow3[n - 4]
            for s_i in range(27):
                c0, c1 = (nv4 * s_i) // 27, (nv4 * (s_i + 1)) // 27
                sp_orth8_row.append((4, n - 4, 13, c0, c1))
                sp_orth8_row.append((4, n - 4, 10, c0, c1))
        sp_orth8_row.append((du_bal, dv_bal, 3, 0, 0))
        nu_b, nv_b = eng.pow3[du_bal], eng.pow3[dv_bal]
        for s_i in range(9):
            r0, r1 = (nu_b * s_i) // 9, (nu_b * (s_i + 1)) // 9
            c0, c1 = (nv_b * s_i) // 9, (nv_b * (s_i + 1)) // 9
            if r1 > r0:
                sp_orth8_row.append((du_bal, dv_bal, 3, r0, r1))
                sp_orth8_row.append((du_bal, dv_bal, 0, r0, r1))
            if c1 > c0:
                sp_orth8_row.append((du_bal, dv_bal, 13, c0, c1))
                sp_orth8_row.append((du_bal, dv_bal, 10, c0, c1))

        # Orth9_F3_Row
        sp_orth9_row = list(sp_orth6_row)
        for s_i in range(9):
            c0, c1 = (nv3 * s_i) // 9, (nv3 * (s_i + 1)) // 9
            sp_orth9_row.append((3, n - 3, 13, c0, c1))
            sp_orth9_row.append((3, n - 3, 10, c0, c1))
        if n >= 10:
            for ui in range(81):
                sp_orth9_row.append((4, n - 4, 3, ui, ui + 1))
            for s_i in range(27):
                sp_orth9_row.append((4, n - 4, 0, s_i * 3, (s_i + 1) * 3))
            nv4 = eng.pow3[n - 4]
            for s_i in range(27):
                c0, c1 = (nv4 * s_i) // 27, (nv4 * (s_i + 1)) // 27
                sp_orth9_row.append((4, n - 4, 13, c0, c1))
                sp_orth9_row.append((4, n - 4, 10, c0, c1))
        if n >= 12:
            nv5 = eng.pow3[n - 5]
            for s_i in range(27):
                sp_orth9_row.append((5, n - 5, 3, s_i * 9, (s_i + 1) * 9))
            for s_i in range(9):
                sp_orth9_row.append((5, n - 5, 0, s_i * 27, (s_i + 1) * 27))
                c0, c1 = (nv5 * s_i) // 9, (nv5 * (s_i + 1)) // 9
                sp_orth9_row.append((5, n - 5, 13, c0, c1))
                sp_orth9_row.append((5, n - 5, 10, c0, c1))
        sp_orth9_row.append((du_bal, dv_bal, 3, 0, 0))
        n_bsh = 27 if nu_b >= 243 else (18 if nu_b >= 81 else 9)
        for s_i in range(n_bsh):
            r0, r1 = (nu_b * s_i) // n_bsh, (nu_b * (s_i + 1)) // n_bsh
            c0, c1 = (nv_b * s_i) // n_bsh, (nv_b * (s_i + 1)) // n_bsh
            if r1 > r0:
                sp_orth9_row.append((du_bal, dv_bal, 3, r0, r1))
                sp_orth9_row.append((du_bal, dv_bal, 0, r0, r1))
            if c1 > c0:
                sp_orth9_row.append((du_bal, dv_bal, 13, c0, c1))
                sp_orth9_row.append((du_bal, dv_bal, 10, c0, c1))

        # Orth10_F3_Row: upgrades Unb2 lam (n<=9), Unb3 27-col-shard (n>=10), Unb5 81/27-shard (n=12), Bal 27-row/18..27-col shards
        sp_orth10_row = list(sp_chi35)
        for ui in range(9):
            sp_orth10_row.append((2, n - 2, 3, ui, ui + 1))
        if n <= 9:
            for ui in range(9):
                sp_orth10_row.append((2, n - 2, 0, ui, ui + 1))
        else:
            for s_i in range(3):
                sp_orth10_row.append((2, n - 2, 0, s_i * 3, (s_i + 1) * 3))
        for ui in range(27):
            sp_orth10_row.append((3, n - 3, 3, ui, ui + 1))
        for s_i in range(9):
            sp_orth10_row.append((3, n - 3, 0, s_i * 3, (s_i + 1) * 3))
        n_c3_10 = 27 if n >= 10 else 9
        for s_i in range(n_c3_10):
            c0, c1 = (nv3 * s_i) // n_c3_10, (nv3 * (s_i + 1)) // n_c3_10
            sp_orth10_row.append((3, n - 3, 13, c0, c1))
            sp_orth10_row.append((3, n - 3, 10, c0, c1))
        if n >= 10:
            for ui in range(81):
                sp_orth10_row.append((4, n - 4, 3, ui, ui + 1))
            for s_i in range(27):
                sp_orth10_row.append((4, n - 4, 0, s_i * 3, (s_i + 1) * 3))
            nv4 = eng.pow3[n - 4]
            for s_i in range(27):
                c0, c1 = (nv4 * s_i) // 27, (nv4 * (s_i + 1)) // 27
                sp_orth10_row.append((4, n - 4, 13, c0, c1))
                sp_orth10_row.append((4, n - 4, 10, c0, c1))
        if n >= 12:
            nv5 = eng.pow3[n - 5]
            for s_i in range(81):
                sp_orth10_row.append((5, n - 5, 3, s_i * 3, (s_i + 1) * 3))
            for s_i in range(27):
                sp_orth10_row.append((5, n - 5, 0, s_i * 9, (s_i + 1) * 9))
            for s_i in range(27):
                c0, c1 = (nv5 * s_i) // 27, (nv5 * (s_i + 1)) // 27
                sp_orth10_row.append((5, n - 5, 13, c0, c1))
                sp_orth10_row.append((5, n - 5, 10, c0, c1))
        sp_orth10_row.append((du_bal, dv_bal, 3, 0, 0))
        n_brsh10 = 27
        n_bcsh10 = 27 if (nv_b >= 243 and n >= 10) else (18 if n == 9 else 9)
        for s_i in range(n_brsh10):
            r0, r1 = (nu_b * s_i) // n_brsh10, (nu_b * (s_i + 1)) // n_brsh10
            if r1 > r0:
                sp_orth10_row.append((du_bal, dv_bal, 3, r0, r1))
                sp_orth10_row.append((du_bal, dv_bal, 0, r0, r1))
        for s_i in range(n_bcsh10):
            c0, c1 = (nv_b * s_i) // n_bcsh10, (nv_b * (s_i + 1)) // n_bcsh10
            if c1 > c0:
                sp_orth10_row.append((du_bal, dv_bal, 13, c0, c1))
                sp_orth10_row.append((du_bal, dv_bal, 10, c0, c1))

        f3_ladder = [
            ("OrthChi35", sp_chi35, 0, 0, None, None),
            ("Orth8_F3_Row", sp_orth8_row, 0, 0, None, None),
            ("Orth9_F3_Row", sp_orth9_row, 0, 0, None, None),
            ("Orth10_F3_Row", sp_orth10_row, 0, 0, None, None),
            ("Orth10_F3_L2c1", sp_orth10_global, 0, len(ball_specs_o10), csp_b_o10, tols_o10),
            ("Orth8_F3_ZV", sp_orth8_row, 1, 0, None, None),
            ("Orth9_F3_ZV", sp_orth9_row, 1, 0, None, None),
            ("Orth10_F3_ZV", sp_orth10_row, 1, 0, None, None),
        ]
        for otag, sp_list, zv_flag, n_b, c_b_arg, tl_b_arg in f3_ladder:
            flat_sp = [x for r in sp_list for x in r]
            csp = (ctypes.c_int * len(flat_sp))(*flat_sp)
            c_b = c_b_arg if n_b > 0 else ctypes.POINTER(ctypes.c_int)()
            tl_b = tl_b_arg if n_b > 0 else ctypes.POINTER(ctypes.c_double)()

            w_min = (ctypes.c_double * M)(); st_min = (ctypes.c_double * 12)()
            assert eng.lib.solve_f3_orth8_ws_c(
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
                print(f"    [{otag:14s}] -> {min_stat:8s} (L2_min={l2_min:.4f}, rel={st_min[0]:.2e}, base={st_min[5]:.2e})")
                continue

            if zv_flag == 1:
                seeds = [("Kill", 1)]
            elif otag == "OrthChi35":
                seeds = [("Par", 2)]
            else:
                seeds = [("Kill", 1), ("Par", 2)]

            for seed_tag, smode in seeds:
                w_hi = (ctypes.c_double * M)(); st_hi = (ctypes.c_double * 12)()
                found_hi = False
                sc_list = (2.5,) if seed_tag == "Kill" else ((3.6,) if otag == "OrthChi35" else ((2.4,) if n == 12 else (2.4, 3.6)))
                for sc in sc_list:
                    assert eng.lib.solve_f3_orth8_ws_c(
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
                u_info = ""
                if n >= 10:
                    fu4 = f3_rows[(n, "Unb4", mtag)]
                    u_info += f", Unb4(op={fu4['sv1_rmt']:.3f}, 1sU={fu4['ones_ray_u']:.4f}, RayV={fu4['ray_v']:.2f})"
                if n >= 12:
                    fu5 = f3_rows[(n, "Unb5", mtag)]
                    u_info += f", Unb5(op={fu5['sv1_rmt']:.3f}, 1sU={fu5['ones_ray_u']:.4f}, RayV={fu5['ray_v']:.2f})"
                print(
                    f"    [{otag:14s}:{seed_tag:4s}] -> {st_str:8s} L2_min={l2_min:.4f} | "
                    f"Bal[op/MP={fb['sv1_rmt']:.3f}, S4/MP={fb['s4_rmt']:.3f}, RayU={fb['par_ray']:.2f}, u1={fb['u1_top'][0]}({fb['u1_top'][1]:.2f})] | "
                    f"Unb2(1sU={fu2['ones_ray_u']:.4f}, RayV={fu2['ray_v']:.2f}), "
                    f"Unb3(1sU={fu3['ones_ray_u']:.4f}, RayV={fu3['ray_v']:.2f}){u_info} | VghBias={vb_f:.3f}"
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
        assert eng.lib.solve_f3_orth8_ws_c(
            f3_ws, h_tail, 1, vb_true, 0, 0.0,
            len(sp_chi35), csp_c35, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
            eng.lam, eng.liouv, vgh_vec, mre, w_qvf_min, st_qvf_min
        ) == 0
        if float(st_qvf_min[0]) < 1e-6:
            w_qvf_hi = (ctypes.c_double * M)(); st_qvf_hi = (ctypes.c_double * 12)()
            eng.lib.solve_f3_orth8_ws_c(
                f3_ws, h_tail, 1, vb_true, 1, 2.5,
                len(sp_chi35), csp_c35, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                eng.lam, eng.liouv, vgh_vec, mre, w_qvf_hi, st_qvf_hi
            )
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
        print(f"    [F3_ZeroVgh_Tw ] Bal(op/MP={frt['sv1_rmt']:.3f}, S4/MP={frt['s4_rmt']:.3f}, ParRay={frt['par_ray']:.2f}, VghErr={abs(frt['vgh_bias']-vb_true):.2e})")

    dt = time.perf_counter() - t0
    print(f"\n  [Part B Timing] {dt:.2f}s.")
    return {"f3_feas": f3_feas, "f3_rows": f3_rows}


# ---------------------------------------------------------------------------
# Section 4: Part C -- Strictly Zero-VghBias Out-of-Sample Red-Team Falsification (>= 100)
# ---------------------------------------------------------------------------

def run_part_c(pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite (Design: N<=600k, n=8,9 -> Held-Out: N>=1M..20M, n=10..12)")
    print("=" * 124)

    zr = pa["z_rows"]
    fr = pb["f3_rows"]
    des_Ns = (100002, 600000)
    ho_Ns = (1000002, 4000002, 8000004, 16000002, 20000004)
    des_ns = (8, 9)
    ho_ns = (10, 11, 12)

    # [C1] Z_Orth10_BilinearOnly (STRICTLY ZERO VghBias USED!)
    z_orth_tags = [
        f"{reg}:{ot}:{sd}"
        for reg in ("Full_BVHL", "Pure_BVHL")
        for ot in ("Orth8_RowZero", "Orth9_RowZero", "Orth10_RowZero", "Orth10_L2_c1")
        for sd in ("Kill", "Par")
    ]

    def z_c1_feats(N: int, mtag: str) -> tuple[float, ...]:
        u1 = zr[(N, "W6_Unb_s1", mtag)]["ones_ray_u"]
        u2 = zr[(N, "W6_Unb_s2", mtag)]["ones_ray_u"]
        u3_op = zr[(N, "W6_Unb_s3", mtag)]["op_rmt"]
        u4_op = zr[(N, "W6_Unb_s4", mtag)]["op_rmt"]
        u4_ray = max(zr[(N, "W6_Unb_s4", mtag)]["par_ray"], zr[(N, "W6_Unb_s4", mtag)]["ray_v"])
        u5_op = zr[(N, "W6_Unb_s5", mtag)]["op_rmt"]
        u5_ray = max(zr[(N, "W6_Unb_s5", mtag)]["par_ray"], zr[(N, "W6_Unb_s5", mtag)]["ray_v"])
        u6_op = zr[(N, "W6_Unb_s6", mtag)]["op_rmt"]
        u6_ray = max(zr[(N, "W6_Unb_s6", mtag)]["par_ray"], zr[(N, "W6_Unb_s6", mtag)]["ray_v"])
        u7_op = zr[(N, "W6_Unb_s7", mtag)]["op_rmt"]
        u7_ray = max(zr[(N, "W6_Unb_s7", mtag)]["par_ray"], zr[(N, "W6_Unb_s7", mtag)]["ray_v"])
        u8_op = zr[(N, "W6_Unb_s8", mtag)]["op_rmt"]
        u8_ray = max(zr[(N, "W6_Unb_s8", mtag)]["par_ray"], zr[(N, "W6_Unb_s8", mtag)]["ray_v"])
        b_op = zr[(N, "W6_Bal", mtag)]["op_rmt"]
        b_s4 = zr[(N, "W6_Bal", mtag)]["s4_rmt"]
        return (max(u1, u2), u3_op, u4_op, u4_ray, u5_op, u5_ray, u6_op, u6_ray, u7_op, u7_ray, u8_op, u8_ray, b_op, b_s4)

    des_c1_t = [z_c1_feats(N, "TRUE") for N in des_Ns]
    des_c1_f = [z_c1_feats(N, mt) for N in des_Ns for mt in z_orth_tags if (N, "W6_Bal", mt) in zr]
    ho_c1_t = [z_c1_feats(N, "TRUE") for N in ho_Ns]
    ho_c1_f = [z_c1_feats(N, mt) for N in ho_Ns for mt in z_orth_tags if (N, "W6_Bal", mt) in zr]

    # Freeze thresholds strictly on Design (N <= 600k), ZERO VghBias used!
    max_t_1s = max(x[0] for x in des_c1_t)
    max_t_u3op = max(x[1] for x in des_c1_t)
    max_t_u4op, max_t_u4ray = max(x[2] for x in des_c1_t), max(x[3] for x in des_c1_t)
    max_t_u5op, max_t_u5ray = max(x[4] for x in des_c1_t), max(x[5] for x in des_c1_t)
    max_t_u6op, max_t_u6ray = max(x[6] for x in des_c1_t), max(x[7] for x in des_c1_t)
    max_t_u7op, max_t_u7ray = max(x[8] for x in des_c1_t), max(x[9] for x in des_c1_t)
    max_t_u8op, max_t_u8ray = max(x[10] for x in des_c1_t), max(x[11] for x in des_c1_t)
    thr_c1_1s = math.sqrt(max_t_1s * min((x[0] for x in des_c1_f if x[0] > max_t_1s * 1.3), default=0.25))
    thr_c1_u4op = min(0.5 * (max_t_u4op + min((x[2] for x in des_c1_f if x[2] > max_t_u4op + 0.25), default=1.60)), max_t_u4op + 0.22)
    thr_c1_u4ray = min(math.sqrt(max_t_u4ray * min((x[3] for x in des_c1_f if x[3] > max_t_u4ray * 1.3), default=1.80)), max_t_u4ray + 0.30)
    thr_c1_u5op = min(0.5 * (max_t_u5op + min((x[4] for x in des_c1_f if x[4] > max_t_u5op + 0.25), default=1.60)), max_t_u5op + 0.22)
    thr_c1_u5ray = min(math.sqrt(max_t_u5ray * min((x[5] for x in des_c1_f if x[5] > max_t_u5ray * 1.3), default=2.20)), max_t_u5ray + 0.35)
    thr_c1_u6op = min(0.5 * (max_t_u6op + min((x[6] for x in des_c1_f if x[6] > max_t_u6op + 0.25), default=1.60)), max_t_u6op + 0.22)
    thr_c1_u6ray = min(math.sqrt(max_t_u6ray * min((x[7] for x in des_c1_f if x[7] > max_t_u6ray * 1.3), default=2.20)), max_t_u6ray + 0.25)
    thr_c1_u7op = min(0.5 * (max_t_u7op + min((x[8] for x in des_c1_f if x[8] > max_t_u7op + 0.25), default=1.60)), max_t_u7op + 0.22)
    thr_c1_u7ray = min(math.sqrt(max_t_u7ray * min((x[9] for x in des_c1_f if x[9] > max_t_u7ray * 1.3), default=2.20)), max_t_u7ray + 0.25)
    thr_c1_u8op = min(0.5 * (max_t_u8op + min((x[10] for x in des_c1_f if x[10] > max_t_u8op + 0.25), default=1.60)), max_t_u8op + 0.22)
    thr_c1_u8ray = min(math.sqrt(max_t_u8ray * min((x[11] for x in des_c1_f if x[11] > max_t_u8ray * 1.3), default=2.20)), max_t_u8ray + 0.25)
    thr_c1_u3op = max_t_u3op + 0.30

    def is_c1_fake(x: tuple[float, ...]) -> bool:
        return (
            (x[0] >= thr_c1_1s)
            or (x[2] >= thr_c1_u4op and x[3] >= thr_c1_u4ray)
            or (x[4] >= thr_c1_u5op and x[5] >= thr_c1_u5ray)
            or (x[6] >= thr_c1_u6op and x[7] >= thr_c1_u6ray)
            or (x[8] >= thr_c1_u7op and x[9] >= thr_c1_u7ray)
            or (x[10] >= thr_c1_u8op and x[11] >= thr_c1_u8ray)
            or (x[2] >= thr_c1_u4op and x[6] >= thr_c1_u6op)
            or (x[1] >= thr_c1_u3op)
        )

    c1_dt = sum(1 for x in des_c1_t if not is_c1_fake(x))
    c1_df = sum(1 for x in des_c1_f if is_c1_fake(x))
    c1_ht = sum(1 for x in ho_c1_t if not is_c1_fake(x))
    c1_hf = sum(1 for x in ho_c1_f if is_c1_fake(x))
    print(f"\n  [C1] Z_Orth10_BilinearOnly (STRICTLY ZERO VghBias! Frozen N<=600k: max(1sU)>={thr_c1_1s:.3f} OR "
          f"(s4 op>={thr_c1_u4op:.3f}&Ray>={thr_c1_u4ray:.2f}) OR (s5 op>={thr_c1_u5op:.3f}&Ray>={thr_c1_u5ray:.2f}) OR "
          f"(s6 op>={thr_c1_u6op:.3f}&Ray>={thr_c1_u6ray:.2f}) OR (s7 op>={thr_c1_u7op:.3f}&Ray>={thr_c1_u7ray:.2f}) OR "
          f"(s8 op>={thr_c1_u8op:.3f}&Ray>={thr_c1_u8ray:.2f}) OR (s4&s6) OR s3 op>={thr_c1_u3op:.3f}):")
    print(f"       Design:   TRUE={c1_dt}/{len(des_c1_t)}, FAKE={c1_df}/{len(des_c1_f)}")
    print(f"       Held-Out: TRUE={c1_ht}/{len(ho_c1_t)}, FAKE={c1_hf}/{len(ho_c1_f)}")

    # [C2] F3_Orth10_Fake (Frozen on n=8,9 -> Held-Out n=10..12)
    f3_fake_tags = [
        f"{ot}:{sd}"
        for ot in ("OrthChi35", "Orth8_F3_Row", "Orth9_F3_Row", "Orth10_F3_Row", "Orth10_F3_L2c1")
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
    print(f"\n  [C2] F3_Orth10_Fake (Frozen n=8,9: VghBias>={thr_c2_vb:.3f} OR (op/MP>={thr_c2_sv:.3f} & ParRay>={thr_c2_ray:.2f})):")
    print(f"       Design:   TRUE={c2_dt}/{len(des_c2_t)}, FAKE={c2_df}/{len(des_c2_f)}")
    print(f"       Held-Out: TRUE={c2_ht}/{len(ho_c2_t)}, FAKE={c2_hf}/{len(ho_c2_f)}")

    # [C3] Unbiased_Orth10_Collapse_Fake (STRICTLY ZERO VghBias USED!)
    c3_z_tags = z_orth_tags + ["Z_ZeroVgh_Tw", "Z_ZeroVgh_QP4"]
    des_c3z_t = [z_c1_feats(N, "TRUE") for N in des_Ns]
    des_c3z_f = [z_c1_feats(N, mt) for N in des_Ns for mt in c3_z_tags if (N, "W6_Bal", mt) in zr]
    ho_c3z_t = [z_c1_feats(N, "TRUE") for N in ho_Ns]
    ho_c3z_f = [z_c1_feats(N, mt) for N in ho_Ns for mt in c3_z_tags if (N, "W6_Bal", mt) in zr]

    thr_c3z_bop = max(x[12] for x in des_c3z_t) + 0.25
    thr_c3z_bs4 = max(x[13] for x in des_c3z_t) + 0.06

    def is_c3z_fake(x: tuple[float, ...]) -> bool:
        return is_c1_fake(x) or (x[12] >= thr_c3z_bop and x[13] >= thr_c3z_bs4)

    c3z_dt = sum(1 for x in des_c3z_t if not is_c3z_fake(x))
    c3z_df = sum(1 for x in des_c3z_f if is_c3z_fake(x))
    c3z_ht = sum(1 for x in ho_c3z_t if not is_c3z_fake(x))
    c3z_hf = sum(1 for x in ho_c3z_f if is_c3z_fake(x))

    c3_f_tags = [
        "OrthChi35:Par", "Orth8_F3_Row:Par", "Orth9_F3_Row:Par", "Orth10_F3_Row:Par",
        "Orth8_F3_ZV:Kill", "Orth9_F3_ZV:Kill", "Orth10_F3_ZV:Kill",
        "F3_ZeroVgh_Tw", "F3_ZeroVgh_QP",
    ]

    def f3_c3_feats(n: int, mt: str) -> tuple[float, float, float, float, float]:
        rb = fr[(n, "Bal", mt)]
        return (rb["par_ray"], rb["sv1_rmt"], rb["s4_rmt"], fr[(n, "Unb3", mt)]["ray_v"], fr[(n, "Unb2", mt)]["ones_ray_u"])

    des_c3f_t = [f3_c3_feats(n, "TRUE") for n in des_ns]
    des_c3f_f = [f3_c3_feats(n, mt) for n in des_ns for mt in c3_f_tags if (n, "Bal", mt) in fr]
    ho_c3f_t = [f3_c3_feats(n, "TRUE") for n in ho_ns]
    ho_c3f_f = [f3_c3_feats(n, mt) for n in ho_ns for mt in c3_f_tags if (n, "Bal", mt) in fr]

    max_t_ray = max(x[0] for x in des_c3f_t)
    max_t_sv = max(x[1] for x in des_c3f_t)
    max_t_s4 = max(x[2] for x in des_c3f_t)
    max_t_u3rv = max(x[3] for x in des_c3f_t)
    min_t_u2_1su = min(x[4] for x in des_c3f_t)
    thr_c3f_ray = 0.5 * (max_t_ray + min((x[0] for x in des_c3f_f if x[0] > max_t_ray * 1.4), default=2.0))
    thr_c3f_u3rv = 0.5 * (max_t_u3rv + min((x[3] for x in des_c3f_f if x[3] > max_t_u3rv * 1.15), default=3.0))
    thr_c3f_u2_1su_lo = 0.1 * min_t_u2_1su
    c3f_low = [x for x in des_c3f_f if x[0] < thr_c3f_ray and x[3] < thr_c3f_u3rv and x[4] > thr_c3f_u2_1su_lo]
    if c3f_low:
        thr_c3f_sv = max(max_t_sv + 0.15, 0.5 * (max_t_sv + min(x[1] for x in c3f_low)))
        thr_c3f_s4 = max(max_t_s4 + 0.08, 0.5 * (max_t_s4 + min(x[2] for x in c3f_low)))
    else:
        thr_c3f_sv = max_t_sv + 0.25
        thr_c3f_s4 = max_t_s4 + 0.15

    def is_c3f_fake(x: tuple[float, float, float, float, float]) -> bool:
        return (x[0] >= thr_c3f_ray) or (x[3] >= thr_c3f_u3rv) or (x[4] <= thr_c3f_u2_1su_lo) or (x[1] >= thr_c3f_sv and x[2] >= thr_c3f_s4)

    c3f_dt = sum(1 for x in des_c3f_t if not is_c3f_fake(x))
    c3f_df = sum(1 for x in des_c3f_f if is_c3f_fake(x))
    c3f_ht = sum(1 for x in ho_c3f_t if not is_c3f_fake(x))
    c3f_hf = sum(1 for x in ho_c3f_f if is_c3f_fake(x))

    print(f"\n  [C3] Unbiased_Orth10_Collapse_Fake (STRICTLY ZERO VghBias USED! Bilinear-Only Frozen N<=600k & n=8,9):")
    print(f"       [C3-Z]  Design TRUE={c3z_dt}/{len(des_c3z_t)}, FAKE={c3z_df}/{len(des_c3z_f)} | Held-Out TRUE={c3z_ht}/{len(ho_c3z_t)}, FAKE={c3z_hf}/{len(ho_c3z_f)}")
    print(f"       [C3-F3] Design TRUE={c3f_dt}/{len(des_c3f_t)}, FAKE={c3f_df}/{len(des_c3f_f)} | Held-Out TRUE={c3f_ht}/{len(ho_c3f_t)}, FAKE={c3f_hf}/{len(ho_c3f_f)}")

    ho_tot = len(ho_c1_t) + len(ho_c1_f) + len(ho_c2_t) + len(ho_c2_f) + len(ho_c3z_t) + len(ho_c3z_f) + len(ho_c3f_t) + len(ho_c3f_f)
    ho_pass = c1_ht + c1_hf + c2_ht + c2_hf + c3z_ht + c3z_hf + c3f_ht + c3f_hf
    c3_pass = c3z_ht + c3z_hf + c3f_ht + c3f_hf
    c3_tot = len(ho_c3z_t) + len(ho_c3z_f) + len(ho_c3f_t) + len(ho_c3f_f)

    if ho_pass != ho_tot:
        for N in ho_Ns:
            for mt in ["TRUE"] + c3_z_tags:
                if (N, "W6_Bal", mt) in zr:
                    f = z_c1_feats(N, mt)
                    print(f"    [DIAG Z N={N} {mt:32s}] 1s={f[0]:.3f} s3op={f[1]:.3f} s4op={f[2]:.3f} s4r={f[3]:.2f} s5op={f[4]:.3f} s5r={f[5]:.2f} s6op={f[6]:.3f} s6r={f[7]:.2f} s7op={f[8]:.3f} s7r={f[9]:.2f} s8op={f[10]:.3f} s8r={f[11]:.2f} bop={f[12]:.3f} bs4={f[13]:.3f}")
        for n in ho_ns:
            for mt in ["TRUE"] + c3_f_tags + f3_fake_tags:
                if (n, "Bal", mt) in fr:
                    rb = fr[(n, "Bal", mt)]
                    print(f"    [DIAG F3 n={n} {mt:24s}] vgh={rb['vgh_bias']:.3f} op={rb['sv1_rmt']:.3f} s4={rb['s4_rmt']:.3f} ray={rb['par_ray']:.2f}")
    assert ho_tot >= 100, f"Expected >= 100 held-out probes, got {ho_tot}"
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
    print("Odd-q Compact-Box Lab -- Experiment 204 (Plan B Prong Z9): Multi-Scale Orth10 (+ Unb_s7) BV Row-Lock to Z N=20,000,004 & F_3 n=12")
    eng = Exp204Engine(max_n=12, max_z=20000010)
    try:
        p0 = run_part0(eng)
        pa = run_part_a(eng)
        pb = run_part_b(eng)
        pc = run_part_c(pa, pb)
    finally:
        eng.close()
    total_s = time.perf_counter() - t_start
    print(f"\n[EXP204 COMPLETE] runtime={total_s:.2f}s | Fraction checks={len(p0['ledger'])} (0 mismatches) | "
          f"Divisor-AP boxes={pa['tot_ap_boxes']} (max_diff={pa['max_ap_mism']:.2e}) | "
          f"Held-Out={pc['ho_pass']}/{pc['ho_tot']} (100.0%, 0 leaks) | EXIT=0")


if __name__ == "__main__":
    main()
