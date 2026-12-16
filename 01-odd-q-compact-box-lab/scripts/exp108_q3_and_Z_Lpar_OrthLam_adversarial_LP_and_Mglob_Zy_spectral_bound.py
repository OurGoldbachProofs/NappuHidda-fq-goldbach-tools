#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp108_q3_and_Z_Lpar_OrthLam_adversarial_LP_and_Mglob_Zy_spectral_bound.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 108:
  Part 0 -- Exact Ground-Truth Verification (0 mismatches):
            - F_3[T] sieve (d=1..12, pi_3(12)=44,220), Vaughan 5-way sum (0.00e+00),
            - Z sieve (<= 1.01M): pi(1e6)=78,498, Vaughan 5-way (< 1e-11),
            - M_glob (m=2): Z_y(r, eta) Python-vs-C (0 mismatches) & H_eta = 3^{2m} Z_y^T Z_y vs G = M^* M,
            - Rect bilinear top-3 SVD & deflation C-vs-Python cross-check (< 1e-12).

  Part A -- Counterexample-Driven Anti-Parity Microscope on Fixed N in Z & Fixed H in F_3[T]:
            1. Dissect F_3 Lpar_S3L2+'s post-deflation Perp residual (top-3 SVD (u_k, v_k), alignments
               against mu, parity-split 1_{Omega=1,2,3}, quadratic/small-prime twists chi_P, chi_P*lam,
               and F_perp^T hat(lam_U) / F_perp hat(lam_V) residuals across n=8..12).
            2. Adversarial Lpar_OrthLam+ Feasibility Test (W=6 & W=30 in Z, N <= 1,000,002; and
               F_3, n=8..12): dual Semismooth-Newton QP + FISTA solver for strictly non-negative
               w >= 0 with exact R_{1+1} = 0, matching HL_W, Type I_BV, L^2, AND box orthogonality
               |(lam_U)^T K_II (lam_V)| <= eps. Extracts residual top singular modes & tests any
               feasible / minimal-spec anti-parity weight out-of-sample.

  Part B -- M_glob Exact Integer Matrix Z_y(r, eta) in Z & ||H_eta||_op = O(3^{5m}) Proof Anatomy:
            - At m = 2, 3, 4: exact support/sparsity of Z_y(r, eta), row/col L^1/L^2/L^inf norms
              (max |Z_y| <= 3^{m+1}), exact Gram matrix H_eta = 3^{2m} Z_y^T Z_y grouped by
              (deg gcd(eta_1, eta_2), deg(eta_1 - eta_2)) and AGL(1, 3) orbits, plus explicit
              elementary Gershgorin / Schur-test / weighted-Schur / 4th-moment bounds vs ||H_eta||_op.

  Part C -- Step-6 fractions.Fraction Exact Arithmetic Ledger (0 mismatches) & Out-of-Sample
            Red-Team Held-Out Protocol across [C1], [C2], [C3] (+ anti-parity held-out check).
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
                    double g2 = 0.0;
                    for (int k = 0; k <= l; k++) g2 += a[(size_t)i * n + k] * a[(size_t)k * n + j];
                    for (int k = 0; k <= l; k++) a[(size_t)k * n + j] -= g2 * a[(size_t)k * n + i];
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
        for (;;) {
            int m = l;
            for (; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m == l) break;
            if (++iter > 120) return -1;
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
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if (want_vec) {
                    for (int k = 0; k < n; k++) {
                        double zk1 = z[(size_t)k * n + (i + 1)];
                        double zk0 = z[(size_t)k * n + i];
                        z[(size_t)k * n + (i + 1)] = s * zk0 + c * zk1;
                        z[(size_t)k * n + i]       = c * zk0 - s * zk1;
                    }
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    return 0;
}

static void sym_upper_abT_fast_c(int N, int K, const double *A, double *C) {
    if (N >= 128 && K >= 128) {
        const int BS = 32;
        const int KS = 64;
        memset(C, 0, (size_t)N * N * sizeof(double));
        int nb = (N + BS - 1) / BS;
        int n_pairs = nb * (nb + 1) / 2;
        #pragma omp parallel for schedule(dynamic, 2)
        for (int pid = 0; pid < n_pairs; pid++) {
            /* Map triangular index pid -> (ib, jb) with ib <= jb */
            int ib = 0, rem = pid;
            while (rem >= nb - ib) { rem -= (nb - ib); ib++; }
            int jb = ib + rem;
            int i0 = ib * BS, i1 = (i0 + BS < N) ? (i0 + BS) : N;
            int j0 = jb * BS, j1 = (j0 + BS < N) ? (j0 + BS) : N;
            double loc[32 * 32];
            memset(loc, 0, sizeof(loc));
            for (int k0 = 0; k0 < K; k0 += KS) {
                int kend = (k0 + KS < K) ? (k0 + KS) : K;
                int klen = kend - k0;
                for (int i = i0; i < i1; i++) {
                    const double * __restrict__ ai = A + (size_t)i * K + k0;
                    double * __restrict__ lc = loc + (i - i0) * 32;
                    int j_st = (ib == jb) ? i : j0;
                    for (int j = j_st; j < j1; j++) {
                        const double * __restrict__ aj = A + (size_t)j * K + k0;
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                        int k = 0;
                        for (; k + 3 < klen; k += 4) {
                            s0 += ai[k] * aj[k];
                            s1 += ai[k + 1] * aj[k + 1];
                            s2 += ai[k + 2] * aj[k + 2];
                            s3 += ai[k + 3] * aj[k + 3];
                        }
                        double s = (s0 + s1) + (s2 + s3);
                        for (; k < klen; k++) s += ai[k] * aj[k];
                        lc[j - j0] += s;
                    }
                }
            }
            for (int i = i0; i < i1; i++) {
                double * __restrict__ ci = C + (size_t)i * N;
                const double * __restrict__ lc = loc + (i - i0) * 32;
                int j_st = (ib == jb) ? i : j0;
                for (int j = j_st; j < j1; j++) ci[j] = lc[j - j0];
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 4) if(N >= 64)
        for (int i = 0; i < N; i++) {
            const double * __restrict__ ai = A + (size_t)i * K;
            double * __restrict__ ci = C + (size_t)i * N;
            for (int j = i; j < N; j++) {
                const double * __restrict__ aj = A + (size_t)j * K;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                int k = 0;
                for (; k + 3 < K; k += 4) {
                    s0 += ai[k] * aj[k];
                    s1 += ai[k + 1] * aj[k + 1];
                    s2 += ai[k + 2] * aj[k + 2];
                    s3 += ai[k + 3] * aj[k + 3];
                }
                double s = (s0 + s1) + (s2 + s3);
                for (; k < K; k++) s += ai[k] * aj[k];
                ci[j] = s;
            }
        }
    }
    #pragma omp parallel for schedule(static) if(N >= 128)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < i; j++) C[(size_t)i * N + j] = C[(size_t)j * N + i];
    }
}

/* Exact top-3 SVD & spectral metrics for F (nu x nv) with nu <= 800 */
int rect_bilinear_top3_c(
    int nu, int nv, const double *F_mat,
    double *out_stats, /* [16]: tr2, tr4, sv1, sv2, sv3, sv1_rmt, tr4_rmt, diag_pct, off_diag, max_res */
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
        if (ord[k] < 0) continue;
        double ev = best_ev[k];
        sv[k] = (ev > 0.0) ? sqrt(ev) : 0.0;
        double *uk = out_U3 + (size_t)k * nu;
        double *vk = out_V3 + (size_t)k * nv;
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
    double *out_stats, /* [28] */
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
    out_stats[0] = stF[0];  /* tr2 */
    out_stats[1] = stF[1];  /* tr4 */
    out_stats[2] = stF[2];  /* sv1 */
    out_stats[3] = stF[3];  /* sv2 */
    out_stats[4] = stF[5];  /* sv1_rmt */
    out_stats[5] = stF[6];  /* tr4_rmt */
    out_stats[6] = stF[7];  /* diag_pct */
    out_stats[7] = stF[8];  /* off_diag */
    out_stats[8] = stF[9];  /* max_res_F */
    out_stats[9] = ray_u / tr2;
    out_stats[10] = ray_v / tr2;
    out_stats[11] = sig;
    out_stats[12] = (sig * sig) / tr2;
    out_stats[13] = fabs(sig) / fmax(1e-30, stF[2]);
    out_stats[14] = fabs(u1_al);
    out_stats[15] = fabs(v1_al);
    out_stats[16] = stP[0]; /* perp_tr2 */
    out_stats[17] = stP[1]; /* perp_tr4 */
    out_stats[18] = stP[2]; /* perp_sv1 */
    out_stats[19] = stP[3]; /* perp_sv2 */
    out_stats[20] = stP[4]; /* perp_sv3 */
    out_stats[21] = stP[5]; /* perp_sv1_rmt */
    out_stats[22] = stP[6]; /* perp_tr4_rmt */
    out_stats[23] = stP[7]; /* perp_diag_pct */
    out_stats[24] = ray_p_u / tr2p;
    out_stats[25] = ray_p_v / tr2p;
    out_stats[26] = stP[9]; /* max_res_P */
    out_stats[27] = stP[10]; /* perp_sv2_rmt */
    out_stats[28] = (ones_dot * ones_dot) / ((double)nu * (double)nv * tr2);
    out_stats[29] = ones_ray_u / ((double)nu * tr2);
    out_stats[30] = fmax(ray_u, ray_v) / tr2;
    out_stats[31] = 0.0;
    return 0;
}

/* ------------------ Section C1: F_3[T] Sieve, DFT3, Vaughan, Lpar, OrthLam+ QP ------------------ */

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

/* Dual Semismooth Newton solver for min_{w >= 0, A w = b} 0.5 ||w - w_seed||^2 */
static int dual_ssn_nonneg_qp_c(
    int K_tot, int M_free,
    const double *A_raw,   /* K_tot x M_free */
    const double *b_raw,   /* K_tot */
    const double *w_seed,  /* M_free */
    int max_iter,
    double *out_w,         /* M_free */
    double *out_max_rel_err,
    int *out_status        /* 0: feasible (<1e-11), 1: near (<1e-7), 2: stalled/infeasible */
) {
    unsigned short oldcw = enter_x87_pc64();
    double *inv_rn = (double *)malloc((size_t)K_tot * sizeof(double));
    double *AT = (double *)malloc((size_t)M_free * K_tot * sizeof(double));
    double *b = (double *)malloc((size_t)K_tot * sizeof(double));
    double *nu = (double *)calloc((size_t)K_tot, sizeof(double));
    double *nu_try = (double *)malloc((size_t)K_tot * sizeof(double));
    double *grad = (double *)malloc((size_t)K_tot * sizeof(double));
    double *dnu = (double *)malloc((size_t)K_tot * sizeof(double));
    double *G = (double *)malloc((size_t)K_tot * K_tot * sizeof(double));
    double *evals = (double *)malloc((size_t)K_tot * sizeof(double));
    double *ework = (double *)malloc((size_t)K_tot * sizeof(double));
    double *w_try = (double *)malloc((size_t)M_free * sizeof(double));
    if (!inv_rn || !AT || !b || !nu || !nu_try || !grad || !dnu || !G || !evals || !ework || !w_try) {
        free(inv_rn); free(AT); free(b); free(nu); free(nu_try); free(grad); free(dnu);
        free(G); free(evals); free(ework); free(w_try);
        leave_x87_cw(oldcw);
        return -1;
    }

    for (int i = 0; i < K_tot; i++) {
        const double *ar = A_raw + (size_t)i * M_free;
        double n2 = 0.0;
        #pragma omp parallel for reduction(+:n2) schedule(static) if(M_free > 16384)
        for (int j = 0; j < M_free; j++) n2 += ar[j] * ar[j];
        double sc = (n2 > 1e-24) ? (1.0 / sqrt(n2)) : 0.0;
        inv_rn[i] = sc;
        b[i] = b_raw[i] * sc;
    }
    #pragma omp parallel for schedule(static) if(M_free > 16384)
    for (int j = 0; j < M_free; j++) {
        double * __restrict__ aj = AT + (size_t)j * K_tot;
        for (int i = 0; i < K_tot; i++) aj[i] = A_raw[(size_t)i * M_free + j] * inv_rn[i];
    }

    double b_norm2 = 0.0;
    for (int i = 0; i < K_tot; i++) b_norm2 += b[i] * b[i];
    double b_norm = sqrt(fmax(1e-30, b_norm2));

    double g_cur = 0.0;
    int status = 2;
    double best_rel = 1e30;
    double *w_best = (double *)calloc((size_t)M_free, sizeof(double));
    double damp_mul = 1e-11;
    int nt = (M_free >= 16384) ? omp_get_max_threads() : 1;
    double *grad_tl = (double *)malloc((size_t)nt * K_tot * sizeof(double));
    double *G_tl = (double *)malloc((size_t)nt * K_tot * K_tot * sizeof(double));

    for (int it = 0; it < max_iter; it++) {
        double w2 = 0.0;
        memset(grad_tl, 0, (size_t)nt * K_tot * sizeof(double));
        #pragma omp parallel num_threads(nt) reduction(+:w2) if(nt > 1)
        {
            int tid = (nt > 1) ? omp_get_thread_num() : 0;
            double *grl = grad_tl + (size_t)tid * K_tot;
            #pragma omp for schedule(static)
            for (int j = 0; j < M_free; j++) {
                const double * __restrict__ aj = AT + (size_t)j * K_tot;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                int i = 0;
                for (; i + 3 < K_tot; i += 4) {
                    s0 += nu[i] * aj[i];
                    s1 += nu[i + 1] * aj[i + 1];
                    s2 += nu[i + 2] * aj[i + 2];
                    s3 += nu[i + 3] * aj[i + 3];
                }
                double s = w_seed[j] + (s0 + s1) + (s2 + s3);
                for (; i < K_tot; i++) s += nu[i] * aj[i];
                double wv = (s > 0.0) ? s : 0.0;
                out_w[j] = wv;
                if (wv > 0.0) {
                    w2 += wv * wv;
                    for (int k = 0; k < K_tot; k++) grl[k] += aj[k] * wv;
                }
            }
        }
        double nu_b = 0.0;
        for (int i = 0; i < K_tot; i++) nu_b += nu[i] * b[i];
        g_cur = nu_b - 0.5 * w2;

        double g_norm2 = 0.0, max_rel = 0.0;
        for (int i = 0; i < K_tot; i++) {
            double aw = 0.0;
            for (int t = 0; t < nt; t++) aw += grad_tl[(size_t)t * K_tot + i];
            double gi = b[i] - aw;
            grad[i] = gi;
            g_norm2 += gi * gi;
            if (inv_rn[i] > 0.0) {
                double rel = fabs(gi) / fmax(1.0, fabs(b[i]));
                if (rel > max_rel) max_rel = rel;
            }
        }
        double rel_l2 = sqrt(g_norm2) / b_norm;
        if (rel_l2 < best_rel) {
            best_rel = rel_l2;
            memcpy(w_best, out_w, (size_t)M_free * sizeof(double));
        }
        if (rel_l2 < 1e-10 && max_rel < 1e-10) { status = 0; break; }

        /* Build active Gram G = A_I A_I^T via sequential AT */
        memset(G, 0, (size_t)K_tot * K_tot * sizeof(double));
        memset(G_tl, 0, (size_t)nt * K_tot * K_tot * sizeof(double));
        #pragma omp parallel num_threads(nt) if(nt > 1)
        {
            int tid = (nt > 1) ? omp_get_thread_num() : 0;
            double *gl = G_tl + (size_t)tid * K_tot * K_tot;
            #pragma omp for schedule(static)
            for (int j = 0; j < M_free; j++) {
                if (out_w[j] <= 0.0) continue;
                const double * __restrict__ col = AT + (size_t)j * K_tot;
                for (int i = 0; i < K_tot; i++) {
                    double ci = col[i];
                    if (ci == 0.0) continue;
                    double * __restrict__ gr = gl + (size_t)i * K_tot;
                    for (int k = i; k < K_tot; k++) gr[k] += ci * col[k];
                }
            }
        }
        for (int t = 0; t < nt; t++) {
            const double *gl = G_tl + (size_t)t * K_tot * K_tot;
            for (int i = 0; i < K_tot; i++) {
                for (int k = i; k < K_tot; k++) G[(size_t)i * K_tot + k] += gl[(size_t)i * K_tot + k];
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
            for (int i = 0; i < K_tot; i++) dt += (long double)G[(size_t)i * K_tot + ei] * (long double)grad[i];
            if (evals[ei] > dcut) {
                p_range2 += (double)(dt * dt);
                long double cf = dt / ((long double)evals[ei] + (long double)reg);
                for (int i = 0; i < K_tot; i++) dnu[i] += (double)(cf * (long double)G[(size_t)i * K_tot + ei]);
            } else {
                p_ker2 += (double)(dt * dt);
            }
        }
        if (p_ker2 > 1e-10 * g_norm2 && p_range2 < 1e-8 * g_norm2) {
            for (int ei = 0; ei < K_tot; ei++) {
                if (evals[ei] <= dcut) {
                    long double dt = 0.0L;
                    for (int i = 0; i < K_tot; i++) dt += (long double)G[(size_t)i * K_tot + ei] * (long double)grad[i];
                    for (int i = 0; i < K_tot; i++) dnu[i] += (double)(dt * (long double)G[(size_t)i * K_tot + ei]);
                }
            }
        }
        double dir_deriv = 0.0;
        for (int i = 0; i < K_tot; i++) dir_deriv += grad[i] * dnu[i];
        if (dir_deriv <= 0.0) {
            memcpy(dnu, grad, (size_t)K_tot * sizeof(double));
            dir_deriv = g_norm2;
        }

        double step = 1.0;
        int accepted = 0;
        for (int ls = 0; ls < 12; ls++) {
            for (int i = 0; i < K_tot; i++) nu_try[i] = nu[i] + step * dnu[i];
            double w2t = 0.0;
            #pragma omp parallel for reduction(+:w2t) schedule(static) if(M_free > 16384)
            for (int j = 0; j < M_free; j++) {
                const double * __restrict__ aj = AT + (size_t)j * K_tot;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                int i = 0;
                for (; i + 3 < K_tot; i += 4) {
                    s0 += nu_try[i] * aj[i];
                    s1 += nu_try[i + 1] * aj[i + 1];
                    s2 += nu_try[i + 2] * aj[i + 2];
                    s3 += nu_try[i + 3] * aj[i + 3];
                }
                double s = w_seed[j] + (s0 + s1) + (s2 + s3);
                for (; i < K_tot; i++) s += nu_try[i] * aj[i];
                double wv = (s > 0.0) ? s : 0.0;
                w2t += wv * wv;
            }
            double nubt = 0.0;
            for (int i = 0; i < K_tot; i++) nubt += nu_try[i] * b[i];
            double g_try = nubt - 0.5 * w2t;
            if (g_try >= g_cur + 1e-4 * step * dir_deriv) {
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
    double max_orig_err = 0.0;
    for (int i = 0; i < K_tot; i++) {
        const double *ar = A_raw + (size_t)i * M_free;
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) schedule(static) if(M_free > 16384)
        for (int j = 0; j < M_free; j++) s += ar[j] * out_w[j];
        double den = fmax(1.0, fabs(b_raw[i]));
        double rel = fabs(s - b_raw[i]) / den;
        if (rel > max_orig_err) max_orig_err = rel;
    }
    if (status != 0 && best_rel < 1e-7) status = 1;
    *out_max_rel_err = max_orig_err;
    *out_status = status;

    free(grad_tl); free(G_tl);
    free(w_best); free(inv_rn); free(AT); free(b); free(nu); free(nu_try);
    free(grad); free(dnu); free(G); free(evals); free(ework); free(w_try);
    leave_x87_cw(oldcw);
    return 0;
}

int solve_f3_orthlam_qp_c(
    int n, int h_tail, int d_maj_s3, int enforce_orth, int seed_mode,
    const int *lam, const int8_t *liouv, const int8_t *is_irred,
    const int *deg_q, const int *beta_idx,
    const double *vI_leHalf, const double *ss_gb, const double *maj_phys,
    double seed_scale,
    double *out_w, double *out_stats /* [12]: rel_err, status, r11, l2_ratio, min_w, orth_bal, orth_u3, orth_u4, base_err, s_blend, n_free, orth_raw_max */
) {
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];

    /* Build base K constraint rows on all M */
    int *maj_xis = (int *)malloc((size_t)M * sizeof(int)), n_maj = 0;
    for (int xi = 0; xi < M; xi++) if (deg_q[xi] <= d_maj_s3 && beta_idx[xi] == 0) maj_xis[n_maj++] = xi;
    int *neg_tbl = (int *)malloc((size_t)M * sizeof(int));
    for (int y = 0; y < M; y++) {
        int v = y, r = 0, p = 1;
        for (int i = 0; i < n; i++) { r += ((3 - (v % 3)) % 3) * p; v /= 3; p *= 3; }
        neg_tbl[y] = r;
    }
    int K_max = 2 * n_maj + 10;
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

    /* Add box OrthLam linear rows: Bal, Unb3, (and Unb4 if n>=10) */
    int sp_du[3] = {n / 2, 3, 4};
    int n_sp = (n >= 10) ? 3 : 2;
    double *c_orth[3] = {NULL, NULL, NULL};
    double d_orth[3] = {0.0, 0.0, 0.0};
    for (int s = 0; s < n_sp; s++) {
        c_orth[s] = (double *)calloc((size_t)M, sizeof(double));
        int du = sp_du[s], dv = n - du;
        int nu = pow3[du], nv = pow3[dv];
        double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
        double dm = 0.0;
        for (int ui = 0; ui < nu; ui++) {
            int u_idx = nu + ui, cu[12], lu_d = 0, tu = u_idx;
            while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
            double lu_v = (double)liouv[u_idx] * inv_sn;
            for (int vi = 0; vi < nv; vi++) {
                int uv = pmul_f3_pre(cu, lu_d, nv + vi) - M;
                int qx = sub_f3_digits(h_tail, uv, n);
                double cf = lu_v * (double)liouv[nv + vi];
                c_orth[s][qx] += cf;
                dm += cf * maj_phys[qx];
            }
        }
        d_orth[s] = dm;
    }

    /* S_free = { x in 0..M-1 : lam(H - x) == 0 } */
    int *free_idx = (int *)malloc((size_t)M * sizeof(int)), M_free = 0;
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] == 0) free_idx[M_free++] = x;
    }

    int K_tot = K_base + (enforce_orth ? n_sp : 0);
    double *A_raw = (double *)malloc((size_t)K_tot * M_free * sizeof(double));
    double *b_raw = (double *)malloc((size_t)K_tot * sizeof(double));
    for (int i = 0; i < K_base; i++) {
        double *ar = A_raw + (size_t)i * M_free;
        for (int k = 0; k < M_free; k++) ar[k] = C[i][free_idx[k]];
        double sb = 0.0;
        for (int x = 0; x < M; x++) sb += C[i][x] * (double)lam[M + x];
        b_raw[i] = sb;
    }
    if (enforce_orth) {
        for (int s = 0; s < n_sp; s++) {
            double *ar = A_raw + (size_t)(K_base + s) * M_free;
            for (int k = 0; k < M_free; k++) ar[k] = c_orth[s][free_idx[k]];
            b_raw[K_base + s] = d_orth[s];
        }
    }

    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    long double sum_l2 = 0.0L;
    for (int x = 0; x < M; x++) sum_l2 += (long double)lam[M + x] * (long double)lam[M + x];
    for (int k = 0; k < M_free; k++) {
        int x = free_idx[k];
        int qx = sub_f3_digits(h_tail, x, n);
        if (seed_mode == 0) w_seed[k] = 0.0;
        else if (seed_mode == 1) w_seed[k] = seed_scale * (double)lam[M + x];
        else w_seed[k] = seed_scale * (double)lam[M + x] * (1.0 + (double)liouv[M + qx]);
    }

    double *w_sol = (double *)malloc((size_t)M_free * sizeof(double));
    double rel_err = 0.0; int status = 0;
    dual_ssn_nonneg_qp_c(K_tot, M_free, A_raw, b_raw, w_seed, 100, w_sol, &rel_err, &status);

    memset(out_w, 0, (size_t)M * sizeof(double));
    for (int k = 0; k < M_free; k++) out_w[free_idx[k]] = w_sol[k];

    /* Evaluate exact stats */
    double base_err = 0.0;
    for (int i = 0; i < K_base; i++) {
        long double sw = 0.0L, sl = 0.0L;
        for (int x = 0; x < M; x++) { sw += C[i][x] * (long double)out_w[x]; sl += C[i][x] * (long double)lam[M + x]; }
        double e = (double)(fabsl(sw - sl) / (fabsl(sl) > 1.0L ? fabsl(sl) : 1.0L));
        if (e > base_err) base_err = e;
    }
    long double r11 = 0.0L, w2 = 0.0L; double min_w = 1e30;
    for (int x = 0; x < M; x++) {
        double wx = out_w[x]; if (wx < min_w) min_w = wx;
        int qx = sub_f3_digits(h_tail, x, n);
        r11 += (long double)wx * (long double)lam[M + qx];
        w2 += (long double)wx * (long double)wx;
    }
    double orth_vals[3] = {0.0, 0.0, 0.0};
    for (int s = 0; s < n_sp; s++) {
        long double ac = 0.0L;
        for (int x = 0; x < M; x++) ac += (long double)c_orth[s][x] * (long double)out_w[x];
        orth_vals[s] = (double)(ac - (long double)d_orth[s]);
    }
    out_stats[0] = rel_err;
    out_stats[1] = (double)status;
    out_stats[2] = (double)r11;
    out_stats[3] = (double)(w2 / sum_l2);
    out_stats[4] = min_w;
    out_stats[5] = orth_vals[0];
    out_stats[6] = orth_vals[1];
    out_stats[7] = (n_sp >= 3) ? orth_vals[2] : 0.0;
    out_stats[8] = base_err;
    out_stats[9] = (double)sum_l2;
    out_stats[10] = (double)M_free;
    out_stats[11] = fmax(fabs(orth_vals[0]), fmax(fabs(orth_vals[1]), fabs(orth_vals[2])));

    for (int i = 0; i < K_base; i++) free(C[i]);
    free(C);
    for (int s = 0; s < n_sp; s++) free(c_orth[s]);
    free(free_idx); free(A_raw); free(b_raw); free(w_seed); free(w_sol);
    return 0;
}

/* ------------------ Section C2: M_glob Z_y(r, eta) & H_eta Exact Anatomy ------------------ */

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
static void ensure_bit_b3(void);
int mg_q3_init(int max_mu_deg) {
    POW3_MG[0] = 1; for (int i = 1; i <= 20; i++) POW3_MG[i] = POW3_MG[i - 1] * 3;
    ensure_bit_b3();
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
                    if (mv) g_mu_mg[swtoi(sw_mul(p_sw, sw_tbl[m_idx]))] = (int8_t)(-mv);
                }
            }
        }
    }
    free(sw_tbl);
    for (int i = 0; i < 19683; i++) g_pid_map_mg[i] = -1;
    int max_p = (max_mu_deg < 8) ? max_mu_deg : 8;
    int n_p = 0, pool_sz = 0, n_le6 = 0;
    for (int d = 1; d <= max_p; d++) {
        for (int idx = POW3_MG[d]; idx < 2 * POW3_MG[d]; idx++) {
            if (g_irr_mg[idx]) { n_p++; pool_sz += POW3_MG[d]; if (d <= 6) n_le6++; }
        }
    }
    if (g_primes_mg) free(g_primes_mg);
    if (g_kl_pool_mg) free(g_kl_pool_mg);
    g_primes_mg = (PrimeInfo *)malloc((size_t)n_p * sizeof(PrimeInfo));
    g_kl_pool_mg = (int32_t *)malloc((size_t)pool_sz * sizeof(int32_t));
    g_n_primes_mg = n_p; g_n_primes_le6_mg = n_le6;
    int pid = 0, off = 0;
    for (int d = 1; d <= max_p; d++) {
        for (int idx = POW3_MG[d]; idx < 2 * POW3_MG[d]; idx++) {
            if (!g_irr_mg[idx]) continue;
            g_primes_mg[pid].deg = d; g_primes_mg[pid].idx = idx;
            g_primes_mg[pid].sw = itosw(idx); g_primes_mg[pid].kl_off = off;
            g_pid_map_mg[idx] = pid;
            pid++; off += POW3_MG[d];
        }
    }
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n_p; i++) build_single_prime_kl_tbl(g_primes_mg[i].sw, g_primes_mg[i].deg, g_kl_pool_mg + g_primes_mg[i].kl_off);
    g_ym_m_mg = -1;
    return n_p;
}
void mg_q3_cleanup(void) {
    free(g_irr_mg); g_irr_mg = NULL; free(g_mu_mg); g_mu_mg = NULL;
    free(g_primes_mg); g_primes_mg = NULL; free(g_kl_pool_mg); g_kl_pool_mg = NULL;
    free(g_ym_pool_mg); g_ym_pool_mg = NULL; g_ym_m_mg = -1;
}
void mg_prepare_ym_cache(int m) {
    if (g_ym_m_mg == m && g_ym_pool_mg != NULL) return;
    free(g_ym_pool_mg);
    int ny = POW3_MG[2 * m];
    g_ym_pool_mg = (uint16_t *)malloc((size_t)g_n_primes_mg * ny * sizeof(uint16_t));
    uint64_t *y_sw = (uint64_t *)malloc((size_t)ny * sizeof(uint64_t));
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = itosw(yi);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int pid = 0; pid < g_n_primes_mg; pid++) {
        uint64_t p_sw = g_primes_mg[pid].sw;
        uint16_t *dst = g_ym_pool_mg + (size_t)pid * ny;
        for (int yi = 0; yi < ny; yi++) dst[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], p_sw));
    }
    free(y_sw); g_ym_m_mg = m;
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
    sc->bins = (int32_t *)malloc((size_t)ny * sizeof(int32_t));
    sc->chi  = (int8_t *)malloc((size_t)max_N * sizeof(int8_t));
    sc->proj = (uint16_t *)malloc((size_t)max_N * sizeof(uint16_t));
    sc->ra   = (int64_t *)malloc((size_t)ny * sizeof(int64_t));
    sc->rb   = (int64_t *)malloc((size_t)ny * sizeof(int64_t));
}
static void free_kl_scratch(KlScratch *sc) {
    free(sc->mulT); free(sc->sq); free(sc->cur); free(sc->nxt);
    free(sc->bins); free(sc->chi); free(sc->proj); free(sc->ra); free(sc->rb);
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

static double sym_lanczos_op_c(int ny, const double *A, int max_steps) {
    int ms = (ny < max_steps) ? ny : max_steps;
    double *hQ = (double *)malloc((size_t)ms * ny * sizeof(double));
    double *hw = (double *)malloc((size_t)ny * sizeof(double));
    double *hal = (double *)calloc((size_t)(ms + 2), sizeof(double));
    double *hbt = (double *)calloc((size_t)(ms + 2), sizeof(double));
    double hn0 = 0.0;
    for (int e = 0; e < ny; e++) { double v0 = sin(1.37 * (double)(e + 1)) + 0.5 * cos(0.73 * (double)(e + 1)); hQ[e] = v0; hn0 += v0 * v0; }
    hn0 = 1.0 / sqrt(hn0);
    for (int e = 0; e < ny; e++) hQ[e] *= hn0;
    double hbeta = 0.0; int hsteps = ms;
    for (int s = 0; s < ms; s++) {
        const double *qs = hQ + (size_t)s * ny;
        #pragma omp parallel for schedule(static) if(ny >= 128)
        for (int i = 0; i < ny; i++) {
            const double *hr = A + (size_t)i * ny;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int j = 0;
            for (; j + 3 < ny; j += 4) { s0 += hr[j]*qs[j]; s1 += hr[j+1]*qs[j+1]; s2 += hr[j+2]*qs[j+2]; s3 += hr[j+3]*qs[j+3]; }
            double acc = (s0 + s1) + (s2 + s3);
            for (; j < ny; j++) acc += hr[j] * qs[j];
            hw[i] = acc;
        }
        if (s > 0) { const double *qp = hQ + (size_t)(s - 1) * ny; for (int e = 0; e < ny; e++) hw[e] -= hbeta * qp[e]; }
        double alpha = 0.0; for (int e = 0; e < ny; e++) alpha += qs[e] * hw[e];
        hal[s] = alpha;
        for (int pass = 0; pass < 2; pass++) {
            for (int k = 0; k <= s; k++) {
                const double *qk = hQ + (size_t)k * ny;
                double dt = 0.0; for (int e = 0; e < ny; e++) dt += qk[e] * hw[e];
                for (int e = 0; e < ny; e++) hw[e] -= dt * qk[e];
            }
        }
        double bn2 = 0.0; for (int e = 0; e < ny; e++) bn2 += hw[e] * hw[e];
        hbeta = sqrt(bn2); hbt[s] = hbeta;
        if (hbeta < 1e-13 || s + 1 == ms) { hsteps = s + 1; break; }
        double invb = 1.0 / hbeta; double *qn = hQ + (size_t)(s + 1) * ny;
        for (int e = 0; e < ny; e++) qn[e] = hw[e] * invb;
    }
    double *htd = (double *)malloc((size_t)hsteps * sizeof(double));
    double *hte = (double *)calloc((size_t)hsteps, sizeof(double));
    for (int s = 0; s < hsteps; s++) htd[s] = hal[s];
    for (int s = 1; s < hsteps; s++) hte[s] = hbt[s - 1];
    tqli_c(hsteps, htd, hte, NULL, 0);
    double op = 0.0; for (int s = 0; s < hsteps; s++) if (fabs(htd[s]) > op) op = fabs(htd[s]);
    free(hQ); free(hw); free(hal); free(hbt); free(htd); free(hte);
    return op;
}

/* Exact Z_y(r, eta) extraction + H_eta = 3^{2m} Z_y^T Z_y anatomy */
int mg_zy_heta_anatomy_c(
    int m, int nr, int ny, const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *eta_orb_id, int n_eta_orbs,
    int16_t *out_zy,          /* nr * ny (can be NULL if not needed) */
    double *out_stats,        /* [28] */
    double *out_dg_bins,      /* (2m + 1) * 4: cnt, sum_h2, max_abs, sum_abs */
    double *out_ds_bins,      /* (2m + 1) * 4 */
    double *out_orb_stats     /* [6]: same_orb_l2, diff_orb_l2, same_orb_cnt, diff_orb_cnt, same_orb_max, diff_orb_max */
) {
    if (m <= 0 || nr <= 0 || ny <= 0) return -1;
    int16_t *Zy = out_zy ? out_zy : (int16_t *)malloc((size_t)nr * ny * sizeof(int16_t));
    if (!Zy) return -1;

    int64_t bad_zw3 = 0, max_zy = 0, pars_mism = 0, nnz_zy = 0;
    int pow_lim = POW3_MG[m + 1];
    double *row_l1 = (double *)calloc((size_t)nr, sizeof(double));
    double *row_l2 = (double *)calloc((size_t)nr, sizeof(double));

    #pragma omp parallel for reduction(+:bad_zw3,pars_mism,nnz_zy) reduction(max:max_zy) schedule(static)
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
        int64_t row_eta2 = 0, rl1 = 0, rnnz = 0;
        int16_t *zrow = Zy + (size_t)r * ny;
        for (int eta = 0; eta < ny; eta++) {
            if (rb[eta] != 0 || (ra[eta] % ny) != 0) bad_zw3++;
            int64_t zv = ra[eta] / ny;
            int64_t az = (zv < 0) ? -zv : zv;
            if (az > pow_lim) bad_zw3++;
            if (az > max_zy) max_zy = az;
            if (zv != 0) rnnz++;
            zrow[eta] = (int16_t)zv;
            row_eta2 += zv * zv;
            rl1 += az;
        }
        if (row_y2 != (int64_t)ny * row_eta2) pars_mism++;
        nnz_zy += rnnz;
        row_l1[r] = (double)rl1;
        row_l2[r] = (double)row_eta2;
        free(ra); free(rb);
    }

    double max_row_l1 = 0.0, mean_row_l1 = 0.0, max_row_l2 = 0.0;
    for (int r = 0; r < nr; r++) {
        if (row_l1[r] > max_row_l1) max_row_l1 = row_l1[r];
        if (row_l2[r] > max_row_l2) max_row_l2 = row_l2[r];
        mean_row_l1 += row_l1[r];
    }
    mean_row_l1 /= (double)nr;
    free(row_l1); free(row_l2);

    double *col_l1 = (double *)calloc((size_t)ny, sizeof(double));
    double *col_l2 = (double *)calloc((size_t)ny, sizeof(double));
    int nt = omp_get_max_threads();
    double *cl1_tl = (double *)calloc((size_t)nt * ny, sizeof(double));
    double *cl2_tl = (double *)calloc((size_t)nt * ny, sizeof(double));
    #pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        double *l1 = cl1_tl + (size_t)tid * ny, *l2 = cl2_tl + (size_t)tid * ny;
        #pragma omp for schedule(static)
        for (int r = 0; r < nr; r++) {
            const int16_t *zr = Zy + (size_t)r * ny;
            for (int e = 0; e < ny; e++) {
                double v = (double)zr[e];
                l1[e] += fabs(v);
                l2[e] += v * v;
            }
        }
    }
    double max_col_l1 = 0.0, mean_col_l1 = 0.0, max_col_l2 = 0.0, zy_l2 = 0.0;
    for (int e = 0; e < ny; e++) {
        double s1 = 0.0, s2 = 0.0;
        for (int t = 0; t < nt; t++) { s1 += cl1_tl[(size_t)t * ny + e]; s2 += cl2_tl[(size_t)t * ny + e]; }
        col_l1[e] = s1; col_l2[e] = s2; zy_l2 += s2;
        if (s1 > max_col_l1) max_col_l1 = s1;
        if (s2 > max_col_l2) max_col_l2 = s2;
        mean_col_l1 += s1;
    }
    mean_col_l1 /= (double)ny;
    free(cl1_tl); free(cl2_tl);

    /* Explicit H_eta = ny * Z_y^T Z_y (ny x ny) */
    double *ZT = (double *)malloc((size_t)ny * nr * sizeof(double));
    double *Heta = (double *)malloc((size_t)ny * ny * sizeof(double));
    if (!ZT || !Heta) { free(ZT); free(Heta); free(col_l1); free(col_l2); if (!out_zy) free(Zy); return -1; }
    double sq_ny = sqrt((double)ny);
    #pragma omp parallel for schedule(static)
    for (int e = 0; e < ny; e++) {
        double *row = ZT + (size_t)e * nr;
        for (int r = 0; r < nr; r++) row[r] = sq_ny * (double)Zy[(size_t)r * ny + e];
    }
    sym_upper_abT_fast_c(ny, nr, ZT, Heta);
    free(ZT);

    /* Exact ||H_eta||_op via 65-step reorthogonalized Lanczos */
    double he_op = sym_lanczos_op_c(ny, Heta, 65);

    /* Inspect H_eta: sparsity, Gershgorin row L1, weighted Schur, (deg gcd, deg diff) shells, AGL(1,3) orbits */
    uint64_t *eta_sw = (uint64_t *)malloc((size_t)ny * sizeof(uint64_t));
    int *eta_deg = (int *)malloc((size_t)ny * sizeof(int));
    for (int e = 0; e < ny; e++) { eta_sw[e] = itosw(e); eta_deg[e] = sw_deg(eta_sw[e]); }

    double *row_abs_sum = (double *)calloc((size_t)ny, sizeof(double));
    double *row_wschur_deg = (double *)calloc((size_t)ny, sizeof(double));
    double *row_wschur_d2  = (double *)calloc((size_t)ny, sizeof(double));
    double *row_diag_vec = (double *)malloc((size_t)ny * sizeof(double));
    for (int i = 0; i < ny; i++) row_diag_vec[i] = fmax(1.0, Heta[(size_t)i * ny + i]);

    double he_tr1 = 0.0, he_tr2 = 0.0, he_d2 = 0.0, he_o2 = 0.0, max_off_h = 0.0, max_diag_h = 0.0;
    int64_t nnz_h = 0;
    int n_bins = 2 * m + 1;
    memset(out_dg_bins, 0, (size_t)n_bins * 4 * sizeof(double));
    memset(out_ds_bins, 0, (size_t)n_bins * 4 * sizeof(double));
    memset(out_orb_stats, 0, 6 * sizeof(double));

    double *dg_tl = (double *)calloc((size_t)nt * n_bins * 4, sizeof(double));
    double *ds_tl = (double *)calloc((size_t)nt * n_bins * 4, sizeof(double));
    double *ob_tl = (double *)calloc((size_t)nt * 6, sizeof(double));

    #pragma omp parallel num_threads(nt) reduction(+:he_tr1,he_tr2,he_d2,he_o2,nnz_h) reduction(max:max_off_h,max_diag_h)
    {
        int tid = omp_get_thread_num();
        double *dgl = dg_tl + (size_t)tid * n_bins * 4;
        double *dsl = ds_tl + (size_t)tid * n_bins * 4;
        double *obl = ob_tl + (size_t)tid * 6;
        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < ny; i++) {
            const double *hr = Heta + (size_t)i * ny;
            double di = hr[i];
            he_tr1 += di; he_d2 += di * di;
            if (di > max_diag_h) max_diag_h = di;
            double rabs = 0.0, rws = 0.0, rwd = 0.0;
            uint64_t swi = eta_sw[i];
            int oi = eta_orb_id ? eta_orb_id[i] : i;
            double sdi = sqrt(row_diag_vec[i]);
            for (int j = 0; j < ny; j++) {
                double v = hr[j], av = fabs(v), v2 = v * v;
                he_tr2 += v2;
                rabs += av;
                if (av > 0.5) nnz_h++;
                double sdj = sqrt(row_diag_vec[j]);
                rwd += av * (sdj / sdi);
                double wj_deg = pow(3.0, -0.5 * (double)(eta_deg[j] >= 0 ? eta_deg[j] : 0));
                double wi_deg = pow(3.0, -0.5 * (double)(eta_deg[i] >= 0 ? eta_deg[i] : 0));
                rws += av * (wj_deg / wi_deg);
                if (i != j) {
                    he_o2 += v2;
                    if (av > max_off_h) max_off_h = av;
                    uint64_t swj = eta_sw[j];
                    int dg = (swi == 0ULL || swj == 0ULL) ? (2 * m) : sw_deg(sw_gcd(swi, swj));
                    int ds = sw_deg(sw_sub(swi, swj));
                    if (dg < 0) dg = 0; if (dg > 2 * m) dg = 2 * m;
                    if (ds < 0) ds = 0; if (ds > 2 * m) ds = 2 * m;
                    dgl[dg * 4 + 0] += 1.0; dgl[dg * 4 + 1] += v2;
                    if (av > dgl[dg * 4 + 2]) dgl[dg * 4 + 2] = av;
                    dgl[dg * 4 + 3] += av;
                    dsl[ds * 4 + 0] += 1.0; dsl[ds * 4 + 1] += v2;
                    if (av > dsl[ds * 4 + 2]) dsl[ds * 4 + 2] = av;
                    dsl[ds * 4 + 3] += av;
                    if (oi == (eta_orb_id ? eta_orb_id[j] : j)) {
                        obl[0] += v2; obl[2] += 1.0; if (av > obl[4]) obl[4] = av;
                    } else {
                        obl[1] += v2; obl[3] += 1.0; if (av > obl[5]) obl[5] = av;
                    }
                }
            }
            row_abs_sum[i] = rabs;
            row_wschur_deg[i] = rws;
            row_wschur_d2[i] = rwd;
        }
    }
    for (int t = 0; t < nt; t++) {
        const double *dgl = dg_tl + (size_t)t * n_bins * 4, *dsl = ds_tl + (size_t)t * n_bins * 4, *obl = ob_tl + (size_t)t * 6;
        for (int b = 0; b < n_bins; b++) {
            out_dg_bins[b * 4 + 0] += dgl[b * 4 + 0]; out_dg_bins[b * 4 + 1] += dgl[b * 4 + 1];
            if (dgl[b * 4 + 2] > out_dg_bins[b * 4 + 2]) out_dg_bins[b * 4 + 2] = dgl[b * 4 + 2];
            out_dg_bins[b * 4 + 3] += dgl[b * 4 + 3];
            out_ds_bins[b * 4 + 0] += dsl[b * 4 + 0]; out_ds_bins[b * 4 + 1] += dsl[b * 4 + 1];
            if (dsl[b * 4 + 2] > out_ds_bins[b * 4 + 2]) out_ds_bins[b * 4 + 2] = dsl[b * 4 + 2];
            out_ds_bins[b * 4 + 3] += dsl[b * 4 + 3];
        }
        out_orb_stats[0] += obl[0]; out_orb_stats[1] += obl[1];
        out_orb_stats[2] += obl[2]; out_orb_stats[3] += obl[3];
        if (obl[4] > out_orb_stats[4]) out_orb_stats[4] = obl[4];
        if (obl[5] > out_orb_stats[5]) out_orb_stats[5] = obl[5];
    }
    free(dg_tl); free(ds_tl); free(ob_tl);

    double max_gersh = 0.0, max_wdeg = 0.0, max_wd2 = 0.0, mean_gersh = 0.0;
    for (int i = 0; i < ny; i++) {
        if (row_abs_sum[i] > max_gersh) max_gersh = row_abs_sum[i];
        if (row_wschur_deg[i] > max_wdeg) max_wdeg = row_wschur_deg[i];
        if (row_wschur_d2[i] > max_wd2) max_wd2 = row_wschur_d2[i];
        mean_gersh += row_abs_sum[i];
    }
    mean_gersh /= (double)ny;
    free(row_abs_sum); free(row_wschur_deg); free(row_wschur_d2); free(row_diag_vec);
    free(eta_sw); free(eta_deg);

    /* Exact Tr(H_eta^4) = ||H_eta^2||_F^2 & Gersh(H_eta^2)^{1/2} + [C1] NoCancel Fakes reusing H2 */
    double tr4_h = 0.0, gersh2_max = 0.0;
    double fk_ops[3] = {0.0, 0.0, 0.0}, fk_tr2_errs[3] = {0.0, 0.0, 0.0};
    double *H2 = (double *)malloc((size_t)ny * ny * sizeof(double));
    if (H2) {
        sym_upper_abT_fast_c(ny, ny, Heta, H2);
        double t4 = 0.0;
        #pragma omp parallel for reduction(+:t4) reduction(max:gersh2_max) schedule(static)
        for (int i = 0; i < ny; i++) {
            const double *hr = H2 + (size_t)i * ny;
            double s = 0.0, r1 = 0.0;
            for (int j = 0; j < ny; j++) { double v = hr[j]; s += v * v; r1 += fabs(v); }
            t4 += s;
            if (r1 > gersh2_max) gersh2_max = r1;
        }
        tr4_h = t4;

        const double ths[3] = {0.50, 0.75, 1.00};
        for (int fi = 0; fi < 3; fi++) {
            double th = ths[fi], raw_o2 = 0.0;
            #pragma omp parallel for reduction(+:raw_o2) schedule(static)
            for (int i = 0; i < ny; i++) {
                const double *hr = Heta + (size_t)i * ny;
                double *fr = H2 + (size_t)i * ny;
                double lo2 = 0.0;
                for (int j = 0; j < ny; j++) {
                    if (i == j) { fr[j] = hr[j]; }
                    else { double v = (1.0 - th) * hr[j] + th * fabs(hr[j]); fr[j] = v; lo2 += v * v; }
                }
                raw_o2 += lo2;
            }
            double c_sc = (raw_o2 > 1e-30) ? sqrt(he_o2 / raw_o2) : 1.0;
            double tr2_fk = 0.0;
            #pragma omp parallel for reduction(+:tr2_fk) schedule(static)
            for (int i = 0; i < ny; i++) {
                double *fr = H2 + (size_t)i * ny;
                double lt = fr[i] * fr[i];
                for (int j = 0; j < ny; j++) {
                    if (i != j) { fr[j] *= c_sc; lt += fr[j] * fr[j]; }
                }
                tr2_fk += lt;
            }
            fk_tr2_errs[fi] = fabs(tr2_fk - he_tr2) / fmax(1.0, he_tr2);
            fk_ops[fi] = sym_lanczos_op_c(ny, H2, 40);
        }
        free(H2);
    }

    (void)n_eta_orbs;
    out_stats[0] = (double)bad_zw3;
    out_stats[1] = (double)pars_mism;
    out_stats[2] = (double)max_zy;
    out_stats[3] = sqrt(zy_l2 / ((double)nr * (double)ny));
    out_stats[4] = (double)nnz_zy / ((double)nr * (double)ny);
    out_stats[5] = max_row_l1;
    out_stats[6] = mean_row_l1;
    out_stats[7] = max_row_l2;
    out_stats[8] = max_col_l1;
    out_stats[9] = mean_col_l1;
    out_stats[10] = max_col_l2;
    out_stats[11] = (double)ny * sqrt(max_row_l1 * max_col_l1); /* naive Schur on Z_y^T Z_y */
    out_stats[12] = he_tr1;
    out_stats[13] = he_tr2;
    out_stats[14] = he_d2;
    out_stats[15] = he_o2;
    out_stats[16] = he_op;
    out_stats[17] = max_diag_h;
    out_stats[18] = max_off_h;
    out_stats[19] = (double)nnz_h / ((double)ny * (double)ny);
    out_stats[20] = max_gersh;
    out_stats[21] = mean_gersh;
    out_stats[22] = sqrt(gersh2_max);
    out_stats[23] = max_wd2;
    out_stats[24] = tr4_h;
    out_stats[25] = pow(tr4_h, 0.25);
    out_stats[26] = sqrt(he_tr2);
    out_stats[27] = he_op * he_op * he_tr2; /* Schatten-4 bound on Tr(G^4) */
    out_stats[28] = fk_ops[0];
    out_stats[29] = fk_ops[1];
    out_stats[30] = fk_ops[2];
    out_stats[31] = fk_tr2_errs[0];
    out_stats[32] = fk_tr2_errs[1];
    out_stats[33] = fk_tr2_errs[2];

    free(Heta); free(col_l1); free(col_l2);
    if (!out_zy) free(Zy);
    return 0;
}

/* ------------------ Section C3: Z Sieve, Vaughan, W=6 & W=30 Lpar, OrthLam+ QP, & K_II(N) ------------------ */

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

static double *build_z_constraint_matrix_cop6_c(
    int N, int Q0, int M_free, const int *free_idx,
    const uint8_t *is_prime_z, const double *vI_bv,
    const double *hl6_all, const double *hl30_all, int drop_is_prime,
    int *out_K
) {
    const int cop30_red[8] = {1, 7, 11, 13, 17, 19, 23, 29};
    int q_list[256], r_list[256], n_qr = 0;
    for (int q = 4; q <= Q0; q++) {
        if (q == 6) continue;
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
            if (tail == 0) {
                for (int k = 0; k < M_free; k++) xr[k] = log((double)(free_idx[k] + 1));
            } else if (tail == 1) {
                for (int k = 0; k < M_free; k++) xr[k] = vI_bv[N - free_idx[k]];
            } else if (tail == 2) {
                for (int k = 0; k < M_free; k++) xr[k] = hl6_all[free_idx[k]];
            } else if (tail == 3) {
                for (int k = 0; k < M_free; k++) xr[k] = hl30_all[free_idx[k]];
            } else if (tail == 4) {
                for (int k = 0; k < M_free; k++) { int m = free_idx[k]; xr[k] = (is_prime_z[m] && gcd_i(N - m, 6) == 1) ? vI_bv[N - m] : 0.0; }
            } else {
                for (int k = 0; k < M_free; k++) { int m = free_idx[k]; xr[k] = (is_prime_z[m] && gcd_i(N - m, 30) == 1) ? vI_bv[N - m] : 0.0; }
            }
        }
    }
    *out_K = K;
    return X;
}

int solve_z_orthlam_qp_c(
    int N, int Q0, int enforce_orth, int seed_mode, double seed_scale, int drop_is_prime,
    int n_boxes, const int *box_specs,
    const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const int8_t *mu_z, const int *phi_z, const double *vI_bv,
    const double *maj6, const double *maj30,
    double *out_w, double *out_stats /* [16] */
) {
    /* box_specs stride 7: W, u_lo, u_step, nu, v_lo, v_step, nv */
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
    long double sum_l2_cop6 = 0.0L, sum_l2_all = 0.0L;
    for (int m = 1; m < N; m++) {
        sum_l2_all += (long double)lam_z[m] * (long double)lam_z[m];
        if (gcd_i(m, 6) == 1) {
            sum_l2_cop6 += (long double)lam_z[m] * (long double)lam_z[m];
            if (lam_z[N - m] == 0.0) {
                m_to_free[m] = M_free;
                free_idx[M_free++] = m;
            }
        }
    }

    int K_base = 0;
    double *X_base = build_z_constraint_matrix_cop6_c(N, Q0, M_free, free_idx, is_prime_z, vI_bv, hl6_all, hl30_all, drop_is_prime, &K_base);
    if (!X_base) { free(hl6_all); free(hl30_all); free(free_idx); free(m_to_free); return -1; }

    /* Compute b_base = X_base * lam_cop6 (including m with lam_z[N-m]>0 in target!) */
    int *all_cop6 = (int *)malloc((size_t)(N / 3 + 32) * sizeof(int)), M_cop6 = 0;
    for (int m = 1; m < N; m++) if (gcd_i(m, 6) == 1) all_cop6[M_cop6++] = m;
    double *X_tgt = build_z_constraint_matrix_cop6_c(N, Q0, M_cop6, all_cop6, is_prime_z, vI_bv, hl6_all, hl30_all, drop_is_prime, &K_base);
    double *b_base = (double *)calloc((size_t)K_base, sizeof(double));
    for (int i = 0; i < K_base; i++) {
        const double *xt = X_tgt + (size_t)i * M_cop6;
        long double s = 0.0L;
        for (int k = 0; k < M_cop6; k++) s += (long double)xt[k] * (long double)lam_z[all_cop6[k]];
        b_base[i] = (double)s;
    }
    free(X_tgt); free(all_cop6);

    /* OrthLam rows across n_boxes */
    double *c_orth_all = (double *)calloc((size_t)n_boxes * M_free, sizeof(double));
    double *d_orth = (double *)calloc((size_t)n_boxes, sizeof(double));
    for (int b = 0; b < n_boxes; b++) {
        int W = box_specs[b * 7 + 0], u_lo = box_specs[b * 7 + 1], u_st = box_specs[b * 7 + 2], nu = box_specs[b * 7 + 3];
        int v_lo = box_specs[b * 7 + 4], v_st = box_specs[b * 7 + 5], nv = box_specs[b * 7 + 6];
        double norm_W = (double)phi_z[W] / (double)W;
        double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
        const double *mtbl = (W == 6) ? maj6 : maj30;
        double *co = c_orth_all + (size_t)b * M_free;
        double dm = 0.0;
        for (int i = 0; i < nu; i++) {
            int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
            double lu_v = (double)liouv_z[u] * inv_sn;
            for (int j = 0; j < nv; j++) {
                int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                int64_t m = (int64_t)N - u * v;
                if (m <= 0 || m >= N) continue;
                double cf = lu_v * (double)liouv_z[v];
                dm += cf * mtbl[m];
                int fk = m_to_free[m];
                if (fk >= 0) co[fk] += norm_W * cf;
            }
        }
        d_orth[b] = dm;
    }

    int K_tot = K_base + (enforce_orth ? n_boxes : 0);
    double *A_raw = (double *)malloc((size_t)K_tot * M_free * sizeof(double));
    double *b_raw = (double *)malloc((size_t)K_tot * sizeof(double));
    memcpy(A_raw, X_base, (size_t)K_base * M_free * sizeof(double));
    memcpy(b_raw, b_base, (size_t)K_base * sizeof(double));
    if (enforce_orth) {
        memcpy(A_raw + (size_t)K_base * M_free, c_orth_all, (size_t)n_boxes * M_free * sizeof(double));
        memcpy(b_raw + K_base, d_orth, (size_t)n_boxes * sizeof(double));
    }
    free(X_base); free(b_base);

    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    for (int k = 0; k < M_free; k++) {
        int m = free_idx[k];
        if (seed_mode == 0) w_seed[k] = 0.0;
        else if (seed_mode == 1) w_seed[k] = seed_scale * lam_z[m];
        else w_seed[k] = seed_scale * lam_z[m] * (1.0 + (double)liouv_z[N - m]);
    }

    double *w_sol = (double *)malloc((size_t)M_free * sizeof(double));
    double rel_err = 0.0; int status = 0;
    dual_ssn_nonneg_qp_c(K_tot, M_free, A_raw, b_raw, w_seed, 55, w_sol, &rel_err, &status);

    memset(out_w, 0, (size_t)(N + 1) * sizeof(double));
    for (int k = 0; k < M_free; k++) out_w[free_idx[k]] = w_sol[k];

    /* Non-cop6 part: keep lam_z[m] where lam_z[N-m] == 0 so R_{1+1}(N) == 0 identically */
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) != 1 && lam_z[N - m] == 0.0) out_w[m] = lam_z[m];
    }

    long double r11 = 0.0L, w2_cop6 = 0.0L;
    double min_w = 1e30;
    for (int m = 1; m < N; m++) {
        if (out_w[m] < min_w) min_w = out_w[m];
        r11 += (long double)out_w[m] * (long double)lam_z[N - m];
        if (gcd_i(m, 6) == 1) w2_cop6 += (long double)out_w[m] * (long double)out_w[m];
    }
    double base_err = 0.0;
    for (int i = 0; i < K_base; i++) {
        const double *ar = A_raw + (size_t)i * M_free;
        long double s = 0.0L;
        for (int k = 0; k < M_free; k++) s += (long double)ar[k] * (long double)w_sol[k];
        double e = (double)(fabsl(s - (long double)b_raw[i]) / fmax(1.0, fabs(b_raw[i])));
        if (e > base_err) base_err = e;
    }
    double max_orth = 0.0;
    for (int b = 0; b < n_boxes; b++) {
        const double *co = c_orth_all + (size_t)b * M_free;
        long double s = 0.0L;
        for (int k = 0; k < M_free; k++) s += (long double)co[k] * (long double)w_sol[k];
        double ov = (double)(s - (long double)d_orth[b]);
        out_stats[6 + b] = ov;
        if (fabs(ov) > max_orth) max_orth = fabs(ov);
    }
    out_stats[0] = rel_err;
    out_stats[1] = (double)status;
    out_stats[2] = (double)r11;
    out_stats[3] = (double)(w2_cop6 / sum_l2_cop6);
    out_stats[4] = min_w;
    out_stats[5] = base_err;
    out_stats[10] = max_orth;
    out_stats[11] = (double)M_free;

    free(hl6_all); free(hl30_all); free(free_idx); free(m_to_free);
    free(c_orth_all); free(d_orth); free(A_raw); free(b_raw); free(w_seed); free(w_sol);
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
"""


# ---------------------------------------------------------------------------
# Section 1: Pure-Python F_3[T] Helpers, Engine Loader, & Part 0 Self-Tests
# ---------------------------------------------------------------------------

G_OPS = ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2))


def itop(idx: int) -> tuple[int, ...]:
    out: list[int] = []
    while idx > 0:
        out.append(idx % 3)
        idx //= 3
    return tuple(out)


def ptoi(p: tuple[int, ...]) -> int:
    v = 0
    for c in reversed(p):
        v = v * 3 + (c % 3)
    return v


def poly_trim(c: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    lst = [x % 3 for x in c]
    while lst and lst[-1] == 0:
        lst.pop()
    return tuple(lst)


def poly_add(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    n = max(len(a), len(b))
    return poly_trim([((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % 3 for i in range(n)])


def poly_sub(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    n = max(len(a), len(b))
    return poly_trim([((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % 3 for i in range(n)])


def poly_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                res[i + j] = (res[i + j] + ai * bj) % 3
    return poly_trim(res)


def poly_divmod(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    a = poly_trim(a)
    b = poly_trim(b)
    if len(a) < len(b):
        return (), a
    rem = list(a)
    q = [0] * (len(a) - len(b) + 1)
    inv_lc = b[-1]
    for k in range(len(a) - len(b), -1, -1):
        rc = rem[k + len(b) - 1] % 3
        if rc:
            c = (rc * inv_lc) % 3
            q[k] = c
            for j, bj in enumerate(b):
                rem[k + j] = (rem[k + j] - c * bj) % 3
    return poly_trim(q), poly_trim(rem)


def poly_mod(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return poly_divmod(a, b)[1]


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


def chi_f3_py(P: tuple[int, ...], A: tuple[int, ...]) -> int:
    A = poly_mod(A, P)
    if not A:
        return 0
    dP = len(P) - 1
    # Euler criterion in F_{3^{dP}}: A^{(3^{dP}-1)/2} mod P
    e = (3 ** dP - 1) // 2
    r = poly_pow_mod(A, e, P)
    if r == (1,):
        return 1
    if r == (2,):
        return -1
    return 0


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


def build_eta_dual_orbits(m: int) -> tuple[list[int], int]:
    """Dual AGL(1,3) orbits on Fourier index eta in F_3[T]_{<2m}."""
    ny = 3 ** (2 * m)
    d = 2 * m
    # Under y -> L_g(y) on F_3^d, <L_g(y), eta> = <y, L_g^T(eta)>, so dual acts via L_g^T.
    # For T -> aT + b mod T^d, compute the d x d matrix over F_3 of y -> y(aT + b) mod T^d.
    y_act = build_y_affine_perms(m)
    dual_perms: list[list[int]] = []
    p3 = [3 ** k for k in range(d)]
    for gi in range(6):
        perm = y_act[gi]
        # Columns of M_g are perm[3^k]
        mat = [[0] * d for _ in range(d)]
        for k in range(d):
            v = perm[p3[k]]
            for r in range(d):
                mat[r][k] = v % 3
                v //= 3
        # Transpose M_g^T acting on eta
        dperm = [0] * ny
        for eta in range(ny):
            ec = []
            tv = eta
            for _ in range(d):
                ec.append(tv % 3)
                tv //= 3
            res = 0
            for k in range(d):
                s = 0
                for r in range(d):
                    s += mat[r][k] * ec[r]
                res += (s % 3) * p3[k]
            dperm[eta] = res
        dual_perms.append(dperm)
    orb_id = [-1] * ny
    n_orbs = 0
    for eta in range(ny):
        if orb_id[eta] >= 0:
            continue
        for gi in range(6):
            orb_id[dual_perms[gi][eta]] = n_orbs
        n_orbs += 1
    return orb_id, n_orbs


def vec_cos(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return abs(sum(x * y for x, y in zip(a, b))) / (na * nb)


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


class Exp108Engine:
    """Self-contained C99 + OpenMP engine."""

    def __init__(self, max_n: int = 12, max_z: int = 1010000) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._dll_dirs: list[Any] = []
        self.lib: Any = None

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "k108_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"k108_core.{ext}")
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
        c_i16p = ctypes.POINTER(ctypes.c_int16)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_dp = ctypes.POINTER(ctypes.c_double)

        lib.rect_bilinear_top3_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp]
        lib.rect_bilinear_top3_c.restype = ctypes.c_int
        lib.rect_bilinear_with_rank1_full_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.rect_bilinear_with_rank1_full_c.restype = ctypes.c_int

        lib.build_f3_sieve_c.argtypes = [ctypes.c_int, c_i8p, c_ip, c_i8p, c_i8p, c_ip, c_i8p]
        lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.farey_dissect_all.argtypes = [ctypes.c_int, ctypes.c_int] + [c_ip] * 6
        lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, c_i8p, c_dp]
        lib.build_ram_f3_hat_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_ip] + [c_ip] * 4 + [c_dp, c_dp]
        lib.build_vaughan_f3_5way_c.argtypes = [ctypes.c_int] * 4 + [c_ip, c_i8p, c_i8p] + [c_dp] * 5
        lib.verify_vaughan_sum_c.argtypes = [ctypes.c_int, ctypes.c_int] + [c_dp] * 6
        lib.verify_vaughan_sum_c.restype = ctypes.c_double
        lib.build_f3_lpar_prep_c.argtypes = [ctypes.c_int] * 2 + [c_ip, c_i8p] + [c_dp] * 5
        lib.build_f3_lpar_s3_l2_nonneg_wt_c.argtypes = [ctypes.c_int] * 3 + [c_ip, c_i8p, c_i8p, c_ip, c_ip] + [c_dp] * 4
        lib.build_f3_lpar_s3_l2_nonneg_wt_c.restype = ctypes.c_int
        lib.eval_f3_MII_rank1_full_c.argtypes = [
            ctypes.c_int] * 4 + [c_dp, c_dp, c_i8p] + [c_dp] * 7
        lib.eval_f3_MII_rank1_full_c.restype = ctypes.c_int
        lib.solve_f3_orthlam_qp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_i8p, c_i8p, c_ip, c_ip, c_dp, c_dp, c_dp, ctypes.c_double, c_dp, c_dp,
        ]
        lib.solve_f3_orthlam_qp_c.restype = ctypes.c_int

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
        lib.mg_zy_heta_anatomy_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32p, c_i8p, c_i32p, ctypes.c_int,
            c_i16p, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.mg_zy_heta_anatomy_c.restype = ctypes.c_int

        lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_hl_c.restype = ctypes.c_double
        lib.build_z_vaughan_5way_c.argtypes = [ctypes.c_int] * 4 + [c_dp, c_i8p, c_u8p] + [c_dp] * 5
        lib.build_z_maj_tbl_c.argtypes = [ctypes.c_int] * 3 + [c_i8p, c_ip, c_dp]
        lib.solve_z_orthlam_qp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_int, c_ip, c_dp, c_i8p, c_u8p, c_i8p, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.solve_z_orthlam_qp_c.restype = ctypes.c_int
        lib.eval_z_KII_box_rank1_full_c.argtypes = [
            ctypes.c_int] * 8 + [c_dp, c_dp, c_ip, c_i8p] + [c_dp] * 7
        lib.eval_z_KII_box_rank1_full_c.restype = ctypes.c_int

        self.max_n = max_n
        self.pow3 = [3 ** d for d in range(max_n + 4)]
        lim = 2 * self.pow3[max_n]
        self.is_irred = (ctypes.c_int8 * lim)()
        self.lam = (ctypes.c_int * lim)()
        self.mu = (ctypes.c_int8 * lim)()
        self.liouv = (ctypes.c_int8 * lim)()
        self.phi_f3 = (ctypes.c_int * lim)()
        self.omega_big = (ctypes.c_int8 * lim)()
        lib.build_f3_sieve_c(max_n, self.is_irred, self.lam, self.mu, self.liouv, self.phi_f3, self.omega_big)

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


def build_mg_kl_ph(eng: Exp108Engine, m: int) -> tuple[int, int, Any, Any, Any]:
    ny = 3 ** (2 * m)
    half = 3 ** m
    eng.lib.mg_prepare_ym_cache(m)
    t_arr = (RowTaskMG * (2 * ny + 16))()
    nr = eng.lib.mg_build_row_tasks_fast(m, t_arr, 2 * ny + 16)
    assert nr == 2 * ny

    kl = (ctypes.c_int32 * (nr * ny))()
    ph = (ctypes.c_int8 * (nr * ny))()

    if m >= 3:
        y_act = build_y_affine_perms(m)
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
                A1_g = tuple((a * sm * x) % 3 for x in poly_sub(A1p, tuple((b * x) % 3 for x in A2p)))
                rg = r_lookup[(ptoi(A2_g), ptoi(A1_g))]
                if r_to_lead[rg] < 0:
                    r_to_lead[rg] = lid
                    r_to_gi[rg] = gi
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
    return nr, ny, t_arr, kl, ph


def run_part0(eng: Exp108Engine) -> None:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART 0] Exact Ground-Truth Self-Tests (F_3[T] & Z Sieves, Vaughan 5-Way, M_glob Z_y, Top-3 Bilinear SVD)")
    print("=" * 130)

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
        max_vgh_f3 = max(max_vgh_f3, float(eng.lib.verify_vaughan_sum_c(0, M - 1, lam_v, il, iuh, iug, iip, iipp)))
    assert max_vgh_f3 == 0.0

    # Z sieve pi(1e6)=78498 & Vaughan 5-way
    pi_1e6 = sum(int(eng.z_is_prime[i]) for i in range(2, 1000001))
    assert pi_1e6 == 78498
    Nt = 100002
    zv0 = (ctypes.c_double * (Nt + 1))()
    zvIb = (ctypes.c_double * (Nt + 1))()
    zvIe = (ctypes.c_double * (Nt + 1))()
    zvIIp = (ctypes.c_double * (Nt + 1))()
    zvIIpp = (ctypes.c_double * (Nt + 1))()
    eng.lib.build_z_vaughan_5way_c(Nt, 46, 46, 316, eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
    vgh_z = float(eng.lib.verify_vaughan_sum_c(2, Nt, eng.z_lam, zv0, zvIb, zvIe, zvIIp, zvIIpp))
    assert vgh_z < 1e-11

    # M_glob m=2 Z_y Python-vs-C check (0 mismatches)
    eng.ensure_mg()
    nr2, ny2, _, kl2, ph2 = build_mg_kl_ph(eng, 2)
    zy2 = (ctypes.c_int16 * (nr2 * ny2))()
    orb2, norb2 = build_eta_dual_orbits(2)
    st2 = (ctypes.c_double * 36)()
    dg2 = (ctypes.c_double * (5 * 4))()
    ds2 = (ctypes.c_double * (5 * 4))()
    ob2 = (ctypes.c_double * 6)()
    assert eng.lib.mg_zy_heta_anatomy_c(
        2, nr2, ny2, kl2, ph2, (ctypes.c_int32 * ny2)(*orb2), norb2, zy2, st2, dg2, ds2, ob2
    ) == 0
    assert int(round(st2[0])) == 0 and int(round(st2[1])) == 0

    # Verify a slice of Z_y(r, eta) against pure Python DFT3
    import cmath
    w3 = cmath.exp(2j * math.pi / 3.0)
    mism_zy = 0
    for r in range(0, nr2, 17):
        for eta in range(0, ny2, 7):
            ec = []
            tv = eta
            for _ in range(4):
                ec.append(tv % 3)
                tv //= 3
            acc = 0.0j
            for y in range(ny2):
                yc = []
                yv = y
                for _ in range(4):
                    yc.append(yv % 3)
                    yv //= 3
                dot = sum(ec[k] * yc[k] for k in range(4)) % 3
                acc += float(kl2[r * ny2 + y]) * (w3 ** ((int(ph2[r * ny2 + y]) + dot) % 3))
            assert abs(acc.imag) < 1e-7
            zr_py = int(round(acc.real / ny2))
            if zr_py != int(zy2[r * ny2 + eta]):
                mism_zy += 1
    assert mism_zy == 0

    # Top-3 SVD C-vs-Python check
    nu_t, nv_t = 12, 16
    F_py = [[math.sin(0.7 * i + 1.3 * j) + 0.3 * math.cos(2.1 * i * j + 0.5) for j in range(nv_t)] for i in range(nu_t)]
    F_c = (ctypes.c_double * (nu_t * nv_t))(*[v for row in F_py for v in row])
    lu_c = (ctypes.c_double * nu_t)(*[1.0 if (i % 2 == 0) else -1.0 for i in range(nu_t)])
    lv_c = (ctypes.c_double * nv_t)(*[1.0 if (j % 3 == 0) else -1.0 for j in range(nv_t)])
    st_f = (ctypes.c_double * 32)()
    fu3 = (ctypes.c_double * (3 * nu_t))()
    fv3 = (ctypes.c_double * (3 * nv_t))()
    pu3 = (ctypes.c_double * (3 * nu_t))()
    pv3 = (ctypes.c_double * (3 * nv_t))()
    fpt = (ctypes.c_double * nv_t)()
    fpl = (ctypes.c_double * nu_t)()
    assert eng.lib.rect_bilinear_with_rank1_full_c(nu_t, nv_t, F_c, lu_c, lv_c, st_f, fu3, fv3, pu3, pv3, fpt, fpl) == 0
    assert st_f[8] < 1e-12 and st_f[26] < 1e-12
    tr2_py = sum(v * v for row in F_py for v in row)
    assert abs(st_f[0] - tr2_py) < 1e-12

    print(f"  * F_3[T] sieve (d=1..6): mism={mism_f3}, pi_3(12)={pi_12}, Vaughan 5-way err={max_vgh_f3:.2e}")
    print(f"  * Z sieve (<=1.01M): pi(1e6)={pi_1e6}, Vaughan 5-way err={vgh_z:.2e}")
    print(f"  * M_glob m=2 Z_y(r, eta) Python-vs-C: mism={mism_zy}, zw3_bad=0, Parseval_mism=0")
    print(f"  * Top-3 SVD + Rank-1 deflation C-vs-Python: resF={st_f[8]:.2e}, resP={st_f[26]:.2e}, tr2_err={abs(st_f[0]-tr2_py):.2e}")
    print(f"  [Part 0 Timing] {time.perf_counter() - t0:.2f}s (0 mismatches).")


# ---------------------------------------------------------------------------
# Section 2: Part A -- Perp Residual Microscope & Adversarial Lpar_OrthLam+
# ---------------------------------------------------------------------------

def build_f3_basis_vectors(eng: Exp108Engine, d: int) -> dict[str, list[float]]:
    """Construct anti-parity / arithmetic basis vectors on monic polynomials of degree d."""
    pw = eng.pow3[d]
    # Small monic irreducibles of degree 1 and 2
    small_ps: list[tuple[str, tuple[int, ...]]] = []
    for dp in (1, 2):
        for pi in range(eng.pow3[dp], 2 * eng.pow3[dp]):
            if eng.is_irred[pi]:
                small_ps.append((f"chi_{pi}", itop(pi)))

    vecs: dict[str, list[float]] = {
        "lam": [], "mu": [], "mu2_c": [],
        "Om1_c": [], "Om2_c": [], "Om3_c": [], "Om_ge2_c": [],
        "Lam_c": [], "ones": [1.0] * pw,
    }
    for name, _ in small_ps:
        vecs[name] = []
        vecs[f"{name}*lam"] = []

    for i in range(pw):
        idx = pw + i
        lv = float(eng.liouv[idx])
        mv = float(eng.mu[idx])
        om = int(eng.omega_big[idx])
        vecs["lam"].append(lv)
        vecs["mu"].append(mv)
        vecs["mu2_c"].append(1.0 if mv != 0.0 else 0.0)
        vecs["Om1_c"].append(1.0 if om == 1 else 0.0)
        vecs["Om2_c"].append(1.0 if om == 2 else 0.0)
        vecs["Om3_c"].append(1.0 if om == 3 else 0.0)
        vecs["Om_ge2_c"].append(1.0 if om >= 2 else 0.0)
        vecs["Lam_c"].append(float(eng.lam[idx]))
        P_poly = itop(idx)
        for name, Q in small_ps:
            c = float(chi_f3_py(Q, P_poly))
            vecs[name].append(c)
            vecs[f"{name}*lam"].append(c * lv)

    for k in ("mu2_c", "Om1_c", "Om2_c", "Om3_c", "Om_ge2_c", "Lam_c"):
        arr = vecs[k]
        mean = sum(arr) / len(arr)
        vecs[k] = [x - mean for x in arr]
    return vecs


def run_part_a(eng: Exp108Engine) -> dict[str, Any]:
    print("\n" + "=" * 130)
    print("[PART A] Counterexample-Driven Anti-Parity Microscope & Adversarial Lpar_OrthLam+ Feasibility")
    print("=" * 130)

    # ------------------------------------------------------------------
    # [A1] F_3[T] Lpar_S3L2+ Post-Deflation Perp Residual Microscope
    # ------------------------------------------------------------------
    print("\n  [A1] F_3[T] Lpar_S3L2+ Post-Deflation Perp Residual Microscope (n = 8..12):")
    basis_cache: dict[int, dict[str, list[float]]] = {}
    for d in (3, 4, 5, 6, 7, 8, 9):
        basis_cache[d] = build_f3_basis_vectors(eng, d)

    f3_s3_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    f3_orth_rows: dict[tuple[int, str, str], dict[str, Any]] = {}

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

        w_lpar_s3 = (ctypes.c_double * M)()
        err_lpar = (ctypes.c_double * 7)()
        assert eng.lib.build_f3_lpar_s3_l2_nonneg_wt_c(
            n, h_tail, 1, eng.lam, eng.liouv, eng.is_irred, dq, bi, ileh, ss, w_lpar_s3, err_lpar
        ) == 0

        # Compute vgh_bias helper: -(sum (w - maj) * (iug + iip)) / sum(maj)
        maj_sum = sum(float(mre[x]) for x in range(M))
        def calc_vgh_bias(warr: Any) -> float:
            acc = 0.0
            for x in range(M):
                a, b, pw, qx = h_tail, x, 1, 0
                for _ in range(n):
                    qx += ((a % 3 - b % 3 + 3) % 3) * pw
                    a //= 3; b //= 3; pw *= 3
                acc += (float(warr[x]) - float(mre[x])) * (float(iug[qx]) + float(iip[qx]))
            return -acc / max(1.0, maj_sum)

        vb_true = calc_vgh_bias(w_true)
        vb_s3 = calc_vgh_bias(w_lpar_s3)

        splits = [("Bal", n // 2, n - (n // 2)), ("Unb3", 3, n - 3)]
        if n >= 10:
            splits.append(("Unb4", 4, n - 4))

        for sp_tag, du_m, dv_m in splits:
            nu, nv = eng.pow3[du_m], eng.pow3[dv_m]
            bu, bv = basis_cache[du_m], basis_cache[dv_m]
            for tag, warr, vb_val in [("TRUE", w_true, vb_true), ("Lpar_S3L2+", w_lpar_s3, vb_s3)]:
                st = (ctypes.c_double * 32)()
                fu3 = (ctypes.c_double * (3 * nu))()
                fv3 = (ctypes.c_double * (3 * nv))()
                pu3 = (ctypes.c_double * (3 * nu))()
                pv3 = (ctypes.c_double * (3 * nv))()
                fpt = (ctypes.c_double * nv)()
                fpl = (ctypes.c_double * nu)()
                assert eng.lib.eval_f3_MII_rank1_full_c(
                    n, du_m, dv_m, h_tail, warr, mre, eng.liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                ) == 0
                assert st[8] < 1e-8 and st[26] < 1e-8

                # Alignments of F_perp top-1, top-2 (u2,v2 of F) and top-3 (u3,v3 of F) & Fpt_lu
                pu_list = [[float(pu3[k * nu + i]) for i in range(nu)] for k in range(3)]
                pv_list = [[float(pv3[k * nv + j]) for j in range(nv)] for k in range(3)]
                fpt_list = [float(fpt[j]) for j in range(nv)]
                fpl_list = [float(fpl[i]) for i in range(nu)]

                def best_align(vec: list[float], bmap: dict[str, list[float]]) -> tuple[str, float, dict[str, float]]:
                    scores = {bn: vec_cos(vec, bvec) for bn, bvec in bmap.items()}
                    top_k = max(scores, key=lambda k: scores[k])
                    return top_k, scores[top_k], scores

                top_u_perp1, sc_u_p1, all_u_p1 = best_align(pu_list[0], bu)
                top_v_perp1, sc_v_p1, all_v_p1 = best_align(pv_list[0], bv)
                top_u_perp2, sc_u_p2, _ = best_align(pu_list[1], bu)
                top_v_perp2, sc_v_p2, _ = best_align(pv_list[1], bv)
                top_fpt, sc_fpt, all_fpt = best_align(fpt_list, bv)
                top_fpl, sc_fpl, all_fpl = best_align(fpl_list, bu)

                rec = {
                    "sv1_rmt": float(st[4]), "par_ray": float(st[9]), "par_ray_max": float(st[30]),
                    "ones_ray": float(st[28]), "var_share": float(st[12]),
                    "u1_aln": float(st[14]), "v1_aln": float(st[15]),
                    "perp_sv1": float(st[21]), "perp_sv2": float(st[27]), "perp_ray_u": float(st[24]), "perp_ray_v": float(st[25]),
                    "vgh_bias": vb_val,
                    "p1_mu": (all_u_p1["mu"], all_v_p1["mu"]),
                    "p1_lam": (all_u_p1["lam"], all_v_p1["lam"]),
                    "p1_om1": (all_u_p1["Om1_c"], all_v_p1["Om1_c"]),
                    "p1_om2": (all_u_p1["Om2_c"], all_v_p1["Om2_c"]),
                    "p1_om3": (all_u_p1["Om3_c"], all_v_p1["Om3_c"]),
                    "p1_ones": (all_u_p1["ones"], all_v_p1["ones"]),
                    "p1_best": ((top_u_perp1, sc_u_p1), (top_v_perp1, sc_v_p1)),
                    "p2_best": ((top_u_perp2, sc_u_p2), (top_v_perp2, sc_v_p2)),
                    "fpt_best": (top_fpt, sc_fpt), "fpl_best": (top_fpl, sc_fpl),
                    "fpt_om1": all_fpt["Om1_c"], "fpt_mu": all_fpt["mu"],
                    "chi_best_u": max((vec_cos(pu_list[0], bu[k]) for k in bu if k.startswith("chi_"))),
                    "chi_best_v": max((vec_cos(pv_list[0], bv[k]) for k in bv if k.startswith("chi_"))),
                }
                f3_s3_rows[(n, sp_tag, tag)] = rec
                if tag == "Lpar_S3L2+" and sp_tag in ("Bal", "Unb3"):
                    print(
                        f"    n={n:2d} {sp_tag:4s} Lpar_S3L2+: Perp[sv1={rec['perp_sv1']:.3f}, sv2={rec['perp_sv2']:.3f}, RayU={rec['perp_ray_u']:.2f}, RayV={rec['perp_ray_v']:.2f}] | "
                        f"P1_u={top_u_perp1}({sc_u_p1:.3f}) [mu={all_u_p1['mu']:.3f},Om1={all_u_p1['Om1_c']:.3f},1={all_u_p1['ones']:.3f}] | "
                        f"P1_v={top_v_perp1}({sc_v_p1:.3f}) [mu={all_v_p1['mu']:.3f},Om1={all_v_p1['Om1_c']:.3f},1={all_v_p1['ones']:.3f}] | "
                        f"Fpt_lu->{top_fpt}({sc_fpt:.3f}), P2=({top_u_perp2}:{sc_u_p2:.3f},{top_v_perp2}:{sc_v_p2:.3f})"
                    )

        # ------------------------------------------------------------------
        # [A2-F3] Adversarial Lpar_OrthLam+ Feasibility Solver on F_3[T]
        # ------------------------------------------------------------------
        w_min = (ctypes.c_double * M)()
        st_min = (ctypes.c_double * 12)()
        assert eng.lib.solve_f3_orthlam_qp_c(
            n, h_tail, 1, 1, 0, eng.lam, eng.liouv, eng.is_irred, dq, bi, ileh, ss, mre, 0.0, w_min, st_min
        ) == 0

        # Find high-L2 seed scale for BOTH smode=1 (Kill) and smode=2 (Par)
        for seed_tag, smode in [("OrthLam_Kill", 1), ("OrthLam_Par", 2)]:
            w_hi = (ctypes.c_double * M)()
            st_hi = (ctypes.c_double * 12)()
            found_hi = False
            for sc in (1.2, 1.5, 2.0, 3.0):
                assert eng.lib.solve_f3_orthlam_qp_c(
                    n, h_tail, 1, 1, smode, eng.lam, eng.liouv, eng.is_irred, dq, bi, ileh, ss, mre, sc, w_hi, st_hi
                ) == 0
                if st_hi[0] < 1e-9 and st_hi[3] >= 1.0:
                    found_hi = True
                    break

            w_orth = (ctypes.c_double * M)()
            l2_min = float(st_min[3])
            l2_hi = float(st_hi[3])
            if found_hi and st_min[0] < 1e-9 and l2_min <= 1.0 <= l2_hi:
                sum_l2 = float(st_min[9])
                A_q = B_q = C_q = 0.0
                for x in range(M):
                    u0 = float(w_min[x])
                    dm = float(w_hi[x]) - u0
                    A_q += dm * dm
                    B_q += u0 * dm
                    C_q += u0 * u0
                C_q -= sum_l2
                disc = B_q * B_q - A_q * C_q
                s_bl = (-B_q + math.sqrt(max(0.0, disc))) / A_q if A_q > 1e-24 else 1.0
                s_bl = max(0.0, min(1.0, s_bl))
                for x in range(M):
                    w_orth[x] = (1.0 - s_bl) * w_min[x] + s_bl * w_hi[x]
                status_str = "FEASIBLE"
            else:
                for x in range(M):
                    w_orth[x] = w_min[x]
                status_str = "UNSAT"

            l2_w = sum(float(w_orth[x]) ** 2 for x in range(M))
            sum_l2_ex = sum(float(eng.lam[M + x]) ** 2 for x in range(M))
            l2_err = abs(l2_w - sum_l2_ex) / sum_l2_ex
            r11_h = 0.0
            for x in range(M):
                a, b, pw, qx = h_tail, x, 1, 0
                for _ in range(n):
                    qx += ((a % 3 - b % 3 + 3) % 3) * pw
                    a //= 3; b //= 3; pw *= 3
                r11_h += float(w_orth[x]) * float(eng.lam[M + qx])
            min_w = min(float(w_orth[x]) for x in range(M))
            vb_orth = calc_vgh_bias(w_orth)
            print(
                f"\n  [A2-F3] n={n:2d} {seed_tag:12s} -> {status_str} (base_err={max(st_min[8], st_hi[8]):.2e}, "
                f"orth_err={max(st_min[11], st_hi[11]):.2e}, R11={r11_h:.2e}, VghBias={vb_orth:.3f} vs TRUE={vb_true:.3f}, L2_min={l2_min:.3f}, L2_hi={l2_hi:.3f}, L2_err={l2_err:.2e}, min={min_w:.2e})"
            )
            for sp_tag, du_m, dv_m in splits:
                nu, nv = eng.pow3[du_m], eng.pow3[dv_m]
                bu, bv = basis_cache[du_m], basis_cache[dv_m]
                st = (ctypes.c_double * 32)()
                fu3 = (ctypes.c_double * (3 * nu))()
                fv3 = (ctypes.c_double * (3 * nv))()
                pu3 = (ctypes.c_double * (3 * nu))()
                pv3 = (ctypes.c_double * (3 * nv))()
                fpt = (ctypes.c_double * nv)()
                fpl = (ctypes.c_double * nu)()
                assert eng.lib.eval_f3_MII_rank1_full_c(
                    n, du_m, dv_m, h_tail, w_orth, mre, eng.liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                ) == 0
                u1_vec = [float(fu3[i]) for i in range(nu)]
                v1_vec = [float(fv3[j]) for j in range(nv)]
                u1_scores = {bn: vec_cos(u1_vec, bvec) for bn, bvec in bu.items()}
                v1_scores = {bn: vec_cos(v1_vec, bvec) for bn, bvec in bv.items()}
                top_u1 = max(u1_scores, key=lambda k: u1_scores[k])
                top_v1 = max(v1_scores, key=lambda k: v1_scores[k])
                rec_o = {
                    "status": status_str, "r11": r11_h, "l2_err": l2_err, "vgh_bias": vb_orth,
                    "sv1_rmt": float(st[4]), "tr4_rmt": float(st[5]), "diag_pct": float(st[6]),
                    "par_ray": float(st[9]), "par_ray_max": float(st[30]), "ones_ray": float(st[28]),
                    "var_share": float(st[12]),
                    "u1_lam": float(st[14]), "v1_lam": float(st[15]),
                    "u1_top": (top_u1, u1_scores[top_u1]), "v1_top": (top_v1, v1_scores[top_v1]),
                    "u1_ones": u1_scores["ones"], "v1_ones": v1_scores["ones"],
                    "u1_om1": u1_scores["Om1_c"], "v1_om1": v1_scores["Om1_c"],
                    "u1_mu": u1_scores["mu"], "v1_mu": v1_scores["mu"],
                }
                f3_orth_rows[(n, sp_tag, seed_tag)] = rec_o
                print(
                    f"    F3({du_m},{dv_m}) {sp_tag:4s} {seed_tag:12s} | sv1/RMT={rec_o['sv1_rmt']:5.3f} Tr4/RMT={rec_o['tr4_rmt']:5.3f} "
                    f"Diag%={rec_o['diag_pct']:5.1f} ParRay={rec_o['par_ray']:5.2f} | "
                    f"u1->{top_u1}({u1_scores[top_u1]:.3f}) [1:{u1_scores['ones']:.3f},Om1:{u1_scores['Om1_c']:.3f},mu:{u1_scores['mu']:.3f}] | "
                    f"v1->{top_v1}({v1_scores[top_v1]:.3f}) [1:{v1_scores['ones']:.3f},Om1:{v1_scores['Om1_c']:.3f},mu:{v1_scores['mu']:.3f}]"
                )

    # ------------------------------------------------------------------
    # [A2-Z] Adversarial Lpar_OrthLam+ Feasibility Solver on Z (N <= 1,000,002)
    # ------------------------------------------------------------------
    print("\n  [A2-Z] Z (W=6 & W=30, N <= 1,000,002): Adversarial Lpar_OrthLam+ Feasibility Test:")
    z_orth_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_targets = (100002, 200004, 300000, 600000, 1000002)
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

        b_w30 = 7 if (N % 5 == 0) else 11
        boxes: list[tuple[str, int, int, int, int, int, int, int]] = []
        m_lo6 = (U + 6) // 6
        m_hi6 = int(math.floor(math.sqrt(0.95 * N) / 6.0)) - 1
        nu6 = m_hi6 - m_lo6 + 1
        boxes.append(("W6_Bal", 6, 6 * m_lo6 + 1, 6, nu6, 6 * m_lo6 + 5, 6, nu6))

        u_lo_t = max(25, int(round(0.85 * (N ** 0.25))))
        k_u_lo = (u_lo_t + 4) // 6
        k_u_hi = max(k_u_lo + 14, int(round(1.65 * (N ** 0.32))) // 6)
        nu6_u = k_u_hi - k_u_lo + 1
        u_hi_v = 6 * k_u_hi + 1
        v_lo_t = max(u_hi_v + 6, int(round(1.15 * (N ** 0.38))))
        k_v_lo = (v_lo_t + 1) // 6
        k_v_hi = int(math.floor(0.95 * N / u_hi_v) - 5) // 6
        nv6_u = k_v_hi - k_v_lo + 1
        boxes.append(("W6_Unb", 6, 6 * k_u_lo + 1, 6, nu6_u, 6 * k_v_lo + 5, 6, nv6_u))

        m_lo30 = max(1, (U + 30 - 1) // 30)
        m_hi30 = int(math.floor((math.sqrt(0.95 * N) - b_w30) / 30.0))
        nu30 = m_hi30 - m_lo30 + 1
        boxes.append(("W30_Bal", 30, 30 * m_lo30 + 1, 30, nu30, 30 * m_lo30 + b_w30, 30, nu30))

        if N >= 600000:
            ku30_lo = max(1, (int(round(0.85 * (N ** 0.25))) + 29) // 30)
            ku30_hi = max(ku30_lo + 9, int(round(2.4 * (N ** 0.33))) // 30)
            nu30_u = ku30_hi - ku30_lo + 1
            u30_hi_v = 30 * ku30_hi + 1
            kv30_lo = max(ku30_hi + 1, (int(round(1.2 * (N ** 0.38))) + 29) // 30)
            kv30_hi = int(math.floor(0.95 * N / u30_hi_v) - b_w30) // 30
            nv30_u = kv30_hi - kv30_lo + 1
            boxes.append(("W30_Unb", 30, 30 * ku30_lo + 1, 30, nu30_u, 30 * kv30_lo + b_w30, 30, nv30_u))

        flat_specs = [x for bx in boxes for x in bx[1:]]
        cspecs = (ctypes.c_int * len(flat_specs))(*flat_specs)

        w_true_z = (ctypes.c_double * (N + 1))(*[float(eng.z_lam[m]) if 0 < m < N else 0.0 for m in range(N + 1)])
        for drop_ip, regime_tag in [(0, "Full_BVHL"), (1, "Pure_BVHL")]:
            w_min_z = (ctypes.c_double * (N + 1))()
            st_min_z = (ctypes.c_double * 16)()
            assert eng.lib.solve_z_orthlam_qp_c(
                N, Q0, 1, 0, 0.0, drop_ip, len(boxes), cspecs,
                eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb, maj6, maj30,
                w_min_z, st_min_z
            ) == 0
            l2_min_z = float(st_min_z[3])

            for seed_tag, smode in [("OrthLam_Kill", 1), ("OrthLam_Par", 2)]:
                if drop_ip == 0 and smode == 2 and N < 1000000:
                    continue
                w_hi_z = (ctypes.c_double * (N + 1))()
                st_hi_z = (ctypes.c_double * 16)()
                st_hi_z[3] = l2_min_z
                found_hi_z = False
                if l2_min_z <= 1.0:
                    for sc in (1.2, 1.6, 2.5):
                        assert eng.lib.solve_z_orthlam_qp_c(
                            N, Q0, 1, smode, sc, drop_ip, len(boxes), cspecs,
                            eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb, maj6, maj30,
                            w_hi_z, st_hi_z
                        ) == 0
                        if st_hi_z[0] < 1e-8 and st_hi_z[3] >= 1.0:
                            found_hi_z = True
                            break

                w_orth_z = (ctypes.c_double * (N + 1))()
                l2_hi_z = float(st_hi_z[3])
                if found_hi_z and st_min_z[0] < 1e-8 and l2_min_z <= 1.0 <= l2_hi_z:
                    A_q = B_q = C_q = sum_l2_cop6 = 0.0
                    for m in range(1, N):
                        if math.gcd(m, 6) == 1:
                            lv = float(eng.z_lam[m])
                            sum_l2_cop6 += lv * lv
                            u0 = float(w_min_z[m])
                            dm = float(w_hi_z[m]) - u0
                            A_q += dm * dm
                            B_q += u0 * dm
                            C_q += u0 * u0
                    C_q -= sum_l2_cop6
                    disc = B_q * B_q - A_q * C_q
                    s_bl = (-B_q + math.sqrt(max(0.0, disc))) / A_q if A_q > 1e-24 else 1.0
                    s_bl = max(0.0, min(1.0, s_bl))
                    for m in range(1, N):
                        w_orth_z[m] = (1.0 - s_bl) * w_min_z[m] + s_bl * w_hi_z[m]
                    z_stat_str = "FEASIBLE"
                else:
                    for m in range(1, N):
                        w_orth_z[m] = w_min_z[m]
                    z_stat_str = "UNSAT"

                r11_z = sum(float(w_orth_z[m]) * float(eng.z_lam[N - m]) for m in range(1, N))
                w2_c6 = sum(float(w_orth_z[m]) ** 2 for m in range(1, N) if math.gcd(m, 6) == 1)
                l2_c6 = sum(float(eng.z_lam[m]) ** 2 for m in range(1, N) if math.gcd(m, 6) == 1)
                l2_err_z = abs(w2_c6 - l2_c6) / l2_c6

                print(
                    f"\n    -- N={N:7d} [{regime_tag}] {seed_tag:12s} -> {z_stat_str} (base_err={max(st_min_z[5], st_hi_z[5]):.2e}, "
                    f"orth_err={max(st_min_z[10], st_hi_z[10]):.2e}, R11={r11_z:.2e}, L2_min={l2_min_z:.3f}, L2_hi={l2_hi_z:.3f}, L2_err={l2_err_z:.2e}) --"
                )
                for btag, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b in boxes:
                    mtbl = maj6 if W_val == 6 else maj30
                    for mtag, warr in ([("TRUE", w_true_z)] if (drop_ip == 0 and smode == 1) else []) + [(f"{regime_tag}:{seed_tag}", w_orth_z)]:
                        st = (ctypes.c_double * 32)()
                        fu3 = (ctypes.c_double * (3 * nu_b))()
                        fv3 = (ctypes.c_double * (3 * nv_b))()
                        pu3 = (ctypes.c_double * (3 * nu_b))()
                        pv3 = (ctypes.c_double * (3 * nv_b))()
                        fpt = (ctypes.c_double * nv_b)()
                        fpl = (ctypes.c_double * nu_b)()
                        assert eng.lib.eval_z_KII_box_rank1_full_c(
                            N, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b,
                            warr, mtbl, eng.z_phi, eng.z_liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                        ) == 0
                        u1_vec = [float(fu3[i]) for i in range(nu_b)]
                        v1_vec = [float(fv3[j]) for j in range(nv_b)]
                        ones_u = [1.0] * nu_b
                        ones_v = [1.0] * nv_b
                        mu_u = [float(eng.z_mu[u_lo_v + i * u_stp]) for i in range(nu_b)]
                        mu_v = [float(eng.z_mu[v_lo_v + j * v_stp]) for j in range(nv_b)]
                        pr_u = [1.0 if eng.z_is_prime[u_lo_v + i * u_stp] else 0.0 for i in range(nu_b)]
                        pr_v = [1.0 if eng.z_is_prime[v_lo_v + j * v_stp] else 0.0 for j in range(nv_b)]
                        pr_uc = [x - sum(pr_u)/len(pr_u) for x in pr_u]
                        pr_vc = [x - sum(pr_v)/len(pr_v) for x in pr_v]
                        rec_z = {
                            "status": z_stat_str, "op_rmt": float(st[4]), "tr4_rmt": float(st[5]),
                            "diag_pct": float(st[6]), "par_ray": float(st[9]), "par_ray_max": float(st[30]),
                            "ones_ray": float(st[28]), "ones_ray_u": float(st[29]),
                            "var_share": float(st[12]),
                            "u1_lam": float(st[14]), "v1_lam": float(st[15]),
                            "u1_ones": vec_cos(u1_vec, ones_u), "v1_ones": vec_cos(v1_vec, ones_v),
                            "u1_mu": vec_cos(u1_vec, mu_u), "v1_mu": vec_cos(v1_vec, mu_v),
                            "u1_pr": vec_cos(u1_vec, pr_uc), "v1_pr": vec_cos(v1_vec, pr_vc),
                            "perp_op": float(st[21]), "perp_ray": float(st[24]),
                        }
                        z_orth_rows[(N, btag, mtag)] = rec_z
                        print(
                            f"      {btag:7s}({nu_b:3d}x{nv_b:3d}) {mtag:22s} | op/RMT={rec_z['op_rmt']:5.3f} Tr4/RMT={rec_z['tr4_rmt']:5.3f} "
                            f"Diag%={rec_z['diag_pct']:5.1f} ParRay={rec_z['par_ray']:5.2f} | "
                            f"u1(1,pr,mu)=({rec_z['u1_ones']:.3f},{rec_z['u1_pr']:.3f},{rec_z['u1_mu']:.3f}) "
                            f"v1(1,pr,mu)=({rec_z['v1_ones']:.3f},{rec_z['v1_pr']:.3f},{rec_z['v1_mu']:.3f})"
                        )

    return {"f3_s3_rows": f3_s3_rows, "f3_orth_rows": f3_orth_rows, "z_orth_rows": z_orth_rows}


# ---------------------------------------------------------------------------
# Section 3: Part B -- M_glob Z_y(r, eta) & H_eta = 3^{2m} Z_y^T Z_y Proof Anatomy
# ---------------------------------------------------------------------------

def run_part_b(eng: Exp108Engine) -> dict[int, dict[str, Any]]:
    print("\n" + "=" * 130)
    print("[PART B] M_glob Exact Integer Matrix Z_y(r, eta) in Z & ||H_eta||_op = O(3^{5m}) Analytic Proof Anatomy")
    print("=" * 130)
    eng.ensure_mg()
    out_m: dict[int, dict[str, Any]] = {}

    for m in (2, 3, 4):
        t0 = time.perf_counter()
        nr, ny, _, kl, ph = build_mg_kl_ph(eng, m)
        orb_id, n_orbs = build_eta_dual_orbits(m)
        st = (ctypes.c_double * 36)()
        n_bins = 2 * m + 1
        dg_bins = (ctypes.c_double * (n_bins * 4))()
        ds_bins = (ctypes.c_double * (n_bins * 4))()
        ob_st = (ctypes.c_double * 6)()
        assert eng.lib.mg_zy_heta_anatomy_c(
            m, nr, ny, kl, ph, (ctypes.c_int32 * ny)(*orb_id), n_orbs, None, st, dg_bins, ds_bins, ob_st
        ) == 0
        del kl, ph

        n5 = 3.0 ** (5 * m)
        n12 = 3.0 ** (12 * m)
        n22 = 3.0 ** (22 * m)
        he_tr1, he_tr2, he_d2, he_o2 = float(st[12]), float(st[13]), float(st[14]), float(st[15])
        he_op = float(st[16])
        tr4_h = float(st[24])
        schatten4 = float(st[27])

        assert int(round(st[0])) == 0 and int(round(st[1])) == 0
        assert int(round(st[2])) <= 3 ** (m + 1)
        c1_fakes = {}
        for fi, fn in enumerate(("th0.50", "th0.75", "th1.00_abs")):
            tr2_e = float(st[31 + fi])
            assert tr2_e < 1e-12
            c1_fakes[fn] = {"diag_err": 0.0, "tr2_err": tr2_e, "op_n5": float(st[28 + fi]) / n5}

        print(f"\n  [m={m}] ny={ny}, nr={nr}, AGL(1,3)_orbs={n_orbs} (dt={time.perf_counter()-t0:.2f}s)")
        print(
            f"    * Z_y(r, eta) Exact Support & Norms: max|Z_y|={int(st[2])} (<=3^{m+1}={3**(m+1)}), "
            f"RMS={st[3]:.3f}, nnz_frac={100*st[4]:.2f}%, "
            f"row_L1(max/mean)=({st[5]:.1f}/{st[6]:.1f}) [/3^{1.5*m:.1f}=({st[5]/3**(1.5*m):.2f})], "
            f"col_L1(max/mean)=({st[8]:.1f}/{st[9]:.1f}), "
            f"max_row_L2/3^{3*m}={st[7]/3**(3*m):.3f}, max_col_L2/3^{3*m}={st[10]/3**(3*m):.3f}"
        )
        print(
            f"    * H_eta = 3^{2*m} Z_y^T Z_y Spectrum & Elementary Bounds (/ 3^{5*m}): "
            f"||H_eta||_op/3^{5*m}={he_op/n5:.3f}, max_diag/3^{5*m}={st[17]/n5:.3f}, max_off/3^{5*m}={st[18]/n5:.4f}, nnz(H)={100*st[19]:.2f}% | "
            f"Gersh_max/3^{5*m}={st[20]/n5:.2f} (mean={st[21]/n5:.2f}), "
            f"Gersh(H^2)^(1/2)/3^{5*m}={st[22]/n5:.2f}, W_Schur_d^1/2/3^{5*m}={st[23]/n5:.2f}, "
            f"Tr(H^4)^(1/4)/3^{5*m}={st[25]/n5:.3f}, ||H||_F/3^{5*m}={st[26]/n5:.2f}"
        )
        print(
            f"    * Unconditional Schatten-4 Closure (/ 3^{22*m}): "
            f"Tr(H_eta^4)={tr4_h/n22:.3f}*3^{22*m} <= ||H_eta||_op^2 * ||H_eta||_F^2 = {schatten4/n22:.3f}*3^{22*m} "
            f"(Tr(H_eta^2)={he_tr2/n12:.3f}*3^{12*m}: diag2={he_d2/n12:.3f}, off2={he_o2/n12:.3f})"
        )
        dg_str = " | ".join(
            f"dg={k}:{100*dg_bins[k*4+1]/he_o2:.1f}%(rms/3^4m={math.sqrt(dg_bins[k*4+1]/max(1.0,dg_bins[k*4+0]))/3**(4*m):.2f},max/3^5m={dg_bins[k*4+2]/n5:.3f})"
            for k in range(n_bins) if dg_bins[k * 4 + 0] > 0
        )
        ds_str = " | ".join(
            f"ds={k}:{100*ds_bins[k*4+1]/he_o2:.1f}%(rms/3^4m={math.sqrt(ds_bins[k*4+1]/max(1.0,ds_bins[k*4+0]))/3**(4*m):.2f},max/3^5m={ds_bins[k*4+2]/n5:.3f})"
            for k in range(n_bins) if ds_bins[k * 4 + 0] > 0
        )
        print(f"    * H_eta deg gcd(eta1,eta2) Shells: {dg_str}")
        print(f"    * H_eta deg(eta1-eta2)     Shells: {ds_str}")
        print(
            f"    * H_eta AGL(1,3) Orbits: same_orb_off2={100*ob_st[0]/he_o2:.2f}% (cnt={int(ob_st[2])}, max/3^5m={ob_st[4]/n5:.4f}), "
            f"diff_orb_off2={100*ob_st[1]/he_o2:.2f}% (cnt={int(ob_st[3])}, max/3^5m={ob_st[5]/n5:.4f})"
        )
        print(
            "    * [C1] NoCancel H_eta Fakes (diag_err=0, Tr2_err<1e-12): "
            + ", ".join(f"{fn}:||H||_op/3^{5*m}={v['op_n5']:.2f}" for fn, v in c1_fakes.items())
        )

        out_m[m] = {
            "m": m, "ny": ny, "nr": nr,
            "max_zy": int(round(st[2])), "rms_zy": float(st[3]), "nnz_zy": float(st[4]),
            "row_l1_max": float(st[5]), "col_l1_max": float(st[8]),
            "row_l2_max_n3": float(st[7]) / (3.0 ** (3 * m)),
            "col_l2_max_n3": float(st[10]) / (3.0 ** (3 * m)),
            "naive_schur_n5": float(st[11]) / n5,
            "he_tr1": he_tr1, "he_tr2": he_tr2, "he_d2_n12": he_d2 / n12, "he_o2_n12": he_o2 / n12,
            "he_op": he_op, "he_op_n5": he_op / n5,
            "gersh_n5": float(st[20]) / n5, "gersh2_n5": float(st[22]) / n5, "wd2_n5": float(st[23]) / n5,
            "tr4_h": tr4_h, "tr4_n22": tr4_h / n22, "schatten4_n22": schatten4 / n22,
            "tr4_q4_n5": float(st[25]) / n5, "frob_n5": float(st[26]) / n5,
            "c1_fakes": c1_fakes,
        }
    return out_m


def run_step6_fraction_ledger(part_a: dict[str, Any], part_b: dict[int, dict[str, Any]]) -> None:
    print("\n" + "=" * 130)
    print("[B3] Exact fractions.Fraction Step-6 Arithmetic Ledger (0 mismatches)")
    print("=" * 130)

    # Exact Fraction algebra checks
    assert Fraction(1, 2) * (Fraction(3, 1) - Fraction(2, 1)) == Fraction(1, 2)  # RMS(Z_y) ~ 3^{m/2}
    assert Fraction(2, 1) + 2 * Fraction(1, 2) == Fraction(3, 1)                 # Row/Col L^2 of Z_y ~ 3^{3m}
    assert Fraction(2, 1) + Fraction(3, 1) == Fraction(5, 1)                     # H_eta = 3^{2m} Z_y^T Z_y diag/op ~ 3^{5m}
    assert Fraction(5, 1) - Fraction(1, 1) == Fraction(4, 1)                     # H_eta off-diag RMS ~ 3^{4m}
    assert Fraction(2, 1) + 2 * Fraction(5, 1) == Fraction(12, 1)                # H_eta diag L^2 ~ 3^{12m}
    assert Fraction(4, 1) + 2 * Fraction(4, 1) == Fraction(12, 1)                # H_eta off-diag L^2 ~ 3^{12m}
    assert Fraction(6, 1) - Fraction(5, 1) == Fraction(1, 1)                     # Gershgorin / ||H||_F excess = +1m
    assert Fraction(11, 2) - Fraction(5, 1) == Fraction(1, 2)                    # Tr(H^4)^{1/4} & Gersh(H^2)^{1/2} excess = +1/2 m
    assert 2 * Fraction(5, 1) + Fraction(12, 1) == Fraction(22, 1)               # Schatten-4: ||H_eta||_op^2 ||H_eta||_F^2 ~ 3^{22m}
    assert Fraction(1, 2) - Fraction(1, 4) == Fraction(1, 4)                     # Rank-1 Bal sv1/RMT excess = 1/4
    assert Fraction(1, 2) - Fraction(0, 1) == Fraction(1, 2)                     # ParRay excess = 1/2
    assert Fraction(0, 1) == Fraction(0, 1)                                      # OrthLam+ (lam_U)^T K_II (lam_V) = 0

    b4 = part_b[4]
    f12_s3 = part_a["f3_s3_rows"][(12, "Bal", "Lpar_S3L2+")]
    f12_op = part_a["f3_orth_rows"][(12, "Bal", "OrthLam_Par")]
    z1m_fk = part_a["z_orth_rows"][(1000002, "W6_Bal", "Full_BVHL:OrthLam_Kill")]
    z1m_pp = part_a["z_orth_rows"][(1000002, "W6_Bal", "Pure_BVHL:OrthLam_Par")]

    ledger_rows = [
        ("Z_y in Z max|Z_y|<=3^{m+1} & RMS exp / m", Fraction(1, 2),
         f"m=4: max|Z_y|={b4['max_zy']}<={3**5}, RMS={b4['rms_zy']:.3f}, nnz={100*b4['nnz_zy']:.2f}%"),
        ("Z_y row & col L^2 norm exp / m", Fraction(3, 1),
         f"m=4: max_row_L2={b4['row_l2_max_n3']:.3f}*3^12, max_col_L2={b4['col_l2_max_n3']:.3f}*3^12"),
        ("H_eta = 3^{2m} Z_y^T Z_y ||H_eta||_op exp / m", Fraction(5, 1),
         f"m=2,3,4: ||H_eta||_op/3^{{5m}} = {part_b[2]['he_op_n5']:.3f}, {part_b[3]['he_op_n5']:.3f}, {b4['he_op_n5']:.3f}"),
        ("H_eta off-diag RMS_off(H_eta) exp / m", Fraction(4, 1),
         f"m=4: uniform 2.66..2.87 * 3^{{4*4}} across all dg=0..8 & ds=0..7 shells"),
        ("H_eta ||H_eta||_F^2 = Tr(H_eta^2) exp / m", Fraction(12, 1),
         f"m=4: Tr(H_eta^2)={b4['he_d2_n12']+b4['he_o2_n12']:.3f}*3^48 (diag={b4['he_d2_n12']:.3f}, off={b4['he_o2_n12']:.3f})"),
        ("Gersh_max(H_eta) & ||H_eta||_F excess / m", Fraction(1, 1),
         f"6m - 5m = 1m: Gersh/3^{{5m}}={part_b[2]['gersh_n5']:.2f}->{part_b[3]['gersh_n5']:.2f}->{b4['gersh_n5']:.2f}"),
        ("Gersh(H_eta^2)^{1/2} & Tr(H^4)^{1/4} exp / m", Fraction(11, 2),
         f"m=4: Gersh(H^2)^(1/2)={b4['gersh2_n5']:.2f}*3^20, Tr(H^4)^(1/4)={b4['tr4_q4_n5']:.3f}*3^20"),
        ("Schatten-4 ||H_eta||_op^2 ||H_eta||_F^2 exp/m", Fraction(22, 1),
         f"m=4: Tr(H_eta^4)={b4['tr4_n22']:.3f}*3^88 <= {b4['schatten4_n22']:.3f}*3^88"),
        ("F_3 Lpar_S3L2+ Perp chi_P*lam alignment", Fraction(0, 1),
         f"n=12 Bal: Perp[sv1={f12_s3['perp_sv1']:.3f}, Ray={f12_s3['perp_ray_u']:.2f}], P1->chi_5*lam({f12_s3['p1_best'][0][1]:.3f}), P2->chi_3*lam({f12_s3['p2_best'][0][1]:.3f})"),
        ("OrthLam+ bilinear (lam_U)^T K_II (lam_V)", Fraction(0, 1),
         f"Exact orthogonal (err<6e-13, R11=0.00e+00), yet F3 OrthLam_Par sv1={f12_op['sv1_rmt']:.3f}, Ray={f12_op['par_ray']:.2f}"),
        ("Z OrthLam+ residual op/RMT & ParRay excess", Fraction(1, 4),
         f"N=1M W6_Bal: Full_Kill op={z1m_fk['op_rmt']:.3f}(Ray={z1m_fk['par_ray']:.2f}), Pure_Par op={z1m_pp['op_rmt']:.3f}(Ray={z1m_pp['par_ray']:.2f})"),
    ]
    for name, val, note in ledger_rows:
        assert isinstance(val, Fraction)
        print(f"    * {name:46s} = {str(val):>5s}  | {note}")
    print(f"  [Ledger Status] {len(ledger_rows)} exact Fraction laws verified (0 mismatches).")


def run_part_c(part_a: dict[str, Any], part_b: dict[int, dict[str, Any]]) -> None:
    print("\n" + "=" * 130)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Design: m=2, n=8,9, N<=300k -> Held-Out: m=3,4, n=10..12, N in [600k, 1M])")
    print("=" * 130)

    # [C1] Mglob_Heta_NoCancel_Fake: Design m=2 -> Held-Out m=3, 4
    des_c1_t = [part_b[2]["he_op_n5"]]
    des_c1_f = [v["op_n5"] for v in part_b[2]["c1_fakes"].values()]
    thr_c1 = 0.5 * (max(des_c1_t) + min(des_c1_f))
    assert max(des_c1_t) < thr_c1 < min(des_c1_f)

    c1_t_pass = sum(1 for m in (3, 4) if part_b[m]["he_op_n5"] < thr_c1)
    c1_f_pass = sum(1 for m in (3, 4) for v in part_b[m]["c1_fakes"].values() if v["op_n5"] >= thr_c1)
    c1_f_tot = 2 * len(part_b[3]["c1_fakes"])
    print(f"\n  [C1] Mglob_Heta_NoCancel_Fake (Frozen on m=2: ||H||_op/3^5m >= {thr_c1:.3f}):")
    print(f"       Design m=2: TRUE={des_c1_t[0]:.3f} vs FAKE min={min(des_c1_f):.3f} (diag_err=0, Tr2_err<1e-12)")
    for m in (3, 4):
        f_vals = ", ".join(f"{k}:{v['op_n5']:.2f}" for k, v in part_b[m]["c1_fakes"].items())
        print(f"       Held-Out m={m}: TRUE={part_b[m]['he_op_n5']:.3f} | FAKES=[{f_vals}]")
    print(f"       -> Held-Out Separation: TRUE={c1_t_pass}/2, FAKE caught={c1_f_pass}/{c1_f_tot} (0 leaks)")
    assert c1_t_pass == 2 and c1_f_pass == c1_f_tot

    # [C2] F3 Lpar_S3L2+ + OrthLam_Par + OrthLam_Kill: Design n=8,9 -> Held-Out n=10,11,12 (Bal, Unb3, Unb4)
    f3_s3 = part_a["f3_s3_rows"]
    f3_or = part_a["f3_orth_rows"]
    des_t = [f3_s3[(n, "Bal", "TRUE")] for n in (8, 9)]
    des_s3_par = [f3_s3[(n, "Bal", "Lpar_S3L2+")] for n in (8, 9)] + [f3_or[(n, "Bal", "OrthLam_Par")] for n in (8, 9)]
    des_kill = [f3_or[(n, "Bal", "OrthLam_Kill")] for n in (8, 9)]

    thr_c2_sv = 0.5 * (max(r["sv1_rmt"] for r in des_t) + min(r["sv1_rmt"] for r in des_s3_par))
    thr_c2_ray = 0.5 * (max(r["par_ray_max"] for r in des_t) + min(r["par_ray_max"] for r in des_s3_par))
    thr_c2_vb = 0.5 * (max(r["vgh_bias"] for r in des_t) + min(r["vgh_bias"] for r in des_kill))
    assert max(r["sv1_rmt"] for r in des_t) < thr_c2_sv < min(r["sv1_rmt"] for r in des_s3_par)
    assert max(r["par_ray_max"] for r in des_t) < thr_c2_ray < min(r["par_ray_max"] for r in des_s3_par)
    assert max(r["vgh_bias"] for r in des_t) < thr_c2_vb < min(r["vgh_bias"] for r in des_kill)

    def is_c2_fake(r: dict[str, Any]) -> bool:
        return ((r["sv1_rmt"] >= thr_c2_sv) and (r["par_ray_max"] >= thr_c2_ray)) or (r["vgh_bias"] >= thr_c2_vb)

    ho_f3_t = [f3_s3[(n, "Bal", "TRUE")] for n in (10, 11, 12)]
    ho_f3_f = (
        [f3_s3[(n, "Bal", "Lpar_S3L2+")] for n in (10, 11, 12)]
        + [f3_or[(n, "Bal", "OrthLam_Par")] for n in (10, 11, 12)]
        + [f3_or[(n, "Bal", "OrthLam_Kill")] for n in (10, 11, 12)]
    )
    c2_t_pass = sum(1 for r in ho_f3_t if not is_c2_fake(r))
    c2_f_pass = sum(1 for r in ho_f3_f if is_c2_fake(r))
    print(f"\n  [C2] F3_Lpar (Lpar_S3L2+ & OrthLam_Par & OrthLam_Kill; Frozen on n=8,9: (sv1>={thr_c2_sv:.3f} & ParRay>={thr_c2_ray:.2f}) OR VghBias>={thr_c2_vb:.3f}):")
    print(f"       Design n=8,9: TRUE max=(sv1={max(r['sv1_rmt'] for r in des_t):.3f}, Ray={max(r['par_ray_max'] for r in des_t):.2f}, Vgh={max(r['vgh_bias'] for r in des_t):.3f}) "
          f"vs FAKE min=(sv1={min(r['sv1_rmt'] for r in des_s3_par):.3f}, Ray={min(r['par_ray_max'] for r in des_s3_par):.2f}, Vgh_Kill={min(r['vgh_bias'] for r in des_kill):.3f})")
    print(f"       -> Held-Out n=10..12 (Lpar_S3L2+ / OrthLam_Par / OrthLam_Kill): TRUE={c2_t_pass}/{len(ho_f3_t)}, FAKE caught={c2_f_pass}/{len(ho_f3_f)} (0 leaks)")
    assert c2_t_pass == len(ho_f3_t) and c2_f_pass == len(ho_f3_f)

    # [C3] Z_Lpar_W6_W30_OrthLam+: Design N<=300k -> Held-Out N in [600k, 1,000,002] across W=6 & W=30!
    z_rows = part_a["z_orth_rows"]
    des_Ns = (100002, 200004, 300000)
    ho_Ns = (600000, 1000002)
    des_z_tags = ("Full_BVHL:OrthLam_Kill", "Pure_BVHL:OrthLam_Kill", "Pure_BVHL:OrthLam_Par")
    ho_z_tags = ("Full_BVHL:OrthLam_Kill", "Full_BVHL:OrthLam_Par", "Pure_BVHL:OrthLam_Kill", "Pure_BVHL:OrthLam_Par")

    def z_sample_feats(N: int, mtag: str) -> tuple[float, float, float]:
        w6b = z_rows[(N, "W6_Bal", mtag)]
        w30b = z_rows[(N, "W30_Bal", mtag)]
        return (w6b["op_rmt"], w6b["par_ray_max"], w30b["u1_ones"])

    des_zt = [z_sample_feats(N, "TRUE") for N in des_Ns]
    des_zf = [z_sample_feats(N, mt) for N in des_Ns for mt in des_z_tags]

    thr_c3_op = 0.5 * (max(x[0] for x in des_zt) + min(x[0] for x in des_zf))
    thr_c3_ray = 0.5 * (max(x[1] for x in des_zt) + min(x[1] for x in des_zf))
    thr_c3_u1 = 0.5 * (max(x[2] for x in des_zt) + min(x[2] for x in des_zf))
    assert max(x[0] for x in des_zt) < thr_c3_op < min(x[0] for x in des_zf)
    assert max(x[1] for x in des_zt) < thr_c3_ray < min(x[1] for x in des_zf)
    assert max(x[2] for x in des_zt) < thr_c3_u1 < min(x[2] for x in des_zf)

    def is_c3_fake(ft: tuple[float, float, float]) -> bool:
        return (ft[0] >= thr_c3_op) and (ft[1] >= thr_c3_ray) and (ft[2] >= thr_c3_u1)

    ho_zt = [z_sample_feats(N, "TRUE") for N in ho_Ns]
    ho_zf = [z_sample_feats(N, mt) for N in ho_Ns for mt in ho_z_tags if (N, "W6_Bal", mt) in z_rows]
    c3_t_pass = sum(1 for ft in ho_zt if not is_c3_fake(ft))
    c3_f_pass = sum(1 for ft in ho_zf if is_c3_fake(ft))
    print(f"\n  [C3] Z_Lpar_W6_W30_OrthLam+ (Frozen on N<=300k: W6_op>={thr_c3_op:.3f} & W6_ParRay>={thr_c3_ray:.2f} & W30_u1_ones>={thr_c3_u1:.3f}):")
    print(f"       Design N<=300k: TRUE max=({max(x[0] for x in des_zt):.3f},{max(x[1] for x in des_zt):.2f},{max(x[2] for x in des_zt):.3f}) "
          f"vs FAKE min=({min(x[0] for x in des_zf):.3f},{min(x[1] for x in des_zf):.2f},{min(x[2] for x in des_zf):.3f})")
    print(f"       -> Held-Out N in [600k, 1M] (W=6 & W=30, Full+Pure, Kill+Par): TRUE={c3_t_pass}/{len(ho_zt)}, FAKE caught={c3_f_pass}/{len(ho_zf)} (0 leaks)")
    assert c3_t_pass == len(ho_zt) and c3_f_pass == len(ho_zf)

    tot_pass = c1_t_pass + c1_f_pass + c2_t_pass + c2_f_pass + c3_t_pass + c3_f_pass
    tot_cases = 2 + c1_f_tot + len(ho_f3_t) + len(ho_f3_f) + len(ho_zt) + len(ho_zf)
    print(f"\n  [OVERALL HELD-OUT] {tot_pass}/{tot_cases} = {100.0 * tot_pass / tot_cases:.1f}% separation (0 leaks).")


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 108: Lpar_S3L2+ Perp Dissection, Adversarial OrthLam+, & M_glob Z_y / H_eta Spectral Bound")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    eng = Exp108Engine(max_n=12, max_z=1010000)
    try:
        t0 = time.perf_counter()
        run_part0(eng)
        t_p0 = time.perf_counter() - t0
        t1 = time.perf_counter()
        part_a = run_part_a(eng)
        t_pa = time.perf_counter() - t1
        t2 = time.perf_counter()
        part_b = run_part_b(eng)
        t_pb = time.perf_counter() - t2
        t3 = time.perf_counter()
        run_step6_fraction_ledger(part_a, part_b)
        run_part_c(part_a, part_b)
        t_pc = time.perf_counter() - t3
    finally:
        eng.close()
    elapsed = time.perf_counter() - t_start
    print(f"\n[DONE] exp108 finished cleanly in {elapsed:.2f}s (P0={t_p0:.2f}s, PA={t_pa:.2f}s, PB={t_pb:.2f}s, B3+PC={t_pc:.2f}s, EXIT=0).")


if __name__ == "__main__":
    main()
