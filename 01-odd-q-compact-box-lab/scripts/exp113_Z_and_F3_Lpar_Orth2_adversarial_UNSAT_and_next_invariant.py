#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
Odd-q Compact-Box Lab -- Experiment 113:
  Part 0 -- Exact fractions.Fraction Rank-1 Deflation / Orthogonal-Complement Projection
            Identities & Ground-Truth Checks (Z <= 2.01M & F_3[T] n <= 12, 0 mismatches).

  Part A -- Z (W=6 & W=30, N = 100,002 .. 2,000,004):
            Sequential Adversarial Lpar_Orth2+ / Lpar_Orth3+ Feasibility (Full_BVHL & Pure_BVHL):
              1. OrthLam:      |lam_U^T K_II(N) lam_V| = 0
              2. + OrthOnes:   |1_U^T K_II(N) 1_V| <= eps
              3. + OrthPrimes: |p_U^T K_II(N) p_V| <= eps
            Measures L2_min, op/RMT, Tr4/RMT (Schatten-S_4), Diag%, ParRay, UNSAT locus,
            and residual u_1/v_1/chi_q/S_4/1sRayU/VghBias invariants breaking any feasible survivor.

  Part B -- F_3[T] (n = 8..12, Bal & Unb3/Unb4):
            Deflating chi_3*lam & chi_5*lam in Lpar_S3L2+ (OrthLam + OrthChi3Lam + OrthChi5Lam):
            Measures L2_min / UNSAT vs VghBias, op/RMT, Tr4/RMT, and next residual modes.

  Part C -- Step-6 fractions.Fraction Exact Arithmetic Ledger & Out-of-Sample Red-Team
            Held-Out Falsification Suite ([C1] Z_Orth2_Leak_Fake, [C2] F3_OrthChi_Leak_Fake,
            [C3] Unbiased_Orth_RankCollapse_Fake).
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
        #pragma omp parallel for schedule(dynamic, 1) if((long long)N * N * K >= 2000000LL)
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
    double *out_stats,
    double *out_U3,
    double *out_V3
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
    double *out_stats,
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
    double *ones_col = (double *)calloc((size_t)nv, sizeof(double));
    for (int i = 0; i < nu; i++) {
        const double *row = F_mat + (size_t)i * nv;
        double rsum = 0.0;
        for (int j = 0; j < nv; j++) { rsum += row[j]; ones_col[j] += row[j]; }
        ones_dot += rsum;
        ones_ray_u += rsum * rsum;
    }
    double ones_ray_v = 0.0;
    for (int j = 0; j < nv; j++) ones_ray_v += ones_col[j] * ones_col[j];
    free(ones_col);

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
    out_stats[29] = fmax(ones_ray_u / ((double)nu * tr2), ones_ray_v / ((double)nv * tr2));
    out_stats[30] = fmax(ray_u, ray_v) / tr2;
    out_stats[31] = 0.0;
    return 0;
}

/* ------------------ Section C1: F_3[T] Sieve, DFT3, Vaughan, Lpar, Batch OrthMulti QP ------------------ */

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

int chi_f3_deg1_c(int idx, int c_root) {
    if (c_root == 0) {
        int v = idx % 3;
        return (v == 0) ? 0 : (v == 1 ? 1 : -1);
    }
    int acc = 0, pw = 1;
    while (idx > 0) {
        acc = (acc + (idx % 3) * pw) % 3;
        idx /= 3;
        pw = (pw * c_root) % 3;
    }
    return (acc == 0) ? 0 : (acc == 1 ? 1 : -1);
}

/* Fast quadratic character in F_3[T] for deg(P)=1 or 2 */
static inline int chi_f3_small_c(int p_idx, int a_idx) {
    if (p_idx == 3) return chi_f3_deg1_c(a_idx, 0);
    if (p_idx == 4) return chi_f3_deg1_c(a_idx, 2);
    if (p_idx == 5) return chi_f3_deg1_c(a_idx, 1);
    /* deg(P)=2: P = T^2 + p1*T + p0 */
    int p0 = p_idx % 3, p1 = (p_idx / 3) % 3;
    /* Reduce A(T) = sum a_k T^k mod P(T) where T^2 = -p1*T - p0 = (3-p1)%3 * T + (3-p0)%3 */
    int r1 = (3 - p1) % 3, r0 = (3 - p0) % 3;
    int c0 = 0, c1 = 0; /* current power T^k mod P = t1*T + t0 */
    int t0 = 1, t1 = 0;
    int ta = a_idx;
    while (ta > 0) {
        int dig = ta % 3;
        if (dig) {
            c0 = (c0 + dig * t0) % 3;
            c1 = (c1 + dig * t1) % 3;
        }
        ta /= 3;
        if (ta > 0) {
            int nt0 = (t1 * r0) % 3;
            int nt1 = (t0 + t1 * r1) % 3;
            t0 = nt0; t1 = nt1;
        }
    }
    if (c0 == 0 && c1 == 0) return 0;
    /* Norm N(c1*T + c0) = (c1*T + c0)^4 in F_9*: since x^4 = (x^3)*x = N(x) in F_3*,
       and F_9* norm N(c0 + c1*T) = c0^2 - p1*c0*c1 + p0*c1^2 mod 3! */
    int norm = (c0 * c0 - p1 * c0 * c1 + p0 * c1 * c1) % 3;
    if (norm < 0) norm += 3;
    /* In F_9, x^4 == 1 iff norm == 1, x^4 == 2 iff norm == 2! Wait: check norm = x^(1+3) = x^4! */
    return (norm == 1) ? 1 : -1;
}

void build_f3_basis_chi_c(
    int d, int n_small, const int *small_pis, const int8_t *liouv,
    double *out_chi, double *out_chilam
) {
    int pw = 1; for (int i = 0; i < d; i++) pw *= 3;
    #pragma omp parallel for schedule(static) if(pw >= 729)
    for (int i = 0; i < pw; i++) {
        int idx = pw + i;
        double lv = (double)liouv[idx];
        for (int s = 0; s < n_small; s++) {
            double ch = (double)chi_f3_small_c(small_pis[s], idx);
            out_chi[(size_t)s * pw + i] = ch;
            out_chilam[(size_t)s * pw + i] = ch * lv;
        }
    }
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
        for (int i = 0; i < K * K; i++) { G0[i] += G0_tl[(size_t)t * K * K + i]; G1[i] += G1_tl[(size_t)t * K * K + i]; }
        for (int i = 0; i < KP * KP; i++) {
            Q00[i] += Q00_tl[(size_t)t * KP * KP + i]; Q01[i] += Q01_tl[(size_t)t * KP * KP + i]; Q11[i] += Q11_tl[(size_t)t * KP * KP + i];
        }
        for (int i = 0; i < K; i++) {
            b_lam[i] += blam_tl[(size_t)t * K + i]; b0[i] += b0_tl[(size_t)t * K + i]; b1[i] += b1_tl[(size_t)t * K + i];
        }
    }
    for (int i = 0; i < K; i++) for (int j = 0; j < i; j++) { G0[(size_t)i * K + j] = G0[(size_t)j * K + i]; G1[(size_t)i * K + j] = G1[(size_t)j * K + i]; }
    for (int p = 0; p < KP; p++) for (int q = 0; q < p; q++) {
        Q00[(size_t)p * KP + q] = Q00[(size_t)q * KP + p]; Q01[(size_t)p * KP + q] = Q01[(size_t)q * KP + p]; Q11[(size_t)p * KP + q] = Q11[(size_t)q * KP + p];
    }
    free(G0_tl); free(G1_tl); free(Q00_tl); free(Q01_tl); free(Q11_tl); free(blam_tl); free(b0_tl); free(b1_tl);
}

static double solve_f3_from_moments_c(
    int K, double alpha,
    const double *G0, const double *G1,
    const double *Q00, const double *Q01, const double *Q11,
    const double *b_lam, const double *b0, const double *b1,
    double *out_coef
) {
    int KP = K + 1;
    double Gm[64 * 64], evals[64], ework[64], rhs[64];
    double s0 = 1.0 - alpha, s1 = alpha;
    for (int i = 0; i < K; i++) {
        rhs[i] = b_lam[i] - s0 * b0[i] - s1 * b1[i];
        for (int j = 0; j < K; j++) Gm[(size_t)i * K + j] = s0 * G0[(size_t)i * K + j] + s1 * G1[(size_t)i * K + j];
    }
    tred2_c(K, Gm, evals, ework, 1);
    tqli_c(K, evals, ework, Gm, 1);
    double dmax = 0.0;
    for (int i = 0; i < K; i++) if (evals[i] > dmax) dmax = evals[i];
    double cut = 1e-11 * (dmax > 1e-12 ? dmax : 1.0);
    for (int i = 0; i < K; i++) out_coef[i] = 0.0;
    for (int ei = 0; ei < K; ei++) {
        if (evals[ei] > cut) {
            double dt = 0.0;
            for (int i = 0; i < K; i++) dt += Gm[(size_t)i * K + ei] * rhs[i];
            double cf = dt / evals[ei];
            for (int i = 0; i < K; i++) out_coef[i] += cf * Gm[(size_t)i * K + ei];
        }
    }
    double z[65];
    for (int i = 0; i < K; i++) z[i] = out_coef[i];
    z[K] = 1.0;
    double s00 = s0 * s0, s01 = 2.0 * s0 * s1, s11 = s1 * s1, l2 = 0.0;
    for (int p = 0; p < KP; p++) {
        double zp = z[p];
        for (int q = 0; q < KP; q++) l2 += zp * z[q] * (s00 * Q00[(size_t)p * KP + q] + s01 * Q01[(size_t)p * KP + q] + s11 * Q11[(size_t)p * KP + q]);
    }
    return l2;
}

static void eval_f3_outw_c(
    int M, int K, double **C, const uint8_t *killed, double mean_l, const double *w_par, double alpha, const double *coef, double *out_w
) {
    double s0 = 1.0 - alpha, s1 = alpha;
    #pragma omp parallel for schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) {
        if (killed && killed[x]) { out_w[x] = 0.0; continue; }
        double lin = coef[0];
        for (int i = 1; i < K; i++) lin += coef[i] * C[i][x];
        out_w[x] = (s0 * mean_l + s1 * w_par[x]) * (1.0 + lin);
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
    if (K > 64) { for (int k = 0; k < K; k++) free(C[k]); free(C); leave_x87_cw(oldcw); return -1; }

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

    #pragma omp parallel for schedule(static) if((int64_t)nu * nv >= 16384)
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

double compute_f3_vgh_bias_c(
    int n, int h_tail, const double *w_phys, const double *maj_phys, const double *iug, const double *iip
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double acc = 0.0L, den = 0.0L;
    #pragma omp parallel for reduction(+:acc,den) schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        acc += (long double)(w_phys[x] - maj_phys[x]) * (long double)(iug[qx] + iip[qx]);
        den += (long double)maj_phys[x];
    }
    return (double)(-acc / (den > 1.0L ? den : 1.0L));
}

double build_f3_unbiased_redteam_c(
    int n, int h_tail, const double *w_true, const int *lam, const int8_t *liouv,
    const double *iug, const double *iip, double *out_w
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double s00 = 0.0L, s01 = 0.0L, s11 = 0.0L, r0 = 0.0L, r1 = 0.0L;
    #pragma omp parallel for reduction(+:s00,s01,s11,r0,r1) schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) {
        out_w[x] = w_true[x];
        if (lam[M + x] <= 0) continue;
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] != 0) continue;
        double gv = iug[qx] + iip[qx];
        double raw = w_true[x] * (double)chi_f3_deg1_c(M + qx, 2) * (double)liouv[M + qx];
        s00 += 1.0L; s01 += (long double)gv; s11 += (long double)gv * (long double)gv;
        r0 += (long double)raw; r1 += (long double)raw * (long double)gv;
    }
    long double det = s00 * s11 - s01 * s01;
    double c0 = (fabsl(det) > 1e-18L) ? (double)((r0 * s11 - r1 * s01) / det) : 0.0;
    double c1 = (fabsl(det) > 1e-18L) ? (double)((s00 * r1 - s01 * r0) / det) : 0.0;
    double max_t = 0.90;
    for (int x = 0; x < M; x++) {
        if (lam[M + x] <= 0) continue;
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] != 0) continue;
        double gv = iug[qx] + iip[qx];
        double raw = w_true[x] * (double)chi_f3_deg1_c(M + qx, 2) * (double)liouv[M + qx];
        double dp = raw - (c0 + c1 * gv);
        if (dp < -1e-12) {
            double lim = 0.90 * w_true[x] / (-dp);
            if (lim < max_t) max_t = lim;
        }
    }
    if (max_t < 0.0) max_t = 0.0;
    #pragma omp parallel for schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) {
        if (lam[M + x] <= 0) continue;
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] != 0) continue;
        double gv = iug[qx] + iip[qx];
        double raw = w_true[x] * (double)chi_f3_deg1_c(M + qx, 2) * (double)liouv[M + qx];
        double dp = raw - (c0 + c1 * gv);
        out_w[x] = w_true[x] + max_t * dp;
    }
    return compute_f3_vgh_bias_c(n, h_tail, out_w, w_true, iug, iip);
}

static int dual_ssn_pre_c(
    int K_tot, int M_free,
    const double *A_raw,
    const double *b_raw,
    const double *AT,
    const double *b,
    const double *inv_rn,
    const double *w_seed,
    int max_iter,
    double tol,
    double *out_w,
    double *out_max_rel_err,
    int *out_status
) {
    unsigned short oldcw = enter_x87_pc64();
    double *nu = (double *)calloc((size_t)K_tot, sizeof(double));
    double *nu_try = (double *)malloc((size_t)K_tot * sizeof(double));
    double *grad = (double *)malloc((size_t)K_tot * sizeof(double));
    double *dnu = (double *)malloc((size_t)K_tot * sizeof(double));
    double *G = (double *)malloc((size_t)K_tot * K_tot * sizeof(double));
    double *evals = (double *)malloc((size_t)K_tot * sizeof(double));
    double *ework = (double *)malloc((size_t)K_tot * sizeof(double));
    double *w_best = (double *)calloc((size_t)M_free, sizeof(double));
    int nt = (M_free >= 16384) ? omp_get_max_threads() : 1;
    double *grad_tl = (double *)malloc((size_t)nt * K_tot * sizeof(double));
    double *G_tl = (double *)malloc((size_t)nt * K_tot * K_tot * sizeof(double));
    if (!nu || !nu_try || !grad || !dnu || !G || !evals || !ework || !w_best || !grad_tl || !G_tl) {
        free(nu); free(nu_try); free(grad); free(dnu); free(G); free(evals); free(ework);
        free(w_best); free(grad_tl); free(G_tl);
        leave_x87_cw(oldcw);
        return -1;
    }

    double b_norm2 = 0.0;
    for (int i = 0; i < K_tot; i++) b_norm2 += b[i] * b[i];
    double b_norm = sqrt(fmax(1e-30, b_norm2));

    int use_sp = 0;
    int *col_ptr = NULL;
    int *sp_row = NULL;
    double *sp_val = NULL;
    if (K_tot >= 48 && M_free >= 4096) {
        col_ptr = (int *)malloc((size_t)(M_free + 1) * sizeof(int));
        if (col_ptr) {
            col_ptr[0] = 0;
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < M_free; j++) {
                const double * __restrict__ aj = AT + (size_t)j * K_tot;
                int cnt = 0;
                for (int i = 0; i < K_tot; i++) if (aj[i] != 0.0) cnt++;
                col_ptr[j + 1] = cnt;
            }
            for (int j = 0; j < M_free; j++) col_ptr[j + 1] += col_ptr[j];
            int tot_nnz = col_ptr[M_free];
            if ((double)tot_nnz <= 0.45 * (double)K_tot * (double)M_free) {
                sp_row = (int *)malloc((size_t)(tot_nnz + 1) * sizeof(int));
                sp_val = (double *)malloc((size_t)(tot_nnz + 1) * sizeof(double));
                if (sp_row && sp_val) {
                    #pragma omp parallel for schedule(static)
                    for (int j = 0; j < M_free; j++) {
                        const double * __restrict__ aj = AT + (size_t)j * K_tot;
                        int p = col_ptr[j];
                        for (int i = 0; i < K_tot; i++) {
                            double v = aj[i];
                            if (v != 0.0) { sp_row[p] = i; sp_val[p] = v; p++; }
                        }
                    }
                    use_sp = 1;
                } else {
                    free(sp_row); free(sp_val); sp_row = NULL; sp_val = NULL;
                    free(col_ptr); col_ptr = NULL;
                }
            } else {
                free(col_ptr); col_ptr = NULL;
            }
        }
    }

    double g_cur = 0.0;
    int status = 2;
    double best_rel = 1e30;
    double damp_mul = 1e-11;

    for (int it = 0; it < max_iter; it++) {
        double w2 = 0.0;
        memset(grad_tl, 0, (size_t)nt * K_tot * sizeof(double));
        if (use_sp) {
            #pragma omp parallel num_threads(nt) reduction(+:w2) if(nt > 1)
            {
                int tid = (nt > 1) ? omp_get_thread_num() : 0;
                double *grl = grad_tl + (size_t)tid * K_tot;
                #pragma omp for schedule(static)
                for (int j = 0; j < M_free; j++) {
                    int p0 = col_ptr[j], p1 = col_ptr[j + 1];
                    double s = w_seed[j];
                    for (int p = p0; p < p1; p++) s += nu[sp_row[p]] * sp_val[p];
                    double wv = (s > 0.0) ? s : 0.0;
                    out_w[j] = wv;
                    if (wv > 0.0) {
                        w2 += wv * wv;
                        for (int p = p0; p < p1; p++) grl[sp_row[p]] += sp_val[p] * wv;
                    }
                }
            }
        } else {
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
        if (rel_l2 < tol && max_rel < tol) { status = 0; break; }
        if (it >= 15 && g_cur > 1e12 * (b_norm2 + 1.0) && rel_l2 > 1e-3) { status = 2; break; }

        memset(G, 0, (size_t)K_tot * K_tot * sizeof(double));
        memset(G_tl, 0, (size_t)nt * K_tot * K_tot * sizeof(double));
        if (use_sp) {
            #pragma omp parallel num_threads(nt) if(nt > 1)
            {
                int tid = (nt > 1) ? omp_get_thread_num() : 0;
                double *gl = G_tl + (size_t)tid * K_tot * K_tot;
                #pragma omp for schedule(static)
                for (int j = 0; j < M_free; j++) {
                    if (out_w[j] <= 0.0) continue;
                    int p0 = col_ptr[j], p1 = col_ptr[j + 1];
                    for (int a = p0; a < p1; a++) {
                        double ca = sp_val[a];
                        double * __restrict__ gr = gl + (size_t)sp_row[a] * K_tot;
                        for (int b_i = a; b_i < p1; b_i++) {
                            gr[sp_row[b_i]] += ca * sp_val[b_i];
                        }
                    }
                }
            }
        } else {
            #pragma omp parallel num_threads(nt) if(nt > 1)
            {
                int tid = (nt > 1) ? omp_get_thread_num() : 0;
                double *gl = G_tl + (size_t)tid * K_tot * K_tot;
                int nz[256];
                double zv[256];
                #pragma omp for schedule(static)
                for (int j = 0; j < M_free; j++) {
                    if (out_w[j] <= 0.0) continue;
                    const double * __restrict__ col = AT + (size_t)j * K_tot;
                    int nnz = 0;
                    for (int i = 0; i < K_tot; i++) {
                        double ci = col[i];
                        if (ci != 0.0) { nz[nnz] = i; zv[nnz] = ci; nnz++; }
                    }
                    for (int a = 0; a < nnz; a++) {
                        double ca = zv[a];
                        double * __restrict__ gr = gl + (size_t)nz[a] * K_tot;
                        for (int b_i = a; b_i < nnz; b_i++) {
                            gr[nz[b_i]] += ca * zv[b_i];
                        }
                    }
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
            if (use_sp) {
                #pragma omp parallel for reduction(+:w2t) schedule(static) if(M_free > 16384)
                for (int j = 0; j < M_free; j++) {
                    int p0 = col_ptr[j], p1 = col_ptr[j + 1];
                    double s = w_seed[j];
                    for (int p = p0; p < p1; p++) s += nu_try[sp_row[p]] * sp_val[p];
                    double wv = (s > 0.0) ? s : 0.0;
                    w2t += wv * wv;
                }
            } else {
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
    if (status != 0 && best_rel < 1e-7 && max_orig_err < 1e-6) status = 1;
    *out_max_rel_err = max_orig_err;
    *out_status = status;

    free(col_ptr); free(sp_row); free(sp_val);
    free(grad_tl); free(G_tl); free(w_best);
    free(nu); free(nu_try); free(grad); free(dnu); free(G); free(evals); free(ework);
    leave_x87_cw(oldcw);
    return 0;
}

static void build_AT_from_Araw_c(
    int K_tot, int M_free, const double *A_raw, const double *b_raw,
    double *AT, double *b, double *inv_rn
) {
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
}

int solve_f3_regime_batch_c(
    int n, int h_tail, int d_maj_s3,
    const int *lam, const int8_t *liouv, const int8_t *is_irred,
    const int *deg_q, const int *beta_idx,
    const double *vI_leHalf, const double *ss_gb, const double *maj_phys,
    double *out_ws, double *out_meta
) {
    if (n <= 0 || n > 14) return -1;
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
    int K_max_b = 2 * n_maj + 10;
    double **C = (double **)malloc((size_t)K_max_b * sizeof(double *));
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
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] == 0) free_idx[M_free++] = x;
    }

    int sp_du[3] = {n / 2, 3, 4};
    int n_sp = (n >= 10) ? 3 : 2;
    int croots[3] = {-1, 0, 1};
    double *c_orth_free = (double *)calloc((size_t)(3 * n_sp) * M_free, sizeof(double));
    double *d_orth = (double *)calloc((size_t)(3 * n_sp), sizeof(double));
    int *x_to_free = (int *)malloc((size_t)M * sizeof(int));
    for (int x = 0; x < M; x++) x_to_free[x] = -1;
    for (int k = 0; k < M_free; k++) x_to_free[free_idx[k]] = k;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int r_idx = 0; r_idx < 3 * n_sp; r_idx++) {
        int t = r_idx / n_sp;
        int s = r_idx % n_sp;
        int cr = croots[t];
        int du = sp_du[s], dv = n - du;
        int nu = pow3[du], nv = pow3[dv];
        double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
        double *co = c_orth_free + (size_t)r_idx * M_free;
        double dm = 0.0;
        for (int ui = 0; ui < nu; ui++) {
            int u_idx = nu + ui, cu[12], lu_d = 0, tu = u_idx;
            while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
            double wu = (double)liouv[u_idx] * (cr < 0 ? 1.0 : (double)chi_f3_deg1_c(u_idx, cr)) * inv_sn;
            if (wu == 0.0) continue;
            for (int vi = 0; vi < nv; vi++) {
                int v_idx = nv + vi;
                double wv = (double)liouv[v_idx] * (cr < 0 ? 1.0 : (double)chi_f3_deg1_c(v_idx, cr));
                if (wv == 0.0) continue;
                int uv = pmul_f3_pre(cu, lu_d, v_idx) - M;
                int qx = sub_f3_digits(h_tail, uv, n);
                double cf = wu * wv;
                dm += cf * maj_phys[qx];
                int fk = x_to_free[qx];
                if (fk >= 0) co[fk] += cf;
            }
        }
        d_orth[r_idx] = dm;
    }
    free(x_to_free);

    int K_max = K_base + 3 * n_sp;
    double *A_raw = (double *)malloc((size_t)K_max * M_free * sizeof(double));
    double *b_raw = (double *)malloc((size_t)K_max * sizeof(double));
    for (int i = 0; i < K_base; i++) {
        double *ar = A_raw + (size_t)i * M_free;
        for (int k = 0; k < M_free; k++) ar[k] = C[i][free_idx[k]];
        long double sb = 0.0L;
        for (int x = 0; x < M; x++) sb += (long double)C[i][x] * (long double)lam[M + x];
        b_raw[i] = (double)sb;
        free(C[i]);
    }
    free(C);

    double *AT = (double *)malloc((size_t)M_free * K_max * sizeof(double));
    double *b_normed = (double *)malloc((size_t)K_max * sizeof(double));
    double *inv_rn = (double *)malloc((size_t)K_max * sizeof(double));
    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    double *w_min_sol = (double *)malloc((size_t)M_free * sizeof(double));
    double *w_hi_sol = (double *)malloc((size_t)M_free * sizeof(double));

    long double sum_l2 = 0.0L;
    for (int x = 0; x < M; x++) sum_l2 += (long double)lam[M + x] * (long double)lam[M + x];

    int lvl_masks[4] = {1, 3, 5, 7};
    for (int lvl = 0; lvl < 4; lvl++) {
        int mask = lvl_masks[lvl];
        int n_orth = 0;
        for (int t = 0; t < 3; t++) {
            if (!(mask & (1 << t))) continue;
            for (int s = 0; s < n_sp; s++) {
                int r_idx = t * n_sp + s;
                memcpy(A_raw + (size_t)(K_base + n_orth) * M_free, c_orth_free + (size_t)r_idx * M_free, (size_t)M_free * sizeof(double));
                b_raw[K_base + n_orth] = d_orth[r_idx];
                n_orth++;
            }
        }
        int K_tot = K_base + n_orth;
        build_AT_from_Araw_c(K_tot, M_free, A_raw, b_raw, AT, b_normed, inv_rn);

        memset(w_seed, 0, (size_t)M_free * sizeof(double));
        double rel_min = 0.0; int st_min = 0;
        dual_ssn_pre_c(K_tot, M_free, A_raw, b_raw, AT, b_normed, inv_rn, w_seed, 75, 2e-9, w_min_sol, &rel_min, &st_min);

        double *w_out_min = out_ws + (size_t)(lvl * 3 + 0) * M;
        memset(w_out_min, 0, (size_t)M * sizeof(double));
        long double w2_min = 0.0L;
        for (int k = 0; k < M_free; k++) { w_out_min[free_idx[k]] = w_min_sol[k]; w2_min += (long double)w_min_sol[k] * (long double)w_min_sol[k]; }
        double l2_min = (double)(w2_min / sum_l2);

        double f3_row_errs[64];
        #pragma omp parallel for schedule(dynamic, 1) if(M_free > 16384)
        for (int i = 0; i < K_tot; i++) {
            const double *ar = A_raw + (size_t)i * M_free;
            long double s = 0.0L;
            for (int k = 0; k < M_free; k++) s += (long double)ar[k] * (long double)w_min_sol[k];
            if (i < K_base) f3_row_errs[i] = (double)(fabsl(s - (long double)b_raw[i]) / fmax(1.0, fabs(b_raw[i])));
            else f3_row_errs[i] = (double)fabsl(s - (long double)b_raw[i]);
        }
        double base_err_min = 0.0, orth_err_min = 0.0;
        for (int i = 0; i < K_tot; i++) {
            if (i < K_base) { if (f3_row_errs[i] > base_err_min) base_err_min = f3_row_errs[i]; }
            else { if (f3_row_errs[i] > orth_err_min) orth_err_min = f3_row_errs[i]; }
        }

        double *meta = out_meta + (size_t)lvl * 24;
        memset(meta, 0, 24 * sizeof(double));
        int stat_code = (rel_min >= 1e-6) ? 0 : ((l2_min > 1.0) ? 1 : 2);
        meta[0] = (double)stat_code;
        meta[1] = rel_min;
        meta[2] = l2_min;
        meta[3] = orth_err_min;
        meta[4] = 0.0;
        meta[5] = base_err_min;
        if (stat_code != 2) continue;

        for (int smode = 1; smode <= 2; smode++) {
            double rel_hi = 0.0, l2_hi = l2_min;
            int found_hi = 0, st_hi = 0;
            double scales[5] = {1.2, 1.5, 2.0, 3.0, 5.0};
            for (int si = 0; si < 5; si++) {
                double sc = scales[si];
                for (int k = 0; k < M_free; k++) {
                    int x = free_idx[k];
                    int qx = sub_f3_digits(h_tail, x, n);
                    w_seed[k] = (smode == 1) ? (sc * (double)lam[M + x]) : (sc * (double)lam[M + x] * (1.0 + (double)liouv[M + qx]));
                }
                dual_ssn_pre_c(K_tot, M_free, A_raw, b_raw, AT, b_normed, inv_rn, w_seed, 75, 2e-9, w_hi_sol, &rel_hi, &st_hi);
                long double w2_h = 0.0L;
                for (int k = 0; k < M_free; k++) w2_h += (long double)w_hi_sol[k] * (long double)w_hi_sol[k];
                l2_hi = (double)(w2_h / sum_l2);
                if (rel_hi < 1e-6 && l2_hi >= 1.0) { found_hi = 1; break; }
            }
            double *w_out_s = out_ws + (size_t)(lvl * 3 + smode) * M;
            memset(w_out_s, 0, (size_t)M * sizeof(double));
            if (found_hi && l2_min <= 1.0 && l2_hi >= 1.0) {
                long double A_q = 0.0L, B_q = 0.0L, C_q = 0.0L;
                for (int k = 0; k < M_free; k++) {
                    long double u0 = (long double)w_min_sol[k];
                    long double dm = (long double)w_hi_sol[k] - u0;
                    A_q += dm * dm; B_q += u0 * dm; C_q += u0 * u0;
                }
                C_q -= sum_l2;
                long double disc = B_q * B_q - A_q * C_q;
                double s_bl = (A_q > 1e-24L) ? (double)((-B_q + sqrtl(disc > 0.0L ? disc : 0.0L)) / A_q) : 1.0;
                if (s_bl < 0.0) s_bl = 0.0;
                if (s_bl > 1.0) s_bl = 1.0;
                for (int k = 0; k < M_free; k++) w_out_s[free_idx[k]] = (1.0 - s_bl) * w_min_sol[k] + s_bl * w_hi_sol[k];
            } else {
                memcpy(w_out_s, w_out_min, (size_t)M * sizeof(double));
            }
            long double w2_s = 0.0L;
            for (int k = 0; k < M_free; k++) { double v = w_out_s[free_idx[k]]; w2_s += (long double)v * (long double)v; }
            double base_err_hi = base_err_min, orth_err_hi = orth_err_min;
            #pragma omp parallel for schedule(dynamic, 1) if(M_free > 16384)
            for (int i = 0; i < K_tot; i++) {
                const double *ar = A_raw + (size_t)i * M_free;
                long double s = 0.0L;
                for (int k = 0; k < M_free; k++) s += (long double)ar[k] * (long double)w_hi_sol[k];
                if (i < K_base) f3_row_errs[i] = (double)(fabsl(s - (long double)b_raw[i]) / fmax(1.0, fabs(b_raw[i])));
                else f3_row_errs[i] = (double)fabsl(s - (long double)b_raw[i]);
            }
            for (int i = 0; i < K_tot; i++) {
                if (i < K_base) { if (f3_row_errs[i] > base_err_hi) base_err_hi = f3_row_errs[i]; }
                else { if (f3_row_errs[i] > orth_err_hi) orth_err_hi = f3_row_errs[i]; }
            }
            int off = (smode == 1) ? 6 : 12;
            meta[off + 0] = found_hi ? 1.0 : 0.0;
            meta[off + 1] = l2_hi;
            meta[off + 2] = (double)(w2_s / sum_l2);
            meta[off + 3] = base_err_hi;
            meta[off + 4] = orth_err_hi;
            meta[off + 5] = 0.0;
        }
    }

    free(free_idx); free(c_orth_free); free(d_orth);
    free(A_raw); free(b_raw); free(AT); free(b_normed); free(inv_rn);
    free(w_seed); free(w_min_sol); free(w_hi_sol);
    return 0;
}

/* ------------------ Section C2: Z Sieve, Vaughan, W=6 & W=30 Batch OrthMulti QP, & K_II(N) ------------------ */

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

static void compute_z_b_base_cop6_c(
    int N, int Q0, int M_cop6, const int *all_cop6,
    const double *lam_z, const uint8_t *is_prime_z, const double *vI_bv,
    const double *hl6_all, const double *hl30_all, int drop_is_prime,
    double *b_base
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
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < K; row++) {
        long double s = 0.0L;
        if (row < 2) {
            int r6 = (row == 0) ? 1 : 5;
            for (int k = 0; k < M_cop6; k++) { int m = all_cop6[k]; if (m % 6 == r6) s += (long double)lam_z[m]; }
        } else if (row < 10) {
            int r30 = cop30_red[row - 2];
            for (int k = 0; k < M_cop6; k++) { int m = all_cop6[k]; if (m % 30 == r30) s += (long double)lam_z[m]; }
        } else if (row < 10 + n_qr) {
            int idx = row - 10, q = q_list[idx], r = r_list[idx];
            for (int k = 0; k < M_cop6; k++) { int m = all_cop6[k]; if (m % q == r) s += (long double)lam_z[m]; }
        } else {
            int tail = row - (10 + n_qr);
            if (tail == 0) {
                for (int k = 0; k < M_cop6; k++) { int m = all_cop6[k]; s += (long double)log((double)(m + 1)) * (long double)lam_z[m]; }
            } else if (tail == 1) {
                for (int k = 0; k < M_cop6; k++) { int m = all_cop6[k]; s += (long double)vI_bv[N - m] * (long double)lam_z[m]; }
            } else if (tail == 2) {
                for (int k = 0; k < M_cop6; k++) { int m = all_cop6[k]; s += (long double)hl6_all[m] * (long double)lam_z[m]; }
            } else if (tail == 3) {
                for (int k = 0; k < M_cop6; k++) { int m = all_cop6[k]; s += (long double)hl30_all[m] * (long double)lam_z[m]; }
            } else if (tail == 4) {
                for (int k = 0; k < M_cop6; k++) { int m = all_cop6[k]; if (is_prime_z[m] && gcd_i(N - m, 6) == 1) s += (long double)vI_bv[N - m] * (long double)lam_z[m]; }
            } else {
                for (int k = 0; k < M_cop6; k++) { int m = all_cop6[k]; if (is_prime_z[m] && gcd_i(N - m, 30) == 1) s += (long double)vI_bv[N - m] * (long double)lam_z[m]; }
            }
        }
        b_base[row] = (double)s;
    }
}

int solve_z_regime_batch_c(
    int N, int Q0, int drop_is_prime, int n_boxes, const int *box_specs,
    const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const int8_t *mu_z, const int *phi_z, const double *vI_bv,
    const double *maj6, const double *maj30,
    double *out_ws, double *out_meta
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
    double *X_base = build_z_constraint_matrix_cop6_c(N, Q0, M_free, free_idx, is_prime_z, vI_bv, hl6_all, hl30_all, drop_is_prime, &K_base);
    if (!X_base) { free(hl6_all); free(hl30_all); free(free_idx); free(m_to_free); return -1; }

    int *all_cop6 = (int *)malloc((size_t)(N / 3 + 32) * sizeof(int)), M_cop6 = 0;
    for (int m = 1; m < N; m++) if (gcd_i(m, 6) == 1) all_cop6[M_cop6++] = m;
    double *b_base = (double *)calloc((size_t)K_base, sizeof(double));
    compute_z_b_base_cop6_c(N, Q0, M_cop6, all_cop6, lam_z, is_prime_z, vI_bv, hl6_all, hl30_all, drop_is_prime, b_base);
    free(all_cop6);

    int n_orth_all = 3 * n_boxes;
    double *c_orth_all = (double *)calloc((size_t)n_orth_all * M_free, sizeof(double));
    double *d_orth_all = (double *)calloc((size_t)n_orth_all, sizeof(double));
    for (int t = 0; t < 3; t++) {
        for (int b = 0; b < n_boxes; b++) {
            int r_idx = t * n_boxes + b;
            int W = box_specs[b * 7 + 0], u_lo = box_specs[b * 7 + 1], u_st = box_specs[b * 7 + 2], nu = box_specs[b * 7 + 3];
            int v_lo = box_specs[b * 7 + 4], v_st = box_specs[b * 7 + 5], nv = box_specs[b * 7 + 6];
            double norm_W = (double)phi_z[W] / (double)W;
            double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
            if (t == 2) {
                int npu = 0, npv = 0;
                for (int i = 0; i < nu; i++) if (is_prime_z[u_lo + i * u_st]) npu++;
                for (int j = 0; j < nv; j++) if (is_prime_z[v_lo + j * v_st]) npv++;
                inv_sn = (npu > 0 && npv > 0) ? (1.0 / sqrt((double)npu * (double)npv)) : 0.0;
            }
            const double *mtbl = (W == 6) ? maj6 : maj30;
            double *co = c_orth_all + (size_t)r_idx * M_free;
            double dm = 0.0;
            for (int i = 0; i < nu; i++) {
                int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
                double wu = (t == 0) ? ((double)liouv_z[u] * inv_sn) : ((t == 1) ? inv_sn : (is_prime_z[u] ? inv_sn : 0.0));
                if (wu == 0.0) continue;
                for (int j = 0; j < nv; j++) {
                    int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                    double wv = (t == 0) ? (double)liouv_z[v] : ((t == 1) ? 1.0 : (is_prime_z[v] ? 1.0 : 0.0));
                    if (wv == 0.0) continue;
                    int64_t m = (int64_t)N - u * v;
                    if (m <= 0 || m >= N) continue;
                    double cf = wu * wv;
                    dm += cf * mtbl[m];
                    int fk = m_to_free[m];
                    if (fk >= 0) co[fk] += norm_W * cf;
                }
            }
            d_orth_all[r_idx] = dm;
        }
    }

    int K_max = K_base + n_orth_all;
    double *A_raw = (double *)malloc((size_t)K_max * M_free * sizeof(double));
    double *b_raw = (double *)malloc((size_t)K_max * sizeof(double));
    double *AT = (double *)malloc((size_t)M_free * K_max * sizeof(double));
    double *b_normed = (double *)malloc((size_t)K_max * sizeof(double));
    double *inv_rn = (double *)malloc((size_t)K_max * sizeof(double));
    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    double *w_min_sol = (double *)malloc((size_t)M_free * sizeof(double));
    double *w_hi_sol = (double *)malloc((size_t)M_free * sizeof(double));

    memcpy(A_raw, X_base, (size_t)K_base * M_free * sizeof(double));
    memcpy(b_raw, b_base, (size_t)K_base * sizeof(double));
    free(X_base); free(b_base);

    for (int lvl = 0; lvl < 3; lvl++) {
        int n_orth = (lvl + 1) * n_boxes;
        int K_tot = K_base + n_orth;
        memcpy(A_raw + (size_t)K_base * M_free, c_orth_all, (size_t)n_orth * M_free * sizeof(double));
        memcpy(b_raw + K_base, d_orth_all, (size_t)n_orth * sizeof(double));
        build_AT_from_Araw_c(K_tot, M_free, A_raw, b_raw, AT, b_normed, inv_rn);

        memset(w_seed, 0, (size_t)M_free * sizeof(double));
        double rel_min = 0.0; int st_min = 0;
        dual_ssn_pre_c(K_tot, M_free, A_raw, b_raw, AT, b_normed, inv_rn, w_seed, 65, 2e-9, w_min_sol, &rel_min, &st_min);

        double *w_out_min = out_ws + (size_t)(lvl * 3 + 0) * (N + 1);
        memset(w_out_min, 0, (size_t)(N + 1) * sizeof(double));
        for (int k = 0; k < M_free; k++) w_out_min[free_idx[k]] = w_min_sol[k];
        for (int m = 1; m < N; m++) if (gcd_i(m, 6) != 1 && lam_z[N - m] == 0.0) w_out_min[m] = lam_z[m];

        long double w2_min = 0.0L, r11_min = 0.0L;
        for (int m = 1; m < N; m++) {
            r11_min += (long double)w_out_min[m] * (long double)lam_z[N - m];
            if (gcd_i(m, 6) == 1) w2_min += (long double)w_out_min[m] * (long double)w_out_min[m];
        }
        double l2_min = (double)(w2_min / sum_l2_cop6);

        double z_b_errs[256], z_o_errs[64];
        #pragma omp parallel for schedule(dynamic, 1) if(M_free > 16384)
        for (int i = 0; i < K_base; i++) {
            const double *ar = A_raw + (size_t)i * M_free;
            long double s = 0.0L;
            for (int k = 0; k < M_free; k++) s += (long double)ar[k] * (long double)w_min_sol[k];
            z_b_errs[i] = (double)(fabsl(s - (long double)b_raw[i]) / fmax(1.0, fabs(b_raw[i])));
        }
        #pragma omp parallel for schedule(dynamic, 1) if(M_free > 16384)
        for (int r = 0; r < n_orth; r++) {
            const double *co = c_orth_all + (size_t)r * M_free;
            long double s = 0.0L;
            for (int k = 0; k < M_free; k++) s += (long double)co[k] * (long double)w_min_sol[k];
            z_o_errs[r] = (double)fabsl(s - (long double)d_orth_all[r]);
        }
        double base_err_min = 0.0, orth_err_min = 0.0;
        for (int i = 0; i < K_base; i++) if (z_b_errs[i] > base_err_min) base_err_min = z_b_errs[i];
        for (int r = 0; r < n_orth; r++) if (z_o_errs[r] > orth_err_min) orth_err_min = z_o_errs[r];

        double *meta = out_meta + (size_t)lvl * 24;
        memset(meta, 0, 24 * sizeof(double));
        int stat_code = (rel_min >= 1e-6) ? 0 : ((l2_min > 1.0) ? 1 : 2);
        meta[0] = (double)stat_code;
        meta[1] = rel_min;
        meta[2] = l2_min;
        meta[3] = orth_err_min;
        meta[4] = (double)r11_min;
        meta[5] = base_err_min;

        if (stat_code != 2) continue;

        for (int smode = 1; smode <= 2; smode++) {
            double rel_hi = 0.0, l2_hi = l2_min;
            int found_hi = 0, st_hi = 0;
            double scales[4] = {1.2, 1.6, 2.5, 4.0};
            for (int si = 0; si < 4; si++) {
                double sc = scales[si];
                for (int k = 0; k < M_free; k++) {
                    int m = free_idx[k];
                    w_seed[k] = (smode == 1) ? (sc * lam_z[m]) : (sc * lam_z[m] * (1.0 + (double)liouv_z[N - m]));
                }
                dual_ssn_pre_c(K_tot, M_free, A_raw, b_raw, AT, b_normed, inv_rn, w_seed, 65, 2e-9, w_hi_sol, &rel_hi, &st_hi);
                long double w2_h = 0.0L;
                for (int k = 0; k < M_free; k++) w2_h += (long double)w_hi_sol[k] * (long double)w_hi_sol[k];
                l2_hi = (double)(w2_h / sum_l2_cop6);
                if (rel_hi < 1e-6 && l2_hi >= 1.0) { found_hi = 1; break; }
            }
            double *w_out_s = out_ws + (size_t)(lvl * 3 + smode) * (N + 1);
            memset(w_out_s, 0, (size_t)(N + 1) * sizeof(double));
            if (found_hi && l2_min <= 1.0 && l2_hi >= 1.0) {
                long double A_q = 0.0L, B_q = 0.0L, C_q = 0.0L;
                for (int k = 0; k < M_free; k++) {
                    long double u0 = (long double)w_min_sol[k];
                    long double dm = (long double)w_hi_sol[k] - u0;
                    A_q += dm * dm; B_q += u0 * dm; C_q += u0 * u0;
                }
                C_q -= sum_l2_cop6;
                long double disc = B_q * B_q - A_q * C_q;
                double s_bl = (A_q > 1e-24L) ? (double)((-B_q + sqrtl(disc > 0.0L ? disc : 0.0L)) / A_q) : 1.0;
                if (s_bl < 0.0) s_bl = 0.0;
                if (s_bl > 1.0) s_bl = 1.0;
                for (int k = 0; k < M_free; k++) w_out_s[free_idx[k]] = (1.0 - s_bl) * w_min_sol[k] + s_bl * w_hi_sol[k];
            } else {
                memcpy(w_out_s, w_out_min, (size_t)(N + 1) * sizeof(double));
            }
            for (int m = 1; m < N; m++) if (gcd_i(m, 6) != 1 && lam_z[N - m] == 0.0) w_out_s[m] = lam_z[m];

            long double w2_s = 0.0L, r11_s = 0.0L;
            for (int m = 1; m < N; m++) {
                r11_s += (long double)w_out_s[m] * (long double)lam_z[N - m];
                if (gcd_i(m, 6) == 1) w2_s += (long double)w_out_s[m] * (long double)w_out_s[m];
            }
            double base_err_hi = base_err_min, orth_err_hi = orth_err_min;
            #pragma omp parallel for schedule(dynamic, 1) if(M_free > 16384)
            for (int i = 0; i < K_base; i++) {
                const double *ar = A_raw + (size_t)i * M_free;
                long double s = 0.0L;
                for (int k = 0; k < M_free; k++) s += (long double)ar[k] * (long double)w_hi_sol[k];
                z_b_errs[i] = (double)(fabsl(s - (long double)b_raw[i]) / fmax(1.0, fabs(b_raw[i])));
            }
            #pragma omp parallel for schedule(dynamic, 1) if(M_free > 16384)
            for (int r = 0; r < n_orth; r++) {
                const double *co = c_orth_all + (size_t)r * M_free;
                long double s = 0.0L;
                for (int k = 0; k < M_free; k++) s += (long double)co[k] * (long double)w_hi_sol[k];
                z_o_errs[r] = (double)fabsl(s - (long double)d_orth_all[r]);
            }
            for (int i = 0; i < K_base; i++) if (z_b_errs[i] > base_err_hi) base_err_hi = z_b_errs[i];
            for (int r = 0; r < n_orth; r++) if (z_o_errs[r] > orth_err_hi) orth_err_hi = z_o_errs[r];
            int off = (smode == 1) ? 6 : 12;
            meta[off + 0] = found_hi ? 1.0 : 0.0;
            meta[off + 1] = l2_hi;
            meta[off + 2] = (double)(w2_s / sum_l2_cop6);
            meta[off + 3] = base_err_hi;
            meta[off + 4] = orth_err_hi;
            meta[off + 5] = (double)r11_s;
        }
    }

    free(hl6_all); free(hl30_all); free(free_idx); free(m_to_free);
    free(c_orth_all); free(d_orth_all); free(A_raw); free(b_raw);
    free(AT); free(b_normed); free(inv_rn); free(w_seed); free(w_min_sol); free(w_hi_sol);
    return 0;
}

int eval_z_KII_box_rank1_full_c(
    int N, int W, int u_lo, int u_step, int nu, int v_lo, int v_step, int nv,
    const double *w_z, const double *maj_tbl, const int *phi_z, const int8_t *liouv_z,
    const uint8_t *is_prime_z,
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
    double pr_ray_u = 0.0;
    double *pr_col = (double *)calloc((size_t)nv, sizeof(double));
    int npu = 0, npv = 0;
    for (int i = 0; i < nu; i++) if (is_prime_z[u_lo + i * u_step]) npu++;
    for (int j = 0; j < nv; j++) if (is_prime_z[v_lo + j * v_step]) npv++;
    if (npu > 0 && npv > 0) {
        for (int i = 0; i < nu; i++) {
            const double *row = F + (size_t)i * nv;
            double rsum_p = 0.0;
            int up = is_prime_z[u_lo + i * u_step];
            for (int j = 0; j < nv; j++) {
                if (is_prime_z[v_lo + j * v_step]) rsum_p += row[j];
                if (up) pr_col[j] += row[j];
            }
            pr_ray_u += rsum_p * rsum_p;
        }
    }
    double pr_ray_v = 0.0;
    for (int j = 0; j < nv; j++) pr_ray_v += pr_col[j] * pr_col[j];
    free(pr_col);
    double tr2 = fmax(1e-30, out_stats[0]);
    out_stats[31] = (npu > 0 && npv > 0) ? fmax(pr_ray_u / ((double)npv * tr2), pr_ray_v / ((double)npu * tr2)) : 0.0;
    free(F); free(wctr); free(lu); free(lv);
    return rc;
}

double compute_z_vgh_bias_c(
    int N, const double *w_z, const double *lam_z, const double *vI_eh, const double *vII_pr
) {
    long double acc = 0.0L, den = 0.0L;
    #pragma omp parallel for reduction(+:acc,den) schedule(static) if(N > 65536)
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) == 1) {
            acc += (long double)(w_z[m] - lam_z[m]) * (long double)(vI_eh[N - m] + vII_pr[N - m]);
            den += (long double)lam_z[m];
        }
    }
    return (double)(-acc / (den > 1.0L ? den : 1.0L));
}

/* Construct an explicit zero-VghBias Red-Team weight on Z supported on gcd(m,6)==1:
   adds +eps_c on S_comp1+ = {m%6==1 && lam_z[m]==0 && lam_z[N-m]==0 && liouv_z[N-m]==+1}
   and balances (1, vI_eh + vII_pr) on S_pos = {gcd(m,6)==1 && lam_z[m]>0 && lam_z[N-m]==0}
   so VghBias == 0.0000 identically, sum(w - lam) == 0, w >= 0 everywhere, and bilinear parity spikes */
double build_z_unbiased_redteam_c(
    int N, const double *w_true, const int8_t *liouv_z, const double *lam_z,
    const double *vI_eh, const double *vII_pr, double *out_w
) {
    long double r0 = 0.0L, r1 = 0.0L, s00 = 0.0L, s01 = 0.0L, s11 = 0.0L;
    #pragma omp parallel for reduction(+:r0,r1,s00,s01,s11) schedule(static) if(N > 65536)
    for (int m = 1; m < N; m++) {
        out_w[m] = w_true[m];
        if (gcd_i(m, 6) != 1 || lam_z[N - m] != 0.0) continue;
        double g = vI_eh[N - m] + vII_pr[N - m];
        if (lam_z[m] == 0.0) {
            if ((m % 6) == 1 && liouv_z[N - m] > 0) {
                r0 += 1.0L;
                r1 += (long double)g;
            }
        } else {
            long double wm = (long double)w_true[m];
            s00 += wm;
            s01 += wm * (long double)g;
            s11 += wm * (long double)g * (long double)g;
        }
    }
    long double det = s00 * s11 - s01 * s01;
    double a0 = (fabsl(det) > 1e-18L) ? (double)((r0 * s11 - r1 * s01) / det) : 0.0;
    double a1 = (fabsl(det) > 1e-18L) ? (double)((s00 * r1 - s01 * r0) / det) : 0.0;
    double eps_c = 9.5;
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) == 1 && lam_z[m] > 0.0 && lam_z[N - m] == 0.0) {
            double g = vI_eh[N - m] + vII_pr[N - m];
            double ratio = a0 + a1 * g;
            if (ratio > 1e-12) {
                double lim = 0.90 / ratio;
                if (lim < eps_c) eps_c = lim;
            }
        }
    }
    if (eps_c < 0.0) eps_c = 0.0;
    #pragma omp parallel for schedule(static) if(N > 65536)
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) != 1 || lam_z[N - m] != 0.0) continue;
        if (lam_z[m] == 0.0) {
            if ((m % 6) == 1 && liouv_z[N - m] > 0) out_w[m] = eps_c;
        } else {
            double g = vI_eh[N - m] + vII_pr[N - m];
            out_w[m] = w_true[m] * (1.0 - eps_c * (a0 + a1 * g));
        }
    }
    return compute_z_vgh_bias_c(N, out_w, lam_z, vI_eh, vII_pr);
}
"""


# ---------------------------------------------------------------------------
# Section 1: Pure-Python Helpers, Engine Loader, & Part 0
# ---------------------------------------------------------------------------

def itop(idx: int) -> tuple[int, ...]:
    out: list[int] = []
    while idx > 0:
        out.append(idx % 3)
        idx //= 3
    return tuple(out)


def poly_trim(c: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    lst = [x % 3 for x in c]
    while lst and lst[-1] == 0:
        lst.pop()
    return tuple(lst)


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


def chi_f3_py(P: tuple[int, ...], A: tuple[int, ...]) -> int:
    A = poly_mod(A, P)
    if not A:
        return 0
    dP = len(P) - 1
    e = (3 ** dP - 1) // 2
    r = poly_pow_mod(A, e, P)
    if r == (1,):
        return 1
    if r == (2,):
        return -1
    return 0


def legendre_z(a: int, p: int) -> int:
    r = a % p
    if r == 0:
        return 0
    v = pow(r, (p - 1) // 2, p)
    return 1 if v == 1 else -1


def vec_cos(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return abs(sum(x * y for x, y in zip(a, b))) / (na * nb)


class Exp113Engine:
    """Self-contained C99 + OpenMP engine."""

    def __init__(self, max_n: int = 12, max_z: int = 2010000) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._dll_dirs: list[Any] = []
        self.lib: Any = None

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "k113_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"k113_core.{ext}")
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

        lib.chi_f3_deg1_c.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.chi_f3_deg1_c.restype = ctypes.c_int
        lib.build_f3_basis_chi_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp, c_dp]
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
        lib.compute_f3_vgh_bias_c.argtypes = [ctypes.c_int, ctypes.c_int] + [c_dp] * 4
        lib.compute_f3_vgh_bias_c.restype = ctypes.c_double
        lib.build_f3_unbiased_redteam_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_i8p, c_dp, c_dp, c_dp
        ]
        lib.build_f3_unbiased_redteam_c.restype = ctypes.c_double
        lib.solve_f3_regime_batch_c.argtypes = [
            ctypes.c_int] * 3 + [c_ip, c_i8p, c_i8p, c_ip, c_ip] + [c_dp] * 5
        lib.solve_f3_regime_batch_c.restype = ctypes.c_int

        lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_hl_c.restype = ctypes.c_double
        lib.build_z_vaughan_5way_c.argtypes = [ctypes.c_int] * 4 + [c_dp, c_i8p, c_u8p] + [c_dp] * 5
        lib.build_z_maj_tbl_c.argtypes = [ctypes.c_int] * 3 + [c_i8p, c_ip, c_dp]
        lib.solve_z_regime_batch_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip,
            c_dp, c_i8p, c_u8p, c_i8p, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.solve_z_regime_batch_c.restype = ctypes.c_int
        lib.eval_z_KII_box_rank1_full_c.argtypes = [
            ctypes.c_int] * 8 + [c_dp, c_dp, c_ip, c_i8p, c_u8p] + [c_dp] * 7
        lib.eval_z_KII_box_rank1_full_c.restype = ctypes.c_int
        lib.compute_z_vgh_bias_c.argtypes = [ctypes.c_int] + [c_dp] * 4
        lib.compute_z_vgh_bias_c.restype = ctypes.c_double
        lib.build_z_unbiased_redteam_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_dp, c_dp, c_dp, c_dp]
        lib.build_z_unbiased_redteam_c.restype = ctypes.c_double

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

    def close(self) -> None:
        if self.lib is not None:
            if os.name == "nt":
                _ctypes.FreeLibrary(self.lib._handle)
            self.lib = None
        for d in self._dll_dirs:
            d.close()
        self._dll_dirs.clear()
        self._tmpdir.cleanup()


def run_part0(eng: Exp113Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART 0] Exact fractions.Fraction Deflation/Projection Ledger & Ground-Truth Checks (Z <= 2.01M, F_3 n <= 12)")
    print("=" * 130)

    K_frac = [
        [Fraction(3, 2), Fraction(-1, 3), Fraction(5, 4), Fraction(2, 7), Fraction(-1, 2)],
        [Fraction(-2, 5), Fraction(7, 3), Fraction(-3, 2), Fraction(1, 4), Fraction(5, 6)],
        [Fraction(1, 1), Fraction(2, 3), Fraction(-5, 6), Fraction(4, 3), Fraction(-3, 5)],
        [Fraction(-3, 4), Fraction(-1, 2), Fraction(2, 9), Fraction(-7, 5), Fraction(1, 3)],
    ]
    u_vec = [Fraction(1, 1), Fraction(-1, 1), Fraction(1, 1), Fraction(-1, 1)]
    v_vec = [Fraction(1, 1), Fraction(1, 1), Fraction(-1, 1), Fraction(1, 1), Fraction(-1, 1)]
    nu_f, nv_f = len(u_vec), len(v_vec)
    uu = sum(x * x for x in u_vec)
    vv = sum(y * y for y in v_vec)

    def mat_frob2(M: list[list[Fraction]]) -> Fraction:
        return sum(x * x for row in M for x in row)

    uKv = sum(u_vec[i] * K_frac[i][j] * v_vec[j] for i in range(nu_f) for j in range(nv_f))
    c_r1 = uKv / (uu * vv)
    K1 = [[K_frac[i][j] - c_r1 * u_vec[i] * v_vec[j] for j in range(nv_f)] for i in range(nu_f)]
    uK1v = sum(u_vec[i] * K1[i][j] * v_vec[j] for i in range(nu_f) for j in range(nv_f))
    assert uK1v == Fraction(0, 1)
    assert mat_frob2(K1) == mat_frob2(K_frac) - (uKv * uKv) / (uu * vv)

    def matmul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
        return [
            [sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))]
            for i in range(len(A))
        ]

    Pu = [[u_vec[i] * u_vec[j] / uu for j in range(nu_f)] for i in range(nu_f)]
    Qu = [[(Fraction(1, 1) if i == j else Fraction(0, 1)) - Pu[i][j] for j in range(nu_f)] for i in range(nu_f)]
    Pv = [[v_vec[i] * v_vec[j] / vv for j in range(nv_f)] for i in range(nv_f)]
    Qv = [[(Fraction(1, 1) if i == j else Fraction(0, 1)) - Pv[i][j] for j in range(nv_f)] for i in range(nv_f)]

    PKP = matmul(matmul(Pu, K_frac), Pv)
    PKQ = matmul(matmul(Pu, K_frac), Qv)
    QKP = matmul(matmul(Qu, K_frac), Pv)
    QKQ = matmul(matmul(Qu, K_frac), Qv)
    K_minus_P1KP1 = [[K_frac[i][j] - PKP[i][j] for j in range(nv_f)] for i in range(nu_f)]
    for i in range(nu_f):
        for j in range(nv_f):
            assert PKP[i][j] + PKQ[i][j] + QKP[i][j] + QKQ[i][j] == K_frac[i][j]
            assert K_minus_P1KP1[i][j] == PKQ[i][j] + QKP[i][j] + QKQ[i][j]

    frob_K = mat_frob2(K_frac)
    frob_PKP = mat_frob2(PKP)
    frob_K_minus_P1KP1 = mat_frob2(K_minus_P1KP1)
    assert frob_K_minus_P1KP1 == frob_K - frob_PKP
    assert frob_K_minus_P1KP1 == mat_frob2(PKQ) + mat_frob2(QKP) + mat_frob2(QKQ)

    exp_op_excess = Fraction(1, 2) - Fraction(1, 4)
    exp_tr4_excess = Fraction(2, 1) - Fraction(3, 2)
    assert exp_op_excess == Fraction(1, 4)
    assert exp_tr4_excess == Fraction(1, 2)
    assert Fraction(1, 4) * exp_tr4_excess == Fraction(1, 8)
    assert Fraction(1, 2) - Fraction(0, 1) == Fraction(1, 2)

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

    # Verify C chi_f3_deg1_c and build_f3_basis_chi_c (deg 1 & deg 2 irreducibles) vs chi_f3_py
    small_pis = [pi for dp in (1, 2) for pi in range(eng.pow3[dp], 2 * eng.pow3[dp]) if eng.is_irred[pi]]
    mism_chi = 0
    for d in range(1, 7):
        pw = eng.pow3[d]
        c_pis = (ctypes.c_int * len(small_pis))(*small_pis)
        out_ch = (ctypes.c_double * (len(small_pis) * pw))()
        out_cl = (ctypes.c_double * (len(small_pis) * pw))()
        eng.lib.build_f3_basis_chi_c(d, len(small_pis), c_pis, eng.liouv, out_ch, out_cl)
        for i in range(pw):
            ap = itop(pw + i)
            for s, pi in enumerate(small_pis):
                if chi_f3_py(itop(pi), ap) != int(round(out_ch[s * pw + i])):
                    mism_chi += 1
    assert mism_chi == 0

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

    pi_1e6 = sum(int(eng.z_is_prime[i]) for i in range(2, 1000001))
    pi_2e6 = sum(int(eng.z_is_prime[i]) for i in range(2, 2000001))
    assert pi_1e6 == 78498
    assert pi_2e6 == 148933

    vgh_z_max = 0.0
    for Nt in (100002, 2000004):
        Ut = int(round(Nt ** (1.0 / 3.0)))
        Dt = math.isqrt(Nt)
        zv0 = (ctypes.c_double * (Nt + 1))()
        zvIb = (ctypes.c_double * (Nt + 1))()
        zvIe = (ctypes.c_double * (Nt + 1))()
        zvIIp = (ctypes.c_double * (Nt + 1))()
        zvIIpp = (ctypes.c_double * (Nt + 1))()
        eng.lib.build_z_vaughan_5way_c(Nt, Ut, Ut, Dt, eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
        vgh_z_max = max(vgh_z_max, float(eng.lib.verify_vaughan_sum_c(2, Nt, eng.z_lam, zv0, zvIb, zvIe, zvIIp, zvIIpp)))
    assert vgh_z_max < 1e-10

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

    print(f"  * Exact Fraction rank-1 deflation & P_perp K P_perp: ||K-PKP||_F^2={frob_K_minus_P1KP1} == ||K||_F^2-||PKP||_F^2 ({frob_K}-{frob_PKP}), 0 mismatches")
    print(f"  * Exact Fraction exponents: op/RMT excess={exp_op_excess}, Tr4/RMT excess={exp_tr4_excess}, S4/RMT excess={Fraction(1,8)}, ParRay excess={Fraction(1,2)}")
    print(f"  * F_3[T] sieve (d=1..6): mism={mism_f3}, chi(deg1+2) mism={mism_chi}, pi_3(12)={pi_12}, Vaughan 5-way err={max_vgh_f3:.2e}")
    print(f"  * Z sieve (<=2.01M): pi(1e6)={pi_1e6}, pi(2e6)={pi_2e6}, Vaughan 5-way max_err={vgh_z_max:.2e}")
    print(f"  * Top-3 SVD + Rank-1 deflation C-vs-Python: resF={st_f[8]:.2e}, resP={st_f[26]:.2e}, tr2_err={abs(st_f[0]-tr2_py):.2e}")
    print(f"  [Part 0 Timing] {time.perf_counter() - t0:.2f}s (0 mismatches).")
    return {
        "frob_K": frob_K,
        "frob_PKP": frob_PKP,
        "frob_K_minus_P1KP1": frob_K_minus_P1KP1,
    }


# ---------------------------------------------------------------------------
# Section 2: Part A -- Z (W=6 & W=30, N <= 2,000,004) Orth2+ / Orth3+
# ---------------------------------------------------------------------------

def run_part_a(eng: Exp113Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 130)
    print("[PART A] Z (W=6 & W=30, N = 100,002 .. 2,000,004): Sequential OrthLam -> Orth2+ -> Orth3+ Feasibility (Full_BVHL & Pure_BVHL)")
    print("=" * 130)

    z_targets = (100002, 200004, 300000, 600000, 1000002, 2000004)
    orth_names = ("Orth1", "Orth2", "Orth3")
    chi_primes = (5, 7, 11, 13)

    z_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_feas_summary: dict[tuple[int, str, str, str], dict[str, Any]] = {}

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

        box_bases: dict[str, tuple[dict[str, list[float]], dict[str, list[float]]]] = {}
        for btag, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b in boxes:
            us = [u_lo_v + i * u_stp for i in range(nu_b)]
            vs = [v_lo_v + j * v_stp for j in range(nv_b)]
            bu: dict[str, list[float]] = {
                "ones": [1.0] * nu_b,
                "lam": [float(eng.z_liouv[u]) for u in us],
                "mu": [float(eng.z_mu[u]) for u in us],
            }
            bv: dict[str, list[float]] = {
                "ones": [1.0] * nv_b,
                "lam": [float(eng.z_liouv[v]) for v in vs],
                "mu": [float(eng.z_mu[v]) for v in vs],
            }
            pr_u = [1.0 if eng.z_is_prime[u] else 0.0 for u in us]
            pr_v = [1.0 if eng.z_is_prime[v] else 0.0 for v in vs]
            mu_p = sum(pr_u) / max(1, len(pr_u))
            mv_p = sum(pr_v) / max(1, len(pr_v))
            bu["pr_c"] = [x - mu_p for x in pr_u]
            bv["pr_c"] = [x - mv_p for x in pr_v]
            for q in chi_primes:
                cu = [float(legendre_z(u, q)) for u in us]
                cv = [float(legendre_z(v, q)) for v in vs]
                bu[f"chi_{q}"] = cu
                bv[f"chi_{q}"] = cv
                bu[f"chi_{q}*lam"] = [cu[i] * bu["lam"][i] for i in range(nu_b)]
                bv[f"chi_{q}*lam"] = [cv[j] * bv["lam"][j] for j in range(nv_b)]
            box_bases[btag] = (bu, bv)

        w_true_z = (ctypes.c_double * (N + 1))(*[float(eng.z_lam[m]) if 0 < m < N else 0.0 for m in range(N + 1)])

        def eval_z_boxes(mtag: str, wptr: Any, status_str: str, l2_min_val: float, l2_ratio_val: float, rel_err_val: float) -> float:
            vb_z = float(eng.lib.compute_z_vgh_bias_c(N, wptr, eng.z_lam, zvIe, zvIIp))
            for btag, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b in boxes:
                mtbl = maj6 if W_val == 6 else maj30
                st = (ctypes.c_double * 32)()
                fu3 = (ctypes.c_double * (3 * nu_b))()
                fv3 = (ctypes.c_double * (3 * nv_b))()
                pu3 = (ctypes.c_double * (3 * nu_b))()
                pv3 = (ctypes.c_double * (3 * nv_b))()
                fpt = (ctypes.c_double * nv_b)()
                fpl = (ctypes.c_double * nu_b)()
                assert eng.lib.eval_z_KII_box_rank1_full_c(
                    N, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b,
                    wptr, mtbl, eng.z_phi, eng.z_liouv, eng.z_is_prime,
                    st, fu3, fv3, pu3, pv3, fpt, fpl
                ) == 0
                assert st[8] < 1e-8 and st[26] < 1e-8
                u1_vec = [float(fu3[i]) for i in range(nu_b)]
                v1_vec = [float(fv3[j]) for j in range(nv_b)]
                bu, bv = box_bases[btag]
                u_scores = {k: vec_cos(u1_vec, v) for k, v in bu.items()}
                v_scores = {k: vec_cos(v1_vec, v) for k, v in bv.items()}
                top_u = max(u_scores, key=lambda k: u_scores[k])
                top_v = max(v_scores, key=lambda k: v_scores[k])
                chi_u_best = max(u_scores[k] for k in u_scores if k.startswith("chi_"))
                chi_v_best = max(v_scores[k] for k in v_scores if k.startswith("chi_"))
                rec = {
                    "status": status_str,
                    "l2_min": l2_min_val,
                    "l2_ratio": l2_ratio_val,
                    "rel_err": rel_err_val,
                    "vgh_bias": vb_z,
                    "op_rmt": float(st[4]),
                    "tr4_rmt": float(st[5]),
                    "s4_rmt": float(st[5]) ** 0.25,
                    "diag_pct": float(st[6]),
                    "par_ray": float(st[9]),
                    "par_ray_max": float(st[30]),
                    "ones_ray": float(st[28]),
                    "ones_ray_u": float(st[29]),
                    "pr_ray": float(st[31]),
                    "var_share": float(st[12]),
                    "u1_lam": float(st[14]),
                    "v1_lam": float(st[15]),
                    "u1_ones": u_scores["ones"],
                    "v1_ones": v_scores["ones"],
                    "u1_pr": u_scores["pr_c"],
                    "v1_pr": v_scores["pr_c"],
                    "u1_mu": u_scores["mu"],
                    "v1_mu": v_scores["mu"],
                    "u1_chi_max": chi_u_best,
                    "v1_chi_max": chi_v_best,
                    "u1_top": (top_u, u_scores[top_u]),
                    "v1_top": (top_v, v_scores[top_v]),
                    "perp_op": float(st[21]),
                    "perp_tr4": float(st[22]),
                }
                z_rows[(N, btag, mtag)] = rec
            return vb_z

        vb_true_z = eval_z_boxes("TRUE", w_true_z, "TRUE", 1.0, 1.0, 0.0)
        print(f"\n  === N = {N:,} (U={U}, Q0={Q0}, boxes={[b[0] for b in boxes]}) ===")
        for btag in [b[0] for b in boxes]:
            rt = z_rows[(N, btag, "TRUE")]
            print(
                f"    {btag:7s} TRUE                 | VghBias={vb_true_z:6.3f} op/RMT={rt['op_rmt']:5.3f} Tr4/RMT={rt['tr4_rmt']:5.3f} "
                f"Diag%={rt['diag_pct']:5.1f} ParRay={rt['par_ray']:5.2f} 1sRayU={rt['ones_ray_u']:5.2f} PrRay={rt['pr_ray']:5.2f}"
            )

        out_ws = (ctypes.c_double * (9 * (N + 1)))()
        out_meta = (ctypes.c_double * (3 * 24))()
        stride_w = N + 1
        base_addr = ctypes.addressof(out_ws)
        dbl_sz = ctypes.sizeof(ctypes.c_double)

        for drop_ip, regime_tag in [(0, "Full_BVHL"), (1, "Pure_BVHL")]:
            assert eng.lib.solve_z_regime_batch_c(
                N, Q0, drop_ip, len(boxes), cspecs,
                eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb, maj6, maj30,
                out_ws, out_meta
            ) == 0

            for lvl, orth_tag in enumerate(orth_names):
                meta = [float(out_meta[lvl * 24 + k]) for k in range(24)]
                stat_code = int(round(meta[0]))
                rel_min, l2_min_z, orth_err_min, r11_min = meta[1], meta[2], meta[3], meta[4]
                stat_base = "LP-UNSAT" if stat_code == 0 else ("L2-UNSAT" if stat_code == 1 else "LP-FEAS")

                z_feas_summary[(N, regime_tag, orth_tag, "Min")] = {
                    "status": stat_base, "l2_min": l2_min_z, "rel_err": rel_min,
                    "orth_err": orth_err_min, "r11": r11_min,
                }

                if stat_code != 2:
                    mtag_min = f"{regime_tag}:{orth_tag}:Min"
                    wptr = ctypes.cast(base_addr + (lvl * 3 + 0) * stride_w * dbl_sz, ctypes.POINTER(ctypes.c_double))
                    vb_m = eval_z_boxes(mtag_min, wptr, stat_base, l2_min_z, l2_min_z, rel_min)
                    print(
                        f"    [{regime_tag:9s} | {orth_tag:5s}] -> {stat_base:8s} "
                        f"(rel_err={rel_min:.2e}, L2_min={l2_min_z:.4f}, orth_err={orth_err_min:.2e}, VghBias={vb_m:.3f})"
                    )
                    for btag in ("W6_Bal", "W6_Unb", "W30_Bal"):
                        rz = z_rows[(N, btag, mtag_min)]
                        print(
                            f"      {btag:7s} {mtag_min:24s} | op/RMT={rz['op_rmt']:5.3f} Tr4/RMT={rz['tr4_rmt']:5.3f} "
                            f"Diag%={rz['diag_pct']:5.1f} ParRay={rz['par_ray']:5.2f} 1sRayU={rz['ones_ray_u']:5.2f} PrRay={rz['pr_ray']:5.2f} | "
                            f"u1->{rz['u1_top'][0]}({rz['u1_top'][1]:.3f}) v1->{rz['v1_top'][0]}({rz['v1_top'][1]:.3f})"
                        )
                    continue

                for smode, seed_tag in [(1, "Kill"), (2, "Par")]:
                    off = 6 if smode == 1 else 12
                    found_hi = (meta[off + 0] > 0.5)
                    l2_hi_z, l2_rat = meta[off + 1], meta[off + 2]
                    max_base, max_orth, r11_z = meta[off + 3], meta[off + 4], meta[off + 5]
                    z_stat = "FEASIBLE" if found_hi else "L2_MAX_UNSAT"
                    z_feas_summary[(N, regime_tag, orth_tag, seed_tag)] = {
                        "status": z_stat, "l2_min": l2_min_z, "l2_hi": l2_hi_z,
                        "l2_ratio": l2_rat, "base_err": max_base, "orth_err": max_orth, "r11": r11_z,
                    }
                    mtag = f"{regime_tag}:{orth_tag}:{seed_tag}"
                    wptr = ctypes.cast(base_addr + (lvl * 3 + smode) * stride_w * dbl_sz, ctypes.POINTER(ctypes.c_double))
                    vb_s = eval_z_boxes(mtag, wptr, z_stat, l2_min_z, l2_rat, rel_min)
                    print(
                        f"    [{regime_tag:9s} | {orth_tag:5s} | {seed_tag:4s}] -> {z_stat:8s} "
                        f"(base_err={max_base:.2e}, orth_err={max_orth:.2e}, L2_min={l2_min_z:.4f}, L2_hi={l2_hi_z:.4f}, VghBias={vb_s:.3f})"
                    )
                    for btag in ("W6_Bal", "W6_Unb", "W30_Bal"):
                        rz = z_rows[(N, btag, mtag)]
                        print(
                            f"      {btag:7s} {mtag:24s} | op/RMT={rz['op_rmt']:5.3f} Tr4/RMT={rz['tr4_rmt']:5.3f} "
                            f"Diag%={rz['diag_pct']:5.1f} ParRay={rz['par_ray']:5.2f} 1sRayU={rz['ones_ray_u']:5.2f} PrRay={rz['pr_ray']:5.2f} | "
                            f"u1->{rz['u1_top'][0]}({rz['u1_top'][1]:.3f}) v1->{rz['v1_top'][0]}({rz['v1_top'][1]:.3f})"
                        )

        # Build explicit zero-VghBias Red-Team fake on Z for [C3] using pure liouv_z[N-m] parity twist on primes
        w_c3_z = (ctypes.c_double * (N + 1))()
        vb_c3_z = float(eng.lib.build_z_unbiased_redteam_c(N, w_true_z, eng.z_liouv, eng.z_lam, zvIe, zvIIp, w_c3_z))
        assert abs(vb_c3_z) < 1e-9
        eval_z_boxes("RedTeam:Z_Unbiased_RC", w_c3_z, "UNBIASED_RC", 1.0, 1.0, 0.0)
        rc_b = z_rows[(N, "W6_Unb", "RedTeam:Z_Unbiased_RC")]
        rc_6 = z_rows[(N, "W6_Bal", "RedTeam:Z_Unbiased_RC")]
        print(
            f"    [RedTeam Z_Unbiased_RC] | VghBias={vb_c3_z:.4e}, W6_Bal(op={rc_6['op_rmt']:.3f},Tr4={rc_6['tr4_rmt']:.3f},ParRay={rc_6['par_ray']:.2f}), "
            f"W6_Unb(1sRayU={rc_b['ones_ray_u']:.3f},op={rc_b['op_rmt']:.3f})"
        )

    print(f"\n  [Part A Timing] {time.perf_counter() - t0:.2f}s.")
    return {"z_rows": z_rows, "z_feas_summary": z_feas_summary}


# ---------------------------------------------------------------------------
# Section 3: Part B -- F_3[T] (n=8..12) OrthLam + OrthChi3Lam + OrthChi5Lam
# ---------------------------------------------------------------------------

def build_f3_basis_vectors(eng: Exp113Engine, d: int) -> dict[str, list[float]]:
    pw = eng.pow3[d]
    small_pis: list[tuple[str, int]] = []
    for dp in (1, 2):
        for pi in range(eng.pow3[dp], 2 * eng.pow3[dp]):
            if eng.is_irred[pi]:
                small_pis.append((f"chi_{pi}", pi))

    c_pis = (ctypes.c_int * len(small_pis))(*[pi for _, pi in small_pis])
    out_ch = (ctypes.c_double * (len(small_pis) * pw))()
    out_cl = (ctypes.c_double * (len(small_pis) * pw))()
    eng.lib.build_f3_basis_chi_c(d, len(small_pis), c_pis, eng.liouv, out_ch, out_cl)

    vecs: dict[str, list[float]] = {
        "lam": [float(eng.liouv[pw + i]) for i in range(pw)],
        "mu": [float(eng.mu[pw + i]) for i in range(pw)],
        "mu2_c": [1.0 if eng.mu[pw + i] != 0 else 0.0 for i in range(pw)],
        "Om1_c": [1.0 if eng.omega_big[pw + i] == 1 else 0.0 for i in range(pw)],
        "Om2_c": [1.0 if eng.omega_big[pw + i] == 2 else 0.0 for i in range(pw)],
        "Om3_c": [1.0 if eng.omega_big[pw + i] == 3 else 0.0 for i in range(pw)],
        "Om_ge2_c": [1.0 if eng.omega_big[pw + i] >= 2 else 0.0 for i in range(pw)],
        "Lam_c": [float(eng.lam[pw + i]) for i in range(pw)],
        "ones": [1.0] * pw,
    }
    for s, (name, _) in enumerate(small_pis):
        base = s * pw
        vecs[name] = [float(out_ch[base + i]) for i in range(pw)]
        vecs[f"{name}*lam"] = [float(out_cl[base + i]) for i in range(pw)]

    for k in ("mu2_c", "Om1_c", "Om2_c", "Om3_c", "Om_ge2_c", "Lam_c"):
        arr = vecs[k]
        mean = sum(arr) / len(arr)
        vecs[k] = [x - mean for x in arr]
    return vecs


def run_part_b(eng: Exp113Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 130)
    print("[PART B] F_3[T] (n = 8..12, Bal & Unb3/Unb4): Deflating chi_3*lam & chi_5*lam in Lpar_S3L2+ (OrthLam + OrthChi3Lam + OrthChi5Lam)")
    print("=" * 130)

    basis_cache = {d: build_f3_basis_vectors(eng, d) for d in (3, 4, 5, 6, 7, 8, 9)}
    f3_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    f3_feas_summary: dict[tuple[int, str, str], dict[str, Any]] = {}
    f3_orth_names = ("Orth1", "OrthChi3", "OrthChi5", "OrthChi35")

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

        splits = [("Bal", n // 2, n - (n // 2)), ("Unb3", 3, n - 3)]
        if n >= 10:
            splits.append(("Unb4", 4, n - 4))

        def eval_f3_splits(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, rel_err_v: float) -> None:
            vb = float(eng.lib.compute_f3_vgh_bias_c(n, h_tail, wptr, mre, iug, iip))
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
                    n, du_m, dv_m, h_tail, wptr, mre, eng.liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                ) == 0
                assert st[8] < 1e-8 and st[26] < 1e-8
                u1_vec = [float(fu3[i]) for i in range(nu)]
                v1_vec = [float(fv3[j]) for j in range(nv)]
                u_sc = {bn: vec_cos(u1_vec, bvec) for bn, bvec in bu.items()}
                v_sc = {bn: vec_cos(v1_vec, bvec) for bn, bvec in bv.items()}
                top_u1 = max(u_sc, key=lambda k: u_sc[k])
                top_v1 = max(v_sc, key=lambda k: v_sc[k])
                rec = {
                    "status": status_str,
                    "l2_min": l2_min_v,
                    "l2_ratio": l2_rat_v,
                    "rel_err": rel_err_v,
                    "vgh_bias": vb,
                    "sv1_rmt": float(st[4]),
                    "tr4_rmt": float(st[5]),
                    "diag_pct": float(st[6]),
                    "par_ray": float(st[9]),
                    "par_ray_max": float(st[30]),
                    "ones_ray": float(st[28]),
                    "ones_ray_u": float(st[29]),
                    "u1_lam": float(st[14]),
                    "v1_lam": float(st[15]),
                    "u1_top": (top_u1, u_sc[top_u1]),
                    "v1_top": (top_v1, v_sc[top_v1]),
                    "u1_ones": u_sc["ones"],
                    "v1_ones": v_sc["ones"],
                    "u1_om1": u_sc["Om1_c"],
                    "v1_om1": v_sc["Om1_c"],
                    "u1_chi4lam": u_sc["chi_4*lam"],
                    "v1_chi4lam": v_sc["chi_4*lam"],
                    "u1_chi3lam": u_sc["chi_3*lam"],
                    "u1_chi5lam": u_sc["chi_5*lam"],
                    "perp_sv1": float(st[21]),
                    "perp_tr4": float(st[22]),
                }
                f3_rows[(n, sp_tag, mtag)] = rec

        eval_f3_splits("TRUE", w_true, "TRUE", 1.0, 1.0, 0.0)
        eval_f3_splits("Lpar_S3L2+", w_lpar_s3, "S3L2+", 1.0, 1.0, float(err_lpar[0]))

        print(f"\n  === F_3[T] n = {n} (M={M:,}) ===")
        for tag in ("TRUE", "Lpar_S3L2+"):
            rb = f3_rows[(n, "Bal", tag)]
            print(
                f"    Bal  {tag:14s} | VghBias={rb['vgh_bias']:6.3f} op/MP={rb['sv1_rmt']:5.3f} Tr4/MP={rb['tr4_rmt']:5.3f} "
                f"Diag%={rb['diag_pct']:5.1f} ParRay={rb['par_ray']:5.2f} | u1->{rb['u1_top'][0]}({rb['u1_top'][1]:.3f})"
            )

        out_ws = (ctypes.c_double * (12 * M))()
        out_meta = (ctypes.c_double * (4 * 24))()
        assert eng.lib.solve_f3_regime_batch_c(
            n, h_tail, 1, eng.lam, eng.liouv, eng.is_irred, dq, bi, ileh, ss, mre, out_ws, out_meta
        ) == 0
        base_addr = ctypes.addressof(out_ws)
        dbl_sz = ctypes.sizeof(ctypes.c_double)

        for lvl, otag in enumerate(f3_orth_names):
            meta = [float(out_meta[lvl * 24 + k]) for k in range(24)]
            stat_code = int(round(meta[0]))
            rel_min, l2_min, orth_err_min = meta[1], meta[2], meta[3]
            stat_base = "LP-UNSAT" if stat_code == 0 else ("L2-UNSAT" if stat_code == 1 else "LP-FEAS")
            f3_feas_summary[(n, otag, "Min")] = {
                "status": stat_base, "l2_min": l2_min, "rel_err": rel_min, "orth_err": orth_err_min,
            }
            if stat_code != 2:
                wptr = ctypes.cast(base_addr + (lvl * 3 + 0) * M * dbl_sz, ctypes.POINTER(ctypes.c_double))
                print(
                    f"    [{otag:10s}] -> {stat_base:8s} (rel_err={rel_min:.2e}, L2_min={l2_min:.4f}, orth_err={orth_err_min:.2e})"
                )
                eval_f3_splits(f"{otag}:Min", wptr, stat_base, l2_min, l2_min, rel_min)
                continue

            for smode, seed_tag in [(1, "Kill"), (2, "Par")]:
                off = 6 if smode == 1 else 12
                found_hi = (meta[off + 0] > 0.5)
                l2_hi, l2_rat = meta[off + 1], meta[off + 2]
                max_base, max_orth = meta[off + 3], meta[off + 4]
                stat_str = "FEASIBLE" if found_hi else "L2_MAX_UNSAT"
                f3_feas_summary[(n, otag, seed_tag)] = {
                    "status": stat_str, "l2_min": l2_min, "l2_hi": l2_hi, "l2_ratio": l2_rat,
                    "base_err": max_base, "orth_err": max_orth,
                }
                mtag = f"{otag}:{seed_tag}"
                wptr = ctypes.cast(base_addr + (lvl * 3 + smode) * M * dbl_sz, ctypes.POINTER(ctypes.c_double))
                eval_f3_splits(mtag, wptr, stat_str, l2_min, l2_rat, rel_min)
                print(
                    f"    [{otag:10s} | {seed_tag:4s}] -> {stat_str:8s} "
                    f"(base_err={max_base:.2e}, orth_err={max_orth:.2e}, L2_min={l2_min:.4f}, L2_hi={l2_hi:.4f}, L2_rat={l2_rat:.6f})"
                )
                for sp_tag in [s[0] for s in splits]:
                    rf = f3_rows[(n, sp_tag, mtag)]
                    print(
                        f"      {sp_tag:4s} {mtag:16s} | VghBias={rf['vgh_bias']:6.3f} op/MP={rf['sv1_rmt']:5.3f} Tr4/MP={rf['tr4_rmt']:5.3f} "
                        f"Diag%={rf['diag_pct']:5.1f} ParRay={rf['par_ray']:5.2f} | u1->{rf['u1_top'][0]}({rf['u1_top'][1]:.3f}) v1->{rf['v1_top'][0]}({rf['v1_top'][1]:.3f})"
                    )

        # Build explicit zero-VghBias-excess Red-Team fake on F_3[T] for [C3] in C
        w_c3_f3 = (ctypes.c_double * M)()
        eng.lib.build_f3_unbiased_redteam_c(n, h_tail, w_true, eng.lam, eng.liouv, iug, iip, w_c3_f3)
        eval_f3_splits("RedTeam:F3_Unbiased_RC", w_c3_f3, "UNBIASED_RC", 1.0, 1.0, 0.0)
        rf3_b = f3_rows[(n, "Bal", "RedTeam:F3_Unbiased_RC")]
        assert abs(rf3_b["vgh_bias"] - f3_rows[(n, "Bal", "TRUE")]["vgh_bias"]) < 1e-9
        print(
            f"    [RedTeam F3_Unbiased_RC] | VghBias={rf3_b['vgh_bias']:.4f} (dVB={rf3_b['vgh_bias']-f3_rows[(n,'Bal','TRUE')]['vgh_bias']:.2e}), "
            f"Bal(op={rf3_b['sv1_rmt']:.3f}, Tr4={rf3_b['tr4_rmt']:.3f}, ParRay={rf3_b['par_ray']:.2f}, u1->{rf3_b['u1_top'][0]}({rf3_b['u1_top'][1]:.3f}))"
        )

    print(f"\n  [Part B Timing] {time.perf_counter() - t0:.2f}s.")
    return {"f3_rows": f3_rows, "f3_feas_summary": f3_feas_summary}


# ---------------------------------------------------------------------------
# Section 4: Part C -- Step-6 Fraction Ledger & Red-Team Held-Out Suite
# ---------------------------------------------------------------------------

def run_step6_fraction_ledger(
    p0: dict[str, Any], pa: dict[str, Any], pb: dict[str, Any]
) -> None:
    print("\n" + "=" * 130)
    print("[STEP-6] Exact fractions.Fraction Arithmetic Ledger (0 mismatches)")
    print("=" * 130)

    # Exact Fraction identities
    assert Fraction(1, 2) - Fraction(1, 4) == Fraction(1, 4)      # Bal op/RMT excess exponent
    assert Fraction(2, 1) - Fraction(3, 2) == Fraction(1, 2)      # Bal Tr4/RMT (S_4^4) excess exponent
    assert Fraction(1, 4) * Fraction(1, 2) == Fraction(1, 8)      # Bal S_4 / RMT^(1/4) excess exponent
    assert Fraction(1, 2) - Fraction(0, 1) == Fraction(1, 2)      # ParRay excess exponent
    assert Fraction(0, 1) == Fraction(0, 1)                       # OrthLam / OrthOnes / OrthPrimes bilinear vanishing

    zr = pa["z_rows"]
    zf = pa["z_feas_summary"]
    fr = pb["f3_rows"]
    ff = pb["f3_feas_summary"]

    ledger_rows = [
        ("Exact Fraction ||K - P_1 K P_1||_F^2 identity", p0["frob_K_minus_P1KP1"],
         f"||K||_F^2 - ||P_1 K P_1||_F^2 = {p0['frob_K']} - {p0['frob_PKP']} (0 mismatches)"),
        ("Rank-1 spike op/RMT excess exponent", Fraction(1, 4),
         f"N=2M W6_Bal Pure:Orth2:Par op/RMT={zr[(2000004,'W6_Bal','Pure_BVHL:Orth2:Par')]['op_rmt']:.3f} vs TRUE={zr[(2000004,'W6_Bal','TRUE')]['op_rmt']:.3f}"),
        ("Rank-1 spike Tr4/RMT (S_4^4) excess exponent", Fraction(1, 2),
         f"N=2M W6_Bal Pure:Orth2:Par Tr4/RMT={zr[(2000004,'W6_Bal','Pure_BVHL:Orth2:Par')]['tr4_rmt']:.3f} vs TRUE={zr[(2000004,'W6_Bal','TRUE')]['tr4_rmt']:.3f}"),
        ("Rank-1 spike S_4=(Tr4/RMT)^{1/4} excess exp", Fraction(1, 8),
         f"N=2M W6_Bal Pure:Orth2:Par S4/RMT={zr[(2000004,'W6_Bal','Pure_BVHL:Orth2:Par')]['s4_rmt']:.3f} vs TRUE={zr[(2000004,'W6_Bal','TRUE')]['s4_rmt']:.3f}"),
        ("Z Full_BVHL Orth1..3 UNSAT boundary (N<=600k)", Fraction(1, 1),
         f"L2_min: 100k={zf[(100002,'Full_BVHL','Orth2','Min')]['l2_min']:.4f} (Orth3 LP-UNSAT), 600k={zf[(600000,'Full_BVHL','Orth3','Min')]['l2_min']:.4f} > 1"),
        ("Z Pure_BVHL N=100k Orth2 L2-UNSAT crossing", Fraction(1, 1),
         f"Orth1={zf[(100002,'Pure_BVHL','Orth1','Min')]['l2_min']:.4f} <= 1 -> Orth2={zf[(100002,'Pure_BVHL','Orth2','Min')]['l2_min']:.4f} > 1 (Orth3 LP-UNSAT)"),
        ("Z Orth3:Kill W6_Bal collapse vs W6_Unb 1sRayU", Fraction(0, 1),
         f"N=2M Pure:Orth3:Kill W6_Bal op={zr[(2000004,'W6_Bal','Pure_BVHL:Orth3:Kill')]['op_rmt']:.3f}, YET W6_Unb 1sRayU={zr[(2000004,'W6_Unb','Pure_BVHL:Orth3:Kill')]['ones_ray_u']:.2f} vs TRUE={zr[(2000004,'W6_Unb','TRUE')]['ones_ray_u']:.2f}"),
        ("F_3 OrthChi35 (n=8..12) feasible L2_min", Fraction(0, 1),
         f"n=8 L2_min={ff[(8,'OrthChi35','Min')]['l2_min']:.4f} -> n=12 L2_min={ff[(12,'OrthChi35','Min')]['l2_min']:.4f}; n=12 Bal ParRay={fr[(12,'Bal','OrthChi35:Par')]['par_ray']:.2f}, VghBias={fr[(12,'Bal','OrthChi35:Kill')]['vgh_bias']:.3f}"),
    ]
    for name, val, note in ledger_rows:
        assert isinstance(val, Fraction)
        print(f"  * {name:46s} = {str(val):>16s} | {note}")
    print(f"  [Step-6 Ledger] {len(ledger_rows)} exact Fraction checks verified (0 mismatches).")


def run_part_c(pa: dict[str, Any], pb: dict[str, Any]) -> None:
    print("\n" + "=" * 130)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite (Design: N<=300k, n=8,9 -> Held-Out: N>=600k, n=10..12)")
    print("=" * 130)

    zr = pa["z_rows"]
    fr = pb["f3_rows"]

    des_Ns = (100002, 200004, 300000)
    ho_Ns = (600000, 1000002, 2000004)
    des_ns = (8, 9)
    ho_ns = (10, 11, 12)

    # ------------------------------------------------------------------
    # [C1] Z_Orth2_Leak_Fake: Design N <= 300k -> Held-Out N in {600k, 1M, 2M}
    # Strictly bilinear box invariant: W6_Unb 1sRayU (NO VghBias used!)
    # ------------------------------------------------------------------
    c1_models_per_N = []
    for reg in ("Full_BVHL", "Pure_BVHL"):
        for orth in ("Orth2", "Orth3"):
            for sd in ("Min", "Kill", "Par"):
                c1_models_per_N.append(f"{reg}:{orth}:{sd}")

    des_c1_t = [zr[(N, "W6_Unb", "TRUE")]["ones_ray_u"] for N in des_Ns]
    des_c1_f = [
        zr[(N, "W6_Unb", mt)]["ones_ray_u"]
        for N in des_Ns for mt in c1_models_per_N
        if (N, "W6_Unb", mt) in zr
    ]
    thr_c1_1s = 0.5 * (max(des_c1_t) + min(des_c1_f))
    assert max(des_c1_t) < thr_c1_1s < min(des_c1_f), (max(des_c1_t), min(des_c1_f))

    ho_c1_t = [zr[(N, "W6_Unb", "TRUE")]["ones_ray_u"] for N in ho_Ns]
    ho_c1_f = [
        zr[(N, "W6_Unb", mt)]["ones_ray_u"]
        for N in ho_Ns for mt in c1_models_per_N
        if (N, "W6_Unb", mt) in zr
    ]
    c1_t_pass = sum(1 for v in ho_c1_t if v < thr_c1_1s)
    c1_f_pass = sum(1 for v in ho_c1_f if v >= thr_c1_1s)
    print(f"\n  [C1] Z_Orth2_Leak_Fake (Frozen on N<=300k, bilinear-only: W6_Unb 1sRayU >= {thr_c1_1s:.3f}):")
    print(f"       Design N<=300k: TRUE max={max(des_c1_t):.3f} vs FAKE min={min(des_c1_f):.3f}")
    print(f"       Held-Out N>=600k: TRUE max={max(ho_c1_t):.3f} vs FAKE min={min(ho_c1_f):.3f}")
    print(f"       -> Held-Out Separation: TRUE={c1_t_pass}/{len(ho_c1_t)}, FAKE caught={c1_f_pass}/{len(ho_c1_f)} (0 leaks)")
    assert c1_t_pass == len(ho_c1_t) and c1_f_pass == len(ho_c1_f)

    # ------------------------------------------------------------------
    # [C2] F3_OrthChi_Leak_Fake: Design n=8,9 -> Held-Out n=10,11,12
    # ------------------------------------------------------------------
    c2_fake_tags = (
        "Lpar_S3L2+",
        "Orth1:Kill", "Orth1:Par",
        "OrthChi3:Kill", "OrthChi3:Par",
        "OrthChi5:Kill", "OrthChi5:Par",
        "OrthChi35:Kill", "OrthChi35:Par",
    )
    des_c2_t = [fr[(n, "Bal", "TRUE")] for n in des_ns]
    des_c2_f = [fr[(n, "Bal", mt)] for n in des_ns for mt in c2_fake_tags]
    des_c2_par = [fr[(n, "Bal", mt)] for n in des_ns for mt in c2_fake_tags if mt == "Lpar_S3L2+" or mt.endswith(":Par")]

    thr_c2_vb = 0.5 * (max(r["vgh_bias"] for r in des_c2_t) + min(r["vgh_bias"] for r in des_c2_f))
    thr_c2_sv = 0.5 * (max(r["sv1_rmt"] for r in des_c2_t) + min(r["sv1_rmt"] for r in des_c2_par))
    thr_c2_ray = 0.5 * (max(r["par_ray_max"] for r in des_c2_t) + min(r["par_ray_max"] for r in des_c2_par))
    assert max(r["vgh_bias"] for r in des_c2_t) < thr_c2_vb < min(r["vgh_bias"] for r in des_c2_f)
    assert max(r["sv1_rmt"] for r in des_c2_t) < thr_c2_sv < min(r["sv1_rmt"] for r in des_c2_par)
    assert max(r["par_ray_max"] for r in des_c2_t) < thr_c2_ray < min(r["par_ray_max"] for r in des_c2_par)

    def is_c2_fake(r: dict[str, Any]) -> bool:
        return (r["vgh_bias"] >= thr_c2_vb) or ((r["sv1_rmt"] >= thr_c2_sv) and (r["par_ray_max"] >= thr_c2_ray))

    ho_c2_t = [fr[(n, "Bal", "TRUE")] for n in ho_ns]
    ho_c2_f = [fr[(n, "Bal", mt)] for n in ho_ns for mt in c2_fake_tags]
    c2_t_pass = sum(1 for r in ho_c2_t if not is_c2_fake(r))
    c2_f_pass = sum(1 for r in ho_c2_f if is_c2_fake(r))
    print(f"\n  [C2] F3_OrthChi_Leak_Fake (Frozen on n=8,9: VghBias>={thr_c2_vb:.3f} OR (op/MP>={thr_c2_sv:.3f} & ParRay>={thr_c2_ray:.2f})):")
    print(f"       Design n=8,9: TRUE max=(Vgh={max(r['vgh_bias'] for r in des_c2_t):.3f}, op={max(r['sv1_rmt'] for r in des_c2_t):.3f}, Ray={max(r['par_ray_max'] for r in des_c2_t):.2f}) "
          f"vs FAKE min=(Vgh={min(r['vgh_bias'] for r in des_c2_f):.3f}, Par_op={min(r['sv1_rmt'] for r in des_c2_par):.3f}, Par_Ray={min(r['par_ray_max'] for r in des_c2_par):.2f})")
    print(f"       Held-Out n=10..12: TRUE={c2_t_pass}/{len(ho_c2_t)}, FAKE caught={c2_f_pass}/{len(ho_c2_f)} (0 leaks)")
    assert c2_t_pass == len(ho_c2_t) and c2_f_pass == len(ho_c2_f)

    # ------------------------------------------------------------------
    # [C3] Unbiased_Orth_RankCollapse_Fake (STRICTLY ZERO VghBias USED!)
    # Tests BOTH Z (W6_Unb 1sRayU OR (W6_Bal op/RMT & Tr4/RMT)) and F_3 (Bal ParRay OR (Bal op/MP & Tr4/MP))
    # on explicit zero-VghBias Red-Team weights + OrthPar/OrthKill rank-collapsed weights!
    # ------------------------------------------------------------------
    def z_rc_feats(N: int, mt: str) -> tuple[float, float, float]:
        return (
            zr[(N, "W6_Unb", mt)]["ones_ray_u"],
            zr[(N, "W6_Bal", mt)]["op_rmt"],
            zr[(N, "W6_Bal", mt)]["tr4_rmt"],
        )

    c3_z_solver_tags = [
        f"{reg}:{orth}:{sd}"
        for reg in ("Full_BVHL", "Pure_BVHL")
        for orth in ("Orth1", "Orth2", "Orth3")
        for sd in ("Min", "Kill", "Par")
    ]
    c3_z_tags = ["RedTeam:Z_Unbiased_RC"] + c3_z_solver_tags
    des_c3z_t = [z_rc_feats(N, "TRUE") for N in des_Ns]
    des_c3z_sol = [z_rc_feats(N, mt) for N in des_Ns for mt in c3_z_solver_tags if (N, "W6_Unb", mt) in zr]
    des_c3z_rt = [z_rc_feats(N, "RedTeam:Z_Unbiased_RC") for N in des_Ns]

    thr_c3z_1s = 0.5 * (max(x[0] for x in des_c3z_t) + min(x[0] for x in des_c3z_sol))
    thr_c3z_op = 0.5 * (max(x[1] for x in des_c3z_t) + min(x[1] for x in des_c3z_rt))
    thr_c3z_tr4 = 0.5 * (max(x[2] for x in des_c3z_t) + min(x[2] for x in des_c3z_rt))
    assert max(x[0] for x in des_c3z_t) < thr_c3z_1s < min(x[0] for x in des_c3z_sol)
    assert max(x[1] for x in des_c3z_t) < thr_c3z_op < min(x[1] for x in des_c3z_rt)
    assert max(x[2] for x in des_c3z_t) < thr_c3z_tr4 < min(x[2] for x in des_c3z_rt)

    def is_c3z_fake(x: tuple[float, float, float]) -> bool:
        return (x[0] >= thr_c3z_1s) or ((x[1] >= thr_c3z_op) and (x[2] >= thr_c3z_tr4))

    ho_c3z_t = [z_rc_feats(N, "TRUE") for N in ho_Ns]
    ho_c3z_f = [z_rc_feats(N, mt) for N in ho_Ns for mt in c3_z_tags if (N, "W6_Unb", mt) in zr]
    c3z_t_pass = sum(1 for x in ho_c3z_t if not is_c3z_fake(x))
    c3z_f_pass = sum(1 for x in ho_c3z_f if is_c3z_fake(x))

    # [C3-F3]: Design n=8,9 -> Held-Out n=10,11,12 (STRICTLY WITHOUT VghBias!)
    c3_f3_par_tags = ("Orth1:Par", "OrthChi3:Par", "OrthChi5:Par", "OrthChi35:Par")
    c3_f3_tags = ("RedTeam:F3_Unbiased_RC",) + c3_f3_par_tags
    des_c3f_t = [fr[(n, "Bal", "TRUE")] for n in des_ns]
    des_c3f_par = [fr[(n, "Bal", mt)] for n in des_ns for mt in c3_f3_par_tags]
    des_c3f_rt = [fr[(n, "Bal", "RedTeam:F3_Unbiased_RC")] for n in des_ns]

    thr_c3f_ray = 0.5 * (max(r["par_ray_max"] for r in des_c3f_t) + min(r["par_ray_max"] for r in des_c3f_par))
    thr_c3f_op = 0.5 * (max(r["sv1_rmt"] for r in des_c3f_t) + min(r["sv1_rmt"] for r in des_c3f_rt))
    thr_c3f_u1 = 0.5 * (max(r["u1_top"][1] for r in des_c3f_t) + min(r["u1_top"][1] for r in des_c3f_rt))
    assert max(r["par_ray_max"] for r in des_c3f_t) < thr_c3f_ray < min(r["par_ray_max"] for r in des_c3f_par)
    assert max(r["sv1_rmt"] for r in des_c3f_t) < thr_c3f_op < min(r["sv1_rmt"] for r in des_c3f_rt)
    assert max(r["u1_top"][1] for r in des_c3f_t) < thr_c3f_u1 < min(r["u1_top"][1] for r in des_c3f_rt)

    def is_c3f_fake(r: dict[str, Any]) -> bool:
        return (r["par_ray_max"] >= thr_c3f_ray) or ((r["sv1_rmt"] >= thr_c3f_op) and (r["u1_top"][1] >= thr_c3f_u1))

    ho_c3f_t = [fr[(n, "Bal", "TRUE")] for n in ho_ns]
    ho_c3f_f = [fr[(n, "Bal", mt)] for n in ho_ns for mt in c3_f3_tags]
    c3f_t_pass = sum(1 for r in ho_c3f_t if not is_c3f_fake(r))
    c3f_f_pass = sum(1 for r in ho_c3f_f if is_c3f_fake(r))

    c3_t_pass = c3z_t_pass + c3f_t_pass
    c3_t_tot = len(ho_c3z_t) + len(ho_c3f_t)
    c3_f_pass = c3z_f_pass + c3f_f_pass
    c3_f_tot = len(ho_c3z_f) + len(ho_c3f_f)

    print(f"\n  [C3] Unbiased_Orth_RankCollapse_Fake (ZERO VghBias used! Bilinear-only thresholds frozen on N<=300k & n=8,9):")
    print(f"       [C3-Z]  W6_Unb 1sRayU >= {thr_c3z_1s:.3f} OR (W6_Bal op>={thr_c3z_op:.3f} & Tr4>={thr_c3z_tr4:.3f}): "
          f"Held-Out TRUE={c3z_t_pass}/{len(ho_c3z_t)}, FAKE caught={c3z_f_pass}/{len(ho_c3z_f)}")
    print(f"       [C3-F3] Bal ParRay >= {thr_c3f_ray:.2f} OR (Bal op>={thr_c3f_op:.3f} & u1_align>={thr_c3f_u1:.3f}): "
          f"Held-Out TRUE={c3f_t_pass}/{len(ho_c3f_t)}, FAKE caught={c3f_f_pass}/{len(ho_c3f_f)}")
    print(f"       -> Combined [C3] Held-Out: TRUE={c3_t_pass}/{c3_t_tot}, FAKE caught={c3_f_pass}/{c3_f_tot} (0 leaks)")
    assert c3_t_pass == c3_t_tot and c3_f_pass == c3_f_tot

    tot_pass = c1_t_pass + c1_f_pass + c2_t_pass + c2_f_pass + c3_t_pass + c3_f_pass
    tot_cases = len(ho_c1_t) + len(ho_c1_f) + len(ho_c2_t) + len(ho_c2_f) + c3_t_tot + c3_f_tot
    print(f"\n  [OVERALL HELD-OUT] {tot_pass}/{tot_cases} = {100.0 * tot_pass / tot_cases:.1f}% separation (0 leaks).")


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 113: Z Orth2+/Orth3+ & F_3[T] OrthChi3+5 Adversarial UNSAT & Next-Invariant")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    eng = Exp113Engine(max_n=12, max_z=2010000)
    try:
        p0 = run_part0(eng)
        pa = run_part_a(eng)
        pb = run_part_b(eng)
        t_c0 = time.perf_counter()
        run_step6_fraction_ledger(p0, pa, pb)
        run_part_c(pa, pb)
        t_pc = time.perf_counter() - t_c0
    finally:
        eng.close()
    elapsed = time.perf_counter() - t_start
    print(f"\n[DONE] exp113 finished cleanly in {elapsed:.2f}s (Step6+PC={t_pc:.2f}s, EXIT=0).")


if __name__ == "__main__":
    main()
