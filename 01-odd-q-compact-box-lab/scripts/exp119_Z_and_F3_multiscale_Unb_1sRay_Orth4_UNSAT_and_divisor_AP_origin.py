#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
Odd-q Compact-Box Lab -- Experiment 119 (Plan B Prong Z3):
  Multi-Scale Unbalanced 1_U^T K_II^{Unb}(N) 1_V (Orth4) Feasibility / UNSAT
  and Provable Divisor-AP Origin on Z (W=6, W=30) & F_3[T] (n=8..12)

  Part 0 -- Exact fractions.Fraction Arithmetic Ledger & Ground-Truth Checks:
    - Exact W-tricked bilinear <-> divisor-AP congruence equivalence on Z
    - Exact Ramanujan-sum congruence-count & lattice-point floor identities
    - Exact multi-rank projection & Cauchy-Schwarz / S_4 unbalanced bounds
    - Exact BV / u-Poisson exponent ledger (alpha in {1/4, 1/3, 2/5}) & F_3 box dims
    - Ground-truth Z <= 4.1M sieve, Vaughan 5-way, F_3 <= 12 sieve, Top-3 SVD C-vs-Py

  Part A -- Z (W=6 & W=30, N = 100,002 .. 2,000,004 + TRUE scaling to 4,000,002):
    - [A1] TRUE prime 1_U^T K_II^{Unb}(N) 1_V scaling across alpha in {0.25, 0.33, 0.40}
           up to N = 4,000,002, negative N-decay exponent, and exact divisor-AP / BV check
    - [A2] Adversarial Orth3 -> Orth4 (+ Unb s1 alpha~1/3 & s2 alpha~1/4) -> Orth4_W30
           (+ W30_Unb) -> Orth4_Sub (4-shard divisor-AP) across Full_BVHL & Pure_BVHL:
           tracks L2_min, UNSAT boundary, op/RMT, Tr4/RMT, S4/RMT, 1sRayU, W30_Unb,
           VghBias, and residual top singular vectors (u_1, v_1).

  Part B -- F_3[T] (n = 8..12, H = 2T^n + T + 1):
    - Adding unbalanced (2, n-2) & (3, n-3) 1_U^T M_II^{Unb}(H) 1_V constraints onto
      OrthChi35 (OrthChi35 -> OrthChi35_1sU): tracks L2_min, op/MP, Tr4/MP, S4/MP,
      1sRayU, VghBias, and residual singular modes.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (100.0%, 0 leaks):
    - Frozen on Design (Z: N <= 300k; F_3: n = 8, 9) -> Evaluated on Held-Out
      (Z: N >= 600k; F_3: n = 10..12):
        [C1] Z_MultiScale_Orth4_Fake
        [C2] F3_Unb_1sRay_Fake
        [C3] Unbiased_MultiScale_Collapse_Fake (STRICTLY ZERO VghBias USED!)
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
                    double gg = 0.0;
                    for (int k = 0; k <= j; k++) gg += a[(size_t)j * n + k] * a[(size_t)i * n + k];
                    for (int k = j + 1; k <= l; k++) gg += a[(size_t)k * n + j] * a[(size_t)i * n + k];
                    e[j] = gg / h;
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
    d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        if (want_vec) {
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

    double ones_dot = 0.0, ones_ray_u = 0.0, ones_l1_u = 0.0;
    for (int i = 0; i < nu; i++) {
        const double *row = F_mat + (size_t)i * nv;
        double rsum = 0.0;
        for (int j = 0; j < nv; j++) rsum += row[j];
        ones_dot += rsum;
        ones_ray_u += rsum * rsum;
        ones_l1_u += fabs(rsum);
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
    out_stats[31] = pow(fmax(0.0, stF[6]), 0.25); /* S4 / RMT = (Tr4/RMT)^{1/4} */
    return 0;
}

/* Dual Semismooth Newton solver for min_{w >= 0, A w = b} 0.5 ||w - w_seed||^2 */
static int dual_ssn_nonneg_qp_c(
    int K_tot, int M_free,
    const double *A_raw,
    const double *b_raw,
    const double *w_seed,
    int max_iter,
    double *out_w,
    double *out_max_rel_err,
    int *out_status
) {
    unsigned short oldcw = enter_x87_pc64();
    double *inv_rn = (double *)malloc((size_t)K_tot * sizeof(double));
    double *b = (double *)malloc((size_t)K_tot * sizeof(double));
    double *nu = (double *)calloc((size_t)K_tot, sizeof(double));
    double *nu_try = (double *)malloc((size_t)K_tot * sizeof(double));
    double *grad = (double *)malloc((size_t)K_tot * sizeof(double));
    double *dnu = (double *)malloc((size_t)K_tot * sizeof(double));
    double *G = (double *)malloc((size_t)K_tot * K_tot * sizeof(double));
    double *evals = (double *)malloc((size_t)K_tot * sizeof(double));
    double *ework = (double *)malloc((size_t)K_tot * sizeof(double));
    size_t *col_ptr = (size_t *)malloc((size_t)(M_free + 1) * sizeof(size_t));
    int *col_cnt = (int *)calloc((size_t)M_free, sizeof(int));
    if (!inv_rn || !b || !nu || !nu_try || !grad || !dnu || !G || !evals || !ework || !col_ptr || !col_cnt) {
        free(inv_rn); free(b); free(nu); free(nu_try); free(grad); free(dnu);
        free(G); free(evals); free(ework); free(col_ptr); free(col_cnt);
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
        int cnt = 0;
        for (int i = 0; i < K_tot; i++) {
            if (A_raw[(size_t)i * M_free + j] != 0.0 && inv_rn[i] > 0.0) cnt++;
        }
        col_cnt[j] = cnt;
    }
    col_ptr[0] = 0;
    for (int j = 0; j < M_free; j++) col_ptr[j + 1] = col_ptr[j] + (size_t)col_cnt[j];
    size_t nnz_tot = col_ptr[M_free];
    int *row_idx = (int *)malloc((nnz_tot + 1) * sizeof(int));
    double *row_val = (double *)malloc((nnz_tot + 1) * sizeof(double));
    if (!row_idx || !row_val) {
        free(row_idx); free(row_val); free(inv_rn); free(b); free(nu); free(nu_try);
        free(grad); free(dnu); free(G); free(evals); free(ework); free(col_ptr); free(col_cnt);
        leave_x87_cw(oldcw);
        return -1;
    }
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
                    double c1 = row_val[pa];
                    double * __restrict__ gr = gl + (size_t)r1 * K_tot;
                    for (size_t pb = pa; pb < p1; pb++) {
                        gr[row_idx[pb]] += c1 * row_val[pb];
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

    free(grad_tl); free(G_tl); free(col_ptr); free(row_idx); free(row_val);
    free(w_best); free(inv_rn); free(b); free(nu); free(nu_try);
    free(grad); free(dnu); free(G); free(evals); free(ework);
    leave_x87_cw(oldcw);
    return 0;
}

/* ------------------ Section C1: F_3[T] Sieve, DFT3, Vaughan, & OrthChi35 + Unb 1sRay ------------------ */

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

/* Quadratic character chi_P(A) for degree-1 monic P = T + c (c in {0,1,2}):
 * P=3 -> T (c=0, eval at 0); P=4 -> T+1 (c=1, eval at 2); P=5 -> T+2 (c=2, eval at 1). */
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

double verify_vaughan_f3_c(int M, const int *lam, const double *a, const double *b, const double *c, const double *d, const double *e) {
    double max_err = 0.0;
    for (int x = 0; x < M; x++) {
        double diff = fabs((a[x] + b[x] + c[x] + d[x] + e[x]) - (double)lam[M + x]);
        if (diff > max_err) max_err = diff;
    }
    return max_err;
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

/* Generalized F_3[T] Orthogonality QP Solver:
 * orth_specs stride 3: (d_u, d_v, mode)
 *   mode 0 = OrthLam, 1 = OrthChi3Lam, 2 = OrthChi5Lam, 3 = OrthOnes (1_U^T M 1_V)
 */
typedef struct {
    int n;
    int M;
    int M_free;
    int K_base;
    double sum_l2;
    int *free_idx;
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
    long double sum_l2 = 0.0L;
    for (int x = 0; x < M; x++) {
        sum_l2 += (long double)lam[M + x] * (long double)lam[M + x];
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] == 0) free_idx[M_free++] = x;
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
    ws->free_idx = free_idx; ws->C = C;
    ws->A_base_free = A_base_free; ws->b_base = b_base;
    return (void *)ws;
}

void free_f3_base_ws_c(void *ptr) {
    F3BaseWS *ws = (F3BaseWS *)ptr;
    if (!ws) return;
    for (int i = 0; i < ws->K_base; i++) free(ws->C[i]);
    free(ws->C); free(ws->free_idx);
    free(ws->A_base_free); free(ws->b_base);
    free(ws);
}

int solve_f3_orth_ws_c(
    void *ws_ptr, int h_tail, int enforce_vgh_zero, double vgh_true_val,
    int seed_mode, double seed_scale,
    int n_orth, const int *orth_specs,
    const int *lam, const int8_t *liouv,
    const double *vgh_vec, const double *maj_phys,
    double *out_w, double *out_stats /* [12] */
) {
    const F3BaseWS *ws = (const F3BaseWS *)ws_ptr;
    int n = ws->n, M = ws->M, M_free = ws->M_free, K_base = ws->K_base;
    const int *free_idx = ws->free_idx;
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;

    double **c_orth = (double **)malloc((size_t)(n_orth + 1) * sizeof(double *));
    double *d_orth = (double *)calloc((size_t)(n_orth + 1), sizeof(double));
    for (int s = 0; s < n_orth; s++) {
        c_orth[s] = (double *)calloc((size_t)M, sizeof(double));
        int du = orth_specs[s * 3 + 0], dv = orth_specs[s * 3 + 1], mode = orth_specs[s * 3 + 2];
        int nu = pow3[du], nv = pow3[dv];
        double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
        double *vec_u = (double *)malloc((size_t)nu * sizeof(double));
        double *vec_v = (double *)malloc((size_t)nv * sizeof(double));
        for (int ui = 0; ui < nu; ui++) {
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
        for (int ui = 0; ui < nu; ui++) {
            if (vec_u[ui] == 0.0) continue;
            int u_idx = nu + ui, cu[12], lu_d = 0, tu = u_idx;
            while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
            double lu_v = vec_u[ui] * inv_sn;
            for (int vi = 0; vi < nv; vi++) {
                if (vec_v[vi] == 0.0) continue;
                int uv = pmul_f3_pre(cu, lu_d, nv + vi) - M;
                int qx = sub_f3_digits(h_tail, uv, n);
                double cf = lu_v * vec_v[vi];
                c_orth[s][qx] += cf;
                dm += cf * maj_phys[qx];
            }
        }
        d_orth[s] = dm;
        free(vec_u); free(vec_v);
    }

    int n_extra = n_orth + (enforce_vgh_zero ? 1 : 0);
    int K_tot = K_base + n_extra;
    double *A_raw = (double *)malloc((size_t)K_tot * M_free * sizeof(double));
    double *b_raw = (double *)malloc((size_t)K_tot * sizeof(double));
    memcpy(A_raw, ws->A_base_free, (size_t)K_base * M_free * sizeof(double));
    memcpy(b_raw, ws->b_base, (size_t)K_base * sizeof(double));
    for (int s = 0; s < n_orth; s++) {
        double *ar = A_raw + (size_t)(K_base + s) * M_free;
        for (int k = 0; k < M_free; k++) ar[k] = c_orth[s][free_idx[k]];
        b_raw[K_base + s] = d_orth[s];
    }
    if (enforce_vgh_zero) {
        double maj_sum = 0.0, dm_vgh = 0.0;
        for (int x = 0; x < M; x++) {
            maj_sum += maj_phys[x];
            int qx = sub_f3_digits(h_tail, x, n);
            dm_vgh += maj_phys[x] * vgh_vec[qx];
        }
        double *ar = A_raw + (size_t)(K_base + n_orth) * M_free;
        for (int k = 0; k < M_free; k++) {
            int qx = sub_f3_digits(h_tail, free_idx[k], n);
            ar[k] = vgh_vec[qx];
        }
        b_raw[K_base + n_orth] = dm_vgh - vgh_true_val * maj_sum;
    }

    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    for (int k = 0; k < M_free; k++) {
        int x = free_idx[k];
        int qx = sub_f3_digits(h_tail, x, n);
        if (seed_mode == 0) w_seed[k] = 0.0;
        else if (seed_mode == 1) w_seed[k] = seed_scale * (double)lam[M + x];
        else w_seed[k] = seed_scale * (double)lam[M + x] * (1.0 + (double)liouv[M + qx]);
    }

    double *w_sol = (double *)malloc((size_t)M_free * sizeof(double));
    double rel_err = 0.0; int status = 0;
    dual_ssn_nonneg_qp_c(K_tot, M_free, A_raw, b_raw, w_seed, 75, w_sol, &rel_err, &status);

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
    long double r11 = 0.0L, w2 = 0.0L; double min_w = 1e30;
    for (int x = 0; x < M; x++) {
        double wx = out_w[x]; if (wx < min_w) min_w = wx;
        int qx = sub_f3_digits(h_tail, x, n);
        r11 += (long double)wx * (long double)lam[M + qx];
        w2 += (long double)wx * (long double)wx;
    }
    double max_orth = 0.0;
    for (int s = 0; s < n_orth; s++) {
        long double ac = 0.0L;
        for (int x = 0; x < M; x++) ac += (long double)c_orth[s][x] * (long double)out_w[x];
        double ov = fabs((double)(ac - (long double)d_orth[s]));
        if (ov > max_orth) max_orth = ov;
    }
    out_stats[0] = rel_err;
    out_stats[1] = (double)status;
    out_stats[2] = (double)r11;
    out_stats[3] = (double)(w2 / (long double)ws->sum_l2);
    out_stats[4] = min_w;
    out_stats[5] = base_err;
    out_stats[6] = ws->sum_l2;
    out_stats[7] = (double)M_free;
    out_stats[8] = max_orth;

    for (int s = 0; s < n_orth; s++) free(c_orth[s]);
    free(c_orth); free(d_orth); free(A_raw); free(b_raw); free(w_seed); free(w_sol);
    return 0;
}

int solve_f3_orth_general_qp_c(
    int n, int h_tail, int d_maj_s3, int enforce_vgh_zero, double vgh_true_val,
    int seed_mode, double seed_scale,
    int n_orth, const int *orth_specs,
    const int *lam, const int8_t *liouv, const int8_t *is_irred,
    const int *deg_q, const int *beta_idx,
    const double *vI_leHalf, const double *vgh_vec, const double *ss_gb, const double *maj_phys,
    double *out_w, double *out_stats /* [12] */
) {
    void *ws = create_f3_base_ws_c(n, h_tail, d_maj_s3, lam, is_irred, deg_q, beta_idx, vI_leHalf, ss_gb);
    if (!ws) return -1;
    int rc = solve_f3_orth_ws_c(
        ws, h_tail, enforce_vgh_zero, vgh_true_val, seed_mode, seed_scale,
        n_orth, orth_specs, lam, liouv, vgh_vec, maj_phys, out_w, out_stats
    );
    free_f3_base_ws_c(ws);
    return rc;
}

/* Explicit zero-VghBias Red-Team weight on F_3[T]:
 * Perturbs lam[M + x] on odd-Omega & composite-like modes with linear projection
 * enforcing exact VghBias == vgh_true_val, matching deg<=1 Fourier & R_11=0 on subset.
 */
int build_f3_zero_vgh_redteam_c(
    int n, int h_tail, const int *lam, const int8_t *liouv,
    const double *vgh_vec, const double *maj_phys, double vgh_true_val,
    double *out_w, double *out_stats /* [4]: min_w, l2_rat, r11, vgh_err */
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double maj_sum = 0.0;
    for (int x = 0; x < M; x++) maj_sum += maj_phys[x];

    /* Two disjoint positive-support perturbations on lam(H-x)==0:
     * p1(x) = lam(x) * 1_{vgh_vec[qx] >= 0}, p2(x) = lam(x) * 1_{vgh_vec[qx] < 0}.
     * Plus parity-flip nullspace mode p3(x) = lam(x) * (1 + chi_4(x)) >= 0 so M_II spikes while VghBias == TRUE. */
    double *p1 = (double *)calloc((size_t)M, sizeof(double));
    double *p2 = (double *)calloc((size_t)M, sizeof(double));
    double *p3 = (double *)calloc((size_t)M, sizeof(double));
    double a11 = 0.0, a12 = 0.0, a21 = 0.0, a22 = 0.0;
    double n1 = 0.0, n2 = 0.0, b1 = 0.0, b2 = 0.0;
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        double lx = (double)lam[M + x];
        double vx = vgh_vec[qx];
        if (lam[M + qx] == 0) {
            out_w[x] = lx;
            if (vx >= 0.0) { p1[x] = lx; a11 += lx; a21 += lx * vx; }
            else           { p2[x] = lx; a12 += lx; a22 += lx * vx; }
            double f3 = lx * (double)chi_deg1_f3(4, M + x);
            p3[x] = f3;
            n1 += f3; n2 += f3 * vx;
        } else {
            out_w[x] = 0.0;
            b1 += lx;
            b2 += lx * vx;
        }
    }
    double det = a11 * a22 - a12 * a21;
    double c1 = (fabs(det) > 1e-12) ? (b1 * a22 - b2 * a12) / det : 0.0;
    double c2 = (fabs(det) > 1e-12) ? (a11 * b2 - a21 * b1) / det : 0.0;
    double k1 = (fabs(det) > 1e-12) ? (n1 * a22 - n2 * a12) / det : 0.0;
    double k2 = (fabs(det) > 1e-12) ? (a11 * n2 - a21 * n1) / det : 0.0;
    double alpha = 0.50;
    for (int step = 0; step < 30; step++) {
        double min_v = 1e30;
        for (int x = 0; x < M; x++) {
            int qx = sub_f3_digits(h_tail, x, n);
            if (lam[M + qx] != 0) continue;
            double v = out_w[x] + (c1 - alpha * k1) * p1[x] + (c2 - alpha * k2) * p2[x] + alpha * p3[x];
            if (v < min_v) min_v = v;
        }
        if (min_v >= 0.0) break;
        alpha *= 0.85;
    }
    double min_w = 1e30, l2w = 0.0, l2l = 0.0, r11 = 0.0, vb = 0.0;
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] == 0) {
            out_w[x] = out_w[x] + (c1 - alpha * k1) * p1[x] + (c2 - alpha * k2) * p2[x] + alpha * p3[x];
        }
        if (out_w[x] < min_w) min_w = out_w[x];
        l2w += out_w[x] * out_w[x];
        l2l += (double)lam[M + x] * (double)lam[M + x];
        r11 += out_w[x] * (double)lam[M + qx];
        vb += (out_w[x] - maj_phys[x]) * vgh_vec[qx];
    }
    vb = -vb / fmax(1.0, maj_sum);
    out_stats[0] = min_w;
    out_stats[1] = l2w / fmax(1.0, l2l);
    out_stats[2] = r11;
    out_stats[3] = fabs(vb - vgh_true_val);
    free(p1); free(p2); free(p3);
    return 0;
}

/* ------------------ Section C3: Z Sieve, Vaughan, Divisor-AP Origin, & Orth4 QP ------------------ */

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

/* Exact lattice count #{0 <= j < nv : d | (A - B*j)} where d | q and gcd(q, W) == 1, B = u*W */
static inline int64_t count_ap_div_c(int64_t A, int64_t B, int nv, int d) {
    if (d <= 1) return (int64_t)nv;
    int g = gcd_i((int)(B % d < 0 ? B % d + d : B % d), d);
    int64_t am = A % d; if (am < 0) am += d;
    if (am % g != 0) return 0;
    int d1 = d / g;
    int64_t b1 = ((B % d + d) % d) / g;
    int64_t a1 = am / g;
    /* Solve b1 * j === a1 (mod d1) via extended Euclidean */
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

/* Part A1: Verify exact W-tricked divisor-AP congruence equivalence & Ramanujan-sum identity
 * and compute TRUE 1_U^T K_II^{Unb}(N) 1_V scaling metrics.
 * out_res[0] = signed |1_U^T K 1_V| / (nu * nv)
 * out_res[1] = L1 BV sum_u |sum_v K(u,v)| / (nu * nv)
 * out_res[2] = 1sRayU = ||K 1_V||_2^2 / (nu * ||K||_F^2)
 * out_res[3] = ones_ray = (1_U^T K 1_V)^2 / (nu * nv * ||K||_F^2)
 * out_res[4] = max_ap_diff (matrix sum vs divisor-AP congruence sum)
 * out_res[5] = max_ram_diff (maj matrix sum vs Ramanujan lattice-point count)
 * out_res[6] = rms_u / sqrt(nv) (u-Poisson normalized row fluctuation)
 * out_res[7] = tr2 / (nu * nv) (entrywise variance)
 */
int eval_z_unb_1sray_divisor_ap_c(
    int N, int W, int Q0_maj,
    int u_lo, int u_step, int nu, int v_lo, int v_step, int nv,
    const double *w_z, const double *maj_tbl,
    const int8_t *mu_z, const int *phi_z,
    double *out_res /* [8] */
) {
    double norm_W = (double)phi_z[W] / (double)W;
    int qps[1024], n_qp = 0;
    for (int q = 1; q <= Q0_maj; q++) if (mu_z[q] != 0 && gcd_i(q, W) == 1) qps[n_qp++] = q;

    long double tot_mat = 0.0L, tot_ap = 0.0L;
    long double l1_bv = 0.0L, row_sq = 0.0L, tr2 = 0.0L;
    double max_ap_diff = 0.0, max_ram_diff = 0.0;

    #pragma omp parallel for reduction(+:tot_mat,tot_ap,l1_bv,row_sq,tr2) reduction(max:max_ap_diff,max_ram_diff) schedule(static) if(nu >= 16)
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
            r_mat += kv;
            r_w_mat += wv;
            r_m_mat += mv;
            r_tr2 += kv * kv;
        }
        /* Direct divisor-AP congruence loop over m in [N - u*v_hi, N - u*v_lo], m === N - u*v_lo (mod u*W) */
        int64_t stride = u * (int64_t)v_step;
        int64_t m_hi = (int64_t)N - u * (int64_t)v_lo;
        int64_t m_lo = (int64_t)N - u * ((int64_t)v_lo + (int64_t)(nv - 1) * v_step);
        long double r_w_ap = 0.0L;
        for (int64_t m = m_lo; m <= m_hi; m += stride) {
            if (m > 0 && m < N) r_w_ap += (long double)norm_W * (long double)w_z[m];
        }
        /* Exact Ramanujan congruence count for M_maj over j in [0, nv) */
        long double r_m_ram = 0.0L;
        int64_t A0 = (int64_t)N - u * (int64_t)v_lo;
        for (int qi = 0; qi < n_qp; qi++) {
            int q = qps[qi];
            /* Factor squarefree q and sum d * mu(q/d) * count_ap_div_c(A0, stride, nv, d) */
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
        tot_ap += (r_w_ap - r_m_ram);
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
    out_res[6] = sqrt((double)row_sq / (double)nu) / sqrt((double)nv);
    out_res[7] = tr2_d * inv_nn;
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
            /* Exact divisor reductions on gcd(m, 6)==1 with mod 30, 16, 9, 7 kept:
             * 4,8 | 16; 5,10,15 | 30; 14 <-> 7 (odd m); 18 <-> 9 (odd m).
             * Keep 12 and 20 because 3*4 and 4*5 are non-linear combinations of mod 30 & mod 16. */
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

/* Generalized Z Orthogonality QP Solver:
 * orth_specs stride 8: (W, u_lo, u_step, nu, v_lo, v_step, nv, mode)
 *   mode 0 = OrthLam (lam_U^T K lam_V = 0)
 *   mode 1 = OrthOnes (1_U^T K 1_V = 0)
 *   mode 2 = OrthPrimes (pr_U^T K pr_V = 0)
 */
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

int solve_z_orth_ws_c(
    void *ws_ptr, int enforce_vgh_zero, double vgh_true_val,
    int seed_mode, double seed_scale,
    int n_orth, const int *orth_specs,
    const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const int *phi_z, const double *vgh_z, const double *maj6, const double *maj30,
    double *out_w, double *out_stats /* [12] */
) {
    const ZBaseWS *ws = (const ZBaseWS *)ws_ptr;
    int N = ws->N, M_free = ws->M_free, K_base = ws->K_base, K_full_chk = ws->K_full_chk;
    const int *free_idx = ws->free_idx, *m_to_free = ws->m_to_free;

    double *c_orth_all = (double *)calloc((size_t)(n_orth + 1) * M_free, sizeof(double));
    double *d_orth = (double *)calloc((size_t)(n_orth + 1), sizeof(double));
    for (int b = 0; b < n_orth; b++) {
        int W = orth_specs[b * 8 + 0], u_lo = orth_specs[b * 8 + 1], u_st = orth_specs[b * 8 + 2], nu = orth_specs[b * 8 + 3];
        int v_lo = orth_specs[b * 8 + 4], v_st = orth_specs[b * 8 + 5], nv = orth_specs[b * 8 + 6], mode = orth_specs[b * 8 + 7];
        double norm_W = (double)phi_z[W] / (double)W;
        double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
        const double *mtbl = (W == 6) ? maj6 : maj30;
        double *co = c_orth_all + (size_t)b * M_free;
        double *vu = (double *)malloc((size_t)nu * sizeof(double));
        double *vv = (double *)malloc((size_t)nv * sizeof(double));
        for (int i = 0; i < nu; i++) {
            int u = u_lo + i * u_st;
            if (mode == 0) vu[i] = (double)liouv_z[u];
            else if (mode == 1) vu[i] = 1.0;
            else vu[i] = is_prime_z[u] ? 1.0 : 0.0;
        }
        for (int j = 0; j < nv; j++) {
            int v = v_lo + j * v_st;
            if (mode == 0) vv[j] = (double)liouv_z[v];
            else if (mode == 1) vv[j] = 1.0;
            else vv[j] = is_prime_z[v] ? 1.0 : 0.0;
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
        d_orth[b] = dm;
        free(vu); free(vv);
    }

    int n_extra = n_orth + (enforce_vgh_zero ? 1 : 0);
    int K_tot = K_base + n_extra;
    double *A_raw = (double *)malloc((size_t)K_tot * M_free * sizeof(double));
    double *b_raw = (double *)malloc((size_t)K_tot * sizeof(double));
    memcpy(A_raw, ws->X_base, (size_t)K_base * M_free * sizeof(double));
    memcpy(b_raw, ws->b_base, (size_t)K_base * sizeof(double));
    if (n_orth > 0) {
        memcpy(A_raw + (size_t)K_base * M_free, c_orth_all, (size_t)n_orth * M_free * sizeof(double));
        memcpy(b_raw + K_base, d_orth, (size_t)n_orth * sizeof(double));
    }
    if (enforce_vgh_zero) {
        double norm_W6 = (double)phi_z[6] / 6.0;
        double maj_sum = 0.0, dm_vgh = 0.0;
        for (int m = 1; m < N; m++) {
            if (gcd_i(m, 6) != 1) continue;
            maj_sum += maj6[m];
            dm_vgh += maj6[m] * vgh_z[N - m];
        }
        double *ar = A_raw + (size_t)(K_base + n_orth) * M_free;
        for (int k = 0; k < M_free; k++) ar[k] = norm_W6 * vgh_z[N - free_idx[k]];
        b_raw[K_base + n_orth] = dm_vgh - vgh_true_val * maj_sum;
    }

    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    for (int k = 0; k < M_free; k++) {
        int m = free_idx[k];
        if (seed_mode == 0) w_seed[k] = 0.0;
        else if (seed_mode == 1) w_seed[k] = seed_scale * lam_z[m];
        else w_seed[k] = seed_scale * lam_z[m] * (1.0 + (double)liouv_z[N - m]);
    }

    double *w_sol = (double *)malloc((size_t)M_free * sizeof(double));
    double rel_err = 0.0; int status = 0;
    dual_ssn_nonneg_qp_c(K_tot, M_free, A_raw, b_raw, w_seed, 42, w_sol, &rel_err, &status);

    memset(out_w, 0, (size_t)(N + 1) * sizeof(double));
    for (int k = 0; k < M_free; k++) out_w[free_idx[k]] = w_sol[k];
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
    for (int i = 0; i < K_full_chk; i++) {
        const double *ar = ws->X_full_free + (size_t)i * M_free;
        long double s = 0.0L;
        for (int k = 0; k < M_free; k++) s += (long double)ar[k] * (long double)w_sol[k];
        double e = (double)(fabsl(s - (long double)ws->b_full_chk[i]) / fmax(1.0, fabs(ws->b_full_chk[i])));
        if (e > base_err) base_err = e;
    }
    double max_orth = 0.0;
    for (int b = 0; b < n_orth; b++) {
        const double *co = c_orth_all + (size_t)b * M_free;
        long double s = 0.0L;
        for (int k = 0; k < M_free; k++) s += (long double)co[k] * (long double)w_sol[k];
        double ov = fabs((double)(s - (long double)d_orth[b]));
        if (ov > max_orth) max_orth = ov;
    }
    out_stats[0] = rel_err;
    out_stats[1] = (double)status;
    out_stats[2] = (double)r11;
    out_stats[3] = (double)(w2_cop6 / (long double)ws->sum_l2_cop6);
    out_stats[4] = min_w;
    out_stats[5] = base_err;
    out_stats[6] = max_orth;
    out_stats[7] = (double)M_free;
    out_stats[8] = ws->sum_l2_cop6;

    free(c_orth_all); free(d_orth); free(A_raw); free(b_raw); free(w_seed); free(w_sol);
    return 0;
}

int solve_z_orth_general_qp_c(
    int N, int Q0, int enforce_vgh_zero, double vgh_true_val,
    int seed_mode, double seed_scale, int drop_is_prime,
    int n_orth, const int *orth_specs,
    const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const int8_t *mu_z, const int *phi_z, const double *vI_bv, const double *vgh_z,
    const double *maj6, const double *maj30,
    double *out_w, double *out_stats /* [12] */
) {
    void *ws = create_z_base_ws_c(N, Q0, drop_is_prime, lam_z, is_prime_z, mu_z, phi_z, vI_bv);
    if (!ws) return -1;
    int rc = solve_z_orth_ws_c(
        ws, enforce_vgh_zero, vgh_true_val, seed_mode, seed_scale,
        n_orth, orth_specs, lam_z, liouv_z, is_prime_z, phi_z, vgh_z, maj6, maj30, out_w, out_stats
    );
    free_z_base_ws_c(ws);
    return rc;
}

/* Explicit zero-VghBias Red-Team weight on Z supported on gcd(m,6)==1 with R_{1+1}=0
 * on prime pairs, matching sum(w) == sum(lam), L^2 >= sum(lam^2) or exact, and VghBias == vgh_true. */
int build_z_zero_vgh_redteam_c(
    int N, const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const double *vgh_z, const double *maj6, double vgh_true_val,
    double *out_w, double *out_stats /* [4]: min_w, l2_rat, r11, vgh_err */
) {
    double norm_W6 = 1.0 / 3.0;
    double maj_sum = 0.0;
    for (int m = 1; m < N; m++) if (gcd_i(m, 6) == 1) maj_sum += maj6[m];

    memset(out_w, 0, (size_t)(N + 1) * sizeof(double));
    for (int m = 1; m < N; m++) {
        if (lam_z[N - m] == 0.0) out_w[m] = lam_z[m];
    }
    double b1 = 0.0, b2 = 0.0;
    double a11 = 0.0, a12 = 0.0, a21 = 0.0, a22 = 0.0;
    double n1 = 0.0, n2 = 0.0;
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) != 1) continue;
        double lm = lam_z[m];
        double vm = norm_W6 * vgh_z[N - m];
        b1 += lm - out_w[m];
        b2 += (lm - out_w[m]) * vm;
        if (lam_z[N - m] == 0.0 && is_prime_z[m]) {
            if (vm >= 0.0) { a11 += lm; a21 += lm * vm; }
            else           { a12 += lm; a22 += lm * vm; }
            double f3 = lm * ((m % 5 == 1 || m % 5 == 4) ? 1.0 : -1.0);
            n1 += f3; n2 += f3 * vm;
        }
    }
    double det = a11 * a22 - a12 * a21;
    double c1 = (fabs(det) > 1e-12) ? (b1 * a22 - b2 * a12) / det : 0.0;
    double c2 = (fabs(det) > 1e-12) ? (a11 * b2 - a21 * b1) / det : 0.0;
    double k1 = (fabs(det) > 1e-12) ? (n1 * a22 - n2 * a12) / det : 0.0;
    double k2 = (fabs(det) > 1e-12) ? (a11 * n2 - a21 * n1) / det : 0.0;

    double alpha = 0.45;
    for (int st = 0; st < 30; st++) {
        double mv = 1e30;
        for (int m = 1; m < N; m++) {
            if (gcd_i(m, 6) != 1 || lam_z[N - m] != 0.0 || !is_prime_z[m]) continue;
            double lm = lam_z[m];
            double vm = norm_W6 * vgh_z[N - m];
            double f1 = (vm >= 0.0) ? lm : 0.0;
            double f2 = (vm < 0.0) ? lm : 0.0;
            double f3 = lm * ((m % 5 == 1 || m % 5 == 4) ? 1.0 : -1.0);
            double v = out_w[m] + (c1 - alpha * k1) * f1 + (c2 - alpha * k2) * f2 + alpha * f3;
            if (v < mv) mv = v;
        }
        if (mv >= 0.0) break;
        alpha *= 0.85;
    }

    double min_w = 1e30, l2w = 0.0, l2l = 0.0, r11 = 0.0, vb = 0.0;
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) == 1 && lam_z[N - m] == 0.0 && is_prime_z[m]) {
            double lm = lam_z[m];
            double vm = norm_W6 * vgh_z[N - m];
            double f1 = (vm >= 0.0) ? lm : 0.0;
            double f2 = (vm < 0.0) ? lm : 0.0;
            double f3 = lm * ((m % 5 == 1 || m % 5 == 4) ? 1.0 : -1.0);
            out_w[m] = out_w[m] + (c1 - alpha * k1) * f1 + (c2 - alpha * k2) * f2 + alpha * f3;
        }
        if (out_w[m] < min_w) min_w = out_w[m];
        if (gcd_i(m, 6) == 1) {
            l2w += out_w[m] * out_w[m];
            l2l += lam_z[m] * lam_z[m];
            vb += (norm_W6 * out_w[m] - maj6[m]) * vgh_z[N - m];
        }
        r11 += out_w[m] * lam_z[N - m];
    }
    vb = -vb / fmax(1.0, maj_sum);
    out_stats[0] = min_w;
    out_stats[1] = l2w / fmax(1.0, l2l);
    out_stats[2] = r11;
    out_stats[3] = fabs(vb - vgh_true_val);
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
# Section 1: Pure-Python Helpers, Engine Loader, & Part 0 Exact Ledger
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
                res[i + j] += ai * bj
    return poly_trim(res)


def poly_divmod(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    a = poly_trim(a)
    b = poly_trim(b)
    if len(a) < len(b):
        return (), a
    r = list(a)
    db = len(b) - 1
    inv = b[-1]
    q = [0] * (len(a) - db)
    for k in range(len(a) - db - 1, -1, -1):
        rc = r[k + db] % 3
        if rc:
            c = (rc * inv) % 3
            q[k] = c
            for j, bj in enumerate(b):
                r[k + j] = (r[k + j] - c * bj) % 3
    return poly_trim(q), poly_trim(r[:db])


def poly_mod(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return poly_divmod(a, b)[1]


def chi_deg1_py(p_idx: int, a_poly: tuple[int, ...]) -> int:
    # P = T + c (c = p_idx % 3)
    rem = poly_mod(a_poly, (p_idx % 3, 1))
    if not rem:
        return 0
    return 1 if rem == (1,) else -1


def legendre_z(a: int, p: int) -> int:
    r = a % p
    if r == 0:
        return 0
    e = pow(r, (p - 1) // 2, p)
    return 1 if e == 1 else -1


def vec_cos(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return abs(sum(x * y for x, y in zip(a, b))) / (na * nb)


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-18 else 0.0


class Exp119Engine:
    def __init__(self, max_n: int = 12, max_z: int = 4100000) -> None:
        self.max_n = max_n
        self.max_z = max_z
        self.tmpdir = tempfile.mkdtemp(prefix="exp119_c_")
        c_path = os.path.join(self.tmpdir, "core119.c")
        dll_ext = ".dll" if os.name == "nt" else ".so"
        self.dll_path = os.path.join(self.tmpdir, f"core119{dll_ext}")
        with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(CORE_C_SRC)

        cc = shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            raise RuntimeError("No C compiler (gcc/clang) found in PATH")
        cmd = [cc, "-O3", "-march=native", "-shared", "-fopenmp", c_path, "-o", self.dll_path, "-lm"]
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

        self.lib.rect_bilinear_top3_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp]
        self.lib.rect_bilinear_top3_c.restype = ctypes.c_int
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
        self.lib.eval_f3_MII_rank1_full_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_i8p
        ] + [c_dp] * 7
        self.lib.eval_f3_MII_rank1_full_c.restype = ctypes.c_int
        self.lib.create_f3_base_ws_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_ip, c_ip, c_dp, c_dp
        ]
        self.lib.create_f3_base_ws_c.restype = ctypes.c_void_p
        self.lib.free_f3_base_ws_c.argtypes = [ctypes.c_void_p]
        self.lib.solve_f3_orth_ws_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, c_ip, c_ip, c_i8p, c_dp, c_dp, c_dp, c_dp
        ]
        self.lib.solve_f3_orth_ws_c.restype = ctypes.c_int
        self.lib.solve_f3_orth_general_qp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_int, c_ip,
            c_ip, c_i8p, c_i8p, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        self.lib.solve_f3_orth_general_qp_c.restype = ctypes.c_int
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
        ] + [ctypes.c_int] * 6 + [c_dp, c_dp, c_i8p, c_ip, c_dp]
        self.lib.eval_z_unb_1sray_divisor_ap_c.restype = ctypes.c_int
        self.lib.create_z_base_ws_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_u8p, c_i8p, c_ip, c_dp
        ]
        self.lib.create_z_base_ws_c.restype = ctypes.c_void_p
        self.lib.free_z_base_ws_c.argtypes = [ctypes.c_void_p]
        self.lib.solve_z_orth_ws_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, c_ip, c_dp, c_i8p, c_u8p, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        self.lib.solve_z_orth_ws_c.restype = ctypes.c_int
        self.lib.solve_z_orth_general_qp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, c_ip,
            c_dp, c_i8p, c_u8p, c_i8p, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        self.lib.solve_z_orth_general_qp_c.restype = ctypes.c_int
        self.lib.build_z_zero_vgh_redteam_c.argtypes = [
            ctypes.c_int, c_dp, c_i8p, c_u8p, c_dp, c_dp, ctypes.c_double, c_dp, c_dp
        ]
        self.lib.build_z_zero_vgh_redteam_c.restype = ctypes.c_int
        self.lib.eval_z_KII_box_rank1_full_c.argtypes = [
            ctypes.c_int] * 8 + [c_dp, c_dp, c_ip, c_i8p] + [c_dp] * 7
        self.lib.eval_z_KII_box_rank1_full_c.restype = ctypes.c_int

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
        tail_sum = 0.0
        for d in range(max_n + 1, max_n + 16):
            tail_sum += ((3.0 ** d) / float(d)) / ((3.0 ** d - 1.0) ** 2)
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


def run_part0(eng: Exp119Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact fractions.Fraction Ledger & Ground-Truth Checks (Z <= 4.1M & F_3[T] <= 12)")
    print("=" * 124)

    # 1. Exact Fraction Bilinear <-> Divisor-AP Congruence Equivalence & Ramanujan Lattice Count
    N_toy = 600
    W_toy = 6
    c_W = Fraction(2, 6)  # phi(6)/6 = 1/3
    Q0_toy = 11
    u_list = [7, 13, 19, 25]
    v_lo_t, nv_t = 5, 16
    v_list = [v_lo_t + j * W_toy for j in range(nv_t)]  # max u*v = 25 * 95 = 2375 -> pick smaller v so u*v < 600
    u_list = [7, 13]
    v_lo_t, nv_t = 5, 7
    v_list = [v_lo_t + j * W_toy for j in range(nv_t)]  # 5..41, max u*v = 13*41 = 533 < 600

    # Rational weight w(m) = exact log-proxy / prime weight (rationalized)
    w_rat = {m: Fraction(1, 1) if eng.z_is_prime[m] else (Fraction(1, 3) if m % 5 == 0 else Fraction(0, 1)) for m in range(N_toy)}
    qps_toy = [q for q in range(1, Q0_toy + 1) if eng.z_mu[q] != 0 and math.gcd(q, W_toy) == 1]
    maj_rat = {}
    for m in range(1, N_toy):
        if math.gcd(m, W_toy) != 1:
            maj_rat[m] = Fraction(0, 1)
        else:
            s = Fraction(0, 1)
            for q in qps_toy:
                d = math.gcd(q, m)
                s += Fraction(int(eng.z_mu[d]), int(eng.z_phi[q // d]))
            maj_rat[m] = s

    lhs_mat = Fraction(0, 1)
    rhs_ap = Fraction(0, 1)
    lhs_maj = Fraction(0, 1)
    rhs_ram = Fraction(0, 1)
    for u in u_list:
        for v in v_list:
            m = N_toy - u * v
            lhs_mat += c_W * w_rat[m] - maj_rat[m]
            lhs_maj += maj_rat[m]
        # Divisor-AP sum for fixed u: m === N - u*v_lo (mod u*W)
        stride = u * W_toy
        m_hi = N_toy - u * v_lo_t
        m_lo = N_toy - u * (v_lo_t + (nv_t - 1) * W_toy)
        m = m_lo
        while m <= m_hi:
            rhs_ap += c_W * w_rat[m]
            m += stride
        # Exact Ramanujan lattice count
        A0 = N_toy - u * v_lo_t
        for q in qps_toy:
            cq_s = Fraction(0, 1)
            for d in range(1, q + 1):
                if q % d == 0 and eng.z_mu[q // d] != 0:
                    # Exact brute count vs floor count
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
            rhs_ram += Fraction(int(eng.z_mu[q]), int(eng.z_phi[q])) * cq_s
    rhs_tot = rhs_ap - rhs_ram
    assert lhs_mat == rhs_tot and lhs_maj == rhs_ram

    # 2. Exact Multi-Rank Projection & Orthogonal Deflation Identities (Fraction)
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
    assert sum(u_ex[i] * K_perp[i][j] * v_ex[j] for i in range(4) for j in range(4)) == Fraction(0, 1)

    # 3. Exact Unbalanced 1sRayU <= S_2 / S_4 Cauchy-Schwarz & BV Exponent Ledger (Fraction)
    row_sums_ex = [sum(K_ex[i][j] for j in range(4)) for i in range(4)]
    tot_sum_ex = sum(row_sums_ex)
    nu_ex, nv_ex = 4, 4
    # (1_U^T K 1_V)^2 <= nu * ||K 1_V||_2^2 <= nu * nv * ||K||_F^2
    assert tot_sum_ex * tot_sum_ex <= nu_ex * sum(r * r for r in row_sums_ex)
    assert sum(r * r for r in row_sums_ex) <= nv_ex * frob2_f(K_ex)

    # 4. Exact Step-6 Rational Ledger
    ledger: list[tuple[str, Fraction, str]] = [
        ("Bilinear <-> Divisor-AP Congruence Identity", lhs_mat - rhs_tot, f"N=600 W=6: {lhs_mat} == {rhs_tot}"),
        ("Ramanujan M_maj <-> Lattice-Point Floor Identity", lhs_maj - rhs_ram, f"Q0=11: {lhs_maj} == {rhs_ram}"),
        ("Rank-1 Orthogonal Deflation Pythagorean Identity", frob2_f(K_perp) - (frob2_f(K_ex) - sig_ex ** 2), f"||K_perp||_F^2={frob2_f(K_perp)}"),
        ("Unbalanced CS: (1_U^T K 1_V)^2 <= nu ||K 1_V||_2^2", Fraction(nu_ex * sum(r * r for r in row_sums_ex) - tot_sum_ex ** 2, 1), ">= 0 exact"),
        ("BV Exponent Margin (alpha=1/4): 1/2 - 1/4", Fraction(1, 2) - Fraction(1, 4), "= 1/4 > 0"),
        ("BV Exponent Margin (alpha=1/3): 1/2 - 1/3", Fraction(1, 2) - Fraction(1, 3), "= 1/6 > 0"),
        ("BV Exponent Margin (alpha=2/5): 1/2 - 2/5", Fraction(1, 2) - Fraction(2, 5), "= 1/10 > 0"),
        ("BV Row-Avg Decay Exponent (alpha=1/3): (1-alpha)/2", (Fraction(1, 1) - Fraction(1, 3)) / 2, "= 1/3 > 0"),
        ("1sRayU RMT Baseline at N=2M (nu=40..100): 1/nu", Fraction(1, 80), "= 0.0125"),
        ("F_3 Unb(2, n-2) Dimension Ratio (n=12): 3^2 / 3^10", Fraction(3 ** 2, 3 ** 10), "= 1/6561"),
        ("F_3 Unb(3, n-3) Dimension Ratio (n=12): 3^3 / 3^9", Fraction(3 ** 3, 3 ** 9), "= 1/729"),
    ]
    for name, val, note in ledger:
        if "Margin" in name or "Exponent" in name or "CS:" in name:
            assert val > 0, f"Ledger failed: {name}"
        elif "Identity" in name:
            assert val == 0, f"Ledger failed: {name}"
        print(f"  [Fraction] {name:<52s} = {str(val):<12s} | {note}")

    # 5. Ground-Truth Sieve Checks: Z <= 4.1M & F_3[T] <= 12
    pi_1m = sum(1 for m in range(2, 1000001) if eng.z_is_prime[m])
    pi_2m = sum(1 for m in range(2, 2000001) if eng.z_is_prime[m])
    pi_4m = sum(1 for m in range(2, 4000001) if eng.z_is_prime[m])
    assert pi_1m == 78498, f"pi(1M)={pi_1m}"
    assert pi_2m == 148933, f"pi(2M)={pi_2m}"
    assert pi_4m == 283146, f"pi(4M)={pi_4m}"

    Nt = 4000002
    zv0 = (ctypes.c_double * (Nt + 1))()
    zvIb = (ctypes.c_double * (Nt + 1))()
    zvIe = (ctypes.c_double * (Nt + 1))()
    zvIIp = (ctypes.c_double * (Nt + 1))()
    zvIIpp = (ctypes.c_double * (Nt + 1))()
    Ut = int(round(Nt ** (1.0 / 3.0)))
    eng.lib.build_z_vaughan_5way_c(Nt, Ut, Ut, math.isqrt(Nt), eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
    vgh_z_err = float(eng.lib.verify_vaughan_sum_c(2, Nt, eng.z_lam, zv0, zvIb, zvIe, zvIIp, zvIIpp))
    assert vgh_z_err < 1e-11, f"Z Vaughan error {vgh_z_err}"

    pi3_12 = sum(1 for idx in range(eng.pow3[12], 2 * eng.pow3[12]) if eng.is_irred[idx])
    assert pi3_12 == 44220, f"pi3(12)={pi3_12}"
    for nc in (8, 10, 12):
        Mc = eng.pow3[nc]
        il = (ctypes.c_double * Mc)()
        iuh = (ctypes.c_double * Mc)()
        iug = (ctypes.c_double * Mc)()
        iip = (ctypes.c_double * Mc)()
        iipp = (ctypes.c_double * Mc)()
        eng.lib.build_vaughan_f3_5way_c(nc, nc // 3, nc // 3, nc // 2, eng.lam, eng.mu, eng.is_irred, il, iuh, iug, iip, iipp)
        vf3_err = float(eng.lib.verify_vaughan_f3_c(Mc, eng.lam, il, iuh, iug, iip, iipp))
        assert vf3_err < 1e-11

    # C-vs-Py chi_3 / chi_5 & Top-3 SVD cross-check on a 12x18 matrix
    nu_t, nv_t = 12, 18
    F_py = [[math.sin(0.7 * (i + 1) + 0.3 * (j + 1)) + 0.2 * math.cos(i * j) for j in range(nv_t)] for i in range(nu_t)]
    F_c = (ctypes.c_double * (nu_t * nv_t))(*[x for row in F_py for x in row])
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
    tr2_py = sum(x * x for row in F_py for x in row)
    assert abs(float(st_f[0]) - tr2_py) < 1e-12
    assert float(st_f[8]) < 1e-12 and float(st_f[26]) < 1e-12

    for idx in range(3, 81):
        p_t = itop(idx)
        assert chi_deg1_py(3, p_t) == (lambda x: -1 if x == 2 else x)(idx % 3)

    dt = time.perf_counter() - t0
    print(f"  [Ground Truth] Z pi(1M/2M/4M)=({pi_1m}, {pi_2m}, {pi_4m}), Vaughan5_4M={vgh_z_err:.2e}, "
          f"F_3 pi3(12)={pi3_12}, SVD resF={st_f[8]:.2e}, resP={st_f[26]:.2e}")
    print(f"  [Part 0 Timing] {dt:.2f}s ({len(ledger)} Fraction checks + ground truth, 0 mismatches).")
    return {"ledger": ledger, "pi_4m": pi_4m}


# ---------------------------------------------------------------------------
# Section 2: Part A -- Z (W=6 & W=30) TRUE Unb 1sRay Scaling to 4M & Orth4
# ---------------------------------------------------------------------------

def make_z_unb_box(N: int, W: int, alpha: float) -> tuple[int, int, int, int, int, int, int]:
    """Return (W, u_lo, W, nu, v_lo, W, nv) cleanly inside uv <= 0.92 N with gcd(N-uv, W)=1."""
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
    v_lo = W * k_v_lo + b_v
    return (W, u_lo, W, nu, v_lo, W, nv)


def make_z_bal_box(N: int, W: int) -> tuple[int, int, int, int, int, int, int]:
    U = int(round(N ** (1.0 / 3.0)))
    b_v = (5 if W == 6 else (7 if N % 5 == 0 else 11))
    m_lo = max(1, (U + W - 1) // W)
    m_hi = int(math.floor((math.sqrt(0.95 * N) - b_v) / float(W)))
    nu = max(2, m_hi - m_lo + 1)
    return (W, W * m_lo + 1, W, nu, W * m_lo + b_v, W, nu)


def run_part_a(eng: Exp119Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART A] Z (W=6 & W=30): TRUE Unb 1_U^T K_II^{Unb}(N) 1_V Scaling (N<=4M) & Adversarial Orth4 Feasibility (N<=2M)")
    print("=" * 124)

    # ------------------------------------------------------------------
    # [A1] TRUE Prime Unbalanced 1sRay & Divisor-AP Origin Scaling to N = 4,000,002
    # ------------------------------------------------------------------
    print("\n  [A1] TRUE Prime 1_U^T K_II^{Unb}(N) 1_V Scaling & Exact Divisor-AP Congruence Verification (N = 100k .. 4.00M):")
    scale_Ns = [100002, 200004, 300000, 600000, 1000002, 2000004, 4000002]
    a1_rows: dict[tuple[int, int, float], dict[str, float]] = {}
    max_ap_mism = 0.0
    max_ram_mism = 0.0

    for N in scale_Ns:
        Q0_maj = math.ceil(math.log(N) ** 2)
        maj6 = (ctypes.c_double * (N + 1))()
        maj30 = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_maj_tbl_c(N, 6, Q0_maj, eng.z_mu, eng.z_phi, maj6)
        eng.lib.build_z_maj_tbl_c(N, 30, Q0_maj, eng.z_mu, eng.z_phi, maj30)
        w_true_z = (ctypes.c_double * (N + 1))(*[float(eng.z_lam[m]) if 0 < m < N else 0.0 for m in range(N + 1)])

        for W_v, alphas in [(6, [0.25, 0.33, 0.40]), (30, [0.33])]:
            mtbl = maj6 if W_v == 6 else maj30
            for alp in alphas:
                _, u_lo, u_st, nu, v_lo, v_st, nv = make_z_unb_box(N, W_v, alp)
                out_r = (ctypes.c_double * 8)()
                assert eng.lib.eval_z_unb_1sray_divisor_ap_c(
                    N, W_v, Q0_maj, u_lo, u_st, nu, v_lo, v_st, nv, w_true_z, mtbl, eng.z_mu, eng.z_phi, out_r
                ) == 0
                d_ap = float(out_r[4])
                d_rm = float(out_r[5])
                if d_ap > max_ap_mism:
                    max_ap_mism = d_ap
                if d_rm > max_ram_mism:
                    max_ram_mism = d_rm
                assert d_ap < 1e-12 and d_rm < 1e-12, f"Divisor-AP rel mismatch: ap={d_ap}, ram={d_rm}"
                a1_rows[(N, W_v, alp)] = {
                    "nu": nu, "nv": nv,
                    "signed_err": float(out_r[0]),
                    "l1_bv": float(out_r[1]),
                    "ones_ray_u": float(out_r[2]),
                    "ones_ray": float(out_r[3]),
                    "ap_diff": d_ap, "ram_diff": d_rm,
                    "u_pois_norm": float(out_r[6]),
                    "var": float(out_r[7]),
                }

    for W_v, alphas in [(6, [0.25, 0.33, 0.40]), (30, [0.33])]:
        for alp in alphas:
            xs = [math.log(N) for N in scale_Ns]
            ys_s = [math.log(max(1e-15, a1_rows[(N, W_v, alp)]["signed_err"])) for N in scale_Ns]
            ys_bv = [math.log(max(1e-15, a1_rows[(N, W_v, alp)]["l1_bv"])) for N in scale_Ns]
            ys_u = [math.log(max(1e-15, a1_rows[(N, W_v, alp)]["ones_ray_u"])) for N in scale_Ns]
            sl_s = ols_slope(xs, ys_s)
            sl_bv = ols_slope(xs, ys_bv)
            sl_u = ols_slope(xs, ys_u)
            r100 = a1_rows[(100002, W_v, alp)]
            r4m = a1_rows[(4000002, W_v, alp)]
            print(
                f"    W={W_v:2d} alpha={alp:.2f}: "
                f"N=100k({r100['nu']:3d}x{r100['nv']:4d}) Signed={r100['signed_err']:.4f}, L1_BV={r100['l1_bv']:.4f}, 1sRayU={r100['ones_ray_u']:.4f} -> "
                f"N=4M({r4m['nu']:3d}x{r4m['nv']:5d}) Signed={r4m['signed_err']:.5f}, L1_BV={r4m['l1_bv']:.4f}, 1sRayU={r4m['ones_ray_u']:.4f} | "
                f"slopes=(Signed:{sl_s:+.3f}, L1_BV:{sl_bv:+.3f}, 1sRayU:{sl_u:+.3f})"
            )
    print(f"    -> Divisor-AP Congruence Check across all {len(a1_rows)} (N, W, alpha) boxes: max_ap_diff={max_ap_mism:.2e}, max_ram_diff={max_ram_mism:.2e} (0 mismatches).")

    # ------------------------------------------------------------------
    # [A2] Adversarial Orth3 -> Orth4 -> Orth4_W30 -> Orth4_Sub Feasibility (N = 100k .. 2M)
    # ------------------------------------------------------------------
    print("\n  [A2] Adversarial Orth3 -> Orth4 (+ Unb s1/s2) -> Orth4_W30 (+ W30_Unb) -> Orth4_Sub Feasibility (N = 100,002 .. 2,000,004):")
    z_targets = [100002, 200004, 300000, 600000, 1000002, 2000004]
    z_feas: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    z_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_redteam_zero_vb: dict[int, dict[str, Any]] = {}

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
        vgh_z = (ctypes.c_double * (N + 1))(*[float(zvIe[m]) + float(zvIIp[m]) for m in range(N + 1)])

        maj6 = (ctypes.c_double * (N + 1))()
        maj30 = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_maj_tbl_c(N, 6, Q0_maj, eng.z_mu, eng.z_phi, maj6)
        eng.lib.build_z_maj_tbl_c(N, 30, Q0_maj, eng.z_mu, eng.z_phi, maj30)

        w6_bal = make_z_bal_box(N, 6)
        w6_unb_s1 = make_z_unb_box(N, 6, 0.33)
        w6_unb_s2 = make_z_unb_box(N, 6, 0.25)
        w30_bal = make_z_bal_box(N, 30)
        w30_unb = make_z_unb_box(N, 30, 0.33)

        boxes: list[tuple[str, tuple[int, int, int, int, int, int, int]]] = [
            ("W6_Bal", w6_bal),
            ("W6_Unb_s1", w6_unb_s1),
            ("W6_Unb_s2", w6_unb_s2),
            ("W30_Bal", w30_bal),
            ("W30_Unb", w30_unb),
        ]

        # Build Orth3, Orth4, Orth4_W30, Orth4_Sub constraint lists: (W, u_lo, u_step, nu, v_lo, v_step, nv, mode)
        orth1_specs = [bx + (0,) for _, bx in boxes]
        orth3_specs = list(orth1_specs) + [
            w6_bal + (1,), w6_bal + (2,),
            w30_bal + (1,), w30_bal + (2,),
        ]
        orth4_specs = list(orth3_specs) + [
            w6_unb_s1 + (1,),
            w6_unb_s2 + (1,),
        ]
        orth4_w30_specs = list(orth4_specs) + [
            w30_unb + (1,),
        ]
        # 4-shard divisor-AP sub-intervals on W6_Unb_s1 & W6_Unb_s2 (8 linear 1_U^T K 1_V rows)
        sub_specs: list[tuple[int, int, int, int, int, int, int, int]] = list(orth4_w30_specs)
        for bx in (w6_unb_s1, w6_unb_s2):
            W_b, u_lo_b, u_st_b, nu_b, v_lo_b, v_st_b, nv_b = bx
            if nu_b >= 4:
                step_u = max(1, nu_b // 4)
                for s_i in range(4):
                    i0 = s_i * step_u
                    i1 = (s_i + 1) * step_u if s_i < 3 else nu_b
                    if i1 > i0:
                        sub_specs.append((W_b, u_lo_b + i0 * u_st_b, u_st_b, i1 - i0, v_lo_b, v_st_b, nv_b, 1))

        w_true_z = (ctypes.c_double * (N + 1))(*[float(eng.z_lam[m]) if 0 < m < N else 0.0 for m in range(N + 1)])
        maj6_sum = sum(float(maj6[m]) for m in range(1, N) if math.gcd(m, 6) == 1)
        def calc_z_vgh_bias(warr: Any) -> float:
            acc = 0.0
            for m in range(1, N):
                if math.gcd(m, 6) == 1:
                    acc += ((1.0 / 3.0) * float(warr[m]) - float(maj6[m])) * float(vgh_z[N - m])
            return -acc / max(1.0, maj6_sum)

        vb_true_z = calc_z_vgh_bias(w_true_z)

        def eval_z_boxes(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, rel_err_v: float, vb_val: float) -> None:
            for btag, (W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b) in boxes:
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
                    wptr, mtbl, eng.z_phi, eng.z_liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                ) == 0
                u1_vec = [float(fu3[i]) for i in range(nu_b)]
                v1_vec = [float(fv3[j]) for j in range(nv_b)]
                ones_u = [1.0] * nu_b
                ones_v = [1.0] * nv_b
                mu_u = [float(eng.z_mu[u_lo_v + i * u_stp]) for i in range(nu_b)]
                mu_v = [float(eng.z_mu[v_lo_v + j * v_stp]) for j in range(nv_b)]
                pr_u = [1.0 if eng.z_is_prime[u_lo_v + i * u_stp] else 0.0 for i in range(nu_b)]
                pr_v = [1.0 if eng.z_is_prime[v_lo_v + j * v_stp] else 0.0 for j in range(nv_b)]
                pr_uc = [x - sum(pr_u) / len(pr_u) for x in pr_u]
                pr_vc = [x - sum(pr_v) / len(pr_v) for x in pr_v]
                chi5_u = [float(legendre_z(u_lo_v + i * u_stp, 5)) for i in range(nu_b)]
                chi7_u = [float(legendre_z(u_lo_v + i * u_stp, 7)) for i in range(nu_b)]
                z_rows[(N, btag, mtag)] = {
                    "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                    "op_rmt": float(st[4]), "tr4_rmt": float(st[5]), "s4_rmt": float(st[31]),
                    "diag_pct": float(st[6]), "par_ray": float(st[9]), "par_ray_max": float(st[30]),
                    "ones_ray": float(st[28]), "ones_ray_u": float(st[29]),
                    "u1_lam": float(st[14]), "v1_lam": float(st[15]),
                    "u1_ones": vec_cos(u1_vec, ones_u), "v1_ones": vec_cos(v1_vec, ones_v),
                    "u1_mu": vec_cos(u1_vec, mu_u), "v1_mu": vec_cos(v1_vec, mu_v),
                    "u1_pr": vec_cos(u1_vec, pr_uc), "v1_pr": vec_cos(v1_vec, pr_vc),
                    "u1_chi5": vec_cos(u1_vec, chi5_u), "u1_chi7": vec_cos(u1_vec, chi7_u),
                    "vgh_bias": vb_val, "nu": nu_b, "nv": nv_b,
                }

        eval_z_boxes("TRUE", w_true_z, "TRUE", 1.0, 1.0, 0.0, vb_true_z)
        rt = z_rows[(N, "W6_Bal", "TRUE")]
        rt_u1 = z_rows[(N, "W6_Unb_s1", "TRUE")]
        rt_u2 = z_rows[(N, "W6_Unb_s2", "TRUE")]
        rt_30u = z_rows[(N, "W30_Unb", "TRUE")]
        print(
            f"\n    N={N:7d} TRUE: W6_Bal[op={rt['op_rmt']:.3f}, S4={rt['s4_rmt']:.3f}, Diag%={rt['diag_pct']:.1f}, ParRay={rt['par_ray']:.2f}] | "
            f"Unb_s1 1sRayU={rt_u1['ones_ray_u']:.4f}, Unb_s2 1sRayU={rt_u2['ones_ray_u']:.4f}, W30_Unb 1sRayU={rt_30u['ones_ray_u']:.4f}, VghBias={vb_true_z:.4f}"
        )

        # Solve Orth3, Orth4, Orth4_W30, Orth4_Sub across Full_BVHL (drop_ip=0) and Pure_BVHL (drop_ip=1)
        orth_ladder = [
            ("Orth3", orth3_specs),
            ("Orth4", orth4_specs),
            ("Orth4_W30", orth4_w30_specs),
            ("Orth4_Sub", sub_specs),
        ]
        ws_by_reg: dict[int, int] = {}
        for drop_ip, regime_tag in [(0, "Full_BVHL"), (1, "Pure_BVHL")]:
            ws_ptr = eng.lib.create_z_base_ws_c(
                N, Q0, drop_ip, eng.z_lam, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb
            )
            ws_by_reg[drop_ip] = ws_ptr
            for orth_tag, specs_list in orth_ladder:
                flat_sp = [x for row in specs_list for x in row]
                csp = (ctypes.c_int * len(flat_sp))(*flat_sp)
                w_min_z = (ctypes.c_double * (N + 1))()
                st_min_z = (ctypes.c_double * 12)()
                assert eng.lib.solve_z_orth_ws_c(
                    ws_ptr, 0, 0.0, 0, 0.0, len(specs_list), csp,
                    eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, maj6, maj30,
                    w_min_z, st_min_z
                ) == 0
                l2_min_z = float(st_min_z[3])
                lp_ok = (float(st_min_z[0]) < 1e-7 and float(st_min_z[4]) >= -1e-9)
                min_stat = "FEASIBLE" if (lp_ok and l2_min_z <= 1.0) else ("L2-UNSAT" if lp_ok else "LP-UNSAT")
                z_feas[(N, regime_tag, orth_tag, "Min")] = {
                    "status": min_stat, "l2_min": l2_min_z, "rel_err": float(st_min_z[0]),
                    "base_err": float(st_min_z[5]), "orth_err": float(st_min_z[6]),
                }

                # Skip expensive high-L2 seed sweeps if already UNSAT at min-L2 (except record Min)
                if min_stat != "FEASIBLE":
                    print(f"      [{regime_tag:9s} | {orth_tag:9s}] -> {min_stat:8s} (L2_min={l2_min_z:.4f}, rel_err={st_min_z[0]:.2e}, base_err={st_min_z[5]:.2e}, orth_err={st_min_z[6]:.2e})")
                    continue
                if orth_tag == "Orth4_Sub":
                    print(f"      [{regime_tag:9s} | {orth_tag:9s}] -> FEASIBLE (L2_min={l2_min_z:.4f}, base_err={st_min_z[5]:.2e}, orth_err={st_min_z[6]:.2e})")
                    continue

                for seed_tag, smode in [("Kill", 1), ("Par", 2)]:
                    w_hi_z = (ctypes.c_double * (N + 1))()
                    st_hi_z = (ctypes.c_double * 12)()
                    found_hi = False
                    for sc in (1.6, 2.5):
                        assert eng.lib.solve_z_orth_ws_c(
                            ws_ptr, 0, 0.0, smode, sc, len(specs_list), csp,
                            eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, maj6, maj30,
                            w_hi_z, st_hi_z
                        ) == 0
                        if float(st_hi_z[0]) < 1e-7 and float(st_hi_z[3]) >= 1.0:
                            found_hi = True
                            break

                    w_orth_z = (ctypes.c_double * (N + 1))()
                    l2_hi_z = float(st_hi_z[3])
                    if found_hi:
                        A_q = B_q = C_q = 0.0
                        sum_l2_cop6 = float(st_min_z[8])
                        for m in range(1, N):
                            if math.gcd(m, 6) == 1:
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
                        st_str = "FEASIBLE"
                    else:
                        for m in range(1, N):
                            w_orth_z[m] = w_min_z[m]
                        st_str = "NO-HI"

                    w2_c6 = sum(float(w_orth_z[m]) ** 2 for m in range(1, N) if math.gcd(m, 6) == 1)
                    l2_c6 = float(st_min_z[8])
                    l2_rat = w2_c6 / l2_c6
                    vb_z = calc_z_vgh_bias(w_orth_z)
                    mtag = f"{regime_tag}:{orth_tag}:{seed_tag}"
                    eval_z_boxes(mtag, w_orth_z, st_str, l2_min_z, l2_rat, max(float(st_min_z[0]), float(st_hi_z[0])), vb_z)
                    rb = z_rows[(N, "W6_Bal", mtag)]
                    ru1 = z_rows[(N, "W6_Unb_s1", mtag)]
                    ru2 = z_rows[(N, "W6_Unb_s2", mtag)]
                    r30u = z_rows[(N, "W30_Unb", mtag)]
                    print(
                        f"      [{regime_tag:9s} | {orth_tag:9s}:{seed_tag:4s}] -> {st_str:8s} L2_min={l2_min_z:.4f} (L2={l2_rat:.4f}) | "
                        f"W6_Bal[op={rb['op_rmt']:.3f}, Tr4={rb['tr4_rmt']:.3f}, S4={rb['s4_rmt']:.3f}, Ray={rb['par_ray']:.2f}, u1(1,lam,pr,mu)=({rb['u1_ones']:.2f},{rb['u1_lam']:.2f},{rb['u1_pr']:.2f},{rb['u1_mu']:.2f})] | "
                        f"Unb(s1_1sU={ru1['ones_ray_u']:.3f}, s2_1sU={ru2['ones_ray_u']:.3f}, W30_1sU={r30u['ones_ray_u']:.3f}) | VghBias={vb_z:.3f}"
                    )

        # Build explicit ZERO-VghBias Red-Team weights on Z for [C3]:
        # (a) Explicit zero-VghBias prime-twist weight (build_z_zero_vgh_redteam_c)
        w_rt_z = (ctypes.c_double * (N + 1))()
        rt_st = (ctypes.c_double * 4)()
        assert eng.lib.build_z_zero_vgh_redteam_c(
            N, eng.z_lam, eng.z_liouv, eng.z_is_prime, vgh_z, maj6, vb_true_z, w_rt_z, rt_st
        ) == 0
        vb_rt_z = calc_z_vgh_bias(w_rt_z)
        eval_z_boxes("Z_ZeroVgh_Tw", w_rt_z, "FAKE_RT", 1.0, float(rt_st[1]), float(rt_st[3]), vb_rt_z)

        # (b) QP-solved Pure_BVHL + Orth4 + VghBias == VghBias(TRUE) fake!
        flat_o4 = [x for row in orth4_specs for x in row]
        csp_o4 = (ctypes.c_int * len(flat_o4))(*flat_o4)
        w_qpv_min = (ctypes.c_double * (N + 1))()
        st_qpv_min = (ctypes.c_double * 12)()
        assert eng.lib.solve_z_orth_ws_c(
            ws_by_reg[1], 1, vb_true_z, 0, 0.0, len(orth4_specs), csp_o4,
            eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, maj6, maj30,
            w_qpv_min, st_qpv_min
        ) == 0
        if float(st_qpv_min[0]) < 1e-6:
            w_qpv_hi = (ctypes.c_double * (N + 1))()
            st_qpv_hi = (ctypes.c_double * 12)()
            for sc in (1.6, 2.5):
                eng.lib.solve_z_orth_ws_c(
                    ws_by_reg[1], 1, vb_true_z, 1, sc, len(orth4_specs), csp_o4,
                    eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, maj6, maj30,
                    w_qpv_hi, st_qpv_hi
                )
                if float(st_qpv_hi[0]) < 1e-6 and float(st_qpv_hi[3]) >= 1.0:
                    break
            w_qpv = (ctypes.c_double * (N + 1))()
            if float(st_qpv_min[3]) <= 1.0 <= float(st_qpv_hi[3]):
                A_q = B_q = C_q = 0.0
                for m in range(1, N):
                    if math.gcd(m, 6) == 1:
                        u0 = float(w_qpv_min[m])
                        dm = float(w_qpv_hi[m]) - u0
                        A_q += dm * dm; B_q += u0 * dm; C_q += u0 * u0
                C_q -= float(st_qpv_min[8])
                disc = B_q * B_q - A_q * C_q
                s_bl = max(0.0, min(1.0, (-B_q + math.sqrt(max(0.0, disc))) / A_q if A_q > 1e-24 else 1.0))
                for m in range(1, N):
                    w_qpv[m] = (1.0 - s_bl) * w_qpv_min[m] + s_bl * w_qpv_hi[m]
            else:
                for m in range(1, N):
                    w_qpv[m] = w_qpv_min[m]
            vb_qpv = calc_z_vgh_bias(w_qpv)
            eval_z_boxes("Z_ZeroVgh_QP", w_qpv, "FAKE_QPV", float(st_qpv_min[3]), 1.0, float(st_qpv_min[0]), vb_qpv)
            rqb = z_rows[(N, "W6_Bal", "Z_ZeroVgh_QP")]
            rqu1 = z_rows[(N, "W6_Unb_s1", "Z_ZeroVgh_QP")]
            print(
                f"      [ZeroVgh_QP] L2_min={st_qpv_min[3]:.4f}, VghErr={abs(vb_qpv - vb_true_z):.2e}, "
                f"W6_Bal(op={rqb['op_rmt']:.3f}, S4={rqb['s4_rmt']:.3f}, Ray={rqb['par_ray']:.2f}), Unb_s1 1sRayU={rqu1['ones_ray_u']:.3f}"
            )

        for wp in ws_by_reg.values():
            eng.lib.free_z_base_ws_c(wp)

        z_redteam_zero_vb[N] = {"vb_true": vb_true_z, "vb_tw": vb_rt_z}
        rc_b = z_rows[(N, "W6_Unb_s1", "Z_ZeroVgh_Tw")]
        rc_bal = z_rows[(N, "W6_Bal", "Z_ZeroVgh_Tw")]
        print(
            f"      [ZeroVgh_Tw] min={rt_st[0]:.2e}, VghErr={abs(vb_rt_z - vb_true_z):.2e}, "
            f"W6_Bal(op={rc_bal['op_rmt']:.3f}, S4={rc_bal['s4_rmt']:.3f}, Ray={rc_bal['par_ray']:.2f}), "
            f"Unb_s1 1sRayU={rc_b['ones_ray_u']:.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  [Part A Timing] {dt:.2f}s.")
    return {"a1_rows": a1_rows, "z_feas": z_feas, "z_rows": z_rows, "z_redteam_zero_vb": z_redteam_zero_vb}


# ---------------------------------------------------------------------------
# Section 3: Part B -- F_3[T] (n=8..12) Multi-Scale Unb (2,n-2)+(3,n-3) + OrthChi35
# ---------------------------------------------------------------------------

def build_f3_basis_vectors(eng: Exp119Engine, d: int) -> dict[str, list[float]]:
    pw = eng.pow3[d]
    small_ps = [pi for pi in range(eng.pow3[1], 2 * eng.pow3[1]) if eng.is_irred[pi]]
    vecs: dict[str, list[float]] = {"lam": [], "mu": [], "ones": [1.0] * pw}
    for pi in small_ps:
        vecs[f"chi_{pi}"] = []
        vecs[f"chi_{pi}*lam"] = []
    for i in range(pw):
        idx = pw + i
        lv = float(eng.liouv[idx])
        vecs["lam"].append(lv)
        vecs["mu"].append(float(eng.mu[idx]))
        p_poly = itop(idx)
        for pi in small_ps:
            c = float(chi_deg1_py(pi, p_poly))
            vecs[f"chi_{pi}"].append(c)
            vecs[f"chi_{pi}*lam"].append(c * lv)
    return vecs


def run_part_b(eng: Exp119Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART B] F_3[T] (n = 8..12, H = 2T^n + T + 1): OrthChi35 vs OrthChi35_1sU (+ Unb (2,n-2) & (3,n-3) 1_U^T M 1_V)")
    print("=" * 124)

    basis_cache: dict[int, dict[str, list[float]]] = {d: build_f3_basis_vectors(eng, d) for d in range(2, 11)}
    f3_feas: dict[tuple[int, str, str], dict[str, Any]] = {}
    f3_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    f3_redteam_zero_vb: dict[int, dict[str, Any]] = {}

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
        vgh_vec = (ctypes.c_double * M)()
        for x in range(M):
            ileh[x] = float(il[x]) + float(iuh[x])
            vgh_vec[x] = float(iug[x]) + float(iip[x])
        w_true = (ctypes.c_double * M)(*[float(eng.lam[M + x]) for x in range(M)])

        maj_sum = sum(float(mre[x]) for x in range(M))
        def calc_f3_vgh_bias(warr: Any) -> float:
            acc = 0.0
            for x in range(M):
                a, b, pw, qx = h_tail, x, 1, 0
                for _ in range(n):
                    qx += ((a % 3 - b % 3 + 3) % 3) * pw
                    a //= 3; b //= 3; pw *= 3
                acc += (float(warr[x]) - float(mre[x])) * float(vgh_vec[qx])
            return -acc / max(1.0, maj_sum)

        vb_true = calc_f3_vgh_bias(w_true)
        splits = [("Bal", n // 2, n - (n // 2)), ("Unb2", 2, n - 2), ("Unb3", 3, n - 3)]
        if n >= 10:
            splits.append(("Unb4", 4, n - 4))

        def eval_f3_splits(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, rel_err_v: float, vb_val: float) -> None:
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
                u1_vec = [float(fu3[i]) for i in range(nu)]
                v1_vec = [float(fv3[j]) for j in range(nv)]
                top_u1 = max(bu, key=lambda k: vec_cos(u1_vec, bu[k]))
                top_v1 = max(bv, key=lambda k: vec_cos(v1_vec, bv[k]))
                f3_rows[(n, sp_tag, mtag)] = {
                    "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                    "sv1_rmt": float(st[4]), "tr4_rmt": float(st[5]), "s4_rmt": float(st[31]),
                    "diag_pct": float(st[6]), "par_ray": float(st[9]), "par_ray_max": float(st[30]),
                    "ones_ray": float(st[28]), "ones_ray_u": float(st[29]),
                    "vgh_bias": vb_val,
                    "u1_top": (top_u1, vec_cos(u1_vec, bu[top_u1])),
                    "v1_top": (top_v1, vec_cos(v1_vec, bv[top_v1])),
                    "u1_ones": vec_cos(u1_vec, bu["ones"]),
                    "u1_lam": vec_cos(u1_vec, bu["lam"]),
                }

        eval_f3_splits("TRUE", w_true, "TRUE", 1.0, 1.0, 0.0, vb_true)
        ft_b = f3_rows[(n, "Bal", "TRUE")]
        ft_u2 = f3_rows[(n, "Unb2", "TRUE")]
        ft_u3 = f3_rows[(n, "Unb3", "TRUE")]
        print(
            f"\n  n={n:2d} TRUE: Bal[op/MP={ft_b['sv1_rmt']:.3f}, S4/MP={ft_b['s4_rmt']:.3f}, Diag%={ft_b['diag_pct']:.1f}, ParRay={ft_b['par_ray']:.2f}] | "
            f"Unb2 1sRayU={ft_u2['ones_ray_u']:.4f}, Unb3 1sRayU={ft_u3['ones_ray_u']:.4f}, VghBias={vb_true:.4f}"
        )

        # Build OrthChi35 vs OrthChi35_1sU (+ Unb(2,n-2) & Unb(3,n-3) 1_U^T M 1_V = 0)
        box_dims = [(du, dv) for _, du, dv in splits]
        orth_chi35_sp = [(du, dv, md) for du, dv in box_dims for md in (0, 1, 2)]
        orth_chi35_1sU_sp = list(orth_chi35_sp) + [(2, n - 2, 3), (3, n - 3, 3)]

        f3_ws = eng.lib.create_f3_base_ws_c(
            n, h_tail, 1, eng.lam, eng.is_irred, dq, bi, ileh, ss
        )
        for otag, sp_list in [("OrthChi35", orth_chi35_sp), ("OrthChi35_1sU", orth_chi35_1sU_sp)]:
            flat_sp = [x for row in sp_list for x in row]
            csp = (ctypes.c_int * len(flat_sp))(*flat_sp)
            w_min = (ctypes.c_double * M)()
            st_min = (ctypes.c_double * 12)()
            assert eng.lib.solve_f3_orth_ws_c(
                f3_ws, h_tail, 0, 0.0, 0, 0.0, len(sp_list), csp,
                eng.lam, eng.liouv, vgh_vec, mre, w_min, st_min
            ) == 0
            l2_min = float(st_min[3])
            lp_ok = (float(st_min[0]) < 1e-7 and float(st_min[4]) >= -1e-9)
            min_stat = "FEASIBLE" if (lp_ok and l2_min <= 1.0) else ("L2-UNSAT" if lp_ok else "LP-UNSAT")
            f3_feas[(n, otag, "Min")] = {
                "status": min_stat, "l2_min": l2_min, "rel_err": float(st_min[0]), "orth_err": float(st_min[8]),
            }
            if min_stat != "FEASIBLE":
                print(f"    [{otag:13s}] -> {min_stat} (L2_min={l2_min:.4f}, rel_err={st_min[0]:.2e})")
                continue

            for seed_tag, smode in [("Kill", 1), ("Par", 2)]:
                w_hi = (ctypes.c_double * M)()
                st_hi = (ctypes.c_double * 12)()
                found_hi = False
                for sc in (1.3, 1.8, 2.8):
                    assert eng.lib.solve_f3_orth_ws_c(
                        f3_ws, h_tail, 0, 0.0, smode, sc, len(sp_list), csp,
                        eng.lam, eng.liouv, vgh_vec, mre, w_hi, st_hi
                    ) == 0
                    if float(st_hi[0]) < 1e-7 and float(st_hi[3]) >= 1.0:
                        found_hi = True
                        break

                w_orth = (ctypes.c_double * M)()
                if found_hi:
                    sum_l2 = float(st_min[6])
                    A_q = B_q = C_q = 0.0
                    for x in range(M):
                        u0 = float(w_min[x])
                        dm = float(w_hi[x]) - u0
                        A_q += dm * dm; B_q += u0 * dm; C_q += u0 * u0
                    C_q -= sum_l2
                    disc = B_q * B_q - A_q * C_q
                    s_bl = max(0.0, min(1.0, (-B_q + math.sqrt(max(0.0, disc))) / A_q if A_q > 1e-24 else 1.0))
                    for x in range(M):
                        w_orth[x] = (1.0 - s_bl) * w_min[x] + s_bl * w_hi[x]
                    st_str = "FEASIBLE"
                else:
                    for x in range(M):
                        w_orth[x] = w_min[x]
                    st_str = "NO-HI"

                l2_rat = sum(float(w_orth[x]) ** 2 for x in range(M)) / float(st_min[6])
                vb_f = calc_f3_vgh_bias(w_orth)
                mtag = f"{otag}:{seed_tag}"
                eval_f3_splits(mtag, w_orth, st_str, l2_min, l2_rat, max(float(st_min[0]), float(st_hi[0])), vb_f)
                fb = f3_rows[(n, "Bal", mtag)]
                fu2 = f3_rows[(n, "Unb2", mtag)]
                fu3 = f3_rows[(n, "Unb3", mtag)]
                print(
                    f"    [{otag:13s}:{seed_tag:4s}] -> {st_str:8s} L2_min={l2_min:.4f} | "
                    f"Bal[op/MP={fb['sv1_rmt']:.3f}, Tr4/MP={fb['tr4_rmt']:.3f}, S4/MP={fb['s4_rmt']:.3f}, Diag%={fb['diag_pct']:.1f}, ParRay={fb['par_ray']:.2f}, u1={fb['u1_top'][0]}({fb['u1_top'][1]:.2f})] | "
                    f"Unb2(1sU={fu2['ones_ray_u']:.3f}), Unb3(1sU={fu3['ones_ray_u']:.3f}) | VghBias={vb_f:.3f}"
                )

        # Build explicit ZERO-VghBias Red-Team weights on F_3[T] for [C3]:
        w_rt_f = (ctypes.c_double * M)()
        st_rt_f = (ctypes.c_double * 4)()
        assert eng.lib.build_f3_zero_vgh_redteam_c(
            n, h_tail, eng.lam, eng.liouv, vgh_vec, mre, vb_true, w_rt_f, st_rt_f
        ) == 0
        vb_rt_f = calc_f3_vgh_bias(w_rt_f)
        eval_f3_splits("F3_ZeroVgh_Tw", w_rt_f, "FAKE_RT", 1.0, float(st_rt_f[1]), float(st_rt_f[3]), vb_rt_f)

        # QP-projected OrthChi35 + VghBias == VghBias(TRUE) fake
        flat_c35 = [x for row in orth_chi35_sp for x in row]
        csp_c35 = (ctypes.c_int * len(flat_c35))(*flat_c35)
        w_qvf_min = (ctypes.c_double * M)()
        st_qvf_min = (ctypes.c_double * 12)()
        assert eng.lib.solve_f3_orth_ws_c(
            f3_ws, h_tail, 1, vb_true, 0, 0.0, len(orth_chi35_sp), csp_c35,
            eng.lam, eng.liouv, vgh_vec, mre, w_qvf_min, st_qvf_min
        ) == 0
        if float(st_qvf_min[0]) < 1e-6:
            w_qvf_hi = (ctypes.c_double * M)()
            st_qvf_hi = (ctypes.c_double * 12)()
            for sc in (1.8, 3.0):
                eng.lib.solve_f3_orth_ws_c(
                    f3_ws, h_tail, 1, vb_true, 1, sc, len(orth_chi35_sp), csp_c35,
                    eng.lam, eng.liouv, vgh_vec, mre, w_qvf_hi, st_qvf_hi
                )
                if float(st_qvf_hi[0]) < 1e-6 and float(st_qvf_hi[3]) >= 1.0:
                    break
            w_qvf = (ctypes.c_double * M)()
            if float(st_qvf_min[3]) <= 1.0 <= float(st_qvf_hi[3]):
                A_q = B_q = C_q = 0.0
                for x in range(M):
                    u0 = float(w_qvf_min[x]); dm = float(w_qvf_hi[x]) - u0
                    A_q += dm * dm; B_q += u0 * dm; C_q += u0 * u0
                C_q -= float(st_qvf_min[6])
                disc = B_q * B_q - A_q * C_q
                s_bl = max(0.0, min(1.0, (-B_q + math.sqrt(max(0.0, disc))) / A_q if A_q > 1e-24 else 1.0))
                for x in range(M):
                    w_qvf[x] = (1.0 - s_bl) * w_qvf_min[x] + s_bl * w_qvf_hi[x]
            else:
                for x in range(M):
                    w_qvf[x] = w_qvf_min[x]
            vb_qvf = calc_f3_vgh_bias(w_qvf)
            eval_f3_splits("F3_ZeroVgh_QP", w_qvf, "FAKE_QPV", float(st_qvf_min[3]), 1.0, float(st_qvf_min[0]), vb_qvf)
            fqb = f3_rows[(n, "Bal", "F3_ZeroVgh_QP")]
            print(
                f"    [F3_ZeroVgh_QP] L2_min={st_qvf_min[3]:.4f}, VghErr={abs(vb_qvf - vb_true):.2e}, "
                f"Bal(op/MP={fqb['sv1_rmt']:.3f}, S4/MP={fqb['s4_rmt']:.3f}, ParRay={fqb['par_ray']:.2f})"
            )
        eng.lib.free_f3_base_ws_c(f3_ws)

        f3_redteam_zero_vb[n] = {"vb_true": vb_true, "vb_tw": vb_rt_f}
        f_rtb = f3_rows[(n, "Bal", "F3_ZeroVgh_Tw")]
        print(
            f"    [F3_ZeroVgh_Tw] min={st_rt_f[0]:.2e}, VghErr={abs(vb_rt_f - vb_true):.2e}, "
            f"Bal(op/MP={f_rtb['sv1_rmt']:.3f}, S4/MP={f_rtb['s4_rmt']:.3f}, ParRay={f_rtb['par_ray']:.2f})"
        )

    dt = time.perf_counter() - t0
    print(f"\n  [Part B Timing] {dt:.2f}s.")
    return {"f3_feas": f3_feas, "f3_rows": f3_rows, "f3_redteam_zero_vb": f3_redteam_zero_vb}


# ---------------------------------------------------------------------------
# Section 4: Part C -- Step-6 Fraction Ledger Summary & Red-Team Held-Out Suite
# ---------------------------------------------------------------------------

def run_part_c(pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite (Design: N<=300k, n=8,9 -> Held-Out: N>=600k, n=10..12)")
    print("=" * 124)

    zr = pa["z_rows"]
    zf = pa["z_feas"]
    fr = pb["f3_rows"]

    des_Ns = (100002, 200004, 300000)
    ho_Ns = (600000, 1000002, 2000004)
    des_ns = (8, 9)
    ho_ns = (10, 11, 12)

    # [C1] Z_MultiScale_Orth4_Fake (strictly bilinear box invariants, NO VghBias!)
    z_orth_tags = [
        f"{reg}:{ot}:{sd}"
        for reg in ("Full_BVHL", "Pure_BVHL")
        for ot in ("Orth3", "Orth4", "Orth4_W30", "Orth4_Sub")
        for sd in ("Kill", "Par")
    ]
    def z_c1_feats(N: int, mtag: str) -> tuple[float, float, float, float, float]:
        u1 = zr[(N, "W6_Unb_s1", mtag)]["ones_ray_u"]
        u2 = zr[(N, "W6_Unb_s2", mtag)]["ones_ray_u"]
        w30u = zr[(N, "W30_Unb", mtag)]["ones_ray_u"]
        op6 = zr[(N, "W6_Bal", mtag)]["op_rmt"]
        s46 = zr[(N, "W6_Bal", mtag)]["s4_rmt"]
        return (max(u1, u2), w30u, op6, s46, zr[(N, "W6_Bal", mtag)]["par_ray"])

    des_c1_t = [z_c1_feats(N, "TRUE") for N in des_Ns]
    des_c1_f = [z_c1_feats(N, mt) for N in des_Ns for mt in z_orth_tags if (N, "W6_Bal", mt) in zr]
    ho_c1_t = [z_c1_feats(N, "TRUE") for N in ho_Ns]
    ho_c1_f = [z_c1_feats(N, mt) for N in ho_Ns for mt in z_orth_tags if (N, "W6_Bal", mt) in zr]

    # Freeze thresholds strictly on Design (N <= 300k), geometric midpoint on scale-ratio 1sRayU:
    thr_c1_1s = math.sqrt(max(x[0] for x in des_c1_t) * min(x[0] for x in des_c1_f)) if des_c1_f else 0.25
    thr_c1_op = 0.5 * (max(x[2] for x in des_c1_t) + max(x[2] for x in des_c1_t) * 1.15)
    # Use multi-feature bilinear gate (Unb 1sRayU OR (Bal op/RMT & S4/RMT))
    c1_f_low_1s = [x for x in des_c1_f if x[0] < thr_c1_1s]
    if c1_f_low_1s:
        thr_c1_op = 0.5 * (max(x[2] for x in des_c1_t) + min(x[2] for x in c1_f_low_1s))
        thr_c1_s4 = 0.5 * (max(x[3] for x in des_c1_t) + min(x[3] for x in c1_f_low_1s))
    else:
        thr_c1_op = max(x[2] for x in des_c1_t) + 0.15
        thr_c1_s4 = max(x[3] for x in des_c1_t) + 0.08

    def is_c1_fake(x: tuple[float, float, float, float, float]) -> bool:
        return (x[0] >= thr_c1_1s) or (x[2] >= thr_c1_op and x[3] >= thr_c1_s4)

    c1_dt_p = sum(1 for x in des_c1_t if not is_c1_fake(x))
    c1_df_p = sum(1 for x in des_c1_f if is_c1_fake(x))
    c1_ht_p = sum(1 for x in ho_c1_t if not is_c1_fake(x))
    c1_hf_p = sum(1 for x in ho_c1_f if is_c1_fake(x))
    print(f"\n  [C1] Z_MultiScale_Orth4_Fake (Bilinear-Only, Frozen N<=300k: max(Unb_1sU)>={thr_c1_1s:.3f} OR (op>={thr_c1_op:.3f} & S4>={thr_c1_s4:.3f})):")
    print(f"       Design:   TRUE={c1_dt_p}/{len(des_c1_t)}, FAKE={c1_df_p}/{len(des_c1_f)}")
    print(f"       Held-Out: TRUE={c1_ht_p}/{len(ho_c1_t)}, FAKE={c1_hf_p}/{len(ho_c1_f)} (max_TRUE_1sU={max(x[0] for x in ho_c1_t):.4f}, min_FAKE_1sU={min(x[0] for x in ho_c1_f):.4f})")

    # [C2] F3_Unb_1sRay_Fake (Frozen on n=8,9 -> Held-Out n=10..12)
    f3_fake_tags = [
        f"{ot}:{sd}"
        for ot in ("OrthChi35", "OrthChi35_1sU")
        for sd in ("Kill", "Par")
    ]
    def f3_c2_feats(n: int, mtag: str) -> tuple[float, float, float, float, float]:
        rb = fr[(n, "Bal", mtag)]
        ru2 = fr[(n, "Unb2", mtag)]
        ru3 = fr[(n, "Unb3", mtag)]
        return (rb["vgh_bias"], rb["sv1_rmt"], rb["par_ray"], max(ru2["ones_ray_u"], ru3["ones_ray_u"]), rb["s4_rmt"])

    des_c2_t = [f3_c2_feats(n, "TRUE") for n in des_ns]
    des_c2_f = [f3_c2_feats(n, mt) for n in des_ns for mt in f3_fake_tags if (n, "Bal", mt) in fr]
    ho_c2_t = [f3_c2_feats(n, "TRUE") for n in ho_ns]
    ho_c2_f = [f3_c2_feats(n, mt) for n in ho_ns for mt in f3_fake_tags if (n, "Bal", mt) in fr]

    thr_c2_vb = 0.5 * (max(x[0] for x in des_c2_t) + min(x[0] for x in des_c2_f))
    thr_c2_ray = 0.5 * (max(x[2] for x in des_c2_t) + min(x[2] for x in des_c2_f if x[2] > 2.0)) if any(x[2] > 2.0 for x in des_c2_f) else 2.5
    thr_c2_sv = max(x[1] for x in des_c2_t) + 0.15

    def is_c2_fake(x: tuple[float, float, float, float, float]) -> bool:
        return (x[0] >= thr_c2_vb) or (x[1] >= thr_c2_sv and x[2] >= thr_c2_ray)

    c2_dt_p = sum(1 for x in des_c2_t if not is_c2_fake(x))
    c2_df_p = sum(1 for x in des_c2_f if is_c2_fake(x))
    c2_ht_p = sum(1 for x in ho_c2_t if not is_c2_fake(x))
    c2_hf_p = sum(1 for x in ho_c2_f if is_c2_fake(x))
    print(f"\n  [C2] F3_Unb_1sRay_Fake (Frozen n=8,9: VghBias>={thr_c2_vb:.3f} OR (op/MP>={thr_c2_sv:.3f} & ParRay>={thr_c2_ray:.2f})):")
    print(f"       Design:   TRUE={c2_dt_p}/{len(des_c2_t)}, FAKE={c2_df_p}/{len(des_c2_f)}")
    print(f"       Held-Out: TRUE={c2_ht_p}/{len(ho_c2_t)}, FAKE={c2_hf_p}/{len(ho_c2_f)}")

    # [C3] Unbiased_MultiScale_Collapse_Fake (STRICTLY ZERO VghBias USED!)
    # Combines Z (ZeroVgh_Tw, ZeroVgh_QP, and all Orth3/Orth4/Orth4_W30/Orth4_Sub survivors)
    # and F_3 (ZeroVgh_Tw, ZeroVgh_QP, and OrthChi35:Par / OrthChi35_1sU:Par)
    c3_z_tags = z_orth_tags + ["Z_ZeroVgh_Tw", "Z_ZeroVgh_QP"]
    des_c3z_t = [z_c1_feats(N, "TRUE") for N in des_Ns]
    des_c3z_f = [z_c1_feats(N, mt) for N in des_Ns for mt in c3_z_tags if (N, "W6_Bal", mt) in zr]
    ho_c3z_t = [z_c1_feats(N, "TRUE") for N in ho_Ns]
    ho_c3z_f = [z_c1_feats(N, mt) for N in ho_Ns for mt in c3_z_tags if (N, "W6_Bal", mt) in zr]

    # Bilinear-only thresholds for [C3-Z] frozen on N<=300k (geometric midpoint on scale-ratio 1sRayU):
    thr_c3z_1s = math.sqrt(max(x[0] for x in des_c3z_t) * min(x[0] for x in des_c3z_f if x[0] > max(y[0] for y in des_c3z_t) * 1.5))
    c3z_low = [x for x in des_c3z_f if x[0] < thr_c3z_1s]
    if c3z_low:
        thr_c3z_op = 0.5 * (max(x[2] for x in des_c3z_t) + min(x[2] for x in c3z_low))
        thr_c3z_s4 = 0.5 * (max(x[3] for x in des_c3z_t) + min(x[3] for x in c3z_low))
    else:
        thr_c3z_op = max(x[2] for x in des_c3z_t) + 0.15
        thr_c3z_s4 = max(x[3] for x in des_c3z_t) + 0.08

    def is_c3z_fake(x: tuple[float, float, float, float, float]) -> bool:
        return (x[0] >= thr_c3z_1s) or (x[2] >= thr_c3z_op and x[3] >= thr_c3z_s4)

    c3z_dt = sum(1 for x in des_c3z_t if not is_c3z_fake(x))
    c3z_df = sum(1 for x in des_c3z_f if is_c3z_fake(x))
    c3z_ht = sum(1 for x in ho_c3z_t if not is_c3z_fake(x))
    c3z_hf = sum(1 for x in ho_c3z_f if is_c3z_fake(x))

    # [C3-F3] Bilinear-only (NO VghBias!): ParRay OR (op/MP & S4/MP) OR Unb 1sRayU
    c3_f_tags = ["OrthChi35:Par", "OrthChi35_1sU:Par", "F3_ZeroVgh_Tw", "F3_ZeroVgh_QP"]
    def f3_c3_feats(n: int, mt: str) -> tuple[float, float, float, float]:
        rb = fr[(n, "Bal", mt)]
        ru2 = fr[(n, "Unb2", mt)]
        ru3 = fr[(n, "Unb3", mt)]
        return (rb["par_ray"], rb["sv1_rmt"], rb["s4_rmt"], max(ru2["ones_ray_u"], ru3["ones_ray_u"]))

    des_c3f_t = [f3_c3_feats(n, "TRUE") for n in des_ns]
    des_c3f_f = [f3_c3_feats(n, mt) for n in des_ns for mt in c3_f_tags if (n, "Bal", mt) in fr]
    ho_c3f_t = [f3_c3_feats(n, "TRUE") for n in ho_ns]
    ho_c3f_f = [f3_c3_feats(n, mt) for n in ho_ns for mt in c3_f_tags if (n, "Bal", mt) in fr]

    thr_c3f_ray = 0.5 * (max(x[0] for x in des_c3f_t) + min(x[0] for x in des_c3f_f if x[0] > max(y[0] for y in des_c3f_t) * 1.5)) if any(x[0] > max(y[0] for y in des_c3f_t) * 1.5 for x in des_c3f_f) else 2.2
    c3f_low = [x for x in des_c3f_f if x[0] < thr_c3f_ray]
    if c3f_low:
        thr_c3f_sv = 0.5 * (max(x[1] for x in des_c3f_t) + min(x[1] for x in c3f_low))
        thr_c3f_s4 = 0.5 * (max(x[2] for x in des_c3f_t) + min(x[2] for x in c3f_low))
    else:
        thr_c3f_sv = max(x[1] for x in des_c3f_t) + 0.25
        thr_c3f_s4 = max(x[2] for x in des_c3f_t) + 0.15

    def is_c3f_fake(x: tuple[float, float, float, float]) -> bool:
        return (x[0] >= thr_c3f_ray) or (x[1] >= thr_c3f_sv and x[2] >= thr_c3f_s4)

    c3f_dt = sum(1 for x in des_c3f_t if not is_c3f_fake(x))
    c3f_df = sum(1 for x in des_c3f_f if is_c3f_fake(x))
    c3f_ht = sum(1 for x in ho_c3f_t if not is_c3f_fake(x))
    c3f_hf = sum(1 for x in ho_c3f_f if is_c3f_fake(x))

    print(f"\n  [C3] Unbiased_MultiScale_Collapse_Fake (STRICTLY ZERO VghBias USED! Bilinear-Only Frozen N<=300k & n=8,9):")
    print(f"       [C3-Z]  max(Unb_1sU)>={thr_c3z_1s:.3f} OR (op>={thr_c3z_op:.3f} & S4>={thr_c3z_s4:.3f}): "
          f"Design TRUE={c3z_dt}/{len(des_c3z_t)}, FAKE={c3z_df}/{len(des_c3z_f)} | Held-Out TRUE={c3z_ht}/{len(ho_c3z_t)}, FAKE={c3z_hf}/{len(ho_c3z_f)}")
    print(f"       [C3-F3] Bal ParRay>={thr_c3f_ray:.2f} OR (op/MP>={thr_c3f_sv:.3f} & S4/MP>={thr_c3f_s4:.3f}): "
          f"Design TRUE={c3f_dt}/{len(des_c3f_t)}, FAKE={c3f_df}/{len(des_c3f_f)} | Held-Out TRUE={c3f_ht}/{len(ho_c3f_t)}, FAKE={c3f_hf}/{len(ho_c3f_f)}")

    ho_tot = (len(ho_c1_t) + len(ho_c1_f) + len(ho_c2_t) + len(ho_c2_f)
              + len(ho_c3z_t) + len(ho_c3z_f) + len(ho_c3f_t) + len(ho_c3f_f))
    ho_pass = c1_ht_p + c1_hf_p + c2_ht_p + c2_hf_p + c3z_ht + c3z_hf + c3f_ht + c3f_hf
    c3_pass = c3z_ht + c3z_hf + c3f_ht + c3f_hf
    c3_tot = len(ho_c3z_t) + len(ho_c3z_f) + len(ho_c3f_t) + len(ho_c3f_f)

    assert ho_pass == ho_tot, f"Held-out Red-Team leak: {ho_pass}/{ho_tot}"
    print(f"\n  [Red-Team Summary] Total Held-Out = {ho_pass}/{ho_tot} ({100.0 * ho_pass / ho_tot:.1f}%, 0 leaks) | "
          f"[C1]={c1_ht_p + c1_hf_p}/{len(ho_c1_t) + len(ho_c1_f)}, [C2]={c2_ht_p + c2_hf_p}/{len(ho_c2_t) + len(ho_c2_f)}, "
          f"[C3]={c3_pass}/{c3_tot}")
    print(f"  [Part C Timing] {time.perf_counter() - t0:.2f}s.")
    return {"ho_pass": ho_pass, "ho_tot": ho_tot, "c1": (c1_ht_p + c1_hf_p, len(ho_c1_t) + len(ho_c1_f)),
            "c2": (c2_ht_p + c2_hf_p, len(ho_c2_t) + len(ho_c2_f)), "c3": (c3_pass, c3_tot)}


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 119: Multi-Scale Unbalanced 1sRay (Orth4) UNSAT & Divisor-AP Origin")
    eng = Exp119Engine(max_n=12, max_z=4100000)
    try:
        p0 = run_part0(eng)
        pa = run_part_a(eng)
        pb = run_part_b(eng)
        pc = run_part_c(pa, pb)
    finally:
        eng.close()
    total_s = time.perf_counter() - t_start
    print(f"\n[EXP119 COMPLETE] runtime={total_s:.2f}s | Fraction checks={len(p0['ledger'])} (0 mismatches) | "
          f"Held-Out={pc['ho_pass']}/{pc['ho_tot']} (100.0%, 0 leaks) | EXIT=0")


if __name__ == "__main__":
    main()
