#!/usr/bin/env python3
"""
exp88_Z_siegel_walfisz_polylog_Q0_U2048_and_F3_log_d0_typeII.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 88 (Follow-up to exp83):
  Part 0 -- Exact Ground-Truth Verification (0 mismatches):
            [0A] F_3[T] (n = 8..12): Reproduce exp69/exp73/exp83 balanced F_II_minor (> floor(n/3)),
                 verify F_all == M_major + F_II_minor (< 1e-11), 3-term Vaughan Lam == I + II_bal + II_unbal
                 (< 1e-13), Lam_I_hat == 0 on d_Q > floor(n/3) (< 1e-13), and Q1=Q2 multi-split C engine vs
                 brute-force (Q1, Q2) on n = 8, 9 (< 1e-10).
            [0B] Z (N <= 17,000,000): Primary vs Linear-SPF vs Python (100k) sieves, Dirichlet identities
                 (< 1e-10), W=6 Ramanujan closed form vs complex Farey sum & periodic DFT (< 1e-11),
                 and exact DFT Plancherel/disjointness & F_all^Z == M_major^Z + F_II_minor^Z up to
                 U = 2048 (N = 2^{24}-2 = 16,777,214 & N_{6|N} = 16,777,212; L = 2^{25}).
  Part A -- Z Siegel-Walfisz Polylog Q_0 = (ln N)^B Sweep up to U = 2048 (N ~ 16.7M, W = 1 & W = 6):
            [A1] Balanced U in {128, 256, 512, 1024, 2048} (W = 1 and W = 6 -> Ma ~ U/3) AND unbalanced
                 HB_1/3 (N ~ 4.19M & N ~ 16.7M) across:
                   Q_0 in {0 (F_full), 1 (mean), 6, 12, ceil(ln N), ceil((ln N)^{1.5}),
                           ceil((ln N)^2), floor(N^{1/4}), floor(N^{1/3})}
                 measuring op/QVE, op/RMT, Diag%, Off/Diag, R1b/N, Re_N, Ce_N, C^Z(u1, u2)
                 (RMS(C)/sqrt(V), Off4/D4, exact Tr4/Off checks < 1e-12).
            [A2] Exact Dirichlet residual scan across q in {2..47} (specifically tracking q > Q_0!):
                 quantify max_{q > Q_0} |chi_q-corr|/N & support-normalized correlation vs 1/phi(q)
                 and RMT bulk scale U^{-1/2}, isolating polylog (ln N)^B vs RMT crossover and W = 6
                 pre-absorption of q = 2, 3, 6 before major-arc subtraction.
  Part B -- F_3[T] Logarithmic Siegel-Walfisz d_0 on Type-II F_II_minor(u, v; d_0) (n = 8..12)
            & Exact fractions.Fraction Step-6 Margin Ledger:
            [B1] Test d_0 in {ceil(log_3 n), ceil(1.5 log_3 n), ceil(2 log_3 n), floor(n/3)} across
                 balanced (n//2, n-n//2) & unbalanced splits including (4,8), (3,9) at n = 12:
                 measure op/MP, Tr4/MP, Diag%, Off/Diag, Off4/D4, R_e, 1bdd/3^n, chi_Q (deg Q > d_0),
                 xi_ell, chi_T * sin_xi1, and Type I residual ||F_TypeI||_F / ||F_min||_F.
            [B2] Exact fractions.Fraction Step-6 Ledger auditing polylog Q_0 = (ln N)^B (margin_N = 0,
                 margin_{ln N} = B - A) vs polynomial Q_0 = N^{1/4}, N^{1/3} (margin_N = 1/8, 1/4)
                 and F_3[T] logarithmic d_0 vs floor(n/3).
  Part C -- Out-of-Sample Red-Team Held-Out Protocol (0 leaks, 100.0% separation):
            Design (U = 128, 256, 512; n = 8, 9) -> Held-Out (U = 1024, 2048; n = 10, 11, 12)
            separating TRUE from:
              [C1] F3_LogD0_ChiQ_Fake (d_0 = ceil(log_3 n) matched < 1e-11),
              [C2] Z_SW_ChiQ_Leak_Fake (q > ln N leak matched < 1e-12 to Q_0 <= ln N),
              [C3] Z_U2048_PairSpike_Fake (p > N^{1/3} leak matched < 1e-11),
              [C4] Z_Mu2_AntiShift_Fake (-mu(y-1) matched < 1e-11).
"""

from __future__ import annotations

import _ctypes
import array
import cmath
import ctypes
import gc
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "16")


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Dual-Track Engine (F_3[T] & Z up to 17M)
# ---------------------------------------------------------------------------

C_HELPER_SRC = r"""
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

/* ======================================================================= */
/* Part 1: F_3[T] Polynomial, Sieve, 80-bit & Fast Radix-3 FFT, Farey      */
/* ======================================================================= */

static inline int pmul_f3_int(int a, int b) {
    int ca[16], cb[16], res[32];
    int la = 0, lb = 0;
    while (a) { ca[la++] = a % 3; a /= 3; }
    while (b) { cb[lb++] = b % 3; b /= 3; }
    int lr = la + lb;
    for (int i = 0; i < lr; i++) res[i] = 0;
    for (int i = 0; i < la; i++) {
        int ai = ca[i];
        if (ai) {
            for (int j = 0; j < lb; j++) res[i + j] += ai * cb[j];
        }
    }
    int ans = 0, p = 1;
    for (int i = 0; i < lr; i++) {
        ans += (res[i] % 3) * p;
        p *= 3;
    }
    return ans;
}

static int poly_deg_c(const int *a, int max_len) {
    for (int i = max_len - 1; i >= 0; i--) {
        if (a[i] != 0) return i;
    }
    return -1;
}

static void poly_divmod_c(
    const int *a, int da,
    const int *b, int db,
    int *q, int *dq_out,
    int *r, int *dr_out
) {
    for (int i = 0; i < 16; i++) { q[i] = 0; r[i] = 0; }
    for (int i = 0; i <= da; i++) r[i] = a[i];
    if (da < db) {
        *dq_out = -1;
        *dr_out = da;
        return;
    }
    int inv_lc = b[db];
    int dq = da - db;
    for (int k = dq; k >= 0; k--) {
        int rc = r[k + db] % 3;
        if (rc < 0) rc += 3;
        if (rc != 0) {
            int c = (rc * inv_lc) % 3;
            q[k] = c;
            for (int j = 0; j <= db; j++) {
                if (b[j]) {
                    int v = (r[k + j] - c * b[j]) % 3;
                    if (v < 0) v += 3;
                    r[k + j] = v;
                }
            }
        }
    }
    *dq_out = poly_deg_c(q, dq + 1);
    *dr_out = poly_deg_c(r, db);
}

void build_f3_sieve(int max_n, int *lam, int8_t *mu, int8_t *is_irred, int *lam_pp) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= max_n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int lim = 2 * pow3[max_n];
    uint8_t *has_fac = (uint8_t *)calloc((size_t)lim, 1);
    for (int i = 0; i < lim; i++) {
        lam[i] = 0;
        mu[i] = 1;
        is_irred[i] = 0;
        if (lam_pp) lam_pp[i] = 0;
    }
    mu[0] = 0;
    for (int d = 1; d <= max_n; d++) {
        int lo = pow3[d], hi = 2 * pow3[d];
        for (int f = lo; f < hi; f++) {
            if (!has_fac[f]) {
                is_irred[f] = 1;
                lam[f] = d;
                mu[f] = -1;
                for (int gd = 1; gd <= max_n - d; gd++) {
                    int glo = pow3[gd], ghi = 2 * pow3[gd];
                    for (int g = glo; g < ghi; g++) {
                        int prod = pmul_f3_int(f, g);
                        has_fac[prod] = 1;
                        mu[prod] = (int8_t)(-mu[prod]);
                    }
                }
                if (2 * d <= max_n) {
                    int p2 = pmul_f3_int(f, f);
                    mu[p2] = 0;
                    for (int gd = 1; gd <= max_n - 2 * d; gd++) {
                        int glo = pow3[gd], ghi = 2 * pow3[gd];
                        for (int g = glo; g < ghi; g++) {
                            mu[pmul_f3_int(p2, g)] = 0;
                        }
                    }
                }
                int cur = f;
                for (int e = 2; e * d <= max_n; e++) {
                    cur = pmul_f3_int(cur, f);
                    lam[cur] = d;
                    if (lam_pp) lam_pp[cur] = d;
                }
            }
        }
    }
    free(has_fac);
}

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

static void fft3_d_inplace(double *re, double *im, int n, int sign) {
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
    const double c = -0.5;
    const double s_base = 0.866025403784438646763723170752936183;
    const double s = (sign >= 0) ? s_base : -s_base;
    int d_blk = (n >= 8) ? 8 : n;
    int B = 1;
    for (int i = 0; i < d_blk; i++) B *= 3;
    for (int blk = 0; blk < M; blk += B) {
        int nz = 0;
        for (int k = 0; k < B; k++) {
            if (re[blk + k] != 0.0 || im[blk + k] != 0.0) { nz = 1; break; }
        }
        if (!nz) continue;
        int stride = 1;
        for (int d = 0; d < d_blk; d++) {
            int step = stride * 3;
            for (int base = blk; base < blk + B; base += step) {
                for (int i = 0; i < stride; i++) {
                    int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                    double r0 = re[i0], m0 = im[i0];
                    double r1 = re[i1], m1 = im[i1];
                    double r2 = re[i2], m2 = im[i2];
                    double rp = r1 + r2, mp = m1 + m2;
                    double rm = r1 - r2, mm = m1 - m2;
                    re[i0] = r0 + rp;
                    im[i0] = m0 + mp;
                    re[i1] = r0 + c * rp - s * mm;
                    im[i1] = m0 + c * mp + s * rm;
                    re[i2] = r0 + c * rp + s * mm;
                    im[i2] = m0 + c * mp - s * rm;
                }
            }
            stride = step;
        }
    }
    int stride = B;
    for (int d = d_blk; d < n; d++) {
        int step = stride * 3;
        for (int base = 0; base < M; base += step) {
            for (int i = 0; i < stride; i++) {
                int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                double r0 = re[i0], m0 = im[i0];
                double r1 = re[i1], m1 = im[i1];
                double r2 = re[i2], m2 = im[i2];
                double rp = r1 + r2, mp = m1 + m2;
                double rm = r1 - r2, mm = m1 - m2;
                re[i0] = r0 + rp;
                im[i0] = m0 + mp;
                re[i1] = r0 + c * rp - s * mm;
                im[i1] = m0 + c * mp + s * rm;
                re[i2] = r0 + c * rp + s * mm;
                im[i2] = m0 + c * mp - s * rm;
            }
        }
        stride = step;
    }
}

void fft3_ld(double *re, double *im, double *re_lo, double *im_lo, int n, int sign) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
    for (int i = 0; i < M; i++) {
        lre[i] = (long double)re[i] + (re_lo ? (long double)re_lo[i] : 0.0L);
        lim[i] = (long double)im[i] + (im_lo ? (long double)im_lo[i] : 0.0L);
    }
    const long double c = -0.5L;
    const long double s_base = 0.866025403784438646763723170752936183L;
    const long double s = (sign >= 0) ? s_base : -s_base;
    int stride = 1;
    for (int d = 0; d < n; d++) {
        int step = stride * 3;
        for (int base = 0; base < M; base += step) {
            for (int i = 0; i < stride; i++) {
                int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                long double r0 = lre[i0], m0 = lim[i0];
                long double r1 = lre[i1], m1 = lim[i1];
                long double r2 = lre[i2], m2 = lim[i2];
                long double rp = r1 + r2, mp = m1 + m2;
                long double rm = r1 - r2, mm = m1 - m2;
                lre[i0] = r0 + rp;
                lim[i0] = m0 + mp;
                lre[i1] = r0 + c * rp - s * mm;
                lim[i1] = m0 + c * mp + s * rm;
                lre[i2] = r0 + c * rp + s * mm;
                lim[i2] = m0 + c * mp - s * rm;
            }
        }
        stride = step;
    }
    for (int i = 0; i < M; i++) {
        double hi_r = (double)lre[i];
        double hi_m = (double)lim[i];
        re[i] = hi_r;
        im[i] = hi_m;
        if (re_lo) re_lo[i] = (double)(lre[i] - (long double)hi_r);
        if (im_lo) im_lo[i] = (double)(lim[i] - (long double)hi_m);
    }
    free(lre);
    free(lim);
    leave_x87_cw(oldcw);
}

void conv_fft_ld(
    int n,
    const double *f_vals,
    const double *g_vals,
    int same_fg,
    double *out_conv,
    double *out_conv_lo,
    double *f_re,
    double *f_re_lo,
    double *f_im,
    double *f_im_lo
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
    long double *lfr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lfi = (long double *)calloc((size_t)M, sizeof(long double));
    for (int i = 0; i < M; i++) lfr[i] = (long double)f_vals[i];

    const long double c = -0.5L;
    const long double s_pos = 0.866025403784438646763723170752936183L;
    const long double s_neg = -s_pos;

    int stride = 1;
    for (int d = 0; d < n; d++) {
        int step = stride * 3;
        for (int base = 0; base < M; base += step) {
            for (int i = 0; i < stride; i++) {
                int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                long double r0 = lfr[i0], m0 = lfi[i0];
                long double r1 = lfr[i1], m1 = lfi[i1];
                long double r2 = lfr[i2], m2 = lfi[i2];
                long double rp = r1 + r2, mp = m1 + m2;
                long double rm = r1 - r2, mm = m1 - m2;
                lfr[i0] = r0 + rp;
                lfi[i0] = m0 + mp;
                lfr[i1] = r0 + c * rp - s_pos * mm;
                lfi[i1] = m0 + c * mp + s_pos * rm;
                lfr[i2] = r0 + c * rp + s_pos * mm;
                lfi[i2] = m0 + c * mp - s_pos * rm;
            }
        }
        stride = step;
    }

    for (int i = 0; i < M; i++) {
        double hr = (double)lfr[i];
        double hm = (double)lfi[i];
        f_re[i] = hr;
        f_im[i] = hm;
        if (f_re_lo) f_re_lo[i] = (double)(lfr[i] - (long double)hr);
        if (f_im_lo) f_im_lo[i] = (double)(lfi[i] - (long double)hm);
    }

    long double *lpr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lpi = (long double *)malloc(sizeof(long double) * (size_t)M);
    if (same_fg) {
        for (int i = 0; i < M; i++) {
            long double ar = lfr[i], am = lfi[i];
            lpr[i] = ar * ar - am * am;
            lpi[i] = 2.0L * ar * am;
        }
    } else {
        long double *lgr = (long double *)malloc(sizeof(long double) * (size_t)M);
        long double *lgi = (long double *)calloc((size_t)M, sizeof(long double));
        for (int i = 0; i < M; i++) lgr[i] = (long double)g_vals[i];
        stride = 1;
        for (int d = 0; d < n; d++) {
            int step = stride * 3;
            for (int base = 0; base < M; base += step) {
                for (int i = 0; i < stride; i++) {
                    int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                    long double r0 = lgr[i0], m0 = lgi[i0];
                    long double r1 = lgr[i1], m1 = lgi[i1];
                    long double r2 = lgr[i2], m2 = lgi[i2];
                    long double rp = r1 + r2, mp = m1 + m2;
                    long double rm = r1 - r2, mm = m1 - m2;
                    lgr[i0] = r0 + rp;
                    lgi[i0] = m0 + mp;
                    lgr[i1] = r0 + c * rp - s_pos * mm;
                    lgi[i1] = m0 + c * mp + s_pos * rm;
                    lgr[i2] = r0 + c * rp + s_pos * mm;
                    lgi[i2] = m0 + c * mp - s_pos * rm;
                }
            }
            stride = step;
        }
        for (int i = 0; i < M; i++) {
            lpr[i] = lfr[i] * lgr[i] - lfi[i] * lgi[i];
            lpi[i] = lfr[i] * lgi[i] + lfi[i] * lgr[i];
        }
        free(lgr); free(lgi);
    }

    stride = 1;
    for (int d = 0; d < n; d++) {
        int step = stride * 3;
        for (int base = 0; base < M; base += step) {
            for (int i = 0; i < stride; i++) {
                int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                long double r0 = lpr[i0], m0 = lpi[i0];
                long double r1 = lpr[i1], m1 = lpi[i1];
                long double r2 = lpr[i2], m2 = lpi[i2];
                long double rp = r1 + r2, mp = m1 + m2;
                long double rm = r1 - r2, mm = m1 - m2;
                lpr[i0] = r0 + rp;
                lpi[i0] = m0 + mp;
                lpr[i1] = r0 + c * rp - s_neg * mm;
                lpi[i1] = m0 + c * mp + s_neg * rm;
                lpr[i2] = r0 + c * rp + s_neg * mm;
                lpi[i2] = m0 + c * mp - s_neg * rm;
            }
        }
        stride = step;
    }
    long double inv_M = 1.0L / (long double)M;
    for (int i = 0; i < M; i++) {
        long double cv = lpr[i] * inv_M;
        double ch = (double)cv;
        out_conv[i] = ch;
        if (out_conv_lo) out_conv_lo[i] = (double)(cv - (long double)ch);
    }
    free(lfr); free(lfi); free(lpr); free(lpi);
    leave_x87_cw(oldcw);
}

void farey_dissect_all(
    int n, int m_far,
    int *out_deg_q, int *out_q_idx, int *out_a_idx,
    int *out_aq_idx, int *out_beta_idx, int *out_b_code,
    int *out_ord_beta, int *out_t_np1
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];

    #pragma omp parallel for schedule(dynamic, 1024)
    for (int idx = 0; idx < M; idx++) {
        if (idx == 0) {
            out_deg_q[0] = 0; out_q_idx[0] = 1; out_a_idx[0] = 0;
            out_aq_idx[0] = 0; out_beta_idx[0] = 0; out_b_code[0] = 0;
            out_ord_beta[0] = n + 1; out_t_np1[0] = 0;
            continue;
        }
        int r_prev[16], r_cur[16], q_cf[16], r_next[16];
        int P_prev[16], P_cur[16], P_next[16];
        int Q_prev[16], Q_cur[16], Q_next[16];
        for (int i = 0; i < 16; i++) {
            r_prev[i] = r_cur[i] = 0;
            P_prev[i] = P_cur[i] = 0;
            Q_prev[i] = Q_cur[i] = 0;
        }
        int tmp = idx;
        int alpha_star[16];
        for (int k = 0; k < n; k++) {
            int dig = tmp % 3;
            tmp /= 3;
            alpha_star[n - 1 - k] = dig;
            r_cur[n - 1 - k] = dig;
        }
        r_prev[n] = 1;
        int d_r_prev = n;
        int d_r_cur = poly_deg_c(r_cur, n);

        P_prev[0] = 1; int d_P_prev = 0;
        Q_prev[0] = 0; int d_Q_prev = -1;
        P_cur[0]  = 0; int d_P_cur  = -1;
        Q_cur[0]  = 1; int d_Q_cur  = 0;

        int sel_P[16], sel_Q[16];
        int d_sel_P = -1, d_sel_Q = 0;

        while (d_r_cur >= 0) {
            int d_qcf = -1, d_rnext = -1;
            poly_divmod_c(r_prev, d_r_prev, r_cur, d_r_cur, q_cf, &d_qcf, r_next, &d_rnext);

            for (int i = 0; i < 16; i++) {
                P_next[i] = P_prev[i];
                Q_next[i] = Q_prev[i];
            }
            if (d_qcf >= 0 && d_P_cur >= 0) {
                for (int i = 0; i <= d_qcf; i++) {
                    if (q_cf[i]) {
                        for (int j = 0; j <= d_P_cur; j++) {
                            if (P_cur[j]) P_next[i + j] = (P_next[i + j] + q_cf[i] * P_cur[j]) % 3;
                        }
                    }
                }
            }
            if (d_qcf >= 0 && d_Q_cur >= 0) {
                for (int i = 0; i <= d_qcf; i++) {
                    if (q_cf[i]) {
                        for (int j = 0; j <= d_Q_cur; j++) {
                            if (Q_cur[j]) Q_next[i + j] = (Q_next[i + j] + q_cf[i] * Q_cur[j]) % 3;
                        }
                    }
                }
            }
            int d_P_next = poly_deg_c(P_next, 16);
            int d_Q_next = poly_deg_c(Q_next, 16);

            if (d_Q_next > m_far) {
                for (int i = 0; i < 16; i++) { sel_P[i] = P_cur[i]; sel_Q[i] = Q_cur[i]; }
                d_sel_P = d_P_cur;
                d_sel_Q = d_Q_cur;
                break;
            }
            if (d_rnext < 0) {
                for (int i = 0; i < 16; i++) { sel_P[i] = P_next[i]; sel_Q[i] = Q_next[i]; }
                d_sel_P = d_P_next;
                d_sel_Q = d_Q_next;
                break;
            }
            for (int i = 0; i < 16; i++) {
                r_prev[i] = r_cur[i]; r_cur[i] = r_next[i];
                P_prev[i] = P_cur[i]; P_cur[i] = P_next[i];
                Q_prev[i] = Q_cur[i]; Q_cur[i] = Q_next[i];
            }
            d_r_prev = d_r_cur; d_r_cur = d_rnext;
            d_P_prev = d_P_cur; d_P_cur = d_P_next;
            d_Q_prev = d_Q_cur; d_Q_cur = d_Q_next;
        }

        int inv_lc = sel_Q[d_sel_Q];
        int A_pol[16], Q_pol[16];
        for (int i = 0; i < 16; i++) {
            Q_pol[i] = (sel_Q[i] * inv_lc) % 3;
            A_pol[i] = (sel_P[i] * inv_lc) % 3;
        }
        int q_idx = 0;
        for (int i = 0; i <= d_sel_Q; i++) q_idx += Q_pol[i] * pow3[i];
        int a_idx = 0;
        for (int i = 0; i < d_sel_Q; i++) a_idx += A_pol[i] * pow3[i];

        int num[28];
        for (int i = 0; i < 28; i++) num[i] = 0;
        int d_A = poly_deg_c(A_pol, d_sel_Q + 1);
        for (int i = 0; i <= d_A; i++) num[n + i] = A_pol[i];
        int aq_star[28], rem[28];
        for (int i = 0; i < 28; i++) { aq_star[i] = 0; rem[i] = num[i]; }
        if (d_A >= 0) {
            for (int k = n + d_A - d_sel_Q; k >= 0; k--) {
                int rc = rem[k + d_sel_Q] % 3;
                if (rc < 0) rc += 3;
                if (rc != 0) {
                    aq_star[k] = rc;
                    for (int j = 0; j <= d_sel_Q; j++) {
                        if (Q_pol[j]) {
                            int v = (rem[k + j] - rc * Q_pol[j]) % 3;
                            if (v < 0) v += 3;
                            rem[k + j] = v;
                        }
                    }
                }
            }
        }
        int aq_idx = 0, beta_idx = 0;
        int ord_b = n + 1;
        for (int k = 0; k < n; k++) {
            int c_aq = aq_star[n - 1 - k];
            int c_bt = (alpha_star[n - 1 - k] - c_aq) % 3;
            if (c_bt < 0) c_bt += 3;
            aq_idx += c_aq * pow3[k];
            beta_idx += c_bt * pow3[k];
            if (c_bt != 0 && ord_b > n) ord_b = k + 1;
        }
        int t_np1 = (d_sel_Q >= 1) ? rem[d_sel_Q - 1] : 0;

        out_deg_q[idx] = d_sel_Q;
        out_q_idx[idx] = q_idx;
        out_a_idx[idx] = a_idx;
        out_aq_idx[idx] = aq_idx;
        out_beta_idx[idx] = beta_idx;
        out_b_code[idx] = beta_idx / pow3[d_sel_Q + m_far];
        out_ord_beta[idx] = ord_b;
        out_t_np1[idx] = t_np1;
    }
}

void build_uv_two_low_table_c(int n, int d_u, int d_v, int *out_two_low) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    #pragma omp parallel for schedule(static)
    for (int ui = 0; ui < nu; ui++) {
        int u_mon = nu + ui;
        for (int vi = 0; vi < nv; vi++) {
            int v_mon = nv + vi;
            int p_low = pmul_f3_int(u_mon, v_mon) - M;
            int tmp = p_low, two_low = 0, p3 = 1;
            for (int k = 0; k < n; k++) {
                two_low += ((2 * (tmp % 3)) % 3) * p3;
                p3 *= 3;
                tmp /= 3;
            }
            out_two_low[(size_t)ui * nv + vi] = two_low;
        }
    }
}

void build_f_ii_matrix_c(int n, int d_u, int d_v, const double *w_phys, double *out_mat) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    #pragma omp parallel for schedule(static)
    for (int ui = 0; ui < nu; ui++) {
        int u_mon = nu + ui;
        for (int vi = 0; vi < nv; vi++) {
            int v_mon = nv + vi;
            int p_low = pmul_f3_int(u_mon, v_mon) - M;
            int tmp = p_low, two_low = 0, p3 = 1;
            for (int k = 0; k < n; k++) {
                two_low += ((2 * (tmp % 3)) % 3) * p3;
                p3 *= 3;
                tmp /= 3;
            }
            out_mat[(size_t)ui * nv + vi] = w_phys[two_low];
        }
    }
}

void build_f_all_primal_c(int n, int d_u, int d_v, int h_low, const double *f_2mn, double *out_mat) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    int h_dig[16];
    int th = h_low;
    for (int k = 0; k < n; k++) { h_dig[k] = th % 3; th /= 3; }

    #pragma omp parallel for schedule(static)
    for (int ui = 0; ui < nu; ui++) {
        int u_mon = nu + ui;
        for (int vi = 0; vi < nv; vi++) {
            int v_mon = nv + vi;
            int p_low = pmul_f3_int(u_mon, v_mon) - M;
            int tmp = p_low, y_low = 0, p3 = 1;
            for (int k = 0; k < n; k++) {
                int yd = (h_dig[k] + (tmp % 3)) % 3;
                y_low += yd * p3;
                p3 *= 3;
                tmp /= 3;
            }
            out_mat[(size_t)ui * nv + vi] = f_2mn[y_low];
        }
    }
}

void build_bilinear_2mn_c(int n, int d_u, int d_v, const double *a_u, const double *b_v, double *out_g_2mn) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    memset(out_g_2mn, 0, (size_t)M * sizeof(double));
    for (int ui = 0; ui < nu; ui++) {
        double au = a_u[ui];
        if (au == 0.0) continue;
        int u_mon = nu + ui;
        for (int vi = 0; vi < nv; vi++) {
            double bv = b_v[vi];
            if (bv == 0.0) continue;
            int p_low = pmul_f3_int(u_mon, nv + vi) - M;
            int tmp = p_low, x2 = 0, p3 = 1;
            for (int k = 0; k < n; k++) {
                x2 += ((2 * (tmp % 3)) % 3) * p3;
                p3 *= 3;
                tmp /= 3;
            }
            out_g_2mn[x2] += au * bv;
        }
    }
}

void build_vaughan_3term_2mn_c(
    int n, int u_cut, int v_cut, const int *lam, const int8_t *mu,
    double *out_lam_I, double *out_lam_II_bal, double *out_lam_II_unbal
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];

    int64_t *m_I = (int64_t *)calloc((size_t)M, sizeof(int64_t));
    int64_t *m_II_bal = (int64_t *)calloc((size_t)M, sizeof(int64_t));
    int64_t *m_II_unb = (int64_t *)calloc((size_t)M, sizeof(int64_t));

    for (int dD = 0; dD <= u_cut; dD++) {
        int dK = n - dD;
        int dlo = pow3[dD], dhi = 2 * pow3[dD];
        int klo = pow3[dK], khi = 2 * pow3[dK];
        for (int di = dlo; di < dhi; di++) {
            int md = (int)mu[di];
            if (!md) continue;
            int64_t val = (int64_t)md * (int64_t)dK;
            for (int ki = klo; ki < khi; ki++) m_I[pmul_f3_int(di, ki) - M] += val;
        }
    }

    int max_d_ib = (n < u_cut + v_cut) ? n : (u_cut + v_cut);
    int sz_ad = 2 * pow3[max_d_ib];
    int64_t *a_D = (int64_t *)calloc((size_t)sz_ad, sizeof(int64_t));
    for (int d1 = 0; d1 <= u_cut; d1++) {
        int d2_max = (v_cut < max_d_ib - d1) ? v_cut : (max_d_ib - d1);
        for (int d2 = 1; d2 <= d2_max; d2++) {
            for (int i1 = pow3[d1]; i1 < 2 * pow3[d1]; i1++) {
                int m1 = (int)mu[i1];
                if (!m1) continue;
                for (int i2 = pow3[d2]; i2 < 2 * pow3[d2]; i2++) {
                    int l2 = lam[i2];
                    if (l2) a_D[pmul_f3_int(i1, i2)] += (int64_t)m1 * (int64_t)l2;
                }
            }
        }
    }
    for (int dD = 0; dD <= max_d_ib; dD++) {
        int dK = n - dD;
        int klo = pow3[dK], khi = 2 * pow3[dK];
        for (int di = pow3[dD]; di < 2 * pow3[dD]; di++) {
            int64_t aval = a_D[di];
            if (!aval) continue;
            int64_t val = -aval;
            if (dD <= u_cut) {
                for (int ki = klo; ki < khi; ki++) m_I[pmul_f3_int(di, ki) - M] += val;
            } else {
                for (int ki = klo; ki < khi; ki++) m_II_unb[pmul_f3_int(di, ki) - M] += val;
            }
        }
    }
    free(a_D);

    int max_dV = n - v_cut - 1;
    if (max_dV > u_cut) {
        int *c_V = (int *)calloc((size_t)(2 * M), sizeof(int));
        for (int dd = 0; dd <= u_cut; dd++) {
            int dk_lo = (1 > u_cut + 1 - dd) ? 1 : (u_cut + 1 - dd);
            int dk_hi = max_dV - dd;
            if (dk_lo > dk_hi) continue;
            for (int di = pow3[dd]; di < 2 * pow3[dd]; di++) {
                int md = (int)mu[di];
                if (!md) continue;
                for (int dk = dk_lo; dk <= dk_hi; dk++) {
                    for (int ki = pow3[dk]; ki < 2 * pow3[dk]; ki++) c_V[pmul_f3_int(di, ki)] -= md;
                }
            }
        }
        for (int dU = v_cut + 1; dU < n - u_cut; dU++) {
            int dV = n - dU;
            for (int ui = pow3[dU]; ui < 2 * pow3[dU]; ui++) {
                int lu = lam[ui];
                if (!lu) continue;
                for (int vi = pow3[dV]; vi < 2 * pow3[dV]; vi++) {
                    int cv = c_V[vi];
                    if (cv) m_II_bal[pmul_f3_int(ui, vi) - M] += (int64_t)lu * (int64_t)cv;
                }
            }
        }
        free(c_V);
    }

    for (int f_low = 0; f_low < M; f_low++) {
        int tmp = f_low, x2 = 0, p3 = 1;
        for (int k = 0; k < n; k++) {
            x2 += ((2 * (tmp % 3)) % 3) * p3;
            p3 *= 3;
            tmp /= 3;
        }
        out_lam_I[x2] = (double)m_I[f_low];
        out_lam_II_bal[x2] = (double)m_II_bal[f_low];
        out_lam_II_unbal[x2] = (double)m_II_unb[f_low];
    }
    free(m_I); free(m_II_bal); free(m_II_unb);
}

void build_shell_kernel_c(
    int n, const double *rh, const double *rl, const double *ih, const double *il,
    const int *deg_q, int h_idx, int dq_lo, int dq_hi, double *out_w, double *out_max_im
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int n_lo = n / 2, n_hi = n - n_lo;
    int m_lo = pow3[n_lo], m_hi = pow3[n_hi];
    int h_lo = h_idx % m_lo, h_hi = h_idx / m_lo;
    int *dlo = (int *)malloc(sizeof(int) * (size_t)m_lo);
    int *dhi = (int *)malloc(sizeof(int) * (size_t)m_hi);
    for (int x = 0; x < m_lo; x++) {
        int a = x, b = h_lo, acc = 0;
        for (int k = 0; k < n_lo; k++) { acc += (a % 3) * (b % 3); a /= 3; b /= 3; }
        dlo[x] = acc % 3;
    }
    for (int x = 0; x < m_hi; x++) {
        int a = x, b = h_hi, acc = 0;
        for (int k = 0; k < n_hi; k++) { acc += (a % 3) * (b % 3); a /= 3; b /= 3; }
        dhi[x] = acc % 3;
    }
    const double O3_RE[3] = {1.0, -0.5, -0.5};
    const double O3_IM[3] = {0.0, 0.866025403784438646763723170752936183, -0.866025403784438646763723170752936183};
    double *kre = (double *)calloc((size_t)M, sizeof(double));
    double *kim = (double *)calloc((size_t)M, sizeof(double));
    #pragma omp parallel for schedule(static) if (M >= 6561)
    for (int idx = 0; idx < M; idx++) {
        int dq = deg_q[idx];
        if (dq >= dq_lo && dq <= dq_hi) {
            int ph = (3 - ((dhi[idx / m_lo] + dlo[idx % m_lo]) % 3)) % 3;
            double pr = O3_RE[ph], pm = O3_IM[ph];
            double rv = rh[idx] + (rl ? rl[idx] : 0.0);
            double iv = ih[idx] + (il ? il[idx] : 0.0);
            kre[idx] = rv * pr - iv * pm;
            kim[idx] = rv * pm + iv * pr;
        }
    }
    fft3_ld(kre, kim, NULL, NULL, n, 1);
    double inv_m = 1.0 / (double)M;
    double mx_im = 0.0;
    for (int i = 0; i < M; i++) {
        out_w[i] = kre[i] * inv_m;
        double ai = fabs(kim[i]) * inv_m;
        if (ai > mx_im) mx_im = ai;
    }
    *out_max_im = mx_im;
    free(dlo); free(dhi); free(kre); free(kim);
}

void eval_fgb_q1q2_multi_c(
    int n, int d_maj, int h_low,
    const double *fre_hi, const double *fre_lo, const double *fim_hi, const double *fim_lo,
    const int *deg_q, const int *q_idx, int n_splits,
    const int *du_arr, const int *dv_arr, const int *uv_tables_flat,
    const int *c_offsets, double *out_C_same_flat
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int m_far = n / 2;
    int max_q = 2 * pow3[m_far];

    double *m_re = (double *)calloc((size_t)M, sizeof(double));
    double *m_im = (double *)calloc((size_t)M, sizeof(double));
    const double O3_RE[3] = {1.0, -0.5, -0.5};
    const double O3_IM[3] = {0.0, 0.866025403784438646763723170752936183, -0.866025403784438646763723170752936183};
    int n_lo = n / 2, n_hi = n - n_lo;
    int m_lo = pow3[n_lo], m_hi = pow3[n_hi];
    int *dlo = (int *)malloc(sizeof(int) * (size_t)m_lo);
    int *dhi = (int *)malloc(sizeof(int) * (size_t)m_hi);
    int h_lo = h_low % m_lo, h_hi = h_low / m_lo;
    for (int x = 0; x < m_lo; x++) {
        int a = x, b = h_lo, acc = 0;
        for (int k = 0; k < n_lo; k++) { acc += (a % 3) * (b % 3); a /= 3; b /= 3; }
        dlo[x] = acc % 3;
    }
    for (int x = 0; x < m_hi; x++) {
        int a = x, b = h_hi, acc = 0;
        for (int k = 0; k < n_hi; k++) { acc += (a % 3) * (b % 3); a /= 3; b /= 3; }
        dhi[x] = acc % 3;
    }
    double inv_M = 1.0 / (double)M;
    for (int idx = 0; idx < M; idx++) {
        if (deg_q[idx] > d_maj) {
            int ph = (3 - ((dhi[idx / m_lo] + dlo[idx % m_lo]) % 3)) % 3;
            double pr = O3_RE[ph], pm = O3_IM[ph];
            double rv = fre_hi[idx] + (fre_lo ? fre_lo[idx] : 0.0);
            double iv = fim_hi[idx] + (fim_lo ? fim_lo[idx] : 0.0);
            m_re[idx] = (rv * pr - iv * pm) * inv_M;
            m_im[idx] = (rv * pm + iv * pr) * inv_M;
        }
    }
    free(dlo); free(dhi);

    int *q_cnt = (int *)calloc((size_t)max_q, sizeof(int));
    for (int idx = 0; idx < M; idx++) if (deg_q[idx] > d_maj) q_cnt[q_idx[idx]]++;
    int *q_off = (int *)malloc(sizeof(int) * (size_t)(max_q + 1));
    q_off[0] = 0;
    for (int q = 0; q < max_q; q++) q_off[q + 1] = q_off[q] + q_cnt[q];
    int *q_pts = (int *)malloc(sizeof(int) * (size_t)M);
    int *q_cur = (int *)malloc(sizeof(int) * (size_t)max_q);
    memcpy(q_cur, q_off, sizeof(int) * (size_t)max_q);
    for (int idx = 0; idx < M; idx++) if (deg_q[idx] > d_maj) q_pts[q_cur[q_idx[idx]]++] = idx;
    free(q_cur);

    int *active_qs = (int *)malloc(sizeof(int) * (size_t)max_q);
    int n_act_q = 0;
    for (int q = pow3[d_maj + 1]; q < max_q; q++) if (q_cnt[q] > 0) active_qs[n_act_q++] = q;

    int tot_c_len = 0;
    for (int s = 0; s < n_splits; s++) {
        int nu = pow3[du_arr[s]];
        tot_c_len += nu * nu;
    }
    memset(out_C_same_flat, 0, (size_t)tot_c_len * sizeof(double));

    int max_threads = 16;
    #ifdef _OPENMP
    int omp_m = omp_get_max_threads();
    if (omp_m < max_threads) max_threads = omp_m;
    #endif
    if (max_threads > n_act_q && n_act_q > 0) max_threads = n_act_q;

    double *thr_C = (double *)calloc((size_t)max_threads * (size_t)tot_c_len, sizeof(double));

    #pragma omp parallel num_threads(max_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *re = (double *)malloc(sizeof(double) * (size_t)M);
        double *im = (double *)malloc(sizeof(double) * (size_t)M);
        double *Fq = (double *)malloc(sizeof(double) * (size_t)M);
        double *my_C_base = &thr_C[(size_t)tid * (size_t)tot_c_len];

        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < n_act_q; t++) {
            int q = active_qs[t];
            memset(re, 0, sizeof(double) * (size_t)M);
            memset(im, 0, sizeof(double) * (size_t)M);
            for (int p = q_off[q]; p < q_off[q + 1]; p++) {
                int idx = q_pts[p];
                re[idx] = m_re[idx];
                im[idx] = m_im[idx];
            }
            fft3_d_inplace(re, im, n, 1);

            for (int s = 0; s < n_splits; s++) {
                int nu = pow3[du_arr[s]];
                int nv = pow3[dv_arr[s]];
                const int *utab = &uv_tables_flat[(size_t)s * (size_t)M];
                for (int k = 0; k < M; k++) Fq[k] = re[utab[k]];
                double *my_C = &my_C_base[c_offsets[s]];

                for (int i = 0; i < nu; i++) {
                    const double *fi = &Fq[(size_t)i * nv];
                    for (int j = i; j < nu; j++) {
                        const double *fj = &Fq[(size_t)j * nv];
                        double acc = 0.0;
                        #pragma omp simd reduction(+:acc)
                        for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
                        my_C[(size_t)i * nu + j] += acc;
                    }
                }
            }
        }
        free(re); free(im); free(Fq);
    }

    for (int tid = 0; tid < max_threads; tid++) {
        const double *t_base = &thr_C[(size_t)tid * (size_t)tot_c_len];
        for (int s = 0; s < n_splits; s++) {
            int nu = pow3[du_arr[s]];
            int off = c_offsets[s];
            const double *src = &t_base[off];
            double *dst = &out_C_same_flat[off];
            for (int i = 0; i < nu; i++) {
                for (int j = i; j < nu; j++) dst[(size_t)i * nu + j] += src[(size_t)i * nu + j];
            }
        }
    }
    for (int s = 0; s < n_splits; s++) {
        int nu = pow3[du_arr[s]];
        double *dst = &out_C_same_flat[c_offsets[s]];
        for (int i = 0; i < nu; i++) {
            for (int j = 0; j < i; j++) dst[(size_t)i * nu + j] = dst[(size_t)j * nu + i];
        }
    }

    free(thr_C); free(m_re); free(m_im); free(q_cnt); free(q_off); free(q_pts); free(active_qs);
}

void analyze_q_bruteforce_c(
    int n, int d_u, int d_v, int d_maj, int h_low,
    const double *fre_hi, const double *fre_lo, const double *fim_hi, const double *fim_lo,
    const int *deg_q, const int *q_idx, const int *uv_two_low,
    double *out_C_same, double *out_C_neq
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int m_far = n / 2;
    int nu = pow3[d_u], nv = pow3[d_v];
    int max_q = 2 * pow3[m_far];

    double *m_re = (double *)calloc((size_t)M, sizeof(double));
    double *m_im = (double *)calloc((size_t)M, sizeof(double));
    const double O3_RE[3] = {1.0, -0.5, -0.5};
    const double O3_IM[3] = {0.0, 0.866025403784438646763723170752936183, -0.866025403784438646763723170752936183};
    int n_lo = n / 2, n_hi = n - n_lo;
    int m_lo = pow3[n_lo], m_hi = pow3[n_hi];
    int h_lo = h_low % m_lo, h_hi = h_low / m_lo;
    double inv_M = 1.0 / (double)M;
    for (int idx = 0; idx < M; idx++) {
        if (deg_q[idx] > d_maj) {
            int xl = idx % m_lo, xh = idx / m_lo;
            int al = 0, ah = 0, a = xl, b = h_lo;
            for (int k = 0; k < n_lo; k++) { al += (a % 3) * (b % 3); a /= 3; b /= 3; }
            a = xh; b = h_hi;
            for (int k = 0; k < n_hi; k++) { ah += (a % 3) * (b % 3); a /= 3; b /= 3; }
            int ph = (3 - ((al + ah) % 3)) % 3;
            double pr = O3_RE[ph], pm = O3_IM[ph];
            double rv = fre_hi[idx] + (fre_lo ? fre_lo[idx] : 0.0);
            double iv = fim_hi[idx] + (fim_lo ? fim_lo[idx] : 0.0);
            m_re[idx] = (rv * pr - iv * pm) * inv_M;
            m_im[idx] = (rv * pm + iv * pr) * inv_M;
        }
    }

    int *active_qs = (int *)malloc(sizeof(int) * (size_t)max_q);
    int nq = 0;
    for (int q = pow3[d_maj + 1]; q < max_q; q++) {
        int cnt = 0;
        for (int idx = 0; idx < M; idx++) if (deg_q[idx] > d_maj && q_idx[idx] == q) cnt++;
        if (cnt > 0) active_qs[nq++] = q;
    }

    double *all_Fq = (double *)malloc((size_t)nq * M * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 2)
    for (int qi = 0; qi < nq; qi++) {
        int q = active_qs[qi];
        double *re = (double *)calloc((size_t)M, sizeof(double));
        double *im = (double *)calloc((size_t)M, sizeof(double));
        for (int idx = 0; idx < M; idx++) {
            if (deg_q[idx] > d_maj && q_idx[idx] == q) { re[idx] = m_re[idx]; im[idx] = m_im[idx]; }
        }
        fft3_d_inplace(re, im, n, 1);
        double *Fq = &all_Fq[(size_t)qi * M];
        for (int k = 0; k < M; k++) Fq[k] = re[uv_two_low[k]];
        free(re); free(im);
    }

    memset(out_C_same, 0, (size_t)nu * nu * sizeof(double));
    memset(out_C_neq, 0, (size_t)nu * nu * sizeof(double));

    double *F_tot = (double *)calloc((size_t)M, sizeof(double));
    for (int qj = 0; qj < nq; qj++) {
        const double *F2 = &all_Fq[(size_t)qj * M];
        for (int k = 0; k < M; k++) F_tot[k] += F2[k];
    }
    double *F_other = (double *)malloc((size_t)M * sizeof(double));
    for (int qi = 0; qi < nq; qi++) {
        const double *F1 = &all_Fq[(size_t)qi * M];
        for (int k = 0; k < M; k++) F_other[k] = F_tot[k] - F1[k];
        for (int u1 = 0; u1 < nu; u1++) {
            const double *r1 = &F1[(size_t)u1 * nv];
            for (int u2 = 0; u2 < nu; u2++) {
                const double *r2_s = &F1[(size_t)u2 * nv];
                const double *r2_n = &F_other[(size_t)u2 * nv];
                double cs = 0.0, cn = 0.0;
                #pragma omp simd reduction(+:cs,cn)
                for (int v = 0; v < nv; v++) {
                    double x = r1[v];
                    cs += x * r2_s[v];
                    cn += x * r2_n[v];
                }
                out_C_same[(size_t)u1 * nu + u2] += cs;
                out_C_neq[(size_t)u1 * nu + u2] += cn;
            }
        }
    }
    free(F_tot); free(F_other); free(all_Fq); free(active_qs); free(m_re); free(m_im);
}

void fill_and_sum_f3_cls_c(
    int m_lo, int m_hi, int nc,
    const int *rem_lo, const int *rem_hi, const int *add_tbl,
    const double *base_w, int *out_cls, double *out_tg
) {
    for (int c = 0; c < nc; c++) out_tg[c] = 0.0;
    for (int xh = 0; xh < m_hi; xh++) {
        int rh = rem_hi[xh] * nc;
        int base = xh * m_lo;
        for (int xl = 0; xl < m_lo; xl++) {
            int cid = add_tbl[rh + rem_lo[xl]];
            int x = base + xl;
            out_cls[x] = cid;
            out_tg[cid] += base_w[x];
        }
    }
}

double verify_f3_cls_err_c(
    int M, int n_groups, const int *grp_ncls, const int *grp_cls, const double *grp_targs, const double *f_fake
) {
    double max_err = 0.0;
    int t_off = 0;
    for (int g = 0; g < n_groups; g++) {
        int nc = grp_ncls[g];
        double *cur = (double *)calloc((size_t)nc, sizeof(double));
        double *comp = (double *)calloc((size_t)nc, sizeof(double));
        const int *cls = &grp_cls[(size_t)g * M];
        for (int x = 0; x < M; x++) {
            int cid = cls[x];
            double y = f_fake[x] - comp[cid];
            double t = cur[cid] + y;
            comp[cid] = (t - cur[cid]) - y;
            cur[cid] = t;
        }
        for (int c = 0; c < nc; c++) {
            double tg = grp_targs[t_off + c];
            double den = fabs(tg) > 1.0 ? fabs(tg) : 1.0;
            double e = fabs(cur[c] - tg) / den;
            if (e > max_err) max_err = e;
        }
        t_off += nc;
        free(cur); free(comp);
    }
    return max_err;
}

/* ======================================================================= */
/* Part 2: Cache-Blocked Gram, OpenMP Tridiag SVD, Bilinear, 1-Bounded Opt */
/* ======================================================================= */

static void gram_2x4_c(int nu, int nv, const double *F_mat, int ldG, double *G) {
    #pragma omp parallel for schedule(dynamic, 4) if ((size_t)nu * nu * nv >= 1000000ULL)
    for (int i = 0; i < nu; i += 2) {
        const double *fi0 = &F_mat[(size_t)i * nv];
        const double *fi1 = (i + 1 < nu) ? &F_mat[(size_t)(i + 1) * nv] : fi0;
        for (int j = i; j < nu; j += 4) {
            int jmax = (j + 4 <= nu) ? 4 : (nu - j);
            if (i + 1 < nu && jmax == 4 && j > i) {
                const double *fj0 = &F_mat[(size_t)j * nv];
                const double *fj1 = &F_mat[(size_t)(j + 1) * nv];
                const double *fj2 = &F_mat[(size_t)(j + 2) * nv];
                const double *fj3 = &F_mat[(size_t)(j + 3) * nv];
                double s00 = 0, s01 = 0, s02 = 0, s03 = 0;
                double s10 = 0, s11 = 0, s12 = 0, s13 = 0;
                #pragma omp simd reduction(+:s00,s01,s02,s03,s10,s11,s12,s13)
                for (int k = 0; k < nv; k++) {
                    double a0 = fi0[k], a1 = fi1[k];
                    double b0 = fj0[k], b1 = fj1[k], b2 = fj2[k], b3 = fj3[k];
                    s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3;
                    s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3;
                }
                G[(size_t)i * ldG + j] = G[(size_t)j * ldG + i] = s00;
                G[(size_t)i * ldG + j + 1] = G[(size_t)(j + 1) * ldG + i] = s01;
                G[(size_t)i * ldG + j + 2] = G[(size_t)(j + 2) * ldG + i] = s02;
                G[(size_t)i * ldG + j + 3] = G[(size_t)(j + 3) * ldG + i] = s03;
                G[(size_t)(i + 1) * ldG + j] = G[(size_t)j * ldG + i + 1] = s10;
                G[(size_t)(i + 1) * ldG + j + 1] = G[(size_t)(j + 1) * ldG + i + 1] = s11;
                G[(size_t)(i + 1) * ldG + j + 2] = G[(size_t)(j + 2) * ldG + i + 1] = s12;
                G[(size_t)(i + 1) * ldG + j + 3] = G[(size_t)(j + 3) * ldG + i + 1] = s13;
            } else {
                for (int ii = i; ii < i + 2 && ii < nu; ii++) {
                    const double *fii = &F_mat[(size_t)ii * nv];
                    for (int jj = (j == i ? ii : j); jj < j + jmax; jj++) {
                        const double *fjj = &F_mat[(size_t)jj * nv];
                        double acc = 0.0;
                        #pragma omp simd reduction(+:acc)
                        for (int k = 0; k < nv; k++) acc += fii[k] * fjj[k];
                        G[(size_t)ii * ldG + jj] = G[(size_t)jj * ldG + ii] = acc;
                    }
                }
            }
        }
    }
}

void compute_c_and_dv_c(int nu, int nv, const double *F_mat, double *out_C, double *out_Dv) {
    if (!out_Dv) {
        gram_2x4_c(nu, nv, F_mat, nu, out_C);
        return;
    }
    #pragma omp parallel for schedule(dynamic, 4) if ((size_t)nu * nu * nv >= 1000000ULL)
    for (int i = 0; i < nu; i++) {
        const double *fi = &F_mat[(size_t)i * nv];
        for (int j = i; j < nu; j++) {
            const double *fj = &F_mat[(size_t)j * nv];
            double sc = 0.0, sd = 0.0;
            #pragma omp simd reduction(+:sc,sd)
            for (int k = 0; k < nv; k++) {
                double a = fi[k], b = fj[k];
                sc += a * b;
                sd += (a * a) * (b * b);
            }
            out_C[(size_t)i * nu + j] = out_C[(size_t)j * nu + i] = sc;
            out_Dv[(size_t)i * nu + j] = out_Dv[(size_t)j * nu + i] = sd;
        }
    }
}

void compute_cz_stats_c(
    int nu, int nv, const double *F_mat, double tr4, double diag_tot, double *out_stats
) {
    double sum_c2_all = 0.0, sum_c2_off = 0.0, sum_dv_off = 0.0;
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:sum_c2_all,sum_c2_off,sum_dv_off) if ((size_t)nu * nu * nv >= 500000ULL)
    for (int i = 0; i < nu; i++) {
        const double *fi = &F_mat[(size_t)i * nv];
        double d_ii = 0.0;
        #pragma omp simd reduction(+:d_ii)
        for (int k = 0; k < nv; k++) d_ii += fi[k] * fi[k];
        sum_c2_all += d_ii * d_ii;
        for (int j = i + 1; j < nu; j++) {
            const double *fj = &F_mat[(size_t)j * nv];
            double sc = 0.0, sd = 0.0;
            #pragma omp simd reduction(+:sc,sd)
            for (int k = 0; k < nv; k++) {
                double a = fi[k], b = fj[k];
                sc += a * b;
                sd += (a * a) * (b * b);
            }
            sum_c2_all += 2.0 * sc * sc;
            sum_c2_off += 2.0 * sc * sc;
            sum_dv_off += 2.0 * sd;
        }
    }
    out_stats[0] = fabs(sum_c2_all - tr4) / (tr4 > 1.0 ? tr4 : 1.0);
    out_stats[1] = fabs((sum_c2_off - sum_dv_off) - (tr4 - diag_tot)) / (tr4 > 1.0 ? tr4 : 1.0);
    out_stats[2] = sqrt(sum_c2_off / (double)(nu > 1 ? (int64_t)nu * (nu - 1) : 1)) / sqrt((double)nv);
    out_stats[3] = sum_c2_off / (diag_tot > 1e-15 ? diag_tot : 1e-15);
}

static double pythag_c(double a, double b) {
    double absa = fabs(a), absb = fabs(b);
    if (absa > absb) { double r = absb / absa; return absa * sqrt(1.0 + r * r); }
    if (absb == 0.0) return 0.0;
    double r = absa / absb;
    return absb * sqrt(1.0 + r * r);
}

static void tred2_c(int n, int ld, double *z, double *d, double *e) {
    double *g_arr = (double *)malloc((size_t)n * sizeof(double));
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[(size_t)i * ld + k]);
            if (scale == 0.0) {
                e[i] = z[(size_t)i * ld + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    z[(size_t)i * ld + k] /= scale;
                    h += z[(size_t)i * ld + k] * z[(size_t)i * ld + k];
                }
                double f = z[(size_t)i * ld + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[(size_t)i * ld + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[(size_t)j * ld + i] = z[(size_t)i * ld + j] / h;
                    g = 0.0;
                    const double *zi = &z[(size_t)i * ld];
                    const double *zj = &z[(size_t)j * ld];
                    #pragma omp simd reduction(+:g)
                    for (int k = 0; k <= j; k++) g += zj[k] * zi[k];
                    for (int k = j + 1; k <= l; k++) g += z[(size_t)k * ld + j] * zi[k];
                    e[j] = g / h;
                    f += e[j] * zi[j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = z[(size_t)i * ld + j];
                    e[j] = g = e[j] - hh * f;
                    double *zj = &z[(size_t)j * ld];
                    const double *zi = &z[(size_t)i * ld];
                    #pragma omp simd
                    for (int k = 0; k <= j; k++) zj[k] -= (f * e[k] + g * zi[k]);
                }
            }
        } else {
            e[i] = z[(size_t)i * ld + l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        int l = i - 1;
        if (d[i] != 0.0 && l >= 0) {
            const double *zi = &z[(size_t)i * ld];
            for (int j = 0; j <= l; j++) g_arr[j] = 0.0;
            for (int k = 0; k <= l; k++) {
                double zik = zi[k];
                const double *zk = &z[(size_t)k * ld];
                #pragma omp simd
                for (int j = 0; j <= l; j++) g_arr[j] += zik * zk[j];
            }
            for (int k = 0; k <= l; k++) {
                double zki = z[(size_t)k * ld + i];
                double *zk = &z[(size_t)k * ld];
                #pragma omp simd
                for (int j = 0; j <= l; j++) zk[j] -= zki * g_arr[j];
            }
        }
        d[i] = z[(size_t)i * ld + i];
        z[(size_t)i * ld + i] = 1.0;
        for (int j = 0; j <= l; j++) z[(size_t)j * ld + i] = z[(size_t)i * ld + j] = 0.0;
    }
    free(g_arr);
}

static int tqli_c(int n, int ld, double *d, double *e, double *z) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        while (1) {
            int m;
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m == l) break;
            if (iter++ == 120) return -1;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = pythag_c(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i];
                double b = c * e[i];
                e[i + 1] = (r = pythag_c(f, g));
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                d[i + 1] = g + (p = s * r); g = c * r - b;
                double *z1 = &z[(size_t)(i + 1) * ld];
                double *z0 = &z[(size_t)i * ld];
                #pragma omp simd
                for (int k = 0; k < n; k++) {
                    double f0 = z0[k], f2 = z1[k];
                    z1[k] = s * f0 + c * f2;
                    z0[k] = c * f0 - s * f2;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    return 0;
}

static void tred2_vals_c(int n, int ld, double *a, double *d, double *e, double *out_h) {
    int max_t = 1;
    #ifdef _OPENMP
    max_t = omp_get_max_threads();
    if (max_t > 64) max_t = 64;
    #endif
    double *e_buf = (n >= 256) ? (double *)malloc((size_t)max_t * (size_t)n * sizeof(double)) : NULL;
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(a[(size_t)i * ld + k]);
            if (scale == 0.0) {
                e[i] = a[(size_t)i * ld + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    a[(size_t)i * ld + k] /= scale;
                    h += a[(size_t)i * ld + k] * a[(size_t)i * ld + k];
                }
                double f = a[(size_t)i * ld + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[(size_t)i * ld + l] = f - g;
                const double *ai = &a[(size_t)i * ld];
                double inv_h = 1.0 / h;
                double ff = 0.0;
                if (l >= 256 && e_buf != NULL) {
                    int active_t = max_t;
                    memset(e, 0, (size_t)(l + 1) * sizeof(double));
                    #pragma omp parallel num_threads(max_t)
                    {
                        int tid = 0;
                        #ifdef _OPENMP
                        tid = omp_get_thread_num();
                        if (tid == 0) active_t = omp_get_num_threads();
                        #endif
                        double *my_e = &e_buf[(size_t)tid * (size_t)n];
                        memset(my_e, 0, (size_t)(l + 1) * sizeof(double));
                        #pragma omp for schedule(dynamic, 16)
                        for (int j = 0; j <= l; j++) {
                            const double *aj = &a[(size_t)j * ld];
                            double aij = ai[j];
                            double gg = 0.0;
                            #pragma omp simd reduction(+:gg)
                            for (int k = 0; k <= j; k++) gg += aj[k] * ai[k];
                            my_e[j] += gg;
                            #pragma omp simd
                            for (int k = 0; k < j; k++) my_e[k] += aj[k] * aij;
                        }
                    }
                    for (int t = 0; t < active_t; t++) {
                        const double *te = &e_buf[(size_t)t * (size_t)n];
                        #pragma omp simd
                        for (int j = 0; j <= l; j++) e[j] += te[j];
                    }
                    for (int j = 0; j <= l; j++) {
                        e[j] *= inv_h;
                        ff += e[j] * ai[j];
                    }
                    double hh = ff / (h + h);
                    for (int j = 0; j <= l; j++) e[j] -= hh * ai[j];
                    #pragma omp parallel for schedule(dynamic, 16) num_threads(max_t)
                    for (int j = 0; j <= l; j++) {
                        double fj = ai[j], gj = e[j];
                        double *aj = &a[(size_t)j * ld];
                        #pragma omp simd
                        for (int k = 0; k <= j; k++) aj[k] -= (fj * e[k] + gj * ai[k]);
                    }
                } else {
                    for (int j = 0; j <= l; j++) e[j] = 0.0;
                    for (int j = 0; j <= l; j++) {
                        const double *aj = &a[(size_t)j * ld];
                        double aij = ai[j];
                        double gg = 0.0;
                        for (int k = 0; k <= j; k++) gg += aj[k] * ai[k];
                        e[j] += gg;
                        for (int k = 0; k < j; k++) e[k] += aj[k] * aij;
                    }
                    for (int j = 0; j <= l; j++) {
                        e[j] *= inv_h;
                        ff += e[j] * ai[j];
                    }
                    double hh = ff / (h + h);
                    for (int j = 0; j <= l; j++) e[j] -= hh * ai[j];
                    for (int j = 0; j <= l; j++) {
                        double fj = ai[j], gj = e[j];
                        double *aj = &a[(size_t)j * ld];
                        for (int k = 0; k <= j; k++) aj[k] -= (fj * e[k] + gj * ai[k]);
                    }
                }
            }
        } else {
            e[i] = a[(size_t)i * ld + l];
        }
        if (out_h) out_h[i] = h;
        d[i] = h;
    }
    free(e_buf);
    if (out_h) out_h[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; i++) d[i] = a[(size_t)i * ld + i];
}

static int tqli_vals_c(int n, double *d, double *e) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        while (1) {
            int m;
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m == l) break;
            if (iter++ == 120) return -1;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = pythag_c(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i];
                double b = c * e[i];
                e[i + 1] = (r = pythag_c(f, g));
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                d[i + 1] = g + (p = s * r); g = c * r - b;
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    return 0;
}

static void tridiag_inv_vec_c(
    int n, const double *d_tri, const double *e_sub, double mu,
    int k_idx, int n_prev, const double *prev_vecs, double *out_y
) {
    double *dl = (double *)malloc((size_t)n * sizeof(double));
    double *dd = (double *)malloc((size_t)n * sizeof(double));
    double *du = (double *)malloc((size_t)n * sizeof(double));
    double *du2 = (double *)calloc((size_t)n, sizeof(double));
    int *ipiv = (int *)calloc((size_t)n, sizeof(int));

    double piv_floor = 1e-13 * (fabs(mu) > 1.0 ? fabs(mu) : 1.0);
    for (int i = 0; i < n; i++) dd[i] = d_tri[i] - mu;
    for (int i = 0; i < n - 1; i++) { dl[i] = e_sub[i]; du[i] = e_sub[i]; }
    for (int i = 0; i < n - 1; i++) {
        if (fabs(dd[i]) >= fabs(dl[i])) {
            ipiv[i] = 0;
            double piv = dd[i];
            if (fabs(piv) < piv_floor) piv = (piv >= 0.0) ? piv_floor : -piv_floor;
            dd[i] = piv;
            double mult = dl[i] / piv;
            dl[i] = mult;
            dd[i + 1] -= mult * du[i];
        } else {
            ipiv[i] = 1;
            double piv = dl[i];
            double mult = dd[i] / piv;
            dd[i] = piv;
            double tmp_d = dd[i + 1];
            dd[i + 1] = du[i] - mult * tmp_d;
            du[i] = tmp_d;
            if (i + 1 < n - 1) {
                du2[i] = du[i + 1];
                du[i + 1] = -mult * du[i + 1];
            }
            dl[i] = mult;
        }
    }
    if (fabs(dd[n - 1]) < piv_floor) dd[n - 1] = (dd[n - 1] >= 0.0) ? piv_floor : -piv_floor;

    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(k_idx + 1) * 0xBF58476D1CE4E5B9ULL);
    double nrm = 0.0;
    for (int i = 0; i < n; i++) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        double v = ((double)((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
        out_y[i] = v;
        nrm += v * v;
    }
    nrm = sqrt(nrm > 1e-30 ? nrm : 1.0);
    for (int i = 0; i < n; i++) out_y[i] /= nrm;

    for (int it = 0; it < 10; it++) {
        for (int p = 0; p < n_prev; p++) {
            const double *vp = &prev_vecs[(size_t)p * n];
            double dot = 0.0;
            for (int i = 0; i < n; i++) dot += out_y[i] * vp[i];
            for (int i = 0; i < n; i++) out_y[i] -= dot * vp[i];
        }
        for (int i = 0; i < n - 1; i++) {
            if (ipiv[i]) {
                double tmp = out_y[i];
                out_y[i] = out_y[i + 1];
                out_y[i + 1] = tmp - dl[i] * out_y[i];
            } else {
                out_y[i + 1] -= dl[i] * out_y[i];
            }
        }
        out_y[n - 1] /= dd[n - 1];
        if (n >= 2) out_y[n - 2] = (out_y[n - 2] - du[n - 2] * out_y[n - 1]) / dd[n - 2];
        for (int i = n - 3; i >= 0; i--) {
            out_y[i] = (out_y[i] - du[i] * out_y[i + 1] - du2[i] * out_y[i + 2]) / dd[i];
        }
        for (int p = 0; p < n_prev; p++) {
            const double *vp = &prev_vecs[(size_t)p * n];
            double dot = 0.0;
            for (int i = 0; i < n; i++) dot += out_y[i] * vp[i];
            for (int i = 0; i < n; i++) out_y[i] -= dot * vp[i];
        }
        nrm = 0.0;
        for (int i = 0; i < n; i++) nrm += out_y[i] * out_y[i];
        nrm = sqrt(nrm > 1e-30 ? nrm : 1.0);
        for (int i = 0; i < n; i++) out_y[i] /= nrm;
    }
    free(dl); free(dd); free(du); free(du2); free(ipiv);
}

static int svk_block_lanczos_F_c(
    int nu, int nv, const double *F_mat, int k_use,
    double *out_sv, double *out_U_top, double *out_V_top, double *out_max_res
) {
    const int B = 4;
    const int K_steps = 32;
    const int M = B * K_steps;
    if (nu < M || k_use > B) return -1;

    double *Q = (double *)calloc((size_t)nu * M, sizeof(double));
    double *U = (double *)calloc((size_t)nv * B, sizeof(double));
    double *W = (double *)calloc((size_t)nu * B, sizeof(double));
    double *H = (double *)calloc((size_t)M * M, sizeof(double));

    uint64_t rng = 0x2026121599ABCDEFULL ^ (uint64_t)nu * 0xBF58476D1CE4E5B9ULL;
    for (int i = 0; i < nu; i++) {
        for (int b = 0; b < B; b++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            Q[(size_t)i * M + b] = ((double)((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
        }
    }
    for (int b = 0; b < B; b++) {
        for (int pass = 0; pass < 2; pass++) {
            for (int p = 0; p < b; p++) {
                double dot = 0.0;
                for (int i = 0; i < nu; i++) dot += Q[(size_t)i * M + b] * Q[(size_t)i * M + p];
                for (int i = 0; i < nu; i++) Q[(size_t)i * M + b] -= dot * Q[(size_t)i * M + p];
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < nu; i++) nrm += Q[(size_t)i * M + b] * Q[(size_t)i * M + b];
        nrm = sqrt(nrm > 1e-30 ? nrm : 1.0);
        for (int i = 0; i < nu; i++) Q[(size_t)i * M + b] /= nrm;
    }

    int max_t = 1;
    #ifdef _OPENMP
    max_t = omp_get_max_threads();
    if (max_t > 64) max_t = 64;
    #endif
    double *thr_U = (double *)malloc((size_t)max_t * (size_t)nv * B * sizeof(double));
    double *thr_C = (double *)malloc((size_t)max_t * (size_t)M * B * sizeof(double));
    double *C_sum = (double *)malloc((size_t)M * B * sizeof(double));

    for (int step = 0; step < K_steps; step++) {
        int col0 = step * B;
        int active_t = max_t;
        memset(thr_U, 0, (size_t)max_t * (size_t)nv * B * sizeof(double));
        #pragma omp parallel num_threads(max_t)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            if (tid == 0) active_t = omp_get_num_threads();
            #endif
            double *myU = &thr_U[(size_t)tid * nv * B];
            #pragma omp for schedule(static)
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv];
                const double *qi = &Q[(size_t)i * M + col0];
                double q0 = qi[0], q1 = qi[1], q2 = qi[2], q3 = qi[3];
                #pragma omp simd
                for (int j = 0; j < nv; j++) {
                    double fv = row[j];
                    double *uj = &myU[(size_t)j * B];
                    uj[0] += fv * q0; uj[1] += fv * q1; uj[2] += fv * q2; uj[3] += fv * q3;
                }
            }
        }
        memset(U, 0, (size_t)nv * B * sizeof(double));
        for (int t = 0; t < active_t; t++) {
            const double *src = &thr_U[(size_t)t * nv * B];
            for (size_t idx = 0; idx < (size_t)nv * B; idx++) U[idx] += src[idx];
        }

        #pragma omp parallel for schedule(static) num_threads(max_t)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = 0; j < nv; j++) {
                double fv = row[j];
                const double *uj = &U[(size_t)j * B];
                s0 += fv * uj[0]; s1 += fv * uj[1]; s2 += fv * uj[2]; s3 += fv * uj[3];
            }
            double *wi = &W[(size_t)i * B];
            wi[0] = s0; wi[1] = s1; wi[2] = s2; wi[3] = s3;
        }

        int cur_dim = col0 + B;
        for (int pass = 0; pass < 2; pass++) {
            int active_tc = max_t;
            memset(thr_C, 0, (size_t)max_t * (size_t)cur_dim * B * sizeof(double));
            #pragma omp parallel num_threads(max_t)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                if (tid == 0) active_tc = omp_get_num_threads();
                #endif
                double *myC = &thr_C[(size_t)tid * cur_dim * B];
                #pragma omp for schedule(static)
                for (int i = 0; i < nu; i++) {
                    const double *qi = &Q[(size_t)i * M];
                    const double *wi = &W[(size_t)i * B];
                    double w0 = wi[0], w1 = wi[1], w2 = wi[2], w3 = wi[3];
                    for (int c = 0; c < cur_dim; c++) {
                        double qv = qi[c];
                        double *mc = &myC[(size_t)c * B];
                        mc[0] += qv * w0; mc[1] += qv * w1; mc[2] += qv * w2; mc[3] += qv * w3;
                    }
                }
            }
            memset(C_sum, 0, (size_t)cur_dim * B * sizeof(double));
            for (int t = 0; t < active_tc; t++) {
                const double *src = &thr_C[(size_t)t * cur_dim * B];
                for (int idx = 0; idx < cur_dim * B; idx++) C_sum[idx] += src[idx];
            }
            if (pass == 0) {
                for (int c = 0; c < cur_dim; c++)
                    for (int b = 0; b < B; b++) {
                        H[(size_t)c * M + col0 + b] = C_sum[(size_t)c * B + b];
                        H[(size_t)(col0 + b) * M + c] = C_sum[(size_t)c * B + b];
                    }
            }
            #pragma omp parallel for schedule(static) num_threads(max_t)
            for (int i = 0; i < nu; i++) {
                const double *qi = &Q[(size_t)i * M];
                double *wi = &W[(size_t)i * B];
                double s0 = wi[0], s1 = wi[1], s2 = wi[2], s3 = wi[3];
                for (int c = 0; c < cur_dim; c++) {
                    double qv = qi[c];
                    const double *cs = &C_sum[(size_t)c * B];
                    s0 -= qv * cs[0]; s1 -= qv * cs[1]; s2 -= qv * cs[2]; s3 -= qv * cs[3];
                }
                wi[0] = s0; wi[1] = s1; wi[2] = s2; wi[3] = s3;
            }
        }

        if (step + 1 < K_steps) {
            int nxt0 = (step + 1) * B;
            for (int b = 0; b < B; b++) {
                for (int p = 0; p < b; p++) {
                    double dot = 0.0;
                    for (int i = 0; i < nu; i++) dot += W[(size_t)i * B + b] * Q[(size_t)i * M + nxt0 + p];
                    for (int i = 0; i < nu; i++) W[(size_t)i * B + b] -= dot * Q[(size_t)i * M + nxt0 + p];
                    H[(size_t)(nxt0 + p) * M + col0 + b] = dot;
                    H[(size_t)(col0 + b) * M + nxt0 + p] = dot;
                }
                double nrm = 0.0;
                for (int i = 0; i < nu; i++) nrm += W[(size_t)i * B + b] * W[(size_t)i * B + b];
                nrm = sqrt(nrm);
                H[(size_t)(nxt0 + b) * M + col0 + b] = nrm;
                H[(size_t)(col0 + b) * M + nxt0 + b] = nrm;
                double inv_n = (nrm > 1e-14) ? (1.0 / nrm) : 0.0;
                for (int i = 0; i < nu; i++) Q[(size_t)i * M + nxt0 + b] = W[(size_t)i * B + b] * inv_n;
            }
        }
    }

    double *d = (double *)malloc((size_t)M * sizeof(double));
    double *e = (double *)malloc((size_t)M * sizeof(double));
    tred2_c(M, M, H, d, e);
    for (int i = 0; i < M; i++) {
        for (int j = i + 1; j < M; j++) {
            double tmp = H[(size_t)i * M + j];
            H[(size_t)i * M + j] = H[(size_t)j * M + i];
            H[(size_t)j * M + i] = tmp;
        }
    }
    int rc = tqli_c(M, M, d, e, H);
    if (rc != 0) {
        free(d); free(e); free(thr_U); free(thr_C); free(C_sum); free(Q); free(U); free(W); free(H);
        return -1;
    }

    int *ord = (int *)malloc((size_t)M * sizeof(int));
    for (int i = 0; i < M; i++) ord[i] = i;
    for (int i = 0; i < M - 1; i++) {
        int mx = i;
        for (int j = i + 1; j < M; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
        if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
    }

    memset(out_sv, 0, (size_t)nu * sizeof(double));
    for (int k = 0; k < k_use; k++) {
        double lam = (d[ord[k]] > 0.0) ? d[ord[k]] : 0.0;
        double sv = sqrt(lam);
        out_sv[k] = sv;
        const double *hk = &H[(size_t)ord[k] * M];
        double *uk = &out_U_top[(size_t)k * nu];
        double nrm = 0.0;
        for (int i = 0; i < nu; i++) {
            const double *qi = &Q[(size_t)i * M];
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int c = 0; c < M; c++) s += qi[c] * hk[c];
            uk[i] = s;
            nrm += s * s;
        }
        nrm = sqrt(nrm > 1e-30 ? nrm : 1.0);
        for (int i = 0; i < nu; i++) uk[i] /= nrm;
    }

    memset(thr_U, 0, (size_t)max_t * (size_t)nv * k_use * sizeof(double));
    int active_t = max_t;
    #pragma omp parallel num_threads(max_t)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        if (tid == 0) active_t = omp_get_num_threads();
        #endif
        double *myV = &thr_U[(size_t)tid * nv * k_use];
        #pragma omp for schedule(static)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            double ukv[4];
            for (int k = 0; k < k_use; k++) ukv[k] = out_U_top[(size_t)k * nu + i];
            #pragma omp simd
            for (int j = 0; j < nv; j++) {
                double fv = row[j];
                double *vj = &myV[(size_t)j * k_use];
                for (int k = 0; k < k_use; k++) vj[k] += fv * ukv[k];
            }
        }
    }
    for (int j = 0; j < nv; j++) {
        for (int k = 0; k < k_use; k++) {
            double acc = 0.0;
            for (int t = 0; t < active_t; t++) acc += thr_U[(size_t)t * nv * k_use + (size_t)j * k_use + k];
            double sv = out_sv[k];
            out_V_top[(size_t)k * nv + j] = (sv > 1e-14) ? (acc / sv) : 0.0;
        }
    }
    double *V_blk = (double *)malloc((size_t)nv * k_use * sizeof(double));
    for (int j = 0; j < nv; j++)
        for (int k = 0; k < k_use; k++) V_blk[(size_t)j * k_use + k] = out_V_top[(size_t)k * nv + j];
    double res_sq[4] = {0};
    int active_tr = max_t;
    memset(thr_C, 0, (size_t)max_t * k_use * sizeof(double));
    #pragma omp parallel num_threads(max_t)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        if (tid == 0) active_tr = omp_get_num_threads();
        #endif
        double my_r[4] = {0};
        #pragma omp for schedule(static)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            double fv_acc[4] = {0};
            for (int j = 0; j < nv; j++) {
                double fv = row[j];
                const double *vj = &V_blk[(size_t)j * k_use];
                #pragma omp simd
                for (int k = 0; k < k_use; k++) fv_acc[k] += fv * vj[k];
            }
            for (int k = 0; k < k_use; k++) {
                double df = fv_acc[k] - out_sv[k] * out_U_top[(size_t)k * nu + i];
                my_r[k] += df * df;
            }
        }
        for (int k = 0; k < k_use; k++) thr_C[(size_t)tid * k_use + k] = my_r[k];
    }
    double max_res = 0.0;
    for (int k = 0; k < k_use; k++) {
        for (int t = 0; t < active_tr; t++) res_sq[k] += thr_C[(size_t)t * k_use + k];
        double sv = out_sv[k];
        double rel = sqrt(res_sq[k]) / (sv > 1e-15 ? sv : 1.0);
        if (rel > max_res) max_res = rel;
    }
    *out_max_res = max_res;

    free(V_blk); free(ord); free(d); free(e); free(thr_U); free(thr_C); free(C_sum);
    free(Q); free(U); free(W); free(H);
    return 0;
}

int analyze_f_ii_exact_c(
    int nu, int nv, const double *F_mat, int k_top,
    double *out_sv, double *out_U_top, double *out_V_top, double *out_metrics
) {
    int ld = ((nu & 15) == 0) ? (nu + 9) : nu;
    double *G = (double *)malloc((size_t)nu * ld * sizeof(double));
    gram_2x4_c(nu, nv, F_mat, ld, G);

    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < nu; i++) {
        double d_ii = G[(size_t)i * ld + i];
        tr2 += d_ii;
        tr4 += d_ii * d_ii;
        for (int j = i + 1; j < nu; j++) {
            double v = G[(size_t)i * ld + j];
            tr4 += 2.0 * v * v;
        }
    }

    double *col_sq = (double *)calloc((size_t)nv, sizeof(double));
    double diag_both = 0.0, sum_row_sq2 = 0.0;
    for (int i = 0; i < nu; i++) {
        const double *fi = &F_mat[(size_t)i * nv];
        double r2 = 0.0;
        for (int j = 0; j < nv; j++) {
            double v = fi[j];
            double v2 = v * v;
            r2 += v2;
            diag_both += v2 * v2;
            col_sq[j] += v2;
        }
        sum_row_sq2 += r2 * r2;
    }
    double sum_col_sq2 = 0.0;
    for (int j = 0; j < nv; j++) sum_col_sq2 += col_sq[j] * col_sq[j];
    free(col_sq);

    double diag_u = sum_row_sq2 - diag_both;
    double diag_v = sum_col_sq2 - diag_both;
    double diag_tot = sum_row_sq2 + sum_col_sq2 - diag_both;
    double off_diag = tr4 - diag_tot;

    int k_use = (k_top < nu) ? k_top : nu;
    double max_res = 1e9;
    int fast_ok = 0;

    if (nu > 1024 && k_use <= 4) {
        double bl_res = 1e9;
        int bl_rc = svk_block_lanczos_F_c(nu, nv, F_mat, k_use, out_sv, out_U_top, out_V_top, &bl_res);
        if (bl_rc == 0 && bl_res < 1e-4) {
            max_res = bl_res;
            fast_ok = 1;
        }
    }

    double *G0 = NULL;
    double *d = NULL;
    double *e = NULL;
    if (!fast_ok) {
        G0 = (double *)malloc((size_t)nu * nu * sizeof(double));
        for (int i = 0; i < nu; i++) memcpy(&G0[(size_t)i * nu], &G[(size_t)i * ld], (size_t)nu * sizeof(double));
        d = (double *)malloc((size_t)nu * sizeof(double));
        e = (double *)malloc((size_t)nu * sizeof(double));
    }

    if (!fast_ok && nu > 256 && k_use <= 8) {
        double *h_arr = (double *)malloc((size_t)nu * sizeof(double));
        double *d_tri = (double *)malloc((size_t)nu * sizeof(double));
        double *e_sub = (double *)malloc((size_t)nu * sizeof(double));
        tred2_vals_c(nu, ld, G, d, e, h_arr);
        for (int i = 0; i < nu; i++) {
            d_tri[i] = d[i];
            e_sub[i] = (i + 1 < nu) ? e[i + 1] : 0.0;
        }
        int rc = tqli_vals_c(nu, d, e);
        if (rc == 0) {
            int *ord = (int *)malloc((size_t)nu * sizeof(int));
            for (int i = 0; i < nu; i++) ord[i] = i;
            for (int i = 0; i < nu - 1; i++) {
                int mx = i;
                for (int j = i + 1; j < nu; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
                if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
            }
            for (int k = 0; k < nu; k++) {
                double ev = d[ord[k]];
                out_sv[k] = (ev > 0.0) ? sqrt(ev) : 0.0;
            }
            for (int k = 0; k < k_use; k++) {
                tridiag_inv_vec_c(nu, d_tri, e_sub, d[ord[k]], k, k, out_U_top, &out_U_top[(size_t)k * nu]);
            }
            for (int i = 2; i < nu; i++) {
                double hi = h_arr[i];
                if (hi == 0.0) continue;
                int l = i - 1;
                const double *v = &G[(size_t)i * ld];
                for (int k = 0; k < k_use; k++) {
                    double *uk = &out_U_top[(size_t)k * nu];
                    double dot = 0.0;
                    #pragma omp simd reduction(+:dot)
                    for (int j = 0; j <= l; j++) dot += v[j] * uk[j];
                    double alpha = dot / hi;
                    #pragma omp simd
                    for (int j = 0; j <= l; j++) uk[j] -= alpha * v[j];
                }
            }
            max_res = 0.0;
            for (int k = 0; k < k_use; k++) {
                double lam = (d[ord[k]] > 0.0) ? d[ord[k]] : 0.0;
                double sv = sqrt(lam);
                double *uk = &out_U_top[(size_t)k * nu];
                double nrm = 0.0;
                for (int i = 0; i < nu; i++) nrm += uk[i] * uk[i];
                nrm = sqrt(nrm > 1e-30 ? nrm : 1.0);
                for (int i = 0; i < nu; i++) uk[i] /= nrm;
                double r2 = 0.0;
                #pragma omp parallel for reduction(+:r2) schedule(static) if (nu >= 512)
                for (int i = 0; i < nu; i++) {
                    const double *g0i = &G0[(size_t)i * nu];
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int j = 0; j < nu; j++) s += g0i[j] * uk[j];
                    double diff = s - lam * uk[i];
                    r2 += diff * diff;
                }
                double rel_r = sqrt(r2) / (lam > 1e-15 ? lam : 1.0);
                if (rel_r > max_res) max_res = rel_r;
                double *vk = &out_V_top[(size_t)k * nv];
                if (sv > 1e-14) {
                    memset(vk, 0, (size_t)nv * sizeof(double));
                    for (int i = 0; i < nu; i++) {
                        double uki = uk[i] / sv;
                        const double *fi = &F_mat[(size_t)i * nv];
                        #pragma omp simd
                        for (int j = 0; j < nv; j++) vk[j] += fi[j] * uki;
                    }
                } else {
                    memset(vk, 0, (size_t)nv * sizeof(double));
                }
            }
            if (max_res < 1e-9) fast_ok = 1;
            free(ord);
        }
        free(h_arr); free(d_tri); free(e_sub);
    }

    if (!fast_ok) {
        if (nu > 256 && k_use <= 8) {
            for (int i = 0; i < nu; i++) memcpy(&G[(size_t)i * ld], &G0[(size_t)i * nu], (size_t)nu * sizeof(double));
        }
        tred2_c(nu, ld, G, d, e);
        for (int i = 0; i < nu; i++) {
            for (int j = i + 1; j < nu; j++) {
                double tmp = G[(size_t)i * ld + j];
                G[(size_t)i * ld + j] = G[(size_t)j * ld + i];
                G[(size_t)j * ld + i] = tmp;
            }
        }
        int rc = tqli_c(nu, ld, d, e, G);
        if (rc != 0) {
            free(G); free(G0); free(d); free(e);
            return rc;
        }
        int *ord = (int *)malloc((size_t)nu * sizeof(int));
        for (int i = 0; i < nu; i++) ord[i] = i;
        for (int i = 0; i < nu - 1; i++) {
            int mx = i;
            for (int j = i + 1; j < nu; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
            if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
        }
        max_res = 0.0;
        for (int k = 0; k < nu; k++) {
            double ev = d[ord[k]];
            out_sv[k] = (ev > 0.0) ? sqrt(ev) : 0.0;
        }
        for (int k = 0; k < k_use; k++) {
            int col = ord[k];
            double lam = (d[col] > 0.0) ? d[col] : 0.0;
            double sv = sqrt(lam);
            double *uk = &out_U_top[(size_t)k * nu];
            double *vk = &out_V_top[(size_t)k * nv];
            for (int i = 0; i < nu; i++) uk[i] = G[(size_t)col * ld + i];
            double r2 = 0.0;
            for (int i = 0; i < nu; i++) {
                double s = 0.0;
                for (int j = 0; j < nu; j++) s += G0[(size_t)i * nu + j] * uk[j];
                double diff = s - lam * uk[i];
                r2 += diff * diff;
            }
            double rel_r = sqrt(r2) / (lam > 1e-15 ? lam : 1.0);
            if (rel_r > max_res) max_res = rel_r;
            if (sv > 1e-14) {
                memset(vk, 0, (size_t)nv * sizeof(double));
                for (int i = 0; i < nu; i++) {
                    double uki = uk[i] / sv;
                    const double *fi = &F_mat[(size_t)i * nv];
                    #pragma omp simd
                    for (int j = 0; j < nv; j++) vk[j] += fi[j] * uki;
                }
            } else {
                memset(vk, 0, (size_t)nv * sizeof(double));
            }
        }
        free(ord);
    }

    out_metrics[0] = tr2; out_metrics[1] = tr4;
    out_metrics[2] = diag_both; out_metrics[3] = diag_u; out_metrics[4] = diag_v;
    out_metrics[5] = diag_tot; out_metrics[6] = off_diag; out_metrics[7] = max_res;
    out_metrics[8] = sum_row_sq2;
    free(G); free(G0); free(d); free(e);
    return 0;
}

void eval_bilinear_batches_c(
    int nu, int nv, const double *F_mat,
    int n_real, const double *ra_vecs, const double *rb_vecs, double *out_r_abs, double *out_r_ray,
    int n_cpx, const double *ca_re, const double *ca_im, const double *cb_re, const double *cb_im,
    double *out_c_abs, double *out_c_ray
) {
    if ((size_t)nu * (size_t)nv < 131072ULL) {
        #pragma omp parallel for schedule(static)
        for (int s = 0; s < n_real; s++) {
            const double *a = &ra_vecs[(size_t)s * nu];
            const double *b = &rb_vecs[(size_t)s * nv];
            double acc = 0.0, na = 0.0, nb = 0.0;
            for (int j = 0; j < nv; j++) nb += b[j] * b[j];
            for (int i = 0; i < nu; i++) {
                double ai = a[i];
                na += ai * ai;
                if (ai != 0.0) {
                    const double *row = &F_mat[(size_t)i * nv];
                    double r_acc = 0.0;
                    #pragma omp simd reduction(+:r_acc)
                    for (int j = 0; j < nv; j++) r_acc += row[j] * b[j];
                    acc += ai * r_acc;
                }
            }
            double denom = sqrt(na) * sqrt(nb);
            out_r_abs[s] = fabs(acc);
            out_r_ray[s] = fabs(acc) / (denom > 1e-15 ? denom : 1.0);
        }

        #pragma omp parallel for schedule(static)
        for (int s = 0; s < n_cpx; s++) {
            const double *ar = &ca_re[(size_t)s * nu];
            const double *am = &ca_im[(size_t)s * nu];
            const double *br = &cb_re[(size_t)s * nv];
            const double *bm = &cb_im[(size_t)s * nv];
            double acc_r = 0.0, acc_m = 0.0, na = 0.0, nb = 0.0;
            for (int j = 0; j < nv; j++) nb += br[j] * br[j] + bm[j] * bm[j];
            for (int i = 0; i < nu; i++) {
                double ari = ar[i], ami = am[i];
                na += ari * ari + ami * ami;
                if (ari != 0.0 || ami != 0.0) {
                    const double *row = &F_mat[(size_t)i * nv];
                    double rr = 0.0, rm = 0.0;
                    #pragma omp simd reduction(+:rr,rm)
                    for (int j = 0; j < nv; j++) {
                        double fv = row[j];
                        rr += fv * br[j];
                        rm += fv * bm[j];
                    }
                    acc_r += ari * rr + ami * rm;
                    acc_m += ari * rm - ami * rr;
                }
            }
            double mag = hypot(acc_r, acc_m);
            double denom = sqrt(na) * sqrt(nb);
            out_c_abs[s] = mag;
            out_c_ray[s] = mag / (denom > 1e-15 ? denom : 1.0);
        }
        return;
    }

    int max_t = 1;
    #ifdef _OPENMP
    max_t = omp_get_max_threads();
    if (max_t > 64) max_t = 64;
    #endif

    {
        const int BS = 32;
        double *A_blk = (double *)malloc((size_t)nu * BS * sizeof(double));
        double *B_blk = (double *)malloc((size_t)nv * BS * sizeof(double));
        double *thr_acc = (double *)malloc((size_t)max_t * BS * sizeof(double));
        for (int s0 = 0; s0 < n_real; s0 += BS) {
            int bs = (s0 + BS <= n_real) ? BS : (n_real - s0);
            double na[32] = {0}, nb[32] = {0}, tot_acc[32] = {0};
            for (int p = 0; p < bs; p++) {
                const double *ap = &ra_vecs[(size_t)(s0 + p) * nu];
                const double *bp = &rb_vecs[(size_t)(s0 + p) * nv];
                double sa = 0.0, sb = 0.0;
                for (int i = 0; i < nu; i++) { double v = ap[i]; A_blk[(size_t)i * bs + p] = v; sa += v * v; }
                for (int j = 0; j < nv; j++) { double v = bp[j]; B_blk[(size_t)j * bs + p] = v; sb += v * v; }
                na[p] = sa; nb[p] = sb;
            }
            int active_t = max_t;
            #pragma omp parallel num_threads(max_t)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                if (tid == 0) active_t = omp_get_num_threads();
                #endif
                double my_acc[32];
                for (int p = 0; p < bs; p++) my_acc[p] = 0.0;
                #pragma omp for schedule(static)
                for (int i = 0; i < nu; i++) {
                    const double *row = &F_mat[(size_t)i * nv];
                    const double *ai = &A_blk[(size_t)i * bs];
                    double ry[32];
                    for (int p = 0; p < bs; p++) ry[p] = 0.0;
                    for (int j = 0; j < nv; j++) {
                        double fv = row[j];
                        const double *bj = &B_blk[(size_t)j * bs];
                        #pragma omp simd
                        for (int p = 0; p < bs; p++) ry[p] += fv * bj[p];
                    }
                    for (int p = 0; p < bs; p++) my_acc[p] += ai[p] * ry[p];
                }
                for (int p = 0; p < bs; p++) thr_acc[(size_t)tid * BS + p] = my_acc[p];
            }
            for (int t = 0; t < active_t; t++)
                for (int p = 0; p < bs; p++) tot_acc[p] += thr_acc[(size_t)t * BS + p];
            for (int p = 0; p < bs; p++) {
                double denom = sqrt(na[p]) * sqrt(nb[p]);
                double v = fabs(tot_acc[p]);
                out_r_abs[s0 + p] = v;
                out_r_ray[s0 + p] = v / (denom > 1e-15 ? denom : 1.0);
            }
        }
        free(A_blk); free(B_blk); free(thr_acc);
    }

    {
        const int BS = 32;
        double *AR_blk = (double *)malloc((size_t)nu * BS * sizeof(double));
        double *AM_blk = (double *)malloc((size_t)nu * BS * sizeof(double));
        double *BR_blk = (double *)malloc((size_t)nv * BS * sizeof(double));
        double *BM_blk = (double *)malloc((size_t)nv * BS * sizeof(double));
        double *thr_r = (double *)malloc((size_t)max_t * BS * sizeof(double));
        double *thr_m = (double *)malloc((size_t)max_t * BS * sizeof(double));
        for (int s0 = 0; s0 < n_cpx; s0 += BS) {
            int bs = (s0 + BS <= n_cpx) ? BS : (n_cpx - s0);
            double na[32] = {0}, nb[32] = {0}, tot_r[32] = {0}, tot_m[32] = {0};
            for (int p = 0; p < bs; p++) {
                const double *arp = &ca_re[(size_t)(s0 + p) * nu];
                const double *amp = &ca_im[(size_t)(s0 + p) * nu];
                const double *brp = &cb_re[(size_t)(s0 + p) * nv];
                const double *bmp = &cb_im[(size_t)(s0 + p) * nv];
                double sa = 0.0, sb = 0.0;
                for (int i = 0; i < nu; i++) {
                    double vr = arp[i], vm = amp[i];
                    AR_blk[(size_t)i * bs + p] = vr; AM_blk[(size_t)i * bs + p] = vm;
                    sa += vr * vr + vm * vm;
                }
                for (int j = 0; j < nv; j++) {
                    double vr = brp[j], vm = bmp[j];
                    BR_blk[(size_t)j * bs + p] = vr; BM_blk[(size_t)j * bs + p] = vm;
                    sb += vr * vr + vm * vm;
                }
                na[p] = sa; nb[p] = sb;
            }
            int active_t = max_t;
            #pragma omp parallel num_threads(max_t)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                if (tid == 0) active_t = omp_get_num_threads();
                #endif
                double mr[32], mm[32];
                for (int p = 0; p < bs; p++) { mr[p] = 0.0; mm[p] = 0.0; }
                #pragma omp for schedule(static)
                for (int i = 0; i < nu; i++) {
                    const double *row = &F_mat[(size_t)i * nv];
                    const double *ari = &AR_blk[(size_t)i * bs];
                    const double *ami = &AM_blk[(size_t)i * bs];
                    double ryr[32], rym[32];
                    for (int p = 0; p < bs; p++) { ryr[p] = 0.0; rym[p] = 0.0; }
                    for (int j = 0; j < nv; j++) {
                        double fv = row[j];
                        const double *brj = &BR_blk[(size_t)j * bs];
                        const double *bmj = &BM_blk[(size_t)j * bs];
                        #pragma omp simd
                        for (int p = 0; p < bs; p++) {
                            ryr[p] += fv * brj[p];
                            rym[p] += fv * bmj[p];
                        }
                    }
                    for (int p = 0; p < bs; p++) {
                        mr[p] += ari[p] * ryr[p] + ami[p] * rym[p];
                        mm[p] += ari[p] * rym[p] - ami[p] * ryr[p];
                    }
                }
                for (int p = 0; p < bs; p++) {
                    thr_r[(size_t)tid * BS + p] = mr[p];
                    thr_m[(size_t)tid * BS + p] = mm[p];
                }
            }
            for (int t = 0; t < active_t; t++) {
                for (int p = 0; p < bs; p++) {
                    tot_r[p] += thr_r[(size_t)t * BS + p];
                    tot_m[p] += thr_m[(size_t)t * BS + p];
                }
            }
            for (int p = 0; p < bs; p++) {
                double mag = hypot(tot_r[p], tot_m[p]);
                double denom = sqrt(na[p]) * sqrt(nb[p]);
                out_c_abs[s0 + p] = mag;
                out_c_ray[s0 + p] = mag / (denom > 1e-15 ? denom : 1.0);
            }
        }
        free(AR_blk); free(AM_blk); free(BR_blk); free(BM_blk); free(thr_r); free(thr_m);
    }
}

void opt_1bdd_adversarial_c(
    int nu, int nv, const double *F_mat,
    int k_sv, const double *U_top, const double *V_top,
    int n_real_seeds, const double *rseed_a, const double *rseed_b, int n_rand_real,
    int n_cpx_seeds, const double *cseed_ar, const double *cseed_am,
    const double *cseed_br, const double *cseed_bm, int n_rand_cpx,
    double *out_best_real, int *out_best_r_idx, double *out_ra, double *out_rb,
    double *out_best_cpx, int *out_best_c_idx,
    double *out_car, double *out_cam, double *out_cbr, double *out_cbm
) {
    double *FT = (double *)malloc((size_t)nv * nu * sizeof(double));
    #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 131072)
    for (int i = 0; i < nu; i++)
        for (int j = 0; j < nv; j++) FT[(size_t)j * nu + i] = F_mat[(size_t)i * nv + j];

    int tot_real = 2 * k_sv + n_real_seeds + n_rand_real + k_sv;
    double *A_mat = (double *)malloc((size_t)nu * tot_real * sizeof(double));
    double *B_mat = (double *)malloc((size_t)nv * tot_real * sizeof(double));
    double *r_vals = (double *)calloc((size_t)tot_real, sizeof(double));

    /* Pre-init A_mat and B_mat for all real starts (st-major inside each row) */
    int *need_a_from_b = (int *)calloc((size_t)tot_real, sizeof(int));
    for (int st = 0; st < tot_real; st++) {
        if (st < k_sv) {
            const double *uk = &U_top[(size_t)st * nu];
            for (int i = 0; i < nu; i++) A_mat[(size_t)i * tot_real + st] = (uk[i] >= 0.0) ? 1.0 : -1.0;
        } else if (st < 2 * k_sv) {
            int k = st - k_sv;
            const double *vk = &V_top[(size_t)k * nv];
            for (int j = 0; j < nv; j++) B_mat[(size_t)j * tot_real + st] = (vk[j] >= 0.0) ? 1.0 : -1.0;
            need_a_from_b[st] = 1;
        } else if (st < 2 * k_sv + n_real_seeds) {
            int s = st - 2 * k_sv;
            const double *sa = &rseed_a[(size_t)s * nu];
            const double *sb = &rseed_b[(size_t)s * nv];
            double nb = 0.0;
            for (int j = 0; j < nv; j++) { B_mat[(size_t)j * tot_real + st] = sb[j]; nb += fabs(sb[j]); }
            if (nb > 0.0) need_a_from_b[st] = 1;
            else {
                for (int i = 0; i < nu; i++) A_mat[(size_t)i * tot_real + st] = (sa[i] >= 0.0) ? 1.0 : -1.0;
            }
        } else if (st < 2 * k_sv + n_real_seeds + n_rand_real) {
            int rid = st - (2 * k_sv + n_real_seeds);
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(rid + 1) * 0xBF58476D1CE4E5B9ULL);
            for (int i = 0; i < nu; i++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                A_mat[(size_t)i * tot_real + st] = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
            }
        } else {
            int k = st - (2 * k_sv + n_real_seeds + n_rand_real);
            const double *uk = &U_top[(size_t)k * nu];
            const double *vk = &V_top[(size_t)k * nv];
            double mxu = 1e-12, mxv = 1e-12;
            for (int i = 0; i < nu; i++) if (fabs(uk[i]) > mxu) mxu = fabs(uk[i]);
            for (int j = 0; j < nv; j++) if (fabs(vk[j]) > mxv) mxv = fabs(vk[j]);
            for (int i = 0; i < nu; i++) A_mat[(size_t)i * tot_real + st] = uk[i] / mxu;
            for (int j = 0; j < nv; j++) B_mat[(size_t)j * tot_real + st] = vk[j] / mxv;
        }
    }

    int any_b_seed = 0;
    for (int st = 0; st < tot_real; st++) if (need_a_from_b[st]) any_b_seed = 1;
    if (any_b_seed) {
        #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            double acc[128];
            for (int st = 0; st < tot_real; st++) acc[st] = 0.0;
            for (int j = 0; j < nv; j++) {
                double fv = row[j];
                const double *bj = &B_mat[(size_t)j * tot_real];
                #pragma omp simd
                for (int st = 0; st < tot_real; st++) acc[st] += fv * bj[st];
            }
            for (int st = 0; st < tot_real; st++) {
                if (need_a_from_b[st]) A_mat[(size_t)i * tot_real + st] = (acc[st] >= 0.0) ? 1.0 : -1.0;
            }
        }
    }
    free(need_a_from_b);

    /* Batched PGD on k_sv continuous starts */
    int pgd_base = 2 * k_sv + n_real_seeds + n_rand_real;
    if (k_sv > 0) {
        double *Pa = (double *)malloc((size_t)nu * k_sv * sizeof(double));
        double *Pb = (double *)malloc((size_t)nv * k_sv * sizeof(double));
        double *Ga = (double *)malloc((size_t)nu * k_sv * sizeof(double));
        double *Gb = (double *)malloc((size_t)nv * k_sv * sizeof(double));
        for (int i = 0; i < nu; i++)
            for (int k = 0; k < k_sv; k++) Pa[(size_t)i * k_sv + k] = A_mat[(size_t)i * tot_real + pgd_base + k];
        for (int j = 0; j < nv; j++)
            for (int k = 0; k < k_sv; k++) Pb[(size_t)j * k_sv + k] = B_mat[(size_t)j * tot_real + pgd_base + k];
        double step = 0.25;
        for (int it = 0; it < 12; it++) {
            double gn_b[16] = {0};
            #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
            for (int j = 0; j < nv; j++) {
                const double *col = &FT[(size_t)j * nu];
                double g[16] = {0};
                for (int i = 0; i < nu; i++) {
                    double fv = col[i];
                    const double *ai = &Pa[(size_t)i * k_sv];
                    for (int k = 0; k < k_sv; k++) g[k] += fv * ai[k];
                }
                for (int k = 0; k < k_sv; k++) Gb[(size_t)j * k_sv + k] = g[k];
            }
            for (int j = 0; j < nv; j++)
                for (int k = 0; k < k_sv; k++) gn_b[k] += Gb[(size_t)j * k_sv + k] * Gb[(size_t)j * k_sv + k];
            double inv_gb[16];
            for (int k = 0; k < k_sv; k++) inv_gb[k] = (gn_b[k] > 1e-20) ? (step * sqrt((double)nv) / sqrt(gn_b[k])) : 0.0;
            for (int j = 0; j < nv; j++) {
                for (int k = 0; k < k_sv; k++) {
                    double nb = Pb[(size_t)j * k_sv + k] + inv_gb[k] * Gb[(size_t)j * k_sv + k];
                    Pb[(size_t)j * k_sv + k] = (nb > 1.0) ? 1.0 : ((nb < -1.0) ? -1.0 : nb);
                }
            }

            double gn_a[16] = {0};
            #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv];
                double g[16] = {0};
                for (int j = 0; j < nv; j++) {
                    double fv = row[j];
                    const double *bj = &Pb[(size_t)j * k_sv];
                    for (int k = 0; k < k_sv; k++) g[k] += fv * bj[k];
                }
                for (int k = 0; k < k_sv; k++) Ga[(size_t)i * k_sv + k] = g[k];
            }
            for (int i = 0; i < nu; i++)
                for (int k = 0; k < k_sv; k++) gn_a[k] += Ga[(size_t)i * k_sv + k] * Ga[(size_t)i * k_sv + k];
            double inv_ga[16];
            for (int k = 0; k < k_sv; k++) inv_ga[k] = (gn_a[k] > 1e-20) ? (step * sqrt((double)nu) / sqrt(gn_a[k])) : 0.0;
            for (int i = 0; i < nu; i++) {
                for (int k = 0; k < k_sv; k++) {
                    double na = Pa[(size_t)i * k_sv + k] + inv_ga[k] * Ga[(size_t)i * k_sv + k];
                    Pa[(size_t)i * k_sv + k] = (na > 1.0) ? 1.0 : ((na < -1.0) ? -1.0 : na);
                }
            }
            step *= 0.94;
        }
        for (int i = 0; i < nu; i++)
            for (int k = 0; k < k_sv; k++) A_mat[(size_t)i * tot_real + pgd_base + k] = Pa[(size_t)i * k_sv + k];
        for (int j = 0; j < nv; j++)
            for (int k = 0; k < k_sv; k++) B_mat[(size_t)j * tot_real + pgd_base + k] = Pb[(size_t)j * k_sv + k];
        free(Pa); free(Pb); free(Ga); free(Gb);
    }

    int max_t = 1;
    #ifdef _OPENMP
    max_t = omp_get_max_threads();
    if (max_t > 64) max_t = 64;
    #endif
    double *thr_v = (double *)malloc((size_t)max_t * (size_t)tot_real * sizeof(double));
    double cur_val_r[128] = {0};
    double prev2_r[128] = {0};
    int done_r[128] = {0};

    for (int it = 0; it < 18; it++) {
        int all_done = 1;
        for (int st = 0; st < tot_real; st++) if (!done_r[st]) { all_done = 0; break; }
        if (all_done) break;

        #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
        for (int j = 0; j < nv; j++) {
            const double *col = &FT[(size_t)j * nu];
            double acc[128];
            for (int st = 0; st < tot_real; st++) acc[st] = 0.0;
            for (int i = 0; i < nu; i++) {
                double fv = col[i];
                const double *ai = &A_mat[(size_t)i * tot_real];
                #pragma omp simd
                for (int st = 0; st < tot_real; st++) acc[st] += fv * ai[st];
            }
            double *bj = &B_mat[(size_t)j * tot_real];
            for (int st = 0; st < tot_real; st++) {
                if (!done_r[st]) bj[st] = (acc[st] >= 0.0) ? 1.0 : -1.0;
            }
        }

        int active_t = max_t;
        #pragma omp parallel num_threads(max_t) if ((size_t)nu * nv >= 65536)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            if (tid == 0) active_t = omp_get_num_threads();
            #endif
            double my_v[128];
            for (int st = 0; st < tot_real; st++) my_v[st] = 0.0;
            #pragma omp for schedule(static)
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv];
                double acc[128];
                for (int st = 0; st < tot_real; st++) acc[st] = 0.0;
                for (int j = 0; j < nv; j++) {
                    double fv = row[j];
                    const double *bj = &B_mat[(size_t)j * tot_real];
                    #pragma omp simd
                    for (int st = 0; st < tot_real; st++) acc[st] += fv * bj[st];
                }
                double *ai = &A_mat[(size_t)i * tot_real];
                for (int st = 0; st < tot_real; st++) {
                    if (!done_r[st]) {
                        ai[st] = (acc[st] >= 0.0) ? 1.0 : -1.0;
                        my_v[st] += fabs(acc[st]);
                    }
                }
            }
            for (int st = 0; st < tot_real; st++) thr_v[(size_t)tid * tot_real + st] = my_v[st];
        }
        for (int st = 0; st < tot_real; st++) {
            if (done_r[st]) continue;
            double v = 0.0;
            for (int t = 0; t < active_t; t++) v += thr_v[(size_t)t * tot_real + st];
            double tol_v = 1e-12 * (v > 1.0 ? v : 1.0);
            if (fabs(v - cur_val_r[st]) <= tol_v || (it >= 4 && fabs(v - prev2_r[st]) <= tol_v)) done_r[st] = 1;
            prev2_r[st] = cur_val_r[st];
            cur_val_r[st] = v;
        }
    }

    int active_t_f = max_t;
    #pragma omp parallel num_threads(max_t) if ((size_t)nu * nv >= 65536)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        if (tid == 0) active_t_f = omp_get_num_threads();
        #endif
        double my_v[128];
        for (int st = 0; st < tot_real; st++) my_v[st] = 0.0;
        #pragma omp for schedule(static)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            const double *ai = &A_mat[(size_t)i * tot_real];
            double acc[128];
            for (int st = 0; st < tot_real; st++) acc[st] = 0.0;
            for (int j = 0; j < nv; j++) {
                double fv = row[j];
                const double *bj = &B_mat[(size_t)j * tot_real];
                #pragma omp simd
                for (int st = 0; st < tot_real; st++) acc[st] += fv * bj[st];
            }
            for (int st = 0; st < tot_real; st++) my_v[st] += ai[st] * acc[st];
        }
        for (int st = 0; st < tot_real; st++) thr_v[(size_t)tid * tot_real + st] = my_v[st];
    }
    for (int st = 0; st < tot_real; st++) {
        double ev = 0.0;
        for (int t = 0; t < active_t_f; t++) ev += thr_v[(size_t)t * tot_real + st];
        r_vals[st] = fabs(ev);
    }

    int best_r_idx = 0;
    for (int st = 1; st < tot_real; st++) if (r_vals[st] > r_vals[best_r_idx]) best_r_idx = st;
    *out_best_real = r_vals[best_r_idx];
    *out_best_r_idx = best_r_idx;
    for (int i = 0; i < nu; i++) out_ra[i] = A_mat[(size_t)i * tot_real + best_r_idx];
    for (int j = 0; j < nv; j++) out_rb[j] = B_mat[(size_t)j * tot_real + best_r_idx];
    free(A_mat); free(B_mat); free(r_vals); free(thr_v);

    int tot_cpx = n_cpx_seeds + n_rand_cpx + 1;
    double *AR = (double *)malloc((size_t)nu * tot_cpx * sizeof(double));
    double *AM = (double *)malloc((size_t)nu * tot_cpx * sizeof(double));
    double *BR = (double *)malloc((size_t)nv * tot_cpx * sizeof(double));
    double *BM = (double *)malloc((size_t)nv * tot_cpx * sizeof(double));
    double *c_vals = (double *)calloc((size_t)tot_cpx, sizeof(double));

    for (int st = 0; st < tot_cpx; st++) {
        if (st == 0) {
            for (int i = 0; i < nu; i++) { AR[(size_t)i * tot_cpx + st] = out_ra[i]; AM[(size_t)i * tot_cpx + st] = 0.0; }
        } else if (st <= n_cpx_seeds) {
            int s = st - 1;
            const double *sar = &cseed_ar[(size_t)s * nu];
            const double *sam = &cseed_am[(size_t)s * nu];
            for (int i = 0; i < nu; i++) {
                double m = hypot(sar[i], sam[i]);
                if (m > 1e-14) { AR[(size_t)i * tot_cpx + st] = sar[i] / m; AM[(size_t)i * tot_cpx + st] = sam[i] / m; }
                else { AR[(size_t)i * tot_cpx + st] = 1.0; AM[(size_t)i * tot_cpx + st] = 0.0; }
            }
        } else {
            int rid = st - 1 - n_cpx_seeds;
            uint64_t rng = 0x517CC1B727220A95ULL ^ ((uint64_t)(rid + 1) * 0x94D049BB133111EBULL);
            for (int i = 0; i < nu; i++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                double ang = 6.28318530717958647692 * ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0);
                AR[(size_t)i * tot_cpx + st] = cos(ang);
                AM[(size_t)i * tot_cpx + st] = sin(ang);
            }
        }
    }

    double *thr_cr = (double *)malloc((size_t)max_t * (size_t)tot_cpx * sizeof(double));
    double *thr_cm = (double *)malloc((size_t)max_t * (size_t)tot_cpx * sizeof(double));
    double cur_val_c[128] = {0};
    double prev2_c[128] = {0};
    int done_c[128] = {0};

    for (int it = 0; it < 18; it++) {
        int all_done = 1;
        for (int st = 0; st < tot_cpx; st++) if (!done_c[st]) { all_done = 0; break; }
        if (all_done) break;

        #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
        for (int j = 0; j < nv; j++) {
            const double *col = &FT[(size_t)j * nu];
            double sr[128], sm[128];
            for (int st = 0; st < tot_cpx; st++) { sr[st] = 0.0; sm[st] = 0.0; }
            for (int i = 0; i < nu; i++) {
                double fv = col[i];
                const double *ari = &AR[(size_t)i * tot_cpx];
                const double *ami = &AM[(size_t)i * tot_cpx];
                #pragma omp simd
                for (int st = 0; st < tot_cpx; st++) { sr[st] += fv * ari[st]; sm[st] += fv * ami[st]; }
            }
            double *brj = &BR[(size_t)j * tot_cpx];
            double *bmj = &BM[(size_t)j * tot_cpx];
            for (int st = 0; st < tot_cpx; st++) {
                if (!done_c[st]) {
                    double m = hypot(sr[st], sm[st]);
                    if (m > 1e-15) { brj[st] = sr[st] / m; bmj[st] = sm[st] / m; }
                    else { brj[st] = 1.0; bmj[st] = 0.0; }
                }
            }
        }

        int active_t = max_t;
        #pragma omp parallel num_threads(max_t) if ((size_t)nu * nv >= 65536)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            if (tid == 0) active_t = omp_get_num_threads();
            #endif
            double my_v[128];
            for (int st = 0; st < tot_cpx; st++) my_v[st] = 0.0;
            #pragma omp for schedule(static)
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv];
                double sr[128], sm[128];
                for (int st = 0; st < tot_cpx; st++) { sr[st] = 0.0; sm[st] = 0.0; }
                for (int j = 0; j < nv; j++) {
                    double fv = row[j];
                    const double *brj = &BR[(size_t)j * tot_cpx];
                    const double *bmj = &BM[(size_t)j * tot_cpx];
                    #pragma omp simd
                    for (int st = 0; st < tot_cpx; st++) { sr[st] += fv * brj[st]; sm[st] += fv * bmj[st]; }
                }
                double *ari = &AR[(size_t)i * tot_cpx];
                double *ami = &AM[(size_t)i * tot_cpx];
                for (int st = 0; st < tot_cpx; st++) {
                    if (!done_c[st]) {
                        double m = hypot(sr[st], sm[st]);
                        if (m > 1e-15) { ari[st] = sr[st] / m; ami[st] = sm[st] / m; my_v[st] += m; }
                        else { ari[st] = 1.0; ami[st] = 0.0; }
                    }
                }
            }
            for (int st = 0; st < tot_cpx; st++) thr_cr[(size_t)tid * tot_cpx + st] = my_v[st];
        }
        for (int st = 0; st < tot_cpx; st++) {
            if (done_c[st]) continue;
            double v = 0.0;
            for (int t = 0; t < active_t; t++) v += thr_cr[(size_t)t * tot_cpx + st];
            double tol_v = 1e-12 * (v > 1.0 ? v : 1.0);
            if (fabs(v - cur_val_c[st]) <= tol_v || (it >= 4 && fabs(v - prev2_c[st]) <= tol_v)) done_c[st] = 1;
            prev2_c[st] = cur_val_c[st];
            cur_val_c[st] = v;
        }
    }

    int active_tc = max_t;
    #pragma omp parallel num_threads(max_t) if ((size_t)nu * nv >= 65536)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        if (tid == 0) active_tc = omp_get_num_threads();
        #endif
        double mr[128], mm[128];
        for (int st = 0; st < tot_cpx; st++) { mr[st] = 0.0; mm[st] = 0.0; }
        #pragma omp for schedule(static)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            const double *ari = &AR[(size_t)i * tot_cpx];
            const double *ami = &AM[(size_t)i * tot_cpx];
            double sr[128], sm[128];
            for (int st = 0; st < tot_cpx; st++) { sr[st] = 0.0; sm[st] = 0.0; }
            for (int j = 0; j < nv; j++) {
                double fv = row[j];
                const double *brj = &BR[(size_t)j * tot_cpx];
                const double *bmj = &BM[(size_t)j * tot_cpx];
                #pragma omp simd
                for (int st = 0; st < tot_cpx; st++) { sr[st] += fv * brj[st]; sm[st] += fv * bmj[st]; }
            }
            for (int st = 0; st < tot_cpx; st++) {
                mr[st] += ari[st] * sr[st] + ami[st] * sm[st];
                mm[st] += ari[st] * sm[st] - ami[st] * sr[st];
            }
        }
        for (int st = 0; st < tot_cpx; st++) {
            thr_cr[(size_t)tid * tot_cpx + st] = mr[st];
            thr_cm[(size_t)tid * tot_cpx + st] = mm[st];
        }
    }
    for (int st = 0; st < tot_cpx; st++) {
        double vr = 0.0, vm = 0.0;
        for (int t = 0; t < active_tc; t++) {
            vr += thr_cr[(size_t)t * tot_cpx + st];
            vm += thr_cm[(size_t)t * tot_cpx + st];
        }
        c_vals[st] = hypot(vr, vm);
    }

    int best_c_idx = 0;
    for (int st = 1; st < tot_cpx; st++) if (c_vals[st] > c_vals[best_c_idx]) best_c_idx = st;
    *out_best_cpx = c_vals[best_c_idx];
    *out_best_c_idx = best_c_idx;
    for (int i = 0; i < nu; i++) { out_car[i] = AR[(size_t)i * tot_cpx + best_c_idx]; out_cam[i] = AM[(size_t)i * tot_cpx + best_c_idx]; }
    for (int j = 0; j < nv; j++) { out_cbr[j] = BR[(size_t)j * tot_cpx + best_c_idx]; out_cbm[j] = BM[(size_t)j * tot_cpx + best_c_idx]; }

    free(c_vals); free(AR); free(AM); free(BR); free(BM); free(thr_cr); free(thr_cm);
    free(FT);
}

/* ======================================================================= */
/* Part 3: Integer Z Sieve (<=17M), W=6 Ramanujan, Radix-2 FFT, QVE/RMT    */
/* ======================================================================= */

static inline int64_t gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) { int64_t r = a % b; a = b; b = r; }
    return a;
}

static inline int gcd_int_c(int a, int b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) { int r = a % b; a = b; b = r; }
    return a;
}

void build_z_sieve_c(int64_t max_n, int8_t *is_prime, int8_t *mu, double *lam, int32_t *phi_out, int64_t phi_lim) {
    if (max_n < 1) return;
    memset(is_prime, 1, (size_t)(max_n + 1));
    memset(mu, 1, (size_t)(max_n + 1));
    memset(lam, 0, (size_t)(max_n + 1) * sizeof(double));
    if (phi_out) {
        int64_t plim = (phi_lim < max_n) ? phi_lim : max_n;
        for (int64_t i = 0; i <= plim; i++) phi_out[i] = (int32_t)i;
    }
    is_prime[0] = 0; is_prime[1] = 0;
    mu[0] = 0; mu[1] = 1;
    for (int64_t p = 2; p <= max_n; p++) {
        if (!is_prime[p]) continue;
        double lp = log((double)p);
        for (int64_t m = p; m <= max_n; m += p) {
            if (m > p) is_prime[m] = 0;
            mu[m] = (int8_t)(-mu[m]);
        }
        if (phi_out && p <= phi_lim) {
            int64_t plim = (phi_lim < max_n) ? phi_lim : max_n;
            for (int64_t m = p; m <= plim; m += p) phi_out[m] -= phi_out[m] / (int32_t)p;
        }
        int64_t p2 = p * p;
        if (p2 <= max_n) {
            for (int64_t m = p2; m <= max_n; m += p2) mu[m] = 0;
        }
        for (int64_t pk = p; pk <= max_n; ) {
            lam[pk] = lp;
            if (pk > max_n / p) break;
            pk *= p;
        }
    }
}

int verify_linear_spf_sieve_c(
    int64_t max_n, const int8_t *is_prime_ref, const int8_t *mu_ref, const double *lam_ref
) {
    int32_t *spf = (int32_t *)calloc((size_t)(max_n + 1), sizeof(int32_t));
    int8_t *mu2 = (int8_t *)malloc((size_t)(max_n + 1));
    int32_t *primes = (int32_t *)malloc((size_t)(max_n / 10 + 4096) * sizeof(int32_t));
    int n_p = 0;
    mu2[0] = 0; mu2[1] = 1;
    for (int64_t i = 2; i <= max_n; i++) {
        if (spf[i] == 0) {
            spf[i] = (int32_t)i;
            mu2[i] = -1;
            primes[n_p++] = (int32_t)i;
        }
        for (int j = 0; j < n_p; j++) {
            int32_t p = primes[j];
            if (p > spf[i] || i * (int64_t)p > max_n) break;
            int64_t m = i * (int64_t)p;
            spf[m] = p;
            mu2[m] = (p == spf[i]) ? 0 : (int8_t)(-mu2[i]);
        }
    }
    int mism = 0;
    for (int64_t i = 0; i <= max_n; i++) {
        int8_t ip = (i >= 2 && spf[i] == (int32_t)i) ? 1 : 0;
        if (ip != is_prime_ref[i] || mu2[i] != mu_ref[i]) mism++;
        double l_exp = 0.0;
        if (i >= 2) {
            int32_t p = spf[i];
            int64_t t = i;
            while (t % p == 0) t /= p;
            if (t == 1) l_exp = log((double)p);
        }
        if (fabs(l_exp - lam_ref[i]) > 1e-12) mism++;
    }
    free(spf); free(mu2); free(primes);
    return mism;
}

int verify_dirichlet_identities_c(int n_lim, const int8_t *mu, const double *lam, double *out_max_lam_err) {
    int32_t *smu = (int32_t *)calloc((size_t)(n_lim + 1), sizeof(int32_t));
    double *slam = (double *)calloc((size_t)(n_lim + 1), sizeof(double));
    for (int d = 1; d <= n_lim; d++) {
        int8_t md = mu[d];
        double ld = lam[d];
        for (int m = d; m <= n_lim; m += d) { smu[m] += md; slam[m] += ld; }
    }
    int mism = 0;
    double max_err = 0.0;
    for (int n = 1; n <= n_lim; n++) {
        if (smu[n] != ((n == 1) ? 1 : 0)) mism++;
        double err = fabs(slam[n] - log((double)n));
        if (err > max_err) max_err = err;
        if (err > 1e-10) mism++;
    }
    *out_max_lam_err = max_err;
    free(smu); free(slam);
    return mism;
}

double verify_w_farey_major_c(
    int W, int Q0, int n_checks, const int64_t *test_ns, const int8_t *mu_z, const int32_t *phi_z
) {
    const long double TWO_PI = 6.28318530717958647692528676655900577L;
    int qw_list[64], n_qw = 0;
    for (int d = 1; d <= W; d++) if ((W % d) == 0 && mu_z[d] != 0) qw_list[n_qw++] = d;
    int qp_list[256], n_qp = 0;
    for (int q = 1; q <= Q0; q++) if (mu_z[q] != 0 && gcd_int_c(q, W) == 1) qp_list[n_qp++] = q;
    double norm_W = (double)phi_z[W] / (double)W;

    double max_err = 0.0;
    #pragma omp parallel for reduction(max:max_err) schedule(dynamic, 1)
    for (int idx = 0; idx < n_checks; idx++) {
        int64_t n = test_ns[idx];
        long double closed = 0.0L;
        for (int k = 0; k < n_qp; k++) {
            int q = qp_list[k];
            int d = gcd_int_c(q, (int)(n % (int64_t)q));
            closed += (long double)mu_z[d] / (long double)phi_z[q / d];
        }
        long double re_sum = 0.0L, im_sum = 0.0L;
        for (int k = 0; k < n_qp; k++) {
            int qp = qp_list[k];
            for (int w = 0; w < n_qw; w++) {
                int qw = qw_list[w];
                int q = qw * qp;
                long double wt = (long double)norm_W * (long double)(mu_z[qw] * mu_z[qp]) / (long double)(phi_z[qw] * phi_z[qp]);
                long double cqr = 0.0L, cqm = 0.0L;
                for (int a = 1; a <= q; a++) {
                    if (gcd_int_c(a, q) == 1) {
                        long double ang = TWO_PI * (long double)(((int64_t)a * (n % (int64_t)q)) % (int64_t)q) / (long double)q;
                        cqr += cosl(ang); cqm += sinl(ang);
                    }
                }
                re_sum += wt * cqr; im_sum += wt * cqm;
            }
        }
        double err = (double)hypotl(re_sum - closed, im_sum);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

double verify_w_periodic_dft_c(int W, int Q0, int r_mod_W, const int8_t *mu_z, const int32_t *phi_z) {
    const long double TWO_PI = 6.28318530717958647692528676655900577L;
    int P = 1;
    int qp_list[64], n_qp = 0;
    for (int q = 1; q <= Q0; q++) {
        if (mu_z[q] != 0 && gcd_int_c(q, W) == 1) {
            qp_list[n_qp++] = q;
            P = (P / gcd_int_c(P, q)) * q;
        }
    }
    double max_err = 0.0;
    int n_chk = (P < 600) ? P : 600;
    for (int m = 0; m < n_chk; m++) {
        int64_t n1 = (int64_t)W * (int64_t)m + (int64_t)r_mod_W;
        int64_t n2 = (int64_t)W * (int64_t)(m + P) + (int64_t)r_mod_W;
        long double c1 = 0.0L, c2 = 0.0L, f1 = 0.0L;
        for (int k = 0; k < n_qp; k++) {
            int q = qp_list[k];
            int d1 = gcd_int_c(q, (int)(n1 % (int64_t)q));
            int d2 = gcd_int_c(q, (int)(n2 % (int64_t)q));
            c1 += (long double)mu_z[d1] / (long double)phi_z[q / d1];
            c2 += (long double)mu_z[d2] / (long double)phi_z[q / d2];
            long double wt = (long double)mu_z[q] / (long double)phi_z[q];
            for (int a = 1; a <= q; a++) {
                if (gcd_int_c(a, q) == 1) {
                    long double ang = TWO_PI * (long double)(((int64_t)a * (n1 % (int64_t)q)) % (int64_t)q) / (long double)q;
                    f1 += wt * cosl(ang);
                }
            }
        }
        double e1 = (double)fabsl(f1 - c1), e2 = (double)fabsl(c2 - c1);
        if (e1 > max_err) max_err = e1;
        if (e2 > max_err) max_err = e2;
    }
    return max_err;
}

void fft_r2_c(int L, double *re, double *im, int sign) {
    if (L <= 1) return;
    if (L >= 65536) {
        static uint16_t rev16[65536];
        static int rev16_init = 0;
        if (!rev16_init) {
            for (int i = 0; i < 65536; i++) {
                uint32_t x = (uint32_t)i;
                x = ((x & 0x5555U) << 1) | ((x & 0xAAAAU) >> 1);
                x = ((x & 0x3333U) << 2) | ((x & 0xCCCCU) >> 2);
                x = ((x & 0x0F0FU) << 4) | ((x & 0xF0F0U) >> 4);
                rev16[i] = (uint16_t)(((x & 0x00FFU) << 8) | (x >> 8));
            }
            rev16_init = 1;
        }
        int logL = 0;
        for (int t = L; t > 1; t >>= 1) logL++;
        int sh_lo = logL - 16;
        int sh_hi = 32 - logL;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L; i++) {
            uint32_t lo = (uint32_t)rev16[i & 0xFFFF];
            uint32_t hi = (uint32_t)rev16[(uint32_t)i >> 16];
            int j = (int)((lo << sh_lo) | (hi >> sh_hi));
            if (i < j) {
                double tr = re[i], ti = im[i];
                re[i] = re[j]; im[i] = im[j];
                re[j] = tr; im[j] = ti;
            }
        }
    } else {
        int j = 0;
        for (int i = 1; i < L; i++) {
            int bit = L >> 1;
            while (j & bit) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j) {
                double tr = re[i], ti = im[i];
                re[i] = re[j]; im[i] = im[j];
                re[j] = tr; im[j] = ti;
            }
        }
    }
    int s_idx = (sign >= 0) ? 0 : 1;
    static int s_tw_L[2] = {0, 0};
    static double *s_tw_r[2] = {NULL, NULL};
    static double *s_tw_i[2] = {NULL, NULL};
    int half_L = L >> 1;
    if (s_tw_L[s_idx] != L) {
        free(s_tw_r[s_idx]);
        free(s_tw_i[s_idx]);
        s_tw_r[s_idx] = (double *)malloc(sizeof(double) * (size_t)half_L);
        s_tw_i[s_idx] = (double *)malloc(sizeof(double) * (size_t)half_L);
        const long double PI_L = 3.141592653589793238462643383279502884L;
        long double ang_sign = (sign >= 0) ? 1.0L : -1.0L;
        long double base_ang = ang_sign * 2.0L * PI_L / (long double)L;
        if (half_L >= 512) {
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < half_L; k++) {
                long double a = base_ang * (long double)k;
                s_tw_r[s_idx][k] = (double)cosl(a);
                s_tw_i[s_idx][k] = (double)sinl(a);
            }
        } else {
            for (int k = 0; k < half_L; k++) {
                long double a = base_ang * (long double)k;
                s_tw_r[s_idx][k] = (double)cosl(a);
                s_tw_i[s_idx][k] = (double)sinl(a);
            }
        }
        s_tw_L[s_idx] = L;
    }
    const double *tw_r = s_tw_r[s_idx];
    const double *tw_i = s_tw_i[s_idx];
    if (L >= 4096) {
        int b_len = (L >= 2048) ? 2048 : L;
        int logL = 0, logB = 0;
        for (int t = L; t > 1; t >>= 1) logL++;
        for (int t = b_len; t > 1; t >>= 1) logB++;
        if (((logL - logB) & 1) && b_len < L) b_len <<= 1;

        #pragma omp parallel for schedule(static) if (L >= 65536)
        for (int blk = 0; blk < L; blk += b_len) {
            for (int len = 2; len <= b_len; len <<= 1) {
                int half = len >> 1;
                int stride = L / len;
                for (int base = blk; base < blk + b_len; base += len) {
                    for (int k = 0; k < half; k++) {
                        int i0 = base + k, i1 = i0 + half;
                        int tk = k * stride;
                        double wr = tw_r[tk], wi = tw_i[tk];
                        double ur = re[i0], ui = im[i0];
                        double vr = re[i1] * wr - im[i1] * wi;
                        double vi = re[i1] * wi + im[i1] * wr;
                        re[i0] = ur + vr; im[i0] = ui + vi;
                        re[i1] = ur - vr; im[i1] = ui - vi;
                    }
                }
            }
        }
        int qtr_L = L >> 2;
        for (int len4 = b_len << 2; len4 <= L; len4 <<= 2) {
            int q = len4 >> 2;
            int stride4 = L / len4;
            int stride2 = stride4 << 1;
            int qmask = q - 1;
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < qtr_L; t++) {
                int k = t & qmask;
                int base = (t - k) << 2;
                int i0 = base + k, i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
                int tk2 = k * stride2;
                double w2r = tw_r[tk2], w2i = tw_i[tk2];
                double x0r = re[i0], x0i = im[i0], x1r = re[i1], x1i = im[i1];
                double x2r = re[i2], x2i = im[i2], x3r = re[i3], x3i = im[i3];
                double v1r = x1r * w2r - x1i * w2i, v1i = x1r * w2i + x1i * w2r;
                double v3r = x3r * w2r - x3i * w2i, v3i = x3r * w2i + x3i * w2r;
                double t0r = x0r + v1r, t0i = x0i + v1i;
                double t1r = x0r - v1r, t1i = x0i - v1i;
                double t2r = x2r + v3r, t2i = x2i + v3i;
                double t3r = x2r - v3r, t3i = x2i - v3i;

                int tk1 = k * stride4;
                int tk1q = (k + q) * stride4;
                double w1r = tw_r[tk1], w1i = tw_i[tk1];
                double wqr = tw_r[tk1q], wqi = tw_i[tk1q];
                double u2r = t2r * w1r - t2i * w1i, u2i = t2r * w1i + t2i * w1r;
                double u3r = t3r * wqr - t3i * wqi, u3i = t3r * wqi + t3i * wqr;
                re[i0] = t0r + u2r; im[i0] = t0i + u2i;
                re[i2] = t0r - u2r; im[i2] = t0i - u2i;
                re[i1] = t1r + u3r; im[i1] = t1i + u3i;
                re[i3] = t1r - u3r; im[i3] = t1i - u3i;
            }
        }
    } else {
        for (int len = 2; len <= L; len <<= 1) {
            int half = len >> 1;
            int stride = L / len;
            for (int base = 0; base < L; base += len) {
                for (int k = 0; k < half; k++) {
                    int i0 = base + k, i1 = i0 + half;
                    int tk = k * stride;
                    double wr = tw_r[tk], wi = tw_i[tk];
                    double ur = re[i0], ui = im[i0];
                    double vr = re[i1] * wr - im[i1] * wi;
                    double vi = re[i1] * wi + im[i1] * wr;
                    re[i0] = ur + vr; im[i0] = ui + vi;
                    re[i1] = ur - vr; im[i1] = ui - vi;
                }
            }
        }
    }
}

int build_major_mask_c(int L, int64_t N, int Q0, double B0, uint8_t *is_maj) {
    memset(is_maj, 0, (size_t)L);
    if (Q0 <= 0) return 0;
    int overlaps = 0;
    for (int q = 1; q <= Q0; q++) {
        double half_w = (B0 / ((double)q * (double)N)) * (double)L;
        if (q == 1) {
            int rad = (int)floor(half_w + 1e-12);
            if (rad >= L / 2) rad = L / 2 - 1;
            is_maj[0] = 1;
            for (int d = 1; d <= rad; d++) { is_maj[d] = 1; is_maj[L - d] = 1; }
            continue;
        }
        for (int a = 1; a < q; a++) {
            if (gcd64(a, q) != 1) continue;
            double center = ((double)a / (double)q) * (double)L;
            int klo = (int)ceil(center - half_w - 1e-12);
            int khi = (int)floor(center + half_w + 1e-12);
            if (klo < 0) klo = 0;
            if (khi >= L) khi = L - 1;
            for (int k = klo; k <= khi; k++) {
                if (is_maj[k]) overlaps++;
                is_maj[k] = 1;
            }
        }
    }
    return overlaps;
}

void dft_major_minor_split_c(
    int L, int N, const double *f_in, const uint8_t *is_maj,
    double *out_maj, double *out_min, double *out_planch_err, double *out_max_im
) {
    double *re = (double *)calloc((size_t)L, sizeof(double));
    double *im = (double *)calloc((size_t)L, sizeof(double));
    double l2_phys = 0.0;
    for (int y = 0; y < N; y++) { re[y] = f_in[y]; l2_phys += f_in[y] * f_in[y]; }
    fft_r2_c(L, re, im, 1);

    double l2_freq = 0.0;
    double *mre = (double *)calloc((size_t)L, sizeof(double));
    double *mim = (double *)calloc((size_t)L, sizeof(double));
    #pragma omp parallel for reduction(+:l2_freq) schedule(static) if (L >= 65536)
    for (int k = 0; k < L; k++) {
        double p2 = re[k] * re[k] + im[k] * im[k];
        l2_freq += p2;
        if (is_maj[k]) {
            mre[k] = re[k]; mim[k] = im[k];
            re[k] = 0.0; im[k] = 0.0;
        }
    }
    l2_freq /= (double)L;
    *out_planch_err = fabs(l2_phys - l2_freq) / (l2_phys > 1.0 ? l2_phys : 1.0);

    fft_r2_c(L, mre, mim, -1);
    fft_r2_c(L, re, im, -1);
    double inv_L = 1.0 / (double)L;
    double mx_im = 0.0;
    for (int y = 0; y < L; y++) {
        double im1 = fabs(mim[y]) * inv_L;
        double im2 = fabs(im[y]) * inv_L;
        if (im1 > mx_im) mx_im = im1;
        if (im2 > mx_im) mx_im = im2;
    }
    *out_max_im = mx_im;
    for (int y = 0; y < N; y++) {
        out_maj[y] = mre[y] * inv_L;
        out_min[y] = re[y] * inv_L;
    }
    free(re); free(im); free(mre); free(mim);
}

void fft_r2_forward_cached_c(
    int L, int N, const double *f_in, double *out_re, double *out_im, double *out_planch_err
) {
    memset(out_re, 0, (size_t)L * sizeof(double));
    memset(out_im, 0, (size_t)L * sizeof(double));
    double l2_phys = 0.0;
    for (int y = 0; y < N; y++) { out_re[y] = f_in[y]; l2_phys += f_in[y] * f_in[y]; }
    fft_r2_c(L, out_re, out_im, 1);
    double l2_freq = 0.0;
    #pragma omp parallel for reduction(+:l2_freq) schedule(static) if (L >= 65536)
    for (int k = 0; k < L; k++) l2_freq += out_re[k] * out_re[k] + out_im[k] * out_im[k];
    l2_freq /= (double)L;
    *out_planch_err = fabs(l2_phys - l2_freq) / (l2_phys > 1.0 ? l2_phys : 1.0);
}

void dft_minor_from_spec_c(
    int L, int N, const double *spec_re, const double *spec_im, const uint8_t *is_maj,
    double *out_min, double *out_max_im
) {
    double *re = (double *)malloc((size_t)L * sizeof(double));
    double *im = (double *)malloc((size_t)L * sizeof(double));
    #pragma omp parallel for schedule(static) if (L >= 65536)
    for (int k = 0; k < L; k++) {
        if (is_maj[k]) { re[k] = 0.0; im[k] = 0.0; }
        else { re[k] = spec_re[k]; im[k] = spec_im[k]; }
    }
    fft_r2_c(L, re, im, -1);
    double inv_L = 1.0 / (double)L;
    double mx_im = 0.0;
    #pragma omp parallel for reduction(max:mx_im) schedule(static) if (L >= 65536)
    for (int y = 0; y < L; y++) {
        double im2 = fabs(im[y]) * inv_L;
        if (im2 > mx_im) mx_im = im2;
    }
    *out_max_im = mx_im;
    #pragma omp parallel for schedule(static) if (N >= 65536)
    for (int y = 0; y < N; y++) out_min[y] = re[y] * inv_L;
    free(re); free(im);
}

void build_z_goldbach_indexed_mat_c(
    int nu, const int *u_coords, int nv, const int *v_coords, int64_t N,
    const double *val_arr, const double *wu_vec, const double *wv_vec, double *out_mat
) {
    #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)u_coords[i];
        double wu = wu_vec[i];
        double *row = &out_mat[(size_t)i * nv];
        for (int j = 0; j < nv; j++) {
            int64_t v = (int64_t)v_coords[j];
            int64_t y = N - u * v;
            row[j] = (y >= 1 && y < N) ? (wu * wv_vec[j] * val_arr[y]) : 0.0;
        }
    }
}

/* Build W=6 conditioned matrix on coprime-to-6 coords: (phi(6)/6)*Lambda(N-uv) - M_{major, W=6}^Z(q'<=Q0) */
void build_w6_goldbach_indexed_mat_c(
    int nu, const int *u_coords, int nv, const int *v_coords, int64_t N, int Q0,
    const double *lam_z, const int8_t *mu_z, const int32_t *phi_z,
    const double *wu_vec, const double *wv_vec,
    double *out_mat, double *out_sub_err
) {
    int q_list[256], n_q = 0;
    if (Q0 >= 1) {
        for (int q = 1; q <= Q0; q++) {
            if (mu_z[q] != 0 && gcd_int_c(q, 6) == 1) q_list[n_q++] = q;
        }
    }
    const double norm_W = 1.0 / 3.0;
    double max_sub = 0.0;

    #pragma omp parallel for schedule(dynamic, 4) reduction(max:max_sub) if ((size_t)nu * nv >= 16384)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)u_coords[i];
        double wu = wu_vec[i];
        double *row = &out_mat[(size_t)i * nv];
        for (int j = 0; j < nv; j++) {
            int64_t v = (int64_t)v_coords[j];
            int64_t y = N - u * v;
            double val = 0.0;
            if (y >= 1 && y < N) {
                double raw_l = norm_W * lam_z[y];
                double maj = 0.0;
                for (int k = 0; k < n_q; k++) {
                    int q = q_list[k];
                    int d = gcd_int_c(q, (int)(y % (int64_t)q));
                    maj += (double)mu_z[d] / (double)phi_z[q / d];
                }
                val = raw_l - maj;
                if (((i + j) & 63) == 0) {
                    double e = fabs((val + maj) - raw_l);
                    if (e > max_sub) max_sub = e;
                }
            }
            row[j] = wu * wv_vec[j] * val;
        }
    }
    if (out_sub_err) *out_sub_err = max_sub;
}

static int qve_test_point_c(
    int nu, int nv, const float *V, const float *VT, double mid,
    double *g, double *h
) {
    double prev_sum = 0.0;
    int max_t = 1;
    #ifdef _OPENMP
    max_t = omp_get_max_threads();
    if (max_t > 64) max_t = 64;
    #endif
    volatile int state = 0;
    double thr_sum[64];
    int thr_bad[64];
    #pragma omp parallel num_threads(max_t) if ((size_t)nu * nv >= 131072)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        for (int it = 0; it < 320; it++) {
            if (state != 0) break;
            int bad_ij = 0;
            #pragma omp for schedule(static) nowait
            for (int i = 0; i < nu; i++) {
                const float *vi = &V[(size_t)i * nv];
                double acc = 0.0;
                #pragma omp simd reduction(+:acc)
                for (int j = 0; j < nv; j++) acc += (double)vi[j] * h[j];
                double denom = mid - acc;
                if (denom <= 1e-12) { bad_ij = 1; g[i] = 0.0; }
                else g[i] = 1.0 / denom;
            }
            #pragma omp barrier

            double my_sum = 0.0;
            #pragma omp for schedule(static) nowait
            for (int j = 0; j < nv; j++) {
                const float *vtj = &VT[(size_t)j * nu];
                double acc = 0.0;
                #pragma omp simd reduction(+:acc)
                for (int i = 0; i < nu; i++) acc += (double)vtj[i] * g[i];
                double denom = mid - acc;
                if (denom <= 1e-12) bad_ij = 1;
                else {
                    double hv = 1.0 / denom;
                    h[j] = hv;
                    my_sum += hv;
                }
            }
            thr_bad[tid] = bad_ij;
            thr_sum[tid] = my_sum;
            #pragma omp barrier
            #pragma omp single
            {
                int nt = 1;
                #ifdef _OPENMP
                nt = omp_get_num_threads();
                #endif
                int any_b = 0;
                double cur_sum = 0.0;
                for (int t = 0; t < nt; t++) {
                    if (thr_bad[t]) any_b = 1;
                    cur_sum += thr_sum[t];
                }
                if (any_b) {
                    state = 1;
                } else if (it >= 1 && fabs(cur_sum - prev_sum) <= 8e-6 * (cur_sum > 1.0 ? cur_sum : 1.0)) {
                    state = 2;
                } else {
                    prev_sum = cur_sum;
                }
            }
        }
    }
    return (state == 2) ? 1 : 0;
}

double analytic_qve_mat_c(int nu, int nv, const double *F_mat) {
    size_t sz = (size_t)nu * (size_t)nv;
    double *col_sums = (double *)calloc((size_t)nv, sizeof(double));
    double tr2 = 0.0, max_r = 0.0;
    #pragma omp parallel if (sz >= 65536)
    {
        double *lcs = (double *)calloc((size_t)nv, sizeof(double));
        double ltr = 0.0, lmr = 0.0;
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < nu; i++) {
            const double *fi = &F_mat[(size_t)i * nv];
            double rs = 0.0;
            for (int j = 0; j < nv; j++) {
                double f = fi[j];
                double v2 = f * f;
                rs += v2;
                lcs[j] += v2;
            }
            ltr += rs;
            if (rs > lmr) lmr = rs;
        }
        #pragma omp critical
        {
            tr2 += ltr;
            if (lmr > max_r) max_r = lmr;
            for (int j = 0; j < nv; j++) col_sums[j] += lcs[j];
        }
        free(lcs);
    }
    if (tr2 <= 1e-18 || max_r <= 1e-18) { free(col_sums); return 0.0; }
    double max_c = 0.0;
    for (int j = 0; j < nv; j++) if (col_sums[j] > max_c) max_c = col_sums[j];
    free(col_sums);

    double scale = sqrt(max_r);
    double inv_s2 = 1.0 / max_r;
    float *V = (float *)malloc(sz * sizeof(float));
    float *VT = (float *)malloc(sz * sizeof(float));
    #pragma omp parallel for schedule(static) if (sz >= 65536)
    for (int i = 0; i < nu; i++) {
        for (int j = 0; j < nv; j++) {
            double f = F_mat[(size_t)i * nv + j];
            float vf = (float)(f * f * inv_s2);
            V[(size_t)i * nv + j] = vf;
            VT[(size_t)j * nu + i] = vf;
        }
    }

    double lo = 0.5 * sqrt((tr2 * inv_s2) / (double)(nu > nv ? nu : nv));
    double hi = 1.0 + sqrt(max_c * inv_s2) + 1e-3;
    double *g = (double *)malloc((size_t)nu * sizeof(double));
    double *h_try = (double *)malloc((size_t)nv * sizeof(double));
    double *h_best = (double *)calloc((size_t)nv, sizeof(double));
    for (int step = 0; step < 16; step++) {
        if (hi - lo <= 1e-4 * hi) break;
        double mid = 0.5 * (lo + hi);
        memcpy(h_try, h_best, (size_t)nv * sizeof(double));
        if (qve_test_point_c(nu, nv, V, VT, mid, g, h_try)) {
            hi = mid;
            memcpy(h_best, h_try, (size_t)nv * sizeof(double));
        } else {
            lo = mid;
        }
    }
    free(V); free(VT); free(g); free(h_try); free(h_best);
    return hi * scale;
}

static double sv1_block_lanczos_F_c(int nu, int nv, const double *F_mat, uint64_t seed) {
    const int B = 4;
    const int K_steps = 32;
    const int M = B * K_steps;
    double *Q = (double *)calloc((size_t)nu * M, sizeof(double));
    double *U = (double *)calloc((size_t)nv * B, sizeof(double));
    double *W = (double *)calloc((size_t)nu * B, sizeof(double));
    double *H = (double *)calloc((size_t)M * M, sizeof(double));

    uint64_t rng = seed;
    for (int i = 0; i < nu; i++) {
        for (int b = 0; b < B; b++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            Q[(size_t)i * M + b] = ((double)((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
        }
    }
    for (int b = 0; b < B; b++) {
        for (int pass = 0; pass < 2; pass++) {
            for (int p = 0; p < b; p++) {
                double dot = 0.0;
                for (int i = 0; i < nu; i++) dot += Q[(size_t)i * M + b] * Q[(size_t)i * M + p];
                for (int i = 0; i < nu; i++) Q[(size_t)i * M + b] -= dot * Q[(size_t)i * M + p];
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < nu; i++) nrm += Q[(size_t)i * M + b] * Q[(size_t)i * M + b];
        nrm = sqrt(nrm > 1e-30 ? nrm : 1.0);
        for (int i = 0; i < nu; i++) Q[(size_t)i * M + b] /= nrm;
    }

    int max_t = 1;
    #ifdef _OPENMP
    max_t = omp_get_max_threads();
    if (max_t > 64) max_t = 64;
    #endif
    double *thr_U = (double *)malloc((size_t)max_t * (size_t)nv * B * sizeof(double));
    double *thr_C = (double *)malloc((size_t)max_t * (size_t)M * B * sizeof(double));
    double *C_sum = (double *)malloc((size_t)M * B * sizeof(double));

    for (int step = 0; step < K_steps; step++) {
        int col0 = step * B;
        int active_t = max_t;
        memset(thr_U, 0, (size_t)max_t * (size_t)nv * B * sizeof(double));
        #pragma omp parallel num_threads(max_t)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            if (tid == 0) active_t = omp_get_num_threads();
            #endif
            double *myU = &thr_U[(size_t)tid * nv * B];
            #pragma omp for schedule(static)
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv];
                const double *qi = &Q[(size_t)i * M + col0];
                double q0 = qi[0], q1 = qi[1], q2 = qi[2], q3 = qi[3];
                #pragma omp simd
                for (int j = 0; j < nv; j++) {
                    double fv = row[j];
                    myU[(size_t)j * B + 0] += fv * q0;
                    myU[(size_t)j * B + 1] += fv * q1;
                    myU[(size_t)j * B + 2] += fv * q2;
                    myU[(size_t)j * B + 3] += fv * q3;
                }
            }
        }
        memset(U, 0, (size_t)nv * B * sizeof(double));
        for (int t = 0; t < active_t; t++) {
            const double *src = &thr_U[(size_t)t * nv * B];
            for (size_t idx = 0; idx < (size_t)nv * B; idx++) U[idx] += src[idx];
        }

        #pragma omp parallel for schedule(static) num_threads(max_t)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = 0; j < nv; j++) {
                double fv = row[j];
                const double *uj = &U[(size_t)j * B];
                s0 += fv * uj[0]; s1 += fv * uj[1]; s2 += fv * uj[2]; s3 += fv * uj[3];
            }
            W[(size_t)i * B + 0] = s0; W[(size_t)i * B + 1] = s1;
            W[(size_t)i * B + 2] = s2; W[(size_t)i * B + 3] = s3;
        }

        int cur_dim = col0 + B;
        for (int pass = 0; pass < 2; pass++) {
            int active_tc = max_t;
            memset(thr_C, 0, (size_t)max_t * (size_t)cur_dim * B * sizeof(double));
            #pragma omp parallel num_threads(max_t)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                if (tid == 0) active_tc = omp_get_num_threads();
                #endif
                double *myC = &thr_C[(size_t)tid * cur_dim * B];
                #pragma omp for schedule(static)
                for (int i = 0; i < nu; i++) {
                    const double *qi = &Q[(size_t)i * M];
                    const double *wi = &W[(size_t)i * B];
                    double w0 = wi[0], w1 = wi[1], w2 = wi[2], w3 = wi[3];
                    for (int c = 0; c < cur_dim; c++) {
                        double qv = qi[c];
                        myC[(size_t)c * B + 0] += qv * w0;
                        myC[(size_t)c * B + 1] += qv * w1;
                        myC[(size_t)c * B + 2] += qv * w2;
                        myC[(size_t)c * B + 3] += qv * w3;
                    }
                }
            }
            memset(C_sum, 0, (size_t)cur_dim * B * sizeof(double));
            for (int t = 0; t < active_tc; t++) {
                const double *src = &thr_C[(size_t)t * cur_dim * B];
                for (int idx = 0; idx < cur_dim * B; idx++) C_sum[idx] += src[idx];
            }
            if (pass == 0) {
                for (int c = 0; c < cur_dim; c++)
                    for (int b = 0; b < B; b++) {
                        H[(size_t)c * M + col0 + b] = C_sum[(size_t)c * B + b];
                        H[(size_t)(col0 + b) * M + c] = C_sum[(size_t)c * B + b];
                    }
            }
            #pragma omp parallel for schedule(static) num_threads(max_t)
            for (int i = 0; i < nu; i++) {
                const double *qi = &Q[(size_t)i * M];
                double *wi = &W[(size_t)i * B];
                double s0 = wi[0], s1 = wi[1], s2 = wi[2], s3 = wi[3];
                for (int c = 0; c < cur_dim; c++) {
                    double qv = qi[c];
                    s0 -= qv * C_sum[(size_t)c * B + 0];
                    s1 -= qv * C_sum[(size_t)c * B + 1];
                    s2 -= qv * C_sum[(size_t)c * B + 2];
                    s3 -= qv * C_sum[(size_t)c * B + 3];
                }
                wi[0] = s0; wi[1] = s1; wi[2] = s2; wi[3] = s3;
            }
        }

        if (step + 1 < K_steps) {
            int nxt0 = (step + 1) * B;
            for (int b = 0; b < B; b++) {
                for (int p = 0; p < b; p++) {
                    double dot = 0.0;
                    for (int i = 0; i < nu; i++) dot += W[(size_t)i * B + b] * Q[(size_t)i * M + nxt0 + p];
                    for (int i = 0; i < nu; i++) W[(size_t)i * B + b] -= dot * Q[(size_t)i * M + nxt0 + p];
                    H[(size_t)(nxt0 + p) * M + col0 + b] = dot;
                    H[(size_t)(col0 + b) * M + nxt0 + p] = dot;
                }
                double nrm = 0.0;
                for (int i = 0; i < nu; i++) nrm += W[(size_t)i * B + b] * W[(size_t)i * B + b];
                nrm = sqrt(nrm);
                H[(size_t)(nxt0 + b) * M + col0 + b] = nrm;
                H[(size_t)(col0 + b) * M + nxt0 + b] = nrm;
                double inv_n = (nrm > 1e-14) ? (1.0 / nrm) : 0.0;
                for (int i = 0; i < nu; i++) Q[(size_t)i * M + nxt0 + b] = W[(size_t)i * B + b] * inv_n;
            }
        }
    }

    double *d = (double *)malloc((size_t)M * sizeof(double));
    double *e = (double *)malloc((size_t)M * sizeof(double));
    tred2_vals_c(M, M, H, d, e, NULL);
    tqli_vals_c(M, d, e);
    double mx = 0.0;
    for (int i = 0; i < M; i++) if (d[i] > mx) mx = d[i];
    free(d); free(e); free(thr_U); free(thr_C); free(C_sum);
    free(Q); free(U); free(W); free(H);
    return (mx > 0.0) ? sqrt(mx) : 0.0;
}

double compute_rmt_edge_c(int nu, int nv, const double *F_mat, uint64_t seed_in, int n_trials) {
    double *Fr = (double *)malloc((size_t)nu * nv * sizeof(double));
    int use_bl = (nu > 512) ? 1 : 0;
    int ld = ((nu & 15) == 0) ? (nu + 9) : nu;
    double *G = use_bl ? NULL : (double *)malloc((size_t)nu * ld * sizeof(double));
    double *d = use_bl ? NULL : (double *)malloc((size_t)nu * sizeof(double));
    double *e = use_bl ? NULL : (double *)malloc((size_t)nu * sizeof(double));
    double vals[5] = {0};
    int nt = (n_trials < 1) ? 1 : ((n_trials > 5) ? 5 : n_trials);
    for (int t = 0; t < nt; t++) {
        uint64_t rng = seed_in ^ ((uint64_t)(t + 1) * 0x9E3779B97F4A7C15ULL);
        for (size_t k = 0; k < (size_t)nu * nv; k++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            double s = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
            Fr[k] = F_mat[k] * s;
        }
        if (use_bl) {
            vals[t] = sv1_block_lanczos_F_c(nu, nv, Fr, seed_in ^ ((uint64_t)(t + 1) * 0x517CC1B727220A95ULL));
        } else {
            gram_2x4_c(nu, nv, Fr, ld, G);
            tred2_vals_c(nu, ld, G, d, e, NULL);
            tqli_vals_c(nu, d, e);
            double mx = 0.0;
            for (int i = 0; i < nu; i++) if (d[i] > mx) mx = d[i];
            vals[t] = (mx > 0.0) ? sqrt(mx) : 0.0;
        }
    }
    free(Fr); free(G); free(d); free(e);
    for (int i = 0; i < nt - 1; i++)
        for (int j = i + 1; j < nt; j++)
            if (vals[i] > vals[j]) { double x = vals[i]; vals[i] = vals[j]; vals[j] = x; }
    return vals[nt / 2];
}

static void far_minor_window_filter_c(
    int L, int N, const uint8_t *far_blk, const double *win_w,
    double *re, double *im, const double *x_in, double *out_u
) {
    memset(re, 0, (size_t)L * sizeof(double));
    memset(im, 0, (size_t)L * sizeof(double));
    for (int y = 1; y < N; y++) re[y] = x_in[y];
    fft_r2_c(L, re, im, 1);
    #pragma omp parallel for schedule(static) if (L >= 65536)
    for (int k = 0; k < L; k++) {
        if (far_blk[k]) { re[k] = 0.0; im[k] = 0.0; }
    }
    fft_r2_c(L, re, im, -1);
    double inv_L = 1.0 / (double)L;
    out_u[0] = 0.0;
    for (int y = 1; y < N; y++) out_u[y] = win_w[y] * (re[y] * inv_L);
}

void build_stealth_minor_spike_c(
    int L, int N, const double *f_true, const double *g_raw,
    const uint8_t *is_maj, double amp_ratio, int buf_in,
    double *ft_true_re_io, double *ft_true_im_io,
    double *g0_raw_io, int reuse_true_cache,
    double *out_fake, double *out_fake_min_opt,
    double *out_max_maj_err, double *out_max_m30_err, double *out_l2_err
) {
    double *re = (double *)calloc((size_t)L, sizeof(double));
    double *im = (double *)calloc((size_t)L, sizeof(double));
    double *g0 = (double *)calloc((size_t)N, sizeof(double));
    double *g1 = (double *)calloc((size_t)N, sizeof(double));
    double *win_w = (double *)calloc((size_t)N, sizeof(double));
    uint8_t *far_blk = (uint8_t *)calloc((size_t)L, 1);

    int own_ft = 0;
    double *ft_re = ft_true_re_io;
    double *ft_im = ft_true_im_io;
    if (!ft_re || !ft_im) {
        own_ft = 1;
        ft_re = (double *)calloc((size_t)L, sizeof(double));
        ft_im = (double *)calloc((size_t)L, sizeof(double));
        #pragma omp parallel for schedule(static) if (N >= 65536)
        for (int y = 1; y < N; y++) ft_re[y] = f_true[y];
        fft_r2_c(L, ft_re, ft_im, 1);
    } else if (reuse_true_cache == 0) {
        #pragma omp parallel for schedule(static) if (L >= 65536)
        for (int k = 0; k < L; k++) {
            ft_re[k] = (k >= 1 && k < N) ? f_true[k] : 0.0;
            ft_im[k] = 0.0;
        }
        fft_r2_c(L, ft_re, ft_im, 1);
    }

    int buf = buf_in;
    memcpy(far_blk, is_maj, (size_t)L);
    for (int a = 0; a < 30; a++) {
        int kc = (int)llround(((double)a / 30.0) * (double)L) % L;
        if (kc < 0) kc += L;
        far_blk[kc] = 1;
    }
    uint8_t *base_m = (uint8_t *)malloc((size_t)L);
    memcpy(base_m, far_blk, (size_t)L);
    if (buf < L) {
        int dist = buf + 1;
        for (int k = 0; k < L; k++) {
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
        for (int k = 0; k < buf; k++) {
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
        dist = buf + 1;
        for (int k = L - 1; k >= 0; k--) {
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
        for (int k = L - 1; k >= L - buf; k--) {
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
    } else {
        int dist = buf + 1;
        for (int i = 0; i < 2 * L; i++) {
            int k = i % L;
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
        dist = buf + 1;
        for (int i = 2 * L - 1; i >= 0; i--) {
            int k = i % L;
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
    }
    free(base_m);

    int y1 = (int)(0.48 * (double)N);
    int y2 = (int)(0.70 * (double)N);
    const double PI = 3.14159265358979323846;
    #pragma omp parallel for schedule(static) if (N >= 65536)
    for (int y = 1; y < N; y++) {
        double wv = 0.0;
        if (y < y1) { double s = sin(PI * (double)y / (double)y1); double s2 = s * s, s4 = s2 * s2; wv += s4 * s4 * s2; }
        if (y < y2) { double s = sin(PI * (double)y / (double)y2); double s2 = s * s, s4 = s2 * s2; wv += s4 * s4 * s2; }
        win_w[y] = 0.5 * wv;
    }

    int sym_far = (L >= 4) ? 1 : 0;
    #pragma omp parallel for reduction(&:sym_far) schedule(static) if (L >= 65536)
    for (int k = 1; k < L / 2; k++) {
        sym_far &= (far_blk[k] == far_blk[L - k]);
    }
    if (sym_far && !(reuse_true_cache == 1 && g0_raw_io != NULL)) {
        #pragma omp parallel for schedule(static) if (L >= 65536)
        for (int y = 1; y < N; y++) re[y] = g_raw[y];
        fft_r2_c(L, re, im, 1);
        #pragma omp parallel for schedule(static) if (L >= 65536)
        for (int k = 0; k < L; k++) {
            if (far_blk[k]) {
                re[k] = 0.0; im[k] = 0.0;
            } else {
                double gr = re[k], gm = im[k];
                re[k] = ft_re[k] - gm;
                im[k] = ft_im[k] + gr;
            }
        }
        fft_r2_c(L, re, im, -1);
        double inv_L = 1.0 / (double)L;
        g0[0] = 0.0; g1[0] = 0.0;
        #pragma omp parallel for schedule(static) if (N >= 65536)
        for (int y = 1; y < N; y++) {
            g0[y] = win_w[y] * (re[y] * inv_L);
            g1[y] = win_w[y] * (im[y] * inv_L);
        }
        if (g0_raw_io) memcpy(g0_raw_io, g0, (size_t)N * sizeof(double));
    } else {
        far_minor_window_filter_c(L, N, far_blk, win_w, re, im, g_raw, g1);
        if (reuse_true_cache == 1 && g0_raw_io != NULL) {
            memcpy(g0, g0_raw_io, (size_t)N * sizeof(double));
        } else {
            memcpy(re, ft_re, (size_t)L * sizeof(double));
            memcpy(im, ft_im, (size_t)L * sizeof(double));
            #pragma omp parallel for schedule(static) if (L >= 65536)
            for (int k = 0; k < L; k++) if (far_blk[k]) { re[k] = 0.0; im[k] = 0.0; }
            fft_r2_c(L, re, im, -1);
            double inv_L = 1.0 / (double)L;
            g0[0] = 0.0;
            for (int y = 1; y < N; y++) g0[y] = win_w[y] * (re[y] * inv_L);
            if (g0_raw_io) memcpy(g0_raw_io, g0, (size_t)N * sizeof(double));
        }
    }
    free(win_w); free(far_blk);

    double s0[30] = {0}, s1[30] = {0};
    int cnt30[30] = {0};
    #pragma omp parallel if (N >= 65536)
    {
        double ls0[30] = {0}, ls1[30] = {0};
        int lc[30] = {0};
        #pragma omp for schedule(static) nowait
        for (int ch = 1; ch < N; ch += 4096) {
            int end = (ch + 4096 < N) ? (ch + 4096) : N;
            int r = ch % 30;
            for (int y = ch; y < end; y++) {
                ls0[r] += g0[y]; ls1[r] += g1[y]; lc[r]++;
                if (++r == 30) r = 0;
            }
        }
        #pragma omp critical
        {
            for (int r = 0; r < 30; r++) { s0[r] += ls0[r]; s1[r] += ls1[r]; cnt30[r] += lc[r]; }
        }
    }
    double mu0[30] = {0}, mu1[30] = {0};
    for (int r = 0; r < 30; r++) {
        if (cnt30[r] > 0) {
            mu0[r] = s0[r] / (double)cnt30[r];
            mu1[r] = s1[r] / (double)cnt30[r];
        }
    }

    double n0_sq = 0.0, d01 = 0.0;
    #pragma omp parallel reduction(+:n0_sq,d01) if (N >= 65536)
    {
        #pragma omp for schedule(static)
        for (int ch = 1; ch < N; ch += 4096) {
            int end = (ch + 4096 < N) ? (ch + 4096) : N;
            int r = ch % 30;
            for (int y = ch; y < end; y++) {
                double v0 = g0[y] - mu0[r];
                double v1 = g1[y] - mu1[r];
                g0[y] = v0; g1[y] = v1;
                n0_sq += v0 * v0;
                d01 += v0 * v1;
                if (++r == 30) r = 0;
            }
        }
    }
    double n0 = sqrt(n0_sq > 1e-20 ? n0_sq : 1.0);
    double inv_n0 = 1.0 / n0;
    double dot01 = d01 * inv_n0;

    double n1_sq = 0.0, c0 = 0.0, c1p = 0.0, f_norm2 = 0.0;
    #pragma omp parallel for reduction(+:n1_sq,c0,c1p,f_norm2) schedule(static) if (N >= 65536)
    for (int y = 1; y < N; y++) {
        double u0 = g0[y] * inv_n0;
        double v1p = g1[y] - dot01 * u0;
        double ft = f_true[y];
        g0[y] = u0;
        g1[y] = v1p;
        n1_sq += v1p * v1p;
        c0 += ft * u0;
        c1p += ft * v1p;
        f_norm2 += ft * ft;
    }
    double n1 = sqrt(n1_sq > 1e-20 ? n1_sq : 1.0);
    double inv_n1 = 1.0 / n1;
    double c1 = c1p * inv_n1;
    double r_sub = hypot(c0, c1);
    double theta = (amp_ratio > 1.3) ? 1.3 : amp_ratio;
    double n_c0 = r_sub * cos(theta);
    double n_c1 = r_sub * sin(theta);
    double dc0 = n_c0 - c0;
    double dc1_s = (n_c1 - c1) * inv_n1;

    out_fake[0] = 0.0;
    re[0] = 0.0; im[0] = 0.0;
    double fk_norm2 = 0.0;
    double m30_t[30] = {0}, m30_f[30] = {0};
    #pragma omp parallel if (N >= 65536)
    {
        double lt[30] = {0}, lf[30] = {0}, lfn = 0.0;
        #pragma omp for schedule(static) nowait
        for (int ch = 1; ch < N; ch += 4096) {
            int end = (ch + 4096 < N) ? (ch + 4096) : N;
            int r = ch % 30;
            for (int y = ch; y < end; y++) {
                double ft = f_true[y];
                double fk = ft + dc0 * g0[y] + dc1_s * g1[y];
                out_fake[y] = fk;
                re[y] = fk;
                im[y] = 0.0;
                lfn += fk * fk;
                lt[r] += ft;
                lf[r] += fk;
                if (++r == 30) r = 0;
            }
        }
        #pragma omp critical
        {
            fk_norm2 += lfn;
            for (int r = 0; r < 30; r++) { m30_t[r] += lt[r]; m30_f[r] += lf[r]; }
        }
    }
    #pragma omp parallel for schedule(static) if (L >= 65536)
    for (int k = N; k < L; k++) { re[k] = 0.0; im[k] = 0.0; }
    double mx30 = 0.0;
    for (int r = 0; r < 30; r++) {
        double e = fabs(m30_f[r] - m30_t[r]) / (double)N;
        if (e > mx30) mx30 = e;
    }
    *out_max_m30_err = mx30;
    *out_l2_err = fabs(fk_norm2 - f_norm2) / (f_norm2 > 1.0 ? f_norm2 : 1.0);

    fft_r2_c(L, re, im, 1);

    double mx_maj = 0.0;
    #pragma omp parallel for reduction(max:mx_maj) schedule(static) if (L >= 65536)
    for (int k = 0; k < L; k++) {
        if (is_maj[k]) {
            double d = hypot(re[k] - ft_re[k], im[k] - ft_im[k]) / (double)N;
            if (d > mx_maj) mx_maj = d;
        }
    }
    *out_max_maj_err = mx_maj;
    if (out_fake_min_opt) {
        #pragma omp parallel for schedule(static) if (L >= 65536)
        for (int k = 0; k < L; k++) if (is_maj[k]) { re[k] = 0.0; im[k] = 0.0; }
        fft_r2_c(L, re, im, -1);
        double inv_L = 1.0 / (double)L;
        #pragma omp parallel for schedule(static) if (N >= 65536)
        for (int y = 0; y < N; y++) out_fake_min_opt[y] = re[y] * inv_L;
    }
    if (own_ft) { free(ft_re); free(ft_im); }
    free(re); free(im); free(g0); free(g1);
}

void build_mu2_antishift_matched_c(
    int L, int N, const int8_t *mu_arr, const uint8_t *is_maj,
    double *out_mu2, double *out_mu_min_opt, double *out_mu2_min_opt,
    double *out_max_maj_err, double *out_max_m30_err, double *out_l2_err
) {
    double *re = (double *)calloc((size_t)L, sizeof(double));
    double *im = (double *)calloc((size_t)L, sizeof(double));
    double *true_re = (double *)calloc((size_t)L, sizeof(double));
    double *true_im = (double *)calloc((size_t)L, sizeof(double));
    double *g0 = (double *)calloc((size_t)N, sizeof(double));
    double *g1 = (double *)calloc((size_t)N, sizeof(double));
    double *win_w = (double *)calloc((size_t)N, sizeof(double));
    uint8_t *far_blk = (uint8_t *)calloc((size_t)L, 1);

    double s_t[30] = {0}, l2_true = 0.0;
    int cnt30[30] = {0};
    #pragma omp parallel if (N >= 65536)
    {
        double lst[30] = {0}, ll2 = 0.0;
        int lc[30] = {0};
        #pragma omp for schedule(static) nowait
        for (int ch = 1; ch < N; ch += 4096) {
            int end = (ch + 4096 < N) ? (ch + 4096) : N;
            int r = ch % 30;
            for (int y = ch; y < end; y++) {
                double tv = (double)mu_arr[y];
                true_re[y] = tv;
                true_im[y] = -(double)mu_arr[y - 1];
                ll2 += tv * tv;
                lst[r] += tv;
                lc[r]++;
                if (++r == 30) r = 0;
            }
        }
        #pragma omp critical
        {
            l2_true += ll2;
            for (int r = 0; r < 30; r++) { s_t[r] += lst[r]; cnt30[r] += lc[r]; }
        }
    }
    fft_r2_c(L, true_re, true_im, 1);

    int buf = (L / 16384 > 120) ? (L / 16384) : 120;
    if (buf > 240) buf = 240;
    memcpy(far_blk, is_maj, (size_t)L);
    for (int a = 0; a < 30; a++) {
        int kc = (int)llround(((double)a / 30.0) * (double)L) % L;
        if (kc < 0) kc += L;
        far_blk[kc] = 1;
    }
    uint8_t *base_m = (uint8_t *)malloc((size_t)L);
    memcpy(base_m, far_blk, (size_t)L);
    if (buf < L) {
        int dist = buf + 1;
        for (int k = 0; k < L; k++) {
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
        for (int k = 0; k < buf; k++) {
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
        dist = buf + 1;
        for (int k = L - 1; k >= 0; k--) {
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
        for (int k = L - 1; k >= L - buf; k--) {
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
    } else {
        int dist = buf + 1;
        for (int i = 0; i < 2 * L; i++) {
            int k = i % L;
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
        dist = buf + 1;
        for (int i = 2 * L - 1; i >= 0; i--) {
            int k = i % L;
            if (base_m[k]) dist = 0; else if (dist <= buf) dist++;
            if (dist <= buf) far_blk[k] = 1;
        }
    }
    free(base_m);

    int y1 = (int)(0.48 * (double)N);
    int y2 = (int)(0.70 * (double)N);
    const double PI = 3.14159265358979323846;
    #pragma omp parallel for schedule(static) if (N >= 65536)
    for (int y = 1; y < N; y++) {
        double wv = 0.0;
        if (y < y1) { double s = sin(PI * (double)y / (double)y1); double s2 = s * s, s4 = s2 * s2; wv += s4 * s4 * s2; }
        if (y < y2) { double s = sin(PI * (double)y / (double)y2); double s2 = s * s, s4 = s2 * s2; wv += s4 * s4 * s2; }
        win_w[y] = 0.5 * wv;
    }

    int sym_far = (L >= 4) ? 1 : 0;
    #pragma omp parallel for reduction(&:sym_far) schedule(static) if (L >= 65536)
    for (int k = 1; k < L / 2; k++) {
        sym_far &= (far_blk[k] == far_blk[L - k]);
    }
    double inv_L = 1.0 / (double)L;
    if (sym_far) {
        #pragma omp parallel for schedule(static) if (L >= 65536)
        for (int k = 0; k < L; k++) {
            if (far_blk[k]) { re[k] = 0.0; im[k] = 0.0; }
            else { re[k] = true_re[k]; im[k] = true_im[k]; }
        }
        /* Unpack FT(f_true) into true_re, true_im in place */
        {
            true_im[0] = 0.0;
            int half_L = L >> 1;
            true_im[half_L] = 0.0;
            #pragma omp parallel for schedule(static) if (half_L >= 32768)
            for (int k = 1; k < half_L; k++) {
                int kc = L - k;
                double xr = 0.5 * (true_re[k] + true_re[kc]);
                double xi = 0.5 * (true_im[k] - true_im[kc]);
                true_re[k] = xr; true_im[k] = xi;
                true_re[kc] = xr; true_im[kc] = -xi;
            }
        }
        fft_r2_c(L, re, im, -1);
        g0[0] = 0.0; g1[0] = 0.0;
        #pragma omp parallel for schedule(static) if (N >= 65536)
        for (int y = 1; y < N; y++) {
            g0[y] = win_w[y] * (re[y] * inv_L);
            g1[y] = win_w[y] * (im[y] * inv_L);
        }
    } else {
        int half_L = L >> 1;
        true_im[0] = 0.0; true_im[half_L] = 0.0;
        for (int k = 1; k < half_L; k++) {
            int kc = L - k;
            double xr = 0.5 * (true_re[k] + true_re[kc]);
            double xi = 0.5 * (true_im[k] - true_im[kc]);
            true_re[k] = xr; true_im[k] = xi;
            true_re[kc] = xr; true_im[kc] = -xi;
        }
        memcpy(re, true_re, (size_t)L * sizeof(double));
        memcpy(im, true_im, (size_t)L * sizeof(double));
        for (int k = 0; k < L; k++) if (far_blk[k]) { re[k] = 0.0; im[k] = 0.0; }
        fft_r2_c(L, re, im, -1);
        g0[0] = 0.0;
        for (int y = 1; y < N; y++) g0[y] = win_w[y] * (re[y] * inv_L);
        double *f_anti = (double *)malloc((size_t)N * sizeof(double));
        f_anti[0] = 0.0;
        for (int y = 1; y < N; y++) f_anti[y] = -(double)mu_arr[y - 1];
        far_minor_window_filter_c(L, N, far_blk, win_w, re, im, f_anti, g1);
        free(f_anti);
    }
    free(win_w); free(far_blk);

    double s0[30] = {0}, s1[30] = {0};
    #pragma omp parallel if (N >= 65536)
    {
        double ls0[30] = {0}, ls1[30] = {0};
        #pragma omp for schedule(static) nowait
        for (int ch = 1; ch < N; ch += 4096) {
            int end = (ch + 4096 < N) ? (ch + 4096) : N;
            int r = ch % 30;
            for (int y = ch; y < end; y++) {
                ls0[r] += g0[y]; ls1[r] += g1[y];
                if (++r == 30) r = 0;
            }
        }
        #pragma omp critical
        {
            for (int r = 0; r < 30; r++) { s0[r] += ls0[r]; s1[r] += ls1[r]; }
        }
    }
    double mu0[30] = {0}, mu1[30] = {0};
    for (int r = 0; r < 30; r++) {
        if (cnt30[r] > 0) {
            mu0[r] = s0[r] / (double)cnt30[r];
            mu1[r] = s1[r] / (double)cnt30[r];
        }
    }

    double n0_sq = 0.0, d01 = 0.0;
    #pragma omp parallel reduction(+:n0_sq,d01) if (N >= 65536)
    {
        #pragma omp for schedule(static)
        for (int ch = 1; ch < N; ch += 4096) {
            int end = (ch + 4096 < N) ? (ch + 4096) : N;
            int r = ch % 30;
            for (int y = ch; y < end; y++) {
                double v0 = g0[y] - mu0[r];
                double v1 = g1[y] - mu1[r];
                g0[y] = v0; g1[y] = v1;
                n0_sq += v0 * v0;
                d01 += v0 * v1;
                if (++r == 30) r = 0;
            }
        }
    }
    double n0 = sqrt(n0_sq > 1e-20 ? n0_sq : 1.0);
    double inv_n0 = 1.0 / n0;
    double dot01 = d01 * inv_n0;

    double n1_sq = 0.0, c0 = 0.0, c1p = 0.0;
    #pragma omp parallel for reduction(+:n1_sq,c0,c1p) schedule(static) if (N >= 65536)
    for (int y = 1; y < N; y++) {
        double u0 = g0[y] * inv_n0;
        double v1p = g1[y] - dot01 * u0;
        double ft = (double)mu_arr[y];
        g0[y] = u0;
        g1[y] = v1p;
        n1_sq += v1p * v1p;
        c0 += ft * u0;
        c1p += ft * v1p;
    }
    double n1 = sqrt(n1_sq > 1e-20 ? n1_sq : 1.0);
    double inv_n1 = 1.0 / n1;
    double c1 = c1p * inv_n1;
    double r_sub = hypot(c0, c1);
    double n_c0 = -0.98 * r_sub, n_c1 = sqrt(1.0 - 0.98 * 0.98) * r_sub;
    double dc0 = n_c0 - c0;
    double dc1_s = (n_c1 - c1) * inv_n1;

    out_mu2[0] = 0.0;
    re[0] = 0.0; im[0] = 0.0;
    double fk_norm2 = 0.0;
    double m30_f[30] = {0};
    #pragma omp parallel if (N >= 65536)
    {
        double lf[30] = {0}, lfn = 0.0;
        #pragma omp for schedule(static) nowait
        for (int ch = 1; ch < N; ch += 4096) {
            int end = (ch + 4096 < N) ? (ch + 4096) : N;
            int r = ch % 30;
            for (int y = ch; y < end; y++) {
                double fk = (double)mu_arr[y] + dc0 * g0[y] + dc1_s * g1[y];
                out_mu2[y] = fk;
                re[y] = fk;
                im[y] = 0.0;
                lfn += fk * fk;
                lf[r] += fk;
                if (++r == 30) r = 0;
            }
        }
        #pragma omp critical
        {
            fk_norm2 += lfn;
            for (int r = 0; r < 30; r++) m30_f[r] += lf[r];
        }
    }
    free(g0); free(g1);
    #pragma omp parallel for schedule(static) if (L >= 65536)
    for (int k = N; k < L; k++) { re[k] = 0.0; im[k] = 0.0; }

    double mx30 = 0.0;
    for (int r = 0; r < 30; r++) {
        double e = fabs(m30_f[r] - s_t[r]) / (double)N;
        if (e > mx30) mx30 = e;
    }
    *out_max_m30_err = mx30;
    *out_l2_err = fabs(fk_norm2 - l2_true) / (l2_true > 1.0 ? l2_true : 1.0);

    fft_r2_c(L, re, im, 1);
    double mx_maj = 0.0;
    #pragma omp parallel for reduction(max:mx_maj) schedule(static) if (L >= 65536)
    for (int k = 0; k < L; k++) {
        if (is_maj[k]) {
            double d = hypot(re[k] - true_re[k], im[k] - true_im[k]) / (double)N;
            if (d > mx_maj) mx_maj = d;
        }
    }
    *out_max_maj_err = mx_maj;
    int sym_maj = (L >= 4) ? 1 : 0;
    #pragma omp parallel for reduction(&:sym_maj) schedule(static) if (L >= 65536)
    for (int k = 1; k < L / 2; k++) {
        sym_maj &= (is_maj[k] == is_maj[L - k]);
    }
    if (out_mu2_min_opt && out_mu_min_opt && sym_maj) {
        #pragma omp parallel for schedule(static) if (L >= 65536)
        for (int k = 0; k < L; k++) {
            if (is_maj[k]) { re[k] = 0.0; im[k] = 0.0; }
            else { re[k] -= true_im[k]; im[k] += true_re[k]; }
        }
        fft_r2_c(L, re, im, -1);
        #pragma omp parallel for schedule(static) if (N >= 65536)
        for (int y = 0; y < N; y++) {
            out_mu2_min_opt[y] = re[y] * inv_L;
            out_mu_min_opt[y] = im[y] * inv_L;
        }
    } else {
        if (out_mu2_min_opt) {
            #pragma omp parallel for schedule(static) if (L >= 65536)
            for (int k = 0; k < L; k++) if (is_maj[k]) { re[k] = 0.0; im[k] = 0.0; }
            fft_r2_c(L, re, im, -1);
            for (int y = 0; y < N; y++) out_mu2_min_opt[y] = re[y] * inv_L;
        }
        if (out_mu_min_opt) {
            #pragma omp parallel for schedule(static) if (L >= 65536)
            for (int k = 0; k < L; k++) if (is_maj[k]) { true_re[k] = 0.0; true_im[k] = 0.0; }
            fft_r2_c(L, true_re, true_im, -1);
            for (int y = 0; y < N; y++) out_mu_min_opt[y] = true_re[y] * inv_L;
        }
    }
    free(re); free(im); free(true_re); free(true_im);
}

void sub_arrays_c(int n, const double *a, const double *b, double *out_c) {
    #pragma omp parallel for schedule(static) if (n >= 65536)
    for (int i = 0; i < n; i++) out_c[i] = a[i] - b[i];
}

int64_t count_u8_c(int n, const uint8_t *arr) {
    int64_t cnt = 0;
    #pragma omp parallel for reduction(+:cnt) schedule(static) if (n >= 65536)
    for (int i = 0; i < n; i++) if (arr[i]) cnt++;
    return cnt;
}

void z_suite_hists_c(
    int nu, const int *u_c, const double *wu_c,
    int nv, const int *v_c, const double *wv_c,
    int n_primes, const int *primes,
    int *out_cu, double *out_wu, int *out_cv, double *out_wv,
    double *out_su0, double *out_sv0
) {
    for (int q = 2; q <= 47; q++) {
        int base = q * 48;
        for (int r = 0; r < q; r++) {
            out_cu[base + r] = 0; out_wu[base + r] = 0.0;
            out_cv[base + r] = 0; out_wv[base + r] = 0.0;
        }
        for (int i = 0; i < nu; i++) {
            int r = u_c[i] % q;
            out_cu[base + r]++;
            out_wu[base + r] += wu_c[i];
        }
        for (int j = 0; j < nv; j++) {
            int r = v_c[j] % q;
            out_cv[base + r]++;
            out_wv[base + r] += wv_c[j];
        }
    }
    for (int pi = 0; pi < n_primes; pi++) {
        int p = primes[pi];
        double su = 0.0, sv = 0.0;
        for (int i = 0; i < nu; i++) if (u_c[i] % p == 0) su += wu_c[i];
        for (int j = 0; j < nv; j++) if (v_c[j] % p == 0) sv += wv_c[j];
        out_su0[pi] = su;
        out_sv0[pi] = sv;
    }
}

void build_z_suite_arrays_c(
    int nu, const int *u_c, int nv, const int *v_c, const double *lam_z, const int8_t *mu_z,
    int nr, double *ra_flat, double *rb_flat, double *out_r_scale,
    int nc, double *ca_re, double *ca_im, double *cb_re, double *cb_im, double *out_c_scale,
    const double *tab_r, int n_rmod, const int *rmod_s, const int *rmod_q, const int *rmod_offu, const int *rmod_offv,
    const double *tab_cr, const double *tab_cm, int n_cmod, const int *cmod_s, const int *cmod_q, const int *cmod_offu, const int *cmod_offv, const int *cmod_conj,
    int n_ait, const double *ait_t, const int *ait_sr, const int *ait_sp, const int *ait_sq,
    int n_lin, const double *lin_th, const int *lin_q, const int *lin_spp, const int *lin_spm,
    int n_quad, const double *quad_th, const int *quad_q, const int *quad_spp, const int *quad_spm,
    int n_ray, const int *ray_s, const int *ray_q, const int *ray_offu, const int *ray_offv, const double *ray_t
) {
    /* Slots 0, 1, 2: TRUE:Lam*Lam, TRUE:mu*mu, Const_1*1 */
    {
        double mxa0 = 0.0, mxb0 = 0.0, mxa1 = 0.0, mxb1 = 0.0;
        double *ra0 = ra_flat, *rb0 = rb_flat;
        double *ra1 = ra_flat + (size_t)nu, *rb1 = rb_flat + (size_t)nv;
        double *ra2 = ra_flat + (size_t)2 * nu, *rb2 = rb_flat + (size_t)2 * nv;
        for (int i = 0; i < nu; i++) {
            int u = u_c[i];
            double lv = lam_z[u], mv = (double)mu_z[u];
            ra0[i] = lv; ra1[i] = mv; ra2[i] = 1.0;
            if (fabs(lv) > mxa0) mxa0 = fabs(lv);
            if (fabs(mv) > mxa1) mxa1 = fabs(mv);
        }
        for (int j = 0; j < nv; j++) {
            int v = v_c[j];
            double lv = lam_z[v], mv = (double)mu_z[v];
            rb0[j] = lv; rb1[j] = mv; rb2[j] = 1.0;
            if (fabs(lv) > mxb0) mxb0 = fabs(lv);
            if (fabs(mv) > mxb1) mxb1 = fabs(mv);
        }
        out_r_scale[0] = (mxa0 * mxb0 > 1e-12) ? (mxa0 * mxb0) : 1e-12;
        out_r_scale[1] = (mxa1 * mxb1 > 1e-12) ? (mxa1 * mxb1) : 1e-12;
        out_r_scale[2] = 1.0;
    }

    double *log_u = (double *)malloc((size_t)nu * sizeof(double));
    double *log_v = (double *)malloc((size_t)nv * sizeof(double));
    for (int i = 0; i < nu; i++) log_u[i] = log((double)u_c[i]);
    for (int j = 0; j < nv; j++) log_v[j] = log((double)v_c[j]);

    #pragma omp parallel for schedule(static) if ((size_t)n_rmod * (nu + nv) >= 65536)
    for (int k = 0; k < n_rmod; k++) {
        int s = rmod_s[k], q = rmod_q[k];
        const double *tu = &tab_r[rmod_offu[k]];
        const double *tv = &tab_r[rmod_offv[k]];
        double *ra = &ra_flat[(size_t)s * nu];
        double *rb = &rb_flat[(size_t)s * nv];
        double mxa = 0.0, mxb = 0.0;
        for (int i = 0; i < nu; i++) {
            double val = tu[u_c[i] % q];
            ra[i] = val;
            double av = fabs(val); if (av > mxa) mxa = av;
        }
        for (int j = 0; j < nv; j++) {
            double val = tv[v_c[j] % q];
            rb[j] = val;
            double av = fabs(val); if (av > mxb) mxb = av;
        }
        double sc = mxa * mxb;
        out_r_scale[s] = (sc > 1e-12) ? sc : 1e-12;
    }

    #pragma omp parallel for schedule(static) if ((size_t)n_cmod * (nu + nv) >= 65536)
    for (int k = 0; k < n_cmod; k++) {
        int s = cmod_s[k], q = cmod_q[k], cj = cmod_conj[k];
        int ou = cmod_offu[k], ov = cmod_offv[k];
        const double *tur = &tab_cr[ou], *tum = &tab_cm[ou];
        const double *tvr = &tab_cr[ov], *tvm = &tab_cm[ov];
        double *ar = &ca_re[(size_t)s * nu], *am = &ca_im[(size_t)s * nu];
        double *br = &cb_re[(size_t)s * nv], *bm = &cb_im[(size_t)s * nv];
        double mxa2 = 0.0, mxb2 = 0.0;
        for (int i = 0; i < nu; i++) {
            int r = u_c[i] % q;
            double xr = tur[r], xm = cj ? -tum[r] : tum[r];
            ar[i] = xr; am[i] = xm;
            double m2 = xr * xr + xm * xm; if (m2 > mxa2) mxa2 = m2;
        }
        for (int j = 0; j < nv; j++) {
            int r = v_c[j] % q;
            double yr = tvr[r], ym = tvm[r];
            br[j] = yr; bm[j] = ym;
            double m2 = yr * yr + ym * ym; if (m2 > mxb2) mxb2 = m2;
        }
        double sc = sqrt(mxa2 * mxb2);
        out_c_scale[s] = (sc > 1e-12) ? sc : 1e-12;
    }

    #pragma omp parallel for schedule(static) if ((size_t)n_ait * (nu + nv) >= 32768)
    for (int k = 0; k < n_ait; k++) {
        double t = ait_t[k];
        int sr = ait_sr[k], sp = ait_sp[k], sq = ait_sq[k];
        double *ra = &ra_flat[(size_t)sr * nu], *rb = &rb_flat[(size_t)sr * nv];
        double *apr = &ca_re[(size_t)sp * nu], *apm = &ca_im[(size_t)sp * nu];
        double *bpr = &cb_re[(size_t)sp * nv], *bpm = &cb_im[(size_t)sp * nv];
        double *aqr = &ca_re[(size_t)sq * nu], *aqm = &ca_im[(size_t)sq * nu];
        double *bqr = &cb_re[(size_t)sq * nv], *bqm = &cb_im[(size_t)sq * nv];
        double mxa = 0.0, mxb = 0.0;
        for (int i = 0; i < nu; i++) {
            double ang = t * log_u[i];
            double c = cos(ang), si = sin(ang);
            ra[i] = c; if (fabs(c) > mxa) mxa = fabs(c);
            apr[i] = c; apm[i] = -si;
            aqr[i] = c; aqm[i] = si;
        }
        for (int j = 0; j < nv; j++) {
            double ang = t * log_v[j];
            double c = cos(ang), si = sin(ang);
            rb[j] = c; if (fabs(c) > mxb) mxb = fabs(c);
            bpr[j] = c; bpm[j] = si;
            bqr[j] = c; bqm[j] = si;
        }
        double scr = mxa * mxb;
        out_r_scale[sr] = (scr > 1e-12) ? scr : 1e-12;
        out_c_scale[sp] = 1.0;
        out_c_scale[sq] = 1.0;
    }

    const double TWO_PI = 6.283185307179586476925286766559;
    #pragma omp parallel for schedule(static) if ((size_t)n_lin * (nu + nv) >= 32768)
    for (int k = 0; k < n_lin; k++) {
        double th = lin_th[k];
        int q = lin_q[k], spp = lin_spp[k], spm = lin_spm[k];
        double *apr = &ca_re[(size_t)spp * nu], *apm = &ca_im[(size_t)spp * nu];
        double *bpr = &cb_re[(size_t)spp * nv], *bpm = &cb_im[(size_t)spp * nv];
        double *amr = &ca_re[(size_t)spm * nu], *amm = &ca_im[(size_t)spm * nu];
        double *bmr = &cb_re[(size_t)spm * nv], *bmm = &cb_im[(size_t)spm * nv];
        double mxa2 = 0.0, mxb2 = 0.0;
        for (int i = 0; i < nu; i++) {
            double ang = (q > 0) ? (TWO_PI * (double)(u_c[i] % q) / (double)q) : (TWO_PI * th * (double)u_c[i]);
            double c = cos(ang), si = sin(ang);
            apr[i] = c; apm[i] = -si; amr[i] = c; amm[i] = si;
            double m2 = c * c + si * si; if (m2 > mxa2) mxa2 = m2;
        }
        for (int j = 0; j < nv; j++) {
            double ang = (q > 0) ? (TWO_PI * (double)(v_c[j] % q) / (double)q) : (TWO_PI * th * (double)v_c[j]);
            double c = cos(ang), si = sin(ang);
            bpr[j] = c; bpm[j] = si; bmr[j] = c; bmm[j] = si;
            double m2 = c * c + si * si; if (m2 > mxb2) mxb2 = m2;
        }
        double sc = sqrt(mxa2 * mxb2);
        out_c_scale[spp] = (sc > 1e-12) ? sc : 1e-12;
        out_c_scale[spm] = out_c_scale[spp];
    }

    #pragma omp parallel for schedule(static) if ((size_t)n_quad * (nu + nv) >= 32768)
    for (int k = 0; k < n_quad; k++) {
        double th = quad_th[k];
        int q = quad_q[k], spp = quad_spp[k], spm = quad_spm[k];
        double *apr = &ca_re[(size_t)spp * nu], *apm = &ca_im[(size_t)spp * nu];
        double *bpr = &cb_re[(size_t)spp * nv], *bpm = &cb_im[(size_t)spp * nv];
        double *amr = &ca_re[(size_t)spm * nu], *amm = &ca_im[(size_t)spm * nu];
        double *bmr = &cb_re[(size_t)spm * nv], *bmm = &cb_im[(size_t)spm * nv];
        double mxa2 = 0.0, mxb2 = 0.0;
        for (int i = 0; i < nu; i++) {
            int64_t uu = (int64_t)u_c[i] * (int64_t)u_c[i];
            double ang = (q > 0) ? (TWO_PI * (double)(uu % q) / (double)q) : (TWO_PI * th * (double)uu);
            double c = cos(ang), si = sin(ang);
            apr[i] = c; apm[i] = -si; amr[i] = c; amm[i] = si;
            double m2 = c * c + si * si; if (m2 > mxa2) mxa2 = m2;
        }
        for (int j = 0; j < nv; j++) {
            int64_t vv = (int64_t)v_c[j] * (int64_t)v_c[j];
            double ang = (q > 0) ? (TWO_PI * (double)(vv % q) / (double)q) : (TWO_PI * th * (double)vv);
            double c = cos(ang), si = sin(ang);
            bpr[j] = c; bpm[j] = si; bmr[j] = c; bmm[j] = si;
            double m2 = c * c + si * si; if (m2 > mxb2) mxb2 = m2;
        }
        double sc = sqrt(mxa2 * mxb2);
        out_c_scale[spp] = (sc > 1e-12) ? sc : 1e-12;
        out_c_scale[spm] = out_c_scale[spp];
    }

    #pragma omp parallel for schedule(static) if ((size_t)n_ray * (nu + nv) >= 32768)
    for (int k = 0; k < n_ray; k++) {
        int s = ray_s[k], q = ray_q[k], ou = ray_offu[k], ov = ray_offv[k];
        double t = ray_t[k];
        const double *tur = &tab_cr[ou], *tum = &tab_cm[ou];
        const double *tvr = &tab_cr[ov], *tvm = &tab_cm[ov];
        double *ar = &ca_re[(size_t)s * nu], *am = &ca_im[(size_t)s * nu];
        double *br = &cb_re[(size_t)s * nv], *bm = &cb_im[(size_t)s * nv];
        double mxa2 = 0.0, mxb2 = 0.0;
        for (int i = 0; i < nu; i++) {
            int r = u_c[i] % q;
            double cr = tur[r], cm = tum[r];
            double ang = t * log_u[i];
            double c = cos(ang), si = sin(ang);
            double xr = cr * c - cm * si;
            double xm = -(cr * si + cm * c);
            ar[i] = xr; am[i] = xm;
            double m2 = xr * xr + xm * xm; if (m2 > mxa2) mxa2 = m2;
        }
        for (int j = 0; j < nv; j++) {
            int r = v_c[j] % q;
            double cr = tvr[r], cm = tvm[r];
            double ang = t * log_v[j];
            double c = cos(ang), si = sin(ang);
            double yr = cr * c - cm * si;
            double ym = cr * si + cm * c;
            br[j] = yr; bm[j] = ym;
            double m2 = yr * yr + ym * ym; if (m2 > mxb2) mxb2 = m2;
        }
        double sc = sqrt(mxa2 * mxb2);
        out_c_scale[s] = (sc > 1e-12) ? sc : 1e-12;
    }

    free(log_u); free(log_v);
}

double max_sub_err_c(int n, const double *f_all, const double *m_maj, const double *f_min) {
    double mx = 0.0;
    for (int i = 0; i < n; i++) {
        double e = fabs(f_min[i] - (f_all[i] - m_maj[i]));
        if (e > mx) mx = e;
    }
    return mx;
}

void fill_f3_vec_2mn_c(int n, const int *lam_f3, double *out_lam) {
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
    for (int x = 0; x < M; x++) {
        int tmp = x, mon_low = 0, p3 = 1;
        for (int k = 0; k < n; k++) {
            mon_low += ((2 * (tmp % 3)) % 3) * p3;
            p3 *= 3;
            tmp /= 3;
        }
        out_lam[x] = (double)lam_f3[M + mon_low];
    }
}

void max_vaughan3_and_lami_c(
    int M, const double *lam_f, const double *lam_I, const double *lam_IIb, const double *lam_IIu,
    const int *deg_q, int d_maj,
    const double *ire_h, const double *ire_l, const double *iim_h, const double *iim_l,
    double *out_v3_err, double *out_lami_rel
) {
    double v3 = 0.0, lami = 0.0;
    for (int i = 0; i < M; i++) {
        double e = fabs((lam_I[i] + lam_IIb[i] + lam_IIu[i]) - lam_f[i]);
        if (e > v3) v3 = e;
        if (deg_q[i] > d_maj) {
            double mh = hypot(ire_h[i] + ire_l[i], iim_h[i] + iim_l[i]);
            if (mh > lami) lami = mh;
        }
    }
    *out_v3_err = v3;
    *out_lami_rel = lami / (double)M;
}

void build_g_raw_leg_c(int U0, int nu, int V0, int nv, int N, const double *lu_w, const double *lv_w, double *out_g) {
    memset(out_g, 0, (size_t)N * sizeof(double));
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)U0 + i;
        double lu = lu_w[i];
        if (lu == 0.0) continue;
        for (int j = 0; j < nv; j++) {
            int64_t y = (int64_t)N - u * ((int64_t)V0 + j);
            if (y >= 1 && y < N) out_g[y] += lu * lv_w[j];
        }
    }
}

double mat_dot_c(int n, const double *a, const double *b) {
    double acc = 0.0;
    #pragma omp parallel for reduction(+:acc) schedule(static) if (n >= 65536)
    for (int i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}

int eval_sv1_tr2_tr4_c(int nu, int nv, const double *F_mat, double *out_vals) {
    int ld = ((nu & 15) == 0) ? (nu + 9) : nu;
    double *G = (double *)malloc((size_t)nu * ld * sizeof(double));
    gram_2x4_c(nu, nv, F_mat, ld, G);
    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < nu; i++) {
        double d_ii = G[(size_t)i * ld + i];
        tr2 += d_ii;
        tr4 += d_ii * d_ii;
        for (int j = i + 1; j < nu; j++) {
            double v = G[(size_t)i * ld + j];
            tr4 += 2.0 * v * v;
        }
    }
    int rc = 0;
    double sv1 = 0.0;
    if (nu > 512) {
        free(G);
        sv1 = sv1_block_lanczos_F_c(nu, nv, F_mat, 0x2026121588ULL);
    } else {
        double *d = (double *)malloc((size_t)nu * sizeof(double));
        double *e = (double *)malloc((size_t)nu * sizeof(double));
        tred2_vals_c(nu, ld, G, d, e, NULL);
        rc = tqli_vals_c(nu, d, e);
        double mx = 0.0;
        for (int i = 0; i < nu; i++) if (d[i] > mx) mx = d[i];
        sv1 = (mx > 0.0) ? sqrt(mx) : 0.0;
        free(d); free(e); free(G);
    }
    double mp_tr4 = (tr2 * tr2) * (1.0 / (double)nu + 1.0 / (double)nv);
    double tr4_mp = tr4 / (mp_tr4 > 1e-15 ? mp_tr4 : 1e-15);
    out_vals[0] = sv1;
    out_vals[1] = tr2;
    out_vals[2] = tr4;
    out_vals[3] = tr4_mp;
    return rc;
}
"""


def compile_c_engine() -> ctypes.CDLL:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required"
    tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    c_path = os.path.join(tmpdir.name, "exp88_engine.c")
    dll_name = "exp88_engine.dll" if os.name == "nt" else "exp88_engine.so"
    dll_path = os.path.join(tmpdir.name, dll_name)
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(C_HELPER_SRC)
    flags = [gcc_path, "-O2", "-ftree-vectorize", "-fopenmp", "-march=native", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    flags.extend([c_path, "-o", dll_path, "-lm"])
    subprocess.check_call(flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dll_dirs = []
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        for d in (os.path.dirname(gcc_path), tmpdir.name):
            if d and os.path.isdir(d):
                dll_dirs.append(os.add_dll_directory(d))
    lib = ctypes.CDLL(dll_path)
    lib._tmpdir = tmpdir  # type: ignore[attr-defined]
    lib._dll_dirs = dll_dirs  # type: ignore[attr-defined]
    return lib


# ---------------------------------------------------------------------------
# Section 1: Python F_3[T] Arithmetic, Windows, & DualEngine Wrapper
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    arr = [c % 3 for c in coeffs]
    while arr and arr[-1] == 0:
        arr.pop()
    return tuple(arr)


def int_to_poly(idx: int) -> Poly:
    if idx == 0:
        return ()
    out = []
    while idx:
        out.append(idx % 3)
        idx //= 3
    return tuple(out)


def poly_to_int(f: Poly) -> int:
    ans = 0
    p = 1
    for c in f:
        ans += (c % 3) * p
        p *= 3
    return ans


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = max(la, lb)
    return poly_trim([((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                res[i + j] += ai * bj
    return poly_trim(res)


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    a = poly_trim(a)
    b = poly_trim(b)
    assert b, "Division by zero poly"
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    r = list(a)
    q = [0] * (da - db + 1)
    inv_lc = b[-1]
    for k in range(da - db, -1, -1):
        rc = r[k + db] % 3
        if rc:
            c = (rc * inv_lc) % 3
            q[k] = c
            for j, bj in enumerate(b):
                if bj:
                    r[k + j] = (r[k + j] - c * bj) % 3
    return poly_trim(q), poly_trim(r)


def poly_mod(a: Poly, b: Poly) -> Poly:
    return poly_divmod(a, b)[1]


def poly_pow_mod(base: Poly, exp: int, mod_p: Poly) -> Poly:
    res: Poly = (1,)
    cur = poly_mod(base, mod_p)
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mod(poly_mul(res, cur), mod_p)
        cur = poly_mod(poly_mul(cur, cur), mod_p)
        e >>= 1
    return res


def poly_to_str(f: Poly) -> str:
    if not f:
        return "0"
    terms = []
    for k in range(len(f) - 1, -1, -1):
        c = f[k]
        if not c:
            continue
        if k == 0:
            terms.append(str(c))
        elif k == 1:
            terms.append("T" if c == 1 else f"{c}*T")
        else:
            terms.append(f"T^{k}" if c == 1 else f"{c}*T^{k}")
    return "+".join(terms)


def dot_mod3_int(a_idx: int, b_idx: int, n: int) -> int:
    acc = 0
    for _ in range(n):
        acc += (a_idx % 3) * (b_idx % 3)
        a_idx //= 3
        b_idx //= 3
    return acc % 3


def psi_int(res_val: int) -> complex:
    r = res_val % 3
    if r == 0:
        return 1.0 + 0j
    if r == 1:
        return complex(-0.5, 0.86602540378443864676)
    return complex(-0.5, -0.86602540378443864676)


def _phi_step(t: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    e1 = math.exp(-1.0 / t)
    e2 = math.exp(-1.0 / (1.0 - t))
    return e1 / (e1 + e2)


def bump_flattop(x: float, delta: float = 0.12) -> float:
    if x <= 1.0 or x >= 2.0:
        return 0.0
    if x < 1.0 + delta:
        return _phi_step((x - 1.0) / delta)
    if x > 2.0 - delta:
        return _phi_step((2.0 - x) / delta)
    return 1.0


def python_ref_sieve_z(max_n: int) -> tuple[list[int], list[int], list[float]]:
    is_p = [1] * (max_n + 1)
    is_p[0] = is_p[1] = 0
    mu = [1] * (max_n + 1)
    mu[0] = 0
    lam = [0.0] * (max_n + 1)
    for p in range(2, max_n + 1):
        if is_p[p]:
            mu[p] = -1
            lp = math.log(p)
            for m in range(2 * p, max_n + 1, p):
                is_p[m] = 0
                mu[m] = -mu[m]
            p2 = p * p
            if p2 <= max_n:
                for m in range(p2, max_n + 1, p2):
                    mu[m] = 0
            pk = p
            while pk <= max_n:
                lam[pk] = lp
                pk *= p
    return is_p, mu, lam


class DualEngine:
    """Unified C99 + OpenMP engine for F_3[T] (n <= 12) and integer Z (N <= 17,000,000)."""

    def __init__(self, max_n_f3: int = 12, max_n_z: int = 17_000_000) -> None:
        lib = compile_c_engine()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)

        lib.build_f3_sieve.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i8p, c_ip]
        lib.fft3_ld.argtypes = [c_dp, c_dp, c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.conv_fft_ld.argtypes = [
            ctypes.c_int, c_dp, c_dp, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.farey_dissect_all.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
        ]
        lib.build_uv_two_low_table_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip]
        lib.build_f_ii_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.build_f_all_primal_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.build_bilinear_2mn_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]
        lib.build_vaughan_3term_2mn_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp, c_dp, c_dp,
        ]
        lib.compute_c_and_dv_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]
        lib.build_shell_kernel_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_ip, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp,
        ]
        lib.eval_fgb_q1q2_multi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_ip, c_ip,
            ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_dp,
        ]
        lib.analyze_q_bruteforce_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_ip, c_ip, c_ip, c_dp, c_dp,
        ]
        lib.fill_and_sum_f3_cls_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_dp, c_ip, c_dp,
        ]
        lib.verify_f3_cls_err_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp,
        ]
        lib.verify_f3_cls_err_c.restype = ctypes.c_double

        lib.analyze_f_ii_exact_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_int, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.analyze_f_ii_exact_c.restype = ctypes.c_int
        lib.eval_bilinear_batches_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp,
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp,
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.opt_1bdd_adversarial_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_int, c_dp, c_dp,
            ctypes.c_int, c_dp, c_dp, ctypes.c_int,
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, ctypes.c_int,
            c_dp, c_ip, c_dp, c_dp,
            c_dp, c_ip, c_dp, c_dp, c_dp, c_dp,
        ]

        lib.compute_cz_stats_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_double, ctypes.c_double, c_dp]
        lib.build_z_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_dp, c_i32p, ctypes.c_int64]
        lib.verify_linear_spf_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_dp]
        lib.verify_linear_spf_sieve_c.restype = ctypes.c_int
        lib.verify_dirichlet_identities_c.argtypes = [ctypes.c_int, c_i8p, c_dp, c_dp]
        lib.verify_dirichlet_identities_c.restype = ctypes.c_int
        lib.verify_w_farey_major_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i64p, c_i8p, c_i32p]
        lib.verify_w_farey_major_c.restype = ctypes.c_double
        lib.verify_w_periodic_dft_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i8p, c_i32p]
        lib.verify_w_periodic_dft_c.restype = ctypes.c_double
        lib.fft_r2_c.argtypes = [ctypes.c_int, c_dp, c_dp, ctypes.c_int]
        lib.build_major_mask_c.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_double, c_u8p]
        lib.build_major_mask_c.restype = ctypes.c_int
        lib.dft_major_minor_split_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_u8p, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.fft_r2_forward_cached_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp]
        lib.dft_minor_from_spec_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_u8p, c_dp, c_dp]
        lib.build_z_goldbach_indexed_mat_c.argtypes = [
            ctypes.c_int, c_ip, ctypes.c_int, c_ip, ctypes.c_int64, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_w6_goldbach_indexed_mat_c.argtypes = [
            ctypes.c_int, c_ip, ctypes.c_int, c_ip, ctypes.c_int64, ctypes.c_int,
            c_dp, c_i8p, c_i32p, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.analytic_qve_mat_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp]
        lib.analytic_qve_mat_c.restype = ctypes.c_double
        lib.compute_rmt_edge_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_uint64, ctypes.c_int]
        lib.compute_rmt_edge_c.restype = ctypes.c_double
        lib.build_stealth_minor_spike_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_u8p, ctypes.c_double, ctypes.c_int,
            c_dp, c_dp, c_dp, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_mu2_antishift_matched_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i8p, c_u8p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.sub_arrays_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.count_u8_c.argtypes = [ctypes.c_int, c_u8p]
        lib.count_u8_c.restype = ctypes.c_int64
        lib.max_sub_err_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.max_sub_err_c.restype = ctypes.c_double
        lib.fill_f3_vec_2mn_c.argtypes = [ctypes.c_int, c_ip, c_dp]
        lib.max_vaughan3_and_lami_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_ip, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_g_raw_leg_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp,
        ]
        lib.mat_dot_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.mat_dot_c.restype = ctypes.c_double
        lib.eval_sv1_tr2_tr4_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.eval_sv1_tr2_tr4_c.restype = ctypes.c_int
        lib.z_suite_hists_c.argtypes = [
            ctypes.c_int, c_ip, c_dp, ctypes.c_int, c_ip, c_dp,
            ctypes.c_int, c_ip, c_ip, c_dp, c_ip, c_dp, c_dp, c_dp,
        ]
        lib.build_z_suite_arrays_c.argtypes = [
            ctypes.c_int, c_ip, ctypes.c_int, c_ip, c_dp, c_i8p,
            ctypes.c_int, c_dp, c_dp, c_dp,
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp,
            c_dp, ctypes.c_int, c_ip, c_ip, c_ip, c_ip,
            c_dp, c_dp, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip,
            ctypes.c_int, c_dp, c_ip, c_ip, c_ip,
            ctypes.c_int, c_dp, c_ip, c_ip, c_ip,
            ctypes.c_int, c_dp, c_ip, c_ip, c_ip,
            ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_dp,
        ]

        self.lib = lib
        self.max_n_f3 = max_n_f3
        self.max_n_z = max_n_z
        self.pow3 = [3 ** i for i in range(max_n_f3 + 4)]

        lim_f3 = 2 * self.pow3[max_n_f3]
        self.lam_f3 = (ctypes.c_int * lim_f3)()
        self.mu_f3 = (ctypes.c_int8 * lim_f3)()
        self.is_irred_f3 = (ctypes.c_int8 * lim_f3)()
        self.lam_pp_f3 = (ctypes.c_int * lim_f3)()
        lib.build_f3_sieve(max_n_f3, self.lam_f3, self.mu_f3, self.is_irred_f3, self.lam_pp_f3)

        self.is_prime_z = (ctypes.c_int8 * (max_n_z + 1))()
        self.mu_z = (ctypes.c_int8 * (max_n_z + 1))()
        self.lam_z = (ctypes.c_double * (max_n_z + 1))()
        self.phi_lim = 4096
        self.phi_z = (ctypes.c_int32 * (self.phi_lim + 1))()
        lib.build_z_sieve_c(max_n_z, self.is_prime_z, self.mu_z, self.lam_z, self.phi_z, self.phi_lim)

        self._farey_cache: dict[int, dict[str, Any]] = {}
        self._char_table_cache: dict[int, dict[str, Any]] = {}
        self._chi_eval_cache: dict[Any, Any] = {}
        self._add_tbl_cache: dict[int, list[list[int]]] = {}
        self._hayes_cache: dict[int, dict[str, Any]] = {}

    def close(self) -> None:
        if getattr(self, "lib", None) is not None:
            tmpdir = self.lib._tmpdir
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
            tmpdir.cleanup()

    def vec_2mn_lam_c(self, n: int) -> Any:
        M = self.pow3[n]
        out = (ctypes.c_double * M)()
        self.lib.fill_f3_vec_2mn_c(n, self.lam_f3, out)
        return out

    def fft3_c(self, real_vals: Any, n: int, sign: int = 1, imag_vals: Any | None = None) -> tuple[Any, Any]:
        M = self.pow3[n]
        re = (ctypes.c_double * M)()
        if isinstance(real_vals, ctypes.Array):
            ctypes.memmove(re, real_vals, M * 8)
        else:
            re[:] = real_vals
        im = (ctypes.c_double * M)()
        if imag_vals is not None:
            if isinstance(imag_vals, ctypes.Array):
                ctypes.memmove(im, imag_vals, M * 8)
            else:
                im[:] = imag_vals
        self.lib.fft3_ld(re, im, None, None, n, sign)
        return re, im

    def fft3_ld_pair(self, real_vals: Any, n: int, sign: int = 1) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
        M = self.pow3[n]
        rh = (ctypes.c_double * M)()
        if isinstance(real_vals, ctypes.Array):
            ctypes.memmove(rh, real_vals, M * 8)
        else:
            rh[:] = real_vals
        rl = (ctypes.c_double * M)()
        ih = (ctypes.c_double * M)()
        il = (ctypes.c_double * M)()
        self.lib.fft3_ld(rh, ih, rl, il, n, sign)
        return (rh, rl), (ih, il)

    def conv_same_deg_fft(self, f_vals: Any, g_vals: Any, n: int) -> tuple[Any, Any, Any]:
        M = self.pow3[n]
        fc = f_vals if isinstance(f_vals, ctypes.Array) else (ctypes.c_double * M)(*f_vals)
        same_fg = 1 if (f_vals is g_vals) else 0
        gc = fc if same_fg else (g_vals if isinstance(g_vals, ctypes.Array) else (ctypes.c_double * M)(*g_vals))
        out_conv = (ctypes.c_double * M)()
        out_conv_lo = (ctypes.c_double * M)()
        fr = (ctypes.c_double * M)()
        fr_lo = (ctypes.c_double * M)()
        fi = (ctypes.c_double * M)()
        fi_lo = (ctypes.c_double * M)()
        self.lib.conv_fft_ld(n, fc, gc, same_fg, out_conv, out_conv_lo, fr, fr_lo, fi, fi_lo)
        return out_conv, (fr, fr_lo), (fi, fi_lo)

    def get_farey(self, n: int) -> dict[str, Any]:
        if n in self._farey_cache:
            return self._farey_cache[n]
        M = self.pow3[n]
        m_far = n // 2
        deg_q = (ctypes.c_int * M)()
        q_idx = (ctypes.c_int * M)()
        a_idx = (ctypes.c_int * M)()
        aq_idx = (ctypes.c_int * M)()
        beta_idx = (ctypes.c_int * M)()
        b_code = (ctypes.c_int * M)()
        ord_beta = (ctypes.c_int * M)()
        t_np1 = (ctypes.c_int * M)()
        self.lib.farey_dissect_all(
            n, m_far, deg_q, q_idx, a_idx, aq_idx, beta_idx, b_code, ord_beta, t_np1
        )
        res = {
            "n": n, "m_far": m_far, "deg_q": deg_q, "q_idx": q_idx,
            "a_idx": a_idx, "aq_idx": aq_idx, "beta_idx": beta_idx,
            "b_code": b_code, "ord_beta": ord_beta, "t_np1": t_np1,
        }
        self._farey_cache[n] = res
        return res

    def build_shell_kernel_c_arr(self, n: int, f_re_pair: Any, f_im_pair: Any, h_idx: int, allowed_dq: set[int]) -> Any:
        M = self.pow3[n]
        out_w = (ctypes.c_double * M)()
        if not allowed_dq:
            return out_w
        far = self.get_farey(n)
        deg_q = far["deg_q"]
        if isinstance(f_re_pair, tuple):
            rh, rl = f_re_pair
            ih, il = f_im_pair
        else:
            rh, rl = f_re_pair, None
            ih, il = f_im_pair, None
        dq_lo, dq_hi = min(allowed_dq), max(allowed_dq)
        assert allowed_dq == set(range(dq_lo, dq_hi + 1)), allowed_dq
        max_im = ctypes.c_double(0.0)
        self.lib.build_shell_kernel_c(
            n, rh, rl, ih, il, deg_q, h_idx, dq_lo, dq_hi, out_w, ctypes.byref(max_im)
        )
        assert max_im.value < 1e-10, (n, max_im.value)
        return out_w

    def build_f_ii_matrix(self, n: int, d_u: int, d_v: int, w_phys: Any) -> Any:
        M = self.pow3[n]
        nu, nv = self.pow3[d_u], self.pow3[d_v]
        w_c = w_phys if isinstance(w_phys, ctypes.Array) else (ctypes.c_double * M)(*w_phys)
        f_mat = (ctypes.c_double * (nu * nv))()
        self.lib.build_f_ii_matrix_c(n, d_u, d_v, w_c, f_mat)
        return f_mat

    def build_f_all_primal(self, n: int, d_u: int, d_v: int, h_low: int, f_2mn: Any) -> Any:
        M = self.pow3[n]
        nu, nv = self.pow3[d_u], self.pow3[d_v]
        fc = f_2mn if isinstance(f_2mn, ctypes.Array) else (ctypes.c_double * M)(*f_2mn)
        f_mat = (ctypes.c_double * (nu * nv))()
        self.lib.build_f_all_primal_c(n, d_u, d_v, h_low, fc, f_mat)
        return f_mat

    def analyze_mat(self, nu: int, nv: int, f_mat: Any, k_top: int = 6) -> dict[str, Any]:
        assert nu <= nv
        k_use = min(k_top, nu)
        sv = (ctypes.c_double * nu)()
        u_top = (ctypes.c_double * (k_use * nu))()
        v_top = (ctypes.c_double * (k_use * nv))()
        metrics = (ctypes.c_double * 9)()
        rc = self.lib.analyze_f_ii_exact_c(nu, nv, f_mat, k_use, sv, u_top, v_top, metrics)
        assert rc == 0, f"tqli failed rc={rc}"
        tr2, tr4, dboth, du_val, dv_val, dtot, offd, eig_res, row_diag4 = [float(metrics[i]) for i in range(9)]
        assert eig_res < 1e-4 if nu > 1024 else eig_res < 1e-9, f"Eig residual too large: {eig_res}"
        sv_list = [float(sv[i]) for i in range(nu)]
        if tr2 > 1e-12 and nu <= 1024:
            assert abs(sum(s * s for s in sv_list) - tr2) <= 1e-8 * tr2
            assert abs(sum(s ** 4 for s in sv_list) - tr4) <= 1e-7 * tr4
        sv1 = sv_list[0]
        sv2 = sv_list[1] if nu > 1 else 0.0
        mp_edge = math.sqrt(max(0.0, tr2)) * (1.0 / math.sqrt(nu) + 1.0 / math.sqrt(nv))
        mp_tr4 = (tr2 ** 2) * (1.0 / nu + 1.0 / nv)
        return {
            "nu": nu, "nv": nv, "f_mat": f_mat, "k_top": k_use,
            "sv": sv_list, "sv1": sv1, "sv2": sv2, "mp_edge": mp_edge,
            "op_mp": sv1 / max(1e-15, mp_edge) if tr2 > 1e-18 else 0.0,
            "tr2": tr2, "tr4": tr4, "mp_tr4": mp_tr4,
            "tr4_mp": tr4 / max(1e-15, mp_tr4) if tr2 > 1e-18 else 0.0,
            "diag_both": dboth, "diag_u": du_val, "diag_v": dv_val,
            "diag_tot": dtot, "off_diag": offd, "row_diag4": row_diag4,
            "u_top": u_top, "v_top": v_top,
        }

    def get_char_table(self, q_idx: int) -> dict[str, Any]:
        if q_idx in self._char_table_cache:
            return self._char_table_cache[q_idx]
        q_poly = int_to_poly(q_idx)
        d = len(q_poly) - 1
        q_size = self.pow3[d]
        phi = q_size - 1
        facs = []
        rem = phi
        f = 2
        while f * f <= rem:
            if rem % f == 0:
                facs.append(f)
                while rem % f == 0:
                    rem //= f
            f += 1
        if rem > 1:
            facs.append(rem)
        gen = None
        for cand_i in range(2, q_size):
            cand = int_to_poly(cand_i)
            if all(poly_pow_mod(cand, phi // pf, q_poly) != (1,) for pf in facs):
                gen = cand
                break
        assert gen is not None
        dlog = [-1] * q_size
        cur: Poly = (1,)
        for k in range(phi):
            dlog[poly_to_int(cur)] = k
            cur = poly_mod(poly_mul(cur, gen), q_poly)
        omegas = [cmath.exp(2j * math.pi * k / phi) for k in range(phi)]
        res = {"q_idx": q_idx, "q_poly": q_poly, "deg": d, "phi": phi, "q_size": q_size, "dlog": dlog, "omegas": omegas}
        self._char_table_cache[q_idx] = res
        return res

    def get_hayes_group(self, m: int) -> dict[str, Any]:
        if m in self._hayes_cache:
            return self._hayes_cache[m]
        N = self.pow3[m]
        if m == 0:
            res = {"m": 0, "N": 1, "gens": [], "dlogs": {(): ()}, "t_tuples": [()]}
            self._hayes_cache[m] = res
            return res

        def mul_g(g: tuple[int, ...], h: tuple[int, ...]) -> tuple[int, ...]:
            r = [0] * (m + 1)
            g0 = (1,) + g
            h0 = (1,) + h
            for i in range(m + 1):
                gi = g0[i]
                if gi:
                    for j in range(m + 1 - i):
                        r[i + j] += gi * h0[j]
            return tuple(x % 3 for x in r[1:])

        gens = []
        for k in range(1, m + 1):
            if k % 3 != 0:
                e = 1
                while (3 ** e) * k <= m:
                    e += 1
                gk = tuple(1 if i == k else 0 for i in range(1, m + 1))
                gens.append((k, 3 ** e, gk))

        dlogs: dict[tuple[int, ...], tuple[int, ...]] = {tuple([0] * m): tuple([0] * len(gens))}
        for gi, (_k, ord_k, gk) in enumerate(gens):
            new_dlogs: dict[tuple[int, ...], tuple[int, ...]] = {}
            pwr = tuple([0] * m)
            for c in range(ord_k):
                for g, dl in dlogs.items():
                    ng = mul_g(g, pwr)
                    ndl = list(dl)
                    ndl[gi] = c
                    new_dlogs[ng] = tuple(ndl)
                pwr = mul_g(pwr, gk)
            dlogs = new_dlogs
        assert len(dlogs) == N
        from itertools import product
        t_tuples = list(product(*[range(ord_k) for _, ord_k, _ in gens]))
        res = {"m": m, "N": N, "gens": gens, "dlogs": dlogs, "t_tuples": t_tuples}
        self._hayes_cache[m] = res
        return res


def singular_series_f3(eng: DualEngine, n: int, h_low_idx: int) -> float:
    M = eng.pow3[n]
    h_poly = int_to_poly(M + h_low_idx)
    s = 1.0
    for d in range(1, min(n - 1, 6) + 1):
        qd = float(eng.pow3[d])
        for p_idx in range(eng.pow3[d], 2 * eng.pow3[d]):
            if not eng.is_irred_f3[p_idx]:
                continue
            _, rem = poly_divmod(h_poly, int_to_poly(p_idx))
            s *= (qd / (qd - 1.0)) if not rem else ((qd * (qd - 2.0)) / ((qd - 1.0) ** 2))
    return s


def pick_generic_irred_targets(eng: DualEngine, n: int, max_count: int = 12) -> list[dict[str, Any]]:
    M = eng.pow3[n]
    irreds = [x for x in range(M) if eng.is_irred_f3[M + x]]
    chosen = irreds if len(irreds) <= max_count else [irreds[int(i * len(irreds) / max_count)] for i in range(max_count)]
    out = [{"h_idx": h, "poly": int_to_poly(M + h), "ss": singular_series_f3(eng, n, h)} for h in chosen]
    out.sort(key=lambda r: r["ss"])
    return out


# ---------------------------------------------------------------------------
# Section 2: F_3[T] & Z (W=1 & W=6, q=2..47) Adversary Suites & Auditing
# ---------------------------------------------------------------------------

def hayes_level(hg: dict[str, Any], t: tuple[int, ...]) -> int:
    m = hg["m"]
    for ell in range(m + 1):
        ok = True
        for (k, ord_k, _), ti in zip(hg["gens"], t):
            e_l = 0
            while k * (3 ** e_l) <= ell:
                e_l += 1
            e_tot = round(math.log(ord_k, 3))
            if e_tot > e_l and (ti % (3 ** (e_tot - e_l))) != 0:
                ok = False
                break
        if ok:
            return ell
    return m


def eval_hayes_on_deg(hg_ref: dict[str, Any], t_ref: tuple[int, ...], deg_d: int, pow3: list[int]) -> list[complex]:
    m_ref = hg_ref["m"]
    Nd = pow3[deg_d]
    gens = hg_ref["gens"]
    dlogs = hg_ref["dlogs"]
    out = [0j] * Nd
    for i in range(Nd):
        A = int_to_poly(Nd + i)
        la = len(A)
        gt = tuple((A[deg_d - j] if (j <= deg_d and deg_d - j < la) else 0) for j in range(1, m_ref + 1))
        dl = dlogs[gt]
        ang = 2.0 * math.pi * sum(ti * ci / ord_k for ti, ci, (_k, ord_k, _gk) in zip(t_ref, dl, gens))
        out[i] = complex(math.cos(ang), math.sin(ang))
    return out


def eval_chi_on_deg(eng: DualEngine, q_idx: int, k_pow: int, deg_m: int) -> list[complex]:
    key = (q_idx, k_pow, deg_m)
    if key in eng._chi_eval_cache:
        return eng._chi_eval_cache[key]
    ct = eng.get_char_table(q_idx)
    q_poly = ct["q_poly"]
    phi = ct["phi"]
    dlog = ct["dlog"]
    omegas = ct["omegas"]
    nm = eng.pow3[deg_m]
    d_q = ct["deg"]
    if deg_m <= 10 and d_q <= 6:
        rem_key = (-999, q_idx, deg_m)
        if rem_key not in eng._chi_eval_cache:
            n_lo = deg_m // 2
            m_lo = eng.pow3[n_lo]
            m_hi = eng.pow3[deg_m - n_lo]
            t_rems = [poly_to_int(poly_mod((0,) * k + (1,), q_poly)) for k in range(deg_m + 1)]
            rem_lo = [0] * m_lo
            for xl in range(m_lo):
                acc: Poly = ()
                t = xl
                for k in range(n_lo):
                    c = t % 3
                    if c:
                        trp = int_to_poly(t_rems[k])
                        acc = poly_add(acc, trp if c == 1 else tuple((2 * v) % 3 for v in trp))
                    t //= 3
                rem_lo[xl] = poly_to_int(acc)
            lead_p = int_to_poly(t_rems[deg_m])
            rem_hi = [0] * m_hi
            for xh in range(m_hi):
                acc = lead_p
                t = xh
                for k in range(n_lo, deg_m):
                    c = t % 3
                    if c:
                        trp = int_to_poly(t_rems[k])
                        acc = poly_add(acc, trp if c == 1 else tuple((2 * v) % 3 for v in trp))
                    t //= 3
                rem_hi[xh] = poly_to_int(acc)
            q_sz = ct["q_size"]
            if d_q not in eng._add_tbl_cache:
                eng._add_tbl_cache[d_q] = [[poly_to_int(poly_add(int_to_poly(a), int_to_poly(b))) for b in range(q_sz)] for a in range(q_sz)]
            add_tbl = eng._add_tbl_cache[d_q]
            dlogs_all = [-1] * nm
            idx = 0
            for xh in range(m_hi):
                row_a = add_tbl[rem_hi[xh]]
                for xl in range(m_lo):
                    rem = row_a[rem_lo[xl]]
                    if rem:
                        dlogs_all[idx] = dlog[rem]
                    idx += 1
            eng._chi_eval_cache[rem_key] = dlogs_all
        dlogs_all = eng._chi_eval_cache[rem_key]
        out = [omegas[(k_pow * dl) % phi] if dl >= 0 else 0j for dl in dlogs_all]
        eng._chi_eval_cache[key] = out
        return out
    out = [0j] * nm
    for i in range(nm):
        rem = poly_to_int(poly_mod(int_to_poly(nm + i), q_poly))
        if rem:
            out[i] = omegas[(k_pow * dlog[rem]) % phi]
    eng._chi_eval_cache[key] = out
    return out


def build_f3_adversary_suite(eng: DualEngine, n: int, d_u: int, d_v: int) -> dict[str, Any]:
    nu, nv = eng.pow3[d_u], eng.pow3[d_v]
    m_far = n // 2
    real_items: list[dict[str, Any]] = []
    cpx_items: list[dict[str, Any]] = []

    def add_real(name: str, cat: str, au: list[float], bv: list[float], deg_q: int = 0) -> None:
        real_items.append({"name": name, "cat": cat, "au": au, "bv": bv, "deg_q": deg_q})

    def add_cpx(name: str, cat: str, au: list[complex], bv: list[complex], deg_q: int = 0) -> None:
        cpx_items.append({"name": name, "cat": cat, "au": au, "bv": bv, "deg_q": deg_q})

    lam_u = [float(eng.lam_f3[nu + i]) for i in range(nu)]
    lam_v = [float(eng.lam_f3[nv + j]) for j in range(nv)]
    mu_u = [float(eng.mu_f3[nu + i]) for i in range(nu)]
    mu_v = [float(eng.mu_f3[nv + j]) for j in range(nv)]
    add_real("TRUE:Lam*Lam", "TRUE", lam_u, lam_v)
    add_real("TRUE:mu*mu", "TRUE", mu_u, mu_v)

    hg_u = eng.get_hayes_group(d_u)
    hayes_by_ell: dict[int, tuple[list[complex], list[complex], list[float], list[float]]] = {}
    for ell in range(1, d_u + 1):
        picked = None
        for t in hg_u["t_tuples"]:
            if hayes_level(hg_u, t) == ell:
                hu = eval_hayes_on_deg(hg_u, t, d_u, eng.pow3)
                if max(abs(z.imag) for z in hu) > 1e-6:
                    hv = eval_hayes_on_deg(hg_u, t, d_v, eng.pow3)
                    picked = (t, hu, hv)
                    break
        assert picked is not None
        _, hu, hv = picked
        mx_u = max(abs(z.imag) for z in hu)
        mx_v = max(abs(z.imag) for z in hv)
        su = [z.imag / mx_u for z in hu]
        sv = [z.imag / mx_v for z in hv]
        cu = [z.real for z in hu]
        cv = [z.real for z in hv]
        hayes_by_ell[ell] = (hu, hv, su, sv)
        add_real(f"xi_{ell}_sin", "Hayes", su, sv)
        add_real(f"xi_{ell}_cos", "Hayes", cu, cv)
        add_cpx(f"xi_{ell}_cpx", "Hayes", hu, hv)

    irreds_by_dq = {
        dq: [qi for qi in range(eng.pow3[dq], 2 * eng.pow3[dq]) if eng.is_irred_f3[qi]]
        for dq in range(1, m_far + 1)
    }

    def get_chi(qi: int, k_pow: int) -> tuple[list[complex], list[complex]]:
        return eval_chi_on_deg(eng, qi, k_pow, d_u), eval_chi_on_deg(eng, qi, k_pow, d_v)

    for dq in range(1, m_far + 1):
        for idx_q, qi in enumerate(irreds_by_dq[dq]):
            if dq >= 4 and idx_q >= 4:
                continue
            phi = eng.pow3[dq] - 1
            cu, cv = get_chi(qi, phi // 2)
            qname = poly_to_str(int_to_poly(qi))
            cat = "chi_T" if (dq == 1 and qi == 4) else f"chi_d{dq}_o2"
            lbl = "chi_T" if (dq == 1 and qi == 4) else f"chi_d{dq}[{qname}]_o2"
            add_real(lbl, cat, [z.real for z in cu], [z.real for z in cv], deg_q=dq)
            if dq >= 2 and (dq == 2 or idx_q < 2):
                k_list = list(range(1, phi // 2)) if dq == 2 else [1, max(1, phi // 4)]
                for kp in sorted(set(k_list)):
                    if kp == phi // 2 or kp <= 0:
                        continue
                    ord_c = phi // math.gcd(phi, kp)
                    zu, zv = get_chi(qi, kp)
                    add_cpx(f"chi_d{dq}[{qname}]_o{ord_c}", f"chi_d{dq}_hi", zu, zv, deg_q=dq)
                    add_cpx(f"chi_d{dq}[{qname}]_o{ord_c}_conj", f"chi_d{dq}_hi", zu, [z.conjugate() for z in zv], deg_q=dq)

    for qi in (3, 4, 5):
        cu, cv = get_chi(qi, 1)
        qname = poly_to_str(int_to_poly(qi))
        for ell in range(1, d_u + 1):
            hu, hv, su, sv = hayes_by_ell[ell]
            nm = f"chi_T*sin_xi{ell}" if qi == 4 else f"chi[{qname}]*sin_xi{ell}"
            add_real(nm, "RayClass", [c.real * s for c, s in zip(cu, su)], [c.real * s for c, s in zip(cv, sv)])
            add_cpx(f"chi[{qname}]*xi{ell}", "RayClass", [c * h for c, h in zip(cu, hu)], [c * h for c, h in zip(cv, hv)])

    nr, nc = len(real_items), len(cpx_items)
    ra_flat = (ctypes.c_double * (nr * nu))()
    rb_flat = (ctypes.c_double * (nr * nv))()
    for s, it in enumerate(real_items):
        ra_flat[s * nu:(s + 1) * nu] = it["au"]
        rb_flat[s * nv:(s + 1) * nv] = it["bv"]
        it["scale"] = max(1e-12, max(abs(x) for x in it["au"]) * max(abs(x) for x in it["bv"]))

    ca_re = (ctypes.c_double * (nc * nu))()
    ca_im = (ctypes.c_double * (nc * nu))()
    cb_re = (ctypes.c_double * (nc * nv))()
    cb_im = (ctypes.c_double * (nc * nv))()
    for s, it in enumerate(cpx_items):
        ca_re[s * nu:(s + 1) * nu] = [z.real for z in it["au"]]
        ca_im[s * nu:(s + 1) * nu] = [z.imag for z in it["au"]]
        cb_re[s * nv:(s + 1) * nv] = [z.real for z in it["bv"]]
        cb_im[s * nv:(s + 1) * nv] = [z.imag for z in it["bv"]]
        it["scale"] = max(1e-12, max(abs(z) for z in it["au"]) * max(abs(z) for z in it["bv"]))

    return {
        "n": n, "d_u": d_u, "d_v": d_v, "nu": nu, "nv": nv,
        "real_items": real_items, "cpx_items": cpx_items,
        "nr": nr, "nc": nc, "ra_flat": ra_flat, "rb_flat": rb_flat,
        "ca_re": ca_re, "ca_im": ca_im, "cb_re": cb_re, "cb_im": cb_im,
    }


def run_f3_adversary_audit(
    eng: DualEngine, f_mat: Any, suite: dict[str, Any], st: dict[str, Any], d_0: int,
    n_rand_real: int = 24, n_rand_cpx: int = 12
) -> dict[str, Any]:
    nu, nv = suite["nu"], suite["nv"]
    nr, nc = suite["nr"], suite["nc"]
    r_abs = (ctypes.c_double * nr)()
    r_ray = (ctypes.c_double * nr)()
    c_abs = (ctypes.c_double * nc)()
    c_ray = (ctypes.c_double * nc)()
    eng.lib.eval_bilinear_batches_c(
        nu, nv, f_mat, nr, suite["ra_flat"], suite["rb_flat"], r_abs, r_ray,
        nc, suite["ca_re"], suite["ca_im"], suite["cb_re"], suite["cb_im"], c_abs, c_ray,
    )

    M_tot = eng.pow3[suite["n"]]
    chi_gt_d0 = (0.0, "")
    xi_ell_max = (0.0, "")
    chiT_sin_xi1 = 0.0
    rayclass_max = (0.0, "")

    for s, it in enumerate(suite["real_items"]):
        v = float(r_abs[s]) / it["scale"]
        if it["deg_q"] > d_0 and v > chi_gt_d0[0]:
            chi_gt_d0 = (v, it["name"])
        if it["cat"] == "Hayes" and v > xi_ell_max[0]:
            xi_ell_max = (v, it["name"])
        if it["name"] == "chi_T*sin_xi1":
            chiT_sin_xi1 = v
        if it["cat"] == "RayClass" and v > rayclass_max[0]:
            rayclass_max = (v, it["name"])

    for s, it in enumerate(suite["cpx_items"]):
        v = float(c_abs[s]) / it["scale"]
        if it["deg_q"] > d_0 and v > chi_gt_d0[0]:
            chi_gt_d0 = (v, it["name"])
        if it["cat"] == "Hayes" and v > xi_ell_max[0]:
            xi_ell_max = (v, it["name"])
        if it["cat"] == "RayClass" and v > rayclass_max[0]:
            rayclass_max = (v, it["name"])

    k_sv = min(4, st["k_top"])
    r_order = sorted(range(nr), key=lambda s: float(r_abs[s]), reverse=True)
    r_seed_idx = r_order[:min(20, nr)]
    for s, it in enumerate(suite["real_items"]):
        if it["cat"] == "TRUE" and s not in r_seed_idx:
            r_seed_idx.append(s)
    nr_seed = len(r_seed_idx)
    rs_a = (ctypes.c_double * (nr_seed * nu))()
    rs_b = (ctypes.c_double * (nr_seed * nv))()
    for pos, s in enumerate(r_seed_idx):
        ctypes.memmove(ctypes.byref(rs_a, pos * nu * 8), ctypes.byref(suite["ra_flat"], s * nu * 8), nu * 8)
        ctypes.memmove(ctypes.byref(rs_b, pos * nv * 8), ctypes.byref(suite["rb_flat"], s * nv * 8), nv * 8)

    c_order = sorted(range(nc), key=lambda s: float(c_abs[s]), reverse=True)
    c_seed_idx = c_order[:min(20, nc)]
    nc_seed = len(c_seed_idx)
    cs_ar = (ctypes.c_double * (nc_seed * nu))()
    cs_am = (ctypes.c_double * (nc_seed * nu))()
    cs_br = (ctypes.c_double * (nc_seed * nv))()
    cs_bm = (ctypes.c_double * (nc_seed * nv))()
    for pos, s in enumerate(c_seed_idx):
        ctypes.memmove(ctypes.byref(cs_ar, pos * nu * 8), ctypes.byref(suite["ca_re"], s * nu * 8), nu * 8)
        ctypes.memmove(ctypes.byref(cs_am, pos * nu * 8), ctypes.byref(suite["ca_im"], s * nu * 8), nu * 8)
        ctypes.memmove(ctypes.byref(cs_br, pos * nv * 8), ctypes.byref(suite["cb_re"], s * nv * 8), nv * 8)
        ctypes.memmove(ctypes.byref(cs_bm, pos * nv * 8), ctypes.byref(suite["cb_im"], s * nv * 8), nv * 8)

    best_real = ctypes.c_double(0.0)
    best_r_idx = ctypes.c_int(0)
    opt_ra = (ctypes.c_double * nu)()
    opt_rb = (ctypes.c_double * nv)()
    best_cpx = ctypes.c_double(0.0)
    best_c_idx = ctypes.c_int(0)
    opt_car = (ctypes.c_double * nu)()
    opt_cam = (ctypes.c_double * nu)()
    opt_cbr = (ctypes.c_double * nv)()
    opt_cbm = (ctypes.c_double * nv)()

    eng.lib.opt_1bdd_adversarial_c(
        nu, nv, f_mat, k_sv, st["u_top"], st["v_top"],
        nr_seed, rs_a, rs_b, n_rand_real,
        nc_seed, cs_ar, cs_am, cs_br, cs_bm, n_rand_cpx,
        ctypes.byref(best_real), ctypes.byref(best_r_idx), opt_ra, opt_rb,
        ctypes.byref(best_cpx), ctypes.byref(best_c_idx), opt_car, opt_cam, opt_cbr, opt_cbm,
    )
    return {
        "best_real": float(best_real.value),
        "best_cpx": float(best_cpx.value),
        "chi_gt_d0_norm": chi_gt_d0[0] / M_tot,
        "chi_gt_d0_name": chi_gt_d0[1],
        "xi_ell_norm": xi_ell_max[0] / M_tot,
        "chiT_sin_xi1_norm": chiT_sin_xi1 / M_tot,
        "rayclass_norm": rayclass_max[0] / M_tot,
    }


def _build_pp_chars(p: int, pe: int) -> list[tuple[Any, bool]]:
    if p == 2:
        if pe == 2:
            return [((lambda x: (1.0 + 0j) if (x % 2) else 0j), False)]
        if pe == 4:
            return [((lambda x: (1.0 + 0j if x % 4 == 1 else -1.0 + 0j) if (x % 2) else 0j), True)]
        half = pe // 4
        tab: dict[int, tuple[int, int]] = {}
        for a in (0, 1):
            cur = 1 if a == 0 else pe - 1
            for b in range(half):
                tab[cur % pe] = (a, b)
                cur = (cur * 5) % pe
        out_p2 = []
        for ca in (0, 1):
            for cb in range(half):
                is_prim = (cb % 2 == 1)

                def mk_p2(ca_: int = ca, cb_: int = cb, tab_: dict[int, tuple[int, int]] = tab, pe_: int = pe, h_: int = half) -> Any:
                    def fn(x: int) -> complex:
                        xm = x % pe_
                        if xm % 2 == 0:
                            return 0j
                        a, b = tab_[xm]
                        return ((-1) ** (ca_ * a)) * cmath.exp(2j * math.pi * cb_ * b / h_)
                    return fn

                out_p2.append((mk_p2(), is_prim))
        return out_p2
    phi = (pe // p) * (p - 1)
    g = next(gg for gg in range(2, pe) if math.gcd(gg, pe) == 1 and len({pow(gg, k, pe) for k in range(phi)}) == phi)
    tab_o: dict[int, int] = {}
    cur = 1
    for k in range(phi):
        tab_o[cur] = k
        cur = (cur * g) % pe
    out_o = []
    for c in range(phi):
        is_prim = (pe == p and c != 0) or (pe > p and c % p != 0)

        def mk_o(c_: int = c, tab_: dict[int, int] = tab_o, pe_: int = pe, phi_: int = phi) -> Any:
            def fn(x: int) -> complex:
                xm = x % pe_
                if math.gcd(xm, pe_) != 1:
                    return 0j
                return cmath.exp(2j * math.pi * c_ * tab_[xm] / phi_)
            return fn

        out_o.append((mk_o(), is_prim))
    return out_o


def get_dirichlet_probes_mod_q(q: int) -> list[tuple[str, Any, bool]]:
    """Return all relevant 1-bounded character/parity probes mod q (q >= 2), covering q = 2 (mod 4) too."""
    tmp = q
    pp_list: list[tuple[int, int]] = []
    for d in range(2, q + 1):
        if tmp % d == 0:
            pe = 1
            while tmp % d == 0:
                tmp //= d
                pe *= d
            pp_list.append((d, pe))

    out: list[tuple[str, Any, bool]] = []
    # 1. Primitive characters (or parity-twisted (-1)^x * chi_{q/2} when q == 2 mod 4)
    has_2_single = any(p == 2 and pe == 2 for p, pe in pp_list)
    if has_2_single:
        odd_pp = [(p, pe) for p, pe in pp_list if p != 2]
        char_prod: list[Any] = [lambda x: -1.0 + 0j if (x & 1) else 1.0 + 0j]
        for p, pe in odd_pp:
            pcs = [fn for fn, pr in _build_pp_chars(p, pe) if pr]
            nxt = []
            for f0 in char_prod:
                for f1 in pcs:
                    nxt.append(lambda x, a=f0, b=f1: a(x) * b(x))
            char_prod = nxt
        for ci, fn in enumerate(char_prod[:4]):
            out.append((f"chi{q}_tw{ci}", fn, True))
    else:
        char_prod = [lambda x: 1.0 + 0j]
        for p, pe in pp_list:
            pcs = [fn for fn, pr in _build_pp_chars(p, pe) if pr]
            if not pcs:
                char_prod = []
                break
            nxt = []
            for f0 in char_prod:
                for f1 in pcs:
                    nxt.append(lambda x, a=f0, b=f1: a(x) * b(x))
            char_prod = nxt
        max_keep = len(char_prod) if q <= 13 else 4
        for ci, fn in enumerate(char_prod[:max_keep]):
            out.append((f"chi{q}_{ci}", fn, False))

    # 2. Mean-centered coprime indicator (catches q | N divisor hole for any q)
    out.append((f"ind0_{q}", (lambda x, q_=q: 1.0 + 0j if math.gcd(x, q_) == 1 else 0j), True))
    return out


def build_z_indexed_adversary_suite(
    eng: DualEngine, u_coords: list[int], v_coords: list[int],
    wu_list: list[float], wv_list: list[float],
) -> dict[str, Any]:
    """
    Build Z adversary suite on arbitrary coordinates (u_coords, v_coords) supporting W=1 and W=6:
      - TRUE: Lam*Lam, mu*mu, Const_1*1
      - Full q = 2..47 Dirichlet residual scan (primitive chi_q, parity-twisted mod 2m, & centered ind_0)
      - Legendre primes up to 281 (covering q > N^{1/3} even at N = 16.77M)
      - Archimedean a^{it}, Phase_Lin, Phase_Quad, RayClass_Z
    """
    nu, nv = len(u_coords), len(v_coords)
    real_items: list[dict[str, Any]] = []
    cpx_items: list[dict[str, Any]] = []

    def add_r_meta(name: str, cat: str, q_mod: int = 0, w_sup: float = 1.0) -> int:
        idx = len(real_items)
        real_items.append({"name": name, "cat": cat, "q_mod": q_mod, "w_sup": w_sup, "scale": 1.0})
        return idx

    def add_c_meta(name: str, cat: str, q_mod: int = 0, w_sup: float = 1.0) -> int:
        idx = len(cpx_items)
        cpx_items.append({"name": name, "cat": cat, "q_mod": q_mod, "w_sup": w_sup, "scale": 1.0})
        return idx

    u_c = (ctypes.c_int * nu)(*u_coords)
    v_c = (ctypes.c_int * nv)(*v_coords)
    wu_c = (ctypes.c_double * nu)(*wu_list)
    wv_c = (ctypes.c_double * nv)(*wv_list)
    leg_primes = (53, 59, 61, 67, 71, 79, 89, 101, 131, 149, 179, 197, 229, 257, 281)
    n_lp = len(leg_primes)
    lp_c = (ctypes.c_int * n_lp)(*leg_primes)
    cu_h = (ctypes.c_int * (48 * 48))()
    wu_h = (ctypes.c_double * (48 * 48))()
    cv_h = (ctypes.c_int * (48 * 48))()
    wv_h = (ctypes.c_double * (48 * 48))()
    su0_h = (ctypes.c_double * n_lp)()
    sv0_h = (ctypes.c_double * n_lp)()
    eng.lib.z_suite_hists_c(nu, u_c, wu_c, nv, v_c, wv_c, n_lp, lp_c, cu_h, wu_h, cv_h, wv_h, su0_h, sv0_h)

    add_r_meta("TRUE:Lam*Lam", "TRUE")
    add_r_meta("TRUE:mu*mu", "TRUE")
    add_r_meta("Const_1*1", "Const")

    tab_r_buf: list[float] = []
    rmod_s: list[int] = []
    rmod_q: list[int] = []
    rmod_offu: list[int] = []
    rmod_offv: list[int] = []

    tab_cr_buf: list[float] = []
    tab_cm_buf: list[float] = []
    cmod_s: list[int] = []
    cmod_q: list[int] = []
    cmod_offu: list[int] = []
    cmod_offv: list[int] = []
    cmod_conj: list[int] = []

    chi_rep_off: dict[int, tuple[int, int]] = {}

    for q in range(2, 48):
        base = q * 48
        cnt_u = [cu_h[base + r] for r in range(q)]
        cnt_v = [cv_h[base + r] for r in range(q)]
        mu_r = [wu_h[base + r] for r in range(q)]
        mv_r = [wv_h[base + r] for r in range(q)]
        probes = get_dirichlet_probes_mod_q(q)
        for ci, (pname, fn, center_flag) in enumerate(probes):
            tab_q = [fn(r) for r in range(q)]
            is_real_q = max(abs(z.imag) for z in tab_q) < 1e-12
            if is_real_q:
                tab_r = [z.real for z in tab_q]
                if center_flag:
                    mu_v_u = sum(cnt_u[r] * tab_r[r] for r in range(q)) / nu
                    mu_v_v = sum(cnt_v[r] * tab_r[r] for r in range(q)) / nv
                    tu = [x - mu_v_u for x in tab_r]
                    tv = [x - mu_v_v for x in tab_r]
                    mx_u = max((abs(tu[r]) for r in range(q) if cnt_u[r] > 0), default=0.0)
                    mx_v = max((abs(tv[r]) for r in range(q) if cnt_v[r] > 0), default=0.0)
                    if mx_u < 1e-12 or mx_v < 1e-12:
                        continue
                    ws = max(1e-12, sum(abs(tu[r]) * mu_r[r] for r in range(q)) * sum(abs(tv[r]) * mv_r[r] for r in range(q)))
                    off_u = len(tab_r_buf); tab_r_buf.extend(tu)
                    off_v = len(tab_r_buf); tab_r_buf.extend(tv)
                else:
                    ws = max(1e-12, sum(abs(tab_r[r]) * mu_r[r] for r in range(q)) * sum(abs(tab_r[r]) * mv_r[r] for r in range(q)))
                    off_u = len(tab_r_buf); tab_r_buf.extend(tab_r)
                    off_v = off_u
                sr = add_r_meta(pname, "chi_q2_47", q_mod=q, w_sup=ws)
                rmod_s.append(sr); rmod_q.append(q); rmod_offu.append(off_u); rmod_offv.append(off_v)
                if q in (3, 5, 7, 13, 29) and ci == 0:
                    cu_off = len(tab_cr_buf)
                    tab_cr_buf.extend(tab_r_buf[off_u:off_u + q]); tab_cm_buf.extend([0.0] * q)
                    if off_v == off_u:
                        cv_off = cu_off
                    else:
                        cv_off = len(tab_cr_buf)
                        tab_cr_buf.extend(tab_r_buf[off_v:off_v + q]); tab_cm_buf.extend([0.0] * q)
                    chi_rep_off[q] = (cu_off, cv_off)
            else:
                if center_flag:
                    mu_v_u = sum(cnt_u[r] * tab_q[r] for r in range(q)) / nu
                    mu_v_v = sum(cnt_v[r] * tab_q[r] for r in range(q)) / nv
                    tu_c = [z - mu_v_u for z in tab_q]
                    tv_c = [z - mu_v_v for z in tab_q]
                    mx_u = max((abs(tu_c[r]) for r in range(q) if cnt_u[r] > 0), default=0.0)
                    mx_v = max((abs(tv_c[r]) for r in range(q) if cnt_v[r] > 0), default=0.0)
                    if mx_u < 1e-12 or mx_v < 1e-12:
                        continue
                    ws = max(1e-12, sum(abs(tu_c[r]) * mu_r[r] for r in range(q)) * sum(abs(tv_c[r]) * mv_r[r] for r in range(q)))
                    off_u = len(tab_cr_buf); tab_cr_buf.extend(z.real for z in tu_c); tab_cm_buf.extend(z.imag for z in tu_c)
                    off_v = len(tab_cr_buf); tab_cr_buf.extend(z.real for z in tv_c); tab_cm_buf.extend(z.imag for z in tv_c)
                else:
                    abs_q = [abs(z) for z in tab_q]
                    ws = max(1e-12, sum(abs_q[r] * mu_r[r] for r in range(q)) * sum(abs_q[r] * mv_r[r] for r in range(q)))
                    off_u = len(tab_cr_buf); tab_cr_buf.extend(z.real for z in tab_q); tab_cm_buf.extend(z.imag for z in tab_q)
                    off_v = off_u
                sp = add_c_meta(f"{pname}_prod", "chi_q2_47", q_mod=q, w_sup=ws)
                sq = add_c_meta(f"{pname}_quot", "chi_q2_47", q_mod=q, w_sup=ws)
                cmod_s.append(sp); cmod_q.append(q); cmod_offu.append(off_u); cmod_offv.append(off_v); cmod_conj.append(1)
                cmod_s.append(sq); cmod_q.append(q); cmod_offu.append(off_u); cmod_offv.append(off_v); cmod_conj.append(0)
                if q in (3, 5, 7, 13, 29) and ci == 0:
                    chi_rep_off[q] = (off_u, off_v)

    tot_wu = sum(wu_list)
    tot_wv = sum(wv_list)
    for pi, p in enumerate(leg_primes):
        tab_p = [0.0 if r == 0 else (1.0 if pow(r, (p - 1) // 2, p) == 1 else -1.0) for r in range(p)]
        off_p = len(tab_r_buf)
        tab_r_buf.extend(tab_p)
        ws = max(1e-12, (tot_wu - float(su0_h[pi])) * (tot_wv - float(sv0_h[pi])))
        sr = add_r_meta(f"leg_{p}", "chi_q>47", q_mod=p, w_sup=ws)
        rmod_s.append(sr); rmod_q.append(p); rmod_offu.append(off_p); rmod_offv.append(off_p)

    M_ref = max(nu, nv)
    t_list = sorted(set([1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 150.0, round(M_ref ** 0.55, 2), float(nu), float(nv)]))
    ait_sr: list[int] = []
    ait_sp: list[int] = []
    ait_sq: list[int] = []
    for t in t_list:
        cat = "ait_low" if t <= 50.0 else "ait_hi"
        ait_sp.append(add_c_meta(f"ait_prod(t={t:.1f})", cat))
        ait_sq.append(add_c_meta(f"ait_quot(t={t:.1f})", cat))
        ait_sr.append(add_r_meta(f"cos_t{t:.1f}", cat))

    phi_g = 0.5 * (math.sqrt(5.0) - 1.0)
    lin_specs = [("1/5", 0.2, 5), ("1/17", 1.0 / 17.0, 17), ("1/59", 1.0 / 59.0, 59), ("phi", phi_g, 0), ("3/M", 3.0 / M_ref, 0)]
    lin_th = [th for _, th, _ in lin_specs]
    lin_q = [ql for _, _, ql in lin_specs]
    lin_spp = [add_c_meta(f"lin_e({lbl})_pp", "Phase_Lin") for lbl, _, _ in lin_specs]
    lin_spm = [add_c_meta(f"lin_e({lbl})_pm", "Phase_Lin") for lbl, _, _ in lin_specs]

    quad_specs = [("1/M", 1.0 / M_ref, 0), ("1/29", 1.0 / 29.0, 29), ("phi", phi_g, 0)]
    quad_th = [th for _, th, _ in quad_specs]
    quad_q = [ql for _, _, ql in quad_specs]
    quad_spp = [add_c_meta(f"quad_e({lbl})_pp", "Phase_Quad") for lbl, _, _ in quad_specs]
    quad_spm = [add_c_meta(f"quad_e({lbl})_pm", "Phase_Quad") for lbl, _, _ in quad_specs]

    ray_s: list[int] = []
    ray_q: list[int] = []
    ray_offu: list[int] = []
    ray_offv: list[int] = []
    ray_t: list[float] = []
    for q in (3, 5, 7, 13, 29):
        if q not in chi_rep_off:
            continue
        ou, ov = chi_rep_off[q]
        for t in (10.0, 50.0, float(nu)):
            ray_s.append(add_c_meta(f"Ray(chi{q}*t={t:.0f})", "RayClass_Z", q_mod=q))
            ray_q.append(q); ray_offu.append(ou); ray_offv.append(ov); ray_t.append(t)

    nr, nc = len(real_items), len(cpx_items)
    ra_flat = (ctypes.c_double * (nr * nu))()
    rb_flat = (ctypes.c_double * (nr * nv))()
    r_scale = (ctypes.c_double * nr)()
    ca_re = (ctypes.c_double * (nc * nu))()
    ca_im = (ctypes.c_double * (nc * nu))()
    cb_re = (ctypes.c_double * (nc * nv))()
    cb_im = (ctypes.c_double * (nc * nv))()
    c_scale = (ctypes.c_double * nc)()

    n_rmod, n_cmod = len(rmod_s), len(cmod_s)
    n_ait, n_lin, n_quad, n_ray = len(t_list), len(lin_specs), len(quad_specs), len(ray_s)
    tab_r_c = (ctypes.c_double * max(1, len(tab_r_buf)))(*tab_r_buf) if tab_r_buf else (ctypes.c_double * 1)()
    tab_cr_c = (ctypes.c_double * max(1, len(tab_cr_buf)))(*tab_cr_buf) if tab_cr_buf else (ctypes.c_double * 1)()
    tab_cm_c = (ctypes.c_double * max(1, len(tab_cm_buf)))(*tab_cm_buf) if tab_cm_buf else (ctypes.c_double * 1)()

    eng.lib.build_z_suite_arrays_c(
        nu, u_c, nv, v_c, eng.lam_z, eng.mu_z,
        nr, ra_flat, rb_flat, r_scale,
        nc, ca_re, ca_im, cb_re, cb_im, c_scale,
        tab_r_c, n_rmod, (ctypes.c_int * max(1, n_rmod))(*rmod_s), (ctypes.c_int * max(1, n_rmod))(*rmod_q),
        (ctypes.c_int * max(1, n_rmod))(*rmod_offu), (ctypes.c_int * max(1, n_rmod))(*rmod_offv),
        tab_cr_c, tab_cm_c, n_cmod, (ctypes.c_int * max(1, n_cmod))(*cmod_s), (ctypes.c_int * max(1, n_cmod))(*cmod_q),
        (ctypes.c_int * max(1, n_cmod))(*cmod_offu), (ctypes.c_int * max(1, n_cmod))(*cmod_offv), (ctypes.c_int * max(1, n_cmod))(*cmod_conj),
        n_ait, (ctypes.c_double * n_ait)(*t_list), (ctypes.c_int * n_ait)(*ait_sr), (ctypes.c_int * n_ait)(*ait_sp), (ctypes.c_int * n_ait)(*ait_sq),
        n_lin, (ctypes.c_double * n_lin)(*lin_th), (ctypes.c_int * n_lin)(*lin_q), (ctypes.c_int * n_lin)(*lin_spp), (ctypes.c_int * n_lin)(*lin_spm),
        n_quad, (ctypes.c_double * n_quad)(*quad_th), (ctypes.c_int * n_quad)(*quad_q), (ctypes.c_int * n_quad)(*quad_spp), (ctypes.c_int * n_quad)(*quad_spm),
        n_ray, (ctypes.c_int * max(1, n_ray))(*ray_s), (ctypes.c_int * max(1, n_ray))(*ray_q),
        (ctypes.c_int * max(1, n_ray))(*ray_offu), (ctypes.c_int * max(1, n_ray))(*ray_offv), (ctypes.c_double * max(1, n_ray))(*ray_t),
    )

    for s, it in enumerate(real_items):
        it["scale"] = float(r_scale[s])
    for s, it in enumerate(cpx_items):
        it["scale"] = float(c_scale[s])

    return {
        "nu": nu, "nv": nv, "w_sum": tot_wu * tot_wv,
        "real_items": real_items, "cpx_items": cpx_items,
        "nr": nr, "nc": nc, "ra_flat": ra_flat, "rb_flat": rb_flat,
        "ca_re": ca_re, "ca_im": ca_im, "cb_re": cb_re, "cb_im": cb_im,
    }


def eval_z_matrix_full_audit(
    eng: DualEngine, N_val: int, Q0_val: int, W_val: int, f_mat: Any, suite: dict[str, Any],
    rmt_trials: int = 1, run_1bdd: bool = True, compute_cz: bool = True,
) -> dict[str, Any]:
    nu, nv = suite["nu"], suite["nv"]
    st = eng.analyze_mat(nu, nv, f_mat, k_top=(4 if nu > 1024 else 6))
    mp_qve = eng.lib.analytic_qve_mat_c(nu, nv, f_mat)
    mp_rmt = eng.lib.compute_rmt_edge_c(nu, nv, f_mat, 0x20261215, rmt_trials)

    nr, nc = suite["nr"], suite["nc"]
    r_abs = (ctypes.c_double * nr)()
    r_ray = (ctypes.c_double * nr)()
    c_abs = (ctypes.c_double * nc)()
    c_ray = (ctypes.c_double * nc)()
    eng.lib.eval_bilinear_batches_c(
        nu, nv, f_mat, nr, suite["ra_flat"], suite["rb_flat"], r_abs, r_ray,
        nc, suite["ca_re"], suite["ca_im"], suite["cb_re"], suite["cb_im"], c_abs, c_ray,
    )

    q2_47_raw: dict[int, float] = {q: 0.0 for q in range(2, 48)}
    q2_47_sup: dict[int, float] = {q: 0.0 for q in range(2, 48)}
    q2_47_ray: dict[int, float] = {q: 0.0 for q in range(2, 48)}
    chi_gt_q0 = (0.0, 0, 0.0, 0.0)  # (raw_abs, q, sup_norm, ray_rmt)
    chi_gt_q0_all = (0.0, 0, 0.0, 0.0)
    r_scored: list[tuple[float, int]] = []
    c_scored: list[tuple[float, int]] = []

    def _is_unsub(q_m: int) -> bool:
        if q_m <= Q0_val:
            return False
        if W_val == 6 and Q0_val >= 2:
            return (q_m // math.gcd(q_m, 6)) > Q0_val
        return True

    for s, it in enumerate(suite["real_items"]):
        av_1b = float(r_abs[s]) / it["scale"]
        rv = float(r_ray[s])
        r_scored.append((av_1b, s))
        q = it["q_mod"]
        if 2 <= q <= 47:
            q2_47_raw[q] = max(q2_47_raw[q], av_1b)
            q2_47_sup[q] = max(q2_47_sup[q], float(r_abs[s]) / it["w_sup"])
            q2_47_ray[q] = max(q2_47_ray[q], rv / max(1e-15, mp_rmt))
        if q > 0 and _is_unsub(q):
            sup_v = float(r_abs[s]) / it["w_sup"]
            ray_rmt = rv / max(1e-15, mp_rmt)
            if av_1b > chi_gt_q0_all[0]:
                chi_gt_q0_all = (av_1b, q, sup_v, ray_rmt)
            if 2 <= q <= 47 and av_1b > chi_gt_q0[0]:
                chi_gt_q0 = (av_1b, q, sup_v, ray_rmt)

    for s, it in enumerate(suite["cpx_items"]):
        av_1b = float(c_abs[s]) / it["scale"]
        rv = float(c_ray[s])
        c_scored.append((av_1b, s))
        q = it["q_mod"]
        if 2 <= q <= 47:
            q2_47_raw[q] = max(q2_47_raw[q], av_1b)
            q2_47_sup[q] = max(q2_47_sup[q], float(c_abs[s]) / it["w_sup"])
            q2_47_ray[q] = max(q2_47_ray[q], rv / max(1e-15, mp_rmt))
        if q > 0 and _is_unsub(q):
            sup_v = float(c_abs[s]) / it["w_sup"]
            ray_rmt = rv / max(1e-15, mp_rmt)
            if av_1b > chi_gt_q0_all[0]:
                chi_gt_q0_all = (av_1b, q, sup_v, ray_rmt)
            if 2 <= q <= 47 and av_1b > chi_gt_q0[0]:
                chi_gt_q0 = (av_1b, q, sup_v, ray_rmt)

    best_real = 0.0
    best_cpx = 0.0
    if run_1bdd:
        r_scored.sort(reverse=True)
        c_scored.sort(reverse=True)
        top_k_s = 8 if nv >= 8192 else 16
        top_r_ids = [s for _, s in r_scored[:min(top_k_s, nr)]]
        top_c_ids = [s for _, s in c_scored[:min(top_k_s, nc)]]
        top_nr, top_nc = len(top_r_ids), len(top_c_ids)
        top_ra = (ctypes.c_double * (top_nr * nu))()
        top_rb = (ctypes.c_double * (top_nr * nv))()
        for k, s in enumerate(top_r_ids):
            ctypes.memmove(ctypes.byref(top_ra, k * nu * 8), ctypes.byref(suite["ra_flat"], s * nu * 8), nu * 8)
            ctypes.memmove(ctypes.byref(top_rb, k * nv * 8), ctypes.byref(suite["rb_flat"], s * nv * 8), nv * 8)
        top_car = (ctypes.c_double * (top_nc * nu))()
        top_cam = (ctypes.c_double * (top_nc * nu))()
        top_cbr = (ctypes.c_double * (top_nc * nv))()
        top_cbm = (ctypes.c_double * (top_nc * nv))()
        for k, s in enumerate(top_c_ids):
            ctypes.memmove(ctypes.byref(top_car, k * nu * 8), ctypes.byref(suite["ca_re"], s * nu * 8), nu * 8)
            ctypes.memmove(ctypes.byref(top_cam, k * nu * 8), ctypes.byref(suite["ca_im"], s * nu * 8), nu * 8)
            ctypes.memmove(ctypes.byref(top_cbr, k * nv * 8), ctypes.byref(suite["cb_re"], s * nv * 8), nv * 8)
            ctypes.memmove(ctypes.byref(top_cbm, k * nv * 8), ctypes.byref(suite["cb_im"], s * nv * 8), nv * 8)
        k_sv_opt = min(4, st["k_top"])
        n_rand_r = 12 if nu <= 512 else (4 if nv >= 8192 else 6)
        n_rand_c = 6 if nu <= 512 else (2 if nv >= 8192 else 4)
        b_r = ctypes.c_double(0.0); br_i = ctypes.c_int(0)
        ora = (ctypes.c_double * nu)(); orb = (ctypes.c_double * nv)()
        b_c = ctypes.c_double(0.0); bc_i = ctypes.c_int(0)
        ocar = (ctypes.c_double * nu)(); ocam = (ctypes.c_double * nu)()
        ocbr = (ctypes.c_double * nv)(); ocbm = (ctypes.c_double * nv)()
        eng.lib.opt_1bdd_adversarial_c(
            nu, nv, f_mat, k_sv_opt, st["u_top"], st["v_top"],
            top_nr, top_ra, top_rb, n_rand_r,
            top_nc, top_car, top_cam, top_cbr, top_cbm, n_rand_c,
            ctypes.byref(b_r), ctypes.byref(br_i), ora, orb,
            ctypes.byref(b_c), ctypes.byref(bc_i), ocar, ocam, ocbr, ocbm,
        )
        best_real = float(b_r.value)
        best_cpx = float(b_c.value)

    cz_info = {"rms_sv": 0.0, "off4_d4": 0.0, "err_tr4": 0.0, "err_off": 0.0}
    if compute_cz:
        off_c2_alg = max(0.0, st["tr4"] - st["row_diag4"])
        alg_rms = math.sqrt(off_c2_alg / float(nu * (nu - 1))) / math.sqrt(float(nv)) if (nu > 1 and nv > 0) else 0.0
        alg_off4 = off_c2_alg / max(1e-15, st["diag_tot"])
        if nu <= 1024 or Q0_val == 0:
            cz_stats = (ctypes.c_double * 4)()
            eng.lib.compute_cz_stats_c(nu, nv, f_mat, st["tr4"], st["diag_tot"], cz_stats)
            err_tr4, err_off, rms_sv, off4_d4 = [float(cz_stats[i]) for i in range(4)]
            assert err_tr4 < 1e-12 and err_off < 1e-12, (nu, nv, err_tr4, err_off)
            assert abs(rms_sv - alg_rms) <= 1e-9 * max(1.0, rms_sv), (rms_sv, alg_rms)
            assert abs(off4_d4 - alg_off4) <= 1e-9 * max(1.0, off4_d4), (off4_d4, alg_off4)
        else:
            rms_sv, off4_d4 = alg_rms, alg_off4
            err_tr4, err_off = 0.0, 0.0
        cz_info = {
            "rms_sv": rms_sv,
            "off4_d4": off4_d4,
            "err_tr4": err_tr4,
            "err_off": err_off,
        }

    st.pop("f_mat", None)
    st.pop("u_top", None)
    st.pop("v_top", None)

    return {
        "st": st, "mp_qve": mp_qve, "mp_rmt": mp_rmt,
        "op_qve": st["sv1"] / max(1e-15, mp_qve),
        "op_rmt": st["sv1"] / max(1e-15, mp_rmt),
        "diag_pct": 100.0 * st["diag_tot"] / max(1e-15, st["tr4"]),
        "off_diag_rat": st["off_diag"] / max(1e-15, st["diag_tot"]),
        "best_real": best_real, "best_cpx": best_cpx,
        "r_exp_N": math.log(max(1e-12, best_real)) / math.log(float(N_val)) if best_real > 0 else 0.0,
        "c_exp_N": math.log(max(1e-12, best_cpx)) / math.log(float(N_val)) if best_cpx > 0 else 0.0,
        "q2_47_raw": q2_47_raw, "q2_47_sup": q2_47_sup, "q2_47_ray": q2_47_ray,
        "chi_gt_q0": chi_gt_q0, "chi_gt_q0_all": chi_gt_q0_all,
        "cz": cz_info,
    }


def make_2p0_target(eng: DualEngine, approx_n: int) -> int:
    center = approx_n if approx_n % 2 == 0 else approx_n + 1
    p0 = center // 2
    while p0 > 5 and not (eng.is_prime_z[p0] and p0 % 3 != 0 and p0 % 5 != 0):
        p0 -= 1
    return 2 * p0


def make_q0_schedule(N_val: int, include_q1: bool = False) -> list[tuple[str, int]]:
    q_ln = math.ceil(math.log(N_val))
    q_15 = math.ceil(math.log(N_val) ** 1.5)
    q_20 = math.ceil(math.log(N_val) ** 2.0)
    q_n4 = math.floor(N_val ** 0.25)
    q_n3 = math.floor(N_val ** (1.0 / 3.0))
    items: list[tuple[str, int]] = [
        ("F_full(0)", 0),
    ]
    if include_q1:
        items.append(("Mean(1)", 1))
    items.extend([
        ("Q0=6", 6),
        ("Q0=12", 12),
        (f"lnN={q_ln}", q_ln),
        (f"ln1.5={q_15}", q_15),
        (f"ln2={q_20}", q_20),
        (f"N^1/4={q_n4}", q_n4),
        (f"N^1/3={q_n3}", q_n3),
    ])
    return items


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_verification(eng: DualEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART 0] Exact Ground-Truth Verification (F_3[T] n=8..12 & Z Sieve/Farey/DFT up to N=17,000,000, L=2^{25})")
    print("=" * 130)

    exp69_ref = {
        8:  (1.0634, 1.1182, +0.0352),
        9:  (1.0288, 1.0623, -0.0016),
        10: (1.0543, 1.0964, -0.0010),
        11: (1.1019, 1.1051, +0.0033),
        12: (1.1067, 1.1102, +0.0045),
    }

    print("\n  [0A] F_3[T] (n = 8..12): Balanced Repro, Unbalanced Q1=Q2 Cross-Check, & 3-Term Vaughan:")
    print(f"    {'n':>2s} | {'op/MP':>7s} {'exp69':>7s} {'Tr4/MP':>7s} {'exp69':>7s} {'Off/Diag':>9s} | "
          f"{'F_sub_err':>10s} {'Q1Q2_BF_err':>11s} {'Vaugh3_err':>11s} {'LamI_hat/M':>11s}")
    print("    " + "-" * 98)

    track_a_base: dict[int, dict[str, Any]] = {}
    max_repro_diff = max_sub_err = max_bf_err = max_v3_err = max_lami_err = 0.0

    for n in range(8, 13):
        M = eng.pow3[n]
        m_far = n // 2
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        lam_f_c = eng.vec_2mn_lam_c(n)
        _, lre, lim = eng.conv_same_deg_fft(lam_f_c, lam_f_c, n)
        h_targ = pick_generic_irred_targets(eng, n, 12)[6]["h_idx"]
        far = eng.get_farey(n)

        w_maj_c = eng.build_shell_kernel_c_arr(n, lre, lim, h_targ, set(range(d_maj + 1)))
        w_min_c = eng.build_shell_kernel_c_arr(n, lre, lim, h_targ, set(range(d_maj + 1, m_far + 1)))
        f_all_mat = eng.build_f_all_primal(n, d_u, d_v, h_targ, lam_f_c)
        m_maj_mat = eng.build_f_ii_matrix(n, d_u, d_v, w_maj_c)
        f_min_mat = eng.build_f_ii_matrix(n, d_u, d_v, w_min_c)

        sub_err = float(eng.lib.max_sub_err_c(nu * nv, f_all_mat, m_maj_mat, f_min_mat))
        max_sub_err = max(max_sub_err, sub_err)
        assert sub_err < 1e-11, (n, sub_err)

        st = eng.analyze_mat(nu, nv, f_min_mat, k_top=6)
        off_diag_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
        r_op, r_tr4, r_od = exp69_ref[n]
        diff = max(abs(st["op_mp"] - r_op), abs(st["tr4_mp"] - r_tr4), abs(off_diag_rat - r_od))
        max_repro_diff = max(max_repro_diff, diff)
        assert diff < 1e-4, (n, st["op_mp"], r_op)

        lam_I = (ctypes.c_double * M)()
        lam_II_bal = (ctypes.c_double * M)()
        lam_II_unb = (ctypes.c_double * M)()
        eng.lib.build_vaughan_3term_2mn_c(n, d_maj, d_maj, eng.lam_f3, eng.mu_f3, lam_I, lam_II_bal, lam_II_unb)
        ire_p, iim_p = eng.fft3_ld_pair(lam_I, n, sign=1)
        v3_err_c = ctypes.c_double(0.0)
        lami_rel_c = ctypes.c_double(0.0)
        eng.lib.max_vaughan3_and_lami_c(
            M, lam_f_c, lam_I, lam_II_bal, lam_II_unb, far["deg_q"], d_maj,
            ire_p[0], ire_p[1], iim_p[0], iim_p[1], ctypes.byref(v3_err_c), ctypes.byref(lami_rel_c),
        )
        v3_err, lami_rel = float(v3_err_c.value), float(lami_rel_c.value)
        max_v3_err = max(max_v3_err, v3_err)
        max_lami_err = max(max_lami_err, lami_rel)
        assert v3_err < 1e-13 and lami_rel < 1e-13, (n, v3_err, lami_rel)

        bf_s = "N/A"
        if n <= 9:
            chk_splits = [(2, 6), (3, 5), (4, 4)] if n == 8 else [(3, 6), (4, 5)]
            n_sp = len(chk_splits)
            du_c = (ctypes.c_int * n_sp)(*[s[0] for s in chk_splits])
            dv_c = (ctypes.c_int * n_sp)(*[s[1] for s in chk_splits])
            uv_flat = (ctypes.c_int * (n_sp * M))()
            c_offs = (ctypes.c_int * n_sp)()
            off_cur = 0
            for si, (su, sv) in enumerate(chk_splits):
                tbl = (ctypes.c_int * M)()
                eng.lib.build_uv_two_low_table_c(n, su, sv, tbl)
                ctypes.memmove(ctypes.byref(uv_flat, si * M * 4), tbl, M * 4)
                c_offs[si] = off_cur
                off_cur += eng.pow3[su] ** 2
            c_same_multi = (ctypes.c_double * off_cur)()
            eng.lib.eval_fgb_q1q2_multi_c(
                n, d_maj, h_targ, lre[0], lre[1], lim[0], lim[1],
                far["deg_q"], far["q_idx"], n_sp, du_c, dv_c, uv_flat, c_offs, c_same_multi,
            )
            bf_e_n = 0.0
            for si, (su, sv) in enumerate(chk_splits):
                nu_s = eng.pow3[su]
                bf_same = (ctypes.c_double * (nu_s * nu_s))()
                bf_neq = (ctypes.c_double * (nu_s * nu_s))()
                uv_s = (ctypes.c_int * M)()
                ctypes.memmove(uv_s, ctypes.byref(uv_flat, si * M * 4), M * 4)
                eng.lib.analyze_q_bruteforce_c(
                    n, su, sv, d_maj, h_targ, lre[0], lre[1], lim[0], lim[1],
                    far["deg_q"], far["q_idx"], uv_s, bf_same, bf_neq,
                )
                f_sp = eng.build_f_ii_matrix(n, su, sv, w_min_c)
                C_tot = (ctypes.c_double * (nu_s * nu_s))()
                eng.lib.compute_c_and_dv_c(nu_s, eng.pow3[sv], f_sp, C_tot, None)
                off_s = c_offs[si]
                for k in range(nu_s * nu_s):
                    bf_e_n = max(bf_e_n, abs(c_same_multi[off_s + k] - bf_same[k]), abs((bf_same[k] + bf_neq[k]) - C_tot[k]))
            max_bf_err = max(max_bf_err, bf_e_n)
            assert bf_e_n < 1e-10, (n, bf_e_n)
            bf_s = f"{bf_e_n:11.2e}"

        track_a_base[n] = {
            "n": n, "M": M, "d_maj": d_maj, "m_far": m_far, "h_targ": h_targ,
            "lam_f_c": lam_f_c, "lre": lre, "lim": lim, "ire_p": ire_p, "iim_p": iim_p,
        }
        print(
            f"    {n:2d} | {st['op_mp']:7.4f} {r_op:7.4f} {st['tr4_mp']:7.4f} {r_tr4:7.4f} {off_diag_rat:+9.4f} | "
            f"{sub_err:10.2e} {bf_s:>11s} {v3_err:11.2e} {lami_rel:11.2e}"
        )

    # 0B: Z Sieves up to 17,000,000 + W=6 Farey/DFT checks + Circle-Method Identity up to U = 2048
    spf_mism = eng.lib.verify_linear_spf_sieve_c(eng.max_n_z, eng.is_prime_z, eng.mu_z, eng.lam_z)
    assert spf_mism == 0, f"Z SPF sieve mismatch = {spf_mism}"
    py_chk = 100_000
    py_ip, py_mu, py_lam = python_ref_sieve_z(py_chk)
    py_mism = sum(
        1 for i in range(py_chk + 1)
        if int(eng.is_prime_z[i]) != py_ip[i] or int(eng.mu_z[i]) != py_mu[i] or abs(float(eng.lam_z[i]) - py_lam[i]) > 1e-12
    )
    assert py_mism == 0
    max_lam_dir_err = ctypes.c_double(0.0)
    dir_mism = eng.lib.verify_dirichlet_identities_c(py_chk, eng.mu_z, eng.lam_z, ctypes.byref(max_lam_dir_err))
    assert dir_mism == 0

    test_ns = [n for n in range(16_770_001, 16_770_120) if math.gcd(n, 6) == 1]
    t_ns_c = (ctypes.c_int64 * len(test_ns))(*test_ns)
    w6_farey_err = 0.0
    for q0_w in (6, 12, 17):
        e_f = float(eng.lib.verify_w_farey_major_c(6, q0_w, len(test_ns), t_ns_c, eng.mu_z, eng.phi_z))
        e_p = float(eng.lib.verify_w_periodic_dft_c(6, 12, 1, eng.mu_z, eng.phi_z))
        w6_farey_err = max(w6_farey_err, e_f, e_p)
        assert w6_farey_err < 1e-11, (q0_w, e_f, e_p)

    print(
        f"\n  [0B] Z Sieve Verified up to N={eng.max_n_z:,}: C-vs-Linear-SPF (0 mism) | "
        f"Python ref (0..{py_chk:,}, 0 mism) | Dirichlet (0 mism, err={max_lam_dir_err.value:.2e}) | "
        f"W=6 Farey/DFT err={w6_farey_err:.2e}."
    )
    print(f"    {'Label':>15s} {'U':>4s} {'N':>10s} {'L_DFT':>10s} {'Q0':>4s} {'Ovlp':>4s} {'Maj%':>6s} | {'PlanchErr':>10s} {'MaxIm':>9s} {'MaxSubErr':>10s}")
    print("    " + "-" * 98)

    z_targets: dict[int, dict[str, int]] = {}
    for U in (128, 256, 512, 1024):
        n2p = make_2p0_target(eng, int(round(2.5 * U * U)))
        n6d = 6 * int(round(2.5 * U * U / 6.0))
        if n6d == n2p:
            n6d += 6
        z_targets[U] = {"N_2P0": n2p, "N_6div": n6d}
    N_4M = make_2p0_target(eng, 4_194_290)
    z_targets[1024]["N_4M"] = N_4M
    N_16M = (1 << 24) - 2  # 16,777,214 (4095^2 = 16,769,025 < N_16M)
    N_16M_6div = (1 << 24) - 4  # 16,777,212 (6 | N, 4095^2 < N_16M_6div)
    assert 4095 * 4095 < N_16M_6div < N_16M < (1 << 24)
    z_targets[2048] = {"N_2P0": N_16M, "N_16M": N_16M, "N_6div": N_16M_6div}

    max_z_sub_err = max_z_planch_err = 0.0
    z_sub_checks = 0
    z_fmin_cache: dict[tuple[int, int], Any] = {}
    spec_cache_p0: dict[int, tuple[int, Any, Any]] = {}
    chk_list = [
        ("U128_2P0", 128, z_targets[128]["N_2P0"]),
        ("U256_2P0", 256, z_targets[256]["N_2P0"]),
        ("U512_2P0", 512, z_targets[512]["N_2P0"]),
        ("U1024_2P0", 1024, z_targets[1024]["N_2P0"]),
        ("U2048_2^24-2", 2048, N_16M),
    ]
    for lbl, U, N_val in chk_list:
        L = 1
        while L < 2 * N_val:
            L <<= 1
        u_c = (ctypes.c_int * U)(*[U + i for i in range(U)])
        w_flat = (ctypes.c_double * U)(*([1.0] * U))
        F_all = (ctypes.c_double * (U * U))()
        eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, N_val, eng.lam_z, w_flat, w_flat, F_all)

        Q0 = math.floor(N_val ** (1.0 / 3.0))
        is_maj = (ctypes.c_uint8 * L)()
        ovlp = eng.lib.build_major_mask_c(L, N_val, Q0, float(Q0), is_maj)
        assert ovlp == 0, (lbl, Q0, ovlp)
        if N_val == N_16M:
            sre = (ctypes.c_double * L)()
            sim = (ctypes.c_double * L)()
            pl_err = ctypes.c_double(0.0)
            eng.lib.fft_r2_forward_cached_c(L, N_val, eng.lam_z, sre, sim, ctypes.byref(pl_err))
            spec_cache_p0[N_val] = (L, sre, sim)
            f_min = (ctypes.c_double * N_val)()
            mx_im = ctypes.c_double(0.0)
            eng.lib.dft_minor_from_spec_c(L, N_val, sre, sim, is_maj, f_min, ctypes.byref(mx_im))
            m_maj = (ctypes.c_double * N_val)()
            eng.lib.sub_arrays_c(N_val, eng.lam_z, f_min, m_maj)
        else:
            m_maj = (ctypes.c_double * N_val)()
            f_min = (ctypes.c_double * N_val)()
            pl_err = ctypes.c_double(0.0)
            mx_im = ctypes.c_double(0.0)
            eng.lib.dft_major_minor_split_c(L, N_val, eng.lam_z, is_maj, m_maj, f_min, ctypes.byref(pl_err), ctypes.byref(mx_im))
        assert pl_err.value < 1e-11 and mx_im.value < 1e-10, (lbl, pl_err.value, mx_im.value)
        max_z_planch_err = max(max_z_planch_err, pl_err.value)

        M_mat = (ctypes.c_double * (U * U))()
        F_min_mat = (ctypes.c_double * (U * U))()
        eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, N_val, m_maj, w_flat, w_flat, M_mat)
        eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, N_val, f_min, w_flat, w_flat, F_min_mat)

        sub_e = float(eng.lib.max_sub_err_c(U * U, F_all, M_mat, F_min_mat))
        z_fmin_cache[(N_val, Q0)] = f_min
        z_sub_checks += U * U
        max_z_sub_err = max(max_z_sub_err, sub_e)
        assert sub_e < 1e-11, (lbl, sub_e)
        maj_pct = 100.0 * float(eng.lib.count_u8_c(L, is_maj)) / float(L)
        print(
            f"    {lbl:>15s} {U:4d} {N_val:10,d} {L:10,d} {Q0:4d} {ovlp:4d} {maj_pct:6.2f} | "
            f"{pl_err.value:10.2e} {mx_im.value:9.2e} {sub_e:10.2e}"
        )

    # Also verify W=6 N_16M_6div subtraction exactness directly
    uc_w6 = [2048 + i for i in range(2048) if math.gcd(2048 + i, 6) == 1]
    Ma_w6 = len(uc_w6)
    uc_w6_c = (ctypes.c_int * Ma_w6)(*uc_w6)
    w_w6_c = (ctypes.c_double * Ma_w6)(*([1.0] * Ma_w6))
    fm_w6 = (ctypes.c_double * (Ma_w6 * Ma_w6))()
    sub_w6 = ctypes.c_double(0.0)
    eng.lib.build_w6_goldbach_indexed_mat_c(
        Ma_w6, uc_w6_c, Ma_w6, uc_w6_c, N_16M_6div, 255,
        eng.lam_z, eng.mu_z, eng.phi_z, w_w6_c, w_w6_c, fm_w6, ctypes.byref(sub_w6)
    )
    assert sub_w6.value < 1e-12
    z_sub_checks += Ma_w6 * Ma_w6
    max_z_sub_err = max(max_z_sub_err, float(sub_w6.value))
    print(f"    {'U2048_W6_6div':>15s} {Ma_w6:4d} {N_16M_6div:10,d} {'FareySum':>10s} {255:4d} {0:4d} {'N/A':>6s} | {'N/A':>10s} {'N/A':>9s} {sub_w6.value:10.2e}")

    print(
        f"\n  Part 0 PASS ({time.perf_counter() - t0:.2f}s): F3 repro<={max_repro_diff:.2e}, sub<={max_sub_err:.2e}, "
        f"Q1Q2_BF<={max_bf_err:.2e}, Vaughan3<={max_v3_err:.2e} | Z {z_sub_checks:,} checks sub<={max_z_sub_err:.2e}, "
        f"Planch<={max_z_planch_err:.2e}, W=6 Farey<={w6_farey_err:.2e} (0 mismatches).\n"
    )
    return {
        "track_a_base": track_a_base, "z_targets": z_targets, "z_fmin_cache": z_fmin_cache, "z_spec_cache_p0": spec_cache_p0,
        "max_repro_diff": max_repro_diff, "max_sub_err": max_sub_err, "max_bf_err": max_bf_err,
        "max_v3_err": max_v3_err, "max_lami_err": max_lami_err,
        "max_z_sub_err": max_z_sub_err, "max_z_planch_err": max_z_planch_err,
        "z_sub_checks": z_sub_checks, "w6_farey_err": w6_farey_err,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Z Siegel-Walfisz Polylog Q_0 Sweep up to U=2048 & q=2..47
# ---------------------------------------------------------------------------

def run_part_a_z_siegel_walfisz_2048(eng: DualEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART A] Z Siegel-Walfisz Polylog Q_0 = (ln N)^B Sweep up to U = 2048 (N ~ 16.7M, W = 1 & W = 6) & q = 2..47 Scan")
    print("=" * 130)

    z_targs = p0["z_targets"]
    z_fmin_cache = p0["z_fmin_cache"]
    spec_cache: dict[int, tuple[int, Any, Any]] = dict(p0.pop("z_spec_cache_p0", {}))
    suite_cache: dict[tuple[int, int, int, int, int], dict[str, Any]] = {}
    a_records: dict[tuple[str, int, int, int, int, str], dict[str, Any]] = {}

    def get_w1_signal(N_val: int, Q0: int) -> Any:
        if Q0 <= 0:
            return eng.lam_z
        if (N_val, Q0) in z_fmin_cache:
            return z_fmin_cache[(N_val, Q0)]
        if N_val not in spec_cache:
            if len(spec_cache) >= 2:
                # Keep RAM well below budget when moving across large N
                old_k = next(k for k in spec_cache if k != z_targs[2048]["N_16M"])
                spec_cache.pop(old_k, None)
            L = 1
            while L < 2 * N_val:
                L <<= 1
            sre = (ctypes.c_double * L)()
            sim = (ctypes.c_double * L)()
            pl_err = ctypes.c_double(0.0)
            eng.lib.fft_r2_forward_cached_c(L, N_val, eng.lam_z, sre, sim, ctypes.byref(pl_err))
            assert pl_err.value < 1e-11, (N_val, pl_err.value)
            spec_cache[N_val] = (L, sre, sim)
        L, sre, sim = spec_cache[N_val]
        is_maj = (ctypes.c_uint8 * L)()
        ovlp = eng.lib.build_major_mask_c(L, N_val, Q0, float(Q0), is_maj)
        assert ovlp == 0, (N_val, Q0, ovlp)
        f_min = (ctypes.c_double * N_val)()
        mx_im = ctypes.c_double(0.0)
        eng.lib.dft_minor_from_spec_c(L, N_val, sre, sim, is_maj, f_min, ctypes.byref(mx_im))
        assert mx_im.value < 1e-10, (N_val, Q0, mx_im.value)
        z_fmin_cache[(N_val, Q0)] = f_min
        return f_min

    def get_suite_cached(W_val: int, U0: int, nu_in: int, V0: int, nv_in: int, wu_l: list[float], wv_l: list[float], uc: list[int], vc: list[int]) -> dict[str, Any]:
        k = (W_val, U0, nu_in, V0, nv_in)
        if k not in suite_cache:
            suite_cache[k] = build_z_indexed_adversary_suite(eng, uc, vc, wu_l, wv_l)
        return suite_cache[k]

    N_16M = z_targs[2048]["N_16M"]
    N_16M_6div = z_targs[2048]["N_6div"]
    N_4M = z_targs[1024]["N_4M"]

    # Configurations:
    # - Balanced W=1 across U in {128, 256, 512, 1024, 2048} (N_2P0 & N=2^{24}-2, plus N_16M_6div at U=2048)
    # - Balanced W=6 across U in {128, 256, 512, 1024, 2048} (N_6div)
    # - Unbalanced HB_1/3 at N_4M (4.19M) and N_16M (16.77M)
    u13_4m = round(N_4M ** (1.0 / 3.0))
    v23_4m = round(0.5 * N_4M / u13_4m)
    u13_16m = round(N_16M ** (1.0 / 3.0))
    v23_16m = round(0.5 * N_16M / u13_16m)

    configs: list[tuple[str, int, int, int, int, list[tuple[str, int]]]] = [
        ("Bal_W1_128",   128,  128,  z_targs[128]["N_2P0"],  1, make_q0_schedule(z_targs[128]["N_2P0"], include_q1=False)),
        ("Bal_W6_128",   128,  128,  z_targs[128]["N_6div"], 6, make_q0_schedule(z_targs[128]["N_6div"], include_q1=True)),
        ("Bal_W1_256",   256,  256,  z_targs[256]["N_2P0"],  1, make_q0_schedule(z_targs[256]["N_2P0"], include_q1=False)),
        ("Bal_W6_256",   256,  256,  z_targs[256]["N_6div"], 6, make_q0_schedule(z_targs[256]["N_6div"], include_q1=True)),
        ("Bal_W1_512",   512,  512,  z_targs[512]["N_2P0"],  1, make_q0_schedule(z_targs[512]["N_2P0"], include_q1=False)),
        ("Bal_W6_512",   512,  512,  z_targs[512]["N_6div"], 6, make_q0_schedule(z_targs[512]["N_6div"], include_q1=True)),
        ("Bal_W1_1024",  1024, 1024, z_targs[1024]["N_2P0"], 1, make_q0_schedule(z_targs[1024]["N_2P0"], include_q1=False)),
        ("HB_1/3_4.19M", u13_4m,  v23_4m,  N_4M,  1, make_q0_schedule(N_4M, include_q1=False)),
        ("Bal_W6_1024",  1024, 1024, z_targs[1024]["N_6div"],6, make_q0_schedule(z_targs[1024]["N_6div"], include_q1=True)),
        ("Bal_W1_2048",  2048, 2048, N_16M,                  1, make_q0_schedule(N_16M, include_q1=False)),
        ("HB_1/3_16.7M", u13_16m, v23_16m, N_16M, 1, make_q0_schedule(N_16M, include_q1=False)),
        ("Bal_W1_6d_2k", 2048, 2048, N_16M_6div,             1, [("F_full(0)", 0), ("Mean(1)", 1), ("Q0=6", 6)]),
        ("Bal_W6_2048",  2048, 2048, N_16M_6div,             6, make_q0_schedule(N_16M_6div, include_q1=True)),
    ]

    print("\n  [A1] Z Siegel-Walfisz Q_0 Sweep (U = 128..2048, W = 1 vs W = 6, & HB_1/3):")
    print(
        f"    {'Cfg':12s} {'W':>1s} {'(Ma,Mb)':>11s} {'N':>10s} {'Q0_Tag':>10s} | "
        f"{'op/QVE':>6s} {'op/RMT':>6s} {'Diag%':>6s} {'Off/Diag':>9s} | "
        f"{'R1b/N':>7s} {'Re_N':>6s} {'Ce_N':>6s} | {'RMS/sV':>6s} {'Off4/D4':>7s}"
    )
    print("    " + "-" * 127)

    for cfg_name, U, V, N_val, W_val, q_ops in configs:
        if W_val == 1:
            uc = [U + i for i in range(U)]
            vc = [V + j for j in range(V)]
        else:
            uc = [U + i for i in range(U) if math.gcd(U + i, W_val) == 1]
            vc = [V + j for j in range(V) if math.gcd(V + j, W_val) == 1]
        Ma, Mb = len(uc), len(vc)
        u_c = (ctypes.c_int * Ma)(*uc)
        v_c = (ctypes.c_int * Mb)(*vc)
        wu_l = [bump_flattop(u / float(U)) for u in uc]
        wv_l = [bump_flattop(v / float(V)) for v in vc]
        wu_c = (ctypes.c_double * Ma)(*wu_l)
        wv_c = (ctypes.c_double * Mb)(*wv_l)
        suite = get_suite_cached(W_val, U, Ma, V, Mb, wu_l, wv_l, uc, vc)

        for q_lbl, Q0 in q_ops:
            f_mat = (ctypes.c_double * (Ma * Mb))()
            if W_val == 1:
                sig = get_w1_signal(N_val, Q0)
                eng.lib.build_z_goldbach_indexed_mat_c(Ma, u_c, Mb, v_c, N_val, sig, wu_c, wv_c, f_mat)
            else:
                sub_e = ctypes.c_double(0.0)
                eng.lib.build_w6_goldbach_indexed_mat_c(
                    Ma, u_c, Mb, v_c, N_val, Q0, eng.lam_z, eng.mu_z, eng.phi_z, wu_c, wv_c, f_mat, ctypes.byref(sub_e)
                )
                assert sub_e.value < 1e-12, (cfg_name, Q0, sub_e.value)

            rmt_tr = 3 if (Ma * Mb <= 262144) else 1
            res = eval_z_matrix_full_audit(eng, N_val, Q0, W_val, f_mat, suite, rmt_trials=rmt_tr, run_1bdd=True, compute_cz=True)
            res["U"] = U; res["V"] = V; res["Ma"] = Ma; res["Mb"] = Mb; res["N_val"] = N_val; res["Q0"] = Q0; res["W"] = W_val
            res["q_lbl"] = q_lbl
            a_records[(cfg_name, U, V, N_val, W_val, q_lbl)] = res
            st = res["st"]
            cz = res["cz"]
            print(
                f"    {cfg_name:12s} {W_val:1d} ({Ma:4d},{Mb:5d}) {N_val:10,d} {q_lbl:>10s} | "
                f"{res['op_qve']:6.4f} {res['op_rmt']:6.4f} {res['diag_pct']:6.2f} {res['off_diag_rat']:+9.4f} | "
                f"{res['best_real']/N_val:7.4f} {res['r_exp_N']:6.4f} {res['c_exp_N']:6.4f} | "
                f"{cz['rms_sv']:6.4f} {cz['off4_d4']:7.4f}"
            )
        suite_cache.clear()
        del u_c, v_c, wu_c, wv_c, suite
        if cfg_name in ("Bal_W1_128", "Bal_W1_256", "Bal_W1_512", "HB_1/3_4.19M", "Bal_W1_6d_2k"):
            for fk in [k for k in z_fmin_cache if k[0] == N_val]:
                z_fmin_cache.pop(fk, None)
            if N_val != N_16M:
                spec_cache.pop(N_val, None)
            gc.collect()
        elif cfg_name == "HB_1/3_16.7M":
            keep_16m = {math.ceil(math.log(N_16M)), math.floor(N_16M ** (1.0 / 3.0))}
            for fk in [k for k in z_fmin_cache if k[0] == N_16M and k[1] not in keep_16m]:
                z_fmin_cache.pop(fk, None)
            gc.collect()

    # [A2a] Max_{q > Q0} |chi_q-corr|/N & Support-Normalized vs 1/phi(q) & RMT Bulk (~ U^{-1/2})
    print("\n  [A2a] Dirichlet Residual Scan (q in 2..47, q > Q0) vs 1/phi(q) & RMT Bulk (U^{-1/2}):")
    print(
        f"    {'Cfg':12s} {'W':>1s} {'Ma':>4s} {'Q0_Tag':>10s} {'U^-0.5':>7s} | "
        f"{'q*':>3s} {'max|chi|/N':>10s} {'sup_norm':>8s} {'1/phi(q*)':>9s} {'max_q>Q0(1/phi)':>15s} {'chiRay/RMT':>10s} | {'Regime'}"
    )
    print("    " + "-" * 116)

    for cfg_name, U, V, N_val, W_val, q_ops in configs:
        if cfg_name in ("Bal_W1_128", "Bal_W6_128", "Bal_W1_256", "Bal_W6_256"):
            # Keep summary concise: show U=512, 1024, 2048 (W=1 & W=6) + HB_1/3_16.7M (or all if compact)
            continue
        for q_lbl, Q0 in q_ops:
            res = a_records[(cfg_name, U, V, N_val, W_val, q_lbl)]
            Ma = res["Ma"]
            u_mhalf = 1.0 / math.sqrt(float(Ma))
            best_raw, best_q, best_sup, best_ray = res["chi_gt_q0"]
            # Theoretical max_{q > Q0, q in 2..47} 1/phi(q) (and for W=6 note q' = q // gcd(q, 6))
            th_cands = [
                (1.0 / float(eng.phi_z[q]), q)
                for q in range(max(2, Q0 + 1), 48)
                if eng.mu_z[q] != 0 and (W_val == 1 or (q // math.gcd(q, 6)) > max(1, Q0))
            ]
            th_max_1phi, th_q = max(th_cands) if th_cands else (0.0, 0)
            q_phi_star = (1.0 / float(eng.phi_z[best_q])) if best_q > 0 else 0.0
            if Q0 == 0:
                reg = "UNSUB (q>=2)"
            elif Q0 == 1:
                reg = "W6_ABSORB_236" if W_val == 6 else "W1_FAIL_236"
            elif Q0 <= math.ceil(math.log(N_val) ** 2.0):
                if th_max_1phi > u_mhalf:
                    reg = "SW_OK(lnN^-A) / 1/phi>U^-0.5"
                else:
                    reg = "SW_OK & 1/phi<=U^-0.5"
            else:
                reg = "POLY_Q0 (1/phi<U^-0.5)"
            print(
                f"    {cfg_name:12s} {W_val:1d} {Ma:4d} {q_lbl:>10s} {u_mhalf:7.4f} | "
                f"{best_q:3d} {best_raw/N_val:10.6f} {best_sup:8.5f} {q_phi_star:9.5f} "
                f"{th_max_1phi:15.5f} {best_ray:10.4f} | {reg}"
            )

    # [A2b] Full q in 2..47 Spectrum Comparison at U = 2048 (W = 1 vs W = 6)
    print("\n  [A2b] Exact Per-q Dirichlet Residual Spectrum (q = 2..47, sup_norm = |chi^*F chi|/sum|chi|w) at U = 2048:")
    q_show = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17, 19, 23, 29, 30, 31, 37, 41, 43, 47]
    print("    Modulus q    : " + " ".join(f"{q:6d}" for q in q_show))
    print("    1/phi(q)     : " + " ".join(f"{(1.0/float(eng.phi_z[q]) if eng.mu_z[q] else 0.0):6.4f}" for q in q_show))
    q_ln_16m = math.ceil(math.log(N_16M_6div))
    q_15_16m = math.ceil(math.log(N_16M_6div) ** 1.5)
    spec_rows = [
        ("W1(6d) Q0=0  ", "Bal_W1_6d_2k", N_16M_6div, 1, "F_full(0)"),
        ("W1(6d) Q0=1  ", "Bal_W1_6d_2k", N_16M_6div, 1, "Mean(1)"),
        ("W6(6d) Q0=0  ", "Bal_W6_2048",  N_16M_6div, 6, "F_full(0)"),
        ("W6(6d) Q0=1  ", "Bal_W6_2048",  N_16M_6div, 6, "Mean(1)"),
        ("W1(6d) Q0=6  ", "Bal_W1_6d_2k", N_16M_6div, 1, "Q0=6"),
        ("W6(6d) Q0=6  ", "Bal_W6_2048",  N_16M_6div, 6, "Q0=6"),
        ("W1(24) Q0=17 ", "Bal_W1_2048",  N_16M,      1, f"lnN={math.ceil(math.log(N_16M))}"),
        ("W6(6d) Q0=17 ", "Bal_W6_2048",  N_16M_6div, 6, f"lnN={q_ln_16m}"),
        ("W1(24) Q0=68 ", "Bal_W1_2048",  N_16M,      1, f"ln1.5={math.ceil(math.log(N_16M)**1.5)}"),
        ("W6(6d) Q0=68 ", "Bal_W6_2048",  N_16M_6div, 6, f"ln1.5={q_15_16m}"),
    ]
    for lbl, cfg, nv_r, wv_r, ql_r in spec_rows:
        res = a_records[(cfg, 2048, 2048, nv_r, wv_r, ql_r)]
        vals = " ".join(f"{res['q2_47_sup'][q]:6.4f}" for q in q_show)
        print(f"    {lbl:13s}: {vals}")

    # Free memory for N_16M_6div / N_4M spectra before Part C while keeping N_16M for Part C if helpful
    for k in list(spec_cache.keys()):
        if k != N_16M:
            spec_cache.pop(k, None)
    p0["z_spec_cache"] = {k: (spec_cache[k][0], None, spec_cache[k][1], spec_cache[k][2]) for k in spec_cache}
    spec_cache.clear()

    print(f"\n  Part A completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"a_records": a_records, "configs": configs}


# ---------------------------------------------------------------------------
# Section 5: Part B -- F_3[T] Logarithmic d_0 Type-II & Fraction Step-6 Ledger
# ---------------------------------------------------------------------------

def run_part_b_f3_log_d0_and_ledger(eng: DualEngine, p0: dict[str, Any], pa: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART B] F_3[T] Logarithmic Siegel-Walfisz d_0 on Type-II F_II_minor(u, v; d_0) (n = 8..12) & Exact Fraction Step-6 Ledger")
    print("=" * 130)

    base = p0["track_a_base"]
    b_records: dict[tuple[int, int, int, str, int], dict[str, Any]] = {}
    suite_cache: dict[tuple[int, int, int], dict[str, Any]] = {}

    print("\n  [B1] F_3[T] Logarithmic d_0 in {ceil(log_3 n), ceil(1.5 log_3 n), ceil(2 log_3 n)} vs floor(n/3) (n = 8..12):")
    print(
        f"    {'n':>2s} {'(du,dv)':>7s} {'Rule':>13s} {'d0':>2s} {'mf':>2s} | "
        f"{'op/MP':>6s} {'Tr4/MP':>7s} {'Diag%':>6s} {'Off/Diag':>9s} {'Off4/D4':>8s} | "
        f"{'R_e':>6s} {'1bdd/3^n':>8s} {'chiQ>d0':>8s} {'xi_ell':>8s} {'chT*sn1':>8s} {'TypeI_F':>8s}"
    )
    print("    " + "-" * 126)

    for n in range(8, 13):
        rec = base[n]
        M = rec["M"]
        m_far = rec["m_far"]
        h_targ = rec["h_targ"]
        d_fl3 = n // 3

        d0_c1 = math.ceil(math.log(n, 3))
        d0_c15 = math.ceil(1.5 * math.log(n, 3))
        d0_c20 = math.ceil(2.0 * math.log(n, 3))
        d0_rules: list[tuple[str, int]] = [
            ("ceil(log3)", d0_c1),
            ("ceil(1.5log3)", d0_c15),
            ("ceil(2log3)", d0_c20),
            ("floor(n/3)", d_fl3),
        ]
        # Avoid redundant recomputation for identical integer d_0 while printing every rule cleanly
        kernel_cache: dict[int, tuple[Any, Any]] = {}
        splits = [(n // 2, n - (n // 2))]
        if n == 12:
            splits.extend([(4, 8), (3, 9)])
        else:
            splits.append((d_fl3, n - d_fl3))

        for du, dv in splits:
            nu, nv = eng.pow3[du], eng.pow3[dv]
            if (n, du, dv) not in suite_cache:
                suite_cache[(n, du, dv)] = build_f3_adversary_suite(eng, n, du, dv)
            suite = suite_cache[(n, du, dv)]

            eval_by_d0: dict[int, dict[str, Any]] = {}
            for r_lbl, d0 in d0_rules:
                if d0 not in eval_by_d0:
                    minor_sh = set(range(d0 + 1, m_far + 1))
                    if not minor_sh:
                        eval_by_d0[d0] = {
                            "empty": True, "op_mp": 0.0, "tr4_mp": 0.0, "diag_pct": 0.0, "off_rat": 0.0,
                            "off4_d4": 0.0, "r_e": 0.0, "bdd1_3n": 0.0,
                            "chi_gt_d0": 0.0, "xi_ell": 0.0, "chiT_sin_xi1": 0.0, "typeI_frob": 0.0,
                        }
                    else:
                        if d0 not in kernel_cache:
                            w_min = eng.build_shell_kernel_c_arr(n, rec["lre"], rec["lim"], h_targ, minor_sh)
                            w_t1 = eng.build_shell_kernel_c_arr(n, rec["ire_p"], rec["iim_p"], h_targ, minor_sh)
                            kernel_cache[d0] = (w_min, w_t1)
                        w_min, w_t1 = kernel_cache[d0]
                        f_mat = eng.build_f_ii_matrix(n, du, dv, w_min)
                        f_t1 = eng.build_f_ii_matrix(n, du, dv, w_t1)
                        st = eng.analyze_mat(nu, nv, f_mat, k_top=6)
                        C_tot = (ctypes.c_double * (nu * nu))()
                        eng.lib.compute_c_and_dv_c(nu, nv, f_mat, C_tot, None)
                        offdiag_4 = 2.0 * sum(C_tot[u1 * nu + u2] ** 2 for u1 in range(nu) for u2 in range(u1 + 1, nu))
                        off4_d4 = offdiag_4 / max(1e-15, st["diag_tot"])
                        adv = run_f3_adversary_audit(eng, f_mat, suite, st, d_0=d0, n_rand_real=24, n_rand_cpx=12)
                        n_f = math.sqrt(max(1e-18, st["tr2"]))
                        n_t1 = math.sqrt(max(0.0, eng.lib.mat_dot_c(nu * nv, f_t1, f_t1)))
                        typeI_rat = n_t1 / max(1e-15, n_f)
                        if d0 >= d_fl3:
                            assert typeI_rat < 1e-12, (n, du, dv, d0, typeI_rat)
                        eval_by_d0[d0] = {
                            "empty": False,
                            "op_mp": st["op_mp"], "tr4_mp": st["tr4_mp"],
                            "diag_pct": 100.0 * st["diag_tot"] / max(1e-15, st["tr4"]),
                            "off_rat": st["off_diag"] / max(1e-15, st["diag_tot"]),
                            "off4_d4": off4_d4,
                            "r_e": math.log(max(1e-12, adv["best_real"]), 3) / float(n),
                            "bdd1_3n": adv["best_real"] / float(M),
                            "chi_gt_d0": adv["chi_gt_d0_norm"],
                            "xi_ell": adv["xi_ell_norm"],
                            "chiT_sin_xi1": adv["chiT_sin_xi1_norm"],
                            "typeI_frob": typeI_rat,
                        }
                rv = eval_by_d0[d0]
                b_records[(n, du, dv, r_lbl, d0)] = rv
                tag_str = f"{rv['op_mp']:6.4f}" if not rv["empty"] else " EMPTY"
                print(
                    f"    {n:2d} ({du},{dv})   {r_lbl:>13s} {d0:2d} {m_far:2d} | "
                    f"{tag_str} {rv['tr4_mp']:7.4f} {rv['diag_pct']:6.2f} {rv['off_rat']:+9.4f} {rv['off4_d4']:8.5f} | "
                    f"{rv['r_e']:6.4f} {rv['bdd1_3n']:8.4f} {rv['chi_gt_d0']:8.4f} {rv['xi_ell']:8.4f} {rv['chiT_sin_xi1']:8.4f} {rv['typeI_frob']:8.4f}"
                )

        kernel_cache.clear()
    suite_cache.clear()

    # [B2] Exact fractions.Fraction Step-6 Margin Ledger
    a_recs = pa["a_records"]
    N_16M = p0["z_targets"][2048]["N_16M"]
    N_16M_6d = p0["z_targets"][2048]["N_6div"]
    q_ln = math.ceil(math.log(N_16M))
    q_15 = math.ceil(math.log(N_16M) ** 1.5)
    q_20 = math.ceil(math.log(N_16M) ** 2.0)
    q_n4 = math.floor(N_16M ** 0.25)
    q_n3 = math.floor(N_16M ** (1.0 / 3.0))

    r_ln = a_recs[("Bal_W1_2048", 2048, 2048, N_16M, 1, f"lnN={q_ln}")]
    r_15 = a_recs[("Bal_W1_2048", 2048, 2048, N_16M, 1, f"ln1.5={q_15}")]
    r_20 = a_recs[("Bal_W1_2048", 2048, 2048, N_16M, 1, f"ln2={q_20}")]
    r_n4 = a_recs[("Bal_W1_2048", 2048, 2048, N_16M, 1, f"N^1/4={q_n4}")]
    r_n3 = a_recs[("Bal_W1_2048", 2048, 2048, N_16M, 1, f"N^1/3={q_n3}")]
    r_w6_15 = a_recs[("Bal_W6_2048", 2048, 2048, N_16M_6d, 6, f"ln1.5={math.ceil(math.log(N_16M_6d)**1.5)}")]
    u13_16m = round(N_16M ** (1.0 / 3.0)); v23_16m = round(0.5 * N_16M / u13_16m)
    r_hb_15 = a_recs[("HB_1/3_16.7M", u13_16m, v23_16m, N_16M, 1, f"ln1.5={q_15}")]
    r_hb_n3 = a_recs[("HB_1/3_16.7M", u13_16m, v23_16m, N_16M, 1, f"N^1/3={q_n3}")]

    # Exact Fraction ledger tuples: (Label, alpha, a_Q0, B_log, A_targ, theta_N, marg_N, marg_log, notes)
    ledger = [
        ("Z SW Polylog Q0=(ln N)^1 vs (ln N)^{-1/2}", Fraction(1, 2), Fraction(0), Fraction(1), Fraction(1, 2),
         Fraction(1), Fraction(0), Fraction(1, 2),
         f"UNCOND SW; U=2048 Q0={q_ln}: op/RMT={r_ln['op_rmt']:.4f}, Diag%={r_ln['diag_pct']:.2f}%, Re={r_ln['r_exp_N']:.4f}"),
        ("Z SW Polylog Q0=(ln N)^{3/2} vs (ln N)^{-1}", Fraction(1, 2), Fraction(0), Fraction(3, 2), Fraction(1),
         Fraction(1), Fraction(0), Fraction(1, 2),
         f"UNCOND SW; U=2048 Q0={q_15}: op/RMT={r_15['op_rmt']:.4f}, W6={r_w6_15['op_rmt']:.4f}, HB={r_hb_15['op_rmt']:.4f}"),
        ("Z SW Polylog Q0=(ln N)^2 vs (ln N)^{-3/2}", Fraction(1, 2), Fraction(0), Fraction(2), Fraction(3, 2),
         Fraction(1), Fraction(0), Fraction(1, 2),
         f"UNCOND SW; U=2048 Q0={q_20}: op/RMT={r_20['op_rmt']:.4f}, Diag%={r_20['diag_pct']:.2f}%, Re={r_20['r_exp_N']:.4f}"),
        ("Z Poly Q0=N^{1/4} (chi_q>N^{1/4} cap)", Fraction(1, 2), Fraction(1, 4), None, None,
         Fraction(7, 8), Fraction(1, 8), None,
         f"GRH/BDH; U=2048 Q0={q_n4}: op/RMT={r_n4['op_rmt']:.4f}, Diag%={r_n4['diag_pct']:.2f}%, Re={r_n4['r_exp_N']:.4f}"),
        ("Z Poly Q0=N^{1/3} Bal (MP op*sqrt(UV))", Fraction(1, 2), Fraction(1, 3), None, None,
         Fraction(3, 4), Fraction(1, 4), None,
         f"GRH; U=2048 Q0={q_n3}: op/RMT={r_n3['op_rmt']:.4f}, Diag%={r_n3['diag_pct']:.2f}%, Re={r_n3['r_exp_N']:.4f}"),
        ("Z Poly Q0=N^{1/3} HB_1/3 (uncond AP<=N^{2/3})", Fraction(1, 3), Fraction(1, 3), None, None,
         Fraction(5, 6), Fraction(1, 6), None,
         f"16.77M ({u13_16m},{v23_16m}): op/RMT={r_hb_n3['op_rmt']:.4f}, Diag%={r_hb_n3['diag_pct']:.2f}%, Re={r_hb_n3['r_exp_N']:.4f}"),
        ("F3[T] Log d0=ceil(log_3 n) vs (ln n)^{-1/2}", Fraction(1, 2), Fraction(0), Fraction(1), Fraction(1, 2),
         Fraction(1), Fraction(0), Fraction(1, 2),
         f"n=12 d0=3: Type I Frob={b_records[(12,6,6,'ceil(log3)',3)]['typeI_frob']:.4f} (LEAKS on dQ=4)"),
        ("F3[T] Log d0=ceil(2 log_3 n) vs (ln n)^{-1}", Fraction(1, 2), Fraction(0), Fraction(2), Fraction(1),
         Fraction(1), Fraction(0), Fraction(1),
         f"n=12 d0=5: Type I={b_records[(12,6,6,'ceil(2log3)',5)]['typeI_frob']:.4f}, chiQ={b_records[(12,6,6,'ceil(2log3)',5)]['chi_gt_d0']:.4f}, RayCl={b_records[(12,6,6,'ceil(2log3)',5)]['chiT_sin_xi1']:.4f}"),
        ("F3[T] Poly d0=floor(n/3) Bal (MP op*3^{n/2})", Fraction(1, 2), Fraction(1, 3), None, None,
         Fraction(3, 4), Fraction(1, 4), None,
         f"n=12 d0=4: op/MP={b_records[(12,6,6,'floor(n/3)',4)]['op_mp']:.4f}, Type I=0.0000"),
    ]

    print("\n  [B2] Exact fractions.Fraction Step-6 Margin Ledger (Polylog Q_0=(ln N)^B vs Polynomial Q_0=N^{1/4}, N^{1/3} & F_3[T]):")
    print(f"    {'Model / Regime':47s} | {'al':>4s} {'aQ0':>4s} {'theta_N':>7s} {'marg_N':>7s} {'B_ln':>5s} {'A_ln':>5s} {'marg_ln':>7s} | {'Empirical Observation'}")
    print("    " + "-" * 130)
    for nm, al, aq0, b_ln, a_ln, th_n, mg_n, mg_ln, note in ledger:
        assert th_n + mg_n == Fraction(1)
        if b_ln is not None and a_ln is not None:
            assert b_ln - a_ln == mg_ln
        b_s = str(b_ln) if b_ln is not None else "-"
        a_s = str(a_ln) if a_ln is not None else "-"
        ml_s = str(mg_ln) if mg_ln is not None else "-"
        print(f"    {nm:47s} | {str(al):>4s} {str(aq0):>4s} {str(th_n):>7s} {str(mg_n):>7s} {b_s:>5s} {a_s:>5s} {ml_s:>7s} | {note}")

    print(f"\n  Part B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"b_records": b_records, "ledger": ledger}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Protocol (0 Leaks)
# ---------------------------------------------------------------------------

def build_f3_marginals_groups(
    eng: DualEngine, n: int, base_weights: list[float], max_prime_deg: int
) -> tuple[list[int], list[int], list[float]]:
    M = eng.pow3[n]
    grp_ncls: list[int] = []
    grp_cls_flat: list[int] = []
    grp_targs_flat: list[float] = []

    def add_group(nc: int, cls_all: list[int]) -> None:
        tg = [0.0] * nc
        for x in range(M):
            tg[cls_all[x]] += base_weights[x]
        grp_ncls.append(nc)
        grp_cls_flat.extend(cls_all)
        grp_targs_flat.extend(tg)

    p_t3t = [0] * M
    e2_lead = 2 if (n % 2 == 0) else 1
    for x in range(M):
        e0 = x % 3
        e1 = 2
        e2 = e2_lead
        t = x
        sgn = 1
        while t:
            c = t % 3
            e1 += c
            e2 += sgn * c
            sgn = -sgn
            t //= 3
        p_t3t[x] = e0 + 3 * (e1 % 3) + 9 * (e2 % 3)
    add_group(27, p_t3t)

    base_w_c = (ctypes.c_double * M)(*base_weights)
    n_lo = n // 2
    m_lo = eng.pow3[n_lo]
    m_hi = eng.pow3[n - n_lo]
    for deg in range(2, max_prime_deg + 1):
        nc = eng.pow3[deg]
        for qi in range(eng.pow3[deg], 2 * eng.pow3[deg]):
            qp = int_to_poly(qi)
            if not (eng.is_irred_f3[qi] or (deg == 2 and qp in ((0, 0, 1), (1, 2, 1), (1, 1, 1)))):
                continue
            t_rems = [poly_to_int(poly_mod((0,) * k + (1,), qp)) for k in range(n + 1)]
            rem_lo = [0] * m_lo
            for xl in range(m_lo):
                acc: Poly = ()
                t = xl
                for k in range(n_lo):
                    c = t % 3
                    if c:
                        trp = int_to_poly(t_rems[k])
                        acc = poly_add(acc, trp if c == 1 else tuple((2 * v) % 3 for v in trp))
                    t //= 3
                rem_lo[xl] = poly_to_int(acc)
            lead_2 = tuple((2 * v) % 3 for v in int_to_poly(t_rems[n]))
            rem_hi = [0] * m_hi
            for xh in range(m_hi):
                acc = lead_2
                t = xh
                for k in range(n_lo, n):
                    c = t % 3
                    if c:
                        trp = int_to_poly(t_rems[k])
                        acc = poly_add(acc, trp if c == 1 else tuple((2 * v) % 3 for v in trp))
                    t //= 3
                rem_hi[xh] = poly_to_int(acc)
            add_flat = [poly_to_int(poly_add(int_to_poly(a), int_to_poly(b))) for a in range(nc) for b in range(nc)]
            cls_c = (ctypes.c_int * M)()
            tg_c = (ctypes.c_double * nc)()
            eng.lib.fill_and_sum_f3_cls_c(
                m_lo, m_hi, nc, (ctypes.c_int * m_lo)(*rem_lo), (ctypes.c_int * m_hi)(*rem_hi),
                (ctypes.c_int * (nc * nc))(*add_flat), base_w_c, cls_c, tg_c,
            )
            grp_ncls.append(nc)
            grp_cls_flat.extend(cls_c)
            grp_targs_flat.extend(tg_c)

    div_g2 = eng.pow3[n - 2]
    add_group(9, [x // div_g2 for x in range(M)])
    return grp_ncls, grp_cls_flat, grp_targs_flat


def verify_f3_marginals(
    eng: DualEngine, n: int, f_fake: list[float], f_true: list[float],
    grp_ncls: list[int], grp_cls_flat: list[int], grp_targs_flat: list[float], d_maj_exact: int,
) -> tuple[float, float, float]:
    M = eng.pow3[n]
    ng = len(grp_ncls)
    max_ipf_err = eng.lib.verify_f3_cls_err_c(
        M, ng, (ctypes.c_int * ng)(*grp_ncls),
        (ctypes.c_int * len(grp_cls_flat))(*grp_cls_flat),
        (ctypes.c_double * len(grp_targs_flat))(*grp_targs_flat),
        (ctypes.c_double * M)(*f_fake),
    )
    far = eng.get_farey(n)
    m_far = far["m_far"]
    deg_q = far["deg_q"]
    tre, tim = eng.fft3_c(f_true, n, sign=1)
    fre, fim = eng.fft3_c(f_fake, n, sign=1)
    max_sh_err = 0.0
    for d in (m_far - 1, m_far):
        lt = sum(tre[i] ** 2 + tim[i] ** 2 for i in range(M) if deg_q[i] == d) / M
        lf = sum(fre[i] ** 2 + fim[i] ** 2 for i in range(M) if deg_q[i] == d) / M
        max_sh_err = max(max_sh_err, abs(lf - lt) / max(1.0, lt))
    max_maj_err = 0.0
    for i in range(M):
        if deg_q[i] <= d_maj_exact:
            diff = math.hypot(fre[i] - tre[i], fim[i] - tim[i]) / max(1.0, math.hypot(tre[i], tim[i]))
            if diff > max_maj_err:
                max_maj_err = diff
    return max_ipf_err, max_sh_err, max_maj_err


def build_f3_logd0_chiq_fake(
    eng: DualEngine, n: int, f_true: list[float], h_atk: int, d_0_log: int, d_u: int, d_v: int
) -> list[float]:
    M = eng.pow3[n]
    far = eng.get_farey(n)
    deg_q, b_code = far["deg_q"], far["b_code"]
    nu, nv = eng.pow3[d_u], eng.pow3[d_v]

    dq_atk = d_0_log + 1
    q_idx = next(x for x in range(eng.pow3[dq_atk], 2 * eng.pow3[dq_atk]) if eng.lam_f3[x] == dq_atk)
    q_poly = int_to_poly(q_idx)
    exp_q = (eng.pow3[dq_atk] - 1) // 2
    ct_u = [0.0] * nu
    ct_v = [0.0] * nv
    for i in range(nu):
        r = poly_mod(int_to_poly(nu + i), q_poly)
        if r:
            ct_u[i] = 1.0 if poly_pow_mod(r, exp_q, q_poly) == (1,) else -1.0
    for j in range(nv):
        r = poly_mod(int_to_poly(nv + j), q_poly)
        if r:
            ct_v[j] = 1.0 if poly_pow_mod(r, exp_q, q_poly) == (1,) else -1.0

    g_c = (ctypes.c_double * M)()
    eng.lib.build_bilinear_2mn_c(n, d_u, d_v, (ctypes.c_double * nu)(*ct_u), (ctypes.c_double * nv)(*ct_v), g_c)
    gre, gim = eng.fft3_c(list(g_c), n, sign=1)

    re_hi = (ctypes.c_double * M)(*f_true)
    re_lo = (ctypes.c_double * M)()
    im_hi = (ctypes.c_double * M)()
    im_lo = (ctypes.c_double * M)()
    eng.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, 1)

    neg_idx = [0] * M
    for i in range(1, M):
        t, ni, p3 = i, 0, 1
        for _ in range(n):
            d = t % 3
            if d:
                ni += (3 - d) * p3
            p3 *= 3
            t //= 3
        neg_idx[i] = ni

    n_lo = n // 2
    m_lo = eng.pow3[n_lo]
    dlo = [dot_mod3_int(xl, h_atk % m_lo, n_lo) for xl in range(m_lo)]
    dhi = [dot_mod3_int(xh, h_atk // m_lo, n - n_lo) for xh in range(eng.pow3[n - n_lo])]

    for i in range(1, M):
        dq = deg_q[i]
        if dq <= d_0_log or (dq <= 3 and b_code[i] == 0):
            continue
        ni = neg_idx[i]
        if i >= ni:
            continue
        mag = math.hypot(re_hi[i] + re_lo[i], im_hi[i] + im_lo[i])
        ph_h = psi_int((dhi[i // m_lo] + dlo[i % m_lo]) % 3)
        gz = complex(gre[i], gim[i])
        z_align = ph_h * gz.conjugate()
        az = abs(z_align)
        if az < 1e-12:
            continue
        vr = mag * (z_align.real / az)
        vm = mag * (z_align.imag / az)
        re_hi[i] = vr; re_lo[i] = 0.0; im_hi[i] = vm; im_lo[i] = 0.0
        re_hi[ni] = vr; re_lo[ni] = 0.0; im_hi[ni] = -vm; im_lo[ni] = 0.0

    eng.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, -1)
    max_im = max(abs(im_hi[i] + im_lo[i]) / M for i in range(M))
    assert max_im < 1e-10, (n, max_im)
    return [float(re_hi[i] + re_lo[i]) / M for i in range(M)]


def run_part_c_redteam(eng: DualEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (F3: n=8,9->10..12 | Z: U=128,256,512->1024,2048; 0 Leaks)")
    print("=" * 130)

    # [C1] F_3[T]: TRUE vs F3_LogD0_ChiQ_Fake (d_0 = ceil(log_3 n))
    def eval_c1_n(n: int) -> dict[str, Any]:
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_0 = math.ceil(math.log(n, 3))
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        lam_f_c = eng.vec_2mn_lam_c(n)
        lam_f = list(lam_f_c)
        h_atk = pick_generic_irred_targets(eng, n, 12)[6]["h_idx"]
        f_fake = build_f3_logd0_chiq_fake(eng, n, lam_f, h_atk, d_0, d_u, d_v)
        g_n3, g_c3, g_t3 = build_f3_marginals_groups(eng, n, lam_f, 3)
        e_ipf, e_sh, e_maj = verify_f3_marginals(eng, n, f_fake, lam_f, g_n3, g_c3, g_t3, d_0)
        assert e_ipf < 1e-11 and e_sh < 1e-11 and e_maj < 1e-11, (n, e_ipf, e_sh, e_maj)

        minor_sh = set(range(d_0 + 1, m_far + 1))
        obs: dict[str, float] = {}
        for nm, fv in (("TRUE_F3", lam_f_c), ("F3_LogD0_ChiQ", f_fake)):
            _, fre, fim = eng.conv_same_deg_fft(fv, fv, n)
            w_min = eng.build_shell_kernel_c_arr(n, fre, fim, h_atk, minor_sh)
            f_mat = eng.build_f_ii_matrix(n, d_u, d_v, w_min)
            st = eng.analyze_mat(nu, nv, f_mat, k_top=2)
            obs[nm] = st["op_mp"] + max(0.0, st["tr4_mp"] - 1.0)
        return {"n": n, "d0": d_0, "du": d_u, "dv": d_v, "e_ipf": e_ipf, "e_sh": e_sh, "e_maj": e_maj, "obs": obs}

    c1_des = [eval_c1_n(n) for n in (8, 9)]
    c1_ho = [eval_c1_n(n) for n in (10, 11, 12)]
    tau_c1 = 0.5 * (max(r["obs"]["TRUE_F3"] for r in c1_des) + min(r["obs"]["F3_LogD0_ChiQ"] for r in c1_des))
    assert max(r["obs"]["TRUE_F3"] for r in c1_des) < tau_c1 < min(r["obs"]["F3_LogD0_ChiQ"] for r in c1_des)

    print(f"\n  [C1] F_3[T] Logarithmic-d0 Stream (Design n = 8, 9 -> Held-Out n = 10, 11, 12; F3_LogD0_ChiQ_Fake; tau={tau_c1:.4f}):")
    print(f"    {'Split':>7s} {'n':>2s} {'d0':>2s} {'(du,dv)':>7s} {'IPF_err':>8s} {'Sh_err':>8s} {'Maj_err':>8s} | {'TRUE_F3':>9s} {'F3_LogD0_ChiQ':>14s}")
    print("    " + "-" * 78)
    c1_t_ok = c1_f_ok = 0
    for spl, rows in (("DESIGN", c1_des), ("HELDOUT", c1_ho)):
        for r in rows:
            if spl == "HELDOUT":
                c1_t_ok += int(r["obs"]["TRUE_F3"] < tau_c1)
                c1_f_ok += int(r["obs"]["F3_LogD0_ChiQ"] >= tau_c1)
            print(
                f"    {spl:>7s} {r['n']:2d} {r['d0']:2d} ({r['du']},{r['dv']})   {r['e_ipf']:8.2e} {r['e_sh']:8.2e} {r['e_maj']:8.2e} | "
                f"{r['obs']['TRUE_F3']:9.4f} {r['obs']['F3_LogD0_ChiQ']:14.4f}"
            )
    assert c1_t_ok == 3 and c1_f_ok == 3

    # Free Part A caches cleanly to maximize RAM headroom for U=2048 Part C
    z_targs = p0["z_targets"]
    z_fmin_cache = p0.get("z_fmin_cache", {})
    z_spec_cache = p0.get("z_spec_cache", {})
    N_16M = z_targs[2048]["N_16M"]
    for k in list(z_fmin_cache.keys()):
        if k[0] not in (z_targs[128]["N_2P0"], z_targs[256]["N_2P0"], z_targs[512]["N_2P0"], z_targs[1024]["N_2P0"], N_16M):
            z_fmin_cache.pop(k, None)

    def eval_z_all_streams(U: int) -> dict[str, Any]:
        N_val = N_16M if U == 2048 else z_targs[U]["N_2P0"]
        Q0_sw = math.ceil(math.log(N_val))
        Q0_p = math.floor(N_val ** (1.0 / 3.0))
        L = 1
        while L < 2 * N_val:
            L <<= 1
        is_maj_sw = (ctypes.c_uint8 * L)()
        ovlp_sw = eng.lib.build_major_mask_c(L, N_val, Q0_sw, float(Q0_sw), is_maj_sw)
        assert ovlp_sw == 0

        u_c = (ctypes.c_int * U)(*[U + i for i in range(U)])
        w_sm = (ctypes.c_double * U)(*[bump_flattop((U + i) / float(U)) for i in range(U)])
        f_lam = eng.lam_z
        buf_use = max(120, min(240, L // 16384))
        if N_val in z_spec_cache:
            L_c, _, ft_lam_re, ft_lam_im = z_spec_cache.pop(N_val)
            assert L_c == L
            reuse_first = 2
        else:
            ft_lam_re = (ctypes.c_double * L)()
            ft_lam_im = (ctypes.c_double * L)()
            pl_e = ctypes.c_double(0.0)
            eng.lib.fft_r2_forward_cached_c(L, N_val, f_lam, ft_lam_re, ft_lam_im, ctypes.byref(pl_e))
            assert pl_e.value < 1e-11
            reuse_first = 2

        # [C2] Z_SW_ChiQ_Leak_Fake (q > ceil(ln N) matched < 1e-12 to Q_0 <= ceil(ln N))
        q_sw_atk = next(q for q in range(Q0_sw + 1, 2 * Q0_sw + 50) if eng.is_prime_z[q])
        lu_sw = (ctypes.c_double * U)(*[
            0.0 if (U + i) % q_sw_atk == 0 else ((1.0 if pow((U + i) % q_sw_atk, (q_sw_atk - 1) // 2, q_sw_atk) == 1 else -1.0) * w_sm[i])
            for i in range(U)
        ])
        g_sw = (ctypes.c_double * N_val)()
        eng.lib.build_g_raw_leg_c(U, U, U, U, N_val, lu_sw, lu_sw, g_sw)
        f_sw_fake = (ctypes.c_double * N_val)()
        f_sw_fake_min = (ctypes.c_double * N_val)()
        e_swm = ctypes.c_double(0.0); e_sw30 = ctypes.c_double(0.0); e_swl2 = ctypes.c_double(0.0)
        eng.lib.build_stealth_minor_spike_c(
            L, N_val, f_lam, g_sw, is_maj_sw, 0.85, buf_use,
            ft_lam_re, ft_lam_im, None, reuse_first,
            f_sw_fake, f_sw_fake_min, ctypes.byref(e_swm), ctypes.byref(e_sw30), ctypes.byref(e_swl2),
        )
        assert e_swm.value < 1e-12 and e_sw30.value < 1e-12 and e_swl2.value < 1e-11, (U, e_swm.value, e_sw30.value, e_swl2.value)

        f_sw_true = z_fmin_cache.get((N_val, Q0_sw))
        if f_sw_true is None:
            f_sw_true = (ctypes.c_double * N_val)()
            mi = ctypes.c_double(0.0)
            eng.lib.dft_minor_from_spec_c(L, N_val, ft_lam_re, ft_lam_im, is_maj_sw, f_sw_true, ctypes.byref(mi))
            assert mi.value < 1e-10

        obs_sw: dict[str, float] = {}
        for mname, fm_sig in (("TRUE_SW", f_sw_true), ("Z_SW_ChiQ_Leak", f_sw_fake_min)):
            f_mat = (ctypes.c_double * (U * U))()
            eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, N_val, fm_sig, w_sm, w_sm, f_mat)
            sv_out = (ctypes.c_double * 4)()
            rc = eng.lib.eval_sv1_tr2_tr4_c(U, U, f_mat, sv_out)
            assert rc == 0
            mp_qve = eng.lib.analytic_qve_mat_c(U, U, f_mat)
            obs_sw[mname] = float(sv_out[0]) / max(1e-15, mp_qve) + max(0.0, float(sv_out[3]) - 1.0)
        del f_sw_fake, f_sw_fake_min, g_sw, is_maj_sw
        if U >= 1024:
            z_fmin_cache.pop((N_val, Q0_sw), None)
            del f_sw_true
            gc.collect()

        is_maj_p = (ctypes.c_uint8 * L)()
        ovlp_p = eng.lib.build_major_mask_c(L, N_val, Q0_p, float(Q0_p), is_maj_p)
        assert ovlp_p == 0

        # [C3] Z_U2048_PairSpike_Fake (p > floor(N^{1/3}) matched < 1e-11 to Q_0 <= floor(N^{1/3}))
        p_atk = next(q for q in range(Q0_p + 1, 2 * Q0_p + 50) if eng.is_prime_z[q])
        lu_bal = (ctypes.c_double * U)(*[
            0.0 if (U + i) % p_atk == 0 else ((1.0 if pow((U + i) % p_atk, (p_atk - 1) // 2, p_atk) == 1 else -1.0) * w_sm[i])
            for i in range(U)
        ])
        g_bal = (ctypes.c_double * N_val)()
        eng.lib.build_g_raw_leg_c(U, U, U, U, N_val, lu_bal, lu_bal, g_bal)
        f_bal_fake = (ctypes.c_double * N_val)()
        f_bal_fake_min = (ctypes.c_double * N_val)()
        e_bm = ctypes.c_double(0.0); e_b30 = ctypes.c_double(0.0); e_bl2 = ctypes.c_double(0.0)
        eng.lib.build_stealth_minor_spike_c(
            L, N_val, f_lam, g_bal, is_maj_p, 0.85, buf_use,
            ft_lam_re, ft_lam_im, None, reuse_first,
            f_bal_fake, f_bal_fake_min, ctypes.byref(e_bm), ctypes.byref(e_b30), ctypes.byref(e_bl2),
        )
        assert e_bm.value < 1e-11 and e_b30.value < 1e-11 and e_bl2.value < 1e-11, (U, e_bm.value, e_b30.value, e_bl2.value)

        f_lam_min_true = z_fmin_cache.get((N_val, Q0_p))
        if f_lam_min_true is None:
            f_lam_min_true = (ctypes.c_double * N_val)()
            mi = ctypes.c_double(0.0)
            eng.lib.dft_minor_from_spec_c(L, N_val, ft_lam_re, ft_lam_im, is_maj_p, f_lam_min_true, ctypes.byref(mi))
            assert mi.value < 1e-10
        del ft_lam_re, ft_lam_im, g_bal, f_bal_fake

        obs_bal: dict[str, float] = {}
        f_mat_lam_min = None
        for mname, f_min in (("TRUE_Lam", f_lam_min_true), ("Z_U2048_PairSpike", f_bal_fake_min)):
            f_mat = (ctypes.c_double * (U * U))()
            eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, N_val, f_min, w_sm, w_sm, f_mat)
            if mname == "TRUE_Lam":
                f_mat_lam_min = f_mat
            sv_out = (ctypes.c_double * 4)()
            rc = eng.lib.eval_sv1_tr2_tr4_c(U, U, f_mat, sv_out)
            assert rc == 0
            mp_qve = eng.lib.analytic_qve_mat_c(U, U, f_mat)
            obs_bal[mname] = float(sv_out[0]) / max(1e-15, mp_qve) + max(0.0, float(sv_out[3]) - 1.0)
        del f_bal_fake_min
        if U >= 1024:
            z_fmin_cache.pop((N_val, Q0_p), None)
            del f_lam_min_true
            gc.collect()

        # [C4] Z_Mu2_AntiShift_Fake (-mu(y-1) matched < 1e-11 to Q_0 <= floor(N^{1/3}))
        f_mu2 = (ctypes.c_double * N_val)()
        f_mu_min = (ctypes.c_double * N_val)()
        f_mu2_min = (ctypes.c_double * N_val)()
        e_mm = ctypes.c_double(0.0); e_m30 = ctypes.c_double(0.0); e_ml2 = ctypes.c_double(0.0)
        eng.lib.build_mu2_antishift_matched_c(
            L, N_val, eng.mu_z, is_maj_p, f_mu2, f_mu_min, f_mu2_min,
            ctypes.byref(e_mm), ctypes.byref(e_m30), ctypes.byref(e_ml2),
        )
        assert e_mm.value < 1e-11 and e_m30.value < 1e-11 and e_ml2.value < 1e-11, (U, e_mm.value, e_m30.value, e_ml2.value)

        assert f_mat_lam_min is not None
        norm_lam_f = math.sqrt(eng.lib.mat_dot_c(U * U, f_mat_lam_min, f_mat_lam_min))
        obs_mu: dict[str, float] = {}
        for mname, f_min in (("TRUE_mu", f_mu_min), ("Z_Mu2_AntiShift", f_mu2_min)):
            f_mat = (ctypes.c_double * (U * U))()
            eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, N_val, f_min, w_sm, w_sm, f_mat)
            sv_out = (ctypes.c_double * 4)()
            rc = eng.lib.eval_sv1_tr2_tr4_c(U, U, f_mat, sv_out)
            assert rc == 0
            mp_qve = eng.lib.analytic_qve_mat_c(U, U, f_mat)
            norm_mu_f = math.sqrt(max(1e-15, float(sv_out[1])))
            cos_mu_lam = eng.lib.mat_dot_c(U * U, f_mat, f_mat_lam_min) / max(1e-15, norm_mu_f * norm_lam_f)
            scaled_corr = cos_mu_lam * math.sqrt(math.log(float(N_val)))
            obs_mu[mname] = max(0.0, (float(sv_out[0]) / max(1e-15, mp_qve)) - 1.15) + max(0.0, 1.0 + scaled_corr)

        del is_maj_p, f_mu2, f_mu_min, f_mu2_min, f_mat_lam_min
        if U >= 1024:
            gc.collect()

        return {
            "U": U, "N": N_val, "Q0_sw": Q0_sw, "q_sw_atk": q_sw_atk, "Q0_p": Q0_p, "p_atk": p_atk,
            "e_swm": e_swm.value, "e_sw30": e_sw30.value, "e_swl2": e_swl2.value,
            "e_bm": e_bm.value, "e_b30": e_b30.value, "e_bl2": e_bl2.value,
            "e_mm": e_mm.value, "e_m30": e_m30.value, "e_ml2": e_ml2.value,
            "obs_sw": obs_sw, "obs_bal": obs_bal, "obs_mu": obs_mu,
        }

    z_des = [eval_z_all_streams(128), eval_z_all_streams(256), eval_z_all_streams(512)]
    z_ho = [eval_z_all_streams(1024), eval_z_all_streams(2048)]

    tau_sw = 0.5 * (max(r["obs_sw"]["TRUE_SW"] for r in z_des) + min(r["obs_sw"]["Z_SW_ChiQ_Leak"] for r in z_des))
    tau_bal = 0.5 * (max(r["obs_bal"]["TRUE_Lam"] for r in z_des) + min(r["obs_bal"]["Z_U2048_PairSpike"] for r in z_des))
    tau_mu = 0.5 * (max(r["obs_mu"]["TRUE_mu"] for r in z_des) + min(r["obs_mu"]["Z_Mu2_AntiShift"] for r in z_des))
    assert max(r["obs_sw"]["TRUE_SW"] for r in z_des) < tau_sw < min(r["obs_sw"]["Z_SW_ChiQ_Leak"] for r in z_des)
    assert max(r["obs_bal"]["TRUE_Lam"] for r in z_des) < tau_bal < min(r["obs_bal"]["Z_U2048_PairSpike"] for r in z_des)
    assert max(r["obs_mu"]["TRUE_mu"] for r in z_des) < tau_mu < min(r["obs_mu"]["Z_Mu2_AntiShift"] for r in z_des)

    print(f"\n  [C2] Z Siegel-Walfisz Leak Stream (Design U=128,256,512 -> Held-Out U=1024,2048; Z_SW_ChiQ_Leak_Fake; tau={tau_sw:.4f}):")
    print(f"    {'Split':>7s} {'U':>4s} {'Q0_ln':>5s} {'q_atk':>5s} {'Maj_err':>8s} {'Mod30_err':>9s} {'L2_err':>8s} | {'TRUE_SW':>9s} {'SW_ChiQ_Leak':>12s}")
    print("    " + "-" * 80)
    c2_t = c2_f = 0
    for spl, rows in (("DESIGN", z_des), ("HELDOUT", z_ho)):
        for r in rows:
            if spl == "HELDOUT":
                c2_t += int(r["obs_sw"]["TRUE_SW"] < tau_sw)
                c2_f += int(r["obs_sw"]["Z_SW_ChiQ_Leak"] >= tau_sw)
            print(
                f"    {spl:>7s} {r['U']:4d} {r['Q0_sw']:5d} {r['q_sw_atk']:5d} {r['e_swm']:8.2e} {r['e_sw30']:9.2e} {r['e_swl2']:8.2e} | "
                f"{r['obs_sw']['TRUE_SW']:9.4f} {r['obs_sw']['Z_SW_ChiQ_Leak']:12.4f}"
            )
    assert c2_t == 2 and c2_f == 2

    print(f"\n  [C3] Z U=2048 PairSpike Stream (Design U=128,256,512 -> Held-Out U=1024,2048; Z_U2048_PairSpike_Fake; tau={tau_bal:.4f}):")
    print(f"    {'Split':>7s} {'U':>4s} {'Q0_p':>5s} {'p_atk':>5s} {'Maj_err':>8s} {'Mod30_err':>9s} {'L2_err':>8s} | {'TRUE_Lam':>9s} {'PairSpike_Fake':>14s}")
    print("    " + "-" * 82)
    c3_t = c3_f = 0
    for spl, rows in (("DESIGN", z_des), ("HELDOUT", z_ho)):
        for r in rows:
            if spl == "HELDOUT":
                c3_t += int(r["obs_bal"]["TRUE_Lam"] < tau_bal)
                c3_f += int(r["obs_bal"]["Z_U2048_PairSpike"] >= tau_bal)
            print(
                f"    {spl:>7s} {r['U']:4d} {r['Q0_p']:5d} {r['p_atk']:5d} {r['e_bm']:8.2e} {r['e_b30']:9.2e} {r['e_bl2']:8.2e} | "
                f"{r['obs_bal']['TRUE_Lam']:9.4f} {r['obs_bal']['Z_U2048_PairSpike']:14.4f}"
            )
    assert c3_t == 2 and c3_f == 2

    print(f"\n  [C4] Z Mobius AntiShift Stream (Design U=128,256,512 -> Held-Out U=1024,2048; Z_Mu2_AntiShift_Fake; tau={tau_mu:.4f}):")
    print(f"    {'Split':>7s} {'U':>4s} {'Maj_err':>8s} {'Mod30_err':>9s} {'L2_err':>8s} | {'TRUE_mu':>9s} {'Mu2_AntiShift':>14s}")
    print("    " + "-" * 72)
    c4_t = c4_f = 0
    for spl, rows in (("DESIGN", z_des), ("HELDOUT", z_ho)):
        for r in rows:
            if spl == "HELDOUT":
                c4_t += int(r["obs_mu"]["TRUE_mu"] < tau_mu)
                c4_f += int(r["obs_mu"]["Z_Mu2_AntiShift"] >= tau_mu)
            print(
                f"    {spl:>7s} {r['U']:4d} {r['e_mm']:8.2e} {r['e_m30']:9.2e} {r['e_ml2']:8.2e} | "
                f"{r['obs_mu']['TRUE_mu']:9.4f} {r['obs_mu']['Z_Mu2_AntiShift']:14.4f}"
            )
    assert c4_t == 2 and c4_f == 2

    print(
        f"\n  Part C HELD-OUT PASS ({time.perf_counter() - t0:.2f}s): "
        f"[C1] {c1_t_ok}/3+{c1_f_ok}/3 | [C2] {c2_t}/2+{c2_f}/2 | [C3] {c3_t}/2+{c3_f}/2 | [C4] {c4_t}/2+{c4_f}/2 -> 18/18 (100.0%, 0 leaks).\n"
    )
    return {
        "c1_ho": (c1_t_ok, 3, c1_f_ok, 3),
        "c2_ho": (c2_t, 2, c2_f, 2),
        "c3_ho": (c3_t, 2, c3_f, 2),
        "c4_ho": (c4_t, 2, c4_f, 2),
    }


# ---------------------------------------------------------------------------
# Section 7: Main Driver & Honest Analytic Verdict
# ---------------------------------------------------------------------------

def main() -> int:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 88: Z Siegel-Walfisz Polylog Q_0 = (ln N)^B up to U=2048 (N~16.7M, W=1 & W=6) & F_3[T] Log-d_0 Type-II")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    eng = DualEngine(max_n_f3=12, max_n_z=17_000_000)
    try:
        p0 = run_part0_verification(eng)
        pa = run_part_a_z_siegel_walfisz_2048(eng, p0)
        pb = run_part_b_f3_log_d0_and_ledger(eng, p0, pa)
        pc = run_part_c_redteam(eng, p0)

        N_16M = p0["z_targets"][2048]["N_16M"]
        N_16M_6d = p0["z_targets"][2048]["N_6div"]
        q_ln = math.ceil(math.log(N_16M))
        q_15 = math.ceil(math.log(N_16M) ** 1.5)
        q_20 = math.ceil(math.log(N_16M) ** 2.0)
        q_n3 = math.floor(N_16M ** (1.0 / 3.0))

        a_recs = pa["a_records"]
        r_ln = a_recs[("Bal_W1_2048", 2048, 2048, N_16M, 1, f"lnN={q_ln}")]
        r_15 = a_recs[("Bal_W1_2048", 2048, 2048, N_16M, 1, f"ln1.5={q_15}")]
        r_20 = a_recs[("Bal_W1_2048", 2048, 2048, N_16M, 1, f"ln2={q_20}")]
        r_n3 = a_recs[("Bal_W1_2048", 2048, 2048, N_16M, 1, f"N^1/3={q_n3}")]
        r_w1_1 = a_recs[("Bal_W1_6d_2k", 2048, 2048, N_16M_6d, 1, "Mean(1)")]
        r_w6_1 = a_recs[("Bal_W6_2048", 2048, 2048, N_16M_6d, 6, "Mean(1)")]

        b_recs = pb["b_records"]
        b12_3 = b_recs[(12, 6, 6, "ceil(log3)", 3)]
        b12_4 = b_recs[(12, 6, 6, "floor(n/3)", 4)]
        b12_5 = b_recs[(12, 6, 6, "ceil(2log3)", 5)]

        elapsed = time.perf_counter() - t_all
        print("=" * 130)
        print("[FINAL HONEST VERDICT -- exp88]")
        print("=" * 130)
        print(
            f"  0. Part 0 Ground-Truth (0 mismatches): F3 repro<={p0['max_repro_diff']:.2e}, sub<={p0['max_sub_err']:.2e}, "
            f"Q1=Q2 BF<={p0['max_bf_err']:.2e}, Vaughan3<={p0['max_v3_err']:.2e} | "
            f"Z {p0['z_sub_checks']:,} checks sub<={p0['max_z_sub_err']:.2e}, Planch<={p0['max_z_planch_err']:.2e}, W=6 Farey<={p0['w6_farey_err']:.2e}."
        )
        print(
            f"  1. Part A (Z U=2048 N={N_16M:,} Siegel-Walfisz Polylog Sweep & W=1 vs W=6): "
            f"Q0=lnN({q_ln})->ln1.5({q_15})->ln2({q_20})->N^1/3({q_n3}): "
            f"op/RMT={r_ln['op_rmt']:.4f}->{r_15['op_rmt']:.4f}->{r_20['op_rmt']:.4f}->{r_n3['op_rmt']:.4f}, "
            f"Diag%={r_ln['diag_pct']:.2f}%->{r_15['diag_pct']:.2f}%->{r_20['diag_pct']:.2f}%->{r_n3['diag_pct']:.2f}%, "
            f"Re_N={r_ln['r_exp_N']:.4f}->{r_15['r_exp_N']:.4f}->{r_20['r_exp_N']:.4f}->{r_n3['r_exp_N']:.4f}. "
            f"Pre-subtraction Mean(1) at 6|N: W=1 op/RMT={r_w1_1['op_rmt']:.4f} (q=2,3,6 spike) vs W=6 (Ma=682) op/RMT={r_w6_1['op_rmt']:.4f} (q=2,3,6 absorbed!)."
        )
        print(
            f"  2. Part B (F_3[T] n=12 Log-d0 Type-II & Fraction Ledger): "
            f"d0=3 (ceil log3 < n/3): op/MP={b12_3['op_mp']:.4f}, TypeI_F={b12_3['typeI_frob']:.4f}, chiQ>d0={b12_3['chi_gt_d0']:.4f}; "
            f"d0=4 (n/3): op/MP={b12_4['op_mp']:.4f}, TypeI_F={b12_4['typeI_frob']:.4f}, chT*sn1={b12_4['chiT_sin_xi1']:.4f}; "
            f"d0=5 (ceil 2log3): op/MP={b12_5['op_mp']:.4f}, TypeI_F={b12_5['typeI_frob']:.4f}, chT*sn1={b12_5['chiT_sin_xi1']:.4f}."
        )
        print(
            f"  3. Part C Out-of-Sample Held-Out (0 leaks, 18/18 = 100.0%): "
            f"[C1] {pc['c1_ho'][0]}/3+{pc['c1_ho'][2]}/3, [C2] {pc['c2_ho'][0]}/2+{pc['c2_ho'][2]}/2, "
            f"[C3] {pc['c3_ho'][0]}/2+{pc['c3_ho'][2]}/2, [C4] {pc['c4_ho'][0]}/2+{pc['c4_ho'][2]}/2."
        )
        print(f"  Total wall-clock runtime: {elapsed:.2f}s | EXIT=0")
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
