#!/usr/bin/env python3
"""
exp83_q3_and_Z_unbalanced_FII_U1024_and_CZ_dissection.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 83 (Follow-up to exp73):
  Part 0 -- Exact Ground-Truth Verification (0 mismatches):
            [0A] F_3[T] (n = 8..12): Reproduce exp73/exp69 balanced F_II_minor (> floor(n/3)),
                 cross-check fast Q1=Q2 multi-split C engine against exact brute-force (Q1, Q2)
                 on balanced & unbalanced splits (n = 8, 9), and verify exact 3-term Vaughan
                 identity Lam == I + II_bal + II_unbal (< 1e-13).
            [0B] Z (N <= 4,500,000): Primary vs Linear-SPF vs Python (100k) sieves, Dirichlet
                 identities, exact DFT Plancherel/disjointness & F_all^Z == M_major^Z + F_II_minor^Z
                 up to U = 1024 (N_2P0 = 2,621,422 & full-box N_4M ~ 4.19e6).
  Part A -- F_3[T] Unbalanced (d_u, d_v) F_II_minor (> floor(n/3)) & 3-Term Vaughan (n = 8..12):
            [A1] Sweep unbalanced Goldbach F_II_minor across (3,9), (4,8), (5,7), (6,6) at n = 12
                 (plus n = 8..11 splits): op/MP, Tr4/MP, Diag%, Off/Diag, Off4/D4, Q1=Q2 vs Q1!=Q2
                 percentages in OffDiag_4, R_e, 1bdd/3^n, and RMS(C)/sqrt(nv).
            [A2] Audit 3-term Vaughan (I + II_bal + II_unbal) on F_II_minor (> floor(n/3))
                 across n = 8..12: verify Type I = 0 identically on d_Q > floor(n/3), exact
                 quadratic minor-arc reconstruction, and II_unbal vs II_bal behavior.
  Part B -- Z Binary Goldbach F_II_minor^Z Scaled to U = 1024 (N ~ 4.19e6), Unbalanced
            Heath-Brown Type-II Shells (N^{1/3}, N^{2/3}) & (N^{0.4}, N^{0.6}), & C^Z(u1, u2):
            [B1] Balanced U = 128..1024 (N_2P0 & N_4M ~ 4.19e6, flattop/flat/6|N) + unbalanced
                 (U, V) at N ~ 655k and N ~ 4.19M (UV ~ N/2), sweeping Q_0 in {0, 8, 16, N^{1/4}, N^{1/3}}.
            [B2] Full Z adversarial & 1-bounded Dykstra extremizer battery (chi_q <= 197, a^{it},
                 Ph_Lin, Ph_Quad, RayCl_Z, & v1*/b* anatomy) across U = 1024 & unbalanced shells.
            [B3] Exact integer C^Z(u1, u2) (U = 128..1024 & unbalanced), 0-mismatch Tr4/OffDiag
                 identities, and stratification by gcd(u1, u2) and dyadic |u1 - u2| shells.
            [B4] Exact fractions.Fraction Step-6 margin ledger covering alpha in {1/3, 2/5, 1/2}
                 and Q_0 in {N^{1/4}, N^{1/3}} across F_3[T] and Z.
  Part C -- Out-of-Sample Red-Team Held-Out Audit (0 leaks, 100.0% separation):
            Design n = 8, 9 -> Held-Out n = 10..12 (F_3[T]: TRUE vs F3_Unbal_PairSpike_Fake);
            Design U = 128, 256 -> Held-Out U = 512, 1024 (Z: TRUE vs Z_U1024_PairSpike_Fake,
            Z_Unbal_ChiQ_Fake, and Z_Mu2_AntiShift_Fake; all moment/mod-30/major-arc < 1e-11).
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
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
os.environ.setdefault("OMP_NUM_THREADS", "8")


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Dual-Track Engine (F_3[T] & Z)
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

static int poly_gcd_deg_c(int x_idx, int y_idx) {
    int a[16], b[16], qp[16], rp[16], dqo = -1, dro = -1;
    int ta = x_idx, tb = y_idx;
    for (int i = 0; i < 16; i++) { a[i] = ta % 3; ta /= 3; b[i] = tb % 3; tb /= 3; }
    int da = poly_deg_c(a, 16);
    int db = poly_deg_c(b, 16);
    while (db >= 0) {
        poly_divmod_c(a, da, b, db, qp, &dqo, rp, &dro);
        for (int i = 0; i < 16; i++) { a[i] = b[i]; b[i] = rp[i]; }
        da = db;
        db = dro;
    }
    return da;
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
    int n,
    int m_far,
    int *out_deg_q,
    int *out_q_idx,
    int *out_a_idx,
    int *out_aq_idx,
    int *out_beta_idx,
    int *out_b_code,
    int *out_ord_beta,
    int *out_t_np1
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];

    #pragma omp parallel for schedule(dynamic, 1024)
    for (int idx = 0; idx < M; idx++) {
        if (idx == 0) {
            out_deg_q[0] = 0;
            out_q_idx[0] = 1;
            out_a_idx[0] = 0;
            out_aq_idx[0] = 0;
            out_beta_idx[0] = 0;
            out_b_code[0] = 0;
            out_ord_beta[0] = n + 1;
            out_t_np1[0] = 0;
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
    int n,
    int u_cut,
    int v_cut,
    const int *lam,
    const int8_t *mu,
    double *out_lam_I,
    double *out_lam_II_bal,
    double *out_lam_II_unbal,
    double *out_lam_II_unbal_dk_le_u
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];

    int64_t *m_I = (int64_t *)calloc((size_t)M, sizeof(int64_t));
    int64_t *m_II_bal = (int64_t *)calloc((size_t)M, sizeof(int64_t));
    int64_t *m_II_unb = (int64_t *)calloc((size_t)M, sizeof(int64_t));
    int64_t *m_II_unb_dkle = (int64_t *)calloc((size_t)M, sizeof(int64_t));

    /* 1. Type I_A: sum_{D | F, deg D <= u_cut} mu(D) * deg(F/D) */
    for (int dD = 0; dD <= u_cut; dD++) {
        int dK = n - dD;
        int dlo = pow3[dD], dhi = 2 * pow3[dD];
        int klo = pow3[dK], khi = 2 * pow3[dK];
        for (int di = dlo; di < dhi; di++) {
            int md = (int)mu[di];
            if (!md) continue;
            int64_t val = (int64_t)md * (int64_t)dK;
            for (int ki = klo; ki < khi; ki++) {
                m_I[pmul_f3_int(di, ki) - M] += val;
            }
        }
    }

    /* 2. Type I_B & II_unbal: a_D = (mu_{<=u_cut} * Lam_{<=v_cut})(D) */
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
                int is_dk_le = (dK <= u_cut) ? 1 : 0;
                for (int ki = klo; ki < khi; ki++) {
                    int idx = pmul_f3_int(di, ki) - M;
                    m_II_unb[idx] += val;
                    if (is_dk_le) m_II_unb_dkle[idx] += val;
                }
            }
        }
    }
    free(a_D);

    /* 3. Type II_bal: Lam_{>v_cut}(U) * c_V(V), both deg > floor(n/3) */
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
                    for (int ki = pow3[dk]; ki < 2 * pow3[dk]; ki++) {
                        c_V[pmul_f3_int(di, ki)] -= md;
                    }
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

    /* Map monic M_n -> 2M_n via 2*f_low (mod 3) */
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
        if (out_lam_II_unbal_dk_le_u) out_lam_II_unbal_dk_le_u[x2] = (double)m_II_unb_dkle[f_low];
    }
    free(m_I); free(m_II_bal); free(m_II_unb); free(m_II_unb_dkle);
}

void compute_c_and_dv_c(int nu, int nv, const double *F_mat, double *out_C, double *out_Dv) {
    #pragma omp parallel for schedule(dynamic, 4)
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
            if (out_Dv) out_Dv[(size_t)i * nu + j] = out_Dv[(size_t)j * nu + i] = sd;
        }
    }
}

void build_shell_kernel_c(
    int n,
    const double *rh, const double *rl,
    const double *ih, const double *il,
    const int *deg_q,
    int h_idx,
    int dq_lo,
    int dq_hi,
    double *out_w,
    double *out_max_im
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

/*
 * Fast exact Q1==Q2 Gram matrices C_{Q1=Q2}(u1, u2) for Goldbach F_II_minor
 * across multiple (d_u, d_v) splits simultaneously in ONE Q-FFT pass!
 */
void eval_fgb_q1q2_multi_c(
    int n,
    int d_maj,
    int h_low,
    const double *fre_hi, const double *fre_lo,
    const double *fim_hi, const double *fim_lo,
    const int *deg_q,
    const int *q_idx,
    int n_splits,
    const int *du_arr,
    const int *dv_arr,
    const int *uv_tables_flat,  /* concatenated uv_two_low tables (n_splits * M ints) */
    const int *c_offsets,       /* offset into out_C_same_flat for each split */
    double *out_C_same_flat     /* total size sum_s nu_s^2 */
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
    for (int idx = 0; idx < M; idx++) {
        if (deg_q[idx] > d_maj) q_cnt[q_idx[idx]]++;
    }
    int *q_off = (int *)malloc(sizeof(int) * (size_t)(max_q + 1));
    q_off[0] = 0;
    for (int q = 0; q < max_q; q++) q_off[q + 1] = q_off[q] + q_cnt[q];
    int *q_pts = (int *)malloc(sizeof(int) * (size_t)M);
    int *q_cur = (int *)malloc(sizeof(int) * (size_t)max_q);
    memcpy(q_cur, q_off, sizeof(int) * (size_t)max_q);
    for (int idx = 0; idx < M; idx++) {
        if (deg_q[idx] > d_maj) q_pts[q_cur[q_idx[idx]]++] = idx;
    }
    free(q_cur);

    int *active_qs = (int *)malloc(sizeof(int) * (size_t)max_q);
    int n_act_q = 0;
    for (int q = pow3[d_maj + 1]; q < max_q; q++) {
        if (q_cnt[q] > 0) active_qs[n_act_q++] = q;
    }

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

                const int BLK = 32;
                for (int ib = 0; ib < nu; ib += BLK) {
                    int iend = (ib + BLK < nu) ? (ib + BLK) : nu;
                    for (int jb = ib; jb < nu; jb += BLK) {
                        int jend = (jb + BLK < nu) ? (jb + BLK) : nu;
                        int i = ib;
                        for (; i + 1 < iend; i += 2) {
                            const double *fi0 = &Fq[(size_t)i * nv];
                            const double *fi1 = &Fq[(size_t)(i + 1) * nv];
                            int jstart = jb;
                            if (jb == ib) {
                                for (int ii = i; ii < i + 2; ii++) {
                                    const double *fii = &Fq[(size_t)ii * nv];
                                    for (int jj = ii; jj < i + 2; jj++) {
                                        const double *fjj = &Fq[(size_t)jj * nv];
                                        double acc = 0.0;
                                        #pragma omp simd reduction(+:acc)
                                        for (int k = 0; k < nv; k++) acc += fii[k] * fjj[k];
                                        my_C[(size_t)ii * nu + jj] += acc;
                                    }
                                }
                                jstart = i + 2;
                            }
                            int j = jstart;
                            for (; j + 3 < jend; j += 4) {
                                const double *fj0 = &Fq[(size_t)j * nv];
                                const double *fj1 = &Fq[(size_t)(j + 1) * nv];
                                const double *fj2 = &Fq[(size_t)(j + 2) * nv];
                                const double *fj3 = &Fq[(size_t)(j + 3) * nv];
                                double s00 = 0.0, s01 = 0.0, s02 = 0.0, s03 = 0.0;
                                double s10 = 0.0, s11 = 0.0, s12 = 0.0, s13 = 0.0;
                                #pragma omp simd reduction(+:s00,s01,s02,s03,s10,s11,s12,s13)
                                for (int k = 0; k < nv; k++) {
                                    double a0 = fi0[k], a1 = fi1[k];
                                    double b0 = fj0[k], b1 = fj1[k], b2 = fj2[k], b3 = fj3[k];
                                    s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3;
                                    s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3;
                                }
                                my_C[(size_t)i * nu + j] += s00; my_C[(size_t)i * nu + j + 1] += s01;
                                my_C[(size_t)i * nu + j + 2] += s02; my_C[(size_t)i * nu + j + 3] += s03;
                                my_C[(size_t)(i + 1) * nu + j] += s10; my_C[(size_t)(i + 1) * nu + j + 1] += s11;
                                my_C[(size_t)(i + 1) * nu + j + 2] += s12; my_C[(size_t)(i + 1) * nu + j + 3] += s13;
                            }
                            for (; j < jend; j++) {
                                const double *fj = &Fq[(size_t)j * nv];
                                double s0 = 0.0, s1 = 0.0;
                                #pragma omp simd reduction(+:s0,s1)
                                for (int k = 0; k < nv; k++) {
                                    double bk = fj[k];
                                    s0 += fi0[k] * bk; s1 += fi1[k] * bk;
                                }
                                my_C[(size_t)i * nu + j] += s0;
                                my_C[(size_t)(i + 1) * nu + j] += s1;
                            }
                        }
                        if (i < iend) {
                            const double *fi = &Fq[(size_t)i * nv];
                            int jstart = (jb == ib) ? i : jb;
                            for (int j = jstart; j < jend; j++) {
                                const double *fj = &Fq[(size_t)j * nv];
                                double acc = 0.0;
                                #pragma omp simd reduction(+:acc)
                                for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
                                my_C[(size_t)i * nu + j] += acc;
                            }
                        }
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

/* Brute-force pairwise (Q1, Q2) cross-check for small n <= 9 */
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
            if (deg_q[idx] > d_maj && q_idx[idx] == q) {
                re[idx] = m_re[idx];
                im[idx] = m_im[idx];
            }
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
/* Part 2: Linear Algebra, Exact SVD, Bilinear Eval, & 1-Bounded Opt       */
/* ======================================================================= */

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
                    double f0 = z0[k];
                    double f2 = z1[k];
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
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    g = 0.0;
                    const double *ai = &a[(size_t)i * ld];
                    const double *aj = &a[(size_t)j * ld];
                    #pragma omp simd reduction(+:g)
                    for (int k = 0; k <= j; k++) g += aj[k] * ai[k];
                    for (int k = j + 1; k <= l; k++) g += a[(size_t)k * ld + j] * ai[k];
                    e[j] = g / h;
                    f += e[j] * ai[j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = a[(size_t)i * ld + j];
                    e[j] = g = e[j] - hh * f;
                    double *aj = &a[(size_t)j * ld];
                    const double *ai = &a[(size_t)i * ld];
                    #pragma omp simd
                    for (int k = 0; k <= j; k++) aj[k] -= (f * e[k] + g * ai[k]);
                }
            }
        } else {
            e[i] = a[(size_t)i * ld + l];
        }
        if (out_h) out_h[i] = h;
        d[i] = h;
    }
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

    for (int it = 0; it < 4; it++) {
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

int analyze_f_ii_exact_c(
    int nu,
    int nv,
    const double *F_mat,
    int k_top,
    double *out_sv,
    double *out_U_top,
    double *out_V_top,
    double *out_metrics
) {
    int ld = ((nu & 15) == 0) ? (nu + 9) : nu;
    double *G = (double *)malloc((size_t)nu * ld * sizeof(double));
    double *G0 = (double *)malloc((size_t)nu * nu * sizeof(double));

    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < nu; i++) {
        const double *fi = &F_mat[(size_t)i * nv];
        for (int j = i; j < nu; j++) {
            const double *fj = &F_mat[(size_t)j * nv];
            double acc = 0.0;
            #pragma omp simd reduction(+:acc)
            for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
            G[(size_t)i * ld + j] = G[(size_t)j * ld + i] = acc;
            G0[(size_t)i * nu + j] = G0[(size_t)j * nu + i] = acc;
        }
    }

    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < nu; i++) {
        tr2 += G0[(size_t)i * nu + i];
        tr4 += G0[(size_t)i * nu + i] * G0[(size_t)i * nu + i];
        for (int j = i + 1; j < nu; j++) {
            double v = G0[(size_t)i * nu + j];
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

    double *d = (double *)malloc((size_t)nu * sizeof(double));
    double *e = (double *)malloc((size_t)nu * sizeof(double));
    int k_use = (k_top < nu) ? k_top : nu;
    double max_res = 1e9;
    int fast_ok = 0;

    if (nu > 256 && k_use <= 8) {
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
                    for (int j = 0; j < nv; j++) {
                        double s = 0.0;
                        for (int i = 0; i < nu; i++) s += F_mat[(size_t)i * nv + j] * uk[i];
                        vk[j] = s / sv;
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
                for (int j = 0; j < nv; j++) {
                    double s = 0.0;
                    for (int i = 0; i < nu; i++) s += F_mat[(size_t)i * nv + j] * uk[i];
                    vk[j] = s / sv;
                }
            } else {
                memset(vk, 0, (size_t)nv * sizeof(double));
            }
        }
        free(ord);
    }

    out_metrics[0] = tr2;
    out_metrics[1] = tr4;
    out_metrics[2] = diag_both;
    out_metrics[3] = diag_u;
    out_metrics[4] = diag_v;
    out_metrics[5] = diag_tot;
    out_metrics[6] = off_diag;
    out_metrics[7] = max_res;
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
    double *r_vals = (double *)calloc((size_t)tot_real, sizeof(double));
    double *r_as = (double *)malloc((size_t)tot_real * nu * sizeof(double));
    double *r_bs = (double *)malloc((size_t)tot_real * nv * sizeof(double));

    #pragma omp parallel for schedule(dynamic, 2)
    for (int st = 0; st < tot_real; st++) {
        double *a = &r_as[(size_t)st * nu];
        double *b = &r_bs[(size_t)st * nv];
        int do_pgd = 0;
        if (st < k_sv) {
            const double *uk = &U_top[(size_t)st * nu];
            for (int i = 0; i < nu; i++) a[i] = (uk[i] >= 0.0) ? 1.0 : -1.0;
        } else if (st < 2 * k_sv) {
            int k = st - k_sv;
            const double *vk = &V_top[(size_t)k * nv];
            for (int j = 0; j < nv; j++) b[j] = (vk[j] >= 0.0) ? 1.0 : -1.0;
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv];
                double acc = 0.0;
                #pragma omp simd reduction(+:acc)
                for (int j = 0; j < nv; j++) acc += row[j] * b[j];
                a[i] = (acc >= 0.0) ? 1.0 : -1.0;
            }
        } else if (st < 2 * k_sv + n_real_seeds) {
            int s = st - 2 * k_sv;
            const double *sa = &rseed_a[(size_t)s * nu];
            const double *sb = &rseed_b[(size_t)s * nv];
            double nb = 0.0;
            for (int j = 0; j < nv; j++) { b[j] = sb[j]; nb += fabs(b[j]); }
            if (nb > 0.0) {
                for (int i = 0; i < nu; i++) {
                    const double *row = &F_mat[(size_t)i * nv];
                    double acc = 0.0;
                    #pragma omp simd reduction(+:acc)
                    for (int j = 0; j < nv; j++) acc += row[j] * b[j];
                    a[i] = (acc >= 0.0) ? 1.0 : -1.0;
                }
            } else {
                for (int i = 0; i < nu; i++) a[i] = (sa[i] >= 0.0) ? 1.0 : -1.0;
            }
        } else if (st < 2 * k_sv + n_real_seeds + n_rand_real) {
            int rid = st - (2 * k_sv + n_real_seeds);
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(rid + 1) * 0xBF58476D1CE4E5B9ULL);
            for (int i = 0; i < nu; i++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                a[i] = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
            }
        } else {
            int k = st - (2 * k_sv + n_real_seeds + n_rand_real);
            const double *uk = &U_top[(size_t)k * nu];
            const double *vk = &V_top[(size_t)k * nv];
            double mxu = 1e-12, mxv = 1e-12;
            for (int i = 0; i < nu; i++) if (fabs(uk[i]) > mxu) mxu = fabs(uk[i]);
            for (int j = 0; j < nv; j++) if (fabs(vk[j]) > mxv) mxv = fabs(vk[j]);
            for (int i = 0; i < nu; i++) a[i] = uk[i] / mxu;
            for (int j = 0; j < nv; j++) b[j] = vk[j] / mxv;
            do_pgd = 1;
        }

        if (do_pgd) {
            double step = 0.25;
            for (int it = 0; it < 28; it++) {
                double g_norm = 0.0;
                for (int j = 0; j < nv; j++) {
                    const double *col = &FT[(size_t)j * nu];
                    double g = 0.0;
                    #pragma omp simd reduction(+:g)
                    for (int i = 0; i < nu; i++) g += col[i] * a[i];
                    g_norm += g * g;
                }
                double inv_g = (g_norm > 1e-20) ? (step * sqrt((double)nv) / sqrt(g_norm)) : 0.0;
                for (int j = 0; j < nv; j++) {
                    const double *col = &FT[(size_t)j * nu];
                    double g = 0.0;
                    #pragma omp simd reduction(+:g)
                    for (int i = 0; i < nu; i++) g += col[i] * a[i];
                    double nb = b[j] + inv_g * g;
                    b[j] = (nb > 1.0) ? 1.0 : ((nb < -1.0) ? -1.0 : nb);
                }
                g_norm = 0.0;
                for (int i = 0; i < nu; i++) {
                    const double *row = &F_mat[(size_t)i * nv];
                    double g = 0.0;
                    #pragma omp simd reduction(+:g)
                    for (int j = 0; j < nv; j++) g += row[j] * b[j];
                    g_norm += g * g;
                }
                inv_g = (g_norm > 1e-20) ? (step * sqrt((double)nu) / sqrt(g_norm)) : 0.0;
                for (int i = 0; i < nu; i++) {
                    const double *row = &F_mat[(size_t)i * nv];
                    double g = 0.0;
                    #pragma omp simd reduction(+:g)
                    for (int j = 0; j < nv; j++) g += row[j] * b[j];
                    double na = a[i] + inv_g * g;
                    a[i] = (na > 1.0) ? 1.0 : ((na < -1.0) ? -1.0 : na);
                }
                step *= 0.94;
            }
        }

        double cur_val = 0.0;
        for (int it = 0; it < 35; it++) {
            for (int j = 0; j < nv; j++) {
                const double *col = &FT[(size_t)j * nu];
                double acc = 0.0;
                #pragma omp simd reduction(+:acc)
                for (int i = 0; i < nu; i++) acc += col[i] * a[i];
                b[j] = (acc >= 0.0) ? 1.0 : -1.0;
            }
            double val = 0.0;
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv];
                double acc = 0.0;
                #pragma omp simd reduction(+:acc)
                for (int j = 0; j < nv; j++) acc += row[j] * b[j];
                a[i] = (acc >= 0.0) ? 1.0 : -1.0;
                val += fabs(acc);
            }
            if (fabs(val - cur_val) <= 1e-12 * (val > 1.0 ? val : 1.0)) {
                cur_val = val;
                break;
            }
            cur_val = val;
        }
        double exact_v = 0.0;
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            double r_acc = 0.0;
            #pragma omp simd reduction(+:r_acc)
            for (int j = 0; j < nv; j++) r_acc += row[j] * b[j];
            exact_v += a[i] * r_acc;
        }
        r_vals[st] = fabs(exact_v);
    }

    int best_r_idx = 0;
    for (int st = 1; st < tot_real; st++) {
        if (r_vals[st] > r_vals[best_r_idx]) best_r_idx = st;
    }
    *out_best_real = r_vals[best_r_idx];
    *out_best_r_idx = best_r_idx;
    memcpy(out_ra, &r_as[(size_t)best_r_idx * nu], (size_t)nu * sizeof(double));
    memcpy(out_rb, &r_bs[(size_t)best_r_idx * nv], (size_t)nv * sizeof(double));
    free(r_vals); free(r_as); free(r_bs);

    int tot_cpx = n_cpx_seeds + n_rand_cpx + 1;
    double *c_vals = (double *)calloc((size_t)tot_cpx, sizeof(double));
    double *c_ar = (double *)malloc((size_t)tot_cpx * nu * sizeof(double));
    double *c_am = (double *)malloc((size_t)tot_cpx * nu * sizeof(double));
    double *c_br = (double *)malloc((size_t)tot_cpx * nv * sizeof(double));
    double *c_bm = (double *)malloc((size_t)tot_cpx * nv * sizeof(double));

    #pragma omp parallel for schedule(dynamic, 2)
    for (int st = 0; st < tot_cpx; st++) {
        double *ar = &c_ar[(size_t)st * nu];
        double *am = &c_am[(size_t)st * nu];
        double *br = &c_br[(size_t)st * nv];
        double *bm = &c_bm[(size_t)st * nv];
        if (st == 0) {
            for (int i = 0; i < nu; i++) { ar[i] = out_ra[i]; am[i] = 0.0; }
        } else if (st <= n_cpx_seeds) {
            int s = st - 1;
            const double *sar = &cseed_ar[(size_t)s * nu];
            const double *sam = &cseed_am[(size_t)s * nu];
            for (int i = 0; i < nu; i++) {
                double m = hypot(sar[i], sam[i]);
                if (m > 1e-14) { ar[i] = sar[i] / m; am[i] = sam[i] / m; }
                else { ar[i] = 1.0; am[i] = 0.0; }
            }
        } else {
            int rid = st - 1 - n_cpx_seeds;
            uint64_t rng = 0x517CC1B727220A95ULL ^ ((uint64_t)(rid + 1) * 0x94D049BB133111EBULL);
            for (int i = 0; i < nu; i++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                double ang = 6.28318530717958647692 * ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0);
                ar[i] = cos(ang);
                am[i] = sin(ang);
            }
        }
        double cur_val = 0.0;
        for (int it = 0; it < 35; it++) {
            for (int j = 0; j < nv; j++) {
                const double *col = &FT[(size_t)j * nu];
                double sr = 0.0, sm = 0.0;
                #pragma omp simd reduction(+:sr,sm)
                for (int i = 0; i < nu; i++) {
                    double fv = col[i];
                    sr += fv * ar[i];
                    sm += fv * am[i];
                }
                double m = hypot(sr, sm);
                if (m > 1e-15) { br[j] = sr / m; bm[j] = sm / m; }
                else { br[j] = 1.0; bm[j] = 0.0; }
            }
            double val = 0.0;
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv];
                double sr = 0.0, sm = 0.0;
                #pragma omp simd reduction(+:sr,sm)
                for (int j = 0; j < nv; j++) {
                    double fv = row[j];
                    sr += fv * br[j];
                    sm += fv * bm[j];
                }
                double m = hypot(sr, sm);
                if (m > 1e-15) { ar[i] = sr / m; am[i] = sm / m; val += m; }
                else { ar[i] = 1.0; am[i] = 0.0; }
            }
            if (fabs(val - cur_val) <= 1e-12 * (val > 1.0 ? val : 1.0)) {
                cur_val = val;
                break;
            }
            cur_val = val;
        }
        double vr = 0.0, vm = 0.0;
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            double sr = 0.0, sm = 0.0;
            #pragma omp simd reduction(+:sr,sm)
            for (int j = 0; j < nv; j++) { sr += row[j] * br[j]; sm += row[j] * bm[j]; }
            vr += ar[i] * sr + am[i] * sm;
            vm += ar[i] * sm - am[i] * sr;
        }
        c_vals[st] = hypot(vr, vm);
    }

    int best_c_idx = 0;
    for (int st = 1; st < tot_cpx; st++) {
        if (c_vals[st] > c_vals[best_c_idx]) best_c_idx = st;
    }
    *out_best_cpx = c_vals[best_c_idx];
    *out_best_c_idx = best_c_idx;
    memcpy(out_car, &c_ar[(size_t)best_c_idx * nu], (size_t)nu * sizeof(double));
    memcpy(out_cam, &c_am[(size_t)best_c_idx * nu], (size_t)nu * sizeof(double));
    memcpy(out_cbr, &c_br[(size_t)best_c_idx * nv], (size_t)nv * sizeof(double));
    memcpy(out_cbm, &c_bm[(size_t)best_c_idx * nv], (size_t)nv * sizeof(double));

    free(c_vals); free(c_ar); free(c_am); free(c_br); free(c_bm);
    free(FT);
}

/* ======================================================================= */
/* Part 3: Integer Z Sieve, Fast Radix-2 FFT, Major Arcs, C^Z, & Stealth   */
/* ======================================================================= */

static inline int64_t gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) { int64_t r = a % b; a = b; b = r; }
    return a;
}

void build_z_sieve_c(int64_t max_n, int8_t *is_prime, int8_t *mu, double *lam) {
    if (max_n < 1) return;
    memset(is_prime, 1, (size_t)(max_n + 1));
    memset(mu, 1, (size_t)(max_n + 1));
    memset(lam, 0, (size_t)(max_n + 1) * sizeof(double));
    is_prime[0] = 0; is_prime[1] = 0;
    mu[0] = 0; mu[1] = 1;
    for (int64_t p = 2; p <= max_n; p++) {
        if (!is_prime[p]) continue;
        double lp = log((double)p);
        for (int64_t m = p; m <= max_n; m += p) {
            if (m > p) is_prime[m] = 0;
            mu[m] = (int8_t)(-mu[m]);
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
    int32_t *primes = (int32_t *)malloc((size_t)(max_n / 10 + 2048) * sizeof(int32_t));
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
        for (int m = d; m <= n_lim; m += d) {
            smu[m] += md;
            slam[m] += ld;
        }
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

void fft_r2_c(int L, double *re, double *im, int sign) {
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
    if (L <= 1) return;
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
    int b_len = (L >= 1024) ? 1024 : L;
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
    for (int len = b_len << 1; len <= L; len <<= 1) {
        int half = len >> 1;
        int stride = L / len;
        if (L >= 4096 && len <= L / 4) {
            #pragma omp parallel for schedule(static)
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
        } else {
            for (int base = 0; base < L; base += len) {
                if (half >= 1024) {
                    #pragma omp parallel for schedule(static)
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
                } else {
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
            for (int d = 1; d <= rad; d++) {
                is_maj[d] = 1;
                is_maj[L - d] = 1;
            }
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
    for (int y = 0; y < N; y++) {
        re[y] = f_in[y];
        l2_phys += f_in[y] * f_in[y];
    }
    fft_r2_c(L, re, im, 1);

    double l2_freq = 0.0;
    double *mre = (double *)calloc((size_t)L, sizeof(double));
    double *mim = (double *)calloc((size_t)L, sizeof(double));
    for (int k = 0; k < L; k++) {
        double p2 = re[k] * re[k] + im[k] * im[k];
        l2_freq += p2;
        if (is_maj[k]) {
            mre[k] = re[k];
            mim[k] = im[k];
            re[k] = 0.0;
            im[k] = 0.0;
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
    for (int y = 0; y < N; y++) {
        out_re[y] = f_in[y];
        l2_phys += f_in[y] * f_in[y];
    }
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
        if (is_maj[k]) {
            re[k] = 0.0;
            im[k] = 0.0;
        } else {
            re[k] = spec_re[k];
            im[k] = spec_im[k];
        }
    }
    fft_r2_c(L, re, im, -1);
    double inv_L = 1.0 / (double)L;
    double mx_im = 0.0;
    for (int y = 0; y < L; y++) {
        double im2 = fabs(im[y]) * inv_L;
        if (im2 > mx_im) mx_im = im2;
    }
    *out_max_im = mx_im;
    for (int y = 0; y < N; y++) out_min[y] = re[y] * inv_L;
    free(re); free(im);
}

void dft_minor_only_c(
    int L, int N, const double *f_in, const uint8_t *is_maj,
    double *out_min, double *out_planch_err, double *out_max_im
) {
    double *sre = (double *)malloc((size_t)L * sizeof(double));
    double *sim = (double *)malloc((size_t)L * sizeof(double));
    fft_r2_forward_cached_c(L, N, f_in, sre, sim, out_planch_err);
    dft_minor_from_spec_c(L, N, sre, sim, is_maj, out_min, out_max_im);
    free(sre); free(sim);
}

void build_z_goldbach_rect_mat_c(
    int U0, int nu, int V0, int nv, int64_t N,
    const double *val_arr, const double *wu_vec, const double *wv_vec, double *out_mat
) {
    #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)U0 + i;
        double wu = wu_vec[i];
        double *row = &out_mat[(size_t)i * nv];
        for (int j = 0; j < nv; j++) {
            int64_t v = (int64_t)V0 + j;
            int64_t y = N - u * v;
            if (y >= 1 && y < N) {
                row[j] = wu * wv_vec[j] * val_arr[y];
            } else {
                row[j] = 0.0;
            }
        }
    }
}

static int qve_test_point_c(
    int nu, int nv, const float *V, double mid,
    double *g, double *h, double *h_acc
) {
    for (int j = 0; j < nv; j++) h[j] = 0.0;
    double prev_sum = 0.0;
    for (int it = 0; it < 320; it++) {
        for (int i = 0; i < nu; i++) {
            const float *vi = &V[(size_t)i * nv];
            double acc = 0.0;
            #pragma omp simd reduction(+:acc)
            for (int j = 0; j < nv; j++) acc += (double)vi[j] * h[j];
            double denom = mid - acc;
            if (denom <= 1e-12) return 0;
            g[i] = 1.0 / denom;
        }
        memset(h_acc, 0, (size_t)nv * sizeof(double));
        for (int i = 0; i < nu; i++) {
            double gi = g[i];
            const float *vi = &V[(size_t)i * nv];
            #pragma omp simd
            for (int j = 0; j < nv; j++) h_acc[j] += (double)vi[j] * gi;
        }
        double cur_sum = 0.0;
        for (int j = 0; j < nv; j++) {
            double denom = mid - h_acc[j];
            if (denom <= 1e-12) return 0;
            double hv = 1.0 / denom;
            h[j] = hv;
            cur_sum += hv;
        }
        if (it >= 2 && fabs(cur_sum - prev_sum) <= 2e-6 * (cur_sum > 1.0 ? cur_sum : 1.0)) {
            return 1;
        }
        prev_sum = cur_sum;
    }
    return 0;
}

/* Solve discrete inhomogeneous Schwinger-Dyson QVE edge s_QVE for matrix F (normalized float32 V, SIMD cache-sequential) */
double analytic_qve_mat_c(int nu, int nv, const double *F_mat) {
    size_t sz = (size_t)nu * (size_t)nv;
    double *col_sums = (double *)calloc((size_t)nv, sizeof(double));
    double tr2 = 0.0, max_r = 0.0;
    for (int i = 0; i < nu; i++) {
        const double *fi = &F_mat[(size_t)i * nv];
        double rs = 0.0;
        for (int j = 0; j < nv; j++) {
            double f = fi[j];
            double v2 = f * f;
            rs += v2;
            col_sums[j] += v2;
        }
        tr2 += rs;
        if (rs > max_r) max_r = rs;
    }
    if (tr2 <= 1e-18 || max_r <= 1e-18) { free(col_sums); return 0.0; }
    double max_c = 0.0;
    for (int j = 0; j < nv; j++) if (col_sums[j] > max_c) max_c = col_sums[j];
    free(col_sums);

    double scale = sqrt(max_r);
    double inv_s2 = 1.0 / max_r;
    float *V = (float *)malloc(sz * sizeof(float));
    #pragma omp parallel for schedule(static) if (sz >= 65536)
    for (size_t k = 0; k < sz; k++) {
        double f = F_mat[k];
        V[k] = (float)(f * f * inv_s2);
    }

    double lo = 0.5 * sqrt((tr2 * inv_s2) / (double)(nu > nv ? nu : nv));
    double hi = 1.0 + sqrt(max_c * inv_s2) + 1e-3;
    double *g = (double *)malloc((size_t)nu * sizeof(double));
    double *h = (double *)malloc((size_t)nv * sizeof(double));
    double *h_acc = (double *)malloc((size_t)nv * sizeof(double));
    for (int step = 0; step < 20; step++) {
        if (hi - lo <= 3e-5 * hi) break;
        double mid = 0.5 * (lo + hi);
        if (qve_test_point_c(nu, nv, V, mid, g, h, h_acc)) hi = mid;
        else lo = mid;
    }
    free(V); free(g); free(h); free(h_acc);
    return hi * scale;
}

double compute_rmt_edge_c(int nu, int nv, const double *F_mat, uint64_t seed_in, int n_trials) {
    int ld = ((nu & 15) == 0) ? (nu + 9) : nu;
    double *Fr = (double *)malloc((size_t)nu * nv * sizeof(double));
    double *G = (double *)malloc((size_t)nu * ld * sizeof(double));
    double *d = (double *)malloc((size_t)nu * sizeof(double));
    double *e = (double *)malloc((size_t)nu * sizeof(double));
    double vals[5] = {0};
    int nt = (n_trials < 1) ? 1 : ((n_trials > 5) ? 5 : n_trials);
    for (int t = 0; t < nt; t++) {
        uint64_t rng = seed_in ^ ((uint64_t)(t + 1) * 0x9E3779B97F4A7C15ULL);
        for (size_t k = 0; k < (size_t)nu * nv; k++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            double s = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
            Fr[k] = F_mat[k] * s;
        }
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nu; i++) {
            const double *fi = &Fr[(size_t)i * nv];
            for (int j = i; j < nu; j++) {
                const double *fj = &Fr[(size_t)j * nv];
                double acc = 0.0;
                #pragma omp simd reduction(+:acc)
                for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
                G[(size_t)i * ld + j] = G[(size_t)j * ld + i] = acc;
            }
        }
        tred2_vals_c(nu, ld, G, d, e, NULL);
        tqli_vals_c(nu, d, e);
        double mx = 0.0;
        for (int i = 0; i < nu; i++) if (d[i] > mx) mx = d[i];
        vals[t] = (mx > 0.0) ? sqrt(mx) : 0.0;
    }
    free(Fr); free(G); free(d); free(e);
    for (int i = 0; i < nt - 1; i++)
        for (int j = i + 1; j < nt; j++)
            if (vals[i] > vals[j]) { double x = vals[i]; vals[i] = vals[j]; vals[j] = x; }
    return vals[nt / 2];
}

/* Stratify C^Z(u1, u2) across 6 gcd(u1, u2) shells and n_diff dyadic |u1 - u2| shells */
void stratify_z_c_pairs_c(
    int U0, int nu, const double *C_mat,
    int n_diff_bins,
    double *out_gcd_sum2, double *out_gcd_max2, int64_t *out_gcd_cnt,
    double *out_diff_sum2, double *out_diff_max2, int64_t *out_diff_cnt
) {
    /* gcd bins: 0: g=1, 1: g=2, 2: 3<=g<=5, 3: 6<=g<=15, 4: 16<=g<=63, 5: g>=64 */
    for (int b = 0; b < 6; b++) { out_gcd_sum2[b] = out_gcd_max2[b] = 0.0; out_gcd_cnt[b] = 0; }
    for (int b = 0; b < n_diff_bins; b++) { out_diff_sum2[b] = out_diff_max2[b] = 0.0; out_diff_cnt[b] = 0; }

    for (int i = 0; i < nu; i++) {
        int u1 = U0 + i;
        for (int j = i + 1; j < nu; j++) {
            int u2 = U0 + j;
            double cv = C_mat[(size_t)i * nu + j];
            double c2 = cv * cv;

            int g = (int)gcd64(u1, u2);
            int gb = (g == 1) ? 0 : ((g == 2) ? 1 : ((g <= 5) ? 2 : ((g <= 15) ? 3 : ((g <= 63) ? 4 : 5))));
            out_gcd_sum2[gb] += c2;
            if (c2 > out_gcd_max2[gb]) out_gcd_max2[gb] = c2;
            out_gcd_cnt[gb]++;

            int d = j - i;
            int db = 0;
            int t = d;
            while (t > 1) { t >>= 1; db++; }
            if (db >= n_diff_bins) db = n_diff_bins - 1;
            out_diff_sum2[db] += c2;
            if (c2 > out_diff_max2[db]) out_diff_max2[db] = c2;
            out_diff_cnt[db]++;
        }
    }
}

static void far_minor_window_filter_c(
    int L, int N, const uint8_t *far_blk, const double *win_w,
    double *re, double *im, const double *x_in, double *out_u
) {
    memset(re, 0, (size_t)L * sizeof(double));
    memset(im, 0, (size_t)L * sizeof(double));
    for (int y = 1; y < N; y++) re[y] = x_in[y];
    fft_r2_c(L, re, im, 1);
    for (int k = 0; k < L; k++) {
        if (far_blk[k]) { re[k] = 0.0; im[k] = 0.0; }
    }
    fft_r2_c(L, re, im, -1);
    double inv_L = 1.0 / (double)L;
    out_u[0] = 0.0;
    for (int y = 1; y < N; y++) out_u[y] = win_w[y] * (re[y] * inv_L);
}

/* Build stealth minor-arc perturbation on [1, N-1] orthogonal to BOTH mod-30 sums AND major arcs */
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
        for (int y = 1; y < N; y++) ft_re[y] = f_true[y];
        fft_r2_c(L, ft_re, ft_im, 1);
    } else if (reuse_true_cache == 0) {
        memset(ft_re, 0, (size_t)L * sizeof(double));
        memset(ft_im, 0, (size_t)L * sizeof(double));
        for (int y = 1; y < N; y++) ft_re[y] = f_true[y];
        fft_r2_c(L, ft_re, ft_im, 1);
    }

    int buf = buf_in;
    memcpy(far_blk, is_maj, (size_t)L);
    /* Also block 30-periodic DFT bins explicitly so mod-30 residuals stay < 1e-14 even for L = 2^23 */
    for (int a = 0; a < 30; a++) {
        int kc = (int)llround(((double)a / 30.0) * (double)L) % L;
        if (kc < 0) kc += L;
        far_blk[kc] = 1;
    }
    uint8_t *base_m = (uint8_t *)malloc((size_t)L);
    memcpy(base_m, far_blk, (size_t)L);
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
    free(base_m);
    int y1 = (int)(0.48 * (double)N);
    int y2 = (int)(0.70 * (double)N);
    const double PI = 3.14159265358979323846;
    for (int y = 1; y < N; y++) {
        double wv = 0.0;
        if (y < y1) {
            double s = sin(PI * (double)y / (double)y1);
            double s2 = s * s, s4 = s2 * s2;
            wv += s4 * s4 * s2;
        }
        if (y < y2) {
            double s = sin(PI * (double)y / (double)y2);
            double s2 = s * s, s4 = s2 * s2;
            wv += s4 * s4 * s2;
        }
        win_w[y] = 0.5 * wv;
    }

    far_minor_window_filter_c(L, N, far_blk, win_w, re, im, g_raw, g1);
    if (reuse_true_cache == 1 && g0_raw_io != NULL) {
        memcpy(g0, g0_raw_io, (size_t)N * sizeof(double));
    } else {
        memcpy(re, ft_re, (size_t)L * sizeof(double));
        memcpy(im, ft_im, (size_t)L * sizeof(double));
        for (int k = 0; k < L; k++) {
            if (far_blk[k]) { re[k] = 0.0; im[k] = 0.0; }
        }
        fft_r2_c(L, re, im, -1);
        double inv_L = 1.0 / (double)L;
        g0[0] = 0.0;
        for (int y = 1; y < N; y++) g0[y] = win_w[y] * (re[y] * inv_L);
        if (g0_raw_io) memcpy(g0_raw_io, g0, (size_t)N * sizeof(double));
    }
    free(win_w); free(far_blk);

    /* Ensure exact zero mod-30 mean on g0, g1 (correction < 1e-14, keeps major arcs < 1e-13) */
    double s0[30] = {0}, s1[30] = {0};
    int cnt30[30] = {0};
    for (int y = 1; y < N; y++) { int r = y % 30; s0[r] += g0[y]; s1[r] += g1[y]; cnt30[r]++; }
    for (int y = 1; y < N; y++) {
        int r = y % 30;
        g0[y] -= s0[r] / (double)cnt30[r];
        g1[y] -= s1[r] / (double)cnt30[r];
    }

    double n0 = 0.0, dot01 = 0.0;
    for (int y = 1; y < N; y++) n0 += g0[y] * g0[y];
    n0 = sqrt(n0 > 1e-20 ? n0 : 1.0);
    for (int y = 1; y < N; y++) { g0[y] /= n0; dot01 += g0[y] * g1[y]; }
    double n1 = 0.0;
    for (int y = 1; y < N; y++) { g1[y] -= dot01 * g0[y]; n1 += g1[y] * g1[y]; }
    n1 = sqrt(n1 > 1e-20 ? n1 : 1.0);
    for (int y = 1; y < N; y++) g1[y] /= n1;

    double c0 = 0.0, c1 = 0.0, f_norm2 = 0.0;
    for (int y = 1; y < N; y++) {
        c0 += f_true[y] * g0[y];
        c1 += f_true[y] * g1[y];
        f_norm2 += f_true[y] * f_true[y];
    }
    double r_sub = hypot(c0, c1);
    double theta = (amp_ratio > 1.3) ? 1.3 : amp_ratio;
    double n_c0 = r_sub * cos(theta);
    double n_c1 = r_sub * sin(theta);
    out_fake[0] = 0.0;
    for (int y = 1; y < N; y++) {
        out_fake[y] = f_true[y] + (n_c0 - c0) * g0[y] + (n_c1 - c1) * g1[y];
    }

    double fk_norm2 = 0.0;
    double m30_t[30] = {0}, m30_f[30] = {0};
    for (int y = 1; y < N; y++) {
        fk_norm2 += out_fake[y] * out_fake[y];
        m30_t[y % 30] += f_true[y];
        m30_f[y % 30] += out_fake[y];
    }
    double mx30 = 0.0;
    for (int r = 0; r < 30; r++) {
        double e = fabs(m30_f[r] - m30_t[r]) / (double)N;
        if (e > mx30) mx30 = e;
    }
    *out_max_m30_err = mx30;
    *out_l2_err = fabs(fk_norm2 - f_norm2) / (f_norm2 > 1.0 ? f_norm2 : 1.0);

    memset(re, 0, (size_t)L * sizeof(double));
    memset(im, 0, (size_t)L * sizeof(double));
    for (int y = 1; y < N; y++) re[y] = out_fake[y];
    fft_r2_c(L, re, im, 1);

    double mx_maj = 0.0;
    for (int k = 0; k < L; k++) {
        if (is_maj[k]) {
            double d = hypot(re[k] - ft_re[k], im[k] - ft_im[k]) / (double)N;
            if (d > mx_maj) mx_maj = d;
        }
    }
    *out_max_maj_err = mx_maj;
    if (out_fake_min_opt) {
        for (int k = 0; k < L; k++) {
            if (is_maj[k]) { re[k] = 0.0; im[k] = 0.0; }
        }
        fft_r2_c(L, re, im, -1);
        double inv_L = 1.0 / (double)L;
        for (int y = 0; y < N; y++) out_fake_min_opt[y] = re[y] * inv_L;
    }
    if (own_ft) { free(ft_re); free(ft_im); }
    free(re); free(im); free(g0); free(g1);
}

/* Build Z_Mu2_AntiShift_Fake (-mu(y-1)) matched on major arcs, mod-30 sums, AND L^2 (< 1e-11) */
void build_mu2_antishift_matched_c(
    int L, int N, const int8_t *mu_arr, const uint8_t *is_maj,
    double *out_mu2, double *out_mu_min_opt, double *out_mu2_min_opt,
    double *out_max_maj_err, double *out_max_m30_err, double *out_l2_err
) {
    double *re = (double *)calloc((size_t)L, sizeof(double));
    double *im = (double *)calloc((size_t)L, sizeof(double));
    double *true_re = (double *)calloc((size_t)L, sizeof(double));
    double *true_im = (double *)calloc((size_t)L, sizeof(double));
    double *f_true = (double *)calloc((size_t)N, sizeof(double));
    double *f_anti = (double *)calloc((size_t)N, sizeof(double));
    double *g0 = (double *)calloc((size_t)N, sizeof(double));
    double *g1 = (double *)calloc((size_t)N, sizeof(double));
    double *win_w = (double *)calloc((size_t)N, sizeof(double));
    uint8_t *far_blk = (uint8_t *)calloc((size_t)L, 1);

    double s_t[30] = {0}, l2_true = 0.0;
    int cnt30[30] = {0};
    for (int y = 1; y < N; y++) {
        double tv = (double)mu_arr[y];
        f_true[y] = tv;
        true_re[y] = tv;
        l2_true += tv * tv;
        int r = y % 30;
        s_t[r] += tv;
        cnt30[r]++;
        f_anti[y] = -(double)mu_arr[y - 1];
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
    /* Exact O(L) circular dilation by +-buf */
    uint8_t *base_m = (uint8_t *)malloc((size_t)L);
    memcpy(base_m, far_blk, (size_t)L);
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
    free(base_m);

    int y1 = (int)(0.48 * (double)N);
    int y2 = (int)(0.70 * (double)N);
    const double PI = 3.14159265358979323846;
    for (int y = 1; y < N; y++) {
        double wv = 0.0;
        if (y < y1) {
            double s = sin(PI * (double)y / (double)y1);
            double s2 = s * s, s4 = s2 * s2;
            wv += s4 * s4 * s2;
        }
        if (y < y2) {
            double s = sin(PI * (double)y / (double)y2);
            double s2 = s * s, s4 = s2 * s2;
            wv += s4 * s4 * s2;
        }
        win_w[y] = 0.5 * wv;
    }

    memcpy(re, true_re, (size_t)L * sizeof(double));
    memcpy(im, true_im, (size_t)L * sizeof(double));
    for (int k = 0; k < L; k++) {
        if (far_blk[k]) { re[k] = 0.0; im[k] = 0.0; }
    }
    fft_r2_c(L, re, im, -1);
    double inv_L = 1.0 / (double)L;
    g0[0] = 0.0;
    for (int y = 1; y < N; y++) g0[y] = win_w[y] * (re[y] * inv_L);
    far_minor_window_filter_c(L, N, far_blk, win_w, re, im, f_anti, g1);
    free(win_w); free(far_blk); free(f_anti);

    double s0[30] = {0}, s1[30] = {0};
    for (int y = 1; y < N; y++) { int r = y % 30; s0[r] += g0[y]; s1[r] += g1[y]; }
    for (int y = 1; y < N; y++) {
        int r = y % 30;
        g0[y] -= s0[r] / (double)cnt30[r];
        g1[y] -= s1[r] / (double)cnt30[r];
    }

    double n0 = 0.0, dot01 = 0.0;
    for (int y = 1; y < N; y++) n0 += g0[y] * g0[y];
    n0 = sqrt(n0 > 1e-20 ? n0 : 1.0);
    for (int y = 1; y < N; y++) { g0[y] /= n0; dot01 += g0[y] * g1[y]; }
    double n1 = 0.0;
    for (int y = 1; y < N; y++) { g1[y] -= dot01 * g0[y]; n1 += g1[y] * g1[y]; }
    n1 = sqrt(n1 > 1e-20 ? n1 : 1.0);
    for (int y = 1; y < N; y++) g1[y] /= n1;

    double c0 = 0.0, c1 = 0.0;
    for (int y = 1; y < N; y++) { c0 += f_true[y] * g0[y]; c1 += f_true[y] * g1[y]; }
    double r_sub = hypot(c0, c1);
    double n_c0 = -0.98 * r_sub, n_c1 = sqrt(1.0 - 0.98 * 0.98) * r_sub;
    out_mu2[0] = 0.0;
    for (int y = 1; y < N; y++) {
        out_mu2[y] = f_true[y] + (n_c0 - c0) * g0[y] + (n_c1 - c1) * g1[y];
    }
    free(f_true); free(g0); free(g1);

    /* Verify exact errors */
    double fk_norm2 = 0.0;
    double m30_f[30] = {0};
    for (int y = 1; y < N; y++) {
        fk_norm2 += out_mu2[y] * out_mu2[y];
        m30_f[y % 30] += out_mu2[y];
    }
    double mx30 = 0.0;
    for (int r = 0; r < 30; r++) {
        double e = fabs(m30_f[r] - s_t[r]) / (double)N;
        if (e > mx30) mx30 = e;
    }
    *out_max_m30_err = mx30;
    *out_l2_err = fabs(fk_norm2 - l2_true) / (l2_true > 1.0 ? l2_true : 1.0);

    memset(re, 0, (size_t)L * sizeof(double));
    memset(im, 0, (size_t)L * sizeof(double));
    for (int y = 1; y < N; y++) re[y] = out_mu2[y];
    fft_r2_c(L, re, im, 1);
    double mx_maj = 0.0;
    for (int k = 0; k < L; k++) {
        if (is_maj[k]) {
            double d = hypot(re[k] - true_re[k], im[k] - true_im[k]) / (double)N;
            if (d > mx_maj) mx_maj = d;
        }
    }
    *out_max_maj_err = mx_maj;
    if (out_mu2_min_opt) {
        for (int k = 0; k < L; k++) {
            if (is_maj[k]) { re[k] = 0.0; im[k] = 0.0; }
        }
        fft_r2_c(L, re, im, -1);
        for (int y = 0; y < N; y++) out_mu2_min_opt[y] = re[y] * inv_L;
    }
    if (out_mu_min_opt) {
        for (int k = 0; k < L; k++) {
            if (is_maj[k]) { true_re[k] = 0.0; true_im[k] = 0.0; }
        }
        fft_r2_c(L, true_re, true_im, -1);
        for (int y = 0; y < N; y++) out_mu_min_opt[y] = true_re[y] * inv_L;
    }
    free(re); free(im); free(true_re); free(true_im);
}

/* Fast C99 scalar/vector helper utilities (eliminate giant Python ctypes loops) */
int64_t count_u8_c(int n, const uint8_t *arr) {
    int64_t cnt = 0;
    #pragma omp parallel for reduction(+:cnt) schedule(static) if (n >= 65536)
    for (int i = 0; i < n; i++) if (arr[i]) cnt++;
    return cnt;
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

void fill_z_mu_double_c(int N, const int8_t *mu_z, double *out_mu) {
    for (int i = 0; i < N; i++) out_mu[i] = (double)mu_z[i];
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
    double *d = (double *)malloc((size_t)nu * sizeof(double));
    double *e = (double *)malloc((size_t)nu * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < nu; i++) {
        const double *fi = &F_mat[(size_t)i * nv];
        for (int j = i; j < nu; j++) {
            const double *fj = &F_mat[(size_t)j * nv];
            double acc = 0.0;
            #pragma omp simd reduction(+:acc)
            for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
            G[(size_t)i * ld + j] = G[(size_t)j * ld + i] = acc;
        }
    }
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
    tred2_vals_c(nu, ld, G, d, e, NULL);
    int rc = tqli_vals_c(nu, d, e);
    double mx = 0.0;
    for (int i = 0; i < nu; i++) if (d[i] > mx) mx = d[i];
    double sv1 = (mx > 0.0) ? sqrt(mx) : 0.0;
    double mp_tr4 = (tr2 * tr2) * (1.0 / (double)nu + 1.0 / (double)nv);
    double tr4_mp = tr4 / (mp_tr4 > 1e-15 ? mp_tr4 : 1e-15);
    out_vals[0] = sv1;
    out_vals[1] = tr2;
    out_vals[2] = tr4;
    out_vals[3] = tr4_mp;
    free(G); free(d); free(e);
    return rc;
}
"""


def compile_c_engine() -> ctypes.CDLL:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required"
    tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    c_path = os.path.join(tmpdir.name, "exp83_engine.c")
    dll_name = "exp83_engine.dll" if os.name == "nt" else "exp83_engine.so"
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
    out = [((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)]
    return poly_trim(out)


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


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-15 else 0.0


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
    """Unified C99 + OpenMP engine for F_3[T] (n <= 12) and integer Z (N <= 4,500,000)."""

    def __init__(self, max_n_f3: int = 12, max_n_z: int = 4_500_000) -> None:
        lib = compile_c_engine()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)

        # F_3[T] bindings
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
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp, c_dp, c_dp, c_dp,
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

        # Linear algebra / adversarial bindings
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

        # Z bindings
        lib.build_z_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_dp]
        lib.verify_linear_spf_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_dp]
        lib.verify_linear_spf_sieve_c.restype = ctypes.c_int
        lib.verify_dirichlet_identities_c.argtypes = [ctypes.c_int, c_i8p, c_dp, c_dp]
        lib.verify_dirichlet_identities_c.restype = ctypes.c_int
        lib.fft_r2_c.argtypes = [ctypes.c_int, c_dp, c_dp, ctypes.c_int]
        lib.build_major_mask_c.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_double, c_u8p]
        lib.build_major_mask_c.restype = ctypes.c_int
        lib.dft_major_minor_split_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_u8p, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.fft_r2_forward_cached_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp]
        lib.dft_minor_from_spec_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_u8p, c_dp, c_dp]
        lib.dft_minor_only_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_u8p, c_dp, c_dp, c_dp]
        lib.build_z_goldbach_rect_mat_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.analytic_qve_mat_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp]
        lib.analytic_qve_mat_c.restype = ctypes.c_double
        lib.compute_rmt_edge_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_uint64, ctypes.c_int]
        lib.compute_rmt_edge_c.restype = ctypes.c_double
        lib.stratify_z_c_pairs_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_int,
            c_dp, c_dp, c_i64p, c_dp, c_dp, c_i64p,
        ]
        lib.build_stealth_minor_spike_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_u8p, ctypes.c_double, ctypes.c_int,
            c_dp, c_dp, c_dp, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_mu2_antishift_matched_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i8p, c_u8p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.count_u8_c.argtypes = [ctypes.c_int, c_u8p]
        lib.count_u8_c.restype = ctypes.c_int64
        lib.max_sub_err_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.max_sub_err_c.restype = ctypes.c_double
        lib.fill_f3_vec_2mn_c.argtypes = [ctypes.c_int, c_ip, c_dp]
        lib.max_vaughan3_and_lami_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_ip, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.fill_z_mu_double_c.argtypes = [ctypes.c_int, c_i8p, c_dp]
        lib.build_g_raw_leg_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp,
        ]
        lib.mat_dot_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.mat_dot_c.restype = ctypes.c_double
        lib.eval_sv1_tr2_tr4_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.eval_sv1_tr2_tr4_c.restype = ctypes.c_int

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
        lib.build_z_sieve_c(max_n_z, self.is_prime_z, self.mu_z, self.lam_z)

        self._farey_cache: dict[int, dict[str, Any]] = {}
        self._char_table_cache: dict[int, dict[str, Any]] = {}
        self._chi_eval_cache: dict[Any, Any] = {}
        self._add_tbl_cache: dict[int, list[list[int]]] = {}
        self._hayes_cache: dict[int, dict[str, Any]] = {}
        self._z_dirichlet_cache: dict[int, list[tuple[str, list[complex]]]] = {}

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

    def two_mn_idx(self, n: int, idx_low: int) -> int:
        M = self.pow3[n]
        tmp = idx_low
        mon_low = 0
        p3 = 1
        for _ in range(n):
            mon_low += ((2 * (tmp % 3)) % 3) * p3
            p3 *= 3
            tmp //= 3
        return M + mon_low

    def vec_2mn_lam_c(self, n: int) -> Any:
        M = self.pow3[n]
        out = (ctypes.c_double * M)()
        self.lib.fill_f3_vec_2mn_c(n, self.lam_f3, out)
        return out

    def vec_2mn_lam(self, n: int) -> list[int]:
        arr = self.vec_2mn_lam_c(n)
        return [int(arr[x]) for x in range(self.pow3[n])]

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

    def conv_same_deg_fft(self, f_vals: Any, g_vals: Any, n: int) -> tuple[list[float], Any, Any]:
        M = self.pow3[n]
        if isinstance(f_vals, ctypes.Array):
            fc = f_vals
        else:
            fc = (ctypes.c_double * M)(*f_vals)
        same_fg = 1 if (f_vals is g_vals) else 0
        if same_fg:
            gc = fc
        elif isinstance(g_vals, ctypes.Array):
            gc = g_vals
        else:
            gc = (ctypes.c_double * M)(*g_vals)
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
        out_w = (ctypes.c_double * M)()
        max_im = ctypes.c_double(0.0)
        self.lib.build_shell_kernel_c(
            n, rh, rl, ih, il, deg_q, h_idx, dq_lo, dq_hi, out_w, ctypes.byref(max_im)
        )
        assert max_im.value < 1e-10, (n, max_im.value)
        return out_w

    def build_shell_kernel(self, n: int, f_re_pair: Any, f_im_pair: Any, h_idx: int, allowed_dq: set[int]) -> list[float]:
        return list(self.build_shell_kernel_c_arr(n, f_re_pair, f_im_pair, h_idx, allowed_dq))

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

    def analyze_mat(self, nu: int, nv: int, f_mat: Any, k_top: int = 8) -> dict[str, Any]:
        assert nu <= nv
        k_use = min(k_top, nu)
        sv = (ctypes.c_double * nu)()
        u_top = (ctypes.c_double * (k_use * nu))()
        v_top = (ctypes.c_double * (k_use * nv))()
        metrics = (ctypes.c_double * 9)()
        rc = self.lib.analyze_f_ii_exact_c(nu, nv, f_mat, k_use, sv, u_top, v_top, metrics)
        assert rc == 0, f"tqli failed rc={rc}"
        tr2, tr4, dboth, du_val, dv_val, dtot, offd, eig_res, row_diag4 = [float(metrics[i]) for i in range(9)]
        assert eig_res < 1e-9, f"Eig residual too large: {eig_res}"
        sv_list = [float(sv[i]) for i in range(nu)]
        if tr2 > 1e-12:
            assert abs(sum(s * s for s in sv_list) - tr2) <= 1e-8 * tr2
            assert abs(sum(s ** 4 for s in sv_list) - tr4) <= 1e-7 * tr4
        sv1 = sv_list[0]
        sv2 = sv_list[1] if nu > 1 else 0.0
        mp_edge = math.sqrt(max(0.0, tr2)) * (1.0 / math.sqrt(nu) + 1.0 / math.sqrt(nv))
        mp_tr4 = (tr2 ** 2) * (1.0 / nu + 1.0 / nv)
        u1 = [float(u_top[i]) for i in range(nu)]
        v1 = [float(v_top[j]) for j in range(nv)]
        return {
            "nu": nu, "nv": nv, "f_mat": f_mat, "k_top": k_use,
            "sv": sv_list, "sv1": sv1, "sv2": sv2, "mp_edge": mp_edge,
            "op_mp": sv1 / max(1e-15, mp_edge),
            "tr2": tr2, "tr4": tr4, "mp_tr4": mp_tr4,
            "tr4_mp": tr4 / max(1e-15, mp_tr4),
            "diag_both": dboth, "diag_u": du_val, "diag_v": dv_val,
            "diag_tot": dtot, "off_diag": offd, "row_diag4": row_diag4,
            "u_top": u_top, "v_top": v_top, "u1": u1, "v1": v1,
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
            res = {"m": 0, "N": 1, "gens": [], "dlogs": {(): ()}, "A_dlogs": [()], "t_tuples": [()]}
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
    dmax = min(n - 1, 6)
    for d in range(1, dmax + 1):
        lo, hi = eng.pow3[d], 2 * eng.pow3[d]
        qd = float(eng.pow3[d])
        for p_idx in range(lo, hi):
            if not eng.is_irred_f3[p_idx]:
                continue
            _, rem = poly_divmod(h_poly, int_to_poly(p_idx))
            if not rem:
                s *= qd / (qd - 1.0)
            else:
                s *= (qd * (qd - 2.0)) / ((qd - 1.0) * (qd - 1.0))
    return s


def pick_generic_irred_targets(eng: DualEngine, n: int, max_count: int = 12) -> list[dict[str, Any]]:
    M = eng.pow3[n]
    irreds = [x for x in range(M) if eng.is_irred_f3[M + x]]
    if len(irreds) <= max_count:
        chosen = irreds
    else:
        step = len(irreds) / max_count
        chosen = [irreds[int(i * step)] for i in range(max_count)]
    out = [{"h_idx": h, "poly": int_to_poly(M + h), "ss": singular_series_f3(eng, n, h)} for h in chosen]
    out.sort(key=lambda r: r["ss"])
    return out


# ---------------------------------------------------------------------------
# Section 2: F_3[T] & Z Rectangular Adversary Suites & Auditing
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

    def add_real(name: str, cat: str, au: list[float], bv: list[float]) -> None:
        real_items.append({"name": name, "cat": cat, "au": au, "bv": bv})

    def add_cpx(name: str, cat: str, au: list[complex], bv: list[complex]) -> None:
        cpx_items.append({"name": name, "cat": cat, "au": au, "bv": bv})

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
            add_real(lbl, cat, [z.real for z in cu], [z.real for z in cv])
            if dq >= 2 and (dq == 2 or idx_q < 2):
                k_list = list(range(1, phi // 2)) if dq == 2 else [1, max(1, phi // 4)]
                for kp in sorted(set(k_list)):
                    if kp == phi // 2 or kp <= 0:
                        continue
                    ord_c = phi // math.gcd(phi, kp)
                    zu, zv = get_chi(qi, kp)
                    add_cpx(f"chi_d{dq}[{qname}]_o{ord_c}", f"chi_d{dq}_hi", zu, zv)
                    add_cpx(f"chi_d{dq}[{qname}]_o{ord_c}_conj", f"chi_d{dq}_hi", zu, [z.conjugate() for z in zv])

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
    eng: DualEngine, f_mat: Any, suite: dict[str, Any], st: dict[str, Any], n_rand_real: int = 40, n_rand_cpx: int = 20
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
    }


def build_z_rect_adversary_suite(eng: DualEngine, U0: int, nu: int, V0: int, nv: int) -> dict[str, Any]:
    """
    Build rectangular Z adversary suite on [U0, U0+nu) x [V0, V0+nv):
      - TRUE: Lam*Lam, mu*mu, Const_1*1
      - (i) Primitive Dirichlet characters q <= 30 + Legendre primes up to 197 (for q > Q0 checks!)
      - (ii) Low-t & High-t Archimedean a^{it} (t = 1..50, 150, V^{0.55}, U, V, 2*max(U,V))
      - (iii) Linear e(theta*u) & Quadratic e(theta*u^2) phases
      - (iv) Coupled Ray-Class chi_q * a^{it} and chi_q * e(theta*u)
    """
    real_items: list[dict[str, Any]] = []
    cpx_items: list[dict[str, Any]] = []

    def add_r(name: str, cat: str, au: list[float], bv: list[float], q_mod: int = 0) -> None:
        real_items.append({"name": name, "cat": cat, "au": au, "bv": bv, "q_mod": q_mod})

    def add_c(name: str, cat: str, au: list[complex], bv: list[complex], q_mod: int = 0) -> None:
        cpx_items.append({"name": name, "cat": cat, "au": au, "bv": bv, "q_mod": q_mod})

    lam_u = [float(eng.lam_z[U0 + i]) for i in range(nu)]
    lam_v = [float(eng.lam_z[V0 + j]) for j in range(nv)]
    mu_u = [float(eng.mu_z[U0 + i]) for i in range(nu)]
    mu_v = [float(eng.mu_z[V0 + j]) for j in range(nv)]
    add_r("TRUE:Lam*Lam", "TRUE", lam_u, lam_v)
    add_r("TRUE:mu*mu", "TRUE", mu_u, mu_v)
    add_r("Const_1*1", "Const", [1.0] * nu, [1.0] * nv)

    chi_rep_u: dict[int, list[complex]] = {}
    chi_rep_v: dict[int, list[complex]] = {}
    for q in range(2, 31):
        tmp = q
        pp_list: list[tuple[int, int]] = []
        for d in range(2, q + 1):
            if tmp % d == 0:
                pe = 1
                while tmp % d == 0:
                    tmp //= d
                    pe *= d
                pp_list.append((d, pe))

        def pp_chars(p: int, pe: int) -> list[tuple[Any, bool]]:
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

        char_prod: list[Any] = [lambda x: 1.0 + 0j]
        for p, pe in pp_list:
            pcs = [fn for fn, pr in pp_chars(p, pe) if pr]
            if not pcs:
                char_prod = []
                break
            nxt = []
            for f0 in char_prod:
                for f1 in pcs:
                    nxt.append(lambda x, a=f0, b=f1: a(x) * b(x))
            char_prod = nxt
        if q == 2:
            pu = [1.0 if ((U0 + i) % 2) else -1.0 for i in range(nu)]
            pv = [1.0 if ((V0 + j) % 2) else -1.0 for j in range(nv)]
            add_r("chi2_parity", "chi_q<=30", pu, pv, q_mod=2)
            continue
        max_keep = len(char_prod) if q <= 11 else 3
        for ci, fn in enumerate(char_prod[:max_keep]):
            vu = [fn(U0 + i) for i in range(nu)]
            vv = [fn(V0 + j) for j in range(nv)]
            if ci == 0:
                chi_rep_u[q] = vu
                chi_rep_v[q] = vv
            add_c(f"chi{q}_{ci}_prod", "chi_q<=30", [z.conjugate() for z in vu], vv, q_mod=q)
            add_c(f"chi{q}_{ci}_quot", "chi_q<=30", vu, vv, q_mod=q)
            if max(abs(z.imag) for z in vu) < 1e-12:
                add_r(f"chi{q}_{ci}_re", "chi_q<=30", [z.real for z in vu], [z.real for z in vv], q_mod=q)

    # Legendre primes spanning 31..197 so q > Q0 is ALWAYS populated even when Q0 = N^{1/3} ~ 161!
    for p in (31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 79, 89, 97, 101, 131, 149, 163, 179, 197):
        lu = [0.0 if (U0 + i) % p == 0 else (1.0 if pow((U0 + i) % p, (p - 1) // 2, p) == 1 else -1.0) for i in range(nu)]
        lv = [0.0 if (V0 + j) % p == 0 else (1.0 if pow((V0 + j) % p, (p - 1) // 2, p) == 1 else -1.0) for j in range(nv)]
        add_r(f"leg_{p}", "chi_q>30", lu, lv, q_mod=p)

    # Archimedean a^{it}
    M_ref = max(nu, nv)
    t_list = sorted(set([1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 150.0, round(M_ref ** 0.55, 2), round(4.0 * (M_ref ** 0.55), 2), float(nu), float(nv)]))
    log_u = [math.log(float(U0 + i)) for i in range(nu)]
    log_v = [math.log(float(V0 + j)) for j in range(nv)]
    ait_u_cache: dict[float, list[complex]] = {}
    ait_v_cache: dict[float, list[complex]] = {}
    for t in t_list:
        vu = [complex(math.cos(t * lu), math.sin(t * lu)) for lu in log_u]
        vv = [complex(math.cos(t * lv), math.sin(t * lv)) for lv in log_v]
        ait_u_cache[t] = vu
        ait_v_cache[t] = vv
        cat = "ait_low" if t <= 50.0 else "ait_hi"
        add_c(f"ait_prod(t={t:.1f})", cat, [z.conjugate() for z in vu], vv)
        add_c(f"ait_quot(t={t:.1f})", cat, vu, vv)
        add_r(f"cos_t{t:.1f}", cat, [z.real for z in vu], [z.real for z in vv])
        add_r(f"sin_t{t:.1f}", cat, [z.imag for z in vu], [z.imag for z in vv])

    # Linear & Quadratic additive phases
    phi_g = 0.5 * (math.sqrt(5.0) - 1.0)
    lin_thetas = [
        ("1/3", 1.0 / 3.0), ("1/5", 1.0 / 5.0), ("1/17", 1.0 / 17.0), ("1/31", 1.0 / 31.0),
        ("1/59", 1.0 / 59.0), ("1/137", 1.0 / 137.0), ("phi", phi_g), ("sqrt2-1", math.sqrt(2.0) - 1.0),
        ("3/M", 3.0 / M_ref), ("13/M", 13.0 / M_ref), ("1/3+1/M", 1.0 / 3.0 + 1.0 / M_ref),
    ]
    for lbl, th in lin_thetas:
        eu = [cmath.exp(2j * math.pi * th * (U0 + i)) for i in range(nu)]
        ev = [cmath.exp(2j * math.pi * th * (V0 + j)) for j in range(nv)]
        add_c(f"lin_e({lbl})_pp", "Phase_Lin", [z.conjugate() for z in eu], ev)
        add_c(f"lin_e({lbl})_pm", "Phase_Lin", eu, ev)
        add_r(f"lin_cos({lbl})", "Phase_Lin", [z.real for z in eu], [z.real for z in ev])

    quad_thetas = [
        ("1/2M", 0.5 / M_ref), ("1/M", 1.0 / M_ref), ("3/UV", 3.0 / (nu * nv)),
        ("15/UV", 15.0 / (nu * nv)), ("1/29", 1.0 / 29.0), ("1/59", 1.0 / 59.0), ("phi", phi_g),
    ]
    for lbl, th in quad_thetas:
        qu = [cmath.exp(2j * math.pi * th * ((U0 + i) ** 2)) for i in range(nu)]
        qv = [cmath.exp(2j * math.pi * th * ((V0 + j) ** 2)) for j in range(nv)]
        add_c(f"quad_e({lbl})_pp", "Phase_Quad", [z.conjugate() for z in qu], qv)
        add_c(f"quad_e({lbl})_pm", "Phase_Quad", qu, qv)
        add_r(f"quad_cos({lbl})", "Phase_Quad", [z.real for z in qu], [z.real for z in qv])

    for q in (3, 5, 7, 13, 29):
        if q not in chi_rep_u:
            continue
        cu, cv = chi_rep_u[q], chi_rep_v[q]
        for t in (10.0, 50.0, 150.0, float(nu)):
            au, av = ait_u_cache[t], ait_v_cache[t]
            pu = [c * a for c, a in zip(cu, au)]
            pv = [c * a for c, a in zip(cv, av)]
            add_c(f"Ray(chi{q}*t={t:.0f})", "RayClass_Z", [z.conjugate() for z in pu], pv, q_mod=q)
            add_r(f"Ray_re(chi{q}*t={t:.0f})", "RayClass_Z", [z.real for z in pu], [z.real for z in pv], q_mod=q)
        eu_p = [cmath.exp(2j * math.pi * phi_g * (U0 + i)) for i in range(nu)]
        ev_p = [cmath.exp(2j * math.pi * phi_g * (V0 + j)) for j in range(nv)]
        add_c(f"Ray(chi{q}*e_phi)", "RayClass_Z", [ (c * e).conjugate() for c, e in zip(cu, eu_p)], [c * e for c, e in zip(cv, ev_p)], q_mod=q)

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
        "U0": U0, "V0": V0, "nu": nu, "nv": nv,
        "real_items": real_items, "cpx_items": cpx_items,
        "nr": nr, "nc": nc, "ra_flat": ra_flat, "rb_flat": rb_flat,
        "ca_re": ca_re, "ca_im": ca_im, "cb_re": cb_re, "cb_im": cb_im,
    }


def eval_z_matrix_full_audit(
    eng: DualEngine,
    N_val: int,
    Q0_val: int,
    f_mat: Any,
    suite: dict[str, Any],
    rmt_trials: int = 3,
) -> dict[str, Any]:
    nu, nv = suite["nu"], suite["nv"]
    st = eng.analyze_mat(nu, nv, f_mat, k_top=6)
    mp_qve = eng.lib.analytic_qve_mat_c(nu, nv, f_mat)
    mp_rmt = eng.lib.compute_rmt_edge_c(nu, nv, f_mat, 0x20261214, rmt_trials)

    nr, nc = suite["nr"], suite["nc"]
    r_abs = (ctypes.c_double * nr)()
    r_ray = (ctypes.c_double * nr)()
    c_abs = (ctypes.c_double * nc)()
    c_ray = (ctypes.c_double * nc)()
    eng.lib.eval_bilinear_batches_c(
        nu, nv, f_mat, nr, suite["ra_flat"], suite["rb_flat"], r_abs, r_ray,
        nc, suite["ca_re"], suite["ca_im"], suite["cb_re"], suite["cb_im"], c_abs, c_ray,
    )

    cat_max: dict[str, tuple[float, float, str]] = {}
    chi_gt_q0 = (0.0, "")
    all_hits: list[tuple[float, float, str, str]] = []
    r_scored: list[tuple[float, int]] = []
    for s, it in enumerate(suite["real_items"]):
        av_1b = float(r_abs[s]) / it["scale"]
        rv = float(r_ray[s])
        r_scored.append((av_1b, s))
        all_hits.append((av_1b, rv, it["name"], it["cat"]))
        prev = cat_max.get(it["cat"])
        if prev is None or av_1b > prev[0]:
            cat_max[it["cat"]] = (av_1b, rv, it["name"])
        if it["q_mod"] > Q0_val and av_1b > chi_gt_q0[0]:
            chi_gt_q0 = (av_1b, it["name"])

    c_scored: list[tuple[float, int]] = []
    for s, it in enumerate(suite["cpx_items"]):
        av_1b = float(c_abs[s]) / it["scale"]
        rv = float(c_ray[s])
        c_scored.append((av_1b, s))
        all_hits.append((av_1b, rv, it["name"], it["cat"]))
        prev = cat_max.get(it["cat"])
        if prev is None or av_1b > prev[0]:
            cat_max[it["cat"]] = (av_1b, rv, it["name"])
        if it["q_mod"] > Q0_val and av_1b > chi_gt_q0[0]:
            chi_gt_q0 = (av_1b, it["name"])

    all_hits.sort(key=lambda x: x[0], reverse=True)
    r_scored.sort(reverse=True)
    c_scored.sort(reverse=True)
    top_r_ids = [s for _, s in r_scored[:min(20, nr)]]
    top_c_ids = [s for _, s in c_scored[:min(20, nc)]]
    top_nr, top_nc = len(top_r_ids), len(top_c_ids)

    top_ra = (ctypes.c_double * (top_nr * nu))()
    top_rb = (ctypes.c_double * (top_nr * nv))()
    src_ra, src_rb = suite["ra_flat"], suite["rb_flat"]
    for k, s in enumerate(top_r_ids):
        ctypes.memmove(ctypes.byref(top_ra, k * nu * 8), ctypes.byref(src_ra, s * nu * 8), nu * 8)
        ctypes.memmove(ctypes.byref(top_rb, k * nv * 8), ctypes.byref(src_rb, s * nv * 8), nv * 8)

    top_car = (ctypes.c_double * (top_nc * nu))()
    top_cam = (ctypes.c_double * (top_nc * nu))()
    top_cbr = (ctypes.c_double * (top_nc * nv))()
    top_cbm = (ctypes.c_double * (top_nc * nv))()
    src_car, src_cam = suite["ca_re"], suite["ca_im"]
    src_cbr, src_cbm = suite["cb_re"], suite["cb_im"]
    for k, s in enumerate(top_c_ids):
        ctypes.memmove(ctypes.byref(top_car, k * nu * 8), ctypes.byref(src_car, s * nu * 8), nu * 8)
        ctypes.memmove(ctypes.byref(top_cam, k * nu * 8), ctypes.byref(src_cam, s * nu * 8), nu * 8)
        ctypes.memmove(ctypes.byref(top_cbr, k * nv * 8), ctypes.byref(src_cbr, s * nv * 8), nv * 8)
        ctypes.memmove(ctypes.byref(top_cbm, k * nv * 8), ctypes.byref(src_cbm, s * nv * 8), nv * 8)

    k_sv_opt = min(4, st["k_top"])
    n_rand_r = 16 if nu <= 512 else 8
    n_rand_c = 8 if nu <= 512 else 4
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
        nu, nv, f_mat, k_sv_opt, st["u_top"], st["v_top"],
        top_nr, top_ra, top_rb, n_rand_r,
        top_nc, top_car, top_cam, top_cbr, top_cbm, n_rand_c,
        ctypes.byref(best_real), ctypes.byref(best_r_idx), opt_ra, opt_rb,
        ctypes.byref(best_cpx), ctypes.byref(best_c_idx), opt_car, opt_cam, opt_cbr, opt_cbm,
    )

    r_idx = int(best_r_idx.value)
    if r_idx < k_sv_opt:
        r_src = f"u_{r_idx}"
    elif r_idx < 2 * k_sv_opt:
        r_src = f"v_{r_idx - k_sv_opt}"
    elif r_idx < 2 * k_sv_opt + top_nr:
        r_src = suite["real_items"][top_r_ids[r_idx - 2 * k_sv_opt]]["name"]
    elif r_idx < 2 * k_sv_opt + top_nr + n_rand_r:
        r_src = f"rand_{r_idx - 2 * k_sv_opt - top_nr}"
    else:
        r_src = f"pgd_{r_idx - 2 * k_sv_opt - top_nr - n_rand_r}"

    c_idx = int(best_c_idx.value)
    if c_idx == 0:
        c_src = f"real_win({r_src})"
    elif c_idx <= top_nc:
        c_src = suite["cpx_items"][top_c_ids[c_idx - 1]]["name"]
    else:
        c_src = f"crand_{c_idx - 1 - top_nc}"

    return {
        "st": st, "mp_qve": mp_qve, "mp_rmt": mp_rmt,
        "op_hom": st["op_mp"],
        "op_qve": st["sv1"] / max(1e-15, mp_qve),
        "op_rmt": st["sv1"] / max(1e-15, mp_rmt),
        "diag_pct": 100.0 * st["diag_tot"] / max(1e-15, st["tr4"]),
        "off_diag_rat": st["off_diag"] / max(1e-15, st["diag_tot"]),
        "cat_max": cat_max, "chi_gt_q0": chi_gt_q0, "top_hits": all_hits[:5],
        "best_real": float(best_real.value), "r_src": r_src,
        "best_cpx": float(best_cpx.value), "c_src": c_src,
        "r_exp_N": math.log(max(1e-12, float(best_real.value))) / math.log(float(N_val)),
        "c_exp_N": math.log(max(1e-12, float(best_cpx.value))) / math.log(float(N_val)),
        "opt_rb": [float(opt_rb[j]) for j in range(nv)],
    }


def make_2p0_target(eng: DualEngine, approx_n: int) -> int:
    center = approx_n if approx_n % 2 == 0 else approx_n + 1
    p0 = center // 2
    while p0 > 5 and not (eng.is_prime_z[p0] and p0 % 3 != 0 and p0 % 5 != 0):
        p0 -= 1
    return 2 * p0


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_verification(eng: DualEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact Ground-Truth Verification: F_3[T] (exp73 Repro, Q1=Q2 Cross-Check, 3-Term Vaughan) & Z (N <= 4.5M)")
    print("=" * 124)

    exp69_ref = {
        8:  (1.0634, 1.1182, +0.0352),
        9:  (1.0288, 1.0623, -0.0016),
        10: (1.0543, 1.0964, -0.0010),
        11: (1.1019, 1.1051, +0.0033),
        12: (1.1067, 1.1102, +0.0045),
    }

    print("\n  [0A] F_3[T] (n = 8..12): Balanced Repro, Unbalanced Brute-Force Q1=Q2 Check, & 3-Term Vaughan Identity:")
    print(
        f"    {'n':>2s} | {'op/MP':>7s} {'exp69':>7s} {'Tr4/MP':>7s} {'exp69':>7s} {'Off/Diag':>9s} | "
        f"{'F_sub_err':>10s} {'Q1Q2_BF_err':>11s} {'Vaugh3_err':>11s} {'LamI_hat/M':>11s}"
    )
    print("    " + "-" * 98)

    track_a_base: dict[int, dict[str, Any]] = {}
    max_repro_diff = 0.0
    max_sub_err = 0.0
    max_bf_err = 0.0
    max_v3_err = 0.0
    max_lami_err = 0.0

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
        assert diff < 1e-4, (n, st["op_mp"], r_op, st["tr4_mp"], r_tr4, off_diag_rat, r_od)

        # Verify 3-term Vaughan identity Lam == I + II_bal + II_unbal (< 1e-13) and Lam_I_hat == 0 on dQ > d_maj
        lam_I = (ctypes.c_double * M)()
        lam_II_bal = (ctypes.c_double * M)()
        lam_II_unb = (ctypes.c_double * M)()
        lam_II_unb_dkle = (ctypes.c_double * M)()
        eng.lib.build_vaughan_3term_2mn_c(
            n, d_maj, d_maj, eng.lam_f3, eng.mu_f3,
            lam_I, lam_II_bal, lam_II_unb, lam_II_unb_dkle,
        )
        ire_p, iim_p = eng.fft3_ld_pair(lam_I, n, sign=1)
        v3_err_c = ctypes.c_double(0.0)
        lami_rel_c = ctypes.c_double(0.0)
        eng.lib.max_vaughan3_and_lami_c(
            M, lam_f_c, lam_I, lam_II_bal, lam_II_unb, far["deg_q"], d_maj,
            ire_p[0], ire_p[1], iim_p[0], iim_p[1],
            ctypes.byref(v3_err_c), ctypes.byref(lami_rel_c),
        )
        v3_err = float(v3_err_c.value)
        lami_minor_rel = float(lami_rel_c.value)
        max_v3_err = max(max_v3_err, v3_err)
        max_lami_err = max(max_lami_err, lami_minor_rel)
        assert v3_err < 1e-13 and lami_minor_rel < 1e-13, (n, v3_err, lami_minor_rel)

        # Cross-check multi-split Q1=Q2 engine against brute-force (Q1, Q2) on n = 8, 9 (both balanced & unbalanced!)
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
                    e_s = abs(c_same_multi[off_s + k] - bf_same[k])
                    e_t = abs((bf_same[k] + bf_neq[k]) - C_tot[k])
                    bf_e_n = max(bf_e_n, e_s, e_t)
            max_bf_err = max(max_bf_err, bf_e_n)
            assert bf_e_n < 1e-10, (n, bf_e_n)
            bf_s = f"{bf_e_n:11.2e}"

        track_a_base[n] = {
            "n": n, "M": M, "d_maj": d_maj, "m_far": m_far, "h_targ": h_targ,
            "lam_f_c": lam_f_c, "lre": lre, "lim": lim, "w_min_c": w_min_c,
            "lam_I": lam_I, "lam_II_bal": lam_II_bal,
            "lam_II_unb": lam_II_unb, "lam_II_unb_dkle": lam_II_unb_dkle,
            "ire_p": ire_p, "iim_p": iim_p,
        }
        print(
            f"    {n:2d} | {st['op_mp']:7.4f} {r_op:7.4f} {st['tr4_mp']:7.4f} {r_tr4:7.4f} {off_diag_rat:+9.4f} | "
            f"{sub_err:10.2e} {bf_s:>11s} {v3_err:11.2e} {lami_minor_rel:11.2e}"
        )

    # 0B: Z Sieves up to 4,500,000 + Circle-Method Identity up to U = 1024 (N_2P0 & N_4M ~ 4.19e6)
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

    print(
        f"\n  [0B] Z Sieve Verified up to N={eng.max_n_z:,}: C-vs-Linear-SPF (0 mism) | "
        f"Python ref (0..{py_chk:,}, 0 mism) | Dirichlet (0 mism, err={max_lam_dir_err.value:.2e})."
    )
    print(f"    {'Label':>13s} {'U':>4s} {'N':>9s} {'L_DFT':>9s} {'Q0':>4s} {'Ovlp':>4s} {'Maj%':>6s} | {'PlanchErr':>10s} {'MaxIm':>9s} {'MaxSubErr':>10s}")
    print("    " + "-" * 92)

    z_targets: dict[int, dict[str, int]] = {}
    max_z_sub_err = 0.0
    max_z_planch_err = 0.0
    z_sub_checks = 0
    for U in (128, 256, 512, 1024):
        n2p = make_2p0_target(eng, int(round(2.5 * U * U)))
        n6d = 6 * int(round(2.5 * U * U / 6.0))
        if n6d == n2p:
            n6d += 6
        z_targets[U] = {"N_2P0": n2p, "N_6div": n6d}
    # Full-box N_4M ~ 4.19e6 just below 2^22 = 4,194,304 (strictly > 2047^2 = 4,190,209 so 100% interior at U=1024!)
    N_4M = make_2p0_target(eng, 4_194_290)
    assert 2047 * 2047 < N_4M < 4_194_304
    z_targets[1024]["N_4M"] = N_4M
    N_4M_6div = 6 * (N_4M // 6)
    if N_4M_6div == N_4M:
        N_4M_6div -= 6
    z_targets[1024]["N_4M_6div"] = N_4M_6div

    chk_list = [
        ("U128_2P0", 128, z_targets[128]["N_2P0"]),
        ("U256_2P0", 256, z_targets[256]["N_2P0"]),
        ("U512_2P0", 512, z_targets[512]["N_2P0"]),
        ("U1024_2P0", 1024, z_targets[1024]["N_2P0"]),
        ("U1024_N4M", 1024, N_4M),
    ]
    z_fmin_cache: dict[tuple[int, int], Any] = {}
    for lbl, U, N_val in chk_list:
        L = 1
        while L < 2 * N_val:
            L <<= 1
        f_lam = eng.lam_z
        w_flat = (ctypes.c_double * U)(*([1.0] * U))
        F_all = (ctypes.c_double * (U * U))()
        eng.lib.build_z_goldbach_rect_mat_c(U, U, U, U, N_val, f_lam, w_flat, w_flat, F_all)

        Q0 = int(N_val ** (1.0 / 3.0))
        is_maj = (ctypes.c_uint8 * L)()
        ovlp = eng.lib.build_major_mask_c(L, N_val, Q0, float(Q0), is_maj)
        assert ovlp == 0, (lbl, Q0, ovlp)
        m_maj = (ctypes.c_double * N_val)()
        f_min = (ctypes.c_double * N_val)()
        pl_err = ctypes.c_double(0.0)
        mx_im = ctypes.c_double(0.0)
        eng.lib.dft_major_minor_split_c(L, N_val, f_lam, is_maj, m_maj, f_min, ctypes.byref(pl_err), ctypes.byref(mx_im))
        assert pl_err.value < 1e-12 and mx_im.value < 1e-10, (lbl, pl_err.value, mx_im.value)
        max_z_planch_err = max(max_z_planch_err, pl_err.value)

        M_mat = (ctypes.c_double * (U * U))()
        F_min_mat = (ctypes.c_double * (U * U))()
        eng.lib.build_z_goldbach_rect_mat_c(U, U, U, U, N_val, m_maj, w_flat, w_flat, M_mat)
        eng.lib.build_z_goldbach_rect_mat_c(U, U, U, U, N_val, f_min, w_flat, w_flat, F_min_mat)

        sub_e = float(eng.lib.max_sub_err_c(U * U, F_all, M_mat, F_min_mat))
        z_fmin_cache[(N_val, Q0)] = f_min
        z_sub_checks += U * U
        max_z_sub_err = max(max_z_sub_err, sub_e)
        assert sub_e < 1e-12, (lbl, sub_e)
        maj_pct = 100.0 * float(eng.lib.count_u8_c(L, is_maj)) / float(L)
        print(
            f"    {lbl:>13s} {U:4d} {N_val:9,d} {L:9,d} {Q0:4d} {ovlp:4d} {maj_pct:6.2f} | "
            f"{pl_err.value:10.2e} {mx_im.value:9.2e} {sub_e:10.2e}"
        )

    print(
        f"\n  Part 0 PASS ({time.perf_counter() - t0:.2f}s): F3 repro<={max_repro_diff:.2e}, sub<={max_sub_err:.2e}, "
        f"Q1Q2_BF<={max_bf_err:.2e}, Vaughan3<={max_v3_err:.2e}, LamI_hat<={max_lami_err:.2e} | "
        f"Z {z_sub_checks:,} checks sub<={max_z_sub_err:.2e}, Planch<={max_z_planch_err:.2e} (0 mismatches).\n"
    )
    return {
        "track_a_base": track_a_base, "z_targets": z_targets, "z_fmin_cache": z_fmin_cache,
        "max_repro_diff": max_repro_diff, "max_sub_err": max_sub_err, "max_bf_err": max_bf_err,
        "max_v3_err": max_v3_err, "max_lami_err": max_lami_err,
        "max_z_sub_err": max_z_sub_err, "max_z_planch_err": max_z_planch_err, "z_sub_checks": z_sub_checks,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Unbalanced (d_u, d_v) & 3-Term Vaughan Audit (n = 8..12)
# ---------------------------------------------------------------------------

def run_part_a_f3_unbal_and_vaughan(eng: DualEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART A] F_3[T]: Unbalanced (d_u, d_v) F_II_minor (> floor(n/3)) Sweep & 3-Term Vaughan (I + II_bal + II_unbal) (n = 8..12)")
    print("=" * 124)

    base = p0["track_a_base"]
    splits_by_n = {
        8:  [(2, 6), (3, 5), (4, 4)],
        9:  [(2, 7), (3, 6), (4, 5)],
        10: [(3, 7), (4, 6), (5, 5)],
        11: [(2, 9), (3, 8), (4, 7), (5, 6)],
        12: [(3, 9), (4, 8), (5, 7), (6, 6)],
    }

    print("\n  [A1] Unbalanced (d_u, d_v) Sweep on Goldbach F_II_minor (> floor(n/3)) Across n = 8..12:")
    print(
        f"    {'n':>2s} {'(du,dv)':>7s} {'alpha':>6s} | {'op/MP':>6s} {'Tr4/MP':>7s} {'Diag%':>6s} {'Off/Diag':>9s} {'Off4/D4':>9s} | "
        f"{'Q1=Q2%':>7s} {'Q1!=Q2%':>8s} {'2ReX%':>7s} | {'R_e':>6s} {'1bdd/3^n':>8s} {'RMS(C)/snv':>10s}"
    )
    print("    " + "-" * 119)

    unbal_recs: dict[tuple[int, int, int], dict[str, Any]] = {}
    f3_suite_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
    for n in range(8, 13):
        rec = base[n]
        M = rec["M"]
        far = eng.get_farey(n)
        splits = splits_by_n[n]
        n_sp = len(splits)
        du_c = (ctypes.c_int * n_sp)(*[s[0] for s in splits])
        dv_c = (ctypes.c_int * n_sp)(*[s[1] for s in splits])
        uv_flat = (ctypes.c_int * (n_sp * M))()
        c_offs = (ctypes.c_int * n_sp)()
        off_cur = 0
        for si, (du, dv) in enumerate(splits):
            tbl = (ctypes.c_int * M)()
            eng.lib.build_uv_two_low_table_c(n, du, dv, tbl)
            ctypes.memmove(ctypes.byref(uv_flat, si * M * 4), tbl, M * 4)
            c_offs[si] = off_cur
            off_cur += eng.pow3[du] ** 2
        c_same_multi = (ctypes.c_double * off_cur)()
        eng.lib.eval_fgb_q1q2_multi_c(
            n, rec["d_maj"], rec["h_targ"], rec["lre"][0], rec["lre"][1], rec["lim"][0], rec["lim"][1],
            far["deg_q"], far["q_idx"], n_sp, du_c, dv_c, uv_flat, c_offs, c_same_multi,
        )

        for si, (du, dv) in enumerate(splits):
            nu, nv = eng.pow3[du], eng.pow3[dv]
            f_mat = eng.build_f_ii_matrix(n, du, dv, rec["w_min_c"])
            st = eng.analyze_mat(nu, nv, f_mat, k_top=6)
            C_tot = (ctypes.c_double * (nu * nu))()
            Dv_tot = (ctypes.c_double * (nu * nu))()
            eng.lib.compute_c_and_dv_c(nu, nv, f_mat, C_tot, Dv_tot)

            off_s = c_offs[si]
            offdiag_4 = 0.0
            e_q1q2 = 0.0
            e_q1neq2 = 0.0
            e_cross = 0.0
            for u1 in range(nu):
                for u2 in range(u1 + 1, nu):
                    idx = u1 * nu + u2
                    tot = C_tot[idx]
                    q_eq = c_same_multi[off_s + idx]
                    q_ne = tot - q_eq
                    offdiag_4 += 2.0 * tot * tot
                    e_q1q2 += 2.0 * q_eq * q_eq
                    e_q1neq2 += 2.0 * q_ne * q_ne
                    e_cross += 2.0 * (2.0 * q_eq * q_ne)

            recon_err = abs((e_q1q2 + e_q1neq2 + e_cross) - offdiag_4) / max(1e-15, offdiag_4)
            assert recon_err < 1e-11, (n, du, dv, recon_err)

            suite = build_f3_adversary_suite(eng, n, du, dv)
            f3_suite_cache[(n, du, dv)] = suite
            adv = run_f3_adversary_audit(eng, f_mat, suite, st)

            diag_pct = 100.0 * st["diag_tot"] / max(1e-15, st["tr4"])
            off_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
            off4_d4 = offdiag_4 / max(1e-15, st["diag_tot"])
            den_off4 = max(1e-15, offdiag_4)
            p_eq = 100.0 * e_q1q2 / den_off4
            p_ne = 100.0 * e_q1neq2 / den_off4
            p_cr = 100.0 * e_cross / den_off4
            rms_c = math.sqrt(offdiag_4 / max(1, nu * (nu - 1)))
            rms_snv = rms_c / math.sqrt(float(nv))
            r_e = math.log(max(1e-12, adv["best_real"]), 3) / float(n)

            unbal_recs[(n, du, dv)] = {
                "st": st, "adv": adv, "diag_pct": diag_pct, "off_rat": off_rat,
                "off4_d4": off4_d4, "p_eq": p_eq, "p_ne": p_ne, "p_cr": p_cr,
                "r_e": r_e, "rms_snv": rms_snv, "offdiag_4": offdiag_4,
            }
            print(
                f"    {n:2d} ({du},{dv})   {du/n:6.4f} | {st['op_mp']:6.4f} {st['tr4_mp']:7.4f} {diag_pct:6.2f} {off_rat:+9.4f} {off4_d4:9.5f} | "
                f"{p_eq:7.2f} {p_ne:8.2f} {p_cr:+7.2f} | {r_e:6.4f} {adv['best_real']/M:8.4f} {rms_snv:10.4f}"
            )

    # [A2] 3-Term Vaughan (I + II_bal + II_unbal) Audit on F_II_minor (> floor(n/3)) across n = 8..12
    print("\n  [A2] 3-Term Vaughan (Lam = I + II_bal + II_unbal) on F_II_minor (> floor(n/3)) (n = 8..12):")
    print(
        f"    {'n':>2s} {'(du,dv)':>7s} {'Term (on F_II_minor)':26s} | {'op/MP':>6s} {'Tr4/MP':>7s} {'Diag%':>6s} {'Off/Diag':>9s} | "
        f"{'||F||_F/||F_min||':>17s} {'R_e':>6s} {'ReconErr':>10s}"
    )
    print("    " + "-" * 116)

    vaughan_recs: dict[tuple[int, int, int, str], dict[str, Any]] = {}
    max_q_recon_err = 0.0
    max_ix_err = 0.0

    for n in range(8, 13):
        rec = base[n]
        M = rec["M"]
        d_maj, m_far, h_targ = rec["d_maj"], rec["m_far"], rec["h_targ"]
        minor_sh = set(range(d_maj + 1, m_far + 1))

        lam_II_bal = rec["lam_II_bal"]
        lam_II_unb = rec["lam_II_unb"]
        lam_II_unb_dkle = rec["lam_II_unb_dkle"]

        b_re, b_im = eng.fft3_ld_pair(lam_II_bal, n, sign=1)
        u_re, u_im = eng.fft3_ld_pair(lam_II_unb, n, sign=1)
        ud_re, ud_im = eng.fft3_ld_pair(lam_II_unb_dkle, n, sign=1)

        w_I = eng.build_shell_kernel_c_arr(n, rec["ire_p"], rec["iim_p"], h_targ, minor_sh)
        w_bal = eng.build_shell_kernel_c_arr(n, b_re, b_im, h_targ, minor_sh)
        w_unb = eng.build_shell_kernel_c_arr(n, u_re, u_im, h_targ, minor_sh)
        w_unb_dkle = eng.build_shell_kernel_c_arr(n, ud_re, ud_im, h_targ, minor_sh)
        w_min = rec["w_min_c"]

        ix_err = max(abs(w_I[i]) for i in range(M))
        q_err = max(abs((w_I[i] + w_bal[i] + w_unb[i]) - w_min[i]) for i in range(M))
        norm_min = math.sqrt(eng.lib.mat_dot_c(M, w_min, w_min))
        rel_ix = ix_err / max(1.0, norm_min)
        rel_q = q_err / max(1.0, norm_min)
        max_ix_err = max(max_ix_err, rel_ix)
        max_q_recon_err = max(max_q_recon_err, rel_q)
        assert rel_ix < 1e-13 and rel_q < 1e-13, (n, rel_ix, rel_q)

        # Evaluate on balanced (n//2, n - n//2) for n=8..12 AND unbalanced (4,8), (3,9) at n=12
        eval_splits = [(n // 2, n - (n // 2))]
        if n == 12:
            eval_splits.extend([(4, 8), (3, 9)])
        has_dkle = eng.lib.mat_dot_c(M, w_unb_dkle, w_unb_dkle) > 1e-18
        for du, dv in eval_splits:
            nu, nv = eng.pow3[du], eng.pow3[dv]
            suite = f3_suite_cache.get((n, du, dv))
            if suite is None:
                suite = build_f3_adversary_suite(eng, n, du, dv)
                f3_suite_cache[(n, du, dv)] = suite
            f_true_mat = eng.build_f_ii_matrix(n, du, dv, w_min)
            norm_true = math.sqrt(eng.lib.mat_dot_c(nu * nv, f_true_mat, f_true_mat))
            specs_v = [
                ("F_min (Lam = I+IIb+IIu)", w_min),
                ("II_bal (deg u,v > n/3)", w_bal),
                ("II_unbal (mu<=n/3*Lam<=n/3)", w_unb),
            ]
            if has_dkle:
                specs_v.append(("II_unbal_sub (dK <= n/3)", w_unb_dkle))
            specs_v.append(("Type I (deg D <= n/3)", w_I))

            for lbl, wk in specs_v:
                if "F_min" in lbl:
                    ur = unbal_recs[(n, du, dv)]
                    st = ur["st"]
                    frob = math.sqrt(st["tr2"])
                    r_e = ur["r_e"]
                    diag_pct = ur["diag_pct"]
                    off_rat = ur["off_rat"]
                else:
                    fm = eng.build_f_ii_matrix(n, du, dv, wk)
                    if "Type I" in lbl:
                        tr2_ti = eng.lib.mat_dot_c(nu * nv, fm, fm)
                        frob = math.sqrt(max(0.0, tr2_ti))
                        if frob <= 1e-12 * max(1.0, norm_true):
                            st = {"op_mp": 0.0, "tr4_mp": 0.0, "tr2": tr2_ti}
                        else:
                            st = eng.analyze_mat(nu, nv, fm, k_top=4)
                        r_e = 0.0
                        diag_pct = 0.0
                        off_rat = 0.0
                    else:
                        st = eng.analyze_mat(nu, nv, fm, k_top=4)
                        frob = math.sqrt(st["tr2"])
                        adv = run_f3_adversary_audit(eng, fm, suite, st, n_rand_real=8, n_rand_cpx=4)
                        r_e = math.log(max(1e-12, adv["best_real"]), 3) / float(n)
                        diag_pct = 100.0 * st["diag_tot"] / max(1e-15, st["tr4"])
                        off_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
                vaughan_recs[(n, du, dv, lbl)] = {
                    "st": st, "diag_pct": diag_pct, "off_rat": off_rat,
                    "frob_rat": frob / max(1e-15, norm_true), "r_e": r_e,
                }
                print(
                    f"    {n:2d} ({du},{dv}) {lbl:26s} | {st['op_mp']:6.4f} {st['tr4_mp']:7.4f} {diag_pct:6.2f} {off_rat:+9.4f} | "
                    f"{frob/max(1e-15,norm_true):17.4f} {r_e:6.4f} {rel_q if 'Lam' in lbl else rel_ix:10.2e}"
                )

    print(
        f"\n  Part A completed cleanly in {time.perf_counter() - t0:.2f}s "
        f"(Type I minor err<={max_ix_err:.2e}, Vaughan quad minor recon err<={max_q_recon_err:.2e}, 0 mismatches).\n"
    )
    return {
        "unbal_recs": unbal_recs, "vaughan_recs": vaughan_recs,
        "max_ix_err": max_ix_err, "max_q_recon_err": max_q_recon_err,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- Z Scaling to U=1024 (N~4.19M), Unbalanced, C^Z, & Ledger
# ---------------------------------------------------------------------------

def run_part_b_z_1024_unbal_and_cz(eng: DualEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART B] Z Binary Goldbach F_II_minor^Z: U = 128..1024 (N ~ 4.19e6), Unbalanced (N^{1/3}, N^{2/3}), & C^Z(u1, u2)")
    print("=" * 124)

    z_targs = p0["z_targets"]
    b_records: dict[tuple[str, int, int, int, str], dict[str, Any]] = {}
    cz_records: dict[tuple[str, int, int, int, str], dict[str, Any]] = {}

    # Cache forward FFT spectra and precomputed f_min per (N_val, Q0)
    spec_cache: dict[int, tuple[int, Any, Any, Any]] = {}
    z_fmin_cache = p0.get("z_fmin_cache", {})

    def get_z_signals(N_val: int, Q0: int) -> Any:
        if Q0 <= 0:
            return eng.lam_z
        if (N_val, Q0) in z_fmin_cache:
            return z_fmin_cache[(N_val, Q0)]
        if N_val not in spec_cache:
            L = 1
            while L < 2 * N_val:
                L <<= 1
            f_lam = eng.lam_z
            sre = (ctypes.c_double * L)()
            sim = (ctypes.c_double * L)()
            pl_err = ctypes.c_double(0.0)
            eng.lib.fft_r2_forward_cached_c(L, N_val, f_lam, sre, sim, ctypes.byref(pl_err))
            assert pl_err.value < 1e-12, (N_val, pl_err.value)
            spec_cache[N_val] = (L, f_lam, sre, sim)
        L, f_lam, sre, sim = spec_cache[N_val]
        is_maj = (ctypes.c_uint8 * L)()
        ovlp = eng.lib.build_major_mask_c(L, N_val, Q0, float(Q0), is_maj)
        assert ovlp == 0, (N_val, Q0, ovlp)
        f_min = (ctypes.c_double * N_val)()
        mx_im = ctypes.c_double(0.0)
        eng.lib.dft_minor_from_spec_c(L, N_val, sre, sim, is_maj, f_min, ctypes.byref(mx_im))
        assert mx_im.value < 1e-10, (N_val, Q0, mx_im.value)
        z_fmin_cache[(N_val, Q0)] = f_min
        return f_min

    # Build rectangular suite cache
    suite_cache: dict[tuple[int, int, int, int], dict[str, Any]] = {}

    def get_suite(U0: int, nu: int, V0: int, nv: int) -> dict[str, Any]:
        k = (U0, nu, V0, nv)
        if k not in suite_cache:
            suite_cache[k] = build_z_rect_adversary_suite(eng, U0, nu, V0, nv)
        return suite_cache[k]

    # Define balanced & unbalanced configurations
    # 1) Balanced N_2P0 (U=128..1024) + U=1024 N_4M (~4.19e6 full-box), N_6div, flat
    configs: list[tuple[str, int, int, int, str, list[tuple[str, int]]]] = []
    for U in (128, 256, 512, 1024):
        N_val = z_targs[U]["N_2P0"]
        q4 = int(N_val ** 0.25)
        q3 = int(N_val ** (1.0 / 3.0))
        q_ops = [("F_full", 0), ("Q0=8", 8), ("Q0=16", 16), (f"N^1/4={q4}", q4), (f"N^1/3={q3}", q3)]
        configs.append(("Bal_2P0", U, U, N_val, "flattop", q_ops))
    # U=1024 full-box N_4M ~ 4.19e6 & N_2P0 flat & N_6div check
    N_4M = z_targs[1024]["N_4M"]
    q4_4m = int(N_4M ** 0.25)
    q3_4m = int(N_4M ** (1.0 / 3.0))
    configs.append(("Bal_N4M", 1024, 1024, N_4M, "flattop", [
        ("F_full", 0), ("Q0=8", 8), ("Q0=16", 16), (f"N^1/4={q4_4m}", q4_4m), (f"N^1/3={q3_4m}", q3_4m),
    ]))
    configs.append(("Bal_2P0_flat", 1024, 1024, z_targs[1024]["N_2P0"], "flat", [
        (f"N^1/3={int(z_targs[1024]['N_2P0'] ** (1/3))}", int(z_targs[1024]["N_2P0"] ** (1.0 / 3.0))),
    ]))
    configs.append(("Bal_N4M_6div", 1024, 1024, z_targs[1024]["N_4M_6div"], "flattop", [
        (f"N^1/3={int(z_targs[1024]['N_4M_6div'] ** (1/3))}", int(z_targs[1024]["N_4M_6div"] ** (1.0 / 3.0))),
    ]))

    # 2) Unbalanced Heath-Brown Type-II shells at N ~ 655k (U=512 N_2P0) and N ~ 4.19M (N_4M) matching UV ~ N/2
    for n_lbl, N_val in (("655k", z_targs[512]["N_2P0"]), ("4.19M", N_4M)):
        q4 = int(N_val ** 0.25)
        q3 = int(N_val ** (1.0 / 3.0))
        q_ops = [("F_full", 0), ("Q0=8", 8), ("Q0=16", 16), (f"N^1/4={q4}", q4), (f"N^1/3={q3}", q3)]
        u_13 = int(round(N_val ** (1.0 / 3.0)))
        v_23 = int(round(0.5 * N_val / u_13))
        configs.append((f"HB_1/3_{n_lbl}", u_13, v_23, N_val, "flattop", q_ops))
        u_04 = int(round(N_val ** 0.4))
        v_06 = int(round(0.5 * N_val / u_04))
        configs.append((f"HB_0.4_{n_lbl}", u_04, v_06, N_val, "flattop", q_ops))

    print("\n  [B1] Spectral, QVE/RMT, Diag%, & 1-Bounded Scaling Across Balanced (U=128..1024) & Unbalanced Heath-Brown Shells:")
    print(
        f"    {'Cfg':13s} {'(U,V)':>11s} {'N':>9s} {'Bump':7s} {'Q0_Tag':11s} | {'op/hom':>6s} {'op/QVE':>6s} {'op/RMT':>6s} | "
        f"{'Tr4/hom':>7s} {'Diag%':>6s} {'Off/Diag':>9s} | {'R1b/N':>7s} {'Re_N':>6s} {'Ce_N':>6s}"
    )
    print("    " + "-" * 124)

    for cfg_name, U, V, N_val, bname, q_ops in configs:
        suite = get_suite(U, U, V, V)
        if bname == "flat":
            wu = (ctypes.c_double * U)(*([1.0] * U))
            wv = (ctypes.c_double * V)(*([1.0] * V))
        else:
            wu = (ctypes.c_double * U)(*[bump_flattop((U + i) / float(U)) for i in range(U)])
            wv = (ctypes.c_double * V)(*[bump_flattop((V + j) / float(V)) for j in range(V)])

        for q_lbl, Q0 in q_ops:
            sig = get_z_signals(N_val, Q0)
            f_mat = (ctypes.c_double * (U * V))()
            eng.lib.build_z_goldbach_rect_mat_c(U, U, V, V, N_val, sig, wu, wv, f_mat)
            rmt_tr = 3 if (U * V <= 262144) else 1
            res = eval_z_matrix_full_audit(eng, N_val, Q0, f_mat, suite, rmt_trials=rmt_tr)
            res["N_val"] = N_val
            res["Q0"] = Q0
            res["U"] = U
            res["V"] = V
            res["suite"] = suite
            canon_q = "F_full" if Q0 == 0 else ("Q0=8" if Q0 == 8 else ("Q0=16" if Q0 == 16 else ("Q1/4" if q_lbl.startswith("N^1/4") else "Q1/3")))
            b_records[(cfg_name, U, V, N_val, canon_q)] = res

            st = res["st"]
            print(
                f"    {cfg_name:13s} ({U:4d},{V:5d}) {N_val:9,d} {bname:7s} {q_lbl:11s} | "
                f"{res['op_hom']:6.4f} {res['op_qve']:6.4f} {res['op_rmt']:6.4f} | "
                f"{st['tr4_mp']:7.4f} {res['diag_pct']:6.2f} {res['off_diag_rat']:+9.4f} | "
                f"{res['best_real']/N_val:7.4f} {res['r_exp_N']:6.4f} {res['c_exp_N']:6.4f}"
            )

            # Compute exact C^Z(u1, u2) on balanced U=128..1024 (F_full, Q1/4, Q1/3) & unbalanced HB_1/3 (F_full, Q1/3)
            do_cz = (
                (cfg_name in ("Bal_2P0", "Bal_N4M") and canon_q in ("F_full", "Q1/4", "Q1/3"))
                or (cfg_name.startswith("HB_1/3") and canon_q in ("F_full", "Q1/3"))
            )
            if do_cz:
                C_mat = (ctypes.c_double * (U * U))()
                Dv_mat = (ctypes.c_double * (U * U))()
                eng.lib.compute_c_and_dv_c(U, V, f_mat, C_mat, Dv_mat)

                sum_c2_all = 0.0
                sum_c2_off = 0.0
                sum_dv_off = 0.0
                max_c_off = 0.0
                for u1 in range(U):
                    c_diag = C_mat[u1 * U + u1]
                    sum_c2_all += c_diag * c_diag
                    for u2 in range(u1 + 1, U):
                        idx = u1 * U + u2
                        cv = C_mat[idx]
                        c2 = cv * cv
                        sum_c2_all += 2.0 * c2
                        sum_c2_off += 2.0 * c2
                        sum_dv_off += 2.0 * Dv_mat[idx]
                        if abs(cv) > max_c_off:
                            max_c_off = abs(cv)

                err_tr4_c = abs(sum_c2_all - st["tr4"]) / max(1.0, st["tr4"])
                err_off_c = abs((sum_c2_off - sum_dv_off) - st["off_diag"]) / max(1.0, st["tr4"])
                assert err_tr4_c < 1e-12 and err_off_c < 1e-12, (cfg_name, U, V, canon_q, err_tr4_c, err_off_c)

                n_pairs = U * (U - 1)
                rms_c = math.sqrt(sum_c2_off / max(1, n_pairs))
                off4_d4 = sum_c2_off / max(1e-15, st["diag_tot"])

                n_dbins = int(math.ceil(math.log2(max(2, U))))
                g_s2 = (ctypes.c_double * 6)(); g_m2 = (ctypes.c_double * 6)(); g_cnt = (ctypes.c_int64 * 6)()
                d_s2 = (ctypes.c_double * n_dbins)(); d_m2 = (ctypes.c_double * n_dbins)(); d_cnt = (ctypes.c_int64 * n_dbins)()
                eng.lib.stratify_z_c_pairs_c(U, U, C_mat, n_dbins, g_s2, g_m2, g_cnt, d_s2, d_m2, d_cnt)
                cz_records[(cfg_name, U, V, N_val, canon_q)] = {
                    "err_tr4": err_tr4_c, "err_off": err_off_c,
                    "rms_c": rms_c, "max_c": max_c_off,
                    "rms_sv": rms_c / math.sqrt(float(V)), "max_sv": max_c_off / math.sqrt(float(V)),
                    "rms_n14": rms_c / (float(N_val) ** 0.25),
                    "off4_d4": off4_d4, "off_rat": res["off_diag_rat"],
                    "g_s2": list(g_s2), "g_m2": list(g_m2), "g_cnt": list(g_cnt),
                    "d_s2": list(d_s2), "d_m2": list(d_m2), "d_cnt": list(d_cnt),
                    "n_dbins": n_dbins,
                }

    # [B2] Z Adversarial Category Table (U = 512, 1024 balanced + 4.19M unbalanced HB_1/3 & HB_0.4)
    print("\n  [B2] Z Adversarial Category Maxima |a^* F b| / N (1-Bounded) at U = 512, 1024 & Unbalanced (N^{1/3}, N^{2/3}):")
    print(
        f"    {'Cfg':13s} {'(U,V)':>11s} {'Q0':>6s} | {'TRUE_Lam':>8s} {'chi<=30':>8s} {'chi>30':>7s} {'chi>Q0':>7s} "
        f"{'ait_lo':>7s} {'ait_hi':>7s} {'Ph_Lin':>7s} {'Ph_Quad':>7s} {'RayCl_Z':>7s} | {'1bdd_Winner'}"
    )
    print("    " + "-" * 124)

    show_keys = [
        ("Bal_2P0", 512, 512, z_targs[512]["N_2P0"]),
        ("Bal_2P0", 1024, 1024, z_targs[1024]["N_2P0"]),
        ("Bal_N4M", 1024, 1024, N_4M),
        ("HB_1/3_655k", int(round(z_targs[512]["N_2P0"] ** (1/3))), int(round(0.5 * z_targs[512]["N_2P0"] / round(z_targs[512]["N_2P0"] ** (1/3)))), z_targs[512]["N_2P0"]),
        ("HB_1/3_4.19M", int(round(N_4M ** (1/3))), int(round(0.5 * N_4M / round(N_4M ** (1/3)))), N_4M),
        ("HB_0.4_4.19M", int(round(N_4M ** 0.4)), int(round(0.5 * N_4M / round(N_4M ** 0.4))), N_4M),
    ]
    for cfg, U, V, N_val in show_keys:
        for qk in ("F_full", "Q0=8", "Q0=16", "Q1/4", "Q1/3"):
            res = b_records[(cfg, U, V, N_val, qk)]
            cm = res["cat_max"]
            print(
                f"    {cfg:13s} ({U:4d},{V:5d}) {qk:6s} | "
                f"{cm.get('TRUE',(0,))[0]/N_val:8.4f} {cm.get('chi_q<=30',(0,))[0]/N_val:8.4f} "
                f"{cm.get('chi_q>30',(0,))[0]/N_val:7.4f} {res['chi_gt_q0'][0]/N_val:7.4f} "
                f"{cm.get('ait_low',(0,))[0]/N_val:7.4f} {cm.get('ait_hi',(0,))[0]/N_val:7.4f} "
                f"{cm.get('Phase_Lin',(0,))[0]/N_val:7.4f} {cm.get('Phase_Quad',(0,))[0]/N_val:7.4f} "
                f"{cm.get('RayClass_Z',(0,))[0]/N_val:7.4f} | R:{res['r_src'][:14]}/C:{res['c_src'][:12]}"
            )

    # [B3] Exact Integer C^Z(u1, u2) Scaling & gcd / |u1-u2| Stratification
    print("\n  [B3a] Exact Integer C^Z(u1, u2) = sum_v F(u1,v) F(u2,v) Scaling & 0-Mismatch Tr4/OffDiag Verification:")
    print(
        f"    {'Cfg':13s} {'(U,V)':>11s} {'Q0':>6s} | {'Tr4_C_err':>9s} {'Off_C_err':>9s} | "
        f"{'RMS(C)/sV':>9s} {'Max|C|/sV':>9s} {'RMS(C)/N^.25':>12s} {'Off4/D4':>8s} {'Off/Diag':>9s}"
    )
    print("    " + "-" * 112)
    cz_order = [
        (cfg, U, U, z_targs[U]["N_2P0"], qk)
        for U in (128, 256, 512, 1024) for cfg in ("Bal_2P0",) for qk in ("F_full", "Q1/4", "Q1/3")
    ] + [
        ("Bal_N4M", 1024, 1024, N_4M, qk) for qk in ("F_full", "Q1/4", "Q1/3")
    ] + [
        ("HB_1/3_655k", show_keys[3][1], show_keys[3][2], z_targs[512]["N_2P0"], qk) for qk in ("F_full", "Q1/3")
    ] + [
        ("HB_1/3_4.19M", show_keys[4][1], show_keys[4][2], N_4M, qk) for qk in ("F_full", "Q1/3")
    ]
    for key in cz_order:
        r = cz_records[key]
        cfg, U, V, N_val, qk = key
        print(
            f"    {cfg:13s} ({U:4d},{V:5d}) {qk:6s} | {r['err_tr4']:9.2e} {r['err_off']:9.2e} | "
            f"{r['rms_sv']:9.4f} {r['max_sv']:9.4f} {r['rms_n14']:12.4f} {r['off4_d4']:8.4f} {r['off_rat']:+9.4f}"
        )

    print("\n  [B3b] C^Z(u1, u2) Pair Stratification by gcd(u1, u2) & Dyadic |u1 - u2| Shells at U = 1024 (N_2P0 & N_4M):")
    g_lbls = ("g=1", "g=2", "3<=g<=5", "6<=g<=15", "16<=g<=63", "g>=64")
    for cfg, N_val in (("Bal_2P0", z_targs[1024]["N_2P0"]), ("Bal_N4M", N_4M)):
        for qk in ("F_full", "Q1/3"):
            r = cz_records[(cfg, 1024, 1024, N_val, qk)]
            sv = math.sqrt(1024.0)
            g_str = " ".join(
                f"{g_lbls[b]}:{math.sqrt(r['g_s2'][b]/r['g_cnt'][b])/sv:.2f}/{math.sqrt(r['g_m2'][b])/sv:.1f}"
                for b in range(6) if r["g_cnt"][b] > 0
            )
            d_str = " ".join(
                f"[2^{b}..2^{b+1}):{math.sqrt(r['d_s2'][b]/r['d_cnt'][b])/sv:.2f}"
                for b in range(r["n_dbins"]) if r["d_cnt"][b] > 0
            )
            print(f"    {cfg} U=1024 {qk:6s} gcd  [RMS/max / sqrt(V)]: {g_str}")
            print(f"    {cfg} U=1024 {qk:6s} diff [RMS / sqrt(V)]    : {d_str}")

    # [B4] Exact fractions.Fraction Step-6 Margin Ledger Across alpha in {1/3, 2/5, 1/2} & Q0 in {N^{1/4}, N^{1/3}}
    r1024_2p = b_records[("Bal_2P0", 1024, 1024, z_targs[1024]["N_2P0"], "Q1/3")]
    r1024_4m = b_records[("Bal_N4M", 1024, 1024, N_4M, "Q1/3")]
    r1024_q4 = b_records[("Bal_N4M", 1024, 1024, N_4M, "Q1/4")]
    rhb_13 = b_records[("HB_1/3_4.19M", show_keys[4][1], show_keys[4][2], N_4M, "Q1/3")]
    rhb_04 = b_records[("HB_0.4_4.19M", show_keys[5][1], show_keys[5][2], N_4M, "Q1/3")]

    print("\n  [B4] Exact fractions.Fraction Step-6 Margin Ledger Across alpha in {1/3, 2/5, 1/2} & Q0 in {N^{1/4}, N^{1/3}} (F_3[T] vs Z):")
    ledger = [
        ("F3[T] Bal alpha=1/2 (>n/3) MP op*3^{n/2}", Fraction(1, 2), Fraction(1, 3), Fraction(3, 4), Fraction(1, 4),
         "PROVED-SCALE EMP (n=12 op/MP=1.1067, Off/Diag=+0.0045)"),
        ("F3[T] Unbal alpha=2/5 (>n/3) MP op*3^{n/2}", Fraction(2, 5), Fraction(1, 3), Fraction(4, 5), Fraction(1, 5),
         "EMPIRICAL GO (n=10 (4,6) & n=12 (5,7) Q1!=Q2 decay)"),
        ("F3[T] Unbal alpha=1/3 (>n/3) MP op*3^{n/2}", Fraction(1, 3), Fraction(1, 3), Fraction(5, 6), Fraction(1, 6),
         "EMPIRICAL GO (n=12 (4,8) collapses Off4/D4 via Q1!=Q2)"),
        ("F3[T] Unbal alpha=1/3 Tr4^{1/4}*3^{n/2}", Fraction(1, 3), Fraction(1, 3), Fraction(11, 12), Fraction(1, 12),
         "Diag_4~3^{5n/3}; margin 1/12 (vs 1/8 at alpha=1/2)"),
        ("Z Bal alpha=1/2 (F_full, Q0=0)", Fraction(1, 2), Fraction(0), Fraction(1, 1), Fraction(0, 1),
         "EXACT WALL (chi_q, a^{it} leak to N^1; 0 margin)"),
        ("Z Bal alpha=1/2 Q0=N^{1/4} (chi_q>N^{1/4} cap)", Fraction(1, 2), Fraction(1, 4), Fraction(7, 8), Fraction(1, 8),
         f"U=1024 N_4M: op/RMT={r1024_q4['op_rmt']:.4f}, Diag%={r1024_q4['diag_pct']:.2f}%, Re_N={r1024_q4['r_exp_N']:.4f}"),
        ("Z Bal alpha=1/2 Q0=N^{1/3} MP op*sqrt(UV)", Fraction(1, 2), Fraction(1, 3), Fraction(3, 4), Fraction(1, 4),
         f"U=1024 N_2P0: op/RMT={r1024_2p['op_rmt']:.4f}, Re_N={r1024_2p['r_exp_N']:.4f}; N_4M: op/RMT={r1024_4m['op_rmt']:.4f}, Re_N={r1024_4m['r_exp_N']:.4f}"),
        ("Z Unbal alpha=2/5 Q0=N^{1/3} MP op*sqrt(UV)", Fraction(2, 5), Fraction(1, 3), Fraction(4, 5), Fraction(1, 5),
         f"4.19M ({show_keys[5][1]},{show_keys[5][2]}): op/RMT={rhb_04['op_rmt']:.4f}, Diag%={rhb_04['diag_pct']:.2f}%, Re_N={rhb_04['r_exp_N']:.4f}"),
        ("Z Unbal alpha=1/3 Q0=N^{1/3} (uncond AP<=N^{2/3})", Fraction(1, 3), Fraction(1, 3), Fraction(5, 6), Fraction(1, 6),
         f"4.19M ({show_keys[4][1]},{show_keys[4][2]}): op/RMT={rhb_13['op_rmt']:.4f}, Diag%={rhb_13['diag_pct']:.2f}%, Re_N={rhb_13['r_exp_N']:.4f}"),
        ("Z Unbal alpha=1/3 Q0=N^{1/4} (chi_q>N^{1/4} cap)", Fraction(1, 3), Fraction(1, 4), Fraction(7, 8), Fraction(1, 8),
         "chi_q tail cap N^{1-1/8}=N^{7/8} tighter than MP 5/6"),
    ]
    print(f"    {'Universe & Shell / Bound':48s} | {'alpha':>5s} {'a_Q0':>5s} {'theta':>6s} {'Marg(1-th)':>10s} | {'Status'}")
    print("    " + "-" * 124)
    for nm, al, aq0, th, marg, st_s in ledger:
        assert th + marg == Fraction(1)
        print(f"    {nm:48s} | {str(al):>5s} {str(aq0):>5s} {str(th):>6s} {str(marg):>10s} | {st_s}")

    p0["z_spec_cache"] = {
        z_targs[u]["N_2P0"]: spec_cache[z_targs[u]["N_2P0"]]
        for u in (128, 256, 512, 1024)
        if z_targs[u]["N_2P0"] in spec_cache
    }
    print(f"\n  Part B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"b_records": b_records, "cz_records": cz_records, "ledger": ledger, "show_keys": show_keys}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Audit (0 Leaks)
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


def build_f3_unbal_pair_spike_fake(
    eng: DualEngine, n: int, f_true: list[float], h_atk: int, d_maj: int, d_u: int, d_v: int
) -> list[float]:
    M = eng.pow3[n]
    far = eng.get_farey(n)
    deg_q, b_code = far["deg_q"], far["b_code"]
    nu, nv = eng.pow3[d_u], eng.pow3[d_v]

    dq_atk = d_maj + 1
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
        if dq <= d_maj or (dq <= 3 and b_code[i] == 0):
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
    print("=" * 124)
    print("[PART C] Out-of-Sample Red-Team Held-Out Audit (F3: n=8,9->10..12 | Z: U=128,256->512,1024; 0 Leaks)")
    print("=" * 124)

    # [C1] F_3[T] Unbalanced Stream: TRUE vs F3_Unbal_PairSpike_Fake (d_u = floor(n/3), d_v = n - floor(n/3))
    def eval_c1_n(n: int) -> dict[str, Any]:
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_maj = n // 3
        d_u, d_v = d_maj, n - d_maj
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        lam_f_c = eng.vec_2mn_lam_c(n)
        lam_f = list(lam_f_c)
        h_atk = pick_generic_irred_targets(eng, n, 12)[6]["h_idx"]
        f_fake = build_f3_unbal_pair_spike_fake(eng, n, lam_f, h_atk, d_maj, d_u, d_v)
        g_n3, g_c3, g_t3 = build_f3_marginals_groups(eng, n, lam_f, 3)
        e_ipf, e_sh, e_maj = verify_f3_marginals(eng, n, f_fake, lam_f, g_n3, g_c3, g_t3, d_maj)
        assert e_ipf < 1e-11 and e_sh < 1e-11 and e_maj < 1e-11, (n, e_ipf, e_sh, e_maj)

        minor_sh = set(range(d_maj + 1, m_far + 1))
        obs_c, obs_off = {}, {}
        snv = math.sqrt(float(nv))
        for nm, fv in (("TRUE_F3", lam_f_c), ("F3_Unbal_PairSpike", f_fake)):
            _, fre, fim = eng.conv_same_deg_fft(fv, fv, n)
            w_min = eng.build_shell_kernel_c_arr(n, fre, fim, h_atk, minor_sh)
            f_mat = eng.build_f_ii_matrix(n, d_u, d_v, w_min)
            st = eng.analyze_mat(nu, nv, f_mat, k_top=2)
            C_mat = (ctypes.c_double * (nu * nu))()
            eng.lib.compute_c_and_dv_c(nu, nv, f_mat, C_mat, None)
            max_c = max(abs(C_mat[u1 * nu + u2]) for u1 in range(nu) for u2 in range(u1 + 1, nu))
            offdiag_4 = 2.0 * sum(C_mat[u1 * nu + u2] ** 2 for u1 in range(nu) for u2 in range(u1 + 1, nu))
            obs_c[nm] = max_c / (float(n) * snv * math.sqrt(max(1.0, math.log(float(nu)))))
            obs_off[nm] = st["tr4_mp"] + offdiag_4 / max(1e-15, st["diag_tot"])
        return {"n": n, "du": d_u, "dv": d_v, "e_ipf": e_ipf, "e_sh": e_sh, "e_maj": e_maj, "obs_c": obs_c, "obs_off": obs_off}

    c1_des = [eval_c1_n(n) for n in (8, 9)]
    c1_ho = [eval_c1_n(n) for n in (10, 11, 12)]
    tau_c1a = 0.5 * (max(r["obs_c"]["TRUE_F3"] for r in c1_des) + min(r["obs_c"]["F3_Unbal_PairSpike"] for r in c1_des))
    tau_c1b = 0.5 * (max(r["obs_off"]["TRUE_F3"] for r in c1_des) + min(r["obs_off"]["F3_Unbal_PairSpike"] for r in c1_des))
    assert max(r["obs_c"]["TRUE_F3"] for r in c1_des) < tau_c1a < min(r["obs_c"]["F3_Unbal_PairSpike"] for r in c1_des)
    assert max(r["obs_off"]["TRUE_F3"] for r in c1_des) < tau_c1b < min(r["obs_off"]["F3_Unbal_PairSpike"] for r in c1_des)

    print(f"\n  [C1] F_3[T] Unbalanced Stream (Design n = 8, 9 -> Held-Out n = 10, 11, 12; F3_Unbal_PairSpike_Fake):")
    print(f"       Frozen tau_Z(Cmax) = {tau_c1a:.4f} | Frozen tau_(Tr4/MP+Off4/D4) = {tau_c1b:.4f}")
    print(f"    {'Split':>7s} {'n':>2s} {'(du,dv)':>7s} {'IPF_err':>8s} {'Sh_err':>8s} {'Maj_err':>8s} | {'ZC:TRUE':>9s} {'ZC:Fake':>9s} | {'Off:TRUE':>8s} {'Off:Fake':>9s}")
    print("    " + "-" * 96)
    c1_t_ok = c1_f_ok = 0
    for spl, rows in (("DESIGN", c1_des), ("HELDOUT", c1_ho)):
        for r in rows:
            if spl == "HELDOUT":
                if r["obs_c"]["TRUE_F3"] < tau_c1a and r["obs_off"]["TRUE_F3"] < tau_c1b:
                    c1_t_ok += 1
                if r["obs_c"]["F3_Unbal_PairSpike"] >= tau_c1a and r["obs_off"]["F3_Unbal_PairSpike"] >= tau_c1b:
                    c1_f_ok += 1
            print(
                f"    {spl:>7s} {r['n']:2d} ({r['du']},{r['dv']})   {r['e_ipf']:8.2e} {r['e_sh']:8.2e} {r['e_maj']:8.2e} | "
                f"{r['obs_c']['TRUE_F3']:9.4f} {r['obs_c']['F3_Unbal_PairSpike']:9.2f} | "
                f"{r['obs_off']['TRUE_F3']:8.4f} {r['obs_off']['F3_Unbal_PairSpike']:9.2f}"
            )
    assert c1_t_ok == 3 and c1_f_ok == 3

    # [C2], [C3], [C4]: Z Streams (Design U = 128, 256 -> Held-Out U = 512, 1024)
    z_targs = p0["z_targets"]

    def eval_z_all_streams(U: int) -> dict[str, Any]:
        N_val = z_targs[U]["N_2P0"]
        Q0 = int(N_val ** (1.0 / 3.0))
        L = 1
        while L < 2 * N_val:
            L <<= 1
        is_maj = (ctypes.c_uint8 * L)()
        ovlp = eng.lib.build_major_mask_c(L, N_val, Q0, float(Q0), is_maj)
        assert ovlp == 0

        w_sm = (ctypes.c_double * U)(*[bump_flattop((U + i) / float(U)) for i in range(U)])
        f_lam = eng.lam_z
        p_atk = next(q for q in range(Q0 + 1, 2 * Q0 + 50) if eng.is_prime_z[q])
        buf_use = max(120, min(240, L // 16384))
        z_spec_cache = p0.get("z_spec_cache", {})
        if N_val in z_spec_cache:
            L_c, _, ft_lam_re, ft_lam_im = z_spec_cache.pop(N_val)
            assert L_c == L, (L_c, L)
            reuse_first = 2
        else:
            ft_lam_re = (ctypes.c_double * L)()
            ft_lam_im = (ctypes.c_double * L)()
            reuse_first = 0
        g0_lam_raw = (ctypes.c_double * N_val)()

        # 1) Z_U1024_PairSpike_Fake (balanced U x U bilinear Legendre spike p_atk > Q0)
        lu_bal = (ctypes.c_double * U)(*[
            0.0 if (U + i) % p_atk == 0 else ((1.0 if pow((U + i) % p_atk, (p_atk - 1) // 2, p_atk) == 1 else -1.0) * w_sm[i])
            for i in range(U)
        ])
        g_bal = (ctypes.c_double * N_val)()
        eng.lib.build_g_raw_leg_c(U, U, U, U, N_val, lu_bal, lu_bal, g_bal)
        f_lam_bal_fake = (ctypes.c_double * N_val)()
        f_lam_bal_fake_min = (ctypes.c_double * N_val)()
        e_bm = ctypes.c_double(0.0); e_b30 = ctypes.c_double(0.0); e_bl2 = ctypes.c_double(0.0)
        eng.lib.build_stealth_minor_spike_c(
            L, N_val, f_lam, g_bal, is_maj, 0.85, buf_use,
            ft_lam_re, ft_lam_im, g0_lam_raw, reuse_first,
            f_lam_bal_fake, f_lam_bal_fake_min, ctypes.byref(e_bm), ctypes.byref(e_b30), ctypes.byref(e_bl2),
        )
        assert e_bm.value < 1e-11 and e_b30.value < 1e-11 and e_bl2.value < 1e-11, (U, e_bm.value, e_b30.value, e_bl2.value)

        obs_bal = {}
        z_fmin_cache = p0.get("z_fmin_cache", {})
        f_lam_min_true = z_fmin_cache.get((N_val, Q0))
        f_mat_lam_min = None
        for mname, f_min in (("TRUE_Lam", f_lam_min_true), ("Z_U1024_PairSpike", f_lam_bal_fake_min)):
            if mname == "TRUE_Lam" and f_min is None:
                f_min = (ctypes.c_double * N_val)()
                mi = ctypes.c_double(0.0)
                eng.lib.dft_minor_from_spec_c(L, N_val, ft_lam_re, ft_lam_im, is_maj, f_min, ctypes.byref(mi))
                assert mi.value < 1e-10, (U, mi.value)
                f_lam_min_true = f_min
            f_mat = (ctypes.c_double * (U * U))()
            eng.lib.build_z_goldbach_rect_mat_c(U, U, U, U, N_val, f_min, w_sm, w_sm, f_mat)
            if mname == "TRUE_Lam":
                f_mat_lam_min = f_mat
            sv_out = (ctypes.c_double * 4)()
            rc = eng.lib.eval_sv1_tr2_tr4_c(U, U, f_mat, sv_out)
            assert rc == 0, (U, mname, rc)
            mp_qve = eng.lib.analytic_qve_mat_c(U, U, f_mat)
            obs_bal[mname] = float(sv_out[0]) / max(1e-15, mp_qve) + max(0.0, float(sv_out[3]) - 1.0)

        # 2) Z_Unbal_ChiQ_Fake on unbalanced (U_ub ~ N^{1/3}, V_ub ~ 0.5*N / U_ub)
        U_ub = int(round(N_val ** (1.0 / 3.0)))
        V_ub = int(round(0.5 * N_val / U_ub))
        wu_ub = (ctypes.c_double * U_ub)(*[bump_flattop((U_ub + i) / float(U_ub)) for i in range(U_ub)])
        wv_ub = (ctypes.c_double * V_ub)(*[bump_flattop((V_ub + j) / float(V_ub)) for j in range(V_ub)])
        lu_ub = (ctypes.c_double * U_ub)(*[
            0.0 if (U_ub + i) % p_atk == 0 else ((1.0 if pow((U_ub + i) % p_atk, (p_atk - 1) // 2, p_atk) == 1 else -1.0) * wu_ub[i])
            for i in range(U_ub)
        ])
        lv_ub = (ctypes.c_double * V_ub)(*[
            0.0 if (V_ub + j) % p_atk == 0 else ((1.0 if pow((V_ub + j) % p_atk, (p_atk - 1) // 2, p_atk) == 1 else -1.0) * wv_ub[j])
            for j in range(V_ub)
        ])
        g_unb = (ctypes.c_double * N_val)()
        eng.lib.build_g_raw_leg_c(U_ub, U_ub, V_ub, V_ub, N_val, lu_ub, lv_ub, g_unb)
        f_lam_unb_fake = (ctypes.c_double * N_val)()
        f_lam_unb_fake_min = (ctypes.c_double * N_val)()
        e_um = ctypes.c_double(0.0); e_u30 = ctypes.c_double(0.0); e_ul2 = ctypes.c_double(0.0)
        eng.lib.build_stealth_minor_spike_c(
            L, N_val, f_lam, g_unb, is_maj, 0.85, buf_use,
            ft_lam_re, ft_lam_im, g0_lam_raw, 1,
            f_lam_unb_fake, f_lam_unb_fake_min, ctypes.byref(e_um), ctypes.byref(e_u30), ctypes.byref(e_ul2),
        )
        assert e_um.value < 1e-11 and e_u30.value < 1e-11 and e_ul2.value < 1e-11, (U, e_um.value, e_u30.value, e_ul2.value)

        obs_unb = {}
        for mname, f_min_use in (
            ("TRUE_Unbal", f_lam_min_true),
            ("Z_Unbal_ChiQ", f_lam_unb_fake_min),
        ):
            f_mat = (ctypes.c_double * (U_ub * V_ub))()
            eng.lib.build_z_goldbach_rect_mat_c(U_ub, U_ub, V_ub, V_ub, N_val, f_min_use, wu_ub, wv_ub, f_mat)
            sv_out = (ctypes.c_double * 4)()
            rc = eng.lib.eval_sv1_tr2_tr4_c(U_ub, V_ub, f_mat, sv_out)
            assert rc == 0, (U, mname, rc)
            mp_qve = eng.lib.analytic_qve_mat_c(U_ub, V_ub, f_mat)
            obs_unb[mname] = float(sv_out[0]) / max(1e-15, mp_qve) + max(0.0, float(sv_out[3]) - 1.0)

        # 3) Z_Mu2_AntiShift_Fake matched to < 1e-11 on major arcs, mod-30, and L^2
        f_mu2 = (ctypes.c_double * N_val)()
        f_mu_min = (ctypes.c_double * N_val)()
        f_mu2_min = (ctypes.c_double * N_val)()
        e_mm = ctypes.c_double(0.0); e_m30 = ctypes.c_double(0.0); e_ml2 = ctypes.c_double(0.0)
        eng.lib.build_mu2_antishift_matched_c(
            L, N_val, eng.mu_z, is_maj, f_mu2, f_mu_min, f_mu2_min,
            ctypes.byref(e_mm), ctypes.byref(e_m30), ctypes.byref(e_ml2),
        )
        assert e_mm.value < 1e-11 and e_m30.value < 1e-11 and e_ml2.value < 1e-11, (U, e_mm.value, e_m30.value, e_ml2.value)

        assert f_mat_lam_min is not None
        norm_lam_f = math.sqrt(eng.lib.mat_dot_c(U * U, f_mat_lam_min, f_mat_lam_min))

        obs_mu = {}
        for mname, f_min in (("TRUE_mu", f_mu_min), ("Z_Mu2_AntiShift", f_mu2_min)):
            f_mat = (ctypes.c_double * (U * U))()
            eng.lib.build_z_goldbach_rect_mat_c(U, U, U, U, N_val, f_min, w_sm, w_sm, f_mat)
            sv_out = (ctypes.c_double * 4)()
            rc = eng.lib.eval_sv1_tr2_tr4_c(U, U, f_mat, sv_out)
            assert rc == 0, (U, mname, rc)
            mp_qve = eng.lib.analytic_qve_mat_c(U, U, f_mat)
            norm_mu_f = math.sqrt(max(1e-15, float(sv_out[1])))
            cos_mu_lam = eng.lib.mat_dot_c(U * U, f_mat, f_mat_lam_min) / max(1e-15, norm_mu_f * norm_lam_f)
            scaled_corr = cos_mu_lam * math.sqrt(math.log(float(N_val)))
            obs_mu[mname] = max(0.0, (float(sv_out[0]) / max(1e-15, mp_qve)) - 1.15) + max(0.0, 1.0 + scaled_corr)

        return {
            "U": U, "U_ub": U_ub, "V_ub": V_ub, "N": N_val,
            "e_bm": e_bm.value, "e_b30": e_b30.value, "e_bl2": e_bl2.value,
            "e_um": e_um.value, "e_u30": e_u30.value, "e_ul2": e_ul2.value,
            "e_mm": e_mm.value, "e_m30": e_m30.value, "e_ml2": e_ml2.value,
            "obs_bal": obs_bal, "obs_unb": obs_unb, "obs_mu": obs_mu,
        }

    z_des = [eval_z_all_streams(128), eval_z_all_streams(256)]
    z_ho = [eval_z_all_streams(512), eval_z_all_streams(1024)]

    tau_bal = 0.5 * (max(r["obs_bal"]["TRUE_Lam"] for r in z_des) + min(r["obs_bal"]["Z_U1024_PairSpike"] for r in z_des))
    tau_unb = 0.5 * (max(r["obs_unb"]["TRUE_Unbal"] for r in z_des) + min(r["obs_unb"]["Z_Unbal_ChiQ"] for r in z_des))
    tau_mu  = 0.5 * (max(r["obs_mu"]["TRUE_mu"] for r in z_des) + min(r["obs_mu"]["Z_Mu2_AntiShift"] for r in z_des))
    assert max(r["obs_bal"]["TRUE_Lam"] for r in z_des) < tau_bal < min(r["obs_bal"]["Z_U1024_PairSpike"] for r in z_des)
    assert max(r["obs_unb"]["TRUE_Unbal"] for r in z_des) < tau_unb < min(r["obs_unb"]["Z_Unbal_ChiQ"] for r in z_des)
    assert max(r["obs_mu"]["TRUE_mu"] for r in z_des) < tau_mu < min(r["obs_mu"]["Z_Mu2_AntiShift"] for r in z_des)

    print(f"\n  [C2] Z Balanced Stream (Design U=128,256 -> Held-Out U=512,1024; Z_U1024_PairSpike_Fake; tau={tau_bal:.4f}):")
    print(f"    {'Split':>7s} {'U':>4s} {'Maj_err':>8s} {'Mod30_err':>9s} {'L2_err':>8s} | {'TRUE_Lam':>9s} {'PairSpike_Fake':>14s}")
    print("    " + "-" * 72)
    c2_t = c2_f = 0
    for spl, rows in (("DESIGN", z_des), ("HELDOUT", z_ho)):
        for r in rows:
            if spl == "HELDOUT":
                c2_t += int(r["obs_bal"]["TRUE_Lam"] < tau_bal)
                c2_f += int(r["obs_bal"]["Z_U1024_PairSpike"] >= tau_bal)
            print(f"    {spl:>7s} {r['U']:4d} {r['e_bm']:8.2e} {r['e_b30']:9.2e} {r['e_bl2']:8.2e} | {r['obs_bal']['TRUE_Lam']:9.4f} {r['obs_bal']['Z_U1024_PairSpike']:14.4f}")
    assert c2_t == 2 and c2_f == 2

    print(f"\n  [C3] Z Unbalanced (N^{{1/3}}, N^{{2/3}}) Stream (Design U=128,256 -> Held-Out U=512,1024; Z_Unbal_ChiQ_Fake; tau={tau_unb:.4f}):")
    print(f"    {'Split':>7s} {'U':>4s} {'(Uub,Vub)':>11s} {'Maj_err':>8s} {'Mod30_err':>9s} {'L2_err':>8s} | {'TRUE_Unb':>9s} {'Unbal_ChiQ_Fake':>15s}")
    print("    " + "-" * 86)
    c3_t = c3_f = 0
    for spl, rows in (("DESIGN", z_des), ("HELDOUT", z_ho)):
        for r in rows:
            if spl == "HELDOUT":
                c3_t += int(r["obs_unb"]["TRUE_Unbal"] < tau_unb)
                c3_f += int(r["obs_unb"]["Z_Unbal_ChiQ"] >= tau_unb)
            print(f"    {spl:>7s} {r['U']:4d} ({r['U_ub']:3d},{r['V_ub']:5d}) {r['e_um']:8.2e} {r['e_u30']:9.2e} {r['e_ul2']:8.2e} | {r['obs_unb']['TRUE_Unbal']:9.4f} {r['obs_unb']['Z_Unbal_ChiQ']:15.4f}")
    assert c3_t == 2 and c3_f == 2

    print(f"\n  [C4] Z Mobius Stream (Design U=128,256 -> Held-Out U=512,1024; Z_Mu2_AntiShift_Fake; tau={tau_mu:.4f}):")
    print(f"    {'Split':>7s} {'U':>4s} {'Maj_err':>8s} {'Mod30_err':>9s} {'L2_err':>8s} | {'TRUE_mu':>9s} {'Mu2_AntiShift':>14s}")
    print("    " + "-" * 72)
    c4_t = c4_f = 0
    for spl, rows in (("DESIGN", z_des), ("HELDOUT", z_ho)):
        for r in rows:
            if spl == "HELDOUT":
                c4_t += int(r["obs_mu"]["TRUE_mu"] < tau_mu)
                c4_f += int(r["obs_mu"]["Z_Mu2_AntiShift"] >= tau_mu)
            print(f"    {spl:>7s} {r['U']:4d} {r['e_mm']:8.2e} {r['e_m30']:9.2e} {r['e_ml2']:8.2e} | {r['obs_mu']['TRUE_mu']:9.4f} {r['obs_mu']['Z_Mu2_AntiShift']:14.4f}")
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
# Section 7: Main Driver & Honest Verdict
# ---------------------------------------------------------------------------

def main() -> int:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 83: Unbalanced F_II_minor, 3-Term Vaughan, Z Scale U=1024 (N~4.19M), HB Shells, & C^Z Dissection")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    eng = DualEngine(max_n_f3=12, max_n_z=4_500_000)
    try:
        p0 = run_part0_verification(eng)
        pa = run_part_a_f3_unbal_and_vaughan(eng, p0)
        pb = run_part_b_z_1024_unbal_and_cz(eng, p0)
        pc = run_part_c_redteam(eng, p0)

        a12_66 = pa["unbal_recs"][(12, 6, 6)]
        a12_48 = pa["unbal_recs"][(12, 4, 8)]
        a12_39 = pa["unbal_recs"][(12, 3, 9)]
        b_1024_2p = pb["b_records"][("Bal_2P0", 1024, 1024, p0["z_targets"][1024]["N_2P0"], "Q1/3")]
        b_1024_4m = pb["b_records"][("Bal_N4M", 1024, 1024, p0["z_targets"][1024]["N_4M"], "Q1/3")]
        b_hb13 = pb["b_records"][("HB_1/3_4.19M", pb["show_keys"][4][1], pb["show_keys"][4][2], p0["z_targets"][1024]["N_4M"], "Q1/3")]
        cz_1024_2p = pb["cz_records"][("Bal_2P0", 1024, 1024, p0["z_targets"][1024]["N_2P0"], "Q1/3")]
        cz_1024_4m = pb["cz_records"][("Bal_N4M", 1024, 1024, p0["z_targets"][1024]["N_4M"], "Q1/3")]

        elapsed = time.perf_counter() - t_all
        print("=" * 124)
        print("[FINAL HONEST VERDICT -- exp83]")
        print("=" * 124)
        print(
            f"  0. Part 0 Ground-Truth (0 mismatches): F3 repro<={p0['max_repro_diff']:.2e}, sub<={p0['max_sub_err']:.2e}, "
            f"Q1=Q2 BF<={p0['max_bf_err']:.2e}, Vaughan3<={p0['max_v3_err']:.2e}, LamI_hat/M<={p0['max_lami_err']:.2e} | "
            f"Z {p0['z_sub_checks']:,} Circle-Method checks sub<={p0['max_z_sub_err']:.2e}, Planch<={p0['max_z_planch_err']:.2e}."
        )
        print(
            f"  1. Part A (F_3[T] n=12 Unbalanced F_II_minor & 3-Term Vaughan): "
            f"(6,6)->(4,8)->(3,9) Off4/D4={a12_66['off4_d4']:.5f}->{a12_48['off4_d4']:.5f}->{a12_39['off4_d4']:.5f}, "
            f"Diag%={a12_66['diag_pct']:.2f}%->{a12_48['diag_pct']:.2f}%->{a12_39['diag_pct']:.2f}%, "
            f"Q1!=Q2%={a12_66['p_ne']:.2f}%->{a12_48['p_ne']:.2f}%->{a12_39['p_ne']:.2f}%, "
            f"R_e={a12_66['r_e']:.4f}->{a12_48['r_e']:.4f}->{a12_39['r_e']:.4f}; "
            f"Type I=0 identically on dQ>n/3 (<={pa['max_ix_err']:.2e}), quad recon<={pa['max_q_recon_err']:.2e}."
        )
        print(
            f"  2. Part B (Z U=1024 & Unbalanced Heath-Brown): "
            f"U=1024 N_2P0(2.62M) Q1/3: op/RMT={b_1024_2p['op_rmt']:.4f}, Diag%={b_1024_2p['diag_pct']:.2f}%, Re_N={b_1024_2p['r_exp_N']:.4f}; "
            f"U=1024 N_4M(4.19M) Q1/3: op/RMT={b_1024_4m['op_rmt']:.4f}, Diag%={b_1024_4m['diag_pct']:.2f}%, Re_N={b_1024_4m['r_exp_N']:.4f}; "
            f"HB_1/3_4.19M ({b_hb13['U']},{b_hb13['V']}): op/RMT={b_hb13['op_rmt']:.4f}, Diag%={b_hb13['diag_pct']:.2f}%, Re_N={b_hb13['r_exp_N']:.4f}; "
            f"C^Z(1024) RMS/sqrt(V)={cz_1024_2p['rms_sv']:.4f} (N_2P0) / {cz_1024_4m['rms_sv']:.4f} (N_4M), Tr4/Off err<={max(cz_1024_2p['err_tr4'], cz_1024_4m['err_tr4'], cz_1024_2p['err_off'], cz_1024_4m['err_off']):.2e}."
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
