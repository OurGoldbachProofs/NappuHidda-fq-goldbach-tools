#!/usr/bin/env python3
"""
exp73_q3_and_Z_centered_minorarc_FII_closure.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 73 (Dual-Track Follow-Up to exp69):
  Track A (F_3[T], H = P + Q):
    Analytic Dissection of exp69's Centered Minor-Arc Type II F_II_minor (> n/3)
    (Off/Diag = +0.0045, log_3|Off|/12 = 1.4844 << 2.0) via Inner v-Sum C(u_1, u_2)
    Stratification & Dual (Q_1, Q_2) Farey-Delta Congruence Selector (n = 8..12).
  Track B (Direct Z-Transfer to Integer Binary Goldbach N = p_1 + p_2):
    Centered Minor-Arc Type II Operator F_II_minor^Z(u, v) = W(u/U)W(v/U) 1_{uv<N}
    (Lambda(N - uv) - M_major^Z(N - uv)) across U = 128, 256, 512 (N ~ 2.5 U^2,
    generic even 2*P_0 and 6|N, plus full-box N ~ 4.2 U^2; flat vs smooth C^infty
    Mellin bump; Q_0 in {floor(N^{1/4}), floor(N^{1/3})}, arc widths & Ramanujan):
    SVD/MP_hom/MP_QVE/MP_RMT, Tr_4 Diag/OffDiag, chi_q (q<=30), a^{it} (low & high t),
    e(theta*u)/e(theta*u^2), Ray-Class chi_q*a^{it}, & Dykstra 1-bounded Suprema.

Sections:
  Part 0 -- Exact Ground-Truth Verification (0 mismatches):
            [0A] Track A (F_3[T], n = 8..12): Reproduce exp69 F_II_minor (> n/3)
                 Tr_4, Diag, OffDiag, op/MP, & verify Tr_4 = sum |C(u1, u2)|^2 (< 1e-12).
            [0B] Track B (Z, N <= 2,000,000): Primary vs Linear-SPF vs Python (100k)
                 sieves, Dirichlet identities, exact DFT Plancherel & disjointness,
                 F_all^Z == M_major^Z + F_II_minor^Z (< 1e-12), & Ramanujan comparison.
  Part A -- Track A (F_3[T] Analytic OffDiag < 3^{2n} Dissection, n = 8..12):
            [A1] Inner v-Correlation C(u1, u2) scaling & stratification by deg(u1-u2),
                 deg gcd(u1, u2), and (T^3 - T) divisibility / coset geometry.
            [A2] Exact Dual (Q1, Q2) Farey-Delta Selector Verification (n = 8, 9),
                 (Q1=Q2) vs (gcd>1, Q1!=Q2) vs (coprime) Attribution of C & OffDiag(Tr4)
                 (n = 8..12, brute-force cross-checked at n=8..10), & Weil/Katz Ledger.
  Part B -- Track B (Direct Z Transfer: Integer Binary Goldbach F_II_minor^Z, U=128..512):
            [B1] Spectral & Tr_4 Diag/OffDiag Scaling (flat vs smooth flattop, N=2*P_0 vs 6|N,
                 F_full vs Q_0=N^{1/4} vs Q_0=N^{1/3} vs B_0=4 vs M_Ram & full-box 4.2 U^2).
            [B2] Adversarial & Analytic Extremizer Battery in Z (chi_q, a^{it} low/high t,
                 e(theta*u), e(theta*u^2), Ray-Class chi_q*a^{it}, Multi-Start Real/Complex
                 Dykstra + PGD 1-bounded Suprema) & Vector Anatomy of v1*, beta*.
            [B3] Honest Step-6 Exact fractions.Fraction Margin Ledger (F_3[T] vs Z).
  Part C -- Red-Team Held-Out Counter-Universe Audit (0 leaks, 100.0% separation):
            [C1] F_3[T] Stream (n = 8, 9 -> 10..12): TRUE vs F3_C_PairSpike_Fake.
            [C2] Z Lambda Stream (U = 128, 256 -> 512): TRUE vs Z_MinorGB_Spike_Fake.
            [C3] Z Mobius Stream (U = 128, 256 -> 512): TRUE vs Z_Mu2_AntiShift_Fake &
                 Z_Mu_MinorSpike_Fake (mod-30 / major-arc IPF err < 1e-12).
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
import math
import os
import random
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

static int poly_divides_c(int d_idx, int q_idx) {
    int a[16], b[16], qp[16], rp[16], dqo = -1, dro = -1;
    int ta = q_idx, tb = d_idx;
    for (int i = 0; i < 16; i++) { a[i] = ta % 3; ta /= 3; b[i] = tb % 3; tb /= 3; }
    int da = poly_deg_c(a, 16);
    int db = poly_deg_c(b, 16);
    if (db < 0 || da < db) return 0;
    poly_divmod_c(a, da, b, db, qp, &dqo, rp, &dro);
    return (dro < 0) ? 1 : 0;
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
            long double r = lfr[i], m = lfi[i];
            lpr[i] = r * r - m * m;
            lpi[i] = 2.0L * r * m;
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
        free(lgr);
        free(lgi);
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
    free(lfr); free(lfi);
    free(lpr); free(lpi);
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

void eval_chi_single_c(
    int deg_m, int q_idx, int dq, int phi, int k_pow, const int *dlog, double *out_re, double *out_im
) {
    int nm = 1;
    for (int i = 0; i < deg_m; i++) nm *= 3;
    int q_pol[16];
    int tq = q_idx;
    for (int i = 0; i < 16; i++) { q_pol[i] = tq % 3; tq /= 3; }
    const double TWO_PI = 6.283185307179586476925286766559;

    for (int i = 0; i < nm; i++) {
        int a[16], qp[16], rp[16], dqo = -1, dro = -1;
        int ti = i;
        for (int k = 0; k < deg_m; k++) { a[k] = ti % 3; ti /= 3; }
        a[deg_m] = 1;
        for (int k = deg_m + 1; k < 16; k++) a[k] = 0;
        poly_divmod_c(a, deg_m, q_pol, dq, qp, &dqo, rp, &dro);
        int rem = 0, p3 = 1;
        for (int k = 0; k <= dro; k++) { rem += rp[k] * p3; p3 *= 3; }
        if (rem > 0) {
            int idx_p = (int)(((int64_t)k_pow * (int64_t)dlog[rem]) % phi);
            double ang = TWO_PI * (double)idx_p / (double)phi;
            out_re[i] = cos(ang);
            out_im[i] = sin(ang);
        } else {
            out_re[i] = 0.0;
            out_im[i] = 0.0;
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

/* Compute exact C(u1, u2) = sum_v F(u1, v) F(u2, v) and Dv(u1, u2) = sum_v F(u1,v)^2 F(u2,v)^2 */
void compute_c_and_dv_c(int nu, int nv, const double *F_mat, double *out_C, double *out_Dv) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < nu; i++) {
        const double *fi = &F_mat[(size_t)i * nv];
        for (int j = i; j < nu; j++) {
            const double *fj = &F_mat[(size_t)j * nv];
            double sc = 0.0, sd = 0.0;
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

/* Fast C99 build_shell_kernel using 80-bit radix-3 FFT */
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

/* Fast C99 pair stratification of C(u1, u2) by deg(u1-u2), deg gcd(u1,u2), and (T^3 - T) */
void stratify_c_pairs_c(
    int d_u,
    const double *C_mat,
    double *out_diff_sum2, double *out_diff_max2, int *out_diff_cnt,
    double *out_gcd_sum2,  double *out_gcd_max2,  int *out_gcd_cnt,
    double *out_t3t_sum2,  double *out_t3t_max2,  int *out_t3t_cnt
) {
    int nu = 1;
    for (int i = 0; i < d_u; i++) nu *= 3;
    int *u_dig = (int *)malloc(sizeof(int) * (size_t)nu * (size_t)d_u);
    int *u_t3t_rem = (int *)malloc(sizeof(int) * (size_t)nu);
    int *u_t3t_div = (int *)malloc(sizeof(int) * (size_t)nu);
    for (int u = 0; u < nu; u++) {
        int tmp = u, v1 = 1, v2 = (d_u % 2 == 0) ? 1 : 2, sgn = 1;
        int v0 = tmp % 3;
        for (int k = 0; k < d_u; k++) {
            int c = tmp % 3;
            u_dig[u * d_u + k] = c;
            v1 += c;
            v2 += sgn * c;
            sgn = -sgn;
            tmp /= 3;
        }
        v1 %= 3; if (v1 < 0) v1 += 3;
        v2 %= 3; if (v2 < 0) v2 += 3;
        u_t3t_rem[u] = v0 + 3 * v1 + 9 * v2;
        u_t3t_div[u] = (v0 == 0 || v1 == 0 || v2 == 0) ? 1 : 0;
    }
    for (int k = 0; k < d_u; k++) {
        out_diff_sum2[k] = out_diff_max2[k] = 0.0; out_diff_cnt[k] = 0;
        out_gcd_sum2[k] = out_gcd_max2[k] = 0.0;   out_gcd_cnt[k] = 0;
    }
    for (int k = 0; k < 3; k++) {
        out_t3t_sum2[k] = out_t3t_max2[k] = 0.0; out_t3t_cnt[k] = 0;
    }
    for (int u1 = 0; u1 < nu; u1++) {
        int um1 = nu + u1;
        const int *d1 = &u_dig[u1 * d_u];
        int r1 = u_t3t_rem[u1], div1 = u_t3t_div[u1];
        for (int u2 = u1 + 1; u2 < nu; u2++) {
            double cv = C_mat[(size_t)u1 * nu + u2];
            double c2 = cv * cv;
            const int *d2 = &u_dig[u2 * d_u];
            int dd = 0;
            for (int k = d_u - 1; k >= 0; k--) {
                if (d1[k] != d2[k]) { dd = k; break; }
            }
            out_diff_sum2[dd] += c2;
            if (c2 > out_diff_max2[dd]) out_diff_max2[dd] = c2;
            out_diff_cnt[dd]++;

            int dg = poly_gcd_deg_c(um1, nu + u2);
            if (dg < 0) dg = 0;
            if (dg >= d_u) dg = d_u - 1;
            out_gcd_sum2[dg] += c2;
            if (c2 > out_gcd_max2[dg]) out_gcd_max2[dg] = c2;
            out_gcd_cnt[dg]++;

            if (r1 == u_t3t_rem[u2]) {
                out_t3t_sum2[0] += c2;
                if (c2 > out_t3t_max2[0]) out_t3t_max2[0] = c2;
                out_t3t_cnt[0]++;
            }
            if (div1 && u_t3t_div[u2]) {
                out_t3t_sum2[1] += c2;
                if (c2 > out_t3t_max2[1]) out_t3t_max2[1] = c2;
                out_t3t_cnt[1]++;
            } else if (!div1 && !u_t3t_div[u2]) {
                out_t3t_sum2[2] += c2;
                if (c2 > out_t3t_max2[2]) out_t3t_max2[2] = c2;
                out_t3t_cnt[2]++;
            }
        }
    }
    free(u_dig); free(u_t3t_rem); free(u_t3t_div);
}

/* Fast C99 helpers for Part C F_3[T] marginal class arrays & verification */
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

/* Exact (Q1==Q2) vs (gcd>1, Q1!=Q2) vs (coprime) attribution via Q-bucket + Mobius D-bucket */
void analyze_q_decomposition_c(
    int n,
    int d_u,
    int d_v,
    int d_maj,
    int h_low,
    const double *F_minor,       /* [nu * nv] */
    const double *C_tot,         /* [nu * nu] */
    const double *fre_hi,
    const double *fre_lo,
    const double *fim_hi,
    const double *fim_lo,
    const int *deg_q,
    const int *q_idx,
    const int8_t *mu_f3,
    const int *uv_two_low,       /* [nu * nv] */
    double *out_C_same,          /* [nu * nu] */
    double *out_C_gcd_all,       /* [nu * nu] */
    double *out_S_dv             /* [S_dv_same, S_dv_gcd_all, S_dv_tot] */
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int m_far = n / 2;
    int nu = pow3[d_u], nv = pow3[d_v];
    int max_q = 2 * pow3[m_far];

    /* Precompute weighted minor-arc Fourier modes c_re, c_im = f_hat * omega^{-alpha . h} / M */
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

    /* Bucket minor-arc alpha indices by q_idx */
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

    /* List of active minor-arc Qs and squarefree Mobius Ds */
    int *active_qs = (int *)malloc(sizeof(int) * (size_t)max_q);
    int n_act_q = 0;
    for (int q = pow3[d_maj + 1]; q < max_q; q++) {
        if (q_cnt[q] > 0) active_qs[n_act_q++] = q;
    }

    int *mob_ds = (int *)malloc(sizeof(int) * (size_t)max_q);
    int n_mob_d = 0;
    for (int deg = 1; deg <= m_far; deg++) {
        for (int d = pow3[deg]; d < 2 * pow3[deg]; d++) {
            if (mu_f3[d] != 0) mob_ds[n_mob_d++] = d;
        }
    }

    /* Precompute transpose F^T for fast row*col and column-sum F(u,v)*F_Q(u,v) */
    size_t nu2 = (size_t)nu * (size_t)nu;
    memset(out_C_same, 0, nu2 * sizeof(double));
    memset(out_C_gcd_all, 0, nu2 * sizeof(double));

    double S_dv_tot = 0.0;
    for (int k = 0; k < nv; k++) {
        double s2 = 0.0, s4 = 0.0;
        for (int i = 0; i < nu; i++) {
            double v = F_minor[(size_t)i * nv + k];
            double v2 = v * v;
            s2 += v2;
            s4 += v2 * v2;
        }
        S_dv_tot += s2 * s2 - s4;
    }

    /* Build all work items:
       - Task 0..n_act_q-1: single Q = active_qs[t] (contributes to C_same, AND if mu[Q]!=0 & deg(Q)==m_far, also to C_gcd_all!)
       - Task n_act_q..: Mobius D with deg(D) < m_far */
    int *mob_sub_ds = (int *)malloc(sizeof(int) * (size_t)n_mob_d);
    int n_mob_sub = 0;
    for (int di = 0; di < n_mob_d; di++) {
        int d = mob_ds[di];
        if (d < pow3[m_far]) mob_sub_ds[n_mob_sub++] = d;
    }
    int n_tasks = n_act_q + n_mob_sub;

    int max_threads = 16;
    #ifdef _OPENMP
    int omp_m = omp_get_max_threads();
    if (omp_m < max_threads) max_threads = omp_m;
    #endif

    double *thr_Csame = (double *)calloc((size_t)max_threads * nu2, sizeof(double));
    double *thr_Cgcd  = (double *)calloc((size_t)max_threads * nu2, sizeof(double));
    double *thr_Ssame = (double *)calloc((size_t)max_threads, sizeof(double));
    double *thr_Sgcd  = (double *)calloc((size_t)max_threads, sizeof(double));

    #pragma omp parallel num_threads(max_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *re = (double *)malloc(sizeof(double) * (size_t)M);
        double *im = (double *)malloc(sizeof(double) * (size_t)M);
        double *Fq = (double *)malloc(sizeof(double) * (size_t)nu * nv);
        double *my_Csame = &thr_Csame[(size_t)tid * nu2];
        double *my_Cgcd  = &thr_Cgcd[(size_t)tid * nu2];
        double my_Ssame = 0.0, my_Sgcd = 0.0;

        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < n_tasks; t++) {
            memset(re, 0, sizeof(double) * (size_t)M);
            memset(im, 0, sizeof(double) * (size_t)M);
            int is_q_task = (t < n_act_q);
            int is_top_mob = 0;
            double mob_coef = 0.0;
            if (is_q_task) {
                int q = active_qs[t];
                for (int p = q_off[q]; p < q_off[q + 1]; p++) {
                    int idx = q_pts[p];
                    re[idx] = m_re[idx];
                    im[idx] = m_im[idx];
                }
                if (q >= pow3[m_far] && mu_f3[q] != 0) {
                    is_top_mob = 1;
                    mob_coef = -(double)mu_f3[q];
                }
            } else {
                int d = mob_sub_ds[t - n_act_q];
                mob_coef = -(double)mu_f3[d];
                for (int qi = 0; qi < n_act_q; qi++) {
                    int q = active_qs[qi];
                    if (poly_divides_c(d, q)) {
                        for (int p = q_off[q]; p < q_off[q + 1]; p++) {
                            int idx = q_pts[p];
                            re[idx] = m_re[idx];
                            im[idx] = m_im[idx];
                        }
                    }
                }
            }
            fft3_d_inplace(re, im, n, 1);
            for (int k = 0; k < nu * nv; k++) {
                Fq[k] = re[uv_two_low[k]];
            }

            /* Accumulate S_dv = sum_v [(sum_u F(u,v) Fq(u,v))^2 - sum_u F(u,v)^2 Fq(u,v)^2] */
            double sd_val = 0.0;
            for (int k = 0; k < nv; k++) {
                double s1 = 0.0, s2 = 0.0;
                for (int i = 0; i < nu; i++) {
                    double p = F_minor[(size_t)i * nv + k] * Fq[(size_t)i * nv + k];
                    s1 += p;
                    s2 += p * p;
                }
                sd_val += s1 * s1 - s2;
            }
            if (is_q_task) my_Ssame += sd_val;
            if (is_top_mob || !is_q_task) my_Sgcd += mob_coef * sd_val;

            /* 32x32 L2-blocked + 2x4 register-tiled upper-triangle G = Fq * Fq^T */
            const int do_s = is_q_task ? 1 : 0;
            const int do_g = (is_top_mob || !is_q_task) ? 1 : 0;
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
                                    if (do_s) my_Csame[(size_t)ii * nu + jj] += acc;
                                    if (do_g) my_Cgcd[(size_t)ii * nu + jj] += mob_coef * acc;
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
                            if (do_s) {
                                my_Csame[(size_t)i * nu + j] += s00; my_Csame[(size_t)i * nu + j + 1] += s01;
                                my_Csame[(size_t)i * nu + j + 2] += s02; my_Csame[(size_t)i * nu + j + 3] += s03;
                                my_Csame[(size_t)(i + 1) * nu + j] += s10; my_Csame[(size_t)(i + 1) * nu + j + 1] += s11;
                                my_Csame[(size_t)(i + 1) * nu + j + 2] += s12; my_Csame[(size_t)(i + 1) * nu + j + 3] += s13;
                            }
                            if (do_g) {
                                my_Cgcd[(size_t)i * nu + j] += mob_coef * s00; my_Cgcd[(size_t)i * nu + j + 1] += mob_coef * s01;
                                my_Cgcd[(size_t)i * nu + j + 2] += mob_coef * s02; my_Cgcd[(size_t)i * nu + j + 3] += mob_coef * s03;
                                my_Cgcd[(size_t)(i + 1) * nu + j] += mob_coef * s10; my_Cgcd[(size_t)(i + 1) * nu + j + 1] += mob_coef * s11;
                                my_Cgcd[(size_t)(i + 1) * nu + j + 2] += mob_coef * s12; my_Cgcd[(size_t)(i + 1) * nu + j + 3] += mob_coef * s13;
                            }
                        }
                        for (; j < jend; j++) {
                            const double *fj = &Fq[(size_t)j * nv];
                            double s0 = 0.0, s1 = 0.0;
                            #pragma omp simd reduction(+:s0,s1)
                            for (int k = 0; k < nv; k++) {
                                double bk = fj[k];
                                s0 += fi0[k] * bk; s1 += fi1[k] * bk;
                            }
                            if (do_s) {
                                my_Csame[(size_t)i * nu + j] += s0; my_Csame[(size_t)(i + 1) * nu + j] += s1;
                            }
                            if (do_g) {
                                my_Cgcd[(size_t)i * nu + j] += mob_coef * s0; my_Cgcd[(size_t)(i + 1) * nu + j] += mob_coef * s1;
                            }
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
                            if (do_s) my_Csame[(size_t)i * nu + j] += acc;
                            if (do_g) my_Cgcd[(size_t)i * nu + j] += mob_coef * acc;
                        }
                    }
                }
            }
        }
        thr_Ssame[tid] = my_Ssame;
        thr_Sgcd[tid] = my_Sgcd;
        free(re); free(im); free(Fq);
    }

    double S_dv_same = 0.0, S_dv_gcd_all = 0.0;
    for (int tid = 0; tid < max_threads; tid++) {
        S_dv_same += thr_Ssame[tid];
        S_dv_gcd_all += thr_Sgcd[tid];
        const double *ts = &thr_Csame[(size_t)tid * nu2];
        const double *tg = &thr_Cgcd[(size_t)tid * nu2];
        for (int i = 0; i < nu; i++) {
            for (int j = i; j < nu; j++) {
                out_C_same[(size_t)i * nu + j] += ts[(size_t)i * nu + j];
                out_C_gcd_all[(size_t)i * nu + j] += tg[(size_t)i * nu + j];
            }
        }
    }
    for (int i = 0; i < nu; i++) {
        for (int j = 0; j < i; j++) {
            out_C_same[(size_t)i * nu + j] = out_C_same[(size_t)j * nu + i];
            out_C_gcd_all[(size_t)i * nu + j] = out_C_gcd_all[(size_t)j * nu + i];
        }
    }

    out_S_dv[0] = S_dv_same;
    out_S_dv[1] = S_dv_gcd_all;
    out_S_dv[2] = S_dv_tot;

    (void)C_tot;
    free(thr_Csame); free(thr_Cgcd); free(thr_Ssame); free(thr_Sgcd);
    free(m_re); free(m_im); free(q_cnt); free(q_off); free(q_pts);
    free(active_qs); free(mob_ds); free(mob_sub_ds);
}

/* Brute-force pairwise (Q1, Q2) cross-check for small n <= 10 */
void analyze_q_bruteforce_c(
    int n,
    int d_u,
    int d_v,
    int d_maj,
    int h_low,
    const double *F_minor,
    const double *fre_hi,
    const double *fre_lo,
    const double *fim_hi,
    const double *fim_lo,
    const int *deg_q,
    const int *q_idx,
    const int *uv_two_low,
    double *out_C_same,
    double *out_C_gcd_ne,
    double *out_C_cop,
    double *out_S_dv_3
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

    double *all_Fq = (double *)malloc((size_t)nq * nu * nv * sizeof(double));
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
        double *Fq = &all_Fq[(size_t)qi * nu * nv];
        for (int k = 0; k < nu * nv; k++) Fq[k] = re[uv_two_low[k]];
        free(re); free(im);
    }

    memset(out_C_same, 0, (size_t)nu * nu * sizeof(double));
    memset(out_C_gcd_ne, 0, (size_t)nu * nu * sizeof(double));
    memset(out_C_cop, 0, (size_t)nu * nu * sizeof(double));

    double sd0 = 0.0, sd1 = 0.0, sd2 = 0.0;
    /* Precompute Sum_u F(u,v) * Fq(u,v) for each qi, v */
    double *FFq_sum = (double *)calloc((size_t)nq * nv, sizeof(double));
    for (int qi = 0; qi < nq; qi++) {
        const double *Fq = &all_Fq[(size_t)qi * nu * nv];
        for (int v = 0; v < nv; v++) {
            double s = 0.0;
            for (int u = 0; u < nu; u++) s += F_minor[(size_t)u * nv + v] * Fq[(size_t)u * nv + v];
            FFq_sum[(size_t)qi * nv + v] = s;
        }
    }

    for (int qi = 0; qi < nq; qi++) {
        int q1 = active_qs[qi];
        const double *F1 = &all_Fq[(size_t)qi * nu * nv];
        for (int qj = 0; qj < nq; qj++) {
            int q2 = active_qs[qj];
            const double *F2 = &all_Fq[(size_t)qj * nu * nv];
            int bucket = (q1 == q2) ? 0 : ((poly_gcd_deg_c(q1, q2) >= 1) ? 1 : 2);
            double *dstC = (bucket == 0) ? out_C_same : ((bucket == 1) ? out_C_gcd_ne : out_C_cop);
            for (int u1 = 0; u1 < nu; u1++) {
                const double *r1 = &F1[(size_t)u1 * nv];
                for (int u2 = 0; u2 < nu; u2++) {
                    const double *r2 = &F2[(size_t)u2 * nv];
                    double c = 0.0;
                    for (int v = 0; v < nv; v++) c += r1[v] * r2[v];
                    dstC[(size_t)u1 * nu + u2] += c;
                }
            }
            double sd = 0.0;
            for (int v = 0; v < nv; v++) {
                double prod = FFq_sum[(size_t)qi * nv + v] * FFq_sum[(size_t)qj * nv + v];
                double diag_u = 0.0;
                for (int u = 0; u < nu; u++) {
                    double fm = F_minor[(size_t)u * nv + v];
                    diag_u += (fm * fm) * F1[(size_t)u * nv + v] * F2[(size_t)u * nv + v];
                }
                sd += prod - diag_u;
            }
            if (bucket == 0) sd0 += sd;
            else if (bucket == 1) sd1 += sd;
            else sd2 += sd;
        }
    }
    out_S_dv_3[0] = sd0;
    out_S_dv_3[1] = sd1;
    out_S_dv_3[2] = sd2;

    free(FFq_sum); free(all_Fq); free(active_qs); free(m_re); free(m_im);
}

/* ======================================================================= */
/* Part 2: Linear Algebra, Exact SVD, Bilinear Eval, & 1-Bounded Opt       */
/* ======================================================================= */

static void tred2_c(int n, double *z, double *d, double *e) {
    double *g_arr = (double *)malloc((size_t)n * sizeof(double));
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[(size_t)i * n + k]);
            if (scale == 0.0) {
                e[i] = z[(size_t)i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    z[(size_t)i * n + k] /= scale;
                    h += z[(size_t)i * n + k] * z[(size_t)i * n + k];
                }
                double f = z[(size_t)i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[(size_t)i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[(size_t)j * n + i] = z[(size_t)i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++) g += z[(size_t)j * n + k] * z[(size_t)i * n + k];
                    for (int k = j + 1; k <= l; k++) g += z[(size_t)k * n + j] * z[(size_t)i * n + k];
                    e[j] = g / h;
                    f += e[j] * z[(size_t)i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = z[(size_t)i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) z[(size_t)j * n + k] -= (f * e[k] + g * z[(size_t)i * n + k]);
                }
            }
        } else {
            e[i] = z[(size_t)i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        int l = i - 1;
        if (d[i] != 0.0 && l >= 0) {
            const double *zi = &z[(size_t)i * n];
            for (int j = 0; j <= l; j++) g_arr[j] = 0.0;
            for (int k = 0; k <= l; k++) {
                double zik = zi[k];
                const double *zk = &z[(size_t)k * n];
                #pragma omp simd
                for (int j = 0; j <= l; j++) g_arr[j] += zik * zk[j];
            }
            for (int k = 0; k <= l; k++) {
                double zki = z[(size_t)k * n + i];
                double *zk = &z[(size_t)k * n];
                #pragma omp simd
                for (int j = 0; j <= l; j++) zk[j] -= zki * g_arr[j];
            }
        }
        d[i] = z[(size_t)i * n + i];
        z[(size_t)i * n + i] = 1.0;
        for (int j = 0; j <= l; j++) z[(size_t)j * n + i] = z[(size_t)i * n + j] = 0.0;
    }
    free(g_arr);
}

static double pythag_c(double a, double b) {
    double absa = fabs(a), absb = fabs(b);
    if (absa > absb) { double r = absb / absa; return absa * sqrt(1.0 + r * r); }
    if (absb == 0.0) return 0.0;
    double r = absa / absb;
    return absb * sqrt(1.0 + r * r);
}

static int tqli_c(int n, double *d, double *e, double *z) {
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
            if (iter++ == 90) return -1;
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
                double *z1 = &z[(size_t)(i + 1) * n];
                double *z0 = &z[(size_t)i * n];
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
    double *G = (double *)malloc((size_t)nu * nu * sizeof(double));
    double *G0 = (double *)malloc((size_t)nu * nu * sizeof(double));

    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < nu; i++) {
        const double *fi = &F_mat[(size_t)i * nv];
        for (int j = i; j < nu; j++) {
            const double *fj = &F_mat[(size_t)j * nv];
            double acc = 0.0;
            #pragma omp simd reduction(+:acc)
            for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
            G[(size_t)i * nu + j] = G[(size_t)j * nu + i] = acc;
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
    tred2_c(nu, G, d, e);
    for (int i = 0; i < nu; i++) {
        for (int j = i + 1; j < nu; j++) {
            double tmp = G[(size_t)i * nu + j];
            G[(size_t)i * nu + j] = G[(size_t)j * nu + i];
            G[(size_t)j * nu + i] = tmp;
        }
    }
    int rc = tqli_c(nu, d, e, G);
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

    double max_res = 0.0;
    for (int k = 0; k < nu; k++) {
        double ev = d[ord[k]];
        out_sv[k] = (ev > 0.0) ? sqrt(ev) : 0.0;
    }
    for (int k = 0; k < k_top && k < nu; k++) {
        int col = ord[k];
        double lam = (d[col] > 0.0) ? d[col] : 0.0;
        double sv = sqrt(lam);
        double *uk = &out_U_top[(size_t)k * nu];
        double *vk = &out_V_top[(size_t)k * nv];
        for (int i = 0; i < nu; i++) uk[i] = G[(size_t)col * nu + i];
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

    double *FT = (double *)malloc((size_t)nv * nu * sizeof(double));
    for (int i = 0; i < nu; i++)
        for (int j = 0; j < nv; j++) FT[(size_t)j * nu + i] = F_mat[(size_t)i * nv + j];

    double best_abs = 0.0;
    #pragma omp parallel if (nu >= 128)
    {
        double *a_vec = (double *)malloc(sizeof(double) * (size_t)nu);
        double *b_vec = (double *)malloc(sizeof(double) * (size_t)nv);
        double local_best = 0.0;
        #pragma omp for schedule(dynamic, 1)
        for (int st = 0; st < 28; st++) {
            if (st == 0) {
                for (int i = 0; i < nu; i++) a_vec[i] = (out_U_top[i] >= 0.0) ? 1.0 : -1.0;
            } else if (st == 1) {
                for (int j = 0; j < nv; j++) b_vec[j] = (out_V_top[j] >= 0.0) ? 1.0 : -1.0;
                for (int i = 0; i < nu; i++) {
                    const double *row = &F_mat[(size_t)i * nv];
                    double acc = 0.0;
                    #pragma omp simd reduction(+:acc)
                    for (int j = 0; j < nv; j++) acc += row[j] * b_vec[j];
                    a_vec[i] = (acc >= 0.0) ? 1.0 : -1.0;
                }
            } else {
                uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(st + 1) * 0xBF58476D1CE4E5B9ULL);
                for (int i = 0; i < nu; i++) {
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    a_vec[i] = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
                }
            }
            double cur_val = 0.0;
            for (int it = 0; it < 35; it++) {
                for (int j = 0; j < nv; j++) {
                    const double *col = &FT[(size_t)j * nu];
                    double acc = 0.0;
                    #pragma omp simd reduction(+:acc)
                    for (int i = 0; i < nu; i++) acc += col[i] * a_vec[i];
                    b_vec[j] = (acc >= 0.0) ? 1.0 : -1.0;
                }
                double val = 0.0;
                for (int i = 0; i < nu; i++) {
                    const double *row = &F_mat[(size_t)i * nv];
                    double acc = 0.0;
                    #pragma omp simd reduction(+:acc)
                    for (int j = 0; j < nv; j++) acc += row[j] * b_vec[j];
                    a_vec[i] = (acc >= 0.0) ? 1.0 : -1.0;
                    val += fabs(acc);
                }
                if (val > local_best) local_best = val;
                if (fabs(val - cur_val) <= 1e-12 * (val > 1.0 ? val : 1.0)) break;
                cur_val = val;
            }
        }
        free(a_vec); free(b_vec);
        #pragma omp critical
        { if (local_best > best_abs) best_abs = local_best; }
    }
    free(FT);

    out_metrics[0] = tr2;
    out_metrics[1] = tr4;
    out_metrics[2] = diag_both;
    out_metrics[3] = diag_u;
    out_metrics[4] = diag_v;
    out_metrics[5] = diag_tot;
    out_metrics[6] = off_diag;
    out_metrics[7] = max_res;
    out_metrics[8] = best_abs;

    free(ord); free(G); free(G0); free(d); free(e);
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
            for (int it = 0; it < 30; it++) {
                double g_norm = 0.0;
                for (int j = 0; j < nv; j++) {
                    const double *col = &FT[(size_t)j * nu];
                    double g = 0.0;
                    for (int i = 0; i < nu; i++) g += col[i] * a[i];
                    g_norm += g * g;
                }
                double inv_g = (g_norm > 1e-20) ? (step * sqrt((double)nv) / sqrt(g_norm)) : 0.0;
                for (int j = 0; j < nv; j++) {
                    const double *col = &FT[(size_t)j * nu];
                    double g = 0.0;
                    for (int i = 0; i < nu; i++) g += col[i] * a[i];
                    double nb = b[j] + inv_g * g;
                    b[j] = (nb > 1.0) ? 1.0 : ((nb < -1.0) ? -1.0 : nb);
                }
                g_norm = 0.0;
                for (int i = 0; i < nu; i++) {
                    const double *row = &F_mat[(size_t)i * nv];
                    double g = 0.0;
                    for (int j = 0; j < nv; j++) g += row[j] * b[j];
                    g_norm += g * g;
                }
                inv_g = (g_norm > 1e-20) ? (step * sqrt((double)nu) / sqrt(g_norm)) : 0.0;
                for (int i = 0; i < nu; i++) {
                    const double *row = &F_mat[(size_t)i * nv];
                    double g = 0.0;
                    for (int j = 0; j < nv; j++) g += row[j] * b[j];
                    double na = a[i] + inv_g * g;
                    a[i] = (na > 1.0) ? 1.0 : ((na < -1.0) ? -1.0 : na);
                }
                step *= 0.94;
            }
        }

        double cur_val = 0.0;
        for (int it = 0; it < 40; it++) {
            for (int j = 0; j < nv; j++) {
                const double *col = &FT[(size_t)j * nu];
                double acc = 0.0;
                for (int i = 0; i < nu; i++) acc += col[i] * a[i];
                b[j] = (acc >= 0.0) ? 1.0 : -1.0;
            }
            double val = 0.0;
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv];
                double acc = 0.0;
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
        for (int it = 0; it < 40; it++) {
            for (int j = 0; j < nv; j++) {
                const double *col = &FT[(size_t)j * nu];
                double sr = 0.0, sm = 0.0;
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

void run_ipf_c(
    int M, int n_groups, const int *grp_ncls, const int *grp_cls, const double *grp_targs, int n_iters, double *w
) {
    int max_cls = 0;
    for (int g = 0; g < n_groups; g++) if (grp_ncls[g] > max_cls) max_cls = grp_ncls[g];
    double *cur = (double *)malloc(sizeof(double) * (size_t)max_cls);
    double *scale = (double *)malloc(sizeof(double) * (size_t)max_cls);
    for (int it = 0; it < n_iters; it++) {
        int t_off = 0;
        for (int g = 0; g < n_groups; g++) {
            int nc = grp_ncls[g];
            const int *cls = &grp_cls[(size_t)g * M];
            const double *tg = &grp_targs[t_off];
            for (int c = 0; c < nc; c++) cur[c] = 0.0;
            for (int x = 0; x < M; x++) cur[cls[x]] += w[x];
            for (int c = 0; c < nc; c++) scale[c] = (cur[c] > 0.0) ? (tg[c] / cur[c]) : 1.0;
            for (int x = 0; x < M; x++) w[x] *= scale[cls[x]];
            t_off += nc;
        }
    }
    free(cur); free(scale);
}

/* ======================================================================= */
/* Part 3: Integer Z Sieve, Fast Radix-2 FFT, Major Arcs, QVE, & Stealth   */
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
    int32_t *primes = (int32_t *)malloc((size_t)(max_n / 10 + 1024) * sizeof(int32_t));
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
    unsigned short oldcw = enter_x87_pc64();
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)L);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)L);
    for (int i = 0; i < L; i++) {
        lre[i] = (long double)re[i];
        lim[i] = (long double)im[i];
    }
    int j = 0;
    for (int i = 1; i < L; i++) {
        int bit = L >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            long double tr = lre[i], ti = lim[i];
            lre[i] = lre[j]; lim[i] = lim[j];
            lre[j] = tr; lim[j] = ti;
        }
    }
    if (L <= 1) { free(lre); free(lim); leave_x87_cw(oldcw); return; }
    const long double PI_L = 3.141592653589793238462643383279502884L;
    long double ang_sign = (sign >= 0) ? 1.0L : -1.0L;
    int half_L = L >> 1;
    long double *tw_r = (long double *)malloc(sizeof(long double) * (size_t)half_L);
    long double *tw_i = (long double *)malloc(sizeof(long double) * (size_t)half_L);
    long double base_ang = ang_sign * 2.0L * PI_L / (long double)L;
    if (half_L >= 512) {
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < half_L; k++) {
            long double a = base_ang * (long double)k;
            tw_r[k] = cosl(a);
            tw_i[k] = sinl(a);
        }
    } else {
        for (int k = 0; k < half_L; k++) {
            long double a = base_ang * (long double)k;
            tw_r[k] = cosl(a);
            tw_i[k] = sinl(a);
        }
    }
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
                    long double wr = tw_r[tk], wi = tw_i[tk];
                    long double ur = lre[i0], ui = lim[i0];
                    long double vr = lre[i1] * wr - lim[i1] * wi;
                    long double vi = lre[i1] * wi + lim[i1] * wr;
                    lre[i0] = ur + vr; lim[i0] = ui + vi;
                    lre[i1] = ur - vr; lim[i1] = ui - vi;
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
                    long double wr = tw_r[tk], wi = tw_i[tk];
                    long double ur = lre[i0], ui = lim[i0];
                    long double vr = lre[i1] * wr - lim[i1] * wi;
                    long double vi = lre[i1] * wi + lim[i1] * wr;
                    lre[i0] = ur + vr; lim[i0] = ui + vi;
                    lre[i1] = ur - vr; lim[i1] = ui - vi;
                }
            }
        } else {
            for (int base = 0; base < L; base += len) {
                if (half >= 1024) {
                    #pragma omp parallel for schedule(static)
                    for (int k = 0; k < half; k++) {
                        int i0 = base + k, i1 = i0 + half;
                        int tk = k * stride;
                        long double wr = tw_r[tk], wi = tw_i[tk];
                        long double ur = lre[i0], ui = lim[i0];
                        long double vr = lre[i1] * wr - lim[i1] * wi;
                        long double vi = lre[i1] * wi + lim[i1] * wr;
                        lre[i0] = ur + vr; lim[i0] = ui + vi;
                        lre[i1] = ur - vr; lim[i1] = ui - vi;
                    }
                } else {
                    for (int k = 0; k < half; k++) {
                        int i0 = base + k, i1 = i0 + half;
                        int tk = k * stride;
                        long double wr = tw_r[tk], wi = tw_i[tk];
                        long double ur = lre[i0], ui = lim[i0];
                        long double vr = lre[i1] * wr - lim[i1] * wi;
                        long double vi = lre[i1] * wi + lim[i1] * wr;
                        lre[i0] = ur + vr; lim[i0] = ui + vi;
                        lre[i1] = ur - vr; lim[i1] = ui - vi;
                    }
                }
            }
        }
    }
    for (int i = 0; i < L; i++) {
        re[i] = (double)lre[i];
        im[i] = (double)lim[i];
    }
    free(tw_r); free(tw_i);
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

int build_major_mask_c(int L, int64_t N, int Q0, double B0, uint8_t *is_maj) {
    memset(is_maj, 0, (size_t)L);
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

/* Split signal f_in[0..N-1] via exact length-L DFT into M_major and F_minor */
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

/* Fast 2-FFT minor-arc extractor (omits unused m_maj inverse FFT) */
void dft_minor_only_c(
    int L, int N, const double *f_in, const uint8_t *is_maj,
    double *out_min, double *out_planch_err, double *out_max_im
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
    for (int k = 0; k < L; k++) {
        double p2 = re[k] * re[k] + im[k] * im[k];
        l2_freq += p2;
        if (is_maj[k]) {
            re[k] = 0.0;
            im[k] = 0.0;
        }
    }
    l2_freq /= (double)L;
    *out_planch_err = fabs(l2_phys - l2_freq) / (l2_phys > 1.0 ? l2_phys : 1.0);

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

double build_mu2_antishift_c(int N, const int8_t *mu_arr, double *out_mu2) {
    out_mu2[0] = 0.0;
    double s_t[30] = {0}, s_f[30] = {0};
    int cnt[30] = {0};
    for (int y = 1; y < N; y++) {
        double t = (double)mu_arr[y];
        double f = -(double)mu_arr[y - 1];
        out_mu2[y] = f;
        int r = y % 30;
        s_t[r] += t;
        s_f[r] += f;
        cnt[r]++;
    }
    double delta[30];
    for (int r = 0; r < 30; r++) delta[r] = (cnt[r] > 0) ? ((s_t[r] - s_f[r]) / (double)cnt[r]) : 0.0;
    double chk[30] = {0};
    for (int y = 1; y < N; y++) {
        int r = y % 30;
        out_mu2[y] += delta[r];
        chk[r] += out_mu2[y];
    }
    double mx = 0.0;
    for (int r = 0; r < 30; r++) {
        double e = fabs(chk[r] - s_t[r]) / (double)N;
        if (e > mx) mx = e;
    }
    return mx;
}

void build_ramanujan_kernel_c(
    int N, int Q0, const int8_t *mu_arr, double *out_ram
) {
    int *phi = (int *)malloc((size_t)(Q0 + 1) * sizeof(int));
    for (int i = 0; i <= Q0; i++) phi[i] = i;
    for (int p = 2; p <= Q0; p++) {
        if (phi[p] == p) {
            for (int m = p; m <= Q0; m += p) phi[m] -= phi[m] / p;
        }
    }
    /* Compute sum_{q <= Q0} (mu(q)/phi(q)) c_q(y) via divisor identity:
       (mu(q)/phi(q)) c_q(y) = sum_{d | gcd(q, y)} (mu(q) * d * mu(q/d) / phi(q)) */
    double *d_coef = (double *)calloc((size_t)(Q0 + 1), sizeof(double));
    for (int q = 1; q <= Q0; q++) {
        int mq = (int)mu_arr[q];
        if (mq == 0) continue;
        double base = (double)mq / (double)phi[q];
        for (int d = 1; d <= q; d++) {
            if (q % d == 0) {
                int mqd = (int)mu_arr[q / d];
                if (mqd != 0) d_coef[d] += base * (double)(d * mqd);
            }
        }
    }
    memset(out_ram, 0, (size_t)N * sizeof(double));
    for (int d = 1; d <= Q0; d++) {
        double c = d_coef[d];
        if (fabs(c) < 1e-16) continue;
        for (int y = d; y < N; y += d) out_ram[y] += c;
    }
    free(phi); free(d_coef);
}

void build_z_goldbach_mat_c(
    int U, int64_t N, const double *val_arr, const double *w_vec, double *out_mat
) {
    for (int i = 0; i < U; i++) {
        int64_t u = (int64_t)U + i;
        double wu = w_vec[i];
        double *row = &out_mat[(size_t)i * U];
        for (int j = 0; j < U; j++) {
            int64_t v = (int64_t)U + j;
            int64_t y = N - u * v;
            if (y >= 1 && y < N) {
                row[j] = wu * w_vec[j] * val_arr[y];
            } else {
                row[j] = 0.0;
            }
        }
    }
}

void build_z_mult_mat_c(
    int U, const double *val_arr, const double *w_vec, double *out_mat
) {
    for (int i = 0; i < U; i++) {
        int64_t u = (int64_t)U + i;
        double wu = w_vec[i];
        double *row = &out_mat[(size_t)i * U];
        for (int j = 0; j < U; j++) {
            int64_t v = (int64_t)U + j;
            row[j] = wu * w_vec[j] * val_arr[u * v];
        }
    }
}

/* Eigenvalues-only Householder tridiagonalization + QL (O(n^2) tqli, ~100x faster for RMT edge!) */
static void tred2_vals_c(int n, double *a, double *d, double *e) {
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(a[(size_t)i * n + k]);
            if (scale == 0.0) {
                e[i] = a[(size_t)i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    a[(size_t)i * n + k] /= scale;
                    h += a[(size_t)i * n + k] * a[(size_t)i * n + k];
                }
                double f = a[(size_t)i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[(size_t)i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    g = 0.0;
                    for (int k = 0; k <= j; k++) g += a[(size_t)j * n + k] * a[(size_t)i * n + k];
                    for (int k = j + 1; k <= l; k++) g += a[(size_t)k * n + j] * a[(size_t)i * n + k];
                    e[j] = g / h;
                    f += e[j] * a[(size_t)i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = a[(size_t)i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) a[(size_t)j * n + k] -= (f * e[k] + g * a[(size_t)i * n + k]);
                }
            }
        } else {
            e[i] = a[(size_t)i * n + l];
        }
        d[i] = h;
    }
    e[0] = 0.0;
    for (int i = 0; i < n; i++) d[i] = a[(size_t)i * n + i];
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
            if (iter++ == 90) return -1;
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

/* Solve discrete inhomogeneous Schwinger-Dyson QVE edge s_QVE for matrix F (OpenMP accelerated) */
double analytic_qve_mat_c(int nu, int nv, const double *F_mat) {
    size_t sz = (size_t)nu * (size_t)nv;
    double *V = (double *)malloc(sz * sizeof(double));
    double *VT = (double *)malloc(sz * sizeof(double));
    double tr2 = 0.0, max_r = 0.0;
    for (int i = 0; i < nu; i++) {
        double rs = 0.0;
        for (int j = 0; j < nv; j++) {
            double v = F_mat[(size_t)i * nv + j];
            double v2 = v * v;
            V[(size_t)i * nv + j] = v2;
            VT[(size_t)j * nu + i] = v2;
            rs += v2;
            tr2 += v2;
        }
        if (rs > max_r) max_r = rs;
    }
    if (tr2 <= 1e-18) { free(V); free(VT); return 0.0; }
    double max_c = 0.0;
    for (int j = 0; j < nv; j++) {
        double cs = 0.0;
        for (int i = 0; i < nu; i++) cs += VT[(size_t)j * nu + i];
        if (cs > max_c) max_c = cs;
    }
    double lo = 0.5 * sqrt(tr2 / (double)(nu > nv ? nu : nv));
    double hi = sqrt(max_r) + sqrt(max_c) + 1.0;
    double *g = (double *)malloc((size_t)nu * sizeof(double));
    double *h = (double *)malloc((size_t)nv * sizeof(double));
    for (int step = 0; step < 26; step++) {
        double mid = 0.5 * (lo + hi);
        for (int i = 0; i < nu; i++) g[i] = 0.0;
        for (int j = 0; j < nv; j++) h[j] = 0.0;
        int ok = 1, conv = 0;
        double prev_sum = 0.0, cur_sum = 0.0;
        for (int it = 0; it < 650; it++) {
            int i = 0;
            for (; i + 3 < nu; i += 4) {
                const double *v0 = &V[(size_t)i * nv];
                const double *v1 = &V[(size_t)(i + 1) * nv];
                const double *v2 = &V[(size_t)(i + 2) * nv];
                const double *v3 = &V[(size_t)(i + 3) * nv];
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                #pragma omp simd reduction(+:a0,a1,a2,a3)
                for (int j = 0; j < nv; j++) {
                    double hj = h[j];
                    a0 += v0[j] * hj;
                    a1 += v1[j] * hj;
                    a2 += v2[j] * hj;
                    a3 += v3[j] * hj;
                }
                double d0 = mid - a0, d1 = mid - a1, d2 = mid - a2, d3 = mid - a3;
                if (d0 <= 1e-12 || d1 <= 1e-12 || d2 <= 1e-12 || d3 <= 1e-12) { ok = 0; break; }
                g[i] = 1.0 / d0; g[i + 1] = 1.0 / d1; g[i + 2] = 1.0 / d2; g[i + 3] = 1.0 / d3;
            }
            if (!ok) break;
            for (; i < nu; i++) {
                const double *vi = &V[(size_t)i * nv];
                double acc = 0.0;
                #pragma omp simd reduction(+:acc)
                for (int j = 0; j < nv; j++) acc += vi[j] * h[j];
                double denom = mid - acc;
                if (denom <= 1e-12) { ok = 0; break; }
                g[i] = 1.0 / denom;
            }
            if (!ok) break;
            cur_sum = 0.0;
            int j = 0;
            for (; j + 3 < nv; j += 4) {
                const double *v0 = &VT[(size_t)j * nu];
                const double *v1 = &VT[(size_t)(j + 1) * nu];
                const double *v2 = &VT[(size_t)(j + 2) * nu];
                const double *v3 = &VT[(size_t)(j + 3) * nu];
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                #pragma omp simd reduction(+:a0,a1,a2,a3)
                for (int i2 = 0; i2 < nu; i2++) {
                    double gi = g[i2];
                    a0 += v0[i2] * gi;
                    a1 += v1[i2] * gi;
                    a2 += v2[i2] * gi;
                    a3 += v3[i2] * gi;
                }
                double d0 = mid - a0, d1 = mid - a1, d2 = mid - a2, d3 = mid - a3;
                if (d0 <= 1e-12 || d1 <= 1e-12 || d2 <= 1e-12 || d3 <= 1e-12) { ok = 0; break; }
                double h0 = 1.0 / d0, h1 = 1.0 / d1, h2 = 1.0 / d2, h3 = 1.0 / d3;
                h[j] = h0; h[j + 1] = h1; h[j + 2] = h2; h[j + 3] = h3;
                cur_sum += h0 + h1 + h2 + h3;
            }
            if (!ok) break;
            for (; j < nv; j++) {
                const double *vj = &VT[(size_t)j * nu];
                double acc = 0.0;
                #pragma omp simd reduction(+:acc)
                for (int i2 = 0; i2 < nu; i2++) acc += vj[i2] * g[i2];
                double denom = mid - acc;
                if (denom <= 1e-12) { ok = 0; break; }
                double hv = 1.0 / denom;
                h[j] = hv;
                cur_sum += hv;
            }
            if (!ok) break;
            if (it >= 2 && fabs(cur_sum - prev_sum) <= 2e-7 * (cur_sum > 1.0 ? cur_sum : 1.0)) {
                conv = 1;
                break;
            }
            prev_sum = cur_sum;
        }
        if (ok && conv) hi = mid;
        else lo = mid;
    }
    free(V); free(VT); free(g); free(h);
    return hi;
}

/* Compute median of n_trials Rademacher sign-flip top singular values via fast eigenvalues-only SVD */
double compute_rmt_edge_c(int nu, int nv, const double *F_mat, uint64_t seed_in, int n_trials) {
    double *Fr = (double *)malloc((size_t)nu * nv * sizeof(double));
    double *G = (double *)malloc((size_t)nu * nu * sizeof(double));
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
                for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
                G[(size_t)i * nu + j] = G[(size_t)j * nu + i] = acc;
            }
        }
        tred2_vals_c(nu, G, d, e);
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
    const uint8_t *is_maj, double amp_ratio, int n_pocs,
    double *out_fake, double *out_max_maj_err, double *out_max_m30_err, double *out_l2_err
) {
    (void)n_pocs;
    double *re = (double *)calloc((size_t)L, sizeof(double));
    double *im = (double *)calloc((size_t)L, sizeof(double));
    double *g0 = (double *)calloc((size_t)N, sizeof(double));
    double *g1 = (double *)calloc((size_t)N, sizeof(double));
    double *win_w = (double *)calloc((size_t)N, sizeof(double));
    uint8_t *far_blk = (uint8_t *)calloc((size_t)L, 1);
    double *ft_maj = (double *)malloc((size_t)L * sizeof(double));
    double *ft_min = (double *)malloc((size_t)L * sizeof(double));

    int buf = 120;
    for (int k = 0; k < L; k++) {
        if (!is_maj[k]) continue;
        for (int d = -buf; d <= buf; d++) {
            int kk = k + d;
            if (kk < 0) kk += L;
            else if (kk >= L) kk -= L;
            far_blk[kk] = 1;
        }
    }
    int a_lo = (int)(0.03 * (double)N);
    int a_hi = (int)(0.97 * (double)N);
    const double PI = 3.14159265358979323846;
    for (int y = a_lo; y < a_hi; y++) {
        double s = sin(PI * (double)(y - a_lo) / (double)(a_hi - a_lo));
        double s2 = s * s, s4 = s2 * s2, s8 = s4 * s4;
        win_w[y] = s8 * s8;
    }

    far_minor_window_filter_c(L, N, far_blk, win_w, re, im, g_raw, g1);
    far_minor_window_filter_c(L, N, far_blk, win_w, re, im, f_true, g0);
    free(win_w); free(far_blk);

    double n0 = 0.0, dot01 = 0.0;
    for (int y = 1; y < N; y++) n0 += g0[y] * g0[y];
    n0 = sqrt(n0 > 1e-20 ? n0 : 1.0);
    for (int y = 1; y < N; y++) { g0[y] /= n0; dot01 += g0[y] * g1[y]; }
    double n1 = 0.0;
    for (int y = 1; y < N; y++) { g1[y] -= dot01 * g0[y]; n1 += g1[y] * g1[y]; }
    n1 = sqrt(n1 > 1e-20 ? n1 : 1.0);
    for (int y = 1; y < N; y++) g1[y] /= n1;

    /* Note f_true projected onto (g0, g1) has inner product c0 = <f_true, g0>, c1 = <f_true, g1>.
       Replacing (c0*g0 + c1*g1) by r*(cos(theta)*g0 + sin(theta)*g1) with r = hypot(c0, c1)
       PRESERVES ||f_fake||_2 == ||f_true||_2 IDENTICALLY, AND keeps delta in span(g0, g1)!! */
    double c0 = 0.0, c1 = 0.0, f_norm2 = 0.0;
    for (int y = 1; y < N; y++) {
        c0 += f_true[y] * g0[y];
        c1 += f_true[y] * g1[y];
        f_norm2 += f_true[y] * f_true[y];
    }
    double r_sub = hypot(c0, c1);
    double theta = amp_ratio;
    if (theta > 1.3) theta = 1.3;
    double n_c0 = r_sub * cos(theta);
    double n_c1 = r_sub * sin(theta);
    out_fake[0] = 0.0;
    for (int y = 1; y < N; y++) {
        out_fake[y] = f_true[y] + (n_c0 - c0) * g0[y] + (n_c1 - c1) * g1[y];
    }

    /* Verify errors directly */
    double fk_norm2 = 0.0;
    double m30_t[30], m30_f[30];
    for (int r = 0; r < 30; r++) { m30_t[r] = 0.0; m30_f[r] = 0.0; }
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
    memcpy(ft_maj, re, (size_t)L * sizeof(double));
    memcpy(ft_min, im, (size_t)L * sizeof(double));

    memset(re, 0, (size_t)L * sizeof(double));
    memset(im, 0, (size_t)L * sizeof(double));
    for (int y = 1; y < N; y++) re[y] = f_true[y];
    fft_r2_c(L, re, im, 1);

    double mx_maj = 0.0;
    for (int k = 0; k < L; k++) {
        if (is_maj[k]) {
            double d = hypot(ft_maj[k] - re[k], ft_min[k] - im[k]) / (double)N;
            if (d > mx_maj) mx_maj = d;
        }
    }
    *out_max_maj_err = mx_maj;

    free(re); free(im); free(g0); free(g1); free(ft_maj); free(ft_min);
}
"""


def compile_c_engine() -> ctypes.CDLL:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required"
    tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    c_path = os.path.join(tmpdir.name, "exp73_engine.c")
    dll_name = "exp73_engine.dll" if os.name == "nt" else "exp73_engine.so"
    dll_path = os.path.join(tmpdir.name, dll_name)
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(C_HELPER_SRC)
    flags = [gcc_path, "-O3", "-fopenmp", "-march=native", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    flags.extend([c_path, "-o", dll_path, "-lm"])
    subprocess.check_call(flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dll_dirs = []
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        dll_dirs.append(os.add_dll_directory(os.path.dirname(gcc_path)))
        dll_dirs.append(os.add_dll_directory(tmpdir.name))
    lib = ctypes.CDLL(dll_path)
    lib._tmpdir = tmpdir
    lib._dll_dirs = dll_dirs
    return lib


# ---------------------------------------------------------------------------
# Section 1: Pure Python F_3[T] & Z Helpers + DualEngine Wrapper
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return tuple(c % 3 for c in coeffs[: i + 1])


def int_to_poly(idx: int) -> Poly:
    if idx == 0:
        return ()
    out = []
    while idx:
        out.append(idx % 3)
        idx //= 3
    return tuple(out)


def poly_to_int(f: Poly) -> int:
    val = 0
    p = 1
    for c in f:
        val += (c % 3) * p
        p *= 3
    return val


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    m = max(la, lb)
    return poly_trim([((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(m)])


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
    assert b, "Division by zero poly"
    da = len(a) - 1
    db = len(b) - 1
    if da < db:
        return (), a
    r = list(a)
    inv_lc = 1 if b[db] % 3 == 1 else 2
    q = [0] * (da - db + 1)
    for k in range(da - db, -1, -1):
        rc = r[k + db] % 3
        if rc != 0:
            c = (rc * inv_lc) % 3
            q[k] = c
            for j in range(db + 1):
                if b[j]:
                    r[k + j] = (r[k + j] - c * b[j]) % 3
    return poly_trim(q), poly_trim(r[:db])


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


def poly_gcd(a: Poly, b: Poly) -> Poly:
    while b:
        a, b = b, poly_mod(a, b)
    if a:
        inv_lc = 1 if a[-1] % 3 == 1 else 2
        a = tuple((c * inv_lc) % 3 for c in a)
    return a


def poly_to_str(f: Poly) -> str:
    if not f:
        return "0"
    terms = []
    for k in range(len(f) - 1, -1, -1):
        c = f[k]
        if c == 0:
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


def bump_sharp(x: float) -> float:
    return 1.0 if 1.0 <= x < 2.0 else 0.0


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
    """Unified C99 + OpenMP engine for F_3[T] (n <= 12) and integer Z (N <= 2,000,000)."""

    def __init__(self, max_n_f3: int = 12, max_n_z: int = 2_000_000) -> None:
        lib = compile_c_engine()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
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
        lib.eval_chi_single_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp,
        ]
        lib.build_bilinear_2mn_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]
        lib.compute_c_and_dv_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]
        lib.build_shell_kernel_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_ip, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp,
        ]
        lib.stratify_c_pairs_c.argtypes = [
            ctypes.c_int, c_dp,
            c_dp, c_dp, c_ip, c_dp, c_dp, c_ip, c_dp, c_dp, c_ip,
        ]
        lib.fill_and_sum_f3_cls_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_dp, c_ip, c_dp,
        ]
        lib.verify_f3_cls_err_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp,
        ]
        lib.verify_f3_cls_err_c.restype = ctypes.c_double
        lib.analyze_q_decomposition_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip, c_ip, c_i8p, c_ip, c_dp, c_dp, c_dp,
        ]
        lib.analyze_q_bruteforce_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_ip, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp,
        ]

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
        lib.run_ipf_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, ctypes.c_int, c_dp]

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
        lib.dft_minor_only_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_u8p, c_dp, c_dp, c_dp,
        ]
        lib.build_mu2_antishift_c.argtypes = [ctypes.c_int, c_i8p, c_dp]
        lib.build_mu2_antishift_c.restype = ctypes.c_double
        lib.build_ramanujan_kernel_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_dp]
        lib.build_z_goldbach_mat_c.argtypes = [ctypes.c_int, ctypes.c_int64, c_dp, c_dp, c_dp]
        lib.build_z_mult_mat_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.analytic_qve_mat_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp]
        lib.analytic_qve_mat_c.restype = ctypes.c_double
        lib.compute_rmt_edge_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_uint64, ctypes.c_int]
        lib.compute_rmt_edge_c.restype = ctypes.c_double
        lib.build_stealth_minor_spike_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_u8p, ctypes.c_double, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp,
        ]

        self.lib = lib
        self.max_n_f3 = max_n_f3
        self.max_n_z = max_n_z
        self.pow3 = [3 ** i for i in range(max_n_f3 + 4)]

        # Build F_3[T] sieve
        lim_f3 = 2 * self.pow3[max_n_f3]
        self.lam_f3 = (ctypes.c_int * lim_f3)()
        self.mu_f3 = (ctypes.c_int8 * lim_f3)()
        self.is_irred_f3 = (ctypes.c_int8 * lim_f3)()
        self.lam_pp_f3 = (ctypes.c_int * lim_f3)()
        lib.build_f3_sieve(max_n_f3, self.lam_f3, self.mu_f3, self.is_irred_f3, self.lam_pp_f3)

        # Build Z sieve
        self.is_prime_z = (ctypes.c_int8 * (max_n_z + 1))()
        self.mu_z = (ctypes.c_int8 * (max_n_z + 1))()
        self.lam_z = (ctypes.c_double * (max_n_z + 1))()
        lib.build_z_sieve_c(max_n_z, self.is_prime_z, self.mu_z, self.lam_z)

        self._farey_cache: dict[int, dict[str, Any]] = {}
        self._char_table_cache: dict[int, dict[str, Any]] = {}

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

    def vec_2mn_lam(self, n: int) -> list[int]:
        M = self.pow3[n]
        return [int(self.lam_f3[self.two_mn_idx(n, x)]) for x in range(M)]

    def vec_2mn_mu(self, n: int) -> list[int]:
        M = self.pow3[n]
        return [int(self.mu_f3[self.two_mn_idx(n, x)]) for x in range(M)]

    def fft3_c(self, real_vals: list[float], n: int, sign: int = 1, imag_vals: list[float] | None = None) -> tuple[Any, Any]:
        M = self.pow3[n]
        re = (ctypes.c_double * M)(*real_vals)
        im = (ctypes.c_double * M)() if imag_vals is None else (ctypes.c_double * M)(*imag_vals)
        self.lib.fft3_ld(re, im, None, None, n, sign)
        return re, im

    def conv_same_deg_fft(self, f_vals: list[float], g_vals: list[float], n: int) -> tuple[list[float], Any, Any]:
        M = self.pow3[n]
        fc = (ctypes.c_double * M)(*f_vals)
        same_fg = 1 if (f_vals is g_vals) else 0
        gc = fc if same_fg else (ctypes.c_double * M)(*g_vals)
        out_conv = (ctypes.c_double * M)()
        out_conv_lo = (ctypes.c_double * M)()
        fr = (ctypes.c_double * M)()
        fr_lo = (ctypes.c_double * M)()
        fi = (ctypes.c_double * M)()
        fi_lo = (ctypes.c_double * M)()
        self.lib.conv_fft_ld(n, fc, gc, same_fg, out_conv, out_conv_lo, fr, fr_lo, fi, fi_lo)
        return list(out_conv), (fr, fr_lo), (fi, fi_lo)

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

    def build_shell_kernel(self, n: int, f_re_pair: Any, f_im_pair: Any, h_idx: int, allowed_dq: set[int]) -> list[float]:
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
        return list(out_w)

    def build_f_ii_matrix(self, n: int, d_u: int, d_v: int, w_phys: list[float]) -> Any:
        M = self.pow3[n]
        nu, nv = self.pow3[d_u], self.pow3[d_v]
        w_c = (ctypes.c_double * M)(*w_phys)
        f_mat = (ctypes.c_double * (nu * nv))()
        self.lib.build_f_ii_matrix_c(n, d_u, d_v, w_c, f_mat)
        return f_mat

    def build_f_all_primal(self, n: int, d_u: int, d_v: int, h_low: int, f_2mn: list[float]) -> Any:
        M = self.pow3[n]
        nu, nv = self.pow3[d_u], self.pow3[d_v]
        fc = (ctypes.c_double * M)(*f_2mn)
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
        tr2, tr4, dboth, du_val, dv_val, dtot, offd, eig_res, exp64_1bdd = [float(metrics[i]) for i in range(9)]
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
            "diag_tot": dtot, "off_diag": offd,
            "u_top": u_top, "v_top": v_top, "u1": u1, "v1": v1,
            "exp64_1bdd": exp64_1bdd,
        }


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
# Part 0: Exact Ground-Truth Checks (Track A F_3[T] & Track B Z)
# ---------------------------------------------------------------------------

def run_part0_verification(eng: DualEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact Ground-Truth Verification: Track A (F_3[T] n=8..12) & Track B (Z N<=2,000,000)")
    print("=" * 124)

    # 0A: Track A (F_3[T]) exp69 reproduction & exact v-sum identity Tr_4 = sum |C(u1, u2)|^2
    exp69_ref = {
        8:  (1.0634, 1.1182, +0.0352),
        9:  (1.0288, 1.0623, -0.0016),
        10: (1.0543, 1.0964, -0.0010),
        11: (1.1019, 1.1051, +0.0033),
        12: (1.1067, 1.1102, +0.0045),
    }

    print("\n  [0A] Track A (F_3[T] F_II_minor (> n/3), n = 8..12): exp69 Reproduction & Tr_4 == sum |C(u1,u2)|^2 Check:")
    print(
        f"    {'n':>2s} {'(du,dv)':>7s} | {'op/MP':>7s} {'exp69':>7s} {'Tr4/MP':>7s} {'exp69':>7s} {'Off/Diag':>9s} {'exp69':>8s} | "
        f"{'max|F_sub|':>10s} {'Tr4-sum|C|^2':>13s} {'Off-sum(C2-Dv)':>14s}"
    )
    print("    " + "-" * 114)

    track_a_ops: dict[int, dict[str, Any]] = {}
    max_a_repro_diff = 0.0
    max_a_sub_err = 0.0
    max_c_id_err = 0.0

    for n in range(8, 13):
        M = eng.pow3[n]
        m_far = n // 2
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        lam_f = [float(x) for x in eng.vec_2mn_lam(n)]
        _, lre, lim = eng.conv_same_deg_fft(lam_f, lam_f, n)
        h_targ = pick_generic_irred_targets(eng, n, 12)[6]["h_idx"]
        d_maj = n // 3

        w_maj = eng.build_shell_kernel(n, lre, lim, h_targ, set(range(d_maj + 1)))
        w_min = eng.build_shell_kernel(n, lre, lim, h_targ, set(range(d_maj + 1, m_far + 1)))
        f_all_mat = eng.build_f_all_primal(n, d_u, d_v, h_targ, lam_f)
        m_maj_mat = eng.build_f_ii_matrix(n, d_u, d_v, w_maj)
        f_min_mat = eng.build_f_ii_matrix(n, d_u, d_v, w_min)

        sub_err = max(abs(f_min_mat[k] - (f_all_mat[k] - m_maj_mat[k])) for k in range(nu * nv))
        max_a_sub_err = max(max_a_sub_err, sub_err)
        assert sub_err < 1e-11, (n, sub_err)

        st = eng.analyze_mat(nu, nv, f_min_mat, k_top=6)
        C_mat = (ctypes.c_double * (nu * nu))()
        Dv_mat = (ctypes.c_double * (nu * nu))()
        eng.lib.compute_c_and_dv_c(nu, nv, f_min_mat, C_mat, Dv_mat)

        sum_c2 = sum(C_mat[k] * C_mat[k] for k in range(nu * nu))
        sum_off_c2_dv = 0.0
        for u1 in range(nu):
            for u2 in range(nu):
                if u1 != u2:
                    idx = u1 * nu + u2
                    sum_off_c2_dv += C_mat[idx] * C_mat[idx] - Dv_mat[idx]

        err_tr4_c = abs(sum_c2 - st["tr4"]) / max(1.0, st["tr4"])
        err_off_c = abs(sum_off_c2_dv - st["off_diag"]) / max(1.0, st["tr4"])
        max_c_id_err = max(max_c_id_err, err_tr4_c, err_off_c)
        assert err_tr4_c < 1e-12 and err_off_c < 1e-12, (n, err_tr4_c, err_off_c)

        off_diag_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
        r_op, r_tr4, r_od = exp69_ref[n]
        diff = max(abs(st["op_mp"] - r_op), abs(st["tr4_mp"] - r_tr4), abs(off_diag_rat - r_od))
        max_a_repro_diff = max(max_a_repro_diff, diff)
        assert diff < 1e-4, (n, st["op_mp"], r_op, st["tr4_mp"], r_tr4, off_diag_rat, r_od)

        track_a_ops[n] = {
            "n": n, "d_u": d_u, "d_v": d_v, "nu": nu, "nv": nv, "h_targ": h_targ,
            "lam_f": lam_f, "lre": lre, "lim": lim, "f_min": f_min_mat,
            "st": st, "C_mat": C_mat, "Dv_mat": Dv_mat,
        }
        print(
            f"    {n:2d} ({d_u},{d_v})   | {st['op_mp']:7.4f} {r_op:7.4f} {st['tr4_mp']:7.4f} {r_tr4:7.4f} "
            f"{off_diag_rat:+9.4f} {r_od:+8.4f} | {sub_err:10.2e} {err_tr4_c:13.2e} {err_off_c:14.2e}"
        )

    # 0B: Track B (Z) Sieves, Major-Arc DFT Plancherel & Disjointness, Circle-Method Identity, & Ramanujan Kernel
    spf_mism = eng.lib.verify_linear_spf_sieve_c(eng.max_n_z, eng.is_prime_z, eng.mu_z, eng.lam_z)
    assert spf_mism == 0, f"Z SPF sieve mismatch = {spf_mism}"

    py_chk = 100_000
    py_ip, py_mu, py_lam = python_ref_sieve_z(py_chk)
    py_mism = sum(
        1 for i in range(py_chk + 1)
        if int(eng.is_prime_z[i]) != py_ip[i] or int(eng.mu_z[i]) != py_mu[i] or abs(float(eng.lam_z[i]) - py_lam[i]) > 1e-12
    )
    assert py_mism == 0, f"Python Z sieve mismatch = {py_mism}"

    max_lam_dir_err = ctypes.c_double(0.0)
    dir_mism = eng.lib.verify_dirichlet_identities_c(py_chk, eng.mu_z, eng.lam_z, ctypes.byref(max_lam_dir_err))
    assert dir_mism == 0, f"Dirichlet identity mismatch = {dir_mism}"

    print(
        f"\n  [0B] Track B (Z) Sieve Verified up to N={eng.max_n_z:,}: C-vs-Linear-SPF (0 mism) | "
        f"Python ref (0..{py_chk:,}, 0 mism) | Dirichlet sum_mu & sum_Lam (0 mism, max err={max_lam_dir_err.value:.2e})."
    )
    print(
        f"       Exact Integer Circle-Method Identity F_all^Z(u,v) == M_major^Z(u,v) + F_II_minor^Z(u,v) & Plancherel (U=128,256,512):"
    )
    print(
        f"    {'U':>4s} {'N':>8s} {'L_DFT':>8s} {'Q0':>4s} {'B0':>4s} {'Ovlp':>4s} {'Maj%':>6s} | "
        f"{'PlanchErr':>10s} {'MaxIm':>9s} {'MaxSubErr':>10s} {'Corr(DFT,Ram)':>13s}"
    )
    print("    " + "-" * 96)

    z_targets: dict[int, dict[str, int]] = {}
    max_z_sub_err = 0.0
    max_z_planch_err = 0.0
    z_sub_checks = 0

    for U in (128, 256, 512):
        center = int(round(2.5 * U * U))
        if center % 2 != 0:
            center += 1
        p0 = center // 2
        while p0 > 5 and not (eng.is_prime_z[p0] and p0 % 3 != 0 and p0 % 5 != 0):
            p0 -= 1
        N_2p0 = 2 * p0
        N_6div = 6 * int(round(2.5 * U * U / 6.0))
        if N_6div == N_2p0:
            N_6div += 6
        N_full = 2 * int(round(2.1 * U * U))
        if N_full <= 4 * U * U:
            N_full = 4 * U * U + 64
        z_targets[U] = {"N_2P0": N_2p0, "N_6div": N_6div, "N_full": N_full}

        for N_val in (N_2p0, N_6div):
            L = 1
            while L < 2 * N_val:
                L <<= 1
            f_lam = (ctypes.c_double * N_val)(*[float(eng.lam_z[y]) for y in range(N_val)])
            w_flat = (ctypes.c_double * U)(*([1.0] * U))
            F_all = (ctypes.c_double * (U * U))()
            eng.lib.build_z_goldbach_mat_c(U, N_val, f_lam, w_flat, F_all)

            for Q0 in (int(N_val ** 0.25), int(N_val ** (1.0 / 3.0))):
                B0 = float(Q0)
                is_maj = (ctypes.c_uint8 * L)()
                ovlp = eng.lib.build_major_mask_c(L, N_val, Q0, B0, is_maj)
                assert ovlp == 0, f"Major arc overlap at U={U}, N={N_val}, Q0={Q0}: {ovlp}"

                # Brute-force check major mask on U=128
                if U == 128 and N_val == N_2p0:
                    q_list = [q for q in range(1, Q0 + 1)]
                    bf_mism = 0
                    for k in range(0, L, 7):
                        al = k / float(L)
                        hit = 0
                        for q in q_list:
                            rad = B0 / (q * N_val)
                            a = round(al * q)
                            if math.gcd(a % q, q) == 1 and abs(al - a / float(q)) <= rad + 1e-12:
                                hit = 1
                                break
                        if hit != int(is_maj[k]):
                            bf_mism += 1
                    assert bf_mism == 0, f"Brute-force major mask mismatch = {bf_mism}"

                m_maj = (ctypes.c_double * N_val)()
                f_min = (ctypes.c_double * N_val)()
                pl_err = ctypes.c_double(0.0)
                mx_im = ctypes.c_double(0.0)
                eng.lib.dft_major_minor_split_c(L, N_val, f_lam, is_maj, m_maj, f_min, ctypes.byref(pl_err), ctypes.byref(mx_im))
                assert pl_err.value < 1e-12 and mx_im.value < 1e-10, (U, N_val, Q0, pl_err.value, mx_im.value)
                max_z_planch_err = max(max_z_planch_err, pl_err.value)

                M_mat = (ctypes.c_double * (U * U))()
                F_min_mat = (ctypes.c_double * (U * U))()
                eng.lib.build_z_goldbach_mat_c(U, N_val, m_maj, w_flat, M_mat)
                eng.lib.build_z_goldbach_mat_c(U, N_val, f_min, w_flat, F_min_mat)

                sub_e = max(abs(F_all[k] - (M_mat[k] + F_min_mat[k])) for k in range(U * U))
                z_sub_checks += U * U
                max_z_sub_err = max(max_z_sub_err, sub_e)
                assert sub_e < 1e-12, (U, N_val, Q0, sub_e)

                # Compare DFT major arc vs truncated Ramanujan singular-series kernel on interior [N//10, 9N//10]
                m_ram = (ctypes.c_double * N_val)()
                eng.lib.build_ramanujan_kernel_c(N_val, Q0, eng.mu_z, m_ram)
                lo_i, hi_i = N_val // 10, (9 * N_val) // 10
                num_c = sum(m_maj[y] * m_ram[y] for y in range(lo_i, hi_i))
                d1_c = math.sqrt(sum(m_maj[y] ** 2 for y in range(lo_i, hi_i)))
                d2_c = math.sqrt(sum(m_ram[y] ** 2 for y in range(lo_i, hi_i)))
                corr_dr = num_c / max(1e-12, d1_c * d2_c)
                maj_pct = 100.0 * sum(is_maj) / float(L)
                if N_val == N_2p0:
                    print(
                        f"    {U:4d} {N_val:8,d} {L:8,d} {Q0:4d} {int(B0):4d} {ovlp:4d} {maj_pct:6.2f} | "
                        f"{pl_err.value:10.2e} {mx_im.value:9.2e} {sub_e:10.2e} {corr_dr:13.4f}"
                    )

    # Verify analytic_qve_mat_c on constant matrix matches MP_hom = 2*sqrt(Tr2/U)
    u_test = 64
    c_mat = (ctypes.c_double * (u_test * u_test))(*([1.0] * (u_test * u_test)))
    qve_const = eng.lib.analytic_qve_mat_c(u_test, u_test, c_mat)
    mp_const = 2.0 * math.sqrt(float(u_test * u_test) / float(u_test))
    qve_err = abs(qve_const - mp_const) / mp_const
    assert qve_err < 1e-5, (qve_const, mp_const, qve_err)

    print(
        f"\n  Part 0 PASS: Track A max repro diff={max_a_repro_diff:.2e}, max sub err={max_a_sub_err:.2e}, "
        f"max Tr4/Off-C err={max_c_id_err:.2e} | Track B {z_sub_checks:,} entrywise Circle-Method checks "
        f"(max sub={max_z_sub_err:.2e}, Plancherel={max_z_planch_err:.2e}, QVE const err={qve_err:.2e}; 0 mismatches) "
        f"in {time.perf_counter() - t0:.2f}s.\n"
    )
    return {
        "track_a_ops": track_a_ops,
        "z_targets": z_targets,
        "max_a_repro_diff": max_a_repro_diff,
        "max_a_sub_err": max_a_sub_err,
        "max_c_id_err": max_c_id_err,
        "max_z_sub_err": max_z_sub_err,
        "max_z_planch_err": max_z_planch_err,
    }


# ---------------------------------------------------------------------------
# Part A: Track A -- Analytic Dissection of OffDiag < 3^{2n} (n = 8..12)
# ---------------------------------------------------------------------------

def run_part_a_track_a_dissection(eng: DualEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART A] Track A (F_3[T]): Analytic Dissection of F_II_minor (> n/3) OffDiag via C(u1, u2) & Dual (Q1, Q2) Farey-Delta")
    print("=" * 124)

    ops = p0["track_a_ops"]

    # [A1] Inner v-Correlation C(u1, u2) global scaling & stratification
    print("\n  [A1a] Inner v-Sum Correlation C(u1, u2) = sum_v F_minor(u1, v) F_minor(u2, v) (u1 != u2, n = 8..12):")
    print(
        f"    {'n':>2s} {'nu':>4s} {'nv':>4s} | {'max|C|/3^(n/4)':>14s} {'RMS(C)/3^(n/4)':>14s} {'RMS(C)/sqrt(nv)':>15s} | "
        f"{'sum|C|/3^(3n/4)':>15s} {'sum|C|/3^(5n/4)':>15s} {'sumC2/3^(3n/2)':>14s} | {'Off/Diag':>9s}"
    )
    print("    " + "-" * 124)

    a1_stats: dict[int, dict[str, Any]] = {}
    for n in range(8, 13):
        rec = ops[n]
        nu, nv = rec["nu"], rec["nv"]
        C_mat, Dv_mat = rec["C_mat"], rec["Dv_mat"]
        st = rec["st"]
        s_n4 = 3.0 ** (n / 4.0)
        s_3n4 = 3.0 ** (3.0 * n / 4.0)
        s_5n4 = 3.0 ** (5.0 * n / 4.0)
        s_3n2 = 3.0 ** (1.5 * n)

        max_c = 0.0
        sum_abs_c = 0.0
        sum_c2_off = 0.0
        sum_dv_off = 0.0
        n_pairs = nu * (nu - 1)
        for u1 in range(nu):
            for u2 in range(nu):
                if u1 != u2:
                    idx = u1 * nu + u2
                    cv = C_mat[idx]
                    ac = abs(cv)
                    if ac > max_c:
                        max_c = ac
                    sum_abs_c += ac
                    sum_c2_off += cv * cv
                    sum_dv_off += Dv_mat[idx]
        rms_c = math.sqrt(sum_c2_off / float(n_pairs))
        off_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
        a1_stats[n] = {
            "max_c": max_c, "max_c_n4": max_c / s_n4,
            "rms_c": rms_c, "rms_c_n4": rms_c / s_n4, "rms_c_snv": rms_c / math.sqrt(nv),
            "sum_abs_3n4": sum_abs_c / s_3n4, "sum_abs_5n4": sum_abs_c / s_5n4,
            "sum_c2_off": sum_c2_off, "sum_dv_off": sum_dv_off,
            "sum_c2_3n2": sum_c2_off / s_3n2, "off_rat": off_rat,
        }
        print(
            f"    {n:2d} {nu:4d} {nv:4d} | {max_c/s_n4:14.4f} {rms_c/s_n4:14.4f} {rms_c/math.sqrt(nv):15.4f} | "
            f"{sum_abs_c/s_3n4:15.4f} {sum_abs_c/s_5n4:15.4f} {sum_c2_off/s_3n2:14.4f} | {off_rat:+9.4f}"
        )

    # [A1b] Stratification of C(u1, u2) at n = 10, 12 by deg(u1-u2), deg gcd(u1,u2), and (T^3 - T) divisibility
    print("\n  [A1b] Pair Stratification of |C(u1, u2)| / 3^{n/4} at n = 10, 12 (deg(u1-u2), deg gcd(u1,u2), T^3-T):")
    for n in (10, 12):
        rec = ops[n]
        d_u = rec["d_u"]
        C_mat = rec["C_mat"]
        s_n4 = 3.0 ** (n / 4.0)
        d_s2 = (ctypes.c_double * d_u)(); d_m2 = (ctypes.c_double * d_u)(); d_cnt = (ctypes.c_int * d_u)()
        g_s2 = (ctypes.c_double * d_u)(); g_m2 = (ctypes.c_double * d_u)(); g_cnt = (ctypes.c_int * d_u)()
        t_s2 = (ctypes.c_double * 3)();   t_m2 = (ctypes.c_double * 3)();   t_cnt = (ctypes.c_int * 3)()
        eng.lib.stratify_c_pairs_c(d_u, C_mat, d_s2, d_m2, d_cnt, g_s2, g_m2, g_cnt, t_s2, t_m2, t_cnt)

        def fmt_b(s2: float, m2: float, cnt: int) -> str:
            if cnt == 0:
                return "0(n=0)"
            return f"{math.sqrt(s2 / cnt) / s_n4:.3f}/{math.sqrt(m2) / s_n4:.2f}({cnt})"

        diff_s = " ".join(f"d{k}:{fmt_b(d_s2[k], d_m2[k], d_cnt[k])}" for k in range(d_u))
        gcd_s = " ".join(f"g{k}:{fmt_b(g_s2[k], g_m2[k], g_cnt[k])}" for k in range(d_u))
        t_lbls = ("T3T|diff", "T3T_gcd>1_both", "T3T_cop_both")
        t3t_s = " ".join(f"{t_lbls[k]}:{fmt_b(t_s2[k], t_m2[k], t_cnt[k])}" for k in range(3))
        print(f"    n={n:2d} deg(u1-u2) [rms/max/cnt / 3^(n/4)]: {diff_s}")
        print(f"    n={n:2d} deg gcd    [rms/max/cnt / 3^(n/4)]: {gcd_s}")
        print(f"    n={n:2d} T^3-T      [rms/max/cnt / 3^(n/4)]: {t3t_s}")

    # [A2a] Exact Dual (Q1, Q2) Farey-Delta Congruence Selector Verification at n = 8, 9
    print("\n  [A2a] Exact Dual (Q1, Q2) Farey-Delta Congruence Selector Verification (n = 8, 9):")
    for n in (8, 9):
        rec = ops[n]
        M = eng.pow3[n]
        far = eng.get_farey(n)
        d_u, d_v = rec["d_u"], rec["d_v"]
        nu, nv = rec["nu"], rec["nv"]
        m_far = far["m_far"]
        d_maj = n // 3
        minor_alphas = [idx for idx in range(M) if far["deg_q"][idx] > d_maj]
        # Verify inner v-sum for 6 sample (u1, u2) pairs against exact polynomial congruence on beta=0 centers
        test_pairs = [(0, 1), (0, 3), (1, 2), (1, nu - 1), (3, 9), (nu // 3, nu // 3 + 1)]
        v_polys = [int_to_poly(nv + vi) for vi in range(nv)]
        n_checked = 0
        n_surv_by_b = [0, 0, 0]
        n_tot_by_b = [0, 0, 0]
        max_sel_err = 0.0

        # Precompute 2*(u*v)_low for test u's
        test_u_set = sorted({u for p in test_pairs for u in p})
        uv_2low: dict[int, list[int]] = {}
        for ui in test_u_set:
            up = int_to_poly(nu + ui)
            arr = []
            for vp in v_polys:
                pr = poly_mul(up, vp)
                low = tuple((2 * pr[k]) % 3 for k in range(n))
                arr.append(poly_to_int(low))
            uv_2low[ui] = arr

        # Select complete Q-buckets (3 small minor-arc Qs) + uniform sample so Q1=Q2, gcd>1, and coprime all have full A-orbits
        q_pick = sorted({far["q_idx"][a] for a in minor_alphas})[:4]
        q_pick_set = set(q_pick)
        sub_alphas = [a for a in minor_alphas if far["q_idx"][a] in q_pick_set]
        if len(sub_alphas) > 120:
            sub_alphas = sub_alphas[:120]
        u1, u2 = test_pairs[2]  # generic (1, 2): T^4+1 vs T^4+2
        p_u1 = int_to_poly(nu + u1)
        p_u2 = int_to_poly(nu + u2)

        arr2_cache = [
            (far["q_idx"][a2], int_to_poly(far["q_idx"][a2]), int_to_poly(far["a_idx"][a2]), far["beta_idx"][a2],
             [dot_mod3_int(a2, uv_2low[u2][vi], n) for vi in range(nv)])
            for a2 in sub_alphas
        ]
        for a1 in sub_alphas:
            q1 = far["q_idx"][a1]
            Q1 = int_to_poly(q1)
            A1 = int_to_poly(far["a_idx"][a1])
            b1 = far["beta_idx"][a1]
            arr1 = [dot_mod3_int(a1, uv_2low[u1][vi], n) for vi in range(nv)]
            for q2, Q2, A2, b2, d2_arr in arr2_cache:
                v_sum = 0j
                for vi in range(nv):
                    v_sum += psi_int((arr1[vi] - d2_arr[vi]) % 3)

                b_id = 0 if q1 == q2 else (1 if len(poly_gcd(Q1, Q2)) > 1 else 2)
                n_tot_by_b[b_id] += 1
                is_zero_or_nv = abs(abs(v_sum) - nv) < 1e-9 or abs(v_sum) < 1e-9
                assert is_zero_or_nv, (n, a1, a2, v_sum)
                if abs(v_sum) > 1.0:
                    n_surv_by_b[b_id] += 1

                # For exact Farey centers (b1 == 0 and b2 == 0), verify sharp polynomial Delta condition:
                # deg((A1 * u1 * Q2 - A2 * u2 * Q1) mod (Q1 * Q2)) < deg(Q1 * Q2) - d_v
                if b1 == 0 and b2 == 0:
                    Q12 = poly_mul(Q1, Q2)
                    t1 = poly_mul(poly_mul(A1, p_u1), Q2)
                    t2 = poly_mul(poly_mul(A2, p_u2), Q1)
                    diff_t = poly_add(t1, tuple((2 * c) % 3 for c in t2))
                    rem = poly_mod(diff_t, Q12)
                    deg_rem = len(rem) - 1
                    pred_hit = 1 if (deg_rem < (len(Q12) - 1) - d_v) else 0
                    actual_hit = 1 if abs(v_sum) > 1.0 else 0
                    max_sel_err = max(max_sel_err, float(abs(pred_hit - actual_hit)))
                    assert pred_hit == actual_hit, (n, a1, a2, deg_rem, len(Q12) - 1 - d_v, v_sum)
                    n_checked += 1

        # Verify survival statistics across the entire minor-arc sample
        rates = [100.0 * n_surv_by_b[b] / max(1, n_tot_by_b[b]) for b in range(3)]
        print(
            f"    n={n:2d}: {n_checked:,} beta=0 center Delta checks (err={max_sel_err:.1e}, 0 mismatches) | "
            f"Selector hit rate: Q1=Q2 {rates[0]:.2f}%, gcd>1 {rates[1]:.2f}%, coprime {rates[2]:.2f}% (3^-dv={100.0/nv:.2f}%)"
        )

    # [A2b] Exact Dual (Q1, Q2) Attribution of C(u1, u2) and OffDiag(Tr_4) across n = 8..12
    print("\n  [A2b] Exact Dual (Q1, Q2) Attribution of C(u1, u2) & OffDiag(Tr_4) Across n = 8..12:")
    print(
        f"    {'n':>2s} {'BF_err':>8s} {'C_sumErr':>8s} | {'RMS(Csame)':>10s} {'RMS(Cgcd)':>10s} {'RMS(Ccop)':>10s} | "
        f"{'Off_same':>11s} {'Off_gcd>1':>11s} {'Off_cop':>11s} | {'Off_tot':>11s}"
    )
    print("    " + "-" * 116)

    a2_records: dict[int, dict[str, Any]] = {}
    for n in range(8, 13):
        rec = ops[n]
        nu, nv = rec["nu"], rec["nv"]
        d_u, d_v = rec["d_u"], rec["d_v"]
        d_maj = n // 3
        far = eng.get_farey(n)

        uv_2low = (ctypes.c_int * (nu * nv))()
        eng.lib.build_uv_two_low_table_c(n, d_u, d_v, uv_2low)

        C_same = (ctypes.c_double * (nu * nu))()
        C_gcd_all = (ctypes.c_double * (nu * nu))()
        S_dv = (ctypes.c_double * 3)()

        lre_h, lre_l = rec["lre"]
        lim_h, lim_l = rec["lim"]
        eng.lib.analyze_q_decomposition_c(
            n, d_u, d_v, d_maj, rec["h_targ"], rec["f_min"], rec["C_mat"],
            lre_h, lre_l, lim_h, lim_l, far["deg_q"], far["q_idx"], eng.mu_f3, uv_2low,
            C_same, C_gcd_all, S_dv,
        )

        C_tot = rec["C_mat"]
        S_dv_same, S_dv_gcd_all, S_dv_tot = float(S_dv[0]), float(S_dv[1]), float(S_dv[2])
        S_dv_gcd_ne = S_dv_gcd_all - S_dv_same
        S_dv_cop = S_dv_tot - S_dv_gcd_all

        # Cross-check against exact brute-force (Q1, Q2) pairwise loop at n = 8, 9!
        bf_err_s = "N/A"
        if n <= 9:
            bf_same = (ctypes.c_double * (nu * nu))()
            bf_gcd_ne = (ctypes.c_double * (nu * nu))()
            bf_cop = (ctypes.c_double * (nu * nu))()
            bf_sd3 = (ctypes.c_double * 3)()
            eng.lib.analyze_q_bruteforce_c(
                n, d_u, d_v, d_maj, rec["h_targ"], rec["f_min"],
                lre_h, lre_l, lim_h, lim_l, far["deg_q"], far["q_idx"], uv_2low,
                bf_same, bf_gcd_ne, bf_cop, bf_sd3,
            )
            e1 = max(abs(C_same[k] - bf_same[k]) for k in range(nu * nu))
            e2 = max(abs((C_gcd_all[k] - C_same[k]) - bf_gcd_ne[k]) for k in range(nu * nu))
            e3 = max(abs((C_tot[k] - C_gcd_all[k]) - bf_cop[k]) for k in range(nu * nu))
            e4 = abs(S_dv_same - bf_sd3[0]) / max(1.0, abs(S_dv_tot))
            e5 = abs(S_dv_gcd_ne - bf_sd3[1]) / max(1.0, abs(S_dv_tot))
            e6 = abs(S_dv_cop - bf_sd3[2]) / max(1.0, abs(S_dv_tot))
            bf_err = max(e1, e2, e3, e4, e5, e6)
            assert bf_err < 1e-9, (n, e1, e2, e3, e4, e5, e6)
            bf_err_s = f"{bf_err:8.2e}"

        n_pairs = nu * (nu - 1)
        sum_cs2 = sum_cg2 = sum_cc2 = 0.0
        off_same = off_gcd_ne = off_cop = 0.0
        for u1 in range(nu):
            for u2 in range(nu):
                if u1 == u2:
                    continue
                idx = u1 * nu + u2
                ct = C_tot[idx]
                cs = C_same[idx]
                cg = C_gcd_all[idx] - cs
                cc = ct - C_gcd_all[idx]
                sum_cs2 += cs * cs
                sum_cg2 += cg * cg
                sum_cc2 += cc * cc
                off_same += ct * cs
                off_gcd_ne += ct * cg
                off_cop += ct * cc
        off_same -= S_dv_same
        off_gcd_ne -= S_dv_gcd_ne
        off_cop -= S_dv_cop

        off_tot_true = rec["st"]["off_diag"]
        c_sum_err = abs((off_same + off_gcd_ne + off_cop) - off_tot_true) / max(1.0, rec["st"]["tr4"])
        assert c_sum_err < 1e-10, (n, c_sum_err)

        rms_cs = math.sqrt(sum_cs2 / n_pairs)
        rms_cg = math.sqrt(sum_cg2 / n_pairs)
        rms_cc = math.sqrt(sum_cc2 / n_pairs)
        a2_records[n] = {
            "rms_cs": rms_cs, "rms_cg": rms_cg, "rms_cc": rms_cc,
            "off_same": off_same, "off_gcd_ne": off_gcd_ne, "off_cop": off_cop,
            "off_tot": off_tot_true,
            "sum_cs2": sum_cs2, "sum_cg2": sum_cg2, "sum_cc2": sum_cc2,
        }
        print(
            f"    {n:2d} {bf_err_s:>8s} {c_sum_err:8.2e} | {rms_cs:10.4f} {rms_cg:10.4f} {rms_cc:10.4f} | "
            f"{off_same:+11.3e} {off_gcd_ne:+11.3e} {off_cop:+11.3e} | {off_tot_true:+11.3e}"
        )

    # [A2c] Weil / Katz Upper-Bound Gap & Track A Exact Fraction Ledger against 2n
    print("\n  [A2c] Track A Analytic Weil / Katz Upper-Bound Gap vs Break-Even 2n (Tr_4 < 3^{2n}):")
    s_12 = a1_stats[12]
    o_12 = ops[12]["st"]
    a2_12 = a2_records[12]
    l3_maxc = math.log(s_12["max_c"], 3) / 12.0
    l3_rmsc = math.log(s_12["rms_c"], 3) / 12.0
    l3_off = math.log(abs(o_12["off_diag"]), 3) / 12.0
    l3_diag = math.log(o_12["diag_tot"], 3) / 12.0
    tr4_ledger = [
        ("Diag(Tr_4) = sum C(u,u)^2 + sum Dv", Fraction(3, 2), Fraction(1, 2),
         f"PROVED ~3^{{1.5n}} (n=12 emp={l3_diag:.4f}n; Diag%={100*o_12['diag_tot']/o_12['tr4']:.2f}%)"),
        ("If only Weil 1-sum C(u1,u2) <= 3^{n/2}", Fraction(2, 1), Fraction(0, 1),
         "WALL AT BREAK-EVEN (sum |C|^2 = 3^{2n}; 0 margin)"),
        ("If pair-avg |C| <= 3^{3n/8} (intermediate)", Fraction(7, 4), Fraction(1, 4),
         "SUFFICIENT FOR CLOSURE (3^{1.75n} << 3^{2n}; 0.25n margin)"),
        ("Observed F_II_minor |C(u1,u2)| ~ 3^{n/4}", Fraction(3, 2), Fraction(1, 2),
         f"EMPIRICAL (n=12 RMS(C)=3^{{{l3_rmsc:.4f}n}}, max|C|=3^{{{l3_maxc:.4f}n}})"),
        ("Observed |OffDiag(Tr_4)| (C^2 - Dv cancel)", Fraction(3, 2), Fraction(1, 2),
         f"EMPIRICAL (n=12 |Off|=3^{{{l3_off:.4f}n}}, Off/Diag={o_12['off_diag']/o_12['diag_tot']:+.4f})"),
    ]
    print(f"    {'Mechanism / Bound (on Tr_4 exponent in n)':44s} | {'Exp(n)':>7s} {'Margin(2-E)':>11s} | {'Status'}")
    print("    " + "-" * 116)
    for nm, exp_f, marg_f, status in tr4_ledger:
        assert exp_f + marg_f == Fraction(2)
        print(f"    {nm:44s} | {str(exp_f):>7s} {str(marg_f):>11s} | {status}")

    print(f"\n  Part A completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"a1_stats": a1_stats, "a2_records": a2_records, "tr4_ledger": tr4_ledger}


# ---------------------------------------------------------------------------
# Part B: Track B -- Direct Z Transfer to Integer Binary Goldbach
# ---------------------------------------------------------------------------

def build_z_adversary_suite(eng: DualEngine, U: int) -> dict[str, Any]:
    """
    Build comprehensive Z adversary suite on [U, 2U):
      - TRUE: Lam*Lam, mu*mu
      - (i) ALL primitive chi_q for q <= 30 + Legendre primes up to 47 (both (chi, chi) and (chi, conj(chi)))
      - (ii) Low-t & High-t Archimedean a^{it}: t = 1..50, 150, U^{0.55}, U, 2U
      - (iii) Linear e(theta*u) & Quadratic e(theta*u^2) phases (rational + irrational + scaled)
      - (iv) Coupled Ray-Class chi_q * a^{it} and chi_q * e(theta*u)
    """
    real_items: list[dict[str, Any]] = []
    cpx_items: list[dict[str, Any]] = []

    def add_r(name: str, cat: str, au: list[float], bv: list[float]) -> None:
        real_items.append({"name": name, "cat": cat, "au": au, "bv": bv})

    def add_c(name: str, cat: str, au: list[complex], bv: list[complex]) -> None:
        cpx_items.append({"name": name, "cat": cat, "au": au, "bv": bv})

    # 0. TRUE vectors
    lam_u = [float(eng.lam_z[U + i]) for i in range(U)]
    mu_u = [float(eng.mu_z[U + i]) for i in range(U)]
    add_r("TRUE:Lam*Lam", "TRUE", lam_u, lam_u)
    add_r("TRUE:mu*mu", "TRUE", mu_u, mu_u)
    add_r("Const_1*1", "Const", [1.0] * U, [1.0] * U)

    # (i) Primitive Dirichlet characters q <= 30 + Legendre primes up to 47
    chi_rep: dict[int, list[complex]] = {}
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
            par_v = [1.0 if ((U + i) % 2) else -1.0 for i in range(U)]
            add_r("chi2_parity", "chi_q<=30", par_v, par_v)
            continue
        # Keep representative + quadratic/order-2/order-3/all primitive up to limit to keep suite crisp
        max_keep = len(char_prod) if q <= 13 else 4
        for ci, fn in enumerate(char_prod[:max_keep]):
            vals = [fn(U + i) for i in range(U)]
            if ci == 0:
                chi_rep[q] = vals
            re_v = [z.real for z in vals]
            im_v = [z.imag for z in vals]
            add_c(f"chi{q}_{ci}_prod", "chi_q<=30", [z.conjugate() for z in vals], vals)  # computes sum chi(u)*chi(v)
            add_c(f"chi{q}_{ci}_quot", "chi_q<=30", vals, vals)                           # computes sum conj(chi(u))*chi(v)
            if max(abs(x) for x in im_v) < 1e-12:
                add_r(f"chi{q}_{ci}_re", "chi_q<=30", re_v, re_v)

    for p in (31, 37, 41, 43, 47):
        leg = [0.0 if (U + i) % p == 0 else (1.0 if pow((U + i) % p, (p - 1) // 2, p) == 1 else -1.0) for i in range(U)]
        add_r(f"leg_{p}", "chi_q>30", leg, leg)

    # (ii) Low-t & High-t Archimedean a^{it} (t = 1..50, 150, U^{0.55}, U, 2U)
    t_list = sorted(set([1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 150.0, round(U ** 0.55, 2), round(5.0 * (U ** 0.55), 2), float(U), 2.0 * U]))
    log_u = [math.log(float(U + i)) for i in range(U)]
    ait_cache: dict[float, list[complex]] = {}
    for t in t_list:
        vec = [complex(math.cos(t * lu), math.sin(t * lu)) for lu in log_u]
        ait_cache[t] = vec
        cat = "ait_low" if t <= 50.0 else "ait_hi"
        add_c(f"ait_prod(t={t:.1f})", cat, [z.conjugate() for z in vec], vec)  # sum (uv)^{it} F(u,v)
        add_c(f"ait_quot(t={t:.1f})", cat, vec, vec)                           # sum (u/v)^{it} F(u,v)
        add_r(f"cos_t{t:.1f}", cat, [z.real for z in vec], [z.real for z in vec])
        add_r(f"sin_t{t:.1f}", cat, [z.imag for z in vec], [z.imag for z in vec])
        add_r(f"cs_t{t:.1f}", cat, [z.real for z in vec], [z.imag for z in vec])

    # (iii) Linear e(theta*u) and Quadratic e(theta*u^2) additive phases
    phi_g = 0.5 * (math.sqrt(5.0) - 1.0)
    lin_thetas = [
        ("1/3", 1.0 / 3.0), ("1/5", 1.0 / 5.0), ("1/17", 1.0 / 17.0), ("1/31", 1.0 / 31.0),
        ("1/59", 1.0 / 59.0), ("1/137", 1.0 / 137.0), ("phi", phi_g), ("sqrt2-1", math.sqrt(2.0) - 1.0),
        ("3/U", 3.0 / U), ("13/U", 13.0 / U), ("1/3+1/U", 1.0 / 3.0 + 1.0 / U),
    ]
    for lbl, th in lin_thetas:
        ev = [cmath.exp(2j * math.pi * th * (U + i)) for i in range(U)]
        add_c(f"lin_e({lbl})_pp", "Phase_Lin", [z.conjugate() for z in ev], ev)
        add_c(f"lin_e({lbl})_pm", "Phase_Lin", ev, ev)
        add_c(f"lin_e({lbl})_1", "Phase_Lin", [z.conjugate() for z in ev], [1.0 + 0j] * U)
        add_r(f"lin_cos({lbl})", "Phase_Lin", [z.real for z in ev], [z.real for z in ev])

    quad_thetas = [
        ("1/2U", 0.5 / U), ("1/U", 1.0 / U), ("3/U^2", 3.0 / (U * U)),
        ("15/U^2", 15.0 / (U * U)), ("150/U^2", 150.0 / (U * U)),
        ("1/29", 1.0 / 29.0), ("1/59", 1.0 / 59.0), ("phi", phi_g), ("sqrt2-1", math.sqrt(2.0) - 1.0),
    ]
    for lbl, th in quad_thetas:
        qv = [cmath.exp(2j * math.pi * th * ((U + i) ** 2)) for i in range(U)]
        add_c(f"quad_e({lbl})_pp", "Phase_Quad", [z.conjugate() for z in qv], qv)
        add_c(f"quad_e({lbl})_pm", "Phase_Quad", qv, qv)
        add_r(f"quad_cos({lbl})", "Phase_Quad", [z.real for z in qv], [z.real for z in qv])

    # (iv) Coupled Integer Ray-Class chi_q * a^{it} and chi_q * e(theta*u)
    for q in (3, 5, 7, 13, 29):
        if q not in chi_rep:
            continue
        cq = chi_rep[q]
        for t in (10.0, 50.0, 150.0, float(U)):
            av = ait_cache[t]
            prod_v = [c * a for c, a in zip(cq, av)]
            add_c(f"Ray(chi{q}*t={t:.0f})", "RayClass_Z", [z.conjugate() for z in prod_v], prod_v)
            add_r(f"Ray_re(chi{q}*t={t:.0f})", "RayClass_Z", [z.real for z in prod_v], [z.real for z in prod_v])
        ev_phi = [cmath.exp(2j * math.pi * phi_g * (U + i)) for i in range(U)]
        prod_e = [c * e for c, e in zip(cq, ev_phi)]
        add_c(f"Ray(chi{q}*e_phi)", "RayClass_Z", [z.conjugate() for z in prod_e], prod_e)

    # Pack flat arrays for C99
    nr, nc = len(real_items), len(cpx_items)
    ra_flat = (ctypes.c_double * (nr * U))()
    rb_flat = (ctypes.c_double * (nr * U))()
    for s, it in enumerate(real_items):
        ra_flat[s * U:(s + 1) * U] = it["au"]
        rb_flat[s * U:(s + 1) * U] = it["bv"]

    ca_re = (ctypes.c_double * (nc * U))()
    ca_im = (ctypes.c_double * (nc * U))()
    cb_re = (ctypes.c_double * (nc * U))()
    cb_im = (ctypes.c_double * (nc * U))()
    for s, it in enumerate(cpx_items):
        ca_re[s * U:(s + 1) * U] = [z.real for z in it["au"]]
        ca_im[s * U:(s + 1) * U] = [z.imag for z in it["au"]]
        cb_re[s * U:(s + 1) * U] = [z.real for z in it["bv"]]
        cb_im[s * U:(s + 1) * U] = [z.imag for z in it["bv"]]

    return {
        "U": U, "real_items": real_items, "cpx_items": cpx_items,
        "nr": nr, "nc": nc, "ra_flat": ra_flat, "rb_flat": rb_flat,
        "ca_re": ca_re, "ca_im": ca_im, "cb_re": cb_re, "cb_im": cb_im,
    }


def eval_z_matrix_full_audit(
    eng: DualEngine,
    U: int,
    N_val: int,
    f_mat: Any,
    suite: dict[str, Any],
    compute_rmt: bool = True,
) -> dict[str, Any]:
    st = eng.analyze_mat(U, U, f_mat, k_top=8)
    mp_qve = eng.lib.analytic_qve_mat_c(U, U, f_mat)
    mp_rmt = eng.lib.compute_rmt_edge_c(U, U, f_mat, 0x20261214, 3 if U <= 256 else 1) if compute_rmt else mp_qve

    nr, nc = suite["nr"], suite["nc"]
    r_abs = (ctypes.c_double * nr)()
    r_ray = (ctypes.c_double * nr)()
    c_abs = (ctypes.c_double * nc)()
    c_ray = (ctypes.c_double * nc)()
    eng.lib.eval_bilinear_batches_c(
        U, U, f_mat, nr, suite["ra_flat"], suite["rb_flat"], r_abs, r_ray,
        nc, suite["ca_re"], suite["ca_im"], suite["cb_re"], suite["cb_im"], c_abs, c_ray,
    )

    # Normalize each structured hit by ||a||_inf * ||b||_inf so TRUE:Lam*Lam sits on the exact 1-bounded scale
    cat_max: dict[str, tuple[float, float, str]] = {}
    all_hits: list[tuple[float, float, str, str]] = []
    r_scored: list[tuple[float, int]] = []
    for s, it in enumerate(suite["real_items"]):
        sc = max(1e-12, max(abs(x) for x in it["au"]) * max(abs(x) for x in it["bv"]))
        av_1b = float(r_abs[s]) / sc
        rv = float(r_ray[s])
        r_scored.append((av_1b, s))
        all_hits.append((av_1b, rv, it["name"], it["cat"]))
        prev = cat_max.get(it["cat"])
        if prev is None or av_1b > prev[0]:
            cat_max[it["cat"]] = (av_1b, rv, it["name"])
    c_scored: list[tuple[float, int]] = []
    for s, it in enumerate(suite["cpx_items"]):
        sc = max(1e-12, max(abs(z) for z in it["au"]) * max(abs(z) for z in it["bv"]))
        av_1b = float(c_abs[s]) / sc
        rv = float(c_ray[s])
        c_scored.append((av_1b, s))
        all_hits.append((av_1b, rv, it["name"], it["cat"]))
        prev = cat_max.get(it["cat"])
        if prev is None or av_1b > prev[0]:
            cat_max[it["cat"]] = (av_1b, rv, it["name"])
    all_hits.sort(key=lambda x: x[0], reverse=True)
    r_scored.sort(reverse=True)
    c_scored.sort(reverse=True)
    top_r_ids = [s for _, s in r_scored[:min(24, nr)]]
    top_c_ids = [s for _, s in c_scored[:min(24, nc)]]
    top_nr = len(top_r_ids)
    top_nc = len(top_c_ids)

    top_ra = (ctypes.c_double * (top_nr * U))()
    top_rb = (ctypes.c_double * (top_nr * U))()
    src_ra, src_rb = suite["ra_flat"], suite["rb_flat"]
    for k, s in enumerate(top_r_ids):
        top_ra[k * U : (k + 1) * U] = src_ra[s * U : (s + 1) * U]
        top_rb[k * U : (k + 1) * U] = src_rb[s * U : (s + 1) * U]

    top_car = (ctypes.c_double * (top_nc * U))()
    top_cam = (ctypes.c_double * (top_nc * U))()
    top_cbr = (ctypes.c_double * (top_nc * U))()
    top_cbm = (ctypes.c_double * (top_nc * U))()
    src_car, src_cam = suite["ca_re"], suite["ca_im"]
    src_cbr, src_cbm = suite["cb_re"], suite["cb_im"]
    for k, s in enumerate(top_c_ids):
        top_car[k * U : (k + 1) * U] = src_car[s * U : (s + 1) * U]
        top_cam[k * U : (k + 1) * U] = src_cam[s * U : (s + 1) * U]
        top_cbr[k * U : (k + 1) * U] = src_cbr[s * U : (s + 1) * U]
        top_cbm[k * U : (k + 1) * U] = src_cbm[s * U : (s + 1) * U]

    k_sv_opt = min(4, st["k_top"])
    n_rand_r, n_rand_c = 32, 16
    best_real = ctypes.c_double(0.0)
    best_r_idx = ctypes.c_int(0)
    opt_ra = (ctypes.c_double * U)()
    opt_rb = (ctypes.c_double * U)()
    best_cpx = ctypes.c_double(0.0)
    best_c_idx = ctypes.c_int(0)
    opt_car = (ctypes.c_double * U)()
    opt_cam = (ctypes.c_double * U)()
    opt_cbr = (ctypes.c_double * U)()
    opt_cbm = (ctypes.c_double * U)()

    eng.lib.opt_1bdd_adversarial_c(
        U, U, f_mat, k_sv_opt, st["u_top"], st["v_top"],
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
        "tr4_diag": st["tr4"] / max(1e-15, st["diag_tot"]),
        "diag_pct": 100.0 * st["diag_tot"] / max(1e-15, st["tr4"]),
        "off_diag_rat": st["off_diag"] / max(1e-15, st["diag_tot"]),
        "cat_max": cat_max, "top_hits": all_hits[:5],
        "best_real": float(best_real.value), "r_src": r_src,
        "best_cpx": float(best_cpx.value), "c_src": c_src,
        "r_exp_N": math.log(max(1e-12, float(best_real.value))) / math.log(float(N_val)),
        "c_exp_N": math.log(max(1e-12, float(best_cpx.value))) / math.log(float(N_val)),
        "opt_rb": [float(opt_rb[j]) for j in range(U)],
        "opt_ra": [float(opt_ra[i]) for i in range(U)],
        "opt_cb": [complex(opt_cbr[j], opt_cbm[j]) for j in range(U)],
    }


def run_part_b_track_b_z(eng: DualEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART B] Track B (Direct Z Transfer): Integer Binary Goldbach F_II_minor^Z(u, v) Across U = 128, 256, 512")
    print("=" * 124)

    z_targs = p0["z_targets"]
    b_records: dict[tuple[int, str, str, str], dict[str, Any]] = {}

    # Cache split signals per (U, N_val, Q0, B0)
    def build_split_signals(N_val: int, Q0: int, B0: float, f_lam_in: Any | None = None) -> tuple[Any, Any]:
        L = 1
        while L < 2 * N_val:
            L <<= 1
        f_lam = f_lam_in if f_lam_in is not None else (ctypes.c_double * N_val)(*[float(eng.lam_z[y]) for y in range(N_val)])
        is_maj = (ctypes.c_uint8 * L)()
        ovlp = eng.lib.build_major_mask_c(L, N_val, Q0, B0, is_maj)
        assert ovlp == 0, (N_val, Q0, B0, ovlp)
        f_min = (ctypes.c_double * N_val)()
        pe = ctypes.c_double(0.0)
        mi = ctypes.c_double(0.0)
        eng.lib.dft_minor_only_c(L, N_val, f_lam, is_maj, f_min, ctypes.byref(pe), ctypes.byref(mi))
        assert pe.value < 1e-12 and mi.value < 1e-10
        return f_lam, f_min

    # [B1] Spectral & Tr4 comparison across U=128,256,512: F_full vs F_II_minor(N^{1/4}) vs F_II_minor(N^{1/3})
    print("\n  [B1] Spectral, Inhomogeneous QVE/RMT, & Tr_4 Diag/OffDiag (U = 128, 256, 512; N ~ 2.5 U^2 & Full-Box 4.2 U^2):")
    print(
        f"    {'U':>4s} {'Target':7s} {'Bump':7s} {'Operator':20s} | {'sv1':>7s} {'op/hom':>6s} {'op/QVE':>6s} {'op/RMT':>6s} | "
        f"{'Tr4/hom':>7s} {'Diag%':>6s} {'Off/Diag':>9s} | {'R1b/N':>7s} {'C1b/N':>7s} {'Re_N':>6s} {'Ce_N':>6s}"
    )
    print("    " + "-" * 124)

    for U in (128, 256, 512):
        suite = build_z_adversary_suite(eng, U)
        w_flat = (ctypes.c_double * U)(*([1.0] * U))
        w_sm = (ctypes.c_double * U)(*[bump_flattop((U + i) / float(U)) for i in range(U)])
        tg = z_targs[U]

        # Configurations:
        # 1) N_2P0 with flat and flattop: F_full, Q0=N^{1/4}, Q0=N^{1/3}
        # 2) N_6div with flattop: F_full, Q0=N^{1/3}
        # 3) N_full (4.2 U^2, 100% interior) with flattop: F_full, Q0=N^{1/3}
        # 4) At U=256, 512 on N_2P0 flattop: also B0=4 narrow arc & Ram(Q0=N^{1/3}) sensitivity check
        plan: list[tuple[str, int, str, Any]] = [
            ("N_2P0", tg["N_2P0"], "flat", w_flat),
            ("N_2P0", tg["N_2P0"], "flattop", w_sm),
            ("N_6div", tg["N_6div"], "flattop", w_sm),
            ("N_full", tg["N_full"], "flattop", w_sm),
        ]

        sig_cache: dict[tuple[int, str], Any] = {}
        for tlbl, N_val, bname, w_vec in plan:
            q4 = int(N_val ** 0.25)
            q3 = int(N_val ** (1.0 / 3.0))
            if (N_val, "full") not in sig_cache:
                f_lam = (ctypes.c_double * N_val)(*[float(eng.lam_z[y]) for y in range(N_val)])
                sig_cache[(N_val, "full")] = f_lam
                if tlbl == "N_2P0":
                    _, sig_cache[(N_val, "Q1/4")] = build_split_signals(N_val, q4, float(q4), f_lam)
                _, sig_cache[(N_val, "Q1/3")] = build_split_signals(N_val, q3, float(q3), f_lam)
                if tlbl == "N_2P0" and U >= 256:
                    _, sig_cache[(N_val, "Q1/3_B4")] = build_split_signals(N_val, q3, 4.0, f_lam)
                    m_ram = (ctypes.c_double * N_val)()
                    eng.lib.build_ramanujan_kernel_c(N_val, q3, eng.mu_z, m_ram)
                    f_ram_min = (ctypes.c_double * N_val)(*[f_lam[y] - m_ram[y] for y in range(N_val)])
                    sig_cache[(N_val, "Ram_Q1/3")] = f_ram_min

            op_list = [("F_full", "full")]
            if tlbl == "N_2P0":
                op_list.append((f"F_min(Q=N^1/4={q4})", "Q1/4"))
            op_list.append((f"F_min(Q=N^1/3={q3})", "Q1/3"))
            if tlbl == "N_2P0" and bname == "flattop" and U >= 256:
                op_list.append(("F_min(Q1/3,B0=4)", "Q1/3_B4"))
                op_list.append(("F_min(Ram,Q1/3)", "Ram_Q1/3"))

            for oname, skey in op_list:
                f_mat = (ctypes.c_double * (U * U))()
                eng.lib.build_z_goldbach_mat_c(U, N_val, sig_cache[(N_val, skey)], w_vec, f_mat)
                res = eval_z_matrix_full_audit(eng, U, N_val, f_mat, suite, compute_rmt=True)
                res["N_val"] = N_val
                res["suite"] = suite
                b_records[(U, tlbl, bname, oname)] = res
                # Also store under canonical key for cross-U scaling
                canon = "F_full" if skey == "full" else (
                    "Q1/4" if skey == "Q1/4" else (
                        "Q1/3" if skey == "Q1/3" else skey
                    )
                )
                b_records[(U, tlbl, bname, canon)] = res
                st = res["st"]
                print(
                    f"    {U:4d} {tlbl:7s} {bname:7s} {oname:20s} | {st['sv1']:7.2f} {res['op_hom']:6.4f} "
                    f"{res['op_qve']:6.4f} {res['op_rmt']:6.4f} | {st['tr4_mp']:7.4f} {res['diag_pct']:6.2f} "
                    f"{res['off_diag_rat']:+9.4f} | {res['best_real']/N_val:7.4f} {res['best_cpx']/N_val:7.4f} "
                    f"{res['r_exp_N']:6.4f} {res['c_exp_N']:6.4f}"
                )

    # [B2a] Adversarial Category Table in Z (chi_q<=30, ait_low, ait_hi, Phase_Lin, Phase_Quad, RayClass_Z)
    print("\n  [B2a] Z Adversarial Category Maxima |a^* F b| / N (1-Bounded Normalized) Across Operators (U=128..512, N_2P0):")
    print(
        f"    {'U':>4s} {'Bump':7s} {'Op':8s} | {'TRUE_Lam':>8s} {'chi<=30':>8s} {'chi>30':>7s} {'ait_lo':>8s} {'ait_hi':>8s} "
        f"{'Ph_Lin':>8s} {'Ph_Quad':>8s} {'RayCl_Z':>8s} | {'1bdd_Winner'}"
    )
    print("    " + "-" * 124)
    for U in (128, 256, 512):
        for bname in ("flat", "flattop"):
            ops_show = ("F_full", "Q1/4", "Q1/3") if bname == "flattop" else ("F_full", "Q1/3")
            for okey in ops_show:
                res = b_records[(U, "N_2P0", bname, okey)]
                N_val = res["N_val"]
                cm = res["cat_max"]
                print(
                    f"    {U:4d} {bname:7s} {okey:8s} | "
                    f"{cm.get('TRUE',(0,))[0]/N_val:8.4f} "
                    f"{cm.get('chi_q<=30',(0,))[0]/N_val:8.4f} "
                    f"{cm.get('chi_q>30',(0,))[0]/N_val:7.4f} "
                    f"{cm.get('ait_low',(0,))[0]/N_val:8.4f} "
                    f"{cm.get('ait_hi',(0,))[0]/N_val:8.4f} "
                    f"{cm.get('Phase_Lin',(0,))[0]/N_val:8.4f} "
                    f"{cm.get('Phase_Quad',(0,))[0]/N_val:8.4f} "
                    f"{cm.get('RayClass_Z',(0,))[0]/N_val:8.4f} | "
                    f"R:{res['r_src'][:14]} / C:{res['c_src'][:14]}"
                )

    # [B2b] Anatomy of Z Worst-Case v1* and Dykstra beta* + Scaling Slopes (U = 128 -> 256 -> 512)
    print("\n  [B2b] Z Worst-Case Singular Vector v1* & Dykstra Optimizer beta* Anatomy (N_2P0, flattop):")
    print(
        f"    {'U':>4s} {'Op':8s} | {'IPR(v1*)':>8s} {'FFTpk_v1':>8s} {'chi_v1':>7s} {'ait_v1':>7s} {'quad_v1':>7s} | "
        f"{'FFTpk_b*':>8s} {'chi_b*':>7s} {'ait_b*':>7s} {'quad_b*':>7s} | {'b* Top Correlation'}"
    )
    print("    " + "-" * 116)

    def z_vec_anatomy(vec: list[float], suite: dict[str, Any]) -> dict[str, Any]:
        U = len(vec)
        n2 = sum(x * x for x in vec)
        if n2 < 1e-20:
            return {"ipr": 0.0, "fft_pk": 0.0, "chi_pk": 0.0, "ait_pk": 0.0, "quad_pk": 0.0, "top": "zero"}
        inv = 1.0 / math.sqrt(n2)
        ipr = float(U) * sum((x * inv) ** 4 for x in vec)
        re = (ctypes.c_double * U)(*vec)
        im = (ctypes.c_double * U)()
        eng.lib.fft_r2_c(U, re, im, 1)
        fft_pk = max(math.hypot(re[k], im[k]) for k in range(U)) * inv / math.sqrt(float(U))

        def best_ov(cats: tuple[str, ...]) -> tuple[float, str]:
            bv, bn = 0.0, ""
            for it in suite["real_items"]:
                if any(it["cat"].startswith(c) for c in cats):
                    c2 = sum(y * y for y in it["bv"])
                    if c2 > 1e-18:
                        val = abs(sum(x * y for x, y in zip(vec, it["bv"]))) * inv / math.sqrt(c2)
                        if val > bv:
                            bv, bn = val, it["name"]
            for it in suite["cpx_items"]:
                if any(it["cat"].startswith(c) for c in cats):
                    for part, ys in (("_re", [z.real for z in it["bv"]]), ("_im", [z.imag for z in it["bv"]])):
                        c2 = sum(y * y for y in ys)
                        if c2 > 1e-18:
                            val = abs(sum(x * y for x, y in zip(vec, ys))) * inv / math.sqrt(c2)
                            if val > bv:
                                bv, bn = val, it["name"] + part
            return bv, bn

        c_pk, c_nm = best_ov(("chi_",))
        a_pk, a_nm = best_ov(("ait_",))
        q_pk, q_nm = best_ov(("Phase_Quad",))
        l_pk, l_nm = best_ov(("Phase_Lin",))
        top_v, top_n = max([(fft_pk, "FFT_add"), (c_pk, c_nm), (a_pk, a_nm), (q_pk, q_nm), (l_pk, l_nm)], key=lambda x: x[0])
        return {"ipr": ipr, "fft_pk": fft_pk, "chi_pk": c_pk, "ait_pk": a_pk, "quad_pk": q_pk, "top": f"{top_n[:18]}({top_v:.3f})"}

    for U in (128, 256, 512):
        for okey in ("F_full", "Q1/4", "Q1/3"):
            res = b_records[(U, "N_2P0", "flattop", okey)]
            av = z_vec_anatomy(res["st"]["v1"], res["suite"])
            ab = z_vec_anatomy(res["opt_rb"], res["suite"])
            print(
                f"    {U:4d} {okey:8s} | {av['ipr']:8.2f} {av['fft_pk']:8.4f} {av['chi_pk']:7.3f} {av['ait_pk']:7.3f} {av['quad_pk']:7.3f} | "
                f"{ab['fft_pk']:8.4f} {ab['chi_pk']:7.3f} {ab['ait_pk']:7.3f} {ab['quad_pk']:7.3f} | {ab['top']}"
            )

    print("\n  [B2c] Finite-Size Scaling Exponents in N ~ U^2 (Log_N Slopes U = 128 -> 256 -> 512, N_2P0 flattop):")
    for okey in ("F_full", "Q1/4", "Q1/3"):
        print(f"    [{okey}]")
        n_vals = {U: float(b_records[(U, "N_2P0", "flattop", okey)]["N_val"]) for U in (128, 256, 512)}
        metrics_z = [
            ("sv1 (target ~0.25)", lambda r: r["st"]["sv1"]),
            ("CS = sv1 * U (<1.0)", lambda r: r["st"]["sv1"] * r["st"]["nu"]),
            ("Tr4 (target ~0.75)", lambda r: r["st"]["tr4"]),
            ("T4CS = Tr4^{1/4}*U", lambda r: (r["st"]["tr4"] ** 0.25) * r["st"]["nu"]),
            ("Adv_1bdd_Real (<1.0)", lambda r: r["best_real"]),
            ("Adv_1bdd_Cpx  (<1.0)", lambda r: r["best_cpx"]),
        ]
        for mlbl, getter in metrics_z:
            ys = {U: math.log(max(1e-15, getter(b_records[(U, "N_2P0", "flattop", okey)]))) for U in (128, 256, 512)}
            xs = {U: math.log(n_vals[U]) for U in (128, 256, 512)}
            s_128_256 = (ys[256] - ys[128]) / (xs[256] - xs[128])
            s_256_512 = (ys[512] - ys[256]) / (xs[512] - xs[256])
            s_ols = ols_slope([xs[128], xs[256], xs[512]], [ys[128], ys[256], ys[512]])
            pt_512 = ys[512] / xs[512]
            print(
                f"      {mlbl:22s}: theta_N(512)={pt_512:.4f} | OLS={s_ols:.4f} | (128->256={s_128_256:.4f}, 256->512={s_256_512:.4f})"
            )

    # [B3] Step-6 Exact fractions.Fraction Margin Ledger Comparing F_3[T] (exp69) vs Z (exp73)
    r512_q3 = b_records[(512, "N_2P0", "flattop", "Q1/3")]
    r512_q4 = b_records[(512, "N_2P0", "flattop", "Q1/4")]
    r512_full = b_records[(512, "N_2P0", "flattop", "F_full")]
    r512_fb = b_records[(512, "N_full", "flattop", "Q1/3")]

    print("\n  [B3] Honest Step-6 Exact fractions.Fraction Margin Ledger vs Break-Even 1.0 (X = 3^n in F_3[T], X = N in Z):")
    ledger_dual = [
        ("F3[T] F_II_minor (>n/3) MP op*3^{n/2}", Fraction(1, 3), Fraction(3, 4), Fraction(1, 4),
         "exp69 EMPIRICAL GO (n=12 op/MP=1.1067, Off/Diag=+0.0045, 0 extremizers)"),
        ("F3[T] F_II_minor (>n/3) Adv 1-Bdd Real/Cpx", Fraction(1, 3), Fraction(3, 4), Fraction(1, 4),
         "exp69 EMPIRICAL GO (n=12 R_e=0.8612, C_e=0.8734; Grothendieck 3/4)"),
        ("Z F_full (no major-arc subtraction)", Fraction(0), Fraction(1), Fraction(0),
         f"EXACT WALL (U=512 op/QVE={r512_full['op_qve']:.2f}, Tr4/hom={r512_full['tr4_diag']:.2f}/{r512_full['st']['tr4_mp']:.2f}, R_e={r512_full['r_exp_N']:.4f})"),
        ("Z F_II_minor (Q0=N^{1/4}) chi_q>Q0 leak", Fraction(1, 4), Fraction(7, 8), Fraction(1, 8),
         f"U=512 Q0=28: op/QVE={r512_q4['op_qve']:.4f}, chi>30={r512_q4['cat_max']['chi_q>30'][0]/r512_q4['N_val']:.4f}, R_e={r512_q4['r_exp_N']:.4f}"),
        ("Z F_II_minor (Q0=N^{1/3}) MP op*U (N~2.5 U^2)", Fraction(1, 3), Fraction(3, 4), Fraction(1, 4),
         f"U=512 Q0=86: op/QVE={r512_q3['op_qve']:.4f} (op/RMT={r512_q3['op_rmt']:.4f}), Off/Diag={r512_q3['off_diag_rat']:+.4f}"),
        ("Z F_II_minor (Q0=N^{1/3}) Adv 1-Bdd Real/Cpx", Fraction(1, 3), Fraction(3, 4), Fraction(1, 4),
         f"U=512 Q0=86: R_e={r512_q3['r_exp_N']:.4f}, C_e={r512_q3['c_exp_N']:.4f} (full-box op/QVE={r512_fb['op_qve']:.4f})"),
    ]
    print(f"    {'Universe & Mechanism / Bound':44s} | {'a_sh':>5s} {'theta_X':>7s} {'Margin(1-th)':>12s} | {'Empirical Status'}")
    print("    " + "-" * 120)
    for nm, ash, th, marg, st_s in ledger_dual:
        assert th + marg == Fraction(1)
        print(f"    {nm:44s} | {str(ash):>5s} {str(th):>7s} {str(marg):>12s} | {st_s}")

    print(f"\n  Part B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"b_records": b_records, "ledger_dual": ledger_dual}


# ---------------------------------------------------------------------------
# Part C: Red-Team Held-Out Audit (F_3[T] & Z, 0 Leaks)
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
    n_hi = n - n_lo
    m_lo = eng.pow3[n_lo]
    m_hi = eng.pow3[n_hi]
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
            rlo_c = (ctypes.c_int * m_lo)(*rem_lo)
            rhi_c = (ctypes.c_int * m_hi)(*rem_hi)
            at_c = (ctypes.c_int * (nc * nc))(*add_flat)
            cls_c = (ctypes.c_int * M)()
            tg_c = (ctypes.c_double * nc)()
            eng.lib.fill_and_sum_f3_cls_c(m_lo, m_hi, nc, rlo_c, rhi_c, at_c, base_w_c, cls_c, tg_c)
            grp_ncls.append(nc)
            grp_cls_flat.extend(cls_c)
            grp_targs_flat.extend(tg_c)

    div_g2 = eng.pow3[n - 2]
    add_group(9, [x // div_g2 for x in range(M)])
    return grp_ncls, grp_cls_flat, grp_targs_flat


def verify_f3_marginals(
    eng: DualEngine,
    n: int,
    f_fake: list[float],
    f_true: list[float],
    grp_ncls: list[int],
    grp_cls_flat: list[int],
    grp_targs_flat: list[float],
    d_maj_exact: int,
) -> tuple[float, float, float]:
    M = eng.pow3[n]
    ng = len(grp_ncls)
    max_ipf_err = eng.lib.verify_f3_cls_err_c(
        M, ng,
        (ctypes.c_int * ng)(*grp_ncls),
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


def build_f3_c_pair_spike_fake(
    eng: DualEngine, n: int, f_true: list[float], h_atk: int, d_maj: int
) -> list[float]:
    """
    F3_C_PairSpike_Fake:
      - Exact match to f_true on ALL major arcs d_Q <= d_maj AND on all (d_Q <= 3, beta = 0) centers (< 1e-12),
        preserving mod(T^3-T), G_2, and deg<=3 prime marginals to < 1e-12.
      - Pointwise preserves |f_hat(alpha)| everywhere (so top-2 shell L^2 energies match to < 1e-12).
      - Aligns minor-arc Fourier phases on d_Q > d_maj to a degree-2 irreducible chi_Q(u)*chi_Q(v) bilinear
        spike (Q = T^2 + 1), generating massive coherent C(u1, u2) pair spikes and blowing up Off/Diag!
    """
    M = eng.pow3[n]
    far = eng.get_farey(n)
    deg_q = far["deg_q"]
    b_code = far["b_code"]
    d_u, d_v = n // 2, n - (n // 2)
    nu, nv = eng.pow3[d_u], eng.pow3[d_v]

    # Quadratic Legendre character mod Q = T^2 + 1 (deg 2 irreducible, index 10 = 1 + 0*3 + 1*9)
    q_poly = (1, 0, 1)
    ct_u = [0.0] * nu
    ct_v = [0.0] * nv
    for i in range(nu):
        r = poly_mod(int_to_poly(nu + i), q_poly)
        if r:
            p4 = poly_pow_mod(r, 4, q_poly)
            ct_u[i] = 1.0 if p4 == (1,) else -1.0
    for j in range(nv):
        r = poly_mod(int_to_poly(nv + j), q_poly)
        if r:
            p4 = poly_pow_mod(r, 4, q_poly)
            ct_v[j] = 1.0 if p4 == (1,) else -1.0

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
        t = i
        ni = 0
        p3 = 1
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
        if dq <= d_maj:
            continue
        if dq <= 3 and b_code[i] == 0:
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
        re_hi[i] = vr; re_lo[i] = 0.0
        im_hi[i] = vm; im_lo[i] = 0.0
        re_hi[ni] = vr; re_lo[ni] = 0.0
        im_hi[ni] = -vm; im_lo[ni] = 0.0

    eng.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, -1)
    max_im = max(abs(im_hi[i] + im_lo[i]) / M for i in range(M))
    assert max_im < 1e-10, (n, max_im)
    return [float(re_hi[i] + re_lo[i]) / M for i in range(M)]


def run_part_c_redteam(eng: DualEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART C] Red-Team Held-Out Counter-Universe Audit (F_3[T]: n=8,9->10..12 | Z: U=128,256->512; 0 Leaks)")
    print("=" * 124)

    # -----------------------------------------------------------------------
    # [C1] F_3[T] Stream: TRUE vs F3_C_PairSpike_Fake (n = 8, 9 -> 10, 11, 12)
    # -----------------------------------------------------------------------
    def eval_c1_n(n: int) -> dict[str, Any]:
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        lam_f = [float(x) for x in eng.vec_2mn_lam(n)]
        h_atk = pick_generic_irred_targets(eng, n, 12)[6]["h_idx"]
        f_fake = build_f3_c_pair_spike_fake(eng, n, lam_f, h_atk, d_maj)
        g_n3, g_c3, g_t3 = build_f3_marginals_groups(eng, n, lam_f, 3)
        e_ipf, e_sh, e_maj = verify_f3_marginals(eng, n, f_fake, lam_f, g_n3, g_c3, g_t3, d_maj)
        assert e_ipf < 1e-12 and e_sh < 1e-12 and e_maj < 1e-12, (n, e_ipf, e_sh, e_maj)

        minor_shells = set(range(d_maj + 1, m_far + 1))
        obs_c = {}
        obs_off = {}
        s_n4 = 3.0 ** (n / 4.0)
        for nm, fv in (("TRUE_F3", lam_f), ("F3_C_PairSpike", f_fake)):
            _, fre, fim = eng.conv_same_deg_fft(fv, fv, n)
            w_min = eng.build_shell_kernel(n, fre, fim, h_atk, minor_shells)
            f_mat = eng.build_f_ii_matrix(n, d_u, d_v, w_min)
            st = eng.analyze_mat(nu, nv, f_mat, k_top=2)
            C_mat = (ctypes.c_double * (nu * nu))()
            eng.lib.compute_c_and_dv_c(nu, nv, f_mat, C_mat, None)
            max_c = 0.0
            for u1 in range(nu):
                for u2 in range(u1 + 1, nu):
                    v = abs(C_mat[u1 * nu + u2])
                    if v > max_c:
                        max_c = v
            obs_c[nm] = max_c / s_n4
            obs_off[nm] = st["tr4_mp"] + abs(st["off_diag"]) / max(1.0, st["diag_tot"])
        return {"n": n, "e_ipf": e_ipf, "e_sh": e_sh, "e_maj": e_maj, "obs_c": obs_c, "obs_off": obs_off}

    c1_des = [eval_c1_n(n) for n in (8, 9)]
    c1_ho = [eval_c1_n(n) for n in (10, 11, 12)]
    tau_c1a = 0.5 * (max(r["obs_c"]["TRUE_F3"] for r in c1_des) + min(r["obs_c"]["F3_C_PairSpike"] for r in c1_des))
    tau_c1b = 0.5 * (max(r["obs_off"]["TRUE_F3"] for r in c1_des) + min(r["obs_off"]["F3_C_PairSpike"] for r in c1_des))
    assert max(r["obs_c"]["TRUE_F3"] for r in c1_des) < tau_c1a < min(r["obs_c"]["F3_C_PairSpike"] for r in c1_des)
    assert max(r["obs_off"]["TRUE_F3"] for r in c1_des) < tau_c1b < min(r["obs_off"]["F3_C_PairSpike"] for r in c1_des)

    print(f"\n  [C1] F_3[T] Stream (Design n = 8, 9 -> Held-Out n = 10, 11, 12; F3_C_PairSpike_Fake):")
    print(f"       Frozen tau_Cmax/3^(n/4) = {tau_c1a:.4f} | Frozen tau_(Tr4/MP+|Off/Diag|) = {tau_c1b:.4f}")
    print(f"    {'Split':>7s} {'n':>2s} {'IPF_err':>8s} {'Sh_err':>8s} {'Maj_err':>8s} | {'Cmax:TRUE':>9s} {'Cmax:Fake':>9s} | {'Off:TRUE':>8s} {'Off:Fake':>9s}")
    print("    " + "-" * 86)
    c1_t_ok = c1_f_ok = 0
    for spl, rows in (("DESIGN", c1_des), ("HELDOUT", c1_ho)):
        for r in rows:
            if spl == "HELDOUT":
                if r["obs_c"]["TRUE_F3"] < tau_c1a and r["obs_off"]["TRUE_F3"] < tau_c1b:
                    c1_t_ok += 1
                if r["obs_c"]["F3_C_PairSpike"] >= tau_c1a and r["obs_off"]["F3_C_PairSpike"] >= tau_c1b:
                    c1_f_ok += 1
            print(
                f"    {spl:>7s} {r['n']:2d} {r['e_ipf']:8.2e} {r['e_sh']:8.2e} {r['e_maj']:8.2e} | "
                f"{r['obs_c']['TRUE_F3']:9.4f} {r['obs_c']['F3_C_PairSpike']:9.2f} | "
                f"{r['obs_off']['TRUE_F3']:8.4f} {r['obs_off']['F3_C_PairSpike']:9.2f}"
            )
    assert c1_t_ok == 3 and c1_f_ok == 3
    print(f"       -> C1 HELD-OUT SEPARATION: {c1_t_ok}/3 TRUE & {c1_f_ok}/3 FAKE (100.0%, 0 leaks).")

    # -----------------------------------------------------------------------
    # [C2 & C3] Z Streams (Design U = 128, 256 -> Held-Out U = 512)
    # -----------------------------------------------------------------------
    z_targs = p0["z_targets"]
    rng_rt = random.Random(20261214)

    def eval_z_streams(U: int) -> dict[str, Any]:
        N_val = z_targs[U]["N_2P0"]
        Q0 = int(N_val ** (1.0 / 3.0))
        B0 = float(Q0)
        L = 1
        while L < 2 * N_val:
            L <<= 1
        is_maj = (ctypes.c_uint8 * L)()
        ovlp = eng.lib.build_major_mask_c(L, N_val, Q0, B0, is_maj)
        assert ovlp == 0

        w_sm = (ctypes.c_double * U)(*[bump_flattop((U + i) / float(U)) for i in range(U)])
        f_lam = (ctypes.c_double * N_val)(*[float(eng.lam_z[y]) for y in range(N_val)])
        f_mu = (ctypes.c_double * N_val)(*[float(eng.mu_z[y]) for y in range(N_val)])

        # 1) Z_MinorGB_Spike_Fake: plant minor-arc bilinear spike pushed forward to y = N - u*v
        p_atk = next(q for q in range(Q0 + 1, 2 * Q0 + 30) if eng.is_prime_z[q])
        leg_u = [0.0 if (U + i) % p_atk == 0 else (1.0 if pow((U + i) % p_atk, (p_atk - 1) // 2, p_atk) == 1 else -1.0) for i in range(U)]
        g_raw = (ctypes.c_double * N_val)()
        for i in range(U):
            u = U + i
            lu = leg_u[i] * w_sm[i]
            if lu == 0.0:
                continue
            for j in range(U):
                y = N_val - u * (U + j)
                if 1 <= y < N_val:
                    g_raw[y] += lu * leg_u[j] * w_sm[j]
        f_lam_fake = (ctypes.c_double * N_val)()
        err_lgb_maj = ctypes.c_double(0.0)
        err_lgb_m30 = ctypes.c_double(0.0)
        err_lgb_l2 = ctypes.c_double(0.0)
        eng.lib.build_stealth_minor_spike_c(
            L, N_val, f_lam, g_raw, is_maj, 0.85, 120,
            f_lam_fake, ctypes.byref(err_lgb_maj), ctypes.byref(err_lgb_m30), ctypes.byref(err_lgb_l2),
        )
        assert err_lgb_maj.value < 1e-12 and err_lgb_m30.value < 1e-12 and err_lgb_l2.value < 1e-12, (
            U, err_lgb_maj.value, err_lgb_m30.value, err_lgb_l2.value
        )

        # Evaluate Lambda stream via F_II_minor^Z(Q0)
        obs_gb = {}
        f_lam_min_true = (ctypes.c_double * N_val)()
        for mname, sig in (("TRUE_Lam", f_lam), ("Z_MinorGB_Spike", f_lam_fake)):
            f_min = (ctypes.c_double * N_val)()
            pe = ctypes.c_double(0.0)
            mi = ctypes.c_double(0.0)
            eng.lib.dft_minor_only_c(L, N_val, sig, is_maj, f_min, ctypes.byref(pe), ctypes.byref(mi))
            if mname == "TRUE_Lam":
                ctypes.memmove(f_lam_min_true, f_min, ctypes.sizeof(f_min))
            f_mat = (ctypes.c_double * (U * U))()
            eng.lib.build_z_goldbach_mat_c(U, N_val, f_min, w_sm, f_mat)
            st = eng.analyze_mat(U, U, f_mat, k_top=2)
            mp_qve = eng.lib.analytic_qve_mat_c(U, U, f_mat)
            obs_gb[mname] = st["sv1"] / max(1e-15, mp_qve) + max(0.0, st["tr4_mp"] - 1.0)

        # 2) Z_Mu2_AntiShift_Fake (exact -mu(y-1) shifted & mod-30 residual-matched < 1e-12, plus Z_Mu_MinorSpike_Fake)
        f_mu2 = (ctypes.c_double * N_val)()
        err_mu2_m30 = float(eng.lib.build_mu2_antishift_c(N_val, eng.mu_z, f_mu2))
        assert err_mu2_m30 < 1e-12, (U, err_mu2_m30)

        # Also build Z_Mu_MinorSpike_Fake (matching major arcs, mod-30, and L^2 to < 1e-12)
        f_mu_spike = (ctypes.c_double * N_val)()
        err_ms_maj = ctypes.c_double(0.0)
        err_ms_m30 = ctypes.c_double(0.0)
        err_ms_l2 = ctypes.c_double(0.0)
        eng.lib.build_stealth_minor_spike_c(
            L, N_val, f_mu, g_raw, is_maj, 0.85, 120,
            f_mu_spike, ctypes.byref(err_ms_maj), ctypes.byref(err_ms_m30), ctypes.byref(err_ms_l2),
        )
        assert err_ms_maj.value < 1e-12 and err_ms_m30.value < 1e-12 and err_ms_l2.value < 1e-12, (
            U, err_ms_maj.value, err_ms_m30.value, err_ms_l2.value
        )

        # Evaluate Mobius stream via BOTH F_II_minor^Z(mu) spectral audit AND bilinear Goldbach prime-Mobius correlation!
        f_mat_lam_min = (ctypes.c_double * (U * U))()
        eng.lib.build_z_goldbach_mat_c(U, N_val, f_lam_min_true, w_sm, f_mat_lam_min)
        norm_lam_f = math.sqrt(sum(f_mat_lam_min[k] ** 2 for k in range(U * U)))

        obs_mu = {}
        for mname, sig in (("TRUE_mu", f_mu), ("Z_Mu2_AntiShift", f_mu2), ("Z_Mu_MinorSpike", f_mu_spike)):
            f_min = (ctypes.c_double * N_val)()
            pe = ctypes.c_double(0.0)
            mi = ctypes.c_double(0.0)
            eng.lib.dft_minor_only_c(L, N_val, sig, is_maj, f_min, ctypes.byref(pe), ctypes.byref(mi))
            f_mat = (ctypes.c_double * (U * U))()
            eng.lib.build_z_goldbach_mat_c(U, N_val, f_min, w_sm, f_mat)
            st = eng.analyze_mat(U, U, f_mat, k_top=2)
            mp_qve = eng.lib.analytic_qve_mat_c(U, U, f_mat)
            norm_mu_f = math.sqrt(max(1e-15, st["tr2"]))
            # Normalized minor-arc Goldbach inner product with Lambda_minor (TRUE ~ -1/sqrt((6/pi^2)*log N), AntiShift ~ 0!)
            cos_mu_lam = sum(f_mat[k] * f_mat_lam_min[k] for k in range(U * U)) / max(1e-15, norm_mu_f * norm_lam_f)
            # Scale cos_mu_lam by sqrt(log N) so TRUE sits around -1.28 across all U!
            scaled_prime_corr = cos_mu_lam * math.sqrt(math.log(float(N_val)))
            # Combined anomaly score: excess spectral spike + loss of prime(-1) anti-correlation
            obs_mu[mname] = max(0.0, (st["sv1"] / max(1e-15, mp_qve)) - 1.15) + max(0.0, 1.0 + scaled_prime_corr)

        return {
            "U": U, "N": N_val,
            "err_lgb_maj": err_lgb_maj.value, "err_lgb_m30": err_lgb_m30.value, "err_lgb_l2": err_lgb_l2.value,
            "err_mu2_m30": err_mu2_m30,
            "err_ms_maj": err_ms_maj.value, "err_ms_m30": err_ms_m30.value, "err_ms_l2": err_ms_l2.value,
            "obs_gb": obs_gb, "obs_mu": obs_mu,
        }

    z_des = [eval_z_streams(128), eval_z_streams(256)]
    z_ho = [eval_z_streams(512)]

    tau_z_gb = 0.5 * (max(r["obs_gb"]["TRUE_Lam"] for r in z_des) + min(r["obs_gb"]["Z_MinorGB_Spike"] for r in z_des))
    assert max(r["obs_gb"]["TRUE_Lam"] for r in z_des) < tau_z_gb < min(r["obs_gb"]["Z_MinorGB_Spike"] for r in z_des)

    max_mu_t = max(r["obs_mu"]["TRUE_mu"] for r in z_des)
    min_mu_f = min(r["obs_mu"][fn] for r in z_des for fn in ("Z_Mu2_AntiShift", "Z_Mu_MinorSpike"))
    tau_z_mu = 0.5 * (max_mu_t + min_mu_f)
    assert max_mu_t < tau_z_mu < min_mu_f, (max_mu_t, min_mu_f)

    print(f"\n  [C2] Z Lambda Stream (Design U = 128, 256 -> Held-Out U = 512; Z_MinorGB_Spike_Fake):")
    print(f"       Frozen tau_Z_GB = {tau_z_gb:.4f}")
    print(f"    {'Split':>7s} {'U':>4s} {'Maj_err':>8s} {'Mod30_err':>9s} {'L2_err':>8s} | {'TRUE_Lam':>9s} {'Z_MinorGB_Spike':>15s}")
    print("    " + "-" * 74)
    c2_t_ok = c2_f_ok = 0
    for spl, rows in (("DESIGN", z_des), ("HELDOUT", z_ho)):
        for r in rows:
            if spl == "HELDOUT":
                if r["obs_gb"]["TRUE_Lam"] < tau_z_gb:
                    c2_t_ok += 1
                if r["obs_gb"]["Z_MinorGB_Spike"] >= tau_z_gb:
                    c2_f_ok += 1
            print(
                f"    {spl:>7s} {r['U']:4d} {r['err_lgb_maj']:8.2e} {r['err_lgb_m30']:9.2e} {r['err_lgb_l2']:8.2e} | "
                f"{r['obs_gb']['TRUE_Lam']:9.4f} {r['obs_gb']['Z_MinorGB_Spike']:15.4f}"
            )
    assert c2_t_ok == 1 and c2_f_ok == 1
    print(f"       -> C2 HELD-OUT SEPARATION: {c2_t_ok}/1 TRUE & {c2_f_ok}/1 FAKE (100.0%, 0 leaks).")

    print(f"\n  [C3] Z Mobius Stream (Design U = 128, 256 -> Held-Out U = 512; Z_Mu2_AntiShift & Z_Mu_MinorSpike):")
    print(f"       Frozen tau_Z_mu = {tau_z_mu:.4f} (Design TRUE max={max_mu_t:.4f} < FAKE min={min_mu_f:.4f})")
    print(f"    {'Split':>7s} {'U':>4s} {'Mu2_m30':>8s} {'MS_maj':>8s} {'MS_m30':>8s} {'MS_L2':>8s} | {'TRUE_mu':>8s} {'Mu2_Anti':>9s} {'Mu_MinSpk':>10s}")
    print("    " + "-" * 86)
    c3_t_ok = c3_f_ok = 0
    for spl, rows in (("DESIGN", z_des), ("HELDOUT", z_ho)):
        for r in rows:
            if spl == "HELDOUT":
                if r["obs_mu"]["TRUE_mu"] < tau_z_mu:
                    c3_t_ok += 1
                for fn in ("Z_Mu2_AntiShift", "Z_Mu_MinorSpike"):
                    if r["obs_mu"][fn] >= tau_z_mu:
                        c3_f_ok += 1
            print(
                f"    {spl:>7s} {r['U']:4d} {r['err_mu2_m30']:8.2e} {r['err_ms_maj']:8.2e} {r['err_ms_m30']:8.2e} {r['err_ms_l2']:8.2e} | "
                f"{r['obs_mu']['TRUE_mu']:8.4f} {r['obs_mu']['Z_Mu2_AntiShift']:9.4f} {r['obs_mu']['Z_Mu_MinorSpike']:10.4f}"
            )
    assert c3_t_ok == 1 and c3_f_ok == 2
    print(f"       -> C3 HELD-OUT SEPARATION: {c3_t_ok}/1 TRUE & {c3_f_ok}/2 FAKE (100.0%, 0 leaks).")
    print(f"  Part C completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "c1_ho": (c1_t_ok, 3, c1_f_ok, 3),
        "c2_ho": (c2_t_ok, 1, c2_f_ok, 1),
        "c3_ho": (c3_t_ok, 1, c3_f_ok, 2),
    }


# ---------------------------------------------------------------------------
# Main Driver & Dual-Track Honest Verdict
# ---------------------------------------------------------------------------

def main() -> int:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 73: Track A (F_3[T] OffDiag Dissection) & Track B (Direct Z F_II_minor^Z Closure)")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    eng = DualEngine(max_n_f3=12, max_n_z=2_000_000)
    try:
        p0 = run_part0_verification(eng)
        pa = run_part_a_track_a_dissection(eng, p0)
        pb = run_part_b_track_b_z(eng, p0)
        pc = run_part_c_redteam(eng, p0)

        a1_12 = pa["a1_stats"][12]
        a2_12 = pa["a2_records"][12]
        b512_q3 = pb["b_records"][(512, "N_2P0", "flattop", "Q1/3")]
        b512_full = pb["b_records"][(512, "N_2P0", "flattop", "F_full")]

        print("=" * 124)
        print("[FINAL HONEST DUAL-TRACK VERDICT -- exp73]")
        print("=" * 124)
        print(
            f"  0. Part 0 Ground-Truth (0 mismatches): Track A max repro diff={p0['max_a_repro_diff']:.2e}, "
            f"sub err={p0['max_a_sub_err']:.2e}, Tr4/Off-C err={p0['max_c_id_err']:.2e} | "
            f"Track B max sub err={p0['max_z_sub_err']:.2e}, Plancherel err={p0['max_z_planch_err']:.2e}."
        )
        print(
            f"  1. Track A (F_3[T], n=12 F_II_minor > n/3): |C(u1,u2)| sits uniformly at 3^{{n/4}} "
            f"(RMS(C)/3^(n/4)={a1_12['rms_c_n4']:.4f}, max|C|/3^(n/4)={a1_12['max_c_n4']:.4f}); "
            f"Dual (Q1, Q2) attribution of OffDiag={a2_12['off_tot']:+.3e}: Q1=Q2={a2_12['off_same']:+.3e}, "
            f"gcd>1={a2_12['off_gcd_ne']:+.3e}, coprime={a2_12['off_cop']:+.3e}."
        )
        print(
            f"  2. Track B (Z Binary Goldbach, U=512 N={b512_q3['N_val']:,}): "
            f"F_full op/QVE={b512_full['op_qve']:.4f}, Off/Diag={b512_full['off_diag_rat']:+.4f}, Re_N={b512_full['r_exp_N']:.4f} "
            f"vs F_II_minor(Q0=N^{{1/3}}) op/QVE={b512_q3['op_qve']:.4f} (op/RMT={b512_q3['op_rmt']:.4f}), "
            f"Diag%={b512_q3['diag_pct']:.2f}%, Off/Diag={b512_q3['off_diag_rat']:+.4f}, "
            f"Re_N={b512_q3['r_exp_N']:.4f}, Ce_N={b512_q3['c_exp_N']:.4f}."
        )
        print(
            f"  3. Part C Held-Out Audit (0 leaks, 100.0%): C1(F3)={pc['c1_ho'][0]}/{pc['c1_ho'][1]}T+{pc['c1_ho'][2]}/{pc['c1_ho'][3]}F | "
            f"C2(Z_GB)={pc['c2_ho'][0]}/{pc['c2_ho'][1]}T+{pc['c2_ho'][2]}/{pc['c2_ho'][3]}F | "
            f"C3(Z_mu)={pc['c3_ho'][0]}/{pc['c3_ho'][1]}T+{pc['c3_ho'][2]}/{pc['c3_ho'][3]}F."
        )
        print(f"  4. Total runtime: {time.perf_counter() - t_all:.2f}s | EXIT=0")
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
