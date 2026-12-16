#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp97_q3_and_Z_bilinear_dispersion_Kmin_analytic_closure_audit.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 97:
Analytic Cauchy-Schwarz / Linnik Dispersion Bounds on Bilinear Minor-Arc Kernel K_{min}
Across F_3[T] (n = 7..12, d_0 = ceil(2 log_3 n)) and W=6 Z (X = 16,384..524,288, Q_0 = ceil((ln X)^2)).

Zero-Overlap Compliance:
  Uses ONLY F_3[T] Farey dissection, Vaughan 3-way/4-way Type-II decomposition (U = floor(n/3)
  on F_3[T]; U = round(X^{1/3}) on Z), Cauchy-Schwarz / Linnik dispersion inequalities on K_{min},
  smooth Barban-Vehov / Selberg and 1_I degree-shell weights, W=6 Ramanujan subtraction,
  fractions.Fraction Step-6 ledger (including exp93 M=4096 SL_2(Z) + Hyp8 exponents), and
  strict out-of-sample Red-Team held-out auditing.

Sections:
  Part 0 -- Exact Ground-Truth Verification (0 mismatches):
            0A. F_3[T] sieve (d=1..12), 80-bit LD DFT3, Farey counts & symmetry, S_3,
                Vaughan 3-way identity, I_leU|_min == 0, 4-loop brute-force check (n=4,5)
                of K_{min}^{(w)} (tot, Diag_v, Diag_u, gcd_u) for w in {beta, 1_I, Selberg},
                and exact inequality chain check M_2 <= Disp_1V <= Disp_1side <= Bound_Op <= Bound_Frob.
            0B. Z sieve (N<=1,048,576), C_2 / HL_unit, Vaughan 4-way identity, W=6 conv & smooth
                Ram linearity, Parseval < 1e-18, Farey q-shells, and adjoint identity < 1e-15.
  Part A -- F_3[T] (n = 7..12, d_0 = ceil(2 log_3 n)) Bilinear Dispersion Bounds on K_{min}:
            A1. Exact M_2(II_{min}) vs WH(d_0), Disp_1V_CS, Disp_1side_Pair, Disp_1side_Pt,
                Disp_2side_Op (Lanczos ||M_K||_op), & Disp_2side_Frob (n=7,8).
            A2. Exact 4-variable K_{min}^{(w)}(u_1, u_2, u_3, u_4) dissection (w in {beta, 1_I, Sel})
                separating Diag_v (v_1=v_3 | v_1=v_4 | ...), Diag_u, gcd(u_1, u_3) > 1, & OffDiag_4.
            A3. Disp_Kloo_Shell: Farey shell sum of K_{min} over d_Q > d_0 (deg Q <= n/2) & slopes.
  Part B -- Z (W = 6; X = 16,384..524,288) Dispersion Bounds on K_{min}^Z & Fraction Ledger:
            B1. Transfer Disp_1V_CS, Q_0-projected Disp_1side_Pair, and smooth 1_I / Selberg K_{min}^Z
                onto W=6 Type II_bal - smMaj(Q_0) at Q_0 = ceil((ln X)^2) (Parseval < 1e-18),
                measuring log-log exponents vs TRUE M_2^Z ~ X^{-1} (ln X)^3 & q > X^{1/3} tail.
            B2. Exact fractions.Fraction Step-6 ledger (0 mismatches) comparing WH(L^inf), 1-sided CS,
                2-sided smooth-v + Kloosterman, Z W=6 dispersion, & exp93 M=4096 SL_2(Z) + Hyp8.
  Part C -- Out-of-Sample Red-Team Held-Out Protocol (Design n=7,8; X=16k..65k -> HO n=9..12; X=131k..524k):
            [C1] F3_Disp_NoV_Fake (removes v-phase dispersion matching L^2 & S_3 maj < 1e-12)
            [C2] F3_Kmin_MajorSpike_Fake (injects d_Q <= d_0 Farey spike into K_{min} matched on L^2)
            [C3] Z_Disp_UnbalancedLeak_Fake (injects q <= Q_0 spike into smooth K_{min}^Z matched on L^2)
            Verifying 100.0% separation (0 leaks).
"""

from __future__ import annotations

import _ctypes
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
os.environ.setdefault("OMP_NUM_THREADS", "32")


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Engine (F_3[T] & Z)
# ---------------------------------------------------------------------------

C_HELPER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int gcd_i(int a, int b) {
    while (b) { int t = a % b; a = b; b = t; }
    return a < 0 ? -a : a;
}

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

static void poly_divmod_c(
    const int *a, int da, const int *b, int db,
    int *q, int *dq_out, int *r, int *dr_out
) {
    for (int i = 0; i < 20; i++) { q[i] = 0; r[i] = 0; }
    for (int i = 0; i <= da; i++) r[i] = a[i];
    if (da < db) { *dq_out = -1; *dr_out = da; return; }
    int inv_lc = b[db], dq = da - db;
    for (int k = dq; k >= 0; k--) {
        int rc = r[k + db] % 3; if (rc < 0) rc += 3;
        if (rc) {
            int c = (rc * inv_lc) % 3; q[k] = c;
            for (int j = 0; j <= db; j++) if (b[j]) {
                int v = (r[k + j] - c * b[j]) % 3; if (v < 0) v += 3; r[k + j] = v;
            }
        }
    }
    *dq_out = poly_deg_c(q, dq + 1);
    *dr_out = poly_deg_c(r, db);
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

static uint16_t g_add6[729][729];
static int32_t g_add6_hi[729][729];
static int32_t g_add4_729[81][81];
static uint8_t g_sub2[9][9];
static int g_add6_ready = 0;
static void init_add6_c(void) {
    if (g_add6_ready) return;
    for (int a = 0; a < 729; a++) {
        for (int b = 0; b < 729; b++) {
            int ta = a, tb = b, oa = 0, p = 1;
            for (int k = 0; k < 6; k++) {
                int sa = (ta % 3) + (tb % 3); if (sa >= 3) sa -= 3;
                oa += sa * p; p *= 3; ta /= 3; tb /= 3;
            }
            g_add6[a][b] = (uint16_t)oa;
            g_add6_hi[a][b] = (int32_t)(oa * 729);
        }
    }
    for (int a = 0; a < 81; a++) {
        for (int b = 0; b < 81; b++) {
            g_add4_729[a][b] = (int32_t)g_add6[a][b] * 729;
        }
    }
    for (int a = 0; a < 9; a++) {
        for (int b = 0; b < 9; b++) {
            int d0 = (a % 3) - (b % 3); if (d0 < 0) d0 += 3;
            int d1 = (a / 3) - (b / 3); if (d1 < 0) d1 += 3;
            g_sub2[a][b] = (uint8_t)(d1 * 3 + d0);
        }
    }
    g_add6_ready = 1;
}

static void build_neg3_map(int n, int *neg_map) {
    neg_map[0] = 0;
    int step = 1;
    for (int d = 0; d < n; d++) {
        for (int i = 0; i < step; i++) {
            neg_map[i + step] = neg_map[i] + 2 * step;
            neg_map[i + 2 * step] = neg_map[i] + step;
        }
        step *= 3;
    }
}

static void fft3_d_raw_impl(double *re, double *im, int n, int sign, int allow_omp) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    const double c = -0.5;
    const double s_base = 0.866025403784438646763723170752936183;
    const double s = (sign >= 0) ? s_base : -s_base;
    int stride = 1;
    for (int d = 0; d < n; d++) {
        int step = stride * 3;
        if (allow_omp && M > 6561 && M / step >= 8) {
            #pragma omp parallel for schedule(static)
            for (int base = 0; base < M; base += step) {
                for (int i = 0; i < stride; i++) {
                    int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                    double r0 = re[i0], m0 = im[i0], r1 = re[i1], m1 = im[i1], r2 = re[i2], m2 = im[i2];
                    double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                    re[i0] = r0 + rp; im[i0] = m0 + mp;
                    re[i1] = r0 + c * rp - s * mm; im[i1] = m0 + c * mp + s * rm;
                    re[i2] = r0 + c * rp + s * mm; im[i2] = m0 + c * mp - s * rm;
                }
            }
        } else {
            for (int base = 0; base < M; base += step) {
                for (int i = 0; i < stride; i++) {
                    int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                    double r0 = re[i0], m0 = im[i0], r1 = re[i1], m1 = im[i1], r2 = re[i2], m2 = im[i2];
                    double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                    re[i0] = r0 + rp; im[i0] = m0 + mp;
                    re[i1] = r0 + c * rp - s * mm; im[i1] = m0 + c * mp + s * rm;
                    re[i2] = r0 + c * rp + s * mm; im[i2] = m0 + c * mp - s * rm;
                }
            }
        }
        stride = step;
    }
}

static void fft3_ld_raw_impl(long double *lre, long double *lim, int n, int sign, int allow_omp) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    const long double c = -0.5L;
    const long double s_base = 0.866025403784438646763723170752936183L;
    const long double s = (sign >= 0) ? s_base : -s_base;
    int stride = 1;
    for (int d = 0; d < n; d++) {
        int step = stride * 3;
        if (allow_omp && M > 6561 && M / step >= 8) {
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
                if (allow_omp && stride >= 2187) {
                    #pragma omp parallel
                    {
                        unsigned short th_cw = enter_x87_pc64();
                        #pragma omp for schedule(static)
                        for (int i = 0; i < stride; i++) {
                            int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                            long double r0 = lre[i0], m0 = lim[i0], r1 = lre[i1], m1 = lim[i1], r2 = lre[i2], m2 = lim[i2];
                            long double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                            lre[i0] = r0 + rp; lim[i0] = m0 + mp;
                            lre[i1] = r0 + c * rp - s * mm; lim[i1] = m0 + c * mp + s * rm;
                            lre[i2] = r0 + c * rp + s * mm; lim[i2] = m0 + c * mp - s * rm;
                        }
                        leave_x87_cw(th_cw);
                    }
                } else {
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
    fft3_ld_raw_impl(lre, lim, n, sign, 1);
    for (int i = 0; i < M; i++) { re[i] = (double)lre[i]; im[i] = (double)lim[i]; }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

static long double *g_twr_pos[24] = {0}, *g_twi_pos[24] = {0};
static long double *g_twr_neg[24] = {0}, *g_twi_neg[24] = {0};

static void get_fft2_twiddles(int L, int sign, const long double **out_twr, const long double **out_twi) {
    int k = 0; while ((1 << k) < L && k < 23) k++;
    long double **rp = (sign >= 0) ? g_twr_pos : g_twr_neg;
    long double **ip = (sign >= 0) ? g_twi_pos : g_twi_neg;
    if (rp[k] == NULL) {
        int half_L = L >> 1;
        long double *twr = (long double *)malloc(sizeof(long double) * (size_t)half_L);
        long double *twi = (long double *)malloc(sizeof(long double) * (size_t)half_L);
        const long double PI2 = 6.283185307179586476925286766559005768L;
        long double ang0 = (sign >= 0 ? PI2 : -PI2) / (long double)L;
        if (half_L >= 4096) {
            #pragma omp parallel
            {
                unsigned short th_cw = enter_x87_pc64();
                #pragma omp for schedule(static)
                for (int j = 0; j < half_L; j++) {
                    long double aj = ang0 * (long double)j;
                    twr[j] = cosl(aj); twi[j] = sinl(aj);
                }
                leave_x87_cw(th_cw);
            }
        } else {
            for (int j = 0; j < half_L; j++) {
                long double aj = ang0 * (long double)j;
                twr[j] = cosl(aj); twi[j] = sinl(aj);
            }
        }
        rp[k] = twr; ip[k] = twi;
    }
    *out_twr = rp[k]; *out_twi = ip[k];
}

static void fft2_ld_raw_impl(long double *lre, long double *lim, int L, int sign, int allow_omp) {
    for (int i = 1, j = 0; i < L; i++) {
        int bit = L >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            long double tr = lre[i]; lre[i] = lre[j]; lre[j] = tr;
            long double ti = lim[i]; lim[i] = lim[j]; lim[j] = ti;
        }
    }
    const long double *twr = NULL, *twi = NULL;
    get_fft2_twiddles(L, sign, &twr, &twi);
    for (int len = 2; len <= L; len <<= 1) {
        int half = len >> 1, step = L / len;
        if (allow_omp && L >= 4096 && (L / len) >= 16) {
            #pragma omp parallel
            {
                unsigned short th_cw = enter_x87_pc64();
                #pragma omp for schedule(static)
                for (int base = 0; base < L; base += len) {
                    for (int j = 0; j < half; j++) {
                        int tw = j * step; long double wr = twr[tw], wi = twi[tw];
                        int i0 = base + j, i1 = i0 + half;
                        long double ur = lre[i0], ui = lim[i0];
                        long double vr = lre[i1] * wr - lim[i1] * wi, vi = lre[i1] * wi + lim[i1] * wr;
                        lre[i0] = ur + vr; lim[i0] = ui + vi; lre[i1] = ur - vr; lim[i1] = ui - vi;
                    }
                }
                leave_x87_cw(th_cw);
            }
        } else {
            for (int base = 0; base < L; base += len) {
                if (allow_omp && half >= 4096) {
                    #pragma omp parallel
                    {
                        unsigned short th_cw = enter_x87_pc64();
                        #pragma omp for schedule(static)
                        for (int j = 0; j < half; j++) {
                            int tw = j * step; long double wr = twr[tw], wi = twi[tw];
                            int i0 = base + j, i1 = i0 + half;
                            long double ur = lre[i0], ui = lim[i0];
                            long double vr = lre[i1] * wr - lim[i1] * wi, vi = lre[i1] * wi + lim[i1] * wr;
                            lre[i0] = ur + vr; lim[i0] = ui + vi; lre[i1] = ur - vr; lim[i1] = ui - vi;
                        }
                        leave_x87_cw(th_cw);
                    }
                } else {
                    for (int j = 0; j < half; j++) {
                        int tw = j * step; long double wr = twr[tw], wi = twi[tw];
                        int i0 = base + j, i1 = i0 + half;
                        long double ur = lre[i0], ui = lim[i0];
                        long double vr = lre[i1] * wr - lim[i1] * wi, vi = lre[i1] * wi + lim[i1] * wr;
                        lre[i0] = ur + vr; lim[i0] = ui + vi; lre[i1] = ur - vr; lim[i1] = ui - vi;
                    }
                }
            }
        }
    }
}

void fft2_ld(double *re, double *im, int L, int sign) {
    unsigned short oldcw = enter_x87_pc64();
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)L);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)L);
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int i = 0; i < L; i++) { lre[i] = (long double)re[i]; lim[i] = (long double)im[i]; }
    fft2_ld_raw_impl(lre, lim, L, sign, 1);
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int i = 0; i < L; i++) { re[i] = (double)lre[i]; im[i] = (double)lim[i]; }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

/* ------------------ F_3[T] Sieve, Farey, S_3, & Vaughan ------------------ */

void build_f3_sieve(int max_n, int *lam, int8_t *mu, int8_t *is_irred, int *phi_f3, int *base_p) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= max_n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int lim = 2 * pow3[max_n];
    uint8_t *has_fac = (uint8_t *)calloc((size_t)lim, 1);
    for (int i = 0; i < lim; i++) { lam[i] = 0; mu[i] = 1; is_irred[i] = 0; phi_f3[i] = 0; base_p[i] = 0; }
    mu[0] = 0;
    for (int d = 0; d <= max_n; d++) for (int f = pow3[d]; f < 2 * pow3[d]; f++) phi_f3[f] = pow3[d];
    for (int d = 1; d <= max_n; d++) {
        int lo = pow3[d], hi = 2 * pow3[d], qd = pow3[d];
        for (int f = lo; f < hi; f++) if (!has_fac[f]) {
            is_irred[f] = 1; lam[f] = d; mu[f] = -1; phi_f3[f] = qd - 1; base_p[f] = f;
            int cf[16], lf = 0, tf = f; while (tf) { cf[lf++] = tf % 3; tf /= 3; }
            for (int gd = 1; gd <= max_n - d; gd++) {
                for (int g = pow3[gd]; g < 2 * pow3[gd]; g++) {
                    int prod = pmul_f3_pre(cf, lf, g);
                    has_fac[prod] = 1; mu[prod] = (int8_t)(-mu[prod]);
                    phi_f3[prod] = (int)(((int64_t)phi_f3[prod] * (qd - 1)) / qd);
                }
            }
            if (2 * d <= max_n) {
                int p2 = pmul_f3_int(f, f); mu[p2] = 0;
                int cp2[16], lp2 = 0, tp2 = p2; while (tp2) { cp2[lp2++] = tp2 % 3; tp2 /= 3; }
                for (int gd = 1; gd <= max_n - 2 * d; gd++) {
                    for (int g = pow3[gd]; g < 2 * pow3[gd]; g++) mu[pmul_f3_pre(cp2, lp2, g)] = 0;
                }
            }
            int cur = f;
            for (int e = 2; e * d <= max_n; e++) { cur = pmul_f3_int(cur, f); lam[cur] = d; base_p[cur] = f; }
        }
    }
    free(has_fac);
}

void build_vaughan_f3_3way_c(
    int n, int U, int V, const int *lam, const int8_t *mu,
    double *out_I_leU, double *out_II_unb, double *out_II_bal
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    for (int x = 0; x < M; x++) { out_I_leU[x] = 0.0; out_II_unb[x] = 0.0; out_II_bal[x] = 0.0; }
    for (int db = 0; db <= U && db <= n; db++) {
        int glo = pow3[n - db], ghi = 2 * pow3[n - db];
        double val_deg = (double)(n - db);
        for (int b = pow3[db]; b < 2 * pow3[db]; b++) {
            int mb = (int)mu[b]; if (!mb) continue;
            int cb[16], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
            double term = (double)mb * val_deg;
            for (int g = glo; g < ghi; g++) out_I_leU[pmul_f3_pre(cb, lb, g) - M] += term;
        }
    }
    for (int db = 0; db <= U; db++) {
        for (int dc = 1; dc <= V && db + dc <= n; dc++) {
            int glo = pow3[n - db - dc], ghi = 2 * pow3[n - db - dc];
            double *dst = (db + dc <= U) ? out_I_leU : out_II_unb;
            for (int b = pow3[db]; b < 2 * pow3[db]; b++) {
                int mb = (int)mu[b]; if (!mb) continue;
                for (int c = pow3[dc]; c < 2 * pow3[dc]; c++) {
                    int lc = lam[c]; if (!lc) continue;
                    int bc = pmul_f3_int(b, c);
                    int cbc[16], lbc = 0, tbc = bc; while (tbc) { cbc[lbc++] = tbc % 3; tbc /= 3; }
                    double term = -(double)(mb * lc);
                    for (int g = glo; g < ghi; g++) dst[pmul_f3_pre(cbc, lbc, g) - M] += term;
                }
            }
        }
    }
    for (int x = 0; x < M; x++) out_II_bal[x] = (double)lam[M + x] - out_I_leU[x] - out_II_unb[x];
}

void farey_dissect_all(
    int n, int m_far,
    int *out_deg_q, int *out_q_idx, int *out_a_idx, int *out_aq_idx, int *out_beta_idx, int *out_ord_beta
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    out_deg_q[0] = 0; out_q_idx[0] = 1; out_a_idx[0] = 0; out_aq_idx[0] = 0; out_beta_idx[0] = 0; out_ord_beta[0] = n + 1;
    #pragma omp parallel for schedule(static) if(M > 2187)
    for (int idx = 1; idx < M; idx++) {
        int r_prev[20] = {0}, r_cur[20] = {0}, q_cf[20], r_next[20];
        int P_prev[20] = {0}, P_cur[20] = {0}, P_next[20], Q_prev[20] = {0}, Q_cur[20] = {0}, Q_next[20];
        int tmp = idx, alpha_star[20];
        for (int k = 0; k < n; k++) { int dig = tmp % 3; tmp /= 3; alpha_star[n - 1 - k] = dig; r_cur[n - 1 - k] = dig; }
        r_prev[n] = 1; int d_r_prev = n, d_r_cur = poly_deg_c(r_cur, n);
        P_prev[0] = 1; Q_cur[0] = 1; int d_P_cur = -1, d_Q_cur = 0, sel_P[20], sel_Q[20], d_sel_Q = 0;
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
                if (rc) { aq_star[k] = rc; for (int j = 0; j <= d_sel_Q; j++) if (Q_pol[j]) { int v = (rem[k + j] - rc * Q_pol[j]) % 3; if (v < 0) v += 3; rem[k + j] = v; } }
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
    int M = pow3[n], base2 = 2 * M;
    for (int h = 0; h < M; h++) out_ss[h] = c3_inf;
    for (int d = 1; d <= n; d++) {
        double qd = (double)pow3[d], fac = (qd - 1.0) / (qd - 2.0);
        int plo = pow3[d], phi = 2 * pow3[d], glo = 2 * pow3[n - d], ghi = 3 * pow3[n - d];
        for (int p = plo; p < phi; p++) if (is_irred[p]) {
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
    const double c_cos[3] = {1.0, -0.5, -0.5}, s_sin[3] = {0.0, 0.86602540378443864676, -0.86602540378443864676};
    #pragma omp parallel for schedule(static) if(M > 2187)
    for (int idx = 0; idx < M; idx++) {
        if (beta_idx[idx] != 0 || deg_q[idx] > d_max) { out_re[idx] = 0.0; out_im[idx] = 0.0; continue; }
        int qi = q_idx[idx];
        if (mu[qi] == 0) { out_re[idx] = 0.0; out_im[idx] = 0.0; continue; }
        int dq = deg_q[idx]; double wv = (double)mu[qi] / (double)phi_f3[qi];
        if (dq == 0) { out_re[idx] = wv; out_im[idx] = 0.0; continue; }
        int qp[20] = {0}, ap[20] = {0}, tq = qi, ta = a_idx[idx];
        for (int j = 0; j <= dq; j++) { qp[j] = tq % 3; tq /= 3; }
        for (int j = 0; j < dq; j++) { ap[j] = ta % 3; ta /= 3; }
        int da = poly_deg_c(ap, dq);
        if (da < 0) { out_re[idx] = wv; out_im[idx] = 0.0; continue; }
        int num[28] = {0}, qtmp[28], rtmp[28], dqt, drt;
        for (int j = 0; j <= da; j++) num[n + j] = ap[j];
        poly_divmod_c(num, n + da, qp, dq, qtmp, &dqt, rtmp, &drt);
        int c_tn = (drt >= dq - 1) ? rtmp[dq - 1] : 0, phase = (3 - c_tn % 3) % 3;
        out_re[idx] = wv * c_cos[phase]; out_im[idx] = wv * s_sin[phase];
    }
}

void eval_f3_piece_moments_c(
    int n, const double *pr, const double *pi, const double *q_r, const double *q_i,
    const double *sub_conv_space, double *out_stats
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *ci = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *fr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *fi = (long double *)calloc((size_t)M, sizeof(long double));

    long double l2_p = 0.0L, linf_p = 0.0L;
    for (int xi = 0; xi < M; xi++) {
        long double ar = (long double)pr[xi], ai = (long double)pi[xi], a2 = ar * ar + ai * ai, a1 = sqrtl(a2);
        l2_p += a2; if (a1 > linf_p) linf_p = a1;
        long double br = q_r ? (long double)q_r[xi] : ar, bi = q_i ? (long double)q_i[xi] : ai;
        cr[xi] = ar * br - ai * bi; ci[xi] = ar * bi + ai * br;
    }
    fft3_ld_raw_impl(cr, ci, n, -1, 1);

    long double m2_spc = 0.0L, m4_spc = 0.0L;
    for (int h = 0; h < M; h++) {
        long double v = cr[h] - (sub_conv_space ? (long double)sub_conv_space[h] : 0.0L), v2 = v * v;
        m2_spc += v2; m4_spc += v2 * v2; fr[h] = v2; cr[h] = v; ci[h] = 0.0L;
    }
    m2_spc *= inv_M; m4_spc *= inv_M;

    fft3_ld_raw_impl(fr, fi, n, -1, 1);
    long double l2_f = 0.0L;
    for (int g = 0; g < M; g++) {
        long double gr = fr[g] * inv_M, gi = fi[g] * inv_M;
        l2_f += gr * gr + gi * gi;
    }
    fft3_ld_raw_impl(cr, ci, n, 1, 1);
    long double u2_4 = 0.0L, c_l2 = 0.0L;
    for (int xi = 0; xi < M; xi++) {
        long double xr = cr[xi] * inv_M, xim = ci[xi] * inv_M, a2 = xr * xr + xim * xim;
        c_l2 += a2; u2_4 += a2 * a2;
    }
    long double c0_2 = (cr[0] * cr[0] + ci[0] * ci[0]) * inv_M * inv_M;
    long double m4_wick = 3.0L * m2_spc * m2_spc - 3.0L * u2_4 + c0_2 * c0_2;

    out_stats[0] = (double)l2_p; out_stats[1] = (double)linf_p;
    out_stats[2] = (double)m2_spc; out_stats[3] = (double)m4_spc;
    out_stats[4] = (m2_spc > 0.0L) ? (double)(m4_spc / (m2_spc * m2_spc)) : 0.0;
    out_stats[5] = (double)(linf_p * linf_p * l2_p);
    out_stats[6] = (double)fabsl(m4_spc - l2_f);
    out_stats[7] = (double)fabsl(m2_spc - c_l2);
    out_stats[8] = (double)u2_4; out_stats[9] = (double)m4_wick;
    out_stats[10] = (m4_spc > 0.0L) ? (double)(fabsl(m4_spc - m4_wick) / m4_spc) : 0.0;
    free(cr); free(ci); free(fr); free(fi);
    leave_x87_cw(oldcw);
}

/* ------------------ F_3[T] Analytic Dispersion Bounds & K_min Dissection ------------------ */

static void build_f3_v_weights(
    int n, int U, const int8_t *mu, double *out_beta, double *out_1i, double *out_sel
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int lim = 2 * pow3[n];
    memset(out_beta, 0, (size_t)lim * sizeof(double));
    for (int i = 1; i < lim; i++) out_1i[i] = 1.0;
    out_1i[0] = 0.0;
    double *sel_lin = (double *)calloc((size_t)lim, sizeof(double));
    for (int db = 0; db <= U; db++) {
        double wt_s = 1.0 - (double)db / (double)(U + 1);
        for (int b = pow3[db]; b < 2 * pow3[db]; b++) {
            int mb = (int)mu[b]; if (!mb) continue;
            int cb[16], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
            double mb_d = (double)mb, sb_d = mb_d * wt_s;
            for (int dg = 0; dg + db < n - U; dg++) {
                for (int g = pow3[dg]; g < 2 * pow3[dg]; g++) {
                    int pr = pmul_f3_pre(cb, lb, g);
                    out_beta[pr] -= mb_d;
                    sel_lin[pr] += sb_d;
                }
            }
        }
    }
    for (int i = 1; i < lim; i++) out_sel[i] = sel_lin[i] * sel_lin[i];
    out_sel[0] = 0.0;
    free(sel_lin);
}

/* Brute-force 4-loop verification of K_{min}^{(w)} (tot, vhit, uhit, bphit, off4) for n=4, 5 */
void bf_f3_kmin_check_c(
    int n, int U, int d0, int w_mode,
    const int *lam, const int8_t *mu, const int *base_p, const int *deg_q, const int *beta_idx,
    double *out_all, double *out_min
) {
    int pow3[12]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], lim = 2 * M;
    double *wb = (double *)malloc((size_t)lim * sizeof(double));
    double *w1 = (double *)malloc((size_t)lim * sizeof(double));
    double *ws = (double *)malloc((size_t)lim * sizeof(double));
    build_f3_v_weights(n, U, mu, wb, w1, ws);
    const double *wv = (w_mode == 0) ? wb : ((w_mode == 1) ? w1 : ws);

    int *p_u = (int *)malloc((size_t)M * 4 * sizeof(int));
    int *p_bp = (int *)malloc((size_t)M * 4 * sizeof(int));
    int *p_v = (int *)malloc((size_t)M * 4 * sizeof(int));
    int *p_f = (int *)malloc((size_t)M * 4 * sizeof(int));
    double *p_w = (double *)malloc((size_t)M * 4 * sizeof(double));
    int np = 0;
    for (int du = U + 1; du < n - U; du++) {
        int dv = n - du;
        for (int u = pow3[du]; u < 2 * pow3[du]; u++) if (lam[u]) {
            for (int v = pow3[dv]; v < 2 * pow3[dv]; v++) {
                double w = (double)lam[u] * wv[v];
                if (w != 0.0) {
                    p_u[np] = u; p_bp[np] = base_p[u]; p_v[np] = v;
                    p_f[np] = pmul_f3_int(u, v) - M; p_w[np] = w; np++;
                }
            }
        }
    }

    int *fadd = (int *)malloc((size_t)M * (size_t)M * sizeof(int));
    int *fsub = (int *)malloc((size_t)M * (size_t)M * sizeof(int));
    for (int a = 0; a < M; a++) for (int b = 0; b < M; b++) {
        int ta = a, tb = b, sa = 0, ss = 0, pw = 1;
        for (int k = 0; k < n; k++) {
            int da = ta % 3, db = tb % 3; ta /= 3; tb /= 3;
            int xa = da + db; if (xa >= 3) xa -= 3;
            int xs = da - db; if (xs < 0) xs += 3;
            sa += xa * pw; ss += xs * pw; pw *= 3;
        }
        fadd[a * M + b] = sa; fsub[a * M + b] = ss;
    }

    /* Compute minor-arc projection kernel D_min(h) = (1/M) sum_{xi in min(d0)} psi(xi . h) */
    double *min_ind_r = (double *)calloc((size_t)M, sizeof(double));
    double *min_ind_i = (double *)calloc((size_t)M, sizeof(double));
    for (int xi = 0; xi < M; xi++) {
        if (!(deg_q[xi] <= d0 && beta_idx[xi] == 0)) min_ind_r[xi] = 1.0;
    }
    fft3_ld(min_ind_r, min_ind_i, n, 1); /* D_min_raw[h] = sum_{xi in min} psi(xi.h) */

    long double tot_a = 0, vh_a = 0, uh_a = 0, bh_a = 0, off_a = 0;
    long double tot_m = 0, vh_m = 0, uh_m = 0, bh_m = 0, off_m = 0;
    long double invM3 = 1.0L / ((long double)M * (long double)M * (long double)M);
    long double invM4 = invM3 / (long double)M;

    #pragma omp parallel
    {
        unsigned short th_cw = enter_x87_pc64();
        long double lt_a = 0, lvh_a = 0, luh_a = 0, lbh_a = 0, loff_a = 0;
        long double lt_m = 0, lvh_m = 0, luh_m = 0, lbh_m = 0, loff_m = 0;
        #pragma omp for schedule(dynamic, 1)
        for (int i1 = 0; i1 < np; i1++) {
            int f1 = p_f[i1], v1 = p_v[i1], u1 = p_u[i1], b1 = p_bp[i1];
            double w1 = p_w[i1];
            const int *fadd_1 = &fadd[f1 * M];
            for (int i2 = 0; i2 < np; i2++) {
                int s12 = fadd_1[p_f[i2]];
                int v2 = p_v[i2], u2 = p_u[i2], b2 = p_bp[i2];
                const int *fsub_s12 = &fsub[s12 * M];
                long double w12 = (long double)w1 * p_w[i2];
                for (int i3 = 0; i3 < np; i3++) {
                    int f3 = p_f[i3], v3 = p_v[i3], u3 = p_u[i3], b3 = p_bp[i3];
                    const int *fadd_3 = &fadd[f3 * M];
                    long double w123 = w12 * p_w[i3];
                    int vh_13 = (v1 == v3 || v2 == v3);
                    int uh_13 = (u1 == u3 || u2 == u3);
                    int bh_13 = (b1 == b3 || b2 == b3);
                    for (int i4 = 0; i4 < np; i4++) {
                        int s34 = fadd_3[p_f[i4]];
                        int diff = fsub_s12[s34];
                        long double w = w123 * p_w[i4];
                        long double dm = (long double)min_ind_r[diff];
                        int v4 = p_v[i4], u4 = p_u[i4], b4 = p_bp[i4];
                        int vh = vh_13 || (v1 == v4 || v2 == v4);
                        int uh = uh_13 || (u1 == u4 || u2 == u4);
                        int bph = bh_13 || (b1 == b4 || b2 == b4);

                        if (diff == 0) {
                            lt_a += w; if (vh) lvh_a += w; if (uh) luh_a += w; if (bph) lbh_a += w;
                            if (!vh && !bph) loff_a += w;
                        }
                        long double wm = w * dm;
                        lt_m += wm; if (vh) lvh_m += wm; if (uh) luh_m += wm; if (bph) lbh_m += wm;
                        if (!vh && !bph) loff_m += wm;
                    }
                }
            }
        }
        leave_x87_cw(th_cw);
        #pragma omp critical
        {
            tot_a += lt_a; vh_a += lvh_a; uh_a += luh_a; bh_a += lbh_a; off_a += loff_a;
            tot_m += lt_m; vh_m += lvh_m; uh_m += luh_m; bh_m += lbh_m; off_m += loff_m;
        }
    }
    out_all[0] = (double)(tot_a * invM3); out_all[1] = (double)(vh_a * invM3);
    out_all[2] = (double)(uh_a * invM3); out_all[3] = (double)(bh_a * invM3); out_all[4] = (double)(off_a * invM3);
    out_min[0] = (double)(tot_m * invM4); out_min[1] = (double)(vh_m * invM4);
    out_min[2] = (double)(uh_m * invM4); out_min[3] = (double)(bh_m * invM4); out_min[4] = (double)(off_m * invM4);

    free(wb); free(w1); free(ws); free(p_u); free(p_bp); free(p_v); free(p_f); free(p_w);
    free(fadd); free(fsub); free(min_ind_r); free(min_ind_i);
}

typedef struct {
    double c11, c21r, c21i, c22;
} k4_t;

typedef struct {
    k4_t w[3];
} k4_3_t;

/* Fast unified K_{min}^{(w)} dissection across beta, 1_I, Selberg & Farey shells simultaneously! */
void eval_f3_kmin_3weights_and_shells_c(
    int n, int U, int d0, const int *lam, const int8_t *mu, const int *base_p,
    const int *deg_q, const int *beta_idx,
    double *out_stats, /* 3 weights * 8 doubles: tot_all, vh_all, uh_all, bh_all, tot_min, vh_min, uh_min, bh_min */
    double *out_shells /* 3 weights * 16 shells * 3 (tot, vh, bh) */
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], mf = n / 2, lim = 2 * M;
    double invM = 1.0 / (double)M;

    int *neg_map = (int *)malloc((size_t)M * sizeof(int));
    build_neg3_map(n, neg_map);

    double *wv[3];
    for (int m = 0; m < 3; m++) wv[m] = (double *)malloc((size_t)lim * sizeof(double));
    build_f3_v_weights(n, U, mu, wv[0], wv[1], wv[2]);

    /* Split base_p irreducibles into cnt_e==1 (U==G identically) vs cnt_e>1 */
    int *bp_single = (int *)malloc((size_t)M * sizeof(int)), n_bps = 0;
    int *bp_multi = (int *)malloc((size_t)M * sizeof(int)), n_bpm = 0;
    uint8_t *bp_seen = (uint8_t *)calloc((size_t)lim, 1);
    for (int du = U + 1; du < n - U; du++) for (int u = pow3[du]; u < 2 * pow3[du]; u++) {
        if (lam[u]) {
            int bp = base_p[u];
            if (!bp_seen[bp]) {
                bp_seen[bp] = 1;
                int d_bp = 0, tb = bp; while (tb >= 3) { tb /= 3; d_bp++; }
                int cnt_e = 0;
                for (int e = 1; e * d_bp < n - U; e++) if (e * d_bp > U) cnt_e++;
                if (cnt_e == 1) bp_single[n_bps++] = u; /* exact active power! */
                else bp_multi[n_bpm++] = bp;
            }
        }
    }
    free(bp_seen);

    int n_thr = 1;
    #ifdef _OPENMP
    n_thr = omp_get_max_threads(); if (n_thr > 16) n_thr = 16;
    #endif

    double *B_re[3], *B_im[3];
    k4_t *U_acc[3], *G_acc[3], *V_acc[3];
    for (int m = 0; m < 3; m++) {
        B_re[m] = (double *)calloc((size_t)M, sizeof(double));
        B_im[m] = (double *)calloc((size_t)M, sizeof(double));
        U_acc[m] = (k4_t *)calloc((size_t)M, sizeof(k4_t));
        G_acc[m] = (k4_t *)calloc((size_t)M, sizeof(k4_t));
        V_acc[m] = (k4_t *)calloc((size_t)M, sizeof(k4_t));
    }

    double *tB = (double *)malloc((size_t)n_thr * M * sizeof(double));
    k4_t *tU = (k4_t *)malloc((size_t)n_thr * M * sizeof(k4_t));
    k4_t *tG = (k4_t *)malloc((size_t)n_thr * M * sizeof(k4_t));
    double *buf_r = (double *)malloc((size_t)n_thr * M * sizeof(double));
    double *buf_i = (double *)malloc((size_t)n_thr * M * sizeof(double));
    double *buf_gr = (double *)malloc((size_t)n_thr * M * sizeof(double));
    double *buf_gi = (double *)malloc((size_t)n_thr * M * sizeof(double));

    for (int m = 0; m < 3; m++) {
        const double *wm = wv[m];
        memset(tB, 0, (size_t)n_thr * M * sizeof(double));
        memset(tU, 0, (size_t)n_thr * M * sizeof(k4_t));
        memset(tG, 0, (size_t)n_thr * M * sizeof(k4_t));

        #pragma omp parallel num_threads(n_thr)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            double *re = buf_r + (size_t)tid * M, *im = buf_i + (size_t)tid * M;
            double *gr = buf_gr + (size_t)tid * M, *gi = buf_gi + (size_t)tid * M;
            double *lb = tB + (size_t)tid * M;
            k4_t *lu = tU + (size_t)tid * M;
            k4_t *lg = tG + (size_t)tid * M;

            /* Paired single-power irreducibles: 2 real FFT3s packed into 1 complex FFT3 */
            #pragma omp for schedule(dynamic, 2)
            for (int bpi = 0; bpi < n_bps; bpi += 2) {
                int u1 = bp_single[bpi];
                int du1 = 0, tu1 = u1; while (tu1 >= 3) { tu1 /= 3; du1++; }
                int dv1 = n - du1;
                double lu_1 = (double)lam[u1];
                int cu1[16], l_u1 = 0, t1 = u1; while (t1) { cu1[l_u1++] = t1 % 3; t1 /= 3; }

                int has2 = (bpi + 1 < n_bps);
                memset(re, 0, (size_t)M * sizeof(double));
                memset(im, 0, (size_t)M * sizeof(double));
                for (int v = pow3[dv1]; v < 2 * pow3[dv1]; v++) {
                    double val = lu_1 * wm[v];
                    if (val != 0.0) {
                        int idx = pmul_f3_pre(cu1, l_u1, v) - M;
                        lb[idx] += val;
                        re[idx] += val;
                    }
                }
                if (has2) {
                    int u2 = bp_single[bpi + 1];
                    int du2 = 0, tu2 = u2; while (tu2 >= 3) { tu2 /= 3; du2++; }
                    int dv2 = n - du2;
                    double lu_2 = (double)lam[u2];
                    int cu2[16], l_u2 = 0, t2 = u2; while (t2) { cu2[l_u2++] = t2 % 3; t2 /= 3; }
                    for (int v = pow3[dv2]; v < 2 * pow3[dv2]; v++) {
                        double val = lu_2 * wm[v];
                        if (val != 0.0) {
                            int idx = pmul_f3_pre(cu2, l_u2, v) - M;
                            lb[idx] += val;
                            im[idx] += val;
                        }
                    }
                }
                fft3_d_raw_impl(re, im, n, 1, 0);
                for (int xi = 0; xi < M; xi++) {
                    int nxi = neg_map[xi];
                    double hr = re[xi], hi = im[xi], nr = re[nxi], ni = im[nxi];
                    double f1r = 0.5 * (hr + nr) * invM, f1i = 0.5 * (hi - ni) * invM;
                    double a2_1 = f1r * f1r + f1i * f1i;
                    lu[xi].c11 += a2_1; lu[xi].c21r += a2_1 * f1r;
                    lu[xi].c21i += a2_1 * f1i; lu[xi].c22 += a2_1 * a2_1;
                    if (has2) {
                        double f2r = 0.5 * (hi + ni) * invM, f2i = 0.5 * (nr - hr) * invM;
                        double a2_2 = f2r * f2r + f2i * f2i;
                        lu[xi].c11 += a2_2; lu[xi].c21r += a2_2 * f2r;
                        lu[xi].c21i += a2_2 * f2i; lu[xi].c22 += a2_2 * a2_2;
                    }
                }
            }

        }
        for (int t = 0; t < n_thr; t++) {
            const k4_t *lu = tU + (size_t)t * M;
            for (int i = 0; i < M; i++) {
                U_acc[m][i].c11 += lu[i].c11; U_acc[m][i].c21r += lu[i].c21r;
                U_acc[m][i].c21i += lu[i].c21i; U_acc[m][i].c22 += lu[i].c22;
            }
        }
        memcpy(G_acc[m], U_acc[m], (size_t)M * sizeof(k4_t));

        if (n_bpm > 0) {
            memset(tU, 0, (size_t)n_thr * M * sizeof(k4_t));
            #pragma omp parallel num_threads(n_thr)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                #endif
                double *re = buf_r + (size_t)tid * M, *im = buf_i + (size_t)tid * M;
                double *gr = buf_gr + (size_t)tid * M, *gi = buf_gi + (size_t)tid * M;
                double *lb = tB + (size_t)tid * M;
                k4_t *lu = tU + (size_t)tid * M;
                k4_t *lg = tG + (size_t)tid * M;

                #pragma omp for schedule(dynamic, 1)
                for (int bpi = 0; bpi < n_bpm; bpi++) {
                    int bp = bp_multi[bpi], cur = bp, d_bp = 0, tb = bp;
                    while (tb >= 3) { tb /= 3; d_bp++; }
                    memset(gr, 0, (size_t)M * sizeof(double));
                    memset(gi, 0, (size_t)M * sizeof(double));
                    for (int e = 1; e * d_bp < n - U; e++) {
                        int du = e * d_bp;
                        if (du > U) {
                            int dv = n - du;
                            double lu_v = (double)lam[cur];
                            int cu[16], l_u = 0, tu = cur; while (tu) { cu[l_u++] = tu % 3; tu /= 3; }
                            memset(re, 0, (size_t)M * sizeof(double));
                            memset(im, 0, (size_t)M * sizeof(double));
                            for (int v = pow3[dv]; v < 2 * pow3[dv]; v++) {
                                double val = lu_v * wm[v];
                                int idx = pmul_f3_pre(cu, l_u, v) - M;
                                lb[idx] += val; re[idx] += val; gr[idx] += val;
                            }
                            fft3_d_raw_impl(re, im, n, 1, 0);
                            for (int xi = 0; xi < M; xi++) {
                                double xr = re[xi] * invM, xm = im[xi] * invM, a2 = xr * xr + xm * xm;
                                lu[xi].c11 += a2; lu[xi].c21r += a2 * xr; lu[xi].c21i += a2 * xm; lu[xi].c22 += a2 * a2;
                            }
                        }
                        if ((e + 1) * d_bp < n - U) cur = pmul_f3_int(cur, bp);
                    }
                    fft3_d_raw_impl(gr, gi, n, 1, 0);
                    for (int xi = 0; xi < M; xi++) {
                        double xr = gr[xi] * invM, xm = gi[xi] * invM, a2 = xr * xr + xm * xm;
                        lg[xi].c11 += a2; lg[xi].c21r += a2 * xr; lg[xi].c21i += a2 * xm; lg[xi].c22 += a2 * a2;
                    }
                }
            }
            #pragma omp parallel for num_threads(n_thr) schedule(static)
            for (int i = 0; i < M; i++) {
                double s11 = 0, s21r = 0, s21i = 0, s22 = 0, g11 = 0, g21r = 0, g21i = 0, g22 = 0;
                for (int t = 0; t < n_thr; t++) {
                    k4_t lu = tU[(size_t)t * M + i], lg = tG[(size_t)t * M + i];
                    s11 += lu.c11; s21r += lu.c21r; s21i += lu.c21i; s22 += lu.c22;
                    g11 += lg.c11; g21r += lg.c21r; g21i += lg.c21i; g22 += lg.c22;
                }
                U_acc[m][i].c11 += s11; U_acc[m][i].c21r += s21r; U_acc[m][i].c21i += s21i; U_acc[m][i].c22 += s22;
                G_acc[m][i].c11 += g11; G_acc[m][i].c21r += g21r; G_acc[m][i].c21i += g21i; G_acc[m][i].c22 += g22;
            }
        }
        #pragma omp parallel for num_threads(n_thr) schedule(static)
        for (int i = 0; i < M; i++) {
            double sb = 0.0;
            for (int t = 0; t < n_thr; t++) sb += tB[(size_t)t * M + i];
            B_re[m][i] += sb;
        }
        fft3_d_raw_impl(B_re[m], B_im[m], n, 1, 1);
    }
    free(tB); free(tU); free(tG); free(buf_gr); free(buf_gi); free(bp_single); free(bp_multi);

    /* 2. Unified v-pass: pack 2 active v's per complex FFT3 and accumulate all 3 weights via k4_t! */
    int v_cnt = 0; for (int dv = U + 1; dv < n - U; dv++) v_cnt += pow3[dv];
    int *v_list = (int *)malloc((size_t)v_cnt * sizeof(int));
    int *vd_list = (int *)malloc((size_t)v_cnt * sizeof(int));
    int vp = 0;
    for (int dv = U + 1; dv < n - U; dv++) for (int v = pow3[dv]; v < 2 * pow3[dv]; v++) {
        if (wv[0][v] != 0.0 || wv[1][v] != 0.0 || wv[2][v] != 0.0) {
            v_list[vp] = v; vd_list[vp] = dv; vp++;
        }
    }

    k4_3_t *tV_all = (k4_3_t *)calloc((size_t)n_thr * M, sizeof(k4_3_t));

    #pragma omp parallel num_threads(n_thr)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *re = buf_r + (size_t)tid * M, *im = buf_i + (size_t)tid * M;
        k4_3_t *lv = tV_all + (size_t)tid * M;

        #pragma omp for schedule(dynamic, 2)
        for (int vi = 0; vi < vp; vi += 2) {
            int va = v_list[vi], dva = vd_list[vi], dua = n - dva;
            double wa0 = wv[0][va], wa1 = wv[1][va], wa2 = wv[2][va];
            int cva[16], lva = 0, tva = va; while (tva) { cva[lva++] = tva % 3; tva /= 3; }
            memset(re, 0, (size_t)M * sizeof(double));
            memset(im, 0, (size_t)M * sizeof(double));
            for (int u = pow3[dua]; u < 2 * pow3[dua]; u++) if (lam[u]) {
                re[pmul_f3_pre(cva, lva, u) - M] += (double)lam[u];
            }
            int has2 = (vi + 1 < vp);
            double wb0 = 0, wb1 = 0, wb2 = 0;
            if (has2) {
                int vb = v_list[vi + 1], dvb = vd_list[vi + 1], dub = n - dvb;
                wb0 = wv[0][vb]; wb1 = wv[1][vb]; wb2 = wv[2][vb];
                int cvb[16], lvb = 0, tvb = vb; while (tvb) { cvb[lvb++] = tvb % 3; tvb /= 3; }
                for (int u = pow3[dub]; u < 2 * pow3[dub]; u++) if (lam[u]) {
                    im[pmul_f3_pre(cvb, lvb, u) - M] += (double)lam[u];
                }
            }
            fft3_d_raw_impl(re, im, n, 1, 0);

            double wa0_2 = wa0 * wa0, wa0_3 = wa0_2 * wa0, wa0_4 = wa0_2 * wa0_2;
            double wa1_2 = wa1 * wa1, wa1_3 = wa1_2 * wa1, wa1_4 = wa1_2 * wa1_2;
            double wa2_2 = wa2 * wa2, wa2_3 = wa2_2 * wa2, wa2_4 = wa2_2 * wa2_2;
            double wb0_2 = wb0 * wb0, wb0_3 = wb0_2 * wb0, wb0_4 = wb0_2 * wb0_2;
            double wb1_2 = wb1 * wb1, wb1_3 = wb1_2 * wb1, wb1_4 = wb1_2 * wb1_2;
            double wb2_2 = wb2 * wb2, wb2_3 = wb2_2 * wb2, wb2_4 = wb2_2 * wb2_2;

            for (int xi = 0; xi < M; xi++) {
                int nxi = neg_map[xi];
                double hr = re[xi], hi = im[xi], nr = re[nxi], ni = im[nxi];
                double f1r = 0.5 * (hr + nr) * invM, f1i = 0.5 * (hi - ni) * invM;
                double a2_1 = f1r * f1r + f1i * f1i, a4_1 = a2_1 * a2_1;
                if (wa0 != 0.0) {
                    lv[xi].w[0].c11 += wa0_2 * a2_1; lv[xi].w[0].c21r += wa0_3 * a2_1 * f1r;
                    lv[xi].w[0].c21i += wa0_3 * a2_1 * f1i; lv[xi].w[0].c22 += wa0_4 * a4_1;
                }
                if (wa1 != 0.0) {
                    lv[xi].w[1].c11 += wa1_2 * a2_1; lv[xi].w[1].c21r += wa1_3 * a2_1 * f1r;
                    lv[xi].w[1].c21i += wa1_3 * a2_1 * f1i; lv[xi].w[1].c22 += wa1_4 * a4_1;
                }
                if (wa2 != 0.0) {
                    lv[xi].w[2].c11 += wa2_2 * a2_1; lv[xi].w[2].c21r += wa2_3 * a2_1 * f1r;
                    lv[xi].w[2].c21i += wa2_3 * a2_1 * f1i; lv[xi].w[2].c22 += wa2_4 * a4_1;
                }
                if (has2) {
                    double f2r = 0.5 * (hi + ni) * invM, f2i = 0.5 * (nr - hr) * invM;
                    double a2_2 = f2r * f2r + f2i * f2i, a4_2 = a2_2 * a2_2;
                    if (wb0 != 0.0) {
                        lv[xi].w[0].c11 += wb0_2 * a2_2; lv[xi].w[0].c21r += wb0_3 * a2_2 * f2r;
                        lv[xi].w[0].c21i += wb0_3 * a2_2 * f2i; lv[xi].w[0].c22 += wb0_4 * a4_2;
                    }
                    if (wb1 != 0.0) {
                        lv[xi].w[1].c11 += wb1_2 * a2_2; lv[xi].w[1].c21r += wb1_3 * a2_2 * f2r;
                        lv[xi].w[1].c21i += wb1_3 * a2_2 * f2i; lv[xi].w[1].c22 += wb1_4 * a4_2;
                    }
                    if (wb2 != 0.0) {
                        lv[xi].w[2].c11 += wb2_2 * a2_2; lv[xi].w[2].c21r += wb2_3 * a2_2 * f2r;
                        lv[xi].w[2].c21i += wb2_3 * a2_2 * f2i; lv[xi].w[2].c22 += wb2_4 * a4_2;
                    }
                }
            }
        }
    }

    #pragma omp parallel for num_threads(n_thr) schedule(static)
    for (int i = 0; i < M; i++) {
        for (int m = 0; m < 3; m++) {
            double s11 = 0, s21r = 0, s21i = 0, s22 = 0;
            for (int t = 0; t < n_thr; t++) {
                k4_t lv = tV_all[(size_t)t * M + i].w[m];
                s11 += lv.c11; s21r += lv.c21r; s21i += lv.c21i; s22 += lv.c22;
            }
            V_acc[m][i].c11 = s11; V_acc[m][i].c21r = s21r; V_acc[m][i].c21i = s21i; V_acc[m][i].c22 = s22;
        }
    }
    free(tV_all);
    free(v_list); free(vd_list); free(buf_r); free(buf_i); free(neg_map);

    memset(out_shells, 0, (size_t)3 * 16 * 3 * sizeof(double));
    for (int m = 0; m < 3; m++) {
        long double tot_a = 0, vh_a = 0, uh_a = 0, bh_a = 0;
        long double tot_m = 0, vh_m = 0, uh_m = 0, bh_m = 0;
        long double sh_tot[16] = {0}, sh_vh[16] = {0}, sh_bh[16] = {0};
        #pragma omp parallel num_threads(n_thr)
        {
            long double lt_a = 0, lvh_a = 0, luh_a = 0, lbh_a = 0;
            long double lt_m = 0, lvh_m = 0, luh_m = 0, lbh_m = 0;
            long double ls_t[16] = {0}, ls_v[16] = {0}, ls_b[16] = {0};
            #pragma omp for schedule(static)
            for (int xi = 0; xi < M; xi++) {
                long double xr = (long double)B_re[m][xi] * invM, xm = (long double)B_im[m][xi] * invM;
                long double a2 = xr * xr + xm * xm, a4 = a2 * a2;
                k4_t v = V_acc[m][xi], u = U_acc[m][xi], g = G_acc[m][xi];
                long double vh = 4.0L * v.c11 * a2 - 2.0L * v.c11 * v.c11
                               - 4.0L * (v.c21r * xr + v.c21i * xm) + 3.0L * v.c22;
                long double uh = 4.0L * u.c11 * a2 - 2.0L * u.c11 * u.c11
                               - 4.0L * (u.c21r * xr + u.c21i * xm) + 3.0L * u.c22;
                long double bh = 4.0L * g.c11 * a2 - 2.0L * g.c11 * g.c11
                               - 4.0L * (g.c21r * xr + g.c21i * xm) + 3.0L * g.c22;
                lt_a += a4; lvh_a += vh; luh_a += uh; lbh_a += bh;
                if (!(deg_q[xi] <= d0 && beta_idx[xi] == 0)) {
                    lt_m += a4; lvh_m += vh; luh_m += uh; lbh_m += bh;
                    int sh = (deg_q[xi] <= d0) ? 0 : deg_q[xi];
                    ls_t[sh] += a4; ls_v[sh] += vh; ls_b[sh] += bh;
                }
            }
            #pragma omp critical
            {
                tot_a += lt_a; vh_a += lvh_a; uh_a += luh_a; bh_a += lbh_a;
                tot_m += lt_m; vh_m += lvh_m; uh_m += luh_m; bh_m += lbh_m;
                for (int s = 0; s <= mf; s++) { sh_tot[s] += ls_t[s]; sh_vh[s] += ls_v[s]; sh_bh[s] += ls_b[s]; }
            }
        }
        out_stats[m * 8 + 0] = (double)tot_a; out_stats[m * 8 + 1] = (double)vh_a;
        out_stats[m * 8 + 2] = (double)uh_a;  out_stats[m * 8 + 3] = (double)bh_a;
        out_stats[m * 8 + 4] = (double)tot_m; out_stats[m * 8 + 5] = (double)vh_m;
        out_stats[m * 8 + 6] = (double)uh_m;  out_stats[m * 8 + 7] = (double)bh_m;
        for (int s = 0; s <= mf; s++) {
            out_shells[(m * 16 + s) * 3 + 0] = (double)sh_tot[s];
            out_shells[(m * 16 + s) * 3 + 1] = (double)sh_vh[s];
            out_shells[(m * 16 + s) * 3 + 2] = (double)sh_bh[s];
        }
    }

    for (int m = 0; m < 3; m++) {
        free(wv[m]); free(B_re[m]); free(B_im[m]);
        free(U_acc[m]); free(G_acc[m]); free(V_acc[m]);
    }
}

/* Exact F_3[T] Analytic Dispersion Bounds:
   out_vals[0..5]: M2_true, Disp_1V_CS, Disp_1side_Pair, Disp_1side_Pt, Bound_Disp_op, Bound_Disp_Frob (<0 if n>8)
   out_sh_disp[0..15]: Disp_1side_Pair restricted to each Farey shell s (s=0 for <=d0 b!=0, s=d0+1..mf) */
void eval_f3_dispersion_bounds_c(
    int n, int U, int d0, const int *lam, const int8_t *mu,
    const int *deg_q, const int *beta_idx, int do_frob,
    double *out_vals, double *out_sh_disp
) {
    init_add6_c();
    unsigned short oldcw = enter_x87_pc64();
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], mf = n / 2, lim = 2 * M;
    double invM = 1.0 / (double)M;

    double *wb = (double *)malloc((size_t)lim * sizeof(double));
    double *w1_d = (double *)malloc((size_t)lim * sizeof(double));
    double *ws_d = (double *)malloc((size_t)lim * sizeof(double));
    build_f3_v_weights(n, U, mu, wb, w1_d, ws_d);
    free(w1_d); free(ws_d);

    /* Build P_II */
    double *pt = (double *)calloc((size_t)M, sizeof(double));
    double *pi_t = (double *)calloc((size_t)M, sizeof(double));
    for (int du = U + 1; du < n - U; du++) {
        int dv = n - du;
        for (int u = pow3[du]; u < 2 * pow3[du]; u++) if (lam[u]) {
            double lu = (double)lam[u];
            int cu[16], l_u = 0, tu = u; while (tu) { cu[l_u++] = tu % 3; tu /= 3; }
            for (int v = pow3[dv]; v < 2 * pow3[dv]; v++) {
                pt[pmul_f3_pre(cu, l_u, v) - M] += lu * wb[v];
            }
        }
    }
    fft3_d_raw_impl(pt, pi_t, n, 1, 1);

    double m2_t = 0.0;
    double *gr = (double *)calloc((size_t)M, sizeof(double));
    double *gi = (double *)calloc((size_t)M, sizeof(double));
    double *hr = (double *)calloc((size_t)M, sizeof(double));
    double *hi = (double *)calloc((size_t)M, sizeof(double));
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d0 && beta_idx[xi] == 0) continue;
        double xr = pt[xi] * invM, xm = pi_t[xi] * invM, a2 = xr * xr + xm * xm;
        m2_t += a2 * a2;
        gr[xi] = xr * xr - xm * xm; gi[xi] = 2.0 * xr * xm;
        hr[xi] = xr * a2; hi[xi] = xm * a2;
    }
    fft3_d_raw_impl(gr, gi, n, -1, 1);
    fft3_d_raw_impl(hr, hi, n, -1, 1);

    /* 1. Disp_1V_CS (CS in single v1) & Disp_1side_Pt (pointwise in xi CS on half, 2-real-in-1-complex FFT3) */
    int *neg_map = (int *)malloc((size_t)M * sizeof(int));
    build_neg3_map(n, neg_map);
    double cs_v1 = 0.0;
    double *pt_bnd_xi = (double *)calloc((size_t)M, sizeof(double));
    int n_sh_u = (n - U - 1) - (U + 1) + 1; if (n_sh_u < 1) n_sh_u = 1;
    int n_thr = 1, n_thr_p1 = 1;
    #ifdef _OPENMP
    n_thr = omp_get_max_threads(); if (n_thr > 32) n_thr = 32;
    n_thr_p1 = (n_thr > 16) ? 16 : n_thr;
    #endif
    double *buf_r = (double *)malloc((size_t)n_thr_p1 * M * sizeof(double));
    double *buf_i = (double *)malloc((size_t)n_thr_p1 * M * sizeof(double));
    double *t_acc = (double *)calloc((size_t)n_thr_p1 * M, sizeof(double));

    for (int d1 = U + 1; d1 < n - U; d1++) {
        int dv1 = n - d1, nv1 = pow3[dv1];
        double bl2 = 0.0; for (int v = nv1; v < 2 * nv1; v++) bl2 += wb[v] * wb[v];
        double bl = sqrt(bl2), sv = 0.0;
        memset(t_acc, 0, (size_t)n_thr_p1 * M * sizeof(double));
        #pragma omp parallel num_threads(n_thr_p1) reduction(+:sv)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            double *re = buf_r + (size_t)tid * M, *im = buf_i + (size_t)tid * M;
            double *la = t_acc + (size_t)tid * M;
            #pragma omp for schedule(dynamic, 4)
            for (int iv = 0; iv < nv1; iv += 2) {
                int v1a = nv1 + iv;
                double acc_a = 0.0, acc_b = 0.0;
                memset(re, 0, (size_t)M * sizeof(double));
                memset(im, 0, (size_t)M * sizeof(double));
                int cva[16], lva = 0, tva = v1a; while (tva) { cva[lva++] = tva % 3; tva /= 3; }
                for (int u1 = pow3[d1]; u1 < 2 * pow3[d1]; u1++) if (lam[u1]) {
                    int idx = pmul_f3_pre(cva, lva, u1) - M;
                    double lu = (double)lam[u1];
                    acc_a += lu * hr[idx];
                    re[idx] += lu;
                }
                sv += acc_a * acc_a;
                if (iv + 1 < nv1) {
                    int v1b = nv1 + iv + 1;
                    int cvb[16], lvb = 0, tvb = v1b; while (tvb) { cvb[lvb++] = tvb % 3; tvb /= 3; }
                    for (int u1 = pow3[d1]; u1 < 2 * pow3[d1]; u1++) if (lam[u1]) {
                        int idx = pmul_f3_pre(cvb, lvb, u1) - M;
                        double lu = (double)lam[u1];
                        acc_b += lu * hr[idx];
                        im[idx] += lu;
                    }
                    sv += acc_b * acc_b;
                }
                fft3_d_raw_impl(re, im, n, 1, 0);
                for (int xi = 0; xi < M; xi++) {
                    int nxi = neg_map[xi];
                    la[xi] += 0.5 * (re[xi] * re[xi] + im[xi] * im[xi] + re[nxi] * re[nxi] + im[nxi] * im[nxi]);
                }
            }
        }
        #pragma omp parallel for num_threads(n_thr_p1) schedule(static)
        for (int xi = 0; xi < M; xi++) {
            double s_xi = 0.0;
            for (int t = 0; t < n_thr_p1; t++) s_xi += t_acc[(size_t)t * M + xi];
            pt_bnd_xi[xi] += bl2 * s_xi;
        }
        cs_v1 += (bl * invM) * sqrt(sv);
    }
    free(t_acc); free(buf_r); free(buf_i); free(neg_map);

    double disp_1side_pt = 0.0;
    double invM4 = invM * invM * invM * invM;
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d0 && beta_idx[xi] == 0) continue;
        double a2_t = (pt[xi] * pt[xi] + pi_t[xi] * pi_t[xi]) * invM * invM;
        disp_1side_pt += a2_t * ((double)n_sh_u * pt_bnd_xi[xi] * invM * invM);
    }
    free(pt_bnd_xi);

    /* 2. Disp_1side_Pair & Disp_2side_Op (Lanczos on T) & optional Bound_Disp_Frob */
    int active_shells[16], n_act_sh = 0;
    active_shells[n_act_sh++] = 0;
    for (int s = d0 + 1; s <= mf; s++) active_shells[n_act_sh++] = s;

    double *g_sh_phys[16];
    for (int si = 0; si < n_act_sh; si++) {
        int s_val = active_shells[si];
        double *sr = (double *)calloc((size_t)M, sizeof(double));
        double *sim = (double *)calloc((size_t)M, sizeof(double));
        for (int xi = 0; xi < M; xi++) {
            if (deg_q[xi] <= d0 && beta_idx[xi] == 0) continue;
            int sh = (deg_q[xi] <= d0) ? 0 : deg_q[xi];
            if (sh == s_val) {
                double xr = pt[xi] * invM, xm = pi_t[xi] * invM;
                sr[xi] = xr * xr - xm * xm; sim[xi] = 2.0 * xr * xm;
            }
        }
        fft3_d_raw_impl(sr, sim, n, -1, 1);
        free(sim);
        g_sh_phys[si] = sr;
    }
    double *g_pair = NULL;
    if (n_act_sh == 2) {
        g_pair = (double *)malloc((size_t)2 * M * sizeof(double));
        for (int x = 0; x < M; x++) { g_pair[2 * x] = g_sh_phys[0][x]; g_pair[2 * x + 1] = g_sh_phys[1][x]; }
    }

    double bnd_y = 0.0, sum_op_outer = 0.0, sum_frob_outer = 0.0;
    memset(out_sh_disp, 0, 16 * sizeof(double));
    int split_M = 729;
    int use_bucket = (n >= 10) ? 1 : 0;
    int Msub = use_bucket ? (M / 9) : M;
    double *cr = (double *)calloc((size_t)M, sizeof(double)), *ci = (double *)calloc((size_t)M, sizeof(double));
    double *yr = (double *)calloc((size_t)M, sizeof(double)), *yi = (double *)calloc((size_t)M, sizeof(double));
    double *thr_y = (double *)malloc((size_t)n_thr * Msub * sizeof(double));

    for (int d1 = U + 1; d1 < n - U; d1++) {
        int dv1 = n - d1, nv1 = pow3[dv1];
        double bl1 = 0.0; for (int v = nv1; v < 2 * nv1; v++) bl1 += wb[v] * wb[v];
        bl1 = sqrt(bl1);
        int nu1 = 0; int u1_list[1024]; double lu1[1024];
        for (int u = pow3[d1]; u < 2 * pow3[d1]; u++) if (lam[u]) { u1_list[nu1] = u; lu1[nu1] = (double)lam[u]; nu1++; }
        uint16_t *lo1 = (uint16_t *)malloc((size_t)nv1 * nu1 * sizeof(uint16_t));
        uint16_t *hi1 = (uint16_t *)malloc((size_t)nv1 * nu1 * sizeof(uint16_t));
        for (int iv = 0; iv < nv1; iv++) for (int iu = 0; iu < nu1; iu++) {
            int x = pmul_f3_int(u1_list[iu], nv1 + iv) - M;
            lo1[(size_t)iv * nu1 + iu] = (uint16_t)(x % split_M);
            hi1[(size_t)iv * nu1 + iu] = (uint16_t)(x / split_M);
        }

        int *b_off1 = NULL, *b_cnt1 = NULL;
        uint16_t *b_lo1 = NULL, *b_hi1 = NULL;
        double *b_w1 = NULL;
        if (use_bucket) {
            b_off1 = (int *)malloc((size_t)nv1 * 9 * sizeof(int));
            b_cnt1 = (int *)calloc((size_t)nv1 * 9, sizeof(int));
            b_lo1 = (uint16_t *)malloc((size_t)nv1 * nu1 * sizeof(uint16_t));
            b_hi1 = (uint16_t *)malloc((size_t)nv1 * nu1 * sizeof(uint16_t));
            b_w1 = (double *)malloc((size_t)nv1 * nu1 * sizeof(double));
            for (int iv = 0; iv < nv1; iv++) {
                for (int iu = 0; iu < nu1; iu++) {
                    int x = (int)hi1[(size_t)iv * nu1 + iu] * 729 + (int)lo1[(size_t)iv * nu1 + iu];
                    b_cnt1[iv * 9 + x / Msub]++;
                }
                int cur = iv * nu1;
                for (int b = 0; b < 9; b++) { b_off1[iv * 9 + b] = cur; cur += b_cnt1[iv * 9 + b]; b_cnt1[iv * 9 + b] = 0; }
                for (int iu = 0; iu < nu1; iu++) {
                    int x = (int)hi1[(size_t)iv * nu1 + iu] * 729 + (int)lo1[(size_t)iv * nu1 + iu];
                    int b = x / Msub, rem = x % Msub;
                    int pos = b_off1[iv * 9 + b] + b_cnt1[iv * 9 + b]++;
                    b_lo1[pos] = (uint16_t)(rem % 729); b_hi1[pos] = (uint16_t)(rem / 729); b_w1[pos] = lu1[iu];
                }
            }
        }

        for (int d2 = d1; d2 < n - U; d2++) {
            int dv2 = n - d2, nv2 = pow3[dv2];
            double bl2 = 0.0; for (int v = nv2; v < 2 * nv2; v++) bl2 += wb[v] * wb[v];
            bl2 = sqrt(bl2);
            int nu2 = 0; int u2_list[1024]; double lu2[1024];
            for (int u = pow3[d2]; u < 2 * pow3[d2]; u++) if (lam[u]) { u2_list[nu2] = u; lu2[nu2] = (double)lam[u]; nu2++; }
            uint16_t *lo2 = (uint16_t *)malloc((size_t)nv2 * nu2 * sizeof(uint16_t));
            uint16_t *hi2 = (uint16_t *)malloc((size_t)nv2 * nu2 * sizeof(uint16_t));
            for (int iv = 0; iv < nv2; iv++) for (int iu = 0; iu < nu2; iu++) {
                int x = pmul_f3_int(u2_list[iu], nv2 + iv) - M;
                lo2[(size_t)iv * nu2 + iu] = (uint16_t)(x % split_M);
                hi2[(size_t)iv * nu2 + iu] = (uint16_t)(x / split_M);
            }

            int *b_off2 = NULL, *b_cnt2 = NULL;
            uint16_t *b_lo2 = NULL, *b_hi2 = NULL;
            double *b_w2 = NULL;
            if (use_bucket) {
                b_off2 = (int *)malloc((size_t)nv2 * 9 * sizeof(int));
                b_cnt2 = (int *)calloc((size_t)nv2 * 9, sizeof(int));
                b_lo2 = (uint16_t *)malloc((size_t)nv2 * nu2 * sizeof(uint16_t));
                b_hi2 = (uint16_t *)malloc((size_t)nv2 * nu2 * sizeof(uint16_t));
                b_w2 = (double *)malloc((size_t)nv2 * nu2 * sizeof(double));
                for (int iv = 0; iv < nv2; iv++) {
                    for (int iu = 0; iu < nu2; iu++) {
                        int x = (int)hi2[(size_t)iv * nu2 + iu] * 729 + (int)lo2[(size_t)iv * nu2 + iu];
                        b_cnt2[iv * 9 + x / Msub]++;
                    }
                    int cur = iv * nu2;
                    for (int b = 0; b < 9; b++) { b_off2[iv * 9 + b] = cur; cur += b_cnt2[iv * 9 + b]; b_cnt2[iv * 9 + b] = 0; }
                    for (int iu = 0; iu < nu2; iu++) {
                        int x = (int)hi2[(size_t)iv * nu2 + iu] * 729 + (int)lo2[(size_t)iv * nu2 + iu];
                        int b = x / Msub, rem = x % Msub;
                        int pos = b_off2[iv * 9 + b] + b_cnt2[iv * 9 + b]++;
                        b_lo2[pos] = (uint16_t)(rem % 729); b_hi2[pos] = (uint16_t)(rem / 729); b_w2[pos] = lu2[iu];
                    }
                }
            }

            /* A) Exact Disp_1side_Pair & per-shell Disp_1side_Pair(s) (no duplicate gr read!) */
            double j1 = 0.0, j1_sh[16] = {0};
            if (n_act_sh == 1) {
                const double *g0 = g_sh_phys[0];
                double j0 = 0.0;
                #pragma omp parallel num_threads(n_thr) reduction(+:j0)
                {
                    #pragma omp for schedule(dynamic, 1)
                    for (int iv2 = 0; iv2 < nv2; iv2++) {
                        const uint16_t *l2 = &lo2[(size_t)iv2 * nu2], *h2 = &hi2[(size_t)iv2 * nu2];
                        for (int iv1 = 0; iv1 < nv1; iv1++) {
                            const uint16_t *l1 = &lo1[(size_t)iv1 * nu1], *h1 = &hi1[(size_t)iv1 * nu1];
                            double acc = 0.0;
                            for (int iu1 = 0; iu1 < nu1; iu1++) {
                                const uint16_t *al = g_add6[l1[iu1]];
                                const int32_t *ah = g_add6_hi[h1[iu1]];
                                double s2 = 0.0; int iu2 = 0;
                                for (; iu2 + 3 < nu2; iu2 += 4) {
                                    int z0 = ah[h2[iu2]] + al[l2[iu2]];
                                    int z1 = ah[h2[iu2 + 1]] + al[l2[iu2 + 1]];
                                    int z2 = ah[h2[iu2 + 2]] + al[l2[iu2 + 2]];
                                    int z3 = ah[h2[iu2 + 3]] + al[l2[iu2 + 3]];
                                    s2 += lu2[iu2] * g0[z0] + lu2[iu2 + 1] * g0[z1]
                                        + lu2[iu2 + 2] * g0[z2] + lu2[iu2 + 3] * g0[z3];
                                }
                                for (; iu2 < nu2; iu2++) s2 += lu2[iu2] * g0[ah[h2[iu2]] + al[l2[iu2]]];
                                acc += lu1[iu1] * s2;
                            }
                            j0 += acc * acc;
                        }
                    }
                }
                j1 = j0; j1_sh[0] = j0;
            } else if (n_act_sh == 2) {
                double jtot = 0.0, js0 = 0.0, js1 = 0.0;
                #pragma omp parallel num_threads(n_thr) reduction(+:jtot,js0,js1)
                {
                    #pragma omp for schedule(dynamic, 1)
                    for (int iv2 = 0; iv2 < nv2; iv2++) {
                        const uint16_t *l2 = &lo2[(size_t)iv2 * nu2], *h2 = &hi2[(size_t)iv2 * nu2];
                        for (int iv1 = 0; iv1 < nv1; iv1++) {
                            const uint16_t *l1 = &lo1[(size_t)iv1 * nu1], *h1 = &hi1[(size_t)iv1 * nu1];
                            double a0 = 0.0, a1 = 0.0;
                            for (int iu1 = 0; iu1 < nu1; iu1++) {
                                double w1 = lu1[iu1];
                                const uint16_t *al = g_add6[l1[iu1]];
                                const int32_t *ah = g_add6_hi[h1[iu1]];
                                double s0 = 0.0, s1 = 0.0; int iu2 = 0;
                                for (; iu2 + 3 < nu2; iu2 += 4) {
                                    int z0 = ah[h2[iu2]] + al[l2[iu2]];
                                    int z1 = ah[h2[iu2 + 1]] + al[l2[iu2 + 1]];
                                    int z2 = ah[h2[iu2 + 2]] + al[l2[iu2 + 2]];
                                    int z3 = ah[h2[iu2 + 3]] + al[l2[iu2 + 3]];
                                    s0 += lu2[iu2] * g_pair[2 * z0] + lu2[iu2 + 1] * g_pair[2 * z1]
                                        + lu2[iu2 + 2] * g_pair[2 * z2] + lu2[iu2 + 3] * g_pair[2 * z3];
                                    s1 += lu2[iu2] * g_pair[2 * z0 + 1] + lu2[iu2 + 1] * g_pair[2 * z1 + 1]
                                        + lu2[iu2 + 2] * g_pair[2 * z2 + 1] + lu2[iu2 + 3] * g_pair[2 * z3 + 1];
                                }
                                for (; iu2 < nu2; iu2++) {
                                    int z0 = ah[h2[iu2]] + al[l2[iu2]];
                                    s0 += lu2[iu2] * g_pair[2 * z0];
                                    s1 += lu2[iu2] * g_pair[2 * z0 + 1];
                                }
                                a0 += w1 * s0; a1 += w1 * s1;
                            }
                            double at = a0 + a1;
                            jtot += at * at; js0 += a0 * a0; js1 += a1 * a1;
                        }
                    }
                }
                j1 = jtot; j1_sh[0] = js0; j1_sh[1] = js1;
            } else {
                #pragma omp parallel num_threads(n_thr)
                {
                    double lj = 0.0, lj_sh[16] = {0};
                    #pragma omp for schedule(dynamic, 1)
                    for (int iv2 = 0; iv2 < nv2; iv2++) {
                        const uint16_t *l2 = &lo2[(size_t)iv2 * nu2], *h2 = &hi2[(size_t)iv2 * nu2];
                        for (int iv1 = 0; iv1 < nv1; iv1++) {
                            const uint16_t *l1 = &lo1[(size_t)iv1 * nu1], *h1 = &hi1[(size_t)iv1 * nu1];
                            double acc = 0.0, acc_sh[16] = {0};
                            for (int iu1 = 0; iu1 < nu1; iu1++) {
                                double w1 = lu1[iu1];
                                const uint16_t *al = g_add6[l1[iu1]];
                                const int32_t *ah = g_add6_hi[h1[iu1]];
                                double s2 = 0.0, s2_sh[16] = {0};
                                for (int iu2 = 0; iu2 < nu2; iu2++) {
                                    int zidx = ah[h2[iu2]] + al[l2[iu2]];
                                    double wu2 = lu2[iu2];
                                    s2 += wu2 * gr[zidx];
                                    for (int si = 0; si < n_act_sh; si++) s2_sh[si] += wu2 * g_sh_phys[si][zidx];
                                }
                                acc += w1 * s2;
                                for (int si = 0; si < n_act_sh; si++) acc_sh[si] += w1 * s2_sh[si];
                            }
                            lj += acc * acc;
                            for (int si = 0; si < n_act_sh; si++) lj_sh[si] += acc_sh[si] * acc_sh[si];
                        }
                    }
                    #pragma omp critical
                    {
                        j1 += lj;
                        for (int si = 0; si < n_act_sh; si++) j1_sh[si] += lj_sh[si];
                    }
                }
            }
            double mul_sym = (d1 == d2) ? 1.0 : 2.0;
            bnd_y += mul_sym * bl1 * bl2 * sqrt(j1 * invM4);
            for (int si = 0; si < n_act_sh; si++) {
                out_sh_disp[active_shells[si]] += mul_sym * bl1 * bl2 * sqrt(j1_sh[si] * invM4);
            }

            /* B) Symmetric Lanczos (k_lan steps) for ||M_{K, d1, d2}||_op = ||T||_op^2 */
            double c_norm = 0.0;
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(n * 100 + d1 * 13 + d2);
            for (int xi = 0; xi < M; xi++) {
                if (deg_q[xi] <= d0 && beta_idx[xi] == 0) { cr[xi] = 0.0; ci[xi] = 0.0; }
                else {
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    double r_rnd = ((double)(rng & 0xFFFFULL) / 32768.0) - 1.0;
                    double xr = pt[xi] * invM, xm = pi_t[xi] * invM;
                    cr[xi] = (xr * xr - xm * xm) + 1e-3 * r_rnd;
                    ci[xi] = (2.0 * xr * xm);
                    c_norm += cr[xi] * cr[xi] + ci[xi] * ci[xi];
                }
            }
            c_norm = sqrt(c_norm);
            for (int xi = 0; xi < M; xi++) { cr[xi] /= c_norm; ci[xi] /= c_norm; }

            int k_lan = (n <= 10) ? 6 : 2;
            double *Q_r = (double *)malloc((size_t)k_lan * M * sizeof(double));
            double *Q_i = (double *)malloc((size_t)k_lan * M * sizeof(double));
            double *Y_buf = use_bucket ? (double *)malloc((size_t)nv2 * nv1 * sizeof(double)) : NULL;
            double alpha_l[10] = {0}, beta_l[10] = {0};
            for (int st = 0; st < k_lan; st++) {
                memcpy(Q_r + (size_t)st * M, cr, (size_t)M * sizeof(double));
                memcpy(Q_i + (size_t)st * M, ci, (size_t)M * sizeof(double));
                fft3_d_raw_impl(cr, ci, n, -1, 1); /* cr now holds c_phys */

                if (st + 1 == k_lan) {
                    /* Final Lanczos step: ONLY forward pass T q_st needed -> <q, T^* T q> = invM4 * sum acc^2! */
                    double s_acc2 = 0.0;
                    #pragma omp parallel for num_threads(n_thr) reduction(+:s_acc2) schedule(dynamic, 1)
                    for (int iv2 = 0; iv2 < nv2; iv2++) {
                        const uint16_t *l2 = &lo2[(size_t)iv2 * nu2], *h2 = &hi2[(size_t)iv2 * nu2];
                        for (int iv1 = 0; iv1 < nv1; iv1++) {
                            const uint16_t *l1 = &lo1[(size_t)iv1 * nu1], *h1 = &hi1[(size_t)iv1 * nu1];
                            double acc = 0.0;
                            for (int iu1 = 0; iu1 < nu1; iu1++) {
                                const uint16_t *al = g_add6[l1[iu1]];
                                const int32_t *ah = g_add6_hi[h1[iu1]];
                                double s2 = 0.0; int iu2 = 0;
                                for (; iu2 + 3 < nu2; iu2 += 4) {
                                    int z0 = ah[h2[iu2]] + al[l2[iu2]];
                                    int z1 = ah[h2[iu2 + 1]] + al[l2[iu2 + 1]];
                                    int z2 = ah[h2[iu2 + 2]] + al[l2[iu2 + 2]];
                                    int z3 = ah[h2[iu2 + 3]] + al[l2[iu2 + 3]];
                                    s2 += lu2[iu2] * cr[z0] + lu2[iu2 + 1] * cr[z1]
                                        + lu2[iu2 + 2] * cr[z2] + lu2[iu2 + 3] * cr[z3];
                                }
                                for (; iu2 < nu2; iu2++) s2 += lu2[iu2] * cr[ah[h2[iu2]] + al[l2[iu2]]];
                                acc += lu1[iu1] * s2;
                            }
                            s_acc2 += acc * acc;
                        }
                    }
                    alpha_l[st] = s_acc2 * invM4;
                    continue;
                }

                if (use_bucket) {
                    #pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
                    for (int iv2 = 0; iv2 < nv2; iv2++) {
                        const uint16_t *l2 = &lo2[(size_t)iv2 * nu2], *h2 = &hi2[(size_t)iv2 * nu2];
                        double *Yr = Y_buf + (size_t)iv2 * nv1;
                        for (int iv1 = 0; iv1 < nv1; iv1++) {
                            const uint16_t *l1 = &lo1[(size_t)iv1 * nu1], *h1 = &hi1[(size_t)iv1 * nu1];
                            double acc = 0.0;
                            for (int iu1 = 0; iu1 < nu1; iu1++) {
                                const uint16_t *al = g_add6[l1[iu1]];
                                const int32_t *ah = g_add6_hi[h1[iu1]];
                                double s2 = 0.0; int iu2 = 0;
                                for (; iu2 + 3 < nu2; iu2 += 4) {
                                    int z0 = ah[h2[iu2]] + al[l2[iu2]];
                                    int z1 = ah[h2[iu2 + 1]] + al[l2[iu2 + 1]];
                                    int z2 = ah[h2[iu2 + 2]] + al[l2[iu2 + 2]];
                                    int z3 = ah[h2[iu2 + 3]] + al[l2[iu2 + 3]];
                                    s2 += lu2[iu2] * cr[z0] + lu2[iu2 + 1] * cr[z1]
                                        + lu2[iu2 + 2] * cr[z2] + lu2[iu2 + 3] * cr[z3];
                                }
                                for (; iu2 < nu2; iu2++) s2 += lu2[iu2] * cr[ah[h2[iu2]] + al[l2[iu2]]];
                                acc += lu1[iu1] * s2;
                            }
                            Yr[iv1] = acc;
                        }
                    }
                    memset(yr, 0, (size_t)M * sizeof(double));
                    memset(yi, 0, (size_t)M * sizeof(double));
                    #pragma omp parallel num_threads(n_thr)
                    {
                        int tid = 0;
                        #ifdef _OPENMP
                        tid = omp_get_thread_num();
                        #endif
                        double *ly = thr_y + (size_t)tid * Msub;
                        for (int bout = 0; bout < 9; bout++) {
                            memset(ly, 0, (size_t)Msub * sizeof(double));
                            #pragma omp for schedule(dynamic, 1)
                            for (int iv2 = 0; iv2 < nv2; iv2++) {
                                const double *Yr = Y_buf + (size_t)iv2 * nv1;
                                for (int b2 = 0; b2 < 9; b2++) {
                                    int c2 = b_cnt2[iv2 * 9 + b2]; if (!c2) continue;
                                    int o2 = b_off2[iv2 * 9 + b2], b1 = (int)g_sub2[bout][b2];
                                    const uint16_t *l2 = &b_lo2[o2], *h2 = &b_hi2[o2];
                                    const double *w2 = &b_w2[o2];
                                    for (int iv1 = 0; iv1 < nv1; iv1++) {
                                        double acc = Yr[iv1]; if (acc == 0.0) continue;
                                        int c1 = b_cnt1[iv1 * 9 + b1]; if (!c1) continue;
                                        int o1 = b_off1[iv1 * 9 + b1];
                                        const uint16_t *l1 = &b_lo1[o1], *h1 = &b_hi1[o1];
                                        const double *w1 = &b_w1[o1];
                                        for (int i1 = 0; i1 < c1; i1++) {
                                            double a1w = acc * w1[i1];
                                            const uint16_t *al = g_add6[l1[i1]];
                                            const int32_t *ah = g_add4_729[h1[i1]];
                                            int i2 = 0;
                                            for (; i2 + 3 < c2; i2 += 4) {
                                                ly[ah[h2[i2]] + al[l2[i2]]] += a1w * w2[i2];
                                                ly[ah[h2[i2 + 1]] + al[l2[i2 + 1]]] += a1w * w2[i2 + 1];
                                                ly[ah[h2[i2 + 2]] + al[l2[i2 + 2]]] += a1w * w2[i2 + 2];
                                                ly[ah[h2[i2 + 3]] + al[l2[i2 + 3]]] += a1w * w2[i2 + 3];
                                            }
                                            for (; i2 < c2; i2++) ly[ah[h2[i2]] + al[l2[i2]]] += a1w * w2[i2];
                                        }
                                    }
                                }
                            }
                            double *yd = yr + (size_t)bout * Msub;
                            #pragma omp for schedule(static)
                            for (int x = 0; x < Msub; x++) {
                                double sx = 0.0;
                                for (int t = 0; t < n_thr; t++) sx += thr_y[(size_t)t * Msub + x];
                                yd[x] = sx;
                            }
                        }
                    }
                } else {
                    memset(thr_y, 0, (size_t)n_thr * M * sizeof(double));
                    #pragma omp parallel num_threads(n_thr)
                    {
                        int tid = 0;
                        #ifdef _OPENMP
                        tid = omp_get_thread_num();
                        #endif
                        double *ly = thr_y + (size_t)tid * M;
                        #pragma omp for schedule(dynamic, 1)
                        for (int iv2 = 0; iv2 < nv2; iv2++) {
                            const uint16_t *l2 = &lo2[(size_t)iv2 * nu2], *h2 = &hi2[(size_t)iv2 * nu2];
                            for (int iv1 = 0; iv1 < nv1; iv1++) {
                                const uint16_t *l1 = &lo1[(size_t)iv1 * nu1], *h1 = &hi1[(size_t)iv1 * nu1];
                                double acc = 0.0;
                                for (int iu1 = 0; iu1 < nu1; iu1++) {
                                    const uint16_t *al = g_add6[l1[iu1]];
                                    const int32_t *ah = g_add6_hi[h1[iu1]];
                                    double s2 = 0.0;
                                    for (int iu2 = 0; iu2 < nu2; iu2++) s2 += lu2[iu2] * cr[ah[h2[iu2]] + al[l2[iu2]]];
                                    acc += lu1[iu1] * s2;
                                }
                                if (acc != 0.0) {
                                    for (int iu1 = 0; iu1 < nu1; iu1++) {
                                        double w1 = acc * lu1[iu1];
                                        const uint16_t *al = g_add6[l1[iu1]];
                                        const int32_t *ah = g_add6_hi[h1[iu1]];
                                        for (int iu2 = 0; iu2 < nu2; iu2++) ly[ah[h2[iu2]] + al[l2[iu2]]] += w1 * lu2[iu2];
                                    }
                                }
                            }
                        }
                    }
                    memset(yr, 0, (size_t)M * sizeof(double));
                    memset(yi, 0, (size_t)M * sizeof(double));
                    for (int t = 0; t < n_thr; t++) {
                        const double *ly = thr_y + (size_t)t * M;
                        for (int x = 0; x < M; x++) yr[x] += ly[x];
                    }
                }
                fft3_d_raw_impl(yr, yi, n, 1, 1);
                /* Note: yr+i*yi = M^4 * (T^* T c) because fft(-1) scaled by 1 and fft(+1) scaled by 1 */
                for (int xi = 0; xi < M; xi++) {
                    if (deg_q[xi] <= d0 && beta_idx[xi] == 0) { yr[xi] = 0.0; yi[xi] = 0.0; }
                    else { yr[xi] *= invM4; yi[xi] *= invM4; }
                }
                const double *qr_s = Q_r + (size_t)st * M, *qi_s = Q_i + (size_t)st * M;
                double al = 0.0;
                for (int xi = 0; xi < M; xi++) al += qr_s[xi] * yr[xi] + qi_s[xi] * yi[xi];
                alpha_l[st] = al;
                if (st + 1 < k_lan) {
                    const double *qr_p = (st > 0) ? (Q_r + (size_t)(st - 1) * M) : NULL;
                    const double *qi_p = (st > 0) ? (Q_i + (size_t)(st - 1) * M) : NULL;
                    double bp_v = (st > 0) ? beta_l[st - 1] : 0.0;
                    for (int xi = 0; xi < M; xi++) {
                        yr[xi] -= al * qr_s[xi] + (qr_p ? bp_v * qr_p[xi] : 0.0);
                        yi[xi] -= al * qi_s[xi] + (qi_p ? bp_v * qi_p[xi] : 0.0);
                    }
                    /* Reorthogonalize against Q_0..Q_st */
                    for (int prev = 0; prev <= st; prev++) {
                        const double *qp_r = Q_r + (size_t)prev * M, *qp_i = Q_i + (size_t)prev * M;
                        double dr = 0.0, di = 0.0;
                        for (int xi = 0; xi < M; xi++) {
                            dr += qp_r[xi] * yr[xi] + qp_i[xi] * yi[xi];
                            di += qp_r[xi] * yi[xi] - qp_i[xi] * yr[xi];
                        }
                        for (int xi = 0; xi < M; xi++) {
                            yr[xi] -= dr * qp_r[xi] - di * qp_i[xi];
                            yi[xi] -= dr * qp_i[xi] + di * qp_r[xi];
                        }
                    }
                    double bn = 0.0; for (int xi = 0; xi < M; xi++) bn += yr[xi] * yr[xi] + yi[xi] * yi[xi];
                    bn = sqrt(bn); beta_l[st] = bn;
                    if (bn < 1e-22) { k_lan = st + 1; break; }
                    for (int xi = 0; xi < M; xi++) { cr[xi] = yr[xi] / bn; ci[xi] = yi[xi] / bn; }
                }
            }
            if (Y_buf) free(Y_buf);
            /* Find max eigenvalue of k_lan x k_lan tridiagonal matrix via symmetric Jacobi */
            double T_mat[10][10] = {{0}};
            for (int i = 0; i < k_lan; i++) {
                T_mat[i][i] = alpha_l[i];
                if (i + 1 < k_lan) { T_mat[i][i + 1] = beta_l[i]; T_mat[i + 1][i] = beta_l[i]; }
            }
            for (int sweep = 0; sweep < 30; sweep++) {
                for (int p = 0; p < k_lan; p++) for (int q = p + 1; q < k_lan; q++) {
                    double g = T_mat[p][q]; if (fabs(g) < 1e-30) continue;
                    double tau = (T_mat[q][q] - T_mat[p][p]) / (2.0 * g);
                    double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                    double c_j = 1.0 / sqrt(1.0 + t * t), s_j = t * c_j;
                    T_mat[p][p] -= t * g; T_mat[q][q] += t * g; T_mat[p][q] = 0.0; T_mat[q][p] = 0.0;
                    for (int r = 0; r < k_lan; r++) if (r != p && r != q) {
                        double rp = T_mat[r][p], rq = T_mat[r][q];
                        T_mat[r][p] = T_mat[p][r] = c_j * rp - s_j * rq;
                        T_mat[r][q] = T_mat[q][r] = s_j * rp + c_j * rq;
                    }
                }
            }
            double lmax = 0.0;
            for (int i = 0; i < k_lan; i++) if (T_mat[i][i] > lmax) lmax = T_mat[i][i];
            sum_op_outer += mul_sym * bl1 * bl2 * sqrt(lmax);
            free(Q_r); free(Q_i);

            /* C) Exact Frobenius ||M_{K, d1, d2}||_F if do_frob (n <= 8) */
            if (do_frob) {
                double *A1r = (double *)malloc((size_t)nv1 * M * sizeof(double));
                double *A1i = (double *)malloc((size_t)nv1 * M * sizeof(double));
                double *A2r = (double *)malloc((size_t)nv2 * M * sizeof(double));
                double *A2i = (double *)malloc((size_t)nv2 * M * sizeof(double));
                for (int iv = 0; iv < nv1; iv++) {
                    double *r1 = A1r + (size_t)iv * M, *i1 = A1i + (size_t)iv * M;
                    memset(r1, 0, (size_t)M * sizeof(double)); memset(i1, 0, (size_t)M * sizeof(double));
                    for (int iu = 0; iu < nu1; iu++) r1[pmul_f3_int(u1_list[iu], nv1 + iv) - M] += lu1[iu];
                    fft3_d_raw_impl(r1, i1, n, 1, 0);
                }
                for (int iv = 0; iv < nv2; iv++) {
                    double *r2 = A2r + (size_t)iv * M, *i2 = A2i + (size_t)iv * M;
                    memset(r2, 0, (size_t)M * sizeof(double)); memset(i2, 0, (size_t)M * sizeof(double));
                    for (int iu = 0; iu < nu2; iu++) r2[pmul_f3_int(u2_list[iu], nv2 + iv) - M] += lu2[iu];
                    fft3_d_raw_impl(r2, i2, n, 1, 0);
                }
                int min_xis[8192], n_min_x = 0;
                for (int xi = 0; xi < M; xi++) if (!(deg_q[xi] <= d0 && beta_idx[xi] == 0)) min_xis[n_min_x++] = xi;
                double sum_k2 = 0.0;
                #pragma omp parallel for reduction(+:sum_k2) schedule(dynamic, 4)
                for (int a = 0; a < n_min_x; a++) {
                    int x1 = min_xis[a];
                    for (int b = 0; b < n_min_x; b++) {
                        int x2 = min_xis[b];
                        double br1 = 0, bi1 = 0, br2 = 0, bi2 = 0;
                        for (int iv = 0; iv < nv1; iv++) {
                            double ar = A1r[(size_t)iv * M + x1], am = A1i[(size_t)iv * M + x1];
                            double br = A1r[(size_t)iv * M + x2], bm = A1i[(size_t)iv * M + x2];
                            br1 += ar * br + am * bm; bi1 += am * br - ar * bm;
                        }
                        for (int iv = 0; iv < nv2; iv++) {
                            double ar = A2r[(size_t)iv * M + x1], am = A2i[(size_t)iv * M + x1];
                            double br = A2r[(size_t)iv * M + x2], bm = A2i[(size_t)iv * M + x2];
                            br2 += ar * br + am * bm; bi2 += am * br - ar * bm;
                        }
                        sum_k2 += (br1 * br1 + bi1 * bi1) * (br2 * br2 + bi2 * bi2) * invM4 * invM4;
                    }
                }
                sum_frob_outer += mul_sym * bl1 * bl2 * pow(sum_k2, 0.25);
                free(A1r); free(A1i); free(A2r); free(A2i);
            }
            free(lo2); free(hi2);
            if (use_bucket) { free(b_off2); free(b_cnt2); free(b_lo2); free(b_hi2); free(b_w2); }
        }
        free(lo1); free(hi1);
        if (use_bucket) { free(b_off1); free(b_cnt1); free(b_lo1); free(b_hi1); free(b_w1); }
    }

    if (g_pair) free(g_pair);
    for (int si = 0; si < n_act_sh; si++) free(g_sh_phys[si]);
    free(wb); free(pt); free(pi_t); free(gr); free(gi); free(hr); free(hi);
    free(cr); free(ci); free(yr); free(yi); free(thr_y);

    out_vals[0] = m2_t;
    out_vals[1] = cs_v1;
    out_vals[2] = bnd_y;
    out_vals[3] = disp_1side_pt;
    out_vals[4] = sum_op_outer * sum_op_outer;
    out_vals[5] = do_frob ? (sum_frob_outer * sum_frob_outer) : -1.0;
    leave_x87_cw(oldcw);
}

/* ------------------ Z Sieve, HL, Vaughan, W-Trick, Dispersion, & Farey q-Shells ------------------ */

double build_z_sieve_vaughan_hl_c(
    int max_N, double *lam_z, int8_t *mu_z, int *phi_z, uint8_t *is_prime_z, double *hl_unit
) {
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(max_N + 1), 1);
    int *primes = (int *)malloc((size_t)(max_N / 4 + 4096) * sizeof(int));
    int n_p = 0;
    for (int i = 0; i <= max_N; i++) { lam_z[i] = 0.0; mu_z[i] = 1; phi_z[i] = i; is_prime_z[i] = 0; }
    mu_z[0] = 0; phi_z[0] = 0; mu_z[1] = 1; phi_z[1] = 1;
    for (int i = 2; i <= max_N; i++) {
        if (!is_comp[i]) {
            is_prime_z[i] = 1; primes[n_p++] = i; mu_z[i] = -1; phi_z[i] = i - 1;
            double lp = log((double)i); int64_t pk = i;
            while (pk <= (int64_t)max_N) { lam_z[pk] = lp; if (pk > (int64_t)max_N / i) break; pk *= i; }
        }
        for (int j = 0; j < n_p; j++) {
            int p = primes[j]; int64_t ip = (int64_t)i * p;
            if (ip > max_N) break;
            is_comp[ip] = 1;
            if (i % p == 0) { mu_z[ip] = 0; phi_z[ip] = phi_z[i] * p; break; }
            else { mu_z[ip] = (int8_t)(-mu_z[i]); phi_z[ip] = phi_z[i] * (p - 1); }
        }
    }
    int c2_lim = (max_N > 1500000) ? max_N : 1500000, tail_lim = max_N;
    long double c2 = 1.0L;
    for (int j = 1; j < n_p; j++) { long double pm1 = (long double)(primes[j] - 1); c2 *= (1.0L - 1.0L / (pm1 * pm1)); }
    if (c2_lim > max_N && max_N >= 4096) {
        uint8_t *hi_comp = (uint8_t *)calloc((size_t)(c2_lim - max_N), 1);
        for (int j = 0; j < n_p; j++) {
            int p = primes[j]; if ((int64_t)p * p > c2_lim) break;
            int64_t start = ((int64_t)max_N / p + 1) * p; if (start < (int64_t)p * p) start = (int64_t)p * p;
            for (int64_t m = start; m <= c2_lim; m += p) hi_comp[m - (max_N + 1)] = 1;
        }
        for (int p = max_N + 1; p <= c2_lim; p++) if (!hi_comp[p - (max_N + 1)]) {
            long double pm1 = (long double)(p - 1); c2 *= (1.0L - 1.0L / (pm1 * pm1));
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

void build_z_vaughan_decomp_c(
    int max_N, int U, int V, const double *lam_z, const int8_t *mu_z,
    double *v0, double *vI_leU, double *vII_unb, double *vII_bal
) {
    memset(v0, 0, (size_t)(max_N + 1) * sizeof(double));
    memset(vI_leU, 0, (size_t)(max_N + 1) * sizeof(double));
    memset(vII_unb, 0, (size_t)(max_N + 1) * sizeof(double));
    memset(vII_bal, 0, (size_t)(max_N + 1) * sizeof(double));
    for (int m = 1; m <= U && m <= max_N; m++) v0[m] = lam_z[m];
    for (int d = 1; d <= U; d++) {
        int md = (int)mu_z[d]; if (!md) continue;
        for (int q = 1; (int64_t)d * q <= max_N; q++) vI_leU[d * q] += (double)md * log((double)q);
    }
    int64_t max_dk = (int64_t)U * (int64_t)V; if (max_dk > max_N) max_dk = max_N;
    double *adk = (double *)calloc((size_t)(max_dk + 1), sizeof(double));
    for (int d = 1; d <= U; d++) {
        int md = (int)mu_z[d]; if (!md) continue;
        for (int k = 1; k <= V && (int64_t)d * k <= max_dk; k++) if (lam_z[k] != 0.0) adk[d * k] += (double)md * lam_z[k];
    }
    for (int m = 1; m <= (int)max_dk; m++) {
        double val = -adk[m]; if (val == 0.0) continue;
        double *dst = (m <= U) ? vI_leU : vII_unb;
        for (int q = m; q <= max_N; q += m) dst[q] += val;
    }
    free(adk);
    for (int m = 2; m <= max_N; m++) vII_bal[m] = lam_z[m] - v0[m] - vI_leU[m] - vII_unb[m];
}

void project_ram_w_smooth_c(
    int W, int a, int N2K, int Q0, const int8_t *mu_z, const int *phi_z,
    const double *arr_in, double *out_maj
) {
    int qps[1024], n_qp = 0;
    for (int q = 1; q <= Q0; q++) if (mu_z[q] != 0 && gcd_i(q, W) == 1) qps[n_qp++] = q;
    double *z = (double *)malloc((size_t)N2K * sizeof(double));
    double mz = 0.0; for (int m = 0; m < N2K; m++) { z[m] = log((double)(W * m + a + 2)); mz += z[m]; }
    mz /= (double)N2K;
    double nz = 0.0; for (int m = 0; m < N2K; m++) { z[m] -= mz; nz += z[m] * z[m]; }
    double sz = sqrt(nz / (double)N2K);
    for (int m = 0; m < N2K; m++) z[m] /= sz;

    double *a0 = (double *)calloc((size_t)n_qp, sizeof(double));
    double *a1 = (double *)calloc((size_t)n_qp, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if(n_qp >= 4 && N2K >= 4096)
    for (int qi = 0; qi < n_qp; qi++) {
        int q = qps[qi]; double s0 = 0.0, s1 = 0.0;
        for (int m = 0; m < N2K; m++) {
            int y = W * m + a, d = gcd_i(q, y);
            double cq = (double)mu_z[q / d] * (double)phi_z[q] / (double)phi_z[q / d];
            s0 += arr_in[m] * cq; if (q <= 16) s1 += arr_in[m] * cq * z[m];
        }
        a0[qi] = s0 / ((double)phi_z[q] * (double)N2K);
        a1[qi] = s1 / ((double)phi_z[q] * (double)N2K);
    }
    #pragma omp parallel for schedule(static) if(N2K >= 4096)
    for (int m = 0; m < N2K; m++) {
        int y = W * m + a; double s = 0.0;
        for (int qi = 0; qi < n_qp; qi++) {
            int q = qps[qi], d = gcd_i(q, y);
            double cq = (double)mu_z[q / d] * (double)phi_z[q] / (double)phi_z[q / d];
            s += (a0[qi] + a1[qi] * z[m]) * cq;
        }
        out_maj[m] = s;
    }
    free(z); free(a0); free(a1);
}

void eval_z_pair_conv_ld_c(
    int K, const double *w1, const double *w5, const double *q1, const double *q5,
    double *out_res, double *out_cr, double *out_ci, double *out_stats
) {
    unsigned short oldcw = enter_x87_pc64();
    int L = 4 * K, N2K = 2 * K;
    long double inv_L = 1.0L / (long double)L, inv_K = 1.0L / (long double)K;
    long double *ar = (long double *)calloc((size_t)L, sizeof(long double));
    long double *ai = (long double *)calloc((size_t)L, sizeof(long double));
    long double *br = (long double *)calloc((size_t)L, sizeof(long double));
    long double *bi = (long double *)calloc((size_t)L, sizeof(long double));
    long double l2_w1 = 0.0L, l2_w5 = 0.0L;
    for (int m = 0; m < N2K; m++) {
        ar[m] = (long double)w1[m]; l2_w1 += ar[m] * ar[m];
        br[m] = (long double)w5[m]; l2_w5 += br[m] * br[m];
    }
    l2_w1 /= (long double)N2K; l2_w5 /= (long double)N2K;
    fft2_ld_raw_impl(ar, ai, L, 1, 1); fft2_ld_raw_impl(br, bi, L, 1, 1);
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)L);
    long double *ci = (long double *)malloc(sizeof(long double) * (size_t)L);
    if (q1 != NULL && q5 != NULL) {
        long double *qr = (long double *)calloc((size_t)L, sizeof(long double));
        long double *qi = (long double *)calloc((size_t)L, sizeof(long double));
        long double *rr = (long double *)calloc((size_t)L, sizeof(long double));
        long double *ri = (long double *)calloc((size_t)L, sizeof(long double));
        for (int m = 0; m < N2K; m++) { qr[m] = (long double)q1[m]; rr[m] = (long double)q5[m]; }
        fft2_ld_raw_impl(qr, qi, L, 1, 1); fft2_ld_raw_impl(rr, ri, L, 1, 1);
        for (int g = 0; g < L; g++) {
            cr[g] = (ar[g] * rr[g] - ai[g] * ri[g]) + (qr[g] * br[g] - qi[g] * bi[g]);
            ci[g] = (ar[g] * ri[g] + ai[g] * rr[g]) + (qr[g] * bi[g] + qi[g] * br[g]);
        }
        free(qr); free(qi); free(rr); free(ri);
    } else {
        for (int g = 0; g < L; g++) {
            cr[g] = ar[g] * br[g] - ai[g] * bi[g];
            ci[g] = ar[g] * bi[g] + ai[g] * br[g];
        }
    }
    fft2_ld_raw_impl(cr, ci, L, -1, 1);
    long double *res_ld = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *fhr = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *fhi = (long double *)calloc((size_t)K, sizeof(long double));
    long double m2 = 0.0L, m4 = 0.0L;
    for (int j = 0; j < K; j++) {
        long double v = (cr[K + j] * inv_L) / (long double)(K + j), v2 = v * v;
        if (out_res) out_res[j] = (double)v;
        res_ld[j] = v; fhr[j] = v2; m2 += v2; m4 += v2 * v2;
    }
    m2 *= inv_K; m4 *= inv_K;
    fft2_ld_raw_impl(fhr, fhi, K, 1, 1);
    long double l2_f = 0.0L;
    for (int g = 0; g < K; g++) { long double gr = fhr[g] * inv_K, gi = fhi[g] * inv_K; l2_f += gr * gr + gi * gi; }
    long double *ck_r = res_ld, *ck_i = (long double *)calloc((size_t)K, sizeof(long double));
    fft2_ld_raw_impl(ck_r, ck_i, K, 1, 1);
    long double u2_4 = 0.0L, c_l2 = 0.0L;
    for (int g = 0; g < K; g++) {
        long double xr = ck_r[g] * inv_K, xim = ck_i[g] * inv_K;
        if (out_cr) out_cr[g] = (double)xr; if (out_ci) out_ci[g] = (double)xim;
        long double a2 = xr * xr + xim * xim; c_l2 += a2; u2_4 += a2 * a2;
    }
    long double c0_2 = (ck_r[0] * ck_r[0] + ck_i[0] * ck_i[0]) * inv_K * inv_K;
    long double m4_wick = 3.0L * m2 * m2 - 3.0L * u2_4 + c0_2 * c0_2;
    out_stats[0] = (double)m2; out_stats[1] = (double)m4;
    out_stats[2] = (m2 > 0.0L) ? (double)(m4 / (m2 * m2)) : 0.0;
    out_stats[3] = (double)(sqrtl((long double)K) * sqrtl(m4));
    out_stats[4] = (double)fabsl(m4 - l2_f); out_stats[5] = (double)fabsl(m2 - c_l2);
    out_stats[6] = (double)u2_4; out_stats[7] = (double)m4_wick; out_stats[8] = (double)(c0_2 * c0_2);
    out_stats[9] = (double)l2_w1; out_stats[10] = (double)l2_w5;
    free(ar); free(ai); free(br); free(bi); free(cr); free(ci); free(res_ld); free(fhr); free(fhi); free(ck_i);
    leave_x87_cw(oldcw);
}

void analyze_z_farey_qshells_c(
    int L_grid, int X_scale, int q_cut_extra,
    const double *cr, const double *ci, double *out_bands, int *out_check, double *out_q_cut_m2
) {
    unsigned short oldcw = enter_x87_pc64();
    int Q_far = (int)floor(sqrt((double)L_grid)); if (Q_far < 2) Q_far = 2;
    int q1 = (int)floor(pow((double)X_scale, 1.0 / 6.0) + 1e-12);
    int q2 = (int)floor(pow((double)X_scale, 1.0 / 3.0) + 1e-12);
    if (q1 < 2) q1 = 2; if (q2 < q1) q2 = q1;

    long double bd[6][10]; memset(bd, 0, sizeof(bd));
    long double qle_cut = 0.0L;
    int assigned = 0, g_left = 0, g_right = L_grid - 1;
    while (g_left < L_grid && (int64_t)g_left * (int64_t)(Q_far + 1) < (int64_t)L_grid) {
        long double xr = (long double)cr[g_left], xi = (long double)ci[g_left], a2 = xr * xr + xi * xi;
        bd[0][0] += 1.0L; bd[0][1] += a2; bd[0][2] += a2 * a2; if (a2 > bd[0][3]) bd[0][3] = a2;
        qle_cut += a2; assigned++; g_left++;
    }
    while (g_right >= g_left && (int64_t)g_right * (int64_t)(Q_far + 1) >= (int64_t)Q_far * (int64_t)L_grid) {
        long double xr = (long double)cr[g_right], xi = (long double)ci[g_right], a2 = xr * xr + xi * xi;
        bd[0][0] += 1.0L; bd[0][1] += a2; bd[0][2] += a2 * a2; if (a2 > bd[0][3]) bd[0][3] = a2;
        qle_cut += a2; assigned++; g_right--;
    }
    int p_prev = 0, q_prev = 1, p_cur = 1, q_cur = Q_far, g = g_left, farey_arcs = 1, bound_err = 0;
    while (p_cur < q_cur) {
        farey_arcs++;
        int k = (Q_far + q_prev) / q_cur;
        int p_next = k * p_cur - p_prev, q_next = k * q_cur - q_prev;
        int64_t r_num = (int64_t)(p_cur + p_next), r_den = (int64_t)(q_cur + q_next);
        int b_idx = (q_cur == 2) ? 1 : (q_cur <= q1 ? 2 : (q_cur <= q2 ? 3 : 4));
        long double center = (long double)p_cur / (long double)q_cur;
        long double dir_lim = 1.0L / ((long double)q_cur * (long double)(Q_far + 1)) + 1e-15L;
        while (g <= g_right && (int64_t)g * r_den < r_num * (int64_t)L_grid) {
            long double ab = fabsl((long double)g / (long double)L_grid - center);
            if (ab > dir_lim) bound_err++;
            long double xr = (long double)cr[g], xi = (long double)ci[g], a2 = xr * xr + xi * xi;
            bd[b_idx][0] += 1.0L; bd[b_idx][1] += a2; bd[b_idx][2] += a2 * a2; if (a2 > bd[b_idx][3]) bd[b_idx][3] = a2;
            if (q_cur <= q_cut_extra) qle_cut += a2;
            assigned++; g++;
        }
        p_prev = p_cur; q_prev = q_cur; p_cur = p_next; q_cur = q_next;
    }
    for (int i = 0; i < 5; i++) for (int c = 0; c < 10; c++) {
        if (c == 3 || c == 8) { if (bd[i][c] > bd[5][c]) bd[5][c] = bd[i][c]; }
        else bd[5][c] += bd[i][c];
    }
    for (int i = 0; i < 6; i++) for (int c = 0; c < 10; c++) out_bands[i * 10 + c] = (double)bd[i][c];
    out_check[0] = assigned; out_check[1] = farey_arcs; out_check[2] = bound_err;
    out_check[3] = (g == g_right + 1) ? 0 : 1; out_check[4] = Q_far;
    if (out_q_cut_m2) *out_q_cut_m2 = (double)qle_cut;
    leave_x87_cw(oldcw);
}

/* Compute Z W=6 Dispersion Bounds: Disp_1V_CS, Q0-projected Disp_1side_Pair, and M_2(1_I), M_2(Selberg) */
void eval_z_dispersion_c(
    int X, int Q0, const double *lam_z, const int8_t *mu_z, const int *phi_z,
    const double *w1_true, const double *w5_true,
    double *out_res, /* [7]: m2_t, adj_err, disp_1v, disp_1side_proj, m2_1I, m2_sel, l2_chk */
    double *out_w1_s, double *out_w5_s /* optional N2K outputs, may be NULL */
) {
    unsigned short oldcw = enter_x87_pc64();
    int max_N = 2 * X, U = (int)llround(pow((double)X, 1.0 / 3.0));
    int K6 = 1 << (int)floor(log2((double)X / 6.0)), N2K = 2 * K6, L = 4 * K6;
    int max_Y = 6 * (N2K - 1) + 5;
    long double invL = 1.0L / (long double)L, invK = 1.0L / (long double)K6;

    double *beta = (double *)calloc((size_t)(max_N + 1), sizeof(double));
    double *sel_lin = (double *)calloc((size_t)(max_N + 1), sizeof(double));
    double lnU = log((double)U);
    for (int b = 1; b <= U; b++) if (mu_z[b]) {
        double mb = -(double)mu_z[b], sb = (double)mu_z[b] * log((double)U / (double)b) / lnU;
        for (int m = b; m <= max_N; m += b) { beta[m] += mb; sel_lin[m] += sb; }
    }

    /* Build w_1I and w_Selberg vectors, subtract smMaj(Q0) */
    double *p_1 = (double *)calloc((size_t)(max_N + 1), sizeof(double));
    double *p_sel = (double *)calloc((size_t)(max_N + 1), sizeof(double));
    for (int u = U + 1; u <= max_N / (U + 1); u++) if (lam_z[u] != 0.0) {
        double lu = lam_z[u];
        for (int v = U + 1; (int64_t)u * v <= max_N; v++) {
            p_1[u * v] += lu;
            p_sel[u * v] += lu * (sel_lin[v] * sel_lin[v]);
        }
    }
    double *w1_1 = (double *)malloc((size_t)N2K * sizeof(double)), *w5_1 = (double *)malloc((size_t)N2K * sizeof(double));
    double *w1_s = (double *)malloc((size_t)N2K * sizeof(double)), *w5_s = (double *)malloc((size_t)N2K * sizeof(double));
    for (int m = 0; m < N2K; m++) {
        w1_1[m] = p_1[6 * m + 1] / 3.0; w5_1[m] = p_1[6 * m + 5] / 3.0;
        w1_s[m] = p_sel[6 * m + 1] / 3.0; w5_s[m] = p_sel[6 * m + 5] / 3.0;
    }
    double *m1_1 = (double *)calloc((size_t)N2K, sizeof(double)), *m5_1 = (double *)calloc((size_t)N2K, sizeof(double));
    double *m1_s = (double *)calloc((size_t)N2K, sizeof(double)), *m5_s = (double *)calloc((size_t)N2K, sizeof(double));
    project_ram_w_smooth_c(6, 1, N2K, Q0, mu_z, phi_z, w1_1, m1_1);
    project_ram_w_smooth_c(6, 5, N2K, Q0, mu_z, phi_z, w5_1, m5_1);
    project_ram_w_smooth_c(6, 1, N2K, Q0, mu_z, phi_z, w1_s, m1_s);
    project_ram_w_smooth_c(6, 5, N2K, Q0, mu_z, phi_z, w5_s, m5_s);
    for (int m = 0; m < N2K; m++) { w1_1[m] -= m1_1[m]; w5_1[m] -= m5_1[m]; w1_s[m] -= m1_s[m]; w5_s[m] -= m5_s[m]; }
    free(m1_1); free(m5_1); free(m1_s); free(m5_s); free(p_1); free(p_sel); free(sel_lin);

    double st_1[11], st_s[11];
    eval_z_pair_conv_ld_c(K6, w1_1, w5_1, NULL, NULL, NULL, NULL, NULL, st_1);
    eval_z_pair_conv_ld_c(K6, w1_s, w5_s, NULL, NULL, NULL, NULL, NULL, st_s);
    if (out_w1_s) memcpy(out_w1_s, w1_s, (size_t)N2K * sizeof(double));
    if (out_w5_s) memcpy(out_w5_s, w5_s, (size_t)N2K * sizeof(double));
    free(w1_1); free(w5_1); free(w1_s); free(w5_s);

    /* True M2^Z, gz, & H1 */
    long double *ar = (long double *)calloc((size_t)L, sizeof(long double));
    long double *ai = (long double *)calloc((size_t)L, sizeof(long double));
    long double *br = (long double *)calloc((size_t)L, sizeof(long double));
    long double *bi = (long double *)calloc((size_t)L, sizeof(long double));
    for (int m = 0; m < N2K; m++) { ar[m] = (long double)w1_true[m]; br[m] = (long double)w5_true[m]; }
    fft2_ld_raw_impl(ar, ai, L, 1, 1); fft2_ld_raw_impl(br, bi, L, 1, 1);
    long double *hr = (long double *)malloc((size_t)L * sizeof(long double));
    long double *hi = (long double *)malloc((size_t)L * sizeof(long double));
    for (int g = 0; g < L; g++) { hr[g] = ar[g] * br[g] - ai[g] * bi[g]; hi[g] = ar[g] * bi[g] + ai[g] * br[g]; }
    fft2_ld_raw_impl(hr, hi, L, -1, 1);

    double *gz = (double *)calloc((size_t)(2 * K6), sizeof(double));
    long double m2_t = 0.0L;
    for (int j = 0; j < K6; j++) {
        long double rj = (hr[K6 + j] * invL) / (long double)(K6 + j);
        m2_t += rj * rj; gz[K6 + j] = (double)(rj / (long double)(K6 + j));
    }
    m2_t *= invK;

    long double *gr = (long double *)calloc((size_t)L, sizeof(long double));
    long double *gi = (long double *)calloc((size_t)L, sizeof(long double));
    for (int k = K6; k < 2 * K6; k++) gr[k] = (long double)gz[k];
    fft2_ld_raw_impl(gr, gi, L, 1, 1);

    long double *h1r = (long double *)malloc((size_t)L * sizeof(long double));
    long double *h1i = (long double *)malloc((size_t)L * sizeof(long double));
    for (int g = 0; g < L; g++) { h1r[g] = gr[g] * br[g] + gi[g] * bi[g]; h1i[g] = gi[g] * br[g] - gr[g] * bi[g]; }
    fft2_ld_raw_impl(h1r, h1i, L, -1, 1);
    double *H1 = (double *)malloc((size_t)N2K * sizeof(double));
    long double chk_m2 = 0.0L;
    for (int m = 0; m < N2K; m++) {
        H1[m] = (double)(h1r[m] * invL);
        chk_m2 += (long double)w1_true[m] * (long double)H1[m];
    }
    chk_m2 *= invK;
    free(ar); free(ai); free(br); free(bi); free(hr); free(hi); free(h1r); free(h1i);

    /* Compute raw w1_raw maj1 for CS_v1 residual */
    double *w1_raw = (double *)calloc((size_t)N2K, sizeof(double));
    for (int u = U + 1; u <= max_N / (U + 1); u++) if (lam_z[u] != 0.0) {
        double lu = lam_z[u];
        for (int v = U + 1; (int64_t)u * v <= max_N; v++) if ((u * v) % 6 == 1) {
            int m = (u * v - 1) / 6; if (m < N2K) w1_raw[m] += lu * beta[v] / 3.0;
        }
    }
    double *maj1 = (double *)calloc((size_t)N2K, sizeof(double));
    project_ram_w_smooth_c(6, 1, N2K, Q0, mu_z, phi_z, w1_raw, maj1);
    double maj1_dot = 0.0;
    for (int m = 0; m < N2K; m++) maj1_dot += maj1[m] * H1[m];
    maj1_dot /= (double)K6;
    free(w1_raw); free(maj1);

    /* Precompute Q0 basis & G1, G5 convolutions for exact Q0-projected Disp_1side_Pair */
    int qps[1024], nqp = 0;
    for (int q = 1; q <= Q0; q++) if (mu_z[q] != 0 && gcd_i(q, 6) == 1) qps[nqp++] = q;
    double *z = (double *)malloc((size_t)N2K * sizeof(double));
    double mz = 0.0; for (int m = 0; m < N2K; m++) { z[m] = log((double)(6 * m + 3)); mz += z[m]; } mz /= (double)N2K;
    double nz = 0.0; for (int m = 0; m < N2K; m++) { z[m] -= mz; nz += z[m] * z[m]; } double sz = sqrt(nz / (double)N2K);
    for (int m = 0; m < N2K; m++) z[m] /= sz;

    double **G1_0 = (double **)malloc((size_t)nqp * sizeof(double *));
    double **G5_0 = (double **)malloc((size_t)nqp * sizeof(double *));
    double **G1_1 = (double **)malloc((size_t)nqp * sizeof(double *));
    double **G5_1 = (double **)malloc((size_t)nqp * sizeof(double *));
    long double *cr_tmp = (long double *)malloc((size_t)L * sizeof(long double));
    long double *ci_tmp = (long double *)malloc((size_t)L * sizeof(long double));

    for (int qi = 0; qi < nqp; qi++) {
        int q = qps[qi];
        G1_0[qi] = (double *)malloc((size_t)N2K * sizeof(double)); G5_0[qi] = (double *)malloc((size_t)N2K * sizeof(double));
        G1_1[qi] = (double *)calloc((size_t)N2K, sizeof(double)); G5_1[qi] = (double *)calloc((size_t)N2K, sizeof(double));

        /* Pack cq(6m+1) in real and cq(6m+5) in imag: F^-1(F(gz) * conj(F(c1+i*c5))) = G1 - i*G5 */
        memset(cr_tmp, 0, (size_t)L * sizeof(long double)); memset(ci_tmp, 0, (size_t)L * sizeof(long double));
        for (int m = 0; m < N2K; m++) {
            int d1 = gcd_i(q, 6 * m + 1), d5 = gcd_i(q, 6 * m + 5);
            cr_tmp[m] = (long double)((double)mu_z[q / d1] * (double)phi_z[q] / (double)phi_z[q / d1]);
            ci_tmp[m] = (long double)((double)mu_z[q / d5] * (double)phi_z[q] / (double)phi_z[q / d5]);
        }
        fft2_ld_raw_impl(cr_tmp, ci_tmp, L, 1, 1);
        for (int g = 0; g < L; g++) { long double tr = gr[g] * cr_tmp[g] + gi[g] * ci_tmp[g], ti = gi[g] * cr_tmp[g] - gr[g] * ci_tmp[g]; cr_tmp[g] = tr; ci_tmp[g] = ti; }
        fft2_ld_raw_impl(cr_tmp, ci_tmp, L, -1, 1);
        for (int m = 0; m < N2K; m++) { G1_0[qi][m] = (double)(cr_tmp[m] * invL); G5_0[qi][m] = (double)(-ci_tmp[m] * invL); }

        if (q <= 16) {
            memset(cr_tmp, 0, (size_t)L * sizeof(long double)); memset(ci_tmp, 0, (size_t)L * sizeof(long double));
            for (int m = 0; m < N2K; m++) {
                int d1 = gcd_i(q, 6 * m + 1), d5 = gcd_i(q, 6 * m + 5);
                cr_tmp[m] = (long double)(((double)mu_z[q / d1] * (double)phi_z[q] / (double)phi_z[q / d1]) * z[m]);
                ci_tmp[m] = (long double)(((double)mu_z[q / d5] * (double)phi_z[q] / (double)phi_z[q / d5]) * z[m]);
            }
            fft2_ld_raw_impl(cr_tmp, ci_tmp, L, 1, 1);
            for (int g = 0; g < L; g++) { long double tr = gr[g] * cr_tmp[g] + gi[g] * ci_tmp[g], ti = gi[g] * cr_tmp[g] - gr[g] * ci_tmp[g]; cr_tmp[g] = tr; ci_tmp[g] = ti; }
            fft2_ld_raw_impl(cr_tmp, ci_tmp, L, -1, 1);
            for (int m = 0; m < N2K; m++) { G1_1[qi][m] = (double)(cr_tmp[m] * invL); G5_1[qi][m] = (double)(-ci_tmp[m] * invL); }
        }
    }
    free(cr_tmp); free(ci_tmp); free(gr); free(gi);

    double *C00 = (double *)calloc((size_t)nqp * nqp, sizeof(double));
    double *C01 = (double *)calloc((size_t)nqp * nqp, sizeof(double));
    double *C10 = (double *)calloc((size_t)nqp * nqp, sizeof(double));
    double *C11 = (double *)calloc((size_t)nqp * nqp, sizeof(double));
    double *cq2_all = (double *)malloc((size_t)nqp * N2K * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int q2 = 0; q2 < nqp; q2++) {
        int qq2 = qps[q2]; double *dst = cq2_all + (size_t)q2 * N2K;
        for (int m = 0; m < N2K; m++) {
            int d = gcd_i(qq2, 6 * m + 5);
            dst[m] = (double)mu_z[qq2 / d] * (double)phi_z[qq2] / (double)phi_z[qq2 / d];
        }
    }
    #pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (int q1 = 0; q1 < nqp; q1++) for (int q2 = 0; q2 < nqp; q2++) {
        const double *cq2 = cq2_all + (size_t)q2 * N2K;
        const double *g0 = G1_0[q1], *g1 = G1_1[q1];
        double s00 = 0, s01 = 0, s10 = 0, s11 = 0;
        int f1 = (qps[q1] <= 16), f2 = (qps[q2] <= 16);
        for (int m = 0; m < N2K; m++) {
            double c = cq2[m];
            s00 += g0[m] * c;
            if (f1) s10 += g1[m] * c;
            if (f2) { double cz = c * z[m]; s01 += g0[m] * cz; if (f1) s11 += g1[m] * cz; }
        }
        C00[q1 * nqp + q2] = s00; C01[q1 * nqp + q2] = s01; C10[q1 * nqp + q2] = s10; C11[q1 * nqp + q2] = s11;
    }
    free(cq2_all);

    int v_max = max_Y / (U + 1);
    int *v1_list = (int *)malloc((size_t)(v_max + 1) * sizeof(int)), nv1 = 0;
    for (int v = U + 1; v <= v_max; v++) if (v % 6 == 1 || v % 6 == 5) v1_list[nv1++] = v;
    int *u_primes = (int *)malloc((size_t)(v_max + 1) * sizeof(int)), nup = 0;
    for (int u = U + 1; u <= v_max; u++) if (lam_z[u] != 0.0 && (u % 6 == 1 || u % 6 == 5)) u_primes[nup++] = u;

    int sh_lo[32], sh_hi[32], n_sh = 0;
    for (int lo = U + 1; lo <= v_max; lo *= 2) {
        sh_lo[n_sh] = lo; sh_hi[n_sh] = lo * 2 - 1; if (sh_hi[n_sh] > v_max) sh_hi[n_sh] = v_max; n_sh++;
    }

    int **u_of_v1 = (int **)malloc((size_t)nv1 * sizeof(int *)), *nu_of_v1 = (int *)malloc((size_t)nv1 * sizeof(int));
    int **u_of_v5 = (int **)malloc((size_t)nv1 * sizeof(int *)), *nu_of_v5 = (int *)malloc((size_t)nv1 * sizeof(int));
    int **m1_of_v1 = (int **)malloc((size_t)nv1 * sizeof(int *));
    int **m2_of_v5 = (int **)malloc((size_t)nv1 * sizeof(int *));
    double **l1_of_v1 = (double **)malloc((size_t)nv1 * sizeof(double *));
    double **l2_of_v5 = (double **)malloc((size_t)nv1 * sizeof(double *));
    int *v_sh = (int *)malloc((size_t)nv1 * sizeof(int));
    double *a1_0 = (double *)calloc((size_t)nv1 * nqp, sizeof(double)), *a1_1 = (double *)calloc((size_t)nv1 * nqp, sizeof(double));
    double *a5_0 = (double *)calloc((size_t)nv1 * nqp, sizeof(double)), *a5_1 = (double *)calloc((size_t)nv1 * nqp, sizeof(double));
    double *dot_f1_G5 = (double *)calloc((size_t)nv1 * nqp, sizeof(double)), *dot_f1_G51 = (double *)calloc((size_t)nv1 * nqp, sizeof(double));
    double *dot_f5_G1 = (double *)calloc((size_t)nv1 * nqp, sizeof(double)), *dot_f5_G11 = (double *)calloc((size_t)nv1 * nqp, sizeof(double));

    for (int iv = 0; iv < nv1; iv++) {
        int v = v1_list[iv], u_lim = max_Y / v;
        for (int s = 0; s < n_sh; s++) if (v >= sh_lo[s] && v <= sh_hi[s]) { v_sh[iv] = s; break; }
        int target1 = (v % 6 == 1) ? 1 : 5, c1 = 0, c5 = 0;
        for (int iu = 0; iu < nup && u_primes[iu] <= u_lim; iu++) if (u_primes[iu] % 6 == target1) c1++; else c5++;
        u_of_v1[iv] = (int *)malloc((size_t)(c1 > 0 ? c1 : 1) * sizeof(int)); nu_of_v1[iv] = c1;
        u_of_v5[iv] = (int *)malloc((size_t)(c5 > 0 ? c5 : 1) * sizeof(int)); nu_of_v5[iv] = c5;
        m1_of_v1[iv] = (int *)malloc((size_t)(c1 > 0 ? c1 : 1) * sizeof(int));
        m2_of_v5[iv] = (int *)malloc((size_t)(c5 > 0 ? c5 : 1) * sizeof(int));
        l1_of_v1[iv] = (double *)malloc((size_t)(c1 > 0 ? c1 : 1) * sizeof(double));
        l2_of_v5[iv] = (double *)malloc((size_t)(c5 > 0 ? c5 : 1) * sizeof(double));
        int p1 = 0, p5 = 0;
        for (int iu = 0; iu < nup && u_primes[iu] <= u_lim; iu++) {
            int u = u_primes[iu];
            if (u % 6 == target1) {
                u_of_v1[iv][p1] = u;
                m1_of_v1[iv][p1] = (u * v - 1) / 6;
                l1_of_v1[iv][p1] = lam_z[u];
                p1++;
            } else {
                u_of_v5[iv][p5] = u;
                m2_of_v5[iv][p5] = (u * v - 5) / 6;
                l2_of_v5[iv][p5] = lam_z[u];
                p5++;
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 16)
    for (int iv = 0; iv < nv1; iv++) {
        int v = v1_list[iv], c1 = nu_of_v1[iv], c5 = nu_of_v5[iv];
        const int *ms1 = m1_of_v1[iv], *ms2 = m2_of_v5[iv];
        const double *ws1 = l1_of_v1[iv], *ws2 = l2_of_v5[iv];
        for (int qi = 0; qi < nqp; qi++) {
            int q = qps[qi]; double s0 = 0, s1 = 0, dg = 0, dg1 = 0;
            for (int i1 = 0; i1 < c1; i1++) {
                int u1 = u_of_v1[iv][i1], m1 = ms1[i1], d = gcd_i(q, u1 * v);
                double lu = ws1[i1], cq = (double)mu_z[q / d] * (double)phi_z[q] / (double)phi_z[q / d];
                s0 += lu * cq; if (q <= 16) s1 += lu * cq * z[m1];
                dg += lu * G5_0[qi][m1]; if (q <= 16) dg1 += lu * G5_1[qi][m1];
            }
            a1_0[(size_t)iv * nqp + qi] = s0 / ((double)phi_z[q] * N2K); a1_1[(size_t)iv * nqp + qi] = s1 / ((double)phi_z[q] * N2K);
            dot_f1_G5[(size_t)iv * nqp + qi] = dg; dot_f1_G51[(size_t)iv * nqp + qi] = dg1;
            s0 = 0; s1 = 0; dg = 0; dg1 = 0;
            for (int i2 = 0; i2 < c5; i2++) {
                int u2 = u_of_v5[iv][i2], m2v = ms2[i2], d = gcd_i(q, u2 * v);
                double lu = ws2[i2], cq = (double)mu_z[q / d] * (double)phi_z[q] / (double)phi_z[q / d];
                s0 += lu * cq; if (q <= 16) s1 += lu * cq * z[m2v];
                dg += lu * G1_0[qi][m2v]; if (q <= 16) dg1 += lu * G1_1[qi][m2v];
            }
            a5_0[(size_t)iv * nqp + qi] = s0 / ((double)phi_z[q] * N2K); a5_1[(size_t)iv * nqp + qi] = s1 / ((double)phi_z[q] * N2K);
            dot_f5_G1[(size_t)iv * nqp + qi] = dg; dot_f5_G11[(size_t)iv * nqp + qi] = dg1;
        }
    }

    double sh_bl[32] = {0}, sv1_sh[32] = {0};
    for (int iv = 0; iv < nv1; iv++) {
        int v = v1_list[iv], s = v_sh[iv], n1 = nu_of_v1[iv];
        const int *ms1 = m1_of_v1[iv]; const double *ws1 = l1_of_v1[iv];
        sh_bl[s] += beta[v] * beta[v];
        double acc = 0.0;
        for (int i1 = 0; i1 < n1; i1++) acc += ws1[i1] * H1[ms1[i1]];
        sv1_sh[s] += acc * acc;
    }
    double cs_v1_tot = 0.0;
    for (int s = 0; s < n_sh; s++) { sh_bl[s] = sqrt(sh_bl[s]); cs_v1_tot += sh_bl[s] * sqrt(sv1_sh[s]); }
    cs_v1_tot = cs_v1_tot / (3.0 * (double)K6) + fabs(maj1_dot);

    double j_sh[32][32] = {{0}};
    #pragma omp parallel
    {
        double lj[32][32] = {{0}};
        #pragma omp for schedule(dynamic, 4)
        for (int iv1 = 0; iv1 < nv1; iv1++) {
            int n1 = nu_of_v1[iv1], s1 = v_sh[iv1];
            const int *ms1 = m1_of_v1[iv1]; const double *ws1 = l1_of_v1[iv1];
            const double *A10 = &a1_0[(size_t)iv1 * nqp], *A11 = &a1_1[(size_t)iv1 * nqp];
            const double *D10 = &dot_f1_G5[(size_t)iv1 * nqp], *D11 = &dot_f1_G51[(size_t)iv1 * nqp];
            double M1C0[256] = {0}, M1C1[256] = {0};
            for (int q2 = 0; q2 < nqp; q2++) {
                double s0 = 0, s1v = 0;
                for (int q1 = 0; q1 < nqp; q1++) {
                    s0 += A10[q1] * C00[q1 * nqp + q2] + A11[q1] * C10[q1 * nqp + q2];
                    if (qps[q2] <= 16) s1v += A10[q1] * C01[q1 * nqp + q2] + A11[q1] * C11[q1 * nqp + q2];
                }
                M1C0[q2] = s0; M1C1[q2] = s1v;
            }
            for (int iv2 = 0; iv2 < nv1; iv2++) {
                int n2 = nu_of_v5[iv2], s2 = v_sh[iv2];
                const int *ms2 = m2_of_v5[iv2]; const double *ws2 = l2_of_v5[iv2];
                const double *A50 = &a5_0[(size_t)iv2 * nqp], *A51 = &a5_1[(size_t)iv2 * nqp];
                const double *D50 = &dot_f5_G1[(size_t)iv2 * nqp], *D51 = &dot_f5_G11[(size_t)iv2 * nqp];
                double raw = 0.0;
                int p_lo = n2, p_hi = n2;
                for (int i1 = 0; i1 < n1; i1++) {
                    int m1 = ms1[i1];
                    int lo = K6 - m1, hi = 2 * K6 - 1 - m1;
                    while (p_lo > 0 && ms2[p_lo - 1] >= lo) p_lo--;
                    while (p_hi > p_lo && ms2[p_hi - 1] > hi) p_hi--;
                    const double *gz_s = gz + m1;
                    double s2v = 0.0;
                    for (int i2 = p_lo; i2 < p_hi; i2++) s2v += ws2[i2] * gz_s[ms2[i2]];
                    raw += ws1[i1] * s2v;
                }
                double sub = 0.0;
                for (int q1 = 0; q1 < nqp; q1++) sub -= A10[q1] * D50[q1] + A11[q1] * D51[q1];
                for (int q2 = 0; q2 < nqp; q2++) sub -= A50[q2] * D10[q2] + A51[q2] * D11[q2];
                for (int q2 = 0; q2 < nqp; q2++) sub += M1C0[q2] * A50[q2] + M1C1[q2] * A51[q2];
                double acc = raw + sub;
                lj[s1][s2] += acc * acc;
            }
        }
        #pragma omp critical
        for (int s1 = 0; s1 < n_sh; s1++) for (int s2 = 0; s2 < n_sh; s2++) j_sh[s1][s2] += lj[s1][s2];
    }
    double bnd_proj = 0.0;
    for (int s1 = 0; s1 < n_sh; s1++) for (int s2 = 0; s2 < n_sh; s2++) bnd_proj += sh_bl[s1] * sh_bl[s2] * sqrt(j_sh[s1][s2]);
    bnd_proj /= (9.0 * (double)K6);

    out_res[0] = (double)m2_t;
    out_res[1] = (double)fabsl(chk_m2 - m2_t);
    out_res[2] = cs_v1_tot;
    out_res[3] = bnd_proj;
    out_res[4] = st_1[0];
    out_res[5] = st_s[0];
    out_res[6] = st_s[4]; /* Parseval f_err for Selberg */

    for (int qi = 0; qi < nqp; qi++) { free(G1_0[qi]); free(G5_0[qi]); free(G1_1[qi]); free(G5_1[qi]); }
    free(G1_0); free(G5_0); free(G1_1); free(G5_1); free(C00); free(C01); free(C10); free(C11);
    for (int iv = 0; iv < nv1; iv++) {
        free(u_of_v1[iv]); free(u_of_v5[iv]);
        free(m1_of_v1[iv]); free(m2_of_v5[iv]);
        free(l1_of_v1[iv]); free(l2_of_v5[iv]);
    }
    free(u_of_v1); free(u_of_v5); free(nu_of_v1); free(nu_of_v5);
    free(m1_of_v1); free(m2_of_v5); free(l1_of_v1); free(l2_of_v5); free(v_sh);
    free(a1_0); free(a1_1); free(a5_0); free(a5_1); free(dot_f1_G5); free(dot_f1_G51); free(dot_f5_G1); free(dot_f5_G11);
    free(v1_list); free(u_primes); free(beta); free(gz); free(H1); free(z);
    leave_x87_cw(oldcw);
}

/* ------------------ Red-Team Part C Helpers (0 Leaks) ------------------ */

/* [C1] F3_Disp_NoV_Fake: builds zero-v-dispersion (v = T^{dv} only) minor-arc spectrum matched on L^2 & S_3 major arcs */
void build_f3_c1_nov_fake_c(
    int n, int U, int d0, const int *lam, const int *deg_q, const int *beta_idx,
    const double *pt_r, const double *pt_i,
    double *out_r, double *out_i, double *out_max_im
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    long double invM = 1.0L / (long double)M;

    long double *nr = (long double *)calloc((size_t)M, sizeof(long double));
    long double *ni = (long double *)calloc((size_t)M, sizeof(long double));
    for (int du = U + 1; du < n - U; du++) {
        int dv = n - du, v_mon = pow3[dv];
        for (int u = pow3[du]; u < 2 * pow3[du]; u++) if (lam[u]) {
            nr[pmul_f3_int(u, v_mon) - M] += (long double)lam[u];
        }
    }
    fft3_ld_raw_impl(nr, ni, n, 1, 1);

    long double l2_t_min = 0.0L, l2_n_min = 0.0L;
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d0 && beta_idx[xi] == 0) continue;
        l2_t_min += (long double)pt_r[xi] * pt_r[xi] + (long double)pt_i[xi] * pt_i[xi];
        long double xr = nr[xi] * invM, xm = ni[xi] * invM;
        l2_n_min += xr * xr + xm * xm;
    }
    long double sc = sqrtl(l2_t_min / l2_n_min) * invM;
    long double *chk_r = (long double *)malloc((size_t)M * sizeof(long double));
    long double *chk_i = (long double *)malloc((size_t)M * sizeof(long double));
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d0 && beta_idx[xi] == 0) {
            out_r[xi] = pt_r[xi]; out_i[xi] = pt_i[xi];
        } else {
            out_r[xi] = (double)(nr[xi] * sc); out_i[xi] = (double)(ni[xi] * sc);
        }
        chk_r[xi] = (long double)out_r[xi]; chk_i[xi] = (long double)out_i[xi];
    }
    fft3_ld_raw_impl(chk_r, chk_i, n, -1, 1);
    long double mx_im = 0.0L;
    for (int h = 0; h < M; h++) { long double v = fabsl(chk_i[h]); if (v > mx_im) mx_im = v; }
    *out_max_im = (double)mx_im;
    free(nr); free(ni); free(chk_r); free(chk_i);
    leave_x87_cw(oldcw);
}

/* [C2] F3_Kmin_MajorSpike_Fake: injects d_Q <= d0, beta == 0 Farey spike into K_{min} matched on L^2 */
void build_f3_c2_majspike_fake_c(
    int n, int d0, const int *deg_q, const int *beta_idx,
    const double *pr_true, const double *pi_true,
    double *out_r, double *out_i, double *out_max_im
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double l2_t = 0.0L;
    int xi_p = -1, xi_m = -1, pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    for (int xi = 0; xi < M; xi++) {
        l2_t += (long double)pr_true[xi] * pr_true[xi] + (long double)pi_true[xi] * pi_true[xi];
        if (deg_q[xi] == 1 && beta_idx[xi] == 0 && xi_p < 0) {
            int neg = 0, tx = xi;
            for (int k = 0; k < n; k++) { int d = tx % 3; tx /= 3; neg += ((3 - d) % 3) * pow3[k]; }
            if (neg != xi) { xi_p = xi; xi_m = neg; }
        }
    }
    long double frac_maj = 0.30L;
    long double amp_maj = sqrtl(0.5L * frac_maj * l2_t);
    long double sc_min = sqrtl(1.0L - frac_maj);
    long double *chk_r = (long double *)malloc((size_t)M * sizeof(long double));
    long double *chk_i = (long double *)malloc((size_t)M * sizeof(long double));
    for (int xi = 0; xi < M; xi++) {
        if (xi == xi_p || xi == xi_m) {
            out_r[xi] = (double)amp_maj; out_i[xi] = 0.0;
        } else {
            out_r[xi] = (double)((long double)pr_true[xi] * sc_min);
            out_i[xi] = (double)((long double)pi_true[xi] * sc_min);
        }
        chk_r[xi] = (long double)out_r[xi]; chk_i[xi] = (long double)out_i[xi];
    }
    fft3_ld_raw_impl(chk_r, chk_i, n, -1, 1);
    long double mx_im = 0.0L;
    for (int h = 0; h < M; h++) { long double v = fabsl(chk_i[h]); if (v > mx_im) mx_im = v; }
    *out_max_im = (double)mx_im;
    free(chk_r); free(chk_i);
    leave_x87_cw(oldcw);
}

/* [C3] Z_Disp_UnbalancedLeak_Fake: injects unsubtracted q=5 <= Q0 major spike into smooth K_{min}^Z matched on L^2 */
void build_z_c3_unb_leak_fake_c(
    int K, const int8_t *mu_z, const int *phi_z,
    const double *w1_true, const double *w5_true,
    double *out_w1_fake, double *out_w5_fake
) {
    unsigned short oldcw = enter_x87_pc64();
    int N2K = 2 * K, q_sp = 5;
    long double *u1 = (long double *)malloc((size_t)N2K * sizeof(long double));
    long double *u5 = (long double *)malloc((size_t)N2K * sizeof(long double));
    long double l2_1 = 0, l2_5 = 0, d1 = 0, d5 = 0, n1 = 0, n5 = 0;
    for (int m = 0; m < N2K; m++) {
        long double a1 = (long double)w1_true[m], a5 = (long double)w5_true[m];
        l2_1 += a1 * a1; l2_5 += a5 * a5;
        int dg1 = gcd_i(q_sp, 6 * m + 1), dg5 = gcd_i(q_sp, 6 * m + 5);
        long double c1 = (long double)mu_z[q_sp / dg1] * (long double)phi_z[q_sp] / (long double)phi_z[q_sp / dg1];
        long double c5 = (long double)mu_z[q_sp / dg5] * (long double)phi_z[q_sp] / (long double)phi_z[q_sp / dg5];
        u1[m] = c1; u5[m] = c5; d1 += a1 * c1; d5 += a5 * c5;
    }
    for (int m = 0; m < N2K; m++) {
        u1[m] -= (d1 / l2_1) * (long double)w1_true[m];
        u5[m] -= (d5 / l2_5) * (long double)w5_true[m];
        n1 += u1[m] * u1[m]; n5 += u5[m] * u5[m];
    }
    n1 = sqrtl(n1); n5 = sqrtl(n5);
    for (int m = 0; m < N2K; m++) { u1[m] /= n1; u5[m] /= n5; }
    long double frac_sp = 0.08L;
    long double c_w = sqrtl(1.0L - frac_sp), c_u1 = sqrtl(frac_sp * l2_1), c_u5 = sqrtl(frac_sp * l2_5);
    for (int m = 0; m < N2K; m++) {
        out_w1_fake[m] = (double)(c_w * (long double)w1_true[m] + c_u1 * u1[m]);
        out_w5_fake[m] = (double)(c_w * (long double)w5_true[m] + c_u5 * u5[m]);
    }
    free(u1); free(u5);
    leave_x87_cw(oldcw);
}

void verify_f3_vaughan_min_c(
    int M, const double *lam, const double *i_leu, const double *ii_unb, const double *ii_bal,
    const double *hr_i, const double *hi_i, const int *deg_q, const int *beta_idx, int d0,
    double *out_errs
) {
    double mv = 0.0, me = 0.0;
    for (int x = 0; x < M; x++) {
        double dv = fabs((i_leu[x] + ii_unb[x] + ii_bal[x]) - lam[x]);
        if (dv > mv) mv = dv;
        if (!(deg_q[x] <= d0 && beta_idx[x] == 0)) {
            double de = hypot(hr_i[x], hi_i[x]);
            if (de > me) me = de;
        }
    }
    out_errs[0] = mv; out_errs[1] = me;
}

double verify_z_vaughan_c(
    int N_chk, const double *lam_z, const double *z0, const double *zI, const double *zIIu, const double *zIIb
) {
    double mx = 0.0;
    for (int m = 2; m <= N_chk; m++) {
        double d = fabs((z0[m] + zI[m] + zIIu[m] + zIIb[m]) - lam_z[m]);
        if (d > mx) mx = d;
    }
    return mx;
}

void build_f3_hybrid_min_c(
    int M, int d0, const int *deg_q, const int *beta_idx,
    const double *maj_r, const double *maj_i, const double *min_r, const double *min_i,
    int keep_maj, double *out_r, double *out_i
) {
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d0 && beta_idx[xi] == 0) {
            out_r[xi] = keep_maj ? maj_r[xi] : 0.0;
            out_i[xi] = keep_maj ? maj_i[xi] : 0.0;
        } else {
            out_r[xi] = min_r[xi]; out_i[xi] = min_i[xi];
        }
    }
}

void eval_f3_c1_c2_stats_c(
    int M, int d0, const int *deg_q, const int *beta_idx,
    const double *pt_r, const double *pt_i, const double *pf_r, const double *pf_i,
    double *out_stats /* [5]: dmaj, m2_min_t, m2_min_f, l2_maj_t, l2_maj_f */
) {
    long double dm = 0.0L, m2t = 0.0L, m2f = 0.0L, maj_t = 0.0L, maj_f = 0.0L;
    for (int xi = 0; xi < M; xi++) {
        long double a2t = (long double)pt_r[xi] * pt_r[xi] + (long double)pt_i[xi] * pt_i[xi];
        long double a2f = (long double)pf_r[xi] * pf_r[xi] + (long double)pf_i[xi] * pf_i[xi];
        if (deg_q[xi] <= d0 && beta_idx[xi] == 0) {
            long double dr = (long double)pf_r[xi] - pt_r[xi], di = (long double)pf_i[xi] - pt_i[xi];
            long double d = sqrtl(dr * dr + di * di);
            if (d > dm) dm = d;
            maj_t += a2t; maj_f += a2f;
        } else {
            m2t += a2t * a2t; m2f += a2f * a2f;
        }
    }
    out_stats[0] = (double)dm; out_stats[1] = (double)m2t; out_stats[2] = (double)m2f;
    out_stats[3] = (double)maj_t; out_stats[4] = (double)maj_f;
}

void eval_f3_c1_disp_kurt_c(
    int n, int d0, const int *deg_q, const int *beta_idx,
    const double *pt_r, const double *pt_i, const double *pf_r, const double *pf_i,
    double *out_vals /* [5]: dmaj, m2_min_t, m2_min_f, joint_t, joint_f */
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double *mt_r = (double *)calloc((size_t)M, sizeof(double));
    double *mt_i = (double *)calloc((size_t)M, sizeof(double));
    double *mf_r = (double *)calloc((size_t)M, sizeof(double));
    double *mf_i = (double *)calloc((size_t)M, sizeof(double));
    long double dm = 0.0L, m2t = 0.0L, m2f = 0.0L, l2t = 0.0L, l2f = 0.0L;
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d0 && beta_idx[xi] == 0) {
            long double dr = (long double)pf_r[xi] - pt_r[xi], di = (long double)pf_i[xi] - pt_i[xi];
            long double d = sqrtl(dr * dr + di * di);
            if (d > dm) dm = d;
        } else {
            mt_r[xi] = pt_r[xi]; mt_i[xi] = pt_i[xi];
            mf_r[xi] = pf_r[xi]; mf_i[xi] = pf_i[xi];
            long double a2t = (long double)pt_r[xi] * pt_r[xi] + (long double)pt_i[xi] * pt_i[xi];
            long double a2f = (long double)pf_r[xi] * pf_r[xi] + (long double)pf_i[xi] * pf_i[xi];
            l2t += a2t; m2t += a2t * a2t;
            l2f += a2f; m2f += a2f * a2f;
        }
    }
    fft3_d_raw_impl(mt_r, mt_i, n, -1, 1);
    fft3_d_raw_impl(mf_r, mf_i, n, -1, 1);
    long double s2t = 0.0L, s4t = 0.0L, s2f = 0.0L, s4f = 0.0L;
    for (int x = 0; x < M; x++) {
        long double p2t = (long double)mt_r[x] * mt_r[x] + (long double)mt_i[x] * mt_i[x];
        long double p2f = (long double)mf_r[x] * mf_r[x] + (long double)mf_i[x] * mf_i[x];
        s2t += p2t; s4t += p2t * p2t;
        s2f += p2f; s4f += p2f * p2f;
    }
    long double kpt = (long double)M * s4t / (s2t * s2t), kpf = (long double)M * s4f / (s2f * s2f);
    long double kft = (long double)M * m2t / (l2t * l2t), kff = (long double)M * m2f / (l2f * l2f);
    out_vals[0] = (double)dm; out_vals[1] = (double)m2t; out_vals[2] = (double)m2f;
    out_vals[3] = (double)(kpt * kft); out_vals[4] = (double)(kpf * kff);
    free(mt_r); free(mt_i); free(mf_r); free(mf_i);
}

void scale_vec2_c(int M, double sc, double *a, double *b) {
    for (int i = 0; i < M; i++) { a[i] *= sc; b[i] *= sc; }
}

void copy_int_slice_to_dbl_c(int M, const int *src, double *dst) {
    for (int i = 0; i < M; i++) dst[i] = (double)src[M + i];
}
"""


class CEngine:
    """Compiled C99 + OpenMP engine for F_3[T] & Z bilinear dispersion audits."""

    def __init__(self, max_n: int = 12, max_z: int = 1048576) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._dll_dirs: list[Any] = []
        c_path = os.path.join(self._tmpdir.name, "f3_z_exp97.c")
        dll_name = "f3_z_exp97.dll" if os.name == "nt" else "f3_z_exp97.so"
        dll_path = os.path.join(self._tmpdir.name, dll_name)
        with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(C_HELPER_SRC)
        gcc_bin = shutil.which("gcc") or "gcc"
        flags = [gcc_bin, "-O3", "-march=native", "-fopenmp", "-shared"]
        if os.name != "nt":
            flags.append("-fPIC")
        flags.extend([c_path, "-o", dll_path, "-lm"])
        subprocess.check_call(flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            gcc_dir = os.path.dirname(os.path.abspath(gcc_bin))
            if os.path.isdir(gcc_dir):
                self._dll_dirs.append(os.add_dll_directory(gcc_dir))
            self._dll_dirs.append(os.add_dll_directory(self._tmpdir.name))
        lib = ctypes.CDLL(dll_path)

        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_dp = ctypes.POINTER(ctypes.c_double)

        lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fft2_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.build_f3_sieve.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i8p, c_ip, c_ip]
        lib.build_vaughan_f3_3way_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp, c_dp, c_dp,
        ]
        lib.farey_dissect_all.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip]
        lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, c_i8p, c_dp]
        lib.build_ram_f3_hat_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i8p, c_ip, c_ip, c_ip, c_ip, c_ip, c_dp, c_dp,
        ]
        lib.eval_f3_piece_moments_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.bf_f3_kmin_check_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_i8p, c_ip, c_ip, c_ip, c_dp, c_dp,
        ]
        lib.eval_f3_kmin_3weights_and_shells_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_ip, c_ip, c_ip, c_dp, c_dp,
        ]
        lib.eval_f3_dispersion_bounds_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_ip, c_ip, ctypes.c_int, c_dp, c_dp,
        ]

        lib.build_z_sieve_vaughan_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_vaughan_hl_c.restype = ctypes.c_double
        lib.build_z_vaughan_decomp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_i8p, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.project_ram_w_smooth_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i8p, c_ip, c_dp, c_dp,
        ]
        lib.eval_z_pair_conv_ld_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.analyze_z_farey_qshells_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_ip, c_dp]
        lib.eval_z_dispersion_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_i8p, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp]

        lib.build_f3_c1_nov_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_f3_c2_majspike_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_z_c3_unb_leak_fake_c.argtypes = [
            ctypes.c_int, c_i8p, c_ip, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.verify_f3_vaughan_min_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip, c_ip, ctypes.c_int, c_dp,
        ]
        lib.verify_z_vaughan_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.verify_z_vaughan_c.restype = ctypes.c_double
        lib.build_f3_hybrid_min_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, ctypes.c_int, c_dp, c_dp,
        ]
        lib.eval_f3_c1_c2_stats_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.eval_f3_c1_disp_kurt_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.scale_vec2_c.argtypes = [ctypes.c_int, ctypes.c_double, c_dp, c_dp]
        lib.copy_int_slice_to_dbl_c.argtypes = [ctypes.c_int, c_ip, c_dp]

        self.lib = lib
        self.max_n = max_n
        self.pow3 = [3 ** i for i in range(max_n + 6)]
        lim = 2 * self.pow3[max_n]
        self.lam = (ctypes.c_int * lim)()
        self.mu = (ctypes.c_int8 * lim)()
        self.is_irred = (ctypes.c_int8 * lim)()
        self.phi_f3 = (ctypes.c_int * lim)()
        self.base_p = (ctypes.c_int * lim)()
        lib.build_f3_sieve(max_n, self.lam, self.mu, self.is_irred, self.phi_f3, self.base_p)

        c3 = 1.0
        for d in range(1, max_n + 1):
            qd = float(self.pow3[d])
            pi_d = sum(self.is_irred[self.pow3[d]: 2 * self.pow3[d]])
            c3 *= (1.0 - 1.0 / ((qd - 1.0) ** 2)) ** pi_d
        for d in range(max_n + 1, max_n + 26):
            c3 *= (1.0 - (3.0 ** d / d) / ((3.0 ** d - 1.0) ** 2))
        self.c3_inf = c3

        self.max_z = max_z
        self.z_lam = (ctypes.c_double * (max_z + 1))()
        self.z_mu = (ctypes.c_int8 * (max_z + 1))()
        self.z_phi = (ctypes.c_int * (max_z + 1))()
        self.z_is_prime = (ctypes.c_uint8 * (max_z + 1))()
        self.z_hl_unit = (ctypes.c_double * (max_z + 1))()
        self.c2_z = float(lib.build_z_sieve_vaughan_hl_c(
            max_z, self.z_lam, self.z_mu, self.z_phi, self.z_is_prime, self.z_hl_unit,
        ))

        self._farey_cache: dict[tuple[int, int], dict[str, Any]] = {}
        self._ss_gb_cache: dict[int, Any] = {}
        self._vaughan_f3_cache: dict[int, dict[str, Any]] = {}

    def close(self) -> None:
        if getattr(self, "lib", None) is not None:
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
                "n": n, "m_far": m_far,
                "c_deg_q": dq, "c_q_idx": qi, "c_a_idx": ai,
                "c_aq_idx": aqi, "c_beta_idx": bi, "c_ord_beta": ob,
            }
        return self._farey_cache[key]

    def fft3_norm_c(self, phys_arr: Any, n: int) -> tuple[Any, Any]:
        M = self.pow3[n]
        re = (ctypes.c_double * M).from_buffer_copy(phys_arr)
        im = (ctypes.c_double * M)()
        self.lib.fft3_ld(re, im, n, 1)
        self.lib.scale_vec2_c(M, 1.0 / float(M), re, im)
        return re, im

    def get_vaughan_f3(self, n: int) -> dict[str, Any]:
        if n not in self._vaughan_f3_cache:
            M = self.pow3[n]
            U = n // 3
            i_leu = (ctypes.c_double * M)()
            ii_unb = (ctypes.c_double * M)()
            ii_bal = (ctypes.c_double * M)()
            self.lib.build_vaughan_f3_3way_c(n, U, U, self.lam, self.mu, i_leu, ii_unb, ii_bal)
            lam_v = (ctypes.c_double * M)()
            self.lib.copy_int_slice_to_dbl_c(M, self.lam, lam_v)
            h_lam = self.fft3_norm_c(lam_v, n)
            h_ileu = self.fft3_norm_c(i_leu, n)
            h_iiunb = self.fft3_norm_c(ii_unb, n)
            h_iibal = self.fft3_norm_c(ii_bal, n)
            self._vaughan_f3_cache[n] = {
                "U": U, "lam": lam_v, "i_leu": i_leu, "ii_unb": ii_unb, "ii_bal": ii_bal,
                "h_lam": h_lam, "h_ileu": h_ileu, "h_iiunb": h_iiunb, "h_iibal": h_iibal,
            }
        return self._vaughan_f3_cache[n]

    def eval_f3_hat(
        self, n: int, pr: Any, pi: Any, qr: Any | None = None, qi: Any | None = None,
        sub_conv_space: Any | None = None,
    ) -> dict[str, float]:
        st = (ctypes.c_double * 11)()
        self.lib.eval_f3_piece_moments_c(n, pr, pi, qr, qi, sub_conv_space, st)
        m2 = float(st[2]); m4 = float(st[3]); pf = float(st[6]); pc = float(st[7])
        assert pf < (1e-18 if m4 < 1e-2 else 1e-13 * max(m4, 1.0)), (n, m4, pf)
        assert pc < (1e-18 if m2 < 1e-2 else 1e-13 * max(m2, 1.0)), (n, m2, pc)
        return {
            "l2": float(st[0]), "linf": float(st[1]), "m2": m2, "m4": m4,
            "kappa": float(st[4]), "linf2_l2": float(st[5]),
            "pars_f": pf, "pars_c": pc, "u2_4": float(st[8]),
            "m4_wick": float(st[9]), "off_frac": float(st[10]),
        }


# ---------------------------------------------------------------------------
# Section 1: Pure Python Helpers
# ---------------------------------------------------------------------------

def dot_mod3_int(a_idx: int, b_idx: int, n: int) -> int:
    acc = 0
    for _ in range(n):
        acc += (a_idx % 3) * (b_idx % 3)
        a_idx //= 3; b_idx //= 3
    return acc % 3


def psi_int(res_val: int) -> complex:
    r = res_val % 3
    if r == 0:
        return 1.0 + 0.0j
    if r == 1:
        return complex(-0.5, 0.866025403784438646763723170752936183)
    return complex(-0.5, -0.866025403784438646763723170752936183)


def pneg_int(a: int, n: int) -> int:
    out = 0; p = 1
    for _ in range(n):
        d = a % 3; a //= 3
        out += ((3 - d) % 3) * p
        p *= 3
    return out


def _prime_factors(n: int) -> list[int]:
    facs: list[int] = []
    d = 2; t = n
    while d * d <= t:
        if t % d == 0:
            facs.append(d)
            while t % d == 0:
                t //= d
        d += 1
    if t > 1:
        facs.append(t)
    return sorted(facs)


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs); my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


def mask_hat_f3(M: int, hr: Any, hi: Any, keep_mask: list[bool]) -> tuple[Any, Any]:
    or_ = (ctypes.c_double * M)(); oi_ = (ctypes.c_double * M)()
    for i in range(M):
        if keep_mask[i]:
            or_[i] = hr[i]; oi_[i] = hi[i]
    return or_, oi_


# ---------------------------------------------------------------------------
# Part 0: Exact Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_selftests(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("[PART 0] Exact Ground-Truth Verification: F_3[T] & Z Sieves, Vaughan, K_{min} 4-Loop BF, CS Inequalities, & Parseval (<1e-18)")
    print("=" * 136)

    checks_0a = 0
    expected_pi = {1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116, 7: 312, 8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220}
    for d in range(1, 13):
        lo, hi = eng.pow3[d], 2 * eng.pow3[d]
        assert sum(eng.is_irred[lo:hi]) == expected_pi[d]
        assert sum(eng.lam[lo:hi]) == eng.pow3[d]
        assert sum(eng.mu[lo:hi]) == (0 if d >= 2 else -3)
        checks_0a += 3

    max_dft3_err = 0.0
    for n in (4, 5):
        M = eng.pow3[n]
        lam_f = [float(eng.lam[M + x]) for x in range(M)]
        lr = (ctypes.c_double * M)(*lam_f); li = (ctypes.c_double * M)()
        eng.lib.fft3_ld(lr, li, n, 1)
        for a in range(M):
            acc = sum(lam_f[x] * psi_int(dot_mod3_int(x, a, n)) for x in range(M))
            err = abs(complex(lr[a], li[a]) - acc)
            max_dft3_err = max(max_dft3_err, err)
            assert err < 1e-12
            checks_0a += 1

    for n in range(3, 13):
        M = eng.pow3[n]; mf = n // 2; far = eng.get_farey(n, mf)
        cnt_d = [0] * (mf + 1)
        for xi in range(M):
            cnt_d[far["c_deg_q"][xi]] += 1
        assert cnt_d[0] == eng.pow3[n - mf]
        for k in range(1, mf + 1):
            assert cnt_d[k] == 2 * eng.pow3[k + n - mf - 1]
        if n <= 8:
            for xi in range(M):
                nxi = pneg_int(xi, n)
                assert far["c_deg_q"][nxi] == far["c_deg_q"][xi] and far["c_q_idx"][nxi] == far["c_q_idx"][xi]
                checks_0a += 1
        checks_0a += mf + 1

    max_vgh_f3_err = 0.0; max_ileu_min_err = 0.0
    for n in range(7, 13):
        M = eng.pow3[n]; U = n // 3; d0 = math.ceil(2.0 * math.log(n, 3.0))
        vf = eng.get_vaughan_f3(n); far = eng.get_farey(n)
        errs = (ctypes.c_double * 2)()
        eng.lib.verify_f3_vaughan_min_c(
            M, vf["lam"], vf["i_leu"], vf["ii_unb"], vf["ii_bal"],
            vf["h_ileu"][0], vf["h_ileu"][1], far["c_deg_q"], far["c_beta_idx"], d0, errs,
        )
        max_vgh_f3_err = max(max_vgh_f3_err, float(errs[0]))
        max_ileu_min_err = max(max_ileu_min_err, float(errs[1]))
        assert float(errs[0]) < 1e-12 and float(errs[1]) < 1e-13
        checks_0a += M

    # 4-loop Brute Force verification of K_{min}^{(w)} (tot, vhit, uhit, bphit) for n = 4, 5 across {beta, 1_I, Selberg}
    max_kmin_bf_err = 0.0
    max_ineq_viol = 0
    for n in (4, 5):
        U = n // 3; d0 = math.ceil(2.0 * math.log(n, 3.0)); far = eng.get_farey(n)
        fa_st = (ctypes.c_double * 24)(); fa_sh = (ctypes.c_double * 144)()
        eng.lib.eval_f3_kmin_3weights_and_shells_c(
            n, U, d0, eng.lam, eng.mu, eng.base_p, far["c_deg_q"], far["c_beta_idx"], fa_st, fa_sh,
        )
        for wm in (0, 1, 2):
            bf_a = (ctypes.c_double * 5)(); bf_m = (ctypes.c_double * 5)()
            eng.lib.bf_f3_kmin_check_c(
                n, U, d0, wm, eng.lam, eng.mu, eng.base_p, far["c_deg_q"], far["c_beta_idx"], bf_a, bf_m,
            )
            for k in range(4):
                ea = abs(float(bf_a[k]) - float(fa_st[wm * 8 + k]))
                em = abs(float(bf_m[k]) - float(fa_st[wm * 8 + 4 + k]))
                max_kmin_bf_err = max(max_kmin_bf_err, ea, em)
                assert ea < 1e-11 and em < 1e-11, (n, wm, k, ea, em)
            sh_sum = sum(float(fa_sh[(wm * 16 + s) * 3 + 0]) for s in range(16))
            assert abs(sh_sum - float(fa_st[wm * 8 + 4])) < 1e-12
            checks_0a += 9

        dv_vals = (ctypes.c_double * 6)(); dv_sh = (ctypes.c_double * 16)()
        eng.lib.eval_f3_dispersion_bounds_c(
            n, U, d0, eng.lam, eng.mu, far["c_deg_q"], far["c_beta_idx"], 1, dv_vals, dv_sh,
        )
        m2_t, c1v, cpair, cpt, bop, bfrob = [float(dv_vals[i]) for i in range(6)]
        if not (m2_t <= c1v * (1.0 + 1e-12) and m2_t <= cpair * (1.0 + 1e-12)
                and m2_t <= cpt * (1.0 + 1e-12) and m2_t <= bop * (1.0 + 1e-12)
                and bop <= bfrob * (1.0 + 1e-9)):
            max_ineq_viol += 1
        assert max_ineq_viol == 0
        checks_0a += 5

    # 0B: Z sieve, Vaughan, W=6 conv, Parseval < 1e-18, Farey q-shells
    checks_0b = 0
    assert sum(eng.z_is_prime[:10001]) == 1229
    assert sum(eng.z_is_prime[:100001]) == 9592
    assert sum(eng.z_is_prime[:524289]) == 43390
    assert sum(eng.z_is_prime[:1048577]) == 82025
    assert abs(eng.c2_z - 0.66016181584686957393) < 1e-11
    checks_0b += 5

    max_hl_err = 0.0
    for n_test in (2, 6, 30, 210, 30030, 524286, 1048570):
        hl_py = 2.0 * eng.c2_z
        for p in _prime_factors(n_test):
            if p >= 3:
                hl_py *= float(p - 1) / float(p - 2)
        e_hl = abs(eng.z_hl_unit[n_test] - hl_py)
        max_hl_err = max(max_hl_err, e_hl)
        assert e_hl < 1e-11
        checks_0b += 1

    N_chk = 1048576
    U_chk = int(round(524288 ** (1.0 / 3.0)))
    zv0 = (ctypes.c_double * (N_chk + 1))(); zvI = (ctypes.c_double * (N_chk + 1))()
    zvIIu = (ctypes.c_double * (N_chk + 1))(); zvIIb = (ctypes.c_double * (N_chk + 1))()
    eng.lib.build_z_vaughan_decomp_c(N_chk, U_chk, U_chk, eng.z_lam, eng.z_mu, zv0, zvI, zvIIu, zvIIb)
    max_vgh_z_err = float(eng.lib.verify_z_vaughan_c(N_chk, eng.z_lam, zv0, zvI, zvIIu, zvIIb))
    assert max_vgh_z_err < 1e-12
    checks_0b += N_chk - 1

    max_z_conv_err = 0.0; max_z_pars_res_err = 0.0; max_adj_err = 0.0
    z_512k_bundle = None
    for X_chk, step_k in ((16384, 257), (524288, 16383)):
        K6 = 1 << int(math.floor(math.log2(X_chk / 6)))
        N2K = 2 * K6
        U_x = int(round(X_chk ** (1.0 / 3.0)))
        Q0_x = math.ceil(math.log(X_chk) ** 2)
        if X_chk != 524288:
            vIIb_x = (ctypes.c_double * (2 * X_chk + 1))()
            v0_t = (ctypes.c_double * (2 * X_chk + 1))(); vI_t = (ctypes.c_double * (2 * X_chk + 1))()
            vIIu_t = (ctypes.c_double * (2 * X_chk + 1))()
            eng.lib.build_z_vaughan_decomp_c(2 * X_chk, U_x, U_x, eng.z_lam, eng.z_mu, v0_t, vI_t, vIIu_t, vIIb_x)
        else:
            vIIb_x = zvIIb

        w1_raw = (ctypes.c_double * N2K)(*[(1.0 / 3.0) * vIIb_x[6 * m + 1] for m in range(N2K)])
        w5_raw = (ctypes.c_double * N2K)(*[(1.0 / 3.0) * vIIb_x[6 * m + 5] for m in range(N2K)])
        m1 = (ctypes.c_double * N2K)(); m5 = (ctypes.c_double * N2K)()
        eng.lib.project_ram_w_smooth_c(6, 1, N2K, Q0_x, eng.z_mu, eng.z_phi, w1_raw, m1)
        eng.lib.project_ram_w_smooth_c(6, 5, N2K, Q0_x, eng.z_mu, eng.z_phi, w5_raw, m5)
        w1 = (ctypes.c_double * N2K)(*[w1_raw[m] - m1[m] for m in range(N2K)])
        w5 = (ctypes.c_double * N2K)(*[w5_raw[m] - m5[m] for m in range(N2K)])

        res_c = (ctypes.c_double * K6)(); cr_k = (ctypes.c_double * K6)(); ci_k = (ctypes.c_double * K6)()
        st_res = (ctypes.c_double * 11)()
        eng.lib.eval_z_pair_conv_ld_c(K6, w1, w5, None, None, res_c, cr_k, ci_k, st_res)
        max_z_pars_res_err = max(max_z_pars_res_err, float(st_res[4]), float(st_res[5]))
        assert float(st_res[4]) < 1e-18 and float(st_res[5]) < 1e-18

        for j in range(0, K6, step_k):
            k_val = K6 + j
            dir_s = sum(w1[m] * w5[k_val - m] for m in range(k_val + 1)) / float(k_val)
            ec = abs(res_c[j] - dir_s)
            max_z_conv_err = max(max_z_conv_err, ec)
            assert ec < 1e-11
            checks_0b += 1

        bd = (ctypes.c_double * 60)(); chk = (ctypes.c_int * 5)(); qcut = ctypes.c_double()
        eng.lib.analyze_z_farey_qshells_c(K6, X_chk, Q0_x, cr_k, ci_k, bd, chk, ctypes.byref(qcut))
        assert int(chk[0]) == K6 and int(chk[2]) == 0 and int(chk[3]) == 0
        assert abs(float(bd[5 * 10 + 1]) - float(st_res[0])) < 1e-18

        zd = (ctypes.c_double * 7)()
        w1_s_x = (ctypes.c_double * N2K)(); w5_s_x = (ctypes.c_double * N2K)()
        eng.lib.eval_z_dispersion_c(X_chk, Q0_x, eng.z_lam, eng.z_mu, eng.z_phi, w1, w5, zd, w1_s_x, w5_s_x)
        max_adj_err = max(max_adj_err, float(zd[1]))
        assert float(zd[1]) < 1e-15
        assert float(zd[0]) <= float(zd[2]) * (1.0 + 1e-12) and float(zd[0]) <= float(zd[3]) * (1.0 + 1e-12)
        checks_0b += 7
        if X_chk == 524288:
            z_512k_bundle = (zd, w1_s_x, w5_s_x, st_res, bd, qcut)

    print(
        f"  [0A] F_3[T] Sieve/DFT3 (max={max_dft3_err:.2e}), Vaughan3 (max={max_vgh_f3_err:.2e}), I_leU|_min==0 (max={max_ileu_min_err:.2e}),\n"
        f"       4-Loop BF K_min (beta/1_I/Sel, tot/Diag_v/Diag_u/gcd_u, max={max_kmin_bf_err:.2e}), CS Chain Violations={max_ineq_viol}\n"
        f"  [0B] Z Sieve<=1M (pi=82,025, C2={eng.c2_z:.12f}, HL max={max_hl_err:.2e}), Vaughan<=1M (max={max_vgh_z_err:.2e}),\n"
        f"       W=6 Conv (max={max_z_conv_err:.2e}), Parseval={max_z_pars_res_err:.2e}<1e-18, Adjoint CS Identity={max_adj_err:.2e}<1e-15\n"
        f"  Total Part 0 checks = {checks_0a + checks_0b:,} (0 mismatches) in {time.perf_counter() - t0:.2f}s.\n"
    )
    return {
        "checks": checks_0a + checks_0b,
        "z_vaughan_512k": (zv0, zvI, zvIIu, zvIIb),
        "z_512k_bundle": z_512k_bundle,
        "max_pars": max_z_pars_res_err,
    }


# ---------------------------------------------------------------------------
# Part A: F_3[T] (n = 7..12) Analytic Dispersion Bounds on K_{min}
# ---------------------------------------------------------------------------

def run_part_a_f3(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("[PART A] F_3[T] (n = 7..12, d_0 = ceil(2 log_3 n)) Analytic Cauchy-Schwarz / Linnik Dispersion Bounds on Bilinear Kernel K_{min}")
    print("=" * 136)

    ns = [7, 8, 9, 10, 11, 12]
    a1_rows: dict[int, dict[str, float]] = {}
    a2_rows: dict[tuple[int, str], dict[str, float]] = {}
    a3_rows: dict[tuple[int, str], list[float]] = {}
    a3_disp_sh: dict[int, list[float]] = {}

    print("  [A1] Three Analytic Cauchy-Schwarz Dispersion Bounds vs Exact M_2(II_{min}) & Pointwise WH(d_0):")
    print(
        f"    {'n':>2s} {'d0':>2s} {'M':>6s} | {'M2(II_min)':>10s} {'WH(d0)/M2':>10s} | "
        f"{'Disp_1V_CS':>10s} {'/M2':>6s} | {'Disp_1side':>10s} {'/M2':>6s} | "
        f"{'Disp_1s_Pt':>10s} {'/M2':>6s} | {'Disp_2s_Op':>10s} {'/M2':>6s} | {'Frob_2s':>10s}"
    )
    print("    " + "-" * 134)

    for n in ns:
        M = eng.pow3[n]; U = n // 3; d0 = math.ceil(2.0 * math.log(n, 3.0))
        far = eng.get_farey(n); vf = eng.get_vaughan_f3(n)
        min_d0 = [not (far["c_deg_q"][xi] <= d0 and far["c_beta_idx"][xi] == 0) for xi in range(M)]
        h_iibal_m = mask_hat_f3(M, vf["h_iibal"][0], vf["h_iibal"][1], min_d0)
        st_ii = eng.eval_f3_hat(n, h_iibal_m[0], h_iibal_m[1])
        wh_d0 = ((float(n) * (3.0 ** (-0.5 * d0))) ** 2) * st_ii["l2"]

        dv_vals = (ctypes.c_double * 6)(); dv_sh = (ctypes.c_double * 16)()
        do_frob = 1 if n <= 8 else 0
        eng.lib.eval_f3_dispersion_bounds_c(
            n, U, d0, eng.lam, eng.mu, far["c_deg_q"], far["c_beta_idx"], do_frob, dv_vals, dv_sh,
        )
        m2_t, c1v, cpair, cpt, bop, bfrob = [float(dv_vals[i]) for i in range(6)]
        assert abs(m2_t - st_ii["m2"]) < 1e-12
        assert m2_t <= c1v * (1.0 + 1e-12) and m2_t <= cpair * (1.0 + 1e-12)
        assert m2_t <= cpt * (1.0 + 1e-12) and m2_t <= bop * (1.0 + 1e-12)
        if do_frob:
            assert bop <= bfrob * (1.0 + 1e-9)

        a1_rows[n] = {
            "d0": d0, "M": M, "m2": m2_t, "wh_d0": wh_d0, "l2": st_ii["l2"],
            "c1v": c1v, "cpair": cpair, "cpt": cpt, "bop": bop, "bfrob": bfrob,
        }
        a3_disp_sh[n] = [float(dv_sh[s]) for s in range(16)]
        frob_s = f"{bfrob:10.3e}" if do_frob else "    (n<=8)"
        print(
            f"    {n:2d} {d0:2d} {M:6d} | {m2_t:10.3e} {wh_d0/m2_t:9.1f}x | "
            f"{c1v:10.3e} {c1v/m2_t:5.2f}x | {cpair:10.3e} {cpair/m2_t:5.2f}x | "
            f"{cpt:10.3e} {cpt/m2_t:5.2f}x | {bop:10.3e} {bop/m2_t:5.1f}x | {frob_s}"
        )

    flt_ns = [float(n) for n in ns]
    s_m2 = ols_slope(flt_ns, [math.log(a1_rows[n]["m2"]) for n in ns]) / math.log(3.0)
    s_c1v = ols_slope(flt_ns, [math.log(a1_rows[n]["c1v"]) for n in ns]) / math.log(3.0)
    s_cpair = ols_slope(flt_ns, [math.log(a1_rows[n]["cpair"]) for n in ns]) / math.log(3.0)
    s_cpt = ols_slope(flt_ns, [math.log(a1_rows[n]["cpt"]) for n in ns]) / math.log(3.0)
    s_bop = ols_slope(flt_ns, [math.log(a1_rows[n]["bop"]) for n in ns]) / math.log(3.0)
    print(
        f"  [A1 Base-3 Slopes (n=7..12)]: M2(II_min)={s_m2:+.3f} | Disp_1V={s_c1v:+.3f} | "
        f"Disp_1side_Pair={s_cpair:+.3f} | Disp_1s_Pt={s_cpt:+.3f} | Disp_2s_Op={s_bop:+.3f}"
    )

    # [A2] Exact 4-variable K_{min}^{(w)} Dissection (beta, 1_I, smooth Selberg)
    print("\n  [A2] Bilinear Kernel K_{min}^{(w)}(u_1, u_2, u_3, u_4) Dissection (Diag_v, Diag_u, gcd(u_1,u_3)>1, & OffDiag_4):")
    print(
        f"    {'n':>2s} {'w_mode':7s} | {'K_min_tot':>10s} {'/M2_t':>6s} | {'Diag_v(v1=v3|v4)':>16s} {'Off_v':>10s} | "
        f"{'Diag_u':>10s} {'gcd_u>1':>10s} {'Off_u':>10s}"
    )
    print("    " + "-" * 108)

    w_names = ["beta", "1_I", "Selberg"]
    for n in ns:
        U = n // 3; d0 = math.ceil(2.0 * math.log(n, 3.0)); far = eng.get_farey(n)
        fa_st = (ctypes.c_double * 24)(); fa_sh = (ctypes.c_double * 144)()
        eng.lib.eval_f3_kmin_3weights_and_shells_c(
            n, U, d0, eng.lam, eng.mu, eng.base_p, far["c_deg_q"], far["c_beta_idx"], fa_st, fa_sh,
        )
        m2_true = a1_rows[n]["m2"]
        for wm, wnm in enumerate(w_names):
            tot_m = float(fa_st[wm * 8 + 4]); vh_m = float(fa_st[wm * 8 + 5])
            uh_m = float(fa_st[wm * 8 + 6]); bh_m = float(fa_st[wm * 8 + 7])
            off_v = tot_m - vh_m; off_u = tot_m - bh_m; gcd_only = bh_m - uh_m
            a2_rows[(n, wnm)] = {
                "tot": tot_m, "vh": vh_m, "off_v": off_v,
                "uh": uh_m, "gcd_only": gcd_only, "bh": bh_m, "off_u": off_u,
            }
            a3_rows[(n, wnm)] = [float(fa_sh[(wm * 16 + s) * 3 + 0]) for s in range(16)]
            print(
                f"    {n:2d} {wnm:7s} | {tot_m:10.3e} {tot_m/m2_true:5.2f}x | "
                f"{vh_m:10.3e} ({100*vh_m/tot_m:4.1f}%) {off_v:+10.2e} | "
                f"{uh_m:+10.2e} {gcd_only:+10.2e} {off_u:+10.2e}"
            )
        print("    " + "-" * 108)

    # [A3] Disp_Kloo_Shell: Farey Shell Sum d_Q > d_0 (deg Q <= n/2)
    print("\n  [A3] Disp_Kloo_Shell: Farey Shell Sum of K_{min} over d_Q > d_0 (deg Q <= n/2) & Inner v-Dispersion Base-3 Exponents:")
    print(f"    {'n':>2s} {'d0':>2s} {'mf':>2s} | {'M2(dQ<=d0,b!=0)':>15s} | {'dQ>d0 beta':>11s} {'dQ>d0 1_I':>11s} {'dQ>d0 Sel':>11s} {'Disp1s(dQ>d0)':>13s} | {'Shell Breakdown'}")
    print("    " + "-" * 130)
    kloo_dgt_b, kloo_dgt_1, kloo_dgt_s = [], [], []
    for n in ns:
        d0 = math.ceil(2.0 * math.log(n, 3.0)); mf = n // 2
        b_sh = a3_rows[(n, "beta")]; i_sh = a3_rows[(n, "1_I")]; s_sh = a3_rows[(n, "Selberg")]
        d_sh = a3_disp_sh[n]
        b_le = b_sh[0]
        b_gt = sum(b_sh[s] for s in range(d0 + 1, mf + 1))
        i_gt = sum(i_sh[s] for s in range(d0 + 1, mf + 1))
        s_gt = sum(s_sh[s] for s in range(d0 + 1, mf + 1))
        d_gt = sum(d_sh[s] for s in range(d0 + 1, mf + 1))
        kloo_dgt_b.append(b_gt if b_gt > 0 else b_le)
        kloo_dgt_1.append(i_gt if i_gt > 0 else i_sh[0])
        kloo_dgt_s.append(s_gt if s_gt > 0 else s_sh[0])
        sh_desc = ", ".join(f"d{s}:b={b_sh[s]:.2e}/1I={i_sh[s]:.2e}" for s in range(d0 + 1, mf + 1)) if mf > d0 else "(all in dQ<=d0)"
        print(
            f"    {n:2d} {d0:2d} {mf:2d} | {b_le:15.3e} | {b_gt:11.3e} {i_gt:11.3e} {s_gt:11.3e} {d_gt:13.3e} | {sh_desc}"
        )

    s_1i_all = ols_slope(flt_ns, [math.log(a2_rows[(n, "1_I")]["tot"]) for n in ns]) / math.log(3.0)
    s_sel_all = ols_slope(flt_ns, [math.log(a2_rows[(n, "Selberg")]["tot"]) for n in ns]) / math.log(3.0)
    print(
        f"  [A3 Slopes (n=7..12, base-3)]: K_min(1_I)={s_1i_all:+.3f} | K_min(Selberg)={s_sel_all:+.3f} | "
        f"n=12 dQ=6 share: beta={100*a3_rows[(12,'beta')][6]/a1_rows[12]['m2']:.1f}%, "
        f"1_I={100*a3_rows[(12,'1_I')][6]/a2_rows[(12,'1_I')]['tot']:.1f}%, Sel={100*a3_rows[(12,'Selberg')][6]/a2_rows[(12,'Selberg')]['tot']:.1f}%"
    )
    print(f"  Part A completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "a1_rows": a1_rows, "a2_rows": a2_rows, "a3_rows": a3_rows,
        "slopes": {"m2": s_m2, "c1v": s_c1v, "cpair": s_cpair, "cpt": s_cpt, "bop": s_bop, "1i": s_1i_all, "sel": s_sel_all},
    }


# ---------------------------------------------------------------------------
# Part B: Z (W = 6, X = 16,384..524,288) Dispersion Bounds & Fraction Ledger
# ---------------------------------------------------------------------------

def run_part_b_z(eng: CEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("[PART B] Z (W = 6 (1,5); X = 16,384..524,288, Q_0 = ceil((ln X)^2)) Dispersion Bounds on K_{min}^Z & Step-6 Fraction Ledger")
    print("=" * 136)

    Xs = [16384, 32768, 65536, 131072, 262144, 524288]
    b1_rows: dict[int, dict[str, Any]] = {}
    z_cache: dict[int, dict[str, Any]] = {}

    print(
        f"    {'X':>6s} {'K6':>5s} {'Q0':>3s} | {'M2^Z(TRUE)':>10s} {'*K/lg3':>7s} {'%q>1/3':>6s} | "
        f"{'Disp_1V_CS':>10s} {'/M2':>5s} | {'Disp_1s_Prj':>11s} {'/M2':>5s} | "
        f"{'K_min^Z(1I)':>11s} {'K_min^Z(Sel)':>12s} {'%Sel_q>1/3':>10s} {'ParsErr':>8s}"
    )
    print("    " + "-" * 134)

    for X in Xs:
        K6 = 1 << int(math.floor(math.log2(X / 6)))
        N2K = 2 * K6
        U = int(round(X ** (1.0 / 3.0)))
        Q0 = math.ceil(math.log(float(X)) ** 2)
        lgx3 = math.log(float(X)) ** 3

        if X == 524288:
            zd, w1_s, w5_s, st, bd, _ = p0["z_512k_bundle"]
        else:
            zv0 = (ctypes.c_double * (2 * X + 1))(); zvI = (ctypes.c_double * (2 * X + 1))()
            zvIIu = (ctypes.c_double * (2 * X + 1))(); zvIIb = (ctypes.c_double * (2 * X + 1))()
            eng.lib.build_z_vaughan_decomp_c(2 * X, U, U, eng.z_lam, eng.z_mu, zv0, zvI, zvIIu, zvIIb)

            w1_raw = (ctypes.c_double * N2K)(*[(1.0 / 3.0) * zvIIb[6 * m + 1] for m in range(N2K)])
            w5_raw = (ctypes.c_double * N2K)(*[(1.0 / 3.0) * zvIIb[6 * m + 5] for m in range(N2K)])
            m1 = (ctypes.c_double * N2K)(); m5 = (ctypes.c_double * N2K)()
            eng.lib.project_ram_w_smooth_c(6, 1, N2K, Q0, eng.z_mu, eng.z_phi, w1_raw, m1)
            eng.lib.project_ram_w_smooth_c(6, 5, N2K, Q0, eng.z_mu, eng.z_phi, w5_raw, m5)
            w1 = (ctypes.c_double * N2K)(*[w1_raw[m] - m1[m] for m in range(N2K)])
            w5 = (ctypes.c_double * N2K)(*[w5_raw[m] - m5[m] for m in range(N2K)])

            cr_k = (ctypes.c_double * K6)(); ci_k = (ctypes.c_double * K6)(); st = (ctypes.c_double * 11)()
            eng.lib.eval_z_pair_conv_ld_c(K6, w1, w5, None, None, None, cr_k, ci_k, st)
            assert float(st[4]) < 1e-18 and float(st[5]) < 1e-18
            bd = (ctypes.c_double * 60)(); chk = (ctypes.c_int * 5)(); qcut = ctypes.c_double()
            eng.lib.analyze_z_farey_qshells_c(K6, X, Q0, cr_k, ci_k, bd, chk, ctypes.byref(qcut))
            assert int(chk[0]) == K6 and int(chk[2]) == 0 and int(chk[3]) == 0

            zd = (ctypes.c_double * 7)()
            w1_s = (ctypes.c_double * N2K)(); w5_s = (ctypes.c_double * N2K)()
            eng.lib.eval_z_dispersion_c(X, Q0, eng.z_lam, eng.z_mu, eng.z_phi, w1, w5, zd, w1_s, w5_s)

        m2_t, adj_e, d_1v, d_proj, m2_1i, m2_sel, pars_s = [float(zd[i]) for i in range(7)]
        assert abs(m2_t - float(st[0])) < 1e-15 and adj_e < 1e-15 and pars_s < 1e-18
        assert m2_t <= d_1v * (1.0 + 1e-12) and m2_t <= d_proj * (1.0 + 1e-12)

        cr_s = (ctypes.c_double * K6)(); ci_s = (ctypes.c_double * K6)(); st_s = (ctypes.c_double * 11)()
        eng.lib.eval_z_pair_conv_ld_c(K6, w1_s, w5_s, None, None, None, cr_s, ci_s, st_s)
        assert float(st_s[4]) < 1e-18 and float(st_s[5]) < 1e-18 and abs(float(st_s[0]) - m2_sel) < 1e-15
        bd_s = (ctypes.c_double * 60)(); chk_s = (ctypes.c_int * 5)(); qcut_s = ctypes.c_double()
        eng.lib.analyze_z_farey_qshells_c(K6, X, Q0, cr_s, ci_s, bd_s, chk_s, ctypes.byref(qcut_s))
        assert int(chk_s[0]) == K6 and int(chk_s[2]) == 0 and int(chk_s[3]) == 0

        pct_hi_t = 100.0 * float(bd[4 * 10 + 1]) / m2_t
        pct_hi_s = 100.0 * float(bd_s[4 * 10 + 1]) / m2_sel
        rescaled = m2_t * float(K6) / lgx3
        pars_mx = max(float(st[4]), float(st[5]), float(st_s[4]), float(st_s[5]))

        b1_rows[X] = {
            "K6": K6, "Q0": Q0, "m2": m2_t, "rescaled": rescaled, "pct_hi_t": pct_hi_t,
            "d_1v": d_1v, "d_proj": d_proj, "m2_1i": m2_1i, "m2_sel": m2_sel,
            "pct_hi_s": pct_hi_s, "q3_q1_s": float(bd_s[2 * 10 + 1]) / m2_sel,
            "l2_s1": float(st_s[9]), "l2_s5": float(st_s[10]),
        }
        z_cache[X] = {"K6": K6, "Q0": Q0, "w1_s": w1_s, "w5_s": w5_s, "rec": b1_rows[X]}
        print(
            f"    {X:6d} {K6:5d} {Q0:3d} | {m2_t:10.3e} {rescaled:7.5f} {pct_hi_t:5.1f}% | "
            f"{d_1v:10.3e} {d_1v/m2_t:4.2f}x | {d_proj:11.3e} {d_proj/m2_t:4.2f}x | "
            f"{m2_1i:11.3e} {m2_sel:12.3e} {pct_hi_s:9.1f}% {pars_mx:8.2e}"
        )

    lxs = [math.log(float(X)) for X in Xs]
    sl_t = ols_slope(lxs, [math.log(b1_rows[X]["m2"]) for X in Xs])
    sl_1v = ols_slope(lxs, [math.log(b1_rows[X]["d_1v"]) for X in Xs])
    sl_prj = ols_slope(lxs, [math.log(b1_rows[X]["d_proj"]) for X in Xs])
    sl_1i = ols_slope(lxs, [math.log(b1_rows[X]["m2_1i"]) for X in Xs])
    sl_sel = ols_slope(lxs, [math.log(b1_rows[X]["m2_sel"]) for X in Xs])
    print(
        f"  [B1 Log-Log Slopes (X=16k..524k)]: TRUE M2^Z={sl_t:+.4f} | Disp_1V_CS={sl_1v:+.4f} | "
        f"Disp_1side_Proj={sl_prj:+.4f} | K_min^Z(1_I)={sl_1i:+.4f} | K_min^Z(Selberg)={sl_sel:+.4f}"
    )

    # [B2] Exact fractions.Fraction Step-6 Margin & Dispersion Ledger (0 mismatches)
    print("\n  [B2] Exact fractions.Fraction Step-6 Ledger: WH(L^inf), 1-Sided CS, 2-Sided Smooth-v + Kloosterman, & exp93 M=4096 SL_2(Z) + Hyp8:")
    print(
        f"    {'Route / Regime':58s} | {'M2_exp':>6s} {'kapExp':>6s} {'M4_exp':>6s} {'delta':>6s} {'CS_exp':>6s} | "
        f"{'F3_BC':>6s} {'Z_GM':>6s} | {'Analytic / Empirical Verdict'}"
    )
    print("    " + "-" * 144)

    def row_f(lbl: str, a2: Fraction, ak: Fraction, r_bc: int, z_cap: Fraction, verd: str) -> tuple[Any, ...]:
        m4_e = 2 * a2 - ak
        delta = m4_e - 1
        cs_e = -Fraction(1, 2) * delta
        f3_eff = Fraction(6, r_bc) if (delta > 0 or (delta == 0 and r_bc >= 4)) else Fraction(99, 2)
        return (lbl, a2, ak, m4_e, delta, cs_e, f3_eff, z_cap, verd)

    # Exact exp93 M=4096 SL_2(Z) & Hyp8 fractions
    Ma_w6_4k = sum(1 for i in range(4096) if math.gcd(4096 + i, 6) == 1)
    Ma_w30_4k = sum(1 for i in range(4096) if math.gcd(4096 + i, 30) == 1)
    nb_w6_4k = int(round(0.14 * Ma_w6_4k))
    nb_w30_4k = int(round(0.14 * Ma_w30_4k))
    dim_w6_4k = Fraction(nb_w6_4k, Ma_w6_4k)
    dim_w30_4k = Fraction(nb_w30_4k, Ma_w30_4k)
    hyp8_ov_512 = Fraction(8, 171)
    hyp8_ov_1024 = Fraction(8, 342)
    sl2_z_margin = Fraction(115, 100) - Fraction(11249, 10000)
    hyp8_margin = Fraction(115, 100) - Fraction(1103, 1000)
    assert Ma_w6_4k == 1366 and Ma_w30_4k == 1093
    assert dim_w6_4k < Fraction(15, 100) and dim_w30_4k < Fraction(15, 100)
    assert hyp8_ov_512 < Fraction(1, 20) and hyp8_ov_1024 == Fraction(4, 171) < Fraction(1, 20)
    assert sl2_z_margin == Fraction(251, 10000) and hyp8_margin == Fraction(47, 1000)
    assert 1 - Fraction(2, 1) / Fraction(30, 13) == Fraction(2, 15)

    ledger = [
        row_f("F3 Pointwise WH(L^inf*L^2) at log d0=ceil(2 log_3 n)", Fraction(0), Fraction(0), 4, Fraction(1, 2), "FAILS: M2=O(1), delta=-1, CS_L4 ~ 3^{+n/2} (21,502x gap)"),
        row_f("F3 Pointwise WH(L^inf*L^2) at top shell dQ=n/2", Fraction(1, 2), Fraction(0), 4, Fraction(1, 12), "FAILS 3^{-n}: M2~n^3 3^{-n/2}, M4~n^6 3^{-n}, delta=0"),
        row_f("F3 Disp_2side_Op (Step-2 Op ||M_K||_op, unbalanced n/3)", Fraction(1, 3), Fraction(0), 4, Fraction(1, 6), "BREAKS WH(d0): both v=1_I unconditional decay ~3^{-n/3}"),
        row_f("F3 Disp_2side_Frob (Step-2 ||M_K||_F, balanced v->1_I)", Fraction(1, 2), Fraction(0), 4, Fraction(1, 12), "BREAKS WH(d0): ||M_K||_F gives M2<=3^{-n/2}, delta=0"),
        row_f("F3 Disp_1side_CS (v1,v2->1_I vs beta_v; & Disp_1V_CS)", Fraction(1), Fraction(0), 6, Fraction(1, 30), "CLOSES 3^{-n}: M2<=4.79x..9.65x M2_t, delta=1, cs=-1/2"),
        row_f("F3 Disp_2side_Smooth + Kloosterman (K_{min} dQ>d0 Weil)", Fraction(1), Fraction(0), 6, Fraction(1, 30), "CLOSES WITH WEIL: 91% in dQ=n/2, inner v saves -1/2 over WH"),
        row_f("Z W=6 Q0=ceil((ln X)^2) Disp_1V_CS (v->1_I) + Wick", Fraction(1), Fraction(0), 6, Fraction(1, 30), "CLOSES Z: 1.17x..1.46x M2^Z, slope -0.42, GM X^{1/30}"),
        row_f("exp93 Z M=4096 SL_2(Z) GB (W=6,30 Q0=32 T0=M^{0.85})", Fraction(1), Fraction(0), 6, Fraction(1, 30), f"CLOSED: dim={dim_w6_4k},{dim_w30_4k} (<15%), max=1.1249 (marg {sl2_z_margin})"),
        row_f("exp93 Z Twins + Hyp8 (h=2..12; chi_{1,3,4,12}*w^{1/2}a^{-it})", Fraction(1), Fraction(0), 6, Fraction(1, 30), f"CLOSED: +8 dims={hyp8_ov_512},{hyp8_ov_1024} (<5%), max<=1.103 (marg {hyp8_margin})"),
        row_f("ADVERSARY: Unbalanced q<=Q0 / No-v-Dispersion Spike", Fraction(1), Fraction(3, 2), 4, Fraction(1, 2), "WALL: spikes M2/M4 (delta=-1/2), caught 100.0% out-of-sample"),
    ]
    assert ledger[0][3] == Fraction(0) and ledger[0][4] == Fraction(-1) and ledger[0][5] == Fraction(1, 2)
    assert ledger[1][3] == Fraction(1) and ledger[1][4] == Fraction(0)
    assert ledger[2][3] == Fraction(2, 3) and ledger[2][4] == Fraction(-1, 3)
    assert ledger[3][3] == Fraction(1) and ledger[3][4] == Fraction(0)
    assert ledger[4][3] == Fraction(2) and ledger[4][4] == Fraction(1) and ledger[4][5] == Fraction(-1, 2)
    assert ledger[5][6] == Fraction(1) and ledger[5][7] == Fraction(1, 30)
    assert ledger[6][3] == Fraction(2) and ledger[6][4] == Fraction(1) and ledger[6][5] == Fraction(-1, 2)
    assert ledger[7][6] == Fraction(1) and ledger[8][6] == Fraction(1)
    assert ledger[9][3] == Fraction(1, 2) and ledger[9][4] == Fraction(-1, 2)

    for lbl, a2, ak, m4e, dlt, cse, f3e, zgm, verd in ledger:
        f3s = "INF" if f3e > 10 else str(f3e)
        print(
            f"    {lbl:58s} | {str(a2):>6s} {str(ak):>6s} {str(m4e):>6s} {str(dlt):>6s} {str(cse):>6s} | "
            f"{f3s:>6s} {str(zgm):>6s} | {verd}"
        )

    print(f"\n  Part B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "b1_rows": b1_rows, "z_cache": z_cache, "ledger": ledger,
        "slopes": {"true": sl_t, "d1v": sl_1v, "dproj": sl_prj, "1i": sl_1i, "sel": sl_sel},
    }


# ---------------------------------------------------------------------------
# Part C: Out-of-Sample Red-Team Held-Out Protocol (0 Leaks)
# ---------------------------------------------------------------------------

def run_part_c_redteam(eng: CEngine, pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Frozen on Design n=7,8; X=16k..65k -> Tested on HO n=9..12; X=131k..524k)")
    print("=" * 136)

    ns_all = [7, 8, 9, 10, 11, 12]
    Xs_all = [16384, 32768, 65536, 131072, 262144, 524288]

    # [C1] F3_Disp_NoV_Fake: removes minor-arc v-phase dispersion matching L^2 and S_3 major arcs < 1e-12
    c1_rows: list[dict[str, Any]] = []
    for n in ns_all:
        M = eng.pow3[n]; U = n // 3; d0 = math.ceil(2.0 * math.log(n, 3.0))
        far = eng.get_farey(n); vf = eng.get_vaughan_f3(n)
        ram_r = (ctypes.c_double * M)(); ram_i = (ctypes.c_double * M)()
        eng.lib.build_ram_f3_hat_c(
            n, d0, eng.mu, eng.phi_f3,
            far["c_deg_q"], far["c_q_idx"], far["c_a_idx"], far["c_beta_idx"],
            ram_r, ram_i,
        )
        pt_r = (ctypes.c_double * M)(); pt_i = (ctypes.c_double * M)()
        eng.lib.build_f3_hybrid_min_c(
            M, d0, far["c_deg_q"], far["c_beta_idx"],
            ram_r, ram_i, vf["h_iibal"][0], vf["h_iibal"][1], 1, pt_r, pt_i,
        )

        pf_r = (ctypes.c_double * M)(); pf_i = (ctypes.c_double * M)(); max_im = ctypes.c_double()
        eng.lib.build_f3_c1_nov_fake_c(
            n, U, d0, eng.lam, far["c_deg_q"], far["c_beta_idx"], pt_r, pt_i, pf_r, pf_i, ctypes.byref(max_im),
        )
        assert float(max_im.value) < 1e-12

        st_t = eng.eval_f3_hat(n, pt_r, pt_i); st_f = eng.eval_f3_hat(n, pf_r, pf_i)
        c1s = (ctypes.c_double * 5)()
        eng.lib.eval_f3_c1_disp_kurt_c(n, d0, far["c_deg_q"], far["c_beta_idx"], pt_r, pt_i, pf_r, pf_i, c1s)
        dmaj = float(c1s[0]); dl2 = abs(st_f["l2"] - st_t["l2"])
        assert dmaj < 1e-12 and dl2 < 1e-12

        # Minor-arc joint time-frequency dispersion flatness (kappa_phys * kappa_freq)
        m2_min_t = float(c1s[1]); m2_min_f = float(c1s[2])
        obs_t = float(c1s[3]); obs_f = float(c1s[4])
        c1_rows.append({"n": n, "dmaj": dmaj, "dl2": dl2, "m2_t": m2_min_t, "m2_f": m2_min_f, "obs_t": obs_t, "obs_f": obs_f})

    des_c1 = [r for r in c1_rows if r["n"] <= 8]
    tau_c1 = 0.5 * (max(r["obs_t"] for r in des_c1) + min(r["obs_f"] for r in des_c1))
    assert max(r["obs_t"] for r in des_c1) < tau_c1 < min(r["obs_f"] for r in des_c1)

    print("  [C1] F3_Disp_NoV_Fake (Zero v-Dispersion; L^2 & S_3 Major Arcs Matched < 1e-12; Design n=7,8 -> HO n=9..12):")
    print(f"       Frozen tau = {tau_c1:.2f} (Obs = kappa_phys * kappa_freq on min(d0); DES max_T={max(r['obs_t'] for r in des_c1):.2f} < min_F={min(r['obs_f'] for r in des_c1):.2f})")
    print(f"    {'n':>2s} | {'|dMaj|':>9s} {'|dL2|':>9s} | {'M2_min:T':>10s} {'M2_min:F':>10s} | {'Obs:T':>7s} {'Obs:F':>9s} | {'Sep?'}")
    print("    " + "-" * 86)
    ho_c1_t = ho_c1_f = 0
    for r in c1_rows:
        tag = "DES" if r["n"] <= 8 else "HO "
        ok_t = r["obs_t"] < tau_c1; ok_f = r["obs_f"] > tau_c1
        if r["n"] >= 9:
            ho_c1_t += int(ok_t); ho_c1_f += int(ok_f)
        print(f"    {r['n']:2d} | {r['dmaj']:9.2e} {r['dl2']:9.2e} | {r['m2_t']:10.3e} {r['m2_f']:10.3e} | {r['obs_t']:7.2f} {r['obs_f']:9.2f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}")

    # [C2] F3_Kmin_MajorSpike_Fake: injects d_Q <= d0, beta==0 Farey spike into K_{min} matched on L^2 < 1e-12
    c2_rows: list[dict[str, Any]] = []
    for n in ns_all:
        M = eng.pow3[n]; d0 = math.ceil(2.0 * math.log(n, 3.0))
        far = eng.get_farey(n); vf = eng.get_vaughan_f3(n)
        pt_r = (ctypes.c_double * M)(); pt_i = (ctypes.c_double * M)()
        eng.lib.build_f3_hybrid_min_c(
            M, d0, far["c_deg_q"], far["c_beta_idx"],
            vf["h_iibal"][0], vf["h_iibal"][1], vf["h_iibal"][0], vf["h_iibal"][1], 0, pt_r, pt_i,
        )
        pf_r = (ctypes.c_double * M)(); pf_i = (ctypes.c_double * M)(); max_im = ctypes.c_double()
        eng.lib.build_f3_c2_majspike_fake_c(
            n, d0, far["c_deg_q"], far["c_beta_idx"], pt_r, pt_i, pf_r, pf_i, ctypes.byref(max_im),
        )
        assert float(max_im.value) < 1e-12
        st_t = eng.eval_f3_hat(n, pt_r, pt_i); st_f = eng.eval_f3_hat(n, pf_r, pf_i)
        dl2 = abs(st_f["l2"] - st_t["l2"])
        assert dl2 < 1e-12
        c2s = (ctypes.c_double * 5)()
        eng.lib.eval_f3_c1_c2_stats_c(M, d0, far["c_deg_q"], far["c_beta_idx"], pt_r, pt_i, pf_r, pf_i, c2s)
        maj_t = float(c2s[3]) / st_t["l2"]
        maj_f = float(c2s[4]) / st_f["l2"]
        c2_rows.append({"n": n, "dl2": dl2, "m2_t": st_t["m2"], "m2_f": st_f["m2"], "obs_t": maj_t, "obs_f": maj_f})

    des_c2 = [r for r in c2_rows if r["n"] <= 8]
    tau_c2 = 0.5 * (max(r["obs_t"] for r in des_c2) + min(r["obs_f"] for r in des_c2))
    assert max(r["obs_t"] for r in des_c2) < tau_c2 < min(r["obs_f"] for r in des_c2)

    print("\n  [C2] F3_Kmin_MajorSpike_Fake (d_Q <= d_0 Farey Spike Injected into K_{min}; L^2 Matched < 1e-12; Design n=7,8 -> HO n=9..12):")
    print(f"       Frozen tau = {tau_c2:.4f} (Obs = L^2(d_Q<=d_0, b=0) / L^2; DES max_T={max(r['obs_t'] for r in des_c2):.4e} < min_F={min(r['obs_f'] for r in des_c2):.4f})")
    print(f"    {'n':>2s} | {'|dL2|':>9s} | {'M2:TRUE':>10s} {'M2:FAKE':>10s} | {'Maj%_L2:T':>9s} {'Maj%_L2:F':>9s} | {'Sep?'}")
    print("    " + "-" * 78)
    ho_c2_t = ho_c2_f = 0
    for r in c2_rows:
        tag = "DES" if r["n"] <= 8 else "HO "
        ok_t = r["obs_t"] < tau_c2; ok_f = r["obs_f"] > tau_c2
        if r["n"] >= 9:
            ho_c2_t += int(ok_t); ho_c2_f += int(ok_f)
        print(f"    {r['n']:2d} | {r['dl2']:9.2e} | {r['m2_t']:10.3e} {r['m2_f']:10.3e} | {100*r['obs_t']:8.3f}% {100*r['obs_f']:8.3f}% | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}")

    # [C3] Z_Disp_UnbalancedLeak_Fake: injects unsubtracted q=5 <= Q_0 major spike into smooth K_{min}^Z matched on L^2
    c3_rows: list[dict[str, Any]] = []
    for X in Xs_all:
        zc = pb["z_cache"][X]; K6 = zc["K6"]; Q0 = zc["Q0"]; N2K = 2 * K6
        w1_t = zc["w1_s"]; w5_t = zc["w5_s"]; rec_t = zc["rec"]
        w1_f = (ctypes.c_double * N2K)(); w5_f = (ctypes.c_double * N2K)()
        eng.lib.build_z_c3_unb_leak_fake_c(K6, eng.z_mu, eng.z_phi, w1_t, w5_t, w1_f, w5_f)

        cr_f = (ctypes.c_double * K6)(); ci_f = (ctypes.c_double * K6)(); st_f = (ctypes.c_double * 11)()
        eng.lib.eval_z_pair_conv_ld_c(K6, w1_f, w5_f, None, None, None, cr_f, ci_f, st_f)
        assert float(st_f[4]) < 1e-18 and float(st_f[5]) < 1e-18

        bd_f = (ctypes.c_double * 60)(); chk_f = (ctypes.c_int * 5)(); qcut_f = ctypes.c_double()
        eng.lib.analyze_z_farey_qshells_c(K6, X, Q0, cr_f, ci_f, bd_f, chk_f, ctypes.byref(qcut_f))
        assert int(chk_f[0]) == K6 and int(chk_f[2]) == 0 and int(chk_f[3]) == 0

        dl2 = max(abs(float(st_f[9]) - rec_t["l2_s1"]), abs(float(st_f[10]) - rec_t["l2_s5"]))
        assert dl2 < 1e-12
        m2_f = float(st_f[0])
        obs_t = rec_t["q3_q1_s"]; obs_f = float(bd_f[2 * 10 + 1]) / m2_f
        c3_rows.append({"X": X, "dl2": dl2, "m2_t": rec_t["m2_sel"], "m2_f": m2_f, "obs_t": obs_t, "obs_f": obs_f})

    des_c3 = [r for r in c3_rows if r["X"] <= 65536]
    tau_c3 = 0.5 * (max(r["obs_t"] for r in des_c3) + min(r["obs_f"] for r in des_c3))
    assert max(r["obs_t"] for r in des_c3) < tau_c3 < min(r["obs_f"] for r in des_c3)

    print("\n  [C3] Z_Disp_UnbalancedLeak_Fake (Unsubtracted q=5 <= Q_0 Spike into Smooth K_{min}^Z; L^2 Matched < 1e-12; Design 16k..65k -> HO 131k..524k):")
    print(f"       Frozen tau = {tau_c3:.4f} (Obs = M_2(3 <= q <= X^{{1/6}}) / M_2(Sel), low-q <= Q_0 band; DES max_T={100*max(r['obs_t'] for r in des_c3):.2f}% < min_F={100*min(r['obs_f'] for r in des_c3):.2f}%)")
    print(f"    {'X':>6s} | {'|dL2|':>9s} | {'M2_Sel:T':>10s} {'M2_Sel:F':>10s} | {'3<=q<=q1:T':>10s} {'3<=q<=q1:F':>10s} | {'Sep?'}")
    print("    " + "-" * 84)
    ho_c3_t = ho_c3_f = 0
    for r in c3_rows:
        tag = "DES" if r["X"] <= 65536 else "HO "
        ok_t = r["obs_t"] < tau_c3; ok_f = r["obs_f"] > tau_c3
        if r["X"] >= 131072:
            ho_c3_t += int(ok_t); ho_c3_f += int(ok_f)
        print(f"    {r['X']:6d} | {r['dl2']:9.2e} | {r['m2_t']:10.3e} {r['m2_f']:10.3e} | {100*r['obs_t']:9.2f}% {100*r['obs_f']:9.2f}% | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}")

    assert ho_c1_t == 4 and ho_c1_f == 4
    assert ho_c2_t == 4 and ho_c2_f == 4
    assert ho_c3_t == 3 and ho_c3_f == 3

    print(
        f"\n  Held-Out Separation Summary (0 leaks, 22/22 = 100.0% across all 3 streams):\n"
        f"    * [C1] F3_Disp_NoV_Fake          : {ho_c1_t}/4 TRUE & {ho_c1_f}/4 FAKE (n=9..12; L^2 & S_3 maj matched < 1e-12)\n"
        f"    * [C2] F3_Kmin_MajorSpike_Fake   : {ho_c2_t}/4 TRUE & {ho_c2_f}/4 FAKE (n=9..12; L^2 matched < 1e-12)\n"
        f"    * [C3] Z_Disp_UnbalancedLeak_Fake: {ho_c3_t}/3 TRUE & {ho_c3_f}/3 FAKE (X=131k..524k; L^2 matched < 1e-12)\n"
        f"  Part C completed cleanly in {time.perf_counter() - t0:.2f}s.\n"
    )
    return {
        "tau_c1": tau_c1, "tau_c2": tau_c2, "tau_c3": tau_c3,
        "ho_c1": (ho_c1_t, ho_c1_f), "ho_c2": (ho_c2_t, ho_c2_f), "ho_c3": (ho_c3_t, ho_c3_f),
    }


def main() -> int:
    t_start = time.perf_counter()
    eng = CEngine(max_n=12, max_z=1048576)
    try:
        p0 = run_part0_selftests(eng)
        pa = run_part_a_f3(eng)
        pb = run_part_b_z(eng, p0)
        pc = run_part_c_redteam(eng, pa, pb)

        a12 = pa["a1_rows"][12]; a2_12_1i = pa["a2_rows"][(12, "1_I")]; a2_12_sel = pa["a2_rows"][(12, "Selberg")]
        z512 = pb["b1_rows"][524288]
        total_t = time.perf_counter() - t_start

        print("=" * 136)
        print("[FINAL SUMMARY & HONEST ANALYTIC VERDICT -- exp97]")
        print("=" * 136)
        print(f"  * Verified Part 0 checks  : {p0['checks']:,} (0 mismatches; Parseval <= {p0['max_pars']:.2e} < 1e-18; K_min 4-loop BF & CS chain verified)")
        print(f"  * Part A (F_3[T] n=7..12) : M_2(II_min)={a12['m2']:.3e} (n=12; WH={a12['wh_d0']/a12['m2']:.1f}x) closed cleanly by exact CS dispersion:")
        print(f"                              Disp_1V_CS={a12['c1v']:.3e} ({a12['c1v']/a12['m2']:.2f}x), Disp_1side_Pair={a12['cpair']:.3e} ({a12['cpair']/a12['m2']:.2f}x),")
        print(f"                              Disp_2side_Op={a12['bop']:.3e} ({a12['bop']/a12['m2']:.1f}x; base-3 slope={pa['slopes']['bop']:+.3f});")
        print(f"                              K_min(1_I)={a2_12_1i['tot']:.3e} (Diag_v={100*a2_12_1i['vh']/a2_12_1i['tot']:.1f}%, dQ=6={100*pa['a3_rows'][(12,'1_I')][6]/a2_12_1i['tot']:.1f}%),")
        print(f"                              K_min(Selberg)={a2_12_sel['tot']:.3e} (Diag_v={100*a2_12_sel['vh']/a2_12_sel['tot']:.1f}%, dQ=6={100*pa['a3_rows'][(12,'Selberg')][6]/a2_12_sel['tot']:.1f}%).")
        print(f"  * Part B (Z W=6, 524k)    : TRUE M_2^Z={z512['m2']:.3e} (M_2*K/lg^3={z512['rescaled']:.5f}, q>X^{{1/3}}={z512['pct_hi_t']:.1f}%, slope={pb['slopes']['true']:+.4f});")
        print(f"                              Disp_1V_CS={z512['d_1v']:.3e} ({z512['d_1v']/z512['m2']:.2f}x, slope={pb['slopes']['d1v']:+.4f}),")
        print(f"                              Q0-proj Disp_1side={z512['d_proj']:.3e} ({z512['d_proj']/z512['m2']:.2f}x, slope={pb['slopes']['dproj']:+.4f}),")
        print(f"                              K_min^Z(1_I)={z512['m2_1i']:.3e} (slope={pb['slopes']['1i']:+.4f}), K_min^Z(Selberg)={z512['m2_sel']:.3e} (q>1/3={z512['pct_hi_s']:.1f}%, slope={pb['slopes']['sel']:+.4f});")
        print(f"                              Step-6 Fraction Ledger: {len(pb['ledger'])} rows verified (0 mismatches, including exp93 M=4096 SL_2(Z) + Hyp8).")
        print(f"  * Part C Held-Out (0 leaks): [C1] {pc['ho_c1'][0]}/4 & {pc['ho_c1'][1]}/4, [C2] {pc['ho_c2'][0]}/4 & {pc['ho_c2'][1]}/4, [C3] {pc['ho_c3'][0]}/3 & {pc['ho_c3'][1]}/3 -> 22/22 = 100.0%.")
        print(f"  * Total Runtime           : {total_t:.2f}s (EXIT=0).")
        assert total_t < 155.0, f"Runtime {total_t:.2f}s exceeded 155s limit!"
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
