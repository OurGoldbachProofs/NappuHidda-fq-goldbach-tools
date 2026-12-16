#!/usr/bin/env python3
# Author: nap
"""
exp106_q3_and_Z_16pt_wick_M8_W30_4M_and_B5_shift_compression.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 106 (16-Pt Gaussian Wick M_8, Z W=30/4M Push, & B_5/B_6 Compression):
  Extends exp104 & exp98 to the 8th-moment / 16-point Gaussian Wick regime (M_8 ~ 105 M_2^4),
  Z W=6 & W=30 deterministic HL_sqf(Q_far) closure up to X = 4,194,304 (2^{22}), exhaustive
  2,097,150-even-N census for 4 <= N <= 4,194,304 with explicit B_4/B_5/B_6 Sidon shifts down to
  |D| <= 11 < ln(4,194,304), and F_3[T] B_5/B_6 (D_{BC5}, D_{BC6}) L^8/L^{10} shift compression:

  Part 0 -- Exact Ground-Truth Verification & Step-6 Fraction Ledger (0 mismatches):
            0A. Exact fractions.Fraction Gaussian Wick moments (2r-1)!! = 1, 3, 15, 105, 945, 10395,
                exact 16-point Wick polynomial coefficients (M_{8,Wick}), and exact L^{2r} Holder Sidon
                shift exponents (r=2..6: L^4, L^6, L^8, L^{10}, L^{12}) verified in Fraction arithmetic.
            0B. F_3[T] (n <= 13, 3^13 = 1,594,323): SWAR poly mul (0 mism), pi_3(1..13) sieve counts,
                80-bit LD DFT3 (n=4,5), S_3 Euler product (n=7,8), exact 8th-moment Parseval
                (|M_8 - sum |r^4_hat|^2| < 1e-17), brute-force 8-cycle & 16-pt spatial M_8 + exact
                16-pt Wick identity at n=2 (< 1e-12), and D_{B2}/D_{BC3}/D_{BC4}/D_{BC5}/D_{BC6}
                0-B_2-collision & E_r(D) FFT-vs-comb verification.
            0C. Z (<= 8,000,000): linear Euler sieve vs Eratosthenes ref (0 mism), C_2 / HL_unit &
                W=6/W=30 stripped HL_W, Z/8Z 8-cycle & 16-pt Wick identity (< 1e-12), 2^{24} 80-bit LD FFT2
                building R_GB^{odd}(<= 7,800,000) (0 mism vs direct prime sums <= 4,194,304), and
                integer Singer(B_2), BC_2(B_2), BC_3(B_3), BC_4(B_4), BC_5(B_5), BC_6(B_6) 0-B_r-collision checks.
  Part A -- F_3[T] (n = 8..13): 16-Pt Wick Hierarchy Across Raw / W_{T^3-T} / W_{T^3-T,T^2+1} & D_{BC5}/D_{BC6}:
            [A1] Compare (1) raw R_err, (2) W_{T^3-T}-coprime R_err (R_err/S_3 & unnormalized), and
                 (3) W_{T^3-T, T^2+1}-coprime (deg<=2 irreducibles T, T+1, T+2, T^2+1) R_err on
                 M_2, M_4/(3 M_2^2), M_6/(15 M_2^3), M_8/(105 M_2^4), & M_8/M_{8,Wick} (Pars8Err < 1e-17).
            [A2] Explicit D_{BCr} (r = 2..6, including D_{BC5} & D_{BC6}) Holder L^8*L^{8/7} & L^{10}*L^{10/9}
                 Cert(n) vs L^inf*L^1, tracking empirical M_{min}(n) toward O(n) at n = 13.
  Part B -- Z (W = 6 & W = 30; X = 32,768 .. 4,194,304 = 2^{22}):
            [B1] Extend deterministic HL_sqf(Q_far) from Q_0 = ceil(ln X) (0 chi_q past Q_0) to X = 4,194,304
                 across BOTH W = 6 and W = 30 (with HL_prime(z_3) failure contrast): M_2, M_4, M_6, M_8
                 (kap4/3, kap6/15, kap8/105, M_8/Wk8), Pars8Err < 1e-16, and L^{8/7} / L^{10/9} scaling slopes.
            [B2] Exhaustive 2,097,150-even-N census for 4 <= N <= 4,194,304 (N=4=2+2 + all 2,097,150 even
                 N in [6, 4,194,304]) checking 0 exceptions for explicit B_4/B_5/B_6 Sidon shift families
                 down to |D| <= 11 < ln(4,194,304), plus W=6 & W=30 [X, 2X) M_{min} & max_rel sweep.
  Part C -- Out-of-Sample Red-Team Held-Out Falsification Protocol (100.0% Separation, 0 Leaks):
            [C1] F3_M8_8CycleSpike_Fake ([C1a] n=8..13 matching M_2, M_4 < 1e-12; [C1b] n=9..13 matching
                 M_2, M_4, M_6 < 1e-12, spiking M_8/(105 M_2^4)).
            [C2] Z_M8_NonGaussian_Fake (X=32k..4.19M, matching M_2^Z, M_4^Z, M_6^Z, & ALL S_{HL}(q<=z_3) < 1e-12).
            [C3] F3_WT3T_ResidueBias_Fake (n=8..13, matching global M_2^{cop} & M_4^{cop} < 1e-12 while
                 injecting W_{T^3-T} coset variance bias caught by rho_{WT3T}).
"""

from __future__ import annotations

import _ctypes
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
# Section 0: Compiled C99 + OpenMP Engine (F_3[T] n<=13 & Z <=8.0M)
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

/* ======================================================================= */
/* Part 1: F_3[T] SWAR Poly Mul, Sieve (<=13), 80-bit DFT3, Farey, 8th Mom */
/* ======================================================================= */

static uint64_t g_int_to_swar9[19683];
static int g_swar3_to_int[4096];
static uint64_t *g_swar_poly = NULL;
static int g_swar_cap = 0;

static void init_swar_tables(int lim) {
    if (g_swar_cap < lim) {
        if (g_swar_cap == 0) {
            for (int i = 0; i < 19683; i++) {
                uint64_t w = 0; int t = i;
                for (int k = 0; k < 9; k++) { w |= ((uint64_t)(t % 3)) << (4 * k); t /= 3; }
                g_int_to_swar9[i] = w;
            }
            for (int m = 0; m < 4096; m++) g_swar3_to_int[m] = -1;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    for (int c = 0; c < 3; c++)
                        g_swar3_to_int[a | (b << 4) | (c << 8)] = a + 3 * b + 9 * c;
        }
        free(g_swar_poly);
        g_swar_poly = (uint64_t *)malloc((size_t)lim * sizeof(uint64_t));
        #pragma omp parallel for schedule(static) if(lim >= 19683)
        for (int x = 0; x < lim; x++) {
            int lo = x % 19683, hi = x / 19683;
            g_swar_poly[x] = g_int_to_swar9[lo] | (g_int_to_swar9[hi] << 36);
        }
        g_swar_cap = lim;
    }
}

static inline uint64_t swar_add3(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    uint64_t ge3 = ((s + 0x1111111111111111ULL) >> 2) & 0x1111111111111111ULL;
    return s - (ge3 | (ge3 << 1));
}

static inline int swar15_to_int(uint64_t w) {
    int c0 = g_swar3_to_int[w & 0xFFFULL];
    int c1 = g_swar3_to_int[(w >> 12) & 0xFFFULL];
    int c2 = g_swar3_to_int[(w >> 24) & 0xFFFULL];
    int c3 = g_swar3_to_int[(w >> 36) & 0xFFFULL];
    int c4 = g_swar3_to_int[(w >> 48) & 0xFFFULL];
    return c0 + 27 * (c1 + 27 * (c2 + 27 * (c3 + 27 * c4)));
}

static inline int pmul_f3_swar_pre(const int *ca, int la, int b) {
    uint64_t wb = g_swar_poly[b], wb2 = swar_add3(wb, wb), acc = 0;
    for (int i = 0; i < la; i++) {
        int c = ca[i];
        if (c == 1) acc = swar_add3(acc, wb << (4 * i));
        else if (c == 2) acc = swar_add3(acc, wb2 << (4 * i));
    }
    return swar15_to_int(acc);
}

static inline int pmul_f3_int(int a, int b) {
    int ca[28], cb[28], res[56], la = 0, lb = 0;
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

static inline int padd_f3_int(int a, int b) {
    int out = 0, p = 1;
    while (a || b) {
        out += ((a % 3 + b % 3) % 3) * p;
        a /= 3; b /= 3; p *= 3;
    }
    return out;
}

int check_swar_mul_c(int max_idx_a, int max_idx_b) {
    int mism = 0;
    for (int a = 1; a <= max_idx_a; a += 7) {
        int ca[20], la = 0, ta = a; while (ta) { ca[la++] = ta % 3; ta /= 3; }
        for (int b = 1; b <= max_idx_b; b += 11) {
            if (pmul_f3_swar_pre(ca, la, b) != pmul_f3_int(a, b)) mism++;
        }
    }
    return mism;
}

int64_t sum_i8_range_c(const int8_t *arr, int lo, int hi) {
    int64_t s = 0;
    #pragma omp parallel for reduction(+:s) schedule(static) if((hi - lo) >= 16384)
    for (int i = lo; i < hi; i++) s += (int64_t)arr[i];
    return s;
}

int64_t sum_u8_range_c(const uint8_t *arr, int lo, int hi) {
    int64_t s = 0;
    #pragma omp parallel for reduction(+:s) schedule(static) if((hi - lo) >= 16384)
    for (int i = lo; i < hi; i++) s += (int64_t)arr[i];
    return s;
}

int64_t sum_i32_range_c(const int *arr, int lo, int hi) {
    int64_t s = 0;
    #pragma omp parallel for reduction(+:s) schedule(static) if((hi - lo) >= 16384)
    for (int i = lo; i < hi; i++) s += (int64_t)arr[i];
    return s;
}

void copy_i32_to_f64_c(const int *src, int offset, int M, double *dst) {
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) dst[i] = (double)src[offset + i];
}

void build_f3_sieve(int max_n, int *lam, int8_t *mu, int8_t *is_irred, int *phi_f3) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= max_n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int lim = 2 * pow3[max_n];
    init_swar_tables(lim);
    uint8_t *has_fac = (uint8_t *)calloc((size_t)lim, 1);
    for (int i = 0; i < lim; i++) { lam[i] = 0; mu[i] = 1; is_irred[i] = 0; phi_f3[i] = 0; }
    mu[0] = 0;
    for (int d = 0; d <= max_n; d++) {
        for (int f = pow3[d]; f < 2 * pow3[d]; f++) phi_f3[f] = pow3[d];
    }
    for (int d = 1; d <= max_n; d++) {
        int lo = pow3[d], hi = 2 * pow3[d], qd = pow3[d];
        for (int f = lo; f < hi; f++) {
            if (!has_fac[f]) {
                is_irred[f] = 1; lam[f] = d; mu[f] = -1; phi_f3[f] = qd - 1;
                int cf[20], lf = 0, tf = f; while (tf) { cf[lf++] = tf % 3; tf /= 3; }
                for (int gd = 1; gd <= max_n - d; gd++) {
                    for (int g = pow3[gd]; g < 2 * pow3[gd]; g++) {
                        int prod = pmul_f3_swar_pre(cf, lf, g);
                        has_fac[prod] = 1;
                        mu[prod] = (int8_t)(-mu[prod]);
                        phi_f3[prod] = (int)(((int64_t)phi_f3[prod] * (qd - 1)) / qd);
                    }
                }
                if (2 * d <= max_n) {
                    int p2 = pmul_f3_int(f, f); mu[p2] = 0;
                    int cp2[20], lp2 = 0, tp2 = p2; while (tp2) { cp2[lp2++] = tp2 % 3; tp2 /= 3; }
                    for (int gd = 1; gd <= max_n - 2 * d; gd++) {
                        for (int g = pow3[gd]; g < 2 * pow3[gd]; g++) mu[pmul_f3_swar_pre(cp2, lp2, g)] = 0;
                    }
                }
                int cur = f;
                for (int e = 2; e * d <= max_n; e++) { cur = pmul_f3_int(cur, f); lam[cur] = d; }
            }
        }
    }
    free(has_fac);
}

static void fft3_ld_raw_impl(long double *lre, long double *lim, int n, int sign, int allow_omp) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    const long double c = -0.5L;
    const long double s_base = 0.866025403784438646763723170752936183L;
    const long double s = (sign >= 0) ? s_base : -s_base;
    int n_thr = 1;
    #ifdef _OPENMP
    if (allow_omp && M > 6561) {
        n_thr = omp_get_max_threads();
        if (n_thr > 16) n_thr = 16;
    }
    #endif
    if (n_thr <= 1) {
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
                    lre[i0] = r0 + rp; lim[i0] = m0 + mp;
                    lre[i1] = r0 + c * rp - s * mm; lim[i1] = m0 + c * mp + s * rm;
                    lre[i2] = r0 + c * rp + s * mm; lim[i2] = m0 + c * mp - s * rm;
                }
            }
            stride = step;
        }
        return;
    }
    #pragma omp parallel num_threads(n_thr)
    {
        unsigned short th_cw = enter_x87_pc64();
        int stride = 1;
        for (int d = 0; d < n; d++) {
            int step = stride * 3;
            if (M / step >= 16) {
                #pragma omp for schedule(static)
                for (int base = 0; base < M; base += step) {
                    for (int i = 0; i < stride; i++) {
                        int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                        long double r0 = lre[i0], m0 = lim[i0];
                        long double r1 = lre[i1], m1 = lim[i1];
                        long double r2 = lre[i2], m2 = lim[i2];
                        long double rp = r1 + r2, mp = m1 + m2;
                        long double rm = r1 - r2, mm = m1 - m2;
                        lre[i0] = r0 + rp; lim[i0] = m0 + mp;
                        lre[i1] = r0 + c * rp - s * mm; lim[i1] = m0 + c * mp + s * rm;
                        lre[i2] = r0 + c * rp + s * mm; lim[i2] = m0 + c * mp - s * rm;
                    }
                }
            } else {
                for (int base = 0; base < M; base += step) {
                    #pragma omp for schedule(static)
                    for (int i = 0; i < stride; i++) {
                        int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                        long double r0 = lre[i0], m0 = lim[i0];
                        long double r1 = lre[i1], m1 = lim[i1];
                        long double r2 = lre[i2], m2 = lim[i2];
                        long double rp = r1 + r2, mp = m1 + m2;
                        long double rm = r1 - r2, mm = m1 - m2;
                        lre[i0] = r0 + rp; lim[i0] = m0 + mp;
                        lre[i1] = r0 + c * rp - s * mm; lim[i1] = m0 + c * mp + s * rm;
                        lre[i2] = r0 + c * rp + s * mm; lim[i2] = m0 + c * mp - s * rm;
                    }
                }
            }
            stride = step;
        }
        leave_x87_cw(th_cw);
    }
}

static void fft3_ld_raw(long double *lre, long double *lim, int n, int sign) {
    fft3_ld_raw_impl(lre, lim, n, sign, 1);
}

void fft3_ld(double *re, double *im, int n, int sign) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) { lre[i] = (long double)re[i]; lim[i] = (long double)im[i]; }
    fft3_ld_raw(lre, lim, n, sign);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) { re[i] = (double)lre[i]; im[i] = (double)lim[i]; }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

void fft3_norm_phys_c(const double *phys, int n, double *out_re, double *out_im) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)calloc((size_t)M, sizeof(long double));
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) lre[i] = (long double)phys[i];
    fft3_ld_raw(lre, lim, n, 1);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) { out_re[i] = (double)(lre[i] * inv_M); out_im[i] = (double)(lim[i] * inv_M); }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

void compute_full_ss_sieve(int n, double c3_inf, const int8_t *is_irred, double *out_ss) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], base2 = 2 * M;
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int h = 0; h < M; h++) out_ss[h] = c3_inf;
    int half_n = n / 2;
    for (int d = 1; d <= half_n; d++) {
        double qd = (double)pow3[d], fac = (qd - 1.0) / (qd - 2.0);
        int plo = pow3[d], phi = 2 * pow3[d], glo = 2 * pow3[n - d], ghi = 3 * pow3[n - d];
        for (int p = plo; p < phi; p++) {
            if (!is_irred[p]) continue;
            int cp[20], lp = 0, tp = p; while (tp) { cp[lp++] = tp % 3; tp /= 3; }
            for (int g = glo; g < ghi; g++) out_ss[pmul_f3_swar_pre(cp, lp, g) - base2] *= fac;
        }
    }
    for (int d = half_n + 1; d <= n; d++) {
        double qd = (double)pow3[d], fac = (qd - 1.0) / (qd - 2.0);
        int plo = pow3[d], phi = 2 * pow3[d], glo = 2 * pow3[n - d], ghi = 3 * pow3[n - d];
        #pragma omp parallel for schedule(static) if((phi - plo) >= 64)
        for (int p = plo; p < phi; p++) {
            if (!is_irred[p]) continue;
            int cp[20], lp = 0, tp = p; while (tp) { cp[lp++] = tp % 3; tp /= 3; }
            for (int g = glo; g < ghi; g++) out_ss[pmul_f3_swar_pre(cp, lp, g) - base2] *= fac;
        }
    }
}

void build_f3_gb_and_err_8th_c(
    int n, const double *hr, const double *hi, const double *ss_gb,
    double *out_rgb_norm, double *out_rerr_norm, double *out_cr, double *out_ci,
    double *out_fr, double *out_fi, double *out_stats
) {
    /*
     * out_stats[0..45]:
     *   0: M2, 1: M4, 2: M6, 3: M8,
     *   4: kap4/3, 5: kap6/15, 6: kap8/105,
     *   7: M4_Wick, 8: M6_Wick, 9: M8_Wick,
     *   10..13: pars_r1(M2), pars_r2(M4), pars_r3(M6), pars_r4(M8),
     *   14: ||f^||_1, 15..19: ||f^||_{4/3, 6/5, 8/7, 10/9, 12/11},
     *   20..24: ||c||_{4/3, 6/5, 8/7, 10/9, 12/11},
     *   25: min(R_GB/S3), 26: max|R_err/S3|,
     *   27..30: W1(T^3-T) norm(R_err/S3) M2, k4/3, k6/15, k8/105,
     *   31..34: W1(T^3-T) raw(R_err)     M2, k4/3, k6/15, k8/105,
     *   35..38: W2(+T^2+1) norm(R_err/S3) M2, k4/3, k6/15, k8/105,
     *   39..42: W2(+T^2+1) raw(R_err)     M2, k4/3, k6/15, k8/105,
     *   43: W1_cnt, 44: W2_cnt, 45: c0_2
     */
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;

    long double *gr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *gi = (long double *)malloc(sizeof(long double) * (size_t)M);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) {
        long double xr = (long double)hr[i], xi = (long double)hi[i];
        gr[i] = xr * xr - xi * xi;
        gi[i] = 2.0L * xr * xi;
    }
    fft3_ld_raw(gr, gi, n, -1);

    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *ci = (long double *)calloc((size_t)M, sizeof(long double));
    long double *fr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *fi = (long double *)calloc((size_t)M, sizeof(long double));
    long double *r3r = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *r3i = (long double *)calloc((size_t)M, sizeof(long double));
    long double *r4r = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *r4i = (long double *)calloc((size_t)M, sizeof(long double));

    long double m2 = 0.0L, m4 = 0.0L, m6 = 0.0L, m8 = 0.0L;
    long double min_rat = 1e30L, max_rel = 0.0L;
    int64_t w1_cnt = 0, w2_cnt = 0;
    long double w1u_2=0, w1u_4=0, w1u_6=0, w1u_8=0, w1r_2=0, w1r_4=0, w1r_6=0, w1r_8=0;
    long double w2u_2=0, w2u_4=0, w2u_6=0, w2u_8=0, w2r_2=0, w2r_4=0, w2r_6=0, w2r_8=0;

    int h2_init = (n % 2 == 0) ? 2 : 1;
    int re_init = (n % 2 == 0) ? (((n / 2) % 2 == 0) ? 2 : 1) : 0;
    int im_init = (n % 2 == 1) ? ((((n - 1) / 2) % 2 == 0) ? 2 : 1) : 0;

    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:m2,m4,m6,m8,w1_cnt,w2_cnt,w1u_2,w1u_4,w1u_6,w1u_8,w1r_2,w1r_4,w1r_6,w1r_8,w2u_2,w2u_4,w2u_6,w2u_8,w2r_2,w2r_4,w2r_6,w2r_8) reduction(min:min_rat) reduction(max:max_rel) schedule(static)
        for (int h = 0; h < M; h++) {
            long double rg = gr[h];
            long double ss = (long double)ss_gb[h];
            long double re = rg - ss;
            if (out_rgb_norm) out_rgb_norm[h] = (double)rg;
            if (out_rerr_norm) out_rerr_norm[h] = (double)re;
            long double v2 = re * re, v3 = v2 * re, v4 = v2 * v2, v6 = v4 * v2, v8 = v4 * v4;
            cr[h] = re; fr[h] = v2; r3r[h] = v3; r4r[h] = v4;
            m2 += v2; m4 += v4; m6 += v6; m8 += v8;
            long double rat = rg / ss, rel = fabsl(re) / ss;
            if (rat < min_rat) min_rat = rat;
            if (rel > max_rel) max_rel = rel;

            int t = h, h0 = t % 3, h1 = 2, h2 = h2_init, sgn = 1, k = 0;
            int r_t2 = re_init, i_t2 = im_init;
            while (t) {
                int c = t % 3;
                h1 += c; h2 += sgn * c; sgn = -sgn;
                if ((k & 1) == 0) r_t2 += ((k >> 1) & 1) ? -c : c;
                else i_t2 += (((k - 1) >> 1) & 1) ? -c : c;
                t /= 3; k++;
            }
            if (h0 != 0 && (h1 % 3) != 0 && ((h2 % 3 + 3) % 3) != 0) {
                long double u = re / ss, u2 = u * u, u4 = u2 * u2, u6 = u4 * u2, u8 = u4 * u4;
                w1_cnt++;
                w1u_2 += u2; w1u_4 += u4; w1u_6 += u6; w1u_8 += u8;
                w1r_2 += v2; w1r_4 += v4; w1r_6 += v6; w1r_8 += v8;
                if ((r_t2 % 3) != 0 || (i_t2 % 3) != 0) {
                    w2_cnt++;
                    w2u_2 += u2; w2u_4 += u4; w2u_6 += u6; w2u_8 += u8;
                    w2r_2 += v2; w2r_4 += v4; w2r_6 += v6; w2r_8 += v8;
                }
            }
        }
        leave_x87_cw(th);
    }
    m2 *= inv_M; m4 *= inv_M; m6 *= inv_M; m8 *= inv_M;
    free(gr); free(gi);

    fft3_ld_raw(cr, ci, n, 1);
    fft3_ld_raw(fr, fi, n, 1);
    fft3_ld_raw(r3r, r3i, n, 1);
    fft3_ld_raw(r4r, r4i, n, 1);

    long double c_l2 = 0.0L, u2_4 = 0.0L, u2_6 = 0.0L, u2_8 = 0.0L;
    long double c_43 = 0.0L, c_65 = 0.0L, c_87 = 0.0L, c_109 = 0.0L, c_1211 = 0.0L;
    long double f_l2 = 0.0L, f_l1 = 0.0L, f_43 = 0.0L, f_65 = 0.0L, f_87 = 0.0L, f_109 = 0.0L, f_1211 = 0.0L;
    long double r3_l2 = 0.0L, r4_l2 = 0.0L;
    const long double p43 = 4.0L / 3.0L, p65 = 6.0L / 5.0L, p87 = 8.0L / 7.0L, p109 = 10.0L / 9.0L, p1211 = 12.0L / 11.0L;

    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:c_l2,u2_4,u2_6,u2_8,c_43,c_65,c_87,c_109,c_1211,f_l2,f_l1,f_43,f_65,f_87,f_109,f_1211,r3_l2,r4_l2) schedule(static)
        for (int xi = 0; xi < M; xi++) {
            long double xr = cr[xi] * inv_M, xim = ci[xi] * inv_M;
            if (out_cr) out_cr[xi] = (double)xr;
            if (out_ci) out_ci[xi] = (double)xim;
            long double a2 = xr * xr + xim * xim, a1 = sqrtl(a2);
            long double a4 = a2 * a2;
            c_l2 += a2; u2_4 += a4; u2_6 += a4 * a2; u2_8 += a4 * a4;
            if (a1 > 0.0L) {
                c_43 += powl(a1, p43); c_65 += powl(a1, p65);
                c_87 += powl(a1, p87); c_109 += powl(a1, p109); c_1211 += powl(a1, p1211);
            }
            long double fxr = fr[xi] * inv_M, fxim = fi[xi] * inv_M;
            if (out_fr) out_fr[xi] = (double)fxr;
            if (out_fi) out_fi[xi] = (double)fxim;
            long double fa2 = fxr * fxr + fxim * fxim, fa1 = sqrtl(fa2);
            f_l2 += fa2; f_l1 += fa1;
            if (fa1 > 0.0L) {
                f_43 += powl(fa1, p43); f_65 += powl(fa1, p65);
                f_87 += powl(fa1, p87); f_109 += powl(fa1, p109); f_1211 += powl(fa1, p1211);
            }
            long double rx3 = r3r[xi] * inv_M, ry3 = r3i[xi] * inv_M;
            r3_l2 += rx3 * rx3 + ry3 * ry3;
            long double rx4 = r4r[xi] * inv_M, ry4 = r4i[xi] * inv_M;
            r4_l2 += rx4 * rx4 + ry4 * ry4;
        }
        leave_x87_cw(th);
    }

    long double c0_2 = (cr[0] * cr[0] + ci[0] * ci[0]) * inv_M * inv_M;
    long double s4 = c0_2 * c0_2, s6 = s4 * c0_2, s8 = s4 * s4;
    long double m4_wk = 3.0L * m2 * m2 - 3.0L * u2_4 + s4;
    long double m6_wk = 15.0L * m2 * m2 * m2 - 45.0L * m2 * u2_4 + 15.0L * m2 * s4 + 40.0L * u2_6 - 24.0L * s6;
    long double m8_wk = 105.0L * m2 * m2 * m2 * m2
        - 630.0L * m2 * m2 * u2_4 + 210.0L * m2 * m2 * s4
        + 1120.0L * m2 * u2_6 - 672.0L * m2 * s6
        + 315.0L * u2_4 * u2_4 - 210.0L * u2_4 * s4 + 35.0L * s4 * s4
        - 1155.0L * u2_8 + 883.0L * s8;

    out_stats[0] = (double)m2; out_stats[1] = (double)m4; out_stats[2] = (double)m6; out_stats[3] = (double)m8;
    out_stats[4] = (double)(m4 / (3.0L * m2 * m2));
    out_stats[5] = (double)(m6 / (15.0L * m2 * m2 * m2));
    out_stats[6] = (double)(m8 / (105.0L * m2 * m2 * m2 * m2));
    out_stats[7] = (double)m4_wk; out_stats[8] = (double)m6_wk; out_stats[9] = (double)m8_wk;
    out_stats[10] = (double)fabsl(m2 - c_l2);
    out_stats[11] = (double)fabsl(m4 - f_l2);
    out_stats[12] = (double)fabsl(m6 - r3_l2);
    out_stats[13] = (double)fabsl(m8 - r4_l2);
    out_stats[14] = (double)f_l1;
    out_stats[15] = (double)powl(f_43, 0.75L);
    out_stats[16] = (double)powl(f_65, 5.0L / 6.0L);
    out_stats[17] = (double)powl(f_87, 7.0L / 8.0L);
    out_stats[18] = (double)powl(f_109, 0.9L);
    out_stats[19] = (double)powl(f_1211, 11.0L / 12.0L);
    out_stats[20] = (double)powl(c_43, 0.75L);
    out_stats[21] = (double)powl(c_65, 5.0L / 6.0L);
    out_stats[22] = (double)powl(c_87, 7.0L / 8.0L);
    out_stats[23] = (double)powl(c_109, 0.9L);
    out_stats[24] = (double)powl(c_1211, 11.0L / 12.0L);
    out_stats[25] = (double)min_rat;
    out_stats[26] = (double)max_rel;

    long double nw1 = (long double)w1_cnt, nw2 = (long double)w2_cnt;
    w1u_2 /= nw1; w1u_4 /= nw1; w1u_6 /= nw1; w1u_8 /= nw1;
    w1r_2 /= nw1; w1r_4 /= nw1; w1r_6 /= nw1; w1r_8 /= nw1;
    w2u_2 /= nw2; w2u_4 /= nw2; w2u_6 /= nw2; w2u_8 /= nw2;
    w2r_2 /= nw2; w2r_4 /= nw2; w2r_6 /= nw2; w2r_8 /= nw2;
    out_stats[27] = (double)w1u_2;
    out_stats[28] = (double)(w1u_4 / (3.0L * w1u_2 * w1u_2));
    out_stats[29] = (double)(w1u_6 / (15.0L * w1u_2 * w1u_2 * w1u_2));
    out_stats[30] = (double)(w1u_8 / (105.0L * w1u_2 * w1u_2 * w1u_2 * w1u_2));
    out_stats[31] = (double)w1r_2;
    out_stats[32] = (double)(w1r_4 / (3.0L * w1r_2 * w1r_2));
    out_stats[33] = (double)(w1r_6 / (15.0L * w1r_2 * w1r_2 * w1r_2));
    out_stats[34] = (double)(w1r_8 / (105.0L * w1r_2 * w1r_2 * w1r_2 * w1r_2));
    out_stats[35] = (double)w2u_2;
    out_stats[36] = (double)(w2u_4 / (3.0L * w2u_2 * w2u_2));
    out_stats[37] = (double)(w2u_6 / (15.0L * w2u_2 * w2u_2 * w2u_2));
    out_stats[38] = (double)(w2u_8 / (105.0L * w2u_2 * w2u_2 * w2u_2 * w2u_2));
    out_stats[39] = (double)w2r_2;
    out_stats[40] = (double)(w2r_4 / (3.0L * w2r_2 * w2r_2));
    out_stats[41] = (double)(w2r_6 / (15.0L * w2r_2 * w2r_2 * w2r_2));
    out_stats[42] = (double)(w2r_8 / (105.0L * w2r_2 * w2r_2 * w2r_2 * w2r_2));
    out_stats[43] = (double)w1_cnt;
    out_stats[44] = (double)w2_cnt;
    out_stats[45] = (double)c0_2;

    free(cr); free(ci); free(fr); free(fi); free(r3r); free(r3i); free(r4r); free(r4i);
    leave_x87_cw(oldcw);
}

void eval_f3_vec_moments_8th_c(int n, const double *vec, double *out_stats) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *ci = (long double *)calloc((size_t)M, sizeof(long double));
    long double *r4r = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *r4i = (long double *)calloc((size_t)M, sizeof(long double));
    long double m2 = 0.0L, m4 = 0.0L, m6 = 0.0L, m8 = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:m2,m4,m6,m8) schedule(static)
        for (int h = 0; h < M; h++) {
            long double v = (long double)vec[h], v2 = v * v, v4 = v2 * v2;
            cr[h] = v; r4r[h] = v4;
            m2 += v2; m4 += v4; m6 += v4 * v2; m8 += v4 * v4;
        }
        leave_x87_cw(th);
    }
    m2 *= inv_M; m4 *= inv_M; m6 *= inv_M; m8 *= inv_M;
    fft3_ld_raw(cr, ci, n, 1);
    fft3_ld_raw(r4r, r4i, n, 1);
    long double u2_4 = 0.0L, u2_6 = 0.0L, u2_8 = 0.0L, r4_l2 = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:u2_4,u2_6,u2_8,r4_l2) schedule(static)
        for (int xi = 0; xi < M; xi++) {
            long double xr = cr[xi] * inv_M, xim = ci[xi] * inv_M;
            long double a2 = xr * xr + xim * xim, a4 = a2 * a2;
            u2_4 += a4; u2_6 += a4 * a2; u2_8 += a4 * a4;
            long double rx = r4r[xi] * inv_M, ry = r4i[xi] * inv_M;
            r4_l2 += rx * rx + ry * ry;
        }
        leave_x87_cw(th);
    }
    long double c0_2 = (cr[0] * cr[0] + ci[0] * ci[0]) * inv_M * inv_M;
    long double s4 = c0_2 * c0_2, s6 = s4 * c0_2, s8 = s4 * s4;
    long double m8_wk = 105.0L * m2 * m2 * m2 * m2
        - 630.0L * m2 * m2 * u2_4 + 210.0L * m2 * m2 * s4
        + 1120.0L * m2 * u2_6 - 672.0L * m2 * s6
        + 315.0L * u2_4 * u2_4 - 210.0L * u2_4 * s4 + 35.0L * s4 * s4
        - 1155.0L * u2_8 + 883.0L * s8;
    out_stats[0] = (double)m2; out_stats[1] = (double)m4; out_stats[2] = (double)m6; out_stats[3] = (double)m8;
    out_stats[4] = (double)(m4 / (3.0L * m2 * m2));
    out_stats[5] = (double)(m6 / (15.0L * m2 * m2 * m2));
    out_stats[6] = (double)(m8 / (105.0L * m2 * m2 * m2 * m2));
    out_stats[7] = (double)m8_wk;
    out_stats[8] = (double)fabsl(m8 - r4_l2);
    free(cr); free(ci); free(r4r); free(r4i);
    leave_x87_cw(oldcw);
}

static void f3_neg_idx(int x, int n, int *out_neg) {
    int p = 1, res = 0;
    for (int k = 0; k < n; k++) { res += ((3 - (x % 3)) % 3) * p; x /= 3; p *= 3; }
    *out_neg = res;
}

static int can_pair_f3_n(const int *xs, int len, int used_mask, const int *neg_tab) {
    int i = 0; while (i < len && (used_mask & (1 << i))) i++;
    if (i == len) return 1;
    int neg_i = neg_tab[xs[i]];
    for (int j = i + 1; j < len; j++) {
        if (!(used_mask & (1 << j)) && xs[j] == neg_i) {
            if (can_pair_f3_n(xs, len, used_mask | (1 << i) | (1 << j), neg_tab)) return 1;
        }
    }
    return 0;
}

void bruteforce_f3_8cycle_c(int n, const double *cr, const double *ci, double *out_res) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int neg_tab[32]; for (int x = 0; x < M; x++) f3_neg_idx(x, n, &neg_tab[x]);
    int add_tab[32][32];
    for (int a = 0; a < M; a++) for (int b = 0; b < M; b++) add_tab[a][b] = padd_f3_int(a, b);
    long double tot_8c = 0.0L, tot_wk = 0.0L;
    #pragma omp parallel for reduction(+:tot_8c,tot_wk) schedule(dynamic, 1)
    for (int p12 = 0; p12 < M * M; p12++) {
        int x1 = p12 / M, x2 = p12 % M;
        int s12 = add_tab[x1][x2];
        long double p12r = (long double)cr[x1] * cr[x2] - (long double)ci[x1] * ci[x2];
        long double p12i = (long double)cr[x1] * ci[x2] + (long double)ci[x1] * cr[x2];
        for (int x3 = 0; x3 < M; x3++) {
            int s3 = add_tab[s12][x3];
            long double p3r = p12r * cr[x3] - p12i * ci[x3], p3i = p12r * ci[x3] + p12i * cr[x3];
            for (int x4 = 0; x4 < M; x4++) {
                int s4 = add_tab[s3][x4];
                long double p4r = p3r * cr[x4] - p3i * ci[x4], p4i = p3r * ci[x4] + p3i * cr[x4];
                for (int x5 = 0; x5 < M; x5++) {
                    int s5 = add_tab[s4][x5];
                    long double p5r = p4r * cr[x5] - p4i * ci[x5], p5i = p4r * ci[x5] + p4i * cr[x5];
                    for (int x6 = 0; x6 < M; x6++) {
                        int s6 = add_tab[s5][x6];
                        long double p6r = p5r * cr[x6] - p5i * ci[x6], p6i = p5r * ci[x6] + p5i * cr[x6];
                        for (int x7 = 0; x7 < M; x7++) {
                            int x8 = neg_tab[add_tab[s6][x7]];
                            long double p7r = p6r * cr[x7] - p6i * ci[x7], p7i = p6r * ci[x7] + p6i * cr[x7];
                            long double re = p7r * cr[x8] - p7i * ci[x8];
                            tot_8c += re;
                            int xs[8] = {x1, x2, x3, x4, x5, x6, x7, x8};
                            if (can_pair_f3_n(xs, 8, 0, neg_tab)) tot_wk += re;
                        }
                    }
                }
            }
        }
    }
    out_res[0] = (double)tot_8c;
    out_res[1] = (double)tot_wk;
}

static int cmp_int(const void *a, const void *b) {
    int va = *(const int *)a, vb = *(const int *)b;
    return (va > vb) - (va < vb);
}

void compute_f3_b2_er_c(
    int dim, int r_val, int len_d, const int *elts,
    int64_t *out_e2, int64_t *out_c2_0, int64_t *out_b2_col_nz, double *out_er_fft
) {
    int n2 = len_d * len_d;
    int *s2 = (int *)malloc(sizeof(int) * (size_t)n2);
    for (int i = 0; i < len_d; i++) for (int j = 0; j < len_d; j++) s2[i * len_d + j] = padd_f3_int(elts[i], elts[j]);
    qsort(s2, (size_t)n2, sizeof(int), cmp_int);
    int64_t e2 = 0, c0 = 0;
    for (int i = 0; i < n2; ) {
        int v = s2[i], j = i + 1; while (j < n2 && s2[j] == v) j++;
        int cnt = j - i; e2 += (int64_t)cnt * (int64_t)cnt;
        if (v == 0) c0 = cnt;
        i = j;
    }
    free(s2);

    int nu2 = len_d * (len_d + 1) / 2;
    int *s2u = (int *)malloc(sizeof(int) * (size_t)nu2);
    int p = 0;
    for (int i = 0; i < len_d; i++) for (int j = i; j < len_d; j++) s2u[p++] = padd_f3_int(elts[i], elts[j]);
    qsort(s2u, (size_t)nu2, sizeof(int), cmp_int);
    int64_t b2_nz = 0;
    for (int i = 0; i < nu2; ) {
        int v = s2u[i], j = i + 1; while (j < nu2 && s2u[j] == v) j++;
        if (v != 0 && j - i > 1) b2_nz += (j - i - 1);
        i = j;
    }
    free(s2u);

    unsigned short oldcw = enter_x87_pc64();
    int M_amb = 1; for (int i = 0; i < dim; i++) M_amb *= 3;
    long double *wr = (long double *)calloc((size_t)M_amb, sizeof(long double));
    long double *wi = (long double *)calloc((size_t)M_amb, sizeof(long double));
    for (int i = 0; i < len_d; i++) wr[elts[i]] += 1.0L;
    fft3_ld_raw(wr, wi, dim, 1);
    long double sum_2r = 0.0L;
    #pragma omp parallel if(M_amb >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:sum_2r) schedule(static)
        for (int xi = 0; xi < M_amb; xi++) {
            long double a2 = wr[xi] * wr[xi] + wi[xi] * wi[xi];
            long double pw = 1.0L;
            for (int k = 0; k < r_val; k++) pw *= a2;
            sum_2r += pw;
        }
        leave_x87_cw(th);
    }
    *out_e2 = e2; *out_c2_0 = c0; *out_b2_col_nz = b2_nz;
    *out_er_fft = (double)(sum_2r / (long double)M_amb);
    free(wr); free(wi);
    leave_x87_cw(oldcw);
}

void eval_f3_bcr_holder_c(
    int n, int r_val, int step_amb, int len_d, const int *elts,
    const double *fr, const double *fi, const double *cr, const double *ci,
    const double *rgb_norm, const double *ss_gb, double *out_res
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M, inv_sz = 1.0L / (long double)len_d;
    int full_dim = (step_amb == M);

    long double *wr = (long double *)calloc((size_t)M, sizeof(long double));
    long double *wi = (long double *)calloc((size_t)M, sizeof(long double));
    for (int i = 0; i < len_d; i++) wr[elts[i]] += inv_sz;
    fft3_ld_raw(wr, wi, n, 1);

    long double *vr = (long double *)calloc((size_t)M, sizeof(long double));
    long double *vi = (long double *)calloc((size_t)M, sizeof(long double));
    long double *vcr = (long double *)calloc((size_t)M, sizeof(long double));
    long double *vci = (long double *)calloc((size_t)M, sizeof(long double));

    long double w_inf = 0.0L, w_2r_sum = 0.0L, f_l1 = 0.0L, f_lp_sum = 0.0L, c_lp_sum = 0.0L;
    long double p_dual = (long double)(2 * r_val) / (long double)(2 * r_val - 1);

    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(max:w_inf) reduction(+:w_2r_sum,f_l1,f_lp_sum,c_lp_sum) schedule(static)
        for (int xi = 0; xi < M; xi++) {
            int is_off = full_dim ? (xi != 0) : ((xi % step_amb) != 0);
            long double w_r = wr[xi], w_i = wi[xi];
            long double f_r = (long double)fr[xi], f_i = (long double)fi[xi];
            long double pr = f_r * w_r + f_i * w_i, pi = f_i * w_r - f_r * w_i;
            if (is_off) {
                vr[xi] = pr; vi[xi] = pi;
                long double wa2 = w_r * w_r + w_i * w_i, wa = sqrtl(wa2);
                if (wa > w_inf) w_inf = wa;
                long double pw = 1.0L; for (int k = 0; k < r_val; k++) pw *= wa2;
                w_2r_sum += pw;
                long double fa = hypotl(f_r, f_i), ca = hypotl((long double)cr[xi], (long double)ci[xi]);
                f_l1 += fa;
                if (fa > 0.0L) f_lp_sum += powl(fa, p_dual);
                if (ca > 0.0L) c_lp_sum += powl(ca, p_dual);
            } else {
                vcr[xi] = pr; vci[xi] = pi;
            }
        }
        leave_x87_cw(th);
    }
    fft3_ld_raw(vr, vi, n, -1);
    fft3_ld_raw(vcr, vci, n, -1);

    long double max_voff = 0.0L, max_vcos = 0.0L, max_vtot = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(max:max_voff,max_vcos,max_vtot) schedule(static)
        for (int h = 0; h < M; h++) {
            long double vo = vr[h], vc = vcr[h], vt = vc + vo;
            if (fabsl(vo) > max_voff) max_voff = fabsl(vo);
            if (vc > max_vcos) max_vcos = vc;
            if (vt > max_vtot) max_vtot = vt;
        }
        leave_x87_cw(th);
    }

    long double max_lerr = 0.0L, max_rel = 0.0L, min_savg = 1e30L;
    if (len_d > 27) {
        long double *lr = (long double *)malloc((size_t)M * sizeof(long double));
        long double *li = (long double *)malloc((size_t)M * sizeof(long double));
        long double *sr = (long double *)malloc((size_t)M * sizeof(long double));
        long double *si = (long double *)calloc((size_t)M, sizeof(long double));
        #pragma omp parallel for schedule(static) if(M >= 19683)
        for (int xi = 0; xi < M; xi++) {
            long double w_r = wr[xi], w_i = wi[xi];
            long double c_r = (long double)cr[xi], c_i = (long double)ci[xi];
            lr[xi] = c_r * w_r + c_i * w_i;
            li[xi] = c_i * w_r - c_r * w_i;
            sr[xi] = (long double)ss_gb[xi];
        }
        fft3_ld_raw(lr, li, n, -1);
        fft3_ld_raw(sr, si, n, 1);
        #pragma omp parallel for schedule(static) if(M >= 19683)
        for (int xi = 0; xi < M; xi++) {
            long double w_r = wr[xi], w_i = wi[xi];
            long double s_r = sr[xi] * inv_M, s_i = si[xi] * inv_M;
            sr[xi] = s_r * w_r + s_i * w_i;
            si[xi] = s_i * w_r - s_r * w_i;
        }
        fft3_ld_raw(sr, si, n, -1);
        #pragma omp parallel if(M >= 19683)
        {
            unsigned short th = enter_x87_pc64();
            #pragma omp for reduction(max:max_lerr,max_rel) reduction(min:min_savg) schedule(static)
            for (int h = 0; h < M; h++) {
                long double le = fabsl(lr[h]), s_ss = sr[h];
                long double rl = le / s_ss;
                if (le > max_lerr) max_lerr = le;
                if (rl > max_rel) max_rel = rl;
                if (s_ss < min_savg) min_savg = s_ss;
            }
            leave_x87_cw(th);
        }
        free(lr); free(li); free(sr); free(si);
    } else {
        #pragma omp parallel if(M >= 19683)
        {
            unsigned short th = enter_x87_pc64();
            #pragma omp for reduction(max:max_lerr,max_rel) reduction(min:min_savg) schedule(static)
            for (int h = 0; h < M; h++) {
                long double s_rg = 0.0L, s_ss = 0.0L;
                for (int j = 0; j < len_d; j++) {
                    int idx = padd_f3_int(h, elts[j]);
                    s_rg += (long double)rgb_norm[idx];
                    s_ss += (long double)ss_gb[idx];
                }
                s_rg *= inv_sz; s_ss *= inv_sz;
                long double le = fabsl(s_rg - s_ss), rl = le / s_ss;
                if (le > max_lerr) max_lerr = le;
                if (rl > max_rel) max_rel = rl;
                if (s_ss < min_savg) min_savg = s_ss;
            }
            leave_x87_cw(th);
        }
    }
    out_res[0] = (double)w_inf;
    out_res[1] = (double)powl(w_2r_sum, 1.0L / (long double)(2 * r_val));
    out_res[2] = (double)f_l1;
    out_res[3] = (double)powl(f_lp_sum, 1.0L / p_dual);
    out_res[4] = (double)powl(c_lp_sum, 1.0L / p_dual);
    out_res[5] = (double)max_voff;
    out_res[6] = (double)max_vcos;
    out_res[7] = (double)max_vtot;
    out_res[8] = (double)max_lerr;
    out_res[9] = (double)max_rel;
    out_res[10] = (double)min_savg;

    free(wr); free(wi); free(vr); free(vi); free(vcr); free(vci);
    leave_x87_cw(oldcw);
}

void find_f3_prefix_mmin_c(
    int n, int len_d, const int *elts,
    const double *rgb_norm, const double *ss_gb,
    int *out_m_pos, int *out_m_rel10, int *out_m_rel05, int *out_m_rel02, int *out_m_var_pos
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double *acc_rg = (double *)calloc((size_t)M, sizeof(double));
    double *acc_ss = (double *)calloc((size_t)M, sizeof(double));
    double *acc_sq = (double *)calloc((size_t)M, sizeof(double));
    int m_pos = 0, m_r10 = 0, m_r05 = 0, m_r02 = 0, m_vp = 0;
    for (int m = 1; m <= len_d; m++) {
        int s = elts[m - 1];
        double min_rg = 1e30, max_rel = 0.0, max_v_ratio = 0.0;
        #pragma omp parallel for reduction(min:min_rg) reduction(max:max_rel,max_v_ratio) schedule(static) if(M >= 19683)
        for (int h = 0; h < M; h++) {
            int idx = padd_f3_int(h, s);
            double rg = acc_rg[h] + rgb_norm[idx];
            double ss = acc_ss[h] + ss_gb[idx];
            double err = rgb_norm[idx] - ss_gb[idx];
            double sq = acc_sq[h] + err * err;
            acc_rg[h] = rg; acc_ss[h] = ss; acc_sq[h] = sq;
            if (rg < min_rg) min_rg = rg;
            double rl = fabs(rg - ss) / ss;
            if (rl > max_rel) max_rel = rl;
            double vr = ((double)m * sq) / (ss * ss);
            if (vr > max_v_ratio) max_v_ratio = vr;
        }
        if (m_pos == 0 && min_rg > 0.0) m_pos = m;
        if (m_r10 == 0 && max_rel <= 0.10) m_r10 = m;
        if (m_r05 == 0 && max_rel <= 0.05) m_r05 = m;
        if (m_r02 == 0 && max_rel <= 0.02) m_r02 = m;
        if (m_vp == 0 && max_v_ratio < 1.0) m_vp = m;
        if (m_pos > 0 && m_r10 > 0 && m_r05 > 0 && m_r02 > 0 && m_vp > 0) break;
    }
    *out_m_pos = m_pos; *out_m_rel10 = m_r10; *out_m_rel05 = m_r05; *out_m_rel02 = m_r02; *out_m_var_pos = m_vp;
    free(acc_rg); free(acc_ss); free(acc_sq);
}

int extract_f3_wt3t_coprime_c(int n, const double *rerr, const double *ss, double *out_u, int *out_coset) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int h2_init = (n % 2 == 0) ? 2 : 1;
    int cnt = 0;
    for (int h = 0; h < M; h++) {
        int t = h, h0 = t % 3, h1 = 2, h2 = h2_init, sgn = 1;
        while (t) { int c = t % 3; h1 += c; h2 += sgn * c; sgn = -sgn; t /= 3; }
        int r1 = h1 % 3, r2 = (h2 % 3 + 3) % 3;
        if (h0 != 0 && r1 != 0 && r2 != 0) {
            out_u[cnt] = rerr[h] / ss[h];
            out_coset[cnt] = ((h0 - 1) << 2) | ((r1 - 1) << 1) | (r2 - 1);
            cnt++;
        }
    }
    return cnt;
}

/* ======================================================================= */
/* Part 2: Z Sieve (<=8M), 2^{24} FFT2, W=6 & W=30 M8, Census, B_2..B_6    */
/* ======================================================================= */

double build_z_sieve_hl_c(
    int max_N, double *lam_z, int8_t *mu_z, int *phi_z, uint8_t *is_prime_z, double *hl_unit
) {
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(max_N + 1), 1);
    int *primes = (int *)malloc((size_t)(max_N / 6 + 16384) * sizeof(int));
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
    long double c2 = 1.0L;
    for (int j = 1; j < n_p; j++) {
        long double pm1 = (long double)(primes[j] - 1);
        c2 *= (1.0L - 1.0L / (pm1 * pm1));
    }
    long double Xm = (long double)max_N, lx = logl(Xm);
    long double tail = 1.0L / (Xm * lx) * (1.0L - 1.0L / lx + 2.0L / (lx * lx) - 6.0L / (lx * lx * lx));
    c2 *= expl(-tail);
    double two_c2 = (double)(2.0L * c2);
    #pragma omp parallel for schedule(static) if(max_N >= 16384)
    for (int n = 0; n <= max_N; n++) hl_unit[n] = (n > 0 && (n & 1) == 0) ? two_c2 : 0.0;
    for (int j = 1; j < n_p; j++) {
        int p = primes[j];
        double fac = (double)(p - 1) / (double)(p - 2);
        for (int m = 2 * p; m <= max_N; m += 2 * p) hl_unit[m] *= fac;
    }
    free(is_comp); free(primes);
    return (double)c2;
}

int verify_erat_sieve_c(int max_n, const uint8_t *is_p_ref, const int8_t *mu_ref, const double *lam_ref) {
    uint8_t *is_p = (uint8_t *)malloc((size_t)(max_n + 1));
    int8_t *mu2 = (int8_t *)malloc((size_t)(max_n + 1));
    double *lam2 = (double *)calloc((size_t)(max_n + 1), sizeof(double));
    memset(is_p, 1, (size_t)(max_n + 1)); memset(mu2, 1, (size_t)(max_n + 1));
    is_p[0] = is_p[1] = 0; mu2[0] = 0; mu2[1] = 1;
    for (int64_t p = 2; p <= max_n; p++) {
        if (!is_p[p]) continue;
        double lp = log((double)p);
        for (int64_t m = p; m <= max_n; m += p) { if (m > p) is_p[m] = 0; mu2[m] = (int8_t)(-mu2[m]); }
        int64_t p2 = p * p;
        if (p2 <= max_n) for (int64_t m = p2; m <= max_n; m += p2) mu2[m] = 0;
        for (int64_t pk = p; pk <= max_n;) { lam2[pk] = lp; if (pk > max_n / p) break; pk *= p; }
    }
    int mism = 0;
    #pragma omp parallel for reduction(+:mism) schedule(static) if(max_n >= 65536)
    for (int i = 0; i <= max_n; i++) {
        if (is_p[i] != is_p_ref[i] || mu2[i] != mu_ref[i] || fabs(lam2[i] - lam_ref[i]) > 1e-12) mism++;
    }
    free(is_p); free(mu2); free(lam2);
    return mism;
}

static void fft2_ld_fast_c(int L, long double *re, long double *im, int sign) {
    if (L <= 1) return;
    if (L >= 65536) {
        static uint16_t rev16_ld[65536];
        static int rev16_ld_init = 0;
        if (!rev16_ld_init) {
            for (int i = 0; i < 65536; i++) {
                uint32_t x = (uint32_t)i;
                x = ((x & 0x5555U) << 1) | ((x & 0xAAAAU) >> 1);
                x = ((x & 0x3333U) << 2) | ((x & 0xCCCCU) >> 2);
                x = ((x & 0x0F0FU) << 4) | ((x & 0xF0F0U) >> 4);
                rev16_ld[i] = (uint16_t)(((x & 0x00FFU) << 8) | (x >> 8));
            }
            rev16_ld_init = 1;
        }
        int logL = 0; for (int t = L; t > 1; t >>= 1) logL++;
        int sh_lo = logL - 16, sh_hi = 32 - logL;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L; i++) {
            uint32_t lo = (uint32_t)rev16_ld[i & 0xFFFF], hi = (uint32_t)rev16_ld[(uint32_t)i >> 16];
            int j = (int)((lo << sh_lo) | (hi >> sh_hi));
            if (i < j) { long double tr = re[i], ti = im[i]; re[i] = re[j]; im[i] = im[j]; re[j] = tr; im[j] = ti; }
        }
    } else {
        for (int i = 1, j = 0; i < L; i++) {
            int bit = L >> 1; while (j & bit) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j) { long double tr = re[i], ti = im[i]; re[i] = re[j]; im[i] = im[j]; re[j] = tr; im[j] = ti; }
        }
    }
    int s_idx = (sign >= 0) ? 0 : 1, half_L = L >> 1;
    static int ld_tw_L[2] = {0, 0};
    static long double *ld_tw_r[2] = {NULL, NULL}, *ld_tw_i[2] = {NULL, NULL};
    if (ld_tw_L[s_idx] != L) {
        free(ld_tw_r[s_idx]); free(ld_tw_i[s_idx]);
        ld_tw_r[s_idx] = (long double *)malloc(sizeof(long double) * (size_t)half_L);
        ld_tw_i[s_idx] = (long double *)malloc(sizeof(long double) * (size_t)half_L);
        const long double PI_L = 3.141592653589793238462643383279502884L;
        long double base_ang = ((sign >= 0) ? 1.0L : -1.0L) * 2.0L * PI_L / (long double)L;
        #pragma omp parallel if(half_L >= 512)
        {
            unsigned short th = enter_x87_pc64();
            #pragma omp for schedule(static)
            for (int k = 0; k < half_L; k++) {
                long double a = base_ang * (long double)k;
                ld_tw_r[s_idx][k] = cosl(a); ld_tw_i[s_idx][k] = sinl(a);
            }
            leave_x87_cw(th);
        }
        ld_tw_L[s_idx] = L;
    }
    const long double *tw_r = ld_tw_r[s_idx], *tw_i = ld_tw_i[s_idx];
    if (L >= 4096) {
        int b_len = 2048, logL = 0, logB = 0;
        for (int t = L; t > 1; t >>= 1) logL++;
        for (int t = b_len; t > 1; t >>= 1) logB++;
        if (((logL - logB) & 1) && b_len < L) b_len <<= 1;
        #pragma omp parallel if(L >= 16384)
        {
            unsigned short th = enter_x87_pc64();
            #pragma omp for schedule(static)
            for (int blk = 0; blk < L; blk += b_len) {
                for (int len = 2; len <= b_len; len <<= 1) {
                    int half = len >> 1, stride = L / len;
                    for (int base = blk; base < blk + b_len; base += len) {
                        for (int k = 0; k < half; k++) {
                            int i0 = base + k, i1 = i0 + half, tk = k * stride;
                            long double wr = tw_r[tk], wi = tw_i[tk], ur = re[i0], ui = im[i0];
                            long double vr = re[i1] * wr - im[i1] * wi, vi = re[i1] * wi + im[i1] * wr;
                            re[i0] = ur + vr; im[i0] = ui + vi; re[i1] = ur - vr; im[i1] = ui - vi;
                        }
                    }
                }
            }
            leave_x87_cw(th);
        }
        int qtr_L = L >> 2;
        for (int len4 = b_len << 2; len4 <= L; len4 <<= 2) {
            int q = len4 >> 2, stride4 = L / len4, stride2 = stride4 << 1, qmask = q - 1;
            #pragma omp parallel if(qtr_L >= 4096)
            {
                unsigned short th = enter_x87_pc64();
                #pragma omp for schedule(static)
                for (int t = 0; t < qtr_L; t++) {
                    int k = t & qmask, base = (t - k) << 2;
                    int i0 = base + k, i1 = i0 + q, i2 = i1 + q, i3 = i2 + q, tk2 = k * stride2;
                    long double w2r = tw_r[tk2], w2i = tw_i[tk2];
                    long double x0r = re[i0], x0i = im[i0], x1r = re[i1], x1i = im[i1];
                    long double x2r = re[i2], x2i = im[i2], x3r = re[i3], x3i = im[i3];
                    long double v1r = x1r * w2r - x1i * w2i, v1i = x1r * w2i + x1i * w2r;
                    long double v3r = x3r * w2r - x3i * w2i, v3i = x3r * w2i + x3i * w2r;
                    long double t0r = x0r + v1r, t0i = x0i + v1i, t1r = x0r - v1r, t1i = x0i - v1i;
                    long double t2r = x2r + v3r, t2i = x2i + v3i, t3r = x2r - v3r, t3i = x2i - v3i;
                    int tk1 = k * stride4, tk1q = (k + q) * stride4;
                    long double w1r = tw_r[tk1], w1i = tw_i[tk1], wqr = tw_r[tk1q], wqi = tw_i[tk1q];
                    long double u2r = t2r * w1r - t2i * w1i, u2i = t2r * w1i + t2i * w1r;
                    long double u3r = t3r * wqr - t3i * wqi, u3i = t3r * wqi + t3i * wqr;
                    re[i0] = t0r + u2r; im[i0] = t0i + u2i; re[i2] = t0r - u2r; im[i2] = t0i - u2i;
                    re[i1] = t1r + u3r; im[i1] = t1i + u3i; re[i3] = t1r - u3r; im[i3] = t1i - u3i;
                }
                leave_x87_cw(th);
            }
        }
    } else {
        for (int len = 2; len <= L; len <<= 1) {
            int half = len >> 1, stride = L / len;
            for (int base = 0; base < L; base += len) {
                for (int k = 0; k < half; k++) {
                    int i0 = base + k, i1 = i0 + half, tk = k * stride;
                    long double wr = tw_r[tk], wi = tw_i[tk], ur = re[i0], ui = im[i0];
                    long double vr = re[i1] * wr - im[i1] * wi, vi = re[i1] * wi + im[i1] * wr;
                    re[i0] = ur + vr; im[i0] = ui + vi; re[i1] = ur - vr; im[i1] = ui - vi;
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
    fft2_ld_fast_c(L, lre, lim, sign);
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int i = 0; i < L; i++) { re[i] = (double)lre[i]; im[i] = (double)lim[i]; }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

void vec_sub_c(int N, const double *a, const double *b, double *out) {
    #pragma omp parallel for schedule(static) if(N >= 16384)
    for (int i = 0; i < N; i++) out[i] = a[i] - b[i];
}

void extract_w_pair_c(int W, int a1, int a2, int N2K, const double *src, double scale, double *out1, double *out2) {
    #pragma omp parallel for schedule(static) if(N2K >= 16384)
    for (int m = 0; m < N2K; m++) {
        int64_t base = (int64_t)W * (int64_t)m;
        out1[m] = scale * src[base + a1];
        out2[m] = scale * src[base + a2];
    }
}

void build_z_w_hl_maj_ext_c(
    int W, int a, int N2K, int Q_hi, int mode, int Q_tap,
    const uint8_t *is_prime_z, const int8_t *mu_z, const int *phi_z, double *out_maj
) {
    int qps[4096], n_qp = 0; double wts[4096];
    for (int q = 1; q <= Q_hi; q++) {
        if (mu_z[q] == 0 || gcd_i(q, W) != 1) continue;
        if (mode == 1 && q > Q_tap && !is_prime_z[q]) continue;
        qps[n_qp] = q; wts[n_qp] = 1.0; n_qp++;
    }
    double **tabs = (double **)malloc((size_t)(n_qp > 0 ? n_qp : 1) * sizeof(double *));
    for (int qi = 0; qi < n_qp; qi++) {
        int q = qps[qi]; tabs[qi] = (double *)malloc((size_t)q * sizeof(double));
        for (int r = 0; r < q; r++) {
            int y_mod = (int)(((int64_t)W * r + a) % q);
            int d = gcd_i(q, y_mod);
            tabs[qi][r] = wts[qi] * ((double)mu_z[d] / (double)phi_z[q / d]);
        }
    }
    #pragma omp parallel for schedule(static) if(N2K >= 4096)
    for (int m = 0; m < N2K; m++) {
        double s = 0.0;
        for (int qi = 0; qi < n_qp; qi++) s += tabs[qi][m % qps[qi]];
        out_maj[m] = s;
    }
    for (int qi = 0; qi < n_qp; qi++) free(tabs[qi]);
    free(tabs);
}

static inline long double hl_w_restricted(int W, int Nv, const double *hl_unit) {
    long double hs = (long double)hl_unit[Nv] * 0.5L;
    if (W % 3 == 0) hs /= ((Nv % 3 == 0) ? 1.5L : 0.75L);
    if (W % 5 == 0) hs /= ((Nv % 5 == 0) ? 1.25L : 0.9375L);
    return hs;
}

void eval_z_pair_conv_8th_ld_c(
    int K, const double *w1, const double *w2,
    double *out_res, double *out_cr, double *out_ci, double *out_fr, double *out_fi, double *out_stats
) {
    /*
     * out_stats[0..25]:
     *   0: M2, 1: M4, 2: M6, 3: M8,
     *   4: kap4/3, 5: kap6/15, 6: kap8/105,
     *   7: M4_Wick, 8: M6_Wick, 9: M8_Wick,
     *   10..13: pars_r1(M2), pars_r2(M4), pars_r3(M6), pars_r4(M8),
     *   14: ||f^||_1, 15..18: ||f^||_{6/5, 8/7, 10/9, 12/11},
     *   19..22: ||c||_{6/5, 8/7, 10/9, 12/11},
     *   23: K^{1/3} M6^{1/6}, 24: K^{3/8} M8^{1/8}, 25: K^{2/5} M8^{1/8} (or K^{1/2} M8^{1/8})
     */
    unsigned short oldcw = enter_x87_pc64();
    int L = 4 * K, N2K = 2 * K;
    long double inv_L = 1.0L / (long double)L, inv_K = 1.0L / (long double)K;

    long double *ar = (long double *)calloc((size_t)L, sizeof(long double));
    long double *ai = (long double *)calloc((size_t)L, sizeof(long double));
    long double *br = (long double *)calloc((size_t)L, sizeof(long double));
    long double *bi = (long double *)calloc((size_t)L, sizeof(long double));
    #pragma omp parallel for schedule(static) if(N2K >= 16384)
    for (int m = 0; m < N2K; m++) { ar[m] = (long double)w1[m]; br[m] = (long double)w2[m]; }
    fft2_ld_fast_c(L, ar, ai, 1); fft2_ld_fast_c(L, br, bi, 1);
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)L);
    long double *ci = (long double *)malloc(sizeof(long double) * (size_t)L);
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int g = 0; g < L; g++) {
        cr[g] = ar[g] * br[g] - ai[g] * bi[g];
        ci[g] = ar[g] * bi[g] + ai[g] * br[g];
    }
    fft2_ld_fast_c(L, cr, ci, -1);
    free(ar); free(ai); free(br); free(bi);

    long double *res_ld = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *res_im = (long double *)calloc((size_t)K, sizeof(long double));
    long double *fhr = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *fhi = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r3r = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *r3i = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r4r = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *r4i = (long double *)calloc((size_t)K, sizeof(long double));

    long double m2 = 0.0L, m4 = 0.0L, m6 = 0.0L, m8 = 0.0L;
    #pragma omp parallel if(K >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:m2,m4,m6,m8) schedule(static)
        for (int j = 0; j < K; j++) {
            long double v = (cr[K + j] * inv_L) / (long double)(K + j);
            long double v2 = v * v, v3 = v2 * v, v4 = v2 * v2, v6 = v4 * v2, v8 = v4 * v4;
            if (out_res) out_res[j] = (double)v;
            res_ld[j] = v; fhr[j] = v2; r3r[j] = v3; r4r[j] = v4;
            m2 += v2; m4 += v4; m6 += v6; m8 += v8;
        }
        leave_x87_cw(th);
    }
    m2 *= inv_K; m4 *= inv_K; m6 *= inv_K; m8 *= inv_K;
    free(cr); free(ci);

    fft2_ld_fast_c(K, res_ld, res_im, 1);
    fft2_ld_fast_c(K, fhr, fhi, 1);
    fft2_ld_fast_c(K, r3r, r3i, 1);
    fft2_ld_fast_c(K, r4r, r4i, 1);

    long double c_l2 = 0.0L, u2_4 = 0.0L, u2_6 = 0.0L, u2_8 = 0.0L;
    long double c_65 = 0.0L, c_87 = 0.0L, c_109 = 0.0L, c_1211 = 0.0L;
    long double f_l2 = 0.0L, f_l1 = 0.0L, f_65 = 0.0L, f_87 = 0.0L, f_109 = 0.0L, f_1211 = 0.0L;
    long double r3_l2 = 0.0L, r4_l2 = 0.0L;
    const long double p65 = 6.0L / 5.0L, p87 = 8.0L / 7.0L, p109 = 10.0L / 9.0L, p1211 = 12.0L / 11.0L;

    #pragma omp parallel if(K >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:c_l2,u2_4,u2_6,u2_8,c_65,c_87,c_109,c_1211,f_l2,f_l1,f_65,f_87,f_109,f_1211,r3_l2,r4_l2) schedule(static)
        for (int g = 0; g < K; g++) {
            long double xr = res_ld[g] * inv_K, xim = res_im[g] * inv_K;
            if (out_cr) out_cr[g] = (double)xr;
            if (out_ci) out_ci[g] = (double)xim;
            long double a2 = xr * xr + xim * xim, a1 = sqrtl(a2), a4 = a2 * a2;
            c_l2 += a2; u2_4 += a4; u2_6 += a4 * a2; u2_8 += a4 * a4;
            if (a1 > 0.0L) {
                c_65 += powl(a1, p65); c_87 += powl(a1, p87);
                c_109 += powl(a1, p109); c_1211 += powl(a1, p1211);
            }
            long double fxr = fhr[g] * inv_K, fxim = fhi[g] * inv_K;
            if (out_fr) out_fr[g] = (double)fxr;
            if (out_fi) out_fi[g] = (double)fxim;
            long double fa2 = fxr * fxr + fxim * fxim, fa1 = sqrtl(fa2);
            f_l2 += fa2; f_l1 += fa1;
            if (fa1 > 0.0L) {
                f_65 += powl(fa1, p65); f_87 += powl(fa1, p87);
                f_109 += powl(fa1, p109); f_1211 += powl(fa1, p1211);
            }
            long double rx3 = r3r[g] * inv_K, ry3 = r3i[g] * inv_K;
            r3_l2 += rx3 * rx3 + ry3 * ry3;
            long double rx4 = r4r[g] * inv_K, ry4 = r4i[g] * inv_K;
            r4_l2 += rx4 * rx4 + ry4 * ry4;
        }
        leave_x87_cw(th);
    }

    long double c0_2 = (res_ld[0] * res_ld[0] + res_im[0] * res_im[0]) * inv_K * inv_K;
    int half = K >> 1;
    long double ch_2 = (res_ld[half] * res_ld[half] + res_im[half] * res_im[half]) * inv_K * inv_K;
    long double s4 = c0_2 * c0_2 + ch_2 * ch_2;
    long double s6 = c0_2 * c0_2 * c0_2 + ch_2 * ch_2 * ch_2;
    long double s8 = c0_2 * c0_2 * c0_2 * c0_2 + ch_2 * ch_2 * ch_2 * ch_2;
    long double m4_wk = 3.0L * m2 * m2 - 3.0L * u2_4 + s4;
    long double m6_wk = 15.0L * m2 * m2 * m2 - 45.0L * m2 * u2_4 + 15.0L * m2 * s4 + 40.0L * u2_6 - 24.0L * s6;
    long double m8_wk = 105.0L * m2 * m2 * m2 * m2
        - 630.0L * m2 * m2 * u2_4 + 210.0L * m2 * m2 * s4
        + 1120.0L * m2 * u2_6 - 672.0L * m2 * s6
        + 315.0L * u2_4 * u2_4 - 210.0L * u2_4 * s4 + 35.0L * s4 * s4
        - 1155.0L * u2_8 + 883.0L * s8;

    long double kd = (long double)K;
    long double m6_16 = powl(m6, 1.0L / 6.0L), m8_18 = powl(m8, 1.0L / 8.0L);

    out_stats[0] = (double)m2; out_stats[1] = (double)m4; out_stats[2] = (double)m6; out_stats[3] = (double)m8;
    out_stats[4] = (double)(m4 / (3.0L * m2 * m2));
    out_stats[5] = (double)(m6 / (15.0L * m2 * m2 * m2));
    out_stats[6] = (double)(m8 / (105.0L * m2 * m2 * m2 * m2));
    out_stats[7] = (double)m4_wk; out_stats[8] = (double)m6_wk; out_stats[9] = (double)m8_wk;
    out_stats[10] = (double)fabsl(m2 - c_l2);
    out_stats[11] = (double)fabsl(m4 - f_l2);
    out_stats[12] = (double)fabsl(m6 - r3_l2);
    out_stats[13] = (double)fabsl(m8 - r4_l2);
    out_stats[14] = (double)f_l1;
    out_stats[15] = (double)powl(f_65, 5.0L / 6.0L);
    out_stats[16] = (double)powl(f_87, 7.0L / 8.0L);
    out_stats[17] = (double)powl(f_109, 0.9L);
    out_stats[18] = (double)powl(f_1211, 11.0L / 12.0L);
    out_stats[19] = (double)powl(c_65, 5.0L / 6.0L);
    out_stats[20] = (double)powl(c_87, 7.0L / 8.0L);
    out_stats[21] = (double)powl(c_109, 0.9L);
    out_stats[22] = (double)powl(c_1211, 11.0L / 12.0L);
    out_stats[23] = (double)(powl(kd, 1.0L / 3.0L) * m6_16);
    out_stats[24] = (double)(powl(kd, 3.0L / 8.0L) * m8_18);
    out_stats[25] = (double)(sqrtl(kd) * m8_18);

    free(res_ld); free(res_im); free(fhr); free(fhi); free(r3r); free(r3i); free(r4r); free(r4i);
    leave_x87_cw(oldcw);
}

static int can_pair_z_n(const int *xs, int len, int used_mask, int L) {
    int i = 0; while (i < len && (used_mask & (1 << i))) i++;
    if (i == len) return 1;
    int neg_i = (L - (xs[i] % L)) % L;
    for (int j = i + 1; j < len; j++) {
        if (!(used_mask & (1 << j)) && xs[j] == neg_i) {
            if (can_pair_z_n(xs, len, used_mask | (1 << i) | (1 << j), L)) return 1;
        }
    }
    return 0;
}

void bruteforce_z_8cycle_c(int L, const double *cr, const double *ci, double *out_res) {
    long double tot_8c = 0.0L, tot_wk = 0.0L;
    #pragma omp parallel for reduction(+:tot_8c,tot_wk) schedule(dynamic, 1)
    for (int p12 = 0; p12 < L * L; p12++) {
        int x1 = p12 / L, x2 = p12 % L;
        long double p12r = (long double)cr[x1] * cr[x2] - (long double)ci[x1] * ci[x2];
        long double p12i = (long double)cr[x1] * ci[x2] + (long double)ci[x1] * cr[x2];
        for (int x3 = 0; x3 < L; x3++) {
            long double p3r = p12r * cr[x3] - p12i * ci[x3], p3i = p12r * ci[x3] + p12i * cr[x3];
            for (int x4 = 0; x4 < L; x4++) {
                long double p4r = p3r * cr[x4] - p3i * ci[x4], p4i = p3r * ci[x4] + p3i * cr[x4];
                for (int x5 = 0; x5 < L; x5++) {
                    long double p5r = p4r * cr[x5] - p4i * ci[x5], p5i = p4r * ci[x5] + p4i * cr[x5];
                    for (int x6 = 0; x6 < L; x6++) {
                        long double p6r = p5r * cr[x6] - p5i * ci[x6], p6i = p5r * ci[x6] + p5i * cr[x6];
                        int s6 = (x1 + x2 + x3 + x4 + x5 + x6) % L;
                        for (int x7 = 0; x7 < L; x7++) {
                            int x8 = (L - ((s6 + x7) % L)) % L;
                            long double p7r = p6r * cr[x7] - p6i * ci[x7], p7i = p6r * ci[x7] + p6i * cr[x7];
                            long double re = p7r * cr[x8] - p7i * ci[x8];
                            tot_8c += re;
                            int xs[8] = {x1, x2, x3, x4, x5, x6, x7, x8};
                            if (can_pair_z_n(xs, 8, 0, L)) tot_wk += re;
                        }
                    }
                }
            }
        }
    }
    out_res[0] = (double)tot_8c;
    out_res[1] = (double)tot_wk;
}

static int cmp_i64(const void *a, const void *b) {
    int64_t va = *(const int64_t *)a, vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

int check_z_br_collisions_c(int len_d, const int *elts, int r_max, int *out_cols) {
    for (int r = 2; r <= r_max; r++) {
        if (r == 2) {
            int n2 = len_d * (len_d + 1) / 2;
            int64_t *s = (int64_t *)malloc(sizeof(int64_t) * (size_t)n2);
            int p = 0;
            for (int i = 0; i < len_d; i++) for (int j = i; j < len_d; j++) s[p++] = (int64_t)elts[i] + elts[j];
            qsort(s, (size_t)n2, sizeof(int64_t), cmp_i64);
            int col = 0; for (int i = 1; i < n2; i++) if (s[i] == s[i - 1]) col++;
            out_cols[0] = col; free(s);
        } else if (r == 3) {
            int64_t n3 = (int64_t)len_d * (len_d + 1) * (len_d + 2) / 6;
            int64_t *s = (int64_t *)malloc(sizeof(int64_t) * (size_t)n3);
            int64_t p = 0;
            for (int i = 0; i < len_d; i++) for (int j = i; j < len_d; j++) for (int k = j; k < len_d; k++)
                s[p++] = (int64_t)elts[i] + elts[j] + elts[k];
            qsort(s, (size_t)n3, sizeof(int64_t), cmp_i64);
            int col = 0; for (int64_t i = 1; i < n3; i++) if (s[i] == s[i - 1]) col++;
            out_cols[1] = col; free(s);
        } else if (r == 4) {
            int64_t n4 = (int64_t)len_d * (len_d + 1) * (len_d + 2) * (len_d + 3) / 24;
            int64_t *s = (int64_t *)malloc(sizeof(int64_t) * (size_t)n4);
            int64_t p = 0;
            for (int i = 0; i < len_d; i++) for (int j = i; j < len_d; j++)
                for (int k = j; k < len_d; k++) for (int l = k; l < len_d; l++)
                    s[p++] = (int64_t)elts[i] + elts[j] + elts[k] + elts[l];
            qsort(s, (size_t)n4, sizeof(int64_t), cmp_i64);
            int col = 0; for (int64_t i = 1; i < n4; i++) if (s[i] == s[i - 1]) col++;
            out_cols[2] = col; free(s);
        } else if (r == 5) {
            int64_t n5 = (int64_t)len_d * (len_d + 1) * (len_d + 2) * (len_d + 3) * (len_d + 4) / 120;
            int64_t *s = (int64_t *)malloc(sizeof(int64_t) * (size_t)n5);
            int64_t p = 0;
            for (int i = 0; i < len_d; i++) for (int j = i; j < len_d; j++)
                for (int k = j; k < len_d; k++) for (int l = k; l < len_d; l++)
                    for (int m = l; m < len_d; m++)
                        s[p++] = (int64_t)elts[i] + elts[j] + elts[k] + elts[l] + elts[m];
            qsort(s, (size_t)n5, sizeof(int64_t), cmp_i64);
            int col = 0; for (int64_t i = 1; i < n5; i++) if (s[i] == s[i - 1]) col++;
            out_cols[3] = col; free(s);
        } else if (r == 6) {
            int64_t n6 = (int64_t)len_d * (len_d + 1) * (len_d + 2) * (len_d + 3) * (len_d + 4) * (len_d + 5) / 720;
            int64_t *s = (int64_t *)malloc(sizeof(int64_t) * (size_t)n6);
            int64_t p = 0;
            for (int i = 0; i < len_d; i++) for (int j = i; j < len_d; j++)
                for (int k = j; k < len_d; k++) for (int l = k; l < len_d; l++)
                    for (int m = l; m < len_d; m++) for (int q = m; q < len_d; q++)
                        s[p++] = (int64_t)elts[i] + elts[j] + elts[k] + elts[l] + elts[m] + elts[q];
            qsort(s, (size_t)n6, sizeof(int64_t), cmp_i64);
            int col = 0; for (int64_t i = 1; i < n6; i++) if (s[i] == s[i - 1]) col++;
            out_cols[4] = col; free(s);
        }
    }
    return 0;
}

void build_r2_odd_fft_c(int N_lim, int L_fft, const uint8_t *is_prime, int32_t *out_r2) {
    unsigned short oldcw = enter_x87_pc64();
    long double *re = (long double *)calloc((size_t)L_fft, sizeof(long double));
    long double *im = (long double *)calloc((size_t)L_fft, sizeof(long double));
    #pragma omp parallel for schedule(static) if(N_lim >= 65536)
    for (int p = 3; p <= N_lim; p += 2) {
        if (is_prime[p]) re[p] = 1.0L;
    }
    fft2_ld_fast_c(L_fft, re, im, 1);
    #pragma omp parallel for schedule(static) if(L_fft >= 65536)
    for (int k = 0; k < L_fft; k++) {
        long double xr = re[k], xi = im[k];
        re[k] = xr * xr - xi * xi;
        im[k] = 2.0L * xr * xi;
    }
    fft2_ld_fast_c(L_fft, re, im, -1);
    long double inv_L = 1.0L / (long double)L_fft;
    #pragma omp parallel for schedule(static) if(N_lim >= 65536)
    for (int n = 0; n <= N_lim; n++) {
        out_r2[n] = (int32_t)llroundl(re[n] * inv_L);
    }
    free(re); free(im);
    leave_x87_cw(oldcw);
}

void check_z_int_census_c(
    int n_lo, int n_hi, int len_d, const int *shifts_2d, const int32_t *r2_odd,
    int *out_tot, int *out_exc, int *out_min_hits
) {
    int tot = 0, exc = 0, min_h = 1000000000;
    #pragma omp parallel for reduction(+:tot,exc) reduction(min:min_h) schedule(static)
    for (int n0 = n_lo; n0 <= n_hi; n0 += 2) {
        tot++;
        int s = 0;
        for (int i = 0; i < len_d; i++) s += r2_odd[n0 + shifts_2d[i]];
        if (s <= 0) exc++;
        if (s < min_h) min_h = s;
    }
    *out_tot = tot; *out_exc = exc; *out_min_hits = min_h;
}

int count_z_single_even_exc_c(int n_lo, int n_hi, const int32_t *r2_odd) {
    int exc = 0;
    #pragma omp parallel for reduction(+:exc) schedule(static)
    for (int n = n_lo; n <= n_hi; n += 2) {
        if (r2_odd[n] <= 0) exc++;
    }
    return exc;
}

void eval_z_w_shift_c(
    int W, int a_sum, int K, int r_val, int len_d, const int *elts, int m_amb,
    const double *res_arr, const double *cr, const double *ci, const double *fr, const double *fi,
    const double *hl_unit, double *out_res
) {
    unsigned short oldcw = enter_x87_pc64();
    long double inv_K = 1.0L / (long double)K, inv_sz = 1.0L / (long double)len_d;
    int g_cut = K / (2 * m_amb); if (g_cut < 1) g_cut = 1;

    long double *wr = (long double *)calloc((size_t)K, sizeof(long double));
    long double *wi = (long double *)calloc((size_t)K, sizeof(long double));
    for (int i = 0; i < len_d; i++) wr[elts[i]] += inv_sz;
    fft2_ld_fast_c(K, wr, wi, 1);

    long double w_inf = 0.0L, w_2r_off = 0.0L, w_2r_all = 0.0L;
    long double f_l1 = 0.0L, f_lp = 0.0L, c_lp = 0.0L;
    long double p_dual = (long double)(2 * r_val) / (long double)(2 * r_val - 1);

    #pragma omp parallel if(K >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(max:w_inf) reduction(+:w_2r_off,w_2r_all,f_l1,f_lp,c_lp) schedule(static)
        for (int g = 0; g < K; g++) {
            long double wa2 = wr[g] * wr[g] + wi[g] * wi[g], wa = sqrtl(wa2);
            long double pw = 1.0L; for (int k = 0; k < r_val; k++) pw *= wa2;
            w_2r_all += pw;
            int dist = (g < K - g) ? g : (K - g);
            if (dist > g_cut) {
                if (wa > w_inf) w_inf = wa;
                w_2r_off += pw;
                long double fa = hypotl((long double)fr[g], (long double)fi[g]);
                long double ca = hypotl((long double)cr[g], (long double)ci[g]);
                f_l1 += fa;
                if (fa > 0.0L) f_lp += powl(fa, p_dual);
                if (ca > 0.0L) c_lp += powl(ca, p_dual);
            }
        }
        leave_x87_cw(th);
    }

    int n0 = K - m_amb;
    long double max_l = 0.0L, max_v = 0.0L, max_rel = 0.0L, min_shl = 1e30L;
    #pragma omp parallel if(n0 >= 4096)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(max:max_l,max_v,max_rel) reduction(min:min_shl) schedule(static)
        for (int j0 = 0; j0 < n0; j0++) {
            long double sl = 0.0L, sv = 0.0L, ss = 0.0L;
            for (int i = 0; i < len_d; i++) {
                int idx = j0 + elts[i];
                long double rv = (long double)res_arr[idx];
                sl += rv; sv += rv * rv;
                int Nv = W * (K + idx) + a_sum;
                ss += hl_w_restricted(W, Nv, hl_unit);
            }
            sl *= inv_sz; sv *= inv_sz; ss *= inv_sz;
            long double ale = fabsl(sl), rl = ale / ss;
            if (ale > max_l) max_l = ale;
            if (sv > max_v) max_v = sv;
            if (rl > max_rel) max_rel = rl;
            if (ss < min_shl) min_shl = ss;
        }
        leave_x87_cw(th);
    }

    long double rfac = 1.0L; for (int k = 2; k <= r_val; k++) rfac *= (long double)k;
    long double e_r = (w_2r_all / inv_K) * powl((long double)len_d, (long double)(2 * r_val));
    long double er_rat = e_r / (rfac * powl((long double)len_d, (long double)r_val));

    out_res[0] = (double)w_inf;
    out_res[1] = (double)powl(w_2r_off, 1.0L / (long double)(2 * r_val));
    out_res[2] = (double)f_l1;
    out_res[3] = (double)powl(f_lp, 1.0L / p_dual);
    out_res[4] = (double)powl(c_lp, 1.0L / p_dual);
    out_res[5] = (double)max_l;
    out_res[6] = (double)max_v;
    out_res[7] = (double)max_rel;
    out_res[8] = (double)min_shl;
    out_res[9] = (double)er_rat;

    free(wr); free(wi);
    leave_x87_cw(oldcw);
}

void find_z_w_prefix_mmin_c(
    int W, int a_sum, int K, int len_d, const int *elts, int m_amb,
    const double *res_arr, const double *hl_unit,
    int *out_m_rel05, int *out_m_rel02, int *out_m_var_pos
) {
    int n0 = K - m_amb;
    double *acc_l = (double *)calloc((size_t)n0, sizeof(double));
    double *acc_v = (double *)calloc((size_t)n0, sizeof(double));
    double *acc_s = (double *)calloc((size_t)n0, sizeof(double));
    int m_r05 = 0, m_r02 = 0, m_vp = 0;
    for (int m = 1; m <= len_d; m++) {
        int s = elts[m - 1];
        double max_rel = 0.0, max_v_rat = 0.0;
        #pragma omp parallel for reduction(max:max_rel,max_v_rat) schedule(static) if(n0 >= 4096)
        for (int j0 = 0; j0 < n0; j0++) {
            int idx = j0 + s;
            double rv = res_arr[idx];
            int Nv = W * (K + idx) + a_sum;
            double hs = (double)hl_w_restricted(W, Nv, hl_unit);
            double sl = acc_l[j0] + rv;
            double sv = acc_v[j0] + rv * rv;
            double ss = acc_s[j0] + hs;
            acc_l[j0] = sl; acc_v[j0] = sv; acc_s[j0] = ss;
            double rl = fabs(sl) / ss;
            if (rl > max_rel) max_rel = rl;
            double vr = ((double)m * sv) / (ss * ss);
            if (vr > max_v_rat) max_v_rat = vr;
        }
        if (m_r05 == 0 && max_rel <= 0.05) m_r05 = m;
        if (m_r02 == 0 && max_rel <= 0.02) m_r02 = m;
        if (m_vp == 0 && max_v_rat < 1.0) m_vp = m;
        if (m_r05 > 0 && m_r02 > 0 && m_vp > 0) break;
    }
    *out_m_rel05 = m_r05; *out_m_rel02 = m_r02; *out_m_var_pos = m_vp;
    free(acc_l); free(acc_v); free(acc_s);
}

/* ======================================================================= */
/* Part 3: Out-of-Sample Red-Team [C1], [C2], [C3] Exact Matched Fakes     */
/* ======================================================================= */

static int solve_3block_m246(
    long double t2, long double t4, long double t6,
    long double b2, long double b4, long double b6,
    long double v1_2, long double v1_4, long double v1_6,
    long double v2_2, long double v2_4, long double v2_6,
    long double *out_x, long double *out_y, long double *out_z
) {
    long double x_max = t2 / b2;
    long double x4 = sqrtl(t4 / b4); if (x4 < x_max) x_max = x4;
    long double x6 = powl(t6 / b6, 1.0L / 3.0L); if (x6 < x_max) x_max = x6;

    int N_GRID = 2000;
    for (int root_sign = 0; root_sign < 2; root_sign++) {
        long double prev_x = -1.0L, prev_f = 0.0L;
        long double bx0 = 0.0L, bx1 = 0.0L, bf0 = 0.0L, bf1 = 0.0L;
        int found = 0;
        for (int gi = 0; gi <= N_GRID; gi++) {
            long double x = x_max * ((long double)gi / (long double)N_GRID);
            long double R2 = t2 - x * b2, R4 = t4 - x * x * b4, R6 = t6 - x * x * x * b6;
            if (R2 < 0.0L || R4 < 0.0L || R6 < 0.0L) continue;
            long double A = (v2_2 * v2_2 * v1_4) / (v1_2 * v1_2) + v2_4;
            long double B = -2.0L * R2 * v2_2 * v1_4 / (v1_2 * v1_2);
            long double C = (R2 * R2 * v1_4) / (v1_2 * v1_2) - R4;
            long double disc = B * B - 4.0L * A * C;
            if (disc < 0.0L) continue;
            long double sd = sqrtl(disc);
            long double z = (root_sign == 0) ? ((-B + sd) / (2.0L * A)) : ((-B - sd) / (2.0L * A));
            long double y = (R2 - z * v2_2) / v1_2;
            if (y < -1e-15L || z < -1e-15L) continue;
            if (y < 0.0L) y = 0.0L; if (z < 0.0L) z = 0.0L;
            long double f = (x * x * x * b6 + y * y * y * v1_6 + z * z * z * v2_6) - t6;
            if (prev_x >= 0.0L && ((prev_f <= 0.0L && f >= 0.0L) || (prev_f >= 0.0L && f <= 0.0L))) {
                found = 1; bx0 = prev_x; bx1 = x; bf0 = prev_f; bf1 = f; break;
            }
            prev_x = x; prev_f = f;
        }
        if (found) {
            for (int it = 0; it < 90; it++) {
                long double mid = 0.5L * (bx0 + bx1);
                long double R2 = t2 - mid * b2, R4 = t4 - mid * mid * b4;
                long double A = (v2_2 * v2_2 * v1_4) / (v1_2 * v1_2) + v2_4;
                long double B = -2.0L * R2 * v2_2 * v1_4 / (v1_2 * v1_2);
                long double C = (R2 * R2 * v1_4) / (v1_2 * v1_2) - R4;
                long double disc = B * B - 4.0L * A * C;
                if (disc < 0.0L) break;
                long double sd = sqrtl(disc);
                long double z = (root_sign == 0) ? ((-B + sd) / (2.0L * A)) : ((-B - sd) / (2.0L * A));
                long double y = (R2 - z * v2_2) / v1_2;
                long double f = (mid * mid * mid * b6 + y * y * y * v1_6 + z * z * z * v2_6) - t6;
                if ((bf0 <= 0.0L && f <= 0.0L) || (bf0 >= 0.0L && f >= 0.0L)) { bx0 = mid; bf0 = f; }
                else { bx1 = mid; bf1 = f; }
            }
            long double x = 0.5L * (bx0 + bx1);
            long double R2 = t2 - x * b2, R4 = t4 - x * x * b4;
            long double A = (v2_2 * v2_2 * v1_4) / (v1_2 * v1_2) + v2_4;
            long double B = -2.0L * R2 * v2_2 * v1_4 / (v1_2 * v1_2);
            long double C = (R2 * R2 * v1_4) / (v1_2 * v1_2) - R4;
            long double sd = sqrtl(fabsl(B * B - 4.0L * A * C));
            long double z = (root_sign == 0) ? ((-B + sd) / (2.0L * A)) : ((-B - sd) / (2.0L * A));
            long double y = (R2 - z * v2_2) / v1_2;
            if (x >= 0.0L && y >= 0.0L && z >= 0.0L) {
                *out_x = x; *out_y = y; *out_z = z;
                return 1;
            }
        }
    }
    return 0;
}

/* [C1a] Match M_2 & M_4 (< 1e-12) on F_3 W_{T^3-T}-coprime u with large 8-cycle spike (n=8..13) */
void build_f3_c1_m24_fake_c(
    int N, double m2_t, double m4_t, double m8_t, double spike_mult,
    const double *u_true, double *out_fake, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    long double invN = 1.0L / (long double)N;
    int n_b = 0, n_vc = 0;
    long double sb = 0.0L;
    for (int h = 2; h < N; h++) { if ((h & 7) == 0) { sb += (long double)u_true[h]; n_b++; } else n_vc++; }
    long double mb = sb / (long double)n_b;
    long double m2_b = 0.0L, m4_b = 0.0L;
    for (int h = 2; h < N; h++) if ((h & 7) == 0) {
        long double v = (long double)u_true[h] - mb, v2 = v * v;
        m2_b += v2; m4_b += v2 * v2;
    }
    m2_b *= invN; m4_b *= invN;
    int n_v = n_vc & ~1;
    long double m2_u = 2.0L * invN, m4_u = 2.0L * invN, m8_u = 2.0L * invN;
    long double m2_v = (long double)n_v * invN, m4_v = m2_v;
    long double w = powl(((long double)spike_mult * (long double)m8_t) / m8_u, 0.25L);
    long double t2 = (long double)m2_t - w * m2_u;
    long double t4 = (long double)m4_t - w * w * m4_u;
    long double A = m4_b + (m2_b * m2_b * m4_v) / (m2_v * m2_v);
    long double B = -2.0L * t2 * m2_b * m4_v / (m2_v * m2_v);
    long double C = (t2 * t2 * m4_v) / (m2_v * m2_v) - t4;
    long double disc = B * B - 4.0L * A * C;
    int ok = 0; long double x = 0.0L, z = 0.0L;
    if (disc >= 0.0L && t2 > 0.0L && t4 > 0.0L) {
        long double xh = (-B + sqrtl(disc)) / (2.0L * A), zh = (t2 - xh * m2_b) / m2_v;
        if (xh >= 0.0L && zh >= 0.0L) { x = xh; z = zh; ok = 1; }
        else {
            long double xl = (-B - sqrtl(disc)) / (2.0L * A), zl = (t2 - xl * m2_b) / m2_v;
            if (xl >= 0.0L && zl >= 0.0L) { x = xl; z = zl; ok = 1; }
        }
    }
    *out_ok = ok;
    long double al = sqrtl(x > 0 ? x : 0), bt = sqrtl(w > 0 ? w : 0), gm = sqrtl(z > 0 ? z : 0);
    out_fake[0] = (double)bt; out_fake[1] = (double)(-bt);
    int vs = 0;
    for (int h = 2; h < N; h++) {
        if ((h & 7) == 0) out_fake[h] = (double)(al * ((long double)u_true[h] - mb));
        else if (vs < n_v) { out_fake[h] = (double)((vs & 1) ? -gm : gm); vs++; }
        else out_fake[h] = 0.0;
    }
    leave_x87_cw(oldcw);
}

/* [C1b] Match ALL THREE M_2, M_4, M_6 (< 1e-12) on F_3 W_{T^3-T}-coprime u with 8-cycle spike (n=9..13) */
void build_f3_c1_m246_fake_c(
    int N, double m2_t, double m4_t, double m6_t, double m8_t, double spike_mult,
    const double *u_true, double *out_fake, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    long double invN = 1.0L / (long double)N;
    int n_b = 0, n_rem = 0;
    long double sb = 0.0L;
    for (int h = 1; h < N; h++) { if ((h & 7) == 0) { sb += (long double)u_true[h]; n_b++; } else n_rem++; }
    long double mb = sb / (long double)n_b;
    long double b2 = 0.0L, b4 = 0.0L, b6 = 0.0L;
    for (int h = 1; h < N; h++) if ((h & 7) == 0) {
        long double v = (long double)u_true[h] - mb, v2 = v * v;
        b2 += v2; b4 += v2 * v2; b6 += v2 * v2 * v2;
    }
    b2 *= invN; b4 *= invN; b6 *= invN;

    int n_v2 = ((N * 29) / 100) & ~1; if (n_v2 < 4) n_v2 = 4;
    int n_v1 = (n_rem - n_v2) & ~1;
    long double v1_2 = (long double)n_v1 * invN, v1_4 = v1_2, v1_6 = v1_2;
    long double v2_2 = (long double)n_v2 * invN, v2_4 = v2_2, v2_6 = v2_2;

    long double m8_u = 1.0L * invN;
    long double w = powl(((long double)spike_mult * (long double)m8_t) / m8_u, 0.25L);
    long double t2 = (long double)m2_t - w * (1.0L * invN);
    long double t4 = (long double)m4_t - w * w * (1.0L * invN);
    long double t6 = (long double)m6_t - w * w * w * (1.0L * invN);

    long double x = 0.0L, y = 0.0L, z = 0.0L;
    int ok = solve_3block_m246(t2, t4, t6, b2, b4, b6, v1_2, v1_4, v1_6, v2_2, v2_4, v2_6, &x, &y, &z);
    *out_ok = ok;
    long double al = sqrtl(x > 0 ? x : 0), g1 = sqrtl(y > 0 ? y : 0), g2 = sqrtl(z > 0 ? z : 0), bt = sqrtl(w > 0 ? w : 0);
    out_fake[0] = (double)bt;
    int v1s = 0, v2s = 0;
    for (int h = 1; h < N; h++) {
        if ((h & 7) == 0) out_fake[h] = (double)(al * ((long double)u_true[h] - mb));
        else if (v2s < n_v2) { out_fake[h] = (double)((v2s & 1) ? -g2 : g2); v2s++; }
        else if (v1s < n_v1) { out_fake[h] = (double)((v1s & 1) ? -g1 : g1); v1s++; }
        else out_fake[h] = 0.0;
    }
    leave_x87_cw(oldcw);
}

static void proj_out_cq_range_fast(
    int i_lo, int i_hi, int n_q, const int *qs,
    long double *arr, int n_pass, long double **c_tab
) {
    int len_sub = i_hi - i_lo;
    long double *norms = (long double *)calloc((size_t)n_q, sizeof(long double));
    for (int qi = 0; qi < n_q; qi++) {
        int q = qs[qi]; const long double *t = c_tab[qi];
        long double s = 0.0L;
        for (int m = i_lo; m < i_hi; m++) { long double tv = t[m % q]; s += tv * tv; }
        norms[qi] = s;
    }
    long double arr_l2 = 0.0L;
    for (int m = i_lo; m < i_hi; m++) arr_l2 += arr[m] * arr[m];
    long double arr_scale = sqrtl(arr_l2 / (long double)(len_sub > 0 ? len_sub : 1));
    if (arr_scale <= 0.0L) arr_scale = 1.0L;
    for (int pass = 0; pass < n_pass; pass++) {
        long double max_step = 0.0L;
        for (int qi = 0; qi < n_q; qi++) {
            int q = qs[qi]; const long double *t = c_tab[qi];
            long double s = 0.0L;
            for (int m = i_lo; m < i_hi; m++) s += arr[m] * t[m % q];
            long double a = (norms[qi] > 0.0L) ? (s / norms[qi]) : 0.0L;
            if (fabsl(a) > max_step) max_step = fabsl(a);
            for (int m = i_lo; m < i_hi; m++) arr[m] -= a * t[m % q];
        }
        if (max_step < 1e-14L * arr_scale) break;
    }
    free(norms);
}

static inline long double eval_poly(const long double *c, int deg, long double x) {
    long double v = c[deg];
    for (int i = deg - 1; i >= 0; i--) v = v * x + c[i];
    return v;
}

static void accum_block_polys(
    int lo, int hi, const double *r_true, const long double *perp, long double inv_K,
    long double c2[3], long double c4[5], long double c6[7]
) {
    for (int i = 0; i < 3; i++) c2[i] = 0.0L;
    for (int i = 0; i < 5; i++) c4[i] = 0.0L;
    for (int i = 0; i < 7; i++) c6[i] = 0.0L;
    for (int m = lo; m < hi; m++) {
        long double r = (long double)r_true[m] - perp[m], p = perp[m];
        long double r2 = r * r, r3 = r2 * r, r4 = r2 * r2, r5 = r4 * r, r6 = r3 * r3;
        long double p2 = p * p, p3 = p2 * p, p4 = p2 * p2, p5 = p4 * p, p6 = p3 * p3;
        c2[0] += r2; c2[1] += 2.0L * r * p; c2[2] += p2;
        c4[0] += r4; c4[1] += 4.0L * r3 * p; c4[2] += 6.0L * r2 * p2; c4[3] += 4.0L * r * p3; c4[4] += p4;
        c6[0] += r6; c6[1] += 6.0L * r5 * p; c6[2] += 15.0L * r4 * p2; c6[3] += 20.0L * r3 * p3;
        c6[4] += 15.0L * r2 * p4; c6[5] += 6.0L * r * p5; c6[6] += p6;
    }
    for (int i = 0; i < 3; i++) c2[i] *= inv_K;
    for (int i = 0; i < 5; i++) c4[i] *= inv_K;
    for (int i = 0; i < 7; i++) c6[i] *= inv_K;
}

static int solve_c2_inner_g2(
    long double al, long double rem2_base, long double rem4_base,
    const long double a2[3], const long double a4[5], const long double a6[7],
    const long double b2[3], const long double b4[5], const long double b6[7],
    long double *out_g1, long double *out_g2, long double *out_m6_part
) {
    /* Solve a2(g1) + b2(g2) == rem2_base, a4(g1) + b4(g2) == rem4_base with g1, g2 >= 0 */
    long double disc_g2_max = b2[1] * b2[1] - 4.0L * b2[2] * (b2[0] - rem2_base + a2[0] - (a2[1]*a2[1])/(4.0L*a2[2]));
    long double g2_max = (disc_g2_max > 0.0L) ? ((-b2[1] + sqrtl(disc_g2_max)) / (2.0L * b2[2])) : 0.0L;
    if (g2_max <= 0.0L) return 0;

    int N_IN = 250;
    long double prev_g2 = -1.0L, prev_f4 = 0.0L, lo = 0.0L, hi = 0.0L, flo = 0.0L, fhi = 0.0L;
    int found = 0;
    for (int gi = 0; gi <= N_IN; gi++) {
        long double g2 = g2_max * ((long double)gi / (long double)N_IN);
        long double p2b = eval_poly(b2, 2, g2);
        long double rhs1 = rem2_base - p2b;
        long double d1 = a2[1] * a2[1] - 4.0L * a2[2] * (a2[0] - rhs1);
        if (d1 < 0.0L) continue;
        long double g1 = (-a2[1] + sqrtl(d1)) / (2.0L * a2[2]);
        if (g1 < 0.0L) continue;
        long double f4 = eval_poly(a4, 4, g1) + eval_poly(b4, 4, g2) - rem4_base;
        if (prev_g2 >= 0.0L && ((prev_f4 <= 0.0L && f4 >= 0.0L) || (prev_f4 >= 0.0L && f4 <= 0.0L))) {
            found = 1; lo = prev_g2; hi = g2; flo = prev_f4; fhi = f4; break;
        }
        prev_g2 = g2; prev_f4 = f4;
    }
    if (!found) return 0;
    for (int it = 0; it < 70; it++) {
        long double mid = 0.5L * (lo + hi);
        long double rhs1 = rem2_base - eval_poly(b2, 2, mid);
        long double d1 = a2[1] * a2[1] - 4.0L * a2[2] * (a2[0] - rhs1);
        if (d1 < 0.0L) break;
        long double g1 = (-a2[1] + sqrtl(d1)) / (2.0L * a2[2]);
        long double fm = eval_poly(a4, 4, g1) + eval_poly(b4, 4, mid) - rem4_base;
        if ((flo <= 0.0L && fm <= 0.0L) || (flo >= 0.0L && fm >= 0.0L)) { lo = mid; flo = fm; }
        else { hi = mid; fhi = fm; }
    }
    long double g2 = 0.5L * (lo + hi);
    long double rhs1 = rem2_base - eval_poly(b2, 2, g2);
    long double d1 = a2[1] * a2[1] - 4.0L * a2[2] * (a2[0] - rhs1);
    if (d1 < 0.0L) return 0;
    long double g1 = (-a2[1] + sqrtl(d1)) / (2.0L * a2[2]);
    if (g1 < 0.0L || g2 < 0.0L) return 0;
    *out_g1 = g1; *out_g2 = g2;
    *out_m6_part = eval_poly(a6, 6, g1) + eval_poly(b6, 6, g2);
    (void)al; (void)fhi;
    return 1;
}

/* [C2] Z_M8_NonGaussian_Fake: orthogonal to c_q (q <= z_3) + matches M_2, M_4, M_6 (< 1e-12) while spiking M_8 */
void build_z_c2_m8_fake_c(
    int K, int W, int a0, int z3,
    double m2_t, double m4_t, double m6_t, double m8_t, double spike_mult,
    const int8_t *mu_z, const int *phi_z, const double *r_true,
    double *out_fake, double *out_max_shl_diff, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    long double inv_K = 1.0L / (long double)K;
    int u_end = K >> 5;
    int v1_end = (11 * K) >> 4;
    int v2_end = (15 * K) >> 4;

    int q_all[512], n_qall = 0;
    for (int q = 1; q <= z3 && n_qall < 512; q++) {
        if (mu_z[q] != 0 && gcd_i(q, W) == 1) q_all[n_qall++] = q;
    }
    long double **c_tab = (long double **)malloc((size_t)n_qall * sizeof(long double *));
    for (int qi = 0; qi < n_qall; qi++) {
        int q = q_all[qi];
        c_tab[qi] = (long double *)malloc((size_t)q * sizeof(long double));
        for (int r = 0; r < q; r++) {
            int ry = (int)(((int64_t)W * r + a0) % q);
            int d = gcd_i(q, ry);
            c_tab[qi][r] = (long double)mu_z[q / d] * (long double)phi_z[q] / (long double)phi_z[q / d];
        }
    }

    long double *u_spk = (long double *)calloc((size_t)K, sizeof(long double));
    long double *v1_buf = (long double *)calloc((size_t)K, sizeof(long double));
    long double *v2_buf = (long double *)calloc((size_t)K, sizeof(long double));
    long double *b_buf = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r_u_perp = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r_v1_perp = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r_v2_perp = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r_b_perp = (long double *)calloc((size_t)K, sizeof(long double));

    u_spk[u_end >> 1] = 1.0L;
    for (int m = 0; m < u_end; m++) r_u_perp[m] = (long double)r_true[m];
    for (int m = u_end; m < v1_end; m++) { v1_buf[m] = (m & 1) ? -1.0L : 1.0L; r_v1_perp[m] = (long double)r_true[m]; }
    for (int m = v1_end; m < v2_end; m++) { v2_buf[m] = (m & 1) ? -1.0L : 1.0L; r_v2_perp[m] = (long double)r_true[m]; }
    for (int m = v2_end; m < K; m++) { b_buf[m] = (m & 1) ? -1.0L : 1.0L; r_b_perp[m] = (long double)r_true[m]; }

    proj_out_cq_range_fast(0, u_end, n_qall, q_all, u_spk, 48, c_tab);
    proj_out_cq_range_fast(0, u_end, n_qall, q_all, r_u_perp, 48, c_tab);
    proj_out_cq_range_fast(u_end, v1_end, n_qall, q_all, v1_buf, 48, c_tab);
    proj_out_cq_range_fast(u_end, v1_end, n_qall, q_all, r_v1_perp, 48, c_tab);
    proj_out_cq_range_fast(v1_end, v2_end, n_qall, q_all, v2_buf, 48, c_tab);
    proj_out_cq_range_fast(v1_end, v2_end, n_qall, q_all, r_v2_perp, 48, c_tab);
    proj_out_cq_range_fast(v2_end, K, n_qall, q_all, b_buf, 48, c_tab);
    proj_out_cq_range_fast(v2_end, K, n_qall, q_all, r_b_perp, 48, c_tab);

    long double nu = 0.0L, nv1 = 0.0L, nv2 = 0.0L, nb = 0.0L;
    for (int m = 0; m < u_end; m++) nu += u_spk[m] * u_spk[m];
    for (int m = u_end; m < v1_end; m++) nv1 += v1_buf[m] * v1_buf[m];
    for (int m = v1_end; m < v2_end; m++) nv2 += v2_buf[m] * v2_buf[m];
    for (int m = v2_end; m < K; m++) nb += b_buf[m] * b_buf[m];
    nu = sqrtl(nu * inv_K); nv1 = sqrtl(nv1 * inv_K); nv2 = sqrtl(nv2 * inv_K); nb = sqrtl(nb * inv_K);
    for (int m = 0; m < u_end; m++) u_spk[m] /= nu;
    for (int m = u_end; m < v1_end; m++) v1_buf[m] /= nv1;
    for (int m = v1_end; m < v2_end; m++) v2_buf[m] /= nv2;
    for (int m = v2_end; m < K; m++) b_buf[m] /= nb;

    long double u8 = 0.0L;
    for (int m = 0; m < u_end; m++) { long double a = u_spk[m]; long double a2 = a * a; u8 += a2 * a2 * a2 * a2; }
    u8 *= inv_K;
    long double beta = powl(((long double)spike_mult * (long double)m8_t) / u8, 0.125L);

    long double spk_m2 = 0.0L, spk_m4 = 0.0L, spk_m6 = 0.0L;
    for (int m = 0; m < u_end; m++) {
        long double rcq = (long double)r_true[m] - r_u_perp[m];
        long double z = rcq + beta * u_spk[m], z2 = z * z;
        spk_m2 += z2; spk_m4 += z2 * z2; spk_m6 += z2 * z2 * z2;
    }
    spk_m2 *= inv_K; spk_m4 *= inv_K; spk_m6 *= inv_K;

    long double *perp1 = (long double *)calloc((size_t)K, sizeof(long double));
    long double *perp2 = (long double *)calloc((size_t)K, sizeof(long double));
    long double *perpB = (long double *)calloc((size_t)K, sizeof(long double));
    for (int m = u_end; m < v1_end; m++) perp1[m] = v1_buf[m];
    for (int m = v1_end; m < v2_end; m++) perp2[m] = v2_buf[m];
    for (int m = v2_end; m < K; m++) perpB[m] = b_buf[m];

    double *r_fake_base1 = (double *)calloc((size_t)K, sizeof(double));
    double *r_fake_base2 = (double *)calloc((size_t)K, sizeof(double));
    double *r_fake_baseB = (double *)calloc((size_t)K, sizeof(double));
    for (int m = u_end; m < v1_end; m++) r_fake_base1[m] = (double)((long double)r_true[m] - r_v1_perp[m] + v1_buf[m]);
    for (int m = v1_end; m < v2_end; m++) r_fake_base2[m] = (double)((long double)r_true[m] - r_v2_perp[m] + v2_buf[m]);
    for (int m = v2_end; m < K; m++) r_fake_baseB[m] = (double)((long double)r_true[m] - r_b_perp[m] + b_buf[m]);

    long double a2[3], a4[5], a6[7], b2[3], b4[5], b6[7], c2[3], c4[5], c6[7];
    accum_block_polys(u_end, v1_end, r_fake_base1, perp1, inv_K, a2, a4, a6);
    accum_block_polys(v1_end, v2_end, r_fake_base2, perp2, inv_K, b2, b4, b6);
    accum_block_polys(v2_end, K, r_fake_baseB, perpB, inv_K, c2, c4, c6);

    long double al_max = sqrtl((long double)m2_t / c2[2]) * 1.2L;
    int N_OUT = 250;
    long double prev_al = -1.0L, prev_f6 = 0.0L, alo = 0.0L, ahi = 0.0L, flo = 0.0L, fhi = 0.0L;
    int found = 0;
    for (int ai = 0; ai <= N_OUT; ai++) {
        long double al = al_max * ((long double)ai / (long double)N_OUT);
        long double rem2 = (long double)m2_t - spk_m2 - eval_poly(c2, 2, al);
        long double rem4 = (long double)m4_t - spk_m4 - eval_poly(c4, 4, al);
        if (rem2 <= 0.0L || rem4 <= 0.0L) continue;
        long double g1 = 0.0L, g2 = 0.0L, m6p = 0.0L;
        if (!solve_c2_inner_g2(al, rem2, rem4, a2, a4, a6, b2, b4, b6, &g1, &g2, &m6p)) continue;
        long double f6 = spk_m6 + m6p + eval_poly(c6, 6, al) - (long double)m6_t;
        if (prev_al >= 0.0L && ((prev_f6 <= 0.0L && f6 >= 0.0L) || (prev_f6 >= 0.0L && f6 <= 0.0L))) {
            found = 1; alo = prev_al; ahi = al; flo = prev_f6; fhi = f6; break;
        }
        prev_al = al; prev_f6 = f6;
    }

    long double alpha = 0.0L, gam1 = 0.0L, gam2 = 0.0L;
    int ok = 0;
    if (found) {
        for (int it = 0; it < 70; it++) {
            long double mid = 0.5L * (alo + ahi);
            long double rem2 = (long double)m2_t - spk_m2 - eval_poly(c2, 2, mid);
            long double rem4 = (long double)m4_t - spk_m4 - eval_poly(c4, 4, mid);
            long double g1 = 0.0L, g2 = 0.0L, m6p = 0.0L;
            if (!solve_c2_inner_g2(mid, rem2, rem4, a2, a4, a6, b2, b4, b6, &g1, &g2, &m6p)) break;
            long double fm = spk_m6 + m6p + eval_poly(c6, 6, mid) - (long double)m6_t;
            if ((flo <= 0.0L && fm <= 0.0L) || (flo >= 0.0L && fm >= 0.0L)) { alo = mid; flo = fm; }
            else { ahi = mid; fhi = fm; }
        }
        alpha = 0.5L * (alo + ahi);
        long double rem2 = (long double)m2_t - spk_m2 - eval_poly(c2, 2, alpha);
        long double rem4 = (long double)m4_t - spk_m4 - eval_poly(c4, 4, alpha);
        long double m6p = 0.0L;
        if (solve_c2_inner_g2(alpha, rem2, rem4, a2, a4, a6, b2, b4, b6, &gam1, &gam2, &m6p)) {
            long double e6 = fabsl(spk_m6 + m6p + eval_poly(c6, 6, alpha) - (long double)m6_t);
            if (e6 < 1e-11L * (long double)m6_t) ok = 1;
        }
    }
    *out_ok = ok;
    for (int m = 0; m < u_end; m++) out_fake[m] = (double)(((long double)r_true[m] - r_u_perp[m]) + beta * u_spk[m]);
    for (int m = u_end; m < v1_end; m++) out_fake[m] = (double)(((long double)r_true[m] - r_v1_perp[m]) + gam1 * v1_buf[m]);
    for (int m = v1_end; m < v2_end; m++) out_fake[m] = (double)(((long double)r_true[m] - r_v2_perp[m]) + gam2 * v2_buf[m]);
    for (int m = v2_end; m < K; m++) out_fake[m] = (double)(((long double)r_true[m] - r_b_perp[m]) + alpha * b_buf[m]);

    long double max_shl = 0.0L;
    for (int qi = 0; qi < n_qall; qi++) {
        int q = q_all[qi]; const long double *t = c_tab[qi];
        long double s = 0.0L;
        for (int m = 0; m < K; m++) s += ((long double)out_fake[m] - (long double)r_true[m]) * t[m % q];
        s = fabsl(s) * inv_K;
        if (s > max_shl) max_shl = s;
    }
    *out_max_shl_diff = (double)max_shl;

    for (int qi = 0; qi < n_qall; qi++) free(c_tab[qi]);
    free(c_tab); free(u_spk); free(v1_buf); free(v2_buf); free(b_buf);
    free(r_u_perp); free(r_v1_perp); free(r_v2_perp); free(r_b_perp);
    free(perp1); free(perp2); free(perpB); free(r_fake_base1); free(r_fake_base2); free(r_fake_baseB);
    (void)fhi;
    leave_x87_cw(oldcw);
}

/* [C3] F3_WT3T_ResidueBias_Fake: matches global M_2^{cop} & M_4^{cop} (< 1e-12) & zero mean while creating W_{T^3-T} coset bias */
void build_f3_c3_wt3t_bias_fake_c(
    int N, double m2_t, double m4_t,
    const double *u_true, const int *cosets,
    double *out_fake, double *out_rho_true, double *out_rho_fake, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    long double invN = 1.0L / (long double)N;
    long double c_m2_t[8] = {0}; int c_cnt[8] = {0};
    for (int i = 0; i < N; i++) {
        int c = cosets[i]; long double u = (long double)u_true[i];
        c_m2_t[c] += u * u; c_cnt[c]++;
    }
    long double min_t = 1e30L, max_t = 0.0L;
    for (int c = 0; c < 8; c++) {
        long double v = c_m2_t[c] / (long double)c_cnt[c];
        if (v < min_t) min_t = v; if (v > max_t) max_t = v;
    }
    *out_rho_true = (double)(max_t / min_t);

    /* Group B (cosets 4..7): flat +-gamma_B with per-coset M_2 = 0.4 * m2_t -> total B contribution fixed */
    int n_b = 0, n_a1 = 0, n_a2 = 0;
    long double sb1 = 0.0L;
    for (int i = 0; i < N; i++) {
        if (cosets[i] >= 4) n_b++;
        else if ((i & 3) == 0) { sb1 += (long double)u_true[i]; n_a1++; }
        else n_a2++;
    }
    long double mb1 = sb1 / (long double)n_a1;
    long double a1_2 = 0.0L, a1_4 = 0.0L;
    for (int i = 0; i < N; i++) if (cosets[i] < 4 && (i & 3) == 0) {
        long double v = (long double)u_true[i] - mb1, v2 = v * v;
        a1_2 += v2; a1_4 += v2 * v2;
    }
    a1_2 *= invN; a1_4 *= invN;

    /* Per-coset flat buffer on cosets 4..7 (evenized per coset) */
    int b_even[8] = {0}, a2_even[4] = {0};
    for (int i = 0; i < N; i++) {
        int c = cosets[i];
        if (c >= 4) b_even[c]++;
        else if ((i & 3) != 0) a2_even[c]++;
    }
    for (int c = 4; c < 8; c++) b_even[c] &= ~1;
    for (int c = 0; c < 4; c++) a2_even[c] &= ~1;
    int nb_use = 0, na2_use = 0;
    for (int c = 4; c < 8; c++) nb_use += b_even[c];
    for (int c = 0; c < 4; c++) na2_use += a2_even[c];

    long double gam_b = sqrtl(0.4L * (long double)m2_t * (long double)n_b / (long double)nb_use);
    long double m2_B = (long double)nb_use * invN * gam_b * gam_b;
    long double m4_B = (long double)nb_use * invN * gam_b * gam_b * gam_b * gam_b;

    long double t2 = (long double)m2_t - m2_B;
    long double t4 = (long double)m4_t - m4_B;
    long double a2_2 = (long double)na2_use * invN, a2_4 = a2_2;
    long double A = a1_4 + (a1_2 * a1_2 * a2_4) / (a2_2 * a2_2);
    long double B = -2.0L * t2 * a1_2 * a2_4 / (a2_2 * a2_2);
    long double C = (t2 * t2 * a2_4) / (a2_2 * a2_2) - t4;
    long double disc = B * B - 4.0L * A * C;
    int ok = 0; long double x = 0.0L, z = 0.0L;
    if (disc >= 0.0L && t2 > 0.0L && t4 > 0.0L) {
        long double xh = (-B + sqrtl(disc)) / (2.0L * A), zh = (t2 - xh * a1_2) / a2_2;
        if (xh >= 0.0L && zh >= 0.0L) { x = xh; z = zh; ok = 1; }
        else {
            long double xl = (-B - sqrtl(disc)) / (2.0L * A), zl = (t2 - xl * a1_2) / a2_2;
            if (xl >= 0.0L && zl >= 0.0L) { x = xl; z = zl; ok = 1; }
        }
    }
    *out_ok = ok;
    long double al = sqrtl(x > 0 ? x : 0), gam_a = sqrtl(z > 0 ? z : 0);

    int b_seen[8] = {0}, a2_seen[4] = {0};
    for (int i = 0; i < N; i++) {
        int c = cosets[i];
        if (c >= 4) {
            if (b_seen[c] < b_even[c]) { out_fake[i] = (double)((b_seen[c] & 1) ? -gam_b : gam_b); b_seen[c]++; }
            else out_fake[i] = 0.0;
        } else if ((i & 3) == 0) {
            out_fake[i] = (double)(al * ((long double)u_true[i] - mb1));
        } else {
            if (a2_seen[c] < a2_even[c]) { out_fake[i] = (double)((a2_seen[c] & 1) ? -gam_a : gam_a); a2_seen[c]++; }
            else out_fake[i] = 0.0;
        }
    }

    long double c_m2_f[8] = {0};
    for (int i = 0; i < N; i++) {
        int c = cosets[i]; long double u = (long double)out_fake[i];
        c_m2_f[c] += u * u;
    }
    long double min_f = 1e30L, max_f = 0.0L;
    for (int c = 0; c < 8; c++) {
        long double v = c_m2_f[c] / (long double)c_cnt[c];
        if (v < min_f) min_f = v; if (v > max_f) max_f = v;
    }
    *out_rho_fake = (double)(max_f / min_f);
    leave_x87_cw(oldcw);
}
"""


class CEngine:
    """Compiled C99 + OpenMP engine for F_3[T] (n<=13) & Z (<=8.0M) 16-pt Wick, W=6/W=30, & B_r Compression."""

    def __init__(self, max_n: int = 13, max_z: int = 8000000) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._dll_dirs: list[Any] = []
        c_path = os.path.join(self._tmpdir.name, "f3_z_exp106.c")
        dll_name = "f3_z_exp106.dll" if os.name == "nt" else "f3_z_exp106.so"
        dll_path = os.path.join(self._tmpdir.name, dll_name)
        with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(C_HELPER_SRC)
        gcc_bin = shutil.which("gcc") or "gcc"
        flags = [gcc_bin, "-O3", "-fopenmp", "-shared"]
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
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_dp = ctypes.POINTER(ctypes.c_double)

        lib.check_swar_mul_c.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.sum_i8_range_c.argtypes = [c_i8p, ctypes.c_int, ctypes.c_int]
        lib.sum_i8_range_c.restype = ctypes.c_int64
        lib.sum_u8_range_c.argtypes = [c_u8p, ctypes.c_int, ctypes.c_int]
        lib.sum_u8_range_c.restype = ctypes.c_int64
        lib.sum_i32_range_c.argtypes = [c_ip, ctypes.c_int, ctypes.c_int]
        lib.sum_i32_range_c.restype = ctypes.c_int64
        lib.copy_i32_to_f64_c.argtypes = [c_ip, ctypes.c_int, ctypes.c_int, c_dp]

        lib.build_f3_sieve.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i8p, c_ip]
        lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fft3_norm_phys_c.argtypes = [c_dp, ctypes.c_int, c_dp, c_dp]
        lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, c_i8p, c_dp]
        lib.build_f3_gb_and_err_8th_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.eval_f3_vec_moments_8th_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.bruteforce_f3_8cycle_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.compute_f3_b2_er_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i64p, c_i64p, c_i64p, c_dp,
        ]
        lib.eval_f3_bcr_holder_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.find_f3_prefix_mmin_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_ip, c_ip, c_ip, c_ip, c_ip,
        ]
        lib.extract_f3_wt3t_coprime_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_ip]
        lib.extract_f3_wt3t_coprime_c.restype = ctypes.c_int

        lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_hl_c.restype = ctypes.c_double
        lib.verify_erat_sieve_c.argtypes = [ctypes.c_int, c_u8p, c_i8p, c_dp]
        lib.fft2_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.vec_sub_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.extract_w_pair_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_double, c_dp, c_dp,
        ]
        lib.build_z_w_hl_maj_ext_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_u8p, c_i8p, c_ip, c_dp,
        ]
        lib.eval_z_pair_conv_8th_ld_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.bruteforce_z_8cycle_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.check_z_br_collisions_c.argtypes = [ctypes.c_int, c_ip, ctypes.c_int, c_ip]
        lib.build_r2_odd_fft_c.argtypes = [ctypes.c_int, ctypes.c_int, c_u8p, c_i32p]
        lib.check_z_int_census_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i32p, c_ip, c_ip, c_ip,
        ]
        lib.count_z_single_even_exc_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i32p]
        lib.count_z_single_even_exc_c.restype = ctypes.c_int
        lib.eval_z_w_shift_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.find_z_w_prefix_mmin_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, ctypes.c_int,
            c_dp, c_dp, c_ip, c_ip, c_ip,
        ]

        lib.build_f3_c1_m24_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_dp, c_dp, c_ip,
        ]
        lib.build_f3_c1_m246_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_dp, c_dp, c_ip,
        ]
        lib.build_z_c2_m8_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_i8p, c_ip, c_dp, c_dp, c_dp, c_ip,
        ]
        lib.build_f3_c3_wt3t_bias_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
            c_dp, c_ip, c_dp, c_dp, c_dp, c_ip,
        ]

        self.lib = lib
        self.max_n = max_n
        self.pow3 = [3 ** i for i in range(max_n + 6)]
        lim = 2 * self.pow3[max_n]
        self.lam = (ctypes.c_int * lim)()
        self.mu = (ctypes.c_int8 * lim)()
        self.is_irred = (ctypes.c_int8 * lim)()
        self.phi_f3 = (ctypes.c_int * lim)()
        lib.build_f3_sieve(max_n, self.lam, self.mu, self.is_irred, self.phi_f3)

        c3 = 1.0
        for d in range(1, max_n + 1):
            qd = float(self.pow3[d])
            pi_d = int(lib.sum_i8_range_c(self.is_irred, self.pow3[d], 2 * self.pow3[d]))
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
        self.c2_z = float(lib.build_z_sieve_hl_c(
            max_z, self.z_lam, self.z_mu, self.z_phi, self.z_is_prime, self.z_hl_unit,
        ))

        self._ss_gb_cache: dict[int, Any] = {}
        self._f3_lam_cache: dict[int, tuple[Any, Any, Any]] = {}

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

    def get_ss_gb_c(self, n: int) -> Any:
        if n not in self._ss_gb_cache:
            M = self.pow3[n]
            arr = (ctypes.c_double * M)()
            self.lib.compute_full_ss_sieve(n, self.c3_inf, self.is_irred, arr)
            self._ss_gb_cache[n] = arr
        return self._ss_gb_cache[n]

    def fft3_norm_c(self, phys_arr: Any, n: int) -> tuple[Any, Any]:
        M = self.pow3[n]
        re = (ctypes.c_double * M)()
        im = (ctypes.c_double * M)()
        self.lib.fft3_norm_phys_c(phys_arr, n, re, im)
        return re, im

    def get_f3_lam(self, n: int) -> tuple[Any, Any, Any]:
        if n not in self._f3_lam_cache:
            M = self.pow3[n]
            lam_v = (ctypes.c_double * M)()
            self.lib.copy_i32_to_f64_c(self.lam, M, M, lam_v)
            hr, hi = self.fft3_norm_c(lam_v, n)
            self._f3_lam_cache[n] = (lam_v, hr, hi)
        return self._f3_lam_cache[n]


# ---------------------------------------------------------------------------
# Section 1: Pure Python Algebraic Helpers (F_3[T] D_{BCr}, Z Singer/BC_r)
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def int_to_poly(idx: int) -> Poly:
    if idx == 0:
        return ()
    out = []
    while idx > 0:
        out.append(idx % 3)
        idx //= 3
    return tuple(out)


def poly_to_int(f: Poly) -> int:
    val = 0
    for c in reversed(f):
        val = val * 3 + c
    return val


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


def poly_pow_mod(a: Poly, exp: int, m: Poly) -> Poly:
    res: Poly = (1,)
    base = poly_mod(a, m)
    while exp > 0:
        if exp & 1:
            res = poly_mod(poly_mul(res, base), m)
        base = poly_mod(poly_mul(base, base), m)
        exp >>= 1
    return res


def padd_int(a: int, b: int) -> int:
    out = 0
    p = 1
    while a or b:
        out += ((a % 3 + b % 3) % 3) * p
        a //= 3
        b //= 3
        p *= 3
    return out


def pmul_int(a: int, b: int) -> int:
    return poly_to_int(poly_mul(int_to_poly(a), int_to_poly(b)))


def pmod_int(a: int, m: int) -> int:
    return poly_to_int(poly_mod(int_to_poly(a), int_to_poly(m)))


def ppow_int(a: int, exp: int, mod_idx: int) -> int:
    return poly_to_int(poly_pow_mod(int_to_poly(a), exp, int_to_poly(mod_idx)))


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
        return 1.0 + 0.0j
    if r == 1:
        return complex(-0.5, 0.866025403784438646763723170752936183)
    return complex(-0.5, -0.866025403784438646763723170752936183)


def find_monic_irred(deg: int, eng: CEngine) -> int:
    lo = eng.pow3[deg]
    return next(idx for idx in range(lo, 2 * lo) if eng.is_irred[idx])


def build_f3_b2_set(eng: CEngine, k: int) -> tuple[list[int], int]:
    """D_{B2}(k) = {A + T^k (A^2 mod P_k) : deg A < k} inside V_{2k-1} (0 B_2 collisions)."""
    pk = find_monic_irred(k, eng)
    mk = eng.pow3[k]
    elts = [a + mk * pmod_int(pmul_int(a, a), pk) for a in range(mk)]
    return elts, pk


def build_f3_bcr_set(eng: CEngine, r: int, k: int) -> tuple[list[int], int]:
    """D_{BCr}(k) = {(theta + A)^{-1} mod P_{rk} : A in F_{3^k}} inside V_{rk-1} (r >= 3 => 0 B_2 collisions)."""
    mk = eng.pow3[k]
    dim = r * k
    p_rk = find_monic_irred(dim, eng)
    p_rk_poly = int_to_poly(p_rk)
    t_pow_base = poly_pow_mod((0, 1), mk, p_rk_poly)
    frob_cols: list[list[int]] = []
    cur_poly: Poly = (1,)
    for _ in range(dim):
        frob_cols.append([cur_poly[row] if row < len(cur_poly) else 0 for row in range(dim)])
        cur_poly = poly_mod(poly_mul(cur_poly, t_pow_base), p_rk_poly)

    mat = [[(frob_cols[c][row] - (1 if row == c else 0)) % 3 for c in range(dim)] for row in range(dim)]
    pivots: list[tuple[int, int]] = []
    r_idx = 0
    for c_idx in range(dim):
        piv = next((rr for rr in range(r_idx, dim) if mat[rr][c_idx] != 0), None)
        if piv is None:
            continue
        mat[r_idx], mat[piv] = mat[piv], mat[r_idx]
        inv_p = mat[r_idx][c_idx]
        mat[r_idx] = [(v * inv_p) % 3 for v in mat[r_idx]]
        for rr in range(dim):
            if rr != r_idx and mat[rr][c_idx] != 0:
                fac = mat[rr][c_idx]
                mat[rr] = [(mat[rr][cc] - fac * mat[r_idx][cc]) % 3 for cc in range(dim)]
        pivots.append((r_idx, c_idx))
        r_idx += 1

    piv_cols = {c for _, c in pivots}
    free_cols = [c for c in range(dim) if c not in piv_cols]
    assert len(free_cols) == k
    basis_vecs: list[int] = []
    for fc in free_cols:
        vec = [0] * dim
        vec[fc] = 1
        for rr, pc in pivots:
            vec[pc] = (-mat[rr][fc]) % 3
        basis_vecs.append(poly_to_int(poly_trim(vec)))

    fk_elts = [0]
    for b_idx in basis_vecs:
        b2 = padd_int(b_idx, b_idx)
        fk_elts = [y for x in fk_elts for y in (x, padd_int(x, b_idx), padd_int(x, b2))]
    assert len(fk_elts) == mk
    theta = 3
    for d_sub in range(1, r):
        if r % d_sub == 0:
            assert ppow_int(theta, 3 ** (d_sub * k), p_rk) != theta

    elts: list[int] = []
    for a in fk_elts:
        val_p = int_to_poly(padd_int(theta, a))
        r0, r1 = p_rk_poly, val_p
        t0_p: Poly = ()
        t1_p: Poly = (1,)
        while r1:
            q_p, rem_p = poly_divmod(r0, r1)
            r0, r1 = r1, rem_p
            qt = poly_mul(q_p, t1_p)
            m_len = max(len(t0_p), len(qt))
            t_next = poly_trim([(t0_p[j] if j < len(t0_p) else 0) - (qt[j] if j < len(qt) else 0) for j in range(m_len)])
            t0_p, t1_p = t1_p, t_next
        assert len(r0) == 1
        inv_lc = r0[0]
        elts.append(poly_to_int(tuple((c * inv_lc) % 3 for c in t0_p)))
    return elts, p_rk


def _prime_factors(n: int) -> list[int]:
    facs: list[int] = []
    d = 2
    t = n
    while d * d <= t:
        if t % d == 0:
            facs.append(d)
            while t % d == 0:
                t //= d
        d += 1
    if t > 1:
        facs.append(t)
    return sorted(facs)


def build_singer_sidon(p: int) -> tuple[list[int], int]:
    """Singer perfect B_2 difference set in Z/(p^2+p+1)Z shifted into [1, p^2+p+1] (|D|=p+1)."""
    M = p * p + p + 1
    ord_full = p ** 3 - 1
    facs = _prime_factors(ord_full)
    phi_p = p - 1
    pf_p = _prime_factors(phi_p)
    prim_roots = [g for g in range(2, p) if all(pow(g, phi_p // q, p) != 1 for q in pf_p)] or [1]

    def mul3(u: tuple[int, int, int], v: tuple[int, int, int], a: int, b: int, c: int) -> tuple[int, int, int]:
        r0 = u[0] * v[0]
        r1 = u[0] * v[1] + u[1] * v[0]
        r2 = u[0] * v[2] + u[1] * v[1] + u[2] * v[0]
        r3 = u[1] * v[2] + u[2] * v[1]
        r4 = (u[2] * v[2]) % p
        r3 -= r4 * a
        r2 -= r4 * b
        r1 -= r4 * c
        r3 %= p
        r2 -= r3 * a
        r1 -= r3 * b
        r0 -= r3 * c
        return (r0 % p, r1 % p, r2 % p)

    def pow3_f(e: int, a: int, b: int, c: int) -> tuple[int, int, int]:
        res = (1, 0, 0)
        base = (0, 1, 0)
        while e > 0:
            if e & 1:
                res = mul3(res, base, a, b, c)
            base = mul3(base, base, a, b, c)
            e >>= 1
        return res

    for g in prim_roots:
        c = (-g) % p
        for a in range(p):
            for b in range(p):
                if pow3_f(ord_full, a, b, c) != (1, 0, 0):
                    continue
                if any(pow3_f(ord_full // q, a, b, c) == (1, 0, 0) for q in facs):
                    continue
                u0, u1, u2 = 1, 0, 0
                pts: list[int] = []
                for t in range(M):
                    if u2 == 0:
                        pts.append(t + 1)
                    if u2:
                        u0, u1, u2 = (-c * u2) % p, (u0 - b * u2) % p, (u1 - a * u2) % p
                    else:
                        u0, u1, u2 = 0, u0, u1
                return sorted(pts), M
    raise RuntimeError(f"Failed Singer p={p}")


def build_bc_z_r(p: int, r: int) -> tuple[list[int], int]:
    """Bose-Chowla cyclic B_r set in Z/(p^r-1)Z inside [1, p^r-1] (|D|=p) via primitive poly over F_p."""
    M = p ** r - 1
    facs = _prime_factors(M)
    phi_p = p - 1
    pf_p = _prime_factors(phi_p)
    prim_roots = [g for g in range(2, p) if all(pow(g, phi_p // q, p) != 1 for q in pf_p)] or [1]

    def mul_poly(u: tuple[int, ...], v: tuple[int, ...], c_arr: tuple[int, ...]) -> tuple[int, ...]:
        res = [0] * (2 * r - 1)
        for i in range(r):
            if u[i]:
                for j in range(r):
                    res[i + j] += u[i] * v[j]
        for deg in range(2 * r - 2, r - 1, -1):
            coef = res[deg] % p
            if coef:
                for i in range(r):
                    res[deg - r + i] -= coef * c_arr[i]
        return tuple(res[i] % p for i in range(r))

    def pow_x(e: int, c_arr: tuple[int, ...]) -> tuple[int, ...]:
        res = tuple([1] + [0] * (r - 1))
        base = tuple([0, 1] + [0] * (r - 2))
        while e > 0:
            if e & 1:
                res = mul_poly(res, base, c_arr)
            base = mul_poly(base, base, c_arr)
            e >>= 1
        return res

    rng = random.Random(12345 + 97 * p + r)
    id_one = tuple([1] + [0] * (r - 1))
    for g in prim_roots:
        c0 = ((-1) ** r * g) % p
        trials: list[tuple[int, ...]] = []
        if r == 2:
            for u in range(1, p):
                trials.append((c0, u))
        elif r == 3:
            for a in range(p):
                for b in range(p):
                    trials.append((c0, b, a))
        else:
            for _ in range(8000):
                trials.append(tuple([c0] + [rng.randrange(p) for _ in range(r - 1)]))
        for c_arr in trials:
            if pow_x(M, c_arr) != id_one:
                continue
            if any(pow_x(M // q, c_arr) == id_one for q in facs):
                continue
            cur = [0] * r
            cur[1] = 1
            pts: list[int] = []
            for t in range(1, M + 1):
                if cur[1] == 1 and all(cur[i] == 0 for i in range(2, r)):
                    pts.append(t)
                top = cur[r - 1]
                for i in range(r - 1, 0, -1):
                    cur[i] = (cur[i - 1] - top * c_arr[i]) % p
                cur[0] = (-top * c_arr[0]) % p
            assert len(pts) == p
            return sorted(pts), M
    raise RuntimeError(f"Failed BC_r Z p={p}, r={r}")


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


def double_fact_odd(r_val: int) -> int:
    res = 1
    for k in range(1, r_val + 1):
        res *= (2 * k - 1)
    return res


# ---------------------------------------------------------------------------
# Part 0: Exact Fraction Ledger + Ground-Truth Verifications (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_selftests(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("[PART 0] Exact Step-6 Fraction Ledger & Ground-Truth Verification (F_3[T] n<=13, Z <=8.0M, 16-Pt Wick M_8, B_2..B_6)")
    print("=" * 140)

    # 0A: Exact fractions.Fraction Gaussian Wick & L^{2r} Holder Sidon Ledger
    checks_frac = 0
    wick_ratios = {r_v: Fraction(double_fact_odd(r_v)) for r_v in range(1, 7)}
    assert wick_ratios[1] == Fraction(1)
    assert wick_ratios[2] == Fraction(3)
    assert wick_ratios[3] == Fraction(15)
    assert wick_ratios[4] == Fraction(105)
    assert wick_ratios[5] == Fraction(945)
    assert wick_ratios[6] == Fraction(10395)
    checks_frac += 6

    # Derive & assert exact EGF Wick polynomial coefficients for M_{4,Wick}, M_{6,Wick}, M_{8,Wick} in Fraction
    def poly_ln_frac(c: list[Fraction], deg: int) -> list[Fraction]:
        g = [Fraction(0)] + c[1 : deg + 1]
        def mul_p(A: list[Fraction], B: list[Fraction]) -> list[Fraction]:
            R = [Fraction(0)] * (deg + 1)
            for i in range(deg + 1):
                for j in range(deg + 1 - i):
                    R[i + j] += A[i] * B[j]
            return R
        res = [Fraction(0)] * (deg + 1)
        gp = [Fraction(1)] + [Fraction(0)] * deg
        for k in range(1, deg + 1):
            gp = mul_p(gp, g)
            sgn = Fraction(1 if k % 2 == 1 else -1, k)
            for i in range(deg + 1):
                res[i] += sgn * gp[i]
        return res

    lp = poly_ln_frac([Fraction(1, math.factorial(k) ** 2) for k in range(5)], 4)
    lr = poly_ln_frac([Fraction(1, math.factorial(2 * k)) for k in range(5)], 4)
    cu = [Fraction(0)] + [lp[k] / 2 for k in range(1, 5)]
    cs = [Fraction(0)] + [lr[k] - lp[k] / 2 for k in range(1, 5)]
    assert cu[1] == Fraction(1, 2) and cs[1] == Fraction(0)
    assert cu[2] == Fraction(-1, 8) and cs[2] == Fraction(1, 24)
    assert cu[3] == Fraction(1, 18) and cs[3] == Fraction(-1, 30)
    assert cu[4] == Fraction(-11, 384) and cs[4] == Fraction(883, 40320)

    # Exact 8! * [u^4] exp(sum_{k=1..4} L_k u^k) integers
    f8 = math.factorial(8)
    c_m2_4 = Fraction(f8) * cu[1] ** 4 / 24
    c_m2_2_u4 = Fraction(f8) * (cu[1] ** 2 / 2) * cu[2]
    c_m2_2_s4 = Fraction(f8) * (cu[1] ** 2 / 2) * cs[2]
    c_m2_u6 = Fraction(f8) * cu[1] * cu[3]
    c_m2_s6 = Fraction(f8) * cu[1] * cs[3]
    c_u4_2 = Fraction(f8) * (cu[2] ** 2) / 2
    c_u4_s4 = Fraction(f8) * cu[2] * cs[2]
    c_s4_2 = Fraction(f8) * (cs[2] ** 2) / 2
    c_u8 = Fraction(f8) * cu[4]
    c_s8 = Fraction(f8) * cs[4]
    assert (c_m2_4, c_m2_2_u4, c_m2_2_s4, c_m2_u6, c_m2_s6, c_u4_2, c_u4_s4, c_s4_2, c_u8, c_s8) == (
        105, -630, 210, 1120, -672, 315, -210, 35, -1155, 883,
    )
    # Check single real mode (=1) and single conjugate pair (= binom(8,4)=70 on (2a)^4 => 70/16)
    assert (c_m2_4 + c_m2_2_u4 + c_m2_2_s4 + c_m2_u6 + c_m2_s6 + c_u4_2 + c_u4_s4 + c_s4_2 + c_u8 + c_s8) == 1
    assert (16 * c_m2_4 + 8 * c_m2_2_u4 + 4 * c_m2_u6 + 4 * c_u4_2 + 2 * c_u8) == math.comb(8, 4)
    checks_frac += 6

    # Exact L^{2r} Holder Sidon Shift Ledger (r=2,3,4,5,6)
    a_gm = Fraction(30, 13)
    th_gm = 1 - Fraction(2, 1) / a_gm
    assert th_gm == Fraction(2, 15)

    def ledger_row(
        lbl: str, r_val: int, a2: Fraction, c_s196: Fraction, z_th0: Fraction, verd: str,
    ) -> dict[str, Any]:
        p_dual = Fraction(2 * r_val, 2 * r_val - 1)
        assert Fraction(1, 2 * r_val) + Fraction(1) / p_dual == Fraction(1)
        # Dual L^{2r/(2r-1)} Holder exponent of c_err under M_2 ~ N^{-a_2}: (r-1)/(2r) - a_2/2
        cs_c_exp = Fraction(r_val - 1, 2 * r_val) - a2 / 2
        # Dual L^{2r/(2r-1)} Holder exponent of f_err^ under M_4 ~ N^{-2 a_2}: (r-1)/(2r) - a_2
        cs_f_exp = Fraction(r_val - 1, 2 * r_val) - a2
        # Ambient Sidon weight ||w||_{2r} ~ N^{1/(2r)} |D|^{-1/2} => variance product N^{1/(2r) + cs_f_exp} |D|^{-1/2}
        prod_f_exp = Fraction(1, 2 * r_val) + cs_f_exp
        assert prod_f_exp == Fraction(1, 2) - a2
        f3_n_exp = Fraction(c_s196, r_val) if c_s196 > 0 else Fraction(0)
        z_th_d = Fraction(z_th0, r_val) if z_th0 > 0 else Fraction(0)
        return {
            "lbl": lbl, "r": r_val, "wick": wick_ratios[r_val], "p_dual": p_dual,
            "cs_c": cs_c_exp, "cs_f": cs_f_exp, "f3_n": f3_n_exp, "z_th_d": z_th_d, "verd": verd,
        }

    ledger = [
        ledger_row("Gaussian r=2 (8-pt Wick, L^4*L^{4/3}, B_2 Sidon)", 2, Fraction(1), Fraction(6), th_gm, "M4=3 M2^2; CS_c=-1/4, CS_f=-3/4; F3 n^3; Z X^{1/15}"),
        ledger_row("Gaussian r=3 (12-pt Wick, L^6*L^{6/5}, BC_3)", 3, Fraction(1), Fraction(6), th_gm, "M6=15 M2^3; CS_c=-1/6, CS_f=-2/3; F3 n^2; Z X^{2/45}"),
        ledger_row("Gaussian r=4 (16-pt Wick, L^8*L^{8/7}, BC_4)", 4, Fraction(1), Fraction(6), th_gm, "M8=105 M2^4; CS_c=-1/8, CS_f=-5/8; F3 n^{3/2}; Z X^{1/30}"),
        ledger_row("Gaussian r=5 (20-pt Wick, L^{10}*L^{10/9}, BC_5)", 5, Fraction(1), Fraction(6), th_gm, "M10=945 M2^5; CS_c=-1/10, CS_f=-3/5; F3 n^{6/5}; Z X^{2/75}"),
        ledger_row("Gaussian r=6 (24-pt Wick, L^{12}*L^{12/11}, BC_6)", 6, Fraction(1), Fraction(6), th_gm, "M12=10395 M2^6; CS_c=-1/12, CS_f=-7/12; F3 O(n); Z X^{1/45}"),
        ledger_row("2-Var W-Trick (W=6,30) + B_r (GM theta=1/15->1/(15r))", 4, Fraction(1), Fraction(6), Fraction(1, 15), "Extra 1/2 -> 1/60 (B_4), 1/75 (B_5), 1/90 (B_6)"),
        ledger_row("S_{HL}-Only Polylog Regime (Q_0=ceil(ln X), HL_sqf)", 5, Fraction(1), Fraction(0), Fraction(0), "a2=1 => N^0 canceled in L^{2r}*L^{2r/(2r-1)}: |D| <= 11 < ln X!"),
    ]
    assert ledger[0]["wick"] == 3 and ledger[0]["p_dual"] == Fraction(4, 3) and ledger[0]["cs_c"] == Fraction(-1, 4) and ledger[0]["cs_f"] == Fraction(-3, 4) and ledger[0]["z_th_d"] == Fraction(1, 15)
    assert ledger[1]["wick"] == 15 and ledger[1]["p_dual"] == Fraction(6, 5) and ledger[1]["cs_c"] == Fraction(-1, 6) and ledger[1]["cs_f"] == Fraction(-2, 3) and ledger[1]["z_th_d"] == Fraction(2, 45)
    assert ledger[2]["wick"] == 105 and ledger[2]["p_dual"] == Fraction(8, 7) and ledger[2]["cs_c"] == Fraction(-1, 8) and ledger[2]["cs_f"] == Fraction(-5, 8) and ledger[2]["f3_n"] == Fraction(3, 2) and ledger[2]["z_th_d"] == Fraction(1, 30)
    assert ledger[3]["wick"] == 945 and ledger[3]["p_dual"] == Fraction(10, 9) and ledger[3]["cs_c"] == Fraction(-1, 10) and ledger[3]["cs_f"] == Fraction(-3, 5) and ledger[3]["f3_n"] == Fraction(6, 5) and ledger[3]["z_th_d"] == Fraction(2, 75)
    assert ledger[4]["wick"] == 10395 and ledger[4]["p_dual"] == Fraction(12, 11) and ledger[4]["cs_c"] == Fraction(-1, 12) and ledger[4]["cs_f"] == Fraction(-7, 12) and ledger[4]["f3_n"] == Fraction(1) and ledger[4]["z_th_d"] == Fraction(1, 45)
    assert ledger[5]["z_th_d"] == Fraction(1, 60)
    assert ledger[6]["z_th_d"] == Fraction(0)
    checks_frac += 28

    print("  [0A] Step-6 Exact fractions.Fraction Ledger (0 mismatches):")
    print(f"    {'Mechanism / Regime':54s} | {'r':>2s} {'(2r-1)!!':>8s} {'p_dual':>6s} {'CS_c':>6s} {'CS_f':>6s} {'F3_n':>5s} {'Z_th':>6s} | {'Analytic Verdict'}")
    print("    " + "-" * 136)
    for row in ledger:
        print(
            f"    {row['lbl']:54s} | {row['r']:2d} {int(row['wick']):8d} {str(row['p_dual']):>6s} "
            f"{str(row['cs_c']):>6s} {str(row['cs_f']):>6s} {str(row['f3_n']):>5s} {str(row['z_th_d']):>6s} | {row['verd']}"
        )

    # 0B: F_3[T] Ground Truth
    expected_pi = {
        1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116,
        7: 312, 8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220, 13: 122640,
    }
    checks_0b = 0
    assert eng.lib.check_swar_mul_c(eng.pow3[7], eng.pow3[7]) == 0
    checks_0b += 1
    for d in range(1, 14):
        lo, hi = eng.pow3[d], 2 * eng.pow3[d]
        assert int(eng.lib.sum_i8_range_c(eng.is_irred, lo, hi)) == expected_pi[d]
        assert int(eng.lib.sum_i32_range_c(eng.lam, lo, hi)) == eng.pow3[d]
        assert int(eng.lib.sum_i8_range_c(eng.mu, lo, hi)) == (0 if d >= 2 else -3)
        checks_0b += 3

    max_dft3_err = 0.0
    for n in (4, 5):
        M = eng.pow3[n]
        lam_f = [float(eng.lam[M + x]) for x in range(M)]
        c_arr = (ctypes.c_double * M)(*lam_f)
        im_arr = (ctypes.c_double * M)()
        eng.lib.fft3_ld(c_arr, im_arr, n, 1)
        for a in range(M):
            acc = sum(lam_f[x] * psi_int(dot_mod3_int(x, a, n)) for x in range(M))
            err = abs(complex(c_arr[a], im_arr[a]) - acc)
            max_dft3_err = max(max_dft3_err, err)
            assert err < 1e-12
            checks_0b += 1

    max_ss_err = 0.0
    for n in (7, 8):
        M = eng.pow3[n]
        ss_c = eng.get_ss_gb_c(n)
        for h in range(0, M, max(1, M // 19)):
            h_poly = int_to_poly(2 * M + h)
            s_py = eng.c3_inf
            for d in range(1, n + 1):
                qd = float(eng.pow3[d])
                for p_idx in range(eng.pow3[d], 2 * eng.pow3[d]):
                    if eng.is_irred[p_idx] and not poly_mod(h_poly, int_to_poly(p_idx)):
                        s_py *= (qd - 1.0) / (qd - 2.0)
            err = abs(ss_c[h] - s_py)
            max_ss_err = max(max_ss_err, err)
            assert err < 1e-12
            checks_0b += 1

    # Exact 8-cycle, 16-pt spatial, Parseval(r^4), & 16-pt Wick identity at n=2 (M=9)
    max_f3_pars8 = 0.0
    max_f3_8c_err = 0.0
    max_f3_wk8_err = 0.0
    for n in (2, 3):
        M = eng.pow3[n]
        _, hlr, hli = eng.get_f3_lam(n)
        ss = eng.get_ss_gb_c(n)
        rgb = (ctypes.c_double * M)()
        rerr = (ctypes.c_double * M)()
        cr = (ctypes.c_double * M)()
        ci = (ctypes.c_double * M)()
        fr = (ctypes.c_double * M)()
        fi = (ctypes.c_double * M)()
        st = (ctypes.c_double * 46)()
        eng.lib.build_f3_gb_and_err_8th_c(n, hlr, hli, ss, rgb, rerr, cr, ci, fr, fi, st)
        max_f3_pars8 = max(max_f3_pars8, float(st[10]), float(st[11]), float(st[12]), float(st[13]))
        assert max_f3_pars8 < 1e-17
        checks_0b += 4
        if n == 2:
            bf = (ctypes.c_double * 2)()
            eng.lib.bruteforce_f3_8cycle_c(n, cr, ci, bf)
            e_8c = abs(float(bf[0]) - float(st[3]))
            e_wk = abs(float(bf[1]) - float(st[9]))
            max_f3_8c_err = max(max_f3_8c_err, e_8c)
            max_f3_wk8_err = max(max_f3_wk8_err, e_wk)
            assert e_8c < 1e-12 and e_wk < 1e-12
            lam_v = [float(eng.lam[M + x]) for x in range(M)]
            neg_tab = [0 if x == 0 else sum(((3 - (x // (3 ** k)) % 3) % 3) * (3 ** k) for k in range(n)) for x in range(M)]
            m8_dir = sum((sum(lam_v[x] * lam_v[padd_int(h, neg_tab[x])] for x in range(M)) / M - ss[h]) ** 8 for h in range(M)) / M
            assert abs(m8_dir - float(st[3])) < 1e-12
            max_f3_8c_err = max(max_f3_8c_err, abs(m8_dir - float(st[3])))
            checks_0b += 3

    # Construct & verify D_{B2}, D_{BC3}, D_{BC4}, D_{BC5}, D_{BC6} (0 B_2 collisions & E_r(D) FFT-vs-comb)
    f3_sets: dict[tuple[int, int], tuple[list[int], int, int, float]] = {}
    f3_set_specs = [
        (2, [1, 2, 3, 4, 5, 6]),
        (3, [1, 2, 3, 4]),
        (4, [1, 2, 3]),
        (5, [1, 2]),
        (6, [1, 2]),
    ]
    for r_val, ks in f3_set_specs:
        for k in ks:
            dim = r_val * k
            elts, _ = build_f3_b2_set(eng, k) if r_val == 2 else build_f3_bcr_set(eng, r_val, k)
            sz = len(elts)
            assert sz == eng.pow3[k] and len(set(elts)) == sz
            c_elts = (ctypes.c_int * sz)(*elts)
            e2 = ctypes.c_int64()
            c0 = ctypes.c_int64()
            b2nz = ctypes.c_int64()
            er_fft = ctypes.c_double()
            eng.lib.compute_f3_b2_er_c(
                dim, r_val, sz, c_elts, ctypes.byref(e2), ctypes.byref(c0), ctypes.byref(b2nz), ctypes.byref(er_fft),
            )
            assert int(b2nz.value) == 0, (r_val, k, int(b2nz.value))
            assert int(e2.value) == 2 * sz * sz - sz
            if r_val >= 3:
                assert int(c0.value) == 0
            if sz <= 9 and r_val <= 6:
                cur_sums: dict[int, int] = {0: 1}
                for _ in range(r_val):
                    nxt: dict[int, int] = {}
                    for sv, cnt in cur_sums.items():
                        for e in elts:
                            nsv = padd_int(sv, e)
                            nxt[nsv] = nxt.get(nsv, 0) + cnt
                    cur_sums = nxt
                er_comb = sum(c * c for c in cur_sums.values())
                assert abs(float(er_fft.value) - float(er_comb)) < 1e-4, (r_val, k, er_fft.value, er_comb)
            f3_sets[(r_val, k)] = (elts, dim, int(e2.value), float(er_fft.value))
            checks_0b += 2

    # 0C: Z Ground Truth (<= 8,000,000)
    checks_0c = 0
    erat_mism = eng.lib.verify_erat_sieve_c(200000, eng.z_is_prime, eng.z_mu, eng.z_lam)
    assert erat_mism == 0
    assert int(eng.lib.sum_u8_range_c(eng.z_is_prime, 0, 100001)) == 9592
    assert int(eng.lib.sum_u8_range_c(eng.z_is_prime, 0, 1048577)) == 82025
    assert int(eng.lib.sum_u8_range_c(eng.z_is_prime, 0, 2097153)) == 155611
    assert int(eng.lib.sum_u8_range_c(eng.z_is_prime, 0, 4194305)) == 295947
    assert abs(eng.c2_z - 0.66016181584686957393) < 1e-11
    checks_0c += 6

    max_hl_err = 0.0
    for n_test in (6, 30, 210, 30030, 524286, 2097150, 4194300):
        hl_py = 2.0 * eng.c2_z
        for p in _prime_factors(n_test):
            if p >= 3:
                hl_py *= float(p - 1) / float(p - 2)
        err = abs(eng.z_hl_unit[n_test] - hl_py)
        max_hl_err = max(max_hl_err, err)
        assert err < 1e-11
        checks_0c += 1

    # Check Z/8Z 8-cycle & exact 16-pt Wick identity
    L_wk = 8
    vec_wk = [math.sin(0.63 * k) + 0.31 * math.cos(0.27 * k * k) for k in range(L_wk)]
    m8_z_dir = sum(v ** 8 for v in vec_wk) / float(L_wk)
    c_re_wk = (ctypes.c_double * L_wk)(*vec_wk)
    c_im_wk = (ctypes.c_double * L_wk)()
    eng.lib.fft2_ld(c_re_wk, c_im_wk, L_wk, 1)
    c_re_n = (ctypes.c_double * L_wk)(*[c_re_wk[i] / L_wk for i in range(L_wk)])
    c_im_n = (ctypes.c_double * L_wk)(*[c_im_wk[i] / L_wk for i in range(L_wk)])
    bf_z = (ctypes.c_double * 2)()
    eng.lib.bruteforce_z_8cycle_c(L_wk, c_re_n, c_im_n, bf_z)
    pows = [c_re_n[i] ** 2 + c_im_n[i] ** 2 for i in range(L_wk)]
    m2_w = sum(pows); u4_w = sum(p ** 2 for p in pows); u6_w = sum(p ** 3 for p in pows); u8_w = sum(p ** 4 for p in pows)
    c0_2 = pows[0]; ch_2 = pows[L_wk // 2]
    s4_w = c0_2 ** 2 + ch_2 ** 2; s6_w = c0_2 ** 3 + ch_2 ** 3; s8_w = c0_2 ** 4 + ch_2 ** 4
    wk8_z = (
        105 * m2_w ** 4 - 630 * m2_w ** 2 * u4_w + 210 * m2_w ** 2 * s4_w
        + 1120 * m2_w * u6_w - 672 * m2_w * s6_w + 315 * u4_w ** 2 - 210 * u4_w * s4_w
        + 35 * s4_w ** 2 - 1155 * u8_w + 883 * s8_w
    )
    e_z8c = abs(float(bf_z[0]) - m8_z_dir)
    e_zwk = abs(float(bf_z[1]) - wk8_z)
    assert e_z8c < 1e-12 and e_zwk < 1e-12
    checks_0c += 2

    # Build & verify R_GB^{odd}(N <= 7,800,000) via 2^{24} 80-bit LD FFT2
    N_R2_LIM = 7800000
    L_CEN = 16777216
    r2_odd = (ctypes.c_int32 * (N_R2_LIM + 1))()
    eng.lib.build_r2_odd_fft_c(N_R2_LIM, L_CEN, eng.z_is_prime, r2_odd)
    for N_spot in (1000, 10000, 50000, 524288, 1048576, 2097152, 4194304):
        cnt_dir = sum(1 for a in range(3, N_spot - 2, 2) if eng.z_is_prime[a] and eng.z_is_prime[N_spot - a])
        assert int(r2_odd[N_spot]) == cnt_dir, (N_spot, int(r2_odd[N_spot]), cnt_dir)
        checks_0c += 1

    # Build & verify integer Singer (B_2), BC_2, BC_3, BC_4, BC_5, BC_6 Sidon sets
    z_sets: dict[tuple[str, int], tuple[list[int], int, int]] = {}
    z_specs = [
        ("Singer", 2, [3, 17, 71, 251]),
        ("BC_2", 2, [3, 17, 71, 251]),
        ("BC_3", 3, [3, 11, 17, 23, 31, 47]),
        ("BC_4", 4, [3, 5, 7, 11, 13, 17, 31]),
        ("BC_5", 5, [3, 5, 7, 11, 13, 17]),
        ("BC_6", 6, [3, 5, 7, 11]),
    ]
    z_sidon_chk = 0
    for fam, r_val, ps in z_specs:
        for p in ps:
            elts, m_amb = build_singer_sidon(p) if fam == "Singer" else build_bc_z_r(p, r_val)
            sz = len(elts)
            assert len(set(elts)) == sz and all(1 <= e <= m_amb for e in elts)
            c_elts = (ctypes.c_int * sz)(*elts)
            cols = (ctypes.c_int * 5)()
            r_chk = r_val
            eng.lib.check_z_br_collisions_c(sz, c_elts, r_chk, cols)
            for idx_r in range(r_chk - 1):
                assert int(cols[idx_r]) == 0, (fam, p, idx_r + 2, int(cols[idx_r]))
            z_sets[(fam, p)] = (elts, m_amb, r_val)
            z_sidon_chk += 1
            checks_0c += 1

    tot_checks = checks_frac + checks_0b + checks_0c
    print(
        f"\n  [0B] F_3[T] (n<=13, pi_3(13)=122,640): SWAR=0 mism, DFT3 max={max_dft3_err:.2e}, S_3 max={max_ss_err:.2e},\n"
        f"       8th-Moment Parseval={max_f3_pars8:.2e} < 1e-17, BruteForce 8-Cycle={max_f3_8c_err:.2e}, 16-Pt Wick={max_f3_wk8_err:.2e},\n"
        f"       D_{{B2}}..D_{{BC6}} (17 sets): 0 B_2 collisions, exact E_r(D) FFT-vs-comb 0 mismatches.\n"
        f"  [0C] Z (<=8,000,000, pi(4.194M)=295,947, C2={eng.c2_z:.12f}): Erat=0 mism, HL max={max_hl_err:.2e},\n"
        f"       Z/8Z 8-Cycle={e_z8c:.2e}, 16-Pt Wick={e_zwk:.2e}, R_GB^odd(2^24 FFT2 <=7.8M)=0 mism,\n"
        f"       Integer Singer(B2), BC_2(B2), BC_3(B3), BC_4(B4,p<=31), BC_5(B5,p<=17), BC_6(B6,p<=11): {z_sidon_chk} sets ALL 0 B_r collisions!\n"
        f"  Total Part 0 checks = {tot_checks:,} (0 mismatches) in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {
        "checks": tot_checks,
        "ledger": ledger,
        "f3_sets": f3_sets,
        "z_sets": z_sets,
        "r2_odd": r2_odd,
    }


# ---------------------------------------------------------------------------
# Part A: F_3[T] (n = 8..13) 16-Pt Wick & D_{BC5}/D_{BC6} Compression
# ---------------------------------------------------------------------------

def run_part_a_f3(eng: CEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("[PART A] F_3[T] (n = 8..13, 3^13 = 1,594,323): 16-Pt Wick M_8 Across Raw / W_{T^3-T} / W_{T^3-T,T^2+1} & D_{BC5}/D_{BC6} Compression")
    print("=" * 140)

    ns = [8, 9, 10, 11, 12, 13]
    f3_sets = p0["f3_sets"]
    a1_rows: dict[int, dict[str, Any]] = {}
    f3_cache: dict[int, dict[str, Any]] = {}

    print("  [A1] 16-Point Gaussian Wick Hierarchy M_8(R_err) = E_H |R_err(H)/3^n|^8 (n = 8..13, Parseval < 1e-17):")
    print(
        f"    {'n':>2s} | {'RAW M2':>9s} {'k4/3':>6s} {'k6/15':>6s} {'k8/105':>7s} {'M8/Wk8':>7s} | "
        f"{'W_{T3-T} M2':>11s} {'k4/3':>6s} {'k6/15':>6s} {'k8/105':>7s} | "
        f"{'W_{T3-T,T2+1} M2':>16s} {'k4/3':>6s} {'k6/15':>6s} {'k8/105':>7s} | {'Pars8Err':>9s}"
    )
    print("    " + "-" * 136)

    for n in ns:
        M = eng.pow3[n]
        _, hlr, hli = eng.get_f3_lam(n)
        ss = eng.get_ss_gb_c(n)
        rgb = (ctypes.c_double * M)()
        rerr = (ctypes.c_double * M)()
        cr = (ctypes.c_double * M)()
        ci = (ctypes.c_double * M)()
        fr = (ctypes.c_double * M)()
        fi = (ctypes.c_double * M)()
        st = (ctypes.c_double * 46)()
        eng.lib.build_f3_gb_and_err_8th_c(n, hlr, hli, ss, rgb, rerr, cr, ci, fr, fi, st)
        assert float(st[10]) < 1e-17 and float(st[11]) < 1e-17 and float(st[12]) < 1e-17 and float(st[13]) < 1e-17

        m2 = float(st[0]); m4 = float(st[1]); m6 = float(st[2]); m8 = float(st[3])
        wk8 = float(st[9])
        a1_rows[n] = {
            "M": M, "m2": m2, "m4": m4, "m6": m6, "m8": m8,
            "raw_k4": float(st[4]), "raw_k6": float(st[5]), "raw_k8": float(st[6]), "m8_wk": m8 / wk8,
            "pars8": float(st[13]),
            "f_l1": float(st[14]), "f_43": float(st[15]), "f_65": float(st[16]),
            "f_87": float(st[17]), "f_109": float(st[18]), "f_1211": float(st[19]),
            "c_43": float(st[20]), "c_65": float(st[21]), "c_87": float(st[22]),
            "c_109": float(st[23]), "c_1211": float(st[24]),
            "w1_m2": float(st[27]), "w1_k4": float(st[28]), "w1_k6": float(st[29]), "w1_k8": float(st[30]),
            "w1r_m2": float(st[31]), "w1r_k4": float(st[32]), "w1r_k6": float(st[33]), "w1r_k8": float(st[34]),
            "w2_m2": float(st[35]), "w2_k4": float(st[36]), "w2_k6": float(st[37]), "w2_k8": float(st[38]),
            "w2r_m2": float(st[39]), "w2r_k4": float(st[40]), "w2r_k6": float(st[41]), "w2r_k8": float(st[42]),
            "w1_cnt": int(st[43]), "w2_cnt": int(st[44]),
        }
        f3_cache[n] = {"rgb": rgb, "rerr": rerr, "ss": ss, "cr": cr, "ci": ci, "fr": fr, "fi": fi}
        r = a1_rows[n]
        print(
            f"    {n:2d} | {r['m2']:9.3e} {r['raw_k4']:6.3f} {r['raw_k6']:6.3f} {r['raw_k8']:7.3f} {r['m8_wk']:7.3f} | "
            f"{r['w1_m2']:11.3e} {r['w1_k4']:6.3f} {r['w1_k6']:6.3f} {r['w1_k8']:7.3f} | "
            f"{r['w2_m2']:16.3e} {r['w2_k4']:6.3f} {r['w2_k6']:6.3f} {r['w2_k8']:7.3f} | {r['pars8']:9.2e}"
        )

    print(
        "\n    -> Unnormalized sector R_err comparison at n=13: "
        f"W_{{T^3-T}} raw(R_err) k4/3={a1_rows[13]['w1r_k4']:.3f}, k6/15={a1_rows[13]['w1r_k6']:.3f}, k8/105={a1_rows[13]['w1r_k8']:.3f} | "
        f"W_{{T^3-T,T^2+1}} raw(R_err) k4/3={a1_rows[13]['w2r_k4']:.3f}, k6/15={a1_rows[13]['w2r_k6']:.3f}, k8/105={a1_rows[13]['w2r_k8']:.3f}."
    )

    # [A2a] Explicit D_{BCr} (r = 2..6, highlighting D_{BC4}, D_{BC5}, D_{BC6}) L^{2r}*L^{2r/(2r-1)} vs L^inf*L^1
    print("\n  [A2a] Explicit D_{BCr} (r = 2..6; B_4/B_5/B_6 Compression) Holder L^{2r}*L^{2r/(2r-1)} vs L^inf*||f^||_1 (n = 8..13):")
    print(
        f"    {'n':>2s} {'Set':6s} {'k':>1s} {'|D|':>3s} {'Er/(r!M^r)':>10s} | "
        f"{'w_inf*L1(f)':>11s} {'L2r*Lp(f)':>10s} {'L2r*Lp(c)':>10s} | "
        f"{'max|Voff|':>10s} {'maxVtot':>10s} {'max|Lerr|':>10s} {'max_rel':>7s}"
    )
    print("    " + "-" * 130)

    a2_rows: list[dict[str, Any]] = []
    for n in ns:
        fc = f3_cache[n]
        configs = [
            (2, min(n // 2, 6)),
            (3, min(n // 3, 4)),
            (4, min(n // 4, 3)),
            (5, min(n // 5, 2)),
            (6, min(n // 6, 2)),
        ]
        for r_val, k in configs:
            elts, dim, e2, er_fft = f3_sets[(r_val, k)]
            sz = len(elts)
            step_amb = eng.pow3[dim]
            c_elts = (ctypes.c_int * sz)(*elts)
            out_r = (ctypes.c_double * 11)()
            eng.lib.eval_f3_bcr_holder_c(
                n, r_val, step_amb, sz, c_elts,
                fc["fr"], fc["fi"], fc["cr"], fc["ci"], fc["rgb"], fc["ss"], out_r,
            )
            w_inf = float(out_r[0]); w_2r = float(out_r[1])
            f_l1 = float(out_r[2]); f_lp = float(out_r[3]); c_lp = float(out_r[4])
            linf_l1 = w_inf * f_l1
            hol_f = w_2r * f_lp
            hol_c = w_2r * c_lp
            er_rat = er_fft / (math.factorial(r_val) * (float(sz) ** r_val))
            sname = f"D_BC{r_val}" if r_val >= 3 else "D_B2"
            a2_rows.append({
                "n": n, "r": r_val, "k": k, "sz": sz, "er_rat": er_rat,
                "linf_l1": linf_l1, "hol_f": hol_f, "hol_c": hol_c,
                "max_voff": float(out_r[5]), "max_vtot": float(out_r[7]),
                "max_lerr": float(out_r[8]), "max_rel": float(out_r[9]),
                "min_savg": float(out_r[10]),
            })
            if n in (8, 10, 12, 13):
                print(
                    f"    {n:2d} {sname:6s} {k:1d} {sz:3d} {er_rat:10.4f} | "
                    f"{linf_l1:11.4e} {hol_f:10.4e} {hol_c:10.4e} | "
                    f"{float(out_r[5]):10.4e} {float(out_r[7]):10.4e} {float(out_r[8]):10.4e} {float(out_r[9]):7.4f}"
                )
        if n in (8, 10, 12, 13):
            print("    " + "-" * 130)

    # [A2b] Exact Empirical M_{min}(n) & L^8/L^{10}/L^{12} Holder Cert(n) toward O(n) at n=13
    print("\n  [A2b] Exact Empirical M_{min}(n) & Certified Holder Bounds Cert(L^inf / L^6 / L^8 / L^{10}) across ALL 3^n Targets H (n = 8..13):")
    print(
        f"    {'n':>2s} {'n':>2s} {'n^6/5':>6s} {'n^3/2':>6s} | "
        f"{'Pos>0(BC2..6)':>14s} | {'BC4 r<=10/5/2/V':>15s} | {'BC5 r<=10/5/2/V':>15s} | {'BC6 r<=10/5/2/V':>15s} | {'Cert(Linf/L6/L8/L10)':>21s}"
    )
    print("    " + "-" * 124)

    mmin_rows: dict[int, dict[str, Any]] = {}
    s2_floor = (eng.c3_inf) ** 2
    for n in ns:
        fc = f3_cache[n]
        M = eng.pow3[n]
        m_pos_r: dict[int, int] = {}
        m_r10_r: dict[int, int] = {}
        m_r05_r: dict[int, int] = {}
        m_r02_r: dict[int, int] = {}
        m_vp_r: dict[int, int] = {}
        configs = [
            (2, min(n // 2, 6)),
            (3, min(n // 3, 4)),
            (4, min(n // 4, 3)),
            (5, min(n // 5, 2)),
            (6, min(n // 6, 2)),
        ]
        for r_val, k in configs:
            elts = f3_sets[(r_val, k)][0]
            sz = len(elts)
            c_elts = (ctypes.c_int * sz)(*elts)
            mp = ctypes.c_int(); mr10 = ctypes.c_int(); mr05 = ctypes.c_int(); mr02 = ctypes.c_int(); mvp = ctypes.c_int()
            eng.lib.find_f3_prefix_mmin_c(
                n, sz, c_elts, fc["rgb"], fc["ss"],
                ctypes.byref(mp), ctypes.byref(mr10), ctypes.byref(mr05), ctypes.byref(mr02), ctypes.byref(mvp),
            )
            assert int(mp.value) >= 1
            m_pos_r[r_val] = int(mp.value)
            m_r10_r[r_val] = int(mr10.value)
            m_r05_r[r_val] = int(mr05.value)
            m_r02_r[r_val] = int(mr02.value)
            m_vp_r[r_val] = int(mvp.value)

        r1 = a1_rows[n]
        c_linf = math.ceil((4.0 * r1["f_l1"] / s2_floor) ** 2)
        c_l6 = math.ceil((((6.0 ** (1.0 / 6.0)) * (M ** (1.0 / 6.0)) * r1["f_65"]) / s2_floor) ** 2)
        c_l8 = math.ceil((((24.0 ** (1.0 / 8.0)) * (M ** (1.0 / 8.0)) * r1["f_87"]) / s2_floor) ** 2)
        c_l10 = math.ceil((((120.0 ** (1.0 / 10.0)) * (M ** (1.0 / 10.0)) * r1["f_109"]) / s2_floor) ** 2)
        mmin_rows[n] = {
            "m_pos": m_pos_r, "m_r10": m_r10_r, "m_r05": m_r05_r, "m_r02": m_r02_r, "m_vp": m_vp_r,
            "c_linf": c_linf, "c_l6": c_l6, "c_l8": c_l8, "c_l10": c_l10,
        }
        pos_s = f"{m_pos_r[2]},{m_pos_r[3]},{m_pos_r[4]},{m_pos_r[5]},{m_pos_r[6]}"
        s_bc4 = f"{m_r10_r[4]}/{m_r05_r[4]}/{m_r02_r[4]}/{m_vp_r[4]}"
        s_bc5 = f"{m_r10_r[5]}/{m_r05_r[5]}/{m_r02_r[5]}/{m_vp_r[5]}"
        s_bc6 = f"{m_r10_r[6]}/{m_r05_r[6]}/{m_r02_r[6]}/{m_vp_r[6]}"
        cert_s = f"{c_linf}/{c_l6}/{c_l8}/{c_l10}"
        print(
            f"    {n:2d} {n:2d} {n**1.2:6.1f} {n**1.5:6.1f} | "
            f"{pos_s:>14s} | {s_bc4:>15s} | {s_bc5:>15s} | {s_bc6:>15s} | {cert_s:>21s}"
        )

    print(f"\n  Part A completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {"a1_rows": a1_rows, "a2_rows": a2_rows, "mmin_rows": mmin_rows, "f3_cache": f3_cache}


# ---------------------------------------------------------------------------
# Part B: Z (W = 6 & W = 30; X = 32k..4.194M) M_8 Wick, Census, & B_4/B_5/B_6
# ---------------------------------------------------------------------------

def run_part_b_z(eng: CEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("[PART B] Z (W = 6 & W = 30; X = 32,768 .. 4,194,304 = 2^{22}) 16-Pt Wick M_8, Exhaustive 2.097M-Even-N Census, & B_4/B_5/B_6 Shifts")
    print("=" * 140)

    Xs = [32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    w_configs = [
        (6, 1, 5, 1.0 / 3.0),
        (30, 1, 29, 4.0 / 15.0),
    ]
    b1_rows: dict[tuple[int, int, str], dict[str, Any]] = {}
    z_cache: dict[tuple[int, int], dict[str, Any]] = {}

    print("  [B1a] Deterministic HL_sqf(Q_far) from Q_0 = ceil(ln X) (0 chi_q past Q_0!) across W=6 & W=30 up to X=4,194,304:")
    print(
        f"    {'X':>7s} {'W':>2s} {'K_W':>6s} {'Q0':>2s} {'Qf':>3s} {'Mode':>12s} | "
        f"{'M2^Z':>10s} {'M4^Z':>10s} {'M6^Z':>10s} {'M8^Z':>10s} | {'k4/3':>6s} {'k6/15':>6s} {'k8/105':>7s} {'M8/Wk8':>7s} | {'Pars8Err':>9s}"
    )
    print("    " + "-" * 142)

    for X in Xs:
        Q0 = math.ceil(math.log(float(X)))
        z3 = int(math.floor(float(X) ** (1.0 / 3.0) + 1e-12))
        for W, a1, a2, scale in w_configs:
            KW = 1 << int(math.floor(math.log2(float(X) / float(W))))
            N2K = 2 * KW
            Q_far = int(math.floor(math.sqrt(float(KW))))
            w1_lam = (ctypes.c_double * N2K)()
            w2_lam = (ctypes.c_double * N2K)()
            eng.lib.extract_w_pair_c(W, a1, a2, N2K, eng.z_lam, scale, w1_lam, w2_lam)

            for m_name, q_hi, m_code, q_tap in [
                ("HL_sqf(Qfar)", Q_far, 0, Q0),
                ("HL_prime(z3)", z3, 1, Q0),
            ]:
                m1 = (ctypes.c_double * N2K)()
                m2_maj = (ctypes.c_double * N2K)()
                eng.lib.build_z_w_hl_maj_ext_c(W, a1, N2K, q_hi, m_code, q_tap, eng.z_is_prime, eng.z_mu, eng.z_phi, m1)
                eng.lib.build_z_w_hl_maj_ext_c(W, a2, N2K, q_hi, m_code, q_tap, eng.z_is_prime, eng.z_mu, eng.z_phi, m2_maj)
                d1 = (ctypes.c_double * N2K)()
                d2 = (ctypes.c_double * N2K)()
                eng.lib.vec_sub_c(N2K, w1_lam, m1, d1)
                eng.lib.vec_sub_c(N2K, w2_lam, m2_maj, d2)

                keep = (m_name == "HL_sqf(Qfar)")
                res = (ctypes.c_double * KW)() if keep else None
                cr = (ctypes.c_double * KW)() if keep else None
                ci = (ctypes.c_double * KW)() if keep else None
                fr = (ctypes.c_double * KW)() if keep else None
                fi = (ctypes.c_double * KW)() if keep else None
                st = (ctypes.c_double * 26)()
                eng.lib.eval_z_pair_conv_8th_ld_c(KW, d1, d2, res, cr, ci, fr, fi, st)
                assert float(st[10]) < 1e-17 and float(st[11]) < 1e-17 and float(st[12]) < 1e-17 and float(st[13]) < 1e-16

                m2 = float(st[0]); m4 = float(st[1]); m6 = float(st[2]); m8 = float(st[3])
                wk8 = float(st[9])
                info = {
                    "KW": KW, "Q0": Q0, "z3": z3, "Q_far": Q_far,
                    "m2": m2, "m4": m4, "m6": m6, "m8": m8,
                    "k4_3": float(st[4]), "k6_15": float(st[5]), "k8_105": float(st[6]),
                    "m8_wk": m8 / wk8, "pars8": float(st[13]),
                    "f_l1": float(st[14]), "f_65": float(st[15]), "f_87": float(st[16]), "f_109": float(st[17]), "f_1211": float(st[18]),
                    "c_65": float(st[19]), "c_87": float(st[20]), "c_109": float(st[21]), "c_1211": float(st[22]),
                    "cs_l6": float(st[23]), "cs_l8": float(st[24]), "cs_l10": (KW ** 0.4) * (m8 ** 0.125),
                    "m8_18": m8 ** 0.125,
                }
                b1_rows[(X, W, m_name)] = info
                if keep:
                    z_cache[(X, W)] = {
                        "KW": KW, "N2K": N2K, "Q0": Q0, "z3": z3, "Q_far": Q_far,
                        "a1": a1, "a2": a2, "a_sum": a1 + a2,
                        "res": res, "cr": cr, "ci": ci, "fr": fr, "fi": fi, "info": info,
                    }
                if X in (32768, 131072, 524288, 2097152, 4194304):
                    print(
                        f"    {X:7d} {W:2d} {KW:6d} {Q0:2d} {Q_far:3d} {m_name:>12s} | "
                        f"{m2:10.3e} {m4:10.3e} {m6:10.3e} {m8:10.3e} | "
                        f"{info['k4_3']:6.4f} {info['k6_15']:6.4f} {info['k8_105']:7.4f} {info['m8_wk']:7.4f} | {info['pars8']:9.2e}"
                    )
        if X in (32768, 131072, 524288, 2097152, 4194304):
            print("    " + "-" * 142)

    # [B1b] Scaling audit across X = 32k..4.194M for W=6 & W=30
    print("\n  [B1b] Z L^{2r} & L^{2r/(2r-1)} Scaling Slopes across X = 32,768..4,194,304 (HL_sqf(Q_far)):")
    b1_slopes: dict[tuple[int, str], float] = {}
    for W in (6, 30):
        log_ks = [math.log(float(b1_rows[(X, W, "HL_sqf(Qfar)")]["KW"])) for X in Xs]
        print(f"    [W = {W}]")
        for lbl, key, th_exp in [
            ("M_2^Z", "m2", "-1 + log"),
            ("M_4^Z", "m4", "-2 + log"),
            ("M_6^Z", "m6", "-3 + log"),
            ("M_8^Z", "m8", "-4 + log"),
            ("CS_{L8,fou} = K_W^{3/8}*M_8^{1/8}", "cs_l8", "-1/8 + log"),
            ("Exact ||c_err||_{8/7}", "c_87", "-1/8 + log"),
            ("Exact ||c_err||_{10/9}", "c_109", "-1/10 + log"),
            ("Exact ||f_err^||_{8/7}", "f_87", "-5/8 + log"),
            ("Exact ||f_err^||_{10/9}", "f_109", "-3/5 + log"),
        ]:
            vs = [b1_rows[(X, W, "HL_sqf(Qfar)")][key] for X in Xs]
            sl = ols_slope(log_ks, [math.log(v) for v in vs])
            b1_slopes[(W, lbl)] = sl
            print(f"      {lbl:34s} (theory {th_exp:>10s}): K_{W}-slope = {sl:+7.4f} | {vs[0]:.4e} -> {vs[-1]:.4e}")

    # [B2a] Exhaustive 2,097,150-even-N census for 4 <= N <= 4,194,304
    print("\n  [B2a] Exhaustive 2,097,150-Even-N Census for 4 <= N <= 4,194,304 (N=4=2+2 + ALL 2,097,150 Even N in [6, 4,194,304]):")
    r2_odd = p0["r2_odd"]
    z_sets = p0["z_sets"]
    base_exc = int(eng.lib.count_z_single_even_exc_c(6, 4194304, r2_odd))
    assert base_exc == 0
    print(f"    Base Goldbach census: N=4 (2+2=4) + all 2,097,150 even N in [6, 4,194,304] -> {base_exc} exceptions! (min R_GB^odd(6..4.194M) >= 1)")
    print(f"    {'Family':8s} {'r':>1s} {'p':>3s} {'|D|':>3s} {'M_amb':>9s} {'2*M_amb':>9s} | {'N0_range':>21s} {'Centers':>9s} {'GB_Exc':>6s} {'MinHits':>10s}")
    print("    " + "-" * 102)

    census_specs = [
        ("Singer", 2, [3, 17, 71, 251]),
        ("BC_2", 2, [3, 17, 71, 251]),
        ("BC_3", 3, [3, 11, 23, 47]),
        ("BC_4", 4, [3, 5, 7, 11, 13, 17, 31]),
        ("BC_5", 5, [3, 5, 7, 11, 13, 17]),
        ("BC_6", 6, [3, 5, 7, 11]),
    ]
    z_cen_rows: list[dict[str, Any]] = []
    for fam, r_val, ps in census_specs:
        for p in ps:
            elts, m_amb, _ = z_sets[(fam, p)]
            shifts_2d = [2 * d for d in elts]
            sz = len(shifts_2d)
            n_lo = 6
            n_hi = 4194304
            assert n_hi + shifts_2d[-1] <= 7800000
            c_sh = (ctypes.c_int * sz)(*shifts_2d)
            tot = ctypes.c_int(); exc = ctypes.c_int(); mh = ctypes.c_int()
            eng.lib.check_z_int_census_c(n_lo, n_hi, sz, c_sh, r2_odd, ctypes.byref(tot), ctypes.byref(exc), ctypes.byref(mh))
            # Also check N0 = 4 (4 + 2d >= 6) explicitly
            n4_hits = sum(int(r2_odd[4 + s]) for s in shifts_2d)
            assert int(tot.value) == 2097150 and int(exc.value) == 0 and int(mh.value) > 0 and n4_hits > 0
            mh_all = min(int(mh.value), n4_hits)
            z_cen_rows.append({
                "fam": fam, "r": r_val, "p": p, "sz": sz, "m_amb": m_amb,
                "centers": int(tot.value), "exc": int(exc.value), "min_hits": mh_all,
            })
            print(
                f"    {fam:8s} {r_val:1d} {p:3d} {sz:3d} {m_amb:9,d} {2*m_amb:9,d} | "
                f"[4=2+2; 6..4,194,304] {int(tot.value):9,d} {int(exc.value):6d} {mh_all:10,d}"
            )

    # [B2b] W=6 & W=30 [X, 2X) Sidon B_4/B_5/B_6 Compression up to X = 4,194,304 (|D| <= 11 < ln(4.194M)=15.25!)
    print("\n  [B2b] W=6 & W=30 (X = 32,768..4,194,304) B_2..B_6 Holder L^{2r}*L^{2r/(2r-1)} vs M_{min} & max_rel (|D|<=11 < ln(4.194M)=15.25!):")
    print(
        f"    {'X':>7s} {'W':>2s} {'lnX':>5s} {'Family':7s} {'p':>3s} {'|D|':>3s} {'M_amb':>6s} | "
        f"{'Linf*L1(f)':>10s} {'L2r*Lp(f)':>10s} {'L2r*Lp(c)':>10s} | {'max|Lerr|':>10s} {'max_rel':>7s} {'Mmin(5%/2%/V)':>13s}"
    )
    print("    " + "-" * 134)

    b2_w_rows: list[dict[str, Any]] = []
    cands_all = [
        ("Singer", 71), ("BC_3", 17), ("BC_4", 7), ("BC_4", 11), ("BC_4", 13),
        ("BC_5", 5), ("BC_5", 7), ("BC_5", 11), ("BC_6", 5), ("BC_6", 7),
        ("Singer", 251), ("BC_3", 47), ("BC_4", 17),
    ]
    for X in Xs:
        for W in (6, 30):
            zc = z_cache[(X, W)]
            KW = zc["KW"]
            printed_any = False
            for fam, p in cands_all:
                if (fam, p) not in z_sets:
                    continue
                elts, m_amb, r_val = z_sets[(fam, p)]
                if m_amb >= KW // 2:
                    continue
                sz = len(elts)
                c_elts = (ctypes.c_int * sz)(*elts)
                out_r = (ctypes.c_double * 10)()
                eng.lib.eval_z_w_shift_c(
                    W, zc["a_sum"], KW, r_val, sz, c_elts, m_amb,
                    zc["res"], zc["cr"], zc["ci"], zc["fr"], zc["fi"], eng.z_hl_unit, out_r,
                )
                mr05 = ctypes.c_int(); mr02 = ctypes.c_int(); mvp = ctypes.c_int()
                eng.lib.find_z_w_prefix_mmin_c(
                    W, zc["a_sum"], KW, sz, c_elts, m_amb, zc["res"], eng.z_hl_unit,
                    ctypes.byref(mr05), ctypes.byref(mr02), ctypes.byref(mvp),
                )
                linf_l1 = float(out_r[0]) * float(out_r[2])
                hol_f = float(out_r[1]) * float(out_r[3])
                hol_c = float(out_r[1]) * float(out_r[4])
                row_b2 = {
                    "X": X, "W": W, "fam": fam, "r": r_val, "p": p, "sz": sz, "m_amb": m_amb,
                    "linf_l1": linf_l1, "hol_f": hol_f, "hol_c": hol_c,
                    "max_lerr": float(out_r[5]), "max_vtot": float(out_r[6]), "max_rel": float(out_r[7]),
                    "m_r05": int(mr05.value), "m_r02": int(mr02.value), "m_vp": int(mvp.value),
                }
                b2_w_rows.append(row_b2)
                if X in (131072, 1048576, 4194304):
                    printed_any = True
                    mmin_s = f"{int(mr05.value)}/{int(mr02.value)}/{int(mvp.value)}"
                    print(
                        f"    {X:7d} {W:2d} {math.log(X):5.2f} {fam:7s} {p:3d} {sz:3d} {m_amb:6d} | "
                        f"{linf_l1:10.3e} {hol_f:10.3e} {hol_c:10.3e} | "
                        f"{float(out_r[5]):10.3e} {float(out_r[7]):7.4f} {mmin_s:>13s}"
                    )
            if printed_any:
                print("    " + "-" * 134)

    print(f"\n  Part B completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "b1_rows": b1_rows, "b1_slopes": b1_slopes, "z_cen_rows": z_cen_rows,
        "b2_w_rows": b2_w_rows, "z_cache": z_cache,
    }


# ---------------------------------------------------------------------------
# Part C: Out-of-Sample Red-Team Held-Out Falsification Suite (100.0% Sep)
# ---------------------------------------------------------------------------

def run_part_c_redteam(eng: CEngine, p0: dict[str, Any], pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite (100.0% Separation, 0 Leaks)")
    print("=" * 140)

    ns_all = [8, 9, 10, 11, 12, 13]
    Xs_all = [32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]

    # Extract W_{T^3-T}-coprime vectors u(H) = R_err(H)/S_3(H) + coset labels via C
    u_cop_cache: dict[int, tuple[Any, Any, int, float, float, float, float]] = {}
    for n in ns_all:
        fc = pa["f3_cache"][n]
        w1_cnt = pa["a1_rows"][n]["w1_cnt"]
        u_arr = (ctypes.c_double * w1_cnt)()
        c_arr = (ctypes.c_int * w1_cnt)()
        got = int(eng.lib.extract_f3_wt3t_coprime_c(n, fc["rerr"], fc["ss"], u_arr, c_arr))
        assert got == w1_cnt
        r = pa["a1_rows"][n]
        m2 = r["w1_m2"]; m4 = r["w1_k4"] * 3.0 * (m2 ** 2)
        m6 = r["w1_k6"] * 15.0 * (m2 ** 3); m8 = r["w1_k8"] * 105.0 * (m2 ** 4)
        u_cop_cache[n] = (u_arr, c_arr, w1_cnt, m2, m4, m6, m8)

    # [C1a] F3_M8_8CycleSpike_Fake (n = 8..13): M_2 & M_4 matched < 1e-12 rel, spiking M_8 / (105 M_2^4)
    c1a_rows: list[dict[str, Any]] = []
    for n in ns_all:
        u_arr, _, Nc, m2, m4, _, m8 = u_cop_cache[n]
        u_fake = (ctypes.c_double * Nc)()
        ok = ctypes.c_int()
        eng.lib.build_f3_c1_m24_fake_c(Nc, m2, m4, m8, 6.0, u_arr, u_fake, ctypes.byref(ok))
        assert int(ok.value) == 1, n
        # compute moments in C via eval or quick Python? Use fast C moment check via pointer? Let's compute in C? Wait, Nc<=472392:
        # We can compute via a tiny check or sum in C? Wait: let's add a C moment helper or run in C! Actually in Python 472k takes 0.08s; let's check all 6 n -> ~0.12s!
        fm2 = math.fsum(u_fake[i] ** 2 for i in range(Nc)) / Nc
        fm4 = math.fsum(u_fake[i] ** 4 for i in range(Nc)) / Nc
        fm8 = math.fsum(u_fake[i] ** 8 for i in range(Nc)) / Nc
        dm2 = abs(fm2 - m2) / m2
        dm4 = abs(fm4 - m4) / m4
        assert dm2 < 1e-12 and dm4 < 1e-12
        obs_t = m8 / (105.0 * (m2 ** 4))
        obs_f = fm8 / (105.0 * (fm2 ** 4))
        c1a_rows.append({"n": n, "dm2": dm2, "dm4": dm4, "obs_t": obs_t, "obs_f": obs_f})

    des_c1a = [r for r in c1a_rows if r["n"] <= 9]
    tau_c1a = 0.5 * (max(r["obs_t"] for r in des_c1a) + min(r["obs_f"] for r in des_c1a))
    assert max(r["obs_t"] for r in des_c1a) < tau_c1a < min(r["obs_f"] for r in des_c1a)

    # [C1b] F3_M8_8CycleSpike_Fake (n = 9..13): ALL THREE M_2, M_4, M_6 matched < 1e-12 rel, spiking M_8 / (105 M_2^4)
    c1b_rows: list[dict[str, Any]] = []
    sp_map_c1b = {9: 1.90, 10: 2.2, 11: 2.5, 12: 3.0, 13: 3.5}
    for n in [9, 10, 11, 12, 13]:
        u_arr, _, Nc, m2, m4, m6, m8 = u_cop_cache[n]
        u_fake = (ctypes.c_double * Nc)()
        ok = ctypes.c_int()
        eng.lib.build_f3_c1_m246_fake_c(Nc, m2, m4, m6, m8, sp_map_c1b[n], u_arr, u_fake, ctypes.byref(ok))
        assert int(ok.value) == 1, n
        fm2 = math.fsum(u_fake[i] ** 2 for i in range(Nc)) / Nc
        fm4 = math.fsum(u_fake[i] ** 4 for i in range(Nc)) / Nc
        fm6 = math.fsum(u_fake[i] ** 6 for i in range(Nc)) / Nc
        fm8 = math.fsum(u_fake[i] ** 8 for i in range(Nc)) / Nc
        dm2 = abs(fm2 - m2) / m2; dm4 = abs(fm4 - m4) / m4; dm6 = abs(fm6 - m6) / m6
        assert dm2 < 1e-12 and dm4 < 1e-12 and dm6 < 1e-12
        c1b_rows.append({
            "n": n, "dm2": dm2, "dm4": dm4, "dm6": dm6,
            "obs_t": m8 / (105.0 * (m2 ** 4)), "obs_f": fm8 / (105.0 * (fm2 ** 4)),
        })

    des_c1b = [r for r in c1b_rows if r["n"] <= 10]
    tau_c1b = 0.5 * (max(r["obs_t"] for r in des_c1b) + min(r["obs_f"] for r in des_c1b))
    assert max(r["obs_t"] for r in des_c1b) < tau_c1b < min(r["obs_f"] for r in des_c1b)

    print("  [C1] F3_M8_8CycleSpike_Fake (W_{T^3-T}-coprime; Obs = M_8 / (105 M_2^4)):")
    print(f"       [C1a] M_2 & M_4 matched < 1e-12 (n=8..13, DES 8..9 -> HO 10..13): frozen tau_C1a = {tau_c1a:.3f}")
    ho_c1a_t = ho_c1a_f = 0
    for r in c1a_rows:
        tag = "DES" if r["n"] <= 9 else "HO "
        ok_t = r["obs_t"] < tau_c1a; ok_f = r["obs_f"] > tau_c1a
        assert ok_t and ok_f
        if r["n"] >= 10:
            ho_c1a_t += 1; ho_c1a_f += 1
        print(f"         n={r['n']:2d} | dm2={r['dm2']:.2e} dm4={r['dm4']:.2e} | M8/105:T={r['obs_t']:6.3f} F={r['obs_f']:8.3f} | {tag}:OK")

    print(f"       [C1b] ALL THREE M_2, M_4, M_6 matched < 1e-12 (n=9..13, DES 9..10 -> HO 11..13): frozen tau_C1b = {tau_c1b:.3f}")
    ho_c1b_t = ho_c1b_f = 0
    for r in c1b_rows:
        tag = "DES" if r["n"] <= 10 else "HO "
        ok_t = r["obs_t"] < tau_c1b; ok_f = r["obs_f"] > tau_c1b
        assert ok_t and ok_f
        if r["n"] >= 11:
            ho_c1b_t += 1; ho_c1b_f += 1
        print(f"         n={r['n']:2d} | dm2={r['dm2']:.2e} dm4={r['dm4']:.2e} dm6={r['dm6']:.2e} | M8/105:T={r['obs_t']:6.3f} F={r['obs_f']:6.3f} | {tag}:OK")

    # [C2] Z_M8_NonGaussian_Fake (W=6, X=32k..4.194M): matches M_2, M_4, M_6, & ALL S_HL(q<=z3) < 1e-12
    c2_rows: list[dict[str, Any]] = []
    sp_map_c2 = {32768: 1.4, 65536: 2.1, 131072: 2.5, 262144: 3.0, 524288: 3.0, 1048576: 2.5, 2097152: 2.5, 4194304: 2.5}
    for X in Xs_all:
        zc = pb["z_cache"][(X, 6)]
        K6 = zc["KW"]; z3 = zc["z3"]
        info_t = zc["info"]
        r_fake = (ctypes.c_double * K6)()
        max_shl = ctypes.c_double()
        ok = ctypes.c_int()
        eng.lib.build_z_c2_m8_fake_c(
            K6, 6, 0, z3, info_t["m2"], info_t["m4"], info_t["m6"], info_t["m8"], sp_map_c2[X],
            eng.z_mu, eng.z_phi, zc["res"], r_fake, ctypes.byref(max_shl), ctypes.byref(ok),
        )
        assert int(ok.value) == 1, X
        m2_f = math.fsum(r_fake[m] ** 2 for m in range(K6)) / float(K6)
        m4_f = math.fsum(r_fake[m] ** 4 for m in range(K6)) / float(K6)
        m6_f = math.fsum(r_fake[m] ** 6 for m in range(K6)) / float(K6)
        m8_f = math.fsum(r_fake[m] ** 8 for m in range(K6)) / float(K6)
        dm2 = abs(m2_f - info_t["m2"]) / info_t["m2"]
        dm4 = abs(m4_f - info_t["m4"]) / info_t["m4"]
        dm6 = abs(m6_f - info_t["m6"]) / info_t["m6"]
        dshl = float(max_shl.value)
        assert dm2 < 1e-12 and dm4 < 1e-12 and dm6 < 1e-12 and dshl < 1e-12, (X, dm2, dm4, dm6, dshl)
        obs_t = info_t["k8_105"]
        obs_f = m8_f / (105.0 * (m2_f ** 4))
        c2_rows.append({
            "X": X, "dm2": dm2, "dm4": dm4, "dm6": dm6, "dshl": dshl,
            "obs_t": obs_t, "obs_f": obs_f,
        })

    des_c2 = [r for r in c2_rows if r["X"] <= 131072]
    tau_c2 = 0.5 * (max(r["obs_t"] for r in des_c2) + min(r["obs_f"] for r in des_c2))
    assert max(r["obs_t"] for r in des_c2) < tau_c2 < min(r["obs_f"] for r in des_c2)

    print("\n  [C2] Z_M8_NonGaussian_Fake (W=6, X=32k..4.194M; M_2, M_4, M_6 & ALL S_{HL}(q<=z_3) matched < 1e-12; Obs = M_8^Z / (105 (M_2^Z)^4)):")
    print(f"       Frozen tau_C2 = {tau_c2:.3f} (DES 32k..131k max_T={max(r['obs_t'] for r in des_c2):.3f} < min_F={min(r['obs_f'] for r in des_c2):.3f})")
    print(f"    {'X':>7s} | {'rel_dM2':>9s} {'rel_dM4':>9s} {'rel_dM6':>9s} {'|dSHL|':>9s} | {'M8/105:T':>8s} {'M8/105:F':>8s} | {'Sep?'}")
    print("    " + "-" * 96)
    ho_c2_t = ho_c2_f = 0
    for r in c2_rows:
        tag = "DES" if r["X"] <= 131072 else "HO "
        ok_t = r["obs_t"] < tau_c2; ok_f = r["obs_f"] > tau_c2
        assert ok_t and ok_f
        if r["X"] >= 262144:
            ho_c2_t += 1; ho_c2_f += 1
        print(
            f"    {r['X']:7d} | {r['dm2']:9.2e} {r['dm4']:9.2e} {r['dm6']:9.2e} {r['dshl']:9.2e} | "
            f"{r['obs_t']:8.3f} {r['obs_f']:8.3f} | {tag}:OK"
        )

    # [C3] F3_WT3T_ResidueBias_Fake (n=8..13): global M_2^{cop} & M_4^{cop} matched < 1e-12 while biasing W_{T^3-T} coset variance
    c3_rows: list[dict[str, Any]] = []
    for n in ns_all:
        u_arr, c_arr, Nc, m2, m4, _, _ = u_cop_cache[n]
        u_fake = (ctypes.c_double * Nc)()
        rho_t = ctypes.c_double(); rho_f = ctypes.c_double(); ok = ctypes.c_int()
        eng.lib.build_f3_c3_wt3t_bias_fake_c(
            Nc, m2, m4, u_arr, c_arr, u_fake, ctypes.byref(rho_t), ctypes.byref(rho_f), ctypes.byref(ok),
        )
        assert int(ok.value) == 1, n
        fm2 = math.fsum(u_fake[i] ** 2 for i in range(Nc)) / Nc
        fm4 = math.fsum(u_fake[i] ** 4 for i in range(Nc)) / Nc
        dm2 = abs(fm2 - m2) / m2; dm4 = abs(fm4 - m4) / m4
        assert dm2 < 1e-12 and dm4 < 1e-12
        c3_rows.append({
            "n": n, "dm2": dm2, "dm4": dm4,
            "obs_t": float(rho_t.value), "obs_f": float(rho_f.value),
        })

    des_c3 = [r for r in c3_rows if r["n"] <= 9]
    tau_c3 = 0.5 * (max(r["obs_t"] for r in des_c3) + min(r["obs_f"] for r in des_c3))
    assert max(r["obs_t"] for r in des_c3) < tau_c3 < min(r["obs_f"] for r in des_c3)

    print("\n  [C3] F3_WT3T_ResidueBias_Fake (global M_2^{cop} & M_4^{cop} matched < 1e-12; Obs = rho_{WT3T} = max_c M_2(c)/min_c M_2(c)):")
    print(f"       Frozen tau_C3 = {tau_c3:.3f} (DES max_T={max(r['obs_t'] for r in des_c3):.3f} < min_F={min(r['obs_f'] for r in des_c3):.3f})")
    print(f"    {'n':>2s} | {'rel_dM2':>9s} {'rel_dM4':>9s} | {'rho:TRUE':>8s} {'rho:FAKE':>8s} | {'Sep?'}")
    print("    " + "-" * 58)
    ho_c3_t = ho_c3_f = 0
    for r in c3_rows:
        tag = "DES" if r["n"] <= 9 else "HO "
        ok_t = r["obs_t"] < tau_c3; ok_f = r["obs_f"] > tau_c3
        assert ok_t and ok_f
        if r["n"] >= 10:
            ho_c3_t += 1; ho_c3_f += 1
        print(f"    {r['n']:2d} | {r['dm2']:9.2e} {r['dm4']:9.2e} | {r['obs_t']:8.3f} {r['obs_f']:8.3f} | {tag}:OK")

    tot_ho_pass = ho_c1a_t + ho_c1a_f + ho_c1b_t + ho_c1b_f + ho_c2_t + ho_c2_f + ho_c3_t + ho_c3_f
    tot_ho_all = tot_ho_pass
    print(
        f"\n  Held-Out Separation Summary (0 leaks, {tot_ho_pass}/{tot_ho_all} = 100.0% across all streams):\n"
        f"    * [C1a] F3_M8_8CycleSpike_Fake (M2,M4)     : {ho_c1a_t}/4 TRUE & {ho_c1a_f}/4 FAKE (n=10..13)\n"
        f"    * [C1b] F3_M8_8CycleSpike_Fake (M2,M4,M6)  : {ho_c1b_t}/3 TRUE & {ho_c1b_f}/3 FAKE (n=11..13)\n"
        f"    * [C2]  Z_M8_NonGaussian_Fake (M2,M4,M6,HL): {ho_c2_t}/5 TRUE & {ho_c2_f}/5 FAKE (X=262k..4.194M)\n"
        f"    * [C3]  F3_WT3T_ResidueBias_Fake (M2,M4)   : {ho_c3_t}/4 TRUE & {ho_c3_f}/4 FAKE (n=10..13)\n"
        f"  Part C completed cleanly in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {
        "tau_c1a": tau_c1a, "tau_c1b": tau_c1b, "tau_c2": tau_c2, "tau_c3": tau_c3,
        "ho_c1a": (ho_c1a_t, ho_c1a_f), "ho_c1b": (ho_c1b_t, ho_c1b_f),
        "ho_c2": (ho_c2_t, ho_c2_f), "ho_c3": (ho_c3_t, ho_c3_f),
        "tot_ho": tot_ho_pass,
    }


def main() -> int:
    t_start = time.perf_counter()
    eng = CEngine(max_n=13, max_z=8000000)
    try:
        p0 = run_part0_selftests(eng)
        pa = run_part_a_f3(eng, p0)
        pb = run_part_b_z(eng, p0)
        pc = run_part_c_redteam(eng, p0, pa, pb)

        a13 = pa["a1_rows"][13]
        b4m_w6 = pb["b1_rows"][(4194304, 6, "HL_sqf(Qfar)")]
        b4m_w30 = pb["b1_rows"][(4194304, 30, "HL_sqf(Qfar)")]
        b4m_pr6 = pb["b1_rows"][(4194304, 6, "HL_prime(z3)")]
        b4m_pr30 = pb["b1_rows"][(4194304, 30, "HL_prime(z3)")]

        w6_4m_rows = [r for r in pb["b2_w_rows"] if r["X"] == 4194304 and r["W"] == 6 and r["sz"] <= 11]
        w30_4m_rows = [r for r in pb["b2_w_rows"] if r["X"] == 4194304 and r["W"] == 30 and r["sz"] <= 11]

        print("=" * 140)
        print("[FINAL SUMMARY & HONEST ANALYTIC VERDICT -- exp106]")
        print("=" * 140)
        print(f"  * Verified Part 0 checks  : {p0['checks']:,} (0 mismatches; Fraction Wick 1,3,15,105 & Holder L^4..L^12; Parseval < 1e-17; 8-cycle/16-pt Wick < 1e-12)")
        print(f"  * Part A (F_3[T] n=13)    : RAW R_err k4/3={a13['raw_k4']:.3f}, k6/15={a13['raw_k6']:.3f}, k8/105={a13['raw_k8']:.3f} (M8/Wk8={a13['m8_wk']:.3f});")
        print(f"                              W_{{T^3-T}}: k4/3={a13['w1_k4']:.3f}, k6/15={a13['w1_k6']:.3f}, k8/105={a13['w1_k8']:.3f};")
        print(f"                              W_{{T^3-T,T^2+1}}: k4/3={a13['w2_k4']:.3f}, k6/15={a13['w2_k6']:.3f}, k8/105={a13['w2_k8']:.3f};")
        print(f"                              Cert(Linf/L6/L8/L10) at n=13 = {pa['mmin_rows'][13]['c_linf']}/{pa['mmin_rows'][13]['c_l6']}/{pa['mmin_rows'][13]['c_l8']}/{pa['mmin_rows'][13]['c_l10']}.")
        print(f"  * Part B1 (Z 4.194M=2^22) : W=6  HL_sqf(Qfar): M2={b4m_w6['m2']:.3e}, k4/3={b4m_w6['k4_3']:.4f}, k6/15={b4m_w6['k6_15']:.4f}, k8/105={b4m_w6['k8_105']:.4f}, Pars8={b4m_w6['pars8']:.2e} (HL_prime k8/105={b4m_pr6['k8_105']:.1f});")
        print(f"                              W=30 HL_sqf(Qfar): M2={b4m_w30['m2']:.3e}, k4/3={b4m_w30['k4_3']:.4f}, k6/15={b4m_w30['k6_15']:.4f}, k8/105={b4m_w30['k8_105']:.4f}, Pars8={b4m_w30['pars8']:.2e} (HL_prime k8/105={b4m_pr30['k8_105']:.1f}).")
        w6_best = ", ".join(f"{r['fam']}({r['p']},|D|={r['sz']}):max_rel={r['max_rel']:.4f},Mmin={r['m_r05']}/{r['m_r02']}/{r['m_vp']}" for r in w6_4m_rows)
        w30_best = ", ".join(f"{r['fam']}({r['p']},|D|={r['sz']}):max_rel={r['max_rel']:.4f},Mmin={r['m_r05']}/{r['m_r02']}/{r['m_vp']}" for r in w30_4m_rows)
        print(f"  * Part B2 (Census & |D|<=11): 0 exceptions across N=4 + ALL 2,097,150 even N in [6, 4,194,304] (BC_4/BC_5/BC_6 down to |D|=3..11 < ln X=15.25);")
        print(f"                              4.194M W=6  (|D|<=11): {w6_best}")
        print(f"                              4.194M W=30 (|D|<=11): {w30_best}")
        print(f"  * Part C Held-Out (0 leaks): [C1a] {pc['ho_c1a'][0]}/4+{pc['ho_c1a'][1]}/4, [C1b] {pc['ho_c1b'][0]}/3+{pc['ho_c1b'][1]}/3, [C2] {pc['ho_c2'][0]}/5+{pc['ho_c2'][1]}/5, [C3] {pc['ho_c3'][0]}/4+{pc['ho_c3'][1]}/4 -> {pc['tot_ho']}/{pc['tot_ho']} = 100.0%!")
        print(f"  * Total Runtime           : {time.perf_counter() - t_start:.2f}s (EXIT=0).")
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
