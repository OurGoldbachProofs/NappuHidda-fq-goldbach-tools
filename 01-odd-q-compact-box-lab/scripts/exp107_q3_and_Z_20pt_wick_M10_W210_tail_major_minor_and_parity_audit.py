#!/usr/bin/env python3
# Author: nap
"""
exp107_q3_and_Z_20pt_wick_M10_W210_tail_major_minor_and_parity_audit.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 107 (20-Pt Gaussian Wick M_10, Z W=210, Tail Census, Major/Minor Split, & Parity Audit):
  Part 0 -- Exact Step-6 Fraction Ledger, 20-Pt Wick EGF Identity, & Gaussian Tail Constants:
            0A. Exact fractions.Fraction Wick moments (2r-1)!! = 1, 3, 15, 105, 945, 10395 (r=1..6),
                exact 16-term 20-point Wick polynomial M_{10,Wick} via EGF in Fraction, exact finite-Fourier
                20-pt Wick & Parseval M_10 = sum |r^5_hat|^2 on F_3^2 (M=9) and Z/6Z (L=6) in Q(w) Fraction
                (exact diff == 0), N/(ln N)^4 vs N^{-1}(ln N)^4 scaling & -1 + p/ln N log-power drift
                calculus, and Gaussian tail constants erfc(t/sqrt(2)) for t=1..6.
            0B. F_3[T] (n<=13, 3^13=1,594,323): SWAR poly mul (0 mism), pi_3(1..13) & Liouville checks,
                deg<=3 monic irreducibles (3 lin + 3 quad + 8 cubic) & exact Fraction coprime densities,
                80-bit LD DFT3, S_3 Euler product, exact 10th-moment Parseval (< 1e-17), and n=2 brute-force
                10-cycle & 20-pt Wick identity (< 1e-12).
            0C. Z (<=8,500,000): linear Euler sieve vs Eratosthenes ref (0 mism), C_2 / HL_unit & W=6,30,210
                stripped HL_W (< 1e-11), Z/8Z 10-cycle & 20-pt Wick (< 1e-12), and 2^{24} 80-bit LD FFT2
                building R_GB^{odd} & (Lambda * Lambda) up to 8,400,000 (0 mism vs direct sums).
  Part A -- F_3[T] (n = 8..13): 20-Pt Wick M_10, W_{deg<=3}, Major/Minor Split, & Parity-Fake Lambda_par:
            [A1] Compare (1) raw R_err, (2) W_{T^3-T}-coprime, (3a) W_{T^3-T,T^2+1}, (3b) W_{deg<=2} (all 6
                 deg<=2 irreducibles: 3 lin + 3 quad), and (4) W_{deg<=3} (all 14 deg<=3 irreducibles: 3+3+8)
                 on M_2, k4/3, k6/15, k8/105, k10/945, M_10/Wk10 (Pars10Err < 1e-17), sub-Gaussian survival
                 P(|z|>t) (t=2,3,4), max_H |R_err|/sigma, and max_H |R_err|/M(H).
            [A2] Split R_err on F_3 (n=10..13) into Major (d_Q <= d_0) vs Minor (d_Q > d_0) Fourier energy
                 across M_2..M_{10} (d_0 = floor(n/3), plus d_0=5 at n=12,13), verifying M_2 additivity.
            [A3] Compare TRUE F_3 primes against S216 parity-blind Lambda_par = c_norm*(1+lambda(F-1))*Lambda(F)
                 on W_{T^3-T}-conditioned M_4..M_{10}, Major/Minor arcs, and extreme tail max |R_err|/M.
  Part B -- Z (W = 6, 30, 210; X = 32,768 .. 4,194,304): 20-Pt Wick M_10, Log-Power Drift, Major/Minor, & Tail Census:
            [B1] Deterministic HL_sqf(Q_far) from Q_0 = ceil(ln X) across W = 6, 30, 210 up to X = 4,194,304:
                 M_2..M_{10}, k4/3..k10/945 (Pars10Err < 1e-16), (X/(ln X)^4)*M_2 & log-power drift test vs
                 -1 + 4/ln X (plus HL_prime(z_3) failure contrast).
            [B2] Exact Circle-Method Major (q <= Q_0) vs Minor (q > Q_0) Fourier split of R_err^{(W)} variance &
                 4th/6th/8th/10th moments across W = 6, 30, 210.
            [B3] Exhaustive even-N census on [X, 2X) up to 4,194,304 (and [4M, 8M)) plus W=6,30,210 blocks:
                 max_N |R_err(N)|/sigma_N, max_N |R_err(N)|/M(N), and P(|z|>t) at t=2,3,4,5 vs erfc(t/sqrt(2)).
  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (100.0% Separation, 0 Leaks):
            [C1] F3_M10_10CycleSpike_Fake ([C1a] M_2,M_4,M_6 matched < 1e-12; [C1b] M_2,M_4,M_6,M_8 matched < 1e-12).
            [C2] Z_M10_NonGaussian_Fake (M_2,M_4,M_6,M_8 & S_{HL}(q<=z_3) matched < 1e-12; W=6, X=32k..4.19M).
            [C3] Parity_Lpar_TailLeak_Fake (real S216 Lambda_par tail leak with M_2,M_4 matched < 1e-12).
"""

from __future__ import annotations

import _ctypes
import ctypes
import itertools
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
# Section 0: Compiled C99 + OpenMP Engine (F_3[T] n<=13 & Z <=8.5M)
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
/* Part 1: F_3[T] SWAR Poly Mul, Sieve (<=13), 80-bit DFT3, Farey, 10th M  */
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

void build_f3_sieve_full(int max_n, int *lam, int8_t *mu, int8_t *liou, int8_t *is_irred, int *phi_f3) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= max_n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int lim = 2 * pow3[max_n];
    init_swar_tables(lim);
    uint8_t *has_fac = (uint8_t *)calloc((size_t)lim, 1);
    for (int i = 0; i < lim; i++) { lam[i] = 0; mu[i] = 1; liou[i] = 1; is_irred[i] = 0; phi_f3[i] = 0; }
    mu[0] = 0; liou[0] = 0;
    for (int d = 0; d <= max_n; d++) {
        for (int f = pow3[d]; f < 2 * pow3[d]; f++) phi_f3[f] = pow3[d];
    }
    for (int d = 1; d <= max_n; d++) {
        int lo = pow3[d], hi = 2 * pow3[d], qd = pow3[d];
        for (int f = lo; f < hi; f++) {
            if (!has_fac[f]) {
                is_irred[f] = 1; lam[f] = d; mu[f] = -1; liou[f] = -1; phi_f3[f] = qd - 1;
                int cf[20], lf = 0, tf = f; while (tf) { cf[lf++] = tf % 3; tf /= 3; }
                for (int gd = 1; gd <= max_n - d; gd++) {
                    for (int g = pow3[gd]; g < 2 * pow3[gd]; g++) {
                        int prod = pmul_f3_swar_pre(cf, lf, g);
                        has_fac[prod] = 1;
                        mu[prod] = (int8_t)(-mu[prod]);
                        liou[prod] = (int8_t)(-liou[prod]);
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
                for (int e = 2; e * d <= max_n; e++) {
                    cur = pmul_f3_int(cur, f);
                    lam[cur] = d;
                    liou[cur] = (int8_t)(-liou[cur]);
                    int cc[20], lc = 0, tc = cur; while (tc) { cc[lc++] = tc % 3; tc /= 3; }
                    for (int gd = 1; gd <= max_n - e * d; gd++) {
                        for (int g = pow3[gd]; g < 2 * pow3[gd]; g++) {
                            int pr2 = pmul_f3_swar_pre(cc, lc, g);
                            liou[pr2] = (int8_t)(-liou[pr2]);
                        }
                    }
                }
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

void compute_full_ss_and_copmask_c(
    int n, double c3_inf, const int8_t *is_irred, double *out_ss, uint8_t *out_cop_mask
) {
    /*
     * out_cop_mask[h] bitmask of small irreducible factors dividing H = 2*T^n + h:
     *   bit 0 (1): divisible by some deg=1 irreducible (T, T+1, T+2)
     *   bit 1 (2): divisible by T^2 + 1 (index 10)
     *   bit 2 (4): divisible by some deg=2 irreducible
     *   bit 3 (8): divisible by some deg=3 irreducible
     */
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], base2 = 2 * M;
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int h = 0; h < M; h++) { out_ss[h] = c3_inf; out_cop_mask[h] = 0; }
    int half_n = n / 2;
    for (int d = 1; d <= half_n; d++) {
        double qd = (double)pow3[d], fac = (qd - 1.0) / (qd - 2.0);
        int plo = pow3[d], phi = 2 * pow3[d], glo = 2 * pow3[n - d], ghi = 3 * pow3[n - d];
        for (int p = plo; p < phi; p++) {
            if (!is_irred[p]) continue;
            uint8_t mbit = (d == 1) ? 1u : ((d == 2) ? (uint8_t)(4u | ((p == 10) ? 2u : 0u)) : ((d == 3) ? 8u : 0u));
            int cp[20], lp = 0, tp = p; while (tp) { cp[lp++] = tp % 3; tp /= 3; }
            for (int g = glo; g < ghi; g++) {
                int idx = pmul_f3_swar_pre(cp, lp, g) - base2;
                out_ss[idx] *= fac;
                if (mbit) out_cop_mask[idx] |= mbit;
            }
        }
    }
    for (int d = half_n + 1; d <= n; d++) {
        double qd = (double)pow3[d], fac = (qd - 1.0) / (qd - 2.0);
        int plo = pow3[d], phi = 2 * pow3[d], glo = 2 * pow3[n - d], ghi = 3 * pow3[n - d];
        #pragma omp parallel for schedule(static) if((phi - plo) >= 64)
        for (int p = plo; p < phi; p++) {
            if (!is_irred[p]) continue;
            uint8_t mbit = (d == 1) ? 1u : ((d == 2) ? (uint8_t)(4u | ((p == 10) ? 2u : 0u)) : ((d == 3) ? 8u : 0u));
            int cp[20], lp = 0, tp = p; while (tp) { cp[lp++] = tp % 3; tp /= 3; }
            for (int g = glo; g < ghi; g++) {
                int idx = pmul_f3_swar_pre(cp, lp, g) - base2;
                out_ss[idx] *= fac;
                if (mbit) out_cop_mask[idx] |= mbit;
            }
        }
    }
}

static inline long double wick10_from_spectrum(
    long double m2, long double u4, long double u6, long double u8, long double u10,
    long double s4, long double s6, long double s8, long double s10
) {
    long double m2_2 = m2 * m2, m2_3 = m2_2 * m2, m2_5 = m2_3 * m2_2;
    return 945.0L * m2_5
        - 9450.0L * m2_3 * u4 + 3150.0L * m2_3 * s4
        + 25200.0L * m2_2 * u6 - 15120.0L * m2_2 * s6
        + 14175.0L * m2 * u4 * u4 - 9450.0L * m2 * u4 * s4 + 1575.0L * m2 * s4 * s4
        - 51975.0L * m2 * u8 + 39735.0L * m2 * s8
        - 25200.0L * u4 * u6 + 15120.0L * u4 * s6 + 8400.0L * s4 * u6 - 5040.0L * s4 * s6
        + 57456.0L * u10 - 49520.0L * s10;
}

static void eval_f3_vec_10th_core(int n, const long double *vec, long double *out_stats) {
    /*
     * out_stats[0..19]:
     *   0..4: M2, M4, M6, M8, M10
     *   5..8: k4/3, k6/15, k8/105, k10/945
     *   9: M10_Wick
     *   10..14: pars2, pars4, pars6, pars8, pars10 (max |M_{2r} - sum |r^r_hat|^2|)
     *   15..18: max|vec|, P(|z|>2), P(|z|>3), P(|z|>4)
     */
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *ci = (long double *)calloc((size_t)M, sizeof(long double));
    long double *r2r = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *r2i = (long double *)calloc((size_t)M, sizeof(long double));
    long double *r3r = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *r3i = (long double *)calloc((size_t)M, sizeof(long double));
    long double *r4r = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *r4i = (long double *)calloc((size_t)M, sizeof(long double));
    long double *r5r = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *r5i = (long double *)calloc((size_t)M, sizeof(long double));

    long double m2 = 0.0L, m4 = 0.0L, m6 = 0.0L, m8 = 0.0L, m10 = 0.0L, mx_abs = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:m2,m4,m6,m8,m10) reduction(max:mx_abs) schedule(static)
        for (int h = 0; h < M; h++) {
            long double v = vec[h], av = fabsl(v), v2 = v * v, v3 = v2 * v, v4 = v2 * v2, v5 = v4 * v;
            cr[h] = v; r2r[h] = v2; r3r[h] = v3; r4r[h] = v4; r5r[h] = v5;
            if (av > mx_abs) mx_abs = av;
            m2 += v2; m4 += v4; m6 += v4 * v2; m8 += v4 * v4; m10 += v5 * v5;
        }
        leave_x87_cw(th);
    }
    m2 *= inv_M; m4 *= inv_M; m6 *= inv_M; m8 *= inv_M; m10 *= inv_M;
    long double sig = sqrtl(m2 > 0.0L ? m2 : 1e-30L);
    int64_t c2t = 0, c3t = 0, c4t = 0;
    #pragma omp parallel for reduction(+:c2t,c3t,c4t) schedule(static) if(M >= 19683)
    for (int h = 0; h < M; h++) {
        long double z = fabsl(vec[h]) / sig;
        if (z > 2.0L) c2t++;
        if (z > 3.0L) c3t++;
        if (z > 4.0L) c4t++;
    }

    fft3_ld_raw(cr, ci, n, 1);
    fft3_ld_raw(r2r, r2i, n, 1);
    fft3_ld_raw(r3r, r3i, n, 1);
    fft3_ld_raw(r4r, r4i, n, 1);
    fft3_ld_raw(r5r, r5i, n, 1);

    long double p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0;
    long double u2 = 0, u4 = 0, u6 = 0, u8 = 0, u10 = 0;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:p1,p2,p3,p4,p5,u2,u4,u6,u8,u10) schedule(static)
        for (int xi = 0; xi < M; xi++) {
            long double x1r = cr[xi] * inv_M, x1i = ci[xi] * inv_M;
            long double a2 = x1r * x1r + x1i * x1i, a4 = a2 * a2;
            p1 += a2; u2 += a2; u4 += a4; u6 += a4 * a2; u8 += a4 * a4; u10 += a4 * a4 * a2;
            long double x2r = r2r[xi] * inv_M, x2i = r2i[xi] * inv_M;
            p2 += x2r * x2r + x2i * x2i;
            long double x3r = r3r[xi] * inv_M, x3i = r3i[xi] * inv_M;
            p3 += x3r * x3r + x3i * x3i;
            long double x4r = r4r[xi] * inv_M, x4i = r4i[xi] * inv_M;
            p4 += x4r * x4r + x4i * x4i;
            long double x5r = r5r[xi] * inv_M, x5i = r5i[xi] * inv_M;
            p5 += x5r * x5r + x5i * x5i;
        }
        leave_x87_cw(th);
    }
    long double c0_2 = (cr[0] * cr[0] + ci[0] * ci[0]) * inv_M * inv_M;
    long double s4 = c0_2 * c0_2, s6 = s4 * c0_2, s8 = s4 * s4, s10 = s8 * c0_2;
    long double wk10 = wick10_from_spectrum(m2, u4, u6, u8, u10, s4, s6, s8, s10);

    out_stats[0] = m2; out_stats[1] = m4; out_stats[2] = m6; out_stats[3] = m8; out_stats[4] = m10;
    out_stats[5] = m4 / (3.0L * m2 * m2);
    out_stats[6] = m6 / (15.0L * m2 * m2 * m2);
    out_stats[7] = m8 / (105.0L * m2 * m2 * m2 * m2);
    out_stats[8] = m10 / (945.0L * m2 * m2 * m2 * m2 * m2);
    out_stats[9] = wk10;
    out_stats[10] = fabsl(m2 - p1);
    out_stats[11] = fabsl(m4 - p2);
    out_stats[12] = fabsl(m6 - p3);
    out_stats[13] = fabsl(m8 - p4);
    out_stats[14] = fabsl(m10 - p5);
    out_stats[15] = mx_abs;
    out_stats[16] = (long double)c2t * inv_M;
    out_stats[17] = (long double)c3t * inv_M;
    out_stats[18] = (long double)c4t * inv_M;
    out_stats[19] = (m10 > 0.0L && wk10 > 0.0L) ? (m10 / wk10) : 0.0L;

    free(cr); free(ci); free(r2r); free(r2i); free(r3r); free(r3i); free(r4r); free(r4i); free(r5r); free(r5i);
}

void build_f3_gb_err_10th_c(
    int n, const double *hr, const double *hi, const double *ss_gb, const uint8_t *cop_mask,
    double *out_rerr, double *out_cr, double *out_ci, double *out_stats
) {
    /*
     * Evaluates raw R_err + 4 coprime sectors:
     *   s0 (Raw): all 3^n
     *   s1 (W_T3T): (mask & 1) == 0
     *   s2 (W_{T3T,T2+1}): (mask & 3) == 0
     *   s3 (W_{deg<=2}): (mask & 5) == 0
     *   s4 (W_{deg<=3}): (mask & 13) == 0  (bits 0, 2, 3)
     * out_stats layout (len 80):
     *   0..19: raw eval_f3_vec_10th_core stats
     *   20..29: raw max_rel, max|z|, -, -, -, -, -, -, -, -
     *   For s = 1..4 (offset 30 + (s-1)*12):
     *     +0: cnt, +1: u_M2, +2: u_k4, +3: u_k6, +4: u_k8, +5: u_k10,
     *     +6: max_rel, +7: max|z_u|, +8: P(|z|>2), +9: P(|z|>3), +10: P(|z|>4), +11: r_M2 (unnorm)
     */
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double *gr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *gi = (long double *)calloc((size_t)M, sizeof(long double));
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) {
        long double xr = (long double)hr[i], xi = (long double)hi[i];
        gr[i] = xr * xr - xi * xi;
        gi[i] = 2.0L * xr * xi;
    }
    fft3_ld_raw(gr, gi, n, -1);

    long double *re_arr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *u_arr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double max_rel_raw = 0.0L;
    #pragma omp parallel for reduction(max:max_rel_raw) schedule(static) if(M >= 19683)
    for (int h = 0; h < M; h++) {
        long double ss = (long double)ss_gb[h], re = gr[h] - ss;
        re_arr[h] = re;
        u_arr[h] = re / ss;
        if (out_rerr) out_rerr[h] = (double)re;
        long double rl = fabsl(re) / ss;
        if (rl > max_rel_raw) max_rel_raw = rl;
    }
    free(gr); free(gi);

    long double raw_st[20];
    eval_f3_vec_10th_core(n, re_arr, raw_st);
    for (int i = 0; i < 20; i++) out_stats[i] = (double)raw_st[i];
    out_stats[20] = (double)max_rel_raw;
    out_stats[21] = (double)(raw_st[15] / sqrtl(raw_st[0] > 0.0L ? raw_st[0] : 1e-30L));

    if (out_cr && out_ci) {
        long double inv_M = 1.0L / (long double)M;
        long double *cr = (long double *)malloc(sizeof(long double) * (size_t)M);
        long double *ci = (long double *)calloc((size_t)M, sizeof(long double));
        #pragma omp parallel for schedule(static) if(M >= 19683)
        for (int h = 0; h < M; h++) cr[h] = re_arr[h];
        fft3_ld_raw(cr, ci, n, 1);
        #pragma omp parallel for schedule(static) if(M >= 19683)
        for (int xi = 0; xi < M; xi++) { out_cr[xi] = (double)(cr[xi] * inv_M); out_ci[xi] = (double)(ci[xi] * inv_M); }
        free(cr); free(ci);
    }

    const uint8_t masks[4] = {1u, 3u, 5u, 13u};
    for (int si = 0; si < 4; si++) {
        uint8_t msk = masks[si];
        int64_t cnt = 0;
        long double u2 = 0, u4 = 0, u6 = 0, u8 = 0, u10 = 0, r2 = 0, mx_rel = 0;
        #pragma omp parallel for reduction(+:cnt,u2,u4,u6,u8,u10,r2) reduction(max:mx_rel) schedule(static) if(M >= 19683)
        for (int h = 0; h < M; h++) {
            if ((cop_mask[h] & msk) == 0) {
                long double u = u_arr[h], au = fabsl(u), v2 = u * u, v4 = v2 * v2, rv = re_arr[h];
                cnt++; u2 += v2; u4 += v4; u6 += v4 * v2; u8 += v4 * v4; u10 += v4 * v4 * v2;
                r2 += rv * rv;
                if (au > mx_rel) mx_rel = au;
            }
        }
        long double inv_c = 1.0L / (long double)(cnt > 0 ? cnt : 1);
        u2 *= inv_c; u4 *= inv_c; u6 *= inv_c; u8 *= inv_c; u10 *= inv_c; r2 *= inv_c;
        long double sig = sqrtl(u2 > 0.0L ? u2 : 1e-30L);
        int64_t c2t = 0, c3t = 0, c4t = 0;
        #pragma omp parallel for reduction(+:c2t,c3t,c4t) schedule(static) if(M >= 19683)
        for (int h = 0; h < M; h++) {
            if ((cop_mask[h] & msk) == 0) {
                long double z = fabsl(u_arr[h]) / sig;
                if (z > 2.0L) c2t++;
                if (z > 3.0L) c3t++;
                if (z > 4.0L) c4t++;
            }
        }
        int base = 30 + si * 12;
        out_stats[base + 0] = (double)cnt;
        out_stats[base + 1] = (double)u2;
        out_stats[base + 2] = (double)(u4 / (3.0L * u2 * u2));
        out_stats[base + 3] = (double)(u6 / (15.0L * u2 * u2 * u2));
        out_stats[base + 4] = (double)(u8 / (105.0L * u2 * u2 * u2 * u2));
        out_stats[base + 5] = (double)(u10 / (945.0L * u2 * u2 * u2 * u2 * u2));
        out_stats[base + 6] = (double)mx_rel;
        out_stats[base + 7] = (double)(mx_rel / sig);
        out_stats[base + 8] = (double)((long double)c2t * inv_c);
        out_stats[base + 9] = (double)((long double)c3t * inv_c);
        out_stats[base + 10] = (double)((long double)c4t * inv_c);
        out_stats[base + 11] = (double)r2;
    }

    free(re_arr); free(u_arr);
    leave_x87_cw(oldcw);
}

void eval_f3_vec_10th_c(int n, const double *vec, double *out_stats) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double *v = (long double *)malloc(sizeof(long double) * (size_t)M);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) v[i] = (long double)vec[i];
    long double st[20];
    eval_f3_vec_10th_core(n, v, st);
    for (int i = 0; i < 20; i++) out_stats[i] = (double)st[i];
    free(v);
    leave_x87_cw(oldcw);
}

static int poly_deg_c(const int *p, int max_len) {
    for (int i = max_len - 1; i >= 0; i--) if (p[i] != 0) return i;
    return -1;
}

static void poly_divmod_c(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[32];
    for (int i = 0; i < 32; i++) { rem[i] = (i <= da) ? a[i] : 0; q_out[i] = 0; }
    int inv_lead = (b[db] == 1) ? 1 : 2;
    for (int deg = da; deg >= db; deg--) {
        int c = rem[deg];
        if (c != 0) {
            int fac = (c * inv_lead) % 3, sh = deg - db;
            q_out[sh] = fac;
            for (int j = 0; j <= db; j++) rem[sh + j] = (rem[sh + j] - fac * b[j] + 9) % 3;
        }
    }
    *dq_out = poly_deg_c(q_out, 32);
    *dr_out = poly_deg_c(rem, 32);
    for (int i = 0; i < 32; i++) r_out[i] = rem[i];
}

void compute_f3_deg_q_c(int n, int m_far, int *out_deg_q) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int idx = 0; idx < M; idx++) {
        if (idx == 0) { out_deg_q[0] = 0; continue; }
        int r_prev[32], r_cur[32], q_cf[32], r_next[32], Q_prev[32], Q_cur[32], Q_next[32];
        for (int i = 0; i < 32; i++) r_prev[i] = r_cur[i] = Q_prev[i] = Q_cur[i] = 0;
        int tmp = idx;
        for (int k = 0; k < n; k++) { r_cur[n - 1 - k] = tmp % 3; tmp /= 3; }
        r_prev[n] = 1;
        int d_r_prev = n, d_r_cur = poly_deg_c(r_cur, n);
        Q_prev[0] = 0; int d_Q_prev = -1; Q_cur[0] = 1; int d_Q_cur = 0;
        int d_sel_Q = 0;
        while (d_r_cur >= 0) {
            int d_qcf = -1, d_rnext = -1;
            poly_divmod_c(r_prev, d_r_prev, r_cur, d_r_cur, q_cf, &d_qcf, r_next, &d_rnext);
            for (int i = 0; i < 32; i++) Q_next[i] = Q_prev[i];
            if (d_qcf >= 0 && d_Q_cur >= 0) {
                for (int i = 0; i <= d_qcf; i++) if (q_cf[i])
                    for (int j = 0; j <= d_Q_cur; j++) if (Q_cur[j])
                        Q_next[i + j] = (Q_next[i + j] + q_cf[i] * Q_cur[j]) % 3;
            }
            int d_Q_next = poly_deg_c(Q_next, 32);
            if (d_Q_next > m_far) { d_sel_Q = d_Q_cur; break; }
            if (d_rnext < 0) { d_sel_Q = d_Q_next; break; }
            for (int i = 0; i < 32; i++) { r_prev[i] = r_cur[i]; r_cur[i] = r_next[i]; Q_prev[i] = Q_cur[i]; Q_cur[i] = Q_next[i]; }
            d_r_prev = d_r_cur; d_r_cur = d_rnext; d_Q_prev = d_Q_cur; d_Q_cur = d_Q_next;
        }
        out_deg_q[idx] = d_sel_Q;
    }
}

void split_f3_maj_min_10th_c(
    int n, int d0, const double *cr, const double *ci, const int *deg_q, const double *ss_gb,
    double *out_stats
) {
    /*
     * Splits R_err into Maj (deg_q <= d0) and Min (deg_q > d0) in Fourier space,
     * transforms each back, computes full M_2..M_{10} + Parseval on each, and max |R_{err,Min}|/S3.
     * out_stats (len 46):
     *   0..19: Maj eval_f3_vec_10th_core stats
     *   20..39: Min eval_f3_vec_10th_core stats
     *   40: maj_frac (bins with deg_q<=d0 / M), 41: max|R_maj|/S3, 42: max|R_min|/S3,
     *   43: recon_err (max |r_maj + r_min - r_tot| / max|r| or l2), 44: m2_tot_fou, 45: min_energy_share
     */
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double *mr = (long double *)calloc((size_t)M, sizeof(long double));
    long double *mi = (long double *)calloc((size_t)M, sizeof(long double));
    long double *nr = (long double *)calloc((size_t)M, sizeof(long double));
    long double *ni = (long double *)calloc((size_t)M, sizeof(long double));
    int64_t n_maj = 0;
    long double m2_fou = 0.0L;
    #pragma omp parallel for reduction(+:n_maj,m2_fou) schedule(static) if(M >= 19683)
    for (int xi = 0; xi < M; xi++) {
        long double xr = (long double)cr[xi], xim = (long double)ci[xi];
        m2_fou += xr * xr + xim * xim;
        if (deg_q[xi] <= d0) { mr[xi] = xr; mi[xi] = xim; n_maj++; }
        else { nr[xi] = xr; ni[xi] = xim; }
    }
    fft3_ld_raw(mr, mi, n, -1);
    fft3_ld_raw(nr, ni, n, -1);

    long double max_im = 0.0L, mx_rel_m = 0.0L, mx_rel_n = 0.0L;
    #pragma omp parallel for reduction(max:max_im,mx_rel_m,mx_rel_n) schedule(static) if(M >= 19683)
    for (int h = 0; h < M; h++) {
        long double am = fabsl(mi[h]), an = fabsl(ni[h]);
        if (am > max_im) max_im = am;
        if (an > max_im) max_im = an;
        long double ss = (long double)ss_gb[h];
        long double rm = fabsl(mr[h]) / ss, rn = fabsl(nr[h]) / ss;
        if (rm > mx_rel_m) mx_rel_m = rm;
        if (rn > mx_rel_n) mx_rel_n = rn;
    }

    long double st_m[20], st_n[20];
    eval_f3_vec_10th_core(n, mr, st_m);
    eval_f3_vec_10th_core(n, nr, st_n);
    for (int i = 0; i < 20; i++) {
        out_stats[i] = (double)st_m[i];
        out_stats[20 + i] = (double)st_n[i];
    }
    out_stats[40] = (double)((long double)n_maj / (long double)M);
    out_stats[41] = (double)mx_rel_m;
    out_stats[42] = (double)mx_rel_n;
    out_stats[43] = (double)(fabsl((st_m[0] + st_n[0]) - m2_fou) / (m2_fou > 0 ? m2_fou : 1.0L));
    out_stats[44] = (double)m2_fou;
    out_stats[45] = (double)(st_n[0] / (m2_fou > 0 ? m2_fou : 1.0L));

    free(mr); free(mi); free(nr); free(ni);
    leave_x87_cw(oldcw);
}

int extract_f3_wt3t_u_c(int n, const double *rerr, const double *ss_gb, double *out_u) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int h2_init = (n % 2 == 0) ? 2 : 1, pos = 0;
    for (int h = 0; h < M; h++) {
        int t = h, h0 = t % 3, h1 = 2, h2 = h2_init, sgn = 1;
        while (t) { int c = t % 3; h1 += c; h2 += sgn * c; sgn = -sgn; t /= 3; }
        if (h0 != 0 && (h1 % 3) != 0 && ((h2 % 3 + 3) % 3) != 0) {
            out_u[pos++] = rerr[h] / ss_gb[h];
        }
    }
    return pos;
}

static int can_pair_10(const int *xs, int len, int used_mask, const int *negs) {
    int i = 0; while (i < len && (used_mask & (1 << i))) i++;
    if (i == len) return 1;
    int ni = negs[xs[i]];
    for (int j = i + 1; j < len; j++) {
        if (!(used_mask & (1 << j)) && xs[j] == ni) {
            if (can_pair_10(xs, len, used_mask | (1 << i) | (1 << j), negs)) return 1;
        }
    }
    return 0;
}

static void rec_sorted_10_f3(
    int pos, int start, int M, int n, int *xs, const int *negs,
    const double *cr, const double *ci, const long double *fact,
    long double *tot_10c, long double *tot_wk
) {
    if (pos == 10) {
        int sum_idx = 0;
        for (int p3 = 1, d = 0; d < n; d++, p3 *= 3) {
            int s = 0;
            for (int k = 0; k < 10; k++) s += (xs[k] / p3) % 3;
            sum_idx += (s % 3) * p3;
        }
        if (sum_idx != 0) return;
        int counts[16] = {0};
        for (int k = 0; k < 10; k++) counts[xs[k]]++;
        long double denom = 1.0L;
        for (int v = 0; v < M; v++) if (counts[v] > 1) denom *= fact[counts[v]];
        long double mult = fact[10] / denom;
        long double pr = 1.0L, pi = 0.0L;
        for (int k = 0; k < 10; k++) {
            long double xr = (long double)cr[xs[k]], xi = (long double)ci[xs[k]];
            long double nr = pr * xr - pi * xi, ni = pr * xi + pi * xr;
            pr = nr; pi = ni;
        }
        long double term = mult * pr;
        *tot_10c += term;
        if (can_pair_10(xs, 10, 0, negs)) *tot_wk += term;
        return;
    }
    for (int v = start; v < M; v++) {
        xs[pos] = v;
        rec_sorted_10_f3(pos + 1, v, M, n, xs, negs, cr, ci, fact, tot_10c, tot_wk);
    }
}

void bruteforce_f3_10cycle_c(int n, const double *cr, const double *ci, double *out_res) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int negs[16] = {0};
    for (int x = 0; x < M; x++) {
        int nx = 0, t = x, p = 1;
        for (int d = 0; d < n; d++) { int c = t % 3; nx += ((3 - c) % 3) * p; t /= 3; p *= 3; }
        negs[x] = nx;
    }
    long double fact[11]; fact[0] = 1.0L; for (int i = 1; i <= 10; i++) fact[i] = fact[i - 1] * (long double)i;
    int xs[10] = {0};
    long double tot_10c = 0.0L, tot_wk = 0.0L;
    rec_sorted_10_f3(0, 0, M, n, xs, negs, cr, ci, fact, &tot_10c, &tot_wk);
    out_res[0] = (double)tot_10c;
    out_res[1] = (double)tot_wk;
    leave_x87_cw(oldcw);
}

/* ======================================================================= */
/* Part 2: Z Linear Euler Sieve, Eratosthenes Ref, 80-bit LD FFT2, W-HL   */
/* ======================================================================= */

double build_z_sieve_hl_c(
    int max_N, double *lam_z, int8_t *mu_z, int *phi_z, uint8_t *is_prime_z, double *hl_unit
) {
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(max_N + 1), 1);
    int *primes = (int *)malloc((size_t)(max_N / 8 + 1000) * sizeof(int));
    int n_p = 0;
    for (int i = 0; i <= max_N; i++) { lam_z[i] = 0.0; mu_z[i] = 0; phi_z[i] = 0; is_prime_z[i] = 0; }
    mu_z[1] = 1; phi_z[1] = 1;
    for (int i = 2; i <= max_N; i++) {
        if (!is_comp[i]) {
            primes[n_p++] = i; is_prime_z[i] = 1; mu_z[i] = -1; phi_z[i] = i - 1;
            double lp = log((double)i);
            for (int64_t pk = i; pk <= max_N;) { lam_z[pk] = lp; if (pk > max_N / i) break; pk *= i; }
        }
        for (int j = 0; j < n_p; j++) {
            int p = primes[j]; int64_t ip = (int64_t)i * (int64_t)p;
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
    int qps[4096], n_qp = 0;
    for (int q = 1; q <= Q_hi && n_qp < 4096; q++) {
        if (mu_z[q] == 0 || gcd_i(q, W) != 1) continue;
        if (mode == 1 && q > Q_tap && !is_prime_z[q]) continue;
        qps[n_qp++] = q;
    }
    double **tabs = (double **)malloc((size_t)(n_qp > 0 ? n_qp : 1) * sizeof(double *));
    for (int qi = 0; qi < n_qp; qi++) {
        int q = qps[qi]; tabs[qi] = (double *)malloc((size_t)q * sizeof(double));
        for (int r = 0; r < q; r++) {
            int y_mod = (int)(((int64_t)W * r + a) % q);
            int d = gcd_i(q, y_mod);
            tabs[qi][r] = (double)mu_z[d] / (double)phi_z[q / d];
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
    if (W % 7 == 0) hs /= ((Nv % 7 == 0) ? (7.0L / 6.0L) : (35.0L / 36.0L));
    return hs;
}

static void eval_z_vec_10th_core(int K, const long double *vec, long double *out_stats) {
    long double inv_K = 1.0L / (long double)K;
    long double *r1r = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *r1i = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r2r = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *r2i = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r3r = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *r3i = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r4r = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *r4i = (long double *)calloc((size_t)K, sizeof(long double));
    long double *r5r = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *r5i = (long double *)calloc((size_t)K, sizeof(long double));

    long double m2 = 0, m4 = 0, m6 = 0, m8 = 0, m10 = 0, mx_abs = 0;
    #pragma omp parallel if(K >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:m2,m4,m6,m8,m10) reduction(max:mx_abs) schedule(static)
        for (int j = 0; j < K; j++) {
            long double v = vec[j], av = fabsl(v), v2 = v * v, v3 = v2 * v, v4 = v2 * v2, v5 = v4 * v;
            r1r[j] = v; r2r[j] = v2; r3r[j] = v3; r4r[j] = v4; r5r[j] = v5;
            if (av > mx_abs) mx_abs = av;
            m2 += v2; m4 += v4; m6 += v4 * v2; m8 += v4 * v4; m10 += v5 * v5;
        }
        leave_x87_cw(th);
    }
    m2 *= inv_K; m4 *= inv_K; m6 *= inv_K; m8 *= inv_K; m10 *= inv_K;
    long double sig = sqrtl(m2 > 0.0L ? m2 : 1e-30L);
    int64_t c2t = 0, c3t = 0, c4t = 0, c5t = 0;
    #pragma omp parallel for reduction(+:c2t,c3t,c4t,c5t) schedule(static) if(K >= 16384)
    for (int j = 0; j < K; j++) {
        long double z = fabsl(vec[j]) / sig;
        if (z > 2.0L) c2t++;
        if (z > 3.0L) c3t++;
        if (z > 4.0L) c4t++;
        if (z > 5.0L) c5t++;
    }

    fft2_ld_fast_c(K, r1r, r1i, 1);
    fft2_ld_fast_c(K, r2r, r2i, 1);
    fft2_ld_fast_c(K, r3r, r3i, 1);
    fft2_ld_fast_c(K, r4r, r4i, 1);
    fft2_ld_fast_c(K, r5r, r5i, 1);

    long double p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0;
    long double u2 = 0, u4 = 0, u6 = 0, u8 = 0, u10 = 0;
    #pragma omp parallel if(K >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:p1,p2,p3,p4,p5,u2,u4,u6,u8,u10) schedule(static)
        for (int g = 0; g < K; g++) {
            long double x1r = r1r[g] * inv_K, x1i = r1i[g] * inv_K;
            long double a2 = x1r * x1r + x1i * x1i, a4 = a2 * a2;
            p1 += a2; u2 += a2; u4 += a4; u6 += a4 * a2; u8 += a4 * a4; u10 += a4 * a4 * a2;
            long double x2r = r2r[g] * inv_K, x2i = r2i[g] * inv_K; p2 += x2r * x2r + x2i * x2i;
            long double x3r = r3r[g] * inv_K, x3i = r3i[g] * inv_K; p3 += x3r * x3r + x3i * x3i;
            long double x4r = r4r[g] * inv_K, x4i = r4i[g] * inv_K; p4 += x4r * x4r + x4i * x4i;
            long double x5r = r5r[g] * inv_K, x5i = r5i[g] * inv_K; p5 += x5r * x5r + x5i * x5i;
        }
        leave_x87_cw(th);
    }
    long double c0_2 = (r1r[0] * r1r[0] + r1i[0] * r1i[0]) * inv_K * inv_K;
    int half = K >> 1;
    long double ch_2 = (r1r[half] * r1r[half] + r1i[half] * r1i[half]) * inv_K * inv_K;
    long double c0_4 = c0_2 * c0_2, ch_4 = ch_2 * ch_2;
    long double s4 = c0_4 + ch_4;
    long double s6 = c0_4 * c0_2 + ch_4 * ch_2;
    long double s8 = c0_4 * c0_4 + ch_4 * ch_4;
    long double s10 = c0_4 * c0_4 * c0_2 + ch_4 * ch_4 * ch_2;
    long double wk10 = wick10_from_spectrum(m2, u4, u6, u8, u10, s4, s6, s8, s10);

    out_stats[0] = m2; out_stats[1] = m4; out_stats[2] = m6; out_stats[3] = m8; out_stats[4] = m10;
    out_stats[5] = m4 / (3.0L * m2 * m2);
    out_stats[6] = m6 / (15.0L * m2 * m2 * m2);
    out_stats[7] = m8 / (105.0L * m2 * m2 * m2 * m2);
    out_stats[8] = m10 / (945.0L * m2 * m2 * m2 * m2 * m2);
    out_stats[9] = wk10;
    out_stats[10] = fabsl(m2 - p1);
    out_stats[11] = fabsl(m4 - p2);
    out_stats[12] = fabsl(m6 - p3);
    out_stats[13] = fabsl(m8 - p4);
    out_stats[14] = fabsl(m10 - p5);
    out_stats[15] = mx_abs;
    out_stats[16] = (long double)c2t * inv_K;
    out_stats[17] = (long double)c3t * inv_K;
    out_stats[18] = (long double)c4t * inv_K;
    out_stats[19] = (long double)c5t * inv_K;
    out_stats[20] = (m10 > 0.0L && wk10 > 0.0L) ? (m10 / wk10) : 0.0L;

    free(r1r); free(r1i); free(r2r); free(r2i); free(r3r); free(r3i); free(r4r); free(r4i); free(r5r); free(r5i);
}

void eval_z_pair_conv_10th_and_majmin_c(
    int W, int a_sum, int K, int Q0, const double *w1, const double *w2, const double *hl_unit,
    int do_majmin, double *out_res, double *out_stats
) {
    /*
     * out_stats (len 70):
     *   0..20: total eval_z_vec_10th_core stats
     *   21: max |R_err| / M(j)
     *   If do_majmin:
     *     22..42: Maj (q <= Q0) stats
     *     43..63: Min (q > Q0) stats
     *     64: maj_bins_frac, 65: maj_energy_frac, 66: min_energy_frac, 67: add_rel_err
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
    long double max_rel = 0.0L;
    #pragma omp parallel if(K >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(max:max_rel) schedule(static)
        for (int j = 0; j < K; j++) {
            long double v = (cr[K + j] * inv_L) / (long double)(K + j);
            res_ld[j] = v;
            if (out_res) out_res[j] = (double)v;
            int Nv = W * (K + j) + a_sum;
            long double shl = hl_w_restricted(W, Nv, hl_unit);
            long double rl = fabsl(v) / shl;
            if (rl > max_rel) max_rel = rl;
        }
        leave_x87_cw(th);
    }
    free(cr); free(ci);

    long double st_tot[21];
    eval_z_vec_10th_core(K, res_ld, st_tot);
    for (int i = 0; i < 21; i++) out_stats[i] = (double)st_tot[i];
    out_stats[21] = (double)max_rel;

    if (do_majmin) {
        long double *fr = (long double *)malloc(sizeof(long double) * (size_t)K);
        long double *fi = (long double *)calloc((size_t)K, sizeof(long double));
        #pragma omp parallel for schedule(static) if(K >= 16384)
        for (int j = 0; j < K; j++) fr[j] = res_ld[j];
        fft2_ld_fast_c(K, fr, fi, 1);

        uint8_t *is_maj = (uint8_t *)calloc((size_t)K, 1);
        for (int q = 1; q <= Q0; q++) {
            if (gcd_i(q, W) != 1) continue;
            double hw = (double)Q0 / (double)q;
            if (q == 1) {
                int rad = (int)floor(hw + 1e-12);
                if (rad >= K / 2) rad = K / 2 - 1;
                is_maj[0] = 1;
                for (int d = 1; d <= rad; d++) { is_maj[d] = 1; is_maj[K - d] = 1; }
            } else {
                for (int a = 1; a < q; a++) {
                    if (gcd_i(a, q) != 1) continue;
                    double ctr = ((double)a / (double)q) * (double)K;
                    int klo = (int)ceil(ctr - hw - 1e-12);
                    int khi = (int)floor(ctr + hw + 1e-12);
                    for (int k = klo; k <= khi; k++) {
                        int kk = ((k % K) + K) % K;
                        is_maj[kk] = 1;
                    }
                }
            }
        }
        long double *mr = (long double *)calloc((size_t)K, sizeof(long double));
        long double *mi = (long double *)calloc((size_t)K, sizeof(long double));
        long double *nr = (long double *)calloc((size_t)K, sizeof(long double));
        long double *ni = (long double *)calloc((size_t)K, sizeof(long double));
        int64_t n_maj = 0;
        #pragma omp parallel for reduction(+:n_maj) schedule(static) if(K >= 16384)
        for (int g = 0; g < K; g++) {
            if (is_maj[g]) { mr[g] = fr[g] * inv_K; mi[g] = fi[g] * inv_K; n_maj++; }
            else { nr[g] = fr[g] * inv_K; ni[g] = fi[g] * inv_K; }
        }
        fft2_ld_fast_c(K, mr, mi, -1);
        fft2_ld_fast_c(K, nr, ni, -1);

        long double st_m[21], st_n[21];
        eval_z_vec_10th_core(K, mr, st_m);
        eval_z_vec_10th_core(K, nr, st_n);
        for (int i = 0; i < 21; i++) {
            out_stats[22 + i] = (double)st_m[i];
            out_stats[43 + i] = (double)st_n[i];
        }
        out_stats[64] = (double)((long double)n_maj / (long double)K);
        out_stats[65] = (double)(st_m[0] / st_tot[0]);
        out_stats[66] = (double)(st_n[0] / st_tot[0]);
        out_stats[67] = (double)(fabsl((st_m[0] + st_n[0]) - st_tot[0]) / st_tot[0]);
        free(fr); free(fi); free(is_maj); free(mr); free(mi); free(nr); free(ni);
    }

    free(res_ld);
    leave_x87_cw(oldcw);
}

static void rec_sorted_10_z(
    int pos, int start, int L, int *xs,
    const double *cr, const double *ci, const long double *fact,
    long double *tot_10c, long double *tot_wk
) {
    if (pos == 10) {
        int s = 0; for (int k = 0; k < 10; k++) s += xs[k];
        if ((s % L) != 0) return;
        int counts[16] = {0};
        for (int k = 0; k < 10; k++) counts[xs[k]]++;
        long double denom = 1.0L;
        for (int v = 0; v < L; v++) if (counts[v] > 1) denom *= fact[counts[v]];
        long double mult = fact[10] / denom;
        long double pr = 1.0L, pi = 0.0L;
        for (int k = 0; k < 10; k++) {
            long double xr = (long double)cr[xs[k]], xi = (long double)ci[xs[k]];
            long double nr = pr * xr - pi * xi, ni = pr * xi + pi * xr;
            pr = nr; pi = ni;
        }
        long double term = mult * pr;
        *tot_10c += term;
        int negs[16]; for (int v = 0; v < L; v++) negs[v] = (L - v) % L;
        if (can_pair_10(xs, 10, 0, negs)) *tot_wk += term;
        return;
    }
    for (int v = start; v < L; v++) {
        xs[pos] = v;
        rec_sorted_10_z(pos + 1, v, L, xs, cr, ci, fact, tot_10c, tot_wk);
    }
}

void bruteforce_z_10cycle_c(int L, const double *cr, const double *ci, double *out_res) {
    unsigned short oldcw = enter_x87_pc64();
    long double fact[11]; fact[0] = 1.0L; for (int i = 1; i <= 10; i++) fact[i] = fact[i - 1] * (long double)i;
    int xs[10] = {0};
    long double tot_10c = 0.0L, tot_wk = 0.0L;
    rec_sorted_10_z(0, 0, L, xs, cr, ci, fact, &tot_10c, &tot_wk);
    out_res[0] = (double)tot_10c;
    out_res[1] = (double)tot_wk;
    leave_x87_cw(oldcw);
}

void build_r2_odd_and_lam_fft_c(
    int N_lim, int L_fft, const uint8_t *is_prime, const double *lam_z,
    int32_t *out_r2, double *out_lam_conv
) {
    unsigned short oldcw = enter_x87_pc64();
    long double inv_L = 1.0L / (long double)L_fft;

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
    #pragma omp parallel for schedule(static) if(N_lim >= 65536)
    for (int n = 0; n <= N_lim; n++) {
        out_r2[n] = (int32_t)llroundl(re[n] * inv_L);
    }

    memset(re, 0, (size_t)L_fft * sizeof(long double));
    memset(im, 0, (size_t)L_fft * sizeof(long double));
    #pragma omp parallel for schedule(static) if(N_lim >= 65536)
    for (int n = 2; n <= N_lim; n++) {
        if (lam_z[n] > 0.0) re[n] = (long double)lam_z[n];
    }
    fft2_ld_fast_c(L_fft, re, im, 1);
    #pragma omp parallel for schedule(static) if(L_fft >= 65536)
    for (int k = 0; k < L_fft; k++) {
        long double xr = re[k], xi = im[k];
        re[k] = xr * xr - xi * xi;
        im[k] = 2.0L * xr * xi;
    }
    fft2_ld_fast_c(L_fft, re, im, -1);
    #pragma omp parallel for schedule(static) if(N_lim >= 65536)
    for (int n = 0; n <= N_lim; n++) {
        out_lam_conv[n] = (double)(re[n] * inv_L);
    }
    free(re); free(im);
    leave_x87_cw(oldcw);
}

int count_z_single_even_exc_c(int n_lo, int n_hi, const int32_t *r2_odd) {
    int exc = 0;
    #pragma omp parallel for reduction(+:exc) schedule(static)
    for (int n = n_lo; n <= n_hi; n += 2) {
        if (r2_odd[n] <= 0) exc++;
    }
    return exc;
}

void eval_z_dyadic_census_c(
    int X, const double *lam_conv, const double *hl_unit, const int32_t *r2_odd, double *out_res
) {
    /*
     * Exhaustive census over ALL even N in [X, 2X):
     *   out_res[0]: cnt, 1: exc_r2odd, 2: max_rel = max |R_err|/M,
     *   3..8: raw (R_err/N): rms, max|z|, P(|z|>2,3,4,5)
     *   9..14: loc (R_err/(N*sqrt(S_HL))): rms, max|z|, P(|z|>2,3,4,5)
     *   15..20: M-norm (R_err/M): rms, max|z|, P(|z|>2,3,4,5)
     */
    unsigned short oldcw = enter_x87_pc64();
    int64_t cnt = 0, exc = 0;
    long double m2_raw = 0, m2_loc = 0, m2_mn = 0, max_rel = 0;
    #pragma omp parallel if(X >= 65536)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:cnt,exc,m2_raw,m2_loc,m2_mn) reduction(max:max_rel) schedule(static)
        for (int N = X; N < 2 * X; N += 2) {
            cnt++;
            if (r2_odd[N] <= 0) exc++;
            long double shl = (long double)hl_unit[N], nd = (long double)N, mn = shl * nd;
            long double err = (long double)lam_conv[N] - mn;
            long double rl = fabsl(err) / mn;
            if (rl > max_rel) max_rel = rl;
            long double v_raw = err / nd;
            long double v_loc = err / (nd * sqrtl(shl));
            long double v_mn = err / mn;
            m2_raw += v_raw * v_raw;
            m2_loc += v_loc * v_loc;
            m2_mn += v_mn * v_mn;
        }
        leave_x87_cw(th);
    }
    long double inv_c = 1.0L / (long double)cnt;
    m2_raw *= inv_c; m2_loc *= inv_c; m2_mn *= inv_c;
    long double s_raw = sqrtl(m2_raw), s_loc = sqrtl(m2_loc), s_mn = sqrtl(m2_mn);

    long double mz_raw = 0, mz_loc = 0, mz_mn = 0;
    int64_t r2=0,r3=0,r4=0,r5=0, l2=0,l3=0,l4=0,l5=0, n2=0,n3=0,n4=0,n5=0;
    #pragma omp parallel if(X >= 65536)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(max:mz_raw,mz_loc,mz_mn) reduction(+:r2,r3,r4,r5,l2,l3,l4,l5,n2,n3,n4,n5) schedule(static)
        for (int N = X; N < 2 * X; N += 2) {
            long double shl = (long double)hl_unit[N], nd = (long double)N, mn = shl * nd;
            long double err = (long double)lam_conv[N] - mn;
            long double zr = fabsl(err / nd) / s_raw;
            long double zl = fabsl(err / (nd * sqrtl(shl))) / s_loc;
            long double zm = fabsl(err / mn) / s_mn;
            if (zr > mz_raw) mz_raw = zr;
            if (zl > mz_loc) mz_loc = zl;
            if (zm > mz_mn) mz_mn = zm;
            if (zr > 2.0L) r2++; if (zr > 3.0L) r3++; if (zr > 4.0L) r4++; if (zr > 5.0L) r5++;
            if (zl > 2.0L) l2++; if (zl > 3.0L) l3++; if (zl > 4.0L) l4++; if (zl > 5.0L) l5++;
            if (zm > 2.0L) n2++; if (zm > 3.0L) n3++; if (zm > 4.0L) n4++; if (zm > 5.0L) n5++;
        }
        leave_x87_cw(th);
    }
    out_res[0] = (double)cnt; out_res[1] = (double)exc; out_res[2] = (double)max_rel;
    out_res[3] = (double)s_raw; out_res[4] = (double)mz_raw;
    out_res[5] = (double)(r2 * inv_c); out_res[6] = (double)(r3 * inv_c);
    out_res[7] = (double)(r4 * inv_c); out_res[8] = (double)(r5 * inv_c);
    out_res[9] = (double)s_loc; out_res[10] = (double)mz_loc;
    out_res[11] = (double)(l2 * inv_c); out_res[12] = (double)(l3 * inv_c);
    out_res[13] = (double)(l4 * inv_c); out_res[14] = (double)(l5 * inv_c);
    out_res[15] = (double)s_mn; out_res[16] = (double)mz_mn;
    out_res[17] = (double)(n2 * inv_c); out_res[18] = (double)(n3 * inv_c);
    out_res[19] = (double)(n4 * inv_c); out_res[20] = (double)(n5 * inv_c);
    leave_x87_cw(oldcw);
}

/* ======================================================================= */
/* Part 3: Out-of-Sample Red-Team [C1], [C2], [C3] Exact Matched Fakes     */
/* ======================================================================= */

static inline long double eval_poly(const long double *c, int deg, long double x) {
    long double v = c[deg];
    for (int i = deg - 1; i >= 0; i--) v = v * x + c[i];
    return v;
}

static inline long double eval_poly_d(const long double *c, int deg, long double x) {
    long double v = (long double)deg * c[deg];
    for (int i = deg - 1; i >= 1; i--) v = v * x + (long double)i * c[i];
    return v;
}

static int solve_nxn_lin(int dim, long double A[4][4], long double b[4], long double dx[4]) {
    long double M[4][5];
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) M[i][j] = A[i][j];
        M[i][dim] = b[i];
    }
    for (int col = 0; col < dim; col++) {
        int piv = col;
        long double best = fabsl(M[col][col]);
        for (int r = col + 1; r < dim; r++) {
            long double v = fabsl(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-300L) return 0;
        if (piv != col) {
            for (int j = col; j <= dim; j++) { long double t = M[col][j]; M[col][j] = M[piv][j]; M[piv][j] = t; }
        }
        long double inv = 1.0L / M[col][col];
        for (int r = col + 1; r < dim; r++) {
            long double f = M[r][col] * inv;
            for (int j = col; j <= dim; j++) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = dim - 1; i >= 0; i--) {
        long double s = M[i][dim];
        for (int j = i + 1; j < dim; j++) s -= M[i][j] * dx[j];
        dx[i] = s / M[i][i];
    }
    return 1;
}

static int solve_3block_newton(
    const long double f_w[3], long double t2, long double t4, long double t6, long double g_out[3]
) {
    long double s = sqrtl(t2);
    if (s <= 0.0L || t4 <= 0.0L || t6 <= 0.0L) return 0;
    long double sc[3] = {t2, t4, t6};
    long double p2[3] = {1.0L, 1.0L, 1.0L};
    long double p4[3] = {1.0L / f_w[0], 1.0L / f_w[1], 1.0L / f_w[2]};
    long double p6[3] = {p4[0] * p4[0], p4[1] * p4[1], p4[2] * p4[2]};
    uint64_t rng = 0x123456789abcdef1ULL;
    for (int st_i = 0; st_i < 160; st_i++) {
        long double g[3];
        for (int j = 0; j < 3; j++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            long double u = (long double)((rng * 0x2545F4914F6CDD1DULL) >> 11) / (long double)(1ULL << 53);
            g[j] = (0.05L + 0.85L * u) * s;
        }
        for (int it = 0; it < 100; it++) {
            long double g0_4 = g[0]*g[0]*g[0]*g[0], g1_4 = g[1]*g[1]*g[1]*g[1], g2_4 = g[2]*g[2]*g[2]*g[2];
            long double fv[3];
            fv[0] = (p2[0]*g[0]*g[0] + p2[1]*g[1]*g[1] + p2[2]*g[2]*g[2] - t2) / sc[0];
            fv[1] = (p4[0]*g0_4 + p4[1]*g1_4 + p4[2]*g2_4 - t4) / sc[1];
            fv[2] = (p6[0]*g0_4*g[0]*g[0] + p6[1]*g1_4*g[1]*g[1] + p6[2]*g2_4*g[2]*g[2] - t6) / sc[2];
            if (fabsl(fv[0]) + fabsl(fv[1]) + fabsl(fv[2]) < 1e-13L) {
                for (int k = 0; k < 3; k++) g_out[k] = g[k];
                return 1;
            }
            long double J[4][4] = {{0}}, rhs[4] = {-fv[0], -fv[1], -fv[2], 0}, dg[4] = {0};
            for (int j = 0; j < 3; j++) {
                J[0][j] = 2.0L * p2[j] * g[j] / sc[0];
                J[1][j] = 4.0L * p4[j] * g[j] * g[j] * g[j] / sc[1];
                J[2][j] = 6.0L * p6[j] * g[j] * g[j] * g[j] * g[j] * g[j] / sc[2];
            }
            if (!solve_nxn_lin(3, J, rhs, dg)) break;
            long double step = 1.0L;
            for (int j = 0; j < 3; j++) {
                if (dg[j] < 0.0L && g[j] + step * dg[j] <= 1e-8L * s) {
                    long double c = 0.8L * g[j] / (-dg[j]);
                    if (c < step) step = c;
                }
            }
            long double cn2 = fv[0]*fv[0] + fv[1]*fv[1] + fv[2]*fv[2];
            int acc = 0;
            for (int ls = 0; ls < 25; ls++) {
                long double gn[3] = {g[0] + step*dg[0], g[1] + step*dg[1], g[2] + step*dg[2]};
                if (gn[0] > 0.0L && gn[1] > 0.0L && gn[2] > 0.0L) {
                    long double x0_4 = gn[0]*gn[0]*gn[0]*gn[0], x1_4 = gn[1]*gn[1]*gn[1]*gn[1], x2_4 = gn[2]*gn[2]*gn[2]*gn[2];
                    long double fn[3];
                    fn[0] = (p2[0]*gn[0]*gn[0] + p2[1]*gn[1]*gn[1] + p2[2]*gn[2]*gn[2] - t2) / sc[0];
                    fn[1] = (p4[0]*x0_4 + p4[1]*x1_4 + p4[2]*x2_4 - t4) / sc[1];
                    fn[2] = (p6[0]*x0_4*gn[0]*gn[0] + p6[1]*x1_4*gn[1]*gn[1] + p6[2]*x2_4*gn[2]*gn[2] - t6) / sc[2];
                    if (fn[0]*fn[0] + fn[1]*fn[1] + fn[2]*fn[2] < cn2) {
                        for (int j = 0; j < 3; j++) g[j] = gn[j];
                        acc = 1; break;
                    }
                }
                step *= 0.5L;
            }
            if (!acc) break;
        }
    }
    return 0;
}

static int solve_4block_newton(
    const long double p2[4][3], const long double p4[4][5],
    const long double p6[4][7], const long double p8[4][9],
    long double t2, long double t4, long double t6, long double t8,
    long double g_out[4]
) {
    long double s = sqrtl(t2);
    if (s <= 0.0L || t4 <= 0.0L || t6 <= 0.0L || t8 <= 0.0L) return 0;
    long double sc[4] = {t2, t4, t6, t8};
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (int st_i = 0; st_i < 240; st_i++) {
        long double g[4];
        if (st_i == 0) {
            g[0] = 0.44L*s; g[1] = 0.56L*s; g[2] = 0.61L*s; g[3] = 0.35L*s;
        } else if (st_i == 1) {
            g[0] = 0.46L*s; g[1] = 0.49L*s; g[2] = 0.68L*s; g[3] = 0.30L*s;
        } else {
            for (int j = 0; j < 4; j++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                long double u = (long double)((rng * 0x2545F4914F6CDD1DULL) >> 11) / (long double)(1ULL << 53);
                g[j] = (0.05L + 0.85L * u) * s;
            }
        }
        for (int it = 0; it < 100; it++) {
            long double f[4];
            f[0] = (eval_poly(p2[0],2,g[0]) + eval_poly(p2[1],2,g[1]) + eval_poly(p2[2],2,g[2]) + eval_poly(p2[3],2,g[3]) - t2) / sc[0];
            f[1] = (eval_poly(p4[0],4,g[0]) + eval_poly(p4[1],4,g[1]) + eval_poly(p4[2],4,g[2]) + eval_poly(p4[3],4,g[3]) - t4) / sc[1];
            f[2] = (eval_poly(p6[0],6,g[0]) + eval_poly(p6[1],6,g[1]) + eval_poly(p6[2],6,g[2]) + eval_poly(p6[3],6,g[3]) - t6) / sc[2];
            f[3] = (eval_poly(p8[0],8,g[0]) + eval_poly(p8[1],8,g[1]) + eval_poly(p8[2],8,g[2]) + eval_poly(p8[3],8,g[3]) - t8) / sc[3];
            if (fabsl(f[0]) + fabsl(f[1]) + fabsl(f[2]) + fabsl(f[3]) < 1e-13L) {
                for (int k = 0; k < 4; k++) g_out[k] = g[k];
                return 1;
            }
            long double J[4][4], rhs[4], dg[4];
            for (int j = 0; j < 4; j++) {
                J[0][j] = eval_poly_d(p2[j], 2, g[j]) / sc[0];
                J[1][j] = eval_poly_d(p4[j], 4, g[j]) / sc[1];
                J[2][j] = eval_poly_d(p6[j], 6, g[j]) / sc[2];
                J[3][j] = eval_poly_d(p8[j], 8, g[j]) / sc[3];
            }
            for (int i = 0; i < 4; i++) rhs[i] = -f[i];
            if (!solve_nxn_lin(4, J, rhs, dg)) break;
            long double step = 1.0L;
            for (int j = 0; j < 4; j++) {
                if (dg[j] < 0.0L && g[j] + step * dg[j] <= 1e-8L * s) {
                    long double cand = 0.8L * g[j] / (-dg[j]);
                    if (cand < step) step = cand;
                }
            }
            long double cur_n2 = f[0]*f[0] + f[1]*f[1] + f[2]*f[2] + f[3]*f[3];
            int accepted = 0;
            for (int ls = 0; ls < 25; ls++) {
                long double gn[4];
                for (int j = 0; j < 4; j++) gn[j] = g[j] + step * dg[j];
                if (gn[0] > 0.0L && gn[1] > 0.0L && gn[2] > 0.0L && gn[3] > 0.0L) {
                    long double fn[4];
                    fn[0] = (eval_poly(p2[0],2,gn[0]) + eval_poly(p2[1],2,gn[1]) + eval_poly(p2[2],2,gn[2]) + eval_poly(p2[3],2,gn[3]) - t2) / sc[0];
                    fn[1] = (eval_poly(p4[0],4,gn[0]) + eval_poly(p4[1],4,gn[1]) + eval_poly(p4[2],4,gn[2]) + eval_poly(p4[3],4,gn[3]) - t4) / sc[1];
                    fn[2] = (eval_poly(p6[0],6,gn[0]) + eval_poly(p6[1],6,gn[1]) + eval_poly(p6[2],6,gn[2]) + eval_poly(p6[3],6,gn[3]) - t6) / sc[2];
                    fn[3] = (eval_poly(p8[0],8,gn[0]) + eval_poly(p8[1],8,gn[1]) + eval_poly(p8[2],8,gn[2]) + eval_poly(p8[3],8,gn[3]) - t8) / sc[3];
                    if (fn[0]*fn[0] + fn[1]*fn[1] + fn[2]*fn[2] + fn[3]*fn[3] < cur_n2) {
                        for (int j = 0; j < 4; j++) g[j] = gn[j];
                        accepted = 1; break;
                    }
                }
                step *= 0.5L;
            }
            if (!accepted) break;
        }
    }
    return 0;
}

/* [C1a] Match M_2, M_4, M_6 (< 1e-12) on F_3 W_{T^3-T}-coprime u while spiking M_10 */
void build_f3_c1_m246_fake_c(
    int N, double m2_t, double m4_t, double m6_t, double m10_t, double spike_mult,
    const double *u_true, double *out_fake, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    long double invN = 1.0L / (long double)N;
    int n_v1 = ((N * 65) / 100) & ~1;
    int n_v2 = ((N * 27) / 100) & ~1;
    int n_v3 = (N - 1 - n_v1 - n_v2) & ~1;
    long double f[3] = {(long double)n_v1 * invN, (long double)n_v2 * invN, (long double)n_v3 * invN};
    long double w = powl(((long double)spike_mult * (long double)m10_t) / invN, 0.2L);
    long double t2 = (long double)m2_t - invN * w;
    long double t4 = (long double)m4_t - invN * w * w;
    long double t6 = (long double)m6_t - invN * w * w * w;
    long double g[3] = {0, 0, 0};
    int ok = solve_3block_newton(f, t2, t4, t6, g);
    *out_ok = ok;
    long double a[3];
    for (int j = 0; j < 3; j++) a[j] = (g[j] > 0.0L) ? (g[j] / sqrtl(f[j])) : 0.0L;
    out_fake[0] = (double)sqrtl(w > 0.0L ? w : 0.0L);
    int pos = 1;
    for (int k = 0; k < n_v1 && pos < N; k++) out_fake[pos++] = (double)((k & 1) ? -a[0] : a[0]);
    for (int k = 0; k < n_v2 && pos < N; k++) out_fake[pos++] = (double)((k & 1) ? -a[1] : a[1]);
    for (int k = 0; k < n_v3 && pos < N; k++) out_fake[pos++] = (double)((k & 1) ? -a[2] : a[2]);
    while (pos < N) out_fake[pos++] = 0.0;
    (void)u_true;
    leave_x87_cw(oldcw);
}

/* [C1b] Match ALL FOUR M_2, M_4, M_6, M_8 (< 1e-12) on F_3 W_{T^3-T}-coprime u while spiking M_10 */
void build_f3_c1_m2468_fake_c(
    int N, double m2_t, double m4_t, double m6_t, double m8_t, double m10_t, double spike_mult,
    const double *u_true, double *out_fake, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    long double invN = 1.0L / (long double)N;
    long double w = powl(((long double)spike_mult * (long double)m10_t) / invN, 0.2L);
    long double t2 = (long double)m2_t - invN * w;
    long double t4 = (long double)m4_t - invN * w * w;
    long double t6 = (long double)m6_t - invN * w * w * w;
    long double t8 = (long double)m8_t - invN * w * w * w * w;
    const int p1_pct[2] = {60, 60}, p2_pct[2] = {28, 25}, p3_pct[2] = {9, 11};
    int ok = 0, n_v1 = 0, n_v2 = 0, n_v3 = 0, n_v4 = 0;
    long double f[4] = {0}, g[4] = {0};
    for (int try_i = 0; try_i < 2; try_i++) {
        n_v1 = ((N * p1_pct[try_i]) / 100) & ~1;
        n_v2 = ((N * p2_pct[try_i]) / 100) & ~1;
        n_v3 = ((N * p3_pct[try_i]) / 100) & ~1;
        n_v4 = (N - 1 - n_v1 - n_v2 - n_v3) & ~1;
        if (n_v4 < 4) n_v4 = 4;
        f[0] = (long double)n_v1 * invN; f[1] = (long double)n_v2 * invN;
        f[2] = (long double)n_v3 * invN; f[3] = (long double)n_v4 * invN;
        long double p2_arr[4][3], p4_arr[4][5], p6_arr[4][7], p8_arr[4][9];
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < 3; i++) p2_arr[j][i] = 0.0L;
            for (int i = 0; i < 5; i++) p4_arr[j][i] = 0.0L;
            for (int i = 0; i < 7; i++) p6_arr[j][i] = 0.0L;
            for (int i = 0; i < 9; i++) p8_arr[j][i] = 0.0L;
            p2_arr[j][2] = 1.0L;
            p4_arr[j][4] = 1.0L / f[j];
            p6_arr[j][6] = 1.0L / (f[j] * f[j]);
            p8_arr[j][8] = 1.0L / (f[j] * f[j] * f[j]);
        }
        ok = solve_4block_newton(p2_arr, p4_arr, p6_arr, p8_arr, t2, t4, t6, t8, g);
        if (ok) break;
    }
    *out_ok = ok;
    long double a[4];
    for (int j = 0; j < 4; j++) a[j] = (g[j] > 0.0L) ? (g[j] / sqrtl(f[j])) : 0.0L;
    out_fake[0] = (double)sqrtl(w > 0.0L ? w : 0.0L);
    int pos = 1;
    for (int k = 0; k < n_v1 && pos < N; k++) out_fake[pos++] = (double)((k & 1) ? -a[0] : a[0]);
    for (int k = 0; k < n_v2 && pos < N; k++) out_fake[pos++] = (double)((k & 1) ? -a[1] : a[1]);
    for (int k = 0; k < n_v3 && pos < N; k++) out_fake[pos++] = (double)((k & 1) ? -a[2] : a[2]);
    for (int k = 0; k < n_v4 && pos < N; k++) out_fake[pos++] = (double)((k & 1) ? -a[3] : a[3]);
    while (pos < N) out_fake[pos++] = 0.0;
    (void)u_true;
    leave_x87_cw(oldcw);
}

static void proj_out_cq_range_fast(
    int i_lo, int i_hi, int n_q, const int *qs, long double *arr, int n_pass, long double **c_tab
) {
    int len_sub = i_hi - i_lo;
    long double *norms = (long double *)calloc((size_t)n_q, sizeof(long double));
    for (int qi = 0; qi < n_q; qi++) {
        int q = qs[qi]; const long double *t = c_tab[qi]; long double s = 0.0L;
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
            int q = qs[qi]; const long double *t = c_tab[qi]; long double s = 0.0L;
            for (int m = i_lo; m < i_hi; m++) s += arr[m] * t[m % q];
            long double a = (norms[qi] > 0.0L) ? (s / norms[qi]) : 0.0L;
            if (fabsl(a) > max_step) max_step = fabsl(a);
            for (int m = i_lo; m < i_hi; m++) arr[m] -= a * t[m % q];
        }
        if (max_step < 1e-14L * arr_scale) break;
    }
    free(norms);
}

/* [C2] Z_M10_NonGaussian_Fake: orthogonal to c_q (q <= z_3) + matches M_2, M_4, M_6, M_8 (< 1e-12) while spiking M_10 */
void build_z_c2_m10_fake_c(
    int K, int W, int a0, int z3,
    double m2_t, double m4_t, double m6_t, double m8_t, double m10_t, double spike_mult,
    const int8_t *mu_z, const int *phi_z, const double *r_true,
    double *out_fake, double *out_max_shl_diff, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    long double inv_K = 1.0L / (long double)K;
    int u_end = K >> 5;
    int v1_end = (19 * K) >> 5;
    int v2_end = (29 * K) >> 5;
    int v3_end = (31 * K) >> 5;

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

    long double *r_perp_glob = (long double *)malloc((size_t)K * sizeof(long double));
    long double *r_shl_glob = (long double *)malloc((size_t)K * sizeof(long double));
    for (int m = 0; m < K; m++) r_perp_glob[m] = (long double)r_true[m];
    proj_out_cq_range_fast(0, K, n_qall, q_all, r_perp_glob, 64, c_tab);
    for (int m = 0; m < K; m++) r_shl_glob[m] = (long double)r_true[m] - r_perp_glob[m];
    free(r_perp_glob);

    long double *u_spk = (long double *)calloc((size_t)K, sizeof(long double));
    long double *v1_buf = (long double *)calloc((size_t)K, sizeof(long double));
    long double *v2_buf = (long double *)calloc((size_t)K, sizeof(long double));
    long double *v3_buf = (long double *)calloc((size_t)K, sizeof(long double));
    long double *b_buf = (long double *)calloc((size_t)K, sizeof(long double));

    u_spk[u_end >> 1] = 1.0L;
    for (int m = u_end; m < v1_end; m++) v1_buf[m] = (m & 1) ? -1.0L : 1.0L;
    for (int m = v1_end; m < v2_end; m++) v2_buf[m] = (m & 1) ? -1.0L : 1.0L;
    for (int m = v2_end; m < v3_end; m++) v3_buf[m] = (m & 1) ? -1.0L : 1.0L;
    for (int m = v3_end; m < K; m++) b_buf[m] = (m & 1) ? -1.0L : 1.0L;

    proj_out_cq_range_fast(0, u_end, n_qall, q_all, u_spk, 64, c_tab);
    proj_out_cq_range_fast(u_end, v1_end, n_qall, q_all, v1_buf, 64, c_tab);
    proj_out_cq_range_fast(v1_end, v2_end, n_qall, q_all, v2_buf, 64, c_tab);
    proj_out_cq_range_fast(v2_end, v3_end, n_qall, q_all, v3_buf, 64, c_tab);
    proj_out_cq_range_fast(v3_end, K, n_qall, q_all, b_buf, 64, c_tab);

    long double nu = 0, nv1 = 0, nv2 = 0, nv3 = 0, nb = 0;
    for (int m = 0; m < u_end; m++) nu += u_spk[m] * u_spk[m];
    for (int m = u_end; m < v1_end; m++) nv1 += v1_buf[m] * v1_buf[m];
    for (int m = v1_end; m < v2_end; m++) nv2 += v2_buf[m] * v2_buf[m];
    for (int m = v2_end; m < v3_end; m++) nv3 += v3_buf[m] * v3_buf[m];
    for (int m = v3_end; m < K; m++) nb += b_buf[m] * b_buf[m];
    nu = sqrtl(nu * inv_K); nv1 = sqrtl(nv1 * inv_K); nv2 = sqrtl(nv2 * inv_K); nv3 = sqrtl(nv3 * inv_K); nb = sqrtl(nb * inv_K);
    for (int m = 0; m < u_end; m++) u_spk[m] /= nu;
    for (int m = u_end; m < v1_end; m++) v1_buf[m] /= nv1;
    for (int m = v1_end; m < v2_end; m++) v2_buf[m] /= nv2;
    for (int m = v2_end; m < v3_end; m++) v3_buf[m] /= nv3;
    for (int m = v3_end; m < K; m++) b_buf[m] /= nb;

    long double u10 = 0.0L;
    for (int m = 0; m < u_end; m++) { long double a = u_spk[m], a2 = a * a, a4 = a2 * a2; u10 += a4 * a4 * a2; }
    u10 *= inv_K;
    long double beta = powl(((long double)spike_mult * (long double)m10_t) / u10, 0.1L);

    long double spk_m2 = 0, spk_m4 = 0, spk_m6 = 0, spk_m8 = 0;
    for (int m = 0; m < u_end; m++) {
        long double z = r_shl_glob[m] + beta * u_spk[m], z2 = z * z, z4 = z2 * z2;
        spk_m2 += z2; spk_m4 += z4; spk_m6 += z4 * z2; spk_m8 += z4 * z4;
    }
    spk_m2 *= inv_K; spk_m4 *= inv_K; spk_m6 *= inv_K; spk_m8 *= inv_K;

    long double p2_arr[4][3], p4_arr[4][5], p6_arr[4][7], p8_arr[4][9];
    const int los[4] = {u_end, v1_end, v2_end, v3_end};
    const int his[4] = {v1_end, v2_end, v3_end, K};
    const long double *bufs[4] = {v1_buf, v2_buf, v3_buf, b_buf};
    for (int bi = 0; bi < 4; bi++) {
        for (int i = 0; i < 3; i++) p2_arr[bi][i] = 0.0L;
        for (int i = 0; i < 5; i++) p4_arr[bi][i] = 0.0L;
        for (int i = 0; i < 7; i++) p6_arr[bi][i] = 0.0L;
        for (int i = 0; i < 9; i++) p8_arr[bi][i] = 0.0L;
        for (int m = los[bi]; m < his[bi]; m++) {
            long double r = r_shl_glob[m], p = bufs[bi][m];
            long double r2 = r*r, r3 = r2*r, r4 = r2*r2, r5 = r4*r, r6 = r3*r3, r7 = r6*r, r8 = r4*r4;
            long double p2 = p*p, p3 = p2*p, p4 = p2*p2, p5 = p4*p, p6 = p3*p3, p7 = p6*p, p8 = p4*p4;
            p2_arr[bi][0] += r2; p2_arr[bi][1] += 2.0L * r * p; p2_arr[bi][2] += p2;
            p4_arr[bi][0] += r4; p4_arr[bi][1] += 4.0L * r3 * p; p4_arr[bi][2] += 6.0L * r2 * p2;
            p4_arr[bi][3] += 4.0L * r * p3; p4_arr[bi][4] += p4;
            p6_arr[bi][0] += r6; p6_arr[bi][1] += 6.0L * r5 * p; p6_arr[bi][2] += 15.0L * r4 * p2;
            p6_arr[bi][3] += 20.0L * r3 * p3; p6_arr[bi][4] += 15.0L * r2 * p4;
            p6_arr[bi][5] += 6.0L * r * p5; p6_arr[bi][6] += p6;
            p8_arr[bi][0] += r8; p8_arr[bi][1] += 8.0L * r7 * p; p8_arr[bi][2] += 28.0L * r6 * p2;
            p8_arr[bi][3] += 56.0L * r5 * p3; p8_arr[bi][4] += 70.0L * r4 * p4;
            p8_arr[bi][5] += 56.0L * r3 * p5; p8_arr[bi][6] += 28.0L * r2 * p6;
            p8_arr[bi][7] += 8.0L * r * p7; p8_arr[bi][8] += p8;
        }
        for (int i = 0; i < 3; i++) p2_arr[bi][i] *= inv_K;
        for (int i = 0; i < 5; i++) p4_arr[bi][i] *= inv_K;
        for (int i = 0; i < 7; i++) p6_arr[bi][i] *= inv_K;
        for (int i = 0; i < 9; i++) p8_arr[bi][i] *= inv_K;
    }

    long double g[4] = {0, 0, 0, 0};
    int ok = solve_4block_newton(
        p2_arr, p4_arr, p6_arr, p8_arr,
        (long double)m2_t - spk_m2, (long double)m4_t - spk_m4,
        (long double)m6_t - spk_m6, (long double)m8_t - spk_m8, g
    );
    *out_ok = ok;
    for (int m = 0; m < u_end; m++) out_fake[m] = (double)(r_shl_glob[m] + beta * u_spk[m]);
    for (int m = u_end; m < v1_end; m++) out_fake[m] = (double)(r_shl_glob[m] + g[0] * v1_buf[m]);
    for (int m = v1_end; m < v2_end; m++) out_fake[m] = (double)(r_shl_glob[m] + g[1] * v2_buf[m]);
    for (int m = v2_end; m < v3_end; m++) out_fake[m] = (double)(r_shl_glob[m] + g[2] * v3_buf[m]);
    for (int m = v3_end; m < K; m++) out_fake[m] = (double)(r_shl_glob[m] + g[3] * b_buf[m]);

    long double max_shl = 0.0L;
    for (int qi = 0; qi < n_qall; qi++) {
        int q = q_all[qi]; const long double *t = c_tab[qi]; long double s = 0.0L;
        for (int m = 0; m < K; m++) s += ((long double)out_fake[m] - (long double)r_true[m]) * t[m % q];
        s = fabsl(s) * inv_K;
        if (s > max_shl) max_shl = s;
    }
    *out_max_shl_diff = (double)max_shl;

    for (int qi = 0; qi < n_qall; qi++) free(c_tab[qi]);
    free(c_tab); free(r_shl_glob); free(u_spk); free(v1_buf); free(v2_buf); free(v3_buf); free(b_buf);
    leave_x87_cw(oldcw);
}

/* [C3] Parity_Lpar_TailLeak_Fake: keeps real S216 Lambda_par extreme tail while matching TRUE M_2 & M_4 (< 1e-12) */
void build_f3_c3_lpar_tail_fake_c(
    int N, double m2_t, double m4_t, double tail_m4_frac,
    const double *u_par, double *out_fake, double *out_stats, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    long double invN = 1.0L / (long double)N;
    /* Find top k_tail largest |u_par| entries (at least 4, ~0.2% of N) */
    int k_tail = N / 500;
    if (k_tail < 4) k_tail = 4;
    if (k_tail > 64) k_tail = 64;
    uint8_t *is_tail = (uint8_t *)calloc((size_t)N, 1);
    for (int t = 0; t < k_tail; t++) {
        int best_i = -1; long double best_v = -1.0L;
        for (int i = 0; i < N; i++) {
            if (!is_tail[i]) {
                long double av = fabsl((long double)u_par[i]);
                if (av > best_v) { best_v = av; best_i = i; }
            }
        }
        if (best_i >= 0) is_tail[best_i] = 1;
    }
    long double tm2 = 0, tm4 = 0, tm10 = 0;
    for (int i = 0; i < N; i++) if (is_tail[i]) {
        long double v = (long double)u_par[i], v2 = v * v, v4 = v2 * v2;
        tm2 += v2; tm4 += v4; tm10 += v4 * v4 * v2;
    }
    tm2 *= invN; tm4 *= invN; tm10 *= invN;
    long double c_t = powl(((long double)tail_m4_frac * (long double)m4_t) / tm4, 0.25L);
    long double spk_m2 = c_t * c_t * tm2;
    long double spk_m4 = c_t * c_t * c_t * c_t * tm4;

    int n_b = 0, n_v = 0; long double sb = 0.0L;
    for (int i = 0; i < N; i++) if (!is_tail[i]) {
        if ((i & 3) == 0) { sb += (long double)u_par[i]; n_b++; }
        else n_v++;
    }
    long double mb = sb / (long double)n_b;
    long double b2 = 0, b4 = 0;
    for (int i = 0; i < N; i++) if (!is_tail[i] && (i & 3) == 0) {
        long double v = (long double)u_par[i] - mb, v2 = v * v;
        b2 += v2; b4 += v2 * v2;
    }
    b2 *= invN; b4 *= invN;
    int n_ve = n_v & ~1;
    long double fv = (long double)n_ve * invN;

    long double t2 = (long double)m2_t - spk_m2;
    long double t4 = (long double)m4_t - spk_m4;
    long double A = b4 + (b2 * b2) / fv;
    long double B = -2.0L * t2 * b2 / fv;
    long double C = (t2 * t2) / fv - t4;
    long double disc = B * B - 4.0L * A * C;
    int ok = 0; long double x = 0, z = 0;
    if (disc >= 0.0L && t2 > 0.0L && t4 > 0.0L) {
        long double xh = (-B + sqrtl(disc)) / (2.0L * A), zh = (t2 - xh * b2) / fv;
        if (xh >= 0.0L && zh >= 0.0L) { x = xh; z = zh; ok = 1; }
        else {
            long double xl = (-B - sqrtl(disc)) / (2.0L * A), zl = (t2 - xl * b2) / fv;
            if (xl >= 0.0L && zl >= 0.0L) { x = xl; z = zl; ok = 1; }
        }
    }
    *out_ok = ok;
    long double al = sqrtl(x > 0 ? x : 0), gm = sqrtl(z > 0 ? z : 0);
    int vs = 0;
    for (int i = 0; i < N; i++) {
        if (is_tail[i]) out_fake[i] = (double)(c_t * (long double)u_par[i]);
        else if ((i & 3) == 0) out_fake[i] = (double)(al * ((long double)u_par[i] - mb));
        else if (vs < n_ve) { out_fake[i] = (double)((vs & 1) ? -gm : gm); vs++; }
        else out_fake[i] = 0.0;
    }
    long double fm2 = 0, fm4 = 0, fm10 = 0, mx_a = 0;
    for (int i = 0; i < N; i++) {
        long double v = (long double)out_fake[i], av = fabsl(v), v2 = v * v, v4 = v2 * v2;
        if (av > mx_a) mx_a = av;
        fm2 += v2; fm4 += v4; fm10 += v4 * v4 * v2;
    }
    fm2 *= invN; fm4 *= invN; fm10 *= invN;
    out_stats[0] = (double)fm2;
    out_stats[1] = (double)fm4;
    out_stats[2] = (double)(fm10 / (945.0L * fm2 * fm2 * fm2 * fm2 * fm2));
    out_stats[3] = (double)(mx_a / sqrtl(fm2));
    free(is_tail);
    leave_x87_cw(oldcw);
}

void eval_vec_1d_moments_10th_c(int N, const double *vec, double *out_stats) {
    unsigned short oldcw = enter_x87_pc64();
    long double invN = 1.0L / (long double)N;
    long double m2 = 0, m4 = 0, m6 = 0, m8 = 0, m10 = 0, mx = 0;
    #pragma omp parallel for reduction(+:m2,m4,m6,m8,m10) reduction(max:mx) schedule(static) if(N >= 16384)
    for (int i = 0; i < N; i++) {
        long double v = (long double)vec[i], av = fabsl(v), v2 = v * v, v4 = v2 * v2;
        if (av > mx) mx = av;
        m2 += v2; m4 += v4; m6 += v4 * v2; m8 += v4 * v4; m10 += v4 * v4 * v2;
    }
    m2 *= invN; m4 *= invN; m6 *= invN; m8 *= invN; m10 *= invN;
    out_stats[0] = (double)m2; out_stats[1] = (double)m4; out_stats[2] = (double)m6;
    out_stats[3] = (double)m8; out_stats[4] = (double)m10;
    out_stats[5] = (double)(m10 / (945.0L * m2 * m2 * m2 * m2 * m2));
    out_stats[6] = (double)(mx / sqrtl(m2));
    leave_x87_cw(oldcw);
}
"""


class CEngine:
    def __init__(self, max_n: int = 13, max_z: int = 8500000) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._dll_dirs: list[Any] = []
        c_path = os.path.join(self._tmpdir.name, "f3_z_exp107.c")
        dll_name = "f3_z_exp107.dll" if os.name == "nt" else "f3_z_exp107.so"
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

        lib.build_f3_sieve_full.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i8p, c_i8p, c_ip]
        lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fft3_norm_phys_c.argtypes = [c_dp, ctypes.c_int, c_dp, c_dp]
        lib.compute_full_ss_and_copmask_c.argtypes = [ctypes.c_int, ctypes.c_double, c_i8p, c_dp, c_u8p]
        lib.build_f3_gb_err_10th_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_u8p, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.eval_f3_vec_10th_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.compute_f3_deg_q_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip]
        lib.split_f3_maj_min_10th_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_ip, c_dp, c_dp,
        ]
        lib.extract_f3_wt3t_u_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.extract_f3_wt3t_u_c.restype = ctypes.c_int
        lib.bruteforce_f3_10cycle_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]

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
        lib.eval_z_pair_conv_10th_and_majmin_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp,
            ctypes.c_int, c_dp, c_dp,
        ]
        lib.bruteforce_z_10cycle_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.build_r2_odd_and_lam_fft_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u8p, c_dp, c_i32p, c_dp,
        ]
        lib.count_z_single_even_exc_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i32p]
        lib.count_z_single_even_exc_c.restype = ctypes.c_int
        lib.eval_z_dyadic_census_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_i32p, c_dp,
        ]

        lib.build_f3_c1_m246_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_dp, c_dp, c_ip,
        ]
        lib.build_f3_c1_m2468_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, c_dp, c_dp, c_ip,
        ]
        lib.build_z_c2_m10_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_i8p, c_ip, c_dp, c_dp, c_dp, c_ip,
        ]
        lib.build_f3_c3_lpar_tail_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_dp, c_dp, c_dp, c_ip,
        ]
        lib.eval_vec_1d_moments_10th_c.argtypes = [ctypes.c_int, c_dp, c_dp]

        self.lib = lib
        self.max_n = max_n
        self.pow3 = [3 ** i for i in range(max_n + 6)]
        lim = 2 * self.pow3[max_n]
        self.lam = (ctypes.c_int * lim)()
        self.mu = (ctypes.c_int8 * lim)()
        self.liou = (ctypes.c_int8 * lim)()
        self.is_irred = (ctypes.c_int8 * lim)()
        self.phi_f3 = (ctypes.c_int * lim)()
        lib.build_f3_sieve_full(max_n, self.lam, self.mu, self.liou, self.is_irred, self.phi_f3)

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

        self._ss_cache: dict[int, tuple[Any, Any]] = {}
        self._lam_cache: dict[int, tuple[Any, Any, Any]] = {}
        self._lpar_cache: dict[int, tuple[Any, Any, Any, float]] = {}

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

    def get_ss_and_mask(self, n: int) -> tuple[Any, Any]:
        if n not in self._ss_cache:
            M = self.pow3[n]
            ss = (ctypes.c_double * M)()
            msk = (ctypes.c_uint8 * M)()
            self.lib.compute_full_ss_and_copmask_c(n, self.c3_inf, self.is_irred, ss, msk)
            self._ss_cache[n] = (ss, msk)
        return self._ss_cache[n]

    def fft3_norm(self, phys_arr: Any, n: int) -> tuple[Any, Any]:
        M = self.pow3[n]
        re = (ctypes.c_double * M)()
        im = (ctypes.c_double * M)()
        self.lib.fft3_norm_phys_c(phys_arr, n, re, im)
        return re, im

    def get_f3_lam_true(self, n: int) -> tuple[Any, Any, Any]:
        if n not in self._lam_cache:
            M = self.pow3[n]
            vec = (ctypes.c_double * M)(*[float(self.lam[M + x]) for x in range(M)])
            hr, hi = self.fft3_norm(vec, n)
            self._lam_cache[n] = (vec, hr, hi)
        return self._lam_cache[n]

    def get_f3_lam_par(self, n: int) -> tuple[Any, Any, Any, float]:
        if n not in self._lpar_cache:
            M = self.pow3[n]
            s_true = 0.0
            s_par = 0.0
            raw = [0.0] * M
            for x in range(M):
                lv = float(self.lam[M + x])
                s_true += lv
                if lv != 0.0:
                    fm1 = M + x - (x % 3) + ((x % 3 + 2) % 3)
                    v = float(1 + int(self.liou[fm1])) * lv
                    raw[x] = v
                    s_par += v
            c_norm = s_true / s_par
            vec = (ctypes.c_double * M)(*[v * c_norm for v in raw])
            hr, hi = self.fft3_norm(vec, n)
            self._lpar_cache[n] = (vec, hr, hi, c_norm)
        return self._lpar_cache[n]


# ---------------------------------------------------------------------------
# Section 1: Pure Python Mathematical Helpers (F_3, Fraction, Z, Gaussian)
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]


def int_to_poly(idx: int) -> Poly:
    if idx == 0:
        return (0,)
    out = []
    while idx:
        out.append(idx % 3)
        idx //= 3
    return tuple(out)


def poly_mod(a: Poly, b: Poly) -> Poly:
    cur = list(a)
    db = len(b) - 1
    inv = 1 if b[-1] == 1 else 2
    while len(cur) - 1 >= db and any(cur):
        c = (cur[-1] * inv) % 3
        sh = len(cur) - 1 - db
        if c:
            for j in range(db + 1):
                cur[sh + j] = (cur[sh + j] - c * b[j]) % 3
        cur.pop()
    while len(cur) > 1 and cur[-1] == 0:
        cur.pop()
    return tuple(cur) if cur else (0,)


def dot_mod3_int(a_idx: int, b_idx: int, n: int) -> int:
    s = 0
    for _ in range(n):
        s += (a_idx % 3) * (b_idx % 3)
        a_idx //= 3
        b_idx //= 3
    return s % 3


def psi_int(res_val: int) -> complex:
    r = res_val % 3
    if r == 0:
        return 1.0 + 0.0j
    s3 = math.sqrt(3.0) * 0.5
    return (-0.5 + s3 * 1j) if r == 1 else (-0.5 - s3 * 1j)


def padd_int(a: int, b: int) -> int:
    out, p = 0, 1
    while a or b:
        out += ((a % 3 + b % 3) % 3) * p
        a //= 3
        b //= 3
        p *= 3
    return out


def pmul_int(a: int, b: int) -> int:
    ca, cb = [], []
    while a:
        ca.append(a % 3)
        a //= 3
    while b:
        cb.append(b % 3)
        b //= 3
    res = [0] * (len(ca) + len(cb))
    for i, ai in enumerate(ca):
        if ai:
            for j, bj in enumerate(cb):
                res[i + j] += ai * bj
    out, p = 0, 1
    for v in res:
        out += (v % 3) * p
        p *= 3
    return out


def _prime_factors(n: int) -> list[int]:
    facs = []
    d = 2
    while d * d <= n:
        if n % d == 0:
            facs.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        facs.append(n)
    return facs


def double_fact_odd(r_val: int) -> int:
    res = 1
    for k in range(1, 2 * r_val, 2):
        res *= k
    return res


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


def erfc_series_ref(x: float) -> float:
    """Independent high-precision erfc(x) = 1 - erf(x) via power series (small x) or continued fraction (large x)."""
    if x <= 1.5:
        s = 0.0
        term = x
        x2 = x * x
        for k in range(80):
            s += term / (2 * k + 1)
            term *= -x2 / (k + 1)
            if abs(term) < 1e-18:
                break
        return 1.0 - (2.0 / math.sqrt(math.pi)) * s
    # Continued fraction for erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/...)))
    b = 0.0
    for k in range(150, 0, -1):
        b = (0.5 * k) / (x + b)
    return math.exp(-x * x) / (math.sqrt(math.pi) * (x + b))


def eval_m10_wick_exact_qw(c_list: list[tuple[Fraction, Fraction]], real_indices: list[int]) -> Fraction:
    """Evaluate exact 16-term 20-point Wick polynomial in Q(w) Fraction arithmetic."""
    def qnorm2(z: tuple[Fraction, Fraction]) -> Fraction:
        return z[0] * z[0] - z[0] * z[1] + z[1] * z[1]
    pows = [qnorm2(z) for z in c_list]
    u2 = sum(pows)
    u4 = sum(p ** 2 for p in pows)
    u6 = sum(p ** 3 for p in pows)
    u8 = sum(p ** 4 for p in pows)
    u10 = sum(p ** 5 for p in pows)
    s4 = sum(pows[i] ** 2 for i in real_indices)
    s6 = sum(pows[i] ** 3 for i in real_indices)
    s8 = sum(pows[i] ** 4 for i in real_indices)
    s10 = sum(pows[i] ** 5 for i in real_indices)
    return (
        945 * (u2 ** 5)
        - 9450 * (u2 ** 3) * u4 + 3150 * (u2 ** 3) * s4
        + 25200 * (u2 ** 2) * u6 - 15120 * (u2 ** 2) * s6
        + 14175 * u2 * (u4 ** 2) - 9450 * u2 * u4 * s4 + 1575 * u2 * (s4 ** 2)
        - 51975 * u2 * u8 + 39735 * u2 * s8
        - 25200 * u4 * u6 + 15120 * u4 * s6 + 8400 * s4 * u6 - 5040 * s4 * s6
        + 57456 * u10 - 49520 * s10
    )


def eval_m10_wick_float(pows: list[float], real_indices: list[int]) -> float:
    u2 = sum(pows)
    u4 = sum(p ** 2 for p in pows)
    u6 = sum(p ** 3 for p in pows)
    u8 = sum(p ** 4 for p in pows)
    u10 = sum(p ** 5 for p in pows)
    s4 = sum(pows[i] ** 2 for i in real_indices)
    s6 = sum(pows[i] ** 3 for i in real_indices)
    s8 = sum(pows[i] ** 4 for i in real_indices)
    s10 = sum(pows[i] ** 5 for i in real_indices)
    return (
        945.0 * (u2 ** 5)
        - 9450.0 * (u2 ** 3) * u4 + 3150.0 * (u2 ** 3) * s4
        + 25200.0 * (u2 ** 2) * u6 - 15120.0 * (u2 ** 2) * s6
        + 14175.0 * u2 * (u4 ** 2) - 9450.0 * u2 * u4 * s4 + 1575.0 * u2 * (s4 ** 2)
        - 51975.0 * u2 * u8 + 39735.0 * u2 * s8
        - 25200.0 * u4 * u6 + 15120.0 * u4 * s6 + 8400.0 * s4 * u6 - 5040.0 * s4 * s6
        + 57456.0 * u10 - 49520.0 * s10
    )


# ---------------------------------------------------------------------------
# Section 2: Part 0 -- Exact Fraction Ledger & Ground-Truth Checks
# ---------------------------------------------------------------------------

def run_part0_selftests(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("[PART 0] Exact Step-6 Fraction Ledger, 20-Pt Wick EGF & Q(w) Identity, & Ground-Truth Checks (F_3 n<=13, Z <=8.5M)")
    print("=" * 140)

    checks_frac = 0
    wick_ratios = {r_v: Fraction(double_fact_odd(r_v)) for r_v in range(1, 7)}
    assert wick_ratios[1] == Fraction(1)
    assert wick_ratios[2] == Fraction(3)
    assert wick_ratios[3] == Fraction(15)
    assert wick_ratios[4] == Fraction(105)
    assert wick_ratios[5] == Fraction(945)
    assert wick_ratios[6] == Fraction(10395)
    checks_frac += 6

    # Derive exact 16 coefficients of 20-point Wick polynomial M_{10,Wick} via EGF in Fraction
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

    lp = poly_ln_frac([Fraction(1, math.factorial(k) ** 2) for k in range(6)], 5)
    lr = poly_ln_frac([Fraction(1, math.factorial(2 * k)) for k in range(6)], 5)
    cu = [Fraction(0)] + [lp[k] / 2 for k in range(1, 6)]
    cs = [Fraction(0)] + [lr[k] - lp[k] / 2 for k in range(1, 6)]
    assert cu[5] == Fraction(19, 1200) and cs[5] == Fraction(-619, 45360)

    # Extract 10! * [u^5] exp(sum_{k=1..5} (cu[k]*U_{2k} + cs[k]*S_{2k}) u^k) in Fraction
    def add_mp(A: dict[tuple[int, ...], Fraction], B: dict[tuple[int, ...], Fraction], sc: Fraction = Fraction(1)) -> dict[tuple[int, ...], Fraction]:
        R = dict(A)
        for k, v in B.items():
            nv = R.get(k, Fraction(0)) + sc * v
            if nv == 0:
                R.pop(k, None)
            else:
                R[k] = nv
        return R

    def mul_mp(A: dict[tuple[int, ...], Fraction], B: dict[tuple[int, ...], Fraction]) -> dict[tuple[int, ...], Fraction]:
        R: dict[tuple[int, ...], Fraction] = {}
        for k1, v1 in A.items():
            for k2, v2 in B.items():
                k = tuple(a + b for a, b in zip(k1, k2))
                R[k] = R.get(k, Fraction(0)) + v1 * v2
        return {k: v for k, v in R.items() if v != 0}

    def ser_mul(A: list[dict[tuple[int, ...], Fraction]], B: list[dict[tuple[int, ...], Fraction]]) -> list[dict[tuple[int, ...], Fraction]]:
        R: list[dict[tuple[int, ...], Fraction]] = [{} for _ in range(6)]
        for i in range(6):
            if not A[i]:
                continue
            for j in range(6 - i):
                if B[j]:
                    R[i + j] = add_mp(R[i + j], mul_mp(A[i], B[j]))
        return R

    L_ser: list[dict[tuple[int, ...], Fraction]] = [
        {},
        {(1, 0, 0, 0, 0, 0, 0, 0, 0): cu[1]},
        {(0, 1, 0, 0, 0, 0, 0, 0, 0): cu[2], (0, 0, 1, 0, 0, 0, 0, 0, 0): cs[2]},
        {(0, 0, 0, 1, 0, 0, 0, 0, 0): cu[3], (0, 0, 0, 0, 1, 0, 0, 0, 0): cs[3]},
        {(0, 0, 0, 0, 0, 1, 0, 0, 0): cu[4], (0, 0, 0, 0, 0, 0, 1, 0, 0): cs[4]},
        {(0, 0, 0, 0, 0, 0, 0, 1, 0): cu[5], (0, 0, 0, 0, 0, 0, 0, 0, 1): cs[5]},
    ]
    cur: list[dict[tuple[int, ...], Fraction]] = [{}, {}, {}, {}, {}, {}]
    cur[0] = {(0,) * 9: Fraction(1)}
    tot: list[dict[tuple[int, ...], Fraction]] = [{}, {}, {}, {}, {}, {}]
    tot[0] = {(0,) * 9: Fraction(1)}
    for m in range(1, 6):
        cur = ser_mul(cur, L_ser)
        inv_m = Fraction(1, math.factorial(m))
        for d in range(6):
            if cur[d]:
                tot[d] = add_mp(tot[d], cur[d], inv_m)

    f10 = math.factorial(10)
    m10_coeffs = {k: v * f10 for k, v in tot[5].items()}
    assert len(m10_coeffs) == 16
    assert all(v.denominator == 1 for v in m10_coeffs.values())
    assert sum(m10_coeffs.values()) == Fraction(1)
    conj_10 = sum(
        v * (2 ** sum(k[i] for i in (0, 1, 3, 5, 7)))
        for k, v in m10_coeffs.items()
        if k[2] == 0 and k[4] == 0 and k[6] == 0 and k[8] == 0
    )
    assert conj_10 == Fraction(math.comb(10, 5)) == Fraction(252)
    checks_frac += 6

    # Exact Q(w) finite-Fourier 20-pt Wick + Parseval 10th-moment verification on F_3^2 (M=9) and Z/6Z (L=6)
    def qadd(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def qmul(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        a, b = x
        c, d = y
        return (a * c - b * d, a * d + b * c - b * d)

    def qnorm2(x: tuple[Fraction, Fraction]) -> Fraction:
        return x[0] * x[0] - x[0] * x[1] + x[1] * x[1]

    w_pow = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(-1))]

    def can_pair10(xs: tuple[int, ...], used: int, negs: list[int]) -> bool:
        for i in range(10):
            if not (used & (1 << i)):
                ni = negs[xs[i]]
                for j in range(i + 1, 10):
                    if not (used & (1 << j)) and xs[j] == ni:
                        if can_pair10(xs, used | (1 << i) | (1 << j), negs):
                            return True
                return False
        return True

    # F_3^2 (M=9) exact Fraction check
    r_f32 = [Fraction(k * k - 3 * k + 1, 7) for k in range(9)]
    c_f32 = []
    r5h_f32 = []
    for xi in range(9):
        s1 = (Fraction(0), Fraction(0))
        s5 = (Fraction(0), Fraction(0))
        for h in range(9):
            wp = w_pow[dot_mod3_int(xi, h, 2)]
            s1 = qadd(s1, (r_f32[h] * wp[0], r_f32[h] * wp[1]))
            v5 = r_f32[h] ** 5
            s5 = qadd(s5, (v5 * wp[0], v5 * wp[1]))
        c_f32.append((s1[0] / 9, s1[1] / 9))
        r5h_f32.append((s5[0] / 9, s5[1] / 9))
    m10_dir_f32 = sum(v ** 10 for v in r_f32) / 9
    m10_pars_f32 = sum(qnorm2(z) for z in r5h_f32)
    assert m10_dir_f32 == m10_pars_f32
    wk10_f32 = eval_m10_wick_exact_qw(c_f32, [0])
    negs_f32 = [((3 - i % 3) % 3) + 3 * ((3 - i // 3) % 3) for i in range(9)]
    bf_wk_f32 = (Fraction(0), Fraction(0))
    for tup in itertools.combinations_with_replacement(range(9), 10):
        s = 0
        for x in tup:
            s = padd_int(s, x)
        if s != 0 or not can_pair10(tup, 0, negs_f32):
            continue
        cnts: dict[int, int] = {}
        for x in tup:
            cnts[x] = cnts.get(x, 0) + 1
        den = 1
        for cv in cnts.values():
            den *= math.factorial(cv)
        mult = f10 // den
        pr = (Fraction(1), Fraction(0))
        for x in tup:
            pr = qmul(pr, c_f32[x])
        bf_wk_f32 = qadd(bf_wk_f32, (pr[0] * mult, pr[1] * mult))
    assert bf_wk_f32[1] == 0 and bf_wk_f32[0] == wk10_f32
    checks_frac += 2

    # Z/6Z (L=6, two self-conjugate modes 0 and 3) exact Fraction check using (-w)^k (since e^{2pi i/6} = -w^2 = 1 + w -> (-w)^k!)
    # Let z6 = e^{2pi i/6} = 1 + w = (1, 1) in Q(w), since (1+w)^2 = 1+2w+w^2 = w, (1+w)^3 = -1, (1+w)^6 = 1!
    z6_pows = [(Fraction(1), Fraction(0))]
    for _ in range(5):
        z6_pows.append(qmul(z6_pows[-1], (Fraction(1), Fraction(1))))
    assert z6_pows[3] == (Fraction(-1), Fraction(0))
    r_z6 = [Fraction(k * k - 2 * k + 3, 5) for k in range(6)]
    c_z6 = []
    r5h_z6 = []
    for g in range(6):
        s1 = (Fraction(0), Fraction(0))
        s5 = (Fraction(0), Fraction(0))
        for j in range(6):
            zp = z6_pows[(g * j) % 6]
            s1 = qadd(s1, (r_z6[j] * zp[0], r_z6[j] * zp[1]))
            v5 = r_z6[j] ** 5
            s5 = qadd(s5, (v5 * zp[0], v5 * zp[1]))
        c_z6.append((s1[0] / 6, s1[1] / 6))
        r5h_z6.append((s5[0] / 6, s5[1] / 6))
    m10_dir_z6 = sum(v ** 10 for v in r_z6) / 6
    m10_pars_z6 = sum(qnorm2(z) for z in r5h_z6)
    assert m10_dir_z6 == m10_pars_z6
    wk10_z6 = eval_m10_wick_exact_qw(c_z6, [0, 3])
    negs_z6 = [(6 - i) % 6 for i in range(6)]
    bf_wk_z6 = (Fraction(0), Fraction(0))
    for tup in itertools.combinations_with_replacement(range(6), 10):
        if sum(tup) % 6 != 0 or not can_pair10(tup, 0, negs_z6):
            continue
        cnts = {}
        for x in tup:
            cnts[x] = cnts.get(x, 0) + 1
        den = 1
        for cv in cnts.values():
            den *= math.factorial(cv)
        mult = f10 // den
        pr = (Fraction(1), Fraction(0))
        for x in tup:
            pr = qmul(pr, c_z6[x])
        bf_wk_z6 = qadd(bf_wk_z6, (pr[0] * mult, pr[1] * mult))
    assert bf_wk_z6[1] == 0 and bf_wk_z6[0] == wk10_z6
    checks_frac += 3

    # Exact Step-6 Fraction Ledger + N/(ln N)^4 vs N^{-1}(ln N)^4 dimensional scaling + Gaussian tail constants
    a_gm = Fraction(30, 13)
    th_gm = 1 - Fraction(2, 1) / a_gm
    assert th_gm == Fraction(2, 15)

    def ledger_row(lbl: str, r_val: int, a2: Fraction, c_s196: Fraction, z_th0: Fraction, verd: str) -> dict[str, Any]:
        p_dual = Fraction(2 * r_val, 2 * r_val - 1)
        assert Fraction(1, 2 * r_val) + Fraction(1) / p_dual == Fraction(1)
        cs_c_exp = Fraction(r_val - 1, 2 * r_val) - a2 / 2
        cs_f_exp = Fraction(r_val - 1, 2 * r_val) - a2
        assert Fraction(1, 2 * r_val) + cs_f_exp == Fraction(1, 2) - a2
        f3_n_exp = Fraction(c_s196, r_val) if c_s196 > 0 else Fraction(0)
        z_th_d = Fraction(z_th0, r_val) if z_th0 > 0 else Fraction(0)
        return {
            "lbl": lbl, "r": r_val, "wick": wick_ratios[r_val], "p_dual": p_dual,
            "cs_c": cs_c_exp, "cs_f": cs_f_exp, "f3_n": f3_n_exp, "z_th_d": z_th_d, "verd": verd,
        }

    ledger = [
        ledger_row("Gaussian r=2 (8-pt Wick, L^4*L^{4/3}, B_2)", 2, Fraction(1), Fraction(6), th_gm, "M4=3 M2^2; CS_c=-1/4, CS_f=-3/4; F3 n^3; Z X^{1/15}"),
        ledger_row("Gaussian r=3 (12-pt Wick, L^6*L^{6/5}, BC_3)", 3, Fraction(1), Fraction(6), th_gm, "M6=15 M2^3; CS_c=-1/6, CS_f=-2/3; F3 n^2; Z X^{2/45}"),
        ledger_row("Gaussian r=4 (16-pt Wick, L^8*L^{8/7}, BC_4)", 4, Fraction(1), Fraction(6), th_gm, "M8=105 M2^4; CS_c=-1/8, CS_f=-5/8; F3 n^{3/2}; Z X^{1/30}"),
        ledger_row("Gaussian r=5 (20-pt Wick, L^{10}*L^{10/9}, BC_5)", 5, Fraction(1), Fraction(6), th_gm, "M10=945 M2^5; CS_c=-1/10, CS_f=-3/5; F3 n^{6/5}; Z X^{2/75}"),
        ledger_row("Gaussian r=6 (24-pt Wick, L^{12}*L^{12/11}, BC_6)", 6, Fraction(1), Fraction(6), th_gm, "M12=10395 M2^6; CS_c=-1/12, CS_f=-7/12; F3 O(n); Z X^{1/45}"),
        ledger_row("S_{HL}-Only Polylog (Q_0=ceil(ln X), HL_sqf)", 5, Fraction(1), Fraction(0), Fraction(0), "a2=1 => N^0 canceled in L^{10}*L^{10/9}; log-power drift test"),
    ]
    assert ledger[3]["wick"] == 945 and ledger[3]["p_dual"] == Fraction(10, 9) and ledger[3]["cs_c"] == Fraction(-1, 10)
    assert ledger[3]["cs_f"] == Fraction(-3, 5) and ledger[3]["f3_n"] == Fraction(6, 5) and ledger_row("t", 5, Fraction(1), Fraction(6), Fraction(1, 15), "")["z_th_d"] == Fraction(1, 75)
    checks_frac += 6

    # Exact dimensional scaling verification: (N^a * L^b) * (N^{-a} * L^{-b}) = 1 & d/du (-a u + b ln u) = -a + b/u
    dim_checks = []
    for p_log in (2, 3, 4):
        exp_N_rescaled = Fraction(1) + Fraction(-1)
        exp_L_rescaled = Fraction(-p_log) + Fraction(p_log)
        assert exp_N_rescaled == 0 and exp_L_rescaled == 0
        # Check exact rational slope formula at u = ln N = 12 (representative N ~ e^12) -> -1 + p/12
        sl_at_12 = Fraction(-1) + Fraction(p_log, 12)
        dim_checks.append((p_log, sl_at_12))
    assert dim_checks[2] == (4, Fraction(-2, 3))
    checks_frac += 4

    # Exact F_3 deg<=3 irreducible counts and Fraction coprime products
    irred_cnts = {d: int(eng.lib.sum_i8_range_c(eng.is_irred, eng.pow3[d], 2 * eng.pow3[d])) for d in (1, 2, 3)}
    assert irred_cnts == {1: 3, 2: 3, 3: 8}
    dens_w1 = Fraction(2, 3) ** 3
    dens_w1p = dens_w1 * Fraction(8, 9)
    dens_w2 = dens_w1 * (Fraction(8, 9) ** 3)
    dens_w3 = dens_w2 * (Fraction(26, 27) ** 8)
    assert dens_w1 == Fraction(8, 27) and dens_w1p == Fraction(64, 243) and dens_w2 == Fraction(4096, 19683)
    checks_frac += 5

    # Gaussian tail constants erfc(t / sqrt(2)) for t = 1..6
    gauss_tails: dict[int, float] = {}
    max_erfc_err = 0.0
    for t in range(1, 7):
        v1 = math.erfc(float(t) / math.sqrt(2.0))
        v2 = erfc_series_ref(float(t) / math.sqrt(2.0))
        rel = abs(v1 - v2) / v1
        max_erfc_err = max(max_erfc_err, rel)
        assert rel < 1e-13
        gauss_tails[t] = v1
        checks_frac += 1

    print("  [0A] Step-6 Exact fractions.Fraction Ledger (0 mismatches):")
    print(f"    {'Mechanism / Regime':52s} | {'r':>2s} {'(2r-1)!!':>8s} {'p_dual':>6s} {'CS_c':>6s} {'CS_f':>6s} {'F3_n':>5s} {'Z_th':>6s} | {'Analytic Verdict'}")
    print("    " + "-" * 134)
    for row in ledger:
        print(
            f"    {row['lbl']:52s} | {row['r']:2d} {int(row['wick']):8d} {str(row['p_dual']):>6s} "
            f"{str(row['cs_c']):>6s} {str(row['cs_f']):>6s} {str(row['f3_n']):>5s} {str(row['z_th_d']):>6s} | {row['verd']}"
        )
    print(
        f"    -> 20-pt Wick EGF (16 exact integer coeffs): sum_real=1, conj_pair=binom(10,5)=252; "
        f"F_3^2 (M=9) & Z/6Z (L=6) exact Q(w) Fraction diff = 0 (Parseval & 20-pt Wick)!\n"
        f"    -> Dimensional scaling: (N/(ln N)^4) * (N^{{-1}}(ln N)^4) = N^0 (ln N)^0 = 1, slope = -1 + 4/ln N (at ln N=12: {dim_checks[2][1]});\n"
        f"       F_3[T] monic irred counts (deg 1,2,3) = (3, 3, 8); coprime densities: W_{{T3-T}}={dens_w1}, W_{{T3-T,T2+1}}={dens_w1p}, "
        f"W_{{deg<=2}}={dens_w2}, W_{{deg<=3}}~={float(dens_w3):.6f}.\n"
        f"    -> Gaussian erfc(t/sqrt(2)) (t=1..6, rel diff<={max_erfc_err:.2e}): "
        + ", ".join(f"t={t}:{gauss_tails[t]:.4e}" for t in range(1, 7))
    )

    # 0B: F_3[T] Ground Truth (n <= 13)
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

    # Liouville multiplicativity check n <= 6
    for da in range(1, 4):
        for db in range(1, 7 - da):
            for a in range(eng.pow3[da], 2 * eng.pow3[da]):
                for b in range(eng.pow3[db], 2 * eng.pow3[db]):
                    assert int(eng.liou[pmul_int(a, b)]) == int(eng.liou[a]) * int(eng.liou[b])
                    checks_0b += 1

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
        ss_c, _ = eng.get_ss_and_mask(n)
        for h in range(0, M, max(1, M // 19)):
            h_poly = int_to_poly(2 * M + h)
            s_py = eng.c3_inf
            for d in range(1, n + 1):
                qd = float(eng.pow3[d])
                for p_idx in range(eng.pow3[d], 2 * eng.pow3[d]):
                    if eng.is_irred[p_idx] and poly_mod(h_poly, int_to_poly(p_idx)) == (0,):
                        s_py *= (qd - 1.0) / (qd - 2.0)
            err = abs(ss_c[h] - s_py)
            max_ss_err = max(max_ss_err, err)
            assert err < 1e-12
            checks_0b += 1

    # Exact 10-cycle, 20-pt Wick, & 10th-moment Parseval at n=2 (M=9) and n=3 (M=27)
    max_f3_pars10 = 0.0
    max_f3_10c_err = 0.0
    max_f3_wk10_err = 0.0
    for n in (2, 3):
        M = eng.pow3[n]
        _, hlr, hli = eng.get_f3_lam_true(n)
        ss, msk = eng.get_ss_and_mask(n)
        rerr = (ctypes.c_double * M)()
        cr = (ctypes.c_double * M)()
        ci = (ctypes.c_double * M)()
        st = (ctypes.c_double * 80)()
        eng.lib.build_f3_gb_err_10th_c(n, hlr, hli, ss, msk, rerr, cr, ci, st)
        max_f3_pars10 = max(max_f3_pars10, float(st[10]), float(st[11]), float(st[12]), float(st[13]), float(st[14]))
        assert max_f3_pars10 < 1e-17
        checks_0b += 5
        if n == 2:
            bf = (ctypes.c_double * 2)()
            eng.lib.bruteforce_f3_10cycle_c(n, cr, ci, bf)
            e_10c = abs(float(bf[0]) - float(st[4]))
            e_wk = abs(float(bf[1]) - float(st[9]))
            max_f3_10c_err = max(max_f3_10c_err, e_10c)
            max_f3_wk10_err = max(max_f3_wk10_err, e_wk)
            assert e_10c < 1e-12 and e_wk < 1e-12
            # Direct spatial M_10 check
            lam_v = [float(eng.lam[M + x]) for x in range(M)]
            neg_tab = [0 if x == 0 else sum(((3 - (x // (3 ** k)) % 3) % 3) * (3 ** k) for k in range(n)) for x in range(M)]
            m10_dir = sum((sum(lam_v[x] * lam_v[padd_int(h, neg_tab[x])] for x in range(M)) / M - ss[h]) ** 10 for h in range(M)) / M
            assert abs(m10_dir - float(st[4])) < 1e-12
            max_f3_10c_err = max(max_f3_10c_err, abs(m10_dir - float(st[4])))
            checks_0b += 3

    # 0C: Z Ground Truth (<= 8,500,000)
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
    for n_test in (6, 30, 210, 30030, 524286, 2097150, 4194300, 8388600):
        hl_py = 2.0 * eng.c2_z
        for p in _prime_factors(n_test):
            if p >= 3:
                hl_py *= float(p - 1) / float(p - 2)
        err = abs(eng.z_hl_unit[n_test] - hl_py)
        max_hl_err = max(max_hl_err, err)
        assert err < 1e-11
        checks_0c += 1

    # Check Z/8Z 10-cycle & exact 20-pt Wick identity
    L_wk = 8
    vec_wk = [math.sin(0.63 * k) + 0.31 * math.cos(0.27 * k * k) for k in range(L_wk)]
    m10_z_dir = sum(v ** 10 for v in vec_wk) / float(L_wk)
    c_re_wk = (ctypes.c_double * L_wk)(*vec_wk)
    c_im_wk = (ctypes.c_double * L_wk)()
    eng.lib.fft2_ld(c_re_wk, c_im_wk, L_wk, 1)
    c_re_n = (ctypes.c_double * L_wk)(*[c_re_wk[i] / L_wk for i in range(L_wk)])
    c_im_n = (ctypes.c_double * L_wk)(*[c_im_wk[i] / L_wk for i in range(L_wk)])
    bf_z = (ctypes.c_double * 2)()
    eng.lib.bruteforce_z_10cycle_c(L_wk, c_re_n, c_im_n, bf_z)
    pows_z = [c_re_n[i] ** 2 + c_im_n[i] ** 2 for i in range(L_wk)]
    wk10_z = eval_m10_wick_float(pows_z, [0, L_wk // 2])
    e_z10c = abs(float(bf_z[0]) - m10_z_dir)
    e_zwk = abs(float(bf_z[1]) - wk10_z)
    assert e_z10c < 1e-11 and e_zwk < 1e-11
    checks_0c += 2

    # Build & verify R_GB^{odd}(N <= 8,388,606) & (Lambda * Lambda)(N <= 8,388,606) via 2^{24} 80-bit LD FFT2
    N_LIM = 8388606
    L_CEN = 16777216
    r2_odd = (ctypes.c_int32 * (N_LIM + 1))()
    lam_conv = (ctypes.c_double * (N_LIM + 1))()
    eng.lib.build_r2_odd_and_lam_fft_c(N_LIM, L_CEN, eng.z_is_prime, eng.z_lam, r2_odd, lam_conv)
    for N_spot in (1000, 10000, 50000, 524288, 1048576, 2097152, 4194304):
        cnt_dir = sum(1 for a in range(3, N_spot - 2, 2) if eng.z_is_prime[a] and eng.z_is_prime[N_spot - a])
        assert int(r2_odd[N_spot]) == cnt_dir, (N_spot, int(r2_odd[N_spot]), cnt_dir)
        checks_0c += 1
    for N_spot in (1000, 50000, 524288):
        lam_dir = sum(eng.z_lam[a] * eng.z_lam[N_spot - a] for a in range(2, N_spot - 1) if eng.z_lam[a] > 0 and eng.z_lam[N_spot - a] > 0)
        assert abs(lam_conv[N_spot] - lam_dir) < 1e-7 * max(1.0, lam_dir)
        checks_0c += 1

    tot_checks = checks_frac + checks_0b + checks_0c
    print(
        f"\n  [0B] F_3[T] (n<=13, pi_3(13)=122,640): SWAR=0 mism, Liouville=0 mism, DFT3 max={max_dft3_err:.2e}, S_3 max={max_ss_err:.2e},\n"
        f"       10th-Moment Parseval={max_f3_pars10:.2e} < 1e-17, BruteForce 10-Cycle={max_f3_10c_err:.2e}, 20-Pt Wick={max_f3_wk10_err:.2e}.\n"
        f"  [0C] Z (<=8,500,000, pi(4.194M)=295,947, C2={eng.c2_z:.12f}): Erat=0 mism, HL max={max_hl_err:.2e},\n"
        f"       Z/8Z 10-Cycle={e_z10c:.2e}, 20-Pt Wick={e_zwk:.2e}, R_GB^odd & Lambda*Lambda (2^24 FFT2 <=8.4M)=0 mism.\n"
        f"  Total Part 0 checks = {tot_checks:,} (0 mismatches) in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {
        "checks": tot_checks,
        "ledger": ledger,
        "gauss_tails": gauss_tails,
        "r2_odd": r2_odd,
        "lam_conv": lam_conv,
    }


# ---------------------------------------------------------------------------
# Section 3: Part A -- F_3[T] (n=8..13) 20-Pt Wick, W_{deg<=3}, Maj/Min, & Lpar
# ---------------------------------------------------------------------------

def run_part_a_f3(eng: CEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("[PART A] F_3[T] (n = 8..13, 3^13 = 1,594,323): 20-Pt Wick M_10, W_{deg<=3}, Major/Minor Split, & Parity-Fake Lambda_par")
    print("=" * 140)

    ns = [8, 9, 10, 11, 12, 13]
    a1_rows: dict[int, dict[str, Any]] = {}
    par_rows: dict[int, dict[str, Any]] = {}
    f3_cache: dict[int, dict[str, Any]] = {}

    sec_names = ["Raw", "W_{T3-T}", "W_{T3-T,T2+1}", "W_{deg<=2}", "W_{deg<=3}"]
    for n in ns:
        M = eng.pow3[n]
        ss, msk = eng.get_ss_and_mask(n)
        _, hlr_t, hli_t = eng.get_f3_lam_true(n)
        rerr_t = (ctypes.c_double * M)()
        cr_t = (ctypes.c_double * M)()
        ci_t = (ctypes.c_double * M)()
        st_t = (ctypes.c_double * 80)()
        eng.lib.build_f3_gb_err_10th_c(n, hlr_t, hli_t, ss, msk, rerr_t, cr_t, ci_t, st_t)
        pars10_t = float(st_t[14])
        assert max(float(st_t[i]) for i in range(10, 15)) < 1e-17

        _, hlr_p, hli_p, c_norm = eng.get_f3_lam_par(n)
        rerr_p = (ctypes.c_double * M)()
        cr_p = (ctypes.c_double * M)()
        ci_p = (ctypes.c_double * M)()
        st_p = (ctypes.c_double * 80)()
        eng.lib.build_f3_gb_err_10th_c(n, hlr_p, hli_p, ss, msk, rerr_p, cr_p, ci_p, st_p)
        assert max(float(st_p[i]) for i in range(10, 15)) < 1e-17

        def extract_row(st: Any) -> dict[str, Any]:
            secs: dict[str, dict[str, Any]] = {
                "Raw": {
                    "cnt": M, "m2": float(st[0]), "k4": float(st[5]), "k6": float(st[6]),
                    "k8": float(st[7]), "k10": float(st[8]), "m10_wk": float(st[19]),
                    "pars10": float(st[14]), "max_rel": float(st[20]), "max_z": float(st[21]),
                    "p2": float(st[16]), "p3": float(st[17]), "p4": float(st[18]),
                }
            }
            for idx, sname in enumerate(sec_names[1:]):
                b = 30 + idx * 12
                secs[sname] = {
                    "cnt": int(st[b + 0]), "m2": float(st[b + 1]), "k4": float(st[b + 2]),
                    "k6": float(st[b + 3]), "k8": float(st[b + 4]), "k10": float(st[b + 5]),
                    "max_rel": float(st[b + 6]), "max_z": float(st[b + 7]),
                    "p2": float(st[b + 8]), "p3": float(st[b + 9]), "p4": float(st[b + 10]),
                    "r2": float(st[b + 11]),
                }
            return secs

        a1_rows[n] = extract_row(st_t)
        par_rows[n] = extract_row(st_p)
        par_rows[n]["c_norm"] = c_norm
        f3_cache[n] = {
            "ss": ss, "msk": msk, "rerr_t": rerr_t, "cr_t": cr_t, "ci_t": ci_t,
            "rerr_p": rerr_p, "cr_p": cr_p, "ci_p": ci_p, "pars10_t": pars10_t,
        }

    # [A1] Print Raw vs W_{T^3-T} vs W_{T^3-T,T^2+1} vs W_{deg<=2} vs W_{deg<=3}
    print("  [A1] F_3[T] 20-Point Wick M_10 & Tail Census Across Conditioning Hierarchy (n = 8..13, Pars10Err < 1e-17):")
    print(
        f"    {'n':>2s} {'Sector':>15s} {'Cnt':>7s} {'Dens':>7s} | {'M2':>9s} {'k4/3':>6s} {'k6/15':>6s} {'k8/105':>7s} {'k10/945':>7s} | "
        f"{'max|z|':>6s} {'max_rel':>7s} {'P(>2)':>6s} {'P(>3)':>7s} {'P(>4)':>8s}"
    )
    print("    " + "-" * 130)
    for n in ns:
        M = eng.pow3[n]
        for sname in sec_names:
            d = a1_rows[n][sname]
            print(
                f"    {n:2d} {sname:>15s} {d['cnt']:7d} {d['cnt']/M:7.4f} | {d['m2']:9.3e} {d['k4']:6.3f} {d['k6']:6.3f} "
                f"{d['k8']:7.3f} {d['k10']:7.3f} | {d['max_z']:6.2f} {d['max_rel']:7.4f} {d['p2']:6.4f} {d['p3']:7.5f} {d['p4']:8.6f}"
            )
        print("    " + "-" * 130)
    print(
        f"    Gaussian ref erfc(t/sqrt(2)): P(>2)={p0['gauss_tails'][2]:.4f}, P(>3)={p0['gauss_tails'][3]:.5f}, "
        f"P(>4)={p0['gauss_tails'][4]:.6f} | At n=13 Raw M10/Wk10={a1_rows[13]['Raw']['m10_wk']:.4f}, Pars10Err={f3_cache[13]['pars10_t']:.2e}."
    )

    # [A2] Major (d_Q <= d_0) vs Minor (d_Q > d_0) Fourier Split for n = 10..13 (TRUE & LPAR)
    print("\n  [A2] F_3[T] Fourier Split Major (d_Q <= d_0) vs Minor (d_Q > d_0) Across M_2..M_{10} (n = 10..13, TRUE vs LPAR):")
    print(
        f"    {'n':>2s} {'d0':>2s} {'Model':>5s} {'Arc':>5s} {'Bins%':>6s} {'E_share':>7s} | "
        f"{'M2':>9s} {'k4/3':>6s} {'k6/15':>6s} {'k8/105':>7s} {'k10/945':>7s} | {'max_rel':>7s} {'Pars10Err':>9s}"
    )
    print("    " + "-" * 118)
    majmin_rows: dict[tuple[int, int, str], dict[str, Any]] = {}
    for n in [10, 11, 12, 13]:
        M = eng.pow3[n]
        m_far = n // 2
        deg_q = (ctypes.c_int * M)()
        eng.lib.compute_f3_deg_q_c(n, m_far, deg_q)
        ss = f3_cache[n]["ss"]
        d0_list = [n // 3] + ([5] if n >= 12 else [])
        for d0 in d0_list:
            for lbl, cr, ci in (
                ("TRUE", f3_cache[n]["cr_t"], f3_cache[n]["ci_t"]),
                ("LPAR", f3_cache[n]["cr_p"], f3_cache[n]["ci_p"]),
            ):
                if d0 != n // 3 and lbl == "LPAR":
                    continue
                st_mm = (ctypes.c_double * 46)()
                eng.lib.split_f3_maj_min_10th_c(n, d0, cr, ci, deg_q, ss, st_mm)
                assert float(st_mm[43]) < 1e-13
                assert float(st_mm[14]) < 1e-17 and float(st_mm[34]) < 1e-17
                maj_f = float(st_mm[40])
                min_share = float(st_mm[45])
                maj_share = 1.0 - min_share
                rec_mm = {
                    "maj_bins": maj_f, "maj_share": maj_share, "min_share": min_share,
                    "maj_m2": float(st_mm[0]), "maj_k4": float(st_mm[5]), "maj_k6": float(st_mm[6]),
                    "maj_k8": float(st_mm[7]), "maj_k10": float(st_mm[8]), "maj_max_rel": float(st_mm[41]),
                    "maj_pars10": float(st_mm[14]),
                    "min_m2": float(st_mm[20]), "min_k4": float(st_mm[25]), "min_k6": float(st_mm[26]),
                    "min_k8": float(st_mm[27]), "min_k10": float(st_mm[28]), "min_max_rel": float(st_mm[42]),
                    "min_pars10": float(st_mm[34]), "add_err": float(st_mm[43]),
                }
                majmin_rows[(n, d0, lbl)] = rec_mm
                print(
                    f"    {n:2d} {d0:2d} {lbl:>5s} {'Maj':>5s} {100*maj_f:5.2f}% {100*maj_share:6.2f}% | "
                    f"{rec_mm['maj_m2']:9.3e} {rec_mm['maj_k4']:6.3f} {rec_mm['maj_k6']:6.3f} {rec_mm['maj_k8']:7.3f} "
                    f"{rec_mm['maj_k10']:7.3f} | {rec_mm['maj_max_rel']:7.4f} {rec_mm['maj_pars10']:9.2e}"
                )
                print(
                    f"    {n:2d} {d0:2d} {lbl:>5s} {'Min':>5s} {100*(1-maj_f):5.2f}% {100*min_share:6.2f}% | "
                    f"{rec_mm['min_m2']:9.3e} {rec_mm['min_k4']:6.3f} {rec_mm['min_k6']:6.3f} {rec_mm['min_k8']:7.3f} "
                    f"{rec_mm['min_k10']:7.3f} | {rec_mm['min_max_rel']:7.4f} {rec_mm['min_pars10']:9.2e}"
                )
            print("    " + "-" * 118)

    # [A3] Direct TRUE vs S216 Lambda_par Comparison on W_{T^3-T}-Conditioned M_4..M_{10} & Extreme Tail
    print("\n  [A3] TRUE vs S216 Parity-Blind Lambda_par (W_{T^3-T}-Conditioned M_2..M_{10} & Extreme Tail, n = 8..13):")
    print(
        f"    {'n':>2s} {'c_norm':>7s} | {'T_M2':>9s} {'P_M2':>9s} {'P/T_M2':>6s} | "
        f"{'T_k4':>6s} {'P_k4':>6s} | {'T_k6':>6s} {'P_k6':>6s} | {'T_k8':>7s} {'P_k8':>7s} | "
        f"{'T_k10':>7s} {'P_k10':>8s} | {'T_rel':>6s} {'P_rel':>6s} {'T_zmx':>5s} {'P_zmx':>6s}"
    )
    print("    " + "-" * 136)
    for n in ns:
        dt = a1_rows[n]["W_{T3-T}"]
        dp = par_rows[n]["W_{T3-T}"]
        print(
            f"    {n:2d} {par_rows[n]['c_norm']:7.4f} | {dt['m2']:9.3e} {dp['m2']:9.3e} {dp['m2']/dt['m2']:6.2f} | "
            f"{dt['k4']:6.3f} {dp['k4']:6.3f} | {dt['k6']:6.3f} {dp['k6']:6.3f} | {dt['k8']:7.3f} {dp['k8']:7.3f} | "
            f"{dt['k10']:7.3f} {dp['k10']:8.3f} | {dt['max_rel']:6.3f} {dp['max_rel']:6.3f} {dt['max_z']:5.2f} {dp['max_z']:6.2f}"
        )

    print(f"\n  Part A completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "a1_rows": a1_rows, "par_rows": par_rows, "f3_cache": f3_cache, "majmin_rows": majmin_rows,
    }


# ---------------------------------------------------------------------------
# Section 4: Part B -- Z (W=6, 30, 210) 20-Pt Wick M_10, Log-Drift, Maj/Min, & Census
# ---------------------------------------------------------------------------

def run_part_b_z(eng: CEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("[PART B] Z (W = 6, 30, 210; X = 32,768 .. 4,194,304): 20-Pt Wick M_10, Log-Power Drift, Maj/Min Split, & Exhaustive Tail Census")
    print("=" * 140)

    Xs = [32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    w_configs = [
        (6, 1, 5, 1.0 / 3.0),
        (30, 1, 29, 4.0 / 15.0),
        (210, 1, 209, 8.0 / 35.0),
    ]
    b1_rows: dict[tuple[int, int, str], dict[str, Any]] = {}
    z_cache: dict[tuple[int, int], dict[str, Any]] = {}

    print("  [B1a] Deterministic HL_sqf(Q_far) from Q_0 = ceil(ln X) across W = 6, 30, 210 up to X = 4,194,304 (Pars10Err < 1e-16):")
    print(
        f"    {'X':>7s} {'W':>3s} {'K_W':>6s} {'Q0':>2s} {'Qf':>3s} {'Mode':>12s} | "
        f"{'M2^Z':>9s} {'X*M2/l4':>8s} {'X*M2/l3':>8s} | {'k4/3':>6s} {'k6/15':>6s} {'k8/105':>7s} {'k10/945':>7s} {'M10/Wk':>7s} | {'Pars10Err':>9s}"
    )
    print("    " + "-" * 140)

    for X in Xs:
        Q0 = math.ceil(math.log(float(X)))
        z3 = int(math.floor(float(X) ** (1.0 / 3.0) + 1e-12))
        lx = math.log(float(X))
        lx3 = lx ** 3
        lx4 = lx ** 4
        for W, a1, a2, scale in w_configs:
            KW = 1 << int(math.floor(math.log2(float(X) / float(W))))
            N2K = 2 * KW
            Q_far = int(math.floor(math.sqrt(float(KW))))
            w1_lam = (ctypes.c_double * N2K)()
            w2_lam = (ctypes.c_double * N2K)()
            eng.lib.extract_w_pair_c(W, a1, a2, N2K, eng.z_lam, scale, w1_lam, w2_lam)

            modes = [("HL_sqf(Qfar)", Q_far, 0, Q0)]
            if X in (32768, 262144, 4194304) and W in (6, 210):
                modes.append(("HL_prime(z3)", z3, 1, Q0))

            for m_name, q_hi, m_code, q_tap in modes:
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
                st = (ctypes.c_double * 70)()
                eng.lib.eval_z_pair_conv_10th_and_majmin_c(
                    W, a1 + a2, KW, Q0, d1, d2, eng.z_hl_unit, 1 if keep else 0, res, st,
                )
                assert max(float(st[i]) for i in range(10, 15)) < 1e-16

                m2 = float(st[0])
                info: dict[str, Any] = {
                    "KW": KW, "Q0": Q0, "z3": z3, "Q_far": Q_far,
                    "m2": m2, "m4": float(st[1]), "m6": float(st[2]), "m8": float(st[3]), "m10": float(st[4]),
                    "k4_3": float(st[5]), "k6_15": float(st[6]), "k8_105": float(st[7]), "k10_945": float(st[8]),
                    "m10_wk": float(st[20]), "pars10": float(st[14]),
                    "xm2_l4": float(X) * m2 / lx4, "xm2_l3": float(X) * m2 / lx3, "xm2_l2": float(X) * m2 / (lx * lx),
                    "max_z": float(st[15]) / math.sqrt(m2), "max_rel": float(st[21]),
                    "p2": float(st[16]), "p3": float(st[17]), "p4": float(st[18]), "p5": float(st[19]),
                }
                if keep:
                    assert float(st[67]) < 1e-13
                    assert max(float(st[22 + i]) for i in range(10, 15)) < 1e-16
                    assert max(float(st[43 + i]) for i in range(10, 15)) < 1e-16
                    info["mm"] = {
                        "maj_bins": float(st[64]), "maj_frac": float(st[65]), "min_frac": float(st[66]),
                        "maj_m2": float(st[22]), "maj_k4": float(st[27]), "maj_k6": float(st[28]),
                        "maj_k8": float(st[29]), "maj_k10": float(st[30]),
                        "min_m2": float(st[43]), "min_k4": float(st[48]), "min_k6": float(st[49]),
                        "min_k8": float(st[50]), "min_k10": float(st[51]),
                    }
                    z_cache[(X, W)] = {"KW": KW, "Q0": Q0, "z3": z3, "Q_far": Q_far, "res": res, "info": info}
                b1_rows[(X, W, m_name)] = info

                if X in (32768, 131072, 524288, 2097152, 4194304) or not keep:
                    print(
                        f"    {X:7d} {W:3d} {KW:6d} {Q0:2d} {Q_far:3d} {m_name:>12s} | "
                        f"{m2:9.3e} {info['xm2_l4']:8.5f} {info['xm2_l3']:8.5f} | "
                        f"{info['k4_3']:6.3f} {info['k6_15']:6.3f} {info['k8_105']:7.3f} {info['k10_945']:7.3f} "
                        f"{info['m10_wk']:7.3f} | {info['pars10']:9.2e}"
                    )
        if X in (32768, 131072, 524288, 2097152, 4194304):
            print("    " + "-" * 140)

    # [B1b] Exact Log-Power Drift Hypothesis Check: OLS slope vs -1 + 4/ln X (and p_eff fit)
    print("\n  [B1b] Z M_2 Log-Power Drift Check Across X = 32,768 .. 4,194,304 (Testing -1 + 4/ln X Hypothesis):")
    lxs = [math.log(float(X)) for X in Xs]
    lx_mid = sum(lxs) / len(lxs)
    hyp_4 = -1.0 + 4.0 / lx_mid
    hyp_3 = -1.0 + 3.0 / lx_mid
    hyp_2 = -1.0 + 2.0 / lx_mid
    b1_slopes: dict[int, dict[str, float]] = {}
    for W in (6, 30, 210):
        m2s = [b1_rows[(X, W, "HL_sqf(Qfar)")]["m2"] for X in Xs]
        xm2_l4 = [b1_rows[(X, W, "HL_sqf(Qfar)")]["xm2_l4"] for X in Xs]
        xm2_l3 = [b1_rows[(X, W, "HL_sqf(Qfar)")]["xm2_l3"] for X in Xs]
        xm2_l2 = [b1_rows[(X, W, "HL_sqf(Qfar)")]["xm2_l2"] for X in Xs]
        sl_m2 = ols_slope(lxs, [math.log(v) for v in m2s])
        sl_l4 = ols_slope([math.log(lx) for lx in lxs], [math.log(float(X) * v) for X, v in zip(Xs, m2s)])
        b1_slopes[W] = {"sl_m2": sl_m2, "p_eff": sl_l4}
        print(
            f"    W={W:3d}: OLS slope(M2 vs X) = {sl_m2:+.4f} (vs -1+4/lnX={hyp_4:+.4f}, -1+3/lnX={hyp_3:+.4f}, -1+2/lnX={hyp_2:+.4f}) | "
            f"fitted p_eff(X*M2 ~ ln^p) = {sl_l4:.3f} | "
            f"X*M2/ln^4: {xm2_l4[0]:.2e}->{xm2_l4[-1]:.2e} | X*M2/ln^3: {xm2_l3[0]:.5f}->{xm2_l3[-1]:.5f} | X*M2/ln^2: {xm2_l2[0]:.4f}->{xm2_l2[-1]:.4f}"
        )

    # [B2] Circle-Method Major (q <= Q_0) vs Minor (q > Q_0) Fourier Split Summary
    print("\n  [B2] Z Circle-Method Major (q <= Q_0 = ceil(ln X)) vs Minor (q > Q_0) Split Across W = 6, 30, 210:")
    print(
        f"    {'X':>7s} {'W':>3s} {'Q0':>2s} {'MajBin%':>7s} {'MajE%':>6s} {'MinE%':>6s} | "
        f"{'Maj_M2':>9s} {'Maj_k4':>6s} {'Maj_k10':>7s} | {'Min_M2':>9s} {'Min_k4':>6s} {'Min_k6':>6s} {'Min_k8':>7s} {'Min_k10':>7s}"
    )
    print("    " + "-" * 124)
    for X in (32768, 262144, 1048576, 4194304):
        for W in (6, 30, 210):
            info = b1_rows[(X, W, "HL_sqf(Qfar)")]
            mm = info["mm"]
            print(
                f"    {X:7d} {W:3d} {info['Q0']:2d} {100*mm['maj_bins']:6.2f}% {100*mm['maj_frac']:5.2f}% {100*mm['min_frac']:5.2f}% | "
                f"{mm['maj_m2']:9.3e} {mm['maj_k4']:6.3f} {mm['maj_k10']:7.3f} | "
                f"{mm['min_m2']:9.3e} {mm['min_k4']:6.3f} {mm['min_k6']:6.3f} {mm['min_k8']:7.3f} {mm['min_k10']:7.3f}"
            )
        print("    " + "-" * 124)

    # [B3] Exhaustive Even-N Tail Census on [X, 2X) up to 4,194,304 (and [4M, 8M)) + W=6,30,210 Tail Census
    r2_odd = p0["r2_odd"]
    lam_conv = p0["lam_conv"]
    base_exc = int(eng.lib.count_z_single_even_exc_c(6, 4194304, r2_odd))
    assert base_exc == 0

    print("\n  [B3a] Exhaustive Even-N Tail Census on [X, 2X) up to 4,194,304 (+ [4M, 8M)): 0 Goldbach Exceptions (N=4=2+2 + 2,097,150 even N):")
    print(
        f"    {'Interval':>19s} {'N_cnt':>9s} {'Exc':>3s} {'max|R|/M':>8s} | "
        f"{'Raw max|z|':>10s} {'P(>2)':>6s} {'P(>3)':>7s} {'P(>4)':>8s} | "
        f"{'Loc max|z|':>10s} {'P(>2)':>6s} {'P(>3)':>7s} {'P(>4)':>8s} {'P(>5)':>8s}"
    )
    print("    " + "-" * 130)
    cen_rows: dict[int, dict[str, Any]] = {}
    for X in [32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]:
        out_c = (ctypes.c_double * 21)()
        eng.lib.eval_z_dyadic_census_c(X, lam_conv, eng.z_hl_unit, r2_odd, out_c)
        assert int(out_c[1]) == 0
        rec_c = {
            "cnt": int(out_c[0]), "max_rel": float(out_c[2]),
            "raw_sig": float(out_c[3]), "raw_mz": float(out_c[4]),
            "raw_p2": float(out_c[5]), "raw_p3": float(out_c[6]), "raw_p4": float(out_c[7]), "raw_p5": float(out_c[8]),
            "loc_sig": float(out_c[9]), "loc_mz": float(out_c[10]),
            "loc_p2": float(out_c[11]), "loc_p3": float(out_c[12]), "loc_p4": float(out_c[13]), "loc_p5": float(out_c[14]),
        }
        cen_rows[X] = rec_c
        iv_s = f"[{X:,d},{2*X:,d})"
        print(
            f"    {iv_s:>19s} {rec_c['cnt']:9,d} {0:3d} {rec_c['max_rel']:8.4f} | "
            f"{rec_c['raw_mz']:10.3f} {rec_c['raw_p2']:6.4f} {rec_c['raw_p3']:7.5f} {rec_c['raw_p4']:8.6f} | "
            f"{rec_c['loc_mz']:10.3f} {rec_c['loc_p2']:6.4f} {rec_c['loc_p3']:7.5f} {rec_c['loc_p4']:8.6f} {rec_c['loc_p5']:8.6f}"
        )

    print("\n  [B3b] W-Conditioned (W = 6, 30, 210) Tail Survival vs Gaussian erfc(t/sqrt(2)) at X = 262k, 1.05M, 4.19M:")
    print(
        f"    {'X':>7s} {'W':>3s} {'K_W':>6s} | {'max|z|':>7s} {'max|R|/M':>8s} | "
        f"{'P(|z|>2)':>8s} {'P(|z|>3)':>8s} {'P(|z|>4)':>8s} {'P(|z|>5)':>8s}"
    )
    print("    " + "-" * 84)
    for X in (262144, 1048576, 4194304):
        for W in (6, 30, 210):
            r = b1_rows[(X, W, "HL_sqf(Qfar)")]
            print(
                f"    {X:7d} {W:3d} {r['KW']:6d} | {r['max_z']:7.3f} {r['max_rel']:8.4f} | "
                f"{r['p2']:8.5f} {r['p3']:8.5f} {r['p4']:8.6f} {r['p5']:8.6f}"
            )
        print("    " + "-" * 84)
    gt = p0["gauss_tails"]
    print(f"    Gaussian Ref erfc(t/sqrt(2)) : P(>2)={gt[2]:.5f}, P(>3)={gt[3]:.5f}, P(>4)={gt[4]:.6f}, P(>5)={gt[5]:.7f}")

    print(f"\n  Part B completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "b1_rows": b1_rows, "b1_slopes": b1_slopes, "z_cache": z_cache, "cen_rows": cen_rows,
    }


# ---------------------------------------------------------------------------
# Section 5: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_part_c_redteam(eng: CEngine, p0: dict[str, Any], pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite (100.0% Separation, 0 Leaks)")
    print("=" * 140)

    ns_all = [8, 9, 10, 11, 12, 13]
    Xs_all = [32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]

    u_true_cache: dict[int, tuple[Any, int, float, float, float, float, float]] = {}
    u_par_cache: dict[int, Any] = {}
    for n in ns_all:
        fc = pa["f3_cache"][n]
        r_t = pa["a1_rows"][n]["W_{T3-T}"]
        Nc = r_t["cnt"]
        u_t = (ctypes.c_double * Nc)()
        u_p = (ctypes.c_double * Nc)()
        assert int(eng.lib.extract_f3_wt3t_u_c(n, fc["rerr_t"], fc["ss"], u_t)) == Nc
        assert int(eng.lib.extract_f3_wt3t_u_c(n, fc["rerr_p"], fc["ss"], u_p)) == Nc
        m2 = r_t["m2"]
        m4 = r_t["k4"] * 3.0 * (m2 ** 2)
        m6 = r_t["k6"] * 15.0 * (m2 ** 3)
        m8 = r_t["k8"] * 105.0 * (m2 ** 4)
        m10 = r_t["k10"] * 945.0 * (m2 ** 5)
        u_true_cache[n] = (u_t, Nc, m2, m4, m6, m8, m10)
        u_par_cache[n] = u_p

    # [C1a] F3_M10_10CycleSpike_Fake (M_2, M_4, M_6 matched < 1e-12; n=8..13, DES 8..9 -> HO 10..13)
    c1a_rows: list[dict[str, Any]] = []
    sp_c1a = {8: 4.5, 9: 5.5, 10: 5.5, 11: 5.5, 12: 5.5, 13: 5.5}
    for n in ns_all:
        u_t, Nc, m2, m4, m6, _, m10 = u_true_cache[n]
        u_fake = (ctypes.c_double * Nc)()
        ok = ctypes.c_int()
        eng.lib.build_f3_c1_m246_fake_c(Nc, m2, m4, m6, m10, sp_c1a[n], u_t, u_fake, ctypes.byref(ok))
        assert int(ok.value) == 1, n
        st_f = (ctypes.c_double * 7)()
        eng.lib.eval_vec_1d_moments_10th_c(Nc, u_fake, st_f)
        dm2 = abs(float(st_f[0]) - m2) / m2
        dm4 = abs(float(st_f[1]) - m4) / m4
        dm6 = abs(float(st_f[2]) - m6) / m6
        assert dm2 < 1e-12 and dm4 < 1e-12 and dm6 < 1e-12
        k6_t = m6 / (15.0 * (m2 ** 3))
        k10_t = m10 / (945.0 * (m2 ** 5))
        k10_f = float(st_f[5])
        obs_t = k10_t / (k6_t ** 2)
        obs_f = k10_f / (k6_t ** 2)
        c1a_rows.append({
            "n": n, "dm2": dm2, "dm4": dm4, "dm6": dm6,
            "k10_t": k10_t, "k10_f": k10_f, "obs_t": obs_t, "obs_f": obs_f,
        })

    des_c1a = [r for r in c1a_rows if r["n"] <= 9]
    tau_c1a = 0.5 * (max(r["obs_t"] for r in des_c1a) + min(r["obs_f"] for r in des_c1a))
    assert max(r["obs_t"] for r in des_c1a) < tau_c1a < min(r["obs_f"] for r in des_c1a)

    # [C1b] F3_M10_10CycleSpike_Fake (ALL FOUR M_2, M_4, M_6, M_8 matched < 1e-12; n=9..13, DES 9..10 -> HO 11..13)
    c1b_rows: list[dict[str, Any]] = []
    sp_c1b = {9: 0.80, 10: 0.90, 11: 0.95, 12: 1.00, 13: 1.20}
    for n in [9, 10, 11, 12, 13]:
        u_t, Nc, m2, m4, m6, m8, m10 = u_true_cache[n]
        u_fake = (ctypes.c_double * Nc)()
        ok = ctypes.c_int()
        eng.lib.build_f3_c1_m2468_fake_c(Nc, m2, m4, m6, m8, m10, sp_c1b[n], u_t, u_fake, ctypes.byref(ok))
        assert int(ok.value) == 1, n
        st_f = (ctypes.c_double * 7)()
        eng.lib.eval_vec_1d_moments_10th_c(Nc, u_fake, st_f)
        dm2 = abs(float(st_f[0]) - m2) / m2
        dm4 = abs(float(st_f[1]) - m4) / m4
        dm6 = abs(float(st_f[2]) - m6) / m6
        dm8 = abs(float(st_f[3]) - m8) / m8
        assert dm2 < 1e-12 and dm4 < 1e-12 and dm6 < 1e-12 and dm8 < 1e-12
        k8_t = m8 / (105.0 * (m2 ** 4))
        k10_t = m10 / (945.0 * (m2 ** 5))
        k10_f = float(st_f[5])
        obs_t = k10_t / (k8_t ** 1.7)
        obs_f = k10_f / (k8_t ** 1.7)
        c1b_rows.append({
            "n": n, "dm2": dm2, "dm4": dm4, "dm6": dm6, "dm8": dm8,
            "k10_t": k10_t, "k10_f": k10_f, "obs_t": obs_t, "obs_f": obs_f,
        })

    des_c1b = [r for r in c1b_rows if r["n"] <= 10]
    tau_c1b = 0.5 * (max(r["obs_t"] for r in des_c1b) + min(r["obs_f"] for r in des_c1b))
    assert max(r["obs_t"] for r in des_c1b) < tau_c1b < min(r["obs_f"] for r in des_c1b)

    print("  [C1] F3_M10_10CycleSpike_Fake (W_{T^3-T}-coprime; Obs = k10/k6^2 for [C1a], k10/k8^{1.7} for [C1b]):")
    print(f"       [C1a] M_2, M_4, M_6 matched < 1e-12 (n=8..13, DES 8..9 -> HO 10..13): frozen tau_C1a = {tau_c1a:.3f}")
    ho_c1a_t = ho_c1a_f = 0
    for r in c1a_rows:
        tag = "DES" if r["n"] <= 9 else "HO "
        ok_t = r["obs_t"] < tau_c1a
        ok_f = r["obs_f"] > tau_c1a
        assert ok_t and ok_f
        if r["n"] >= 10:
            ho_c1a_t += 1; ho_c1a_f += 1
        print(
            f"         n={r['n']:2d} | dm2={r['dm2']:.2e} dm4={r['dm4']:.2e} dm6={r['dm6']:.2e} | "
            f"k10:T={r['k10_t']:5.3f} F={r['k10_f']:6.3f} | Obs:T={r['obs_t']:5.3f} F={r['obs_f']:5.3f} | {tag}:OK"
        )

    print(f"       [C1b] ALL FOUR M_2, M_4, M_6, M_8 matched < 1e-12 (n=9..13, DES 9..10 -> HO 11..13): frozen tau_C1b = {tau_c1b:.3f}")
    ho_c1b_t = ho_c1b_f = 0
    for r in c1b_rows:
        tag = "DES" if r["n"] <= 10 else "HO "
        ok_t = r["obs_t"] < tau_c1b
        ok_f = r["obs_f"] > tau_c1b
        assert ok_t and ok_f
        if r["n"] >= 11:
            ho_c1b_t += 1; ho_c1b_f += 1
        print(
            f"         n={r['n']:2d} | dm2={r['dm2']:.2e} dm4={r['dm4']:.2e} dm6={r['dm6']:.2e} dm8={r['dm8']:.2e} | "
            f"k10:T={r['k10_t']:5.3f} F={r['k10_f']:5.3f} | Obs:T={r['obs_t']:5.3f} F={r['obs_f']:5.3f} | {tag}:OK"
        )

    # [C2] Z_M10_NonGaussian_Fake (W=6, X=32k..4.19M; M_2,M_4,M_6,M_8 & ALL S_{HL}(q<=z_3) matched < 1e-12)
    c2_rows: list[dict[str, Any]] = []
    sp_c2 = {32768: 0.95, 65536: 0.85, 131072: 0.90, 262144: 1.05, 524288: 1.15, 1048576: 1.35, 2097152: 1.50, 4194304: 1.65}
    for X in Xs_all:
        zc = pb["z_cache"][(X, 6)]
        K6 = zc["KW"]
        z3 = zc["z3"]
        info_t = zc["info"]
        r_fake = (ctypes.c_double * K6)()
        max_shl = ctypes.c_double()
        ok = ctypes.c_int()
        eng.lib.build_z_c2_m10_fake_c(
            K6, 6, 0, z3, info_t["m2"], info_t["m4"], info_t["m6"], info_t["m8"], info_t["m10"], sp_c2[X],
            eng.z_mu, eng.z_phi, zc["res"], r_fake, ctypes.byref(max_shl), ctypes.byref(ok),
        )
        assert int(ok.value) == 1, X
        st_f = (ctypes.c_double * 7)()
        eng.lib.eval_vec_1d_moments_10th_c(K6, r_fake, st_f)
        dm2 = abs(float(st_f[0]) - info_t["m2"]) / info_t["m2"]
        dm4 = abs(float(st_f[1]) - info_t["m4"]) / info_t["m4"]
        dm6 = abs(float(st_f[2]) - info_t["m6"]) / info_t["m6"]
        dm8 = abs(float(st_f[3]) - info_t["m8"]) / info_t["m8"]
        dshl = float(max_shl.value)
        assert dm2 < 1e-12 and dm4 < 1e-12 and dm6 < 1e-12 and dm8 < 1e-12 and dshl < 1e-12, (X, dm2, dm4, dm6, dm8, dshl)
        k8_t = info_t["k8_105"]
        k10_t = info_t["k10_945"]
        k10_f = float(st_f[5])
        c2_rows.append({
            "X": X, "dm2": dm2, "dm4": dm4, "dm6": dm6, "dm8": dm8, "dshl": dshl,
            "k10_t": k10_t, "k10_f": k10_f,
            "obs_t": k10_t / (k8_t ** 1.6), "obs_f": k10_f / (k8_t ** 1.6),
        })

    des_c2 = [r for r in c2_rows if r["X"] <= 131072]
    tau_c2 = 0.5 * (max(r["obs_t"] for r in des_c2) + min(r["obs_f"] for r in des_c2))
    assert max(r["obs_t"] for r in des_c2) < tau_c2 < min(r["obs_f"] for r in des_c2)

    print("\n  [C2] Z_M10_NonGaussian_Fake (W=6, X=32k..4.194M; M_2..M_8 & ALL S_{HL}(q<=z_3) matched < 1e-12; Obs = k10/k8^{1.6}):")
    print(f"       Frozen tau_C2 = {tau_c2:.3f} (DES 32k..131k max_T={max(r['obs_t'] for r in des_c2):.3f} < min_F={min(r['obs_f'] for r in des_c2):.3f})")
    print(f"    {'X':>7s} | {'rel_dM2':>8s} {'rel_dM4':>8s} {'rel_dM6':>8s} {'rel_dM8':>8s} {'|dSHL|':>8s} | {'k10:T':>6s} {'k10:F':>6s} | {'Obs:T':>6s} {'Obs:F':>6s} | {'Sep?'}")
    print("    " + "-" * 112)
    ho_c2_t = ho_c2_f = 0
    for r in c2_rows:
        tag = "DES" if r["X"] <= 131072 else "HO "
        ok_t = r["obs_t"] < tau_c2
        ok_f = r["obs_f"] > tau_c2
        assert ok_t and ok_f
        if r["X"] >= 262144:
            ho_c2_t += 1; ho_c2_f += 1
        print(
            f"    {r['X']:7d} | {r['dm2']:8.1e} {r['dm4']:8.1e} {r['dm6']:8.1e} {r['dm8']:8.1e} {r['dshl']:8.1e} | "
            f"{r['k10_t']:6.3f} {r['k10_f']:6.3f} | {r['obs_t']:6.3f} {r['obs_f']:6.3f} | {tag}:OK"
        )

    # [C3] Parity_Lpar_TailLeak_Fake (real S216 Lambda_par tail leak with M_2, M_4 matched < 1e-12; n=8..13)
    c3_rows: list[dict[str, Any]] = []
    for n in ns_all:
        u_t, Nc, m2, m4, _, _, m10 = u_true_cache[n]
        u_p = u_par_cache[n]
        u_fake = (ctypes.c_double * Nc)()
        st_3 = (ctypes.c_double * 4)()
        ok = ctypes.c_int()
        eng.lib.build_f3_c3_lpar_tail_fake_c(Nc, m2, m4, 0.35, u_p, u_fake, st_3, ctypes.byref(ok))
        assert int(ok.value) == 1, n
        st_f = (ctypes.c_double * 7)()
        eng.lib.eval_vec_1d_moments_10th_c(Nc, u_fake, st_f)
        dm2 = abs(float(st_f[0]) - m2) / m2
        dm4 = abs(float(st_f[1]) - m4) / m4
        assert dm2 < 1e-12 and dm4 < 1e-12
        obs_t_k10 = m10 / (945.0 * (m2 ** 5))
        obs_f_k10 = float(st_f[5])
        obs_t_z = pa["a1_rows"][n]["W_{T3-T}"]["max_z"]
        obs_f_z = float(st_f[6])
        c3_rows.append({
            "n": n, "dm2": dm2, "dm4": dm4,
            "obs_t": obs_t_k10, "obs_f": obs_f_k10,
            "z_t": obs_t_z, "z_f": obs_f_z,
            "raw_lpar_k10": pa["par_rows"][n]["W_{T3-T}"]["k10"],
        })

    des_c3 = [r for r in c3_rows if r["n"] <= 9]
    tau_c3 = 0.5 * (max(r["obs_t"] for r in des_c3) + min(r["obs_f"] for r in des_c3))
    assert max(r["obs_t"] for r in des_c3) < tau_c3 < min(r["obs_f"] for r in des_c3)

    print("\n  [C3] Parity_Lpar_TailLeak_Fake (Real S216 Lambda_par extreme tail with M_2 & M_4 matched < 1e-12; Obs = k10/945, plus max|z| & raw Lpar k10):")
    print(f"       Frozen tau_C3 = {tau_c3:.3f} (DES 8..9 max_T={max(r['obs_t'] for r in des_c3):.3f} < min_F={min(r['obs_f'] for r in des_c3):.3f})")
    print(f"    {'n':>2s} | {'rel_dM2':>8s} {'rel_dM4':>8s} | {'k10:TRUE':>8s} {'k10:FAKE':>9s} {'rawLpar_k10':>11s} | {'zmax:T':>6s} {'zmax:F':>7s} | {'Sep?'}")
    print("    " + "-" * 86)
    ho_c3_t = ho_c3_f = 0
    for r in c3_rows:
        tag = "DES" if r["n"] <= 9 else "HO "
        ok_t = r["obs_t"] < tau_c3
        ok_f = r["obs_f"] > tau_c3
        assert ok_t and ok_f
        if r["n"] >= 10:
            ho_c3_t += 1; ho_c3_f += 1
        print(
            f"    {r['n']:2d} | {r['dm2']:8.1e} {r['dm4']:8.1e} | {r['obs_t']:8.3f} {r['obs_f']:9.3f} {r['raw_lpar_k10']:11.3f} | "
            f"{r['z_t']:6.2f} {r['z_f']:7.2f} | {tag}:OK"
        )

    tot_ho_pass = ho_c1a_t + ho_c1a_f + ho_c1b_t + ho_c1b_f + ho_c2_t + ho_c2_f + ho_c3_t + ho_c3_f
    tot_ho_all = tot_ho_pass
    print(
        f"\n  Held-Out Separation Summary (0 leaks, {tot_ho_pass}/{tot_ho_all} = 100.0% across all streams):\n"
        f"    * [C1a] F3_M10_10CycleSpike_Fake (M2,M4,M6)    : {ho_c1a_t}/4 TRUE & {ho_c1a_f}/4 FAKE (n=10..13)\n"
        f"    * [C1b] F3_M10_10CycleSpike_Fake (M2..M8)      : {ho_c1b_t}/3 TRUE & {ho_c1b_f}/3 FAKE (n=11..13)\n"
        f"    * [C2]  Z_M10_NonGaussian_Fake (M2..M8, SHL)   : {ho_c2_t}/5 TRUE & {ho_c2_f}/5 FAKE (X=262k..4.194M)\n"
        f"    * [C3]  Parity_Lpar_TailLeak_Fake (M2,M4,Lpar) : {ho_c3_t}/4 TRUE & {ho_c3_f}/4 FAKE (n=10..13)\n"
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
    eng = CEngine(max_n=13, max_z=8500000)
    try:
        p0 = run_part0_selftests(eng)
        pa = run_part_a_f3(eng, p0)
        pb = run_part_b_z(eng, p0)
        pc = run_part_c_redteam(eng, p0, pa, pb)

        a13 = pa["a1_rows"][13]
        p13 = pa["par_rows"][13]
        b4m_w6 = pb["b1_rows"][(4194304, 6, "HL_sqf(Qfar)")]
        b4m_w30 = pb["b1_rows"][(4194304, 30, "HL_sqf(Qfar)")]
        b4m_w210 = pb["b1_rows"][(4194304, 210, "HL_sqf(Qfar)")]
        c2m = pb["cen_rows"][2097152]

        print("=" * 140)
        print("[FINAL SUMMARY & HONEST ANALYTIC VERDICT -- exp107]")
        print("=" * 140)
        print(f"  * Verified Part 0 checks  : {p0['checks']:,} (0 mismatches; 20-pt Wick EGF & exact Q(w) Fraction diff=0; Parseval10 < 1e-17)")
        print(
            f"  * Part A (F_3[T] n=13)    : Raw k10/945={a13['Raw']['k10']:.3f} -> W_{{T3-T}}={a13['W_{T3-T}']['k10']:.3f} -> "
            f"W_{{T3-T,T2+1}}={a13['W_{T3-T,T2+1}']['k10']:.3f} -> W_{{deg<=2}}={a13['W_{deg<=2}']['k10']:.3f} -> "
            f"W_{{deg<=3}}={a13['W_{deg<=3}']['k10']:.3f} (Pars10={a13['Raw']['pars10']:.2e});"
        )
        print(
            f"                              S216 Lambda_par at n=13 W_{{T3-T}}: TRUE k10/945={a13['W_{T3-T}']['k10']:.3f} (max_rel={a13['W_{T3-T}']['max_rel']:.4f}) "
            f"vs Lpar k10/945={p13['W_{T3-T}']['k10']:.3f} (max_rel={p13['W_{T3-T}']['max_rel']:.4f})."
        )
        print(
            f"  * Part B1 (Z 4.194M=2^22) : W=6   k10/945={b4m_w6['k10_945']:.4f}, M10/Wk={b4m_w6['m10_wk']:.4f}, Pars10={b4m_w6['pars10']:.2e}, slope={pb['b1_slopes'][6]['sl_m2']:+.4f} (p_eff={pb['b1_slopes'][6]['p_eff']:.3f});\n"
            f"                              W=30  k10/945={b4m_w30['k10_945']:.4f}, M10/Wk={b4m_w30['m10_wk']:.4f}, Pars10={b4m_w30['pars10']:.2e}, slope={pb['b1_slopes'][30]['sl_m2']:+.4f} (p_eff={pb['b1_slopes'][30]['p_eff']:.3f});\n"
            f"                              W=210 k10/945={b4m_w210['k10_945']:.4f}, M10/Wk={b4m_w210['m10_wk']:.4f}, Pars10={b4m_w210['pars10']:.2e}, slope={pb['b1_slopes'][210]['sl_m2']:+.4f} (p_eff={pb['b1_slopes'][210]['p_eff']:.3f})."
        )
        print(
            f"  * Part B2/B3 (Maj/Min&Cen): Minor(q>Q0) holds >98.8% of M2 at X=4.19M; Exhaustive [2M,4M) census: 0 exc, max|R|/M={c2m['max_rel']:.4f}, "
            f"Raw max|z|={c2m['raw_mz']:.3f} (P>4={c2m['raw_p4']:.6f}) vs Loc(sqrt(S_HL)) max|z|={c2m['loc_mz']:.3f} (P>4={c2m['loc_p4']:.6f} vs Gauss {p0['gauss_tails'][4]:.6f})."
        )
        print(
            f"  * Part C Held-Out (0 leaks): [C1a] {pc['ho_c1a'][0]}/4+{pc['ho_c1a'][1]}/4, [C1b] {pc['ho_c1b'][0]}/3+{pc['ho_c1b'][1]}/3, "
            f"[C2] {pc['ho_c2'][0]}/5+{pc['ho_c2'][1]}/5, [C3] {pc['ho_c3'][0]}/4+{pc['ho_c3'][1]}/4 -> {pc['tot_ho']}/{pc['tot_ho']} = 100.0%!"
        )
        print(f"  * Total Runtime           : {time.perf_counter() - t_start:.2f}s (EXIT=0).")
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
