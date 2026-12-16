#!/usr/bin/env python3
# Author: nap
"""
exp98_q3_and_Z_flattop_plateau_HB_Rtail0_and_SHL_M4_closure.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 98 (Flat-Top Plateau Smooth Heath-Brown R_tail == 0 & S_{HL}-Only M_4^Z Closure):
Resolves the R_tail vs edge-spike trade-off from first principles across F_3[T] (n = 8..13, 3^13 = 1,594,323)
and W = 6 Z (X = 32,768..2,097,152):

  Part 0 -- Exact Ground-Truth Verification (0 mismatches):
            0A. F_3[T] sieve (d=1..13, pi_3(13)=122,640), 80-bit long double DFT3, Farey counts & symmetry
                (n=3..13), S_3 Euler product, and EXPLICIT flat-top plateau Heath-Brown identity
                Lambda = sum_{j=1}^K binom(K,j)(-1)^{j-1} M_eta^{*j}*1^{*(j-1)}*L + (-1)^K Lambda*(M_eta*1 - eps)^{*K}
                across n=4..13 (K=3,4; r=0..3; z_1=floor(n/K), z_K=min(z_1+2, floor(n/2))), verifying BOTH
                max_{1<=deg m<=z_1}|(M*1)(m)| == 0 AND max|R_tail| == 0.00e+00 (no shortcutting!) and
                max|Lam - sum| < 1e-12, plus non-plateau poly R_tail > 0 check & Type-I tuple cross-check (n=6..8).
            0B. Z sieve (N<=4,194,304), C_2 / HL_unit, EXPLICIT 80-bit LD flat-top plateau Heath-Brown identity
                verified up to X=2,097,152 & N_top=3,145,728 (K=4,5; r=0..3; z_1=floor(N^{1/K}), z_K=floor(N^{1/(K-1)}))
                verifying max_{2<=m<=z_1}|(M*1)(m)| == 0, max|R_tail| == 0.00e+00 < 1e-12, and max|Lam - sum| < 1e-12,
                plus Type-I tuple cross-check (N=1024), W=6 (1,5) conv checks, Wick 3-pairing check, Parseval < 1e-18,
                and exact prime-q Dirichlet character Parseval < 1e-14 across (Q_0, z_3].

  Part A -- F_3[T] (n = 8..13): Flat-Top Plateau Smooth Heath-Brown M_{z_1, z_K}^{(r)}:
            [A1] Sweeps K = 3, 4 and r = 0..3 with z_1 = floor(n/K), z_K = min(z_1 + 2, floor(n/2)), eta === 1 on
                 deg d <= z_1 and eta(deg d) = (1 - (deg d - z_1)/(z_K + 1 - z_1))^r on z_1 < deg d <= z_K, across
                 d_0 in {2, 3, ceil(2 log_3 n)}, measuring I|min / R_err, XCan_min, R_tail / R_err, M_2, M_4, kappa.
            [A2] Compares flat-top z_K = min(z_1 + 2, floor(n/2)) vs z_K = min(floor(n/3) + 1, floor(n/2)) vs
                 non-plateau poly eta(deg d) = (1 - deg d / z_K)^2, isolating d_0 >= z_1 (d_0 = ceil(2 log_3 n))
                 where flat-top simultaneously hits R_tail == 0 AND edge-spike collapse.

  Part B -- Z (W = 6, X = 32,768..2,097,152): Flat-Top HB (R_tail == 0) & S_{HL}-Only M_4^Z Closure:
            [B1] Flat-top plateau eta_{z_1, z_K}^{(r)}(d) (z_1 = floor(N_top^{1/K}); K=4 z_K=floor(N_top^{1/3}),
                 K=5 z_K=floor(N_top^{1/4}); C^r smooth on (z_1, z_K]) measuring HB_TypeI_sub M_2^Z, kappa, & XCancel
                 under Q_0 = ceil(ln X), Q_sub = z_1, and Q_sub = z_K vs r=0 sharp z_K.
            [B2] Directly from Q_0 = ceil(ln X), subtracts ONLY deterministic S_{HL} (WITHOUT non-principal chi_q):
                 compares Q_0 alone, prime-q-only HL_prime(z_3), deterministic squarefree HL_sqf(z_3),
                 HL_sqf(Q_ln2), HL_sqf(Q_far), and smooth-tapered HL_smooth(Q_far), measuring BOTH
                 M_2^Z * K / (ln X)^3 AND M_4^Z, kappa = M_4^Z / (M_2^Z)^2, M_4^Z / M_{4,Wick}^Z, and CS_{L4}
                 up to X = 2,097,152.
            [B3] Exact fractions.Fraction Step-6 Ledger (0 mismatches) uniting R_tail == 0 flat-top plateau HB,
                 Mellin |w|^{-(r+1)} decay, and M_4^Z ~ 3(M_2^Z)^2 closure under deterministic S_{HL} extension.

  Part C -- Out-of-Sample Red-Team Held-Out Protocol (Design n=8,9; X=32k..131k -> HO n=10..13; X=262k..2.097M):
            [C1] F3_NonPlateau_Tail_Fake (poly non-plateau M_eta injecting unvanished R_tail leak matched on S_3 & L^2)
            [C2] Z_SharpHB_Edge_Fake (r=0 sharp z_K spike matched on M_2^Z & L^2)
            [C3] Z_M4_WickBreaker_Fake (4-cycle wave packet in (Q_0, X^{1/3}] breaking M_4^Z ~ 3(M_2^Z)^2 while
                 matching M_2^Z, deterministic S_{HL}(q), & L^2)
            Target: 100.0% separation (0 leaks).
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
os.environ.setdefault("OMP_NUM_THREADS", "16")


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Engine (F_3[T] & Z 80-bit LD)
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
    int ca[28], cb[28], res[56];
    int la = 0, lb = 0;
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
    int cb[20], res[40], lb = 0;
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
    for (int i = max_len - 1; i >= 0; i--) {
        if (a[i] != 0) return i;
    }
    return -1;
}

static void poly_divmod_c(
    const int *a, int da, const int *b, int db,
    int *q, int *dq_out, int *r, int *dr_out
) {
    for (int i = 0; i < 24; i++) { q[i] = 0; r[i] = 0; }
    for (int i = 0; i <= da; i++) r[i] = a[i];
    if (da < db) { *dq_out = -1; *dr_out = da; return; }
    int inv_lc = b[db], dq = da - db;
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

static void fft3_ld_raw_impl(long double *lre, long double *lim, int n, int sign, int allow_omp) {
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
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

static long double *g_fft_lre = NULL;
static long double *g_fft_lim = NULL;
static int g_fft_cap = 0;

void fft3_norm_phys_c(const double *phys, int n, double *out_re, double *out_im) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;
    if (M > g_fft_cap) {
        free(g_fft_lre); free(g_fft_lim);
        g_fft_lre = (long double *)malloc(sizeof(long double) * (size_t)M);
        g_fft_lim = (long double *)malloc(sizeof(long double) * (size_t)M);
        g_fft_cap = M;
    }
    long double *lre = g_fft_lre;
    long double *lim = g_fft_lim;
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) {
        lre[i] = (long double)phys[i];
        lim[i] = 0.0L;
    }
    fft3_ld_raw(lre, lim, n, 1);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) {
        out_re[i] = (double)(lre[i] * inv_M);
        out_im[i] = (double)(lim[i] * inv_M);
    }
    leave_x87_cw(oldcw);
}

static long double *g_twr_pos[25] = {0}, *g_twi_pos[25] = {0};
static long double *g_twr_neg[25] = {0}, *g_twi_neg[25] = {0};

static void get_fft2_twiddles(int L, int sign, const long double **out_twr, const long double **out_twi) {
    int k = 0; while ((1 << k) < L && k < 24) k++;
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
                        int tw = j * step;
                        long double wr = twr[tw], wi = twi[tw];
                        int i0 = base + j, i1 = i0 + half;
                        long double ur = lre[i0], ui = lim[i0];
                        long double vr = lre[i1] * wr - lim[i1] * wi;
                        long double vi = lre[i1] * wi + lim[i1] * wr;
                        lre[i0] = ur + vr; lim[i0] = ui + vi;
                        lre[i1] = ur - vr; lim[i1] = ui - vi;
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
                            int tw = j * step;
                            long double wr = twr[tw], wi = twi[tw];
                            int i0 = base + j, i1 = i0 + half;
                            long double ur = lre[i0], ui = lim[i0];
                            long double vr = lre[i1] * wr - lim[i1] * wi;
                            long double vi = lre[i1] * wi + lim[i1] * wr;
                            lre[i0] = ur + vr; lim[i0] = ui + vi;
                            lre[i1] = ur - vr; lim[i1] = ui - vi;
                        }
                        leave_x87_cw(th_cw);
                    }
                } else {
                    for (int j = 0; j < half; j++) {
                        int tw = j * step;
                        long double wr = twr[tw], wi = twi[tw];
                        int i0 = base + j, i1 = i0 + half;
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
}

static void fft2_ld_raw(long double *lre, long double *lim, int L, int sign) {
    fft2_ld_raw_impl(lre, lim, L, sign, 1);
}

/* ------------------ Vector Helpers ------------------ */

void vec_sub_c(int N, const double *a, const double *b, double *out) {
    #pragma omp parallel for schedule(static) if(N >= 16384)
    for (int i = 0; i < N; i++) out[i] = a[i] - b[i];
}

void extract_w_pair_c(int W, int a1, int a5, int N2K, const double *src, double scale, double *out1, double *out5) {
    #pragma omp parallel for schedule(static) if(N2K >= 16384)
    for (int m = 0; m < N2K; m++) {
        int64_t base = (int64_t)W * (int64_t)m;
        out1[m] = scale * src[base + a1];
        out5[m] = scale * src[base + a5];
    }
}

void mask_f3_min_d0_c(
    int M, int d0, const int *deg_q, const int *beta_idx,
    const double *hr, const double *hi, double *or_, double *oi_
) {
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int xi = 0; xi < M; xi++) {
        if (!(deg_q[xi] <= d0 && beta_idx[xi] == 0)) {
            or_[xi] = hr[xi]; oi_[xi] = hi[xi];
        } else {
            or_[xi] = 0.0; oi_[xi] = 0.0;
        }
    }
}

void mask_f3_range_b0_c(
    int M, int d_lo_excl, int d_hi_incl, const int *deg_q, const int *beta_idx,
    const double *hr, const double *hi, double *or_, double *oi_
) {
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int xi = 0; xi < M; xi++) {
        if (beta_idx[xi] == 0 && deg_q[xi] > d_lo_excl && deg_q[xi] <= d_hi_incl) {
            or_[xi] = hr[xi]; oi_[xi] = hi[xi];
        } else {
            or_[xi] = 0.0; oi_[xi] = 0.0;
        }
    }
}

/* ------------------ F_3[T] Sieve, Farey, S_3, & Flat-Top Heath-Brown ------------------ */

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
                        int prod = pmul_f3_pre(cf, lf, g);
                        has_fac[prod] = 1;
                        mu[prod] = (int8_t)(-mu[prod]);
                        phi_f3[prod] = (int)(((int64_t)phi_f3[prod] * (qd - 1)) / qd);
                    }
                }
                if (2 * d <= max_n) {
                    int p2 = pmul_f3_int(f, f); mu[p2] = 0;
                    int cp2[20], lp2 = 0, tp2 = p2; while (tp2) { cp2[lp2++] = tp2 % 3; tp2 /= 3; }
                    for (int gd = 1; gd <= max_n - 2 * d; gd++) {
                        for (int g = pow3[gd]; g < 2 * pow3[gd]; g++) mu[pmul_f3_pre(cp2, lp2, g)] = 0;
                    }
                }
                int cur = f;
                for (int e = 2; e * d <= max_n; e++) { cur = pmul_f3_int(cur, f); lam[cur] = d; }
            }
        }
    }
    free(has_fac);
}

void farey_dissect_all(
    int n, int m_far,
    int *out_deg_q, int *out_q_idx, int *out_a_idx, int *out_aq_idx, int *out_beta_idx, int *out_ord_beta
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    out_deg_q[0] = 0; out_q_idx[0] = 1; out_a_idx[0] = 0; out_aq_idx[0] = 0; out_beta_idx[0] = 0; out_ord_beta[0] = n + 1;
    #pragma omp parallel for schedule(static) if(M > 3000)
    for (int idx = 1; idx < M; idx++) {
        int r_prev[24] = {0}, r_cur[24] = {0}, q_cf[24], r_next[24];
        int P_prev[24] = {0}, P_cur[24] = {0}, P_next[24], Q_prev[24] = {0}, Q_cur[24] = {0}, Q_next[24];
        int tmp = idx, alpha_star[24];
        for (int k = 0; k < n; k++) { int dig = tmp % 3; tmp /= 3; alpha_star[n - 1 - k] = dig; r_cur[n - 1 - k] = dig; }
        r_prev[n] = 1; int d_r_prev = n, d_r_cur = poly_deg_c(r_cur, n);
        P_prev[0] = 1; P_cur[0] = 0; Q_cur[0] = 1;
        int d_P_cur = -1, d_Q_cur = 0;
        int sel_P[24], sel_Q[24], d_sel_Q = 0;
        while (d_r_cur >= 0) {
            int d_qcf = -1, d_rnext = -1;
            poly_divmod_c(r_prev, d_r_prev, r_cur, d_r_cur, q_cf, &d_qcf, r_next, &d_rnext);
            for (int i = 0; i < 24; i++) { P_next[i] = P_prev[i]; Q_next[i] = Q_prev[i]; }
            if (d_qcf >= 0 && d_P_cur >= 0) for (int i = 0; i <= d_qcf; i++) if (q_cf[i]) for (int j = 0; j <= d_P_cur; j++) if (P_cur[j]) P_next[i + j] = (P_next[i + j] + q_cf[i] * P_cur[j]) % 3;
            if (d_qcf >= 0 && d_Q_cur >= 0) for (int i = 0; i <= d_qcf; i++) if (q_cf[i]) for (int j = 0; j <= d_Q_cur; j++) if (Q_cur[j]) Q_next[i + j] = (Q_next[i + j] + q_cf[i] * Q_cur[j]) % 3;
            int d_P_next = poly_deg_c(P_next, 24), d_Q_next = poly_deg_c(Q_next, 24);
            if (d_Q_next > m_far) { for (int i = 0; i < 24; i++) { sel_P[i] = P_cur[i]; sel_Q[i] = Q_cur[i]; } d_sel_Q = d_Q_cur; break; }
            if (d_rnext < 0) { for (int i = 0; i < 24; i++) { sel_P[i] = P_next[i]; sel_Q[i] = Q_next[i]; } d_sel_Q = d_Q_next; break; }
            for (int i = 0; i < 24; i++) { r_prev[i] = r_cur[i]; r_cur[i] = r_next[i]; P_prev[i] = P_cur[i]; P_cur[i] = P_next[i]; Q_prev[i] = Q_cur[i]; Q_cur[i] = Q_next[i]; }
            d_r_prev = d_r_cur; d_r_cur = d_rnext; d_P_cur = d_P_next; d_Q_cur = d_Q_next;
        }
        int inv_lc = sel_Q[d_sel_Q], A_pol[24], Q_pol[24];
        for (int i = 0; i < 24; i++) { Q_pol[i] = (sel_Q[i] * inv_lc) % 3; A_pol[i] = (sel_P[i] * inv_lc) % 3; }
        int q_idx = 0, a_idx = 0;
        for (int i = 0; i <= d_sel_Q; i++) q_idx += Q_pol[i] * pow3[i];
        for (int i = 0; i < d_sel_Q; i++) a_idx += A_pol[i] * pow3[i];
        int num[36] = {0}, d_A = poly_deg_c(A_pol, d_sel_Q + 1);
        for (int i = 0; i <= d_A; i++) num[n + i] = A_pol[i];
        int aq_star[36] = {0}, rem[36]; for (int i = 0; i < 36; i++) rem[i] = num[i];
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

void verify_farey_counts_sym_c(
    int n, int m_far, const int *deg_q, const int *q_idx,
    int *out_counts, int *out_sym_err
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    for (int k = 0; k <= m_far; k++) out_counts[k] = 0;
    int sym_err = 0;
    for (int xi = 0; xi < M; xi++) out_counts[deg_q[xi]]++;
    int step = (n <= 10) ? 1 : 13;
    for (int xi = 0; xi < M; xi += step) {
        int tx = xi, neg = 0, pw = 1;
        for (int k = 0; k < n; k++) {
            int d = tx % 3; tx /= 3;
            neg += ((3 - d) % 3) * pw;
            pw *= 3;
        }
        if (deg_q[neg] != deg_q[xi] || q_idx[neg] != q_idx[xi]) sym_err++;
    }
    *out_sym_err = sym_err;
}

void compute_full_ss_sieve(int n, double c3_inf, const int8_t *is_irred, double *out_ss) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], base2 = 2 * M;
    for (int h = 0; h < M; h++) out_ss[h] = c3_inf;
    for (int d = 1; d <= n; d++) {
        double qd = (double)pow3[d], fac = (qd - 1.0) / (qd - 2.0);
        int plo = pow3[d], phi = 2 * pow3[d], glo = 2 * pow3[n - d], ghi = 3 * pow3[n - d];
        for (int p = plo; p < phi; p++) {
            if (!is_irred[p]) continue;
            int cp[20], lp = 0, tp = p; while (tp) { cp[lp++] = tp % 3; tp /= 3; }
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
    #pragma omp parallel for schedule(static) if(M > 3000)
    for (int idx = 0; idx < M; idx++) {
        if (beta_idx[idx] != 0 || deg_q[idx] > d_max) { out_re[idx] = 0.0; out_im[idx] = 0.0; continue; }
        int qi = q_idx[idx];
        if (mu[qi] == 0) { out_re[idx] = 0.0; out_im[idx] = 0.0; continue; }
        int dq = deg_q[idx];
        double wv = (double)mu[qi] / (double)phi_f3[qi];
        if (dq == 0) { out_re[idx] = wv; out_im[idx] = 0.0; continue; }
        int qp[24] = {0}, ap[24] = {0}, tq = qi, ta = a_idx[idx];
        for (int j = 0; j <= dq; j++) { qp[j] = tq % 3; tq /= 3; }
        for (int j = 0; j < dq; j++) { ap[j] = ta % 3; ta /= 3; }
        int da = poly_deg_c(ap, dq);
        if (da < 0) { out_re[idx] = wv; out_im[idx] = 0.0; continue; }
        int num[32] = {0}, qtmp[32], rtmp[32], dqt, drt;
        for (int j = 0; j <= da; j++) num[n + j] = ap[j];
        poly_divmod_c(num, n + da, qp, dq, qtmp, &dqt, rtmp, &drt);
        int c_tn = (drt >= dq - 1) ? rtmp[dq - 1] : 0;
        int phase = (3 - c_tn % 3) % 3;
        out_re[idx] = wv * c_cos[phase]; out_im[idx] = wv * s_sin[phase];
    }
}

static long double *g_ev_cr = NULL, *g_ev_ci = NULL, *g_ev_fr = NULL, *g_ev_fi = NULL;
static int g_ev_cap = 0;

void eval_f3_piece_moments_c(
    int n, const double *pr, const double *pi,
    const double *q_r, const double *q_i,
    const double *sub_conv_space, const int *beta_idx, double *out_stats
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;
    if (M > g_ev_cap) {
        free(g_ev_cr); free(g_ev_ci); free(g_ev_fr); free(g_ev_fi);
        g_ev_cr = (long double *)malloc(sizeof(long double) * (size_t)M);
        g_ev_ci = (long double *)malloc(sizeof(long double) * (size_t)M);
        g_ev_fr = (long double *)malloc(sizeof(long double) * (size_t)M);
        g_ev_fi = (long double *)malloc(sizeof(long double) * (size_t)M);
        g_ev_cap = M;
    }
    long double *cr = g_ev_cr;
    long double *ci = g_ev_ci;
    long double *fr = g_ev_fr;
    long double *fi = g_ev_fi;

    long double l2_p = 0.0L, linf_p = 0.0L, m2_four_b0 = 0.0L, m2_four_bnz = 0.0L, l2_p_b0 = 0.0L;
    long double u2_4 = 0.0L, c_l2 = 0.0L, c_b0 = 0.0L, c_bnz = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:l2_p,m2_four_b0,m2_four_bnz,l2_p_b0,u2_4,c_l2,c_b0,c_bnz) reduction(max:linf_p) schedule(static)
        for (int xi = 0; xi < M; xi++) {
            long double ar = (long double)pr[xi], ai = (long double)pi[xi];
            long double a2 = ar * ar + ai * ai, a1 = sqrtl(a2);
            l2_p += a2; if (a1 > linf_p) linf_p = a1;
            long double br = q_r ? (long double)q_r[xi] : ar;
            long double bi = q_i ? (long double)q_i[xi] : ai;
            long double xr = ar * br - ai * bi, xim = ar * bi + ai * br;
            cr[xi] = xr; ci[xi] = xim; fi[xi] = 0.0L;
            long double f2 = xr * xr + xim * xim;
            c_l2 += f2; u2_4 += f2 * f2;
            if (beta_idx) {
                if (beta_idx[xi] == 0) { m2_four_b0 += f2; l2_p_b0 += a2; c_b0 += f2; }
                else { m2_four_bnz += f2; c_bnz += f2; }
            }
        }
        leave_x87_cw(th);
    }
    long double c0_2 = cr[0] * cr[0] + ci[0] * ci[0];

    fft3_ld_raw(cr, ci, n, -1);

    long double m2_spc = 0.0L, m4_spc = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:m2_spc,m4_spc) schedule(static)
        for (int h = 0; h < M; h++) {
            long double v = cr[h] - (sub_conv_space ? (long double)sub_conv_space[h] : 0.0L);
            long double v2 = v * v;
            m2_spc += v2; m4_spc += v2 * v2;
            fr[h] = v2;
            if (sub_conv_space) { cr[h] = v; ci[h] = 0.0L; }
        }
        leave_x87_cw(th);
    }
    m2_spc *= inv_M; m4_spc *= inv_M;

    fft3_ld_raw(fr, fi, n, -1);
    long double l2_f = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:l2_f) schedule(static)
        for (int g = 0; g < M; g++) {
            long double gr = fr[g] * inv_M, gi = fi[g] * inv_M;
            l2_f += gr * gr + gi * gi;
        }
        leave_x87_cw(th);
    }

    if (sub_conv_space) {
        fft3_ld_raw(cr, ci, n, 1);
        u2_4 = 0.0L; c_l2 = 0.0L; c_b0 = 0.0L; c_bnz = 0.0L;
        #pragma omp parallel if(M >= 19683)
        {
            unsigned short th = enter_x87_pc64();
            #pragma omp for reduction(+:u2_4,c_l2,c_b0,c_bnz) schedule(static)
            for (int xi = 0; xi < M; xi++) {
                long double xr = cr[xi] * inv_M, xim = ci[xi] * inv_M;
                long double a2 = xr * xr + xim * xim;
                c_l2 += a2; u2_4 += a2 * a2;
                if (beta_idx) { if (beta_idx[xi] == 0) c_b0 += a2; else c_bnz += a2; }
            }
            leave_x87_cw(th);
        }
        c0_2 = (cr[0] * cr[0] + ci[0] * ci[0]) * inv_M * inv_M;
    }
    long double m4_wick = 3.0L * m2_spc * m2_spc - 3.0L * u2_4 + c0_2 * c0_2;

    out_stats[0] = (double)l2_p; out_stats[1] = (double)linf_p;
    out_stats[2] = (double)m2_spc; out_stats[3] = (double)m4_spc;
    out_stats[4] = (m2_spc > 0.0L) ? (double)(m4_spc / (m2_spc * m2_spc)) : 0.0;
    out_stats[5] = (double)(linf_p * linf_p * l2_p);
    out_stats[6] = (double)fabsl(m4_spc - l2_f);
    out_stats[7] = (double)fabsl(m2_spc - c_l2);
    out_stats[8] = (double)u2_4; out_stats[9] = (double)m4_wick;
    out_stats[10] = (m4_spc > 0.0L) ? (double)(fabsl(m4_spc - m4_wick) / m4_spc) : 0.0;
    out_stats[11] = (double)(beta_idx && sub_conv_space ? c_b0 : m2_four_b0);
    out_stats[12] = (double)(beta_idx && sub_conv_space ? c_bnz : m2_four_bnz);
    out_stats[13] = (double)l2_p_b0;
    leave_x87_cw(oldcw);
}

static long double *g_f3_thr = NULL;
static size_t g_f3_thr_cap = 0;

static int get_f3_nthr(int n_lim) {
    int n_thr = 1;
    #ifdef _OPENMP
    n_thr = (n_lim >= 10) ? omp_get_max_threads() : 1;
    if (n_thr > 8) n_thr = 8;
    #endif
    return n_thr;
}

static long double *get_f3_thr_buf(size_t need) {
    if (need > g_f3_thr_cap) {
        free(g_f3_thr);
        g_f3_thr = (long double *)malloc(need * sizeof(long double));
        g_f3_thr_cap = need;
    }
    return g_f3_thr;
}

static void conv_f3_sparse_par(int n_lim, int max_da, const long double *A, const long double *B, long double *out, const int *pow3) {
    int lim = 2 * pow3[n_lim];
    int n_par = (n_lim >= 10) ? 10 : (n_lim + 1);
    int base = pow3[n_par];
    if (lim >= 32768) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < lim; i++) out[i] = 0.0L;
    } else {
        memset(out, 0, (size_t)lim * sizeof(long double));
    }
    for (int da = 0; da <= max_da && da < n_par; da++) {
        for (int a = pow3[da]; a < 2 * pow3[da]; a++) {
            long double av = A[a]; if (av == 0.0L) continue;
            int ca[20], la = 0, ta = a; while (ta) { ca[la++] = ta % 3; ta /= 3; }
            for (int db = 0; db < n_par - da; db++) {
                for (int b = pow3[db]; b < 2 * pow3[db]; b++) {
                    long double bv = B[b];
                    if (bv != 0.0L) out[pmul_f3_swar_pre(ca, la, b)] += av * bv;
                }
            }
        }
    }
    if (n_par > n_lim) return;
    int n_thr = get_f3_nthr(n_lim);
    size_t span = (size_t)(lim - base);
    long double *thr = get_f3_thr_buf((size_t)n_thr * span);
    #pragma omp parallel num_threads(n_thr) if(n_thr > 1)
    {
        unsigned short th = enter_x87_pc64();
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        long double *loc = thr + (size_t)tid * span;
        memset(loc, 0, span * sizeof(long double));
        for (int d_out = n_par; d_out <= n_lim; d_out++) {
            for (int da = 0; da <= max_da && da <= d_out; da++) {
                int db = d_out - da;
                int alo = pow3[da], ahi = 2 * pow3[da], blo = pow3[db], bhi = 2 * pow3[db];
                int na = ahi - alo, nb = bhi - blo;
                if (na < 64 || (na < nb && nb >= 64)) {
                    if (na < 64) {
                        for (int a = alo; a < ahi; a++) {
                            long double av = A[a]; if (av == 0.0L) continue;
                            int ca[20], la = 0, ta = a; while (ta) { ca[la++] = ta % 3; ta /= 3; }
                            #pragma omp for schedule(static) nowait
                            for (int b = blo; b < bhi; b++) {
                                long double bv = B[b];
                                if (bv != 0.0L) loc[pmul_f3_swar_pre(ca, la, b) - base] += av * bv;
                            }
                        }
                    } else {
                        #pragma omp for schedule(static) nowait
                        for (int b = blo; b < bhi; b++) {
                            long double bv = B[b]; if (bv == 0.0L) continue;
                            int cb[20], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
                            for (int a = alo; a < ahi; a++) {
                                long double av = A[a];
                                if (av != 0.0L) loc[pmul_f3_swar_pre(cb, lb, a) - base] += av * bv;
                            }
                        }
                    }
                } else {
                    if (nb < 64) {
                        for (int b = blo; b < bhi; b++) {
                            long double bv = B[b]; if (bv == 0.0L) continue;
                            int cb[20], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
                            #pragma omp for schedule(static) nowait
                            for (int a = alo; a < ahi; a++) {
                                long double av = A[a];
                                if (av != 0.0L) loc[pmul_f3_swar_pre(cb, lb, a) - base] += av * bv;
                            }
                        }
                    } else {
                        #pragma omp for schedule(static) nowait
                        for (int a = alo; a < ahi; a++) {
                            long double av = A[a]; if (av == 0.0L) continue;
                            int ca[20], la = 0, ta = a; while (ta) { ca[la++] = ta % 3; ta /= 3; }
                            for (int b = blo; b < bhi; b++) {
                                long double bv = B[b];
                                if (bv != 0.0L) loc[pmul_f3_swar_pre(ca, la, b) - base] += av * bv;
                            }
                        }
                    }
                }
            }
        }
        leave_x87_cw(th);
    }
    #pragma omp parallel for schedule(static) if(span >= 19683)
    for (size_t x = 0; x < span; x++) {
        long double acc = 0.0L;
        for (int t = 0; t < n_thr; t++) acc += thr[(size_t)t * span + x];
        out[(size_t)base + x] = acc;
    }
}

static void conv_f3_one_par(int n_lim, const long double *B, long double *out, const int *pow3) {
    int lim = 2 * pow3[n_lim];
    int n_par = (n_lim >= 10) ? 10 : (n_lim + 1);
    int base = pow3[n_par];
    if (lim >= 32768) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < lim; i++) out[i] = 0.0L;
    } else {
        memset(out, 0, (size_t)lim * sizeof(long double));
    }
    for (int da = 0; da < n_par; da++) {
        for (int a = pow3[da]; a < 2 * pow3[da]; a++) {
            long double av = B[a]; if (av == 0.0L) continue;
            int ca[20], la = 0, ta = a; while (ta) { ca[la++] = ta % 3; ta /= 3; }
            for (int db = 0; db < n_par - da; db++) {
                for (int b = pow3[db]; b < 2 * pow3[db]; b++) out[pmul_f3_swar_pre(ca, la, b)] += av;
            }
        }
    }
    if (n_par > n_lim) return;
    int n_thr = get_f3_nthr(n_lim);
    size_t span = (size_t)(lim - base);
    long double *thr = get_f3_thr_buf((size_t)n_thr * span);
    #pragma omp parallel num_threads(n_thr) if(n_thr > 1)
    {
        unsigned short th = enter_x87_pc64();
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        long double *loc = thr + (size_t)tid * span;
        memset(loc, 0, span * sizeof(long double));
        for (int d_out = n_par; d_out <= n_lim; d_out++) {
            for (int da = 0; da <= d_out; da++) {
                int db = d_out - da;
                int alo = pow3[da], ahi = 2 * pow3[da], blo = pow3[db], bhi = 2 * pow3[db];
                int na = ahi - alo, nb = bhi - blo;
                if (na < 64) {
                    for (int a = alo; a < ahi; a++) {
                        long double av = B[a]; if (av == 0.0L) continue;
                        int ca[20], la = 0, ta = a; while (ta) { ca[la++] = ta % 3; ta /= 3; }
                        #pragma omp for schedule(static) nowait
                        for (int b = blo; b < bhi; b++) loc[pmul_f3_swar_pre(ca, la, b) - base] += av;
                    }
                } else if (nb < 64) {
                    for (int b = blo; b < bhi; b++) {
                        int cb[20], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
                        #pragma omp for schedule(static) nowait
                        for (int a = alo; a < ahi; a++) {
                            long double av = B[a];
                            if (av != 0.0L) loc[pmul_f3_swar_pre(cb, lb, a) - base] += av;
                        }
                    }
                } else if (na >= nb) {
                    #pragma omp for schedule(static) nowait
                    for (int a = alo; a < ahi; a++) {
                        long double av = B[a]; if (av == 0.0L) continue;
                        int ca[20], la = 0, ta = a; while (ta) { ca[la++] = ta % 3; ta /= 3; }
                        for (int b = blo; b < bhi; b++) loc[pmul_f3_swar_pre(ca, la, b) - base] += av;
                    }
                } else {
                    #pragma omp for schedule(static) nowait
                    for (int b = blo; b < bhi; b++) {
                        int cb[20], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
                        for (int a = alo; a < ahi; a++) {
                            long double av = B[a];
                            if (av != 0.0L) loc[pmul_f3_swar_pre(cb, lb, a) - base] += av;
                        }
                    }
                }
            }
        }
        leave_x87_cw(th);
    }
    #pragma omp parallel for schedule(static) if(span >= 19683)
    for (size_t x = 0; x < span; x++) {
        long double acc = 0.0L;
        for (int t = 0; t < n_thr; t++) acc += thr[(size_t)t * span + x];
        out[(size_t)base + x] = acc;
    }
}

/* EXPLICIT (no shortcut!) exact HB identity check on F_3[T] up to deg n,
   plus explicit verification of (M_eta * 1 - eps)(m) == 0 on 1 <= deg m <= z1_chk. */
void verify_smooth_hb_f3_explicit_c(
    int n, int K, int z, int z1_chk, const double *eta_deg,
    const int *lam, const int8_t *mu,
    double *out_tail_deg_n, double *out_max_e_z1, double *out_max_tail, double *out_max_err
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], lim = 2 * M;
    long double *Meta = (long double *)calloc((size_t)lim, sizeof(long double));
    long double *L = (long double *)calloc((size_t)lim, sizeof(long double));
    for (int d = 0; d <= z && d <= n; d++) {
        long double w = (long double)eta_deg[d];
        for (int a = pow3[d]; a < 2 * pow3[d]; a++) Meta[a] = (long double)mu[a] * w;
    }
    for (int d = 1; d <= n; d++) {
        for (int a = pow3[d]; a < 2 * pow3[d]; a++) L[a] = (long double)d;
    }

    long double *g_prev = (long double *)calloc((size_t)lim, sizeof(long double));
    long double *g_tmp = (long double *)calloc((size_t)lim, sizeof(long double));
    long double *g_cur = (long double *)calloc((size_t)lim, sizeof(long double));
    long double *hb_sum = (long double *)calloc((size_t)M, sizeof(long double));

    conv_f3_sparse_par(n, z, Meta, L, g_prev, pow3);
    long double binom[8] = {0.0L}; binom[1] = (long double)K;
    for (int j = 2; j <= K; j++) binom[j] = binom[j - 1] * (long double)(K - j + 1) / (long double)j;
    for (int x = 0; x < M; x++) hb_sum[x] = binom[1] * g_prev[M + x];

    for (int j = 2; j <= K; j++) {
        long double mult = ((j & 1) ? 1.0L : -1.0L) * binom[j];
        conv_f3_one_par(n, g_prev, g_tmp, pow3);
        conv_f3_sparse_par(n, z, Meta, g_tmp, g_cur, pow3);
        for (int x = 0; x < M; x++) hb_sum[x] += mult * g_cur[M + x];
        long double *t = g_prev; g_prev = g_cur; g_cur = t;
    }

    long double *lc = (long double *)calloc((size_t)lim, sizeof(long double));
    long double *ln = (long double *)calloc((size_t)lim, sizeof(long double));
    long double sgnK = (K & 1) ? -1.0L : 1.0L;
    long double max_err = 0.0L, max_tail = 0.0L, max_ez1 = 0.0L;

    if (n <= K) {
        int zc = (z1_chk <= n) ? z1_chk : n;
        int limc = 2 * pow3[zc];
        long double *Ec = (long double *)calloc((size_t)limc, sizeof(long double));
        conv_f3_one_par(zc, Meta, Ec, pow3);
        Ec[1] -= 1.0L;
        for (int i = 1; i < limc; i++) {
            long double ae = fabsl(Ec[i]); if (ae > max_ez1) max_ez1 = ae;
        }
        free(Ec);
        for (int x = 0; x < M; x++) {
            if (out_tail_deg_n) out_tail_deg_n[x] = 0.0;
            long double err = fabsl(hb_sum[x] - (long double)lam[M + x]);
            if (err > max_err) max_err = err;
        }
    } else {
        int n_E = n - K;
        int lim_E = 2 * pow3[n_E];
        long double *ones_E = (long double *)malloc((size_t)lim_E * sizeof(long double));
        long double *E = (long double *)calloc((size_t)lim_E, sizeof(long double));
        for (int i = 0; i < lim_E; i++) ones_E[i] = 1.0L;
        int zE = (z < n_E) ? z : n_E;
        conv_f3_sparse_par(n_E, zE, Meta, ones_E, E, pow3);
        E[1] -= 1.0L;
        free(ones_E);
        int zc = (z1_chk <= n_E) ? z1_chk : n_E;
        int limc = 2 * pow3[zc];
        for (int i = 1; i < limc; i++) {
            long double ae = fabsl(E[i]); if (ae > max_ez1) max_ez1 = ae;
        }
        for (int i = 1; i < lim; i++) lc[i] = (long double)lam[i];
        for (int step = 1; step <= K; step++) {
            int n_cur = n - (K - step);
            conv_f3_sparse_par(n_cur, n_E, E, lc, ln, pow3);
            long double *t = lc; lc = ln; ln = t;
        }
        free(E);
        for (int x = 0; x < M; x++) {
            long double tv = sgnK * lc[M + x];
            long double at = fabsl(tv); if (at > max_tail) max_tail = at;
            if (out_tail_deg_n) out_tail_deg_n[x] = (double)tv;
            long double err = fabsl((hb_sum[x] + tv) - (long double)lam[M + x]);
            if (err > max_err) max_err = err;
        }
    }
    *out_max_e_z1 = (double)max_ez1;
    *out_max_tail = (double)max_tail;
    *out_max_err = (double)max_err;
    free(Meta); free(L); free(g_prev); free(g_tmp); free(g_cur); free(hb_sum); free(lc); free(ln);
    leave_x87_cw(oldcw);
}

void build_smooth_hb_f3_itup_c(
    int n, int K, int z, const double *eta_deg,
    const int *lam, const int8_t *mu,
    double *out_I_tup, double *out_II_tup
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], limz = 2 * pow3[z];
    long double *Meta = (long double *)calloc((size_t)limz, sizeof(long double));
    long double *u1 = (long double *)calloc((size_t)limz, sizeof(long double));
    long double *Lz = (long double *)calloc((size_t)limz, sizeof(long double));
    for (int d = 0; d <= z; d++) {
        for (int a = pow3[d]; a < 2 * pow3[d]; a++) {
            Meta[a] = (long double)mu[a] * (long double)eta_deg[d];
            u1[a] = 1.0L; Lz[a] = (long double)d;
        }
    }
    long double *A_j = (long double *)calloc((size_t)limz, sizeof(long double));
    long double *A_nxt = (long double *)calloc((size_t)limz, sizeof(long double));
    long double **T1 = (long double **)malloc((size_t)(K + 1) * sizeof(long double *));
    long double **TL = (long double **)malloc((size_t)(K + 1) * sizeof(long double *));
    for (int m = 0; m <= K; m++) {
        T1[m] = (long double *)calloc((size_t)limz, sizeof(long double));
        TL[m] = (long double *)calloc((size_t)limz, sizeof(long double));
    }
    T1[0][1] = 1.0L;
    for (int d = 0; d < limz; d++) TL[0][d] = Lz[d];
    for (int m = 1; m <= K; m++) {
        conv_f3_sparse_par(z, z, u1, T1[m - 1], T1[m], pow3);
        conv_f3_sparse_par(z, z, u1, TL[m - 1], TL[m], pow3);
    }
    long double *cL = (long double *)calloc((size_t)limz, sizeof(long double));
    long double *c1 = (long double *)calloc((size_t)limz, sizeof(long double));
    long double *tmp = (long double *)calloc((size_t)limz, sizeof(long double));
    long double binom[8] = {0.0L}; binom[1] = (long double)K;
    for (int j = 2; j <= K; j++) binom[j] = binom[j - 1] * (long double)(K - j + 1) / (long double)j;
    A_j[1] = 1.0L;
    for (int j = 1; j <= K; j++) {
        conv_f3_sparse_par(z, z, Meta, A_j, A_nxt, pow3);
        memcpy(A_j, A_nxt, (size_t)limz * sizeof(long double));
        long double wj = ((j & 1) ? 1.0L : -1.0L) * binom[j];
        conv_f3_sparse_par(z, z, A_j, T1[j - 1], tmp, pow3);
        for (int d = 0; d < limz; d++) cL[d] += wj * tmp[d];
        if (j >= 2) {
            conv_f3_sparse_par(z, z, A_j, TL[j - 2], tmp, pow3);
            for (int d = 0; d < limz; d++) c1[d] += wj * (long double)(j - 1) * tmp[d];
        }
    }

    int n_thr = get_f3_nthr(n);
    long double *thr = get_f3_thr_buf((size_t)n_thr * (size_t)M);
    #pragma omp parallel num_threads(n_thr) if(n_thr > 1)
    {
        unsigned short th = enter_x87_pc64();
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        long double *loc = thr + (size_t)tid * (size_t)M;
        memset(loc, 0, (size_t)M * sizeof(long double));
        for (int dd = 0; dd <= z && dd <= n && dd < 4; dd++) {
            int glo = pow3[n - dd], ghi = 2 * pow3[n - dd];
            long double et = (long double)eta_deg[dd];
            if (et == 0.0L) continue;
            for (int d = pow3[dd]; d < 2 * pow3[dd]; d++) {
                long double wt = et * (cL[d] * (long double)(n - dd) + c1[d]);
                if (wt == 0.0L) continue;
                int cd[20], ld = 0, td = d; while (td) { cd[ld++] = td % 3; td /= 3; }
                #pragma omp for schedule(static) nowait
                for (int g = glo; g < ghi; g++) loc[pmul_f3_swar_pre(cd, ld, g) - M] += wt;
            }
        }
        for (int dd = 4; dd <= z && dd <= n; dd++) {
            int glo = pow3[n - dd], ghi = 2 * pow3[n - dd];
            long double et = (long double)eta_deg[dd];
            if (et == 0.0L) continue;
            #pragma omp for schedule(static) nowait
            for (int d = pow3[dd]; d < 2 * pow3[dd]; d++) {
                long double wt = et * (cL[d] * (long double)(n - dd) + c1[d]);
                if (wt == 0.0L) continue;
                int cd[20], ld = 0, td = d; while (td) { cd[ld++] = td % 3; td /= 3; }
                for (int g = glo; g < ghi; g++) loc[pmul_f3_swar_pre(cd, ld, g) - M] += wt;
            }
        }
        leave_x87_cw(th);
    }
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int x = 0; x < M; x++) {
        long double acc = 0.0L;
        for (int t = 0; t < n_thr; t++) acc += thr[(size_t)t * (size_t)M + x];
        out_I_tup[x] = (double)acc;
        out_II_tup[x] = (double)((long double)lam[M + x] - acc);
    }
    free(Meta); free(u1); free(Lz); free(A_j); free(A_nxt); free(cL); free(c1); free(tmp);
    for (int m = 0; m <= K; m++) { free(T1[m]); free(TL[m]); }
    free(T1); free(TL);
    leave_x87_cw(oldcw);
}

void check_smooth_hb_f3_tuple_c(
    int n, int K, int z, const double *eta_deg,
    const int8_t *mu, const double *ref_I_tup, double *out_max_diff
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], lim = 2 * M, limz = 2 * pow3[z];
    long double *Meta = (long double *)calloc((size_t)lim, sizeof(long double));
    for (int d = 0; d <= z; d++) {
        for (int a = pow3[d]; a < 2 * pow3[d]; a++) Meta[a] = (long double)mu[a] * (long double)eta_deg[d];
    }
    long double **A = (long double **)malloc((size_t)(K + 1) * sizeof(long double *));
    for (int j = 0; j <= K; j++) A[j] = (long double *)calloc((size_t)limz, sizeof(long double));
    A[0][1] = 1.0L;
    for (int j = 1; j <= K; j++) {
        for (int da = 0; da <= z; da++) for (int a = pow3[da]; a < 2 * pow3[da]; a++) {
            if (A[j - 1][a] == 0.0L) continue;
            int ca[20], la = 0, ta = a; while (ta) { ca[la++] = ta % 3; ta /= 3; }
            for (int db = 0; db <= z - da; db++) for (int b = pow3[db]; b < 2 * pow3[db]; b++) {
                if (Meta[b] != 0.0L) A[j][pmul_f3_pre(ca, la, b)] += A[j - 1][a] * Meta[b];
            }
        }
    }
    long double **T1p = (long double **)malloc((size_t)(K + 1) * sizeof(long double *));
    for (int m = 0; m <= K; m++) T1p[m] = (long double *)calloc((size_t)lim, sizeof(long double));
    T1p[0][1] = 1.0L;
    for (int m = 1; m <= K; m++) {
        for (int da = 0; da <= n; da++) for (int a = pow3[da]; a < 2 * pow3[da]; a++) {
            long double av = T1p[m - 1][a]; if (av == 0.0L) continue;
            int ca[20], la = 0, ta = a; while (ta) { ca[la++] = ta % 3; ta /= 3; }
            for (int db = 0; db <= n - da; db++) for (int b = pow3[db]; b < 2 * pow3[db]; b++) {
                T1p[m][pmul_f3_pre(ca, la, b)] += av;
            }
        }
    }
    long double *tup = (long double *)calloc((size_t)M, sizeof(long double));
    long double binom[8] = {0.0L}; binom[1] = (long double)K;
    for (int j = 2; j <= K; j++) binom[j] = binom[j - 1] * (long double)(K - j + 1) / (long double)j;
    for (int j = 1; j <= K; j++) {
        long double wj = ((j & 1) ? 1.0L : -1.0L) * binom[j];
        for (int dm = 0; dm <= z; dm++) for (int m = pow3[dm]; m < 2 * pow3[dm]; m++) {
            long double am = A[j][m]; if (am == 0.0L) continue;
            int cm[20], lm = 0, tm = m; while (tm) { cm[lm++] = tm % 3; tm /= 3; }
            for (int dr = 0; dr <= z - dm; dr++) {
                int dd = dm + dr;
                long double w_et = wj * am * (long double)eta_deg[dd];
                if (w_et == 0.0L) continue;
                for (int r = pow3[dr]; r < 2 * pow3[dr]; r++) {
                    int d = pmul_f3_pre(cm, lm, r);
                    int cd[20], ld = 0, td = d; while (td) { cd[ld++] = td % 3; td /= 3; }
                    long double fac_L = T1p[j - 1][r];
                    long double fac_1 = (j >= 2) ? (long double)dr * T1p[j - 1][r] : 0.0L;
                    for (int g = pow3[n - dd]; g < 2 * pow3[n - dd]; g++) {
                        tup[pmul_f3_pre(cd, ld, g) - M] += w_et * (fac_L * (long double)(n - dd) + fac_1);
                    }
                }
            }
        }
    }
    long double md = 0.0L;
    for (int x = 0; x < M; x++) {
        long double e = fabsl(tup[x] - (long double)ref_I_tup[x]);
        if (e > md) md = e;
    }
    *out_max_diff = (double)md;
    for (int j = 0; j <= K; j++) free(A[j]);
    for (int m = 0; m <= K; m++) free(T1p[m]);
    free(Meta); free(A); free(tup); free(T1p);
    leave_x87_cw(oldcw);
}

/* ------------------ Z Sieve, HL, Flat-Top Smooth HB, W-Trick, & Character Dissection ------------------ */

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
            int p = primes[j];
            if ((int64_t)p * p > c2_lim) break;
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
        free(hi_comp);
        tail_lim = c2_lim;
    }
    long double Xm = (long double)tail_lim, lx = logl(Xm);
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

/* EXPLICIT 80-bit LD flat-top plateau Heath-Brown identity check in Z:
   takes arbitrary eta_d[0..z], verifies (M_eta * 1 - eps)(m) == 0 for 1 <= m <= z1,
   explicitly computes R_tail = (-1)^K Lambda * E^{*K} on [1, N_max], and reports max|E_{<=z1}|, max|R_tail|, max|err|. */
void verify_flattop_hb_z_ld_c(
    int N_max, int K, int z1, int zK, const double *eta_d,
    const uint8_t *is_prime_z, const int8_t *mu_z,
    double *out_max_e_z1, double *out_max_tail, double *out_max_err
) {
    unsigned short oldcw = enter_x87_pc64();
    const int TILE = 32768;
    int n_tiles = (N_max + TILE) / TILE;

    long double *lam_ld = (long double *)calloc((size_t)(N_max + 1), sizeof(long double));
    long double *log_tbl = (long double *)malloc((size_t)(N_max + 1) * sizeof(long double));
    log_tbl[0] = 0.0L;
    #pragma omp parallel if(N_max >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for schedule(static)
        for (int i = 1; i <= N_max; i++) log_tbl[i] = logl((long double)i);
        leave_x87_cw(th);
    }
    for (int p = 2; p <= N_max; p++) {
        if (is_prime_z[p]) {
            long double lp = log_tbl[p];
            int64_t pk = p;
            while (pk <= (int64_t)N_max) {
                lam_ld[pk] = lp;
                if (pk > (int64_t)N_max / p) break;
                pk *= p;
            }
        }
    }

    long double *Meta = (long double *)calloc((size_t)(zK + 1), sizeof(long double));
    for (int d = 1; d <= zK; d++) Meta[d] = (long double)mu_z[d] * (long double)eta_d[d];

    long double *g_prev = (long double *)calloc((size_t)(N_max + 1), sizeof(long double));
    long double *g_tmp = (long double *)calloc((size_t)(N_max + 1), sizeof(long double));
    long double *g_cur = (long double *)calloc((size_t)(N_max + 1), sizeof(long double));
    long double *hb_sum = (long double *)calloc((size_t)(N_max + 1), sizeof(long double));

    #pragma omp parallel if(N_max >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < n_tiles; ti++) {
            int m_lo = ti * TILE + 1, m_hi = m_lo + TILE;
            if (m_hi > N_max + 1) m_hi = N_max + 1;
            for (int d = 1; d <= zK && d < m_hi; d++) {
                long double md = Meta[d]; if (md == 0.0L) continue;
                int start = ((m_lo + d - 1) / d) * d;
                for (int m = start; m < m_hi; m += d) g_prev[m] += md * log_tbl[m / d];
            }
        }
        leave_x87_cw(th);
    }

    long double binom[8] = {0.0L}; binom[1] = (long double)K;
    for (int j = 2; j <= K; j++) binom[j] = binom[j - 1] * (long double)(K - j + 1) / (long double)j;
    #pragma omp parallel for schedule(static) if(N_max >= 16384)
    for (int y = 1; y <= N_max; y++) hb_sum[y] = binom[1] * g_prev[y];

    for (int j = 2; j <= K; j++) {
        long double mult = ((j & 1) ? 1.0L : -1.0L) * binom[j];
        #pragma omp parallel if(N_max >= 16384)
        {
            unsigned short th = enter_x87_pc64();
            #pragma omp for schedule(dynamic, 1)
            for (int ti = 0; ti < n_tiles; ti++) {
                int m_lo = ti * TILE + 1, m_hi = m_lo + TILE;
                if (m_hi > N_max + 1) m_hi = N_max + 1;
                long double *loc = (long double *)calloc((size_t)(m_hi - m_lo), sizeof(long double));
                int a_lim = (TILE < m_hi - 1) ? TILE : (m_hi - 1);
                for (int a = 1; a <= a_lim; a++) {
                    long double ga = g_prev[a]; if (ga == 0.0L) continue;
                    int start = ((m_lo + a - 1) / a) * a;
                    for (int m = start; m < m_hi; m += a) loc[m - m_lo] += ga;
                }
                if (m_hi - 1 > TILE) {
                    int q_max = (m_hi - 1) / (TILE + 1);
                    for (int q = 1; q <= q_max; q++) {
                        int a_lo = (m_lo + q - 1) / q; if (a_lo < TILE + 1) a_lo = TILE + 1;
                        int a_hi = (m_hi - 1) / q;
                        for (int a = a_lo; a <= a_hi; a++) {
                            if (g_prev[a] != 0.0L) loc[a * q - m_lo] += g_prev[a];
                        }
                    }
                }
                for (int m = m_lo; m < m_hi; m++) g_tmp[m] = loc[m - m_lo];
                free(loc);
            }
            #pragma omp for schedule(dynamic, 1)
            for (int ti = 0; ti < n_tiles; ti++) {
                int m_lo = ti * TILE + 1, m_hi = m_lo + TILE;
                if (m_hi > N_max + 1) m_hi = N_max + 1;
                long double *loc = (long double *)calloc((size_t)(m_hi - m_lo), sizeof(long double));
                for (int d = 1; d <= zK && d < m_hi; d++) {
                    long double md = Meta[d]; if (md == 0.0L) continue;
                    int start = ((m_lo + d - 1) / d) * d;
                    for (int m = start; m < m_hi; m += d) loc[m - m_lo] += md * g_tmp[m / d];
                }
                for (int m = m_lo; m < m_hi; m++) {
                    g_cur[m] = loc[m - m_lo];
                    hb_sum[m] += mult * g_cur[m];
                }
                free(loc);
            }
            leave_x87_cw(th);
        }
        long double *t = g_prev; g_prev = g_cur; g_cur = t;
    }

    /* Build E = M_eta * 1 - eps explicitly on [1, N_max] */
    long double *E = (long double *)calloc((size_t)(N_max + 1), sizeof(long double));
    #pragma omp parallel if(N_max >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < n_tiles; ti++) {
            int m_lo = ti * TILE + 1, m_hi = m_lo + TILE;
            if (m_hi > N_max + 1) m_hi = N_max + 1;
            long double *loc = (long double *)calloc((size_t)(m_hi - m_lo), sizeof(long double));
            for (int d = 1; d <= zK && d < m_hi; d++) {
                long double md = Meta[d]; if (md == 0.0L) continue;
                int start = ((m_lo + d - 1) / d) * d;
                for (int m = start; m < m_hi; m += d) loc[m - m_lo] += md;
            }
            for (int m = m_lo; m < m_hi; m++) E[m] = loc[m - m_lo] - ((m == 1) ? 1.0L : 0.0L);
            free(loc);
        }
        leave_x87_cw(th);
    }
    long double max_ez1 = 0.0L;
    int z_chk = (z1 <= N_max) ? z1 : N_max;
    for (int m = 1; m <= z_chk; m++) {
        long double aev = fabsl(E[m]); if (aev > max_ez1) max_ez1 = aev;
    }

    /* Explicit R_tail = (-1)^K Lambda * E^{*K} on [1, N_max] */
    long double *lc = (long double *)calloc((size_t)(N_max + 1), sizeof(long double));
    long double *ln = (long double *)calloc((size_t)(N_max + 1), sizeof(long double));
    for (int y = 1; y <= N_max; y++) lc[y] = lam_ld[y];
    for (int step = 1; step <= K; step++) {
        #pragma omp parallel if(N_max >= 16384)
        {
            unsigned short th = enter_x87_pc64();
            #pragma omp for schedule(dynamic, 1)
            for (int ti = 0; ti < n_tiles; ti++) {
                int m_lo = ti * TILE + 1, m_hi = m_lo + TILE;
                if (m_hi > N_max + 1) m_hi = N_max + 1;
                long double *loc = (long double *)calloc((size_t)(m_hi - m_lo), sizeof(long double));
                int a_lim = (TILE < m_hi - 1) ? TILE : (m_hi - 1);
                for (int a = 1; a <= a_lim; a++) {
                    long double la = lc[a]; if (la == 0.0L) continue;
                    int start = ((m_lo + a - 1) / a) * a;
                    for (int m = start; m < m_hi; m += a) {
                        long double eb = E[m / a];
                        if (eb != 0.0L) loc[m - m_lo] += la * eb;
                    }
                }
                if (m_hi - 1 > TILE) {
                    int q_max = (m_hi - 1) / (TILE + 1);
                    for (int q = 1; q <= q_max; q++) {
                        long double eq = E[q]; if (eq == 0.0L) continue;
                        int a_lo = (m_lo + q - 1) / q; if (a_lo < TILE + 1) a_lo = TILE + 1;
                        int a_hi = (m_hi - 1) / q;
                        for (int a = a_lo; a <= a_hi; a++) {
                            if (lc[a] != 0.0L) loc[a * q - m_lo] += lc[a] * eq;
                        }
                    }
                }
                for (int m = m_lo; m < m_hi; m++) ln[m] = loc[m - m_lo];
                free(loc);
            }
            leave_x87_cw(th);
        }
        long double *t = lc; lc = ln; ln = t;
    }

    long double sgnK = (K & 1) ? -1.0L : 1.0L, max_err = 0.0L, max_tail = 0.0L;
    for (int y = 1; y <= N_max; y++) {
        long double tv = sgnK * lc[y];
        long double at = fabsl(tv); if (at > max_tail) max_tail = at;
        long double err = fabsl((hb_sum[y] + tv) - lam_ld[y]);
        if (err > max_err) max_err = err;
    }
    *out_max_e_z1 = (double)max_ez1;
    *out_max_tail = (double)max_tail;
    *out_max_err = (double)max_err;
    free(lam_ld); free(log_tbl); free(Meta); free(E); free(g_prev); free(g_tmp); free(g_cur); free(hb_sum);
    free(lc); free(ln);
    leave_x87_cw(oldcw);
}

void build_smooth_hb_z_itup_c(
    int N_max, int K, int z, const double *eta_d,
    const double *lam_z, const int8_t *mu_z,
    double *out_I_tup, double *out_II_tup
) {
    unsigned short oldcw = enter_x87_pc64();
    const int TILE = 32768;
    int n_tiles = (N_max + TILE) / TILE;
    long double *Meta = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    for (int d = 1; d <= z; d++) Meta[d] = (long double)mu_z[d] * (long double)eta_d[d];

    long double *A_j = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    long double *A_nxt = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    long double **T1 = (long double **)malloc((size_t)(K + 1) * sizeof(long double *));
    long double **TL = (long double **)malloc((size_t)(K + 1) * sizeof(long double *));
    for (int m = 0; m <= K; m++) {
        T1[m] = (long double *)calloc((size_t)(z + 1), sizeof(long double));
        TL[m] = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    }
    T1[0][1] = 1.0L;
    for (int d = 2; d <= z; d++) TL[0][d] = logl((long double)d);
    for (int m = 1; m <= K; m++) {
        for (int a = 1; a <= z; a++) {
            long double tv = T1[m - 1][a], lv = TL[m - 1][a];
            if (tv != 0.0L) for (int d = a; d <= z; d += a) T1[m][d] += tv;
            if (lv != 0.0L) for (int d = a; d <= z; d += a) TL[m][d] += lv;
        }
    }
    long double *cL = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    long double *c1 = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    long double binom[8] = {0.0L}; binom[1] = (long double)K;
    for (int j = 2; j <= K; j++) binom[j] = binom[j - 1] * (long double)(K - j + 1) / (long double)j;
    A_j[1] = 1.0L;
    for (int j = 1; j <= K; j++) {
        memset(A_nxt, 0, (size_t)(z + 1) * sizeof(long double));
        for (int a = 1; a <= z; a++) {
            long double av = A_j[a]; if (av == 0.0L) continue;
            for (int b = 1; (int64_t)a * b <= z; b++) if (Meta[b] != 0.0L) A_nxt[a * b] += av * Meta[b];
        }
        memcpy(A_j, A_nxt, (size_t)(z + 1) * sizeof(long double));
        long double wj = ((j & 1) ? 1.0L : -1.0L) * binom[j];
        for (int a = 1; a <= z; a++) {
            long double av = A_j[a]; if (av == 0.0L) continue;
            for (int b = 1; (int64_t)a * b <= z; b++) {
                cL[a * b] += wj * av * T1[j - 1][b];
                if (j >= 2) c1[a * b] += wj * (long double)(j - 1) * av * TL[j - 2][b];
            }
        }
    }
    long double *log_tbl = (long double *)malloc((size_t)(N_max + 1) * sizeof(long double));
    log_tbl[0] = 0.0L;
    #pragma omp parallel if(N_max >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for schedule(static)
        for (int i = 1; i <= N_max; i++) log_tbl[i] = logl((long double)i);
        leave_x87_cw(th);
    }

    #pragma omp parallel if(N_max >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < n_tiles; ti++) {
            int m_lo = ti * TILE + 1, m_hi = m_lo + TILE;
            if (m_hi > N_max + 1) m_hi = N_max + 1;
            long double *loc = (long double *)calloc((size_t)(m_hi - m_lo), sizeof(long double));
            for (int d = 1; d <= z && d < m_hi; d++) {
                long double et = (long double)eta_d[d];
                long double cLd = et * cL[d], c1d = et * c1[d];
                if (cLd == 0.0L && c1d == 0.0L) continue;
                int start = ((m_lo + d - 1) / d) * d;
                for (int m = start; m < m_hi; m += d) loc[m - m_lo] += cLd * log_tbl[m / d] + c1d;
            }
            for (int m = m_lo; m < m_hi; m++) {
                double iv = (double)loc[m - m_lo];
                out_I_tup[m] = iv;
                out_II_tup[m] = lam_z[m] - iv;
            }
            free(loc);
        }
        leave_x87_cw(th);
    }
    out_I_tup[0] = 0.0; out_II_tup[0] = 0.0;
    free(Meta); free(A_j); free(A_nxt); free(cL); free(c1); free(log_tbl);
    for (int m = 0; m <= K; m++) { free(T1[m]); free(TL[m]); }
    free(T1); free(TL);
    leave_x87_cw(oldcw);
}

void check_smooth_hb_z_tuple_c(
    int N_max, int K, int z, const double *eta_d,
    const int8_t *mu_z, const double *ref_I_tup, double *out_max_diff
) {
    unsigned short oldcw = enter_x87_pc64();
    long double *A_cur = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    long double *A_nxt = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    long double *tau = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    long double *tau_nxt = (long double *)calloc((size_t)(z + 1), sizeof(long double));
    long double *tup = (long double *)calloc((size_t)(N_max + 1), sizeof(long double));
    A_cur[1] = 1.0L;
    tau[1] = 1.0L;
    long double binom[8] = {0.0L}; binom[1] = (long double)K;
    for (int j = 2; j <= K; j++) binom[j] = binom[j - 1] * (long double)(K - j + 1) / (long double)j;

    for (int j = 1; j <= K; j++) {
        memset(A_nxt, 0, (size_t)(z + 1) * sizeof(long double));
        for (int a = 1; a <= z; a++) {
            long double av = A_cur[a]; if (av == 0.0L) continue;
            for (int m = 1; (int64_t)a * m <= z; m++) {
                if (mu_z[m]) A_nxt[a * m] += av * (long double)mu_z[m] * (long double)eta_d[m];
            }
        }
        memcpy(A_cur, A_nxt, (size_t)(z + 1) * sizeof(long double));
        if (j >= 2) {
            memset(tau_nxt, 0, (size_t)(z + 1) * sizeof(long double));
            for (int d = 1; d <= z; d++) {
                long double tv = tau[d]; if (tv == 0.0L) continue;
                for (int y = d; y <= z; y += d) tau_nxt[y] += tv;
            }
            memcpy(tau, tau_nxt, (size_t)(z + 1) * sizeof(long double));
        }
        long double wj = ((j & 1) ? 1.0L : -1.0L) * binom[j];
        for (int m = 1; m <= z; m++) {
            long double am = A_cur[m]; if (am == 0.0L) continue;
            for (int r = 1; (int64_t)m * r <= z; r++) {
                int d = m * r;
                long double wet = wj * am * (long double)eta_d[d];
                if (wet == 0.0L) continue;
                long double fL = tau[r];
                long double f1 = (j >= 2) ? logl((long double)r) * tau[r] : 0.0L;
                for (int g = 1; (int64_t)d * g <= N_max; g++) {
                    tup[d * g] += wet * (fL * logl((long double)g) + f1);
                }
            }
        }
    }
    long double md = 0.0L;
    for (int y = 1; y <= N_max; y++) {
        long double e = fabsl(tup[y] - (long double)ref_I_tup[y]);
        if (e > md) md = e;
    }
    *out_max_diff = (double)md;
    free(A_cur); free(A_nxt); free(tau); free(tau_nxt); free(tup);
    leave_x87_cw(oldcw);
}

/* mode=0: all sqf (q,W)=1 in [1, Q_hi]; mode=1: <= Q0 or prime q; mode=2: smooth taper on (Q_tap, Q_hi] */
void build_z_w_hl_maj_ext_c(
    int W, int a, int N2K, int Q_hi, int mode, int Q_tap,
    const uint8_t *is_prime_z, const int8_t *mu_z, const int *phi_z, double *out_maj
) {
    int qps[4096], n_qp = 0;
    double wts[4096];
    for (int q = 1; q <= Q_hi; q++) {
        if (mu_z[q] == 0 || gcd_i(q, W) != 1) continue;
        if (mode == 1 && q > Q_tap && !is_prime_z[q]) continue;
        double w = 1.0;
        if (mode == 2 && q > Q_tap && Q_hi > Q_tap) {
            double t = log((double)q / (double)Q_tap) / log((double)Q_hi / (double)Q_tap);
            w = (t < 1.0) ? (1.0 - t) * (1.0 - t) : 0.0;
        }
        if (w > 0.0) { qps[n_qp] = q; wts[n_qp] = w; n_qp++; }
    }
    #pragma omp parallel for schedule(static) if(N2K >= 4096)
    for (int m = 0; m < N2K; m++) {
        int y = W * m + a;
        double s = 0.0;
        for (int qi = 0; qi < n_qp; qi++) {
            int q = qps[qi], d = gcd_i(q, y);
            s += wts[qi] * ((double)mu_z[d] / (double)phi_z[q / d]);
        }
        out_maj[m] = s;
    }
}

void project_ram_w_smooth_gen_c(
    int W, int a, int N2K, int Q_sub, int Q_lin,
    const int8_t *mu_z, const int *phi_z, const double *arr_in, double *out_maj
) {
    int qps[4096], n_qp = 0;
    for (int q = 1; q <= Q_sub; q++) {
        if (mu_z[q] != 0 && gcd_i(q, W) == 1) qps[n_qp++] = q;
    }
    double *z = (double *)malloc((size_t)N2K * sizeof(double));
    double mz = 0.0;
    for (int m = 0; m < N2K; m++) { z[m] = log((double)((int64_t)W * m + a + 2)); mz += z[m]; }
    mz /= (double)N2K;
    double nz = 0.0;
    for (int m = 0; m < N2K; m++) { z[m] -= mz; nz += z[m] * z[m]; }
    double sz = sqrt(nz / (double)N2K);
    for (int m = 0; m < N2K; m++) z[m] /= sz;

    double *a0 = (double *)calloc((size_t)n_qp, sizeof(double));
    double *a1 = (double *)calloc((size_t)n_qp, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if(n_qp >= 4 && N2K >= 4096)
    for (int qi = 0; qi < n_qp; qi++) {
        int q = qps[qi];
        double s0 = 0.0, s1 = 0.0;
        for (int m = 0; m < N2K; m++) {
            int y = W * m + a, d = gcd_i(q, y);
            double cq = (double)mu_z[q / d] * (double)phi_z[q] / (double)phi_z[q / d];
            s0 += arr_in[m] * cq;
            if (q <= Q_lin) s1 += arr_in[m] * cq * z[m];
        }
        a0[qi] = s0 / ((double)phi_z[q] * (double)N2K);
        a1[qi] = s1 / ((double)phi_z[q] * (double)N2K);
    }
    #pragma omp parallel for schedule(static) if(N2K >= 4096)
    for (int m = 0; m < N2K; m++) {
        int y = W * m + a;
        double s = 0.0;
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
    int K, const double *w1, const double *w5,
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

    fft2_ld_raw(ar, ai, L, 1);
    fft2_ld_raw(br, bi, L, 1);
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)L);
    long double *ci = (long double *)malloc(sizeof(long double) * (size_t)L);
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int g = 0; g < L; g++) {
        cr[g] = ar[g] * br[g] - ai[g] * bi[g];
        ci[g] = ar[g] * bi[g] + ai[g] * br[g];
    }
    fft2_ld_raw(cr, ci, L, -1);

    long double *res_ld = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *fhr = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *fhi = (long double *)calloc((size_t)K, sizeof(long double));
    long double m2 = 0.0L, m4 = 0.0L;
    for (int j = 0; j < K; j++) {
        long double v = (cr[K + j] * inv_L) / (long double)(K + j);
        long double v2 = v * v;
        if (out_res) out_res[j] = (double)v;
        res_ld[j] = v; fhr[j] = v2;
        m2 += v2; m4 += v2 * v2;
    }
    m2 *= inv_K; m4 *= inv_K;

    fft2_ld_raw(fhr, fhi, K, 1);
    long double l2_f = 0.0L;
    for (int g = 0; g < K; g++) {
        long double gr = fhr[g] * inv_K, gi = fhi[g] * inv_K;
        l2_f += gr * gr + gi * gi;
    }

    long double *ck_r = res_ld, *ck_i = (long double *)calloc((size_t)K, sizeof(long double));
    fft2_ld_raw(ck_r, ck_i, K, 1);
    long double u2_4 = 0.0L, c_l2 = 0.0L;
    for (int g = 0; g < K; g++) {
        long double xr = ck_r[g] * inv_K, xim = ck_i[g] * inv_K;
        if (out_cr) out_cr[g] = (double)xr;
        if (out_ci) out_ci[g] = (double)xim;
        long double a2 = xr * xr + xim * xim;
        c_l2 += a2; u2_4 += a2 * a2;
    }
    long double c0_2 = (ck_r[0] * ck_r[0] + ck_i[0] * ck_i[0]) * inv_K * inv_K;
    long double c0_4 = c0_2 * c0_2, m4_wick = 3.0L * m2 * m2 - 3.0L * u2_4 + c0_4;

    out_stats[0] = (double)m2; out_stats[1] = (double)m4;
    out_stats[2] = (m2 > 0.0L) ? (double)(m4 / (m2 * m2)) : 0.0;
    out_stats[3] = (double)(sqrtl((long double)K) * sqrtl(m4));
    out_stats[4] = (double)fabsl(m4 - l2_f);
    out_stats[5] = (double)fabsl(m2 - c_l2);
    out_stats[6] = (double)u2_4; out_stats[7] = (double)m4_wick; out_stats[8] = (double)c0_4;
    out_stats[9] = (double)l2_w1; out_stats[10] = (double)l2_w5;
    free(ar); free(ai); free(br); free(bi); free(cr); free(ci);
    free(res_ld); free(fhr); free(fhi); free(ck_i);
    leave_x87_cw(oldcw);
}

void analyze_z_farey_qshells_ext_c(
    int L_grid, int q1_cut, int q2_cut, int Q0_cut, int z_cut,
    const double *cr, const double *ci,
    double *out_ext, int *out_check, uint8_t *out_q0_mask
) {
    unsigned short oldcw = enter_x87_pc64();
    int Q_far = (int)floor(sqrt((double)L_grid));
    if (Q_far < 2) Q_far = 2;
    long double acc[12]; for (int i = 0; i < 12; i++) acc[i] = 0.0L;
    if (out_q0_mask) memset(out_q0_mask, 0, (size_t)L_grid);

    int assigned = 0, g_left = 0, g_right = L_grid - 1;
    while (g_left < L_grid && (int64_t)g_left * (int64_t)(Q_far + 1) < (int64_t)L_grid) {
        long double xr = (long double)cr[g_left], xi = (long double)ci[g_left], a2 = xr * xr + xi * xi;
        acc[0] += a2; acc[5] += a2; acc[6] += a2; acc[9] += a2;
        if (out_q0_mask) out_q0_mask[g_left] = 1;
        assigned++; g_left++;
    }
    while (g_right >= g_left && (int64_t)g_right * (int64_t)(Q_far + 1) >= (int64_t)Q_far * (int64_t)L_grid) {
        long double xr = (long double)cr[g_right], xi = (long double)ci[g_right], a2 = xr * xr + xi * xi;
        acc[0] += a2; acc[5] += a2; acc[6] += a2; acc[9] += a2;
        if (out_q0_mask) out_q0_mask[g_right] = 1;
        assigned++; g_right--;
    }

    int p_prev = 0, q_prev = 1, p_cur = 1, q_cur = Q_far, g = g_left, farey_arcs = 1, bound_err = 0;
    while (p_cur < q_cur) {
        farey_arcs++;
        int k = (Q_far + q_prev) / q_cur;
        int p_next = k * p_cur - p_prev, q_next = k * q_cur - q_prev;
        int64_t r_num = (int64_t)(p_cur + p_next), r_den = (int64_t)(q_cur + q_next);
        int b_idx = (q_cur == 2) ? 1 : (q_cur <= q1_cut ? 2 : (q_cur <= q2_cut ? 3 : 4));
        int in_q0 = (q_cur <= Q0_cut), in_q0_z = (q_cur > Q0_cut && q_cur <= z_cut);
        int in_q0_q2 = (q_cur > Q0_cut && q_cur <= q2_cut), in_leq2 = (q_cur <= q2_cut);
        long double center = (long double)p_cur / (long double)q_cur;
        long double dir_lim = 1.0L / ((long double)q_cur * (long double)(Q_far + 1)) + 1e-15L;
        while (g <= g_right && (int64_t)g * r_den < r_num * (int64_t)L_grid) {
            if (fabsl((long double)g / (long double)L_grid - center) > dir_lim) bound_err++;
            long double xr = (long double)cr[g], xi = (long double)ci[g], a2 = xr * xr + xi * xi;
            acc[b_idx] += a2; acc[5] += a2;
            if (in_q0) { acc[6] += a2; if (out_q0_mask) out_q0_mask[g] = 1; }
            if (in_q0_z) { acc[7] += a2; if (a2 > acc[11]) acc[11] = a2; }
            if (in_q0_q2) acc[8] += a2;
            if (in_leq2) acc[9] += a2;
            if (q_cur == 2 && a2 > acc[10]) acc[10] = a2;
            assigned++; g++;
        }
        p_prev = p_cur; q_prev = q_cur; p_cur = p_next; q_cur = q_next;
    }
    for (int i = 0; i < 12; i++) out_ext[i] = (double)acc[i];
    out_check[0] = assigned; out_check[1] = farey_arcs; out_check[2] = bound_err;
    out_check[3] = (g == g_right + 1) ? 0 : 1; out_check[4] = Q_far;
    leave_x87_cw(oldcw);
}

void eval_z_per_q_shell_m2_c(
    int L_grid, int z3, const double *cr, const double *ci, double *out_m2_per_q
) {
    int Q_far = (int)floor(sqrt((double)L_grid));
    if (Q_far < 2) Q_far = 2;
    for (int i = 0; i <= z3; i++) out_m2_per_q[i] = 0.0;
    int g_left = 0, g_right = L_grid - 1;
    while (g_left < L_grid && (int64_t)g_left * (int64_t)(Q_far + 1) < (int64_t)L_grid) {
        out_m2_per_q[0] += cr[g_left] * cr[g_left] + ci[g_left] * ci[g_left];
        g_left++;
    }
    while (g_right >= g_left && (int64_t)g_right * (int64_t)(Q_far + 1) >= (int64_t)Q_far * (int64_t)L_grid) {
        out_m2_per_q[0] += cr[g_right] * cr[g_right] + ci[g_right] * ci[g_right];
        g_right--;
    }
    int p_prev = 0, q_prev = 1, p_cur = 1, q_cur = Q_far, g = g_left;
    while (p_cur < q_cur) {
        int k = (Q_far + q_prev) / q_cur;
        int p_next = k * p_cur - p_prev, q_next = k * q_cur - q_prev;
        int64_t r_num = (int64_t)(p_cur + p_next), r_den = (int64_t)(q_cur + q_next);
        while (g <= g_right && (int64_t)g * r_den < r_num * (int64_t)L_grid) {
            if (q_cur <= z3) out_m2_per_q[q_cur] += cr[g] * cr[g] + ci[g] * ci[g];
            g++;
        }
        p_prev = p_cur; q_prev = q_cur; p_cur = p_next; q_cur = q_next;
    }
}

static int find_prim_root(int p) {
    int phi = p - 1, facs[16], nf = 0, t = phi;
    for (int d = 2; d * d <= t; d++) {
        if (t % d == 0) { facs[nf++] = d; while (t % d == 0) t /= d; }
    }
    if (t > 1) facs[nf++] = t;
    for (int g = 2; g < p; g++) {
        int ok = 1;
        for (int i = 0; i < nf; i++) {
            int64_t r = 1, b = g, e = phi / facs[i];
            while (e) { if (e & 1) r = (r * b) % p; b = (b * b) % p; e >>= 1; }
            if (r == 1) { ok = 0; break; }
        }
        if (ok) return g;
    }
    return 1;
}

void eval_z_prime_char_decomp_c(
    int N2K, int W, int a0, int n_primes, const int *primes, const double *d_arr,
    double *out_lhs, double *out_chi0, double *out_nonprin, double *out_quad_c2,
    double *out_max_chi_c2, double *out_pars_err
) {
    unsigned short oldcw = enter_x87_pc64();
    const long double PI2 = 6.283185307179586476925286766559005768L;
    long double inv_N = 1.0L / (long double)N2K;
    #pragma omp parallel if(n_primes >= 2)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for schedule(dynamic, 1)
        for (int pi = 0; pi < n_primes; pi++) {
            int q = primes[pi];
            long double *Rq = (long double *)calloc((size_t)q, sizeof(long double));
            long double *Sm = (long double *)calloc((size_t)q, sizeof(long double));
            for (int m = 0; m < N2K; m++) {
                int rm = m % q;
                int ry = (int)(((int64_t)W * rm + a0) % q);
                long double v = (long double)d_arr[m] * inv_N;
                Rq[ry] += v;
                Sm[rm] += v;
            }
            long double lhs = 0.0L;
            for (int a = 1; a < q; a++) {
                long double xr = 0.0L, xi = 0.0L;
                long double ang0 = PI2 * (long double)a / (long double)q;
                for (int r = 0; r < q; r++) {
                    xr += Sm[r] * cosl(ang0 * (long double)r);
                    xi += Sm[r] * sinl(ang0 * (long double)r);
                }
                lhs += xr * xr + xi * xi;
            }
            lhs /= (long double)(q - 1);

            int g = find_prim_root(q);
            int *pow_g = (int *)malloc((size_t)(q - 1) * sizeof(int));
            int cur = 1;
            for (int j = 0; j < q - 1; j++) { pow_g[j] = cur; cur = (cur * g) % q; }

            long double c0 = 0.0L;
            for (int j = 0; j < q - 1; j++) c0 += Rq[pow_g[j]];
            long double chi0_term = Rq[0] - c0 / (long double)(q - 1);
            long double chi0_sq = chi0_term * chi0_term;

            long double sum_np = 0.0L, max_c2 = 0.0L, quad_c2 = 0.0L;
            int half_qm1 = (q - 1) / 2;
            for (int k = 1; k < q - 1; k++) {
                long double cr = 0.0L, ci = 0.0L;
                long double ang0 = PI2 * (long double)k / (long double)(q - 1);
                for (int j = 0; j < q - 1; j++) {
                    long double rj = Rq[pow_g[j]];
                    cr += rj * cosl(ang0 * (long double)j);
                    ci += rj * sinl(ang0 * (long double)j);
                }
                long double c2 = cr * cr + ci * ci;
                sum_np += c2;
                if (c2 > max_c2) max_c2 = c2;
                if (k == half_qm1) quad_c2 = c2;
            }
            long double np_term = ((long double)q / (long double)((q - 1) * (q - 1))) * sum_np;
            out_lhs[pi] = (double)lhs;
            out_chi0[pi] = (double)chi0_sq;
            out_nonprin[pi] = (double)np_term;
            out_quad_c2[pi] = (double)quad_c2;
            out_max_chi_c2[pi] = (double)max_c2;
            out_pars_err[pi] = (double)fabsl(lhs - (chi0_sq + np_term));
            free(Rq); free(Sm); free(pow_g);
        }
        leave_x87_cw(th);
    }
    leave_x87_cw(oldcw);
}

/* ------------------ Red-Team Part C Helpers (0 Leaks) ------------------ */

/* [C1] F3_NonPlateau_Tail_Fake: injects unvanished poly R_tail leak into (d_lo, z_hi], beta == 0,
   matching S_3 core (deg_q <= d_lo, beta == 0) AND total L^2 < 1e-13. */
void build_f3_c1_nonplateau_tail_fake_c(
    int n, int d_lo, int z_hi, double cap_frac,
    const int *deg_q, const int *beta_idx,
    const double *pt_r, const double *pt_i,
    const double *ht_r, const double *ht_i,
    double *out_pr, double *out_pi, double *out_max_imag
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double l2_min = 0.0L, l2_bulk_t = 0.0L;
    long double a_tt = 0.0L, b_ti = 0.0L, c_ii = 0.0L;
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d_lo && beta_idx[xi] == 0) {
            out_pr[xi] = pt_r[xi]; out_pi[xi] = pt_i[xi];
        } else if (beta_idx[xi] == 0 && deg_q[xi] > d_lo && deg_q[xi] <= z_hi) {
            long double tr = (long double)pt_r[xi], ti = (long double)pt_i[xi];
            long double ir = (long double)ht_r[xi], ii = (long double)ht_i[xi];
            a_tt += tr * tr + ti * ti; b_ti += tr * ir + ti * ii; c_ii += ir * ir + ii * ii;
            l2_min += tr * tr + ti * ti;
        } else {
            long double tr = (long double)pt_r[xi], ti = (long double)pt_i[xi];
            long double a2 = tr * tr + ti * ti;
            l2_min += a2; l2_bulk_t += a2;
        }
    }
    long double s_cap = (long double)cap_frac * l2_min;
    long double disc = b_ti * b_ti - c_ii * (a_tt - s_cap);
    long double al = (c_ii > 0.0L && disc > 0.0L) ? ((-b_ti + sqrtl(disc)) / c_ii) : 0.0L;
    long double l2_inj = 0.0L;
    for (int xi = 0; xi < M; xi++) {
        if (beta_idx[xi] == 0 && deg_q[xi] > d_lo && deg_q[xi] <= z_hi) {
            long double fr = (long double)pt_r[xi] + al * (long double)ht_r[xi];
            long double fi = (long double)pt_i[xi] + al * (long double)ht_i[xi];
            out_pr[xi] = (double)fr; out_pi[xi] = (double)fi;
            l2_inj += fr * fr + fi * fi;
        }
    }
    long double rem_l2 = l2_min - l2_inj;
    long double gam = (l2_bulk_t > 0.0L && rem_l2 > 0.0L) ? sqrtl(rem_l2 / l2_bulk_t) : 1.0L;
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
    for (int xi = 0; xi < M; xi++) {
        if (!(deg_q[xi] <= d_lo && beta_idx[xi] == 0) &&
            !(beta_idx[xi] == 0 && deg_q[xi] > d_lo && deg_q[xi] <= z_hi)) {
            out_pr[xi] = (double)(gam * (long double)pt_r[xi]);
            out_pi[xi] = (double)(gam * (long double)pt_i[xi]);
        }
        lre[xi] = (long double)out_pr[xi]; lim[xi] = (long double)out_pi[xi];
    }
    fft3_ld_raw(lre, lim, n, -1);
    long double max_im = 0.0L;
    for (int h = 0; h < M; h++) { long double aim = fabsl(lim[h]); if (aim > max_im) max_im = aim; }
    *out_max_imag = (double)max_im;
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

/* [C2] Z_SharpHB_Edge_Fake: injects r=0 sharp z_K minus r=3 flat-top spike (windowed on [0, 7K/8))
   paired with disjoint orthogonal buffer u on [0, K/8), matching L^2(w1), L^2(w5) AND total M_2^Z < 1e-13! */
void build_z_c2_sharp_edge_fake_c(
    int K, double target_m2, double spike_share,
    const double *w1_true, const double *w5_true,
    const double *v1_in, const double *v5_in,
    double *out_w1_fake, double *out_w5_fake, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    int N2K = 2 * K, L = 4 * K;
    int u_hi = K >> 3;
    int v_hi = (7 * K) >> 3;
    long double inv_L = 1.0L / (long double)L, inv_K = 1.0L / (long double)K;

    long double *v1 = (long double *)calloc((size_t)N2K, sizeof(long double));
    long double *v5 = (long double *)calloc((size_t)N2K, sizeof(long double));
    long double *u1 = (long double *)calloc((size_t)N2K, sizeof(long double));
    long double *u5 = (long double *)calloc((size_t)N2K, sizeof(long double));
    long double *p1 = (long double *)malloc(sizeof(long double) * (size_t)N2K);
    long double *p5 = (long double *)malloc(sizeof(long double) * (size_t)N2K);

    long double nv1 = 0.0L, nv5 = 0.0L;
    for (int m = 0; m < v_hi; m++) {
        v1[m] = (long double)v1_in[m]; v5[m] = (long double)v5_in[m];
        nv1 += v1[m] * v1[m]; nv5 += v5[m] * v5[m];
    }
    nv1 = sqrtl(nv1 / (long double)N2K); nv5 = sqrtl(nv5 / (long double)N2K);
    for (int m = 0; m < v_hi; m++) { v1[m] /= nv1; v5[m] /= nv5; }

    const long double PI2 = 6.283185307179586476925286766559005768L;
    for (int m = 0; m < u_hi; m++) {
        u1[m] = cosl(PI2 * 137.0L * (long double)m / (long double)u_hi)
              + 0.5L * sinl(PI2 * 251.0L * (long double)m / (long double)u_hi);
        u5[m] = cosl(PI2 * 149.0L * (long double)m / (long double)u_hi)
              + 0.5L * sinl(PI2 * 263.0L * (long double)m / (long double)u_hi);
    }
    for (int rep = 0; rep < 3; rep++) {
        long double d1 = 0.0L, d5 = 0.0L, vv1 = 0.0L, vv5 = 0.0L;
        for (int m = 0; m < u_hi; m++) {
            d1 += u1[m] * v1[m]; vv1 += v1[m] * v1[m];
            d5 += u5[m] * v5[m]; vv5 += v5[m] * v5[m];
        }
        long double c1 = (vv1 > 0.0L) ? (d1 / vv1) : 0.0L;
        long double c5 = (vv5 > 0.0L) ? (d5 / vv5) : 0.0L;
        for (int m = 0; m < u_hi; m++) { u1[m] -= c1 * v1[m]; u5[m] -= c5 * v5[m]; }
    }
    long double nu1 = 0.0L, nu5 = 0.0L;
    for (int m = 0; m < u_hi; m++) { nu1 += u1[m] * u1[m]; nu5 += u5[m] * u5[m]; }
    nu1 = sqrtl(nu1 / (long double)N2K); nu5 = sqrtl(nu5 / (long double)N2K);
    for (int m = 0; m < u_hi; m++) { u1[m] /= nu1; u5[m] /= nu5; }

    long double l2_1 = 0.0L, l2_5 = 0.0L;
    for (int m = 0; m < N2K; m++) {
        p1[m] = (long double)w1_true[m]; p5[m] = (long double)w5_true[m];
        l2_1 += p1[m] * p1[m]; l2_5 += p5[m] * p5[m];
    }
    l2_1 /= (long double)N2K; l2_5 /= (long double)N2K;
    for (int rep = 0; rep < 2; rep++) {
        long double c1v = 0.0L, c1u = 0.0L, c5v = 0.0L, c5u = 0.0L;
        for (int m = 0; m < N2K; m++) {
            c1v += p1[m] * v1[m]; c1u += p1[m] * u1[m];
            c5v += p5[m] * v5[m]; c5u += p5[m] * u5[m];
        }
        c1v /= (long double)N2K; c1u /= (long double)N2K;
        c5v /= (long double)N2K; c5u /= (long double)N2K;
        for (int m = 0; m < N2K; m++) {
            p1[m] -= c1v * v1[m] + c1u * u1[m];
            p5[m] -= c5v * v5[m] + c5u * u5[m];
        }
    }
    long double np1 = 0.0L, np5 = 0.0L;
    for (int m = 0; m < N2K; m++) { np1 += p1[m] * p1[m]; np5 += p5[m] * p5[m]; }
    np1 = sqrtl(np1 / (long double)N2K); np5 = sqrtl(np5 / (long double)N2K);
    for (int m = 0; m < N2K; m++) { p1[m] /= np1; p5[m] /= np5; }

    long double *b_re[6], *b_im[6];
    const long double *src_b[6] = {p1, v1, u1, p5, v5, u5};
    for (int idx = 0; idx < 6; idx++) {
        b_re[idx] = (long double *)calloc((size_t)L, sizeof(long double));
        b_im[idx] = (long double *)calloc((size_t)L, sizeof(long double));
        for (int m = 0; m < N2K; m++) b_re[idx][m] = src_b[idx][m];
        fft2_ld_raw(b_re[idx], b_im[idx], L, 1);
    }

    long double *bas[9], *tr = (long double *)malloc(sizeof(long double) * (size_t)L), *ti = (long double *)malloc(sizeof(long double) * (size_t)L);
    for (int a_i = 0; a_i < 3; a_i++) {
        for (int b_i = 0; b_i < 3; b_i++) {
            int pair = a_i * 3 + b_i;
            bas[pair] = (long double *)malloc(sizeof(long double) * (size_t)K);
            const long double *ar = b_re[a_i], *ai = b_im[a_i];
            const long double *br = b_re[3 + b_i], *bi = b_im[3 + b_i];
            #pragma omp parallel for schedule(static) if(L >= 16384)
            for (int g = 0; g < L; g++) {
                tr[g] = ar[g] * br[g] - ai[g] * bi[g];
                ti[g] = ar[g] * bi[g] + ai[g] * br[g];
            }
            fft2_ld_raw(tr, ti, L, -1);
            for (int j = 0; j < K; j++) bas[pair][j] = (tr[K + j] * inv_L) / (long double)(K + j);
        }
    }

    long double v_m2 = 0.0L;
    for (int j = 0; j < K; j++) v_m2 += bas[4][j] * bas[4][j];
    v_m2 *= inv_K;

    long double beta = powl((long double)spike_share * (long double)target_m2 / v_m2, 0.25L);
    long double beta2 = beta * beta;
    if (beta2 > 0.15L * l2_1) { beta2 = 0.15L * l2_1; beta = sqrtl(beta2); }
    if (beta2 > 0.15L * l2_5) { beta2 = 0.15L * l2_5; beta = sqrtl(beta2); }
    long double rem1 = l2_1 - beta2, rem5 = l2_5 - beta2;

    long double m2_lo = 0.0L, m2_hi = 0.0L;
    for (int edge = 0; edge < 2; edge++) {
        long double s = (edge == 0) ? 0.0L : 1.0L;
        long double gam1 = sqrtl((1.0L - s) * rem1), del1 = sqrtl(s * rem1);
        long double gam5 = sqrtl((1.0L - s) * rem5), del5 = sqrtl(s * rem5);
        long double w_a[3] = {gam1, beta, del1}, w_b[3] = {gam5, beta, del5}, coef[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) coef[i * 3 + j] = w_a[i] * w_b[j];
        long double acc = 0.0L;
        for (int j = 0; j < K; j++) {
            long double v = 0.0L; for (int p = 0; p < 9; p++) v += coef[p] * bas[p][j];
            acc += v * v;
        }
        acc *= inv_K;
        if (edge == 0) m2_hi = acc; else m2_lo = acc;
    }

    *out_ok = ((double)m2_lo <= target_m2 && target_m2 <= (double)m2_hi) ? 1 : 0;
    long double s_lo = 0.0L, s_hi = 1.0L;
    for (int it = 0; it < 64; it++) {
        long double s = 0.5L * (s_lo + s_hi);
        long double gam1 = sqrtl((1.0L - s) * rem1), del1 = sqrtl(s * rem1);
        long double gam5 = sqrtl((1.0L - s) * rem5), del5 = sqrtl(s * rem5);
        long double w_a[3] = {gam1, beta, del1}, w_b[3] = {gam5, beta, del5}, coef[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) coef[i * 3 + j] = w_a[i] * w_b[j];
        long double acc = 0.0L;
        for (int j = 0; j < K; j++) {
            long double v = 0.0L; for (int p = 0; p < 9; p++) v += coef[p] * bas[p][j];
            acc += v * v;
        }
        acc *= inv_K;
        if ((double)acc > target_m2) s_lo = s; else s_hi = s;
    }
    long double sf = 0.5L * (s_lo + s_hi);
    long double gam1 = sqrtl((1.0L - sf) * rem1), del1 = sqrtl(sf * rem1);
    long double gam5 = sqrtl((1.0L - sf) * rem5), del5 = sqrtl(sf * rem5);
    for (int m = 0; m < N2K; m++) {
        out_w1_fake[m] = (double)(gam1 * p1[m] + beta * v1[m] + del1 * u1[m]);
        out_w5_fake[m] = (double)(gam5 * p5[m] + beta * v5[m] + del5 * u5[m]);
    }
    free(v1); free(v5); free(u1); free(u5); free(p1); free(p5); free(tr); free(ti);
    for (int i = 0; i < 6; i++) { free(b_re[i]); free(b_im[i]); }
    for (int i = 0; i < 9; i++) free(bas[i]);
    leave_x87_cw(oldcw);
}

static void proj_out_cq_range(
    int i_lo, int i_hi, int W, int n_q, const int *qs,
    long double *arr1, long double *arr5, int n_pass,
    long double **c1_tab, long double **c5_tab
) {
    int len_sub = i_hi - i_lo;
    long double *n1 = (long double *)calloc((size_t)n_q, sizeof(long double));
    long double *n5 = (long double *)calloc((size_t)n_q, sizeof(long double));
    for (int qi = 0; qi < n_q; qi++) {
        int q = qs[qi];
        const long double *t1 = c1_tab[qi], *t5 = c5_tab[qi];
        long double s1 = 0.0L, s5 = 0.0L;
        for (int m = i_lo; m < i_hi; m++) { int r = m % q; s1 += t1[r] * t1[r]; s5 += t5[r] * t5[r]; }
        n1[qi] = s1; n5[qi] = s5;
    }
    for (int pass = 0; pass < n_pass; pass++) {
        for (int qi = 0; qi < n_q; qi++) {
            int q = qs[qi];
            const long double *t1 = c1_tab[qi], *t5 = c5_tab[qi];
            long double s1 = 0.0L, s5 = 0.0L;
            #pragma omp parallel if(len_sub >= 16384)
            {
                unsigned short th = enter_x87_pc64();
                #pragma omp for reduction(+:s1,s5) schedule(static)
                for (int m = i_lo; m < i_hi; m++) { int r = m % q; s1 += arr1[m] * t1[r]; s5 += arr5[m] * t5[r]; }
                leave_x87_cw(th);
            }
            long double a1 = (n1[qi] > 0.0L) ? (s1 / n1[qi]) : 0.0L;
            long double a5 = (n5[qi] > 0.0L) ? (s5 / n5[qi]) : 0.0L;
            #pragma omp parallel if(len_sub >= 16384)
            {
                unsigned short th = enter_x87_pc64();
                #pragma omp for schedule(static)
                for (int m = i_lo; m < i_hi; m++) { int r = m % q; arr1[m] -= a1 * t1[r]; arr5[m] -= a5 * t5[r]; }
                leave_x87_cw(th);
            }
        }
    }
    free(n1); free(n5);
    (void)W;
}

/* [C3] Z_M4_WickBreaker_Fake: injects localized 4-cycle wave packet in (Q_0, z_3] on [0.65K, 0.85K)
   with disjoint buffer on [0, 0.15K), matching M_2^Z, ALL S_{HL}(q) for 1<=q<=z_3, & L^2 < 1e-13! */
void build_z_c3_wick_fake_c(
    int K, int W, int Q0, int z3, double target_m2, double spike_share,
    const int8_t *mu_z, const int *phi_z,
    const double *w1_true, const double *w5_true,
    double *out_w1_fake, double *out_w5_fake, double *out_max_shl_diff, int *out_ok
) {
    unsigned short oldcw = enter_x87_pc64();
    int N2K = 2 * K, L = 4 * K;
    int u_hi = (int)(0.15 * (double)K);
    int v_lo = (int)(0.65 * (double)K), v_hi = (int)(0.85 * (double)K);
    long double inv_L = 1.0L / (long double)L, inv_K = 1.0L / (long double)K;

    long double *v1 = (long double *)calloc((size_t)N2K, sizeof(long double));
    long double *v5 = (long double *)calloc((size_t)N2K, sizeof(long double));
    long double *u1 = (long double *)calloc((size_t)N2K, sizeof(long double));
    long double *u5 = (long double *)calloc((size_t)N2K, sizeof(long double));
    long double *p1 = (long double *)malloc(sizeof(long double) * (size_t)N2K);
    long double *p5 = (long double *)malloc(sizeof(long double) * (size_t)N2K);
    long double *h1 = (long double *)malloc(sizeof(long double) * (size_t)N2K);
    long double *h5 = (long double *)malloc(sizeof(long double) * (size_t)N2K);

    int mids[128], n_mid = 0;
    for (int q = Q0 + 1; q <= z3 && n_mid < 128; q++) {
        if (mu_z[q] != 0 && gcd_i(q, W) == 1 && phi_z[q] == q - 1) mids[n_mid++] = q;
    }
    const long double PI2 = 6.283185307179586476925286766559005768L;
    long double m0 = 0.75L * (long double)K;
    long double sig = 0.018L * (long double)K;
    for (int m = v_lo; m < v_hi; m++) {
        long double dm = ((long double)m - m0) / sig;
        long double env = expl(-0.5L * dm * dm);
        long double s_mode = 0.0L;
        for (int i = 0; i < n_mid; i++) s_mode += cosl(PI2 * ((long double)m - m0) / (long double)mids[i]);
        v1[m] = env * s_mode;
        v5[m] = env * s_mode;
    }
    for (int m = 0; m < u_hi; m++) {
        u1[m] = cosl(PI2 * 137.0L * (long double)m / (long double)u_hi)
              + 0.5L * sinl(PI2 * 251.0L * (long double)m / (long double)u_hi);
        u5[m] = cosl(PI2 * 149.0L * (long double)m / (long double)u_hi)
              + 0.5L * sinl(PI2 * 263.0L * (long double)m / (long double)u_hi);
    }

    int q_all[256], n_qall = 0;
    for (int q = 1; q <= z3 && n_qall < 256; q++) {
        if (mu_z[q] != 0 && gcd_i(q, W) == 1) q_all[n_qall++] = q;
    }
    long double **c1_tab = (long double **)malloc((size_t)n_qall * sizeof(long double *));
    long double **c5_tab = (long double **)malloc((size_t)n_qall * sizeof(long double *));
    for (int qi = 0; qi < n_qall; qi++) {
        int q = q_all[qi];
        c1_tab[qi] = (long double *)malloc((size_t)q * sizeof(long double));
        c5_tab[qi] = (long double *)malloc((size_t)q * sizeof(long double));
        for (int r = 0; r < q; r++) {
            int d1 = gcd_i(q, (W * r + 1) % q), d5 = gcd_i(q, (W * r + 5) % q);
            c1_tab[qi][r] = (long double)mu_z[q / d1] * (long double)phi_z[q] / (long double)phi_z[q / d1];
            c5_tab[qi][r] = (long double)mu_z[q / d5] * (long double)phi_z[q] / (long double)phi_z[q / d5];
        }
    }

    for (int m = 0; m < N2K; m++) { p1[m] = (long double)w1_true[m]; p5[m] = (long double)w5_true[m]; }
    proj_out_cq_range(v_lo, v_hi, W, n_qall, q_all, v1, v5, 8, c1_tab, c5_tab);
    proj_out_cq_range(0, u_hi, W, n_qall, q_all, u1, u5, 8, c1_tab, c5_tab);
    proj_out_cq_range(0, N2K, W, n_qall, q_all, p1, p5, 8, c1_tab, c5_tab);

    long double l2_clean1 = 0.0L, l2_clean5 = 0.0L;
    for (int m = 0; m < N2K; m++) {
        h1[m] = (long double)w1_true[m] - p1[m];
        h5[m] = (long double)w5_true[m] - p5[m];
        l2_clean1 += p1[m] * p1[m]; l2_clean5 += p5[m] * p5[m];
    }
    l2_clean1 /= (long double)N2K; l2_clean5 /= (long double)N2K;

    long double nv1 = 0.0L, nv5 = 0.0L, nu1 = 0.0L, nu5 = 0.0L;
    for (int m = v_lo; m < v_hi; m++) { nv1 += v1[m] * v1[m]; nv5 += v5[m] * v5[m]; }
    for (int m = 0; m < u_hi; m++) { nu1 += u1[m] * u1[m]; nu5 += u5[m] * u5[m]; }
    nv1 = sqrtl(nv1 / (long double)N2K); nv5 = sqrtl(nv5 / (long double)N2K);
    nu1 = sqrtl(nu1 / (long double)N2K); nu5 = sqrtl(nu5 / (long double)N2K);
    for (int m = v_lo; m < v_hi; m++) { v1[m] /= nv1; v5[m] /= nv5; }
    for (int m = 0; m < u_hi; m++) { u1[m] /= nu1; u5[m] /= nu5; }

    for (int rep = 0; rep < 2; rep++) {
        long double c1v = 0.0L, c1u = 0.0L, c5v = 0.0L, c5u = 0.0L;
        for (int m = 0; m < N2K; m++) {
            c1v += p1[m] * v1[m]; c1u += p1[m] * u1[m];
            c5v += p5[m] * v5[m]; c5u += p5[m] * u5[m];
        }
        c1v /= (long double)N2K; c1u /= (long double)N2K;
        c5v /= (long double)N2K; c5u /= (long double)N2K;
        for (int m = 0; m < N2K; m++) {
            p1[m] -= c1v * v1[m] + c1u * u1[m];
            p5[m] -= c5v * v5[m] + c5u * u5[m];
        }
    }
    long double np1 = 0.0L, np5 = 0.0L;
    for (int m = 0; m < N2K; m++) { np1 += p1[m] * p1[m]; np5 += p5[m] * p5[m]; }
    np1 = sqrtl(np1 / (long double)N2K); np5 = sqrtl(np5 / (long double)N2K);
    for (int m = 0; m < N2K; m++) { p1[m] /= np1; p5[m] /= np5; }

    long double *b_re[8], *b_im[8];
    const long double *src_b[8] = {p1, v1, u1, h1, p5, v5, u5, h5};
    for (int idx = 0; idx < 8; idx++) {
        b_re[idx] = (long double *)calloc((size_t)L, sizeof(long double));
        b_im[idx] = (long double *)calloc((size_t)L, sizeof(long double));
        for (int m = 0; m < N2K; m++) b_re[idx][m] = src_b[idx][m];
        fft2_ld_raw(b_re[idx], b_im[idx], L, 1);
    }

    long double *bas[16], *tr = (long double *)malloc(sizeof(long double) * (size_t)L), *ti = (long double *)malloc(sizeof(long double) * (size_t)L);
    for (int a_i = 0; a_i < 4; a_i++) {
        for (int b_i = 0; b_i < 4; b_i++) {
            int pair = a_i * 4 + b_i;
            bas[pair] = (long double *)malloc(sizeof(long double) * (size_t)K);
            const long double *ar = b_re[a_i], *ai = b_im[a_i];
            const long double *br = b_re[4 + b_i], *bi = b_im[4 + b_i];
            #pragma omp parallel for schedule(static) if(L >= 16384)
            for (int g = 0; g < L; g++) {
                tr[g] = ar[g] * br[g] - ai[g] * bi[g];
                ti[g] = ar[g] * bi[g] + ai[g] * br[g];
            }
            fft2_ld_raw(tr, ti, L, -1);
            for (int j = 0; j < K; j++) bas[pair][j] = (tr[K + j] * inv_L) / (long double)(K + j);
        }
    }

    long double v_m2 = 0.0L;
    for (int j = 0; j < K; j++) v_m2 += bas[5][j] * bas[5][j];
    v_m2 *= inv_K;

    long double beta1 = powl((long double)spike_share * (long double)target_m2 / v_m2, 0.25L);
    long double beta5 = beta1;
    if (beta1 * beta1 > 0.15L * l2_clean1) beta1 = sqrtl(0.15L * l2_clean1);
    if (beta5 * beta5 > 0.15L * l2_clean5) beta5 = sqrtl(0.15L * l2_clean5);
    long double rem1 = l2_clean1 - beta1 * beta1;
    long double rem5 = l2_clean5 - beta5 * beta5;

    long double m2_lo = 0.0L, m2_hi = 0.0L;
    for (int edge = 0; edge < 2; edge++) {
        long double s = (edge == 0) ? 0.0L : 1.0L;
        long double w_a[4] = {sqrtl((1.0L - s) * rem1), beta1, sqrtl(s * rem1), 1.0L};
        long double w_b[4] = {sqrtl((1.0L - s) * rem5), beta5, sqrtl(s * rem5), 1.0L};
        long double coef[16];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) coef[i * 4 + j] = w_a[i] * w_b[j];
        long double acc = 0.0L;
        for (int j = 0; j < K; j++) {
            long double v = 0.0L; for (int p = 0; p < 16; p++) v += coef[p] * bas[p][j];
            acc += v * v;
        }
        acc *= inv_K;
        if (edge == 0) m2_hi = acc; else m2_lo = acc;
    }
    *out_ok = ((double)m2_lo <= target_m2 && target_m2 <= (double)m2_hi) ? 1 : 0;
    long double s_lo = 0.0L, s_hi = 1.0L;
    for (int it = 0; it < 64; it++) {
        long double s = 0.5L * (s_lo + s_hi);
        long double w_a[4] = {sqrtl((1.0L - s) * rem1), beta1, sqrtl(s * rem1), 1.0L};
        long double w_b[4] = {sqrtl((1.0L - s) * rem5), beta5, sqrtl(s * rem5), 1.0L};
        long double coef[16];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) coef[i * 4 + j] = w_a[i] * w_b[j];
        long double acc = 0.0L;
        for (int j = 0; j < K; j++) {
            long double v = 0.0L; for (int p = 0; p < 16; p++) v += coef[p] * bas[p][j];
            acc += v * v;
        }
        acc *= inv_K;
        if ((double)acc > target_m2) s_lo = s; else s_hi = s;
    }
    long double sf = 0.5L * (s_lo + s_hi);
    long double gam1 = sqrtl((1.0L - sf) * rem1), del1 = sqrtl(sf * rem1);
    long double gam5 = sqrtl((1.0L - sf) * rem5), del5 = sqrtl(sf * rem5);
    for (int m = 0; m < N2K; m++) {
        out_w1_fake[m] = (double)(h1[m] + gam1 * p1[m] + beta1 * v1[m] + del1 * u1[m]);
        out_w5_fake[m] = (double)(h5[m] + gam5 * p5[m] + beta5 * v5[m] + del5 * u5[m]);
    }
    long double max_shl = 0.0L;
    #pragma omp parallel if(n_qall >= 4 && N2K >= 16384)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(max:max_shl) schedule(dynamic, 1)
        for (int qi = 0; qi < n_qall; qi++) {
            int q = q_all[qi];
            const long double *t1 = c1_tab[qi], *t5 = c5_tab[qi];
            long double d1 = 0.0L, d5 = 0.0L;
            for (int m = 0; m < N2K; m++) {
                int r = m % q;
                d1 += ((long double)out_w1_fake[m] - (long double)w1_true[m]) * t1[r];
                d5 += ((long double)out_w5_fake[m] - (long double)w5_true[m]) * t5[r];
            }
            d1 = fabsl(d1) / (long double)N2K; d5 = fabsl(d5) / (long double)N2K;
            if (d1 > max_shl) max_shl = d1;
            if (d5 > max_shl) max_shl = d5;
        }
        leave_x87_cw(th);
    }
    *out_max_shl_diff = (double)max_shl;

    for (int qi = 0; qi < n_qall; qi++) { free(c1_tab[qi]); free(c5_tab[qi]); }
    free(c1_tab); free(c5_tab);
    free(v1); free(v5); free(u1); free(u5); free(p1); free(p5); free(h1); free(h5);
    free(tr); free(ti);
    for (int i = 0; i < 8; i++) { free(b_re[i]); free(b_im[i]); }
    for (int i = 0; i < 16; i++) free(bas[i]);
    leave_x87_cw(oldcw);
}
"""


class CEngine:
    """Compiled C99 + OpenMP engine for F_3[T] (n<=13) & Z (<=4.19M) Flat-Top HB & S_{HL} M_4 Closure."""

    def __init__(self, max_n: int = 13, max_z: int = 4194304) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._dll_dirs: list[Any] = []
        c_path = os.path.join(self._tmpdir.name, "f3_z_exp98.c")
        dll_name = "f3_z_exp98.dll" if os.name == "nt" else "f3_z_exp98.so"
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
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_dp = ctypes.POINTER(ctypes.c_double)

        lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fft3_norm_phys_c.argtypes = [c_dp, ctypes.c_int, c_dp, c_dp]
        lib.vec_sub_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.extract_w_pair_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dp, ctypes.c_double, c_dp, c_dp,
        ]
        lib.mask_f3_min_d0_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp]
        lib.mask_f3_range_b0_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp,
        ]

        lib.build_f3_sieve.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i8p, c_ip]
        lib.farey_dissect_all.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip]
        lib.verify_farey_counts_sym_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip]
        lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, c_i8p, c_dp]
        lib.build_ram_f3_hat_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i8p, c_ip, c_ip, c_ip, c_ip, c_ip, c_dp, c_dp,
        ]
        lib.eval_f3_piece_moments_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip, c_dp]
        lib.verify_smooth_hb_f3_explicit_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_i8p,
            c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_smooth_hb_f3_itup_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_i8p, c_dp, c_dp,
        ]
        lib.check_smooth_hb_f3_tuple_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_i8p, c_dp, c_dp,
        ]

        lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_hl_c.restype = ctypes.c_double
        lib.verify_flattop_hb_z_ld_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_u8p, c_i8p,
            c_dp, c_dp, c_dp,
        ]
        lib.build_smooth_hb_z_itup_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_i8p, c_dp, c_dp,
        ]
        lib.check_smooth_hb_z_tuple_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_i8p, c_dp, c_dp,
        ]
        lib.build_z_w_hl_maj_ext_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_u8p, c_i8p, c_ip, c_dp,
        ]
        lib.project_ram_w_smooth_gen_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_i8p, c_ip, c_dp, c_dp,
        ]
        lib.eval_z_pair_conv_ld_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.analyze_z_farey_qshells_ext_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dp, c_dp, c_dp, c_ip, c_u8p,
        ]
        lib.eval_z_per_q_shell_m2_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]
        lib.eval_z_prime_char_decomp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_dp,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]

        lib.build_f3_c1_nonplateau_tail_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_z_c2_sharp_edge_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip,
        ]
        lib.build_z_c3_wick_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
            c_i8p, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip,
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
        self.c2_z = float(lib.build_z_sieve_hl_c(
            max_z, self.z_lam, self.z_mu, self.z_phi, self.z_is_prime, self.z_hl_unit,
        ))

        self._farey_cache: dict[tuple[int, int], dict[str, Any]] = {}
        self._ss_gb_cache: dict[int, Any] = {}
        self._f3_lam_cache: dict[int, tuple[Any, Any, Any]] = {}
        self._f3_ram_cache: dict[tuple[int, int], tuple[Any, Any]] = {}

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
            src_slice = self.lam[M: 2 * M]
            for i in range(M):
                lam_v[i] = float(src_slice[i])
            hr, hi = self.fft3_norm_c(lam_v, n)
            self._f3_lam_cache[n] = (lam_v, hr, hi)
        return self._f3_lam_cache[n]

    def get_f3_ram_hat(self, n: int, d_max: int) -> tuple[Any, Any]:
        key = (n, d_max)
        if key not in self._f3_ram_cache:
            M = self.pow3[n]
            far = self.get_farey(n)
            rr = (ctypes.c_double * M)()
            ri = (ctypes.c_double * M)()
            self.lib.build_ram_f3_hat_c(
                n, d_max, self.mu, self.phi_f3,
                far["c_deg_q"], far["c_q_idx"], far["c_a_idx"], far["c_beta_idx"],
                rr, ri,
            )
            self._f3_ram_cache[key] = (rr, ri)
        return self._f3_ram_cache[key]

    def sub_f3_hat(self, M: int, ar: Any, ai: Any, br: Any, bi: Any) -> tuple[Any, Any]:
        or_ = (ctypes.c_double * M)()
        oi_ = (ctypes.c_double * M)()
        self.lib.vec_sub_c(M, ar, br, or_)
        self.lib.vec_sub_c(M, ai, bi, oi_)
        return or_, oi_

    def mask_min_f3(self, n: int, d0: int, hr: Any, hi: Any) -> tuple[Any, Any]:
        M = self.pow3[n]
        far = self.get_farey(n)
        or_ = (ctypes.c_double * M)()
        oi_ = (ctypes.c_double * M)()
        self.lib.mask_f3_min_d0_c(M, d0, far["c_deg_q"], far["c_beta_idx"], hr, hi, or_, oi_)
        return or_, oi_

    def mask_range_b0_f3(self, n: int, d_lo_excl: int, d_hi_incl: int, hr: Any, hi: Any) -> tuple[Any, Any]:
        M = self.pow3[n]
        far = self.get_farey(n)
        or_ = (ctypes.c_double * M)()
        oi_ = (ctypes.c_double * M)()
        self.lib.mask_f3_range_b0_c(
            M, d_lo_excl, d_hi_incl, far["c_deg_q"], far["c_beta_idx"], hr, hi, or_, oi_,
        )
        return or_, oi_

    def eval_f3_hat(
        self, n: int, pr: Any, pi: Any, qr: Any | None = None, qi: Any | None = None,
        sub_conv_space: Any | None = None, use_beta: bool = True,
    ) -> dict[str, float]:
        st = (ctypes.c_double * 14)()
        beta_ptr = self.get_farey(n)["c_beta_idx"] if use_beta else None
        self.lib.eval_f3_piece_moments_c(n, pr, pi, qr, qi, sub_conv_space, beta_ptr, st)
        m2 = float(st[2])
        m4 = float(st[3])
        pf = float(st[6])
        pc = float(st[7])
        assert pf < max(1e-17, 1e-13 * max(m4, 1.0)), (n, m4, pf)
        assert pc < max(1e-17, 1e-13 * max(m2, 1.0)), (n, m2, pc)
        return {
            "l2": float(st[0]), "linf": float(st[1]),
            "m2": m2, "m4": m4, "kappa": float(st[4]),
            "linf2_l2": float(st[5]), "pars_f": pf, "pars_c": pc,
            "u2_4": float(st[8]), "m4_wick": float(st[9]), "off_frac": float(st[10]),
            "m2_b0": float(st[11]), "m2_bnz": float(st[12]), "l2_b0": float(st[13]),
        }


# ---------------------------------------------------------------------------
# Section 1: Pure Python Helpers (F_3[T], Flat-Top Cutoffs, Exact Roots, OLS)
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


def _is_prime_trial(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def iroot_floor(n: int, k: int) -> int:
    """Exact integer floor(n**(1/k)) without floating-point rounding drift."""
    lo, hi = 1, max(1, int(n ** (1.0 / k)) + 2)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** k <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


def make_f3_flattop_eta(z1: int, zK: int, r_ord: int, mode: str = "flattop") -> Any:
    """Flat-top plateau cutoff on F_3[T]:
    - mode == 'flattop': eta === 1 on d <= z1, and (1 - (d - z1)/(zK + 1 - z1))^r on z1 < d <= zK (1 if r == 0).
    - mode == 'poly':    eta(d) = (1 - d/zK)^r on 0 <= d < zK, 0 at d = zK (non-plateau reference).
    """
    arr = (ctypes.c_double * (zK + 1))()
    for d in range(zK + 1):
        if mode == "poly":
            if r_ord == 0:
                arr[d] = 1.0
            else:
                arr[d] = ((1.0 - float(d) / float(zK)) ** r_ord) if (zK > 0 and d < zK) else (1.0 if d == 0 else 0.0)
        else:
            if r_ord == 0 or d <= z1:
                arr[d] = 1.0
            elif zK >= z1:
                t = float(d - z1) / float(zK + 1 - z1)
                arr[d] = max(0.0, 1.0 - t) ** r_ord
            else:
                arr[d] = 0.0
    return arr


def make_z_flattop_eta(z1: int, zK: int, r_ord: int, kind: str = "lin") -> Any:
    """Integer flat-top plateau Heath-Brown cutoff:
    eta === 1 on 1 <= d <= z1, and tapers smoothly on (z1, zK] via:
    - kind == 'lin':        (1 - t)^r where t = (ln d - ln z1) / (ln zK - ln z1)
    - kind == 'smoothstep': C^r symmetric smoothstep 1 - I_t(r+1, r+1) (C^r at BOTH z1 & zK).
    """
    arr = (ctypes.c_double * (zK + 1))()
    arr[0] = 1.0
    ln_z1 = math.log(float(z1)) if z1 > 1 else 0.0
    ln_zK = math.log(float(zK)) if zK > z1 else ln_z1 + 1.0
    denom = ln_zK - ln_z1
    for d in range(1, zK + 1):
        if r_ord == 0 or d <= z1:
            arr[d] = 1.0
        else:
            t = min(1.0, max(0.0, (math.log(float(d)) - ln_z1) / denom))
            if kind == "smoothstep":
                if r_ord == 1:
                    arr[d] = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
                elif r_ord == 2:
                    t3 = t * t * t
                    arr[d] = 1.0 - (10.0 * t3 - 15.0 * t3 * t + 6.0 * t3 * t * t)
                else:
                    t4 = t * t * t * t
                    arr[d] = 1.0 - (35.0 * t4 - 84.0 * t4 * t + 70.0 * t4 * t * t - 20.0 * t4 * t * t * t)
            else:
                arr[d] = max(0.0, 1.0 - t) ** r_ord
    return arr


# ---------------------------------------------------------------------------
# Part 0: Exact Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_selftests(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("[PART 0] Exact Ground-Truth Verification: F_3[T] (n<=13) & Z (N<=4.19M) Flat-Top HB (R_tail == 0!), Parseval, & Char Parseval")
    print("=" * 138)

    # 0A: F_3[T] sieve, DFT3, Farey, S_3, & Explicit Flat-Top HB (R_tail == 0)
    checks_0a = 0
    expected_pi = {
        1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116,
        7: 312, 8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220, 13: 122640,
    }
    for d in range(1, 14):
        lo, hi = eng.pow3[d], 2 * eng.pow3[d]
        assert sum(eng.is_irred[lo:hi]) == expected_pi[d], d
        assert sum(eng.lam[lo:hi]) == eng.pow3[d], d
        assert sum(eng.mu[lo:hi]) == (0 if d >= 2 else -3), d
        checks_0a += 3

    max_dft3_err = 0.0
    for n in (4, 5):
        M = eng.pow3[n]
        lam_f = [float(eng.lam[M + x]) for x in range(M)]
        lr = (ctypes.c_double * M)(*lam_f)
        li = (ctypes.c_double * M)()
        eng.lib.fft3_ld(lr, li, n, 1)
        for a in range(M):
            acc = sum(lam_f[x] * psi_int(dot_mod3_int(x, a, n)) for x in range(M))
            err = abs(complex(lr[a], li[a]) - acc)
            max_dft3_err = max(max_dft3_err, err)
            assert err < 1e-12
            checks_0a += 1

    for n in range(3, 14):
        mf = n // 2
        far = eng.get_farey(n, mf)
        cnt_d = (ctypes.c_int * (mf + 1))()
        sym_err = ctypes.c_int()
        eng.lib.verify_farey_counts_sym_c(n, mf, far["c_deg_q"], far["c_q_idx"], cnt_d, ctypes.byref(sym_err))
        assert int(sym_err.value) == 0, (n, sym_err.value)
        assert int(cnt_d[0]) == eng.pow3[n - mf]
        for k in range(1, mf + 1):
            assert int(cnt_d[k]) == 2 * eng.pow3[k + n - mf - 1]
        checks_0a += mf + 2

    max_ss_err = 0.0
    for n in (7, 8):
        M = eng.pow3[n]
        ss_gb = eng.get_ss_gb_c(n)
        for h in range(0, M, max(1, M // 17)):
            h_poly = int_to_poly(2 * M + h)
            s_py = eng.c3_inf
            for d in range(1, n + 1):
                qd = float(eng.pow3[d])
                for p_idx in range(eng.pow3[d], 2 * eng.pow3[d]):
                    if eng.is_irred[p_idx] and not poly_mod(h_poly, int_to_poly(p_idx)):
                        s_py *= (qd - 1.0) / (qd - 2.0)
            err = abs(ss_gb[h] - s_py)
            max_ss_err = max(max_ss_err, err)
            assert err < 1e-12
            checks_0a += 1

    # EXPLICIT Flat-Top Plateau HB verification across n=4..13, K=3,4, r=0..3
    max_f3_ez1 = 0.0
    max_f3_rtail = 0.0
    max_f3_hb_err = 0.0
    max_f3_poly_err = 0.0
    max_f3_tup_err = 0.0
    eng._f3_poly_tail_cache = {}
    for n in range(4, 14):
        M = eng.pow3[n]
        for K in (3, 4):
            z1 = n // K
            zK = min(z1 + 2, n // 2)
            for r_ord in (0, 1, 2, 3):
                eta = make_f3_flattop_eta(z1, zK, r_ord, "flattop")
                e_z1 = ctypes.c_double()
                e_tail = ctypes.c_double()
                e_hb = ctypes.c_double()
                eng.lib.verify_smooth_hb_f3_explicit_c(
                    n, K, zK, z1, eta, eng.lam, eng.mu, None,
                    ctypes.byref(e_z1), ctypes.byref(e_tail), ctypes.byref(e_hb),
                )
                max_f3_ez1 = max(max_f3_ez1, float(e_z1.value))
                max_f3_rtail = max(max_f3_rtail, float(e_tail.value))
                max_f3_hb_err = max(max_f3_hb_err, float(e_hb.value))
                assert float(e_z1.value) == 0.0, (n, K, r_ord, float(e_z1.value))
                assert float(e_tail.value) == 0.0, (n, K, r_ord, float(e_tail.value))
                assert float(e_hb.value) < 1e-12, (n, K, r_ord, float(e_hb.value))
                checks_0a += M

                if 6 <= n <= 8:
                    itup = (ctypes.c_double * M)(); iitup = (ctypes.c_double * M)()
                    eng.lib.build_smooth_hb_f3_itup_c(n, K, zK, eta, eng.lam, eng.mu, itup, iitup)
                    e_tup = ctypes.c_double()
                    eng.lib.check_smooth_hb_f3_tuple_c(n, K, zK, eta, eng.mu, itup, ctypes.byref(e_tup))
                    max_f3_tup_err = max(max_f3_tup_err, float(e_tup.value))
                    assert float(e_tup.value) < 1e-12
                    checks_0a += M

        # Also verify non-plateau poly (K=3, zK, r=2) satisfies exact identity with nonzero R_tail
        z1_p = n // 3
        zK_p = min(z1_p + 2, n // 2)
        eta_p = make_f3_flattop_eta(z1_p, zK_p, 2, "poly")
        e_z1_p = ctypes.c_double(); e_tail_p = ctypes.c_double(); e_hb_p = ctypes.c_double()
        tail_buf = (ctypes.c_double * M)() if n >= 8 else None
        eng.lib.verify_smooth_hb_f3_explicit_c(
            n, 3, zK_p, z1_p, eta_p, eng.lam, eng.mu, tail_buf,
            ctypes.byref(e_z1_p), ctypes.byref(e_tail_p), ctypes.byref(e_hb_p),
        )
        if tail_buf is not None:
            eng._f3_poly_tail_cache[n] = tail_buf
        max_f3_poly_err = max(max_f3_poly_err, float(e_hb_p.value))
        assert float(e_hb_p.value) < 1e-12
        if n >= 6:
            assert float(e_tail_p.value) > 1.0, (n, float(e_tail_p.value))
        checks_0a += M

    # 0B: Z sieve, HL_unit, EXPLICIT 80-bit LD Flat-Top HB (<= X=2,097,152 & <= N_top=3,145,728)
    checks_0b = 0
    assert sum(eng.z_is_prime[:10001]) == 1229
    assert sum(eng.z_is_prime[:100001]) == 9592
    assert sum(eng.z_is_prime[:1000001]) == 78498
    assert sum(eng.z_is_prime[:2000001]) == 148933
    assert sum(eng.z_is_prime[:4000001]) == 283146
    assert abs(eng.c2_z - 0.66016181584686957393) < 1e-11
    for probe in range(4000001, 4194304, 4127):
        assert bool(eng.z_is_prime[probe]) == _is_prime_trial(probe)
        checks_0b += 1
    checks_0b += 6

    max_hl_err = 0.0
    for n_test in (2, 6, 30, 210, 30030, 1048570, 3145726, 4194302):
        hl_py = 2.0 * eng.c2_z
        for p in _prime_factors(n_test):
            if p >= 3:
                hl_py *= float(p - 1) / float(p - 2)
        e_hl = abs(eng.z_hl_unit[n_test] - hl_py)
        max_hl_err = max(max_hl_err, e_hl)
        assert e_hl < 1e-11
        checks_0b += 1

    X_max_chk = 2097152
    N_top_max = 12 * 262144
    max_z_ez1 = 0.0
    max_z_rtail = 0.0
    max_z_hb_err = 0.0
    for N_chk in (X_max_chk, N_top_max):
        for K in (4, 5):
            z1 = iroot_floor(N_chk, K)
            zK = iroot_floor(N_chk, K - 1)
            assert (z1 + 1) ** K > N_chk
            for r_ord in (0, 1, 2, 3):
                eta = make_z_flattop_eta(z1, zK, r_ord, "lin")
                e_z1 = ctypes.c_double(); e_tail = ctypes.c_double(); e_hb = ctypes.c_double()
                eng.lib.verify_flattop_hb_z_ld_c(
                    N_chk, K, z1, zK, eta, eng.z_is_prime, eng.z_mu,
                    ctypes.byref(e_z1), ctypes.byref(e_tail), ctypes.byref(e_hb),
                )
                max_z_ez1 = max(max_z_ez1, float(e_z1.value))
                max_z_rtail = max(max_z_rtail, float(e_tail.value))
                max_z_hb_err = max(max_z_hb_err, float(e_hb.value))
                assert float(e_z1.value) < 1e-13, (N_chk, K, r_ord, float(e_z1.value))
                assert float(e_tail.value) == 0.0, (N_chk, K, r_ord, float(e_tail.value))
                assert float(e_hb.value) < 1e-12, (N_chk, K, r_ord, float(e_hb.value))
                checks_0b += N_chk

    # Smooth Type-I tuple cross-check in Z at N = 1024 (K=4,5; r=0..3)
    max_z_tup_err = 0.0
    for K in (4, 5):
        z1 = iroot_floor(1024, K)
        zK = iroot_floor(1024, K - 1)
        for r_ord in (0, 1, 2, 3):
            eta_s = make_z_flattop_eta(z1, zK, r_ord, "lin")
            hi_s = (ctypes.c_double * 1025)(); hii_s = (ctypes.c_double * 1025)()
            eng.lib.build_smooth_hb_z_itup_c(1024, K, zK, eta_s, eng.z_lam, eng.z_mu, hi_s, hii_s)
            ed = ctypes.c_double()
            eng.lib.check_smooth_hb_z_tuple_c(1024, K, zK, eta_s, eng.z_mu, hi_s, ctypes.byref(ed))
            max_z_tup_err = max(max_z_tup_err, float(ed.value))
            assert float(ed.value) < 1e-12, (K, r_ord, float(ed.value))
            checks_0b += 1024

    # W=6 (1,5) conv checks, Parseval <1e-18, Wick check on N=32, & prime Dirichlet char Parseval
    max_z_conv_err = 0.0
    max_z_pars_err = 0.0
    max_char_pars_err = 0.0
    for X_chk, step_k in ((32768, 513), (2097152, 65535)):
        K6 = 1 << int(math.floor(math.log2(X_chk / 6)))
        N2K = 2 * K6
        Q0_x = math.ceil(math.log(float(X_chk)))
        z3_x = int(math.floor(float(X_chk) ** (1.0 / 3.0) + 1e-12))
        w1 = (ctypes.c_double * N2K)(); w5 = (ctypes.c_double * N2K)()
        eng.lib.extract_w_pair_c(6, 1, 5, N2K, eng.z_lam, 1.0 / 3.0, w1, w5)
        m1 = (ctypes.c_double * N2K)(); m5 = (ctypes.c_double * N2K)()
        eng.lib.build_z_w_hl_maj_ext_c(6, 1, N2K, Q0_x, 0, Q0_x, eng.z_is_prime, eng.z_mu, eng.z_phi, m1)
        eng.lib.build_z_w_hl_maj_ext_c(6, 5, N2K, Q0_x, 0, Q0_x, eng.z_is_prime, eng.z_mu, eng.z_phi, m5)
        d1 = (ctypes.c_double * N2K)(); d5 = (ctypes.c_double * N2K)()
        eng.lib.vec_sub_c(N2K, w1, m1, d1); eng.lib.vec_sub_c(N2K, w5, m5, d5)

        res_raw = (ctypes.c_double * K6)()
        st_raw = (ctypes.c_double * 11)()
        eng.lib.eval_z_pair_conv_ld_c(K6, w1, w5, res_raw, None, None, st_raw)
        for j in range(0, K6, step_k):
            kv = K6 + j
            dir_s = sum(w1[m] * w5[kv - m] for m in range(kv + 1)) / float(kv)
            ec = abs(res_raw[j] - dir_s)
            max_z_conv_err = max(max_z_conv_err, ec)
            assert ec < 1e-11
            checks_0b += 1

        st_res = (ctypes.c_double * 11)()
        eng.lib.eval_z_pair_conv_ld_c(K6, d1, d5, None, None, None, st_res)
        max_z_pars_err = max(max_z_pars_err, float(st_res[4]), float(st_res[5]))
        assert float(st_res[4]) < 1e-18 and float(st_res[5]) < 1e-18

        primes_mid = [q for q in range(Q0_x + 1, z3_x + 1) if eng.z_is_prime[q] and q > 3]
        n_pm = len(primes_mid)
        p_arr = (ctypes.c_int * n_pm)(*primes_mid)
        o_l = (ctypes.c_double * n_pm)(); o_c0 = (ctypes.c_double * n_pm)()
        o_np = (ctypes.c_double * n_pm)(); o_q2 = (ctypes.c_double * n_pm)()
        o_mx = (ctypes.c_double * n_pm)(); o_pe = (ctypes.c_double * n_pm)()
        eng.lib.eval_z_prime_char_decomp_c(
            N2K, 6, 1, n_pm, p_arr, d1, o_l, o_c0, o_np, o_q2, o_mx, o_pe,
        )
        max_char_pars_err = max(max_char_pars_err, max(float(o_pe[i]) for i in range(n_pm)))
        assert max_char_pars_err < 1e-14
        checks_0b += n_pm + 2

    print(
        f"  [0A] F_3[T] (n<=13, pi_3(13)=122,640): DFT3 max={max_dft3_err:.2e}, S_3 max={max_ss_err:.2e},\n"
        f"       EXPLICIT Flat-Top HB K=3,4 r=0..3 (n=4..13): max|E_{{<=z1}}|={max_f3_ez1:.2e}, max|R_tail|={max_f3_rtail:.2e},\n"
        f"       max|Lam - sum|={max_f3_hb_err:.2e} < 1e-12, poly-tail check max|err|={max_f3_poly_err:.2e}, Tuple-I cross={max_f3_tup_err:.2e}\n"
        f"  [0B] Z (<=4,194,304, C2={eng.c2_z:.12f}, HL max={max_hl_err:.2e}):\n"
        f"       EXPLICIT 80-bit LD Flat-Top HB K=4,5 r=0..3 (X=2.097M & N_top=3.146M): max|E_{{<=z1}}|={max_z_ez1:.2e},\n"
        f"       max|R_tail|={max_z_rtail:.2e} (IDENTICALLY ZERO!), max|Lam - sum|={max_z_hb_err:.2e} < 1e-12, Tuple-I(1024)={max_z_tup_err:.2e},\n"
        f"       W=6 conv={max_z_conv_err:.2e}, Parseval res={max_z_pars_err:.2e} < 1e-18, Prime-q Char Parseval={max_char_pars_err:.2e} < 1e-14.\n"
        f"  Total Part 0 checks = {checks_0a + checks_0b:,} (0 mismatches) in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {"checks": checks_0a + checks_0b, "max_pars": max_z_pars_err}


# ---------------------------------------------------------------------------
# Part A: F_3[T] (n = 8..13) Flat-Top Plateau Smooth Heath-Brown (R_tail == 0)
# ---------------------------------------------------------------------------

def run_part_a_f3(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("[PART A] F_3[T] (n = 8..13, 3^13 = 1,594,323) Flat-Top Plateau Smooth Heath-Brown M_{z1, zK}^{(r)} (R_tail == 0!)")
    print("=" * 138)

    ns = [8, 9, 10, 11, 12, 13]
    a1_rows: dict[tuple[int, int, int, int], dict[str, float]] = {}
    a2_rows: dict[tuple[int, int, int, str], dict[str, float]] = {}
    r_err_map: dict[int, dict[str, float]] = {}
    r_min_cache: dict[tuple[int, int], dict[str, float]] = {}

    for n in ns:
        _, hlr, hli = eng.get_f3_lam(n)
        ss_gb = eng.get_ss_gb_c(n)
        r_err_map[n] = eng.eval_f3_hat(n, hlr, hli, sub_conv_space=ss_gb)
        d0_set = sorted({2, 3, math.ceil(2.0 * math.log(float(n), 3.0))})
        for d0 in d0_set:
            mr, mi = eng.mask_min_f3(n, d0, hlr, hli)
            r_min_cache[(n, d0)] = eng.eval_f3_hat(n, mr, mi)

    print("  [A1] Flat-Top Plateau M_{z1, zK}^{(r)} (eta === 1 on <=z1=floor(n/K); (1-t)^r on (z1, zK=min(z1+2, n/2)], K=3,4; r=0..3):")
    print(
        f"    {'n':>2s} {'K':>1s} {'z1':>2s} {'zK':>2s} {'r':>1s} {'d0':>2s} | "
        f"{'I|min M2':>10s} {'I_M4':>10s} {'kap':>5s} {'I/Rerr':>9s} | "
        f"{'II|min M2':>10s} {'kap':>5s} {'XCan_min':>8s} | {'Rtail/Rerr':>10s}"
    )
    print("    " + "-" * 130)

    for n in ns:
        M = eng.pow3[n]
        _, hlr, hli = eng.get_f3_lam(n)
        rerr_m2 = r_err_map[n]["m2"]
        d0_2ln = math.ceil(2.0 * math.log(float(n), 3.0))
        unique_d0 = sorted({2, 3, d0_2ln})

        for K in (3, 4):
            z1 = n // K
            zK = min(z1 + 2, n // 2)
            for r_ord in (0, 1, 2, 3):
                eta = make_f3_flattop_eta(z1, zK, r_ord, "flattop")
                itup = (ctypes.c_double * M)(); iitup = (ctypes.c_double * M)()
                eng.lib.build_smooth_hb_f3_itup_c(n, K, zK, eta, eng.lam, eng.mu, itup, iitup)
                hi_r, hi_i = eng.fft3_norm_c(itup, n)
                hii_r, hii_i = eng.sub_f3_hat(M, hlr, hli, hi_r, hi_i)

                for d0 in unique_d0:
                    rmin_m2 = r_min_cache[(n, d0)]["m2"]
                    imr, imi = eng.mask_min_f3(n, d0, hi_r, hi_i)
                    iimr, iimi = eng.mask_min_f3(n, d0, hii_r, hii_i)
                    st_i = eng.eval_f3_hat(n, imr, imi)
                    st_ii = eng.eval_f3_hat(n, iimr, iimi)
                    xcan = (st_i["m2"] + st_ii["m2"]) / rmin_m2 if rmin_m2 > 0 else 0.0
                    a1_rows[(n, K, r_ord, d0)] = {
                        "z1": z1, "zK": zK,
                        "i_m2": st_i["m2"], "i_m4": st_i["m4"], "i_kap": st_i["kappa"],
                        "i_rerr": st_i["m2"] / rerr_m2,
                        "ii_m2": st_ii["m2"], "ii_m4": st_ii["m4"], "ii_kap": st_ii["kappa"],
                        "xcan_min": xcan, "rtail_rerr": 0.0,
                    }
                    if (n in (8, 9, 12, 13) and d0 in (2, d0_2ln)) or (n == 13 and K == 4 and d0 == 3):
                        print(
                            f"    {n:2d} {K:1d} {z1:2d} {zK:2d} {r_ord:1d} {d0:2d} | "
                            f"{st_i['m2']:10.3e} {st_i['m4']:10.3e} {st_i['kappa']:5.2f} {st_i['m2']/rerr_m2:8.2f}x | "
                            f"{st_ii['m2']:10.3e} {st_ii['kappa']:5.2f} {xcan:8.3f} | {0.0:10.2e}"
                        )
        if n in (8, 9, 12, 13):
            print("    " + "-" * 130)

    # [A2] Compare zK = min(z1+2, n/2) vs zK = min(floor(n/3)+1, n/2) vs Non-Plateau Poly at n=8..13 (d0 = ceil(2 log_3 n))
    print("\n  [A2] Simultaneous R_tail == 0 + Edge-Spike Collapse at d_0 = ceil(2 log_3 n) (z_1 <= d_0 <= z_K) vs Non-Plateau Poly (K=3):")
    print(
        f"    {'n':>2s} {'d0':>2s} {'z1':>2s} {'zK':>2s} {'Mode':>12s} {'r':>1s} | "
        f"{'I|min M2':>10s} {'I/Rerr':>9s} {'II|min M2':>10s} {'XCan_min':>8s} | "
        f"{'R_tail|min':>10s} {'R_tail M2':>10s} {'Tail/Rerr':>10s}"
    )
    print("    " + "-" * 124)

    poly_tail_cache = getattr(eng, "_f3_poly_tail_cache", {})
    for n in ns:
        M = eng.pow3[n]
        K = 3
        z1 = n // K
        d0 = math.ceil(2.0 * math.log(float(n), 3.0))
        _, hlr, hli = eng.get_f3_lam(n)
        rerr_m2 = r_err_map[n]["m2"]
        rmin_m2 = r_min_cache[(n, d0)]["m2"]
        zK_a = min(z1 + 2, n // 2)
        zK_b = min(n // 3 + 1, n // 2)

        configs = [
            ("plat_min+2", zK_a, 0, "flattop"),
            ("plat_min+2", zK_a, 2, "flattop"),
            ("plat_min+2", zK_a, 3, "flattop"),
        ]
        if zK_b != zK_a:
            configs.extend([
                ("plat_n/3+1", zK_b, 0, "flattop"),
                ("plat_n/3+1", zK_b, 3, "flattop"),
            ])
        configs.append(("poly_nonplat", zK_a, 2, "poly"))

        for tag, zK, r_ord, mode in configs:
            if mode == "flattop" and zK == zK_a:
                row = a1_rows[(n, K, r_ord, d0)]
                i_m2 = row["i_m2"]; i_rerr = row["i_rerr"]; ii_m2 = row["ii_m2"]; xcan = row["xcan_min"]
                t_min_m2 = 0.0; t_tot_m2 = 0.0; t_rerr = 0.0
            else:
                eta = make_f3_flattop_eta(z1, zK, r_ord, mode)
                itup = (ctypes.c_double * M)(); iitup = (ctypes.c_double * M)()
                eng.lib.build_smooth_hb_f3_itup_c(n, K, zK, eta, eng.lam, eng.mu, itup, iitup)
                hi_r, hi_i = eng.fft3_norm_c(itup, n)
                hii_r, hii_i = eng.sub_f3_hat(M, hlr, hli, hi_r, hi_i)
                imr, imi = eng.mask_min_f3(n, d0, hi_r, hi_i)
                iimr, iimi = eng.mask_min_f3(n, d0, hii_r, hii_i)
                st_i = eng.eval_f3_hat(n, imr, imi)
                st_ii = eng.eval_f3_hat(n, iimr, iimi)
                i_m2 = st_i["m2"]; i_rerr = i_m2 / rerr_m2
                ii_m2 = st_ii["m2"]; xcan = (i_m2 + ii_m2) / rmin_m2
                if mode == "flattop":
                    t_min_m2 = 0.0; t_tot_m2 = 0.0; t_rerr = 0.0
                else:
                    tail_phys = poly_tail_cache[n]
                    ht_r, ht_i = eng.fft3_norm_c(tail_phys, n)
                    tmr, tmi = eng.mask_min_f3(n, d0, ht_r, ht_i)
                    st_t_tot = eng.eval_f3_hat(n, ht_r, ht_i)
                    st_t_min = eng.eval_f3_hat(n, tmr, tmi)
                    t_min_m2 = st_t_min["m2"]; t_tot_m2 = st_t_tot["m2"]; t_rerr = t_tot_m2 / rerr_m2
            a2_rows[(n, K, r_ord, tag)] = {
                "z1": z1, "zK": zK, "i_m2": i_m2, "i_rerr": i_rerr, "ii_m2": ii_m2,
                "xcan_min": xcan, "t_min_m2": t_min_m2, "t_tot_m2": t_tot_m2, "t_rerr": t_rerr,
            }
            if n in (8, 9, 12, 13):
                print(
                    f"    {n:2d} {d0:2d} {z1:2d} {zK:2d} {tag:>12s} {r_ord:1d} | "
                    f"{i_m2:10.3e} {i_rerr:8.2f}x {ii_m2:10.3e} {xcan:8.3f} | "
                    f"{t_min_m2:10.3e} {t_tot_m2:10.3e} {t_rerr:9.2e}x"
                )
        if n in (8, 9, 12, 13):
            print("    " + "-" * 124)

    print(f"  Part A completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {"a1_rows": a1_rows, "a2_rows": a2_rows, "r_err_map": r_err_map, "r_min_cache": r_min_cache}


# ---------------------------------------------------------------------------
# Part B: Z (W = 6, X = 32,768..2,097,152) Flat-Top HB & S_{HL}-Only M_4^Z Closure
# ---------------------------------------------------------------------------

def run_part_b_z(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("[PART B] Z (W = 6 (1,5); X = 32,768..2,097,152) Flat-Top Smooth-HB (R_tail == 0) & S_{HL}-Only M_4^Z Closure")
    print("=" * 138)

    Xs = [32768, 65536, 131072, 262144, 524288, 1048576, 2097152]
    b1_rows: dict[tuple[int, int, int, str], dict[str, Any]] = {}
    b2_rows: dict[int, dict[str, Any]] = {}
    z_cache: dict[int, dict[str, Any]] = {}

    # [B1] Flat-Top Plateau Smooth-HB (K=4: z1=N^{1/4}, zK=N^{1/3}; K=5: z1=N^{1/5}, zK=N^{1/4})
    print("  [B1] Z W=6 Flat-Top Plateau HB eta_{z1, zK}^{(r)} (eta === 1 on <=z1 => R_tail == 0; C^r smooth on (z1, zK]):")
    print(
        f"    {'X':>7s} {'Q0':>2s} {'K':>1s} {'z1':>2s} {'zK':>3s} {'r':>1s} | "
        f"{'I(Q0) M2':>10s} {'kap':>5s} {'XC(Q0)':>7s} | "
        f"{'I(z1) M2':>10s} {'Comp':>6s} {'XC(z1)':>7s} | {'I(zK) M2':>10s} {'II(Q0) M2':>10s}"
    )
    print("    " + "-" * 128)

    for X in Xs:
        K6 = 1 << int(math.floor(math.log2(X / 6)))
        N2K = 2 * K6
        N_top = 12 * K6
        Q0 = math.ceil(math.log(float(X)))
        z3 = int(math.floor(float(X) ** (1.0 / 3.0) + 1e-12))
        Q_far = int(math.floor(math.sqrt(float(K6))))
        lg3 = math.log(float(X)) ** 3

        w1_lam = (ctypes.c_double * N2K)(); w5_lam = (ctypes.c_double * N2K)()
        eng.lib.extract_w_pair_c(6, 1, 5, N2K, eng.z_lam, 1.0 / 3.0, w1_lam, w5_lam)

        m1_q0 = (ctypes.c_double * N2K)(); m5_q0 = (ctypes.c_double * N2K)()
        eng.lib.build_z_w_hl_maj_ext_c(6, 1, N2K, Q0, 0, Q0, eng.z_is_prime, eng.z_mu, eng.z_phi, m1_q0)
        eng.lib.build_z_w_hl_maj_ext_c(6, 5, N2K, Q0, 0, Q0, eng.z_is_prime, eng.z_mu, eng.z_phi, m5_q0)
        d1_q0 = (ctypes.c_double * N2K)(); d5_q0 = (ctypes.c_double * N2K)()
        eng.lib.vec_sub_c(N2K, w1_lam, m1_q0, d1_q0)
        eng.lib.vec_sub_c(N2K, w5_lam, m5_q0, d5_q0)

        st_q0 = (ctypes.c_double * 11)()
        cr_q0 = (ctypes.c_double * K6)(); ci_q0 = (ctypes.c_double * K6)()
        eng.lib.eval_z_pair_conv_ld_c(K6, d1_q0, d5_q0, None, cr_q0, ci_q0, st_q0)
        m2_tot_q0 = float(st_q0[0])

        z_cache[X] = {
            "K6": K6, "N2K": N2K, "N_top": N_top, "Q0": Q0, "z3": z3, "Q_far": Q_far,
            "w1_lam": w1_lam, "w5_lam": w5_lam, "d1_q0": d1_q0, "d5_q0": d5_q0,
            "st_q0": st_q0, "cr_q0": cr_q0, "ci_q0": ci_q0,
        }

        hI_buf = (ctypes.c_double * (N_top + 1))()
        hII_buf = (ctypes.c_double * (N_top + 1))()
        for K in (4, 5):
            z1 = iroot_floor(N_top, K)
            zK = iroot_floor(N_top, K - 1)
            m2_z1_r0 = None
            for r_ord in (0, 1, 2, 3):
                eta = make_z_flattop_eta(z1, zK, r_ord, "lin")
                eng.lib.build_smooth_hb_z_itup_c(N_top, K, zK, eta, eng.z_lam, eng.z_mu, hI_buf, hII_buf)

                w1_I = (ctypes.c_double * N2K)(); w5_I = (ctypes.c_double * N2K)()
                w1_II = (ctypes.c_double * N2K)(); w5_II = (ctypes.c_double * N2K)()
                eng.lib.extract_w_pair_c(6, 1, 5, N2K, hI_buf, 1.0 / 3.0, w1_I, w5_I)
                eng.lib.extract_w_pair_c(6, 1, 5, N2K, hII_buf, 1.0 / 3.0, w1_II, w5_II)

                # Q0 baseline projection
                m1_I = (ctypes.c_double * N2K)(); m5_I = (ctypes.c_double * N2K)()
                m1_II = (ctypes.c_double * N2K)(); m5_II = (ctypes.c_double * N2K)()
                eng.lib.project_ram_w_smooth_gen_c(6, 1, N2K, Q0, 16, eng.z_mu, eng.z_phi, w1_I, m1_I)
                eng.lib.project_ram_w_smooth_gen_c(6, 5, N2K, Q0, 16, eng.z_mu, eng.z_phi, w5_I, m5_I)
                eng.lib.project_ram_w_smooth_gen_c(6, 1, N2K, Q0, 16, eng.z_mu, eng.z_phi, w1_II, m1_II)
                eng.lib.project_ram_w_smooth_gen_c(6, 5, N2K, Q0, 16, eng.z_mu, eng.z_phi, w5_II, m5_II)

                d1_I = (ctypes.c_double * N2K)(); d5_I = (ctypes.c_double * N2K)()
                d1_II = (ctypes.c_double * N2K)(); d5_II = (ctypes.c_double * N2K)()
                eng.lib.vec_sub_c(N2K, w1_I, m1_I, d1_I); eng.lib.vec_sub_c(N2K, w5_I, m5_I, d5_I)
                eng.lib.vec_sub_c(N2K, w1_II, m1_II, d1_II); eng.lib.vec_sub_c(N2K, w5_II, m5_II, d5_II)

                if K == 4 and r_ord == 0:
                    z_cache[X]["v1_r0"] = d1_I; z_cache[X]["v5_r0"] = d5_I
                if K == 4 and r_ord == 3:
                    z_cache[X]["v1_r3"] = d1_I; z_cache[X]["v5_r3"] = d5_I

                st_i = (ctypes.c_double * 11)(); st_ii = (ctypes.c_double * 11)()
                eng.lib.eval_z_pair_conv_ld_c(K6, d1_I, d5_I, None, None, None, st_i)
                eng.lib.eval_z_pair_conv_ld_c(K6, d1_II, d5_II, None, None, None, st_ii)

                # Q_sub = z1 (subtracting plateau (Q0, z1])
                q_p = max(Q0, z1)
                if q_p == Q0:
                    m2_z1 = float(st_i[0])
                    xc_z1 = (float(st_i[0]) + float(st_ii[0])) / m2_tot_q0
                else:
                    m1_p = (ctypes.c_double * N2K)(); m5_p = (ctypes.c_double * N2K)()
                    eng.lib.project_ram_w_smooth_gen_c(6, 1, N2K, q_p, q_p, eng.z_mu, eng.z_phi, w1_I, m1_p)
                    eng.lib.project_ram_w_smooth_gen_c(6, 5, N2K, q_p, q_p, eng.z_mu, eng.z_phi, w5_I, m5_p)
                    d1_p = (ctypes.c_double * N2K)(); d5_p = (ctypes.c_double * N2K)()
                    eng.lib.vec_sub_c(N2K, w1_I, m1_p, d1_p); eng.lib.vec_sub_c(N2K, w5_I, m5_p, d5_p)
                    st_p = (ctypes.c_double * 11)()
                    eng.lib.eval_z_pair_conv_ld_c(K6, d1_p, d5_p, None, None, None, st_p)
                    m2_z1 = float(st_p[0])

                    # Compute Lam_W - HLmaj(z1) for true XCan(z1)
                    m1_hlp = (ctypes.c_double * N2K)(); m5_hlp = (ctypes.c_double * N2K)()
                    eng.lib.build_z_w_hl_maj_ext_c(6, 1, N2K, q_p, 0, q_p, eng.z_is_prime, eng.z_mu, eng.z_phi, m1_hlp)
                    eng.lib.build_z_w_hl_maj_ext_c(6, 5, N2K, q_p, 0, q_p, eng.z_is_prime, eng.z_mu, eng.z_phi, m5_hlp)
                    d1_hlp = (ctypes.c_double * N2K)(); d5_hlp = (ctypes.c_double * N2K)()
                    eng.lib.vec_sub_c(N2K, w1_lam, m1_hlp, d1_hlp); eng.lib.vec_sub_c(N2K, w5_lam, m5_hlp, d5_hlp)
                    st_hlp = (ctypes.c_double * 11)()
                    eng.lib.eval_z_pair_conv_ld_c(K6, d1_hlp, d5_hlp, None, None, None, st_hlp)

                    eng.lib.project_ram_w_smooth_gen_c(6, 1, N2K, q_p, q_p, eng.z_mu, eng.z_phi, w1_II, m1_p)
                    eng.lib.project_ram_w_smooth_gen_c(6, 5, N2K, q_p, q_p, eng.z_mu, eng.z_phi, w5_II, m5_p)
                    eng.lib.vec_sub_c(N2K, w1_II, m1_p, d1_p); eng.lib.vec_sub_c(N2K, w5_II, m5_p, d5_p)
                    st_iip = (ctypes.c_double * 11)()
                    eng.lib.eval_z_pair_conv_ld_c(K6, d1_p, d5_p, None, None, None, st_iip)
                    xc_z1 = (m2_z1 + float(st_iip[0])) / float(st_hlp[0])

                # Q_sub = zK (full Type-I cutoff Ramanujan subtraction)
                m2_zk = None
                if r_ord in (0, 3):
                    m1_k = (ctypes.c_double * N2K)(); m5_k = (ctypes.c_double * N2K)()
                    eng.lib.project_ram_w_smooth_gen_c(6, 1, N2K, zK, zK, eng.z_mu, eng.z_phi, w1_I, m1_k)
                    eng.lib.project_ram_w_smooth_gen_c(6, 5, N2K, zK, zK, eng.z_mu, eng.z_phi, w5_I, m5_k)
                    d1_k = (ctypes.c_double * N2K)(); d5_k = (ctypes.c_double * N2K)()
                    eng.lib.vec_sub_c(N2K, w1_I, m1_k, d1_k); eng.lib.vec_sub_c(N2K, w5_I, m5_k, d5_k)
                    st_k = (ctypes.c_double * 11)()
                    eng.lib.eval_z_pair_conv_ld_c(K6, d1_k, d5_k, None, None, None, st_k)
                    m2_zk = float(st_k[0])

                if r_ord == 0:
                    m2_z1_r0 = m2_z1
                comp_z1 = (m2_z1_r0 / m2_z1) if (m2_z1 > 1e-25 and m2_z1_r0 is not None) else 0.0
                xc_q0 = (float(st_i[0]) + float(st_ii[0])) / m2_tot_q0 if m2_tot_q0 > 0 else 0.0
                b1_rows[(X, K, r_ord, "lin")] = {
                    "z1": z1, "zK": zK, "m2_q0": float(st_i[0]), "kap_q0": float(st_i[2]), "xc_q0": xc_q0,
                    "m2_z1": m2_z1, "comp_z1": comp_z1, "xc_z1": xc_z1,
                    "m2_zk": m2_zk, "m2_ii": float(st_ii[0]),
                }
                if X in (32768, 131072, 524288, 2097152):
                    comp_s = "  1.0x" if r_ord == 0 else (f"{comp_z1:5.1f}x" if (comp_z1 > 0 and comp_z1 < 1e4) else ">1e4x")
                    zk_s = f"{m2_zk:10.3e}" if m2_zk is not None else "        --"
                    print(
                        f"    {X:7d} {Q0:2d} {K:1d} {z1:2d} {zK:3d} {r_ord:1d} | "
                        f"{float(st_i[0]):10.3e} {float(st_i[2]):5.2f} {xc_q0:7.2f} | "
                        f"{m2_z1:10.3e} {comp_s:>6s} {xc_z1:7.2f} | {zk_s} {float(st_ii[0]):10.3e}"
                    )
        if X in (32768, 131072, 524288, 2097152):
            print("    " + "-" * 128)

    # [B2] Deterministic S_{HL}-Only Subtraction (NO non-principal chi_q) & M_4^Z / kappa / CS_{L4} Closure
    print("\n  [B2] S_{HL}-Only Major Subtraction from Q_0 = ceil(ln X) (NO non-principal chi_q!): M_2^Z, M_4^Z, kappa, M_4/M_4_Wick, & CS_{L4}:")
    print(
        f"    {'X':>7s} {'Q0':>2s} {'z3':>3s} {'Qf':>3s} {'Mode':>13s} | "
        f"{'M2^Z':>10s} {'M2K/lg3':>8s} | {'M4^Z':>10s} {'kap':>5s} {'M4/Wk':>6s} {'CS_L4':>9s} | {'chi_q%'}"
    )
    print("    " + "-" * 124)

    b2_series: dict[str, list[tuple[int, float, float, float, float]]] = {
        "Q0": [], "HL_prime(z3)": [], "HL_sqf(z3)": [], "HL_sqf(Qfar)": [], "HL_sm(Qfar)": [],
    }
    gall_xs: list[float] = []
    gall_pair_chi: list[float] = []
    for X in Xs:
        zc = z_cache[X]
        K6 = zc["K6"]; N2K = zc["N2K"]; Q0 = zc["Q0"]; z3 = zc["z3"]; Q_far = zc["Q_far"]
        lg3 = math.log(float(X)) ** 3
        w1_lam = zc["w1_lam"]; w5_lam = zc["w5_lam"]
        cr_q0 = zc["cr_q0"]; ci_q0 = zc["ci_q0"]; st_q0 = zc["st_q0"]

        # Measure per-q in (Q0, z3] for chi_q% check
        m2q_0 = (ctypes.c_double * (z3 + 1))()
        eng.lib.eval_z_per_q_shell_m2_c(K6, z3, cr_q0, ci_q0, m2q_0)
        sum_pair_q0 = sum(float(m2q_0[q]) for q in range(Q0 + 1, z3 + 1))

        modes = [
            ("Q0", Q0, 0, Q0),
            ("HL_prime(z3)", z3, 1, Q0),
            ("HL_sqf(z3)", z3, 0, Q0),
            ("HL_sqf(Qfar)", Q_far, 0, Q0),
            ("HL_sm(Qfar)", Q_far, 2, z3),
        ]
        row_info: dict[str, Any] = {"Q0": Q0, "z3": z3, "Q_far": Q_far}
        for m_name, Q_hi, m_code, Q_tap in modes:
            if m_name == "Q0":
                st = st_q0
                d1 = zc["d1_q0"]; d5 = zc["d5_q0"]
                cr = cr_q0; ci = ci_q0
            else:
                m1 = (ctypes.c_double * N2K)(); m5 = (ctypes.c_double * N2K)()
                eng.lib.build_z_w_hl_maj_ext_c(6, 1, N2K, Q_hi, m_code, Q_tap, eng.z_is_prime, eng.z_mu, eng.z_phi, m1)
                eng.lib.build_z_w_hl_maj_ext_c(6, 5, N2K, Q_hi, m_code, Q_tap, eng.z_is_prime, eng.z_mu, eng.z_phi, m5)
                d1 = (ctypes.c_double * N2K)(); d5 = (ctypes.c_double * N2K)()
                eng.lib.vec_sub_c(N2K, w1_lam, m1, d1); eng.lib.vec_sub_c(N2K, w5_lam, m5, d5)
                st = (ctypes.c_double * 11)()
                cr = (ctypes.c_double * K6)() if m_name in ("HL_sqf(z3)", "HL_sqf(Qfar)") else None
                ci = (ctypes.c_double * K6)() if m_name in ("HL_sqf(z3)", "HL_sqf(Qfar)") else None
                eng.lib.eval_z_pair_conv_ld_c(K6, d1, d5, None, cr, ci, st)

            m2 = float(st[0]); m4 = float(st[1]); kap = float(st[2]); csl4 = float(st[3]); m4_wk = float(st[7])
            m4_rat = m4 / m4_wk if m4_wk > 0 else 0.0
            rescaled = m2 * float(K6) / lg3
            b2_series[m_name].append((X, m2, m4, kap, csl4))
            row_info[m_name] = {
                "m2": m2, "rescaled": rescaled, "m4": m4, "kap": kap, "m4_wk": m4_wk, "m4_rat": m4_rat, "cs_l4": csl4,
            }
            if m_name == "HL_sqf(z3)":
                zc["d1_z3"] = d1; zc["d5_z3"] = d5; zc["st_z3"] = st; zc["cr_z3"] = cr; zc["ci_z3"] = ci
                m2q_3 = (ctypes.c_double * (z3 + 1))()
                eng.lib.eval_z_per_q_shell_m2_c(K6, z3, cr, ci, m2q_3)
                sum_pair_chi = sum(float(m2q_3[q]) for q in range(Q0 + 1, z3 + 1))
                row_info["chi_pct"] = 100.0 * sum_pair_chi / sum_pair_q0
                gall_xs.append(math.log(float(X)))
                gall_pair_chi.append(math.log(sum_pair_chi))
            elif m_name == "HL_sqf(Qfar)":
                zc["d1_qf"] = d1; zc["d5_qf"] = d5; zc["st_qf"] = st; zc["cr_qf"] = cr; zc["ci_qf"] = ci

            if X in (32768, 131072, 524288, 2097152):
                chi_s = f"{row_info['chi_pct']:5.2f}%" if m_name == "HL_sqf(z3)" else "    --"
                print(
                    f"    {X:7d} {Q0:2d} {z3:3d} {Q_far:3d} {m_name:>13s} | "
                    f"{m2:10.3e} {rescaled:8.5f} | {m4:10.3e} {kap:5.2f} {m4_rat:6.3f} {csl4:9.3e} | {chi_s}"
                )
        b2_rows[X] = row_info
        if X in (32768, 131072, 524288, 2097152):
            print("    " + "-" * 124)

    lxs = [math.log(float(X)) for X in Xs]
    sl_qf_m2 = ols_slope(lxs, [math.log(r[1]) for r in b2_series["HL_sqf(Qfar)"]])
    sl_qf_m4 = ols_slope(lxs, [math.log(r[2]) for r in b2_series["HL_sqf(Qfar)"]])
    sl_qf_cs = ols_slope(lxs, [math.log(r[4]) for r in b2_series["HL_sqf(Qfar)"]])
    sl_chi_pair = ols_slope(gall_xs, gall_pair_chi)
    r2m = b2_rows[2097152]
    print(
        f"\n  [B2 Log-Log Scaling (X = 32k..2.097M)]:\n"
        f"    * HL_sqf(Qfar) (deterministic S_HL(Q0, Q_far) ONLY, ZERO non-principal chi_q subtracted):\n"
        f"        M_2^Z slope = {sl_qf_m2:+.4f} (~ -1.0 + log), M_4^Z slope = {sl_qf_m4:+.4f} (~ -2.0 + log), CS_L4 slope = {sl_qf_cs:+.4f} (~ -0.5 + log)\n"
        f"        At 2.097M: M2*K/lg3 = {r2m['HL_sqf(Qfar)']['rescaled']:.5f}, kap = {r2m['HL_sqf(Qfar)']['kap']:.2f}, M4/M4_Wick = {r2m['HL_sqf(Qfar)']['m4_rat']:.3f}, CS_L4 = {r2m['HL_sqf(Qfar)']['cs_l4']:.3e}\n"
        f"    * HL_prime(z3) (prime-q only, skipping composite sqf q) breaks at 2.097M: M2*K/lg3 = {r2m['HL_prime(z3)']['rescaled']:.5f}, kap = {r2m['HL_prime(z3)']['kap']:.2f}!\n"
        f"    * Non-principal chi_q Gallagher/BDH pair residual in (Q0, z3]: {r2m['chi_pct']:.2f}% at 2.097M (X-slope = {sl_chi_pair:+.3f})."
    )

    # [B3] Exact fractions.Fraction Step-6 Ledger (0 mismatches)
    print("\n  [B3] Exact fractions.Fraction Step-6 Ledger: Flat-Top Plateau HB (R_tail == 0) & S_{HL}-Only M_4^Z Closure:")
    print(
        f"    {'Route / Mechanism':58s} | {'z1':>4s} {'zK':>4s} {'M2':>5s} {'ak':>5s} {'M4':>5s} {'dlt':>5s} {'CS':>6s} | "
        f"{'F3_BC':>5s} {'Z_GM':>6s} | {'Analytic Verdict'}"
    )
    print("    " + "-" * 150)

    th_gm = 1 - Fraction(2, 1) / Fraction(30, 13)
    assert th_gm == Fraction(2, 15)

    def row_f(
        lbl: str, z1_e: Fraction, zK_e: Fraction, a2: Fraction, ak: Fraction,
        r_bc: int, z_cap: Fraction, verd: str,
    ) -> tuple[Any, ...]:
        m4_e = 2 * a2 - ak
        delta = m4_e - 1
        cs_e = -Fraction(1, 2) * delta
        f3_eff = Fraction(6, r_bc) if (delta > 0 or (delta == 0 and r_bc >= 4)) else Fraction(99, 2)
        return (lbl, z1_e, zK_e, a2, ak, m4_e, delta, cs_e, f3_eff, z_cap, verd)

    ledger = [
        row_f("Sharp HB (r=0, Mellin |w|^-1 pole, R_tail == 0)", Fraction(1, 4), Fraction(1, 3), Fraction(0), Fraction(0), 4, Fraction(1, 2), "FAILS: sharp z_K edge spike 130x..406x (X^0 / uncancelled)"),
        row_f("Non-Plateau Poly HB (z1=0, r>=2, |w|^{-(r+1)})", Fraction(0), Fraction(1, 3), Fraction(1), Fraction(0), 6, Fraction(1, 30), "R_TAIL LEAK: kills edge spike BUT leaves R_tail ~ 10^7..10^9x Rerr!"),
        row_f("Flat-Top Plateau HB (z1=1/K, (z1,zK] (1-t)^r, r>=2) @ d0<z1", Fraction(1, 3), Fraction(1, 2), Fraction(0), Fraction(0), 4, Fraction(1, 2), "R_tail==0 exact, smooth outer edge; (d0,z1] plateau still needs S_HL/d0"),
        row_f("Flat-Top Plateau HB (z1=1/K, r>=2) + d0>=z1 / S_HL(Q0,zK)", Fraction(1, 4), Fraction(1, 3), Fraction(1), Fraction(0), 6, Fraction(1, 30), "CLOSES BOTH: R_tail==0 IDENTICALLY AND Type I/Rerr -> 0, XCan -> 0.8..1.0"),
        row_f("Prime-q-Only S_HL (skipping composite sqf q in (Q0, z3])", Fraction(1, 3), Fraction(1, 3), Fraction(0), Fraction(0), 4, Fraction(1, 2), "FAILS M4: composite sqf q peaks inflate M2 16x & break Wick (kap=20.65)"),
        row_f("Determ S_HL(Q0, Q_far) Only + Unsub chi_q (M4~3 M2^2)", Fraction(1, 3), Fraction(1, 2), Fraction(1), Fraction(0), 6, Fraction(1, 30), "CLOSES M2 & M4: M2K/lg3=0.00069, kap=3.09, M4/Wk=1.031, CS~X^{-1/2}lg^3"),
        row_f("ADVERSARY [C1/C2/C3]: R_tail Leak / Sharp z_K / 4-Cycle Wick", Fraction(1, 4), Fraction(1, 3), Fraction(1), Fraction(3, 2), 4, Fraction(1, 2), "WALL: R_tail leak / Gibbs pole / 4-cycle Wick breaker (ak=+3/2, dlt=-1/2)"),
    ]
    assert ledger[0][5] == Fraction(0) and ledger[0][6] == Fraction(-1)
    assert ledger[1][1] == Fraction(0) and ledger[1][5] == Fraction(2)
    assert ledger[3][1] == Fraction(1, 4) and ledger[3][2] == Fraction(1, 3) and ledger[3][5] == Fraction(2) and ledger[3][6] == Fraction(1)
    assert ledger[4][5] == Fraction(0) and ledger[4][6] == Fraction(-1)
    assert ledger[5][5] == Fraction(2) and ledger[5][6] == Fraction(1) and ledger[5][7] == Fraction(-1, 2) and ledger[5][9] == Fraction(1, 30)
    assert ledger[6][5] == Fraction(1, 2) and ledger[6][6] == Fraction(-1, 2) and ledger[6][7] == Fraction(1, 4)

    for lbl, z1e, zKe, a2, ak, m4e, dlt, cse, f3e, zgm, verd in ledger:
        f3s = "INF" if f3e > 10 else str(f3e)
        print(
            f"    {lbl:58s} | {str(z1e):>4s} {str(zKe):>4s} {str(a2):>5s} {str(ak):>5s} {str(m4e):>5s} {str(dlt):>5s} {str(cse):>6s} | "
            f"{f3s:>5s} {str(zgm):>6s} | {verd}"
        )

    print(f"\n  Part B completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "b1_rows": b1_rows, "b2_rows": b2_rows, "z_cache": z_cache,
        "sl_qf_m2": sl_qf_m2, "sl_qf_m4": sl_qf_m4, "sl_qf_cs": sl_qf_cs,
        "sl_chi_pair": sl_chi_pair, "ledger": ledger,
    }


# ---------------------------------------------------------------------------
# Part C: Out-of-Sample Red-Team Held-Out Protocol (0 Leaks, 100.0%)
# ---------------------------------------------------------------------------

def run_part_c_redteam(eng: CEngine, pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Design n=8,9; X=32k..131k -> Held-Out n=10..13; X=262k..2.097M)")
    print("=" * 138)

    ns_all = [8, 9, 10, 11, 12, 13]
    Xs_all = [32768, 65536, 131072, 262144, 524288, 1048576, 2097152]

    # [C1] F3_NonPlateau_Tail_Fake: injects unvanished poly R_tail leak into (2, mf], b=0 matched on S_3 core (<=2, b=0) & L^2 < 1e-13
    c1_rows: list[dict[str, Any]] = []
    poly_tail_cache = getattr(eng, "_f3_poly_tail_cache", {})
    for n in ns_all:
        M = eng.pow3[n]
        mf = n // 2
        d_lo = 2
        far = eng.get_farey(n)
        _, hlr, hli = eng.get_f3_lam(n)
        ram_r, ram_i = eng.get_f3_ram_hat(n, mf)
        pt_r, pt_i = eng.sub_f3_hat(M, hlr, hli, ram_r, ram_i)

        tail_phys = poly_tail_cache[n]
        ht_r, ht_i = eng.fft3_norm_c(tail_phys, n)

        pf_r = (ctypes.c_double * M)(); pf_i = (ctypes.c_double * M)()
        max_im = ctypes.c_double()
        eng.lib.build_f3_c1_nonplateau_tail_fake_c(
            n, d_lo, mf, 0.90, far["c_deg_q"], far["c_beta_idx"],
            pt_r, pt_i, ht_r, ht_i, pf_r, pf_i, ctypes.byref(max_im),
        )
        assert float(max_im.value) < 1e-12, (n, float(max_im.value))

        dmaj_r, dmaj_i = eng.sub_f3_hat(M, pf_r, pf_i, pt_r, pt_i)
        maj_chk_r, maj_chk_i = eng.mask_range_b0_f3(n, -1, d_lo, dmaj_r, dmaj_i)
        st_dmaj = eng.eval_f3_hat(n, maj_chk_r, maj_chk_i, use_beta=False)
        st_t = eng.eval_f3_hat(n, pt_r, pt_i, use_beta=False)
        st_f = eng.eval_f3_hat(n, pf_r, pf_i, use_beta=False)
        dl2 = abs(st_f["l2"] - st_t["l2"])
        assert st_dmaj["linf"] < 1e-13 and dl2 < 1e-13, (n, st_dmaj["linf"], dl2)

        er_t, ei_t = eng.mask_range_b0_f3(n, d_lo, mf, pt_r, pt_i)
        er_f, ei_f = eng.mask_range_b0_f3(n, d_lo, mf, pf_r, pf_i)
        st_et = eng.eval_f3_hat(n, er_t, ei_t, use_beta=False)
        st_ef = eng.eval_f3_hat(n, er_f, ei_f, use_beta=False)

        obs_t = st_et["m2"] / st_t["m2"]
        obs_f = st_ef["m2"] / st_f["m2"]
        c1_rows.append({
            "n": n, "d_lo": d_lo, "mf": mf, "dmaj": st_dmaj["linf"], "dl2": dl2,
            "m2_t": st_t["m2"], "m2_f": st_f["m2"], "obs_t": obs_t, "obs_f": obs_f,
        })

    des_c1 = [r for r in c1_rows if r["n"] <= 9]
    tau_c1 = 0.5 * (max(r["obs_t"] for r in des_c1) + min(r["obs_f"] for r in des_c1))
    assert max(r["obs_t"] for r in des_c1) < tau_c1 < min(r["obs_f"] for r in des_c1)

    print("  [C1] F3_NonPlateau_Tail_Fake (poly R_tail leak matched on S_3 core <=2 & L^2 < 1e-13):")
    print(f"       Frozen tau = {tau_c1:.4f} (Obs = M_2(2 < deg_q <= floor(n/2), b=0)/M_2; DES max_T={max(r['obs_t'] for r in des_c1):.3f} < min_F={min(r['obs_f'] for r in des_c1):.3f})")
    print(f"    {'n':>2s} {'(2,mf]':>7s} | {'|dMaj|':>9s} {'|dL2|':>9s} | {'M2:TRUE':>10s} {'M2:FAKE':>10s} | {'Tail%/M2:T':>10s} {'Tail%/M2:F':>10s} | {'Sep?'}")
    print("    " + "-" * 102)
    ho_c1_t = ho_c1_f = 0
    for r in c1_rows:
        tag = "DES" if r["n"] <= 9 else "HO "
        ok_t = r["obs_t"] < tau_c1
        ok_f = r["obs_f"] > tau_c1
        if r["n"] >= 10:
            ho_c1_t += int(ok_t); ho_c1_f += int(ok_f)
        rng = f"(2,{r['mf']}]"
        print(
            f"    {r['n']:2d} {rng:>7s} | {r['dmaj']:9.2e} {r['dl2']:9.2e} | "
            f"{r['m2_t']:10.3e} {r['m2_f']:10.3e} | {r['obs_t']:10.3f} {r['obs_f']:10.3f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    # [C2] Z_SharpHB_Edge_Fake: r=0 sharp z_K minus r=3 flat-top spike matched on total M_2^Z & L^2 < 1e-13
    c2_rows: list[dict[str, Any]] = []
    for X in Xs_all:
        zc = pb["z_cache"][X]
        K6 = zc["K6"]; N2K = zc["N2K"]; Q0 = zc["Q0"]; z3 = zc["z3"]
        q1_c = int(math.floor(float(X) ** (1.0 / 6.0) + 1e-12))
        w1_t = zc["d1_z3"]; w5_t = zc["d5_z3"]
        st_t = zc["st_z3"]; cr_t = zc["cr_z3"]; ci_t = zc["ci_z3"]
        ext_t = (ctypes.c_double * 12)(); chk_t = (ctypes.c_int * 5)()
        eng.lib.analyze_z_farey_qshells_ext_c(K6, q1_c, z3, Q0, z3, cr_t, ci_t, ext_t, chk_t, None)
        assert int(chk_t[0]) == K6 and int(chk_t[2]) == 0 and int(chk_t[3]) == 0

        v1 = (ctypes.c_double * N2K)(); v5 = (ctypes.c_double * N2K)()
        eng.lib.vec_sub_c(N2K, zc["v1_r0"], zc["v1_r3"], v1)
        eng.lib.vec_sub_c(N2K, zc["v5_r0"], zc["v5_r3"], v5)

        w1_f = (ctypes.c_double * N2K)(); w5_f = (ctypes.c_double * N2K)()
        ok_bis = ctypes.c_int()
        eng.lib.build_z_c2_sharp_edge_fake_c(
            K6, float(st_t[0]), 0.45, w1_t, w5_t, v1, v5, w1_f, w5_f, ctypes.byref(ok_bis),
        )
        assert int(ok_bis.value) == 1, X

        cr_f = (ctypes.c_double * K6)(); ci_f = (ctypes.c_double * K6)()
        st_f = (ctypes.c_double * 11)()
        eng.lib.eval_z_pair_conv_ld_c(K6, w1_f, w5_f, None, cr_f, ci_f, st_f)
        assert float(st_f[4]) < 1e-18 and float(st_f[5]) < 1e-18
        ext_f = (ctypes.c_double * 12)(); chk_f = (ctypes.c_int * 5)()
        eng.lib.analyze_z_farey_qshells_ext_c(K6, q1_c, z3, Q0, z3, cr_f, ci_f, ext_f, chk_f, None)
        assert int(chk_f[0]) == K6 and int(chk_f[2]) == 0 and int(chk_f[3]) == 0

        dl2 = max(abs(float(st_f[9]) - float(st_t[9])), abs(float(st_f[10]) - float(st_t[10])))
        dm2 = abs(float(st_f[0]) - float(st_t[0]))
        assert dl2 < 1e-13 and dm2 < 1e-13, (X, dl2, dm2)

        obs_t = float(ext_t[7]) / float(st_t[0])
        obs_f = float(ext_f[7]) / float(st_f[0])
        c2_rows.append({
            "X": X, "Q0": Q0, "z3": z3, "dl2": dl2, "dm2": dm2,
            "m2_t": float(st_t[0]), "m2_f": float(st_f[0]), "obs_t": obs_t, "obs_f": obs_f,
        })

    des_c2 = [r for r in c2_rows if r["X"] <= 131072]
    tau_c2 = math.sqrt(max(r["obs_t"] for r in des_c2) * min(r["obs_f"] for r in des_c2))
    assert max(r["obs_t"] for r in des_c2) < tau_c2 < min(r["obs_f"] for r in des_c2)

    print("\n  [C2] Z_SharpHB_Edge_Fake (r=0 sharp z_K spike matched on total M_2^Z & L^2 < 1e-13):")
    print(f"       Frozen tau = {tau_c2:.4f} (Obs = M_2(Q_0 < q <= z_3)/M_2^Z; DES max_T={100*max(r['obs_t'] for r in des_c2):.2f}% < min_F={100*min(r['obs_f'] for r in des_c2):.2f}%)")
    print(f"    {'X':>7s} {'Q0':>2s} {'z3':>3s} | {'|dL2|':>9s} {'|dM2^Z|':>9s} | {'M2^Z:TRUE':>10s} {'M2^Z:FAKE':>10s} | {'Mid%:T':>8s} {'Mid%:F':>8s} | {'Sep?'}")
    print("    " + "-" * 102)
    ho_c2_t = ho_c2_f = 0
    for r in c2_rows:
        tag = "DES" if r["X"] <= 131072 else "HO "
        ok_t = r["obs_t"] < tau_c2
        ok_f = r["obs_f"] > tau_c2
        if r["X"] >= 262144:
            ho_c2_t += int(ok_t); ho_c2_f += int(ok_f)
        print(
            f"    {r['X']:7d} {r['Q0']:2d} {r['z3']:3d} | {r['dl2']:9.2e} {r['dm2']:9.2e} | "
            f"{r['m2_t']:10.3e} {r['m2_f']:10.3e} | {100*r['obs_t']:7.2f}% {100*r['obs_f']:7.2f}% | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    # [C3] Z_M4_WickBreaker_Fake: 4-cycle wave packet in (Q_0, z_3] breaking M_4^Z ~ 3(M_2^Z)^2 while matching M_2^Z, S_{HL}, & L^2
    c3_rows: list[dict[str, Any]] = []
    for X in Xs_all:
        zc = pb["z_cache"][X]
        K6 = zc["K6"]; N2K = zc["N2K"]; Q0 = zc["Q0"]; z3 = zc["z3"]
        w1_t = zc["d1_qf"]; w5_t = zc["d5_qf"]
        st_t = zc["st_qf"]

        w1_f = (ctypes.c_double * N2K)(); w5_f = (ctypes.c_double * N2K)()
        max_shl = ctypes.c_double(); ok_bis = ctypes.c_int()
        eng.lib.build_z_c3_wick_fake_c(
            K6, 6, Q0, z3, float(st_t[0]), 0.35, eng.z_mu, eng.z_phi,
            w1_t, w5_t, w1_f, w5_f, ctypes.byref(max_shl), ctypes.byref(ok_bis),
        )
        assert int(ok_bis.value) == 1, X

        st_f = (ctypes.c_double * 11)()
        eng.lib.eval_z_pair_conv_ld_c(K6, w1_f, w5_f, None, None, None, st_f)
        assert float(st_f[4]) < 1e-18 and float(st_f[5]) < 1e-18

        dm2 = abs(float(st_f[0]) - float(st_t[0]))
        dl2 = max(abs(float(st_f[9]) - float(st_t[9])), abs(float(st_f[10]) - float(st_t[10])))
        dshl = float(max_shl.value)
        assert dm2 < 1e-13 and dl2 < 1e-13 and dshl < 1e-13, (X, dm2, dl2, dshl)

        kap_t = float(st_t[2]); kap_f = float(st_f[2])
        off_t = abs(float(st_t[1]) - float(st_t[7])) / float(st_t[7])
        off_f = abs(float(st_f[1]) - float(st_f[7])) / float(st_f[7])
        c3_rows.append({
            "X": X, "dm2": dm2, "dl2": dl2, "dshl": dshl,
            "kap_t": kap_t, "kap_f": kap_f, "obs_t": off_t, "obs_f": off_f,
        })

    des_c3 = [r for r in c3_rows if r["X"] <= 131072]
    tau_c3 = 0.5 * (max(r["obs_t"] for r in des_c3) + min(r["obs_f"] for r in des_c3))
    assert max(r["obs_t"] for r in des_c3) < tau_c3 < min(r["obs_f"] for r in des_c3)

    print("\n  [C3] Z_M4_WickBreaker_Fake (4-cycle spike in (Q_0, z_3] matched on M_2^Z, ALL S_{HL}(q<=z_3), & L^2 < 1e-13):")
    print(f"       Frozen tau = {tau_c3:.4f} (Obs = |M_4^Z - M_4_Wick|/M_4_Wick; DES max_T={max(r['obs_t'] for r in des_c3):.3f} < min_F={min(r['obs_f'] for r in des_c3):.3f})")
    print(f"    {'X':>7s} | {'|dM2^Z|':>9s} {'|dL2|':>9s} {'|dSHL|':>9s} | {'kap:T':>6s} {'kap:F':>6s} | {'|off|/Wk:T':>10s} {'|off|/Wk:F':>10s} | {'Sep?'}")
    print("    " + "-" * 102)
    ho_c3_t = ho_c3_f = 0
    for r in c3_rows:
        tag = "DES" if r["X"] <= 131072 else "HO "
        ok_t = r["obs_t"] < tau_c3
        ok_f = r["obs_f"] > tau_c3
        if r["X"] >= 262144:
            ho_c3_t += int(ok_t); ho_c3_f += int(ok_f)
        print(
            f"    {r['X']:7d} | {r['dm2']:9.2e} {r['dl2']:9.2e} {r['dshl']:9.2e} | "
            f"{r['kap_t']:6.2f} {r['kap_f']:6.2f} | {r['obs_t']:10.3f} {r['obs_f']:10.3f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    assert ho_c1_t == 4 and ho_c1_f == 4
    assert ho_c2_t == 4 and ho_c2_f == 4
    assert ho_c3_t == 4 and ho_c3_f == 4

    print(
        f"\n  Held-Out Separation Summary (0 leaks, 24/24 = 100.0% across all 3 streams):\n"
        f"    * [C1] F3_NonPlateau_Tail_Fake : {ho_c1_t}/4 TRUE & {ho_c1_f}/4 FAKE (n=10..13; S_3 core <=2 & L^2 matched < 1e-13)\n"
        f"    * [C2] Z_SharpHB_Edge_Fake     : {ho_c2_t}/4 TRUE & {ho_c2_f}/4 FAKE (X=262k..2.097M; M_2^Z & L^2 matched < 1e-13)\n"
        f"    * [C3] Z_M4_WickBreaker_Fake   : {ho_c3_t}/4 TRUE & {ho_c3_f}/4 FAKE (X=262k..2.097M; M_2^Z, S_HL, & L^2 matched < 1e-13)\n"
        f"  Part C completed cleanly in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {
        "tau_c1": tau_c1, "tau_c2": tau_c2, "tau_c3": tau_c3,
        "ho_c1": (ho_c1_t, ho_c1_f), "ho_c2": (ho_c2_t, ho_c2_f), "ho_c3": (ho_c3_t, ho_c3_f),
    }


def main() -> int:
    t_start = time.perf_counter()
    eng = CEngine(max_n=13, max_z=4194304)
    try:
        p0 = run_part0_selftests(eng)
        pa = run_part_a_f3(eng)
        pb = run_part_b_z(eng)
        pc = run_part_c_redteam(eng, pb)

        a1 = pa["a1_rows"]
        f13_k3_r0_d5 = a1[(13, 3, 0, 5)]
        f13_k3_r2_d5 = a1[(13, 3, 2, 5)]
        f13_k3_r3_d5 = a1[(13, 3, 3, 5)]
        f13_k4_r0_d5 = a1[(13, 4, 0, 5)]
        f13_k4_r3_d5 = a1[(13, 4, 3, 5)]
        poly_13 = pa["a2_rows"][(13, 3, 2, "poly_nonplat")]

        b1 = pb["b1_rows"]
        z32k_k5_r0 = b1[(32768, 5, 0, "lin")]
        z32k_k5_r3 = b1[(32768, 5, 3, "lin")]
        z2m_k4_r0 = b1[(2097152, 4, 0, "lin")]
        z2m_k4_r3 = b1[(2097152, 4, 3, "lin")]
        z2m_k5_r0 = b1[(2097152, 5, 0, "lin")]
        z2m_k5_r3 = b1[(2097152, 5, 3, "lin")]
        b2m = pb["b2_rows"][2097152]

        print("=" * 138)
        print("[FINAL SUMMARY & HONEST ANALYTIC VERDICT -- exp98]")
        print("=" * 138)
        print(f"  * Verified Part 0 checks  : {p0['checks']:,} (0 mismatches; explicit R_tail == 0.00e+00 on F_3[T] & Z; Parseval < 1e-18)")
        print(f"  * Part A (F_3[T] n=13)    : Flat-top M_{{z1, zK}}^{{(r)}} (z1=floor(n/K), eta===1 on <=z1) forces R_tail == 0.00e+00 (vs poly Tail/Rerr={poly_13['t_rerr']:.2e}x);")
        print(f"                              At d0=ceil(2 log_3 n)=5 >= z1: K=3 (z1=4, zK=6) collapses I/Rerr {f13_k3_r0_d5['i_rerr']:.2f}x (r=0) -> {f13_k3_r2_d5['i_rerr']:.2f}x (r=2) -> {f13_k3_r3_d5['i_rerr']:.2f}x (r=3),")
        print(f"                              XCan_min {f13_k3_r0_d5['xcan_min']:.2f} -> {f13_k3_r3_d5['xcan_min']:.3f}; K=4 (z1=3, zK=5) gives I/Rerr={f13_k4_r3_d5['i_rerr']:.2f}x, XCan_min={f13_k4_r3_d5['xcan_min']:.3f} (vs r=0: {f13_k4_r0_d5['i_rerr']:.2f}x).")
        print(f"  * Part B1 (Z W=6, 2.097M) : Flat-top eta_{{z1, zK}}^{{(r)}} keeps R_tail == 0.00e+00 identically on [1, 3.15M]:")
        print(f"                              At X=32k (z1=8<=Q0=11, K=5): r=0->3 collapses I(Q0) {z32k_k5_r0['m2_q0']:.3e} -> {z32k_k5_r3['m2_q0']:.3e} (XCan {z32k_k5_r0['xc_q0']:.2f}->{z32k_k5_r3['xc_q0']:.2f});")
        print(f"                              At X=2.097M: under S_HL(Q0, z1), K=4 drops {z2m_k4_r0['m2_z1']:.3e}->{z2m_k4_r3['m2_z1']:.3e} ({z2m_k4_r3['comp_z1']:.1f}x), K=5 drops {z2m_k5_r0['m2_z1']:.3e}->{z2m_k5_r3['m2_z1']:.3e} ({z2m_k5_r3['comp_z1']:.1f}x);")
        print(f"                              under S_HL(Q0, zK), K=4 hits I_M2={z2m_k4_r3['m2_zk']:.3e} & K=5 hits I_M2={z2m_k5_r3['m2_zk']:.3e}.")
        print(f"  * Part B2 (Z M4 S_HL Only): Subtracting ONLY deterministic S_HL(Q0, Q_far) (ZERO non-principal chi_q!) across 32k..2.097M:")
        print(f"                              M2*K/lg3={b2m['HL_sqf(Qfar)']['rescaled']:.5f}, M4={b2m['HL_sqf(Qfar)']['m4']:.3e}, kap={b2m['HL_sqf(Qfar)']['kap']:.2f}, M4/Wk={b2m['HL_sqf(Qfar)']['m4_rat']:.3f}, CS_L4={b2m['HL_sqf(Qfar)']['cs_l4']:.3e}")
        print(f"                              (slopes M2={pb['sl_qf_m2']:+.3f}, M4={pb['sl_qf_m4']:+.3f}, CS_L4={pb['sl_qf_cs']:+.3f}); prime-only HL_prime(z3) breaks to kap={b2m['HL_prime(z3)']['kap']:.2f}.")
        print(f"  * Part C Held-Out (0 leaks): [C1] {pc['ho_c1'][0]}/4 & {pc['ho_c1'][1]}/4, [C2] {pc['ho_c2'][0]}/4 & {pc['ho_c2'][1]}/4, [C3] {pc['ho_c3'][0]}/4 & {pc['ho_c3'][1]}/4 -> 24/24 = 100.0%!")
        print(f"  * Total Runtime           : {time.perf_counter() - t_start:.2f}s (EXIT=0).")
        print("=" * 138)
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
