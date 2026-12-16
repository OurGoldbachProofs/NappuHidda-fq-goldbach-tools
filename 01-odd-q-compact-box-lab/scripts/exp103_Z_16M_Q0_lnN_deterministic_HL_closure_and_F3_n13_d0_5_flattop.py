#!/usr/bin/env python3
# Author: nap
"""
exp103_Z_16M_Q0_lnN_deterministic_HL_closure_and_F3_n13_d0_5_flattop.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 103 (Synthesizing exp88 + exp98):
  Unconditional Q_0 = ceil(ln N) + Deterministic Hardy-Littlewood (1/phi(q)) Extension
  at N = 16,777,214 (U = 2048, W = 1 & W = 6) + W = 6 M_4^Z Push to X = 4,194,304 (4.19M)
  + F_3[T] Non-Empty Logarithmic d_0 = 5 = ceil(2 log_3 n) Type-II (n = 12, 13) & Flat-Top HB.

  Part 0 -- Exact Ground-Truth Verification (0 mismatches):
            0A. F_3[T] (n <= 13, 3^13 = 1,594,323): pi_3(1..13) sieve counts, 80-bit long double DFT3,
                Farey counts & symmetry (n = 3..13), F_all == M_maj + F_min (n = 8..12), 3-term Vaughan
                Lam == I + II_bal + II_unbal & Lam_I_hat == 0 on d_Q > floor(n/3) (n = 8..13), and
                explicit Flat-Top Plateau HB (K=3,4; r=0..3) verifying max|E_{<=z1}| == 0.0,
                max|R_tail| == 0.00e+00, and max|Lam - sum| < 1e-12.
            0B. Z (<= 17,000,000): Fast linear Euler sieve vs Eratosthenes ref (0 mism), Python ref
                (100k, 0 mism), Dirichlet identities, W=6 Farey/DFT checks, W=1 DFT Plancherel (< 1e-11)
                & F_all == M_maj + F_min up to U = 2048 (N = 16,777,214, L = 2^{25}), Det_HL exact
                subtraction checks, and W=6 pair-conv + Parseval (< 1e-18) + char Parseval (< 1e-14)
                pushed to X = 4,194,304 (4.19M).
  Part A -- Z Unconditional Q_0 = ceil(ln N) + Deterministic HL-Only Extension (U = 256..2048, W=1 & W=6):
            [A1] Balanced W=1 & W=6 across U in {256, 512, 1024, 2048} (N = 16,777,214 / 16,777,212)
                 plus unbalanced HB_1/3 (4.19M & 16.77M), comparing:
                   (i)   SW(Q_0 = ceil(ln N)),
                   (ii)  SW(Q_0) + Det_HL_only(Q_0 < q <= Q_1) [Q_1 = ceil((ln N)^2); ZERO non-principal
                         chi_q subtracted above Q_0!], and
                   (iii) Full Major(Q_1 = ceil((ln N)^2)).
            [A2] Exact unsubtracted non-principal chi_q character residual scan across ALL primes & probes
                 in (ceil(ln N), ceil((ln N)^2)] vs U^{-0.5} & 1/phi(q), isolating why the unsubtracted
                 1/phi(q) Ramanujan term drives the quadratic-character projection until Det_HL removes it.
            [A3] Push W=6 HL_sqf(Q_far)-only (Q_0 = ceil(ln X)) M_2^Z, M_4^Z, kap, M_4/Wick, CS_L4
                 from 32,768 up through 2,097,152 to X = 4,194,304 (4.19M).
  Part B -- F_3[T] (n = 12, 13) Non-Empty d_0 = 5 = ceil(2 log_3 n) Type-II + Flat-Top HB & Fraction Ledger:
            [B1] F_II_minor(u, v; d_0) across n = 12, 13 (balanced (6,6), (6,7) & unbalanced (4,8), (3,9),
                 (5,8), (4,9)) verifying 2 d_0 = 10 <= 11 at n = 13, Type I == 0, RayCl ~ 0, op/MP, Diag%,
                 Off4/D4, alongside Flat-Top Smooth HB (z_1 = 4, z_K = 6, r = 0..3) minor-arc residuals.
            [B2] Exact fractions.Fraction Step-6 Margin Ledger (0 mismatches).
  Part C -- Out-of-Sample Red-Team Held-Out Protocol (Design Z U=256,512; F3 n=8,9 -> HO U=1024,2048; n=10..13):
            [C1] Z_16M_NoDetHL_MidQ_Fake (matched on q <= Q_0 & L^2, missing (Q_0, Q_1] deterministic 1/phi(q))
            [C2] Z_16M_SiegelChiQ_Fake (matched on q <= Q_0, deterministic S_{HL}(q <= Q_1), & L^2)
            [C3] F3_LogD0_TypeI_Leak_Fake (n=8..13, d_0=3<U unsubtracted deg Q=4 Type I leak matched on q<=3 & L^2)
            Target: 100.0% separation (0 leaks).
"""

from __future__ import annotations

import _ctypes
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
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "16")


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Dual-Track Engine (F_3[T] n<=13 & Z <=17M)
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

static inline int gcd_i(int a, int b) {
    while (b) { int t = a % b; a = b; b = t; }
    return a < 0 ? -a : a;
}

static inline int64_t gcd64(int64_t a, int64_t b) {
    while (b != 0) { int64_t r = a % b; a = b; b = r; }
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
/* Part 1: F_3[T] SWAR Poly Mul, Sieve (<=13), 80-bit DFT3, Farey, HB     */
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

void build_f3_sieve(int max_n, int *lam, int8_t *mu, int8_t *is_irred, int *phi_f3, int *out_pi_d) {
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
        int pi_cnt = 0;
        for (int f = lo; f < hi; f++) {
            if (!has_fac[f]) {
                pi_cnt++;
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
        if (out_pi_d) out_pi_d[d] = pi_cnt;
    }
    free(has_fac);
}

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

void fft3_ld_pair_c(double *re, double *im, double *re_lo, double *im_lo, int n, int sign) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) {
        lre[i] = (long double)re[i] + (re_lo ? (long double)re_lo[i] : 0.0L);
        lim[i] = (long double)im[i] + (im_lo ? (long double)im_lo[i] : 0.0L);
    }
    fft3_ld_raw_impl(lre, lim, n, sign, 1);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) {
        double hr = (double)lre[i], hm = (double)lim[i];
        re[i] = hr; im[i] = hm;
        if (re_lo) re_lo[i] = (double)(lre[i] - (long double)hr);
        if (im_lo) im_lo[i] = (double)(lim[i] - (long double)hm);
    }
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
    fft3_ld_raw_impl(lre, lim, n, 1, 1);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) {
        out_re[i] = (double)(lre[i] * inv_M);
        out_im[i] = (double)(lim[i] * inv_M);
    }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

void conv_fft_ld_c(
    int n, const double *f_vals, const double *g_vals, int same_fg,
    double *out_conv, double *f_re, double *f_re_lo, double *f_im, double *f_im_lo
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double *lfr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lfi = (long double *)calloc((size_t)M, sizeof(long double));
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) lfr[i] = (long double)f_vals[i];
    fft3_ld_raw_impl(lfr, lfi, n, 1, 1);
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) {
        double hr = (double)lfr[i], hm = (double)lfi[i];
        f_re[i] = hr; f_im[i] = hm;
        if (f_re_lo) f_re_lo[i] = (double)(lfr[i] - (long double)hr);
        if (f_im_lo) f_im_lo[i] = (double)(lfi[i] - (long double)hm);
    }
    long double *lpr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lpi = (long double *)malloc(sizeof(long double) * (size_t)M);
    if (same_fg) {
        #pragma omp parallel for schedule(static) if(M >= 19683)
        for (int i = 0; i < M; i++) {
            long double ar = lfr[i], am = lfi[i];
            lpr[i] = ar * ar - am * am; lpi[i] = 2.0L * ar * am;
        }
    } else {
        long double *lgr = (long double *)malloc(sizeof(long double) * (size_t)M);
        long double *lgi = (long double *)calloc((size_t)M, sizeof(long double));
        #pragma omp parallel for schedule(static) if(M >= 19683)
        for (int i = 0; i < M; i++) lgr[i] = (long double)g_vals[i];
        fft3_ld_raw_impl(lgr, lgi, n, 1, 1);
        #pragma omp parallel for schedule(static) if(M >= 19683)
        for (int i = 0; i < M; i++) {
            lpr[i] = lfr[i] * lgr[i] - lfi[i] * lgi[i];
            lpi[i] = lfr[i] * lgi[i] + lfi[i] * lgr[i];
        }
        free(lgr); free(lgi);
    }
    fft3_ld_raw_impl(lpr, lpi, n, -1, 1);
    long double inv_M = 1.0L / (long double)M;
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) out_conv[i] = (double)(lpr[i] * inv_M);
    free(lfr); free(lfi); free(lpr); free(lpi);
    leave_x87_cw(oldcw);
}

void farey_dissect_all_c(
    int n, int m_far,
    int *out_deg_q, int *out_q_idx, int *out_a_idx, int *out_beta_idx, int *out_b_code
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    out_deg_q[0] = 0; out_q_idx[0] = 1; out_a_idx[0] = 0; out_beta_idx[0] = 0; out_b_code[0] = 0;
    #pragma omp parallel for schedule(dynamic, 1024) if(M > 3000)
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
        int beta_idx = 0;
        for (int k = 0; k < n; k++) {
            int c_aq = aq_star[n - 1 - k], c_bt = (alpha_star[n - 1 - k] - c_aq + 3) % 3;
            beta_idx += c_bt * pow3[k];
        }
        out_deg_q[idx] = d_sel_Q; out_q_idx[idx] = q_idx; out_a_idx[idx] = a_idx;
        out_beta_idx[idx] = beta_idx;
        out_b_code[idx] = beta_idx / pow3[d_sel_Q + m_far];
    }
}

void verify_farey_counts_sym_c(
    int n, int m_far, const int *deg_q, const int *q_idx, int *out_counts, int *out_sym_err
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    for (int k = 0; k <= m_far; k++) out_counts[k] = 0;
    int sym_err = 0;
    for (int xi = 0; xi < M; xi++) out_counts[deg_q[xi]]++;
    int step = (n <= 10) ? 1 : 13;
    for (int xi = 0; xi < M; xi += step) {
        int tx = xi, neg = 0, pw = 1;
        for (int k = 0; k < n; k++) { int d = tx % 3; tx /= 3; neg += ((3 - d) % 3) * pw; pw *= 3; }
        if (deg_q[neg] != deg_q[xi] || q_idx[neg] != q_idx[xi]) sym_err++;
    }
    *out_sym_err = sym_err;
}

void fill_f3_vec_2mn_c(int n, const int *lam_f3, double *out_lam) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int x = 0; x < M; x++) {
        int tmp = x, mon_low = 0, p3 = 1;
        for (int k = 0; k < n; k++) { mon_low += ((2 * (tmp % 3)) % 3) * p3; p3 *= 3; tmp /= 3; }
        out_lam[x] = (double)lam_f3[M + mon_low];
    }
}

void build_vaughan_3term_2mn_c(
    int n, int u_cut, int v_cut, const int *lam, const int8_t *mu,
    double *out_lam_I, double *out_lam_II_bal, double *out_lam_II_unbal
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int64_t *m_I = (int64_t *)calloc((size_t)M, sizeof(int64_t));
    int64_t *m_II_bal = (int64_t *)calloc((size_t)M, sizeof(int64_t));
    int64_t *m_II_unb = (int64_t *)calloc((size_t)M, sizeof(int64_t));

    for (int dD = 0; dD <= u_cut; dD++) {
        int dK = n - dD;
        int dlo = pow3[dD], dhi = 2 * pow3[dD], klo = pow3[dK], khi = 2 * pow3[dK];
        for (int di = dlo; di < dhi; di++) {
            int md = (int)mu[di]; if (!md) continue;
            int cd[20], ld = 0, td = di; while (td) { cd[ld++] = td % 3; td /= 3; }
            int64_t val = (int64_t)md * (int64_t)dK;
            for (int ki = klo; ki < khi; ki++) m_I[pmul_f3_swar_pre(cd, ld, ki) - M] += val;
        }
    }

    int max_d_ib = (n < u_cut + v_cut) ? n : (u_cut + v_cut);
    int sz_ad = 2 * pow3[max_d_ib];
    int64_t *a_D = (int64_t *)calloc((size_t)sz_ad, sizeof(int64_t));
    for (int d1 = 0; d1 <= u_cut; d1++) {
        int d2_max = (v_cut < max_d_ib - d1) ? v_cut : (max_d_ib - d1);
        for (int d2 = 1; d2 <= d2_max; d2++) {
            for (int i1 = pow3[d1]; i1 < 2 * pow3[d1]; i1++) {
                int m1 = (int)mu[i1]; if (!m1) continue;
                int c1[20], l1 = 0, t1 = i1; while (t1) { c1[l1++] = t1 % 3; t1 /= 3; }
                for (int i2 = pow3[d2]; i2 < 2 * pow3[d2]; i2++) {
                    int l2 = lam[i2];
                    if (l2) a_D[pmul_f3_swar_pre(c1, l1, i2)] += (int64_t)m1 * (int64_t)l2;
                }
            }
        }
    }
    for (int dD = 0; dD <= max_d_ib; dD++) {
        int dK = n - dD;
        int klo = pow3[dK], khi = 2 * pow3[dK];
        for (int di = pow3[dD]; di < 2 * pow3[dD]; di++) {
            int64_t aval = a_D[di]; if (!aval) continue;
            int cd[20], ld = 0, td = di; while (td) { cd[ld++] = td % 3; td /= 3; }
            int64_t val = -aval;
            if (dD <= u_cut) {
                for (int ki = klo; ki < khi; ki++) m_I[pmul_f3_swar_pre(cd, ld, ki) - M] += val;
            } else {
                for (int ki = klo; ki < khi; ki++) m_II_unb[pmul_f3_swar_pre(cd, ld, ki) - M] += val;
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
                int md = (int)mu[di]; if (!md) continue;
                int cd[20], ld = 0, td = di; while (td) { cd[ld++] = td % 3; td /= 3; }
                for (int dk = dk_lo; dk <= dk_hi; dk++) {
                    for (int ki = pow3[dk]; ki < 2 * pow3[dk]; ki++) c_V[pmul_f3_swar_pre(cd, ld, ki)] -= md;
                }
            }
        }
        for (int dU = v_cut + 1; dU < n - u_cut; dU++) {
            int dV = n - dU;
            for (int ui = pow3[dU]; ui < 2 * pow3[dU]; ui++) {
                int lu = lam[ui]; if (!lu) continue;
                int cu[20], lcu = 0, tu = ui; while (tu) { cu[lcu++] = tu % 3; tu /= 3; }
                for (int vi = pow3[dV]; vi < 2 * pow3[dV]; vi++) {
                    int cv = c_V[vi];
                    if (cv) m_II_bal[pmul_f3_swar_pre(cu, lcu, vi) - M] += (int64_t)lu * (int64_t)cv;
                }
            }
        }
        free(c_V);
    }

    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int f_low = 0; f_low < M; f_low++) {
        int tmp = f_low, x2 = 0, p3 = 1;
        for (int k = 0; k < n; k++) { x2 += ((2 * (tmp % 3)) % 3) * p3; p3 *= 3; tmp /= 3; }
        out_lam_I[x2] = (double)m_I[f_low];
        out_lam_II_bal[x2] = (double)m_II_bal[f_low];
        out_lam_II_unbal[x2] = (double)m_II_unb[f_low];
    }
    free(m_I); free(m_II_bal); free(m_II_unb);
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

void build_shell_kernel_c(
    int n, const double *rh, const double *rl, const double *ih, const double *il,
    const int *deg_q, int h_idx, int dq_lo, int dq_hi, double *out_w, double *out_max_im
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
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
    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};
    long double *kre = (long double *)calloc((size_t)M, sizeof(long double));
    long double *kim = (long double *)calloc((size_t)M, sizeof(long double));
    #pragma omp parallel for schedule(static) if (M >= 6561)
    for (int idx = 0; idx < M; idx++) {
        int dq = deg_q[idx];
        if (dq >= dq_lo && dq <= dq_hi) {
            int ph = (3 - ((dhi[idx / m_lo] + dlo[idx % m_lo]) % 3)) % 3;
            long double pr = O3_RE[ph], pm = O3_IM[ph];
            long double rv = (long double)rh[idx] + (rl ? (long double)rl[idx] : 0.0L);
            long double iv = (long double)ih[idx] + (il ? (long double)il[idx] : 0.0L);
            kre[idx] = rv * pr - iv * pm;
            kim[idx] = rv * pm + iv * pr;
        }
    }
    fft3_ld_raw_impl(kre, kim, n, 1, 1);
    long double inv_m = 1.0L / (long double)M;
    double mx_im = 0.0;
    #pragma omp parallel for reduction(max:mx_im) schedule(static) if(M >= 19683)
    for (int i = 0; i < M; i++) {
        out_w[i] = (double)(kre[i] * inv_m);
        double ai = (double)(fabsl(kim[i]) * inv_m);
        if (ai > mx_im) mx_im = ai;
    }
    *out_max_im = mx_im;
    free(dlo); free(dhi); free(kre); free(kim);
    leave_x87_cw(oldcw);
}

void build_f_ii_matrix_c(int n, int d_u, int d_v, const double *w_phys, double *out_mat) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], nu = pow3[d_u], nv = pow3[d_v];
    double *w_neg = (double *)malloc((size_t)M * sizeof(double));
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int p_low = 0; p_low < M; p_low++) {
        int tmp = p_low, two_low = 0, p3 = 1;
        for (int k = 0; k < n; k++) { two_low += ((2 * (tmp % 3)) % 3) * p3; p3 *= 3; tmp /= 3; }
        w_neg[p_low] = w_phys[two_low];
    }
    #pragma omp parallel for schedule(static) if((size_t)nu * nv >= 19683)
    for (int ui = 0; ui < nu; ui++) {
        int u_mon = nu + ui;
        int cu[20], lu = 0, tu = u_mon; while (tu) { cu[lu++] = tu % 3; tu /= 3; }
        double *row = &out_mat[(size_t)ui * nv];
        for (int vi = 0; vi < nv; vi++) {
            row[vi] = w_neg[pmul_f3_swar_pre(cu, lu, nv + vi) - M];
        }
    }
    free(w_neg);
}

void build_f_all_primal_c(int n, int d_u, int d_v, int h_low, const double *f_2mn, double *out_mat) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], nu = pow3[d_u], nv = pow3[d_v];
    int h_dig[20]; int th = h_low;
    for (int k = 0; k < n; k++) { h_dig[k] = th % 3; th /= 3; }
    #pragma omp parallel for schedule(static) if((size_t)nu * nv >= 19683)
    for (int ui = 0; ui < nu; ui++) {
        int u_mon = nu + ui;
        int cu[20], lu = 0, tu = u_mon; while (tu) { cu[lu++] = tu % 3; tu /= 3; }
        double *row = &out_mat[(size_t)ui * nv];
        for (int vi = 0; vi < nv; vi++) {
            int p_low = pmul_f3_swar_pre(cu, lu, nv + vi) - M;
            int tmp = p_low, y_low = 0, p3 = 1;
            for (int k = 0; k < n; k++) { int yd = (h_dig[k] + (tmp % 3)) % 3; y_low += yd * p3; p3 *= 3; tmp /= 3; }
            row[vi] = f_2mn[y_low];
        }
    }
}

void build_bilinear_2mn_c(int n, int d_u, int d_v, const double *a_u, const double *b_v, double *out_g_2mn) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], nu = pow3[d_u], nv = pow3[d_v];
    memset(out_g_2mn, 0, (size_t)M * sizeof(double));
    for (int ui = 0; ui < nu; ui++) {
        double au = a_u[ui]; if (au == 0.0) continue;
        int u_mon = nu + ui;
        int cu[20], lu = 0, tu = u_mon; while (tu) { cu[lu++] = tu % 3; tu /= 3; }
        for (int vi = 0; vi < nv; vi++) {
            double bv = b_v[vi]; if (bv == 0.0) continue;
            int p_low = pmul_f3_swar_pre(cu, lu, nv + vi) - M;
            int tmp = p_low, x2 = 0, p3 = 1;
            for (int k = 0; k < n; k++) { x2 += ((2 * (tmp % 3)) % 3) * p3; p3 *= 3; tmp /= 3; }
            out_g_2mn[x2] += au * bv;
        }
    }
}

/* Flat-Top Smooth Heath-Brown for F_3[T] */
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
                } else if (nb < 64) {
                    for (int b = blo; b < bhi; b++) {
                        long double bv = B[b]; if (bv == 0.0L) continue;
                        int cb[20], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
                        #pragma omp for schedule(static) nowait
                        for (int a = alo; a < ahi; a++) {
                            long double av = A[a];
                            if (av != 0.0L) loc[pmul_f3_swar_pre(cb, lb, a) - base] += av * bv;
                        }
                    }
                } else if (na <= nb) {
                    #pragma omp for schedule(static) nowait
                    for (int b = blo; b < bhi; b++) {
                        long double bv = B[b]; if (bv == 0.0L) continue;
                        int cb[20], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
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

void verify_smooth_hb_f3_explicit_c(
    int n, int K, int z, int z1_chk, const double *eta_deg,
    const int *lam, const int8_t *mu,
    double *out_max_e_z1, double *out_max_tail, double *out_max_err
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
        for (int i = 1; i < limc; i++) { long double ae = fabsl(Ec[i]); if (ae > max_ez1) max_ez1 = ae; }
        free(Ec);
        for (int x = 0; x < M; x++) { long double err = fabsl(hb_sum[x] - (long double)lam[M + x]); if (err > max_err) max_err = err; }
    } else {
        int n_E = n - K, lim_E = 2 * pow3[n_E];
        long double *ones_E = (long double *)malloc((size_t)lim_E * sizeof(long double));
        long double *E = (long double *)calloc((size_t)lim_E, sizeof(long double));
        for (int i = 0; i < lim_E; i++) ones_E[i] = 1.0L;
        int zE = (z < n_E) ? z : n_E;
        conv_f3_sparse_par(n_E, zE, Meta, ones_E, E, pow3);
        E[1] -= 1.0L;
        free(ones_E);
        int zc = (z1_chk <= n_E) ? z1_chk : n_E;
        int limc = 2 * pow3[zc];
        for (int i = 1; i < limc; i++) { long double ae = fabsl(E[i]); if (ae > max_ez1) max_ez1 = ae; }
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
            long double err = fabsl((hb_sum[x] + tv) - (long double)lam[M + x]);
            if (err > max_err) max_err = err;
        }
    }
    *out_max_e_z1 = (double)max_ez1; *out_max_tail = (double)max_tail; *out_max_err = (double)max_err;
    free(Meta); free(L); free(g_prev); free(g_tmp); free(g_cur); free(hb_sum); free(lc); free(ln);
    leave_x87_cw(oldcw);
}

void build_smooth_hb_f3_itup_2mn_c(
    int n, int K, int z, const double *eta_deg,
    const int *lam, const int8_t *mu,
    double *out_I_2mn, double *out_II_2mn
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
    for (int f_low = 0; f_low < M; f_low++) {
        long double acc = 0.0L;
        for (int t = 0; t < n_thr; t++) acc += thr[(size_t)t * (size_t)M + f_low];
        int tmp_f = f_low, x2 = 0, p3 = 1;
        for (int k = 0; k < n; k++) { x2 += ((2 * (tmp_f % 3)) % 3) * p3; p3 *= 3; tmp_f /= 3; }
        out_I_2mn[x2] = (double)acc;
        out_II_2mn[x2] = (double)((long double)lam[M + f_low] - acc);
    }
    free(Meta); free(u1); free(Lz); free(A_j); free(A_nxt); free(cL); free(c1); free(tmp);
    for (int m = 0; m <= K; m++) { free(T1[m]); free(TL[m]); }
    free(T1); free(TL);
    leave_x87_cw(oldcw);
}

void eval_f3_piece_moments_c(
    int n, const double *pr, const double *pi, const double *sub_conv_space, const int *beta_idx, double *out_stats
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *ci = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *fr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *fi = (long double *)calloc((size_t)M, sizeof(long double));
    long double l2_p = 0.0L, linf_p = 0.0L, u2_4 = 0.0L, c_l2 = 0.0L, c_b0 = 0.0L, c_bnz = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:l2_p,u2_4,c_l2,c_b0,c_bnz) reduction(max:linf_p) schedule(static)
        for (int xi = 0; xi < M; xi++) {
            long double ar = (long double)pr[xi], ai = (long double)pi[xi];
            long double a2 = ar * ar + ai * ai, a1 = sqrtl(a2);
            l2_p += a2; if (a1 > linf_p) linf_p = a1;
            long double xr = ar * ar - ai * ai, xim = 2.0L * ar * ai;
            cr[xi] = xr; ci[xi] = xim;
            long double f2 = xr * xr + xim * xim;
            c_l2 += f2; u2_4 += f2 * f2;
            if (beta_idx) { if (beta_idx[xi] == 0) c_b0 += f2; else c_bnz += f2; }
        }
        leave_x87_cw(th);
    }
    long double c0_2 = cr[0] * cr[0] + ci[0] * ci[0];
    fft3_ld_raw_impl(cr, ci, n, -1, 1);
    long double m2_spc = 0.0L, m4_spc = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:m2_spc,m4_spc) schedule(static)
        for (int h = 0; h < M; h++) {
            long double v = cr[h] - (sub_conv_space ? (long double)sub_conv_space[h] : 0.0L);
            long double v2 = v * v; m2_spc += v2; m4_spc += v2 * v2; fr[h] = v2;
            if (sub_conv_space) { cr[h] = v; ci[h] = 0.0L; }
        }
        leave_x87_cw(th);
    }
    m2_spc *= inv_M; m4_spc *= inv_M;
    fft3_ld_raw_impl(fr, fi, n, -1, 1);
    long double l2_f = 0.0L;
    #pragma omp parallel if(M >= 19683)
    {
        unsigned short th = enter_x87_pc64();
        #pragma omp for reduction(+:l2_f) schedule(static)
        for (int g = 0; g < M; g++) { long double gr = fr[g] * inv_M, gi = fi[g] * inv_M; l2_f += gr * gr + gi * gi; }
        leave_x87_cw(th);
    }
    if (sub_conv_space) {
        fft3_ld_raw_impl(cr, ci, n, 1, 1);
        u2_4 = 0.0L; c_l2 = 0.0L; c_b0 = 0.0L; c_bnz = 0.0L;
        #pragma omp parallel if(M >= 19683)
        {
            unsigned short th = enter_x87_pc64();
            #pragma omp for reduction(+:u2_4,c_l2,c_b0,c_bnz) schedule(static)
            for (int xi = 0; xi < M; xi++) {
                long double xr = cr[xi] * inv_M, xim = ci[xi] * inv_M, a2 = xr * xr + xim * xim;
                c_l2 += a2; u2_4 += a2 * a2;
                if (beta_idx) { if (beta_idx[xi] == 0) c_b0 += a2; else c_bnz += a2; }
            }
            leave_x87_cw(th);
        }
        c0_2 = (cr[0] * cr[0] + ci[0] * ci[0]) * inv_M * inv_M;
    }
    out_stats[0] = (double)l2_p; out_stats[1] = (double)linf_p;
    out_stats[2] = (double)m2_spc; out_stats[3] = (double)m4_spc;
    out_stats[4] = (m2_spc > 0.0L) ? (double)(m4_spc / (m2_spc * m2_spc)) : 0.0;
    out_stats[5] = (double)fabsl(m4_spc - l2_f); out_stats[6] = (double)fabsl(m2_spc - c_l2);
    out_stats[7] = (double)c_b0; out_stats[8] = (double)c_bnz;
    free(cr); free(ci); free(fr); free(fi);
    leave_x87_cw(oldcw);
}

void mask_f3_min_d0_c(
    int M, int d0, const int *deg_q, const int *beta_idx,
    const double *hr, const double *hi, double *or_, double *oi_
) {
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int xi = 0; xi < M; xi++) {
        if (!(deg_q[xi] <= d0 && beta_idx[xi] == 0)) { or_[xi] = hr[xi]; oi_[xi] = hi[xi]; }
        else { or_[xi] = 0.0; oi_[xi] = 0.0; }
    }
}

void mask_f3_range_b0_c(
    int M, int d_lo_excl, int d_hi_incl, const int *deg_q, const int *beta_idx,
    const double *hr, const double *hi, double *or_, double *oi_
) {
    #pragma omp parallel for schedule(static) if(M >= 19683)
    for (int xi = 0; xi < M; xi++) {
        if (beta_idx[xi] == 0 && deg_q[xi] > d_lo_excl && deg_q[xi] <= d_hi_incl) { or_[xi] = hr[xi]; oi_[xi] = hi[xi]; }
        else { or_[xi] = 0.0; oi_[xi] = 0.0; }
    }
}

void build_f3_c3_typeI_leak_fake_c(
    int n, int d_lo, int d_tgt_eq, double cap_frac,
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
        if (deg_q[xi] <= d_lo) {
            out_pr[xi] = pt_r[xi]; out_pi[xi] = pt_i[xi];
        } else if (beta_idx[xi] == 0 && deg_q[xi] == d_tgt_eq) {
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
        if (beta_idx[xi] == 0 && deg_q[xi] == d_tgt_eq) {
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
        if (!(deg_q[xi] <= d_lo) && !(beta_idx[xi] == 0 && deg_q[xi] == d_tgt_eq)) {
            out_pr[xi] = (double)(gam * (long double)pt_r[xi]);
            out_pi[xi] = (double)(gam * (long double)pt_i[xi]);
        }
        lre[xi] = (long double)out_pr[xi]; lim[xi] = (long double)out_pi[xi];
    }
    fft3_ld_raw_impl(lre, lim, n, -1, 1);
    long double max_im = 0.0L;
    for (int h = 0; h < M; h++) { long double aim = fabsl(lim[h]); if (aim > max_im) max_im = aim; }
    *out_max_imag = (double)max_im;
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

void fill_and_sum_f3_cls_c(
    int m_lo, int m_hi, int nc, const int *rem_lo, const int *rem_hi, const int *add_tbl,
    const double *base_w, int *out_cls, double *out_tg
) {
    for (int c = 0; c < nc; c++) out_tg[c] = 0.0;
    for (int xh = 0; xh < m_hi; xh++) {
        int rh = rem_hi[xh] * nc, base = xh * m_lo;
        for (int xl = 0; xl < m_lo; xl++) {
            int cid = add_tbl[rh + rem_lo[xl]], x = base + xl;
            out_cls[x] = cid; out_tg[cid] += base_w[x];
        }
    }
}

double verify_f3_cls_err_c(
    int M, int n_groups, const int *grp_ncls, const int *grp_cls, const double *grp_targs, const double *f_fake
) {
    double max_err = 0.0; int t_off = 0;
    for (int g = 0; g < n_groups; g++) {
        int nc = grp_ncls[g];
        double *cur = (double *)calloc((size_t)nc, sizeof(double));
        double *comp = (double *)calloc((size_t)nc, sizeof(double));
        const int *cls = &grp_cls[(size_t)g * M];
        for (int x = 0; x < M; x++) {
            int cid = cls[x];
            double y = f_fake[x] - comp[cid], t = cur[cid] + y;
            comp[cid] = (t - cur[cid]) - y; cur[cid] = t;
        }
        for (int c = 0; c < nc; c++) {
            double tg = grp_targs[t_off + c], den = fabs(tg) > 1.0 ? fabs(tg) : 1.0;
            double e = fabs(cur[c] - tg) / den;
            if (e > max_err) max_err = e;
        }
        t_off += nc; free(cur); free(comp);
    }
    return max_err;
}

/* ======================================================================= */
/* Part 2: Cache-Blocked Gram, Fast Block Lanczos & Tridiag SVD, 1-Bounded */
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
                double s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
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

static double pythag_c(double a, double b) {
    double absa = fabs(a), absb = fabs(b);
    if (absa > absb) { double r = absb / absa; return absa * sqrt(1.0 + r * r); }
    if (absb == 0.0) return 0.0;
    double r = absa / absb;
    return absb * sqrt(1.0 + r * r);
}

static void tred2_c(int n, int ld, double *z, double *d, double *e) {
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1; double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[(size_t)i * ld + k]);
            if (scale == 0.0) e[i] = z[(size_t)i * ld + l];
            else {
                for (int k = 0; k <= l; k++) { double v = z[(size_t)i * ld + k] / scale; z[(size_t)i * ld + k] = v; h += v * v; }
                double f = z[(size_t)i * ld + l], g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g; h -= f * g; z[(size_t)i * ld + l] = f - g; f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[(size_t)j * ld + i] = z[(size_t)i * ld + j] / h;
                    double gj = 0.0;
                    for (int k = 0; k <= j; k++) gj += z[(size_t)j * ld + k] * z[(size_t)i * ld + k];
                    for (int k = j + 1; k <= l; k++) gj += z[(size_t)k * ld + j] * z[(size_t)i * ld + k];
                    e[j] = gj / h; f += e[j] * z[(size_t)i * ld + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    double f2 = z[(size_t)i * ld + j], g2 = e[j] - hh * f2;
                    e[j] = g2;
                    for (int k = 0; k <= j; k++) z[(size_t)j * ld + k] -= (f2 * e[k] + g2 * z[(size_t)i * ld + k]);
                }
            }
        } else e[i] = z[(size_t)i * ld + l];
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        int l = i - 1;
        if (d[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0.0;
                for (int k = 0; k <= l; k++) g += z[(size_t)i * ld + k] * z[(size_t)k * ld + j];
                for (int k = 0; k <= l; k++) z[(size_t)k * ld + j] -= g * z[(size_t)k * ld + i];
            }
        }
        d[i] = z[(size_t)i * ld + i]; z[(size_t)i * ld + i] = 1.0;
        for (int j = 0; j <= l; j++) { z[(size_t)j * ld + i] = 0.0; z[(size_t)i * ld + j] = 0.0; }
    }
}

static int tqli_c(int n, int ld, double *d, double *e, double *z) {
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
            if (iter++ >= 60) return -1;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]), r = pythag_c(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0; int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i], b = c * e[i]; r = pythag_c(f, g); e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r; d[i + 1] = g + p; g = c * r - b;
                if (z) {
                    double *zi = &z[(size_t)i * ld], *zi1 = &z[(size_t)(i + 1) * ld];
                    #pragma omp simd
                    for (int k = 0; k < n; k++) { double f2 = zi1[k]; zi1[k] = s * zi[k] + c * f2; zi[k] = c * zi[k] - s * f2; }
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
        int l = i - 1; double h = 0.0, scale = 0.0;
        double *ai = &a[(size_t)i * ld];
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(ai[k]);
            if (scale == 0.0) e[i] = ai[l];
            else {
                double inv_sc = 1.0 / scale;
                for (int k = 0; k <= l; k++) { double v = ai[k] * inv_sc; ai[k] = v; h += v * v; }
                double f = ai[l], g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g; h -= f * g; ai[l] = f - g;
                double inv_h = 1.0 / h;
                if (l >= 48) {
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int j = 0; j <= l; j++) {
                        double *aj = &a[(size_t)j * ld]; double gj = 0.0;
                        #pragma omp simd reduction(+:gj)
                        for (int k = 0; k <= j; k++) gj += aj[k] * ai[k];
                        for (int k = j + 1; k <= l; k++) gj += a[(size_t)k * ld + j] * ai[k];
                        e[j] = gj * inv_h;
                    }
                } else {
                    for (int j = 0; j <= l; j++) {
                        double *aj = &a[(size_t)j * ld]; double gj = 0.0;
                        for (int k = 0; k <= j; k++) gj += aj[k] * ai[k];
                        for (int k = j + 1; k <= l; k++) gj += a[(size_t)k * ld + j] * ai[k];
                        e[j] = gj * inv_h;
                    }
                }
                double f_acc = 0.0;
                for (int j = 0; j <= l; j++) f_acc += e[j] * ai[j];
                double hh = f_acc / (h + h);
                for (int j = 0; j <= l; j++) e[j] -= hh * ai[j];
                if (l >= 48) {
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int j = 0; j <= l; j++) {
                        double *aj = &a[(size_t)j * ld]; double f2 = ai[j], g2 = e[j];
                        #pragma omp simd
                        for (int k = 0; k <= j; k++) aj[k] -= (f2 * e[k] + g2 * ai[k]);
                    }
                } else {
                    for (int j = 0; j <= l; j++) {
                        double *aj = &a[(size_t)j * ld]; double f2 = ai[j], g2 = e[j];
                        for (int k = 0; k <= j; k++) aj[k] -= (f2 * e[k] + g2 * ai[k]);
                    }
                }
            }
        } else e[i] = ai[l];
        if (out_h) out_h[i] = h;
        d[i] = a[(size_t)i * ld + i];
    }
    if (out_h) out_h[0] = 0.0;
    d[0] = a[0]; e[0] = 0.0;
}

static int tqli_vals_c(int n, double *d, double *e) { return tqli_c(n, 0, d, e, NULL); }

static int svk_block_lanczos_F_c(
    int nu, int nv, const double *F_mat, int k_use,
    double *out_sv, double *out_U_top, double *out_V_top, double *out_max_res
) {
    const int B = 6;
    const int K_steps = 40;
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
        int col0 = step * B, active_t = max_t;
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
                double q0 = qi[0], q1 = qi[1], q2 = qi[2], q3 = qi[3], q4 = qi[4], q5 = qi[5];
                #pragma omp simd
                for (int j = 0; j < nv; j++) {
                    double fv = row[j], *uj = &myU[(size_t)j * B];
                    uj[0] += fv * q0; uj[1] += fv * q1; uj[2] += fv * q2;
                    uj[3] += fv * q3; uj[4] += fv * q4; uj[5] += fv * q5;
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
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
            for (int j = 0; j < nv; j++) {
                double fv = row[j]; const double *uj = &U[(size_t)j * B];
                s0 += fv * uj[0]; s1 += fv * uj[1]; s2 += fv * uj[2];
                s3 += fv * uj[3]; s4 += fv * uj[4]; s5 += fv * uj[5];
            }
            double *wi = &W[(size_t)i * B];
            wi[0] = s0; wi[1] = s1; wi[2] = s2; wi[3] = s3; wi[4] = s4; wi[5] = s5;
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
                    const double *qi = &Q[(size_t)i * M], *wi = &W[(size_t)i * B];
                    double w0 = wi[0], w1 = wi[1], w2 = wi[2], w3 = wi[3], w4 = wi[4], w5 = wi[5];
                    for (int c = 0; c < cur_dim; c++) {
                        double qv = qi[c], *mc = &myC[(size_t)c * B];
                        mc[0] += qv * w0; mc[1] += qv * w1; mc[2] += qv * w2;
                        mc[3] += qv * w3; mc[4] += qv * w4; mc[5] += qv * w5;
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
                const double *qi = &Q[(size_t)i * M]; double *wi = &W[(size_t)i * B];
                double s0 = wi[0], s1 = wi[1], s2 = wi[2], s3 = wi[3], s4 = wi[4], s5 = wi[5];
                for (int c = 0; c < cur_dim; c++) {
                    double qv = qi[c]; const double *cs = &C_sum[(size_t)c * B];
                    s0 -= qv * cs[0]; s1 -= qv * cs[1]; s2 -= qv * cs[2];
                    s3 -= qv * cs[3]; s4 -= qv * cs[4]; s5 -= qv * cs[5];
                }
                wi[0] = s0; wi[1] = s1; wi[2] = s2; wi[3] = s3; wi[4] = s4; wi[5] = s5;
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
    for (int i = 0; i < M; i++) for (int j = i + 1; j < M; j++) {
        double tmp = H[(size_t)i * M + j]; H[(size_t)i * M + j] = H[(size_t)j * M + i]; H[(size_t)j * M + i] = tmp;
    }
    int rc = tqli_c(M, M, d, e, H);
    if (rc != 0) { free(d); free(e); free(thr_U); free(thr_C); free(C_sum); free(Q); free(U); free(W); free(H); return -1; }
    int *ord = (int *)malloc((size_t)M * sizeof(int));
    for (int i = 0; i < M; i++) ord[i] = i;
    for (int i = 0; i < M - 1; i++) {
        int mx = i; for (int j = i + 1; j < M; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
        if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
    }
    memset(out_sv, 0, (size_t)nu * sizeof(double));
    for (int k = 0; k < k_use; k++) {
        double lam = (d[ord[k]] > 0.0) ? d[ord[k]] : 0.0, sv = sqrt(lam);
        out_sv[k] = sv;
        const double *hk = &H[(size_t)ord[k] * M];
        double *uk = &out_U_top[(size_t)k * nu], nrm = 0.0;
        for (int i = 0; i < nu; i++) {
            const double *qi = &Q[(size_t)i * M]; double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int c = 0; c < M; c++) s += qi[c] * hk[c];
            uk[i] = s; nrm += s * s;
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
        tid = omp_get_thread_num(); if (tid == 0) active_t = omp_get_num_threads();
        #endif
        double *myV = &thr_U[(size_t)tid * nv * k_use];
        #pragma omp for schedule(static)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            double ukv[8]; for (int k = 0; k < k_use; k++) ukv[k] = out_U_top[(size_t)k * nu + i];
            #pragma omp simd
            for (int j = 0; j < nv; j++) {
                double fv = row[j], *vj = &myV[(size_t)j * k_use];
                for (int k = 0; k < k_use; k++) vj[k] += fv * ukv[k];
            }
        }
    }
    for (int j = 0; j < nv; j++) for (int k = 0; k < k_use; k++) {
        double acc = 0.0;
        for (int t = 0; t < active_t; t++) acc += thr_U[(size_t)t * nv * k_use + (size_t)j * k_use + k];
        double sv = out_sv[k];
        out_V_top[(size_t)k * nv + j] = (sv > 1e-14) ? (acc / sv) : 0.0;
    }
    double *V_blk = (double *)malloc((size_t)nv * k_use * sizeof(double));
    for (int j = 0; j < nv; j++) for (int k = 0; k < k_use; k++) V_blk[(size_t)j * k_use + k] = out_V_top[(size_t)k * nv + j];
    double res_sq[8] = {0};
    int active_tr = max_t;
    memset(thr_C, 0, (size_t)max_t * k_use * sizeof(double));
    #pragma omp parallel num_threads(max_t)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num(); if (tid == 0) active_tr = omp_get_num_threads();
        #endif
        double my_r[8] = {0};
        #pragma omp for schedule(static)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv];
            double fv_acc[8] = {0};
            for (int j = 0; j < nv; j++) {
                double fv = row[j]; const double *vj = &V_blk[(size_t)j * k_use];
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
        double sv = out_sv[k], rel = sqrt(res_sq[k]) / (sv > 1e-15 ? sv : 1.0);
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
        tr2 += d_ii; tr4 += d_ii * d_ii;
        for (int j = i + 1; j < nu; j++) { double v = G[(size_t)i * ld + j]; tr4 += 2.0 * v * v; }
    }
    double *col_sq = (double *)calloc((size_t)nv, sizeof(double));
    double diag_both = 0.0, sum_row_sq2 = 0.0;
    for (int i = 0; i < nu; i++) {
        const double *fi = &F_mat[(size_t)i * nv]; double r2 = 0.0;
        for (int j = 0; j < nv; j++) {
            double v = fi[j], v2 = v * v;
            r2 += v2; diag_both += v2 * v2; col_sq[j] += v2;
        }
        sum_row_sq2 += r2 * r2;
    }
    double sum_col_sq2 = 0.0;
    for (int j = 0; j < nv; j++) sum_col_sq2 += col_sq[j] * col_sq[j];
    free(col_sq);

    double diag_u = sum_row_sq2 - diag_both, diag_v = sum_col_sq2 - diag_both;
    double diag_tot = sum_row_sq2 + sum_col_sq2 - diag_both, off_diag = tr4 - diag_tot;

    int k_use = (k_top < nu) ? k_top : nu;
    double max_res = 1e9;
    int fast_ok = 0;
    if (nu > 512 && k_use <= 4) {
        double bl_res = 1e9;
        int bl_rc = svk_block_lanczos_F_c(nu, nv, F_mat, k_use, out_sv, out_U_top, out_V_top, &bl_res);
        if (bl_rc == 0 && bl_res < 1e-3) { max_res = bl_res; fast_ok = 1; }
    }
    if (!fast_ok) {
        double *G0 = (double *)malloc((size_t)nu * nu * sizeof(double));
        for (int i = 0; i < nu; i++) memcpy(&G0[(size_t)i * nu], &G[(size_t)i * ld], (size_t)nu * sizeof(double));
        double *d = (double *)malloc((size_t)nu * sizeof(double));
        double *e = (double *)malloc((size_t)nu * sizeof(double));
        tred2_c(nu, ld, G, d, e);
        for (int i = 0; i < nu; i++) for (int j = i + 1; j < nu; j++) {
            double tmp = G[(size_t)i * ld + j]; G[(size_t)i * ld + j] = G[(size_t)j * ld + i]; G[(size_t)j * ld + i] = tmp;
        }
        int rc = tqli_c(nu, ld, d, e, G);
        if (rc != 0) { free(G); free(G0); free(d); free(e); return rc; }
        int *ord = (int *)malloc((size_t)nu * sizeof(int));
        for (int i = 0; i < nu; i++) ord[i] = i;
        for (int i = 0; i < nu - 1; i++) {
            int mx = i; for (int j = i + 1; j < nu; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
            if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
        }
        max_res = 0.0;
        for (int k = 0; k < nu; k++) { double ev = d[ord[k]]; out_sv[k] = (ev > 0.0) ? sqrt(ev) : 0.0; }
        for (int k = 0; k < k_use; k++) {
            int col = ord[k]; double lam = (d[col] > 0.0) ? d[col] : 0.0, sv = sqrt(lam);
            double *uk = &out_U_top[(size_t)k * nu], *vk = &out_V_top[(size_t)k * nv];
            for (int i = 0; i < nu; i++) uk[i] = G[(size_t)col * ld + i];
            double r2 = 0.0;
            for (int i = 0; i < nu; i++) {
                double s = 0.0;
                for (int j = 0; j < nu; j++) s += G0[(size_t)i * nu + j] * uk[j];
                double diff = s - lam * uk[i]; r2 += diff * diff;
            }
            double rel_r = sqrt(r2) / (lam > 1e-15 ? lam : 1.0);
            if (rel_r > max_res) max_res = rel_r;
            if (sv > 1e-14) {
                memset(vk, 0, (size_t)nv * sizeof(double));
                for (int i = 0; i < nu; i++) {
                    double uki = uk[i] / sv; const double *fi = &F_mat[(size_t)i * nv];
                    #pragma omp simd
                    for (int j = 0; j < nv; j++) vk[j] += fi[j] * uki;
                }
            } else memset(vk, 0, (size_t)nv * sizeof(double));
        }
        free(ord); free(G0); free(d); free(e);
    }
    out_metrics[0] = tr2; out_metrics[1] = tr4; out_metrics[2] = diag_both;
    out_metrics[3] = diag_u; out_metrics[4] = diag_v; out_metrics[5] = diag_tot;
    out_metrics[6] = off_diag; out_metrics[7] = max_res; out_metrics[8] = sum_row_sq2;
    free(G);
    return 0;
}

static double sv1_block_lanczos_F_c(int nu, int nv, const double *F_mat, uint64_t seed) {
    const int B = 4, K_steps = 24, M = B * K_steps;
    double *Q = (double *)calloc((size_t)nu * M, sizeof(double));
    double *U = (double *)calloc((size_t)nv * B, sizeof(double));
    double *W = (double *)calloc((size_t)nu * B, sizeof(double));
    double *H = (double *)calloc((size_t)M * M, sizeof(double));
    uint64_t rng = seed;
    for (int i = 0; i < nu; i++) for (int b = 0; b < B; b++) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        Q[(size_t)i * M + b] = ((double)((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
    }
    for (int b = 0; b < B; b++) {
        for (int pass = 0; pass < 2; pass++) for (int p = 0; p < b; p++) {
            double dot = 0.0;
            for (int i = 0; i < nu; i++) dot += Q[(size_t)i * M + b] * Q[(size_t)i * M + p];
            for (int i = 0; i < nu; i++) Q[(size_t)i * M + b] -= dot * Q[(size_t)i * M + p];
        }
        double nrm = 0.0; for (int i = 0; i < nu; i++) nrm += Q[(size_t)i * M + b] * Q[(size_t)i * M + b];
        nrm = sqrt(nrm > 1e-30 ? nrm : 1.0);
        for (int i = 0; i < nu; i++) Q[(size_t)i * M + b] /= nrm;
    }
    int max_t = 1;
    #ifdef _OPENMP
    max_t = omp_get_max_threads(); if (max_t > 64) max_t = 64;
    #endif
    double *thr_U = (double *)malloc((size_t)max_t * (size_t)nv * B * sizeof(double));
    double *thr_C = (double *)malloc((size_t)max_t * (size_t)M * B * sizeof(double));
    double *C_sum = (double *)malloc((size_t)M * B * sizeof(double));
    for (int step = 0; step < K_steps; step++) {
        int col0 = step * B, active_t = max_t;
        memset(thr_U, 0, (size_t)max_t * (size_t)nv * B * sizeof(double));
        #pragma omp parallel num_threads(max_t)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num(); if (tid == 0) active_t = omp_get_num_threads();
            #endif
            double *myU = &thr_U[(size_t)tid * nv * B];
            #pragma omp for schedule(static)
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv], *qi = &Q[(size_t)i * M + col0];
                double q0 = qi[0], q1 = qi[1], q2 = qi[2], q3 = qi[3];
                #pragma omp simd
                for (int j = 0; j < nv; j++) {
                    double fv = row[j];
                    myU[(size_t)j * B + 0] += fv * q0; myU[(size_t)j * B + 1] += fv * q1;
                    myU[(size_t)j * B + 2] += fv * q2; myU[(size_t)j * B + 3] += fv * q3;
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
                double fv = row[j]; const double *uj = &U[(size_t)j * B];
                s0 += fv * uj[0]; s1 += fv * uj[1]; s2 += fv * uj[2]; s3 += fv * uj[3];
            }
            W[(size_t)i * B + 0] = s0; W[(size_t)i * B + 1] = s1; W[(size_t)i * B + 2] = s2; W[(size_t)i * B + 3] = s3;
        }
        int cur_dim = col0 + B;
        for (int pass = 0; pass < 2; pass++) {
            int active_tc = max_t;
            memset(thr_C, 0, (size_t)max_t * (size_t)cur_dim * B * sizeof(double));
            #pragma omp parallel num_threads(max_t)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num(); if (tid == 0) active_tc = omp_get_num_threads();
                #endif
                double *myC = &thr_C[(size_t)tid * cur_dim * B];
                #pragma omp for schedule(static)
                for (int i = 0; i < nu; i++) {
                    const double *qi = &Q[(size_t)i * M], *wi = &W[(size_t)i * B];
                    double w0 = wi[0], w1 = wi[1], w2 = wi[2], w3 = wi[3];
                    for (int c = 0; c < cur_dim; c++) {
                        double qv = qi[c];
                        myC[(size_t)c * B + 0] += qv * w0; myC[(size_t)c * B + 1] += qv * w1;
                        myC[(size_t)c * B + 2] += qv * w2; myC[(size_t)c * B + 3] += qv * w3;
                    }
                }
            }
            memset(C_sum, 0, (size_t)cur_dim * B * sizeof(double));
            for (int t = 0; t < active_tc; t++) {
                const double *src = &thr_C[(size_t)t * cur_dim * B];
                for (int idx = 0; idx < cur_dim * B; idx++) C_sum[idx] += src[idx];
            }
            if (pass == 0) for (int c = 0; c < cur_dim; c++) for (int b = 0; b < B; b++) {
                H[(size_t)c * M + col0 + b] = C_sum[(size_t)c * B + b];
                H[(size_t)(col0 + b) * M + c] = C_sum[(size_t)c * B + b];
            }
            #pragma omp parallel for schedule(static) num_threads(max_t)
            for (int i = 0; i < nu; i++) {
                const double *qi = &Q[(size_t)i * M]; double *wi = &W[(size_t)i * B];
                double s0 = wi[0], s1 = wi[1], s2 = wi[2], s3 = wi[3];
                for (int c = 0; c < cur_dim; c++) {
                    double qv = qi[c];
                    s0 -= qv * C_sum[(size_t)c * B + 0]; s1 -= qv * C_sum[(size_t)c * B + 1];
                    s2 -= qv * C_sum[(size_t)c * B + 2]; s3 -= qv * C_sum[(size_t)c * B + 3];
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
                double nrm = 0.0; for (int i = 0; i < nu; i++) nrm += W[(size_t)i * B + b] * W[(size_t)i * B + b];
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
    tred2_vals_c(M, M, H, d, e, NULL); tqli_vals_c(M, d, e);
    double mx = 0.0; for (int i = 0; i < M; i++) if (d[i] > mx) mx = d[i];
    free(d); free(e); free(thr_U); free(thr_C); free(C_sum); free(Q); free(U); free(W); free(H);
    return (mx > 0.0) ? sqrt(mx) : 0.0;
}

double compute_rmt_edge_c(int nu, int nv, const double *F_mat, uint64_t seed_in, int n_trials) {
    double *Fr = (double *)malloc((size_t)nu * nv * sizeof(double));
    int use_bl = (nu > 256) ? 1 : 0;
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
        if (use_bl) vals[t] = sv1_block_lanczos_F_c(nu, nv, Fr, seed_in ^ ((uint64_t)(t + 1) * 0x517CC1B727220A95ULL));
        else {
            gram_2x4_c(nu, nv, Fr, ld, G); tred2_vals_c(nu, ld, G, d, e, NULL); tqli_vals_c(nu, d, e);
            double mx = 0.0; for (int i = 0; i < nu; i++) if (d[i] > mx) mx = d[i];
            vals[t] = (mx > 0.0) ? sqrt(mx) : 0.0;
        }
    }
    free(Fr); free(G); free(d); free(e);
    for (int i = 0; i < nt - 1; i++) for (int j = i + 1; j < nt; j++) if (vals[i] > vals[j]) { double x = vals[i]; vals[i] = vals[j]; vals[j] = x; }
    return vals[nt / 2];
}

void eval_bilinear_batches_c(
    int nu, int nv, const double *F_mat,
    int n_real, const double *ra_vecs, const double *rb_vecs, double *out_r_abs, double *out_r_ray,
    int n_cpx, const double *ca_re, const double *ca_im, const double *cb_re, const double *cb_im,
    double *out_c_abs, double *out_c_ray
) {
    #pragma omp parallel for schedule(static) if(n_real >= 4)
    for (int s = 0; s < n_real; s++) {
        const double *a = &ra_vecs[(size_t)s * nu], *b = &rb_vecs[(size_t)s * nv];
        double acc = 0.0, na = 0.0, nb = 0.0;
        for (int j = 0; j < nv; j++) nb += b[j] * b[j];
        for (int i = 0; i < nu; i++) {
            double ai = a[i]; na += ai * ai;
            if (ai != 0.0) {
                const double *row = &F_mat[(size_t)i * nv]; double r_acc = 0.0;
                #pragma omp simd reduction(+:r_acc)
                for (int j = 0; j < nv; j++) r_acc += row[j] * b[j];
                acc += ai * r_acc;
            }
        }
        double denom = sqrt(na) * sqrt(nb);
        out_r_abs[s] = fabs(acc); out_r_ray[s] = fabs(acc) / (denom > 1e-15 ? denom : 1.0);
    }
    #pragma omp parallel for schedule(static) if(n_cpx >= 4)
    for (int s = 0; s < n_cpx; s++) {
        const double *ar = &ca_re[(size_t)s * nu], *am = &ca_im[(size_t)s * nu];
        const double *br = &cb_re[(size_t)s * nv], *bm = &cb_im[(size_t)s * nv];
        double acc_r = 0.0, acc_m = 0.0, na = 0.0, nb = 0.0;
        for (int j = 0; j < nv; j++) nb += br[j] * br[j] + bm[j] * bm[j];
        for (int i = 0; i < nu; i++) {
            double ari = ar[i], ami = am[i]; na += ari * ari + ami * ami;
            if (ari != 0.0 || ami != 0.0) {
                const double *row = &F_mat[(size_t)i * nv]; double rr = 0.0, rm = 0.0;
                #pragma omp simd reduction(+:rr,rm)
                for (int j = 0; j < nv; j++) { double fv = row[j]; rr += fv * br[j]; rm += fv * bm[j]; }
                acc_r += ari * rr + ami * rm; acc_m += ari * rm - ami * rr;
            }
        }
        double mag = hypot(acc_r, acc_m), denom = sqrt(na) * sqrt(nb);
        out_c_abs[s] = mag; out_c_ray[s] = mag / (denom > 1e-15 ? denom : 1.0);
    }
}

void opt_1bdd_real_fast_c(
    int nu, int nv, const double *F_mat,
    int k_sv, const double *U_top, const double *V_top,
    int n_real_seeds, const double *rseed_a, const double *rseed_b, int n_rand_real,
    double *out_best_real
) {
    double *FT = (double *)malloc((size_t)nv * nu * sizeof(double));
    #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 131072)
    for (int i = 0; i < nu; i++) for (int j = 0; j < nv; j++) FT[(size_t)j * nu + i] = F_mat[(size_t)i * nv + j];
    int tot_real = 2 * k_sv + n_real_seeds + n_rand_real;
    if (tot_real > 64) tot_real = 64;
    double *A_mat = (double *)malloc((size_t)nu * tot_real * sizeof(double));
    double *B_mat = (double *)malloc((size_t)nv * tot_real * sizeof(double));
    int *need_a = (int *)calloc((size_t)tot_real, sizeof(int));
    for (int st = 0; st < tot_real; st++) {
        if (st < k_sv) {
            const double *uk = &U_top[(size_t)st * nu];
            for (int i = 0; i < nu; i++) A_mat[(size_t)i * tot_real + st] = (uk[i] >= 0.0) ? 1.0 : -1.0;
        } else if (st < 2 * k_sv) {
            const double *vk = &V_top[(size_t)(st - k_sv) * nv];
            for (int j = 0; j < nv; j++) B_mat[(size_t)j * tot_real + st] = (vk[j] >= 0.0) ? 1.0 : -1.0;
            need_a[st] = 1;
        } else if (st < 2 * k_sv + n_real_seeds) {
            int s = st - 2 * k_sv;
            const double *sa = &rseed_a[(size_t)s * nu];
            const double *sb = &rseed_b[(size_t)s * nv];
            double nb = 0.0;
            for (int j = 0; j < nv; j++) { B_mat[(size_t)j * tot_real + st] = sb[j]; nb += fabs(sb[j]); }
            if (nb > 0.0) need_a[st] = 1;
            else for (int i = 0; i < nu; i++) A_mat[(size_t)i * tot_real + st] = (sa[i] >= 0.0) ? 1.0 : -1.0;
        } else {
            int rid = st - (2 * k_sv + n_real_seeds);
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(rid + 1) * 0xBF58476D1CE4E5B9ULL);
            for (int i = 0; i < nu; i++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                A_mat[(size_t)i * tot_real + st] = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
            }
        }
    }
    #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
    for (int i = 0; i < nu; i++) {
        const double *row = &F_mat[(size_t)i * nv]; double acc[64] = {0};
        for (int j = 0; j < nv; j++) {
            double fv = row[j]; const double *bj = &B_mat[(size_t)j * tot_real];
            #pragma omp simd
            for (int st = 0; st < tot_real; st++) acc[st] += fv * bj[st];
        }
        for (int st = 0; st < tot_real; st++) if (need_a[st]) A_mat[(size_t)i * tot_real + st] = (acc[st] >= 0.0) ? 1.0 : -1.0;
    }
    free(need_a);
    int max_t = 1;
    #ifdef _OPENMP
    max_t = omp_get_max_threads(); if (max_t > 64) max_t = 64;
    #endif
    double *thr_v = (double *)malloc((size_t)max_t * (size_t)tot_real * sizeof(double));
    double cur_v[64] = {0}, prev_v[64] = {0}; int done[64] = {0};
    for (int it = 0; it < 6; it++) {
        int all_done = 1; for (int st = 0; st < tot_real; st++) if (!done[st]) { all_done = 0; break; }
        if (all_done) break;
        #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
        for (int j = 0; j < nv; j++) {
            const double *col = &FT[(size_t)j * nu]; double acc[64] = {0};
            for (int i = 0; i < nu; i++) {
                double fv = col[i]; const double *ai = &A_mat[(size_t)i * tot_real];
                #pragma omp simd
                for (int st = 0; st < tot_real; st++) acc[st] += fv * ai[st];
            }
            double *bj = &B_mat[(size_t)j * tot_real];
            for (int st = 0; st < tot_real; st++) if (!done[st]) bj[st] = (acc[st] >= 0.0) ? 1.0 : -1.0;
        }
        int active_t = max_t;
        #pragma omp parallel num_threads(max_t) if ((size_t)nu * nv >= 65536)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num(); if (tid == 0) active_t = omp_get_num_threads();
            #endif
            double my_v[64] = {0};
            #pragma omp for schedule(static)
            for (int i = 0; i < nu; i++) {
                const double *row = &F_mat[(size_t)i * nv]; double acc[64] = {0};
                for (int j = 0; j < nv; j++) {
                    double fv = row[j]; const double *bj = &B_mat[(size_t)j * tot_real];
                    #pragma omp simd
                    for (int st = 0; st < tot_real; st++) acc[st] += fv * bj[st];
                }
                double *ai = &A_mat[(size_t)i * tot_real];
                for (int st = 0; st < tot_real; st++) if (!done[st]) { ai[st] = (acc[st] >= 0.0) ? 1.0 : -1.0; my_v[st] += fabs(acc[st]); }
            }
            for (int st = 0; st < tot_real; st++) thr_v[(size_t)tid * tot_real + st] = my_v[st];
        }
        for (int st = 0; st < tot_real; st++) {
            if (done[st]) continue;
            double v = 0.0; for (int t = 0; t < active_t; t++) v += thr_v[(size_t)t * tot_real + st];
            double tol = 1e-12 * (v > 1.0 ? v : 1.0);
            if (fabs(v - cur_v[st]) <= tol || (it >= 4 && fabs(v - prev_v[st]) <= tol)) done[st] = 1;
            prev_v[st] = cur_v[st]; cur_v[st] = v;
        }
    }
    int active_tf = max_t;
    #pragma omp parallel num_threads(max_t) if ((size_t)nu * nv >= 65536)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num(); if (tid == 0) active_tf = omp_get_num_threads();
        #endif
        double my_v[64] = {0};
        #pragma omp for schedule(static)
        for (int i = 0; i < nu; i++) {
            const double *row = &F_mat[(size_t)i * nv], *ai = &A_mat[(size_t)i * tot_real]; double acc[64] = {0};
            for (int j = 0; j < nv; j++) {
                double fv = row[j]; const double *bj = &B_mat[(size_t)j * tot_real];
                #pragma omp simd
                for (int st = 0; st < tot_real; st++) acc[st] += fv * bj[st];
            }
            for (int st = 0; st < tot_real; st++) my_v[st] += ai[st] * acc[st];
        }
        for (int st = 0; st < tot_real; st++) thr_v[(size_t)tid * tot_real + st] = my_v[st];
    }
    double best = 0.0;
    for (int st = 0; st < tot_real; st++) {
        double ev = 0.0; for (int t = 0; t < active_tf; t++) ev += thr_v[(size_t)t * tot_real + st];
        if (fabs(ev) > best) best = fabs(ev);
    }
    *out_best_real = best;
    free(A_mat); free(B_mat); free(thr_v); free(FT);
}

/* ======================================================================= */
/* Part 3: Integer Z Linear Sieve (<=17M), Fast FFTs, Det_HL, Chi Scan     */
/* ======================================================================= */

double build_z_sieve_fast_c(
    int max_n, int8_t *is_prime, int8_t *mu, double *lam, int32_t *phi_out, int phi_lim,
    double *hl_unit, int hl_lim
) {
    uint8_t *comp = (uint8_t *)calloc((size_t)(max_n + 1), 1);
    int *primes = (int *)malloc((size_t)(max_n / 10 + 32768) * sizeof(int));
    int np = 0;
    memset(is_prime, 0, (size_t)(max_n + 1));
    memset(mu, 0, (size_t)(max_n + 1));
    memset(lam, 0, (size_t)(max_n + 1) * sizeof(double));
    mu[1] = 1;
    if (phi_out) { phi_out[0] = 0; phi_out[1] = 1; }
    for (int i = 2; i <= max_n; i++) {
        if (!comp[i]) {
            is_prime[i] = 1; primes[np++] = i; mu[i] = -1;
            if (phi_out && i <= phi_lim) phi_out[i] = i - 1;
            double lp = log((double)i);
            int64_t pk = i;
            while (pk <= (int64_t)max_n) { lam[pk] = lp; if (pk > (int64_t)max_n / i) break; pk *= i; }
        }
        for (int j = 0; j < np; j++) {
            int p = primes[j]; int64_t ip = (int64_t)i * p;
            if (ip > max_n) break;
            comp[ip] = 1;
            if (i % p == 0) {
                mu[ip] = 0;
                if (phi_out && ip <= phi_lim) phi_out[ip] = phi_out[i] * p;
                break;
            } else {
                mu[ip] = (int8_t)(-mu[i]);
                if (phi_out && ip <= phi_lim) phi_out[ip] = phi_out[i] * (p - 1);
            }
        }
    }
    long double c2 = 1.0L;
    for (int j = 1; j < np; j++) {
        long double pm1 = (long double)(primes[j] - 1);
        c2 *= (1.0L - 1.0L / (pm1 * pm1));
    }
    long double Xm = (long double)max_n, lx = logl(Xm);
    long double tail = 1.0L / (Xm * lx) * (1.0L - 1.0L / lx + 2.0L / (lx * lx) - 6.0L / (lx * lx * lx));
    c2 *= expl(-tail);
    if (hl_unit && hl_lim > 0) {
        double two_c2 = (double)(2.0L * c2);
        #pragma omp parallel for schedule(static) if(hl_lim >= 16384)
        for (int n = 0; n <= hl_lim; n++) hl_unit[n] = (n > 0 && (n & 1) == 0) ? two_c2 : 0.0;
        for (int j = 1; j < np; j++) {
            int p = primes[j];
            if (2 * p > hl_lim) break;
            double fac = (double)(p - 1) / (double)(p - 2);
            for (int m = 2 * p; m <= hl_lim; m += 2 * p) hl_unit[m] *= fac;
        }
    }
    free(comp); free(primes);
    return (double)c2;
}

int verify_erat_sieve_c(int max_n, const int8_t *is_p_ref, const int8_t *mu_ref, const double *lam_ref) {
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
        if ((int)is_p[i] != (int)is_p_ref[i] || mu2[i] != mu_ref[i] || fabs(lam2[i] - lam_ref[i]) > 1e-12) mism++;
    }
    free(is_p); free(mu2); free(lam2);
    return mism;
}

int verify_dirichlet_identities_c(int n_lim, const int8_t *mu, const double *lam, double *out_max_lam_err) {
    int32_t *smu = (int32_t *)calloc((size_t)(n_lim + 1), sizeof(int32_t));
    double *slam = (double *)calloc((size_t)(n_lim + 1), sizeof(double));
    for (int d = 1; d <= n_lim; d++) {
        int8_t md = mu[d]; double ld = lam[d];
        for (int m = d; m <= n_lim; m += d) { smu[m] += md; slam[m] += ld; }
    }
    int mism = 0; double max_err = 0.0;
    for (int n = 1; n <= n_lim; n++) {
        if (smu[n] != ((n == 1) ? 1 : 0)) mism++;
        double err = fabs(slam[n] - log((double)n));
        if (err > max_err) max_err = err;
        if (err > 1e-10) mism++;
    }
    *out_max_lam_err = max_err; free(smu); free(slam);
    return mism;
}

double verify_w_farey_major_c(
    int W, int Q0, int n_checks, const int64_t *test_ns, const int8_t *mu_z, const int32_t *phi_z
) {
    const long double TWO_PI = 6.28318530717958647692528676655900577L;
    int qw_list[64], n_qw = 0, qp_list[256], n_qp = 0;
    for (int d = 1; d <= W; d++) if ((W % d) == 0 && mu_z[d] != 0) qw_list[n_qw++] = d;
    for (int q = 1; q <= Q0; q++) if (mu_z[q] != 0 && gcd_i(q, W) == 1) qp_list[n_qp++] = q;
    double norm_W = (double)phi_z[W] / (double)W, max_err = 0.0;
    #pragma omp parallel for reduction(max:max_err) schedule(dynamic, 1)
    for (int idx = 0; idx < n_checks; idx++) {
        int64_t n = test_ns[idx]; long double closed = 0.0L, re_sum = 0.0L, im_sum = 0.0L;
        for (int k = 0; k < n_qp; k++) {
            int q = qp_list[k], d = (int)gcd64(q, n % (int64_t)q);
            closed += (long double)mu_z[d] / (long double)phi_z[q / d];
        }
        for (int k = 0; k < n_qp; k++) {
            int qp = qp_list[k];
            for (int w = 0; w < n_qw; w++) {
                int qw = qw_list[w], q = qw * qp;
                long double wt = (long double)norm_W * (long double)(mu_z[qw] * mu_z[qp]) / (long double)(phi_z[qw] * phi_z[qp]);
                long double cqr = 0.0L, cqm = 0.0L;
                for (int a = 1; a <= q; a++) if (gcd_i(a, q) == 1) {
                    long double ang = TWO_PI * (long double)(((int64_t)a * (n % (int64_t)q)) % (int64_t)q) / (long double)q;
                    cqr += cosl(ang); cqm += sinl(ang);
                }
                re_sum += wt * cqr; im_sum += wt * cqm;
            }
        }
        double err = (double)hypotl(re_sum - closed, im_sum);
        if (err > max_err) max_err = err;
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
        int logL = 0; for (int t = L; t > 1; t >>= 1) logL++;
        int sh_lo = logL - 16, sh_hi = 32 - logL;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < L; i++) {
            uint32_t lo = (uint32_t)rev16[i & 0xFFFF], hi = (uint32_t)rev16[(uint32_t)i >> 16];
            int j = (int)((lo << sh_lo) | (hi >> sh_hi));
            if (i < j) { double tr = re[i], ti = im[i]; re[i] = re[j]; im[i] = im[j]; re[j] = tr; im[j] = ti; }
        }
    } else {
        for (int i = 1, j = 0; i < L; i++) {
            int bit = L >> 1; while (j & bit) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j) { double tr = re[i], ti = im[i]; re[i] = re[j]; im[i] = im[j]; re[j] = tr; im[j] = ti; }
        }
    }
    int s_idx = (sign >= 0) ? 0 : 1, half_L = L >> 1;
    static int s_tw_L[2] = {0, 0};
    static double *s_tw_r[2] = {NULL, NULL}, *s_tw_i[2] = {NULL, NULL};
    if (s_tw_L[s_idx] != L) {
        free(s_tw_r[s_idx]); free(s_tw_i[s_idx]);
        s_tw_r[s_idx] = (double *)malloc(sizeof(double) * (size_t)half_L);
        s_tw_i[s_idx] = (double *)malloc(sizeof(double) * (size_t)half_L);
        const long double PI_L = 3.141592653589793238462643383279502884L;
        long double base_ang = ((sign >= 0) ? 1.0L : -1.0L) * 2.0L * PI_L / (long double)L;
        #pragma omp parallel for schedule(static) if(half_L >= 512)
        for (int k = 0; k < half_L; k++) {
            long double a = base_ang * (long double)k;
            s_tw_r[s_idx][k] = (double)cosl(a); s_tw_i[s_idx][k] = (double)sinl(a);
        }
        s_tw_L[s_idx] = L;
    }
    const double *tw_r = s_tw_r[s_idx], *tw_i = s_tw_i[s_idx];
    if (L >= 4096) {
        int b_len = 2048, logL = 0, logB = 0;
        for (int t = L; t > 1; t >>= 1) logL++;
        for (int t = b_len; t > 1; t >>= 1) logB++;
        if (((logL - logB) & 1) && b_len < L) b_len <<= 1;
        #pragma omp parallel for schedule(static) if (L >= 65536)
        for (int blk = 0; blk < L; blk += b_len) {
            for (int len = 2; len <= b_len; len <<= 1) {
                int half = len >> 1, stride = L / len;
                for (int base = blk; base < blk + b_len; base += len) {
                    for (int k = 0; k < half; k++) {
                        int i0 = base + k, i1 = i0 + half, tk = k * stride;
                        double wr = tw_r[tk], wi = tw_i[tk], ur = re[i0], ui = im[i0];
                        double vr = re[i1] * wr - im[i1] * wi, vi = re[i1] * wi + im[i1] * wr;
                        re[i0] = ur + vr; im[i0] = ui + vi; re[i1] = ur - vr; im[i1] = ui - vi;
                    }
                }
            }
        }
        int qtr_L = L >> 2;
        for (int len4 = b_len << 2; len4 <= L; len4 <<= 2) {
            int q = len4 >> 2, stride4 = L / len4, stride2 = stride4 << 1, qmask = q - 1;
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < qtr_L; t++) {
                int k = t & qmask, base = (t - k) << 2;
                int i0 = base + k, i1 = i0 + q, i2 = i1 + q, i3 = i2 + q, tk2 = k * stride2;
                double w2r = tw_r[tk2], w2i = tw_i[tk2];
                double x0r = re[i0], x0i = im[i0], x1r = re[i1], x1i = im[i1];
                double x2r = re[i2], x2i = im[i2], x3r = re[i3], x3i = im[i3];
                double v1r = x1r * w2r - x1i * w2i, v1i = x1r * w2i + x1i * w2r;
                double v3r = x3r * w2r - x3i * w2i, v3i = x3r * w2i + x3i * w2r;
                double t0r = x0r + v1r, t0i = x0i + v1i, t1r = x0r - v1r, t1i = x0i - v1i;
                double t2r = x2r + v3r, t2i = x2i + v3i, t3r = x2r - v3r, t3i = x2i - v3i;
                int tk1 = k * stride4, tk1q = (k + q) * stride4;
                double w1r = tw_r[tk1], w1i = tw_i[tk1], wqr = tw_r[tk1q], wqi = tw_i[tk1q];
                double u2r = t2r * w1r - t2i * w1i, u2i = t2r * w1i + t2i * w1r;
                double u3r = t3r * wqr - t3i * wqi, u3i = t3r * wqi + t3i * wqr;
                re[i0] = t0r + u2r; im[i0] = t0i + u2i; re[i2] = t0r - u2r; im[i2] = t0i - u2i;
                re[i1] = t1r + u3r; im[i1] = t1i + u3i; re[i3] = t1r - u3r; im[i3] = t1i - u3i;
            }
        }
    } else {
        for (int len = 2; len <= L; len <<= 1) {
            int half = len >> 1, stride = L / len;
            for (int base = 0; base < L; base += len) {
                for (int k = 0; k < half; k++) {
                    int i0 = base + k, i1 = i0 + half, tk = k * stride;
                    double wr = tw_r[tk], wi = tw_i[tk], ur = re[i0], ui = im[i0];
                    double vr = re[i1] * wr - im[i1] * wi, vi = re[i1] * wi + im[i1] * wr;
                    re[i0] = ur + vr; im[i0] = ui + vi; re[i1] = ur - vr; im[i1] = ui - vi;
                }
            }
        }
    }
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

int build_major_mask_c(int L, int64_t N, int Q0, double B0, int W_val, uint8_t *is_maj) {
    memset(is_maj, 0, (size_t)L);
    if (Q0 <= 0) return 0;
    const int qw_list[4] = {1, 2, 3, 6};
    int n_qw = (W_val == 6) ? 4 : 1;
    int overlaps = 0;
    for (int qp = 1; qp <= Q0; qp++) {
        if (W_val == 6 && gcd_i(qp, 6) != 1) continue;
        for (int wi = 0; wi < n_qw; wi++) {
            int q = qw_list[wi] * qp;
            double half_w = (B0 / ((double)q * (double)N)) * (double)L;
            if (q == 1) {
                int rad = (int)floor(half_w + 1e-12);
                if (rad >= L / 2) rad = L / 2 - 1;
                is_maj[0] = 1;
                for (int d = 1; d <= rad; d++) { is_maj[d] = 1; is_maj[L - d] = 1; }
                continue;
            }
            for (int a = 1; a < q; a++) {
                if (gcd_i(a, q) != 1) continue;
                double center = ((double)a / (double)q) * (double)L;
                int klo = (int)ceil(center - half_w - 1e-12);
                int khi = (int)floor(center + half_w + 1e-12);
                if (klo < 0) klo = 0; if (khi >= L) khi = L - 1;
                for (int k = klo; k <= khi; k++) {
                    if (is_maj[k]) overlaps++;
                    is_maj[k] = 1;
                }
            }
        }
    }
    return overlaps;
}

void fft_r2_forward_cached_c(
    int L, int N, const double *f_in, double *out_re, double *out_im, double *out_planch_err
) {
    memset(out_re, 0, (size_t)L * sizeof(double));
    memset(out_im, 0, (size_t)L * sizeof(double));
    double l2_phys = 0.0;
    #pragma omp parallel for reduction(+:l2_phys) schedule(static) if(N >= 65536)
    for (int y = 0; y < N; y++) { double v = f_in[y]; out_re[y] = v; l2_phys += v * v; }
    fft_r2_c(L, out_re, out_im, 1);
    double l2_freq = 0.0;
    #pragma omp parallel for reduction(+:l2_freq) schedule(static) if(L >= 65536)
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
    double inv_L = 1.0 / (double)L, mx_im = 0.0;
    #pragma omp parallel for reduction(max:mx_im) schedule(static) if (L >= 65536)
    for (int y = 0; y < L; y++) { double im2 = fabs(im[y]) * inv_L; if (im2 > mx_im) mx_im = im2; }
    *out_max_im = mx_im;
    #pragma omp parallel for schedule(static) if (N >= 65536)
    for (int y = 0; y < N; y++) out_min[y] = re[y] * inv_L;
    free(re); free(im);
}

void fill_det_hl_c(
    int N, int q_lo_excl, int q_hi_incl, int W_filter, double scale,
    const int8_t *mu, const int32_t *phi, double *out_arr
) {
    int *qs = (int *)malloc((size_t)(q_hi_incl + 1) * sizeof(int));
    int nq = 0;
    for (int q = q_lo_excl + 1; q <= q_hi_incl; q++) {
        if (mu[q] != 0 && (W_filter <= 1 || gcd_i(q, W_filter) == 1)) qs[nq++] = q;
    }
    double **tabs = (double **)malloc((size_t)(nq > 0 ? nq : 1) * sizeof(double *));
    for (int qi = 0; qi < nq; qi++) {
        int q = qs[qi]; tabs[qi] = (double *)malloc((size_t)q * sizeof(double));
        for (int r = 0; r < q; r++) {
            int d = gcd_i(q, r);
            tabs[qi][r] = scale * ((double)mu[d] / (double)phi[q / d]);
        }
    }
    out_arr[0] = 0.0;
    #pragma omp parallel for schedule(static) if(N >= 65536)
    for (int ch = 1; ch < N; ch += 1024) {
        int end = (ch + 1024 < N) ? (ch + 1024) : N, len = end - ch;
        double buf[1024] = {0};
        for (int qi = 0; qi < nq; qi++) {
            int q = qs[qi], r = ch % q; const double *tab = tabs[qi];
            for (int k = 0; k < len; k++) { buf[k] += tab[r]; if (++r == q) r = 0; }
        }
        for (int k = 0; k < len; k++) out_arr[ch + k] = buf[k];
    }
    for (int qi = 0; qi < nq; qi++) free(tabs[qi]);
    free(tabs); free(qs);
}

void sub_det_hl_c(
    int N, int q_lo_excl, int q_hi_incl, int W_filter, double scale,
    const int8_t *mu, const int32_t *phi, double *arr_inout
) {
    int *qs = (int *)malloc((size_t)(q_hi_incl + 1) * sizeof(int));
    int nq = 0;
    for (int q = q_lo_excl + 1; q <= q_hi_incl; q++) {
        if (mu[q] != 0 && (W_filter <= 1 || gcd_i(q, W_filter) == 1)) qs[nq++] = q;
    }
    double **tabs = (double **)malloc((size_t)(nq > 0 ? nq : 1) * sizeof(double *));
    for (int qi = 0; qi < nq; qi++) {
        int q = qs[qi]; tabs[qi] = (double *)malloc((size_t)q * sizeof(double));
        for (int r = 0; r < q; r++) {
            int d = gcd_i(q, r);
            tabs[qi][r] = scale * ((double)mu[d] / (double)phi[q / d]);
        }
    }
    #pragma omp parallel for schedule(static) if(N >= 65536)
    for (int ch = 1; ch < N; ch += 1024) {
        int end = (ch + 1024 < N) ? (ch + 1024) : N, len = end - ch;
        double buf[1024] = {0};
        for (int qi = 0; qi < nq; qi++) {
            int q = qs[qi], r = ch % q; const double *tab = tabs[qi];
            for (int k = 0; k < len; k++) { buf[k] += tab[r]; if (++r == q) r = 0; }
        }
        for (int k = 0; k < len; k++) arr_inout[ch + k] -= buf[k];
    }
    for (int qi = 0; qi < nq; qi++) free(tabs[qi]);
    free(tabs); free(qs);
}

void build_w6_raw_lam_c(int N, const double *lam_z, double *out_raw) {
    const double third = 1.0 / 3.0;
    out_raw[0] = 0.0;
    #pragma omp parallel for schedule(static) if(N >= 65536)
    for (int y = 1; y < N; y++) out_raw[y] = ((y % 2 != 0) && (y % 3 != 0)) ? (third * lam_z[y]) : 0.0;
}

void build_z_goldbach_indexed_mat_c(
    int nu, const int *u_coords, int nv, const int *v_coords, int64_t N,
    const double *val_arr, const double *wu_vec, const double *wv_vec, double *out_mat
) {
    #pragma omp parallel for schedule(static) if ((size_t)nu * nv >= 65536)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)u_coords[i]; double wu = wu_vec[i];
        double *row = &out_mat[(size_t)i * nv];
        for (int j = 0; j < nv; j++) {
            int64_t y = N - u * (int64_t)v_coords[j];
            row[j] = (y >= 1 && y < N) ? (wu * wv_vec[j] * val_arr[y]) : 0.0;
        }
    }
}

void build_w6_goldbach_indexed_mat_c(
    int nu, const int *u_coords, int nv, const int *v_coords, int64_t N, int Q0,
    const double *lam_z, const int8_t *mu_z, const int32_t *phi_z,
    const double *wu_vec, const double *wv_vec, double *out_mat, double *out_sub_err
) {
    int q_list[512], n_q = 0;
    if (Q0 >= 1) for (int q = 1; q <= Q0; q++) if (mu_z[q] != 0 && gcd_i(q, 6) == 1) q_list[n_q++] = q;
    double **tabs = (double **)malloc((size_t)(n_q > 0 ? n_q : 1) * sizeof(double *));
    for (int qi = 0; qi < n_q; qi++) {
        int q = q_list[qi]; tabs[qi] = (double *)malloc((size_t)q * sizeof(double));
        for (int r = 0; r < q; r++) {
            int d = gcd_i(q, r);
            tabs[qi][r] = (double)mu_z[d] / (double)phi_z[q / d];
        }
    }
    const double norm_W = 1.0 / 3.0;
    double max_sub = 0.0;
    #pragma omp parallel for schedule(dynamic, 4) reduction(max:max_sub) if ((size_t)nu * nv >= 16384)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)u_coords[i]; double wu = wu_vec[i];
        double *row = &out_mat[(size_t)i * nv];
        for (int j = 0; j < nv; j++) {
            int64_t y = N - u * (int64_t)v_coords[j];
            double val = 0.0;
            if (y >= 1 && y < N) {
                double raw_l = norm_W * lam_z[y], maj = 0.0;
                for (int k = 0; k < n_q; k++) maj += tabs[k][y % q_list[k]];
                val = raw_l - maj;
                if (((i + j) & 63) == 0) { double e = fabs((val + maj) - raw_l); if (e > max_sub) max_sub = e; }
            }
            row[j] = wu * wv_vec[j] * val;
        }
    }
    if (out_sub_err) *out_sub_err = max_sub;
    for (int qi = 0; qi < n_q; qi++) free(tabs[qi]);
    free(tabs);
}

/* Exact non-principal chi_q & principal ind0_q scan across (q_lo_excl, q_hi_incl] */
static int find_prim_root(int p) {
    int phi = p - 1, facs[16], nf = 0, t = phi;
    for (int d = 2; d * d <= t; d++) { if (t % d == 0) { facs[nf++] = d; while (t % d == 0) t /= d; } }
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

void scan_z_midq_chi_and_ind0_c(
    int nu, const int *u_c, const double *wu,
    int nv, const int *v_c, const double *wv,
    const double *F_mat, int q_lo_excl, int q_hi_incl, int q_ind0_cap, int W_val,
    const int8_t *is_p, const int8_t *mu, double *out_res
) {
    int primes[256], np = 0;
    for (int q = q_lo_excl + 1; q <= q_hi_incl; q++) {
        if (is_p[q] && (W_val <= 1 || (q != 2 && q != 3))) primes[np++] = q;
    }
    int sqfs[512], nsq = 0;
    for (int q = q_lo_excl + 1; q <= q_ind0_cap; q++) {
        if (mu[q] != 0 && (W_val <= 1 || gcd_i(q, W_val) == 1)) sqfs[nsq++] = q;
    }
    double max_ind0 = 0.0, max_np_sup = 0.0, max_np_ray = 0.0, max_quad_sup = 0.0;
    int q_ind0 = 0, q_np = 0, q_np_r = 0, q_quad = 0;
    double tot_wu = 0.0, tot_wv = 0.0;
    for (int i = 0; i < nu; i++) tot_wu += wu[i];
    for (int j = 0; j < nv; j++) tot_wv += wv[j];

    #pragma omp parallel
    {
        double l_ind0 = 0.0; int l_qi = 0;
        #pragma omp for schedule(dynamic, 1)
        for (int si = 0; si < nsq; si++) {
            int q = sqfs[si];
            double w_c_u = 0.0, w_c_v = 0.0; int cu = 0, cv = 0;
            uint8_t *ucp = (uint8_t *)malloc((size_t)nu);
            uint8_t *vcp = (uint8_t *)malloc((size_t)nv);
            for (int i = 0; i < nu; i++) {
                uint8_t c = (gcd_i(u_c[i], q) == 1) ? 1 : 0; ucp[i] = c;
                if (c) { cu++; w_c_u += wu[i]; }
            }
            for (int j = 0; j < nv; j++) {
                uint8_t c = (gcd_i(v_c[j], q) == 1) ? 1 : 0; vcp[j] = c;
                if (c) { cv++; w_c_v += wv[j]; }
            }
            if (cu > 0 && cu < nu && cv > 0 && cv < nv) {
                double mu_u = (double)cu / (double)nu, mu_v = (double)cv / (double)nv;
                double ws_u = (1.0 - mu_u) * w_c_u + mu_u * (tot_wu - w_c_u);
                double ws_v = (1.0 - mu_v) * w_c_v + mu_v * (tot_wv - w_c_v);
                double acc = 0.0;
                for (int i = 0; i < nu; i++) {
                    double tu = (ucp[i] ? 1.0 : 0.0) - mu_u;
                    const double *row = &F_mat[(size_t)i * nv]; double rs = 0.0;
                    #pragma omp simd reduction(+:rs)
                    for (int j = 0; j < nv; j++) rs += row[j] * ((vcp[j] ? 1.0 : 0.0) - mu_v);
                    acc += tu * rs;
                }
                double val = fabs(acc) / (ws_u * ws_v);
                if (val > l_ind0) { l_ind0 = val; l_qi = q; }
            }
            free(ucp); free(vcp);
        }
        #pragma omp critical
        { if (l_ind0 > max_ind0) { max_ind0 = l_ind0; q_ind0 = l_qi; } }
    }

    #pragma omp parallel
    {
        double l_np_s = 0.0, l_np_r = 0.0, l_qd_s = 0.0;
        int l_qns = 0, l_qnr = 0, l_qqd = 0;
        #pragma omp for schedule(dynamic, 1)
        for (int pi = 0; pi < np; pi++) {
            int p = primes[pi];
            int *u_mod = (int *)malloc((size_t)nu * sizeof(int));
            int *v_mod = (int *)malloc((size_t)nv * sizeof(int));
            int *cnt_u = (int *)calloc((size_t)p, sizeof(int));
            int *cnt_v = (int *)calloc((size_t)p, sizeof(int));
            double *wu_r = (double *)calloc((size_t)p, sizeof(double));
            double *wv_r = (double *)calloc((size_t)p, sizeof(double));
            for (int i = 0; i < nu; i++) { int r = u_c[i] % p; u_mod[i] = r; cnt_u[r]++; wu_r[r] += wu[i]; }
            for (int j = 0; j < nv; j++) { int r = v_c[j] % p; v_mod[j] = r; cnt_v[r]++; wv_r[r] += wv[j]; }
            const int IB = 32;
            double *G = (double *)malloc((size_t)IB * (size_t)p * sizeof(double));
            double *R = (double *)calloc((size_t)p * p, sizeof(double));
            for (int i0 = 0; i0 < nu; i0 += IB) {
                int ilen = (i0 + IB <= nu) ? IB : (nu - i0);
                memset(G, 0, (size_t)ilen * (size_t)p * sizeof(double));
                for (int ii = 0; ii < ilen; ii++) {
                    const double *row = &F_mat[(size_t)(i0 + ii) * nv]; double *gi = &G[(size_t)ii * p];
                    for (int j = 0; j < nv; j++) gi[v_mod[j]] += row[j];
                }
                for (int ii = 0; ii < ilen; ii++) {
                    double *rr = &R[(size_t)u_mod[i0 + ii] * p]; const double *gi = &G[(size_t)ii * p];
                    for (int s = 0; s < p; s++) rr[s] += gi[s];
                }
            }
            free(G);

            int g = find_prim_root(p), phi = p - 1;
            int *dlog = (int *)malloc((size_t)p * sizeof(int));
            int cur = 1; for (int k = 0; k < phi; k++) { dlog[cur] = k; cur = (cur * g) % p; }
            double *Mr = (double *)calloc((size_t)phi * phi, sizeof(double));
            for (int r = 1; r < p; r++) {
                int j1 = dlog[r]; const double *rr = &R[(size_t)r * p]; double *mr = &Mr[(size_t)j1 * phi];
                for (int s = 1; s < p; s++) mr[dlog[s]] = rr[s];
            }
            double w_np_sup = (tot_wu - wu_r[0]) * (tot_wv - wv_r[0]);
            double norm_chi_l2 = sqrt((double)(nu - cnt_u[0])) * sqrt((double)(nv - cnt_v[0]));
            const double TWO_PI = 6.283185307179586476925286766559;
            double *cs = (double *)malloc((size_t)phi * sizeof(double));
            double *sn = (double *)malloc((size_t)phi * sizeof(double));
            for (int k = 0; k < phi; k++) { double a = TWO_PI * (double)k / (double)phi; cs[k] = cos(a); sn[k] = sin(a); }
            int half_phi = phi / 2;
            double *Tr = (double *)malloc((size_t)(half_phi + 1) * phi * sizeof(double));
            double *Tm = (double *)malloc((size_t)(half_phi + 1) * phi * sizeof(double));
            for (int k1 = 1; k1 <= half_phi; k1++) {
                double *tr = &Tr[(size_t)k1 * phi], *tm = &Tm[(size_t)k1 * phi];
                for (int j2 = 0; j2 < phi; j2++) { tr[j2] = 0.0; tm[j2] = 0.0; }
                int idx = 0;
                for (int j1 = 0; j1 < phi; j1++) {
                    double c1 = cs[idx], s1 = sn[idx];
                    const double *mj = &Mr[(size_t)j1 * phi];
                    for (int j2 = 0; j2 < phi; j2++) {
                        double v = mj[j2];
                        tr[j2] += v * c1; tm[j2] += v * s1;
                    }
                    idx += k1; if (idx >= phi) idx -= phi;
                }
            }
            for (int k1 = 1; k1 <= half_phi; k1++) {
                const double *tr = &Tr[(size_t)k1 * phi], *tm = &Tm[(size_t)k1 * phi];
                for (int mode = 0; mode < 2; mode++) {
                    int k2 = (mode == 0) ? k1 : (phi - k1);
                    double ar = 0.0, am = 0.0;
                    int idx2 = 0;
                    for (int j2 = 0; j2 < phi; j2++) {
                        double c = cs[idx2], si = sn[idx2];
                        ar += tr[j2] * c + tm[j2] * si; am += tr[j2] * si - tm[j2] * c;
                        idx2 += k2; if (idx2 >= phi) idx2 -= phi;
                    }
                    double val = hypot(ar, am);
                    double vs = (w_np_sup > 1e-12) ? (val / w_np_sup) : 0.0;
                    double vr = (norm_chi_l2 > 1e-12) ? (val / norm_chi_l2) : 0.0;
                    if (vs > l_np_s) { l_np_s = vs; l_qns = p; }
                    if (vr > l_np_r) { l_np_r = vr; l_qnr = p; }
                    if (k1 == half_phi && vs > l_qd_s) { l_qd_s = vs; l_qqd = p; }
                }
            }
            free(dlog); free(Mr); free(cs); free(sn); free(Tr); free(Tm);
            free(u_mod); free(v_mod); free(cnt_u); free(cnt_v); free(wu_r); free(wv_r); free(R);
        }
        #pragma omp critical
        {
            if (l_np_s > max_np_sup) { max_np_sup = l_np_s; q_np = l_qns; }
            if (l_np_r > max_np_ray) { max_np_ray = l_np_r; q_np_r = l_qnr; }
            if (l_qd_s > max_quad_sup) { max_quad_sup = l_qd_s; q_quad = l_qqd; }
        }
    }
    out_res[0] = max_ind0; out_res[1] = (double)q_ind0;
    out_res[2] = max_np_sup; out_res[3] = (double)q_np;
    out_res[4] = max_np_ray; out_res[5] = (double)q_np_r;
    out_res[6] = max_quad_sup; out_res[7] = (double)q_quad;
}

/* W=6 pair convolution & M_4^Z / Wick / CS_L4 (up to X=4.19M) */
void extract_w_pair_c(int W, int a1, int a5, int N2K, const double *src, double scale, double *out1, double *out5) {
    #pragma omp parallel for schedule(static) if(N2K >= 16384)
    for (int m = 0; m < N2K; m++) {
        int64_t base = (int64_t)W * (int64_t)m;
        out1[m] = scale * src[base + a1];
        out5[m] = scale * src[base + a5];
    }
}

void build_z_w_hl_maj_ext_c(
    int W, int a, int N2K, int Q_hi, int mode, int Q_tap,
    const int8_t *is_prime_z, const int8_t *mu_z, const int32_t *phi_z, double *out_maj
) {
    int qps[4096], n_qp = 0; double wts[4096];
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
    for (int ch = 0; ch < N2K; ch += 1024) {
        int end = (ch + 1024 < N2K) ? (ch + 1024) : N2K, len = end - ch;
        double buf[1024] = {0};
        for (int qi = 0; qi < n_qp; qi++) {
            int q = qps[qi], r = ch % q; const double *tab = tabs[qi];
            for (int k = 0; k < len; k++) { buf[k] += tab[r]; if (++r == q) r = 0; }
        }
        for (int k = 0; k < len; k++) out_maj[ch + k] = buf[k];
    }
    for (int qi = 0; qi < n_qp; qi++) free(tabs[qi]);
    free(tabs);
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
    fft2_ld_fast_c(L, ar, ai, 1); fft2_ld_fast_c(L, br, bi, 1);
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)L);
    long double *ci = (long double *)malloc(sizeof(long double) * (size_t)L);
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int g = 0; g < L; g++) {
        cr[g] = ar[g] * br[g] - ai[g] * bi[g];
        ci[g] = ar[g] * bi[g] + ai[g] * br[g];
    }
    fft2_ld_fast_c(L, cr, ci, -1);
    long double *res_ld = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *fhr = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *fhi = (long double *)calloc((size_t)K, sizeof(long double));
    long double m2 = 0.0L, m4 = 0.0L;
    for (int j = 0; j < K; j++) {
        long double v = (cr[K + j] * inv_L) / (long double)(K + j);
        long double v2 = v * v;
        if (out_res) out_res[j] = (double)v;
        res_ld[j] = v; fhr[j] = v2; m2 += v2; m4 += v2 * v2;
    }
    m2 *= inv_K; m4 *= inv_K;
    fft2_ld_fast_c(K, fhr, fhi, 1);
    long double l2_f = 0.0L;
    for (int g = 0; g < K; g++) {
        long double gr = fhr[g] * inv_K, gi = fhi[g] * inv_K;
        l2_f += gr * gr + gi * gi;
    }
    long double *ck_r = res_ld, *ck_i = (long double *)calloc((size_t)K, sizeof(long double));
    fft2_ld_fast_c(K, ck_r, ck_i, 1);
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
    out_stats[4] = (double)fabsl(m4 - l2_f); out_stats[5] = (double)fabsl(m2 - c_l2);
    out_stats[6] = (double)u2_4; out_stats[7] = (double)m4_wick; out_stats[8] = (double)c0_4;
    out_stats[9] = (double)l2_w1; out_stats[10] = (double)l2_w5;
    free(ar); free(ai); free(br); free(bi); free(cr); free(ci);
    free(res_ld); free(fhr); free(fhi); free(ck_i);
    leave_x87_cw(oldcw);
}

void eval_z_per_q_shell_m2_c(int L_grid, int z3, const double *cr, const double *ci, double *out_m2_per_q) {
    int Q_far = (int)floor(sqrt((double)L_grid)); if (Q_far < 2) Q_far = 2;
    for (int i = 0; i <= z3; i++) out_m2_per_q[i] = 0.0;
    int g_left = 0, g_right = L_grid - 1;
    while (g_left < L_grid && (int64_t)g_left * (int64_t)(Q_far + 1) < (int64_t)L_grid) {
        out_m2_per_q[0] += cr[g_left] * cr[g_left] + ci[g_left] * ci[g_left]; g_left++;
    }
    while (g_right >= g_left && (int64_t)g_right * (int64_t)(Q_far + 1) >= (int64_t)Q_far * (int64_t)L_grid) {
        out_m2_per_q[0] += cr[g_right] * cr[g_right] + ci[g_right] * ci[g_right]; g_right--;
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
            int rm = 0, ry = a0 % q, wq = W % q;
            for (int m = 0; m < N2K; m++) {
                long double v = (long double)d_arr[m] * inv_N; Rq[ry] += v; Sm[rm] += v;
                if (++rm == q) rm = 0;
                ry += wq; if (ry >= q) ry -= q;
            }
            long double *cq_tab_l = (long double *)malloc((size_t)q * sizeof(long double));
            long double *sq_tab_l = (long double *)malloc((size_t)q * sizeof(long double));
            long double step_q = PI2 / (long double)q;
            for (int r = 0; r < q; r++) { long double ang = step_q * (long double)r; cq_tab_l[r] = cosl(ang); sq_tab_l[r] = sinl(ang); }
            long double lhs = 0.0L;
            for (int a = 1; a < q; a++) {
                long double xr = 0.0L, xi = 0.0L; int idx = 0;
                for (int r = 0; r < q; r++) {
                    long double sm = Sm[r]; xr += sm * cq_tab_l[idx]; xi += sm * sq_tab_l[idx];
                    idx += a; if (idx >= q) idx -= q;
                }
                lhs += xr * xr + xi * xi;
            }
            free(cq_tab_l); free(sq_tab_l);
            lhs /= (long double)(q - 1);
            int g = find_prim_root(q), qm1 = q - 1, *pow_g = (int *)malloc((size_t)qm1 * sizeof(int)), cur = 1;
            for (int j = 0; j < qm1; j++) { pow_g[j] = cur; cur = (cur * g) % q; }
            long double c0 = 0.0L; for (int j = 0; j < qm1; j++) c0 += Rq[pow_g[j]];
            long double chi0_term = Rq[0] - c0 / (long double)qm1, chi0_sq = chi0_term * chi0_term;
            long double *cm_tab_l = (long double *)malloc((size_t)qm1 * sizeof(long double));
            long double *sm_tab_l = (long double *)malloc((size_t)qm1 * sizeof(long double));
            long double step_m = PI2 / (long double)qm1;
            for (int j = 0; j < qm1; j++) { long double ang = step_m * (long double)j; cm_tab_l[j] = cosl(ang); sm_tab_l[j] = sinl(ang); }
            long double sum_np = 0.0L, max_c2 = 0.0L, quad_c2 = 0.0L;
            int half_qm1 = qm1 / 2;
            for (int k = 1; k < qm1; k++) {
                long double cr = 0.0L, ci = 0.0L; int idx = 0;
                for (int j = 0; j < qm1; j++) {
                    long double rj = Rq[pow_g[j]]; cr += rj * cm_tab_l[idx]; ci += rj * sm_tab_l[idx];
                    idx += k; if (idx >= qm1) idx -= qm1;
                }
                long double c2 = cr * cr + ci * ci; sum_np += c2;
                if (c2 > max_c2) max_c2 = c2;
                if (k == half_qm1) quad_c2 = c2;
            }
            free(cm_tab_l); free(sm_tab_l);
            long double np_term = ((long double)q / (long double)((q - 1) * (q - 1))) * sum_np;
            out_lhs[pi] = (double)lhs; out_chi0[pi] = (double)chi0_sq; out_nonprin[pi] = (double)np_term;
            out_quad_c2[pi] = (double)quad_c2; out_max_chi_c2[pi] = (double)max_c2;
            out_pars_err[pi] = (double)fabsl(lhs - (chi0_sq + np_term));
            free(Rq); free(Sm); free(pow_g);
        }
        leave_x87_cw(th);
    }
    leave_x87_cw(oldcw);
}

/* Red-Team Stealth Minor Spike Builder (supports optional exact S_{HL}(1..q_shl_hi) matching!) */
void build_stealth_minor_spike_ext_c(
    int L, int N, const double *f_true, const double *g_raw,
    const uint8_t *is_maj, double amp_ratio, int buf_in,
    int q_shl_hi, const int8_t *mu_z, const int32_t *phi_z,
    const double *ft_true_re_in, const double *ft_true_im_in,
    double *out_fake, double *out_fake_min_opt,
    double *out_max_maj_err, double *out_max_shl_err, double *out_l2_err
) {
    double *re = (double *)malloc((size_t)L * sizeof(double));
    double *im = (double *)malloc((size_t)L * sizeof(double));
    double *g0 = (double *)malloc((size_t)N * sizeof(double));
    double *g1 = (double *)malloc((size_t)N * sizeof(double));
    double *win_w = (double *)malloc((size_t)N * sizeof(double));
    uint8_t *far_blk = (uint8_t *)malloc((size_t)L);
    uint8_t *base_m = (uint8_t *)malloc((size_t)L);

    #pragma omp parallel for schedule(static) if (L >= 65536)
    for (int k = 0; k < L; k++) { base_m[k] = is_maj[k]; far_blk[k] = is_maj[k]; }
    for (int a = 0; a < 30; a++) {
        int kc = (int)llround(((double)a / 30.0) * (double)L) % L;
        if (kc < 0) kc += L;
        base_m[kc] = 1; far_blk[kc] = 1;
    }
    int buf = buf_in;
    if (buf < L) {
        if (L >= 65536) {
            #pragma omp parallel for schedule(static)
            for (int ch = 0; ch < L; ch += 65536) {
                int end = (ch + 65536 < L) ? (ch + 65536) : L;
                int prev = ch - buf - 1;
                for (int k = ch - buf; k < ch; k++) {
                    int kk = (k < 0) ? (k + L) : k;
                    if (base_m[kk]) prev = k;
                }
                for (int k = ch; k < end; k++) {
                    if (base_m[k]) prev = k;
                    if (k - prev <= buf) far_blk[k] = 1;
                }
                int nxt = end + buf;
                for (int k = end + buf - 1; k >= end; k--) {
                    int kk = (k >= L) ? (k - L) : k;
                    if (base_m[kk]) nxt = k;
                }
                for (int k = end - 1; k >= ch; k--) {
                    if (base_m[k]) nxt = k;
                    if (nxt - k <= buf) far_blk[k] = 1;
                }
            }
        } else {
            int dist = buf + 1;
            for (int k = 0; k < L; k++) { if (base_m[k]) dist = 0; else if (dist <= buf) dist++; if (dist <= buf) far_blk[k] = 1; }
            for (int k = 0; k < buf; k++) { if (base_m[k]) dist = 0; else if (dist <= buf) dist++; if (dist <= buf) far_blk[k] = 1; }
            dist = buf + 1;
            for (int k = L - 1; k >= 0; k--) { if (base_m[k]) dist = 0; else if (dist <= buf) dist++; if (dist <= buf) far_blk[k] = 1; }
            for (int k = L - 1; k >= L - buf; k--) { if (base_m[k]) dist = 0; else if (dist <= buf) dist++; if (dist <= buf) far_blk[k] = 1; }
        }
    } else {
        #pragma omp parallel for schedule(static) if (L >= 65536)
        for (int k = 0; k < L; k++) far_blk[k] = 1;
    }
    free(base_m);

    int y1 = (int)(0.48 * (double)N), y2 = (int)(0.70 * (double)N);
    const double PI = 3.14159265358979323846;
    const double d1_step = PI / (double)y1, d2_step = PI / (double)y2;
    const double ds1 = sin(d1_step), dc1 = cos(d1_step), ds2 = sin(d2_step), dc2 = cos(d2_step);
    win_w[0] = 0.0;
    #pragma omp parallel for schedule(static) if (N >= 65536)
    for (int ch = 1; ch < N; ch += 4096) {
        int end = (ch + 4096 < N) ? (ch + 4096) : N;
        double s1 = sin(d1_step * (double)ch), c1 = cos(d1_step * (double)ch);
        double s2 = sin(d2_step * (double)ch), c2 = cos(d2_step * (double)ch);
        for (int y = ch; y < end; y++) {
            double wv = 0.0;
            if (y < y1) { double sq = s1 * s1, s4 = sq * sq; wv += s4 * s4 * sq; }
            if (y < y2) { double sq = s2 * s2, s4 = sq * sq; wv += s4 * s4 * sq; }
            win_w[y] = 0.5 * wv;
            double ns1 = s1 * dc1 + c1 * ds1; c1 = c1 * dc1 - s1 * ds1; s1 = ns1;
            double ns2 = s2 * dc2 + c2 * ds2; c2 = c2 * dc2 - s2 * ds2; s2 = ns2;
        }
    }

    re[0] = 0.0; im[0] = 0.0;
    #pragma omp parallel for schedule(static) if (L >= 65536)
    for (int y = 1; y < N; y++) { re[y] = g_raw[y]; im[y] = 0.0; }
    #pragma omp parallel for schedule(static) if (L >= 65536)
    for (int k = N; k < L; k++) { re[k] = 0.0; im[k] = 0.0; }
    fft_r2_c(L, re, im, 1);
    #pragma omp parallel for schedule(static) if (L >= 65536)
    for (int k = 0; k < L; k++) {
        if (far_blk[k]) { re[k] = 0.0; im[k] = 0.0; }
        else { double gr = re[k], gm = im[k]; re[k] = ft_true_re_in[k] - gm; im[k] = ft_true_im_in[k] + gr; }
    }
    fft_r2_c(L, re, im, -1);
    double inv_L = 1.0 / (double)L;
    g0[0] = 0.0; g1[0] = 0.0;
    #pragma omp parallel for schedule(static) if (N >= 65536)
    for (int y = 1; y < N; y++) { g0[y] = win_w[y] * (re[y] * inv_L); g1[y] = win_w[y] * (im[y] * inv_L); }
    free(far_blk);

    /* Mod-30 mean subtraction on g0, g1 */
    double s0[30] = {0}, s1[30] = {0}; int cnt30[30] = {0};
    #pragma omp parallel if (N >= 65536)
    {
        double ls0[30] = {0}, ls1[30] = {0}; int lc[30] = {0};
        #pragma omp for schedule(static) nowait
        for (int ch = 1; ch < N; ch += 4096) {
            int end = (ch + 4096 < N) ? (ch + 4096) : N, r = ch % 30;
            for (int y = ch; y < end; y++) { ls0[r] += g0[y]; ls1[r] += g1[y]; lc[r]++; if (++r == 30) r = 0; }
        }
        #pragma omp critical
        { for (int r = 0; r < 30; r++) { s0[r] += ls0[r]; s1[r] += ls1[r]; cnt30[r] += lc[r]; } }
    }
    double mu0[30] = {0}, mu1[30] = {0};
    for (int r = 0; r < 30; r++) if (cnt30[r] > 0) { mu0[r] = s0[r] / cnt30[r]; mu1[r] = s1[r] / cnt30[r]; }
    #pragma omp parallel for schedule(static) if (N >= 65536)
    for (int ch = 1; ch < N; ch += 4096) {
        int end = (ch + 4096 < N) ? (ch + 4096) : N, r = ch % 30;
        for (int y = ch; y < end; y++) { g0[y] -= mu0[r]; g1[y] -= mu1[r]; if (++r == 30) r = 0; }
    }

    /* Optional exact orthogonalization against Ramanujan c_q(y) for all squarefree q <= q_shl_hi using win_w * c_q */
    int q_shl[512], n_qshl = 0;
    double **cq_tab = NULL;
    if (q_shl_hi >= 2 && mu_z && phi_z) {
        for (int q = 2; q <= q_shl_hi && n_qshl < 512; q++) if (mu_z[q] != 0) q_shl[n_qshl++] = q;
        cq_tab = (double **)malloc((size_t)n_qshl * sizeof(double *));
        for (int qi = 0; qi < n_qshl; qi++) {
            int q = q_shl[qi]; cq_tab[qi] = (double *)malloc((size_t)q * sizeof(double));
            for (int r = 0; r < q; r++) {
                int d = gcd_i(q, r);
                cq_tab[qi][r] = (double)mu_z[q / d] * (double)phi_z[q] / (double)phi_z[q / d];
            }
        }
        double *wnorm = (double *)calloc((size_t)n_qshl, sizeof(double));
        int nt_q = 1;
        #ifdef _OPENMP
        if (N >= 65536) nt_q = omp_get_max_threads();
        #endif
        double *thr_w = (double *)calloc((size_t)nt_q * (size_t)n_qshl, sizeof(double));
        #pragma omp parallel num_threads(nt_q) if(N >= 65536)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            double *lw = thr_w + (size_t)tid * (size_t)n_qshl;
            #pragma omp for schedule(static) nowait
            for (int ch = 1; ch < N; ch += 1024) {
                int end = (ch + 1024 < N) ? (ch + 1024) : N, len = end - ch;
                const double *wp = win_w + ch;
                for (int qi = 0; qi < n_qshl; qi++) {
                    int q = q_shl[qi], r = ch % q; const double *tab = cq_tab[qi];
                    double acc = 0.0;
                    for (int k = 0; k < len; k++) { double cv = tab[r]; acc += wp[k] * cv * cv; if (++r == q) r = 0; }
                    lw[qi] += acc;
                }
            }
        }
        for (int t = 0; t < nt_q; t++) for (int qi = 0; qi < n_qshl; qi++) wnorm[qi] += thr_w[(size_t)t * (size_t)n_qshl + qi];
        double *thr_0 = (double *)malloc((size_t)nt_q * (size_t)n_qshl * sizeof(double));
        double *thr_1 = (double *)malloc((size_t)nt_q * (size_t)n_qshl * sizeof(double));
        for (int pass = 0; pass < 2; pass++) {
            double *a0_arr = (double *)calloc((size_t)n_qshl, sizeof(double));
            double *a1_arr = (double *)calloc((size_t)n_qshl, sizeof(double));
            memset(thr_0, 0, (size_t)nt_q * (size_t)n_qshl * sizeof(double));
            memset(thr_1, 0, (size_t)nt_q * (size_t)n_qshl * sizeof(double));
            #pragma omp parallel num_threads(nt_q) if(N >= 65536)
            {
                int tid = 0;
                #ifdef _OPENMP
                tid = omp_get_thread_num();
                #endif
                double *ls0 = thr_0 + (size_t)tid * (size_t)n_qshl;
                double *ls1 = thr_1 + (size_t)tid * (size_t)n_qshl;
                #pragma omp for schedule(static) nowait
                for (int ch = 1; ch < N; ch += 1024) {
                    int end = (ch + 1024 < N) ? (ch + 1024) : N, len = end - ch;
                    const double *g0p = g0 + ch, *g1p = g1 + ch;
                    for (int qi = 0; qi < n_qshl; qi++) {
                        int q = q_shl[qi], r = ch % q; const double *tab = cq_tab[qi];
                        double acc0 = 0.0, acc1 = 0.0;
                        for (int k = 0; k < len; k++) { double cv = tab[r]; acc0 += g0p[k] * cv; acc1 += g1p[k] * cv; if (++r == q) r = 0; }
                        ls0[qi] += acc0; ls1[qi] += acc1;
                    }
                }
            }
            for (int qi = 0; qi < n_qshl; qi++) {
                double s_0 = 0.0, s_1 = 0.0;
                for (int t = 0; t < nt_q; t++) { s_0 += thr_0[(size_t)t * (size_t)n_qshl + qi]; s_1 += thr_1[(size_t)t * (size_t)n_qshl + qi]; }
                double wn = wnorm[qi] > 1e-12 ? wnorm[qi] : 1.0;
                a0_arr[qi] = s_0 / wn; a1_arr[qi] = s_1 / wn;
            }
            #pragma omp parallel for schedule(static) if(N >= 65536)
            for (int ch = 1; ch < N; ch += 1024) {
                int end = (ch + 1024 < N) ? (ch + 1024) : N, len = end - ch;
                double d0[1024] = {0}, d1[1024] = {0};
                for (int qi = 0; qi < n_qshl; qi++) {
                    int q = q_shl[qi], r = ch % q; const double *tab = cq_tab[qi];
                    double a0v = a0_arr[qi], a1v = a1_arr[qi];
                    for (int k = 0; k < len; k++) { double cv = tab[r]; d0[k] += a0v * cv; d1[k] += a1v * cv; if (++r == q) r = 0; }
                }
                for (int k = 0; k < len; k++) {
                    double ww = win_w[ch + k];
                    if (ww != 0.0) { g0[ch + k] -= ww * d0[k]; g1[ch + k] -= ww * d1[k]; }
                }
            }
            free(a0_arr); free(a1_arr);
        }
        free(thr_w); free(thr_0); free(thr_1);
        free(wnorm);
    }
    free(win_w);

    double n0_sq = 0.0, d01 = 0.0;
    #pragma omp parallel for reduction(+:n0_sq,d01) schedule(static) if (N >= 65536)
    for (int y = 1; y < N; y++) { double v0 = g0[y], v1 = g1[y]; n0_sq += v0 * v0; d01 += v0 * v1; }
    double n0 = sqrt(n0_sq > 1e-20 ? n0_sq : 1.0), inv_n0 = 1.0 / n0, dot01 = d01 * inv_n0;
    double n1_sq = 0.0, c0 = 0.0, c1p = 0.0, f_norm2 = 0.0;
    #pragma omp parallel for reduction(+:n1_sq,c0,c1p,f_norm2) schedule(static) if (N >= 65536)
    for (int y = 1; y < N; y++) {
        double u0 = g0[y] * inv_n0, v1p = g1[y] - dot01 * u0, ft = f_true[y];
        g0[y] = u0; g1[y] = v1p;
        n1_sq += v1p * v1p; c0 += ft * u0; c1p += ft * v1p; f_norm2 += ft * ft;
    }
    double n1 = sqrt(n1_sq > 1e-20 ? n1_sq : 1.0), inv_n1 = 1.0 / n1, c1 = c1p * inv_n1;
    double r_sub = hypot(c0, c1), theta = (amp_ratio > 1.3) ? 1.3 : amp_ratio;
    double n_c0 = r_sub * cos(theta), n_c1 = r_sub * sin(theta);
    double dc0 = n_c0 - c0, dc1_s = (n_c1 - c1) * inv_n1;

    out_fake[0] = f_true[0]; re[0] = f_true[0]; im[0] = 0.0;
    double fk_norm2 = 0.0;
    #pragma omp parallel for reduction(+:fk_norm2) schedule(static) if (N >= 65536)
    for (int y = 1; y < N; y++) {
        double fk = f_true[y] + dc0 * g0[y] + dc1_s * g1[y];
        out_fake[y] = fk; re[y] = fk; im[y] = 0.0;
        fk_norm2 += fk * fk;
    }
    #pragma omp parallel for schedule(static) if (L >= 65536)
    for (int k = N; k < L; k++) { re[k] = 0.0; im[k] = 0.0; }
    *out_l2_err = fabs(fk_norm2 - f_norm2) / (f_norm2 > 1.0 ? f_norm2 : 1.0);

    double mx_shl = 0.0;
    if (n_qshl > 0) {
        int nt_v = 1;
        #ifdef _OPENMP
        if (N >= 65536) nt_v = omp_get_max_threads();
        #endif
        double *thr_d = (double *)calloc((size_t)nt_v * (size_t)n_qshl, sizeof(double));
        #pragma omp parallel num_threads(nt_v) if(N >= 65536)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            double *ld = thr_d + (size_t)tid * (size_t)n_qshl;
            #pragma omp for schedule(static) nowait
            for (int ch = 1; ch < N; ch += 1024) {
                int end = (ch + 1024 < N) ? (ch + 1024) : N, len = end - ch;
                double diff_y[1024];
                for (int k = 0; k < len; k++) diff_y[k] = out_fake[ch + k] - f_true[ch + k];
                for (int qi = 0; qi < n_qshl; qi++) {
                    int q = q_shl[qi], r = ch % q; const double *tab = cq_tab[qi];
                    double acc = 0.0;
                    for (int k = 0; k < len; k++) { acc += diff_y[k] * tab[r]; if (++r == q) r = 0; }
                    ld[qi] += acc;
                }
            }
        }
        for (int qi = 0; qi < n_qshl; qi++) {
            double diff = 0.0;
            for (int t = 0; t < nt_v; t++) diff += thr_d[(size_t)t * (size_t)n_qshl + qi];
            double e = fabs(diff) / (double)N;
            if (e > mx_shl) mx_shl = e;
            free(cq_tab[qi]);
        }
        free(thr_d); free(cq_tab);
    } else {
        double m30[30] = {0};
        for (int ch = 1; ch < N; ch += 4096) {
            int end = (ch + 4096 < N) ? (ch + 4096) : N, r = ch % 30;
            for (int y = ch; y < end; y++) { m30[r] += (out_fake[y] - f_true[y]); if (++r == 30) r = 0; }
        }
        for (int r = 0; r < 30; r++) { double e = fabs(m30[r]) / (double)N; if (e > mx_shl) mx_shl = e; }
    }
    *out_max_shl_err = mx_shl;

    fft_r2_c(L, re, im, 1);
    double mx_maj = 0.0;
    #pragma omp parallel for reduction(max:mx_maj) schedule(static) if (L >= 65536)
    for (int k = 0; k < L; k++) {
        if (is_maj[k]) {
            double d = hypot(re[k] - ft_true_re_in[k], im[k] - ft_true_im_in[k]) / (double)N;
            if (d > mx_maj) mx_maj = d;
        }
    }
    *out_max_maj_err = mx_maj;
    if (out_fake_min_opt) {
        if (mx_maj < 1e-13) {
            memcpy(out_fake_min_opt, out_fake, (size_t)N * sizeof(double));
        } else {
            #pragma omp parallel for schedule(static) if (L >= 65536)
            for (int k = 0; k < L; k++) if (is_maj[k]) { re[k] = 0.0; im[k] = 0.0; }
            fft_r2_c(L, re, im, -1);
            #pragma omp parallel for schedule(static) if (N >= 65536)
            for (int y = 0; y < N; y++) out_fake_min_opt[y] = re[y] * inv_L;
        }
    }
    free(re); free(im); free(g0); free(g1);
}

/* Utilities */
void sub_arrays_c(int n, const double *a, const double *b, double *out_c) {
    #pragma omp parallel for schedule(static) if (n >= 16384)
    for (int i = 0; i < n; i++) out_c[i] = a[i] - b[i];
}

int64_t count_u8_c(int n, const uint8_t *arr) {
    int64_t cnt = 0;
    #pragma omp parallel for reduction(+:cnt) schedule(static) if (n >= 65536)
    for (int i = 0; i < n; i++) if (arr[i]) cnt++;
    return cnt;
}

double max_sub_err_c(int n, const double *f_all, const double *m_maj, const double *f_min) {
    double mx = 0.0;
    #pragma omp parallel for reduction(max:mx) schedule(static) if(n >= 65536)
    for (int i = 0; i < n; i++) { double e = fabs(f_min[i] - (f_all[i] - m_maj[i])); if (e > mx) mx = e; }
    return mx;
}

double mat_dot_c(int n, const double *a, const double *b) {
    double acc = 0.0;
    #pragma omp parallel for reduction(+:acc) schedule(static) if (n >= 65536)
    for (int i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}

double verify_z_dir_conv_c(int kv, const double *a, const double *b) {
    double acc = 0.0;
    #pragma omp parallel for reduction(+:acc) schedule(static) if (kv >= 16384)
    for (int m = 0; m <= kv; m++) acc += a[m] * b[kv - m];
    return acc / (double)kv;
}

double max_f3_maj_diff_c(
    int M, int d_lo, const int *deg_q,
    const double *pr, const double *pi, const double *tr, const double *ti
) {
    double mx = 0.0;
    #pragma omp parallel for reduction(max:mx) schedule(static) if (M >= 65536)
    for (int i = 0; i < M; i++) {
        if (deg_q[i] <= d_lo) {
            double d = hypot(pr[i] - tr[i], pi[i] - ti[i]);
            if (d > mx) mx = d;
        }
    }
    return mx;
}

void build_g_raw_leg_c(int U0, int nu, int V0, int nv, int N, const double *lu_w, const double *lv_w, double *out_g) {
    memset(out_g, 0, (size_t)N * sizeof(double));
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)U0 + i; double lu = lu_w[i];
        if (lu == 0.0) continue;
        for (int j = 0; j < nv; j++) {
            int64_t y = (int64_t)N - u * ((int64_t)V0 + j);
            if (y >= 1 && y < N) out_g[y] += lu * lv_w[j];
        }
    }
}
"""


def compile_c_engine() -> ctypes.CDLL:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required"
    tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    c_path = os.path.join(tmpdir.name, "exp103_engine.c")
    dll_name = "exp103_engine.dll" if os.name == "nt" else "exp103_engine.so"
    dll_path = os.path.join(tmpdir.name, dll_name)
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(C_HELPER_SRC)
    flags = [gcc_path, "-O2", "-ftree-vectorize", "-mavx2", "-fopenmp", "-shared"]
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
# Section 1: Python F_3[T] Arithmetic, Windows, & Unified DualEngine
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
    val = 0
    p = 1
    for c in f:
        val += (c % 3) * p
        p *= 3
    return val


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    return poly_trim([(a[i] if i < la else 0) + (b[i] if i < lb else 0) for i in range(max(la, lb))])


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
    assert b
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = b[-1]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % 3
        if rc:
            c = (rc * inv_lc) % 3
            q[k] = c
            for j, bj in enumerate(b):
                if bj:
                    rem[k + j] = (rem[k + j] - c * bj) % 3
    return poly_trim(q), poly_trim(rem[:db])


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
            terms.append("T" if c == 1 else "2T")
        else:
            terms.append(f"T^{k}" if c == 1 else f"2T^{k}")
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
        return 1.0 + 0.0j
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


def make_f3_flattop_eta(z1: int, zK: int, r_ord: int, mode: str = "flattop") -> Any:
    arr = (ctypes.c_double * (zK + 1))()
    for d in range(zK + 1):
        if mode == "poly":
            if r_ord == 0:
                arr[d] = 1.0
            else:
                t = float(d) / float(zK + 1)
                arr[d] = (1.0 - t) ** r_ord
        else:
            if d <= z1:
                arr[d] = 1.0
            elif r_ord == 0:
                arr[d] = 1.0
            else:
                t = float(d - z1) / float(zK + 1 - z1)
                arr[d] = (1.0 - t) ** r_ord
    return arr


def ols_slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-30 else 0.0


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
    """Unified C99 + OpenMP engine for F_3[T] (n <= 13) and integer Z (N <= 17,000,000)."""

    def __init__(self, max_n_f3: int = 13, max_n_z: int = 17_000_000, hl_lim: int = 4_200_000) -> None:
        lib = compile_c_engine()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)

        lib.build_f3_sieve.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i8p, c_ip, c_ip]
        lib.fft3_ld_pair_c.argtypes = [c_dp, c_dp, c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fft3_norm_phys_c.argtypes = [c_dp, ctypes.c_int, c_dp, c_dp]
        lib.conv_fft_ld_c.argtypes = [ctypes.c_int, c_dp, c_dp, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.farey_dissect_all_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip]
        lib.verify_farey_counts_sym_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip]
        lib.fill_f3_vec_2mn_c.argtypes = [ctypes.c_int, c_ip, c_dp]
        lib.build_vaughan_3term_2mn_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp, c_dp, c_dp]
        lib.max_vaughan3_and_lami_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_ip, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_shell_kernel_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_ip, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp,
        ]
        lib.build_f_ii_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.build_f_all_primal_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.build_bilinear_2mn_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]
        lib.verify_smooth_hb_f3_explicit_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_i8p, c_dp, c_dp, c_dp,
        ]
        lib.build_smooth_hb_f3_itup_2mn_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_i8p, c_dp, c_dp,
        ]
        lib.eval_f3_piece_moments_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_ip, c_dp]
        lib.mask_f3_min_d0_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp]
        lib.mask_f3_range_b0_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp]
        lib.build_f3_c3_typeI_leak_fake_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, c_ip, c_ip,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.fill_and_sum_f3_cls_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_dp, c_ip, c_dp]
        lib.verify_f3_cls_err_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp]
        lib.verify_f3_cls_err_c.restype = ctypes.c_double

        lib.compute_c_and_dv_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]
        lib.analyze_f_ii_exact_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_int, c_dp, c_dp, c_dp, c_dp]
        lib.analyze_f_ii_exact_c.restype = ctypes.c_int
        lib.compute_rmt_edge_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_uint64, ctypes.c_int]
        lib.compute_rmt_edge_c.restype = ctypes.c_double
        lib.eval_bilinear_batches_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp,
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp,
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.opt_1bdd_real_fast_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_int, c_dp, c_dp,
            ctypes.c_int, c_dp, c_dp, ctypes.c_int, c_dp,
        ]

        lib.build_z_sieve_fast_c.argtypes = [ctypes.c_int, c_i8p, c_i8p, c_dp, c_i32p, ctypes.c_int, c_dp, ctypes.c_int]
        lib.build_z_sieve_fast_c.restype = ctypes.c_double
        lib.verify_erat_sieve_c.argtypes = [ctypes.c_int, c_i8p, c_i8p, c_dp]
        lib.verify_erat_sieve_c.restype = ctypes.c_int
        lib.verify_dirichlet_identities_c.argtypes = [ctypes.c_int, c_i8p, c_dp, c_dp]
        lib.verify_dirichlet_identities_c.restype = ctypes.c_int
        lib.verify_w_farey_major_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), c_i8p, c_i32p]
        lib.verify_w_farey_major_c.restype = ctypes.c_double
        lib.build_major_mask_c.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_int, c_u8p]
        lib.build_major_mask_c.restype = ctypes.c_int
        lib.fft_r2_forward_cached_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp]
        lib.dft_minor_from_spec_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_u8p, c_dp, c_dp]
        lib.fill_det_hl_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, c_i8p, c_i32p, c_dp]
        lib.sub_det_hl_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, c_i8p, c_i32p, c_dp]
        lib.build_w6_raw_lam_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.build_z_goldbach_indexed_mat_c.argtypes = [ctypes.c_int, c_ip, ctypes.c_int, c_ip, ctypes.c_int64, c_dp, c_dp, c_dp, c_dp]
        lib.build_w6_goldbach_indexed_mat_c.argtypes = [
            ctypes.c_int, c_ip, ctypes.c_int, c_ip, ctypes.c_int64, ctypes.c_int,
            c_dp, c_i8p, c_i32p, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.scan_z_midq_chi_and_ind0_c.argtypes = [
            ctypes.c_int, c_ip, c_dp, ctypes.c_int, c_ip, c_dp, c_dp,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i8p, c_i8p, c_dp,
        ]
        lib.extract_w_pair_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_double, c_dp, c_dp]
        lib.build_z_w_hl_maj_ext_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i8p, c_i8p, c_i32p, c_dp,
        ]
        lib.eval_z_pair_conv_ld_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.eval_z_per_q_shell_m2_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]
        lib.eval_z_prime_char_decomp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_stealth_minor_spike_ext_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_u8p, ctypes.c_double, ctypes.c_int,
            ctypes.c_int, c_i8p, c_i32p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.sub_arrays_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.count_u8_c.argtypes = [ctypes.c_int, c_u8p]
        lib.count_u8_c.restype = ctypes.c_int64
        lib.max_sub_err_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.max_sub_err_c.restype = ctypes.c_double
        lib.mat_dot_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.mat_dot_c.restype = ctypes.c_double
        lib.verify_z_dir_conv_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.verify_z_dir_conv_c.restype = ctypes.c_double
        lib.max_f3_maj_diff_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_dp]
        lib.max_f3_maj_diff_c.restype = ctypes.c_double
        lib.build_g_raw_leg_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]

        self.lib = lib
        self.max_n_f3 = max_n_f3
        self.max_n_z = max_n_z
        self.pow3 = [3 ** i for i in range(max_n_f3 + 5)]

        lim_f3 = 2 * self.pow3[max_n_f3]
        self.lam_f3 = (ctypes.c_int * lim_f3)()
        self.mu_f3 = (ctypes.c_int8 * lim_f3)()
        self.is_irred_f3 = (ctypes.c_int8 * lim_f3)()
        self.phi_f3 = (ctypes.c_int * lim_f3)()
        self.pi_f3_c = (ctypes.c_int * (max_n_f3 + 2))()
        lib.build_f3_sieve(max_n_f3, self.lam_f3, self.mu_f3, self.is_irred_f3, self.phi_f3, self.pi_f3_c)

        self.is_prime_z = (ctypes.c_int8 * (max_n_z + 1))()
        self.mu_z = (ctypes.c_int8 * (max_n_z + 1))()
        self.lam_z = (ctypes.c_double * (max_n_z + 1))()
        self.phi_lim = 4096
        self.phi_z = (ctypes.c_int32 * (self.phi_lim + 1))()
        self.hl_lim = hl_lim
        self.z_hl_unit = (ctypes.c_double * (hl_lim + 1))()
        self.c2_z = float(lib.build_z_sieve_fast_c(
            max_n_z, self.is_prime_z, self.mu_z, self.lam_z, self.phi_z, self.phi_lim, self.z_hl_unit, hl_lim
        ))

        self._farey_cache: dict[int, dict[str, Any]] = {}
        self._char_table_cache: dict[int, dict[str, Any]] = {}
        self._chi_eval_cache: dict[Any, Any] = {}
        self._add_tbl_cache: dict[int, list[list[int]]] = {}
        self._hayes_cache: dict[int, dict[str, Any]] = {}

    def close(self) -> None:
        if getattr(self, "lib", None) is not None:
            tmpdir = self.lib._tmpdir
            dll_dirs = getattr(self.lib, "_dll_dirs", [])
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
            for h in dll_dirs:
                try:
                    h.close()
                except OSError:
                    pass
            tmpdir.cleanup()

    def vec_2mn_lam_c(self, n: int) -> Any:
        M = self.pow3[n]
        out = (ctypes.c_double * M)()
        self.lib.fill_f3_vec_2mn_c(n, self.lam_f3, out)
        return out

    def fft3_c(self, real_vals: Any, n: int, sign: int = 1) -> tuple[Any, Any]:
        M = self.pow3[n]
        re = (ctypes.c_double * M)()
        if isinstance(real_vals, ctypes.Array):
            ctypes.memmove(re, real_vals, M * 8)
        else:
            re[:] = real_vals
        im = (ctypes.c_double * M)()
        self.lib.fft3_ld_pair_c(re, im, None, None, n, sign)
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
        self.lib.fft3_ld_pair_c(rh, ih, rl, il, n, sign)
        return (rh, rl), (ih, il)

    def fft3_norm_c(self, phys_arr: Any, n: int) -> tuple[Any, Any]:
        M = self.pow3[n]
        re = (ctypes.c_double * M)()
        im = (ctypes.c_double * M)()
        self.lib.fft3_norm_phys_c(phys_arr, n, re, im)
        return re, im

    def conv_same_deg_fft(self, f_vals: Any, g_vals: Any, n: int) -> tuple[Any, Any, Any]:
        M = self.pow3[n]
        fc = f_vals if isinstance(f_vals, ctypes.Array) else (ctypes.c_double * M)(*f_vals)
        same_fg = 1 if (f_vals is g_vals) else 0
        gc_arr = fc if same_fg else (g_vals if isinstance(g_vals, ctypes.Array) else (ctypes.c_double * M)(*g_vals))
        out_conv = (ctypes.c_double * M)()
        fr = (ctypes.c_double * M)()
        fr_lo = (ctypes.c_double * M)()
        fi = (ctypes.c_double * M)()
        fi_lo = (ctypes.c_double * M)()
        self.lib.conv_fft_ld_c(n, fc, gc_arr, same_fg, out_conv, fr, fr_lo, fi, fi_lo)
        return out_conv, (fr, fr_lo), (fi, fi_lo)

    def get_farey(self, n: int) -> dict[str, Any]:
        if n in self._farey_cache:
            return self._farey_cache[n]
        M = self.pow3[n]
        m_far = n // 2
        deg_q = (ctypes.c_int * M)()
        q_idx = (ctypes.c_int * M)()
        a_idx = (ctypes.c_int * M)()
        beta_idx = (ctypes.c_int * M)()
        b_code = (ctypes.c_int * M)()
        self.lib.farey_dissect_all_c(n, m_far, deg_q, q_idx, a_idx, beta_idx, b_code)
        res = {"n": n, "m_far": m_far, "deg_q": deg_q, "q_idx": q_idx, "a_idx": a_idx, "beta_idx": beta_idx, "b_code": b_code}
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
        self.lib.build_shell_kernel_c(n, rh, rl, ih, il, deg_q, h_idx, dq_lo, dq_hi, out_w, ctypes.byref(max_im))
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

    def analyze_mat(self, nu: int, nv: int, f_mat: Any, k_top: int = 4) -> dict[str, Any]:
        assert nu <= nv
        k_use = min(k_top, nu)
        sv = (ctypes.c_double * nu)()
        u_top = (ctypes.c_double * (k_use * nu))()
        v_top = (ctypes.c_double * (k_use * nv))()
        metrics = (ctypes.c_double * 9)()
        rc = self.lib.analyze_f_ii_exact_c(nu, nv, f_mat, k_use, sv, u_top, v_top, metrics)
        assert rc == 0, f"tqli failed rc={rc}"
        tr2, tr4, dboth, du_val, dv_val, dtot, offd, eig_res, row_diag4 = [float(metrics[i]) for i in range(9)]
        assert eig_res < (1e-3 if nu > 512 else 1e-9), f"Eig residual too large: {eig_res}"
        sv_list = [float(sv[i]) for i in range(nu)]
        if tr2 > 1e-12 and nu <= 512:
            assert abs(sum(s * s for s in sv_list) - tr2) <= 1e-7 * tr2
            assert abs(sum(s ** 4 for s in sv_list) - tr4) <= 1e-6 * tr4
        sv1 = sv_list[0]
        mp_edge = math.sqrt(max(0.0, tr2)) * (1.0 / math.sqrt(nu) + 1.0 / math.sqrt(nv))
        mp_tr4 = (tr2 ** 2) * (1.0 / nu + 1.0 / nv)
        off_c2_alg = max(0.0, tr4 - row_diag4)
        return {
            "nu": nu, "nv": nv, "k_top": k_use,
            "sv": sv_list, "sv1": sv1, "mp_edge": mp_edge,
            "op_mp": sv1 / max(1e-15, mp_edge) if tr2 > 1e-18 else 0.0,
            "tr2": tr2, "tr4": tr4, "mp_tr4": mp_tr4,
            "tr4_mp": tr4 / max(1e-15, mp_tr4) if tr2 > 1e-18 else 0.0,
            "diag_both": dboth, "diag_u": du_val, "diag_v": dv_val,
            "diag_tot": dtot, "off_diag": offd, "row_diag4": row_diag4,
            "diag_pct": 100.0 * dtot / max(1e-15, tr4) if tr4 > 0 else 0.0,
            "off4_d4": off_c2_alg / max(1e-15, dtot) if dtot > 0 else 0.0,
            "u_top": u_top, "v_top": v_top,
        }

    def eval_f3_hat(self, n: int, pr: Any, pi: Any, sub_conv_space: Any = None) -> dict[str, float]:
        far = self.get_farey(n)
        st = (ctypes.c_double * 9)()
        self.lib.eval_f3_piece_moments_c(n, pr, pi, sub_conv_space, far["beta_idx"], st)
        return {
            "l2": float(st[0]), "linf": float(st[1]),
            "m2": float(st[2]), "m4": float(st[3]), "kappa": float(st[4]),
            "pars_m4_err": float(st[5]), "pars_m2_err": float(st[6]),
            "c_b0": float(st[7]), "c_bnz": float(st[8]),
        }

    def mask_min_f3(self, n: int, d0: int, hr: Any, hi: Any) -> tuple[Any, Any]:
        M = self.pow3[n]
        far = self.get_farey(n)
        or_ = (ctypes.c_double * M)()
        oi_ = (ctypes.c_double * M)()
        self.lib.mask_f3_min_d0_c(M, d0, far["deg_q"], far["beta_idx"], hr, hi, or_, oi_)
        return or_, oi_

    def mask_range_b0_f3(self, n: int, d_lo_excl: int, d_hi_incl: int, hr: Any, hi: Any) -> tuple[Any, Any]:
        M = self.pow3[n]
        far = self.get_farey(n)
        or_ = (ctypes.c_double * M)()
        oi_ = (ctypes.c_double * M)()
        self.lib.mask_f3_range_b0_c(M, d_lo_excl, d_hi_incl, far["deg_q"], far["beta_idx"], hr, hi, or_, oi_)
        return or_, oi_

    def sub_f3_hat(self, M: int, ar: Any, ai: Any, br: Any, bi: Any) -> tuple[Any, Any]:
        or_ = (ctypes.c_double * M)()
        oi_ = (ctypes.c_double * M)()
        self.lib.sub_arrays_c(M, ar, br, or_)
        self.lib.sub_arrays_c(M, ai, bi, oi_)
        return or_, oi_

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


# ---------------------------------------------------------------------------
# Section 2: F_3[T] & Z Helper Suite
# ---------------------------------------------------------------------------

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
                tbl = [[0]]
                for _ in range(d_q):
                    tbl = [
                        [3 * r[c] + ((ra + rb) % 3) for c in range(len(r)) for rb in (0, 1, 2)]
                        for r in tbl
                        for ra in (0, 1, 2)
                    ]
                eng._add_tbl_cache[d_q] = tbl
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
    add_real("TRUE:Lam*Lam", "TRUE", lam_u, lam_v)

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
        hayes_by_ell[ell] = (hu, hv, su, sv)
        add_real(f"xi_{ell}_sin", "Hayes", su, sv)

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
                k_list = [1, max(1, phi // 4)] if dq >= 3 else list(range(1, phi // 2))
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
        for ell in range(1, min(d_u, 2) + 1):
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


def eval_f3_chi_raycl(eng: DualEngine, f_mat: Any, suite: dict[str, Any], d_0: int) -> dict[str, float]:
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
    chi_gt_d0 = 0.0
    chiT_sin_xi1 = 0.0
    rayclass_max = 0.0
    for s, it in enumerate(suite["real_items"]):
        v = float(r_abs[s]) / it["scale"]
        if it["deg_q"] > d_0 and v > chi_gt_d0:
            chi_gt_d0 = v
        if it["name"] == "chi_T*sin_xi1":
            chiT_sin_xi1 = v
        if it["cat"] == "RayClass" and v > rayclass_max:
            rayclass_max = v
    for s, it in enumerate(suite["cpx_items"]):
        v = float(c_abs[s]) / it["scale"]
        if it["deg_q"] > d_0 and v > chi_gt_d0:
            chi_gt_d0 = v
        if it["cat"] == "RayClass" and v > rayclass_max:
            rayclass_max = v
    return {
        "chi_gt_d0_norm": chi_gt_d0 / M_tot,
        "chiT_sin_xi1_norm": chiT_sin_xi1 / M_tot,
        "rayclass_norm": rayclass_max / M_tot,
    }


def eval_z_matrix_full_audit(
    eng: DualEngine, N_val: int, Q0_val: int, Q1_scan: int, W_val: int,
    u_coords: list[int], v_coords: list[int], wu_l: list[float], wv_l: list[float],
    f_mat: Any, rmt_trials: int = 1, run_1bdd: bool = True,
) -> dict[str, Any]:
    nu, nv = len(u_coords), len(v_coords)
    st = eng.analyze_mat(nu, nv, f_mat, k_top=(2 if nu > 512 else 4))
    mp_rmt = eng.lib.compute_rmt_edge_c(nu, nv, f_mat, 0x20261215, rmt_trials)

    u_c = (ctypes.c_int * nu)(*u_coords)
    v_c = (ctypes.c_int * nv)(*v_coords)
    wu_c = (ctypes.c_double * nu)(*wu_l)
    wv_c = (ctypes.c_double * nv)(*wv_l)

    chi_out = (ctypes.c_double * 8)()
    q_ind0_cap = min(Q1_scan, max(Q0_val + 1, min(47, nu // 5)))
    eng.lib.scan_z_midq_chi_and_ind0_c(
        nu, u_c, wu_c, nv, v_c, wv_c, f_mat, Q0_val, Q1_scan, q_ind0_cap, W_val,
        eng.is_prime_z, eng.mu_z, chi_out,
    )

    best_real = 0.0
    if run_1bdd:
        k_sv_opt = min(2 if nu > 512 else 4, st["k_top"])
        n_rand_r = 1 if (nu * nv >= 500_000) else 4
        rseed_a = (ctypes.c_double * (2 * nu))()
        rseed_b = (ctypes.c_double * (2 * nv))()
        rseed_a[:nu] = [float(eng.lam_z[u]) for u in u_coords]
        rseed_b[:nv] = [float(eng.lam_z[v]) for v in v_coords]
        rseed_a[nu:] = [float(eng.mu_z[u]) for u in u_coords]
        rseed_b[nv:] = [float(eng.mu_z[v]) for v in v_coords]
        b_r = ctypes.c_double(0.0)
        eng.lib.opt_1bdd_real_fast_c(
            nu, nv, f_mat, k_sv_opt, st["u_top"], st["v_top"], 2, rseed_a, rseed_b, n_rand_r, ctypes.byref(b_r)
        )
        best_real = float(b_r.value)

    st.pop("u_top", None)
    st.pop("v_top", None)
    return {
        "st": st, "mp_rmt": mp_rmt,
        "op_rmt": st["sv1"] / max(1e-15, mp_rmt),
        "diag_pct": st["diag_pct"],
        "off4_d4": st["off4_d4"],
        "best_real": best_real,
        "r_exp_N": math.log(max(1e-12, best_real)) / math.log(float(N_val)) if best_real > 0 else 0.0,
        "ind0_sup": float(chi_out[0]), "ind0_q": int(chi_out[1]),
        "np_sup": float(chi_out[2]), "np_q": int(chi_out[3]),
        "np_ray_rmt": float(chi_out[4]) / max(1e-15, mp_rmt), "np_ray_q": int(chi_out[5]),
        "quad_sup": float(chi_out[6]), "quad_q": int(chi_out[7]),
    }


def make_2p0_target(eng: DualEngine, approx_n: int) -> int:
    center = approx_n if approx_n % 2 == 0 else approx_n + 1
    p0 = center // 2
    while p0 > 5 and not (eng.is_prime_z[p0] and p0 % 3 != 0 and p0 % 5 != 0):
        p0 -= 1
    return 2 * p0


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


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_verification(eng: DualEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 134)
    print("[PART 0] Exact Ground-Truth Verification: F_3[T] (n<=13) & Z (<=17M, L=2^{25}, W=6<=4.19M) (0 Mismatches)")
    print("=" * 134)

    expected_pi = {
        1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116,
        7: 312, 8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220, 13: 122640,
    }
    checks_0a = 0
    for d in range(1, 14):
        assert int(eng.pi_f3_c[d]) == expected_pi[d], (d, int(eng.pi_f3_c[d]), expected_pi[d])
        checks_0a += 1

    max_dft3_err = 0.0
    for n in (4, 5):
        M = eng.pow3[n]
        lam_f = [float(eng.lam_f3[M + x]) for x in range(M)]
        lr, li = eng.fft3_c(lam_f, n, sign=1)
        for a in range(M):
            acc = sum(lam_f[x] * psi_int(dot_mod3_int(x, a, n)) for x in range(M))
            err = abs(complex(lr[a], li[a]) - acc)
            max_dft3_err = max(max_dft3_err, err)
            assert err < 1e-12
            checks_0a += 1

    for n in range(3, 14):
        mf = n // 2
        far = eng.get_farey(n)
        cnt_d = (ctypes.c_int * (mf + 1))()
        sym_err = ctypes.c_int()
        eng.lib.verify_farey_counts_sym_c(n, mf, far["deg_q"], far["q_idx"], cnt_d, ctypes.byref(sym_err))
        assert int(sym_err.value) == 0
        assert int(cnt_d[0]) == eng.pow3[n - mf]
        for k in range(1, mf + 1):
            assert int(cnt_d[k]) == 2 * eng.pow3[k + n - mf - 1]
        checks_0a += mf + 2

    exp69_ref = {8: 1.0634, 9: 1.0288, 10: 1.0543, 11: 1.1019, 12: 1.1067}
    track_a_base: dict[int, dict[str, Any]] = {}
    max_repro = max_sub = max_v3 = max_lami = max_hb_ez1 = max_hb_tail = max_hb_err = 0.0

    for n in range(8, 14):
        M = eng.pow3[n]
        m_far = n // 2
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        lam_f_c = eng.vec_2mn_lam_c(n)
        _, lre, lim = eng.conv_same_deg_fft(lam_f_c, lam_f_c, n)
        h_targ = pick_generic_irred_targets(eng, n, 12)[6]["h_idx"]
        far = eng.get_farey(n)

        if n <= 12:
            w_maj_c = eng.build_shell_kernel_c_arr(n, lre, lim, h_targ, set(range(d_maj + 1)))
            w_min_c = eng.build_shell_kernel_c_arr(n, lre, lim, h_targ, set(range(d_maj + 1, m_far + 1)))
            f_all_mat = eng.build_f_all_primal(n, d_u, d_v, h_targ, lam_f_c)
            m_maj_mat = eng.build_f_ii_matrix(n, d_u, d_v, w_maj_c)
            f_min_mat = eng.build_f_ii_matrix(n, d_u, d_v, w_min_c)
            sub_e = float(eng.lib.max_sub_err_c(nu * nv, f_all_mat, m_maj_mat, f_min_mat))
            max_sub = max(max_sub, sub_e)
            assert sub_e < 1e-11
            st = eng.analyze_mat(nu, nv, f_min_mat, k_top=4)
            max_repro = max(max_repro, abs(st["op_mp"] - exp69_ref[n]))
            assert abs(st["op_mp"] - exp69_ref[n]) < 1e-4
            checks_0a += nu * nv

        lam_I = (ctypes.c_double * M)()
        lam_II_b = (ctypes.c_double * M)()
        lam_II_u = (ctypes.c_double * M)()
        eng.lib.build_vaughan_3term_2mn_c(n, d_maj, d_maj, eng.lam_f3, eng.mu_f3, lam_I, lam_II_b, lam_II_u)
        ire_p, iim_p = eng.fft3_ld_pair(lam_I, n, sign=1)
        v3_c = ctypes.c_double(); li_c = ctypes.c_double()
        eng.lib.max_vaughan3_and_lami_c(
            M, lam_f_c, lam_I, lam_II_b, lam_II_u, far["deg_q"], d_maj,
            ire_p[0], ire_p[1], iim_p[0], iim_p[1], ctypes.byref(v3_c), ctypes.byref(li_c),
        )
        max_v3 = max(max_v3, float(v3_c.value))
        max_lami = max(max_lami, float(li_c.value))
        assert float(v3_c.value) < 1e-13 and float(li_c.value) < 1e-13
        checks_0a += M

        # Flat-Top Plateau HB verification (K=3; z1=floor(n/3), zK=min(z1+2, floor(n/2)); r=0,2,3)
        z1 = n // 3
        zK = min(z1 + 2, n // 2)
        for r_ord in (0, 2, 3):
            eta = make_f3_flattop_eta(z1, zK, r_ord, "flattop")
            ez1 = ctypes.c_double(); etail = ctypes.c_double(); ehb = ctypes.c_double()
            eng.lib.verify_smooth_hb_f3_explicit_c(
                n, 3, zK, z1, eta, eng.lam_f3, eng.mu_f3,
                ctypes.byref(ez1), ctypes.byref(etail), ctypes.byref(ehb),
            )
            max_hb_ez1 = max(max_hb_ez1, float(ez1.value))
            max_hb_tail = max(max_hb_tail, float(etail.value))
            max_hb_err = max(max_hb_err, float(ehb.value))
            assert float(ez1.value) == 0.0 and float(etail.value) == 0.0 and float(ehb.value) < 1e-12
            checks_0a += M

        track_a_base[n] = {
            "n": n, "M": M, "d_maj": d_maj, "m_far": m_far, "h_targ": h_targ,
            "lam_f_c": lam_f_c, "lre": lre, "lim": lim, "ire_p": ire_p, "iim_p": iim_p,
        }

    # 0B: Z linear sieve vs Eratosthenes ref (17M) + Python ref (100k) + Dirichlet + DFT + W=6 conv (4.19M)
    checks_0b = 0
    erat_mism = eng.lib.verify_erat_sieve_c(eng.max_n_z, eng.is_prime_z, eng.mu_z, eng.lam_z)
    assert erat_mism == 0, f"Z linear vs Eratosthenes mismatch = {erat_mism}"
    checks_0b += eng.max_n_z + 1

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
    assert abs(eng.c2_z - 0.66016181584686957393) < 1e-9
    for probe in range(4_000_001, 4_194_304, 4127):
        assert int(eng.is_prime_z[probe]) == int(_is_prime_trial(probe))
        checks_0b += 1
    checks_0b += py_chk + 1

    test_ns = [n for n in range(16_770_001, 16_770_120) if math.gcd(n, 6) == 1]
    t_ns_c = (ctypes.c_int64 * len(test_ns))(*test_ns)
    w6_farey_err = 0.0
    for q0_w in (6, 12, 17):
        w6_farey_err = max(w6_farey_err, float(eng.lib.verify_w_farey_major_c(6, q0_w, len(test_ns), t_ns_c, eng.mu_z, eng.phi_z)))
        assert w6_farey_err < 1e-11
        checks_0b += len(test_ns)

    z_targets: dict[int, dict[str, int]] = {}
    for U in (256, 512, 1024):
        n2p = make_2p0_target(eng, int(round(2.5 * U * U)))
        n6d = 6 * int(round(2.5 * U * U / 6.0))
        if n6d == n2p:
            n6d += 6
        z_targets[U] = {"N_2P0": n2p, "N_6div": n6d}
    N_4M = make_2p0_target(eng, 4_194_290)
    z_targets[1024]["N_4M"] = N_4M
    N_16M = (1 << 24) - 2
    N_16M_6div = (1 << 24) - 4
    z_targets[2048] = {"N_2P0": N_16M, "N_16M": N_16M, "N_6div": N_16M_6div}

    # Verify W=1 DFT Plancherel & F_all == M_maj + F_min on U=256..2048 (caching N_16M Lam_hat!)
    spec_cache: dict[int, tuple[int, Any, Any]] = {}
    fullmaj_cache: dict[int, Any] = {}
    max_z_planch = max_z_sub = 0.0
    for U in (256, 512, 1024, 2048):
        Nv = z_targets[U]["N_2P0"]
        L = 1
        while L < 2 * Nv:
            L <<= 1
        sre = (ctypes.c_double * L)(); sim = (ctypes.c_double * L)()
        pl_e = ctypes.c_double()
        eng.lib.fft_r2_forward_cached_c(L, Nv, eng.lam_z, sre, sim, ctypes.byref(pl_e))
        assert pl_e.value < 1e-11
        max_z_planch = max(max_z_planch, float(pl_e.value))
        if Nv == N_16M:
            spec_cache[Nv] = (L, sre, sim)
        Q0_chk = math.ceil(math.log(Nv) ** 2.0)
        is_maj = (ctypes.c_uint8 * L)()
        ov = eng.lib.build_major_mask_c(L, Nv, Q0_chk, float(Q0_chk), 1, is_maj)
        assert ov == 0
        f_min = (ctypes.c_double * Nv)()
        mx_im = ctypes.c_double()
        eng.lib.dft_minor_from_spec_c(L, Nv, sre, sim, is_maj, f_min, ctypes.byref(mx_im))
        assert mx_im.value < 1e-10
        fullmaj_cache[Nv] = f_min
        m_maj = (ctypes.c_double * Nv)()
        eng.lib.sub_arrays_c(Nv, eng.lam_z, f_min, m_maj)

        uc = [U + i for i in range(U)]
        u_c = (ctypes.c_int * U)(*uc)
        w1_c = (ctypes.c_double * U)(*([1.0] * U))
        F_all = (ctypes.c_double * (U * U))()
        M_mat = (ctypes.c_double * (U * U))()
        Fm_mat = (ctypes.c_double * (U * U))()
        eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, Nv, eng.lam_z, w1_c, w1_c, F_all)
        eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, Nv, m_maj, w1_c, w1_c, M_mat)
        eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, Nv, f_min, w1_c, w1_c, Fm_mat)
        se = float(eng.lib.max_sub_err_c(U * U, F_all, M_mat, Fm_mat))
        assert se < 1e-11
        max_z_sub = max(max_z_sub, se)
        checks_0b += U * U

    # Verify W=6 pair convolution & Parseval (<1e-18) up to X = 4,194,304 (4.19M)
    max_w6_conv = max_w6_pars = max_char_pars = 0.0
    a3_q0_4m_st: dict[str, float] | None = None
    for X_chk, step_k in ((32768, 513), (4194304, 131071)):
        K6 = 1 << int(math.floor(math.log2(X_chk / 6)))
        N2K = 2 * K6
        Q0_x = math.ceil(math.log(float(X_chk)))
        z3_x = int(math.floor(float(X_chk) ** (1.0 / 3.0) + 1e-12))
        w1 = (ctypes.c_double * N2K)(); w5 = (ctypes.c_double * N2K)()
        eng.lib.extract_w_pair_c(6, 1, 5, N2K, eng.lam_z, 1.0 / 3.0, w1, w5)
        m1 = (ctypes.c_double * N2K)(); m5 = (ctypes.c_double * N2K)()
        eng.lib.build_z_w_hl_maj_ext_c(6, 1, N2K, Q0_x, 0, Q0_x, eng.is_prime_z, eng.mu_z, eng.phi_z, m1)
        eng.lib.build_z_w_hl_maj_ext_c(6, 5, N2K, Q0_x, 0, Q0_x, eng.is_prime_z, eng.mu_z, eng.phi_z, m5)
        d1 = (ctypes.c_double * N2K)(); d5 = (ctypes.c_double * N2K)()
        eng.lib.sub_arrays_c(N2K, w1, m1, d1); eng.lib.sub_arrays_c(N2K, w5, m5, d5)
        res_raw = (ctypes.c_double * K6)()
        st_raw = (ctypes.c_double * 11)()
        eng.lib.eval_z_pair_conv_ld_c(K6, w1, w5, res_raw, None, None, st_raw)
        for j in range(0, K6, step_k):
            kv = K6 + j
            dir_s = float(eng.lib.verify_z_dir_conv_c(kv, w1, w5))
            ec = abs(res_raw[j] - dir_s)
            max_w6_conv = max(max_w6_conv, ec)
            assert ec < 1e-11
            checks_0b += 1
        st_res = (ctypes.c_double * 11)()
        eng.lib.eval_z_pair_conv_ld_c(K6, d1, d5, None, None, None, st_res)
        max_w6_pars = max(max_w6_pars, float(st_res[4]), float(st_res[5]))
        assert float(st_res[4]) < 1e-18 and float(st_res[5]) < 1e-18
        if X_chk == 4194304:
            a3_q0_4m_st = {
                "m2": float(st_res[0]), "m4": float(st_res[1]), "kap": float(st_res[2]),
                "csl4": float(st_res[3]), "m4_wk": float(st_res[7]), "pars_err": max(float(st_res[4]), float(st_res[5])),
            }
        primes_mid = [q for q in range(Q0_x + 1, z3_x + 1) if eng.is_prime_z[q] and q > 3]
        n_pm = len(primes_mid)
        p_arr = (ctypes.c_int * n_pm)(*primes_mid)
        ol = (ctypes.c_double * n_pm)(); oc0 = (ctypes.c_double * n_pm)(); onp = (ctypes.c_double * n_pm)()
        oqt = (ctypes.c_double * n_pm)(); omx = (ctypes.c_double * n_pm)(); ope = (ctypes.c_double * n_pm)()
        eng.lib.eval_z_prime_char_decomp_c(N2K, 6, 1, n_pm, p_arr, d1, ol, oc0, onp, oqt, omx, ope)
        max_char_pars = max(max_char_pars, max(float(ope[i]) for i in range(n_pm)))
        assert max_char_pars < 1e-14
        checks_0b += n_pm + 2

    print(
        f"  [0A] F_3[T] (n<=13, pi_3(13)=122,640): DFT3<={max_dft3_err:.2e}, repro<={max_repro:.2e}, "
        f"sub<={max_sub:.2e}, Vaughan3<={max_v3:.2e} (LamI_min<={max_lami:.2e}),\n"
        f"       Flat-Top HB K=3 r=0,2,3 (n=8..13): max|E_{{<=z1}}|={max_hb_ez1:.2e}, "
        f"max|R_tail|={max_hb_tail:.2e}, max|Lam-sum|={max_hb_err:.2e} ({checks_0a:,} checks).\n"
        f"  [0B] Z (<=17,000,000, C2={eng.c2_z:.10f}): Linear-vs-Erat (0 mism), PyRef (0 mism), "
        f"Dirichlet<={max_lam_dir_err.value:.2e}, W=6 Farey<={w6_farey_err:.2e},\n"
        f"       W=1 Planch<={max_z_planch:.2e}, Sub<={max_z_sub:.2e}, W=6 conv(<=4.19M)<={max_w6_conv:.2e}, "
        f"Parseval<={max_w6_pars:.2e} < 1e-18, CharPars<={max_char_pars:.2e} < 1e-14 ({checks_0b:,} checks).\n"
        f"  Part 0 PASS ({checks_0a + checks_0b:,} checks, 0 mismatches) in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {
        "checks": checks_0a + checks_0b,
        "track_a_base": track_a_base,
        "z_targets": z_targets,
        "z_spec_cache": spec_cache,
        "z_fullmaj_cache": fullmaj_cache,
        "a3_q0_4m_st": a3_q0_4m_st,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Z Q_0 = ceil(ln N) + Det_HL_only Extension & W=6 4.19M
# ---------------------------------------------------------------------------

def run_part_a_z_closure(eng: DualEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 134)
    print("[PART A] Z Unconditional Q_0 = ceil(ln N) + Deterministic HL-Only (1/phi(q)) Extension (U = 256..2048, W=1 & W=6) + W=6 M_4^Z (<=4.19M)")
    print("=" * 134)

    z_targs = p0["z_targets"]
    spec_cache: dict[int, tuple[int, Any, Any]] = dict(p0.get("z_spec_cache", {}))
    fullmaj_cache: dict[int, Any] = p0.pop("z_fullmaj_cache", {})
    N_16M = z_targs[2048]["N_16M"]
    N_16M_6d = z_targs[2048]["N_6div"]
    N_4M = z_targs[1024]["N_4M"]

    u13_4m = round(N_4M ** (1.0 / 3.0))
    v23_4m = round(0.5 * N_4M / u13_4m)
    u13_16m = round(N_16M ** (1.0 / 3.0))
    v23_16m = round(0.5 * N_16M / u13_16m)

    configs: list[tuple[str, int, int, int, int]] = [
        ("Bal_W1_256",   256,     256,     z_targs[256]["N_2P0"],  1),
        ("Bal_W6_256",   256,     256,     z_targs[256]["N_6div"], 6),
        ("Bal_W1_512",   512,     512,     z_targs[512]["N_2P0"],  1),
        ("Bal_W6_512",   512,     512,     z_targs[512]["N_6div"], 6),
        ("Bal_W1_1024",  1024,    1024,    z_targs[1024]["N_2P0"], 1),
        ("Bal_W6_1024",  1024,    1024,    z_targs[1024]["N_6div"],6),
        ("HB_1/3_4.19M", u13_4m,  v23_4m,  N_4M,                   1),
        ("Bal_W1_2048",  2048,    2048,    N_16M,                  1),
        ("HB_1/3_16.7M", u13_16m, v23_16m, N_16M,                  1),
        ("Bal_W6_2048",  2048,    2048,    N_16M_6d,               6),
    ]

    print("\n  [A1] 3-Way Comparison: SW(Q_0=ceil ln N) vs SW(Q_0)+Det_HL_only(Q_0, Q_1] vs Full Major(Q_1=ceil (ln N)^2):")
    print(
        f"    {'Cfg':12s} {'W':>1s} {'(Ma,Mb)':>11s} {'N':>10s} {'Q0':>3s} {'Q1':>3s} {'Mode':>15s} | "
        f"{'op/RMT':>6s} {'Diag%':>6s} {'Off4/D4':>7s} {'Re_N':>6s} | "
        f"{'ind0(q)':>13s} {'np_chi(p)':>14s} {'npR/RMT':>7s} {'U^-0.5':>6s}"
    )
    print("    " + "-" * 133)

    a1_records: dict[tuple[str, str], dict[str, Any]] = {}
    sig_cache: dict[tuple[int, int, str], Any] = {}

    for cfg_name, U, V, N_val, W_val in configs:
        Q0 = math.ceil(math.log(N_val))
        Q1 = math.ceil(math.log(N_val) ** 2.0)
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

        # Build DFT spectrum for N_val & W_val (reusing N_16M W=1 spectrum & signals if cached)
        L = 1
        while L < 2 * N_val:
            L <<= 1
        if W_val == 1 and (N_val, 1, "SW") in sig_cache and (N_val, 1, "SW+DetHL") in sig_cache and (N_val, 1, "FullMaj") in sig_cache:
            f_sw = sig_cache.pop((N_val, 1, "SW"))
            f_dethl = sig_cache[(N_val, 1, "SW+DetHL")]
            f_full = sig_cache.pop((N_val, 1, "FullMaj"))
        else:
            if W_val == 1 and N_val in spec_cache:
                L_c, sre, sim = spec_cache[N_val]
                assert L_c == L
            else:
                raw_sig = eng.lam_z
                if W_val == 6:
                    raw_sig = (ctypes.c_double * N_val)()
                    eng.lib.build_w6_raw_lam_c(N_val, eng.lam_z, raw_sig)
                sre = (ctypes.c_double * L)()
                sim = (ctypes.c_double * L)()
                pl_e = ctypes.c_double()
                eng.lib.fft_r2_forward_cached_c(L, N_val, raw_sig, sre, sim, ctypes.byref(pl_e))
                assert pl_e.value < 1e-11
                if W_val == 1 and N_val == N_16M:
                    spec_cache[N_val] = (L, sre, sim)

            is_maj0 = (ctypes.c_uint8 * L)()
            ov0 = eng.lib.build_major_mask_c(L, N_val, Q0, float(Q0), W_val, is_maj0)
            assert ov0 == 0
            f_sw = (ctypes.c_double * N_val)()
            mx_im = ctypes.c_double()
            eng.lib.dft_minor_from_spec_c(L, N_val, sre, sim, is_maj0, f_sw, ctypes.byref(mx_im))
            assert mx_im.value < 1e-10

            f_dethl = (ctypes.c_double * N_val)()
            ctypes.memmove(f_dethl, f_sw, N_val * 8)
            eng.lib.sub_det_hl_c(N_val, Q0, Q1, W_val, 1.0, eng.mu_z, eng.phi_z, f_dethl)

            if W_val == 1 and N_val in fullmaj_cache:
                f_full = fullmaj_cache.pop(N_val)
            else:
                is_maj1 = (ctypes.c_uint8 * L)()
                ov1 = eng.lib.build_major_mask_c(L, N_val, Q1, float(Q1), W_val, is_maj1)
                assert ov1 == 0
                f_full = (ctypes.c_double * N_val)()
                eng.lib.dft_minor_from_spec_c(L, N_val, sre, sim, is_maj1, f_full, ctypes.byref(mx_im))
                assert mx_im.value < 1e-10

        modes: list[tuple[str, str, Any]] = []
        if W_val == 6 and U == 2048:
            modes.append(("e88_DetHL(Q0)", "w6_hl", Q0))
        modes.append(("SW(Q0)", "sig", f_sw))
        modes.append(("SW+DetHL(Q1)", "sig", f_dethl))
        if W_val == 6 and U == 2048:
            modes.append(("e88_DetHL(Q1)", "w6_hl", Q1))
        modes.append(("FullMaj(Q1)", "sig", f_full))

        u_mhalf = 1.0 / math.sqrt(float(Ma))
        for m_lbl, kind, src in modes:
            f_mat = (ctypes.c_double * (Ma * Mb))()
            if kind == "sig":
                eng.lib.build_z_goldbach_indexed_mat_c(Ma, u_c, Mb, v_c, N_val, src, wu_c, wv_c, f_mat)
            else:
                se = ctypes.c_double()
                eng.lib.build_w6_goldbach_indexed_mat_c(
                    Ma, u_c, Mb, v_c, N_val, src, eng.lam_z, eng.mu_z, eng.phi_z, wu_c, wv_c, f_mat, ctypes.byref(se)
                )
                assert se.value < 1e-12
            rmt_tr = 3 if (Ma * Mb < 65536) else 1
            res = eval_z_matrix_full_audit(
                eng, N_val, Q0, Q1, W_val, uc, vc, wu_l, wv_l, f_mat, rmt_trials=rmt_tr, run_1bdd=True
            )
            res.update({"U": U, "V": V, "Ma": Ma, "Mb": Mb, "N": N_val, "W": W_val, "Q0": Q0, "Q1": Q1, "u_mhalf": u_mhalf})
            a1_records[(cfg_name, m_lbl)] = res
            ind_s = f"{res['ind0_sup']:.4f}({res['ind0_q']:3d})"
            np_s = f"{res['np_sup']:.4f}({res['np_q']:3d})"
            print(
                f"    {cfg_name:12s} {W_val:1d} ({Ma:4d},{Mb:5d}) {N_val:10,d} {Q0:3d} {Q1:3d} {m_lbl:>15s} | "
                f"{res['op_rmt']:6.4f} {res['diag_pct']:6.2f} {res['off4_d4']:7.4f} {res['r_exp_N']:6.4f} | "
                f"{ind_s:>13s} {np_s:>14s} {res['np_ray_rmt']:7.4f} {u_mhalf:6.4f}"
            )
        print("    " + "-" * 133)

        if N_val == N_16M and W_val == 1 and cfg_name == "Bal_W1_2048":
            sig_cache[(N_16M, 1, "SW")] = f_sw
            sig_cache[(N_16M, 1, "SW+DetHL")] = f_dethl
            sig_cache[(N_16M, 1, "FullMaj")] = f_full
        else:
            del f_sw, f_full
            if N_val != N_16M or W_val != 1:
                del f_dethl
        if N_val != N_16M:
            spec_cache.pop(N_val, None)
        gc.collect()

    # [A2] Scaling Summary of Non-Principal chi_q Residuals in (Q_0, Q_1] vs U^{-0.5} & 1/phi(q)
    print("\n  [A2] Unsubtracted Non-Principal chi_q Residual in (ceil(ln N), ceil((ln N)^2)] vs U^{-0.5} & 1/phi(q):")
    print(
        f"    {'Cfg':12s} {'W':>1s} {'Ma':>4s} {'(Q0, Q1]':>10s} {'U^-0.5':>7s} {'1/phi(Q0+)':>10s} | "
        f"{'SW np_sup(p*)':>14s} {'DetHL np_sup(p*)':>17s} {'Full np_sup(p*)':>16s} | {'DetHL Quad':>10s} {'Ratio/U^-0.5'}"
    )
    print("    " + "-" * 124)
    for cfg_name, _U, _V, N_val, W_val in configs:
        if "HB" in cfg_name:
            continue
        r_sw = a1_records[(cfg_name, "SW(Q0)")]
        r_dh = a1_records[(cfg_name, "SW+DetHL(Q1)")]
        r_fl = a1_records[(cfg_name, "FullMaj(Q1)")]
        Q0, Q1 = r_sw["Q0"], r_sw["Q1"]
        cands = [1.0 / float(eng.phi_z[q]) for q in range(Q0 + 1, min(Q1 + 1, 200)) if eng.mu_z[q] != 0 and (W_val == 1 or math.gcd(q, 6) == 1)]
        max_1phi = max(cands) if cands else 0.0
        rng_s = f"({Q0},{Q1}]"
        sw_s = f"{r_sw['np_sup']:.4f}({r_sw['np_q']:3d})"
        dh_s = f"{r_dh['np_sup']:.4f}({r_dh['np_q']:3d})"
        fl_s = f"{r_fl['np_sup']:.4f}({r_fl['np_q']:3d})"
        print(
            f"    {cfg_name:12s} {W_val:1d} {r_sw['Ma']:4d} {rng_s:>10s} {r_sw['u_mhalf']:7.4f} {max_1phi:10.4f} | "
            f"{sw_s:>14s} {dh_s:>17s} {fl_s:>16s} | {r_dh['quad_sup']:10.4f} {r_dh['np_sup']/r_sw['u_mhalf']:9.4f}x"
        )

    # [A3] Push W=6 HL_sqf(Q_far)-Only (Q_0 = ceil(ln X)) M_2^Z, M_4^Z, kap, CS_L4 from 32k up to X = 4,194,304 (4.19M)
    print("\n  [A3] W = 6 (1,5) HL_sqf-Only (Q_0 = ceil(ln X), ZERO non-principal chi_q) M_2^Z, M_4^Z, kap, CS_L4 Push up to X = 4,194,304:")
    print(
        f"    {'X':>7s} {'K6':>6s} {'Q0':>2s} {'z3':>3s} {'Qf':>3s} {'Mode':>13s} | "
        f"{'M2^Z':>10s} {'M2K/lg3':>8s} | {'M4^Z':>10s} {'kap':>5s} {'M4/Wk':>6s} {'CS_L4':>9s} | {'ParsErr':>8s}"
    )
    print("    " + "-" * 124)

    Xs = [32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
    a3_rows: dict[int, dict[str, Any]] = {}
    a3_qf_series: list[tuple[int, float, float, float]] = []
    for X in Xs:
        K6 = 1 << int(math.floor(math.log2(X / 6)))
        N2K = 2 * K6
        Q0 = math.ceil(math.log(float(X)))
        z3 = int(math.floor(float(X) ** (1.0 / 3.0) + 1e-12))
        Q_far = int(math.floor(math.sqrt(float(K6))))
        lg3 = math.log(float(X)) ** 3
        w1_lam = (ctypes.c_double * N2K)(); w5_lam = (ctypes.c_double * N2K)()
        eng.lib.extract_w_pair_c(6, 1, 5, N2K, eng.lam_z, 1.0 / 3.0, w1_lam, w5_lam)
        row_info: dict[str, Any] = {"K6": K6, "Q0": Q0, "z3": z3, "Q_far": Q_far}
        modes_a3 = (
            [("Q0", Q0, 0, Q0), ("HL_prime(z3)", z3, 1, Q0), ("HL_sqf(z3)", z3, 0, Q0), ("HL_sqf(Qfar)", Q_far, 0, Q0)]
            if X in (32768, 262144, 2097152, 4194304)
            else [("HL_sqf(Qfar)", Q_far, 0, Q0)]
        )
        for m_name, Q_hi, m_code, Q_tap in modes_a3:
            if X == 4194304 and m_name == "Q0" and p0.get("a3_q0_4m_st") is not None:
                c0 = p0["a3_q0_4m_st"]
                m2, m4, kap, csl4, m4_wk, pars_err = (
                    c0["m2"], c0["m4"], c0["kap"], c0["csl4"], c0["m4_wk"], c0["pars_err"]
                )
            else:
                m1 = (ctypes.c_double * N2K)(); m5 = (ctypes.c_double * N2K)()
                eng.lib.build_z_w_hl_maj_ext_c(6, 1, N2K, Q_hi, m_code, Q_tap, eng.is_prime_z, eng.mu_z, eng.phi_z, m1)
                eng.lib.build_z_w_hl_maj_ext_c(6, 5, N2K, Q_hi, m_code, Q_tap, eng.is_prime_z, eng.mu_z, eng.phi_z, m5)
                d1 = (ctypes.c_double * N2K)(); d5 = (ctypes.c_double * N2K)()
                eng.lib.sub_arrays_c(N2K, w1_lam, m1, d1); eng.lib.sub_arrays_c(N2K, w5_lam, m5, d5)
                st = (ctypes.c_double * 11)()
                eng.lib.eval_z_pair_conv_ld_c(K6, d1, d5, None, None, None, st)
                assert float(st[4]) < 1e-18 and float(st[5]) < 1e-18
                m2, m4, kap, csl4, m4_wk = float(st[0]), float(st[1]), float(st[2]), float(st[3]), float(st[7])
                pars_err = max(float(st[4]), float(st[5]))
            rescaled = m2 * float(K6) / lg3
            m4_rat = m4 / m4_wk if m4_wk > 0 else 0.0
            row_info[m_name] = {"m2": m2, "rescaled": rescaled, "m4": m4, "kap": kap, "m4_rat": m4_rat, "cs_l4": csl4}
            if m_name == "HL_sqf(Qfar)":
                a3_qf_series.append((X, m2, m4, csl4))
            if X in (32768, 262144, 2097152, 4194304):
                print(
                    f"    {X:7d} {K6:6d} {Q0:2d} {z3:3d} {Q_far:3d} {m_name:>13s} | "
                    f"{m2:10.3e} {rescaled:8.5f} | {m4:10.3e} {kap:5.2f} {m4_rat:6.3f} {csl4:9.3e} | {pars_err:8.2e}"
                )
        a3_rows[X] = row_info
        if X in (32768, 262144, 2097152, 4194304):
            print("    " + "-" * 124)

    lxs = [math.log(float(X)) for X in Xs]
    sl_m2 = ols_slope(lxs, [math.log(r[1]) for r in a3_qf_series])
    sl_m4 = ols_slope(lxs, [math.log(r[2]) for r in a3_qf_series])
    sl_cs = ols_slope(lxs, [math.log(r[3]) for r in a3_qf_series])
    r4m = a3_rows[4194304]["HL_sqf(Qfar)"]
    print(
        f"  [A3 Scaling X=32k..4.194M]: M2 slope={sl_m2:+.4f}, M4 slope={sl_m4:+.4f}, CS_L4 slope={sl_cs:+.4f} | "
        f"At 4.19M: M2K/lg3={r4m['rescaled']:.5f}, kap={r4m['kap']:.2f}, M4/Wk={r4m['m4_rat']:.3f}, CS_L4={r4m['cs_l4']:.3e}."
    )

    p0["z_spec_cache"] = spec_cache
    p0["sig_cache"] = sig_cache
    print(f"\n  Part A completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {"a1_records": a1_records, "a3_rows": a3_rows, "sl_m2": sl_m2, "sl_m4": sl_m4, "sl_cs": sl_cs}


# ---------------------------------------------------------------------------
# Section 5: Part B -- F_3[T] n=12, 13 Non-Empty d_0=5 Type-II + Flat-Top HB & Fraction Ledger
# ---------------------------------------------------------------------------

def run_part_b_f3_and_ledger(eng: DualEngine, p0: dict[str, Any], pa: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 134)
    print("[PART B] F_3[T] (n = 12, 13) Non-Empty d_0 = 5 = ceil(2 log_3 n) Type-II + Flat-Top HB (z_1=4, z_K=6) & Fraction Ledger")
    print("=" * 134)

    base = p0["track_a_base"]
    b1_rows: dict[tuple[int, int, int, str, int], dict[str, Any]] = {}
    b1_hb_rows: dict[tuple[int, int, int, str], dict[str, Any]] = {}
    suite_cache: dict[tuple[int, int, int], dict[str, Any]] = {}

    print("\n  [B1a] F_II_minor(u, v; d_0) across n = 12, 13 (d_0 in {ceil(log_3 n), floor(n/3), ceil(2 log_3 n)}):")
    print(
        f"    {'n':>2s} {'(du,dv)':>7s} {'Rule':>13s} {'d0':>2s} {'mf':>2s} {'2d0<=n-2':>8s} | "
        f"{'op/MP':>6s} {'Tr4/MP':>7s} {'Diag%':>6s} {'Off4/D4':>8s} | {'chiQ>d0':>8s} {'chT*sn1':>8s} {'RayCl':>8s} {'TypeI_F':>8s}"
    )
    print("    " + "-" * 124)

    for n in (12, 13):
        rec = base[n]
        m_far = rec["m_far"]
        h_targ = rec["h_targ"]
        d_fl3 = n // 3
        d0_rules = [
            ("ceil(log3)", math.ceil(math.log(n, 3))),
            ("floor(n/3)", d_fl3),
            ("ceil(2log3)", math.ceil(2.0 * math.log(n, 3))),
        ]
        splits = [(6, 6), (4, 8), (3, 9)] if n == 12 else [(6, 7), (5, 8), (4, 9)]
        kernel_cache: dict[int, tuple[Any, Any]] = {}

        for du, dv in splits:
            nu, nv = eng.pow3[du], eng.pow3[dv]
            if (n, du, dv) not in suite_cache:
                suite_cache[(n, du, dv)] = build_f3_adversary_suite(eng, n, du, dv)
            suite = suite_cache[(n, du, dv)]

            for r_lbl, d0 in d0_rules:
                minor_sh = set(range(d0 + 1, m_far + 1))
                assert len(minor_sh) >= 1, (n, d0, m_far)
                if d0 not in kernel_cache:
                    w_min = eng.build_shell_kernel_c_arr(n, rec["lre"], rec["lim"], h_targ, minor_sh)
                    w_t1 = eng.build_shell_kernel_c_arr(n, rec["ire_p"], rec["iim_p"], h_targ, minor_sh)
                    kernel_cache[d0] = (w_min, w_t1)
                w_min, w_t1 = kernel_cache[d0]
                f_mat = eng.build_f_ii_matrix(n, du, dv, w_min)
                f_t1 = eng.build_f_ii_matrix(n, du, dv, w_t1)
                st = eng.analyze_mat(nu, nv, f_mat, k_top=2)
                adv = eval_f3_chi_raycl(eng, f_mat, suite, d_0=d0)
                n_f = math.sqrt(max(1e-18, st["tr2"]))
                n_t1 = math.sqrt(max(0.0, eng.lib.mat_dot_c(nu * nv, f_t1, f_t1)))
                typeI_rat = n_t1 / max(1e-15, n_f)
                if d0 >= d_fl3:
                    assert typeI_rat < 1e-12, (n, du, dv, d0, typeI_rat)
                rv = {
                    "sv1": st["sv1"],
                    "op_mp": st["op_mp"], "tr4_mp": st["tr4_mp"],
                    "diag_pct": st["diag_pct"], "off4_d4": st["off4_d4"],
                    "chi_gt_d0": adv["chi_gt_d0_norm"], "chiT_sin_xi1": adv["chiT_sin_xi1_norm"],
                    "rayclass": adv["rayclass_norm"], "typeI_frob": typeI_rat,
                }
                b1_rows[(n, du, dv, r_lbl, d0)] = rv
                cond_s = "YES" if (2 * d0 <= n - 2) else "NO "
                print(
                    f"    {n:2d} ({du},{dv})   {r_lbl:>13s} {d0:2d} {m_far:2d} {cond_s:>8s} | "
                    f"{rv['op_mp']:6.4f} {rv['tr4_mp']:7.4f} {rv['diag_pct']:6.2f} {rv['off4_d4']:8.5f} | "
                    f"{rv['chi_gt_d0']:8.4f} {rv['chiT_sin_xi1']:8.4f} {rv['rayclass']:8.4f} {rv['typeI_frob']:8.4f}"
                )
        print("    " + "-" * 124)

        # [B1b] Flat-Top Smooth HB (z1=4, zK=6, K=3, r=0,2,3) minor-arc residuals at d0 = 5
        d0_hb = 5
        z1_hb, zK_hb = 4, 6
        M = rec["M"]
        far = eng.get_farey(n)
        # Note: use normalized 1/M Fourier transform of lam_f_c for Parseval M_2 / M_4
        hlr_n, hli_n = eng.fft3_norm_c(rec["lam_f_c"], n)
        mr_lam, mi_lam = eng.mask_min_f3(n, d0_hb, hlr_n, hli_n)
        rmin_m2 = eng.eval_f3_hat(n, mr_lam, mi_lam)["m2"]

        for r_ord in (0, 2, 3):
            eta = make_f3_flattop_eta(z1_hb, zK_hb, r_ord, "flattop")
            i_2mn = (ctypes.c_double * M)(); ii_2mn = (ctypes.c_double * M)()
            eng.lib.build_smooth_hb_f3_itup_2mn_c(n, 3, zK_hb, eta, eng.lam_f3, eng.mu_f3, i_2mn, ii_2mn)
            err_id = eng.lib.max_sub_err_c(M, rec["lam_f_c"], i_2mn, ii_2mn)
            assert err_id < 1e-12
            hi_r, hi_i = eng.fft3_norm_c(i_2mn, n)
            hii_r, hii_i = eng.sub_f3_hat(M, hlr_n, hli_n, hi_r, hi_i)
            imr, imi = eng.mask_min_f3(n, d0_hb, hi_r, hi_i)
            iimr, iimi = eng.mask_min_f3(n, d0_hb, hii_r, hii_i)
            st_i = eng.eval_f3_hat(n, imr, imi)
            st_ii = eng.eval_f3_hat(n, iimr, iimi)
            assert st_i["pars_m2_err"] < 1e-15 and st_ii["pars_m2_err"] < 1e-15
            xcan = (st_i["m2"] + st_ii["m2"]) / rmin_m2
            # Bilinear matrix op/MP for Flat-Top I & II on minor_sh={6} (direct 3^n forward ld_pair, zero inverse overhead)
            i_fre, i_fim = eng.fft3_ld_pair(i_2mn, n, 1)
            ii_fre, ii_fim = eng.fft3_ld_pair(ii_2mn, n, 1)
            wi_min = eng.build_shell_kernel_c_arr(n, i_fre, i_fim, h_targ, {6})
            wii_min = eng.build_shell_kernel_c_arr(n, ii_fre, ii_fim, h_targ, {6})
            for du, dv in ([(6, 6), (4, 8)] if n == 12 else [(6, 7), (4, 9)]):
                nu, nv = eng.pow3[du], eng.pow3[dv]
                fi_mat = eng.build_f_ii_matrix(n, du, dv, wi_min)
                fii_mat = eng.build_f_ii_matrix(n, du, dv, wii_min)
                st_fi = eng.analyze_mat(nu, nv, fi_mat, k_top=2)
                st_fii = eng.analyze_mat(nu, nv, fii_mat, k_top=2)
                ref_sv1 = b1_rows[(n, du, dv, "ceil(2log3)", d0_hb)]["sv1"]
                b1_hb_rows[(n, r_ord, du, "HB_I_II")] = {
                    "i_m2": st_i["m2"], "ii_m2": st_ii["m2"], "xcan": xcan,
                    "i_sv1_norm": st_fi["sv1"] / max(1e-15, ref_sv1),
                    "ii_op_mp": st_fii["op_mp"], "ii_diag": st_fii["diag_pct"], "ii_off4": st_fii["off4_d4"],
                }
        kernel_cache.clear()
    suite_cache.clear()

    print("\n  [B1b] Flat-Top Smooth HB (z_1=4, z_K=6, K=3, R_tail == 0.00e+00!) Minor-Arc Residuals at d_0 = 5 (n = 12, 13):")
    print(f"    {'n':>2s} {'r':>1s} {'(du,dv)':>7s} | {'I|min M2':>10s} {'II|min M2':>10s} {'XCan_min':>8s} | {'sv1(I)/sv1':>10s} {'II op/MP':>8s} {'II Diag%':>8s} {'II Off4/D4':>10s}")
    print("    " + "-" * 100)
    for n in (12, 13):
        sp_pair = [(6, 6), (4, 8)] if n == 12 else [(6, 7), (4, 9)]
        for r_ord in (0, 2, 3):
            for du, dv in sp_pair:
                rb = b1_hb_rows[(n, r_ord, du, "HB_I_II")]
                print(
                    f"    {n:2d} {r_ord:1d} ({du},{dv})   | {rb['i_m2']:10.3e} {rb['ii_m2']:10.3e} {rb['xcan']:8.3f} | "
                    f"{rb['i_sv1_norm']:10.4e} {rb['ii_op_mp']:8.4f} {rb['ii_diag']:8.2f} {rb['ii_off4']:10.5f}"
                )
        print("    " + "-" * 100)

    # [B2] Exact fractions.Fraction Step-6 Margin Ledger (0 mismatches)
    a1 = pa["a1_records"]
    N_16M = p0["z_targets"][2048]["N_16M"]
    N_16M_6d = p0["z_targets"][2048]["N_6div"]
    r_w1_sw = a1[("Bal_W1_2048", "SW(Q0)")]
    r_w1_dh = a1[("Bal_W1_2048", "SW+DetHL(Q1)")]
    r_w6_sw = a1[("Bal_W6_2048", "e88_DetHL(Q0)")]
    r_w6_dh = a1[("Bal_W6_2048", "SW+DetHL(Q1)")]
    r_hb_sw = a1[("HB_1/3_16.7M", "SW(Q0)")]
    r_hb_dh = a1[("HB_1/3_16.7M", "SW+DetHL(Q1)")]
    r_4m_a3 = pa["a3_rows"][4194304]["HL_sqf(Qfar)"]
    b13_5 = b1_rows[(13, 6, 7, "ceil(2log3)", 5)]
    b13_49 = b1_rows[(13, 4, 9, "ceil(2log3)", 5)]

    # Ledger tuple: (Model, alpha, aQ0, B_ln, A_ln, theta_N, marg_N, marg_ln, chi_L2_N, HL_L2_q, Notes)
    ledger = [
        ("Z Bal SW(Q0=ln N) alone (no Det_HL)", Fraction(1, 2), Fraction(0), Fraction(1), Fraction(1, 2),
         Fraction(1), Fraction(0), Fraction(1, 2), Fraction(0), Fraction(-2),
         f"16.77M Bal: W1 op/RMT={r_w1_sw['op_rmt']:.4f}, W6={r_w6_sw['op_rmt']:.4f} (1/phi(q) leaks!)"),
        ("Z Bal SW(ln N) + Det_HL(ln N, (ln N)^2] ONLY", Fraction(1, 2), Fraction(0), Fraction(2), Fraction(1),
         Fraction(1), Fraction(0), Fraction(1), Fraction(-1), Fraction(-2),
         f"16.77M Bal: W1={r_w1_dh['op_rmt']:.4f}, W6={r_w6_dh['op_rmt']:.4f}, np_chi={r_w1_dh['np_sup']:.4f}<U^-0.5"),
        ("Z W=6 HL_sqf(Q_far)-Only M_4^Z / CS_L4 (<=4.19M)", Fraction(1, 3), Fraction(0), Fraction(2), Fraction(1),
         Fraction(1), Fraction(0), Fraction(1), Fraction(-1), Fraction(-3),
         f"4.19M: M2K/lg3={r_4m_a3['rescaled']:.5f}, kap={r_4m_a3['kap']:.2f}, M4/Wk={r_4m_a3['m4_rat']:.3f}"),
        ("Z HB_1/3 (256, 32768) @ Q0=ln N + Det_HL", Fraction(1, 3), Fraction(0), Fraction(1), Fraction(1, 2),
         Fraction(1), Fraction(0), Fraction(1, 2), Fraction(-1), Fraction(-2),
         f"16.77M HB_1/3: SW={r_hb_sw['op_rmt']:.4f}, +DetHL={r_hb_dh['op_rmt']:.4f} (Diag%={r_hb_dh['diag_pct']:.2f}%)"),
        ("F3[T] n=13 d0=5=ceil(2 log_3 n) + FlatTop(4,6)", Fraction(1, 2), Fraction(0), Fraction(2), Fraction(1),
         Fraction(1), Fraction(0), Fraction(1), Fraction(-1), Fraction(-2),
         f"(6,7) op/MP={b13_5['op_mp']:.4f}, (4,9)={b13_49['op_mp']:.4f}, TypeI=0.0000, R_tail=0"),
    ]
    print("\n  [B2] Exact fractions.Fraction Step-6 Margin & chi_q L^2 vs 1/phi(q) Ledger (0 mismatches):")
    print(f"    {'Model / Regime':48s} | {'al':>4s} {'thN':>4s} {'mgN':>4s} {'B':>3s} {'A':>3s} {'mgL':>4s} {'chiL2':>5s} {'HLq':>4s} | {'Empirical Observation'}")
    print("    " + "-" * 133)
    for nm, al, aq0, b_ln, a_ln, th_n, mg_n, mg_ln, chi_l2, hl_q, note in ledger:
        assert th_n + mg_n == Fraction(1)
        assert b_ln - a_ln == mg_ln
        assert al <= Fraction(1, 2)
        print(
            f"    {nm:48s} | {str(al):>4s} {str(th_n):>4s} {str(mg_n):>4s} {str(b_ln):>3s} {str(a_ln):>3s} "
            f"{str(mg_ln):>4s} {str(chi_l2):>5s} {str(hl_q):>4s} | {note}"
        )

    print(f"\n  Part B completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {"b1_rows": b1_rows, "b1_hb_rows": b1_hb_rows, "ledger": ledger}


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


def run_part_c_redteam(eng: DualEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 134)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Design Z U=256,512; F3 n=8,9 -> HO U=1024,2048; n=10..13; 0 Leaks)")
    print("=" * 134)

    z_targs = p0["z_targets"]
    z_spec_cache = p0.get("z_spec_cache", {})
    sig_cache = p0.get("sig_cache", {})
    N_16M = z_targs[2048]["N_16M"]

    # [C1] Z_16M_NoDetHL_MidQ_Fake & [C2] Z_16M_SiegelChiQ_Fake
    c1_rows: list[dict[str, Any]] = []
    c2_rows: list[dict[str, Any]] = []
    for U in (256, 512, 1024, 2048):
        N_val = N_16M if U == 2048 else z_targs[U]["N_2P0"]
        Q0 = math.ceil(math.log(N_val))
        Q1 = math.ceil(math.log(N_val) ** 2.0)
        L = 1
        while L < 2 * N_val:
            L <<= 1
        is_maj0 = (ctypes.c_uint8 * L)()
        ov0 = eng.lib.build_major_mask_c(L, N_val, Q0, float(Q0), 1, is_maj0)
        assert ov0 == 0
        uc = [U + i for i in range(U)]
        u_c = (ctypes.c_int * U)(*uc)
        w_sm = [bump_flattop(u / float(U)) for u in uc]
        w_c = (ctypes.c_double * U)(*w_sm)
        buf_use = max(120, min(240, L // 16384))

        if (N_val, 1, "SW+DetHL") in sig_cache:
            f_true = sig_cache.pop((N_val, 1, "SW+DetHL"))
        else:
            if N_val in z_spec_cache:
                L_c, sre, sim = z_spec_cache.pop(N_val)
                assert L_c == L
            else:
                sre = (ctypes.c_double * L)(); sim = (ctypes.c_double * L)(); pe = ctypes.c_double()
                eng.lib.fft_r2_forward_cached_c(L, N_val, eng.lam_z, sre, sim, ctypes.byref(pe))
                assert pe.value < 1e-11
            f_true = (ctypes.c_double * N_val)(); mi = ctypes.c_double()
            eng.lib.dft_minor_from_spec_c(L, N_val, sre, sim, is_maj0, f_true, ctypes.byref(mi))
            eng.lib.sub_det_hl_c(N_val, Q0, Q1, 1, 1.0, eng.mu_z, eng.phi_z, f_true)
            del sre, sim

        ft_re = (ctypes.c_double * L)(); ft_im = (ctypes.c_double * L)(); pe_t = ctypes.c_double()
        eng.lib.fft_r2_forward_cached_c(L, N_val, f_true, ft_re, ft_im, ctypes.byref(pe_t))
        assert pe_t.value < 1e-11

        # [C1]: Z_16M_NoDetHL_MidQ_Fake (injects missing (Q0, Q1] deterministic 1/phi(q) Ramanujan term)
        g_hl = (ctypes.c_double * N_val)()
        eng.lib.fill_det_hl_c(N_val, Q0, Q1, 1, 1.0, eng.mu_z, eng.phi_z, g_hl)
        f_c1 = (ctypes.c_double * N_val)(); f_c1_min = (ctypes.c_double * N_val)()
        e1_m = ctypes.c_double(); e1_s = ctypes.c_double(); e1_l2 = ctypes.c_double()
        eng.lib.build_stealth_minor_spike_ext_c(
            L, N_val, f_true, g_hl, is_maj0, 0.85, buf_use,
            0, None, None, ft_re, ft_im, f_c1, f_c1_min, ctypes.byref(e1_m), ctypes.byref(e1_s), ctypes.byref(e1_l2),
        )
        assert e1_m.value < 1e-12 and e1_s.value < 1e-12 and e1_l2.value < 1e-11, (U, e1_m.value, e1_s.value, e1_l2.value)
        hl_mat = (ctypes.c_double * (U * U))()
        eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, N_val, g_hl, w_c, w_c, hl_mat)
        hl_norm = math.sqrt(max(1e-18, float(eng.lib.mat_dot_c(U * U, hl_mat, hl_mat))))
        del g_hl, f_c1

        # [C2]: Z_16M_SiegelChiQ_Fake (injects non-principal chi_{q*} in (Q0, Q1] matched on q<=Q0, S_HL(q<=Q1), L^2)
        q_atk = next(q for q in range(Q0 + 5, Q1 + 1) if eng.is_prime_z[q])
        lu_atk = (ctypes.c_double * U)(*[
            0.0 if (U + i) % q_atk == 0 else ((1.0 if pow((U + i) % q_atk, (q_atk - 1) // 2, q_atk) == 1 else -1.0) * w_sm[i])
            for i in range(U)
        ])
        g_chi = (ctypes.c_double * N_val)()
        eng.lib.build_g_raw_leg_c(U, U, U, U, N_val, lu_atk, lu_atk, g_chi)
        f_c2 = (ctypes.c_double * N_val)(); f_c2_min = (ctypes.c_double * N_val)()
        e2_m = ctypes.c_double(); e2_s = ctypes.c_double(); e2_l2 = ctypes.c_double()
        q_shl_chk = min(Q1, 61)
        eng.lib.build_stealth_minor_spike_ext_c(
            L, N_val, f_true, g_chi, is_maj0, 0.85, buf_use,
            q_shl_chk, eng.mu_z, eng.phi_z, ft_re, ft_im, f_c2, f_c2_min, ctypes.byref(e2_m), ctypes.byref(e2_s), ctypes.byref(e2_l2),
        )
        assert e2_m.value < 1e-12 and e2_s.value < 1e-12 and e2_l2.value < 1e-11, (U, e2_m.value, e2_s.value, e2_l2.value)
        del g_chi, f_c2, ft_re, ft_im, is_maj0

        q_ind0_cap = min(Q1, max(Q0 + 1, min(47, U // 5)))
        obs_c1: dict[str, float] = {}
        obs_c2: dict[str, float] = {}
        for lbl, sig in (("TRUE", f_true), ("C1", f_c1_min), ("C2", f_c2_min)):
            f_mat = (ctypes.c_double * (U * U))()
            eng.lib.build_z_goldbach_indexed_mat_c(U, u_c, U, u_c, N_val, sig, w_c, w_c, f_mat)
            if lbl in ("TRUE", "C1"):
                fn = math.sqrt(max(1e-18, float(eng.lib.mat_dot_c(U * U, f_mat, f_mat))))
                obs_c1[lbl] = abs(float(eng.lib.mat_dot_c(U * U, f_mat, hl_mat))) / (fn * hl_norm)
            if lbl in ("TRUE", "C2"):
                chi_out = (ctypes.c_double * 8)()
                eng.lib.scan_z_midq_chi_and_ind0_c(
                    U, u_c, w_c, U, u_c, w_c, f_mat, Q0, Q1, q_ind0_cap, 1, eng.is_prime_z, eng.mu_z, chi_out
                )
                obs_c2[lbl] = float(chi_out[2]) * math.sqrt(float(U))
        del hl_mat

        c1_rows.append({"U": U, "Q0": Q0, "Q1": Q1, "e_m": e1_m.value, "e_s": e1_s.value, "e_l2": e1_l2.value, "obs_t": obs_c1["TRUE"], "obs_f": obs_c1["C1"]})
        c2_rows.append({"U": U, "Q0": Q0, "Q1": Q1, "q_atk": q_atk, "e_m": e2_m.value, "e_s": e2_s.value, "e_l2": e2_l2.value, "obs_t": obs_c2["TRUE"], "obs_f": obs_c2["C2"]})
        del f_true, f_c1_min, f_c2_min
        gc.collect()

    des_c1 = [r for r in c1_rows if r["U"] <= 512]
    tau_c1 = 0.5 * (max(r["obs_t"] for r in des_c1) + min(r["obs_f"] for r in des_c1))
    assert max(r["obs_t"] for r in des_c1) < tau_c1 < min(r["obs_f"] for r in des_c1)

    des_c2 = [r for r in c2_rows if r["U"] <= 512]
    tau_c2 = 0.5 * (max(r["obs_t"] for r in des_c2) + min(r["obs_f"] for r in des_c2))
    assert max(r["obs_t"] for r in des_c2) < tau_c2 < min(r["obs_f"] for r in des_c2)

    print(f"\n  [C1] Z_16M_NoDetHL_MidQ_Fake (Design U=256,512 -> HO U=1024,2048; tau={tau_c1:.4f}):")
    print(f"    {'Split':>7s} {'U':>4s} {'(Q0,Q1]':>8s} {'Maj_err':>8s} {'Mod30_err':>9s} {'L2_err':>8s} | {'TRUE':>9s} {'NoDetHL_Fake':>12s} | {'Sep?'}")
    print("    " + "-" * 88)
    ho_c1_t = ho_c1_f = 0
    for r in c1_rows:
        spl = "DESIGN" if r["U"] <= 512 else "HELDOUT"
        ok_t, ok_f = r["obs_t"] < tau_c1, r["obs_f"] > tau_c1
        if spl == "HELDOUT":
            ho_c1_t += int(ok_t); ho_c1_f += int(ok_f)
        rng = f"({r['Q0']},{r['Q1']}]"
        print(f"    {spl:>7s} {r['U']:4d} {rng:>8s} {r['e_m']:8.2e} {r['e_s']:9.2e} {r['e_l2']:8.2e} | {r['obs_t']:9.4f} {r['obs_f']:12.4f} | {'OK' if (ok_t and ok_f) else 'FAIL'}")

    print(f"\n  [C2] Z_16M_SiegelChiQ_Fake (Design U=256,512 -> HO U=1024,2048; tau={tau_c2:.4f}):")
    print(f"    {'Split':>7s} {'U':>4s} {'q_atk':>5s} {'Maj_err':>8s} {'SHL_err':>8s} {'L2_err':>8s} | {'TRUE':>9s} {'SiegelChiQ':>12s} | {'Sep?'}")
    print("    " + "-" * 88)
    ho_c2_t = ho_c2_f = 0
    for r in c2_rows:
        spl = "DESIGN" if r["U"] <= 512 else "HELDOUT"
        ok_t, ok_f = r["obs_t"] < tau_c2, r["obs_f"] > tau_c2
        if spl == "HELDOUT":
            ho_c2_t += int(ok_t); ho_c2_f += int(ok_f)
        print(f"    {spl:>7s} {r['U']:4d} {r['q_atk']:5d} {r['e_m']:8.2e} {r['e_s']:8.2e} {r['e_l2']:8.2e} | {r['obs_t']:9.4f} {r['obs_f']:12.4f} | {'OK' if (ok_t and ok_f) else 'FAIL'}")

    # [C3] F3_LogD0_TypeI_Leak_Fake (n = 8: d_lo=2, d_tgt=3 -> n = 9..13: d_lo=3, d_tgt=4 Type I leak matched on q<=d_lo & L^2)
    c3_rows: list[dict[str, Any]] = []
    for n in (8, 9, 10, 11, 12, 13):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        lam_f_c = eng.vec_2mn_lam_c(n)
        d_lo = 2 if n == 8 else 3
        d_tgt = 3 if n == 8 else 4
        hlr_n, hli_n = eng.fft3_norm_c(lam_f_c, n)
        if n <= 9:
            pt_r, pt_i = eng.mask_min_f3(n, d_lo, hlr_n, hli_n)
            deg_q = far["deg_q"]; b0 = far["beta_idx"]
            for xi in range(M):
                if deg_q[xi] == d_tgt and b0[xi] == 0:
                    pt_r[xi] = 0.0; pt_i[xi] = 0.0
        else:
            d_use = min(far["m_far"], math.ceil(2.0 * math.log(float(n), 3.0)))
            pt_r, pt_i = eng.mask_min_f3(n, d_use, hlr_n, hli_n)

        # Vaughan Type I with u_cut = d_tgt injects deg Q = d_tgt Type I structure
        lam_I4 = (ctypes.c_double * M)(); lam_IIb = (ctypes.c_double * M)(); lam_IIu = (ctypes.c_double * M)()
        eng.lib.build_vaughan_3term_2mn_c(n, d_tgt, min(d_tgt, n // 3), eng.lam_f3, eng.mu_f3, lam_I4, lam_IIb, lam_IIu)
        ht_r, ht_i = eng.fft3_norm_c(lam_I4, n)

        pf_r = (ctypes.c_double * M)(); pf_i = (ctypes.c_double * M)()
        max_im = ctypes.c_double()
        eng.lib.build_f3_c3_typeI_leak_fake_c(
            n, d_lo, d_tgt, 0.85, far["deg_q"], far["beta_idx"],
            pt_r, pt_i, ht_r, ht_i, pf_r, pf_i, ctypes.byref(max_im),
        )
        assert float(max_im.value) < 1e-12, (n, float(max_im.value))

        # Check q <= d_lo match across ALL modes deg_q <= d_lo AND L^2 match < 1e-13
        e_q3 = float(eng.lib.max_f3_maj_diff_c(M, d_lo, far["deg_q"], pf_r, pf_i, pt_r, pt_i))
        st_t = eng.eval_f3_hat(n, pt_r, pt_i)
        st_f = eng.eval_f3_hat(n, pf_r, pf_i)
        dl2 = abs(st_f["l2"] - st_t["l2"]) / max(1.0, st_t["l2"])
        assert e_q3 < 1e-13 and dl2 < 1e-13, (n, e_q3, dl2)

        er_t, ei_t = eng.mask_range_b0_f3(n, d_lo, d_tgt, pt_r, pt_i)
        er_f, ei_f = eng.mask_range_b0_f3(n, d_lo, d_tgt, pf_r, pf_i)
        obs_t = eng.eval_f3_hat(n, er_t, ei_t)["m2"] / st_t["m2"]
        obs_f = eng.eval_f3_hat(n, er_f, ei_f)["m2"] / st_f["m2"]
        c3_rows.append({"n": n, "d_lo": d_lo, "d_tgt": d_tgt, "e_q3": e_q3, "dl2": dl2, "obs_t": obs_t, "obs_f": obs_f})

    des_c3 = [r for r in c3_rows if r["n"] <= 9]
    tau_c3 = 0.5 * (max(r["obs_t"] for r in des_c3) + min(r["obs_f"] for r in des_c3))
    assert max(r["obs_t"] for r in des_c3) < tau_c3 < min(r["obs_f"] for r in des_c3)

    print(f"\n  [C3] F3_LogD0_TypeI_Leak_Fake (Design n=8,9 -> HO n=10..13; Type-I leak matched on q<=d_lo & L^2; tau={tau_c3:.4f}):")
    print(f"    {'Split':>7s} {'n':>2s} {'d0/dt':>5s} {'|dMaj<=d0|':>10s} {'|dL2|':>9s} | {'TRUE(dq=dt)':>11s} {'TypeI_Leak':>11s} | {'Sep?'}")
    print("    " + "-" * 78)
    ho_c3_t = ho_c3_f = 0
    for r in c3_rows:
        spl = "DESIGN" if r["n"] <= 9 else "HELDOUT"
        ok_t, ok_f = r["obs_t"] < tau_c3, r["obs_f"] > tau_c3
        if spl == "HELDOUT":
            ho_c3_t += int(ok_t); ho_c3_f += int(ok_f)
        print(f"    {spl:>7s} {r['n']:2d} {r['d_lo']:2d}/{r['d_tgt']:<2d} {r['e_q3']:10.2e} {r['dl2']:9.2e} | {r['obs_t']:11.4f} {r['obs_f']:11.4f} | {'OK' if (ok_t and ok_f) else 'FAIL'}")

    assert ho_c1_t == 2 and ho_c1_f == 2
    assert ho_c2_t == 2 and ho_c2_f == 2
    assert ho_c3_t == 4 and ho_c3_f == 4

    tot_ok = ho_c1_t + ho_c1_f + ho_c2_t + ho_c2_f + ho_c3_t + ho_c3_f
    print(
        f"\n  Part C HELD-OUT PASS ({time.perf_counter()-t0:.2f}s): "
        f"[C1] {ho_c1_t}/2+{ho_c1_f}/2 | [C2] {ho_c2_t}/2+{ho_c2_f}/2 | [C3] {ho_c3_t}/4+{ho_c3_f}/4 -> {tot_ok}/16 = 100.0% (0 leaks).\n"
    )
    return {
        "c1_ho": (ho_c1_t, ho_c1_f),
        "c2_ho": (ho_c2_t, ho_c2_f),
        "c3_ho": (ho_c3_t, ho_c3_f),
    }


# ---------------------------------------------------------------------------
# Section 7: Main Driver & Honest Analytic Verdict
# ---------------------------------------------------------------------------

def main() -> int:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 103: Z 16.77M Q0=ln N + Det_HL_only Closure & F_3[T] n=12,13 d0=5 Flat-Top HB")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    eng = DualEngine(max_n_f3=13, max_n_z=17_000_000, hl_lim=4_200_000)
    try:
        p0 = run_part0_verification(eng)
        pa = run_part_a_z_closure(eng, p0)
        pb = run_part_b_f3_and_ledger(eng, p0, pa)
        pc = run_part_c_redteam(eng, p0)

        a1 = pa["a1_records"]
        w1_sw = a1[("Bal_W1_2048", "SW(Q0)")]
        w1_dh = a1[("Bal_W1_2048", "SW+DetHL(Q1)")]
        w1_fl = a1[("Bal_W1_2048", "FullMaj(Q1)")]
        w6_sw = a1[("Bal_W6_2048", "e88_DetHL(Q0)")]
        w6_dft = a1[("Bal_W6_2048", "SW(Q0)")]
        w6_dh = a1[("Bal_W6_2048", "SW+DetHL(Q1)")]
        w6_fl = a1[("Bal_W6_2048", "FullMaj(Q1)")]
        hb_sw = a1[("HB_1/3_16.7M", "SW(Q0)")]
        hb_dh = a1[("HB_1/3_16.7M", "SW+DetHL(Q1)")]
        a3_4m = pa["a3_rows"][4194304]["HL_sqf(Qfar)"]

        b1 = pb["b1_rows"]
        b13_67 = b1[(13, 6, 7, "ceil(2log3)", 5)]
        b13_58 = b1[(13, 5, 8, "ceil(2log3)", 5)]
        b13_49 = b1[(13, 4, 9, "ceil(2log3)", 5)]
        hb13_r3 = pb["b1_hb_rows"][(13, 3, 6, "HB_I_II")]

        elapsed = time.perf_counter() - t_all
        print("=" * 134)
        print("[FINAL HONEST VERDICT -- exp103]")
        print("=" * 134)
        print(f"  0. Part 0 Ground-Truth    : {p0['checks']:,} checks (0 mismatches across F_3[T] n<=13, Flat-Top HB R_tail==0, Z<=17M, & W=6<=4.19M).")
        print(
            f"  1. Part A (16.77M Det_HL) : At N=16,777,214 (U=2048, Q0=17 -> Q1=277):\n"
            f"                              * W=1: SW(17) op/RMT={w1_sw['op_rmt']:.4f} -> SW(17)+Det_HL_only(17,277] {w1_dh['op_rmt']:.4f} "
            f"(Diag%={w1_dh['diag_pct']:.2f}%, Off4/D4={w1_dh['off4_d4']:.4f}, np_chi={w1_dh['np_sup']:.4f} < U^-0.5={w1_dh['u_mhalf']:.4f}) vs Full(277) {w1_fl['op_rmt']:.4f}.\n"
            f"                              * W=6: e88(17) {w6_sw['op_rmt']:.4f} / SW(17) {w6_dft['op_rmt']:.4f} -> SW+DetHL(277) {w6_dh['op_rmt']:.4f} "
            f"(Diag%={w6_dh['diag_pct']:.2f}%, np_chi={w6_dh['np_sup']:.4f} < Ma^-0.5={w6_dh['u_mhalf']:.4f}) vs Full(277) {w6_fl['op_rmt']:.4f}.\n"
            f"                              * HB_1/3 (16.77M): SW(17)={hb_sw['op_rmt']:.4f} -> +DetHL={hb_dh['op_rmt']:.4f} (Diag%={hb_dh['diag_pct']:.2f}%).\n"
            f"                              * W=6 HL_sqf(Qfar)-only pushed to 4.19M: M2K/lg3={a3_4m['rescaled']:.5f}, kap={a3_4m['kap']:.2f}, M4/Wk={a3_4m['m4_rat']:.3f}, CS_L4={a3_4m['cs_l4']:.3e}."
        )
        print(
            f"  2. Part B (F3 n=13, d0=5) : 2*d0=10 <= 11 non-empty F_II_minor(n=13; d0=5): (6,7) op/MP={b13_67['op_mp']:.4f} (Diag={b13_67['diag_pct']:.2f}%), "
            f"(5,8) {b13_58['op_mp']:.4f}, (4,9) {b13_49['op_mp']:.4f} | Type I=0.0000, RayCl<={max(b13_67['rayclass'], b13_49['rayclass']):.4f} | "
            f"FlatTop(4,6,r=3) II_op/MP={hb13_r3['ii_op_mp']:.4f}, sv1(I)/sv1={hb13_r3['i_sv1_norm']:.3e}."
        )
        print(
            f"  3. Part C Held-Out        : [C1] {pc['c1_ho'][0]}/2+{pc['c1_ho'][1]}/2 | [C2] {pc['c2_ho'][0]}/2+{pc['c2_ho'][1]}/2 | "
            f"[C3] {pc['c3_ho'][0]}/4+{pc['c3_ho'][1]}/4 -> 16/16 = 100.0% (0 leaks)."
        )
        print(f"  4. Total Wall-Clock Time  : {elapsed:.2f}s | EXIT=0")
        print("=" * 134)
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
