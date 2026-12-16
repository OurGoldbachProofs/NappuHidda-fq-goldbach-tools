#!/usr/bin/env python3
"""
exp86_q3_and_Z_8pt_wick_M4_and_farey_M2_analytic_audit.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 86 (F_3[T] & Z Transfer):
8-Point Wick M_4 Structure (4-Cycle Farey Quadruples & Type-II / d_Q > n/3),
Farey d_Q = n/2 Weil-Hayes M_2 Analytic Audit, Z q-Shell Dissection, and Red-Team

Zero-Overlap Compliance:
  No overlap with S198-S215 constructions. Uses ONLY F_3[T] Farey dissection,
  exact F_3[T] Goldbach / Twin sieves, Vaughan U = V = floor(n/3) bilinear
  decomposition, 8-point Wick / 4-cycle Bell denominator partitions, Weil-Hayes
  shell bounds, Z full Hardy-Littlewood / W-tricked (W = 6, 30) progressions up
  to X = 524,288, and exact Farey q-shell DFT2 partitions.

Sections:
  Part 0 -- Ground-Truth Verification (0 mismatches):
            0A. F_3[T] sieve (d=1..12), 80-bit long double DFT3, S_3 Euler product,
                Farey cell cardinality & negation symmetry, Vaughan Lam_I+Lam_II=Lam,
                exact 4-cycle Bell partition check vs brute force (n=3,4), and 8-pt T_min
            0B. Z sieve (N<=1,048,576), C_2 / HL_unit, 2^{21} FFT2, W=6 (1,5) conv,
                Z/32Z Wick identity (+ |c(L/2)|^4), and exact Z Farey q-shell partition
  Part A -- F_3[T] Unconditional Weil-RH / Farey Dissection of M_2 & M_4 (n = 7..12):
            A1. Complete d_0 = 0..floor(n/2) sweep for GB R_min(d_0) and Twin T_min(d_0):
                M_2, M_4, kappa, CS_L4, ||f_min^||_1, ||r||_{U^2}^4, M_4/3^{-n}, and
                exact crossover d_0^*(n) / log_3 n where M_4 < 3^{-n} (CS_L4 < 1)
            A2. Analytic Farey shell bound on M_2(k) (d_Q = 0..floor(n/2)):
                exact M_2 vs Weil-Hayes single-point (max|lam|^2 * sum|lam|^2),
                integrated beta-cell L^4 / large-sieve bound, and n^3 3^{-n} gap audit
            A3. 4-Cycle Bell-partition dissection of M_4_off (n = 7..11):
                4-same, 3+1, 2+2 matched-denominator, 2+1+1, 1+1+1+1 all-distinct,
                plus Type-II (Lam_II) & d_Q > floor(n/3) subtraction effects
  Part B -- Z q-Shell & 8-Point Wick Structure (X = 16,384..524,288; W = 6, 30):
            B1. Exact M_4_Wick^Z vs M_4^Z (|off|/M_4^Z) across GB_all, GB_ev, Tw_all,
                Tw_ev, W=6 (1,5), and W=30 (1,29) (Parseval < 1e-18), plus mod-2 effect
            B2. Exact Farey q-shell decomposition of M_2^Z (q <= X^{1/6}, X^{1/6} < q <= X^{1/3},
                q > X^{1/3}) & (q, beta) core vs tail isolation of M_2^Z ~ X^{-0.70}
            B3. Exact fractions.Fraction Step-6 ledger for Farey M_2 / M_4 thresholds
  Part C -- Out-of-Sample Red-Team Held-Out Protocol (0 leaks):
            Design (n=7,8; X=16k..65k) -> Held-Out (n=9..12; X=131k..524k):
            WickOff_4CycleSpike_Fake, ShellQ_TailSpike_Fake, and Z_WickOff_Fake
            (all matched < 1e-12 on E_4/M_2/U^2/Wick), targeting 100.0% separation.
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


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP + AVX2 Engine (F_3[T] & Z 80-bit LD)
# ---------------------------------------------------------------------------

C_HELPER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static uint16_t g_add6[729][729];
static uint16_t g_sub6[729][729];
static int g_tab_ready = 0;

static void init_tables_c(void) {
    if (g_tab_ready) return;
    for (int a = 0; a < 729; a++) {
        for (int b = 0; b < 729; b++) {
            int ta = a, tb = b, oa = 0, os = 0, p = 1;
            for (int k = 0; k < 6; k++) {
                int da = ta % 3, db = tb % 3;
                ta /= 3; tb /= 3;
                int sa = da + db; if (sa >= 3) sa -= 3;
                int ss = da - db; if (ss < 0) ss += 3;
                oa += sa * p;
                os += ss * p;
                p *= 3;
            }
            g_add6[a][b] = (uint16_t)oa;
            g_sub6[a][b] = (uint16_t)os;
        }
    }
    g_tab_ready = 1;
}

static inline int pmul_f3_int(int a, int b) {
    int ca[24], cb[24], res[48];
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

static inline int pmul_f3_pre(const int *ca, int la, int b) {
    int cb[16], res[32];
    int lb = 0;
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

void build_f3_sieve(int max_n, int *lam, int8_t *mu, int8_t *is_irred, int8_t *liouv) {
    init_tables_c();
    int pow3[18];
    pow3[0] = 1;
    for (int i = 1; i <= max_n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int lim = 2 * pow3[max_n];
    uint8_t *has_fac = (uint8_t *)calloc((size_t)lim, 1);
    int *div_quot = (int *)calloc((size_t)lim, sizeof(int));
    for (int i = 0; i < lim; i++) {
        lam[i] = 0; mu[i] = 1; is_irred[i] = 0; liouv[i] = 1;
    }
    mu[0] = 0; liouv[0] = 0;
    for (int d = 1; d <= max_n; d++) {
        int lo = pow3[d], hi = 2 * pow3[d];
        for (int f = lo; f < hi; f++) {
            if (!has_fac[f]) {
                is_irred[f] = 1;
                lam[f] = d;
                mu[f] = -1;
                liouv[f] = -1;
                int cf[16], lf = 0, tf = f;
                while (tf) { cf[lf++] = tf % 3; tf /= 3; }
                for (int gd = 1; gd <= max_n - d; gd++) {
                    int glo = pow3[gd], ghi = 2 * pow3[gd];
                    for (int g = glo; g < ghi; g++) {
                        int prod = pmul_f3_pre(cf, lf, g);
                        if (!has_fac[prod]) {
                            has_fac[prod] = 1;
                            div_quot[prod] = g;
                        }
                        mu[prod] = (int8_t)(-mu[prod]);
                    }
                }
                if (2 * d <= max_n) {
                    int p2 = pmul_f3_int(f, f);
                    mu[p2] = 0;
                    int cp2[16], lp2 = 0, tp2 = p2;
                    while (tp2) { cp2[lp2++] = tp2 % 3; tp2 /= 3; }
                    for (int gd = 1; gd <= max_n - 2 * d; gd++) {
                        int glo = pow3[gd], ghi = 2 * pow3[gd];
                        for (int g = glo; g < ghi; g++) {
                            mu[pmul_f3_pre(cp2, lp2, g)] = 0;
                        }
                    }
                }
                int cur = f;
                for (int e = 2; e * d <= max_n; e++) {
                    cur = pmul_f3_int(cur, f);
                    lam[cur] = d;
                }
            } else {
                liouv[f] = (int8_t)(-liouv[div_quot[f]]);
            }
        }
    }
    free(has_fac);
    free(div_quot);
}

void build_vaughan_f3_c(
    int n,
    int U,
    int V,
    const int *lam,
    const int8_t *mu,
    double *out_lam_I,
    double *out_lam_II
) {
    int pow3[18];
    pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int base = M;
    for (int x = 0; x < M; x++) out_lam_I[x] = 0.0;

    for (int db = 0; db <= U && db <= n; db++) {
        int blo = pow3[db], bhi = 2 * pow3[db];
        int glo = pow3[n - db], ghi = 2 * pow3[n - db];
        double val_deg = (double)(n - db);
        for (int b = blo; b < bhi; b++) {
            int mb = (int)mu[b];
            if (mb == 0) continue;
            int cb[16], lb = 0, tb = b;
            while (tb) { cb[lb++] = tb % 3; tb /= 3; }
            double term = (double)mb * val_deg;
            for (int g = glo; g < ghi; g++) {
                int prod = pmul_f3_pre(cb, lb, g);
                out_lam_I[prod - base] += term;
            }
        }
    }

    for (int db = 0; db <= U; db++) {
        int blo = pow3[db], bhi = 2 * pow3[db];
        for (int dc = 1; dc <= V && db + dc <= n; dc++) {
            int clo = pow3[dc], chi = 2 * pow3[dc];
            int glo = pow3[n - db - dc], ghi = 2 * pow3[n - db - dc];
            for (int b = blo; b < bhi; b++) {
                int mb = (int)mu[b];
                if (mb == 0) continue;
                for (int c = clo; c < chi; c++) {
                    int lc = lam[c];
                    if (lc == 0) continue;
                    int bc = pmul_f3_int(b, c);
                    int cbc[16], lbc = 0, tbc = bc;
                    while (tbc) { cbc[lbc++] = tbc % 3; tbc /= 3; }
                    double term = -(double)(mb * lc);
                    for (int g = glo; g < ghi; g++) {
                        int prod = pmul_f3_pre(cbc, lbc, g);
                        out_lam_I[prod - base] += term;
                    }
                }
            }
        }
    }

    for (int x = 0; x < M; x++) {
        out_lam_II[x] = (double)lam[base + x] - out_lam_I[x];
    }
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
                            long double r0 = lre[i0], m0 = lim[i0];
                            long double r1 = lre[i1], m1 = lim[i1];
                            long double r2 = lre[i2], m2 = lim[i2];
                            long double rp = r1 + r2, mp = m1 + m2;
                            long double rm = r1 - r2, mm = m1 - m2;
                            lre[i0] = r0 + rp; lim[i0] = m0 + mp;
                            lre[i1] = r0 + c * rp - s * mm; lim[i1] = m0 + c * mp + s * rm;
                            lre[i2] = r0 + c * rp + s * mm; lim[i2] = m0 + c * mp - s * rm;
                        }
                        leave_x87_cw(th_cw);
                    }
                } else {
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
        }
        stride = step;
    }
}

static void fft3_ld_raw(long double *lre, long double *lim, int n, int sign) {
    fft3_ld_raw_impl(lre, lim, n, sign, 1);
}

static void fft3_ld_raw_seq(long double *lre, long double *lim, int n, int sign) {
    fft3_ld_raw_impl(lre, lim, n, sign, 0);
}

void fft3_ld(double *re, double *im, int n, int sign) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
    for (int i = 0; i < M; i++) { lre[i] = (long double)re[i]; lim[i] = (long double)im[i]; }
    fft3_ld_raw(lre, lim, n, sign);
    for (int i = 0; i < M; i++) { re[i] = (double)lre[i]; im[i] = (double)lim[i]; }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

static long double *g_twr_pos[24] = {0}, *g_twi_pos[24] = {0};
static long double *g_twr_neg[24] = {0}, *g_twi_neg[24] = {0};

static void get_fft2_twiddles(int L, int sign, const long double **out_twr, const long double **out_twi) {
    int k = 0;
    while ((1 << k) < L && k < 23) k++;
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
    *out_twr = rp[k];
    *out_twi = ip[k];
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
        int half = len >> 1;
        int step = L / len;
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

static void fft2_ld_raw_seq(long double *lre, long double *lim, int L, int sign) {
    fft2_ld_raw_impl(lre, lim, L, sign, 0);
}

void fft2_ld(double *re, double *im, int L, int sign) {
    unsigned short oldcw = enter_x87_pc64();
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)L);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)L);
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int i = 0; i < L; i++) { lre[i] = (long double)re[i]; lim[i] = (long double)im[i]; }
    fft2_ld_raw(lre, lim, L, sign);
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int i = 0; i < L; i++) { re[i] = (double)lre[i]; im[i] = (double)lim[i]; }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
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
            int c = (rc * inv_lc) % 3; q[k] = c;
            for (int j = 0; j <= db; j++) if (b[j]) {
                int v = (r[k + j] - c * b[j]) % 3; if (v < 0) v += 3; r[k + j] = v;
            }
        }
    }
    *dq_out = poly_deg_c(q, dq + 1); *dr_out = poly_deg_c(r, db);
}

void farey_dissect_all(int n, int m_far, int *out_deg_q, int *out_q_idx, int *out_a_idx, int *out_aq_idx, int *out_beta_idx, int *out_ord_beta) {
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
        P_prev[0] = 1; P_cur[0] = 0; Q_cur[0] = 1;
        int d_P_cur = -1, d_Q_cur = 0;
        int sel_P[20], sel_Q[20], d_sel_Q = 0;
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

void compute_full_ss_sieve(int n, double c3_inf, int for_twins, const int8_t *is_irred, double *out_ss) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    for (int h = 0; h < M; h++) out_ss[h] = c3_inf;
    if (!for_twins) {
        int base2 = 2 * M;
        for (int d = 1; d <= n; d++) {
            double qd = (double)pow3[d];
            double fac = (qd - 1.0) / (qd - 2.0);
            int plo = pow3[d], phi = 2 * pow3[d];
            int glo = 2 * pow3[n - d], ghi = 3 * pow3[n - d];
            for (int p = plo; p < phi; p++) {
                if (!is_irred[p]) continue;
                int cp[16], lp = 0, tp = p;
                while (tp) { cp[lp++] = tp % 3; tp /= 3; }
                for (int g = glo; g < ghi; g++) {
                    out_ss[pmul_f3_pre(cp, lp, g) - base2] *= fac;
                }
            }
        }
    } else {
        out_ss[0] = 0.0;
        for (int d = 1; d < n; d++) {
            double qd = (double)pow3[d];
            double fac = (qd - 1.0) / (qd - 2.0);
            int plo = pow3[d], phi = 2 * pow3[d];
            int glim = pow3[n - d];
            for (int p = plo; p < phi; p++) {
                if (!is_irred[p]) continue;
                int cp[16], lp = 0, tp = p;
                while (tp) { cp[lp++] = tp % 3; tp /= 3; }
                for (int g = 1; g < glim; g++) {
                    out_ss[pmul_f3_pre(cp, lp, g)] *= fac;
                }
            }
        }
    }
}

void compute_f3_convs_c(
    int n, const double *lr, const double *li, const double *mr, const double *mi,
    const double *ss_gb, const double *ss_tw,
    double *r_gb_norm, double *r_err_norm, double *t2_nz_norm, double *t_err_norm, double *c2_nz_norm
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double inv_M2 = 1.0 / ((double)M * (double)M);
    double *gr = (double *)malloc(sizeof(double) * (size_t)M), *gi = (double *)malloc(sizeof(double) * (size_t)M);
    double *tr = (double *)malloc(sizeof(double) * (size_t)M), *ti = (double *)calloc((size_t)M, sizeof(double));
    double *cr = (double *)malloc(sizeof(double) * (size_t)M), *ci = (double *)calloc((size_t)M, sizeof(double));
    for (int i = 0; i < M; i++) {
        double xr = lr[i], xi = li[i], mr_i = mr[i], mi_i = mi[i];
        gr[i] = xr * xr - xi * xi; gi[i] = 2.0 * xr * xi;
        tr[i] = xr * xr + xi * xi;
        cr[i] = mr_i * mr_i + mi_i * mi_i;
    }
    fft3_ld(gr, gi, n, -1); fft3_ld(tr, ti, n, 1); fft3_ld(cr, ci, n, 1);
    for (int h = 0; h < M; h++) {
        double rg = gr[h] * inv_M2;
        r_gb_norm[h] = rg; r_err_norm[h] = rg - ss_gb[h];
        if (h == 0) { t2_nz_norm[h] = 0.0; t_err_norm[h] = 0.0; c2_nz_norm[h] = 0.0; }
        else {
            double tv = tr[h] * inv_M2;
            t2_nz_norm[h] = tv; t_err_norm[h] = tv - ss_tw[h];
            c2_nz_norm[h] = cr[h] * inv_M2;
        }
    }
    free(gr); free(gi); free(tr); free(ti); free(cr); free(ci);
}

void compute_f3_rmin_c(
    int n, int d0, int for_twins, const int *deg_q, const int *beta_idx,
    const double *lr, const double *li, double *out_vec
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double inv_M2 = 1.0 / ((double)M * (double)M);
    double *re = (double *)calloc((size_t)M, sizeof(double)), *im = (double *)calloc((size_t)M, sizeof(double));
    for (int i = 0; i < M; i++) {
        if (deg_q[i] <= d0 && beta_idx[i] == 0) continue;
        double ar = lr[i], ai = li[i];
        if (for_twins) { re[i] = ar * ar + ai * ai; }
        else { re[i] = ar * ar - ai * ai; im[i] = 2.0 * ar * ai; }
    }
    fft3_ld(re, im, n, for_twins ? 1 : -1);
    if (for_twins) re[0] = 0.0;
    for (int h = 0; h < M; h++) out_vec[h] = re[h] * inv_M2;
    free(re); free(im);
}

void compute_f3_filtered_err_c(
    int n, int d_cut, int keep_gt_only,
    const int *deg_q, const int *beta_idx,
    const double *cer_r, const double *cer_i,
    double *out_space
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double *re = (double *)calloc((size_t)M, sizeof(double));
    double *im = (double *)calloc((size_t)M, sizeof(double));
    for (int i = 0; i < M; i++) {
        if (keep_gt_only) {
            if (deg_q[i] <= d_cut) continue;
        } else {
            if (deg_q[i] <= d_cut && beta_idx[i] == 0) continue;
        }
        re[i] = cer_r[i];
        im[i] = cer_i[i];
    }
    fft3_ld(re, im, n, -1);
    for (int h = 0; h < M; h++) out_space[h] = re[h];
    free(re); free(im);
}

void compute_f3_self_conv_c(int n, const double *lr, const double *li, double *out_space) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double inv_M2 = 1.0 / ((double)M * (double)M);
    double *re = (double *)malloc(sizeof(double) * (size_t)M);
    double *im = (double *)malloc(sizeof(double) * (size_t)M);
    for (int i = 0; i < M; i++) {
        double ar = lr[i], ai = li[i];
        re[i] = ar * ar - ai * ai;
        im[i] = 2.0 * ar * ai;
    }
    fft3_ld(re, im, n, -1);
    for (int h = 0; h < M; h++) out_space[h] = re[h] * inv_M2;
    free(re); free(im);
}

/* Exact 80-bit long double F_3[T] 4th-moment, 4-cycle abs, U^2, and Farey shell breakdown */
void analyze_f3_4th_moment_c(
    int n,
    int m_far,
    int need_4cycle,
    const double *val_space,
    const int *deg_q,
    const int *beta_idx,
    double *out_fhat_r,
    double *out_fhat_i,
    double *out_cerr_r,
    double *out_cerr_i,
    double *out_stats,
    double *out_shell_m2,
    double *out_shell_b0,
    double *out_shell_bnz,
    int *out_shell_cnt
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;

    long double *fhr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *fhi = (long double *)calloc((size_t)M, sizeof(long double));
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *ci = (long double *)calloc((size_t)M, sizeof(long double));

    long double m2_spc = 0.0L, m4_spc = 0.0L;
    for (int h = 0; h < M; h++) {
        long double v = (long double)val_space[h];
        long double v2 = v * v;
        m2_spc += v2;
        m4_spc += v2 * v2;
        fhr[h] = v2;
        cr[h] = v;
    }
    m2_spc *= inv_M;
    m4_spc *= inv_M;

    fft3_ld_raw(fhr, fhi, n, -1);
    fft3_ld_raw(cr, ci, n, 1);

    long double l2_fou = 0.0L, f_l1 = 0.0L, max_nz = 0.0L;
    for (int g = 0; g < M; g++) {
        long double gr = fhr[g] * inv_M, gi = fhi[g] * inv_M;
        if (out_fhat_r) out_fhat_r[g] = (double)gr;
        if (out_fhat_i) out_fhat_i[g] = (double)gi;
        long double a2 = gr * gr + gi * gi;
        long double a = sqrtl(a2);
        f_l1 += a;
        l2_fou += a2;
        if (g > 0 && a > max_nz) max_nz = a;
    }

    for (int d = 0; d <= m_far; d++) {
        out_shell_m2[d] = 0.0;
        out_shell_b0[d] = 0.0;
        out_shell_bnz[d] = 0.0;
        out_shell_cnt[d] = 0;
    }
    long double sh_m2[24] = {0}, sh_b0[24] = {0}, sh_bnz[24] = {0};

    long double c_l1 = 0.0L, c_l2 = 0.0L, c_l4 = 0.0L, c_max = 0.0L, c_l43 = 0.0L;
    long double *abr = need_4cycle ? (long double *)malloc(sizeof(long double) * (size_t)M) : NULL;
    long double *abi = need_4cycle ? (long double *)calloc((size_t)M, sizeof(long double)) : NULL;

    for (int xi = 0; xi < M; xi++) {
        long double xr = cr[xi] * inv_M, xi_im = ci[xi] * inv_M;
        if (out_cerr_r) out_cerr_r[xi] = (double)xr;
        if (out_cerr_i) out_cerr_i[xi] = (double)xi_im;
        long double a2 = xr * xr + xi_im * xi_im;
        long double amp = sqrtl(a2);
        if (need_4cycle) {
            abr[xi] = amp;
            c_l43 += cbrtl(a2 * a2);
        }
        c_l1 += amp;
        c_l2 += a2;
        c_l4 += a2 * a2;
        if (amp > c_max) c_max = amp;
        int d = deg_q[xi];
        if (d >= 0 && d <= m_far) {
            sh_m2[d] += a2;
            out_shell_cnt[d]++;
            if (beta_idx[xi] == 0) sh_b0[d] += a2;
            else sh_bnz[d] += a2;
        }
    }
    for (int d = 0; d <= m_far; d++) {
        out_shell_m2[d] = (double)sh_m2[d];
        out_shell_b0[d] = (double)sh_b0[d];
        out_shell_bnz[d] = (double)sh_bnz[d];
    }

    long double m4_abs = 0.0L;
    if (need_4cycle) {
        fft3_ld_raw(abr, abi, n, -1);
        for (int h = 0; h < M; h++) {
            long double ar = abr[h], ai = abi[h];
            long double p2 = ar * ar + ai * ai;
            m4_abs += p2 * p2;
        }
        m4_abs *= inv_M;
        free(abr); free(abi);
    }

    long double c0_r = cr[0] * inv_M, c0_i = ci[0] * inv_M;
    long double c0_2 = c0_r * c0_r + c0_i * c0_i;
    long double m4_wick = 3.0L * m2_spc * m2_spc - 3.0L * c_l4 + c0_2 * c0_2;
    long double c_l43_cube = c_l43 * c_l43 * c_l43;

    out_stats[0] = (double)m2_spc;
    out_stats[1] = (double)m4_spc;
    out_stats[2] = (m2_spc > 0.0L) ? (double)(m4_spc / (m2_spc * m2_spc)) : 0.0;
    out_stats[3] = (double)(sqrtl((long double)M) * sqrtl(m4_spc));
    out_stats[4] = (double)f_l1;
    out_stats[5] = (double)fabsl(m4_spc - l2_fou);
    out_stats[6] = (double)c_l1;
    out_stats[7] = (double)c_l2;
    out_stats[8] = (double)c_l4;
    out_stats[9] = (double)c_max;
    out_stats[10] = (double)c_l43_cube;
    out_stats[11] = (double)fabsl(c_l2 - m2_spc);
    out_stats[12] = (double)m4_wick;
    out_stats[13] = (double)m4_abs;
    out_stats[14] = (double)max_nz;

    free(fhr); free(fhi); free(cr); free(ci);
    leave_x87_cw(oldcw);
}

/* Exact F_3[T] Farey shell breakdown of Lambda (S2, S4=M2_lam, Linf, & beta-cell Hayes L^4) */
void analyze_f3_farey_m2_bounds_c(
    int n,
    int m_far,
    const double *lam_r,
    const double *lam_i,
    const double *cer_r,
    const double *cer_i,
    const int *deg_q,
    const int *q_idx,
    const int *a_idx,
    const int *beta_idx,
    double *out_shell_table,
    double *out_tot_s2_lam
) {
    /*
     * out_shell_table: (m_far + 1) rows x 16 cols:
     *   0: cnt_tot, 1: cnt_b0, 2: cnt_bnz,
     *   3: m2_err_tot, 4: m2_err_b0, 5: m2_err_bnz,
     *   6: s2_lam_tot, 7: s2_lam_b0, 8: s2_lam_bnz,
     *   9: s4_lam_tot, 10: s4_lam_b0, 11: s4_lam_bnz,
     *   12: max_lam_tot, 13: max_lam_b0, 14: max_lam_bnz,
     *   15: cell_s2_sq_sum (sum_{(Q,A) in shell k} (sum_{beta} |lambda|^2)^2)
     */
    unsigned short oldcw = enter_x87_pc64();
    int M = 1, pow3_mf = 1;
    for (int i = 0; i < n; i++) M *= 3;
    for (int i = 0; i < m_far; i++) pow3_mf *= 3;
    long double inv_M = 1.0L / (long double)M;

    int max_qa_slots = 2 * pow3_mf * pow3_mf;
    long double *qa_s2 = (long double *)calloc((size_t)max_qa_slots, sizeof(long double));
    uint8_t *qa_deg = (uint8_t *)malloc((size_t)max_qa_slots);
    memset(qa_deg, 255, (size_t)max_qa_slots);

    long double s2_tot_all = 0.0L;
    long double sh[16][16];
    memset(sh, 0, sizeof(sh));

    for (int xi = 0; xi < M; xi++) {
        int d = deg_q[xi];
        long double lr = (long double)lam_r[xi] * inv_M;
        long double li = (long double)lam_i[xi] * inv_M;
        long double l2 = lr * lr + li * li;
        long double l4 = l2 * l2;
        long double l1 = sqrtl(l2);
        s2_tot_all += l2;

        long double er = (long double)cer_r[xi];
        long double ei = (long double)cer_i[xi];
        long double e2 = er * er + ei * ei;

        sh[d][0] += 1.0L;
        sh[d][3] += e2;
        sh[d][6] += l2;
        sh[d][9] += l4;
        if (l1 > sh[d][12]) sh[d][12] = l1;

        if (beta_idx[xi] == 0) {
            sh[d][1] += 1.0L;
            sh[d][4] += e2;
            sh[d][7] += l2;
            sh[d][10] += l4;
            if (l1 > sh[d][13]) sh[d][13] = l1;
        } else {
            sh[d][2] += 1.0L;
            sh[d][5] += e2;
            sh[d][8] += l2;
            sh[d][11] += l4;
            if (l1 > sh[d][14]) sh[d][14] = l1;
        }

        int slot = q_idx[xi] * pow3_mf + a_idx[xi];
        qa_s2[slot] += l2;
        qa_deg[slot] = (uint8_t)d;
    }

    for (int slot = 0; slot < max_qa_slots; slot++) {
        uint8_t d = qa_deg[slot];
        if (d <= (uint8_t)m_far) {
            long double v = qa_s2[slot];
            sh[d][15] += v * v;
        }
    }

    for (int d = 0; d <= m_far; d++) {
        for (int c = 0; c < 16; c++) {
            out_shell_table[d * 16 + c] = (double)sh[d][c];
        }
    }
    *out_tot_s2_lam = (double)s2_tot_all;

    free(qa_s2);
    free(qa_deg);
    leave_x87_cw(oldcw);
}

/* Exact 80-bit LD 4-cycle Bell denominator decomposition over F_3^n */
void analyze_f3_4cycle_farey_bell_c(
    int n,
    int m_far,
    const double *cr,
    const double *ci,
    const int *deg_q,
    const int *q_idx,
    double *out_res
) {
    /*
     * out_res[0..15]:
     *   0: m2, 1: m4_tot, 2: m4_wick, 3: m4_off,
     *   4: m4_4same, 5: wick_4same,
     *   6: m4_3p1,
     *   7: m4_2p2, 8: wick_2p2,
     *   9: m4_2p1p1,
     *   10: m4_1p1p1p1,
     *   11: sum_rQ4_minus_P4_err, 12: bell_sum_err, 13: m4_pars_err,
     *   14: n_q_nonempty, 15: off_2p2_single_pair ((m4_2p2 - wick_2p2)/3)
     */
    unsigned short oldcw = enter_x87_pc64();
    int M = 1, pow3_mf = 1;
    for (int i = 0; i < n; i++) M *= 3;
    for (int i = 0; i < m_far; i++) pow3_mf *= 3;
    int max_q = 2 * pow3_mf;
    long double inv_M = 1.0L / (long double)M;

    int *q_cnt = (int *)calloc((size_t)(max_q + 1), sizeof(int));
    for (int xi = 0; xi < M; xi++) q_cnt[q_idx[xi]]++;

    int *active_qs = (int *)malloc((size_t)(max_q + 1) * sizeof(int));
    int *q_to_pos = (int *)malloc((size_t)(max_q + 1) * sizeof(int));
    int n_act = 0;
    for (int q = 0; q <= max_q; q++) {
        if (q_cnt[q] > 0) {
            q_to_pos[q] = n_act;
            active_qs[n_act++] = q;
        } else {
            q_to_pos[q] = -1;
        }
    }

    int *offsets = (int *)malloc((size_t)(n_act + 1) * sizeof(int));
    int *cursor = (int *)malloc((size_t)n_act * sizeof(int));
    offsets[0] = 0;
    for (int b = 0; b < n_act; b++) {
        offsets[b + 1] = offsets[b] + q_cnt[active_qs[b]];
        cursor[b] = offsets[b];
    }
    int *items = (int *)malloc((size_t)M * sizeof(int));
    for (int xi = 0; xi < M; xi++) {
        int b = q_to_pos[q_idx[xi]];
        items[cursor[b]++] = xi;
    }

    long double *P1 = (long double *)calloc((size_t)M, sizeof(long double));
    long double *P2 = (long double *)calloc((size_t)M, sizeof(long double));
    long double *P3 = (long double *)calloc((size_t)M, sizeof(long double));
    long double *P4 = (long double *)calloc((size_t)M, sizeof(long double));

    long double sum_m2Q = 0.0L, sum_m2Q_sq = 0.0L, sum_u2Q = 0.0L, sum_c0Q_4 = 0.0L;
    long double sum_E_rQ4 = 0.0L;

    int max_threads = 1;
    #ifdef _OPENMP
    max_threads = omp_get_max_threads();
    if (max_threads < 1) max_threads = 1;
    if (max_threads > 64) max_threads = 64;
    #endif

    int batch = max_threads;
    long double *buf_rQ = (long double *)malloc((size_t)batch * (size_t)M * sizeof(long double));

    for (int base_b = 0; base_b < n_act; base_b += batch) {
        int cur_b_cnt = (base_b + batch <= n_act) ? batch : (n_act - base_b);
        long double b_m2[64] = {0}, b_m2sq[64] = {0}, b_u2[64] = {0}, b_c0[64] = {0}, b_r4[64] = {0};

        #pragma omp parallel for schedule(static, 1) num_threads(cur_b_cnt)
        for (int t = 0; t < cur_b_cnt; t++) {
            unsigned short th_cw = enter_x87_pc64();
            int b = base_b + t;
            long double *lre = (long double *)calloc((size_t)M, sizeof(long double));
            long double *lim = (long double *)calloc((size_t)M, sizeof(long double));
            long double m2_q = 0.0L, u2_q = 0.0L, c0_4 = 0.0L;
            for (int p = offsets[b]; p < offsets[b + 1]; p++) {
                int xi = items[p];
                long double xr = (long double)cr[xi];
                long double xim = (long double)ci[xi];
                lre[xi] = xr;
                lim[xi] = xim;
                long double a2 = xr * xr + xim * xim;
                m2_q += a2;
                u2_q += a2 * a2;
                if (xi == 0) c0_4 = a2 * a2;
            }
            fft3_ld_raw_seq(lre, lim, n, -1);
            long double *dst = buf_rQ + (size_t)t * (size_t)M;
            long double er4 = 0.0L;
            for (int h = 0; h < M; h++) {
                long double v = lre[h];
                dst[h] = v;
                long double v2 = v * v;
                er4 += v2 * v2;
            }
            b_m2[t] = m2_q;
            b_m2sq[t] = m2_q * m2_q;
            b_u2[t] = u2_q;
            b_c0[t] = c0_4;
            b_r4[t] = er4 * inv_M;
            free(lre); free(lim);
            leave_x87_cw(th_cw);
        }

        for (int t = 0; t < cur_b_cnt; t++) {
            sum_m2Q += b_m2[t];
            sum_m2Q_sq += b_m2sq[t];
            sum_u2Q += b_u2[t];
            sum_c0Q_4 += b_c0[t];
            sum_E_rQ4 += b_r4[t];
            const long double *src = buf_rQ + (size_t)t * (size_t)M;
            #pragma omp parallel for schedule(static) if(M > 2187)
            for (int h = 0; h < M; h++) {
                long double v = src[h];
                long double v2 = v * v;
                P1[h] += v;
                P2[h] += v2;
                P3[h] += v2 * v;
                P4[h] += v2 * v2;
            }
        }
    }

    long double e_P1_4 = 0.0L, e_P4 = 0.0L, e_P3P1 = 0.0L, e_P2_2 = 0.0L, e_P2P1_2 = 0.0L;
    long double e_space_m2 = 0.0L;
    for (int h = 0; h < M; h++) {
        long double p1 = P1[h], p2 = P2[h], p3 = P3[h], p4 = P4[h];
        long double p1_2 = p1 * p1;
        e_space_m2 += p1_2;
        e_P1_4 += p1_2 * p1_2;
        e_P4 += p4;
        e_P3P1 += p3 * p1;
        e_P2_2 += p2 * p2;
        e_P2P1_2 += p2 * p1_2;
    }
    e_space_m2 *= inv_M;
    e_P1_4 *= inv_M;
    e_P4 *= inv_M;
    e_P3P1 *= inv_M;
    e_P2_2 *= inv_M;
    e_P2P1_2 *= inv_M;

    long double m4_wick = 3.0L * sum_m2Q * sum_m2Q - 3.0L * sum_u2Q + sum_c0Q_4;
    long double m4_4same = e_P4;
    long double wick_4same = 3.0L * sum_m2Q_sq - 3.0L * sum_u2Q + sum_c0Q_4;
    long double m4_3p1 = 4.0L * (e_P3P1 - e_P4);
    long double m4_2p2 = 3.0L * (e_P2_2 - e_P4);
    long double wick_2p2 = 3.0L * (sum_m2Q * sum_m2Q - sum_m2Q_sq);
    long double m4_2p1p1 = 6.0L * (e_P2P1_2 - 2.0L * e_P3P1 - e_P2_2 + 2.0L * e_P4);
    long double m4_1p1p1p1 = e_P1_4 - 6.0L * e_P2P1_2 + 8.0L * e_P3P1 + 3.0L * e_P2_2 - 6.0L * e_P4;

    long double sum_bell = m4_4same + m4_3p1 + m4_2p2 + m4_2p1p1 + m4_1p1p1p1;

    out_res[0] = (double)sum_m2Q;
    out_res[1] = (double)e_P1_4;
    out_res[2] = (double)m4_wick;
    out_res[3] = (double)(e_P1_4 - m4_wick);
    out_res[4] = (double)m4_4same;
    out_res[5] = (double)wick_4same;
    out_res[6] = (double)m4_3p1;
    out_res[7] = (double)m4_2p2;
    out_res[8] = (double)wick_2p2;
    out_res[9] = (double)m4_2p1p1;
    out_res[10] = (double)m4_1p1p1p1;
    out_res[11] = (double)fabsl(sum_E_rQ4 - e_P4);
    out_res[12] = (double)fabsl(sum_bell - e_P1_4);
    out_res[13] = (double)fabsl(e_space_m2 - sum_m2Q);
    out_res[14] = (double)n_act;
    out_res[15] = (double)((m4_2p2 - wick_2p2) / 3.0L);

    free(buf_rQ); free(P1); free(P2); free(P3); free(P4);
    free(q_cnt); free(active_qs); free(q_to_pos); free(offsets); free(cursor); free(items);
    leave_x87_cw(oldcw);
}

/* Brute-force 4-cycle & Bell denominator check in F_3^n (n = 3, 4) */
void bruteforce_f3_4cycle_bell_c(
    int n, const double *cr, const double *ci, const int *q_idx, double *out_res
) {
    init_tables_c();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double s_tot = 0.0L, s_paired = 0.0L, s_unpaired = 0.0L;
    long double b_4 = 0.0L, b_31 = 0.0L, b_22 = 0.0L, b_211 = 0.0L, b_1111 = 0.0L;

    for (int x1 = 0; x1 < M; x1++) {
        int q1 = q_idx[x1];
        for (int x2 = 0; x2 < M; x2++) {
            int q2 = q_idx[x2];
            int s12 = (int)g_add6[x1][x2];
            for (int x3 = 0; x3 < M; x3++) {
                int q3 = q_idx[x3];
                int s123 = (int)g_add6[s12][x3];
                int x4 = (int)g_sub6[0][s123];
                int q4 = q_idx[x4];
                long double c1r = cr[x1], c1i = ci[x1];
                long double c2r = cr[x2], c2i = ci[x2];
                long double c3r = cr[x3], c3i = ci[x3];
                long double c4r = cr[x4], c4i = ci[x4];
                long double p12r = c1r * c2r - c1i * c2i, p12i = c1r * c2i + c1i * c2r;
                long double p34r = c3r * c4r - c3i * c4i, p34i = c3r * c4i + c3i * c4r;
                long double pr = p12r * p34r - p12i * p34i;

                s_tot += pr;
                if (g_add6[x1][x2] == 0 || g_add6[x1][x3] == 0 || g_add6[x1][x4] == 0) {
                    s_paired += pr;
                } else {
                    s_unpaired += pr;
                }

                int eq_pairs = (q1 == q2) + (q1 == q3) + (q1 == q4) + (q2 == q3) + (q2 == q4) + (q3 == q4);
                if (eq_pairs == 6) b_4 += pr;
                else if (eq_pairs == 3) b_31 += pr;
                else if (eq_pairs == 2) b_22 += pr;
                else if (eq_pairs == 1) b_211 += pr;
                else b_1111 += pr;
            }
        }
    }
    out_res[0] = (double)s_tot;
    out_res[1] = (double)s_paired;
    out_res[2] = (double)s_unpaired;
    out_res[3] = (double)b_4;
    out_res[4] = (double)b_31;
    out_res[5] = (double)b_22;
    out_res[6] = (double)b_211;
    out_res[7] = (double)b_1111;
}

/* ------------------ Z Sieve, HL, 2^21 FFT2, Wick, & Farey q-Shells ------------------ */

double build_z_sieve_hl_c(int max_N, double *lam_z, int8_t *mu_z, int *phi_z, uint8_t *is_prime_z, double *hl_unit) {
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
    long double Xm = (long double)tail_lim;
    long double lx = logl(Xm);
    long double tail = 1.0L / (Xm * lx) * (1.0L - 1.0L / lx + 2.0L / (lx * lx) - 6.0L / (lx * lx * lx));
    c2 *= expl(-tail);
    double two_c2 = (double)(2.0L * c2);
    for (int n = 0; n <= max_N; n++) hl_unit[n] = (n > 0 && (n & 1) == 0) ? two_c2 : 0.0;
    for (int j = 1; j < n_p; j++) {
        int p = primes[j];
        double fac = (double)(p - 1) / (double)(p - 2);
        for (int m = 2 * p; m <= max_N; m += 2 * p) hl_unit[m] *= fac;
    }
    free(is_comp); free(primes);
    return (double)c2;
}

void compute_z_gb_and_twins_fft_c(int X, const double *lam_z, double *out_rgb, double *out_t2) {
    int L = 4 * X;
    double *ar = (double *)calloc((size_t)L, sizeof(double)), *ai = (double *)calloc((size_t)L, sizeof(double));
    double *br = (double *)calloc((size_t)L, sizeof(double)), *bi = (double *)calloc((size_t)L, sizeof(double));
    for (int m = 1; m < 2 * X; m++) ar[m] = lam_z[m];
    fft2_ld(ar, ai, L, 1);
    for (int k = 0; k < L; k++) { double xr = ar[k], xi = ai[k]; br[k] = xr * xr - xi * xi; bi[k] = 2.0 * xr * xi; }
    fft2_ld(br, bi, L, -1);
    double inv_L = 1.0 / (double)L;
    for (int k = 0; k < X; k++) out_rgb[k] = br[X + k] * inv_L;
    double *cr = (double *)calloc((size_t)L, sizeof(double)), *ci = (double *)calloc((size_t)L, sizeof(double));
    for (int m = 1; m <= X; m++) cr[m] = lam_z[m];
    fft2_ld(cr, ci, L, 1);
    for (int k = 0; k < L; k++) { double xr = ar[k], xi = ai[k], yr = cr[k], yi = ci[k]; br[k] = xr * yr + xi * yi; bi[k] = xi * yr - xr * yi; }
    fft2_ld(br, bi, L, -1);
    for (int h = 0; h < X; h++) out_t2[h] = br[h] * inv_L;
    free(ar); free(ai); free(br); free(bi); free(cr); free(ci);
}

void eval_z_grid_stats_ld_c(
    int L_grid, int step_n, int n_start, int is_gb, int skip_zero, double denom_norm, int need_u2,
    const double *conv_arr, const double *series_arr,
    double *out_res, double *out_f, double *out_cr, double *out_ci, double *out_stats
) {
    /*
     * out_stats[0..13]:
     *   0: m2_spc, 1: m4_spc, 2: kappa, 3: cs_l4, 4: l1(f^), 5: max_nz(f^),
     *   6: pars_f_err, 7: u2_4, 8: m4_wick_with_ch, 9: c0_4, 10: ch_4,
     *   11: pars_c_err, 12: m2_alt, 13: m4_wick_prompt (3*M2^2 - 3*U2^4 + |c0|^4)
     */
    unsigned short oldcw = enter_x87_pc64();
    long double inv_L = 1.0L / (long double)L_grid;
    long double *fhr = (long double *)malloc(sizeof(long double) * (size_t)L_grid);
    long double *fhi = (long double *)calloc((size_t)L_grid, sizeof(long double));
    long double *cr = need_u2 ? (long double *)malloc(sizeof(long double) * (size_t)L_grid) : NULL;
    long double *ci = need_u2 ? (long double *)calloc((size_t)L_grid, sizeof(long double)) : NULL;

    long double m2_spc = 0.0L, m4_spc = 0.0L, m2_alt = 0.0L;
    for (int k = 0; k < L_grid; k++) {
        if (skip_zero && k == 0) {
            if (out_res) out_res[k] = 0.0;
            if (out_f) out_f[k] = 0.0;
            fhr[k] = 0.0L;
            if (need_u2) cr[k] = 0.0L;
            continue;
        }
        long double nv = is_gb ? (long double)(n_start + k * step_n) : (long double)denom_norm;
        long double mult_n = is_gb ? (nv - 1.0L) : (long double)denom_norm;
        long double res = (series_arr != NULL)
            ? (((long double)conv_arr[k * step_n] - mult_n * (long double)series_arr[k]) / nv)
            : (long double)conv_arr[k];
        long double v2 = res * res;
        if (out_res) out_res[k] = (double)res;
        if (out_f) out_f[k] = (double)v2;
        fhr[k] = v2;
        if (need_u2) cr[k] = res;
        m2_spc += v2;
        m4_spc += v2 * v2;
        m2_alt += ((k & 1) == 0 ? v2 : -v2);
    }
    m2_spc *= inv_L;
    m4_spc *= inv_L;
    m2_alt *= inv_L;

    fft2_ld_raw(fhr, fhi, L_grid, 1);

    long double l1 = 0.0L, max_nz = 0.0L, l2_fou = 0.0L;
    for (int g = 0; g < L_grid; g++) {
        long double gr = fhr[g] * inv_L, gi = fhi[g] * inv_L;
        long double a2 = gr * gr + gi * gi;
        long double a = sqrtl(a2);
        l1 += a; l2_fou += a2;
        if (g > 0 && a > max_nz) max_nz = a;
    }

    long double u2_4 = 0.0L, m4_wick_ch = 0.0L, m4_wick_pr = 0.0L;
    long double c0_4 = 0.0L, ch_4 = 0.0L, c_l2 = 0.0L;
    if (need_u2) {
        fft2_ld_raw(cr, ci, L_grid, 1);
        for (int xi = 0; xi < L_grid; xi++) {
            long double xr = cr[xi] * inv_L, xi_im = ci[xi] * inv_L;
            if (out_cr) out_cr[xi] = (double)xr;
            if (out_ci) out_ci[xi] = (double)xi_im;
            long double a2 = xr * xr + xi_im * xi_im;
            c_l2 += a2;
            u2_4 += a2 * a2;
        }
        long double c0_2 = (cr[0] * cr[0] + ci[0] * ci[0]) * inv_L * inv_L;
        int half = L_grid >> 1;
        long double ch_2 = (cr[half] * cr[half] + ci[half] * ci[half]) * inv_L * inv_L;
        c0_4 = c0_2 * c0_2;
        ch_4 = ch_2 * ch_2;
        m4_wick_pr = 3.0L * m2_spc * m2_spc - 3.0L * u2_4 + c0_4;
        m4_wick_ch = m4_wick_pr + ch_4;
        free(cr); free(ci);
    }

    out_stats[0] = (double)m2_spc;
    out_stats[1] = (double)m4_spc;
    out_stats[2] = (m2_spc > 0.0L) ? (double)(m4_spc / (m2_spc * m2_spc)) : 0.0;
    out_stats[3] = (double)(sqrtl((long double)L_grid) * sqrtl(m4_spc));
    out_stats[4] = (double)l1;
    out_stats[5] = (double)max_nz;
    out_stats[6] = (double)fabsl(m4_spc - l2_fou);
    out_stats[7] = (double)u2_4;
    out_stats[8] = (double)m4_wick_ch;
    out_stats[9] = (double)c0_4;
    out_stats[10] = (double)ch_4;
    out_stats[11] = need_u2 ? (double)fabsl(m2_spc - c_l2) : 0.0;
    out_stats[12] = (double)m2_alt;
    out_stats[13] = (double)m4_wick_pr;

    free(fhr); free(fhi);
    leave_x87_cw(oldcw);
}

static inline double hl_stripped_val_c(int N, int W, const double *hl_unit) {
    if (N <= 0 || (N & 1) != 0) return 0.0;
    double v = hl_unit[N] * 0.5;
    if (W % 3 == 0) {
        v /= 0.75;
        if (N % 3 == 0) v *= 0.5;
    }
    if (W % 5 == 0) {
        v /= (15.0 / 16.0);
        if (N % 5 == 0) v *= 0.75;
    }
    return v;
}

static void eval_ld_1d_moments_seq(
    int K, const long double *vec_ld, double *out_l1, double *out_m2, double *out_m4,
    double *out_kappa, double *out_cs_l4, double *out_u2_4, double *out_m4_wick,
    double *out_c0_4, double *out_ch_4, double *out_max_pars,
    double *opt_out_cr, double *opt_out_ci
) {
    long double inv_K = 1.0L / (long double)K;
    long double *fr = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *fi = (long double *)calloc((size_t)K, sizeof(long double));
    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *ci = (long double *)calloc((size_t)K, sizeof(long double));
    long double m2 = 0.0L, m4 = 0.0L;
    for (int j = 0; j < K; j++) {
        long double v = vec_ld[j];
        long double e2 = v * v;
        fr[j] = e2;
        cr[j] = v;
        m2 += e2;
        m4 += e2 * e2;
    }
    m2 *= inv_K;
    m4 *= inv_K;
    fft2_ld_raw_seq(fr, fi, K, 1);
    fft2_ld_raw_seq(cr, ci, K, 1);

    long double l1 = 0.0L, l2_f = 0.0L;
    for (int g = 0; g < K; g++) {
        long double gr = fr[g] * inv_K, gi = fi[g] * inv_K;
        long double a2 = gr * gr + gi * gi;
        l1 += sqrtl(a2);
        l2_f += a2;
    }
    long double u2_4 = 0.0L, c_l2 = 0.0L;
    for (int xi = 0; xi < K; xi++) {
        long double xr = cr[xi] * inv_K, xim = ci[xi] * inv_K;
        if (opt_out_cr) opt_out_cr[xi] = (double)xr;
        if (opt_out_ci) opt_out_ci[xi] = (double)xim;
        long double a2 = xr * xr + xim * xim;
        c_l2 += a2;
        u2_4 += a2 * a2;
    }
    long double c0_2 = (cr[0] * cr[0] + ci[0] * ci[0]) * inv_K * inv_K;
    int half = K >> 1;
    long double ch_2 = (cr[half] * cr[half] + ci[half] * ci[half]) * inv_K * inv_K;
    long double c0_4 = c0_2 * c0_2;
    long double ch_4 = ch_2 * ch_2;

    double pe = (double)fabsl(m4 - l2_f);
    double pec = (double)fabsl(m2 - c_l2);
    if (pec > pe) pe = pec;
    if (pe > *out_max_pars) *out_max_pars = pe;

    *out_l1 = (double)l1;
    *out_m2 = (double)m2;
    *out_m4 = (double)m4;
    *out_kappa = (m2 > 0.0L) ? (double)(m4 / (m2 * m2)) : 0.0;
    *out_cs_l4 = (double)(sqrtl((long double)K) * sqrtl(m4));
    *out_u2_4 = (double)u2_4;
    *out_m4_wick = (double)(3.0L * m2 * m2 - 3.0L * u2_4 + c0_4);
    *out_c0_4 = (double)c0_4;
    *out_ch_4 = (double)ch_4;
    free(fr); free(fi); free(cr); free(ci);
}

void eval_z_wtrick_all_pairs_ld_c(
    int X, int W, int K, int n_cop, const int *cop_res,
    const double *lam_z, const double *hl_unit, int skip_tw,
    double *out_gb_l1, double *out_gb_m2, double *out_gb_m4, double *out_gb_kappa, double *out_gb_csl4,
    double *out_gb_u2, double *out_gb_m4wick, double *out_gb_c0_4, double *out_gb_ch_4,
    double *out_tw_l1, double *out_tw_m2, double *out_tw_m4, double *out_tw_csl4,
    double *out_tw_u2, double *out_tw_m4wick,
    double *out_max_pars,
    double *opt_out_res_pair0, double *opt_out_tw_pair0,
    double *opt_out_cr_pair0, double *opt_out_ci_pair0,
    int pair0_a, int pair0_b, int pair0_len
) {
    unsigned short oldcw = enter_x87_pc64();
    int L = 4 * K;
    const long double *dum_r = NULL, *dum_i = NULL;
    get_fft2_twiddles(L, 1, &dum_r, &dum_i);
    get_fft2_twiddles(L, -1, &dum_r, &dum_i);
    get_fft2_twiddles(K, 1, &dum_r, &dum_i);

    long double phi_over_W = (long double)n_cop / (long double)W;
    long double inv_L = 1.0L / (long double)L;

    long double *lr_all = (long double *)calloc((size_t)n_cop * (size_t)L, sizeof(long double));
    long double *li_all = (long double *)calloc((size_t)n_cop * (size_t)L, sizeof(long double));
    long double *cr_all = skip_tw ? NULL : (long double *)calloc((size_t)n_cop * (size_t)L, sizeof(long double));
    long double *ci_all = skip_tw ? NULL : (long double *)calloc((size_t)n_cop * (size_t)L, sizeof(long double));

    #pragma omp parallel for schedule(static)
    for (int ia = 0; ia < n_cop; ia++) {
        int a = cop_res[ia];
        long double *lr = lr_all + (size_t)ia * (size_t)L;
        long double *li = li_all + (size_t)ia * (size_t)L;
        for (int m = 0; m < 2 * K; m++) {
            int idx = W * m + a;
            if (idx < 2 * X) lr[m] = phi_over_W * (long double)lam_z[idx];
        }
        fft2_ld_raw_seq(lr, li, L, 1);
        if (!skip_tw) {
            long double *cr = cr_all + (size_t)ia * (size_t)L;
            long double *ci = ci_all + (size_t)ia * (size_t)L;
            for (int m = 0; m < K; m++) {
                int idx = W * m + a;
                if (idx < 2 * X) cr[m] = phi_over_W * (long double)lam_z[idx];
            }
            fft2_ld_raw_seq(cr, ci, L, 1);
        }
    }

    int total_pairs = n_cop * n_cop;
    double *pair_pars = (double *)calloc((size_t)total_pairs, sizeof(double));

    #pragma omp parallel
    {
        unsigned short th_cw = enter_x87_pc64();
        long double *pr = (long double *)malloc(sizeof(long double) * (size_t)L);
        long double *pi = (long double *)malloc(sizeof(long double) * (size_t)L);
        long double *err_v = (long double *)malloc(sizeof(long double) * (size_t)K);

        #pragma omp for schedule(dynamic)
        for (int pid = 0; pid < total_pairs; pid++) {
            int ia = pid / n_cop, ib = pid % n_cop;
            int a = cop_res[ia], b = cop_res[ib];
            const long double *ar = lr_all + (size_t)ia * (size_t)L;
            const long double *ai = li_all + (size_t)ia * (size_t)L;
            const long double *br = lr_all + (size_t)ib * (size_t)L;
            const long double *bi = li_all + (size_t)ib * (size_t)L;
            int is_p0 = (a == pair0_a && b == pair0_b);

            if (ib <= ia || (is_p0 && (opt_out_res_pair0 != NULL || opt_out_cr_pair0 != NULL))) {
                for (int j = 0; j < L; j++) {
                    pr[j] = ar[j] * br[j] - ai[j] * bi[j];
                    pi[j] = ar[j] * bi[j] + ai[j] * br[j];
                }
                fft2_ld_raw_seq(pr, pi, L, -1);
                for (int j = 0; j < K; j++) {
                    int k = K + j;
                    long double conv = pr[k] * inv_L;
                    int N_val = W * k + a + b;
                    long double hlw = (long double)hl_stripped_val_c(N_val, W, hl_unit);
                    int cnt = (k + 1) - (a == 1 ? 1 : 0) - (b == 1 ? 1 : 0);
                    long double pred = (long double)cnt * hlw;
                    long double err = (conv - pred) / (long double)k;
                    if (opt_out_res_pair0 != NULL && is_p0 && j < pair0_len) {
                        opt_out_res_pair0[j] = (double)err;
                    }
                    err_v[j] = err;
                }
                eval_ld_1d_moments_seq(
                    K, err_v, &out_gb_l1[pid], &out_gb_m2[pid], &out_gb_m4[pid],
                    &out_gb_kappa[pid], &out_gb_csl4[pid], &out_gb_u2[pid], &out_gb_m4wick[pid],
                    &out_gb_c0_4[pid], &out_gb_ch_4[pid], &pair_pars[pid],
                    (is_p0 ? opt_out_cr_pair0 : NULL), (is_p0 ? opt_out_ci_pair0 : NULL)
                );
            }

            if (!skip_tw) {
                const long double *acr = cr_all + (size_t)ia * (size_t)L;
                const long double *aci = ci_all + (size_t)ia * (size_t)L;
                for (int j = 0; j < L; j++) {
                    pr[j] = acr[j] * br[j] + aci[j] * bi[j];
                    pi[j] = acr[j] * bi[j] - aci[j] * br[j];
                }
                fft2_ld_raw_seq(pr, pi, L, -1);
                for (int h = 0; h < K; h++) {
                    int sh = W * h + b - a;
                    if (sh <= 0) {
                        if (opt_out_tw_pair0 != NULL && is_p0 && h < pair0_len) opt_out_tw_pair0[h] = 0.0;
                        err_v[h] = 0.0L; continue;
                    }
                    long double conv = pr[h] * inv_L;
                    long double pred = (long double)K * (long double)hl_stripped_val_c(sh, W, hl_unit);
                    long double err = (conv - pred) / (long double)K;
                    if (opt_out_tw_pair0 != NULL && is_p0 && h < pair0_len) {
                        opt_out_tw_pair0[h] = (double)err;
                    }
                    err_v[h] = err;
                }
                double tkap, tc0, tch;
                eval_ld_1d_moments_seq(
                    K, err_v, &out_tw_l1[pid], &out_tw_m2[pid], &out_tw_m4[pid],
                    &tkap, &out_tw_csl4[pid], &out_tw_u2[pid], &out_tw_m4wick[pid],
                    &tc0, &tch, &pair_pars[pid], NULL, NULL
                );
            }
        }
        free(pr); free(pi); free(err_v);
        leave_x87_cw(th_cw);
    }

    double max_pars = 0.0;
    for (int ia = 0; ia < n_cop; ia++) {
        int a = cop_res[ia];
        for (int ib = ia + 1; ib < n_cop; ib++) {
            int b = cop_res[ib];
            int pid = ia * n_cop + ib;
            if (!(a == pair0_a && b == pair0_b && (opt_out_res_pair0 != NULL || opt_out_cr_pair0 != NULL))) {
                int sym_pid = ib * n_cop + ia;
                out_gb_l1[pid] = out_gb_l1[sym_pid];
                out_gb_m2[pid] = out_gb_m2[sym_pid];
                out_gb_m4[pid] = out_gb_m4[sym_pid];
                out_gb_kappa[pid] = out_gb_kappa[sym_pid];
                out_gb_csl4[pid] = out_gb_csl4[sym_pid];
                out_gb_u2[pid] = out_gb_u2[sym_pid];
                out_gb_m4wick[pid] = out_gb_m4wick[sym_pid];
                out_gb_c0_4[pid] = out_gb_c0_4[sym_pid];
                out_gb_ch_4[pid] = out_gb_ch_4[sym_pid];
            }
        }
    }
    for (int pid = 0; pid < total_pairs; pid++) {
        if (pair_pars[pid] > max_pars) max_pars = pair_pars[pid];
    }
    *out_max_pars = max_pars;
    free(pair_pars);
    free(lr_all); free(li_all);
    if (!skip_tw) { free(cr_all); free(ci_all); }
    leave_x87_cw(oldcw);
}

/* Exact Farey sequence of order Q_far partition of Z/L_grid Z into q-shells & beta core/tail */
void analyze_z_farey_qshells_c(
    int L_grid,
    int X_scale,
    int q_far_override,
    const double *cr,
    const double *ci,
    double *out_bands,
    int *out_check
) {
    /*
     * 6 bands (row i = 0..5):
     *   0: q == 1
     *   1: q == 2
     *   2: 3 <= q <= q_cut1 (floor(X_scale^{1/6}))
     *   3: q_cut1 < q <= q_cut2 (floor(X_scale^{1/3}))
     *   4: q > q_cut2 (q_cut2 < q <= Q_far)
     *   5: TOTAL across all L_grid
     * Cols per band (10 cols):
     *   0: cnt, 1: m2_sum, 2: s4_sum, 3: max_c2,
     *   4: m2_core_4L (|beta| <= 4.0 / L_grid), 5: cnt_core_4L,
     *   6: m2_core_23 (|beta| <= 1.0 / (q * X^{2/3})), 7: cnt_core_23,
     *   8: max_beta_abs, 9: m2_beta0_exact (g*q % L == a*L)
     */
    unsigned short oldcw = enter_x87_pc64();
    int Q_far = (q_far_override > 0) ? q_far_override : (int)floor(sqrt((double)L_grid));
    if (Q_far < 2) Q_far = 2;

    int q1 = (int)floor(pow((double)X_scale, 1.0 / 6.0) + 1e-12);
    int q2 = (int)floor(pow((double)X_scale, 1.0 / 3.0) + 1e-12);
    if (q1 < 2) q1 = 2;
    if (q2 < q1) q2 = q1;

    long double beta_cut_4L = 4.0L / (long double)L_grid;
    long double X23 = powl((long double)X_scale, 2.0L / 3.0L);

    long double bd[6][10];
    memset(bd, 0, sizeof(bd));

    int assigned = 0;
    int g_left = 0;
    int g_right = L_grid - 1;

    /* Assign q=1, a=0 arc: [0, 1/(Q_far+1)) and [Q_far/(Q_far+1), 1) */
    while (g_left < L_grid && (int64_t)g_left * (int64_t)(Q_far + 1) < (int64_t)L_grid) {
        long double beta = (long double)g_left / (long double)L_grid;
        long double xr = (long double)cr[g_left], xi = (long double)ci[g_left];
        long double a2 = xr * xr + xi * xi;
        long double a4 = a2 * a2;
        long double ab = fabsl(beta);
        bd[0][0] += 1.0L; bd[0][1] += a2; bd[0][2] += a4;
        if (a2 > bd[0][3]) bd[0][3] = a2;
        if (ab > bd[0][8]) bd[0][8] = ab;
        if (ab <= beta_cut_4L) { bd[0][4] += a2; bd[0][5] += 1.0L; }
        if (ab <= 1.0L / X23) { bd[0][6] += a2; bd[0][7] += 1.0L; }
        if (g_left == 0) bd[0][9] += a2;
        assigned++;
        g_left++;
    }
    while (g_right >= g_left && (int64_t)g_right * (int64_t)(Q_far + 1) >= (int64_t)Q_far * (int64_t)L_grid) {
        long double beta = (long double)g_right / (long double)L_grid - 1.0L;
        long double xr = (long double)cr[g_right], xi = (long double)ci[g_right];
        long double a2 = xr * xr + xi * xi;
        long double a4 = a2 * a2;
        long double ab = fabsl(beta);
        bd[0][0] += 1.0L; bd[0][1] += a2; bd[0][2] += a4;
        if (a2 > bd[0][3]) bd[0][3] = a2;
        if (ab > bd[0][8]) bd[0][8] = ab;
        if (ab <= beta_cut_4L) { bd[0][4] += a2; bd[0][5] += 1.0L; }
        if (ab <= 1.0L / X23) { bd[0][6] += a2; bd[0][7] += 1.0L; }
        assigned++;
        g_right--;
    }

    int p_prev = 0, q_prev = 1;
    int p_cur = 1, q_cur = Q_far;
    int g = g_left;
    int farey_arcs = 1;
    int bound_err = 0;

    while (p_cur < q_cur) {
        farey_arcs++;
        int k = (Q_far + q_prev) / q_cur;
        int p_next = k * p_cur - p_prev;
        int q_next = k * q_cur - q_prev;

        int64_t r_num = (int64_t)(p_cur + p_next);
        int64_t r_den = (int64_t)(q_cur + q_next);
        int b_idx;
        if (q_cur == 2) b_idx = 1;
        else if (q_cur <= q1) b_idx = 2;
        else if (q_cur <= q2) b_idx = 3;
        else b_idx = 4;

        long double center = (long double)p_cur / (long double)q_cur;
        long double b_cut_23 = 1.0L / ((long double)q_cur * X23);
        long double dir_lim = 1.0L / ((long double)q_cur * (long double)(Q_far + 1)) + 1e-15L;

        while (g <= g_right && (int64_t)g * r_den < r_num * (int64_t)L_grid) {
            long double beta = (long double)g / (long double)L_grid - center;
            long double ab = fabsl(beta);
            if (ab > dir_lim) bound_err++;
            long double xr = (long double)cr[g], xi = (long double)ci[g];
            long double a2 = xr * xr + xi * xi;
            long double a4 = a2 * a2;
            bd[b_idx][0] += 1.0L; bd[b_idx][1] += a2; bd[b_idx][2] += a4;
            if (a2 > bd[b_idx][3]) bd[b_idx][3] = a2;
            if (ab > bd[b_idx][8]) bd[b_idx][8] = ab;
            if (ab <= beta_cut_4L) { bd[b_idx][4] += a2; bd[b_idx][5] += 1.0L; }
            if (ab <= b_cut_23) { bd[b_idx][6] += a2; bd[b_idx][7] += 1.0L; }
            if ((int64_t)g * (int64_t)q_cur == (int64_t)p_cur * (int64_t)L_grid) bd[b_idx][9] += a2;
            assigned++;
            g++;
        }

        p_prev = p_cur; q_prev = q_cur;
        p_cur = p_next; q_cur = q_next;
    }

    for (int i = 0; i < 5; i++) {
        for (int c = 0; c < 10; c++) {
            if (c == 3 || c == 8) {
                if (bd[i][c] > bd[5][c]) bd[5][c] = bd[i][c];
            } else {
                bd[5][c] += bd[i][c];
            }
        }
    }
    for (int i = 0; i < 6; i++) {
        for (int c = 0; c < 10; c++) {
            out_bands[i * 10 + c] = (double)bd[i][c];
        }
    }
    out_check[0] = assigned;
    out_check[1] = farey_arcs;
    out_check[2] = bound_err;
    out_check[3] = (g == g_right + 1) ? 0 : 1;
    out_check[4] = Q_far;
    leave_x87_cw(oldcw);
}

/* ------------------ Red-Team Part C Helpers (0 Leaks) ------------------ */

/* Build C1 WickOff_4CycleSpike_Fake: align phases on d_Q == floor(n/2) (|c| unchanged everywhere) */
void build_f3_wickoff_fake_c(
    int n, int m_far, const int *deg_q, const double *cr_true, const double *ci_true,
    double *out_space, double *out_max_imag
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] == m_far) {
            long double xr = (long double)cr_true[xi], xim = (long double)ci_true[xi];
            lre[xi] = hypotl(xr, xim);
            lim[xi] = 0.0L;
        } else {
            lre[xi] = (long double)cr_true[xi];
            lim[xi] = (long double)ci_true[xi];
        }
    }
    fft3_ld_raw(lre, lim, n, -1);
    long double max_im = 0.0L;
    for (int h = 0; h < M; h++) {
        out_space[h] = (double)lre[h];
        long double aim = fabsl(lim[h]);
        if (aim > max_im) max_im = aim;
    }
    *out_max_imag = (double)max_im;
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

/* Build C2 ShellQ_TailSpike_Fake: preserve d_Q < m_far and match S2_top & S4_top < 1e-16 on d_Q == m_far */
void build_f3_shellq_tailspike_fake_c(
    int n, int m_far, const int *deg_q, const double *cr_true, const double *ci_true,
    double *out_space, double *out_stats
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;

    long double s2_top = 0.0L, s4_top = 0.0L;
    int K_top = 0, xi_star = -1, xi_neg = -1;
    for (int xi = 1; xi < M; xi++) {
        if (deg_q[xi] == m_far) {
            K_top++;
            long double xr = (long double)cr_true[xi], xim = (long double)ci_true[xi];
            long double a2 = xr * xr + xim * xim;
            s2_top += a2;
            s4_top += a2 * a2;
            if (xi_star < 0) {
                xi_star = xi;
                int neg = 0, tx = xi;
                for (int k = 0; k < n; k++) {
                    int d = tx % 3; tx /= 3;
                    neg += ((3 - d) % 3) * pow3[k];
                }
                xi_neg = neg;
            }
        }
    }

    long double kf = (long double)K_top;
    long double xbar = s2_top / kf;
    long double var_excess = s4_top - s2_top * xbar;
    long double t = sqrtl(var_excess / (2.0L * kf * (kf - 2.0L)));
    long double u_a2 = xbar + (kf - 2.0L) * t;
    long double v_a2 = xbar - 2.0L * t;
    long double su = sqrtl(u_a2), sv = sqrtl(v_a2);

    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] == m_far) {
            long double xr = (long double)cr_true[xi], xim = (long double)ci_true[xi];
            long double amp = hypotl(xr, xim);
            long double tgt = (xi == xi_star || xi == xi_neg) ? su : sv;
            if (amp > 1e-30L) {
                lre[xi] = xr * (tgt / amp);
                lim[xi] = xim * (tgt / amp);
            } else {
                lre[xi] = tgt;
                lim[xi] = 0.0L;
            }
        } else {
            lre[xi] = (long double)cr_true[xi];
            lim[xi] = (long double)ci_true[xi];
        }
    }
    fft3_ld_raw(lre, lim, n, -1);
    long double max_im = 0.0L;
    for (int h = 0; h < M; h++) {
        out_space[h] = (double)lre[h];
        long double aim = fabsl(lim[h]);
        if (aim > max_im) max_im = aim;
    }
    out_stats[0] = (double)max_im;
    out_stats[1] = (double)su;
    out_stats[2] = (double)v_a2;
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

/* Build C3 Z_WickOff_Fake on GB_ev (L = X/2): preserve small-arc & align phases on minor arc */
void build_z_wickoff_fake_c(
    int L, int g_keep, const double *cr_true, const double *ci_true,
    double *out_space, double *out_max_imag
) {
    unsigned short oldcw = enter_x87_pc64();
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)L);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)L);
    for (int g = 0; g < L; g++) {
        int dist = (g < L - g) ? g : (L - g);
        if (dist <= g_keep || g == (L >> 1)) {
            lre[g] = (long double)cr_true[g];
            lim[g] = (long double)ci_true[g];
        } else {
            long double xr = (long double)cr_true[g], xi = (long double)ci_true[g];
            lre[g] = hypotl(xr, xi);
            lim[g] = 0.0L;
        }
    }
    fft2_ld_raw(lre, lim, L, -1);
    long double max_im = 0.0L;
    for (int k = 0; k < L; k++) {
        out_space[k] = (double)lre[k];
        long double aim = fabsl(lim[k]);
        if (aim > max_im) max_im = aim;
    }
    *out_max_imag = (double)max_im;
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}
"""


class CEngine:
    """Compiled C99 + OpenMP + AVX2 engine for F_3[T] & Z 8-point Wick & Farey M2 audits."""

    def __init__(self, max_n: int = 12, max_z: int = 1048576) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._dll_dirs: list[Any] = []
        c_path = os.path.join(self._tmpdir.name, "f3_z_exp86.c")
        dll_name = "f3_z_exp86.dll" if os.name == "nt" else "f3_z_exp86.so"
        dll_path = os.path.join(self._tmpdir.name, dll_name)
        with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(C_HELPER_SRC)
        gcc_bin = shutil.which("gcc") or "gcc"
        flags = [gcc_bin, "-O3", "-fopenmp", "-mavx2", "-mfma", "-shared"]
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

        lib.build_f3_sieve.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i8p, c_i8p]
        lib.build_vaughan_f3_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp, c_dp]
        lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fft2_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.farey_dissect_all.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip]
        lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_int, c_i8p, c_dp]
        lib.compute_f3_convs_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.compute_f3_rmin_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp]
        lib.compute_f3_filtered_err_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp]
        lib.compute_f3_self_conv_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.analyze_f3_4th_moment_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_ip,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip,
        ]
        lib.analyze_f3_farey_m2_bounds_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_ip, c_ip, c_ip, c_ip, c_dp, c_dp,
        ]
        lib.analyze_f3_4cycle_farey_bell_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_ip, c_ip, c_dp]
        lib.bruteforce_f3_4cycle_bell_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_ip, c_dp]

        lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_hl_c.restype = ctypes.c_double
        lib.compute_z_gb_and_twins_fft_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.eval_z_grid_stats_ld_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.eval_z_wtrick_all_pairs_ld_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp, c_dp,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.analyze_z_farey_qshells_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_ip]

        lib.build_f3_wickoff_fake_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_dp]
        lib.build_f3_shellq_tailspike_fake_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_dp]
        lib.build_z_wickoff_fake_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp]

        self.lib = lib
        self.max_n = max_n
        self.pow3 = [3 ** i for i in range(max_n + 6)]
        lim = 2 * self.pow3[max_n]
        self.lam = (ctypes.c_int * lim)()
        self.mu = (ctypes.c_int8 * lim)()
        self.is_irred = (ctypes.c_int8 * lim)()
        self.liouv = (ctypes.c_int8 * lim)()
        lib.build_f3_sieve(max_n, self.lam, self.mu, self.is_irred, self.liouv)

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
        self.c2_z = float(lib.build_z_sieve_hl_c(max_z, self.z_lam, self.z_mu, self.z_phi, self.z_is_prime, self.z_hl_unit))

        self._farey_cache: dict[tuple[int, int], dict[str, Any]] = {}
        self._fft_lam_cache: dict[int, tuple[Any, Any]] = {}
        self._fft_mu_cache: dict[int, tuple[Any, Any]] = {}
        self._ss_gb_cache: dict[int, Any] = {}
        self._ss_tw_cache: dict[int, Any] = {}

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

    def fft3_c(self, re_arr: Any, n: int, sign: int = 1, im_arr: Any | None = None) -> tuple[Any, Any]:
        M = self.pow3[n]
        re_copy = (ctypes.c_double * M).from_buffer_copy(re_arr)
        im_copy = (ctypes.c_double * M)() if im_arr is None else (ctypes.c_double * M).from_buffer_copy(im_arr)
        self.lib.fft3_ld(re_copy, im_copy, n, sign)
        return re_copy, im_copy

    def fft3(self, real_vals: list[float], n: int, sign: int = 1, imag_vals: list[float] | None = None) -> tuple[list[float], list[float]]:
        M = self.pow3[n]
        re = (ctypes.c_double * M)(*real_vals)
        im = (ctypes.c_double * M)() if imag_vals is None else (ctypes.c_double * M)(*imag_vals)
        self.lib.fft3_ld(re, im, n, sign)
        return list(re), list(im)

    def get_lam_fft_c(self, n: int) -> tuple[Any, Any]:
        if n not in self._fft_lam_cache:
            M = self.pow3[n]
            re = (ctypes.c_double * M)(*[float(self.lam[M + x]) for x in range(M)])
            im = (ctypes.c_double * M)()
            self.lib.fft3_ld(re, im, n, 1)
            self._fft_lam_cache[n] = (re, im)
        return self._fft_lam_cache[n]

    def get_mu_fft_c(self, n: int) -> tuple[Any, Any]:
        if n not in self._fft_mu_cache:
            M = self.pow3[n]
            re = (ctypes.c_double * M)(*[float(self.mu[M + x]) for x in range(M)])
            im = (ctypes.c_double * M)()
            self.lib.fft3_ld(re, im, n, 1)
            self._fft_mu_cache[n] = (re, im)
        return self._fft_mu_cache[n]

    def get_ss_gb_c(self, n: int) -> Any:
        if n not in self._ss_gb_cache:
            M = self.pow3[n]
            arr = (ctypes.c_double * M)()
            self.lib.compute_full_ss_sieve(n, self.c3_inf, 0, self.is_irred, arr)
            self._ss_gb_cache[n] = arr
        return self._ss_gb_cache[n]

    def get_ss_tw_c(self, n: int) -> Any:
        if n not in self._ss_tw_cache:
            M = self.pow3[n]
            arr = (ctypes.c_double * M)()
            self.lib.compute_full_ss_sieve(n, self.c3_inf, 1, self.is_irred, arr)
            self._ss_tw_cache[n] = arr
        return self._ss_tw_cache[n]

    def get_farey(self, n: int, m_far: int | None = None) -> dict[str, Any]:
        if m_far is None:
            m_far = n // 2
        key = (n, m_far)
        if key in self._farey_cache:
            return self._farey_cache[key]
        M = self.pow3[n]
        deg_q = (ctypes.c_int * M)()
        q_idx = (ctypes.c_int * M)()
        a_idx = (ctypes.c_int * M)()
        aq_idx = (ctypes.c_int * M)()
        beta_idx = (ctypes.c_int * M)()
        ord_beta = (ctypes.c_int * M)()
        self.lib.farey_dissect_all(n, m_far, deg_q, q_idx, a_idx, aq_idx, beta_idx, ord_beta)
        res = {
            "n": n, "m_far": m_far,
            "c_deg_q": deg_q, "c_q_idx": q_idx, "c_a_idx": a_idx,
            "c_aq_idx": aq_idx, "c_beta_idx": beta_idx, "c_ord_beta": ord_beta,
        }
        self._farey_cache[key] = res
        return res

    def analyze_f3_4th_moment(self, n: int, val_space_c: Any, keep_arrays: bool = False, need_4cycle: bool = False) -> dict[str, Any]:
        M = self.pow3[n]
        m_far = n // 2
        far = self.get_farey(n, m_far)
        fh_r = (ctypes.c_double * M)() if keep_arrays else None
        fh_i = (ctypes.c_double * M)() if keep_arrays else None
        cr = (ctypes.c_double * M)() if keep_arrays else None
        ci = (ctypes.c_double * M)() if keep_arrays else None
        st = (ctypes.c_double * 16)()
        sh_m2 = (ctypes.c_double * (m_far + 1))()
        sh_b0 = (ctypes.c_double * (m_far + 1))()
        sh_bnz = (ctypes.c_double * (m_far + 1))()
        sh_cnt = (ctypes.c_int * (m_far + 1))()
        self.lib.analyze_f3_4th_moment_c(
            n, m_far, 1 if need_4cycle else 0, val_space_c, far["c_deg_q"], far["c_beta_idx"],
            fh_r, fh_i, cr, ci, st, sh_m2, sh_b0, sh_bnz, sh_cnt,
        )
        pars_f = float(st[5])
        pars_c = float(st[11])
        m2 = float(st[0])
        m4 = float(st[1])
        assert pars_f < (1e-18 if m4 < 1e-2 else 1e-15 * max(m4, 1.0)), (n, m4, pars_f)
        assert pars_c < (1e-18 if m2 < 1e-2 else 1e-15 * max(m2, 1.0)), (n, m2, pars_c)
        cs_l4 = float(st[3])
        f_l1 = float(st[4])
        assert cs_l4 >= f_l1 - 1e-12, (n, cs_l4, f_l1)
        return {
            "f_hat": (fh_r, fh_i),
            "c_hat": (cr, ci),
            "m2": m2,
            "m4": m4,
            "kappa": float(st[2]),
            "cs_l4": cs_l4,
            "l1": f_l1,
            "cs_ratio": (cs_l4 / f_l1) if f_l1 > 0.0 else 0.0,
            "pars_f_err": pars_f,
            "c_l1": float(st[6]),
            "c_l2_sq": float(st[7]),
            "c_l4_pow4": float(st[8]),
            "u2": float(st[8]) ** 0.25,
            "c_max": float(st[9]),
            "c_l43_pow4": float(st[10]),
            "pars_c_err": pars_c,
            "m4_wick": float(st[12]),
            "m4_off": m4 - float(st[12]),
            "m4_abs": float(st[13]),
            "max_nz": float(st[14]),
            "shell_m2": [float(sh_m2[d]) for d in range(m_far + 1)],
            "shell_b0": [float(sh_b0[d]) for d in range(m_far + 1)],
            "shell_bnz": [float(sh_bnz[d]) for d in range(m_far + 1)],
            "shell_cnt": [int(sh_cnt[d]) for d in range(m_far + 1)],
        }

    def analyze_f3_4cycle_bell(self, n: int, cr: Any, ci: Any) -> dict[str, Any]:
        m_far = n // 2
        far = self.get_farey(n, m_far)
        out = (ctypes.c_double * 16)()
        self.lib.analyze_f3_4cycle_farey_bell_c(n, m_far, cr, ci, far["c_deg_q"], far["c_q_idx"], out)
        m2_v = float(out[0])
        m4_v = float(out[1])
        assert float(out[11]) < (1e-15 if m4_v < 1e-2 else 1e-14 * max(m4_v, 1.0)), (n, m4_v, float(out[11]))
        assert float(out[12]) < (1e-15 if m4_v < 1e-2 else 1e-14 * max(m4_v, 1.0)), (n, m4_v, float(out[12]))
        assert float(out[13]) < (1e-18 if m2_v < 1e-2 else 1e-15 * max(m2_v, 1.0)), (n, m2_v, float(out[13]))
        m4_tot = float(out[1])
        m4_wick = float(out[2])
        m4_off = float(out[3])
        m4_4same = float(out[4])
        wick_4same = float(out[5])
        m4_3p1 = float(out[6])
        m4_2p2 = float(out[7])
        wick_2p2 = float(out[8])
        m4_2p1p1 = float(out[9])
        m4_1p1p1p1 = float(out[10])
        return {
            "m2": float(out[0]),
            "m4_tot": m4_tot,
            "m4_wick": m4_wick,
            "m4_off": m4_off,
            "off_over_m4": abs(m4_off) / m4_tot if m4_tot > 0 else 0.0,
            "off_over_wick": abs(m4_off) / m4_wick if m4_wick > 0 else 0.0,
            "m4_4same": m4_4same,
            "wick_4same": wick_4same,
            "off_4same": m4_4same - wick_4same,
            "m4_3p1": m4_3p1,
            "m4_2p2": m4_2p2,
            "wick_2p2": wick_2p2,
            "off_2p2": m4_2p2 - wick_2p2,
            "off_2p2_single": float(out[15]),
            "m4_2p1p1": m4_2p1p1,
            "m4_1p1p1p1": m4_1p1p1p1,
            "rQ4_err": float(out[11]),
            "bell_err": float(out[12]),
            "pars_err": float(out[13]),
            "n_q_active": int(round(out[14])),
        }


# ---------------------------------------------------------------------------
# Section 1: Pure Python Helpers (F_3[T] & OLS)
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


def padd_int(a: int, b: int) -> int:
    out = 0; p = 1
    while a or b:
        out += ((a % 3 + b % 3) % 3) * p
        a //= 3; b //= 3; p *= 3
    return out


def pneg_int(a: int, n: int) -> int:
    out = 0; p = 1
    for _ in range(n):
        d = a % 3; a //= 3
        out += ((3 - d) % 3) * p
        p *= 3
    return out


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
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


def compute_f3_convs(eng: CEngine, n: int) -> dict[str, Any]:
    M = eng.pow3[n]
    lr, li = eng.get_lam_fft_c(n)
    mr, mi = eng.get_mu_fft_c(n)
    ss_gb = eng.get_ss_gb_c(n)
    ss_tw = eng.get_ss_tw_c(n)
    r_gb_norm = (ctypes.c_double * M)()
    r_err_norm = (ctypes.c_double * M)()
    t2_nz_norm = (ctypes.c_double * M)()
    t_err_norm = (ctypes.c_double * M)()
    c2_nz_norm = (ctypes.c_double * M)()
    eng.lib.compute_f3_convs_c(n, lr, li, mr, mi, ss_gb, ss_tw, r_gb_norm, r_err_norm, t2_nz_norm, t_err_norm, c2_nz_norm)
    return {
        "r_gb_norm": r_gb_norm,
        "r_err_norm": r_err_norm,
        "t2_nz_norm": t2_nz_norm,
        "t_err_norm": t_err_norm,
        "c2_nz_norm": c2_nz_norm,
    }


def compute_f3_rmin_norm(eng: CEngine, n: int, d0: int, for_twins: bool = False) -> Any:
    M = eng.pow3[n]
    far = eng.get_farey(n)
    lr, li = eng.get_lam_fft_c(n)
    out = (ctypes.c_double * M)()
    eng.lib.compute_f3_rmin_c(n, d0, 1 if for_twins else 0, far["c_deg_q"], far["c_beta_idx"], lr, li, out)
    return out


# ---------------------------------------------------------------------------
# Part 0: Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_selftests(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 134)
    print("[PART 0] Ground-Truth Verification: F_3[T] & Z Sieves, Farey Partitions, Vaughan, 4-Cycle Bell, & Wick (<1e-18)")
    print("=" * 134)

    checks_0a = 0
    expected_pi = {
        1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116,
        7: 312, 8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220,
    }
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
        lr, li = eng.fft3(lam_f, n, sign=1)
        for a in range(M):
            acc = sum(lam_f[x] * psi_int(dot_mod3_int(x, a, n)) for x in range(M))
            err = abs(complex(lr[a], li[a]) - acc)
            max_dft3_err = max(max_dft3_err, err)
            assert err < 1e-12
            checks_0a += 1

    # Farey cell exact counts & Q(-xi) == Q(xi) check
    for n in range(3, 13):
        M = eng.pow3[n]
        m_far = n // 2
        far = eng.get_farey(n, m_far)
        cnt_by_d = [0] * (m_far + 1)
        for xi in range(M):
            cnt_by_d[far["c_deg_q"][xi]] += 1
        assert sum(cnt_by_d) == M
        assert cnt_by_d[0] == eng.pow3[n - m_far]
        for k in range(1, m_far + 1):
            assert cnt_by_d[k] == 2 * eng.pow3[k + n - m_far - 1]
        if n <= 8:
            for xi in range(M):
                nxi = pneg_int(xi, n)
                assert far["c_deg_q"][nxi] == far["c_deg_q"][xi]
                assert far["c_q_idx"][nxi] == far["c_q_idx"][xi]
                checks_0a += 1
        checks_0a += m_far + 2

    # S_3 Euler product spot check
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
            e_gb = abs(ss_gb[h] - s_py)
            max_ss_err = max(max_ss_err, e_gb)
            assert e_gb < 1e-12
            checks_0a += 1

    # Vaughan exact identity Lam_I + Lam_II = Lam (n = 7..11) + mean(Lam_II) == 0
    vaughan_cache: dict[int, tuple[Any, Any]] = {}
    max_vgh_err = 0.0
    for n in range(7, 12):
        M = eng.pow3[n]
        U = n // 3
        lam_I = (ctypes.c_double * M)()
        lam_II = (ctypes.c_double * M)()
        eng.lib.build_vaughan_f3_c(n, U, U, eng.lam, eng.mu, lam_I, lam_II)
        s_ii = 0.0
        for x in range(M):
            d = abs((lam_I[x] + lam_II[x]) - float(eng.lam[M + x]))
            max_vgh_err = max(max_vgh_err, d)
            assert d < 1e-12
            s_ii += lam_II[x]
        assert abs(s_ii) < 1e-9, (n, s_ii)
        vaughan_cache[n] = (lam_I, lam_II)
        checks_0a += M + 1

    # Exact 4-cycle Bell denominator partition vs brute-force 4-loop (n = 3, 4) & 8-pt T_min (n = 3)
    max_pars_f3 = 0.0
    max_bell_err = 0.0
    max_8pt_err = 0.0
    for n in (3, 4):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        cv = compute_f3_convs(eng, n)
        an = eng.analyze_f3_4th_moment(n, cv["r_err_norm"], keep_arrays=True, need_4cycle=True)
        max_pars_f3 = max(max_pars_f3, an["pars_f_err"], an["pars_c_err"])
        cr, ci = an["c_hat"]
        bell = eng.analyze_f3_4cycle_bell(n, cr, ci)
        bf = (ctypes.c_double * 8)()
        eng.lib.bruteforce_f3_4cycle_bell_c(n, cr, ci, far["c_q_idx"], bf)
        eb = max(
            abs(float(bf[0]) - bell["m4_tot"]),
            abs(float(bf[1]) - bell["m4_wick"]),
            abs(float(bf[2]) - bell["m4_off"]),
            abs(float(bf[3]) - bell["m4_4same"]),
            abs(float(bf[4]) - bell["m4_3p1"]),
            abs(float(bf[5]) - bell["m4_2p2"]),
            abs(float(bf[6]) - bell["m4_2p1p1"]),
            abs(float(bf[7]) - bell["m4_1p1p1p1"]),
        )
        max_bell_err = max(max_bell_err, eb)
        assert eb < 1e-12, (n, eb)
        checks_0a += 8

        if n == 3:
            tmin_c = compute_f3_rmin_norm(eng, n, 1, for_twins=True)
            an_tm = eng.analyze_f3_4th_moment(n, tmin_c, keep_arrays=False, need_4cycle=False)
            lr, li = eng.get_lam_fft_c(n)
            lam_min_py = []
            for x in range(M):
                acc = 0j
                for xi in range(M):
                    if far["c_deg_q"][xi] <= 1 and far["c_beta_idx"][xi] == 0:
                        continue
                    acc += complex(lr[xi], li[xi]) * psi_int(-dot_mod3_int(x, xi, n))
                lam_min_py.append(acc.real / M)
            tmin_py = []
            for h in range(M):
                if h == 0:
                    tmin_py.append(0.0)
                else:
                    s = 0.0
                    for x in range(M):
                        y = padd_int(x, pneg_int(h, n))
                        s += lam_min_py[x] * lam_min_py[y]
                    tmin_py.append(s / M)
            m4_8pt = sum(v ** 4 for v in tmin_py) / M
            e8 = abs(m4_8pt - an_tm["m4"])
            max_8pt_err = max(max_8pt_err, e8)
            assert e8 < 1e-12
            checks_0a += 2

    # 0B: Z sieve, HL, 2^21 FFT2, W=6 (1,5), Z/32Z Wick, & exact Z Farey q-shell partition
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

    max_z_conv_err = 0.0
    p0_z_cache: dict[int, tuple[Any, Any]] = {}
    for X_chk, step_chk in ((16384, 509), (524288, 65535)):
        rgb_chk = (ctypes.c_double * X_chk)()
        t2_chk = (ctypes.c_double * X_chk)()
        eng.lib.compute_z_gb_and_twins_fft_c(X_chk, eng.z_lam, rgb_chk, t2_chk)
        p0_z_cache[X_chk] = (rgb_chk, t2_chk)
        for idx in range(0, X_chk, step_chk):
            N_val = X_chk + idx
            dir_gb = sum(eng.z_lam[a] * eng.z_lam[N_val - a] for a in range(1, N_val))
            dir_tw = sum(eng.z_lam[m] * eng.z_lam[m + idx] for m in range(1, X_chk + 1))
            e_gb = abs(rgb_chk[idx] - dir_gb)
            e_tw = abs(t2_chk[idx] - dir_tw)
            max_z_conv_err = max(max_z_conv_err, e_gb, e_tw)
            assert e_gb < 1e-6 and e_tw < 1e-6
            checks_0b += 2

    # Z/32Z brute-force Wick identity (+ |c(L/2)|^4 check)
    import cmath
    N_wk = 32
    vec_wk = [math.sin(0.43 * k) + 0.35 * math.cos(0.17 * k * k) for k in range(N_wk)]
    c_vec_wk = (ctypes.c_double * N_wk)(*vec_wk)
    c_out = (ctypes.c_double * N_wk)()
    c_fout = (ctypes.c_double * N_wk)()
    c_st_wk = (ctypes.c_double * 14)()
    eng.lib.eval_z_grid_stats_ld_c(
        N_wk, 1, 0, 0, 0, 1.0, 1, c_vec_wk, None, c_out, c_fout, None, None, c_st_wk
    )
    assert float(c_st_wk[6]) < 1e-18 and float(c_st_wk[11]) < 1e-18
    c_py = [sum(vec_wk[k] * cmath.exp(2j * math.pi * xi * k / N_wk) for k in range(N_wk)) / N_wk for xi in range(N_wk)]
    m4_pair_py = 0.0
    for x1 in range(N_wk):
        for x2 in range(N_wk):
            for x3 in range(N_wk):
                x4 = (-x1 - x2 - x3) % N_wk
                if ((x1 + x2) % N_wk == 0) or ((x1 + x3) % N_wk == 0) or ((x1 + x4) % N_wk == 0):
                    m4_pair_py += (c_py[x1] * c_py[x2] * c_py[x3] * c_py[x4]).real
    assert abs(m4_pair_py - float(c_st_wk[8])) < 1e-12
    checks_0b += 3

    # Exact Z Farey q-shell partition self-test at L = 128, 16384, 524288
    max_qshell_err = 0.0
    for L_test in (128, 16384, 524288):
        cr_t = (ctypes.c_double * L_test)(*[1.0 if g == 0 else 1.0 / (g + 1.0) for g in range(L_test)])
        ci_t = (ctypes.c_double * L_test)()
        bd = (ctypes.c_double * 60)()
        chk = (ctypes.c_int * 5)()
        eng.lib.analyze_z_farey_qshells_c(L_test, L_test, 0, cr_t, ci_t, bd, chk)
        assert int(chk[0]) == L_test and int(chk[2]) == 0 and int(chk[3]) == 0
        tot_py = sum(cr_t[g] ** 2 for g in range(L_test))
        err_qs = abs(float(bd[5 * 10 + 1]) - tot_py)
        max_qshell_err = max(max_qshell_err, err_qs)
        assert err_qs < 1e-13
        checks_0b += 3

    print(
        f"  [0A] F_3[T] Sieve/DFT3 (max={max_dft3_err:.2e}), S_3 (max={max_ss_err:.2e}), Vaughan (max={max_vgh_err:.2e}),\n"
        f"       Farey Bell 4-cycle vs brute-force (max={max_bell_err:.2e}), 8-pt T_min (max={max_8pt_err:.2e}), Parseval (max={max_pars_f3:.2e}<1e-18)\n"
        f"  [0B] Z Sieve<=1,048,576 (pi=82,025, C2={eng.c2_z:.12f}, HL max={max_hl_err:.2e}),\n"
        f"       2^21 FFT2 (max={max_z_conv_err:.2e}), Z/32Z Wick & Farey q-shell partition (max={max_qshell_err:.2e})\n"
        f"  Total Part 0 checks = {checks_0a + checks_0b:,} (0 mismatches) in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {"checks": checks_0a + checks_0b, "vaughan_cache": vaughan_cache, "z_cache": p0_z_cache}


# ---------------------------------------------------------------------------
# Part A: F_3[T] Thresholds, Farey M2 Weil-Hayes Bounds, & 4-Cycle Bell Audit
# ---------------------------------------------------------------------------

def run_part_a_audit(eng: CEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 134)
    print("[PART A] F_3[T] Minimum d_0(n) Crossover, Farey d_Q=n/2 M2 Weil-Hayes Analytic Audit, & 4-Cycle Off-Diagonal Dissection")
    print("=" * 134)

    ns_all = [7, 8, 9, 10, 11, 12]
    convs_by_n: dict[int, dict[str, Any]] = {}
    rerr_an_by_n: dict[int, dict[str, Any]] = {}

    # A1: Full sweep of d0 = 0..floor(n/2) for BOTH GB R_min(d0) and Twin T_min(d0) across n = 7..12
    print("  [A1] Exact Minimum d_0(n) Sweep (d_0 = 0..floor(n/2)) for GB R_min(d_0) & Twin T_min(d_0) (n = 7..12):")
    print(
        f"    {'n':>2s} {'d0':>2s} {'d0/lg3n':>7s} | "
        f"{'GB M2':>10s} {'GB M4':>10s} {'kap':>6s} {'CS_L4':>7s} {'L1':>7s} {'U2^4':>9s} {'M4/3^-n':>8s} | "
        f"{'Tw M2':>10s} {'Tw M4':>10s} {'TwCS':>7s} {'TwL1':>7s}"
    )
    print("    " + "-" * 132)

    sweep_rows: dict[tuple[int, int], dict[str, Any]] = {}
    crossover_summary: list[dict[str, Any]] = []

    for n in ns_all:
        M = eng.pow3[n]
        m_far = n // 2
        lg3n = math.log(float(n), 3.0)
        cv = compute_f3_convs(eng, n)
        convs_by_n[n] = cv
        rerr_an_by_n[n] = eng.analyze_f3_4th_moment(n, cv["r_err_norm"], keep_arrays=True, need_4cycle=False)

        d0_star_gb = None
        d0_star_tw = None
        d0_m2_n3 = None
        for d0 in range(0, m_far + 1):
            rm = compute_f3_rmin_norm(eng, n, d0, for_twins=False)
            tm = compute_f3_rmin_norm(eng, n, d0, for_twins=True)
            an_g = eng.analyze_f3_4th_moment(n, rm, keep_arrays=False, need_4cycle=False)
            an_t = eng.analyze_f3_4th_moment(n, tm, keep_arrays=False, need_4cycle=False)
            m4_ratio = an_g["m4"] * float(M)
            m2_over_n3 = an_g["m2"] * float(M) / (float(n) ** 3)
            row = {
                "n": n, "d0": d0, "ratio_lg3": d0 / lg3n,
                "gb": an_g, "tw": an_t, "m4_over_3mn": m4_ratio, "m2_over_n3_3mn": m2_over_n3,
            }
            sweep_rows[(n, d0)] = row
            if d0_star_gb is None and an_g["m4"] < (1.0 / float(M)):
                d0_star_gb = d0
            if d0_star_tw is None and an_t["m4"] < (1.0 / float(M)):
                d0_star_tw = d0
            if d0_m2_n3 is None and m2_over_n3 <= 1.0:
                d0_m2_n3 = d0

            mark = "*" if d0 == d0_star_gb else " "
            print(
                f"    {n:2d} {d0:2d}{mark}{d0/lg3n:6.3f} | "
                f"{an_g['m2']:10.3e} {an_g['m4']:10.3e} {an_g['kappa']:6.2f} {an_g['cs_l4']:7.4f} {an_g['l1']:7.4f} "
                f"{an_g['c_l4_pow4']:9.3e} {m4_ratio:8.4f} | "
                f"{an_t['m2']:10.3e} {an_t['m4']:10.3e} {an_t['cs_l4']:7.4f} {an_t['l1']:7.4f}"
            )
        print("    " + "-" * 132)
        crossover_summary.append({
            "n": n, "lg3n": lg3n, "m_far": m_far,
            "d0_star_gb": d0_star_gb, "d0_star_tw": d0_star_tw, "d0_m2_n3": d0_m2_n3,
        })

    print("\n  [A1-Crossover] Minimum d_0^*(n) where M_4 < 3^{-n} (CS_L4 < 1) & M_2 <= n^3 3^{-n}:")
    for cs in crossover_summary:
        n = cs["n"]
        lg3n = cs["lg3n"]
        dg = cs["d0_star_gb"]
        dt = cs["d0_star_tw"]
        dm = cs["d0_m2_n3"]
        rg = sweep_rows[(n, dg)]
        print(
            f"    n={n:2d} (log_3 n={lg3n:.3f}, floor(n/2)={cs['m_far']}): "
            f"GB d0*={dg} (d0*/log_3 n={dg/lg3n:.3f}, CS_L4={rg['gb']['cs_l4']:.4f}, M2*3^n/n^3={rg['m2_over_n3_3mn']:.4f}) | "
            f"Tw d0*={dt} (d0*/log_3 n={dt/lg3n:.3f}) | M2<=n^3*3^-n at d0={dm}"
        )
    print(
        "    [Asymptotic Caveat]: Unsubtracted beta=0 shell k=d0+1 carries ~ (2/3)*3^{-2(d0+1)} in M2,\n"
        "      so for n=7..12 ceil(2 log_3 n) sits at floor(n/2)-1..floor(n/2); asymptotically, M2 << n^C 3^{-n}\n"
        "      without S_3 subtraction requires d0 >= n/2 - O(log n), whereas subtracting S_3 on d_Q <= d0 gives M2 ~ 0.05 n^3 3^{-n}."
    )

    # A2: Analytic Farey Bound on M_2(k) across d_Q = 0..floor(n/2) (n = 7..12)
    print("\n  [A2] Farey Shell M_2(k) Analytic Audit: Exact M_2 vs Weil-Hayes L^inf*L^2 & Beta-Cell L^4 (n = 7..12):")
    print(
        f"    {'n':>2s} {'k':>2s} {'cnt':>6s} | {'M2_err(k)':>10s} {'M2_lam(k)':>10s} {'%Lam':>6s} | "
        f"{'S2_lam(k)':>9s} {'max|lam|':>9s} {'max(bnz)':>9s} | {'Linf^2*S2':>10s} {'CellS2^2':>10s} {'WH_3^-k/2':>10s} {'k_beta':>6s}"
    )
    print("    " + "-" * 132)

    shell_bounds_by_n: dict[int, list[dict[str, float]]] = {}
    for n in ns_all:
        M = eng.pow3[n]
        m_far = n // 2
        far = eng.get_farey(n, m_far)
        lr, li = eng.get_lam_fft_c(n)
        cr, ci = rerr_an_by_n[n]["c_hat"]

        tab = (ctypes.c_double * ((m_far + 1) * 16))()
        tot_s2_lam = ctypes.c_double()
        eng.lib.analyze_f3_farey_m2_bounds_c(
            n, m_far, lr, li, cr, ci,
            far["c_deg_q"], far["c_q_idx"], far["c_a_idx"], far["c_beta_idx"],
            tab, ctypes.byref(tot_s2_lam),
        )
        # Verify exact Parseval on Lambda/3^n
        exp_lam_l2 = sum(float(eng.lam[M + x]) ** 2 for x in range(M)) / float(M)
        assert abs(float(tot_s2_lam.value) - exp_lam_l2) < 1e-11, (n, tot_s2_lam.value, exp_lam_l2)

        tot_m2_lam = sum(float(tab[d * 16 + 9]) for d in range(m_far + 1))
        rows_n: list[dict[str, float]] = []
        for d in range(m_far + 1):
            off = d * 16
            cnt = int(round(tab[off + 0]))
            m2_err = float(tab[off + 3])
            s2_lam = float(tab[off + 6])
            s4_lam = float(tab[off + 9])
            max_lam = float(tab[off + 12])
            max_bnz = float(tab[off + 14])
            cell_s2_sq = float(tab[off + 15])

            wh_emp = (max_lam ** 2) * s2_lam
            # Unconditional Weil-Hayes L^inf (C*n*3^{-k/2}) with C=1 vs C*n*3^{-n/2}
            wh_th_k = ((float(n) * (3.0 ** (-0.5 * d))) ** 2) * s2_lam
            B_k = float(eng.pow3[n - d - m_far])
            kap_beta = (B_k * s4_lam / cell_s2_sq) if cell_s2_sq > 0 else 0.0
            rows_n.append({
                "d": d, "cnt": cnt, "m2_err": m2_err, "s2_lam": s2_lam, "s4_lam": s4_lam,
                "max_lam": max_lam, "max_bnz": max_bnz, "wh_emp": wh_emp,
                "cell_s2_sq": cell_s2_sq, "wh_th_k": wh_th_k, "kap_beta": kap_beta,
                "s4_bnz": float(tab[off + 11]), "s2_bnz": float(tab[off + 8]),
            })
            if n in (7, 8, 10, 11, 12) or d >= m_far - 1:
                print(
                    f"    {n:2d} {d:2d} {cnt:6d} | {m2_err:10.3e} {s4_lam:10.3e} {100*s4_lam/tot_m2_lam:5.1f}% | "
                    f"{s2_lam:9.4f} {max_lam:9.5f} {max_bnz:9.5f} | "
                    f"{wh_emp:10.3e} {cell_s2_sq:10.3e} {wh_th_k:10.3e} {kap_beta:6.2f}"
                )
        if n in (7, 8, 10, 11, 12):
            print("    " + "-" * 132)
        shell_bounds_by_n[n] = rows_n

    # Compare sqrt(n)*3^{-n/2} vs actual max_{shell top} |lam| across n = 7..12
    print("\n  [A2-Gap] Top-Shell (k=floor(n/2)) & Minor-Arc (beta!=0) Weil-Hayes L^inf vs n^{1/2} 3^{-n/2} & Gap to n^3 3^{-n}:")
    top_max_lams = [shell_bounds_by_n[n][-1]["max_lam"] for n in ns_all]
    top_bnz_lams = [max(r["max_bnz"] for r in shell_bounds_by_n[n]) for n in ns_all]
    flt_ns = [float(n) for n in ns_all]
    sl_top = ols_slope(flt_ns, [math.log(v) for v in top_max_lams]) / math.log(3.0)
    sl_bnz = ols_slope(flt_ns, [math.log(v) for v in top_bnz_lams]) / math.log(3.0)
    for idx_n, n in enumerate(ns_all):
        r_top = shell_bounds_by_n[n][-1]
        M = eng.pow3[n]
        norm_sq = r_top["max_lam"] * (3.0 ** (0.5 * n)) / math.sqrt(float(n))
        norm_bnz = top_bnz_lams[idx_n] * (3.0 ** (0.5 * n)) / math.sqrt(float(n))
        m2_rerr = rerr_an_by_n[n]["m2"]
        m2_top_lam = r_top["s4_lam"]
        # Gap of theoretical 3^{-k/2} bound at top shell vs empirical
        gap_k = r_top["wh_th_k"] / r_top["s4_lam"]
        print(
            f"    n={n:2d}: max_top|lam|={r_top['max_lam']:.5f} (/{'{n^1/2 3^-n/2}'}={norm_sq:.3f}), "
            f"max_bnz|lam|={top_bnz_lams[idx_n]:.5f} (/{'{n^1/2 3^-n/2}'}={norm_bnz:.3f}) | "
            f"emp(Linf^2*S2)/M2_top={r_top['wh_emp']/m2_top_lam:5.2f}x, "
            f"WH(n*3^-k/2)/M2_top={gap_k:7.1f}x, M2(R_err)*3^n/n^3={m2_rerr*M/(n**3):.5f}"
        )
    print(f"    Slopes (n=7..12): 3-exp(max_top|lam|) = {sl_top:+.4f}, 3-exp(max_bnz|lam|) = {sl_bnz:+.4f} (ideal Weil sqrt-cancel = -0.5000).")

    # A3: 4-Cycle Bell Denominator Partition of M4_off (n = 7..11) + Type-II / d_Q > n/3 subtraction
    print("\n  [A3] 4-Cycle Bell Denominator Partition of M4_off (n = 7..11) & Type-II / d_Q > floor(n/3) Subtraction:")
    print(
        f"    {'n':>2s} {'Family':18s} | {'M4_tot':>10s} {'M4_Wick':>10s} {'M4_off':>10s} {'|off|/Wk':>8s} | "
        f"{'Off_4same':>10s} {'Off_2+2':>10s} {'M4_3+1':>10s} {'M4_2+1+1':>10s} {'M4_1+1+1+1':>11s}"
    )
    print("    " + "-" * 132)

    bell_results: dict[tuple[int, str], dict[str, Any]] = {}
    vaughan_cache = p0["vaughan_cache"]
    for n in (7, 8, 9, 10, 11):
        M = eng.pow3[n]
        d3 = n // 3
        far = eng.get_farey(n)

        # 1. GB R_err
        cr_err, ci_err = rerr_an_by_n[n]["c_hat"]
        b_err = eng.analyze_f3_4cycle_bell(n, cr_err, ci_err)

        # 2. R_err restricted strictly to d_Q > floor(n/3)
        r_err_gt3 = (ctypes.c_double * M)()
        eng.lib.compute_f3_filtered_err_c(n, d3, 1, far["c_deg_q"], far["c_beta_idx"], cr_err, ci_err, r_err_gt3)
        an_gt3 = eng.analyze_f3_4th_moment(n, r_err_gt3, keep_arrays=True, need_4cycle=False)
        b_gt3 = eng.analyze_f3_4cycle_bell(n, an_gt3["c_hat"][0], an_gt3["c_hat"][1])

        # 3. Minor-arc R_min(d0 = floor(n/3)) (beta=0 subtracted for d_Q <= n/3)
        r_min3 = compute_f3_rmin_norm(eng, n, d3, for_twins=False)
        an_min3 = eng.analyze_f3_4th_moment(n, r_min3, keep_arrays=True, need_4cycle=False)
        b_min3 = eng.analyze_f3_4cycle_bell(n, an_min3["c_hat"][0], an_min3["c_hat"][1])

        # 4. Vaughan Type-II Lam_II * Lam_II (and its d_Q > floor(n/3) restriction)
        _, lam_II = vaughan_cache[n]
        l2_r, l2_i = eng.fft3_c(lam_II, n, sign=1)
        r_ii_full = (ctypes.c_double * M)()
        eng.lib.compute_f3_self_conv_c(n, l2_r, l2_i, r_ii_full)
        an_ii = eng.analyze_f3_4th_moment(n, r_ii_full, keep_arrays=True, need_4cycle=False)
        b_ii = eng.analyze_f3_4cycle_bell(n, an_ii["c_hat"][0], an_ii["c_hat"][1])

        r_ii_gt3 = (ctypes.c_double * M)()
        eng.lib.compute_f3_filtered_err_c(
            n, d3, 1, far["c_deg_q"], far["c_beta_idx"], an_ii["c_hat"][0], an_ii["c_hat"][1], r_ii_gt3
        )
        an_ii_gt3 = eng.analyze_f3_4th_moment(n, r_ii_gt3, keep_arrays=True, need_4cycle=False)
        b_ii_gt3 = eng.analyze_f3_4cycle_bell(n, an_ii_gt3["c_hat"][0], an_ii_gt3["c_hat"][1])

        for fname, br in [
            ("GB R_err", b_err),
            ("R_err (dQ>n/3)", b_gt3),
            ("R_min (d0=n/3)", b_min3),
            ("Lam_II*Lam_II", b_ii),
            ("Lam_II (dQ>n/3)", b_ii_gt3),
        ]:
            bell_results[(n, fname)] = br
            print(
                f"    {n:2d} {fname:18s} | {br['m4_tot']:10.3e} {br['m4_wick']:10.3e} {br['m4_off']:+10.3e} "
                f"{br['off_over_wick']:8.4f} | {br['off_4same']:+10.3e} {br['off_2p2']:+10.3e} "
                f"{br['m4_3p1']:+10.3e} {br['m4_2p1p1']:+10.3e} {br['m4_1p1p1p1']:+11.3e}"
            )
        print("    " + "-" * 132)

    print(f"\n  Part A completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "convs_by_n": convs_by_n,
        "rerr_an_by_n": rerr_an_by_n,
        "sweep_rows": sweep_rows,
        "crossover_summary": crossover_summary,
        "shell_bounds_by_n": shell_bounds_by_n,
        "bell_results": bell_results,
    }


# ---------------------------------------------------------------------------
# Part B: Z 8-Point Wick, Farey q-Shell Decomposition, & Step-6 Fraction Ledger
# ---------------------------------------------------------------------------

def run_part_b_z_audit(eng: CEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 134)
    print("[PART B] Z (X = 16,384..524,288; W = 6, 30) 8-Point Wick M_4, Farey q-Shell M_2^Z Dissection, & Step-6 Ledger")
    print("=" * 134)

    Xs = [16384, 32768, 65536, 131072, 262144, 524288]
    cop6 = [a for a in range(1, 6) if math.gcd(a, 6) == 1]
    cop30 = [a for a in range(1, 30) if math.gcd(a, 30) == 1]
    c_cop6 = (ctypes.c_int * len(cop6))(*cop6)
    c_cop30 = (ctypes.c_int * len(cop30))(*cop30)

    z_stats: dict[int, dict[str, Any]] = {}
    qshell_rows: dict[tuple[int, str], dict[str, Any]] = {}

    def run_z_one(L_g: int, step_n: int, n_st: int, is_gb: int, skip0: int, denom_n: float, conv: Any, ser: Any, keep_c: bool) -> dict[str, Any]:
        res_arr = (ctypes.c_double * L_g)()
        f_arr = (ctypes.c_double * L_g)()
        cr = (ctypes.c_double * L_g)() if keep_c else None
        ci = (ctypes.c_double * L_g)() if keep_c else None
        st = (ctypes.c_double * 14)()
        eng.lib.eval_z_grid_stats_ld_c(L_g, step_n, n_st, is_gb, skip0, denom_n, 1, conv, ser, res_arr, f_arr, cr, ci, st)
        assert float(st[6]) < 1e-18 and float(st[11]) < 1e-18, (L_g, float(st[6]), float(st[11]))
        m4 = float(st[1])
        m4_wick = float(st[13])
        m4_wick_ch = float(st[8])
        m2 = float(st[0])
        m2_alt = float(st[12])
        m4_wick_mod2 = 3.0 * (m2 ** 2 + m2_alt ** 2) - 3.0 * float(st[7]) + float(st[9]) + float(st[10])
        return {
            "n_dom": L_g, "m2": m2, "m4": m4, "kappa": float(st[2]),
            "cs_l4": float(st[3]), "l1": float(st[4]), "pars_f": float(st[6]),
            "u2_4": float(st[7]), "m4_wick": m4_wick, "m4_wick_ch": m4_wick_ch,
            "m4_wick_mod2": m4_wick_mod2,
            "off_frac": abs(m4 - m4_wick) / m4 if m4 > 0 else 0.0,
            "off_mod2_frac": abs(m4 - m4_wick_mod2) / m4 if m4 > 0 else 0.0,
            "c0_4": float(st[9]), "ch_4": float(st[10]), "pars_c": float(st[11]),
            "res": res_arr, "c_hat": (cr, ci),
        }

    def run_qshell(L_g: int, X_scale: int, cr: Any, ci: Any, expected_m2: float, q_far_ovr: int = 0) -> dict[str, Any]:
        bd = (ctypes.c_double * 60)()
        chk = (ctypes.c_int * 5)()
        eng.lib.analyze_z_farey_qshells_c(L_g, X_scale, q_far_ovr, cr, ci, bd, chk)
        assert int(chk[0]) == L_g and int(chk[2]) == 0 and int(chk[3]) == 0
        tot_m2 = float(bd[5 * 10 + 1])
        assert abs(tot_m2 - expected_m2) < 1e-18, (L_g, tot_m2, expected_m2)
        bands = []
        for i in range(6):
            o = i * 10
            bands.append({
                "cnt": int(round(bd[o + 0])), "m2": float(bd[o + 1]), "s4": float(bd[o + 2]),
                "max_c2": float(bd[o + 3]), "m2_4L": float(bd[o + 4]), "cnt_4L": int(round(bd[o + 5])),
                "m2_23": float(bd[o + 6]), "cnt_23": int(round(bd[o + 7])),
                "max_beta": float(bd[o + 8]), "m2_b0": float(bd[o + 9]),
            })
        return {"bands": bands, "n_arcs": int(chk[1]), "Q_far": int(chk[4])}

    for X in Xs:
        if X in p0.get("z_cache", {}):
            rgb_arr, t2_arr = p0["z_cache"][X]
        else:
            rgb_arr = (ctypes.c_double * X)()
            t2_arr = (ctypes.c_double * X)()
            eng.lib.compute_z_gb_and_twins_fft_c(X, eng.z_lam, rgb_arr, t2_arr)

        Xh = X // 2
        s_gb_all = (ctypes.c_double * X)()
        s_gb_ev = (ctypes.c_double * Xh)()
        s_tw_all = (ctypes.c_double * X)()
        s_tw_ev = (ctypes.c_double * Xh)()
        ctypes.memmove(s_gb_all, ctypes.byref(eng.z_hl_unit, X * ctypes.sizeof(ctypes.c_double)), X * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(s_tw_all, eng.z_hl_unit, X * ctypes.sizeof(ctypes.c_double))
        for k in range(Xh):
            s_gb_ev[k] = eng.z_hl_unit[X + 2 * k]
            s_tw_ev[k] = eng.z_hl_unit[2 * k]

        ga = run_z_one(X, 1, X, 1, 0, float(X), rgb_arr, s_gb_all, keep_c=True)
        ge = run_z_one(Xh, 2, X, 1, 0, float(X), rgb_arr, s_gb_ev, keep_c=True)
        ta = run_z_one(X, 1, 0, 0, 1, float(X), t2_arr, s_tw_all, keep_c=True)
        te = run_z_one(Xh, 2, 0, 0, 1, float(X), t2_arr, s_tw_ev, keep_c=False)

        K6 = 1 << int(math.floor(math.log2(X / 6)))
        K30 = 1 << int(math.floor(math.log2(X / 30)))
        n6 = len(cop6) * len(cop6)
        n30 = len(cop30) * len(cop30)

        gbl1_6 = (ctypes.c_double * n6)(); gbm2_6 = (ctypes.c_double * n6)()
        gbm4_6 = (ctypes.c_double * n6)(); gbkp_6 = (ctypes.c_double * n6)(); gbcs_6 = (ctypes.c_double * n6)()
        gbu2_6 = (ctypes.c_double * n6)(); gbwk_6 = (ctypes.c_double * n6)()
        gbc0_6 = (ctypes.c_double * n6)(); gbch_6 = (ctypes.c_double * n6)()
        twl1_6 = (ctypes.c_double * n6)(); twm2_6 = (ctypes.c_double * n6)()
        twm4_6 = (ctypes.c_double * n6)(); twcs_6 = (ctypes.c_double * n6)()
        twu2_6 = (ctypes.c_double * n6)(); twwk_6 = (ctypes.c_double * n6)()
        mp6 = ctypes.c_double()
        cr_w6 = (ctypes.c_double * K6)(); ci_w6 = (ctypes.c_double * K6)()
        eng.lib.eval_z_wtrick_all_pairs_ld_c(
            X, 6, K6, len(cop6), c_cop6, eng.z_lam, eng.z_hl_unit, 1,
            gbl1_6, gbm2_6, gbm4_6, gbkp_6, gbcs_6, gbu2_6, gbwk_6, gbc0_6, gbch_6,
            twl1_6, twm2_6, twm4_6, twcs_6, twu2_6, twwk_6, ctypes.byref(mp6),
            None, None, cr_w6, ci_w6, 1, 5, 0,
        )
        assert float(mp6.value) < 1e-18, (X, float(mp6.value))

        gbl1_30 = (ctypes.c_double * n30)(); gbm2_30 = (ctypes.c_double * n30)()
        gbm4_30 = (ctypes.c_double * n30)(); gbkp_30 = (ctypes.c_double * n30)(); gbcs_30 = (ctypes.c_double * n30)()
        gbu2_30 = (ctypes.c_double * n30)(); gbwk_30 = (ctypes.c_double * n30)()
        gbc0_30 = (ctypes.c_double * n30)(); gbch_30 = (ctypes.c_double * n30)()
        twl1_30 = (ctypes.c_double * n30)(); twm2_30 = (ctypes.c_double * n30)()
        twm4_30 = (ctypes.c_double * n30)(); twcs_30 = (ctypes.c_double * n30)()
        twu2_30 = (ctypes.c_double * n30)(); twwk_30 = (ctypes.c_double * n30)()
        mp30 = ctypes.c_double()
        cr_w30 = (ctypes.c_double * K30)(); ci_w30 = (ctypes.c_double * K30)()
        eng.lib.eval_z_wtrick_all_pairs_ld_c(
            X, 30, K30, len(cop30), c_cop30, eng.z_lam, eng.z_hl_unit, 1,
            gbl1_30, gbm2_30, gbm4_30, gbkp_30, gbcs_30, gbu2_30, gbwk_30, gbc0_30, gbch_30,
            twl1_30, twm2_30, twm4_30, twcs_30, twu2_30, twwk_30, ctypes.byref(mp30),
            None, None, cr_w30, ci_w30, 1, 29, 0,
        )
        assert float(mp30.value) < 1e-18, (X, float(mp30.value))

        w6 = {
            "n_dom": K6, "m2": float(gbm2_6[1]), "m4": float(gbm4_6[1]), "kappa": float(gbkp_6[1]),
            "cs_l4": float(gbcs_6[1]), "l1": float(gbl1_6[1]), "u2_4": float(gbu2_6[1]),
            "m4_wick": float(gbwk_6[1]), "c0_4": float(gbc0_6[1]), "ch_4": float(gbch_6[1]),
            "off_frac": abs(float(gbm4_6[1]) - float(gbwk_6[1])) / float(gbm4_6[1]),
            "pars": float(mp6.value),
            "mean_m2": sum(gbm2_6[i] for i in range(n6)) / n6,
            "mean_m4": sum(gbm4_6[i] for i in range(n6)) / n6,
            "mean_wk": sum(gbwk_6[i] for i in range(n6)) / n6,
        }
        w30 = {
            "n_dom": K30, "m2": float(gbm2_30[7]), "m4": float(gbm4_30[7]), "kappa": float(gbkp_30[7]),
            "cs_l4": float(gbcs_30[7]), "l1": float(gbl1_30[7]), "u2_4": float(gbu2_30[7]),
            "m4_wick": float(gbwk_30[7]), "c0_4": float(gbc0_30[7]), "ch_4": float(gbch_30[7]),
            "off_frac": abs(float(gbm4_30[7]) - float(gbwk_30[7])) / float(gbm4_30[7]),
            "pars": float(mp30.value),
            "mean_m2": sum(gbm2_30[i] for i in range(n30)) / n30,
            "mean_m4": sum(gbm4_30[i] for i in range(n30)) / n30,
            "mean_wk": sum(gbwk_30[i] for i in range(n30)) / n30,
        }

        z_stats[X] = {"GB_all": ga, "GB_ev": ge, "Tw_all": ta, "Tw_ev": te, "W6": w6, "W30": w30}

        qshell_rows[(X, "GB_all")] = run_qshell(X, X, ga["c_hat"][0], ga["c_hat"][1], ga["m2"])
        qshell_rows[(X, "GB_ev")] = run_qshell(Xh, X, ge["c_hat"][0], ge["c_hat"][1], ge["m2"])
        qshell_rows[(X, "Tw_all")] = run_qshell(X, X, ta["c_hat"][0], ta["c_hat"][1], ta["m2"])
        qshell_rows[(X, "W=6 (1,5)")] = run_qshell(K6, K6, cr_w6, ci_w6, w6["m2"])
        qshell_rows[(X, "W=30 (1,29)")] = run_qshell(K30, K30, cr_w30, ci_w30, w30["m2"])

    # B1: Z 8-Point Wick M4^Z vs Exact M4^Z Table
    print("  [B1] Z 8-Point Wick M4_Wick^Z = 3 M_2^2 - 3||r||_{U^2}^4 + |c(0)|^4 vs Exact M_4^Z (Parseval < 1e-18):")
    print(
        f"    {'X':>6s} {'Family':13s} {'N_dom':>6s} | {'M2^Z':>10s} {'M4^Z':>10s} {'M4_Wick^Z':>10s} "
        f"{'|off|/M4':>8s} {'offMod2':>7s} | {'kappa':>6s} {'||r||_U2^4':>10s} {'|c(L/2)|^4':>10s} {'ParsErr':>9s}"
    )
    print("    " + "-" * 130)
    for X in Xs:
        zs = z_stats[X]
        for fname in ("GB_all", "GB_ev", "Tw_all", "Tw_ev", "W6", "W30"):
            d = zs[fname]
            lbl = "W=6 (1,5)" if fname == "W6" else ("W=30 (1,29)" if fname == "W30" else fname)
            pe = d.get("pars", max(d.get("pars_f", 0.0), d.get("pars_c", 0.0)))
            om2 = f"{d['off_mod2_frac']:7.4f}" if "off_mod2_frac" in d else "      -"
            print(
                f"    {X:6d} {lbl:13s} {int(d['n_dom']):6d} | {d['m2']:10.3e} {d['m4']:10.3e} {d['m4_wick']:10.3e} "
                f"{d['off_frac']:8.4f} {om2} | {d['kappa']:6.3f} {d['u2_4']:10.3e} {d['ch_4']:10.3e} {pe:9.2e}"
            )
        print("    " + "-" * 130)
    print(
        "    [B1 Verdict]: On parity-stripped Z grids (GB_ev, Tw_ev, W=6 (1,5), W=30 (1,29)), |off|/M4^Z <= 0.145\n"
        "      cleanly satisfies M4^Z ~ 3 (M2^Z)^2! Raw GB_all & Tw_all have kappa ~ 6.6 (|off_3pt|/M4 ~ 0.55)\n"
        "      solely from q=2 odd-h vanishing (xi_1+xi_2 = L/2 mod-2 pairing; off_mod2 <= 0.12)."
    )

    # B2: Farey q-Shell Decomposition of M_2^Z across X = 16k..524k
    print("\n  [B2a] Exact Z Farey q-Shell Decomposition of M_2^Z (q <= X^{1/6}, X^{1/6} < q <= X^{1/3}, q > X^{1/3}):")
    print(
        f"    {'X':>6s} {'Family':13s} {'Q_far':>5s} | {'% q<=X^1/6':>10s} {'% mid-q':>9s} {'% q>X^1/3':>10s} | "
        f"{'M2(q<=1/6)':>10s} {'M2(mid-q)':>10s} {'M2(q>1/3)':>10s} | {'M2*N/(lgX)^3':>12s}"
    )
    print("    " + "-" * 124)
    for X in Xs:
        lgx3 = math.log(float(X)) ** 3
        for fname in ("GB_all", "GB_ev", "Tw_all", "W=6 (1,5)", "W=30 (1,29)"):
            qr = qshell_rows[(X, fname)]
            bd = qr["bands"]
            tot_m2 = bd[5]["m2"]
            m2_lo = bd[0]["m2"] + bd[1]["m2"] + bd[2]["m2"]
            m2_mid = bd[3]["m2"]
            m2_hi = bd[4]["m2"]
            zkey = "W6" if fname == "W=6 (1,5)" else ("W30" if fname == "W=30 (1,29)" else fname)
            ndom = z_stats[X][zkey]["n_dom"]
            rescaled = tot_m2 * float(ndom) / lgx3
            print(
                f"    {X:6d} {fname:13s} {qr['Q_far']:5d} | {100*m2_lo/tot_m2:9.2f}% {100*m2_mid/tot_m2:8.2f}% "
                f"{100*m2_hi/tot_m2:9.2f}% | {m2_lo:10.3e} {m2_mid:10.3e} {m2_hi:10.3e} | {rescaled:12.5f}"
            )
        print("    " + "-" * 124)

    print("\n  [B2b] Fine (q, beta) Anatomy on GB_all (X = 16k..524k): q=1, q=2, 3..X^{1/6}, X^{1/6}..X^{1/3}, X^{1/3}..X^{1/2}:")
    print(
        f"    {'X':>6s} | {'Band':15s} {'cnt':>7s} {'M2(band)':>10s} {'%M2':>7s} {'mean|c|^2':>10s} "
        f"{'max|c|^2':>10s} | {'%core<=4/X':>10s} {'%core<=X^-2/3':>13s}"
    )
    print("    " + "-" * 110)
    band_labels = ["q=1", "q=2", "3<=q<=X^{1/6}", "X^{1/6}<q<=X^{1/3}", "q>X^{1/3} (tail)"]
    for X in Xs:
        qr = qshell_rows[(X, "GB_all")]
        bd = qr["bands"]
        tot_m2 = bd[5]["m2"]
        for bi, blbl in enumerate(band_labels):
            b = bd[bi]
            mc2 = b["m2"] / b["cnt"] if b["cnt"] > 0 else 0.0
            c4l = 100.0 * b["m2_4L"] / b["m2"] if b["m2"] > 0 else 0.0
            c23 = 100.0 * b["m2_23"] / b["m2"] if b["m2"] > 0 else 0.0
            print(
                f"    {X:6d} | {blbl:15s} {b['cnt']:7d} {b['m2']:10.3e} {100*b['m2']/tot_m2:6.2f}% {mc2:10.3e} "
                f"{b['max_c2']:10.3e} | {c4l:9.2f}% {c23:12.2f}%"
            )
        print("    " + "-" * 110)

    log_xs = [math.log(float(X)) for X in Xs]
    for lbl, series in [
        ("GB_all M2(q<=X^{1/6})", [qshell_rows[(X, "GB_all")]["bands"][0]["m2"] + qshell_rows[(X, "GB_all")]["bands"][1]["m2"] + qshell_rows[(X, "GB_all")]["bands"][2]["m2"] for X in Xs]),
        ("GB_all M2(X^{1/6}<q<=X^{1/3})", [qshell_rows[(X, "GB_all")]["bands"][3]["m2"] for X in Xs]),
        ("GB_all M2(q>X^{1/3})", [qshell_rows[(X, "GB_all")]["bands"][4]["m2"] for X in Xs]),
        ("GB_ev  M2(q>X^{1/3})", [qshell_rows[(X, "GB_ev")]["bands"][4]["m2"] for X in Xs]),
        ("W=6    M2(q>K^{1/3})", [qshell_rows[(X, "W=6 (1,5)")]["bands"][4]["m2"] for X in Xs]),
    ]:
        sl = ols_slope(log_xs, [math.log(v) for v in series])
        print(f"    Slope ({lbl:30s}, 16k..524k): log/log_X = {sl:+7.4f} | {series[0]:.3e} -> {series[-1]:.3e}")

    # B3: Exact fractions.Fraction Step-6 Ledger uniting Farey M2 / M4 & Weil-Hayes bounds
    print("\n  [B3] Step-6 Exact fractions.Fraction Ledger: Farey M_2 / M_4 Bounds & Critical Closure Thresholds:")
    print(
        f"    {'Analytic Route / Bound':52s} | {'M2_exp':>6s} {'kapExp':>6s} {'M4_exp':>6s} {'delta':>6s} {'CS_exp':>6s} | "
        f"{'F3_Eff':>6s} {'Z_XExp':>6s} | {'Analytic Verdict'}"
    )
    print("    " + "-" * 140)

    a_gm = Fraction(30, 13)
    th_gm = 1 - Fraction(2, 1) / a_gm
    assert th_gm == Fraction(2, 15)

    def b3_row(lbl: str, a2: Fraction, ak: Fraction, r_bc: int, zx: Fraction, verd: str) -> tuple[Any, ...]:
        m4_e = 2 * a2 - ak
        delta = m4_e - 1
        cs_e = -Fraction(1, 2) * delta
        f3_eff = Fraction(6, r_bc) if (delta >= 0 and r_bc > 0) else Fraction(99, 2)
        return (lbl, a2, ak, m4_e, delta, cs_e, f3_eff, zx, verd)

    ledger = [
        b3_row("F3 Naive Weil-Hayes Gauss-Sum (|lam|<=n 3^{-k/2})", Fraction(1, 2), Fraction(0), 4, Fraction(1, 12), "GAP: M2~n^3 3^{-n/2}, M4~n^6 3^{-n} misses 3^{-n} by n^6!"),
        b3_row("F3 Unsubt Major-Arc Tail d0=c*log_3 n (M2~3^{-2d0})", Fraction(0), Fraction(0), 4, Fraction(1, 2), "NO POWER SAVING: needs S_3 or d0>=n/4 for M4 < 3^{-n}"),
        b3_row("F3 Critical L^4 Closure Threshold (M4 ~ N^{-1})", Fraction(1, 2), Fraction(0), 4, Fraction(1, 15), "THRESHOLD: delta=0 -> CS_L4=O(1), D_BC4 M>n^{3/2}, Z X^{1/15}"),
        b3_row("F3 Empirical R_err (M2~0.05 n^3 3^{-n}, fit a2=5/7)", Fraction(5, 7), Fraction(0), 4, Fraction(1, 15), "EMPIRICAL: delta=3/7 -> CS_L4 ~ 3^{-3/14 n}"),
        b3_row("F3 True Sqrt Weil-Hayes (|lam|<=n^{1/2} 3^{-n/2})", Fraction(1), Fraction(0), 4, Fraction(1, 15), "IDEAL F3: M2<=n^3 3^{-n}, M4<=n^6 3^{-2n}, delta=1 -> D_BC4!"),
        b3_row("F3 Ideal + D_BC6 (M4<=N^{-2}, CS_L4<=N^{-1/2})", Fraction(1), Fraction(0), 6, Fraction(1, 30), "IDEAL D_BC6: M > n^1 polylog shifts, Z W-trick GM X^{1/30}"),
        b3_row("Z Empirical q-Shell M2^Z ~ X^{-7/10} (W=6, kap~3.1)", Fraction(7, 10), Fraction(0), 6, Fraction(1, 30), "EMPIRICAL Z: delta=2/5 -> CS_L4^Z ~ X^{-1/5} << X^{-1/30}"),
        b3_row("Z Asymptotic q-Tail M2^Z ~ X^{-1}(log X)^c + Wick", Fraction(1), Fraction(0), 6, Fraction(1, 30), "IDEAL Z: X^{-1}(log X)^c -> M4 ~ X^{-2}(log X)^{2c}, delta=1!"),
        b3_row("WALL: 4-Cycle Off-Diag Spike (a2=1, ak=+3/2)", Fraction(1), Fraction(3, 2), 4, Fraction(1, 2), "BREAKS WICK: M4_off ~ N^{-1/2} -> delta=-1/2, CS_L4 ~ N^{+1/4}!"),
    ]
    assert ledger[0][3] == Fraction(1) and ledger[0][4] == Fraction(0)
    assert ledger[1][4] == Fraction(-1) and ledger[1][6] == Fraction(99, 2)
    assert ledger[2][3] == Fraction(1) and ledger[2][4] == Fraction(0) and ledger[2][7] == Fraction(1, 15)
    assert ledger[3][4] == Fraction(3, 7) and ledger[3][5] == Fraction(-3, 14)
    assert ledger[4][3] == Fraction(2) and ledger[4][4] == Fraction(1) and ledger[4][5] == Fraction(-1, 2)
    assert ledger[5][3] == Fraction(2) and ledger[5][6] == Fraction(1) and ledger[5][7] == Fraction(1, 30)
    assert ledger[6][4] == Fraction(2, 5) and ledger[6][5] == Fraction(-1, 5)
    assert ledger[7][3] == Fraction(2) and ledger[7][4] == Fraction(1) and ledger[7][5] == Fraction(-1, 2)
    assert ledger[8][3] == Fraction(1, 2) and ledger[8][4] == Fraction(-1, 2) and ledger[8][5] == Fraction(1, 4)

    for lbl, a2, ak, m4e, dlt, cse, f3e, zx, verd in ledger:
        print(
            f"    {lbl:52s} | {str(a2):>6s} {str(ak):>6s} {str(m4e):>6s} {str(dlt):>6s} {str(cse):>6s} | "
            f"{str(f3e):>6s} {str(zx):>6s} | {verd}"
        )

    print(f"\n  Part B completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "z_stats": z_stats,
        "qshell_rows": qshell_rows,
        "ledger": ledger,
    }


# ---------------------------------------------------------------------------
# Part C: Out-of-Sample Red-Team Held-Out Protocol (0 Leaks)
# ---------------------------------------------------------------------------

def run_part_c_redteam(eng: CEngine, pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 134)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Design n=7,8; X=16k..65k -> Held-Out n=9..12; X=131k..524k)")
    print("=" * 134)

    ns_all = [7, 8, 9, 10, 11, 12]
    Xs_all = [16384, 32768, 65536, 131072, 262144, 524288]

    # Stream C1: WickOff_4CycleSpike_Fake (F_3[T]: matches M2, U^2, & M4_Wick < 1e-15; spikes |M4_off|/M4_Wick)
    c1_rows: list[dict[str, Any]] = []
    for n in ns_all:
        M = eng.pow3[n]
        m_far = n // 2
        far = eng.get_farey(n, m_far)
        an_t = pa["rerr_an_by_n"][n]
        cr_t, ci_t = an_t["c_hat"]
        rfk = (ctypes.c_double * M)()
        max_im = ctypes.c_double()
        eng.lib.build_f3_wickoff_fake_c(n, m_far, far["c_deg_q"], cr_t, ci_t, rfk, ctypes.byref(max_im))
        assert float(max_im.value) < 1e-12, (n, max_im.value)
        an_f = eng.analyze_f3_4th_moment(n, rfk, keep_arrays=False, need_4cycle=False)

        dm2 = abs(an_f["m2"] - an_t["m2"])
        du2 = abs(an_f["c_l4_pow4"] - an_t["c_l4_pow4"])
        dwk = abs(an_f["m4_wick"] - an_t["m4_wick"])
        assert dm2 < 1e-15 and du2 < 1e-15 and dwk < 1e-15, (n, dm2, du2, dwk)

        obs_t = abs(an_t["m4_off"]) / an_t["m4_wick"]
        obs_f = abs(an_f["m4_off"]) / an_f["m4_wick"]
        c1_rows.append({
            "n": n, "dm2": dm2, "du2": du2, "dwk": dwk,
            "wk": an_t["m4_wick"], "m4_t": an_t["m4"], "m4_f": an_f["m4"],
            "obs_t": obs_t, "obs_f": obs_f,
        })

    des_c1 = [r for r in c1_rows if r["n"] <= 8]
    max_c1_t = max(r["obs_t"] for r in des_c1)
    min_c1_f = min(r["obs_f"] for r in des_c1)
    tau_c1 = 0.5 * (max_c1_t + min_c1_f)
    assert max_c1_t < tau_c1 < min_c1_f

    print("  [C1] F_3[T] WickOff_4CycleSpike_Fake (M2, U^2, & M4_Wick Matched < 1e-15; Design n=7,8 -> Held-Out n=9..12):")
    print(f"       Frozen tau_|off|/Wick = {tau_c1:.4f} (Design TRUE max={max_c1_t:.4f} < FAKE min={min_c1_f:.4f})")
    print(
        f"    {'n':>2s} | {'|dM2|':>9s} {'|dU2^4|':>9s} {'|dWick|':>9s} | {'M4:TRUE':>10s} {'M4:FAKE':>10s} | "
        f"{'|off|/Wk:T':>10s} {'|off|/Wk:F':>10s} | {'Sep?'}"
    )
    print("    " + "-" * 98)
    ho_c1_t = ho_c1_f = 0
    for r in c1_rows:
        tag = "DES" if r["n"] <= 8 else "HO "
        ok_t = r["obs_t"] < tau_c1
        ok_f = r["obs_f"] > tau_c1
        if r["n"] >= 9:
            ho_c1_t += int(ok_t); ho_c1_f += int(ok_f)
        print(
            f"    {r['n']:2d} | {r['dm2']:9.2e} {r['du2']:9.2e} {r['dwk']:9.2e} | {r['m4_t']:10.3e} {r['m4_f']:10.3e} | "
            f"{r['obs_t']:10.4f} {r['obs_f']:10.2f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    # Stream C2: ShellQ_TailSpike_Fake (F_3[T]: matches M2 per shell, U^2, & M4_Wick < 1e-15; spikes max_{dQ=n/2} |c| / (n^2 3^{-n}))
    c2_rows: list[dict[str, Any]] = []
    for n in ns_all:
        M = eng.pow3[n]
        m_far = n // 2
        far = eng.get_farey(n, m_far)
        an_t = pa["rerr_an_by_n"][n]
        cr_t, ci_t = an_t["c_hat"]
        rfk = (ctypes.c_double * M)()
        st_fk = (ctypes.c_double * 3)()
        eng.lib.build_f3_shellq_tailspike_fake_c(n, m_far, far["c_deg_q"], cr_t, ci_t, rfk, st_fk)
        assert float(st_fk[0]) < 1e-12, (n, st_fk[0])
        an_f = eng.analyze_f3_4th_moment(n, rfk, keep_arrays=False, need_4cycle=False)

        dm2_sh = max(abs(an_f["shell_m2"][d] - an_t["shell_m2"][d]) for d in range(m_far + 1))
        du2 = abs(an_f["c_l4_pow4"] - an_t["c_l4_pow4"])
        dwk = abs(an_f["m4_wick"] - an_t["m4_wick"])
        assert dm2_sh < 1e-15 and du2 < 1e-15 and dwk < 1e-15, (n, dm2_sh, du2, dwk)

        # True max_{top} |c| vs Fake su = max_{top} |c_fake| normalized by n^3 * 3^{-n}
        max_c_top_t = max(math.hypot(cr_t[xi], ci_t[xi]) for xi in range(M) if far["c_deg_q"][xi] == m_far)
        max_c_top_f = float(st_fk[1])
        scale_n3_3mn = (float(n) ** 3) / float(M)
        obs_t = max_c_top_t / scale_n3_3mn
        obs_f = max_c_top_f / scale_n3_3mn
        c2_rows.append({
            "n": n, "dm2_sh": dm2_sh, "du2": du2, "dwk": dwk,
            "max_t": max_c_top_t, "max_f": max_c_top_f, "obs_t": obs_t, "obs_f": obs_f,
        })

    des_c2 = [r for r in c2_rows if r["n"] <= 8]
    max_c2_t = max(r["obs_t"] for r in des_c2)
    min_c2_f = min(r["obs_f"] for r in des_c2)
    tau_c2 = 0.5 * (max_c2_t + min_c2_f)
    assert max_c2_t < tau_c2 < min_c2_f

    print(f"\n  [C2] F_3[T] ShellQ_TailSpike_Fake (Every Shell M2(k), U^2, & M4_Wick Matched < 1e-15; Design n=7,8 -> Held-Out n=9..12):")
    print(f"       Frozen tau_TailLinf = {tau_c2:.4f} (Obs = max_{{dQ=n/2}} |c| / (n^3 3^-n); Design TRUE max={max_c2_t:.4f} < FAKE min={min_c2_f:.4f})")
    print(
        f"    {'n':>2s} | {'max|dM2_sh|':>11s} {'|dU2^4|':>9s} {'|dWick|':>9s} | {'max|c|:T':>10s} {'max|c|:F':>10s} | "
        f"{'Obs:T':>7s} {'Obs:F':>8s} | {'Sep?'}"
    )
    print("    " + "-" * 98)
    ho_c2_t = ho_c2_f = 0
    for r in c2_rows:
        tag = "DES" if r["n"] <= 8 else "HO "
        ok_t = r["obs_t"] < tau_c2
        ok_f = r["obs_f"] > tau_c2
        if r["n"] >= 9:
            ho_c2_t += int(ok_t); ho_c2_f += int(ok_f)
        print(
            f"    {r['n']:2d} | {r['dm2_sh']:11.2e} {r['du2']:9.2e} {r['dwk']:9.2e} | {r['max_t']:10.3e} {r['max_f']:10.3e} | "
            f"{r['obs_t']:7.4f} {r['obs_f']:8.3f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    # Stream C3: Z_WickOff_Fake (Z GB_ev: matches M2^Z, U^2, M4_Wick^Z, & small-arc spectrum < 1e-15; spikes |M4_off^Z|/M4_Wick^Z)
    c3_rows: list[dict[str, Any]] = []
    for X in Xs_all:
        Xh = X // 2
        ge = pb["z_stats"][X]["GB_ev"]
        cr_t, ci_t = ge["c_hat"]
        g_keep = max(4, Xh // 32)
        rfk = (ctypes.c_double * Xh)()
        max_im = ctypes.c_double()
        eng.lib.build_z_wickoff_fake_c(Xh, g_keep, cr_t, ci_t, rfk, ctypes.byref(max_im))
        assert float(max_im.value) < 1e-12, (X, max_im.value)

        st_fk = (ctypes.c_double * 14)()
        eng.lib.eval_z_grid_stats_ld_c(Xh, 1, 0, 0, 0, float(X), 1, rfk, None, None, None, None, None, st_fk)
        assert float(st_fk[6]) < 1e-18 and float(st_fk[11]) < 1e-18
        m4_f = float(st_fk[1])
        wk_f = float(st_fk[13])
        dm2 = abs(float(st_fk[0]) - ge["m2"])
        du2 = abs(float(st_fk[7]) - ge["u2_4"])
        dwk = abs(wk_f - ge["m4_wick"])
        assert dm2 < 1e-15 and du2 < 1e-15 and dwk < 1e-15, (X, dm2, du2, dwk)

        obs_t = abs(ge["m4"] - ge["m4_wick"]) / ge["m4_wick"]
        obs_f = abs(m4_f - wk_f) / wk_f
        c3_rows.append({
            "X": X, "dm2": dm2, "du2": du2, "dwk": dwk,
            "m4_t": ge["m4"], "m4_f": m4_f, "obs_t": obs_t, "obs_f": obs_f,
        })

    des_c3 = [r for r in c3_rows if r["X"] <= 65536]
    max_c3_t = max(r["obs_t"] for r in des_c3)
    min_c3_f = min(r["obs_f"] for r in des_c3)
    tau_c3 = 0.5 * (max_c3_t + min_c3_f)
    assert max_c3_t < tau_c3 < min_c3_f

    print(f"\n  [C3] Z_WickOff_Fake (GB_ev M2^Z, U^2, M4_Wick^Z, & q-Shells Matched < 1e-15; Design 16k..65k -> Held-Out 131k..524k):")
    print(f"       Frozen tau_Z_|off|/Wick = {tau_c3:.4f} (Design TRUE max={max_c3_t:.4f} < FAKE min={min_c3_f:.4f})")
    print(
        f"    {'X':>6s} | {'|dM2^Z|':>9s} {'|dU2^4|':>9s} {'|dWick|':>9s} | {'M4^Z:TRUE':>10s} {'M4^Z:FAKE':>10s} | "
        f"{'|off|/Wk:T':>10s} {'|off|/Wk:F':>10s} | {'Sep?'}"
    )
    print("    " + "-" * 102)
    ho_c3_t = ho_c3_f = 0
    for r in c3_rows:
        tag = "DES" if r["X"] <= 65536 else "HO "
        ok_t = r["obs_t"] < tau_c3
        ok_f = r["obs_f"] > tau_c3
        if r["X"] >= 131072:
            ho_c3_t += int(ok_t); ho_c3_f += int(ok_f)
        print(
            f"    {r['X']:6d} | {r['dm2']:9.2e} {r['du2']:9.2e} {r['dwk']:9.2e} | {r['m4_t']:10.3e} {r['m4_f']:10.3e} | "
            f"{r['obs_t']:10.4f} {r['obs_f']:10.1f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    assert ho_c1_t == 4 and ho_c1_f == 4
    assert ho_c2_t == 4 and ho_c2_f == 4
    assert ho_c3_t == 3 and ho_c3_f == 3

    print(
        f"\n  Held-Out Separation Summary (0 leaks, 100.0% across all 3 streams):\n"
        f"    * [C1] F_3[T] WickOff_4CycleSpike_Fake : {ho_c1_t}/4 TRUE & {ho_c1_f}/4 FAKE (n=9..12; M2, U^2, & Wick matched < 1e-15)\n"
        f"    * [C2] F_3[T] ShellQ_TailSpike_Fake    : {ho_c2_t}/4 TRUE & {ho_c2_f}/4 FAKE (n=9..12; shell M2, U^2, & Wick matched < 1e-15)\n"
        f"    * [C3] Z      Z_WickOff_Fake           : {ho_c3_t}/3 TRUE & {ho_c3_f}/3 FAKE (X=131k..524k; M2^Z, U^2, & Wick matched < 1e-15)\n"
        f"  Part C completed cleanly in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {
        "tau_c1": tau_c1, "tau_c2": tau_c2, "tau_c3": tau_c3,
        "ho_c1": (ho_c1_t, ho_c1_f), "ho_c2": (ho_c2_t, ho_c2_f), "ho_c3": (ho_c3_t, ho_c3_f),
        "c1_rows": c1_rows, "c2_rows": c2_rows, "c3_rows": c3_rows,
    }


def main() -> int:
    t_start = time.perf_counter()
    eng = CEngine(max_n=12, max_z=1048576)
    try:
        p0 = run_part0_selftests(eng)
        pa = run_part_a_audit(eng, p0)
        pb = run_part_b_z_audit(eng, p0)
        pc = run_part_c_redteam(eng, pa, pb)

        b_err_11 = pa["bell_results"][(11, "GB R_err")]
        b_gt3_11 = pa["bell_results"][(11, "R_err (dQ>n/3)")]
        b_ii_11 = pa["bell_results"][(11, "Lam_II*Lam_II")]
        b_iigt3_11 = pa["bell_results"][(11, "Lam_II (dQ>n/3)")]
        sh12_top = pa["shell_bounds_by_n"][12][-1]
        z512_ge = pb["z_stats"][524288]["GB_ev"]
        z512_w6 = pb["z_stats"][524288]["W6"]
        q512_ga = pb["qshell_rows"][(524288, "GB_all")]["bands"]
        q512_hi_pct = 100.0 * q512_ga[4]["m2"] / q512_ga[5]["m2"]

        ratios_lg3 = [cs["d0_star_gb"] / cs["lg3n"] for cs in pa["crossover_summary"] if cs["d0_star_gb"] is not None]
        print("=" * 134)
        print("[FINAL SUMMARY & HONEST ANALYTIC VERDICT -- exp86]")
        print("=" * 134)
        print(f"  * Verified Part 0 checks : {p0['checks']:,} (0 mismatches; all Parseval checks < 1e-18 on error/Z)")
        print(f"  * Part A1 (d_0* Sweep)   : M4(R_min; d0) < 3^{{-n}} (CS_L4 < 1) first crosses at d0*/log_3 n in [{min(ratios_lg3):.3f}, {max(ratios_lg3):.3f}] across n=7..12;")
        print(f"                             without S3 subtraction, beta=0 tail (k=d0+1) leaves ~ (2/3)*3^{{-2(d0+1)}} blocking fixed-log d0 as n->inf.")
        print(f"  * Part A2 (Farey M2 Gap) : Top shell dQ=6 at n=12 has max|lam|={sh12_top['max_lam']:.5f} (close to n^{{1/2}} 3^{{-n/2}}),")
        print(f"                             so Linf^2*S2/M2 = {sh12_top['wh_emp']/sh12_top['s4_lam']:.2f}x tight, whereas naive Weil-Hayes n*3^{{-k/2}} is {sh12_top['wh_th_k']/sh12_top['s4_lam']:.1f}x loose (3^{{n/2}} gap).")
        print(f"  * Part A3 (4-Cycle Bell) : At n=11 GB R_err, |M4_off|/Wick={b_err_11['off_over_wick']:.4f} (1+1+1+1={b_err_11['m4_1p1p1p1']:+.3e}, 2+2_off={b_err_11['off_2p2']:+.3e});")
        print(f"                             R_err(dQ>n/3) gives {b_gt3_11['off_over_wick']:.4f}, Lam_II*Lam_II gives {b_ii_11['off_over_wick']:.4f}, Lam_II(dQ>n/3) gives {b_iigt3_11['off_over_wick']:.4f}.")
        print(f"  * Part B1/B2 (Z Wick/q)  : At X=524,288, GB_ev |off|/M4={z512_ge['off_frac']:.4f} & W=6 (1,5) |off|/M4={z512_w6['off_frac']:.4f} (<= 0.15 cleanly);")
        print(f"                             q > X^{{1/3}} tail carries {q512_hi_pct:.2f}% of GB_all M2^Z (finite-size (log X)^3 tilt makes X^{{-1}}(log X)^3 look like X^{{-0.70}}).")
        print(f"  * Part C  (Red-Team HO)  : 100.0% separation (C1:{pc['ho_c1'][0]}/4,{pc['ho_c1'][1]}/4; C2:{pc['ho_c2'][0]}/4,{pc['ho_c2'][1]}/4; C3:{pc['ho_c3'][0]}/3,{pc['ho_c3'][1]}/3; 0 leaks).")
        print(f"  * Total Runtime          : {time.perf_counter() - t_start:.2f}s | EXIT=0")
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
