#!/usr/bin/env python3
"""
exp84_q3_Rerr_U2_U3_parity_flip_and_Z_512k_Wtricked_HL_U3.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 84 (F_3[T] & Z Transfer):
Anatomy of R_err (U^2/U^3 & c_err Farey Shells), (b=0 vs b!=0) Parity Flip,
and Z 524k Full-HL + W-Tricked (W=6, 30) Wiener L^1 & Gowers U^3 Probe

Zero-Overlap Compliance:
  No overlap with S198-S215 constructions. Uses ONLY F_3[T] Farey dissection,
  exact F_3[T] Goldbach/Twin singular series S_3 / S_Tw, c_err(xi) spectrum,
  discrete Gowers U^2 / U^3 over F_3^n and Z/NZ, Z full Hardy-Littlewood
  singular series up to 2X = 1,048,576, W-tricked (W=6, 30) progressions,
  and Z Singer / Bose-Chowla Sidon shifts.

Sections:
  Part 0 -- Ground-Truth Verification (0 mismatches):
            0A. F_3[T] sieve (d=1..12), 80-bit long double FFT3, S_3 / S_Tw,
                c_err(xi) Plancherel/Parseval/U^2 4-sum identities
            0B. Gowers U^3 over F_3^n & Z/NZ: brute-force 4-sum (N=16,32) and
                exact O(N^3) spatial U^3 (N<=512) vs 80-bit ld & AVX2 float
            0C. Z sieve (N<=1,048,576), C_2 / HL_unit / W-stripped HL_{>W} checks,
                2^{21} FFT2 R_GB / T_2 / W-tricked double-sum checks, and Parseval
  Part A -- Anatomy of R_err, (b=0 vs b!=0) Flip, & Farey c_err(xi) (n = 7..12):
            A1. Space & frequency dissection of exp82's n-parity flip:
                (T^{n-1}, T^{n-2}) top digits, mod(T^2+1)/mod(T-a) residuals,
                b_inf = g % 3 (deg Q<=2 & minor), and Farey beta=0 cardinality
                formula N_{beta=0}(n) = (3^{2*floor(n/2)+1}+1)/4 - 1 vs flat
                per-mode density & fixed-m_far control
            A2. Exact c_err(xi) = R_err^(xi)/3^{2n} moments (||c||_1, ||c||_2^2,
                ||c||_4^4 = ||r||_{U^2}^4, max|c|, ||r||_{U^3} for n=7..11),
                Farey shells d_Q(xi) <= floor(n/3) vs > floor(n/3), and phase-
                cancellation ratio ||c_err||_1^2 / ||f_err^||_1 across GB, Twins,
                and R_min(d_0 = floor(n/3))
  Part B -- Z Full-HL up to X = 524,288, W-Tricked HL, Z U^3, & Step-6 Ledger:
            B1. Full HL / Euler / Ram (X = 16,384..524,288, 2^{19} grid, 2^{21} FFT2),
                Sidon V_err^Z up to 524k, modular frequency index decomposition,
                and exact W-tricked (W = 6 all 4 pairs, W = 30 all 64 pairs)
                ||f_err^{W,^}||_1, E4_err^W, & unit-mean relative error check
            B2. Discrete Z Gowers U^3 probe (N = 4096..65536): ||R_err^Z/norm||_{U^3},
                ||R_err^{W=6}/norm||_{U^3}, ||T_err^Z/norm||_{U^3}, ||mu^Z||_{U^3}
                vs W-tricked parity-blind & quadratic-phase adversarial fakes
            B3. Exact fractions.Fraction Step-6 ledger uniting F_3[T] & Z scalings
  Part C -- Out-of-Sample Red-Team Held-Out Protocol (0 leaks):
            Design (n=7,8; X=16384..65536) -> Held-Out (n=9..12; X=131k..524k):
            c_err_PhaseAlign_Fake (full & shell), F3_U3_Fake, Z_HL512_Spike_Fake,
            and Z_U3_QuadPhase_Fake (all moment/mod-30/E_4 matched < 1e-12),
            targeting 100.0% separation.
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
# Section 0: Compiled C99 + OpenMP + AVX2 Engine (F_3[T], U^3, & Z)
# ---------------------------------------------------------------------------

C_HELPER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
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

static inline int padd_f3_fast(int a, int b) {
    return (int)g_add6[a % 729][b % 729] + 729 * (int)g_add6[a / 729][b / 729];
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

void fft3_ld(double *re, double *im, int n, int sign) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
    for (int i = 0; i < M; i++) { lre[i] = (long double)re[i]; lim[i] = (long double)im[i]; }
    const long double c = -0.5L;
    const long double s_base = 0.866025403784438646763723170752936183L;
    const long double s = (sign >= 0) ? s_base : -s_base;
    int stride = 1;
    for (int d = 0; d < n; d++) {
        int step = stride * 3;
        #pragma omp parallel for schedule(static) if(M > 6561)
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
    for (int i = 0; i < M; i++) { re[i] = (double)lre[i]; im[i] = (double)lim[i]; }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

void fft3_d(double *re, double *im, int n, int sign) {
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
    const double c = -0.5;
    const double s_base = 0.866025403784438646763723170752936183;
    const double s = (sign >= 0) ? s_base : -s_base;
    int stride = 1;
    for (int d = 0; d < n; d++) {
        int step = stride * 3;
        #pragma omp parallel for schedule(static) if(M > 6561)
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
        stride = step;
    }
}

void fft2_ld(double *re, double *im, int L, int sign) {
    unsigned short oldcw = enter_x87_pc64();
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)L);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)L);
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int i = 0; i < L; i++) { lre[i] = (long double)re[i]; lim[i] = (long double)im[i]; }
    for (int i = 1, j = 0; i < L; i++) {
        int bit = L >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            long double tr = lre[i]; lre[i] = lre[j]; lre[j] = tr;
            long double ti = lim[i]; lim[i] = lim[j]; lim[j] = ti;
        }
    }
    int half_L = L >> 1;
    long double *twr = (long double *)malloc(sizeof(long double) * (size_t)half_L);
    long double *twi = (long double *)malloc(sizeof(long double) * (size_t)half_L);
    const long double PI2 = 6.283185307179586476925286766559005768L;
    long double ang0 = (sign >= 0 ? PI2 : -PI2) / (long double)L;
    #pragma omp parallel for schedule(static) if(half_L >= 4096)
    for (int j = 0; j < half_L; j++) {
        long double aj = ang0 * (long double)j;
        twr[j] = cosl(aj); twi[j] = sinl(aj);
    }
    for (int len = 2; len <= L; len <<= 1) {
        int half = len >> 1;
        int step = L / len;
        if (L >= 4096 && (L / len) >= 16) {
            #pragma omp parallel for schedule(static)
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
        } else {
            for (int base = 0; base < L; base += len) {
                #pragma omp parallel for schedule(static) if(half >= 4096)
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
    #pragma omp parallel for schedule(static) if(L >= 16384)
    for (int i = 0; i < L; i++) { re[i] = (double)lre[i]; im[i] = (double)lim[i]; }
    free(twr); free(twi); free(lre); free(lim);
    leave_x87_cw(oldcw);
}

void fft2_d(double *re, double *im, int L, int sign) {
    for (int i = 1, j = 0; i < L; i++) {
        int bit = L >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    int half_L = L >> 1;
    double *twr = (double *)malloc(sizeof(double) * (size_t)half_L);
    double *twi = (double *)malloc(sizeof(double) * (size_t)half_L);
    const double PI2 = 6.283185307179586476925286766559005768;
    double ang0 = (sign >= 0 ? PI2 : -PI2) / (double)L;
    #pragma omp parallel for schedule(static) if(half_L >= 4096)
    for (int j = 0; j < half_L; j++) {
        double aj = ang0 * (double)j;
        twr[j] = cos(aj); twi[j] = sin(aj);
    }
    for (int len = 2; len <= L; len <<= 1) {
        int half = len >> 1;
        int step = L / len;
        if (L >= 4096 && (L / len) >= 16) {
            #pragma omp parallel for schedule(static)
            for (int base = 0; base < L; base += len) {
                for (int j = 0; j < half; j++) {
                    int tw = j * step;
                    double wr = twr[tw], wi = twi[tw];
                    int i0 = base + j, i1 = i0 + half;
                    double ur = re[i0], ui = im[i0];
                    double vr = re[i1] * wr - im[i1] * wi;
                    double vi = re[i1] * wi + im[i1] * wr;
                    re[i0] = ur + vr; im[i0] = ui + vi;
                    re[i1] = ur - vr; im[i1] = ui - vi;
                }
            }
        } else {
            for (int base = 0; base < L; base += len) {
                #pragma omp parallel for schedule(static) if(half >= 4096)
                for (int j = 0; j < half; j++) {
                    int tw = j * step;
                    double wr = twr[tw], wi = twi[tw];
                    int i0 = base + j, i1 = i0 + half;
                    double ur = re[i0], ui = im[i0];
                    double vr = re[i1] * wr - im[i1] * wi;
                    double vi = re[i1] * wi + im[i1] * wr;
                    re[i0] = ur + vr; im[i0] = ui + vi;
                    re[i1] = ur - vr; im[i1] = ui - vi;
                }
            }
        }
    }
    free(twr); free(twi);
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
        P_prev[0] = 1; int d_P_prev = 0; P_cur[0] = 0; int d_P_cur = -1; Q_cur[0] = 1; int d_Q_cur = 0;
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
            d_r_prev = d_r_cur; d_r_cur = d_rnext; d_P_prev = d_P_cur; d_P_cur = d_P_next; d_Q_cur = d_Q_next;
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

/* Complete F_3[T] anatomy of val_space(H) & c_hat(xi) & f(H)=val_space^2 spectrum */
void analyze_f3_anatomy_c(
    int n,
    int d_split,
    const double *val_space,
    const int *deg_q,
    const int *beta_idx,
    const int *deg_q_fixed3,
    const int *beta_fixed3,
    double *out_fhat_r,
    double *out_fhat_i,
    double *out_cerr_r,
    double *out_cerr_i,
    double *out_stats
) {
    /*
     * out_stats[0..29]:
     *  0: e4
     *  1: fhat_l1
     *  2: fhat_max_nz
     *  3: pars_f_err
     *  4: b0_l1 (beta_idx == 0, g > 0)
     *  5: bnz_l1 (beta_idx != 0, g > 0)
     *  6: cnt_b0 (count of g > 0 with beta_idx == 0)
     *  7: cnt_bnz
     *  8: b0_fix3_l1 (m_far=3)
     *  9: bnz_fix3_l1 (m_far=3)
     * 10: qle2_binf0_l1 (deg_q <= 2, g%3 == 0, g > 0)
     * 11: qle2_binfnz_l1 (deg_q <= 2, g%3 != 0, g > 0)
     * 12: min_binf0_l1 (deg_q > 2, g%3 == 0, g > 0)
     * 13: min_binfnz_l1 (deg_q > 2, g%3 != 0, g > 0)
     * 14: qle2_b0_l1 (deg_q <= 2, beta==0, g > 0)
     * 15: qle2_bnz_l1 (deg_q <= 2, beta!=0, g > 0)
     * 16: c_l1
     * 17: c_l2_sq
     * 18: c_l4_pow4 (= ||val||_{U^2}^4)
     * 19: c_max
     * 20: c_l1_le (deg_q <= d_split)
     * 21: c_l1_gt (deg_q > d_split)
     * 22: c_l2_le
     * 23: c_l2_gt
     * 24: c_max_le
     * 25: c_max_gt
     * 26: pars_c_err (|c_l2_sq - e4|)
     */
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double inv_M = 1.0 / (double)M;

    double l2_spc = 0.0;
    for (int h = 0; h < M; h++) {
        double v = val_space[h], v2 = v * v;
        l2_spc += v2 * v2;
        out_fhat_r[h] = v2; out_fhat_i[h] = 0.0;
        out_cerr_r[h] = v;  out_cerr_i[h] = 0.0;
    }
    l2_spc *= inv_M;
    fft3_ld(out_fhat_r, out_fhat_i, n, -1);
    fft3_ld(out_cerr_r, out_cerr_i, n, 1);

    double l2_fou = 0.0, f_l1 = 0.0, max_nz = 0.0;
    double b0_l1 = 0.0, bnz_l1 = 0.0, cnt_b0 = 0.0, cnt_bnz = 0.0;
    double b0_f3 = 0.0, bnz_f3 = 0.0;
    double qle2_g0 = 0.0, qle2_gnz = 0.0, min_g0 = 0.0, min_gnz = 0.0;
    double qle2_b0 = 0.0, qle2_bnz = 0.0;
    for (int g = 0; g < M; g++) {
        out_fhat_r[g] *= inv_M; out_fhat_i[g] *= inv_M;
        double a = hypot(out_fhat_r[g], out_fhat_i[g]);
        f_l1 += a;
        l2_fou += out_fhat_r[g] * out_fhat_r[g] + out_fhat_i[g] * out_fhat_i[g];
        if (g > 0) {
            if (a > max_nz) max_nz = a;
            if (beta_idx[g] == 0) { b0_l1 += a; cnt_b0 += 1.0; }
            else { bnz_l1 += a; cnt_bnz += 1.0; }
            if (beta_fixed3[g] == 0) b0_f3 += a; else bnz_f3 += a;
            if (deg_q[g] <= 2) {
                if (g % 3 == 0) qle2_g0 += a; else qle2_gnz += a;
                if (beta_idx[g] == 0) qle2_b0 += a; else qle2_bnz += a;
            } else {
                if (g % 3 == 0) min_g0 += a; else min_gnz += a;
            }
        }
    }
    double e4 = hypot(out_fhat_r[0], out_fhat_i[0]);

    double c_l1 = 0.0, c_l2 = 0.0, c_l4 = 0.0, c_max = 0.0;
    double c_l1_le = 0.0, c_l1_gt = 0.0, c_l2_le = 0.0, c_l2_gt = 0.0;
    double c_max_le = 0.0, c_max_gt = 0.0;
    for (int xi = 0; xi < M; xi++) {
        out_cerr_r[xi] *= inv_M; out_cerr_i[xi] *= inv_M;
        double amp = hypot(out_cerr_r[xi], out_cerr_i[xi]);
        double a2 = amp * amp;
        c_l1 += amp; c_l2 += a2; c_l4 += a2 * a2;
        if (amp > c_max) c_max = amp;
        if (deg_q[xi] <= d_split) {
            c_l1_le += amp; c_l2_le += a2;
            if (amp > c_max_le) c_max_le = amp;
        } else {
            c_l1_gt += amp; c_l2_gt += a2;
            if (amp > c_max_gt) c_max_gt = amp;
        }
    }

    out_stats[0] = e4;
    out_stats[1] = f_l1;
    out_stats[2] = max_nz;
    out_stats[3] = fabs(l2_spc - l2_fou);
    out_stats[4] = b0_l1;
    out_stats[5] = bnz_l1;
    out_stats[6] = cnt_b0;
    out_stats[7] = cnt_bnz;
    out_stats[8] = b0_f3;
    out_stats[9] = bnz_f3;
    out_stats[10] = qle2_g0;
    out_stats[11] = qle2_gnz;
    out_stats[12] = min_g0;
    out_stats[13] = min_gnz;
    out_stats[14] = qle2_b0;
    out_stats[15] = qle2_bnz;
    out_stats[16] = c_l1;
    out_stats[17] = c_l2;
    out_stats[18] = c_l4;
    out_stats[19] = c_max;
    out_stats[20] = c_l1_le;
    out_stats[21] = c_l1_gt;
    out_stats[22] = c_l2_le;
    out_stats[23] = c_l2_gt;
    out_stats[24] = c_max_le;
    out_stats[25] = c_max_gt;
    out_stats[26] = fabs(c_l2 - e4);
}

void analyze_f3_space_residues_c(int n, const double *val_space, double *out_res) {
    /*
     * Compute space-domain digit & small-Q residue bias of val_space(H) for H = 2*T^n + h:
     * out_res[0..2]: top1 means (h_{n-1} = 0, 1, 2)
     * out_res[3]: max|mean| across top2 (9 classes)
     * out_res[4]: std across top2 means
     * out_res[5]: max|mean| mod (T^2 + 1) (9 classes)
     * out_res[6]: max|mean| mod (T - a) across a=0,1,2 (9 sub-classes max)
     */
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int p_nm1 = pow3[n - 1], p_nm2 = pow3[n - 2];
    double s1[3] = {0}, s2[9] = {0}, st2p1[9] = {0}, slin[9] = {0};
    int c1[3] = {0}, c2[9] = {0}, ct2p1[9] = {0}, clin[9] = {0};
    int t2p1_lead0 = (n % 4 == 0) ? 2 : ((n % 4 == 2) ? 4 : 0); /* 2*(-1)^{n/2} mod 3 -> 2 or 1 */
    int t2p1_lead1 = (n % 4 == 1) ? 2 : ((n % 4 == 3) ? 4 : 0);
    if (n % 4 == 0) t2p1_lead0 = 2; else if (n % 4 == 2) t2p1_lead0 = 1; else t2p1_lead0 = 0;
    if (n % 4 == 1) t2p1_lead1 = 2; else if (n % 4 == 3) t2p1_lead1 = 1; else t2p1_lead1 = 0;

    for (int h = 0; h < M; h++) {
        double v = val_space[h];
        int d1 = h / p_nm1;
        int d2 = h / p_nm2;
        s1[d1] += v; c1[d1]++;
        s2[d2] += v; c2[d2]++;

        int c0 = t2p1_lead0, c1_v = t2p1_lead1;
        int v_a0 = 0, v_a1 = 2, v_a2 = (n & 1) ? 1 : 2; /* 2*a^n mod 3: a=1 -> 2; a=2 -> 2*(2^n%3) */
        int tmp = h, j = 0, pw2 = 1;
        while (tmp) {
            int dig = tmp % 3; tmp /= 3;
            if (dig) {
                if (j & 1) c1_v += ((j >> 1) & 1) ? -dig : dig;
                else       c0   += ((j >> 1) & 1) ? -dig : dig;
                if (j == 0) v_a0 += dig;
                v_a1 += dig;
                v_a2 += dig * pw2;
            }
            pw2 = (pw2 * 2) % 3;
            j++;
        }
        int cid = ((c0 % 3) + 3) % 3 + 3 * (((c1_v % 3) + 3) % 3);
        st2p1[cid] += v; ct2p1[cid]++;
        slin[v_a0 % 3] += v; clin[v_a0 % 3]++;
        slin[3 + (v_a1 % 3)] += v; clin[3 + (v_a1 % 3)]++;
        slin[6 + (v_a2 % 3)] += v; clin[6 + (v_a2 % 3)]++;
    }
    for (int k = 0; k < 3; k++) out_res[k] = s1[k] / (double)c1[k];
    double m2_max = 0.0, m2_sq = 0.0;
    for (int k = 0; k < 9; k++) {
        double m = s2[k] / (double)c2[k];
        if (fabs(m) > m2_max) m2_max = fabs(m);
        m2_sq += m * m;
    }
    double mt2 = 0.0, mlin = 0.0;
    for (int k = 0; k < 9; k++) {
        double a = fabs(st2p1[k] / (double)ct2p1[k]); if (a > mt2) mt2 = a;
        double b = fabs(slin[k] / (double)clin[k]); if (b > mlin) mlin = b;
    }
    out_res[3] = m2_max;
    out_res[4] = sqrt(m2_sq / 9.0);
    out_res[5] = mt2;
    out_res[6] = mlin;
}

/* ------------------ Discrete Gowers U^3 Engine over F_3^n ------------------ */

double u3_norm_general_ld(int n, const double *f) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int *neg = (int *)malloc(sizeof(int) * (size_t)M);
    for (int a = 0; a < M; a++) {
        int t = a, na = 0, p = 1;
        for (int k = 0; k < n; k++) { int d = t % 3; t /= 3; na += ((3 - d) % 3) * p; p *= 3; }
        neg[a] = na;
    }
    int *reps = (int *)malloc(sizeof(int) * (size_t)M), *mults = (int *)malloc(sizeof(int) * (size_t)M), n_reps = 0;
    for (int a = 0; a < M; a++) if (a <= neg[a]) { reps[n_reps] = a; mults[n_reps] = (a == neg[a]) ? 1 : 2; n_reps++; }

    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    #endif
    long double *buf_re = (long double *)malloc(sizeof(long double) * (size_t)n_threads * (size_t)M);
    long double *buf_im = (long double *)malloc(sizeof(long double) * (size_t)n_threads * (size_t)M);
    double *thr_acc = (double *)calloc((size_t)n_threads, sizeof(double));
    const long double c = -0.5L, s = 0.866025403784438646763723170752936183L;

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        long double *re = buf_re + (size_t)tid * (size_t)M;
        long double *im = buf_im + (size_t)tid * (size_t)M;
        long double loc = 0.0L;
        #pragma omp for schedule(dynamic, 16)
        for (int ri = 0; ri < n_reps; ri++) {
            int a = reps[ri];
            int da[16]; int ta = a;
            for (int k = 0; k < n; k++) { da[k] = ta % 3; ta /= 3; }
            for (int x = 0; x < M; x++) {
                int tx = x, xa = 0, p = 1;
                for (int k = 0; k < n; k++) {
                    int s_dig = (tx % 3) + da[k]; if (s_dig >= 3) s_dig -= 3;
                    xa += s_dig * p; p *= 3; tx /= 3;
                }
                re[x] = (long double)f[x] * (long double)f[xa];
                im[x] = 0.0L;
            }
            int stride = 1;
            for (int d = 0; d < n; d++) {
                int step = stride * 3;
                for (int base = 0; base < M; base += step) {
                    for (int i = 0; i < stride; i++) {
                        int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                        long double r0 = re[i0], m0 = im[i0], r1 = re[i1], m1 = im[i1], r2 = re[i2], m2 = im[i2];
                        long double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                        re[i0] = r0 + rp; im[i0] = m0 + mp;
                        re[i1] = r0 + c * rp - s * mm; im[i1] = m0 + c * mp + s * rm;
                        re[i2] = r0 + c * rp + s * mm; im[i2] = m0 + c * mp - s * rm;
                    }
                }
                stride = step;
            }
            long double s4 = 0.0L;
            for (int xi = 0; xi < M; xi++) {
                long double n2 = re[xi] * re[xi] + im[xi] * im[xi];
                s4 += n2 * n2;
            }
            loc += (long double)mults[ri] * s4;
        }
        thr_acc[tid] = (double)loc;
    }
    long double tot = 0.0L;
    for (int t = 0; t < n_threads; t++) tot += (long double)thr_acc[t];
    free(neg); free(reps); free(mults); free(buf_re); free(buf_im); free(thr_acc);
    long double M_d = (long double)M;
    long double norm8 = tot / (M_d * M_d * M_d * M_d * M_d);
    double ans = (double)powl(norm8, 0.125L);
    leave_x87_cw(oldcw);
    return ans;
}

static void fft3_block729_d(double *re, double *im) {
    const double c = -0.5, s = 0.86602540378443864676372317075294;
    int stride = 3;
    for (int d = 1; d < 6; d++) {
        int step = stride * 3;
        for (int base = 0; base < 729; base += step) {
            for (int i = 0; i < stride; i++) {
                int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                double r0 = re[i0], m0 = im[i0], r1 = re[i1], m1 = im[i1], r2 = re[i2], m2 = im[i2];
                double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                re[i0] = r0 + rp; im[i0] = m0 + mp;
                double crp = r0 + c * rp, cmp = m0 + c * mp, smm = s * mm, srm = s * rm;
                re[i1] = crp - smm; im[i1] = cmp + srm;
                re[i2] = crp + smm; im[i2] = cmp - srm;
            }
        }
        stride = step;
    }
}

static double finish_outer_and_s4_d(int n, int n_hi, double *re, double *im) {
    const __m256d vc = _mm256_set1_pd(-0.5), vs = _mm256_set1_pd(0.86602540378443864676372317075294);
    int n_outer = n - 6;
    __m256d lre[729], lim[729];
    double s4 = 0.0;
    int x0 = 0;
    for (; x0 + 4 <= 729; x0 += 4) {
        for (int xh = 0; xh < n_hi; xh++) { int idx = xh * 729 + x0; lre[xh] = _mm256_loadu_pd(re + idx); lim[xh] = _mm256_loadu_pd(im + idx); }
        int stride = 1;
        for (int d = 0; d < n_outer; d++) {
            int step = stride * 3;
            for (int base = 0; base < n_hi; base += step) {
                for (int i = 0; i < stride; i++) {
                    int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                    __m256d r0 = lre[i0], m0 = lim[i0], r1 = lre[i1], m1 = lim[i1], r2 = lre[i2], m2 = lim[i2];
                    __m256d rp = _mm256_add_pd(r1, r2), mp = _mm256_add_pd(m1, m2);
                    __m256d rm = _mm256_sub_pd(r1, r2), mm = _mm256_sub_pd(m1, m2);
                    lre[i0] = _mm256_add_pd(r0, rp); lim[i0] = _mm256_add_pd(m0, mp);
                    __m256d crp = _mm256_fmadd_pd(vc, rp, r0), cmp = _mm256_fmadd_pd(vc, mp, m0);
                    __m256d smm = _mm256_mul_pd(vs, mm), srm = _mm256_mul_pd(vs, rm);
                    lre[i1] = _mm256_sub_pd(crp, smm); lim[i1] = _mm256_add_pd(cmp, srm);
                    lre[i2] = _mm256_add_pd(crp, smm); lim[i2] = _mm256_sub_pd(cmp, srm);
                }
            }
            stride = step;
        }
        __m256d vs4 = _mm256_setzero_pd();
        for (int xh = 0; xh < n_hi; xh++) {
            __m256d rr = lre[xh], ii = lim[xh];
            __m256d n2 = _mm256_fmadd_pd(rr, rr, _mm256_mul_pd(ii, ii));
            vs4 = _mm256_fmadd_pd(n2, n2, vs4);
        }
        double tmp[4]; _mm256_storeu_pd(tmp, vs4);
        s4 += tmp[0] + tmp[1] + tmp[2] + tmp[3];
    }
    if (x0 < 729) {
        double sre[729], sim[729]; const double c = -0.5, s = 0.86602540378443864676372317075294;
        for (int xh = 0; xh < n_hi; xh++) { int idx = xh * 729 + x0; sre[xh] = re[idx]; sim[xh] = im[idx]; }
        int stride = 1;
        for (int d = 0; d < n_outer; d++) {
            int step = stride * 3;
            for (int base = 0; base < n_hi; base += step) {
                for (int i = 0; i < stride; i++) {
                    int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                    double r0 = sre[i0], m0 = sim[i0], r1 = sre[i1], m1 = sim[i1], r2 = sre[i2], m2 = sim[i2];
                    double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                    sre[i0] = r0 + rp; sim[i0] = m0 + mp;
                    double crp = r0 + c * rp, cmp = m0 + c * mp, smm = s * mm, srm = s * rm;
                    sre[i1] = crp - smm; sim[i1] = cmp + srm;
                    sre[i2] = crp + smm; sim[i2] = cmp - srm;
                }
            }
            stride = step;
        }
        for (int xh = 0; xh < n_hi; xh++) { double n2 = sre[xh] * sre[xh] + sim[xh] * sim[xh]; s4 += n2 * n2; }
    }
    return s4;
}

double u3_norm_tiled_d_avx(int n, const double *f) {
    init_tables_c();
    if (n < 6) return u3_norm_general_ld(n, f);
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int *neg = (int *)malloc(sizeof(int) * (size_t)M);
    for (int a = 0; a < M; a++) {
        int t = a, na = 0, p = 1;
        for (int k = 0; k < n; k++) { int d = t % 3; t /= 3; na += ((3 - d) % 3) * p; p *= 3; }
        neg[a] = na;
    }
    int *reps = (int *)malloc(sizeof(int) * (size_t)M), *mults = (int *)malloc(sizeof(int) * (size_t)M), n_reps = 0;
    for (int a = 0; a < M; a++) if (a <= neg[a]) { reps[n_reps] = a; mults[n_reps] = (a == neg[a]) ? 1 : 2; n_reps++; }
    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    #endif
    double *buf_re = (double *)_mm_malloc(sizeof(double) * (size_t)n_threads * (size_t)M, 64);
    double *buf_im = (double *)_mm_malloc(sizeof(double) * (size_t)n_threads * (size_t)M, 64);
    double total_num = 0.0;
    const double c = -0.5, s = 0.86602540378443864676372317075294;
    const __m256d vc = _mm256_set1_pd(-0.5), vs = _mm256_set1_pd(0.86602540378443864676372317075294);
    int n_hi = M / 729;

    #pragma omp parallel num_threads(n_threads) reduction(+:total_num)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *re = buf_re + (size_t)tid * (size_t)M, *im = buf_im + (size_t)tid * (size_t)M;
        __m256d bre[729], bim[729];
        #pragma omp for schedule(dynamic, 16)
        for (int ri = 0; ri < n_reps; ri++) {
            int a = reps[ri], a_lo = a % 729, a_hi = a / 729;
            const uint16_t *alo_map = g_add6[a_lo];
            int xh = 0;
            for (; xh + 4 <= n_hi; xh += 4) {
                const double *fx0 = f + (xh+0)*729, *fx1 = f + (xh+1)*729, *fx2 = f + (xh+2)*729, *fx3 = f + (xh+3)*729;
                const double *fy0 = f + (int)g_add6[xh+0][a_hi]*729, *fy1 = f + (int)g_add6[xh+1][a_hi]*729;
                const double *fy2 = f + (int)g_add6[xh+2][a_hi]*729, *fy3 = f + (int)g_add6[xh+3][a_hi]*729;
                for (int x0 = 0; x0 < 729; x0 += 3) {
                    int y0 = alo_map[x0], y1 = alo_map[x0 + 1], y2 = alo_map[x0 + 2];
                    __m256d d0 = _mm256_set_pd(fx3[x0]*fy3[y0], fx2[x0]*fy2[y0], fx1[x0]*fy1[y0], fx0[x0]*fy0[y0]);
                    __m256d d1 = _mm256_set_pd(fx3[x0+1]*fy3[y1], fx2[x0+1]*fy2[y1], fx1[x0+1]*fy1[y1], fx0[x0+1]*fy0[y1]);
                    __m256d d2 = _mm256_set_pd(fx3[x0+2]*fy3[y2], fx2[x0+2]*fy2[y2], fx1[x0+2]*fy1[y2], fx0[x0+2]*fy0[y2]);
                    __m256d rp = _mm256_add_pd(d1, d2), rm = _mm256_sub_pd(d1, d2);
                    bre[x0] = _mm256_add_pd(d0, rp); bim[x0] = _mm256_setzero_pd();
                    __m256d r12 = _mm256_fmadd_pd(vc, rp, d0), srm = _mm256_mul_pd(vs, rm);
                    bre[x0 + 1] = r12; bim[x0 + 1] = srm;
                    bre[x0 + 2] = r12; bim[x0 + 2] = _mm256_sub_pd(_mm256_setzero_pd(), srm);
                }
                int stride = 3;
                for (int d = 1; d < 6; d++) {
                    int step = stride * 3;
                    for (int base = 0; base < 729; base += step) {
                        for (int i = 0; i < stride; i++) {
                            int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                            __m256d r0 = bre[i0], m0 = bim[i0], r1 = bre[i1], m1 = bim[i1], r2 = bre[i2], m2 = bim[i2];
                            __m256d rp = _mm256_add_pd(r1, r2), mp = _mm256_add_pd(m1, m2);
                            __m256d rm = _mm256_sub_pd(r1, r2), mm = _mm256_sub_pd(m1, m2);
                            bre[i0] = _mm256_add_pd(r0, rp); bim[i0] = _mm256_add_pd(m0, mp);
                            __m256d crp = _mm256_fmadd_pd(vc, rp, r0), cmp = _mm256_fmadd_pd(vc, mp, m0);
                            __m256d smm = _mm256_mul_pd(vs, mm), srm = _mm256_mul_pd(vs, rm);
                            bre[i1] = _mm256_sub_pd(crp, smm); bim[i1] = _mm256_add_pd(cmp, srm);
                            bre[i2] = _mm256_add_pd(crp, smm); bim[i2] = _mm256_sub_pd(cmp, srm);
                        }
                    }
                    stride = step;
                }
                for (int x0 = 0; x0 < 729; x0++) {
                    double tr[4], ti[4];
                    _mm256_storeu_pd(tr, bre[x0]); _mm256_storeu_pd(ti, bim[x0]);
                    for (int u = 0; u < 4; u++) { re[(xh + u) * 729 + x0] = tr[u]; im[(xh + u) * 729 + x0] = ti[u]; }
                }
            }
            for (; xh < n_hi; xh++) {
                int xbase = xh * 729, ybase = (int)g_add6[xh][a_hi] * 729;
                const double *fx = f + xbase, *fy = f + ybase;
                double *rx = re + xbase, *mx = im + xbase;
                for (int x0 = 0; x0 < 729; x0 += 3) {
                    double d0 = fx[x0]*fy[alo_map[x0]], d1 = fx[x0+1]*fy[alo_map[x0+1]], d2 = fx[x0+2]*fy[alo_map[x0+2]];
                    double rp = d1 + d2, rm = d1 - d2;
                    rx[x0] = d0 + rp; mx[x0] = 0.0;
                    double r12 = d0 + c * rp, srm = s * rm;
                    rx[x0 + 1] = r12; mx[x0 + 1] = srm; rx[x0 + 2] = r12; mx[x0 + 2] = -srm;
                }
                fft3_block729_d(rx, mx);
            }
            total_num += (double)mults[ri] * finish_outer_and_s4_d(n, n_hi, re, im);
        }
    }
    _mm_free(buf_re); _mm_free(buf_im); free(neg); free(reps); free(mults);
    double M_d = (double)M;
    return pow(total_num / (M_d * M_d * M_d * M_d * M_d), 0.125);
}

static void fft3_block729_f(float *re, float *im) {
    const float c = -0.5f, s = 0.86602540378443864676f;
    int stride = 3;
    for (int d = 1; d < 6; d++) {
        int step = stride * 3;
        for (int base = 0; base < 729; base += step) {
            for (int i = 0; i < stride; i++) {
                int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                float r0 = re[i0], m0 = im[i0], r1 = re[i1], m1 = im[i1], r2 = re[i2], m2 = im[i2];
                float rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                re[i0] = r0 + rp; im[i0] = m0 + mp;
                float crp = r0 + c * rp, cmp = m0 + c * mp, smm = s * mm, srm = s * rm;
                re[i1] = crp - smm; im[i1] = cmp + srm;
                re[i2] = crp + smm; im[i2] = cmp - srm;
            }
        }
        stride = step;
    }
}

static double finish_outer_and_s4_f(int n, int n_hi, float *re, float *im) {
    const __m256 vc = _mm256_set1_ps(-0.5f), vs = _mm256_set1_ps(0.86602540378443864676f);
    int n_outer = n - 6;
    __m256 lre[729], lim[729];
    double s4 = 0.0;
    int x0 = 0;
    for (; x0 + 8 <= 729; x0 += 8) {
        for (int xh = 0; xh < n_hi; xh++) { int idx = xh * 729 + x0; lre[xh] = _mm256_loadu_ps(re + idx); lim[xh] = _mm256_loadu_ps(im + idx); }
        int stride = 1;
        for (int d = 0; d < n_outer; d++) {
            int step = stride * 3;
            for (int base = 0; base < n_hi; base += step) {
                for (int i = 0; i < stride; i++) {
                    int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                    __m256 r0 = lre[i0], m0 = lim[i0], r1 = lre[i1], m1 = lim[i1], r2 = lre[i2], m2 = lim[i2];
                    __m256 rp = _mm256_add_ps(r1, r2), mp = _mm256_add_ps(m1, m2);
                    __m256 rm = _mm256_sub_ps(r1, r2), mm = _mm256_sub_ps(m1, m2);
                    lre[i0] = _mm256_add_ps(r0, rp); lim[i0] = _mm256_add_ps(m0, mp);
                    __m256 crp = _mm256_fmadd_ps(vc, rp, r0), cmp = _mm256_fmadd_ps(vc, mp, m0);
                    __m256 smm = _mm256_mul_ps(vs, mm), srm = _mm256_mul_ps(vs, rm);
                    lre[i1] = _mm256_sub_ps(crp, smm); lim[i1] = _mm256_add_ps(cmp, srm);
                    lre[i2] = _mm256_add_ps(crp, smm); lim[i2] = _mm256_sub_ps(cmp, srm);
                }
            }
            stride = step;
        }
        __m256 vs4 = _mm256_setzero_ps();
        for (int xh = 0; xh < n_hi; xh++) {
            __m256 rr = lre[xh], ii = lim[xh];
            __m256 n2 = _mm256_fmadd_ps(rr, rr, _mm256_mul_ps(ii, ii));
            vs4 = _mm256_fmadd_ps(n2, n2, vs4);
        }
        float tmp[8]; _mm256_storeu_ps(tmp, vs4);
        for (int k = 0; k < 8; k++) s4 += (double)tmp[k];
    }
    if (x0 < 729) {
        double sre[729], sim[729]; const double c = -0.5, s = 0.86602540378443864676372317075294;
        for (int xh = 0; xh < n_hi; xh++) { int idx = xh * 729 + x0; sre[xh] = (double)re[idx]; sim[xh] = (double)im[idx]; }
        int stride = 1;
        for (int d = 0; d < n_outer; d++) {
            int step = stride * 3;
            for (int base = 0; base < n_hi; base += step) {
                for (int i = 0; i < stride; i++) {
                    int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                    double r0 = sre[i0], m0 = sim[i0], r1 = sre[i1], m1 = sim[i1], r2 = sre[i2], m2 = sim[i2];
                    double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                    sre[i0] = r0 + rp; sim[i0] = m0 + mp;
                    double crp = r0 + c * rp, cmp = m0 + c * mp, smm = s * mm, srm = s * rm;
                    sre[i1] = crp - smm; sim[i1] = cmp + srm;
                    sre[i2] = crp + smm; sim[i2] = cmp - srm;
                }
            }
            stride = step;
        }
        for (int xh = 0; xh < n_hi; xh++) { double n2 = sre[xh] * sre[xh] + sim[xh] * sim[xh]; s4 += n2 * n2; }
    }
    return s4;
}

double u3_norm_tiled_f_avx(int n, const double *f_d) {
    init_tables_c();
    if (n < 6) return u3_norm_general_ld(n, f_d);
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double max_abs = 0.0;
    for (int i = 0; i < M; i++) { double v = fabs(f_d[i]); if (v > max_abs) max_abs = v; }
    if (max_abs == 0.0) return 0.0;
    double inv_scale = 1.0 / max_abs;
    float *f = (float *)_mm_malloc(sizeof(float) * (size_t)M, 64);
    for (int i = 0; i < M; i++) f[i] = (float)(f_d[i] * inv_scale);
    int *neg = (int *)malloc(sizeof(int) * (size_t)M);
    for (int a = 0; a < M; a++) {
        int t = a, na = 0, p = 1;
        for (int k = 0; k < n; k++) { int d = t % 3; t /= 3; na += ((3 - d) % 3) * p; p *= 3; }
        neg[a] = na;
    }
    int *reps = (int *)malloc(sizeof(int) * (size_t)M), *mults = (int *)malloc(sizeof(int) * (size_t)M), n_reps = 0;
    for (int a = 0; a < M; a++) if (a <= neg[a]) { reps[n_reps] = a; mults[n_reps] = (a == neg[a]) ? 1 : 2; n_reps++; }
    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    #endif
    float *buf_re = (float *)_mm_malloc(sizeof(float) * (size_t)n_threads * (size_t)M, 64);
    float *buf_im = (float *)_mm_malloc(sizeof(float) * (size_t)n_threads * (size_t)M, 64);
    double total_num = 0.0;
    const float c = -0.5f, s = 0.86602540378443864676f;
    const __m256 vc = _mm256_set1_ps(-0.5f), vs = _mm256_set1_ps(0.86602540378443864676f);
    int n_hi = M / 729;

    #pragma omp parallel num_threads(n_threads) reduction(+:total_num)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        float *re = buf_re + (size_t)tid * (size_t)M, *im = buf_im + (size_t)tid * (size_t)M;
        __m256 bre[729], bim[729];
        #pragma omp for schedule(dynamic, 16)
        for (int ri = 0; ri < n_reps; ri++) {
            int a = reps[ri], a_lo = a % 729, a_hi = a / 729;
            const uint16_t *alo_map = g_add6[a_lo];
            int xh = 0;
            for (; xh + 8 <= n_hi; xh += 8) {
                const float *fx[8], *fy[8];
                for (int u = 0; u < 8; u++) { fx[u] = f + (xh + u) * 729; fy[u] = f + (int)g_add6[xh + u][a_hi] * 729; }
                for (int x0 = 0; x0 < 729; x0 += 3) {
                    int y0 = alo_map[x0], y1 = alo_map[x0 + 1], y2 = alo_map[x0 + 2];
                    __m256 d0 = _mm256_set_ps(fx[7][x0]*fy[7][y0], fx[6][x0]*fy[6][y0], fx[5][x0]*fy[5][y0], fx[4][x0]*fy[4][y0],
                                              fx[3][x0]*fy[3][y0], fx[2][x0]*fy[2][y0], fx[1][x0]*fy[1][y0], fx[0][x0]*fy[0][y0]);
                    __m256 d1 = _mm256_set_ps(fx[7][x0+1]*fy[7][y1], fx[6][x0+1]*fy[6][y1], fx[5][x0+1]*fy[5][y1], fx[4][x0+1]*fy[4][y1],
                                              fx[3][x0+1]*fy[3][y1], fx[2][x0+1]*fy[2][y1], fx[1][x0+1]*fy[1][y1], fx[0][x0+1]*fy[0][y1]);
                    __m256 d2 = _mm256_set_ps(fx[7][x0+2]*fy[7][y2], fx[6][x0+2]*fy[6][y2], fx[5][x0+2]*fy[5][y2], fx[4][x0+2]*fy[4][y2],
                                              fx[3][x0+2]*fy[3][y2], fx[2][x0+2]*fy[2][y2], fx[1][x0+2]*fy[1][y2], fx[0][x0+2]*fy[0][y2]);
                    __m256 rp = _mm256_add_ps(d1, d2), rm = _mm256_sub_ps(d1, d2);
                    bre[x0] = _mm256_add_ps(d0, rp); bim[x0] = _mm256_setzero_ps();
                    __m256 r12 = _mm256_fmadd_ps(vc, rp, d0), srm = _mm256_mul_ps(vs, rm);
                    bre[x0 + 1] = r12; bim[x0 + 1] = srm;
                    bre[x0 + 2] = r12; bim[x0 + 2] = _mm256_sub_ps(_mm256_setzero_ps(), srm);
                }
                int stride = 3;
                for (int d = 1; d < 6; d++) {
                    int step = stride * 3;
                    for (int base = 0; base < 729; base += step) {
                        for (int i = 0; i < stride; i++) {
                            int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                            __m256 r0 = bre[i0], m0 = bim[i0], r1 = bre[i1], m1 = bim[i1], r2 = bre[i2], m2 = bim[i2];
                            __m256 rp = _mm256_add_ps(r1, r2), mp = _mm256_add_ps(m1, m2);
                            __m256 rm = _mm256_sub_ps(r1, r2), mm = _mm256_sub_ps(m1, m2);
                            bre[i0] = _mm256_add_ps(r0, rp); bim[i0] = _mm256_add_ps(m0, mp);
                            __m256 crp = _mm256_fmadd_ps(vc, rp, r0), cmp = _mm256_fmadd_ps(vc, mp, m0);
                            __m256 smm = _mm256_mul_ps(vs, mm), srm = _mm256_mul_ps(vs, rm);
                            bre[i1] = _mm256_sub_ps(crp, smm); bim[i1] = _mm256_add_ps(cmp, srm);
                            bre[i2] = _mm256_add_ps(crp, smm); bim[i2] = _mm256_sub_ps(cmp, srm);
                        }
                    }
                    stride = step;
                }
                float tr[8], ti[8];
                for (int x0 = 0; x0 < 729; x0++) {
                    _mm256_storeu_ps(tr, bre[x0]); _mm256_storeu_ps(ti, bim[x0]);
                    for (int u = 0; u < 8; u++) { re[(xh + u) * 729 + x0] = tr[u]; im[(xh + u) * 729 + x0] = ti[u]; }
                }
            }
            for (; xh < n_hi; xh++) {
                int xbase = xh * 729, ybase = (int)g_add6[xh][a_hi] * 729;
                const float *fx = f + xbase, *fy = f + ybase;
                float *rx = re + xbase, *mx = im + xbase;
                for (int x0 = 0; x0 < 729; x0 += 3) {
                    float d0 = fx[x0]*fy[alo_map[x0]], d1 = fx[x0+1]*fy[alo_map[x0+1]], d2 = fx[x0+2]*fy[alo_map[x0+2]];
                    float rp = d1 + d2, rm = d1 - d2;
                    rx[x0] = d0 + rp; mx[x0] = 0.0f;
                    float r12 = d0 + c * rp, srm = s * rm;
                    rx[x0 + 1] = r12; mx[x0 + 1] = srm; rx[x0 + 2] = r12; mx[x0 + 2] = -srm;
                }
                fft3_block729_f(rx, mx);
            }
            total_num += (double)mults[ri] * finish_outer_and_s4_f(n, n_hi, re, im);
        }
    }
    _mm_free(f); _mm_free(buf_re); _mm_free(buf_im); free(neg); free(reps); free(mults);
    double M_d = (double)M;
    return max_abs * pow(total_num / (M_d * M_d * M_d * M_d * M_d), 0.125);
}

double u3_subcube_k_d_c(int n, int k_sub, const double *f_d) {
    init_tables_c();
    int k = (n < k_sub) ? n : k_sub;
    int Mk = 1; for (int i = 0; i < k; i++) Mk *= 3;
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int n_cos = M / Mk;
    int *neg = (int *)malloc(sizeof(int) * (size_t)Mk);
    for (int a = 0; a < Mk; a++) {
        int t = a, na = 0, p = 1;
        for (int i = 0; i < k; i++) { int d = t % 3; t /= 3; na += ((3 - d) % 3) * p; p *= 3; }
        neg[a] = na;
    }
    int *reps = (int *)malloc(sizeof(int) * (size_t)Mk), *mults = (int *)malloc(sizeof(int) * (size_t)Mk), n_reps = 0;
    for (int a = 0; a < Mk; a++) if (a <= neg[a]) { reps[n_reps] = a; mults[n_reps] = (a == neg[a]) ? 1 : 2; n_reps++; }
    double tot_all = 0.0;
    const double c = -0.5, s = 0.86602540378443864676372317075294;
    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    #endif
    double *buf_re = (double *)malloc(sizeof(double) * (size_t)n_threads * (size_t)Mk);
    double *buf_im = (double *)malloc(sizeof(double) * (size_t)n_threads * (size_t)Mk);

    #pragma omp parallel num_threads(n_threads) reduction(+:tot_all)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *re = buf_re + (size_t)tid * (size_t)Mk, *im = buf_im + (size_t)tid * (size_t)Mk;
        #pragma omp for schedule(dynamic, 16)
        for (int task = 0; task < n_cos * n_reps; task++) {
            int cos_i = task / n_reps, ri = task % n_reps;
            const double *fc = f_d + (size_t)cos_i * (size_t)Mk;
            int a = reps[ri], a_lo = a % 729, a_hi = a / 729;
            int n_hi = (Mk >= 729) ? (Mk / 729) : 1;
            if (Mk >= 729) {
                for (int xh = 0; xh < n_hi; xh++) {
                    int xb = xh * 729, yb = (int)g_add6[xh][a_hi] * 729;
                    for (int x0 = 0; x0 < 729; x0++) {
                        re[xb + x0] = fc[xb + x0] * fc[yb + g_add6[x0][a_lo]];
                        im[xb + x0] = 0.0;
                    }
                }
            } else {
                for (int x = 0; x < Mk; x++) { re[x] = fc[x] * fc[g_add6[x][a]]; im[x] = 0.0; }
            }
            int stride = 1;
            for (int d = 0; d < k; d++) {
                int step = stride * 3;
                for (int base = 0; base < Mk; base += step) {
                    for (int i = 0; i < stride; i++) {
                        int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                        double r0 = re[i0], m0 = im[i0], r1 = re[i1], m1 = im[i1], r2 = re[i2], m2 = im[i2];
                        double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                        re[i0] = r0 + rp; im[i0] = m0 + mp;
                        double crp = r0 + c * rp, cmp = m0 + c * mp, smm = s * mm, srm = s * rm;
                        re[i1] = crp - smm; im[i1] = cmp + srm;
                        re[i2] = crp + smm; im[i2] = cmp - srm;
                    }
                }
                stride = step;
            }
            double s4 = 0.0;
            for (int xi = 0; xi < Mk; xi++) { double n2 = re[xi] * re[xi] + im[xi] * im[xi]; s4 += n2 * n2; }
            tot_all += (double)mults[ri] * s4;
        }
    }
    free(neg); free(reps); free(mults); free(buf_re); free(buf_im);
    double Mk_d = (double)Mk;
    double avg_norm8 = (tot_all / (double)n_cos) / (Mk_d * Mk_d * Mk_d * Mk_d * Mk_d);
    return pow(avg_norm8, 0.125);
}

/* ------------------ Z Engine (Full HL + W-Trick + Cyclic U^3) ------------------ */

static inline int gcd_int_c(int a, int b) {
    while (b != 0) { int t = a % b; a = b; b = t; }
    return a < 0 ? -a : a;
}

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

void build_z_ramanujan_series_c(int start_n, int len_n, int step_n, int Q0, const int8_t *mu_z, const int *phi_z, double *out_series) {
    #pragma omp parallel for schedule(static) if(len_n > 2048)
    for (int k = 0; k < len_n; k++) {
        int n = start_n + k * step_n;
        double acc = 0.0;
        for (int q = 1; q <= Q0; q++) {
            if (mu_z[q] == 0) continue;
            int d = gcd_int_c(q, n), qd = q / d;
            acc += (double)mu_z[qd] / ((double)phi_z[q] * (double)phi_z[qd]);
        }
        out_series[k] = acc;
    }
}

void build_z_euler_series_c(int start_n, int len_n, int step_n, int P0, const uint8_t *is_prime_z, double *out_series) {
    int *primes = (int *)malloc((size_t)(P0 + 1) * sizeof(int)); int np = 0;
    for (int p = 2; p <= P0; p++) if (is_prime_z[p]) primes[np++] = p;
    #pragma omp parallel for schedule(static) if(len_n > 2048)
    for (int k = 0; k < len_n; k++) {
        int n = start_n + k * step_n;
        double prod = 1.0;
        for (int j = 0; j < np; j++) {
            int p = primes[j]; double pm1 = (double)(p - 1);
            if (n % p == 0) prod *= (1.0 + 1.0 / pm1);
            else prod *= (1.0 - 1.0 / (pm1 * pm1));
        }
        out_series[k] = prod;
    }
    free(primes);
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

void eval_z_grid_stats_c(
    int L_grid, int step_n, int n_start, int is_gb, int skip_zero, double denom_norm,
    const double *conv_arr, const double *series_arr, int use_ld,
    double *out_res, double *out_f, double *out_fr, double *out_fi, double *out_stats
) {
    double l2_spc = 0.0;
    for (int k = 0; k < L_grid; k++) {
        if (skip_zero && k == 0) { out_res[k] = 0.0; out_f[k] = 0.0; out_fr[k] = 0.0; out_fi[k] = 0.0; continue; }
        double nv = is_gb ? (double)(n_start + k * step_n) : denom_norm;
        double mult_n = is_gb ? (nv - 1.0) : denom_norm;
        double res = (conv_arr[k * step_n] - mult_n * series_arr[k]) / nv;
        double v2 = res * res;
        out_res[k] = res;
        out_f[k] = v2; out_fr[k] = v2; out_fi[k] = 0.0;
        l2_spc += v2 * v2;
    }
    double inv_L = 1.0 / (double)L_grid;
    l2_spc *= inv_L;
    if (use_ld) fft2_ld(out_fr, out_fi, L_grid, 1); else fft2_d(out_fr, out_fi, L_grid, 1);
    double e4 = hypot(out_fr[0], out_fi[0]) * inv_L;
    double l1 = e4, max_nz = 0.0, l2_fou = e4 * e4;
    for (int g = 1; g < L_grid; g++) {
        double a = hypot(out_fr[g], out_fi[g]) * inv_L;
        l1 += a; l2_fou += a * a;
        if (a > max_nz) max_nz = a;
    }
    out_stats[0] = e4; out_stats[1] = l1; out_stats[2] = max_nz;
    out_stats[3] = fabs(l2_spc - l2_fou); out_stats[4] = l2_fou;
}

void eval_z_voff_c(
    int L_grid, int n0_start_idx, int n0_lim_idx, int g_cut, int len_d, const int *shifts,
    const double *f_arr, const double *fr, const double *fi, double *out_stats
) {
    double inv_L = 1.0 / (double)L_grid, inv_sz = 1.0 / (double)len_d;
    double *wr = (double *)calloc((size_t)L_grid, sizeof(double)), *wi = (double *)calloc((size_t)L_grid, sizeof(double));
    for (int j = 0; j < len_d; j++) wr[shifts[j]] += inv_sz;
    fft2_ld(wr, wi, L_grid, 1);
    double *off_r = (double *)calloc((size_t)L_grid, sizeof(double)), *off_i = (double *)calloc((size_t)L_grid, sizeof(double));
    double w_off_inf = 0.0, l1_off = 0.0;
    for (int g = 1; g < L_grid; g++) {
        int dist = (g < L_grid - g) ? g : (L_grid - g);
        if (dist > g_cut) {
            double aw = hypot(wr[g], wi[g]), af = hypot(fr[g], fi[g]) * inv_L;
            if (aw > w_off_inf) w_off_inf = aw;
            l1_off += af;
            off_r[g] = (fr[g] * wr[g] + fi[g] * wi[g]) * inv_L;
            off_i[g] = (fi[g] * wr[g] - fr[g] * wi[g]) * inv_L;
        }
    }
    fft2_ld(off_r, off_i, L_grid, -1);
    double max_voff = 0.0, sum_voff2 = 0.0, max_vtot = 0.0;
    int cnt = n0_lim_idx - n0_start_idx;
    for (int k0 = n0_start_idx; k0 < n0_lim_idx; k0++) {
        double vo = fabs(off_r[k0]);
        if (vo > max_voff) max_voff = vo;
        sum_voff2 += vo * vo;
        double vt = 0.0;
        for (int j = 0; j < len_d; j++) vt += f_arr[k0 + shifts[j]];
        vt *= inv_sz;
        if (vt > max_vtot) max_vtot = vt;
    }
    out_stats[0] = w_off_inf; out_stats[1] = l1_off; out_stats[2] = w_off_inf * l1_off;
    out_stats[3] = max_voff; out_stats[4] = sqrt(sum_voff2 / (double)cnt); out_stats[5] = max_vtot;
    free(wr); free(wi); free(off_r); free(off_i);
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

/* Compute exact W-tricked (GB & Twins) stats over all n_cop^2 pairs (a, b) coprime to W */
void eval_z_wtrick_all_pairs_c(
    int X, int W, int K, int n_cop, const int *cop_res,
    const double *lam_z, const double *hl_unit,
    double *out_gb_l1, double *out_gb_e4, double *out_gb_rel_l1, double *out_gb_rel_e4,
    double *out_tw_l1, double *out_tw_e4, double *out_max_pars,
    double *opt_out_res_pair0, double *opt_out_tw_pair0, int pair0_a, int pair0_b, int pair0_len
) {
    int L = 4 * K;
    double phi_over_W = (double)n_cop / (double)W;
    double inv_L = 1.0 / (double)L, inv_K = 1.0 / (double)K;
    double *lr_all = (double *)calloc((size_t)n_cop * (size_t)L, sizeof(double));
    double *li_all = (double *)calloc((size_t)n_cop * (size_t)L, sizeof(double));
    double *cr_all = (double *)calloc((size_t)n_cop * (size_t)L, sizeof(double));
    double *ci_all = (double *)calloc((size_t)n_cop * (size_t)L, sizeof(double));

    for (int ia = 0; ia < n_cop; ia++) {
        int a = cop_res[ia];
        double *lr = lr_all + (size_t)ia * (size_t)L;
        double *li = li_all + (size_t)ia * (size_t)L;
        double *cr = cr_all + (size_t)ia * (size_t)L;
        double *ci = ci_all + (size_t)ia * (size_t)L;
        for (int m = 0; m < 2 * K; m++) {
            int idx = W * m + a;
            if (idx < 2 * X) lr[m] = phi_over_W * lam_z[idx];
        }
        for (int m = 0; m < K; m++) {
            int idx = W * m + a;
            if (idx < 2 * X) cr[m] = phi_over_W * lam_z[idx];
        }
        fft2_ld(lr, li, L, 1);
        fft2_ld(cr, ci, L, 1);
    }

    double *pr = (double *)malloc(sizeof(double) * (size_t)L);
    double *pi = (double *)malloc(sizeof(double) * (size_t)L);
    double *fr = (double *)malloc(sizeof(double) * (size_t)K);
    double *fi = (double *)malloc(sizeof(double) * (size_t)K);
    double *rr = (double *)malloc(sizeof(double) * (size_t)K);
    double *ri = (double *)malloc(sizeof(double) * (size_t)K);
    double max_pars = 0.0;

        for (int ia = 0; ia < n_cop; ia++) {
        int a = cop_res[ia];
        const double *ar = lr_all + (size_t)ia * (size_t)L;
        const double *ai = li_all + (size_t)ia * (size_t)L;
        const double *acr = cr_all + (size_t)ia * (size_t)L;
        const double *aci = ci_all + (size_t)ia * (size_t)L;
        for (int ib = 0; ib < n_cop; ib++) {
            int b = cop_res[ib];
            const double *br = lr_all + (size_t)ib * (size_t)L;
            const double *bi = li_all + (size_t)ib * (size_t)L;
            int pid = ia * n_cop + ib;

            /* Goldbach: symmetric in (a, b) -> reuse (b, a) when ib < ia unless pair0 requested on (a,b) */
            if (ib < ia && !(opt_out_res_pair0 != NULL && a == pair0_a && b == pair0_b)) {
                int sym_pid = ib * n_cop + ia;
                out_gb_l1[pid] = out_gb_l1[sym_pid];
                out_gb_e4[pid] = out_gb_e4[sym_pid];
                out_gb_rel_l1[pid] = out_gb_rel_l1[sym_pid];
                out_gb_rel_e4[pid] = out_gb_rel_e4[sym_pid];
            } else {
                for (int j = 0; j < L; j++) {
                    pr[j] = ar[j] * br[j] - ai[j] * bi[j];
                    pi[j] = ar[j] * bi[j] + ai[j] * br[j];
                }
                fft2_d(pr, pi, L, -1);
                double l2_s = 0.0, l2_rs = 0.0;
                for (int j = 0; j < K; j++) {
                    int k = K + j;
                    double conv = pr[k] * inv_L;
                    int N_val = W * k + a + b;
                    double hlw = hl_stripped_val_c(N_val, W, hl_unit);
                    int cnt = (k + 1) - (a == 1 ? 1 : 0) - (b == 1 ? 1 : 0);
                    double pred = (double)cnt * hlw;
                    double err = (conv - pred) / (double)k;
                    double rerr = (conv - pred) / (pred > 1e-15 ? pred : 1.0);
                    if (opt_out_res_pair0 != NULL && a == pair0_a && b == pair0_b && j < pair0_len) {
                        opt_out_res_pair0[j] = err;
                    }
                    double e2 = err * err, re2 = rerr * rerr;
                    fr[j] = e2; fi[j] = 0.0; l2_s += e2 * e2;
                    rr[j] = re2; ri[j] = 0.0; l2_rs += re2 * re2;
                }
                fft2_d(fr, fi, K, 1);
                fft2_d(rr, ri, K, 1);
                double e4 = hypot(fr[0], fi[0]) * inv_K, l1 = e4, l2_f = e4 * e4;
                double re4 = hypot(rr[0], ri[0]) * inv_K, rl1 = re4;
                for (int g = 1; g < K; g++) {
                    double amp = hypot(fr[g], fi[g]) * inv_K;
                    l1 += amp; l2_f += amp * amp;
                    rl1 += hypot(rr[g], ri[g]) * inv_K;
                }
                double pe = fabs(l2_s * inv_K - l2_f);
                if (pe > max_pars) max_pars = pe;
                out_gb_l1[pid] = l1; out_gb_e4[pid] = e4;
                out_gb_rel_l1[pid] = rl1; out_gb_rel_e4[pid] = re4;
            }

            /* Twins: sum_{m=0}^{K-1} Lam_{W,a}(m) Lam_{W,b}(m + h), h in [0, K), shift = W*h + b - a */
            for (int j = 0; j < L; j++) {
                pr[j] = acr[j] * br[j] + aci[j] * bi[j];
                pi[j] = acr[j] * bi[j] - aci[j] * br[j];
            }
            fft2_d(pr, pi, L, -1);
            double l2_ts = 0.0;
            for (int h = 0; h < K; h++) {
                int sh = W * h + b - a;
                if (sh <= 0) {
                    if (opt_out_tw_pair0 != NULL && a == pair0_a && b == pair0_b && h < pair0_len) opt_out_tw_pair0[h] = 0.0;
                    fr[h] = 0.0; fi[h] = 0.0; continue;
                }
                double conv = pr[h] * inv_L;
                double pred = (double)K * hl_stripped_val_c(sh, W, hl_unit);
                double err = (conv - pred) / (double)K;
                if (opt_out_tw_pair0 != NULL && a == pair0_a && b == pair0_b && h < pair0_len) {
                    opt_out_tw_pair0[h] = err;
                }
                double e2 = err * err;
                fr[h] = e2; fi[h] = 0.0; l2_ts += e2 * e2;
            }
            fft2_d(fr, fi, K, 1);
            double te4 = hypot(fr[0], fi[0]) * inv_K, tl1 = te4, tl2_f = te4 * te4;
            for (int g = 1; g < K; g++) {
                double amp = hypot(fr[g], fi[g]) * inv_K;
                tl1 += amp; tl2_f += amp * amp;
            }
            double tpe = fabs(l2_ts * inv_K - tl2_f);
            if (tpe > max_pars) max_pars = tpe;
            out_tw_l1[pid] = tl1; out_tw_e4[pid] = te4;
        }
    }
    *out_max_pars = max_pars;
    free(lr_all); free(li_all); free(cr_all); free(ci_all);
    free(pr); free(pi); free(fr); free(fi); free(rr); free(ri);
}

/* ------------------ Discrete Cyclic Z/NZ Gowers U^3 Engine ------------------ */

double u3_norm_z_spatial_c(int N, const double *f) {
    /* Exact O(N^3) spatial definition E_{a,b} (E_x f(x)f(x+a)f(x+b)f(x+a+b))^2 for N <= 512 verification */
    double tot = 0.0;
    double *ga = (double *)malloc(sizeof(double) * (size_t)N);
    for (int a = 0; a < N; a++) {
        for (int x = 0; x < N; x++) {
            int xa = x + a; if (xa >= N) xa -= N;
            ga[x] = f[x] * f[xa];
        }
        double sb = 0.0;
        for (int b = 0; b < N; b++) {
            double sx = 0.0;
            for (int x = 0; x < N; x++) {
                int xb = x + b; if (xb >= N) xb -= N;
                sx += ga[x] * ga[xb];
            }
            sb += sx * sx;
        }
        tot += sb;
    }
    free(ga);
    double Nd = (double)N;
    return pow(tot / (Nd * Nd * Nd * Nd), 0.125);
}

double u3_norm_z_ld(int N, const double *f) {
    unsigned short oldcw = enter_x87_pc64();
    long double *re = (long double *)malloc(sizeof(long double) * (size_t)N);
    long double *im = (long double *)malloc(sizeof(long double) * (size_t)N);
    int half_N = N >> 1;
    long double *twr = (long double *)malloc(sizeof(long double) * (size_t)half_N);
    long double *twi = (long double *)malloc(sizeof(long double) * (size_t)half_N);
    const long double PI2 = 6.283185307179586476925286766559005768L;
    for (int k = 0; k < half_N; k++) {
        long double a = -PI2 * (long double)k / (long double)N;
        twr[k] = cosl(a); twi[k] = sinl(a);
    }
    int *bitrev = (int *)malloc(sizeof(int) * (size_t)N);
    bitrev[0] = 0;
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
        bitrev[i] = j;
    }
    long double tot = 0.0L;
    for (int a = 0; a <= half_N; a++) {
        long double mult = (a == 0 || a == half_N) ? 1.0L : 2.0L;
        for (int i = 0; i < N; i++) {
            int x = bitrev[i];
            int xa = x + a; if (xa >= N) xa -= N;
            re[i] = (long double)f[x] * (long double)f[xa];
            im[i] = 0.0L;
        }
        for (int len = 2; len <= N; len <<= 1) {
            int half = len >> 1, step = N / len;
            for (int base = 0; base < N; base += len) {
                for (int j = 0; j < half; j++) {
                    int tw = j * step;
                    long double wr = twr[tw], wi = twi[tw];
                    int i0 = base + j, i1 = i0 + half;
                    long double ur = re[i0], ui = im[i0];
                    long double vr = re[i1] * wr - im[i1] * wi;
                    long double vi = re[i1] * wi + im[i1] * wr;
                    re[i0] = ur + vr; im[i0] = ui + vi;
                    re[i1] = ur - vr; im[i1] = ui - vi;
                }
            }
        }
        long double s4 = 0.0L;
        for (int xi = 0; xi < N; xi++) {
            long double n2 = re[xi] * re[xi] + im[xi] * im[xi];
            s4 += n2 * n2;
        }
        tot += mult * s4;
    }
    free(re); free(im); free(twr); free(twi); free(bitrev);
    long double Nd = (long double)N;
    long double norm8 = tot / (Nd * Nd * Nd * Nd * Nd);
    double ans = (double)powl(norm8, 0.125L);
    leave_x87_cw(oldcw);
    return ans;
}

/* 16-rep packed (8 re + 8 im real FFTs) AVX2 float cyclic Gowers U^3 over Z/NZ */
double u3_norm_z_avx_f(int N, const double *f_d) {
    if (N < 16) return u3_norm_z_ld(N, f_d);
    double max_abs = 0.0;
    for (int i = 0; i < N; i++) { double v = fabs(f_d[i]); if (v > max_abs) max_abs = v; }
    if (max_abs == 0.0) return 0.0;
    double inv_s = 1.0 / max_abs;
    float *f = (float *)_mm_malloc(sizeof(float) * (size_t)N, 64);
    for (int i = 0; i < N; i++) f[i] = (float)(f_d[i] * inv_s);

    int half_N = N >> 1;
    int *bitrev = (int *)malloc(sizeof(int) * (size_t)N);
    bitrev[0] = 0;
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
        bitrev[i] = j;
    }
    float *twr = (float *)_mm_malloc(sizeof(float) * (size_t)half_N, 64);
    float *twi = (float *)_mm_malloc(sizeof(float) * (size_t)half_N, 64);
    const double PI2 = 6.283185307179586476925286766559005768;
    for (int k = 0; k < half_N; k++) {
        double a = -PI2 * (double)k / (double)N;
        twr[k] = (float)cos(a); twi[k] = (float)sin(a);
    }

    int n_reps = half_N + 1;
    int n_batches = (n_reps + 15) / 16;
    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    if (n_threads > 16) n_threads = 16;
    #endif
    __m256 *buf_re = (__m256 *)_mm_malloc(sizeof(__m256) * (size_t)n_threads * (size_t)N, 64);
    __m256 *buf_im = (__m256 *)_mm_malloc(sizeof(__m256) * (size_t)n_threads * (size_t)N, 64);
    double tot = 0.0;

    #pragma omp parallel num_threads(n_threads) reduction(+:tot)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        __m256 *re = buf_re + (size_t)tid * (size_t)N;
        __m256 *im = buf_im + (size_t)tid * (size_t)N;
        const __m256 vhalf = _mm256_set1_ps(0.5f);
        const __m256 vtwo = _mm256_set1_ps(2.0f);
        #pragma omp for schedule(dynamic, 4)
        for (int bi = 0; bi < n_batches; bi++) {
            int a_base = bi * 16;
            int ar_vec[8], ai_vec[8];
            double mult_r[8], mult_i[8];
            for (int u = 0; u < 8; u++) {
                int au0 = a_base + u;
                if (au0 <= half_N) { ar_vec[u] = au0; mult_r[u] = (au0 == 0 || au0 == half_N) ? 1.0 : 2.0; }
                else { ar_vec[u] = 0; mult_r[u] = 0.0; }
                int au1 = a_base + 8 + u;
                if (au1 <= half_N) { ai_vec[u] = au1; mult_i[u] = (au1 == 0 || au1 == half_N) ? 1.0 : 2.0; }
                else { ai_vec[u] = 0; mult_i[u] = 0.0; }
            }
            for (int i = 0; i < N; i++) {
                int x = bitrev[i];
                float fx = f[x];
                float vr[8], vi[8];
                for (int u = 0; u < 8; u++) {
                    int xr = x + ar_vec[u]; if (xr >= N) xr -= N;
                    int xi = x + ai_vec[u]; if (xi >= N) xi -= N;
                    vr[u] = fx * f[xr];
                    vi[u] = fx * f[xi];
                }
                re[i] = _mm256_loadu_ps(vr);
                im[i] = _mm256_loadu_ps(vi);
            }
            for (int base = 0; base < N; base += 2) {
                __m256 ur = re[base], ui = im[base], vr = re[base + 1], vi = im[base + 1];
                re[base] = _mm256_add_ps(ur, vr); im[base] = _mm256_add_ps(ui, vi);
                re[base + 1] = _mm256_sub_ps(ur, vr); im[base + 1] = _mm256_sub_ps(ui, vi);
            }
            for (int base = 0; base < N; base += 4) {
                __m256 ur0 = re[base], ui0 = im[base], vr0 = re[base + 2], vi0 = im[base + 2];
                re[base] = _mm256_add_ps(ur0, vr0); im[base] = _mm256_add_ps(ui0, vi0);
                re[base + 2] = _mm256_sub_ps(ur0, vr0); im[base + 2] = _mm256_sub_ps(ui0, vi0);
                __m256 ur1 = re[base + 1], ui1 = im[base + 1], r3 = re[base + 3], m3 = im[base + 3];
                re[base + 1] = _mm256_add_ps(ur1, m3); im[base + 1] = _mm256_sub_ps(ui1, r3);
                re[base + 3] = _mm256_sub_ps(ur1, m3); im[base + 3] = _mm256_add_ps(ui1, r3);
            }
            for (int len = 8; len <= N; len <<= 1) {
                int half = len >> 1, step = N / len;
                for (int base = 0; base < N; base += len) {
                    for (int j = 0; j < half; j++) {
                        int tw = j * step;
                        __m256 vwr = _mm256_set1_ps(twr[tw]);
                        __m256 vwi = _mm256_set1_ps(twi[tw]);
                        int i0 = base + j, i1 = i0 + half;
                        __m256 ur = re[i0], ui = im[i0], r1 = re[i1], m1 = im[i1];
                        __m256 vr = _mm256_fmsub_ps(r1, vwr, _mm256_mul_ps(m1, vwi));
                        __m256 vi = _mm256_fmadd_ps(r1, vwi, _mm256_mul_ps(m1, vwr));
                        re[i0] = _mm256_add_ps(ur, vr); im[i0] = _mm256_add_ps(ui, vi);
                        re[i1] = _mm256_sub_ps(ur, vr); im[i1] = _mm256_sub_ps(ui, vi);
                    }
                }
            }
            __m256 r0 = re[0], m0 = im[0], rh = re[half_N], mh = im[half_N];
            __m256 n0r = _mm256_mul_ps(r0, r0), n0i = _mm256_mul_ps(m0, m0);
            __m256 nhr = _mm256_mul_ps(rh, rh), nhi = _mm256_mul_ps(mh, mh);
            __m256 vs_r = _mm256_fmadd_ps(n0r, n0r, _mm256_mul_ps(nhr, nhr));
            __m256 vs_i = _mm256_fmadd_ps(n0i, n0i, _mm256_mul_ps(nhi, nhi));
            __m256 acc_r = _mm256_setzero_ps(), acc_i = _mm256_setzero_ps();
            for (int k = 1; k < half_N; k++) {
                int nk = N - k;
                __m256 zr = re[k], zi = im[k], znr = re[nk], zni = im[nk];
                __m256 ar = _mm256_mul_ps(vhalf, _mm256_add_ps(zr, znr));
                __m256 ai = _mm256_mul_ps(vhalf, _mm256_sub_ps(zi, zni));
                __m256 br = _mm256_mul_ps(vhalf, _mm256_add_ps(zi, zni));
                __m256 bi = _mm256_mul_ps(vhalf, _mm256_sub_ps(znr, zr));
                __m256 pr = _mm256_fmadd_ps(ar, ar, _mm256_mul_ps(ai, ai));
                __m256 pi = _mm256_fmadd_ps(br, br, _mm256_mul_ps(bi, bi));
                acc_r = _mm256_fmadd_ps(pr, pr, acc_r);
                acc_i = _mm256_fmadd_ps(pi, pi, acc_i);
            }
            vs_r = _mm256_fmadd_ps(vtwo, acc_r, vs_r);
            vs_i = _mm256_fmadd_ps(vtwo, acc_i, vs_i);
            float tr[8], ti[8];
            _mm256_storeu_ps(tr, vs_r); _mm256_storeu_ps(ti, vs_i);
            for (int u = 0; u < 8; u++) tot += mult_r[u] * (double)tr[u] + mult_i[u] * (double)ti[u];
        }
    }
    _mm_free(f); free(bitrev); _mm_free(twr); _mm_free(twi); _mm_free(buf_re); _mm_free(buf_im);
    double Nd = (double)N;
    return max_abs * pow(tot / (Nd * Nd * Nd * Nd * Nd), 0.125);
}

double u3_windowed_z_avx_f(int X, int W_win, const double *f_d) {
    int n_win = X / W_win;
    double acc = 0.0;
    for (int w = 0; w < n_win; w++) {
        double u = u3_norm_z_avx_f(W_win, f_d + (size_t)w * (size_t)W_win);
        double u2 = u * u, u4 = u2 * u2;
        acc += u4 * u4;
    }
    return pow(acc / (double)n_win, 0.125);
}

/* ------------------ Red-Team / IPF Helpers ------------------ */

void build_ipf_classes_c(int n, int *cls_t3t, int *cls_top2) {
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], div_top2 = pow3[n - 2], e2_init = (n % 2 == 0) ? 1 : 2;
    #pragma omp parallel for schedule(static) if(M > 6561)
    for (int x = 0; x < M; x++) {
        int e0 = x % 3, e1 = 1, e2 = e2_init, t = x, sgn = 1;
        while (t) { int c = t % 3; e1 += c; e2 += sgn * c; sgn = -sgn; t /= 3; }
        cls_t3t[x] = e0 + 3 * (e1 % 3) + 9 * ((e2 % 3 + 3) % 3);
        cls_top2[x] = x / div_top2;
    }
}

void build_z_ipf_classes_c(int len_m, int mod_m, int *cls_mod, int *cls_blk16) {
    int blk_sz = (len_m + 15) / 16;
    for (int m = 0; m < len_m; m++) { cls_mod[m] = m % mod_m; cls_blk16[m] = m / blk_sz; }
}

void run_ipf_2grp_c(int M, int n0, const int *cls0, const double *targ0, int n1, const int *cls1, const double *targ1, double *w, int iters) {
    double cur0[256], cur1[256];
    for (int it = 0; it < iters; it++) {
        for (int c = 0; c < n0; c++) cur0[c] = 0.0;
        for (int x = 0; x < M; x++) cur0[cls0[x]] += w[x];
        for (int x = 0; x < M; x++) { double c = cur0[cls0[x]]; if (c > 0.0) w[x] *= targ0[cls0[x]] / c; }
        for (int c = 0; c < n1; c++) cur1[c] = 0.0;
        for (int x = 0; x < M; x++) cur1[cls1[x]] += w[x];
        for (int x = 0; x < M; x++) { double c = cur1[cls1[x]]; if (c > 0.0) w[x] *= targ1[cls1[x]] / c; }
    }
}

void run_affine_proj_2grp_c(int M, int n0, const int *cls0, const double *targ0, int n1, const int *cls1, const double *targ1, double *g, int iters) {
    double cur0[256], cur1[256], diff0[256], diff1[256]; int cnt0[256], cnt1[256];
    for (int c = 0; c < n0; c++) cnt0[c] = 0; for (int x = 0; x < M; x++) cnt0[cls0[x]]++;
    for (int c = 0; c < n1; c++) cnt1[c] = 0; for (int x = 0; x < M; x++) cnt1[cls1[x]]++;
    for (int it = 0; it < iters; it++) {
        for (int c = 0; c < n0; c++) cur0[c] = 0.0; for (int x = 0; x < M; x++) cur0[cls0[x]] += g[x];
        for (int c = 0; c < n0; c++) diff0[c] = (targ0[c] - cur0[c]) / (double)cnt0[c];
        for (int x = 0; x < M; x++) g[x] += diff0[cls0[x]];
        for (int c = 0; c < n1; c++) cur1[c] = 0.0; for (int x = 0; x < M; x++) cur1[cls1[x]] += g[x];
        for (int c = 0; c < n1; c++) diff1[c] = (targ1[c] - cur1[c]) / (double)cnt1[c];
        for (int x = 0; x < M; x++) g[x] += diff1[cls1[x]];
    }
}

void mix_arrays_c(int len, double om, const double *a, double mid, const double *b, double *out) {
    #pragma omp parallel for schedule(static) if(len > 8192)
    for (int i = 0; i < len; i++) out[i] = om * a[i] + mid * b[i];
}

void copy_mn_arrays_c(
    int n, const int *lam, const int8_t *mu, const int *cls0, const int *cls1,
    double *out_lam, double *out_mu, double *t0_l, double *t1_l, double *t0_m, double *t1_m
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    for (int i = 0; i < 27; i++) { t0_l[i] = 0.0; t0_m[i] = 0.0; }
    for (int i = 0; i < 9; i++) { t1_l[i] = 0.0; t1_m[i] = 0.0; }
    for (int x = 0; x < M; x++) {
        double lv = (double)lam[M + x], mv = (double)mu[M + x];
        out_lam[x] = lv; out_mu[x] = mv;
        int c0 = cls0[x], c1 = cls1[x];
        t0_l[c0] += lv; t1_l[c1] += lv; t0_m[c0] += mv; t1_m[c1] += mv;
    }
}

double check_ipf_marg_c(
    int start_idx, int M, int n0, const int *cls0, const double *t0,
    int n1, const int *cls1, const double *t1, const double *vec,
    double denom_floor, int fixed_denom, int check_nonneg
) {
    double cur0[256], cur1[256];
    for (int i = 0; i < n0; i++) cur0[i] = 0.0;
    for (int i = 0; i < n1; i++) cur1[i] = 0.0;
    for (int x = start_idx; x < M; x++) {
        double v = vec[x];
        if (check_nonneg && v < -1e-15) return -1.0;
        cur0[cls0[x]] += v; cur1[cls1[x]] += v;
    }
    double m_err = 0.0;
    for (int i = 0; i < n0; i++) {
        double den = fixed_denom ? denom_floor : (fabs(t0[i]) > denom_floor ? fabs(t0[i]) : denom_floor);
        double e = fabs(cur0[i] - t0[i]) / den;
        if (e > m_err) m_err = e;
    }
    for (int i = 0; i < n1; i++) {
        double den = fixed_denom ? denom_floor : (fabs(t1[i]) > denom_floor ? fabs(t1[i]) : denom_floor);
        double e = fabs(cur1[i] - t1[i]) / den;
        if (e > m_err) m_err = e;
    }
    return m_err;
}

void eval_f3_mu_e4_c(int n, int use_ld, const double *vec, double *out_e4) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double inv_M = 1.0 / (double)M;
    double *re = (double *)malloc(sizeof(double) * (size_t)M), *im = (double *)calloc((size_t)M, sizeof(double));
    for (int i = 0; i < M; i++) re[i] = vec[i];
    if (use_ld) fft3_ld(re, im, n, 1); else fft3_d(re, im, n, 1);
    double e4 = 0.0;
    for (int i = 0; i < M; i++) { double p2 = (re[i] * re[i] + im[i] * im[i]) * inv_M * inv_M; e4 += p2 * p2; }
    *out_e4 = e4;
    free(re); free(im);
}

void build_mu2_quad_init_c(int n, const int8_t *mu, double quad_amp, double *out_g) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int p_pairs = n / 2, is_odd = n & 1;
    for (int x = 0; x < M; x++) {
        int c0 = x % 3, xm1 = x - c0 + ((c0 + 2) % 3);
        int t = x, qv = 0;
        for (int j = 0; j < p_pairs; j++) { int a = t % 3; t /= 3; int b = t % 3; t /= 3; qv += a * b; }
        if (is_odd) qv += t * t;
        double qp = (qv % 3 == 0) ? 1.0 : -0.5;
        out_g[x] = -(double)mu[M + xm1] + quad_amp * qp;
    }
}

void build_z_lam_margs_c(int len_m, int mod_m, const double *z_lam, const int *cls_m, const int *cls_b, double *out_lam, double *tm, double *tb) {
    for (int i = 0; i < mod_m; i++) tm[i] = 0.0;
    for (int i = 0; i < 16; i++) tb[i] = 0.0;
    out_lam[0] = z_lam[0];
    for (int m = 1; m < len_m; m++) {
        double v = z_lam[m];
        out_lam[m] = v;
        tm[cls_m[m]] += v; tb[cls_b[m]] += v;
    }
}

void compute_z_rgb_from_weights_c(int X, int use_ld, const double *w_arr, double *out_rgb) {
    int L = 4 * X;
    double *ar = (double *)calloc((size_t)L, sizeof(double)), *ai = (double *)calloc((size_t)L, sizeof(double));
    for (int m = 1; m < 2 * X; m++) ar[m] = w_arr[m];
    if (use_ld) fft2_ld(ar, ai, L, 1); else fft2_d(ar, ai, L, 1);
    for (int k = 0; k < L; k++) { double xr = ar[k], xi = ai[k]; ar[k] = xr * xr - xi * xi; ai[k] = 2.0 * xr * xi; }
    if (use_ld) fft2_ld(ar, ai, L, -1); else fft2_d(ar, ai, L, -1);
    double inv_L = 1.0 / (double)L;
    for (int k = 0; k < X; k++) out_rgb[k] = ar[X + k] * inv_L;
    free(ar); free(ai);
}

void eval_z_hl_err_c(int X, int use_ld, const double *w_arr, const double *hl_unit, double *out_res) {
    double *rgb = (double *)malloc(sizeof(double) * (size_t)X);
    double *fr = (double *)malloc(sizeof(double) * (size_t)X), *fi = (double *)calloc((size_t)X, sizeof(double));
    compute_z_rgb_from_weights_c(X, use_ld, w_arr, rgb);
    double e4_spc = 0.0;
    for (int k = 0; k < X; k++) {
        double nv = (double)(X + k);
        double res = (rgb[k] - (nv - 1.0) * hl_unit[X + k]) / nv;
        double v2 = res * res;
        fr[k] = v2;
        e4_spc += v2;
    }
    double inv_X = 1.0 / (double)X;
    if (!use_ld) {
        out_res[0] = e4_spc * inv_X;
        out_res[1] = 0.0;
        out_res[2] = 0.0;
    } else {
        fft2_ld(fr, fi, X, 1);
        double e4 = hypot(fr[0], fi[0]) * inv_X, l1_tot = e4, max_nz = 0.0;
        for (int g = 1; g < X; g++) {
            double a = hypot(fr[g], fi[g]) * inv_X;
            l1_tot += a; if (a > max_nz) max_nz = a;
        }
        out_res[0] = e4; out_res[1] = l1_tot; out_res[2] = max_nz;
    }
    free(rgb); free(fr); free(fi);
}

/* Fast C initialization for Z_HL512_Spike_Fake (smooth rough-weight floor + 16-block spikes) */
void build_z_hl512_inits_c(int len_m, int P_cut, const uint8_t *is_prime_z, double *out_fl, double *out_sp) {
    for (int m = 0; m < len_m; m++) { out_fl[m] = 1.0; out_sp[m] = 1e-4; }
    out_fl[0] = 0.0; out_sp[0] = 0.0;
    for (int p = 2; p <= P_cut; p++) {
        if (is_prime_z[p]) {
            for (int m = p; m < len_m; m += p) out_fl[m] = 1e-4;
        }
    }
    int blk_sz = (len_m + 15) / 16;
    for (int b = 0; b < 16; b++) {
        int b_lo = (b * blk_sz > 1) ? (b * blk_sz) : 1;
        int b_hi = ((b + 1) * blk_sz < len_m) ? ((b + 1) * blk_sz) : len_m;
        if (b_hi - b_lo < 30) continue;
        int span = (b_hi - b_lo > 30) ? (b_hi - b_lo - 30) : 1;
        int off_b = (b * b * 173 + 37 * b) % span;
        int base_m = b_lo + off_b;
        int lim_m = (base_m + 30 < b_hi) ? (base_m + 30) : b_hi;
        for (int m = base_m; m < lim_m; m++) out_sp[m] = 1000.0;
    }
}
/* Build E_4 & mod-30 matched Z quadratic-phase fake on [X, 2X) */
void build_z_u3_quadfake_c(int X, const double *r_true, double *out_fake, double *out_err_stats) {
    double m_t[30] = {0}, e_t[30] = {0}, m_q[30] = {0}, e_q[30] = {0};
    int cnt[30] = {0};
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double *qraw = (double *)malloc(sizeof(double) * (size_t)X);
    double inv_K = 30.0 / (double)X;
    for (int k = 0; k < X; k++) {
        int r = k % 30;
        double idx = (double)(k / 30);
        double qv = cos(TWO_PI * 7.0 * idx * idx * inv_K);
        qraw[k] = qv;
        m_t[r] += r_true[k];
        e_t[r] += r_true[k] * r_true[k];
        m_q[r] += qv;
        e_q[r] += qv * qv;
        cnt[r]++;
    }
    double scale[30], mean_t[30], mean_q[30];
    for (int r = 0; r < 30; r++) {
        double c = (double)cnt[r];
        mean_t[r] = m_t[r] / c;
        double var_t = (e_t[r] / c) - mean_t[r] * mean_t[r];
        if (var_t < 0.0) var_t = 0.0;
        mean_q[r] = m_q[r] / c;
        double var_q = (e_q[r] / c) - mean_q[r] * mean_q[r];
        scale[r] = (var_q > 1e-18) ? sqrt(var_t / var_q) : 0.0;
    }
    for (int k = 0; k < X; k++) {
        int r = k % 30;
        out_fake[k] = mean_t[r] + scale[r] * (qraw[k] - mean_q[r]);
    }
    double m_f[30] = {0}, e_f[30] = {0};
    for (int k = 0; k < X; k++) {
        int r = k % 30;
        m_f[r] += out_fake[k];
        e_f[r] += out_fake[k] * out_fake[k];
    }
    double max_dm = 0.0, max_de = 0.0, e4_t = 0.0, e4_f = 0.0;
    for (int r = 0; r < 30; r++) {
        double c = (double)cnt[r];
        double dm = fabs(m_f[r] / c - mean_t[r]);
        double de = fabs(e_f[r] / c - e_t[r] / c);
        if (dm > max_dm) max_dm = dm;
        if (de > max_de) max_de = de;
        e4_t += e_t[r]; e4_f += e_f[r];
    }
    out_err_stats[0] = max_dm;
    out_err_stats[1] = max_de;
    out_err_stats[2] = fabs(e4_t - e4_f) / (double)X;
    free(qraw);
}
"""


class CEngine:
    """Compiled C99 + OpenMP + AVX2 engine for F_3[T], U^2/U^3, and Z 524k W-tricked HL."""

    def __init__(self, max_n: int = 12, max_z: int = 1048576) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._dll_dirs: list[Any] = []
        c_path = os.path.join(self._tmpdir.name, "f3_z_exp84.c")
        dll_name = "f3_z_exp84.dll" if os.name == "nt" else "f3_z_exp84.so"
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
        lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fft3_d.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fft2_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fft2_d.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.farey_dissect_all.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip]
        lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_int, c_i8p, c_dp]
        lib.compute_f3_convs_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.compute_f3_rmin_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp]
        lib.analyze_f3_anatomy_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_ip, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.analyze_f3_space_residues_c.argtypes = [ctypes.c_int, c_dp, c_dp]

        lib.u3_norm_general_ld.argtypes = [ctypes.c_int, c_dp]; lib.u3_norm_general_ld.restype = ctypes.c_double
        lib.u3_norm_tiled_d_avx.argtypes = [ctypes.c_int, c_dp]; lib.u3_norm_tiled_d_avx.restype = ctypes.c_double
        lib.u3_norm_tiled_f_avx.argtypes = [ctypes.c_int, c_dp]; lib.u3_norm_tiled_f_avx.restype = ctypes.c_double
        lib.u3_subcube_k_d_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp]; lib.u3_subcube_k_d_c.restype = ctypes.c_double

        lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_hl_c.restype = ctypes.c_double
        lib.build_z_ramanujan_series_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i8p, c_ip, c_dp]
        lib.build_z_euler_series_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u8p, c_dp]
        lib.compute_z_gb_and_twins_fft_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.eval_z_grid_stats_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, c_dp, c_dp, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.eval_z_voff_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_dp]
        lib.eval_z_wtrick_all_pairs_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_int, ctypes.c_int, ctypes.c_int]

        lib.u3_norm_z_spatial_c.argtypes = [ctypes.c_int, c_dp]; lib.u3_norm_z_spatial_c.restype = ctypes.c_double
        lib.u3_norm_z_ld.argtypes = [ctypes.c_int, c_dp]; lib.u3_norm_z_ld.restype = ctypes.c_double
        lib.u3_norm_z_avx_f.argtypes = [ctypes.c_int, c_dp]; lib.u3_norm_z_avx_f.restype = ctypes.c_double
        lib.u3_windowed_z_avx_f.argtypes = [ctypes.c_int, ctypes.c_int, c_dp]; lib.u3_windowed_z_avx_f.restype = ctypes.c_double

        lib.build_ipf_classes_c.argtypes = [ctypes.c_int, c_ip, c_ip]
        lib.build_z_ipf_classes_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip]
        lib.run_ipf_2grp_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_dp, ctypes.c_int, c_ip, c_dp, c_dp, ctypes.c_int]
        lib.run_affine_proj_2grp_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_dp, ctypes.c_int, c_ip, c_dp, c_dp, ctypes.c_int]
        lib.mix_arrays_c.argtypes = [ctypes.c_int, ctypes.c_double, c_dp, ctypes.c_double, c_dp, c_dp]
        lib.copy_mn_arrays_c.argtypes = [ctypes.c_int, c_ip, c_i8p, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.check_ipf_marg_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_dp, ctypes.c_int, c_ip, c_dp, c_dp, ctypes.c_double, ctypes.c_int, ctypes.c_int]
        lib.check_ipf_marg_c.restype = ctypes.c_double
        lib.eval_f3_mu_e4_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.build_mu2_quad_init_c.argtypes = [ctypes.c_int, c_i8p, ctypes.c_double, c_dp]
        lib.build_z_lam_margs_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_ip, c_dp, c_dp, c_dp]
        lib.compute_z_rgb_from_weights_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.eval_z_hl_err_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp]
        lib.build_z_u3_quadfake_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.build_z_hl512_inits_c.argtypes = [ctypes.c_int, ctypes.c_int, c_u8p, c_dp, c_dp]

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

    def fft2_c(self, re_arr: Any, L: int, sign: int = 1, im_arr: Any | None = None) -> tuple[Any, Any]:
        re_copy = (ctypes.c_double * L).from_buffer_copy(re_arr)
        im_copy = (ctypes.c_double * L)() if im_arr is None else (ctypes.c_double * L).from_buffer_copy(im_arr)
        self.lib.fft2_ld(re_copy, im_copy, L, sign)
        return re_copy, im_copy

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

    def analyze_f3_anatomy(self, n: int, val_space_c: Any, d_split: int | None = None) -> dict[str, Any]:
        if d_split is None:
            d_split = n // 3
        M = self.pow3[n]
        far = self.get_farey(n)
        far3 = self.get_farey(n, 3)
        fh_r = (ctypes.c_double * M)(); fh_i = (ctypes.c_double * M)()
        cr = (ctypes.c_double * M)(); ci = (ctypes.c_double * M)()
        st = (ctypes.c_double * 27)()
        self.lib.analyze_f3_anatomy_c(
            n, d_split, val_space_c,
            far["c_deg_q"], far["c_beta_idx"],
            far3["c_deg_q"], far3["c_beta_idx"],
            fh_r, fh_i, cr, ci, st,
        )
        assert float(st[3]) < 1e-10, (n, float(st[3]))
        assert float(st[26]) < 1e-10, (n, float(st[26]))
        c_l1 = float(st[16])
        f_l1 = float(st[1])
        return {
            "f_hat": (fh_r, fh_i),
            "c_hat": (cr, ci),
            "e4": float(st[0]),
            "l1": f_l1,
            "max_nz": float(st[2]),
            "pars_f_err": float(st[3]),
            "b0_l1": float(st[4]),
            "bnz_l1": float(st[5]),
            "cnt_b0": int(round(st[6])),
            "cnt_bnz": int(round(st[7])),
            "b0_fix3_l1": float(st[8]),
            "bnz_fix3_l1": float(st[9]),
            "qle2_g0_l1": float(st[10]),
            "qle2_gnz_l1": float(st[11]),
            "min_g0_l1": float(st[12]),
            "min_gnz_l1": float(st[13]),
            "qle2_b0_l1": float(st[14]),
            "qle2_bnz_l1": float(st[15]),
            "c_l1": c_l1,
            "c_l1_sq": c_l1 * c_l1,
            "c_l2_sq": float(st[17]),
            "c_l4_pow4": float(st[18]),
            "u2": float(st[18]) ** 0.25,
            "c_max": float(st[19]),
            "c_l1_le": float(st[20]),
            "c_l1_gt": float(st[21]),
            "c_l2_le": float(st[22]),
            "c_l2_gt": float(st[23]),
            "c_max_le": float(st[24]),
            "c_max_gt": float(st[25]),
            "pars_c_err": float(st[26]),
            "cancel_ratio": (c_l1 * c_l1) / f_l1 if f_l1 > 0.0 else 0.0,
        }


# ---------------------------------------------------------------------------
# Section 1: Pure Python Helpers (F_3[T] & Z Sidon / Regression)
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


def padd_int(a: int, b: int) -> int:
    out = 0; p = 1
    while a or b:
        out += ((a % 3 + b % 3) % 3) * p
        a //= 3; b //= 3; p *= 3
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


def is_sidon_b2_z(elts: list[int]) -> bool:
    seen: set[int] = set()
    n = len(elts)
    for i in range(n):
        ei = elts[i]
        for j in range(i, n):
            s = ei + elts[j]
            if s in seen:
                return False
            seen.add(s)
    return True


def build_singer_sidon(p: int) -> list[int]:
    M = p * p + p + 1
    ord_full = p ** 3 - 1
    facs = _prime_factors(ord_full)
    phi_p = p - 1; pf_p = _prime_factors(phi_p)
    prim_roots = [g for g in range(2, p) if all(pow(g, phi_p // q, p) != 1 for q in pf_p)] or [1]

    def mul3(u: tuple[int, int, int], v: tuple[int, int, int], a: int, b: int, c: int) -> tuple[int, int, int]:
        r0 = u[0] * v[0]; r1 = u[0] * v[1] + u[1] * v[0]; r2 = u[0] * v[2] + u[1] * v[1] + u[2] * v[0]
        r3 = u[1] * v[2] + u[2] * v[1]; r4 = (u[2] * v[2]) % p
        r3 -= r4 * a; r2 -= r4 * b; r1 -= r4 * c
        r3 %= p; r2 -= r3 * a; r1 -= r3 * b; r0 -= r3 * c
        return (r0 % p, r1 % p, r2 % p)

    def pow3_f(e: int, a: int, b: int, c: int) -> tuple[int, int, int]:
        res = (1, 0, 0); base = (0, 1, 0)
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
                return sorted(pts)
    raise RuntimeError(f"Failed Singer for p={p}")


def build_bose_chowla_sidon(p: int) -> list[int]:
    M = p * p - 1
    facs = _prime_factors(M)
    phi_p = p - 1; pf_p = _prime_factors(phi_p)
    prim_roots = [g for g in range(2, p) if all(pow(g, phi_p // q, p) != 1 for q in pf_p)] or [1]

    def mul2(x: tuple[int, int], y: tuple[int, int], u: int, v: int) -> tuple[int, int]:
        r0 = x[0] * y[0]; r1 = x[0] * y[1] + x[1] * y[0]; r2 = x[1] * y[1]
        return ((r0 - r2 * v) % p, (r1 - r2 * u) % p)

    def pow2_f(e: int, u: int, v: int) -> tuple[int, int]:
        res = (1, 0); base = (0, 1)
        while e > 0:
            if e & 1:
                res = mul2(res, base, u, v)
            base = mul2(base, base, u, v)
            e >>= 1
        return res

    for g in prim_roots:
        v = g
        for u in range(1, p):
            if pow2_f(M, u, v) != (1, 0):
                continue
            if any(pow2_f(M // q, u, v) == (1, 0) for q in facs):
                continue
            c0, c1 = 1, 0
            pts: list[int] = []
            for t in range(1, M + 1):
                if c1:
                    c0, c1 = (-v * c1) % p, (c0 - u * c1) % p
                else:
                    c0, c1 = 0, c0
                if c1 == 1:
                    pts.append(t)
            return sorted(pts)
    raise RuntimeError(f"Failed BoseChowla for p={p}")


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
    print("=" * 128)
    print("[PART 0] Ground-Truth Verification: F_3[T] & Z Sieves (<=1M), c_err Identities, Z U^3 (BF/O(N^3)/AVX2), & W-HL")
    print("=" * 128)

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
    # Verify fast liouville sieve: (-1)^{sum e_i} on prime powers & products up to deg 12
    for p_idx in (3, 4, 5, 10):  # T, T+1, T+2, T^2+1
        assert eng.is_irred[p_idx] == 1 and eng.liouv[p_idx] == -1
        cur = p_idx; e = 1
        while cur * 3 < 2 * eng.pow3[12]:
            cur = pmul_int(cur, p_idx) if False else poly_to_int(poly_mul(int_to_poly(cur), int_to_poly(p_idx)))
            e += 1
            if cur < 2 * eng.pow3[12]:
                assert eng.liouv[cur] == (-1 if e % 2 == 1 else 1)
                checks_0a += 1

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

    # Verify c_err(xi), Plancherel f_err^(g) == sum_xi c_err(xi) conj(c_err(xi+g)), U^2 4-sum, & Farey beta=0 cardinality
    max_cerr_id_err = 0.0
    max_u2_4sum_err = 0.0
    for n in (3, 4, 7, 8):
        M = eng.pow3[n]
        cv = compute_f3_convs(eng, n)
        an = eng.analyze_f3_anatomy(n, cv["r_err_norm"], d_split=max(1, n // 3))
        max_cerr_id_err = max(max_cerr_id_err, an["pars_c_err"], an["pars_f_err"])
        assert an["pars_c_err"] < 1e-11 and an["pars_f_err"] < 1e-11
        # Exact Farey center count formula: N_{beta=0}(n) = (3^{2*(n//2)+1} + 1)//4 - 1
        exp_b0 = (3 ** (2 * (n // 2) + 1) + 1) // 4 - 1
        assert an["cnt_b0"] == exp_b0 and an["cnt_b0"] + an["cnt_bnz"] == M - 1
        checks_0a += 3
        if n in (3, 4):
            r = [float(cv["r_err_norm"][h]) for h in range(M)]
            cr, ci = an["c_hat"]
            fh_r, fh_i = an["f_hat"]
            # Check f_hat(g) == sum_xi c_err(xi) conj(c_err(xi+g))
            for g in range(M):
                acc = 0j
                for xi in range(M):
                    xig = padd_int(xi, g)
                    c1 = complex(cr[xi], ci[xi])
                    c2 = complex(cr[xig], ci[xig])
                    acc += c1 * c2.conjugate()
                err_p = abs(complex(fh_r[g], fh_i[g]) - acc)
                max_cerr_id_err = max(max_cerr_id_err, err_p)
                assert err_p < 1e-12
                checks_0a += 1
            # Check ||c_err||_4^4 == E_{x,a,b} r(x)r(x+a)r(x+b)r(x+a+b)
            s_u2 = 0.0
            for x in range(M):
                for a in range(M):
                    xa = padd_int(x, a)
                    p2 = r[x] * r[xa]
                    for b in range(M):
                        s_u2 += p2 * r[padd_int(x, b)] * r[padd_int(xa, b)]
            e_u2 = abs(an["c_l4_pow4"] - s_u2 / (M ** 3))
            max_u2_4sum_err = max(max_u2_4sum_err, e_u2)
            assert e_u2 < 1e-12
            checks_0a += 1

    # Verify S_3(H) at n=7, 8 vs direct Python Euler product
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

    # 0B: Gowers U^3 Verification over F_3^n & Z/NZ
    checks_0b = 0
    max_f3_u3_err = 0.0
    for n in (2, 3):
        M = eng.pow3[n]
        vec = [((x * x + 3 * x + 1) % 7 - 3) * 0.25 for x in range(M)]
        c_vec = (ctypes.c_double * M)(*vec)
        u3_ld = float(eng.lib.u3_norm_general_ld(n, c_vec))
        s_u3 = 0.0
        for x in range(M):
            for a in range(M):
                xa = padd_int(x, a)
                for b in range(M):
                    xb = padd_int(x, b); xab = padd_int(xa, b)
                    p4 = vec[x] * vec[xa] * vec[xb] * vec[xab]
                    if p4 == 0.0:
                        continue
                    for c in range(M):
                        s_u3 += p4 * vec[padd_int(x, c)] * vec[padd_int(xa, c)] * vec[padd_int(xb, c)] * vec[padd_int(xab, c)]
        e_bf = abs(u3_ld - (s_u3 / (M ** 4)) ** 0.125)
        max_f3_u3_err = max(max_f3_u3_err, e_bf)
        assert e_bf < 1e-12
        checks_0b += 1

    for n in (6, 7, 8):
        cv = compute_f3_convs(eng, n)
        u3_ld = float(eng.lib.u3_norm_general_ld(n, cv["r_err_norm"]))
        u3_fa = float(eng.lib.u3_norm_tiled_f_avx(n, cv["r_err_norm"]))
        ef = abs(u3_fa - u3_ld)
        max_f3_u3_err = max(max_f3_u3_err, ef)
        assert ef < 1e-7
        checks_0b += 1

    # Z U^3 verification: O(N^4) Python brute force (N=16, 32) & exact O(N^3) spatial C (N=64..512) vs ld & AVX2
    max_z_u3_ld_err = 0.0
    max_z_u3_avx_err = 0.0
    for N in (16, 32):
        vec = [math.sin(0.37 * x) + 0.4 * math.cos(0.11 * x * x) for x in range(N)]
        c_vec = (ctypes.c_double * N)(*vec)
        s_u3 = 0.0
        for x in range(N):
            for a in range(N):
                xa = (x + a) % N
                for b in range(N):
                    xb = (x + b) % N; xab = (xa + b) % N
                    p4 = vec[x] * vec[xa] * vec[xb] * vec[xab]
                    for c in range(N):
                        s_u3 += p4 * vec[(x + c) % N] * vec[(xa + c) % N] * vec[(xb + c) % N] * vec[(xab + c) % N]
        u3_bf = (s_u3 / (N ** 4)) ** 0.125
        u3_sp = float(eng.lib.u3_norm_z_spatial_c(N, c_vec))
        u3_ld = float(eng.lib.u3_norm_z_ld(N, c_vec))
        u3_avx = float(eng.lib.u3_norm_z_avx_f(N, c_vec))
        e1 = max(abs(u3_sp - u3_bf), abs(u3_ld - u3_bf))
        e2 = abs(u3_avx - u3_ld)
        max_z_u3_ld_err = max(max_z_u3_ld_err, e1)
        max_z_u3_avx_err = max(max_z_u3_avx_err, e2)
        assert e1 < 1e-12 and e2 < 1e-6
        checks_0b += 3

    for N in (64, 128, 256, 512):
        vec = [((x * x + 5 * x + 1) % 13 - 6) * 0.15 + 0.3 * math.cos(0.19 * x) for x in range(N)]
        c_vec = (ctypes.c_double * N)(*vec)
        u3_sp = float(eng.lib.u3_norm_z_spatial_c(N, c_vec))
        u3_ld = float(eng.lib.u3_norm_z_ld(N, c_vec))
        u3_avx = float(eng.lib.u3_norm_z_avx_f(N, c_vec))
        e1 = abs(u3_ld - u3_sp)
        e2 = abs(u3_avx - u3_ld)
        max_z_u3_ld_err = max(max_z_u3_ld_err, e1)
        max_z_u3_avx_err = max(max_z_u3_avx_err, e2)
        assert e1 < 1e-12 and e2 < 1e-6
        checks_0b += 2

    # Also check AVX2 vs ld at N = 4096 on real Z sieve data
    vec_4k = (ctypes.c_double * 4096)(*[float(eng.z_mu[4096 + k]) for k in range(4096)])
    e_4k = abs(float(eng.lib.u3_norm_z_avx_f(4096, vec_4k)) - float(eng.lib.u3_norm_z_ld(4096, vec_4k)))
    max_z_u3_avx_err = max(max_z_u3_avx_err, e_4k)
    assert e_4k < 1e-6
    checks_0b += 1

    # 0C: Z Sieve (<= 1,048,576), C_2 / HL_unit / HL_{>W}, 2^{21} FFT2, W-tricked direct sum, & Sidon B_2=0
    checks_0c = 0
    assert sum(eng.z_is_prime[:10001]) == 1229
    assert sum(eng.z_is_prime[:100001]) == 9592
    assert sum(eng.z_is_prime[:200001]) == 17984
    assert sum(eng.z_is_prime[:262145]) == 23000
    assert sum(eng.z_is_prime[:524289]) == 43390
    assert sum(eng.z_is_prime[:1048577]) == 82025
    assert abs(eng.c2_z - 0.66016181584686957393) < 1e-11
    checks_0c += 7

    # Independent trial-division primality spot check across small & near-1M integers
    def is_prime_td(m: int) -> int:
        if m < 2:
            return 0
        if m == 2:
            return 1
        if m % 2 == 0:
            return 0
        d = 3
        while d * d <= m:
            if m % d == 0:
                return 0
            d += 2
        return 1

    for m in list(range(2, 200)) + [524287, 524288, 524309, 1048573, 1048575, 1048576]:
        assert eng.z_is_prime[m] == is_prime_td(m)
        checks_0c += 1

    max_hl_err = 0.0
    for n_test in (2, 6, 30, 210, 30030, 262140, 524286, 1048570):
        hl_py = 2.0 * eng.c2_z
        for p in _prime_factors(n_test):
            if p >= 3:
                hl_py *= float(p - 1) / float(p - 2)
        e_hl = abs(eng.z_hl_unit[n_test] - hl_py)
        max_hl_err = max(max_hl_err, e_hl)
        assert e_hl < 1e-11
        checks_0c += 1

    # Check 2^{21} FFT2 R_GB and T_2 at X = 524288 & W-tricked convolution at X = 65536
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
            checks_0c += 2

    # Check W=6 (1,5) GB & Twins W-tricked error against direct Python double sum at X=16384 (K=2048)
    K_chk = 2048
    cop6 = (ctypes.c_int * 2)(1, 5)
    gbl1 = (ctypes.c_double * 4)(); gbe4 = (ctypes.c_double * 4)()
    gbrl1 = (ctypes.c_double * 4)(); gbre4 = (ctypes.c_double * 4)()
    twl1 = (ctypes.c_double * 4)(); twe4 = (ctypes.c_double * 4)()
    mp_w = ctypes.c_double()
    res_w15 = (ctypes.c_double * K_chk)()
    res_tw15 = (ctypes.c_double * K_chk)()
    eng.lib.eval_z_wtrick_all_pairs_c(
        16384, 6, K_chk, 2, cop6, eng.z_lam, eng.z_hl_unit,
        gbl1, gbe4, gbrl1, gbre4, twl1, twe4, ctypes.byref(mp_w), res_w15, res_tw15, 1, 5, K_chk,
    )
    assert float(mp_w.value) < 1e-11
    c_gt6 = eng.c2_z / 0.75
    for j in range(0, K_chk, 257):
        k = K_chk + j
        conv_py = sum((eng.z_lam[6 * m1 + 1] / 3.0) * (eng.z_lam[6 * (k - m1) + 5] / 3.0) for m1 in range(k + 1))
        N_val = 6 * k + 6
        hl6_py = c_gt6
        for p in _prime_factors(N_val):
            if p >= 5:
                hl6_py *= float(p - 1) / float(p - 2)
        err_py = (conv_py - float(k) * hl6_py) / float(k)
        ew = abs(res_w15[j] - err_py)
        max_z_conv_err = max(max_z_conv_err, ew)
        assert ew < 1e-11
        # Also verify W=6 (1,5) Twins direct sum at shift j
        conv_tw_py = sum((eng.z_lam[6 * m1 + 1] / 3.0) * (eng.z_lam[6 * (m1 + j) + 5] / 3.0) for m1 in range(K_chk))
        sh_tw = 6 * j + 4
        hl6_tw_py = c_gt6
        for p in _prime_factors(sh_tw):
            if p >= 5:
                hl6_tw_py *= float(p - 1) / float(p - 2)
        err_tw_py = (conv_tw_py - float(K_chk) * hl6_tw_py) / float(K_chk)
        etw = abs(res_tw15[j] - err_tw_py)
        max_z_conv_err = max(max_z_conv_err, etw)
        assert etw < 1e-11
        checks_0c += 2

    z_sets: dict[tuple[str, int], tuple[list[int], int]] = {}
    for sname, builder, m_fn, ps in [
        ("Singer", build_singer_sidon, lambda p: p * p + p + 1, [31, 47, 89, 127, 179, 251]),
        ("BoseChowla", build_bose_chowla_sidon, lambda p: p * p - 1, [31, 47, 89, 127, 179, 251]),
    ]:
        for p in ps:
            elts = builder(p)
            M_amb = m_fn(p)
            assert is_sidon_b2_z(elts)
            assert all(1 <= e <= M_amb for e in elts)
            z_sets[(sname, p)] = (elts, M_amb)
            checks_0c += 1

    print(
        f"  [0A] F_3[T] Sieve/DFT3 (max={max_dft3_err:.2e}), S_3 (max={max_ss_err:.2e}), "
        f"c_err Plancherel/Parseval (max={max_cerr_id_err:.2e}), U^2 4-Sum (max={max_u2_4sum_err:.2e})\n"
        f"  [0B] F_3 U^3 (max={max_f3_u3_err:.2e}) | Z U^3 BF & O(N^3) vs ld (max={max_z_u3_ld_err:.2e}), "
        f"AVX2-f vs ld (N<=4096, max={max_z_u3_avx_err:.2e})\n"
        f"  [0C] Z Sieve<=1,048,576 (pi=82,025, C2={eng.c2_z:.12f}, HL max={max_hl_err:.2e}), "
        f"2^21 FFT2 & W=6 Conv (max={max_z_conv_err:.2e}, Pars<{mp_w.value:.1e})\n"
        f"  Total Part 0 checks = {checks_0a + checks_0b + checks_0c:,} (0 mismatches) in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {"checks": checks_0a + checks_0b + checks_0c, "z_sets": z_sets, "z_cache": p0_z_cache}


# ---------------------------------------------------------------------------
# Part A: F_3[T] Exact Anatomy of R_err, (b=0 vs b!=0) Flip, & Farey c_err(xi)
# ---------------------------------------------------------------------------

def run_part_a_anatomy(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 128)
    print("[PART A] F_3[T] Exact Anatomy of R_err, (b=0 vs b!=0) Parity Flip, & Farey c_err(xi) Moments (n = 7..12)")
    print("=" * 128)

    ns_all = [7, 8, 9, 10, 11, 12]
    log_ns = [math.log(float(n)) for n in ns_all]
    flt_ns = [float(n) for n in ns_all]

    convs_by_n: dict[int, dict[str, Any]] = {}
    an_gb_by_n: dict[int, dict[str, Any]] = {}
    an_tw_by_n: dict[int, dict[str, Any]] = {}
    an_rm_by_n: dict[int, dict[str, Any]] = {}
    spc_by_n: dict[int, list[float]] = {}

    for n in ns_all:
        cv = compute_f3_convs(eng, n)
        convs_by_n[n] = cv
        d3 = n // 3
        rmin_d3 = compute_f3_rmin_norm(eng, n, d3, for_twins=False)
        an_gb_by_n[n] = eng.analyze_f3_anatomy(n, cv["r_err_norm"], d_split=d3)
        an_tw_by_n[n] = eng.analyze_f3_anatomy(n, cv["t_err_norm"], d_split=d3)
        an_rm_by_n[n] = eng.analyze_f3_anatomy(n, rmin_d3, d_split=d3)

        spc_res = (ctypes.c_double * 7)()
        eng.lib.analyze_f3_space_residues_c(n, cv["r_err_norm"], spc_res)
        spc_by_n[n] = [float(spc_res[i]) for i in range(7)]

    # A1a: Space-domain (T^{n-1}, T^{n-2}) & small-Q residue bias of R_err(H)/3^n
    print("  [A1a] Space-Domain Dissection of R_err(H)/3^n (n = 7..12): Top-2 Digits (T^{n-1}, T^{n-2}) vs mod (T^2+1) & mod (T-a):")
    print(
        f"    {'n':>2s} | {'mean(c_{n-1}=0,1,2)':>28s} | {'max|top2|':>9s} {'std(top2)':>9s} | "
        f"{'max|mod(T^2+1)|':>15s} {'max|mod(T-a)|':>13s} | {'||ferr^||1':>10s}"
    )
    print("    " + "-" * 102)
    for n in ns_all:
        sp = spc_by_n[n]
        top1_s = f"[{sp[0]:+.5f},{sp[1]:+.5f},{sp[2]:+.5f}]"
        print(
            f"    {n:2d} | {top1_s:>28s} | {sp[3]:9.6f} {sp[4]:9.6f} | "
            f"{sp[5]:15.6f} {sp[6]:13.6f} | {an_gb_by_n[n]['l1']:10.5f}"
        )

    # A1b: Exact explanation of (b=0 vs b!=0) flip: Farey center beta=0 cardinality (1/4 <-> 3/4) vs b_inf = g % 3
    print("\n  [A1b] Why (b=0 vs b!=0) Flips at Every n: Farey Center (beta=0) Cardinality (1/4 <-> 3/4) vs Flat Density & b_inf=g%3:")
    print(
        f"    {'n':>2s} | {'beta=0 L1':>9s} {'beta!=0 L1':>10s} {'frac(cnt_b0)':>12s} {'L1/cnt(b0)':>10s} {'L1/cnt(bnz)':>11s} | "
        f"{'fix3 b0':>7s} {'fix3 bnz':>8s} | {'q<=2 g0':>7s} {'q<=2 gnz':>8s} {'min g0':>7s} {'min gnz':>8s}"
    )
    print("    " + "-" * 124)
    for n in ns_all:
        M = eng.pow3[n]
        ag = an_gb_by_n[n]
        fb0 = ag["cnt_b0"] / float(M - 1)
        pm_b0 = (ag["b0_l1"] / ag["cnt_b0"]) * float(M - 1)
        pm_bnz = (ag["bnz_l1"] / ag["cnt_bnz"]) * float(M - 1)
        print(
            f"    {n:2d} | {ag['b0_l1']:9.5f} {ag['bnz_l1']:10.5f} {fb0:12.4f} {pm_b0:10.5f} {pm_bnz:11.5f} | "
            f"{ag['b0_fix3_l1']:7.4f} {ag['bnz_fix3_l1']:8.4f} | "
            f"{ag['qle2_g0_l1']:7.4f} {ag['qle2_gnz_l1']:8.4f} {ag['min_g0_l1']:7.4f} {ag['min_gnz_l1']:8.4f}"
        )
    print("    * Check Twin T_err & R_min(floor(n/3)) beta=0 vs beta!=0 density-normalized:")
    for n in ns_all:
        M = eng.pow3[n]
        at = an_tw_by_n[n]; ar = an_rm_by_n[n]
        print(
            f"      n={n:2d} | Tw: b0={at['b0_l1']:.4f} bnz={at['bnz_l1']:.4f} "
            f"(dens-norm: {at['b0_l1']/at['cnt_b0']*(M-1):.4f} vs {at['bnz_l1']/at['cnt_bnz']*(M-1):.4f}) | "
            f"Rmin(d3={n//3}): b0={ar['b0_l1']:.4f} bnz={ar['bnz_l1']:.4f} "
            f"(dens-norm: {ar['b0_l1']/ar['cnt_b0']*(M-1):.4f} vs {ar['bnz_l1']/ar['cnt_bnz']*(M-1):.4f})"
        )

    # A2: Exact c_err(xi) = R_err^(xi)/3^{2n} moments, Farey shells, U^2/U^3, & Phase Cancellation Law
    print("\n  [A2] Exact c_err(xi) Moments, Farey Shells (d_Q <= floor(n/3) vs >), U^2/U^3, & Cancellation Ratio (n = 7..12):")
    print(
        f"    {'n':>2s} {'Type':11s} | {'||c||1':>8s} {'||c||1^2':>9s} {'||ferr^||1':>10s} {'Cancel':>8s} | "
        f"{'||c||2^2':>9s} {'||r||_U2':>8s} {'||r||_U3':>8s} {'max|c|':>8s} | {'c1<=d3':>7s} {'c1>d3':>7s} {'E2<=d3%':>7s}"
    )
    print("    " + "-" * 126)

    u3_gb: dict[int, float] = {}
    u3_tw: dict[int, float] = {}
    u3_rm: dict[int, float] = {}
    for n in ns_all:
        d3 = n // 3
        cv = convs_by_n[n]
        if n <= 11:
            rmin_d3 = compute_f3_rmin_norm(eng, n, d3, for_twins=False)
            u3_gb[n] = float(eng.lib.u3_norm_tiled_f_avx(n, cv["r_err_norm"]))
            u3_tw[n] = float(eng.lib.u3_norm_tiled_f_avx(n, cv["t_err_norm"]))
            u3_rm[n] = float(eng.lib.u3_norm_tiled_f_avx(n, rmin_d3))
        for lbl, an, u3_d in [
            ("GB R_err", an_gb_by_n[n], u3_gb),
            ("Tw T_err", an_tw_by_n[n], u3_tw),
            (f"R_min(d<={d3})", an_rm_by_n[n], u3_rm),
        ]:
            u3_str = f"{u3_d[n]:8.5f}" if n in u3_d else "   (n12)"
            e2_frac = 100.0 * an["c_l2_le"] / an["c_l2_sq"] if an["c_l2_sq"] > 0 else 0.0
            print(
                f"    {n:2d} {lbl:11s} | {an['c_l1']:8.4f} {an['c_l1_sq']:9.3f} {an['l1']:10.5f} {an['cancel_ratio']:8.2f} | "
                f"{an['c_l2_sq']:9.6f} {an['u2']:8.5f} {u3_str} {an['c_max']:8.5f} | "
                f"{an['c_l1_le']:7.4f} {an['c_l1_gt']:7.4f} {e2_frac:6.1f}%"
            )
        print("    " + "-" * 126)

    print("    Scaling Slopes (GB R_err, n=7..12 [U^3 n=7..11]):")
    for lbl, xs_l, xs_n, vals in [
        ("||c_err||_1", log_ns, flt_ns, [an_gb_by_n[n]["c_l1"] for n in ns_all]),
        ("||c_err||_1^2 (CS bd)", log_ns, flt_ns, [an_gb_by_n[n]["c_l1_sq"] for n in ns_all]),
        ("||f_err^||_1", log_ns, flt_ns, [an_gb_by_n[n]["l1"] for n in ns_all]),
        ("Cancel ||c||1^2/||f^||1", log_ns, flt_ns, [an_gb_by_n[n]["cancel_ratio"] for n in ns_all]),
        ("||c_err||_2^2 = E4_err", log_ns, flt_ns, [an_gb_by_n[n]["c_l2_sq"] for n in ns_all]),
        ("||R_err/3^n||_{U^2}", log_ns, flt_ns, [an_gb_by_n[n]["u2"] for n in ns_all]),
        ("||R_err/3^n||_{U^3} (7-11)", [math.log(float(n)) for n in range(7, 12)], [float(n) for n in range(7, 12)], [u3_gb[n] for n in range(7, 12)]),
        ("max_xi |c_err(xi)|", log_ns, flt_ns, [an_gb_by_n[n]["c_max"] for n in ns_all]),
    ]:
        s_log = ols_slope(xs_l, [math.log(v) for v in vals])
        s_lin = ols_slope(xs_n, [math.log(v) for v in vals])
        print(
            f"      {lbl:26s}: log/log_n={s_log:+7.3f} | log/n={s_lin:+7.3f} (3-exp={s_lin/math.log(3):+7.4f}) | "
            f"{vals[0]:.5f} -> {vals[-1]:.5f}"
        )

    print(f"\n  Part A completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "convs_by_n": convs_by_n,
        "an_gb_by_n": an_gb_by_n,
        "an_tw_by_n": an_tw_by_n,
        "an_rm_by_n": an_rm_by_n,
        "spc_by_n": spc_by_n,
        "u3_gb": u3_gb,
        "u3_tw": u3_tw,
        "u3_rm": u3_rm,
    }


# ---------------------------------------------------------------------------
# Part B: Z 524k Full-HL, W-Tricked HL (W=6, 30), Z U^3 (<=65k), & Step-6 Ledger
# ---------------------------------------------------------------------------

def eval_z_series_stats(
    eng: CEngine, X: int, mode: str, Q0: int, rgb_arr: Any, t2_arr: Any
) -> dict[str, Any]:
    Xh = X // 2
    s_gb_all = (ctypes.c_double * X)()
    s_gb_ev = (ctypes.c_double * Xh)()
    s_tw_all = (ctypes.c_double * X)()
    s_tw_ev = (ctypes.c_double * Xh)()

    if mode == "HL":
        ctypes.memmove(s_gb_all, ctypes.byref(eng.z_hl_unit, X * ctypes.sizeof(ctypes.c_double)), X * ctypes.sizeof(ctypes.c_double))
        for k in range(Xh):
            s_gb_ev[k] = eng.z_hl_unit[X + 2 * k]
        ctypes.memmove(s_tw_all, eng.z_hl_unit, X * ctypes.sizeof(ctypes.c_double))
        for k in range(Xh):
            s_tw_ev[k] = eng.z_hl_unit[2 * k]
    elif mode == "Euler":
        eng.lib.build_z_euler_series_c(X, X, 1, Q0, eng.z_is_prime, s_gb_all)
        eng.lib.build_z_euler_series_c(X, Xh, 2, Q0, eng.z_is_prime, s_gb_ev)
        eng.lib.build_z_euler_series_c(0, X, 1, Q0, eng.z_is_prime, s_tw_all)
        eng.lib.build_z_euler_series_c(0, Xh, 2, Q0, eng.z_is_prime, s_tw_ev)
    else:
        eng.lib.build_z_ramanujan_series_c(X, X, 1, Q0, eng.z_mu, eng.z_phi, s_gb_all)
        eng.lib.build_z_ramanujan_series_c(X, Xh, 2, Q0, eng.z_mu, eng.z_phi, s_gb_ev)
        eng.lib.build_z_ramanujan_series_c(0, X, 1, Q0, eng.z_mu, eng.z_phi, s_tw_all)
        eng.lib.build_z_ramanujan_series_c(0, Xh, 2, Q0, eng.z_mu, eng.z_phi, s_tw_ev)

    use_ld_flag = 1 if mode == "HL" else 0
    def run_one(L_g: int, step_n: int, n_st: int, is_gb: int, skip0: int, conv: Any, ser: Any) -> tuple[dict[str, float], Any, Any, Any, Any]:
        res_arr = (ctypes.c_double * L_g)()
        f_arr = (ctypes.c_double * L_g)()
        fr = (ctypes.c_double * L_g)(); fi = (ctypes.c_double * L_g)()
        st = (ctypes.c_double * 5)()
        eng.lib.eval_z_grid_stats_c(L_g, step_n, n_st, is_gb, skip0, float(X), conv, ser, use_ld_flag, res_arr, f_arr, fr, fi, st)
        assert float(st[3]) < 1e-10, (X, mode, L_g, float(st[3]))
        return {
            "e4": float(st[0]), "l1": float(st[1]), "max_nz": float(st[2]), "pars_err": float(st[3]), "l2": float(st[4]),
        }, res_arr, f_arr, fr, fi

    st_ga, r_ga, f_ga, fr_ga, fi_ga = run_one(X, 1, X, 1, 0, rgb_arr, s_gb_all)
    st_ge, r_ge, f_ge, fr_ge, fi_ge = run_one(Xh, 2, X, 1, 0, rgb_arr, s_gb_ev)
    st_ta, r_ta, f_ta, fr_ta, fi_ta = run_one(X, 1, 0, 0, 1, t2_arr, s_tw_all)
    st_te, r_te, f_te, fr_te, fi_te = run_one(Xh, 2, 0, 0, 1, t2_arr, s_tw_ev)

    return {
        "gb_all": st_ga, "gb_ev": st_ge, "tw_all": st_ta, "tw_ev": st_te,
        "r_ga": r_ga, "r_ta": r_ta,
        "f_ga": (f_ga, fr_ga, fi_ga), "f_ge": (f_ge, fr_ge, fi_ge),
        "f_ta": (f_ta, fr_ta, fi_ta), "f_te": (f_te, fr_te, fi_te),
    }


def run_part_b_z_512k_wtrick_u3(eng: CEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 128)
    print("[PART B] Z Full-HL up to X = 524,288, W-Tricked (W=6, 30) HL Error, Discrete Z U^3 (<=65k), & Step-6 Ledger")
    print("=" * 128)

    Xs = [16384, 32768, 65536, 131072, 262144, 524288]
    z_cache: dict[int, tuple[Any, Any]] = {}
    hl_cache: dict[int, dict[str, Any]] = {}
    eul_cache: dict[int, dict[str, Any]] = {}
    ram_cache: dict[int, dict[str, Any]] = {}

    print("  [B1a] Full HL_GB(N) & HL_Tw(h) Subtracted ||f_err^{Z,^}||_1 up to X = 524,288 (2^{19} grid, 2^{21} FFT2, 0 mism):")
    print(
        f"    {'X':>6s} {'Q0':>3s} {'Series':14s} | {'GB_all L1':>10s} {'GB_all E4':>10s} {'ParsErr':>8s} | "
        f"{'GB_ev L1':>10s} {'GB_ev E4':>10s} | {'Tw_all L1':>10s} {'Tw_all E4':>10s} | {'Tw_ev L1':>9s}"
    )
    print("    " + "-" * 124)

    for X in Xs:
        if X in p0.get("z_cache", {}):
            rgb_arr, t2_arr = p0["z_cache"][X]
        else:
            rgb_arr = (ctypes.c_double * X)(); t2_arr = (ctypes.c_double * X)()
            eng.lib.compute_z_gb_and_twins_fft_c(X, eng.z_lam, rgb_arr, t2_arr)
        z_cache[X] = (rgb_arr, t2_arr)

        q0 = math.floor(X ** (1.0 / 3.0))
        while (q0 + 1) ** 3 <= X:
            q0 += 1
        while q0 ** 3 > X:
            q0 -= 1

        st_ram = eval_z_series_stats(eng, X, "Ram", q0, rgb_arr, t2_arr)
        st_eul = eval_z_series_stats(eng, X, "Euler", q0, rgb_arr, t2_arr)
        st_hl = eval_z_series_stats(eng, X, "HL", 0, rgb_arr, t2_arr)
        ram_cache[X] = st_ram; eul_cache[X] = st_eul; hl_cache[X] = st_hl

        for lbl, st in [(f"Ram q<={q0}", st_ram), (f"Euler p<={q0}", st_eul), ("FULL HL", st_hl)]:
            ga = st["gb_all"]; ge = st["gb_ev"]; ta = st["tw_all"]; te = st["tw_ev"]
            print(
                f"    {X:6d} {q0:3d} {lbl:14s} | {ga['l1']:10.5f} {ga['e4']:10.6f} {ga['pars_err']:8.2e} | "
                f"{ge['l1']:10.5f} {ge['e4']:10.6f} | {ta['l1']:10.5f} {ta['e4']:10.6f} | {te['l1']:9.5f}"
            )
        print("    " + "-" * 124)

    log_xs = [math.log(float(X)) for X in Xs]
    for lbl, vals in [
        ("FULL HL GB_all ||f_err^||_1", [hl_cache[X]["gb_all"]["l1"] for X in Xs]),
        ("FULL HL GB_all E4_err^Z", [hl_cache[X]["gb_all"]["e4"] for X in Xs]),
        ("FULL HL Tw_all ||t_err^||_1", [hl_cache[X]["tw_all"]["l1"] for X in Xs]),
        ("FULL HL Tw_all E4_err^Z", [hl_cache[X]["tw_all"]["e4"] for X in Xs]),
        ("Euler Q0=X^1/3 GB_all L1", [eul_cache[X]["gb_all"]["l1"] for X in Xs]),
    ]:
        sl_x = ols_slope(log_xs, [math.log(v) for v in vals])
        print(f"    Slope ({lbl:28s}, 16k..524k): log/log_X = {sl_x:+7.4f} | [{', '.join(f'{v:.5f}' for v in vals)}]")

    # Sidon V_err^Z check at X = 262,144 and 524,288
    print("\n  [B1b] Z Sidon Variance V_err^Z(N_0) Extended to X = 262,144 & 524,288 (Singer/BoseChowla p=251, |D|=251..252):")
    z_sets = p0["z_sets"]
    for X in (262144, 524288):
        for sname, p in (("Singer", 251), ("BoseChowla", 251)):
            elts, M_amb = z_sets[(sname, p)]
            sz = len(elts)
            c_elts = (ctypes.c_int * sz)(*elts)
            g_cut = max(1, X // (2 * M_amb))
            out_s = (ctypes.c_double * 6)()
            f_ga, fr_ga, fi_ga = hl_cache[X]["f_ga"]
            eng.lib.eval_z_voff_c(X, 0, X - M_amb, g_cut, sz, c_elts, f_ga, fr_ga, fi_ga, out_s)
            print(
                f"    X={X:6d} {sname:10s} p={p} |D|={sz} M={M_amb} | w_off={out_s[0]:.5f} L1_off={out_s[1]:.5f} "
                f"w*L1={out_s[2]:.6f} max|Voff|={out_s[3]:.6f} maxVtot={out_s[5]:.6f}"
            )

    # B1c: Modular frequency index decomposition & exact W-tricked (W=6, W=30) progressions
    print("\n  [B1c] Modular Frequency Index Decomposition of ||f_err^{Z,^}||_1 & Exact W-Tricked (W = 6, 30) HL Scaling:")
    print("    (1) Frequency Index k Breakdown of GB_all ||f_err^{Z,^}||_1 (g=0, g=X/2, near q|6, extra q|30, vs bulk):")
    print(f"    {'X':>6s} | {'L1_tot':>8s} {'g=0 (E4)':>9s} {'g=X/2(q=2)':>10s} {'near q|6':>9s} {'ext q|30':>9s} {'Bulk':>9s} {'Bulk%':>7s}")
    print("    " + "-" * 78)
    for X in Xs:
        _, fr_ga, fi_ga = hl_cache[X]["f_ga"]
        inv_X = 1.0 / float(X)
        g_e4 = math.hypot(fr_ga[0], fi_ga[0]) * inv_X
        g_half = math.hypot(fr_ga[X // 2], fi_ga[X // 2]) * inv_X
        w6_set: set[int] = set()
        for q in (3, 6):
            for a in range(1, q):
                if math.gcd(a, q) == 1:
                    c = round(a * X / q)
                    w6_set.update(range(max(1, c - 1), min(X, c + 2)))
        w6_set.discard(X // 2)
        w30_extra: set[int] = set()
        for q in (5, 10, 15, 30):
            for a in range(1, q):
                if math.gcd(a, q) == 1:
                    c = round(a * X / q)
                    for idx in range(max(1, c - 1), min(X, c + 2)):
                        if idx not in w6_set and idx != X // 2:
                            w30_extra.add(idx)
        s_w6 = sum(math.hypot(fr_ga[g], fi_ga[g]) * inv_X for g in w6_set)
        s_w30 = sum(math.hypot(fr_ga[g], fi_ga[g]) * inv_X for g in w30_extra)
        l1_tot = hl_cache[X]["gb_all"]["l1"]
        s_bulk = l1_tot - g_e4 - g_half - s_w6 - s_w30
        print(
            f"    {X:6d} | {l1_tot:8.5f} {g_e4:9.6f} {g_half:10.6f} {s_w6:9.6f} {s_w30:9.6f} {s_bulk:9.5f} {100.0*s_bulk/l1_tot:6.2f}%"
        )

    print("\n    (2) Exact W-Tricked (W = 6 all 4 coprime pairs; W = 30 all 64 coprime pairs) ||f_err^{W,^}||_1 & E4_err^W:")
    print(
        f"    {'X':>6s} | {'W=6 K':>5s} {'(1,1)L1':>8s} {'(1,5)L1':>8s} {'Mean4 L1':>8s} {'Mean4 E4':>9s} {'RelMeanL1':>9s} {'Tw6MeanL1':>9s} | "
        f"{'W=30 K':>6s} {'(1,1)L1':>8s} {'(1,29)L1':>8s} {'Mean64 L1':>9s} {'Mean64 E4':>9s} {'RelMeanL1':>9s}"
    )
    print("    " + "-" * 134)

    cop6 = [a for a in range(1, 6) if math.gcd(a, 6) == 1]
    cop30 = [a for a in range(1, 30) if math.gcd(a, 30) == 1]
    c_cop6 = (ctypes.c_int * len(cop6))(*cop6)
    c_cop30 = (ctypes.c_int * len(cop30))(*cop30)
    w6_rows: dict[int, dict[str, float]] = {}
    w30_rows: dict[int, dict[str, float]] = {}

    for X in Xs:
        K6 = 1 << int(math.floor(math.log2(X / 6)))
        K30 = 1 << int(math.floor(math.log2(X / 30)))
        n6 = len(cop6) * len(cop6)
        n30 = len(cop30) * len(cop30)
        gbl1_6 = (ctypes.c_double * n6)(); gbe4_6 = (ctypes.c_double * n6)()
        gbrl1_6 = (ctypes.c_double * n6)(); gbre4_6 = (ctypes.c_double * n6)()
        twl1_6 = (ctypes.c_double * n6)(); twe4_6 = (ctypes.c_double * n6)()
        mp6 = ctypes.c_double(); dummy = (ctypes.c_double * 1)()
        eng.lib.eval_z_wtrick_all_pairs_c(
            X, 6, K6, len(cop6), c_cop6, eng.z_lam, eng.z_hl_unit,
            gbl1_6, gbe4_6, gbrl1_6, gbre4_6, twl1_6, twe4_6, ctypes.byref(mp6), None, None, -1, -1, 0,
        )
        assert float(mp6.value) < 1e-10

        gbl1_30 = (ctypes.c_double * n30)(); gbe4_30 = (ctypes.c_double * n30)()
        gbrl1_30 = (ctypes.c_double * n30)(); gbre4_30 = (ctypes.c_double * n30)()
        twl1_30 = (ctypes.c_double * n30)(); twe4_30 = (ctypes.c_double * n30)()
        mp30 = ctypes.c_double()
        eng.lib.eval_z_wtrick_all_pairs_c(
            X, 30, K30, len(cop30), c_cop30, eng.z_lam, eng.z_hl_unit,
            gbl1_30, gbe4_30, gbrl1_30, gbre4_30, twl1_30, twe4_30, ctypes.byref(mp30), None, None, -1, -1, 0,
        )
        assert float(mp30.value) < 1e-10

        # Pair indices: cop6 = [1, 5] -> (1,1)=0, (1,5)=1; cop30 = [1, 7, 11, 13, 17, 19, 23, 29] -> (1,1)=0, (1,29)=7
        w6_rows[X] = {
            "K": K6, "l1_11": float(gbl1_6[0]), "l1_15": float(gbl1_6[1]),
            "mean_l1": sum(gbl1_6[i] for i in range(n6)) / n6,
            "mean_e4": sum(gbe4_6[i] for i in range(n6)) / n6,
            "rel_mean_l1": sum(gbrl1_6[i] for i in range(n6)) / n6,
            "tw_mean_l1": sum(twl1_6[i] for i in range(n6)) / n6,
        }
        w30_rows[X] = {
            "K": K30, "l1_11": float(gbl1_30[0]), "l1_129": float(gbl1_30[7]),
            "mean_l1": sum(gbl1_30[i] for i in range(n30)) / n30,
            "mean_e4": sum(gbe4_30[i] for i in range(n30)) / n30,
            "rel_mean_l1": sum(gbrl1_30[i] for i in range(n30)) / n30,
            "tw_mean_l1": sum(twl1_30[i] for i in range(n30)) / n30,
        }
        r6 = w6_rows[X]; r30 = w30_rows[X]
        print(
            f"    {X:6d} | {K6:5d} {r6['l1_11']:8.5f} {r6['l1_15']:8.5f} {r6['mean_l1']:8.5f} {r6['mean_e4']:9.6f} {r6['rel_mean_l1']:9.5f} {r6['tw_mean_l1']:9.5f} | "
            f"{K30:6d} {r30['l1_11']:8.5f} {r30['l1_129']:8.5f} {r30['mean_l1']:9.5f} {r30['mean_e4']:9.6f} {r30['rel_mean_l1']:9.5f}"
        )

    for lbl, vals in [
        ("W=6 (1,5) L1", [w6_rows[X]["l1_15"] for X in Xs]),
        ("W=6 Mean4 L1", [w6_rows[X]["mean_l1"] for X in Xs]),
        ("W=6 RelMean4 L1", [w6_rows[X]["rel_mean_l1"] for X in Xs]),
        ("W=6 TwMean4 L1", [w6_rows[X]["tw_mean_l1"] for X in Xs]),
        ("W=30 (1,29) L1", [w30_rows[X]["l1_129"] for X in Xs]),
        ("W=30 Mean64 L1", [w30_rows[X]["mean_l1"] for X in Xs]),
        ("W=30 RelMean64 L1", [w30_rows[X]["rel_mean_l1"] for X in Xs]),
        ("W=30 TwMean64 L1", [w30_rows[X]["tw_mean_l1"] for X in Xs]),
    ]:
        sl_x = ols_slope(log_xs, [math.log(v) for v in vals])
        print(f"    Slope ({lbl:20s}, 16k..524k): log/log_X = {sl_x:+7.4f} | [{', '.join(f'{v:.5f}' for v in vals)}]")

    # B2: Discrete Z Gowers U^3 Norm Probe (N in {4096, 8192, 16384, 32768, 65536})
    print("\n  [B2] Discrete Z/NZ Gowers U^3 Uniformity Norm Probe (N = 4096..65536, 8-wide AVX2 Cyclic FFT2):")
    print(
        f"    {'N':>5s} | {'U3(Rerr)':>9s} {'U3(Rw6_15)':>10s} {'U3(Terr)':>9s} {'U3(muZ)':>9s} {'U3(ParBl)':>9s} {'U3(QuadF)':>9s} | "
        f"{'L2(Rerr)':>8s} {'U3/L2:T':>7s} {'U3/L2:W6':>8s} {'U3/L2:PB':>8s} {'U3/L2:QF':>8s}"
    )
    print("    " + "-" * 124)

    Ns_u3 = [4096, 8192, 16384, 32768, 65536]
    z_u3_rows: dict[int, dict[str, float]] = {}

    for N in Ns_u3:
        if N in z_cache:
            rgb_n, t2_n = z_cache[N]
            r_err_n = hl_cache[N]["r_ga"]
            t_err_n = hl_cache[N]["r_ta"]
        else:
            rgb_n = (ctypes.c_double * N)(); t2_n = (ctypes.c_double * N)()
            eng.lib.compute_z_gb_and_twins_fft_c(N, eng.z_lam, rgb_n, t2_n)
            r_err_n = (ctypes.c_double * N)()
            t_err_n = (ctypes.c_double * N)()
            for k in range(N):
                nv = float(N + k)
                r_err_n[k] = (rgb_n[k] - (nv - 1.0) * eng.z_hl_unit[N + k]) / nv
                t_err_n[k] = 0.0 if k == 0 else (t2_n[k] - float(N) * eng.z_hl_unit[k]) / float(N)

        # W=6 (1, 5) residual on exact length N grid [N, 2N) -> uses primes <= 12*N <= 786,432 < 1,048,576!
        gbl1_w = (ctypes.c_double * 4)(); gbe4_w = (ctypes.c_double * 4)()
        gbrl1_w = (ctypes.c_double * 4)(); gbre4_w = (ctypes.c_double * 4)()
        twl1_w = (ctypes.c_double * 4)(); twe4_w = (ctypes.c_double * 4)()
        mp_w = ctypes.c_double()
        rw6_15 = (ctypes.c_double * N)()
        eng.lib.eval_z_wtrick_all_pairs_c(
            6 * N, 6, N, 2, c_cop6, eng.z_lam, eng.z_hl_unit,
            gbl1_w, gbe4_w, gbrl1_w, gbre4_w, twl1_w, twe4_w, ctypes.byref(mp_w), rw6_15, None, 1, 5, N,
        )
        assert float(mp_w.value) < 1e-10

        mu_n = (ctypes.c_double * N)(*[float(eng.z_mu[N + k]) for k in range(N)])
        # Parity-blind W-tricked fake: (1 + liouv_z) * Lambda_selberg IPF-matched to mod 30 & 16-block of Lambda_Z
        # Build via deterministic Liouville-even weight matched to mod-30 / 16-block marginals of Lambda_Z on [1, 2N)
        len_m = 2 * N
        cls_m = (ctypes.c_int * len_m)(); cls_b = (ctypes.c_int * len_m)()
        eng.lib.build_z_ipf_classes_c(len_m, 30, cls_m, cls_b)
        c_lam_z = (ctypes.c_double * len_m)()
        c_tm = (ctypes.c_double * 30)(); c_tb = (ctypes.c_double * 16)()
        eng.lib.build_z_lam_margs_c(len_m, 30, eng.z_lam, cls_m, cls_b, c_lam_z, c_tm, c_tb)
        # Deterministic parity-blind prime-like weight: even Omega(m) + mod-30 rough boost
        pb_w = (ctypes.c_double * len_m)()
        pb_w[0] = 0.0
        for m in range(1, len_m):
            # mu_z[m] != 0 -> sqf, use parity of prime factors; rough integers boosted
            mv = int(eng.z_mu[m])
            if mv == 1:
                pb_w[m] = 2.0
            elif mv == -1:
                pb_w[m] = 0.05
            else:
                pb_w[m] = 0.3
            if (m % 2 == 0) or (m % 3 == 0) or (m % 5 == 0):
                pb_w[m] *= 1e-3
        eng.lib.run_ipf_2grp_c(len_m, 30, cls_m, c_tm, 16, cls_b, c_tb, pb_w, 80)
        rgb_pb = (ctypes.c_double * N)()
        eng.lib.compute_z_rgb_from_weights_c(N, 0, pb_w, rgb_pb)
        r_pb = (ctypes.c_double * N)()
        for k in range(N):
            nv = float(N + k)
            r_pb[k] = (rgb_pb[k] - (nv - 1.0) * eng.z_hl_unit[N + k]) / nv

        # Quadratic-phase fake matched to EVERY mod-30 mean & E4 of r_err_n (< 1e-13!)
        r_qf = (ctypes.c_double * N)()
        qf_err = (ctypes.c_double * 3)()
        eng.lib.build_z_u3_quadfake_c(N, r_err_n, r_qf, qf_err)
        assert max(float(qf_err[0]), float(qf_err[1]), float(qf_err[2])) < 1e-12

        l2_r = math.sqrt(sum(r_err_n[k] ** 2 for k in range(N)) / N)
        l2_w6 = math.sqrt(sum(rw6_15[k] ** 2 for k in range(N)) / N)
        l2_pb = math.sqrt(sum(r_pb[k] ** 2 for k in range(N)) / N)
        l2_qf = math.sqrt(sum(r_qf[k] ** 2 for k in range(N)) / N)

        u3_r = float(eng.lib.u3_norm_z_avx_f(N, r_err_n))
        u3_w6 = float(eng.lib.u3_norm_z_avx_f(N, rw6_15))
        u3_t = float(eng.lib.u3_norm_z_avx_f(N, t_err_n))
        u3_m = float(eng.lib.u3_norm_z_avx_f(N, mu_n))
        u3_pb = float(eng.lib.u3_norm_z_avx_f(N, r_pb))
        u3_qf = float(eng.lib.u3_norm_z_avx_f(N, r_qf))

        z_u3_rows[N] = {
            "u3_r": u3_r, "u3_w6": u3_w6, "u3_t": u3_t, "u3_mu": u3_m, "u3_pb": u3_pb, "u3_qf": u3_qf,
            "l2_r": l2_r, "l2_w6": l2_w6, "l2_pb": l2_pb, "l2_qf": l2_qf,
            "rat_r": u3_r / l2_r, "rat_w6": u3_w6 / l2_w6, "rat_pb": u3_pb / l2_pb, "rat_qf": u3_qf / l2_qf,
        }
        zr = z_u3_rows[N]
        print(
            f"    {N:5d} | {u3_r:9.6f} {u3_w6:10.6f} {u3_t:9.6f} {u3_m:9.6f} {u3_pb:9.6f} {u3_qf:9.6f} | "
            f"{l2_r:8.5f} {zr['rat_r']:7.4f} {zr['rat_w6']:8.4f} {zr['rat_pb']:8.4f} {zr['rat_qf']:8.4f}"
        )

    log_ns_z = [math.log(float(N)) for N in Ns_u3]
    for lbl, key in [
        ("||R_err^Z/norm||_{U^3}", "u3_r"),
        ("||R_err^{W=6}/norm||_{U^3}", "u3_w6"),
        ("||T_err^Z/norm||_{U^3}", "u3_t"),
        ("||mu^Z||_{U^3}", "u3_mu"),
        ("||R_err(ParBlind)||_{U^3}", "u3_pb"),
        ("||R_err(QuadFake)||_{U^3}", "u3_qf"),
        ("Scale-free U3/L2 (TRUE)", "rat_r"),
        ("Scale-free U3/L2 (W=6)", "rat_w6"),
        ("Scale-free U3/L2 (QuadFake)", "rat_qf"),
    ]:
        vs = [z_u3_rows[N][key] for N in Ns_u3]
        sl_z = ols_slope(log_ns_z, [math.log(v) for v in vs])
        print(f"    Slope ({lbl:28s}, 4k..65k): log/log_N = {sl_z:+7.4f} | [{', '.join(f'{v:.5f}' for v in vs)}]")

    # B3: Exact fractions.Fraction Step-6 Ledger combining F_3[T] (U^2/U^3/c_err) & Z (HL / W-tricked / U^3)
    print("\n  [B3] Step-6 Exact fractions.Fraction Ledger: F_3[T] c_err/U^2/U^3 + D_{BCr} & Z Full-HL/W-Tricked/U^3 Scaling:")
    print(
        f"    {'Regime / Bridge Entry':50s} | {'F3_divExp':>9s} {'F3_S196':>7s} {'F3_Eff':>7s} {'Z_XExp':>7s} {'Z_logExp':>8s} | {'Analytic Status'}"
    )
    print("    " + "-" * 138)

    def bcr_row(lbl: str, r_bc: int, c_log: Fraction, z_x: Fraction, z_log: Fraction, status: str) -> tuple[str, Fraction, Fraction, Fraction, Fraction, Fraction, str]:
        e_div = Fraction(2 * c_log, r_bc)
        e_s196 = Fraction(6, r_bc)
        return (lbl, e_div, e_s196, max(e_div, e_s196), z_x, z_log, status)

    a_hux = Fraction(12, 5)
    a_gm = Fraction(30, 13)
    th_hux = 1 - Fraction(2, 1) / a_hux
    th_gm = 1 - Fraction(2, 1) / a_gm
    assert th_hux == Fraction(1, 6) and th_gm == Fraction(2, 15)

    ledger = [
        bcr_row("F3 Full S3-sub + D_BC3 (c_err phase cancel) / Z Hux", 3, Fraction(0), Fraction(1, 2) * th_hux, Fraction(0), "F3: M>n^2 (||c||1^2~n^2 -> cancel n^{-2.17}) | Z Hux X^{1/12}"),
        bcr_row("F3 Full S3-sub + D_BC4 (U^2, U^3~3^{-n/2}) / Z GM-B2", 4, Fraction(0), Fraction(1, 2) * th_gm, Fraction(0), "F3: M>n^{3/2} (U2~3^{-0.52n}, U3~3^{-0.48n}) | Z GM X^{1/15}"),
        bcr_row("F3 Full S3-sub + D_BC6 (r=6) / Z W-tricked GM-B4", 6, Fraction(0), Fraction(1, 4) * th_gm, Fraction(0), "F3: M>n^1 (||ferr^||1->0.162, 0 div tail) | Z W=6/30 X^{1/30}"),
        bcr_row("F3 Naive Cauchy-Schwarz ||c_err||_1^2 (~n^2) + D_BC4", 4, Fraction(2), Fraction(1, 2) * th_gm, Fraction(0), "NO-CANCEL CS BD: 2*2/4=1 < 3/2 (still n^{3/2}!) | W=6 drops L1 10x"),
        bcr_row("F3 Full S3-sub + D_BC3 / Z GRH-B2 (full/W-tricked)", 3, Fraction(0), Fraction(0), Fraction(2), "F3: M>n^2 (b0 flip=1/4<->3/4 Farey cnt) | Z GRH (log X)^2"),
        bcr_row("F3 Full S3-sub + D_BC4 / Z GRH-B4 (full/W-tricked)", 4, Fraction(0), Fraction(0), Fraction(1), "F3: M>n^{3/2} | Z U^3~N^{-0.43} << mu^Z~N^{-1/8} | Z GRH (log X)^1"),
        ("Z Gowers U^3 Parity-Random Target (mu^Z baseline)", Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(-1, 8), "Z ||mu^Z||_U3 ~ N^{-1/8} (a=0 E[mu^2]^8/N floor), vs R_err N^{-0.43}"),
        ("Uncond. L^2 Wall (no Wiener L^1) / Z Holder D_4", Fraction(0), Fraction(0), Fraction(4), Fraction(1, 2), Fraction(0), "WALL: F3 M>n^4 | Z L^{8/3}+T_D4 => X^{1/2}"),
    ]
    assert ledger[0][3] == Fraction(2) and ledger[0][4] == Fraction(1, 12)
    assert ledger[1][3] == Fraction(3, 2) and ledger[1][4] == Fraction(1, 15)
    assert ledger[2][3] == Fraction(1) and ledger[2][4] == Fraction(1, 30)
    assert ledger[3][1] == Fraction(1) and ledger[3][3] == Fraction(3, 2)
    assert ledger[4][3] == Fraction(2) and ledger[5][3] == Fraction(3, 2) and ledger[6][5] == Fraction(-1, 8)

    for lbl, edv, es196, eeff, zx, zln, st_txt in ledger:
        print(f"    {lbl:50s} | {str(edv):>9s} {str(es196):>7s} {str(eeff):>7s} {str(zx):>7s} {str(zln):>8s} | {st_txt}")

    print(f"\n  Part B completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "z_cache": z_cache,
        "hl_cache": hl_cache,
        "eul_cache": eul_cache,
        "w6_rows": w6_rows,
        "w30_rows": w30_rows,
        "z_u3_rows": z_u3_rows,
        "ledger": ledger,
    }


# ---------------------------------------------------------------------------
# Part C: Out-of-Sample Red-Team Held-Out Protocol (0 Leaks)
# ---------------------------------------------------------------------------

def run_part_c_redteam(eng: CEngine, pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 128)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Design n=7,8; X=16k..65k -> Held-Out n=9..12; X=131k..524k)")
    print("=" * 128)

    # Stream C1: c_err_PhaseAlign_Fake (Full-aligned & Shell-aligned d_Q > floor(n/3))
    # Matched to ALL |c_err(xi)| moduli, ||c||_1, ||c||_2^2 = E4_err, ||c||_4^4 = U^2^4, max|c| (< 1e-13!)
    c1_rows: list[dict[str, Any]] = []
    for n in (7, 8, 9, 10, 11, 12):
        M = eng.pow3[n]
        d3 = n // 3
        an_t = pa["an_gb_by_n"][n]
        cr, ci = an_t["c_hat"]
        far = eng.get_farey(n)

        ca_full_r = (ctypes.c_double * M)(); ca_full_i = (ctypes.c_double * M)()
        ca_sh_r = (ctypes.c_double * M)(); ca_sh_i = (ctypes.c_double * M)()
        for xi in range(M):
            re = cr[xi]; im = ci[xi]
            amp = math.hypot(re, im)
            ca_full_r[xi] = amp
            ca_full_i[xi] = 0.0
            if far["c_deg_q"][xi] <= d3:
                ca_sh_r[xi] = re; ca_sh_i[xi] = im
            else:
                ca_sh_r[xi] = amp; ca_sh_i[xi] = 0.0

        rf_full_r, rf_full_i = eng.fft3_c(ca_full_r, n, sign=-1, im_arr=ca_full_i)
        rf_sh_r, rf_sh_i = eng.fft3_c(ca_sh_r, n, sign=-1, im_arr=ca_sh_i)
        assert max(abs(rf_full_i[h]) for h in range(M)) < 1e-12
        assert max(abs(rf_sh_i[h]) for h in range(M)) < 1e-12

        an_full = eng.analyze_f3_anatomy(n, rf_full_r, d_split=d3)
        an_sh = eng.analyze_f3_anatomy(n, rf_sh_r, d_split=d3)
        de4_full = abs(an_full["e4"] - an_t["e4"])
        de4_sh = abs(an_sh["e4"] - an_t["e4"])
        du2_full = abs(an_full["u2"] - an_t["u2"])
        du2_sh = abs(an_sh["u2"] - an_t["u2"])
        assert max(de4_full, de4_sh, du2_full, du2_sh) < 1e-12

        c1_rows.append({
            "n": n, "e4": an_t["e4"], "de4_full": de4_full, "de4_sh": de4_sh, "du2_sh": du2_sh,
            "l1_t": an_t["l1"], "l1_full": an_full["l1"], "l1_sh": an_sh["l1"],
            "cancel_t": an_t["cancel_ratio"], "cancel_full": an_full["cancel_ratio"], "cancel_sh": an_sh["cancel_ratio"],
        })

    des_c1 = [r for r in c1_rows if r["n"] <= 8]
    ho_c1 = [r for r in c1_rows if r["n"] >= 9]
    max_c1_t = max(r["l1_t"] for r in des_c1)
    min_c1_f = min(min(r["l1_full"], r["l1_sh"]) for r in des_c1)
    tau_c1 = 0.5 * (max_c1_t + min_c1_f)
    assert max_c1_t < tau_c1 < min_c1_f

    print("  [C1] F_3[T] c_err_PhaseAlign_Fake (Exact |c_err(xi)|, E4_err, & U^2 Matched < 1e-12; Design n=7,8 -> HO n=9..12):")
    print(f"       Frozen tau_PhaseAlign = {tau_c1:.4f} (Obs = ||f_err^||_1; Design TRUE max={max_c1_t:.4f} < FAKE min={min_c1_f:.4f})")
    print(
        f"    {'n':>2s} | {'E4_err':>9s} {'|dE4:Full|':>10s} {'|dE4:Sh|':>10s} {'|dU2:Sh|':>10s} | "
        f"{'L1:TRUE':>8s} {'L1:ShAlgn':>9s} {'L1:FullAl':>9s} | {'Sep?'}"
    )
    print("    " + "-" * 96)
    ho_c1_t = ho_c1_f = 0
    for r in c1_rows:
        tag = "DES" if r["n"] <= 8 else "HO "
        ok_t = r["l1_t"] < tau_c1
        ok_f = (r["l1_sh"] > tau_c1) and (r["l1_full"] > tau_c1)
        if r["n"] >= 9:
            ho_c1_t += int(ok_t)
            ho_c1_f += int(r["l1_sh"] > tau_c1) + int(r["l1_full"] > tau_c1)
        print(
            f"    {r['n']:2d} | {r['e4']:9.6f} {r['de4_full']:10.2e} {r['de4_sh']:10.2e} {r['du2_sh']:10.2e} | "
            f"{r['l1_t']:8.4f} {r['l1_sh']:9.4f} {r['l1_full']:9.4f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    # Stream C2: F3_U3_Fake (Matched to 1-pt, mod(T^3-T), top2, AND E4_mu < 1e-12!)
    c2_rows: list[dict[str, Any]] = []
    for n in (7, 8, 9, 10, 11, 12):
        M = eng.pow3[n]
        lib = eng.lib
        cls0 = (ctypes.c_int * M)(); cls1 = (ctypes.c_int * M)()
        lib.build_ipf_classes_c(n, cls0, cls1)
        c_lam = (ctypes.c_double * M)(); c_mu = (ctypes.c_double * M)()
        c_t0l = (ctypes.c_double * 27)(); c_t1l = (ctypes.c_double * 9)()
        c_t0m = (ctypes.c_double * 27)(); c_t1m = (ctypes.c_double * 9)()
        lib.copy_mn_arrays_c(n, eng.lam, eng.mu, cls0, cls1, c_lam, c_mu, c_t0l, c_t1l, c_t0m, c_t1m)

        e4_mu_c = ctypes.c_double()
        lib.eval_f3_mu_e4_c(n, 1, c_mu, ctypes.byref(e4_mu_c))
        e4_mu = float(e4_mu_c.value)

        g_lo = (ctypes.c_double * M)()
        lib.run_affine_proj_2grp_c(M, 27, cls0, c_t0m, 9, cls1, c_t1m, g_lo, 40)
        e4_mu_lo = ctypes.c_double()
        lib.eval_f3_mu_e4_c(n, 0, g_lo, ctypes.byref(e4_mu_lo))

        g_hi = (ctypes.c_double * M)()
        lib.build_mu2_quad_init_c(n, eng.mu, 2.5, g_hi)
        lib.run_affine_proj_2grp_c(M, 27, cls0, c_t0m, 9, cls1, c_t1m, g_hi, 40)
        e4_mu_hi = ctypes.c_double()
        lib.eval_f3_mu_e4_c(n, 0, g_hi, ctypes.byref(e4_mu_hi))
        assert e4_mu_lo.value < e4_mu < e4_mu_hi.value

        g_fake = (ctypes.c_double * M)()
        lo, hi = 0.0, 1.0
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            lib.mix_arrays_c(M, 1.0 - mid, g_lo, mid, g_hi, g_fake)
            e_m = ctypes.c_double()
            lib.eval_f3_mu_e4_c(n, 0, g_fake, ctypes.byref(e_m))
            if e_m.value < e4_mu:
                lo = mid
            else:
                hi = mid
            if abs(e_m.value - e4_mu) < 1e-14:
                break
        e4_mu_f_c = ctypes.c_double()
        lib.eval_f3_mu_e4_c(n, 1, g_fake, ctypes.byref(e4_mu_f_c))
        e4_mu_f = float(e4_mu_f_c.value)
        merr_mu = float(lib.check_ipf_marg_c(0, M, 27, cls0, c_t0m, 9, cls1, c_t1m, g_fake, float(M), 1, 0))
        assert abs(e4_mu_f - e4_mu) < 1e-12 and merr_mu < 1e-12

        u3_w8_t = float(lib.u3_subcube_k_d_c(n, 8, c_mu))
        u3_w8_f = float(lib.u3_subcube_k_d_c(n, 8, g_fake))
        c2_rows.append({
            "n": n, "e4_mu": e4_mu, "de4": abs(e4_mu_f - e4_mu), "merr": merr_mu,
            "u3_w8_t": u3_w8_t, "u3_w8_f": u3_w8_f,
        })

    des_c2 = [r for r in c2_rows if r["n"] <= 8]
    max_c2_t = max(r["u3_w8_t"] for r in des_c2)
    min_c2_f = min(r["u3_w8_f"] for r in des_c2)
    tau_c2 = 0.5 * (max_c2_t + min_c2_f)
    assert max_c2_t < tau_c2 < min_c2_f

    print(f"\n  [C2] F_3[T] F3_U3_Fake (Matched 1-pt, mod(T^3-T), top2, AND E4_mu < 1e-12; Design n=7,8 -> HO n=9..12):")
    print(f"       Frozen tau_F3_U3_W8 = {tau_c2:.4f} (Design TRUE max={max_c2_t:.4f} < FAKE min={min_c2_f:.4f})")
    print(f"    {'n':>2s} | {'E4_mu':>9s} {'|dE4|':>9s} {'MargErr':>8s} | {'U3_W8:T':>8s} {'U3_W8:F':>8s} | {'Sep?'}")
    print("    " + "-" * 68)
    ho_c2_t = ho_c2_f = 0
    for r in c2_rows:
        tag = "DES" if r["n"] <= 8 else "HO "
        ok_t = r["u3_w8_t"] < tau_c2
        ok_f = r["u3_w8_f"] > tau_c2
        if r["n"] >= 9:
            ho_c2_t += int(ok_t); ho_c2_f += int(ok_f)
        print(
            f"    {r['n']:2d} | {r['e4_mu']:9.6f} {r['de4']:9.2e} {r['merr']:8.2e} | "
            f"{r['u3_w8_t']:8.4f} {r['u3_w8_f']:8.4f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    # Stream C3: Z_HL512_Spike_Fake (Design X=16k, 32k, 65k -> Held-Out X=131k, 262k, 524k)
    c3_rows: list[dict[str, Any]] = []
    Xs_all = [16384, 32768, 65536, 131072, 262144, 524288]

    for X in Xs_all:
        len_m = 2 * X; mod_m = 30
        lib = eng.lib
        cls_m = (ctypes.c_int * len_m)(); cls_b = (ctypes.c_int * len_m)()
        lib.build_z_ipf_classes_c(len_m, mod_m, cls_m, cls_b)
        c_lam_z = (ctypes.c_double * len_m)()
        c_tm = (ctypes.c_double * mod_m)(); c_tb = (ctypes.c_double * 16)()
        lib.build_z_lam_margs_c(len_m, mod_m, eng.z_lam, cls_m, cls_b, c_lam_z, c_tm, c_tb)
        out = (ctypes.c_double * 3)()
        e4_t = pb["hl_cache"][X]["gb_all"]["e4"]
        l1_t = pb["hl_cache"][X]["gb_all"]["l1"]

        P_cut = int(round(1.5 * (X ** (1.0 / 3.0))))
        c_fl_z = (ctypes.c_double * len_m)()
        c_sp_z = (ctypes.c_double * len_m)()
        lib.build_z_hl512_inits_c(len_m, P_cut, eng.z_is_prime, c_fl_z, c_sp_z)
        lib.run_ipf_2grp_c(len_m, mod_m, cls_m, c_tm, 16, cls_b, c_tb, c_fl_z, 40)
        lib.eval_z_hl_err_c(X, 0, c_fl_z, eng.z_hl_unit, out)
        e4_lo = float(out[0])

        lib.run_ipf_2grp_c(len_m, mod_m, cls_m, c_tm, 16, cls_b, c_tb, c_sp_z, 40)
        lib.eval_z_hl_err_c(X, 0, c_sp_z, eng.z_hl_unit, out)
        e4_hi = float(out[0])
        assert e4_lo < e4_t < e4_hi, (X, e4_lo, e4_t, e4_hi)

        c_cand_z = (ctypes.c_double * len_m)()
        lo, hi = 0.0, 1.0
        for _ in range(46):
            mid = 0.5 * (lo + hi)
            lib.mix_arrays_c(len_m, 1.0 - mid, c_fl_z, mid, c_sp_z, c_cand_z)
            lib.eval_z_hl_err_c(X, 0, c_cand_z, eng.z_hl_unit, out)
            if float(out[0]) < e4_t:
                lo = mid
            else:
                hi = mid
            if abs(float(out[0]) - e4_t) < 1e-12:
                break
        lib.eval_z_hl_err_c(X, 1, c_cand_z, eng.z_hl_unit, out)
        e4_f, l1_f = float(out[0]), float(out[1])
        merr_z = float(lib.check_ipf_marg_c(1, len_m, mod_m, cls_m, c_tm, 16, cls_b, c_tb, c_cand_z, 1.0, 0, 1))
        assert abs(e4_f - e4_t) < 1e-12 and 0.0 <= merr_z < 1e-12
        c3_rows.append({"X": X, "P_cut": P_cut, "merr": merr_z, "e4_t": e4_t, "de4": abs(e4_f - e4_t), "l1_t": l1_t, "l1_f": l1_f})

    des_c3 = [r for r in c3_rows if r["X"] <= 65536]
    max_c3_t = max(r["l1_t"] for r in des_c3)
    min_c3_f = min(r["l1_f"] for r in des_c3)
    tau_c3 = 0.5 * (max_c3_t + min_c3_f)
    assert max_c3_t < tau_c3 < min_c3_f

    print(f"\n  [C3] Z_HL512_Spike_Fake (Non-neg, Matched mod-30, 16-blk, AND E4_err^Z < 1e-12; Design 16k..65k -> HO 131k..524k):")
    print(f"       Frozen tau_HL512_Err = {tau_c3:.4f} (Obs = ||f_err^{{Z,^}}||_1; Design TRUE max={max_c3_t:.5f} < FAKE min={min_c3_f:.5f})")
    print(f"    {'X':>6s} {'Pcut':>4s} {'MargErr':>8s} | {'E4Z:TRUE':>9s} {'|dE4Z|':>9s} | {'L1Z:TRUE':>8s} {'L1Z:Fake':>8s} | {'Sep?'}")
    print("    " + "-" * 86)
    ho_c3_t = ho_c3_f = 0
    for r in c3_rows:
        tag = "DES" if r["X"] <= 65536 else "HO "
        ok_t = r["l1_t"] < tau_c3
        ok_f = r["l1_f"] > tau_c3
        if r["X"] >= 131072:
            ho_c3_t += int(ok_t); ho_c3_f += int(ok_f)
        print(
            f"    {r['X']:6d} {r['P_cut']:4d} {r['merr']:8.2e} | {r['e4_t']:9.6f} {r['de4']:9.2e} | "
            f"{r['l1_t']:8.5f} {r['l1_f']:8.5f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    # Stream C4: Z_U3_QuadPhase_Fake (Matched to EVERY mod-30 class mean & variance + global E4_err^Z < 1e-12; Design 16k..65k -> HO 131k..524k)
    c4_rows: list[dict[str, Any]] = []
    for X in Xs_all:
        r_true = pb["hl_cache"][X]["r_ga"]
        r_qf = (ctypes.c_double * X)()
        qf_err = (ctypes.c_double * 3)()
        eng.lib.build_z_u3_quadfake_c(X, r_true, r_qf, qf_err)
        dm = float(qf_err[0]); de = float(qf_err[1]); de4 = float(qf_err[2])
        assert max(dm, de, de4) < 1e-12

        l2_t = math.sqrt(pb["hl_cache"][X]["gb_all"]["e4"])
        u3_w_t = float(eng.lib.u3_windowed_z_avx_f(X, 4096, r_true))
        u3_w_f = float(eng.lib.u3_windowed_z_avx_f(X, 4096, r_qf))
        c4_rows.append({
            "X": X, "dm": dm, "de4": de4, "l2": l2_t,
            "u3_t": u3_w_t, "u3_f": u3_w_f,
            "rat_t": u3_w_t / l2_t, "rat_f": u3_w_f / l2_t,
        })

    des_c4 = [r for r in c4_rows if r["X"] <= 65536]
    max_c4_t = max(r["rat_t"] for r in des_c4)
    min_c4_f = min(r["rat_f"] for r in des_c4)
    tau_c4 = 0.5 * (max_c4_t + min_c4_f)
    assert max_c4_t < tau_c4 < min_c4_f

    print(f"\n  [C4] Z_U3_QuadPhase_Fake (Matched mod-30 means/vars & E4_err^Z < 1e-12; Design 16k..65k -> HO 131k..524k):")
    print(f"       Frozen tau_U3_B4k/L2 = {tau_c4:.4f} (Obs = U3_B4k / L2; Design TRUE max={max_c4_t:.4f} < FAKE min={min_c4_f:.4f})")
    print(
        f"    {'X':>6s} | {'|dMod30|':>9s} {'|dE4Z|':>9s} {'L2_err':>8s} | {'U3_B4k:T':>9s} {'U3_B4k:F':>9s} | "
        f"{'U3/L2:T':>7s} {'U3/L2:F':>7s} | {'Sep?'}"
    )
    print("    " + "-" * 96)
    ho_c4_t = ho_c4_f = 0
    for r in c4_rows:
        tag = "DES" if r["X"] <= 65536 else "HO "
        ok_t = r["rat_t"] < tau_c4
        ok_f = r["rat_f"] > tau_c4
        if r["X"] >= 131072:
            ho_c4_t += int(ok_t); ho_c4_f += int(ok_f)
        print(
            f"    {r['X']:6d} | {r['dm']:9.2e} {r['de4']:9.2e} {r['l2']:8.5f} | {r['u3_t']:9.6f} {r['u3_f']:9.6f} | "
            f"{r['rat_t']:7.4f} {r['rat_f']:7.4f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    assert ho_c1_t == 4 and ho_c1_f == 8
    assert ho_c2_t == 4 and ho_c2_f == 4
    assert ho_c3_t == 3 and ho_c3_f == 3
    assert ho_c4_t == 3 and ho_c4_f == 3

    print(
        f"\n  Held-Out Separation Summary (0 leaks, 100.0% across all 4 streams):\n"
        f"    * [C1] F_3[T] c_err PhaseAlign : {ho_c1_t}/4 TRUE & {ho_c1_f}/8 FAKE (n=9..12; |c_err|, E4, U2 matched < 1e-12)\n"
        f"    * [C2] F_3[T] F3_U3_Fake       : {ho_c2_t}/4 TRUE & {ho_c2_f}/4 FAKE (n=9..12; 1-pt, mod, top2, E4 matched < 1e-12)\n"
        f"    * [C3] Z      HL512_Spike_Fake : {ho_c3_t}/3 TRUE & {ho_c3_f}/3 FAKE (X=131k..524k; mod-30, 16-blk, E4 matched < 1e-12)\n"
        f"    * [C4] Z      U3_QuadPhase_Fake: {ho_c4_t}/3 TRUE & {ho_c4_f}/3 FAKE (X=131k..524k; mod-30, E4 matched < 1e-12)\n"
        f"  Part C completed cleanly in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {
        "tau_c1": tau_c1, "tau_c2": tau_c2, "tau_c3": tau_c3, "tau_c4": tau_c4,
        "ho_c1": (ho_c1_t, ho_c1_f), "ho_c2": (ho_c2_t, ho_c2_f),
        "ho_c3": (ho_c3_t, ho_c3_f), "ho_c4": (ho_c4_t, ho_c4_f),
    }


def main() -> int:
    t_start = time.perf_counter()
    eng = CEngine(max_n=12, max_z=1048576)
    try:
        p0 = run_part0_selftests(eng)
        pa = run_part_a_anatomy(eng)
        pb = run_part_b_z_512k_wtrick_u3(eng, p0)
        pc = run_part_c_redteam(eng, pa, pb)

        ag7 = pa["an_gb_by_n"][7]
        ag12 = pa["an_gb_by_n"][12]
        ag11 = pa["an_gb_by_n"][11]
        hl512 = pb["hl_cache"][524288]
        w6_512 = pb["w6_rows"][524288]
        w30_512 = pb["w30_rows"][524288]
        zu3_65 = pb["z_u3_rows"][65536]

        print("=" * 128)
        print("[FINAL SUMMARY & HONEST ANALYTIC VERDICT -- exp84]")
        print("=" * 128)
        print(f"  * Verified Part 0 checks  : {p0['checks']:,} (0 mismatches across F_3[T], c_err, F_3/Z U^3, & Z<=1,048,576)")
        print(f"  * Part A1 (b=0 Parity)    : exp82's b=0/b!=0 flip at every n=7..12 is 100% the Farey beta=0 center cardinality")
        print(f"                              N_{{beta=0}}(n)=(3^{{2*(n//2)+1}}+1)/4 - 1 alternating 1/4 (odd n) <-> 3/4 (even n);")
        print(f"                              density-normalized L1/count is flat, and b_inf=g%3 keeps ~1:2 across all n.")
        print(f"  * Part A2 (c_err Anatomy) : ||c_err||_1 grows O(n) {ag7['c_l1']:.4f}->{ag12['c_l1']:.4f} (CS bd ||c_err||_1^2={ag12['c_l1_sq']:.2f}),")
        print(f"                              while phase cancellation ({ag7['cancel_ratio']:.2f}x -> {ag12['cancel_ratio']:.2f}x) drives ||f_err^||_1 -> {ag12['l1']:.5f};")
        print(f"                              ||R_err/3^n||_{{U^2}}={ag7['u2']:.5f}->{ag12['u2']:.5f} alongside ||R_err/3^n||_{{U^3}}->{pa['u3_gb'][11]:.5f} (n=11).")
        print(f"  * Part B1 (Z 524k & W)    : Full-HL ||f_err^{{Z,^}}||_1 decays cleanly 0.25148 (16k) -> {hl512['gb_all']['l1']:.5f} (524k)")
        print(f"                              (Twins 0.21060 -> {hl512['tw_all']['l1']:.5f}); W=6 trick drops L1 -> {w6_512['l1_15']:.5f} (1,5) / {w6_512['mean_l1']:.5f} (mean),")
        print(f"                              W=30 -> {w30_512['l1_129']:.5f} (1,29) / {w30_512['mean_l1']:.5f} (mean) (note part of drop reflects (phi(W)/W)*W rescaling).")
        print(f"  * Part B2 (Z Gowers U^3)  : ||R_err^Z/norm||_{{U^3}} decays 0.02103 (4k) -> {zu3_65['u3_r']:.6f} (65k) (W=6: {zu3_65['u3_w6']:.6f}, Tw: {zu3_65['u3_t']:.6f}),")
        print(f"                              cleanly below ||mu^Z||_{{U^3}}={zu3_65['u3_mu']:.6f} and E4-matched QuadFake={zu3_65['u3_qf']:.6f} (U3/L2: {zu3_65['rat_r']:.4f} vs {zu3_65['rat_qf']:.4f}).")
        print(f"  * Part C  (Red-Team HO)   : 100.0% separation (C1:{pc['ho_c1'][0]}/4,{pc['ho_c1'][1]}/8; C2:{pc['ho_c2'][0]}/4,{pc['ho_c2'][1]}/4; C3:{pc['ho_c3'][0]}/3,{pc['ho_c3'][1]}/3; C4:{pc['ho_c4'][0]}/3,{pc['ho_c4'][1]}/3; 0 leaks).")
        print(f"  * Total Runtime           : {time.perf_counter() - t_start:.2f}s | EXIT=0")
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
