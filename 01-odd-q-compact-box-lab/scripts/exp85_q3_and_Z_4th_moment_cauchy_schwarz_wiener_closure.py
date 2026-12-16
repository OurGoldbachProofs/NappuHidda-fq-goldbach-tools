#!/usr/bin/env python3
"""
exp85_q3_and_Z_4th_moment_cauchy_schwarz_wiener_closure.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 85 (F_3[T] & Z Transfer):
Direct Space-Domain 4th-Moment Cauchy-Schwarz (L^4 -> Wiener L^1) Closure,
Kurtosis Audit, Farey Shell / Prime-Power Dissection, and Out-of-Sample Red-Team

Zero-Overlap Compliance:
  No overlap with S198-S215 constructions. Uses ONLY F_3[T] Farey dissection,
  exact F_3[T] Goldbach / Twin / 2-pt Chowla sieves, primes-only vs prime-power
  Lambda dissection, 4-cycle frequency sums & U^2 norms, Z full Hardy-Littlewood /
  Euler / W-tricked (W = 6, 30) progressions up to X = 524,288, and Singer /
  Bose-Chowla Sidon shifts.

Sections:
  Part 0 -- Ground-Truth Verification (0 mismatches):
            0A. F_3[T] sieve (d=1..12), 80-bit long double DFT3, S_3 / S_Tw,
                Parseval (<1e-18), exact brute-force frequency 4-cycle, Wick
                3-pairing identity, and 8-point R_min identity checks
            0B. Z sieve (N<=1,048,576), HL / 2^21 FFT2 / W=6 checks, Z/NZ 4-cycle
                & Wick identity checks, and Singer / Bose-Chowla B_2 Sidon checks
  Part A -- F_3[T] Exact 4th-Moment Cauchy-Schwarz & Kurtosis Audit (n = 7..12):
            A1. M2, M4, kappa = M4/M2^2, CS_L4 = 3^{n/2}*sqrt(M4) vs ||f_err^||_1
                across R_err, T_err, C_2_nz, R_min(ceil(1.5 log_3 n)),
                R_min(ceil(2 log_3 n)), and R_min(floor(n/3)), plus 4-cycle
                8-point sum & U^2 comparison
            A2. Why M2 decays 3^{-0.7169 n} instead of 3^{-n}: exact Farey shell
                d_Q(xi) = 0..floor(n/2) breakdown & prime powers vs R_GB^{prime}
  Part B -- Z (X = 16,384..524,288) & W-Tricked (W = 6, 30) 4th-Moment Audit:
            B1. M2^Z, M4^Z, kappa^Z, CS_L4^Z vs ||f_err^{Z,^}||_1 across GB_all,
                GB_ev, Tw_all, Euler (p<=X^{1/3}), W=6 (1,5)/Mean4, W=30 (1,29)/Mean64
                (Parseval < 1e-18), plus Sidon bound ||w_off||_inf * CS_L4^Z
            B2. Exact fractions.Fraction Step-6 ledger for M4 <= N_dom^{-(1+delta)}
                and CS_L4 <= N_dom^{-delta/2} alongside D_{BCr} and GM / GRH
  Part C -- Out-of-Sample Red-Team Held-Out Protocol (0 leaks):
            Design (n=7,8; X=16k..65k) -> Held-Out (n=9..12; X=131k..524k):
            M4_KurtosisSpike_Fake (E4 & U^2 < 1e-16), c_err_PhaseAlign_Fake,
            and Z_M4_KurtosisSpike_Fake (mod-30 & E4^Z < 1e-12).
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

static void fft3_ld_raw(long double *lre, long double *lim, int n, int sign) {
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
    const long double c = -0.5L;
    const long double s_base = 0.866025403784438646763723170752936183L;
    const long double s = (sign >= 0) ? s_base : -s_base;
    int stride = 1;
    for (int d = 0; d < n; d++) {
        int step = stride * 3;
        if (M / step >= 8) {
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
        } else {
            for (int base = 0; base < M; base += step) {
                #pragma omp parallel for schedule(static) if(stride >= 2187)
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
        #pragma omp parallel for schedule(static) if(half_L >= 4096)
        for (int j = 0; j < half_L; j++) {
            long double aj = ang0 * (long double)j;
            twr[j] = cosl(aj); twi[j] = sinl(aj);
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
                #pragma omp parallel for schedule(static) if(allow_omp && half >= 4096)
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

void compute_f3_prime_convs_c(
    int n, const int8_t *is_irred, const double *r_gb_lam, const double *ss_gb,
    double *out_rerr_prime, double *out_rerr_prime_adj, double *out_pp_diff, double *out_mu_prime
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double *pr = (double *)malloc(sizeof(double) * (size_t)M);
    double *pi = (double *)calloc((size_t)M, sizeof(double));
    long double sum_p = 0.0L;
    for (int x = 0; x < M; x++) {
        double v = is_irred[M + x] ? (double)n : 0.0;
        pr[x] = v;
        sum_p += (long double)v;
    }
    long double mu_p = sum_p / (long double)M;
    *out_mu_prime = (double)mu_p;
    fft3_ld(pr, pi, n, 1);
    for (int i = 0; i < M; i++) {
        double xr = pr[i], xi = pi[i];
        pr[i] = xr * xr - xi * xi;
        pi[i] = 2.0 * xr * xi;
    }
    fft3_ld(pr, pi, n, -1);
    double inv_M2 = 1.0 / ((double)M * (double)M);
    double mu_p2 = (double)(mu_p * mu_p);
    for (int h = 0; h < M; h++) {
        double rgp = pr[h] * inv_M2;
        out_rerr_prime[h] = rgp - ss_gb[h];
        out_rerr_prime_adj[h] = rgp - mu_p2 * ss_gb[h];
        out_pp_diff[h] = r_gb_lam[h] - rgp;
    }
    free(pr); free(pi);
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

void compute_lam_min_u2_c(
    int n, int d0, const int *deg_q, const int *beta_idx,
    const double *lr, const double *li, double *out_stats
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;
    long double u2_4 = 0.0L, max_lam = 0.0L, l2_lam = 0.0L;
    for (int i = 0; i < M; i++) {
        if (d0 >= 0 && deg_q[i] <= d0 && beta_idx[i] == 0) continue;
        long double ar = (long double)lr[i] * inv_M;
        long double ai = (long double)li[i] * inv_M;
        long double a2 = ar * ar + ai * ai;
        long double a1 = sqrtl(a2);
        l2_lam += a2;
        u2_4 += a2 * a2;
        if (a1 > max_lam) max_lam = a1;
    }
    out_stats[0] = (double)u2_4;
    out_stats[1] = (double)max_lam;
    out_stats[2] = (double)l2_lam;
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

/* Brute-force 4-cycle verification in F_3^n (n=3, 4) */
void bruteforce_f3_4cycle_c(int n, const double *cr, const double *ci, double *out_res) {
    init_tables_c();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double sum_all = 0.0L, sum_abs = 0.0L, sum_paired = 0.0L, sum_unpaired = 0.0L;
    for (int x1 = 0; x1 < M; x1++) {
        for (int x2 = 0; x2 < M; x2++) {
            int s12 = (int)g_add6[x1][x2];
            for (int x3 = 0; x3 < M; x3++) {
                int s123 = (int)g_add6[s12][x3];
                int x4 = (int)g_sub6[0][s123];
                long double c1r = cr[x1], c1i = ci[x1];
                long double c2r = cr[x2], c2i = ci[x2];
                long double c3r = cr[x3], c3i = ci[x3];
                long double c4r = cr[x4], c4i = ci[x4];
                long double p12r = c1r * c2r - c1i * c2i, p12i = c1r * c2i + c1i * c2r;
                long double p34r = c3r * c4r - c3i * c4i, p34i = c3r * c4i + c3i * c4r;
                long double pr = p12r * p34r - p12i * p34i;
                long double a1 = hypotl(c1r, c1i), a2 = hypotl(c2r, c2i);
                long double a3 = hypotl(c3r, c3i), a4 = hypotl(c4r, c4i);
                sum_all += pr;
                sum_abs += a1 * a2 * a3 * a4;
                if (g_add6[x1][x2] == 0 || g_add6[x1][x3] == 0 || g_add6[x1][x4] == 0) {
                    sum_paired += pr;
                } else {
                    sum_unpaired += pr;
                }
            }
        }
    }
    out_res[0] = (double)sum_all;
    out_res[1] = (double)sum_abs;
    out_res[2] = (double)sum_paired;
    out_res[3] = (double)sum_unpaired;
}

/* ------------------ Z Sieve, HL, 2^21 FFT2, & W-Tricked LD Engine ------------------ */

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

void eval_z_grid_stats_ld_c(
    int L_grid, int step_n, int n_start, int is_gb, int skip_zero, double denom_norm, int need_u2,
    const double *conv_arr, const double *series_arr,
    double *out_res, double *out_f, double *out_fr, double *out_fi, double *out_stats
) {
    unsigned short oldcw = enter_x87_pc64();
    long double inv_L = 1.0L / (long double)L_grid;
    long double *fhr = (long double *)malloc(sizeof(long double) * (size_t)L_grid);
    long double *fhi = (long double *)calloc((size_t)L_grid, sizeof(long double));
    long double *cr = need_u2 ? (long double *)malloc(sizeof(long double) * (size_t)L_grid) : NULL;
    long double *ci = need_u2 ? (long double *)calloc((size_t)L_grid, sizeof(long double)) : NULL;

    long double m2_spc = 0.0L, m4_spc = 0.0L;
    for (int k = 0; k < L_grid; k++) {
        if (skip_zero && k == 0) {
            out_res[k] = 0.0; out_f[k] = 0.0;
            fhr[k] = 0.0L;
            if (need_u2) cr[k] = 0.0L;
            continue;
        }
        long double nv = is_gb ? (long double)(n_start + k * step_n) : (long double)denom_norm;
        long double mult_n = is_gb ? (nv - 1.0L) : (long double)denom_norm;
        long double res = ((long double)conv_arr[k * step_n] - mult_n * (long double)series_arr[k]) / nv;
        long double v2 = res * res;
        out_res[k] = (double)res;
        out_f[k] = (double)v2;
        fhr[k] = v2;
        if (need_u2) cr[k] = res;
        m2_spc += v2;
        m4_spc += v2 * v2;
    }
    m2_spc *= inv_L;
    m4_spc *= inv_L;

    fft2_ld_raw(fhr, fhi, L_grid, 1);

    long double l1 = 0.0L, max_nz = 0.0L, l2_fou = 0.0L;
    for (int g = 0; g < L_grid; g++) {
        long double gr = fhr[g] * inv_L, gi = fhi[g] * inv_L;
        if (out_fr) out_fr[g] = (double)gr;
        if (out_fi) out_fi[g] = (double)gi;
        long double a2 = gr * gr + gi * gi;
        long double a = sqrtl(a2);
        l1 += a; l2_fou += a2;
        if (g > 0 && a > max_nz) max_nz = a;
    }

    long double u2_4 = 0.0L, m4_wick = 0.0L;
    if (need_u2) {
        fft2_ld_raw(cr, ci, L_grid, 1);
        for (int xi = 0; xi < L_grid; xi++) {
            long double xr = cr[xi] * inv_L, xi_im = ci[xi] * inv_L;
            long double a2 = xr * xr + xi_im * xi_im;
            u2_4 += a2 * a2;
        }
        long double c0_2 = (cr[0] * cr[0] + ci[0] * ci[0]) * inv_L * inv_L;
        int half = L_grid >> 1;
        long double ch_2 = (cr[half] * cr[half] + ci[half] * ci[half]) * inv_L * inv_L;
        m4_wick = 3.0L * m2_spc * m2_spc - 3.0L * u2_4 + c0_2 * c0_2 + ch_2 * ch_2;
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
    out_stats[8] = (double)m4_wick;

    free(fhr); free(fhi);
    leave_x87_cw(oldcw);
}

void eval_z_voff_c(
    int L_grid, int n0_start_idx, int n0_lim_idx, int g_cut, int len_d, const int *shifts,
    const double *f_arr, const double *fr, const double *fi, double *out_stats
) {
    /* Note: fr, fi are ALREADY normalized by 1/L_grid */
    double inv_L = 1.0 / (double)L_grid, inv_sz = 1.0 / (double)len_d;
    double *wr = (double *)calloc((size_t)L_grid, sizeof(double)), *wi = (double *)calloc((size_t)L_grid, sizeof(double));
    for (int j = 0; j < len_d; j++) wr[shifts[j]] += inv_sz;
    fft2_ld(wr, wi, L_grid, 1);
    double *off_r = (double *)calloc((size_t)L_grid, sizeof(double)), *off_i = (double *)calloc((size_t)L_grid, sizeof(double));
    double w_off_inf = 0.0, l1_off = 0.0;
    for (int g = 1; g < L_grid; g++) {
        int dist = (g < L_grid - g) ? g : (L_grid - g);
        if (dist > g_cut) {
            double aw = hypot(wr[g], wi[g]);
            double af = hypot(fr[g], fi[g]);
            if (aw > w_off_inf) w_off_inf = aw;
            l1_off += af;
            off_r[g] = fr[g] * wr[g] + fi[g] * wi[g];
            off_i[g] = fi[g] * wr[g] - fr[g] * wi[g];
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

static void eval_ld_1d_moments_seq(
    int K, const long double *vec_ld, double *out_l1, double *out_m2, double *out_m4,
    double *out_kappa, double *out_cs_l4, double *out_max_pars
) {
    long double inv_K = 1.0L / (long double)K;
    long double *fr = (long double *)malloc(sizeof(long double) * (size_t)K);
    long double *fi = (long double *)calloc((size_t)K, sizeof(long double));
    long double m2 = 0.0L, m4 = 0.0L;
    for (int j = 0; j < K; j++) {
        long double v = vec_ld[j];
        long double e2 = v * v;
        fr[j] = e2;
        m2 += e2;
        m4 += e2 * e2;
    }
    m2 *= inv_K;
    m4 *= inv_K;
    fft2_ld_raw_seq(fr, fi, K, 1);
    long double l1 = 0.0L, l2_f = 0.0L;
    for (int g = 0; g < K; g++) {
        long double gr = fr[g] * inv_K, gi = fi[g] * inv_K;
        long double a2 = gr * gr + gi * gi;
        l1 += sqrtl(a2);
        l2_f += a2;
    }
    double pe = (double)fabsl(m4 - l2_f);
    if (pe > *out_max_pars) *out_max_pars = pe;
    *out_l1 = (double)l1;
    *out_m2 = (double)m2;
    *out_m4 = (double)m4;
    *out_kappa = (m2 > 0.0L) ? (double)(m4 / (m2 * m2)) : 0.0;
    *out_cs_l4 = (double)(sqrtl((long double)K) * sqrtl(m4));
    free(fr); free(fi);
}

/* Exact W-tricked (GB & Twins) 4th-moment stats over all n_cop^2 pairs (a, b) coprime to W */
void eval_z_wtrick_all_pairs_ld_c(
    int X, int W, int K, int n_cop, const int *cop_res,
    const double *lam_z, const double *hl_unit, int skip_tw,
    double *out_gb_l1, double *out_gb_m2, double *out_gb_m4, double *out_gb_kappa, double *out_gb_csl4,
    double *out_gb_rel_l1, double *out_gb_rel_csl4,
    double *out_tw_l1, double *out_tw_m2, double *out_tw_m4, double *out_tw_csl4,
    double *out_max_pars,
    double *opt_out_res_pair0, double *opt_out_tw_pair0, int pair0_a, int pair0_b, int pair0_len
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
        long double *rerr_v = (long double *)malloc(sizeof(long double) * (size_t)K);

        #pragma omp for schedule(dynamic)
        for (int pid = 0; pid < total_pairs; pid++) {
            int ia = pid / n_cop, ib = pid % n_cop;
            int a = cop_res[ia], b = cop_res[ib];
            const long double *ar = lr_all + (size_t)ia * (size_t)L;
            const long double *ai = li_all + (size_t)ia * (size_t)L;
            const long double *br = lr_all + (size_t)ib * (size_t)L;
            const long double *bi = li_all + (size_t)ib * (size_t)L;

            if (ib <= ia || (opt_out_res_pair0 != NULL && a == pair0_a && b == pair0_b)) {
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
                    long double rerr = (conv - pred) / (pred > 1e-15L ? pred : 1.0L);
                    if (opt_out_res_pair0 != NULL && a == pair0_a && b == pair0_b && j < pair0_len) {
                        opt_out_res_pair0[j] = (double)err;
                    }
                    err_v[j] = err;
                    rerr_v[j] = rerr;
                }
                double rl1, rm2, rm4, rkap, rcsl4;
                eval_ld_1d_moments_seq(K, err_v, &out_gb_l1[pid], &out_gb_m2[pid], &out_gb_m4[pid], &out_gb_kappa[pid], &out_gb_csl4[pid], &pair_pars[pid]);
                eval_ld_1d_moments_seq(K, rerr_v, &rl1, &rm2, &rm4, &rkap, &rcsl4, &pair_pars[pid]);
                out_gb_rel_l1[pid] = rl1;
                out_gb_rel_csl4[pid] = rcsl4;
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
                        if (opt_out_tw_pair0 != NULL && a == pair0_a && b == pair0_b && h < pair0_len) opt_out_tw_pair0[h] = 0.0;
                        err_v[h] = 0.0L; continue;
                    }
                    long double conv = pr[h] * inv_L;
                    long double pred = (long double)K * (long double)hl_stripped_val_c(sh, W, hl_unit);
                    long double err = (conv - pred) / (long double)K;
                    if (opt_out_tw_pair0 != NULL && a == pair0_a && b == pair0_b && h < pair0_len) {
                        opt_out_tw_pair0[h] = (double)err;
                    }
                    err_v[h] = err;
                }
                double tkap;
                eval_ld_1d_moments_seq(K, err_v, &out_tw_l1[pid], &out_tw_m2[pid], &out_tw_m4[pid], &tkap, &out_tw_csl4[pid], &pair_pars[pid]);
            }
        }
        free(pr); free(pi); free(err_v); free(rerr_v);
        leave_x87_cw(th_cw);
    }

    double max_pars = 0.0;
    for (int ia = 0; ia < n_cop; ia++) {
        int a = cop_res[ia];
        for (int ib = ia + 1; ib < n_cop; ib++) {
            int b = cop_res[ib];
            int pid = ia * n_cop + ib;
            if (!(opt_out_res_pair0 != NULL && a == pair0_a && b == pair0_b)) {
                int sym_pid = ib * n_cop + ia;
                out_gb_l1[pid] = out_gb_l1[sym_pid];
                out_gb_m2[pid] = out_gb_m2[sym_pid];
                out_gb_m4[pid] = out_gb_m4[sym_pid];
                out_gb_kappa[pid] = out_gb_kappa[sym_pid];
                out_gb_csl4[pid] = out_gb_csl4[sym_pid];
                out_gb_rel_l1[pid] = out_gb_rel_l1[sym_pid];
                out_gb_rel_csl4[pid] = out_gb_rel_csl4[sym_pid];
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

/* ------------------ Red-Team Kurtosis-Spike Fakes (F_3[T] & Z) ------------------ */

/* Evaluate M2, U^2^4, M4, CS_L4, L1 for F_3[T] candidate r(h) = alpha*r_true(h) + sqrt(u)*spk(h) + sqrt(v)*phi(h) */
void eval_f3_kurtfake_cand_c(
    int n, double alpha, double u, double v, int xi_star,
    const double *r_true, double *out_vec, double *out_metrics
) {
    /*
     * out_metrics[0..6]: M2, u2_4, M4, kappa, CS_L4, l1, pars_err
     */
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double inv_M = 1.0L / (long double)M;
    long double su = sqrtl(u > 0.0 ? (long double)u : 0.0L);
    long double sv = sqrtl(v > 0.0 ? (long double)v : 0.0L);
    long double al = (long double)alpha;

    int digs_x[16];
    int tx = xi_star;
    for (int d = 0; d < n; d++) { digs_x[d] = tx % 3; tx /= 3; }

    long double *cr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *ci = (long double *)calloc((size_t)M, sizeof(long double));
    long double *fr = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *fi = (long double *)calloc((size_t)M, sizeof(long double));

    long double m2 = 0.0L, m4 = 0.0L;
    for (int h = 0; h < M; h++) {
        int dot = 0, th = h;
        for (int d = 0; d < n; d++) { dot += (th % 3) * digs_x[d]; th /= 3; }
        dot %= 3;
        long double phi = (dot == 0) ? 2.0L : -1.0L;
        long double spk = 0.0L;
        if (h == 1 || h == 4) spk = 1.0L;
        else if (h == 2 || h == 5) spk = -1.0L;
        long double val = al * (long double)r_true[h] + su * spk + sv * phi;
        if (out_vec) out_vec[h] = (double)val;
        long double v2 = val * val;
        m2 += v2;
        m4 += v2 * v2;
        cr[h] = val;
        fr[h] = v2;
    }
    m2 *= inv_M;
    m4 *= inv_M;

    fft3_ld_raw(cr, ci, n, 1);
    fft3_ld_raw(fr, fi, n, -1);

    long double u2_4 = 0.0L, l1 = 0.0L, l2_fou = 0.0L;
    for (int i = 0; i < M; i++) {
        long double xr = cr[i] * inv_M, xi = ci[i] * inv_M;
        long double a2 = xr * xr + xi * xi;
        u2_4 += a2 * a2;
        long double fgr = fr[i] * inv_M, fgi = fi[i] * inv_M;
        long double fa2 = fgr * fgr + fgi * fgi;
        l1 += sqrtl(fa2);
        l2_fou += fa2;
    }

    out_metrics[0] = (double)m2;
    out_metrics[1] = (double)u2_4;
    out_metrics[2] = (double)m4;
    out_metrics[3] = (m2 > 0.0L) ? (double)(m4 / (m2 * m2)) : 0.0;
    out_metrics[4] = (double)(sqrtl((long double)M) * sqrtl(m4));
    out_metrics[5] = (double)l1;
    out_metrics[6] = (double)fabsl(m4 - l2_fou);

    free(cr); free(ci); free(fr); free(fi);
    leave_x87_cw(oldcw);
}

/* Build mod-30 mean/var & global E4^Z matched Z_M4_KurtosisSpike_Fake on [X, 2X) */
void build_z_m4_kurtfake_c(int X, const double *r_true, double *out_fake, double *out_stats) {
    /*
     * out_stats[0..8]: max_dm30, max_de30, dE4, M2, M4, kappa, CS_L4, l1, pars_err
     */
    unsigned short oldcw = enter_x87_pc64();
    double m_t[30] = {0}, e_t[30] = {0}, m_q[30] = {0}, e_q[30] = {0};
    int cnt[30] = {0};
    double *qraw = (double *)calloc((size_t)X, sizeof(double));
    for (int k = 0; k < X; k++) {
        int r = k % 30;
        int idx = k / 30;
        /* Localized 4-point alternating outlier spike in each mod-30 residue class */
        double qv = 0.0;
        if (idx == 7) qv = 1.0;
        else if (idx == 8) qv = -1.0;
        else if (idx == 19) qv = 1.0;
        else if (idx == 20) qv = -1.0;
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

    long double inv_X = 1.0L / (long double)X;
    long double *fr = (long double *)malloc(sizeof(long double) * (size_t)X);
    long double *fi = (long double *)calloc((size_t)X, sizeof(long double));
    double m_f[30] = {0}, e_f[30] = {0};
    long double m2 = 0.0L, m4 = 0.0L;
    for (int k = 0; k < X; k++) {
        int r = k % 30;
        double v = mean_t[r] + scale[r] * (qraw[k] - mean_q[r]);
        out_fake[k] = v;
        m_f[r] += v;
        e_f[r] += v * v;
        long double lv = (long double)v;
        long double v2 = lv * lv;
        m2 += v2;
        m4 += v2 * v2;
        fr[k] = v2;
    }
    m2 *= inv_X;
    m4 *= inv_X;

    double max_dm = 0.0, max_de = 0.0, e4_t = 0.0, e4_f = 0.0;
    for (int r = 0; r < 30; r++) {
        double c = (double)cnt[r];
        double dm = fabs(m_f[r] / c - mean_t[r]);
        double de = fabs(e_f[r] / c - e_t[r] / c);
        if (dm > max_dm) max_dm = dm;
        if (de > max_de) max_de = de;
        e4_t += e_t[r]; e4_f += e_f[r];
    }

    fft2_ld_raw(fr, fi, X, 1);
    long double l1 = 0.0L, l2_fou = 0.0L;
    for (int g = 0; g < X; g++) {
        long double gr = fr[g] * inv_X, gi = fi[g] * inv_X;
        long double a2 = gr * gr + gi * gi;
        l1 += sqrtl(a2);
        l2_fou += a2;
    }

    out_stats[0] = max_dm;
    out_stats[1] = max_de;
    out_stats[2] = fabs(e4_t - e4_f) / (double)X;
    out_stats[3] = (double)m2;
    out_stats[4] = (double)m4;
    out_stats[5] = (m2 > 0.0L) ? (double)(m4 / (m2 * m2)) : 0.0;
    out_stats[6] = (double)(sqrtl((long double)X) * sqrtl(m4));
    out_stats[7] = (double)l1;
    out_stats[8] = (double)fabsl(m4 - l2_fou);

    free(qraw); free(fr); free(fi);
    leave_x87_cw(oldcw);
}
"""


class CEngine:
    """Compiled C99 + OpenMP + AVX2 engine for F_3[T] & Z 4th-moment Cauchy-Schwarz audits."""

    def __init__(self, max_n: int = 12, max_z: int = 1048576) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._dll_dirs: list[Any] = []
        c_path = os.path.join(self._tmpdir.name, "f3_z_exp85.c")
        dll_name = "f3_z_exp85.dll" if os.name == "nt" else "f3_z_exp85.so"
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
        lib.fft2_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.farey_dissect_all.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip]
        lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_int, c_i8p, c_dp]
        lib.compute_f3_convs_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.compute_f3_prime_convs_c.argtypes = [ctypes.c_int, c_i8p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.compute_f3_rmin_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp]
        lib.compute_lam_min_u2_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp, c_dp]
        lib.analyze_f3_4th_moment_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_ip,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip,
        ]
        lib.bruteforce_f3_4cycle_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]

        lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_hl_c.restype = ctypes.c_double
        lib.build_z_euler_series_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u8p, c_dp]
        lib.compute_z_gb_and_twins_fft_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.eval_z_grid_stats_ld_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.eval_z_voff_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_dp]
        lib.eval_z_wtrick_all_pairs_ld_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.eval_f3_kurtfake_cand_c.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, c_dp, c_dp, c_dp,
        ]
        lib.build_z_m4_kurtfake_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]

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

    def analyze_f3_4th_moment(self, n: int, val_space_c: Any, keep_arrays: bool = False, need_4cycle: bool = True) -> dict[str, Any]:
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
        assert pars_f < 1e-18, (n, pars_f)
        assert pars_c < 1e-18, (n, pars_c)
        m2 = float(st[0])
        m4 = float(st[1])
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
            "u2_bound": (float(M) ** 2) * float(st[8]),
            "shell_m2": [float(sh_m2[d]) for d in range(m_far + 1)],
            "shell_b0": [float(sh_b0[d]) for d in range(m_far + 1)],
            "shell_bnz": [float(sh_bnz[d]) for d in range(m_far + 1)],
            "shell_cnt": [int(sh_cnt[d]) for d in range(m_far + 1)],
        }


# ---------------------------------------------------------------------------
# Section 1: Pure Python Helpers (F_3[T], Z Sidon, & Regression)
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


def compute_lam_min_u2(eng: CEngine, n: int, d0: int) -> dict[str, float]:
    far = eng.get_farey(n)
    lr, li = eng.get_lam_fft_c(n)
    st = (ctypes.c_double * 3)()
    eng.lib.compute_lam_min_u2_c(n, d0, far["c_deg_q"], far["c_beta_idx"], lr, li, st)
    return {"u2_4": float(st[0]), "max_lam": float(st[1]), "l2_lam": float(st[2])}


def ceil_clog3(mult: float, n: int) -> int:
    val = mult * math.log(float(n), 3.0)
    nearest = round(val)
    if abs(val - nearest) < 1e-12:
        return int(nearest)
    return math.ceil(val)


# ---------------------------------------------------------------------------
# Part 0: Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_selftests(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART 0] Ground-Truth Verification: F_3[T] & Z Sieves (<=1M), Parseval (<1e-18), 4-Cycle/8-Pt/Wick, & Sidon B_2")
    print("=" * 130)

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

    # Exact 4-cycle, Wick 3-pairing identity, & 8-point sum checks at n = 3, 4
    max_pars_f3 = 0.0
    max_4cyc_err = 0.0
    max_wick_err = 0.0
    max_8pt_err = 0.0
    for n in (3, 4):
        M = eng.pow3[n]
        cv = compute_f3_convs(eng, n)
        an = eng.analyze_f3_4th_moment(n, cv["r_err_norm"], keep_arrays=True)
        max_pars_f3 = max(max_pars_f3, an["pars_f_err"], an["pars_c_err"])
        assert an["pars_f_err"] < 1e-18 and an["pars_c_err"] < 1e-18
        assert abs(sum(an["shell_m2"]) - an["m2"]) < 1e-14
        assert sum(an["shell_cnt"]) == M
        checks_0a += 4

        cr, ci = an["c_hat"]
        bf = (ctypes.c_double * 4)()
        eng.lib.bruteforce_f3_4cycle_c(n, cr, ci, bf)
        e_4c = max(abs(float(bf[0]) - an["m4"]), abs(float(bf[1]) - an["m4_abs"]))
        e_wk = max(
            abs(float(bf[2]) - an["m4_wick"]),
            abs(float(bf[3]) - an["m4_off"]),
            abs(float(bf[2]) + float(bf[3]) - an["m4"]),
        )
        max_4cyc_err = max(max_4cyc_err, e_4c)
        max_wick_err = max(max_wick_err, e_wk)
        assert e_4c < 1e-12 and e_wk < 1e-12
        checks_0a += 2

        # Direct 8-point R_min(d0=1) verification in Python at n = 3 (M = 27)
        if n == 3:
            rmin_c = compute_f3_rmin_norm(eng, n, 1, for_twins=False)
            an_rm = eng.analyze_f3_4th_moment(n, rmin_c, keep_arrays=True)
            lu2 = compute_lam_min_u2(eng, n, 1)
            assert abs(lu2["u2_4"] - an_rm["m2"]) < 1e-12
            far = eng.get_farey(n)
            lr, li = eng.get_lam_fft_c(n)
            # Reconstruct spatial lambda_min(x) directly in Python via inverse DFT
            lam_min_py = []
            for x in range(M):
                acc = 0j
                for xi in range(M):
                    if far["c_deg_q"][xi] <= 1 and far["c_beta_idx"][xi] == 0:
                        continue
                    acc += complex(lr[xi], li[xi]) * psi_int(-dot_mod3_int(x, xi, n))
                lam_min_py.append(acc.real / M)
            # Direct 8-point sum E_h[( (1/M) sum_x lam_min(x)*lam_min(h-x) )^4]
            rmin_py = []
            for h in range(M):
                s = 0.0
                for x in range(M):
                    y = padd_int(h, (0 if x == 0 else sum(((3 - (x // (3 ** k)) % 3) % 3) * (3 ** k) for k in range(n))))
                    s += lam_min_py[x] * lam_min_py[y]
                rmin_py.append(s / M)
            m4_8pt = sum(v ** 4 for v in rmin_py) / M
            e_8pt = abs(m4_8pt - an_rm["m4"])
            max_8pt_err = max(max_8pt_err, e_8pt)
            assert e_8pt < 1e-12
            checks_0a += 2

    # 0B: Z Sieve (<= 1,048,576), C_2 / HL_unit, 2^{21} FFT2, W=6 Conv, Z/NZ 4-cycle, & Sidon B_2
    checks_0b = 0
    assert sum(eng.z_is_prime[:10001]) == 1229
    assert sum(eng.z_is_prime[:100001]) == 9592
    assert sum(eng.z_is_prime[:200001]) == 17984
    assert sum(eng.z_is_prime[:262145]) == 23000
    assert sum(eng.z_is_prime[:524289]) == 43390
    assert sum(eng.z_is_prime[:1048577]) == 82025
    assert abs(eng.c2_z - 0.66016181584686957393) < 1e-11
    checks_0b += 7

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
        checks_0b += 1

    max_hl_err = 0.0
    for n_test in (2, 6, 30, 210, 30030, 262140, 524286, 1048570):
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

    # Check Z/NZ Wick 3-pairing identity + Parseval < 1e-18 on N = 32
    N_wk = 32
    vec_wk = [math.sin(0.43 * k) + 0.35 * math.cos(0.17 * k * k) for k in range(N_wk)]
    c_vec_wk = (ctypes.c_double * N_wk)(*vec_wk)
    c_zero = (ctypes.c_double * N_wk)()
    c_out = (ctypes.c_double * N_wk)()
    c_fout = (ctypes.c_double * N_wk)()
    c_st_wk = (ctypes.c_double * 9)()
    eng.lib.eval_z_grid_stats_ld_c(
        N_wk, 1, 0, 0, 0, 1.0, 1, c_vec_wk, c_zero, c_out, c_fout, None, None, c_st_wk
    )
    assert float(c_st_wk[6]) < 1e-18
    # Verify M4_wick via brute-force paired sum in Python over Z/32Z
    import cmath
    c_py = [sum(vec_wk[k] * cmath.exp(2j * math.pi * xi * k / N_wk) for k in range(N_wk)) / N_wk for xi in range(N_wk)]
    m4_pair_py = 0.0
    for x1 in range(N_wk):
        for x2 in range(N_wk):
            for x3 in range(N_wk):
                x4 = (-x1 - x2 - x3) % N_wk
                if ((x1 + x2) % N_wk == 0) or ((x1 + x3) % N_wk == 0) or ((x1 + x4) % N_wk == 0):
                    m4_pair_py += (c_py[x1] * c_py[x2] * c_py[x3] * c_py[x4]).real
    assert abs(m4_pair_py - float(c_st_wk[8])) < 1e-12
    checks_0b += 2

    # Check W=6 (1,5) direct sum at X=16384 (K=2048)
    K_chk = 2048
    cop6 = (ctypes.c_int * 2)(1, 5)
    gbl1 = (ctypes.c_double * 4)(); gbm2 = (ctypes.c_double * 4)()
    gbm4 = (ctypes.c_double * 4)(); gbkp = (ctypes.c_double * 4)(); gbcs = (ctypes.c_double * 4)()
    gbrl1 = (ctypes.c_double * 4)(); gbrcs = (ctypes.c_double * 4)()
    twl1 = (ctypes.c_double * 4)(); twm2 = (ctypes.c_double * 4)()
    twm4 = (ctypes.c_double * 4)(); twcs = (ctypes.c_double * 4)()
    mp_w = ctypes.c_double()
    res_w15 = (ctypes.c_double * K_chk)()
    res_tw15 = (ctypes.c_double * K_chk)()
    eng.lib.eval_z_wtrick_all_pairs_ld_c(
        16384, 6, K_chk, 2, cop6, eng.z_lam, eng.z_hl_unit, 0,
        gbl1, gbm2, gbm4, gbkp, gbcs, gbrl1, gbrcs,
        twl1, twm2, twm4, twcs, ctypes.byref(mp_w),
        res_w15, res_tw15, 1, 5, K_chk,
    )
    assert float(mp_w.value) < 1e-18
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
        checks_0b += 2

    z_sets: dict[tuple[str, int], tuple[list[int], int]] = {}
    for sname, builder, m_fn, ps in [
        ("Singer", build_singer_sidon, lambda p: p * p + p + 1, [89, 127, 251]),
        ("BoseChowla", build_bose_chowla_sidon, lambda p: p * p - 1, [89, 127, 251]),
    ]:
        for p in ps:
            elts = builder(p)
            M_amb = m_fn(p)
            assert is_sidon_b2_z(elts)
            assert all(1 <= e <= M_amb for e in elts)
            z_sets[(sname, p)] = (elts, M_amb)
            checks_0b += 1

    print(
        f"  [0A] F_3[T] Sieve/DFT3 (max={max_dft3_err:.2e}), S_3 (max={max_ss_err:.2e}), "
        f"Parseval (max={max_pars_f3:.2e}<1e-18), 4-Cycle/8-Pt/Wick (max={max(max_4cyc_err, max_wick_err, max_8pt_err):.2e})\n"
        f"  [0B] Z Sieve<=1,048,576 (pi=82,025, C2={eng.c2_z:.12f}, HL max={max_hl_err:.2e}), "
        f"2^21 FFT2 & W=6 Conv (max={max_z_conv_err:.2e}, Pars={mp_w.value:.2e}<1e-18)\n"
        f"  Total Part 0 checks = {checks_0a + checks_0b:,} (0 mismatches) in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {"checks": checks_0a + checks_0b, "z_sets": z_sets, "z_cache": p0_z_cache}


# ---------------------------------------------------------------------------
# Part A: F_3[T] 4th-Moment CS Closure, Kurtosis, 4-Cycle/U^2, & Farey Shells
# ---------------------------------------------------------------------------

def run_part_a_4th_moment(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART A] F_3[T] Exact 4th-Moment Cauchy-Schwarz Closure, Kurtosis, 4-Cycle/U^2, & Farey Shell/Prime-Power Audit (n = 7..12)")
    print("=" * 130)

    ns_all = [7, 8, 9, 10, 11, 12]
    log_ns = [math.log(float(n)) for n in ns_all]
    flt_ns = [float(n) for n in ns_all]

    convs_by_n: dict[int, dict[str, Any]] = {}
    an_by_type: dict[str, dict[int, dict[str, Any]]] = {
        "GB R_err": {},
        "Tw T_err": {},
        "C_2_nz": {},
        "Rmin(1.5lg3)": {},
        "Rmin(2.0lg3)": {},
        "Rmin(n/3)": {},
    }
    lam_u2_by_type: dict[str, dict[int, dict[str, float]]] = {
        "GB R_err": {},
        "Rmin(1.5lg3)": {},
        "Rmin(2.0lg3)": {},
        "Rmin(n/3)": {},
    }
    prime_audit: dict[int, dict[str, Any]] = {}

    for n in ns_all:
        cv = compute_f3_convs(eng, n)
        convs_by_n[n] = cv

        d15 = ceil_clog3(1.5, n)
        d20 = ceil_clog3(2.0, n)
        d3 = n // 3

        rm15 = compute_f3_rmin_norm(eng, n, d15, for_twins=False)
        rm20 = compute_f3_rmin_norm(eng, n, d20, for_twins=False)
        rmd3 = rm15 if d3 == d15 else compute_f3_rmin_norm(eng, n, d3, for_twins=False)

        an_by_type["GB R_err"][n] = eng.analyze_f3_4th_moment(n, cv["r_err_norm"], keep_arrays=True, need_4cycle=True)
        an_by_type["Tw T_err"][n] = eng.analyze_f3_4th_moment(n, cv["t_err_norm"], keep_arrays=False, need_4cycle=False)
        an_by_type["C_2_nz"][n] = eng.analyze_f3_4th_moment(n, cv["c2_nz_norm"], keep_arrays=False, need_4cycle=False)
        an_rm15 = eng.analyze_f3_4th_moment(n, rm15, keep_arrays=False, need_4cycle=True)
        an_by_type["Rmin(1.5lg3)"][n] = an_rm15
        an_by_type["Rmin(2.0lg3)"][n] = eng.analyze_f3_4th_moment(n, rm20, keep_arrays=False, need_4cycle=True)
        an_by_type["Rmin(n/3)"][n] = an_rm15 if d3 == d15 else eng.analyze_f3_4th_moment(n, rmd3, keep_arrays=False, need_4cycle=True)

        lam_u2_by_type["GB R_err"][n] = compute_lam_min_u2(eng, n, -1)
        lu2_15 = compute_lam_min_u2(eng, n, d15)
        lam_u2_by_type["Rmin(1.5lg3)"][n] = lu2_15
        lam_u2_by_type["Rmin(2.0lg3)"][n] = compute_lam_min_u2(eng, n, d20)
        lam_u2_by_type["Rmin(n/3)"][n] = lu2_15 if d3 == d15 else compute_lam_min_u2(eng, n, d3)

        # Prime-power vs primes-only audit
        M = eng.pow3[n]
        rerr_p = (ctypes.c_double * M)()
        rerr_pa = (ctypes.c_double * M)()
        rpp_diff = (ctypes.c_double * M)()
        mu_p = ctypes.c_double()
        eng.lib.compute_f3_prime_convs_c(
            n, eng.is_irred, cv["r_gb_norm"], eng.get_ss_gb_c(n),
            rerr_p, rerr_pa, rpp_diff, ctypes.byref(mu_p),
        )
        prime_audit[n] = {
            "mu_prime": float(mu_p.value),
            "rerr_prime": eng.analyze_f3_4th_moment(n, rerr_p, keep_arrays=False, need_4cycle=False),
            "rerr_prime_adj": eng.analyze_f3_4th_moment(n, rerr_pa, keep_arrays=False, need_4cycle=False),
            "pp_diff": eng.analyze_f3_4th_moment(n, rpp_diff, keep_arrays=False, need_4cycle=False),
        }

    # A1a: Exact 4th-moment CS bound & kurtosis table across all 6 families
    print("  [A1a] Exact F_3[T] 4th-Moment CS Closure Bound CS_L4 = 3^{n/2}*sqrt(M4) vs ||f_err^||_1 & Kurtosis (n = 7..12):")
    print(
        f"    {'n':>2s} {'Family':13s} {'d0':>2s} | {'M2=E[r^2]':>11s} {'M4=E[r^4]':>11s} {'kappa':>7s} | "
        f"{'CS_L4':>9s} {'||f^||_1':>9s} {'CS/L1':>6s} {'ParsErr':>9s}"
    )
    print("    " + "-" * 102)
    for n in ns_all:
        d15 = ceil_clog3(1.5, n)
        d20 = ceil_clog3(2.0, n)
        d3 = n // 3
        for fam, d0_str in [
            ("GB R_err", "-"),
            ("Tw T_err", "-"),
            ("C_2_nz", "-"),
            ("Rmin(1.5lg3)", str(d15)),
            ("Rmin(2.0lg3)", str(min(d20, n // 2)) + ("*" if d20 > n // 2 else "")),
            ("Rmin(n/3)", str(d3)),
        ]:
            st = an_by_type[fam][n]
            print(
                f"    {n:2d} {fam:13s} {d0_str:>2s} | {st['m2']:11.4e} {st['m4']:11.4e} {st['kappa']:7.3f} | "
                f"{st['cs_l4']:9.5f} {st['l1']:9.5f} {st['cs_ratio']:6.3f} {st['pars_f_err']:9.2e}"
            )
        print("    " + "-" * 102)
    print("    (*Note: at n=7, ceil(2*log_3 7)=4 saturates Farey cutoff floor(7/2)=3, so d0_eff=3.)")

    print("\n  [A1a-Slopes] F_3[T] Scaling Exponents (n = 7..12):")
    for fam in ["GB R_err", "Tw T_err", "C_2_nz", "Rmin(1.5lg3)", "Rmin(2.0lg3)", "Rmin(n/3)"]:
        print(f"    -- {fam} --")
        for metric_lbl, key in [
            ("M2 = E[r^2]", "m2"),
            ("M4 = E[r^4]", "m4"),
            ("kappa = M4/M2^2", "kappa"),
            ("CS_L4 = 3^{n/2}*sqrt(M4)", "cs_l4"),
            ("||f^||_1", "l1"),
            ("Ratio CS_L4 / ||f^||_1", "cs_ratio"),
        ]:
            vs = [an_by_type[fam][n][key] for n in ns_all]
            s_log = ols_slope(log_ns, [math.log(v) for v in vs])
            s_lin = ols_slope(flt_ns, [math.log(v) for v in vs])
            print(
                f"      {metric_lbl:26s}: log/log_n={s_log:+7.3f} | 3-exp={s_lin/math.log(3):+8.4f} | "
                f"{vs[0]:.5g} -> {vs[-1]:.5g}"
            )

    # A1b: Compare M4 against 4-cycle 8-point sum / Wick pairing / Hausdorff-Young / U^2 bounds
    print("\n  [A1b] M4 vs 4-Cycle Frequency-Space 8-Point Sum, Wick Pairing, Hausdorff-Young ||c||_{4/3}^4, & U^2 Bounds:")
    print(
        f"    {'n':>2s} {'Family':13s} | {'M4(exact)':>10s} {'M4_Wick':>10s} {'|off|/M4':>8s} {'M4_abs':>10s} | "
        f"{'||c||_4/3^4':>11s} {'||r||_U2^4':>10s} {'3^{2n}U2^4':>10s} {'||Lam||_U2^8':>12s}"
    )
    print("    " + "-" * 124)
    for n in ns_all:
        for fam in ["GB R_err", "Rmin(1.5lg3)", "Rmin(2.0lg3)", "Rmin(n/3)"]:
            st = an_by_type[fam][n]
            lu2 = lam_u2_by_type[fam][n]
            off_frac = abs(st["m4_off"]) / st["m4"] if st["m4"] > 0 else 0.0
            lam_u2_8 = lu2["u2_4"] ** 2
            print(
                f"    {n:2d} {fam:13s} | {st['m4']:10.3e} {st['m4_wick']:10.3e} {off_frac:8.4f} {st['m4_abs']:10.3e} | "
                f"{st['c_l43_pow4']:11.3e} {st['c_l4_pow4']:10.3e} {st['u2_bound']:10.3e} {lam_u2_8:12.3e}"
            )
        print("    " + "-" * 124)

    # A2: Why M2 decays 3^{-0.7169 n} instead of 3^{-n}: Prime Powers vs Primes-Only & Exact Farey Shells
    print("\n  [A2a] Prime-Power Remainder (Lambda - Lambda_prime) vs Primes-Only R_GB^{prime} (n = 7..12):")
    print(
        f"    {'n':>2s} {'mu_prime':>9s} | {'M2(Lam)':>10s} {'M2(Prm)':>10s} {'M2(PAdj)':>10s} {'M2(PPdiff)':>10s} | "
        f"{'CS_L4(Lam)':>10s} {'CS_L4(Prm)':>10s} {'L1(Lam)':>8s} {'L1(Prm)':>8s}"
    )
    print("    " + "-" * 116)
    for n in ns_all:
        pa_n = prime_audit[n]
        r_lam = an_by_type["GB R_err"][n]
        r_prm = pa_n["rerr_prime"]
        r_pad = pa_n["rerr_prime_adj"]
        r_pp = pa_n["pp_diff"]
        print(
            f"    {n:2d} {pa_n['mu_prime']:9.6f} | {r_lam['m2']:10.4e} {r_prm['m2']:10.4e} {r_pad['m2']:10.4e} {r_pp['m2']:10.4e} | "
            f"{r_lam['cs_l4']:10.5f} {r_prm['cs_l4']:10.5f} {r_lam['l1']:8.5f} {r_prm['l1']:8.5f}"
        )
    for lbl, vals in [
        ("M2(R_err^Lambda)", [an_by_type["GB R_err"][n]["m2"] for n in ns_all]),
        ("M2(R_err^Prime)", [prime_audit[n]["rerr_prime"]["m2"] for n in ns_all]),
        ("M2(R_err^PrimeAdj)", [prime_audit[n]["rerr_prime_adj"]["m2"] for n in ns_all]),
        ("M2(PP_diff = Lam-Prm)", [prime_audit[n]["pp_diff"]["m2"] for n in ns_all]),
    ]:
        s_lin = ols_slope(flt_ns, [math.log(v) for v in vals])
        print(f"    Slope ({lbl:24s}, n=7..12): 3-exp = {s_lin/math.log(3):+8.4f} | {vals[0]:.4e} -> {vals[-1]:.4e}")

    print("\n  [A2b] Exact Farey Shell Breakdown of M2 = sum_xi |c_err(xi)|^2 across d_Q(xi) = 0 .. floor(n/2):")
    print(f"    {'n':>2s} | {'d_Q':>3s} {'cnt(d)':>7s} {'M2(d)':>11s} {'%M2':>7s} {'b0_M2%':>7s} {'bnz_M2%':>8s} {'mean|c|^2':>11s} | {'Prim%M2':>8s}")
    print("    " + "-" * 86)
    shell_summary: dict[int, dict[str, float]] = {}
    for n in ns_all:
        st = an_by_type["GB R_err"][n]
        stp = prime_audit[n]["rerr_prime"]
        m_far = n // 2
        m2_tot = st["m2"]
        m2p_tot = stp["m2"]
        for d in range(m_far + 1):
            m2_d = st["shell_m2"][d]
            cnt_d = st["shell_cnt"][d]
            pct_d = 100.0 * m2_d / m2_tot
            b0_pct = 100.0 * st["shell_b0"][d] / m2_d if m2_d > 0 else 0.0
            bnz_pct = 100.0 * st["shell_bnz"][d] / m2_d if m2_d > 0 else 0.0
            mean_c2 = m2_d / cnt_d if cnt_d > 0 else 0.0
            prim_pct = 100.0 * stp["shell_m2"][d] / m2p_tot
            print(
                f"    {n:2d} | {d:3d} {cnt_d:7d} {m2_d:11.4e} {pct_d:6.2f}% {b0_pct:6.2f}% {bnz_pct:7.2f}% {mean_c2:11.4e} | {prim_pct:7.2f}%"
            )
        print("    " + "-" * 86)
        shell_summary[n] = {
            "m2_top": st["shell_m2"][m_far],
            "m2_topm1": st["shell_m2"][m_far - 1],
            "m2_le_d3": sum(st["shell_m2"][: n // 3 + 1]),
            "m2_gt_d3": sum(st["shell_m2"][n // 3 + 1:]),
            "top_frac": st["shell_m2"][m_far] / m2_tot,
        }
    for lbl, key in [
        ("M2(d_Q = floor(n/2))", "m2_top"),
        ("M2(d_Q = floor(n/2) - 1)", "m2_topm1"),
        ("M2(d_Q <= floor(n/3))", "m2_le_d3"),
        ("M2(d_Q > floor(n/3))", "m2_gt_d3"),
    ]:
        vs = [shell_summary[n][key] for n in ns_all]
        s_lin = ols_slope(flt_ns, [math.log(v) for v in vs])
        print(f"    Shell Slope ({lbl:24s}, n=7..12): 3-exp = {s_lin/math.log(3):+8.4f} | {vs[0]:.4e} -> {vs[-1]:.4e}")
    m2_scaled = [an_by_type["GB R_err"][n]["m2"] * float(eng.pow3[n]) for n in ns_all]
    m2_over_n3 = [m2_scaled[i] / (float(ns_all[i]) ** 3) for i in range(len(ns_all))]
    c2_scaled = [an_by_type["C_2_nz"][n]["m2"] * float(eng.pow3[n]) for n in ns_all]
    print(
        f"    Rescaled M2*3^n / n^3 (GB R_err): [{', '.join(f'{v:.5f}' for v in m2_over_n3)}] "
        f"(log(M2*3^n)/log_n = {ols_slope(log_ns, [math.log(v) for v in m2_scaled]):+.3f} vs C_2_nz M2*3^n = [{', '.join(f'{v:.3f}' for v in c2_scaled)}])"
    )

    print(f"\n  Part A completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "convs_by_n": convs_by_n,
        "an_by_type": an_by_type,
        "lam_u2_by_type": lam_u2_by_type,
        "prime_audit": prime_audit,
        "shell_summary": shell_summary,
    }


# ---------------------------------------------------------------------------
# Part B: Z (X=16k..524k) & W-Tricked (W=6, 30) 4th-Moment CS & Step-6 Ledger
# ---------------------------------------------------------------------------

def eval_z_series_ld(
    eng: CEngine, X: int, mode: str, Q0: int, rgb_arr: Any, t2_arr: Any
) -> dict[str, Any]:
    Xh = X // 2
    s_gb_all = (ctypes.c_double * X)()
    s_gb_ev = (ctypes.c_double * Xh)()
    s_tw_all = (ctypes.c_double * X)()

    if mode == "HL":
        ctypes.memmove(s_gb_all, ctypes.byref(eng.z_hl_unit, X * ctypes.sizeof(ctypes.c_double)), X * ctypes.sizeof(ctypes.c_double))
        for k in range(Xh):
            s_gb_ev[k] = eng.z_hl_unit[X + 2 * k]
        ctypes.memmove(s_tw_all, eng.z_hl_unit, X * ctypes.sizeof(ctypes.c_double))
    elif mode == "Euler":
        eng.lib.build_z_euler_series_c(X, X, 1, Q0, eng.z_is_prime, s_gb_all)
        eng.lib.build_z_euler_series_c(X, Xh, 2, Q0, eng.z_is_prime, s_gb_ev)
        eng.lib.build_z_euler_series_c(0, X, 1, Q0, eng.z_is_prime, s_tw_all)
    else:
        raise ValueError(mode)

    def run_one(L_g: int, step_n: int, n_st: int, is_gb: int, skip0: int, conv: Any, ser: Any, keep_f: bool) -> tuple[dict[str, float], Any, Any, Any, Any]:
        res_arr = (ctypes.c_double * L_g)()
        f_arr = (ctypes.c_double * L_g)()
        fr = (ctypes.c_double * L_g)() if keep_f else None
        fi = (ctypes.c_double * L_g)() if keep_f else None
        st = (ctypes.c_double * 9)()
        eng.lib.eval_z_grid_stats_ld_c(L_g, step_n, n_st, is_gb, skip0, float(X), 0, conv, ser, res_arr, f_arr, fr, fi, st)
        pars_err = float(st[6])
        assert pars_err < 1e-18, (X, mode, L_g, pars_err)
        cs_l4 = float(st[3])
        l1 = float(st[4])
        assert cs_l4 >= l1 - 1e-12, (X, mode, L_g, cs_l4, l1)
        return {
            "n_dom": L_g,
            "m2": float(st[0]),
            "m4": float(st[1]),
            "kappa": float(st[2]),
            "cs_l4": cs_l4,
            "l1": l1,
            "cs_ratio": cs_l4 / l1 if l1 > 0.0 else 0.0,
            "max_nz": float(st[5]),
            "pars_err": pars_err,
            "u2_4": float(st[7]),
            "m4_wick": float(st[8]),
        }, res_arr, f_arr, fr, fi

    st_ga, r_ga, f_ga, fr_ga, fi_ga = run_one(X, 1, X, 1, 0, rgb_arr, s_gb_all, keep_f=(mode == "HL"))
    st_ge, r_ge, f_ge, _, _ = run_one(Xh, 2, X, 1, 0, rgb_arr, s_gb_ev, keep_f=False)
    st_ta, r_ta, _, _, _ = run_one(X, 1, 0, 0, 1, t2_arr, s_tw_all, keep_f=False)

    return {
        "gb_all": st_ga, "gb_ev": st_ge, "tw_all": st_ta,
        "r_ga": r_ga, "f_ga": (f_ga, fr_ga, fi_ga),
    }


def run_part_b_z_4th_moment(eng: CEngine, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART B] Z (X = 16,384..524,288) & W-Tricked (W = 6, 30) 4th-Moment Cauchy-Schwarz Audit, Sidon Bound, & Step-6 Ledger")
    print("=" * 130)

    Xs = [16384, 32768, 65536, 131072, 262144, 524288]
    z_cache: dict[int, tuple[Any, Any]] = {}
    hl_cache: dict[int, dict[str, Any]] = {}
    eul_cache: dict[int, dict[str, Any]] = {}
    w6_rows: dict[int, dict[str, float]] = {}
    w30_rows: dict[int, dict[str, float]] = {}

    cop6 = [a for a in range(1, 6) if math.gcd(a, 6) == 1]
    cop30 = [a for a in range(1, 30) if math.gcd(a, 30) == 1]
    c_cop6 = (ctypes.c_int * len(cop6))(*cop6)
    c_cop30 = (ctypes.c_int * len(cop30))(*cop30)

    for X in Xs:
        if X in p0.get("z_cache", {}):
            rgb_arr, t2_arr = p0["z_cache"][X]
        else:
            rgb_arr = (ctypes.c_double * X)()
            t2_arr = (ctypes.c_double * X)()
            eng.lib.compute_z_gb_and_twins_fft_c(X, eng.z_lam, rgb_arr, t2_arr)
        z_cache[X] = (rgb_arr, t2_arr)

        q0 = math.floor(X ** (1.0 / 3.0))
        while (q0 + 1) ** 3 <= X:
            q0 += 1
        while q0 ** 3 > X:
            q0 -= 1

        hl_cache[X] = eval_z_series_ld(eng, X, "HL", 0, rgb_arr, t2_arr)
        eul_cache[X] = eval_z_series_ld(eng, X, "Euler", q0, rgb_arr, t2_arr)

        K6 = 1 << int(math.floor(math.log2(X / 6)))
        K30 = 1 << int(math.floor(math.log2(X / 30)))
        n6 = len(cop6) * len(cop6)
        n30 = len(cop30) * len(cop30)

        gbl1_6 = (ctypes.c_double * n6)(); gbm2_6 = (ctypes.c_double * n6)()
        gbm4_6 = (ctypes.c_double * n6)(); gbkp_6 = (ctypes.c_double * n6)(); gbcs_6 = (ctypes.c_double * n6)()
        gbrl1_6 = (ctypes.c_double * n6)(); gbrcs_6 = (ctypes.c_double * n6)()
        twl1_6 = (ctypes.c_double * n6)(); twm2_6 = (ctypes.c_double * n6)()
        twm4_6 = (ctypes.c_double * n6)(); twcs_6 = (ctypes.c_double * n6)()
        mp6 = ctypes.c_double()
        eng.lib.eval_z_wtrick_all_pairs_ld_c(
            X, 6, K6, len(cop6), c_cop6, eng.z_lam, eng.z_hl_unit, 1,
            gbl1_6, gbm2_6, gbm4_6, gbkp_6, gbcs_6, gbrl1_6, gbrcs_6,
            twl1_6, twm2_6, twm4_6, twcs_6, ctypes.byref(mp6), None, None, -1, -1, 0,
        )
        assert float(mp6.value) < 1e-18, (X, float(mp6.value))

        gbl1_30 = (ctypes.c_double * n30)(); gbm2_30 = (ctypes.c_double * n30)()
        gbm4_30 = (ctypes.c_double * n30)(); gbkp_30 = (ctypes.c_double * n30)(); gbcs_30 = (ctypes.c_double * n30)()
        gbrl1_30 = (ctypes.c_double * n30)(); gbrcs_30 = (ctypes.c_double * n30)()
        twl1_30 = (ctypes.c_double * n30)(); twm2_30 = (ctypes.c_double * n30)()
        twm4_30 = (ctypes.c_double * n30)(); twcs_30 = (ctypes.c_double * n30)()
        mp30 = ctypes.c_double()
        eng.lib.eval_z_wtrick_all_pairs_ld_c(
            X, 30, K30, len(cop30), c_cop30, eng.z_lam, eng.z_hl_unit, 1,
            gbl1_30, gbm2_30, gbm4_30, gbkp_30, gbcs_30, gbrl1_30, gbrcs_30,
            twl1_30, twm2_30, twm4_30, twcs_30, ctypes.byref(mp30), None, None, -1, -1, 0,
        )
        assert float(mp30.value) < 1e-18, (X, float(mp30.value))

        w6_rows[X] = {
            "K": K6,
            "m2_15": float(gbm2_6[1]), "m4_15": float(gbm4_6[1]), "kappa_15": float(gbkp_6[1]),
            "cs_15": float(gbcs_6[1]), "l1_15": float(gbl1_6[1]),
            "mean_m2": sum(gbm2_6[i] for i in range(n6)) / n6,
            "mean_m4": sum(gbm4_6[i] for i in range(n6)) / n6,
            "mean_kappa": sum(gbkp_6[i] for i in range(n6)) / n6,
            "mean_cs": sum(gbcs_6[i] for i in range(n6)) / n6,
            "mean_l1": sum(gbl1_6[i] for i in range(n6)) / n6,
            "rel_mean_l1": sum(gbrl1_6[i] for i in range(n6)) / n6,
            "rel_mean_cs": sum(gbrcs_6[i] for i in range(n6)) / n6,
            "pars": float(mp6.value),
        }
        w30_rows[X] = {
            "K": K30,
            "m2_129": float(gbm2_30[7]), "m4_129": float(gbm4_30[7]), "kappa_129": float(gbkp_30[7]),
            "cs_129": float(gbcs_30[7]), "l1_129": float(gbl1_30[7]),
            "mean_m2": sum(gbm2_30[i] for i in range(n30)) / n30,
            "mean_m4": sum(gbm4_30[i] for i in range(n30)) / n30,
            "mean_kappa": sum(gbkp_30[i] for i in range(n30)) / n30,
            "mean_cs": sum(gbcs_30[i] for i in range(n30)) / n30,
            "mean_l1": sum(gbl1_30[i] for i in range(n30)) / n30,
            "rel_mean_l1": sum(gbrl1_30[i] for i in range(n30)) / n30,
            "rel_mean_cs": sum(gbrcs_30[i] for i in range(n30)) / n30,
            "pars": float(mp30.value),
        }

    # B1a: Full table across all requested Z families
    print("  [B1a] Exact Z 4th-Moment CS Closure Bound CS_L4^Z = N_dom^{1/2}*sqrt(M4^Z) vs ||f_err^{Z,^}||_1 (Parseval < 1e-18):")
    print(
        f"    {'X':>6s} {'Family':17s} {'N_dom':>6s} | {'M2^Z':>11s} {'M4^Z':>11s} {'kappa^Z':>7s} | "
        f"{'CS_L4^Z':>9s} {'||f^||_1':>9s} {'CS/L1':>6s} {'ParsErr':>9s}"
    )
    print("    " + "-" * 108)
    for X in Xs:
        r6 = w6_rows[X]; r30 = w30_rows[X]
        rows = [
            ("GB_all (HL)", hl_cache[X]["gb_all"]),
            ("GB_ev (HL)", hl_cache[X]["gb_ev"]),
            ("Tw_all (HL)", hl_cache[X]["tw_all"]),
            ("Euler (p<=X^1/3)", eul_cache[X]["gb_all"]),
            ("W=6 (1,5)", {
                "n_dom": r6["K"], "m2": r6["m2_15"], "m4": r6["m4_15"], "kappa": r6["kappa_15"],
                "cs_l4": r6["cs_15"], "l1": r6["l1_15"], "pars_err": r6["pars"],
            }),
            ("W=6 Mean4", {
                "n_dom": r6["K"], "m2": r6["mean_m2"], "m4": r6["mean_m4"], "kappa": r6["mean_kappa"],
                "cs_l4": r6["mean_cs"], "l1": r6["mean_l1"], "pars_err": r6["pars"],
            }),
            ("W=30 (1,29)", {
                "n_dom": r30["K"], "m2": r30["m2_129"], "m4": r30["m4_129"], "kappa": r30["kappa_129"],
                "cs_l4": r30["cs_129"], "l1": r30["l1_129"], "pars_err": r30["pars"],
            }),
            ("W=30 Mean64", {
                "n_dom": r30["K"], "m2": r30["mean_m2"], "m4": r30["mean_m4"], "kappa": r30["mean_kappa"],
                "cs_l4": r30["mean_cs"], "l1": r30["mean_l1"], "pars_err": r30["pars"],
            }),
        ]
        for fname, d in rows:
            rat = d["cs_l4"] / d["l1"] if d["l1"] > 0 else 0.0
            print(
                f"    {X:6d} {fname:17s} {int(d['n_dom']):6d} | {d['m2']:11.4e} {d['m4']:11.4e} {d['kappa']:7.3f} | "
                f"{d['cs_l4']:9.5f} {d['l1']:9.5f} {rat:6.3f} {d['pars_err']:9.2e}"
            )
        print("    " + "-" * 108)

    log_xs = [math.log(float(X)) for X in Xs]
    print("\n  [B1a-Slopes] Z Scaling Exponents log/log_X (16,384 .. 524,288):")
    slope_series = [
        ("GB_all M2^Z", [hl_cache[X]["gb_all"]["m2"] for X in Xs]),
        ("GB_all M4^Z", [hl_cache[X]["gb_all"]["m4"] for X in Xs]),
        ("GB_all kappa^Z", [hl_cache[X]["gb_all"]["kappa"] for X in Xs]),
        ("GB_all CS_L4^Z", [hl_cache[X]["gb_all"]["cs_l4"] for X in Xs]),
        ("GB_all ||f_err^||_1", [hl_cache[X]["gb_all"]["l1"] for X in Xs]),
        ("GB_ev CS_L4^Z", [hl_cache[X]["gb_ev"]["cs_l4"] for X in Xs]),
        ("GB_ev ||f_err^||_1", [hl_cache[X]["gb_ev"]["l1"] for X in Xs]),
        ("Tw_all CS_L4^Z", [hl_cache[X]["tw_all"]["cs_l4"] for X in Xs]),
        ("Tw_all ||t_err^||_1", [hl_cache[X]["tw_all"]["l1"] for X in Xs]),
        ("Euler CS_L4^Z", [eul_cache[X]["gb_all"]["cs_l4"] for X in Xs]),
        ("Euler ||f_err^||_1", [eul_cache[X]["gb_all"]["l1"] for X in Xs]),
        ("W=6 (1,5) CS_L4^Z", [w6_rows[X]["cs_15"] for X in Xs]),
        ("W=6 (1,5) ||f^||_1", [w6_rows[X]["l1_15"] for X in Xs]),
        ("W=6 Mean4 CS_L4^Z", [w6_rows[X]["mean_cs"] for X in Xs]),
        ("W=6 Mean4 ||f^||_1", [w6_rows[X]["mean_l1"] for X in Xs]),
        ("W=6 RelMean4 CS_L4^Z", [w6_rows[X]["rel_mean_cs"] for X in Xs]),
        ("W=6 RelMean4 ||f^||_1", [w6_rows[X]["rel_mean_l1"] for X in Xs]),
        ("W=30 (1,29) CS_L4^Z", [w30_rows[X]["cs_129"] for X in Xs]),
        ("W=30 (1,29) ||f^||_1", [w30_rows[X]["l1_129"] for X in Xs]),
        ("W=30 Mean64 CS_L4^Z", [w30_rows[X]["mean_cs"] for X in Xs]),
        ("W=30 Mean64 ||f^||_1", [w30_rows[X]["mean_l1"] for X in Xs]),
        ("W=30 RelMean64 CS_L4^Z", [w30_rows[X]["rel_mean_cs"] for X in Xs]),
        ("W=30 RelMean64 ||f^||_1", [w30_rows[X]["rel_mean_l1"] for X in Xs]),
    ]
    z_slopes: dict[str, float] = {}
    for lbl, vals in slope_series:
        sl = ols_slope(log_xs, [math.log(v) for v in vals])
        z_slopes[lbl] = sl
        print(f"    {lbl:24s}: log/log_X = {sl:+7.4f} | [{', '.join(f'{v:.5g}' for v in vals)}]")

    # B1b: Sidon shift variance 4th-moment Cauchy-Schwarz bound ||w_off||_inf * CS_L4^Z
    print("\n  [B1b] Z Sidon Shift Variance 4th-Moment CS Bound ||w_off||_inf * CS_L4^Z (Singer & Bose-Chowla):")
    print(
        f"    {'X':>6s} {'Set':10s} {'p':>3s} {'|D|':>4s} {'M_amb':>6s} | {'||w_off||':>9s} "
        f"{'CS_L4^Z':>8s} {'w*CS_L4':>9s} {'w*L1_off':>9s} {'max|Voff|':>9s} {'maxVtot':>9s}"
    )
    print("    " + "-" * 108)
    z_sets = p0["z_sets"]
    sidon_rows: list[dict[str, Any]] = []
    for X in Xs:
        f_ga, fr_ga, fi_ga = hl_cache[X]["f_ga"]
        cs_ga = hl_cache[X]["gb_all"]["cs_l4"]
        ps_for_x = [89, 127] if X < 65536 else ([127, 251] if X >= 65536 else [89, 127])
        for p in ps_for_x:
            for sname in ("Singer", "BoseChowla"):
                elts, M_amb = z_sets[(sname, p)]
                if M_amb >= X:
                    continue
                sz = len(elts)
                c_elts = (ctypes.c_int * sz)(*elts)
                g_cut = max(1, X // (2 * M_amb))
                out_s = (ctypes.c_double * 6)()
                eng.lib.eval_z_voff_c(X, 0, X - M_amb, g_cut, sz, c_elts, f_ga, fr_ga, fi_ga, out_s)
                w_inf = float(out_s[0])
                w_cs = w_inf * cs_ga
                w_l1 = float(out_s[2])
                mv_off = float(out_s[3])
                mv_tot = float(out_s[5])
                assert mv_off <= w_l1 + 1e-12 <= w_cs + 1e-12, (X, sname, p, mv_off, w_l1, w_cs)
                sidon_rows.append({
                    "X": X, "sname": sname, "p": p, "sz": sz, "M_amb": M_amb,
                    "w_inf": w_inf, "w_cs": w_cs, "w_l1": w_l1, "mv_off": mv_off, "mv_tot": mv_tot,
                })
                print(
                    f"    {X:6d} {sname:10s} {p:3d} {sz:4d} {M_amb:6d} | {w_inf:9.5f} "
                    f"{cs_ga:8.5f} {w_cs:9.6f} {w_l1:9.6f} {mv_off:9.6f} {mv_tot:9.6f}"
                )

    # B2: Exact fractions.Fraction Step-6 Ledger uniting L^4 CS closure, D_{BCr}, and GM/GRH
    print("\n  [B2] Step-6 Exact fractions.Fraction Ledger: 4th-Moment Closure M4 <= N_dom^{-(1+delta)} (CS_L4 <= N_dom^{-delta/2}) + D_{BCr} / GM / GRH:")
    print(
        f"    {'Regime / Closure Entry':48s} | {'a2':>5s} {'kapExp':>6s} {'delta':>6s} {'CS_exp':>7s} | "
        f"{'F3_div':>6s} {'F3_Eff':>6s} {'Z_XExp':>6s} {'Z_log':>5s} | {'Analytic Verdict'}"
    )
    print("    " + "-" * 140)

    def l4_row(
        lbl: str, a2: Fraction, a_kap: Fraction, r_bc: int,
        z_x: Fraction, z_log: Fraction, verdict: str, force_c_log: Fraction | None = None
    ) -> tuple[str, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction, str]:
        delta = 2 * a2 - a_kap - 1
        cs_exp = -Fraction(1, 2) * delta
        c_log = force_c_log if force_c_log is not None else (Fraction(0) if delta >= 0 else Fraction(99))
        e_div = Fraction(2 * c_log, r_bc) if r_bc > 0 else Fraction(0)
        e_s196 = Fraction(6, r_bc) if r_bc > 0 else Fraction(0)
        f3_eff = max(e_div, e_s196)
        return (lbl, a2, a_kap, delta, cs_exp, e_div, f3_eff, z_x, z_log, verdict)

    a_hux = Fraction(12, 5)
    a_gm = Fraction(30, 13)
    th_hux = 1 - Fraction(2, 1) / a_hux
    th_gm = 1 - Fraction(2, 1) / a_gm
    assert th_hux == Fraction(1, 6) and th_gm == Fraction(2, 15)

    ledger = [
        l4_row("Critical L^4 Threshold (M4~N^-1) + D_BC3 / Z Hux", Fraction(1, 2), Fraction(0), 3, Fraction(1, 2) * th_hux, Fraction(0), "THRESHOLD: delta=0 -> CS_L4=O(1), F3 M>n^2, Z X^{1/12}"),
        l4_row("Critical L^4 Threshold (M4~N^-1) + D_BC4 / Z GM", Fraction(1, 2), Fraction(0), 4, Fraction(1, 2) * th_gm, Fraction(0), "THRESHOLD: delta=0 -> CS_L4=O(1), F3 M>n^{3/2}, Z X^{1/15}"),
        l4_row("Critical L^4 Threshold + D_BC6 / Z W-trick GM-B4", Fraction(1, 2), Fraction(0), 6, Fraction(1, 4) * th_gm, Fraction(0), "THRESHOLD: delta=0 -> CS_L4=O(1), F3 M>n^1, Z X^{1/30}"),
        l4_row("Critical L^4 Threshold + D_BC4 / Z GRH-B4", Fraction(1, 2), Fraction(0), 4, Fraction(0), Fraction(1), "THRESHOLD: delta=0 -> CS_L4=O(1), F3 M>n^{3/2}, Z (log X)^1"),
        l4_row("F3 Empirical M2~3^{-5/7 n}, kap=O(1) + D_BC4", Fraction(5, 7), Fraction(0), 4, Fraction(1, 2) * th_gm, Fraction(0), "POWER GAIN: delta=3/7 -> CS_L4~3^{-3/14 n}, F3 M>n^{3/2}"),
        l4_row("Z Empirical M2~X^{-7/10}, kap=O(1) + Z GM-B2", Fraction(7, 10), Fraction(0), 4, Fraction(1, 2) * th_gm, Fraction(0), "POWER GAIN: delta=2/5 -> CS_L4~X^{-1/5}, Z X^{1/15}"),
        l4_row("Ideal Sqrt Cancellation (M2~N^-1, kap=3)", Fraction(1), Fraction(0), 6, Fraction(1, 4) * th_gm, Fraction(0), "IDEAL: delta=1 -> M4~N^-2, CS_L4~N^{-1/2}, F3 M>n^1"),
        l4_row("F3 Naive ||c_err||_1^2 (~n^2) + D_BC4 (ref)", Fraction(1, 2), Fraction(0), 4, Fraction(1, 2) * th_gm, Fraction(0), "NO-CANCEL: c_log=2 => F3_div=1 < 3/2 (still n^{3/2})", force_c_log=Fraction(2)),
        l4_row("WALL: L^inf=O(1)+L^2 (no kap bound, a2=7/10)", Fraction(7, 10), Fraction(7, 10), 4, Fraction(1, 2), Fraction(0), "WALL: M4<=M2 => delta=-3/10 < 0, CS_L4~N^{+3/20} BLOWS UP!"),
        l4_row("WALL: Kurtosis Spike Fake (a2=1/2, kap~N^{1/2})", Fraction(1, 2), Fraction(1, 2), 4, Fraction(1, 2), Fraction(0), "FAILS L^4: delta=-1/2 < 0 -> CS_L4~N^{+1/4} BLOWS UP!"),
    ]
    assert ledger[0][3] == Fraction(0) and ledger[0][6] == Fraction(2) and ledger[0][7] == Fraction(1, 12)
    assert ledger[1][3] == Fraction(0) and ledger[1][6] == Fraction(3, 2) and ledger[1][7] == Fraction(1, 15)
    assert ledger[2][3] == Fraction(0) and ledger[2][6] == Fraction(1) and ledger[2][7] == Fraction(1, 30)
    assert ledger[3][3] == Fraction(0) and ledger[3][8] == Fraction(1)
    assert ledger[4][3] == Fraction(3, 7) and ledger[4][4] == Fraction(-3, 14)
    assert ledger[5][3] == Fraction(2, 5) and ledger[5][4] == Fraction(-1, 5)
    assert ledger[6][3] == Fraction(1) and ledger[6][4] == Fraction(-1, 2)
    assert ledger[7][5] == Fraction(1) and ledger[7][6] == Fraction(3, 2)
    assert ledger[8][3] == Fraction(-3, 10) and ledger[8][4] == Fraction(3, 20)
    assert ledger[9][3] == Fraction(-1, 2) and ledger[9][4] == Fraction(1, 4)

    for lbl, a2, akp, dlt, cse, edv, feff, zx, zln, verd in ledger:
        print(
            f"    {lbl:48s} | {str(a2):>5s} {str(akp):>6s} {str(dlt):>6s} {str(cse):>7s} | "
            f"{str(edv):>6s} {str(feff):>6s} {str(zx):>6s} {str(zln):>5s} | {verd}"
        )

    print(f"\n  Part B completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {
        "hl_cache": hl_cache,
        "eul_cache": eul_cache,
        "w6_rows": w6_rows,
        "w30_rows": w30_rows,
        "z_slopes": z_slopes,
        "sidon_rows": sidon_rows,
        "ledger": ledger,
    }


# ---------------------------------------------------------------------------
# Part C: Out-of-Sample Red-Team Held-Out Protocol (0 Leaks)
# ---------------------------------------------------------------------------

def solve_f3_kurtosis_spike_fake(
    eng: CEngine, n: int, r_true_c: Any, m2_target: float, u2_4_target: float, xi_star: int
) -> dict[str, float]:
    """Solve 2D Newton in (u=beta^2, v=gamma^2) so M2 and U^2 match < 1e-16 while injecting spatial spikes."""
    alpha = 0.85
    M = eng.pow3[n]
    v = math.sqrt(max(1e-30, (1.0 - alpha ** 4) * u2_4_target / 2.0))
    u = max(1e-18, (M / 4.0) * ((1.0 - alpha ** 2) * m2_target - 2.0 * v))
    st = (ctypes.c_double * 7)()

    def eval_uv(u_val: float, v_val: float) -> tuple[float, float, list[float]]:
        eng.lib.eval_f3_kurtfake_cand_c(n, alpha, u_val, v_val, xi_star, r_true_c, None, st)
        vals = [float(st[i]) for i in range(7)]
        return vals[0] - m2_target, vals[1] - u2_4_target, vals

    for _ in range(25):
        f1, f2, vals = eval_uv(u, v)
        rel_m2 = abs(f1) / m2_target
        rel_u2 = abs(vals[1] ** 0.25 - u2_4_target ** 0.25)
        if abs(f1) < 1e-17 and rel_m2 < 1e-15 and rel_u2 < 1e-17:
            break
        du = max(1e-12, 1e-6 * u)
        dv = max(1e-16, 1e-6 * v)
        f1_u, f2_u, _ = eval_uv(u + du, v)
        f1_v, f2_v, _ = eval_uv(u, v + dv)
        j11 = (f1_u - f1) / du
        j21 = (f2_u - f2) / du
        j12 = (f1_v - f1) / dv
        j22 = (f2_v - f2) / dv
        det = j11 * j22 - j12 * j21
        if abs(det) < 1e-35:
            break
        step_u = (-j22 * f1 + j12 * f2) / det
        step_v = (j21 * f1 - j11 * f2) / det
        # Backtracking line search keeping u, v > 0
        lam_s = 1.0
        while lam_s > 1e-4 and (u + lam_s * step_u <= 0.0 or v + lam_s * step_v <= 0.0):
            lam_s *= 0.5
        u = max(1e-24, u + lam_s * step_u)
        v = max(1e-24, v + lam_s * step_v)

    _, _, vals = eval_uv(u, v)
    assert vals[6] < 1e-18, (n, vals[6])
    return {
        "m2": vals[0], "u2_4": vals[1], "u2": vals[1] ** 0.25,
        "m4": vals[2], "kappa": vals[3], "cs_l4": vals[4], "l1": vals[5], "pars_err": vals[6],
    }


def run_part_c_redteam(eng: CEngine, pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Design n=7,8; X=16k..65k -> Held-Out n=9..12; X=131k..524k)")
    print("=" * 130)

    # Stream C1: F_3[T] M4_KurtosisSpike_Fake (E4_err=M2 AND U^2 matched < 1e-16, inflating M4, kappa, & CS_L4)
    c1_rows: list[dict[str, Any]] = []
    for n in (7, 8, 9, 10, 11, 12):
        M = eng.pow3[n]
        an_t = pa["an_by_type"]["GB R_err"][n]
        cr, ci = an_t["c_hat"]
        # Pick smallest-modulus nonzero frequency xi_star for clean U^2 control
        best_xi = 1
        best_amp = 1e99
        for xi in range(1, M):
            amp = math.hypot(cr[xi], ci[xi])
            if amp < best_amp:
                best_amp = amp
                best_xi = xi
        fk = solve_f3_kurtosis_spike_fake(eng, n, pa["convs_by_n"][n]["r_err_norm"], an_t["m2"], an_t["c_l4_pow4"], best_xi)
        dm2 = abs(fk["m2"] - an_t["m2"])
        du2 = abs(fk["u2"] - an_t["u2"])
        assert dm2 < 1e-16 and du2 < 1e-16, (n, dm2, du2)
        c1_rows.append({
            "n": n, "m2": an_t["m2"], "dm2": dm2, "du2": du2,
            "kap_t": an_t["kappa"], "kap_f": fk["kappa"],
            "cs_t": an_t["cs_l4"], "cs_f": fk["cs_l4"],
            "l1_t": an_t["l1"], "l1_f": fk["l1"],
        })

    des_c1 = [r for r in c1_rows if r["n"] <= 8]
    max_c1_t = max(r["cs_t"] for r in des_c1)
    min_c1_f = min(r["cs_f"] for r in des_c1)
    tau_c1 = 0.5 * (max_c1_t + min_c1_f)
    assert max_c1_t < tau_c1 < min_c1_f

    print("  [C1] F_3[T] M4_KurtosisSpike_Fake (E4_err=M2 & U^2 Matched < 1e-16; Design n=7,8 -> Held-Out n=9..12):")
    print(f"       Frozen tau_CS_L4 = {tau_c1:.4f} (Obs = CS_L4 = 3^{{n/2}}*sqrt(M4); Design TRUE max={max_c1_t:.4f} < FAKE min={min_c1_f:.4f})")
    print(
        f"    {'n':>2s} | {'M2':>9s} {'|dM2|':>9s} {'|dU2|':>9s} | {'kap:T':>6s} {'kap:F':>9s} | "
        f"{'CS_L4:T':>7s} {'CS_L4:F':>8s} | {'Sep?'}"
    )
    print("    " + "-" * 92)
    ho_c1_t = ho_c1_f = 0
    for r in c1_rows:
        tag = "DES" if r["n"] <= 8 else "HO "
        ok_t = r["cs_t"] < tau_c1
        ok_f = r["cs_f"] > tau_c1
        if r["n"] >= 9:
            ho_c1_t += int(ok_t); ho_c1_f += int(ok_f)
        print(
            f"    {r['n']:2d} | {r['m2']:9.6f} {r['dm2']:9.2e} {r['du2']:9.2e} | {r['kap_t']:6.2f} {r['kap_f']:9.1f} | "
            f"{r['cs_t']:7.4f} {r['cs_f']:8.4f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    # Stream C2: F_3[T] c_err_PhaseAlign_Fake (Shell & Full aligned, |c_err|, E4_err, & U^2 matched < 1e-16)
    c2_rows: list[dict[str, Any]] = []
    for n in (7, 8, 9, 10, 11, 12):
        M = eng.pow3[n]
        d3 = n // 3
        an_t = pa["an_by_type"]["GB R_err"][n]
        cr, ci = an_t["c_hat"]
        far = eng.get_farey(n)

        ca_full_r = (ctypes.c_double * M)(); ca_full_i = (ctypes.c_double * M)()
        ca_sh_r = (ctypes.c_double * M)(); ca_sh_i = (ctypes.c_double * M)()
        for xi in range(M):
            re = cr[xi]; im = ci[xi]
            amp = math.hypot(re, im)
            ca_full_r[xi] = amp; ca_full_i[xi] = 0.0
            if far["c_deg_q"][xi] <= d3:
                ca_sh_r[xi] = re; ca_sh_i[xi] = im
            else:
                ca_sh_r[xi] = amp; ca_sh_i[xi] = 0.0

        rf_full_r, rf_full_i = eng.fft3_c(ca_full_r, n, sign=-1, im_arr=ca_full_i)
        rf_sh_r, rf_sh_i = eng.fft3_c(ca_sh_r, n, sign=-1, im_arr=ca_sh_i)
        assert max(abs(rf_full_i[h]) for h in range(M)) < 1e-12
        assert max(abs(rf_sh_i[h]) for h in range(M)) < 1e-12

        an_full = eng.analyze_f3_4th_moment(n, rf_full_r, keep_arrays=False, need_4cycle=False)
        an_sh = eng.analyze_f3_4th_moment(n, rf_sh_r, keep_arrays=False, need_4cycle=False)
        dm2 = max(abs(an_full["m2"] - an_t["m2"]), abs(an_sh["m2"] - an_t["m2"]))
        du2 = max(abs(an_full["u2"] - an_t["u2"]), abs(an_sh["u2"] - an_t["u2"]))
        assert dm2 < 1e-16 and du2 < 1e-16, (n, dm2, du2)

        c2_rows.append({
            "n": n, "m2": an_t["m2"], "dm2": dm2, "du2": du2,
            "l1_t": an_t["l1"], "l1_sh": an_sh["l1"], "l1_full": an_full["l1"],
            "cs_t": an_t["cs_l4"], "cs_sh": an_sh["cs_l4"], "cs_full": an_full["cs_l4"],
        })

    des_c2 = [r for r in c2_rows if r["n"] <= 8]
    max_c2_t = max(r["l1_t"] for r in des_c2)
    min_c2_f = min(min(r["l1_sh"], r["l1_full"]) for r in des_c2)
    tau_c2 = 0.5 * (max_c2_t + min_c2_f)
    assert max_c2_t < tau_c2 < min_c2_f

    print(f"\n  [C2] F_3[T] c_err_PhaseAlign_Fake (|c_err|, M2, & U^2 Matched < 1e-16; Design n=7,8 -> Held-Out n=9..12):")
    print(f"       Frozen tau_PhaseAlign = {tau_c2:.4f} (Obs = ||f_err^||_1; Design TRUE max={max_c2_t:.4f} < FAKE min={min_c2_f:.4f})")
    print(
        f"    {'n':>2s} | {'|dM2|':>9s} {'|dU2|':>9s} | {'L1:TRUE':>8s} {'L1:ShAlgn':>9s} {'L1:FullAl':>9s} | "
        f"{'CS_L4:T':>7s} {'CS_L4:Sh':>8s} | {'Sep?'}"
    )
    print("    " + "-" * 96)
    ho_c2_t = ho_c2_f = 0
    for r in c2_rows:
        tag = "DES" if r["n"] <= 8 else "HO "
        ok_t = r["l1_t"] < tau_c2
        ok_f = (r["l1_sh"] > tau_c2) and (r["l1_full"] > tau_c2)
        if r["n"] >= 9:
            ho_c2_t += int(ok_t)
            ho_c2_f += int(r["l1_sh"] > tau_c2) + int(r["l1_full"] > tau_c2)
        print(
            f"    {r['n']:2d} | {r['dm2']:9.2e} {r['du2']:9.2e} | {r['l1_t']:8.4f} {r['l1_sh']:9.4f} {r['l1_full']:9.4f} | "
            f"{r['cs_t']:7.4f} {r['cs_sh']:8.4f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    # Stream C3: Z_M4_KurtosisSpike_Fake (mod-30 mean/var & E4^Z matched < 1e-12; Design 16k..65k -> HO 131k..524k)
    Xs_all = [16384, 32768, 65536, 131072, 262144, 524288]
    c3_rows: list[dict[str, Any]] = []
    for X in Xs_all:
        r_true = pb["hl_cache"][X]["r_ga"]
        r_kf = (ctypes.c_double * X)()
        st_kf = (ctypes.c_double * 9)()
        eng.lib.build_z_m4_kurtfake_c(X, r_true, r_kf, st_kf)
        dm30 = float(st_kf[0]); de30 = float(st_kf[1]); de4 = float(st_kf[2])
        pars_f = float(st_kf[8])
        assert max(dm30, de30, de4) < 1e-12, (X, dm30, de30, de4)
        assert pars_f < 1e-18, (X, pars_f)
        true_ga = pb["hl_cache"][X]["gb_all"]
        c3_rows.append({
            "X": X, "dm30": dm30, "de30": de30, "de4": de4,
            "m2": true_ga["m2"],
            "kap_t": true_ga["kappa"], "kap_f": float(st_kf[5]),
            "cs_t": true_ga["cs_l4"], "cs_f": float(st_kf[6]),
            "l1_t": true_ga["l1"], "l1_f": float(st_kf[7]),
        })

    des_c3 = [r for r in c3_rows if r["X"] <= 65536]
    max_c3_t = max(r["cs_t"] for r in des_c3)
    min_c3_f = min(r["cs_f"] for r in des_c3)
    tau_c3 = 0.5 * (max_c3_t + min_c3_f)
    assert max_c3_t < tau_c3 < min_c3_f

    print(f"\n  [C3] Z_M4_KurtosisSpike_Fake (mod-30 means/vars & E4^Z Matched < 1e-12; Design 16k..65k -> Held-Out 131k..524k):")
    print(f"       Frozen tau_Z_CS_L4 = {tau_c3:.4f} (Obs = CS_L4^Z; Design TRUE max={max_c3_t:.5f} < FAKE min={min_c3_f:.5f})")
    print(
        f"    {'X':>6s} | {'|dMod30|':>9s} {'|dE4Z|':>9s} {'M2^Z':>9s} | {'kap:T':>6s} {'kap:F':>9s} | "
        f"{'CS_L4:T':>8s} {'CS_L4:F':>8s} | {'Sep?'}"
    )
    print("    " + "-" * 96)
    ho_c3_t = ho_c3_f = 0
    for r in c3_rows:
        tag = "DES" if r["X"] <= 65536 else "HO "
        ok_t = r["cs_t"] < tau_c3
        ok_f = r["cs_f"] > tau_c3
        if r["X"] >= 131072:
            ho_c3_t += int(ok_t); ho_c3_f += int(ok_f)
        print(
            f"    {r['X']:6d} | {max(r['dm30'], r['de30']):9.2e} {r['de4']:9.2e} {r['m2']:9.6f} | "
            f"{r['kap_t']:6.2f} {r['kap_f']:9.1f} | {r['cs_t']:8.5f} {r['cs_f']:8.4f} | {tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    assert ho_c1_t == 4 and ho_c1_f == 4
    assert ho_c2_t == 4 and ho_c2_f == 8
    assert ho_c3_t == 3 and ho_c3_f == 3

    print(
        f"\n  Held-Out Separation Summary (0 leaks, 100.0% across all 3 streams):\n"
        f"    * [C1] F_3[T] M4_KurtosisSpike_Fake  : {ho_c1_t}/4 TRUE & {ho_c1_f}/4 FAKE (n=9..12; E4_err & U^2 matched < 1e-16)\n"
        f"    * [C2] F_3[T] c_err_PhaseAlign_Fake  : {ho_c2_t}/4 TRUE & {ho_c2_f}/8 FAKE (n=9..12; |c_err|, M2, U^2 matched < 1e-16)\n"
        f"    * [C3] Z      Z_M4_KurtosisSpike_Fake: {ho_c3_t}/3 TRUE & {ho_c3_f}/3 FAKE (X=131k..524k; mod-30 & E4^Z matched < 1e-12)\n"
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
        pa = run_part_a_4th_moment(eng)
        pb = run_part_b_z_4th_moment(eng, p0)
        pc = run_part_c_redteam(eng, pa, pb)

        gb7 = pa["an_by_type"]["GB R_err"][7]
        gb12 = pa["an_by_type"]["GB R_err"][12]
        sh12 = pa["shell_summary"][12]
        hl16 = pb["hl_cache"][16384]
        hl512 = pb["hl_cache"][524288]
        w6_512 = pb["w6_rows"][524288]
        w30_512 = pb["w30_rows"][524288]

        print("=" * 130)
        print("[FINAL SUMMARY & HONEST ANALYTIC VERDICT -- exp85]")
        print("=" * 130)
        print(f"  * Verified Part 0 checks : {p0['checks']:,} (0 mismatches; all Parseval checks < 1e-18)")
        print(f"  * Part A1 (F3 L^4 CS)    : GB R_err kurtosis kappa={gb7['kappa']:.3f} (n=7) -> {gb12['kappa']:.3f} (n=12) stays O(1);")
        print(f"                             CS_L4 = 3^{{n/2}}*sqrt(M4) decays {gb7['cs_l4']:.5f} -> {gb12['cs_l4']:.5f} (vs ||f_err^||_1 = {gb12['l1']:.5f}, ratio={gb12['cs_ratio']:.3f}x).")
        print(f"  * Part A2 (Why -0.717?)  : Top Farey shell d_Q=floor(n/2) carries {100.0*sh12['top_frac']:.2f}% of M2 at n=12, while primes-only")
        print(f"                             R_err^Prime matches R_err^Lambda closely (PP remainder M2 is ~100x smaller).")
        print(f"  * Part B1 (Z L^4 CS)     : GB_all CS_L4^Z decays {hl16['gb_all']['cs_l4']:.5f} (16k) -> {hl512['gb_all']['cs_l4']:.5f} (524k),")
        print(f"                             tracking ||f_err^{{Z,^}}||_1 = {hl512['gb_all']['l1']:.5f} (slope CS_L4^Z={pb['z_slopes']['GB_all CS_L4^Z']:+.4f} vs L1={pb['z_slopes']['GB_all ||f_err^||_1']:+.4f});")
        print(f"                             W=6 Mean4 CS_L4={w6_512['mean_cs']:.5f} (L1={w6_512['mean_l1']:.5f}), W=30 Mean64 CS_L4={w30_512['mean_cs']:.5f} (L1={w30_512['mean_l1']:.5f}).")
        print(f"  * Part C  (Red-Team HO)  : 100.0% separation (C1:{pc['ho_c1'][0]}/4,{pc['ho_c1'][1]}/4; C2:{pc['ho_c2'][0]}/4,{pc['ho_c2'][1]}/8; C3:{pc['ho_c3'][0]}/3,{pc['ho_c3'][1]}/3; 0 leaks).")
        print(f"  * Total Runtime          : {time.perf_counter() - t_start:.2f}s | EXIT=0")
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
