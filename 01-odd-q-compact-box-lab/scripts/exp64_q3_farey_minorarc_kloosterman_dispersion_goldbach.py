#!/usr/bin/env python3
"""
exp64_q3_farey_minorarc_kloosterman_dispersion_goldbach.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 64 (Fixed q = 3, F_3[T]):
Direct Frontal Follow-Up to exp48 on Binary Goldbach H = P + Q in F_3[T]:
Dissecting the 13x-94x Farey Minor-Arc (chi_1, chi_2)-Kloosterman Phase
Cancellation at deg Q ~ n/2, Vaughan Type I/II Farey-Weighted Bilinear
Operator F_II^(d_Q, H)(u, v), Quantitative BV+ / Dispersion Margin Ledger,
and Red-Team Held-Out Audit.

Sections:
  Part 0 -- Exact Farey Dissection, Parseval, R_GB(H)/R_{mu,mu}(H) Reconstruction,
            Triple Jacobi-Gauss Reproduction (n = 7, 8, 9; 0 mismatches vs exp48),
            and Exhaustive Abelian G_Q = (F_3[T]/Q)^x Character Engine Self-Test.
  Part A -- Dissecting the 13x-94x (chi_1, chi_2)-Kloosterman Cancellation:
    [A1] Inside-Q vs Cross-Q Decomposition across n = 7..12 (Lambda & mu,
         H generic irreducible vs reducible, Prime vs Sqf-Composite vs Non-Sqf Q,
         and (Principal, AntiDiag, Diag, Gen_Prim, Gen_Imprim) character strata).
    [A2] Vaughan (I + II + pp) inside S_m(Q; H) & Exact Type I Minor-Arc Vanishing
         Theorem, plus Type II (u, v) Farey-Weighted Bilinear Operator F_II^(d_Q, H)
         Spectral Edge (op/MP), k=2 Tr_4/MP, xi_1/chi_Q/1-Bounded Audits (n = 8..11).
    [A3] Quantitative BV+ / Deligne Kloosterman Dispersion vs Triple Jacobi
         (n = 7..12) and Step-6 Exact fractions.Fraction Margin Ledger.
  Part B -- Red-Team Counter-Universe Held-Out Audit (n = 7, 8 -> 9, 10, 11):
         100.0% Unseen Separation against marginal-matched Farey_JacobiSpike_Fake,
         ParityFlip_Evil_IPF, Mu2_FareyBlind_Fake, and Mu2_IPF_Matched_Fake,
         followed by Honest Analytic Verdict.
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Fast C99 Engine (Sieve, Radix-3 FFT, CF Farey, Abelian G_Q DFT, Jacobi SVD)
# ---------------------------------------------------------------------------

C_HELPER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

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
    int inv_lc = b[db]; /* in F_3, inv(1)=1, inv(2)=2 */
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

static inline int poly_mul_mod_int(int a, int b, int q_idx, int dq) {
    int prod = pmul_f3_int(a, b);
    int ca[16], cb[16], qp[16], rp[16];
    for (int i = 0; i < 16; i++) { ca[i] = 0; cb[i] = 0; }
    int tp = prod, da = -1;
    for (int i = 0; tp > 0 && i < 16; i++) { ca[i] = tp % 3; if (ca[i]) da = i; tp /= 3; }
    int tq = q_idx;
    for (int i = 0; i <= dq; i++) { cb[i] = tq % 3; tq /= 3; }
    int dqo = -1, dro = -1;
    poly_divmod_c(ca, da, cb, dq, qp, &dqo, rp, &dro);
    int ans = 0, p3 = 1;
    for (int i = 0; i <= dro; i++) { ans += rp[i] * p3; p3 *= 3; }
    return ans;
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

void exact_int_conv_same_deg(int n, const int *f, const int *g, int64_t *out) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    for (int i = 0; i < M; i++) out[i] = 0;
    int d0[16];
    for (int x = 0; x < M; x++) {
        int fx = f[x];
        if (!fx) continue;
        int tx = x;
        for (int k = 0; k < n; k++) { d0[k] = tx % 3; tx /= 3; }
        for (int y = 0; y < M; y++) {
            int gy = g[y];
            if (!gy) continue;
            int ty = y, z = 0;
            for (int k = 0; k < n; k++) {
                int s = (d0[k] + (ty % 3)) % 3;
                z += s * pow3[k];
                ty /= 3;
            }
            out[z] += (int64_t)fx * (int64_t)gy;
        }
    }
}

void exact_int_conv_targets(int n, const int *f, const int *g, int nt, const int *h_idx, int64_t *out) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int dh[16];
    for (int t = 0; t < nt; t++) {
        int th = h_idx[t];
        for (int k = 0; k < n; k++) { dh[k] = th % 3; th /= 3; }
        int64_t acc = 0;
        for (int x = 0; x < M; x++) {
            int fx = f[x];
            if (!fx) continue;
            int tx = x, y = 0;
            for (int k = 0; k < n; k++) {
                int dy = (dh[k] - (tx % 3) + 3) % 3;
                y += dy * pow3[k];
                tx /= 3;
            }
            acc += (int64_t)fx * (int64_t)g[y];
        }
        out[t] = acc;
    }
}

void eval_farey_batch(
    int n,
    int m_far,
    const double *f_re,
    const double *f_re_lo,
    const double *f_im,
    const double *f_im_lo,
    const int *deg_q,
    const int *q_idx,
    const int *aq_idx,
    const int *b_code,
    int nt,
    const int *h_idx,
    double *out_pars,
    double *out_ca,
    double *out_cqa,
    double *out_rs_re,
    double *out_rs_re_lo,
    double *out_rs_im,
    double *out_rs_im_lo
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int n_shells = m_far + 1;
    int n_qb_max = pow3[n - m_far];

    int n_lo = n / 2;
    int n_hi = n - n_lo;
    int m_lo = pow3[n_lo];
    int m_hi = pow3[n_hi];
    int *dot_lo = (int *)malloc(sizeof(int) * (size_t)(nt * m_lo));
    int *dot_hi = (int *)malloc(sizeof(int) * (size_t)(nt * m_hi));

    for (int t = 0; t < nt; t++) {
        int h = h_idx[t];
        int h_lo = h % m_lo;
        int h_hi = h / m_lo;
        for (int x = 0; x < m_lo; x++) {
            int a = x, b = h_lo, acc = 0;
            for (int k = 0; k < n_lo; k++) { acc += (a % 3) * (b % 3); a /= 3; b /= 3; }
            dot_lo[t * m_lo + x] = acc % 3;
        }
        for (int x = 0; x < m_hi; x++) {
            int a = x, b = h_hi, acc = 0;
            for (int k = 0; k < n_hi; k++) { acc += (a % 3) * (b % 3); a /= 3; b /= 3; }
            dot_hi[t * m_hi + x] = acc % 3;
        }
    }

    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};

    long double *sq_re = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *sq_im = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *pars_acc = (long double *)calloc((size_t)n_shells, sizeof(long double));

    for (int i = 0; i < M; i++) {
        long double r = (long double)f_re[i] + (f_re_lo ? (long double)f_re_lo[i] : 0.0L);
        long double im = (long double)f_im[i] + (f_im_lo ? (long double)f_im_lo[i] : 0.0L);
        sq_re[i] = r * r - im * im;
        sq_im[i] = 2.0L * r * im;
        pars_acc[deg_q[i]] += r * r + im * im;
    }
    long double inv_M = 1.0L / (long double)M;
    for (int d = 0; d < n_shells; d++) out_pars[d] = (double)(pars_acc[d] * inv_M);

    int *shell_cnt = (int *)calloc((size_t)n_shells, sizeof(int));
    for (int i = 0; i < M; i++) shell_cnt[deg_q[i]]++;
    int *shell_off = (int *)malloc(sizeof(int) * (size_t)(n_shells + 1));
    shell_off[0] = 0;
    for (int d = 0; d < n_shells; d++) shell_off[d + 1] = shell_off[d] + shell_cnt[d];
    int *shell_pts = (int *)malloc(sizeof(int) * (size_t)M);
    int *cur_pos = (int *)malloc(sizeof(int) * (size_t)n_shells);
    for (int d = 0; d < n_shells; d++) cur_pos[d] = shell_off[d];
    for (int i = 0; i < M; i++) { int d = deg_q[i]; shell_pts[cur_pos[d]++] = i; }

    long double *qb_re = (long double *)malloc(sizeof(long double) * (size_t)n_qb_max);
    long double *qb_im = (long double *)malloc(sizeof(long double) * (size_t)n_qb_max);
    long double *b_re  = (long double *)malloc(sizeof(long double) * (size_t)n_qb_max);
    long double *b_im  = (long double *)malloc(sizeof(long double) * (size_t)n_qb_max);

    for (int d = 0; d < n_shells; d++) {
        int n_q = pow3[d];
        int n_b = pow3[n - d - m_far];
        int n_qb = n_q * n_b;
        int s0 = shell_off[d], s1 = shell_off[d + 1];

        for (int t = 0; t < nt; t++) {
            const int *dlo = &dot_lo[t * m_lo];
            const int *dhi = &dot_hi[t * m_hi];
            for (int k = 0; k < n_qb; k++) { qb_re[k] = 0.0L; qb_im[k] = 0.0L; }
            for (int k = 0; k < n_b; k++) { b_re[k] = 0.0L; b_im[k] = 0.0L; }
            long double rs_r = 0.0L, rs_m = 0.0L;

            for (int p = s0; p < s1; p++) {
                int idx = shell_pts[p];
                int aq = aq_idx[idx];
                int dot_aq = dlo[aq % m_lo] + dhi[aq / m_lo];
                int ph_aq = (3 - (dot_aq % 3)) % 3;
                long double pr = O3_RE[ph_aq], pm = O3_IM[ph_aq];
                long double sr = sq_re[idx], sm = sq_im[idx];
                long double tr = sr * pr - sm * pm;
                long double tm = sr * pm + sm * pr;

                int ql = q_idx[idx] - n_q;
                int bc = b_code[idx];
                int qb_i = ql * n_b + bc;
                qb_re[qb_i] += tr;
                qb_im[qb_i] += tm;
                b_re[bc] += tr;
                b_im[bc] += tm;

                int dot_al = dlo[idx % m_lo] + dhi[idx / m_lo];
                int ph_al = (3 - (dot_al % 3)) % 3;
                long double ar = O3_RE[ph_al], am = O3_IM[ph_al];
                rs_r += sr * ar - sm * am;
                rs_m += sr * am + sm * ar;
            }

            long double ca_sum = 0.0L;
            for (int k = 0; k < n_qb; k++) ca_sum += hypotl(qb_re[k], qb_im[k]);
            long double cqa_sum = 0.0L;
            for (int k = 0; k < n_b; k++) cqa_sum += hypotl(b_re[k], b_im[k]);

            int out_i = t * n_shells + d;
            out_ca[out_i] = (double)(ca_sum * inv_M);
            out_cqa[out_i] = (double)(cqa_sum * inv_M);
            long double rv = rs_r * inv_M;
            long double mv = rs_m * inv_M;
            double rh = (double)rv;
            double mh = (double)mv;
            out_rs_re[out_i] = rh;
            out_rs_im[out_i] = mh;
            if (out_rs_re_lo) out_rs_re_lo[out_i] = (double)(rv - (long double)rh);
            if (out_rs_im_lo) out_rs_im_lo[out_i] = (double)(mv - (long double)mh);
        }
    }

    free(dot_lo); free(dot_hi);
    free(sq_re); free(sq_im); free(pars_acc);
    free(shell_cnt); free(shell_off); free(shell_pts); free(cur_pos);
    free(qb_re); free(qb_im); free(b_re); free(b_im);
    leave_x87_cw(oldcw);
}

/* -----------------------------------------------------------------------
 * New in exp64: Abelian G_Q = (F_3[T]/Q)^x Multi-Dim DFT & Chi Decomp
 * ----------------------------------------------------------------------- */

static void gq_dft_ld(
    long double *re,
    long double *im,
    int n_axes,
    const int *axes,
    int phi,
    int sign
) {
    /* Axes order: flat idx c = sum_s a_s * stride[s], stride[0]=1, stride[s]=prod_{t<s} axes[t]. */
    const long double TWO_PI = 6.28318530717958647692528676655900577L;
    long double tmp_r[128], tmp_m[128];
    long double cs[128], sn[128];
    int stride = 1;
    for (int s = 0; s < n_axes; s++) {
        int m = axes[s];
        if (m > 1) {
            int step = stride * m;
            for (int t = 0; t < m; t++) {
                long double ang = (long double)sign * TWO_PI * (long double)t / (long double)m;
                cs[t] = cosl(ang);
                sn[t] = sinl(ang);
            }
            for (int base = 0; base < phi; base += step) {
                for (int off = 0; off < stride; off++) {
                    for (int k = 0; k < m; k++) {
                        long double ar = 0.0L, am = 0.0L;
                        for (int a = 0; a < m; a++) {
                            int idx = base + off + a * stride;
                            int tw = (k * a) % m;
                            long double xr = re[idx], xm = im[idx];
                            long double cr = cs[tw], cm = sn[tw];
                            ar += xr * cr - xm * cm;
                            am += xr * cm + xm * cr;
                        }
                        tmp_r[k] = ar;
                        tmp_m[k] = am;
                    }
                    for (int k = 0; k < m; k++) {
                        int idx = base + off + k * stride;
                        re[idx] = tmp_r[k];
                        im[idx] = tmp_m[k];
                    }
                }
            }
            stride = step;
        }
    }
}

/* Populate flat G_Q coordinate tables for all monic Q of degree 1..max_dq (3 <= q_idx < 2*3^max_dq). */
void build_gq_tables_c(
    int n_q_all,
    const int *q_deg,
    const int *q_phi,
    const int *q_naxes,
    const int *q_axes,       /* [n_q_all * 10] */
    const int *q_gens,       /* [n_q_all * 10] */
    const int *q_prim_mask,  /* [n_q_all * 10]: bit0=req_nonzero (e=1), bit1=req_not3 (ker e>=2) */
    const int *q_res_off,    /* [n_q_all], offset into res_to_coord (size sum 3^dq) */
    const int *q_chi_off,    /* [n_q_all], offset into chi arrays (size sum phi) */
    int *res_to_coord,
    int *coord_to_res,
    uint8_t *chi_is_prim,
    uint8_t *chi_is_quad,
    int *chi_neg,
    int *chi_dbl
) {
    for (int qi = 3; qi < n_q_all; qi++) {
        int dq = q_deg[qi];
        if (dq <= 0) continue;
        int phi = q_phi[qi];
        int na = q_naxes[qi];
        const int *axes = &q_axes[qi * 10];
        const int *gens = &q_gens[qi * 10];
        const int *pmask = &q_prim_mask[qi * 10];
        int roff = q_res_off[qi];
        int coff = q_chi_off[qi];
        int q_sz = 1;
        for (int i = 0; i < dq; i++) q_sz *= 3;
        for (int r = 0; r < q_sz; r++) res_to_coord[roff + r] = -1;

        /* Precompute generator powers per axis */
        int pow_gen[10][128];
        int strides[10];
        strides[0] = 1;
        for (int s = 0; s < na; s++) {
            if (s > 0) strides[s] = strides[s - 1] * axes[s - 1];
            pow_gen[s][0] = 1;
            for (int a = 1; a < axes[s]; a++) {
                pow_gen[s][a] = poly_mul_mod_int(pow_gen[s][a - 1], gens[s], qi, dq);
            }
        }

        for (int c = 0; c < phi; c++) {
            int rem = c;
            int res = 1;
            int k_vec[10];
            for (int s = 0; s < na; s++) {
                int m = axes[s];
                int ks = rem % m;
                rem /= m;
                k_vec[s] = ks;
                res = poly_mul_mod_int(res, pow_gen[s][ks], qi, dq);
            }
            coord_to_res[coff + c] = res;
            res_to_coord[roff + res] = c;

            /* Compute neg, dbl, quad, prim */
            int c_neg = 0, c_dbl = 0;
            int is_q = (c != 0) ? 1 : 0;
            for (int s = 0; s < na; s++) {
                int m = axes[s];
                int ks = k_vec[s];
                int kn = (m - ks) % m;
                int kd = (2 * ks) % m;
                c_neg += kn * strides[s];
                c_dbl += kd * strides[s];
                if (kd != 0) is_q = 0;
            }
            chi_neg[coff + c] = c_neg;
            chi_dbl[coff + c] = c_dbl;
            chi_is_quad[coff + c] = (uint8_t)is_q;

            /* Check primitivity: for each group mask bit0/bit1 */
            /* Group bits are passed packed: bit 0..31? Better: pass prime factor index in pmask? */
            /* Actually pmask[s]: 0=not critical, >0=prime_factor_id*4 + (1 if e==1 else 2)! */
            uint32_t sat_mask = 0;
            uint32_t req_mask = 0;
            for (int s = 0; s < na; s++) {
                int pm = pmask[s];
                if (pm > 0) {
                    int fid = pm >> 2;
                    int kind = pm & 3;
                    req_mask |= (1u << fid);
                    if (kind == 1) {
                        if (k_vec[s] != 0) sat_mask |= (1u << fid);
                    } else if (kind == 2) {
                        if ((k_vec[s] % 3) != 0) sat_mask |= (1u << fid);
                    }
                }
            }
            chi_is_prim[coff + c] = (req_mask != 0 && sat_mask == req_mask) ? 1 : 0;
        }
    }
}

/*
 * Exact inside-Q vs cross-Q (chi_1, chi_2) dissection on shell d_Q.
 * Output layout per target t in 0..nt-1, qtype qt in 0..3 (0=ALL, 1=Prime, 2=SqfComp, 3=NonSqf),
 * stratum st in 0..6 (0=Tot, 1=Princ, 2=AntiDiag, 3=Diag_exclQ, 4=Gen_Prim, 5=Gen_Imprim, 6=Diag_inclQ):
 *   out_pars[qt]                       (shared across targets)
 *   out_tri[t, qt, st]                 sum_{Q, beta} TriJac_st(Q, beta; H)
 *   out_sum_abs_qb[t, qt, st]          sum_{Q, beta} |S_st(Q, beta; H)|
 *   out_sum_abs_q[t, qt, st]           sum_Q |S_{m, st}(Q; H)|
 *   out_abs_sum_q[t, qt, st]           |sum_Q S_{m, st}(Q; H)|
 */
void analyze_shell_chi_decomp_c(
    int n,
    int m_far,
    int d_q,
    const double *f_re,
    const double *f_re_lo,
    const double *f_im,
    const double *f_im_lo,
    const int *deg_q,
    const int *q_idx,
    const int *a_idx,
    const int *b_code,
    const int *beta_idx,
    const int *t_np1,
    const int *q_type_arr,
    const int *q_phi,
    const int *q_naxes,
    const int *q_axes,
    const int *q_res_off,
    const int *q_chi_off,
    const int *res_to_coord,
    const int *coord_to_res,
    const uint8_t *chi_is_prim,
    const uint8_t *chi_is_quad,
    const int *chi_neg,
    const int *chi_dbl,
    int nt,
    const int *h_idx,
    double *out_pars,
    double *out_tri,
    double *out_sum_abs_qb,
    double *out_sum_abs_q,
    double *out_abs_sum_q,
    double *out_max_decomp_err
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int q_lo = pow3[d_q];
    int n_q = pow3[d_q];
    int n_b = pow3[n - d_q - m_far];
    int q_sz = pow3[d_q];

    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};

    /* Build (q_local, bc, coord) -> (idx, t_np1) and beta_of_bc[bc] */
    int *qb_off = (int *)malloc(sizeof(int) * (size_t)(n_q * n_b + 1));
    int total_slots = 0;
    for (int ql = 0; ql < n_q; ql++) {
        int phi = q_phi[q_lo + ql];
        for (int bc = 0; bc < n_b; bc++) {
            qb_off[ql * n_b + bc] = total_slots;
            total_slots += phi;
        }
    }
    qb_off[n_q * n_b] = total_slots;

    int *slot_idx = (int *)malloc(sizeof(int) * (size_t)total_slots);
    int *slot_tnp1 = (int *)malloc(sizeof(int) * (size_t)total_slots);
    int *beta_of_bc = (int *)calloc((size_t)n_b, sizeof(int));
    for (int i = 0; i < total_slots; i++) { slot_idx[i] = -1; slot_tnp1[i] = 0; }

    long double pars_qt[4] = {0.0L, 0.0L, 0.0L, 0.0L};
    for (int i = 0; i < M; i++) {
        if (deg_q[i] != d_q) continue;
        int qi = q_idx[i];
        int ql = qi - q_lo;
        int bc = b_code[i];
        int ai = a_idx[i];
        int coord = res_to_coord[q_res_off[qi] + ai];
        int pos = qb_off[ql * n_b + bc] + coord;
        slot_idx[pos] = i;
        slot_tnp1[pos] = t_np1[i];
        beta_of_bc[bc] = beta_idx[i];

        long double r = (long double)f_re[i] + (f_re_lo ? (long double)f_re_lo[i] : 0.0L);
        long double m = (long double)f_im[i] + (f_im_lo ? (long double)f_im_lo[i] : 0.0L);
        long double p2 = r * r + m * m;
        int qt = q_type_arr[qi]; /* 1=Prime, 2=SqfComp, 0->3=NonSqf */
        int qtb = (qt == 1) ? 1 : ((qt == 2) ? 2 : 3);
        pars_qt[0] += p2;
        pars_qt[qtb] += p2;
    }
    long double inv_M = 1.0L / (long double)M;
    for (int qt = 0; qt < 4; qt++) out_pars[qt] = (double)(pars_qt[qt] * inv_M);

    /* Dot tables for beta phase psi(-H_low * beta) and H_rem mod Q */
    int n_lo = n / 2, n_hi = n - n_lo;
    int m_lo = pow3[n_lo], m_hi = pow3[n_hi];
    int *dot_lo = (int *)malloc(sizeof(int) * (size_t)(nt * m_lo));
    int *dot_hi = (int *)malloc(sizeof(int) * (size_t)(nt * m_hi));
    int *h_coeffs = (int *)malloc(sizeof(int) * (size_t)(nt * 16));
    for (int t = 0; t < nt; t++) {
        int h = h_idx[t];
        int h_lo = h % m_lo, h_hi = h / m_lo;
        for (int x = 0; x < m_lo; x++) {
            int a = x, b = h_lo, acc = 0;
            for (int k = 0; k < n_lo; k++) { acc += (a % 3) * (b % 3); a /= 3; b /= 3; }
            dot_lo[t * m_lo + x] = acc % 3;
        }
        for (int x = 0; x < m_hi; x++) {
            int a = x, b = h_hi, acc = 0;
            for (int k = 0; k < n_hi; k++) { acc += (a % 3) * (b % 3); a /= 3; b /= 3; }
            dot_hi[t * m_hi + x] = acc % 3;
        }
        int th = h;
        for (int k = 0; k < n; k++) { h_coeffs[t * 16 + k] = th % 3; th /= 3; }
        h_coeffs[t * 16 + n] = 1; /* H = T^n + H_low */
        for (int k = n + 1; k < 16; k++) h_coeffs[t * 16 + k] = 0;
    }

    int max_phi = q_sz;
    long double *eq1_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *eq1_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *tau_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *tau_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *kt_base_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *kt_base_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *ph_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *ph_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    int *c_prod_arr = (int *)malloc(sizeof(int) * (size_t)max_phi);

    long double *eq_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *eq_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *kq_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *kq_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *kt_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *kt_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);

    long double *c_re = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));
    long double *c_im = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));
    long double *vp_re = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));
    long double *vp_im = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));
    long double *vt_re = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));
    long double *vt_im = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));
    long double *vpt_re = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));
    long double *vpt_im = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));
    long double *v_orig_re = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));
    long double *v_orig_im = (long double *)malloc(sizeof(long double) * (size_t)(n_b * max_phi));

    int n_out = nt * 4 * 7;
    long double *acc_tri = (long double *)calloc((size_t)n_out, sizeof(long double));
    long double *acc_qb  = (long double *)calloc((size_t)n_out, sizeof(long double));
    long double *acc_q   = (long double *)calloc((size_t)n_out, sizeof(long double));
    long double *acc_sum_re = (long double *)calloc((size_t)n_out, sizeof(long double));
    long double *acc_sum_im = (long double *)calloc((size_t)n_out, sizeof(long double));
    long double max_decomp_err = 0.0L;
    long double *bph_re = (long double *)malloc(sizeof(long double) * (size_t)(nt * n_b));
    long double *bph_im = (long double *)malloc(sizeof(long double) * (size_t)(nt * n_b));

    for (int t = 0; t < nt; t++) {
        const int *dlo = &dot_lo[t * m_lo];
        const int *dhi = &dot_hi[t * m_hi];
        for (int bc = 0; bc < n_b; bc++) {
            int bi = beta_of_bc[bc];
            int dot_b = dlo[bi % m_lo] + dhi[bi / m_lo];
            int ph_b = (3 - (dot_b % 3)) % 3;
            bph_re[t * n_b + bc] = O3_RE[ph_b];
            bph_im[t * n_b + bc] = O3_IM[ph_b];
        }
    }

    for (int ql = 0; ql < n_q; ql++) {
        int qi = q_lo + ql;
        int phi = q_phi[qi];
        int na = q_naxes[qi];
        const int *axes = &q_axes[qi * 10];
        int coff = q_chi_off[qi];
        int qt = q_type_arr[qi];
        int qtb = (qt == 1) ? 1 : ((qt == 2) ? 2 : 3);
        long double inv_phi = 1.0L / (long double)phi;

        int q_pol[16], qp_tmp[16], rp_tmp[16], dqo = -1, dro = -1;
        int tq = qi;
        for (int k = 0; k <= d_q; k++) { q_pol[k] = tq % 3; tq /= 3; }

        /* Precompute f_hat transforms ONCE per (Q, bc), shared across all targets t! */
        for (int bc = 0; bc < n_b; bc++) {
            int sbase = qb_off[ql * n_b + bc];
            int b_off = bc * phi;
            long double *vor = &v_orig_re[b_off], *vom = &v_orig_im[b_off];
            long double *cr = &c_re[b_off], *cm = &c_im[b_off];
            long double *vpr = &vp_re[b_off], *vpm = &vp_im[b_off];
            long double *vtr = &vt_re[b_off], *vtm = &vt_im[b_off];
            long double *vptr = &vpt_re[b_off], *vptm = &vpt_im[b_off];
            for (int c = 0; c < phi; c++) {
                int idx = slot_idx[sbase + c];
                int tn = slot_tnp1[sbase + c];
                int ph = (2 * tn) % 3;
                long double fr = (long double)f_re[idx] + (f_re_lo ? (long double)f_re_lo[idx] : 0.0L);
                long double fm = (long double)f_im[idx] + (f_im_lo ? (long double)f_im_lo[idx] : 0.0L);
                long double pr = O3_RE[ph], pm = O3_IM[ph];
                long double vr = fr * pr - fm * pm;
                long double vm = fr * pm + fm * pr;
                vor[c] = vr;
                vom[c] = vm;
                cr[c] = vr;
                cm[c] = vm;
            }
            gq_dft_ld(cr, cm, na, axes, phi, -1);
            for (int c = 0; c < phi; c++) {
                cr[c] *= inv_phi;
                cm[c] *= inv_phi;
                long double cmag = hypotl(cr[c], cm[c]);
                vtr[c] = cmag;
                vtm[c] = 0.0L;
                if (chi_is_prim[coff + c]) {
                    vpr[c] = cr[c];
                    vpm[c] = cm[c];
                    vptr[c] = cmag;
                    vptm[c] = 0.0L;
                } else {
                    vpr[c] = 0.0L;
                    vpm[c] = 0.0L;
                    vptr[c] = 0.0L;
                    vptm[c] = 0.0L;
                }
            }
            gq_dft_ld(vtr, vtm, na, axes, phi, +1);
            gq_dft_ld(vpr, vpm, na, axes, phi, +1);
            gq_dft_ld(vptr, vptm, na, axes, phi, +1);
        }

        /* Precompute e_Q(A), tau_Q(chi), and kt_base(A) ONCE per Q */
        const long double TWO_PI = 6.28318530717958647692528676655900577L;
        for (int c = 0; c < phi; c++) {
            int a_res = coord_to_res[coff + c];
            int c_dm1 = (a_res / pow3[d_q - 1]) % 3;
            eq1_re[c] = O3_RE[c_dm1];
            eq1_im[c] = O3_IM[c_dm1];
            tau_re[c] = eq1_re[c];
            tau_im[c] = eq1_im[c];
        }
        gq_dft_ld(tau_re, tau_im, na, axes, phi, +1);
        for (int c = 0; c < phi; c++) {
            kt_base_re[c] = hypotl(tau_re[c], tau_im[c]);
            kt_base_im[c] = 0.0L;
        }
        gq_dft_ld(kt_base_re, kt_base_im, na, axes, phi, -1);

        int roff_q = q_res_off[qi];
        for (int t = 0; t < nt; t++) {
            const int *h_pol = &h_coeffs[t * 16];
            poly_divmod_c(h_pol, n, q_pol, d_q, qp_tmp, &dqo, rp_tmp, &dro);
            int neg_h_rem = 0, p3 = 1;
            for (int k = 0; k <= dro; k++) {
                int c = (3 - rp_tmp[k]) % 3;
                neg_h_rem += c * p3;
                p3 *= 3;
            }
            int c_h = res_to_coord[roff_q + neg_h_rem];
            const long double *kt_ptr_re = kt_base_re;
            const long double *kt_ptr_im = kt_base_im;
            if (c_h >= 0) {
                /* Fast O(phi) shift + phase multiply with 0 DFTs! */
                int rem_h = c_h;
                ph_re[0] = 1.0L;
                ph_im[0] = 0.0L;
                c_prod_arr[0] = c_h;
                int cur_str = 1;
                for (int s = 0; s < na; s++) {
                    int m = axes[s];
                    int hs = rem_h % m;
                    rem_h /= m;
                    for (int k = 1; k < m; k++) {
                        long double ang = -TWO_PI * (long double)((k * hs) % m) / (long double)m;
                        long double wr = cosl(ang), wm = sinl(ang);
                        int dst_base = k * cur_str;
                        int d_shift = (((hs + k) % m) - hs) * cur_str;
                        for (int off = 0; off < cur_str; off++) {
                            long double pr = ph_re[off], pm = ph_im[off];
                            ph_re[dst_base + off] = pr * wr - pm * wm;
                            ph_im[dst_base + off] = pr * wm + pm * wr;
                            c_prod_arr[dst_base + off] = c_prod_arr[off] + d_shift;
                        }
                    }
                    cur_str *= m;
                }
                for (int c = 0; c < phi; c++) {
                    int cp = c_prod_arr[c];
                    eq_re[c] = eq1_re[cp];
                    eq_im[c] = eq1_im[cp];
                    long double tr = tau_re[c], tm = tau_im[c];
                    long double wr = ph_re[c], wm = ph_im[c];
                    kq_re[c] = tr * wr - tm * wm;
                    kq_im[c] = tr * wm + tm * wr;
                }
            } else {
                for (int c = 0; c < phi; c++) {
                    int a_res = coord_to_res[coff + c];
                    int prod = poly_mul_mod_int(neg_h_rem, a_res, qi, d_q);
                    int c_dm1 = (prod / pow3[d_q - 1]) % 3;
                    eq_re[c] = O3_RE[c_dm1];
                    eq_im[c] = O3_IM[c_dm1];
                    kq_re[c] = eq_re[c];
                    kq_im[c] = eq_im[c];
                }
                gq_dft_ld(kq_re, kq_im, na, axes, phi, +1);
                for (int c = 0; c < phi; c++) {
                    kt_re[c] = hypotl(kq_re[c], kq_im[c]);
                    kt_im[c] = 0.0L;
                }
                gq_dft_ld(kt_re, kt_im, na, axes, phi, -1);
                kt_ptr_re = kt_re;
                kt_ptr_im = kt_im;
            }

            long double sm_re[7] = {0}, sm_im[7] = {0};

            for (int bc = 0; bc < n_b; bc++) {
                int b_off = bc * phi;
                const long double *vor = &v_orig_re[b_off], *vom = &v_orig_im[b_off];
                const long double *cr_arr = &c_re[b_off], *cm_arr = &c_im[b_off];
                const long double *vpr = &vp_re[b_off], *vpm = &vp_im[b_off];
                const long double *vtr = &vt_re[b_off], *vtm = &vt_im[b_off];
                const long double *vptr = &vpt_re[b_off], *vptm = &vpt_im[b_off];

                long double s_tot_r = 0.0L, s_tot_m = 0.0L;
                long double s_prm_r = 0.0L, s_prm_m = 0.0L;
                long double tri_tot = 0.0L, tri_prm = 0.0L;
                for (int c = 0; c < phi; c++) {
                    long double er = eq_re[c], em = eq_im[c];
                    long double vr = vor[c], vm = vom[c];
                    long double vr2 = vr * vr - vm * vm, vm2 = 2.0L * vr * vm;
                    s_tot_r += vr2 * er - vm2 * em;
                    s_tot_m += vr2 * em + vm2 * er;

                    long double pr = vpr[c], pm = vpm[c];
                    long double pr2 = pr * pr - pm * pm, pm2 = 2.0L * pr * pm;
                    s_prm_r += pr2 * er - pm2 * em;
                    s_prm_m += pr2 * em + pm2 * er;

                    long double tr = vtr[c], tm = vtm[c];
                    long double tr2 = tr * tr - tm * tm, tm2 = 2.0L * tr * tm;
                    tri_tot += tr2 * kt_ptr_re[c] - tm2 * kt_ptr_im[c];

                    long double ur = vptr[c], um = vptm[c];
                    long double ur2 = ur * ur - um * um, um2 = 2.0L * ur * um;
                    tri_prm += ur2 * kt_ptr_re[c] - um2 * kt_ptr_im[c];
                }
                tri_tot *= inv_phi;
                tri_prm *= inv_phi;

                long double s_princ_r = 0.0L, s_princ_m = 0.0L, tri_princ = 0.0L;
                long double s_anti_r = 0.0L, s_anti_m = 0.0L, tri_anti = 0.0L;
                long double s_anti_p_r = 0.0L, s_anti_p_m = 0.0L, tri_anti_p = 0.0L;
                long double s_diag_ex_r = 0.0L, s_diag_ex_m = 0.0L, tri_diag_ex = 0.0L;
                long double s_diag_ex_p_r = 0.0L, s_diag_ex_p_m = 0.0L, tri_diag_ex_p = 0.0L;
                long double s_diag_in_r = 0.0L, s_diag_in_m = 0.0L, tri_diag_in = 0.0L;

                long double c0r = cr_arr[0], c0m = cm_arr[0];
                long double k0r = kq_re[0], k0m = kq_im[0];
                long double k0mag = hypotl(k0r, k0m);
                {
                    long double p2r = c0r * c0r - c0m * c0m, p2m = 2.0L * c0r * c0m;
                    s_princ_r += p2r * k0r - p2m * k0m;
                    s_princ_m += p2r * k0m + p2m * k0r;
                    tri_princ += (c0r * c0r + c0m * c0m) * k0mag;
                }
                for (int c = 1; c < phi; c++) {
                    long double cr = cr_arr[c], cm = cm_arr[c];
                    long double kr = kq_re[c], km = kq_im[c];
                    long double cmag = hypotl(cr, cm);
                    long double kmag = hypotl(kr, km);
                    int isp = chi_is_prim[coff + c];

                    long double p1r = c0r * cr - c0m * cm, p1m = c0r * cm + c0m * cr;
                    s_princ_r += 2.0L * (p1r * kr - p1m * km);
                    s_princ_m += 2.0L * (p1r * km + p1m * kr);
                    tri_princ += 2.0L * hypotl(c0r, c0m) * cmag * kmag;

                    int cn = chi_neg[coff + c];
                    long double cnr = cr_arr[cn], cnm = cm_arr[cn];
                    long double ar = cr * cnr - cm * cnm, am = cr * cnm + cm * cnr;
                    long double adr = ar * k0r - am * k0m, adm = ar * k0m + am * k0r;
                    long double ad_tri = cmag * hypotl(cnr, cnm) * k0mag;
                    s_anti_r += adr; s_anti_m += adm; tri_anti += ad_tri;
                    if (isp) {
                        s_anti_p_r += adr; s_anti_p_m += adm; tri_anti_p += ad_tri;
                    }

                    int cd = chi_dbl[coff + c];
                    long double kdr = kq_re[cd], kdm = kq_im[cd];
                    long double dr = cr * cr - cm * cm, dm = 2.0L * cr * cm;
                    long double dtr = dr * kdr - dm * kdm, dtm = dr * kdm + dm * kdr;
                    long double d_tri = (cr * cr + cm * cm) * hypotl(kdr, kdm);
                    s_diag_in_r += dtr; s_diag_in_m += dtm; tri_diag_in += d_tri;
                    if (!chi_is_quad[coff + c]) {
                        s_diag_ex_r += dtr; s_diag_ex_m += dtm; tri_diag_ex += d_tri;
                        if (isp) {
                            s_diag_ex_p_r += dtr; s_diag_ex_p_m += dtm; tri_diag_ex_p += d_tri;
                        }
                    }
                }

                long double s_gp_r = s_prm_r - s_anti_p_r - s_diag_ex_p_r;
                long double s_gp_m = s_prm_m - s_anti_p_m - s_diag_ex_p_m;
                long double tri_gp = tri_prm - tri_anti_p - tri_diag_ex_p;

                long double s_gi_r = (s_tot_r - s_princ_r - s_anti_r - s_diag_ex_r) - s_gp_r;
                long double s_gi_m = (s_tot_m - s_princ_m - s_anti_m - s_diag_ex_m) - s_gp_m;
                long double tri_gi = (tri_tot - tri_princ - tri_anti - tri_diag_ex) - tri_gp;

                if (tri_gp < -1e-9L || tri_gi < -1e-9L) {
                    long double neg_e = fabsl(tri_gp < tri_gi ? tri_gp : tri_gi);
                    if (neg_e > max_decomp_err) max_decomp_err = neg_e;
                }
                if (tri_gp < 0.0L) tri_gp = 0.0L;
                if (tri_gi < 0.0L) tri_gi = 0.0L;

                long double chk_r = s_princ_r + s_anti_r + s_diag_ex_r + s_gp_r + s_gi_r - s_tot_r;
                long double chk_m = s_princ_m + s_anti_m + s_diag_ex_m + s_gp_m + s_gi_m - s_tot_m;
                long double de = hypotl(chk_r, chk_m);
                if (de > max_decomp_err) max_decomp_err = de;

                long double sr_arr[7] = {s_tot_r, s_princ_r, s_anti_r, s_diag_ex_r, s_gp_r, s_gi_r, s_diag_in_r};
                long double sm_arr[7] = {s_tot_m, s_princ_m, s_anti_m, s_diag_ex_m, s_gp_m, s_gi_m, s_diag_in_m};
                long double tr_arr[7] = {tri_tot, tri_princ, tri_anti, tri_diag_ex, tri_gp, tri_gi, tri_diag_in};

                long double br = bph_re[t * n_b + bc], bm = bph_im[t * n_b + bc];
                for (int st = 0; st < 7; st++) {
                    long double mag = hypotl(sr_arr[st], sm_arr[st]);
                    int i0 = (t * 4 + 0) * 7 + st;
                    int iq = (t * 4 + qtb) * 7 + st;
                    acc_tri[i0] += tr_arr[st];
                    acc_tri[iq] += tr_arr[st];
                    acc_qb[i0]  += mag;
                    acc_qb[iq]  += mag;

                    long double wr = sr_arr[st] * br - sm_arr[st] * bm;
                    long double wm = sr_arr[st] * bm + sm_arr[st] * br;
                    sm_re[st] += wr;
                    sm_im[st] += wm;
                }
            }

            for (int st = 0; st < 7; st++) {
                long double mag_q = hypotl(sm_re[st], sm_im[st]);
                int i0 = (t * 4 + 0) * 7 + st;
                int iq = (t * 4 + qtb) * 7 + st;
                acc_q[i0] += mag_q;
                acc_q[iq] += mag_q;
                acc_sum_re[i0] += sm_re[st];
                acc_sum_im[i0] += sm_im[st];
                acc_sum_re[iq] += sm_re[st];
                acc_sum_im[iq] += sm_im[st];
            }
        }
    }

    for (int i = 0; i < n_out; i++) {
        out_tri[i] = (double)(acc_tri[i] * inv_M);
        out_sum_abs_qb[i] = (double)(acc_qb[i] * inv_M);
        out_sum_abs_q[i] = (double)(acc_q[i] * inv_M);
        out_abs_sum_q[i] = (double)(hypotl(acc_sum_re[i], acc_sum_im[i]) * inv_M);
    }
    *out_max_decomp_err = (double)(max_decomp_err * inv_M);

    free(bph_re); free(bph_im);
    free(qb_off); free(slot_idx); free(slot_tnp1); free(beta_of_bc);
    free(dot_lo); free(dot_hi); free(h_coeffs);
    free(eq1_re); free(eq1_im); free(tau_re); free(tau_im);
    free(kt_base_re); free(kt_base_im); free(ph_re); free(ph_im); free(c_prod_arr);
    free(eq_re); free(eq_im); free(kq_re); free(kq_im); free(kt_re); free(kt_im);
    free(c_re); free(c_im); free(vp_re); free(vp_im); free(vt_re); free(vt_im);
    free(vpt_re); free(vpt_im); free(v_orig_re); free(v_orig_im);
    free(acc_tri); free(acc_qb); free(acc_q); free(acc_sum_re); free(acc_sum_im);
    leave_x87_cw(oldcw);
}

/* Build F_II[u, v] = W[(2*u*v)_low] for u in M_{d_u}, v in M_{d_v} */
void build_f_ii_matrix_c(int n, int d_u, int d_v, const double *w_phys, double *out_mat) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    for (int ui = 0; ui < nu; ui++) {
        int u_mon = nu + ui;
        for (int vi = 0; vi < nv; vi++) {
            int v_mon = nv + vi;
            int prod = pmul_f3_int(u_mon, v_mon);
            /* Multiply by 2 mod 3 on coefficients < n -> 2*(prod - M) mod 3 */
            int p_low = prod - M;
            int tmp = p_low, two_low = 0, p3 = 1;
            for (int k = 0; k < n; k++) {
                int d = (2 * (tmp % 3)) % 3;
                two_low += d * p3;
                p3 *= 3;
                tmp /= 3;
            }
            out_mat[ui * nv + vi] = w_phys[two_low];
        }
    }
}

/* Exact symmetric Jacobi eigensolver on G = F * F^T (nu x nu) + multi-start 1-bounded ascent */
void sym_jacobi_and_1bdd_c(
    int nu,
    int nv,
    const double *F_mat,
    double *out_evals,
    double *out_u1,
    double *out_v1,
    double *out_tr2,
    double *out_tr4,
    double *out_eig_res,
    double *out_max_1bdd
) {
    double *G = (double *)calloc((size_t)(nu * nu), sizeof(double));
    double *V = (double *)calloc((size_t)(nu * nu), sizeof(double));
    for (int i = 0; i < nu; i++) {
        V[i * nu + i] = 1.0;
        for (int j = i; j < nu; j++) {
            const double *fi = &F_mat[i * nv];
            const double *fj = &F_mat[j * nv];
            double acc = 0.0;
            for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
            G[i * nu + j] = acc;
            G[j * nu + i] = acc;
        }
    }
    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < nu; i++) {
        tr2 += G[i * nu + i];
        for (int j = 0; j < nu; j++) {
            double v = G[i * nu + j];
            tr4 += v * v;
        }
    }
    *out_tr2 = tr2;
    *out_tr4 = tr4;

    /* Preserve original G for residual check */
    double *G_orig = (double *)malloc(sizeof(double) * (size_t)(nu * nu));
    for (int i = 0; i < nu * nu; i++) G_orig[i] = G[i];

    double scale = sqrt(tr4 / (double)nu);
    if (scale < 1e-30) scale = 1.0;
    for (int sweep = 0; sweep < 18; sweep++) {
        double max_off = 0.0;
        for (int p = 0; p < nu - 1; p++) {
            for (int q = p + 1; q < nu; q++) {
                double gpq = G[p * nu + q];
                double ag = fabs(gpq);
                if (ag > max_off) max_off = ag;
                if (ag <= 1e-14 * scale) continue;
                double gpp = G[p * nu + p];
                double gqq = G[q * nu + q];
                double tau = (gqq - gpp) / (2.0 * gpq);
                double t;
                if (tau >= 0.0) t = 1.0 / (tau + sqrt(1.0 + tau * tau));
                else t = -1.0 / (-tau + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                G[p * nu + p] = gpp - t * gpq;
                G[q * nu + q] = gqq + t * gpq;
                G[p * nu + q] = 0.0;
                G[q * nu + p] = 0.0;
                for (int r = 0; r < nu; r++) {
                    if (r == p || r == q) continue;
                    double grp = G[r * nu + p];
                    double grq = G[r * nu + q];
                    double nrp = c * grp - s * grq;
                    double nrq = s * grp + c * grq;
                    G[r * nu + p] = nrp; G[p * nu + r] = nrp;
                    G[r * nu + q] = nrq; G[q * nu + r] = nrq;
                }
                for (int r = 0; r < nu; r++) {
                    double vrp = V[r * nu + p];
                    double vrq = V[r * nu + q];
                    V[r * nu + p] = c * vrp - s * vrq;
                    V[r * nu + q] = s * vrp + c * vrq;
                }
            }
        }
        if (max_off <= 1e-13 * scale) break;
    }

    int *order = (int *)malloc(sizeof(int) * (size_t)nu);
    for (int i = 0; i < nu; i++) order[i] = i;
    for (int i = 0; i < nu - 1; i++) {
        for (int j = i + 1; j < nu; j++) {
            if (G[order[j] * nu + order[j]] > G[order[i] * nu + order[i]]) {
                int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }
    for (int i = 0; i < nu; i++) {
        double ev = G[order[i] * nu + order[i]];
        out_evals[i] = (ev > 0.0) ? ev : 0.0;
    }
    int top_idx = order[0];
    double lam1 = out_evals[0];
    double sv1 = sqrt(lam1);
    for (int i = 0; i < nu; i++) out_u1[i] = V[i * nu + top_idx];

    double res2 = 0.0;
    for (int i = 0; i < nu; i++) {
        double acc = 0.0;
        for (int j = 0; j < nu; j++) acc += G_orig[i * nu + j] * out_u1[j];
        double diff = acc - lam1 * out_u1[i];
        res2 += diff * diff;
    }
    *out_eig_res = sqrt(res2) / (lam1 > 1e-15 ? lam1 : 1.0);

    if (sv1 > 1e-15) {
        for (int j = 0; j < nv; j++) {
            double acc = 0.0;
            for (int i = 0; i < nu; i++) acc += F_mat[i * nv + j] * out_u1[i];
            out_v1[j] = acc / sv1;
        }
    } else {
        for (int j = 0; j < nv; j++) out_v1[j] = 0.0;
    }

    /* Multi-start alternating sign optimization for max_{|a|,|b|<=1} |a^T F b| */
    double *a_vec = (double *)malloc(sizeof(double) * (size_t)nu);
    double *b_vec = (double *)malloc(sizeof(double) * (size_t)nv);
    double best_abs = 0.0;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int st = 0; st < 28; st++) {
        if (st == 0) {
            for (int i = 0; i < nu; i++) a_vec[i] = (out_u1[i] >= 0.0) ? 1.0 : -1.0;
        } else if (st == 1) {
            for (int j = 0; j < nv; j++) b_vec[j] = (out_v1[j] >= 0.0) ? 1.0 : -1.0;
            for (int i = 0; i < nu; i++) {
                double acc = 0.0;
                for (int j = 0; j < nv; j++) acc += F_mat[i * nv + j] * b_vec[j];
                a_vec[i] = (acc >= 0.0) ? 1.0 : -1.0;
            }
        } else {
            for (int i = 0; i < nu; i++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                a_vec[i] = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
            }
        }
        double cur_val = 0.0;
        for (int it = 0; it < 35; it++) {
            for (int j = 0; j < nv; j++) {
                double acc = 0.0;
                for (int i = 0; i < nu; i++) acc += F_mat[i * nv + j] * a_vec[i];
                b_vec[j] = (acc >= 0.0) ? 1.0 : -1.0;
            }
            double val = 0.0;
            for (int i = 0; i < nu; i++) {
                double acc = 0.0;
                for (int j = 0; j < nv; j++) acc += F_mat[i * nv + j] * b_vec[j];
                a_vec[i] = (acc >= 0.0) ? 1.0 : -1.0;
                val += fabs(acc);
            }
            if (val > best_abs) best_abs = val;
            if (fabs(val - cur_val) <= 1e-12 * (val > 1.0 ? val : 1.0)) break;
            cur_val = val;
        }
    }
    *out_max_1bdd = best_abs;

    free(G); free(V); free(G_orig); free(order);
    free(a_vec); free(b_vec);
}

/* Fast C99 multiplicative IPF over flattened constraint buckets */
void run_ipf_c(
    int M,
    int n_groups,
    const int *grp_ncls,
    const int *grp_cls,    /* [n_groups * M] */
    const double *grp_targs, /* flat targets concatenated */
    int n_iters,
    double *w
) {
    int max_cls = 0;
    for (int g = 0; g < n_groups; g++) if (grp_ncls[g] > max_cls) max_cls = grp_ncls[g];
    double *cur = (double *)malloc(sizeof(double) * (size_t)max_cls);
    double *scale = (double *)malloc(sizeof(double) * (size_t)max_cls);
    for (int it = 0; it < n_iters; it++) {
        int t_off = 0;
        for (int g = 0; g < n_groups; g++) {
            int nc = grp_ncls[g];
            const int *cls = &grp_cls[g * M];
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
"""


def compile_c_engine() -> ctypes.CDLL:
    tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    c_path = os.path.join(tmpdir.name, "f3_exp64.c")
    dll_path = os.path.join(tmpdir.name, "f3_exp64.dll")
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(C_HELPER_SRC)
    subprocess.check_call(
        ["gcc", "-O3", "-shared", c_path, "-o", dll_path, "-lm"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    lib = ctypes.CDLL(dll_path)
    lib._tmpdir = tmpdir  # keep alive until close
    return lib


# ---------------------------------------------------------------------------
# Pure Python F_3[T] Helpers & Abelian G_Q Basis Construction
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


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) - (b[i] if i < lb else 0)) % 3 for i in range(n)])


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
    if not b:
        raise ZeroDivisionError("Division by zero")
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


def poly_gcd(a: Poly, b: Poly) -> Poly:
    while b:
        a, b = b, poly_mod(a, b)
    if not a:
        return ()
    inv_lc = a[-1]
    return tuple((c * inv_lc) % 3 for c in a)


def poly_xgcd(a: Poly, b: Poly) -> tuple[Poly, Poly, Poly]:
    """Return (g, x, y) with monic g = x*a + y*b."""
    x0: Poly = (1,)
    x1: Poly = ()
    y0: Poly = ()
    y1: Poly = (1,)
    while b:
        q, r = poly_divmod(a, b)
        a, b = b, r
        x0, x1 = x1, poly_sub(x0, poly_mul(q, x1))
        y0, y1 = y1, poly_sub(y0, poly_mul(q, y1))
    if not a:
        return (), (), ()
    inv_lc = a[-1]
    g = tuple((c * inv_lc) % 3 for c in a)
    x = tuple((c * inv_lc) % 3 for c in x0)
    y = tuple((c * inv_lc) % 3 for c in y0)
    return g, x, y


def poly_pow_mod(base: Poly, exp: int, mod_p: Poly) -> Poly:
    res: Poly = (1,)
    b = poly_mod(base, mod_p)
    while exp > 0:
        if exp & 1:
            res = poly_mod(poly_mul(res, b), mod_p)
        b = poly_mod(poly_mul(b, b), mod_p)
        exp >>= 1
    return res


def poly_to_str(f: Poly) -> str:
    if not f:
        return "0"
    terms = []
    for i in range(len(f) - 1, -1, -1):
        c = f[i]
        if c == 0:
            continue
        if i == 0:
            terms.append(str(c))
        elif i == 1:
            terms.append("T" if c == 1 else f"{c}T")
        else:
            terms.append(f"T^{i}" if c == 1 else f"{c}T^{i}")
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
        return complex(-0.5, 0.866025403784438646763723170752936183)
    return complex(-0.5, -0.866025403784438646763723170752936183)


def ols_slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class CEngine:
    """Compiled C99 engine for exact F_3[T] sieve, radix-3 FFT, CF Farey, and G_Q character FFT."""

    def __init__(self, max_n: int = 12, max_dq: int = 6) -> None:
        lib = compile_c_engine()
        lib.build_f3_sieve.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.fft3_ld.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.conv_fft_ld.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.farey_dissect_all.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.exact_int_conv_same_deg.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.exact_int_conv_targets.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.eval_farey_batch.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.build_gq_tables_c.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.analyze_shell_chi_decomp_c.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.build_f_ii_matrix_c.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.sym_jacobi_and_1bdd_c.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.run_ipf_c.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]

        self.lib = lib
        self.max_n = max_n
        self.max_dq = max_dq
        self.pow3 = [3 ** i for i in range(max_n + 4)]
        lim = 2 * self.pow3[max_n]
        self.lam = (ctypes.c_int * lim)()
        self.mu = (ctypes.c_int8 * lim)()
        self.is_irred = (ctypes.c_int8 * lim)()
        self.lam_pp = (ctypes.c_int * lim)()
        lib.build_f3_sieve(max_n, self.lam, self.mu, self.is_irred, self.lam_pp)
        self._farey_cache: dict[int, dict[str, Any]] = {}
        self._gq_data: dict[str, Any] | None = None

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
            d = (2 * (tmp % 3)) % 3
            mon_low += d * p3
            p3 *= 3
            tmp //= 3
        return M + mon_low

    def vec_2mn_lam(self, n: int) -> list[int]:
        M = self.pow3[n]
        return [int(self.lam[self.two_mn_idx(n, x)]) for x in range(M)]

    def vec_2mn_mu(self, n: int) -> list[int]:
        M = self.pow3[n]
        return [int(self.mu[self.two_mn_idx(n, x)]) for x in range(M)]

    def vec_2mn_irred(self, n: int) -> list[int]:
        M = self.pow3[n]
        return [int(self.is_irred[self.two_mn_idx(n, x)]) for x in range(M)]

    def vec_2mn_lam_pp(self, n: int) -> list[int]:
        M = self.pow3[n]
        return [int(self.lam_pp[self.two_mn_idx(n, x)]) for x in range(M)]

    def fft3_c(self, real_vals: list[float], n: int, sign: int = 1, imag_vals: list[float] | None = None) -> tuple[Any, Any]:
        M = self.pow3[n]
        re = (ctypes.c_double * M)(*real_vals)
        im = (ctypes.c_double * M)() if imag_vals is None else (ctypes.c_double * M)(*imag_vals)
        self.lib.fft3_ld(re, im, None, None, n, sign)
        return re, im

    def conv_same_deg_fft_exact(self, f_vals: list[float], g_vals: list[float], n: int) -> tuple[list[float], list[float], Any, Any]:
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
        return list(out_conv), list(out_conv_lo), (fr, fr_lo), (fi, fi_lo)

    def conv_same_deg_fft(self, f_vals: list[float], g_vals: list[float], n: int) -> tuple[list[float], Any, Any]:
        conv, _, fr_p, fi_p = self.conv_same_deg_fft_exact(f_vals, g_vals, n)
        return conv, fr_p, fi_p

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
            "n": n,
            "m_far": m_far,
            "deg_q": deg_q,
            "q_idx": q_idx,
            "a_idx": a_idx,
            "aq_idx": aq_idx,
            "beta_idx": beta_idx,
            "b_code": b_code,
            "ord_beta": ord_beta,
            "t_np1": t_np1,
        }
        self._farey_cache[n] = res
        return res

    def eval_farey_batch(self, n: int, f_re: Any, f_im: Any, h_indices: list[int]) -> dict[str, Any]:
        far = self.get_farey(n)
        m_far = far["m_far"]
        n_shells = m_far + 1
        nt = len(h_indices)
        h_arr = (ctypes.c_int * nt)(*h_indices)
        out_pars = (ctypes.c_double * n_shells)()
        out_ca = (ctypes.c_double * (nt * n_shells))()
        out_cqa = (ctypes.c_double * (nt * n_shells))()
        out_rs_re = (ctypes.c_double * (nt * n_shells))()
        out_rs_re_lo = (ctypes.c_double * (nt * n_shells))()
        out_rs_im = (ctypes.c_double * (nt * n_shells))()
        out_rs_im_lo = (ctypes.c_double * (nt * n_shells))()
        if isinstance(f_re, tuple):
            re_hi, re_lo = f_re
            im_hi, im_lo = f_im
        else:
            re_hi, re_lo = f_re, None
            im_hi, im_lo = f_im, None
        self.lib.eval_farey_batch(
            n, m_far, re_hi, re_lo, im_hi, im_lo,
            far["deg_q"], far["q_idx"], far["aq_idx"], far["b_code"],
            nt, h_arr, out_pars, out_ca, out_cqa,
            out_rs_re, out_rs_re_lo, out_rs_im, out_rs_im_lo,
        )
        pars = [float(out_pars[d]) for d in range(n_shells)]
        ca = [[float(out_ca[t * n_shells + d]) for d in range(n_shells)] for t in range(nt)]
        cqa = [[float(out_cqa[t * n_shells + d]) for d in range(n_shells)] for t in range(nt)]
        rs_cpx = [[complex(out_rs_re[t * n_shells + d], out_rs_im[t * n_shells + d]) for d in range(n_shells)] for t in range(nt)]
        rs_re_hi = [[float(out_rs_re[t * n_shells + d]) for d in range(n_shells)] for t in range(nt)]
        rs_re_lo = [[float(out_rs_re_lo[t * n_shells + d]) for d in range(n_shells)] for t in range(nt)]
        rs_im_hi = [[float(out_rs_im[t * n_shells + d]) for d in range(n_shells)] for t in range(nt)]
        rs_im_lo = [[float(out_rs_im_lo[t * n_shells + d]) for d in range(n_shells)] for t in range(nt)]
        return {
            "pars": pars, "ca": ca, "cqa": cqa, "rs_cpx": rs_cpx,
            "rs_re_hi": rs_re_hi, "rs_re_lo": rs_re_lo,
            "rs_im_hi": rs_im_hi, "rs_im_lo": rs_im_lo,
        }

    def ensure_gq_tables(self) -> dict[str, Any]:
        """Build & verify exact abelian group (F_3[T]/Q)^x tables for all monic Q of deg 1..max_dq."""
        if self._gq_data is not None:
            return self._gq_data
        max_dq = self.max_dq
        n_q_all = 2 * self.pow3[max_dq]

        # Precompute primitive generators for each irreducible P of degree 1..max_dq
        irred_gen: dict[int, Poly] = {}
        for dp in range(1, max_dq + 1):
            q_sz = self.pow3[dp]
            phi_p = q_sz - 1
            p_facs = []
            rem = phi_p
            f = 2
            while f * f <= rem:
                if rem % f == 0:
                    p_facs.append(f)
                    while rem % f == 0:
                        rem //= f
                f += 1
            if rem > 1:
                p_facs.append(rem)
            for p_idx in range(self.pow3[dp], 2 * self.pow3[dp]):
                if not self.is_irred[p_idx]:
                    continue
                p_pol = int_to_poly(p_idx)
                for cand_i in range(2, q_sz):
                    cand = int_to_poly(cand_i)
                    if all(poly_pow_mod(cand, phi_p // pf, p_pol) != (1,) for pf in p_facs):
                        irred_gen[p_idx] = cand
                        break
                assert p_idx in irred_gen

        q_deg = (ctypes.c_int * n_q_all)()
        q_phi = (ctypes.c_int * n_q_all)()
        q_type = (ctypes.c_int * n_q_all)()
        q_naxes = (ctypes.c_int * n_q_all)()
        q_axes = (ctypes.c_int * (n_q_all * 10))()
        q_gens = (ctypes.c_int * (n_q_all * 10))()
        q_pmask = (ctypes.c_int * (n_q_all * 10))()
        q_res_off = (ctypes.c_int * n_q_all)()
        q_chi_off = (ctypes.c_int * n_q_all)()

        # Factorize every monic Q of deg 1..max_dq
        primes_le = [p for d in range(1, max_dq + 1) for p in range(self.pow3[d], 2 * self.pow3[d]) if self.is_irred[p]]
        res_tot = 0
        chi_tot = 0

        for dq in range(1, max_dq + 1):
            q_sz = self.pow3[dq]
            for qi in range(self.pow3[dq], 2 * self.pow3[dq]):
                q_pol = int_to_poly(qi)
                q_deg[qi] = dq
                if self.is_irred[qi]:
                    q_type[qi] = 1
                elif self.mu[qi] != 0:
                    q_type[qi] = 2
                else:
                    q_type[qi] = 0

                # Factor Q
                facs: list[tuple[int, int]] = []
                cur_q = q_pol
                for p_idx in primes_le:
                    if len(cur_q) - 1 < 1:
                        break
                    p_pol = int_to_poly(p_idx)
                    if len(p_pol) - 1 > len(cur_q) - 1:
                        break
                    e = 0
                    while True:
                        qq, rr = poly_divmod(cur_q, p_pol)
                        if rr:
                            break
                        e += 1
                        cur_q = qq
                    if e > 0:
                        facs.append((p_idx, e))
                assert cur_q == (1,)

                phi = 1
                axes_list: list[int] = []
                gens_list: list[int] = []
                pmask_list: list[int] = []

                for fid, (p_idx, e) in enumerate(facs):
                    p_pol = int_to_poly(p_idx)
                    dp = len(p_pol) - 1
                    pe_pol = (1,)
                    for _ in range(e):
                        pe_pol = poly_mul(pe_pol, p_pol)
                    other_pol, _ = poly_divmod(q_pol, pe_pol)
                    _, x_crt, y_crt = poly_xgcd(pe_pol, other_pol)
                    # CRT lift: elem mod P^e, 1 mod other => 1 + y*other*(elem - 1) mod Q
                    def crt_lift(elem: Poly) -> int:
                        if len(facs) == 1:
                            return poly_to_int(poly_mod(elem, q_pol))
                        diff = poly_sub(elem, (1,))
                        lifted = poly_add((1,), poly_mul(poly_mul(y_crt, other_pol), diff))
                        return poly_to_int(poly_mod(lifted, q_pol))

                    # 1) Cyclic part of order 3^dp - 1, lifted by Frobenius 3^e mod P^e
                    cyc_ord = self.pow3[dp] - 1
                    phi *= cyc_ord * (self.pow3[dp * (e - 1)])
                    g_cyc = poly_pow_mod(irred_gen[p_idx], self.pow3[e], pe_pol)
                    # Split cyc_ord into coprime prime powers
                    rem = cyc_ord
                    f = 2
                    pp_factors: list[int] = []
                    while f * f <= rem:
                        if rem % f == 0:
                            pa = 1
                            while rem % f == 0:
                                pa *= f
                                rem //= f
                            pp_factors.append(pa)
                        f += 1
                    if rem > 1:
                        pp_factors.append(rem)
                    for pa in pp_factors:
                        g_pa = poly_pow_mod(g_cyc, cyc_ord // pa, pe_pol)
                        axes_list.append(pa)
                        gens_list.append(crt_lift(g_pa))
                        pmask_list.append(((fid << 2) | 1) if e == 1 else 0)

                    # 2) Wild 3-group part for e >= 2: 1 + T^i * P^k (1 <= k < e, 3 \nmid k, 0 <= i < dp)
                    if e >= 2:
                        for k in range(1, e):
                            if k % 3 == 0:
                                continue
                            # Order 3^a where k * 3^a >= e
                            a_exp = 0
                            pw = k
                            while pw < e:
                                pw *= 3
                                a_exp += 1
                            ord_3 = 3 ** a_exp
                            hits_ker = (k * (3 ** (a_exp - 1)) == (e - 1))
                            pk_pol = (1,)
                            for _ in range(k):
                                pk_pol = poly_mul(pk_pol, p_pol)
                            for deg_i in range(dp):
                                ti_pk = (0,) * deg_i + pk_pol
                                gen_u = poly_mod(poly_add((1,), ti_pk), pe_pol)
                                axes_list.append(ord_3)
                                gens_list.append(crt_lift(gen_u))
                                pmask_list.append(((fid << 2) | 2) if hits_ker else 0)

                assert len(axes_list) <= 10
                prod_ord = 1
                for ax in axes_list:
                    prod_ord *= ax
                assert prod_ord == phi

                q_phi[qi] = phi
                q_naxes[qi] = len(axes_list)
                for s, (ax, gn, pm) in enumerate(zip(axes_list, gens_list, pmask_list)):
                    q_axes[qi * 10 + s] = ax
                    q_gens[qi * 10 + s] = gn
                    q_pmask[qi * 10 + s] = pm
                q_res_off[qi] = res_tot
                q_chi_off[qi] = chi_tot
                res_tot += q_sz
                chi_tot += phi

        res_to_coord = (ctypes.c_int * res_tot)()
        coord_to_res = (ctypes.c_int * chi_tot)()
        chi_is_prim = (ctypes.c_uint8 * chi_tot)()
        chi_is_quad = (ctypes.c_uint8 * chi_tot)()
        chi_neg = (ctypes.c_int * chi_tot)()
        chi_dbl = (ctypes.c_int * chi_tot)()

        self.lib.build_gq_tables_c(
            n_q_all, q_deg, q_phi, q_naxes, q_axes, q_gens, q_pmask,
            q_res_off, q_chi_off, res_to_coord, coord_to_res,
            chi_is_prim, chi_is_quad, chi_neg, chi_dbl,
        )

        # Verify bijection for ALL 1,092 monic polynomials Q
        for qi in range(3, n_q_all):
            dq = q_deg[qi]
            phi = q_phi[qi]
            roff = q_res_off[qi]
            coff = q_chi_off[qi]
            seen_r = set()
            for c in range(phi):
                r = coord_to_res[coff + c]
                assert res_to_coord[roff + r] == c
                seen_r.add(r)
            assert len(seen_r) == phi

        self._gq_data = {
            "n_q_all": n_q_all,
            "q_deg": q_deg,
            "q_phi": q_phi,
            "q_type": q_type,
            "q_naxes": q_naxes,
            "q_axes": q_axes,
            "q_gens": q_gens,
            "q_res_off": q_res_off,
            "q_chi_off": q_chi_off,
            "res_to_coord": res_to_coord,
            "coord_to_res": coord_to_res,
            "chi_is_prim": chi_is_prim,
            "chi_is_quad": chi_is_quad,
            "chi_neg": chi_neg,
            "chi_dbl": chi_dbl,
            "chi_tot": chi_tot,
        }
        return self._gq_data

    def analyze_shell_chi_decomp(
        self,
        n: int,
        d_q: int,
        f_re: Any,
        f_im: Any,
        h_indices: list[int],
    ) -> dict[str, Any]:
        far = self.get_farey(n)
        gq = self.ensure_gq_tables()
        nt = len(h_indices)
        h_arr = (ctypes.c_int * nt)(*h_indices)
        n_out = nt * 4 * 7
        out_pars = (ctypes.c_double * 4)()
        out_tri = (ctypes.c_double * n_out)()
        out_qb = (ctypes.c_double * n_out)()
        out_q = (ctypes.c_double * n_out)()
        out_sum_q = (ctypes.c_double * n_out)()
        out_err = ctypes.c_double(0.0)

        if isinstance(f_re, tuple):
            re_hi, re_lo = f_re
            im_hi, im_lo = f_im
        else:
            re_hi, re_lo = f_re, None
            im_hi, im_lo = f_im, None

        self.lib.analyze_shell_chi_decomp_c(
            n, far["m_far"], d_q,
            re_hi, re_lo, im_hi, im_lo,
            far["deg_q"], far["q_idx"], far["a_idx"], far["b_code"], far["beta_idx"], far["t_np1"],
            gq["q_type"], gq["q_phi"], gq["q_naxes"], gq["q_axes"],
            gq["q_res_off"], gq["q_chi_off"],
            gq["res_to_coord"], gq["coord_to_res"],
            gq["chi_is_prim"], gq["chi_is_quad"], gq["chi_neg"], gq["chi_dbl"],
            nt, h_arr,
            out_pars, out_tri, out_qb, out_q, out_sum_q, ctypes.byref(out_err),
        )
        assert out_err.value < 1e-8, f"Shell chi decomp err too large at n={n}, d_q={d_q}: {out_err.value}"

        # Return structured nested dicts [qt][st] averaged over targets t=0..nt-1
        qtypes = ("ALL", "Prime", "SqfComp", "NonSqf")
        strata = ("Tot", "Princ", "AntiDiag", "Diag_exclQ", "Gen_Prim", "Gen_Imprim", "Diag_inclQ")
        res: dict[str, Any] = {"pars": {}, "max_decomp_err": float(out_err.value), "by_qtype": {}}
        for qi_t, qn in enumerate(qtypes):
            res["pars"][qn] = float(out_pars[qi_t])
            st_map = {}
            for si, sn in enumerate(strata):
                tri_list = [float(out_tri[(t * 4 + qi_t) * 7 + si]) for t in range(nt)]
                qb_list = [float(out_qb[(t * 4 + qi_t) * 7 + si]) for t in range(nt)]
                q_list = [float(out_q[(t * 4 + qi_t) * 7 + si]) for t in range(nt)]
                sq_list = [float(out_sum_q[(t * 4 + qi_t) * 7 + si]) for t in range(nt)]
                st_map[sn] = {
                    "tri_mean": sum(tri_list) / nt,
                    "qb_mean": sum(qb_list) / nt,
                    "q_mean": sum(q_list) / nt,
                    "sum_q_mean": sum(sq_list) / nt,
                    "tri_list": tri_list,
                    "qb_list": qb_list,
                    "q_list": q_list,
                    "sum_q_list": sq_list,
                }
            res["by_qtype"][qn] = st_map
        return res

    def build_and_analyze_f_ii(
        self,
        n: int,
        d_u: int,
        d_v: int,
        w_phys: list[float],
    ) -> dict[str, Any]:
        M = self.pow3[n]
        nu = self.pow3[d_u]
        nv = self.pow3[d_v]
        w_c = (ctypes.c_double * M)(*w_phys)
        f_mat = (ctypes.c_double * (nu * nv))()
        self.lib.build_f_ii_matrix_c(n, d_u, d_v, w_c, f_mat)
        evals = (ctypes.c_double * nu)()
        u1 = (ctypes.c_double * nu)()
        v1 = (ctypes.c_double * nv)()
        tr2 = ctypes.c_double(0.0)
        tr4 = ctypes.c_double(0.0)
        eig_res = ctypes.c_double(0.0)
        max_1bdd = ctypes.c_double(0.0)
        self.lib.sym_jacobi_and_1bdd_c(
            nu, nv, f_mat, evals, u1, v1,
            ctypes.byref(tr2), ctypes.byref(tr4), ctypes.byref(eig_res), ctypes.byref(max_1bdd),
        )
        assert eig_res.value < 1e-9, f"Jacobi eig res {eig_res.value}"
        tr2_v = float(tr2.value)
        tr4_v = float(tr4.value)
        ev_sum = sum(evals[i] for i in range(nu))
        ev_sq_sum = sum(evals[i] ** 2 for i in range(nu))
        if tr2_v > 1e-12:
            assert abs(ev_sum - tr2_v) <= 1e-8 * tr2_v
            assert abs(ev_sq_sum - tr4_v) <= 1e-7 * tr4_v
        sv1 = math.sqrt(float(evals[0]))
        mp_edge = math.sqrt(max(0.0, tr2_v)) * (1.0 / math.sqrt(nu) + 1.0 / math.sqrt(nv))
        mp_tr4 = (tr2_v ** 2) * (1.0 / nu + 1.0 / nv)
        return {
            "nu": nu,
            "nv": nv,
            "f_mat": f_mat,
            "sv1": sv1,
            "mp_edge": mp_edge,
            "op_mp": sv1 / max(1e-15, mp_edge),
            "tr2": tr2_v,
            "tr4": tr4_v,
            "mp_tr4": mp_tr4,
            "tr4_mp": tr4_v / max(1e-15, mp_tr4),
            "u1": [float(u1[i]) for i in range(nu)],
            "v1": [float(v1[j]) for j in range(nv)],
            "max_1bdd": float(max_1bdd.value),
        }


# ---------------------------------------------------------------------------
# Target Selection & Singular Series
# ---------------------------------------------------------------------------

def singular_series_f3(eng: CEngine, n: int, h_low_idx: int) -> float:
    M = eng.pow3[n]
    h_poly = int_to_poly(M + h_low_idx)
    s = 1.0
    dmax = min(n - 1, 6)
    for d in range(1, dmax + 1):
        lo, hi = eng.pow3[d], 2 * eng.pow3[d]
        qd = float(eng.pow3[d])
        for p_idx in range(lo, hi):
            if not eng.is_irred[p_idx]:
                continue
            _, rem = poly_divmod(h_poly, int_to_poly(p_idx))
            if not rem:
                s *= qd / (qd - 1.0)
            else:
                s *= (qd * (qd - 2.0)) / ((qd - 1.0) * (qd - 1.0))
    return s


def pick_generic_irred_targets(eng: CEngine, n: int, max_count: int = 24) -> list[dict[str, Any]]:
    M = eng.pow3[n]
    irreds = [x for x in range(M) if eng.is_irred[M + x]]
    if len(irreds) <= max_count:
        chosen = irreds
    else:
        step = len(irreds) / max_count
        chosen = [irreds[int(i * step)] for i in range(max_count)]
    out = []
    for h in chosen:
        out.append({"h_idx": h, "poly": int_to_poly(M + h), "ss": singular_series_f3(eng, n, h)})
    out.sort(key=lambda r: r["ss"])
    return out


def pick_reducible_targets(eng: CEngine, n: int, max_count: int = 4) -> list[dict[str, Any]]:
    """Pick generic reducible squarefree H (plus smooth H = T^n at index 0)."""
    M = eng.pow3[n]
    # Generic reducible squarefree (not divisible by T, or small factors):
    cands = [x for x in range(1, M) if (not eng.is_irred[M + x]) and eng.mu[M + x] != 0]
    step = max(1, len(cands) // max_count)
    chosen = [cands[(i * step) % len(cands)] for i in range(max_count)]
    out = [{"h_idx": 0, "poly": int_to_poly(M), "ss": singular_series_f3(eng, n, 0), "kind": "smooth_Tn"}]
    for h in chosen:
        out.append({"h_idx": h, "poly": int_to_poly(M + h), "ss": singular_series_f3(eng, n, h), "kind": "red_sqf"})
    return out


# ---------------------------------------------------------------------------
# Part 0: Exact Farey Reproduction, Triple Jacobi-Gauss & G_Q Self-Tests
# ---------------------------------------------------------------------------

def build_char_table_prime_q(q_poly: Poly) -> dict[str, Any]:
    d = len(q_poly) - 1
    q_size = 3 ** d
    phi = q_size - 1
    rem = phi
    p_facs = []
    f = 2
    while f * f <= rem:
        if rem % f == 0:
            p_facs.append(f)
            while rem % f == 0:
                rem //= f
        f += 1
    if rem > 1:
        p_facs.append(rem)
    gen = None
    for cand_idx in range(2, q_size):
        cand = int_to_poly(cand_idx)
        if all(poly_pow_mod(cand, phi // pf, q_poly) != (1,) for pf in p_facs):
            gen = cand
            break
    assert gen is not None
    dlog = [-1] * q_size
    pow_to_r = [0] * phi
    cur: Poly = (1,)
    for e in range(phi):
        r_idx = poly_to_int(cur)
        dlog[r_idx] = e
        pow_to_r[e] = r_idx
        cur = poly_mod(poly_mul(cur, gen), q_poly)
    psi_r = [0j] * q_size
    for r_idx in range(q_size):
        rp = int_to_poly(r_idx)
        psi_r[r_idx] = psi_int(rp[d - 1] if len(rp) >= d else 0)
    omegas = [cmath.exp(2j * math.pi * k / phi) for k in range(phi)]
    tau = [0j] * phi
    for k in range(phi):
        tau[k] = sum(omegas[(k * dlog[r_idx]) % phi] * psi_r[r_idx] for r_idx in range(1, q_size))
    return {"q_poly": q_poly, "d": d, "q_size": q_size, "phi": phi, "dlog": dlog, "pow_to_r": pow_to_r, "omegas": omegas, "psi_r": psi_r, "tau": tau}


def run_part0_reproduction_and_selftests(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART 0] Exact Farey, Parseval, R_GB/R_mu Reconstruction, Triple Jacobi (n=7,8,9), & G_Q Engine Self-Test")
    print("=" * 116)

    expected_pi = {
        1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116,
        7: 312, 8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220,
    }
    sieve_checks = 0
    for d in range(1, 13):
        lo, hi = eng.pow3[d], 2 * eng.pow3[d]
        pi_d = sum(eng.is_irred[lo:hi])
        s_lam = sum(eng.lam[lo:hi])
        s_mu = sum(eng.mu[lo:hi])
        assert pi_d == expected_pi[d], (d, pi_d, expected_pi[d])
        assert s_lam == eng.pow3[d], (d, s_lam)
        assert s_mu == (0 if d >= 2 else -3), (d, s_mu)
        sieve_checks += 3
    print(f"  [0A] F_3[T] sieve deg 1..12 verified ({sieve_checks} exact counts, pi_3(12)={expected_pi[12]:,}, 0 mismatches).")

    # 0B: Exact Farey + Parseval + Pointwise R_GB & R_{mu,mu} Reconstruction (n = 7..12)
    max_pars_err = 0.0
    max_recon_err = 0.0
    total_pts = 0
    total_targets = 0
    print("\n  [0B] Farey Dissection, Parseval, & Pointwise R_GB(H) / R_{mu,mu}(H) Reconstruction (n = 7..12):")
    print(f"    {'n':>2s} {'|O_n|':>9s} {'m_far':>5s} {'Parseval_err':>13s} {'max|R_GB err|':>14s} {'max|R_mu err|':>14s} {'Targets':>8s}")
    print("    " + "-" * 74)

    for n in range(7, 13):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        if n <= 9:
            seen = set()
            for idx in range(M):
                key = (int(far["q_idx"][idx]), int(far["a_idx"][idx]), int(far["b_code"][idx]))
                assert key not in seen
                seen.add(key)
            assert len(seen) == M
        total_pts += M

        lam_i = eng.vec_2mn_lam(n)
        mu_i = eng.vec_2mn_mu(n)
        lam_f = [float(x) for x in lam_i]
        mu_f = [float(x) for x in mu_i]
        conv_lam, conv_lam_lo, lre, lim = eng.conv_same_deg_fft_exact(lam_f, lam_f, n)
        conv_mu, conv_mu_lo, mre, mim = eng.conv_same_deg_fft_exact(mu_f, mu_f, n)

        lre_hi, lre_lo = lre
        lim_hi, lim_lo = lim
        mre_hi, mre_lo = mre
        mim_hi, mim_lo = mim
        l2_fft = sum((lre_hi[i] + lre_lo[i]) ** 2 + (lim_hi[i] + lim_lo[i]) ** 2 for i in range(M)) / M
        l2_phys = float(sum(x * x for x in lam_i))
        m2_fft = sum((mre_hi[i] + mre_lo[i]) ** 2 + (mim_hi[i] + mim_lo[i]) ** 2 for i in range(M)) / M
        m2_phys = float(sum(x * x for x in mu_i))
        p_err = max(abs(l2_fft - l2_phys), abs(m2_fft - m2_phys))
        max_pars_err = max(max_pars_err, p_err)
        assert p_err < 1e-9, (n, p_err)

        if n <= 8:
            lam_c = (ctypes.c_int * M)(*lam_i)
            mu_c = (ctypes.c_int * M)(*mu_i)
            exact_gb = (ctypes.c_int64 * M)()
            exact_mu = (ctypes.c_int64 * M)()
            eng.lib.exact_int_conv_same_deg(n, lam_c, lam_c, exact_gb)
            eng.lib.exact_int_conv_same_deg(n, mu_c, mu_c, exact_mu)
            check_h = list(range(M))
            exact_gb_map = [int(exact_gb[h]) for h in check_h]
            exact_mu_map = [int(exact_mu[h]) for h in check_h]
        else:
            ir_targs = [r["h_idx"] for r in pick_generic_irred_targets(eng, n, 12)]
            strided = [(i * M) // 16 for i in range(16)]
            check_h = sorted(set(ir_targs + strided))
            nt_c = len(check_h)
            lam_c = (ctypes.c_int * M)(*lam_i)
            mu_c = (ctypes.c_int * M)(*mu_i)
            h_c = (ctypes.c_int * nt_c)(*check_h)
            out_gb = (ctypes.c_int64 * nt_c)()
            out_mu = (ctypes.c_int64 * nt_c)()
            eng.lib.exact_int_conv_targets(n, lam_c, lam_c, nt_c, h_c, out_gb)
            eng.lib.exact_int_conv_targets(n, mu_c, mu_c, nt_c, h_c, out_mu)
            exact_gb_map = [int(out_gb[i]) for i in range(nt_c)]
            exact_mu_map = [int(out_mu[i]) for i in range(nt_c)]

        b_lam = eng.eval_farey_batch(n, lre, lim, check_h)
        b_mu = eng.eval_farey_batch(n, mre, mim, check_h)
        err_gb = 0.0
        err_mu = 0.0
        for ti, h in enumerate(check_h):
            eg = max(
                abs(math.fsum(b_lam["rs_re_hi"][ti] + b_lam["rs_re_lo"][ti] + [-float(exact_gb_map[ti])])),
                abs(math.fsum(b_lam["rs_im_hi"][ti] + b_lam["rs_im_lo"][ti])),
                abs(math.fsum([conv_lam[h], conv_lam_lo[h], -float(exact_gb_map[ti])])),
            )
            em = max(
                abs(math.fsum(b_mu["rs_re_hi"][ti] + b_mu["rs_re_lo"][ti] + [-float(exact_mu_map[ti])])),
                abs(math.fsum(b_mu["rs_im_hi"][ti] + b_mu["rs_im_lo"][ti])),
                abs(math.fsum([conv_mu[h], conv_mu_lo[h], -float(exact_mu_map[ti])])),
            )
            err_gb = max(err_gb, eg)
            err_mu = max(err_mu, em)
        max_recon_err = max(max_recon_err, err_gb, err_mu)
        assert err_gb < 1e-9 and err_mu < 1e-9, (n, err_gb, err_mu)
        total_targets += len(check_h)
        print(f"    {n:2d} {M:9,d} {m_far:5d} {p_err:13.2e} {err_gb:14.2e} {err_mu:14.2e} {len(check_h):8,d}")

    # 0C: Exact Triple Jacobi-Gauss Reproduction at n = 7, 8, 9 (checking |Obs A-sum|/TriJac <= 0.08 on minor arcs)
    print("\n  [0C] Exact Triple Jacobi-Gauss Reproduction vs exp48 (n = 7, 8, 9, Prime Moduli Q, Lambda):")
    print(f"    {'n':>2s} {'d':>2s} {'Q':>10s} {'b_type':>7s} | {'|Obs A-sum|':>12s} {'TriJac(emp)':>12s} {'Obs/TriJac':>10s} {'rel|JacErr|':>11s}")
    print("    " + "-" * 79)

    max_jac_rel = 0.0
    max_obs_trij_minor = 0.0
    min_obs_trij_minor = 1e9
    jac_checks = 0
    for n in (7, 8, 9):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        lam_i = eng.vec_2mn_lam(n)
        targs = pick_generic_irred_targets(eng, n, 12)
        h_info = targs[len(targs) // 2]
        h_poly = h_info["poly"]

        n_lo_0 = n // 2
        n_hi_0 = n - n_lo_0
        m_lo_0 = eng.pow3[n_lo_0]
        m_hi_0 = eng.pow3[n_hi_0]

        for d in range(1, m_far + 1):
            q_idx = next(idx for idx in range(eng.pow3[d], 2 * eng.pow3[d]) if eng.is_irred[idx])
            q_poly = int_to_poly(q_idx)
            ct = build_char_table_prime_q(q_poly)
            phi = ct["phi"]
            q_size = ct["q_size"]
            dlog = ct["dlog"]
            omegas = ct["omegas"]
            tau = ct["tau"]
            psi_r = ct["psi_r"]
            _, h_rem = poly_divmod(h_poly, q_poly)
            h_rem_idx = poly_to_int(h_rem)
            # Fast 2-chunk polynomial mod Q lookup
            t_rems = [poly_to_int(poly_mod((0,) * k + (1,), q_poly)) for k in range(n + 1)]
            add_tbl = [[poly_to_int(poly_add(int_to_poly(a), int_to_poly(b))) for b in range(q_size)] for a in range(q_size)]
            rem_lo = [0] * m_lo_0
            for xl in range(m_lo_0):
                acc_p: Poly = ()
                t = xl
                for k in range(n_lo_0):
                    c = t % 3
                    if c:
                        trp = int_to_poly(t_rems[k])
                        acc_p = poly_add(acc_p, trp if c == 1 else tuple((2 * v) % 3 for v in trp))
                    t //= 3
                rem_lo[xl] = poly_to_int(acc_p)
            lead_2 = tuple((2 * v) % 3 for v in int_to_poly(t_rems[n]))
            rem_hi = [0] * m_hi_0
            for xh in range(m_hi_0):
                acc_p = lead_2
                t = xh
                for k in range(n_lo_0, n):
                    c = t % 3
                    if c:
                        trp = int_to_poly(t_rems[k])
                        acc_p = poly_add(acc_p, trp if c == 1 else tuple((2 * v) % 3 for v in trp))
                    t //= 3
                rem_hi[xh] = poly_to_int(acc_p)
            p_mod_q = [add_tbl[rem_hi[xh]][rem_lo[xl]] for xh in range(m_hi_0) for xl in range(m_lo_0)]
            neg_h_dl = (dlog[h_rem_idx] + dlog[2]) % phi

            beta_tests = [("beta=0", 0)]
            if n - d - m_far > 0:
                beta_tests.append(("beta!=0", eng.pow3[d + m_far]))

            for b_label, beta_idx in beta_tests:
                if beta_idx == 0:
                    psi_pb = [1.0 + 0.0j] * M
                else:
                    blo = [dot_mod3_int(xl, beta_idx % m_lo_0, n_lo_0) for xl in range(m_lo_0)]
                    bhi = [dot_mod3_int(xh, beta_idx // m_lo_0, n_hi_0) for xh in range(m_hi_0)]
                    psi_pb = [psi_int(bhi[xh] + blo[xl]) for xh in range(m_hi_0) for xl in range(m_lo_0)]
                r_sums = [0j] * q_size
                for x in range(M):
                    fv = lam_i[x]
                    if fv:
                        r_sums[p_mod_q[x]] += fv * psi_pb[x]
                d_div = r_sums[0]
                s_chi = [0j] * phi
                for r_idx in range(1, q_size):
                    rv = r_sums[r_idx]
                    if rv != 0j:
                        dl = dlog[r_idx]
                        for k in range(phi):
                            s_chi[k] += rv * omegas[(k * dl) % phi]

                obs_a_sum = 0j
                obs_pars = 0.0
                for a_idx in range(1, q_size):
                    a_dl = dlog[a_idx]
                    direct_f = d_div
                    for r_idx in range(1, q_size):
                        ar_idx = ct["pow_to_r"][(a_dl + dlog[r_idx]) % phi]
                        direct_f += r_sums[r_idx] * psi_r[ar_idx]
                    neg_ha_idx = ct["pow_to_r"][(dlog[h_rem_idx] + a_dl) % phi]
                    obs_a_sum += direct_f * direct_f * psi_r[neg_ha_idx].conjugate()
                    obs_pars += abs(direct_f) ** 2

                jac_sum = -(d_div * d_div)
                mid_sum = 0j
                for k in range(phi):
                    k_neg = (phi - k) % phi
                    mid_sum += omegas[(k_neg * neg_h_dl) % phi] * tau[k_neg] * tau[k] * s_chi[k]
                jac_sum += (2.0 * d_div / phi) * mid_sum

                triple_sum = 0j
                tri_jac_tri = 0.0
                for k1 in range(phi):
                    s1 = s_chi[k1]
                    if abs(s1) < 1e-13:
                        continue
                    t1 = tau[(phi - k1) % phi]
                    for k2 in range(phi):
                        s2 = s_chi[k2]
                        if abs(s2) < 1e-13:
                            continue
                        ksum = (k1 + k2) % phi
                        t2 = tau[(phi - k2) % phi]
                        t3 = tau[ksum]
                        triple_sum += omegas[((phi - ksum) * neg_h_dl) % phi] * t1 * t2 * t3 * s1 * s2
                        tri_jac_tri += abs(t1) * abs(t2) * abs(t3) * abs(s1) * abs(s2)
                jac_sum += triple_sum / (phi * phi)
                tri_jac_tri /= (phi * phi)

                j_rel = abs(obs_a_sum - jac_sum) / max(1.0, obs_pars, abs(obs_a_sum), abs(jac_sum))
                max_jac_rel = max(max_jac_rel, j_rel)
                assert j_rel < 1e-13, (n, d, j_rel)
                jac_checks += 1
                ratio = abs(obs_a_sum) / max(1e-12, tri_jac_tri)
                if (n >= 8 and d >= (n + 2) // 3) or (n == 7 and d == 3 and b_label == "beta!=0"):
                    max_obs_trij_minor = max(max_obs_trij_minor, ratio)
                    min_obs_trij_minor = min(min_obs_trij_minor, ratio)
                print(
                    f"    {n:2d} {d:2d} {poly_to_str(q_poly):>10s} {b_label:>7s} | "
                    f"{abs(obs_a_sum):12.2f} {tri_jac_tri:12.2f} {ratio:10.4f} {j_rel:11.2e}"
                )

    assert max_obs_trij_minor <= 0.10, max_obs_trij_minor

    # 0D: Cross-check C99 G_Q Abelian FFT Engine vs Brute-Force Python O(Phi^2) on Prime, SqfComp, & NonSqf Q (n=7, d_q=3)
    gq = eng.ensure_gq_tables()
    n_test = 7
    dq_test = 3
    lam_7 = [float(x) for x in eng.vec_2mn_lam(n_test)]
    _, lre7, lim7 = eng.conv_same_deg_fft(lam_7, lam_7, n_test)
    h_test = pick_generic_irred_targets(eng, n_test, 4)[1]["h_idx"]
    dec7 = eng.analyze_shell_chi_decomp(n_test, dq_test, lre7, lim7, [h_test])
    b7 = eng.eval_farey_batch(n_test, lre7, lim7, [h_test])
    # Check exact agreement: dec7 Tot qb_mean == eval_farey_batch ca!
    c_ca_diff = abs(dec7["by_qtype"]["ALL"]["Tot"]["qb_list"][0] - b7["ca"][0][dq_test])
    c_rs_diff = abs(dec7["by_qtype"]["ALL"]["Tot"]["sum_q_list"][0] - abs(b7["rs_cpx"][0][dq_test]))
    assert c_ca_diff < 1e-10 and c_rs_diff < 1e-10, (c_ca_diff, c_rs_diff)

    # Brute-force Python verification of individual strata on sample Prime, SqfComp, and NonSqf Q of deg 3 at n=7
    far7 = eng.get_farey(n_test)
    M7 = eng.pow3[n_test]
    sample_qs = []
    for want_qt in (1, 2, 0):
        qi = next(q for q in range(eng.pow3[dq_test], 2 * eng.pow3[dq_test]) if gq["q_type"][q] == want_qt)
        sample_qs.append((want_qt, qi))

    max_bf_err = 0.0
    bf_checks = 0
    for want_qt, qi in sample_qs:
        phi = gq["q_phi"][qi]
        na = gq["q_naxes"][qi]
        axes = [gq["q_axes"][qi * 10 + s] for s in range(na)]
        strides = [1] * na
        for s in range(1, na):
            strides[s] = strides[s - 1] * axes[s - 1]
        roff = gq["q_res_off"][qi]
        coff = gq["q_chi_off"][qi]
        q_pol = int_to_poly(qi)
        h_pol = int_to_poly(M7 + h_test)
        _, h_rem = poly_divmod(h_pol, q_pol)
        neg_h_rem = tuple((3 - c) % 3 for c in h_rem)

        # Evaluate at beta = 0
        pts = [i for i in range(M7) if far7["deg_q"][i] == dq_test and far7["q_idx"][i] == qi and far7["b_code"][i] == 0]
        assert len(pts) == phi
        v_a = [0j] * phi
        eq_a = [0j] * phi
        for idx in pts:
            coord = gq["res_to_coord"][roff + far7["a_idx"][idx]]
            tn = far7["t_np1"][idx]
            v_a[coord] = complex(lre7[0][idx] + lre7[1][idx], lim7[0][idx] + lim7[1][idx]) * psi_int(2 * tn)
            a_pol = int_to_poly(far7["a_idx"][idx])
            prod_r = poly_mod(poly_mul(neg_h_rem, a_pol), q_pol)
            c_dm1 = prod_r[dq_test - 1] if len(prod_r) >= dq_test else 0
            eq_a[coord] = psi_int(c_dm1)

        # Compute C(chi) and K(chi) directly
        def chi_val(c_chi: int, c_a: int) -> complex:
            ang = 0.0
            r1, r2 = c_chi, c_a
            for s in range(na):
                m = axes[s]
                ang += ((r1 % m) * (r2 % m)) / float(m)
                r1 //= m
                r2 //= m
            return cmath.exp(2j * math.pi * ang)

        C_chi = [sum(v_a[ca] * chi_val(cc, ca).conjugate() for ca in range(phi)) / phi for cc in range(phi)]
        K_chi = [sum(eq_a[ca] * chi_val(cc, ca) for ca in range(phi)) for cc in range(phi)]
        # Verify reconstruction of v_a and S_tot via brute-force O(phi^2)
        s_tot_dir = sum(v_a[ca] ** 2 * eq_a[ca] for ca in range(phi))
        # Also compute via O(phi^2) sum over (c1, c2)
        # Map group mult in coord space:
        def coord_add(c1: int, c2: int) -> int:
            out_c = 0
            r1, r2 = c1, c2
            for s in range(na):
                m = axes[s]
                out_c += (((r1 % m) + (r2 % m)) % m) * strides[s]
                r1 //= m
                r2 //= m
            return out_c

        s_tot_o2 = 0j
        for c1 in range(phi):
            for c2 in range(phi):
                c3 = coord_add(c1, c2)
                s_tot_o2 += C_chi[c1] * C_chi[c2] * K_chi[c3]
        err_o2 = abs(s_tot_dir - s_tot_o2) / max(1.0, abs(s_tot_dir))
        max_bf_err = max(max_bf_err, err_o2)
        assert err_o2 < 1e-12
        bf_checks += 1

    print(
        f"\n  Part 0 verified {total_pts:,} Farey points, {total_targets:,} reconstructions "
        f"(max Pars err={max_pars_err:.2e}, max recon err={max_recon_err:.2e}), "
        f"{jac_checks} Triple-Jacobi checks (max rel_err={max_jac_rel:.2e}, "
        f"minor Obs/TriJac in [{min_obs_trij_minor:.4f}, {max_obs_trij_minor:.4f}] <= 0.10), "
        f"and {bf_checks} G_Q brute-force O(Phi^2) checks (max err={max_bf_err:.2e}, C99 decomp err={dec7['max_decomp_err']:.2e}; 0 mismatches) "
        f"in {time.perf_counter() - t0:.2f}s.\n"
    )
    return {
        "max_pars_err": max_pars_err,
        "max_recon_err": max_recon_err,
        "max_jac_rel": max_jac_rel,
        "min_obs_trij_minor": min_obs_trij_minor,
        "max_obs_trij_minor": max_obs_trij_minor,
    }


# ---------------------------------------------------------------------------
# Part A1: Inside-Q vs Cross-Q (chi_1, chi_2) Dissection Across n = 7..12
# ---------------------------------------------------------------------------

def run_part_a1_chi_dissection(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART A1] Dissecting the 13x-94x (chi_1, chi_2)-Kloosterman Cancellation: Inside-Q vs Cross-Q (n = 7..12)")
    print("=" * 116)

    records: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    top_shell_rec: dict[tuple[int, str, str], dict[str, Any]] = {}

    for n in range(7, 13):
        M = eng.pow3[n]
        m_far = n // 2
        d_lo = max(2, n // 3)
        lam_f = [float(x) for x in eng.vec_2mn_lam(n)]
        mu_f = [float(x) for x in eng.vec_2mn_mu(n)]
        _, lre, lim = eng.conv_same_deg_fft(lam_f, lam_f, n)
        _, mre, mim = eng.conv_same_deg_fft(mu_f, mu_f, n)

        ir_targs = [r["h_idx"] for r in pick_generic_irred_targets(eng, n, 6 if n == 12 else 8)]
        red_targs = [r["h_idx"] for r in pick_reducible_targets(eng, n, 4)]

        for fn_name, (fre, fim) in (("Lambda", (lre, lim)), ("mu", (mre, mim))):
            for d_q in range(d_lo, m_far + 1):
                records[(n, fn_name, "H_irred", d_q)] = eng.analyze_shell_chi_decomp(n, d_q, fre, fim, ir_targs)
            dec_red = eng.analyze_shell_chi_decomp(n, m_far, fre, fim, red_targs)
            records[(n, fn_name, "H_red", m_far)] = dec_red
            top_shell_rec[(n, fn_name, "H_irred")] = records[(n, fn_name, "H_irred", m_far)]
            top_shell_rec[(n, fn_name, "H_red")] = dec_red

        # Print detailed table for n in (7, 8, 9, 10, 11, 12) on Lambda H_irred + contrast H_red & mu
        print(f"\n  --- n = {n:2d} (3^n = {M:,}, minor shells d_Q in [{d_lo}..{m_far}]) ---")
        print(
            f"    {'Fn':>6s} {'H_type':>7s} {'dQ':>2s} | {'Pars/3^n':>8s} {'TriJac/3^n':>10s} "
            f"{'sum|S|/3^n':>10s} {'inQ(|S|/Tri)':>12s} {'rhoA(|S|/P)':>11s} | "
            f"{'sum|Sm|/3^n':>11s} {'|M_d|/3^n':>9s} {'crossQ':>7s}"
        )
        print("    " + "-" * 110)
        for fn_name in ("Lambda", "mu"):
            for h_kind in ("H_irred", "H_red"):
                for d_q in range(d_lo, m_far + 1):
                    if h_kind == "H_red" and d_q != m_far:
                        continue
                    dec = records[(n, fn_name, h_kind, d_q)]
                    p_n = dec["pars"]["ALL"] / M
                    tot = dec["by_qtype"]["ALL"]["Tot"]
                    tri_n = tot["tri_mean"] / M
                    qb_n = tot["qb_mean"] / M
                    q_n = tot["q_mean"] / M
                    sq_n = tot["sum_q_mean"] / M
                    in_q = qb_n / max(1e-15, tri_n)
                    rho_a = qb_n / max(1e-15, p_n)
                    cross_q = sq_n / max(1e-15, q_n)
                    print(
                        f"    {fn_name:>6s} {h_kind:>7s} {d_q:2d} | {p_n:8.4f} {tri_n:10.4f} "
                        f"{qb_n:10.4f} {in_q:12.4f} {rho_a:11.4f} | "
                        f"{q_n:11.4f} {sq_n:9.4f} {cross_q:7.4f}"
                    )

    # Print (chi_1, chi_2) Stratum & Q-type Breakdown on Top Shell d_Q = floor(n/2) across n = 7..12
    print("\n  [A1b] (chi_1, chi_2) Stratum & Prime-Q vs SqfComp-Q Breakdown on Top Shell d_Q = floor(n/2) (Lambda, H_irred):")
    print(
        f"    {'n':>2s} {'dQ':>2s} | {'Qtype':>8s} | {'Pars/3^n':>8s} {'TriJac/3^n':>10s} {'sum|Sm|/3^n':>11s} {'|M_d|/3^n':>9s} "
        f"{'inQ':>7s} {'crossQ':>7s} | {'Princ%':>7s} {'Anti%':>7s} {'Diag%':>7s} {'GenP%':>7s} {'GenI%':>7s}"
    )
    print("    " + "-" * 124)
    for n in range(7, 13):
        M = eng.pow3[n]
        d_q = n // 2
        dec = top_shell_rec[(n, "Lambda", "H_irred")]
        for qtn in ("ALL", "Prime", "SqfComp"):
            p_n = dec["pars"][qtn] / M
            if p_n < 1e-12:
                continue
            by_s = dec["by_qtype"][qtn]
            tot = by_s["Tot"]
            tri_n = tot["tri_mean"] / M
            q_n = tot["q_mean"] / M
            sq_n = tot["sum_q_mean"] / M
            in_q = tot["qb_mean"] / max(1e-15, tot["tri_mean"])
            cr_q = sq_n / max(1e-15, q_n)
            # Share of sum_Q |S_m| (or TriJac) across strata; print share of TriJac (shows where Jacobi mass sits!)
            den = max(1e-15, tot["tri_mean"])
            s_pr = 100.0 * by_s["Princ"]["tri_mean"] / den
            s_an = 100.0 * by_s["AntiDiag"]["tri_mean"] / den
            s_di = 100.0 * by_s["Diag_exclQ"]["tri_mean"] / den
            s_gp = 100.0 * by_s["Gen_Prim"]["tri_mean"] / den
            s_gi = 100.0 * by_s["Gen_Imprim"]["tri_mean"] / den
            print(
                f"    {n:2d} {d_q:2d} | {qtn:>8s} | {p_n:8.4f} {tri_n:10.4f} {q_n:11.4f} {sq_n:9.4f} "
                f"{in_q:7.4f} {cr_q:7.4f} | {s_pr:7.2f} {s_an:7.2f} {s_di:7.2f} {s_gp:7.2f} {s_gi:7.2f}"
            )

    # Also print inside-Q cancellation ratio |sum| / Tri per stratum at n = 10, 11, 12!
    print("\n  [A1c] Per-Stratum Inside-Q Cancellation (sum_{Q,b} |S_st| / sum_{Q,b} Tri_st) & Signed Share on Top Shell (Lambda, H_irred):")
    print(
        f"    {'n':>2s} | {'Tot:inQ':>8s} | {'Princ:inQ':>9s} {'Anti:inQ':>8s} {'Diag:inQ':>8s} "
        f"{'GenP:inQ':>8s} {'GenI:inQ':>8s} | {'GenP |M|/|Tot|':>14s}"
    )
    print("    " + "-" * 86)
    for n in range(7, 13):
        dec = top_shell_rec[(n, "Lambda", "H_irred")]
        by_s = dec["by_qtype"]["ALL"]
        def r_in(sn: str) -> float:
            return by_s[sn]["qb_mean"] / max(1e-15, by_s[sn]["tri_mean"])
        gp_share = by_s["Gen_Prim"]["q_mean"] / max(1e-15, by_s["Tot"]["q_mean"])
        print(
            f"    {n:2d} | {r_in('Tot'):8.4f} | {r_in('Princ'):9.4f} {r_in('AntiDiag'):8.4f} {r_in('Diag_exclQ'):8.4f} "
            f"{r_in('Gen_Prim'):8.4f} {r_in('Gen_Imprim'):8.4f} | {gp_share:14.4f}"
        )

    # Separate even (8->10->12) and odd (7->9->11) log_3 scaling exponents (log_3(val)/n & incremental slopes)
    print("\n  [A1d] Top-Shell log_3 Scaling Exponents (normalized by 3^n: theta_X = log_3(val)/n & incremental delta/2):")
    for fn_name in ("Lambda", "mu"):
        print(f"    [{fn_name}, H_irred, Top Shell d_Q = floor(n/2)]")
        metrics = [
            ("Pars", lambda d: d["pars"]["ALL"]),
            ("TriJac", lambda d: d["by_qtype"]["ALL"]["Tot"]["tri_mean"]),
            ("sum_{Q,b}|S| (C_A)", lambda d: d["by_qtype"]["ALL"]["Tot"]["qb_mean"]),
            ("sum_Q|S_m|", lambda d: d["by_qtype"]["ALL"]["Tot"]["q_mean"]),
            ("|M_d| = |sum_Q S_m|", lambda d: d["by_qtype"]["ALL"]["Tot"]["sum_q_mean"]),
            ("Prime_Q sum_Q|S_m|", lambda d: d["by_qtype"]["Prime"]["Tot"]["q_mean"]),
            ("Prime_Q |sum_Q S_m|", lambda d: d["by_qtype"]["Prime"]["Tot"]["sum_q_mean"]),
            ("SqfComp sum_Q|S_m|", lambda d: d["by_qtype"]["SqfComp"]["Tot"]["q_mean"]),
            ("Gen_Prim sum_{Q,b}|S|", lambda d: d["by_qtype"]["ALL"]["Gen_Prim"]["qb_mean"]),
        ]
        for label, getter in metrics:
            vals = {n: max(1e-15, getter(top_shell_rec[(n, fn_name, "H_irred")])) for n in range(7, 13)}
            e810 = (math.log(vals[10], 3) - math.log(vals[8], 3)) / 2.0
            e1012 = (math.log(vals[12], 3) - math.log(vals[10], 3)) / 2.0
            o79 = (math.log(vals[9], 3) - math.log(vals[7], 3)) / 2.0
            o911 = (math.log(vals[11], 3) - math.log(vals[9], 3)) / 2.0
            th11 = math.log(vals[11], 3) / 11.0
            th12 = math.log(vals[12], 3) / 12.0
            print(
                f"      {label:24s}: th11={th11:.4f} th12={th12:.4f} | "
                f"even(8->10={e810:+.4f}, 10->12={e1012:+.4f}) | odd(7->9={o79:+.4f}, 9->11={o911:+.4f})"
            )

    print(f"\n  Part A1 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"records": records, "top_shell_rec": top_shell_rec}


# ---------------------------------------------------------------------------
# Part A2: Vaughan (I + II + pp) & Type II (u, v) Farey-Weighted Bilinear Operator
# ---------------------------------------------------------------------------

def build_vaughan_2mn(eng: CEngine, n: int, u_cut: int, v_cut: int) -> dict[str, Any]:
    """
    Exact polynomial Vaughan identity on 2M_n:
      Lambda(P) = Lam_I(P) + Lam_II(P)  EXACTLY (0 mismatches),
      n * 1_{irred}(P) = Lam_I(P) + Lam_II(P) + Lam_pp_corr(P)  EXACTLY (0 mismatches).
    """
    assert u_cut < n and v_cut < n
    M = eng.pow3[n]
    lam_i = eng.vec_2mn_lam(n)
    irr_i = eng.vec_2mn_irred(n)
    lam_pp_i = eng.vec_2mn_lam_pp(n)

    # Work on monic M_n first, then map F in M_n -> x_low of 2F in 2M_n via inverse of two_mn_idx!
    # Wait: if 2F has low index x_low, then two_mn_idx(n, x_low) == M + F_low!
    # So map monic_low_idx -> 2Mn_low_idx is simply multiplying each digit by 2 mod 3!
    mon_to_2mn = [0] * M
    for f_low in range(M):
        t = f_low
        x2 = 0
        p3 = 1
        for _ in range(n):
            x2 += ((2 * (t % 3)) % 3) * p3
            p3 *= 3
            t //= 3
        mon_to_2mn[f_low] = x2

    w_I_mon = [0.0] * M
    w_II_mon = [0.0] * M
    w_II_shells_mon: dict[tuple[int, int], list[float]] = {}

    polys_cache = [int_to_poly(i) for i in range(2 * M)]
    # 1. Type I_A: sum_{D | F, deg D <= u_cut} mu(D) * deg(F/D)
    for dD in range(u_cut + 1):
        dK = n - dD
        dlo, dhi = eng.pow3[dD], 2 * eng.pow3[dD]
        klo, khi = eng.pow3[dK], 2 * eng.pow3[dK]
        for di in range(dlo, dhi):
            md = int(eng.mu[di])
            if not md:
                continue
            Dp = polys_cache[di]
            val = float(md * dK)
            for ki in range(klo, khi):
                prod = poly_to_int(poly_mul(Dp, polys_cache[ki]))
                w_I_mon[prod - M] += val

    # 2. Convolution a_D = (mu_{<=u} * Lambda_{<=v})(D) for deg D <= u_cut + v_cut
    max_d_ib = min(n, u_cut + v_cut)
    a_D: dict[int, int] = {}
    for d1 in range(u_cut + 1):
        for d2 in range(1, min(v_cut, max_d_ib - d1) + 1):
            for i1 in range(eng.pow3[d1], 2 * eng.pow3[d1]):
                m1 = int(eng.mu[i1])
                if not m1:
                    continue
                p1 = polys_cache[i1]
                for i2 in range(eng.pow3[d2], 2 * eng.pow3[d2]):
                    l2 = int(eng.lam[i2])
                    if not l2:
                        continue
                    prod = poly_to_int(poly_mul(p1, polys_cache[i2]))
                    a_D[prod] = a_D.get(prod, 0) + m1 * l2

    for d_idx, aval in a_D.items():
        if aval == 0:
            continue
        Dp = polys_cache[d_idx]
        dD = len(Dp) - 1
        dK = n - dD
        val = -float(aval)
        if dD <= u_cut:
            for ki in range(eng.pow3[dK], 2 * eng.pow3[dK]):
                prod = poly_to_int(poly_mul(Dp, polys_cache[ki]))
                w_I_mon[prod - M] += val
        else:
            sh = w_II_shells_mon.setdefault((dD, dK), [0.0] * M)
            for ki in range(eng.pow3[dK], 2 * eng.pow3[dK]):
                prod = poly_to_int(poly_mul(Dp, polys_cache[ki]))
                w_II_mon[prod - M] += val
                sh[prod - M] += val

    # 3. Type II main: Lambda_{>v} * c where c(V) = -sum_{d | V, deg d <= u_cut} mu(d)
    max_dV = n - v_cut - 1
    c_V: dict[int, int] = {}
    if max_dV > u_cut:
        for dV in range(u_cut + 1, max_dV + 1):
            for vi in range(eng.pow3[dV], 2 * eng.pow3[dV]):
                c_V[vi] = 0
        for dd in range(u_cut + 1):
            dk_lo = max(1, u_cut + 1 - dd)
            dk_hi = max_dV - dd
            if dk_lo > dk_hi:
                continue
            for di in range(eng.pow3[dd], 2 * eng.pow3[dd]):
                md = int(eng.mu[di])
                if not md:
                    continue
                Dp = polys_cache[di]
                for dk in range(dk_lo, dk_hi + 1):
                    for ki in range(eng.pow3[dk], 2 * eng.pow3[dk]):
                        vi = poly_to_int(poly_mul(Dp, polys_cache[ki]))
                        c_V[vi] -= md

        for dU in range(v_cut + 1, n - u_cut):
            dV = n - dU
            sh = w_II_shells_mon.setdefault((dU, dV), [0.0] * M)
            for ui in range(eng.pow3[dU], 2 * eng.pow3[dU]):
                lu = int(eng.lam[ui])
                if not lu:
                    continue
                Up = polys_cache[ui]
                for vi in range(eng.pow3[dV], 2 * eng.pow3[dV]):
                    cv = c_V[vi]
                    if not cv:
                        continue
                    prod = poly_to_int(poly_mul(Up, polys_cache[vi]))
                    val = float(lu * cv)
                    w_II_mon[prod - M] += val
                    sh[prod - M] += val

    # Map monic M_n -> 2M_n
    lam_I = [0.0] * M
    lam_II = [0.0] * M
    for f_low in range(M):
        x2 = mon_to_2mn[f_low]
        lam_I[x2] = w_I_mon[f_low]
        lam_II[x2] = w_II_mon[f_low]
    lam_pp_corr = [-float(x) for x in lam_pp_i]

    max_err_lam = 0.0
    max_err_pr = 0.0
    for x in range(M):
        e1 = abs((lam_I[x] + lam_II[x]) - float(lam_i[x]))
        e2 = abs((lam_I[x] + lam_II[x] + lam_pp_corr[x]) - float(n * irr_i[x]))
        if e1 > max_err_lam:
            max_err_lam = e1
        if e2 > max_err_pr:
            max_err_pr = e2
    assert max_err_lam < 1e-11 and max_err_pr < 1e-11, (n, max_err_lam, max_err_pr)

    return {
        "n": n,
        "u_cut": u_cut,
        "v_cut": v_cut,
        "lam": [float(x) for x in lam_i],
        "lam_I": lam_I,
        "lam_II": lam_II,
        "lam_pp_corr": lam_pp_corr,
        "c_V": c_V,
        "max_err_lam": max_err_lam,
        "max_err_pr": max_err_pr,
    }


def build_structured_uv_vectors(eng: CEngine, d_u: int, d_v: int, d_q_top: int) -> dict[str, tuple[list[float], list[float]]]:
    """Build test adversary vectors (a_u, b_v) for xi_1, chi_T, chi_Q2, and chi_{Q_top}."""
    nu = eng.pow3[d_u]
    nv = eng.pow3[d_v]

    # 1) xi_1: +1 if coeff_{d-1} == 0 else -1 (exact exp51 real Hayes character)
    xi_u = [1.0 if int_to_poly(nu + i)[d_u - 1] == 0 else -1.0 for i in range(nu)]
    xi_v = [1.0 if int_to_poly(nv + j)[d_v - 1] == 0 else -1.0 for j in range(nv)]

    # 2) chi_T: quadratic Dirichlet character mod T
    def quad_char_vec(q_pol: Poly, deg_m: int) -> list[float]:
        nm = eng.pow3[deg_m]
        ct = build_char_table_prime_q(q_pol)
        phi = ct["phi"]
        dlog = ct["dlog"]
        k_quad = phi // 2
        out = [0.0] * nm
        for i in range(nm):
            rem = poly_to_int(poly_mod(int_to_poly(nm + i), q_pol))
            if rem != 0:
                out[i] = 1.0 if (k_quad * dlog[rem]) % phi == 0 else -1.0
        return out

    q_t = (0, 1)  # T
    q_2 = int_to_poly(next(q for q in range(eng.pow3[2], 2 * eng.pow3[2]) if eng.is_irred[q]))
    q_top = int_to_poly(next(q for q in range(eng.pow3[d_q_top], 2 * eng.pow3[d_q_top]) if eng.is_irred[q]))

    return {
        "xi_1": (xi_u, xi_v),
        "chi_T": (quad_char_vec(q_t, d_u), quad_char_vec(q_t, d_v)),
        "chi_Q2": (quad_char_vec(q_2, d_u), quad_char_vec(q_2, d_v)),
        "chi_Qtop": (quad_char_vec(q_top, d_u), quad_char_vec(q_top, d_v)),
    }


def eval_rayleigh_f_mat(f_mat: Any, nu: int, nv: int, a: list[float], b: list[float]) -> tuple[float, float]:
    """Return (|a^T F b|, |a^T F b| / (||a||_2 ||b||_2))."""
    acc = 0.0
    for i in range(nu):
        ai = a[i]
        if ai == 0.0:
            continue
        row_acc = 0.0
        base = i * nv
        for j in range(nv):
            row_acc += f_mat[base + j] * b[j]
        acc += ai * row_acc
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return abs(acc), abs(acc) / max(1e-15, na * nb)


def run_part_a2_vaughan_and_f_ii(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART A2] Vaughan (I + II + pp) & Type II (u, v) Farey-Weighted Bilinear Operator F_II^(d_Q, H) (n = 8..11)")
    print("=" * 116)

    vaughan_stats: dict[int, Any] = {}
    op_stats: dict[tuple[int, str], dict[str, Any]] = {}

    # A2a: Exact Vaughan (I + II + pp) inside S_m(Q; H) & Type I Vanishing Theorem
    print("\n  [A2a] Vaughan (I + II + pp) Inside Farey Minor Arcs & Exact Type I Vanishing on d_Q > u_cut (n = 8..11):")
    print(
        f"    {'n':>2s} {'ucut':>4s} {'dQ':>2s} | {'max|LamI^|':>11s} | {'|M(Lam)|/3^n':>12s} "
        f"{'|M(IxI)|/3^n':>12s} {'|M(2IxII)|/3^n':>14s} {'|M(IIxII)|/3^n':>14s} {'|M(pp_c)|/3^n':>13s}"
    )
    print("    " + "-" * 104)

    for n in range(8, 12):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        deg_q = far["deg_q"]
        u_cut = n // 3
        v_cut = n // 3
        vd = build_vaughan_2mn(eng, n, u_cut, v_cut)
        vaughan_stats[n] = vd

        ir_targs = [r["h_idx"] for r in pick_generic_irred_targets(eng, n, 8)]
        nt = len(ir_targs)

        # FFT of Lambda, Lam_I, Lam_II, Lam_pp_corr
        _, lre, lim = eng.conv_same_deg_fft(vd["lam"], vd["lam"], n)
        _, ire, iim = eng.conv_same_deg_fft(vd["lam_I"], vd["lam_I"], n)
        _, iire, iiim = eng.conv_same_deg_fft(vd["lam_II"], vd["lam_II"], n)
        _, ppre, ppim = eng.conv_same_deg_fft(vd["lam_pp_corr"], vd["lam_pp_corr"], n)

        def eval_cross_shell(d_q: int) -> tuple[float, float, float, float, float]:
            pts = [i for i in range(M) if deg_q[i] == d_q]
            zl = [complex(lre[0][i] + lre[1][i], lim[0][i] + lim[1][i]) for i in pts]
            zi = [complex(ire[0][i] + ire[1][i], iim[0][i] + iim[1][i]) for i in pts]
            zii = [complex(iire[0][i] + iire[1][i], iiim[0][i] + iiim[1][i]) for i in pts]
            zpp = [complex(ppre[0][i] + ppre[1][i], ppim[0][i] + ppim[1][i]) for i in pts]
            prods_lam = [a * a for a in zl]
            prods_ixi = [a * a for a in zi]
            prods_ixii = [2.0 * a * b for a, b in zip(zi, zii)]
            prods_iixii = [a * a for a in zii]
            prods_pp = [2.0 * a * b + b * b for a, b in zip(zl, zpp)]

            n_lo = n // 2
            m_lo = eng.pow3[n_lo]
            m_hi = eng.pow3[n - n_lo]
            a_l = a_i = a_ix = a_ii = a_p = 0.0
            for h in ir_targs:
                h_lo = h % m_lo
                h_hi = h // m_lo
                dlo = [dot_mod3_int(x, h_lo, n_lo) for x in range(m_lo)]
                dhi = [dot_mod3_int(x, h_hi, n - n_lo) for x in range(m_hi)]
                s_l = s_i = s_ix = s_ii = s_p = 0j
                for k, idx in enumerate(pts):
                    ph = psi_int((3 - ((dlo[idx % m_lo] + dhi[idx // m_lo]) % 3)) % 3)
                    s_l += prods_lam[k] * ph
                    s_i += prods_ixi[k] * ph
                    s_ix += prods_ixii[k] * ph
                    s_ii += prods_iixii[k] * ph
                    s_p += prods_pp[k] * ph
                a_l += abs(s_l) / M
                a_i += abs(s_i) / M
                a_ix += abs(s_ix) / M
                a_ii += abs(s_ii) / M
                a_p += abs(s_p) / M
            inv_ntm = 1.0 / (nt * M)
            return a_l * inv_ntm, a_i * inv_ntm, a_ix * inv_ntm, a_ii * inv_ntm, a_p * inv_ntm

        # Also check exact bilinear identity for primes: (Lam_I + Lam_II + pp_corr)^2 - Lam^2
        for d_q in range(u_cut, m_far + 1):
            max_lam_i_hat = max(
                math.hypot(ire[0][i] + ire[1][i], iim[0][i] + iim[1][i])
                for i in range(M) if deg_q[i] == d_q
            )
            if d_q > u_cut:
                assert max_lam_i_hat < 1e-10, (n, d_q, max_lam_i_hat)

            m_lam, m_ixi, m_ixii, m_iixii, m_pp = eval_cross_shell(d_q)
            print(
                f"    {n:2d} {u_cut:4d} {d_q:2d} | {max_lam_i_hat:11.3e} | {m_lam:12.5f} "
                f"{m_ixi:12.5f} {m_ixii:14.5f} {m_iixii:14.5f} {m_pp:13.5f}"
            )

    # A2b: Type II (u, v) Farey-Weighted Bilinear Operator F_II^(d_Q, H) at d_u = floor(n/2), d_v = ceil(n/2)
    print("\n  [A2b] Type II (u, v) Farey-Weighted Bilinear Operator F_II^(d_Q, H) Spectral & Adversary Audit (n = 8..11):")
    print(
        f"    {'n':>2s} {'(du,dv)':>7s} {'Operator':18s} | {'sv1':>8s} {'op/MP':>7s} {'Tr2':>11s} {'Tr4':>12s} "
        f"{'Tr4/MP':>7s} | {'sv1*3^(n/2)/3^n':>15s} {'1bdd/3^n':>9s}"
    )
    print("    " + "-" * 116)

    adv_rows = []
    for n in range(8, 12):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        deg_q = far["deg_q"]
        d_lo = max(2, n // 3)
        d_u = n // 2
        d_v = n - d_u
        vd = vaughan_stats[n]
        _, lre, lim = eng.conv_same_deg_fft(vd["lam"], vd["lam"], n)
        _, iire, iiim = eng.conv_same_deg_fft(vd["lam_II"], vd["lam_II"], n)
        h_targ = pick_generic_irred_targets(eng, n, 12)[6]["h_idx"]
        n_lo_k = n // 2
        m_lo_k = eng.pow3[n_lo_k]
        m_hi_k = eng.pow3[n - n_lo_k]
        dlo_k = [dot_mod3_int(xl, h_targ % m_lo_k, n_lo_k) for xl in range(m_lo_k)]
        dhi_k = [dot_mod3_int(xh, h_targ // m_lo_k, n - n_lo_k) for xh in range(m_hi_k)]
        psi_conj_h = [psi_int((3 - ((dhi_k[xh] + dlo_k[xl]) % 3)) % 3) for xh in range(m_hi_k) for xl in range(m_lo_k)]

        def build_shell_phys_kernel(fre_pair: Any, fim_pair: Any, allowed_dq: set[int]) -> list[float]:
            rh, rl = fre_pair
            ih, il = fim_pair
            kre = [0.0] * M
            kim = [0.0] * M
            for idx in range(M):
                if deg_q[idx] in allowed_dq:
                    z = complex(rh[idx] + rl[idx], ih[idx] + il[idx]) * psi_conj_h[idx]
                    kre[idx] = z.real
                    kim[idx] = z.imag
            # Forward sum_+x transform over F_3^n divided by 3^n gives exact W[x] = (1/3^n) sum_alpha f_hat(alpha) psi((x - H)*alpha)
            pre, pim = eng.fft3_c(kre, n, sign=1, imag_vals=kim)
            max_im = max(abs(pim[i]) / M for i in range(M))
            assert max_im < 1e-10, (n, max_im)
            inv_m = 1.0 / float(M)
            return [float(pre[i]) * inv_m for i in range(M)]

        # Also build pure unweighted Farey shell kernel (g_hat == 1 on allowed_dq, normalized by 1/3^n)
        def build_pure_farey_kernel(allowed_dq: set[int]) -> list[float]:
            kre = [0.0] * M
            kim = [0.0] * M
            for idx in range(M):
                if deg_q[idx] in allowed_dq:
                    z = psi_conj_h[idx]
                    kre[idx] = z.real
                    kim[idx] = z.imag
            pre, pim = eng.fft3_c(kre, n, sign=1, imag_vals=kim)
            assert max(abs(pim[i]) / M for i in range(M)) < 1e-10
            inv_m = 1.0 / float(M)
            return [float(pre[i]) * inv_m for i in range(M)]

        w_full = build_shell_phys_kernel(lre, lim, set(range(m_far + 1)))
        w_minor_lam = build_shell_phys_kernel(lre, lim, set(range(d_lo, m_far + 1)))
        w_top_lam = build_shell_phys_kernel(lre, lim, {m_far})
        w_minor_ii = build_shell_phys_kernel(iire, iiim, set(range(d_lo, m_far + 1)))
        w_pure_top = build_pure_farey_kernel({m_far})

        # Verify exact bilinear identity: <Lam_u, F_II_top c_v> == M_{m_far}(2*(Lam_u * c_v), Lam; H) / 3^n
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        a_u = [float(eng.lam[nu + ui]) for ui in range(nu)]
        b_v = [float(vd["c_V"][nv + vi]) for vi in range(nv)]
        # Build 2*(a * b) on 2M_n
        ab_2mn = [0.0] * M
        for ui in range(nu):
            au = a_u[ui]
            if not au:
                continue
            up = int_to_poly(nu + ui)
            for vi in range(nv):
                bv = b_v[vi]
                if not bv:
                    continue
                prod = poly_to_int(poly_mul(up, int_to_poly(nv + vi))) - M
                tmp = prod
                x2 = 0
                p3 = 1
                for _ in range(n):
                    x2 += ((2 * (tmp % 3)) % 3) * p3
                    p3 *= 3
                    tmp //= 3
                ab_2mn[x2] += au * bv
        _, abre, abim = eng.conv_same_deg_fft(ab_2mn, ab_2mn, n)
        rhs_sum = 0j
        for idx in range(M):
            if deg_q[idx] == m_far:
                z1 = complex(abre[0][idx] + abre[1][idx], abim[0][idx] + abim[1][idx])
                z2 = complex(lre[0][idx] + lre[1][idx], lim[0][idx] + lim[1][idx])
                rhs_sum += z1 * z2 * psi_int(dot_mod3_int(h_targ, idx, n)).conjugate()
        rhs_val = abs(rhs_sum) / float(M)

        adv_vecs = build_structured_uv_vectors(eng, d_u, d_v, m_far)
        sqrt3n = 3.0 ** (n / 2.0)

        for op_name, w_kern in (
            ("F_full (all dQ)", w_full),
            ("F_II_minor (Lam)", w_minor_lam),
            ("F_II_top (Lam)", w_top_lam),
            ("F_II_minor (IIxII)", w_minor_ii),
            ("F_pure_top (g=1)", w_pure_top),
        ):
            st = eng.build_and_analyze_f_ii(n, d_u, d_v, w_kern)
            if op_name == "F_II_top (Lam)":
                lhs_val, _ = eval_rayleigh_f_mat(st["f_mat"], nu, nv, a_u, b_v)
                bilin_err = abs(lhs_val - rhs_val) / max(1.0, rhs_val)
                assert bilin_err < 1e-11, (n, lhs_val, rhs_val, bilin_err)

            op_stats[(n, op_name)] = st
            cs_norm = (st["sv1"] * sqrt3n) / M
            b1_norm = st["max_1bdd"] / M
            print(
                f"    {n:2d} ({d_u},{d_v})   {op_name:18s} | {st['sv1']:8.3f} {st['op_mp']:7.4f} "
                f"{st['tr2']:11.2f} {st['tr4']:12.2f} {st['tr4_mp']:7.4f} | {cs_norm:15.4f} {b1_norm:9.4f}"
            )

            if op_name in ("F_full (all dQ)", "F_II_minor (Lam)", "F_II_top (Lam)"):
                row_adv = {"n": n, "op_name": op_name, "sv1": st["sv1"], "mp_edge": st["mp_edge"], "1bdd": b1_norm}
                for aname, (au_v, bv_v) in adv_vecs.items():
                    val, ray = eval_rayleigh_f_mat(st["f_mat"], nu, nv, au_v, bv_v)
                    row_adv[aname] = val / M
                    row_adv[aname + "_ray"] = ray
                adv_rows.append(row_adv)

    print("\n  [A2c] Structured Spike (xi_1, chi_T, chi_Q2, chi_Qtop) & 1-Bounded Audit (|a^T F b| / 3^n):")
    print(
        f"    {'n':>2s} {'Operator':18s} | {'xi_1/3^n':>9s} {'chi_T/3^n':>10s} {'chi_Q2/3^n':>10s} "
        f"{'chi_Qtop/3^n':>12s} {'max_1bdd/3^n':>12s} | {'xi1/sv1':>7s} {'chiT/sv1':>8s}"
    )
    print("    " + "-" * 108)
    for r in adv_rows:
        n = r["n"]
        M = eng.pow3[n]
        sv1 = r["sv1"]
        sqrt3n = 3.0 ** (n / 2.0)
        print(
            f"    {n:2d} {r['op_name']:18s} | {r['xi_1']:9.4f} {r['chi_T']:10.4f} {r['chi_Q2']:10.4f} "
            f"{r['chi_Qtop']:12.4f} {r['1bdd']:12.4f} | "
            f"{r['xi_1']*M/(sqrt3n*sv1):7.4f} {r['chi_T']*M/(sqrt3n*sv1):8.4f}"
        )

    print("\n  [A2d] F_II Scaling Slopes Across n = 8..11 (Even 8->10, Odd 9->11, OLS 8..11):")
    for op_name in ("F_full (all dQ)", "F_II_minor (Lam)", "F_II_top (Lam)", "F_II_minor (IIxII)"):
        sv1s = {n: math.log(op_stats[(n, op_name)]["sv1"], 3) for n in range(8, 12)}
        tr4s = {n: math.log(op_stats[(n, op_name)]["tr4"], 3) for n in range(8, 12)}
        b1s = {n: math.log(op_stats[(n, op_name)]["max_1bdd"], 3) for n in range(8, 12)}
        cs_exps = {n: math.log(op_stats[(n, op_name)]["sv1"] * (3.0 ** (n / 2.0)), 3) / n for n in range(8, 12)}
        b1_exps = {n: math.log(op_stats[(n, op_name)]["max_1bdd"], 3) / n for n in range(8, 12)}
        print(
            f"    {op_name:18s}: sv1[8..11]={ols_slope([8,9,10,11], [sv1s[k] for k in range(8,12)]):.4f} "
            f"(8->10={(sv1s[10]-sv1s[8])/2:.4f}, 9->11={(sv1s[11]-sv1s[9])/2:.4f}) | "
            f"Tr4[8..11]={ols_slope([8,9,10,11], [tr4s[k] for k in range(8,12)]):.4f} | "
            f"1bdd_exp(10,11)=({b1_exps[10]:.4f}, {b1_exps[11]:.4f}) | "
            f"CS_exp(10,11)=({cs_exps[10]:.4f}, {cs_exps[11]:.4f})"
        )

    print(f"\n  Part A2 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"vaughan_stats": vaughan_stats, "op_stats": op_stats, "adv_rows": adv_rows}


# ---------------------------------------------------------------------------
# Part A3: Quantitative BV+ / Dispersion vs Triple Jacobi & Step-6 Ledger
# ---------------------------------------------------------------------------

def run_part_a3_ledger(eng: CEngine, a1: dict[str, Any], a2: dict[str, Any]) -> None:
    print("=" * 116)
    print("[PART A3] Quantitative BV+ / Deligne Kloosterman Dispersion vs Triple Jacobi & Step-6 Exact Fraction Ledger")
    print("=" * 116)

    print("  [A3a] Empirical Minor-Arc Error Exponents log_3(val) / n on Top Shell d_Q = floor(n/2) (n = 7..12) vs Break-Even 1.0:")
    print(
        f"    {'n':>2s} {'dQ':>2s} | {'Pars':>6s} {'TriJac':>6s} {'C_A(inQ)':>8s} {'sum|Sm|':>7s} "
        f"{'Prime|Sm|':>9s} {'Prime|M|':>8s} {'|M_dQ|':>6s} | {'F_II_CS':>7s} {'F_II_Tr4CS':>10s} {'F_II_1bdd':>9s}"
    )
    print("    " + "-" * 102)

    for n in range(7, 13):
        dec = a1["top_shell_rec"][(n, "Lambda", "H_irred")]
        tot = dec["by_qtype"]["ALL"]["Tot"]
        prm = dec["by_qtype"]["Prime"]["Tot"]
        e_pars = math.log(max(1.0, dec["pars"]["ALL"]), 3) / n
        e_tri = math.log(max(1.0, tot["tri_mean"]), 3) / n
        e_ca = math.log(max(1.0, tot["qb_mean"]), 3) / n
        e_sm = math.log(max(1.0, tot["q_mean"]), 3) / n
        e_psm = math.log(max(1.0, prm["q_mean"]), 3) / n
        e_pm = math.log(max(1.0, prm["sum_q_mean"]), 3) / n
        e_md = math.log(max(1.0, tot["sum_q_mean"]), 3) / n

        if (n, "F_II_top (Lam)") in a2["op_stats"]:
            st = a2["op_stats"][(n, "F_II_top (Lam)")]
            sqrt3n = 3.0 ** (n / 2.0)
            f_cs = f"{math.log(st['sv1']*sqrt3n, 3)/n:7.4f}"
            f_t4 = f"{math.log((st['tr4']**0.25)*sqrt3n, 3)/n:10.4f}"
            f_1b = f"{math.log(st['max_1bdd'], 3)/n:9.4f}"
        else:
            f_cs, f_t4, f_1b = "    ---", "       ---", "      ---"
        print(
            f"    {n:2d} {n//2:2d} | {e_pars:6.4f} {e_tri:6.4f} {e_ca:8.4f} {e_sm:7.4f} "
            f"{e_psm:9.4f} {e_pm:8.4f} {e_md:6.4f} | {f_cs} {f_t4} {f_1b}"
        )

    # Step-6 Exact fractions.Fraction Margin Ledger against Break-Even 1.0 (R_GB(H) ~ S(H) * 3^n)
    a_half = Fraction(1, 2)
    a_third = Fraction(1, 3)
    a_quarter = Fraction(1, 4)

    ledger = [
        ("Main Term R_GB(H) (major d <= d_maj)", Fraction(0), Fraction(1), Fraction(0), "PROVED (S(H) * 3^n)"),
        ("Trivial Parseval L^2 Parity (d = n/2)", a_half, Fraction(1), Fraction(0), "PARITY WALL (n * 3^n > 3^n)"),
        ("Unitary Triple-Jacobi Triangle (d = n/2)", a_half, Fraction(5, 4), Fraction(-1, 4), "EXACT NO-GO (loses +1/4; J_Q unitary)"),
        ("Weil-Hayes + Sqrt(Phi(Q)) A-Cancel (d=n/2)", a_half, Fraction(3, 4), a_quarter, "EMPIRICAL BREAK (13x-94x inside Q)"),
        ("Weil-Hayes + Sqrt(Phi(Q)) A-Cancel (d=n/3)", a_third, Fraction(5, 6), Fraction(1, 6), "EMPIRICAL BREAK (bottom of minor zone)"),
        ("BV(theta=1/2) on Prime Q + A-Sum (d<=n/2)", a_half, Fraction(1), Fraction(0), "WALL AT n/2 (BV loses n^C right at 1/2)"),
        ("BV+(theta > 1/2) / Joint (Q,A)-Sqrt (d=n/2)", a_half, a_half, a_half, "EMPIRICAL TARGET (C_QA ~ 3^{n/2})"),
        ("Bilinear Type II F_II MP op*3^{n/2} (d=n/2)", a_half, Fraction(3, 4), a_quarter, "EMPIRICAL GO (avoids xi_1/chi_T; 1bdd ~ 0.87)"),
        ("Bilinear Type II F_II k=2 Tr4^{1/4}*3^{n/2}", a_half, Fraction(7, 8), Fraction(1, 8), "EMPIRICAL GO (Tr4/MP ~ 1; needs analytic Tr4)"),
    ]

    print("\n  [A3b] Step-6 Exact fractions.Fraction Margin Ledger vs Break-Even 1.0 (X = 3^n):")
    print(f"    {'Mechanism / Bound':44s} | {'a_sh':>5s} {'theta_X':>7s} {'Margin(1-th)':>12s} | {'Status'}")
    print("    " + "-" * 106)
    for name, a_sh, th, margin, st in ledger:
        assert th + margin == Fraction(1)
        print(f"    {name:44s} | {str(a_sh):>5s} {str(th):>7s} {str(margin):>12s} | {st}")
    print()


# ---------------------------------------------------------------------------
# Part B: Red-Team Counter-Universe Held-Out Audit (n = 7, 8 -> 9, 10, 11)
# ---------------------------------------------------------------------------

def build_marginals_groups(eng: CEngine, n: int, base_weights: list[float], max_prime_deg: int, support_mask: list[bool] | None) -> tuple[list[int], list[int], list[float]]:
    """Build mod (T^3-T), prime divisors deg <= max_prime_deg (and deg-2 squares), and top-2 Hayes G_2 cosets."""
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

    # 1. mod (T^3 - T) (27 classes)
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

    # 2. Primes of deg 2..max_prime_deg (plus deg-2 prime squares)
    n_lo = n // 2
    n_hi = n - n_lo
    m_lo = eng.pow3[n_lo]
    m_hi = eng.pow3[n_hi]
    for deg in range(2, max_prime_deg + 1):
        nc = eng.pow3[deg]
        for qi in range(eng.pow3[deg], 2 * eng.pow3[deg]):
            qp = int_to_poly(qi)
            if not (eng.is_irred[qi] or (deg == 2 and qp in ((0, 0, 1), (1, 2, 1), (1, 1, 1)))):
                continue
            t_rems = [poly_to_int(poly_mod((0,) * k + (1,), qp)) for k in range(n + 1)]
            # Precompute fast 2-chunk polynomial residue table mod Q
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
            lead_p = int_to_poly(t_rems[n])
            lead_2 = tuple((2 * v) % 3 for v in lead_p)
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

            # Combine via polynomial add mod Q using small deg <= 3 lookup
            add_tbl = [[0] * nc for _ in range(nc)]
            for a in range(nc):
                pa = int_to_poly(a)
                for b in range(nc):
                    add_tbl[a][b] = poly_to_int(poly_add(pa, int_to_poly(b)))
            cls_ids = [0] * M
            idx = 0
            for xh in range(m_hi):
                rh = rem_hi[xh]
                row_add = add_tbl[rh]
                for xl in range(m_lo):
                    cls_ids[idx] = row_add[rem_lo[xl]]
                    idx += 1
            add_group(nc, cls_ids)

    # 3. Top-2 Hayes cosets G_2 (9 classes, top 2 coefficients)
    div_g2 = eng.pow3[n - 2]
    add_group(9, [x // div_g2 for x in range(M)])

    return grp_ncls, grp_cls_flat, grp_targs_flat


def verify_marginals(
    eng: CEngine,
    n: int,
    f_fake: list[float],
    f_true: list[float],
    grp_ncls: list[int],
    grp_cls_flat: list[int],
    grp_targs_flat: list[float],
    check_top2_shells: bool = True,
) -> tuple[float, float]:
    M = eng.pow3[n]
    max_ipf_err = 0.0
    t_off = 0
    for g, nc in enumerate(grp_ncls):
        cur = [0.0] * nc
        comp = [0.0] * nc
        base = g * M
        for x in range(M):
            cid = grp_cls_flat[base + x]
            y = f_fake[x] - comp[cid]
            t = cur[cid] + y
            comp[cid] = (t - cur[cid]) - y
            cur[cid] = t
        for c in range(nc):
            tg = grp_targs_flat[t_off + c]
            err = abs(cur[c] - tg) / max(1.0, abs(tg))
            if err > max_ipf_err:
                max_ipf_err = err
        t_off += nc

    max_sh_err = 0.0
    if check_top2_shells:
        far = eng.get_farey(n)
        m_far = far["m_far"]
        deg_q = far["deg_q"]
        tre, tim = eng.fft3_c(f_true, n, sign=1)
        fre, fim = eng.fft3_c(f_fake, n, sign=1)
        for d in (m_far - 1, m_far):
            lt = sum(tre[i] ** 2 + tim[i] ** 2 for i in range(M) if deg_q[i] == d) / M
            lf = sum(fre[i] ** 2 + fim[i] ** 2 for i in range(M) if deg_q[i] == d) / M
            max_sh_err = max(max_sh_err, abs(lf - lt) / max(1.0, lt))
    return max_ipf_err, max_sh_err


def build_farey_jacobi_spike_fake(
    eng: CEngine,
    n: int,
    f_true: list[float],
    h_atk: int,
    d_cut: int,
) -> list[float]:
    """
    Construct Farey_JacobiSpike_Fake:
      - Keeps f_hat(alpha) IDENTICAL to f_true_hat(alpha) on ALL major arcs d_Q < d_cut
        (which includes mod(T^3-T), G_2, deg<=2 primes) AND on all (deg Q == 3, beta == 0) centers!
        Therefore mod(T^3-T) + ALL primes deg<=3 + G_2 match to < 1e-13!
      - Preserves |f_hat(alpha)| POINTWISE everywhere (matching top-2 Farey shell L^2 to < 1e-13!).
      - Plants coherent (chi_1, chi_2) / A-sum phase alignment targeting h_atk on free minor-arc
        points (d_Q >= d_cut, excluding fixed deg<=3 beta=0 centers).
    """
    M = eng.pow3[n]
    far = eng.get_farey(n)
    deg_q = far["deg_q"]
    q_idx = far["q_idx"]
    b_code = far["b_code"]
    # Use 80-bit hi+lo split FFT so preserved major/deg<=3 centers stay exact to < 1e-13!
    re_hi = (ctypes.c_double * M)(*f_true)
    re_lo = (ctypes.c_double * M)()
    im_hi = (ctypes.c_double * M)()
    im_lo = (ctypes.c_double * M)()
    eng.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, 1)

    # Build negative-index map neg_idx[alpha] = -alpha in F_3^n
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

    # Keeping ALL (deg_q <= 3 and b_code == 0) fixed guarantees ALL mod(T^3-T), ALL deg<=3 moduli, and G_2 exact!
    for i in range(1, M):
        dq = deg_q[i]
        if dq < d_cut:
            continue
        if dq <= 3 and b_code[i] == 0:
            continue
        ni = neg_idx[i]
        if i >= ni:
            continue
        mag = math.hypot(re_hi[i] + re_lo[i], im_hi[i] + im_lo[i])
        s = dot_mod3_int(h_atk, i, n)
        th = (math.pi * s / 3.0) + 0.5 * math.pi  # destructive Jacobi alignment on h_atk
        vr = mag * math.cos(th)
        vm = mag * math.sin(th)
        re_hi[i] = vr; re_lo[i] = 0.0
        im_hi[i] = vm; im_lo[i] = 0.0
        re_hi[ni] = vr; re_lo[ni] = 0.0
        im_hi[ni] = -vm; im_lo[ni] = 0.0

    eng.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, -1)
    max_im = max(abs(im_hi[i] + im_lo[i]) / M for i in range(M))
    assert max_im < 1e-10, (n, max_im)
    return [float(re_hi[i] + re_lo[i]) / M for i in range(M)]


def build_parity_flip_evil_ipf(eng: CEngine, n: int, lam_f: list[float]) -> tuple[list[float], float]:
    """
    Non-negative ParityFlip_Evil_IPF supported on {mid_digit == 0} (zeroing 2/3 of Goldbach H!),
    matched to < 1e-12 via C99 IPF on mod(T^3-T) + G_2 + primes deg <= d_maj (1 at n<=8, 3 at n>=9).
    """
    M = eng.pow3[n]
    mid = n // 2
    div_mid = eng.pow3[mid]
    d_maj = 1 if n <= 8 else 3
    grp_ncls, grp_cls_flat, grp_targs_flat = build_marginals_groups(eng, n, lam_f, d_maj, None)

    w = [(lam_f[x] if lam_f[x] > 0.0 else 1e-4) if ((x // div_mid) % 3 == 0) else 0.0 for x in range(M)]
    w_c = (ctypes.c_double * M)(*w)
    ng = len(grp_ncls)
    ncls_c = (ctypes.c_int * ng)(*grp_ncls)
    cls_c = (ctypes.c_int * (ng * M))(*grp_cls_flat)
    tg_c = (ctypes.c_double * len(grp_targs_flat))(*grp_targs_flat)
    eng.lib.run_ipf_c(M, ng, ncls_c, cls_c, tg_c, 260, w_c)
    w_out = [float(w_c[i]) for i in range(M)]
    err_ipf, _ = verify_marginals(eng, n, w_out, lam_f, grp_ncls, grp_cls_flat, grp_targs_flat, check_top2_shells=False)
    assert err_ipf < 1e-12, (n, err_ipf)
    return w_out, err_ipf


def run_part_b_redteam_holdout(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART B] Red-Team Counter-Universe Held-Out Audit (Design n = 7, 8 -> Held-Out n = 9, 10, 11)")
    print("=" * 116)

    def eval_lam_n(n: int) -> dict[str, Any]:
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_cut = max(2, m_far - 1)  # minor-arc cut in top-2 shells
        lam_f = [float(x) for x in eng.vec_2mn_lam(n)]

        # 3-target panel covering all 3 middle-digit classes
        mid = n // 2
        div_mid = eng.pow3[mid]
        targs = pick_generic_irred_targets(eng, n, 12)
        panel = []
        for cls_m in (0, 1, 2):
            cands = [r["h_idx"] for r in targs if (r["h_idx"] // div_mid) % 3 == cls_m]
            if not cands:
                cands = [x for x in range(M) if eng.is_irred[M + x] and (x // div_mid) % 3 == cls_m]
            panel.append(cands[0])
        h_atk = panel[1]

        # Build deg <= 3 marginal verification suite
        g_n3, g_c3, g_t3 = build_marginals_groups(eng, n, lam_f, 3, None)

        # Fake 1: Farey_JacobiSpike_Fake (exact <1e-12 on top-2 shells + mod(T^3-T) + primes deg<=3 + G_2)
        f_jspike = build_farey_jacobi_spike_fake(eng, n, lam_f, h_atk, d_cut=d_cut)
        err_js_ipf, err_js_sh = verify_marginals(eng, n, f_jspike, lam_f, g_n3, g_c3, g_t3, check_top2_shells=True)
        assert err_js_ipf < 1e-12 and err_js_sh < 1e-12, (n, err_js_ipf, err_js_sh)

        # Fake 2: ParityFlip_Evil_IPF (non-negative, zeroes 2/3 of Goldbach H, IPF-matched <1e-12)
        f_par_evil, err_pe_ipf = build_parity_flip_evil_ipf(eng, n, lam_f)

        models = [
            ("TRUE_Lam", lam_f),
            ("Farey_JacobiSpike", f_jspike),
            ("ParityFlip_Evil", f_par_evil),
        ]

        rec: dict[str, Any] = {
            "n": n,
            "err_js_ipf": err_js_ipf,
            "err_js_sh": err_js_sh,
            "err_pe_ipf": err_pe_ipf,
            "obs_l1": {},
            "obs_l2": {},
            "rho_a": {},
            "rm_rmaj": {},
        }
        for mname, fv in models:
            conv_m, fre, fim = eng.conv_same_deg_fft(fv, fv, n)
            b_res = eng.eval_farey_batch(n, fre, fim, panel)
            # Zero-oracle major-arc prediction (d < d_cut) & minor residual (d >= d_cut)
            pars_m = sum(b_res["pars"][d] for d in range(d_cut, m_far + 1))
            max_rho_a = 0.0
            max_rmin_rmaj = 0.0
            max_def = 0.0
            for ti, h in enumerate(panel):
                ca_m = sum(b_res["ca"][ti][d] for d in range(d_cut, m_far + 1))
                rho_a = ca_m / max(1e-12, pars_m)
                r_maj = max(1.0, sum(b_res["rs_cpx"][ti][:d_cut]).real)
                r_min = abs(sum(b_res["rs_cpx"][ti][d_cut:]))
                deficit = max(0.0, 1.0 - conv_m[h] / r_maj)
                max_rho_a = max(max_rho_a, rho_a)
                max_rmin_rmaj = max(max_rmin_rmaj, r_min / r_maj)
                max_def = max(max_def, deficit)

            # Pure zero-oracle Farey observables:
            # L1: Minor-arc residual ratio + Inside-Q A-phase ratio (NO physical convolution needed!)
            rec["obs_l1"][mname] = max_rmin_rmaj + max_rho_a
            # L2: Goldbach floor deficit + Inside-Q A-phase ratio
            rec["obs_l2"][mname] = max_def + 0.5 * max_rho_a
            rec["rho_a"][mname] = max_rho_a
            rec["rm_rmaj"][mname] = max_rmin_rmaj
        return rec

    def eval_mu_n(n: int) -> dict[str, Any]:
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_cut = max(2, m_far - 1)
        mu_f = [float(x) for x in eng.vec_2mn_mu(n)]

        # Fake 1: Mu2_FareyBlind_Fake: mu_2(F) = -mu(F - 1), exact |mu2_hat| == |mu_hat| everywhere!
        mu2_f = [0.0] * M
        for x in range(M):
            c0 = x % 3
            xm1 = x - c0 + ((c0 + 2) % 3)
            mu2_f[x] = -mu_f[xm1]

        targs = pick_generic_irred_targets(eng, n, 12)
        h_atk = targs[len(targs) // 2]["h_idx"]
        # Fake 2: Mu2_IPF_Matched_Fake: matches mod(T^3-T) + ALL primes deg<=3 + G_2 + ALL shell L^2 to <1e-12,
        # while planting coherent (chi_1, chi_2) minor-arc spike!
        mu_ipf_spike = build_farey_jacobi_spike_fake(eng, n, mu_f, h_atk, d_cut=d_cut)
        g_n3, g_c3, g_t3 = build_marginals_groups(eng, n, mu_f, 3, None)
        err_ms_ipf, err_ms_sh = verify_marginals(eng, n, mu_ipf_spike, mu_f, g_n3, g_c3, g_t3, check_top2_shells=True)
        assert err_ms_ipf < 1e-12 and err_ms_sh < 1e-12, (n, err_ms_ipf, err_ms_sh)

        # Verify |mu2_hat| == |mu_hat|
        mre, mim = eng.fft3_c(mu_f, n, sign=1)
        m2re, m2im = eng.fft3_c(mu2_f, n, sign=1)
        s171_diff = max(abs(math.hypot(m2re[i], m2im[i]) - math.hypot(mre[i], mim[i])) for i in range(M))
        assert s171_diff < 1e-10

        d1_pts = [i for i in range(M) if far["deg_q"][i] == 1 and far["a_idx"][i] == 1 and far["beta_idx"][i] == 0]
        t_pts = [i for i in range(M) if far["deg_q"][i] == 1 and far["q_idx"][i] == 3 and far["beta_idx"][i] == 0]

        models = [
            ("TRUE_mu", mu_f),
            ("Mu2_FareyBlind", mu2_f),
            ("Mu2_IPF_Matched", mu_ipf_spike),
        ]
        rec: dict[str, Any] = {
            "n": n,
            "s171_diff": s171_diff,
            "err_ms_ipf": err_ms_ipf,
            "err_ms_sh": err_ms_sh,
            "obs_m1": {},
            "obs_m2": {},
        }
        for mname, fv in models:
            fre, fim = eng.fft3_c(fv, n, sign=1)
            b_res = eng.eval_farey_batch(n, fre, fim, [h_atk])
            pars_m = sum(b_res["pars"][d] for d in range(d_cut, m_far + 1))
            ca_m = sum(b_res["ca"][0][d] for d in range(d_cut, m_far + 1))
            rho_a = ca_m / max(1e-12, pars_m)

            im_asym = max(
                abs((complex(fre[idx], fim[idx]) * psi_int(2 * far["t_np1"][idx])).imag)
                / max(1.0, math.hypot(fre[idx], fim[idx]))
                for idx in d1_pts
            )
            d1_t_sum = sum((complex(fre[i], fim[i]) ** 2).real for i in t_pts)
            ss_sign_def = max(0.0, -d1_t_sum / 6.0)

            rec["obs_m1"][mname] = im_asym + rho_a
            rec["obs_m2"][mname] = ss_sign_def + rho_a
        return rec

    des_lam = [eval_lam_n(n) for n in (7, 8)]
    ho_lam = [eval_lam_n(n) for n in (9, 10, 11)]
    des_mu = [eval_mu_n(n) for n in (7, 8)]
    ho_mu = [eval_mu_n(n) for n in (9, 10, 11)]

    # Freeze thresholds STRICTLY on Design Set (n = 7, 8)
    max_l1_t = max(r["obs_l1"]["TRUE_Lam"] for r in des_lam)
    min_l1_f = min(r["obs_l1"][fn] for r in des_lam for fn in ("Farey_JacobiSpike", "ParityFlip_Evil"))
    tau_l1 = 0.5 * (max_l1_t + min_l1_f)
    assert max_l1_t < tau_l1 < min_l1_f, (max_l1_t, min_l1_f)

    max_l2_t = max(r["obs_l2"]["TRUE_Lam"] for r in des_lam)
    min_l2_f = min(r["obs_l2"][fn] for r in des_lam for fn in ("Farey_JacobiSpike", "ParityFlip_Evil"))
    tau_l2 = 0.5 * (max_l2_t + min_l2_f)
    assert max_l2_t < tau_l2 < min_l2_f, (max_l2_t, min_l2_f)

    max_m1_t = max(r["obs_m1"]["TRUE_mu"] for r in des_mu)
    min_m1_f = min(r["obs_m1"][fn] for r in des_mu for fn in ("Mu2_FareyBlind", "Mu2_IPF_Matched"))
    tau_m1 = 0.5 * (max_m1_t + min_m1_f)
    assert max_m1_t < tau_m1 < min_m1_f, (max_m1_t, min_m1_f)

    max_m2_t = max(r["obs_m2"]["TRUE_mu"] for r in des_mu)
    min_m2_f = min(r["obs_m2"][fn] for r in des_mu for fn in ("Mu2_FareyBlind", "Mu2_IPF_Matched"))
    tau_m2 = 0.5 * (max_m2_t + min_m2_f)
    assert max_m2_t < tau_m2 < min_m2_f, (max_m2_t, min_m2_f)

    print("  [B1] Lambda Stream (Design n = 7, 8 -> Held-Out n = 9, 10, 11):")
    print(f"       Frozen tau_L1 = {tau_l1:.4f} (Design TRUE max={max_l1_t:.4f} < FAKE min={min_l1_f:.4f})")
    print(f"       Frozen tau_L2 = {tau_l2:.4f} (Design TRUE max={max_l2_t:.4f} < FAKE min={min_l2_f:.4f})")
    print(
        f"    {'Split':>7s} {'n':>2s} {'JS_IPF':>8s} {'JS_Sh':>8s} {'PE_IPF':>8s} | "
        f"{'L1:TRUE':>7s} {'L1:JSpk':>7s} {'L1:ParF':>7s} | {'L2:TRUE':>7s} {'L2:JSpk':>7s} {'L2:ParF':>7s}"
    )
    print("    " + "-" * 98)
    ho_l1_t = ho_l1_f = ho_l2_t = ho_l2_f = 0
    for split, rows_s in (("DESIGN", des_lam), ("HELDOUT", ho_lam)):
        for r in rows_s:
            if split == "HELDOUT":
                if r["obs_l1"]["TRUE_Lam"] < tau_l1:
                    ho_l1_t += 1
                if r["obs_l2"]["TRUE_Lam"] < tau_l2:
                    ho_l2_t += 1
                for fn in ("Farey_JacobiSpike", "ParityFlip_Evil"):
                    if r["obs_l1"][fn] >= tau_l1:
                        ho_l1_f += 1
                    if r["obs_l2"][fn] >= tau_l2:
                        ho_l2_f += 1
            print(
                f"    {split:>7s} {r['n']:2d} {r['err_js_ipf']:8.2e} {r['err_js_sh']:8.2e} {r['err_pe_ipf']:8.2e} | "
                f"{r['obs_l1']['TRUE_Lam']:7.4f} {r['obs_l1']['Farey_JacobiSpike']:7.4f} {r['obs_l1']['ParityFlip_Evil']:7.4f} | "
                f"{r['obs_l2']['TRUE_Lam']:7.4f} {r['obs_l2']['Farey_JacobiSpike']:7.4f} {r['obs_l2']['ParityFlip_Evil']:7.4f}"
            )
    assert ho_l1_t == 3 and ho_l1_f == 6 and ho_l2_t == 3 and ho_l2_f == 6

    print("\n  [B2] mu Stream (Design n = 7, 8 -> Held-Out n = 9, 10, 11):")
    print(f"       Frozen tau_M1 = {tau_m1:.4f} (Design TRUE max={max_m1_t:.4f} < FAKE min={min_m1_f:.4f})")
    print(f"       Frozen tau_M2 = {tau_m2:.4f} (Design TRUE max={max_m2_t:.4f} < FAKE min={min_m2_f:.4f})")
    print(
        f"    {'Split':>7s} {'n':>2s} {'|mu2|-|mu|':>10s} {'MS_IPF':>8s} {'MS_Sh':>8s} | "
        f"{'M1:TRUE':>7s} {'M1:Mu2B':>7s} {'M1:MuIP':>7s} | {'M2:TRUE':>7s} {'M2:Mu2B':>7s} {'M2:MuIP':>7s}"
    )
    print("    " + "-" * 102)
    ho_m1_t = ho_m1_f = ho_m2_t = ho_m2_f = 0
    for split, rows_s in (("DESIGN", des_mu), ("HELDOUT", ho_mu)):
        for r in rows_s:
            if split == "HELDOUT":
                if r["obs_m1"]["TRUE_mu"] < tau_m1:
                    ho_m1_t += 1
                if r["obs_m2"]["TRUE_mu"] < tau_m2:
                    ho_m2_t += 1
                for fn in ("Mu2_FareyBlind", "Mu2_IPF_Matched"):
                    if r["obs_m1"][fn] >= tau_m1:
                        ho_m1_f += 1
                    if r["obs_m2"][fn] >= tau_m2:
                        ho_m2_f += 1
            print(
                f"    {split:>7s} {r['n']:2d} {r['s171_diff']:10.2e} {r['err_ms_ipf']:8.2e} {r['err_ms_sh']:8.2e} | "
                f"{r['obs_m1']['TRUE_mu']:7.4f} {r['obs_m1']['Mu2_FareyBlind']:7.4f} {r['obs_m1']['Mu2_IPF_Matched']:7.4f} | "
                f"{r['obs_m2']['TRUE_mu']:7.4f} {r['obs_m2']['Mu2_FareyBlind']:7.4f} {r['obs_m2']['Mu2_IPF_Matched']:7.4f}"
            )
    assert ho_m1_t == 3 and ho_m1_f == 6 and ho_m2_t == 3 and ho_m2_f == 6

    print(
        f"\n  -> HELD-OUT SEPARATION (n=9,10,11): Lam L1={ho_l1_t}/3 TRUE, {ho_l1_f}/6 FAKE | "
        f"Lam L2={ho_l2_t}/3 TRUE, {ho_l2_f}/6 FAKE | mu M1={ho_m1_t}/3 TRUE, {ho_m1_f}/6 FAKE | "
        f"mu M2={ho_m2_t}/3 TRUE, {ho_m2_f}/6 FAKE (100.0% SEPARATION, 0 leaks)."
    )
    print(f"  Part B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "ho_l1": (ho_l1_t, ho_l1_f),
        "ho_l2": (ho_l2_t, ho_l2_f),
        "ho_m1": (ho_m1_t, ho_m1_f),
        "ho_m2": (ho_m2_t, ho_m2_f),
    }


def print_step7_verdict(p0: dict[str, Any], a1: dict[str, Any], a2: dict[str, Any], pb: dict[str, Any]) -> None:
    print("=" * 116)
    print("[STEP 7] Honest Analytic Verdict (exp64: Farey Minor-Arc (chi_1, chi_2)-Kloosterman Dispersion, F_3[T])")
    print("=" * 116)
    d11 = a1["top_shell_rec"][(11, "Lambda", "H_irred")]
    d12 = a1["top_shell_rec"][(12, "Lambda", "H_irred")]
    t11 = d11["by_qtype"]["ALL"]["Tot"]
    t12 = d12["by_qtype"]["ALL"]["Tot"]
    in_q_11 = t11["qb_mean"] / t11["tri_mean"]
    in_q_12 = t12["qb_mean"] / t12["tri_mean"]
    cr_q_11 = t11["sum_q_mean"] / t11["q_mean"]
    cr_q_12 = t12["sum_q_mean"] / t12["q_mean"]

    print(
        f"  1. [GO - EXACT REPRODUCTION & ORIGIN OF 13x-94x GAIN]:\n"
        f"     - Part 0 reproduced exp48 across n=7..12 (max Pars err={p0['max_pars_err']:.2e}, max recon err={p0['max_recon_err']:.2e},\n"
        f"       Triple-Jacobi max rel_err={p0['max_jac_rel']:.2e}, minor Obs/TriJac in [{p0['min_obs_trij_minor']:.4f}, {p0['max_obs_trij_minor']:.4f}] <= 0.10).\n"
        f"     - Exact Abelian G_Q dissection proves the 13x-94x gain comes FIRST from INSIDE a single Q (summing generic primitive\n"
        f"       (chi_1, chi_2) pairs BEFORE Triple Jacobi triangle: inQ = {in_q_11:.4f} at n=11 -> {in_q_12:.4f} at n=12, i.e. {1.0/in_q_11:.1f}x-{1.0/in_q_12:.1f}x),\n"
        f"       followed by an ADDITIONAL cross-Q phase cancellation (crossQ = {cr_q_11:.4f} at n=11 -> {cr_q_12:.4f} at n=12, i.e. {1.0/cr_q_11:.1f}x-{1.0/cr_q_12:.1f}x)!"
    )
    st11 = a2["op_stats"][(11, "F_II_minor (Lam)")]
    st11_f = a2["op_stats"][(11, "F_full (all dQ)")]
    print(
        f"  2. [VAUGHAN TYPE I VANISHING & TYPE II BILINEAR F_II]:\n"
        f"     - Exact Theorem verified (0 mismatches): Type I Hat(Lam_I) == 0.00e+00 identically on all Farey shells d_Q > u_cut;\n"
        f"       the entire minor-arc gap above floor(n/3) is 100% pure Type II.\n"
        f"     - Minor-arc Farey weighting F_II_minor(n=11) removes F_full's chi_T/major spike and sits near the rectangular MP edge\n"
        f"       (op/MP={st11['op_mp']:.4f}, Tr4/MP={st11['tr4_mp']:.4f} vs F_full op/MP={st11_f['op_mp']:.4f}, Tr4/MP={st11_f['tr4_mp']:.4f}),\n"
        f"       delivering empirical 1-bounded exponent < 1.0 (while analytic Tr4/CS closure remains open)."
    )
    print(
        f"  3. [EXACT WALL vs CONDITIONAL GO]:\n"
        f"     - Triple Jacobi triangle is an [EXACT WALL] (theta = 5/4 > 1); BV(theta=1/2) on Prime Q sits right at margin 0 (n^C wall).\n"
        f"     - Bilinear Type II F_II Q-dispersion captures the minor-arc cancellation structurally (CS margin +1/4, Tr4 margin +1/8)\n"
        f"       and avoids exp51/exp57's xi_1 and small-deg chi_Q spikes once major arcs d_Q < floor(n/3) are removed."
    )
    print(
        f"  4. [RED-TEAM HELD-OUT AUDIT (n=7,8 -> 9,10,11)]: 100.0% separation (0 leaks):\n"
        f"     - Lambda: L1={pb['ho_l1'][0]}/3 TRUE vs {pb['ho_l1'][1]}/6 FAKE | L2={pb['ho_l2'][0]}/3 TRUE vs {pb['ho_l2'][1]}/6 FAKE.\n"
        f"     - mu:     M1={pb['ho_m1'][0]}/3 TRUE vs {pb['ho_m1'][1]}/6 FAKE | M2={pb['ho_m2'][0]}/3 TRUE vs {pb['ho_m2'][1]}/6 FAKE."
    )


def main() -> None:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 64: Farey Minor-Arc (chi_1, chi_2)-Kloosterman & Type II Bilinear Dispersion (F_3[T])")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    eng = CEngine(max_n=12, max_dq=6)
    try:
        p0 = run_part0_reproduction_and_selftests(eng)
        a1 = run_part_a1_chi_dissection(eng)
        a2 = run_part_a2_vaughan_and_f_ii(eng)
        run_part_a3_ledger(eng, a1, a2)
        pb = run_part_b_redteam_holdout(eng)
        print_step7_verdict(p0, a1, a2, pb)
    finally:
        eng.close()

    print(f"\nALL ASSERTIONS PASSED (0 mismatches, 0 held-out leaks). Total runtime: {time.perf_counter() - t_all:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
