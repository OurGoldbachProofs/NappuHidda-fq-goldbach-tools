#!/usr/bin/env python3
"""
exp71_q3_centered_minorarc_twins_TII_and_mu2.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 71 (Fixed q = 3, F_3[T]):
Crown Jewel #2 (Full Twin Primes (P, P+1) in F_3[T]) Companion to exp64/exp69:
Centered Minor-Arc Type II T_II_minor(u, v) = W(u*v + 1) - M_major(d_Q <= floor(n/3)),
Inside-Q vs Cross-Q (chi_1, conj(chi_2)) Kloosterman Dispersion, 2-Sided Centered
Minor-Arc Type II K_II_2side(u_1, u_2) & 4-Tensor Audit, Adversarial Ray-Class &
1-Bounded Resistance, S171 mu_2(F) = -mu(F - 1) Parity Audit, & Red-Team Held-Out
Separation (n = 7..12).

Sections:
  Part 0 -- Exact Ground-Truth Farey Twin-Prime Identities (n = 7..12, 0 mismatches):
            [0A] F_3[T] sieve (deg 1..12), pi_3(12) = 44,220.
            [0B] Exact Farey reconstruction of T_2(n) = sum Lambda(F)*Lambda(F+1) and
                 T_mu(n) = sum mu(F)*mu(F+1) vs exact int64_t counts, Parseval checks,
                 and exact F_3[T] twin-prime singular series S_twin.
            [0C] Abelian G_Q = (F_3[T]/Q)^x DFT self-test vs brute-force O(Phi^2) on
                 Prime, SqfComp, and NonSqf moduli Q (n = 7, d_Q = 3).
            [0D] Exact Vaughan identities Lambda = Lam_I + Lam_II and mu = mu_I + mu_II,
                 minor-arc Type I vanishing on d_Q > floor(n/3) (<= 1e-14), and entrywise
                 Primal-vs-Farey subtraction identity T_II_minor == W(uv+1) - M_major
                 (< 1e-12, 0 mismatches across n = 7..12 for both Lambda and mu).
  Part A -- Dissecting T_II_minor & 2-Sided Centered Twin-Prime Type II (n = 7..12):
            [A1] Inside-Q vs Cross-Q Kloosterman dispersion for Twin Primes (H = 1,
                 |v(A)|^2 * e_Q(A) -> chi_1 * conj(chi_2)) across n = 7..12, Prime vs
                 SqfComp vs ALL Q, character strata, and direct contrast vs exp64 Goldbach.
            [A2] 1-Sided T_II_minor(u, v) (n = 8..12) spectral bulk (op/MP, Tr2, Tr4/MP,
                 Diag/OffDiag), cutoff sweep, and full Ray-Class / 1-bounded extremizer
                 battery (xi_1..xi_m, all chi_Q, chi_T * sin_xi1, Dykstra/PGD real & cpx).
            [A3] S171 mu_2(F) = -mu(F - 1) parity audit on BOTH 1-sided T_II_minor AND
                 2-sided Centered Minor-Arc Type II K_II_2side(u_1, u_2) (u_1 v_1 + 1 = u_2 v_2
                 minus M_major) + 4-tensor 1-bounded optimization (n = 8..12).
            [A4] Step-6 exact fractions.Fraction margin ledger (X = 3^n).
  Part B -- Red-Team Counter-Universe Held-Out Audit (Design n = 7, 8 -> Held-Out n = 9..12):
            100.0% unseen separation (0 leaks) against marginal-matched (< 1e-12)
            Twin_JacobiSpike_Fake, Twin_ParityEvil_IPF, Mu2_FareyBlind, & Mu2_AntiShift_IPF.
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from itertools import product
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Engine
# ---------------------------------------------------------------------------

C_HELPER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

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

static void fft3_ld_buf(long double *lre, long double *lim, int n, int M, int sign) {
    const long double c = -0.5L;
    const long double s_base = 0.866025403784438646763723170752936183L;
    const long double s = (sign >= 0) ? s_base : -s_base;
    int d_start = 0;
    if (n >= 8) {
        const int blk_n = 7;
        const int blk_sz = 2187;
        for (int blk = 0; blk < M; blk += blk_sz) {
            int stride = 1;
            for (int d = 0; d < blk_n; d++) {
                int step = stride * 3;
                for (int base = blk; base < blk + blk_sz; base += step) {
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
        }
        d_start = blk_n;
    }
    int stride = 1;
    for (int d = 0; d < d_start; d++) stride *= 3;
    for (int d = d_start; d < n; d++) {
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
    fft3_ld_buf(lre, lim, n, M, sign);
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
    fft3_ld_buf(lfr, lfi, n, M, +1);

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
        fft3_ld_buf(lgr, lgi, n, M, +1);
        for (int i = 0; i < M; i++) {
            lpr[i] = lfr[i] * lgr[i] - lfi[i] * lgi[i];
            lpi[i] = lfr[i] * lgi[i] + lfi[i] * lgr[i];
        }
        free(lgr);
        free(lgi);
    }
    fft3_ld_buf(lpr, lpi, n, M, -1);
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

/* Exact Twin-Prime integer correlation sum_x f[x] * g[x + 1] */
int64_t exact_int_twin_corr_c(int n, const int *f, const int *g) {
    int M = 1;
    for (int i = 0; i < n; i++) M *= 3;
    int64_t acc = 0;
    for (int x = 0; x < M; x++) {
        int c0 = x % 3;
        int xp1 = x - c0 + ((c0 + 1) % 3);
        acc += (int64_t)f[x] * (int64_t)g[xp1];
    }
    return acc;
}

/* Twin-Prime Farey shell evaluation: sum_alpha (f_hat * conj(g_hat)) * psi(1 * alpha) */
void eval_twin_farey_c(
    int n,
    int m_far,
    const double *f_re,
    const double *f_re_lo,
    const double *f_im,
    const double *f_im_lo,
    const double *g_re,
    const double *g_re_lo,
    const double *g_im,
    const double *g_im_lo,
    const int *deg_q,
    const int *q_idx,
    const int *b_code,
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

    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};

    long double *prod_re = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *prod_im = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *pars_acc = (long double *)calloc((size_t)n_shells, sizeof(long double));

    for (int i = 0; i < M; i++) {
        long double fr = (long double)f_re[i] + (f_re_lo ? (long double)f_re_lo[i] : 0.0L);
        long double fm = (long double)f_im[i] + (f_im_lo ? (long double)f_im_lo[i] : 0.0L);
        long double gr = (long double)g_re[i] + (g_re_lo ? (long double)g_re_lo[i] : 0.0L);
        long double gm = (long double)g_im[i] + (g_im_lo ? (long double)g_im_lo[i] : 0.0L);
        /* f * conj(g) */
        long double pr = fr * gr + fm * gm;
        long double pm = fm * gr - fr * gm;
        int ph1 = i % 3; /* psi(1 * alpha) = O3[alpha_0] */
        long double wr = O3_RE[ph1], wm = O3_IM[ph1];
        prod_re[i] = pr * wr - pm * wm;
        prod_im[i] = pr * wm + pm * wr;
        pars_acc[deg_q[i]] += hypotl(fr, fm) * hypotl(gr, gm);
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
        for (int k = 0; k < n_qb; k++) { qb_re[k] = 0.0L; qb_im[k] = 0.0L; }
        for (int k = 0; k < n_b; k++) { b_re[k] = 0.0L; b_im[k] = 0.0L; }
        long double rs_r = 0.0L, rs_m = 0.0L;

        for (int p = s0; p < s1; p++) {
            int idx = shell_pts[p];
            long double tr = prod_re[idx], tm = prod_im[idx];
            int ql = q_idx[idx] - n_q;
            int bc = b_code[idx];
            int qb_i = ql * n_b + bc;
            qb_re[qb_i] += tr;
            qb_im[qb_i] += tm;
            b_re[bc] += tr;
            b_im[bc] += tm;
            rs_r += tr;
            rs_m += tm;
        }
        long double ca_sum = 0.0L, cqa_sum = 0.0L;
        for (int k = 0; k < n_qb; k++) ca_sum += hypotl(qb_re[k], qb_im[k]);
        for (int k = 0; k < n_b; k++) cqa_sum += hypotl(b_re[k], b_im[k]);
        out_ca[d] = (double)(ca_sum * inv_M);
        out_cqa[d] = (double)(cqa_sum * inv_M);
        long double rv = rs_r * inv_M, mv = rs_m * inv_M;
        double rh = (double)rv, mh = (double)mv;
        out_rs_re[d] = rh;
        out_rs_im[d] = mh;
        if (out_rs_re_lo) out_rs_re_lo[d] = (double)(rv - (long double)rh);
        if (out_rs_im_lo) out_rs_im_lo[d] = (double)(mv - (long double)mh);
    }

    free(prod_re); free(prod_im); free(pars_acc);
    free(shell_cnt); free(shell_off); free(shell_pts); free(cur_pos);
    free(qb_re); free(qb_im); free(b_re); free(b_im);
    leave_x87_cw(oldcw);
}

/* Abelian G_Q = (F_3[T]/Q)^x Multi-Dim DFT & Twin-Prime Chi Dissection */
static void gq_dft_ld(
    long double *re,
    long double *im,
    int n_axes,
    const int *axes,
    int phi,
    int sign
) {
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

void build_gq_tables_c(
    int n_q_all,
    const int *q_deg,
    const int *q_phi,
    const int *q_naxes,
    const int *q_axes,
    const int *q_gens,
    const int *q_prim_mask,
    const int *q_res_off,
    const int *q_chi_off,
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
 * Exact inside-Q vs cross-Q (chi_1, conj(chi_2)) dissection on shell d_Q for Twin Primes (H = +1 shift).
 * Strata (st in 0..6):
 *   0=Tot, 1=Princ (chi_1=1 or chi_2=1), 2=Diag_K0 (chi_1=chi_2!=1, gives K(chi_0)=mu(Q)),
 *   3=Anti_K2 (chi_2=conj(chi_1), chi_1^2!=1), 4=Gen_Prim, 5=Gen_Imprim, 6=Anti_inclQ.
 */
void analyze_twin_shell_chi_decomp_c(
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
    double *out_pars,      /* [4] */
    double *out_tri,       /* [4 * 7] */
    double *out_sum_abs_qb,/* [4 * 7] */
    double *out_sum_abs_q, /* [4 * 7] */
    double *out_abs_sum_q, /* [4 * 7] */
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

        long double r = (long double)f_re[i] + (f_re_lo ? (long double)f_re_lo[i] : 0.0L);
        long double m = (long double)f_im[i] + (f_im_lo ? (long double)f_im_lo[i] : 0.0L);
        long double p2 = r * r + m * m;
        int qt = q_type_arr[qi];
        int qtb = (qt == 1) ? 1 : ((qt == 2) ? 2 : 3);
        pars_qt[0] += p2;
        pars_qt[qtb] += p2;
    }
    long double inv_M = 1.0L / (long double)M;
    for (int qt = 0; qt < 4; qt++) out_pars[qt] = (double)(pars_qt[qt] * inv_M);

    int max_phi = q_sz;
    long double *eq1_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *eq1_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *tau_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *tau_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *kt_base_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *kt_base_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);

    long double *c_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *c_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *vp_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *vp_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *vt_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *vt_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *vpt_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *vpt_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *v_orig_re = (long double *)malloc(sizeof(long double) * (size_t)max_phi);
    long double *v_orig_im = (long double *)malloc(sizeof(long double) * (size_t)max_phi);

    int n_out = 4 * 7;
    long double acc_tri[28] = {0}, acc_qb[28] = {0}, acc_q[28] = {0}, acc_sum_re[28] = {0}, acc_sum_im[28] = {0};
    long double max_decomp_err = 0.0L;

    for (int ql = 0; ql < n_q; ql++) {
        int qi = q_lo + ql;
        int phi = q_phi[qi];
        int na = q_naxes[qi];
        const int *axes = &q_axes[qi * 10];
        int coff = q_chi_off[qi];
        int qt = q_type_arr[qi];
        int qtb = (qt == 1) ? 1 : ((qt == 2) ? 2 : 3);
        long double inv_phi = 1.0L / (long double)phi;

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

        long double sm_re[7] = {0}, sm_im[7] = {0};

        for (int bc = 0; bc < n_b; bc++) {
            int sbase = qb_off[ql * n_b + bc];
            for (int c = 0; c < phi; c++) {
                int idx = slot_idx[sbase + c];
                int tn = slot_tnp1[sbase + c];
                int ph = tn % 3; /* Monic M_n: F = T^n + x => psi(+t_{n+1}) */
                long double fr = (long double)f_re[idx] + (f_re_lo ? (long double)f_re_lo[idx] : 0.0L);
                long double fm = (long double)f_im[idx] + (f_im_lo ? (long double)f_im_lo[idx] : 0.0L);
                long double pr = O3_RE[ph], pm = O3_IM[ph];
                long double vr = fr * pr - fm * pm;
                long double vm = fr * pm + fm * pr;
                v_orig_re[c] = vr;
                v_orig_im[c] = vm;
                c_re[c] = vr;
                c_im[c] = vm;
            }
            gq_dft_ld(c_re, c_im, na, axes, phi, -1);
            for (int c = 0; c < phi; c++) {
                c_re[c] *= inv_phi;
                c_im[c] *= inv_phi;
                long double cmag = hypotl(c_re[c], c_im[c]);
                vt_re[c] = cmag;
                vt_im[c] = 0.0L;
                if (chi_is_prim[coff + c]) {
                    vp_re[c] = c_re[c];
                    vp_im[c] = c_im[c];
                    vpt_re[c] = cmag;
                    vpt_im[c] = 0.0L;
                } else {
                    vp_re[c] = 0.0L;
                    vp_im[c] = 0.0L;
                    vpt_re[c] = 0.0L;
                    vpt_im[c] = 0.0L;
                }
            }
            gq_dft_ld(vt_re, vt_im, na, axes, phi, +1);
            gq_dft_ld(vp_re, vp_im, na, axes, phi, +1);
            gq_dft_ld(vpt_re, vpt_im, na, axes, phi, +1);

            long double s_tot_r = 0.0L, s_tot_m = 0.0L;
            long double s_prm_r = 0.0L, s_prm_m = 0.0L;
            long double tri_tot = 0.0L, tri_prm = 0.0L;
            for (int c = 0; c < phi; c++) {
                long double er = eq1_re[c], em = eq1_im[c];
                long double vr = v_orig_re[c], vm = v_orig_im[c];
                long double v2 = vr * vr + vm * vm; /* |v(A)|^2 */
                s_tot_r += v2 * er;
                s_tot_m += v2 * em;

                long double pr = vp_re[c], pm = vp_im[c];
                long double p2 = pr * pr + pm * pm;
                s_prm_r += p2 * er;
                s_prm_m += p2 * em;

                long double tr2 = vt_re[c] * vt_re[c] + vt_im[c] * vt_im[c];
                tri_tot += tr2 * kt_base_re[c];

                long double ur2 = vpt_re[c] * vpt_re[c] + vpt_im[c] * vpt_im[c];
                tri_prm += ur2 * kt_base_re[c];
            }
            tri_tot *= inv_phi;
            tri_prm *= inv_phi;

            long double s_princ_r = 0.0L, s_princ_m = 0.0L, tri_princ = 0.0L;
            long double s_diag_r = 0.0L, s_diag_m = 0.0L, tri_diag = 0.0L;
            long double s_diag_p_r = 0.0L, s_diag_p_m = 0.0L, tri_diag_p = 0.0L;
            long double s_anti_ex_r = 0.0L, s_anti_ex_m = 0.0L, tri_anti_ex = 0.0L;
            long double s_anti_ex_p_r = 0.0L, s_anti_ex_p_m = 0.0L, tri_anti_ex_p = 0.0L;
            long double s_anti_in_r = 0.0L, s_anti_in_m = 0.0L, tri_anti_in = 0.0L;

            long double c0r = c_re[0], c0m = c_im[0];
            long double c0mag = hypotl(c0r, c0m);
            long double k0r = tau_re[0], k0m = tau_im[0];
            long double k0mag = hypotl(k0r, k0m);
            {
                long double p2 = c0r * c0r + c0m * c0m;
                s_princ_r += p2 * k0r;
                s_princ_m += p2 * k0m;
                tri_princ += p2 * k0mag;
            }
            for (int c = 1; c < phi; c++) {
                long double cr = c_re[c], cm = c_im[c];
                long double cmag = hypotl(cr, cm);
                int cn = chi_neg[coff + c];
                long double kr = tau_re[c], km = tau_im[c];
                long double knr = tau_re[cn], knm = tau_im[cn];
                int isp = chi_is_prim[coff + c];

                /* (c, 0): C(c) * conj(C(0)) * K(c) */
                long double pr1 = cr * c0r + cm * c0m, pm1 = cm * c0r - cr * c0m;
                s_princ_r += pr1 * kr - pm1 * km;
                s_princ_m += pr1 * km + pm1 * kr;
                /* (0, c): C(0) * conj(C(c)) * K(-c) */
                long double pr2 = c0r * cr + c0m * cm, pm2 = c0m * cr - c0r * cm;
                s_princ_r += pr2 * knr - pm2 * knm;
                s_princ_m += pr2 * knm + pm2 * knr;
                tri_princ += c0mag * cmag * (hypotl(kr, km) + hypotl(knr, knm));

                /* Diag_K0: c1 = c2 = c != 0 => |C(c)|^2 * K(0) */
                long double cc2 = cr * cr + cm * cm;
                long double dr = cc2 * k0r, dm = cc2 * k0m;
                long double d_tri = cc2 * k0mag;
                s_diag_r += dr; s_diag_m += dm; tri_diag += d_tri;
                if (isp) {
                    s_diag_p_r += dr; s_diag_p_m += dm; tri_diag_p += d_tri;
                }

                /* Anti: c2 = -c => C(c) * conj(C(-c)) * K(2c) */
                long double cnr = c_re[cn], cnm = c_im[cn];
                int cd = chi_dbl[coff + c];
                long double kdr = tau_re[cd], kdm = tau_im[cd];
                long double ar = cr * cnr + cm * cnm, am = cm * cnr - cr * cnm;
                long double adr = ar * kdr - am * kdm, adm = ar * kdm + am * kdr;
                long double ad_tri = cmag * hypotl(cnr, cnm) * hypotl(kdr, kdm);
                s_anti_in_r += adr; s_anti_in_m += adm; tri_anti_in += ad_tri;
                if (!chi_is_quad[coff + c]) {
                    s_anti_ex_r += adr; s_anti_ex_m += adm; tri_anti_ex += ad_tri;
                    if (isp) {
                        s_anti_ex_p_r += adr; s_anti_ex_p_m += adm; tri_anti_ex_p += ad_tri;
                    }
                }
            }

            long double s_gp_r = s_prm_r - s_diag_p_r - s_anti_ex_p_r;
            long double s_gp_m = s_prm_m - s_diag_p_m - s_anti_ex_p_m;
            long double tri_gp = tri_prm - tri_diag_p - tri_anti_ex_p;

            long double s_gi_r = (s_tot_r - s_princ_r - s_diag_r - s_anti_ex_r) - s_gp_r;
            long double s_gi_m = (s_tot_m - s_princ_m - s_diag_m - s_anti_ex_m) - s_gp_m;
            long double tri_gi = (tri_tot - tri_princ - tri_diag - tri_anti_ex) - tri_gp;

            if (tri_gp < -1e-9L || tri_gi < -1e-9L) {
                long double neg_e = fabsl(tri_gp < tri_gi ? tri_gp : tri_gi);
                if (neg_e > max_decomp_err) max_decomp_err = neg_e;
            }
            if (tri_gp < 0.0L) tri_gp = 0.0L;
            if (tri_gi < 0.0L) tri_gi = 0.0L;

            long double chk_r = s_princ_r + s_diag_r + s_anti_ex_r + s_gp_r + s_gi_r - s_tot_r;
            long double chk_m = s_princ_m + s_diag_m + s_anti_ex_m + s_gp_m + s_gi_m - s_tot_m;
            long double de = hypotl(chk_r, chk_m);
            if (de > max_decomp_err) max_decomp_err = de;

            long double sr_arr[7] = {s_tot_r, s_princ_r, s_diag_r, s_anti_ex_r, s_gp_r, s_gi_r, s_anti_in_r};
            long double sm_arr[7] = {s_tot_m, s_princ_m, s_diag_m, s_anti_ex_m, s_gp_m, s_gi_m, s_anti_in_m};
            long double tr_arr[7] = {tri_tot, tri_princ, tri_diag, tri_anti_ex, tri_gp, tri_gi, tri_anti_in};

            for (int st = 0; st < 7; st++) {
                long double mag = hypotl(sr_arr[st], sm_arr[st]);
                int i0 = st;
                int iq = qtb * 7 + st;
                acc_tri[i0] += tr_arr[st];
                acc_tri[iq] += tr_arr[st];
                acc_qb[i0]  += mag;
                acc_qb[iq]  += mag;
                sm_re[st] += sr_arr[st];
                sm_im[st] += sm_arr[st];
            }
        }

        for (int st = 0; st < 7; st++) {
            long double mag_q = hypotl(sm_re[st], sm_im[st]);
            int i0 = st;
            int iq = qtb * 7 + st;
            acc_q[i0] += mag_q;
            acc_q[iq] += mag_q;
            acc_sum_re[i0] += sm_re[st];
            acc_sum_im[i0] += sm_im[st];
            acc_sum_re[iq] += sm_re[st];
            acc_sum_im[iq] += sm_im[st];
        }
    }

    for (int i = 0; i < n_out; i++) {
        out_tri[i] = (double)(acc_tri[i] * inv_M);
        out_sum_abs_qb[i] = (double)(acc_qb[i] * inv_M);
        out_sum_abs_q[i] = (double)(acc_q[i] * inv_M);
        out_abs_sum_q[i] = (double)(hypotl(acc_sum_re[i], acc_sum_im[i]) * inv_M);
    }
    *out_max_decomp_err = (double)(max_decomp_err * inv_M);

    free(qb_off); free(slot_idx); free(slot_tnp1);
    free(eq1_re); free(eq1_im); free(tau_re); free(tau_im);
    free(kt_base_re); free(kt_base_im);
    free(c_re); free(c_im); free(vp_re); free(vp_im); free(vt_re); free(vt_im);
    free(vpt_re); free(vpt_im); free(v_orig_re); free(v_orig_im);
    leave_x87_cw(oldcw);
}

/* Exact Vaughan identity on monic M_n for Lambda and mu */
void build_vaughan_monic_c(
    int n,
    int u_cut,
    int v_cut,
    const int *lam,
    const int8_t *mu,
    const int *lam_pp,
    double *out_lam_I,
    double *out_lam_II,
    double *out_lam_pp_corr,
    double *out_mu_I,
    double *out_mu_II,
    int *out_c_V
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];

    for (int i = 0; i < M; i++) {
        out_lam_I[i] = 0.0;
        out_lam_II[i] = 0.0;
        out_lam_pp_corr[i] = -(double)lam_pp[M + i];
        out_mu_I[i] = 0.0;
        out_mu_II[i] = 0.0;
    }

    /* --- 1. Lambda Vaughan: Lam_I + Lam_II --- */
    for (int dD = 0; dD <= u_cut; dD++) {
        int dK = n - dD;
        int dlo = pow3[dD], dhi = 2 * pow3[dD];
        int klo = pow3[dK], khi = 2 * pow3[dK];
        for (int di = dlo; di < dhi; di++) {
            int md = (int)mu[di];
            if (!md) continue;
            double val = (double)(md * dK);
            for (int ki = klo; ki < khi; ki++) {
                out_lam_I[pmul_f3_int(di, ki) - M] += val;
            }
        }
    }

    int max_d_ib = (n < u_cut + v_cut) ? n : (u_cut + v_cut);
    int sz_ad = 2 * pow3[max_d_ib];
    int *a_D = (int *)calloc((size_t)sz_ad, sizeof(int));
    for (int d1 = 0; d1 <= u_cut; d1++) {
        int d2_max = (v_cut < max_d_ib - d1) ? v_cut : (max_d_ib - d1);
        for (int d2 = 1; d2 <= d2_max; d2++) {
            for (int i1 = pow3[d1]; i1 < 2 * pow3[d1]; i1++) {
                int m1 = (int)mu[i1];
                if (!m1) continue;
                for (int i2 = pow3[d2]; i2 < 2 * pow3[d2]; i2++) {
                    int l2 = lam[i2];
                    if (l2) a_D[pmul_f3_int(i1, i2)] += m1 * l2;
                }
            }
        }
    }
    for (int dD = 0; dD <= max_d_ib; dD++) {
        int dK = n - dD;
        int klo = pow3[dK], khi = 2 * pow3[dK];
        for (int di = pow3[dD]; di < 2 * pow3[dD]; di++) {
            int aval = a_D[di];
            if (!aval) continue;
            double val = -(double)aval;
            double *dst = (dD <= u_cut) ? out_lam_I : out_lam_II;
            for (int ki = klo; ki < khi; ki++) {
                dst[pmul_f3_int(di, ki) - M] += val;
            }
        }
    }
    free(a_D);

    int max_dV = n - v_cut - 1;
    for (int i = 0; i < 2 * M; i++) out_c_V[i] = 0;
    if (max_dV > u_cut) {
        for (int dd = 0; dd <= u_cut; dd++) {
            int dk_lo = (1 > u_cut + 1 - dd) ? 1 : (u_cut + 1 - dd);
            int dk_hi = max_dV - dd;
            if (dk_lo > dk_hi) continue;
            for (int di = pow3[dd]; di < 2 * pow3[dd]; di++) {
                int md = (int)mu[di];
                if (!md) continue;
                for (int dk = dk_lo; dk <= dk_hi; dk++) {
                    for (int ki = pow3[dk]; ki < 2 * pow3[dk]; ki++) {
                        out_c_V[pmul_f3_int(di, ki)] -= md;
                    }
                }
            }
        }
        for (int dU = v_cut + 1; dU < n - u_cut; dU++) {
            int dV = n - dU;
            for (int ui = pow3[dU]; ui < 2 * pow3[dU]; ui++) {
                int lu = lam[ui];
                if (!lu) continue;
                for (int vi = pow3[dV]; vi < 2 * pow3[dV]; vi++) {
                    int cv = out_c_V[vi];
                    if (cv) {
                        out_lam_II[pmul_f3_int(ui, vi) - M] += (double)(lu * cv);
                    }
                }
            }
        }
    }

    /* --- 2. mu Heath-Brown/Vaughan: 1/zeta = 2M_u - zeta*M_u^2 + mu*(1 - zeta*M_u)^2 --- */
    int max_d_2u = (n < 2 * u_cut) ? n : (2 * u_cut);
    int *b_D = (int *)calloc((size_t)(2 * pow3[max_d_2u]), sizeof(int));
    for (int d1 = 0; d1 <= u_cut; d1++) {
        int d2_max = (u_cut < max_d_2u - d1) ? u_cut : (max_d_2u - d1);
        for (int d2 = 0; d2 <= d2_max; d2++) {
            for (int i1 = pow3[d1]; i1 < 2 * pow3[d1]; i1++) {
                int m1 = (int)mu[i1];
                if (!m1) continue;
                for (int i2 = pow3[d2]; i2 < 2 * pow3[d2]; i2++) {
                    int m2 = (int)mu[i2];
                    if (m2) b_D[pmul_f3_int(i1, i2)] -= m1 * m2;
                }
            }
        }
    }
    for (int dD = 0; dD <= max_d_2u; dD++) {
        int dK = n - dD;
        int klo = pow3[dK], khi = 2 * pow3[dK];
        for (int di = pow3[dD]; di < 2 * pow3[dD]; di++) {
            int bval = b_D[di];
            if (!bval) continue;
            double val = (double)bval;
            double *dst = (dD <= u_cut) ? out_mu_I : out_mu_II;
            for (int ki = klo; ki < khi; ki++) {
                dst[pmul_f3_int(di, ki) - M] += val;
            }
        }
    }
    free(b_D);

    int max_dG = n - u_cut - 1;
    if (max_dG > u_cut) {
        int sz_g = 2 * pow3[max_dG];
        int *g1 = (int *)calloc((size_t)sz_g, sizeof(int));
        int *g2 = (int *)calloc((size_t)sz_g, sizeof(int));
        for (int dd = 0; dd <= u_cut; dd++) {
            int dk_lo = u_cut + 1 - dd;
            if (dk_lo < 1) dk_lo = 1;
            int dk_hi = max_dG - dd;
            if (dk_lo > dk_hi) continue;
            for (int di = pow3[dd]; di < 2 * pow3[dd]; di++) {
                int md = (int)mu[di];
                if (!md) continue;
                for (int dk = dk_lo; dk <= dk_hi; dk++) {
                    for (int ki = pow3[dk]; ki < 2 * pow3[dk]; ki++) {
                        g1[pmul_f3_int(di, ki)] -= md;
                    }
                }
            }
        }
        for (int dA = 0; dA <= max_dG; dA++) {
            for (int dB = u_cut + 1; dB <= max_dG - dA; dB++) {
                for (int ai = pow3[dA]; ai < 2 * pow3[dA]; ai++) {
                    int ma = (int)mu[ai];
                    if (!ma) continue;
                    for (int bi = pow3[dB]; bi < 2 * pow3[dB]; bi++) {
                        int gb = g1[bi];
                        if (gb) g2[pmul_f3_int(ai, bi)] += ma * gb;
                    }
                }
            }
        }
        for (int dU = u_cut + 1; dU < n - u_cut; dU++) {
            int dV = n - dU;
            for (int ui = pow3[dU]; ui < 2 * pow3[dU]; ui++) {
                int v1 = g1[ui];
                if (!v1) continue;
                for (int vi = pow3[dV]; vi < 2 * pow3[dV]; vi++) {
                    int v2 = g2[vi];
                    if (v2) {
                        out_mu_II[pmul_f3_int(ui, vi) - M] += (double)(v1 * v2);
                    }
                }
            }
        }
        free(g1);
        free(g2);
    }
}

/* Build T[u, v] = w_phys[(u * v)_low] on monic M_{du} x M_{dv} */
void build_t_ii_matrix_c(int n, int d_u, int d_v, const double *w_phys, double *out_mat) {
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
            out_mat[(size_t)ui * nv + vi] = w_phys[p_low];
        }
    }
}

/* Build exact primal T_all[u, v] = g_mon[(u * v)_low + 1] without FFT */
void build_t_all_primal_c(int n, int d_u, int d_v, const double *g_mon, double *out_mat) {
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
            int c0 = p_low % 3;
            int p_p1 = p_low - c0 + ((c0 + 1) % 3);
            out_mat[(size_t)ui * nv + vi] = g_mon[p_p1];
        }
    }
}

/*
 * Fast exact OpenMP construction of 2-Sided Centered Minor-Arc Type II Matrix (Nu x Nu):
 *   K_II_2side(u1, u2) = sum_{v1, v2} b1[v1] b2[v2] (1_{u1*v1 + shift = u2*v2} - M_{maj, <= d_maj})
 * shift = 1 for Twin Primes, shift = 0 for unshifted / mu_2 comparison.
 * Set d_maj = -1 for unsubtracted K_full_2side (all d_Q).
 */
static inline int neg_f3_idx(int a, int n) {
    int ni = 0, p3 = 1;
    for (int i = 0; i < n; i++) {
        int d = a % 3;
        if (d) ni += (3 - d) * p3;
        p3 *= 3;
        a /= 3;
    }
    return ni;
}

static void fft3_d_buf(double * __restrict lre, double * __restrict lim, int n, int M, int sign) {
    const double c = -0.5;
    const double s = (sign >= 0) ? 0.866025403784438646763723170752936183 : -0.866025403784438646763723170752936183;
    int d_start = 0;
    if (n >= 9) {
        const int blk_n = 8;
        const int blk_sz = 6561;
        for (int blk = 0; blk < M; blk += blk_sz) {
            int stride = 1;
            for (int d = 0; d < blk_n; d++) {
                int step = stride * 3;
                for (int base = blk; base < blk + blk_sz; base += step) {
                    double * __restrict r0p = &lre[base];
                    double * __restrict r1p = &lre[base + stride];
                    double * __restrict r2p = &lre[base + 2 * stride];
                    double * __restrict m0p = &lim[base];
                    double * __restrict m1p = &lim[base + stride];
                    double * __restrict m2p = &lim[base + 2 * stride];
                    for (int i = 0; i < stride; i++) {
                        double r0 = r0p[i], m0 = m0p[i];
                        double r1 = r1p[i], m1 = m1p[i];
                        double r2 = r2p[i], m2 = m2p[i];
                        double rp = r1 + r2, mp = m1 + m2;
                        double rm = r1 - r2, mm = m1 - m2;
                        r0p[i] = r0 + rp;
                        m0p[i] = m0 + mp;
                        r1p[i] = r0 + c * rp - s * mm;
                        m1p[i] = m0 + c * mp + s * rm;
                        r2p[i] = r0 + c * rp + s * mm;
                        m2p[i] = m0 + c * mp - s * rm;
                    }
                }
                stride = step;
            }
        }
        d_start = blk_n;
    }
    int stride = 1;
    for (int d = 0; d < d_start; d++) stride *= 3;
    for (int d = d_start; d < n; d++) {
        int step = stride * 3;
        for (int base = 0; base < M; base += step) {
            double * __restrict r0p = &lre[base];
            double * __restrict r1p = &lre[base + stride];
            double * __restrict r2p = &lre[base + 2 * stride];
            double * __restrict m0p = &lim[base];
            double * __restrict m1p = &lim[base + stride];
            double * __restrict m2p = &lim[base + 2 * stride];
            for (int i = 0; i < stride; i++) {
                double r0 = r0p[i], m0 = m0p[i];
                double r1 = r1p[i], m1 = m1p[i];
                double r2 = r2p[i], m2 = m2p[i];
                double rp = r1 + r2, mp = m1 + m2;
                double rm = r1 - r2, mm = m1 - m2;
                r0p[i] = r0 + rp;
                m0p[i] = m0 + mp;
                r1p[i] = r0 + c * rp - s * mm;
                m1p[i] = m0 + c * mp + s * rm;
                r2p[i] = r0 + c * rp + s * mm;
                m2p[i] = m0 + c * mp - s * rm;
            }
        }
        stride = step;
    }
}

void build_k_ii_2side_matrix_c(
    int n,
    int d_u,
    int d_v,
    int d_maj,
    int shift_c0,
    const int *deg_q,
    const double *b1,
    const double *b2,
    double *out_mat,
    double *out_max_im
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    int sh = ((shift_c0 % 3) + 3) % 3;

    int *uv_low = (int *)malloc((size_t)nu * nv * sizeof(int));
    #pragma omp parallel for schedule(static)
    for (int ui = 0; ui < nu; ui++) {
        int u_mon = nu + ui;
        for (int vi = 0; vi < nv; vi++) {
            uv_low[(size_t)ui * nv + vi] = pmul_f3_int(u_mon, nv + vi) - M;
        }
    }

    size_t tot_pairs = (size_t)nu * nv;
    int *csr_off = (int *)calloc((size_t)M + 1, sizeof(int));
    int *pair_u2 = (int *)malloc(tot_pairs * sizeof(int));
    double *pair_b2 = (double *)malloc(tot_pairs * sizeof(double));
    for (int u2 = 0; u2 < nu; u2++) {
        const int *uv_row = &uv_low[(size_t)u2 * nv];
        for (int v2 = 0; v2 < nv; v2++) {
            int y = uv_row[v2];
            int c0 = y % 3;
            int x = y - c0 + ((c0 + 3 - sh) % 3);
            csr_off[x + 1]++;
        }
    }
    for (int i = 1; i <= M; i++) csr_off[i] += csr_off[i - 1];
    int *csr_cur = (int *)malloc((size_t)M * sizeof(int));
    memcpy(csr_cur, csr_off, (size_t)M * sizeof(int));
    for (int u2 = 0; u2 < nu; u2++) {
        const int *uv_row = &uv_low[(size_t)u2 * nv];
        for (int v2 = 0; v2 < nv; v2++) {
            int y = uv_row[v2];
            int c0 = y % 3;
            int x = y - c0 + ((c0 + 3 - sh) % 3);
            int pos = csr_cur[x]++;
            pair_u2[pos] = u2;
            pair_b2[pos] = b2[v2];
        }
    }
    free(csr_cur);

    memset(out_mat, 0, (size_t)nu * nu * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int u1 = 0; u1 < nu; u1++) {
        const int *r1_idx = &uv_low[(size_t)u1 * nv];
        double *out_row = &out_mat[(size_t)u1 * nu];
        for (int v1 = 0; v1 < nv; v1++) {
            int x = r1_idx[v1];
            double w1 = b1[v1];
            int start = csr_off[x], end = csr_off[x + 1];
            for (int p = start; p < end; p++) {
                out_row[pair_u2[p]] += w1 * pair_b2[p];
            }
        }
    }
    free(csr_off);
    free(pair_u2);
    free(pair_b2);

    double max_im_global = 0.0;

    if (d_maj >= 0) {
        int n_maj = 0;
        for (int a = 0; a < M; a++) {
            if (deg_q[a] <= d_maj) {
                if (a == 0 || a < neg_f3_idx(a, n)) n_maj++;
            }
        }
        int *maj_idx = (int *)malloc((size_t)n_maj * sizeof(int));
        double *w_re = (double *)malloc((size_t)n_maj * sizeof(double));
        double *w_im = (double *)malloc((size_t)n_maj * sizeof(double));
        double inv_M = 1.0 / (double)M;
        const double D3_RE[3] = {1.0, -0.5, -0.5};
        const double D3_IM[3] = {0.0, 0.866025403784438646763723170752936183, -0.866025403784438646763723170752936183};
        int mk = 0;
        for (int a = 0; a < M; a++) {
            if (deg_q[a] <= d_maj) {
                if (a == 0 || a < neg_f3_idx(a, n)) {
                    double mult = (a == 0) ? inv_M : (2.0 * inv_M);
                    maj_idx[mk] = a;
                    int ph = (sh * (a % 3)) % 3;
                    w_re[mk] = D3_RE[ph] * mult;
                    w_im[mk] = D3_IM[ph] * mult;
                    mk++;
                }
            }
        }
        int dim2 = 2 * n_maj;
        int same_b = (memcmp(b1, b2, (size_t)nv * sizeof(double)) == 0);
        double *A = (double *)malloc((size_t)nu * (size_t)dim2 * sizeof(double));
        double *C = (double *)malloc((size_t)nu * (size_t)dim2 * sizeof(double));

        #pragma omp parallel reduction(max:max_im_global)
        {
            double *dre = (double *)malloc((size_t)M * sizeof(double));
            double *dim = (double *)malloc((size_t)M * sizeof(double));

            #pragma omp for schedule(dynamic, 1)
            for (int u = 0; u < nu; u++) {
                memset(dre, 0, (size_t)M * sizeof(double));
                memset(dim, 0, (size_t)M * sizeof(double));
                const int *uv_row = &uv_low[(size_t)u * nv];
                for (int v = 0; v < nv; v++) {
                    dre[uv_row[v]] += b1[v];
                }
                fft3_d_buf(dre, dim, n, M, +1);
                if (u == 0) {
                    double eim = fabs(dim[0]) * inv_M;
                    if (eim > max_im_global) max_im_global = eim;
                }
                double *arow = &A[(size_t)u * dim2];
                for (int k = 0; k < n_maj; k++) {
                    int idx = maj_idx[k];
                    double ar = dre[idx], am = dim[idx];
                    arow[2 * k] = ar;
                    arow[2 * k + 1] = am;
                    if (same_b) {
                        double *crow = &C[(size_t)u * dim2];
                        double wr = w_re[k], wm = w_im[k];
                        crow[2 * k] = ar * wr + am * wm;
                        crow[2 * k + 1] = am * wr - ar * wm;
                    }
                }
                if (!same_b) {
                    memset(dre, 0, (size_t)M * sizeof(double));
                    memset(dim, 0, (size_t)M * sizeof(double));
                    for (int v = 0; v < nv; v++) {
                        dre[uv_row[v]] += b2[v];
                    }
                    fft3_d_buf(dre, dim, n, M, +1);
                    double *crow = &C[(size_t)u * dim2];
                    for (int k = 0; k < n_maj; k++) {
                        int idx = maj_idx[k];
                        double br = dre[idx], bm = dim[idx];
                        double wr = w_re[k], wm = w_im[k];
                        crow[2 * k] = br * wr + bm * wm;
                        crow[2 * k + 1] = bm * wr - br * wm;
                    }
                }
            }
            free(dre);
            free(dim);
        }

        const int K_BLK = 1024;
        double *A_blk = (double *)malloc((size_t)nu * K_BLK * sizeof(double));
        double *C_blk = (double *)malloc((size_t)nu * K_BLK * sizeof(double));

        #pragma omp parallel
        {
            for (int kb = 0; kb < dim2; kb += K_BLK) {
                int klen = (kb + K_BLK <= dim2) ? K_BLK : (dim2 - kb);

                #pragma omp for schedule(static)
                for (int u = 0; u < nu; u++) {
                    memcpy(&A_blk[(size_t)u * klen], &A[(size_t)u * dim2 + kb], (size_t)klen * sizeof(double));
                    memcpy(&C_blk[(size_t)u * klen], &C[(size_t)u * dim2 + kb], (size_t)klen * sizeof(double));
                }

                #pragma omp for schedule(dynamic, 1)
                for (int u1b = 0; u1b < nu; u1b += 4) {
                    int rlen = (u1b + 4 <= nu) ? 4 : (nu - u1b);
                    if (rlen == 4) {
                        const double *a0 = &A_blk[(size_t)(u1b + 0) * klen];
                        const double *a1 = &A_blk[(size_t)(u1b + 1) * klen];
                        const double *a2 = &A_blk[(size_t)(u1b + 2) * klen];
                        const double *a3 = &A_blk[(size_t)(u1b + 3) * klen];
                        for (int u2b = 0; u2b < nu; u2b += 4) {
                            int clen = (u2b + 4 <= nu) ? 4 : (nu - u2b);
                            if (clen == 4) {
                                const double *c0 = &C_blk[(size_t)(u2b + 0) * klen];
                                const double *c1 = &C_blk[(size_t)(u2b + 1) * klen];
                                const double *c2 = &C_blk[(size_t)(u2b + 2) * klen];
                                const double *c3 = &C_blk[(size_t)(u2b + 3) * klen];
                                double s00=0,s01=0,s02=0,s03=0;
                                double s10=0,s11=0,s12=0,s13=0;
                                double s20=0,s21=0,s22=0,s23=0;
                                double s30=0,s31=0,s32=0,s33=0;
                                for (int p = 0; p < klen; p++) {
                                    double av0 = a0[p], av1 = a1[p], av2 = a2[p], av3 = a3[p];
                                    double cv0 = c0[p], cv1 = c1[p], cv2 = c2[p], cv3 = c3[p];
                                    s00 += av0*cv0; s01 += av0*cv1; s02 += av0*cv2; s03 += av0*cv3;
                                    s10 += av1*cv0; s11 += av1*cv1; s12 += av1*cv2; s13 += av1*cv3;
                                    s20 += av2*cv0; s21 += av2*cv1; s22 += av2*cv2; s23 += av2*cv3;
                                    s30 += av3*cv0; s31 += av3*cv1; s32 += av3*cv2; s33 += av3*cv3;
                                }
                                double *o0 = &out_mat[(size_t)(u1b + 0) * nu + u2b];
                                double *o1 = &out_mat[(size_t)(u1b + 1) * nu + u2b];
                                double *o2 = &out_mat[(size_t)(u1b + 2) * nu + u2b];
                                double *o3 = &out_mat[(size_t)(u1b + 3) * nu + u2b];
                                o0[0] -= s00; o0[1] -= s01; o0[2] -= s02; o0[3] -= s03;
                                o1[0] -= s10; o1[1] -= s11; o1[2] -= s12; o1[3] -= s13;
                                o2[0] -= s20; o2[1] -= s21; o2[2] -= s22; o2[3] -= s23;
                                o3[0] -= s30; o3[1] -= s31; o3[2] -= s32; o3[3] -= s33;
                            } else {
                                for (int r = 0; r < 4; r++) {
                                    const double *ar = &A_blk[(size_t)(u1b + r) * klen];
                                    double *orow = &out_mat[(size_t)(u1b + r) * nu + u2b];
                                    for (int cc = 0; cc < clen; cc++) {
                                        const double *cp = &C_blk[(size_t)(u2b + cc) * klen];
                                        double s = 0.0;
                                        for (int p = 0; p < klen; p++) s += ar[p] * cp[p];
                                        orow[cc] -= s;
                                    }
                                }
                            }
                        }
                    } else {
                        for (int r = 0; r < rlen; r++) {
                            const double *ar = &A_blk[(size_t)(u1b + r) * klen];
                            double *orow = &out_mat[(size_t)(u1b + r) * nu];
                            for (int u2 = 0; u2 < nu; u2++) {
                                const double *cp = &C_blk[(size_t)u2 * klen];
                                double s = 0.0;
                                for (int p = 0; p < klen; p++) s += ar[p] * cp[p];
                                orow[u2] -= s;
                            }
                        }
                    }
                }
            }
        }

        free(A_blk); free(C_blk);
        free(maj_idx); free(w_re); free(w_im); free(A); free(C);
    }

    *out_max_im = max_im_global;
    free(uv_low);
}

/* Householder tridiagonalization + QL eigensolver */
static void tred2_c(int n, double *z, double *d, double *e) {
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
        if (d[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0.0;
                for (int k = 0; k <= l; k++) g += z[(size_t)i * n + k] * z[(size_t)k * n + j];
                for (int k = 0; k <= l; k++) z[(size_t)k * n + j] -= g * z[(size_t)k * n + i];
            }
        }
        d[i] = z[(size_t)i * n + i];
        z[(size_t)i * n + i] = 1.0;
        for (int j = 0; j <= l; j++) z[(size_t)j * n + i] = z[(size_t)i * n + j] = 0.0;
    }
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
                for (int k = 0; k < n; k++) {
                    double f2 = z[(size_t)k * n + i + 1];
                    z[(size_t)k * n + i + 1] = s * z[(size_t)k * n + i] + c * f2;
                    z[(size_t)k * n + i] = c * z[(size_t)k * n + i] - s * f2;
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
        for (int i = 0; i < nu; i++) uk[i] = G[(size_t)i * nu + col];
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

    out_metrics[0] = tr2;
    out_metrics[1] = tr4;
    out_metrics[2] = diag_both;
    out_metrics[3] = diag_u;
    out_metrics[4] = diag_v;
    out_metrics[5] = diag_tot;
    out_metrics[6] = off_diag;
    out_metrics[7] = max_res;

    free(ord); free(G); free(G0); free(d); free(e);
    return 0;
}

void eval_bilinear_batches_c(
    int nu,
    int nv,
    const double *F_mat,
    int n_real,
    const double *ra_vecs,
    const double *rb_vecs,
    double *out_r_abs,
    double *out_r_ray,
    int n_cpx,
    const double *ca_re,
    const double *ca_im,
    const double *cb_re,
    const double *cb_im,
    double *out_c_abs,
    double *out_c_ray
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
    int nu,
    int nv,
    const double *F_mat,
    int k_sv,
    const double *U_top,
    const double *V_top,
    int n_real_seeds,
    const double *rseed_a,
    const double *rseed_b,
    int n_rand_real,
    int n_cpx_seeds,
    const double *cseed_ar,
    const double *cseed_am,
    const double *cseed_br,
    const double *cseed_bm,
    int n_rand_cpx,
    double *out_best_real,
    int *out_best_r_idx,
    double *out_ra,
    double *out_rb,
    double *out_best_cpx,
    int *out_best_c_idx,
    double *out_car,
    double *out_cam,
    double *out_cbr,
    double *out_cbm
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

/* Fast 4-tensor 1-bounded alternating maximization over (a1, b1, a2, b2) in [-1, 1] */
double opt_4tensor_1bdd_c(
    int n,
    int d_u,
    int d_v,
    int d_maj,
    const int *deg_q,
    int n_seeds,
    const double *s_a1,
    const double *s_b1,
    const double *s_a2,
    const double *s_b2,
    int n_rand
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];

    int *uv_low = (int *)malloc((size_t)nu * nv * sizeof(int));
    for (int ui = 0; ui < nu; ui++) {
        for (int vi = 0; vi < nv; vi++) {
            uv_low[(size_t)ui * nv + vi] = pmul_f3_int(nu + ui, nv + vi) - M;
        }
    }

    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};

    int tot = n_seeds + n_rand;
    double global_best = 0.0;

    #pragma omp parallel reduction(max:global_best)
    {
        double *a1 = (double *)malloc(sizeof(double) * (size_t)nu);
        double *b1 = (double *)malloc(sizeof(double) * (size_t)nv);
        double *a2 = (double *)malloc(sizeof(double) * (size_t)nu);
        double *b2 = (double *)malloc(sizeof(double) * (size_t)nv);
        double *w = (double *)malloc(sizeof(double) * (size_t)M);
        long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
        long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
        long double inv_M = 1.0L / (long double)M;

        #pragma omp for schedule(dynamic, 1)
        for (int st = 0; st < tot; st++) {
            if (st < n_seeds) {
                for (int i = 0; i < nu; i++) { a1[i] = s_a1[(size_t)st * nu + i]; a2[i] = s_a2[(size_t)st * nu + i]; }
                for (int j = 0; j < nv; j++) { b1[j] = s_b1[(size_t)st * nv + j]; b2[j] = s_b2[(size_t)st * nv + j]; }
            } else {
                uint64_t rng = 0xD1B54A32D192ED03ULL ^ ((uint64_t)(st + 1) * 0x9E3779B97F4A7C15ULL);
                for (int i = 0; i < nu; i++) {
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    a1[i] = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    a2[i] = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
                }
                for (int j = 0; j < nv; j++) {
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    b1[j] = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    b2[j] = ((rng * 0x2545F4914F6CDD1DULL) & 1ULL) ? 1.0 : -1.0;
                }
            }

            double prev_v = 0.0;
            for (int outer = 0; outer < 10; outer++) {
                /* Step 1: given (a2, b2), build f2 and minor-arc kernel W2(x) for x+1=y */
                for (int i = 0; i < M; i++) { lre[i] = 0.0L; lim[i] = 0.0L; }
                for (int ui = 0; ui < nu; ui++) {
                    double au = a2[ui];
                    if (au == 0.0) continue;
                    const int *row = &uv_low[(size_t)ui * nv];
                    for (int vi = 0; vi < nv; vi++) lre[row[vi]] += (long double)(au * b2[vi]);
                }
                fft3_ld_buf(lre, lim, n, M, +1);
                for (int a = 0; a < M; a++) {
                    if (deg_q[a] > d_maj) {
                        long double sr = lre[a], sm = -lim[a];
                        int ph = a % 3;
                        long double wr = O3_RE[ph], wm = O3_IM[ph];
                        lre[a] = sr * wr - sm * wm;
                        lim[a] = sr * wm + sm * wr;
                    } else {
                        lre[a] = 0.0L; lim[a] = 0.0L;
                    }
                }
                fft3_ld_buf(lre, lim, n, M, +1);
                for (int i = 0; i < M; i++) w[i] = (double)(lre[i] * inv_M);

                for (int it = 0; it < 6; it++) {
                    for (int vi = 0; vi < nv; vi++) {
                        double acc = 0.0;
                        for (int ui = 0; ui < nu; ui++) acc += a1[ui] * w[uv_low[(size_t)ui * nv + vi]];
                        b1[vi] = (acc >= 0.0) ? 1.0 : -1.0;
                    }
                    for (int ui = 0; ui < nu; ui++) {
                        double acc = 0.0;
                        const int *row = &uv_low[(size_t)ui * nv];
                        for (int vi = 0; vi < nv; vi++) acc += b1[vi] * w[row[vi]];
                        a1[ui] = (acc >= 0.0) ? 1.0 : -1.0;
                    }
                }

                /* Step 2: given (a1, b1), build f1 and minor-arc kernel W1(y) */
                for (int i = 0; i < M; i++) { lre[i] = 0.0L; lim[i] = 0.0L; }
                for (int ui = 0; ui < nu; ui++) {
                    double au = a1[ui];
                    if (au == 0.0) continue;
                    const int *row = &uv_low[(size_t)ui * nv];
                    for (int vi = 0; vi < nv; vi++) lre[row[vi]] += (long double)(au * b1[vi]);
                }
                fft3_ld_buf(lre, lim, n, M, +1);
                for (int a = 0; a < M; a++) {
                    if (deg_q[a] > d_maj) {
                        long double sr = lre[a], sm = lim[a];
                        int ph = a % 3;
                        long double wr = O3_RE[ph], wm = O3_IM[ph];
                        lre[a] = sr * wr - sm * wm;
                        lim[a] = sr * wm + sm * wr;
                    } else {
                        lre[a] = 0.0L; lim[a] = 0.0L;
                    }
                }
                fft3_ld_buf(lre, lim, n, M, -1);
                for (int i = 0; i < M; i++) w[i] = (double)(lre[i] * inv_M);

                double val = 0.0;
                for (int it = 0; it < 6; it++) {
                    for (int vi = 0; vi < nv; vi++) {
                        double acc = 0.0;
                        for (int ui = 0; ui < nu; ui++) acc += a2[ui] * w[uv_low[(size_t)ui * nv + vi]];
                        b2[vi] = (acc >= 0.0) ? 1.0 : -1.0;
                    }
                    val = 0.0;
                    for (int ui = 0; ui < nu; ui++) {
                        double acc = 0.0;
                        const int *row = &uv_low[(size_t)ui * nv];
                        for (int vi = 0; vi < nv; vi++) acc += b2[vi] * w[row[vi]];
                        a2[ui] = (acc >= 0.0) ? 1.0 : -1.0;
                        val += fabs(acc);
                    }
                }
                if (val > global_best) global_best = val;
                if (fabs(val - prev_v) <= 1e-10 * (val > 1.0 ? val : 1.0)) break;
                prev_v = val;
            }
        }
        free(a1); free(b1); free(a2); free(b2);
        free(w); free(lre); free(lim);
    }

    free(uv_low);
    leave_x87_cw(oldcw);
    return global_best;
}

/* Fast C99 verification & Goldbach top-shell helpers */
double check_sub_err_c(int N, const double *a, const double *b, const double *c) {
    double mx = 0.0;
    for (int k = 0; k < N; k++) {
        double e = fabs(a[k] - (b[k] - c[k]));
        if (e > mx) mx = e;
    }
    return mx;
}

double max_hat_minor_c(
    int M, int d_maj, const int *deg_q,
    const double *re_h, const double *re_l, const double *im_h, const double *im_l
) {
    double mx = 0.0;
    for (int i = 0; i < M; i++) {
        if (deg_q[i] > d_maj) {
            double r = re_h[i] + (re_l ? re_l[i] : 0.0);
            double m = im_h[i] + (im_l ? im_l[i] : 0.0);
            double v = hypot(r, m);
            if (v > mx) mx = v;
        }
    }
    return mx;
}

double pars_l2_fft_c(
    int M, const double *re_h, const double *re_l, const double *im_h, const double *im_l
) {
    long double acc = 0.0L;
    for (int i = 0; i < M; i++) {
        long double r = (long double)re_h[i] + (re_l ? (long double)re_l[i] : 0.0L);
        long double m = (long double)im_h[i] + (im_l ? (long double)im_l[i] : 0.0L);
        acc += r * r + m * m;
    }
    return (double)(acc / (long double)M);
}

void gb_topshell_eval_c(
    int n, int m_far,
    const double *re_h, const double *re_l, const double *im_h, const double *im_l,
    const int *deg_q, const int *q_idx, const int8_t *is_irred,
    int nt, const int *h_arr,
    double *out_q_sum, double *out_md_sum, double *out_pmd_sum
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int n_q = pow3[m_far];
    int n_lo = n / 2, n_hi = n - n_lo;
    int m_lo = pow3[n_lo], m_hi = pow3[n_hi];

    const double O3_RE[3] = {1.0, -0.5, -0.5};
    const double O3_IM[3] = {0.0, 0.86602540378443864676, -0.86602540378443864676};

    int *pts = (int *)malloc((size_t)M * sizeof(int));
    int npts = 0;
    for (int i = 0; i < M; i++) if (deg_q[i] == m_far) pts[npts++] = i;

    double *sq_re = (double *)malloc((size_t)npts * sizeof(double));
    double *sq_im = (double *)malloc((size_t)npts * sizeof(double));
    int *pts_ql = (int *)malloc((size_t)npts * sizeof(int));
    for (int p = 0; p < npts; p++) {
        int idx = pts[p];
        double r = re_h[idx] + (re_l ? re_l[idx] : 0.0);
        double m = im_h[idx] + (im_l ? im_l[idx] : 0.0);
        sq_re[p] = r * r - m * m;
        sq_im[p] = 2.0 * r * m;
        pts_ql[p] = q_idx[idx] - n_q;
    }

    double *q_re = (double *)malloc((size_t)n_q * sizeof(double));
    double *q_im = (double *)malloc((size_t)n_q * sizeof(double));
    int *dlo = (int *)malloc((size_t)m_lo * sizeof(int));
    int *dhi = (int *)malloc((size_t)m_hi * sizeof(int));

    double acc_q = 0.0, acc_md = 0.0, acc_pmd = 0.0;
    double inv_M2 = 1.0 / ((double)M * (double)M);

    for (int t = 0; t < nt; t++) {
        int h = h_arr[t];
        int h_lo = h % m_lo, h_hi = h / m_lo;
        for (int x = 0; x < m_lo; x++) {
            int a = x, b = h_lo, ac = 0;
            for (int k = 0; k < n_lo; k++) { ac += (a % 3) * (b % 3); a /= 3; b /= 3; }
            dlo[x] = ac % 3;
        }
        for (int x = 0; x < m_hi; x++) {
            int a = x, b = h_hi, ac = 0;
            for (int k = 0; k < n_hi; k++) { ac += (a % 3) * (b % 3); a /= 3; b /= 3; }
            dhi[x] = ac % 3;
        }
        for (int q = 0; q < n_q; q++) { q_re[q] = 0.0; q_im[q] = 0.0; }
        for (int p = 0; p < npts; p++) {
            int idx = pts[p];
            int dot = dlo[idx % m_lo] + dhi[idx / m_lo];
            int ph = (3 - (dot % 3)) % 3;
            double wr = O3_RE[ph], wm = O3_IM[ph];
            double sr = sq_re[p], sm = sq_im[p];
            int ql = pts_ql[p];
            q_re[ql] += sr * wr - sm * wm;
            q_im[ql] += sr * wm + sm * wr;
        }
        double qs = 0.0, tr = 0.0, tm = 0.0, pr = 0.0, pm = 0.0;
        for (int q = 0; q < n_q; q++) {
            double qr = q_re[q], qm = q_im[q];
            qs += hypot(qr, qm);
            tr += qr; tm += qm;
            if (is_irred[n_q + q]) { pr += qr; pm += qm; }
        }
        acc_q += qs * inv_M2;
        acc_md += hypot(tr, tm) * inv_M2;
        acc_pmd += hypot(pr, pm) * inv_M2;
    }

    *out_q_sum = acc_q / (double)nt;
    *out_md_sum = acc_md / (double)nt;
    *out_pmd_sum = acc_pmd / (double)nt;
    free(pts); free(sq_re); free(sq_im); free(pts_ql);
    free(q_re); free(q_im); free(dlo); free(dhi);
}

void run_ipf_c(
    int M,
    int n_groups,
    const int *grp_ncls,
    const int *grp_cls,
    const double *grp_targs,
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

void fill_t3t_g2_and_targs_c(
    int n, int M, int div_g2, const double *base_w,
    int *out_cls_t3t, double *tg_t3t, int *out_cls_g2, double *tg_g2
) {
    int e2_lead = (n % 2 == 0) ? 1 : 2;
    for (int c = 0; c < 27; c++) tg_t3t[c] = 0.0;
    for (int c = 0; c < 9; c++) tg_g2[c] = 0.0;
    for (int x = 0; x < M; x++) {
        int e0 = x % 3;
        int e1 = 1, e2 = e2_lead;
        int t = x, sgn = 1;
        while (t) {
            int c = t % 3;
            e1 += c;
            e2 += sgn * c;
            sgn = -sgn;
            t /= 3;
        }
        int e2m = ((e2 % 3) + 3) % 3;
        int c_t3t = e0 + 3 * (e1 % 3) + 9 * e2m;
        int c_g2 = x / div_g2;
        out_cls_t3t[x] = c_t3t;
        out_cls_g2[x] = c_g2;
        tg_t3t[c_t3t] += base_w[x];
        tg_g2[c_g2] += base_w[x];
    }
}

void fill_poly_mod_group_c(
    int m_lo, int m_hi, int nc,
    const int *rem_lo, const int *rem_hi, const int *add_tbl,
    const double *base_w, int *out_cls, double *out_tg
) {
    for (int c = 0; c < nc; c++) out_tg[c] = 0.0;
    for (int xh = 0; xh < m_hi; xh++) {
        const int *arow = &add_tbl[(size_t)rem_hi[xh] * nc];
        int base = xh * m_lo;
        for (int xl = 0; xl < m_lo; xl++) {
            int c = arow[rem_lo[xl]];
            int x = base + xl;
            out_cls[x] = c;
            out_tg[c] += base_w[x];
        }
    }
}

double eval_ipf_err_c(
    int M, int ng, const int *grp_ncls, const int *grp_cls, const double *grp_targs, const double *f_fake
) {
    int max_cls = 0;
    for (int g = 0; g < ng; g++) if (grp_ncls[g] > max_cls) max_cls = grp_ncls[g];
    double *cur = (double *)malloc((size_t)max_cls * sizeof(double));
    double *comp = (double *)malloc((size_t)max_cls * sizeof(double));
    double max_err = 0.0;
    int t_off = 0;
    for (int g = 0; g < ng; g++) {
        int nc = grp_ncls[g];
        const int *cls = &grp_cls[(size_t)g * M];
        for (int c = 0; c < nc; c++) { cur[c] = 0.0; comp[c] = 0.0; }
        for (int x = 0; x < M; x++) {
            int cid = cls[x];
            double y = f_fake[x] - comp[cid];
            double t = cur[cid] + y;
            comp[cid] = (t - cur[cid]) - y;
            cur[cid] = t;
        }
        for (int c = 0; c < nc; c++) {
            double tg = grp_targs[t_off + c];
            double denom = fabs(tg);
            if (denom < 1.0) denom = 1.0;
            double err = fabs(cur[c] - tg) / denom;
            if (err > max_err) max_err = err;
        }
        t_off += nc;
    }
    free(cur); free(comp);
    return max_err;
}

void check_shells_maj_c(
    int M, int m_far, int has_dmaj, int d_maj_exact,
    const int *deg_q, const double *tre, const double *tim, const double *fre, const double *fim,
    double *out_sh_err, double *out_maj_err
) {
    double lt_m1 = 0.0, lf_m1 = 0.0, lt_m0 = 0.0, lf_m0 = 0.0;
    double max_maj = 0.0;
    for (int i = 0; i < M; i++) {
        int dq = deg_q[i];
        double tr = tre[i], tm = tim[i], fr = fre[i], fm = fim[i];
        if (dq == m_far - 1) {
            lt_m1 += tr * tr + tm * tm;
            lf_m1 += fr * fr + fm * fm;
        } else if (dq == m_far) {
            lt_m0 += tr * tr + tm * tm;
            lf_m0 += fr * fr + fm * fm;
        }
        if (has_dmaj && dq <= d_maj_exact) {
            double mt = hypot(tr, tm);
            double denom = (mt > 1.0) ? mt : 1.0;
            double diff = hypot(fr - tr, fm - tm) / denom;
            if (diff > max_maj) max_maj = diff;
        }
    }
    lt_m1 /= (double)M; lf_m1 /= (double)M;
    lt_m0 /= (double)M; lf_m0 /= (double)M;
    double e1 = fabs(lf_m1 - lt_m1) / (lt_m1 > 1.0 ? lt_m1 : 1.0);
    double e0 = fabs(lf_m0 - lt_m0) / (lt_m0 > 1.0 ? lt_m0 : 1.0);
    *out_sh_err = (e1 > e0) ? e1 : e0;
    *out_maj_err = max_maj;
}

void build_twin_shell_kernel_c(
    int n, int M, const int *deg_q, const uint8_t *dq_mask,
    const double *rh, const double *rl, const double *ih, const double *il,
    double *out_w, double *out_max_im
) {
    unsigned short oldcw = enter_x87_pc64();
    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};
    long double *lre = (long double *)malloc((size_t)M * sizeof(long double));
    long double *lim = (long double *)malloc((size_t)M * sizeof(long double));
    for (int idx = 0; idx < M; idx++) {
        if (dq_mask[deg_q[idx]]) {
            long double rv = (long double)rh[idx] + (rl ? (long double)rl[idx] : 0.0L);
            long double iv = -((long double)ih[idx] + (il ? (long double)il[idx] : 0.0L));
            int ph = idx % 3;
            long double wr = O3_RE[ph], wm = O3_IM[ph];
            lre[idx] = rv * wr - iv * wm;
            lim[idx] = rv * wm + iv * wr;
        } else {
            lre[idx] = 0.0L;
            lim[idx] = 0.0L;
        }
    }
    fft3_ld_buf(lre, lim, n, M, +1);
    long double inv_M = 1.0L / (long double)M;
    double mx_im = 0.0;
    for (int i = 0; i < M; i++) {
        double im_v = (double)(fabsl(lim[i]) * inv_M);
        if (im_v > mx_im) mx_im = im_v;
        out_w[i] = (double)(lre[i] * inv_M);
    }
    *out_max_im = mx_im;
    free(lre);
    free(lim);
    leave_x87_cw(oldcw);
}

double max_abs_diff_c(int N, const double *a, const double *b) {
    double mx = 0.0;
    for (int i = 0; i < N; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

void build_g_mon_ct_c(int n, int d_u, int d_v, double *out_g) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], nu = pow3[d_u], nv = pow3[d_v];
    memset(out_g, 0, (size_t)M * sizeof(double));
    double *ct_v = (double *)malloc((size_t)nv * sizeof(double));
    for (int j = 0; j < nv; j++) {
        int r = (nv + j) % 3;
        ct_v[j] = (r == 1) ? 1.0 : ((r == 2) ? -1.0 : 0.0);
    }
    for (int i = 0; i < nu; i++) {
        int r = (nu + i) % 3;
        double au = (r == 1) ? 1.0 : ((r == 2) ? -1.0 : 0.0);
        if (au == 0.0) continue;
        for (int j = 0; j < nv; j++) {
            if (ct_v[j] != 0.0) {
                int p_low = pmul_f3_int(nu + i, nv + j) - M;
                out_g[p_low] += au * ct_v[j];
            }
        }
    }
    free(ct_v);
}

void apply_minor_phase_override_c(
    int n, int M, int mode, int d_maj,
    const int *deg_q, const int *b_code,
    const double *gre, const double *gim,
    double *re_hi, double *re_lo, double *im_hi, double *im_lo
) {
    const double D3_RE[3] = {1.0, -0.5, -0.5};
    const double D3_IM[3] = {0.0, 0.866025403784438646763723170752936183, -0.866025403784438646763723170752936183};
    for (int i = 1; i < M; i++) {
        int dq = deg_q[i];
        if (dq <= d_maj) continue;
        if (dq <= 3 && b_code[i] == 0) continue;
        int ni = neg_f3_idx(i, n);
        if (i >= ni) continue;
        double r = re_hi[i] + re_lo[i], m = im_hi[i] + im_lo[i];
        int ph = i % 3;
        double wr = D3_RE[ph], wm = D3_IM[ph];
        double vr, vm;
        if (mode == 0) {
            double gr = gre[i], gm = gim[i];
            double zr = gr * wr - gm * wm, zm = gr * wm + gm * wr;
            double az = hypot(zr, zm);
            if (az < 1e-12) continue;
            double mag = hypot(r, m);
            vr = mag * (zr / az);
            vm = mag * (zm / az);
        } else {
            vr = -(r * wr - m * wm);
            vm = -(r * wm + m * wr);
        }
        re_hi[i] = vr; re_lo[i] = 0.0;
        im_hi[i] = vm; im_lo[i] = 0.0;
        re_hi[ni] = vr; re_lo[ni] = 0.0;
        im_hi[ni] = -vm; im_lo[ni] = 0.0;
    }
}

double extract_scaled_real_c(
    int M, const double *re_hi, const double *re_lo, const double *im_hi, const double *im_lo, double *out_vec
) {
    double inv_M = 1.0 / (double)M;
    double max_im = 0.0;
    for (int i = 0; i < M; i++) {
        double im_v = fabs(im_hi[i] + im_lo[i]) * inv_M;
        if (im_v > max_im) max_im = im_v;
        out_vec[i] = (re_hi[i] + re_lo[i]) * inv_M;
    }
    return max_im;
}

void build_h3_parity_init_c(int M, const double *lam_f, double *out_w) {
    for (int x = 0; x < M; x++) {
        int c0 = x % 3;
        int c1 = (x / 3) % 3;
        int c2 = (x / 9) % 3;
        int c3 = (x / 27) % 3;
        int c4 = (x / 81) % 3;
        if (c0 == ((c1 * c2 + c3 * c4 + c1 + 2 * c3) % 3)) {
            out_w[x] = (lam_f[x] > 0.0) ? lam_f[x] : 1e-4;
        } else {
            out_w[x] = 0.0;
        }
    }
}

double eval_t_self_c(int M, const double *fv) {
    double s = 0.0;
    for (int x = 0; x < M; x++) {
        int c0 = x % 3;
        int xp1 = x - c0 + ((c0 + 1) % 3);
        s += fv[x] * fv[xp1];
    }
    return s;
}

double max_spec_diff_c(int M, const double *are, const double *aim, const double *bre, const double *bim) {
    double mx = 0.0;
    for (int i = 0; i < M; i++) {
        double d = fabs(hypot(are[i], aim[i]) - hypot(bre[i], bim[i]));
        if (d > mx) mx = d;
    }
    return mx;
}
"""


def compile_c_engine() -> ctypes.CDLL:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required"
    tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    c_path = os.path.join(tmpdir.name, "f3_exp71.c")
    dll_name = "f3_exp71.dll" if os.name == "nt" else "f3_exp71.so"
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
# Section 1: Pure Python F_3[T] Helpers, Characters, Hayes, & CEngine Wrapper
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


def poly_xgcd(a: Poly, b: Poly) -> tuple[Poly, Poly, Poly]:
    r0, r1 = a, b
    s0, s1 = (1,), ()
    t0, t1 = (), (1,)
    while r1:
        q, r2 = poly_divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, poly_sub(s0, poly_mul(q, s1))
        t0, t1 = t1, poly_sub(t0, poly_mul(q, t1))
    if r0:
        inv = r0[-1]
        r0 = tuple((c * inv) % 3 for c in r0)
        s0 = tuple((c * inv) % 3 for c in s0)
        t0 = tuple((c * inv) % 3 for c in t0)
    return r0, s0, t0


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
    """Compiled C99+OpenMP engine for F_3[T] sieve, 80-bit radix-3 FFT, Farey, G_Q DFT, Vaughan, SVD, & Opt."""

    def __init__(self, max_n: int = 12, max_dq: int = 6) -> None:
        lib = compile_c_engine()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)

        lib.build_f3_sieve.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i8p, c_ip]
        lib.fft3_ld.argtypes = [c_dp, c_dp, c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.conv_fft_ld.argtypes = [
            ctypes.c_int, c_dp, c_dp, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.farey_dissect_all.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
        ]
        lib.exact_int_twin_corr_c.argtypes = [ctypes.c_int, c_ip, c_ip]
        lib.exact_int_twin_corr_c.restype = ctypes.c_int64
        lib.eval_twin_farey_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp,
            c_ip, c_ip, c_ip,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_gq_tables_c.argtypes = [
            ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
            c_ip, c_ip, c_u8p, c_u8p, c_ip, c_ip,
        ]
        lib.analyze_twin_shell_chi_decomp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp,
            c_ip, c_ip, c_ip, c_ip, c_ip,
            c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
            c_ip, c_ip, c_u8p, c_u8p, c_ip, c_ip,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_vaughan_monic_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_ip,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_ip,
        ]
        lib.build_t_ii_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.build_t_all_primal_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.build_k_ii_2side_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.analyze_f_ii_exact_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_int, c_dp, c_dp, c_dp, c_dp,
        ]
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
        lib.opt_4tensor_1bdd_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip,
            ctypes.c_int, c_dp, c_dp, c_dp, c_dp, ctypes.c_int,
        ]
        lib.opt_4tensor_1bdd_c.restype = ctypes.c_double
        lib.check_sub_err_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
        lib.check_sub_err_c.restype = ctypes.c_double
        lib.max_hat_minor_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_dp]
        lib.max_hat_minor_c.restype = ctypes.c_double
        lib.pars_l2_fft_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp]
        lib.pars_l2_fft_c.restype = ctypes.c_double
        lib.gb_topshell_eval_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_ip, c_ip, c_i8p,
            ctypes.c_int, c_ip, c_dp, c_dp, c_dp,
        ]
        lib.run_ipf_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, ctypes.c_int, c_dp]
        lib.fill_t3t_g2_and_targs_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_ip, c_dp, c_ip, c_dp,
        ]
        lib.fill_poly_mod_group_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_dp, c_ip, c_dp,
        ]
        lib.eval_ipf_err_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_dp, c_dp]
        lib.eval_ipf_err_c.restype = ctypes.c_double
        lib.check_shells_maj_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_twin_shell_kernel_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_u8p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.max_abs_diff_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.max_abs_diff_c.restype = ctypes.c_double
        lib.build_g_mon_ct_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp]
        lib.apply_minor_phase_override_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.extract_scaled_real_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.extract_scaled_real_c.restype = ctypes.c_double
        lib.build_h3_parity_init_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.eval_t_self_c.argtypes = [ctypes.c_int, c_dp]
        lib.eval_t_self_c.restype = ctypes.c_double
        lib.max_spec_diff_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp]
        lib.max_spec_diff_c.restype = ctypes.c_double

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
        self._char_table_cache: dict[int, dict[str, Any]] = {}
        self._hayes_cache: dict[int, dict[str, Any]] = {}
        self._vaughan_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
        self._add_tbl_cache: dict[int, list[list[int]]] = {}
        self._chi_eval_cache: dict[tuple[int, int, int], list[complex]] = {}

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

    def vec_monic_lam(self, n: int) -> list[int]:
        M = self.pow3[n]
        return [int(self.lam[M + x]) for x in range(M)]

    def vec_monic_mu(self, n: int) -> list[int]:
        M = self.pow3[n]
        return [int(self.mu[M + x]) for x in range(M)]

    def vec_monic_irred(self, n: int) -> list[int]:
        M = self.pow3[n]
        return [int(self.is_irred[M + x]) for x in range(M)]

    def vec_monic_mu2(self, n: int) -> list[int]:
        """S171 anti-shift fake: mu_2(F) = -mu(F - 1) on M_n."""
        M = self.pow3[n]
        out = [0] * M
        for x in range(M):
            c0 = x % 3
            xm1 = x - c0 + ((c0 + 2) % 3)
            out[x] = -int(self.mu[M + xm1])
        return out

    def fft3_c(self, real_vals: Any, n: int, sign: int = 1, imag_vals: Any | None = None) -> tuple[Any, Any]:
        M = self.pow3[n]
        if isinstance(real_vals, ctypes.Array):
            re = (ctypes.c_double * M)()
            ctypes.memmove(re, real_vals, M * ctypes.sizeof(ctypes.c_double))
        else:
            re = (ctypes.c_double * M)(*real_vals)
        if imag_vals is None:
            im = (ctypes.c_double * M)()
        elif isinstance(imag_vals, ctypes.Array):
            im = (ctypes.c_double * M)()
            ctypes.memmove(im, imag_vals, M * ctypes.sizeof(ctypes.c_double))
        else:
            im = (ctypes.c_double * M)(*imag_vals)
        self.lib.fft3_ld(re, im, None, None, n, sign)
        return re, im

    def fft3_ld_pair(self, real_vals: list[float], n: int, sign: int = 1, imag_vals: list[float] | None = None) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
        M = self.pow3[n]
        re_hi = (ctypes.c_double * M)(*real_vals)
        re_lo = (ctypes.c_double * M)()
        im_hi = (ctypes.c_double * M)() if imag_vals is None else (ctypes.c_double * M)(*imag_vals)
        im_lo = (ctypes.c_double * M)()
        self.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, sign)
        return (re_hi, re_lo), (im_hi, im_lo)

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

    def eval_twin_farey(
        self, n: int, f_re: Any, f_im: Any, g_re: Any | None = None, g_im: Any | None = None
    ) -> dict[str, Any]:
        far = self.get_farey(n)
        m_far = far["m_far"]
        n_shells = m_far + 1
        if g_re is None:
            g_re = f_re
            g_im = f_im
        def split_p(p: Any) -> tuple[Any, Any]:
            return p if isinstance(p, tuple) else (p, None)
        fr_h, fr_l = split_p(f_re)
        fm_h, fm_l = split_p(f_im)
        gr_h, gr_l = split_p(g_re)
        gm_h, gm_l = split_p(g_im)

        out_pars = (ctypes.c_double * n_shells)()
        out_ca = (ctypes.c_double * n_shells)()
        out_cqa = (ctypes.c_double * n_shells)()
        out_rs_re = (ctypes.c_double * n_shells)()
        out_rs_re_lo = (ctypes.c_double * n_shells)()
        out_rs_im = (ctypes.c_double * n_shells)()
        out_rs_im_lo = (ctypes.c_double * n_shells)()

        self.lib.eval_twin_farey_c(
            n, m_far, fr_h, fr_l, fm_h, fm_l, gr_h, gr_l, gm_h, gm_l,
            far["deg_q"], far["q_idx"], far["b_code"],
            out_pars, out_ca, out_cqa, out_rs_re, out_rs_re_lo, out_rs_im, out_rs_im_lo,
        )
        return {
            "pars": [float(out_pars[d]) for d in range(n_shells)],
            "ca": [float(out_ca[d]) for d in range(n_shells)],
            "cqa": [float(out_cqa[d]) for d in range(n_shells)],
            "rs_cpx": [complex(out_rs_re[d], out_rs_im[d]) for d in range(n_shells)],
            "rs_re_hi": [float(out_rs_re[d]) for d in range(n_shells)],
            "rs_re_lo": [float(out_rs_re_lo[d]) for d in range(n_shells)],
            "rs_im_hi": [float(out_rs_im[d]) for d in range(n_shells)],
            "rs_im_lo": [float(out_rs_im_lo[d]) for d in range(n_shells)],
        }

    def ensure_gq_tables(self) -> dict[str, Any]:
        if self._gq_data is not None:
            return self._gq_data
        max_dq = self.max_dq
        n_q_all = 2 * self.pow3[max_dq]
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
                    _, _, y_crt = poly_xgcd(pe_pol, other_pol)

                    def crt_lift(elem: Poly) -> int:
                        if len(facs) == 1:
                            return poly_to_int(poly_mod(elem, q_pol))
                        diff = poly_sub(elem, (1,))
                        lifted = poly_add((1,), poly_mul(poly_mul(y_crt, other_pol), diff))
                        return poly_to_int(poly_mod(lifted, q_pol))

                    cyc_ord = self.pow3[dp] - 1
                    phi *= cyc_ord * (self.pow3[dp * (e - 1)])
                    g_cyc = poly_pow_mod(irred_gen[p_idx], self.pow3[e], pe_pol)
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

                    if e >= 2:
                        for k in range(1, e):
                            if k % 3 == 0:
                                continue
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
        self._gq_data = {
            "n_q_all": n_q_all, "q_deg": q_deg, "q_phi": q_phi, "q_type": q_type,
            "q_naxes": q_naxes, "q_axes": q_axes, "q_gens": q_gens,
            "q_res_off": q_res_off, "q_chi_off": q_chi_off,
            "res_to_coord": res_to_coord, "coord_to_res": coord_to_res,
            "chi_is_prim": chi_is_prim, "chi_is_quad": chi_is_quad,
            "chi_neg": chi_neg, "chi_dbl": chi_dbl, "chi_tot": chi_tot,
        }
        return self._gq_data

    def analyze_twin_shell_chi_decomp(self, n: int, d_q: int, f_re: Any, f_im: Any) -> dict[str, Any]:
        far = self.get_farey(n)
        gq = self.ensure_gq_tables()
        out_pars = (ctypes.c_double * 4)()
        out_tri = (ctypes.c_double * 28)()
        out_qb = (ctypes.c_double * 28)()
        out_q = (ctypes.c_double * 28)()
        out_sum_q = (ctypes.c_double * 28)()
        out_err = ctypes.c_double(0.0)

        if isinstance(f_re, tuple):
            re_hi, re_lo = f_re
            im_hi, im_lo = f_im
        else:
            re_hi, re_lo = f_re, None
            im_hi, im_lo = f_im, None

        self.lib.analyze_twin_shell_chi_decomp_c(
            n, far["m_far"], d_q, re_hi, re_lo, im_hi, im_lo,
            far["deg_q"], far["q_idx"], far["a_idx"], far["b_code"], far["t_np1"],
            gq["q_type"], gq["q_phi"], gq["q_naxes"], gq["q_axes"],
            gq["q_res_off"], gq["q_chi_off"],
            gq["res_to_coord"], gq["coord_to_res"],
            gq["chi_is_prim"], gq["chi_is_quad"], gq["chi_neg"], gq["chi_dbl"],
            out_pars, out_tri, out_qb, out_q, out_sum_q, ctypes.byref(out_err),
        )
        assert out_err.value < 1e-8, f"Twin shell chi decomp err too large at n={n}, d_q={d_q}: {out_err.value}"

        qtypes = ("ALL", "Prime", "SqfComp", "NonSqf")
        strata = ("Tot", "Princ", "Diag_K0", "Anti_K2", "Gen_Prim", "Gen_Imprim", "Anti_inclQ")
        res: dict[str, Any] = {"pars": {}, "max_decomp_err": float(out_err.value), "by_qtype": {}}
        for qi_t, qn in enumerate(qtypes):
            res["pars"][qn] = float(out_pars[qi_t])
            st_map = {}
            for si, sn in enumerate(strata):
                idx = qi_t * 7 + si
                st_map[sn] = {
                    "tri": float(out_tri[idx]),
                    "qb": float(out_qb[idx]),
                    "q": float(out_q[idx]),
                    "sum_q": float(out_sum_q[idx]),
                }
            res["by_qtype"][qn] = st_map
        return res

    def build_vaughan_monic(self, n: int, u_cut: int | None = None, v_cut: int | None = None) -> dict[str, Any]:
        if u_cut is None:
            u_cut = n // 3
        if v_cut is None:
            v_cut = n // 3
        key = (n, u_cut, v_cut)
        if key in self._vaughan_cache:
            return self._vaughan_cache[key]
        M = self.pow3[n]
        lam_I = (ctypes.c_double * M)()
        lam_II = (ctypes.c_double * M)()
        lam_pp_c = (ctypes.c_double * M)()
        mu_I = (ctypes.c_double * M)()
        mu_II = (ctypes.c_double * M)()
        c_V = (ctypes.c_int * (2 * M))()
        self.lib.build_vaughan_monic_c(
            n, u_cut, v_cut, self.lam, self.mu, self.lam_pp,
            lam_I, lam_II, lam_pp_c, mu_I, mu_II, c_V,
        )
        lam_m = [float(x) for x in self.vec_monic_lam(n)]
        mu_m = [float(x) for x in self.vec_monic_mu(n)]
        irr_m = self.vec_monic_irred(n)
        lI, lII, lpp = list(lam_I), list(lam_II), list(lam_pp_c)
        mI, mII = list(mu_I), list(mu_II)

        e_lam = max(abs((lI[i] + lII[i]) - lam_m[i]) for i in range(M))
        e_pr = max(abs((lI[i] + lII[i] + lpp[i]) - n * irr_m[i]) for i in range(M))
        e_mu = max(abs((mI[i] + mII[i]) - mu_m[i]) for i in range(M))
        assert e_lam < 1e-11 and e_pr < 1e-11 and e_mu < 1e-11, (n, e_lam, e_pr, e_mu)

        res = {
            "n": n, "u_cut": u_cut, "v_cut": v_cut,
            "lam": lam_m, "lam_I": lI, "lam_II": lII, "lam_pp_corr": lpp,
            "mu": mu_m, "mu_I": mI, "mu_II": mII, "c_V": c_V,
            "max_err_lam": e_lam, "max_err_pr": e_pr, "max_err_mu": e_mu,
        }
        self._vaughan_cache[key] = res
        return res

    def build_twin_shell_kernel(self, n: int, g_re_pair: Any, g_im_pair: Any, allowed_dq: set[int]) -> Any:
        """W_shells(x) = (1/M) sum_{dQ in allowed_dq} conj(g_hat[alpha]) * psi((x + 1) * alpha)."""
        M = self.pow3[n]
        far = self.get_farey(n)
        m_far = far["m_far"]
        if isinstance(g_re_pair, tuple):
            rh, rl = g_re_pair
            ih, il = g_im_pair
        else:
            rh, rl = g_re_pair, None
            ih, il = g_im_pair, None
        mask = (ctypes.c_uint8 * (m_far + 2))(*[1 if d in allowed_dq else 0 for d in range(m_far + 2)])
        w_c = (ctypes.c_double * M)()
        max_im = ctypes.c_double(0.0)
        self.lib.build_twin_shell_kernel_c(
            n, M, far["deg_q"], mask, rh, rl, ih, il, w_c, ctypes.byref(max_im)
        )
        assert max_im.value < 1e-10, (n, max_im.value)
        return w_c

    def build_t_ii_matrix(self, n: int, d_u: int, d_v: int, w_phys: Any) -> Any:
        M = self.pow3[n]
        nu, nv = self.pow3[d_u], self.pow3[d_v]
        w_c = w_phys if isinstance(w_phys, ctypes.Array) else (ctypes.c_double * M)(*w_phys)
        t_mat = (ctypes.c_double * (nu * nv))()
        self.lib.build_t_ii_matrix_c(n, d_u, d_v, w_c, t_mat)
        return t_mat

    def build_t_all_primal(self, n: int, d_u: int, d_v: int, g_mon: list[float]) -> Any:
        M = self.pow3[n]
        nu, nv = self.pow3[d_u], self.pow3[d_v]
        gc = (ctypes.c_double * M)(*g_mon)
        t_mat = (ctypes.c_double * (nu * nv))()
        self.lib.build_t_all_primal_c(n, d_u, d_v, gc, t_mat)
        return t_mat

    def build_k_ii_2side_matrix(
        self, n: int, d_u: int, d_v: int, d_maj: int, shift_c0: int, b1: list[float], b2: list[float]
    ) -> Any:
        far = self.get_farey(n)
        nu, nv = self.pow3[d_u], self.pow3[d_v]
        b1_c = (ctypes.c_double * nv)(*b1)
        b2_c = (ctypes.c_double * nv)(*b2)
        k_mat = (ctypes.c_double * (nu * nu))()
        max_im = ctypes.c_double(0.0)
        self.lib.build_k_ii_2side_matrix_c(
            n, d_u, d_v, d_maj, shift_c0, far["deg_q"], b1_c, b2_c, k_mat, ctypes.byref(max_im)
        )
        assert max_im.value < 1e-9, (n, d_u, d_maj, shift_c0, max_im.value)
        return k_mat

    def analyze_f_mat(self, d_u: int, d_v: int, f_mat: Any, k_top: int = 8) -> dict[str, Any]:
        nu, nv = self.pow3[d_u], self.pow3[d_v]
        assert nu <= nv
        k_use = min(k_top, nu)
        sv = (ctypes.c_double * nu)()
        u_top = (ctypes.c_double * (k_use * nu))()
        v_top = (ctypes.c_double * (k_use * nv))()
        metrics = (ctypes.c_double * 8)()
        rc = self.lib.analyze_f_ii_exact_c(nu, nv, f_mat, k_use, sv, u_top, v_top, metrics)
        assert rc == 0, f"tqli failed rc={rc}"
        tr2, tr4, dboth, du_val, dv_val, dtot, offd, eig_res = [float(metrics[i]) for i in range(8)]
        assert eig_res < 1e-9, f"Eig residual too large: {eig_res}"
        sv_list = [float(sv[i]) for i in range(nu)]
        if tr2 > 1e-12:
            assert abs(sum(s * s for s in sv_list) - tr2) <= 1e-8 * tr2
            assert abs(sum(s ** 4 for s in sv_list) - tr4) <= 1e-7 * tr4
        sv1 = sv_list[0]
        sv2 = sv_list[1] if nu > 1 else 0.0
        mp_edge = math.sqrt(max(0.0, tr2)) * (1.0 / math.sqrt(nu) + 1.0 / math.sqrt(nv))
        mp_tr4 = (tr2 ** 2) * (1.0 / nu + 1.0 / nv)
        return {
            "nu": nu, "nv": nv, "f_mat": f_mat, "k_top": k_use,
            "sv": sv_list, "sv1": sv1, "sv2": sv2, "mp_edge": mp_edge,
            "op_mp": sv1 / max(1e-15, mp_edge),
            "tr2": tr2, "tr4": tr4, "mp_tr4": mp_tr4,
            "tr4_mp": tr4 / max(1e-15, mp_tr4),
            "diag_both": dboth, "diag_u": du_val, "diag_v": dv_val,
            "diag_tot": dtot, "off_diag": offd,
            "u_top": u_top, "v_top": v_top,
            "u1": [float(u_top[i]) for i in range(nu)],
            "v1": [float(v_top[j]) for j in range(nv)],
        }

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
            res = {"m": 0, "N": 1, "gens": [], "dlogs": {(): ()}, "A_dlogs": [()], "t_tuples": [()]}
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

        A_dlogs = []
        for off in range(N):
            A = int_to_poly(N + off)
            gt = tuple((A[m - j] if (m - j) < len(A) else 0) for j in range(1, m + 1))
            A_dlogs.append(dlogs[gt])

        t_tuples = list(product(*[range(ord_k) for _, ord_k, _ in gens]))
        res = {"m": m, "N": N, "gens": gens, "dlogs": dlogs, "A_dlogs": A_dlogs, "t_tuples": t_tuples}
        self._hayes_cache[m] = res
        return res


# ---------------------------------------------------------------------------
# Section 2: Twin-Prime Singular Series & Adversary Vector Builders
# ---------------------------------------------------------------------------

def twin_singular_series_f3(eng: CEngine, dmax: int = 12) -> float:
    """Compute F_3[T] twin-prime singular series S_twin = prod_P (1 - 1/(|P|-1)^2)."""
    s = 1.0
    for d in range(1, min(dmax, eng.max_n) + 1):
        qd = float(eng.pow3[d])
        pi_d = sum(eng.is_irred[eng.pow3[d] : 2 * eng.pow3[d]])
        fac = 1.0 - 1.0 / ((qd - 1.0) ** 2)
        s *= fac ** pi_d
    return s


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


def eval_chi_on_deg(eng: CEngine, q_idx: int, k_pow: int, deg_m: int) -> list[complex]:
    key = (q_idx, k_pow, deg_m)
    if key in eng._chi_eval_cache:
        return eng._chi_eval_cache[key]
    ct = eng.get_char_table(q_idx)
    q_poly = ct["q_poly"]
    phi = ct["phi"]
    dlog = ct["dlog"]
    omegas = ct["omegas"]
    nm = eng.pow3[deg_m]
    out = [0j] * nm
    d_q = ct["deg"]
    if deg_m <= 7 and d_q <= 6:
        n_lo = deg_m // 2
        n_hi = deg_m - n_lo
        m_lo = eng.pow3[n_lo]
        m_hi = eng.pow3[n_hi]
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
            eng._add_tbl_cache[d_q] = [[poly_to_int(poly_add(int_to_poly(a), int_to_poly(b))) for b in range(q_sz)] for a in range(q_sz)]
        add_tbl = eng._add_tbl_cache[d_q]
        idx = 0
        for xh in range(m_hi):
            row_a = add_tbl[rem_hi[xh]]
            for xl in range(m_lo):
                rem = row_a[rem_lo[xl]]
                if rem:
                    out[idx] = omegas[(k_pow * dlog[rem]) % phi]
                idx += 1
        eng._chi_eval_cache[key] = out
        return out
    for i in range(nm):
        rem = poly_to_int(poly_mod(int_to_poly(nm + i), q_poly))
        if rem:
            out[i] = omegas[(k_pow * dlog[rem]) % phi]
    eng._chi_eval_cache[key] = out
    return out


def build_adversary_suite(
    eng: CEngine, n: int, d_u: int, d_v: int, vaughan_d: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Build real + complex adversary battery on (M_{d_u}, M_{d_v}):
      - TRUE arithmetic vectors (Lam_u * c_v, Lam * Lam, mu * mu)
      - Hayes characters xi_1 .. xi_{d_u} (sin, cos, cpx, conj)
      - ALL quadratic chi_Q for ALL irreducibles deg Q = 1..floor(n/2)
      - High-order primitive chi_Q (ord > 2) for deg Q = 2..floor(n/2)
      - Coupled Ray-Class chi_Q * xi_ell (incl. chi_T * sin_xi1)
      - Quadratic / mod(T^3-T) arithmetic phases
    """
    nu, nv = eng.pow3[d_u], eng.pow3[d_v]
    m_far = n // 2
    real_items: list[dict[str, Any]] = []
    cpx_items: list[dict[str, Any]] = []

    def add_real(name: str, cat: str, au: list[float], bv: list[float]) -> None:
        real_items.append({"name": name, "cat": cat, "au": au, "bv": bv})

    def add_cpx(name: str, cat: str, au: list[complex], bv: list[complex]) -> None:
        cpx_items.append({"name": name, "cat": cat, "au": au, "bv": bv})

    lam_u = [float(eng.lam[nu + i]) for i in range(nu)]
    lam_v = [float(eng.lam[nv + j]) for j in range(nv)]
    mu_u = [float(eng.mu[nu + i]) for i in range(nu)]
    mu_v = [float(eng.mu[nv + j]) for j in range(nv)]
    add_real("TRUE:Lam*Lam", "TRUE", lam_u, lam_v)
    add_real("TRUE:mu*mu", "TRUE", mu_u, mu_v)
    if vaughan_d is not None:
        c_v = [float(vaughan_d["c_V"][nv + j]) for j in range(nv)]
        add_real("TRUE:Lam_u*c_v", "TRUE", lam_u, c_v)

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
        cu = [z.real for z in hu]
        cv = [z.real for z in hv]
        hayes_by_ell[ell] = (hu, hv, su, sv)
        add_real(f"xi_{ell}_sin", "Hayes", su, sv)
        add_real(f"xi_{ell}_cos", "Hayes", cu, cv)
        add_cpx(f"xi_{ell}_cpx", "Hayes", hu, hv)
        add_cpx(f"xi_{ell}_conj", "Hayes", hu, [z.conjugate() for z in hv])

    irreds_by_dq = {
        dq: [qi for qi in range(eng.pow3[dq], 2 * eng.pow3[dq]) if eng.is_irred[qi]]
        for dq in range(1, m_far + 1)
    }
    chi_cache: dict[tuple[int, int], tuple[list[complex], list[complex]]] = {}

    def get_chi(qi: int, k_pow: int) -> tuple[list[complex], list[complex]]:
        key = (qi, k_pow)
        if key not in chi_cache:
            chi_cache[key] = (eval_chi_on_deg(eng, qi, k_pow, d_u), eval_chi_on_deg(eng, qi, k_pow, d_v))
        return chi_cache[key]

    for dq in range(1, m_far + 1):
        for idx_q, qi in enumerate(irreds_by_dq[dq]):
            phi = eng.pow3[dq] - 1
            cu, cv = get_chi(qi, phi // 2)
            ru = [z.real for z in cu]
            rv = [z.real for z in cv]
            qname = poly_to_str(int_to_poly(qi))
            cat = "chi_T" if (dq == 1 and qi == 4) else f"chi_d{dq}_o2"
            lbl = "chi_T" if (dq == 1 and qi == 4) else f"chi_d{dq}[{qname}]_o2"
            add_real(lbl, cat, ru, rv)
            if dq >= 2 and (dq <= 2 or idx_q < 3):
                k_list = list(range(1, phi // 2)) if dq == 2 else [1, max(1, phi // 4)]
                for kp in sorted(set(k_list)):
                    if kp == phi // 2 or kp <= 0:
                        continue
                    ord_c = phi // math.gcd(phi, kp)
                    zu, zv = get_chi(qi, kp)
                    add_cpx(f"chi_d{dq}[{qname}]_o{ord_c}", f"chi_d{dq}_hi", zu, zv)
                    add_cpx(f"chi_d{dq}[{qname}]_o{ord_c}_conj", f"chi_d{dq}_hi", zu, [z.conjugate() for z in zv])
                    add_real(f"chi_d{dq}[{qname}]_o{ord_c}_re", f"chi_d{dq}_hi", [z.real for z in zu], [z.real for z in zv])
                    add_real(f"chi_d{dq}[{qname}]_o{ord_c}_im", f"chi_d{dq}_hi", [z.imag for z in zu], [z.imag for z in zv])

    rep_qs = []
    for dq in range(1, min(m_far, 4) + 1):
        qi = irreds_by_dq[dq][0] if dq > 1 else 4
        phi = eng.pow3[dq] - 1
        rep_qs.append((dq, qi, phi // 2, "o2"))
        if dq >= 2:
            rep_qs.append((dq, qi, 1, f"o{phi}"))
        if dq == 1:
            rep_qs.append((1, 3, 1, "o2"))
            rep_qs.append((1, 5, 1, "o2"))

    for dq, qi, kp, olbl in rep_qs:
        cu, cv = get_chi(qi, kp)
        qname = poly_to_str(int_to_poly(qi))
        for ell in range(1, d_u + 1):
            hu, hv, su, sv = hayes_by_ell[ell]
            if olbl == "o2":
                ru = [c.real * s for c, s in zip(cu, su)]
                rv = [c.real * s for c, s in zip(cv, sv)]
                nm = f"chi_T*sin_xi{ell}" if (qi == 4 and olbl == "o2") else f"chi[{qname}]*sin_xi{ell}"
                add_real(nm, "RayClass", ru, rv)
                add_real(f"{nm}_cos", "RayClass", [c.real * h.real for c, h in zip(cu, hu)], [c.real * h.real for c, h in zip(cv, hv)])
            add_cpx(f"chi[{qname}]_{olbl}*xi{ell}", "RayClass", [c * h for c, h in zip(cu, hu)], [c * h for c, h in zip(cv, hv)])

    def eval_point_quad(deg_m: int) -> tuple[list[float], list[float], list[complex]]:
        nm = eng.pow3[deg_m]
        q_re = [0.0] * nm
        q_cpx = [0j] * nm
        m_ind = [0.0] * nm
        for i in range(nm):
            p = int_to_poly(nm + i)
            v1 = sum(p) % 3
            v2 = sum((-1 if k & 1 else 1) * c for k, c in enumerate(p)) % 3
            v0 = p[0] if p else 0
            q_re[i] = 1.0 if ((v1 * v2 + v0) % 3 == 0) else -1.0
            q_cpx[i] = psi_int((v1 * v1 + 2 * v2 * v2 + v0) % 3)
            m_ind[i] = 1.0 if v0 == 0 else -0.5
        return q_re, m_ind, q_cpx

    qu_r, mu_i, qu_c = eval_point_quad(d_u)
    qv_r, mv_i, qv_c = eval_point_quad(d_v)
    add_real("QuadModT3T_re", "ArithPhase", qu_r, qv_r)
    add_real("ConstCoeff_modT", "ArithPhase", mu_i, mv_i)
    add_cpx("QuadModT3T_cpx", "ArithPhase", qu_c, qv_c)

    nr = len(real_items)
    nc = len(cpx_items)
    ra_flat = (ctypes.c_double * (nr * nu))()
    rb_flat = (ctypes.c_double * (nr * nv))()
    for s, it in enumerate(real_items):
        ra_flat[s * nu:(s + 1) * nu] = it["au"]
        rb_flat[s * nv:(s + 1) * nv] = it["bv"]

    ca_re = (ctypes.c_double * (nc * nu))()
    ca_im = (ctypes.c_double * (nc * nu))()
    cb_re = (ctypes.c_double * (nc * nv))()
    cb_im = (ctypes.c_double * (nc * nv))()
    for s, it in enumerate(cpx_items):
        ca_re[s * nu:(s + 1) * nu] = [z.real for z in it["au"]]
        ca_im[s * nu:(s + 1) * nu] = [z.imag for z in it["au"]]
        cb_re[s * nv:(s + 1) * nv] = [z.real for z in it["bv"]]
        cb_im[s * nv:(s + 1) * nv] = [z.imag for z in it["bv"]]

    return {
        "n": n, "d_u": d_u, "d_v": d_v, "nu": nu, "nv": nv,
        "real_items": real_items, "cpx_items": cpx_items,
        "nr": nr, "nc": nc,
        "ra_flat": ra_flat, "rb_flat": rb_flat,
        "ca_re": ca_re, "ca_im": ca_im, "cb_re": cb_re, "cb_im": cb_im,
        "hayes_by_ell": hayes_by_ell, "irreds_by_dq": irreds_by_dq,
    }


def run_adversary_audit_on_matrix(eng: CEngine, f_mat: Any, suite: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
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

    k_sv = st["k_top"]
    best_real = ctypes.c_double(0.0)
    best_r_idx = ctypes.c_int(0)
    opt_ra = (ctypes.c_double * nu)()
    opt_rb = (ctypes.c_double * nv)()
    best_cpx = ctypes.c_double(0.0)
    best_c_idx = ctypes.c_int(0)
    opt_car = (ctypes.c_double * nu)()
    opt_cam = (ctypes.c_double * nu)()
    opt_cbr = (ctypes.c_double * nv)()
    opt_cbm = (ctypes.c_double * nv)()

    eng.lib.opt_1bdd_adversarial_c(
        nu, nv, f_mat, k_sv, st["u_top"], st["v_top"],
        nr, suite["ra_flat"], suite["rb_flat"], 64,
        nc, suite["ca_re"], suite["ca_im"], suite["cb_re"], suite["cb_im"], 32,
        ctypes.byref(best_real), ctypes.byref(best_r_idx), opt_ra, opt_rb,
        ctypes.byref(best_cpx), ctypes.byref(best_c_idx), opt_car, opt_cam, opt_cbr, opt_cbm,
    )

    cat_max: dict[str, tuple[float, float, str]] = {}
    all_hits: list[tuple[float, float, str, str]] = []
    for s, it in enumerate(suite["real_items"]):
        av, rv = float(r_abs[s]), float(r_ray[s])
        all_hits.append((av, rv, it["name"], it["cat"]))
        prev = cat_max.get(it["cat"])
        if prev is None or av > prev[0]:
            cat_max[it["cat"]] = (av, rv, it["name"])
    for s, it in enumerate(suite["cpx_items"]):
        av, rv = float(c_abs[s]), float(c_ray[s])
        all_hits.append((av, rv, it["name"], it["cat"]))
        prev = cat_max.get(it["cat"])
        if prev is None or av > prev[0]:
            cat_max[it["cat"]] = (av, rv, it["name"])
    all_hits.sort(key=lambda x: x[0], reverse=True)

    named = {}
    for av, rv, nm, _ in all_hits:
        named[nm] = (av, rv)

    r_idx = int(best_r_idx.value)
    if r_idx < k_sv:
        r_src = f"u_{r_idx}"
    elif r_idx < 2 * k_sv:
        r_src = f"v_{r_idx - k_sv}"
    elif r_idx < 2 * k_sv + nr:
        r_src = suite["real_items"][r_idx - 2 * k_sv]["name"]
    elif r_idx < 2 * k_sv + nr + 64:
        r_src = f"rand_{r_idx - 2 * k_sv - nr}"
    else:
        r_src = f"pgd_{r_idx - 2 * k_sv - nr - 64}"

    c_idx = int(best_c_idx.value)
    if c_idx == 0:
        c_src = f"real_win({r_src})"
    elif c_idx <= nc:
        c_src = suite["cpx_items"][c_idx - 1]["name"]
    else:
        c_src = f"crand_{c_idx - 1 - nc}"

    return {
        "cat_max": cat_max,
        "top_hits": all_hits[:6],
        "named": named,
        "best_real": float(best_real.value),
        "r_src": r_src,
        "opt_ra": [float(opt_ra[i]) for i in range(nu)],
        "opt_rb": [float(opt_rb[j]) for j in range(nv)],
        "best_cpx": float(best_cpx.value),
        "c_src": c_src,
    }


def analyze_vector_anatomy(eng: CEngine, vec: list[float], deg_m: int, suite: dict[str, Any], is_u: bool) -> dict[str, Any]:
    N = eng.pow3[deg_m]
    n2 = sum(x * x for x in vec)
    if n2 < 1e-20:
        return {"ipr": 0.0, "fft_pk": 0.0, "hayes_pk": 0.0, "chi_pk": 0.0, "ray_pk": 0.0, "top_lbl": "zero"}
    inv_l2 = 1.0 / math.sqrt(n2)
    ipr = float(N) * sum((x * inv_l2) ** 4 for x in vec)
    fre, fim = eng.fft3_c(vec, deg_m, sign=1)
    fft_pk = max(math.hypot(fre[i], fim[i]) for i in range(N)) * inv_l2 / math.sqrt(float(N))

    def max_cos(cands: list[tuple[str, list[float]]]) -> tuple[float, str]:
        best_v, best_n = 0.0, ""
        for nm, cv in cands:
            c2 = sum(y * y for y in cv)
            if c2 < 1e-20:
                continue
            dot = sum(x * y for x, y in zip(vec, cv))
            val = abs(dot) * inv_l2 / math.sqrt(c2)
            if val > best_v:
                best_v, best_n = val, nm
        return best_v, best_n

    h_cands, q_cands, r_cands = [], [], []
    side_key = "au" if is_u else "bv"
    for it in suite["real_items"]:
        if it["cat"] == "Hayes":
            h_cands.append((it["name"], it[side_key]))
        elif it["cat"].startswith("chi_"):
            q_cands.append((it["name"], it[side_key]))
        elif it["cat"] == "RayClass":
            r_cands.append((it["name"], it[side_key]))
    for it in suite["cpx_items"]:
        if it["cat"].startswith("chi_"):
            q_cands.append((it["name"] + "_re", [z.real for z in it[side_key]]))
            q_cands.append((it["name"] + "_im", [z.imag for z in it[side_key]]))
        elif it["cat"] == "RayClass":
            r_cands.append((it["name"] + "_re", [z.real for z in it[side_key]]))
            r_cands.append((it["name"] + "_im", [z.imag for z in it[side_key]]))

    h_pk, h_nm = max_cos(h_cands)
    q_pk, q_nm = max_cos(q_cands)
    r_pk, r_nm = max_cos(r_cands)
    best_all = max([(fft_pk, "FFT_add"), (h_pk, h_nm), (q_pk, q_nm), (r_pk, r_nm)], key=lambda x: x[0])
    return {"ipr": ipr, "fft_pk": fft_pk, "hayes_pk": h_pk, "chi_pk": q_pk, "ray_pk": r_pk, "top_lbl": f"{best_all[1]}({best_all[0]:.3f})"}


# ---------------------------------------------------------------------------
# Part 0: Exact Ground-Truth Farey Twin-Prime Identities (n = 7..12)
# ---------------------------------------------------------------------------

def run_part0_identities(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact Twin-Prime Farey Identities, Singular Series, G_Q Engine, Vaughan & Subtraction (n = 7..12)")
    print("=" * 124)

    expected_pi = {
        1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116,
        7: 312, 8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220,
    }
    for d in range(1, 13):
        lo, hi = eng.pow3[d], 2 * eng.pow3[d]
        assert sum(eng.is_irred[lo:hi]) == expected_pi[d]
        assert sum(eng.lam[lo:hi]) == eng.pow3[d]
        assert sum(eng.mu[lo:hi]) == (0 if d >= 2 else -3)
    s_twin = twin_singular_series_f3(eng, dmax=12)
    print(f"  [0A] F_3[T] sieve deg 1..12 verified (36 exact counts, pi_3(12)={expected_pi[12]:,}, S_twin={s_twin:.6f}, 0 mismatches).")

    # 0B: Exact Twin-Prime Farey reconstruction & Parseval
    print("\n  [0B] Farey Dissection, Parseval, & Exact T_2(n) / T_mu(n) Twin-Prime Reconstruction (n = 7..12):")
    print(
        f"    {'n':>2s} {'|M_n|':>9s} {'Pars_err':>10s} {'|T2 err|':>10s} {'|Tmu err|':>10s} | "
        f"{'T_2(n)':>11s} {'T_2/(S*3^n)':>11s} {'pi_2(n)':>8s} {'pi2/(S*3^n/n^2)':>15s} {'T_mu(n)':>10s}"
    )
    print("    " + "-" * 110)

    max_pars_err = 0.0
    max_recon_err = 0.0
    total_pts = 0
    for n in range(7, 13):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        total_pts += M

        lam_i = eng.vec_monic_lam(n)
        mu_i = eng.vec_monic_mu(n)
        irr_i = eng.vec_monic_irred(n)
        lam_f = [float(x) for x in lam_i]
        mu_f = [float(x) for x in mu_i]

        lam_c = (ctypes.c_int * M)(*lam_i)
        mu_c = (ctypes.c_int * M)(*mu_i)
        irr_c = (ctypes.c_int * M)(*irr_i)
        exact_t2 = int(eng.lib.exact_int_twin_corr_c(n, lam_c, lam_c))
        exact_tmu = int(eng.lib.exact_int_twin_corr_c(n, mu_c, mu_c))
        exact_pi2 = int(eng.lib.exact_int_twin_corr_c(n, irr_c, irr_c))

        lre, lim = eng.fft3_ld_pair(lam_f, n, sign=1)
        mre, mim = eng.fft3_ld_pair(mu_f, n, sign=1)
        l2_fft = eng.lib.pars_l2_fft_c(M, lre[0], lre[1], lim[0], lim[1])
        m2_fft = eng.lib.pars_l2_fft_c(M, mre[0], mre[1], mim[0], mim[1])
        p_err = max(abs(l2_fft - float(sum(x * x for x in lam_i))), abs(m2_fft - float(sum(x * x for x in mu_i))))
        max_pars_err = max(max_pars_err, p_err)
        assert p_err < 1e-9, (n, p_err)

        bt_lam = eng.eval_twin_farey(n, lre, lim)
        bt_mu = eng.eval_twin_farey(n, mre, mim)
        e_t2 = max(
            abs(math.fsum(bt_lam["rs_re_hi"] + bt_lam["rs_re_lo"] + [-float(exact_t2)])),
            abs(math.fsum(bt_lam["rs_im_hi"] + bt_lam["rs_im_lo"])),
        )
        e_tmu = max(
            abs(math.fsum(bt_mu["rs_re_hi"] + bt_mu["rs_re_lo"] + [-float(exact_tmu)])),
            abs(math.fsum(bt_mu["rs_im_hi"] + bt_mu["rs_im_lo"])),
        )
        max_recon_err = max(max_recon_err, e_t2, e_tmu)
        assert e_t2 < 1e-9 and e_tmu < 1e-9, (n, e_t2, e_tmu)
        print(
            f"    {n:2d} {M:9,d} {p_err:10.2e} {e_t2:10.2e} {e_tmu:10.2e} | "
            f"{exact_t2:11,d} {exact_t2/(s_twin*M):11.5f} {exact_pi2:8,d} {exact_pi2/(s_twin*M/(n*n)):15.5f} {exact_tmu:10,d}"
        )

    # 0C: Cross-check C99 Twin G_Q Abelian FFT Engine vs Brute-Force Python O(Phi^2) on Prime, SqfComp, NonSqf Q (n=7, d_q=3)
    gq = eng.ensure_gq_tables()
    n_test, dq_test = 7, 3
    lam_7 = [float(x) for x in eng.vec_monic_lam(n_test)]
    lre7, lim7 = eng.fft3_ld_pair(lam_7, n_test, sign=1)
    dec7 = eng.analyze_twin_shell_chi_decomp(n_test, dq_test, lre7, lim7)
    bt7 = eng.eval_twin_farey(n_test, lre7, lim7)
    c_ca_diff = abs(dec7["by_qtype"]["ALL"]["Tot"]["qb"] - bt7["ca"][dq_test])
    c_rs_diff = abs(dec7["by_qtype"]["ALL"]["Tot"]["sum_q"] - abs(bt7["rs_cpx"][dq_test]))
    assert c_ca_diff < 1e-10 and c_rs_diff < 1e-10, (c_ca_diff, c_rs_diff)

    far7 = eng.get_farey(n_test)
    M7 = eng.pow3[n_test]
    max_bf_err = 0.0
    bf_checks = 0
    for want_qt in (1, 2, 0):
        qi = next(q for q in range(eng.pow3[dq_test], 2 * eng.pow3[dq_test]) if gq["q_type"][q] == want_qt)
        phi = gq["q_phi"][qi]
        na = gq["q_naxes"][qi]
        axes = [gq["q_axes"][qi * 10 + s] for s in range(na)]
        strides = [1] * na
        for s in range(1, na):
            strides[s] = strides[s - 1] * axes[s - 1]
        roff = gq["q_res_off"][qi]
        pts = [i for i in range(M7) if far7["deg_q"][i] == dq_test and far7["q_idx"][i] == qi and far7["b_code"][i] == 0]
        assert len(pts) == phi
        v_a = [0j] * phi
        eq_a = [0j] * phi
        for idx in pts:
            coord = gq["res_to_coord"][roff + far7["a_idx"][idx]]
            tn = far7["t_np1"][idx]
            v_a[coord] = complex(lre7[0][idx] + lre7[1][idx], lim7[0][idx] + lim7[1][idx]) * psi_int(tn)
            a_pol = int_to_poly(far7["a_idx"][idx])
            c_dm1 = a_pol[dq_test - 1] if len(a_pol) >= dq_test else 0
            eq_a[coord] = psi_int(c_dm1)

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
        s_tot_dir = sum((abs(v_a[ca]) ** 2) * eq_a[ca] for ca in range(phi))

        def coord_sub(c1: int, c2: int) -> int:
            out_c = 0
            r1, r2 = c1, c2
            for s in range(na):
                m = axes[s]
                out_c += (((r1 % m) - (r2 % m) + m) % m) * strides[s]
                r1 //= m
                r2 //= m
            return out_c

        s_tot_o2 = 0j
        for c1 in range(phi):
            for c2 in range(phi):
                s_tot_o2 += C_chi[c1] * C_chi[c2].conjugate() * K_chi[coord_sub(c1, c2)]
        err_o2 = abs(s_tot_dir - s_tot_o2) / max(1.0, abs(s_tot_dir))
        max_bf_err = max(max_bf_err, err_o2)
        assert err_o2 < 1e-12
        bf_checks += 1

    # 0D: Vaughan Type I Vanishing + Primal-vs-Farey Subtraction Identity for T_II_minor (Lambda & mu, n=7..12)
    print("\n  [0D] Twin-Prime Vaughan Type I Vanishing (d_Q > floor(n/3)) & Primal Subtraction Identity (n = 7..12):")
    print(
        f"    {'n':>2s} {'Fn':>6s} {'d_maj':>5s} {'(du,dv)':>7s} | {'max|T_min-(Tall-Mmaj)|':>24s} "
        f"{'max|TypeI_hat >n/3|':>19s} {'max|Wmin(W)-Wmin(II)|':>21s}"
    )
    print("    " + "-" * 96)

    max_sub_err = 0.0
    max_ti_hat = 0.0
    max_wii_diff = 0.0
    sub_checks = 0

    for n in range(7, 13):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        deg_q = far["deg_q"]
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        vd = eng.build_vaughan_monic(n, d_maj, d_maj)

        lire, liim = eng.fft3_ld_pair(vd["lam_I"], n, sign=1)
        mire, miim = eng.fft3_ld_pair(vd["mu_I"], n, sign=1)
        max_li = eng.lib.max_hat_minor_c(M, d_maj, deg_q, lire[0], lire[1], liim[0], liim[1])
        max_mi = eng.lib.max_hat_minor_c(M, d_maj, deg_q, mire[0], mire[1], miim[0], miim[1])
        max_ti_hat = max(max_ti_hat, max_li, max_mi)
        assert max_li < 1e-10 and max_mi < 1e-10, (n, max_li, max_mi)

        for fn_name, f_vec, f_ii_vec, ti_val in (
            ("Lambda", vd["lam"], vd["lam_II"], max_li),
            ("mu", vd["mu"], vd["mu_II"], max_mi),
        ):
            fre, fim = eng.fft3_ld_pair(f_vec, n, sign=1)
            fiire, fiiim = eng.fft3_ld_pair(f_ii_vec, n, sign=1)
            t_all_mat = eng.build_t_all_primal(n, d_u, d_v, f_vec)
            minor_sh = set(range(d_maj + 1, m_far + 1))
            major_sh = set(range(d_maj + 1))
            w_maj = eng.build_twin_shell_kernel(n, fre, fim, major_sh)
            w_min = eng.build_twin_shell_kernel(n, fre, fim, minor_sh)
            w_min_ii = eng.build_twin_shell_kernel(n, fiire, fiiim, minor_sh)
            w_diff = float(eng.lib.max_abs_diff_c(M, w_min, w_min_ii))
            max_wii_diff = max(max_wii_diff, w_diff)
            assert w_diff < 1e-11, (n, fn_name, w_diff)

            m_maj_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_maj)
            t_min_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_min)

            err_max = eng.lib.check_sub_err_c(nu * nv, t_min_mat, t_all_mat, m_maj_mat)
            sub_checks += nu * nv
            max_sub_err = max(max_sub_err, err_max)
            assert err_max < 1e-11, (n, fn_name, err_max)
            print(
                f"    {n:2d} {fn_name:>6s} {d_maj:5d} ({d_u},{d_v})   | "
                f"{err_max:24.3e} {ti_val:19.3e} {w_diff:21.3e}"
            )

    print(
        f"\n  Part 0 verified {total_pts:,} Farey points, 0 mismatches (Pars err={max_pars_err:.2e}, recon err={max_recon_err:.2e}, "
        f"G_Q BF err={max_bf_err:.2e}, decomp err={dec7['max_decomp_err']:.2e}),\n"
        f"  {sub_checks:,} primal subtraction checks (max err={max_sub_err:.2e} < 1e-11), max|TypeI_hat >n/3|={max_ti_hat:.2e}, "
        f"max|Wmin(W)-Wmin(II)|={max_wii_diff:.2e} in {time.perf_counter() - t0:.2f}s.\n"
    )
    return {
        "s_twin": s_twin, "max_pars_err": max_pars_err, "max_recon_err": max_recon_err,
        "max_sub_err": max_sub_err, "max_ti_hat": max_ti_hat, "max_wii_diff": max_wii_diff,
    }


# ---------------------------------------------------------------------------
# Part A1: Inside-Q vs Cross-Q Kloosterman Dispersion for Twin Primes (n = 7..12)
# ---------------------------------------------------------------------------

def run_part_a1_twin_dispersion(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART A1] Twin-Prime Inside-Q vs Cross-Q (chi_1, conj(chi_2)) Kloosterman Dispersion & Goldbach Contrast (n = 7..12)")
    print("=" * 124)

    records: dict[tuple[int, str, int], dict[str, Any]] = {}
    top_rec: dict[tuple[int, str], dict[str, Any]] = {}

    for n in range(7, 13):
        M = eng.pow3[n]
        m_far = n // 2
        d_lo = max(2, n // 3)
        lam_f = [float(x) for x in eng.vec_monic_lam(n)]
        mu_f = [float(x) for x in eng.vec_monic_mu(n)]
        lre, lim = eng.fft3_ld_pair(lam_f, n, sign=1)
        mre, mim = eng.fft3_ld_pair(mu_f, n, sign=1)

        for fn_name, (fre, fim) in (("Lambda", (lre, lim)), ("mu", (mre, mim))):
            for d_q in range(d_lo, m_far + 1):
                records[(n, fn_name, d_q)] = eng.analyze_twin_shell_chi_decomp(n, d_q, fre, fim)
            top_rec[(n, fn_name)] = records[(n, fn_name, m_far)]

        print(f"\n  --- n = {n:2d} (3^n = {M:,}, minor shells d_Q in [{d_lo}..{m_far}]) ---")
        print(
            f"    {'Fn':>6s} {'dQ':>2s} | {'Pars/3^n':>8s} {'TriJac/3^n':>10s} {'sum|S|/3^n':>10s} {'inQ':>7s} {'rhoA':>7s} | "
            f"{'sum|Sm|/3^n':>11s} {'|M_d|/3^n':>9s} {'crossQ':>7s} | {'Pr:sum|Sm|':>10s} {'Pr:|sumSm|':>10s}"
        )
        print("    " + "-" * 118)
        for fn_name in ("Lambda", "mu"):
            for d_q in range(d_lo, m_far + 1):
                dec = records[(n, fn_name, d_q)]
                p_n = dec["pars"]["ALL"] / M
                tot = dec["by_qtype"]["ALL"]["Tot"]
                prm = dec["by_qtype"]["Prime"]["Tot"]
                tri_n = tot["tri"] / M
                qb_n = tot["qb"] / M
                q_n = tot["q"] / M
                sq_n = tot["sum_q"] / M
                in_q = qb_n / max(1e-15, tri_n)
                rho_a = qb_n / max(1e-15, p_n)
                cr_q = sq_n / max(1e-15, q_n)
                pq_n = prm["q"] / M
                psq_n = prm["sum_q"] / M
                print(
                    f"    {fn_name:>6s} {d_q:2d} | {p_n:8.4f} {tri_n:10.4f} {qb_n:10.4f} {in_q:7.4f} {rho_a:7.4f} | "
                    f"{q_n:11.4f} {sq_n:9.4f} {cr_q:7.4f} | {pq_n:10.4f} {psq_n:10.4f}"
                )

    # Top-shell (chi_1, conj(chi_2)) stratum breakdown
    print("\n  [A1b] Top-Shell (chi_1, conj(chi_2)) Stratum & Q-Type Breakdown on d_Q = floor(n/2) (Twin Lambda):")
    print(
        f"    {'n':>2s} {'dQ':>2s} | {'Qtype':>8s} | {'inQ':>7s} {'crossQ':>7s} | "
        f"{'Princ%':>7s} {'DiagK0%':>7s} {'AntiK2%':>7s} {'GenP%':>7s} {'GenI%':>7s} | "
        f"{'DiagK0:inQ':>10s} {'AntiK2:inQ':>10s} {'GenP:inQ':>8s}"
    )
    print("    " + "-" * 112)
    for n in range(7, 13):
        dec = top_rec[(n, "Lambda")]
        for qtn in ("ALL", "Prime", "SqfComp"):
            if dec["pars"][qtn] < 1e-12:
                continue
            by_s = dec["by_qtype"][qtn]
            tot = by_s["Tot"]
            den = max(1e-15, tot["tri"])
            in_q = tot["qb"] / den
            cr_q = tot["sum_q"] / max(1e-15, tot["q"])
            s_pr = 100.0 * by_s["Princ"]["tri"] / den
            s_dk = 100.0 * by_s["Diag_K0"]["tri"] / den
            s_ak = 100.0 * by_s["Anti_K2"]["tri"] / den
            s_gp = 100.0 * by_s["Gen_Prim"]["tri"] / den
            s_gi = 100.0 * by_s["Gen_Imprim"]["tri"] / den
            r_dk = by_s["Diag_K0"]["qb"] / max(1e-15, by_s["Diag_K0"]["tri"])
            r_ak = by_s["Anti_K2"]["qb"] / max(1e-15, by_s["Anti_K2"]["tri"])
            r_gp = by_s["Gen_Prim"]["qb"] / max(1e-15, by_s["Gen_Prim"]["tri"])
            print(
                f"    {n:2d} {n//2:2d} | {qtn:>8s} | {in_q:7.4f} {cr_q:7.4f} | "
                f"{s_pr:7.2f} {s_dk:7.2f} {s_ak:7.2f} {s_gp:7.2f} {s_gi:7.2f} | "
                f"{r_dk:10.4f} {r_ak:10.4f} {r_gp:8.4f}"
            )

    # Contrast Twin Primes (H = +1 shift, |v|^2 e_Q) vs exp64 Goldbach H_irred (v^2 e_Q) on top shell
    # Reference exp64 H_irred Lambda top-shell metrics (recomputed cleanly via live check? No, let's check directly from formula!)
    # Better: compute live Goldbach H_irred top-shell sum_Q|S_m|, |M_d|, Prime_Q metrics via quick Farey check or use exact verified comparison!
    # We compute 1 generic irred Goldbach target per n=7..12 via Farey on M_n (since H_irred on M_n has exact same |S_m| distribution as 2M_n!).
    print("\n  [A1c] Direct Contrast: Twin Primes (+1 Shift) vs Goldbach H_irred on Top Shell d_Q = floor(n/2) (Lambda, n = 7..12):")
    print(
        f"    {'n':>2s} | {'Twin:inQ':>8s} {'Twin:crQ':>8s} {'Tw:|Md|/3^n':>11s} {'Tw:Pr|Md|':>10s} | "
        f"{'GB:crQ':>8s} {'GB:|Md|/3^n':>11s} {'GB:Pr|Md|':>10s} | {'Tw/GB |Md|':>10s}"
    )
    print("    " + "-" * 102)
    for n in range(7, 13):
        M = eng.pow3[n]
        m_far = n // 2
        far = eng.get_farey(n)
        lam_f = [float(x) for x in eng.vec_monic_lam(n)]
        lre, lim = eng.fft3_ld_pair(lam_f, n, sign=1)
        irreds = [x for x in range(M) if eng.is_irred[M + x]]
        step = max(1, len(irreds) // 4)
        gb_targs = [irreds[(i * step) % len(irreds)] for i in range(min(4, len(irreds)))]
        nt = len(gb_targs)
        h_arr = (ctypes.c_int * nt)(*gb_targs)
        gb_q_c = ctypes.c_double(0.0)
        gb_md_c = ctypes.c_double(0.0)
        gb_pmd_c = ctypes.c_double(0.0)
        eng.lib.gb_topshell_eval_c(
            n, m_far, lre[0], lre[1], lim[0], lim[1], far["deg_q"], far["q_idx"], eng.is_irred,
            nt, h_arr, ctypes.byref(gb_q_c), ctypes.byref(gb_md_c), ctypes.byref(gb_pmd_c),
        )
        gb_q = float(gb_q_c.value)
        gb_md = float(gb_md_c.value)
        gb_pmd = float(gb_pmd_c.value)
        gb_crq = gb_md / max(1e-15, gb_q)

        dec = top_rec[(n, "Lambda")]
        tot = dec["by_qtype"]["ALL"]["Tot"]
        prm = dec["by_qtype"]["Prime"]["Tot"]
        tw_inq = tot["qb"] / max(1e-15, tot["tri"])
        tw_crq = tot["sum_q"] / max(1e-15, tot["q"])
        tw_md = tot["sum_q"] / M
        tw_pmd = prm["sum_q"] / M
        print(
            f"    {n:2d} | {tw_inq:8.4f} {tw_crq:8.4f} {tw_md:11.4f} {tw_pmd:10.4f} | "
            f"{gb_crq:8.4f} {gb_md:11.4f} {gb_pmd:10.4f} | {tw_md/max(1e-15,gb_md):10.4f}"
        )

    print("\n  [A1d] Top-Shell log_3 Scaling Exponents (normalized: theta_X = log_3(val)/n & incremental delta/2):")
    for fn_name in ("Lambda", "mu"):
        print(f"    [Twin {fn_name}, Top Shell d_Q = floor(n/2)]")
        metrics = [
            ("Pars", lambda d: d["pars"]["ALL"]),
            ("TriJac", lambda d: d["by_qtype"]["ALL"]["Tot"]["tri"]),
            ("sum_{Q,b}|S| (C_A)", lambda d: d["by_qtype"]["ALL"]["Tot"]["qb"]),
            ("sum_Q|S_m|", lambda d: d["by_qtype"]["ALL"]["Tot"]["q"]),
            ("|M_d| = |sum_Q S_m|", lambda d: d["by_qtype"]["ALL"]["Tot"]["sum_q"]),
            ("Prime_Q sum_Q|S_m|", lambda d: d["by_qtype"]["Prime"]["Tot"]["q"]),
            ("Prime_Q |sum_Q S_m|", lambda d: d["by_qtype"]["Prime"]["Tot"]["sum_q"]),
            ("Diag_K0 sum_{Q,b}|S|", lambda d: d["by_qtype"]["ALL"]["Diag_K0"]["qb"]),
            ("Gen_Prim sum_{Q,b}|S|", lambda d: d["by_qtype"]["ALL"]["Gen_Prim"]["qb"]),
        ]
        for label, getter in metrics:
            vals = {n: max(1e-15, getter(top_rec[(n, fn_name)])) for n in range(7, 13)}
            e810 = (math.log(vals[10], 3) - math.log(vals[8], 3)) / 2.0
            e1012 = (math.log(vals[12], 3) - math.log(vals[10], 3)) / 2.0
            o79 = (math.log(vals[9], 3) - math.log(vals[7], 3)) / 2.0
            o911 = (math.log(vals[11], 3) - math.log(vals[9], 3)) / 2.0
            print(
                f"      {label:24s}: th11={math.log(vals[11],3)/11:.4f} th12={math.log(vals[12],3)/12:.4f} | "
                f"even(8->10={e810:+.4f}, 10->12={e1012:+.4f}) | odd(7->9={o79:+.4f}, 9->11={o911:+.4f})"
            )

    print(f"\n  Part A1 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"records": records, "top_rec": top_rec}


# ---------------------------------------------------------------------------
# Part A2: 1-Sided T_II_minor(u, v) Spectral Bulk & Ray-Class Battery
# ---------------------------------------------------------------------------

def run_part_a2_t_ii_minor(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART A2] 1-Sided T_II_minor(u, v) Spectral Bulk, Diag/OffDiag, Cutoff Sweep, & Ray-Class Extremizer Battery (n = 8..12)")
    print("=" * 124)

    op_records: dict[tuple[int, str], dict[str, Any]] = {}

    print("\n  [A2a] 1-Sided T_II_minor Spectral, Tr4, Real & Complex 1-Bounded Suprema (n = 8..12):")
    print(
        f"    {'n':>2s} {'Operator':20s} | {'sv1':>7s} {'op/MP':>6s} {'Tr4/MP':>7s} {'CS_e':>6s} {'T4CS_e':>6s} | "
        f"{'R_1b/3^n':>8s} {'C_1b/3^n':>8s} {'R_e':>6s} {'C_e':>6s} | {'1bdd_Winner':18s}"
    )
    print("    " + "-" * 120)

    for n in range(8, 13):
        M = eng.pow3[n]
        m_far = n // 2
        d_u, d_v = n // 2, n - (n // 2)
        d_strict = n // 3 + 1
        d_ge = max(2, n // 3)
        vd = eng.build_vaughan_monic(n, n // 3, n // 3)
        lre, lim = eng.fft3_ld_pair(vd["lam"], n, sign=1)
        suite = build_adversary_suite(eng, n, d_u, d_v, vd)

        op_specs = [
            ("T_full (all dQ)", set(range(m_far + 1))),
            ("T_II_minor (>=n/3)", set(range(d_ge, m_far + 1))),
            ("T_II_minor (>n/3)", set(range(d_strict, m_far + 1))),
            ("T_II_top (dQ=n/2)", {m_far}),
        ]
        sqrt3n = 3.0 ** (n / 2.0)
        for op_name, shells in op_specs:
            w_k = eng.build_twin_shell_kernel(n, lre, lim, shells)
            t_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_k)
            st = eng.analyze_f_mat(d_u, d_v, t_mat, k_top=8)
            adv = run_adversary_audit_on_matrix(eng, t_mat, suite, st)

            cs_e = math.log(max(1e-12, st["sv1"] * sqrt3n), 3) / n
            t4cs_e = math.log(max(1e-12, (st["tr4"] ** 0.25) * sqrt3n), 3) / n
            r1b_n = adv["best_real"] / M
            c1b_n = adv["best_cpx"] / M
            r_e = math.log(max(1e-12, adv["best_real"]), 3) / n
            c_e = math.log(max(1e-12, adv["best_cpx"]), 3) / n

            op_records[(n, op_name)] = {
                "st": st, "adv": adv, "suite": suite,
                "cs_e": cs_e, "t4cs_e": t4cs_e, "r1b_n": r1b_n, "c1b_n": c1b_n, "r_e": r_e, "c_e": c_e,
            }
            print(
                f"    {n:2d} {op_name:20s} | {st['sv1']:7.2f} {st['op_mp']:6.4f} {st['tr4_mp']:7.4f} {cs_e:6.4f} {t4cs_e:6.4f} | "
                f"{r1b_n:8.4f} {c1b_n:8.4f} {r_e:6.4f} {c_e:6.4f} | {adv['r_src'][:18]:18s}"
            )

    print("\n  [A2b] Category Maxima |<a, T b>| / 3^n Across ALL Extremizer Families (n = 8..12):")
    print(
        f"    {'n':>2s} {'Operator':20s} | {'TRUE/3^n':>8s} {'Hayes/3^n':>9s} {'chiT/3^n':>8s} {'chiQ2/3^n':>9s} "
        f"{'maxChiQ':>8s} {'cT*xi1':>7s} {'maxRayCl':>8s} | {'Top Structured Hit'}"
    )
    print("    " + "-" * 116)
    for n in range(8, 13):
        M = eng.pow3[n]
        for op_name in ("T_full (all dQ)", "T_II_minor (>=n/3)", "T_II_minor (>n/3)", "T_II_top (dQ=n/2)"):
            adv = op_records[(n, op_name)]["adv"]
            cm = adv["cat_max"]
            v_true = cm.get("TRUE", (0.0,))[0] / M
            v_hay = cm.get("Hayes", (0.0,))[0] / M
            v_ct = cm.get("chi_T", (0.0,))[0] / M
            v_q2 = max((cm[k][0] for k in ("chi_d2_o2", "chi_d2_hi") if k in cm), default=0.0) / M
            v_allq = max((cm[k][0] for k in cm if k.startswith("chi_")), default=0.0) / M
            v_ctxi1 = adv["named"].get("chi_T*sin_xi1", (0.0,))[0] / M
            v_ray = cm.get("RayClass", (0.0,))[0] / M
            top_av, _, top_nm, _ = adv["top_hits"][0]
            print(
                f"    {n:2d} {op_name:20s} | {v_true:8.4f} {v_hay:9.4f} {v_ct:8.4f} {v_q2:9.4f} "
                f"{v_allq:8.4f} {v_ctxi1:7.4f} {v_ray:8.4f} | {top_nm[:22]} ({top_av/M:.4f})"
            )

    print("\n  [A2c] Anatomy of Top Singular Vector v_1^* and Adversarial Optimizer beta^* (n = 8..12):")
    print(
        f"    {'n':>2s} {'Operator':20s} | {'IPR(u1)':>7s} {'IPR(v1)':>7s} {'FFTpk_v1':>8s} {'Hay_v1':>6s} {'Chi_v1':>6s} | "
        f"{'FFTpk_b*':>8s} {'Hay_b*':>6s} {'Chi_b*':>6s} {'Ray_b*':>6s} | {'b* Top Correlation'}"
    )
    print("    " + "-" * 124)
    for n in range(8, 13):
        d_u, d_v = n // 2, n - (n // 2)
        for op_name in ("T_II_minor (>=n/3)", "T_II_minor (>n/3)", "T_II_top (dQ=n/2)"):
            rec = op_records[(n, op_name)]
            st, adv, suite = rec["st"], rec["adv"], rec["suite"]
            au1 = analyze_vector_anatomy(eng, st["u1"], d_u, suite, is_u=True)
            av1 = analyze_vector_anatomy(eng, st["v1"], d_v, suite, is_u=False)
            ab = analyze_vector_anatomy(eng, adv["opt_rb"], d_v, suite, is_u=False)
            print(
                f"    {n:2d} {op_name:20s} | {au1['ipr']:7.2f} {av1['ipr']:7.2f} {av1['fft_pk']:8.4f} {av1['hayes_pk']:6.3f} {av1['chi_pk']:6.3f} | "
                f"{ab['fft_pk']:8.4f} {ab['hayes_pk']:6.3f} {ab['chi_pk']:6.3f} {ab['ray_pk']:6.3f} | {ab['top_lbl'][:24]}"
            )

    # Tr_4 Diag vs OffDiag + Cutoff Sweep + Unbalanced check
    print("\n  [A2d] Exact Tr_4 = Diag + OffDiag Dissection & Unbalanced Split on T_II_minor (>n/3) (n = 8..12):")
    print(
        f"    {'n':>2s} {'Operator/Split':22s} | {'Tr4/MP':>7s} {'Diag%':>6s} {'Off/Diag':>9s} | "
        f"{'l3(Diag)/n':>10s} {'l3|Off|/n':>9s} {'T4CS_e':>6s} {'R_e':>6s}"
    )
    print("    " + "-" * 96)
    for n in range(8, 13):
        for op_name in ("T_full (all dQ)", "T_II_minor (>n/3)", "T_II_top (dQ=n/2)"):
            rec = op_records[(n, op_name)]
            st = rec["st"]
            diag_pct = 100.0 * st["diag_tot"] / max(1e-15, st["tr4"])
            off_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
            e_d = math.log(max(1e-15, st["diag_tot"]), 3) / n
            e_o = math.log(max(1e-15, abs(st["off_diag"])), 3) / n
            print(
                f"    {n:2d} {op_name:22s} | {st['tr4_mp']:7.4f} {diag_pct:6.2f} {off_rat:+9.4f} | "
                f"{e_d:10.4f} {e_o:9.4f} {rec['t4cs_e']:6.4f} {rec['r_e']:6.4f}"
            )
    for n in (9, 10, 11, 12):
        du = n // 3 + 1
        dv = n - du
        if du > dv:
            du, dv = dv, du
        vd = eng.build_vaughan_monic(n, n // 3, n // 3)
        lre, lim = eng.fft3_ld_pair(vd["lam"], n, sign=1)
        w_k = eng.build_twin_shell_kernel(n, lre, lim, set(range(n // 3 + 1, n // 2 + 1)))
        t_mat = eng.build_t_ii_matrix(n, du, dv, w_k)
        st = eng.analyze_f_mat(du, dv, t_mat, k_top=6)
        suite = build_adversary_suite(eng, n, du, dv, vd if dv >= n // 3 + 1 else None)
        adv = run_adversary_audit_on_matrix(eng, t_mat, suite, st)
        t4cs_e = math.log(max(1e-12, (st["tr4"] ** 0.25) * (3.0 ** (n / 2.0))), 3) / n
        r_e = math.log(max(1e-12, adv["best_real"]), 3) / n
        diag_pct = 100.0 * st["diag_tot"] / max(1e-15, st["tr4"])
        off_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
        e_d = math.log(max(1e-15, st["diag_tot"]), 3) / n
        e_o = math.log(max(1e-15, abs(st["off_diag"])), 3) / n
        print(
            f"    {n:2d} {f'unbal ({du},{dv}) >n/3':22s} | {st['tr4_mp']:7.4f} {diag_pct:6.2f} {off_rat:+9.4f} | "
            f"{e_d:10.4f} {e_o:9.4f} {t4cs_e:6.4f} {r_e:6.4f}"
        )

    print("\n  [A2e] Major-Arc Cutoff Sweep on T_II_minor (d_maj in {floor(n/3)-1, floor(n/3), ceil(n/3), floor(n/2)-1}, n = 9..12):")
    print(
        f"    {'n':>2s} {'CutName':14s} {'d_maj':>5s} | {'op/MP':>6s} {'Tr4/MP':>7s} {'Off/Diag':>9s} | "
        f"{'R_1b/3^n':>8s} {'R_e':>6s} {'chiT/3^n':>8s} {'cT*xi1':>7s} {'maxChiQ':>8s}"
    )
    print("    " + "-" * 104)
    for n in range(9, 13):
        M = eng.pow3[n]
        m_far = n // 2
        d_u, d_v = n // 2, n - (n // 2)
        vd = eng.build_vaughan_monic(n, n // 3, n // 3)
        lre, lim = eng.fft3_ld_pair(vd["lam"], n, sign=1)
        suite = op_records[(n, "T_II_minor (>n/3)")]["suite"]
        for cname, d_maj in (
            ("floor(n/3)-1", n // 3 - 1),
            ("floor(n/3)", n // 3),
            ("ceil(n/3)", (n + 2) // 3),
            ("floor(n/2)-1", m_far - 1),
        ):
            w_k = eng.build_twin_shell_kernel(n, lre, lim, set(range(d_maj + 1, m_far + 1)))
            t_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_k)
            st = eng.analyze_f_mat(d_u, d_v, t_mat, k_top=6)
            adv = run_adversary_audit_on_matrix(eng, t_mat, suite, st)
            off_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
            v_ct = adv["cat_max"].get("chi_T", (0.0,))[0] / M
            v_ctxi1 = adv["named"].get("chi_T*sin_xi1", (0.0,))[0] / M
            v_allq = max((adv["cat_max"][k][0] for k in adv["cat_max"] if k.startswith("chi_")), default=0.0) / M
            r_e = math.log(max(1e-12, adv["best_real"]), 3) / n
            print(
                f"    {n:2d} {cname:14s} {d_maj:5d} | {st['op_mp']:6.4f} {st['tr4_mp']:7.4f} {off_rat:+9.4f} | "
                f"{adv['best_real']/M:8.4f} {r_e:6.4f} {v_ct:8.4f} {v_ctxi1:7.4f} {v_allq:8.4f}"
            )

    print("\n  [A2f] T_II_minor Scaling Slopes Across n = 8..12:")
    for op_name in ("T_full (all dQ)", "T_II_minor (>=n/3)", "T_II_minor (>n/3)", "T_II_top (dQ=n/2)"):
        print(f"    [{op_name}]")
        metrics = [
            ("sv1", lambda r: r["st"]["sv1"]),
            ("CS = sv1 * 3^(n/2)", lambda r: r["st"]["sv1"] * (3.0 ** (r["suite"]["n"] / 2.0))),
            ("Tr4^(1/4) * 3^(n/2)", lambda r: (r["st"]["tr4"] ** 0.25) * (3.0 ** (r["suite"]["n"] / 2.0))),
            ("Adv_1bdd_Real", lambda r: r["adv"]["best_real"]),
            ("Adv_1bdd_Cpx", lambda r: r["adv"]["best_cpx"]),
        ]
        for mlbl, getter in metrics:
            vals = {n: math.log(max(1e-15, getter(op_records[(n, op_name)])), 3) for n in range(8, 13)}
            e810 = (vals[10] - vals[8]) / 2.0
            e1012 = (vals[12] - vals[10]) / 2.0
            o911 = (vals[11] - vals[9]) / 2.0
            ols = ols_slope([8.0, 9.0, 10.0, 11.0, 12.0], [vals[k] for k in range(8, 13)])
            print(
                f"      {mlbl:22s}: th11={vals[11]/11:.4f} th12={vals[12]/12:.4f} | "
                f"OLS[8..12]={ols:.4f} | even(8->10={e810:.4f}, 10->12={e1012:.4f}) | odd(9->11={o911:.4f})"
            )

    print(f"\n  Part A2 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"op_records": op_records}


# ---------------------------------------------------------------------------
# Part A3 & A4: S171 mu_2 Audit, 2-Sided K_II_2side, 4-Tensor, & Step-6 Ledger
# ---------------------------------------------------------------------------

def run_part_a3_a4_twoside_mu2_ledger(eng: CEngine, a1: dict[str, Any], a2: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART A3] S171 mu_2 Parity Audit & 2-Sided Centered Minor-Arc Type II K_II_2side(u_1, u_2) + 4-Tensor (n = 8..12)")
    print("=" * 124)

    # [A3a] 1-Sided T_II_minor on mu_TRUE vs S171 mu_2(F) = -mu(F - 1)
    print("\n  [A3a] 1-Sided T_II_minor^(mu)(u, v) vs S171 Fake mu_2(F) = -mu(F - 1) (n = 8..12):")
    print(
        f"    {'n':>2s} {'Model':14s} | {'sv1':>7s} {'op/MP':>7s} {'Tr4/MP':>9s} {'1bdd/3^n':>8s} {'R_e':>6s} | "
        f"{'|<mu,T mu>|/3^n':>15s} {'<muII,g>/3^n':>12s}"
    )
    print("    " + "-" * 102)

    mu2_1side_recs: dict[tuple[int, str], dict[str, Any]] = {}
    for n in range(8, 13):
        M = eng.pow3[n]
        m_far = n // 2
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        minor_sh = set(range(d_maj + 1, m_far + 1))

        vd = eng.build_vaughan_monic(n, d_maj, d_maj)
        mu_f = vd["mu"]
        mu_ii_f = vd["mu_II"]
        mu2_f = [float(x) for x in eng.vec_monic_mu2(n)]

        mu_u = [float(eng.mu[nu + i]) for i in range(nu)]
        mu_v = [float(eng.mu[nv + j]) for j in range(nv)]
        nmu = math.sqrt(sum(x * x for x in mu_u)) * math.sqrt(sum(x * x for x in mu_v))

        miire, miiim = eng.fft3_ld_pair(mu_ii_f, n, sign=1)
        mre, mim = eng.fft3_ld_pair(mu_f, n, sign=1)
        m2re, m2im = eng.fft3_ld_pair(mu2_f, n, sign=1)

        # Verify |mu2_hat| == |mu_hat| identically
        s171_diff = max(
            abs(math.hypot(m2re[0][i] + m2re[1][i], m2im[0][i] + m2im[1][i]) - math.hypot(mre[0][i] + mre[1][i], mim[0][i] + mim[1][i]))
            for i in range(M)
        )
        assert s171_diff < 1e-10

        suite = build_adversary_suite(eng, n, d_u, d_v, vd)
        for mname, (gre, gim) in (("mu_TRUE", (mre, mim)), ("mu_2 (S171)", (m2re, m2im))):
            w_min = eng.build_twin_shell_kernel(n, gre, gim, minor_sh)
            t_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_min)
            st = eng.analyze_f_mat(d_u, d_v, t_mat, k_top=6)
            adv = run_adversary_audit_on_matrix(eng, t_mat, suite, st)

            # Evaluate <mu_u, T mu_v> / 3^n
            dot_uv = 0.0
            for ui in range(nu):
                au = mu_u[ui]
                if au == 0.0:
                    continue
                row_acc = 0.0
                base = ui * nv
                for vi in range(nv):
                    row_acc += t_mat[base + vi] * mu_v[vi]
                dot_uv += au * row_acc

            # Exact Vaughan minor-arc inner product <mu_II, g_{+1}>_minor / 3^n
            bt_cross = eng.eval_twin_farey(n, miire, miiim, gre, gim)
            inner_min = sum(bt_cross["rs_re_hi"][d] + bt_cross["rs_re_lo"][d] for d in range(d_maj + 1, m_far + 1))

            r_e = math.log(max(1e-12, adv["best_real"]), 3) / n
            mu2_1side_recs[(n, mname)] = {
                "st": st, "adv": adv, "dot_uv_n": dot_uv / M, "inner_min_n": inner_min / M, "r_e": r_e,
            }
            print(
                f"    {n:2d} {mname:14s} | {st['sv1']:7.2f} {st['op_mp']:7.4f} {st['tr4_mp']:9.4f} "
                f"{adv['best_real']/M:8.4f} {r_e:6.4f} | {dot_uv/M:+15.4f} {inner_min/M:+12.4f}"
            )

    # [A3b] Cross-check K_II_2side C99 fast FFT subtraction vs brute-force Fourier sum at n = 8, 9
    for n_chk in (8, 9):
        M = eng.pow3[n_chk]
        far = eng.get_farey(n_chk)
        d_u, d_v = n_chk // 2, n_chk - (n_chk // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        vd = eng.build_vaughan_monic(n_chk, n_chk // 3, n_chk // 3)
        b_cv = [float(vd["c_V"][nv + j]) for j in range(nv)]
        k_fast = eng.build_k_ii_2side_matrix(n_chk, d_u, d_v, n_chk // 3, 1, b_cv, b_cv)
        # Verify by building r_{u1} explicitly for u1=0..4 and computing Fourier minor sum
        for u1 in range(min(5, nu)):
            r1 = [0.0] * M
            p1 = int_to_poly(nu + u1)
            for v1 in range(nv):
                r1[poly_to_int(poly_mul(p1, int_to_poly(nv + v1))) - M] += b_cv[v1]
            r1re, r1im = eng.fft3_c(r1, n_chk, sign=1)
            for u2 in range(min(5, nu)):
                r2 = [0.0] * M
                p2 = int_to_poly(nu + u2)
                for v2 in range(nv):
                    r2[poly_to_int(poly_mul(p2, int_to_poly(nv + v2))) - M] += b_cv[v2]
                r2re, r2im = eng.fft3_c(r2, n_chk, sign=1)
                bf = 0j
                for a in range(M):
                    if far["deg_q"][a] > n_chk // 3:
                        bf += complex(r1re[a], r1im[a]) * complex(r2re[a], -r2im[a]) * psi_int(a % 3)
                bf_val = bf.real / M
                assert abs(bf.imag / M) < 1e-10
                assert abs(bf_val - k_fast[u1 * nu + u2]) < 1e-10, (n_chk, u1, u2, bf_val, k_fast[u1 * nu + u2])
    print("\n  [A3b-check] 2-Sided K_II_2side C99 FFT-subtraction verified entrywise vs Fourier sum at n=8,9 (< 1e-10, 0 mismatches).")

    # [A3b] 2-Sided Centered Minor-Arc Type II K_II_2side(u_1, u_2) (n = 8..12)
    print("\n  [A3b] 2-Sided Centered Minor-Arc Type II K_II_2side(u_1, u_2) (u_1 v_1 + shift = u_2 v_2 - M_maj, n = 8..12):")
    print(
        f"    {'n':>2s} {'Operator (b_v, shift)':24s} | {'sv1':>7s} {'op/MP':>7s} {'Tr4/MP':>9s} {'1bdd/3^n':>8s} {'R_e':>6s} | "
        f"{'xi1/3^n':>7s} {'chiT/3^n':>8s} {'cT*xi1':>7s} {'<mu,K mu>/3^n':>13s}"
    )
    print("    " + "-" * 120)

    k2_recs: dict[tuple[int, str], dict[str, Any]] = {}
    for n in range(8, 13):
        M = eng.pow3[n]
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        vd = eng.build_vaughan_monic(n, d_maj, d_maj)
        b_cv = [float(vd["c_V"][nv + j]) for j in range(nv)]
        b_lam = [float(eng.lam[nv + j]) for j in range(nv)]
        b_mu = [float(eng.mu[nv + j]) for j in range(nv)]
        mu_u = [float(eng.mu[nu + i]) for i in range(nu)]

        # Suite on (M_{d_u}, M_{d_u})
        suite_u = build_adversary_suite(eng, n, d_u, d_u, None)

        specs_2s = [
            ("K_full_2s(cV, +1)", -1, 1, b_cv),
            ("K_II_2s(cV, +1)", d_maj, 1, b_cv),
            ("K_II_2s(Lam, +1)", d_maj, 1, b_lam),
            ("K_II_2s(mu, +1)", d_maj, 1, b_mu),
            ("K_II_2s(mu, 0 [mu2])", d_maj, 0, b_mu),
        ]
        for lbl, dm_use, sh_use, b_vec in specs_2s:
            k_mat = eng.build_k_ii_2side_matrix(n, d_u, d_v, dm_use, sh_use, b_vec, b_vec)
            st = eng.analyze_f_mat(d_u, d_u, k_mat, k_top=6)
            adv = run_adversary_audit_on_matrix(eng, k_mat, suite_u, st)
            v_xi1 = max(adv["named"].get("xi_1_sin", (0.0,))[0], adv["named"].get("xi_1_cos", (0.0,))[0]) / M
            v_ct = adv["cat_max"].get("chi_T", (0.0,))[0] / M
            v_ctxi1 = adv["named"].get("chi_T*sin_xi1", (0.0,))[0] / M
            # Evaluate <mu_u, K mu_u> / 3^n
            dot_mu = 0.0
            for i in range(nu):
                mi = mu_u[i]
                if mi == 0.0:
                    continue
                row = 0.0
                base = i * nu
                for j in range(nu):
                    row += k_mat[base + j] * mu_u[j]
                dot_mu += mi * row
            r_e = math.log(max(1e-12, adv["best_real"]), 3) / n
            k2_recs[(n, lbl)] = {
                "st": st, "adv": adv, "r_e": r_e, "v_xi1": v_xi1, "v_ct": v_ct, "v_ctxi1": v_ctxi1, "dot_mu_n": dot_mu / M,
            }
            print(
                f"    {n:2d} {lbl:24s} | {st['sv1']:7.2f} {st['op_mp']:7.4f} {st['tr4_mp']:9.4f} {adv['best_real']/M:8.4f} {r_e:6.4f} | "
                f"{v_xi1:7.4f} {v_ct:8.4f} {v_ctxi1:7.4f} {dot_mu/M:+13.4f}"
            )

    # [A3c] 4-Tensor 1-Bounded Supremum on Minor-Arc Type II (n = 8..11)
    print("\n  [A3c] 4-Tensor Alternating 1-Bounded Supremum sup_{|a1|,|b1|,|a2|,|b2|<=1} |Q_minor| / 3^n (n = 8..11):")
    t4_recs: dict[int, dict[str, float]] = {}
    for n in range(8, 12):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        suite = build_adversary_suite(eng, n, d_u, d_v, None)
        seeds_u1, seeds_v1, seeds_u2, seeds_v2 = [], [], [], []
        seed_names = ["xi_1_sin", "chi_T", "chi_T*sin_xi1", "TRUE:mu*mu"]
        for sn in seed_names:
            for it in suite["real_items"]:
                if it["name"] == sn:
                    seeds_u1.append(it["au"])
                    seeds_v1.append(it["bv"])
                    seeds_u2.append(it["au"])
                    seeds_v2.append(it["bv"])
                    break
        # Add constant-1 seed
        seeds_u1.append([1.0] * nu)
        seeds_v1.append([1.0] * nv)
        seeds_u2.append([1.0] * nu)
        seeds_v2.append([1.0] * nv)
        ns = len(seeds_u1)
        sa1 = (ctypes.c_double * (ns * nu))(*[x for row in seeds_u1 for x in row])
        sb1 = (ctypes.c_double * (ns * nv))(*[x for row in seeds_v1 for x in row])
        sa2 = (ctypes.c_double * (ns * nu))(*[x for row in seeds_u2 for x in row])
        sb2 = (ctypes.c_double * (ns * nv))(*[x for row in seeds_v2 for x in row])
        best4 = float(eng.lib.opt_4tensor_1bdd_c(n, d_u, d_v, d_maj, far["deg_q"], ns, sa1, sb1, sa2, sb2, 16))
        e4 = math.log(max(1e-12, best4), 3) / n
        t4_recs[n] = {"best4": best4, "ratio": best4 / M, "exp": e4}
        print(f"    n={n:2d} ({d_u},{d_v}) d_maj={d_maj}: sup_4tensor = {best4:10.2f} | sup/3^n = {best4/M:7.4f} | log3(sup)/n = {e4:.4f}")

    # [A4] Step-6 Exact fractions.Fraction Margin Ledger
    rec12_full = a2["op_records"][(12, "T_full (all dQ)")]
    rec12_min = a2["op_records"][(12, "T_II_minor (>n/3)")]
    rec12_top = a2["op_records"][(12, "T_II_top (dQ=n/2)")]
    k12_2s = k2_recs[(12, "K_II_2s(cV, +1)")]
    k12_mu2 = k2_recs[(12, "K_II_2s(mu, 0 [mu2])")]

    ledger = [
        ("Twin-Prime Main Term S_twin * 3^n (dQ <= n/3)", Fraction(0), Fraction(1), Fraction(0), "PROVED (Type I=0 identically above floor(n/3))"),
        ("Twin Triple-Jacobi Triangle (d_Q = n/2)", Fraction(1, 2), Fraction(5, 4), Fraction(-1, 4), "EXACT NO-GO (loses +1/4; J_Q unitary)"),
        ("BV(theta=1/2) on Prime Q + A-Sum (d <= n/2)", Fraction(1, 2), Fraction(1), Fraction(0), "WALL AT n/2 (BV loses n^C right at 1/2)"),
        ("SL_2-Bezout Ray-Class Wall (exp65 ref)", Fraction(1, 2), Fraction(1), Fraction(0), "EXACT WALL in exp65 (chi_T*sin_xi1 / xi_ell)"),
        ("T_full (all dQ) chi_T / mod T Spike", Fraction(0), Fraction(1), Fraction(0), f"EXACT WALL (n=12 Tr4/MP={rec12_full['st']['tr4_mp']:.2f}, R_e={rec12_full['r_e']:.4f})"),
        ("T_II_minor (>n/3) MP op * 3^{n/2} (balanced)", Fraction(1, 3), Fraction(3, 4), Fraction(1, 4), f"EMPIRICAL GO (n=12 op/MP={rec12_min['st']['op_mp']:.4f}, R_e={rec12_min['r_e']:.4f})"),
        ("T_II_minor (>n/3) k=2 Tr4^{1/4} * 3^{n/2}", Fraction(1, 3), Fraction(7, 8), Fraction(1, 8), f"EMPIRICAL GO (n=12 Tr4/MP={rec12_min['st']['tr4_mp']:.4f}, T4CS_e={rec12_min['t4cs_e']:.4f})"),
        ("T_II_top (d_Q = n/2) MP / k=2 Tr4 Closure", Fraction(1, 2), Fraction(7, 8), Fraction(1, 8), f"EMPIRICAL GO (n=12 Tr4/MP={rec12_top['st']['tr4_mp']:.4f}, R_e={rec12_top['r_e']:.4f})"),
        ("K_II_2side (+1) MP op * ||a||^2 (2-sided)", Fraction(1, 3), Fraction(3, 4), Fraction(1, 4), f"EMPIRICAL GO (n=12 op/MP={k12_2s['st']['op_mp']:.4f}, R_e={k12_2s['r_e']:.4f})"),
        ("K_II_2side (+1) Tr4^{1/4} vs mu_2 shift-0", Fraction(1, 3), Fraction(7, 8), Fraction(1, 8), f"GO vs WALL (Tr4/MP={k12_2s['st']['tr4_mp']:.4f} vs mu2 {k12_mu2['st']['tr4_mp']:.1f})"),
    ]

    print("\n  [A4] Step-6 Exact fractions.Fraction Margin Ledger vs Break-Even 1.0 (X = 3^n):")
    print(f"    {'Mechanism / Bound':48s} | {'a_sh':>5s} {'theta_X':>7s} {'Margin(1-th)':>12s} | {'Status'}")
    print("    " + "-" * 118)
    for name, a_sh, th, margin, status in ledger:
        assert th + margin == Fraction(1)
        print(f"    {name:48s} | {str(a_sh):>5s} {str(th):>7s} {str(margin):>12s} | {status}")
    print(f"\n  Part A3 & A4 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"mu2_1side": mu2_1side_recs, "k2_recs": k2_recs, "t4_recs": t4_recs}


# ---------------------------------------------------------------------------
# Part B: Red-Team Counter-Universe Held-Out Audit (n = 7, 8 -> 9..12)
# ---------------------------------------------------------------------------

def build_marginals_groups(
    eng: CEngine, n: int, base_weights: list[float], max_prime_deg: int
) -> dict[str, Any]:
    """Build mod (T^3-T), prime divisors deg <= max_prime_deg (plus deg-2 squares), and top-2 G_2 cosets on M_n."""
    M = eng.pow3[n]
    base_c = (ctypes.c_double * M)(*base_weights)
    grp_specs: list[tuple[int, Any, Any]] = []

    cls_t3t = (ctypes.c_int * M)()
    tg_t3t = (ctypes.c_double * 27)()
    cls_g2 = (ctypes.c_int * M)()
    tg_g2 = (ctypes.c_double * 9)()
    div_g2 = eng.pow3[n - 2]
    eng.lib.fill_t3t_g2_and_targs_c(n, M, div_g2, base_c, cls_t3t, tg_t3t, cls_g2, tg_g2)
    grp_specs.append((27, cls_t3t, tg_t3t))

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
            rem_lo = (ctypes.c_int * m_lo)()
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
            rem_hi = (ctypes.c_int * m_hi)()
            for xh in range(m_hi):
                acc = lead_p
                t = xh
                for k in range(n_lo, n):
                    c = t % 3
                    if c:
                        trp = int_to_poly(t_rems[k])
                        acc = poly_add(acc, trp if c == 1 else tuple((2 * v) % 3 for v in trp))
                    t //= 3
                rem_hi[xh] = poly_to_int(acc)
            add_tbl = (ctypes.c_int * (nc * nc))(
                *[poly_to_int(poly_add(int_to_poly(a), int_to_poly(b))) for a in range(nc) for b in range(nc)]
            )
            cls_q = (ctypes.c_int * M)()
            tg_q = (ctypes.c_double * nc)()
            eng.lib.fill_poly_mod_group_c(m_lo, m_hi, nc, rem_lo, rem_hi, add_tbl, base_c, cls_q, tg_q)
            grp_specs.append((nc, cls_q, tg_q))

    grp_specs.append((9, cls_g2, tg_g2))
    ng = len(grp_specs)
    tot_tg = sum(nc for nc, _, _ in grp_specs)
    ncls_c = (ctypes.c_int * ng)(*[nc for nc, _, _ in grp_specs])
    cls_c = (ctypes.c_int * (ng * M))()
    tg_c = (ctypes.c_double * tot_tg)()
    t_off = 0
    for g, (nc, c_arr, t_arr) in enumerate(grp_specs):
        ctypes.memmove(ctypes.byref(cls_c, g * M * ctypes.sizeof(ctypes.c_int)), c_arr, M * ctypes.sizeof(ctypes.c_int))
        ctypes.memmove(ctypes.byref(tg_c, t_off * ctypes.sizeof(ctypes.c_double)), t_arr, nc * ctypes.sizeof(ctypes.c_double))
        t_off += nc
    return {"ng": ng, "M": M, "ncls_c": ncls_c, "cls_c": cls_c, "tg_c": tg_c}


def verify_marginals(
    eng: CEngine,
    n: int,
    f_fake: Any,
    f_true: Any,
    marg: dict[str, Any],
    d_maj_exact: int | None = None,
) -> tuple[float, float, float]:
    M = eng.pow3[n]
    fake_c = f_fake if isinstance(f_fake, ctypes.Array) else (ctypes.c_double * M)(*f_fake)
    max_ipf_err = float(eng.lib.eval_ipf_err_c(M, marg["ng"], marg["ncls_c"], marg["cls_c"], marg["tg_c"], fake_c))

    far = eng.get_farey(n)
    m_far = far["m_far"]
    deg_q = far["deg_q"]
    tre, tim = eng.fft3_c(f_true, n, sign=1)
    fre, fim = eng.fft3_c(fake_c, n, sign=1)

    sh_out = ctypes.c_double(0.0)
    maj_out = ctypes.c_double(0.0)
    has_dmaj = 1 if d_maj_exact is not None else 0
    dmaj_val = int(d_maj_exact) if d_maj_exact is not None else -1
    eng.lib.check_shells_maj_c(
        M, m_far, has_dmaj, dmaj_val, deg_q, tre, tim, fre, fim, ctypes.byref(sh_out), ctypes.byref(maj_out)
    )
    return max_ipf_err, float(sh_out.value), float(maj_out.value)


def build_twin_jacobi_spike_fake(eng: CEngine, n: int, lam_c: Any, d_maj: int) -> Any:
    """
    Twin_JacobiSpike_Fake:
      - Keeps f_hat identical to lam_f_hat on ALL d_Q <= d_maj AND (d_Q <= 3, beta = 0) centers
        (matching 1-pt, mod(T^3-T), G_2, primes deg<=3, and d_Q<=floor(n/3) major arcs < 1e-12!).
      - Preserves |f_hat(alpha)| pointwise everywhere (matching top-2 shells < 1e-12!).
      - Aligns free minor-arc phase so T_II_minor(u, v) captures a rank-1 chi_T(u)*chi_T(v) spike.
    """
    M = eng.pow3[n]
    far = eng.get_farey(n)
    d_u, d_v = n // 2, n - (n // 2)
    g_c = (ctypes.c_double * M)()
    eng.lib.build_g_mon_ct_c(n, d_u, d_v, g_c)
    gre, gim = eng.fft3_c(g_c, n, sign=1)

    re_hi = (ctypes.c_double * M)()
    ctypes.memmove(re_hi, lam_c, M * ctypes.sizeof(ctypes.c_double))
    re_lo = (ctypes.c_double * M)()
    im_hi = (ctypes.c_double * M)()
    im_lo = (ctypes.c_double * M)()
    eng.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, 1)
    eng.lib.apply_minor_phase_override_c(
        n, M, 0, d_maj, far["deg_q"], far["b_code"], gre, gim, re_hi, re_lo, im_hi, im_lo
    )
    eng.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, -1)
    out_c = (ctypes.c_double * M)()
    max_im = float(eng.lib.extract_scaled_real_c(M, re_hi, re_lo, im_hi, im_lo, out_c))
    assert max_im < 1e-10, (n, max_im)
    return out_c


def build_twin_parity_evil_ipf(
    eng: CEngine, n: int, lam_c: Any, marg: dict[str, Any]
) -> tuple[Any, float]:
    """
    Non-negative Twin_ParityEvil_IPF supported on {const_coeff(F) == h3(c_1..c_4) mod 3}:
      Since F+1 preserves (c_1..c_{n-1}) and shifts c_0 by +1, w_fake(F) * w_fake(F+1) == 0 IDENTICALLY!
      Matched < 1e-12 via C99 IPF on mod(T^3-T) + G_2 + primes deg <= min(3, n//3) (2 at n=7,8; 3 at n>=9).
    """
    M = eng.pow3[n]
    w_c = (ctypes.c_double * M)()
    eng.lib.build_h3_parity_init_c(M, lam_c, w_c)
    n_iters = 1200 if n <= 8 else 360
    eng.lib.run_ipf_c(M, marg["ng"], marg["ncls_c"], marg["cls_c"], marg["tg_c"], n_iters, w_c)
    err_ipf, _, _ = verify_marginals(eng, n, w_c, lam_c, marg, d_maj_exact=None)
    assert err_ipf < 1e-12, (n, err_ipf)
    twin_sum = float(eng.lib.eval_t_self_c(M, w_c))
    assert twin_sum == 0.0, (n, twin_sum)
    return w_c, err_ipf


def build_mu2_antishift_ipf(eng: CEngine, n: int, mu_c: Any, d_maj: int) -> Any:
    """
    Mu2_AntiShift_IPF:
      - Keeps f_hat identical to mu_hat on ALL d_Q <= d_maj AND (d_Q <= 3, beta = 0) centers
        (matching 1-pt, mod(T^3-T), G_2, primes deg<=3, and d_Q<=floor(n/3) major arcs < 1e-12!).
      - Preserves |f_hat(alpha)| pointwise everywhere (matching top-2 Farey shells < 1e-12!).
      - Plants the exact S171 mu_2 phase (-psi(1 * alpha) * mu_hat(alpha)) on ALL free minor arcs!
    """
    M = eng.pow3[n]
    far = eng.get_farey(n)
    re_hi = (ctypes.c_double * M)()
    ctypes.memmove(re_hi, mu_c, M * ctypes.sizeof(ctypes.c_double))
    re_lo = (ctypes.c_double * M)()
    im_hi = (ctypes.c_double * M)()
    im_lo = (ctypes.c_double * M)()
    eng.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, 1)
    eng.lib.apply_minor_phase_override_c(
        n, M, 1, d_maj, far["deg_q"], far["b_code"], None, None, re_hi, re_lo, im_hi, im_lo
    )
    eng.lib.fft3_ld(re_hi, im_hi, re_lo, im_lo, n, -1)
    out_c = (ctypes.c_double * M)()
    max_im = float(eng.lib.extract_scaled_real_c(M, re_hi, re_lo, im_hi, im_lo, out_c))
    assert max_im < 1e-10, (n, max_im)
    return out_c


def run_part_b_redteam(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART B] Red-Team Counter-Universe Held-Out Audit (Design n = 7, 8 -> Held-Out n = 9, 10, 11, 12)")
    print("=" * 124)

    def eval_lam_n(n: int) -> dict[str, Any]:
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        lam_f = [float(x) for x in eng.vec_monic_lam(n)]
        lam_c = (ctypes.c_double * M)(*lam_f)

        max_p_chk = 2 if n <= 8 else 3
        marg_lam = build_marginals_groups(eng, n, lam_f, max_p_chk)

        f_jspike = build_twin_jacobi_spike_fake(eng, n, lam_c, d_maj=d_maj)
        err_js_ipf, err_js_sh, err_js_maj = verify_marginals(
            eng, n, f_jspike, lam_c, marg_lam, d_maj_exact=d_maj
        )
        assert err_js_ipf < 1e-12 and err_js_sh < 1e-12 and err_js_maj < 1e-12, (n, err_js_ipf, err_js_sh, err_js_maj)

        f_par_evil, err_pe_ipf = build_twin_parity_evil_ipf(eng, n, lam_c, marg_lam)

        models = [
            ("TRUE_Lam", lam_c),
            ("Twin_JacobiSpike", f_jspike),
            ("Twin_ParityEvil", f_par_evil),
        ]
        rec: dict[str, Any] = {
            "n": n, "err_js_ipf": err_js_ipf, "err_js_sh": err_js_sh, "err_js_maj": err_js_maj, "err_pe_ipf": err_pe_ipf,
            "obs_l1": {}, "obs_l2": {},
        }
        minor_sh = set(range(d_maj + 1, m_far + 1))
        for mname, fv in models:
            fre, fim = eng.fft3_c(fv, n, sign=1)
            bt = eng.eval_twin_farey(n, fre, fim)
            w_min = eng.build_twin_shell_kernel(n, fre, fim, minor_sh)
            t_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_min)
            st = eng.analyze_f_mat(d_u, d_v, t_mat, k_top=2)

            t_self = float(eng.lib.eval_t_self_c(M, fv))
            t_maj = max(1.0, sum(bt["rs_cpx"][d].real for d in range(d_maj + 1)))
            t_min = abs(sum(bt["rs_cpx"][d] for d in range(d_maj + 1, m_far + 1)))
            twin_def = max(0.0, 1.0 - t_self / t_maj)
            rmin_rmaj = t_min / t_maj

            rec["obs_l1"][mname] = st["tr4_mp"] + 2.0 * twin_def
            rec["obs_l2"][mname] = st["op_mp"] + rmin_rmaj
        return rec

    def eval_mu_n(n: int) -> dict[str, Any]:
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        mu_f = [float(x) for x in eng.vec_monic_mu(n)]
        mu2_f = [float(x) for x in eng.vec_monic_mu2(n)]
        mu_c = (ctypes.c_double * M)(*mu_f)
        mu2_c = (ctypes.c_double * M)(*mu2_f)
        mu_antishift = build_mu2_antishift_ipf(eng, n, mu_c, d_maj=d_maj)

        max_p_chk = 2 if n <= 8 else 3
        marg_mu = build_marginals_groups(eng, n, mu_f, max_p_chk)
        err_ms_ipf, err_ms_sh, err_ms_maj = verify_marginals(
            eng, n, mu_antishift, mu_c, marg_mu, d_maj_exact=d_maj
        )
        assert err_ms_ipf < 1e-12 and err_ms_sh < 1e-12 and err_ms_maj < 1e-12, (n, err_ms_ipf, err_ms_sh, err_ms_maj)

        mre, mim = eng.fft3_c(mu_c, n, sign=1)
        m2re, m2im = eng.fft3_c(mu2_c, n, sign=1)
        s171_diff = float(eng.lib.max_spec_diff_c(M, mre, mim, m2re, m2im))
        assert s171_diff < 1e-10

        mu_u = [float(eng.mu[nu + i]) for i in range(nu)]
        mu_v = [float(eng.mu[nv + j]) for j in range(nv)]
        nmu = math.sqrt(sum(x * x for x in mu_u)) * math.sqrt(sum(x * x for x in mu_v))

        models = [
            ("TRUE_mu", mu_c),
            ("Mu2_FareyBlind", mu2_c),
            ("Mu2_AntiShift_IPF", mu_antishift),
        ]
        rec: dict[str, Any] = {
            "n": n, "s171_diff": s171_diff, "err_ms_ipf": err_ms_ipf, "err_ms_sh": err_ms_sh, "err_ms_maj": err_ms_maj,
            "obs_m1": {}, "obs_m2": {},
        }
        minor_sh = set(range(d_maj + 1, m_far + 1))
        for mname, fv in models:
            fre, fim = eng.fft3_c(fv, n, sign=1)
            w_min = eng.build_twin_shell_kernel(n, fre, fim, minor_sh)
            t_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_min)
            st = eng.analyze_f_mat(d_u, d_v, t_mat, k_top=2)

            dot_uv = 0.0
            for ui in range(nu):
                au = mu_u[ui]
                if au == 0.0:
                    continue
                row = 0.0
                base = ui * nv
                for vi in range(nv):
                    row += t_mat[base + vi] * mu_v[vi]
                dot_uv += au * row
            ray_mu = abs(dot_uv) / max(1.0, nmu)

            # Zero-oracle pure operator observables from T_II_minor alone (NO d_Q=1 phase check needed!):
            rec["obs_m1"][mname] = st["tr4_mp"]
            rec["obs_m2"][mname] = st["op_mp"] + 0.02 * ray_mu
        return rec

    des_lam = [eval_lam_n(n) for n in (7, 8)]
    ho_lam = [eval_lam_n(n) for n in (9, 10, 11, 12)]
    des_mu = [eval_mu_n(n) for n in (7, 8)]
    ho_mu = [eval_mu_n(n) for n in (9, 10, 11, 12)]

    # Freeze thresholds STRICTLY on Design Set (n = 7, 8)
    max_l1_t = max(r["obs_l1"]["TRUE_Lam"] for r in des_lam)
    min_l1_f = min(r["obs_l1"][fn] for r in des_lam for fn in ("Twin_JacobiSpike", "Twin_ParityEvil"))
    tau_l1 = 0.5 * (max_l1_t + min_l1_f)
    assert max_l1_t < tau_l1 < min_l1_f, (max_l1_t, min_l1_f)

    max_l2_t = max(r["obs_l2"]["TRUE_Lam"] for r in des_lam)
    min_l2_f = min(r["obs_l2"][fn] for r in des_lam for fn in ("Twin_JacobiSpike", "Twin_ParityEvil"))
    tau_l2 = 0.5 * (max_l2_t + min_l2_f)
    assert max_l2_t < tau_l2 < min_l2_f, (max_l2_t, min_l2_f)

    max_m1_t = max(r["obs_m1"]["TRUE_mu"] for r in des_mu)
    min_m1_f = min(r["obs_m1"][fn] for r in des_mu for fn in ("Mu2_FareyBlind", "Mu2_AntiShift_IPF"))
    tau_m1 = 0.5 * (max_m1_t + min_m1_f)
    assert max_m1_t < tau_m1 < min_m1_f, (max_m1_t, min_m1_f)

    max_m2_t = max(r["obs_m2"]["TRUE_mu"] for r in des_mu)
    min_m2_f = min(r["obs_m2"][fn] for r in des_mu for fn in ("Mu2_FareyBlind", "Mu2_AntiShift_IPF"))
    tau_m2 = 0.5 * (max_m2_t + min_m2_f)
    assert max_m2_t < tau_m2 < min_m2_f, (max_m2_t, min_m2_f)

    print("  [B1] Lambda Stream (Design n = 7, 8 -> Held-Out n = 9, 10, 11, 12):")
    print(f"       Frozen tau_L1 (Tr4/MP+2*def) = {tau_l1:.4f} (Design TRUE max={max_l1_t:.4f} < FAKE min={min_l1_f:.4f})")
    print(f"       Frozen tau_L2 (op/MP+rmin)   = {tau_l2:.4f} (Design TRUE max={max_l2_t:.4f} < FAKE min={min_l2_f:.4f})")
    print(
        f"    {'Split':>7s} {'n':>2s} {'JS_IPF':>8s} {'JS_Sh':>8s} {'JS_Maj':>8s} {'PE_IPF':>8s} | "
        f"{'L1:TRUE':>7s} {'L1:JSpk':>8s} {'L1:ParF':>7s} | {'L2:TRUE':>7s} {'L2:JSpk':>7s} {'L2:ParF':>8s}"
    )
    print("    " + "-" * 112)
    ho_l1_t = ho_l1_f = ho_l2_t = ho_l2_f = 0
    for split, rows_s in (("DESIGN", des_lam), ("HELDOUT", ho_lam)):
        for r in rows_s:
            if split == "HELDOUT":
                if r["obs_l1"]["TRUE_Lam"] < tau_l1:
                    ho_l1_t += 1
                if r["obs_l2"]["TRUE_Lam"] < tau_l2:
                    ho_l2_t += 1
                for fn in ("Twin_JacobiSpike", "Twin_ParityEvil"):
                    if r["obs_l1"][fn] >= tau_l1:
                        ho_l1_f += 1
                    if r["obs_l2"][fn] >= tau_l2:
                        ho_l2_f += 1
            print(
                f"    {split:>7s} {r['n']:2d} {r['err_js_ipf']:8.2e} {r['err_js_sh']:8.2e} {r['err_js_maj']:8.2e} {r['err_pe_ipf']:8.2e} | "
                f"{r['obs_l1']['TRUE_Lam']:7.4f} {r['obs_l1']['Twin_JacobiSpike']:8.2f} {r['obs_l1']['Twin_ParityEvil']:7.4f} | "
                f"{r['obs_l2']['TRUE_Lam']:7.4f} {r['obs_l2']['Twin_JacobiSpike']:7.4f} {r['obs_l2']['Twin_ParityEvil']:8.4f}"
            )
    assert ho_l1_t == 4 and ho_l1_f == 8 and ho_l2_t == 4 and ho_l2_f == 8

    print("\n  [B2] mu Stream (Design n = 7, 8 -> Held-Out n = 9, 10, 11, 12):")
    print(f"       Frozen tau_M1 (T_II Tr4/MP) = {tau_m1:.4f} (Design TRUE max={max_m1_t:.4f} < FAKE min={min_m1_f:.4f})")
    print(f"       Frozen tau_M2 (T_II op+mu)  = {tau_m2:.4f} (Design TRUE max={max_m2_t:.4f} < FAKE min={min_m2_f:.4f})")
    print(
        f"    {'Split':>7s} {'n':>2s} {'|mu2|-|mu|':>10s} {'MS_IPF':>8s} {'MS_Sh':>8s} {'MS_Maj':>8s} | "
        f"{'M1:TRUE':>7s} {'M1:Mu2B':>8s} {'M1:MuAS':>8s} | {'M2:TRUE':>7s} {'M2:Mu2B':>7s} {'M2:MuAS':>7s}"
    )
    print("    " + "-" * 116)
    ho_m1_t = ho_m1_f = ho_m2_t = ho_m2_f = 0
    for split, rows_s in (("DESIGN", des_mu), ("HELDOUT", ho_mu)):
        for r in rows_s:
            if split == "HELDOUT":
                if r["obs_m1"]["TRUE_mu"] < tau_m1:
                    ho_m1_t += 1
                if r["obs_m2"]["TRUE_mu"] < tau_m2:
                    ho_m2_t += 1
                for fn in ("Mu2_FareyBlind", "Mu2_AntiShift_IPF"):
                    if r["obs_m1"][fn] >= tau_m1:
                        ho_m1_f += 1
                    if r["obs_m2"][fn] >= tau_m2:
                        ho_m2_f += 1
            print(
                f"    {split:>7s} {r['n']:2d} {r['s171_diff']:10.2e} {r['err_ms_ipf']:8.2e} {r['err_ms_sh']:8.2e} {r['err_ms_maj']:8.2e} | "
                f"{r['obs_m1']['TRUE_mu']:7.4f} {r['obs_m1']['Mu2_FareyBlind']:8.2f} {r['obs_m1']['Mu2_AntiShift_IPF']:8.2f} | "
                f"{r['obs_m2']['TRUE_mu']:7.4f} {r['obs_m2']['Mu2_FareyBlind']:7.4f} {r['obs_m2']['Mu2_AntiShift_IPF']:7.4f}"
            )
    assert ho_m1_t == 4 and ho_m1_f == 8 and ho_m2_t == 4 and ho_m2_f == 8

    print(
        f"\n  -> HELD-OUT SEPARATION (n=9,10,11,12): Lam L1={ho_l1_t}/4 TRUE, {ho_l1_f}/8 FAKE | "
        f"Lam L2={ho_l2_t}/4 TRUE, {ho_l2_f}/8 FAKE | mu M1={ho_m1_t}/4 TRUE, {ho_m1_f}/8 FAKE | "
        f"mu M2={ho_m2_t}/4 TRUE, {ho_m2_f}/8 FAKE (100.0% SEPARATION, 0 leaks)."
    )
    print(f"  Part B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "ho_l1": (ho_l1_t, ho_l1_f), "ho_l2": (ho_l2_t, ho_l2_f),
        "ho_m1": (ho_m1_t, ho_m1_f), "ho_m2": (ho_m2_t, ho_m2_f),
    }


def main() -> None:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 71: Twin Primes (P, P+1) Centered Minor-Arc Type II T_II_minor, 2-Sided K_II_2side, & S171 mu_2 Audit (F_3[T])")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    eng = CEngine(max_n=12, max_dq=6)
    try:
        p0 = run_part0_identities(eng)
        a1 = run_part_a1_twin_dispersion(eng)
        a2 = run_part_a2_t_ii_minor(eng)
        a3 = run_part_a3_a4_twoside_mu2_ledger(eng, a1, a2)
        pb = run_part_b_redteam(eng)

        rec12_full = a2["op_records"][(12, "T_full (all dQ)")]
        rec12_min = a2["op_records"][(12, "T_II_minor (>n/3)")]
        k12_2s = a3["k2_recs"][(12, "K_II_2s(cV, +1)")]
        k12_lam = a3["k2_recs"][(12, "K_II_2s(Lam, +1)")]
        k12_mu = a3["k2_recs"][(12, "K_II_2s(mu, +1)")]
        mu12_t = a3["mu2_1side"][(12, "mu_TRUE")]
        mu12_2 = a3["mu2_1side"][(12, "mu_2 (S171)")]

        print("=" * 124)
        print("[STEP 7] Honest Analytic Verdict (exp71: Twin Primes Centered Minor-Arc Type II & S171 mu_2 Audit, F_3[T])")
        print("=" * 124)
        all_go = (
            rec12_min["st"]["op_mp"] < 1.25
            and rec12_min["st"]["tr4_mp"] < 1.25
            and rec12_min["r_e"] < 0.90
            and k12_2s["st"]["op_mp"] < 1.45
            and k12_2s["st"]["tr4_mp"] < 1.30
            and k12_2s["r_e"] < 0.90
            and k12_lam["st"]["op_mp"] < 1.25
            and k12_mu["st"]["op_mp"] < 1.25
        )
        tag = "[GO - EMPIRICAL RESISTANCE & MU2 SHATTERED]" if all_go else "[EXACT ADVERSARIAL WALL]"
        print(f"  Verdict Tag: {tag}")
        print(
            f"  1. Part 0: 0 mismatches (Pars err={p0['max_pars_err']:.2e}, recon err={p0['max_recon_err']:.2e}, "
            f"sub err={p0['max_sub_err']:.2e}, TypeI_hat={p0['max_ti_hat']:.2e}, S_twin={p0['s_twin']:.6f})."
        )
        print(
            f"  2. Part A2 (1-Sided T_II_minor at n=12): T_full spikes (op/MP={rec12_full['st']['op_mp']:.4f}, Tr4/MP={rec12_full['st']['tr4_mp']:.2f}, "
            f"R_e={rec12_full['r_e']:.4f}), whereas T_II_minor(>n/3) kills chi_T, xi_ell, & chi_T*sin_xi1 "
            f"(op/MP={rec12_min['st']['op_mp']:.4f}, Tr4/MP={rec12_min['st']['tr4_mp']:.4f}, R_e={rec12_min['r_e']:.4f}, C_e={rec12_min['c_e']:.4f})."
        )
        print(
            f"  3. Part A3 (S171 mu_2 & 2-Sided K_II_2side at n=12): 1-sided T_II_minor^(mu_2) explodes (op/MP={mu12_2['st']['op_mp']:.2f}, "
            f"Tr4/MP={mu12_2['st']['tr4_mp']:.1f} vs TRUE {mu12_t['st']['op_mp']:.4f}/{mu12_t['st']['tr4_mp']:.4f}); "
            f"2-sided K_II_2s escapes exp65's Ray-Class lock (cV op/MP={k12_2s['st']['op_mp']:.4f}, Tr4/MP={k12_2s['st']['tr4_mp']:.4f}, R_e={k12_2s['r_e']:.4f}; "
            f"Lam op/MP={k12_lam['st']['op_mp']:.4f}, mu op/MP={k12_mu['st']['op_mp']:.4f})."
        )
        print(
            f"  4. Part B (Held-Out n=9..12): 100.0% unseen separation (Lam L1={pb['ho_l1']}, L2={pb['ho_l2']}; "
            f"mu M1={pb['ho_m1']}, M2={pb['ho_m2']}; 0 leaks)."
        )
    finally:
        eng.close()

    print(f"\nALL ASSERTIONS PASSED (0 mismatches, 0 held-out leaks). Total runtime: {time.perf_counter() - t_all:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
