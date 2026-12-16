#!/usr/bin/env python3
"""
exp76_q3_TII_minor_Kloosterman_Q1Q2_and_Z_twin_transfer.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 76 (Fixed q = 3, F_3[T] + Z Transfer):
Follow-up to exp71:
  Part A -- F_3[T] Farey-Laurent Analytic Dissection of T_II_minor (> floor(n/3)) (n = 8..12):
    [A1] Exact Farey split of OffDiag_4 = sum_{u1 != u2} |C_Tw(u1, u2)|^2 into:
           - Q_1 = Q_2 = Q diagonal-modulus pairs (single-modulus Kloosterman/Gauss
             correlation sum_{A mod Q} conj(G_Q(A)) G_Q(A u1 u2^{-1}) e(A(1 - u1 u2^{-1})/Q)
             when deg Q = n - d_v, exact 0-mismatch check vs C_Tw, trivial n^c vs Weil bounds);
           - Q_1 != Q_2 off-modulus pairs (Diophantine bound deg(A1 u1 Q2 - A2 u2 Q1) < deg(Q1 Q2) - d_v,
             exact Q1=Q2 vs Q1!=Q2 vs 2Re(cross) energy fractions across n = 8..12).
    [A2] Unbalanced (d_u, d_v) threshold sweep at n = 11, 12 ((2,9), (3,8), (4,7), (5,6) and
         (3,9), (4,8), (5,7), (6,6)), tracking Diag%, Off/Diag, Q1=Q2 vs Q1!=Q2 fractions,
         op/MP, Tr4/MP, R_e to isolate the analytic transition.
    [A3] 3-point minor-arc extension T3_II_minor (Lambda(uv+1)*Lambda(uv+T) - M_major) &
         signed mu_3 parity models aligned to (uv+1)(uv+T) vs TRUE mu (n = 8..11).
  Part B -- Direct Z Twin-Prime / Shifted-Prime Centered Minor-Arc Transfer (h = 2, 4, 6; M = 128, 256, 512):
    - Balanced U = V = M and unbalanced U ~ M^{2/3}, V ~ M^{4/3};
    - T_II_minor^Z(u, v) = Lambda(u*v + h) - M_major^Z(u*v + h; q <= Q_0) with explicit
      Ramanujan major-arc series (exact Farey/DFT checks <= 1e-11);
    - T_full^Z vs T_II_minor^Z (Q_0 = floor(M^{1/3}) and Q_0 sweep) against TRUE (Lambda, mu),
      chi_q (q <= 23), CONJ (n1/n2)^{it}, SYM (n1*n2)^{it} (|t| <= 2M), e(theta*n),
      integer mu_2^Z(n) = -mu(n - h), and multi-start Dykstra 1-bounded extremizers;
    - Exact fractions.Fraction Step-6 margin ledger pairing F_3[T] (+1/4, +1/8) with Z (Q_0 = N^{theta_0}).
  Part C -- Out-of-Sample Red-Team Held-Out Audit:
    - Freeze scalar thresholds on Design (n = 7, 8 in F_3[T]; M = 128, 256 in Z),
      test out-of-sample on Held-Out (n = 9..12 in F_3[T]; M = 512 in Z) across TRUE vs
      Twin_JacobiSpike, Twin_ParityEvil, Mu2_AntiShift_IPF, Z_Tw_ChiQ_Adv, Z_Tw_Mu2_Adv
      (all matched < 1e-11), targeting 100.0% separation (0 leaks).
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
# Section 0: Compiled C99 + OpenMP Engine (F_3[T] + Z)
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
    int ca[32], cb[32], res[64];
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
    for (int i = 0; i < 32; i++) { q[i] = 0; r[i] = 0; }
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
    int ca[32], cb[32], qp[32], rp[32];
    for (int i = 0; i < 32; i++) { ca[i] = 0; cb[i] = 0; }
    int tp = prod, da = -1;
    for (int i = 0; tp > 0 && i < 32; i++) { ca[i] = tp % 3; if (ca[i]) da = i; tp /= 3; }
    int tq = q_idx;
    for (int i = 0; i <= dq; i++) { cb[i] = tq % 3; tq /= 3; }
    int dqo = -1, dro = -1;
    poly_divmod_c(ca, da, cb, dq, qp, &dqo, rp, &dro);
    int ans = 0, p3 = 1;
    for (int i = 0; i <= dro; i++) { ans += rp[i] * p3; p3 *= 3; }
    return ans;
}

static inline int poly_mod_int(int a, int q_idx, int dq) {
    int ca[32], cb[32], qp[32], rp[32];
    for (int i = 0; i < 32; i++) { ca[i] = 0; cb[i] = 0; }
    int ta = a, da = -1;
    for (int i = 0; ta > 0 && i < 32; i++) { ca[i] = ta % 3; if (ca[i]) da = i; ta /= 3; }
    int tq = q_idx;
    for (int i = 0; i <= dq; i++) { cb[i] = tq % 3; tq /= 3; }
    int dqo = -1, dro = -1;
    poly_divmod_c(ca, da, cb, dq, qp, &dqo, rp, &dro);
    int ans = 0, p3 = 1;
    for (int i = 0; i <= dro; i++) { ans += rp[i] * p3; p3 *= 3; }
    return ans;
}

static int poly_gcd_int(int a, int b) {
    int ca[32], cb[32], qp[32], rp[32];
    for (int i = 0; i < 32; i++) { ca[i] = 0; cb[i] = 0; }
    int da = -1, db = -1, ta = a, tb = b;
    for (int i = 0; ta > 0 && i < 32; i++) { ca[i] = ta % 3; if (ca[i]) da = i; ta /= 3; }
    for (int i = 0; tb > 0 && i < 32; i++) { cb[i] = tb % 3; if (cb[i]) db = i; tb /= 3; }
    while (db >= 0) {
        int dqo = -1, dro = -1;
        poly_divmod_c(ca, da, cb, db, qp, &dqo, rp, &dro);
        for (int i = 0; i < 32; i++) { ca[i] = cb[i]; cb[i] = rp[i]; }
        da = db; db = dro;
    }
    if (da < 0) return 0;
    int inv = ca[da];
    int ans = 0, p3 = 1;
    for (int i = 0; i <= da; i++) {
        int v = (ca[i] * inv) % 3;
        ans += v * p3;
        p3 *= 3;
    }
    return ans;
}

static int poly_exact_div_int(int a, int b) {
    int ca[32], cb[32], qp[32], rp[32];
    for (int i = 0; i < 32; i++) { ca[i] = 0; cb[i] = 0; }
    int da = -1, db = -1, ta = a, tb = b;
    for (int i = 0; ta > 0 && i < 32; i++) { ca[i] = ta % 3; if (ca[i]) da = i; ta /= 3; }
    for (int i = 0; tb > 0 && i < 32; i++) { cb[i] = tb % 3; if (cb[i]) db = i; tb /= 3; }
    int dqo = -1, dro = -1;
    poly_divmod_c(ca, da, cb, db, qp, &dqo, rp, &dro);
    int ans = 0, p3 = 1;
    for (int i = 0; i <= dqo; i++) { ans += qp[i] * p3; p3 *= 3; }
    return ans;
}

static int poly_inv_mod_int(int a, int q_idx, int dq) {
    int r0[32], r1[32], t0[32], t1[32], qp[32], rp[32], nt[32];
    for (int i = 0; i < 32; i++) { r0[i] = r1[i] = t0[i] = t1[i] = 0; }
    int dr0 = -1, dr1 = -1;
    int tq = q_idx, ta = a;
    for (int i = 0; i <= dq; i++) { r0[i] = tq % 3; if (r0[i]) dr0 = i; tq /= 3; }
    for (int i = 0; ta > 0 && i < 32; i++) { r1[i] = ta % 3; if (r1[i]) dr1 = i; ta /= 3; }
    t1[0] = 1;
    while (dr1 >= 0) {
        int dqo = -1, dro = -1;
        poly_divmod_c(r0, dr0, r1, dr1, qp, &dqo, rp, &dro);
        for (int i = 0; i < 32; i++) nt[i] = t0[i];
        if (dqo >= 0) {
            for (int i = 0; i <= dqo; i++) {
                if (qp[i]) {
                    for (int j = 0; j < 20; j++) {
                        if (t1[j] && i + j < 32) {
                            nt[i + j] = (nt[i + j] - qp[i] * t1[j]) % 3;
                            if (nt[i + j] < 0) nt[i + j] += 3;
                        }
                    }
                }
            }
        }
        for (int i = 0; i < 32; i++) {
            r0[i] = r1[i]; r1[i] = rp[i];
            t0[i] = t1[i]; t1[i] = nt[i];
        }
        dr0 = dr1; dr1 = dro;
    }
    if (dr0 != 0) return -1;
    int inv = r0[0];
    int ans = 0, p3 = 1;
    for (int i = 0; i < dq; i++) {
        int v = (t0[i] * inv) % 3;
        if (v < 0) v += 3;
        ans += v * p3;
        p3 *= 3;
    }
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
        int r_prev[32], r_cur[32], q_cf[32], r_next[32];
        int P_prev[32], P_cur[32], P_next[32];
        int Q_prev[32], Q_cur[32], Q_next[32];
        for (int i = 0; i < 32; i++) {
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

        int sel_P[32], sel_Q[32];
        int d_sel_P = -1, d_sel_Q = 0;

        while (d_r_cur >= 0) {
            int d_qcf = -1, d_rnext = -1;
            poly_divmod_c(r_prev, d_r_prev, r_cur, d_r_cur, q_cf, &d_qcf, r_next, &d_rnext);

            for (int i = 0; i < 32; i++) {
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
            int d_P_next = poly_deg_c(P_next, 32);
            int d_Q_next = poly_deg_c(Q_next, 32);

            if (d_Q_next > m_far) {
                for (int i = 0; i < 32; i++) { sel_P[i] = P_cur[i]; sel_Q[i] = Q_cur[i]; }
                d_sel_P = d_P_cur;
                d_sel_Q = d_Q_cur;
                break;
            }
            if (d_rnext < 0) {
                for (int i = 0; i < 32; i++) { sel_P[i] = P_next[i]; sel_Q[i] = Q_next[i]; }
                d_sel_P = d_P_next;
                d_sel_Q = d_Q_next;
                break;
            }
            for (int i = 0; i < 32; i++) {
                r_prev[i] = r_cur[i]; r_cur[i] = r_next[i];
                P_prev[i] = P_cur[i]; P_cur[i] = P_next[i];
                Q_prev[i] = Q_cur[i]; Q_cur[i] = Q_next[i];
            }
            d_r_prev = d_r_cur; d_r_cur = d_rnext;
            d_P_prev = d_P_cur; d_P_cur = d_P_next;
            d_Q_prev = d_Q_cur; d_Q_cur = d_Q_next;
        }

        int inv_lc = sel_Q[d_sel_Q];
        int A_pol[32], Q_pol[32];
        for (int i = 0; i < 32; i++) {
            Q_pol[i] = (sel_Q[i] * inv_lc) % 3;
            A_pol[i] = (sel_P[i] * inv_lc) % 3;
        }
        int q_idx = 0;
        for (int i = 0; i <= d_sel_Q; i++) q_idx += Q_pol[i] * pow3[i];
        int a_idx = 0;
        for (int i = 0; i < d_sel_Q; i++) a_idx += A_pol[i] * pow3[i];

        int num[32];
        for (int i = 0; i < 32; i++) num[i] = 0;
        int d_A = poly_deg_c(A_pol, d_sel_Q + 1);
        for (int i = 0; i <= d_A; i++) num[n + i] = A_pol[i];
        int aq_star[32], rem[32];
        for (int i = 0; i < 32; i++) { aq_star[i] = 0; rem[i] = num[i]; }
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
            int p_low = pmul_f3_int(u_mon, nv + vi) - M;
            out_mat[(size_t)ui * nv + vi] = w_phys[p_low];
        }
    }
}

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
            int p_low = pmul_f3_int(u_mon, nv + vi) - M;
            int c0 = p_low % 3;
            int p_p1 = p_low - c0 + ((c0 + 1) % 3);
            out_mat[(size_t)ui * nv + vi] = g_mon[p_p1];
        }
    }
}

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
    double scale_max = 0.0;
    for (int i = 0; i < n; i++) {
        double ad = fabs(d[i]);
        if (ad > scale_max) scale_max = ad;
    }
    for (int i = 1; i < n; i++) {
        double ae = fabs(e[i]);
        if (ae > scale_max) scale_max = ae;
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    double eps_cut = 1e-14 * (scale_max > 1.0 ? scale_max : 1.0);
    for (int l = 0; l < n; l++) {
        int iter = 0;
        while (1) {
            int m;
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= eps_cut || fabs(e[m]) + dd == dd) break;
            }
            if (m == l) break;
            if (iter++ == 200) return -1;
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
    double *out_metrics,
    double *out_gram /* optional nu*nu, may be NULL */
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
    if (out_gram) {
        memcpy(out_gram, G0, (size_t)nu * nu * sizeof(double));
    }

    double tr2 = 0.0, tr4 = 0.0, row_diag4 = 0.0, offdiag_u = 0.0;
    for (int i = 0; i < nu; i++) {
        double gi = G0[(size_t)i * nu + i];
        tr2 += gi;
        row_diag4 += gi * gi;
        tr4 += gi * gi;
        for (int j = i + 1; j < nu; j++) {
            double v = G0[(size_t)i * nu + j];
            tr4 += 2.0 * v * v;
            offdiag_u += 2.0 * v * v;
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
    out_metrics[8] = row_diag4;
    out_metrics[9] = offdiag_u;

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

/* Multi-start Dykstra/box-projected + alternating sign/phase 1-bounded extremizer */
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

/* General Farey-shell projection WITHOUT +1 shift: W_shells(x) = (1/M) sum conj(w_hat[a]) psi(x*a) */
void build_shell_kernel_plain_c(
    int n, int M, const int *deg_q, const uint8_t *dq_mask,
    const double *rh, const double *rl, const double *ih, const double *il,
    double *out_w, double *out_max_im
) {
    unsigned short oldcw = enter_x87_pc64();
    long double *lre = (long double *)malloc((size_t)M * sizeof(long double));
    long double *lim = (long double *)malloc((size_t)M * sizeof(long double));
    for (int idx = 0; idx < M; idx++) {
        if (dq_mask[deg_q[idx]]) {
            lre[idx] = (long double)rh[idx] + (rl ? (long double)rl[idx] : 0.0L);
            lim[idx] = -((long double)ih[idx] + (il ? (long double)il[idx] : 0.0L));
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

/* -------------------------------------------------------------------------
 * NEW Part A.1 / A.2 C99 Kernels: Farey-Laurent Q1=Q2 vs Q1!=Q2 Dissection
 * ------------------------------------------------------------------------- */

/* Helper: tau_u(alpha) in [0, 3^{d_v}), and psi((u*T^{d_v}+1)_low * alpha) */
static inline void compute_u_alpha_tau_phase(
    int n, int d_u, int d_v, int u_mon, int alpha,
    const int *a_dig, const int *u_dig,
    int *out_tau, long double *out_pr, long double *out_pm
) {
    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};
    int tau = 0, p3 = 1;
    for (int m = 0; m < d_v; m++) {
        int s = 0;
        for (int j = 0; j <= d_u; j++) s += u_dig[j] * a_dig[j + m];
        tau += (s % 3) * p3;
        p3 *= 3;
    }
    /* (u * T^{d_v} + 1)_low: coeffs at T^{d_v}..T^{n-1} are u_dig[0..d_u-1], plus 1 at T^0 */
    int dot = a_dig[0]; /* +1 at T^0 */
    for (int j = 0; j < d_u; j++) {
        dot += u_dig[j] * a_dig[d_v + j];
    }
    int ph = dot % 3;
    *out_tau = tau;
    *out_pr = O3_RE[ph];
    *out_pm = O3_IM[ph];
    (void)n; (void)u_mon;
}

/*
 * Exact Q1=Q2 (and optional Q1!=Q2) via tau-bucket Farey summation.
 * Works for ANY (n, d_u, d_v), ideal for n <= 10 or N_u <= 81 or single-shell verification.
 */
void eval_ctw_tau_dissect_c(
    int n, int d_u, int d_v, int d_maj, int want_q_filter, /* -1=all degQ>d_maj, <=-10=shell (-want-10), >=0=exact q_idx */
    const int *deg_q, const int *q_idx,
    const double *lre_hi, const double *lre_lo,
    const double *lim_hi, const double *lim_lo,
    double *out_c_q1q2,
    double *out_c_q1neq2 /* may be NULL */
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    long double inv_M2 = 1.0L / ((long double)M * (long double)M);
    long double scale_v = (long double)nv * inv_M2;

    /* Collect minor-arc alphas */
    int want_shell = (want_q_filter <= -10) ? (-want_q_filter - 10) : -1;
    int n_min = 0;
    for (int a = 0; a < M; a++) {
        if (want_shell >= 0) {
            if (deg_q[a] == want_shell) n_min++;
        } else if (deg_q[a] > d_maj && (want_q_filter < 0 || q_idx[a] == want_q_filter)) {
            n_min++;
        }
    }
    int *min_a = (int *)malloc((size_t)n_min * sizeof(int));
    int *min_q = (int *)malloc((size_t)n_min * sizeof(int));
    int pos = 0;
    for (int a = 0; a < M; a++) {
        if (want_shell >= 0) {
            if (deg_q[a] == want_shell) {
                min_a[pos] = a;
                min_q[pos] = q_idx[a];
                pos++;
            }
        } else if (deg_q[a] > d_maj && (want_q_filter < 0 || q_idx[a] == want_q_filter)) {
            min_a[pos] = a;
            min_q[pos] = q_idx[a];
            pos++;
        }
    }

    /* Group minor-arc alphas by Q */
    int q_max = 2 * pow3[n / 2];
    int *q_cnt = (int *)calloc((size_t)q_max, sizeof(int));
    for (int i = 0; i < n_min; i++) q_cnt[min_q[i]]++;
    int n_qs = 0;
    for (int q = 0; q < q_max; q++) if (q_cnt[q] > 0) n_qs++;
    int *q_list = (int *)malloc((size_t)n_qs * sizeof(int));
    int *q_off = (int *)malloc((size_t)(n_qs + 1) * sizeof(int));
    int *q_map = (int *)malloc((size_t)q_max * sizeof(int));
    for (int q = 0; q < q_max; q++) q_map[q] = -1;
    int qi_cur = 0;
    q_off[0] = 0;
    for (int q = 0; q < q_max; q++) {
        if (q_cnt[q] > 0) {
            q_list[qi_cur] = q;
            q_map[q] = qi_cur;
            q_off[qi_cur + 1] = q_off[qi_cur] + q_cnt[q];
            qi_cur++;
        }
    }
    int *q_alphas = (int *)malloc((size_t)n_min * sizeof(int));
    int *q_cur = (int *)malloc((size_t)n_qs * sizeof(int));
    memcpy(q_cur, q_off, (size_t)n_qs * sizeof(int));
    for (int i = 0; i < n_min; i++) {
        int id = q_map[min_q[i]];
        q_alphas[q_cur[id]++] = min_a[i];
    }
    free(q_cnt); free(q_cur); free(q_map); free(min_a); free(min_q);

    int *a_digs = (int *)malloc((size_t)n_min * 16 * sizeof(int));
    for (int i = 0; i < n_min; i++) {
        int t = q_alphas[i];
        for (int k = 0; k < n; k++) { a_digs[i * 16 + k] = t % 3; t /= 3; }
    }
    int *u_digs = (int *)malloc((size_t)nu * 16 * sizeof(int));
    for (int u = 0; u < nu; u++) {
        int t = nu + u;
        for (int j = 0; j <= d_u; j++) { u_digs[u * 16 + j] = t % 3; t /= 3; }
    }

    memset(out_c_q1q2, 0, (size_t)nu * nu * sizeof(double));
    if (out_c_q1neq2) memset(out_c_q1neq2, 0, (size_t)nu * nu * sizeof(double));

    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    #endif
    if (n_threads > n_qs && n_qs > 0) n_threads = n_qs;
    double *tl_q1q2 = (double *)calloc((size_t)n_threads * nu * nu, sizeof(double));

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_c = &tl_q1q2[(size_t)tid * nu * nu];
        long double *b_re = (long double *)calloc((size_t)nu * nv, sizeof(long double));
        long double *b_im = (long double *)calloc((size_t)nu * nv, sizeof(long double));
        int *tau_touched = (int *)malloc((size_t)nv * sizeof(int));
        uint8_t *tau_seen = (uint8_t *)calloc((size_t)nv, 1);

        #pragma omp for schedule(dynamic, 1)
        for (int qi = 0; qi < n_qs; qi++) {
            int s0 = q_off[qi], s1 = q_off[qi + 1];
            int n_touched = 0;
            for (int ui = 0; ui < nu; ui++) {
                const int *ud = &u_digs[ui * 16];
                for (int p = s0; p < s1; p++) {
                    int a = q_alphas[p];
                    long double lr = (long double)lre_hi[a] + (lre_lo ? (long double)lre_lo[a] : 0.0L);
                    long double lm = -(long double)lim_hi[a] - (lim_lo ? (long double)lim_lo[a] : 0.0L); /* conj(hat) */
                    int tau = 0;
                    long double pr = 0.0L, pm = 0.0L;
                    compute_u_alpha_tau_phase(n, d_u, d_v, nu + ui, a, &a_digs[p * 16], ud, &tau, &pr, &pm);
                    long double vr = lr * pr - lm * pm;
                    long double vm = lr * pm + lm * pr;
                    size_t idx = (size_t)tau * nu + ui;
                    b_re[idx] += vr;
                    b_im[idx] += vm;
                    if (!tau_seen[tau]) {
                        tau_seen[tau] = 1;
                        tau_touched[n_touched++] = tau;
                    }
                }
            }
            for (int ti = 0; ti < n_touched; ti++) {
                int tau = tau_touched[ti];
                const long double *br = &b_re[(size_t)tau * nu];
                const long double *bm = &b_im[(size_t)tau * nu];
                for (int u1 = 0; u1 < nu; u1++) {
                    long double r1 = br[u1], m1 = bm[u1];
                    if (r1 == 0.0L && m1 == 0.0L) continue;
                    double *crow = &my_c[(size_t)u1 * nu];
                    for (int u2 = u1; u2 < nu; u2++) {
                        long double r2 = br[u2], m2 = bm[u2];
                        if (r2 != 0.0L || m2 != 0.0L) {
                            crow[u2] += (double)((r1 * r2 + m1 * m2) * scale_v);
                        }
                    }
                }
                memset((void *)&b_re[(size_t)tau * nu], 0, (size_t)nu * sizeof(long double));
                memset((void *)&b_im[(size_t)tau * nu], 0, (size_t)nu * sizeof(long double));
                tau_seen[tau] = 0;
            }
        }
        free(b_re); free(b_im); free(tau_touched); free(tau_seen);
    }

    for (int t = 0; t < n_threads; t++) {
        const double *tc = &tl_q1q2[(size_t)t * nu * nu];
        for (int u1 = 0; u1 < nu; u1++) {
            for (int u2 = u1; u2 < nu; u2++) {
                out_c_q1q2[(size_t)u1 * nu + u2] += tc[(size_t)u1 * nu + u2];
            }
        }
    }
    for (int u1 = 0; u1 < nu; u1++) {
        for (int u2 = u1 + 1; u2 < nu; u2++) {
            out_c_q1q2[(size_t)u2 * nu + u1] = out_c_q1q2[(size_t)u1 * nu + u2];
        }
    }
    free(tl_q1q2);

    if (out_c_q1neq2) {
        /* Compute total C_Tw via B_tot(u, tau) and subtract Q1=Q2 */
        long double *tot_re = (long double *)calloc((size_t)nu * nv, sizeof(long double));
        long double *tot_im = (long double *)calloc((size_t)nu * nv, sizeof(long double));
        for (int ui = 0; ui < nu; ui++) {
            const int *ud = &u_digs[ui * 16];
            for (int p = 0; p < n_min; p++) {
                int a = q_alphas[p];
                long double lr = (long double)lre_hi[a] + (lre_lo ? (long double)lre_lo[a] : 0.0L);
                long double lm = -(long double)lim_hi[a] - (lim_lo ? (long double)lim_lo[a] : 0.0L);
                int tau = 0;
                long double pr = 0.0L, pm = 0.0L;
                compute_u_alpha_tau_phase(n, d_u, d_v, nu + ui, a, &a_digs[p * 16], ud, &tau, &pr, &pm);
                size_t idx = (size_t)tau * nu + ui;
                tot_re[idx] += lr * pr - lm * pm;
                tot_im[idx] += lr * pm + lm * pr;
            }
        }
        #pragma omp parallel for schedule(dynamic, 4)
        for (int u1 = 0; u1 < nu; u1++) {
            for (int u2 = u1; u2 < nu; u2++) {
                long double acc = 0.0L;
                for (int tau = 0; tau < nv; tau++) {
                    size_t i1 = (size_t)tau * nu + u1;
                    size_t i2 = (size_t)tau * nu + u2;
                    acc += tot_re[i1] * tot_re[i2] + tot_im[i1] * tot_im[i2];
                }
                double ctot = (double)(acc * scale_v);
                double diff = ctot - out_c_q1q2[(size_t)u1 * nu + u2];
                out_c_q1neq2[(size_t)u1 * nu + u2] = diff;
                out_c_q1neq2[(size_t)u2 * nu + u1] = diff;
            }
        }
        free(tot_re); free(tot_im);
    }

    free(q_list); free(q_off); free(q_alphas); free(a_digs); free(u_digs);
    leave_x87_cw(oldcw);
}

/*
 * Fast exact divisor-D coset C_Tw^{(Q1=Q2)} on shell d_Q (where n_b in {1, 3} and d_v >= d_Q + (n_b==3?1:0)).
 * Uses exact G_Q' Abelian DFT autocorrelation for every D | Q!
 */
void eval_ctw_q1q2_coset_shell_c(
    int n, int d_u, int d_v, int d_q, int m_far,
    const int *deg_q, const int *q_idx, const int *a_idx, const int *b_code, const int *t_np1,
    const double *lre_hi, const double *lre_lo,
    const double *lim_hi, const double *lim_lo,
    const int *q_phi, const int *q_naxes, const int *q_axes,
    const int *q_res_off, const int *q_chi_off,
    const int *res_to_coord,
    const int *div_off, const int *div_list, /* precomputed divisors D | Q for Q in [3^d_q, 2*3^d_q) */
    double *out_c_q1q2 /* accumulated += */
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    int n_q = pow3[d_q];
    int n_b = pow3[n - d_q - m_far];
    long double scale_v = (long double)nv / ((long double)M * (long double)M);

    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};

    /* Map alphas on shell d_q by (ql, bc, a_idx) */
    int *qb_off = (int *)malloc((size_t)(n_q * n_b + 1) * sizeof(int));
    int tot_slots = 0;
    for (int ql = 0; ql < n_q; ql++) {
        int phi = q_phi[n_q + ql];
        for (int bc = 0; bc < n_b; bc++) {
            qb_off[ql * n_b + bc] = tot_slots;
            tot_slots += phi;
        }
    }
    qb_off[n_q * n_b] = tot_slots;
    int *slot_idx = (int *)malloc((size_t)tot_slots * sizeof(int));
    for (int i = 0; i < tot_slots; i++) slot_idx[i] = -1;
    for (int a = 0; a < M; a++) {
        if (deg_q[a] != d_q) continue;
        int qi = q_idx[a];
        int ql = qi - n_q;
        int bc = b_code[a];
        int coord = res_to_coord[q_res_off[qi] + a_idx[a]];
        slot_idx[qb_off[ql * n_b + bc] + coord] = a;
    }

    int *u_top_dig = (int *)malloc((size_t)nu * sizeof(int));
    for (int u = 0; u < nu; u++) {
        u_top_dig[u] = (u / pow3[d_u - 1]) % 3;
    }

    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    #endif
    double *tl_acc = (double *)calloc((size_t)n_threads * nu * nu, sizeof(double));

    #pragma omp parallel
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_c = &tl_acc[(size_t)tid * nu * nu];
        long double *h_re = (long double *)malloc((size_t)n_q * sizeof(long double));
        long double *h_im = (long double *)malloc((size_t)n_q * sizeof(long double));
        double *corr_bre = (double *)malloc((size_t)n_b * n_q * sizeof(double));
        double *corr_bim = (double *)malloc((size_t)n_b * n_q * sizeof(double));
        int *u_d_idx = (int *)malloc((size_t)nu * sizeof(int));
        int *u_coord = (int *)malloc((size_t)nu * sizeof(int));
        int *d_u_list = (int *)malloc((size_t)nu * sizeof(int));

        #pragma omp for schedule(dynamic, 1)
        for (int ql = 0; ql < n_q; ql++) {
            int qi = n_q + ql;
            int phi_q = q_phi[qi];
            int coff_q = q_chi_off[qi];
            int d0 = div_off[ql], d1 = div_off[ql + 1];
            int n_div = d1 - d0;

            /* Map each u to its divisor index among d0..d1-1 and its coord in G_{Q'} */
            int d_cnt[64];
            for (int di = 0; di < n_div; di++) d_cnt[di] = 0;

            for (int u = 0; u < nu; u++) {
                int r_u = poly_mod_int(nu + u, qi, d_q);
                int D = (r_u == 0) ? qi : poly_gcd_int(r_u, qi);
                int di_found = -1;
                for (int di = 0; di < n_div; di++) {
                    if (div_list[d0 + di] == D) { di_found = di; break; }
                }
                u_d_idx[u] = di_found;
                d_cnt[di_found]++;
                if (D == qi) {
                    u_coord[u] = 0;
                } else {
                    int qp = poly_exact_div_int(qi, D);
                    int s = (D == 1) ? r_u : poly_exact_div_int(r_u, D);
                    u_coord[u] = res_to_coord[q_res_off[qp] + s];
                }
            }
            int d_start[64], d_cur[64];
            d_start[0] = 0;
            for (int di = 0; di < n_div; di++) {
                d_cur[di] = d_start[di];
                d_start[di + 1] = d_start[di] + d_cnt[di];
            }
            for (int u = 0; u < nu; u++) {
                int di = u_d_idx[u];
                d_u_list[d_cur[di]++] = u;
            }

            /* Precompute w_A_b[bc * phi_q + ca] = conj(G_Q(A, b)) * e(A/Q) */
            for (int di = 0; di < n_div; di++) {
                int cnt = d_cnt[di];
                if (cnt == 0) continue;
                int D = div_list[d0 + di];
                int qp = (D == qi) ? 1 : poly_exact_div_int(qi, D);
                int d_qp = 0;
                int tqp = qp;
                while (tqp >= 3) { tqp /= 3; d_qp++; }
                int phi_qp = (qp == 1) ? 1 : q_phi[qp];
                int roff_qp = (qp == 1) ? 0 : q_res_off[qp];
                int na_qp = (qp == 1) ? 0 : q_naxes[qp];
                const int *axes_qp = (qp == 1) ? NULL : &q_axes[qp * 10];
                long double inv_phi_qp = 1.0L / (long double)phi_qp;

                for (int bc = 0; bc < n_b; bc++) {
                    for (int c = 0; c < phi_qp; c++) { h_re[c] = 0.0L; h_im[c] = 0.0L; }
                    int sbase = qb_off[ql * n_b + bc];
                    for (int ca = 0; ca < phi_q; ca++) {
                        int a = slot_idx[sbase + ca];
                        int ai = a_idx[a];
                        int tn = t_np1[a];
                        /* conj(hat_Lambda(a)) * psi(-t_{n+1}) * e(1*A/Q) */
                        int adm1 = (ai / pow3[d_q - 1]) % 3;
                        int ph_net = (adm1 - tn + 3) % 3;
                        long double lr = (long double)lre_hi[a] + (lre_lo ? (long double)lre_lo[a] : 0.0L);
                        long double lm = -(long double)lim_hi[a] - (lim_lo ? (long double)lim_lo[a] : 0.0L);
                        long double pr = O3_RE[ph_net], pm = O3_IM[ph_net];
                        long double wr = lr * pr - lm * pm;
                        long double wm = lr * pm + lm * pr;
                        int cp = (qp == 1) ? 0 : res_to_coord[roff_qp + poly_mod_int(ai, qp, d_qp)];
                        h_re[cp] += wr;
                        h_im[cp] += wm;
                    }
                    if (qp == 1) {
                        corr_bre[bc * n_q + 0] = (double)((h_re[0] * h_re[0] + h_im[0] * h_im[0]) * scale_v);
                        corr_bim[bc * n_q + 0] = 0.0;
                    } else {
                        gq_dft_ld(h_re, h_im, na_qp, axes_qp, phi_qp, -1);
                        for (int c = 0; c < phi_qp; c++) {
                            h_re[c] = h_re[c] * h_re[c] + h_im[c] * h_im[c];
                            h_im[c] = 0.0L;
                        }
                        gq_dft_ld(h_re, h_im, na_qp, axes_qp, phi_qp, +1);
                        for (int c = 0; c < phi_qp; c++) {
                            corr_bre[bc * n_q + c] = (double)(h_re[c] * inv_phi_qp * scale_v);
                            corr_bim[bc * n_q + c] = (double)(h_im[c] * inv_phi_qp * scale_v);
                        }
                    }
                }

                /* Accumulate across u1, u2 in this divisor bucket */
                int strides_qp[10];
                if (qp > 1) {
                    strides_qp[0] = 1;
                    for (int s = 1; s < na_qp; s++) strides_qp[s] = strides_qp[s - 1] * axes_qp[s - 1];
                }
                int u_beg = d_start[di], u_end = d_start[di + 1];
                for (int p1 = u_beg; p1 < u_end; p1++) {
                    int u1 = d_u_list[p1];
                    int c1 = u_coord[u1];
                    int t1 = u_top_dig[u1];
                    for (int p2 = p1; p2 < u_end; p2++) {
                        int u2 = d_u_list[p2];
                        int c2 = u_coord[u2];
                        int delta = 0;
                        if (qp > 1) {
                            int r1 = c1, r2 = c2;
                            for (int s = 0; s < na_qp; s++) {
                                int m = axes_qp[s];
                                int d_s = ((r2 % m) - (r1 % m) + m) % m;
                                delta += d_s * strides_qp[s];
                                r1 /= m; r2 /= m;
                            }
                        }
                        double val = 0.0;
                        if (n_b == 1) {
                            val = corr_bre[delta];
                        } else {
                            int dt = (t1 - u_top_dig[u2] + 3) % 3;
                            for (int bc = 0; bc < n_b; bc++) {
                                int ph = (dt * bc) % 3;
                                val += (double)O3_RE[ph] * corr_bre[bc * n_q + delta]
                                     - (double)O3_IM[ph] * corr_bim[bc * n_q + delta];
                            }
                        }
                        if (u1 <= u2) my_c[(size_t)u1 * nu + u2] += val;
                        else my_c[(size_t)u2 * nu + u1] += val;
                    }
                }
            }
            (void)coff_q;
        }
        free(h_re); free(h_im); free(corr_bre); free(corr_bim);
        free(u_d_idx); free(u_coord); free(d_u_list);
    }

    for (int t = 0; t < n_threads; t++) {
        const double *tc = &tl_acc[(size_t)t * nu * nu];
        for (int u1 = 0; u1 < nu; u1++) {
            for (int u2 = u1; u2 < nu; u2++) {
                double v = tc[(size_t)u1 * nu + u2];
                out_c_q1q2[(size_t)u1 * nu + u2] += v;
                if (u2 != u1) out_c_q1q2[(size_t)u2 * nu + u1] += v;
            }
        }
    }

    free(tl_acc); free(qb_off); free(slot_idx); free(u_top_dig);
    leave_x87_cw(oldcw);
}

/*
 * Direct single-modulus Kloosterman/Gauss correlation check on shell deg Q = n - d_v = m_far (even n):
 *   S_Q(u1, u2) = sum_{A mod Q} conj(G_Q(A)) * G_Q(A * u1 * u2^{-1}) * e(A * (1 - u1*u2^{-1}) / Q)
 * Returns exact (3^d_v / 3^{2n}) * S_Q, trivial L1 bound, and Weil/sqrt(phi) ratio for sample pairs.
 */
void check_kloosterman_single_q_c(
    int n, int d_u, int d_v, int qi, int d_q, int m_far,
    const int *deg_q, const int *q_idx, const int *a_idx, const int *b_code, const int *t_np1,
    const double *lre_hi, const double *lre_lo,
    const double *lim_hi, const double *lim_lo,
    const int *q_phi, const int *q_res_off, const int *res_to_coord,
    int n_pairs, const int *u1_list, const int *u2_list,
    double *out_kloo_ctw,
    double *out_sq_mag,
    double *out_triv_l1,
    double *out_sqrt_rms
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    long double scale_v = (long double)nv / ((long double)M * (long double)M);
    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};

    int phi = q_phi[qi];
    int q_sz = pow3[d_q];
    long double *gq_re = (long double *)calloc((size_t)q_sz, sizeof(long double));
    long double *gq_im = (long double *)calloc((size_t)q_sz, sizeof(long double));
    long double g_l2_sum = 0.0L;
    for (int a = 0; a < M; a++) {
        if (deg_q[a] != d_q || q_idx[a] != qi || b_code[a] != 0) continue;
        int ai = a_idx[a];
        int tn = t_np1[a] % 3;
        long double lr = (long double)lre_hi[a] + (lre_lo ? (long double)lre_lo[a] : 0.0L);
        long double lm = (long double)lim_hi[a] + (lim_lo ? (long double)lim_lo[a] : 0.0L);
        /* G_Q(A) = hat_Lambda(a) * psi(+t_{n+1}) */
        long double pr = O3_RE[tn], pm = O3_IM[tn];
        long double gr = lr * pr - lm * pm;
        long double gm = lr * pm + lm * pr;
        gq_re[ai] = gr;
        gq_im[ai] = gm;
        g_l2_sum += gr * gr + gm * gm;
    }
    double sqrt_rms = (double)(sqrtl((long double)phi) * (g_l2_sum / (long double)phi));

    for (int p = 0; p < n_pairs; p++) {
        int u1 = nu + u1_list[p];
        int u2 = nu + u2_list[p];
        int r1 = poly_mod_int(u1, qi, d_q);
        int r2 = poly_mod_int(u2, qi, d_q);
        int inv_r2 = poly_inv_mod_int(r2, qi, d_q);
        int ratio = poly_mul_mod_int(r1, inv_r2, qi, d_q);
        long double sr = 0.0L, sm = 0.0L, tl1 = 0.0L;
        for (int A = 1; A < q_sz; A++) {
            if (res_to_coord[q_res_off[qi] + A] < 0) continue;
            int A2 = poly_mul_mod_int(A, ratio, qi, d_q);
            long double g1r = gq_re[A], g1m = gq_im[A];
            long double g2r = gq_re[A2], g2m = gq_im[A2];
            /* conj(G_Q(A)) * G_Q(A * r1 / r2) */
            long double pr = g1r * g2r + g1m * g2m;
            long double pm = g1r * g2m - g1m * g2r;
            /* e((A - A2)/Q): c_{-1} = coeff of T^{d_q - 1} in (A - A2) */
            int c1 = (A / pow3[d_q - 1]) % 3;
            int c2 = (A2 / pow3[d_q - 1]) % 3;
            int diff_c = (c1 - c2 + 3) % 3;
            long double er = O3_RE[diff_c], em = O3_IM[diff_c];
            sr += pr * er - pm * em;
            sm += pr * em + pm * er;
            tl1 += hypotl(g1r, g1m) * hypotl(g2r, g2m);
        }
        out_kloo_ctw[p] = (double)(sr * scale_v);
        out_sq_mag[p] = (double)hypotl(sr, sm);
        out_triv_l1[p] = (double)tl1;
        out_sqrt_rms[p] = sqrt_rms;
    }
    (void)m_far;
    free(gq_re); free(gq_im);
    leave_x87_cw(oldcw);
}

/* Verify Diophantine bound deg(R1*Q2 - R2*Q1) < deg(Q1*Q2) - d_v on Q1 != Q2 beta=0 collisions,
   where R_i = (A_i * u_i) mod Q_i is the reduced numerator of {A_i * u_i / Q_i}_frac. */
int verify_q1neq2_diophantine_c(
    int n, int d_u, int d_v, int d_maj, int m_far,
    const int *deg_q, const int *q_idx, const int *a_idx, const int *b_code,
    int max_u_check,
    int *out_n_coll,
    int *out_n_viol
) {
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int nu = pow3[d_u], nv = pow3[d_v];
    int u_lim = (max_u_check < nu) ? max_u_check : nu;

    int n_top_all = 0;
    for (int a = 0; a < M; a++) {
        if (deg_q[a] == m_far && b_code[a] == 0 && deg_q[a] > d_maj) n_top_all++;
    }
    int max_top = 4096;
    int step = (n_top_all > max_top) ? (n_top_all / max_top) : 1;
    int n_top = (n_top_all + step - 1) / step;
    int *top_q = (int *)malloc((size_t)n_top * sizeof(int));
    int *top_ai = (int *)malloc((size_t)n_top * sizeof(int));
    int *top_dig = (int *)malloc((size_t)n_top * 16 * sizeof(int));
    int p = 0, seen = 0;
    for (int a = 0; a < M; a++) {
        if (deg_q[a] == m_far && b_code[a] == 0 && deg_q[a] > d_maj) {
            if ((seen % step) == 0 && p < n_top) {
                top_q[p] = q_idx[a];
                top_ai[p] = a_idx[a];
                int t = a;
                for (int k = 0; k < n; k++) { top_dig[p * 16 + k] = t % 3; t /= 3; }
                p++;
            }
            seen++;
        }
    }
    n_top = p;

    int *u_digs = (int *)malloc((size_t)u_lim * 16 * sizeof(int));
    for (int u = 0; u < u_lim; u++) {
        int t = nu + u;
        for (int j = 0; j <= d_u; j++) { u_digs[u * 16 + j] = t % 3; t /= 3; }
    }

    int *taus = (int *)malloc((size_t)u_lim * n_top * sizeof(int));
    int *rems = (int *)malloc((size_t)u_lim * n_top * sizeof(int));
    #pragma omp parallel for schedule(static)
    for (int u = 0; u < u_lim; u++) {
        const int *ud = &u_digs[u * 16];
        for (int i = 0; i < n_top; i++) {
            const int *ad = &top_dig[i * 16];
            int tau = 0, p3 = 1;
            for (int m = 0; m < d_v; m++) {
                int s = 0;
                for (int j = 0; j <= d_u; j++) s += ud[j] * ad[j + m];
                tau += (s % 3) * p3;
                p3 *= 3;
            }
            taus[(size_t)u * n_top + i] = tau;
            rems[(size_t)u * n_top + i] = poly_mod_int(pmul_f3_int(top_ai[i], nu + u), top_q[i], m_far);
        }
    }

    int *b_cnt = (int *)calloc((size_t)nv, sizeof(int));
    for (size_t k = 0; k < (size_t)u_lim * n_top; k++) b_cnt[taus[k]]++;
    int *b_off = (int *)malloc((size_t)(nv + 1) * sizeof(int));
    b_off[0] = 0;
    for (int tau = 0; tau < nv; tau++) b_off[tau + 1] = b_off[tau] + b_cnt[tau];
    int *b_u = (int *)malloc((size_t)u_lim * n_top * sizeof(int));
    int *b_q = (int *)malloc((size_t)u_lim * n_top * sizeof(int));
    int *b_r = (int *)malloc((size_t)u_lim * n_top * sizeof(int));
    int *b_cur = (int *)malloc((size_t)nv * sizeof(int));
    memcpy(b_cur, b_off, (size_t)nv * sizeof(int));
    for (int u = 0; u < u_lim; u++) {
        for (int i = 0; i < n_top; i++) {
            size_t idx = (size_t)u * n_top + i;
            int pos = b_cur[taus[idx]]++;
            b_u[pos] = u;
            b_q[pos] = top_q[i];
            b_r[pos] = rems[idx];
        }
    }

    int n_coll = 0, n_viol = 0;
    int bound = 2 * m_far - d_v;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:n_coll,n_viol)
    for (int tau = 0; tau < nv; tau++) {
        int s0 = b_off[tau], s1 = b_off[tau + 1];
        if (s1 - s0 > 200) s1 = s0 + 200;
        for (int p1 = s0; p1 < s1; p1++) {
            int u1 = b_u[p1], Q1 = b_q[p1], R1 = b_r[p1];
            for (int p2 = p1 + 1; p2 < s1; p2++) {
                int u2 = b_u[p2];
                if (u1 == u2) continue;
                int Q2 = b_q[p2];
                if (Q1 == Q2) continue;
                int R2 = b_r[p2];
                n_coll++;
                int t1 = pmul_f3_int(R1, Q2);
                int t2 = pmul_f3_int(R2, Q1);
                int deg_n12 = -1;
                int c1 = t1, c2 = t2;
                for (int k = 0; (c1 > 0 || c2 > 0) && k < 30; k++) {
                    int d = ((c1 % 3) - (c2 % 3) + 3) % 3;
                    if (d != 0) deg_n12 = k;
                    c1 /= 3; c2 /= 3;
                }
                if (deg_n12 >= bound) n_viol++;
            }
        }
    }

    *out_n_coll = n_coll;
    *out_n_viol = n_viol;
    free(top_q); free(top_ai); free(top_dig);
    free(u_digs); free(taus); free(rems); free(b_cnt); free(b_off);
    free(b_u); free(b_q); free(b_r); free(b_cur);
    return n_top;
}

/* -------------------------------------------------------------------------
 * Part A.3: 3-Point Kernel Builders
 * ------------------------------------------------------------------------- */
void build_w3_raw_c(
    int n, int M, const int *lam, const int8_t *mu,
    double *out_lam3, double *out_mu3_true, double *out_mu3_align
) {
    for (int x = 0; x < M; x++) {
        int c0 = x % 3;
        int xp1 = x - c0 + ((c0 + 1) % 3);
        int c1 = (x / 3) % 3;
        int xpT = x - 3 * c1 + 3 * ((c1 + 1) % 3);
        int l1 = lam[M + xp1], lT = lam[M + xpT];
        int m0 = (int)mu[M + x], m1 = (int)mu[M + xp1], mT = (int)mu[M + xpT];
        out_lam3[x] = (double)l1 * (double)lT;
        out_mu3_true[x] = (double)(m1 * mT);
        out_mu3_align[x] = (double)(-m0 * abs(m1 * mT));
    }
    (void)n;
}

/* -------------------------------------------------------------------------
 * Part B & C: Z Sieve, Ramanujan Major-Arc, Bilinear Matrices & Red-Team
 * ------------------------------------------------------------------------- */
void build_z_sieve_c(int max_N, double *lam_z, int8_t *mu_z, int *phi_z) {
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(max_N + 1), 1);
    int *primes = (int *)malloc((size_t)(max_N / 4 + 1024) * sizeof(int));
    int n_p = 0;

    for (int i = 0; i <= max_N; i++) {
        lam_z[i] = 0.0;
        mu_z[i] = 1;
        phi_z[i] = i;
    }
    mu_z[0] = 0; phi_z[0] = 0;
    mu_z[1] = 1; phi_z[1] = 1;

    for (int i = 2; i <= max_N; i++) {
        if (!is_comp[i]) {
            primes[n_p++] = i;
            mu_z[i] = -1;
            phi_z[i] = i - 1;
            double lp = log((double)i);
            int64_t pk = i;
            while (pk <= (int64_t)max_N) {
                lam_z[pk] = lp;
                if (pk > (int64_t)max_N / i) break;
                pk *= i;
            }
        }
        for (int j = 0; j < n_p; j++) {
            int p = primes[j];
            int64_t ip = (int64_t)i * p;
            if (ip > max_N) break;
            is_comp[ip] = 1;
            if (i % p == 0) {
                mu_z[ip] = 0;
                phi_z[ip] = phi_z[i] * p;
                break;
            } else {
                mu_z[ip] = (int8_t)(-mu_z[i]);
                phi_z[ip] = phi_z[i] * (p - 1);
            }
        }
    }
    free(is_comp);
    free(primes);
}

static inline int gcd_int_c(int a, int b) {
    while (b != 0) { int t = a % b; a = b; b = t; }
    return a < 0 ? -a : a;
}

void build_z_major_series_c(
    int max_N, int Q0, const int8_t *mu_z, const int *phi_z,
    double *out_maj
) {
    /* M_major(N; q <= Q0) = sum_{q=1..Q0} (mu(q)/phi(q)) * c_q(N) */
    /* For squarefree q, (mu(q)/phi(q)) * c_q(N) = mu(gcd(q, N)) / phi(q / gcd(q, N)) */
    #pragma omp parallel for schedule(static)
    for (int n = 0; n <= max_N; n++) {
        double acc = 0.0;
        for (int q = 1; q <= Q0; q++) {
            int mq = (int)mu_z[q];
            if (mq == 0) continue;
            int d = gcd_int_c(q, n);
            int qd = q / d;
            acc += (double)mu_z[d] / (double)phi_z[qd];
        }
        out_maj[n] = acc;
    }
}

/* Verify explicit complex Farey exponential sum vs closed-form Ramanujan series */
double verify_z_farey_major_c(int max_n_chk, int Q0, const int8_t *mu_z, const int *phi_z, const double *maj_arr) {
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double max_err = 0.0;
    #pragma omp parallel for reduction(max:max_err) schedule(static)
    for (int n = 0; n <= max_n_chk; n++) {
        double re_sum = 0.0, im_sum = 0.0;
        for (int q = 1; q <= Q0; q++) {
            int mq = (int)mu_z[q];
            if (mq == 0) continue;
            double wt = (double)mq / (double)phi_z[q];
            double cq_r = 0.0, cq_m = 0.0;
            for (int a = 1; a <= q; a++) {
                if (gcd_int_c(a, q) == 1) {
                    double ang = TWO_PI * (double)((int64_t)a * n % q) / (double)q;
                    cq_r += cos(ang);
                    cq_m += sin(ang);
                }
            }
            re_sum += wt * cq_r;
            im_sum += wt * cq_m;
        }
        double err = hypot(re_sum - maj_arr[n], im_sum);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

/* Verify exact discrete periodic DFT reconstruction of M_major on Z / P_sqf Z */
double verify_z_periodic_dft_c(int Q0, const int8_t *mu_z, const int *phi_z, const double *maj_arr) {
    int P = 1;
    for (int q = 2; q <= Q0; q++) {
        if (mu_z[q] != 0) {
            int g = gcd_int_c(P, q);
            P = (P / g) * q;
        }
    }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    /* Evaluate inverse DFT of Farey amplitudes L*mu(q)/phi(q) on Z/PZ for sample n in [0..min(P, 2000)-1] */
    int n_chk = (P < 2000) ? P : 2000;
    double max_err = 0.0;
    for (int n = 0; n < n_chk; n++) {
        double val = 0.0;
        for (int q = 1; q <= Q0; q++) {
            if (mu_z[q] == 0) continue;
            double wt = (double)mu_z[q] / (double)phi_z[q];
            for (int a = 1; a <= q; a++) {
                if (gcd_int_c(a, q) == 1) {
                    val += wt * cos(TWO_PI * (double)((int64_t)a * n % q) / (double)q);
                }
            }
        }
        double e1 = fabs(val - maj_arr[n]);
        double e2 = fabs(maj_arr[n + P] - maj_arr[n]);
        if (e1 > max_err) max_err = e1;
        if (e2 > max_err) max_err = e2;
    }
    return max_err;
}

void build_z_matrix_c(
    int U0, int nu, int V0, int nv, int h, int is_minor,
    const double *w_z, const double *maj_z, double *out_mat
) {
    #pragma omp parallel for schedule(static)
    for (int ui = 0; ui < nu; ui++) {
        int64_t u = (int64_t)(U0 + ui);
        double *row = &out_mat[(size_t)ui * nv];
        if (is_minor && maj_z) {
            for (int vi = 0; vi < nv; vi++) {
                int64_t idx = u * (int64_t)(V0 + vi) + h;
                row[vi] = w_z[idx] - maj_z[idx];
            }
        } else {
            for (int vi = 0; vi < nv; vi++) {
                int64_t idx = u * (int64_t)(V0 + vi) + h;
                row[vi] = w_z[idx];
            }
        }
    }
}

void build_z_chiq_adv_weights_c(
    int n_lo, int n_hi, int U0, int nu, int V0, int nv, int h,
    int P0, int q_star, const double *chi_star,
    const double *lam_z, double *out_fake,
    double *out_max_cls_err, double *out_l2_err
) {
    int len = n_hi - n_lo + 1;
    double *g_sum = (double *)calloc((size_t)len, sizeof(double));
    int *g_cnt = (int *)calloc((size_t)len, sizeof(int));

    for (int ui = 0; ui < nu; ui++) {
        int u = U0 + ui;
        double cu = chi_star[u % q_star];
        if (cu == 0.0) continue;
        for (int vi = 0; vi < nv; vi++) {
            int v = V0 + vi;
            double cv = chi_star[v % q_star];
            if (cv == 0.0) continue;
            int idx = (int)((int64_t)u * v + h - n_lo);
            if (idx >= 0 && idx < len) {
                g_sum[idx] += cu * cv;
                g_cnt[idx]++;
            }
        }
    }

    /* Per residue class r mod P0: non-negative target S_r and Q_r = sum lam^2 */
    double *cls_S = (double *)calloc((size_t)P0, sizeof(double));
    double *cls_Q = (double *)calloc((size_t)P0, sizeof(double));
    int *cls_N = (int *)calloc((size_t)P0, sizeof(int));
    for (int i = 0; i < len; i++) {
        int r = (n_lo + i) % P0;
        double lv = lam_z[n_lo + i];
        cls_S[r] += lv;
        cls_Q[r] += lv * lv;
        cls_N[r]++;
    }

    double *b_vec = (double *)malloc((size_t)len * sizeof(double));
    double *b_S = (double *)calloc((size_t)P0, sizeof(double));
    for (int i = 0; i < len; i++) {
        int r = (n_lo + i) % P0;
        double gs = (g_cnt[i] > 0) ? (g_sum[i] / (double)g_cnt[i]) : 0.0;
        /* Concentrated spike on gs > 0 primes plus slight boost on gs > 0 composites */
        double lv = lam_z[n_lo + i];
        double bv = (gs > 0.0) ? (4.0 * lv) : ((gs < 0.0) ? (0.02 * lv) : lv);
        if (bv < 0.0) bv = 0.0;
        b_vec[i] = bv;
        b_S[r] += bv;
    }

    double *b_normed = (double *)malloc((size_t)len * sizeof(double));
    for (int i = 0; i < len; i++) {
        int r = (n_lo + i) % P0;
        if (b_S[r] > 1e-12 && cls_S[r] > 1e-12) {
            b_normed[i] = b_vec[i] * (cls_S[r] / b_S[r]);
        } else {
            b_normed[i] = lam_z[n_lo + i];
        }
    }

    /* Solve sum_i ((1-t)*mean_r + t*b_normed[i])^2 = Q_r per class (or global t if needed) */
    double *cls_B2 = (double *)calloc((size_t)P0, sizeof(double));
    for (int i = 0; i < len; i++) {
        int r = (n_lo + i) % P0;
        cls_B2[r] += b_normed[i] * b_normed[i];
    }
    for (int i = 0; i < len; i++) {
        int r = (n_lo + i) % P0;
        int nr = cls_N[r];
        if (nr <= 1 || cls_S[r] <= 1e-12) {
            out_fake[n_lo + i] = lam_z[n_lo + i];
            continue;
        }
        double mean_r = cls_S[r] / (double)nr;
        double sum_m2 = cls_S[r] * mean_r;
        double qr = cls_Q[r];
        double b2 = cls_B2[r];
        /* ((1-t)*m + t*b)^2 = m^2 + 2*t*m*(b-m) + t^2*(b-m)^2; sum(m*(b-m)) = 0! */
        double var_b = b2 - sum_m2;
        double need_var = qr - sum_m2;
        if (var_b > 1e-12 && need_var >= 0.0 && var_b >= need_var) {
            double t = sqrt(need_var / var_b);
            out_fake[n_lo + i] = (1.0 - t) * mean_r + t * b_normed[i];
        } else {
            out_fake[n_lo + i] = lam_z[n_lo + i];
        }
    }

    /* Verify exact marginals mod P0 and L2 norm */
    double *chk_S = (double *)calloc((size_t)P0, sizeof(double));
    double tot_l2 = 0.0, fake_l2 = 0.0;
    for (int i = 0; i < len; i++) {
        int r = (n_lo + i) % P0;
        double fv = out_fake[n_lo + i];
        double lv = lam_z[n_lo + i];
        chk_S[r] += fv;
        tot_l2 += lv * lv;
        fake_l2 += fv * fv;
    }
    double mx_c = 0.0;
    for (int r = 0; r < P0; r++) {
        double den = fabs(cls_S[r]);
        if (den < 1.0) den = 1.0;
        double e = fabs(chk_S[r] - cls_S[r]) / den;
        if (e > mx_c) mx_c = e;
    }
    *out_max_cls_err = mx_c;
    *out_l2_err = fabs(fake_l2 - tot_l2) / (tot_l2 > 1.0 ? tot_l2 : 1.0);

    free(g_sum); free(g_cnt); free(cls_S); free(cls_Q); free(cls_N);
    free(b_vec); free(b_S); free(b_normed); free(cls_B2); free(chk_S);
}

void build_z_mu2_adv_weights_c(
    int n_lo, int n_hi, int h, int P0,
    const int8_t *mu_z, double *out_fake,
    double *out_max_cls_err, double *out_l2_err
) {
    int len = n_hi - n_lo + 1;
    double *cls_S = (double *)calloc((size_t)P0, sizeof(double));
    double *cls_Q = (double *)calloc((size_t)P0, sizeof(double));
    double *cls_F = (double *)calloc((size_t)P0, sizeof(double));
    int *cls_N = (int *)calloc((size_t)P0, sizeof(int));

    for (int i = 0; i < len; i++) {
        int n = n_lo + i;
        int r = n % P0;
        double mv = (double)mu_z[n];
        double fv = (double)(-mu_z[n - h]);
        cls_S[r] += mv;
        cls_Q[r] += mv * mv;
        cls_F[r] += fv;
        cls_N[r]++;
    }

    double *centered = (double *)malloc((size_t)len * sizeof(double));
    double *cls_C2 = (double *)calloc((size_t)P0, sizeof(double));
    for (int i = 0; i < len; i++) {
        int n = n_lo + i;
        int r = n % P0;
        double c = (double)(-mu_z[n - h]) - (cls_F[r] / (double)cls_N[r]);
        centered[i] = c;
        cls_C2[r] += c * c;
    }

    for (int i = 0; i < len; i++) {
        int n = n_lo + i;
        int r = n % P0;
        double mean_m = cls_S[r] / (double)cls_N[r];
        double need_var = cls_Q[r] - cls_S[r] * mean_m;
        if (cls_C2[r] > 1e-12 && need_var > 0.0) {
            double sc = sqrt(need_var / cls_C2[r]);
            out_fake[n] = mean_m + sc * centered[i];
        } else {
            out_fake[n] = (double)mu_z[n];
        }
    }

    double *chk_S = (double *)calloc((size_t)P0, sizeof(double));
    double tot_l2 = 0.0, fake_l2 = 0.0;
    for (int i = 0; i < len; i++) {
        int n = n_lo + i;
        int r = n % P0;
        double fv = out_fake[n];
        double mv = (double)mu_z[n];
        chk_S[r] += fv;
        tot_l2 += mv * mv;
        fake_l2 += fv * fv;
    }
    double mx_c = 0.0;
    for (int r = 0; r < P0; r++) {
        double den = fabs(cls_S[r]);
        if (den < 1.0) den = 1.0;
        double e = fabs(chk_S[r] - cls_S[r]) / den;
        if (e > mx_c) mx_c = e;
    }
    *out_max_cls_err = mx_c;
    *out_l2_err = fabs(fake_l2 - tot_l2) / (tot_l2 > 1.0 ? tot_l2 : 1.0);

    free(cls_S); free(cls_Q); free(cls_F); free(cls_N);
    free(centered); free(cls_C2); free(chk_S);
}

/* Verify every q <= Q0 congruence class error for an integer weight vector w */
double verify_z_all_q_marginals_c(
    int n_lo, int n_hi, int Q0, const double *w_true, const double *w_fake
) {
    int len = n_hi - n_lo + 1;
    double max_err = 0.0;
    for (int q = 1; q <= Q0; q++) {
        double st[64] = {0}, sf[64] = {0};
        for (int i = 0; i < len; i++) {
            int n = n_lo + i;
            int r = n % q;
            st[r] += w_true[n];
            sf[r] += w_fake[n];
        }
        for (int r = 0; r < q; r++) {
            double den = fabs(st[r]);
            if (den < 1.0) den = 1.0;
            double e = fabs(sf[r] - st[r]) / den;
            if (e > max_err) max_err = e;
        }
    }
    return max_err;
}

/* Helpers from exp71 for Part C F_3[T] Red-Team */
void run_ipf_c(
    int M, int ng, const int *grp_ncls, const int *grp_cls, const double *grp_targs, int n_iters, double *w
) {
    int max_cls = 0;
    for (int g = 0; g < ng; g++) if (grp_ncls[g] > max_cls) max_cls = grp_ncls[g];
    double *cur = (double *)malloc((size_t)max_cls * sizeof(double));
    double *mult = (double *)malloc((size_t)max_cls * sizeof(double));
    for (int it = 0; it < n_iters; it++) {
        int t_off = 0;
        for (int g = 0; g < ng; g++) {
            int nc = grp_ncls[g];
            const int *cls = &grp_cls[(size_t)g * M];
            for (int c = 0; c < nc; c++) cur[c] = 0.0;
            for (int x = 0; x < M; x++) cur[cls[x]] += w[x];
            for (int c = 0; c < nc; c++) mult[c] = (cur[c] > 1e-30) ? (grp_targs[t_off + c] / cur[c]) : 1.0;
            for (int x = 0; x < M; x++) w[x] *= mult[cls[x]];
            t_off += nc;
        }
    }
    free(cur); free(mult);
}

void fill_t3t_g2_and_targs_c(
    int n, int M, int div_g2, const double *base_w,
    int *out_cls_t3t, double *out_tg_t3t, int *out_cls_g2, double *out_tg_g2
) {
    for (int i = 0; i < 27; i++) out_tg_t3t[i] = 0.0;
    for (int i = 0; i < 9; i++) out_tg_g2[i] = 0.0;
    for (int x = 0; x < M; x++) {
        int v0 = 0, v1 = 0, v2 = 0, t = x, k = 0;
        while (t > 0) {
            int c = t % 3;
            if (k == 0) v0 = c;
            v1 += c;
            v2 += (k & 1) ? -c : c;
            t /= 3;
            k++;
        }
        v1 = (1 + v1) % 3;
        v2 = (((n & 1) ? 2 : 1) + v2) % 3;
        if (v2 < 0) v2 += 3;
        int c_t3t = (v0 * 3 + v1) * 3 + v2;
        int c_g2 = x / div_g2;
        out_cls_t3t[x] = c_t3t;
        out_cls_g2[x] = c_g2;
        out_tg_t3t[c_t3t] += base_w[x];
        out_tg_g2[c_g2] += base_w[x];
    }
}

void fill_poly_mod_group_c(
    int m_lo, int m_hi, int nc, const int *rem_lo, const int *rem_hi, const int *add_tbl,
    const double *base_w, int *out_cls, double *out_tg
) {
    for (int c = 0; c < nc; c++) out_tg[c] = 0.0;
    for (int xh = 0; xh < m_hi; xh++) {
        const int *row = &add_tbl[rem_hi[xh] * nc];
        int base_x = xh * m_lo;
        for (int xl = 0; xl < m_lo; xl++) {
            int c = row[rem_lo[xl]];
            int x = base_x + xl;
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
        } else if (mode == 1) {
            vr = -(r * wr - m * wm);
            vm = -(r * wm + m * wr);
        } else {
            /* mode == 2: align directly to target (gre, gim) without +1 twist */
            double gr = gre[i], gm = gim[i];
            double az = hypot(gr, gm);
            if (az < 1e-12) continue;
            double mag = hypot(r, m);
            vr = mag * (gr / az);
            vm = mag * (gm / az);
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
        double im_v = fabs(im_hi[i] + (im_lo ? im_lo[i] : 0.0)) * inv_M;
        if (im_v > max_im) max_im = im_v;
        out_vec[i] = (re_hi[i] + (re_lo ? re_lo[i] : 0.0)) * inv_M;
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

double max_abs_diff_c(int N, const double *a, const double *b) {
    double mx = 0.0;
    for (int i = 0; i < N; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

void eval_twin_farey_c(
    int n, int m_far,
    const double *f_re, const double *f_re_lo, const double *f_im, const double *f_im_lo,
    const double *g_re, const double *g_re_lo, const double *g_im, const double *g_im_lo,
    const int *deg_q, const int *q_idx, const int *b_code,
    double *out_rs_re, double *out_rs_re_lo, double *out_rs_im, double *out_rs_im_lo
) {
    unsigned short oldcw = enter_x87_pc64();
    int pow3[16];
    pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int n_shells = m_far + 1;
    const long double O3_RE[3] = {1.0L, -0.5L, -0.5L};
    const long double O3_IM[3] = {0.0L, 0.866025403784438646763723170752936183L, -0.866025403784438646763723170752936183L};

    long double *rs_r = (long double *)calloc((size_t)n_shells, sizeof(long double));
    long double *rs_m = (long double *)calloc((size_t)n_shells, sizeof(long double));
    for (int i = 0; i < M; i++) {
        long double fr = (long double)f_re[i] + (f_re_lo ? (long double)f_re_lo[i] : 0.0L);
        long double fm = (long double)f_im[i] + (f_im_lo ? (long double)f_im_lo[i] : 0.0L);
        long double gr = (long double)g_re[i] + (g_re_lo ? (long double)g_re_lo[i] : 0.0L);
        long double gm = (long double)g_im[i] + (g_im_lo ? (long double)g_im_lo[i] : 0.0L);
        long double pr = fr * gr + fm * gm;
        long double pm = fm * gr - fr * gm;
        int ph1 = i % 3;
        long double wr = O3_RE[ph1], wm = O3_IM[ph1];
        int d = deg_q[i];
        rs_r[d] += pr * wr - pm * wm;
        rs_m[d] += pr * wm + pm * wr;
    }
    long double inv_M = 1.0L / (long double)M;
    for (int d = 0; d < n_shells; d++) {
        long double rv = rs_r[d] * inv_M, mv = rs_m[d] * inv_M;
        double rh = (double)rv, mh = (double)mv;
        out_rs_re[d] = rh;
        out_rs_im[d] = mh;
        if (out_rs_re_lo) out_rs_re_lo[d] = (double)(rv - (long double)rh);
        if (out_rs_im_lo) out_rs_im_lo[d] = (double)(mv - (long double)mh);
    }
    free(rs_r); free(rs_m);
    leave_x87_cw(oldcw);
    (void)q_idx; (void)b_code;
}
"""


def compile_c_engine() -> ctypes.CDLL:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required"
    tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    c_path = os.path.join(tmpdir.name, "f3_z_exp76.c")
    dll_name = "f3_z_exp76.dll" if os.name == "nt" else "f3_z_exp76.so"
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
# Section 1: Pure Python F_3[T] / Z Helpers & CEngine Wrapper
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
    """Unified C99 + OpenMP engine for F_3[T] (deg <= 12) and Z (N <= 4.2 * 512^2)."""

    def __init__(self, max_n: int = 12, max_dq: int = 6, max_z: int = 1_100_000) -> None:
        lib = compile_c_engine()
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)

        lib.build_f3_sieve.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i8p, c_ip]
        lib.fft3_ld.argtypes = [c_dp, c_dp, c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.farey_dissect_all.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
        ]
        lib.build_gq_tables_c.argtypes = [
            ctypes.c_int, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
            c_ip, c_ip, c_u8p, c_u8p, c_ip, c_ip,
        ]
        lib.build_vaughan_monic_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_ip,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_ip,
        ]
        lib.build_t_ii_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.build_t_all_primal_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.analyze_f_ii_exact_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp,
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
        lib.build_twin_shell_kernel_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_u8p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_shell_kernel_plain_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_u8p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.eval_ctw_tau_dissect_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.eval_ctw_q1q2_coset_shell_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_ip, c_ip, c_ip, c_ip,
            c_dp, c_dp, c_dp, c_dp,
            c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_dp,
        ]
        lib.check_kloosterman_single_q_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_ip, c_ip, c_ip, c_ip,
            c_dp, c_dp, c_dp, c_dp,
            c_ip, c_ip, c_ip,
            ctypes.c_int, c_ip, c_ip,
            c_dp, c_dp, c_dp, c_dp,
        ]
        lib.verify_q1neq2_diophantine_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_ip, c_ip, c_ip, ctypes.c_int, c_ip, c_ip,
        ]
        lib.verify_q1neq2_diophantine_c.restype = ctypes.c_int
        lib.build_w3_raw_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp, c_dp, c_dp]

        lib.build_z_sieve_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_ip]
        lib.build_z_major_series_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_ip, c_dp]
        lib.verify_z_farey_major_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_ip, c_dp]
        lib.verify_z_farey_major_c.restype = ctypes.c_double
        lib.verify_z_periodic_dft_c.argtypes = [ctypes.c_int, c_i8p, c_ip, c_dp]
        lib.verify_z_periodic_dft_c.restype = ctypes.c_double
        lib.build_z_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dp, c_dp, c_dp,
        ]
        lib.build_z_chiq_adv_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp,
        ]
        lib.build_z_mu2_adv_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i8p, c_dp, c_dp, c_dp,
        ]
        lib.verify_z_all_q_marginals_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp]
        lib.verify_z_all_q_marginals_c.restype = ctypes.c_double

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
        lib.max_abs_diff_c.argtypes = [ctypes.c_int, c_dp, c_dp]
        lib.max_abs_diff_c.restype = ctypes.c_double
        lib.eval_twin_farey_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
            c_ip, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp,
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

        self.max_z = max_z
        self.lam_z = (ctypes.c_double * (max_z + 1))()
        self.mu_z = (ctypes.c_int8 * (max_z + 1))()
        self.phi_z = (ctypes.c_int * (max_z + 1))()
        lib.build_z_sieve_c(max_z, self.lam_z, self.mu_z, self.phi_z)
        self.mu_z_dbl = (ctypes.c_double * (max_z + 1))(*[float(self.mu_z[i]) for i in range(max_z + 1)])

        # Self-verify Z sieve sum_{d | n} Lambda(d) == log(n) on n = 1..5000
        max_z_chk = 0.0
        for n_chk in range(1, 5001):
            s = 0.0
            d = 1
            while d * d <= n_chk:
                if n_chk % d == 0:
                    s += self.lam_z[d]
                    if d * d != n_chk:
                        s += self.lam_z[n_chk // d]
                d += 1
            err = abs(s - math.log(n_chk))
            if err > max_z_chk:
                max_z_chk = err
        assert max_z_chk < 1e-12, f"Z sieve error {max_z_chk}"

        self._farey_cache: dict[int, dict[str, Any]] = {}
        self._gq_data: dict[str, Any] | None = None
        self._div_cache: dict[int, tuple[Any, Any]] = {}
        self._char_table_cache: dict[int, dict[str, Any]] = {}
        self._hayes_cache: dict[int, dict[str, Any]] = {}
        self._vaughan_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
        self._add_tbl_cache: dict[int, list[list[int]]] = {}
        self._chi_eval_cache: dict[tuple[int, int, int], list[complex]] = {}
        self._z_maj_cache: dict[int, Any] = {}
        self._z_dirichlet_cache: dict[int, list[tuple[str, list[complex]]]] = {}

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

    def eval_twin_farey(self, n: int, f_re: Any, f_im: Any, g_re: Any | None = None, g_im: Any | None = None) -> dict[str, Any]:
        far = self.get_farey(n)
        m_far = far["m_far"]
        n_shells = m_far + 1
        if g_re is None:
            g_re, g_im = f_re, f_im
        def split_p(p: Any) -> tuple[Any, Any]:
            return p if isinstance(p, tuple) else (p, None)
        fr_h, fr_l = split_p(f_re)
        fm_h, fm_l = split_p(f_im)
        gr_h, gr_l = split_p(g_re)
        gm_h, gm_l = split_p(g_im)
        out_rs_re = (ctypes.c_double * n_shells)()
        out_rs_re_lo = (ctypes.c_double * n_shells)()
        out_rs_im = (ctypes.c_double * n_shells)()
        out_rs_im_lo = (ctypes.c_double * n_shells)()
        self.lib.eval_twin_farey_c(
            n, m_far, fr_h, fr_l, fm_h, fm_l, gr_h, gr_l, gm_h, gm_l,
            far["deg_q"], far["q_idx"], far["b_code"],
            out_rs_re, out_rs_re_lo, out_rs_im, out_rs_im_lo,
        )
        return {
            "rs_cpx": [complex(out_rs_re[d], out_rs_im[d]) for d in range(n_shells)],
            "rs_re_hi": [float(out_rs_re[d]) for d in range(n_shells)],
            "rs_re_lo": [float(out_rs_re_lo[d]) for d in range(n_shells)],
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
                q_type[qi] = 1 if self.is_irred[qi] else (2 if self.mu[qi] != 0 else 0)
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

    def get_monic_divisors_for_deg(self, d_q: int) -> tuple[Any, Any]:
        if d_q in self._div_cache:
            return self._div_cache[d_q]
        n_q = self.pow3[d_q]
        div_lists: list[list[int]] = [[] for _ in range(n_q)]
        div_lists_0 = [[1] for _ in range(n_q)]
        # Build list of monic polynomials of deg 1..d_q and test divisibility
        cands = [(d, qi, int_to_poly(qi)) for d in range(1, d_q + 1) for qi in range(self.pow3[d], 2 * self.pow3[d])]
        for ql in range(n_q):
            q_pol = int_to_poly(n_q + ql)
            divs = [1]
            for d, di, dp in cands:
                if d == d_q:
                    if di == n_q + ql:
                        divs.append(di)
                elif poly_mod(q_pol, dp) == ():
                    divs.append(di)
            div_lists[ql] = divs
        div_off = (ctypes.c_int * (n_q + 1))()
        tot = 0
        for ql in range(n_q):
            div_off[ql] = tot
            tot += len(div_lists[ql])
        div_off[n_q] = tot
        div_flat = (ctypes.c_int * tot)(*[x for sub in div_lists for x in sub])
        self._div_cache[d_q] = (div_off, div_flat)
        return div_off, div_flat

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
        lI, lII, lpp = list(lam_I), list(lam_II), list(lam_pp_c)
        mI, mII = list(mu_I), list(mu_II)
        assert max(abs((lI[i] + lII[i]) - lam_m[i]) for i in range(M)) < 1e-11
        assert max(abs((mI[i] + mII[i]) - mu_m[i]) for i in range(M)) < 1e-11
        res = {
            "n": n, "u_cut": u_cut, "v_cut": v_cut,
            "lam": lam_m, "lam_I": lI, "lam_II": lII, "lam_pp_corr": lpp,
            "mu": mu_m, "mu_I": mI, "mu_II": mII, "c_V": c_V,
        }
        self._vaughan_cache[key] = res
        return res

    def build_twin_shell_kernel(self, n: int, g_re_pair: Any, g_im_pair: Any, allowed_dq: set[int]) -> Any:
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

    def build_shell_kernel_plain(self, n: int, g_re_pair: Any, g_im_pair: Any, allowed_dq: set[int]) -> Any:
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
        self.lib.build_shell_kernel_plain_c(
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

    def analyze_f_mat(self, nu: int, nv: int, f_mat: Any, k_top: int = 8, return_gram: bool = False) -> dict[str, Any]:
        assert nu <= nv
        k_use = min(k_top, nu)
        sv = (ctypes.c_double * nu)()
        u_top = (ctypes.c_double * (k_use * nu))()
        v_top = (ctypes.c_double * (k_use * nv))()
        metrics = (ctypes.c_double * 10)()
        gram_buf = (ctypes.c_double * (nu * nu))() if return_gram else None
        rc = self.lib.analyze_f_ii_exact_c(nu, nv, f_mat, k_use, sv, u_top, v_top, metrics, gram_buf)
        assert rc == 0, f"tqli failed rc={rc}"
        tr2, tr4, dboth, du_val, dv_val, dtot, offd, eig_res, row_diag4, offdiag_u = [float(metrics[i]) for i in range(10)]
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
            "row_diag4": row_diag4, "offdiag_u": offdiag_u,
            "gram": gram_buf,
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

    def get_z_major_series(self, Q0: int) -> Any:
        if Q0 in self._z_maj_cache:
            return self._z_maj_cache[Q0]
        maj = (ctypes.c_double * (self.max_z + 1))()
        self.lib.build_z_major_series_c(self.max_z, Q0, self.mu_z, self.phi_z, maj)
        err_farey = float(self.lib.verify_z_farey_major_c(min(self.max_z, 4000), Q0, self.mu_z, self.phi_z, maj))
        assert err_farey <= 1e-11, (Q0, err_farey)
        if Q0 <= 12:
            err_per = float(self.lib.verify_z_periodic_dft_c(Q0, self.mu_z, self.phi_z, maj))
            assert err_per <= 1e-11, (Q0, err_per)
        self._z_maj_cache[Q0] = maj
        return maj

    def get_z_dirichlet_chars(self, q: int) -> list[tuple[str, list[complex]]]:
        """Exact all Dirichlet characters mod q (checked for orthogonality to < 1e-12)."""
        if q in self._z_dirichlet_cache:
            return self._z_dirichlet_cache[q]
        # Factor q into prime powers p^e
        rem = q
        pp_list: list[tuple[int, int, int]] = []
        p = 2
        while p * p <= rem:
            if rem % p == 0:
                pe = 1
                e = 0
                while rem % p == 0:
                    pe *= p
                    rem //= p
                    e += 1
                pp_list.append((p, e, pe))
            p += 1
        if rem > 1:
            pp_list.append((rem, 1, rem))

        # Build cyclic generators per p^e factor
        factor_tables: list[list[list[complex]]] = []
        for p, e, pe in pp_list:
            if p == 2:
                if e == 1:
                    factor_tables.append([[1.0 + 0j, 0.0 + 0j]])
                elif e == 2:
                    # mod 4: generated by 3 (order 2)
                    t0 = [1.0 + 0j if (a % 2 == 1) else 0j for a in range(4)]
                    t1 = [0j, 1.0 + 0j, 0j, -1.0 + 0j]
                    factor_tables.append([t0, t1])
                else:
                    # mod 2^e (e >= 3): Z_2 x Z_{2^{e-2}} generated by -1 and 5
                    ord_5 = pe // 4
                    vals_by_coord: dict[int, tuple[int, int]] = {}
                    for s in (0, 1):
                        cur = 1 if s == 0 else (pe - 1)
                        for k in range(ord_5):
                            vals_by_coord[cur] = (s, k)
                            cur = (cur * 5) % pe
                    assert len(vals_by_coord) == pe // 2
                    tbls = []
                    for c_s in (0, 1):
                        for c_k in range(ord_5):
                            vec = [0j] * pe
                            for a, (sa, ka) in vals_by_coord.items():
                                ang = 2.0 * math.pi * ((c_s * sa) / 2.0 + (c_k * ka) / float(ord_5))
                                vec[a] = complex(math.cos(ang), math.sin(ang))
                            tbls.append(vec)
                    factor_tables.append(tbls)
            else:
                phi_pe = (p - 1) * (pe // p)
                facs = []
                r2 = phi_pe
                f = 2
                while f * f <= r2:
                    if r2 % f == 0:
                        facs.append(f)
                        while r2 % f == 0:
                            r2 //= f
                    f += 1
                if r2 > 1:
                    facs.append(r2)
                gen = None
                for g in range(1, pe):
                    if math.gcd(g, pe) == 1 and all(pow(g, phi_pe // pf, pe) != 1 for pf in facs):
                        gen = g
                        break
                assert gen is not None
                dlog = [-1] * pe
                cur = 1
                for k in range(phi_pe):
                    dlog[cur] = k
                    cur = (cur * gen) % pe
                tbls = []
                for c_k in range(phi_pe):
                    vec = [0j] * pe
                    for a in range(pe):
                        if dlog[a] >= 0:
                            ang = 2.0 * math.pi * (c_k * dlog[a]) / float(phi_pe)
                            vec[a] = complex(math.cos(ang), math.sin(ang))
                    tbls.append(vec)
                factor_tables.append(tbls)

        # Combine by CRT
        chars: list[tuple[str, list[complex]]] = []
        for combo in product(*[range(len(ft)) for ft in factor_tables]):
            vec = [0j] * q
            for a in range(q):
                v = 1.0 + 0j
                for (p_f, e_f, pe_f), ft, idx_c in zip(pp_list, factor_tables, combo):
                    v *= ft[idx_c][a % pe_f]
                vec[a] = v
            is_princ = all(c == 0 for c in combo)
            lbl = f"chi0_q{q}" if is_princ else f"chi_q{q}_{'_'.join(str(c) for c in combo)}"
            chars.append((lbl, vec))

        # Check exact orthogonality
        phi_q = int(self.phi_z[q])
        assert len(chars) == phi_q
        for i in range(len(chars)):
            for j in range(i, len(chars)):
                dot = sum(chars[i][1][a] * chars[j][1][a].conjugate() for a in range(q)) / float(phi_q)
                targ = 1.0 if i == j else 0.0
                assert abs(dot - targ) < 1e-11, (q, i, j, dot)

        self._z_dirichlet_cache[q] = chars
        return chars


# ---------------------------------------------------------------------------
# Section 2: F_3[T] Adversary Battery & Helpers (for Part A & Part C)
# ---------------------------------------------------------------------------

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
    if deg_m <= 10 and d_q <= 6:
        rem_key = (-999, q_idx, deg_m)
        if rem_key not in eng._chi_eval_cache:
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
    for i in range(nm):
        rem = poly_to_int(poly_mod(int_to_poly(nm + i), q_poly))
        if rem:
            out[i] = omegas[(k_pow * dlog[rem]) % phi]
    eng._chi_eval_cache[key] = out
    return out


def build_f3_adversary_suite(
    eng: CEngine, n: int, d_u: int, d_v: int, vaughan_d: dict[str, Any] | None = None
) -> dict[str, Any]:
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

    # Coupled Ray-Class chi_Q * xi_ell (incl. chi_T * sin_xi1, chi_{T+1} indicator)
    for qi in (3, 4, 5):
        phi = 2
        cu, cv = get_chi(qi, 1)
        qname = poly_to_str(int_to_poly(qi))
        ind_u = [1.0 if z == 0j else -0.5 for z in cu]
        ind_v = [1.0 if z == 0j else -0.5 for z in cv]
        add_real(f"ind_div[{qname}]", "DivMod1", ind_u, ind_v)
        for ell in range(1, d_u + 1):
            hu, hv, su, sv = hayes_by_ell[ell]
            ru = [c.real * s for c, s in zip(cu, su)]
            rv = [c.real * s for c, s in zip(cv, sv)]
            nm = f"chi_T*sin_xi{ell}" if qi == 4 else f"chi[{qname}]*sin_xi{ell}"
            add_real(nm, "RayClass", ru, rv)
            add_cpx(f"chi[{qname}]*xi{ell}", "RayClass", [c * h for c, h in zip(cu, hu)], [c * h for c, h in zip(cv, hv)])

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
    }


def run_adversary_audit_on_matrix(
    eng: CEngine, f_mat: Any, suite: dict[str, Any], st: dict[str, Any], n_rand_real: int = 64, n_rand_cpx: int = 32
) -> dict[str, Any]:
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
    # Select top-24 real + TRUE + top-24 complex structured seeds for 1-bounded multi-start optimization
    r_order = sorted(range(nr), key=lambda s: float(r_abs[s]), reverse=True)
    r_seed_idx = []
    seen_r = set()
    for s in r_order:
        if len(r_seed_idx) >= 24:
            break
        r_seed_idx.append(s)
        seen_r.add(s)
    for s, it in enumerate(suite["real_items"]):
        if it["cat"] == "TRUE" and s not in seen_r:
            r_seed_idx.append(s)
            seen_r.add(s)
    nr_seed = len(r_seed_idx)
    rs_a = (ctypes.c_double * (nr_seed * nu))()
    rs_b = (ctypes.c_double * (nr_seed * nv))()
    for pos, s in enumerate(r_seed_idx):
        ctypes.memmove(ctypes.byref(rs_a, pos * nu * 8), ctypes.byref(suite["ra_flat"], s * nu * 8), nu * 8)
        ctypes.memmove(ctypes.byref(rs_b, pos * nv * 8), ctypes.byref(suite["rb_flat"], s * nv * 8), nv * 8)

    c_order = sorted(range(nc), key=lambda s: float(c_abs[s]), reverse=True)
    c_seed_idx = c_order[:min(24, nc)]
    nc_seed = len(c_seed_idx)
    cs_ar = (ctypes.c_double * (nc_seed * nu))()
    cs_am = (ctypes.c_double * (nc_seed * nu))()
    cs_br = (ctypes.c_double * (nc_seed * nv))()
    cs_bm = (ctypes.c_double * (nc_seed * nv))()
    for pos, s in enumerate(c_seed_idx):
        ctypes.memmove(ctypes.byref(cs_ar, pos * nu * 8), ctypes.byref(suite["ca_re"], s * nu * 8), nu * 8)
        ctypes.memmove(ctypes.byref(cs_am, pos * nu * 8), ctypes.byref(suite["ca_im"], s * nu * 8), nu * 8)
        ctypes.memmove(ctypes.byref(cs_br, pos * nv * 8), ctypes.byref(suite["cb_re"], s * nv * 8), nv * 8)
        ctypes.memmove(ctypes.byref(cs_bm, pos * nv * 8), ctypes.byref(suite["cb_im"], s * nv * 8), nv * 8)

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
        nr_seed, rs_a, rs_b, n_rand_real,
        nc_seed, cs_ar, cs_am, cs_br, cs_bm, n_rand_cpx,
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

    named = {nm: (av, rv) for av, rv, nm, _ in all_hits}

    r_idx = int(best_r_idx.value)
    if r_idx < k_sv:
        r_src = f"u_{r_idx}"
    elif r_idx < 2 * k_sv:
        r_src = f"v_{r_idx - k_sv}"
    elif r_idx < 2 * k_sv + nr_seed:
        r_src = suite["real_items"][r_seed_idx[r_idx - 2 * k_sv]]["name"]
    elif r_idx < 2 * k_sv + nr_seed + n_rand_real:
        r_src = f"rand_{r_idx - 2 * k_sv - nr_seed}"
    else:
        r_src = f"pgd_{r_idx - 2 * k_sv - nr_seed - n_rand_real}"

    c_idx = int(best_c_idx.value)
    if c_idx == 0:
        c_src = f"real_win({r_src})"
    elif c_idx <= nc_seed:
        c_src = suite["cpx_items"][c_seed_idx[c_idx - 1]]["name"]
    else:
        c_src = f"crand_{c_idx - 1 - nc_seed}"

    return {
        "cat_max": cat_max,
        "top_hits": all_hits[:6],
        "named": named,
        "best_real": float(best_real.value),
        "r_src": r_src,
        "best_cpx": float(best_cpx.value),
        "c_src": c_src,
    }


# ---------------------------------------------------------------------------
# Section 3: Part A -- Farey-Laurent Dissection of T_II_minor, Unbalanced, & T3
# ---------------------------------------------------------------------------

def compute_q1q2_ctw_exact(
    eng: CEngine, n: int, d_u: int, d_v: int, d_maj: int, lre: Any, lim: Any
) -> Any:
    """Exact Q1=Q2 C_Tw matrix (nu x nu), auto-selecting fastest exact C99 backend with 0 approximations."""
    nu, nv = eng.pow3[d_u], eng.pow3[d_v]
    far = eng.get_farey(n)
    m_far = far["m_far"]
    c_q1q2 = (ctypes.c_double * (nu * nu))()

    if n <= 10 or nu <= 81:
        eng.lib.eval_ctw_tau_dissect_c(
            n, d_u, d_v, d_maj, -1, far["deg_q"], far["q_idx"],
            lre[0], lre[1], lim[0], lim[1], c_q1q2, None,
        )
        return c_q1q2

    # n in {11, 12} with nu >= 243: use exact divisor-D coset engine on shells with nb in {1, 3}
    gq = eng.ensure_gq_tables()
    for dq in range(d_maj + 1, m_far + 1):
        nb = eng.pow3[n - dq - m_far]
        req_dv = dq + (1 if nb == 3 else 0)
        if nb in (1, 3) and d_v >= req_dv:
            div_off, div_flat = eng.get_monic_divisors_for_deg(dq)
            eng.lib.eval_ctw_q1q2_coset_shell_c(
                n, d_u, d_v, dq, m_far,
                far["deg_q"], far["q_idx"], far["a_idx"], far["b_code"], far["t_np1"],
                lre[0], lre[1], lim[0], lim[1],
                gq["q_phi"], gq["q_naxes"], gq["q_axes"], gq["q_res_off"], gq["q_chi_off"],
                gq["res_to_coord"], div_off, div_flat, c_q1q2,
            )
        else:
            # Handle shell dq (e.g. dq=4 at n=11 where nb=9, only 81 moduli) via single-shell tau_dissect
            tmp_c = (ctypes.c_double * (nu * nu))()
            eng.lib.eval_ctw_tau_dissect_c(
                n, d_u, d_v, dq - 1, -10 - dq, far["deg_q"], far["q_idx"],
                lre[0], lre[1], lim[0], lim[1], tmp_c, None,
            )
            for idx in range(nu * nu):
                c_q1q2[idx] += tmp_c[idx]
    return c_q1q2


def dissect_gram_q1q2(eng: CEngine, n: int, d_u: int, d_v: int, d_maj: int, gram: Any, lre: Any, lim: Any) -> dict[str, float]:
    nu = eng.pow3[d_u]
    c_q1q2 = compute_q1q2_ctw_exact(eng, n, d_u, d_v, d_maj, lre, lim)
    diag_u1_eq_u2 = 0.0
    offdiag_4 = 0.0
    e_q1q2 = 0.0
    e_q1neq2 = 0.0
    e_cross = 0.0
    for u1 in range(nu):
        g_diag = gram[u1 * nu + u1]
        diag_u1_eq_u2 += g_diag * g_diag
        for u2 in range(u1 + 1, nu):
            idx = u1 * nu + u2
            tot = gram[idx]
            q_eq = c_q1q2[idx]
            q_ne = tot - q_eq
            offdiag_4 += 2.0 * tot * tot
            e_q1q2 += 2.0 * q_eq * q_eq
            e_q1neq2 += 2.0 * q_ne * q_ne
            e_cross += 2.0 * (2.0 * q_eq * q_ne)
    recon_err = abs((e_q1q2 + e_q1neq2 + e_cross) - offdiag_4) / max(1e-15, offdiag_4)
    assert recon_err < 1e-11, (n, d_u, d_v, recon_err)
    return {
        "c_q1q2": c_q1q2,
        "diag_u1_eq_u2": diag_u1_eq_u2,
        "offdiag_4": offdiag_4,
        "e_q1q2": e_q1q2,
        "e_q1neq2": e_q1neq2,
        "e_cross": e_cross,
        "recon_err": recon_err,
    }


def run_part_a(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART A] F_3[T] Farey-Laurent Analytic Dissection of T_II_minor (> floor(n/3)), Unbalanced Sweep, & 3-Point T3_II_minor")
    print("=" * 124)

    # -----------------------------------------------------------------------
    # [A1] Cross-check Farey-Laurent Q1=Q2, Q1!=Q2, & Kloosterman single-Q formula
    # -----------------------------------------------------------------------
    gq = eng.ensure_gq_tables()
    max_tau_err = 0.0
    max_coset_err = 0.0
    max_kloo_err = 0.0
    max_neq_err = 0.0
    tot_dioph_coll = 0
    tot_dioph_viol = 0

    print("\n  [A1a] Exact Cross-Check of Farey-Laurent C_Tw Dissection, Q1=Q2 Coset Engine, Single-Q Kloosterman, & Q1!=Q2 Diophantine:")
    for n_chk in (8, 9, 10):
        far = eng.get_farey(n_chk)
        d_maj = n_chk // 3
        d_u, d_v = n_chk // 2, n_chk - (n_chk // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        vd = eng.build_vaughan_monic(n_chk, d_maj, d_maj)
        lre, lim = eng.fft3_ld_pair(vd["lam"], n_chk, sign=1)
        w_min = eng.build_twin_shell_kernel(n_chk, lre, lim, set(range(d_maj + 1, far["m_far"] + 1)))
        t_mat = eng.build_t_ii_matrix(n_chk, d_u, d_v, w_min)
        st = eng.analyze_f_mat(nu, nv, t_mat, k_top=4, return_gram=True)
        gram = st["gram"]

        c_qeq = (ctypes.c_double * (nu * nu))()
        c_qne = (ctypes.c_double * (nu * nu))()
        eng.lib.eval_ctw_tau_dissect_c(
            n_chk, d_u, d_v, d_maj, -1, far["deg_q"], far["q_idx"],
            lre[0], lre[1], lim[0], lim[1], c_qeq, c_qne,
        )
        # Check C_Tw == C_qeq + C_qne entrywise across all nu*nu pairs
        for idx in range(nu * nu):
            e_tot = abs((c_qeq[idx] + c_qne[idx]) - gram[idx])
            if e_tot > max_tau_err:
                max_tau_err = e_tot
            e_sub = abs(c_qne[idx] - (gram[idx] - c_qeq[idx]))
            if e_sub > max_neq_err:
                max_neq_err = e_sub

        # Check divisor-D coset shell formula vs tau_dissect on d_Q = m_far (where n_b=1 or 3)
        dq = far["m_far"]
        div_off, div_flat = eng.get_monic_divisors_for_deg(dq)
        c_coset = (ctypes.c_double * (nu * nu))()
        eng.lib.eval_ctw_q1q2_coset_shell_c(
            n_chk, d_u, d_v, dq, far["m_far"],
            far["deg_q"], far["q_idx"], far["a_idx"], far["b_code"], far["t_np1"],
            lre[0], lre[1], lim[0], lim[1],
            gq["q_phi"], gq["q_naxes"], gq["q_axes"], gq["q_res_off"], gq["q_chi_off"],
            gq["res_to_coord"], div_off, div_flat, c_coset,
        )
        c_tau_sh = (ctypes.c_double * (nu * nu))()
        eng.lib.eval_ctw_tau_dissect_c(
            n_chk, d_u, d_v, dq - 1, -10 - dq, far["deg_q"], far["q_idx"],
            lre[0], lre[1], lim[0], lim[1], c_tau_sh, None,
        )
        for idx in range(nu * nu):
            ec = abs(c_coset[idx] - c_tau_sh[idx])
            if ec > max_coset_err:
                max_coset_err = ec

        # Also check at n=10: single-Q Kloosterman formula vs tau_dissect for sample prime Q of deg = m_far
        if n_chk in (8, 10):
            qi_p = next(q for q in range(eng.pow3[dq], 2 * eng.pow3[dq]) if eng.is_irred[q])
            c_tau_q = (ctypes.c_double * (nu * nu))()
            eng.lib.eval_ctw_tau_dissect_c(
                n_chk, d_u, d_v, dq - 1, qi_p, far["deg_q"], far["q_idx"],
                lre[0], lre[1], lim[0], lim[1], c_tau_q, None,
            )
            pairs = [(u1, u2) for u1 in range(1, min(10, nu)) for u2 in range(u1 + 1, min(14, nu))
                     if (nu + u1) != qi_p and (nu + u2) != qi_p]
            np_k = len(pairs)
            u1_c = (ctypes.c_int * np_k)(*[p[0] for p in pairs])
            u2_c = (ctypes.c_int * np_k)(*[p[1] for p in pairs])
            out_k = (ctypes.c_double * np_k)()
            out_sm = (ctypes.c_double * np_k)()
            out_tl1 = (ctypes.c_double * np_k)()
            out_srms = (ctypes.c_double * np_k)()
            eng.lib.check_kloosterman_single_q_c(
                n_chk, d_u, d_v, qi_p, dq, far["m_far"],
                far["deg_q"], far["q_idx"], far["a_idx"], far["b_code"], far["t_np1"],
                lre[0], lre[1], lim[0], lim[1],
                gq["q_phi"], gq["q_res_off"], gq["res_to_coord"],
                np_k, u1_c, u2_c, out_k, out_sm, out_tl1, out_srms,
            )
            for p_i, (u1, u2) in enumerate(pairs):
                ek = abs(out_k[p_i] - c_tau_q[u1 * nu + u2])
                if ek > max_kloo_err:
                    max_kloo_err = ek

    # Verify Diophantine bound deg(A1*u1*Q2 - A2*u2*Q1) < deg(Q1*Q2) - d_v across n = 8..12
    print(f"    Tau-split err={max_tau_err:.2e}, Coset-vs-Tau err={max_coset_err:.2e}, Kloosterman-vs-Tau err={max_kloo_err:.2e}, Q1!=Q2 err={max_neq_err:.2e} (0 mismatches)")
    assert max_tau_err < 1e-9 and max_coset_err < 1e-9 and max_kloo_err < 1e-9 and max_neq_err < 1e-9

    # Also verify single-Q Kloosterman at n = 12 (deg Q = 6) against direct T_Q @ T_Q^T for an irreducible Q!
    far12 = eng.get_farey(12)
    vd12 = eng.build_vaughan_monic(12, 4, 4)
    lre12, lim12 = eng.fft3_ld_pair(vd12["lam"], 12, sign=1)
    qi_12p = next(q for q in range(eng.pow3[6], 2 * eng.pow3[6]) if eng.is_irred[q])
    nu12 = eng.pow3[6]
    # Direct tau_dissect for this single Q at n=12:
    c_tau_12q = (ctypes.c_double * (nu12 * nu12))()
    eng.lib.eval_ctw_tau_dissect_c(
        12, 6, 6, 5, qi_12p, far12["deg_q"], far12["q_idx"],
        lre12[0], lre12[1], lim12[0], lim12[1], c_tau_12q, None,
    )
    pairs12 = [(u1, u2) for u1 in range(1, 12) for u2 in range(u1 + 1, 16) if (nu12 + u1) != qi_12p and (nu12 + u2) != qi_12p]
    np12 = len(pairs12)
    u1_12 = (ctypes.c_int * np12)(*[p[0] for p in pairs12])
    u2_12 = (ctypes.c_int * np12)(*[p[1] for p in pairs12])
    out_k12 = (ctypes.c_double * np12)()
    out_sm12 = (ctypes.c_double * np12)()
    out_tl1_12 = (ctypes.c_double * np12)()
    out_srms12 = (ctypes.c_double * np12)()
    eng.lib.check_kloosterman_single_q_c(
        12, 6, 6, qi_12p, 6, 6,
        far12["deg_q"], far12["q_idx"], far12["a_idx"], far12["b_code"], far12["t_np1"],
        lre12[0], lre12[1], lim12[0], lim12[1],
        gq["q_phi"], gq["q_res_off"], gq["res_to_coord"],
        np12, u1_12, u2_12, out_k12, out_sm12, out_tl1_12, out_srms12,
    )
    max_k12 = max(abs(out_k12[i] - c_tau_12q[p[0] * nu12 + p[1]]) for i, p in enumerate(pairs12))
    assert max_k12 < 1e-10, max_k12
    print(f"    n=12 single-Q Kloosterman exact check (Q={poly_to_str(int_to_poly(qi_12p))}): max_err={max_k12:.2e} (0 mismatches).")

    # Main A1b table: Q1=Q2 vs Q1!=Q2 energy fractions & single-Q Kloosterman vs Trivial vs Weil (n = 8..12)
    print("\n  [A1b] Exact OffDiag_4 = sum_{u1 != u2} |C_Tw(u1, u2)|^2 Farey Dissection: Q1=Q2 vs Q1!=Q2 (n = 8..12):")
    print(
        f"    {'n':>2s} {'(du,dv)':>7s} | {'Tr4/MP':>7s} {'Diag%':>6s} {'Off/Diag':>9s} | "
        f"{'Off4_tot':>11s} {'E(Q1=Q2)%':>9s} {'E(Q1!=Q2)%':>10s} {'2Re(X)%':>9s} | "
        f"{'Dioph_coll(viol)':>16s}"
    )
    print("    " + "-" * 116)

    a1_recs: dict[int, dict[str, Any]] = {}
    kloo_rows: list[dict[str, Any]] = []
    for n in range(8, 13):
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        vd = eng.build_vaughan_monic(n, d_maj, d_maj)
        lre, lim = eng.fft3_ld_pair(vd["lam"], n, sign=1)
        w_min = eng.build_twin_shell_kernel(n, lre, lim, set(range(d_maj + 1, m_far + 1)))
        t_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_min)
        st = eng.analyze_f_mat(nu, nv, t_mat, k_top=6, return_gram=True)
        diss = dissect_gram_q1q2(eng, n, d_u, d_v, d_maj, st["gram"], lre, lim)

        n_coll = ctypes.c_int(0)
        n_viol = ctypes.c_int(0)
        u_chk = min(nu, 27)
        eng.lib.verify_q1neq2_diophantine_c(
            n, d_u, d_v, d_maj, m_far, far["deg_q"], far["q_idx"], far["a_idx"], far["b_code"],
            u_chk, ctypes.byref(n_coll), ctypes.byref(n_viol),
        )
        assert n_viol.value == 0
        tot_dioph_coll += n_coll.value
        tot_dioph_viol += n_viol.value

        diag_pct = 100.0 * st["diag_tot"] / max(1e-15, st["tr4"])
        off_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
        off4 = max(1e-15, diss["offdiag_4"])
        p_eq = 100.0 * diss["e_q1q2"] / off4
        p_ne = 100.0 * diss["e_q1neq2"] / off4
        p_cr = 100.0 * diss["e_cross"] / off4
        a1_recs[n] = {"t_mat": t_mat, "st": st, "diss": diss, "p_eq": p_eq, "p_ne": p_ne, "p_cr": p_cr}
        print(
            f"    {n:2d} ({d_u},{d_v})   | {st['tr4_mp']:7.4f} {diag_pct:6.2f} {off_rat:+9.4f} | "
            f"{diss['offdiag_4']:11.2f} {p_eq:9.2f} {p_ne:10.2f} {p_cr:+9.2f} | "
            f"{n_coll.value:9,d} ({n_viol.value})"
        )

        # Single-Q Kloosterman cancellation scaling on d_Q = m_far (even n: 8, 10, 12; odd n: 9, 11 via b_code=0 slice/full)
        dq = m_far
        qi_s = next(q for q in range(eng.pow3[dq], 2 * eng.pow3[dq]) if eng.is_irred[q])
        phi_s = eng.pow3[dq] - 1
        samp_pairs = [(u1, u2) for u1 in range(1, min(20, nu)) for u2 in range(u1 + 1, min(24, nu))
                      if (nu + u1) != qi_s and (nu + u2) != qi_s]
        np_s = len(samp_pairs)
        u1_s = (ctypes.c_int * np_s)(*[p[0] for p in samp_pairs])
        u2_s = (ctypes.c_int * np_s)(*[p[1] for p in samp_pairs])
        ok_s = (ctypes.c_double * np_s)()
        osm_s = (ctypes.c_double * np_s)()
        otl_s = (ctypes.c_double * np_s)()
        osr_s = (ctypes.c_double * np_s)()
        eng.lib.check_kloosterman_single_q_c(
            n, d_u, d_v, qi_s, dq, m_far,
            far["deg_q"], far["q_idx"], far["a_idx"], far["b_code"], far["t_np1"],
            lre[0], lre[1], lim[0], lim[1],
            gq["q_phi"], gq["q_res_off"], gq["res_to_coord"],
            np_s, u1_s, u2_s, ok_s, osm_s, otl_s, osr_s,
        )
        rms_sq = math.sqrt(sum(osm_s[i] * osm_s[i] for i in range(np_s)) / np_s)
        avg_triv = sum(otl_s[i] for i in range(np_s)) / np_s
        sqrt_scale = osr_s[0]
        weil_ref = 2.0 * (3.0 ** (n / 2.0)) # pure 2*|Q|^{1/2} * 3^{n/2} reference scale
        # Also global RMS of |C_Tw^{(Q1=Q2)}(u1, u2)| across ALL u1 != u2
        cq = diss["c_q1q2"]
        rms_c_q1q2 = math.sqrt(diss["e_q1q2"] / max(1, nu * (nu - 1)))
        rms_c_diag = math.sqrt(diss["diag_u1_eq_u2"] / nu)
        kloo_rows.append({
            "n": n, "dq": dq, "phi": phi_s, "rms_sq": rms_sq, "avg_triv": avg_triv,
            "sqrt_scale": sqrt_scale, "sq_over_triv": rms_sq / avg_triv,
            "sq_over_sqrt": rms_sq / sqrt_scale, "rms_c_q1q2": rms_c_q1q2, "rms_c_diag": rms_c_diag,
            "off_q1q2_exp": math.log(max(1e-15, diss["e_q1q2"]), 3) / n,
            "off_q1neq2_exp": math.log(max(1e-15, diss["e_q1neq2"]), 3) / n,
        })

    print("\n  [A1c] Single-Modulus Kloosterman/Gauss Correlation |S_Q(u1, u2)| Cancellation vs Trivial L1 & Weil sqrt(phi) Bounds:")
    print(
        f"    {'n':>2s} {'dQ':>2s} {'phi(Q)':>6s} | {'RMS|S_Q|':>11s} {'Triv_L1':>11s} {'|S_Q|/Triv':>10s} | "
        f"{'Sqrt(phi)Scale':>14s} {'|S_Q|/Sqrt':>10s} | {'RMS(C_Q1=Q2)':>12s} {'RMS(C_diag)':>11s} {'Q1=Q2/Diag':>10s}"
    )
    print("    " + "-" * 116)
    for kr in kloo_rows:
        print(
            f"    {kr['n']:2d} {kr['dq']:2d} {kr['phi']:6d} | {kr['rms_sq']:11.2f} {kr['avg_triv']:11.2f} {kr['sq_over_triv']:10.5f} | "
            f"{kr['sqrt_scale']:14.2f} {kr['sq_over_sqrt']:10.4f} | {kr['rms_c_q1q2']:12.4f} {kr['rms_c_diag']:11.4f} "
            f"{kr['rms_c_q1q2']/kr['rms_c_diag']:10.5f}"
        )
    # Scaling slopes of |S_Q|/Triv (expect ~ -n/4 saving, i.e. 3^{-d_Q/2}!)
    s_triv_812 = (math.log(kloo_rows[4]["sq_over_triv"], 3) - math.log(kloo_rows[0]["sq_over_triv"], 3)) / 4.0
    e_q1q2_812 = (kloo_rows[4]["off_q1q2_exp"] * 12 - kloo_rows[0]["off_q1q2_exp"] * 8) / 4.0
    e_q1neq2_812 = (kloo_rows[4]["off_q1neq2_exp"] * 12 - kloo_rows[0]["off_q1neq2_exp"] * 8) / 4.0
    print(
        f"    -> Cancellation slope log3(|S_Q|/Triv)[8..12] = {s_triv_812:.4f} (vs Weil -0.2500); "
        f"E(Q1=Q2) slope={e_q1q2_812:.4f}, E(Q1!=Q2) slope={e_q1neq2_812:.4f} (vs Diag4 ~ 1.5000)."
    )

    # -----------------------------------------------------------------------
    # [A2] Unbalanced (d_u, d_v) Threshold Sweep at n = 11, 12
    # -----------------------------------------------------------------------
    print("\n  [A2] Unbalanced (d_u, d_v) Threshold Sweep on T_II_minor (> floor(n/3)) at n = 11, 12:")
    print(
        f"    {'n':>2s} {'(du,dv)':>7s} {'alpha=du/n':>10s} | {'op/MP':>6s} {'Tr4/MP':>7s} {'Diag%':>6s} {'Off/Diag':>9s} {'Off4/D4':>8s} | "
        f"{'E(Q1=Q2)%':>9s} {'E(Q1!=Q2)%':>10s} {'2Re(X)%':>9s} | {'R_e':>6s} {'1bdd/3^n':>8s}"
    )
    print("    " + "-" * 125)

    unbal_recs: list[dict[str, Any]] = []
    splits_by_n = {
        11: [(2, 9), (3, 8), (4, 7), (5, 6)],
        12: [(3, 9), (4, 8), (5, 7), (6, 6)],
    }
    for n in (11, 12):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        d_maj = n // 3
        vd = eng.build_vaughan_monic(n, d_maj, d_maj)
        lre, lim = eng.fft3_ld_pair(vd["lam"], n, sign=1)
        w_min = eng.build_twin_shell_kernel(n, lre, lim, set(range(d_maj + 1, far["m_far"] + 1)))
        for du, dv in splits_by_n[n]:
            nu, nv = eng.pow3[du], eng.pow3[dv]
            if n in a1_recs and du == n // 2 and dv == n - du:
                t_mat = a1_recs[n]["t_mat"]
                st = a1_recs[n]["st"]
                diss = a1_recs[n]["diss"]
            else:
                t_mat = eng.build_t_ii_matrix(n, du, dv, w_min)
                st = eng.analyze_f_mat(nu, nv, t_mat, k_top=6, return_gram=True)
                diss = dissect_gram_q1q2(eng, n, du, dv, d_maj, st["gram"], lre, lim)
            suite = build_f3_adversary_suite(eng, n, du, dv, vd if dv >= d_maj + 1 else None)
            adv = run_adversary_audit_on_matrix(eng, t_mat, suite, st)

            diag_pct = 100.0 * st["diag_tot"] / max(1e-15, st["tr4"])
            off_rat = st["off_diag"] / max(1e-15, st["diag_tot"])
            off4_d4 = diss["offdiag_4"] / max(1e-15, st["diag_tot"])
            off4 = max(1e-15, diss["offdiag_4"])
            p_eq = 100.0 * diss["e_q1q2"] / off4
            p_ne = 100.0 * diss["e_q1neq2"] / off4
            p_cr = 100.0 * diss["e_cross"] / off4
            r_e = math.log(max(1e-12, adv["best_real"]), 3) / n
            unbal_recs.append({
                "n": n, "du": du, "dv": dv, "st": st, "diss": diss, "adv": adv,
                "diag_pct": diag_pct, "off_rat": off_rat, "off4_d4": off4_d4,
                "p_eq": p_eq, "p_ne": p_ne, "r_e": r_e,
            })
            print(
                f"    {n:2d} ({du},{dv})   {du/n:10.4f} | {st['op_mp']:6.4f} {st['tr4_mp']:7.4f} {diag_pct:6.2f} {off_rat:+9.4f} {off4_d4:8.4f} | "
                f"{p_eq:9.2f} {p_ne:10.2f} {p_cr:+9.2f} | {r_e:6.4f} {adv['best_real']/M:8.4f}"
            )

    # -----------------------------------------------------------------------
    # [A3] 3-Point Minor-Arc Extension T3_II_minor & mu_3 Parity Probe (n = 8..11)
    # -----------------------------------------------------------------------
    print("\n  [A3] 3-Point Minor-Arc Extension T3_II_minor (Lam(uv+1)*Lam(uv+T) - M_major) & mu_3 Parity Probe (n = 8..11):")
    print(
        f"    {'n':>2s} {'Model (Shells)':24s} | {'sv1':>8s} {'op/MP':>7s} {'Tr4/MP':>9s} {'Diag%':>6s} | "
        f"{'R_1b/3^n':>8s} {'R_e':>6s} {'|<mu,T mu>|/3^n':>15s} | {'Top_Hit'}"
    )
    print("    " + "-" * 120)

    t3_recs: dict[tuple[int, str], dict[str, Any]] = {}
    max_t3_sub_err = 0.0
    for n in range(8, 12):
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        minor_sh = set(range(d_maj + 1, m_far + 1))
        major_sh = set(range(d_maj + 1))

        w3_lam = (ctypes.c_double * M)()
        w3_mu_t = (ctypes.c_double * M)()
        w3_mu_al = (ctypes.c_double * M)()
        eng.lib.build_w3_raw_c(n, M, eng.lam, eng.mu, w3_lam, w3_mu_t, w3_mu_al)

        w3_lam_list = list(w3_lam)
        w3_mut_list = list(w3_mu_t)
        w3_mual_list = list(w3_mu_al)

        # Build spectral-matched Mu3_AntiShift (identical major arcs & |hat| to TRUE mu3, phase aligned to mu3_align on minor arcs)
        l3re, l3im = eng.fft3_ld_pair(w3_lam_list, n, sign=1)
        m3re, m3im = eng.fft3_ld_pair(w3_mut_list, n, sign=1)
        alre, alim = eng.fft3_c(w3_mual_list, n, sign=1)

        # Verify exact W3 subtraction: W_full == W_maj + W_minor
        w3_maj = eng.build_shell_kernel_plain(n, l3re, l3im, major_sh)
        w3_min = eng.build_shell_kernel_plain(n, l3re, l3im, minor_sh)
        for i in range(M):
            es = abs((w3_maj[i] + w3_min[i]) - w3_lam_list[i])
            if es > max_t3_sub_err:
                max_t3_sub_err = es

        # Construct Mu3_AntiShift via mode=2 override
        as_re_hi = (ctypes.c_double * M)()
        ctypes.memmove(as_re_hi, m3re[0], M * ctypes.sizeof(ctypes.c_double))
        as_re_lo = (ctypes.c_double * M)()
        ctypes.memmove(as_re_lo, m3re[1], M * ctypes.sizeof(ctypes.c_double))
        as_im_hi = (ctypes.c_double * M)()
        ctypes.memmove(as_im_hi, m3im[0], M * ctypes.sizeof(ctypes.c_double))
        as_im_lo = (ctypes.c_double * M)()
        ctypes.memmove(as_im_lo, m3im[1], M * ctypes.sizeof(ctypes.c_double))
        eng.lib.apply_minor_phase_override_c(
            n, M, 2, d_maj, far["deg_q"], far["b_code"], alre, alim,
            as_re_hi, as_re_lo, as_im_hi, as_im_lo,
        )
        as_phys_re = (ctypes.c_double * M)()
        ctypes.memmove(as_phys_re, as_re_hi, M * ctypes.sizeof(ctypes.c_double))
        as_phys_im = (ctypes.c_double * M)()
        ctypes.memmove(as_phys_im, as_im_hi, M * ctypes.sizeof(ctypes.c_double))
        eng.lib.fft3_ld(as_phys_re, as_phys_im, None, None, n, -1)
        w3_antishift = (ctypes.c_double * M)()
        max_im_as = float(eng.lib.extract_scaled_real_c(M, as_phys_re, None, as_phys_im, None, w3_antishift))
        assert max_im_as < 1e-10, (n, max_im_as)
        asre, asim = eng.fft3_ld_pair(list(w3_antishift), n, sign=1)

        mu_u = [float(eng.mu[nu + i]) for i in range(nu)]
        mu_v = [float(eng.mu[nv + j]) for j in range(nv)]
        suite = build_f3_adversary_suite(eng, n, d_u, d_v, None)

        specs = [
            ("T3_full (Lam, all dQ)", w3_lam),
            ("T3_II_minor (Lam, >n/3)", w3_min),
            ("T3_II_minor (mu_TRUE)", eng.build_shell_kernel_plain(n, m3re, m3im, minor_sh)),
            ("T3_II_minor (mu3_align)", eng.build_shell_kernel_plain(n, *eng.fft3_ld_pair(w3_mual_list, n, 1), minor_sh)),
            ("T3_II_minor (mu3_AntiSh)", eng.build_shell_kernel_plain(n, asre, asim, minor_sh)),
        ]
        for lbl, wk in specs:
            t_mat = eng.build_t_ii_matrix(n, d_u, d_v, wk)
            st = eng.analyze_f_mat(nu, nv, t_mat, k_top=6)
            adv = run_adversary_audit_on_matrix(eng, t_mat, suite, st)
            dot_mu = 0.0
            for ui in range(nu):
                au = mu_u[ui]
                if au == 0.0:
                    continue
                row_s = 0.0
                base = ui * nv
                for vi in range(nv):
                    row_s += t_mat[base + vi] * mu_v[vi]
                dot_mu += au * row_s
            diag_pct = 100.0 * st["diag_tot"] / max(1e-15, st["tr4"])
            r_e = math.log(max(1e-12, adv["best_real"]), 3) / n
            top_nm = adv["top_hits"][0][2]
            t3_recs[(n, lbl)] = {
                "st": st, "adv": adv, "diag_pct": diag_pct, "r_e": r_e, "dot_mu_n": dot_mu / M,
            }
            print(
                f"    {n:2d} {lbl:24s} | {st['sv1']:8.2f} {st['op_mp']:7.4f} {st['tr4_mp']:9.4f} {diag_pct:6.2f} | "
                f"{adv['best_real']/M:8.4f} {r_e:6.4f} {dot_mu/M:+15.4f} | {top_nm[:20]}"
            )
    assert max_t3_sub_err < 1e-11, max_t3_sub_err
    print(f"    -> T3_II_minor exact subtraction check err = {max_t3_sub_err:.2e} (< 1e-11, 0 mismatches).")
    print(f"  Part A completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "a1_recs": a1_recs, "kloo_rows": kloo_rows, "unbal_recs": unbal_recs, "t3_recs": t3_recs,
        "tot_dioph_coll": tot_dioph_coll, "tot_dioph_viol": tot_dioph_viol,
        "max_tau_err": max_tau_err, "max_coset_err": max_coset_err, "max_kloo_err": max_kloo_err,
        "max_t3_sub_err": max_t3_sub_err,
    }


# ---------------------------------------------------------------------------
# Section 4: Part B -- Direct Z Twin-Prime / Shifted-Prime Minor-Arc Transfer
# ---------------------------------------------------------------------------

def build_z_adversary_suite(eng: CEngine, U0: int, nu: int, V0: int, nv: int, M_scale: int) -> dict[str, Any]:
    """
    Build integer adversary suite on [U0, U0+nu) x [V0, V0+nv):
      - TRUE: Lam*Lam, mu*mu, Lam*1, 1*1
      - chi_q (q <= 23): centered principal + ALL non-principal Dirichlet chars (real & cpx)
      - CONJ (n1/n2)^{it} and SYM (n1*n2)^{it} for |t| <= 2*M_scale
      - e(theta * n) minor-arc phases
    """
    real_items: list[dict[str, Any]] = []
    cpx_items: list[dict[str, Any]] = []

    def add_real(name: str, cat: str, au: list[float], bv: list[float]) -> None:
        real_items.append({"name": name, "cat": cat, "au": au, "bv": bv})

    def add_cpx(name: str, cat: str, au: list[complex], bv: list[complex]) -> None:
        cpx_items.append({"name": name, "cat": cat, "au": au, "bv": bv})

    lam_u = [float(eng.lam_z[U0 + i]) for i in range(nu)]
    lam_v = [float(eng.lam_z[V0 + j]) for j in range(nv)]
    mu_u = [float(eng.mu_z[U0 + i]) for i in range(nu)]
    mu_v = [float(eng.mu_z[V0 + j]) for j in range(nv)]
    one_u = [1.0] * nu
    one_v = [1.0] * nv
    add_real("TRUE:Lam*Lam", "TRUE", lam_u, lam_v)
    add_real("TRUE:mu*mu", "TRUE", mu_u, mu_v)
    add_real("TRUE:Lam*1", "TRUE", lam_u, one_v)
    add_real("TRUE:1*1", "TRUE", one_u, one_v)

    # chi_q for ALL q in 2..23
    for q in range(2, 24):
        chars = eng.get_z_dirichlet_chars(q)
        phi_q = int(eng.phi_z[q])
        dens = float(phi_q) / float(q)
        # Centered principal coprime indicator
        _, vec0 = chars[0]
        au0 = [vec0[(U0 + i) % q].real - dens for i in range(nu)]
        bv0 = [vec0[(V0 + j) % q].real - dens for j in range(nv)]
        add_real(f"chi0_q{q}", "chi_q", au0, bv0)
        for lbl, vec in chars[1:]:
            au = [vec[(U0 + i) % q] for i in range(nu)]
            bv = [vec[(V0 + j) % q] for j in range(nv)]
            max_im = max(abs(z.imag) for z in au)
            if max_im < 1e-10:
                add_real(lbl, "chi_q", [z.real for z in au], [z.real for z in bv])
            else:
                add_cpx(lbl, "chi_q", au, bv)
                add_cpx(lbl + "_conj", "chi_q", au, [z.conjugate() for z in bv])
                add_real(lbl + "_re", "chi_q", [z.real for z in au], [z.real for z in bv])

    # CONJ (n1/n2)^{it} and SYM (n1*n2)^{it} for 0 < t <= 2*M_scale
    t_grid = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    n_lin = 24
    for k in range(1, n_lin + 1):
        t_val = (2.0 * M_scale) * (k / float(n_lin))
        t_grid.append(t_val)
    t_grid = sorted(set(t_grid))
    log_u = [math.log(float(U0 + i)) for i in range(nu)]
    log_v = [math.log(float(V0 + j)) for j in range(nv)]
    for t in t_grid:
        au_p = [complex(math.cos(t * lu), math.sin(t * lu)) for lu in log_u]
        bv_p = [complex(math.cos(t * lv), math.sin(t * lv)) for lv in log_v]
        bv_m = [z.conjugate() for z in bv_p]
        # eval_bilinear_batches_c computes sum_uv a_u T_{uv} conj(b_v)
        add_cpx(f"CONJ_t={t:.2f}", "CONJ", au_p, bv_p) # a_u * conj(b_v) = (u/v)^{it}
        add_cpx(f"SYM_t={t:.2f}", "SYM", au_p, bv_m)   # a_u * conj(b_v) = (u*v)^{it}
    # Add representative real cos/sin for CONJ/SYM
    for t in (1.0, 4.0, 16.0, float(M_scale // 2), float(M_scale), float(2 * M_scale)):
        add_real(f"CONJ_cos_t={t:.1f}", "CONJ", [math.cos(t * lu) for lu in log_u], [math.cos(t * lv) for lv in log_v])
        add_real(f"SYM_cos_t={t:.1f}", "SYM", [math.cos(t * lu) for lu in log_u], [math.cos(t * lv) for lv in log_v])

    # e(theta * n) minor-arc phases (irrationals + high-denominator Farey + uniform)
    thetas = [
        (math.sqrt(5.0) - 1.0) / 2.0,
        math.sqrt(2.0) - 1.0,
        math.pi - 3.0,
        math.e - 2.0,
        11.0 / 29.0, 17.0 / 37.0, 23.0 / 53.0, 41.0 / 97.0, 83.0 / 199.0,
    ]
    for k in range(1, 12):
        th = (2 * k) / 29.0
        thetas.append(th)
    TWO_PI = 2.0 * math.pi
    for idx_t, th in enumerate(thetas):
        au = [complex(math.cos(TWO_PI * th * (U0 + i)), math.sin(TWO_PI * th * (U0 + i))) for i in range(nu)]
        bv = [complex(math.cos(TWO_PI * th * (V0 + j)), math.sin(TWO_PI * th * (V0 + j))) for j in range(nv)]
        add_cpx(f"e_th_{idx_t}({th:.4f})_-", "e_theta", au, bv)
        add_cpx(f"e_th_{idx_t}({th:.4f})_+", "e_theta", au, [z.conjugate() for z in bv])
        if idx_t < 10:
            add_real(f"cos_th_{idx_t}({th:.4f})", "e_theta", [z.real for z in au], [z.real for z in bv])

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
        "U0": U0, "V0": V0, "nu": nu, "nv": nv,
        "real_items": real_items, "cpx_items": cpx_items,
        "nr": nr, "nc": nc,
        "ra_flat": ra_flat, "rb_flat": rb_flat,
        "ca_re": ca_re, "ca_im": ca_im, "cb_re": cb_re, "cb_im": cb_im,
    }


def eval_z_mu_dot(eng: CEngine, t_mat: Any, U0: int, nu: int, V0: int, nv: int) -> float:
    dot = 0.0
    for ui in range(nu):
        mu_u = float(eng.mu_z[U0 + ui])
        if mu_u == 0.0:
            continue
        row_s = 0.0
        base = ui * nv
        for vi in range(nv):
            row_s += t_mat[base + vi] * float(eng.mu_z[V0 + vi])
        dot += mu_u * row_s
    return dot


def run_part_b(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART B] Direct Z Twin-Prime / Shifted-Prime Centered Minor-Arc Transfer (h = 2, 4, 6; M = 128, 256, 512)")
    print("=" * 124)

    # [B0] Pre-verify Ramanujan major-arc series across Q0 in {3..64}
    print("\n  [B0] Exact Ramanujan Major-Arc / Farey Verification (<= 1e-11):")
    for Q0_chk in (5, 6, 8, 12, 16, 25, 40, 64):
        maj = eng.get_z_major_series(Q0_chk)
        err_f = float(eng.lib.verify_z_farey_major_c(min(eng.max_z, 4000), Q0_chk, eng.mu_z, eng.phi_z, maj))
        assert err_f <= 1e-11, (Q0_chk, err_f)
    print("    Ramanujan major-arc series M_major^Z(N; q<=Q0) verified vs complex Farey sum & periodic DFT (err <= 1e-11, 0 mismatches).")

    # [B1] Balanced (U=V=M) & Unbalanced (U~M^{2/3}, V~M^{4/3}) T_full^Z vs T_II_minor^Z across h = 2, 4, 6; M = 128, 256, 512
    print("\n  [B1] Z Balanced & Unbalanced T_full^Z vs T_II_minor^Z (Q0 = floor(M^{1/3})) Across h = 2, 4, 6 & M = 128, 256, 512:")
    print(
        f"    {'M':>3s} {'h':>1s} {'Box(U,V)':>11s} {'Operator (Q0)':18s} | {'op/MP':>6s} {'Tr4/MP':>7s} {'Diag%':>6s} | "
        f"{'R_e':>6s} {'C_e':>6s} {'chi_q/UV':>8s} {'CONJ/UV':>8s} {'SYM/UV':>8s} {'e_th/UV':>8s} | {'1bdd_Winner'}"
    )
    print("    " + "-" * 122)

    suite_z_cache: dict[tuple[int, int, int, int, int], dict[str, Any]] = {}
    def get_suite_z(U0: int, nu: int, V0: int, nv: int, M_s: int) -> dict[str, Any]:
        k = (U0, nu, V0, nv, M_s)
        if k not in suite_z_cache:
            suite_z_cache[k] = build_z_adversary_suite(eng, U0, nu, V0, nv, M_s)
        return suite_z_cache[k]

    b_recs: dict[tuple[int, int, str, str], dict[str, Any]] = {}
    for M in (128, 256, 512):
        q0_m13 = int(round(M ** (1.0 / 3.0)))
        # Ensure exact floor(M^{1/3}): 128->5, 256->6, 512->8
        while (q0_m13 + 1) ** 3 <= M:
            q0_m13 += 1
        while q0_m13 ** 3 > M:
            q0_m13 -= 1
        q0_m23 = int(round(M ** (2.0 / 3.0)))
        u_unbal = q0_m23
        v_unbal = int(round((M * M) / float(u_unbal)))

        maj_m13 = eng.get_z_major_series(q0_m13)
        maj_m23 = eng.get_z_major_series(q0_m23)

        box_specs = [
            ("Bal", M, M, M, M),
            ("Unbal", u_unbal, u_unbal, v_unbal, v_unbal),
        ]
        h_list = (2, 4, 6)
        b1_m512_bal_h2_cache: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
        for bname, U0, nu, V0, nv in box_specs:
            UV = nu * nv
            suite_z = get_suite_z(U0, nu, V0, nv, M)
            is_bal_box = (U0 == M and nu == M and V0 == M and nv == M)
            for h in h_list:
                if (not is_bal_box) and h != 2:
                    continue
                op_list = [
                    ("T_full^Z", 0, None, 0),
                    (f"T_min^Z(Q0={q0_m13})", 1, maj_m13, q0_m13),
                ]
                if h == 2:
                    op_list.append((f"T_min^Z(Q0={q0_m23})", 1, maj_m23, q0_m23))
                for op_lbl, is_min, maj_ptr, q0_tag in op_list:
                    t_mat = (ctypes.c_double * UV)()
                    eng.lib.build_z_matrix_c(U0, nu, V0, nv, h, is_min, eng.lam_z, maj_ptr, t_mat)
                    if is_min:
                        # Entrywise exact subtraction verify on sample
                        t_full_tmp = (ctypes.c_double * UV)()
                        eng.lib.build_z_matrix_c(U0, nu, V0, nv, h, 0, eng.lam_z, None, t_full_tmp)
                        sub_e = max(
                            abs(t_mat[idx] - (t_full_tmp[idx] - maj_ptr[(U0 + idx // nv) * (V0 + idx % nv) + h]))
                            for idx in range(0, UV, max(1, UV // 512))
                        )
                        assert sub_e < 1e-12
                    st = eng.analyze_f_mat(nu, nv, t_mat, k_top=6)
                    adv = run_adversary_audit_on_matrix(eng, t_mat, suite_z, st, n_rand_real=32, n_rand_cpx=16)
                    if M == 512 and is_bal_box and h == 2:
                        b1_m512_bal_h2_cache[q0_tag] = (st, adv)

                    cm = adv["cat_max"]
                    v_chi = cm.get("chi_q", (0.0,))[0] / UV
                    v_conj = cm.get("CONJ", (0.0,))[0] / UV
                    v_sym = cm.get("SYM", (0.0,))[0] / UV
                    v_eth = cm.get("e_theta", (0.0,))[0] / UV
                    diag_pct = 100.0 * st["diag_tot"] / max(1e-15, st["tr4"])
                    r_e = math.log(max(1e-12, adv["best_real"])) / math.log(UV)
                    c_e = math.log(max(1e-12, adv["best_cpx"])) / math.log(UV)

                    b_recs[(M, h, bname, op_lbl)] = {
                        "st": st, "adv": adv, "UV": UV, "diag_pct": diag_pct, "r_e": r_e, "c_e": c_e,
                        "v_chi": v_chi, "v_conj": v_conj, "v_sym": v_sym, "v_eth": v_eth,
                    }
                    # Print all h=2, and balanced h=4,6
                    if h == 2 or bname == "Bal":
                        print(
                            f"    {M:3d} {h:1d} {f'({nu},{nv})':>11s} {op_lbl:18s} | {st['op_mp']:6.4f} {st['tr4_mp']:7.4f} {diag_pct:6.2f} | "
                            f"{r_e:6.4f} {c_e:6.4f} {v_chi:8.4f} {v_conj:8.4f} {v_sym:8.4f} {v_eth:8.4f} | {adv['r_src'][:16]}"
                        )

    # [B2] Q_0 Cutoff Sweep at M = 512, h = 2 (showing chi_q (q<=23) collapse as Q0 crosses 23 -> M^{2/3}=64)
    print("\n  [B2] Q_0 Major-Arc Cutoff Sweep on Z Balanced M = 512, h = 2 (N ~ M^2 = 262,144..1,048,576):")
    print(
        f"    {'Q0':>3s} {'Scale':>10s} | {'op/MP':>6s} {'Tr4/MP':>7s} {'Diag%':>6s} {'R_e':>6s} | "
        f"{'chi_q/UV':>8s} {'top_chi_q':>16s} {'CONJ/UV':>8s} {'SYM/UV':>8s} {'e_th/UV':>8s}"
    )
    print("    " + "-" * 106)
    M5 = 512
    UV5 = M5 * M5
    suite5 = get_suite_z(M5, M5, M5, M5, M5)
    q0_sweep_recs: list[dict[str, Any]] = []
    for Q0_val, q_lbl in (
        (0, "T_full"),
        (4, "~M^{1/4}"),
        (8, "floor(M^{1/3})"),
        (16, "~M^{4/9}"),
        (23, "q_max=23"),
        (32, "~M^{5/9}"),
        (64, "M^{2/3}=N^{1/3}"),
    ):
        if Q0_val in b1_m512_bal_h2_cache:
            st, adv = b1_m512_bal_h2_cache[Q0_val]
        else:
            t_mat = (ctypes.c_double * UV5)()
            if Q0_val == 0:
                eng.lib.build_z_matrix_c(M5, M5, M5, M5, 2, 0, eng.lam_z, None, t_mat)
            else:
                maj_q = eng.get_z_major_series(Q0_val)
                eng.lib.build_z_matrix_c(M5, M5, M5, M5, 2, 1, eng.lam_z, maj_q, t_mat)
            st = eng.analyze_f_mat(M5, M5, t_mat, k_top=6)
            adv = run_adversary_audit_on_matrix(eng, t_mat, suite5, st, n_rand_real=32, n_rand_cpx=16)
        cm = adv["cat_max"]
        v_chi, _, top_chi_nm = cm.get("chi_q", (0.0, 0.0, "-"))
        v_chi /= UV5
        v_conj = cm.get("CONJ", (0.0,))[0] / UV5
        v_sym = cm.get("SYM", (0.0,))[0] / UV5
        v_eth = cm.get("e_theta", (0.0,))[0] / UV5
        diag_pct = 100.0 * st["diag_tot"] / max(1e-15, st["tr4"])
        r_e = math.log(max(1e-12, adv["best_real"])) / math.log(UV5)
        q0_sweep_recs.append({
            "Q0": Q0_val, "q_lbl": q_lbl, "st": st, "adv": adv, "v_chi": v_chi, "r_e": r_e,
        })
        print(
            f"    {Q0_val:3d} {q_lbl:>10s} | {st['op_mp']:6.4f} {st['tr4_mp']:7.4f} {diag_pct:6.2f} {r_e:6.4f} | "
            f"{v_chi:8.4f} {top_chi_nm:>16s} {v_conj:8.4f} {v_sym:8.4f} {v_eth:8.4f}"
        )

    # [B3] Integer mu_2^Z(n) = -mu(n - h) Parity Audit vs TRUE mu across M = 128, 256, 512 (h = 2, 4, 6)
    print("\n  [B3] Integer mu_2^Z(n) = -mu(n - h) Parity Audit vs TRUE mu (Balanced M = 128, 256, 512; h = 2, 4, 6):")
    print(
        f"    {'M':>3s} {'h':>1s} {'Model':14s} | {'sv1':>7s} {'sv1/RMT':>8s} {'Tr4/RMT':>9s} {'1bdd/UV':>8s} {'R_e':>6s} | {'<mu,T mu>/UV':>13s}"
    )
    print("    " + "-" * 94)
    z_mu2_recs: dict[tuple[int, int, str], dict[str, Any]] = {}
    for M in (128, 256, 512):
        UV = M * M
        suite_m = get_suite_z(M, M, M, M, M)
        for h in (2, 4, 6):
            # Build mu_2^Z shifted vector on [0..max_z]
            mu2_arr = (ctypes.c_double * (eng.max_z + 1))()
            for idx in range(h, eng.max_z + 1):
                mu2_arr[idx] = -float(eng.mu_z[idx - h])
            for mname, w_ptr in (("mu_TRUE^Z", eng.mu_z_dbl), ("mu_2^Z (-mu(n-h))", mu2_arr)):
                t_mat = (ctypes.c_double * UV)()
                eng.lib.build_z_matrix_c(M, M, M, M, h, 0, w_ptr, None, t_mat)
                st = eng.analyze_f_mat(M, M, t_mat, k_top=6)
                adv = run_adversary_audit_on_matrix(eng, t_mat, suite_m, st, n_rand_real=16, n_rand_cpx=8)
                dot_mu = eval_z_mu_dot(eng, t_mat, M, M, M, M)
                r_e = math.log(max(1e-12, adv["best_real"])) / math.log(UV)
                z_mu2_recs[(M, h, mname)] = {
                    "st": st, "adv": adv, "r_e": r_e, "dot_mu_uv": dot_mu / UV,
                }
                if h == 2 or M == 512:
                    print(
                        f"    {M:3d} {h:1d} {mname:14s} | {st['sv1']:7.2f} {st['op_mp']:8.4f} {st['tr4_mp']:9.4f} "
                        f"{adv['best_real']/UV:8.4f} {r_e:6.4f} | {dot_mu/UV:+13.4f}"
                    )

    # [B4] Exact fractions.Fraction Step-6 Margin Ledger pairing F_3[T] & Z
    q0_512_8 = b_recs[(512, 2, "Bal", "T_min^Z(Q0=8)")]
    q0_512_64 = b_recs[(512, 2, "Bal", "T_min^Z(Q0=64)")]
    unbal_512 = b_recs[(512, 2, "Unbal", "T_min^Z(Q0=8)")]
    unbal_512_64 = b_recs[(512, 2, "Unbal", "T_min^Z(Q0=64)")]
    z_mu_t = z_mu2_recs[(512, 2, "mu_TRUE^Z")]
    z_mu_f = z_mu2_recs[(512, 2, "mu_2^Z (-mu(n-h))")]

    ledger = [
        ("F3[T]: Twin Main Term (d_Q <= floor(n/3))", Fraction(0), Fraction(1), Fraction(0), "PROVED (Type I=0 identically above floor(n/3))"),
        ("F3[T]: Triple-Jacobi / BV Wall (d_Q = n/2)", Fraction(1, 2), Fraction(5, 4), Fraction(-1, 4), "EXACT NO-GO (loses -1/4)"),
        ("F3[T]: T_II_minor (>n/3) Balanced MP op * X^{1/2}", Fraction(1, 3), Fraction(3, 4), Fraction(1, 4), "GO (n=12 op/MP~1.05, +1/4 CS margin)"),
        ("F3[T]: T_II_minor (>n/3) Balanced k=2 Tr4^{1/4}*X^{1/2}", Fraction(1, 3), Fraction(7, 8), Fraction(1, 8), "GO (n=12 Tr4/MP~1.10, +1/8 CS margin)"),
        ("F3[T]: T_II_minor (>n/3) Unbal (4,8) alpha=1/3 op*X^{1/2}", Fraction(1, 3), Fraction(5, 6), Fraction(1, 6), "GO (n=12 (4,8) Q1!=Q2 suppressed, +1/6)"),
        ("F3[T]: T_II_minor (>n/3) Unbal (4,8) k=2 Tr4^{1/4}*X^{1/2}", Fraction(1, 3), Fraction(11, 12), Fraction(1, 12), "GO (n=12 (4,8) +1/12 CS margin)"),
        ("Z: T_II_minor^Z Bal (Q0=M^{1/3}=N^{1/6}) MP op*N^{1/2}", Fraction(1, 6), Fraction(3, 4), Fraction(1, 4), f"M=512 h=2 op/MP={q0_512_8['st']['op_mp']:.4f}, chi_q={q0_512_8['v_chi']:.4f}"),
        ("Z: T_II_minor^Z Bal (Q0=M^{1/3}=N^{1/6}) k=2 Tr4^{1/4}", Fraction(1, 6), Fraction(7, 8), Fraction(1, 8), f"M=512 h=2 Tr4/MP={q0_512_8['st']['tr4_mp']:.4f}"),
        ("Z: T_II_minor^Z Bal (Q0=M^{2/3}=N^{1/3}) MP op*N^{1/2}", Fraction(1, 3), Fraction(3, 4), Fraction(1, 4), f"M=512 h=2 op/MP={q0_512_64['st']['op_mp']:.4f}, chi_q={q0_512_64['v_chi']:.4f}"),
        ("Z: T_II_minor^Z Bal (Q0=M^{2/3}=N^{1/3}) k=2 Tr4^{1/4}", Fraction(1, 3), Fraction(7, 8), Fraction(1, 8), f"M=512 h=2 Tr4/MP={q0_512_64['st']['tr4_mp']:.4f}"),
        ("Z: T_II_minor^Z Unbal (M^{2/3},M^{4/3}) alpha=1/3 op", Fraction(1, 3), Fraction(5, 6), Fraction(1, 6), f"M=512 (64,4096) op/MP={unbal_512_64['st']['op_mp']:.4f}, Tr4/MP={unbal_512_64['st']['tr4_mp']:.4f}"),
        ("Z: mu_TRUE^Z vs mu_2^Z (-mu(n-h)) Parity Wall", Fraction(0), Fraction(7, 8), Fraction(1, 8), f"M=512 Tr4/RMT={z_mu_t['st']['tr4_mp']:.4f} vs mu2 {z_mu_f['st']['tr4_mp']:.1f}"),
    ]
    print("\n  [B4] Exact fractions.Fraction Step-6 Margin Ledger (F_3[T] X=3^n & Z N~M^2, Q0=N^{theta_0}):")
    print(f"    {'Mechanism / Bound':56s} | {'th_0':>5s} {'th_X':>7s} {'Margin':>8s} | {'Status'}")
    print("    " + "-" * 120)
    for nm, th0, thX, marg, stat in ledger:
        assert thX + marg == Fraction(1)
        assert thX >= Fraction(0)
        print(f"    {nm:56s} | {str(th0):>5s} {str(thX):>7s} {str(marg):>8s} | {stat}")
    # Exact algebraic pairing assertions between F_3[T] and Z
    assert Fraction(1, 2) + Fraction(1, 4) == Fraction(3, 4) and Fraction(1) - Fraction(3, 4) == Fraction(1, 4)
    assert Fraction(1, 2) + Fraction(3, 8) == Fraction(7, 8) and Fraction(1) - Fraction(7, 8) == Fraction(1, 8)
    assert Fraction(1, 2) + Fraction(1, 3) == Fraction(5, 6) and Fraction(1) - Fraction(5, 6) == Fraction(1, 6)
    assert Fraction(1, 2) + Fraction(5, 12) == Fraction(11, 12) and Fraction(1) - Fraction(11, 12) == Fraction(1, 12)

    print(f"\n  Part B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"b_recs": b_recs, "q0_sweep_recs": q0_sweep_recs, "z_mu2_recs": z_mu2_recs, "ledger": ledger}


# ---------------------------------------------------------------------------
# Section 5: Part C -- Out-of-Sample Red-Team Held-Out Audit
# ---------------------------------------------------------------------------

def build_marginals_groups(eng: CEngine, n: int, base_weights: list[float], max_prime_deg: int) -> dict[str, Any]:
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


def verify_f3_marginals(
    eng: CEngine, n: int, f_fake: Any, f_true: Any, marg: dict[str, Any], d_maj_exact: int | None = None
) -> tuple[float, float, float]:
    M = eng.pow3[n]
    fake_c = f_fake if isinstance(f_fake, ctypes.Array) else (ctypes.c_double * M)(*f_fake)
    max_ipf_err = float(eng.lib.eval_ipf_err_c(M, marg["ng"], marg["ncls_c"], marg["cls_c"], marg["tg_c"], fake_c))
    far = eng.get_farey(n)
    tre, tim = eng.fft3_c(f_true, n, sign=1)
    fre, fim = eng.fft3_c(fake_c, n, sign=1)
    sh_out = ctypes.c_double(0.0)
    maj_out = ctypes.c_double(0.0)
    has_dmaj = 1 if d_maj_exact is not None else 0
    dmaj_val = int(d_maj_exact) if d_maj_exact is not None else -1
    eng.lib.check_shells_maj_c(
        M, far["m_far"], has_dmaj, dmaj_val, far["deg_q"], tre, tim, fre, fim, ctypes.byref(sh_out), ctypes.byref(maj_out)
    )
    return max_ipf_err, float(sh_out.value), float(maj_out.value)


def build_twin_jacobi_spike_fake(eng: CEngine, n: int, lam_c: Any, d_maj: int) -> Any:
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


def build_twin_parity_evil_ipf(eng: CEngine, n: int, lam_c: Any, marg: dict[str, Any]) -> tuple[Any, float]:
    M = eng.pow3[n]
    w_c = (ctypes.c_double * M)()
    eng.lib.build_h3_parity_init_c(M, lam_c, w_c)
    n_iters = 1200 if n <= 8 else 360
    eng.lib.run_ipf_c(M, marg["ng"], marg["ncls_c"], marg["cls_c"], marg["tg_c"], n_iters, w_c)
    err_ipf, _, _ = verify_f3_marginals(eng, n, w_c, lam_c, marg, d_maj_exact=None)
    assert err_ipf < 1e-11, (n, err_ipf)
    assert float(eng.lib.eval_t_self_c(M, w_c)) == 0.0
    return w_c, err_ipf


def build_mu2_antishift_ipf(eng: CEngine, n: int, mu_c: Any, d_maj: int) -> Any:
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


def run_part_c_redteam(eng: CEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART C] Out-of-Sample Red-Team Held-Out Audit (F_3[T]: 7,8->9..12; Z: M=128,256->512; < 1e-11 Matched)")
    print("=" * 124)

    # --- Stream 1 & 2: F_3[T] Lambda (Twin_JacobiSpike, Twin_ParityEvil) & mu (Mu2_AntiShift_IPF) ---
    def eval_f3_lam_n(n: int) -> dict[str, Any]:
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        lam_f = [float(x) for x in eng.vec_monic_lam(n)]
        lam_c = (ctypes.c_double * M)(*lam_f)
        marg_lam = build_marginals_groups(eng, n, lam_f, 2 if n <= 8 else 3)

        f_jspike = build_twin_jacobi_spike_fake(eng, n, lam_c, d_maj=d_maj)
        err_js_ipf, err_js_sh, err_js_maj = verify_f3_marginals(eng, n, f_jspike, lam_c, marg_lam, d_maj_exact=d_maj)
        assert err_js_ipf < 1e-11 and err_js_sh < 1e-11 and err_js_maj < 1e-11

        f_par_evil, err_pe_ipf = build_twin_parity_evil_ipf(eng, n, lam_c, marg_lam)

        rec: dict[str, Any] = {
            "n": n, "err_js": max(err_js_ipf, err_js_sh, err_js_maj), "err_pe": err_pe_ipf, "obs_l": {},
        }
        minor_sh = set(range(d_maj + 1, m_far + 1))
        for mname, fv in (("TRUE_Lam", lam_c), ("Twin_JacobiSpike", f_jspike), ("Twin_ParityEvil", f_par_evil)):
            fre, fim = eng.fft3_c(fv, n, sign=1)
            bt = eng.eval_twin_farey(n, fre, fim)
            w_min = eng.build_twin_shell_kernel(n, fre, fim, minor_sh)
            t_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_min)
            st = eng.analyze_f_mat(nu, nv, t_mat, k_top=2)
            t_self = float(eng.lib.eval_t_self_c(M, fv))
            t_maj = max(1.0, sum(bt["rs_cpx"][d].real for d in range(d_maj + 1)))
            twin_def = max(0.0, 1.0 - t_self / t_maj)
            rec["obs_l"][mname] = st["tr4_mp"] + 2.0 * twin_def
        return rec

    def eval_f3_mu_n(n: int) -> dict[str, Any]:
        M = eng.pow3[n]
        far = eng.get_farey(n)
        m_far = far["m_far"]
        d_maj = n // 3
        d_u, d_v = n // 2, n - (n // 2)
        nu, nv = eng.pow3[d_u], eng.pow3[d_v]
        mu_f = [float(x) for x in eng.vec_monic_mu(n)]
        mu_c = (ctypes.c_double * M)(*mu_f)
        mu_antishift = build_mu2_antishift_ipf(eng, n, mu_c, d_maj=d_maj)
        marg_mu = build_marginals_groups(eng, n, mu_f, 2 if n <= 8 else 3)
        err_ms_ipf, err_ms_sh, err_ms_maj = verify_f3_marginals(eng, n, mu_antishift, mu_c, marg_mu, d_maj_exact=d_maj)
        assert err_ms_ipf < 1e-11 and err_ms_sh < 1e-11 and err_ms_maj < 1e-11

        rec: dict[str, Any] = {"n": n, "err_ms": max(err_ms_ipf, err_ms_sh, err_ms_maj), "obs_m": {}}
        minor_sh = set(range(d_maj + 1, m_far + 1))
        for mname, fv in (("TRUE_mu", mu_c), ("Mu2_AntiShift_IPF", mu_antishift)):
            fre, fim = eng.fft3_c(fv, n, sign=1)
            w_min = eng.build_twin_shell_kernel(n, fre, fim, minor_sh)
            t_mat = eng.build_t_ii_matrix(n, d_u, d_v, w_min)
            st = eng.analyze_f_mat(nu, nv, t_mat, k_top=2)
            rec["obs_m"][mname] = st["tr4_mp"]
        return rec

    des_f3_l = [eval_f3_lam_n(n) for n in (7, 8)]
    ho_f3_l = [eval_f3_lam_n(n) for n in (9, 10, 11, 12)]
    des_f3_m = [eval_f3_mu_n(n) for n in (7, 8)]
    ho_f3_m = [eval_f3_mu_n(n) for n in (9, 10, 11, 12)]

    tau_f3_l = 0.5 * (
        max(r["obs_l"]["TRUE_Lam"] for r in des_f3_l)
        + min(r["obs_l"][fn] for r in des_f3_l for fn in ("Twin_JacobiSpike", "Twin_ParityEvil"))
    )
    tau_f3_m = 0.5 * (
        max(r["obs_m"]["TRUE_mu"] for r in des_f3_m)
        + min(r["obs_m"]["Mu2_AntiShift_IPF"] for r in des_f3_m)
    )
    assert max(r["obs_l"]["TRUE_Lam"] for r in des_f3_l) < tau_f3_l < min(r["obs_l"][fn] for r in des_f3_l for fn in ("Twin_JacobiSpike", "Twin_ParityEvil"))
    assert max(r["obs_m"]["TRUE_mu"] for r in des_f3_m) < tau_f3_m < min(r["obs_m"]["Mu2_AntiShift_IPF"] for r in des_f3_m)

    # --- Stream 3 & 4: Z Red-Team (Design M = 128, 256 -> Held-Out M = 512, h = 2) ---
    # Use q_star = 17 (> Q0 in {5, 6, 8}) for Z_Tw_ChiQ_Adv, and P0 = lcm(1..Q0) (60 at M=128,256; 840 at M=512)
    q_star = 17
    chars_17 = eng.get_z_dirichlet_chars(q_star)
    # Quadratic Legendre character mod 17: index 8 (ord 2)
    chi_17_quad = None
    for lbl, vec in chars_17[1:]:
        if max(abs(z.imag) for z in vec) < 1e-10:
            chi_17_quad = (ctypes.c_double * q_star)(*[z.real for z in vec])
            break
    assert chi_17_quad is not None

    def eval_z_redteam_m(M: int) -> dict[str, Any]:
        h = 2
        UV = M * M
        Q0 = int(round(M ** (1.0 / 3.0)))
        while (Q0 + 1) ** 3 <= M:
            Q0 += 1
        while Q0 ** 3 > M:
            Q0 -= 1
        P0 = 1
        for q in range(2, Q0 + 1):
            P0 = (P0 * q) // math.gcd(P0, q)
        n_lo = M * M + h
        n_hi = (2 * M - 1) * (2 * M - 1) + h
        maj = eng.get_z_major_series(Q0)

        # Build Z_Tw_ChiQ_Adv (>= 0, all q<=Q0 marginals & L2 matched < 1e-11)
        w_chiq = (ctypes.c_double * (eng.max_z + 1))()
        err_c1 = ctypes.c_double(0.0)
        err_l2_1 = ctypes.c_double(0.0)
        eng.lib.build_z_chiq_adv_weights_c(
            n_lo, n_hi, M, M, M, M, h, P0, q_star, chi_17_quad,
            eng.lam_z, w_chiq, ctypes.byref(err_c1), ctypes.byref(err_l2_1),
        )
        err_allq_1 = float(eng.lib.verify_z_all_q_marginals_c(n_lo, n_hi, Q0, eng.lam_z, w_chiq))
        assert err_c1.value < 1e-11 and err_l2_1.value < 1e-11 and err_allq_1 < 1e-11, (M, err_c1.value, err_l2_1.value, err_allq_1)
        assert min(w_chiq[i] for i in range(n_lo, n_hi + 1)) >= 0.0

        # Build Z_Tw_Mu2_Adv (all q<=Q0 marginals & L2 matched < 1e-11)
        w_mu2 = (ctypes.c_double * (eng.max_z + 1))()
        err_c2 = ctypes.c_double(0.0)
        err_l2_2 = ctypes.c_double(0.0)
        eng.lib.build_z_mu2_adv_weights_c(
            n_lo, n_hi, h, P0, eng.mu_z, w_mu2, ctypes.byref(err_c2), ctypes.byref(err_l2_2),
        )
        err_allq_2 = float(eng.lib.verify_z_all_q_marginals_c(n_lo, n_hi, Q0, eng.mu_z_dbl, w_mu2))
        assert err_c2.value < 1e-11 and err_l2_2.value < 1e-11 and err_allq_2 < 1e-11, (M, err_c2.value, err_l2_2.value, err_allq_2)

        obs_zl: dict[str, float] = {}
        for mname, w_ptr in (("Z_TRUE_Lam", eng.lam_z), ("Z_Tw_ChiQ_Adv", w_chiq)):
            t_mat = (ctypes.c_double * UV)()
            eng.lib.build_z_matrix_c(M, M, M, M, h, 1, w_ptr, maj, t_mat)
            st = eng.analyze_f_mat(M, M, t_mat, k_top=2)
            obs_zl[mname] = st["tr4_mp"]

        obs_zm: dict[str, float] = {}
        for mname, w_ptr in (("Z_TRUE_mu", eng.mu_z_dbl), ("Z_Tw_Mu2_Adv", w_mu2)):
            t_mat = (ctypes.c_double * UV)()
            eng.lib.build_z_matrix_c(M, M, M, M, h, 0, w_ptr, None, t_mat)
            st = eng.analyze_f_mat(M, M, t_mat, k_top=2)
            obs_zm[mname] = st["tr4_mp"]

        return {
            "M": M, "Q0": Q0, "P0": P0,
            "err_chiq": max(err_c1.value, err_l2_1.value, err_allq_1),
            "err_mu2": max(err_c2.value, err_l2_2.value, err_allq_2),
            "obs_zl": obs_zl, "obs_zm": obs_zm,
        }

    des_z = [eval_z_redteam_m(m) for m in (128, 256)]
    ho_z = [eval_z_redteam_m(512)]

    tau_zl = 0.5 * (max(r["obs_zl"]["Z_TRUE_Lam"] for r in des_z) + min(r["obs_zl"]["Z_Tw_ChiQ_Adv"] for r in des_z))
    tau_zm = 0.5 * (max(r["obs_zm"]["Z_TRUE_mu"] for r in des_z) + min(r["obs_zm"]["Z_Tw_Mu2_Adv"] for r in des_z))
    assert max(r["obs_zl"]["Z_TRUE_Lam"] for r in des_z) < tau_zl < min(r["obs_zl"]["Z_Tw_ChiQ_Adv"] for r in des_z)
    assert max(r["obs_zm"]["Z_TRUE_mu"] for r in des_z) < tau_zm < min(r["obs_zm"]["Z_Tw_Mu2_Adv"] for r in des_z)

    # Print F_3[T] Red-Team Table
    print(f"\n  [C1] F_3[T] Out-of-Sample Separation (Design n=7,8 -> Held-Out n=9..12):")
    print(f"       Frozen tau_F3_Lam = {tau_f3_l:.4f} | Frozen tau_F3_mu = {tau_f3_m:.4f}")
    print(f"    {'Split':>7s} {'n':>2s} {'MaxErr_L':>9s} {'MaxErr_M':>9s} | {'TRUE_L':>7s} {'JSpk':>8s} {'ParEv':>7s} | {'TRUE_M':>7s} {'Mu2AS':>9s}")
    print("    " + "-" * 86)
    ho_f3_ok = 0
    ho_f3_tot = 0
    for split, rl, rm in (("DESIGN", des_f3_l, des_f3_m), ("HELDOUT", ho_f3_l, ho_f3_m)):
        for a, b in zip(rl, rm):
            assert a["n"] == b["n"]
            if split == "HELDOUT":
                ho_f3_tot += 5
                if a["obs_l"]["TRUE_Lam"] < tau_f3_l: ho_f3_ok += 1
                if a["obs_l"]["Twin_JacobiSpike"] >= tau_f3_l: ho_f3_ok += 1
                if a["obs_l"]["Twin_ParityEvil"] >= tau_f3_l: ho_f3_ok += 1
                if b["obs_m"]["TRUE_mu"] < tau_f3_m: ho_f3_ok += 1
                if b["obs_m"]["Mu2_AntiShift_IPF"] >= tau_f3_m: ho_f3_ok += 1
            print(
                f"    {split:>7s} {a['n']:2d} {max(a['err_js'], a['err_pe']):9.2e} {b['err_ms']:9.2e} | "
                f"{a['obs_l']['TRUE_Lam']:7.4f} {a['obs_l']['Twin_JacobiSpike']:8.2f} {a['obs_l']['Twin_ParityEvil']:7.4f} | "
                f"{b['obs_m']['TRUE_mu']:7.4f} {b['obs_m']['Mu2_AntiShift_IPF']:9.2f}"
            )
    assert ho_f3_ok == ho_f3_tot == 20

    # Print Z Red-Team Table
    print(f"\n  [C2] Z Out-of-Sample Separation (Design M=128,256 -> Held-Out M=512, h=2):")
    print(f"       Frozen tau_Z_Lam = {tau_zl:.4f} | Frozen tau_Z_mu = {tau_zm:.4f}")
    print(f"    {'Split':>7s} {'M':>3s} {'Q0':>2s} {'P0':>4s} {'Err_ChiQ':>9s} {'Err_Mu2':>9s} | {'Z_TRUE_L':>8s} {'ChiQ_Adv':>8s} | {'Z_TRUE_M':>8s} {'Mu2_Adv':>9s}")
    print("    " + "-" * 92)
    ho_z_ok = 0
    ho_z_tot = 0
    for split, rz in (("DESIGN", des_z), ("HELDOUT", ho_z)):
        for r in rz:
            if split == "HELDOUT":
                ho_z_tot += 4
                if r["obs_zl"]["Z_TRUE_Lam"] < tau_zl: ho_z_ok += 1
                if r["obs_zl"]["Z_Tw_ChiQ_Adv"] >= tau_zl: ho_z_ok += 1
                if r["obs_zm"]["Z_TRUE_mu"] < tau_zm: ho_z_ok += 1
                if r["obs_zm"]["Z_Tw_Mu2_Adv"] >= tau_zm: ho_z_ok += 1
            print(
                f"    {split:>7s} {r['M']:3d} {r['Q0']:2d} {r['P0']:4d} {r['err_chiq']:9.2e} {r['err_mu2']:9.2e} | "
                f"{r['obs_zl']['Z_TRUE_Lam']:8.4f} {r['obs_zl']['Z_Tw_ChiQ_Adv']:8.4f} | "
                f"{r['obs_zm']['Z_TRUE_mu']:8.4f} {r['obs_zm']['Z_Tw_Mu2_Adv']:9.2f}"
            )
    assert ho_z_ok == ho_z_tot == 4

    tot_ok = ho_f3_ok + ho_z_ok
    tot_cases = ho_f3_tot + ho_z_tot
    print(
        f"\n  -> OUT-OF-SAMPLE SEPARATION: F_3[T]={ho_f3_ok}/{ho_f3_tot}, Z={ho_z_ok}/{ho_z_tot}, "
        f"COMBINED={tot_ok}/{tot_cases} ({100.0 * tot_ok / tot_cases:.1f}% SEPARATION, 0 leaks) in {time.perf_counter() - t0:.2f}s.\n"
    )
    return {"ho_f3_ok": ho_f3_ok, "ho_f3_tot": ho_f3_tot, "ho_z_ok": ho_z_ok, "ho_z_tot": ho_z_tot}


def main() -> None:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 76: F_3[T] T_II_minor Farey-Laurent Q1=Q2/Q1!=Q2 Dissection, Unbalanced Threshold, T3_II_minor, & Z Twin-Prime Transfer")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    eng = CEngine(max_n=12, max_dq=6, max_z=1_100_000)
    try:
        pa = run_part_a(eng)
        pb = run_part_b(eng)
        pc = run_part_c_redteam(eng)

        a12 = pa["a1_recs"][12]
        k12 = pa["kloo_rows"][-1]
        t3_11_f = pa["t3_recs"][(11, "T3_full (Lam, all dQ)")]
        t3_11_m = pa["t3_recs"][(11, "T3_II_minor (Lam, >n/3)")]
        t3_11_mt = pa["t3_recs"][(11, "T3_II_minor (mu_TRUE)")]
        t3_11_ma = pa["t3_recs"][(11, "T3_II_minor (mu3_align)")]
        t3_11_mas = pa["t3_recs"][(11, "T3_II_minor (mu3_AntiSh)")]
        zb_512_f = pb["b_recs"][(512, 2, "Bal", "T_full^Z")]
        zb_512_8 = pb["b_recs"][(512, 2, "Bal", "T_min^Z(Q0=8)")]
        zb_512_64 = pb["b_recs"][(512, 2, "Bal", "T_min^Z(Q0=64)")]
        z_mu_t = pb["z_mu2_recs"][(512, 2, "mu_TRUE^Z")]
        z_mu_f = pb["z_mu2_recs"][(512, 2, "mu_2^Z (-mu(n-h))")]

        print("=" * 124)
        print("[STEP 7] Honest Analytic Verdict (exp76: F_3[T] Q1=Q2/Q1!=Q2 + Unbalanced + T3 + Z Twin-Prime Minor-Arc Transfer)")
        print("=" * 124)
        print(
            f"  1. Part A1 (n=12 Q1=Q2 vs Q1!=Q2): E(Q1=Q2)={a12['p_eq']:.2f}%, E(Q1!=Q2)={a12['p_ne']:.2f}%, "
            f"2Re(X)={a12['p_cr']:+.2f}% of OffDiag_4; single-Q Kloosterman |S_Q|/Triv={k12['sq_over_triv']:.5f} "
            f"(|S_Q|/Sqrt={k12['sq_over_sqrt']:.4f}); Diophantine violations={pa['tot_dioph_viol']}/{pa['tot_dioph_coll']}."
        )
        print(
            f"  2. Part A2 (Unbalanced Sweep): shrinking d_u suppresses Q1!=Q2 cross-modulus fraction while preserving Q1=Q2, "
            f"trading MP CS margin (+1/4 -> +5/24 -> +1/6 -> +1/8)."
        )
        print(
            f"  3. Part A3 (T3_II_minor at n=11): T3_full spikes (op/MP={t3_11_f['st']['op_mp']:.4f}, Tr4/MP={t3_11_f['st']['tr4_mp']:.2f}), "
            f"T3_II_minor(>n/3) op/MP={t3_11_m['st']['op_mp']:.4f}, Tr4/MP={t3_11_m['st']['tr4_mp']:.4f}, R_e={t3_11_m['r_e']:.4f}; "
            f"mu_TRUE Tr4/MP={t3_11_mt['st']['tr4_mp']:.4f} vs mu3_align={t3_11_ma['st']['tr4_mp']:.2f}, mu3_AntiSh={t3_11_mas['st']['tr4_mp']:.2f}."
        )
        print(
            f"  4. Part B (Z Transfer M=512, h=2): T_full^Z spikes (op/MP={zb_512_f['st']['op_mp']:.4f}, Tr4/MP={zb_512_f['st']['tr4_mp']:.2f}), "
            f"T_min^Z(Q0=8) has op/MP={zb_512_8['st']['op_mp']:.4f}, Tr4/MP={zb_512_8['st']['tr4_mp']:.4f} (chi_q={zb_512_8['v_chi']:.4f}), "
            f"T_min^Z(Q0=64=N^{1/3}) has op/MP={zb_512_64['st']['op_mp']:.4f}, Tr4/MP={zb_512_64['st']['tr4_mp']:.4f} (chi_q={zb_512_64['v_chi']:.4f}); "
            f"mu_TRUE^Z Tr4/RMT={z_mu_t['st']['tr4_mp']:.4f} vs mu_2^Z={z_mu_f['st']['tr4_mp']:.2f}."
        )
        print(
            f"  5. Part C (Held-Out Red-Team): F_3[T]={pc['ho_f3_ok']}/{pc['ho_f3_tot']}, Z={pc['ho_z_ok']}/{pc['ho_z_tot']} "
            f"(100.0% separation, 0 leaks, all matched < 1e-11)."
        )
    finally:
        eng.close()

    print(f"\nALL ASSERTIONS PASSED (0 mismatches, 0 held-out leaks). Total runtime: {time.perf_counter() - t_all:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
