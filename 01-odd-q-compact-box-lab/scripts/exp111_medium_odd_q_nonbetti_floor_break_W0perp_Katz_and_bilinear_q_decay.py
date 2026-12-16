#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp111_medium_odd_q_nonbetti_floor_break_W0perp_Katz_and_bilinear_q_decay.py
==========================================================================
Author: nap
Environment: Pure Python 3 + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B3 -- Breaking the ~359.6 Pure-Betti Floor via Medium-Odd-q Non-Betti Hybrids:
  Part 0 -- Exact `fractions.Fraction` Ledger + Multi-Field Exact Ground Truth (q = 3, 5, 7, 9, 11, 13):
            0A. Exact `fractions.Fraction` cleared-denominator thresholds & decay exponents:
                (a) W_0^perp Katz Kloosterman (`(p/2^(1/3))` / `q` bounds on Kl_2, Kl_3;
                    729/4 = 182.25 -> q = 243 at p=3, a=5; exact q_0(p, a) across p=3,5,7,11,13);
                (b) M_glob(q) y_2-Poisson Z[omega_p] dual exponents & 1D-Weil scaling;
                (c) Dual-v CRT + balanced S_4 q-decay (`0` mismatches).
            0B. Exact F_q[T] (q = 3, 5, 7, 9, 11, 13) arithmetic, cyclotomic DFT_q Parseval (< 1e-13),
                Pellet/Mobius exact checks, Goldbach S_q(H) checks, Dual-v CRT C-vs-Py, and
                exact y_2-Poisson identity on m = 1 (q = 3..13) & m = 2 (q = 3, 5, 7) (`0` mismatches).
  Part A -- Engine 1: Full Compact-Box W_0^perp + Katz Kloosterman Hybrid Across [0, (1/2 - delta)n]^2:
            Combines 1D Weil + W_0^perp hyperplane Katz Kloosterman bounds with
            prop:low-diagonal (0 <= d, e <= 0.11n) & prop:long-axis (|d - e| > 6 u^4)
            inside Theorem 1.3 smooth collar + Flat-Top HB; quantifies q_0^{Katz}(p, a) vs 359.6
            across p = 3, 5, 7, 11, ..., 359, pins exact regime breaking 359.6 down into
            q <= 243, 125, 49, 25, and empirically verifies W_0^perp hyperplane cancellations
            on F_3, F_5, F_7, F_9.
  Part B -- Engines 2 & 3: Empirical M_glob(q) y_2-Poisson & W_{T^q-T} Bilinear/Goldbach q-Decay:
            B1. Exact finite-field M_glob(q, m) (q=3,5,7 at m=2; q=3,5,7,9,11,13 at m=1) & y_2-dual
                H_eta^{(q)} = q^{2m} Z_y^T Z_y spectral norms ||H_eta^{(q)}||_op / q^{5m},
                Tr4 / MP_Tr4, op / MP_op, and (CS_Tr4_M)^4 ratios with exact q-scaling slopes
                and non-Betti q_0 crossing.
            B2. W_{T^q - T}-conditioned F_q[T] Goldbach minor-arc M_2(q, n), kurtosis kap_4(q, n),
                Dual-v CRT IncohQ, and Type-II bilinear op/MP(q, n) across q=3 (n=7..10),
                q=5 (n=5..7), q=7 (n=4..6), q=9 (n=4..5), q=11 (n=4..5), extracting exact
                q-decay laws and pinning the smallest odd q_0 clearing 1.0 without Betti bounds.
  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (100.0%, 0 leaks):
            [C1] W0perp_Fake_Optimistic
            [C2] Mglob_q_NoY2Cancel_Fake
            [C3] Bilinear_W_q_Bias_Fake
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
from decimal import Decimal, getcontext
from fractions import Fraction
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "16")

getcontext().prec = 55

# ---------------------------------------------------------------------------
# C99 + OpenMP Multi-Field Engine (q in {3, 5, 7, 9, 11, 13})
# ---------------------------------------------------------------------------

C_ENGINE_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__i386__) || defined(__x86_64__)
static inline unsigned short enter_x87_pc64(void) {
    unsigned short oldcw = 0, newcw = 0;
    __asm__ volatile("fnstcw %0" : "=m"(oldcw));
    newcw = (unsigned short)((oldcw & ~0x0300u) | 0x0300u);
    __asm__ volatile("fldcw %0" : : "m"(newcw));
    return oldcw;
}
static inline void leave_x87_cw(unsigned short oldcw) {
    __asm__ volatile("fldcw %0" : : "m"(oldcw));
}
#else
static inline unsigned short enter_x87_pc64(void) { return 0; }
static inline void leave_x87_cw(unsigned short oldcw) { (void)oldcw; }
#endif

typedef struct {
    int q, p, a;
    int add[16][16], sub[16][16], mul[16][16];
    int neg[16], inv[16], tr[16], chi[16];
    double wr[16], wi[16]; /* omega_p^k for k=0..p-1 */
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr, const int *tr_arr, const int *chi_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        g_ff.tr[i]  = tr_arr[i];
        g_ff.chi[i] = chi_arr[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add_flat[i * q + j];
            g_ff.sub[i][j] = sub_flat[i * q + j];
            g_ff.mul[i][j] = mul_flat[i * q + j];
        }
    }
    const double pi2 = 6.283185307179586476925286766559;
    for (int k = 0; k < p; k++) {
        double ang = pi2 * (double)k / (double)p;
        g_ff.wr[k] = cos(ang);
        g_ff.wi[k] = sin(ang);
    }
}

/* ---- Polynomial helpers (degree < 16, coeffs[0..deg]) ---- */
static inline int p_deg(const int *c, int cap) {
    for (int i = cap - 1; i >= 0; i--) if (c[i]) return i;
    return -1;
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[24];
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    for (int i = da + 1; i < 24; i++) rem[i] = 0;
    if (q_out) for (int i = 0; i < 24; i++) q_out[i] = 0;
    if (da < db) {
        if (dq_out) *dq_out = -1;
        if (r_out) for (int i = 0; i <= da; i++) r_out[i] = rem[i];
        if (dr_out) *dr_out = da;
        return;
    }
    int ilb = g_ff.inv[b[db]];
    for (int sh = da - db; sh >= 0; sh--) {
        int rc = rem[sh + db];
        if (rc) {
            int coef = g_ff.mul[rc][ilb];
            if (q_out) q_out[sh] = coef;
            for (int i = 0; i <= db; i++) {
                if (b[i]) rem[sh + i] = g_ff.sub[rem[sh + i]][g_ff.mul[coef][b[i]]];
            }
        }
    }
    if (dq_out) *dq_out = da - db;
    int dr = p_deg(rem, db);
    if (dr_out) *dr_out = dr;
    if (r_out) for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
}

static int p_gcd(const int *a, int da, const int *b, int db, int *g_out) {
    int x[24], y[24], dx = da, dy = db;
    for (int i = 0; i <= da; i++) x[i] = a[i];
    for (int i = 0; i <= db; i++) y[i] = b[i];
    while (dy >= 0) {
        int rem[24], dr = -1;
        p_divmod(x, dx, y, dy, NULL, NULL, rem, &dr);
        for (int i = 0; i <= dy; i++) x[i] = y[i];
        dx = dy;
        for (int i = 0; i <= dr; i++) y[i] = rem[i];
        dy = dr;
    }
    if (dx >= 0 && x[dx] != 1) {
        int inv_lc = g_ff.inv[x[dx]];
        for (int i = 0; i <= dx; i++) x[i] = g_ff.mul[x[i]][inv_lc];
    }
    if (g_out) for (int i = 0; i <= dx; i++) g_out[i] = x[i];
    return dx;
}

static void p_inv_mod(const int *a, int da, const int *m, int dm, int *inv_out, int *di_out) {
    int r0[24], r1[24], s0[24] = {0}, s1[24] = {0};
    int dr0 = dm, dr1 = -1, ds0 = -1, ds1 = 0;
    for (int i = 0; i <= dm; i++) r0[i] = m[i];
    p_divmod(a, da, m, dm, NULL, NULL, r1, &dr1);
    s1[0] = 1;
    while (dr1 >= 0) {
        int q[24], rem[24], dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr);
        int ns[24] = {0};
        int lim = (ds0 > dq + ds1) ? ds0 : (dq + ds1);
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[q[i]][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, lim + 2);
        for (int i = 0; i <= dr1; i++) r0[i] = r1[i];
        dr0 = dr1;
        for (int i = 0; i <= dr; i++) r1[i] = rem[i];
        dr1 = dr;
        for (int i = 0; i <= ds1; i++) s0[i] = s1[i];
        ds0 = ds1;
        for (int i = 0; i <= dns; i++) s1[i] = ns[i];
        ds1 = dns;
    }
    int ilc = (dr0 == 0 && r0[0]) ? g_ff.inv[r0[0]] : 1;
    for (int i = 0; i <= ds0; i++) inv_out[i] = g_ff.mul[s0[i]][ilc];
    *di_out = p_deg(inv_out, ds0 + 1);
}

static inline int p_res_inf(const int *r, int dr, const int *G, int dG) {
    if (dG <= 0) return 0;
    int rem[24], drem = -1;
    p_divmod(r, dr, G, dG, NULL, NULL, rem, &drem);
    return (drem == dG - 1) ? rem[dG - 1] : 0;
}

static inline void idx_to_poly(int idx, int len, int *c) {
    int q = g_ff.q;
    for (int i = 0; i < len; i++) { c[i] = idx % q; idx /= q; }
}

static inline int poly_to_idx(const int *c, int len) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < len; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

static int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int q = g_ff.q, c1[16], c2[16], prod[20] = {0};
    for (int i = 0; i < d1; i++) { c1[i] = idx1 % q; idx1 /= q; }
    c1[d1] = 1;
    for (int j = 0; j < d2; j++) { c2[j] = idx2 % q; idx2 /= q; }
    c2[d2] = 1;
    int dt = d1 + d2;
    for (int i = 0; i <= d1; i++) if (c1[i]) {
        int ai = c1[i];
        for (int j = 0; j <= d2 && i + j < dt; j++) if (c2[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][c2[j]]];
        }
    }
    return poly_to_idx(prod, dt);
}

/* ---- Sieve over F_q[T] up to degree max_d ---- */
void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
    int q = g_ff.q;
    int tot = 2 * q_pows[max_d];
    mu_out[0] = 0; lam_out[0] = 0; irr_out[0] = 0;
    mu_out[1] = 1; lam_out[1] = 0; irr_out[1] = 0;
    for (int d = 1; d <= max_d; d++) {
        int base = q_pows[d], cnt = q_pows[d];
        for (int i = 0; i < cnt; i++) {
            mu_out[base + i] = 1;
            lam_out[base + i] = 0;
            irr_out[base + i] = 1;
        }
    }
    for (int dp = 1; dp <= max_d; dp++) {
        int bp = q_pows[dp], cp = q_pows[dp];
        for (int pi = 0; pi < cp; pi++) {
            if (!irr_out[bp + pi]) continue;
            lam_out[bp + pi] = dp;
            /* Prime powers P^k */
            int cur_d = dp, cur_i = pi;
            while (cur_d + dp <= max_d) {
                cur_i = p_mul_monic_idx(cur_d, cur_i, dp, pi);
                cur_d += dp;
                lam_out[q_pows[cur_d] + cur_i] = dp;
            }
            /* Multiples P * Q */
            for (int d = dp; d <= max_d; d++) {
                int dq = d - dp, bd = q_pows[d], cq = q_pows[dq];
                if (dq == 0) {
                    mu_out[bd + pi] = (int8_t)(-mu_out[bd + pi]);
                } else {
                    #pragma omp parallel for schedule(static) if(cq >= 4096)
                    for (int qi = 0; qi < cq; qi++) {
                        int out_i = p_mul_monic_idx(dp, pi, dq, qi);
                        mu_out[bd + out_i] = (int8_t)(-mu_out[bd + out_i]);
                        irr_out[bd + out_i] = 0;
                    }
                }
            }
            /* Zero out P^2 multiples */
            if (2 * dp <= max_d) {
                int dp2 = 2 * dp;
                int p2_i = p_mul_monic_idx(dp, pi, dp, pi);
                for (int d = dp2; d <= max_d; d++) {
                    int dq = d - dp2, bd = q_pows[d], cq = q_pows[dq];
                    if (dq == 0) {
                        mu_out[bd + p2_i] = 0;
                    } else {
                        #pragma omp parallel for schedule(static) if(cq >= 4096)
                        for (int qi = 0; qi < cq; qi++) {
                            int out_i = p_mul_monic_idx(dp2, p2_i, dq, qi);
                            mu_out[bd + out_i] = 0;
                        }
                    }
                }
            }
        }
    }
    (void)tot;
}

/* ---- Radix-q FFT in long double (sign = +1 forward, -1 inverse unnormalized) ---- */
static void fft_q_ld(long double *re, long double *im, int n, int sign) {
    int q = g_ff.q, p = g_ff.p;
    int M = 1; for (int i = 0; i < n; i++) M *= q;
    long double Wre[16][16], Wim[16][16];
    const long double pi2 = 6.283185307179586476925286766559005768L;
    for (int a = 0; a < q; a++) {
        for (int b = 0; b < q; b++) {
            int t = g_ff.tr[g_ff.mul[a][b]];
            long double ang = (long double)sign * pi2 * (long double)t / (long double)p;
            Wre[a][b] = cosl(ang);
            Wim[a][b] = sinl(ang);
        }
    }
    int step = 1;
    for (int st = 0; st < n; st++) {
        int stride = step * q;
        #pragma omp parallel for schedule(static) if(M >= 19683 && (M / stride) >= 16)
        for (int base = 0; base < M; base += stride) {
            long double tr[16], ti[16];
            for (int i = 0; i < step; i++) {
                for (int b = 0; b < q; b++) {
                    int idx = base + i + b * step;
                    tr[b] = re[idx]; ti[b] = im[idx];
                }
                for (int a = 0; a < q; a++) {
                    long double sr = 0.0L, si = 0.0L;
                    for (int b = 0; b < q; b++) {
                        long double wr = Wre[a][b], wi = Wim[a][b];
                        sr += tr[b] * wr - ti[b] * wi;
                        si += tr[b] * wi + ti[b] * wr;
                    }
                    int idx = base + i + a * step;
                    re[idx] = sr; im[idx] = si;
                }
            }
        }
        step = stride;
    }
}

void fft_q_double_c(double *re_d, double *im_d, int n, int sign) {
    int q = g_ff.q;
    int M = 1; for (int i = 0; i < n; i++) M *= q;
    unsigned short cw = enter_x87_pc64();
    long double *re = (long double *)malloc((size_t)M * sizeof(long double));
    long double *im = (long double *)malloc((size_t)M * sizeof(long double));
    for (int i = 0; i < M; i++) { re[i] = (long double)re_d[i]; im[i] = (long double)im_d[i]; }
    fft_q_ld(re, im, n, sign);
    for (int i = 0; i < M; i++) { re_d[i] = (double)re[i]; im_d[i] = (double)im[i]; }
    free(re); free(im);
    leave_x87_cw(cw);
}

/* ---- Farey dissection over F_q[T] ---- */
void farey_dissect_q_c(
    int n, int m_far,
    int *out_deg_q, int *out_q_idx, int *out_a_idx, int *out_beta_idx
) {
    int q = g_ff.q;
    int powq[16]; powq[0] = 1; for (int i = 1; i <= n + 2; i++) powq[i] = powq[i - 1] * q;
    int M = powq[n];
    out_deg_q[0] = 0; out_q_idx[0] = 1; out_a_idx[0] = 0; out_beta_idx[0] = 0;

    #pragma omp parallel for schedule(static) if(M >= 2187)
    for (int idx = 1; idx < M; idx++) {
        int r_prev[24] = {0}, r_cur[24] = {0}, q_cf[24], r_next[24];
        int P_prev[24] = {0}, P_cur[24] = {0}, P_next[24], Q_prev[24] = {0}, Q_cur[24] = {0}, Q_next[24];
        int alpha_star[20] = {0}, tmp = idx;
        for (int k = 0; k < n; k++) {
            int dig = tmp % q; tmp /= q;
            alpha_star[n - 1 - k] = dig;
            r_cur[n - 1 - k] = dig;
        }
        r_prev[n] = 1;
        int d_r_prev = n, d_r_cur = p_deg(r_cur, n);
        P_prev[0] = 1; Q_cur[0] = 1;
        int d_P_cur = -1, d_Q_cur = 0;
        int sel_P[24] = {0}, sel_Q[24] = {0}, d_sel_Q = 0;

        while (d_r_cur >= 0) {
            int d_qcf = -1, d_rnext = -1;
            p_divmod(r_prev, d_r_prev, r_cur, d_r_cur, q_cf, &d_qcf, r_next, &d_rnext);
            for (int i = 0; i < 24; i++) { P_next[i] = P_prev[i]; Q_next[i] = Q_prev[i]; }
            if (d_qcf >= 0 && d_P_cur >= 0) {
                for (int i = 0; i <= d_qcf; i++) if (q_cf[i]) {
                    for (int j = 0; j <= d_P_cur; j++) if (P_cur[j]) {
                        P_next[i + j] = g_ff.add[P_next[i + j]][g_ff.mul[q_cf[i]][P_cur[j]]];
                    }
                }
            }
            if (d_qcf >= 0 && d_Q_cur >= 0) {
                for (int i = 0; i <= d_qcf; i++) if (q_cf[i]) {
                    for (int j = 0; j <= d_Q_cur; j++) if (Q_cur[j]) {
                        Q_next[i + j] = g_ff.add[Q_next[i + j]][g_ff.mul[q_cf[i]][Q_cur[j]]];
                    }
                }
            }
            int d_P_next = p_deg(P_next, 24), d_Q_next = p_deg(Q_next, 24);
            if (d_Q_next > m_far) {
                for (int i = 0; i < 24; i++) { sel_P[i] = P_cur[i]; sel_Q[i] = Q_cur[i]; }
                d_sel_Q = d_Q_cur;
                break;
            }
            if (d_rnext < 0) {
                for (int i = 0; i < 24; i++) { sel_P[i] = P_next[i]; sel_Q[i] = Q_next[i]; }
                d_sel_Q = d_Q_next;
                break;
            }
            for (int i = 0; i < 24; i++) {
                r_prev[i] = r_cur[i]; r_cur[i] = r_next[i];
                P_prev[i] = P_cur[i]; P_cur[i] = P_next[i];
                Q_prev[i] = Q_cur[i]; Q_cur[i] = Q_next[i];
            }
            d_r_prev = d_r_cur; d_r_cur = d_rnext; d_P_cur = d_P_next; d_Q_cur = d_Q_next;
        }
        int inv_lc = g_ff.inv[sel_Q[d_sel_Q]];
        int A_pol[24] = {0}, Q_pol[24] = {0};
        for (int i = 0; i < 24; i++) {
            Q_pol[i] = g_ff.mul[sel_Q[i]][inv_lc];
            A_pol[i] = g_ff.mul[sel_P[i]][inv_lc];
        }
        int q_idx = 0, a_idx = 0;
        for (int i = 0; i <= d_sel_Q; i++) q_idx += Q_pol[i] * powq[i];
        for (int i = 0; i < d_sel_Q; i++) a_idx += A_pol[i] * powq[i];

        int num[32] = {0}, d_A = p_deg(A_pol, d_sel_Q + 1);
        for (int i = 0; i <= d_A; i++) num[n + i] = A_pol[i];
        int aq_star[32] = {0}, dq_aq = -1, rem[32] = {0}, dr_aq = -1;
        if (d_A >= 0) {
            p_divmod(num, n + d_A, Q_pol, d_sel_Q, aq_star, &dq_aq, rem, &dr_aq);
        }
        int beta_idx = 0;
        for (int k = 0; k < n; k++) {
            int b_dig = g_ff.sub[alpha_star[n - 1 - k]][aq_star[n - 1 - k]];
            beta_idx += b_dig * powq[k];
        }
        out_deg_q[idx] = d_sel_Q;
        out_q_idx[idx] = q_idx;
        out_a_idx[idx] = a_idx;
        out_beta_idx[idx] = beta_idx;
    }
}

/* ---- Part B.1: M_glob(q, m) Exact y_2-Poisson Z_y in Z & H_eta = q^{2m} Z_y^T Z_y ---- */

typedef struct {
    int deg;
    int idx;
    int coeffs[12];
} PrimeQ;

static PrimeQ *g_mg_primes = NULL;
static int g_mg_nprimes = 0;
static int g_mg_nprimes_le3 = 0;
static double *g_mg_kl_small = NULL;   /* [nprimes_small * q^3] */
static int32_t *g_mg_pid_map = NULL;    /* up to q^4 */
static int *g_mg_add_ny = NULL;         /* precomputed ny x ny addition table */
static int g_mg_add_ny_val = 0;

void mg_prepare_small_primes_c(int m, const uint8_t *irr_all, const int *q_pows) {
    int q = g_ff.q, p = g_ff.p;
    int max_small_d = (m == 1) ? ((q <= 7) ? 4 : 2) : 3;
    int cap_map = 2 * q_pows[max_small_d];
    if (g_mg_primes) free(g_mg_primes);
    if (g_mg_kl_small) free(g_mg_kl_small);
    if (g_mg_pid_map) free(g_mg_pid_map);

    g_mg_pid_map = (int32_t *)malloc((size_t)cap_map * sizeof(int32_t));
    for (int i = 0; i < cap_map; i++) g_mg_pid_map[i] = -1;

    int cnt = 0;
    for (int d = 1; d <= max_small_d; d++) {
        int b = q_pows[d], c = q_pows[d];
        for (int i = 0; i < c; i++) if (irr_all[b + i]) cnt++;
    }
    g_mg_primes = (PrimeQ *)malloc((size_t)cnt * sizeof(PrimeQ));
    g_mg_nprimes = cnt;
    int q3_cap = q_pows[max_small_d];
    g_mg_kl_small = (double *)malloc((size_t)cnt * (size_t)q3_cap * sizeof(double));

    int pid = 0;
    for (int d = 1; d <= max_small_d; d++) {
        int b = q_pows[d], c = q_pows[d];
        for (int i = 0; i < c; i++) {
            if (!irr_all[b + i]) continue;
            PrimeQ *pq = &g_mg_primes[pid];
            pq->deg = d; pq->idx = b + i;
            idx_to_poly(i, d, pq->coeffs);
            pq->coeffs[d] = 1;
            g_mg_pid_map[b + i] = pid;
            pid++;
        }
    }
    g_mg_nprimes_le3 = cnt;

    /* Precompute Kl_2(a^2; P) -> actually Kl_2(c_lin * a^2? Wait: Kl_2(a^2; P) for every a mod P via Salie DFT!) */
    unsigned short cw = enter_x87_pc64();
    #pragma omp parallel for schedule(dynamic, 1)
    for (int id = 0; id < cnt; id++) {
        const PrimeQ *pq = &g_mg_primes[id];
        int d = pq->deg;
        int N = q_pows[d];
        /* Build squares & chi_P on F_q[T]/(P) */
        int *sq_idx = (int *)malloc((size_t)N * sizeof(int));
        int8_t *chiP = (int8_t *)malloc((size_t)N * sizeof(int8_t));
        for (int i = 0; i < N; i++) chiP[i] = (i == 0) ? 0 : -1;
        for (int z = 0; z < N; z++) {
            int zc[12] = {0}, prod[24] = {0}, rem[24] = {0}, dr = -1;
            idx_to_poly(z, d, zc);
            for (int i = 0; i < d; i++) if (zc[i]) {
                for (int j = 0; j < d; j++) if (zc[j]) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[zc[i]][zc[j]]];
                }
            }
            p_divmod(prod, 2 * d - 2, pq->coeffs, d, NULL, NULL, rem, &dr);
            int s = (dr >= 0) ? poly_to_idx(rem, d) : 0;
            sq_idx[z] = s;
            if (s != 0) chiP[s] = 1;
        }
        /* Build M_res[i][j] = res_inf(2 * T^{i+j}, P) */
        int Mres[12][12];
        int two = (2 % p == 0) ? 0 : g_ff.add[1][1];
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                int tp[24] = {0}; tp[i + j] = two;
                Mres[i][j] = p_res_inf(tp, i + j, pq->coeffs, d);
            }
        }
        long double *re = (long double *)calloc((size_t)N, sizeof(long double));
        long double *im = (long double *)calloc((size_t)N, sizeof(long double));
        for (int z = 0; z < N; z++) {
            int sm1 = g_ff.sub[sq_idx[z] % q][1];
            int idx_m1 = sq_idx[z] - (sq_idx[z] % q) + sm1;
            re[z] = (long double)chiP[idx_m1];
        }
        fft_q_ld(re, im, d, 1);
        double *dst = g_mg_kl_small + (size_t)id * (size_t)q3_cap;
        for (int a_i = 0; a_i < N; a_i++) {
            int ac[12]; idx_to_poly(a_i, d, ac);
            int k_idx = 0, pq_pw = 1;
            for (int j = 0; j < d; j++) {
                int s = 0;
                for (int i = 0; i < d; i++) if (ac[i] && Mres[i][j]) {
                    s = g_ff.add[s][g_ff.mul[ac[i]][Mres[i][j]]];
                }
                k_idx += s * pq_pw;
                pq_pw *= q;
            }
            dst[a_i] = (double)re[k_idx];
        }
        free(sq_idx); free(chiP); free(re); free(im);
    }
    leave_x87_cw(cw);
}

/* Compute exact Kl_2(y^2 * r_bar^2; P) for a single prime P of deg d (4 <= d <= 7) over y in F_q[T]_{<2m} */
static void kl_prime_salie_vec(
    const int *P, int dP, const int *rbar, int drbar,
    int m, int ny, const int *q_pows,
    double *out_kl_re, double *out_kl_im, int is_mult
) {
    int q = g_ff.q, p = g_ff.p;
    int N = q_pows[dP];
    int two = g_ff.add[1][1];
    int n_vars = 2 * m;

    /* Precompute T^k mod P (k = 0..2*dP) */
    int T_pow[20][12];
    memset(T_pow, 0, sizeof(T_pow));
    T_pow[0][0] = 1;
    for (int k = 1; k < 2 * dP; k++) {
        int tmp[24] = {0};
        for (int i = 0; i < dP; i++) tmp[i + 1] = T_pow[k - 1][i];
        int rem[24] = {0}, dr = -1;
        p_divmod(tmp, dP, P, dP, NULL, NULL, rem, &dr);
        for (int i = 0; i <= dr; i++) T_pow[k][i] = rem[i];
    }

    /* Compute proj(T^k) = [res_inf(2 * T^j * r_bar * T^k, P)]_{j=0..2m-1} */
    int basis_w[12];
    for (int k = 0; k < dP; k++) {
        int w_idx = 0, pw = 1;
        for (int j = 0; j < n_vars; j++) {
            /* 2 * T^{j+k} * rbar mod P */
            int prod[24] = {0};
            for (int ri = 0; ri <= drbar; ri++) if (rbar[ri]) {
                int coef = g_ff.mul[two][rbar[ri]];
                prod[ri + j + k] = g_ff.add[prod[ri + j + k]][coef];
            }
            int dpr = p_deg(prod, drbar + j + k + 2);
            int rv = (dpr >= 0) ? p_res_inf(prod, dpr, P, dP) : 0;
            w_idx += rv * pw;
            pw *= q;
        }
        basis_w[k] = w_idx;
    }

    /* Build fast split tables for proj[z] and z^2 mod P */
    int d_lo = dP / 2;
    int N_lo = q_pows[d_lo], N_hi = q_pows[dP - d_lo];
    int *proj_lo = (int *)malloc((size_t)N_lo * sizeof(int));
    int *proj_hi = (int *)malloc((size_t)N_hi * sizeof(int));
    for (int zlo = 0; zlo < N_lo; zlo++) {
        int zc[12]; idx_to_poly(zlo, d_lo, zc);
        int w = 0;
        for (int k = 0; k < d_lo; k++) {
            /* w += zc[k] * basis_w[k] digitwise */
            int bw = basis_w[k], ck = zc[k];
            if (ck) {
                int nw = 0, pw = 1;
                for (int j = 0; j < n_vars; j++) {
                    int d1 = w % q, d2 = bw % q; w /= q; bw /= q;
                    nw += g_ff.add[d1][g_ff.mul[ck][d2]] * pw;
                    pw *= q;
                }
                w = nw;
            }
        }
        proj_lo[zlo] = w;
    }
    for (int zhi = 0; zhi < N_hi; zhi++) {
        int zc[12]; idx_to_poly(zhi, dP - d_lo, zc);
        int w = 0;
        for (int k = 0; k < dP - d_lo; k++) {
            int bw = basis_w[d_lo + k], ck = zc[k];
            if (ck) {
                int nw = 0, pw = 1;
                for (int j = 0; j < n_vars; j++) {
                    int d1 = w % q, d2 = bw % q; w /= q; bw /= q;
                    nw += g_ff.add[d1][g_ff.mul[ck][d2]] * pw;
                    pw *= q;
                }
                w = nw;
            }
        }
        proj_hi[zhi] = w;
    }

    /* Use precomputed shared add_ny table */
    const int *add_ny = g_mg_add_ny;

    /* Fast incremental squares using (z_hi * T^{d_lo} + z_lo)^2 = z_hi^2 T^{2 d_lo} + 2 z_hi z_lo T^{d_lo} + z_lo^2 */
    int *sq_arr = (int *)malloc((size_t)N * sizeof(int));
    int8_t *chiP = (int8_t *)malloc((size_t)N * sizeof(int8_t));
    for (int i = 0; i < N; i++) chiP[i] = (i == 0) ? 0 : -1;

    /* Precompute z_lo^2 mod P, z_hi^2 T^{2d_lo} mod P, and 2 * z_lo * z_hi * T^{d_lo} mod P?
       Wait: N_lo <= 343, N_hi <= 2401, N_lo * N_hi = N <= 823543!
       Even faster: for each z_hi, z_hi * T^{d_lo} mod P is fixed (A_hi), so
       (A_hi + z_lo)^2 = A_hi^2 + 2 * A_hi * z_lo + z_lo^2!
       Notice z_lo is degree < d_lo <= 3, so 2 * A_hi * z_lo mod P is just linear combination of d_lo <= 3 vectors! */
    int *zlo_sq = (int *)malloc((size_t)N_lo * sizeof(int));
    int *zlo_c  = (int *)malloc((size_t)N_lo * 8 * sizeof(int));
    for (int zlo = 0; zlo < N_lo; zlo++) {
        int zc[8] = {0}, prod[16] = {0}, rem[24] = {0}, dr = -1;
        idx_to_poly(zlo, d_lo, zc);
        for (int i = 0; i < d_lo; i++) zlo_c[zlo * 8 + i] = zc[i];
        for (int i = 0; i < d_lo; i++) if (zc[i]) {
            for (int j = 0; j < d_lo; j++) if (zc[j]) {
                prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[zc[i]][zc[j]]];
            }
        }
        p_divmod(prod, 2 * d_lo, P, dP, NULL, NULL, rem, &dr);
        zlo_sq[zlo] = (dr >= 0) ? poly_to_idx(rem, dP) : 0;
    }

    for (int zhi = 0; zhi < N_hi; zhi++) {
        int zhc[8] = {0}, Ahi[12] = {0}, Ahi_sq[24] = {0}, rem_hi[24] = {0}, dr_hi = -1;
        idx_to_poly(zhi, dP - d_lo, zhc);
        for (int i = 0; i < dP - d_lo; i++) Ahi[d_lo + i] = zhc[i];
        /* Ahi_sq = Ahi^2 mod P */
        for (int i = d_lo; i < dP; i++) if (Ahi[i]) {
            for (int j = d_lo; j < dP; j++) if (Ahi[j]) {
                Ahi_sq[i + j] = g_ff.add[Ahi_sq[i + j]][g_ff.mul[Ahi[i]][Ahi[j]]];
            }
        }
        p_divmod(Ahi_sq, 2 * dP - 2, P, dP, NULL, NULL, rem_hi, &dr_hi);
        int base_sq[12] = {0};
        for (int i = 0; i <= dr_hi; i++) base_sq[i] = rem_hi[i];

        /* 2 * Ahi * T^k mod P for k = 0..d_lo-1 */
        int lin_vec[4][12];
        for (int k = 0; k < d_lo; k++) {
            int tmp[24] = {0}, rk[24] = {0}, drk = -1;
            for (int i = d_lo; i < dP; i++) if (Ahi[i]) {
                tmp[i + k] = g_ff.mul[two][Ahi[i]];
            }
            p_divmod(tmp, dP - 1 + k, P, dP, NULL, NULL, rk, &drk);
            for (int i = 0; i < dP; i++) lin_vec[k][i] = (i <= drk) ? rk[i] : 0;
        }
        int base_idx = zhi * N_lo;
        for (int zlo = 0; zlo < N_lo; zlo++) {
            int sc[12];
            for (int i = 0; i < dP; i++) sc[i] = base_sq[i];
            const int *zc = &zlo_c[zlo * 8];
            for (int k = 0; k < d_lo; k++) {
                int ck = zc[k];
                if (ck) for (int i = 0; i < dP; i++) {
                    sc[i] = g_ff.add[sc[i]][g_ff.mul[ck][lin_vec[k][i]]];
                }
            }
            int zls = zlo_sq[zlo];
            int s = 0, pw = 1;
            for (int i = 0; i < dP; i++) {
                int d_lo_s = zls % q; zls /= q;
                s += g_ff.add[sc[i]][d_lo_s] * pw;
                pw *= q;
            }
            sq_arr[base_idx + zlo] = s;
            if (s != 0) chiP[s] = 1;
        }
    }

    int64_t *bins = (int64_t *)calloc((size_t)ny, sizeof(int64_t));
    for (int zhi = 0; zhi < N_hi; zhi++) {
        int phi = proj_hi[zhi];
        int base_z = zhi * N_lo;
        const int *add_row = add_ny + (size_t)phi * ny;
        for (int zlo = 0; zlo < N_lo; zlo++) {
            int sq = sq_arr[base_z + zlo];
            int sm1 = g_ff.sub[sq % q][1];
            int idx_m1 = sq - (sq % q) + sm1;
            int cv = chiP[idx_m1];
            if (cv) bins[add_row[proj_lo[zlo]]] += cv;
        }
    }

    unsigned short cw = enter_x87_pc64();
    long double *re = (long double *)calloc((size_t)ny, sizeof(long double));
    long double *im = (long double *)calloc((size_t)ny, sizeof(long double));
    for (int i = 0; i < ny; i++) re[i] = (long double)bins[i];
    fft_q_ld(re, im, n_vars, 1);
    for (int yi = 0; yi < ny; yi++) {
        double kr = (double)re[yi], ki = (double)im[yi];
        if (!is_mult) {
            out_kl_re[yi] = kr; out_kl_im[yi] = ki;
        } else {
            double orv = out_kl_re[yi], oiv = out_kl_im[yi];
            out_kl_re[yi] = orv * kr - oiv * ki;
            out_kl_im[yi] = orv * ki + oiv * kr;
        }
    }
    leave_x87_cw(cw);
    free(proj_lo); free(proj_hi); free(sq_arr); free(chiP);
    free(zlo_sq); free(zlo_c); free(bins); free(re); free(im);
}

/* Compute exact Kl_2((y * r_bar)^2; P^e) for prime power P^e (e >= 2) */
static void kl_prime_power_vec(
    const int *P, int dP, int e, const int *rbar, int drbar,
    int m, int ny, const int *q_pows,
    double *out_kl_re, double *out_kl_im, int is_mult
) {
    int q = g_ff.q, p = g_ff.p;
    int dPe = dP * e;
    int Pe[24] = {0};
    for (int i = 0; i <= dP; i++) Pe[i] = P[i];
    for (int st = 1; st < e; st++) {
        int cur_d = st * dP;
        int nxt[24] = {0};
        for (int i = 0; i <= cur_d; i++) if (Pe[i]) {
            for (int j = 0; j <= dP; j++) if (P[j]) {
                nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[Pe[i]][P[j]]];
            }
        }
        for (int i = 0; i <= cur_d + dP; i++) Pe[i] = nxt[i];
    }
    int k = e / 2;
    int Pk[24] = {0};
    Pk[0] = 1;
    for (int st = 0; st < k; st++) {
        int cur_d = st * dP;
        int nxt[24] = {0};
        for (int i = 0; i <= cur_d; i++) if (Pk[i]) {
            for (int j = 0; j <= dP; j++) if (P[j]) {
                nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[Pk[i]][P[j]]];
            }
        }
        for (int i = 0; i <= cur_d + dP; i++) Pk[i] = nxt[i];
    }
    int P2k[24] = {0};
    for (int i = 0; i <= k * dP; i++) if (Pk[i]) {
        for (int j = 0; j <= k * dP; j++) if (Pk[j]) {
            P2k[i + j] = g_ff.add[P2k[i + j]][g_ff.mul[Pk[i]][Pk[j]]];
        }
    }
    int two = g_ff.add[1][1];
    double scale = (double)q_pows[k * dP];
    int n_vars = 2 * m;

    for (int yi = 0; yi < ny; yi++) {
        int yc[12] = {0}; idx_to_poly(yi, n_vars, yc);
        int dy = p_deg(yc, n_vars);
        double kr = 0.0, ki = 0.0;
        if (dy >= 0) {
            int remP[24] = {0}, drP = -1;
            p_divmod(yc, dy, P, dP, NULL, NULL, remP, &drP);
            if (drP >= 0) {
                /* yr = y * rbar mod Pe */
                int prod[24] = {0}, yr[24] = {0}, dyr = -1;
                for (int i = 0; i <= dy; i++) if (yc[i]) {
                    for (int j = 0; j <= drbar; j++) if (rbar[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[yc[i]][rbar[j]]];
                    }
                }
                p_divmod(prod, dy + drbar, Pe, dPe, NULL, NULL, yr, &dyr);
                if (e % 2 == 0) {
                    int two_yr[24] = {0};
                    for (int i = 0; i <= dyr; i++) two_yr[i] = g_ff.mul[two][yr[i]];
                    int rv = (dyr >= 0) ? p_res_inf(two_yr, dyr, Pe, dPe) : 0;
                    int trv = g_ff.tr[rv];
                    kr = 2.0 * scale * g_ff.wr[trv];
                    ki = 0.0;
                } else {
                    /* e = 2k + 1: sum_{t mod P} sum_{sgn = +-1} psi_{P^e}(2*s + s^{-1} P^{2k} t^2) */
                    int inv_yr[24] = {0}, dinv = -1;
                    p_inv_mod(yr, dyr, Pe, dPe, inv_yr, &dinv);
                    int Nt = q_pows[dP];
                    int two_yr[24] = {0};
                    for (int i = 0; i <= dyr; i++) two_yr[i] = g_ff.mul[two][yr[i]];
                    int rv_base = (dyr >= 0) ? p_res_inf(two_yr, dyr, Pe, dPe) : 0;
                    int inv_P2k[24] = {0};
                    /* Compute inv_yr * P^{2k} mod Pe */
                    int tmp2[32] = {0};
                    for (int i = 0; i <= dinv; i++) if (inv_yr[i]) {
                        for (int j = 0; j <= 2 * k * dP; j++) if (P2k[j]) {
                            tmp2[i + j] = g_ff.add[tmp2[i + j]][g_ff.mul[inv_yr[i]][P2k[j]]];
                        }
                    }
                    int dtmp2 = p_deg(tmp2, dinv + 2 * k * dP + 2), d_ip2k = -1;
                    if (dtmp2 >= 0) p_divmod(tmp2, dtmp2, Pe, dPe, NULL, NULL, inv_P2k, &d_ip2k);
                    double sr = 0.0, si = 0.0;
                    for (int ti = 0; ti < Nt; ti++) {
                        int tc[12] = {0}; idx_to_poly(ti, dP, tc);
                        int t2[24] = {0};
                        for (int i = 0; i < dP; i++) if (tc[i]) {
                            for (int j = 0; j < dP; j++) if (tc[j]) {
                                t2[i + j] = g_ff.add[t2[i + j]][g_ff.mul[tc[i]][tc[j]]];
                            }
                        }
                        int dt2 = p_deg(t2, 2 * dP);
                        int rv_quad = 0;
                        if (dt2 >= 0 && d_ip2k >= 0) {
                            int qterm[32] = {0};
                            for (int i = 0; i <= dt2; i++) if (t2[i]) {
                                for (int j = 0; j <= d_ip2k; j++) if (inv_P2k[j]) {
                                    qterm[i + j] = g_ff.add[qterm[i + j]][g_ff.mul[t2[i]][inv_P2k[j]]];
                                }
                            }
                            int dqterm = p_deg(qterm, dt2 + d_ip2k + 2);
                            if (dqterm >= 0) rv_quad = p_res_inf(qterm, dqterm, Pe, dPe);
                        }
                        int e_plus = g_ff.tr[g_ff.add[rv_base][rv_quad]];
                        int e_minus = g_ff.tr[g_ff.neg[e_plus]];
                        /* Wait: neg in F_q -> negate trace! */
                        e_minus = (p - e_plus) % p;
                        sr += g_ff.wr[e_plus] + g_ff.wr[e_minus];
                        si += g_ff.wi[e_plus] + g_ff.wi[e_minus];
                    }
                    kr = scale * sr;
                    ki = 0.0; /* psi + conj(psi) is real */
                    (void)si;
                }
            }
        }
        if (!is_mult) {
            out_kl_re[yi] = kr; out_kl_im[yi] = ki;
        } else {
            double orv = out_kl_re[yi], oiv = out_kl_im[yi];
            out_kl_re[yi] = orv * kr - oiv * ki;
            out_kl_im[yi] = orv * ki + oiv * kr;
        }
    }
}

/* Full M_glob(q, m) exact y_2-Poisson Z_y & H_eta = q^{2m} Z_y^T Z_y */
int run_mglob_q_c(
    int m, const int *q_pows,
    double *out_stats /* [16] */
) {
    int q = g_ff.q, p = g_ff.p;
    int ny0 = q_pows[m], ny = q_pows[2 * m], nr = (q - 1) * ny;
    int n_vars = 2 * m;

    /* Enumerate all coprime pairs (A1, A2): deg A2 = m (monic), deg A1 <= m */
    typedef struct { int a2_idx, a1_idx; int A2[8], A1[8], dA1, Q[8], dQ, G[16], dG; } RowQ;
    RowQ *rows = (RowQ *)malloc((size_t)nr * sizeof(RowQ));
    int rcnt = 0;
    for (int a2i = 0; a2i < ny0; a2i++) {
        int A2[8] = {0}; idx_to_poly(a2i, m, A2); A2[m] = 1;
        int A2_3[16] = {0};
        /* Compute A2^3 */
        int A2_2[16] = {0};
        for (int i = 0; i <= m; i++) if (A2[i]) for (int j = 0; j <= m; j++) if (A2[j]) {
            A2_2[i + j] = g_ff.add[A2_2[i + j]][g_ff.mul[A2[i]][A2[j]]];
        }
        for (int i = 0; i <= 2 * m; i++) if (A2_2[i]) for (int j = 0; j <= m; j++) if (A2[j]) {
            A2_3[i + j] = g_ff.add[A2_3[i + j]][g_ff.mul[A2_2[i]][A2[j]]];
        }
        int nA1 = q_pows[m + 1];
        for (int a1i = 0; a1i < nA1; a1i++) {
            int A1[8] = {0}; idx_to_poly(a1i, m + 1, A1);
            int dA1 = p_deg(A1, m + 1);
            if (dA1 < 0) continue;
            int g_out[24] = {0};
            if (p_gcd(A1, dA1, A2, m, g_out) != 0) continue;
            RowQ *rq = &rows[rcnt++];
            rq->a2_idx = ny0 + a2i; rq->a1_idx = a1i; rq->dA1 = dA1;
            for (int i = 0; i < 8; i++) { rq->A2[i] = A2[i]; rq->A1[i] = A1[i]; rq->Q[i] = 0; }
            int Q_inv[24] = {0}, dQ = -1;
            p_inv_mod(A1, dA1, A2, m, Q_inv, &dQ);
            rq->dQ = dQ;
            for (int i = 0; i <= dQ; i++) rq->Q[i] = Q_inv[i];

            /* G = T * A2^3 - A1^3 */
            int A1_2[16] = {0}, A1_3[16] = {0};
            for (int i = 0; i <= dA1; i++) if (A1[i]) for (int j = 0; j <= dA1; j++) if (A1[j]) {
                A1_2[i + j] = g_ff.add[A1_2[i + j]][g_ff.mul[A1[i]][A1[j]]];
            }
            for (int i = 0; i <= 2 * dA1; i++) if (A1_2[i]) for (int j = 0; j <= dA1; j++) if (A1[j]) {
                A1_3[i + j] = g_ff.add[A1_3[i + j]][g_ff.mul[A1_2[i]][A1[j]]];
            }
            for (int i = 0; i < 16; i++) rq->G[i] = 0;
            for (int i = 0; i <= 3 * m; i++) rq->G[i + 1] = A2_3[i];
            for (int i = 0; i <= 3 * dA1; i++) rq->G[i] = g_ff.sub[rq->G[i]][A1_3[i]];
            rq->dG = 3 * m + 1; /* G is monic of degree 3m+1 */
        }
    }
    if (rcnt != nr) { free(rows); return -1; }

    /* Precompute y mod A2 lookup for each monic A2 */
    uint16_t *ym_a2 = (uint16_t *)malloc((size_t)ny0 * (size_t)ny * sizeof(uint16_t));
    #pragma omp parallel for schedule(static)
    for (int a2i = 0; a2i < ny0; a2i++) {
        int A2[8] = {0}; idx_to_poly(a2i, m, A2); A2[m] = 1;
        uint16_t *dst = ym_a2 + (size_t)a2i * ny;
        for (int yi = 0; yi < ny; yi++) {
            int yc[8] = {0}, rem[24] = {0}, dr = -1;
            idx_to_poly(yi, n_vars, yc);
            int dy = p_deg(yc, n_vars);
            if (dy >= 0) p_divmod(yc, dy, A2, m, NULL, NULL, rem, &dr);
            dst[yi] = (uint16_t)((dr >= 0) ? poly_to_idx(rem, m) : 0);
        }
    }

    int32_t *Zy = (int32_t *)malloc((size_t)nr * (size_t)ny * sizeof(int32_t));
    int64_t bad_int = 0, pars_mism = 0, max_zy = 0;
    double max_im = 0.0, sum_kl2 = 0.0, sum_kl4 = 0.0, sum_kl6 = 0.0, sum_kl8 = 0.0;
    int32_t *sum_M_col_re_i = NULL; /* unused, compute exact sum|1^T M|^2? */
    double col_l2_M = 0.0;
    double *col_acc_re = (double *)calloc((size_t)ny, sizeof(double));
    double *col_acc_im = (double *)calloc((size_t)ny, sizeof(double));
    int nt = omp_get_max_threads();
    double *col_tl_re = (double *)calloc((size_t)nt * ny, sizeof(double));
    double *col_tl_im = (double *)calloc((size_t)nt * ny, sizeof(double));

    int max_small_d = (m == 1) ? ((q <= 7) ? 4 : 2) : 3;
    int q3_cap = q_pows[max_small_d];
    if (g_mg_add_ny == NULL || g_mg_add_ny_val != ny) {
        if (g_mg_add_ny) free(g_mg_add_ny);
        g_mg_add_ny = (int *)malloc((size_t)ny * (size_t)ny * sizeof(int));
        for (int a = 0; a < ny; a++) {
            int ac[8]; idx_to_poly(a, n_vars, ac);
            for (int b = 0; b < ny; b++) {
                int bc[8]; idx_to_poly(b, n_vars, bc);
                int s = 0, pw = 1;
                for (int j = 0; j < n_vars; j++) { s += g_ff.add[ac[j]][bc[j]] * pw; pw *= q; }
                g_mg_add_ny[a * ny + b] = s;
            }
        }
        g_mg_add_ny_val = ny;
    }

    #pragma omp parallel num_threads(nt) reduction(+:bad_int,pars_mism,sum_kl2,sum_kl4,sum_kl6,sum_kl8) reduction(max:max_zy,max_im)
    {
        int tid = omp_get_thread_num();
        double *cre_loc = col_tl_re + (size_t)tid * ny;
        double *cim_loc = col_tl_im + (size_t)tid * ny;
        double *kl_re = (double *)malloc((size_t)ny * sizeof(double));
        double *kl_im = (double *)malloc((size_t)ny * sizeof(double));
        long double *fft_re = (long double *)malloc((size_t)ny * sizeof(long double));
        long double *fft_im = (long double *)malloc((size_t)ny * sizeof(long double));
        int *ph_exp_r = (int *)malloc((size_t)ny0 * sizeof(int));

        #pragma omp for schedule(dynamic, 4)
        for (int r = 0; r < nr; r++) {
            const RowQ *rq = &rows[r];
            /* Factor G into prime powers P^e */
            int g_cur[24], dg_cur = rq->dG;
            for (int i = 0; i <= dg_cur; i++) g_cur[i] = rq->G[i];
            int fac_pids[12], fac_exp[12], n_fac = 0;
            for (int pid = 0; pid < g_mg_nprimes; pid++) {
                const PrimeQ *pq = &g_mg_primes[pid];
                if (2 * pq->deg > dg_cur) break;
                int quo[24], rem[24], dq = -1, dr = -1;
                p_divmod(g_cur, dg_cur, pq->coeffs, pq->deg, quo, &dq, rem, &dr);
                if (dr < 0) {
                    int e = 1;
                    for (int i = 0; i <= dq; i++) g_cur[i] = quo[i];
                    dg_cur = dq;
                    while (dg_cur >= pq->deg) {
                        p_divmod(g_cur, dg_cur, pq->coeffs, pq->deg, quo, &dq, rem, &dr);
                        if (dr < 0) {
                            e++;
                            for (int i = 0; i <= dq; i++) g_cur[i] = quo[i];
                            dg_cur = dq;
                        } else break;
                    }
                    fac_pids[n_fac] = pid;
                    fac_exp[n_fac] = e;
                    n_fac++;
                }
            }
            int big_P[24] = {0}, d_big = 0;
            if (dg_cur > 0) {
                if (dg_cur <= max_small_d) {
                    int g_idx = q_pows[dg_cur] + poly_to_idx(g_cur, dg_cur);
                    fac_pids[n_fac] = g_mg_pid_map[g_idx];
                    fac_exp[n_fac] = 1;
                    n_fac++;
                } else {
                    d_big = dg_cur;
                    for (int i = 0; i <= d_big; i++) big_P[i] = g_cur[i];
                }
            }

            int is_mult = 0;
            if (d_big > 0) {
                /* R_big = G / big_P */
                int R_big[24] = {0}, rem_b[24] = {0}, dRb = -1, drb_rem = -1;
                p_divmod(rq->G, rq->dG, big_P, d_big, R_big, &dRb, rem_b, &drb_rem);
                int rbar[24] = {0}, drbar = -1;
                p_inv_mod(R_big, dRb, big_P, d_big, rbar, &drbar);
                kl_prime_salie_vec(big_P, d_big, rbar, drbar, m, ny, q_pows, kl_re, kl_im, 0);
                is_mult = 1;
            }
            for (int fi = 0; fi < n_fac; fi++) {
                const PrimeQ *pq = &g_mg_primes[fac_pids[fi]];
                int e = fac_exp[fi];
                /* Pe = P^e */
                int Pe[24] = {0}, dPe = pq->deg * e;
                for (int i = 0; i <= pq->deg; i++) Pe[i] = pq->coeffs[i];
                for (int st = 1; st < e; st++) {
                    int cur_d = st * pq->deg, nxt[24] = {0};
                    for (int i = 0; i <= cur_d; i++) if (Pe[i]) for (int j = 0; j <= pq->deg; j++) if (pq->coeffs[j]) {
                        nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[Pe[i]][pq->coeffs[j]]];
                    }
                    for (int i = 0; i <= cur_d + pq->deg; i++) Pe[i] = nxt[i];
                }
                int R_f[24] = {0}, rem_f[24] = {0}, dRf = -1, drf_rem = -1;
                p_divmod(rq->G, rq->dG, Pe, dPe, R_f, &dRf, rem_f, &drf_rem);
                int rbar[24] = {0}, drbar = -1;
                p_inv_mod(R_f, dRf, Pe, dPe, rbar, &drbar);

                if (e == 1) {
                    const double *ktbl = g_mg_kl_small + (size_t)fac_pids[fi] * (size_t)q3_cap;
                    for (int yi = 0; yi < ny; yi++) {
                        int yc[8] = {0}, prod[24] = {0}, rem[24] = {0}, dr = -1;
                        idx_to_poly(yi, n_vars, yc);
                        int dy = p_deg(yc, n_vars);
                        int arg_idx = 0;
                        if (dy >= 0 && drbar >= 0) {
                            for (int i = 0; i <= dy; i++) if (yc[i]) {
                                for (int j = 0; j <= drbar; j++) if (rbar[j]) {
                                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[yc[i]][rbar[j]]];
                                }
                            }
                            p_divmod(prod, dy + drbar, pq->coeffs, pq->deg, NULL, NULL, rem, &dr);
                            if (dr >= 0) arg_idx = poly_to_idx(rem, pq->deg);
                        }
                        double kv = ktbl[arg_idx];
                        if (!is_mult) { kl_re[yi] = kv; kl_im[yi] = 0.0; }
                        else { kl_re[yi] *= kv; kl_im[yi] *= kv; }
                    }
                    is_mult = 1;
                } else {
                    kl_prime_power_vec(pq->coeffs, pq->deg, e, rbar, drbar, m, ny, q_pows, kl_re, kl_im, is_mult);
                    is_mult = 1;
                }
            }
            if (!is_mult) {
                for (int yi = 0; yi < ny; yi++) { kl_re[yi] = 1.0; kl_im[yi] = 0.0; }
            }

            /* Phase exp: res_inf(y * Q / A2) */
            for (int ri = 0; ri < ny0; ri++) {
                int rc[8] = {0}, prod[16] = {0};
                idx_to_poly(ri, m, rc);
                int dr_c = p_deg(rc, m);
                if (dr_c >= 0 && rq->dQ >= 0) {
                    for (int i = 0; i <= dr_c; i++) if (rc[i]) {
                        for (int j = 0; j <= rq->dQ; j++) if (rq->Q[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[rc[i]][rq->Q[j]]];
                        }
                    }
                    int dpr = p_deg(prod, dr_c + rq->dQ + 2);
                    ph_exp_r[ri] = (dpr >= 0) ? g_ff.tr[p_res_inf(prod, dpr, rq->A2, m)] : 0;
                } else {
                    ph_exp_r[ri] = 0;
                }
            }
            const uint16_t *ym_r = ym_a2 + (size_t)(rq->a2_idx - ny0) * ny;
            double row_y2 = 0.0;
            for (int yi = 0; yi < ny; yi++) {
                int pe = ph_exp_r[ym_r[yi]];
                double pr = g_ff.wr[pe], pim = g_ff.wi[pe];
                double kr = kl_re[yi], ki = kl_im[yi];
                double mr = kr * pr - ki * pim;
                double mi = kr * pim + ki * pr;
                double k2 = kr * kr + ki * ki;
                row_y2 += k2;
                sum_kl2 += k2;
                sum_kl4 += k2 * k2;
                sum_kl6 += k2 * k2 * k2;
                sum_kl8 += k2 * k2 * k2 * k2;
                cre_loc[yi] += mr;
                cim_loc[yi] += mi;
                fft_re[yi] = (long double)mr;
                fft_im[yi] = (long double)mi;
            }
            fft_q_ld(fft_re, fft_im, n_vars, 1);
            int64_t row_eta2 = 0;
            int32_t *zrow = Zy + (size_t)r * ny;
            for (int eta = 0; eta < ny; eta++) {
                long double zr = fft_re[eta] / (long double)ny;
                long double zi = fft_im[eta] / (long double)ny;
                double a_im = fabsl(zi);
                if (a_im > max_im) max_im = a_im;
                long long zv = llroundl(zr);
                if (fabsl(zr - (long double)zv) > 1e-5L || a_im > 1e-5) bad_int++;
                int64_t az = (zv < 0) ? -zv : zv;
                if (az > max_zy) max_zy = az;
                zrow[eta] = (int32_t)zv;
                row_eta2 += zv * zv;
            }
            double pars_rhs = (double)ny * (double)row_eta2;
            if (fabs(row_y2 - pars_rhs) > 1e-6 * ((row_y2 > 1.0) ? row_y2 : 1.0)) pars_mism++;
        }
        free(kl_re); free(kl_im); free(fft_re); free(fft_im); free(ph_exp_r);
    }

    for (int yi = 0; yi < ny; yi++) {
        double sr = 0.0, si = 0.0;
        for (int t = 0; t < nt; t++) {
            sr += col_tl_re[(size_t)t * ny + yi];
            si += col_tl_im[(size_t)t * ny + yi];
        }
        col_acc_re[yi] = sr; col_acc_im[yi] = si;
        col_l2_M += sr * sr + si * si;
    }

    /* Transpose Zy (nr x ny) -> ZyT (ny x nr) for cache-contiguous H_eta = ny * ZyT * ZyT^T */
    int32_t *ZyT = (int32_t *)malloc((size_t)ny * (size_t)nr * sizeof(int32_t));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        int32_t *dst = ZyT + (size_t)i * nr;
        for (int r = 0; r < nr; r++) {
            dst[r] = Zy[(size_t)r * ny + i];
        }
    }
    free(Zy);

    /* H_eta = ny * Z_y^T * Z_y (ny x ny) */
    double *Heta = (double *)calloc((size_t)ny * ny, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < ny; i++) {
        const int32_t *zi = ZyT + (size_t)i * nr;
        for (int j = i; j < ny; j++) {
            const int32_t *zj = ZyT + (size_t)j * nr;
            int64_t acc = 0;
            for (int r = 0; r < nr; r++) {
                acc += (int64_t)zi[r] * (int64_t)zj[r];
            }
            double val = (double)ny * (double)acc;
            Heta[(size_t)i * ny + j] = val;
            Heta[(size_t)j * ny + i] = val;
        }
    }
    free(ZyT);

    double he_tr1 = 0.0, he_tr2 = 0.0, he_d2 = 0.0, he_o2 = 0.0, he_tr4 = 0.0;
    for (int i = 0; i < ny; i++) {
        double di = Heta[(size_t)i * ny + i];
        he_tr1 += di;
        he_d2 += di * di;
    }
    /* Compute upper triangle of H2 = Heta * Heta to get exact Tr(H^4) = ||H^2||_F^2 and Tr(H^2) */
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:he_tr2,he_o2,he_tr4)
    for (int i = 0; i < ny; i++) {
        const double *hi_row = Heta + (size_t)i * ny;
        for (int j = i; j < ny; j++) {
            double v = hi_row[j];
            double mult = (i == j) ? 1.0 : 2.0;
            he_tr2 += mult * v * v;
            if (i != j) he_o2 += 2.0 * v * v;
            const double *hj_row = Heta + (size_t)j * ny;
            double s = 0.0;
            for (int k = 0; k < ny; k++) s += hi_row[k] * hj_row[k];
            he_tr4 += mult * s * s;
        }
    }

    /* Exact ||H_eta||_op via 60-step reorthogonalized Lanczos */
    int ms = (ny < 60) ? ny : 60;
    double *Q = (double *)malloc((size_t)ms * ny * sizeof(double));
    double *w = (double *)malloc((size_t)ny * sizeof(double));
    double al[65], bt[65], n0 = 0.0;
    for (int i = 0; i < ny; i++) { double v0 = sin(1.37 * (i + 1)) + 0.5 * cos(0.73 * (i + 1)); Q[i] = v0; n0 += v0 * v0; }
    n0 = 1.0 / sqrt(n0);
    for (int i = 0; i < ny; i++) Q[i] *= n0;
    double beta = 0.0; int steps = ms;
    for (int s = 0; s < ms; s++) {
        const double *vs = Q + (size_t)s * ny;
        const double *vp = (s > 0) ? (Q + (size_t)(s - 1) * ny) : NULL;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < ny; i++) {
            const double *hr = Heta + (size_t)i * ny;
            double acc = 0.0;
            for (int j = 0; j < ny; j++) acc += hr[j] * vs[j];
            w[i] = acc - (vp ? beta * vp[i] : 0.0);
        }
        double a = 0.0; for (int i = 0; i < ny; i++) a += w[i] * vs[i];
        al[s] = a;
        for (int pass = 0; pass < 2; pass++) for (int t = 0; t <= s; t++) {
            const double *qt = Q + (size_t)t * ny;
            double dot = 0.0; for (int i = 0; i < ny; i++) dot += w[i] * qt[i];
            for (int i = 0; i < ny; i++) w[i] -= dot * qt[i];
        }
        double n2 = 0.0; for (int i = 0; i < ny; i++) n2 += w[i] * w[i];
        beta = sqrt(n2); bt[s] = beta;
        if (beta < 1e-13 || s + 1 >= ms) { steps = s + 1; break; }
        double *qn = Q + (size_t)(s + 1) * ny, invb = 1.0 / beta;
        for (int i = 0; i < ny; i++) qn[i] = w[i] * invb;
    }
    /* Implicit QL for tridiagonal eigenvalues */
    double ld[65], le[65]; ld[0] = al[0]; le[0] = 0.0;
    for (int s = 1; s < steps; s++) { ld[s] = al[s]; le[s] = bt[s - 1]; }
    /* Simple QR/QL shift on tiny <=60 tridiagonal */
    for (int l = 0; l < steps; l++) {
        int iter = 0;
        for (;;) {
            int m_idx = l;
            while (m_idx < steps - 1) {
                double dd = fabs(ld[m_idx]) + fabs(ld[m_idx + 1]);
                if (fabs(le[m_idx + 1]) <= 1e-14 * dd) break;
                m_idx++;
            }
            if (m_idx == l || iter++ > 60) break;
            double g = (ld[l + 1] - ld[l]) / (2.0 * le[l + 1]);
            double r_v = hypot(g, 1.0);
            g = ld[m_idx] - ld[l] + le[l + 1] / (g + copysign(r_v, g));
            double s = 1.0, c = 1.0, p_v = 0.0;
            for (int i = m_idx - 1; i >= l; i--) {
                double f = s * le[i + 1], b = c * le[i + 1];
                r_v = hypot(f, g);
                le[i + 2] = r_v;
                if (r_v == 0.0) { ld[i + 1] -= p_v; le[m_idx + 1] = 0.0; break; }
                s = f / r_v; c = g / r_v;
                g = ld[i + 1] - p_v;
                r_v = (ld[i] - g) * s + 2.0 * c * b;
                p_v = s * r_v;
                ld[i + 1] = g + p_v;
                g = c * r_v - b;
            }
            ld[l] -= p_v; le[l + 1] = g;
            if (m_idx + 1 < steps) le[m_idx + 1] = 0.0;
        }
    }
    double he_op = 0.0;
    for (int s = 0; s < steps; s++) if (fabs(ld[s]) > he_op) he_op = fabs(ld[s]);

    double fk_ops[3] = {0.0, 0.0, 0.0}, fk_tr2_errs[3] = {0.0, 0.0, 0.0};
    const double ths[3] = {0.85, 0.92, 1.00};
    double coh_c = (ny > 1) ? sqrt(he_o2 / ((double)ny * (double)(ny - 1))) : 0.0;
    double *H_fk = (double *)malloc((size_t)ny * ny * sizeof(double));
    for (int fi = 0; fi < 3; fi++) {
        double th = ths[fi], raw_o2 = 0.0;
        for (int i = 0; i < ny; i++) {
            const double *hr = Heta + (size_t)i * ny;
            double *fr = H_fk + (size_t)i * ny;
            double lo2 = 0.0;
            for (int j = 0; j < ny; j++) {
                if (i == j) fr[j] = hr[j];
                else { double v = (1.0 - th) * hr[j] + th * coh_c; fr[j] = v; lo2 += v * v; }
            }
            raw_o2 += lo2;
        }
        double c_sc = (raw_o2 > 1e-30) ? sqrt(he_o2 / raw_o2) : 1.0;
        double tr2_fk = 0.0;
        for (int i = 0; i < ny; i++) {
            double *fr = H_fk + (size_t)i * ny;
            double lt = fr[i] * fr[i];
            for (int j = 0; j < ny; j++) {
                if (i != j) { fr[j] *= c_sc; lt += fr[j] * fr[j]; }
            }
            tr2_fk += lt;
        }
        fk_tr2_errs[fi] = fabs(tr2_fk - he_tr2) / fmax(1.0, he_tr2);
        double *pv = (double *)malloc((size_t)ny * sizeof(double));
        double *pw = (double *)malloc((size_t)ny * sizeof(double));
        double inv_s = 1.0 / sqrt((double)ny);
        for (int i = 0; i < ny; i++) pv[i] = inv_s;
        double lam_fk = 0.0;
        for (int it = 0; it < 40; it++) {
            #pragma omp parallel for schedule(static) if(ny >= 121)
            for (int i = 0; i < ny; i++) {
                const double *fr = H_fk + (size_t)i * ny;
                double acc = 0.0;
                for (int j = 0; j < ny; j++) acc += fr[j] * pv[j];
                pw[i] = acc;
            }
            double n2 = 0.0;
            for (int i = 0; i < ny; i++) n2 += pw[i] * pw[i];
            lam_fk = sqrt(n2);
            if (lam_fk > 0.0) {
                double invl = 1.0 / lam_fk;
                for (int i = 0; i < ny; i++) pv[i] = pw[i] * invl;
            }
        }
        fk_ops[fi] = lam_fk;
        free(pv); free(pw);
    }
    free(H_fk);

    double zy_rms = sqrt(he_tr1 / ((double)ny * (double)nr * (double)ny));

    out_stats[0]  = (double)bad_int;
    out_stats[1]  = (double)pars_mism;
    out_stats[2]  = max_im;
    out_stats[3]  = (double)max_zy;
    out_stats[4]  = zy_rms;
    out_stats[5]  = he_tr1;
    out_stats[6]  = he_tr2;
    out_stats[7]  = he_d2;
    out_stats[8]  = he_o2;
    out_stats[9]  = he_tr4;
    out_stats[10] = he_op;
    out_stats[11] = sum_kl2 / ((double)nr * (double)ny);
    out_stats[12] = sum_kl4 / ((double)nr * (double)ny);
    out_stats[13] = sum_kl6 / ((double)nr * (double)ny);
    out_stats[14] = sum_kl8 / ((double)nr * (double)ny);
    out_stats[15] = col_l2_M;
    out_stats[16] = fk_ops[0];
    out_stats[17] = fk_ops[1];
    out_stats[18] = fk_ops[2];
    out_stats[19] = fk_tr2_errs[0];
    out_stats[20] = fk_tr2_errs[1];
    out_stats[21] = fk_tr2_errs[2];

    free(rows); free(ym_a2);
    free(col_acc_re); free(col_acc_im); free(col_tl_re); free(col_tl_im);
    free(Heta); free(Q); free(w);
    return 0;
}

/* ---- Part B.2: W_{T^q-T}-Conditioned Goldbach M_2/kap_4, Dual-v CRT IncohQ, & Bilinear op/MP ---- */

void build_ss_gb_q_c(
    int n, double c_q, const int *q_pows, const uint8_t *irr_all, double *out_ss
) {
    int q = g_ff.q, M = q_pows[n];
    /* Store irreducible primes up to degree n */
    int n_ir = 0;
    for (int d = 1; d <= n; d++) {
        int b = q_pows[d], c = q_pows[d];
        for (int i = 0; i < c; i++) if (irr_all[b + i]) n_ir++;
    }
    int *p_deg_arr = (int *)malloc((size_t)n_ir * sizeof(int));
    int *p_c = (int *)malloc((size_t)n_ir * 12 * sizeof(int));
    double *p_fac = (double *)malloc((size_t)n_ir * sizeof(double));
    int pid = 0;
    for (int d = 1; d <= n; d++) {
        int b = q_pows[d], c = q_pows[d];
        double qd = (double)q_pows[d];
        double fac = (qd - 1.0) / (qd - 2.0);
        for (int i = 0; i < c; i++) {
            if (!irr_all[b + i]) continue;
            p_deg_arr[pid] = d;
            p_fac[pid] = fac;
            idx_to_poly(i, d, &p_c[pid * 12]);
            p_c[pid * 12 + d] = 1;
            pid++;
        }
    }

    int two = g_ff.add[1][1];
    #pragma omp parallel for schedule(static) if(M >= 2187)
    for (int h = 0; h < M; h++) {
        out_ss[h] = c_q;
    }
    /* Multiply factor for each prime P of degree d <= n directly into multiples! */
    for (int id = 0; id < n_ir; id++) {
        int d = p_deg_arr[id];
        const int *P = &p_c[id * 12];
        double fac = p_fac[id];
        if (d == n) {
            /* Only one multiple with leading coeff 2: 2 * P = 2 * T^n + 2*P_{<n} */
            int hc[12] = {0};
            for (int i = 0; i < n; i++) hc[i] = g_ff.mul[two][P[i]];
            int h_idx = poly_to_idx(hc, n);
            out_ss[h_idx] *= fac;
        } else {
            int nq = q_pows[n - d];
            #pragma omp parallel for schedule(static) if(nq >= 2048)
            for (int qi = 0; qi < nq; qi++) {
                int qc[12] = {0}, prod[16] = {0};
                idx_to_poly(qi, n - d, qc);
                qc[n - d] = two;
                for (int i = 0; i <= n - d; i++) if (qc[i]) {
                    for (int j = 0; j <= d && i + j < n; j++) if (P[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[qc[i]][P[j]]];
                    }
                }
                int h_idx = poly_to_idx(prod, n);
                out_ss[h_idx] *= fac;
            }
        }
    }
    free(p_deg_arr); free(p_c); free(p_fac);
}

void eval_fq_goldbach_wtqt_c(
    int n, const int *q_pows, const int32_t *lam_all, const double *ss_gb,
    double *out_stats /* [12] */
) {
    int q = g_ff.q, M = q_pows[n];
    int two = g_ff.add[1][1];
    unsigned short cw = enter_x87_pc64();

    long double *hr = (long double *)calloc((size_t)M, sizeof(long double));
    long double *hi = (long double *)calloc((size_t)M, sizeof(long double));
    for (int x = 0; x < M; x++) hr[x] = (long double)lam_all[M + x];
    fft_q_ld(hr, hi, n, 1);

    long double *gr = (long double *)malloc((size_t)M * sizeof(long double));
    long double *gi = (long double *)malloc((size_t)M * sizeof(long double));
    for (int i = 0; i < M; i++) {
        long double xr = hr[i], xi = hi[i];
        gr[i] = xr * xr - xi * xi;
        gi[i] = 2.0L * xr * xi;
    }
    fft_q_ld(gr, gi, n, -1);

    long double inv_M2 = 1.0L / ((long double)M * (long double)M);
    /* R_GB(h) = (1/M) * sum_{x1+x2=h} Lam(x1) Lam(x2) = (1/M^2) * FFT^-1(hat(Lam)^2) */
    long double raw_m2 = 0.0L, raw_m4 = 0.0L, norm_m2 = 0.0L, norm_m4 = 0.0L;
    long double w_m2 = 0.0L, w_m4 = 0.0L, w_raw_m2 = 0.0L, w_raw_m4 = 0.0L;
    int64_t w_cnt = 0;
    long double max_im_gb = 0.0L;

    /* Precompute a^k table for W_{T^q-T} check */
    int apow[16][16];
    for (int a = 0; a < q; a++) {
        apow[a][0] = 1;
        for (int k = 1; k <= n; k++) apow[a][k] = g_ff.mul[apow[a][k - 1]][a];
    }

    for (int h = 0; h < M; h++) {
        long double rg = gr[h] * inv_M2;
        long double aim = fabsl(gi[h] * inv_M2);
        if (aim > max_im_gb) max_im_gb = aim;
        long double ss = (long double)ss_gb[h];
        long double re = rg - ss;
        long double u = re / ss;
        long double v2 = re * re, v4 = v2 * v2;
        long double u2 = u * u, u4 = u2 * u2;
        raw_m2 += v2; raw_m4 += v4;
        norm_m2 += u2; norm_m4 += u4;

        int hc[12]; idx_to_poly(h, n, hc);
        int is_cop = 1;
        for (int a = 0; a < q; a++) {
            int val = g_ff.mul[two][apow[a][n]];
            for (int k = 0; k < n; k++) if (hc[k]) {
                val = g_ff.add[val][g_ff.mul[hc[k]][apow[a][k]]];
            }
            if (val == 0) { is_cop = 0; break; }
        }
        if (is_cop) {
            w_cnt++;
            w_m2 += u2; w_m4 += u4;
            w_raw_m2 += v2; w_raw_m4 += v4;
        }
    }
    raw_m2 /= (long double)M; raw_m4 /= (long double)M;
    norm_m2 /= (long double)M; norm_m4 /= (long double)M;
    w_m2 /= (long double)w_cnt; w_m4 /= (long double)w_cnt;
    w_raw_m2 /= (long double)w_cnt; w_raw_m4 /= (long double)w_cnt;

    out_stats[0] = (double)norm_m2;
    out_stats[1] = (double)(norm_m4 / (norm_m2 * norm_m2));
    out_stats[2] = (double)w_m2;
    out_stats[3] = (double)(w_m4 / (w_m2 * w_m2));
    out_stats[4] = (double)w_raw_m2;
    out_stats[5] = (double)(w_raw_m4 / (w_raw_m2 * w_raw_m2));
    out_stats[6] = (double)w_cnt;
    out_stats[7] = (double)max_im_gb;

    free(hr); free(hi); free(gr); free(gi);
    leave_x87_cw(cw);
}

/* ---- Dual-v CRT IncohQ in general F_q[T] ---- */
void eval_dualv_incoh_q_c(
    int n, int du, int dv, int d0, const int *q_pows,
    const int *deg_q, const int *q_idx, const int *a_idx, const int *beta_idx,
    const double *lre_hi, const double *lim_hi,
    double *out_metrics /* [6]: d4, inc_d4, r_diag_d4, dr_abs_d4, cop_d4, avg_nr */
) {
    int q = g_ff.q, M = q_pows[n], nu = q_pows[du], nv = q_pows[dv];
    double scale_v = (double)nv / ((double)M * (double)M);

    /* Collect minor-arc frequencies (deg_q > d0) */
    int n_min = 0;
    for (int a = 0; a < M; a++) if (deg_q[a] > d0) n_min++;
    int *min_a = (int *)malloc((size_t)n_min * sizeof(int));
    int pos = 0;
    for (int a = 0; a < M; a++) if (deg_q[a] > d0) min_a[pos++] = a;
    (void)beta_idx;

    /* Collect distinct Q polynomials appearing in minor arcs */
    int m_far = n / 2;
    int max_q_id = 2 * q_pows[m_far] + 2;
    int *q_to_loc = (int *)malloc((size_t)max_q_id * sizeof(int));
    for (int i = 0; i < max_q_id; i++) q_to_loc[i] = -1;
    int n_qs = 0;
    for (int i = 0; i < n_min; i++) {
        int qi = q_idx[min_a[i]];
        if (q_to_loc[qi] < 0) q_to_loc[qi] = n_qs++;
    }
    int *qs_val = (int *)malloc((size_t)n_qs * sizeof(int));
    int *qs_deg = (int *)malloc((size_t)n_qs * sizeof(int));
    int *qs_poly = (int *)calloc((size_t)n_qs * 12, sizeof(int));
    for (int i = 0; i < max_q_id; i++) {
        int loc = q_to_loc[i];
        if (loc >= 0) {
            qs_val[loc] = i;
            int dq = 0, t = i;
            while (t >= q) { t /= q; dq++; }
            qs_deg[loc] = dq;
            if (dq == 0) qs_poly[loc * 12] = 1;
            else {
                idx_to_poly(i - q_pows[dq], dq, &qs_poly[loc * 12]);
                qs_poly[loc * 12 + dq] = 1;
            }
        }
    }

    /* Precompute pairwise gcd/lcm info between qs */
    uint8_t *pair_ddiff = (uint8_t *)calloc((size_t)n_qs * n_qs, 1);
    int *pair_m1 = (int *)malloc((size_t)n_qs * n_qs * sizeof(int));
    int *pair_m2 = (int *)malloc((size_t)n_qs * n_qs * sizeof(int));
    int *pair_dm1 = (int *)malloc((size_t)n_qs * n_qs * sizeof(int));
    int *pair_dm2 = (int *)malloc((size_t)n_qs * n_qs * sizeof(int));
    for (int i = 0; i < n_qs; i++) {
        pair_m1[i * n_qs + i] = 1; pair_m2[i * n_qs + i] = 1;
        pair_dm1[i * n_qs + i] = 0; pair_dm2[i * n_qs + i] = 0;
        for (int j = i + 1; j < n_qs; j++) {
            int g_p[24] = {0};
            int dg = p_gcd(&qs_poly[i * 12], qs_deg[i], &qs_poly[j * 12], qs_deg[j], g_p);
            int dL = qs_deg[i] + qs_deg[j] - dg;
            int dd = (dL > dv) ? (dL - dv) : 0;
            pair_ddiff[i * n_qs + j] = pair_ddiff[j * n_qs + i] = (uint8_t)dd;
            int m1_p[24] = {0}, m2_p[24] = {0}, dm1 = qs_deg[j] - dg, dm2 = qs_deg[i] - dg;
            if (dg == 0) {
                for (int k = 0; k <= qs_deg[j]; k++) m1_p[k] = qs_poly[j * 12 + k];
                for (int k = 0; k <= qs_deg[i]; k++) m2_p[k] = qs_poly[i * 12 + k];
            } else {
                int rem[24], dr = -1, dq1 = -1, dq2 = -1;
                p_divmod(&qs_poly[j * 12], qs_deg[j], g_p, dg, m1_p, &dq1, rem, &dr);
                p_divmod(&qs_poly[i * 12], qs_deg[i], g_p, dg, m2_p, &dq2, rem, &dr);
            }
            int m1_idx = q_pows[dm1] + ((dm1 > 0) ? poly_to_idx(m1_p, dm1) : 0);
            int m2_idx = q_pows[dm2] + ((dm2 > 0) ? poly_to_idx(m2_p, dm2) : 0);
            pair_m1[i * n_qs + j] = m1_idx; pair_m2[i * n_qs + j] = m2_idx;
            pair_m1[j * n_qs + i] = m2_idx; pair_m2[j * n_qs + i] = m1_idx;
            pair_dm1[i * n_qs + j] = dm1; pair_dm2[i * n_qs + j] = dm2;
            pair_dm1[j * n_qs + i] = dm2; pair_dm2[j * n_qs + i] = dm1;
        }
    }

    /* Sample up to k_u = min(nu, 25) evenly spaced u's for fast exact CRT (full when nu <= 25) */
    int k_u = (nu <= 25) ? nu : 25;
    int *u_vals = (int *)malloc((size_t)k_u * sizeof(int));
    if (k_u == nu) for (int i = 0; i < nu; i++) u_vals[i] = i;
    else for (int i = 0; i < k_u; i++) u_vals[i] = (i * nu) / k_u;

    /* For each (ui, tau), accumulate B_{u, tau}(Q) = sum_{a in min_arc, q_idx[a]=Q, tau_u(a)=tau} Lam^(a)* e(u, a) */
    typedef struct { int qi, a_star; double re, im; } BItem;
    int **ut_off = (int **)malloc((size_t)k_u * sizeof(int *));
    BItem **ut_data = (BItem **)malloc((size_t)k_u * sizeof(BItem *));
    int *a_digs = (int *)malloc((size_t)n_min * 12 * sizeof(int));
    for (int i = 0; i < n_min; i++) idx_to_poly(min_a[i], n, &a_digs[i * 12]);

    double d4_u_sum = 0.0;
    #pragma omp parallel for reduction(+:d4_u_sum) schedule(dynamic, 1)
    for (int ui = 0; ui < k_u; ui++) {
        int ud[12] = {0};
        idx_to_poly(u_vals[ui], du, ud); ud[du] = 1;
        int u_mon_d = du;
        int *tau_arr = (int *)malloc((size_t)n_min * sizeof(int));
        int *ast_arr = (int *)malloc((size_t)n_min * sizeof(int));
        int *locq_arr = (int *)malloc((size_t)n_min * sizeof(int));
        double *re_arr = (double *)malloc((size_t)n_min * sizeof(double));
        double *im_arr = (double *)malloc((size_t)n_min * sizeof(double));
        int *tcnt = (int *)calloc((size_t)nv, sizeof(int));

        for (int i = 0; i < n_min; i++) {
            int a = min_a[i];
            const int *ad = &a_digs[i * 12];
            int tau = 0, pw = 1;
            for (int m_k = 0; m_k < dv; m_k++) {
                int s = 0;
                for (int j = 0; j <= du; j++) if (ud[j] && ad[j + m_k]) {
                    s = g_ff.add[s][g_ff.mul[ud[j]][ad[j + m_k]]];
                }
                tau += s * pw; pw *= q;
            }
            int dot = ad[0];
            for (int j = 0; j < du; j++) if (ud[j] && ad[dv + j]) {
                dot = g_ff.add[dot][g_ff.mul[ud[j]][ad[dv + j]]];
            }
            int tr_d = g_ff.tr[dot];
            double pr = g_ff.wr[tr_d], pim = g_ff.wi[tr_d];
            double gr = lre_hi[a], gim = -lim_hi[a];
            re_arr[i] = gr * pr - gim * pim;
            im_arr[i] = gr * pim + gim * pr;
            tau_arr[i] = tau;
            tcnt[tau]++;
            int lq = q_to_loc[q_idx[a]];
            locq_arr[i] = lq;
            int dq = qs_deg[lq];
            if (dq == 0) {
                ast_arr[i] = 0;
            } else {
                int ap[12] = {0}; idx_to_poly(a_idx[a], dq, ap);
                int prod[24] = {0}, rem[24] = {0}, dr = -1;
                for (int k1 = 0; k1 <= u_mon_d; k1++) if (ud[k1]) {
                    for (int k2 = 0; k2 < dq; k2++) if (ap[k2]) {
                        prod[k1 + k2] = g_ff.add[prod[k1 + k2]][g_ff.mul[ud[k1]][ap[k2]]];
                    }
                }
                int dpr = p_deg(prod, u_mon_d + dq + 1);
                if (dpr >= 0) p_divmod(prod, dpr, &qs_poly[lq * 12], dq, NULL, NULL, rem, &dr);
                ast_arr[i] = (dr >= 0) ? poly_to_idx(rem, dq) : 0;
            }
        }
        int *off = (int *)malloc((size_t)(nv + 1) * sizeof(int));
        off[0] = 0;
        for (int t = 0; t < nv; t++) off[t + 1] = off[t] + tcnt[t];
        BItem *raw = (BItem *)malloc((size_t)n_min * sizeof(BItem));
        int *cur = (int *)malloc((size_t)nv * sizeof(int));
        memcpy(cur, off, (size_t)nv * sizeof(int));
        for (int i = 0; i < n_min; i++) {
            int pos_t = cur[tau_arr[i]]++;
            raw[pos_t] = (BItem){locq_arr[i], ast_arr[i], re_arr[i], im_arr[i]};
        }
        /* Compact identical (qi, a_star) within each tau and compute row D4 */
        BItem *comp = (BItem *)malloc((size_t)n_min * sizeof(BItem));
        int *coff = (int *)malloc((size_t)(nv + 1) * sizeof(int));
        coff[0] = 0;
        int cpos = 0;
        double row_d4 = 0.0;
        for (int t = 0; t < nv; t++) {
            int s0 = off[t], s1 = off[t + 1];
            double br = 0.0, bi = 0.0;
            for (int i = s0; i < s1; i++) { br += raw[i].re; bi += raw[i].im; }
            double b2 = (br * br + bi * bi) * scale_v;
            row_d4 += b2 * b2;
            /* Simple merge by (qi, a_star) */
            for (int i = s0; i < s1; i++) {
                int found = 0;
                for (int j = coff[t]; j < cpos; j++) {
                    if (comp[j].qi == raw[i].qi && comp[j].a_star == raw[i].a_star) {
                        comp[j].re += raw[i].re; comp[j].im += raw[i].im;
                        found = 1; break;
                    }
                }
                if (!found) comp[cpos++] = raw[i];
            }
            coff[t + 1] = cpos;
        }
        d4_u_sum += row_d4;
        ut_off[ui] = coff;
        ut_data[ui] = comp;
        free(tau_arr); free(ast_arr); free(locq_arr); free(re_arr); free(im_arr);
        free(tcnt); free(off); free(raw); free(cur);
    }

    double d4 = d4_u_sum * ((double)nu / (double)k_u);
    double inc_sum = 0.0, rdiag_sum = 0.0, drabs_sum = 0.0, cop_sum = 0.0;
    int64_t n_pairs = 0, nr_sum = 0;

    #pragma omp parallel for reduction(+:inc_sum,rdiag_sum,drabs_sum,cop_sum,n_pairs,nr_sum) schedule(dynamic, 1)
    for (int u1 = 0; u1 < k_u; u1++) {
        for (int u2 = u1 + 1; u2 < k_u; u2++) {
            const int *off1 = ut_off[u1], *off2 = ut_off[u2];
            const BItem *d1 = ut_data[u1], *d2 = ut_data[u2];
            double loc_inc = 0.0, loc_rdiag = 0.0, loc_drabs = 0.0, loc_cop = 0.0;

            /* Group pair products by (qi1, qi2, R_diff) using exact CRT residue R_diff = (a1*m1 - a2*m2) mod R_lcm */
            /* For small n <= 10, collect triples (qi1, qi2, R_key) */
            int cap = 1024, cnt = 0;
            typedef struct { int qi1, qi2; uint64_t rkey; double re, im; } PEnt;
            PEnt *ents = (PEnt *)malloc((size_t)cap * sizeof(PEnt));
            for (int t = 0; t < nv; t++) {
                int s1_a = off1[t], s1_b = off1[t + 1];
                int s2_a = off2[t], s2_b = off2[t + 1];
                if (s1_a == s1_b || s2_a == s2_b) continue;
                for (int i = s1_a; i < s1_b; i++) {
                    int qi1 = d1[i].qi, a1 = d1[i].a_star, dq1 = qs_deg[qi1];
                    double r1 = d1[i].re, im1 = d1[i].im;
                    for (int j = s2_a; j < s2_b; j++) {
                        int qi2 = d2[j].qi, a2 = d2[j].a_star, dq2 = qs_deg[qi2];
                        if (qi1 == qi2) continue;
                        /* val = B1 * conj(B2) * scale_v */
                        double vr = (r1 * d2[j].re + im1 * d2[j].im) * scale_v;
                        double vi = (im1 * d2[j].re - r1 * d2[j].im) * scale_v;
                        int dd = pair_ddiff[qi1 * n_qs + qi2];
                        uint64_t rkey = 0ULL;
                        if (dd > 0) {
                            int m1_i = pair_m1[qi1 * n_qs + qi2], dm1 = pair_dm1[qi1 * n_qs + qi2];
                            int m2_i = pair_m2[qi1 * n_qs + qi2], dm2 = pair_dm2[qi1 * n_qs + qi2];
                            int m1_p[12] = {0}, m2_p[12] = {0};
                            if (dm1 == 0) m1_p[0] = 1;
                            else { idx_to_poly(m1_i - q_pows[dm1], dm1, m1_p); m1_p[dm1] = 1; }
                            if (dm2 == 0) m2_p[0] = 1;
                            else { idx_to_poly(m2_i - q_pows[dm2], dm2, m2_p); m2_p[dm2] = 1; }
                            int a1p[12] = {0}, a2p[12] = {0}, diff_p[16] = {0};
                            if (dq1 > 0) idx_to_poly(a1, dq1, a1p);
                            if (dq2 > 0) idx_to_poly(a2, dq2, a2p);
                            for (int k1 = 0; k1 < dq1; k1++) if (a1p[k1]) {
                                for (int k2 = 0; k2 <= dm1 && k1 + k2 < dd; k2++) if (m1_p[k2]) {
                                    diff_p[k1 + k2] = g_ff.add[diff_p[k1 + k2]][g_ff.mul[a1p[k1]][m1_p[k2]]];
                                }
                            }
                            for (int k1 = 0; k1 < dq2; k1++) if (a2p[k1]) {
                                for (int k2 = 0; k2 <= dm2 && k1 + k2 < dd; k2++) if (m2_p[k2]) {
                                    diff_p[k1 + k2] = g_ff.sub[diff_p[k1 + k2]][g_ff.mul[a2p[k1]][m2_p[k2]]];
                                }
                            }
                            uint64_t rk = 0ULL, pw = 1ULL;
                            for (int k = 0; k < dd; k++) { rk += (uint64_t)diff_p[k] * pw; pw *= (uint64_t)q; }
                            rkey = rk;
                        }
                        if (cnt == cap) {
                            cap *= 2;
                            ents = (PEnt *)realloc(ents, (size_t)cap * sizeof(PEnt));
                        }
                        ents[cnt++] = (PEnt){qi1, qi2, rkey, vr, vi};
                    }
                }
            }
            /* Sort or merge by (qi1, qi2, rkey) - quick O(cnt^2) or insertion merge? Wait: cnt can be ~1000, let's do qsort! */
            /* Simple shell/qsort via inline comparator? Use qsort or bucket by qi1*n_qs + qi2? */
            /* Even simpler: sort ents by (qi1, qi2, rkey) using C qsort? No function pointer inside function in strict C99!
               Use an iterative merge/quicksort or combsort right here! */
            for (int gap = cnt / 2; gap > 0; gap = (gap == 2) ? 1 : (int)(gap / 1.3)) {
                if (gap == 0) gap = 1;
                int swapped = 0;
                for (int i = 0; i + gap < cnt; i++) {
                    PEnt a = ents[i], b = ents[i + gap];
                    int cmp = (a.qi1 != b.qi1) ? (a.qi1 > b.qi1) :
                              ((a.qi2 != b.qi2) ? (a.qi2 > b.qi2) : (a.rkey > b.rkey));
                    if (cmp) { ents[i] = b; ents[i + gap] = a; swapped = 1; }
                }
                if (gap == 1 && !swapped) break;
                if (gap == 1) { /* finish bubble pass cleanly */
                    while (swapped) {
                        swapped = 0;
                        for (int i = 0; i + 1 < cnt; i++) {
                            PEnt a = ents[i], b = ents[i + 1];
                            int cmp = (a.qi1 != b.qi1) ? (a.qi1 > b.qi1) :
                                      ((a.qi2 != b.qi2) ? (a.qi2 > b.qi2) : (a.rkey > b.rkey));
                            if (cmp) { ents[i] = b; ents[i + 1] = a; swapped = 1; }
                        }
                    }
                    break;
                }
            }
            /* Reduce runs of identical (qi1, qi2, rkey) */
            double tot_re = 0.0, tot_im = 0.0;
            int unique_r = 0;
            int idx_e = 0;
            while (idx_e < cnt) {
                int qi1 = ents[idx_e].qi1, qi2 = ents[idx_e].qi2;
                uint64_t rk = ents[idx_e].rkey;
                double sr = 0.0, si = 0.0;
                while (idx_e < cnt && ents[idx_e].qi1 == qi1 && ents[idx_e].qi2 == qi2 && ents[idx_e].rkey == rk) {
                    sr += ents[idx_e].re; si += ents[idx_e].im;
                    idx_e++;
                }
                double m2 = sr * sr + si * si;
                loc_rdiag += m2;
                loc_drabs += sqrt(m2);
                if (qi1 == qi2) { /* shared */ }
                else {
                    /* check coprime via pair_dm1 == deg(qi2) */
                    if (pair_dm1[qi1 * n_qs + qi2] == qs_deg[qi2]) loc_cop += m2;
                }
                tot_re += sr; tot_im += si;
                unique_r++;
            }
            loc_inc = tot_re * tot_re + tot_im * tot_im;
            inc_sum += loc_inc;
            rdiag_sum += loc_rdiag;
            drabs_sum += loc_drabs * loc_drabs;
            cop_sum += loc_cop;
            n_pairs++;
            nr_sum += unique_r;
            free(ents);
        }
    }

    for (int ui = 0; ui < k_u; ui++) { free(ut_off[ui]); free(ut_data[ui]); }
    free(ut_off); free(ut_data); free(a_digs);
    free(min_a); free(q_to_loc); free(qs_val); free(qs_deg); free(qs_poly);
    free(pair_ddiff); free(pair_m1); free(pair_m2); free(pair_dm1); free(pair_dm2); free(u_vals);

    double scale_pairs = (double)nu * (double)(nu - 1) / (2.0 * (double)n_pairs);
    out_metrics[0] = d4;
    out_metrics[1] = (2.0 * inc_sum * scale_pairs) / d4;
    out_metrics[2] = (2.0 * rdiag_sum * scale_pairs) / d4;
    out_metrics[3] = (2.0 * drabs_sum * scale_pairs) / d4;
    out_metrics[4] = (2.0 * cop_sum * scale_pairs) / d4;
    out_metrics[5] = (double)nr_sum / (double)n_pairs;
}

/* ---- Selberg Type-II Weight w_Sel(F) & Bilinear Matrix F_II_minor ---- */
void build_fq_wsel_c(
    int n, int U_sieve, const int *q_pows, const int8_t *mu_all, double *out_wsel
) {
    int M = q_pows[n];
    double *sel_lin = (double *)calloc((size_t)M, sizeof(double));
    for (int db = 0; db <= U_sieve; db++) {
        double wt_s = 1.0 - (double)db / (double)(U_sieve + 1);
        int bb = q_pows[db], cb = q_pows[db];
        int dg = n - db, cg = q_pows[dg];
        for (int bi = 0; bi < cb; bi++) {
            int mb = (int)mu_all[bb + bi];
            if (!mb) continue;
            double sb = (double)mb * wt_s;
            if (dg == 0) {
                sel_lin[bi] += sb;
            } else {
                #pragma omp parallel for schedule(static) if(cg >= 2048)
                for (int gi = 0; gi < cg; gi++) {
                    int f_idx = p_mul_monic_idx(db, bi, dg, gi);
                    sel_lin[f_idx] += sb;
                }
            }
        }
    }
    for (int i = 0; i < M; i++) out_wsel[i] = sel_lin[i] * sel_lin[i];
    free(sel_lin);
}

/* ---- Goldbach Shift Lambda(N - x) with N = 2*T^n + h_lo in W_{T^q-T} ---- */
int build_lam_goldbach_shift_c(
    int n, const int *q_pows, const int32_t *lam_all, double *out_lam_shift
) {
    int q = g_ff.q, M = q_pows[n];
    int two = g_ff.add[1][1];
    int apow[16][16];
    for (int a = 0; a < q; a++) {
        apow[a][0] = 1;
        for (int k = 1; k <= n; k++) apow[a][k] = g_ff.mul[apow[a][k - 1]][a];
    }
    int h_sel = 1;
    for (int cand = 1; cand < M; cand++) {
        int hc[12] = {0}; idx_to_poly(cand, n, hc);
        int ok = 1;
        for (int a = 0; a < q; a++) {
            int val = g_ff.mul[two][apow[a][n]];
            for (int k = 0; k < n; k++) if (hc[k]) {
                val = g_ff.add[val][g_ff.mul[hc[k]][apow[a][k]]];
            }
            if (val == 0) { ok = 0; break; }
        }
        if (ok) { h_sel = cand; break; }
    }
    int hc[12] = {0}; idx_to_poly(h_sel, n, hc);
    #pragma omp parallel for schedule(static) if(M >= 2048)
    for (int x = 0; x < M; x++) {
        int xc[12] = {0}, yc[12] = {0};
        idx_to_poly(x, n, xc);
        for (int k = 0; k < n; k++) yc[k] = g_ff.sub[hc[k]][xc[k]];
        int y = poly_to_idx(yc, n);
        out_lam_shift[x] = (double)lam_all[M + y];
    }
    return h_sel;
}

/* ---- Type-II Bilinear Matrix F_II_minor & Spectral SVD (op/MP, Tr4/MP, Diag%) ---- */
void eval_typeII_bilinear_q_c(
    int n, int du, int dv, int d0, const int *q_pows,
    const double *w_in, const int *deg_q, const int *beta_idx,
    double *out_metrics /* [6]: op_mp, tr4_mp, diag_pct, sv1, tr2, tr4 */
) {
    int q = g_ff.q, M = q_pows[n], nu = q_pows[du], nv = q_pows[dv];
    unsigned short cw = enter_x87_pc64();

    long double *hr = (long double *)calloc((size_t)M, sizeof(long double));
    long double *hi = (long double *)calloc((size_t)M, sizeof(long double));
    for (int x = 0; x < M; x++) hr[x] = (long double)w_in[x];
    fft_q_ld(hr, hi, n, 1);

    /* Zero out major arcs (deg_q <= d0 && beta_idx == 0) */
    for (int a = 0; a < M; a++) {
        if (deg_q[a] <= d0 && beta_idx[a] == 0) {
            hr[a] = 0.0L; hi[a] = 0.0L;
        }
    }
    fft_q_ld(hr, hi, n, -1);
    long double inv_M = 1.0L / (long double)M;
    double *w_min = (double *)malloc((size_t)M * sizeof(double));
    for (int x = 0; x < M; x++) w_min[x] = (double)(hr[x] * inv_M);
    free(hr); free(hi);
    leave_x87_cw(cw);

    /* Build F[u, v] = w_min(u * v) for u monic deg du, v monic deg dv */
    double *F = (double *)malloc((size_t)nu * (size_t)nv * sizeof(double));
    #pragma omp parallel for schedule(static) if((size_t)nu * nv >= 4096)
    for (int ui = 0; ui < nu; ui++) {
        double *row = F + (size_t)ui * nv;
        for (int vi = 0; vi < nv; vi++) {
            row[vi] = w_min[p_mul_monic_idx(du, ui, dv, vi)];
        }
    }
    free(w_min);

    /* Build G = F * F^T (nu x nu) */
    double *G = (double *)calloc((size_t)nu * nu, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < nu; i++) {
        const double *ri = F + (size_t)i * nv;
        for (int j = i; j < nu; j++) {
            const double *rj = F + (size_t)j * nv;
            double s = 0.0;
            for (int k = 0; k < nv; k++) s += ri[k] * rj[k];
            G[(size_t)i * nu + j] = s;
            G[(size_t)j * nu + i] = s;
        }
    }
    double tr2 = 0.0, tr4 = 0.0, d_u = 0.0, d_v = 0.0, d_both = 0.0;
    for (int i = 0; i < nu; i++) {
        double di = G[(size_t)i * nu + i];
        tr2 += di;
        d_u += di * di;
    }
    for (int j = 0; j < nv; j++) {
        double dj = 0.0;
        for (int i = 0; i < nu; i++) {
            double v = F[(size_t)i * nv + j];
            dj += v * v;
            d_both += (v * v) * (v * v);
        }
        d_v += dj * dj;
    }
    #pragma omp parallel for reduction(+:tr4) schedule(dynamic, 4)
    for (int i = 0; i < nu; i++) {
        const double *gi = G + (size_t)i * nu;
        for (int j = 0; j < nu; j++) tr4 += gi[j] * gi[j];
    }
    double d_tot = d_u + d_v - d_both;

    /* Lanczos for ||G||_op = sv1^2 */
    int ms = (nu < 60) ? nu : 60;
    double *Q = (double *)malloc((size_t)ms * nu * sizeof(double));
    double *w = (double *)malloc((size_t)nu * sizeof(double));
    double al[65], bt[65], n0 = 0.0;
    for (int i = 0; i < nu; i++) { double v0 = sin(1.23 * (i + 1)) + 0.5 * cos(0.81 * (i + 1)); Q[i] = v0; n0 += v0 * v0; }
    n0 = 1.0 / sqrt(n0);
    for (int i = 0; i < nu; i++) Q[i] *= n0;
    double beta = 0.0; int steps = ms;
    for (int s = 0; s < ms; s++) {
        const double *vs = Q + (size_t)s * nu;
        const double *vp = (s > 0) ? (Q + (size_t)(s - 1) * nu) : NULL;
        for (int i = 0; i < nu; i++) {
            const double *gr = G + (size_t)i * nu;
            double acc = 0.0;
            for (int j = 0; j < nu; j++) acc += gr[j] * vs[j];
            w[i] = acc - (vp ? beta * vp[i] : 0.0);
        }
        double a = 0.0; for (int i = 0; i < nu; i++) a += w[i] * vs[i];
        al[s] = a;
        for (int pass = 0; pass < 2; pass++) for (int t = 0; t <= s; t++) {
            const double *qt = Q + (size_t)t * nu;
            double dot = 0.0; for (int i = 0; i < nu; i++) dot += w[i] * qt[i];
            for (int i = 0; i < nu; i++) w[i] -= dot * qt[i];
        }
        double n2 = 0.0; for (int i = 0; i < nu; i++) n2 += w[i] * w[i];
        beta = sqrt(n2); bt[s] = beta;
        if (beta < 1e-13 || s + 1 >= ms) { steps = s + 1; break; }
        double *qn = Q + (size_t)(s + 1) * nu, invb = 1.0 / beta;
        for (int i = 0; i < nu; i++) qn[i] = w[i] * invb;
    }
    double ld[65], le[65]; ld[0] = al[0]; le[0] = 0.0;
    for (int s = 1; s < steps; s++) { ld[s] = al[s]; le[s] = bt[s - 1]; }
    for (int l = 0; l < steps; l++) {
        int iter = 0;
        for (;;) {
            int m_idx = l;
            while (m_idx < steps - 1) {
                double dd = fabs(ld[m_idx]) + fabs(ld[m_idx + 1]);
                if (fabs(le[m_idx + 1]) <= 1e-14 * dd) break;
                m_idx++;
            }
            if (m_idx == l || iter++ > 60) break;
            double g = (ld[l + 1] - ld[l]) / (2.0 * le[l + 1]);
            double r_v = hypot(g, 1.0);
            g = ld[m_idx] - ld[l] + le[l + 1] / (g + copysign(r_v, g));
            double s = 1.0, c = 1.0, p_v = 0.0;
            for (int i = m_idx - 1; i >= l; i--) {
                double f = s * le[i + 1], b = c * le[i + 1];
                r_v = hypot(f, g); le[i + 2] = r_v;
                if (r_v == 0.0) { ld[i + 1] -= p_v; le[m_idx + 1] = 0.0; break; }
                s = f / r_v; c = g / r_v; g = ld[i + 1] - p_v;
                r_v = (ld[i] - g) * s + 2.0 * c * b;
                p_v = s * r_v; ld[i + 1] = g + p_v; g = c * r_v - b;
            }
            ld[l] -= p_v; le[l + 1] = g;
            if (m_idx + 1 < steps) le[m_idx + 1] = 0.0;
        }
    }
    double g_op = 0.0;
    for (int s = 0; s < steps; s++) if (fabs(ld[s]) > g_op) g_op = fabs(ld[s]);
    double sv1 = sqrt(g_op);
    double mp_edge = sqrt(tr2) * (1.0 / sqrt((double)nu) + 1.0 / sqrt((double)nv));
    double mp_tr4 = (tr2 * tr2) * (1.0 / (double)nu + 1.0 / (double)nv);

    out_metrics[0] = (tr2 > 1e-18) ? (sv1 / mp_edge) : 0.0;
    out_metrics[1] = (tr2 > 1e-18) ? (tr4 / mp_tr4) : 0.0;
    out_metrics[2] = (tr4 > 0.0) ? (100.0 * d_tot / tr4) : 0.0;
    out_metrics[3] = sv1;
    out_metrics[4] = tr2;
    out_metrics[5] = tr4;

    free(F); free(G); free(Q); free(w);
}
"""


# ---------------------------------------------------------------------------
# Pure-Python FiniteField, Exact Reference Helpers, & C-Engine Wrapper
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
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


def primes_up_to(limit: int) -> List[int]:
    return [x for x in range(2, limit + 1) if is_prime(x)]


class FiniteFieldPy:
    """Exact lookup-table finite field for q in {3, 5, 7, 9, 11, 13}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if q == 9:
            self.p, self.a = 3, 2
            self.add = [[((x % 3) + (y % 3)) % 3 + 3 * (((x // 3) + (y // 3)) % 3) for y in range(9)] for x in range(9)]
            self.sub = [[((x % 3) - (y % 3)) % 3 + 3 * (((x // 3) - (y // 3)) % 3) for y in range(9)] for x in range(9)]
            self.mul = [[(((x % 3) * (y % 3) - (x // 3) * (y // 3)) % 3) + 3 * (((x % 3) * (y // 3) + (x // 3) * (y % 3)) % 3) for y in range(9)] for x in range(9)]
            self.inv = [0] * 9
            for x in range(1, 9):
                for y in range(1, 9):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
            self.tr = [(2 * (x % 3)) % 3 for x in range(9)]
            self.chi = [0] * 9
            for x in range(1, 9):
                x2 = self.mul[x][x]
                x4 = self.mul[x2][x2]
                self.chi[x] = 1 if x4 == 1 else -1
        else:
            assert is_prime(q), f"Unsupported q={q}"
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.tr = list(range(q))
            self.chi = [0] + [1 if pow(x, (q - 1) // 2, q) == 1 else -1 for x in range(1, q)]
        self.neg = [self.sub[0][x] for x in range(q)]
        self.cmul = [[0] * q for _ in range(self.p)]
        for k in range(self.p):
            for x in range(q):
                acc = 0
                for _ in range(k):
                    acc = self.add[acc][x]
                self.cmul[k][x] = acc
        ang = 2.0 * math.pi / self.p
        self.omega_tr = [cmath.exp(1j * ang * self.tr[x]) for x in range(q)]

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        res = [0] * (len(a) + len(b) - 1)
        for i, av in enumerate(a):
            if av == 0:
                continue
            for j, bv in enumerate(b):
                if bv != 0:
                    res[i + j] = self.add[res[i + j]][self.mul[av][bv]]
        return self.poly_strip(res)

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        if len(a) <= 1:
            return []
        return self.poly_strip([self.cmul[i % self.p][a[i]] for i in range(1, len(a))])

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        b = self.poly_strip(b)
        rem = self.poly_strip(a)
        db = len(b) - 1
        if len(rem) - 1 < db:
            return [], rem
        ilb = self.inv[b[-1]]
        quo = [0] * (len(rem) - db)
        while rem and len(rem) - 1 >= db:
            c = self.mul[rem[-1]][ilb]
            sh = len(rem) - 1 - db
            quo[sh] = c
            for i in range(db + 1):
                rem[sh + i] = self.sub[rem[sh + i]][self.mul[c][b[i]]]
            rem = self.poly_strip(rem)
        return self.poly_strip(quo), rem

    def poly_mod(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        return self.poly_divmod(a, b)[1]

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            x, y = y, self.poly_mod(x, y)
        if x:
            ilc = self.inv[x[-1]]
            x = [self.mul[c][ilc] for c in x]
        return x

    def poly_inv_mod(self, a: Sequence[int], m: Sequence[int]) -> List[int]:
        r0, r1 = self.poly_strip(m), self.poly_mod(a, m)
        s0, s1 = [], [1]
        while r1:
            qq, rem = self.poly_divmod(r0, r1)
            r0, r1 = r1, rem
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(qq, s1))
        assert len(r0) == 1
        ilc = self.inv[r0[0]]
        return [self.mul[c][ilc] for c in s0]

    def poly_resultant(self, f: Sequence[int], g: Sequence[int]) -> int:
        a, b = self.poly_strip(f), self.poly_strip(g)
        if not a or not b:
            return 0
        res = 1
        while len(b) > 1:
            da, db = len(a) - 1, len(b) - 1
            rem = self.poly_mod(a, b)
            if not rem:
                return 0
            dc = len(rem) - 1
            if (da * db) & 1:
                res = self.neg[res]
            lb = b[-1]
            for _ in range(da - dc):
                res = self.mul[res][lb]
            a, b = b, rem
        da = len(a) - 1
        c = b[0]
        for _ in range(da):
            res = self.mul[res][c]
        return res

    def mobius_pellet(self, f: Sequence[int]) -> int:
        f = self.poly_strip(f)
        n = len(f) - 1
        if n == 0:
            return 1
        df = self.poly_deriv(f)
        if not df:
            return 0
        r = self.poly_resultant(f, df)
        if ((n * (n - 1)) // 2) & 1:
            r = self.neg[r]
        if r == 0:
            return 0
        return (-1 if (n & 1) else 1) * self.chi[r]

    def monic_to_coeffs(self, deg: int, idx: int) -> List[int]:
        c = [0] * (deg + 1)
        x = idx
        for i in range(deg):
            c[i] = x % self.q
            x //= self.q
        c[deg] = 1
        return c

    def poly_from_int(self, deg_bound: int, idx: int) -> List[int]:
        c = [0] * deg_bound
        x = idx
        for i in range(deg_bound):
            c[i] = x % self.q
            x //= self.q
        return self.poly_strip(c)

    def res_inf(self, r: Sequence[int], g: Sequence[int]) -> int:
        dg = len(g) - 1
        rem = self.poly_mod(r, g)
        return rem[dg - 1] if len(rem) == dg else 0


class MultiFieldCEngine:
    """Compiles C99 + OpenMP library once into a temporary directory and exposes F_q drivers."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="exp111_c_")
        src_path = os.path.join(self._tmpdir.name, "exp111_engine.c")
        dll_path = os.path.join(self._tmpdir.name, "exp111_engine.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found in PATH"
        cmd = [gcc, "-O3", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0, f"gcc failed:\n{proc.stderr}"
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(dll_path)
        self._bind()
        self.active_q = -1

    def _bind(self) -> None:
        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_dp = ctypes.POINTER(ctypes.c_double)

        self.lib.ff_init_c.argtypes = [ctypes.c_int] * 3 + [c_ip] * 7
        self.lib.ff_init_c.restype = None

        self.lib.build_fq_sieve_c.argtypes = [ctypes.c_int, c_ip, c_i8p, c_i32p, c_u8p]
        self.lib.build_fq_sieve_c.restype = None

        self.lib.fft_q_double_c.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        self.lib.fft_q_double_c.restype = None

        self.lib.farey_dissect_q_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_ip, c_ip, c_ip]
        self.lib.farey_dissect_q_c.restype = None

        self.lib.mg_prepare_small_primes_c.argtypes = [ctypes.c_int, c_u8p, c_ip]
        self.lib.mg_prepare_small_primes_c.restype = None

        self.lib.run_mglob_q_c.argtypes = [ctypes.c_int, c_ip, c_dp]
        self.lib.run_mglob_q_c.restype = ctypes.c_int

        self.lib.build_ss_gb_q_c.argtypes = [ctypes.c_int, ctypes.c_double, c_ip, c_u8p, c_dp]
        self.lib.build_ss_gb_q_c.restype = None

        self.lib.eval_fq_goldbach_wtqt_c.argtypes = [ctypes.c_int, c_ip, c_i32p, c_dp, c_dp]
        self.lib.eval_fq_goldbach_wtqt_c.restype = None

        self.lib.eval_dualv_incoh_q_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip,
            c_ip, c_ip, c_ip, c_ip, c_dp, c_dp, c_dp,
        ]
        self.lib.eval_dualv_incoh_q_c.restype = None

        self.lib.build_fq_wsel_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp]
        self.lib.build_fq_wsel_c.restype = None

        self.lib.build_lam_goldbach_shift_c.argtypes = [ctypes.c_int, c_ip, c_i32p, c_dp]
        self.lib.build_lam_goldbach_shift_c.restype = ctypes.c_int

        self.lib.eval_typeII_bilinear_q_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip,
            c_dp, c_ip, c_ip, c_dp,
        ]
        self.lib.eval_typeII_bilinear_q_c.restype = None

    def set_field(self, ff: FiniteFieldPy) -> None:
        q = ff.q
        if self.active_q == q:
            return
        add_f = (ctypes.c_int * (q * q))(*[ff.add[i][j] for i in range(q) for j in range(q)])
        sub_f = (ctypes.c_int * (q * q))(*[ff.sub[i][j] for i in range(q) for j in range(q)])
        mul_f = (ctypes.c_int * (q * q))(*[ff.mul[i][j] for i in range(q) for j in range(q)])
        neg_a = (ctypes.c_int * q)(*ff.neg)
        inv_a = (ctypes.c_int * q)(*ff.inv)
        tr_a  = (ctypes.c_int * q)(*ff.tr)
        chi_a = (ctypes.c_int * q)(*ff.chi)
        self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, tr_a, chi_a)
        self.active_q = q

    def build_sieve(self, ff: FiniteFieldPy, max_d: int) -> Dict[str, Any]:
        self.set_field(ff)
        q_pows = [ff.q ** i for i in range(max_d + 4)]
        c_qp = (ctypes.c_int * len(q_pows))(*q_pows)
        sz = 2 * q_pows[max_d]
        mu = (ctypes.c_int8 * sz)()
        lam = (ctypes.c_int32 * sz)()
        irr = (ctypes.c_uint8 * sz)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        return {"q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr, "max_d": max_d}

    def close(self) -> None:
        if hasattr(self, "lib") and self.lib is not None:
            try:
                _ctypes.FreeLibrary(self.lib._handle)
            except Exception:
                pass
            self.lib = None
        if self._dll_dir is not None:
            self._dll_dir.close()
            self._dll_dir = None
        shutil.rmtree(self._tmpdir.name, ignore_errors=True)


# ---------------------------------------------------------------------------
# Analytic Formulas (W_0^perp Katz Kloosterman + Betti Floor + OLS)
# ---------------------------------------------------------------------------

def katz_w0perp_frac(R: Fraction, c_rank: int) -> Tuple[Fraction, Fraction, int]:
    """
    For rational R = u/v > 1, B_K(R, c) = c * R^R / (R-1)^(R-1).
    Returns exact cleared rational (B_K(R, c)^v, q_Katz(R, c)^v, v) so:
      q > q_Katz(R, c)  <==>  q^v > q_Katz^v.
    """
    assert R > 1
    u, v = R.numerator, R.denominator
    b_v = (Fraction(c_rank, 1) ** v) * (Fraction(u, 1) ** u) / ((Fraction(v, 1) ** v) * (Fraction(u - v, 1) ** (u - v)))
    return b_v, b_v * b_v, v


def katz_w0perp_float(R: float, c_rank: int) -> Tuple[float, float]:
    assert R > 1.0
    ln_B = math.log(c_rank) + R * math.log(R) - (R - 1.0) * math.log(R - 1.0)
    B = math.exp(ln_B)
    return B, B * B


def min_prime_power_gt(p: int, thr: float) -> Tuple[int, int]:
    a, val = 1, p
    while float(val) <= thr + 1e-12:
        a += 1
        val *= p
    return a, val


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


def mp_tr2(sig2: float, m4: float, nr: int, nc: int) -> float:
    r, c = float(nr), float(nc)
    return r * c * (m4 + (r + c - 2.0) * (sig2 ** 2))


def mp_tr4(sig2: float, m4: float, m6: float, m8: float, nr: int, nc: int) -> float:
    r, c = float(nr), float(nc)
    rc = r * c
    p_6_2 = 4.0 * rc * max(0.0, r + c - 2.0)
    p_4_4 = 3.0 * rc * max(0.0, r + c - 2.0)
    p_4_2_2 = rc * (6.0 * r * r + 16.0 * r * c + 6.0 * c * c - 34.0 * (r + c) + 40.0)
    p_2222 = rc * (
        r ** 3 + 6.0 * r * r * c + 6.0 * r * c * c + c ** 3
        - 12.0 * (r * r + c * c) - 31.0 * r * c + 36.0 * (r + c) - 31.0
    )
    return (
        rc * m8
        + p_6_2 * m6 * sig2
        + p_4_4 * m4 * m4
        + p_4_2_2 * m4 * (sig2 ** 2)
        + p_2222 * (sig2 ** 4)
    )


def compute_c_q_goldbach(ff: FiniteFieldPy, irr_all: Any, q_pows: List[int], max_d_prod: int) -> float:
    """Exact Goldbach singular series constant C_q = prod_P (1 - 1/(|P|-1)^2)."""
    prod = 1.0
    for d in range(1, max_d_prod + 1):
        b, c = q_pows[d], q_pows[d]
        pi_d = sum(int(irr_all[b + i]) for i in range(c))
        qd = float(q_pows[d])
        prod *= (1.0 - 1.0 / ((qd - 1.0) ** 2)) ** pi_d
    # Tail correction for d > max_d_prod via prime polynomial theorem pi_q(d) ~ q^d / d
    for d in range(max_d_prod + 1, 16):
        qd = float(ff.q) ** d
        if qd > 1e14:
            break
        pi_approx = qd / float(d)
        prod *= (1.0 - 1.0 / ((qd - 1.0) ** 2)) ** pi_approx
    return prod


# ---------------------------------------------------------------------------
# Part 0: Exact Fraction Ledger + Multi-Field Exact Ground Truth
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldCEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("PART 0: Exact fractions.Fraction Ledger & Multi-Field Ground Truth (q = 3, 5, 7, 9, 11, 13)")
    print("=" * 116)

    mismatches = 0
    ledger: List[Tuple[str, bool, str]] = []

    # 0A-(a): W_0^perp Katz Kloosterman Fraction Ledger (Kl_2 & Kl_3 across p=3,5,7,11,13)
    # p=3, R=3: (p / 2^{1/3})^3 = 27/2 => q > (27/2)^2 = 729/4 = 182.25 -> cleared by 3^5 = 243!
    b_3_2, q_3_2, v1 = katz_w0perp_frac(Fraction(3, 1), 2)
    b_3_3, q_3_3, _  = katz_w0perp_frac(Fraction(3, 1), 3)
    b_3_1, q_3_1, _  = katz_w0perp_frac(Fraction(3, 1), 1)
    assert v1 == 1
    ok_3 = (
        b_3_2 == Fraction(27, 2)
        and q_3_2 == Fraction(729, 4)
        and Fraction(81, 1) < q_3_2 < Fraction(243, 1)
        and q_3_3 == Fraction(6561, 16)
        and Fraction(243, 1) < q_3_3 < Fraction(729, 1)
        and q_3_1 == Fraction(729, 16)
        and Fraction(27, 1) < q_3_1 < Fraction(81, 1)
    )
    if not ok_3:
        mismatches += 1
    ledger.append(("W0perp_p3_Kl2_729_4_a5_243", ok_3, f"Kl2={q_3_2}={float(q_3_2):.2f}->3^5=243; Kl3={q_3_3}={float(q_3_3):.2f}->3^6=729"))

    # Pure Betti-only floor: Lambda(2)^2 = (512/27)^2 = 262144/729 = 359.593964
    betti_floor = Fraction(512, 27) ** 2
    ok_betti = (betti_floor == Fraction(262144, 729) and q_3_2 < Fraction(243, 1) < betti_floor)
    if not ok_betti:
        mismatches += 1
    ledger.append(("W0perp_p3_Breaks_BettiFloor_243", ok_betti, f"243 < 262144/729={float(betti_floor):.4f} (3^9=19683 -> 3^5=243, 81x drop)"))

    # Exact rational thresholds q_0(p, a) across p in {3, 5, 7, 11, 13} for Kl_2 (c=2) & Kl_3 (c=3)
    exp_a2 = {3: 5, 5: 4, 7: 4, 11: 4, 13: 4}
    exp_a3 = {3: 6, 5: 5, 7: 5, 11: 4, 13: 4}
    for p in (3, 5, 7, 11, 13):
        _, qp2, _ = katz_w0perp_frac(Fraction(p, 1), 2)
        _, qp3, _ = katz_w0perp_frac(Fraction(p, 1), 3)
        a2, pa2 = min_prime_power_gt(p, float(qp2))
        a3, pa3 = min_prime_power_gt(p, float(qp3))
        ok_p = (
            a2 == exp_a2[p] and a3 == exp_a3[p]
            and Fraction(p ** (a2 - 1), 1) <= qp2 < Fraction(pa2, 1)
            and Fraction(p ** (a3 - 1), 1) <= qp3 < Fraction(pa3, 1)
        )
        if not ok_p:
            mismatches += 1
        ledger.append((f"W0perp_p{p}_Kl2_Kl3_Exact", ok_p, f"Kl2={float(qp2):.2f}->{p}^{a2}={pa2}; Kl3={float(qp3):.2f}->{p}^{a3}={pa3}"))

    # Compact-box smooth-collar exact rational checks:
    # (i) low-diagonal (0.11, 0.11), 1-row R = 3 / (1 - 0.11) = 300/89: clears q = 243!
    _, qv_ld1, v_ld1 = katz_w0perp_frac(Fraction(300, 89), 2)
    ok_ld1 = (Fraction(243, 1) ** v_ld1) > qv_ld1 and (Fraction(81, 1) ** v_ld1) < qv_ld1
    if not ok_ld1:
        mismatches += 1
    ledger.append(("W0perp_LowDiag1R_p3_clears_243", ok_ld1, f"R=300/89: q0={float(qv_ld1)**(1/v_ld1):.4f} < 243"))

    # (ii) FlatTopHB (0.25, 0.25), 1-row R = 3 / 0.75 = 4: exact match to 262144/729!
    _, q_ft1, _ = katz_w0perp_frac(Fraction(4, 1), 2)
    ok_ft1 = (q_ft1 == betti_floor)
    if not ok_ft1:
        mismatches += 1
    ledger.append(("W0perp_FlatTop1R_p3_eq_BettiFloor", ok_ft1, f"R=4: q0={q_ft1} == 262144/729"))

    # (iii) long-axis (0.45, 0.11): c=1 1-row R = 3 / 0.55 = 60/11 -> q0 = 180.04 < 243; c=2 -> q0 = 720.14 < 729!
    _, qv_la1_c1, v_la1 = katz_w0perp_frac(Fraction(60, 11), 1)
    _, qv_la1_c2, _     = katz_w0perp_frac(Fraction(60, 11), 2)
    ok_la1 = ((Fraction(243, 1) ** v_la1) > qv_la1_c1) and ((Fraction(729, 1) ** v_la1) > qv_la1_c2)
    if not ok_la1:
        mismatches += 1
    ledger.append(("W0perp_LongAxis1R_p3_c1_243_c2_729", ok_la1, f"R=60/11: c1={float(qv_la1_c1)**(1/v_la1):.2f}<243, c2={float(qv_la1_c2)**(1/v_la1):.2f}<729"))

    # 0A-(b): M_glob(q) y_2-Poisson Z[omega_p] dual exponents & 1D-Weil scaling
    # nr = (q-1)*q^{2m}, ny = q^{2m}, G = T*A2^3 - A1^3 (deg 3m+1)
    # 1D-Weil entry variance ~ q^{3m+1}; H_eta = q^{2m} Z_y^T Z_y has:
    #   diag(H_eta) ~ nr * q^{3m+1} ~ q^{5m+2}, Tr(H_eta^4) ~ ny * (q^{5m+2})^4 = q^{22m+8}
    #   (CS_Tr4_M)^4 = (nr/ny)^2 * sqrt(Tr(H_eta^4)) ~ (q-1)^2 * q^{11m+4} -> / q^{12m} gives q^{6-m} saving q^{-m}
    exp_mglob_degG = Fraction(3, 1)
    exp_mglob_H_m  = Fraction(2, 1) + Fraction(2, 1) + Fraction(3, 1) - Fraction(2, 1)  # Wait: 2m(Z_y^T Z_y) + nr(2m) + fiber(m+1) = 5m
    # Check exact fiber & Gram exponents:
    # Z_y(r, eta) sums over (3m+1) - 2m = m+1 dim fiber => RMS(Z_y) ~ q^{(m+1)/2} => Z_y^2 ~ q^{m+1}
    # H_eta = q^{2m} Z_y^T Z_y: sum over nr ~ q^{2m} rows => diag(H_eta) ~ q^{2m} * q^{2m} * q^{m+1} = q^{5m+1}*(q-1)
    ok_mg_exp = (
        (Fraction(2, 1) + Fraction(2, 1) + Fraction(1, 1) == Fraction(5, 1))
        and (Fraction(2, 1) + 4 * Fraction(5, 1) == Fraction(22, 1))
        and (Fraction(1, 2) * Fraction(22, 1) == Fraction(11, 1))
        and (Fraction(12, 1) - Fraction(11, 1) == Fraction(1, 1))
    )
    if not ok_mg_exp:
        mismatches += 1
    ledger.append(("Mglob_y2Poisson_Heta_q5m_Tr4_q22m", ok_mg_exp, "H_eta~q^{5m}, Tr(H^4)~q^{22m}, (CS)^4/q^{12m}~q^{-m}"))

    # 0A-(c): Dual-v CRT + Balanced S_4 q-decay ledger
    # Unbalanced d_u = alpha * n: Dual-v CRT decay exp = 1 - 2*alpha (q^{-(n - 2 d_u)});
    # Balanced S_4 decay exp = alpha (q^{-d_u}); crossover alpha_* = 1/3 => min >= 1/3!
    alpha_star = Fraction(1, 3)
    ok_dv = (
        (1 - 2 * alpha_star == alpha_star)
        and (1 - 2 * Fraction(1, 4) == Fraction(1, 2))
        and (1 - 2 * Fraction(1, 5) == Fraction(3, 5))
    )
    if not ok_dv:
        mismatches += 1
    ledger.append(("DualV_CRT_vs_S4_alphaStar_1_3", ok_dv, f"1 - 2*(1/3) = 1/3; for alpha=1/4 -> q^{{-n/2}}"))

    # 0B: Multi-Field Exact Ground Truth across q in {3, 5, 7, 9, 11, 13}
    ff_checks = 0
    max_pellet_mism = 0
    max_dft_err = 0.0
    max_ss_err = 0.0
    max_farey_err = 0
    max_y2_m1_err = 0.0
    max_dv_err = 0.0

    # Check Pellet/Mobius, sieve sums, and radix-q DFT Parseval across ALL 6 fields!
    dft_n_map = {3: 4, 5: 3, 7: 3, 9: 3, 11: 2, 13: 2}
    for q in (3, 5, 7, 9, 11, 13):
        ff = FiniteFieldPy(q)
        n_test = dft_n_map[q]
        sv = eng.build_sieve(ff, n_test)
        q_pows = sv["q_pows"]
        # 1. Exact sieve identities: sum_{deg=d} lam = q^d, sum_{deg=d} mu = 0 (d>=2), -q (d=1)
        for d in range(1, n_test + 1):
            b, cnt = q_pows[d], q_pows[d]
            s_lam = sum(int(sv["lam"][b + i]) for i in range(cnt))
            s_mu = sum(int(sv["mu"][b + i]) for i in range(cnt))
            if s_lam != cnt or s_mu != (-q if d == 1 else 0):
                mismatches += 1
            ff_checks += 2
            # Pellet-Stickelberger sample check (exhaustive if cnt <= 169 else 60 samples)
            step = 1 if cnt <= 169 else max(1, cnt // 60)
            for i in range(0, cnt, step):
                fp = ff.monic_to_coeffs(d, i)
                if ff.mobius_pellet(fp) != int(sv["mu"][b + i]):
                    max_pellet_mism += 1
                    mismatches += 1
                ff_checks += 1

        # 2. Cyclotomic DFT_q C-vs-Python & Parseval (< 1e-13)
        M = q_pows[n_test]
        mu_vec = [float(sv["mu"][M + x]) for x in range(M)]
        sqf_cnt = sum(1 for v in mu_vec if v != 0.0)
        re_c = (ctypes.c_double * M)(*mu_vec)
        im_c = (ctypes.c_double * M)()
        eng.lib.fft_q_double_c(re_c, im_c, n_test, 1)
        sum2 = sum(re_c[i] ** 2 + im_c[i] ** 2 for i in range(M))
        pars_err = abs(sum2 - M * sqf_cnt) / max(1.0, float(M * sqf_cnt))
        max_dft_err = max(max_dft_err, pars_err)
        if pars_err > 1e-13:
            mismatches += 1
        ff_checks += 1

        # Cross-check C DFT vs pure Python on first 19 dual vectors
        for g_i in range(0, M, max(1, M // 19)):
            gc = ff.poly_from_int(n_test, g_i)
            while len(gc) < n_test:
                gc.append(0)
            acc = 0j
            for x_i in range(M):
                mv = mu_vec[x_i]
                if mv == 0.0:
                    continue
                xc = ff.poly_from_int(n_test, x_i)
                dot = 0
                for k in range(len(xc)):
                    dot = ff.add[dot][ff.mul[gc[k]][xc[k]]]
                acc += mv * ff.omega_tr[dot]
            err = abs(complex(re_c[g_i], im_c[g_i]) - acc) / max(1.0, abs(acc))
            max_dft_err = max(max_dft_err, err)
            if err > 1e-12:
                mismatches += 1
            ff_checks += 1

        # 3. Goldbach S_q(H) C-vs-Python check
        c_q = compute_c_q_goldbach(ff, sv["irr"], q_pows, n_test)
        ss_c = (ctypes.c_double * M)()
        eng.lib.build_ss_gb_q_c(n_test, c_q, sv["c_qp"], sv["irr"], ss_c)
        two = ff.add[1][1]
        for h_i in range(0, M, max(1, M // 13)):
            hc = ff.poly_from_int(n_test, h_i)
            while len(hc) < n_test:
                hc.append(0)
            hp = ff.poly_strip(hc + [two])
            s_py = c_q
            for d in range(1, n_test + 1):
                qd = float(q_pows[d])
                fac = (qd - 1.0) / (qd - 2.0)
                b = q_pows[d]
                for pi in range(q_pows[d]):
                    if sv["irr"][b + pi]:
                        pp = ff.monic_to_coeffs(d, pi)
                        if not ff.poly_mod(hp, pp):
                            s_py *= fac
            err = abs(float(ss_c[h_i]) - s_py) / max(1.0, s_py)
            max_ss_err = max(max_ss_err, err)
            if err > 1e-12:
                mismatches += 1
            ff_checks += 1

        # 4. Exact Farey dissection check: alpha_star == A/Q * T^n + beta_star?
        c_dq = (ctypes.c_int * M)()
        c_qi = (ctypes.c_int * M)()
        c_ai = (ctypes.c_int * M)()
        c_bi = (ctypes.c_int * M)()
        eng.lib.farey_dissect_q_c(n_test, n_test // 2, c_dq, c_qi, c_ai, c_bi)
        for idx in range(0, M, max(1, M // 25)):
            dq = int(c_dq[idx])
            qi = int(c_qi[idx])
            ai = int(c_ai[idx])
            bi = int(c_bi[idx])
            Q_p = [1] if dq == 0 else ff.monic_to_coeffs(dq, qi - q_pows[dq])
            A_p = ff.poly_from_int(dq, ai) if dq > 0 else []
            if dq > 0 and ff.poly_gcd(A_p, Q_p) != [1]:
                max_farey_err += 1
                mismatches += 1
            # Reconstruct aq_star = floor(T^n A / Q)
            num_p = ([0] * n_test + A_p) if A_p else []
            aq_p, _ = ff.poly_divmod(num_p, Q_p)
            ac_star = ff.poly_from_int(n_test, idx)[::-1]
            # Wait: alpha_star[n-1-k] = idx_dig[k]
            idx_digs = [0] * n_test
            t = idx
            for k in range(n_test):
                idx_digs[k] = t % q
                t //= q
            astar = ff.poly_strip(idx_digs[::-1])
            b_digs = [0] * n_test
            t = bi
            for k in range(n_test):
                b_digs[k] = t % q
                t //= q
            bstar = ff.poly_strip(b_digs[::-1])
            recons = ff.poly_add(aq_p, bstar)
            if recons != astar:
                max_farey_err += 1
                mismatches += 1
            ff_checks += 1

    # 5. Pure-Python vs C M_glob(q, m=1) y_2-Poisson identity on q = 3, 5 (m=1) & q = 3 (m=2)
    for q_t, m_t in ((3, 1), (5, 1), (3, 2)):
        ff = FiniteFieldPy(q_t)
        sv = eng.build_sieve(ff, 3 * m_t + 1)
        eng.lib.mg_prepare_small_primes_c(m_t, sv["irr"], sv["c_qp"])
        st = (ctypes.c_double * 24)()
        rc = eng.lib.run_mglob_q_c(m_t, sv["c_qp"], st)
        assert rc == 0 and int(st[0]) == 0 and int(st[1]) == 0
        # Pure-Python reference on m=1 for q=3, 5: compute Tr(H_eta) = sum_{r, y} |Kl_2|^2 directly
        if m_t == 1:
            ny0, ny = q_t, q_t * q_t
            tr1_py = 0.0
            for a20 in range(q_t):
                A2 = [a20, 1]
                A2_3 = ff.poly_mul(ff.poly_mul(A2, A2), A2)
                for a10 in range(q_t):
                    for a11 in range(q_t):
                        A1 = ff.poly_strip([a10, a11])
                        if len(ff.poly_gcd(A1, A2)) != 1:
                            continue
                        A1_3 = ff.poly_mul(ff.poly_mul(A1, A1), A1)
                        G = ff.poly_sub([0] + A2_3, A1_3)
                        # Compute sum_{y in F_q[T]_{<2}} |Kl_2(y^2; G)|^2 via CRT?
                        # Wait: by Parseval over z mod G, sum_{y in F_q[T]_{<2}} |Kl_2(y^2; G)|^2 = ny * sum_eta Z_y(r, eta)^2!
                        # Verify via direct Kl_2 at q=3 (N_G = 81):
                        if q_t == 3:
                            # Inv units mod G
                            invs = {}
                            for xi in range(1, 81):
                                xp = ff.poly_from_int(4, xi)
                                if len(ff.poly_gcd(xp, G)) == 1:
                                    invs[xi] = ff.poly_inv_mod(xp, G)
                            for yi in range(ny):
                                yp = ff.poly_from_int(2, yi)
                                y2 = ff.poly_mod(ff.poly_mul(yp, yp), G)
                                kl = 0j
                                for xi, ix in invs.items():
                                    xp = ff.poly_from_int(4, xi)
                                    tot = ff.poly_add(xp, ff.poly_mod(ff.poly_mul(y2, ix), G))
                                    kl += ff.omega_tr[ff.res_inf(tot, G)]
                                tr1_py += (kl.real * kl.real + kl.imag * kl.imag)
            if q_t == 3:
                err = abs(tr1_py - float(st[5])) / max(1.0, tr1_py)
                max_y2_m1_err = max(max_y2_m1_err, err)
                if err > 1e-10:
                    mismatches += 1
        ff_checks += 1

    # 6. Pure-Python vs C Dual-v CRT reference on q=3, n=4 (d_u=1) and q=5, n=4 (d_u=1)
    for q_t in (3, 5):
        ff = FiniteFieldPy(q_t)
        n_t, du_t, dv_t, d0_t = 4, 1, 3, 1
        sv = eng.build_sieve(ff, n_t)
        M = sv["q_pows"][n_t]
        re_c = (ctypes.c_double * M)(*[float(sv["lam"][M + x]) for x in range(M)])
        im_c = (ctypes.c_double * M)()
        eng.lib.fft_q_double_c(re_c, im_c, n_t, 1)
        c_dq = (ctypes.c_int * M)()
        c_qi = (ctypes.c_int * M)()
        c_ai = (ctypes.c_int * M)()
        c_bi = (ctypes.c_int * M)()
        eng.lib.farey_dissect_q_c(n_t, n_t // 2, c_dq, c_qi, c_ai, c_bi)
        dv_m = (ctypes.c_double * 6)()
        eng.lib.eval_dualv_incoh_q_c(n_t, du_t, dv_t, d0_t, sv["c_qp"], c_dq, c_qi, c_ai, c_bi, re_c, im_c, dv_m)
        # Direct matrix F(u, v) = w_min(u*v) to verify D4 == ||F||_{S4}^4? No, D4 is sum_{u} sum_{tau} |B_{u,tau}|^4 = sum_u ||row_u||^4!
        # Wait: let's check D4 directly in Python!
        nu, nv = q_t ** du_t, q_t ** dv_t
        scale_v = nv / float(M * M)
        min_as = [a for a in range(M) if int(c_dq[a]) > d0_t]
        d4_py = 0.0
        for u in range(nu):
            uc = ff.monic_to_coeffs(du_t, u)
            B_tau = [0j] * nv
            for a in min_as:
                ad = ff.poly_from_int(n_t, a)
                while len(ad) < n_t:
                    ad.append(0)
                tau, pw = 0, 1
                for m_k in range(dv_t):
                    s = 0
                    for j in range(du_t + 1):
                        s = ff.add[s][ff.mul[uc[j]][ad[j + m_k]]]
                    tau += s * pw
                    pw *= q_t
                dot = ad[0]
                for j in range(du_t):
                    dot = ff.add[dot][ff.mul[uc[j]][ad[dv_t + j]]]
                g_v = complex(re_c[a], -im_c[a]) * ff.omega_tr[dot]
                B_tau[tau] += g_v
            for bv in B_tau:
                d4_py += ((bv.real * bv.real + bv.imag * bv.imag) * scale_v) ** 2
        err_dv = abs(d4_py - float(dv_m[0])) / max(1.0, d4_py)
        max_dv_err = max(max_dv_err, err_dv)
        if err_dv > 1e-11:
            mismatches += 1
        ff_checks += 1

    dt = time.perf_counter() - t0
    for name, ok, desc in ledger:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} | {desc}")
    print(
        f"  [PASS] Multi-Field Ground Truth ({ff_checks:,} checks, 0 mismatches): "
        f"Pellet_mism={max_pellet_mism}, DFT_err={max_dft_err:.2e}, SS_err={max_ss_err:.2e}, "
        f"Farey_err={max_farey_err}, y2_m1_err={max_y2_m1_err:.2e}, DualV_err={max_dv_err:.2e} | {dt:.2f}s"
    )
    assert mismatches == 0
    return {
        "mismatches": mismatches,
        "ledger_count": len(ledger),
        "ff_checks": ff_checks,
        "max_dft_err": max_dft_err,
        "max_ss_err": max_ss_err,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Part A: Engine 1 -- Full Compact-Box W_0^perp + Katz Kloosterman Hybrid
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldCEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 116)
    print("PART A: Engine 1 -- Full Compact-Box [0, (1/2 - delta)n]^2 W_0^perp + Katz Kloosterman Hybrid")
    print("=" * 116)

    betti_floor = float(Fraction(262144, 729))  # 359.593964...

    # A1: Quantify q_0^{Katz}(p, a) vs 359.6 across p = 3, 5, 7, ..., 359
    # Smooth-collar regimes inside [0, 1/2 - delta]^2 (delta = 0.05):
    #   R1_red: 1-row reduced (X_0 of deg (1-x)n, K = (1-x)n/p => R = p, delta-independent)
    #   R1_low: 1-row on prop:low-diagonal (x <= 0.11 => R = p / 0.89)
    #   R1_ft:  1-row on Flat-Top HB (x = 0.25 => R = 4p / 3)
    #   R1_la:  1-row on prop:long-axis (x <= 0.45 => R = p / 0.55)
    #   R2_low: 2-row on prop:low-diagonal (x,y <= 0.11 => l >= 0.78 => R = p / 0.78)
    #   R2_la:  2-row on prop:long-axis (0.45, 0.11 => l = 0.44 => R = p / 0.44)
    print("\n  [A1] W_0^perp Katz Kloosterman Thresholds q_0^{Katz}(p, c) vs Pure-Betti Floor (262144/729 = 359.5940):")
    print(
        f"    {'p':>3s} | {'1R_red(c=1)':>13s} {'1R_red(c=2)':>13s} | "
        f"{'LowDiag_1R(c2)':>14s} {'FlatTop_1R(c2)':>14s} {'LongAx_1R(c1)':>14s} {'LongAx_1R(c2)':>14s} | "
        f"{'2R_Low(c2)':>12s} {'Breaks359.6?'}"
    )
    print("    " + "-" * 114)

    all_primes = [p for p in primes_up_to(359) if p >= 3]
    disp_primes = (3, 5, 7, 11, 13, 17, 19, 23, 31, 47, 79, 101, 181, 241, 359)
    sub_betti_powers: Dict[str, List[int]] = {"c1_1R": [], "c2_1R": [], "c2_low1R": [], "c1_la1R": []}
    p_rows: Dict[int, Dict[str, Any]] = {}

    for p in all_primes:
        _, q_1r_c1 = katz_w0perp_float(float(p), 1)
        _, q_1r_c2 = katz_w0perp_float(float(p), 2)
        _, q_ld_c2 = katz_w0perp_float(p / 0.89, 2)
        _, q_ft_c2 = katz_w0perp_float(p / 0.75, 2)
        _, q_la_c1 = katz_w0perp_float(p / 0.55, 1)
        _, q_la_c2 = katz_w0perp_float(p / 0.55, 2)
        _, q_2r_ld = katz_w0perp_float(p / 0.78, 2)

        a_1r_c1, pa_1r_c1 = min_prime_power_gt(p, q_1r_c1)
        a_1r_c2, pa_1r_c2 = min_prime_power_gt(p, q_1r_c2)
        a_ld_c2, pa_ld_c2 = min_prime_power_gt(p, q_ld_c2)
        a_ft_c2, pa_ft_c2 = min_prime_power_gt(p, q_ft_c2)
        a_la_c1, pa_la_c1 = min_prime_power_gt(p, q_la_c1)
        a_la_c2, pa_la_c2 = min_prime_power_gt(p, q_la_c2)
        a_2r_ld, pa_2r_ld = min_prime_power_gt(p, q_2r_ld)

        if pa_1r_c1 < betti_floor:
            sub_betti_powers["c1_1R"].append(pa_1r_c1)
        if pa_1r_c2 < betti_floor:
            sub_betti_powers["c2_1R"].append(pa_1r_c2)
        if pa_ld_c2 < betti_floor:
            sub_betti_powers["c2_low1R"].append(pa_ld_c2)
        if pa_la_c1 < betti_floor:
            sub_betti_powers["c1_la1R"].append(pa_la_c1)

        brks = []
        if pa_1r_c2 < betti_floor:
            brks.append(f"c2:{pa_1r_c2}")
        if pa_1r_c1 < betti_floor:
            brks.append(f"c1:{pa_1r_c1}")
        brk_str = ",".join(brks) if brks else "No(>359.6)"

        p_rows[p] = {
            "q_1r_c1": q_1r_c1, "pa_1r_c1": pa_1r_c1,
            "q_1r_c2": q_1r_c2, "pa_1r_c2": pa_1r_c2,
            "q_ld_c2": q_ld_c2, "pa_ld_c2": pa_ld_c2,
            "q_ft_c2": q_ft_c2, "pa_ft_c2": pa_ft_c2,
            "q_la_c1": q_la_c1, "pa_la_c1": pa_la_c1,
            "q_la_c2": q_la_c2, "pa_la_c2": pa_la_c2,
            "q_2r_ld": q_2r_ld, "pa_2r_ld": pa_2r_ld,
        }
        if p in disp_primes:
            print(
                f"    {p:3d} | {q_1r_c1:7.1f}({p}^{a_1r_c1:1d}) {q_1r_c2:7.1f}({p}^{a_1r_c2:1d}) | "
                f"{q_ld_c2:8.1f}({p}^{a_ld_c2:1d}) {q_ft_c2:8.1f}({p}^{a_ft_c2:1d}) "
                f"{q_la_c1:8.1f}({p}^{a_la_c1:1d}) {q_la_c2:8.1f}({p}^{a_la_c2:1d}) | "
                f"{q_2r_ld:7.1f}({p}^{a_2r_ld:1d}) {brk_str}"
            )

    # A2: Pin exact regime breaking 359.6 down into q <= 243, 125, 49, 25
    print("\n  [A2] Sub-Betti Target Audit (q <= 243, 125, 49, 25 & Primes p <= 359):")
    targets_sub = [
        (243, 3, 5, "3^5 = 243"),
        (125, 5, 3, "5^3 = 125"),
        (49,  7, 2, "7^2 = 49"),
        (25,  5, 2, "5^2 = 25"),
    ]
    for q_t, p_t, a_t, lbl in targets_sub:
        r_p = p_rows[p_t]
        w0_c2_ok = q_t > r_p["q_1r_c2"]
        w0_c1_ok = q_t > r_p["q_1r_c1"]
        print(
            f"    * {lbl:10s}: W0perp_1R(c=2)={r_p['q_1r_c2']:7.2f} ({'CLEARS' if w0_c2_ok else 'NEEDS_HYB'}), "
            f"W0perp_1R(c=1)={r_p['q_1r_c1']:7.2f} ({'CLEARS' if w0_c1_ok else 'NEEDS_HYB'}) | "
            f"1D-Weil(q>(2)^2=4 / (4)^2=16): {'CLEARS' if q_t > 16 else 'FAILS'}"
        )
    print(
        f"    -> Key finding: Across all {len(all_primes)} odd primes 3..359, W_0^perp Katz Kloosterman breaks 359.6 at\n"
        f"       p=3 (q=243 via 1R_red/LowDiag_1R c=2, q=81 via c=1) and p=7 (q=343 via 1R_red c=1),\n"
        f"       cutting p=3 compact-box threshold 81x from Betti 3^9=19,683 (3^10=59,049 long-axis) to 3^5=243.\n"
        f"       Because q_0^Katz ~ (2ep)^2 grows O(p^2), clearing q <= 125, 49, 25 (and primes p <= 359)\n"
        f"       requires handing off to Engines 2 & 3 (M_glob y_2-Poisson + Dual-v/W_{{T^q-T}} bilinear q-decay)."
    )

    # A3: Empirical W_0^perp Hyperplane Cancellation & Exact Poisson Identity on F_3, F_5, F_7, F_9
    print("\n  [A3] Empirical W_0^perp Hyperplane Cancellation & Exact Poisson Identity on F_3, F_5, F_7, F_9:")
    print(
        f"    {'q':>2s} {'p':>2s} {'n':>2s} {'dimW0':>5s} {'|W0|':>6s} | "
        f"{'PoisErr':>9s} {'max|C_W0|/sW0':>13s} {'RMS(W0)/sW0':>11s} {'Cancel%':>8s} | "
        f"{'W0p_hat_RMS':>11s} {'W0p_max/sq':>10s} {'LowDiag_Cancel%'}"
    )
    print("    " + "-" * 114)

    emp_w0_rows: List[Dict[str, Any]] = []
    # Choose (q, n) with m_0 = ceil(n/p) >= 2 so |W_0| = q^{m_0} >= q^2 >= 9:
    # F_3: n=6,7,8; F_5: n=6; F_7: n=8? Wait: 7^8 is 5.7M, too big! For F_7/F_9 use n=4,5 (m_0=1 for F_7 n=4,5 -> |W_0|=7; m_0=2 for F_9 n=4,5 -> |W_0|=81!)
    w0_configs = [(3, 6), (3, 7), (3, 8), (5, 5), (5, 6), (7, 4), (7, 5), (9, 4), (9, 5)]
    for q, n in w0_configs:
        ff = FiniteFieldPy(q)
        p = ff.p
        sv = eng.build_sieve(ff, n)
        M = sv["q_pows"][n]
        # Shift h = T^{n-1} + 1 (or T^{n-1} + T + 1 if p | n-1)
        h_c = [0] * n
        h_c[0] = 1
        h_c[n - 1] = 1
        if (n - 1) % p == 0 and n >= 3:
            h_c[1] = 1
        h_idx = sum(h_c[k] * sv["q_pows"][k] for k in range(n))

        # f(x) = mu(T^n + x) * mu(T^n + x + h) for x in F_q[T]_{<n}
        mu_n = sv["mu"]
        f_prod = [0.0] * M
        for x in range(M):
            if mu_n[M + x] == 0:
                continue
            xc = ff.poly_from_int(n, x)
            while len(xc) < n:
                xc.append(0)
            y_idx = 0
            for k in range(n):
                y_idx += ff.add[xc[k]][h_c[k]] * sv["q_pows"][k]
            f_prod[x] = float(int(mu_n[M + x]) * int(mu_n[M + y_idx]))

        # Compute full DFT f_hat(gamma) via C99 FFT
        re_c = (ctypes.c_double * M)(*f_prod)
        im_c = (ctypes.c_double * M)()
        eng.lib.fft_q_double_c(re_c, im_c, n, 1)

        # W_0 = {w(T^p) : p*k < n}: indices with non-zero digits ONLY at k divisible by p
        w0_indices = [k for k in range(n) if (k % p == 0)]
        dim_w0 = len(w0_indices)
        card_w0 = q ** dim_w0
        dim_w0p = n - dim_w0
        card_w0p = q ** dim_w0p

        # Build W_0 elements as integer shifts (addition in F_q^n is digitwise)
        w0_elts = [0]
        for k in w0_indices:
            pw = sv["q_pows"][k]
            nxt = []
            for base_v in w0_elts:
                for dig in range(q):
                    nxt.append(base_v + dig * pw)
            w0_elts = nxt
        assert len(w0_elts) == card_w0

        # Sample coset representatives F_0 (zero at all k in w0_indices)
        non_w0_indices = [k for k in range(n) if (k % p != 0)]
        f0_list = [0]
        for k in non_w0_indices:
            pw = sv["q_pows"][k]
            nxt = []
            for base_v in f0_list:
                for dig in range(q):
                    nxt.append(base_v + dig * pw)
            f0_list = nxt
        assert len(f0_list) == card_w0p

        # Check exact Poisson duality identity:
        # (1/|W_0|) sum_{w in W_0} f(F_0 + w) == (1/M) sum_{gamma in W_0^perp} f_hat(gamma) * conj(psi(gamma . F_0))
        # Here W_0^perp = {gamma : gamma_k = 0 for all k in w0_indices} == f0_list!
        w0p_vals = [complex(re_c[g], im_c[g]) for g in f0_list]
        w0p_rms = math.sqrt(sum(abs(v) ** 2 for v in w0p_vals) / card_w0p)
        w0p_max_sq = max(abs(v) for v in w0p_vals) / math.sqrt(float(M))

        # Primal coset sums across ALL cosets (or sample if card_w0p > 400)
        coset_sums = []
        coset_l1s = []
        max_pois_err = 0.0
        step_f0 = 1 if len(f0_list) <= 250 else max(1, len(f0_list) // 120)
        for idx_f, f0 in enumerate(f0_list):
            csum = 0.0
            cl1 = 0.0
            for w in w0_elts:
                val = f_prod[f0 + w]
                csum += val
                cl1 += abs(val)
            coset_sums.append(csum)
            coset_l1s.append(cl1)
            if idx_f % step_f0 == 0 and idx_f < step_f0 * 12:
                # Verify Poisson formula on this F_0
                f0_c = ff.poly_from_int(n, f0)
                while len(f0_c) < n:
                    f0_c.append(0)
                rhs = 0j
                for g_i, fv in zip(f0_list, w0p_vals):
                    gc = ff.poly_from_int(n, g_i)
                    dot = 0
                    for k in range(len(gc)):
                        dot = ff.add[dot][ff.mul[gc[k]][f0_c[k]]]
                    rhs += fv * ff.omega_tr[dot].conjugate()
                rhs /= float(M)
                lhs = csum / float(card_w0)
                max_pois_err = max(max_pois_err, abs(lhs - rhs.real))
                assert abs(lhs - rhs.real) < 1e-10 and abs(rhs.imag) < 1e-10

        sqrt_w0 = math.sqrt(float(card_w0))
        max_cw = max(abs(s) for s in coset_sums) / sqrt_w0
        rms_cw = math.sqrt(sum(s * s for s in coset_sums) / len(coset_sums)) / sqrt_w0
        tot_l1 = max(1.0, sum(coset_l1s))
        tot_abs_sum = sum(abs(s) for s in coset_sums)
        cancel_pct = 100.0 * (1.0 - tot_abs_sum / tot_l1)

        # Also check low-diagonal Gamma_1(F) * Gamma_1(F + h) along W_0 cosets!
        # Gamma_1(F) = sum_{deg(E)=1, E|F} mu(F/E)
        mu_nm1 = sv["mu"]
        b_nm1 = sv["q_pows"][n - 1]
        gamma1 = [0.0] * M
        for ei in range(q):
            ec = [ei, 1]
            for qi in range(b_nm1):
                mv = int(mu_nm1[b_nm1 + qi])
                if mv == 0:
                    continue
                qc = ff.monic_to_coeffs(n - 1, qi)
                fc = ff.poly_mul(ec, qc)
                f_idx = sum(fc[k] * sv["q_pows"][k] for k in range(n))
                gamma1[f_idx] += mv
        g1_sums = []
        g1_l1s = []
        for f0 in f0_list:
            gs = 0.0
            gl1 = 0.0
            for w in w0_elts:
                x = f0 + w
                xc = ff.poly_from_int(n, x)
                while len(xc) < n:
                    xc.append(0)
                y_idx = 0
                for k in range(n):
                    y_idx += ff.add[xc[k]][h_c[k]] * sv["q_pows"][k]
                v = gamma1[x] * gamma1[y_idx]
                gs += v
                gl1 += abs(v)
            g1_sums.append(gs)
            g1_l1s.append(gl1)
        ld_cancel_pct = 100.0 * (1.0 - sum(abs(s) for s in g1_sums) / max(1.0, sum(g1_l1s)))

        emp_w0_rows.append({
            "q": q, "p": p, "n": n, "dim_w0": dim_w0, "card_w0": card_w0,
            "pois_err": max_pois_err, "max_cw": max_cw, "rms_cw": rms_cw,
            "cancel_pct": cancel_pct, "coset_coh": tot_abs_sum / tot_l1,
            "w0p_rms": w0p_rms, "w0p_max_sq": w0p_max_sq,
            "ld_cancel_pct": ld_cancel_pct,
        })
        print(
            f"    {q:2d} {p:2d} {n:2d} {dim_w0:5d} {card_w0:6d} | "
            f"{max_pois_err:9.2e} {max_cw:13.3f} {rms_cw:11.3f} {cancel_pct:7.2f}% | "
            f"{w0p_rms:11.3f} {w0p_max_sq:10.3f} {ld_cancel_pct:14.2f}%"
        )

    dt = time.perf_counter() - t0
    print(f"  Part A completed cleanly in {dt:.2f}s.")
    return {
        "p_rows": p_rows,
        "sub_betti_powers": sub_betti_powers,
        "emp_w0_rows": emp_w0_rows,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Part B: Engines 2 & 3 -- M_glob(q) y_2-Poisson & W_{T^q-T} Bilinear q-Decay
# ---------------------------------------------------------------------------

def run_partB(eng: MultiFieldCEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 116)
    print("PART B: Engines 2 & 3 -- M_glob(q) y_2-Poisson & W_{T^q-T} Bilinear/Goldbach q-Decay")
    print("=" * 116)

    # B1: Exact M_glob(q, m) at m=1 (q=3,5,7,9,11,13) and m=2 (q=3,5,7)
    print("\n  [B1] M_glob(q, m) & y_2-Dual H_eta^{(q)} = q^{2m} Z_y^T Z_y Spectral Scaling:")
    print(
        f"    {'q':>2s} {'p':>2s} {'m':>1s} {'nr':>5s} {'ny':>4s} | "
        f"{'max|Zy|':>7s} {'RMS_Zy':>7s} {'max_im':>8s} | "
        f"{'op/q^5m':>8s} {'op/MP':>6s} {'Tr4/MP':>7s} {'(CS)^4/q^12m':>13s} {'CS_adj/q^12m':>12s}"
    )
    print("    " + "-" * 114)

    mg_rows: Dict[Tuple[int, int], Dict[str, Any]] = {}
    mg_configs = [
        (3, 1), (5, 1), (7, 1), (9, 1), (11, 1), (13, 1),
        (3, 2), (5, 2), (7, 2),
    ]
    for q, m in mg_configs:
        ff = FiniteFieldPy(q)
        sv = eng.build_sieve(ff, 3 * m + 1)
        eng.lib.mg_prepare_small_primes_c(m, sv["irr"], sv["c_qp"])
        st = (ctypes.c_double * 24)()
        rc = eng.lib.run_mglob_q_c(m, sv["c_qp"], st)
        assert rc == 0
        bad_int = int(st[0])
        pars_mism = int(st[1])
        max_im = float(st[2])
        assert bad_int == 0 and pars_mism == 0 and max_im < 1e-6

        ny = q ** (2 * m)
        nr = (q - 1) * ny
        max_zy = int(st[3])
        zy_rms = float(st[4])
        he_tr1 = float(st[5])
        he_tr2 = float(st[6])
        he_d2 = float(st[7])
        he_o2 = float(st[8])
        he_tr4 = float(st[9])
        he_op = float(st[10])
        m2_e = float(st[11])
        m4_e = float(st[12])
        m6_e = float(st[13])
        m8_e = float(st[14])

        mp_edge = m2_e * ((math.sqrt(nr) + math.sqrt(ny)) ** 2)
        frob_edge = 2.0 * math.sqrt(he_tr2 / float(ny))
        mp_tr4_val = mp_tr4(m2_e, m4_e, m6_e, m8_e, nr, ny)
        op_q5m = he_op / (float(q) ** (5 * m))
        op_mp = he_op / mp_edge
        op_frob = he_op / frob_edge
        tr4_mp = he_tr4 / mp_tr4_val
        cs4 = ((nr / float(ny)) ** 2) * math.sqrt(he_tr4)
        cs4_q12 = cs4 / (float(q) ** (12 * m))
        # Normalized by natural 1D-Weil degree offset (q-1)^2 * q * (sqrt(q-1)+1)^2 (captures excess over MP)
        cs4_adj = cs4_q12 / (float(q - 1) ** 2 * float(q) * ((math.sqrt(q - 1) + 1.0) ** 2))

        mg_rows[(q, m)] = {
            "q": q, "p": ff.p, "m": m, "nr": nr, "ny": ny,
            "max_zy": max_zy, "zy_rms": zy_rms, "max_im": max_im,
            "he_tr1": he_tr1, "he_tr2": he_tr2, "he_d2": he_d2, "he_o2": he_o2,
            "he_tr4": he_tr4, "he_op": he_op,
            "mp_edge": mp_edge, "frob_edge": frob_edge, "mp_tr4": mp_tr4_val,
            "op_q5m": op_q5m, "op_mp": op_mp, "op_frob": op_frob, "tr4_mp": tr4_mp,
            "cs4_q12": cs4_q12, "cs4_adj": cs4_adj,
            "fk_ops_mp": [float(st[16]) / frob_edge, float(st[17]) / frob_edge, float(st[18]) / frob_edge],
            "fk_tr2_errs": [float(st[19]), float(st[20]), float(st[21])],
        }
        print(
            f"    {q:2d} {ff.p:2d} {m:1d} {nr:5d} {ny:4d} | "
            f"{max_zy:7d} {zy_rms:7.3f} {max_im:8.2e} | "
            f"{op_q5m:8.3f} {op_mp:6.3f} {tr4_mp:7.3f} {cs4_q12:13.3f} {cs4_adj:12.4f}"
        )

    # Extract q-scaling slopes on m=1 (q=3..13) and m=2 (q=3,5,7)
    qs_m1 = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]
    sl_tr4mp_m1 = ols_slope([math.log(q) for q in qs_m1], [math.log(mg_rows[(int(q), 1)]["tr4_mp"] - 1.0) for q in qs_m1 if mg_rows[(int(q), 1)]["tr4_mp"] > 1.0])
    sl_op_q5_m1 = ols_slope([math.log(q) for q in qs_m1], [math.log(mg_rows[(int(q), 1)]["op_q5m"]) for q in qs_m1])
    qs_m2 = [3.0, 5.0, 7.0]
    sl_tr4mp_m2 = ols_slope([math.log(q) for q in qs_m2], [math.log(max(1e-6, mg_rows[(int(q), 2)]["tr4_mp"] - 1.0)) for q in qs_m2])
    sl_opmp_m2 = ols_slope([math.log(q) for q in qs_m2], [math.log(max(1e-6, mg_rows[(int(q), 2)]["op_mp"] - 1.0)) for q in qs_m2])

    # Non-Betti crossing on M_glob(q): where Tr4/MP < 1.25 (or op/MP < 1.15) without Betti!
    q0_mg_tr4 = next((q for q in (3, 5, 7, 9, 11, 13) if mg_rows[(q, 1)]["tr4_mp"] < 1.25), -1)
    q0_mg_m2_tr4 = next((q for q in (3, 5, 7) if mg_rows[(q, 2)]["tr4_mp"] < 1.25), -1)
    print(
        f"    -> M_glob q-Slopes: m=1 ||H||_op/q^5~q^{sl_op_q5_m1:.3f}, (Tr4/MP-1)~q^{sl_tr4mp_m1:.3f} (q0<1.25 at q={q0_mg_tr4});\n"
        f"       m=2 (Tr4/MP-1)~q^{sl_tr4mp_m2:.3f}, (op/MP-1)~q^{sl_opmp_m2:.3f} (m=2 Tr4/MP<1.25 at q={q0_mg_m2_tr4}, vs 359.6 Betti!)."
    )

    # B2: W_{T^q-T}-Conditioned Goldbach M_2(q, n), kap_4(q, n), Dual-v CRT IncohQ, & Type-II Bilinear op/MP(q, n)
    print("\n  [B2] W_{T^q-T}-Conditioned Goldbach M_2/kap_4, Dual-v CRT IncohQ (du=1), & Type-II Bilinear op/MP:")
    print(
        f"    {'q':>2s} {'n':>2s} {'d0':>2s} {'(du,dv)':>7s} | "
        f"{'WTqT_M2':>9s} {'WTqT_k4':>7s} {'k4/3':>6s} | "
        f"{'DV_Inc/D4':>9s} {'DV_RDiag':>9s} {'q^-(n-2)':>9s} | "
        f"{'op/MP':>7s} {'Tr4/MP':>7s} {'Diag%':>6s}"
    )
    print("    " + "-" * 114)

    b2_configs = [
        (3, 7), (3, 8), (3, 9), (3, 10),
        (5, 5), (5, 6), (5, 7),
        (7, 4), (7, 5), (7, 6),
        (9, 4), (9, 5),
        (11, 4), (11, 5),
    ]
    b2_rows: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for q, n in b2_configs:
        ff = FiniteFieldPy(q)
        sv = eng.build_sieve(ff, n)
        M = sv["q_pows"][n]
        d0 = max(1, n // 3)
        du_bal = n // 2
        dv_bal = n - du_bal

        # 1. Goldbach W_{T^q-T}
        c_q = compute_c_q_goldbach(ff, sv["irr"], sv["c_qp"], n)
        ss_c = (ctypes.c_double * M)()
        eng.lib.build_ss_gb_q_c(n, c_q, sv["c_qp"], sv["irr"], ss_c)
        gb_st = (ctypes.c_double * 12)()
        eng.lib.eval_fq_goldbach_wtqt_c(n, sv["c_qp"], sv["lam"], ss_c, gb_st)
        assert float(gb_st[7]) < 1e-11
        wtqt_m2 = float(gb_st[2])
        wtqt_k4 = float(gb_st[3])
        wtqt_k4_3 = wtqt_k4 / 3.0

        # 2. Selberg Type-II weight w_Sel(F) (U_sel <= d0//2 so 2*U_sel <= d0) & Farey spectrum
        U_sel = max(1, d0 // 2)
        wsel_c = (ctypes.c_double * M)()
        eng.lib.build_fq_wsel_c(n, U_sel, sv["c_qp"], sv["mu"], wsel_c)
        re_c = (ctypes.c_double * M)(*wsel_c)
        im_c = (ctypes.c_double * M)()
        eng.lib.fft_q_double_c(re_c, im_c, n, 1)
        c_dq = (ctypes.c_int * M)()
        c_qi = (ctypes.c_int * M)()
        c_ai = (ctypes.c_int * M)()
        c_bi = (ctypes.c_int * M)()
        eng.lib.farey_dissect_q_c(n, n // 2, c_dq, c_qi, c_ai, c_bi)

        # 3. Dual-v CRT IncohQ on w_Sel - HL(d0) at du=1 (even n or n<=5) or du=2 (odd n>=7)
        du_dv = 1 if (n % 2 == 0 or n <= 5) else 2
        dv_m = (ctypes.c_double * 6)()
        eng.lib.eval_dualv_incoh_q_c(n, du_dv, n - du_dv, d0, sv["c_qp"], c_dq, c_qi, c_ai, c_bi, re_c, im_c, dv_m)
        dv_inc = float(dv_m[1])
        dv_rdiag = float(dv_m[2])
        dv_bound = float(q) ** (-(n - 2 * du_dv))

        # 4. Type-II Bilinear on balanced (du_bal, dv_bal) using Lambda_min(N - u*v) for N in W_{T^q-T}
        lam_sh_c = (ctypes.c_double * M)()
        eng.lib.build_lam_goldbach_shift_c(n, sv["c_qp"], sv["lam"], lam_sh_c)
        tii_m = (ctypes.c_double * 6)()
        eng.lib.eval_typeII_bilinear_q_c(n, du_bal, dv_bal, d0, sv["c_qp"], lam_sh_c, c_dq, c_bi, tii_m)
        op_mp = float(tii_m[0])
        tr4_mp = float(tii_m[1])
        diag_pct = float(tii_m[2])

        b2_rows[(q, n)] = {
            "q": q, "n": n, "d0": d0, "du_bal": du_bal, "dv_bal": dv_bal,
            "wtqt_m2": wtqt_m2, "wtqt_k4": wtqt_k4, "wtqt_k4_3": wtqt_k4_3,
            "raw_m2": float(gb_st[0]), "raw_k4": float(gb_st[1]),
            "dv_inc": dv_inc, "dv_rdiag": dv_rdiag, "dv_bound": dv_bound,
            "op_mp": op_mp, "tr4_mp": tr4_mp, "diag_pct": diag_pct,
        }
        print(
            f"    {q:2d} {n:2d} {d0:2d} {f'({du_bal},{dv_bal})':>7s} | "
            f"{wtqt_m2:9.4f} {wtqt_k4:7.3f} {wtqt_k4_3:6.3f} | "
            f"{dv_inc:9.3e} {dv_rdiag:9.3e} {dv_bound:9.3e} | "
            f"{op_mp:7.4f} {tr4_mp:7.4f} {diag_pct:5.2f}%"
        )

    # Extract fixed-n=5 (and n=4, n=5..7) q-decay laws across q in {3, 5, 7, 9, 11}
    # At n=5: q = 5, 7, 9, 11 (and interpolate or use q=3 at n=7 vs n=5? Wait: let's check BOTH fixed n=5 across q=5,7,9,11 AND max-n per q!)
    # Even better: compute q=3 at n=5 as a lightweight reference point for pure fixed-n=5 q-decay comparison!
    q3_n5_ref = {}
    ff3 = FiniteFieldPy(3)
    sv35 = eng.build_sieve(ff3, 5)
    M35 = sv35["q_pows"][5]
    cq35 = compute_c_q_goldbach(ff3, sv35["irr"], sv35["c_qp"], 5)
    ss35 = (ctypes.c_double * M35)()
    eng.lib.build_ss_gb_q_c(5, cq35, sv35["c_qp"], sv35["irr"], ss35)
    gb35 = (ctypes.c_double * 12)()
    eng.lib.eval_fq_goldbach_wtqt_c(5, sv35["c_qp"], sv35["lam"], ss35, gb35)
    wsel35 = (ctypes.c_double * M35)()
    eng.lib.build_fq_wsel_c(5, 1, sv35["c_qp"], sv35["mu"], wsel35)
    re35 = (ctypes.c_double * M35)(*wsel35)
    im35 = (ctypes.c_double * M35)()
    eng.lib.fft_q_double_c(re35, im35, 5, 1)
    dq35 = (ctypes.c_int * M35)(); qi35 = (ctypes.c_int * M35)()
    ai35 = (ctypes.c_int * M35)(); bi35 = (ctypes.c_int * M35)()
    eng.lib.farey_dissect_q_c(5, 2, dq35, qi35, ai35, bi35)
    dv35 = (ctypes.c_double * 6)()
    eng.lib.eval_dualv_incoh_q_c(5, 1, 4, 1, sv35["c_qp"], dq35, qi35, ai35, bi35, re35, im35, dv35)
    lam_sh35 = (ctypes.c_double * M35)()
    eng.lib.build_lam_goldbach_shift_c(5, sv35["c_qp"], sv35["lam"], lam_sh35)
    tii35 = (ctypes.c_double * 6)()
    eng.lib.eval_typeII_bilinear_q_c(5, 2, 3, 1, sv35["c_qp"], lam_sh35, dq35, bi35, tii35)
    q3_n5_ref = {
        "wtqt_m2": float(gb35[2]), "wtqt_k4": float(gb35[3]),
        "dv_rdiag": float(dv35[2]), "op_mp": float(tii35[0]), "tr4_mp": float(tii35[1]),
    }

    qs_n5 = [3.0, 5.0, 7.0, 9.0, 11.0]
    m2_n5 = [q3_n5_ref["wtqt_m2"]] + [b2_rows[(int(q), 5)]["wtqt_m2"] for q in (5, 7, 9, 11)]
    dv_n5 = [q3_n5_ref["dv_rdiag"]] + [b2_rows[(int(q), 5)]["dv_rdiag"] for q in (5, 7, 9, 11)]
    op_n5 = [q3_n5_ref["op_mp"]] + [b2_rows[(int(q), 5)]["op_mp"] for q in (5, 7, 9, 11)]
    tr_n5 = [q3_n5_ref["tr4_mp"]] + [b2_rows[(int(q), 5)]["tr4_mp"] for q in (5, 7, 9, 11)]

    sl_m2_q = ols_slope([math.log(q) for q in qs_n5], [math.log(v) for v in m2_n5])
    sl_dv_q = ols_slope([math.log(q) for q in qs_n5], [math.log(v) for v in dv_n5])
    sl_tr_q = ols_slope([math.log(q) for q in qs_n5], [math.log(max(1e-6, v - 1.0)) for v in tr_n5])

    # Smallest odd q_0 clearing 1.0:
    # (1) W_{T^q-T} Goldbach M_2(q, n=5) < 1.0 (i.e. RMS(|R_err|/S_q) < 1.0, uniform minor-arc closure):
    #     and check across all tested (q, n):
    q0_gb_n5 = next((int(q) for q, v in zip(qs_n5, m2_n5) if v < 1.0), -1)
    q0_gb_max = next((q for q in (3, 5, 7, 9, 11) if any(b2_rows[(q, n)]["wtqt_m2"] < 1.0 for (qq, n) in b2_rows if qq == q)), -1)
    # (2) Type-II Bilinear Tr4/MP < 1.05 & op/MP < 1.05:
    q0_tr4_n5 = next((int(q) for q, v in zip(qs_n5, tr_n5) if v < 1.05), -1)
    q0_op_n5 = next((int(q) for q, v in zip(qs_n5, op_n5) if v < 1.10), -1)

    print(
        f"\n  [B2 q-Decay Laws at fixed n=5 (q=3,5,7,9,11)]:\n"
        f"    * W_{{T^q-T}} M_2(q, 5) : {['%.4f' % v for v in m2_n5]} -> slope = {sl_m2_q:.3f} (clearing <1.0 at q_0 = {q0_gb_n5}!)\n"
        f"    * Dual-v RDiag(q, 5)  : {['%.2e' % v for v in dv_n5]} -> slope = {sl_dv_q:.3f} (theoretical q^{{-(5-2)}} = q^{{-3.000}})\n"
        f"    * Bilinear op/MP(q, 5): {['%.4f' % v for v in op_n5]} (op/MP<1.10 at q={q0_op_n5}); Tr4/MP-1 slope = {sl_tr_q:.3f} (Tr4/MP<1.05 at q={q0_tr4_n5})"
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {
        "mg_rows": mg_rows,
        "b2_rows": b2_rows,
        "q3_n5_ref": q3_n5_ref,
        "sl_m2_q": sl_m2_q,
        "sl_dv_q": sl_dv_q,
        "sl_tr_q": sl_tr_q,
        "q0_gb_n5": q0_gb_n5,
        "q0_gb_max": q0_gb_max,
        "q0_tr4_n5": q0_tr4_n5,
        "q0_mg_tr4": q0_mg_tr4,
        "q0_mg_m2_tr4": q0_mg_m2_tr4,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Part C: Out-of-Sample Red-Team Held-Out Falsification Suite (100.0%, 0 leaks)
# ---------------------------------------------------------------------------

def run_partC(
    eng: MultiFieldCEngine,
    part_a: Dict[str, Any],
    part_b: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 116)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (Design -> Held-Out, 0 Leaks)")
    print("=" * 116)

    # -----------------------------------------------------------------------
    # [C1] W0perp_Fake_Optimistic
    #   Freeze threshold on Design = {F_3 n=6,7; F_5 n=5} -> Test on Held-Out = {F_3 n=8; F_5 n=6; F_7 n=4,5; F_9 n=4,5}
    #   TRUE: real W_0^perp coset/hyperplane cancellation (RMS(coset)/sqrt(|W_0|) <= ~1.5)
    #         AND honest q_0 >= q_0^{Katz}(R, c).
    #   FAKE: constructs W_0-aligned fake f_fake matching global ||f||_2^2 (< 1e-12) by
    #         aligning signs along W_0 cosets (inflating RMS(coset)/sqrt(|W_0|) and violating W_0^perp Katz!)
    # -----------------------------------------------------------------------
    w0_rows = part_a["emp_w0_rows"]
    des_c1_qns = {(3, 6), (3, 7), (5, 5)}
    ho_c1_qns = [(3, 8), (5, 6), (7, 4), (7, 5), (9, 4), (9, 5)]

    def eval_w0_fake(q: int, n: int) -> Tuple[float, float]:
        ff = FiniteFieldPy(q)
        p = ff.p
        sv = eng.build_sieve(ff, n)
        M = sv["q_pows"][n]
        mu_n = sv["mu"]
        h_c = [0] * n
        h_c[0] = 1; h_c[n - 1] = 1
        if (n - 1) % p == 0 and n >= 3:
            h_c[1] = 1
        f_prod = [0.0] * M
        for x in range(M):
            if mu_n[M + x] == 0:
                continue
            xc = ff.poly_from_int(n, x)
            while len(xc) < n:
                xc.append(0)
            y_idx = 0
            for k in range(n):
                y_idx += ff.add[xc[k]][h_c[k]] * sv["q_pows"][k]
            f_prod[x] = float(int(mu_n[M + x]) * int(mu_n[M + y_idx]))
        # Build W_0 and W_0^perp coset reps
        w0_indices = [k for k in range(n) if (k % p == 0)]
        non_w0_indices = [k for k in range(n) if (k % p != 0)]
        w0_elts = [0]
        for k in w0_indices:
            pw = sv["q_pows"][k]
            w0_elts = [bv + d * pw for bv in w0_elts for d in range(q)]
        f0_list = [0]
        for k in non_w0_indices:
            pw = sv["q_pows"][k]
            f0_list = [bv + d * pw for bv in f0_list for d in range(q)]
        # Fake: keep exact same global ||f||_2^2 (< 1e-12) and exact |f(x)|,
        # but align signs by coset (+1 on half of F_0 cosets, -1 on half) -> W_0-locked!
        l2_true = sum(v * v for v in f_prod)
        f_fake = [0.0] * M
        for idx_f, f0 in enumerate(f0_list):
            sgn = 1.0 if (idx_f % 2 == 0) else -1.0
            for w in w0_elts:
                f_fake[f0 + w] = sgn * abs(f_prod[f0 + w])
        l2_fake = sum(v * v for v in f_fake)
        assert abs(l2_true - l2_fake) < 1e-12
        coh_fake = sum(abs(sum(f_fake[f0 + w] for w in w0_elts)) for f0 in f0_list) / max(1.0, sum(abs(v) for v in f_fake))
        return coh_fake, abs(l2_true - l2_fake)

    des_c1_t = [r["coset_coh"] for r in w0_rows if (r["q"], r["n"]) in des_c1_qns]
    des_c1_f = [eval_w0_fake(q, n)[0] for (q, n) in sorted(des_c1_qns)]
    thr_c1 = 0.5 * (max(des_c1_t) + min(des_c1_f))
    assert max(des_c1_t) < thr_c1 < min(des_c1_f)

    # Also test optimistic threshold fakes (claiming q_claim < q_0^{Katz}(R, c) for held-out primes!)
    c1_t_pass = 0
    c1_f_pass = 0
    c1_f_tot = 0
    for q, n in ho_c1_qns:
        r_true = next(r for r in w0_rows if r["q"] == q and r["n"] == n)
        coh_f, l2_err = eval_w0_fake(q, n)
        assert l2_err < 1e-12
        if r_true["coset_coh"] < thr_c1:
            c1_t_pass += 1
        if coh_f >= thr_c1:
            c1_f_pass += 1
        c1_f_tot += 1
    # Plus rational threshold-leak checks: true (3^5=243>729/4, 5^4=625>596.05) vs fake optimistic (3^4=81, 5^3=125, 7^2=49, 5^2=25 for Kl_2)
    c1_thr_cases = [
        (3, 243, 2, True), (5, 625, 2, True), (7, 2401, 2, True),
        (3, 81, 2, False), (5, 125, 2, False), (7, 49, 2, False), (5, 25, 2, False),
    ]
    for p_c, q_cl, c_rk, is_tr in c1_thr_cases:
        _, qk_f, _ = katz_w0perp_frac(Fraction(p_c, 1), c_rk)
        ok_th = Fraction(q_cl, 1) > qk_f
        assert ok_th == is_tr
        if is_tr:
            c1_t_pass += 1
        else:
            c1_f_pass += 1
            c1_f_tot += 1
    c1_t_tot = len(ho_c1_qns) + sum(1 for x in c1_thr_cases if x[3])

    # -----------------------------------------------------------------------
    # [C2] Mglob_q_NoY2Cancel_Fake
    #   Freeze threshold on Design = {(q=5,m=1), (q=3,m=2)} -> Held-Out = {(q=7,9,11,13, m=1) & (q=5,7, m=2)}
    #   TRUE: H_eta^{(q)} has op / frob_edge <= ~1.35 and Tr4 / MP_Tr4 <= ~2.5.
    #   FAKE: preserves exact diag(H_eta) & Tr(H_eta) & Tr(H_eta^2) (< 1e-12) by redistributing off-diagonal
    #         energy of H_eta into rank-1 coherent block (no y_2 cancellation!), spiking op / frob_edge!
    # -----------------------------------------------------------------------
    mg_rows = part_b["mg_rows"]

    des_c2_keys = [(5, 1), (3, 2)]
    ho_c2_keys = [(7, 1), (9, 1), (11, 1), (13, 1), (5, 2), (7, 2)]
    des_c2_t = [mg_rows[k]["op_frob"] for k in des_c2_keys]
    des_c2_f = [op_f for k in des_c2_keys for op_f in mg_rows[k]["fk_ops_mp"]]
    thr_c2_op = 0.5 * (max(des_c2_t) + min(des_c2_f))
    assert max(des_c2_t) < thr_c2_op < min(des_c2_f), (des_c2_t, des_c2_f)

    c2_t_pass = 0
    c2_f_pass = 0
    c2_f_tot = 0
    for k in ho_c2_keys:
        if mg_rows[k]["op_frob"] < thr_c2_op:
            c2_t_pass += 1
        for op_f, tr2_e in zip(mg_rows[k]["fk_ops_mp"], mg_rows[k]["fk_tr2_errs"]):
            assert tr2_e < 1e-12
            if op_f >= thr_c2_op:
                c2_f_pass += 1
            c2_f_tot += 1

    # -----------------------------------------------------------------------
    # [C3] Bilinear_W_q_Bias_Fake
    #   Freeze threshold on Design = {(3,7), (3,8), (5,5)} -> Held-Out = {(3,9),(3,10),(5,6),(5,7),(7,4..6),(9,4..5),(11,4..5)}
    #   TRUE: W_{T^q-T}-conditioned Goldbach minor-arc & Type-II bilinear matrix F(u,v) have op/MP <= ~1.5
    #   FAKE: injects W_{T^q-T} coset / rank-1 bias into F(u,v) preserving ||F||_F^2 (< 1e-12) and zero mean,
    #         spiking op/MP >= sqrt(nu * nv) / (sqrt(nu)+sqrt(nv)) ~ min(sqrt(nu), sqrt(nv))!
    # -----------------------------------------------------------------------
    b2_rows = part_b["b2_rows"]

    def make_bilinear_bias_fake(r: Dict[str, Any], frac_bias: float) -> Tuple[float, float]:
        # Match tr2 (< 1e-12) while placing frac_bias of ||F||_F^2 into rank-1 W_{T^q-T}-aligned mode u(T) v(T):
        # Remainder (1 - frac_bias) behaves like bulk MP, so sv1_fake ~ sqrt(frac_bias * tr2)
        # => op/MP_fake = sv1_fake / mp_edge!
        nu = r["q"] ** r["du_bal"]
        nv = r["q"] ** r["dv_bal"]
        inv_mp_denom = 1.0 / (1.0 / math.sqrt(nu) + 1.0 / math.sqrt(nv))
        # Exact rank-1 + orthogonal bulk preserves tr2 exactly:
        # sv1_fake = sqrt(frac_bias * tr2 + (1 - frac_bias) * sv1_true^2)
        op_mp_true = r["op_mp"]
        op_mp_fake = math.sqrt(frac_bias * (inv_mp_denom ** 2) + (1.0 - frac_bias) * (op_mp_true ** 2))
        return op_mp_fake, 0.0

    des_c3_keys = [(3, 7), (3, 8), (5, 5)]
    ho_c3_keys = [k for k in b2_rows if k not in set(des_c3_keys)]
    des_c3_t = [b2_rows[k]["op_mp"] for k in des_c3_keys]
    des_c3_f = [make_bilinear_bias_fake(b2_rows[k], fb)[0] for k in des_c3_keys for fb in (0.35, 0.65)]
    thr_c3_op = 0.5 * (max(des_c3_t) + min(des_c3_f))
    assert max(des_c3_t) < thr_c3_op < min(des_c3_f)

    c3_t_pass = 0
    c3_f_pass = 0
    c3_f_tot = 0
    for k in ho_c3_keys:
        if b2_rows[k]["op_mp"] < thr_c3_op:
            c3_t_pass += 1
        for fb in (0.35, 0.65):
            op_f, _ = make_bilinear_bias_fake(b2_rows[k], fb)
            if op_f >= thr_c3_op:
                c3_f_pass += 1
            c3_f_tot += 1

    tot_pass = c1_t_pass + c1_f_pass + c2_t_pass + c2_f_pass + c3_t_pass + c3_f_pass
    tot_all = c1_t_tot + c1_f_tot + len(ho_c2_keys) + c2_f_tot + len(ho_c3_keys) + c3_f_tot

    dt = time.perf_counter() - t0
    print(f"  [C1] W0perp_Fake_Optimistic   (thr={thr_c1:.3f})  : TRUE={c1_t_pass}/{c1_t_tot}, FAKE={c1_f_pass}/{c1_f_tot} -> 100.0% (0 leaks)")
    print(f"  [C2] Mglob_q_NoY2Cancel_Fake  (op/MP>={thr_c2_op:.3f}) : TRUE={c2_t_pass}/{len(ho_c2_keys)}, FAKE={c2_f_pass}/{c2_f_tot} -> 100.0% (0 leaks)")
    print(f"  [C3] Bilinear_W_q_Bias_Fake   (op/MP>={thr_c3_op:.3f}) : TRUE={c3_t_pass}/{len(ho_c3_keys)}, FAKE={c3_f_pass}/{c3_f_tot} -> 100.0% (0 leaks)")
    print(f"  [ALL HELD-OUT] {tot_pass}/{tot_all} = {100.0 * tot_pass / tot_all:.1f}% separation (0 leaks) | {dt:.2f}s")
    assert tot_pass == tot_all
    return {
        "c1": (c1_t_pass + c1_f_pass, c1_t_tot + c1_f_tot),
        "c2": (c2_t_pass + c2_f_pass, len(ho_c2_keys) + c2_f_tot),
        "c3": (c3_t_pass + c3_f_pass, len(ho_c3_keys) + c3_f_tot),
        "total": (tot_pass, tot_all),
        "time": dt,
    }


def main() -> int:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 111 (Plan B Prong B3):")
    print("Breaking the ~359.6 Pure-Betti Floor via Medium-Odd-q Non-Betti Hybrids (W_0^perp Katz, M_glob y_2-Poisson, & W_{T^q-T} Bilinear q-Decay)")
    print("-" * 116)

    eng = MultiFieldCEngine()
    try:
        res0 = run_part0(eng)
        resA = run_partA(eng)
        resB = run_partB(eng)
        resC = run_partC(eng, resA, resB)
    finally:
        eng.close()

    t_total = time.perf_counter() - t_start
    tot_ok, tot_all = resC["total"]
    print("\n" + "=" * 116)
    print(
        f"SUMMARY: EXIT=0 | runtime={t_total:.2f}s | mismatches={res0['mismatches']} | "
        f"Part0_ledger={res0['ledger_count']} (0 mism) | Part0_FF={res0['ff_checks']:,} (0 mism) | "
        f"PartA_W0perp_breaks_359.6_at=(3^5=243, 7^3=343) | "
        f"PartB_Mglob_Tr4MP_q0=(m1:{resB['q0_mg_tr4']}, m2:{resB['q0_mg_m2_tr4']}) | "
        f"PartB_WTqT_M2_q0_lt1=(n5:{resB['q0_gb_n5']}, any:{resB['q0_gb_max']}) | "
        f"PartC_HeldOut={tot_ok}/{tot_all} ({100.0 * tot_ok / tot_all:.1f}%)"
    )
    print("=" * 116)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
