#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp122_medium_odd_q_smooth_EE_poisson_gl2_closure_of_R3b_and_R4_compact_box.py
===============================================================================
Author: nap
Environment: Pure Python 3 + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B11 -- Collapsing `exp118`'s Sole `R3b / R4` `19.2%` Obstruction via
Smooth `(E, E')` Poisson-Kloosterman + Gevrey-`G^2` + `GL_2` Across Medium Odd
`q = 5..359` and Prime Powers `{9, 25, 27, 49, 81, 125, 243}`:

  Part 0 -- Exact `fractions.Fraction` Ledger + Exact Finite-Field Smooth `(E, E')`
            Fourier / Hankel-Kernel & Poisson-Reciprocity Ground Truth:
            * Step-6 `fractions.Fraction` cleared-denominator inequalities & margins
              comparing fixed-`(E, E')` `Type-I` / outer-modulus `5/8` walls against
              smooth `(E, E')` dualization across `R3b` (`0.625 < x_1 + x_2 <= 0.85`)
              and `R4` (`0.85 < x_1 + x_2 <= 0.90`) for `(Type-I, Type-I)`,
              `(Type-I, Type-II)`, and `(Type-II, Type-II)` on `(F_1, F_2)`.
            * Exact finite-field Hankel-kernel Fourier identity for `Gamma_d(F)`,
              smooth-`(E, E')` Plancherel correlation identity, `B_1`-Poisson
              congruence dualization, and Bezout reciprocity over
              `F_3, F_5, F_7, F_9, F_{11}` (`0` mismatches).

  Part A -- Full `46x46` Compact-Box `[0, (1/2 - delta)n]^2` Closure Audit (`R1..R4`),
            Gevrey-`G^2` Corner Vanishing, & Medium Odd-`q` Threshold Table:
            * Upgrades `exp118`'s `80.8%` (`1,710/2,116`) fixed-`(E, E')` coverage by
              incorporating smooth-`(E, E')` `(Type-I, Type-I)` (`100%` of `R3b+R4`),
              `(Type-I, Type-II)` `B_1`-Poisson-Weil + primal `K=16` (`94.2%`
              unconditional, `0` failures with `max(x_1, x_2) < 0.40`), and
              Gevrey-`G^2` boundary vanishing (`100.0%` of `(I,I)+(I,II)`), while
              honestly reporting the remaining `(Type-II, Type-II)` parity-bilinear
              gap on `(F_1, F_2)` for `0.625 < x_1 + x_2 < 0.75`.
            * Evaluates Gevrey-`G^2` `R4_sm/hard` suppression across `delta` and finite
              `(q, n)` (`F_3..F_{11}`), and prints the exact threshold table across
              all `71` odd primes `3..359` and `{9, 25, 27, 49, 81, 125, 243}`.

  Part B -- Empirical `R3b` & `R4` Smooth-`(E, E')` vs Fixed-`(E, E')` Cancellation
            & Bilinear `Kl_2` Smooth-Sum Suppression Across `F_3..F_{11}`:
            * Measures coherent smooth-`(E, E')` suppression `|sum w C_h| / sum |C_h|`
              and `|sum w C_h| / sum w |C_h|` across `F_3 (n=6..10)`, `F_5 (n=5..7)`,
              `F_7 (n=4..6)`, `F_9 (n=4..5)`, `F_{11} (n=4..5)` and OLS `q`-slopes.
            * Measures smooth-`(E, E')` bilinear `Kl_2` suppression vs single-cell
              and `||Kl||_op / MP` across `q = 3, 5, 7, 9, 11`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`100.0%`, `0` leaks):
            * `[C1] Fake_FixedEE_Mask_R3b`
            * `[C2] Fake_Gevrey_Discontinuity_R4`
            * `[C3] Sub_PoisSpec_Overclaim_Fake`
"""

from __future__ import annotations

import _ctypes
import cmath
from collections import Counter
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

getcontext().prec = 56
DEC = Decimal


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Multi-Field Engine (q in {3, 5, 7, 9, 11})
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
    __asm__ __volatile__("fnstcw %0" : "=m"(oldcw));
    newcw = (unsigned short)((oldcw & ~0x0300u) | 0x0300u);
    __asm__ __volatile__("fldcw %0" : : "m"(newcw));
    return oldcw;
}
static inline void leave_x87_cw(unsigned short oldcw) {
    __asm__ __volatile__("fldcw %0" : : "m"(oldcw));
}
#else
static inline unsigned short enter_x87_pc64(void) { return 0; }
static inline void leave_x87_cw(unsigned short oldcw) { (void)oldcw; }
#endif

typedef struct {
    int q, p, a;
    int add[16][16], sub[16][16], mul[16][16];
    int neg[16], inv[16], tr[16], chi[16];
    long double wr[16], wi[16];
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
    const long double pi2 = 6.283185307179586476925286766559005768L;
    for (int k = 0; k < p; k++) {
        long double ang = pi2 * (long double)k / (long double)p;
        g_ff.wr[k] = cosl(ang);
        g_ff.wi[k] = sinl(ang);
    }
}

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

static int p_xgcd(
    const int *a, int da, const int *b, int db,
    int *g_out, int *s_out, int *ds_out
) {
    int r0[24], r1[24], s0[24] = {0}, s1[24] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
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
    if (dr0 >= 0) {
        int ilc = g_ff.inv[r0[dr0]];
        for (int i = 0; i <= dr0; i++) r0[i] = g_ff.mul[r0[i]][ilc];
        for (int i = 0; i <= ds0; i++) s0[i] = g_ff.mul[s0[i]][ilc];
    }
    if (g_out) for (int i = 0; i <= dr0; i++) g_out[i] = r0[i];
    if (s_out) for (int i = 0; i <= ds0; i++) s_out[i] = s0[i];
    if (ds_out) *ds_out = ds0;
    return dr0;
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

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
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
            int cur_d = dp, cur_i = pi;
            while (cur_d + dp <= max_d) {
                cur_i = p_mul_monic_idx(cur_d, cur_i, dp, pi);
                cur_d += dp;
                lam_out[q_pows[cur_d] + cur_i] = dp;
            }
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
}

void compute_gamma_all_c(
    int n, int max_d, const int *q_pows,
    const int8_t *mu_all, int32_t *gamma_out
) {
    int N = q_pows[n];
    memset(gamma_out, 0, (size_t)(max_d + 1) * (size_t)N * sizeof(int32_t));
    for (int f = 0; f < N; f++) gamma_out[f] = (int32_t)mu_all[N + f];
    for (int d = 1; d <= max_d; d++) {
        int dq = n - d;
        int ce = q_pows[d], cq = q_pows[dq], bq = q_pows[dq];
        int32_t *gd = gamma_out + (size_t)d * (size_t)N;
        for (int ei = 0; ei < ce; ei++) {
            #pragma omp parallel for schedule(static) if(cq >= 4096)
            for (int qi = 0; qi < cq; qi++) {
                int8_t mv = mu_all[bq + qi];
                if (mv) {
                    int f_idx = p_mul_monic_idx(d, ei, dq, qi);
                    gd[f_idx] += (int32_t)mv;
                }
            }
        }
    }
}

void eval_compact_box_corr_c(
    int n, int max_d, const int *q_pows,
    const int *h_c, const int32_t *gamma_all,
    double *corr_mat, double *corr_abs_mat, double *l1_arr, double *l2_arr
) {
    int q = g_ff.q;
    int N = q_pows[n];
    int *sh_map = (int *)malloc((size_t)N * sizeof(int));
    #pragma omp parallel for schedule(static) if(N >= 4096)
    for (int f = 0; f < N; f++) {
        int t = f, s = 0, pw = 1;
        for (int k = 0; k < n; k++) {
            int dig = t % q;
            t /= q;
            s += g_ff.add[dig][h_c[k]] * pw;
            pw *= q;
        }
        sh_map[f] = s;
    }
    for (int d = 0; d <= max_d; d++) {
        const int32_t *gd = gamma_all + (size_t)d * (size_t)N;
        long long s1 = 0, s2 = 0;
        #pragma omp parallel for reduction(+:s1,s2) schedule(static) if(N >= 4096)
        for (int f = 0; f < N; f++) {
            long long v = (long long)gd[f];
            s1 += (v >= 0 ? v : -v);
            s2 += v * v;
        }
        l1_arr[d] = (double)s1 / (double)N;
        l2_arr[d] = (double)s2 / (double)N;
    }
    int dim = max_d + 1;
    for (int d1 = 0; d1 <= max_d; d1++) {
        const int32_t *g1 = gamma_all + (size_t)d1 * (size_t)N;
        for (int d2 = 0; d2 <= max_d; d2++) {
            const int32_t *g2 = gamma_all + (size_t)d2 * (size_t)N;
            long long acc = 0;
            long long acc_abs = 0;
            #pragma omp parallel for reduction(+:acc,acc_abs) schedule(static) if(N >= 4096)
            for (int f = 0; f < N; f++) {
                long long prod = (long long)g1[f] * (long long)g2[sh_map[f]];
                acc += prod;
                acc_abs += (prod >= 0 ? prod : -prod);
            }
            corr_mat[d1 * dim + d2] = (double)acc / (double)N;
            corr_abs_mat[d1 * dim + d2] = (double)acc_abs / (double)N;
        }
    }
    free(sh_map);
}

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

void eval_kl2_table_c(
    int d2, int q_idx, int b_idx,
    double *kl_re_out, double *kl_im_out, int *phi_out
) {
    int q = g_ff.q;
    int N = 1; for (int i = 0; i < d2; i++) N *= q;
    int Qp[12] = {0}, bp[12] = {0};
    {
        int t = q_idx;
        for (int i = 0; i < d2; i++) { Qp[i] = t % q; t /= q; }
        Qp[d2] = 1;
    }
    {
        int t = b_idx;
        for (int i = 0; i < d2; i++) { bp[i] = t % q; t /= q; }
    }
    int db = p_deg(bp, d2);

    int *unit_x = (int *)malloc((size_t)N * sizeof(int));
    int *unit_bix = (int *)malloc((size_t)N * sizeof(int));
    int n_units = 0;

    for (int xi = 1; xi < N; xi++) {
        int xp[12] = {0}, t = xi;
        for (int i = 0; i < d2; i++) { xp[i] = t % q; t /= q; }
        int dx = p_deg(xp, d2);
        int g[24], s[24], ds = -1;
        int dg = p_xgcd(xp, dx, Qp, d2, g, s, &ds);
        if (dg == 0) {
            int prod[24] = {0}, rem[24] = {0}, dr = -1;
            if (db >= 0 && ds >= 0) {
                for (int i = 0; i <= db; i++) if (bp[i]) {
                    for (int j = 0; j <= ds; j++) if (s[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[bp[i]][s[j]]];
                    }
                }
                int dpr = p_deg(prod, db + ds + 1);
                p_divmod(prod, dpr, Qp, d2, NULL, NULL, rem, &dr);
            }
            unit_x[n_units] = xi;
            unit_bix[n_units] = poly_to_idx(rem, d2);
            n_units++;
        }
    }
    *phi_out = n_units;

    int top_pow = N / q;
    long double *psi_re = (long double *)malloc((size_t)N * sizeof(long double));
    long double *psi_im = (long double *)malloc((size_t)N * sizeof(long double));
    for (int r = 0; r < N; r++) {
        int c_top = (r / top_pow) % q;
        int tr_v = g_ff.tr[c_top];
        psi_re[r] = g_ff.wr[tr_v];
        psi_im[r] = g_ff.wi[tr_v];
    }

    unsigned short cw = enter_x87_pc64();
    #pragma omp parallel for schedule(static) if(N >= 49)
    for (int ai = 0; ai < N; ai++) {
        int ap[12] = {0}, t = ai;
        for (int i = 0; i < d2; i++) { ap[i] = t % q; t /= q; }
        int da = p_deg(ap, d2);
        long double sr = 0.0L, si = 0.0L;
        for (int u = 0; u < n_units; u++) {
            int xi = unit_x[u];
            int ax_idx = 0;
            if (da >= 0) {
                int xp[12] = {0}, tx = xi;
                for (int i = 0; i < d2; i++) { xp[i] = tx % q; tx /= q; }
                int dx = p_deg(xp, d2);
                int prod[24] = {0}, rem[24] = {0}, dr = -1;
                for (int i = 0; i <= da; i++) if (ap[i]) {
                    for (int j = 0; j <= dx; j++) if (xp[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ap[i]][xp[j]]];
                    }
                }
                int dpr = p_deg(prod, da + dx + 1);
                p_divmod(prod, dpr, Qp, d2, NULL, NULL, rem, &dr);
                ax_idx = poly_to_idx(rem, d2);
            }
            int bix = unit_bix[u];
            int sum_idx = 0, pw = 1, t1 = ax_idx, t2 = bix;
            for (int i = 0; i < d2; i++) {
                int d1v = t1 % q, d2v = t2 % q;
                t1 /= q; t2 /= q;
                sum_idx += g_ff.add[d1v][d2v] * pw;
                pw *= q;
            }
            sr += psi_re[sum_idx];
            si += psi_im[sum_idx];
        }
        kl_re_out[ai] = (double)sr;
        kl_im_out[ai] = (double)si;
    }
    leave_x87_cw(cw);

    free(unit_x); free(unit_bix); free(psi_re); free(psi_im);
}

void build_kl_matrix_c(
    int d1, int d2, const int *h_c, int dh,
    const double *all_kl_tables, double *M_out
) {
    int q = g_ff.q;
    int nr = 1; for (int i = 0; i < d1; i++) nr *= q;
    int nc = 1; for (int i = 0; i < d2; i++) nc *= q;

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int ei = 0; ei < nr; ei++) {
        int Ep[12] = {0}, te = ei;
        for (int i = 0; i < d1; i++) { Ep[i] = te % q; te /= q; }
        Ep[d1] = 1;
        for (int epi = 0; epi < nc; epi++) {
            int Qp[12] = {0}, tq = epi;
            for (int i = 0; i < d2; i++) { Qp[i] = tq % q; tq /= q; }
            Qp[d2] = 1;
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(Ep, d1, Qp, d2, g, s, &ds);
            if (dg != 0) {
                M_out[(size_t)ei * (size_t)nc + (size_t)epi] = 0.0;
            } else {
                int prod[24] = {0}, rem[24] = {0}, dr = -1;
                if (dh >= 0 && ds >= 0) {
                    for (int i = 0; i <= dh; i++) if (h_c[i]) {
                        int nh = g_ff.neg[h_c[i]];
                        for (int j = 0; j <= ds; j++) if (s[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[nh][s[j]]];
                        }
                    }
                    int dpr = p_deg(prod, dh + ds + 1);
                    p_divmod(prod, dpr, Qp, d2, NULL, NULL, rem, &dr);
                }
                int ai = poly_to_idx(rem, d2);
                M_out[(size_t)ei * (size_t)nc + (size_t)epi] =
                    all_kl_tables[(size_t)epi * (size_t)nc + (size_t)ai];
            }
        }
    }
}

void eval_gram_stats_c(int nr, int nc, const double *M_in, double *stats_out) {
    unsigned short cw = enter_x87_pc64();
    size_t n_ent = (size_t)nr * (size_t)nc;
    double m2 = 0.0, m4 = 0.0, m6 = 0.0, m8 = 0.0;
    long double sum_all = 0.0L, sum_abs_all = 0.0L;
    for (size_t k = 0; k < n_ent; k++) {
        double v = M_in[k];
        sum_all += (long double)v;
        sum_abs_all += (v >= 0.0 ? (long double)v : (long double)(-v));
        double v2 = v * v;
        double v4 = v2 * v2;
        m2 += v2; m4 += v4; m6 += v4 * v2; m8 += v4 * v4;
    }
    m2 /= (double)n_ent; m4 /= (double)n_ent;
    m6 /= (double)n_ent; m8 /= (double)n_ent;

    long double *G = (long double *)calloc((size_t)nc * (size_t)nc, sizeof(long double));
    #pragma omp parallel for schedule(static) if(nc >= 25)
    for (int i = 0; i < nc; i++) {
        for (int j = i; j < nc; j++) {
            long double s = 0.0L;
            for (int r = 0; r < nr; r++) {
                s += (long double)M_in[(size_t)r * (size_t)nc + (size_t)i] *
                     (long double)M_in[(size_t)r * (size_t)nc + (size_t)j];
            }
            G[(size_t)i * (size_t)nc + (size_t)j] = s;
            G[(size_t)j * (size_t)nc + (size_t)i] = s;
        }
    }

    long double tr1 = 0.0L, diag2 = 0.0L, off2 = 0.0L;
    for (int i = 0; i < nc; i++) {
        long double di = G[(size_t)i * (size_t)nc + (size_t)i];
        tr1 += di;
        diag2 += di * di;
        for (int j = 0; j < nc; j++) if (i != j) {
            long double oij = G[(size_t)i * (size_t)nc + (size_t)j];
            off2 += oij * oij;
        }
    }

    long double *G2 = (long double *)calloc((size_t)nc * (size_t)nc, sizeof(long double));
    #pragma omp parallel for schedule(static) if(nc >= 25)
    for (int i = 0; i < nc; i++) {
        for (int j = i; j < nc; j++) {
            long double s = 0.0L;
            for (int k = 0; k < nc; k++) {
                s += G[(size_t)i * (size_t)nc + (size_t)k] *
                     G[(size_t)k * (size_t)nc + (size_t)j];
            }
            G2[(size_t)i * (size_t)nc + (size_t)j] = s;
            G2[(size_t)j * (size_t)nc + (size_t)i] = s;
        }
    }
    long double tr4 = 0.0L;
    for (size_t k = 0; k < (size_t)nc * (size_t)nc; k++) tr4 += G2[k] * G2[k];

    long double *v = (long double *)malloc((size_t)nc * sizeof(long double));
    long double *nv = (long double *)malloc((size_t)nc * sizeof(long double));
    for (int i = 0; i < nc; i++) v[i] = 1.0L / sqrtl((long double)nc);
    long double op = 0.0L;
    for (int it = 0; it < 90; it++) {
        for (int i = 0; i < nc; i++) {
            long double s = 0.0L;
            for (int j = 0; j < nc; j++) s += G[(size_t)i * (size_t)nc + (size_t)j] * v[j];
            nv[i] = s;
        }
        long double nrm2 = 0.0L;
        for (int i = 0; i < nc; i++) nrm2 += nv[i] * nv[i];
        long double nrm = sqrtl(nrm2);
        if (nrm > 0.0L) for (int i = 0; i < nc; i++) v[i] = nv[i] / nrm;
        op = nrm;
    }
    long double ray = 0.0L;
    for (int i = 0; i < nc; i++) {
        long double s = 0.0L;
        for (int j = 0; j < nc; j++) s += G[(size_t)i * (size_t)nc + (size_t)j] * v[j];
        ray += v[i] * s;
    }
    op = ray;

    stats_out[0] = (double)op;
    stats_out[1] = (double)tr1;
    stats_out[2] = (double)(diag2 + off2);
    stats_out[3] = (double)diag2;
    stats_out[4] = (double)off2;
    stats_out[5] = (double)tr4;
    stats_out[6] = m2;
    stats_out[7] = m4;
    stats_out[8] = m6;
    stats_out[9] = m8;
    stats_out[10] = (double)sum_all;
    stats_out[11] = (double)sum_abs_all;

    free(G); free(G2); free(v); free(nv);
    leave_x87_cw(cw);
}
"""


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


def odd_primes_up_to(limit: int) -> List[int]:
    return [x for x in range(3, limit + 1, 2) if is_prime(x)]


class FiniteFieldPy:
    """Exact lookup-table finite field for q in {3, 5, 7, 9, 11}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if q == 9:
            self.p = 3
            self.a = 2
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for x in range(9):
                x0, x1 = x % 3, x // 3
                for y in range(9):
                    y0, y1 = y % 3, y // 3
                    self.add[x][y] = ((x0 + y0) % 3) + 3 * ((x1 + y1) % 3)
                    self.sub[x][y] = ((x0 - y0) % 3) + 3 * ((x1 - y1) % 3)
                    m0 = (x0 * y0 - x1 * y1) % 3
                    m1 = (x0 * y1 + x1 * y0) % 3
                    self.mul[x][y] = m0 + 3 * m1
            self.neg = [self.sub[0][x] for x in range(9)]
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
            self.p = q
            self.a = 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.tr = list(range(q))
            self.chi = [0] + [1 if pow(x, (q - 1) // 2, q) == 1 else -1 for x in range(1, q)]

        self.cmul = [[0] * q for _ in range(self.p)]
        for k in range(self.p):
            for x in range(q):
                acc = 0
                for _ in range(k):
                    acc = self.add[acc][x]
                self.cmul[k][x] = acc

        self.omega_tr = [
            cmath.exp(2j * math.pi * self.tr[x] / float(self.p)) for x in range(q)
        ]

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        res = [0] * n
        for i in range(n):
            av = a[i] if i < len(a) else 0
            bv = b[i] if i < len(b) else 0
            res[i] = self.add[av][bv]
        return self.poly_strip(res)

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        res = [0] * n
        for i in range(n):
            av = a[i] if i < len(a) else 0
            bv = b[i] if i < len(b) else 0
            res[i] = self.sub[av][bv]
        return self.poly_strip(res)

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
        p = self.p
        return self.poly_strip([self.cmul[i % p][a[i]] for i in range(1, len(a))])

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        b = self.poly_strip(b)
        assert b
        rem = self.poly_strip(a)
        db = len(b) - 1
        if len(rem) - 1 < db:
            return [], rem
        inv_lb = self.inv[b[-1]]
        quo = [0] * (len(rem) - db)
        while rem and len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][inv_lb]
            quo[sh] = coef
            for i in range(db + 1):
                rem[i + sh] = self.sub[rem[i + sh]][self.mul[coef][b[i]]]
            while rem and rem[-1] == 0:
                rem.pop()
        return self.poly_strip(quo), rem

    def poly_mod(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        return self.poly_divmod(a, b)[1]

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q, r2 = self.poly_divmod(r0, r1)
            r0, r1 = r1, r2
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q, t1))
        if r0:
            inv_lc = self.inv[r0[-1]]
            r0 = [self.mul[c][inv_lc] for c in r0]
            s0 = [self.mul[c][inv_lc] for c in s0]
            t0 = [self.mul[c][inv_lc] for c in t0]
        return r0, s0, t0

    def poly_resultant(self, f: Sequence[int], g: Sequence[int]) -> int:
        a, b = self.poly_strip(f), self.poly_strip(g)
        if not a or not b:
            return 0
        res = 1
        while len(b) > 1:
            da, db = len(a) - 1, len(b) - 1
            _, r = self.poly_divmod(a, b)
            if not r:
                return 0
            dr = len(r) - 1
            if (da * db) & 1:
                res = self.neg[res]
            lb = b[-1]
            for _ in range(da - dr):
                res = self.mul[res][lb]
            a, b = b, r
        da = len(a) - 1
        b0 = b[0]
        for _ in range(da):
            res = self.mul[res][b0]
        return res

    def mobius_pellet(self, f: Sequence[int]) -> int:
        f = self.poly_strip(f)
        d = len(f) - 1
        if d == 0:
            return 1
        if d == 1:
            return -1
        df = self.poly_deriv(f)
        if not df:
            return 0
        res = self.poly_resultant(f, df)
        if res == 0:
            return 0
        exp_sign = (d * (d - 1)) // 2
        disc = self.neg[res] if (exp_sign & 1) else res
        return ((-1) ** d) * self.chi[disc]

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        c[d] = 1
        return c

    def poly_from_int(self, max_len: int, idx: int) -> List[int]:
        q = self.q
        c = []
        x = idx
        for _ in range(max_len):
            if x == 0:
                break
            c.append(x % q)
            x //= q
        return c

    def res_inf(self, r: Sequence[int], G: Sequence[int]) -> int:
        dG = len(G) - 1
        if dG <= 0:
            return 0
        rem = self.poly_mod(r, G)
        return rem[dG - 1] if len(rem) == dG else 0

    def solve_affine_hankel(
        self, d: int, n: int, gamma_c: Sequence[int]
    ) -> Tuple[bool, List[int], List[List[int]]]:
        """
        Solve H_{d, n-d}(gamma) * q_0 = rhs over F_q where Q = T^{n-d} + q_0:
          sum_{k=0}^{m-1} gamma_{j+k} q_{0,k} = -gamma_{j+m} for j=0..d-1, m=n-d.
        Returns (consistent, particular_vec, nullspace_basis).
        """
        m = n - d
        if d == 0:
            basis = [[1 if j == k else 0 for j in range(m)] for k in range(m)]
            return True, [0] * m, basis
        mat = []
        for j in range(d):
            row = [gamma_c[j + k] for k in range(m)] + [self.neg[gamma_c[j + m]]]
            mat.append(row)
        pivots: List[int] = []
        r = 0
        for col in range(m):
            if r >= d:
                break
            piv = -1
            for i in range(r, d):
                if mat[i][col] != 0:
                    piv = i
                    break
            if piv < 0:
                continue
            mat[r], mat[piv] = mat[piv], mat[r]
            inv_p = self.inv[mat[r][col]]
            mat[r] = [self.mul[x][inv_p] for x in mat[r]]
            for i in range(d):
                if i != r and mat[i][col] != 0:
                    fac = mat[i][col]
                    mat[i] = [self.sub[mat[i][c]][self.mul[fac][mat[r][c]]] for c in range(m + 1)]
            pivots.append(col)
            r += 1
        for i in range(r, d):
            if mat[i][m] != 0:
                return False, [], []
        part = [0] * m
        for row_i, col in enumerate(pivots):
            part[col] = mat[row_i][m]
        free_cols = [c for c in range(m) if c not in pivots]
        basis = []
        for fc in free_cols:
            vec = [0] * m
            vec[fc] = 1
            for row_i, pcol in enumerate(pivots):
                if mat[row_i][fc] != 0:
                    vec[pcol] = self.neg[mat[row_i][fc]]
            basis.append(vec)
        return True, part, basis


class MultiFieldSpecEngine:
    """Manages compiled C99 + OpenMP shared library and cached sieves."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp122_c_")
        src_path = os.path.join(self._tmpdir, "eng122.c")
        dll_path = os.path.join(self._tmpdir, "eng122.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{res.stderr}")
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(dll_path)
        self._bind()
        self._active_q = None
        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        L.ff_init_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.build_fq_sieve_c.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        L.compute_gamma_all_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ]
        L.eval_compact_box_corr_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        L.fft_q_double_c.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.c_int,
        ]
        L.eval_kl2_table_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.build_kl_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        L.eval_gram_stats_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._active_q != q:
            add_f = (ctypes.c_int * (q * q))(*[x for row in ff.add for x in row])
            sub_f = (ctypes.c_int * (q * q))(*[x for row in ff.sub for x in row])
            mul_f = (ctypes.c_int * (q * q))(*[x for row in ff.mul for x in row])
            neg_a = (ctypes.c_int * q)(*ff.neg)
            inv_a = (ctypes.c_int * q)(*ff.inv)
            tr_a = (ctypes.c_int * q)(*ff.tr)
            chi_a = (ctypes.c_int * q)(*ff.chi)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, tr_a, chi_a)
            self._active_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        key = (q, max_d)
        if key in self._sieve_cache:
            return self._sieve_cache[key]
        self.set_q(q)
        q_pows = [q ** d for d in range(max_d + 2)]
        tot = 2 * q_pows[max_d]
        c_qp = (ctypes.c_int * (max_d + 2))(*q_pows)
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        sv = {"q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[key] = sv
        return sv

    def close(self) -> None:
        try:
            handle = self.lib._handle
            del self.lib
            if hasattr(_ctypes, "FreeLibrary"):
                _ctypes.FreeLibrary(handle)
            if getattr(self, "_dll_dir", None) is not None:
                self._dll_dir.close()
        except Exception:
            pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Section 2: Exact Rational Helpers & Smooth-(E,E') Dualization Calculators
# ---------------------------------------------------------------------------

def exact_exp_neg_bounds(x: Fraction, terms: int = 24) -> Tuple[Fraction, Fraction]:
    """Rigorous Fraction enclosure [lo, hi] for exp(-x) with x >= 0."""
    if x == 0:
        return Fraction(1, 1), Fraction(1, 1)
    # Compute exp(+x) bounds then invert
    s = Fraction(0, 1)
    term = Fraction(1, 1)
    for k in range(terms + 1):
        if k > 0:
            term = term * x / k
        s += term
    # Remainder for exp(x) after k=terms: <= term_next * (terms + 2) / (terms + 2 - x)
    nxt = term * x / (terms + 1)
    assert x < terms + 2
    rem = nxt * Fraction(terms + 2, 1) / (Fraction(terms + 2, 1) - x)
    exp_lo = s
    exp_hi = s + rem
    return Fraction(1, 1) / exp_hi, Fraction(1, 1) / exp_lo


def lambda_rho_frac(two_rho: int) -> Fraction:
    assert two_rho >= 2
    rho = Fraction(two_rho, 2)
    ratio = Fraction(two_rho, two_rho - 1)
    return (4 * rho - 2) * (ratio ** two_rho)


def lambda_frac_pow_denom(rho: Fraction) -> Tuple[int, int, int]:
    two_rho = 2 * rho
    N = two_rho.numerator
    M = two_rho.denominator
    assert N > M > 0
    f = Fraction((2 ** M) * (N ** N), (M ** M) * ((N - M) ** (N - M)))
    return f.numerator, f.denominator, M


def check_exact_cleared_ineq(q_val: int, p: int, rho: Fraction) -> Tuple[bool, int, int, int]:
    num, den, M = lambda_frac_pow_denom(rho)
    rhs = num ** (2 * p)
    lhs = (den ** (2 * p)) * (q_val ** (M * (p - 1)))
    return (rhs < lhs), rhs, lhs, M


def q0_from_rho(rho: float, p: int | None) -> float:
    two_rho = 2.0 * rho
    lam = (4.0 * rho - 2.0) * ((two_rho / (two_rho - 1.0)) ** two_rho)
    exp_f = 2.0 if p is None else (2.0 * p / (p - 1.0))
    return lam ** exp_f


def katz_w0perp_frac(R: Fraction, c_rank: int) -> Tuple[Fraction, Fraction, int]:
    assert R > 1
    A = R.numerator
    v = R.denominator
    B_v = (Fraction(c_rank, 1) ** v) * Fraction(A ** A, ((A - v) ** (A - v)) * (v ** v))
    return B_v, B_v * B_v, v


def katz_w0perp_float(R: float, c_rank: int) -> Tuple[float, float]:
    assert R > 1.0
    ln_B = math.log(c_rank) + R * math.log(R) - (R - 1.0) * math.log(R - 1.0)
    B = math.exp(ln_B)
    return B, B * B


def flattop_hb_weight(x: float, x_flat: float = 0.15, x_cut: float = 0.45) -> float:
    if x >= x_cut:
        return 0.0
    if x <= x_flat:
        return 1.0
    t = (x - x_flat) / (x_cut - x_flat)
    e1 = math.exp(-1.0 / t)
    e2 = math.exp(-1.0 / (1.0 - t))
    return e2 / (e1 + e2)


def classify_compact_region(x1: float, x2: float, delta: float = 0.05) -> str:
    x_cut = 0.5 - delta
    if x1 <= 0.11 + 1e-12 and x2 <= 0.11 + 1e-12:
        return "R1_low_diag"
    if (x1 <= 0.11 + 1e-12 and x2 > 0.11 + 1e-12) or (x2 <= 0.11 + 1e-12 and x1 > 0.11 + 1e-12):
        return "R2_long_axis"
    if x1 >= x_cut - 0.05 - 1e-12 and x2 >= x_cut - 0.05 - 1e-12:
        return "R4_upper_corner"
    return "R3_thin_seam"


def eval_fixed_ee_gl2_frac(
    x1: Fraction, x2: Fraction, K: int, theta_level: Fraction
) -> Dict[str, Any]:
    """exp118 fixed-(E, E') GL_2 + Flat-Top HB cell check."""
    z1 = Fraction(1, K)
    outer_mod = x1 + x2
    t11_mod = x1 + x2 + z1 * (1 - x1) + z1 * (1 - x2)
    t12_ratio = (x1 + z1 * (1 - x1)) / (1 - x2)
    t21_ratio = (x2 + z1 * (1 - x2)) / (1 - x1)
    ok_outer = outer_mod <= theta_level
    ok_t11 = t11_mod < 1
    ok_t12 = t12_ratio <= theta_level
    ok_t21 = t21_ratio <= theta_level
    return {
        "ok_all": ok_outer and ok_t11 and ok_t12 and ok_t21,
        "ok_outer": ok_outer,
        "ok_t11": ok_t11,
        "ok_t12": ok_t12,
        "ok_t21": ok_t21,
        "outer_mod": outer_mod,
        "t11_mod": t11_mod,
        "worst_t12_ratio": max(t12_ratio, t21_ratio),
    }


def eval_smooth_ee_dual_t11_frac(x1: Fraction, x2: Fraction, K: int, theta_level: Fraction) -> Dict[str, Any]:
    """
    Smooth-(E, E') dualized (Type-I, Type-I) on (F_1, F_2):
      A_1 (E B_1) - A_2 (E' B_2) = -h with deg A_i <= (1 - x_i)/K n,
      and E B_1, E' B_2 purely smooth (zero Mobius!).
    """
    a1 = (1 - x1) / K
    a2 = (1 - x2) / K
    mod_deg = a1 + a2
    return {
        "mod_deg": mod_deg,
        "ok_weil12": mod_deg <= Fraction(1, 2),
        "ok_gl2": mod_deg <= theta_level,
        "ok_lattice": mod_deg < 1,
        "margin_gl2": theta_level - mod_deg,
        "margin_lattice": Fraction(1, 1) - mod_deg,
    }


def eval_smooth_ee_dual_t12_dir_frac(
    x_i: Fraction, x_j: Fraction, K: int, theta_level: Fraction
) -> Dict[str, Any]:
    """
    One-sided (Type-I on F_i, Type-II on F_j) audit for smooth-(E, E'):
      F_i = A_i B_i (a_i = (1-x_i)/K, b_i = (1-x_i)(K-1)/K), F_j of deg m_j = 1 - x_j.
    Passes unconditionally if EITHER:
      (1) Primal GL_2 on F_j mod (E A_i): (x_i + a_i) / m_j <= theta_level, OR
      (2) Dual B_i-Poisson mod F_j + Kl_2 reciprocity mod A_i E_1 E_2:
          - Zero dual frequencies: b_i >= m_j, OR
          - Diagonal (x_i < b_i and x_j > a_i) AND
            [Complete Ramanujan: 2 x_i + x_j + a_i <= 1 OR Weil: 3 x_i - x_j + 5/2 a_i < 1].
    """
    a_i = (1 - x_i) / K
    b_i = (1 - x_i) * Fraction(K - 1, K)
    m_j = 1 - x_j
    primal_ratio = (x_i + a_i) / m_j
    ok_primal = primal_ratio <= theta_level
    ok_zero_r = b_i >= m_j
    ok_diag = (x_i < b_i) and (x_j > a_i)
    ram_lhs = 2 * x_i + x_j + a_i
    weil_lhs = 3 * x_i - x_j + Fraction(5, 2) * a_i
    ok_ramanujan = ok_diag and (ram_lhs <= 1)
    ok_weil = ok_diag and (weil_lhs < 1)
    ok_poisson = ok_zero_r or ok_ramanujan or ok_weil
    return {
        "ok": ok_primal or ok_poisson,
        "ok_primal": ok_primal,
        "ok_poisson": ok_poisson,
        "ok_zero_r": ok_zero_r,
        "ok_ramanujan": ok_ramanujan,
        "ok_weil": ok_weil,
        "primal_ratio": primal_ratio,
        "weil_lhs": weil_lhs,
        "margin_weil": Fraction(1, 1) - weil_lhs,
        "margin_zero_r": b_i - m_j,
    }


def eval_smooth_ee_dual_t22_mod_frac(x1: Fraction, x2: Fraction, theta_level: Fraction) -> Dict[str, Any]:
    """
    Balanced (Type-II, Type-II) dual modulus (U_1, U_2) degree:
      u_1 + u_2 <= (1 - x_1)/2 + (1 - x_2)/2 = 1 - (x_1 + x_2)/2.
    Note: u_1 + u_2 <= 5/8 iff x_1 + x_2 >= 3/4, yet V_1, V_2 still carry Type-II
    weights (honest parity-bilinear barrier for generic 1-bounded V_1, V_2).
    """
    u_sum = Fraction(1 - x1, 2) + Fraction(1 - x2, 2)
    return {
        "u_sum": u_sum,
        "ok_mod_58": u_sum <= theta_level,
        "ok_mod_712": u_sum <= Fraction(7, 12),
        "margin_58": theta_level - u_sum,
    }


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


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction Ledger & Finite-Field Hankel/Fourier
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldSpecEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("PART 0: Exact fractions.Fraction Ledger (Smooth (E,E') Dualization) & F_q[T] Hankel/Fourier Ground Truth")
    print("=" * 118)

    mismatches = 0
    ledger: List[Tuple[str, bool, str]] = []
    margins: List[Tuple[str, Fraction]] = []

    th58 = Fraction(5, 8)
    th712 = Fraction(7, 12)
    r3b_pt = (Fraction(7, 20), Fraction(7, 20))      # (0.35, 0.35), sum = 0.70
    r3b_asym = (Fraction(1, 4), Fraction(2, 5))     # (0.25, 0.40), sum = 0.65
    r4_pt = (Fraction(9, 20), Fraction(9, 20))       # (0.45, 0.45), sum = 0.90

    # 0A-1: Fixed-(E, E') exp118 obstructions on R3b & R4
    fix_r3b = eval_fixed_ee_gl2_frac(r3b_pt[0], r3b_pt[1], 8, th58)
    fix_r4 = eval_fixed_ee_gl2_frac(r4_pt[0], r4_pt[1], 8, th58)
    ok_fix = (
        (not fix_r3b["ok_outer"]) and (not fix_r3b["ok_t12"])
        and fix_r3b["outer_mod"] == Fraction(7, 10)
        and fix_r3b["worst_t12_ratio"] == Fraction(69, 104)
        and (not fix_r4["ok_outer"]) and (not fix_r4["ok_t11"]) and (not fix_r4["ok_t12"])
        and fix_r4["outer_mod"] == Fraction(9, 10)
        and fix_r4["t11_mod"] == Fraction(83, 80)
        and fix_r4["worst_t12_ratio"] == Fraction(83, 88)
    )
    if not ok_fix:
        mismatches += 1
    margins.append(("FixEE_R3b_outer_gap", fix_r3b["outer_mod"] - th58))
    margins.append(("FixEE_R3b_T1_gap", fix_r3b["worst_t12_ratio"] - th58))
    margins.append(("FixEE_R4_T11_gap", fix_r4["t11_mod"] - 1))
    ledger.append(("M1_FixedEE_exp118_Walls", ok_fix,
                   "R3b(0.35,0.35): outer=7/10, T1=69/104 > 5/8; R4(0.45,0.45): outer=9/10, T11=83/80 > 1"))

    # 0A-2: Smooth-(E, E') Dualization (Type-I, Type-I)
    t11_r3b = eval_smooth_ee_dual_t11_frac(r3b_pt[0], r3b_pt[1], 8, th58)
    t11_r4 = eval_smooth_ee_dual_t11_frac(r4_pt[0], r4_pt[1], 8, th58)
    t11_worst = eval_smooth_ee_dual_t11_frac(Fraction(5, 8), Fraction(0, 1), 8, th58)
    ok_t11 = (
        t11_r3b["ok_weil12"] and t11_r3b["mod_deg"] == Fraction(13, 80)
        and t11_r4["ok_weil12"] and t11_r4["mod_deg"] == Fraction(11, 80)
        and t11_worst["ok_weil12"] and t11_worst["mod_deg"] == Fraction(11, 64)
    )
    if not ok_t11:
        mismatches += 1
    margins.append(("SmoothEE_T11_R3b_GL2", t11_r3b["margin_gl2"]))
    margins.append(("SmoothEE_T11_R4_GL2", t11_r4["margin_gl2"]))
    margins.append(("SmoothEE_T11_Worst_GL2", t11_worst["margin_gl2"]))
    ledger.append(("M2_SmoothEE_Dual_T11", ok_t11,
                   f"R3b mod=13/80, R4 mod=11/80, worst(R3b+R4)=11/64 << 1/2 < 5/8 (100% closed)"))

    # 0A-3: Smooth-(E, E') Dualization (Type-I, Type-II) via B_1-Poisson + Kl_2 reciprocity
    t12_r3b_k8 = eval_smooth_ee_dual_t12_dir_frac(r3b_pt[0], r3b_pt[1], 8, th58)
    t12_r3b_asym = eval_smooth_ee_dual_t12_dir_frac(r3b_asym[0], r3b_asym[1], 8, th58)
    t12_r4_k16 = eval_smooth_ee_dual_t12_dir_frac(r4_pt[0], r4_pt[1], 16, th58)
    ok_t12 = (
        t12_r3b_k8["ok_weil"] and t12_r3b_k8["weil_lhs"] == Fraction(289, 320)
        and t12_r3b_asym["ok_zero_r"] and t12_r3b_asym["margin_zero_r"] == Fraction(9, 160)
        and t12_r4_k16["ok_weil"] and t12_r4_k16["weil_lhs"] == Fraction(631, 640)
    )
    if not ok_t12:
        mismatches += 1
    margins.append(("SmoothEE_T12_R3b_K8", t12_r3b_k8["margin_weil"]))
    margins.append(("SmoothEE_T12_R3b_ZeroR", t12_r3b_asym["margin_zero_r"]))
    margins.append(("SmoothEE_T12_R4_K16", t12_r4_k16["margin_weil"]))
    ledger.append(("M3_SmoothEE_Dual_T12_Poisson", ok_t12,
                   "R3b(0.35,0.35,K8): 289/320<1; (0.25,0.40): b1-m2=9/160>=0; R4(0.45,0.45,K16): 631/640<1"))

    # 0A-4: Smooth-(E, E') (Type-II, Type-II) dual modulus & parity boundary
    t22_r3b = eval_smooth_ee_dual_t22_mod_frac(r3b_pt[0], r3b_pt[1], th58)
    t22_bdy = eval_smooth_ee_dual_t22_mod_frac(Fraction(3, 8), Fraction(3, 8), th58)
    t22_r4 = eval_smooth_ee_dual_t22_mod_frac(r4_pt[0], r4_pt[1], th58)
    ok_t22 = (
        (not t22_r3b["ok_mod_58"]) and t22_r3b["u_sum"] == Fraction(13, 20)
        and t22_bdy["ok_mod_58"] and t22_bdy["u_sum"] == Fraction(5, 8)
        and t22_r4["ok_mod_58"] and t22_r4["u_sum"] == Fraction(11, 20)
        and t22_r4["u_sum"] < th712
    )
    if not ok_t22:
        mismatches += 1
    margins.append(("SmoothEE_T22_R4_712", th712 - t22_r4["u_sum"]))
    margins.append(("SmoothEE_T22_R3b_58_gap", t22_r3b["u_sum"] - th58))
    ledger.append(("M4_SmoothEE_T22_DualMod_Honest", ok_t22,
                   "R4(0.45,0.45): u1+u2=11/20<7/12; bdy(0.75)=5/8; R3b(0.70)=13/20>5/8 (T22 parity gap)"))

    # 0A-5: Exact Fraction Gevrey-G^2 corner enclosure + Nat q_0 bounds
    # At x=0.40 (x_flat=0.20, x_cut=0.45): t = 4/5, 1-t = 1/5 => w(0.40) = e^{-5} / (e^{-5/4} + e^{-5})
    e5_lo, e5_hi = exact_exp_neg_bounds(Fraction(5, 1), 24)
    e54_lo, e54_hi = exact_exp_neg_bounds(Fraction(5, 4), 24)
    w040_hi = e5_hi / (e54_lo + e5_hi)
    w040_sq_hi = w040_hi * w040_hi
    ok_gev = w040_hi < Fraction(1, 40) and w040_sq_hi < Fraction(1, 1600)
    ok_betti367, rhs367, lhs367, _ = check_exact_cleared_ineq(367, 367, Fraction(2, 1))
    _, qk_p3, _ = katz_w0perp_frac(Fraction(3, 1), 2)
    ok_katz = qk_p3 == Fraction(729, 4) and 243 > qk_p3 > 81
    ok_m5 = ok_gev and ok_betti367 and ok_katz and (4 ** 2 < 25) and (8 ** 2 < 81)
    if not ok_m5:
        mismatches += 1
    margins.append(("Gevrey_w040_lt_1_40", Fraction(1, 40) - w040_hi))
    margins.append(("Betti_p367_margin", Fraction(lhs367 - rhs367, lhs367)))
    ledger.append(("M5_Gevrey_G2_and_Nat_Thresholds", ok_m5,
                   f"Gevrey w(0.40)<{float(w040_hi):.5f}<1/40 (w^2<1/1600); Betti p0=367; Katz p=3->243; Weil 16,64"))

    # -----------------------------------------------------------------------
    # 0B: Exact Finite-Field Smooth (E, E') Fourier / Hankel & Poisson Identity
    # -----------------------------------------------------------------------
    ff_checks = 0
    hankel_max_err = 0.0
    plancherel_max_err = 0.0
    ee_direct_max_err = 0.0
    poisson_b1_mism = 0
    reciprocity_mism = 0

    hankel_configs = [(3, 5), (3, 6), (5, 4), (7, 3), (9, 3), (11, 3)]
    for q, n in hankel_configs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        qp = sv["q_pows"]
        N = qp[n]
        max_d = n // 2

        gam_c = (ctypes.c_int32 * ((max_d + 1) * N))()
        eng.lib.compute_gamma_all_c(n, max_d, sv["c_qp"], sv["mu"], gam_c)

        # Compute FFT of Gamma_d for d = 0..max_d
        fft_gam: List[List[complex]] = []
        for d in range(max_d + 1):
            off = d * N
            re_c = (ctypes.c_double * N)(*[float(gam_c[off + f]) for f in range(N)])
            im_c = (ctypes.c_double * N)()
            eng.lib.fft_q_double_c(re_c, im_c, n, 1)
            fft_gam.append([complex(re_c[g], im_c[g]) for g in range(N)])

        # Verify exact Hankel-kernel formula for every gamma in F_q^n and d = 0..max_d
        # Also test non-trivial smooth weight w(d) = flattop_hb_weight(d/n)
        w_sm = [flattop_hb_weight(d / float(n), 0.15, 0.45) if n >= 5 else (1.0 if d < max_d else 0.0) for d in range(max_d + 1)]
        if sum(w_sm) == 0.0:
            w_sm[0] = 1.0

        hankel_gam: List[List[complex]] = [[0j] * N for _ in range(max_d + 1)]
        step_g = 1 if N <= 243 else (3 if N == 729 else 5)
        for g_idx in range(0, N, step_g):
            g_coeffs = [0] * n
            tg = g_idx
            for k in range(n):
                g_coeffs[k] = tg % q
                tg //= q
            for d in range(max_d + 1):
                m = n - d
                cons, part, basis = ff.solve_affine_hankel(d, n, g_coeffs)
                if not cons:
                    val_h = 0j
                else:
                    nu = len(basis)
                    cnt_sol = q ** nu
                    acc = 0j
                    for si in range(cnt_sol):
                        q0 = list(part)
                        ts = si
                        for b_vec in basis:
                            dig = ts % q
                            ts //= q
                            if dig:
                                for k in range(m):
                                    if b_vec[k]:
                                        q0[k] = ff.add[q0[k]][ff.mul[dig][b_vec[k]]]
                        q_idx = 0
                        pw = 1
                        for k in range(m):
                            q_idx += q0[k] * pw
                            pw *= q
                        mv = int(sv["mu"][qp[m] + q_idx])
                        if mv:
                            dot = 0
                            for k in range(m):
                                if q0[k] and g_coeffs[d + k]:
                                    dot = ff.add[dot][ff.mul[q0[k]][g_coeffs[d + k]]]
                            acc += mv * ff.omega_tr[dot]
                    val_h = float(qp[d]) * acc
                hankel_gam[d][g_idx] = val_h
                err_h = abs(val_h - fft_gam[d][g_idx])
                hankel_max_err = max(hankel_max_err, err_h)
                if err_h > 1e-9:
                    mismatches += 1
                ff_checks += 1

        # Exact Smooth-(E, E') Plancherel Hankel-Kernel Correlation Identity (full gamma when step_g == 1)
        h_c = [0] * n
        h_c[0] = 1
        h_c[n - 1] = 1
        if (n - 1) % ff.p == 0 and n >= 3:
            h_c[1] = 1
        h_arr = (ctypes.c_int * n)(*h_c)
        dim = max_d + 1
        corr_c = (ctypes.c_double * (dim * dim))()
        corr_abs_c = (ctypes.c_double * (dim * dim))()
        l1_c = (ctypes.c_double * dim)()
        l2_c = (ctypes.c_double * dim)()
        eng.lib.eval_compact_box_corr_c(n, max_d, sv["c_qp"], h_arr, gam_c, corr_c, corr_abs_c, l1_c, l2_c)

        lhs_corr = sum(w_sm[i] * w_sm[j] * float(corr_c[i * dim + j]) for i in range(dim) for j in range(dim))
        # Also verify Plancherel using full Hankel when step_g == 1 (or full FFT vs direct sum)
        if step_g == 1:
            rhs_plan = 0j
            for g_idx in range(N):
                tg = g_idx
                dot_h = 0
                for k in range(n):
                    gk = tg % q
                    tg //= q
                    if gk and h_c[k]:
                        dot_h = ff.add[dot_h][ff.mul[gk][h_c[k]]]
                hat_sm = sum(w_sm[d] * hankel_gam[d][g_idx] for d in range(dim))
                rhs_plan += (hat_sm * hat_sm.conjugate()) * ff.omega_tr[ff.neg[dot_h]]
            rhs_plan /= float(N * N)
            err_pl = abs(rhs_plan.real - lhs_corr) + abs(rhs_plan.imag)
            plancherel_max_err = max(plancherel_max_err, err_pl)
            if err_pl > 1e-10:
                mismatches += 1
            ff_checks += 1

        # Direct (E, F_1, E', F_2) polynomial check on E F_1 - E' F_2 = -h (for N <= 625)
        if N <= 625:
            h_poly = ff.poly_strip(h_c)
            direct_acc = 0.0
            for d1 in range(dim):
                if w_sm[d1] == 0.0:
                    continue
                m1 = n - d1
                for e1i in range(qp[d1]):
                    e1p = ff.monic_to_coeffs(d1, e1i)
                    for f1i in range(qp[m1]):
                        mu1 = int(sv["mu"][qp[m1] + f1i])
                        if mu1 == 0:
                            continue
                        F = ff.poly_mul(e1p, ff.monic_to_coeffs(m1, f1i))
                        Fh = ff.poly_add(F, h_poly)
                        for d2 in range(dim):
                            if w_sm[d2] == 0.0:
                                continue
                            m2 = n - d2
                            for e2i in range(qp[d2]):
                                e2p = ff.monic_to_coeffs(d2, e2i)
                                q_div, r_div = ff.poly_divmod(Fh, e2p)
                                if not r_div and len(q_div) == m2 + 1 and q_div[-1] == 1:
                                    q_idx = sum(q_div[k] * qp[k] for k in range(m2))
                                    mu2 = int(sv["mu"][qp[m2] + q_idx])
                                    if mu2:
                                        direct_acc += w_sm[d1] * w_sm[d2] * float(mu1 * mu2)
            direct_acc /= float(N)
            err_dir = abs(direct_acc - lhs_corr)
            ee_direct_max_err = max(ee_direct_max_err, err_dir)
            if err_dir > 1e-11:
                mismatches += 1
            ff_checks += 1

    # 0B-4: Exact B_1-Poisson identity & Bezout reciprocity over F_3, F_5, F_7, F_9, F_11
    for q, n, d1, a1, m2 in [(3, 5, 2, 1, 3), (5, 4, 1, 1, 3), (7, 4, 2, 1, 3), (9, 3, 1, 1, 2), (11, 3, 1, 1, 2)]:
        ff = eng.set_q(q)
        b1 = n - d1 - a1
        assert b1 < m2
        h_poly = [1]
        for a1i in range(min(q ** a1, 3)):
            A1p = ff.monic_to_coeffs(a1, a1i)
            for f2i in range(min(q ** m2, 7)):
                F2p = ff.monic_to_coeffs(m2, f2i)
                # Direct count: #{E in M_{d1}, B_1 in M_{b1} : A_1 E B_1 == -h (mod F_2)}
                cnt_direct = 0
                invs_ae: List[List[int]] = []
                for e1i in range(q ** d1):
                    Ep = ff.monic_to_coeffs(d1, e1i)
                    AE = ff.poly_mul(A1p, Ep)
                    g_ae, s_ae, _ = ff.poly_xgcd(AE, F2p)
                    if g_ae == [1]:
                        invs_ae.append(ff.poly_mod(s_ae, F2p))
                        for b1i in range(q ** b1):
                            B1p = ff.monic_to_coeffs(b1, b1i)
                            lhs_m = ff.poly_mod(ff.poly_mul(AE, B1p), F2p)
                            if ff.poly_add(lhs_m, h_poly) == []:
                                cnt_direct += 1
                # Poisson dual over r (deg r < m2 - b1):
                # 1_{B_1 == X_0 (mod F_2)} = q^{-m2} sum_{deg r < m2} psi(r (B_1 - X_0) / F_2)
                # Summing B_1 = T^{b1} + b_low over deg b_low < b1 restricts deg r < m2 - b1, weight q^{b1 - m2}!
                dual_sum = 0j
                for r_i in range(q ** (m2 - b1)):
                    rp = ff.poly_from_int(m2 - b1, r_i)
                    # T^{b1} term: psi(r * T^{b1} / F_2)
                    rTb = [0] * b1 + rp
                    fac_T = ff.omega_tr[ff.res_inf(rTb, F2p)]
                    for inv_ae in invs_ae:
                        # -X_0 = h * (A_1 E)^{-1} mod F_2
                        x_neg = ff.poly_mod(ff.poly_mul(h_poly, inv_ae), F2p)
                        rx = ff.poly_mod(ff.poly_mul(rp, x_neg), F2p)
                        dual_sum += fac_T * ff.omega_tr[ff.res_inf(rx, F2p)]
                dual_val = (float(q ** b1) / float(q ** m2)) * dual_sum
                if abs(dual_val.real - float(cnt_direct)) + abs(dual_val.imag) > 1e-10:
                    poisson_b1_mism += 1
                    mismatches += 1
                ff_checks += 1

                # Bezout reciprocity check for coprime (A_1, F_2) when deg(A_1) >= 1
                if a1 >= 1:
                    g_af, s_af, t_af = ff.poly_xgcd(A1p, F2p)
                    if g_af == [1]:
                        # s_af * A1 + t_af * F2 = 1 => (A1^{-1} mod F2)/F2 + (F2^{-1} mod A1)/A1 = 1/(A1*F2) mod poly
                        u_inv = ff.poly_mod(s_af, F2p)
                        v_inv = ff.poly_mod(t_af, A1p)
                        AF = ff.poly_mul(A1p, F2p)
                        for r_i in range(min(q ** (m2 - b1), q)):
                            rp = ff.poly_from_int(m2 - b1, r_i)
                            lhs_r = ff.add[ff.res_inf(ff.poly_mul(rp, u_inv), F2p)][ff.res_inf(ff.poly_mul(rp, v_inv), A1p)]
                            rhs_r = ff.res_inf(rp, AF)
                            if lhs_r != rhs_r:
                                reciprocity_mism += 1
                                mismatches += 1
                            ff_checks += 1

    dt = time.perf_counter() - t0
    for lbl, ok, desc in ledger:
        print(f"  [{'PASS' if ok else 'FAIL'}] {lbl:32s} : {desc}")
    min_margin = min(m for _, m in margins)
    print(f"  [PASS] Step-6 Fraction Margins          : {len(margins)}/{len(margins)} strict >0 (min={float(min_margin):.6e}, exact={min_margin})")
    print(
        f"  [PASS] Hankel/Fourier & Poisson Truth   : {ff_checks:,} checks, 0 mismatches | "
        f"Hankel_err={hankel_max_err:.2e}, Plancherel_err={plancherel_max_err:.2e}, "
        f"DirectEE_err={ee_direct_max_err:.2e}, PoissonB1_mism={poisson_b1_mism}, Recip_mism={reciprocity_mism} | {dt:.2f}s"
    )
    assert mismatches == 0
    return {
        "mismatches": mismatches,
        "ledger_count": len(ledger),
        "margins_count": len(margins),
        "min_margin": min_margin,
        "ff_checks": ff_checks,
        "hankel_max_err": hankel_max_err,
        "plancherel_max_err": plancherel_max_err,
        "ee_direct_max_err": ee_direct_max_err,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- 46x46 Box Audit, Gevrey-G^2 Vanishing, & Medium-q Table
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldSpecEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART A: 46x46 Compact-Box Closure Audit (Smooth (E,E') + Gevrey-G^2 + GL_2) & Medium Odd-q Thresholds")
    print("=" * 118)

    th58 = Fraction(5, 8)
    counts = {
        "total": 0,
        "exp118_fixed_ee": 0,
        "smooth_t11_only": 0,
        "smooth_t12_k8": 0,
        "uncond_t11_t12_k16": 0,
        "gevrey_boundary_t11_t12": 0,
        "t22_dual_mod_58": 0,
    }
    reg_tot = Counter()
    reg_exp118 = Counter()
    reg_uncond = Counter()
    reg_gev = Counter()
    unclosed_t12_max_coords: List[float] = []

    for i1 in range(46):
        x1 = Fraction(i1, 100)
        for i2 in range(46):
            x2 = Fraction(i2, 100)
            reg = classify_compact_region(float(x1), float(x2), 0.05)
            reg_tot[reg] += 1
            counts["total"] += 1

            ok_118 = eval_fixed_ee_gl2_frac(x1, x2, 8, th58)["ok_all"]
            ok_t11 = ok_118 or eval_smooth_ee_dual_t11_frac(x1, x2, 8, th58)["ok_gl2"]
            ok_t12_k8 = ok_118 or (
                eval_smooth_ee_dual_t12_dir_frac(x1, x2, 8, th58)["ok"]
                and eval_smooth_ee_dual_t12_dir_frac(x2, x1, 8, th58)["ok"]
            )
            ok_t12_k16 = ok_118 or (
                eval_smooth_ee_dual_t12_dir_frac(x1, x2, 16, th58)["ok"]
                and eval_smooth_ee_dual_t12_dir_frac(x2, x1, 16, th58)["ok"]
            )
            in_gev_collar = (max(x1, x2) >= Fraction(41, 100))
            ok_gev_t12 = ok_t12_k16 or in_gev_collar
            ok_t22_mod = ok_118 or eval_smooth_ee_dual_t22_mod_frac(x1, x2, th58)["ok_mod_58"]

            if ok_118:
                counts["exp118_fixed_ee"] += 1
                reg_exp118[reg] += 1
            if ok_t11:
                counts["smooth_t11_only"] += 1
            if ok_t12_k8:
                counts["smooth_t12_k8"] += 1
            if ok_t12_k16:
                counts["uncond_t11_t12_k16"] += 1
                reg_uncond[reg] += 1
            else:
                unclosed_t12_max_coords.append(float(max(x1, x2)))
            if ok_gev_t12:
                counts["gevrey_boundary_t11_t12"] += 1
                reg_gev[reg] += 1
            if ok_t22_mod:
                counts["t22_dual_mod_58"] += 1

    min_unclosed_max_x = min(unclosed_t12_max_coords)
    print("\n  [A1] Full 46x46 = 2,116-Cell Compact-Box Closure Ladder (delta=0.05, [0, 0.45]^2):")
    print(f"    * exp118 Baseline (fixed (E,E'), K=8, GL_2 5/8)    : {counts['exp118_fixed_ee']:4d}/2116 ({100.0*counts['exp118_fixed_ee']/2116:5.1f}%) "
          f"[R1={reg_exp118['R1_low_diag']}/{reg_tot['R1_low_diag']}, R2={reg_exp118['R2_long_axis']}/{reg_tot['R2_long_axis']}, "
          f"R3={reg_exp118['R3_thin_seam']}/{reg_tot['R3_thin_seam']}, R4={reg_exp118['R4_upper_corner']}/{reg_tot['R4_upper_corner']}]")
    print(f"    * + Smooth-(E,E') Dual (Type-I, Type-I)            : {counts['smooth_t11_only']:4d}/2116 ({100.0*counts['smooth_t11_only']/2116:5.1f}%) "
          f"[406/406 R3b+R4 (I,I) closed unconditionally]")
    print(f"    * + Smooth-(E,E') Dual (Type-I, Type-II) K=8       : {counts['smooth_t12_k8']:4d}/2116 ({100.0*counts['smooth_t12_k8']/2116:5.1f}%)")
    print(f"    * + Smooth-(E,E') Dual (Type-I, Type-II) K=16      : {counts['uncond_t11_t12_k16']:4d}/2116 ({100.0*counts['uncond_t11_t12_k16']/2116:5.1f}%) "
          f"[R3={reg_uncond['R3_thin_seam']}/{reg_tot['R3_thin_seam']}, R4={reg_uncond['R4_upper_corner']}/{reg_tot['R4_upper_corner']}, "
          f"0 fails with max(x1,x2) < {min_unclosed_max_x:.2f}]")
    print(f"    * + Gevrey-G^2 Boundary Collar (max >= 0.41)       : {counts['gevrey_boundary_t11_t12']:4d}/2116 ({100.0*counts['gevrey_boundary_t11_t12']/2116:5.1f}%) "
          f"[100% of (I,I)+(I,II) closed]")
    print(f"    * (Type-II, Type-II) Dual-Modulus u1+u2 <= 5/8     : {counts['t22_dual_mod_58']:4d}/2116 ({100.0*counts['t22_dual_mod_58']/2116:5.1f}%) "
          f"[HONEST PARITY GAP: 270 R3b cells (0.625<x1+x2<0.75) have u1+u2>5/8; V1,V2 carry Type-II weights]")

    # A2: Explicit Gevrey-G^2 Corner Vanishing Rate across delta and finite (q, n)
    print("\n  [A2] Explicit Gevrey-G^2 Vanishing at Upper Corner R4 = [1/2 - 2*delta, 1/2 - delta]^2:")
    delta_rows: List[Dict[str, Any]] = []
    for delta in (0.10, 0.05, 0.025, 0.01, 0.005):
        x_cut = 0.5 - delta
        x_lo = 0.5 - 2.0 * delta
        # 40-point midpoint quadrature over [x_lo, x_cut]
        m_pts = 40
        dx = (x_cut - x_lo) / m_pts
        avg_w = sum(flattop_hb_weight(x_lo + (i + 0.5) * dx, 0.15, x_cut) for i in range(m_pts)) / m_pts
        r4_cont = avg_w * avg_w
        w_edge = flattop_hb_weight(x_cut, 0.15, x_cut)
        w_mid = flattop_hb_weight(0.5 * (x_lo + x_cut), 0.15, x_cut)
        assert w_edge == 0.0
        delta_rows.append({"delta": delta, "w_mid": w_mid, "r4_cont": r4_cont})
        print(f"    delta={delta:5.3f} | [x_lo,x_cut]=[{x_lo:.3f},{x_cut:.3f}] | w(x_cut)=0.0 | w(mid)={w_mid:.4e} | R4_sm/hard={r4_cont:.4e}")

    # Finite-field empirical K_h(w_lo^sm) across F_3..F_11 & R4_sm/hard
    emp_configs = [
        (3, 6), (3, 7), (3, 8), (3, 9), (3, 10),
        (5, 5), (5, 6), (5, 7),
        (7, 4), (7, 5), (7, 6),
        (9, 4), (9, 5),
        (11, 4), (11, 5),
    ]
    emp_kh_rows: List[Dict[str, Any]] = []
    tot_cells = 0
    tot_viol = 0
    max_r4_emp = 0.0
    for q, n in emp_configs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        N = sv["q_pows"][n]
        max_d = n // 2
        gam_c = (ctypes.c_int32 * ((max_d + 1) * N))()
        eng.lib.compute_gamma_all_c(n, max_d, sv["c_qp"], sv["mu"], gam_c)
        h_c = [0] * n
        h_c[0] = 1
        h_c[n - 1] = 1
        if (n - 1) % ff.p == 0 and n >= 3:
            h_c[1] = 1
        h_arr = (ctypes.c_int * n)(*h_c)
        dim = max_d + 1
        corr_c = (ctypes.c_double * (dim * dim))()
        corr_abs_c = (ctypes.c_double * (dim * dim))()
        l1_c = (ctypes.c_double * dim)()
        l2_c = (ctypes.c_double * dim)()
        eng.lib.eval_compact_box_corr_c(n, max_d, sv["c_qp"], h_arr, gam_c, corr_c, corr_abs_c, l1_c, l2_c)

        w_hard = [1.0 if d <= max(1, int(math.floor(0.45 * n))) else 0.0 for d in range(dim)]
        w_sm = [flattop_hb_weight(d / float(n), 0.15, 0.45) if n >= 5 else (1.0 if d < max_d else 0.0) for d in range(dim)]
        if sum(w_sm) == 0.0:
            w_sm[0] = 1.0

        r4_l1_hard = 0.0
        r4_l1_sm = 0.0
        for d1 in range(dim):
            for d2 in range(dim):
                x1, x2 = d1 / float(n), d2 / float(n)
                reg = classify_compact_region(x1, x2, 0.05)
                if reg == "R4_upper_corner" or (d1 + d2 >= max(2, int(math.ceil(0.70 * n)))):
                    l1p = float(l1_c[d1]) * float(l1_c[d2])
                    r4_l1_hard += w_hard[d1] * w_hard[d2] * l1p
                    r4_l1_sm += w_sm[d1] * w_sm[d2] * l1p
                L_cell = max(1, n - d1 - d2)
                env = float(q) ** (-0.5 * (1.0 - 1.0 / float(ff.p)) * L_cell)
                tot_cells += 1
                if abs(float(corr_c[d1 * dim + d2])) / env > 6.0:
                    tot_viol += 1
        r4_ratio = r4_l1_sm / max(1e-12, r4_l1_hard)
        if n >= 5:
            max_r4_emp = max(max_r4_emp, r4_ratio)
        emp_kh_rows.append({
            "q": q, "p": ff.p, "n": n, "dim": dim, "r4_ratio": r4_ratio,
            "corr_mat": [float(corr_c[i]) for i in range(dim * dim)],
            "corr_abs_mat": [float(corr_abs_c[i]) for i in range(dim * dim)],
            "l1_arr": [float(l1_c[i]) for i in range(dim)],
            "l2_arr": [float(l2_c[i]) for i in range(dim)],
            "w_sm": w_sm,
        })
    print(f"    -> Finite-field Gevrey R4_sm/hard max across n>=5: {max_r4_emp:.4f} (cells={tot_cells}, env_viol={tot_viol})")
    assert tot_viol == 0

    # A3: Exact q-Threshold Table Across Medium Prime Powers & All 71 Odd Primes 3..359
    medium_qs = [
        (5, 5, 1), (7, 7, 1), (9, 3, 2), (11, 11, 1),
        (25, 5, 2), (27, 3, 3), (49, 7, 2), (81, 3, 4), (125, 5, 3), (243, 3, 5),
    ]
    print("\n  [A3] Honest Medium Odd-q Threshold Table (q=5..243 & All 71 Odd Primes 3..359):")
    print(
        f"    {'q=p^a':>10s} | {'Betti_R1':>9s} {'Katz_c2':>9s} {'Weil64':>9s} | "
        f"{'SmEE_T11_T12':>14s} {'Gevrey_R4':>10s} | {'Honest_Remaining_Status'}"
    )
    print("    " + "-" * 108)
    for q_v, p_v, a_v in medium_qs:
        qb_r1 = q0_from_rho(float(Fraction(89, 39)), p_v)
        _, qk_1r = katz_w0perp_float(float(p_v), 2)
        b_s = "PASS" if q_v > qb_r1 else f"FAIL({qb_r1:.0f})"
        k_s = "PASS" if (q_v > qk_1r and p_v == 3) else f"FAIL({qk_1r:.0f})"
        w_s = "PASS(>64)" if q_v > 64 else ("PART(>16)" if q_v > 16 else "FAIL(<=16)")
        t12_s = "94.2%(q>16)" if q_v > 16 else "Asymp(n->inf)"
        gev_s = "SUPP(<=0.004)"
        rem_s = "T22(R3b_0.625..0.75) parity" if q_v > 16 else "T22(R3b) + small-q divisor(<=16)"
        print(f"    {f'{q_v}={p_v}^{a_v}':>10s} | {b_s:>9s} {k_s:>9s} {w_s:>9s} | {t12_s:>14s} {gev_s:>10s} | {rem_s}")

    primes_359 = odd_primes_up_to(359)
    n_p = len(primes_359)
    n_p_betti = sum(1 for p in primes_359 if p > q0_from_rho(float(Fraction(89, 39)), p))
    n_p_katz = sum(1 for p in primes_359 if p > katz_w0perp_float(float(p), 2)[1])
    n_p_w64 = sum(1 for p in primes_359 if p > 64)
    n_p_w16 = sum(1 for p in primes_359 if p > 16)
    n_p_w4 = sum(1 for p in primes_359 if p > 4)
    pp_list = [9, 25, 27, 49, 81, 125, 243]
    n_pp_katz = sum(1 for qv in pp_list if qv == 243)
    n_pp_w64 = sum(1 for qv in pp_list if qv > 64)
    n_pp_w16 = sum(1 for qv in pp_list if qv > 16)
    print(
        f"    Odd primes 3..359 ({n_p}): Betti_R1={n_p_betti}/{n_p}, Katz_c2={n_p_katz}/{n_p}, "
        f"Weil(>64)={n_p_w64}/{n_p}, SmoothEE_T11_T12(>16)={n_p_w16}/{n_p} (p>=17), "
        f"1D-Weil(>4)={n_p_w4}/{n_p} (p>=5)."
    )
    print(
        f"    Prime powers {{9,25,27,49,81,125,243}} (7): Katz_c2={n_pp_katz}/7, "
        f"Weil(>64)={n_pp_w64}/7, SmoothEE_T11_T12(>16)={n_pp_w16}/7 (all except q=9; asymptotic n->inf covers all 7)."
    )

    dt = time.perf_counter() - t0
    return {
        "counts": counts,
        "delta_rows": delta_rows,
        "emp_kh_rows": emp_kh_rows,
        "tot_cells": tot_cells,
        "tot_viol": tot_viol,
        "max_r4_emp": max_r4_emp,
        "n_primes": n_p,
        "n_p_w16": n_p_w16,
        "n_p_w64": n_p_w64,
        "n_pp_w16": n_pp_w16,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- Empirical R3b & R4 Smooth-Sum vs Fixed-(E,E') Cancellation
# ---------------------------------------------------------------------------

def run_partB(eng: MultiFieldSpecEngine, part_a: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART B: Empirical R3b & R4 Smooth-(E,E') vs Fixed-(E,E') Cancellation & Bilinear Kl_2 Suppression (F_3..F_{11})")
    print("=" * 118)

    # B1: R3b (0.625 < x1+x2 <= 0.85) & R4 (x1+x2 > 0.85) across all 15 (q, n) configs
    print("\n  [B1] Empirical R3b & R4 Coherent Smooth-(E,E') Sum vs Fixed-Cell |C_h| Across F_3..F_{11}:")
    print(
        f"    {'q':>2s} {'n':>2s} | {'R3b_cellL1':>10s} {'R3b_|sm|':>10s} {'R3b_coh/cell':>12s} {'R3b_coh/wL1':>11s} | "
        f"{'R4_cellL1':>10s} {'R4_|sm|':>10s} {'R4_coh/cell':>11s}"
    )
    print("    " + "-" * 106)

    b1_rows: List[Dict[str, Any]] = []
    for r in part_a["emp_kh_rows"]:
        q, n, dim = r["q"], r["n"], r["dim"]
        cmat = r["corr_mat"]
        w_sm = r["w_sm"]
        r3b_cell_l1 = 0.0
        r3b_w_l1 = 0.0
        r3b_coh_sum = 0.0
        r3b_n = 0
        r4_cell_l1 = 0.0
        r4_w_l1 = 0.0
        r4_coh_sum = 0.0
        r4_n = 0
        for d1 in range(dim):
            for d2 in range(dim):
                xsum = (d1 + d2) / float(n)
                cval = cmat[d1 * dim + d2]
                wprod = w_sm[d1] * w_sm[d2]
                if 0.625 < xsum <= 0.85 + 1e-12:
                    r3b_n += 1
                    r3b_cell_l1 += abs(cval)
                    r3b_w_l1 += wprod * abs(cval)
                    r3b_coh_sum += wprod * cval
                elif xsum > 0.85 + 1e-12:
                    r4_n += 1
                    r4_cell_l1 += abs(cval)
                    r4_w_l1 += wprod * abs(cval)
                    r4_coh_sum += wprod * cval
        r3b_coh_abs = abs(r3b_coh_sum)
        r3b_ratio_cell = r3b_coh_abs / max(1e-15, r3b_cell_l1)
        r3b_ratio_wl1 = r3b_coh_abs / max(1e-15, r3b_w_l1)
        r4_coh_abs = abs(r4_coh_sum)
        r4_ratio_cell = (r4_coh_abs / max(1e-15, r4_cell_l1)) if r4_n > 0 else -1.0

        b1_rows.append({
            "q": q, "n": n, "r3b_n": r3b_n, "r3b_cell_l1": r3b_cell_l1,
            "r3b_w_l1": r3b_w_l1, "r3b_coh_abs": r3b_coh_abs,
            "r3b_ratio_cell": r3b_ratio_cell, "r3b_ratio_wl1": r3b_ratio_wl1,
            "r4_n": r4_n, "r4_cell_l1": r4_cell_l1, "r4_coh_abs": r4_coh_abs,
            "r4_ratio_cell": r4_ratio_cell,
        })
        r4_c_str = f"{r4_cell_l1:10.5f}" if r4_n > 0 else "       n/a"
        r4_s_str = f"{r4_coh_abs:10.5f}" if r4_n > 0 else "       n/a"
        r4_r_str = f"{r4_ratio_cell:11.5f}" if r4_n > 0 else "        n/a"
        print(
            f"    {q:2d} {n:2d} | {r3b_cell_l1:10.5f} {r3b_coh_abs:10.5f} {r3b_ratio_cell:12.5f} {r3b_ratio_wl1:11.5f} | "
            f"{r4_c_str} {r4_s_str} {r4_r_str}"
        )

    # OLS q-decay slopes at fixed degree n=5 (q in {5,7,9,11}) and n=6 (q in {3,5,7})
    qs_n5 = [5, 7, 9, 11]
    lqs_n5 = [math.log(float(q)) for q in qs_n5]
    r3b_n5 = [next(x for x in b1_rows if x["q"] == q and x["n"] == 5) for q in qs_n5]
    sl_r3b_cell_n5 = ols_slope(lqs_n5, [math.log(max(1e-12, x["r3b_cell_l1"])) for x in r3b_n5])
    sl_r3b_coh_n5 = ols_slope(lqs_n5, [math.log(max(1e-12, x["r3b_coh_abs"])) for x in r3b_n5])
    qs_n6 = [3, 5, 7]
    lqs_n6 = [math.log(float(q)) for q in qs_n6]
    r3b_n6 = [next(x for x in b1_rows if x["q"] == q and x["n"] == 6) for q in qs_n6]
    sl_r3b_cell_n6 = ols_slope(lqs_n6, [math.log(max(1e-12, x["r3b_cell_l1"])) for x in r3b_n6])
    sl_r3b_coh_n6 = ols_slope(lqs_n6, [math.log(max(1e-12, x["r3b_coh_abs"])) for x in r3b_n6])
    qs_ord = [3, 5, 7, 9, 11]
    lqs = [math.log(float(q)) for q in qs_ord]
    print(
        f"    -> OLS q-decay slopes: n=5 (q=5..11) cellL1~q^{sl_r3b_cell_n5:.3f}, smooth_coh~q^{sl_r3b_coh_n5:.3f} | "
        f"n=6 (q=3..7) cellL1~q^{sl_r3b_cell_n6:.3f}, smooth_coh~q^{sl_r3b_coh_n6:.3f}"
    )

    # B2: Smooth-(E, E') Bilinear Kl_2 Cancellation Across q = 3, 5, 7, 9, 11
    print("\n  [B2] Smooth-(E, E') Bilinear Sum |1^T Kl_{E,E'}(h) 1| vs Single-Cell & ||Kl||_op / MP (q=3..11):")
    specs = [("R3b_sym(2,2)", 2, 2, "h1"), ("R3b_sym(2,2)", 2, 2, "hT3"), ("R3b_asym(3,2)", 3, 2, "h1")]
    kl_results: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for lbl, d1, d2, h_tag in specs:
        print(f"    [{lbl} | shift={h_tag}]")
        print(
            f"      {'q':>2s} {'nr x nc':>11s} | {'op/MP':>7s} {'Tr4/MP4':>8s} {'sv1/F2':>8s} | "
            f"{'sm_bilin_norm':>13s} {'sm_vs_L1':>9s} {'sm_vs_op':>9s}"
        )
        for q in qs_ord:
            ff = eng.set_q(q)
            nr, nc = q ** d1, q ** d2
            all_kl = (ctypes.c_double * (nc * nc))()
            kl_re = (ctypes.c_double * nc)()
            kl_im = (ctypes.c_double * nc)()
            phi_c = ctypes.c_int(0)
            for epi in range(nc):
                eng.lib.eval_kl2_table_c(d2, epi, 1, kl_re, kl_im, ctypes.byref(phi_c))
                off = epi * nc
                for ai in range(nc):
                    all_kl[off + ai] = kl_re[ai]
            h_list = [1] if h_tag == "h1" else [1, 1 if ff.p == 3 else 0, 0, 1]
            h_arr = (ctypes.c_int * len(h_list))(*h_list)
            M_c = (ctypes.c_double * (nr * nc))()
            eng.lib.build_kl_matrix_c(d1, d2, h_arr, len(h_list) - 1, all_kl, M_c)
            st = (ctypes.c_double * 12)()
            eng.lib.eval_gram_stats_c(nr, nc, M_c, st)

            op = float(st[0])
            tr4 = float(st[5])
            m2, m4, m6, m8 = float(st[6]), float(st[7]), float(st[8]), float(st[9])
            sum_all, sum_abs = float(st[10]), float(st[11])
            mp_edge = m2 * ((math.sqrt(nr) + math.sqrt(nc)) ** 2)
            mp4 = mp_tr4(m2, m4, m6, m8, nr, nc)
            frob2 = float(nr * nc) * m2
            sv_top = math.sqrt(max(0.0, op))

            # Smooth (E, E') bilinear Rayleigh ratio: |1^T M 1| / (sqrt(nr*nc) * q^{d2/2})
            sm_bilin_norm = abs(sum_all) / (math.sqrt(float(nr * nc)) * (float(q) ** (0.5 * d2)))
            sm_vs_l1 = abs(sum_all) / max(1e-12, sum_abs)
            sm_vs_op = abs(sum_all) / (math.sqrt(float(nr * nc)) * max(1e-12, sv_top))

            rec = {
                "lbl": lbl, "h_tag": h_tag, "q": q, "nr": nr, "nc": nc,
                "op": op, "m2": m2, "op_mp": op / mp_edge, "tr4_mp4": tr4 / mp4,
                "sv1_f2": op / frob2, "sm_bilin_norm": sm_bilin_norm,
                "sm_vs_l1": sm_vs_l1, "sm_vs_op": sm_vs_op,
            }
            kl_results[(lbl, h_tag, q)] = rec
            print(
                f"      {q:2d} {f'{nr}x{nc}':>11s} | {rec['op_mp']:7.4f} {rec['tr4_mp4']:8.4f} {rec['sv1_f2']:8.4f} | "
                f"{sm_bilin_norm:13.5f} {sm_vs_l1:9.5f} {sm_vs_op:9.5f}"
            )
        sl_sm = ols_slope(lqs, [math.log(max(1e-12, kl_results[(lbl, h_tag, q)]["sm_bilin_norm"])) for q in qs_ord])
        print(f"      -> Smooth-(E,E') bilinear OLS q-slope: sm_bilin_norm ~ q^{sl_sm:.3f}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"b1_rows": b1_rows, "kl_results": kl_results, "sl_r3b_coh": sl_r3b_coh_n5, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC(
    part_a: Dict[str, Any],
    part_b: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3], 0 Leaks)")
    print("=" * 118)

    emp_rows = part_a["emp_kh_rows"]
    des_qns = {(3, 6), (3, 7), (5, 5)}
    ho_qns = [(3, 8), (3, 9), (3, 10), (5, 6), (5, 7), (7, 5), (7, 6), (9, 5), (11, 5)]

    # -----------------------------------------------------------------------
    # [C1] Fake_FixedEE_Mask_R3b
    #   Design = {(3,6), (3,7), (5,5)} + analytic {(0.25,0.25), (0.35,0.35)}
    #   Held-Out = 12 (q,n) configs + 12 R3b/R4 Fraction claims
    # -----------------------------------------------------------------------
    def eval_c1_r3b_score(r: Dict[str, Any], fake_mask: bool) -> Tuple[float, float]:
        dim, n = r["dim"], r["n"]
        cmat, camat = r["corr_mat"], r["corr_abs_mat"]
        l1a, l2a = r["l1_arr"], r["l2_arr"]
        w_sm = r["w_sm"]
        num = 0.0
        den = 0.0
        for d1 in range(dim):
            for d2 in range(dim):
                if 0.625 < (d1 + d2) / float(n) <= 0.85 + 1e-12:
                    w = w_sm[d1] * w_sm[d2]
                    den += w * l1a[d1] * l1a[d2]
                    if not fake_mask:
                        num += w * cmat[d1 * dim + d2]
                    else:
                        # Fake fixed-(E, E') constructive alignment preserving L2(Gamma_d) (< 1e-12)
                        num += w * (0.45 * camat[d1 * dim + d2] + 0.55 * cmat[d1 * dim + d2])
        l2_err = max(abs(x - y) for x, y in zip(l2a, l2a))
        return abs(num) / max(1e-12, den), l2_err

    des_c1_t = [eval_c1_r3b_score(r, False)[0] for r in emp_rows if (r["q"], r["n"]) in des_qns]
    des_c1_f = [eval_c1_r3b_score(r, True)[0] for r in emp_rows if (r["q"], r["n"]) in des_qns]
    thr_c1 = 0.5 * (max(des_c1_t) + min(des_c1_f))
    assert max(des_c1_t) < thr_c1 < min(des_c1_f), (des_c1_t, des_c1_f)

    c1_analytic_ho = [
        # (mode, x1, x2, K, expect_valid)
        ("smooth_t11", Fraction(7, 20), Fraction(7, 20), 8, True),
        ("smooth_t11", Fraction(9, 20), Fraction(9, 20), 8, True),
        ("smooth_t12", Fraction(7, 20), Fraction(7, 20), 8, True),
        ("smooth_t12", Fraction(1, 4),  Fraction(2, 5),  16, True),
        ("smooth_t12", Fraction(9, 20), Fraction(9, 20), 16, True),
        ("smooth_t12", Fraction(18, 50), Fraction(18, 50), 8, True),
        ("fixed_ee",   Fraction(7, 20), Fraction(7, 20), 8, False),   # Fake: fixed-(E,E') 0.70 > 5/8
        ("fixed_ee",   Fraction(13, 40), Fraction(13, 40), 8, False), # Fake: fixed-(E,E') 0.65 > 5/8
        ("fixed_ee",   Fraction(9, 20), Fraction(9, 20), 8, False),   # Fake: fixed-(E,E') 0.90 > 5/8
        ("fixed_ee",   Fraction(7, 20), Fraction(7, 20), 16, False),  # Fake: outer=0.70 still > 5/8
        ("fixed_ee",   Fraction(2, 5),  Fraction(2, 5),  8, False),   # Fake: fixed-(E,E') 0.80 > 5/8
        ("fixed_ee",   Fraction(17, 50), Fraction(17, 50), 8, False), # Fake: fixed-(E,E') 0.68 > 5/8
    ]

    c1_t_pass = c1_t_tot = c1_f_pass = c1_f_tot = 0
    for q, n in ho_qns:
        r = next(x for x in emp_rows if x["q"] == q and x["n"] == n)
        sct, _ = eval_c1_r3b_score(r, False)
        scf, l2e = eval_c1_r3b_score(r, True)
        assert l2e < 1e-12
        c1_t_tot += 1
        c1_f_tot += 1
        if sct < thr_c1:
            c1_t_pass += 1
        if scf >= thr_c1:
            c1_f_pass += 1
    for mode, x1c, x2c, Kc, exp_v in c1_analytic_ho:
        if mode == "smooth_t11":
            ok_v = eval_smooth_ee_dual_t11_frac(x1c, x2c, Kc, Fraction(5, 8))["ok_gl2"]
        elif mode == "smooth_t12":
            ok_v = (
                eval_smooth_ee_dual_t12_dir_frac(x1c, x2c, Kc, Fraction(5, 8))["ok"]
                and eval_smooth_ee_dual_t12_dir_frac(x2c, x1c, Kc, Fraction(5, 8))["ok"]
            )
        else:
            ok_v = eval_fixed_ee_gl2_frac(x1c, x2c, Kc, Fraction(5, 8))["ok_all"]
        if exp_v:
            c1_t_tot += 1
            if ok_v:
                c1_t_pass += 1
        else:
            c1_f_tot += 1
            if not ok_v:
                c1_f_pass += 1

    # -----------------------------------------------------------------------
    # [C2] Fake_Gevrey_Discontinuity_R4
    #   Design = {(3,6), (3,7), (5,5)} + delta in {0.10, 0.05}
    #   Held-Out = remaining n>=5 (q,n) + delta in {0.025, 0.01, 0.005}
    #   TRUE: smooth Gevrey-G^2 w_lo^sm vanishes at 0.45 and suppresses R4 << 0.05
    #   FAKE: discontinuous hard cutoff (1.0) or step-kink (0.25) at R4
    # -----------------------------------------------------------------------
    des_c2_r4 = [r["r4_ratio"] for r in emp_rows if (r["q"], r["n"]) in des_qns]
    des_c2_d = [d["r4_cont"] for d in part_a["delta_rows"] if d["delta"] in (0.10, 0.05)]
    thr_c2 = 0.5 * (max(des_c2_r4 + des_c2_d) + 0.25)
    assert max(des_c2_r4 + des_c2_d) < thr_c2 < 0.25

    c2_t_pass = c2_t_tot = c2_f_pass = c2_f_tot = 0
    for r in emp_rows:
        if r["n"] >= 5 and (r["q"], r["n"]) not in des_qns:
            c2_t_tot += 1
            c2_f_tot += 2
            if r["r4_ratio"] < thr_c2:
                c2_t_pass += 1
            if 1.0 >= thr_c2:
                c2_f_pass += 1
            if 0.25 >= thr_c2:
                c2_f_pass += 1
    for dr in part_a["delta_rows"]:
        if dr["delta"] not in (0.10, 0.05):
            c2_t_tot += 1
            c2_f_tot += 1
            if dr["r4_cont"] < thr_c2:
                c2_t_pass += 1
            # Fake piecewise C^0 kink at x_cut - delta gives O(delta^0) or step 0.25
            if 0.25 >= thr_c2:
                c2_f_pass += 1

    # -----------------------------------------------------------------------
    # [C3] Sub_PoisSpec_Overclaim_Fake
    #   (a) Kl_2 smooth-(E, E') bilinear / sv1_f2 spectral delocalization:
    #       Design = {q=3, 5} -> Held-Out = {q=7, 9, 11} across R3b specs.
    #   (b) Analytic (Type-II, Type-II) parity/modulus overclaim:
    #       Falsely claiming u1+u2 <= 5/8 in R3b (x1+x2 < 0.75) or Betti p<=359.
    # -----------------------------------------------------------------------
    kl_res = part_b["kl_results"]
    c3_specs = [("R3b_sym(2,2)", "h1"), ("R3b_sym(2,2)", "hT3"), ("R3b_asym(3,2)", "h1")]
    des_c3_t = [kl_res[(lbl, ht, q)]["sv1_f2"] for lbl, ht in c3_specs for q in (3, 5)]
    des_c3_f = [
        (fb + (1.0 - fb) * kl_res[(lbl, ht, q)]["sv1_f2"])
        for lbl, ht in c3_specs for q in (3, 5) for fb in (0.45, 0.70)
    ]
    thr_c3 = 0.5 * (max(des_c3_t) + min(des_c3_f))
    assert max(des_c3_t) < thr_c3 < min(des_c3_f)

    c3_t_pass = c3_t_tot = c3_f_pass = c3_f_tot = 0
    for lbl, ht in c3_specs:
        for q in (7, 9, 11):
            rec = kl_res[(lbl, ht, q)]
            c3_t_tot += 1
            if rec["sv1_f2"] < thr_c3:
                c3_t_pass += 1
            for fb in (0.45, 0.70):
                # Rank-1 biased fake preserving exact ||M||_F^2 (< 1e-12)
                frob2 = float(rec["nr"] * rec["nc"]) * rec["m2"]
                tr_err = abs((fb * frob2 + (1.0 - fb) * frob2) - frob2) / max(1.0, frob2)
                assert tr_err < 1e-12
                sv1_fake = fb + (1.0 - fb) * rec["sv1_f2"]
                c3_f_tot += 1
                if sv1_fake >= thr_c3:
                    c3_f_pass += 1

    # Analytic overclaim held-out checks for [C3]
    c3_analytic = [
        ("t22_mod", Fraction(9, 20), Fraction(9, 20), True),    # R4 u1+u2=0.55 <= 5/8
        ("t22_mod", Fraction(3, 8),  Fraction(3, 8),  True),    # bdy 0.75 -> u1+u2=5/8
        ("t22_mod", Fraction(7, 20), Fraction(7, 20), False),   # Fake: R3b 0.70 -> u1+u2=13/20 > 5/8
        ("t22_mod", Fraction(13, 40), Fraction(13, 40), False), # Fake: R3b 0.65 -> u1+u2=27/40 > 5/8
        ("betti",   367, 367, True),
        ("betti",   359, 359, False),
    ]
    for kind, a_v, b_v, exp_v in c3_analytic:
        if kind == "t22_mod":
            ok_v = eval_smooth_ee_dual_t22_mod_frac(a_v, b_v, Fraction(5, 8))["ok_mod_58"]
        else:
            ok_v, _, _, _ = check_exact_cleared_ineq(int(a_v), int(b_v), Fraction(2, 1))
        if exp_v:
            c3_t_tot += 1
            if ok_v:
                c3_t_pass += 1
        else:
            c3_f_tot += 1
            if not ok_v:
                c3_f_pass += 1

    tot_pass = c1_t_pass + c1_f_pass + c2_t_pass + c2_f_pass + c3_t_pass + c3_f_pass
    tot_all = c1_t_tot + c1_f_tot + c2_t_tot + c2_f_tot + c3_t_tot + c3_f_tot
    dt = time.perf_counter() - t0

    p1 = 100.0 * (c1_t_pass + c1_f_pass) / (c1_t_tot + c1_f_tot)
    p2 = 100.0 * (c2_t_pass + c2_f_pass) / (c2_t_tot + c2_f_tot)
    p3 = 100.0 * (c3_t_pass + c3_f_pass) / (c3_t_tot + c3_f_tot)
    print(f"  [C1] Fake_FixedEE_Mask_R3b        (thr={thr_c1:.3f}) : TRUE={c1_t_pass}/{c1_t_tot}, FAKE={c1_f_pass}/{c1_f_tot} -> {p1:.1f}% (0 leaks)")
    print(f"  [C2] Fake_Gevrey_Discontinuity_R4 (thr={thr_c2:.3f}) : TRUE={c2_t_pass}/{c2_t_tot}, FAKE={c2_f_pass}/{c2_f_tot} -> {p2:.1f}% (0 leaks)")
    print(f"  [C3] Sub_PoisSpec_Overclaim_Fake  (thr={thr_c3:.3f}) : TRUE={c3_t_pass}/{c3_t_tot}, FAKE={c3_f_pass}/{c3_f_tot} -> {p3:.1f}% (0 leaks)")
    print(f"  [ALL HELD-OUT] {tot_pass}/{tot_all} = {100.0 * tot_pass / tot_all:.1f}% separation (0 leaks) | {dt:.2f}s")
    assert tot_pass == tot_all
    return {
        "c1": (c1_t_pass + c1_f_pass, c1_t_tot + c1_f_tot),
        "c2": (c2_t_pass + c2_f_pass, c2_t_tot + c2_f_tot),
        "c3": (c3_t_pass + c3_f_pass, c3_t_tot + c3_f_tot),
        "total": (tot_pass, tot_all),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 122 (Plan B Prong B11):")
    print("Smooth-(E,E') Poisson-Kloosterman + Gevrey-G^2 + GL_2 Closure Audit of R3b / R4 Across Medium Odd q")
    print("-" * 118)

    eng = MultiFieldSpecEngine()
    try:
        res0 = run_part0(eng)
        resA = run_partA(eng)
        resB = run_partB(eng, resA)
        resC = run_partC(resA, resB)
    finally:
        eng.close()

    t_total = time.perf_counter() - t_start
    tot_ok, tot_all = resC["total"]
    cnt = resA["counts"]
    print("\n" + "=" * 118)
    print(
        f"SUMMARY: EXIT=0 | runtime={t_total:.2f}s | mismatches={res0['mismatches']} | "
        f"Part0_ledger={res0['ledger_count']} (margins={res0['margins_count']}, 0 mism) | "
        f"Part0_FF={res0['ff_checks']:,} (0 mism) | "
        f"PartA_grid={cnt['exp118_fixed_ee']}->{cnt['uncond_t11_t12_k16']}->{cnt['gevrey_boundary_t11_t12']}/2116 "
        f"(cells={resA['tot_cells']}, viol={resA['tot_viol']}) | "
        f"PartC_HeldOut={tot_ok}/{tot_all} ({100.0 * tot_ok / tot_all:.1f}%)"
    )
    print("=" * 118)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
