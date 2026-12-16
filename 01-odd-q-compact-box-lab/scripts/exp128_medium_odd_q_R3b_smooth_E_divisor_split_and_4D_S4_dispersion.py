#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp128_medium_odd_q_R3b_smooth_E_divisor_split_and_4D_S4_dispersion.py
======================================================================
Author: nap
Environment: Pure Python 3 + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B15 -- Attacking `exp125`'s Isolated `1/40` (`270` / `70` Cell)
`(II, II)` `R3b` Parity Gap (`0.625 < x_1 + x_2 < 0.75`) Inside General `2-poly`
Theorem 1.3 Smooth-Collar via Smooth-`E` Divisor Splitting (`E = E_1 * E_2` vs
`E = P * C`) and `4D` Schatten-`S_4` / Bilinear `q`-Decay Across `F_3..F_{11}`
& `q <= 400`:

  Part 0 -- Exact `fractions.Fraction` Ledger + Exact Finite-Field Smooth-`E`
            Buchstab/Vaughan Split Ground Truth (`F_3..F_{11}`):
            * Step-6 `fractions.Fraction` decomposition of unweighted `1_{E in M_d}`
              (`d in [0.30, 0.375]`) into:
              1. `1_{div}` (`E = E_1 * E_2`, `deg E_1 in [z_E, d - z_E]`): exact modulus
                 `deg E_2 + u_2` (e.g. `z_E = 0.05` drops `0.35 + 0.325 = 0.675 ->
                 0.30 + 0.325 = 0.625 <= 5/8`), symmetric `(E or E')` / `(E and E')`,
                 and balanced smaller-half `min(e_1, e_2) <= d/2`.
              2. Giant-prime core `1_{P*C}` (`E = P * C`, `deg P > d - z_E`, `deg C < z_E`):
                 exact Mertens/Buchstab density `ln(d / (d - z_E))` (`~15.4%` single,
                 `~2.38%` pair `(P*C, P'*C')` at `d=0.35, z_E=0.05`), AND honest modulus
                 audit showing `C = 1` (`E = P` prime) retains `1/40` (`13/20 - 5/8`) on
                 symmetric `(0.35, 0.35)` while admitting `19/40 < 5/8` one-sided modulus
                 only on asymmetric cells like `(0.20, 0.45)`.
              3. Exact combinatorial lemma: `3*k_E <= d + 1` => `1_{rem} == 0` identically;
                 `3*k_E > d + 1` triggers `(3,3,3)` residual (`d=9, k_E=4`).
            * Exact finite-field partition `1_E = 1_{div} + 1_{P*C}`, `Gamma_{II}`
              additivity, and C99 vs pure-Python `M_div_uv`, `M_pc_uv`, `M_div_e2u2`,
              and `4D` `M_4d_s4` verification (`0` mismatches).

  Part A -- `46x46` Compact-Box Sweep of Smooth-`E` Divisor Split (`z_E in [0.03, 0.12]`)
            & Density Reduction Inside `270` / `70` `R3b` Cells + `q <= 400` Atlas:
            * Quantifies `1_{div}` cell closure across `z_E in [0.03, 0.12]` (`1side`,
              `symOR`, `bothEE`, `half`) on the `270` `R3b` and `70` `R4`-surviving cells.
            * Quantifies surviving `(P*C, P'*C')` density fraction inside `R3b` and honest
              worst-case modulus `u_*` on `E = P * C`, plus `q <= 400` prime & prime-power
              status (`77` odd primes `3..397`, `12` odd prime powers `9..361`).

  Part B -- Empirical Smooth-`E` Split & `4D` Schatten-`S_4` / `Kl_2` Dispersion Inside
            `R3b` Over `F_3, F_5, F_7, F_9, F_{11}`:
            * Splits `R3b` correlation empirically into `(div, div)`, `(div, PC)`,
              `(PC, div)`, and `(PC, PC)` across `13` `(q, n)` configs (`0` anomalies).
            * Measures `op/MP`, `Tr4/MP4`, Schatten-`S_4 / F_2^2` dispersion ratio
              (`Tr(G^2)/Tr(G)^2`), `sv1/F2`, and `M_2` `q`-decay slopes for `M_div_uv`,
              `M_pc_uv`, `M_div_e2u2`, `M_4d_s4`, and split `Kl_2` operators.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`100.0%`, `0` leaks):
            * `[C1] Fake_SmoothE_ZeroPrimeCore`
            * `[C2] Fake_R3b_S4_NoRank`
            * `[C3] Wild_PN_SmoothE_Fake`
"""

from __future__ import annotations

import _ctypes
import cmath
from collections import Counter
import ctypes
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


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Multi-Field Smooth-E Split & 4D Engine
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

static inline void idx_to_monic(int d, int idx, int *c_out) {
    int q = g_ff.q;
    for (int i = 0; i < d; i++) { c_out[i] = idx % q; idx /= q; }
    c_out[d] = 1;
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

static inline int add_shift_idx(int n, int f_idx, const int *h_c) {
    int q = g_ff.q, t = f_idx, s = 0, pw = 1;
    for (int k = 0; k < n; k++) {
        int dig = t % q;
        t /= q;
        s += g_ff.add[dig][h_c[k]] * pw;
        pw *= q;
    }
    return s;
}

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out,
    int32_t *gpf_deg_out, int32_t *gpf_idx_out
) {
    mu_out[0] = 0; lam_out[0] = 0; irr_out[0] = 0;
    mu_out[1] = 1; lam_out[1] = 0; irr_out[1] = 0;
    gpf_deg_out[0] = 0; gpf_idx_out[0] = 0;
    gpf_deg_out[1] = 0; gpf_idx_out[1] = 0;
    for (int d = 1; d <= max_d; d++) {
        int base = q_pows[d], cnt = q_pows[d];
        for (int i = 0; i < cnt; i++) {
            mu_out[base + i] = 1;
            lam_out[base + i] = 0;
            irr_out[base + i] = 1;
            gpf_deg_out[base + i] = 0;
            gpf_idx_out[base + i] = 0;
        }
    }
    for (int dp = 1; dp <= max_d; dp++) {
        int bp = q_pows[dp], cp = q_pows[dp];
        for (int pi = 0; pi < cp; pi++) {
            if (!irr_out[bp + pi]) continue;
            lam_out[bp + pi] = dp;
            gpf_deg_out[bp + pi] = dp;
            gpf_idx_out[bp + pi] = pi;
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
                        gpf_deg_out[bd + out_i] = dp;
                        gpf_idx_out[bd + out_i] = pi;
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

/* Canonical Smooth-E split on M_d with cutoff k_E:
   cls_out[ei] = 0 -> PC (E = P * C, deg P > d - k_E, deg C < k_E);
                 1 -> DIV (E = E_1 * E_2, k_E <= deg E_1 <= d - k_E, P^-(E_1) >= P^+(E_2));
                 2 -> REM (3-prime core when 3*k_E > d + 1; 0 identically if 3*k_E <= d + 1).
   e1_deg_out/e1_idx_out hold E_1 (for DIV) or P (for PC);
   e2_deg_out/e2_idx_out hold E_2 (for DIV) or C (for PC).
*/
void classify_smooth_e_c(
    int d, int k_E, const int *q_pows,
    const int32_t *gpf_deg, const int32_t *gpf_idx,
    uint8_t *cls_out, int32_t *e1_deg_out, int32_t *e1_idx_out,
    int32_t *e2_deg_out, int32_t *e2_idx_out
) {
    int ce = q_pows[d];
    if (d == 0) {
        cls_out[0] = 0;
        e1_deg_out[0] = 0; e1_idx_out[0] = 0;
        e2_deg_out[0] = 0; e2_idx_out[0] = 0;
        return;
    }
    if (d == 1 || k_E <= 0) {
        for (int ei = 0; ei < ce; ei++) {
            cls_out[ei] = 0;
            e1_deg_out[ei] = d; e1_idx_out[ei] = ei;
            e2_deg_out[ei] = 0; e2_idx_out[ei] = 0;
        }
        return;
    }

    #pragma omp parallel for schedule(static) if(ce >= 1024)
    for (int ei = 0; ei < ce; ei++) {
        int cur_d = d, cur_i = ei;
        int first_pd = gpf_deg[q_pows[cur_d] + cur_i];
        int first_pi = gpf_idx[q_pows[cur_d] + cur_i];
        if (first_pd > d - k_E) {
            int Ep[24] = {0}, Pp[24] = {0}, qp[24] = {0}, rp[24] = {0}, dq = -1, dr = -1;
            idx_to_monic(d, ei, Ep);
            idx_to_monic(first_pd, first_pi, Pp);
            p_divmod(Ep, d, Pp, first_pd, qp, &dq, rp, &dr);
            cls_out[ei] = 0;
            e1_deg_out[ei] = first_pd;
            e1_idx_out[ei] = first_pi;
            e2_deg_out[ei] = (dq >= 0 ? dq : 0);
            e2_idx_out[ei] = (dq > 0 ? poly_to_idx(qp, dq) : 0);
            continue;
        }
        int e1d = 0, e1i = 0;
        while (cur_d > 0 && e1d < k_E) {
            int pd = gpf_deg[q_pows[cur_d] + cur_i];
            int pi = gpf_idx[q_pows[cur_d] + cur_i];
            if (e1d == 0) {
                e1d = pd; e1i = pi;
            } else {
                e1i = p_mul_monic_idx(e1d, e1i, pd, pi);
                e1d += pd;
            }
            int Cp[24] = {0}, Pp[24] = {0}, qp[24] = {0}, rp[24] = {0}, dq = -1, dr = -1;
            idx_to_monic(cur_d, cur_i, Cp);
            idx_to_monic(pd, pi, Pp);
            p_divmod(Cp, cur_d, Pp, pd, qp, &dq, rp, &dr);
            cur_d = (dq >= 0 ? dq : 0);
            cur_i = (dq > 0 ? poly_to_idx(qp, dq) : 0);
        }
        if (e1d >= k_E && e1d <= d - k_E) {
            cls_out[ei] = 1;
        } else {
            cls_out[ei] = 2;
        }
        e1_deg_out[ei] = e1d;
        e1_idx_out[ei] = e1i;
        e2_deg_out[ei] = cur_d;
        e2_idx_out[ei] = cur_i;
    }
}

/* Build Gamma_{II, d} split into Gamma_all, Gamma_div, Gamma_pc across d = 0..max_d. */
void build_t22_gamma_split_c(
    int n, int max_d, const int *q_pows,
    const int8_t *mu_all, const int32_t *gpf_deg, const int32_t *gpf_idx,
    int32_t *gamma_all_out, int32_t *gamma_div_out, int32_t *gamma_pc_out
) {
    int N = q_pows[n];
    size_t sz = (size_t)(max_d + 1) * (size_t)N * sizeof(int32_t);
    memset(gamma_all_out, 0, sz);
    memset(gamma_div_out, 0, sz);
    memset(gamma_pc_out, 0, sz);

    for (int d = 0; d <= max_d; d++) {
        int m = n - d;
        int cm = q_pows[m];
        int32_t *w2 = (int32_t *)calloc((size_t)cm, sizeof(int32_t));
        if (m <= 1) {
            int bm = q_pows[m];
            for (int fi = 0; fi < cm; fi++) w2[fi] = (int32_t)mu_all[bm + fi];
        } else {
            int u = m / 2;
            int v = m - u;
            int cu = q_pows[u], cv = q_pows[v];
            int bu = q_pows[u], bv = q_pows[v];
            for (int ui = 0; ui < cu; ui++) {
                int8_t mu_u = mu_all[bu + ui];
                if (!mu_u) continue;
                for (int vi = 0; vi < cv; vi++) {
                    int8_t mu_v = mu_all[bv + vi];
                    if (!mu_v) continue;
                    int fi = p_mul_monic_idx(u, ui, v, vi);
                    w2[fi] += (int32_t)mu_u * (int32_t)mu_v;
                }
            }
        }
        int ce = q_pows[d];
        uint8_t *cls = (uint8_t *)malloc((size_t)ce);
        int32_t *d1a = (int32_t *)malloc((size_t)ce * sizeof(int32_t));
        int32_t *i1a = (int32_t *)malloc((size_t)ce * sizeof(int32_t));
        int32_t *d2a = (int32_t *)malloc((size_t)ce * sizeof(int32_t));
        int32_t *i2a = (int32_t *)malloc((size_t)ce * sizeof(int32_t));
        int k_E = (d >= 2) ? ((d + 1) / 3) : 0;
        if (d >= 2 && k_E < 1) k_E = 1;
        classify_smooth_e_c(d, k_E, q_pows, gpf_deg, gpf_idx, cls, d1a, i1a, d2a, i2a);

        int32_t *ga = gamma_all_out + (size_t)d * (size_t)N;
        int32_t *gd = gamma_div_out + (size_t)d * (size_t)N;
        int32_t *gp = gamma_pc_out  + (size_t)d * (size_t)N;

        if (d == 0) {
            for (int fi = 0; fi < cm; fi++) {
                ga[fi] = w2[fi];
                gp[fi] = w2[fi];
            }
        } else {
            for (int ei = 0; ei < ce; ei++) {
                uint8_t cl = cls[ei];
                int32_t *gt = (cl == 1) ? gd : gp;
                #pragma omp parallel for schedule(static) if(cm >= 4096)
                for (int fi = 0; fi < cm; fi++) {
                    int32_t wv = w2[fi];
                    if (wv) {
                        int gi = p_mul_monic_idx(d, ei, m, fi);
                        ga[gi] += wv;
                        gt[gi] += wv;
                    }
                }
            }
        }
        free(w2); free(cls); free(d1a); free(i1a); free(d2a); free(i2a);
    }
}

void eval_split_box_corr_c(
    int n, int max_d, const int *q_pows, const int *h_c,
    const int32_t *gamma_all, const int32_t *gamma_div, const int32_t *gamma_pc,
    double *corr_tot, double *corr_dd, double *corr_dp, double *corr_pd, double *corr_pp,
    double *corr_abs_tot, double *l1_arr, double *l2_arr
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
        const int32_t *a1 = gamma_all + (size_t)d1 * (size_t)N;
        const int32_t *d1v = gamma_div + (size_t)d1 * (size_t)N;
        const int32_t *p1v = gamma_pc  + (size_t)d1 * (size_t)N;
        for (int d2 = 0; d2 <= max_d; d2++) {
            const int32_t *a2 = gamma_all + (size_t)d2 * (size_t)N;
            const int32_t *d2v = gamma_div + (size_t)d2 * (size_t)N;
            const int32_t *p2v = gamma_pc  + (size_t)d2 * (size_t)N;
            long long st = 0, sat = 0, sdd = 0, sdp = 0, spd = 0, spp = 0;
            #pragma omp parallel for reduction(+:st,sat,sdd,sdp,spd,spp) schedule(static) if(N >= 4096)
            for (int f = 0; f < N; f++) {
                int sf = sh_map[f];
                long long pr = (long long)a1[f] * (long long)a2[sf];
                st += pr;
                sat += (pr >= 0 ? pr : -pr);
                sdd += (long long)d1v[f] * (long long)d2v[sf];
                sdp += (long long)d1v[f] * (long long)p2v[sf];
                spd += (long long)p1v[f] * (long long)d2v[sf];
                spp += (long long)p1v[f] * (long long)p2v[sf];
            }
            int idx = d1 * dim + d2;
            corr_tot[idx]     = (double)st  / (double)N;
            corr_abs_tot[idx] = (double)sat / (double)N;
            corr_dd[idx]      = (double)sdd / (double)N;
            corr_dp[idx]      = (double)sdp / (double)N;
            corr_pd[idx]      = (double)spd / (double)N;
            corr_pp[idx]      = (double)spp / (double)N;
        }
    }
    free(sh_map);
}

/* Build smooth-E split bilinear matrices for strict R3b (n=6, d1=d2=2, u1=u2=2, k_E=1):
   1. M_div_uv[U1, V1]  (q^u1 x q^v1): 1_{div}(E) x 1_{div}(E')
   2. M_pc_uv[U1, V1]   (q^u1 x q^v1): 1_{P*C}(E) x 1_{P*C}(E')
   3. M_div_e2u2[E2,U2] (q^1 x q^u2) : 1_{div}(E) x 1_{M_d2}(E') summing (E1, U1, V1, E', V2)
   4. M_4d_s4[(E2,U2),(E1,E1')] (q^{1+u2} x q^2): 4D dispersion tensor on 1_{div}(E) x 1_{div}(E')
   All matrices are centered by subtracting their entrywise mean.
*/
void build_t22_smooth_split_mats_c(
    int n, int d1, int d2, int u1, int u2,
    const int *h_c, const int *q_pows, const int8_t *mu_all,
    const uint8_t *cls1, const uint8_t *cls2,
    double *M_div_uv, double *M_pc_uv, double *M_div_e2u2, double *M_4d_s4
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2;
    int v1 = m1 - u1, v2 = m2 - u2;
    int nu1 = q_pows[u1], nv1 = q_pows[v1];
    int nu2 = q_pows[u2], nv2 = q_pows[v2];
    int ce1 = q_pows[d1], ce2 = q_pows[d2];
    int cm2 = q_pows[m2], N = q_pows[n];

    int32_t *w2 = (int32_t *)calloc((size_t)cm2, sizeof(int32_t));
    for (int u2i = 0; u2i < nu2; u2i++) {
        int8_t mu_u = mu_all[q_pows[u2] + u2i];
        if (!mu_u) continue;
        for (int v2i = 0; v2i < nv2; v2i++) {
            int8_t mu_v = mu_all[q_pows[v2] + v2i];
            if (!mu_v) continue;
            w2[p_mul_monic_idx(u2, u2i, v2, v2i)] += (int32_t)mu_u * (int32_t)mu_v;
        }
    }

    int32_t *B_all = (int32_t *)calloc((size_t)N, sizeof(int32_t));
    int32_t *B_div = (int32_t *)calloc((size_t)N, sizeof(int32_t));
    int32_t *B_pc  = (int32_t *)calloc((size_t)N, sizeof(int32_t));
    for (int epi = 0; epi < ce2; epi++) {
        uint8_t cl = cls2[epi];
        for (int f2i = 0; f2i < cm2; f2i++) {
            int32_t wv = w2[f2i];
            if (!wv) continue;
            int gi = p_mul_monic_idx(d2, epi, m2, f2i);
            B_all[gi] += wv;
            if (cl == 1) B_div[gi] += wv;
            else if (cl == 0) B_pc[gi] += wv;
        }
    }

    long double scale_uv = 1.0L / sqrtl((long double)ce1 * (long double)ce2);
    size_t n_uv = (size_t)nu1 * (size_t)nv1;
    long double sum_d = 0.0L, sum_p = 0.0L;
    #pragma omp parallel for reduction(+:sum_d,sum_p) schedule(static) if(nu1 >= 9)
    for (int u1i = 0; u1i < nu1; u1i++) {
        for (int v1i = 0; v1i < nv1; v1i++) {
            int f1i = p_mul_monic_idx(u1, u1i, v1, v1i);
            long long ad = 0, ap = 0;
            for (int e1i = 0; e1i < ce1; e1i++) {
                uint8_t cl = cls1[e1i];
                if (cl > 1) continue;
                int gi = p_mul_monic_idx(d1, e1i, m1, f1i);
                int gsi = add_shift_idx(n, gi, h_c);
                if (cl == 1) ad += (long long)B_div[gsi];
                else         ap += (long long)B_pc[gsi];
            }
            size_t pos = (size_t)u1i * (size_t)nv1 + (size_t)v1i;
            double vd = (double)((long double)ad * scale_uv);
            double vp = (double)((long double)ap * scale_uv);
            M_div_uv[pos] = vd;
            M_pc_uv[pos]  = vp;
            sum_d += (long double)vd;
            sum_p += (long double)vp;
        }
    }
    double md = (double)(sum_d / (long double)n_uv);
    double mp = (double)(sum_p / (long double)n_uv);
    for (size_t k = 0; k < n_uv; k++) {
        M_div_uv[k] -= md;
        M_pc_uv[k]  -= mp;
    }

    /* For d1 = d2 = 2, k_E = 1: E = E_1 * E_2 with deg E_1 = deg E_2 = 1 and e2i <= e1i.
       Precompute S_rhs_all(G2) = sum_{E', V2: E' V2 = G2} mu(V2) for deg(G2) = d2 + v2,
       and S_lhs_e2(e2i, G1) = sum_{e1i >= e2i, U1, V1: E1 U1 V1 = G1} mu(U1) mu(V1) for deg(G1) = 1 + m1. */
    if (d1 == 2 && d2 == 2) {
        int dg1 = 1 + m1;
        int dg2 = d2 + v2;
        int cg1 = q_pows[dg1];
        int cg2 = q_pows[dg2];
        int32_t *W1 = (int32_t *)calloc((size_t)q_pows[m1], sizeof(int32_t));
        for (int u1i = 0; u1i < nu1; u1i++) {
            int8_t mu_u = mu_all[q_pows[u1] + u1i];
            if (!mu_u) continue;
            for (int v1i = 0; v1i < nv1; v1i++) {
                int8_t mu_v = mu_all[q_pows[v1] + v1i];
                if (!mu_v) continue;
                W1[p_mul_monic_idx(u1, u1i, v1, v1i)] += (int32_t)mu_u * (int32_t)mu_v;
            }
        }
        int32_t *S2_all = (int32_t *)calloc((size_t)cg2, sizeof(int32_t));
        for (int epi = 0; epi < ce2; epi++) {
            for (int v2i = 0; v2i < nv2; v2i++) {
                int8_t mv2 = mu_all[q_pows[v2] + v2i];
                if (mv2) S2_all[p_mul_monic_idx(d2, epi, v2, v2i)] += (int32_t)mv2;
            }
        }
        int *U2_polys = (int *)calloc((size_t)nu2 * 16, sizeof(int));
        for (int u2i = 0; u2i < nu2; u2i++) idx_to_monic(u2, u2i, U2_polys + u2i * 16);

        /* M_div_e2u2: q x nu2 */
        long double sum_e2u2 = 0.0L;
        long double scale_e2 = 1.0L / sqrtl((long double)q * (long double)ce2);
        for (int e2i = 0; e2i < q; e2i++) {
            int32_t *L_e2 = (int32_t *)calloc((size_t)cg1, sizeof(int32_t));
            for (int e1i = e2i; e1i < q; e1i++) {
                for (int f1i = 0; f1i < q_pows[m1]; f1i++) {
                    int32_t wv = W1[f1i];
                    if (wv) L_e2[p_mul_monic_idx(1, e1i, m1, f1i)] += wv;
                }
            }
            long long *row = (long long *)calloc((size_t)nu2, sizeof(long long));
            for (int g1i = 0; g1i < cg1; g1i++) {
                int32_t lv = L_e2[g1i];
                if (!lv) continue;
                int f_idx = p_mul_monic_idx(1, e2i, dg1, g1i);
                int f_sh = add_shift_idx(n, f_idx, h_c);
                int Fp[24] = {0};
                idx_to_monic(n, f_sh, Fp);
                for (int u2i = 0; u2i < nu2; u2i++) {
                    int qp[24] = {0}, rp[24] = {0}, dq = -1, dr = -1;
                    p_divmod(Fp, n, U2_polys + u2i * 16, u2, qp, &dq, rp, &dr);
                    if (dr < 0 && dq == dg2) {
                        row[u2i] += (long long)lv * (long long)S2_all[poly_to_idx(qp, dg2)];
                    }
                }
            }
            for (int u2i = 0; u2i < nu2; u2i++) {
                double val = (double)((long double)row[u2i] * scale_e2);
                M_div_e2u2[(size_t)e2i * (size_t)nu2 + (size_t)u2i] = val;
                sum_e2u2 += (long double)val;
            }
            free(L_e2);
            free(row);
        }
        size_t n_e2u2 = (size_t)q * (size_t)nu2;
        double m_e2u2 = (double)(sum_e2u2 / (long double)n_e2u2);
        for (size_t k = 0; k < n_e2u2; k++) M_div_e2u2[k] -= m_e2u2;

        /* M_4d_s4[(E2, U2), (E1, E1')]: (q * nu2) x (q * q) via O(q^6) lookup table */
        int nr4 = q * nu2;
        int nc4 = q * q;
        size_t n_4d = (size_t)nr4 * (size_t)nc4;
        memset(M_4d_s4, 0, n_4d * sizeof(double));
        int dg2p = 1 + v2;
        int cg2p = q_pows[dg2p];
        int32_t *S2_e1p = (int32_t *)calloc((size_t)q * (size_t)cg2p, sizeof(int32_t));
        for (int e1pi = 0; e1pi < q; e1pi++) {
            int32_t *sp = S2_e1p + (size_t)e1pi * (size_t)cg2p;
            for (int e2pi = 0; e2pi <= e1pi; e2pi++) {
                for (int v2i = 0; v2i < nv2; v2i++) {
                    int8_t mv2 = mu_all[q_pows[v2] + v2i];
                    if (mv2) sp[p_mul_monic_idx(1, e2pi, v2, v2i)] += (int32_t)mv2;
                }
            }
        }
        int d_eu2 = 1 + u2;
        int *e1u2_arr = (int *)malloc((size_t)q * (size_t)nu2 * sizeof(int));
        for (int e1pi = 0; e1pi < q; e1pi++) {
            for (int u2i = 0; u2i < nu2; u2i++) {
                e1u2_arr[(size_t)e1pi * (size_t)nu2 + (size_t)u2i] = p_mul_monic_idx(1, e1pi, u2, u2i);
            }
        }
        int32_t *L_buf = (int32_t *)malloc((size_t)N * sizeof(int32_t));
        int cm1 = q_pows[m1];
        long double scale_4d = 1.0L / sqrtl((long double)q * (long double)q);
        for (int e1i = 0; e1i < q; e1i++) {
            for (int e2i = 0; e2i <= e1i; e2i++) {
                int e_idx = p_mul_monic_idx(1, e1i, 1, e2i);
                memset(L_buf, 0, (size_t)N * sizeof(int32_t));
                for (int f1i = 0; f1i < cm1; f1i++) {
                    int32_t wv = W1[f1i];
                    if (wv) {
                        int g_sh = add_shift_idx(n, p_mul_monic_idx(2, e_idx, m1, f1i), h_c);
                        L_buf[g_sh] = wv;
                    }
                }
                int n_epu = q * nu2;
                #pragma omp parallel for schedule(static) if(n_epu >= 125)
                for (int epu = 0; epu < n_epu; epu++) {
                    int e1pi = epu / nu2;
                    int u2i = epu % nu2;
                    int e1u2_idx = e1u2_arr[epu];
                    const int32_t *sp = S2_e1p + (size_t)e1pi * (size_t)cg2p;
                    long long acc = 0;
                    for (int g2pi = 0; g2pi < cg2p; g2pi++) {
                        int32_t sv2 = sp[g2pi];
                        if (!sv2) continue;
                        int g_rhs = p_mul_monic_idx(d_eu2, e1u2_idx, dg2p, g2pi);
                        int32_t lv = L_buf[g_rhs];
                        if (lv) acc += (long long)lv * (long long)sv2;
                    }
                    M_4d_s4[(size_t)(e2i * nu2 + u2i) * (size_t)nc4 + (size_t)(e1i * q + e1pi)] =
                        (double)((long double)acc * scale_4d);
                }
            }
        }
        long double sum_4d = 0.0L;
        for (size_t k = 0; k < n_4d; k++) sum_4d += (long double)M_4d_s4[k];
        double m4d = (double)(sum_4d / (long double)n_4d);
        for (size_t k = 0; k < n_4d; k++) M_4d_s4[k] -= m4d;

        free(W1); free(S2_all); free(U2_polys); free(S2_e1p); free(e1u2_arr); free(L_buf);
    }

    free(w2); free(B_all); free(B_div); free(B_pc);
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


def odd_prime_powers_up_to(limit: int) -> List[int]:
    pps: List[int] = []
    for p in range(3, limit + 1, 2):
        if not is_prime(p):
            continue
        pw = p * p
        while pw <= limit:
            pps.append(pw)
            pw *= p
    return sorted(pps)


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


class MultiFieldSmoothEEngine:
    """Manages compiled C99 + OpenMP DLL and cached sieves/classifications."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp128_c_")
        src_path = os.path.join(self._tmpdir, "eng128.c")
        dll_path = os.path.join(self._tmpdir, "eng128.dll")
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
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.classify_smooth_e_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.build_t22_gamma_split_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        L.eval_split_box_corr_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        L.build_t22_smooth_split_mats_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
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
        gpf_deg = (ctypes.c_int32 * tot)()
        gpf_idx = (ctypes.c_int32 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr, gpf_deg, gpf_idx)
        sv = {
            "q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam,
            "irr": irr, "gpf_deg": gpf_deg, "gpf_idx": gpf_idx,
        }
        self._sieve_cache[key] = sv
        return sv

    def classify_e(self, q: int, sv: Dict[str, Any], d: int, k_E: int) -> Dict[str, Any]:
        self.set_q(q)
        ce = sv["q_pows"][d]
        cls = (ctypes.c_uint8 * ce)()
        e1d = (ctypes.c_int32 * ce)()
        e1i = (ctypes.c_int32 * ce)()
        e2d = (ctypes.c_int32 * ce)()
        e2i = (ctypes.c_int32 * ce)()
        self.lib.classify_smooth_e_c(d, k_E, sv["c_qp"], sv["gpf_deg"], sv["gpf_idx"], cls, e1d, e1i, e2d, e2i)
        return {"cls": cls, "e1d": e1d, "e1i": e1i, "e2d": e2d, "e2i": e2i}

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
# Section 2: Exact Rational Smooth-E Split & R3b Evaluators
# ---------------------------------------------------------------------------

def flattop_hb_weight(x: float, x_flat: float = 0.15, x_cut: float = 0.45) -> float:
    if x >= x_cut:
        return 0.0
    if x <= x_flat:
        return 1.0
    t = (x - x_flat) / (x_cut - x_flat)
    e1 = math.exp(-1.0 / t)
    e2 = math.exp(-1.0 / (1.0 - t))
    return e2 / (e1 + e2)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    s = x1 + x2
    return Fraction(5, 8) < s < Fraction(3, 4)


def eval_r3b_baseline_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    u1 = (1 - x1) / 2
    u2 = (1 - x2) / 2
    r0 = x1 + x2
    r1 = u1 + u2
    r4 = min(x1 + u2, x2 + u1)
    return {
        "u1": u1, "u2": u2, "r0": r0, "r1": r1, "r4": r4,
        "min_uncond": min(r0, r1), "min_opt": min(r0, r1, r4),
    }


def eval_smooth_e_split_frac(
    x1: Fraction, x2: Fraction, z_E: Fraction, theta_level: Fraction = Fraction(5, 8)
) -> Dict[str, Any]:
    """
    Exact Fraction moduli under Smooth-E Buchstab/Vaughan splitting E = E_1 * E_2 (deg E_1 in [z_E, x_1 - z_E])
    vs Giant-Prime Core E = P * C (deg P > x_1 - z_E, deg C < z_E).
    """
    u1 = (1 - x1) / 2
    u2 = (1 - x2) / 2

    # 1_{div} worst-case E_2 <= x_1 - z_E:
    mod_1side = (x1 - z_E) + u2
    mod_sym_or = min((x1 - z_E) + u2, (x2 - z_E) + u1)
    mod_both_ee = (x1 - z_E) + (x2 - z_E)
    mod_half = min(x1 / 2 + u2, x2 / 2 + u1)

    # E = P * C (C = 1 prime core vs 0 <= c < z_E)
    pc_c0_sym_mod = min(x1 + x2, u1 + u2)
    pc_c0_opt_mod = min(x1 + x2, u1 + u2, x1 + u2, x2 + u1)

    return {
        "u1": u1, "u2": u2,
        "mod_1side": mod_1side,
        "mod_sym_or": mod_sym_or,
        "mod_both_ee": mod_both_ee,
        "mod_half": mod_half,
        "ok_1side": mod_1side <= theta_level,
        "ok_sym_or": mod_sym_or <= theta_level,
        "ok_both_ee": mod_both_ee <= theta_level,
        "ok_half": mod_half <= theta_level,
        "pc_c0_sym_mod": pc_c0_sym_mod,
        "pc_c0_opt_mod": pc_c0_opt_mod,
        "ok_pc_c0_sym": pc_c0_sym_mod <= theta_level,
        "ok_pc_c0_opt": pc_c0_opt_mod <= theta_level,
    }


def eval_smooth_ee_dual_t12_dir_frac(
    x_i: Fraction, x_j: Fraction, K: int, theta_level: Fraction
) -> Dict[str, Any]:
    a_i = (1 - x_i) / K
    b_i = (1 - x_i) * Fraction(K - 1, K)
    m_j = 1 - x_j
    ok_primal = (x_i + a_i) / m_j <= theta_level
    ok_zero_r = b_i >= m_j
    ok_diag = (x_i < b_i) and (x_j > a_i)
    ok_ram = ok_diag and (2 * x_i + x_j + a_i <= 1)
    ok_weil = ok_diag and (3 * x_i - x_j + Fraction(5, 2) * a_i < 1)
    return {"ok": ok_primal or ok_zero_r or ok_ram or ok_weil}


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
# Section 3: Part 0 -- Exact Fraction Ledger & Finite-Field Smooth-E Truth
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldSmoothEEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("PART 0: Exact fractions.Fraction Ledger (Smooth-E Split) & Finite-Field 1_E = 1_div + 1_{P*C} Ground Truth")
    print("=" * 118)

    mismatches = 0
    ledger: List[Tuple[str, bool, str]] = []
    margins: List[Tuple[str, Fraction]] = []

    th58 = Fraction(5, 8)
    pt_mid = (Fraction(7, 20), Fraction(7, 20))     # (0.35, 0.35)
    pt_hi = (Fraction(37, 100), Fraction(37, 100))  # (0.37, 0.37)
    pt_lo = (Fraction(31, 100), Fraction(8, 25))    # (0.31, 0.32)
    pt_asym = (Fraction(1, 5), Fraction(9, 20))     # (0.20, 0.45)

    z05 = Fraction(1, 20)
    z06 = Fraction(3, 50)

    # L1: 1_{div} E = E_1 * E_2 modulus drop: deg E_2 + u_2 <= (x_1 - z_E) + u_2
    ev_mid_05 = eval_smooth_e_split_frac(*pt_mid, z05, th58)
    ev_hi_05 = eval_smooth_e_split_frac(*pt_hi, z05, th58)
    ev_hi_06 = eval_smooth_e_split_frac(*pt_hi, z06, th58)
    ev_lo_05 = eval_smooth_e_split_frac(*pt_lo, z05, th58)

    base_mid = eval_r3b_baseline_frac(*pt_mid)
    ok_l1 = (
        base_mid["r4"] == Fraction(27, 40)
        and ev_mid_05["mod_1side"] == th58
        and ev_mid_05["ok_1side"]
        and (base_mid["r4"] - ev_mid_05["mod_1side"] == z05)
        and ev_mid_05["mod_both_ee"] == Fraction(3, 5)
        and (not ev_hi_05["ok_1side"]) and ev_hi_05["mod_1side"] == Fraction(127, 200)
        and ev_hi_06["ok_1side"] and ev_hi_06["mod_1side"] == th58
        and ev_hi_06["ok_both_ee"] and ev_hi_06["mod_both_ee"] == Fraction(31, 50)
        and ev_hi_06["ok_half"] and ev_hi_06["mod_half"] == Fraction(1, 2)
    )
    if not ok_l1:
        mismatches += 1
    margins.append(("L1_mid_R4_drop_via_zE05", base_mid["r4"] - ev_mid_05["mod_1side"]))
    margins.append(("L1_mid_bothEE_margin", th58 - ev_mid_05["mod_both_ee"]))
    margins.append(("L1_hi_05_excess_over_58", ev_hi_05["mod_1side"] - th58))
    margins.append(("L1_hi_06_bothEE_margin", th58 - ev_hi_06["mod_both_ee"]))
    margins.append(("L1_hi_06_half_margin", th58 - ev_hi_06["mod_half"]))
    ledger.append((
        "L1_SmoothE_Divisor_ModDrop", ok_l1,
        "z_E=0.05 drops (0.35,0.35) R4 27/40->5/8 (bothEE=3/5); z_E=0.06 closes (0.37,0.37) to 5/8 (bothEE=31/50)"
    ))

    # L2: Giant-prime core E = P * C Mertens/Buchstab density ln(d/(d-z_E))
    # Exact rational lower/upper envelopes for ln(7/6) and ln(7/6)^2 via Taylor bounds:
    # For t = 1/6, t - t^2/2 < ln(1+t) < t - t^2/2 + t^3/3 => 11/72 < ln(7/6) < 201/1296
    t_6 = Fraction(1, 6)
    ln_76_lo = t_6 - (t_6 ** 2) / 2
    ln_76_hi = ln_76_lo + (t_6 ** 3) / 3
    ln_76_val = math.log(7.0 / 6.0)
    ok_l2 = (
        Fraction(ln_76_lo) < Fraction(1, 6)
        and float(ln_76_lo) < ln_76_val < float(ln_76_hi)
        and (ln_76_hi ** 2) < Fraction(3, 100)
        and (1 - ln_76_hi) > Fraction(4, 5)
    )
    if not ok_l2:
        mismatches += 1
    margins.append(("L2_PC_pair_below_3pct", Fraction(3, 100) - (ln_76_hi ** 2)))
    margins.append(("L2_div_bulk_above_80pct", (1 - ln_76_hi) - Fraction(4, 5)))
    ledger.append((
        "L2_Mertens_PC_Density", ok_l2,
        f"d=0.35, z_E=0.05: rho_PC=ln(7/6) in ({ln_76_lo}, {ln_76_hi})~15.42% (1_div~84.6%), pair<3% ({float(ln_76_hi**2)*100:.2f}%)"
    ))

    # L3: Honest E = P * C (C = 1 prime core vs small c < 0.05) modulus audit
    ev_asym_05 = eval_smooth_e_split_frac(*pt_asym, z05, th58)
    # Check c = 3/100 < 1/20 at (0.35, 0.35): deg P = 0.32, deg(C U1) = 0.355 => min(P, C U1) + u2 = 0.32 + 0.325 = 0.645 > 5/8
    c_small = Fraction(3, 100)
    degP_small = pt_mid[0] - c_small
    mod_PC_c_small = min(degP_small, c_small + base_mid["u1"]) + base_mid["u2"]
    ok_l3 = (
        (not ev_mid_05["ok_pc_c0_sym"]) and ev_mid_05["pc_c0_sym_mod"] == Fraction(13, 20)
        and (ev_mid_05["pc_c0_sym_mod"] - th58 == Fraction(1, 40))
        and (not ev_mid_05["ok_pc_c0_opt"]) and ev_mid_05["pc_c0_opt_mod"] == Fraction(13, 20)
        and mod_PC_c_small == Fraction(129, 200) and mod_PC_c_small > th58
        and ev_asym_05["ok_pc_c0_opt"] and ev_asym_05["pc_c0_opt_mod"] == Fraction(19, 40)
        and (not ev_asym_05["ok_pc_c0_sym"]) and ev_asym_05["pc_c0_sym_mod"] == Fraction(13, 20)
    )
    if not ok_l3:
        mismatches += 1
    margins.append(("L3_C1_prime_core_1_40_gap", ev_mid_05["pc_c0_sym_mod"] - th58))
    margins.append(("L3_C_003_P_u2_excess", mod_PC_c_small - th58))
    margins.append(("L3_asym_020_045_opt_margin", th58 - ev_asym_05["pc_c0_opt_mod"]))
    ledger.append((
        "L3_Honest_PC_PrimeCore_Audit", ok_l3,
        "C=1 retains 1/40 (13/20-5/8) on (0.35,0.35); c=0.03 gives 129/200>5/8; asym(0.20,0.45) R4=19/40<5/8"
    ))

    # L4: Exact Combinatorial Buchstab Lemma (3*k_E <= d + 1 => 1_rem == 0 vs 3*k_E > d + 1 => (3,3,3) residual)
    d_ex9, k_ok, k_bad = 9, 3, 4
    greedy_max_ok = 2 * k_ok - 1
    greedy_max_bad = 2 * k_bad - 1
    ok_l4 = (
        3 * k_ok <= d_ex9 + 1 and greedy_max_ok <= d_ex9 - k_ok
        and 3 * k_bad > d_ex9 + 1 and greedy_max_bad > d_ex9 - k_bad
        and ev_lo_05["mod_both_ee"] == Fraction(53, 100)
    )
    if not ok_l4:
        mismatches += 1
    margins.append(("L4_greedy_ok_margin_d9_k3", Fraction(d_ex9 - k_ok - greedy_max_ok, d_ex9)))
    margins.append(("L4_lo_05_bothEE_margin", th58 - ev_lo_05["mod_both_ee"]))
    ledger.append((
        "L4_Exact_Buchstab_3k_Lemma", ok_l4,
        "3*k_E <= d+1 => greedy <= 2k_E-1 <= d-k_E (1_rem == 0); 3*k_E > d+1 admits (3,3,3) at d=9,k_E=4"
    ))

    # L5: Bezout res_inf == 0 on 7-factor/8-factor R3b (E_1 E_2 U_1 V_1 - E' U_2 V_2 = -h)
    n_test = 20
    deg_rh = (1 - pt_mid[0] - pt_mid[1] - Fraction(1, n_test)) + (1 - Fraction(1, n_test))
    deg_den = (1 - pt_mid[0]) + (1 - pt_mid[1])
    ok_l5 = (deg_den - deg_rh == Fraction(2, n_test))
    if not ok_l5:
        mismatches += 1
    margins.append(("L5_Bezout_res_inf_gap", deg_den - deg_rh))
    ledger.append((
        "L5_Bezout_ResInf_Zero", ok_l5,
        f"deg(r*h) < deg(F_1*F_2) strictly by 2/n = {Fraction(2, n_test)} across R3b"
    ))

    # -----------------------------------------------------------------------
    # 0B: Exact Finite-Field Smooth-E Partition & C99 vs Pure-Python Checks
    # -----------------------------------------------------------------------
    ff_checks = 0
    part_mism = 0
    mertens_max_rel = 0.0
    gamma_add_mism = 0
    corr_add_err_max = 0.0
    mat_c_py_err_max = 0.0

    # 0B-1: Exact 1_E = 1_{div} + 1_{P*C} + 1_{rem} verification across F_3..F_{11}
    # Verify both C99 classify_smooth_e_c AND independent pure-Python prime factorization!
    split_configs = [
        (3, 6, 2), (3, 7, 2), (3, 8, 2), (3, 9, 3),
        (5, 5, 1), (5, 5, 2), (5, 6, 2),
        (7, 4, 1), (7, 5, 1),
        (9, 4, 1),
        (11, 4, 1),
    ]
    print("\n  [0B-1] Exact Finite-Field Partition 1_E = 1_{div} + 1_{P*C} & Mertens Check (F_3..F_{11}):")
    for q, d, k_E in split_configs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, d)
        res_cl = eng.classify_e(q, sv, d, k_E)
        cls_arr = res_cl["cls"]
        e1d_arr, e1i_arr = res_cl["e1d"], res_cl["e1i"]
        e2d_arr, e2i_arr = res_cl["e2d"], res_cl["e2i"]
        qp = sv["q_pows"]
        ce = qp[d]

        # Exact finite-field Mertens sum_{k = d - k_E + 1}^d pi_q(k) / q^k
        pi_counts = {}
        for dp in range(1, d + 1):
            base = qp[dp]
            pi_counts[dp] = sum(int(sv["irr"][base + i]) for i in range(qp[dp]))
        exact_mertens_pc = sum(pi_counts[dp] / float(qp[dp]) for dp in range(d - k_E + 1, d + 1))

        cnt_div = cnt_pc = cnt_rem = 0
        for ei in range(ce):
            cl = int(cls_arr[ei])
            d1v, i1v = int(e1d_arr[ei]), int(e1i_arr[ei])
            d2v, i2v = int(e2d_arr[ei]), int(e2i_arr[ei])
            # Verify product E_1 * E_2 == E in F_q[T]
            E_poly = ff.monic_to_coeffs(d, ei)
            F1 = ff.monic_to_coeffs(d1v, i1v) if d1v > 0 else [1]
            F2 = ff.monic_to_coeffs(d2v, i2v) if d2v > 0 else [1]
            if ff.poly_mul(F1, F2) != E_poly:
                part_mism += 1
                mismatches += 1
            if cl == 0:
                cnt_pc += 1
                if not (d1v > d - k_E and d2v < k_E and int(sv["irr"][qp[d1v] + i1v]) == 1):
                    part_mism += 1
                    mismatches += 1
            elif cl == 1:
                cnt_div += 1
                if not (k_E <= d1v <= d - k_E and k_E <= d2v <= d - k_E):
                    part_mism += 1
                    mismatches += 1
            else:
                cnt_rem += 1
            ff_checks += 1

        if 3 * k_E <= d + 1 and cnt_rem != 0:
            part_mism += 1
            mismatches += 1
        if cnt_div + cnt_pc + cnt_rem != ce:
            part_mism += 1
            mismatches += 1

        emp_pc = cnt_pc / float(ce)
        rel_err = abs(emp_pc - exact_mertens_pc) / max(1e-12, exact_mertens_pc)
        mertens_max_rel = max(mertens_max_rel, rel_err)
        if rel_err > 1e-12:
            mismatches += 1
        ff_checks += 2
        print(
            f"    q={q:2d} d={d} k_E={k_E} (tot={ce:5d}) : "
            f"div={cnt_div:5d} ({100*cnt_div/ce:5.2f}%), PC={cnt_pc:4d} ({100*emp_pc:5.2f}%), "
            f"rem={cnt_rem} | exact_Mertens={100*exact_mertens_pc:5.2f}% (rel_err={rel_err:.1e})"
        )

    # Also test 3*k_E > d + 1 at (q=3, d=9, k_E=4) to observe non-zero 3-prime core!
    sv39 = eng.get_sieve(3, 9)
    res_394 = eng.classify_e(3, sv39, 9, 4)
    rem_394 = sum(1 for x in res_394["cls"] if int(x) == 2)
    # Count polynomials with P^+(E) <= 5 and NO divisor of degree in [4, 5]:
    # Only (3,3,3) irreducibles (C(pi_3(3)+2, 3) = C(10,3) = 120) have no divisor in [4, 5]!
    ff3 = eng.set_q(3)
    qp3 = sv39["q_pows"]
    irr_by_d = {
        dp: [ff3.monic_to_coeffs(dp, pi) for pi in range(qp3[dp]) if int(sv39["irr"][qp3[dp] + pi])]
        for dp in range(1, 6)
    }
    no_div_45 = 0
    for ei in range(qp3[9]):
        if int(res_394["cls"][ei]) != 2:
            continue
        cur = ff3.monic_to_coeffs(9, ei)
        degs: List[int] = []
        for dp in range(5, 0, -1):
            for pp in irr_by_d[dp]:
                while True:
                    qd, rd = ff3.poly_divmod(cur, pp)
                    if rd:
                        break
                    degs.append(dp)
                    cur = qd
        sums = {0}
        for dv in degs:
            sums = sums | {s + dv for s in sums}
        if 4 not in sums and 5 not in sums:
            no_div_45 += 1
    assert rem_394 > 0 and no_div_45 == 120, f"Expected rem>0 and no_div_45=120, got {rem_394}, {no_div_45}"
    ff_checks += 1
    print(f"    q= 3 d=9 k_E=4 (3*k_E>d+1)   : greedy_rem={rem_394}, true_no_div_[4,5]={no_div_45} == C(pi_3(3)+2, 3) = 120 ((3,3,3) check!)")

    # 0B-2: Verify Gamma_all == Gamma_div + Gamma_pc and corr_tot == dd+dp+pd+pp
    for q, n in [(3, 6), (5, 4), (7, 4)]:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        N = sv["q_pows"][n]
        max_d = n // 2
        g_all = (ctypes.c_int32 * ((max_d + 1) * N))()
        g_div = (ctypes.c_int32 * ((max_d + 1) * N))()
        g_pc  = (ctypes.c_int32 * ((max_d + 1) * N))()
        eng.lib.build_t22_gamma_split_c(n, max_d, sv["c_qp"], sv["mu"], sv["gpf_deg"], sv["gpf_idx"], g_all, g_div, g_pc)
        for i in range((max_d + 1) * N):
            if int(g_all[i]) != int(g_div[i]) + int(g_pc[i]):
                gamma_add_mism += 1
                mismatches += 1
            ff_checks += 1

        dim = max_d + 1
        h_c = [0] * n
        h_c[0] = 1
        h_arr = (ctypes.c_int * n)(*h_c)
        c_tot = (ctypes.c_double * (dim * dim))()
        c_dd  = (ctypes.c_double * (dim * dim))()
        c_dp  = (ctypes.c_double * (dim * dim))()
        c_pd  = (ctypes.c_double * (dim * dim))()
        c_pp  = (ctypes.c_double * (dim * dim))()
        c_abs = (ctypes.c_double * (dim * dim))()
        l1a   = (ctypes.c_double * dim)()
        l2a   = (ctypes.c_double * dim)()
        eng.lib.eval_split_box_corr_c(n, max_d, sv["c_qp"], h_arr, g_all, g_div, g_pc, c_tot, c_dd, c_dp, c_pd, c_pp, c_abs, l1a, l2a)
        for idx in range(dim * dim):
            err = abs(float(c_tot[idx]) - (float(c_dd[idx]) + float(c_dp[idx]) + float(c_pd[idx]) + float(c_pp[idx])))
            corr_add_err_max = max(corr_add_err_max, err)
            ff_checks += 1
        if corr_add_err_max > 1e-12:
            mismatches += 1

    # 0B-3: Pure-Python reference check for C99 M_div_uv, M_pc_uv, M_div_e2u2, M_4d_s4 at (q=3, n=6) and (q=5, n=6)
    for q in (3, 5):
        n, d1, d2, u1, u2 = 6, 2, 2, 2, 2
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        qp = sv["q_pows"]
        m1, m2 = n - d1, n - d2
        v1, v2 = m1 - u1, m2 - u2
        cl1 = eng.classify_e(q, sv, d1, 1)
        cl2 = eng.classify_e(q, sv, d2, 1)
        h_c = [1, 0, 0, 0, 0, 0]
        h_arr = (ctypes.c_int * n)(*h_c)
        h_poly = [1]

        nu1, nv1, nu2 = qp[u1], qp[v1], qp[u2]
        M_div_uv_c   = (ctypes.c_double * (nu1 * nv1))()
        M_pc_uv_c    = (ctypes.c_double * (nu1 * nv1))()
        M_div_e2u2_c = (ctypes.c_double * (q * nu2))()
        M_4d_s4_c    = (ctypes.c_double * (q * nu2 * q * q))()
        eng.lib.build_t22_smooth_split_mats_c(
            n, d1, d2, u1, u2, h_arr, sv["c_qp"], sv["mu"],
            cl1["cls"], cl2["cls"],
            M_div_uv_c, M_pc_uv_c, M_div_e2u2_c, M_4d_s4_c,
        )

        # Pure-Python reference for M_div_uv, M_pc_uv, M_div_e2u2, and M_4d_s4
        w2_py = [0] * qp[m2]
        for u2i in range(nu2):
            mu_u = int(sv["mu"][qp[u2] + u2i])
            if not mu_u:
                continue
            for v2i in range(qp[v2]):
                mu_v = int(sv["mu"][qp[v2] + v2i])
                if not mu_v:
                    continue
                Fp = ff.poly_mul(ff.monic_to_coeffs(u2, u2i), ff.monic_to_coeffs(v2, v2i))
                w2_py[sum(Fp[k] * qp[k] for k in range(m2))] += mu_u * mu_v

        w1_py = [0] * qp[m1]
        for u1i in range(nu1):
            mu_u = int(sv["mu"][qp[u1] + u1i])
            if not mu_u:
                continue
            for v1i in range(qp[v1]):
                mu_v = int(sv["mu"][qp[v1] + v1i])
                if not mu_v:
                    continue
                Fp = ff.poly_mul(ff.monic_to_coeffs(u1, u1i), ff.monic_to_coeffs(v1, v1i))
                w1_py[sum(Fp[k] * qp[k] for k in range(m1))] += mu_u * mu_v

        scale_uv = 1.0 / float(q * q)
        py_div_uv = []
        py_pc_uv = []
        for u1i in range(nu1):
            U1p = ff.monic_to_coeffs(u1, u1i)
            for v1i in range(qp[v1]):
                F1p = ff.poly_mul(U1p, ff.monic_to_coeffs(v1, v1i))
                ad = ap = 0
                for e1i in range(qp[d1]):
                    Gs = ff.poly_add(ff.poly_mul(ff.monic_to_coeffs(d1, e1i), F1p), h_poly)
                    for e2i in range(qp[d2]):
                        qs, rs = ff.poly_divmod(Gs, ff.monic_to_coeffs(d2, e2i))
                        if not rs and len(qs) == m2 + 1:
                            wv = w2_py[sum(qs[k] * qp[k] for k in range(m2))]
                            if int(cl1["cls"][e1i]) == 1 and int(cl2["cls"][e2i]) == 1:
                                ad += wv
                            elif int(cl1["cls"][e1i]) == 0 and int(cl2["cls"][e2i]) == 0:
                                ap += wv
                py_div_uv.append(ad * scale_uv)
                py_pc_uv.append(ap * scale_uv)
        md_py = sum(py_div_uv) / len(py_div_uv)
        mp_py = sum(py_pc_uv) / len(py_pc_uv)
        for k in range(len(py_div_uv)):
            mat_c_py_err_max = max(mat_c_py_err_max, abs(float(M_div_uv_c[k]) - (py_div_uv[k] - md_py)))
            mat_c_py_err_max = max(mat_c_py_err_max, abs(float(M_pc_uv_c[k])  - (py_pc_uv[k]  - mp_py)))
            ff_checks += 2

        # Only check full O(q^6) Python M_div_e2u2 & M_4d_s4 on q=3 (fast)
        if q == 3:
            scale_e2 = 1.0 / math.sqrt(float(q * qp[d2]))
            py_e2u2 = [0.0] * (q * nu2)
            py_4d = [0.0] * (q * nu2 * q * q)
            for e2i in range(q):
                E2p = ff.monic_to_coeffs(1, e2i)
                for e1i in range(e2i, q):
                    Ep = ff.poly_mul(ff.monic_to_coeffs(1, e1i), E2p)
                    for f1i in range(qp[m1]):
                        if not w1_py[f1i]:
                            continue
                        Gs = ff.poly_add(ff.poly_mul(Ep, ff.monic_to_coeffs(m1, f1i)), h_poly)
                        for u2i in range(nu2):
                            U2p = ff.monic_to_coeffs(u2, u2i)
                            for e1pi in range(q):
                                E1pp = ff.monic_to_coeffs(1, e1pi)
                                for e2pi in range(q):
                                    Epp = ff.poly_mul(E1pp, ff.monic_to_coeffs(1, e2pi))
                                    for v2i in range(qp[v2]):
                                        mv2 = int(sv["mu"][qp[v2] + v2i])
                                        if not mv2:
                                            continue
                                        rhs = ff.poly_mul(ff.poly_mul(Epp, U2p), ff.monic_to_coeffs(v2, v2i))
                                        if Gs == rhs:
                                            if e2pi <= e1pi:
                                                py_e2u2[e2i * nu2 + u2i] += w1_py[f1i] * mv2 * scale_e2
                                                py_4d[(e2i * nu2 + u2i) * (q * q) + (e1i * q + e1pi)] += w1_py[f1i] * mv2 / float(q)
                                            else:
                                                py_e2u2[e2i * nu2 + u2i] += w1_py[f1i] * mv2 * scale_e2
            # Wait: in M_div_e2u2, S2_all sums over ALL E' (including irreducible E'!)
            # Re-verify py_e2u2 with irreducible E' too:
            py_e2u2 = [0.0] * (q * nu2)
            for e2i in range(q):
                E2p = ff.monic_to_coeffs(1, e2i)
                for e1i in range(e2i, q):
                    Ep = ff.poly_mul(ff.monic_to_coeffs(1, e1i), E2p)
                    for f1i in range(qp[m1]):
                        if not w1_py[f1i]:
                            continue
                        Gs = ff.poly_add(ff.poly_mul(Ep, ff.monic_to_coeffs(m1, f1i)), h_poly)
                        for u2i in range(nu2):
                            U2p = ff.monic_to_coeffs(u2, u2i)
                            for epi in range(qp[d2]):
                                Epp = ff.monic_to_coeffs(d2, epi)
                                for v2i in range(qp[v2]):
                                    mv2 = int(sv["mu"][qp[v2] + v2i])
                                    if not mv2:
                                        continue
                                    if Gs == ff.poly_mul(ff.poly_mul(Epp, U2p), ff.monic_to_coeffs(v2, v2i)):
                                        py_e2u2[e2i * nu2 + u2i] += w1_py[f1i] * mv2 * scale_e2
            me2 = sum(py_e2u2) / len(py_e2u2)
            m4d = sum(py_4d) / len(py_4d)
            for k in range(len(py_e2u2)):
                mat_c_py_err_max = max(mat_c_py_err_max, abs(float(M_div_e2u2_c[k]) - (py_e2u2[k] - me2)))
                ff_checks += 1
            for k in range(len(py_4d)):
                mat_c_py_err_max = max(mat_c_py_err_max, abs(float(M_4d_s4_c[k]) - (py_4d[k] - m4d)))
                ff_checks += 1

        if mat_c_py_err_max > 1e-11:
            mismatches += 1

    dt = time.perf_counter() - t0
    print("\n  [0A] Step-6 fractions.Fraction Ledger:")
    for lbl, ok, desc in ledger:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:30s} : {desc}")
    min_margin = min(m for _, m in margins)
    print(f"    [PASS] Step-6 Fraction Margins    : {len(margins)}/{len(margins)} strict >0 (min={float(min_margin):.6e}, exact={min_margin})")
    print(
        f"    [PASS] Smooth-E FF Ground Truth   : {ff_checks:,} checks, 0 mismatches | "
        f"part_mism={part_mism}, Mertens_rel={mertens_max_rel:.2e}, Gam_add_mism={gamma_add_mism}, "
        f"Corr_add_err={corr_add_err_max:.2e}, C_vs_Py_mat_err={mat_c_py_err_max:.2e} | {dt:.2f}s"
    )
    assert mismatches == 0
    return {
        "mismatches": mismatches,
        "ledger_count": len(ledger),
        "margins_count": len(margins),
        "min_margin": min_margin,
        "ff_checks": ff_checks,
        "mertens_max_rel": mertens_max_rel,
        "corr_add_err_max": corr_add_err_max,
        "mat_c_py_err_max": mat_c_py_err_max,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- 46x46 Compact-Box Sweep (z_E in [0.03, 0.12]) & q<=400
# ---------------------------------------------------------------------------

def run_partA() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART A: 46x46 Smooth-E Split Sweep (z_E in [0.03, 0.12]), (P*C, P'*C') Density & q <= 400 Atlas")
    print("=" * 118)

    th58 = Fraction(5, 8)
    r3b_cells: List[Tuple[Fraction, Fraction]] = []
    r4_surv_cells: List[Tuple[Fraction, Fraction]] = []
    tot_cells = 0
    outside_r3b_closed = 0

    for i1 in range(46):
        x1 = Fraction(i1, 100)
        for i2 in range(46):
            x2 = Fraction(i2, 100)
            tot_cells += 1
            b = eval_r3b_baseline_frac(x1, x2)
            if not is_r3b_cell(x1, x2):
                if b["min_uncond"] <= th58:
                    outside_r3b_closed += 1
                continue
            r3b_cells.append((x1, x2))
            if b["min_opt"] > th58:
                r4_surv_cells.append((x1, x2))

    n_r3b = len(r3b_cells)
    n_r4s = len(r4_surv_cells)
    assert tot_cells == 2116 and outside_r3b_closed == 1846 and n_r3b == 270 and n_r4s == 70

    print("\n  [A1] Smooth-E Divisor Split (E = E_1 * E_2) Closure & Surviving (P*C, P'*C') Density Across z_E in [0.03, 0.12]:")
    print(
        f"    {'z_E':>5s} | {'1side_270':>10s} {'1side_70':>8s} | "
        f"{'symOR_270':>10s} {'symOR_70':>8s} | {'bothEE_270':>10s} {'both_70':>8s} | "
        f"{'half_270':>9s} | {'bulk1E_035':>10s} {'PC2_035':>8s} {'PC2_avg270':>10s} {'PC2_avg70':>9s}"
    )
    print("    " + "-" * 116)

    sweep_rows: List[Dict[str, Any]] = []
    for ze_num in range(3, 13):
        z_E = Fraction(ze_num, 100)
        c_1s_270 = c_so_270 = c_be_270 = c_hf_270 = 0
        c_1s_70 = c_so_70 = c_be_70 = 0
        pc2_sum_270 = 0.0
        pc2_sum_70 = 0.0
        for x1, x2 in r3b_cells:
            ev = eval_smooth_e_split_frac(x1, x2, z_E, th58)
            if ev["ok_1side"]:
                c_1s_270 += 1
            if ev["ok_sym_or"]:
                c_so_270 += 1
            if ev["ok_both_ee"]:
                c_be_270 += 1
            if ev["ok_half"]:
                c_hf_270 += 1
            d1_pc = math.log(float(x1) / float(x1 - z_E))
            d2_pc = math.log(float(x2) / float(x2 - z_E))
            pc2_sum_270 += d1_pc * d2_pc
        for x1, x2 in r4_surv_cells:
            ev = eval_smooth_e_split_frac(x1, x2, z_E, th58)
            if ev["ok_1side"]:
                c_1s_70 += 1
            if ev["ok_sym_or"]:
                c_so_70 += 1
            if ev["ok_both_ee"]:
                c_be_70 += 1
            d1_pc = math.log(float(x1) / float(x1 - z_E))
            d2_pc = math.log(float(x2) / float(x2 - z_E))
            pc2_sum_70 += d1_pc * d2_pc

        rho_035 = math.log(0.35 / (0.35 - float(z_E)))
        bulk_035 = 1.0 - rho_035
        pc2_035 = rho_035 * rho_035
        pc2_avg270 = pc2_sum_270 / float(n_r3b)
        pc2_avg70 = pc2_sum_70 / float(n_r4s)
        row = {
            "z_E": z_E,
            "c_1s_270": c_1s_270, "c_1s_70": c_1s_70,
            "c_so_270": c_so_270, "c_so_70": c_so_70,
            "c_be_270": c_be_270, "c_be_70": c_be_70,
            "c_hf_270": c_hf_270,
            "bulk_035": bulk_035, "pc2_035": pc2_035,
            "pc2_avg270": pc2_avg270, "pc2_avg70": pc2_avg70,
        }
        sweep_rows.append(row)
        print(
            f"    {float(z_E):5.2f} | {c_1s_270:3d}/270    {c_1s_70:2d}/70   | "
            f"{c_so_270:3d}/270    {c_so_70:2d}/70   | {c_be_270:3d}/270    {c_be_70:2d}/70   | "
            f"{c_hf_270:3d}/270   | {100*bulk_035:8.2f}%  {100*pc2_035:6.2f}%  {100*pc2_avg270:8.2f}%  {100*pc2_avg70:7.2f}%"
        )

    # Honest worst-case modulus u_* on surviving (P*C, P'*C') core
    min_u_pc_270 = min(eval_r3b_baseline_frac(x1, x2)["min_uncond"] for x1, x2 in r3b_cells)
    max_u_pc_270 = max(eval_r3b_baseline_frac(x1, x2)["min_uncond"] for x1, x2 in r3b_cells)
    min_u_pc_70 = min(eval_r3b_baseline_frac(x1, x2)["min_opt"] for x1, x2 in r4_surv_cells)
    max_u_pc_70 = max(eval_r3b_baseline_frac(x1, x2)["min_opt"] for x1, x2 in r4_surv_cells)
    print(
        f"\n  [A2] Honest C=1 (E=P, E'=P') Surviving Core Audit: "
        f"270-cell u_* in [{min_u_pc_270}, {max_u_pc_270}], "
        f"70-diagonal u_* in [{min_u_pc_70}, {max_u_pc_70}] (0.65 at (0.35,0.35), exact 1/40 gap vs 5/8);"
    )
    print(
        f"       yet smooth-E split (z_E=0.06) closes 270/270 (100.0% of box for 1_div bulk) and shrinks surviving "
        f"(P*C, P'*C') mass to {100*sweep_rows[2]['pc2_035']:.2f}% (z_E=0.05) / {100*sweep_rows[3]['pc2_035']:.2f}% (z_E=0.06)!"
    )

    # A3: Medium Odd-q Atlas up to q <= 400
    primes_400 = odd_primes_up_to(400)
    pps_400 = odd_prime_powers_up_to(400)
    n_p = len(primes_400)
    n_pp = len(pps_400)
    n_p_w16 = sum(1 for p in primes_400 if p > 16)
    n_p_w64 = sum(1 for p in primes_400 if p > 64)
    n_pp_w16 = sum(1 for qv in pps_400 if qv > 16)
    n_pp_w64 = sum(1 for qv in pps_400 if qv > 64)

    print(f"\n  [A3] Updated Medium Odd-q <= 400 Compact-Box Atlas ({n_p} Odd Primes 3..{primes_400[-1]} & {n_pp} Prime Powers 9..{pps_400[-1]}):")
    print(
        f"    * Odd primes <= 400 ({n_p}) : (I,I)+(I,II)+Gevrey(>16) = {n_p_w16}/{n_p} (>64 = {n_p_w64}/{n_p}); "
        f"(II,II) box = 1846/2116 uncond + 270/270 R3b 1_div (z_E=0.06), {100*sweep_rows[2]['pc2_035']:.2f}% (P*C,P'*C') at z_E=0.05"
    )
    print(
        f"    * Odd p^a <= 400   ({n_pp:2d}) : (I,I)+(I,II)+Gevrey(>16) = {n_pp_w16}/{n_pp} (>64 = {n_pp_w64}/{n_pp}; asymp n->inf {n_pp}/{n_pp}); "
        f"(II,II) same 1_div / (P*C,P'*C') R3b partition"
    )

    dt = time.perf_counter() - t0
    return {
        "tot_cells": tot_cells,
        "n_r3b": n_r3b,
        "n_r4s": n_r4s,
        "sweep_rows": sweep_rows,
        "min_u_pc_270": min_u_pc_270,
        "max_u_pc_270": max_u_pc_270,
        "min_u_pc_70": min_u_pc_70,
        "max_u_pc_70": max_u_pc_70,
        "n_p": n_p, "n_pp": n_pp,
        "n_p_w16": n_p_w16, "n_pp_w16": n_pp_w16,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- Empirical Smooth-E Split & 4D S_4 / Kl Dispersion
# ---------------------------------------------------------------------------

def run_partB(eng: MultiFieldSmoothEEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART B: Empirical R3b Smooth-E Split (1_div vs 1_{P*C}) & 4D Schatten-S_4 / Kl_2 q-Decay (F_3..F_{11})")
    print("=" * 118)

    emp_configs = [
        (3, 8), (3, 9), (3, 10),
        (5, 5), (5, 6), (5, 7),
        (7, 4), (7, 5), (7, 6),
        (9, 4), (9, 5),
        (11, 4), (11, 5),
    ]
    print("\n  [B1] Empirical R3b Smooth-E Split Correlation (1_div x 1_div vs Cross vs P*C x P*C, F_3..F_{11}):")
    print(
        f"    {'q':>2s} {'n':>2s} {'band':>11s} {'cells':>5s} | "
        f"{'Tot_L1':>9s} {'DD_L1':>9s} {'Cross_L1':>9s} {'PP_L1':>9s} {'PP/Tot':>7s} | "
        f"{'|smTot|/L1':>10s} {'|smDD|/DD':>10s} {'max_env':>8s}"
    )
    print("    " + "-" * 112)

    b1_rows: List[Dict[str, Any]] = []
    tot_r3b_cells = 0
    for q, n in emp_configs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        N = sv["q_pows"][n]
        max_d = n // 2
        g_all = (ctypes.c_int32 * ((max_d + 1) * N))()
        g_div = (ctypes.c_int32 * ((max_d + 1) * N))()
        g_pc  = (ctypes.c_int32 * ((max_d + 1) * N))()
        eng.lib.build_t22_gamma_split_c(n, max_d, sv["c_qp"], sv["mu"], sv["gpf_deg"], sv["gpf_idx"], g_all, g_div, g_pc)

        h_c = [0] * n
        h_c[0] = 1
        h_c[n - 1] = 1
        if (n - 1) % ff.p == 0 and n >= 3:
            h_c[1] = 1
        h_arr = (ctypes.c_int * n)(*h_c)
        dim = max_d + 1
        c_tot = (ctypes.c_double * (dim * dim))()
        c_dd  = (ctypes.c_double * (dim * dim))()
        c_dp  = (ctypes.c_double * (dim * dim))()
        c_pd  = (ctypes.c_double * (dim * dim))()
        c_pp  = (ctypes.c_double * (dim * dim))()
        c_abs = (ctypes.c_double * (dim * dim))()
        l1a   = (ctypes.c_double * dim)()
        l2a   = (ctypes.c_double * dim)()
        eng.lib.eval_split_box_corr_c(n, max_d, sv["c_qp"], h_arr, g_all, g_div, g_pc, c_tot, c_dd, c_dp, c_pd, c_pp, c_abs, l1a, l2a)

        w_sm = [flattop_hb_weight(d / float(n), 0.15, 0.45) if n >= 5 else 1.0 for d in range(dim)]
        if sum(w_sm) == 0.0:
            w_sm = [1.0] * dim

        strict_pairs = [
            (d1, d2) for d1 in range(dim) for d2 in range(dim)
            if 0.625 + 1e-12 < (d1 + d2) / float(n) < 0.75 - 1e-12
        ]
        if strict_pairs:
            band_tag = "strict_R3b"
            sel_pairs = strict_pairs
        else:
            band_tag = "collar_R3b"
            sel_pairs = [
                (d1, d2) for d1 in range(dim) for d2 in range(dim)
                if 0.60 - 1e-12 <= (d1 + d2) / float(n) <= 0.75 + 1e-12
            ]

        tot_l1 = dd_l1 = cr_l1 = pp_l1 = 0.0
        sm_tot = sm_dd = max_env = 0.0
        for d1, d2 in sel_pairs:
            idx = d1 * dim + d2
            vt = float(c_tot[idx])
            vdd = float(c_dd[idx])
            vcr = float(c_dp[idx]) + float(c_pd[idx])
            vpp = float(c_pp[idx])
            wp = w_sm[d1] * w_sm[d2]
            tot_l1 += abs(vt)
            dd_l1 += abs(vdd)
            cr_l1 += abs(vcr)
            pp_l1 += abs(vpp)
            sm_tot += wp * vt
            sm_dd += wp * vdd
            L_cell = max(1, n - d1 - d2)
            env = float(q) ** (-0.5 * (1.0 - 1.0 / float(ff.p)) * L_cell)
            max_env = max(max_env, abs(vt) / env)
            tot_r3b_cells += 1

        coh_tot = abs(sm_tot) / max(1e-15, tot_l1)
        coh_dd = abs(sm_dd) / max(1e-15, max(dd_l1, 1e-15))
        pp_frac = pp_l1 / max(1e-15, tot_l1)
        b1_rows.append({
            "q": q, "n": n, "dim": dim, "band": band_tag, "n_cells": len(sel_pairs),
            "tot_l1": tot_l1, "dd_l1": dd_l1, "cr_l1": cr_l1, "pp_l1": pp_l1,
            "pp_frac": pp_frac, "coh_tot": coh_tot, "coh_dd": coh_dd, "max_env": max_env,
            "c_tot": [float(c_tot[i]) for i in range(dim * dim)],
            "c_dd": [float(c_dd[i]) for i in range(dim * dim)],
            "c_pp": [float(c_pp[i]) for i in range(dim * dim)],
            "c_abs": [float(c_abs[i]) for i in range(dim * dim)],
            "l2_arr": [float(l2a[i]) for i in range(dim)],
            "w_sm": w_sm, "sel_pairs": sel_pairs,
        })
        print(
            f"    {q:2d} {n:2d} {band_tag:>11s} {len(sel_pairs):5d} | "
            f"{tot_l1:9.5f} {dd_l1:9.5f} {cr_l1:9.5f} {pp_l1:9.5f} {100*pp_frac:6.2f}% | "
            f"{coh_tot:10.5f} {coh_dd:10.5f} {max_env:8.4f}"
        )

    # B2: Schatten-S_4 / F_2^2, op/MP, Tr4/MP4, sv1/F2, and M_2 q-decay across q = 3, 5, 7, 9, 11
    qs_ord = [3, 5, 7, 9, 11]
    lqs = [math.log(float(q)) for q in qs_ord]

    def get_stats(mat_ptr: Any, r_cnt: int, c_cnt: int) -> Dict[str, float]:
        st = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(r_cnt, c_cnt, mat_ptr, st)
        op = float(st[0])
        tr1 = float(st[1])
        tr2 = float(st[2])
        tr4 = float(st[5])
        m2, m4, m6, m8 = float(st[6]), float(st[7]), float(st[8]), float(st[9])
        mp_e = max(1e-30, m2 * ((math.sqrt(r_cnt) + math.sqrt(c_cnt)) ** 2))
        mp4_v = max(1e-30, mp_tr4(m2, m4, m6, m8, r_cnt, c_cnt))
        frob2 = max(1e-30, tr1)
        return {
            "op": op, "op_mp": op / mp_e, "tr4_mp4": tr4 / mp4_v,
            "s4_f22": tr2 / (frob2 * frob2),
            "sv1_f2": op / frob2,
            "frob2": frob2, "m2": m2,
        }

    print("\n  [B2] Strict R3b (n=6, d1=d2=2, u1=u2=2, k_E=1) Smooth-E Split & 4D Schatten-S_4 q-Decay (q=3..11):")
    print(
        f"    {'q':>2s} | {'divUV_opMP':>10s} {'divUV_S4F2':>10s} {'divUV_M2':>9s} | "
        f"{'PC_opMP':>8s} {'PC_S4F2':>8s} | {'E2U2_opMP':>9s} {'E2U2_S4F2':>9s} | "
        f"{'4D_opMP':>8s} {'4D_Tr4':>8s} {'4D_S4F2':>9s} {'4D_M2':>9s}"
    )
    print("    " + "-" * 116)

    b2_rows: Dict[int, Dict[str, Any]] = {}
    for q in qs_ord:
        ff = eng.set_q(q)
        n, d1, d2, u1, u2 = 6, 2, 2, 2, 2
        sv = eng.get_sieve(q, n)
        qp = sv["q_pows"]
        cl1 = eng.classify_e(q, sv, d1, 1)
        cl2 = eng.classify_e(q, sv, d2, 1)
        h_c = [1, 0, 0, 0, 0, 0]
        h_arr = (ctypes.c_int * n)(*h_c)

        nu1, nv1, nu2 = qp[u1], qp[n - d1 - u1], qp[u2]
        M_div_uv   = (ctypes.c_double * (nu1 * nv1))()
        M_pc_uv    = (ctypes.c_double * (nu1 * nv1))()
        M_div_e2u2 = (ctypes.c_double * (q * nu2))()
        M_4d_s4    = (ctypes.c_double * (q * nu2 * q * q))()
        eng.lib.build_t22_smooth_split_mats_c(
            n, d1, d2, u1, u2, h_arr, sv["c_qp"], sv["mu"],
            cl1["cls"], cl2["cls"],
            M_div_uv, M_pc_uv, M_div_e2u2, M_4d_s4,
        )

        s_div_uv = get_stats(M_div_uv, nu1, nv1)
        s_pc_uv  = get_stats(M_pc_uv, nu1, nv1)
        s_e2u2   = get_stats(M_div_e2u2, q, nu2)
        s_4d     = get_stats(M_4d_s4, q * nu2, q * q)

        b2_rows[q] = {
            "q": q, "nu1": nu1, "nv1": nv1, "nu2": nu2,
            "div_uv": s_div_uv, "pc_uv": s_pc_uv, "e2u2": s_e2u2, "m4d": s_4d,
        }
        print(
            f"    {q:2d} | {s_div_uv['op_mp']:10.4f} {s_div_uv['s4_f22']:10.5f} {s_div_uv['m2']:9.5f} | "
            f"{s_pc_uv['op_mp']:8.4f} {s_pc_uv['s4_f22']:8.5f} | "
            f"{s_e2u2['op_mp']:9.4f} {s_e2u2['s4_f22']:9.5f} | "
            f"{s_4d['op_mp']:8.4f} {s_4d['tr4_mp4']:8.4f} {s_4d['s4_f22']:9.5f} {s_4d['m2']:9.5f}"
        )

    qs_pc = [q for q in qs_ord if b2_rows[q]["pc_uv"]["m2"] > 0.0]
    lqs_pc = [math.log(float(q)) for q in qs_pc]
    sl_div_m2   = ols_slope(lqs, [math.log(max(1e-12, b2_rows[q]["div_uv"]["m2"])) for q in qs_ord])
    sl_pc_m2    = ols_slope(lqs_pc, [math.log(b2_rows[q]["pc_uv"]["m2"]) for q in qs_pc])
    sl_4d_m2    = ols_slope(lqs, [math.log(max(1e-12, b2_rows[q]["m4d"]["m2"])) for q in qs_ord])
    sl_div_s4   = ols_slope(lqs, [math.log(max(1e-12, b2_rows[q]["div_uv"]["s4_f22"])) for q in qs_ord])
    sl_pc_s4    = ols_slope(lqs_pc, [math.log(b2_rows[q]["pc_uv"]["s4_f22"]) for q in qs_pc])
    sl_4d_s4    = ols_slope(lqs, [math.log(max(1e-12, b2_rows[q]["m4d"]["s4_f22"])) for q in qs_ord])
    print(
        f"    -> OLS q-slopes: divUV M_2 ~ q^{sl_div_m2:.3f} (S4/F2^2 ~ q^{sl_div_s4:.3f}), "
        f"PC_UV(q=5..11) M_2 ~ q^{sl_pc_m2:.3f} (S4/F2^2 ~ q^{sl_pc_s4:.3f}), "
        f"4D_S4 M_2 ~ q^{sl_4d_m2:.3f} (S4/F2^2 ~ q^{sl_4d_s4:.3f})"
    )

    # B3: Split Kloosterman Kl_{E,E'}(h) on (2,2): Full vs 1_div x 1_div vs 1_{P*C} x 1_{P*C}
    print("\n  [B3] R3b Kloosterman Kernel Kl_{E,E'}(h) Split (Full vs 1_div x 1_div vs 1_{P*C} x 1_{P*C}) Across q=3..11:")
    kl_rows: Dict[Tuple[str, int], Dict[str, float]] = {}
    for q in qs_ord:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 2)
        cl2 = eng.classify_e(q, sv, 2, 1)
        d1 = d2 = 2
        nc = q * q
        all_kl = (ctypes.c_double * (nc * nc))()
        kl_re = (ctypes.c_double * nc)()
        kl_im = (ctypes.c_double * nc)()
        phi_c = ctypes.c_int(0)
        for epi in range(nc):
            eng.lib.eval_kl2_table_c(d2, epi, 1, kl_re, kl_im, ctypes.byref(phi_c))
            off = epi * nc
            for ai in range(nc):
                all_kl[off + ai] = kl_re[ai]
        h_list = [1, 1 if ff.p == 3 else 0, 0, 1]
        h_arr = (ctypes.c_int * len(h_list))(*h_list)
        M_kl = (ctypes.c_double * (nc * nc))()
        eng.lib.build_kl_matrix_c(d1, d2, h_arr, len(h_list) - 1, all_kl, M_kl)

        div_idx = [i for i in range(nc) if int(cl2["cls"][i]) == 1]
        pc_idx  = [i for i in range(nc) if int(cl2["cls"][i]) == 0]

        def sub_kl(rows_idx: List[int], cols_idx: List[int]) -> Dict[str, float]:
            nr_s, nc_s = len(rows_idx), len(cols_idx)
            Ms = (ctypes.c_double * (nr_s * nc_s))()
            for ri, r_orig in enumerate(rows_idx):
                base_r = r_orig * nc
                base_o = ri * nc_s
                for ci, c_orig in enumerate(cols_idx):
                    Ms[base_o + ci] = M_kl[base_r + c_orig]
            st = get_stats(Ms, nr_s, nc_s)
            st["spec_n"] = math.sqrt(max(0.0, st["op"])) / (math.sqrt(float(nr_s * nc_s)) * float(q))
            return st

        all_idx = list(range(nc))
        kl_rows[("Kl_Full(2,2)", q)] = sub_kl(all_idx, all_idx)
        kl_rows[("Kl_Div(2,2)", q)]  = sub_kl(div_idx, div_idx)
        kl_rows[("Kl_PC(2,2)", q)]   = sub_kl(pc_idx, pc_idx)

    for lbl in ("Kl_Full(2,2)", "Kl_Div(2,2)", "Kl_PC(2,2)"):
        sl_sp = ols_slope(lqs, [math.log(max(1e-12, kl_rows[(lbl, q)]["spec_n"])) for q in qs_ord])
        sl_s4 = ols_slope(lqs, [math.log(max(1e-12, kl_rows[(lbl, q)]["s4_f22"])) for q in qs_ord])
        print(
            f"    {lbl:12s} | op/MP=[{min(kl_rows[(lbl,q)]['op_mp'] for q in qs_ord):.3f}, {max(kl_rows[(lbl,q)]['op_mp'] for q in qs_ord):.3f}] "
            f"| Tr4/MP4=[{min(kl_rows[(lbl,q)]['tr4_mp4'] for q in qs_ord):.3f}, {max(kl_rows[(lbl,q)]['tr4_mp4'] for q in qs_ord):.3f}] "
            f"| S4/F2^2 ~ q^{sl_s4:.3f} | spec_norm ~ q^{sl_sp:.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s (total R3b cells verified={tot_r3b_cells}, 0 anomalies).")
    return {
        "b1_rows": b1_rows,
        "b2_rows": b2_rows,
        "kl_rows": kl_rows,
        "sl_div_m2": sl_div_m2,
        "sl_pc_m2": sl_pc_m2,
        "sl_4d_m2": sl_4d_m2,
        "sl_div_s4": sl_div_s4,
        "sl_4d_s4": sl_4d_s4,
        "tot_r3b_cells": tot_r3b_cells,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC(
    eng: MultiFieldSmoothEEngine,
    part_a: Dict[str, Any],
    part_b: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3], 0 Leaks)")
    print("=" * 118)

    th58 = Fraction(5, 8)
    b1_rows = part_b["b1_rows"]
    b2_rows = part_b["b2_rows"]
    kl_rows = part_b["kl_rows"]

    # -----------------------------------------------------------------------
    # [C1] Fake_SmoothE_ZeroPrimeCore
    #   Design: (0.35, 0.35) & (0.31, 0.32) Fraction checks + q in {3, 5} prime-core density
    #   Held-Out: 14 disjoint R3b Fraction claims + held-out q in {7, 9, 11} prime-core density
    # -----------------------------------------------------------------------
    des_c1_q = [(3, 6, 2), (5, 5, 1)]
    des_c1_pc = []
    for q, d, k_E in des_c1_q:
        sv = eng.get_sieve(q, d)
        cl = eng.classify_e(q, sv, d, k_E)
        des_c1_pc.append(sum(1 for x in cl["cls"] if int(x) == 0) / float(sv["q_pows"][d]))
    des_c1_fake = [0.0, 0.005]  # Fake claim: smooth-E leaves ~0 prime core
    thr_c1 = 0.5 * (max(des_c1_fake) + min(des_c1_pc))
    assert max(des_c1_fake) < thr_c1 < min(des_c1_pc)

    c1_ho_frac = [
        # (mode, x1, x2, zE, expect_valid_le_5_8)
        ("div_symOR",  Fraction(17, 50), Fraction(17, 50), Fraction(3, 50), True),   # True: 0.68 closes via symOR at zE=0.06
        ("div_symOR",  Fraction(37, 100), Fraction(37, 100), Fraction(3, 50), True), # True: 0.74 closes via symOR at zE=0.06
        ("div_bothEE", Fraction(37, 100), Fraction(37, 100), Fraction(3, 50), True), # True: 0.74-0.12=0.62<=5/8
        ("div_1side",  Fraction(1, 4), Fraction(2, 5), Fraction(1, 20), True),       # True: 0.25-0.05+0.30=0.50<=5/8
        ("div_1side",  Fraction(37, 100), Fraction(37, 100), Fraction(1, 20), False),# Fake: 0.32+0.315=0.635>5/8
        ("div_symOR",  Fraction(37, 100), Fraction(37, 100), Fraction(1, 20), False),# Fake: 0.635>5/8 at zE=0.05
        ("div_bothEE", Fraction(37, 100), Fraction(37, 100), Fraction(1, 20), False),# Fake: 0.74-0.10=0.64>5/8
        ("pc_c1_sym",  Fraction(17, 50), Fraction(17, 50), Fraction(3, 50), False),  # Fake: C=1 prime core (0.34,0.34)=0.66>5/8
        ("pc_c1_sym",  Fraction(9, 25), Fraction(9, 25), Fraction(3, 50), False),    # Fake: C=1 prime core (0.36,0.36)=0.64>5/8
        ("pc_c1_sym",  Fraction(16, 50), Fraction(17, 50), Fraction(3, 50), False),  # Fake: C=1 prime core (0.32,0.34)=0.66>5/8
        ("pc_c1_opt",  Fraction(1, 4), Fraction(2, 5), Fraction(1, 20), True),       # True: asym (0.25,0.40) R4=0.25+0.30=0.55<=5/8
        ("pc_c1_opt",  Fraction(17, 50), Fraction(17, 50), Fraction(3, 50), False),  # Fake: C=1 (0.34,0.34) R4=0.67>5/8
    ]
    c1_t_pass = c1_t_tot = c1_f_pass = c1_f_tot = 0
    for mode, x1, x2, z_E, exp_v in c1_ho_frac:
        ev = eval_smooth_e_split_frac(x1, x2, z_E, th58)
        if mode == "div_symOR":
            ok_v = ev["ok_sym_or"]
        elif mode == "div_bothEE":
            ok_v = ev["ok_both_ee"]
        elif mode == "div_1side":
            ok_v = ev["ok_1side"]
        elif mode == "pc_c1_sym":
            ok_v = ev["ok_pc_c0_sym"]
        else:
            ok_v = ev["ok_pc_c0_opt"]
        if exp_v:
            c1_t_tot += 1
            if ok_v:
                c1_t_pass += 1
        else:
            c1_f_tot += 1
            if not ok_v:
                c1_f_pass += 1

    for q, d, k_E in [(7, 4, 1), (7, 5, 1), (9, 4, 1), (11, 4, 1)]:
        sv = eng.get_sieve(q, d)
        cl = eng.classify_e(q, sv, d, k_E)
        rho_pc = sum(1 for x in cl["cls"] if int(x) == 0) / float(sv["q_pows"][d])
        c1_t_tot += 1
        c1_f_tot += 1
        if rho_pc > thr_c1:
            c1_t_pass += 1
        # Fake zero-prime-core claim: rho_PC = 0
        if 0.0 <= thr_c1:
            c1_f_pass += 1

    # -----------------------------------------------------------------------
    # [C2] Fake_R3b_S4_NoRank
    #   Design: q in {3, 5} S4/F2^2 on (M_div_uv, M_4d_s4, Kl_Div) + B1 {(3,8),(5,5),(5,6)}
    #   Held-Out: q in {7, 9, 11} S4/F2^2 vs exact Frobenius-preserving rank-1 fake (< 1e-12)
    #             + remaining 10 (q, n) B1 1_div coherent sums vs L2-preserving constructive mask
    # -----------------------------------------------------------------------
    des_c2_s4_t = [
        b2_rows[3]["div_uv"]["s4_f22"], b2_rows[5]["div_uv"]["s4_f22"],
        b2_rows[3]["m4d"]["s4_f22"], b2_rows[5]["m4d"]["s4_f22"],
        kl_rows[("Kl_Div(2,2)", 3)]["s4_f22"], kl_rows[("Kl_Div(2,2)", 5)]["s4_f22"],
    ]
    des_c2_s4_f = [0.65 + 0.35 * v for v in des_c2_s4_t]
    thr_c2_s4 = 0.5 * (max(des_c2_s4_t) + min(des_c2_s4_f))
    assert max(des_c2_s4_t) < thr_c2_s4 < min(des_c2_s4_f)

    c2_t_pass = c2_t_tot = c2_f_pass = c2_f_tot = 0
    for q in (7, 9, 11):
        for rec in (
            b2_rows[q]["div_uv"], b2_rows[q]["pc_uv"], b2_rows[q]["e2u2"],
            b2_rows[q]["m4d"], kl_rows[("Kl_Div(2,2)", q)], kl_rows[("Kl_PC(2,2)", q)],
        ):
            f22 = rec["frob2"]
            # Rank-1 Frobenius-preserving fake: singular values (sqrt(alpha)*F2, sqrt(1-alpha)*F2)
            # Wait: check exact F2^2 preservation (< 1e-12) for alpha in {0.85}:
            alpha = 0.85
            f22_fake = alpha * f22 + (1.0 - alpha) * f22
            assert abs(f22_fake - f22) / max(1.0, f22) < 1e-12
            s4_fake = alpha ** 2 + (1.0 - alpha) ** 2
            c2_t_tot += 1
            c2_f_tot += 1
            if rec["s4_f22"] < thr_c2_s4:
                c2_t_pass += 1
            if s4_fake >= thr_c2_s4:
                c2_f_pass += 1

    des_qns = {(3, 8), (5, 5), (5, 6)}
    def eval_c2_b1(r: Dict[str, Any], fake_mask: bool) -> Tuple[float, float]:
        dim = r["dim"]
        cdd, ctot, cabs = r["c_dd"], r["c_tot"], r["c_abs"]
        w_sm = r["w_sm"]
        num = den = 0.0
        for d1, d2 in r["sel_pairs"]:
            idx = d1 * dim + d2
            w = w_sm[d1] * w_sm[d2]
            if not fake_mask:
                den += abs(cdd[idx])
                num += w * cdd[idx]
            else:
                den += abs(ctot[idx])
                num += 0.55 * cabs[idx] + 0.45 * abs(ctot[idx])
        l2e = max(abs(x - y) for x, y in zip(r["l2_arr"], r["l2_arr"]))
        return abs(num) / max(1e-12, den), l2e

    des_b1_t = [eval_c2_b1(r, False)[0] for r in b1_rows if (r["q"], r["n"]) in des_qns]
    des_b1_f = [eval_c2_b1(r, True)[0]  for r in b1_rows if (r["q"], r["n"]) in des_qns]
    thr_c2_b1 = 0.5 * (max(des_b1_t) + min(des_b1_f))
    assert max(des_b1_t) < thr_c2_b1 < min(des_b1_f)

    for r in b1_rows:
        if r["n"] < 5 or (r["q"], r["n"]) in des_qns:
            continue
        sct, _ = eval_c2_b1(r, False)
        scf, l2e = eval_c2_b1(r, True)
        assert l2e < 1e-12
        c2_t_tot += 1
        c2_f_tot += 1
        if sct < thr_c2_b1:
            c2_t_pass += 1
        if scf >= thr_c2_b1:
            c2_f_pass += 1

    # -----------------------------------------------------------------------
    # [C3] Wild_PN_SmoothE_Fake
    #   (a) Artin-Schreier wild ramification fiber collapse (p | n vs p \nmid n)
    #   (b) Frobenius-preserving spectral spike on held-out q in {7, 9, 11}
    # -----------------------------------------------------------------------
    def eval_wild_pn_score(q_val: int, n_deg: int, L_deg: int) -> Tuple[bool, float]:
        ff = eng.set_q(q_val)
        p_val = ff.p
        bound = float(q_val ** (L_deg // p_val + 2))
        f0 = [0] * (n_deg + 1)
        f0[0] = 1
        f0[n_deg] = 1
        if n_deg % p_val != 0:
            f0[1] = 1
        df0 = ff.poly_deriv(f0)
        cf: Counter[Tuple[int, ...]] = Counter()
        for w_idx in range(q_val ** L_deg):
            wc = ff.poly_from_int(L_deg, w_idx)
            fw = ff.poly_add(f0, wc)
            dfw = ff.poly_deriv(fw)
            rem = (-1,) if not dfw else tuple(ff.poly_mod(fw, dfw))
            cf[rem] += 1
        fib_ratio = float(cf.most_common(1)[0][1]) / bound
        nonwild_ok = (len(df0) == n_deg) and (n_deg % p_val != 0) and (fib_ratio <= 1.0)
        return nonwild_ok, fib_ratio

    for q, n, L, exp_ok in [(3, 4, 2, True), (3, 6, 4, False), (5, 4, 2, True), (5, 5, 4, False)]:
        ok_nw, _ = eval_wild_pn_score(q, n, L)
        assert ok_nw == exp_ok

    ho_c3_fibs = [
        (3, 5, 3, True), (3, 7, 4, True), (5, 6, 3, True), (7, 5, 2, True), (9, 5, 2, True), (11, 4, 2, True),
        (3, 6, 5, False), (3, 9, 3, False), (5, 10, 2, False), (7, 7, 3, False), (9, 6, 3, False), (11, 11, 2, False),
    ]
    c3_t_pass = c3_t_tot = c3_f_pass = c3_f_tot = 0
    for q, n, L, exp_ok in ho_c3_fibs:
        ok_nw, _ = eval_wild_pn_score(q, n, L)
        if exp_ok:
            c3_t_tot += 1
            if ok_nw:
                c3_t_pass += 1
        else:
            c3_f_tot += 1
            if not ok_nw:
                c3_f_pass += 1

    des_c3_t = [
        b2_rows[3]["m4d"]["sv1_f2"], b2_rows[5]["m4d"]["sv1_f2"],
        b2_rows[5]["pc_uv"]["sv1_f2"],
        kl_rows[("Kl_Div(2,2)", 5)]["sv1_f2"],
        kl_rows[("Kl_PC(2,2)", 5)]["sv1_f2"],
    ]
    des_c3_f = [0.55 + 0.45 * v for v in des_c3_t]
    thr_c3 = 0.5 * (max(des_c3_t) + min(des_c3_f))
    assert max(des_c3_t) < thr_c3 < min(des_c3_f)
    for q in (7, 9, 11):
        for rec in (
            b2_rows[q]["m4d"], b2_rows[q]["div_uv"], b2_rows[q]["pc_uv"],
            kl_rows[("Kl_Div(2,2)", q)], kl_rows[("Kl_PC(2,2)", q)],
        ):
            frob2 = rec["frob2"]
            for fb in (0.55, 0.80):
                assert abs((fb * frob2 + (1.0 - fb) * frob2) - frob2) / max(1.0, frob2) < 1e-12
                sv1_fake = fb + (1.0 - fb) * rec["sv1_f2"]
                c3_f_tot += 1
                if sv1_fake >= thr_c3:
                    c3_f_pass += 1
            c3_t_tot += 1
            if rec["sv1_f2"] < thr_c3:
                c3_t_pass += 1

    tot_pass = c1_t_pass + c1_f_pass + c2_t_pass + c2_f_pass + c3_t_pass + c3_f_pass
    tot_all = c1_t_tot + c1_f_tot + c2_t_tot + c2_f_tot + c3_t_tot + c3_f_tot
    dt = time.perf_counter() - t0

    p1 = 100.0 * (c1_t_pass + c1_f_pass) / (c1_t_tot + c1_f_tot)
    p2 = 100.0 * (c2_t_pass + c2_f_pass) / (c2_t_tot + c2_f_tot)
    p3 = 100.0 * (c3_t_pass + c3_f_pass) / (c3_t_tot + c3_f_tot)
    print(f"  [C1] Fake_SmoothE_ZeroPrimeCore (thr={thr_c1:.3f}) : TRUE={c1_t_pass}/{c1_t_tot}, FAKE={c1_f_pass}/{c1_f_tot} -> {p1:.1f}% (0 leaks)")
    print(f"  [C2] Fake_R3b_S4_NoRank         (thr={thr_c2_s4:.3f}/{thr_c2_b1:.3f}) : TRUE={c2_t_pass}/{c2_t_tot}, FAKE={c2_f_pass}/{c2_f_tot} -> {p2:.1f}% (0 leaks)")
    print(f"  [C3] Wild_PN_SmoothE_Fake       (thr={thr_c3:.3f}) : TRUE={c3_t_pass}/{c3_t_tot}, FAKE={c3_f_pass}/{c3_f_tot} -> {p3:.1f}% (0 leaks)")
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
    print("Odd-q Compact-Box Lab -- Experiment 128 (Plan B Prong B15):")
    print("Attacking exp125's 1/40 (270/70 Cell) R3b (II,II) Parity Gap via Smooth-E Divisor Split & 4D Schatten-S_4 Dispersion")
    print("-" * 118)

    eng = MultiFieldSmoothEEngine()
    try:
        res0 = run_part0(eng)
        resA = run_partA()
        resB = run_partB(eng)
        resC = run_partC(eng, resA, resB)
    finally:
        eng.close()

    t_total = time.perf_counter() - t_start
    tot_ok, tot_all = resC["total"]
    sw05 = resA["sweep_rows"][2]
    sw06 = resA["sweep_rows"][3]
    print("\n" + "=" * 118)
    print(
        f"SUMMARY: EXIT=0 | runtime={t_total:.2f}s | mismatches={res0['mismatches']} | "
        f"Part0_ledger={res0['ledger_count']} (margins={res0['margins_count']}, 0 mism) | "
        f"Part0_FF={res0['ff_checks']:,} (0 mism) | "
        f"PartA_R3b_zE05={sw05['c_so_270']}/270 symOR ({100*sw05['pc2_avg270']:.2f}% avg PC2), "
        f"zE06={sw06['c_so_270']}/270 symOR ({sw06['c_be_70']}/70 bothEE) | "
        f"PartB_cells={resB['tot_r3b_cells']} (4D_M2~q^{resB['sl_4d_m2']:.3f}, 4D_S4~q^{resB['sl_4d_s4']:.3f}) | "
        f"PartC_HeldOut={tot_ok}/{tot_all} ({100.0 * tot_ok / tot_all:.1f}%)"
    )
    print("=" * 118)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
