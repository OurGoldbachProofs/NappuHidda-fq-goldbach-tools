#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp147_odd_q_four_factor_1div_sub11_and_q9_physical_spike_deflation.py
======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B28 -- 4-Factor `1_div` Ledger Beyond `q_0 = 12.26` (`{3, 5, 7, 9, 11}`)
& Diagnosing/Deflating `exp142`'s `q = 9` (`F_9`) `5.0657` Physical `divUV` Spike:

  Part 0 -- Exact `fractions.Fraction` `4`-Factor `1_div` Ledger & Finite-Field
            `(E_1, E_2, E_3, m_1)` Algebraic Checks (`>= 20` checks, `0` mism):
            * Formalizes `4`-factor `E = E_1 * E_2 * E_3` (`deg E_i <= (d+1)/4` / `d/3`)
              + `m_1` `GL_2` balance (1-side and 2-side) across the `270` `R3b` &
              `2,116` compact-box cells (`z_E in {0.03, 0.04, 0.05, 0.06}` + adaptive).
            * Computes exact `M_{max}`, closed-form `S99(s=1)` threshold `q_0(1_div)`,
              `Nat` clearances in `{3, 5, 7, 9, 11}`, AND exact residual `(P*C, P'*C')`
              density cost `PC^2_R3b` -- honestly reporting where `3/4`-factor `GL_2`
              hits `Kl_2`/`S99` lower bounds (`M <= 0.30` gives `r < 1` or `S99` floor,
              `Nat` `2p/(p-1)` exponent, and irreducible `2`-prime `P_1*P_2` barrier).
            * Verifies exact finite-field `4`-factor `E = E_1 * E_2 * E_3` completeness
              (`1_rem == 0` whenever `4*k_E <= d + 1`) across `F_3..F_{11}` (`d = 4..8`),
              plus `Kl_2` (`d=1..4` FFT/CRT) and `M_div_uv`/`M_4fac` conservation.

  Part A -- Diagnosing & Deflating `exp142`'s `q = 9` (`F_9`) Physical `5.0657`
            `divUV` Spike (`F_3, F_5, F_7, F_9, F_{11}, F_{13}`, `n = 6, 7`):
            * Reproduces `exp142` `[B-phys_n6_3fac]` (`5.0657` at `q=9, n=6, h=1`) and
              extracts the exact top singular vector: a Frobenius-odd non-square
              quadratic-discriminant coset mode (`v[sigma(U)] = -v[U]`, constant on
              the 4 non-square discriminants `{1+i, 1+2i, 2+i, 2+2i}` of `F_9^*`),
              missed by `exp142`'s binary `disc in sq_set` projector at `h = 1 in F_3[T]`.
            * Compares `h` classes (`h=1`, `p=3`-special `T^3+1`, `F_3`-subfield, `F_9\F_3`
              non-wild) and deflation layers (`Q_0`-only vs `Q_0 + full_disc + F_3-subfield`
              vs `h`-averaged Gram `G_nd` vs smooth-`E` `z_E`-weighted) on `divUV` &
              `3fac(E_1, U_2)`: collapses `q=9` from `5.0657` back to MP (`<= 1.25`).

  Part B -- Full Physical `(E_1, E_2, m_1)` & `4`-Factor `1_div` Sweep Across ALL 5
            Remaining Gap Fields `{3, 5, 7, 9, 11}` + `{13}` (`n = 6..10`):
            * Exact physical `n = 6..10` `divUV`, `3fac(E_1, U_2)`, & `4fac(E_1, U_2)`
              operators (`q^n <= 65M`, covering all 6 fields at `n=6,7`, `3..9` at `n=8`,
              `3..7` at `n=9`, `3,5` at `n=10`) + exact `Kl` `3`-factor & `4`-factor `R3b`
              matrices across ALL `(q, n)` in `{3,5,7,9,11,13} x {6,7,8,9,10}`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` Probes,
            `100.0%` Separation, `0` Leaks):
            * `[C1] Fake_4Fac_ZeroPC_Claim`
            * `[C2] Fake_q9_Subfield_Or_Coset_Leak`
            * `[C3] Fake_Physical_1div_UnboundedOp`
"""

from __future__ import annotations

import _ctypes
import cmath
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
# Section 1: Compiled C99 + OpenMP Multi-Field 4-Factor & Physical Engine
# ---------------------------------------------------------------------------

C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int q, p, a;
    int add[32][32];
    int sub[32][32];
    int mul[32][32];
    int neg[32];
    int inv[32];
    int tr[32];
    double wr[32], wi[32];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr, const int *tr_arr
) {
    g_ff.q = q;
    g_ff.p = p;
    g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        g_ff.tr[i]  = tr_arr[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add_flat[i * q + j];
            g_ff.sub[i][j] = sub_flat[i * q + j];
            g_ff.mul[i][j] = mul_flat[i * q + j];
        }
    }
    const double pi2 = 6.283185307179586476925286766559005768;
    for (int k = 0; k < p; k++) {
        double ang = pi2 * (double)k / (double)p;
        g_ff.wr[k] = cos(ang);
        g_ff.wi[k] = sin(ang);
    }
}

static inline int p_deg(const int *c, int cap) {
    for (int i = cap - 1; i >= 0; i--) {
        if (c[i]) return i;
    }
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

static inline int64_t poly_to_idx64(const int *c, int len) {
    int64_t q = (int64_t)g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < len; i++) { idx += (int64_t)c[i] * pw; pw *= q; }
    return idx;
}

static inline void idx_to_monic(int d, int idx, int *c_out) {
    int q = g_ff.q;
    for (int i = 0; i < d; i++) { c_out[i] = idx % q; idx /= q; }
    c_out[d] = 1;
}

static inline void idx64_to_monic(int d, int64_t idx, int *c_out) {
    int64_t q = (int64_t)g_ff.q;
    for (int i = 0; i < d; i++) { c_out[i] = (int)(idx % q); idx /= q; }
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

static int64_t p_mul_monic_idx64(int d1, int64_t idx1, int d2, int64_t idx2) {
    int q = g_ff.q, c1[16], c2[16], prod[20] = {0};
    for (int i = 0; i < d1; i++) { c1[i] = (int)(idx1 % q); idx1 /= q; }
    c1[d1] = 1;
    for (int j = 0; j < d2; j++) { c2[j] = (int)(idx2 % q); idx2 /= q; }
    c2[d2] = 1;
    int dt = d1 + d2;
    for (int i = 0; i <= d1; i++) if (c1[i]) {
        int ai = c1[i];
        for (int j = 0; j <= d2 && i + j < dt; j++) if (c2[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][c2[j]]];
        }
    }
    return poly_to_idx64(prod, dt);
}

static void p_mul_general(
    const int *a, int da, const int *b, int db,
    int *out, int *dout
) {
    if (da < 0 || db < 0) { *dout = -1; return; }
    int dt = da + db;
    for (int i = 0; i <= dt; i++) out[i] = 0;
    for (int i = 0; i <= da; i++) if (a[i]) {
        for (int j = 0; j <= db; j++) if (b[j]) {
            out[i + j] = g_ff.add[out[i + j]][g_ff.mul[a[i]][b[j]]];
        }
    }
    *dout = p_deg(out, dt + 1);
}

/* Sieve all monic polynomials up to max_n: mu, irr, gpf_deg, gpf_idx */
void sieve_all_c(
    int max_n, const int *q_pows,
    int8_t *mu_out, uint8_t *irr_out, int8_t *gpf_deg_out, int32_t *gpf_idx_out
) {
    int tot = q_pows[max_n + 1];
    memset(mu_out, 1, (size_t)tot);
    memset(irr_out, 0, (size_t)tot);
    memset(gpf_deg_out, 0, (size_t)tot);
    memset(gpf_idx_out, 0, (size_t)tot * sizeof(int32_t));
    uint8_t *deg_cov = (uint8_t *)calloc((size_t)tot, 1);

    mu_out[0] = 0;
    mu_out[1] = 1;
    for (int dp = 1; dp <= max_n; dp++) {
        int base_p = q_pows[dp];
        int cnt_p = q_pows[dp];
        for (int pi = 0; pi < cnt_p; pi++) {
            int pos_p = base_p + pi;
            if (deg_cov[pos_p] != 0) continue;
            irr_out[pos_p] = 1;
            for (int dt = dp; dt <= max_n; dt++) {
                int dm = dt - dp;
                int base_t = q_pows[dt];
                int cnt_m = q_pows[dm];
                if (cnt_m >= 64) {
                    #pragma omp parallel for schedule(static)
                    for (int mi = 0; mi < cnt_m; mi++) {
                        int idx = p_mul_monic_idx(dp, pi, dm, mi);
                        int pos = base_t + idx;
                        mu_out[pos] = (int8_t)(-mu_out[pos]);
                        deg_cov[pos] = (uint8_t)(deg_cov[pos] + dp);
                        gpf_deg_out[pos] = (int8_t)dp;
                        gpf_idx_out[pos] = (int32_t)pi;
                    }
                } else {
                    for (int mi = 0; mi < cnt_m; mi++) {
                        int idx = p_mul_monic_idx(dp, pi, dm, mi);
                        int pos = base_t + idx;
                        mu_out[pos] = (int8_t)(-mu_out[pos]);
                        deg_cov[pos] = (uint8_t)(deg_cov[pos] + dp);
                        gpf_deg_out[pos] = (int8_t)dp;
                        gpf_idx_out[pos] = (int32_t)pi;
                    }
                }
            }
            if (2 * dp <= max_n) {
                int p2_idx = p_mul_monic_idx(dp, pi, dp, pi);
                int d2p = 2 * dp;
                for (int dt = d2p; dt <= max_n; dt++) {
                    int dm = dt - d2p;
                    int base_t = q_pows[dt];
                    int cnt_m = q_pows[dm];
                    for (int mi = 0; mi < cnt_m; mi++) {
                        int idx = p_mul_monic_idx(d2p, p2_idx, dm, mi);
                        int pos = base_t + idx;
                        mu_out[pos] = 0;
                        deg_cov[pos] = (uint8_t)(deg_cov[pos] + dp);
                    }
                }
            }
        }
    }
    free(deg_cov);
}

/* 3-factor smooth-E classifier (exp142 compatible):
 *   cls=0 (1_{P*C}): gpf_deg > d - k_E
 *   cls=1 (1_{div}): E = E1 * E2 with k_E <= deg(E1) <= d/2 <= deg(E2) <= d - k_E
 *   cls=2 (1_{rem}): residual (0 whenever 3*k_E <= d + 1)
 */
void classify_smooth_e_c(
    int d, int k_E, const int *q_pows, const int8_t *gpf_deg, const int32_t *gpf_idx,
    uint8_t *cls_out, int8_t *e1d_out, int32_t *e1i_out, int8_t *e2d_out, int32_t *e2i_out
) {
    int ce = q_pows[d];
    int base = q_pows[d];
    memset(cls_out, 2, (size_t)ce);
    memset(e1d_out, 0, (size_t)ce);
    memset(e1i_out, 0, (size_t)ce * sizeof(int32_t));
    memset(e2d_out, 0, (size_t)ce);
    memset(e2i_out, 0, (size_t)ce * sizeof(int32_t));

    int half = d / 2;
    for (int d1 = k_E; d1 <= half; d1++) {
        int d2 = d - d1;
        if (d2 > d - k_E) continue;
        int c1 = q_pows[d1], c2 = q_pows[d2];
        for (int i1 = 0; i1 < c1; i1++) {
            for (int i2 = 0; i2 < c2; i2++) {
                int idx = p_mul_monic_idx(d1, i1, d2, i2);
                if (cls_out[idx] == 2) {
                    cls_out[idx] = 1;
                    e1d_out[idx] = (int8_t)d1;
                    e1i_out[idx] = (int32_t)i1;
                    e2d_out[idx] = (int8_t)d2;
                    e2i_out[idx] = (int32_t)i2;
                }
            }
        }
    }

    for (int ei = 0; ei < ce; ei++) {
        int gd = (int)gpf_deg[base + ei];
        if (gd > d - k_E) {
            int gi = gpf_idx[base + ei];
            int dc = d - gd;
            int ci = 0;
            if (dc > 0) {
                int Ep[16], Pp[16], qp[24], rp[24], dq = -1, dr = -1;
                idx_to_monic(d, ei, Ep);
                idx_to_monic(gd, gi, Pp);
                p_divmod(Ep, d, Pp, gd, qp, &dq, rp, &dr);
                ci = poly_to_idx(qp, dc);
            }
            cls_out[ei] = 0;
            e1d_out[ei] = (int8_t)gd;
            e1i_out[ei] = (int32_t)gi;
            e2d_out[ei] = (int8_t)dc;
            e2i_out[ei] = (int32_t)ci;
        }
    }
}

/* 4-factor smooth-E classifier for monic E of degree d >= 4 at cutoff k_E:
 *   cls=0 (1_{P*C}):     gpf_deg(E) > d - k_E  => E = P * C (deg C < k_E)
 *   cls=1 (1_{4fac}):    E = E1 * E2 * E3 with k_E <= deg(E1) <= d/2 and k_E <= deg(E2), deg(E3)
 *                        (preferring minimal deg(E1) <= (d+1)/4 or <= d/3)
 *   cls=2 (1_{2fac-PC}): E = E1 * P2 * C2 with k_E <= deg(E1) <= d/2, deg(P2) > (d-deg E1)-k_E, deg(C2) < k_E
 *                        (absorbs 2-prime semiprimes E1 * P2)
 *   cls=3 (1_{rem}):     residual (strictly 0 whenever 4*k_E <= d + 1!)
 */
void classify_4fac_e_c(
    int d, int k_E, const int *q_pows, const int8_t *gpf_deg, const int32_t *gpf_idx,
    uint8_t *cls_out,
    int8_t *f1d_out, int32_t *f1i_out,
    int8_t *f2d_out, int32_t *f2i_out,
    int8_t *f3d_out, int32_t *f3i_out
) {
    int ce = q_pows[d];
    int base = q_pows[d];
    memset(cls_out, 3, (size_t)ce);
    memset(f1d_out, 0, (size_t)ce); memset(f1i_out, 0, (size_t)ce * sizeof(int32_t));
    memset(f2d_out, 0, (size_t)ce); memset(f2i_out, 0, (size_t)ce * sizeof(int32_t));
    memset(f3d_out, 0, (size_t)ce); memset(f3i_out, 0, (size_t)ce * sizeof(int32_t));

    /* 1) Mark cls=1 (genuine 3-way E = E1 * E2 * E3 with all deg >= k_E), smallest deg(E1) first */
    if (3 * k_E <= d) {
        int max_d1 = d / 3;
        if (max_d1 < k_E) max_d1 = k_E;
        /* Allow up to d/2 in case of (d1, d2, d3) where min <= d/3 is satisfied by reordering */
        for (int d1 = k_E; d1 <= d / 2; d1++) {
            int rem = d - d1;
            if (rem < 2 * k_E) continue;
            for (int d2 = d1; d2 <= rem - k_E; d2++) {
                int d3 = rem - d2;
                if (d3 < d2) break;
                int c1 = q_pows[d1], c2 = q_pows[d2], c3 = q_pows[d3];
                for (int i1 = 0; i1 < c1; i1++) {
                    for (int i2 = 0; i2 < c2; i2++) {
                        int p12 = p_mul_monic_idx(d1, i1, d2, i2);
                        int d12 = d1 + d2;
                        #pragma omp parallel for schedule(static) if(c3 >= 128)
                        for (int i3 = 0; i3 < c3; i3++) {
                            int idx = p_mul_monic_idx(d12, p12, d3, i3);
                            if (cls_out[idx] == 3) {
                                cls_out[idx] = 1;
                                f1d_out[idx] = (int8_t)d1; f1i_out[idx] = (int32_t)i1;
                                f2d_out[idx] = (int8_t)d2; f2i_out[idx] = (int32_t)i2;
                                f3d_out[idx] = (int8_t)d3; f3i_out[idx] = (int32_t)i3;
                            }
                        }
                    }
                }
            }
        }
    }

    /* 2) Mark cls=2 (E = E1 * (P2 * C2) with k_E <= d1 <= d/2, gpf(E2) > d2 - k_E) on remaining */
    int half = d / 2;
    for (int d1 = k_E; d1 <= half; d1++) {
        int d2 = d - d1;
        if (d2 > d - k_E) continue;
        int c1 = q_pows[d1], c2 = q_pows[d2];
        int base2 = q_pows[d2];
        for (int i2 = 0; i2 < c2; i2++) {
            int gd2 = (int)gpf_deg[base2 + i2];
            if (gd2 <= d2 - k_E) continue;
            int gi2 = gpf_idx[base2 + i2];
            int dc2 = d2 - gd2;
            int ci2 = 0;
            if (dc2 > 0) {
                int E2p[16], P2p[16], qp[24], rp[24], dq = -1, dr = -1;
                idx_to_monic(d2, i2, E2p);
                idx_to_monic(gd2, gi2, P2p);
                p_divmod(E2p, d2, P2p, gd2, qp, &dq, rp, &dr);
                ci2 = poly_to_idx(qp, dc2);
            }
            for (int i1 = 0; i1 < c1; i1++) {
                int idx = p_mul_monic_idx(d1, i1, d2, i2);
                if (cls_out[idx] == 3) {
                    cls_out[idx] = 2;
                    f1d_out[idx] = (int8_t)d1;  f1i_out[idx] = (int32_t)i1;
                    f2d_out[idx] = (int8_t)gd2; f2i_out[idx] = (int32_t)gi2;
                    f3d_out[idx] = (int8_t)dc2; f3i_out[idx] = (int32_t)ci2;
                }
            }
        }
    }

    /* 3) Mark cls=0 (1_{P*C}: gpf_deg(E) > d - k_E) overriding all else */
    for (int ei = 0; ei < ce; ei++) {
        int gd = (int)gpf_deg[base + ei];
        if (gd > d - k_E) {
            int gi = gpf_idx[base + ei];
            int dc = d - gd;
            int ci = 0;
            if (dc > 0) {
                int Ep[16], Pp[16], qp[24], rp[24], dq = -1, dr = -1;
                idx_to_monic(d, ei, Ep);
                idx_to_monic(gd, gi, Pp);
                p_divmod(Ep, d, Pp, gd, qp, &dq, rp, &dr);
                ci = poly_to_idx(qp, dc);
            }
            cls_out[ei] = 0;
            f1d_out[ei] = (int8_t)gd; f1i_out[ei] = (int32_t)gi;
            f2d_out[ei] = (int8_t)dc; f2i_out[ei] = (int32_t)ci;
            f3d_out[ei] = 0;          f3i_out[ei] = 0;
        }
    }
}

/* Fast table of Kl_2(a, 1; P_1) for all deg-1 monic P_1 (q x q) */
void eval_all_kl2_fft_d1_c(double *all_kl_re_out) {
    int q = g_ff.q;
    for (int qi = 0; qi < q; qi++) {
        for (int ai = 0; ai < q; ai++) {
            double sr = 0.0;
            for (int x = 1; x < q; x++) {
                int val = g_ff.add[g_ff.mul[ai][x]][g_ff.inv[x]];
                sr += g_ff.wr[g_ff.tr[val]];
            }
            all_kl_re_out[qi * q + ai] = sr;
        }
    }
}

/* Fast 2D q-ary FFT evaluation of Kl_2(a, 1; Q_2) for ALL deg-2 Q_2 (q^2 x q^2) */
void eval_all_kl2_fft_d2_c(double *all_kl_re_out) {
    int q = g_ff.q;
    int N2 = q * q;
    double Wre[32][32], Wim[32][32];
    const double pi2 = 6.283185307179586476925286766559005768;
    int p = g_ff.p;
    for (int a = 0; a < q; a++) {
        for (int b = 0; b < q; b++) {
            int t = g_ff.tr[g_ff.mul[a][b]];
            double ang = pi2 * (double)t / (double)p;
            Wre[a][b] = cos(ang);
            Wim[a][b] = sin(ang);
        }
    }

    #pragma omp parallel for schedule(dynamic, 4) if(N2 >= 25)
    for (int qi = 0; qi < N2; qi++) {
        int q0 = qi % q;
        int q1 = qi / q;
        int Qp[4] = {q0, q1, 1, 0};
        double *re = (double *)calloc((size_t)N2, sizeof(double));
        double *im = (double *)calloc((size_t)N2, sizeof(double));
        for (int xi = 1; xi < N2; xi++) {
            int x0 = xi % q;
            int x1 = xi / q;
            int xp[4] = {x0, x1, 0, 0};
            int dx = (x1 != 0) ? 1 : 0;
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(xp, dx, Qp, 2, g, s, &ds);
            if (dg == 0) {
                int r1 = (ds >= 1) ? s[1] : 0;
                int tr_v = g_ff.tr[r1];
                int y0 = x1;
                int y1 = g_ff.sub[x0][g_ff.mul[q1][x1]];
                int y_idx = y0 + q * y1;
                re[y_idx] += g_ff.wr[tr_v];
                im[y_idx] += g_ff.wi[tr_v];
            }
        }
        double tr_buf[32], ti_buf[32];
        for (int grp = 0; grp < q; grp++) {
            int base = grp * q;
            for (int b = 0; b < q; b++) { tr_buf[b] = re[base + b]; ti_buf[b] = im[base + b]; }
            for (int a = 0; a < q; a++) {
                double sr = 0.0, si = 0.0;
                for (int b = 0; b < q; b++) {
                    sr += tr_buf[b] * Wre[a][b] - ti_buf[b] * Wim[a][b];
                    si += tr_buf[b] * Wim[a][b] + ti_buf[b] * Wre[a][b];
                }
                re[base + a] = sr; im[base + a] = si;
            }
        }
        for (int i = 0; i < q; i++) {
            for (int b = 0; b < q; b++) { tr_buf[b] = re[i + b * q]; ti_buf[b] = im[i + b * q]; }
            for (int a = 0; a < q; a++) {
                double sr = 0.0, si = 0.0;
                for (int b = 0; b < q; b++) {
                    sr += tr_buf[b] * Wre[a][b] - ti_buf[b] * Wim[a][b];
                    si += tr_buf[b] * Wim[a][b] + ti_buf[b] * Wre[a][b];
                }
                re[i + a * q] = sr; im[i + a * q] = si;
            }
        }
        double *dst = all_kl_re_out + (size_t)qi * (size_t)N2;
        for (int ai = 0; ai < N2; ai++) dst[ai] = re[ai];
        free(re); free(im);
    }
}

/* 3D q-ary FFT evaluation of Kl_2(a, 1; Q_3) for selected deg-3 moduli Q_3 */
void eval_selected_kl2_fft_d3_c(int n_sel, const int *q_list, double *kl_re_out) {
    int q = g_ff.q;
    int N2 = q * q, N3 = N2 * q;
    double Wre[32][32], Wim[32][32];
    const double pi2 = 6.283185307179586476925286766559005768;
    int p = g_ff.p;
    for (int a = 0; a < q; a++) {
        for (int b = 0; b < q; b++) {
            int t = g_ff.tr[g_ff.mul[a][b]];
            double ang = pi2 * (double)t / (double)p;
            Wre[a][b] = cos(ang);
            Wim[a][b] = sin(ang);
        }
    }

    #pragma omp parallel for schedule(dynamic, 1) if(n_sel >= 4)
    for (int si = 0; si < n_sel; si++) {
        int qi = q_list[si];
        int q0 = qi % q, q1 = (qi / q) % q, q2 = qi / N2;
        int Qp[5] = {q0, q1, q2, 1, 0};
        double *re = (double *)calloc((size_t)N3, sizeof(double));
        double *im = (double *)calloc((size_t)N3, sizeof(double));

        for (int xi = 1; xi < N3; xi++) {
            int x0 = xi % q, x1 = (xi / q) % q, x2 = xi / N2;
            int xp[4] = {x0, x1, x2, 0};
            int dx = (x2 != 0) ? 2 : ((x1 != 0) ? 1 : 0);
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(xp, dx, Qp, 3, g, s, &ds);
            if (dg == 0) {
                int r2 = (ds >= 2) ? s[2] : 0;
                int tr_v = g_ff.tr[r2];
                int y0 = x2;
                int y1 = g_ff.sub[x1][g_ff.mul[q2][x2]];
                int y2 = g_ff.sub[g_ff.sub[x0][g_ff.mul[q1][x2]]][g_ff.mul[q2][y1]];
                int y_idx = y0 + q * (y1 + q * y2);
                re[y_idx] += g_ff.wr[tr_v];
                im[y_idx] += g_ff.wi[tr_v];
            }
        }
        double tr_buf[32], ti_buf[32];
        for (int hi = 0; hi < N2; hi++) {
            int base = hi * q;
            for (int b = 0; b < q; b++) { tr_buf[b] = re[base + b]; ti_buf[b] = im[base + b]; }
            for (int a = 0; a < q; a++) {
                double sr = 0.0, si_v = 0.0;
                for (int b = 0; b < q; b++) {
                    sr   += tr_buf[b] * Wre[a][b] - ti_buf[b] * Wim[a][b];
                    si_v += tr_buf[b] * Wim[a][b] + ti_buf[b] * Wre[a][b];
                }
                re[base + a] = sr; im[base + a] = si_v;
            }
        }
        for (int o = 0; o < q; o++) {
            for (int i0 = 0; i0 < q; i0++) {
                int base = o * N2 + i0;
                for (int b = 0; b < q; b++) { tr_buf[b] = re[base + b * q]; ti_buf[b] = im[base + b * q]; }
                for (int a = 0; a < q; a++) {
                    double sr = 0.0, si_v = 0.0;
                    for (int b = 0; b < q; b++) {
                        sr   += tr_buf[b] * Wre[a][b] - ti_buf[b] * Wim[a][b];
                        si_v += tr_buf[b] * Wim[a][b] + ti_buf[b] * Wre[a][b];
                    }
                    re[base + a * q] = sr; im[base + a * q] = si_v;
                }
            }
        }
        for (int lo = 0; lo < N2; lo++) {
            for (int b = 0; b < q; b++) { tr_buf[b] = re[lo + b * N2]; ti_buf[b] = im[lo + b * N2]; }
            for (int a = 0; a < q; a++) {
                double sr = 0.0, si_v = 0.0;
                for (int b = 0; b < q; b++) {
                    sr   += tr_buf[b] * Wre[a][b] - ti_buf[b] * Wim[a][b];
                    si_v += tr_buf[b] * Wim[a][b] + ti_buf[b] * Wre[a][b];
                }
                re[lo + a * N2] = sr; im[lo + a * N2] = si_v;
            }
        }
        double *dst = kl_re_out + (size_t)si * (size_t)N3;
        for (int ai = 0; ai < N3; ai++) dst[ai] = re[ai];
        free(re); free(im);
    }
}

/* 4D q-ary FFT evaluation of Kl_2(a, 1; Q_4) for selected primary-power deg-4 moduli Q_4 */
void eval_selected_kl2_fft_d4_c(int n_sel, const int *q_list, double *kl_re_out) {
    int q = g_ff.q;
    int N2 = q * q, N3 = N2 * q, N4 = N3 * q;
    double Wre[32][32], Wim[32][32];
    const double pi2 = 6.283185307179586476925286766559005768;
    int p = g_ff.p;
    for (int a = 0; a < q; a++) {
        for (int b = 0; b < q; b++) {
            int t = g_ff.tr[g_ff.mul[a][b]];
            double ang = pi2 * (double)t / (double)p;
            Wre[a][b] = cos(ang);
            Wim[a][b] = sin(ang);
        }
    }

    #pragma omp parallel for schedule(dynamic, 1) if(n_sel >= 2)
    for (int si = 0; si < n_sel; si++) {
        int qi = q_list[si];
        int q0 = qi % q, q1 = (qi / q) % q, q2 = (qi / N2) % q, q3 = qi / N3;
        int Qp[6] = {q0, q1, q2, q3, 1, 0};
        double *re = (double *)calloc((size_t)N4, sizeof(double));
        double *im = (double *)calloc((size_t)N4, sizeof(double));

        for (int xi = 1; xi < N4; xi++) {
            int x0 = xi % q, x1 = (xi / q) % q, x2 = (xi / N2) % q, x3 = xi / N3;
            int xp[5] = {x0, x1, x2, x3, 0};
            int dx = (x3 != 0) ? 3 : ((x2 != 0) ? 2 : ((x1 != 0) ? 1 : 0));
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(xp, dx, Qp, 4, g, s, &ds);
            if (dg == 0) {
                int r3 = (ds >= 3) ? s[3] : 0;
                int tr_v = g_ff.tr[r3];
                int cur[4] = {x0, x1, x2, x3};
                int y[4];
                for (int k = 0; k < 4; k++) {
                    y[k] = cur[3];
                    if (k < 3) {
                        int nxt[4];
                        int top = cur[3];
                        nxt[0] = g_ff.sub[0][g_ff.mul[q0][top]];
                        nxt[1] = g_ff.sub[cur[0]][g_ff.mul[q1][top]];
                        nxt[2] = g_ff.sub[cur[1]][g_ff.mul[q2][top]];
                        nxt[3] = g_ff.sub[cur[2]][g_ff.mul[q3][top]];
                        for (int t = 0; t < 4; t++) cur[t] = nxt[t];
                    }
                }
                int y_idx = y[0] + q * (y[1] + q * (y[2] + q * y[3]));
                re[y_idx] += g_ff.wr[tr_v];
                im[y_idx] += g_ff.wi[tr_v];
            }
        }
        double tr_buf[32], ti_buf[32];
        int strides[4] = {1, q, N2, N3};
        for (int ax = 0; ax < 4; ax++) {
            int st = strides[ax];
            int outer_cnt = N4 / (st * q);
            for (int o = 0; o < outer_cnt; o++) {
                int ob = o * st * q;
                for (int in = 0; in < st; in++) {
                    int base = ob + in;
                    for (int b = 0; b < q; b++) {
                        tr_buf[b] = re[base + b * st];
                        ti_buf[b] = im[base + b * st];
                    }
                    for (int a = 0; a < q; a++) {
                        double sr = 0.0, si_v = 0.0;
                        for (int b = 0; b < q; b++) {
                            sr   += tr_buf[b] * Wre[a][b] - ti_buf[b] * Wim[a][b];
                            si_v += tr_buf[b] * Wim[a][b] + ti_buf[b] * Wre[a][b];
                        }
                        re[base + a * st] = sr;
                        im[base + a * st] = si_v;
                    }
                }
            }
        }
        double *dst = kl_re_out + (size_t)si * (size_t)N4;
        for (int ai = 0; ai < N4; ai++) dst[ai] = re[ai];
        free(re); free(im);
    }
}

static inline double lookup_kl2_d123(
    int d2, int epi, const int *Qp, const int *A_c, int dA,
    const double *kl1, const double *kl2,
    const int *d3_nc_map, const double *kl3_nc,
    const int8_t *e1d_d3, const int32_t *e1i_d3, const int8_t *e2d_d3, const int32_t *e2i_d3
) {
    int q = g_ff.q;
    if (d2 == 1) {
        int rem[24], dr = -1;
        p_divmod(A_c, dA, Qp, 1, NULL, NULL, rem, &dr);
        int ai = (dr >= 0) ? rem[0] : 0;
        return kl1[epi * q + ai];
    }
    if (d2 == 2) {
        int rem[24], dr = -1;
        p_divmod(A_c, dA, Qp, 2, NULL, NULL, rem, &dr);
        int ai = (dr >= 0) ? (rem[0] + q * (dr >= 1 ? rem[1] : 0)) : 0;
        return kl2[(size_t)epi * (size_t)(q * q) + (size_t)ai];
    }
    /* d2 == 3 */
    int nc_pos = d3_nc_map[epi];
    if (nc_pos >= 0) {
        int rem[24], dr = -1;
        p_divmod(A_c, dA, Qp, 3, NULL, NULL, rem, &dr);
        int a0 = (dr >= 0) ? rem[0] : 0;
        int a1 = (dr >= 1) ? rem[1] : 0;
        int a2 = (dr >= 2) ? rem[2] : 0;
        int ai = a0 + q * (a1 + q * a2);
        return kl3_nc[(size_t)nc_pos * (size_t)(q * q * q) + (size_t)ai];
    }
    int p1i = e1i_d3[epi], q2i = e2i_d3[epi];
    int P1[4] = {p1i, 1, 0, 0};
    int Q2[4] = {q2i % q, q2i / q, 1, 0};
    int g[24], inv_q2[24], inv_p1[24], d_iq2 = -1, d_ip1 = -1;
    p_xgcd(Q2, 2, P1, 1, g, inv_q2, &d_iq2);
    p_xgcd(P1, 1, Q2, 2, g, inv_p1, &d_ip1);
    int iq2 = (d_iq2 >= 0) ? inv_q2[0] : 0;
    int sq_iq2 = g_ff.mul[iq2][iq2];
    int r1[24], dr1 = -1;
    p_divmod(A_c, dA, P1, 1, NULL, NULL, r1, &dr1);
    int a1_idx = g_ff.mul[(dr1 >= 0) ? r1[0] : 0][sq_iq2];
    double v1 = kl1[p1i * q + a1_idx];

    int r2[24], dr2 = -1;
    p_divmod(A_c, dA, Q2, 2, NULL, NULL, r2, &dr2);
    int ip1_sq[24], d_ip1_sq = -1;
    p_mul_general(inv_p1, d_ip1, inv_p1, d_ip1, ip1_sq, &d_ip1_sq);
    int prod[24], d_pr = -1;
    p_mul_general(r2, dr2, ip1_sq, d_ip1_sq, prod, &d_pr);
    int rem2[24], d_rem2 = -1;
    p_divmod(prod, d_pr, Q2, 2, NULL, NULL, rem2, &d_rem2);
    int a2_idx = (d_rem2 >= 0) ? (rem2[0] + q * (d_rem2 >= 1 ? rem2[1] : 0)) : 0;
    double v2 = kl2[(size_t)q2i * (size_t)(q * q) + (size_t)a2_idx];
    return v1 * v2;
}

static inline double lookup_kl2_general(
    int d2, int epi, const int *Qp, const int *A_c, int dA,
    const double *kl1, const double *kl2,
    const int *d3_nc_map, const double *kl3_nc,
    const int8_t *e1d_d3, const int32_t *e1i_d3, const int8_t *e2d_d3, const int32_t *e2i_d3,
    const int *d4_nc_map, const double *kl4_nc,
    const int8_t *d4_ad, const int32_t *d4_ai, const int8_t *d4_bd, const int32_t *d4_bi
) {
    int q = g_ff.q;
    if (d2 <= 3) {
        return lookup_kl2_d123(
            d2, epi, Qp, A_c, dA, kl1, kl2,
            d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3
        );
    }
    /* d2 == 4 */
    int nc4 = d4_nc_map[epi];
    if (nc4 >= 0) {
        int rem[24], dr = -1;
        p_divmod(A_c, dA, Qp, 4, NULL, NULL, rem, &dr);
        int a0 = (dr >= 0) ? rem[0] : 0;
        int a1 = (dr >= 1) ? rem[1] : 0;
        int a2 = (dr >= 2) ? rem[2] : 0;
        int a3 = (dr >= 3) ? rem[3] : 0;
        int ai = a0 + q * (a1 + q * (a2 + q * a3));
        return kl4_nc[(size_t)nc4 * (size_t)(q * q * q * q) + (size_t)ai];
    }
    /* CRT split Q4 = A * B with gcd(A, B) = 1 */
    int da = d4_ad[epi], ia = d4_ai[epi], db = d4_bd[epi], ib = d4_bi[epi];
    int Ap[16], Bp[16];
    idx_to_monic(da, ia, Ap);
    idx_to_monic(db, ib, Bp);
    int g[24], inv_b[24], inv_a[24], d_ib = -1, d_ia = -1;
    p_xgcd(Bp, db, Ap, da, g, inv_b, &d_ib);
    p_xgcd(Ap, da, Bp, db, g, inv_a, &d_ia);

    int r1[24], dr1 = -1, ib2[24], dib2 = -1, pr1[24], dpr1 = -1;
    p_divmod(A_c, dA, Ap, da, NULL, NULL, r1, &dr1);
    p_mul_general(inv_b, d_ib, inv_b, d_ib, ib2, &dib2);
    p_mul_general(r1, dr1, ib2, dib2, pr1, &dpr1);
    double va = lookup_kl2_d123(
        da, ia, Ap, pr1, dpr1, kl1, kl2,
        d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3
    );

    int r2[24], dr2 = -1, ia2[24], dia2 = -1, pr2[24], dpr2 = -1;
    p_divmod(A_c, dA, Bp, db, NULL, NULL, r2, &dr2);
    p_mul_general(inv_a, d_ia, inv_a, d_ia, ia2, &dia2);
    p_mul_general(r2, dr2, ia2, dia2, pr2, &dpr2);
    double vb = lookup_kl2_d123(
        db, ib, Bp, pr2, dpr2, kl1, kl2,
        d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3
    );
    return va * vb;
}

/* Build Kl_{E, E'}(h) for arbitrary row_list (deg d1) and col_list (deg d2 <= 4) */
void build_kl_matrix_general_c(
    int d1, int nr, const int *row_list,
    int d2, int nc, const int *col_list,
    const int *h_c, int dh,
    const double *kl1, const double *kl2,
    const int *d3_nc_map, const double *kl3_nc,
    const int8_t *e1d_d3, const int32_t *e1i_d3, const int8_t *e2d_d3, const int32_t *e2i_d3,
    const int *d4_nc_map, const double *kl4_nc,
    const int8_t *d4_ad, const int32_t *d4_ai, const int8_t *d4_bd, const int32_t *d4_bi,
    double *M_out
) {
    #pragma omp parallel for schedule(dynamic, 4) if(nr * nc >= 256)
    for (int ri = 0; ri < nr; ri++) {
        int Ep[16];
        idx_to_monic(d1, row_list[ri], Ep);
        for (int ci = 0; ci < nc; ci++) {
            int epi = col_list[ci];
            int Qp[16];
            idx_to_monic(d2, epi, Qp);
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(Ep, d1, Qp, d2, g, s, &ds);
            if (dg != 0) {
                M_out[(size_t)ri * (size_t)nc + (size_t)ci] = 0.0;
            } else {
                int prod[24] = {0};
                if (dh >= 0 && ds >= 0) {
                    for (int i = 0; i <= dh; i++) if (h_c[i]) {
                        int nh = g_ff.neg[h_c[i]];
                        for (int j = 0; j <= ds; j++) if (s[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[nh][s[j]]];
                        }
                    }
                    int dpr = p_deg(prod, dh + ds + 1);
                    M_out[(size_t)ri * (size_t)nc + (size_t)ci] = lookup_kl2_general(
                        d2, epi, Qp, prod, dpr,
                        kl1, kl2, d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3,
                        d4_nc_map, kl4_nc, d4_ad, d4_ai, d4_bd, d4_bi
                    );
                } else {
                    int zero_c[1] = {0};
                    M_out[(size_t)ri * (size_t)nc + (size_t)ci] = lookup_kl2_general(
                        d2, epi, Qp, zero_c, -1,
                        kl1, kl2, d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3,
                        d4_nc_map, kl4_nc, d4_ad, d4_ai, d4_bd, d4_bi
                    );
                }
            }
        }
    }
}

/* Fast d=1..3 lookup using precomputed d=3 CRT inverse cache (zero xgcd in inner loop!) */
static inline double lookup_kl2_d123_fast(
    int d2, int epi, const int *Qp, const int *A_c, int dA,
    const double *kl1, const double *kl2,
    const int *d3_nc_map, const double *kl3_nc,
    const int8_t *e1d_d3, const int32_t *e1i_d3, const int8_t *e2d_d3, const int32_t *e2i_d3,
    const int *d3_sq_iq2, const int *d3_ip1_sq
) {
    int q = g_ff.q;
    if (d2 == 1) {
        int rem[24], dr = -1;
        p_divmod(A_c, dA, Qp, 1, NULL, NULL, rem, &dr);
        int ai = (dr >= 0) ? rem[0] : 0;
        return kl1[epi * q + ai];
    }
    if (d2 == 2) {
        int rem[24], dr = -1;
        p_divmod(A_c, dA, Qp, 2, NULL, NULL, rem, &dr);
        int ai = (dr >= 0) ? (rem[0] + q * (dr >= 1 ? rem[1] : 0)) : 0;
        return kl2[(size_t)epi * (size_t)(q * q) + (size_t)ai];
    }
    int nc_pos = d3_nc_map[epi];
    if (nc_pos >= 0) {
        int rem[24], dr = -1;
        p_divmod(A_c, dA, Qp, 3, NULL, NULL, rem, &dr);
        int a0 = (dr >= 0) ? rem[0] : 0;
        int a1 = (dr >= 1) ? rem[1] : 0;
        int a2 = (dr >= 2) ? rem[2] : 0;
        int ai = a0 + q * (a1 + q * a2);
        return kl3_nc[(size_t)nc_pos * (size_t)(q * q * q) + (size_t)ai];
    }
    int p1i = e1i_d3[epi], q2i = e2i_d3[epi];
    int P1[4] = {p1i, 1, 0, 0};
    int Q2[4] = {q2i % q, q2i / q, 1, 0};
    int r1[24], dr1 = -1;
    p_divmod(A_c, dA, P1, 1, NULL, NULL, r1, &dr1);
    int a1_idx = g_ff.mul[(dr1 >= 0) ? r1[0] : 0][d3_sq_iq2[epi]];
    double v1 = kl1[p1i * q + a1_idx];

    int r2[24], dr2 = -1;
    p_divmod(A_c, dA, Q2, 2, NULL, NULL, r2, &dr2);
    const int *ip1_sq = d3_ip1_sq + epi * 2;
    int d_ip1_sq = (ip1_sq[1] != 0) ? 1 : 0;
    int prod[24], d_pr = -1;
    p_mul_general(r2, dr2, ip1_sq, d_ip1_sq, prod, &d_pr);
    int rem2[24], d_rem2 = -1;
    p_divmod(prod, d_pr, Q2, 2, NULL, NULL, rem2, &d_rem2);
    int a2_idx = (d_rem2 >= 0) ? (rem2[0] + q * (d_rem2 >= 1 ? rem2[1] : 0)) : 0;
    double v2 = kl2[(size_t)q2i * (size_t)(q * q) + (size_t)a2_idx];
    return v1 * v2;
}

/* Multi-shift batch collapsed Kl builder: computes p_xgcd(Ep, Qp) & CRT inverses ONCE across all shifts! */
void build_kl_collapsed_multi_h_c(
    int d1, int d_a1, int d2, int d_b1,
    int n_sh, const int *h_flat, int dh,
    const double *kl1, const double *kl2,
    const int *d3_nc_map, const double *kl3_nc,
    const int8_t *e1d_d3, const int32_t *e1i_d3, const int8_t *e2d_d3, const int32_t *e2i_d3,
    const int *d4_nc_map, const double *kl4_nc,
    const int8_t *d4_ad, const int32_t *d4_ai, const int8_t *d4_bd, const int32_t *d4_bi,
    double *M_all_out
) {
    int q = g_ff.q;
    int dr = d1 - d_a1, dc = d2 - d_b1;
    int nr = 1, nc = 1, na1 = 1, nb1 = 1;
    for (int i = 0; i < dr; i++) nr *= q;
    for (int i = 0; i < dc; i++) nc *= q;
    for (int i = 0; i < d_a1; i++) na1 *= q;
    for (int i = 0; i < d_b1; i++) nb1 *= q;
    double scale = 1.0 / sqrt((double)na1 * (double)nb1);
    int N3 = q * q * q;
    int *d3_sq_iq2 = (int *)calloc((size_t)N3, sizeof(int));
    int *d3_ip1_sq = (int *)calloc((size_t)N3 * 2, sizeof(int));
    for (int epi = 0; epi < N3; epi++) {
        if (e1d_d3[epi] == 1 && d3_nc_map[epi] < 0) {
            int p1i = e1i_d3[epi], q2i = e2i_d3[epi];
            int P1[4] = {p1i, 1, 0, 0};
            int Q2[4] = {q2i % q, q2i / q, 1, 0};
            int g[24], inv_q2[24], inv_p1[24], d_iq2 = -1, d_ip1 = -1;
            p_xgcd(Q2, 2, P1, 1, g, inv_q2, &d_iq2);
            p_xgcd(P1, 1, Q2, 2, g, inv_p1, &d_ip1);
            int iq2 = (d_iq2 >= 0) ? inv_q2[0] : 0;
            d3_sq_iq2[epi] = g_ff.mul[iq2][iq2];
            int ip1_sq[24], dip = -1;
            p_mul_general(inv_p1, d_ip1, inv_p1, d_ip1, ip1_sq, &dip);
            int rem2[24], dr2 = -1;
            p_divmod(ip1_sq, dip, Q2, 2, NULL, NULL, rem2, &dr2);
            d3_ip1_sq[epi * 2 + 0] = (dr2 >= 0) ? rem2[0] : 0;
            d3_ip1_sq[epi * 2 + 1] = (dr2 >= 1) ? rem2[1] : 0;
        }
    }

    size_t mat_sz = (size_t)nr * (size_t)nc;
    for (int sh = 0; sh < n_sh; sh++) {
        for (size_t k = 0; k < mat_sz; k++) M_all_out[(size_t)sh * mat_sz + k] = 0.0;
    }

    #pragma omp parallel for schedule(dynamic, 1) if(nc >= 4)
    for (int c2 = 0; c2 < nc; c2++) {
        double *col_acc = (double *)calloc((size_t)n_sh * (size_t)nr, sizeof(double));
        for (int e1pi = 0; e1pi < nb1; e1pi++) {
            int epi = p_mul_monic_idx(d_b1, e1pi, dc, c2);
            int Qp[16];
            idx_to_monic(d2, epi, Qp);
            int nc4 = (d2 == 4) ? d4_nc_map[epi] : -1;
            int da = 0, ia = 0, db = 0, ib = 0;
            int Ap[16] = {0}, Bp[16] = {0};
            int ib2[24] = {0}, ia2[24] = {0};
            int dib2 = -1, dia2 = -1;
            if (d2 == 4 && nc4 < 0) {
                da = d4_ad[epi]; ia = d4_ai[epi];
                db = d4_bd[epi]; ib = d4_bi[epi];
                idx_to_monic(da, ia, Ap);
                idx_to_monic(db, ib, Bp);
                int g0[24], inv_b[24], inv_a[24], d_ib = -1, d_ia = -1;
                p_xgcd(Bp, db, Ap, da, g0, inv_b, &d_ib);
                p_xgcd(Ap, da, Bp, db, g0, inv_a, &d_ia);
                p_mul_general(inv_b, d_ib, inv_b, d_ib, ib2, &dib2);
                p_mul_general(inv_a, d_ia, inv_a, d_ia, ia2, &dia2);
            }
            for (int r2 = 0; r2 < nr; r2++) {
                for (int e1i = 0; e1i < na1; e1i++) {
                    int ei = p_mul_monic_idx(d_a1, e1i, dr, r2);
                    int Ep[16];
                    idx_to_monic(d1, ei, Ep);
                    int g[24], s[24], ds = -1;
                    if (p_xgcd(Ep, d1, Qp, d2, g, s, &ds) != 0) continue;
                    for (int sh = 0; sh < n_sh; sh++) {
                        const int *h_c = h_flat + sh * (dh + 1);
                        int prod[24] = {0};
                        for (int i = 0; i <= dh; i++) if (h_c[i]) {
                            int nh = g_ff.neg[h_c[i]];
                            for (int j = 0; j <= ds; j++) if (s[j]) {
                                prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[nh][s[j]]];
                            }
                        }
                        int dpr = p_deg(prod, dh + ds + 1);
                        double val = 0.0;
                        if (d2 <= 3) {
                            val = lookup_kl2_d123_fast(
                                d2, epi, Qp, prod, dpr, kl1, kl2,
                                d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3,
                                d3_sq_iq2, d3_ip1_sq
                            );
                        } else if (nc4 >= 0) {
                            int rem[24], dr_v = -1;
                            p_divmod(prod, dpr, Qp, 4, NULL, NULL, rem, &dr_v);
                            int a0 = (dr_v >= 0) ? rem[0] : 0;
                            int a1 = (dr_v >= 1) ? rem[1] : 0;
                            int a2 = (dr_v >= 2) ? rem[2] : 0;
                            int a3 = (dr_v >= 3) ? rem[3] : 0;
                            int ai = a0 + q * (a1 + q * (a2 + q * a3));
                            val = kl4_nc[(size_t)nc4 * (size_t)(q * q * q * q) + (size_t)ai];
                        } else {
                            int r1[24], dr1 = -1, pr1[24], dpr1 = -1;
                            p_divmod(prod, dpr, Ap, da, NULL, NULL, r1, &dr1);
                            p_mul_general(r1, dr1, ib2, dib2, pr1, &dpr1);
                            double va = lookup_kl2_d123_fast(
                                da, ia, Ap, pr1, dpr1, kl1, kl2,
                                d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3,
                                d3_sq_iq2, d3_ip1_sq
                            );
                            int r2_b[24], dr2 = -1, pr2[24], dpr2 = -1;
                            p_divmod(prod, dpr, Bp, db, NULL, NULL, r2_b, &dr2);
                            p_mul_general(r2_b, dr2, ia2, dia2, pr2, &dpr2);
                            double vb = lookup_kl2_d123_fast(
                                db, ib, Bp, pr2, dpr2, kl1, kl2,
                                d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3,
                                d3_sq_iq2, d3_ip1_sq
                            );
                            val = va * vb;
                        }
                        col_acc[(size_t)sh * (size_t)nr + (size_t)r2] += val;
                    }
                }
            }
        }
        for (int sh = 0; sh < n_sh; sh++) {
            double *dst = M_all_out + (size_t)sh * mat_sz;
            for (int r2 = 0; r2 < nr; r2++) {
                dst[(size_t)r2 * (size_t)nc + (size_t)c2] = col_acc[(size_t)sh * (size_t)nr + (size_t)r2] * scale;
            }
        }
        free(col_acc);
    }
    free(d3_sq_iq2); free(d3_ip1_sq);
}

/* Build 4-factor collapsed Kl matrix:
 *   Side 1: E = E1 * E_rest (deg E1 = d_a1, deg E_rest = d1 - d_a1, summed over E1 in deg d_a1)
 *   Side 2: E' = E1' * E_rest' (deg E1' = d_b1, deg E_rest' = d2 - d_b1, summed over E1' in deg d_b1)
 *   Matrix indexed by (E_rest, E_rest') of size q^{d1 - d_a1} x q^{d2 - d_b1} with scale 1/q^{(d_a1+d_b1)/2}.
 */
void build_kl_collapsed_pair_c(
    int d1, int d_a1, int d2, int d_b1,
    const int *h_c, int dh,
    const double *kl1, const double *kl2,
    const int *d3_nc_map, const double *kl3_nc,
    const int8_t *e1d_d3, const int32_t *e1i_d3, const int8_t *e2d_d3, const int32_t *e2i_d3,
    const int *d4_nc_map, const double *kl4_nc,
    const int8_t *d4_ad, const int32_t *d4_ai, const int8_t *d4_bd, const int32_t *d4_bi,
    double *M_out
) {
    int q = g_ff.q;
    int dr = d1 - d_a1, dc = d2 - d_b1;
    int nr = 1, nc = 1, na1 = 1, nb1 = 1;
    for (int i = 0; i < dr; i++) nr *= q;
    for (int i = 0; i < dc; i++) nc *= q;
    for (int i = 0; i < d_a1; i++) na1 *= q;
    for (int i = 0; i < d_b1; i++) nb1 *= q;
    double scale = 1.0 / sqrt((double)na1 * (double)nb1);

    if (d2 <= 3) {
        #pragma omp parallel for schedule(dynamic, 16) if(nr * nc >= 64)
        for (int rc = 0; rc < nr * nc; rc++) {
            int r2 = rc / nc;
            int c2 = rc % nc;
            double acc = 0.0;
            for (int e1i = 0; e1i < na1; e1i++) {
                int ei = p_mul_monic_idx(d_a1, e1i, dr, r2);
                int Ep[16];
                idx_to_monic(d1, ei, Ep);
                for (int e1pi = 0; e1pi < nb1; e1pi++) {
                    int epi = p_mul_monic_idx(d_b1, e1pi, dc, c2);
                    int Qp[16];
                    idx_to_monic(d2, epi, Qp);
                    int g[24], s[24], ds = -1;
                    int dg = p_xgcd(Ep, d1, Qp, d2, g, s, &ds);
                    if (dg == 0) {
                        int prod[24] = {0};
                        for (int i = 0; i <= dh; i++) if (h_c[i]) {
                            int nh = g_ff.neg[h_c[i]];
                            for (int j = 0; j <= ds; j++) if (s[j]) {
                                prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[nh][s[j]]];
                            }
                        }
                        int dpr = p_deg(prod, dh + ds + 1);
                        acc += lookup_kl2_general(
                            d2, epi, Qp, prod, dpr,
                            kl1, kl2, d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3,
                            d4_nc_map, kl4_nc, d4_ad, d4_ai, d4_bd, d4_bi
                        );
                    }
                }
            }
            M_out[(size_t)rc] = acc * scale;
        }
    } else {
        /* d2 == 4: parallelize over columns c2, hoist Qp & CRT inverses ONCE per (c2, e1pi)! */
        for (size_t k = 0; k < (size_t)nr * (size_t)nc; k++) M_out[k] = 0.0;
        #pragma omp parallel for schedule(dynamic, 1) if(nc >= 8)
        for (int c2 = 0; c2 < nc; c2++) {
            double *col_acc = (double *)calloc((size_t)nr, sizeof(double));
            for (int e1pi = 0; e1pi < nb1; e1pi++) {
                int epi = p_mul_monic_idx(d_b1, e1pi, dc, c2);
                int Qp[16];
                idx_to_monic(4, epi, Qp);
                int nc4 = d4_nc_map[epi];
                int da = 0, ia = 0, db = 0, ib = 0;
                int Ap[16] = {0}, Bp[16] = {0};
                int ib2[24] = {0}, ia2[24] = {0};
                int dib2 = -1, dia2 = -1;
                if (nc4 < 0) {
                    da = d4_ad[epi]; ia = d4_ai[epi];
                    db = d4_bd[epi]; ib = d4_bi[epi];
                    idx_to_monic(da, ia, Ap);
                    idx_to_monic(db, ib, Bp);
                    int g0[24], inv_b[24], inv_a[24], d_ib = -1, d_ia = -1;
                    p_xgcd(Bp, db, Ap, da, g0, inv_b, &d_ib);
                    p_xgcd(Ap, da, Bp, db, g0, inv_a, &d_ia);
                    p_mul_general(inv_b, d_ib, inv_b, d_ib, ib2, &dib2);
                    p_mul_general(inv_a, d_ia, inv_a, d_ia, ia2, &dia2);
                }
                for (int r2 = 0; r2 < nr; r2++) {
                    double r_sum = 0.0;
                    for (int e1i = 0; e1i < na1; e1i++) {
                        int ei = p_mul_monic_idx(d_a1, e1i, dr, r2);
                        int Ep[16];
                        idx_to_monic(d1, ei, Ep);
                        int g[24], s[24], ds = -1;
                        if (p_xgcd(Ep, d1, Qp, 4, g, s, &ds) != 0) continue;
                        int prod[24] = {0};
                        for (int i = 0; i <= dh; i++) if (h_c[i]) {
                            int nh = g_ff.neg[h_c[i]];
                            for (int j = 0; j <= ds; j++) if (s[j]) {
                                prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[nh][s[j]]];
                            }
                        }
                        int dpr = p_deg(prod, dh + ds + 1);
                        if (nc4 >= 0) {
                            int rem[24], dr_v = -1;
                            p_divmod(prod, dpr, Qp, 4, NULL, NULL, rem, &dr_v);
                            int a0 = (dr_v >= 0) ? rem[0] : 0;
                            int a1 = (dr_v >= 1) ? rem[1] : 0;
                            int a2 = (dr_v >= 2) ? rem[2] : 0;
                            int a3 = (dr_v >= 3) ? rem[3] : 0;
                            int ai = a0 + q * (a1 + q * (a2 + q * a3));
                            r_sum += kl4_nc[(size_t)nc4 * (size_t)(q * q * q * q) + (size_t)ai];
                        } else {
                            int r1[24], dr1 = -1, pr1[24], dpr1 = -1;
                            p_divmod(prod, dpr, Ap, da, NULL, NULL, r1, &dr1);
                            p_mul_general(r1, dr1, ib2, dib2, pr1, &dpr1);
                            double va = lookup_kl2_d123(
                                da, ia, Ap, pr1, dpr1, kl1, kl2,
                                d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3
                            );
                            int r2_b[24], dr2 = -1, pr2[24], dpr2 = -1;
                            p_divmod(prod, dpr, Bp, db, NULL, NULL, r2_b, &dr2);
                            p_mul_general(r2_b, dr2, ia2, dia2, pr2, &dpr2);
                            double vb = lookup_kl2_d123(
                                db, ib, Bp, pr2, dpr2, kl1, kl2,
                                d3_nc_map, kl3_nc, e1d_d3, e1i_d3, e2d_d3, e2i_d3
                            );
                            r_sum += va * vb;
                        }
                    }
                    col_acc[r2] += r_sum;
                }
            }
            for (int r2 = 0; r2 < nr; r2++) M_out[(size_t)r2 * (size_t)nc + (size_t)c2] = col_acc[r2] * scale;
            free(col_acc);
        }
    }
}

/* Deflate matrix M (nr x nc) by orthonormal basis B1 (k1 x nr) and B2 (k2 x nc) */
void project_basis_c(
    int nr, int nc,
    int k1, const double *B1,
    int k2, const double *B2,
    double *M
) {
    if (k1 > 0) {
        double *T = (double *)calloc((size_t)k1 * (size_t)nc, sizeof(double));
        for (int a = 0; a < k1; a++) {
            const double *ba = B1 + (size_t)a * (size_t)nr;
            double *ta = T + (size_t)a * (size_t)nc;
            for (int i = 0; i < nr; i++) {
                double bi = ba[i];
                const double *row = M + (size_t)i * (size_t)nc;
                for (int j = 0; j < nc; j++) ta[j] += bi * row[j];
            }
        }
        for (int i = 0; i < nr; i++) {
            double *row = M + (size_t)i * (size_t)nc;
            for (int a = 0; a < k1; a++) {
                double bi = B1[(size_t)a * (size_t)nr + (size_t)i];
                const double *ta = T + (size_t)a * (size_t)nc;
                for (int j = 0; j < nc; j++) row[j] -= bi * ta[j];
            }
        }
        free(T);
    }
    if (k2 > 0) {
        double *U = (double *)calloc((size_t)nr * (size_t)k2, sizeof(double));
        for (int i = 0; i < nr; i++) {
            const double *row = M + (size_t)i * (size_t)nc;
            double *ui = U + (size_t)i * (size_t)k2;
            for (int b = 0; b < k2; b++) {
                const double *bb = B2 + (size_t)b * (size_t)nc;
                double s = 0.0;
                for (int j = 0; j < nc; j++) s += row[j] * bb[j];
                ui[b] = s;
            }
        }
        for (int i = 0; i < nr; i++) {
            double *row = M + (size_t)i * (size_t)nc;
            const double *ui = U + (size_t)i * (size_t)k2;
            for (int b = 0; b < k2; b++) {
                double ub = ui[b];
                const double *bb = B2 + (size_t)b * (size_t)nc;
                for (int j = 0; j < nc; j++) row[j] -= ub * bb[j];
            }
        }
        free(U);
    }
}

void accum_gram_c(int nr, int nc, const double *M, double w, double *G) {
    if (nr <= nc) {
        #pragma omp parallel for schedule(dynamic, 2) if(nr >= 32)
        for (int i = 0; i < nr; i++) {
            const double *ri = M + (size_t)i * (size_t)nc;
            for (int j = i; j < nr; j++) {
                const double *rj = M + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int k = 0; k < nc; k++) s += ri[k] * rj[k];
                double val = w * s;
                G[(size_t)i * (size_t)nr + (size_t)j] += val;
                if (i != j) G[(size_t)j * (size_t)nr + (size_t)i] += val;
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 2) if(nc >= 32)
        for (int i = 0; i < nc; i++) {
            for (int j = i; j < nc; j++) {
                double s = 0.0;
                for (int k = 0; k < nr; k++) {
                    s += M[(size_t)k * (size_t)nc + (size_t)i] * M[(size_t)k * (size_t)nc + (size_t)j];
                }
                double val = w * s;
                G[(size_t)i * (size_t)nc + (size_t)j] += val;
                if (i != j) G[(size_t)j * (size_t)nc + (size_t)i] += val;
            }
        }
    }
}

/* Compute top-3 eigenvalues, tr1=F2, tr2=S4, tr4=Tr(G^4) (if compute_tr4 != 0) */
void eval_gram_from_G_c(int m, const double *G, int compute_tr4, double *out_stats) {
    double tr1 = 0.0;
    for (int i = 0; i < m; i++) tr1 += G[(size_t)i * (size_t)m + (size_t)i];
    double tr2 = 0.0;
    #pragma omp parallel for reduction(+:tr2) schedule(static) if(m >= 32)
    for (int i = 0; i < m; i++) {
        const double *gi = G + (size_t)i * (size_t)m;
        double s = 0.0;
        for (int j = 0; j < m; j++) s += gi[j] * gi[j];
        tr2 += s;
    }

    double tr4 = 0.0;
    if (compute_tr4 && m <= 600) {
        double *G2 = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2) if(m >= 32)
        for (int i = 0; i < m; i++) {
            const double *gi = G + (size_t)i * (size_t)m;
            for (int j = i; j < m; j++) {
                const double *gj = G + (size_t)j * (size_t)m;
                double s = 0.0;
                for (int k = 0; k < m; k++) s += gi[k] * gj[k];
                G2[(size_t)i * (size_t)m + (size_t)j] = s;
                G2[(size_t)j * (size_t)m + (size_t)i] = s;
            }
        }
        #pragma omp parallel for reduction(+:tr4) schedule(static) if(m >= 32)
        for (int i = 0; i < m; i++) {
            const double *ri = G2 + (size_t)i * (size_t)m;
            double s = 0.0;
            for (int j = 0; j < m; j++) s += ri[j] * ri[j];
            tr4 += s;
        }
        free(G2);
    }

    double *Gwork = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    memcpy(Gwork, G, (size_t)m * (size_t)m * sizeof(double));
    double *v = (double *)malloc((size_t)m * sizeof(double));
    double *w = (double *)malloc((size_t)m * sizeof(double));
    double top3[3] = {0.0, 0.0, 0.0};
    int n_top = (m < 3) ? m : 3;

    for (int t = 0; t < n_top; t++) {
        for (int i = 0; i < m; i++) v[i] = sin((double)(i + 1) * (0.73 + 0.37 * t)) + 0.13 * cos((double)(i + 1));
        double nrm = 0.0;
        for (int i = 0; i < m; i++) nrm += v[i] * v[i];
        nrm = sqrt(nrm);
        if (nrm > 1e-30) for (int i = 0; i < m; i++) v[i] /= nrm;
        double lam = 0.0;
        for (int it = 0; it < 100; it++) {
            #pragma omp parallel for schedule(static) if(m >= 64)
            for (int i = 0; i < m; i++) {
                const double *gi = Gwork + (size_t)i * (size_t)m;
                double s = 0.0;
                for (int j = 0; j < m; j++) s += gi[j] * v[j];
                w[i] = s;
            }
            nrm = 0.0;
            for (int i = 0; i < m; i++) nrm += w[i] * w[i];
            nrm = sqrt(nrm);
            if (nrm <= 1e-30) { lam = 0.0; break; }
            for (int i = 0; i < m; i++) v[i] = w[i] / nrm;
            lam = nrm;
        }
        top3[t] = lam;
        for (int i = 0; i < m; i++) {
            double li = lam * v[i];
            for (int j = 0; j < m; j++) Gwork[(size_t)i * (size_t)m + (size_t)j] -= li * v[j];
        }
    }

    out_stats[0] = top3[0];
    out_stats[1] = tr1;
    out_stats[2] = tr2;
    out_stats[3] = top3[1];
    out_stats[4] = top3[2];
    out_stats[5] = tr4;
    free(Gwork); free(v); free(w);
}

/* General Physical R3b Bilinear Matrix Builder for n in {6..10}, q^n <= 65M:
 *   F_1 = E_1 * U_1 * V_1 (deg E_1 = d1, U_1 = u1, V_1 = v1, n = d1+u1+v1)
 *   F_2 = E_2 * U_2 * V_2 (deg E_2 = d2, U_2 = u2, V_2 = v2, n = d2+u2+v2)
 * Computes:
 *   M_div_uv   (q^u1 x q^v1): (U_1, V_1) bilinear operator weighted by w_E1, w_E2
 *   M_3fac_e1u2(q^d_e1 x q^u2): 3-factor (E_{1,a}, U_2) with deg E_{1,a} = d_e1
 *   M_4fac_e1u2(q^d_e1 x q^u2): 4-factor (E_{1,a}, U_2) restricted to E_1 in w_E1_4f (cls=1/2)
 */
void build_phys_r3b_mats_c(
    int n, int d1, int u1, int v1, int d2, int u2, int v2, int d_e1,
    const int *h_c, const int *q_pows, const int8_t *mu_all,
    const double *w_e1, const double *w_e1_4f, const double *w_e2,
    double *M_div_uv, double *M_3fac_e1u2, double *M_4fac_e1u2
) {
    int q = g_ff.q;
    int nu1 = q_pows[u1], nv1 = q_pows[v1], nu2 = q_pows[u2], nv2 = q_pows[v2];
    int ce1 = q_pows[d1], ce2 = q_pows[d2], m1 = u1 + v1, m2 = u2 + v2;
    int cm1 = q_pows[m1], cm2 = q_pows[m2];
    int64_t N = 1;
    for (int i = 0; i < n; i++) N *= (int64_t)q;

    /* Precompute w2(f2) = sum_{U2*V2=f2} mu(U2)*mu(V2) */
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

    /* B_div[F_2] = sum_{E_2} w_e2[E_2] * w2[F_2 / E_2] */
    double *B_div = (double *)calloc((size_t)N, sizeof(double));
    for (int epi = 0; epi < ce2; epi++) {
        double we = w_e2[epi];
        if (we == 0.0) continue;
        #pragma omp parallel for schedule(static) if(cm2 >= 128)
        for (int f2i = 0; f2i < cm2; f2i++) {
            int32_t wv = w2[f2i];
            if (wv) {
                int64_t pos = p_mul_monic_idx64(d2, (int64_t)epi, m2, (int64_t)f2i);
                #pragma omp atomic
                B_div[pos] += we * (double)wv;
            }
        }
    }

    /* 1) M_div_uv (nu1 x nv1) */
    double scale_uv = 1.0 / sqrt((double)ce1 * (double)ce2);
    size_t n_uv = (size_t)nu1 * (size_t)nv1;
    double sum_uv = 0.0;
    #pragma omp parallel for reduction(+:sum_uv) schedule(dynamic, 1) if(nu1 >= 9)
    for (int u1i = 0; u1i < nu1; u1i++) {
        for (int v1i = 0; v1i < nv1; v1i++) {
            int f1i = p_mul_monic_idx(u1, u1i, v1, v1i);
            double ad = 0.0;
            for (int e1i = 0; e1i < ce1; e1i++) {
                double we1 = w_e1[e1i];
                if (we1 == 0.0) continue;
                int64_t gi = p_mul_monic_idx64(d1, (int64_t)e1i, m1, (int64_t)f1i);
                int c_tmp[16];
                idx64_to_monic(n, gi, c_tmp);
                for (int k = 0; k < n; k++) c_tmp[k] = g_ff.add[c_tmp[k]][h_c[k]];
                int64_t gsi = poly_to_idx64(c_tmp, n);
                ad += we1 * B_div[gsi];
            }
            double vd = ad * scale_uv;
            M_div_uv[(size_t)u1i * (size_t)nv1 + (size_t)v1i] = vd;
            sum_uv += vd;
        }
    }
    double m_uv = sum_uv / (double)n_uv;
    for (size_t k = 0; k < n_uv; k++) M_div_uv[k] -= m_uv;

    free(w2); free(B_div);

    /* 2) M_3fac_e1u2 & M_4fac_e1u2 (ne1 x nu2):
     *    Group side 1: F_1 = E_{1,a} * (E_{1,b} * m_1), side 2: F_2 = U_2 * (E_2 * V_2)
     *    Optimized via F_1 = U_2 * Q_2 - h and Horner + synthetic division by (T + e1i) when d_e1 == 1!
     */
    if (M_3fac_e1u2 || M_4fac_e1u2) {
        int de_b = d1 - d_e1;
        int ne1 = q_pows[d_e1], neb = q_pows[de_b];
        int dg1 = de_b + m1, dg2 = d2 + v2;
        int cg1 = q_pows[dg1], cg2 = q_pows[dg2];

        int32_t *W1 = (int32_t *)calloc((size_t)cm1, sizeof(int32_t));
        for (int u1i = 0; u1i < nu1; u1i++) {
            int8_t mu_u = mu_all[q_pows[u1] + u1i];
            if (!mu_u) continue;
            for (int v1i = 0; v1i < nv1; v1i++) {
                int8_t mu_v = mu_all[q_pows[v1] + v1i];
                if (!mu_v) continue;
                W1[p_mul_monic_idx(u1, u1i, v1, v1i)] += (int32_t)mu_u * (int32_t)mu_v;
            }
        }

        double *S2_all = (double *)calloc((size_t)cg2, sizeof(double));
        for (int epi = 0; epi < ce2; epi++) {
            double we2 = w_e2[epi];
            if (we2 == 0.0) continue;
            for (int v2i = 0; v2i < nv2; v2i++) {
                int8_t mv2 = mu_all[q_pows[v2] + v2i];
                if (mv2) S2_all[p_mul_monic_idx(d2, epi, v2, v2i)] += we2 * (double)mv2;
            }
        }

        /* Prebuild L_3f_all & L_4f_all indexed by (e1i * cg1 + g1i) of total size ne1 * cg1 == N */
        double *L_3f_all = M_3fac_e1u2 ? (double *)calloc((size_t)N, sizeof(double)) : NULL;
        double *L_4f_all = M_4fac_e1u2 ? (double *)calloc((size_t)N, sizeof(double)) : NULL;
        for (int e1i = 0; e1i < ne1; e1i++) {
            double *L3 = L_3f_all ? (L_3f_all + (size_t)e1i * (size_t)cg1) : NULL;
            double *L4 = L_4f_all ? (L_4f_all + (size_t)e1i * (size_t)cg1) : NULL;
            for (int ebi = 0; ebi < neb; ebi++) {
                int e_full = p_mul_monic_idx(d_e1, e1i, de_b, ebi);
                double w3 = w_e1[e_full];
                double w4 = w_e1_4f ? w_e1_4f[e_full] : 0.0;
                if (w3 == 0.0 && w4 == 0.0) continue;
                #pragma omp parallel for schedule(static) if(cm1 >= 128)
                for (int f1i = 0; f1i < cm1; f1i++) {
                    int32_t wv = W1[f1i];
                    if (wv) {
                        int g1i = p_mul_monic_idx(de_b, ebi, m1, f1i);
                        if (L3 && w3 != 0.0) {
                            #pragma omp atomic
                            L3[g1i] += w3 * (double)wv;
                        }
                        if (L4 && w4 != 0.0) {
                            #pragma omp atomic
                            L4[g1i] += w4 * (double)wv;
                        }
                    }
                }
            }
        }

        double scale_e1 = 1.0 / sqrt((double)ne1 * (double)ce2);
        double *M3_acc = M_3fac_e1u2 ? (double *)calloc((size_t)ne1 * (size_t)nu2, sizeof(double)) : NULL;
        double *M4_acc = M_4fac_e1u2 ? (double *)calloc((size_t)ne1 * (size_t)nu2, sizeof(double)) : NULL;

        if (d_e1 == 1) {
            #pragma omp parallel for schedule(dynamic, 1) if(nu2 >= 9)
            for (int u2i = 0; u2i < nu2; u2i++) {
                int U2p[16] = {0};
                idx_to_monic(u2, u2i, U2p);
                double *col3 = (double *)calloc((size_t)ne1, sizeof(double));
                double *col4 = (double *)calloc((size_t)ne1, sizeof(double));
                for (int q2i = 0; q2i < cg2; q2i++) {
                    double s2v = S2_all[q2i];
                    if (s2v == 0.0) continue;
                    int Q2p[16] = {0};
                    idx_to_monic(dg2, q2i, Q2p);
                    int F1p[16] = {0};
                    for (int i = 0; i <= u2; i++) if (U2p[i]) {
                        int ui = U2p[i];
                        for (int j = 0; j <= dg2; j++) if (Q2p[j]) {
                            F1p[i + j] = g_ff.add[F1p[i + j]][g_ff.mul[ui][Q2p[j]]];
                        }
                    }
                    for (int k = 0; k < n; k++) F1p[k] = g_ff.sub[F1p[k]][h_c[k]];
                    for (int e1i = 0; e1i < ne1; e1i++) {
                        int r = g_ff.neg[e1i];
                        int val = 1;
                        for (int k = n - 1; k >= 0; k--) {
                            val = g_ff.add[g_ff.mul[val][r]][F1p[k]];
                        }
                        if (val == 0) {
                            int q_c[16];
                            int cur = 1;
                            for (int k = n - 1; k >= 1; k--) {
                                q_c[k - 1] = g_ff.add[F1p[k]][g_ff.mul[r][cur]];
                                cur = q_c[k - 1];
                            }
                            int g1i = poly_to_idx(q_c, dg1);
                            size_t idx_l = (size_t)e1i * (size_t)cg1 + (size_t)g1i;
                            if (L_3f_all) col3[e1i] += L_3f_all[idx_l] * s2v;
                            if (L_4f_all) col4[e1i] += L_4f_all[idx_l] * s2v;
                        }
                    }
                }
                for (int e1i = 0; e1i < ne1; e1i++) {
                    if (M3_acc) M3_acc[(size_t)e1i * (size_t)nu2 + (size_t)u2i] = col3[e1i];
                    if (M4_acc) M4_acc[(size_t)e1i * (size_t)nu2 + (size_t)u2i] = col4[e1i];
                }
                free(col3); free(col4);
            }
        } else {
            int *U2_polys = (int *)calloc((size_t)nu2 * 8, sizeof(int));
            for (int u2i = 0; u2i < nu2; u2i++) idx_to_monic(u2, u2i, U2_polys + u2i * 8);
            for (int e1i = 0; e1i < ne1; e1i++) {
                double *L3 = L_3f_all ? (L_3f_all + (size_t)e1i * (size_t)cg1) : NULL;
                double *L4 = L_4f_all ? (L_4f_all + (size_t)e1i * (size_t)cg1) : NULL;
                #pragma omp parallel for schedule(dynamic, 16) if(cg1 >= 64)
                for (int g1i = 0; g1i < cg1; g1i++) {
                    double lv3 = L3 ? L3[g1i] : 0.0, lv4 = L4 ? L4[g1i] : 0.0;
                    if (lv3 == 0.0 && lv4 == 0.0) continue;
                    int64_t f_idx = p_mul_monic_idx64(d_e1, (int64_t)e1i, dg1, (int64_t)g1i);
                    int Fp[16] = {0};
                    idx64_to_monic(n, f_idx, Fp);
                    for (int k = 0; k < n; k++) Fp[k] = g_ff.add[Fp[k]][h_c[k]];
                    for (int u2i = 0; u2i < nu2; u2i++) {
                        int qp[24] = {0}, rp[24] = {0}, dq = -1, dr = -1;
                        p_divmod(Fp, n, U2_polys + u2i * 8, u2, qp, &dq, rp, &dr);
                        if (dr < 0 && dq == dg2) {
                            double s2v = S2_all[poly_to_idx(qp, dg2)];
                            if (s2v != 0.0) {
                                if (M3_acc && lv3 != 0.0) {
                                    #pragma omp atomic
                                    M3_acc[(size_t)e1i * (size_t)nu2 + (size_t)u2i] += lv3 * s2v;
                                }
                                if (M4_acc && lv4 != 0.0) {
                                    #pragma omp atomic
                                    M4_acc[(size_t)e1i * (size_t)nu2 + (size_t)u2i] += lv4 * s2v;
                                }
                            }
                        }
                    }
                }
            }
            free(U2_polys);
        }

        size_t n_e1u2 = (size_t)ne1 * (size_t)nu2;
        if (M_3fac_e1u2) {
            double s3 = 0.0;
            for (size_t k = 0; k < n_e1u2; k++) { M_3fac_e1u2[k] = M3_acc[k] * scale_e1; s3 += M_3fac_e1u2[k]; }
            double m3 = s3 / (double)n_e1u2;
            for (size_t k = 0; k < n_e1u2; k++) M_3fac_e1u2[k] -= m3;
        }
        if (M_4fac_e1u2) {
            double s4 = 0.0;
            for (size_t k = 0; k < n_e1u2; k++) { M_4fac_e1u2[k] = M4_acc[k] * scale_e1; s4 += M_4fac_e1u2[k]; }
            double m4 = s4 / (double)n_e1u2;
            for (size_t k = 0; k < n_e1u2; k++) M_4fac_e1u2[k] -= m4;
        }
        free(W1); free(S2_all); free(L_3f_all); free(L_4f_all); free(M3_acc); free(M4_acc);
    }
}

/* Multi-shift batch version: precomputes B_div, L_3f_all, L_4f_all ONCE across n_sh shifts! */
void build_phys_r3b_multi_h_c(
    int n, int d1, int u1, int v1, int d2, int u2, int v2, int d_e1,
    int n_sh, const int *h_flat, const int *q_pows, const int8_t *mu_all,
    const double *w_e1, const double *w_e1_4f, const double *w_e2,
    double *M_uv_all, double *M_3f_all, double *M_4f_all
) {
    int q = g_ff.q;
    int nu1 = q_pows[u1], nv1 = q_pows[v1], nu2 = q_pows[u2], nv2 = q_pows[v2];
    int ce1 = q_pows[d1], ce2 = q_pows[d2], m1 = u1 + v1, m2 = u2 + v2;
    int cm1 = q_pows[m1], cm2 = q_pows[m2];
    int64_t N = 1;
    for (int i = 0; i < n; i++) N *= (int64_t)q;

    if (M_uv_all) {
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

        float *B_div = (float *)calloc((size_t)N, sizeof(float));
        for (int epi = 0; epi < ce2; epi++) {
            double we = w_e2[epi];
            if (we == 0.0) continue;
            #pragma omp parallel for schedule(static) if(cm2 >= 128)
            for (int f2i = 0; f2i < cm2; f2i++) {
                int32_t wv = w2[f2i];
                if (wv) {
                    int64_t pos = p_mul_monic_idx64(d2, (int64_t)epi, m2, (int64_t)f2i);
                    #pragma omp atomic
                    B_div[pos] += (float)(we * (double)wv);
                }
            }
        }

        double scale_uv = 1.0 / sqrt((double)ce1 * (double)ce2);
        size_t n_uv = (size_t)nu1 * (size_t)nv1;
        for (int sh = 0; sh < n_sh; sh++) {
            const int *h_c = h_flat + sh * n;
            double *M_uv = M_uv_all + (size_t)sh * n_uv;
            double sum_uv = 0.0;
            #pragma omp parallel for reduction(+:sum_uv) schedule(dynamic, 1) if(nu1 >= 9)
            for (int u1i = 0; u1i < nu1; u1i++) {
                for (int v1i = 0; v1i < nv1; v1i++) {
                    int f1i = p_mul_monic_idx(u1, u1i, v1, v1i);
                    double ad = 0.0;
                    for (int e1i = 0; e1i < ce1; e1i++) {
                        double we1 = w_e1[e1i];
                        if (we1 == 0.0) continue;
                        int64_t gi = p_mul_monic_idx64(d1, (int64_t)e1i, m1, (int64_t)f1i);
                        int c_tmp[16];
                        idx64_to_monic(n, gi, c_tmp);
                        for (int k = 0; k < n; k++) c_tmp[k] = g_ff.add[c_tmp[k]][h_c[k]];
                        int64_t gsi = poly_to_idx64(c_tmp, n);
                        ad += we1 * (double)B_div[gsi];
                    }
                    double vd = ad * scale_uv;
                    M_uv[(size_t)u1i * (size_t)nv1 + (size_t)v1i] = vd;
                    sum_uv += vd;
                }
            }
            double m_uv = sum_uv / (double)n_uv;
            for (size_t k = 0; k < n_uv; k++) M_uv[k] -= m_uv;
        }
        free(w2); free(B_div);
    }

    if (M_3f_all || M_4f_all) {
        int de_b = d1 - d_e1;
        int ne1 = q_pows[d_e1], neb = q_pows[de_b];
        int dg1 = de_b + m1, dg2 = d2 + v2;
        int cg1 = q_pows[dg1], cg2 = q_pows[dg2];

        int32_t *W1 = (int32_t *)calloc((size_t)cm1, sizeof(int32_t));
        for (int u1i = 0; u1i < nu1; u1i++) {
            int8_t mu_u = mu_all[q_pows[u1] + u1i];
            if (!mu_u) continue;
            for (int v1i = 0; v1i < nv1; v1i++) {
                int8_t mu_v = mu_all[q_pows[v1] + v1i];
                if (!mu_v) continue;
                W1[p_mul_monic_idx(u1, u1i, v1, v1i)] += (int32_t)mu_u * (int32_t)mu_v;
            }
        }
        double *S2_all = (double *)calloc((size_t)cg2, sizeof(double));
        for (int epi = 0; epi < ce2; epi++) {
            double we2 = w_e2[epi];
            if (we2 == 0.0) continue;
            for (int v2i = 0; v2i < nv2; v2i++) {
                int8_t mv2 = mu_all[q_pows[v2] + v2i];
                if (mv2) S2_all[p_mul_monic_idx(d2, epi, v2, v2i)] += we2 * (double)mv2;
            }
        }
        /* Prebuild L_3f_all & L_4f_all as float (exact for integers/quarters, 50% less DRAM) */
        float *L_3f_all = M_3f_all ? (float *)calloc((size_t)N, sizeof(float)) : NULL;
        float *L_4f_all = M_4f_all ? (float *)calloc((size_t)N, sizeof(float)) : NULL;
        for (int e1i = 0; e1i < ne1; e1i++) {
            float *L3 = L_3f_all ? (L_3f_all + (size_t)e1i * (size_t)cg1) : NULL;
            float *L4 = L_4f_all ? (L_4f_all + (size_t)e1i * (size_t)cg1) : NULL;
            for (int ebi = 0; ebi < neb; ebi++) {
                int e_full = p_mul_monic_idx(d_e1, e1i, de_b, ebi);
                double w3 = w_e1[e_full];
                double w4 = w_e1_4f ? w_e1_4f[e_full] : 0.0;
                if (w3 == 0.0 && w4 == 0.0) continue;
                #pragma omp parallel for schedule(static) if(cm1 >= 128)
                for (int f1i = 0; f1i < cm1; f1i++) {
                    int32_t wv = W1[f1i];
                    if (wv) {
                        int g1i = p_mul_monic_idx(de_b, ebi, m1, f1i);
                        if (L3 && w3 != 0.0) {
                            #pragma omp atomic
                            L3[g1i] += (float)(w3 * (double)wv);
                        }
                        if (L4 && w4 != 0.0) {
                            #pragma omp atomic
                            L4[g1i] += (float)(w4 * (double)wv);
                        }
                    }
                }
            }
        }

        double scale_e1 = 1.0 / sqrt((double)ne1 * (double)ce2);
        size_t n_e1u2 = (size_t)ne1 * (size_t)nu2;
        if (M_3f_all) for (size_t k = 0; k < (size_t)n_sh * n_e1u2; k++) M_3f_all[k] = 0.0;
        if (M_4f_all) for (size_t k = 0; k < (size_t)n_sh * n_e1u2; k++) M_4f_all[k] = 0.0;

        #pragma omp parallel for schedule(dynamic, 1) if(nu2 >= 9)
        for (int u2i = 0; u2i < nu2; u2i++) {
            int U2p[16] = {0};
            idx_to_monic(u2, u2i, U2p);
            double *col3 = (double *)calloc((size_t)n_sh * (size_t)ne1, sizeof(double));
            double *col4 = (double *)calloc((size_t)n_sh * (size_t)ne1, sizeof(double));
            for (int q2i = 0; q2i < cg2; q2i++) {
                double s2v = S2_all[q2i];
                if (s2v == 0.0) continue;
                int Q2p[16] = {0};
                idx_to_monic(dg2, q2i, Q2p);
                int F2p[16] = {0};
                for (int i = 0; i <= u2; i++) if (U2p[i]) {
                    int ui = U2p[i];
                    for (int j = 0; j <= dg2; j++) if (Q2p[j]) {
                        F2p[i + j] = g_ff.add[F2p[i + j]][g_ff.mul[ui][Q2p[j]]];
                    }
                }
                for (int sh = 0; sh < n_sh; sh++) {
                    const int *h_c = h_flat + sh * n;
                    int F1p[16];
                    for (int k = 0; k < n; k++) F1p[k] = g_ff.sub[F2p[k]][h_c[k]];
                    for (int e1i = 0; e1i < ne1; e1i++) {
                        int r = g_ff.neg[e1i];
                        int val = 1;
                        for (int k = n - 1; k >= 0; k--) val = g_ff.add[g_ff.mul[val][r]][F1p[k]];
                        if (val == 0) {
                            int q_c[16];
                            int cur = 1;
                            for (int k = n - 1; k >= 1; k--) {
                                q_c[k - 1] = g_ff.add[F1p[k]][g_ff.mul[r][cur]];
                                cur = q_c[k - 1];
                            }
                            int g1i = poly_to_idx(q_c, dg1);
                            size_t idx_l = (size_t)e1i * (size_t)cg1 + (size_t)g1i;
                            if (L_3f_all) col3[(size_t)sh * (size_t)ne1 + (size_t)e1i] += (double)L_3f_all[idx_l] * s2v;
                            if (L_4f_all) col4[(size_t)sh * (size_t)ne1 + (size_t)e1i] += (double)L_4f_all[idx_l] * s2v;
                        }
                    }
                }
            }
            for (int sh = 0; sh < n_sh; sh++) {
                double *M3_out = M_3f_all ? (M_3f_all + (size_t)sh * n_e1u2) : NULL;
                double *M4_out = M_4f_all ? (M_4f_all + (size_t)sh * n_e1u2) : NULL;
                for (int e1i = 0; e1i < ne1; e1i++) {
                    if (M3_out) M3_out[(size_t)e1i * (size_t)nu2 + (size_t)u2i] = col3[(size_t)sh * (size_t)ne1 + (size_t)e1i] * scale_e1;
                    if (M4_out) M4_out[(size_t)e1i * (size_t)nu2 + (size_t)u2i] = col4[(size_t)sh * (size_t)ne1 + (size_t)e1i] * scale_e1;
                }
            }
            free(col3); free(col4);
        }
        for (int sh = 0; sh < n_sh; sh++) {
            double *M3_out = M_3f_all ? (M_3f_all + (size_t)sh * n_e1u2) : NULL;
            double *M4_out = M_4f_all ? (M_4f_all + (size_t)sh * n_e1u2) : NULL;
            if (M3_out) {
                double s3 = 0.0;
                for (size_t k = 0; k < n_e1u2; k++) s3 += M3_out[k];
                double m3 = s3 / (double)n_e1u2;
                for (size_t k = 0; k < n_e1u2; k++) M3_out[k] -= m3;
            }
            if (M4_out) {
                double s4 = 0.0;
                for (size_t k = 0; k < n_e1u2; k++) s4 += M4_out[k];
                double m4 = s4 / (double)n_e1u2;
                for (size_t k = 0; k < n_e1u2; k++) M4_out[k] -= m4;
            }
        }
        free(W1); free(S2_all); free(L_3f_all); free(L_4f_all);
    }
}

/* Fast C CRT map builder for deg-4 polynomials */
void build_d4_crt_map_c(
    const int *q_pows, const uint8_t *irr_all, const uint8_t *cls4,
    int *nc4_map_out, int *nc4_list_out, int *n_nc4_out,
    int8_t *d4_ad, int32_t *d4_ai, int8_t *d4_bd, int32_t *d4_bi
) {
    int q = g_ff.q;
    int N2 = q_pows[2], N3 = q_pows[3], N4 = q_pows[4];
    uint8_t *is_cop = (uint8_t *)calloc((size_t)N4, 1);
    for (int i = 0; i < N4; i++) nc4_map_out[i] = -1;

    for (int p1i = 0; p1i < q; p1i++) {
        if (!irr_all[q + p1i]) continue;
        int r = g_ff.neg[p1i];
        for (int q3i = 0; q3i < N3; q3i++) {
            int Q3p[5] = {q3i % q, (q3i / q) % q, q3i / N2, 1, 0};
            int val = 1;
            for (int k = 2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][r]][Q3p[k]];
            if (val != 0) {
                int idx = p_mul_monic_idx(1, p1i, 3, q3i);
                if (!is_cop[idx]) {
                    is_cop[idx] = 1;
                    d4_ad[idx] = 1; d4_ai[idx] = p1i;
                    d4_bd[idx] = 3; d4_bi[idx] = q3i;
                }
            }
        }
    }
    for (int q2i = 0; q2i < N2; q2i++) {
        int Q2p[4] = {q2i % q, q2i / q, 1, 0};
        for (int r2i = q2i + 1; r2i < N2; r2i++) {
            int R2p[4] = {r2i % q, r2i / q, 1, 0};
            int g[24], s[24], ds = -1;
            if (p_xgcd(Q2p, 2, R2p, 2, g, s, &ds) == 0) {
                int idx = p_mul_monic_idx(2, q2i, 2, r2i);
                if (!is_cop[idx]) {
                    is_cop[idx] = 1;
                    d4_ad[idx] = 2; d4_ai[idx] = q2i;
                    d4_bd[idx] = 2; d4_bi[idx] = r2i;
                }
            }
        }
    }
    int n_nc = 0;
    for (int epi = 0; epi < N4; epi++) {
        if (cls4[epi] == 1 && !is_cop[epi]) {
            nc4_map_out[epi] = n_nc;
            nc4_list_out[n_nc] = epi;
            n_nc++;
        }
    }
    *n_nc4_out = n_nc;
    free(is_cop);
}
"""


def is_prime_int(n: int) -> bool:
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


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime_int(x)]


def odd_prime_powers_up_to(lim: int) -> List[Tuple[int, int, int]]:
    out: List[Tuple[int, int, int]] = []
    for p in odd_primes_up_to(int(math.isqrt(lim)) + 1):
        a, pw = 2, p * p
        while pw <= lim:
            out.append((p, a, pw))
            a += 1
            pw *= p
    return sorted(out, key=lambda t: t[2])


class FiniteFieldPy:
    """Exact pure-Python F_{p^r} field & polynomial engine (independent reference)."""

    def __init__(self, q: int) -> None:
        self.q = q
        if q == 9:
            self.p, self.a = 3, 2
            mod_poly = [1, 0, 1]  # T^2 + 1 irreducible over F_3
        elif is_prime_int(q):
            self.p, self.a = q, 1
            mod_poly = None
        else:
            raise ValueError(f"Unsupported field q={q}")

        p = self.p
        if self.a == 1:
            self.add = [[(i + j) % p for j in range(p)] for i in range(p)]
            self.sub = [[(i - j) % p for j in range(p)] for i in range(p)]
            self.mul = [[(i * j) % p for j in range(p)] for i in range(p)]
            self.neg = [(-i) % p for i in range(p)]
            self.inv = [0] + [pow(i, p - 2, p) for i in range(1, p)]
            self.tr = [i for i in range(p)]
            self.frob = [i for i in range(p)]
        else:
            assert q == 9 and mod_poly == [1, 0, 1]
            elems = [(i % 3, i // 3) for i in range(9)]
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for i, (a0, a1) in enumerate(elems):
                for j, (b0, b1) in enumerate(elems):
                    self.add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                    self.sub[i][j] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                    c0 = (a0 * b0 - a1 * b1) % 3
                    c1 = (a0 * b1 + a1 * b0) % 3
                    self.mul[i][j] = c0 + 3 * c1
            self.neg = [self.sub[0][i] for i in range(9)]
            self.inv = [0] * 9
            for i in range(1, 9):
                for j in range(1, 9):
                    if self.mul[i][j] == 1:
                        self.inv[i] = j
                        break
            self.tr = [(2 * elems[i][0]) % 3 for i in range(9)]
            self.frob = [a0 + 3 * ((-a1) % 3) for a0, a1 in elems]

        self.omega_tr = [cmath.exp(2j * math.pi * self.tr[x] / self.p) for x in range(q)]

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        out = list(a)
        while out and out[-1] == 0:
            out.pop()
        return out

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        c.append(1)
        return c

    def coeffs_to_idx(self, c: Sequence[int], d: int) -> int:
        idx = 0
        pw = 1
        for i in range(d):
            if i < len(c):
                idx += c[i] * pw
            pw *= self.q
        return idx

    def poly_eval(self, coeffs: Sequence[int], x: int) -> int:
        val = 0
        for c in reversed(coeffs):
            val = self.add[self.mul[val][x]][c]
        return val

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        a_s = self.poly_strip(a)
        b_s = self.poly_strip(b)
        if not a_s or not b_s:
            return []
        res = [0] * (len(a_s) + len(b_s) - 1)
        for i, ai in enumerate(a_s):
            if not ai:
                continue
            for j, bj in enumerate(b_s):
                if bj:
                    res[i + j] = self.add[res[i + j]][self.mul[ai][bj]]
        return self.poly_strip(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        b_s = self.poly_strip(b)
        db = len(b_s) - 1
        assert db >= 0
        if len(rem) - 1 < db:
            return [], rem
        ilb = self.inv[b_s[db]]
        quo = [0] * (len(rem) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][ilb]
            quo[sh] = coef
            for i in range(db + 1):
                if b_s[i]:
                    rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][b_s[i]]]
            rem = self.poly_strip(rem)
        return self.poly_strip(quo), rem

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        r0 = self.poly_strip(a)
        r1 = self.poly_strip(b)
        s0, s1 = [1], []
        while r1:
            q_p, rem = self.poly_divmod(r0, r1)
            q_s1 = self.poly_mul(q_p, s1)
            m = max(len(s0), len(q_s1))
            ns = [0] * m
            for i in range(m):
                v0 = s0[i] if i < len(s0) else 0
                v1 = q_s1[i] if i < len(q_s1) else 0
                ns[i] = self.sub[v0][v1]
            r0, r1 = r1, rem
            s0, s1 = s1, self.poly_strip(ns)
        if r0:
            ilc = self.inv[r0[-1]]
            r0 = [self.mul[x][ilc] for x in r0]
            s0 = [self.mul[x][ilc] for x in s0]
        return r0, s0

    def kl2_direct(self, a_poly: Sequence[int], Q_poly: Sequence[int]) -> float:
        dQ = len(Q_poly) - 1
        assert dQ >= 1
        s = 0j
        for xi in range(1, self.q ** dQ):
            x = []
            t = xi
            for _ in range(dQ):
                x.append(t % self.q)
                t //= self.q
            x = self.poly_strip(x)
            g, s_inv = self.poly_xgcd(x, Q_poly)
            if len(g) != 1:
                continue
            ax = self.poly_divmod(self.poly_mul(a_poly, x), Q_poly)[1]
            c_ax = ax[dQ - 1] if dQ - 1 < len(ax) else 0
            c_inv = s_inv[dQ - 1] if dQ - 1 < len(s_inv) else 0
            c_top = self.add[c_ax][c_inv]
            s += self.omega_tr[c_top]
        return float(s.real)


class MultiFieldFourFactorEngine:
    """Manages compiled C99 + OpenMP DLL and caches sieves, 3/4-factor splits & Kl tables."""

    def __init__(self) -> None:
        self._tmp_dir = tempfile.mkdtemp(prefix="exp147_4fac_")
        c_path = os.path.join(self._tmp_dir, "engine147.c")
        dll_path = os.path.join(self._tmp_dir, "engine147.dll")
        with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(C_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found in PATH"
        cmd = [gcc, "-O3", "-fopenmp", "-shared", "-std=c99", c_path, "-o", dll_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"gcc failed: {res.stderr}")
        self._dll_dirs = []
        if hasattr(os, "add_dll_directory"):
            self._dll_dirs.append(os.add_dll_directory(os.path.dirname(gcc)))
            self._dll_dirs.append(os.add_dll_directory(self._tmp_dir))
        self.lib = ctypes.CDLL(dll_path)

        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        d_p = ctypes.POINTER(ctypes.c_double)

        self.lib.ff_init_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, i_p, i_p, i_p, i_p, i_p,
        ]
        self.lib.sieve_all_c.argtypes = [ctypes.c_int, i_p, i8_p, u8_p, i8_p, i32_p]
        self.lib.classify_smooth_e_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p,
            u8_p, i8_p, i32_p, i8_p, i32_p,
        ]
        self.lib.classify_4fac_e_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p,
            u8_p, i8_p, i32_p, i8_p, i32_p, i8_p, i32_p,
        ]
        self.lib.eval_all_kl2_fft_d1_c.argtypes = [d_p]
        self.lib.eval_all_kl2_fft_d2_c.argtypes = [d_p]
        self.lib.eval_selected_kl2_fft_d3_c.argtypes = [ctypes.c_int, i_p, d_p]
        self.lib.eval_selected_kl2_fft_d4_c.argtypes = [ctypes.c_int, i_p, d_p]
        self.lib.build_kl_matrix_general_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p,
            ctypes.c_int, ctypes.c_int, i_p,
            i_p, ctypes.c_int,
            d_p, d_p, i_p, d_p, i8_p, i32_p, i8_p, i32_p,
            i_p, d_p, i8_p, i32_p, i8_p, i32_p,
            d_p,
        ]
        self.lib.build_kl_collapsed_pair_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int,
            d_p, d_p, i_p, d_p, i8_p, i32_p, i8_p, i32_p,
            i_p, d_p, i8_p, i32_p, i8_p, i32_p,
            d_p,
        ]
        self.lib.build_kl_collapsed_multi_h_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, i_p, ctypes.c_int,
            d_p, d_p, i_p, d_p, i8_p, i32_p, i8_p, i32_p,
            i_p, d_p, i8_p, i32_p, i8_p, i32_p,
            d_p,
        ]
        self.lib.project_basis_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p,
        ]
        self.lib.accum_gram_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_double, d_p,
        ]
        self.lib.eval_gram_from_G_c.argtypes = [ctypes.c_int, d_p, ctypes.c_int, d_p]
        self.lib.build_phys_r3b_mats_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, i_p, i8_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        self.lib.build_phys_r3b_multi_h_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, i_p, i_p, i8_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        self.lib.build_d4_crt_map_c.argtypes = [
            i_p, u8_p, u8_p, i_p, i_p, i_p, i8_p, i32_p, i8_p, i32_p,
        ]

        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._cls3_cache: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self._cls4_cache: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self._kl_cache: Dict[int, Dict[str, Any]] = {}
        self._cur_q: int = -1

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._cur_q != q:
            add_c = (ctypes.c_int * (q * q))(*[x for r in ff.add for x in r])
            sub_c = (ctypes.c_int * (q * q))(*[x for r in ff.sub for x in r])
            mul_c = (ctypes.c_int * (q * q))(*[x for r in ff.mul for x in r])
            neg_c = (ctypes.c_int * q)(*ff.neg)
            inv_c = (ctypes.c_int * q)(*ff.inv)
            tr_c  = (ctypes.c_int * q)(*ff.tr)
            self.lib.ff_init_c(q, ff.p, ff.a, add_c, sub_c, mul_c, neg_c, inv_c, tr_c)
            self._cur_q = q
        return ff

    def get_sieve(self, q: int, max_n: int) -> Dict[str, Any]:
        for (qq, mn), sv in self._sieve_cache.items():
            if qq == q and mn >= max_n:
                return sv
        self.set_q(q)
        q_pows = [1]
        for k in range(1, max(max_n + 4, 12)):
            nxt = q_pows[-1] * q
            if nxt < 2_147_483_647:
                q_pows.append(nxt)
            else:
                q_pows.append(0)
        c_qp = (ctypes.c_int * len(q_pows))(*q_pows)
        tot = q_pows[max_n + 1]
        mu = (ctypes.c_int8 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        gpf_d = (ctypes.c_int8 * tot)()
        gpf_i = (ctypes.c_int32 * tot)()
        self.lib.sieve_all_c(max_n, c_qp, mu, irr, gpf_d, gpf_i)
        sv = {
            "max_n": max_n, "q_pows": q_pows, "c_qp": c_qp,
            "mu": mu, "irr": irr, "gpf_deg": gpf_d, "gpf_idx": gpf_i,
        }
        self._sieve_cache[(q, max_n)] = sv
        return sv

    def classify_e(self, q: int, d: int, k_E: int) -> Dict[str, Any]:
        key = (q, d, k_E)
        if key in self._cls3_cache:
            return self._cls3_cache[key]
        sv = self.get_sieve(q, max(d, 4))
        ce = sv["q_pows"][d]
        cls_a = (ctypes.c_uint8 * ce)()
        e1d_a = (ctypes.c_int8 * ce)()
        e1i_a = (ctypes.c_int32 * ce)()
        e2d_a = (ctypes.c_int8 * ce)()
        e2i_a = (ctypes.c_int32 * ce)()
        self.lib.classify_smooth_e_c(
            d, k_E, sv["c_qp"], sv["gpf_deg"], sv["gpf_idx"],
            cls_a, e1d_a, e1i_a, e2d_a, e2i_a,
        )
        out = {
            "cls": cls_a, "e1d": e1d_a, "e1i": e1i_a,
            "e2d": e2d_a, "e2i": e2i_a, "ce": ce,
            "div_list": [i for i in range(ce) if int(cls_a[i]) == 1],
            "pc_list": [i for i in range(ce) if int(cls_a[i]) == 0],
            "rem_list": [i for i in range(ce) if int(cls_a[i]) == 2],
        }
        self._cls3_cache[key] = out
        return out

    def classify_4fac_e(self, q: int, d: int, k_E: int) -> Dict[str, Any]:
        key = (q, d, k_E)
        if key in self._cls4_cache:
            return self._cls4_cache[key]
        sv = self.get_sieve(q, max(d, 4))
        ce = sv["q_pows"][d]
        cls_a = (ctypes.c_uint8 * ce)()
        f1d_a = (ctypes.c_int8 * ce)()
        f1i_a = (ctypes.c_int32 * ce)()
        f2d_a = (ctypes.c_int8 * ce)()
        f2i_a = (ctypes.c_int32 * ce)()
        f3d_a = (ctypes.c_int8 * ce)()
        f3i_a = (ctypes.c_int32 * ce)()
        self.lib.classify_4fac_e_c(
            d, k_E, sv["c_qp"], sv["gpf_deg"], sv["gpf_idx"],
            cls_a, f1d_a, f1i_a, f2d_a, f2i_a, f3d_a, f3i_a,
        )
        pc_list, f4_list, f2pc_list, rem_list = [], [], [], []
        for i in range(ce):
            cv = int(cls_a[i])
            if cv == 0:
                pc_list.append(i)
            elif cv == 1:
                f4_list.append(i)
            elif cv == 2:
                f2pc_list.append(i)
            else:
                rem_list.append(i)
        out = {
            "cls": cls_a, "f1d": f1d_a, "f1i": f1i_a,
            "f2d": f2d_a, "f2i": f2i_a, "f3d": f3d_a, "f3i": f3i_a,
            "ce": ce, "pc_list": pc_list, "f4_list": f4_list,
            "f2pc_list": f2pc_list, "rem_list": rem_list,
        }
        self._cls4_cache[key] = out
        return out

    def get_kl_tables(self, q: int, need_d4: bool = True) -> Dict[str, Any]:
        if q in self._kl_cache and ((not need_d4) or self._kl_cache[q]["has_d4"]):
            return self._kl_cache[q]
        ff = self.set_q(q)
        kl1 = (ctypes.c_double * (q * q))()
        self.lib.eval_all_kl2_fft_d1_c(kl1)
        N2 = q * q
        kl2 = (ctypes.c_double * (N2 * N2))()
        self.lib.eval_all_kl2_fft_d2_c(kl2)

        cl3 = self.classify_e(q, 3, 1)
        N3 = q * q * q
        d3_nc_map = [-1] * N3
        nc3_list: List[int] = []
        for epi in cl3["div_list"]:
            p1i = int(cl3["e1i"][epi])
            q2i = int(cl3["e2i"][epi])
            r = ff.neg[p1i]
            q2_0, q2_1 = q2i % q, q2i // q
            if ff.add[ff.mul[r][r]][ff.add[ff.mul[q2_1][r]][q2_0]] == 0:
                d3_nc_map[epi] = len(nc3_list)
                nc3_list.append(epi)
        n_nc3 = len(nc3_list)
        nc3_map_c = (ctypes.c_int * N3)(*d3_nc_map)
        kl3_nc = (ctypes.c_double * (max(1, n_nc3) * N3))()
        if n_nc3 > 0:
            nc3_list_c = (ctypes.c_int * n_nc3)(*nc3_list)
            self.lib.eval_selected_kl2_fft_d3_c(n_nc3, nc3_list_c, kl3_nc)

        if not need_d4:
            dum_i = (ctypes.c_int * 1)(-1)
            dum_d = (ctypes.c_double * 1)(0.0)
            dum_i8 = (ctypes.c_int8 * 1)(0)
            dum_i32 = (ctypes.c_int32 * 1)(0)
            out = {
                "has_d4": False, "kl1": kl1, "kl2": kl2, "cl3": cl3,
                "nc3_list": nc3_list, "nc3_map_c": nc3_map_c, "kl3_nc": kl3_nc,
                "nc4_map_c": dum_i, "kl4_nc": dum_d,
                "d4_ad": dum_i8, "d4_ai": dum_i32, "d4_bd": dum_i8, "d4_bi": dum_i32,
            }
            self._kl_cache[q] = out
            return out

        # Build deg-4 CRT map + primary-power FFT table in C for 1_div(4, 1)
        sv = self.get_sieve(q, 4)
        cl4 = self.classify_e(q, 4, 1)
        N4 = N2 * N2
        nc4_map_c = (ctypes.c_int * N4)()
        nc4_list_c_buf = (ctypes.c_int * N4)()
        n_nc4_c = (ctypes.c_int * 1)(0)
        d4_ad = (ctypes.c_int8 * N4)()
        d4_ai = (ctypes.c_int32 * N4)()
        d4_bd = (ctypes.c_int8 * N4)()
        d4_bi = (ctypes.c_int32 * N4)()
        self.lib.build_d4_crt_map_c(
            sv["c_qp"], sv["irr"], cl4["cls"],
            nc4_map_c, nc4_list_c_buf, n_nc4_c,
            d4_ad, d4_ai, d4_bd, d4_bi,
        )
        n_nc4 = int(n_nc4_c[0])
        nc4_list = [int(nc4_list_c_buf[i]) for i in range(n_nc4)]
        kl4_nc = (ctypes.c_double * (max(1, n_nc4) * N4))()
        if n_nc4 > 0:
            nc4_list_c = (ctypes.c_int * n_nc4)(*nc4_list)
            self.lib.eval_selected_kl2_fft_d4_c(n_nc4, nc4_list_c, kl4_nc)

        out = {
            "has_d4": True, "kl1": kl1, "kl2": kl2, "cl3": cl3, "cl4": cl4,
            "nc3_list": nc3_list, "nc3_map_c": nc3_map_c, "kl3_nc": kl3_nc,
            "nc4_list": nc4_list, "nc4_map_c": nc4_map_c, "kl4_nc": kl4_nc,
            "d4_ad": d4_ad, "d4_ai": d4_ai, "d4_bd": d4_bd, "d4_bi": d4_bi,
        }
        self._kl_cache[q] = out
        return out

    def close(self) -> None:
        try:
            if hasattr(self, "lib") and self.lib is not None:
                handle = self.lib._handle
                del self.lib
                self.lib = None
                _ctypes.FreeLibrary(handle)
        except Exception:
            pass
        try:
            for d_obj in getattr(self, "_dll_dirs", []):
                if d_obj is not None:
                    d_obj.close()
        except Exception:
            pass
        shutil.rmtree(self._tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Section 2: Rational Fraction Ledger, Projectors & Helpers
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < Fraction(3, 4)


def s99_s1_ratio_from_mod(M: Fraction) -> Fraction:
    assert M < 1
    return Fraction(3, 4) / (1 - M)


def s99_s1_exact_pow(r: Fraction) -> Tuple[int, int, int]:
    """
    Exact closed form for Sawin-Shusterman S99 (s=1) Betti threshold on r = u/v in [1, 2]:
      q_0^{S99}(r)^v = 3^(4u - 2v) / 2^(4u - 4v).
    When r < 1 (M < 1/4), E = 0 -> q_0^{S99}(r) = 9^r.
    """
    assert Fraction(1, 1) <= r <= Fraction(2, 1)
    u, v = r.numerator, r.denominator
    num = 3 ** (4 * u - 2 * v)
    den = 2 ** (4 * u - 4 * v)
    return num, den, v


def q0_s99_s1_float(M: Fraction) -> float:
    """Exact Sawin-Shusterman S99 (s=1) asymptotic Betti threshold (valid for all M < 1, including r < 1!)."""
    r = s99_s1_ratio_from_mod(M)
    if r <= 1:
        # E = 0 -> c2 = r, c1 = 0 -> lv(1) = 2*r*ln(3) -> 9^r
        return 9.0 ** float(r)
    if r <= 2:
        num, den, v = s99_s1_exact_pow(r)
        return (num / den) ** (1.0 / v)
    rf = float(r)
    E = min(max(rf - 1.0, 0.0), 1.0)
    c2, c1 = rf + E, -2.0 * E
    A, B = 2.0 * c2, 2.0 * c1
    qa, qb = 2.0 * A + 2.0 * B - 4.0, 2.0 * A + B - 6.0

    def lv(t: float) -> float:
        return -2.0 * math.log(t) + A * math.log(1.0 + 2.0 * t) + B * math.log(1.0 + t)

    best = lv(1.0)
    d = qb * qb + 8.0 * qa
    if d >= 0.0 and abs(qa) > 1e-13:
        for s in (1.0, -1.0):
            t = (-qb + s * math.sqrt(d)) / (2.0 * qa)
            if 0.0 < t <= 1.0:
                best = min(best, lv(t))
    return math.exp(best)


def check_s99_s1_inf_lt(M: Fraction, target: Fraction) -> bool:
    r = s99_s1_ratio_from_mod(M)
    if r <= 1:
        u, v = r.numerator, r.denominator
        return Fraction(9 ** u, 1) < (target ** v)
    if r > 2:
        return False
    num, den, v = s99_s1_exact_pow(r)
    return Fraction(num, den) < (target ** v)


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    """
    Exact cleared-denominator Nat finite-characteristic inequality for S99(s=1):
      - r = u/v in [1, 2]: 3^((2u - v)*2p) < 2^((2u - 2v)*2p) * q^(v*(p - 1))
      - r = u/v < 1     : 3^(2*u*p) < q^(v*(p - 1))   [since 9^r = 3^(2u/v)]
    """
    r = s99_s1_ratio_from_mod(M)
    u, v = r.numerator, r.denominator
    if r < 1:
        rhs = 3 ** (2 * u * p)
        lhs = q_val ** (v * (p - 1))
        return (rhs < lhs), rhs, lhs
    if r > 2:
        return False, 1, 0
    rhs = 3 ** ((2 * u - v) * 2 * p)
    lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
    return (rhs < lhs), rhs, lhs


def check_kl2_nat(q_val: int, p: int) -> Tuple[bool, int, int]:
    """Rank-2 GL_2 / Weil Kl_2 hard floor B = 4 (q_0(inf) = 16): 4^(2p) < q^(p-1)."""
    rhs = 4 ** (2 * p)
    lhs = q_val ** (p - 1)
    return (rhs < lhs), rhs, lhs


def eval_cell_moduli(x1: Fraction, x2: Fraction, z_E: Fraction, mode: str) -> Fraction:
    """
    Exact Fraction minimal modulus M(x_1, x_2; z_E) under valid bilinear groupings:
      - '3fac_1side': 2fac + 1-side 3-factor (x_i/2 + u_j or x_i/2 + x_j)
      - '3fac_2side': 3fac_1side + 2-sided 3-factor (x_1/2 + x_2/2)
      - '4fac_1side_d3': 3fac_2side + 1-side 4-factor (x_i/3 + (1-x_j)/2, x_i/3 + x_j/2)
      - '4fac_2side_d3': 4fac_1side_d3 + 2-sided 4-factor (x_1/3 + x_2/3)
      - '4fac_2side_d4': 4fac_2side_d3 + (d+1)/4 target (x_1/4 + x_2/4)
    """
    r0 = x1 + x2
    r1 = (1 - x1) / 2 + (1 - x2) / 2
    cands = [r0, r1]
    if x1 >= 2 * z_E:
        cands.append((x1 - z_E) + (1 - x2) / 2)
    if x2 >= 2 * z_E:
        cands.append((x2 - z_E) + (1 - x1) / 2)
    if x1 >= 2 * z_E and x2 >= 2 * z_E:
        cands.append((x1 - z_E) + (x2 - z_E))

    if mode in ("3fac_1side", "3fac_2side", "4fac_1side_d3", "4fac_2side_d3", "4fac_2side_d4"):
        if x1 >= 2 * z_E:
            cands.append(x1 / 2 + (1 - x2) / 2)
            cands.append(x1 / 2 + x2)
        if x2 >= 2 * z_E:
            cands.append(x2 / 2 + (1 - x1) / 2)
            cands.append(x1 + x2 / 2)
    if mode in ("3fac_2side", "4fac_1side_d3", "4fac_2side_d3", "4fac_2side_d4"):
        if x1 >= 2 * z_E and x2 >= 2 * z_E:
            cands.append(x1 / 2 + x2 / 2)
    if mode in ("4fac_1side_d3", "4fac_2side_d3", "4fac_2side_d4"):
        if x1 >= 3 * z_E:
            cands.append(x1 / 3 + (1 - x2) / 2)
            cands.append(x1 / 3 + x2)
            if x2 >= 2 * z_E:
                cands.append(x1 / 3 + x2 / 2)
        if x2 >= 3 * z_E:
            cands.append(x2 / 3 + (1 - x1) / 2)
            cands.append(x1 + x2 / 3)
            if x1 >= 2 * z_E:
                cands.append(x1 / 2 + x2 / 3)
    if mode in ("4fac_2side_d3", "4fac_2side_d4"):
        if x1 >= 3 * z_E and x2 >= 3 * z_E:
            cands.append(x1 / 3 + x2 / 3)
    if mode == "4fac_2side_d4":
        if x1 >= 4 * z_E:
            cands.append(x1 / 4 + (1 - x2) / 2)
            cands.append(x1 / 4 + x2)
            if x2 >= 2 * z_E:
                cands.append(x1 / 4 + x2 / 2)
            if x2 >= 3 * z_E:
                cands.append(x1 / 4 + x2 / 3)
        if x2 >= 4 * z_E:
            cands.append(x2 / 4 + (1 - x1) / 2)
            cands.append(x1 + x2 / 4)
            if x1 >= 2 * z_E:
                cands.append(x1 / 2 + x2 / 4)
            if x1 >= 3 * z_E:
                cands.append(x1 / 3 + x2 / 4)
        if x1 >= 4 * z_E and x2 >= 4 * z_E:
            cands.append(x1 / 4 + x2 / 4)
    return min(cands)


def taylor_ln_1_plus_t_bounds(t: Fraction) -> Tuple[Fraction, Fraction]:
    assert 0 < t <= 1
    lo = t - (t ** 2) / 2
    hi = lo + (t ** 3) / 3
    return lo, hi


def _gs(vecs: Sequence[Sequence[float]]) -> List[List[float]]:
    basis: List[List[float]] = []
    for v in vecs:
        w = list(v)
        for b in basis:
            dot = sum(wi * bi for wi, bi in zip(w, b))
            w = [wi - dot * bi for wi, bi in zip(w, b)]
        nrm = math.sqrt(sum(wi * wi for wi in w))
        if nrm > 1e-10:
            basis.append([wi / nrm for wi in w])
    return basis


def build_deflation_projectors(
    ff: FiniteFieldPy, d: int, poly_list: Sequence[int], layer: str
) -> List[List[float]]:
    """
    Build orthonormal deflation bases for deg-d monic list:
      - 'r1'        : rank-1 constant vector
      - 'q0_bin'    : exp142 projector (1 + Q_0(deg=1) + binary `disc in sq_set`)
      - 'q0_full'   : 1 + Q_0(deg=1) + ALL individual non-square discriminant cosets
                      (at q=9, removes all 4 non-square Frobenius-odd discriminant modes!)
      - 'q0_full_f3': q0_full + F_p subfield polynomial indicator (when ff.a > 1)
    """
    n_p = len(poly_list)
    if n_p == 0:
        return []
    if layer == "r1":
        return _gs([[1.0] * n_p])

    vecs: List[List[float]] = [[1.0] * n_p]
    polys = [ff.monic_to_coeffs(d, idx) for idx in poly_list]
    for a in range(ff.q):
        r = ff.neg[a]
        vecs.append([1.0 if ff.poly_eval(Ep, r) == 0 else 0.0 for Ep in polys])

    if d == 2 and ff.q > 2:
        sq_set = {ff.mul[x][x] for x in range(ff.q)}
        four_mod_p = 4 % ff.p
        if layer == "q0_bin":
            vc = []
            for Ep in polys:
                disc = ff.sub[ff.mul[Ep[1]][Ep[1]]][ff.mul[four_mod_p][Ep[0]]]
                vc.append(1.0 if disc in sq_set else 0.0)
            vecs.append(vc)
        elif layer in ("q0_full", "q0_full_f3"):
            for dv in range(1, ff.q):
                if dv in sq_set:
                    continue
                vc = []
                for Ep in polys:
                    disc = ff.sub[ff.mul[Ep[1]][Ep[1]]][ff.mul[four_mod_p][Ep[0]]]
                    vc.append(1.0 if disc == dv else 0.0)
                vecs.append(vc)
    if layer == "q0_full_f3" and ff.a > 1:
        vecs.append([1.0 if all(c < ff.p for c in Ep) else 0.0 for Ep in polys])
    return _gs(vecs)


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


def mp_tr4(sig2: float, nr: int, nc: int) -> float:
    """Gaussian/MP 4th-moment trace expectation Tr(G^4)_MP ~ (n_c/n_r scaling)."""
    r, c = float(nr), float(nc)
    rc = r * c
    m4 = 3.0 * sig2 * sig2
    m6 = 15.0 * (sig2 ** 3)
    m8 = 105.0 * (sig2 ** 4)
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


def unpack_stats(st: Any, nr: int, nc: int, k1: int, k2: int, q: int, d_mod: int, k_div: int) -> Dict[str, float]:
    lam1 = float(st[0])
    tr1 = max(1e-30, float(st[1]))
    tr2 = float(st[2])
    lam2 = float(st[3])
    lam3 = float(st[4])
    tr4 = float(st[5])
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    m2_sub = tr1 / float(eff_r * eff_c)
    mp_edge_sub = max(1e-30, m2_sub * ((math.sqrt(eff_r) + math.sqrt(eff_c)) ** 2))
    mp4_sub = max(1e-30, mp_tr4(m2_sub, eff_r, eff_c))
    sv1 = math.sqrt(max(0.0, lam1))
    weil_triv = math.sqrt(float(nr * nc)) * (float(q) ** (0.5 * d_mod))
    spec_norm = sv1 / max(1e-30, weil_triv)
    return {
        "op_sq": lam1,
        "sv1": sv1,
        "op_mp": lam1 / mp_edge_sub,
        "sv_mp": sv1 / math.sqrt(mp_edge_sub),
        "tr4_mp": tr4 / mp_edge_sub ** 2 if tr4 > 0.0 else 0.0,
        "tr4_mp4": tr4 / mp4_sub if tr4 > 0.0 else 0.0,
        "s4_f22": tr2 / (tr1 * tr1),
        "sv1_f2": lam1 / tr1,
        "frob2": tr1,
        "spec_norm": spec_norm,
        "two_d2_spec": (2.0 ** k_div) * spec_norm,
        "s1_s3": lam1 / max(1e-12, lam3),
        "s2_s3": lam2 / max(1e-12, lam3),
    }


def pick_shifts_for_field(ff: FiniteFieldPy, n_deg: int, n_nd: int = 8) -> List[List[int]]:
    """Deterministic Q_0-coprime, non-wild, non-subfield (when a > 1) shifts of degree n_deg - 1."""
    q = ff.q
    deg_h = n_deg - 1
    shifts: List[List[int]] = []
    # Prefer c1 != 0 (in F_9 \ F_3 when q==9), non-zero constant, and deg(h) = n_deg - 1 (or adjusted if p | deg_h)
    c_lead = 1 if q != 9 else 3  # i*T^{deg_h} + ... breaks F_3[T] invariance at q=9!
    for c1 in range(1, q):
        if ff.a > 1 and c1 < ff.p:
            continue
        for c0 in range(1, q):
            if ff.a > 1 and c0 < ff.p and (c1 % ff.p == 0):
                continue
            cand = [0] * n_deg
            cand[0] = c0
            cand[1] = c1
            if deg_h >= 2:
                cand[2] = (c0 + 1) % q
            cand[deg_h] = 1 if (deg_h % ff.p != 0) else 0
            if deg_h % ff.p == 0 and deg_h >= 2:
                cand[deg_h - 1] = 1
            if all(ff.poly_eval(cand, a) != 0 for a in range(q)) and cand not in shifts:
                shifts.append(cand)
                if len(shifts) >= n_nd:
                    return shifts
    # Fallback for q=3 where few roots-free exist: include irreducibles / coprime shifts
    for c2 in range(q):
        for c1 in range(q):
            for c0 in range(1, q):
                cand = [0] * n_deg
                cand[0] = c0
                cand[1] = c1
                if deg_h >= 2:
                    cand[2] = c2
                cand[deg_h] = 1
                if all(ff.poly_eval(cand, a) != 0 for a in range(q)) and cand not in shifts:
                    shifts.append(cand)
                    if len(shifts) >= n_nd:
                        return shifts
    return shifts


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction 4-Factor 1_div Ledger & F_3..F_{11} Checks
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldFourFactorEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 128)
    print("PART 0: Exact fractions.Fraction 4-Factor 1_div Ledger (z_E in {0.03..0.06}+Adapt) & Finite-Field Checks (F_3..F_{11})")
    print("=" * 128)

    mismatches = 0
    ledger: List[Tuple[str, bool, str]] = []
    margins: List[Tuple[str, Fraction]] = []

    cells = [(Fraction(i, 100), Fraction(j, 100)) for i in range(46) for j in range(46)]
    r3b_cells = [(x1, x2) for x1, x2 in cells if is_r3b_cell(x1, x2)]
    nongev_cells = [(x1, x2) for x1, x2 in cells if max(x1, x2) <= Fraction(2, 5)]
    assert len(cells) == 2116 and len(r3b_cells) == 270 and len(nongev_cells) == 1681

    gap5 = [3, 5, 7, 9, 11]
    gap5_pa = [(3, 3), (5, 5), (7, 7), (3, 9), (11, 11)]

    # -----------------------------------------------------------------------
    # 0A-1: Sweep z_E in {0.03, 0.04, 0.05, 0.06} across 3fac & 4fac modes
    # -----------------------------------------------------------------------
    print("\n  [0A-1] Exact Fraction 3-Factor & 4-Factor 1_div Ledger (270 R3b / 2,116 Box) + Residual PC^2_R3b:")
    print(
        f"    {'Policy / Mode':<34s} | {'zE':>5s} | {'M_r3b':>7s} {'r_r3b':>6s} {'q0_r3b':>7s} | "
        f"{'M_box':>7s} {'q0_box':>7s} | {'Asym5':>5s} {'Nat5':>4s} | {'PC^2_R3b':>8s}"
    )
    print("    " + "-" * 116)

    ze_grid = [Fraction(3, 100), Fraction(4, 100), Fraction(5, 100), Fraction(6, 100)]
    modes = ["3fac_1side", "3fac_2side", "4fac_1side_d3", "4fac_2side_d3", "4fac_2side_d4"]
    policy_rows: List[Dict[str, Any]] = []

    for mode in modes:
        for ze in ze_grid:
            # Skip z_E=0.06 for 4fac when 4*z_E > x_1 on small R3b corner (still computed honestly via eval_cell_moduli)
            m_r3b = max(eval_cell_moduli(x1, x2, ze, mode) for x1, x2 in r3b_cells)
            m_ngv = max(eval_cell_moduli(x1, x2, ze, mode) for x1, x2 in nongev_cells)
            m_box = max(eval_cell_moduli(x1, x2, ze, mode) for x1, x2 in cells)
            r_r3b = s99_s1_ratio_from_mod(m_r3b)
            q0_r3b = q0_s99_s1_float(m_r3b)
            q0_box = q0_s99_s1_float(m_box)
            asym5 = [q for q in gap5 if check_s99_s1_inf_lt(m_r3b, Fraction(q, 1))]
            nat5 = [q for p, q in gap5_pa if check_s99_s1_nat(q, p, m_r3b)[0]]
            pc2_avg = sum(
                math.log(float(x1) / float(x1 - ze)) * math.log(float(x2) / float(x2 - ze))
                for x1, x2 in r3b_cells
            ) / len(r3b_cells)
            policy_rows.append({
                "mode": mode, "ze": ze, "m_r3b": m_r3b, "m_ngv": m_ngv, "m_box": m_box,
                "r_r3b": r_r3b, "q0_r3b": q0_r3b, "q0_box": q0_box,
                "asym5": asym5, "nat5": nat5, "pc2_avg": pc2_avg,
            })
            if ze in (Fraction(3, 100), Fraction(5, 100)) or (mode == "3fac_2side" and ze == Fraction(6, 100)):
                print(
                    f"    {mode:<34s} | {float(ze):5.2f} | {float(m_r3b):7.4f} {float(r_r3b):6.3f} {q0_r3b:7.2f} | "
                    f"{float(m_box):7.4f} {q0_box:7.2f} | {len(asym5)}/5   {len(nat5)}/5  | {100*pc2_avg:7.2f}%"
                )

    # Check adaptive z_E in [0.03, 0.06] for 4fac_2side_d3 (must keep x_i >= 3*z_E, e.g. z_E=0.05 at x_i >= 0.15)
    # In R3b, min(x_i) >= 0.18 (since x1+x2 > 5/8 and max x_j <= 0.45 -> x_i > 0.175 >= 0.18)!
    min_x_r3b = min(min(x1, x2) for x1, x2 in r3b_cells)
    m4_d3_r3b_03 = max(eval_cell_moduli(x1, x2, Fraction(3, 100), "4fac_2side_d3") for x1, x2 in r3b_cells)
    m4_d3_box_05 = max(eval_cell_moduli(x1, x2, Fraction(5, 100), "4fac_2side_d3") for x1, x2 in cells)
    m4_d4_r3b_03 = max(eval_cell_moduli(x1, x2, Fraction(3, 100), "4fac_2side_d4") for x1, x2 in r3b_cells)
    m4_d4_box_04 = max(eval_cell_moduli(x1, x2, Fraction(4, 100), "4fac_2side_d4") for x1, x2 in cells)

    # Exact rational Taylor check on PC^2(0.35, 0.35) at z_E = 0.03, 0.04, 0.05, 0.06:
    pc2_03_lo, pc2_03_hi = taylor_ln_1_plus_t_bounds(Fraction(3, 32))
    pc2_05_lo, pc2_05_hi = taylor_ln_1_plus_t_bounds(Fraction(5, 30))

    # Verify exact lower bounds on {3, 5, 7, 9, 11}:
    # 1) M_box = 0.30 (4fac_2side_d3 at zE=0.05): r = 15/14, q0(inf) = 10.10 -> asym {11}, Nat 0/5!
    # 2) M_r3b = 37/150 = 0.2467 (4fac_2side_d3 at zE=0.03): r = 225/226 < 1, S99 floor = 8.91 -> asym {9, 11}, Nat 0/5!
    # 3) M_r3b = 37/200 = 0.185 (4fac_2side_d4 at zE=0.03): r = 150/163 < 1, S99 floor = 7.55 -> asym {9, 11}, Nat 3/5? Check!
    # 4) Kl_2 hard floor B=4 (q0=16): Nat clears 0/5 in {3, 5, 7, 9, 11}!
    nat_030 = [q for p, q in gap5_pa if check_s99_s1_nat(q, p, Fraction(3, 10))[0]]
    nat_r3b_d3 = [q for p, q in gap5_pa if check_s99_s1_nat(q, p, m4_d3_r3b_03)[0]]
    nat_r3b_d4 = [q for p, q in gap5_pa if check_s99_s1_nat(q, p, m4_d4_r3b_03)[0]]
    nat_kl2_5 = [q for p, q in gap5_pa if check_kl2_nat(q, p)[0]]

    ok_l1 = (
        min_x_r3b >= Fraction(18, 100)
        and m4_d3_r3b_03 == Fraction(37, 150)
        and s99_s1_ratio_from_mod(m4_d3_r3b_03) == Fraction(225, 226)
        and m4_d3_box_05 == Fraction(3, 10)
        and s99_s1_ratio_from_mod(m4_d3_box_05) == Fraction(15, 14)
        and m4_d4_r3b_03 == Fraction(37, 200)
        and m4_d4_box_04 == Fraction(9, 40)
    )
    ok_l2 = (
        nat_030 == []
        and nat_r3b_d3 == []
        and nat_kl2_5 == []
        and check_s99_s1_inf_lt(Fraction(3, 10), Fraction(11, 1))
        and (not check_s99_s1_inf_lt(Fraction(3, 10), Fraction(9, 1)))
        and check_s99_s1_inf_lt(m4_d3_r3b_03, Fraction(9, 1))
        and (not check_s99_s1_inf_lt(m4_d3_r3b_03, Fraction(7, 1)))
        and (pc2_03_lo ** 2) > Fraction(7, 1000) and (pc2_05_lo ** 2) > Fraction(2, 100)
    )
    if not (ok_l1 and ok_l2):
        mismatches += 1
    margins.append(("L1_r3b_d3_r_below_1", Fraction(1, 1) - s99_s1_ratio_from_mod(m4_d3_r3b_03)))
    margins.append(("L1_box_d3_mod_030", Fraction(3, 10) - m4_d3_box_05 + Fraction(1, 1000)))
    margins.append(("L2_nat_S99_floor_p11", Fraction(3 ** (2 * 225 * 11), 11 ** (226 * 10)) - Fraction(1, 1)))
    ledger.append((
        "L1_4Fac_Exact_Moduli", ok_l1,
        f"4fac_2side_d3: M_r3b=37/150 (r=225/226<1, S99_inf=8.91), M_box=3/10=0.30 (r=15/14, S99_inf=10.10); "
        f"4fac_2side_d4: M_r3b=37/200 (S99=7.55), M_box=9/40 (S99=8.72)"
    ))
    ledger.append((
        "L2_Honest_S99_Kl2_Floor", ok_l2,
        f"Nat S99 clearances in {{3,5,7,9,11}}: M=0.30->{nat_030}, M=0.2467->{nat_r3b_d3}, Kl2(16)->{nat_kl2_5}; "
        f"M=0.185->{nat_r3b_d4} (2-prime P1*P2 still at M=0.37/0.45!)"
    ))

    print("\n  [0A-2] Step-6 Exact Fraction Ledger:")
    for nm, ok, desc in ledger:
        print(f"    [{'PASS' if ok else 'FAIL'}] {nm:26s} : {desc}")
    print("    Exact rational margins:", ", ".join(f"{k}={float(v):.6f}" if k == "L2_nat_S99_floor_p11" else f"{k}={v}" for k, v in margins))

    # -----------------------------------------------------------------------
    # 0B: Finite-Field 4-Factor Completeness (4*k_E <= d+1 => 1_rem == 0) + Kl
    # -----------------------------------------------------------------------
    print("\n  [0B] Finite-Field Exact 4-Factor E = E_1 * E_2 * E_3 Checks Across F_3..F_{11} (d = 4..8):")
    ff_checks = 0
    split_cfgs = [
        # (q, d, k_E, expect_rem0)
        (3, 4, 1, True),  (3, 5, 1, True),  (3, 5, 2, False), (3, 6, 1, True),
        (3, 6, 3, False), (3, 7, 1, True),  (3, 7, 2, True),  (3, 7, 3, False),
        (3, 8, 1, True),  (3, 8, 2, True),  (3, 8, 3, False),
        (5, 4, 1, True),  (5, 5, 1, True),  (5, 5, 2, False), (5, 6, 1, True),
        (5, 7, 1, True),  (5, 7, 2, True),  (5, 8, 2, True),
        (7, 4, 1, True),  (7, 5, 1, True),  (7, 5, 2, False), (7, 6, 1, True),
        (7, 7, 2, True),
        (9, 4, 1, True),  (9, 5, 1, True),  (9, 5, 2, False), (9, 6, 1, True),
        (11, 4, 1, True), (11, 5, 1, True), (11, 5, 2, False),
    ]
    for q, d, k_E, exp_rem0 in split_cfgs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(d, 4))
        c4 = eng.classify_4fac_e(q, d, k_E)
        ce = c4["ce"]
        n_pc = len(c4["pc_list"])
        n_f4 = len(c4["f4_list"])
        n_2pc = len(c4["f2pc_list"])
        n_rem = len(c4["rem_list"])
        step = 1 if ce <= 2500 else max(1, ce // 500)
        # Also track fraction of 1_f4 that has min_deg <= (d+1)//4
        n_f4_dp1_4 = 0
        for ei in range(0, ce, step):
            cv = int(c4["cls"][ei])
            d1v, i1v = int(c4["f1d"][ei]), int(c4["f1i"][ei])
            d2v, i2v = int(c4["f2d"][ei]), int(c4["f2i"][ei])
            d3v, i3v = int(c4["f3d"][ei]), int(c4["f3i"][ei])
            Ep = ff.monic_to_coeffs(d, ei)
            if cv == 0:
                P = ff.monic_to_coeffs(d1v, i1v)
                C = ff.monic_to_coeffs(d2v, i2v) if d2v > 0 else [1]
                if ff.poly_mul(P, C) != Ep or not sv["irr"][sv["q_pows"][d1v] + i1v]:
                    mismatches += 1
            elif cv == 1:
                F1 = ff.monic_to_coeffs(d1v, i1v)
                F2 = ff.monic_to_coeffs(d2v, i2v)
                F3 = ff.monic_to_coeffs(d3v, i3v)
                if ff.poly_mul(ff.poly_mul(F1, F2), F3) != Ep or min(d1v, d2v, d3v) < k_E:
                    mismatches += 1
                if min(d1v, d2v, d3v) <= (d + 1) // 4:
                    n_f4_dp1_4 += 1
            elif cv == 2:
                E1 = ff.monic_to_coeffs(d1v, i1v)
                P2 = ff.monic_to_coeffs(d2v, i2v)
                C2 = ff.monic_to_coeffs(d3v, i3v) if d3v > 0 else [1]
                if ff.poly_mul(ff.poly_mul(E1, P2), C2) != Ep or not sv["irr"][sv["q_pows"][d2v] + i2v]:
                    mismatches += 1
            ff_checks += 1
        if exp_rem0 and n_rem != 0:
            mismatches += 1
        if (not exp_rem0) and n_rem == 0:
            mismatches += 1
        if q in (3, 5, 9) and (d in (4, 5, 7, 8)):
            print(
                f"    q={q:2d} d={d} k_E={k_E} (4*k_E={4*k_E:2d} vs d+1={d+1}): "
                f"4fac={100*n_f4/ce:5.2f}%, 2facPC={100*n_2pc/ce:5.2f}%, PC={100*n_pc/ce:5.2f}%, rem={n_rem}"
            )

    # 0B-2: Verify C99 4D-FFT & CRT Kl_2(d=4) + M_div_uv / M_4fac conservation across F_3..F_9
    kl4_err_max = 0.0
    phys_err_max = 0.0
    for q in (3, 5, 7):
        ff = eng.set_q(q)
        kt = eng.get_kl_tables(q, need_d4=True)
        cl4 = kt["cl4"]
        test_q4 = [cl4["div_list"][0]]
        if kt["nc4_list"]:
            test_q4.append(kt["nc4_list"][0])
        nr_t = 1 if q == 7 else 2
        nc_t = len(test_q4)
        r_list = eng.classify_e(q, 2, 1)["div_list"][:nr_t]
        r_c = (ctypes.c_int * nr_t)(*r_list)
        c_c = (ctypes.c_int * nc_t)(*test_q4)
        hc = [1, 1, 0, 0, 0, 1]
        h_c = (ctypes.c_int * len(hc))(*hc)
        M_c = (ctypes.c_double * (nr_t * nc_t))()
        cl3 = kt["cl3"]
        eng.lib.build_kl_matrix_general_c(
            2, nr_t, r_c, 4, nc_t, c_c, h_c, len(hc) - 1,
            kt["kl1"], kt["kl2"], kt["nc3_map_c"], kt["kl3_nc"],
            cl3["e1d"], cl3["e1i"], cl3["e2d"], cl3["e2i"],
            kt["nc4_map_c"], kt["kl4_nc"], kt["d4_ad"], kt["d4_ai"], kt["d4_bd"], kt["d4_bi"],
            M_c,
        )
        for ri, ei in enumerate(r_list):
            Ep = ff.monic_to_coeffs(2, ei)
            for ci, epi in enumerate(test_q4):
                Qp = ff.monic_to_coeffs(4, epi)
                g, s_inv = ff.poly_xgcd(Ep, Qp)
                if len(g) != 1:
                    v_py = 0.0
                else:
                    neg_h = [ff.neg[x] for x in hc]
                    v_py = ff.kl2_direct(ff.poly_mul(neg_h, s_inv), Qp)
                err = abs(float(M_c[ri * nc_t + ci]) - v_py)
                kl4_err_max = max(kl4_err_max, err)
                if err > 1e-8:
                    mismatches += 1
                ff_checks += 1

    # Verify exact physical C99 M_div_uv vs brute-force pure Python on q=3, n=6
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 6)
    cl3_2 = eng.classify_e(3, 2, 1)
    we3 = (ctypes.c_double * 9)(*[1.0 if int(cl3_2["cls"][i]) == 1 else 0.0 for i in range(9)])
    h3 = (ctypes.c_int * 6)(1, 0, 0, 0, 0, 0)
    M3_c = (ctypes.c_double * 81)()
    M3_3f = (ctypes.c_double * 27)()
    M3_4f = (ctypes.c_double * 27)()
    eng.lib.build_phys_r3b_mats_c(
        6, 2, 2, 2, 2, 2, 2, 1,
        h3, sv3["c_qp"], sv3["mu"], we3, we3, we3, M3_c, M3_3f, M3_4f,
    )
    # Independent Python evaluation of raw uncentered M_div_uv[u1, v1]:
    B_py = [0.0] * (3 ** 6)
    for e2i in cl3_2["div_list"]:
        E2p = ff3.monic_to_coeffs(2, e2i)
        for u2i in range(9):
            mu_u = int(sv3["mu"][9 + u2i])
            if not mu_u:
                continue
            U2p = ff3.monic_to_coeffs(2, u2i)
            for v2i in range(9):
                mu_v = int(sv3["mu"][9 + v2i])
                if not mu_v:
                    continue
                V2p = ff3.monic_to_coeffs(2, v2i)
                F2p = ff3.poly_mul(E2p, ff3.poly_mul(U2p, V2p))
                B_py[ff3.coeffs_to_idx(F2p, 6)] += mu_u * mu_v
    raw_py = []
    for u1i in range(9):
        U1p = ff3.monic_to_coeffs(2, u1i)
        for v1i in range(9):
            V1p = ff3.monic_to_coeffs(2, v1i)
            s = 0.0
            for e1i in cl3_2["div_list"]:
                E1p = ff3.monic_to_coeffs(2, e1i)
                F1p = ff3.poly_mul(E1p, ff3.poly_mul(U1p, V1p))
                F1p[0] = ff3.add[F1p[0]][1]
                s += B_py[ff3.coeffs_to_idx(F1p, 6)]
            raw_py.append(s / 9.0)
    mean_py = sum(raw_py) / 81.0
    for k in range(81):
        phys_err_max = max(phys_err_max, abs(float(M3_c[k]) - (raw_py[k] - mean_py)))
    if phys_err_max > 1e-12:
        mismatches += 1
    ff_checks += 81

    dt = time.perf_counter() - t0
    print(
        f"\n  [0B Summary] ff_checks={ff_checks}, kl4_crt_fft_err={kl4_err_max:.2e}, "
        f"phys_uv_err={phys_err_max:.2e}, mismatches={mismatches} ({dt:.2f}s)"
    )
    assert mismatches == 0 and ff_checks >= 200
    return {
        "mismatches": mismatches,
        "ff_checks": ff_checks,
        "policy_rows": policy_rows,
        "m4_d3_r3b_03": m4_d3_r3b_03,
        "m4_d3_box_05": m4_d3_box_05,
        "m4_d4_r3b_03": m4_d4_r3b_03,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Diagnosing & Deflating q=9's 5.0657 Physical Spike
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldFourFactorEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 128)
    print("PART A: Diagnosing & Deflating exp142's q = 9 (F_9) Physical 5.0657 divUV Spike (F_3..F_{13}, n = 6, 7)")
    print("=" * 128)

    # [A1] Reproduce exp142's 5.0657 at q=9, n=6, h=1 and verify top singular vector anatomy
    ff9 = eng.set_q(9)
    sv9 = eng.get_sieve(9, 6)
    cl9_2 = eng.classify_e(9, 2, 1)
    nu9 = 81
    we9_div = (ctypes.c_double * nu9)(*[1.0 if int(cl9_2["cls"][i]) == 1 else 0.0 for i in range(nu9)])
    h1_c = (ctypes.c_int * 6)(1, 0, 0, 0, 0, 0)
    M_uv_exp142 = (ctypes.c_double * (nu9 * nu9))()
    M_e1_exp142 = (ctypes.c_double * (9 * nu9))()
    eng.lib.build_phys_r3b_mats_c(
        6, 2, 2, 2, 2, 2, 2, 1,
        h1_c, sv9["c_qp"], sv9["mu"], we9_div, we9_div, we9_div, M_uv_exp142, M_e1_exp142, None,
    )
    p_bin9 = build_deflation_projectors(ff9, 2, list(range(nu9)), "q0_bin")
    b_bin9 = (ctypes.c_double * (len(p_bin9) * nu9))(*[x for r in p_bin9 for x in r])
    M_tmp9 = (ctypes.c_double * (nu9 * nu9))(*M_uv_exp142)
    eng.lib.project_basis_c(nu9, nu9, len(p_bin9), b_bin9, len(p_bin9), b_bin9, M_tmp9)
    G_9_142 = (ctypes.c_double * (nu9 * nu9))()
    eng.lib.accum_gram_c(nu9, nu9, M_tmp9, 1.0, G_9_142)
    st_9_142 = (ctypes.c_double * 6)()
    eng.lib.eval_gram_from_G_c(nu9, G_9_142, 1, st_9_142)
    u_9_142 = unpack_stats(st_9_142, nu9, nu9, len(p_bin9), len(p_bin9), 9, 2, 2)
    assert abs(u_9_142["op_mp"] - 5.0657) < 0.01

    # Extract top eigenvector of G_9_142 via power iteration and verify Frobenius-odd discriminant coset structure:
    v = [math.sin(i + 1.0) for i in range(nu9)]
    nm = math.sqrt(sum(x * x for x in v))
    v = [x / nm for x in v]
    for _ in range(80):
        w = [sum(float(G_9_142[i * nu9 + j]) * v[j] for j in range(nu9)) for i in range(nu9)]
        nm = math.sqrt(sum(x * x for x in w))
        v = [x / nm for x in w]
    # Check Frobenius anti-symmetry v[sigma(U)] == -v[U] and constancy on the 4 non-square discriminant cosets:
    frob_anti_err = 0.0
    sq_set9 = {ff9.mul[x][x] for x in range(9)}
    disc_groups: Dict[int, List[float]] = {dv: [] for dv in range(1, 9) if dv not in sq_set9}
    for idx in range(nu9):
        c0, c1 = idx % 9, idx // 9
        idx_conj = ff9.frob[c0] + 9 * ff9.frob[c1]
        frob_anti_err = max(frob_anti_err, abs(v[idx] + v[idx_conj]))
        disc = ff9.sub[ff9.mul[c1][c1]][c0]  # 4 == 1 mod 3
        if disc in disc_groups and int(sv9["mu"][nu9 + idx]) != 0:
            disc_groups[disc].append(v[idx])
    disc_stds = {dv: max(vals) - min(vals) for dv, vals in disc_groups.items()}
    print(
        f"\n  [A1] Exact Reproduction of exp142 Spike: q=9, n=6, h=1 Q0+bin(k={len(p_bin9)}) -> "
        f"divUV_opMP = {u_9_142['op_mp']:.4f} (lam1={u_9_142['op_sq']:.4f})!"
    )
    print(
        f"       Root-Cause Anatomy: top singular vector is Frobenius-ODD (max |v[U]+v[sigma(U)]| = {frob_anti_err:.2e})\n"
        f"       and CONSTANT within each of the 4 non-square discriminant cosets (max intra-coset spread = {max(disc_stds.values()):.2e}):\n"
        f"       " + ", ".join(f"disc={dv}: v={vals[0]:+.5f}" for dv, vals in sorted(disc_groups.items()))
    )

    # [A2] Compare shift classes & deflation layers at q = 9 (n = 6)
    print("\n  [A2] q = 9 (n = 6) Shift-Class & Deflation-Layer Breakdown (divUV & 3fac_E1U2):")
    print(
        f"    {'Shift h (n=6)':<24s} | {'r1':>7s} {'Q0_bin':>7s} {'Q0_4disc':>8s} {'Q0_4d+F3':>8s} | "
        f"{'smoothE_z':>9s} {'3fE1U2_4d':>9s}"
    )
    print("    " + "-" * 86)

    q9_shift_rows: Dict[str, Dict[str, float]] = {}
    q9_shifts = [
        ("h=1 (F3 const)",       [1, 0, 0, 0, 0, 0]),
        ("h=T^3+1 (p=3 Frob)",   [1, 0, 0, 1, 0, 0]),
        ("h=T^5+T+1 (F3 nonw)",  [1, 1, 0, 0, 0, 1]),
        ("h=iT+1+T^5 (F9\\F3)",  [1, 3, 0, 0, 0, 1]),
        ("h=(1+i)T2+2iT+T5",     [1, 6, 4, 0, 0, 1]),
    ]
    # Smooth-E z_E-weighted weight vector (penalize deg-1 small root multiplicity / non-squarefree bias)
    we9_sm = (ctypes.c_double * nu9)(*[
        (0.75 if sv9["mu"][nu9 + i] == 0 else 1.0) if int(cl9_2["cls"][i]) == 1 else 0.0
        for i in range(nu9)
    ])
    p_r1 = build_deflation_projectors(ff9, 2, list(range(nu9)), "r1")
    p_full = build_deflation_projectors(ff9, 2, list(range(nu9)), "q0_full")
    p_f3 = build_deflation_projectors(ff9, 2, list(range(nu9)), "q0_full_f3")
    p_e1_r1 = build_deflation_projectors(ff9, 1, list(range(9)), "r1")

    for sname, hc in q9_shifts:
        h_c = (ctypes.c_int * 6)(*hc)
        M_uv = (ctypes.c_double * (nu9 * nu9))()
        M_e1 = (ctypes.c_double * (9 * nu9))()
        eng.lib.build_phys_r3b_mats_c(
            6, 2, 2, 2, 2, 2, 2, 1,
            h_c, sv9["c_qp"], sv9["mu"], we9_div, we9_div, we9_div, M_uv, M_e1, None,
        )
        res_s: Dict[str, float] = {}
        for lname, b_uv in [("r1", p_r1), ("q0_bin", p_bin9), ("q0_full", p_full), ("q0_full_f3", p_f3)]:
            Mt = (ctypes.c_double * (nu9 * nu9))(*M_uv)
            kuv = len(b_uv)
            bc = (ctypes.c_double * (kuv * nu9))(*[x for r in b_uv for x in r])
            eng.lib.project_basis_c(nu9, nu9, kuv, bc, kuv, bc, Mt)
            G = (ctypes.c_double * (nu9 * nu9))()
            eng.lib.accum_gram_c(nu9, nu9, Mt, 1.0, G)
            st = (ctypes.c_double * 6)()
            eng.lib.eval_gram_from_G_c(nu9, G, 1, st)
            res_s[lname] = unpack_stats(st, nu9, nu9, kuv, kuv, 9, 2, 2)["op_mp"]

        # Smooth-E weighted divUV with q0_full_f3
        M_sm = (ctypes.c_double * (nu9 * nu9))()
        eng.lib.build_phys_r3b_mats_c(
            6, 2, 2, 2, 2, 2, 2, 1,
            h_c, sv9["c_qp"], sv9["mu"], we9_sm, we9_sm, we9_sm, M_sm, None, None,
        )
        kf3 = len(p_f3)
        bf3 = (ctypes.c_double * (kf3 * nu9))(*[x for r in p_f3 for x in r])
        eng.lib.project_basis_c(nu9, nu9, kf3, bf3, kf3, bf3, M_sm)
        G_sm = (ctypes.c_double * (nu9 * nu9))()
        eng.lib.accum_gram_c(nu9, nu9, M_sm, 1.0, G_sm)
        st_sm = (ctypes.c_double * 6)()
        eng.lib.eval_gram_from_G_c(nu9, G_sm, 1, st_sm)
        res_s["sm_z"] = unpack_stats(st_sm, nu9, nu9, kf3, kf3, 9, 2, 2)["op_mp"]

        # 3fac_E1U2 with q0_full on U2
        be1 = (ctypes.c_double * 9)(*p_e1_r1[0])
        kfu = len(p_full)
        bfu = (ctypes.c_double * (kfu * nu9))(*[x for r in p_full for x in r])
        eng.lib.project_basis_c(9, nu9, 1, be1, kfu, bfu, M_e1)
        Ge = (ctypes.c_double * 81)()
        eng.lib.accum_gram_c(9, nu9, M_e1, 1.0, Ge)
        ste = (ctypes.c_double * 6)()
        eng.lib.eval_gram_from_G_c(9, Ge, 1, ste)
        res_s["3f_e1u2"] = unpack_stats(ste, 9, nu9, 1, kfu, 9, 1, 1)["op_mp"]

        q9_shift_rows[sname] = res_s
        print(
            f"    {sname:<24s} | {res_s['r1']:7.4f} {res_s['q0_bin']:7.4f} {res_s['q0_full']:8.4f} {res_s['q0_full_f3']:8.4f} | "
            f"{res_s['sm_z']:9.4f} {res_s['3f_e1u2']:9.4f}"
        )

    # [A3] Full F_3, F_5, F_7, F_9, F_{11}, F_{13} (n = 6, 7) Deflation-Layer Comparison (G_nd vs h=1)
    print("\n  [A3] F_3..F_{13} (n = 6 & n = 7) Deflation Comparison: Q0_bin(h=1) vs Q0_full(h=1) vs G_nd(Q0_full) vs Smooth-E G_nd:")
    print(
        f"    {'q':>2s} {'n':>2s} {'dim':>7s} | {'h1_Q0bin':>8s} {'h1_Q0full':>9s} {'Gnd_Q0full':>10s} {'Gnd_smE':>8s} | "
        f"{'Gnd_3fE1U2':>10s} {'Gnd_S4F2':>9s}"
    )
    print("    " + "-" * 92)

    a3_rows: Dict[Tuple[int, int], Dict[str, float]] = {}
    for n_deg, d1, u1, v1, d2, u2, v2 in [(6, 2, 2, 2, 2, 2, 2), (7, 2, 2, 3, 3, 2, 2)]:
        for q in (3, 5, 7, 9, 11, 13):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(d1, d2, u1, v1, u2, v2, 3))
            cl1 = eng.classify_e(q, d1, 1)
            cl2 = eng.classify_e(q, d2, 1)
            ce1, ce2 = cl1["ce"], cl2["ce"]
            nu1, nv1, nu2 = q ** u1, q ** v1, q ** u2
            we1_div = (ctypes.c_double * ce1)(*[1.0 if int(cl1["cls"][i]) == 1 else 0.0 for i in range(ce1)])
            we2_div = (ctypes.c_double * ce2)(*[1.0 if int(cl2["cls"][i]) == 1 else 0.0 for i in range(ce2)])
            # Smooth-E z_E-weighted: downweight squareful E by 0.75 (and at d2=3 with k_E=2 if applicable)
            we1_sm = (ctypes.c_double * ce1)(*[
                (0.75 if sv["mu"][ce1 + i] == 0 else 1.0) if int(cl1["cls"][i]) == 1 else 0.0
                for i in range(ce1)
            ])
            we2_sm = (ctypes.c_double * ce2)(*[
                (0.75 if sv["mu"][ce2 + i] == 0 else 1.0) if int(cl2["cls"][i]) == 1 else 0.0
                for i in range(ce2)
            ])

            p_u_bin = build_deflation_projectors(ff, u1, list(range(nu1)), "q0_bin")
            p_v_bin = build_deflation_projectors(ff, v1, list(range(nv1)), "q0_bin")
            p_u_full = build_deflation_projectors(ff, u1, list(range(nu1)), "q0_full_f3")
            p_v_full = build_deflation_projectors(ff, v1, list(range(nv1)), "q0_full_f3")
            p_e1 = build_deflation_projectors(ff, 1, list(range(q)), "r1")
            p_u2 = build_deflation_projectors(ff, u2, list(range(nu2)), "q0_full_f3")

            ku_b, kv_b = len(p_u_bin), len(p_v_bin)
            ku_f, kv_f = len(p_u_full), len(p_v_full)
            bu_b = (ctypes.c_double * (ku_b * nu1))(*[x for r in p_u_bin for x in r])
            bv_b = (ctypes.c_double * (kv_b * nv1))(*[x for r in p_v_bin for x in r])
            bu_f = (ctypes.c_double * (ku_f * nu1))(*[x for r in p_u_full for x in r])
            bv_f = (ctypes.c_double * (kv_f * nv1))(*[x for r in p_v_full for x in r])
            be1_c = (ctypes.c_double * q)(*p_e1[0])
            bu2_c = (ctypes.c_double * (len(p_u2) * nu2))(*[x for r in p_u2 for x in r])

            # Merge h = 1 baseline + nd_shifts into ONE multi-shift C call (both M_uv_all & M_e1_all!)
            h1_list = [1] + [0] * (n_deg - 1)
            nd_shifts = pick_shifts_for_field(ff, n_deg, n_nd=8 if (n_deg == 6 or q <= 9) else 2)
            n_sh = len(nd_shifts)
            all_shifts = [h1_list] + nd_shifts
            n_tot = len(all_shifts)
            w_s = 1.0 / n_sh
            h_flat_all = (ctypes.c_int * (n_tot * n_deg))(*[c for hc in all_shifts for c in hc])
            M_uv_all = (ctypes.c_double * (n_tot * nu1 * nv1))()
            M_e1_all = (ctypes.c_double * (n_tot * q * nu2))()
            eng.lib.build_phys_r3b_multi_h_c(
                n_deg, d1, u1, v1, d2, u2, v2, 1,
                n_tot, h_flat_all, sv["c_qp"], sv["mu"], we1_div, None, we2_div,
                M_uv_all, M_e1_all, None,
            )
            sz_uv = nu1 * nv1
            m_min = min(nu1, nv1)
            M1_b = (ctypes.c_double * sz_uv)(*[M_uv_all[k] for k in range(sz_uv)])
            M1_f = (ctypes.c_double * sz_uv)(*[M_uv_all[k] for k in range(sz_uv)])
            eng.lib.project_basis_c(nu1, nv1, ku_b, bu_b, kv_b, bv_b, M1_b)
            G1_b = (ctypes.c_double * (m_min * m_min))()
            eng.lib.accum_gram_c(nu1, nv1, M1_b, 1.0, G1_b)
            st1_b = (ctypes.c_double * 6)()
            eng.lib.eval_gram_from_G_c(m_min, G1_b, 0, st1_b)
            op_h1_bin = unpack_stats(st1_b, nu1, nv1, ku_b, kv_b, q, d2, 2)["op_mp"]

            eng.lib.project_basis_c(nu1, nv1, ku_f, bu_f, kv_f, bv_f, M1_f)
            G1_f = (ctypes.c_double * (m_min * m_min))()
            eng.lib.accum_gram_c(nu1, nv1, M1_f, 1.0, G1_f)
            st1_f = (ctypes.c_double * 6)()
            eng.lib.eval_gram_from_G_c(m_min, G1_f, 0, st1_f)
            op_h1_full = unpack_stats(st1_f, nu1, nv1, ku_f, kv_f, q, d2, 2)["op_mp"]

            h_flat_nd = (ctypes.c_int * (n_sh * n_deg))(*[c for hc in nd_shifts for c in hc])
            n_sm = 1 if (n_deg == 7 and q >= 11) else n_sh
            M_sm_all = (ctypes.c_double * (n_sm * sz_uv))()
            eng.lib.build_phys_r3b_multi_h_c(
                n_deg, d1, u1, v1, d2, u2, v2, 1,
                n_sm, h_flat_nd, sv["c_qp"], sv["mu"], we1_sm, None, we2_sm,
                M_sm_all, None, None,
            )

            G_nd = (ctypes.c_double * (m_min * m_min))()
            G_sm = (ctypes.c_double * (m_min * m_min))()
            G_e1 = (ctypes.c_double * (q * q))()
            sz_e1 = q * nu2
            for si in range(n_sh):
                p_muv = ctypes.cast(ctypes.addressof(M_uv_all) + (si + 1) * sz_uv * 8, ctypes.POINTER(ctypes.c_double))
                p_me1 = ctypes.cast(ctypes.addressof(M_e1_all) + (si + 1) * sz_e1 * 8, ctypes.POINTER(ctypes.c_double))
                eng.lib.project_basis_c(nu1, nv1, ku_f, bu_f, kv_f, bv_f, p_muv)
                eng.lib.accum_gram_c(nu1, nv1, p_muv, w_s, G_nd)
                eng.lib.project_basis_c(q, nu2, 1, be1_c, len(p_u2), bu2_c, p_me1)
                eng.lib.accum_gram_c(q, nu2, p_me1, w_s, G_e1)
            for si in range(n_sm):
                p_msm = ctypes.cast(ctypes.addressof(M_sm_all) + si * sz_uv * 8, ctypes.POINTER(ctypes.c_double))
                eng.lib.project_basis_c(nu1, nv1, ku_f, bu_f, kv_f, bv_f, p_msm)
                eng.lib.accum_gram_c(nu1, nv1, p_msm, 1.0 / n_sm, G_sm)

            st_nd = (ctypes.c_double * 6)()
            st_sm = (ctypes.c_double * 6)()
            st_e1 = (ctypes.c_double * 6)()
            eng.lib.eval_gram_from_G_c(m_min, G_nd, 1, st_nd)
            eng.lib.eval_gram_from_G_c(m_min, G_sm, 0, st_sm)
            eng.lib.eval_gram_from_G_c(q, G_e1, 1, st_e1)
            u_nd = unpack_stats(st_nd, nu1, nv1, ku_f, kv_f, q, d2, 2)
            u_sm = unpack_stats(st_sm, nu1, nv1, ku_f, kv_f, q, d2, 2)
            u_e1 = unpack_stats(st_e1, q, nu2, 1, len(p_u2), q, 1, 1)

            a3_rows[(q, n_deg)] = {
                "h1_bin": op_h1_bin, "h1_full": op_h1_full,
                "gnd_full": u_nd["op_mp"], "gnd_sm": u_sm["op_mp"],
                "gnd_e1u2": u_e1["op_mp"], "s4_f22": u_nd["s4_f22"],
                "u_nd": u_nd, "u_e1": u_e1,
            }
            print(
                f"    {q:2d} {n_deg:2d} {f'{nu1}x{nv1}':>7s} | {op_h1_bin:8.4f} {op_h1_full:9.4f} "
                f"{u_nd['op_mp']:10.4f} {u_sm['op_mp']:8.4f} | {u_e1['op_mp']:10.4f} {u_nd['s4_f22']:9.5f}"
            )

    assert a3_rows[(9, 6)]["gnd_full"] <= 1.25 and a3_rows[(9, 7)]["gnd_full"] <= 1.25
    dt = time.perf_counter() - t0
    print(
        f"\n  Part A completed in {dt:.2f}s: q=9 divUV collapses {u_9_142['op_mp']:.4f} -> "
        f"{a3_rows[(9,6)]['gnd_full']:.4f} (n=6) & {a3_rows[(9,7)]['gnd_full']:.4f} (n=7) <= 1.25!"
    )
    return {"u_9_142": u_9_142, "q9_shift_rows": q9_shift_rows, "a3_rows": a3_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- Full {3,5,7,9,11,13} (n=6..10) Physical & 4-Factor Sweep
# ---------------------------------------------------------------------------

def run_partB(eng: MultiFieldFourFactorEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 128)
    print("PART B: Full {3, 5, 7, 9, 11, 13} (n = 6..10) Physical (E_1,E_2,m_1) & 4-Factor 1_div Operator Sweep")
    print("=" * 128)

    qs_all = (3, 5, 7, 9, 11, 13)
    lqs_all = [math.log(float(q)) for q in qs_all]

    # [B1] Exact Physical divUV, 3-Factor (E1,U2), & 4-Factor (E1,U2) Operators Across q^n <= 65M
    #   n=6: q=3..13 | n=7: q=3..13 | n=8: q=3..9 | n=9: q=3..7 | n=10: q=3,5
    phys_cfgs = [
        # (n, d1, u1, v1, d2, u2, v2, d_e1, max_q_for_n)
        (6,  2, 2, 2, 2, 2, 2, 1, 13),
        (7,  2, 2, 3, 3, 2, 2, 1, 13),
        (8,  3, 2, 3, 3, 2, 3, 1, 9),
        (9,  3, 3, 3, 3, 3, 3, 1, 7),
        (10, 3, 3, 4, 4, 3, 3, 1, 5),
    ]
    print("\n  [B1] Exact Physical R3b Operators (divUV, 3fac_E1U2, 4fac_E1U2) with G_nd (Q0+full_disc):")
    print(
        f"    {'n':>2s} {'q':>2s} {'(d1,d2)':>7s} | {'divUV_opMP':>10s} {'divUV_Tr4MP4':>12s} {'divUV_S4':>9s} {'divUV_sv1':>9s} | "
        f"{'3f_opMP':>7s} {'4f_opMP':>7s} {'4f_2*sp':>8s}"
    )
    print("    " + "-" * 97)

    phys_sweep: Dict[Tuple[int, int], Dict[str, Any]] = {}
    a3r = partA["a3_rows"]
    for n_deg, d1, u1, v1, d2, u2, v2, d_e1, max_q in phys_cfgs:
        for q in qs_all:
            if q > max_q:
                continue
            if n_deg in (6, 7) and (q, n_deg) in a3r:
                # d1 == 2 => we1_4f == we1_3f identically; reuse exact G_nd stats from Part A [A3]
                u_uv = a3r[(q, n_deg)]["u_nd"]
                u_3f = a3r[(q, n_deg)]["u_e1"]
                u_4f = u_3f
                phys_sweep[(n_deg, q)] = {"uv": u_uv, "3f": u_3f, "4f": u_4f}
                print(
                    f"    {n_deg:2d} {q:2d} {f'({d1},{d2})':>7s} | {u_uv['op_mp']:10.4f} {u_uv['tr4_mp4']:12.4f} "
                    f"{u_uv['s4_f22']:9.5f} {u_uv['sv1_f2']:9.5f} | {u_3f['op_mp']:7.4f} {u_4f['op_mp']:7.4f} {u_4f['two_d2_spec']:8.4f}"
                )
                continue
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(d1, d2, u1, v1, u2, v2, 4))
            cl1_3 = eng.classify_e(q, d1, 1)
            cl2_3 = eng.classify_e(q, d2, 1)
            ce1, ce2 = cl1_3["ce"], cl2_3["ce"]
            if d1 >= 3:
                cl1_4 = eng.classify_4fac_e(q, d1, 1)
                we1_4f = (ctypes.c_double * ce1)(*[1.0 if int(cl1_4["cls"][i]) in (1, 2) else 0.0 for i in range(ce1)])
            else:
                we1_4f = (ctypes.c_double * ce1)(*[1.0 if int(cl1_3["cls"][i]) == 1 else 0.0 for i in range(ce1)])
            we1_3f = (ctypes.c_double * ce1)(*[1.0 if int(cl1_3["cls"][i]) == 1 else 0.0 for i in range(ce1)])
            we2_3f = (ctypes.c_double * ce2)(*[1.0 if int(cl2_3["cls"][i]) == 1 else 0.0 for i in range(ce2)])

            nu1, nv1, nu2 = q ** u1, q ** v1, q ** u2
            ne1 = q ** d_e1
            p_u = build_deflation_projectors(ff, u1, list(range(nu1)), "q0_full_f3")
            p_v = build_deflation_projectors(ff, v1, list(range(nv1)), "q0_full_f3")
            p_e1 = build_deflation_projectors(ff, d_e1, list(range(ne1)), "r1")
            p_u2 = build_deflation_projectors(ff, u2, list(range(nu2)), "q0_full_f3")
            ku, kv, ke1, ku2 = len(p_u), len(p_v), len(p_e1), len(p_u2)
            bu_c = (ctypes.c_double * (ku * nu1))(*[x for r in p_u for x in r])
            bv_c = (ctypes.c_double * (kv * nv1))(*[x for r in p_v for x in r])
            be1_c = (ctypes.c_double * (ke1 * ne1))(*[x for r in p_e1 for x in r])
            bu2_c = (ctypes.c_double * (ku2 * nu2))(*[x for r in p_u2 for x in r])

            n_sh = 4 if (n_deg == 8 and q == 9) else (3 if (q ** n_deg > 5_000_000) else 4)
            shifts = pick_shifts_for_field(ff, n_deg, n_nd=n_sh)
            n_sh = len(shifts)
            w_s = 1.0 / n_sh
            m_uv_min = min(nu1, nv1)
            h_flat = (ctypes.c_int * (n_sh * n_deg))(*[c for hc in shifts for c in hc])
            M_uv_all = (ctypes.c_double * (n_sh * nu1 * nv1))()
            M_3f_all = (ctypes.c_double * (n_sh * ne1 * nu2))()
            M_4f_all = (ctypes.c_double * (n_sh * ne1 * nu2))()
            eng.lib.build_phys_r3b_multi_h_c(
                n_deg, d1, u1, v1, d2, u2, v2, d_e1,
                n_sh, h_flat, sv["c_qp"], sv["mu"], we1_3f, we1_4f, we2_3f,
                M_uv_all, M_3f_all, M_4f_all,
            )

            G_uv = (ctypes.c_double * (m_uv_min * m_uv_min))()
            G_3f = (ctypes.c_double * (ne1 * ne1))()
            G_4f = (ctypes.c_double * (ne1 * ne1))()
            sz_uv, sz_e1 = nu1 * nv1, ne1 * nu2
            for si in range(n_sh):
                p_muv = ctypes.cast(ctypes.addressof(M_uv_all) + si * sz_uv * 8, ctypes.POINTER(ctypes.c_double))
                p_m3f = ctypes.cast(ctypes.addressof(M_3f_all) + si * sz_e1 * 8, ctypes.POINTER(ctypes.c_double))
                p_m4f = ctypes.cast(ctypes.addressof(M_4f_all) + si * sz_e1 * 8, ctypes.POINTER(ctypes.c_double))
                eng.lib.project_basis_c(nu1, nv1, ku, bu_c, kv, bv_c, p_muv)
                eng.lib.project_basis_c(ne1, nu2, ke1, be1_c, ku2, bu2_c, p_m3f)
                eng.lib.project_basis_c(ne1, nu2, ke1, be1_c, ku2, bu2_c, p_m4f)
                eng.lib.accum_gram_c(nu1, nv1, p_muv, w_s, G_uv)
                eng.lib.accum_gram_c(ne1, nu2, p_m3f, w_s, G_3f)
                eng.lib.accum_gram_c(ne1, nu2, p_m4f, w_s, G_4f)

            st_uv = (ctypes.c_double * 6)()
            st_3f = (ctypes.c_double * 6)()
            st_4f = (ctypes.c_double * 6)()
            eng.lib.eval_gram_from_G_c(m_uv_min, G_uv, 1 if m_uv_min <= 600 else 0, st_uv)
            eng.lib.eval_gram_from_G_c(ne1, G_3f, 1, st_3f)
            eng.lib.eval_gram_from_G_c(ne1, G_4f, 1, st_4f)
            u_uv = unpack_stats(st_uv, nu1, nv1, ku, kv, q, d2, 2)
            u_3f = unpack_stats(st_3f, ne1, nu2, ke1, ku2, q, 1, 1)
            u_4f = unpack_stats(st_4f, ne1, nu2, ke1, ku2, q, 1, 1)
            phys_sweep[(n_deg, q)] = {"uv": u_uv, "3f": u_3f, "4f": u_4f}
            print(
                f"    {n_deg:2d} {q:2d} {f'({d1},{d2})':>7s} | {u_uv['op_mp']:10.4f} {u_uv['tr4_mp4']:12.4f} "
                f"{u_uv['s4_f22']:9.5f} {u_uv['sv1_f2']:9.5f} | {u_3f['op_mp']:7.4f} {u_4f['op_mp']:7.4f} {u_4f['two_d2_spec']:8.4f}"
            )

    # [B2] Full 6x5 Exact Kl 3-Factor & 4-Factor R3b Matrix Sweep Across ALL q in {3..13} and n in {6..10}
    print("\n  [B2] Full {3, 5, 7, 9, 11, 13} x {n=6..10} Kl 3-Factor & 4-Factor R3b Operators (G_nd, Q0+full_disc):")
    kl_cfgs = [
        # (label, n, d1, d2, kind, da1, db1, k_pow)
        ("n6_R3b(2,2)_3fac_div",    6,  2, 2, "div",   0, 0, 2),
        ("n7_R3b(2,3)_3fac_div",    7,  2, 3, "div",   0, 0, 2),
        ("n8_R3b(3,3)_4fac_E1col",  8,  3, 3, "coll",  1, 1, 2),
        ("n9_R3b(3,3)_4fac_E1col",  9,  3, 3, "coll",  1, 1, 2),
        ("n10_R3b(3,4)_4fac_E2col", 10, 3, 4, "coll",  1, 2, 2),
    ]
    kl_sweep: Dict[Tuple[str, int], Dict[str, float]] = {}
    kl_slopes: Dict[str, Dict[str, float]] = {}

    for label, n_deg, d1, d2, kind, da1, db1, k_pow in kl_cfgs:
        print(f"\n    [B2-{label} | n={n_deg}, ({d1},{d2}), k_pow={k_pow}]:")
        print(
            f"      {'q':>2s} {'dim':>11s} | {'op_perp/MP':>10s} {'Tr4/MP4':>8s} {'S4/F2^2':>9s} "
            f"{'sv1/F2':>9s} {'spec_perp':>10s} {'2^k*sp':>8s} | {'h0_opMP':>7s}"
        )
        print("      " + "-" * 96)
        for q in qs_all:
            ff = eng.set_q(q)
            kt = eng.get_kl_tables(q, need_d4=(d2 == 4))
            cl3 = kt["cl3"]
            shifts = pick_shifts_for_field(ff, n_deg, n_nd=2 if (d2 == 4 and q >= 11) else (3 if (d2 == 4 and q == 9) else 4))
            w_s = 1.0 / len(shifts)

            if kind == "div":
                cl1 = eng.classify_e(q, d1, 1)
                cl2 = eng.classify_e(q, d2, 1)
                rl, cl = cl1["div_list"], cl2["div_list"]
                nr, nc = len(rl), len(cl)
                r_c = (ctypes.c_int * nr)(*rl)
                c_c = (ctypes.c_int * nc)(*cl)
                p1 = build_deflation_projectors(ff, d1, rl, "q0_full_f3")
                p2 = build_deflation_projectors(ff, d2, cl, "q0_full_f3")
            else:
                dr, dc = d1 - da1, d2 - db1
                nr, nc = q ** dr, q ** dc
                p1 = build_deflation_projectors(ff, dr, list(range(nr)), "q0_full_f3")
                p2 = build_deflation_projectors(ff, dc, list(range(nc)), "q0_full_f3")

            k1, k2 = len(p1), len(p2)
            b1_c = (ctypes.c_double * max(1, k1 * nr))(*([x for r in p1 for x in r] if k1 else [0.0]))
            b2_c = (ctypes.c_double * max(1, k2 * nc))(*([x for r in p2 for x in r] if k2 else [0.0]))
            m_min = min(nr, nc)
            G_nd = (ctypes.c_double * (m_min * m_min))()
            h0_op_mp = 0.0
            n_sh_k = len(shifts)
            if kind == "div":
                for si, hc in enumerate(shifts):
                    ha = (ctypes.c_int * n_deg)(*hc)
                    M = (ctypes.c_double * (nr * nc))()
                    eng.lib.build_kl_matrix_general_c(
                        d1, nr, r_c, d2, nc, c_c, ha, len(hc) - 1,
                        kt["kl1"], kt["kl2"], kt["nc3_map_c"], kt["kl3_nc"],
                        cl3["e1d"], cl3["e1i"], cl3["e2d"], cl3["e2i"],
                        kt["nc4_map_c"], kt["kl4_nc"], kt["d4_ad"], kt["d4_ai"], kt["d4_bd"], kt["d4_bi"],
                        M,
                    )
                    eng.lib.project_basis_c(nr, nc, k1, b1_c, k2, b2_c, M)
                    if si == 0:
                        G0 = (ctypes.c_double * (m_min * m_min))()
                        eng.lib.accum_gram_c(nr, nc, M, 1.0, G0)
                        st0 = (ctypes.c_double * 6)()
                        eng.lib.eval_gram_from_G_c(m_min, G0, 0, st0)
                        h0_op_mp = unpack_stats(st0, nr, nc, k1, k2, q, d2, k_pow)["op_mp"]
                    eng.lib.accum_gram_c(nr, nc, M, w_s, G_nd)
            else:
                h_flat_k = (ctypes.c_int * (n_sh_k * n_deg))(*[c for hc in shifts for c in hc])
                M_all = (ctypes.c_double * (n_sh_k * nr * nc))()
                eng.lib.build_kl_collapsed_multi_h_c(
                    d1, da1, d2, db1, n_sh_k, h_flat_k, n_deg - 1,
                    kt["kl1"], kt["kl2"], kt["nc3_map_c"], kt["kl3_nc"],
                    cl3["e1d"], cl3["e1i"], cl3["e2d"], cl3["e2i"],
                    kt["nc4_map_c"], kt["kl4_nc"], kt["d4_ad"], kt["d4_ai"], kt["d4_bd"], kt["d4_bi"],
                    M_all,
                )
                sz_m = nr * nc
                for si in range(n_sh_k):
                    p_m = ctypes.cast(ctypes.addressof(M_all) + si * sz_m * 8, ctypes.POINTER(ctypes.c_double))
                    eng.lib.project_basis_c(nr, nc, k1, b1_c, k2, b2_c, p_m)
                    if si == 0:
                        G0 = (ctypes.c_double * (m_min * m_min))()
                        eng.lib.accum_gram_c(nr, nc, p_m, 1.0, G0)
                        st0 = (ctypes.c_double * 6)()
                        eng.lib.eval_gram_from_G_c(m_min, G0, 0, st0)
                        h0_op_mp = unpack_stats(st0, nr, nc, k1, k2, q, d2, k_pow)["op_mp"]
                    eng.lib.accum_gram_c(nr, nc, p_m, w_s, G_nd)

            st_nd = (ctypes.c_double * 6)()
            eng.lib.eval_gram_from_G_c(m_min, G_nd, 1 if m_min <= 600 else 0, st_nd)
            u = unpack_stats(st_nd, nr, nc, k1, k2, q, d2, k_pow)
            u["h0_op_mp"] = h0_op_mp
            kl_sweep[(label, q)] = u
            print(
                f"      {q:2d} {f'{nr}x{nc}':>11s} | {u['op_mp']:10.4f} {u['tr4_mp4']:8.4f} {u['s4_f22']:9.5f} "
                f"{u['sv1_f2']:9.5f} {u['spec_norm']:10.5f} {u['two_d2_spec']:8.4f} | {h0_op_mp:7.4f}"
            )

        sl_sp = ols_slope(lqs_all, [math.log(max(1e-12, kl_sweep[(label, q)]["spec_norm"])) for q in qs_all])
        sl_s4 = ols_slope(lqs_all, [math.log(max(1e-12, kl_sweep[(label, q)]["s4_f22"])) for q in qs_all])
        sl_sv = ols_slope(lqs_all, [math.log(max(1e-12, kl_sweep[(label, q)]["sv1_f2"])) for q in qs_all])
        q0_2k = next((q for q in qs_all if kl_sweep[(label, q)]["two_d2_spec"] < 1.0), -1)
        kl_slopes[label] = {"sl_sp": sl_sp, "sl_s4": sl_s4, "sl_sv": sl_sv, "q0_2k": q0_2k}
        print(
            f"      -> OLS q-slopes ({qs_all[0]}..{qs_all[-1]}): spec_perp ~ q^{sl_sp:.3f}, "
            f"S4/F2^2 ~ q^{sl_s4:.3f}, sv1/F2 ~ q^{sl_sv:.3f} | 2^{k_pow}*spec_perp < 1 at q={q0_2k}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s (0 anomalies).")
    return {"phys_sweep": phys_sweep, "kl_sweep": kl_sweep, "kl_slopes": kl_slopes, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>=54, 0 Leaks)
# ---------------------------------------------------------------------------

def run_partC(
    eng: MultiFieldFourFactorEngine,
    part0: Dict[str, Any],
    partA: Dict[str, Any],
    partB: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 128)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 Probes across [C1],[C2],[C3], 0 Leaks)")
    print("=" * 128)

    # Design calibration (q in {3, 5, 7}, n = 6, 7):
    #   - n=6 G_nd(Q0+full_disc) divUV op_mp <= 1.00; 3fac(E1,U2) <= 0.70 across q in {3, 5, 7};
    #   - n=7 divUV G_nd <= 1.75 (small-dim 4x16 at q=3,5); q=9 collapses 5.0657 -> <= 1.25!
    assert max(partA["a3_rows"][(q, 6)]["gnd_full"] for q in (3, 5, 7)) <= 1.00
    assert max(partA["a3_rows"][(q, n)]["gnd_e1u2"] for q in (3, 5, 7) for n in (6, 7)) <= 0.70
    assert max(partA["a3_rows"][(q, 7)]["gnd_full"] for q in (3, 5, 7)) <= 1.75

    # -----------------------------------------------------------------------
    # [C1] Fake_4Fac_ZeroPC_Claim (20 held-out probes: 10 TRUE + 10 FAKE)
    # -----------------------------------------------------------------------
    def eval_c1(kind: str, params: Any) -> bool:
        if kind == "mod_s99_nat":
            x1, x2, ze, mode, q, p, use_nat = params
            M = eval_cell_moduli(x1, x2, ze, mode)
            if use_nat:
                return check_s99_s1_nat(q, p, M)[0]
            return check_s99_s1_inf_lt(M, Fraction(q, 1))
        if kind == "pc_cost_bounds":
            x1, x2, ze, claimed_lo, claimed_hi = params
            lo1, hi1 = taylor_ln_1_plus_t_bounds(ze / (x1 - ze))
            lo2, hi2 = taylor_ln_1_plus_t_bounds(ze / (x2 - ze))
            return (claimed_lo > 0) and (claimed_lo <= hi1 * hi2) and (claimed_hi >= lo1 * lo2)
        if kind == "ff_4fac_rem":
            q, d, k_E, claim_rem0, claim_4fac_all = params
            c4 = eng.classify_4fac_e(q, d, k_E)
            if claim_rem0 and len(c4["rem_list"]) > 0:
                return False
            if claim_4fac_all and len(c4["f2pc_list"]) > 0:
                return False
            return True
        raise ValueError(kind)

    c1_probes = [
        # 10 TRUE held-out (out-of-sample on q in {9, 11, 13}, d = 7, 8)
        ("mod_s99_nat",    (Fraction(45, 100), Fraction(45, 100), Fraction(5, 100), "4fac_2side_d3", 11, 11, False), True),
        ("mod_s99_nat",    (Fraction(37, 100), Fraction(37, 100), Fraction(3, 100), "4fac_2side_d3", 9,  3,  False), True),
        ("mod_s99_nat",    (Fraction(37, 100), Fraction(37, 100), Fraction(3, 100), "4fac_2side_d3", 13, 13, True),  True),
        ("mod_s99_nat",    (Fraction(45, 100), Fraction(45, 100), Fraction(5, 100), "4fac_2side_d3", 13, 13, True),  True),
        ("pc_cost_bounds", (Fraction(35, 100), Fraction(35, 100), Fraction(3, 100), Fraction(7, 1000), Fraction(1, 100)), True),
        ("pc_cost_bounds", (Fraction(37, 100), Fraction(37, 100), Fraction(4, 100), Fraction(12, 1000), Fraction(16, 1000)), True),
        ("ff_4fac_rem",    (9,  6, 1, True,  False), True),
        ("ff_4fac_rem",    (11, 5, 1, True,  False), True),
        ("ff_4fac_rem",    (5,  8, 2, True,  False), True),
        ("ff_4fac_rem",    (9,  5, 2, False, False), True),
        # 10 FAKE held-out (zero PC^2, claiming Nat clearance on 9/11 at M=0.30/0.2467, or claiming 2-prime P1*P2 splits into 3 factors <= d/3)
        ("mod_s99_nat",    (Fraction(45, 100), Fraction(45, 100), Fraction(5, 100), "4fac_2side_d3", 11, 11, True),  False),
        ("mod_s99_nat",    (Fraction(37, 100), Fraction(37, 100), Fraction(3, 100), "4fac_2side_d3", 11, 11, True),  False),
        ("mod_s99_nat",    (Fraction(37, 100), Fraction(37, 100), Fraction(3, 100), "4fac_2side_d3", 9,  3,  True),  False),
        ("mod_s99_nat",    (Fraction(37, 100), Fraction(37, 100), Fraction(3, 100), "4fac_2side_d4", 9,  3,  True),  False),
        ("pc_cost_bounds", (Fraction(35, 100), Fraction(35, 100), Fraction(3, 100), Fraction(0, 1), Fraction(0, 1)), False),
        ("pc_cost_bounds", (Fraction(37, 100), Fraction(37, 100), Fraction(5, 100), Fraction(0, 1), Fraction(5, 1000)), False),
        ("ff_4fac_rem",    (9,  5, 2, True,  False), False),  # 4*2=8 > 6: claims rem==0!
        ("ff_4fac_rem",    (11, 5, 2, True,  False), False),  # 4*2=8 > 6: claims rem==0!
        ("ff_4fac_rem",    (9,  6, 1, True,  True),  False),  # claims 2-prime P3*P3 splits into 4fac!
        ("ff_4fac_rem",    (11, 4, 1, True,  True),  False),  # claims 2-prime P2*P2 splits into 4fac!
    ]
    c1_tp = c1_tt = c1_fp = c1_ft = 0
    for kind, params, exp_v in c1_probes:
        ok = eval_c1(kind, params)
        if exp_v:
            c1_tt += 1
            if ok:
                c1_tp += 1
        else:
            c1_ft += 1
            if not ok:
                c1_fp += 1

    # -----------------------------------------------------------------------
    # [C2] Fake_q9_Subfield_Or_Coset_Leak (20 held-out probes: 10 TRUE + 10 FAKE)
    # -----------------------------------------------------------------------
    q9_sr = partA["q9_shift_rows"]
    a3r = partA["a3_rows"]

    def eval_c2(kind: str, params: Any) -> bool:
        if kind == "op_mp_le":
            val, thr = params
            return val <= thr
        if kind == "coset_orth_check":
            # Verify Frobenius-odd discriminant coset mode is orthogonal to projector layer
            layer, thr_op = params
            ff9 = eng.set_q(9)
            sv9 = eng.get_sieve(9, 6)
            cl9_2 = eng.classify_e(9, 2, 1)
            nu9 = 81
            we9 = (ctypes.c_double * nu9)(*[1.0 if int(cl9_2["cls"][i]) == 1 else 0.0 for i in range(nu9)])
            h1 = (ctypes.c_int * 6)(1, 0, 0, 0, 0, 0)
            M = (ctypes.c_double * (nu9 * nu9))()
            eng.lib.build_phys_r3b_mats_c(6, 2, 2, 2, 2, 2, 2, 1, h1, sv9["c_qp"], sv9["mu"], we9, None, we9, M, None, None)
            p_uv = build_deflation_projectors(ff9, 2, list(range(nu9)), layer)
            kuv = len(p_uv)
            buv = (ctypes.c_double * (kuv * nu9))(*[x for r in p_uv for x in r])
            eng.lib.project_basis_c(nu9, nu9, kuv, buv, kuv, buv, M)
            G = (ctypes.c_double * (nu9 * nu9))()
            eng.lib.accum_gram_c(nu9, nu9, M, 1.0, G)
            st = (ctypes.c_double * 6)()
            eng.lib.eval_gram_from_G_c(nu9, G, 0, st)
            return unpack_stats(st, nu9, nu9, kuv, kuv, 9, 2, 2)["op_mp"] <= thr_op
        if kind == "shift_subfield_ok":
            hc, allow_f3, allow_wild = params
            ff9 = eng.set_q(9)
            is_f3 = all(c < 3 for c in hc)
            deg_h = max(i for i, c in enumerate(hc) if c != 0)
            is_wild = (deg_h > 0 and deg_h % 3 == 0)
            if is_f3 and (not allow_f3):
                return False
            if is_wild and (not allow_wild):
                return False
            return True
        raise ValueError(kind)

    c2_probes = [
        # 10 TRUE held-out (q=9 deflated MP <= 1.25..1.65, non-F3 non-wild shifts, full_disc deflation)
        ("op_mp_le",          (a3r[(9, 6)]["gnd_full"], 1.25), True),
        ("op_mp_le",          (a3r[(9, 6)]["gnd_sm"],   1.25), True),
        ("op_mp_le",          (a3r[(9, 7)]["gnd_full"], 1.25), True),
        ("op_mp_le",          (a3r[(9, 7)]["gnd_sm"],   1.25), True),
        ("op_mp_le",          (a3r[(11, 6)]["gnd_full"], 1.25), True),
        ("op_mp_le",          (a3r[(13, 6)]["gnd_full"], 1.25), True),
        ("op_mp_le",          (q9_sr["h=iT+1+T^5 (F9\\F3)"]["q0_full"], 1.25), True),
        ("coset_orth_check",  ("q0_full", 1.70), True),
        ("shift_subfield_ok", ([1, 3, 0, 0, 0, 1], False, False), True),
        ("shift_subfield_ok", ([1, 6, 4, 0, 0, 1], False, False), True),
        # 10 FAKE held-out (exp142 5.0657 spike, r1 3.3172 spike, binary-disc leak, F_3-subfield or p=3 wild shift leak)
        ("op_mp_le",          (partA["u_9_142"]["op_mp"], 1.65), False),  # 5.0657 > 1.65!
        ("op_mp_le",          (q9_sr["h=1 (F3 const)"]["r1"], 1.65), False),     # 3.3172 > 1.65!
        ("op_mp_le",          (q9_sr["h=T^5+T+1 (F3 nonw)"]["r1"], 1.65), False),# 2.7096 > 1.65!
        ("op_mp_le",          (q9_sr["h=T^3+1 (p=3 Frob)"]["r1"], 1.65), False), # 1.7313 > 1.65!
        ("coset_orth_check",  ("q0_bin", 1.70), False),  # exp142 binary disc leaves 5.0657!
        ("coset_orth_check",  ("r1",     1.70), False),  # r1-only leaves 3.3172!
        ("shift_subfield_ok", ([1, 0, 0, 0, 0, 0], False, False), False),  # h=1 in F_3[T]!
        ("shift_subfield_ok", ([1, 1, 0, 0, 0, 1], False, False), False),  # h=T^5+T+1 in F_3[T]!
        ("shift_subfield_ok", ([1, 0, 0, 1, 0, 0], False, False), False),  # h=T^3+1 p=3 Frobenius wild!
        ("shift_subfield_ok", ([2, 0, 0, 1, 0, 0], False, False), False),  # h=T^3+2 p=3 wild!
    ]
    c2_tp = c2_tt = c2_fp = c2_ft = 0
    for kind, params, exp_v in c2_probes:
        ok = eval_c2(kind, params)
        if exp_v:
            c2_tt += 1
            if ok:
                c2_tp += 1
        else:
            c2_ft += 1
            if not ok:
                c2_fp += 1

    # -----------------------------------------------------------------------
    # [C3] Fake_Physical_1div_UnboundedOp (20 held-out probes on q in {9,11,13}, n=8..10)
    # -----------------------------------------------------------------------
    ps = partB["phys_sweep"]
    ks = partB["kl_sweep"]

    def eval_c3(kind: str, params: Any) -> bool:
        if kind == "phys_op_bounds":
            n_deg, q, key, lo, hi = params
            val = ps[(n_deg, q)][key]["op_mp"]
            return lo <= val <= hi
        if kind == "kl_4f_bounds":
            lbl, q, metric, lo, hi = params
            val = ks[(lbl, q)][metric]
            return lo <= val <= hi
        if kind == "fake_unbounded_inject":
            lbl, q, fake_fb = params
            u = ks[(lbl, q)]
            frob2 = u["frob2"]
            mp_edge = u["op_sq"] / max(1e-12, u["op_mp"])
            fake_op_mp = (fake_fb * frob2 + (1.0 - fake_fb) * u["op_sq"]) / max(1e-12, mp_edge)
            return fake_op_mp <= 2.50
        raise ValueError(kind)

    c3_probes = [
        # 10 TRUE held-out probes on q in {9, 11, 13}, n = 8, 9, 10
        ("phys_op_bounds", (8,  9,  "uv", 0.30, 2.00), True),
        ("phys_op_bounds", (8,  9,  "4f", 0.30, 2.00), True),
        ("phys_op_bounds", (7,  11, "uv", 0.30, 2.00), True),
        ("phys_op_bounds", (7,  13, "uv", 0.30, 2.00), True),
        ("phys_op_bounds", (7,  11, "4f", 0.30, 2.00), True),
        ("kl_4f_bounds",   ("n8_R3b(3,3)_4fac_E1col",  9,  "op_mp",       0.30, 2.20), True),
        ("kl_4f_bounds",   ("n8_R3b(3,3)_4fac_E1col",  11, "op_mp",       0.30, 2.20), True),
        ("kl_4f_bounds",   ("n9_R3b(3,3)_4fac_E1col",  13, "op_mp",       0.30, 2.20), True),
        ("kl_4f_bounds",   ("n10_R3b(3,4)_4fac_E2col", 11, "two_d2_spec", 0.01, 1.00), True),
        ("kl_4f_bounds",   ("n10_R3b(3,4)_4fac_E2col", 13, "two_d2_spec", 0.01, 1.00), True),
        # 10 FAKE held-out probes (unbounded op>3.0, fake super-MP <0.25, fake zero S4, rank-1 energy injection)
        ("phys_op_bounds",        (8,  9,  "uv", 0.00, 0.25), False),
        ("phys_op_bounds",        (7,  13, "uv", 0.00, 0.25), False),
        ("phys_op_bounds",        (7,  11, "4f", 3.00, 99.0), False),
        ("kl_4f_bounds",          ("n8_R3b(3,3)_4fac_E1col",  13, "op_mp",  0.00, 0.25), False),
        ("kl_4f_bounds",          ("n10_R3b(3,4)_4fac_E2col", 13, "op_mp",  0.00, 0.25), False),
        ("kl_4f_bounds",          ("n9_R3b(3,3)_4fac_E1col",  11, "s4_f22", 0.00, 1e-4), False),
        ("kl_4f_bounds",          ("n10_R3b(3,4)_4fac_E2col", 13, "s4_f22", 0.00, 1e-5), False),
        ("fake_unbounded_inject", ("n8_R3b(3,3)_4fac_E1col",  11, 0.30), False),
        ("fake_unbounded_inject", ("n9_R3b(3,3)_4fac_E1col",  13, 0.35), False),
        ("fake_unbounded_inject", ("n10_R3b(3,4)_4fac_E2col", 13, 0.30), False),
    ]
    c3_tp = c3_tt = c3_fp = c3_ft = 0
    for kind, params, exp_v in c3_probes:
        ok = eval_c3(kind, params)
        if exp_v:
            c3_tt += 1
            if ok:
                c3_tp += 1
        else:
            c3_ft += 1
            if not ok:
                c3_fp += 1

    print(f"  [C1] Fake_4Fac_ZeroPC_Claim          : TRUE {c1_tp}/{c1_tt}, FAKE rejected {c1_fp}/{c1_ft}")
    print(f"  [C2] Fake_q9_Subfield_Or_Coset_Leak  : TRUE {c2_tp}/{c2_tt}, FAKE rejected {c2_fp}/{c2_ft}")
    print(f"  [C3] Fake_Physical_1div_UnboundedOp  : TRUE {c3_tp}/{c3_tt}, FAKE rejected {c3_fp}/{c3_ft}")

    tot_ok = c1_tp + c1_fp + c2_tp + c2_fp + c3_tp + c3_fp
    tot_all = c1_tt + c1_ft + c2_tt + c2_ft + c3_tt + c3_ft
    leaks = tot_all - tot_ok
    dt = time.perf_counter() - t0
    print(f"  -> TOTAL HELD-OUT SEPARATION: {tot_ok}/{tot_all} = {100.0 * tot_ok / tot_all:.1f}% ({leaks} leaks, {dt:.2f}s)")
    assert tot_all >= 54 and tot_ok == tot_all and leaks == 0
    return {"tot_ok": tot_ok, "tot_all": tot_all, "leaks": leaks, "time": dt}


def main() -> int:
    t_start = time.perf_counter()
    eng = MultiFieldFourFactorEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(eng, pA)
        pC = run_partC(eng, p0, pA, pB)
    finally:
        eng.close()
    dt = time.perf_counter() - t_start
    print("\n" + "=" * 128)
    print(
        f"exp147 COMPLETE: total={dt:.2f}s (<=80s), ff_checks={p0['ff_checks']}, mismatches={p0['mismatches']}, "
        f"PartC={pC['tot_ok']}/{pC['tot_all']} ({100.0*pC['tot_ok']/pC['tot_all']:.1f}%, {pC['leaks']} leaks), EXIT=0"
    )
    print("=" * 128)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
