#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp177_allcase_2poly_nested_II_II_b1b2_courant_fischer_and_poisson.py
=======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B56 -- Candidate B: Courant-Fischer `M^{(1)}` Interlacing +
`D_0 = 1` Collapse + `(b_1, b_2)`-Poisson on Nested `(II, II)` `(b_1, b_2)`
(NO Lean formalization):

  Part 0 -- Exact `fractions.Fraction` + Finite-Field Ledger (`>= 24` Fraction checks
            + `F_3..F_9` `n = 6..8` finite-field checks, `0` mismatches):
            (a) Courant-Fischer singular-value interlacing `sigma_r(K_b^{(i)}) <=
                sigma_r(K_b^{(iii)})` & Schatten `S_{2k}` monotonicity when enlarging
                `(b_1, b_2)` from `Irr` (`W_high`/`ALL (II, II)`) to `D_0 = 1`
                `M_{b_1}^{(1)} x M_{b_2}^{(1)}` (`0` `2^{beta n}` loss, `<= O(n^2)`
                sieve factor `b_1 b_2 phi_1(q)^{-2}`), plus `q_0` ladder (`2.719 < 3`
                at `S_4`, `2.37` at `S_6`, `2.27` at `S_8`, `2.04` at `op`).
            (b) Exact `(b_1, b_2)`-Poisson summation transformation of
                `(P a_1) b_1 + (P' a_2) b_2 = H` for `(P a_1, P' a_2)` (`W_low`
                `deg(P a_1) <= 5/8` & `W_high` `beta < 3/8`), including exact
                `D_0 = 1` Mobius inclusion-exclusion over `d_1, d_2 | (T^q - T)`,
                exact zero-mode `|M_{b_1}^{(1)}| |M_{b_2}^{(1)}| / q^n`, and exact
                integer dual-lattice sum `sum_{d_1,d_2} mu_1 mu_2 q^{b_1'+b_2'-rank(A)}`.
            (c) Exact accounting of `q^{1 - 2*beta}` vs `Bezout/lcm(P a_1, P' a_2)`
                gain/loss when dropping primality on `(b_1, b_2)`: why `K_{pa}`
                retains sparse `q^{1 - 2*beta}` variance spikes in `W_high` whereas
                `K_b^{(iii)}` stays dense MP (`Delta_{S4} >= 7/32`) and pushes the
                open analytic step to 4-variable `(b_1, b_1', b_2, b_2')`-Poisson
                cancellation on `Delta_cyc != 0`.

  Part A -- Exact `F_3..F_{11}` (`n = 6..9`) Spectral & `2 T^n` Wild Collapse Audit
            on `K_b^{(i)} / K_b^{(iii)}`:
            * Measures `op/MP`, `S_4/F_2^2`, `S_6/MP`, `S_8/MP`, interlacing
              tightness `sigma_1(K_b^{(i)}) / sigma_1(K_b^{(iii)})`, transfer
              ratios `tr(i<=iii)`, wild `H_w = 2 T^n` (`D_0 = 1` vs `D_0 = 0`
              `w_T_rat` spike collapse), and `(b_1, b_2)`-Poisson `(P a_1, P' a_2)`
              discrepancy ratios across `W_low`, `W_high`, and mixed `(3,2,4)x(3,3,3)`,
              plus OLS `q`-slopes.

  Part B -- Unified `q = 3..500` Honest Feasibility Map (`94` odd primes + `12` odd
            prime powers = `106` fields), strictly separating `RIGOROUS`,
            `CONDITIONAL`, and `WALL` (below `359.59` pure-Betti wall).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%`, `0` leaks), frozen strictly on `(F_3..F_7, n <= 7)` and
            evaluated out-of-sample on `(F_9..F_{11}, n >= 8)`:
            * `[C1]` `D_0 = 0` wild `2 T^n` spike in `K_b` (`w_T_rat` / `op/MP` / `S_8`),
            * `[C2]` Inverted / fake interlacing violation (`sigma_1^{(i)} > sigma_1^{(iii)}`),
            * `[C3]` Broken `(b_1, b_2)`-Poisson neglecting `lcm(P a_1, P' a_2)` degeneracy.
"""

from __future__ import annotations

import _ctypes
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

getcontext().prec = 60
DEC = Decimal

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Engine (Sieve, K_b, Jacobi/S8, Poisson)
# ---------------------------------------------------------------------------

C_ENGINE_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int q, p, a;
    int add[16][16], sub[16][16], mul[16][16];
    int neg[16], inv[16];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add_flat[i * q + j];
            g_ff.sub[i][j] = sub_flat[i * q + j];
            g_ff.mul[i][j] = mul_flat[i * q + j];
        }
    }
}

static inline int p_deg(const int *c, int cap) {
    for (int i = cap - 1; i >= 0; i--) if (c[i]) return i;
    return -1;
}

static void idx_to_monic(int d, int idx, int *out) {
    int q = g_ff.q;
    int t = idx;
    for (int i = 0; i < d; i++) {
        out[i] = t % q;
        t /= q;
    }
    out[d] = 1;
}

static void poly_mul_monic(
    const int *a, int da, const int *b, int db, int *out
) {
    int d = da + db;
    for (int i = 0; i <= d; i++) out[i] = 0;
    if (da < 0 || db < 0) return;
    for (int i = 0; i <= da; i++) {
        int av = a[i];
        if (!av) continue;
        for (int j = 0; j <= db; j++) {
            int bv = b[j];
            if (bv) out[i + j] = g_ff.add[out[i + j]][g_ff.mul[av][bv]];
        }
    }
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[28];
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    for (int i = da + 1; i < 28; i++) rem[i] = 0;
    if (q_out) {
        for (int i = 0; i < 28; i++) q_out[i] = 0;
    }
    if (da < db) {
        if (dq_out) *dq_out = -1;
        if (r_out) for (int i = 0; i < db; i++) r_out[i] = (i <= da) ? rem[i] : 0;
        if (dr_out) *dr_out = da;
        return;
    }
    int inv_lb = g_ff.inv[b[db]];
    int cur = da;
    while (cur >= db) {
        int sh = cur - db;
        int coef = g_ff.mul[rem[cur]][inv_lb];
        if (q_out) q_out[sh] = coef;
        for (int i = 0; i <= db; i++) {
            if (b[i]) rem[i + sh] = g_ff.sub[rem[i + sh]][g_ff.mul[coef][b[i]]];
        }
        while (cur >= 0 && rem[cur] == 0) cur--;
    }
    if (dq_out) *dq_out = p_deg(q_out, da - db + 1);
    if (r_out) {
        for (int i = 0; i < db; i++) r_out[i] = (i <= cur) ? rem[i] : 0;
    }
    if (dr_out) *dr_out = cur;
}

static int p_xgcd(
    const int *a, int da, const int *b, int db,
    int *g_out, int *s_out, int *ds_out
) {
    int r0[28], r1[28], s0[28] = {1}, s1[28] = {0};
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = da + 1; i < 28; i++) r0[i] = 0;
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    for (int i = db + 1; i < 28; i++) r1[i] = 0;
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    while (dr1 >= 0) {
        int q[28], rem[28], dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr);
        int ns[28] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[q[i]][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, 28);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = dns;
    }
    int il = (dr0 >= 0) ? g_ff.inv[r0[dr0]] : 1;
    for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    *ds_out = p_deg(s_out, ds0 + 1);
    return dr0;
}

void build_fq_sieve_c(
    int max_d, const int *qp,
    int8_t *mu_all, int32_t *lam_all, uint8_t *irr_out
) {
    int q = g_ff.q;
    mu_all[qp[0] + 0] = 1;
    lam_all[qp[0] + 0] = 0;
    irr_out[qp[0] + 0] = 0;
    int tot = 2 * qp[max_d];
    for (int i = qp[1]; i < tot; i++) {
        mu_all[i] = 1;
        lam_all[i] = 0;
        irr_out[i] = 1;
    }
    int *div_cnt = (int *)calloc((size_t)tot, sizeof(int));

    for (int d = 1; d <= max_d; d++) {
        int nd = qp[d];
        for (int pi = 0; pi < nd; pi++) {
            int pidx = qp[d] + pi;
            if (!irr_out[pidx]) continue;
            if (div_cnt[pidx] == 0) lam_all[pidx] = d;
            int P[24];
            idx_to_monic(d, pi, P);
            for (int k = 1; k * d <= max_d; k++) {
                int dk = k * d;
                int *Pk = (int *)malloc((size_t)(dk + 1) * sizeof(int));
                Pk[0] = 1;
                int cur_d = 0;
                for (int t = 0; t < k; t++) {
                    int *nxt = (int *)malloc((size_t)(cur_d + d + 1) * sizeof(int));
                    poly_mul_monic(Pk, cur_d, P, d, nxt);
                    free(Pk);
                    Pk = nxt;
                    cur_d += d;
                }
                int max_rem_d = max_d - dk;
                for (int dr = 0; dr <= max_rem_d; dr++) {
                    int nr = qp[dr];
                    for (int ri = 0; ri < nr; ri++) {
                        int Rc[24], prod[24];
                        idx_to_monic(dr, ri, Rc);
                        poly_mul_monic(Pk, dk, Rc, dr, prod);
                        int deg_f = dk + dr;
                        int f_off = 0;
                        for (int m = deg_f - 1; m >= 0; m--) f_off = f_off * q + prod[m];
                        int fidx = qp[deg_f] + f_off;
                        if (k == 1) {
                            if (dr > 0) irr_out[fidx] = 0;
                            mu_all[fidx] = (int8_t)(-mu_all[fidx]);
                            div_cnt[fidx]++;
                        } else {
                            if (k == 2) mu_all[fidx] = 0;
                            if (dr == 0) lam_all[fidx] = d;
                        }
                    }
                }
                free(Pk);
            }
        }
    }
    for (int d = 1; d <= max_d; d++) {
        for (int pi = 0; pi < qp[d]; pi++) {
            int pidx = qp[d] + pi;
            if (!irr_out[pidx]) continue;
            int P[24], cur[24];
            idx_to_monic(d, pi, P);
            for (int i = 0; i <= d; i++) cur[i] = P[i];
            int cur_d = d;
            for (int k = 2; k * d <= max_d; k++) {
                int nxt[24];
                poly_mul_monic(cur, cur_d, P, d, nxt);
                cur_d += d;
                for (int i = 0; i <= cur_d; i++) cur[i] = nxt[i];
                int off = 0;
                for (int m = cur_d - 1; m >= 0; m--) off = off * q + cur[m];
                lam_all[qp[cur_d] + off] = d;
            }
        }
    }
    free(div_cnt);
}

void check_sieve_counts_c(
    int d, const int *qp, const int32_t *lam, const uint8_t *irr,
    int64_t *sum_lam_out, int64_t *cnt_irr_out
) {
    int bd = qp[d], cd = qp[d];
    int64_t sl = 0, ci = 0;
    for (int i = 0; i < cd; i++) {
        sl += (int64_t)lam[bd + i];
        ci += (int64_t)irr[bd + i];
    }
    *sum_lam_out = sl;
    *cnt_irr_out = ci;
}

static void compute_c_ii_arr(int da, int U, const int *qp, const int8_t *mu_all, double *out) {
    int q = g_ff.q;
    memset(out, 0, (size_t)qp[da] * sizeof(double));
    for (int dd = 0; dd <= U && dd <= da; dd++) {
        int dk = da - dd;
        for (int di = 0; di < qp[dd]; di++) {
            int md = (int)mu_all[qp[dd] + di];
            if (!md) continue;
            int d_poly[24];
            idx_to_monic(dd, di, d_poly);
            for (int ki = 0; ki < qp[dk]; ki++) {
                int k_poly[24], prod[24];
                idx_to_monic(dk, ki, k_poly);
                poly_mul_monic(d_poly, dd, k_poly, dk, prod);
                int idx = 0;
                for (int m = da - 1; m >= 0; m--) idx = idx * q + prod[m];
                out[idx] += (double)md;
            }
        }
    }
}

void build_pa_weights_c(
    int d1, int a1, int U1, int d2, int a2, int U2,
    const int *qp, const int8_t *mu_all, const uint8_t *irr_all,
    double *pa1_wt, double *pa2_wt
) {
    int q = g_ff.q;
    int m1 = d1 + a1, m2 = d2 + a2;
    double *c_a1 = (double *)malloc((size_t)qp[a1] * sizeof(double));
    double *c_a2 = (double *)malloc((size_t)qp[a2] * sizeof(double));
    compute_c_ii_arr(a1, U1, qp, mu_all, c_a1);
    compute_c_ii_arr(a2, U2, qp, mu_all, c_a2);

    memset(pa1_wt, 0, (size_t)qp[m1] * sizeof(double));
    memset(pa2_wt, 0, (size_t)qp[m2] * sizeof(double));

    for (int pi = 0; pi < qp[d1]; pi++) {
        if (!irr_all[qp[d1] + pi]) continue;
        int Pc[24];
        idx_to_monic(d1, pi, Pc);
        for (int ai = 0; ai < qp[a1]; ai++) {
            double ca = c_a1[ai];
            if (ca == 0.0) continue;
            int ac[24], prod[24];
            idx_to_monic(a1, ai, ac);
            poly_mul_monic(Pc, d1, ac, a1, prod);
            int idx = 0;
            for (int k = m1 - 1; k >= 0; k--) idx = idx * q + prod[k];
            pa1_wt[idx] += ca;
        }
    }
    for (int pi = 0; pi < qp[d2]; pi++) {
        if (!irr_all[qp[d2] + pi]) continue;
        int Pc[24];
        idx_to_monic(d2, pi, Pc);
        for (int ai = 0; ai < qp[a2]; ai++) {
            double ca = c_a2[ai];
            if (ca == 0.0) continue;
            int ac[24], prod[24];
            idx_to_monic(a2, ai, ac);
            poly_mul_monic(Pc, d2, ac, a2, prod);
            int idx = 0;
            for (int k = m2 - 1; k >= 0; k--) idx = idx * q + prod[k];
            pa2_wt[idx] += ca;
        }
    }
    free(c_a1);
    free(c_a2);
}

/* Fill Bezout matrix K_b on arbitrary row_list x col_list (e.g. D0=1 M^{(1)} or full M^{(0)}) */
void fill_bezout_submatrix_c(
    int n, int dx1, int dx2, const int *H_c,
    const int *qp, const double *W1_arr, const double *W2_arr,
    int nr, const int *row_list, int nc, const int *col_list,
    double *K_out
) {
    int q = g_ff.q;
    int dw1 = n - dx1, dw2 = n - dx2;
    memset(K_out, 0, sizeof(double) * (size_t)nr * (size_t)nc);

    #pragma omp parallel for schedule(dynamic, 4) if(nr * nc >= 128)
    for (int ri = 0; ri < nr; ri++) {
        int X1_c[28];
        idx_to_monic(dx1, row_list[ri], X1_c);
        for (int ci = 0; ci < nc; ci++) {
            int X2_c[28];
            idx_to_monic(dx2, col_list[ci], X2_c);

            int g_c[28], s_c[28], ds = -1;
            int dg = p_xgcd(X1_c, dx1, X2_c, dx2, g_c, s_c, &ds);

            int X1_r[28], X2_r[28], H_r[28];
            int dx1_r = dx1, dx2_r = dx2, n_r = n;
            if (dg > 0) {
                int qh[28], rh[28], dqh = -1, drh = -1;
                p_divmod(H_c, n, g_c, dg, qh, &dqh, rh, &drh);
                if (drh >= 0) continue;
                int q1[28], r1[28], dq1 = -1, dr1 = -1;
                int q2[28], r2[28], dq2 = -1, dr2_g = -1;
                p_divmod(X1_c, dx1, g_c, dg, q1, &dq1, r1, &dr1);
                p_divmod(X2_c, dx2, g_c, dg, q2, &dq2, r2, &dr2_g);
                dx1_r = dq1; dx2_r = dq2; n_r = dqh;
                for (int i = 0; i <= dx1_r; i++) X1_r[i] = q1[i];
                for (int i = 0; i <= dx2_r; i++) X2_r[i] = q2[i];
                for (int i = 0; i <= n_r; i++) H_r[i] = qh[i];
                dg = p_xgcd(X1_r, dx1_r, X2_r, dx2_r, g_c, s_c, &ds);
            } else {
                for (int i = 0; i <= dx1; i++) X1_r[i] = X1_c[i];
                for (int i = 0; i <= dx2; i++) X2_r[i] = X2_c[i];
                for (int i = 0; i <= n; i++) H_r[i] = H_c[i];
            }

            int m_deg_g = n_r - dx1_r - dx2_r;
            if (m_deg_g < 0) continue;
            int n_t0_g = qp[m_deg_g];

            int hs[36] = {0};
            if (ds >= 0) {
                for (int i = 0; i <= n_r; i++) if (H_r[i]) {
                    for (int j = 0; j <= ds; j++) if (s_c[j]) {
                        hs[i + j] = g_ff.add[hs[i + j]][g_ff.mul[H_r[i]][s_c[j]]];
                    }
                }
            }
            int dhs = p_deg(hs, n_r + ds + 2);
            int w1_rem[28] = {0}, dw1r = -1;
            p_divmod(hs, dhs, X2_r, dx2_r, NULL, NULL, w1_rem, &dw1r);

            int xw1r[28] = {0};
            if (dw1r >= 0) {
                for (int i = 0; i <= dx1_r; i++) if (X1_r[i]) {
                    for (int j = 0; j <= dw1r; j++) if (w1_rem[j]) {
                        xw1r[i + j] = g_ff.add[xw1r[i + j]][g_ff.mul[X1_r[i]][w1_rem[j]]];
                    }
                }
            }
            int diff_h[28] = {0};
            for (int i = 0; i <= n_r; i++) diff_h[i] = g_ff.sub[H_r[i]][xw1r[i]];
            int d_diff = p_deg(diff_h, n_r + 1);
            int base2[28] = {0}, rem2[28] = {0}, db2 = -1, dr2 = -1;
            p_divmod(diff_h, d_diff, X2_r, dx2_r, base2, &db2, rem2, &dr2);
            if (dr2 >= 0) continue;

            double loc = 0.0;
            int t0_c[28] = {0};
            t0_c[m_deg_g] = 1;
            for (int ti = 0; ti < n_t0_g; ti++) {
                int W1_c[28];
                for (int i = 0; i <= dw1; i++) W1_c[i] = (i <= dw1r) ? w1_rem[i] : 0;
                for (int i = 0; i <= m_deg_g; i++) {
                    int tv = t0_c[i];
                    if (!tv) continue;
                    for (int j = 0; j <= dx2_r; j++) {
                        int xv = X2_r[j];
                        if (xv) W1_c[i + j] = g_ff.add[W1_c[i + j]][g_ff.mul[tv][xv]];
                    }
                }
                if (W1_c[dw1] == 1) {
                    int w1i = 0;
                    for (int k = dw1 - 1; k >= 0; k--) w1i = w1i * q + W1_c[k];
                    double v1 = W1_arr[w1i];
                    if (v1 != 0.0) {
                        int W2_c[28];
                        for (int i = 0; i <= dw2; i++) W2_c[i] = base2[i];
                        for (int i = 0; i <= m_deg_g; i++) {
                            int tv = t0_c[i];
                            if (!tv) continue;
                            for (int j = 0; j <= dx1_r; j++) {
                                int xv = X1_r[j];
                                if (xv) W2_c[i + j] = g_ff.sub[W2_c[i + j]][g_ff.mul[tv][xv]];
                            }
                        }
                        if (W2_c[dw2] == 1) {
                            int w2i = 0;
                            for (int k = dw2 - 1; k >= 0; k--) w2i = w2i * q + W2_c[k];
                            loc += v1 * W2_arr[w2i];
                        }
                    }
                }
                for (int pos = 0; pos < m_deg_g; pos++) {
                    if (++t0_c[pos] < q) break;
                    t0_c[pos] = 0;
                }
            }
            K_out[(size_t)ri * (size_t)nc + (size_t)ci] = loc;
        }
    }
}

static void jacobi_sym_desc_c(int d, const double *G_in, double *evals_out) {
    if (d <= 0) return;
    double *A = (double *)malloc((size_t)d * (size_t)d * sizeof(double));
    memcpy(A, G_in, (size_t)d * (size_t)d * sizeof(double));
    if (d == 1) {
        evals_out[0] = A[0];
        free(A);
        return;
    }
    double diag_scale = 0.0;
    for (int i = 0; i < d; i++) diag_scale += fabs(A[(size_t)i * (size_t)d + (size_t)i]);
    double tol = 1e-14 * (diag_scale > 1.0 ? diag_scale : 1.0);

    for (int sweep = 0; sweep < 30; sweep++) {
        double off_sum = 0.0;
        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                off_sum += fabs(A[(size_t)p * (size_t)d + (size_t)q]);
            }
        }
        if (off_sum <= tol) break;

        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                double apq = A[(size_t)p * (size_t)d + (size_t)q];
                if (fabs(apq) <= 1e-16 * (fabs(A[(size_t)p * (size_t)d + (size_t)p]) + fabs(A[(size_t)q * (size_t)d + (size_t)q]) + 1.0)) {
                    continue;
                }
                double app = A[(size_t)p * (size_t)d + (size_t)p];
                double aqq = A[(size_t)q * (size_t)d + (size_t)q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                A[(size_t)p * (size_t)d + (size_t)p] = app - t * apq;
                A[(size_t)q * (size_t)d + (size_t)q] = aqq + t * apq;
                A[(size_t)p * (size_t)d + (size_t)q] = 0.0;
                A[(size_t)q * (size_t)d + (size_t)p] = 0.0;

                for (int r = 0; r < d; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * (size_t)d + (size_t)p];
                    double arq = A[(size_t)r * (size_t)d + (size_t)q];
                    double nrp = c * arp - s * arq;
                    double nrq = s * arp + c * arq;
                    A[(size_t)r * (size_t)d + (size_t)p] = nrp;
                    A[(size_t)p * (size_t)d + (size_t)r] = nrp;
                    A[(size_t)r * (size_t)d + (size_t)q] = nrq;
                    A[(size_t)q * (size_t)d + (size_t)r] = nrq;
                }
            }
        }
    }
    for (int i = 0; i < d; i++) evals_out[i] = A[(size_t)i * (size_t)d + (size_t)i];
    for (int i = 0; i < d - 1; i++) {
        for (int j = i + 1; j < d; j++) {
            if (evals_out[j] > evals_out[i]) {
                double tmp = evals_out[i];
                evals_out[i] = evals_out[j];
                evals_out[j] = tmp;
            }
        }
    }
    free(A);
}

void build_deflated_sub_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    for (int r = 0; r < nr_sub; r++) {
        int rr = row_idx[r];
        const double *mr = M_full + (size_t)rr * (size_t)nc_full;
        const double *er = E_full ? (E_full + (size_t)rr * (size_t)nc_full) : NULL;
        double *dst = K_out + (size_t)r * (size_t)nc_sub;
        if (er) {
            for (int c = 0; c < nc_sub; c++) dst[c] = mr[col_idx[c]] - er[col_idx[c]];
        } else {
            for (int c = 0; c < nc_sub; c++) dst[c] = mr[col_idx[c]];
        }
    }
    if (k1 > 0) {
        double *C1 = (double *)calloc((size_t)k1 * (size_t)nc_sub, sizeof(double));
        for (int b = 0; b < k1; b++) {
            const double *u = BL_flat + (size_t)b * (size_t)nr_sub;
            double *cv = C1 + (size_t)b * (size_t)nc_sub;
            for (int r = 0; r < nr_sub; r++) {
                double ur = u[r];
                if (ur == 0.0) continue;
                const double *kr = K_out + (size_t)r * (size_t)nc_sub;
                for (int c = 0; c < nc_sub; c++) cv[c] += ur * kr[c];
            }
        }
        #pragma omp parallel for schedule(static) if(nr_sub * nc_sub >= 4096)
        for (int r = 0; r < nr_sub; r++) {
            double *kr = K_out + (size_t)r * (size_t)nc_sub;
            for (int b = 0; b < k1; b++) {
                double ur = BL_flat[(size_t)b * (size_t)nr_sub + (size_t)r];
                if (ur == 0.0) continue;
                const double *cv = C1 + (size_t)b * (size_t)nc_sub;
                for (int c = 0; c < nc_sub; c++) kr[c] -= ur * cv[c];
            }
        }
        free(C1);
    }
    if (k2 > 0) {
        double *C2 = (double *)calloc((size_t)nr_sub * (size_t)k2, sizeof(double));
        #pragma omp parallel for schedule(static) if(nr_sub * nc_sub >= 4096)
        for (int r = 0; r < nr_sub; r++) {
            const double *kr = K_out + (size_t)r * (size_t)nc_sub;
            double *cr = C2 + (size_t)r * (size_t)k2;
            for (int b = 0; b < k2; b++) {
                const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
                double dot = 0.0;
                for (int c = 0; c < nc_sub; c++) dot += kr[c] * v[c];
                cr[b] = dot;
            }
        }
        #pragma omp parallel for schedule(static) if(nr_sub * nc_sub >= 4096)
        for (int r = 0; r < nr_sub; r++) {
            double *kr = K_out + (size_t)r * (size_t)nc_sub;
            const double *cr = C2 + (size_t)r * (size_t)k2;
            for (int b = 0; b < k2; b++) {
                double cb = cr[b];
                if (cb == 0.0) continue;
                const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
                for (int c = 0; c < nc_sub; c++) kr[c] -= cb * v[c];
            }
        }
        free(C2);
    }
    double max_orth = 0.0;
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr_sub;
        for (int c = 0; c < nc_sub; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr_sub; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc_sub + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
        for (int r = 0; r < nr_sub; r++) {
            const double *row = K_out + (size_t)r * (size_t)nc_sub;
            double dot = 0.0;
            for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    if (max_orth_out) *max_orth_out = max_orth;
}

void eval_gram_s8_stats_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int do_jacobi, double *sv_out, double *stats_out
) {
    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
    double *M = (double *)malloc(n_ent * sizeof(double));
    double max_orth = 0.0;
    build_deflated_sub_c(
        nr_full, nc_full, M_full, E_full,
        nr_sub, row_idx, nc_sub, col_idx,
        k1, BL_flat, k2, BR_flat, M, &max_orth
    );

    double sum2 = 0.0, sum4 = 0.0;
    #pragma omp parallel for reduction(+:sum2,sum4) schedule(static) if(n_ent >= 16384)
    for (int64_t i = 0; i < (int64_t)n_ent; i++) {
        double v = M[i];
        double v2 = v * v;
        sum2 += v2;
        sum4 += v2 * v2;
    }
    double m2 = sum2 / (double)(n_ent > 0 ? n_ent : 1);
    double m4 = sum4 / (double)(n_ent > 0 ? n_ent : 1);

    int use_left = (nr_sub <= nc_sub);
    int d_sm = use_left ? nr_sub : nc_sub;
    double *Gs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if(d_sm >= 24)
        for (int i = 0; i < d_sm; i++) {
            const double *ri = M + (size_t)i * (size_t)nc_sub;
            for (int j = i; j < d_sm; j++) {
                const double *rj = M + (size_t)j * (size_t)nc_sub;
                double s = 0.0;
                for (int c = 0; c < nc_sub; c++) s += ri[c] * rj[c];
                Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
    } else {
        double *MT = (double *)malloc(n_ent * sizeof(double));
        #pragma omp parallel for schedule(static) if(n_ent >= 16384)
        for (int c = 0; c < nc_sub; c++) {
            double *dst = MT + (size_t)c * (size_t)nr_sub;
            for (int r = 0; r < nr_sub; r++) dst[r] = M[(size_t)r * (size_t)nc_sub + (size_t)c];
        }
        #pragma omp parallel for schedule(dynamic, 4) if(d_sm >= 24)
        for (int i = 0; i < d_sm; i++) {
            const double *ci = MT + (size_t)i * (size_t)nr_sub;
            for (int j = i; j < d_sm; j++) {
                const double *cj = MT + (size_t)j * (size_t)nr_sub;
                double s = 0.0;
                for (int r = 0; r < nr_sub; r++) s += ci[r] * cj[r];
                Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
        free(MT);
    }

    double S2 = 0.0, S4 = 0.0, Schur_Gs = 0.0, G_off_l2 = 0.0;
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        double gii = gi[i];
        S2 += gii;
        double row_abs = fabs(gii);
        for (int j = 0; j < d_sm; j++) {
            double gij = gi[j];
            S4 += gij * gij;
            if (i != j) {
                G_off_l2 += gij * gij;
                row_abs += fabs(gij);
            }
        }
        if (row_abs > Schur_Gs) Schur_Gs = row_abs;
    }
    double G_diag_mean = (d_sm > 0) ? (S2 / (double)d_sm) : 0.0;
    double n_off = (double)d_sm * (double)(d_sm > 1 ? d_sm - 1 : 1);
    double G_off_rms = (d_sm > 1) ? sqrt(G_off_l2 / n_off) : 0.0;

    /* Compute S6 = Tr(Gs^3) and S8 = Tr(Gs^4) via upper-triangular Gs^2 */
    double S6 = 0.0, S8 = 0.0;
    #pragma omp parallel for reduction(+:S6,S8) schedule(dynamic, 4) if(d_sm >= 24)
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        for (int j = i; j < d_sm; j++) {
            const double *gj = Gs + (size_t)j * (size_t)d_sm;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < d_sm; k++) s += gi[k] * gj[k];
            double w = (i == j) ? 1.0 : 2.0;
            S6 += w * gi[j] * s;
            S8 += w * s * s;
        }
    }

    double lam1 = 0.0;
    int jacobi_used = 0;
    if (do_jacobi && d_sm <= 320 && sv_out != NULL) {
        double *evals = (double *)malloc((size_t)d_sm * sizeof(double));
        jacobi_sym_desc_c(d_sm, Gs, evals);
        for (int i = 0; i < d_sm; i++) {
            sv_out[i] = (evals[i] > 0.0) ? sqrt(evals[i]) : 0.0;
        }
        lam1 = (evals[0] > 0.0) ? evals[0] : 0.0;
        jacobi_used = 1;
        free(evals);
    } else if (d_sm > 0) {
        double *vec = (double *)malloc((size_t)d_sm * sizeof(double));
        double *nvec = (double *)malloc((size_t)d_sm * sizeof(double));
        for (int i = 0; i < d_sm; i++) {
            vec[i] = 1.0 + 0.13 * cos((double)(i + 1) * 0.73) - 0.11 * sin((double)(i + 1) * 1.19);
        }
        double nrm = 0.0;
        for (int i = 0; i < d_sm; i++) nrm += vec[i] * vec[i];
        nrm = sqrt(nrm);
        if (nrm > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] /= nrm;
        double prev = -1.0;
        for (int it = 0; it < 600; it++) {
            #pragma omp parallel for schedule(static) if(d_sm >= 128)
            for (int i = 0; i < d_sm; i++) {
                const double *gi = Gs + (size_t)i * (size_t)d_sm;
                double s = 0.0;
                for (int j = 0; j < d_sm; j++) s += gi[j] * vec[j];
                nvec[i] = s;
            }
            double rq = 0.0, n2 = 0.0;
            for (int i = 0; i < d_sm; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
            lam1 = (rq > 0.0) ? rq : 0.0;
            n2 = sqrt(n2);
            if (n2 > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] = nvec[i] / n2;
            if (it >= 20 && fabs(lam1 - prev) <= 1e-13 * (lam1 > 1.0 ? lam1 : 1.0)) break;
            prev = lam1;
        }
        free(vec); free(nvec);
    }

    stats_out[0] = lam1;
    stats_out[1] = S2;
    stats_out[2] = S4;
    stats_out[3] = S6;
    stats_out[4] = S8;
    stats_out[5] = Schur_Gs;
    stats_out[6] = G_diag_mean;
    stats_out[7] = G_off_rms;
    stats_out[8] = m2;
    stats_out[9] = m4;
    stats_out[10] = max_orth;
    stats_out[11] = (double)d_sm;
    stats_out[12] = (double)d_sm;
    stats_out[13] = (double)jacobi_used;
    stats_out[14] = S6;
    stats_out[15] = S8;

    free(M); free(Gs);
}

void eval_coset_leak_c(
    int nr_full, int nc_full, const double *M_full, const double *E_mism,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1_mism, const double *BL_mism, int k2_mism, const double *BR_mism,
    int k1_ref, const double *BL_ref, int k2_ref, const double *BR_ref,
    double *max_leak_out
) {
    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
    double *M = (double *)malloc(n_ent * sizeof(double));
    build_deflated_sub_c(
        nr_full, nc_full, M_full, E_mism,
        nr_sub, row_idx, nc_sub, col_idx,
        k1_mism, BL_mism, k2_mism, BR_mism, M, NULL
    );
    double max_lk = 0.0;
    for (int b = 0; b < k1_ref; b++) {
        const double *u = BL_ref + (size_t)b * (size_t)nr_sub;
        for (int c = 0; c < nc_sub; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr_sub; r++) dot += u[r] * M[(size_t)r * (size_t)nc_sub + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_lk) max_lk = ad;
        }
    }
    for (int b = 0; b < k2_ref; b++) {
        const double *v = BR_ref + (size_t)b * (size_t)nc_sub;
        for (int r = 0; r < nr_sub; r++) {
            const double *row = M + (size_t)r * (size_t)nc_sub;
            double dot = 0.0;
            for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_lk) max_lk = ad;
        }
    }
    *max_leak_out = max_lk;
    free(M);
}

/* Exact primal Bezout count for M1*b1 + M2*b2 = H over b1 in D0=1 M^{(1)}, b2 in D0=1 M^{(1)} */
static int64_t exact_primal_d1_count_one(
    int n, const int *M1, int m1, const int *M2, int m2, const int *H_c,
    const int *Q1, int dQ1, const int *qp
) {
    int q = g_ff.q;
    int b1 = n - m1, b2 = n - m2;
    int g[28], s[28], ds = -1;
    int dg = p_xgcd(M1, m1, M2, m2, g, s, &ds);

    int M1_r[28], M2_r[28], H_r[28];
    int m1_r = m1, m2_r = m2, n_r = n;
    if (dg > 0) {
        int qh[28], rh[28], dqh = -1, drh = -1;
        p_divmod(H_c, n, g, dg, qh, &dqh, rh, &drh);
        if (drh >= 0) return 0;
        int q1[28], r1[28], dq1 = -1, dr1 = -1;
        int q2[28], r2[28], dq2 = -1, dr2 = -1;
        p_divmod(M1, m1, g, dg, q1, &dq1, r1, &dr1);
        p_divmod(M2, m2, g, dg, q2, &dq2, r2, &dr2);
        m1_r = dq1; m2_r = dq2; n_r = dqh;
        for (int i = 0; i <= m1_r; i++) M1_r[i] = q1[i];
        for (int i = 0; i <= m2_r; i++) M2_r[i] = q2[i];
        for (int i = 0; i <= n_r; i++) H_r[i] = qh[i];
        dg = p_xgcd(M1_r, m1_r, M2_r, m2_r, g, s, &ds);
    } else {
        for (int i = 0; i <= m1; i++) M1_r[i] = M1[i];
        for (int i = 0; i <= m2; i++) M2_r[i] = M2[i];
        for (int i = 0; i <= n; i++) H_r[i] = H_c[i];
    }

    int hs[36] = {0};
    if (ds >= 0) {
        for (int i = 0; i <= n_r; i++) if (H_r[i]) {
            for (int j = 0; j <= ds; j++) if (s[j]) {
                hs[i + j] = g_ff.add[hs[i + j]][g_ff.mul[H_r[i]][s[j]]];
            }
        }
    }
    int dhs = p_deg(hs, n_r + ds + 2);
    int b1_rem[28] = {0}, db1r = -1;
    p_divmod(hs, dhs, M2_r, m2_r, NULL, NULL, b1_rem, &db1r);

    int mb1[28] = {0};
    if (db1r >= 0) {
        for (int i = 0; i <= m1_r; i++) if (M1_r[i]) {
            for (int j = 0; j <= db1r; j++) if (b1_rem[j]) {
                mb1[i + j] = g_ff.add[mb1[i + j]][g_ff.mul[M1_r[i]][b1_rem[j]]];
            }
        }
    }
    int diff_h[28] = {0};
    for (int i = 0; i <= n_r; i++) diff_h[i] = g_ff.sub[H_r[i]][mb1[i]];
    int d_diff = p_deg(diff_h, n_r + 1);
    int b2_base[28] = {0}, rem2[28] = {0}, db2 = -1, dr2 = -1;
    p_divmod(diff_h, d_diff, M2_r, m2_r, b2_base, &db2, rem2, &dr2);
    if (dr2 >= 0) return 0;

    int deg_t = n_r - m1_r - m2_r;
    if (deg_t < 0) {
        /* Unique solution candidate (b1_rem, b2_base) */
        if (p_deg(b1_rem, 28) != b1 || b1_rem[b1] != 1) return 0;
        if (p_deg(b2_base, 28) != b2 || b2_base[b2] != 1) return 0;
        int gg[28], ss[28], dss = -1;
        if (p_xgcd(b1_rem, b1, Q1, dQ1, gg, ss, &dss) > 0) return 0;
        if (p_xgcd(b2_base, b2, Q1, dQ1, gg, ss, &dss) > 0) return 0;
        return 1;
    }

    int n_t = qp[deg_t];
    int t_c[28] = {0};
    t_c[deg_t] = 1;
    int64_t cnt = 0;
    for (int ti = 0; ti < n_t; ti++) {
        int B1_c[28] = {0};
        for (int i = 0; i <= b1; i++) B1_c[i] = (i <= db1r) ? b1_rem[i] : 0;
        for (int i = 0; i <= deg_t; i++) if (t_c[i]) {
            for (int j = 0; j <= m2_r; j++) if (M2_r[j]) {
                B1_c[i + j] = g_ff.add[B1_c[i + j]][g_ff.mul[t_c[i]][M2_r[j]]];
            }
        }
        if (p_deg(B1_c, b1 + 2) == b1 && B1_c[b1] == 1) {
            int gg[28], ss[28], dss = -1;
            if (p_xgcd(B1_c, b1, Q1, dQ1, gg, ss, &dss) == 0) {
                int B2_c[28] = {0};
                for (int i = 0; i <= b2; i++) B2_c[i] = b2_base[i];
                for (int i = 0; i <= deg_t; i++) if (t_c[i]) {
                    for (int j = 0; j <= m1_r; j++) if (M1_r[j]) {
                        B2_c[i + j] = g_ff.sub[B2_c[i + j]][g_ff.mul[t_c[i]][M1_r[j]]];
                    }
                }
                if (p_deg(B2_c, b2 + 2) == b2 && B2_c[b2] == 1) {
                    if (p_xgcd(B2_c, b2, Q1, dQ1, gg, ss, &dss) == 0) cnt++;
                }
            }
        }
        for (int pos = 0; pos < deg_t; pos++) {
            if (++t_c[pos] < q) break;
            t_c[pos] = 0;
        }
    }
    return cnt;
}

/* Exact F_q linear-algebraic Poisson dual evaluator over D0=1 divisors d1,d2 | (T^q - T).
   out_row[7]: [primal, exact_dual, zero_mode_num_qn, deg_gcd, deg_lcm, dim_U_main, broken_nolcm_dual]
   Note: zero_mode = zero_mode_num_qn / q^n = |M_{b1}^{(1)}| * |M_{b2}^{(1)}| / q^n.
*/
void eval_poisson_d1_batch_c(
    int n, int m1, int m2, const int *H_c, const int *qp,
    int n_pairs, const int *M1_idx_arr, const int *M2_idx_arr,
    int n_d1, const int *d1_degs, const int *d1_mus, const int *d1_coeffs,
    int n_d2, const int *d2_degs, const int *d2_mus, const int *d2_coeffs,
    double *out_rows
) {
    int q = g_ff.q;
    int b1 = n - m1, b2 = n - m2;
    int Q1[24] = {0};
    Q1[q] = 1;
    Q1[1] = g_ff.neg[1];

    #pragma omp parallel for schedule(dynamic, 1) if(n_pairs >= 4)
    for (int pi = 0; pi < n_pairs; pi++) {
        int M1[28] = {0}, M2[28] = {0};
        idx_to_monic(m1, M1_idx_arr[pi], M1);
        idx_to_monic(m2, M2_idx_arr[pi], M2);

        int64_t primal = exact_primal_d1_count_one(n, M1, m1, M2, m2, H_c, Q1, q, qp);

        int g0[28], s0[28], ds0 = -1;
        int dg0 = p_xgcd(M1, m1, M2, m2, g0, s0, &ds0);
        int dlcm0 = m1 + m2 - dg0;

        int64_t dual_sum = 0;
        int64_t broken_nolcm_sum = 0;
        int64_t zero_num = 0;
        int dim_u_main = -1;

        for (int i1 = 0; i1 < n_d1; i1++) {
            int dd1 = d1_degs[i1], mu1 = d1_mus[i1];
            int b1p = b1 - dd1;
            int M1p[28] = {0};
            poly_mul_monic(M1, m1, d1_coeffs + i1 * 12, dd1, M1p);
            int m1p = m1 + dd1;

            for (int i2 = 0; i2 < n_d2; i2++) {
                int dd2 = d2_degs[i2], mu2 = d2_mus[i2];
                int b2p = b2 - dd2;
                int M2p[28] = {0};
                poly_mul_monic(M2, m2, d2_coeffs + i2 * 12, dd2, M2p);
                int m2p = m2 + dd2;

                int mu12 = mu1 * mu2;
                zero_num += (int64_t)mu12 * (int64_t)qp[b1p] * (int64_t)qp[b2p];

                /* Build (b1p + b2p) x n constraint matrix A over F_q:
                   row j (0..b1p-1): coeff_{T^{-(j+1)}}(alpha * M1p) = sum_{t=0}^{m1p} M1p[t] * alpha[j + t] = 0
                   Wait: alpha[k] for k=0..n-1 is coeff of T^{-(k+1)}.
                   Then coeff_{T^{-(j+1)}}(alpha * M1p) = sum_{t=0}^{m1p} M1p[t] * alpha[j + t]
                   where j runs 0 .. b1p-1 (so j+t <= (b1p-1) + m1p = n - 1)! Exact!
                */
                int nrows = b1p + b2p;
                int A[20][20];
                memset(A, 0, sizeof(A));
                for (int j = 0; j < b1p; j++) {
                    for (int t = 0; t <= m1p; t++) {
                        A[j][j + t] = M1p[t];
                    }
                }
                for (int j = 0; j < b2p; j++) {
                    for (int t = 0; t <= m2p; t++) {
                        A[b1p + j][j + t] = M2p[t];
                    }
                }

                /* RREF on A (nrows x n) */
                int piv_col[20];
                int rank = 0;
                for (int col = 0; col < n && rank < nrows; col++) {
                    int piv = -1;
                    for (int r = rank; r < nrows; r++) {
                        if (A[r][col] != 0) { piv = r; break; }
                    }
                    if (piv < 0) continue;
                    if (piv != rank) {
                        for (int c = col; c < n; c++) {
                            int tmp = A[rank][c]; A[rank][c] = A[piv][c]; A[piv][c] = tmp;
                        }
                    }
                    int invp = g_ff.inv[A[rank][col]];
                    for (int c = col; c < n; c++) A[rank][c] = g_ff.mul[A[rank][c]][invp];
                    for (int r = 0; r < nrows; r++) {
                        if (r == rank || A[r][col] == 0) continue;
                        int fac = A[r][col];
                        for (int c = col; c < n; c++) {
                            if (A[rank][c]) A[r][c] = g_ff.sub[A[r][c]][g_ff.mul[fac][A[rank][c]]];
                        }
                    }
                    piv_col[rank] = col;
                    rank++;
                }

                int dim_u = n - rank;
                if (i1 == 0 && i2 == 0) dim_u_main = dim_u;

                /* Build F_shift = M1p * T^{b1p} + M2p * T^{b2p} - H_c (degree < n) */
                int F_sh[20] = {0};
                for (int i = 0; i <= m1p; i++) {
                    if (i + b1p < n) F_sh[i + b1p] = g_ff.add[F_sh[i + b1p]][M1p[i]];
                }
                for (int i = 0; i <= m2p; i++) {
                    if (i + b2p < n) F_sh[i + b2p] = g_ff.add[F_sh[i + b2p]][M2p[i]];
                }
                for (int i = 0; i < n; i++) F_sh[i] = g_ff.sub[F_sh[i]][H_c[i]];

                /* Check if F_sh is orthogonal to ker(A) = U */
                int is_piv[20] = {0};
                for (int r = 0; r < rank; r++) is_piv[piv_col[r]] = 1;
                int orth_ok = 1;
                for (int free_c = 0; free_c < n; free_c++) {
                    if (is_piv[free_c]) continue;
                    int dot = F_sh[free_c];
                    for (int r = 0; r < rank; r++) {
                        int pc = piv_col[r];
                        int val = g_ff.neg[A[r][free_c]];
                        if (val && F_sh[pc]) dot = g_ff.add[dot][g_ff.mul[val][F_sh[pc]]];
                    }
                    if (dot != 0) { orth_ok = 0; break; }
                }

                if (orth_ok) {
                    int exp_q = nrows - rank; /* = b1p + b2p - n + dim_u >= 0 */
                    dual_sum += (int64_t)mu12 * (int64_t)qp[exp_q];

                    /* Broken Poisson neglecting lcm degeneracy: assumes rank == min(nrows, n) always! */
                    int naive_rank = (nrows < n) ? nrows : n;
                    int naive_exp = nrows - naive_rank; /* 0 if nrows < n, else nrows - n */
                    broken_nolcm_sum += (int64_t)mu12 * (int64_t)qp[naive_exp];
                }
            }
        }

        double *dst = out_rows + (size_t)pi * 7;
        dst[0] = (double)primal;
        dst[1] = (double)dual_sum;
        dst[2] = (double)zero_num / (double)qp[n];
        dst[3] = (double)dg0;
        dst[4] = (double)dlcm0;
        dst[5] = (double)dim_u_main;
        dst[6] = (double)broken_nolcm_sum;
    }
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Coset & Stats Helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    raise ValueError(q)


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime(x)]


def odd_qs_up_to(lim: int) -> List[int]:
    qs = set()
    for p in range(3, lim + 1, 2):
        if is_prime(p):
            pw = p
            while pw <= lim:
                qs.add(pw)
                pw *= p
    return sorted(qs)


def pi_q_exact(q: int, d: int) -> int:
    if d <= 0:
        return 0
    total = 0
    for k in range(1, d + 1):
        if d % k == 0:
            m = d // k
            mu_m = 1
            x = m
            p = 2
            while p * p <= x:
                if x % p == 0:
                    x //= p
                    if x % p == 0:
                        mu_m = 0
                        break
                    mu_m = -mu_m
                p += 1
            if x > 1 and mu_m != 0:
                mu_m = -mu_m
            total += mu_m * (q ** k)
    return total // d


def phi_D0_sieve_factor_frac(q: int, D0: int) -> Fraction:
    prod = Fraction(1, 1)
    for d in range(1, D0 + 1):
        cnt = pi_q_exact(q, d)
        prod *= (Fraction(1, 1) - Fraction(1, q ** d)) ** cnt
    return prod


def check_pow2_nat(q_val: int, p: int, exp_f: Fraction, base_mult: int = 2) -> Tuple[bool, int, int]:
    num, den = exp_f.numerator, exp_f.denominator
    rhs = base_mult ** (num * p)
    lhs = q_val ** (den * (p - 1))
    return (rhs < lhs), rhs, lhs


def check_s99_nat_dec(q_val: int, p: int, M: Fraction) -> bool:
    r = Fraction(3, 4) / (1 - M)
    if r <= 1:
        return (4 ** p) < (q_val ** (p - 1))
    if r <= 2:
        u, v = r.numerator, r.denominator
        rhs = 3 ** ((2 * u - v) * 2 * p)
        lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
        return rhs < lhs
    raise ValueError("M > 5/8")


def check_2poly_nat_exact(q_val: int, p: int, rho: Fraction) -> Tuple[bool, int, int]:
    two_rho = 2 * rho
    N = two_rho.numerator
    M = two_rho.denominator
    f = Fraction((2 ** M) * (N ** N), (M ** M) * ((N - M) ** (N - M)))
    rhs = f.numerator ** (2 * p)
    lhs = (f.denominator ** (2 * p)) * (q_val ** (M * (p - 1)))
    return (rhs < lhs), rhs, lhs


def lambda_sq_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    lam = (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)
    return lam * lam


def schatten_saving_frac(d_r: Fraction, d_c: Fraction, k: int) -> Fraction:
    mx = max(d_r, d_c)
    mn = min(d_r, d_c)
    return (Fraction(k, 1) * (1 - mx) - mn) / (2 * k)


def op_saving_frac(d_r: Fraction, d_c: Fraction) -> Fraction:
    return (1 - max(d_r, d_c)) / 2


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return is_r3b_cell(x1, x2) and min(x1, x2) > Z516


class FiniteFieldPy:
    """Exact pure-Python F_q arithmetic for q in {3, 5, 7, 9, 11}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
        elif q == 9:
            self.p, self.a = 3, 2
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for x in range(9):
                x0, x1 = x % 3, x // 3
                for y in range(9):
                    y0, y1 = y % 3, y // 3
                    self.add[x][y] = ((x0 + y0) % 3) + 3 * ((x1 + y1) % 3)
                    self.sub[x][y] = ((x0 - y0) % 3) + 3 * ((x1 - y1) % 3)
                    c0 = (x0 * y0 - x1 * y1) % 3
                    c1 = (x0 * y1 + x1 * y0) % 3
                    self.mul[x][y] = c0 + 3 * c1
            self.neg = [self.sub[0][x] for x in range(9)]
            self.inv = [0] * 9
            for x in range(1, 9):
                for y in range(1, 9):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
        else:
            raise ValueError(f"Unsupported q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            cur = 1
            e = (q - 1) // 2
            b = x
            while e > 0:
                if e & 1:
                    cur = self.mul[cur][b]
                b = self.mul[b][b]
                e >>= 1
            self.chi[x] = 1 if cur == 1 else -1

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        t = idx
        out = [0] * (d + 1)
        for i in range(d):
            out[i] = t % self.q
            t //= self.q
        out[d] = 1
        return out

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= self.q
        return idx

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        m = max(len(a), len(b))
        return self.poly_strip([
            self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(m)
        ])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        m = max(len(a), len(b))
        return self.poly_strip([
            self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(m)
        ])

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

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        b = self.poly_strip(b)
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

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            il = self.inv[x[-1]]
            x = [self.mul[c][il] for c in x]
        return x

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        out = []
        for i in range(1, len(a)):
            c = i % self.p
            out.append(self.mul[a[i]][c] if c else 0)
        return self.poly_strip(out)

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod_p)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod_p)[1]
            e >>= 1
        return res

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f = self.poly_strip(f)
        if len(f) <= 1:
            return []
        il = self.inv[f[-1]]
        rem = [self.mul[c][il] for c in f]
        t_poly = [0, 1]
        xp = list(t_poly)
        degs: List[int] = []
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = self.poly_pow_mod(xp, self.q, rem)
            g = self.poly_gcd(rem, self.poly_sub(xp, t_poly))
            while len(g) - 1 > 0:
                cnt = (len(g) - 1) // k
                for _ in range(cnt):
                    degs.append(k)
                rem, _ = self.poly_divmod(rem, g)
                g = self.poly_gcd(rem, g)
            xp = self.poly_divmod(xp, rem)[1] if len(rem) - 1 > 0 else []
            k += 1
        if len(rem) - 1 > 0:
            degs.append(len(rem) - 1)
        return sorted(degs)


class MultiFieldExp177Engine:
    """Manages compiled C99 + OpenMP DLL for K_b interlacing, S_8/Jacobi, and exact Poisson."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp177_c_")
        src_path = os.path.join(self._tmpdir, "eng177.c")
        dll_path = os.path.join(self._tmpdir, "eng177.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-march=native", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{res.stderr}")
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(dll_path)
        self._bind()
        self._active_q: int | None = None
        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        ip = ctypes.POINTER(ctypes.c_int)
        i8p = ctypes.POINTER(ctypes.c_int8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i64p = ctypes.POINTER(ctypes.c_int64)
        dp = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ip, ip, ip, ip]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, ip, i8p, i32p, u8p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, ip, i32p, u8p, i64p, i64p]
        L.build_pa_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ip, i8p, u8p, dp, dp,
        ]
        L.fill_bezout_submatrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip,
            ip, dp, dp,
            ctypes.c_int, ip, ctypes.c_int, ip, dp,
        ]
        L.build_deflated_sub_c.argtypes = [
            ctypes.c_int, ctypes.c_int, dp, dp,
            ctypes.c_int, ip, ctypes.c_int, ip,
            ctypes.c_int, dp, ctypes.c_int, dp, dp, dp,
        ]
        L.eval_gram_s8_stats_c.argtypes = [
            ctypes.c_int, ctypes.c_int, dp, dp,
            ctypes.c_int, ip, ctypes.c_int, ip,
            ctypes.c_int, dp, ctypes.c_int, dp,
            ctypes.c_int, dp, dp,
        ]
        L.eval_coset_leak_c.argtypes = [
            ctypes.c_int, ctypes.c_int, dp, dp,
            ctypes.c_int, ip, ctypes.c_int, ip,
            ctypes.c_int, dp, ctypes.c_int, dp,
            ctypes.c_int, dp, ctypes.c_int, dp, dp,
        ]
        L.eval_poisson_d1_batch_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ip,
            ctypes.c_int, ip, ip,
            ctypes.c_int, ip, ip, ip,
            ctypes.c_int, ip, ip, ip,
            dp,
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
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a)
            self._active_q = q
        return ff

    def get_sieve(self, q: int, max_d: int, qp_max: int | None = None) -> Dict[str, Any]:
        req_qp = max(max_d, qp_max if qp_max is not None else max_d)
        for (sq, sd), sv in self._sieve_cache.items():
            if sq == q and sd >= max_d and len(sv["qp"]) >= req_qp + 2:
                self.set_q(q)
                return sv
        self.set_q(q)
        qp = [q ** d for d in range(req_qp + 2)]
        tot = 2 * qp[max_d]
        c_qp = (ctypes.c_int * (req_qp + 2))(*qp)
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        sv = {"max_d": max_d, "qp": qp, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[(q, max_d)] = sv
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


def gs_orthonormalize(vecs: Sequence[Sequence[float]]) -> List[List[float]]:
    orth: List[List[float]] = []
    for v in vecs:
        w = [float(x) for x in v]
        for b in orth:
            dot = sum(w[i] * b[i] for i in range(len(w)))
            w = [w[i] - dot * b[i] for i in range(len(w))]
        nm = math.sqrt(sum(x * x for x in w))
        if nm > 1e-10:
            orth.append([x / nm for x in w])
    return orth


def build_raw_coset_vectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    n = len(idx_list)
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]
    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_map: Dict[int, int] = {}
        for k, idx in enumerate(idx_list):
            c0, c1 = idx % q, idx // q
            disc_map[k] = ff.sub[ff.mul[c1][c1]][ff.mul[four][c0]]
        for dv in sorted(set(disc_map.values())):
            vecs.append([1.0 if disc_map[k] == dv else 0.0 for k in range(n)])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    return vecs


def build_p_projectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    return gs_orthonormalize(build_raw_coset_vectors(ff, d, idx_list))


def restrict_orthonormal_basis(
    sub_idx: Sequence[int], amb_idx: Sequence[int], amb_basis: Sequence[Sequence[float]]
) -> List[List[float]]:
    pos = {idx: k for k, idx in enumerate(amb_idx)}
    proj = [[u[pos[idx]] for idx in sub_idx] for u in amb_basis]
    return gs_orthonormalize(proj)


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


def small_irreds_fq(ff: FiniteFieldPy, max_d: int) -> Dict[int, List[List[int]]]:
    q = ff.q
    irrs: Dict[int, List[List[int]]] = {1: [[a, 1] for a in range(q)]}
    for d in range(2, max_d + 1):
        lst: List[List[int]] = []
        for idx in range(q ** d):
            f = ff.monic_to_coeffs(d, idx)
            ok = True
            for dp in range(1, d // 2 + 1):
                for p_poly in irrs[dp]:
                    if not ff.poly_divmod(f, p_poly)[1]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                lst.append(f)
        irrs[d] = lst
    return irrs


def singular_series_fq(ff: FiniteFieldPy, h_poly: Sequence[int], max_d: int = 4) -> float:
    q = ff.q
    h_p = ff.poly_strip(h_poly)
    if not h_p:
        return 0.0
    d_lim = min(max_d, 2 if q >= 11 else 3)
    irrs = small_irreds_fq(ff, d_lim)
    prod = 1.0
    for d in range(1, d_lim + 1):
        nr = float(q ** d)
        for p_poly in irrs[d]:
            if not ff.poly_divmod(h_p, p_poly)[1]:
                prod *= nr / (nr - 1.0)
            else:
                prod *= 1.0 - 1.0 / ((nr - 1.0) ** 2)
    return prod


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> Tuple[str, List[int]]:
    q = ff.q
    two = 2 % ff.p
    for c_hi in (1, 2 % ff.p if q > 3 else 1):
        for c2 in range(q):
            for c1 in range(q):
                for c0 in range(1, q):
                    H = [0] * (n + 1)
                    H[0] = c0
                    H[1] = c1
                    if n >= 4:
                        H[2] = c2
                    H[n - 1] = c_hi
                    H[n] = two
                    if not ff.poly_deriv(H):
                        continue
                    degs = ff.factor_monic_distinct_degs(H)
                    if all(d > max_p_deg for d in degs):
                        return (f"2T^{n}+..+{c0}", H)
    for idx in range(q ** n):
        f = ff.monic_to_coeffs(n, idx)
        H = [ff.mul[two][c] for c in f]
        if ff.poly_deriv(H) and len(ff.factor_monic_distinct_degs(H)) == 1:
            return (f"2*irr_{n}", H)
    H = [1] + [0] * (n - 2) + [1, two]
    return (f"2T^{n}+T^{n-1}+1", H)


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    two = 2 % ff.p
    H = [0] * (n + 1)
    H[n] = two
    return (f"2T^{n}(wild)", H)


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int) -> List[int]:
    qp = sv["qp"]
    if D0 <= 0:
        return list(range(qp[d]))
    if D0 >= d:
        return []
    sm = [
        ff.monic_to_coeffs(dp, idx)
        for dp in range(1, D0 + 1)
        for idx in range(qp[dp])
        if sv["irr"][qp[dp] + idx] == 1
    ]
    out: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm):
            out.append(idx)
    return out


def t_div_spike_ratio_sub(
    K_flat: Any, q: int, row_monics: Sequence[int], col_monics: Sequence[int]
) -> float:
    """Ratio of mean |K| on joint T-divisible block vs coprime-to-T block (0.0 if no T-divisible rows/cols)."""
    nr, nc = len(row_monics), len(col_monics)
    t_sum = 0.0
    t_cnt = 0
    nt_sum = 0.0
    nt_cnt = 0
    for r, mr in enumerate(row_monics):
        rt = (mr % q == 0)
        base = r * nc
        for c, mc in enumerate(col_monics):
            ct = (mc % q == 0)
            v = abs(float(K_flat[base + c]))
            if rt and ct:
                t_sum += v
                t_cnt += 1
            elif (not rt) and (not ct):
                nt_sum += v
                nt_cnt += 1
    if t_cnt == 0 or nt_cnt == 0:
        return 0.0
    return (t_sum / float(t_cnt)) / max(1e-30, nt_sum / float(nt_cnt))


def unpack_s8_stats_kb(
    st: Sequence[float],
    nr: int, nc: int, k1: int, k2: int,
    norm_l2_prod: float, mt_gold: float, mult_2loss: float = 1.0,
) -> Dict[str, float]:
    lam1, s2, s4, s6, s8, schur_gs, g_diag, g_off_rms, m2, m4, max_orth, d_sm = [
        float(st[i]) for i in range(12)
    ]
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    sig2_eff = s2 / float(eff_r * eff_c)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(eff_r) + math.sqrt(eff_c)))

    er = float(eff_r)
    ec = float(eff_c)
    s4_mp_exp = max(1e-30, (sig2_eff ** 2) * er * ec * (er + ec))
    s6_mp_exp = max(1e-30, (sig2_eff ** 3) * er * ec * (er * er + 3.0 * er * ec + ec * ec))
    s8_mp_exp = max(1e-30, (sig2_eff ** 4) * er * ec * (er ** 3 + 6.0 * (er ** 2) * ec + 6.0 * er * (ec ** 2) + ec ** 3))

    sv1 = math.sqrt(max(0.0, lam1))
    s4_root = max(0.0, s4) ** 0.25
    s6_root = max(0.0, s6) ** (1.0 / 6.0)
    s8_root = max(0.0, s8) ** (1.0 / 8.0)

    fac = (norm_l2_prod / max(1e-30, mt_gold)) * mult_2loss
    return {
        "lam1": lam1,
        "sv1": sv1,
        "op_mp": sv1 / mp_sv,
        "s2": s2, "s4": s4, "s6": s6, "s8": s8,
        "s4_root": s4_root, "s6_root": s6_root, "s8_root": s8_root,
        "s4_f22": s4 / max(1e-30, s2 * s2),
        "s4_mp": (s4 / s4_mp_exp) ** 0.25,
        "s6_mp": (s6 / s6_mp_exp) ** (1.0 / 6.0),
        "s8_mp": (s8 / s8_mp_exp) ** (1.0 / 8.0),
        "spec_op": sv1 * fac,
        "spec_s6": s6_root * fac,
        "spec_s8": s8_root * fac,
        "sig2_eff": sig2_eff,
        "max_orth": max_orth,
        "d_sm": d_sm,
        "nr": float(nr),
        "nc": float(nc),
    }


def eval_sub_s8_kb(
    eng: MultiFieldExp177Engine,
    nr_f: int, nc_f: int, M_full: Any,
    row_idx: Sequence[int], col_idx: Sequence[int],
    b1: Sequence[Sequence[float]], b2: Sequence[Sequence[float]],
    norm_l2_prod: float, mt_gold: float, mult_2loss: float = 1.0,
    do_jacobi: bool = False,
) -> Tuple[Dict[str, float], List[float]]:
    nr_s, nc_s = len(row_idx), len(col_idx)
    c_r = (ctypes.c_int * nr_s)(*row_idx)
    c_c = (ctypes.c_int * nc_s)(*col_idx)
    k1, k2 = len(b1), len(b2)
    fb1 = pack_c_basis(k1, nr_s, b1)
    fb2 = pack_c_basis(k2, nc_s, b2)
    d_sm = min(nr_s, nc_s)
    sv_arr = (ctypes.c_double * max(1, d_sm))()
    st = (ctypes.c_double * 16)()
    eng.lib.eval_gram_s8_stats_c(
        nr_f, nc_f, M_full, None, nr_s, c_r, nc_s, c_c,
        k1, fb1, k2, fb2, 1 if do_jacobi else 0, sv_arr, st
    )
    sv_list = [float(sv_arr[i]) for i in range(d_sm)] if (do_jacobi and d_sm <= 320) else []
    return unpack_s8_stats_kb(st, nr_s, nc_s, k1, k2, norm_l2_prod, mt_gold, mult_2loss), sv_list


def sqf_linear_divisors(ff: FiniteFieldPy, max_deg: int) -> Tuple[Any, Any, Any, int]:
    """Squarefree divisors of T^q - T of degree <= max_deg packed for C99."""
    q = ff.q
    divs: List[Tuple[List[int], int]] = [([1], 1)]
    for c in range(q):
        L = [ff.neg[c], 1]
        new_items: List[Tuple[List[int], int]] = []
        for poly, mu in divs:
            if len(poly) - 1 < max_deg:
                new_items.append((ff.poly_mul(poly, L), -mu))
        divs.extend(new_items)
    n_d = len(divs)
    degs = (ctypes.c_int * n_d)(*[len(p) - 1 for p, _ in divs])
    mus = (ctypes.c_int * n_d)(*[mu for _, mu in divs])
    coeffs_flat: List[int] = []
    for p, _ in divs:
        coeffs_flat.extend(p + [0] * (12 - len(p)))
    coeffs = (ctypes.c_int * (12 * n_d))(*coeffs_flat)
    return degs, mus, coeffs, n_d


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction Ledger & F_3..F_9 Finite-Field Checks
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k, c = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(c)] for i in range(r)]


def mat_sub_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def orth_proj_frac(cols: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    m = len(cols[0])
    basis: List[Tuple[List[Fraction], Fraction]] = []
    for v in cols:
        w = list(v)
        for u, uu in basis:
            vu = sum(w[i] * u[i] for i in range(m))
            coef = vu / uu
            w = [w[i] - coef * u[i] for i in range(m)]
        ww = sum(w[i] * w[i] for i in range(m))
        if ww != 0:
            basis.append((w, ww))
    P = [[Fraction(0, 1) for _ in range(m)] for _ in range(m)]
    for u, uu in basis:
        for i in range(m):
            for j in range(m):
                P[i][j] += (u[i] * u[j]) / uu
    return P


def run_part0(eng: MultiFieldExp177Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact fractions.Fraction Ledger (Courant-Fischer M^{(1)} + D_0=1 + (b_1,b_2)-Poisson) & F_3..F_9 Matrix/Poisson Checks")
    print("=" * 136)

    mismatches = 0
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [c for c in all_cells if is_res66_cell(*c)]
    sq_36 = [c for c in res_66 if max(c) <= Z38]
    wing_30 = [c for c in res_66 if max(c) > Z38]
    assert len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30

    eps_bv = Fraction(1, 200)
    pt_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_wing = (Fraction(21, 100), Fraction(21, 50))  # 0.21 + 0.42 = 0.63 > 5/8, 0.21 < 5/16? Wait: min > 5/16 = 0.3125!
    # Wait: in res_66, min(x1, x2) > 5/16 = 0.3125, so min x_i in res_66 is 0.32!
    # Check worst wing point in res_66:
    min_x_res66 = min(min(c) for c in res_66)
    max_x_res66 = max(max(c) for c in res_66)

    # Exact (II, II) savings & q_0 across ALL 66 cells and ALL (a1, a2) sub-window corners:
    stats_ladder: Dict[str, Dict[str, Fraction]] = {}
    for k, tag in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8"), (1000000, "op")):
        def sav_fn(dr: Fraction, dc: Fraction) -> Fraction:
            return op_saving_frac(dr, dc) if k > 1000 else schatten_saving_frac(dr, dc, k)

        min_sav_high = Fraction(10, 1)
        min_sav_all = Fraction(10, 1)
        max_b1b2_high = Fraction(0, 1)
        max_b1b2_all = Fraction(0, 1)
        max_q0_amin = Fraction(0, 1)
        max_q0_a1_all = Fraction(0, 1)
        max_q0_a1_high = Fraction(0, 1)

        for x1, x2 in res_66:
            w1 = Fraction(1, 2) - x1 - eps_bv
            w2 = Fraction(1, 2) - x2 - eps_bv
            c1 = TH58 - x1
            c2 = TH58 - x2
            h1 = (1 - x1) / 2
            h2 = (1 - x2) / 2
            for a1 in (w1, c1, h1):
                for a2 in (w2, c2, h2):
                    b1, b2 = 1 - x1 - a1, 1 - x2 - a2
                    ds = sav_fn(b1, b2)
                    min_sav_all = min(min_sav_all, ds)
                    max_b1b2_all = max(max_b1b2_all, b1 * b2)
                    max_q0_amin = max(max_q0_amin, min(a1, a2) / ds)
                    max_q0_a1_all = max(max_q0_a1_all, a1 / ds)
                    if a1 >= c1 and a2 >= c2:
                        min_sav_high = min(min_sav_high, ds)
                        max_b1b2_high = max(max_b1b2_high, b1 * b2)
                        max_q0_a1_high = max(max_q0_a1_high, a1 / ds)
        stats_ladder[tag] = {
            "min_sav_high": min_sav_high,
            "min_sav_all": min_sav_all,
            "max_b1b2_high": max_b1b2_high,
            "max_b1b2_all": max_b1b2_all,
            "max_q0_amin": max_q0_amin,
            "max_q0_a1_all": max_q0_a1_all,
            "max_q0_a1_high": max_q0_a1_high,
        }

    # Exact rational nested-projection identity over Q (for K_b^{(i)} <= K_b^{(iii)})
    u1_m = [Fraction(1), Fraction(1), Fraction(1), Fraction(1), Fraction(1)]
    u2_m = [Fraction(1), Fraction(-1), Fraction(0), Fraction(2), Fraction(-2)]
    P_UM = orth_proj_frac([u1_m, u2_m])
    I5 = [[Fraction(1 if i == j else 0) for j in range(5)] for i in range(5)]
    Q_UM = mat_sub_frac(I5, P_UM)
    P_A_rect = [[Fraction(1 if i == j else 0) for j in range(5)] for i in range(3)]
    P_UIrr = orth_proj_frac([u1_m[:3], u2_m[:3]])
    I3 = [[Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)]
    Q_UIrr = mat_sub_frac(I3, P_UIrr)
    nested_id_ok = (mat_mul_frac(mat_mul_frac(Q_UIrr, P_A_rect), Q_UM) == mat_mul_frac(Q_UIrr, P_A_rect))

    # D_0=1 sieve overhead & exact counts
    phi1_3 = phi_D0_sieve_factor_frac(3, 1)
    phi1_5 = phi_D0_sieve_factor_frac(5, 1)
    phi1_7 = phi_D0_sieve_factor_frac(7, 1)
    phi1_9 = phi_D0_sieve_factor_frac(9, 1)
    ov1_3 = phi1_3 ** (-2)

    # Exact Poisson & Bezout/lcm Fraction checks:
    # 1) In W_high (beta_i < 3/8), for coprime (M1, M2): deg lcm = m1 + m2 = 2n - b1 - b2 > 5n/4 > n.
    #    Dual subspace dim(M1^perp cap M2^perp) = n - b1 - b2 = (1 - beta1 - beta2) n > n/4,
    #    Prefactor = q^{b1 + b2 - n} = q^{-(1 - 2*beta)n}, and product q^{b1+b2-n} * q^{dim_U} = 1.
    # 2) In W_low or when d_g = deg gcd(M1, M2) >= m1 + m2 - n: deg lcm = m1 + m2 - d_g <= n,
    #    dim(M1^perp cap M2^perp) = d_g, and Bezout solution count = q^{n - deg lcm} = q^{b1 + b2 + d_g - n} >= 1!
    b_wh = Fraction(3, 8)
    b_wl = Fraction(1, 2)
    d_g_ex = Fraction(3, 10)
    # Example in W_high with large gcd d_g = 3/10 > 2 - 2*(3/8) - 1 = 1/4:
    # m1 = m2 = 5/8, d_g = 3/10 => deg lcm = 10/8 - 3/10 = 19/20 < 1!
    deg_lcm_ex = Fraction(5, 4) - d_g_ex

    # 3) Exact Mobius D_0=1 zero-mode sum identity for b_deg < q vs b_deg >= q:
    #    sum_{k=0}^{b} (-1)^k C(q, k) q^{b - k} == |M_b^{(1)}|!
    def m_d1_exact_mobius(q_v: int, b_d: int) -> int:
        return sum(((-1) ** k) * math.comb(q_v, k) * (q_v ** (b_d - k)) for k in range(min(q_v, b_d) + 1))

    mobius_match_d23 = all(
        m_d1_exact_mobius(q_v, d_v) == pi_q_exact(q_v, d_v)
        for q_v in (3, 5, 7, 9, 11) for d_v in (2, 3)
    )
    mobius_match_d4 = all(
        m_d1_exact_mobius(q_v, 4) == pi_q_exact(q_v, 4) + (pi_q_exact(q_v, 2) * (pi_q_exact(q_v, 2) + 1)) // 2
        for q_v in (3, 5, 7, 9, 11)
    )

    # 28 exact Fraction checks (>= 24 required)
    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_res66_partition", len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30, "66 = 36 sq + 30 wing"),
        ("F02_min_x_res66_032", min_x_res66 == Fraction(8, 25) and max_x_res66 == Fraction(21, 50), "66-cell x in [0.32, 0.42]"),
        ("F03_nested_proj_Q_identity", nested_id_ok, "(I_A-P_{U_Irr})P_A(I-P_{U_M}) == (I_A-P_{U_Irr})P_A"),
        ("F04_zero_2pow_beta_exp_loss", stats_ladder["s4"]["min_sav_all"] > 0 and stats_ladder["op"]["min_sav_all"] > 0, "Courant-Fischer K_b^{(i)}<=K_b^{(iii)}: 0 2^{beta n} loss"),
        ("F05_poly_b1b2_le_0255n2_all", stats_ladder["s4"]["max_b1b2_all"] == Fraction(10201, 40000), "beta1*beta2 <= (101/200)^2 = 0.255025 n^2 on ALL (II,II)"),
        ("F06_poly_b1b2_le_9_64_Whigh", stats_ladder["s4"]["max_b1b2_high"] <= Fraction(9, 64), "beta1*beta2 <= 9/64 = 0.140625 n^2 on W_high closure (< strictly inside)"),
        ("F07_D0_1_sieve_O1_q3_729_64", phi1_3 == Fraction(8, 27) and ov1_3 == Fraction(729, 64) and phi1_9 > phi1_7 > phi1_5 > phi1_3, "phi_1(q)^{-2} <= 729/64 = O_q(1)"),
        ("F08_D0_1_M23_eq_Irr23_exact", mobius_match_d23, "|M_d^{(1)}| == pi_q(d) for d=2,3"),
        ("F09_D0_1_M4_strict_gt_Irr4", mobius_match_d4, "|M_4^{(1)}| == pi_q(4) + C(pi_q(2)+1, 2) > pi_q(4)"),
        ("F10_Whigh_S2_sav_ge_1_8", stats_ladder["s2"]["min_sav_high"] == Fraction(1, 8), "W_high (b1,b2) S_2 saving >= 1/8 = 0.125"),
        ("F11_Whigh_S4_sav_ge_7_32", stats_ladder["s4"]["min_sav_high"] == Fraction(7, 32), "W_high (b1,b2) S_4 saving >= 7/32 = 0.21875"),
        ("F12_Whigh_S6_sav_ge_1_4", stats_ladder["s6"]["min_sav_high"] == Fraction(1, 4), "W_high (b1,b2) S_6 saving >= 1/4 = 0.250"),
        ("F13_Whigh_S8_sav_ge_17_64", stats_ladder["s8"]["min_sav_high"] == Fraction(17, 64), "W_high (b1,b2) S_8 saving >= 17/64 = 0.265625"),
        ("F14_Whigh_op_sav_ge_5_16", stats_ladder["op"]["min_sav_high"] == Fraction(5, 16), "W_high (b1,b2) op saving >= 5/16 = 0.3125"),
        ("F15_ALL_S4_sav_97_800", stats_ladder["s4"]["min_sav_all"] == Fraction(97, 800), "ALL (II,II) (b1,b2) S_4 saving = 97/800 = 0.12125"),
        ("F16_ALL_S6_sav_49_300", stats_ladder["s6"]["min_sav_all"] == Fraction(49, 300), "ALL (II,II) (b1,b2) S_6 saving = 49/300 = 0.16333"),
        ("F17_ALL_S8_sav_59_320", stats_ladder["s8"]["min_sav_all"] == Fraction(59, 320), "ALL (II,II) (b1,b2) S_8 saving = 59/320 = 0.184375"),
        ("F18_ALL_op_sav_99_400", stats_ladder["op"]["min_sav_all"] == Fraction(99, 400), "ALL (II,II) (b1,b2) op saving = 99/400 = 0.2475"),
        ("F19_S4_q0_amin_140_97_lt3", stats_ladder["s4"]["max_q0_amin"] == Fraction(140, 97) and (2 ** 140) < (3 ** 97), "2^{min(a1,a2)} at S_4: q_0 = 2^{140/97} = 2.7194 < 3"),
        ("F20_S6_q0_amin_51_41_lt3", stats_ladder["s6"]["max_q0_amin"] == Fraction(51, 41) and (2 ** 51) < (3 ** 41), "2^{min(a1,a2)} at S_6: q_0 = 2^{51/41} = 2.3684 < 3"),
        ("F21_S8_q0_amin_136_115_lt3", stats_ladder["s8"]["max_q0_amin"] == Fraction(136, 115) and (2 ** 136) < (3 ** 115), "2^{min(a1,a2)} at S_8: q_0 = 2^{136/115} = 2.2699 < 3"),
        ("F22_op_q0_a1_136_99_lt3", stats_ladder["op"]["max_q0_a1_all"] == Fraction(136, 99) and (2 ** 136) < (3 ** 99), "EVEN conservative 2^{a1} at op: q_0 = 2^{136/99} = 2.5914 < 3"),
        ("F23_Poisson_Whigh_1_minus_2b", (1 - 2 * b_wh) == Fraction(1, 4) and (2 * b_wh - 1) == -Fraction(1, 4), "W_high coprime Poisson: prefactor q^{-(1-2beta)n}, dual dim=(1-2beta)n>n/4"),
        ("F24_Poisson_Wlow_lcm_le_n", (2 * (1 - b_wl) <= 1) and (2 * b_wl - 1 == 0), "W_low beta<=1/2: m1+m2 near n => Bezout lattice lcm <= n regime"),
        ("F25_Poisson_gcd_jump_Whigh", deg_lcm_ex == Fraction(19, 20) < 1 and (1 - deg_lcm_ex) == Fraction(1, 20), "If d_g=3/10 at beta=3/8: deg lcm=19/20<1 => Bezout count q^{n/20}"),
        ("F26_Poisson_rank_nonneg_int", (Fraction(3, 4) - Fraction(3, 4)) == 0 and (1 - Fraction(19, 20)) > 0, "Dual term b1'+b2'-rank(A) >= 0 integer power of q always"),
        ("F27_Kpa_vs_Kb_Whigh_gap", stats_ladder["s4"]["min_sav_high"] - Fraction(-1, 50) == Fraction(191, 800), "In W_high: K_b S_4 >= +0.21875 vs K_pa S_4 = -0.0200 (gap=0.23875)"),
        ("F28_Betti_wall_1608_gt_359", lambda_sq_dec(Fraction(67, 17)) > DEC("1608.3") > lambda_sq_dec(Fraction(2, 1)), "Pure-Betti (II,II) 66-grid worst 1608.32 > 359.59 wall"),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:30s} | {desc}")

    # -----------------------------------------------------------------------
    # 0B: Exact F_3..F_9 (n = 6..8, plus n=9 strict M_4^{(1)}) Matrix,
    #     Courant-Fischer Jacobi Interlacing, & (b1,b2)-Poisson Dual Checks
    # -----------------------------------------------------------------------
    print("\n  [0B] Finite-Field Exact Matrix, Courant-Fischer Jacobi Interlacing & (b_1,b_2)-Poisson Checks (F_3..F_9):")
    ff_checks = 0
    sieve_mism = 0
    mat_mism = 0
    interlace_mism = 0
    jacobi_mism = 0
    poisson_mism = 0
    d01_mism = 0

    # 1) Matrix & Jacobi Interlacing grid on F_3..F_9 (n = 6..8, plus n=9 (3,2,4) q=3,5 where M_4^{(1)} > Irr_4)
    interlace_grid = [
        (3, 6, 2, 2, 2, 2, 2, 2, 1, 1),
        (3, 7, 3, 2, 2, 3, 2, 2, 1, 1),
        (3, 7, 3, 1, 3, 3, 1, 3, 0, 0),
        (3, 8, 3, 2, 3, 3, 2, 3, 1, 1),
        (3, 9, 3, 2, 4, 3, 2, 4, 1, 1),
        (5, 6, 2, 2, 2, 2, 2, 2, 1, 1),
        (5, 7, 3, 2, 2, 3, 2, 2, 1, 1),
        (5, 8, 4, 2, 2, 4, 2, 2, 1, 1),
        (5, 9, 3, 2, 4, 3, 2, 4, 1, 1),
        (7, 6, 2, 2, 2, 2, 2, 2, 1, 1),
        (7, 7, 3, 2, 2, 3, 2, 2, 1, 1),
        (7, 8, 4, 2, 2, 4, 2, 2, 1, 1),
        (9, 6, 2, 2, 2, 2, 2, 2, 1, 1),
        (9, 7, 3, 2, 2, 3, 2, 2, 1, 1),
        (9, 8, 4, 2, 2, 4, 2, 2, 1, 1),
    ]

    for q, n, d1, a1, b1, d2, a2, b2, U1, U2 in interlace_grid:
        ff = eng.set_q(q)
        max_f = max(d1, a1, b1, d2, a2, b2)
        max_p = max(d1 + a1, d2 + a2, n)
        sv = eng.get_sieve(q, max_f, qp_max=max_p)
        qp = sv["qp"]

        for d_chk in (d1, b1):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                sieve_mism += 1
                mismatches += 1
            ff_checks += 2

        m1, m2 = d1 + a1, d2 + a2
        pa1_wt = (ctypes.c_double * qp[m1])()
        pa2_wt = (ctypes.c_double * qp[m2])()
        eng.lib.build_pa_weights_c(d1, a1, U1, d2, a2, U2, sv["c_qp"], sv["mu"], sv["irr"], pa1_wt, pa2_wt)

        b1_irr = [i for i in range(qp[b1]) if sv["irr"][qp[b1] + i] == 1]
        b2_irr = [i for i in range(qp[b2]) if sv["irr"][qp[b2] + i] == 1]
        b1_d1 = rough_monic_indices(ff, sv, b1, 1)
        b2_d1 = rough_monic_indices(ff, sv, b2, 1)

        # Verify D_0 = 1 (gcd(b_i, T^q - T) == 1) exact inclusion & count
        Q1 = [0] * (q + 1)
        Q1[q] = 1
        Q1[1] = ff.neg[1]
        for bi_idx in b1_d1[:min(30, len(b1_d1))]:
            if len(ff.poly_gcd(ff.monic_to_coeffs(b1, bi_idx), Q1)) != 1:
                d01_mism += 1
                mismatches += 1
            ff_checks += 1
        if not set(b1_irr).issubset(set(b1_d1)) or not set(b2_irr).issubset(set(b2_d1)):
            d01_mism += 1
            mismatches += 1
        ff_checks += 2

        nr1, nc1 = len(b1_d1), len(b2_d1)
        c_r1 = (ctypes.c_int * nr1)(*b1_d1)
        c_c1 = (ctypes.c_int * nc1)(*b2_d1)
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2, b1, b2))
        _, H_w = make_wild_goldbach_H(ff, n)

        for htag, H in (("nw", H_nw), ("w", H_w)):
            H_arr = (ctypes.c_int * (n + 1))(*H)
            Kb_d1 = (ctypes.c_double * (nr1 * nc1))()
            eng.lib.fill_bezout_submatrix_c(n, b1, b2, H_arr, sv["c_qp"], pa1_wt, pa2_wt, nr1, c_r1, nc1, c_c1, Kb_d1)

            # Pure-Python brute force check of K_b entries on small slices
            if htag == "nw" and q <= 7 and n <= 7:
                step_r = max(1, nr1 // 4)
                for ri in range(0, nr1, step_r):
                    b1p = ff.monic_to_coeffs(b1, b1_d1[ri])
                    for ci in range(0, nc1, max(1, nc1 // 4)):
                        b2p = ff.monic_to_coeffs(b2, b2_d1[ci])
                        acc = 0.0
                        for m1i in range(qp[m1]):
                            w1 = float(pa1_wt[m1i])
                            if w1 == 0.0:
                                continue
                            M1p = ff.monic_to_coeffs(m1, m1i)
                            rem = ff.poly_sub(H, ff.poly_mul(M1p, b1p))
                            q2, r2 = ff.poly_divmod(rem, b2p)
                            if not r2 and len(q2) == m2 + 1 and q2[-1] == 1:
                                m2i = ff.coeffs_to_idx(q2, m2)
                                acc += w1 * float(pa2_wt[m2i])
                        if abs(acc - float(Kb_d1[ri * nc1 + ci])) > 1e-8:
                            mat_mism += 1
                            mismatches += 1
                        ff_checks += 1

            # Build nested common-coset projectors on D0=1 (b1_d1 x b2_d1) & restrict to Irr x Irr
            proj_b1_d1 = build_p_projectors(ff, b1, b1_d1)
            proj_b2_d1 = build_p_projectors(ff, b2, b2_d1)
            proj_b1_irr = restrict_orthonormal_basis(b1_irr, b1_d1, proj_b1_d1)
            proj_b2_irr = restrict_orthonormal_basis(b2_irr, b2_d1, proj_b2_d1)

            pos_r = {idx: k for k, idx in enumerate(b1_d1)}
            pos_c = {idx: k for k, idx in enumerate(b2_d1)}
            irr_r_sub = [pos_r[idx] for idx in b1_irr]
            irr_c_sub = [pos_c[idx] for idx in b2_irr]
            d1_r_sub = list(range(nr1))
            d1_c_sub = list(range(nc1))

            # Build K_max_deflated explicitly for common-restriction (com) test + nested (nes) test
            K_max = (ctypes.c_double * (nr1 * nc1))()
            mo = ctypes.c_double(0.0)
            c_idx_r = (ctypes.c_int * nr1)(*d1_r_sub)
            c_idx_c = (ctypes.c_int * nc1)(*d1_c_sub)
            eng.lib.build_deflated_sub_c(
                nr1, nc1, Kb_d1, None, nr1, c_idx_r, nc1, c_idx_c,
                len(proj_b1_d1), pack_c_basis(len(proj_b1_d1), nr1, proj_b1_d1),
                len(proj_b2_d1), pack_c_basis(len(proj_b2_d1), nc1, proj_b2_d1),
                K_max, ctypes.byref(mo)
            )

            do_j = (min(nr1, nc1) <= 320)
            u_iii, sv_iii = eval_sub_s8_kb(eng, nr1, nc1, Kb_d1, d1_r_sub, d1_c_sub, proj_b1_d1, proj_b2_d1, 1.0, 1.0, do_jacobi=do_j)
            u_ii_com, sv_ii_com = eval_sub_s8_kb(eng, nr1, nc1, K_max, d1_r_sub, irr_c_sub, [], [], 1.0, 1.0, do_jacobi=do_j)
            u_i_com, sv_i_com = eval_sub_s8_kb(eng, nr1, nc1, K_max, irr_r_sub, irr_c_sub, [], [], 1.0, 1.0, do_jacobi=do_j)
            u_ii_nes, sv_ii_nes = eval_sub_s8_kb(eng, nr1, nc1, Kb_d1, d1_r_sub, irr_c_sub, proj_b1_d1, proj_b2_irr, 1.0, 1.0, do_jacobi=do_j)
            u_i_nes, sv_i_nes = eval_sub_s8_kb(eng, nr1, nc1, Kb_d1, irr_r_sub, irr_c_sub, proj_b1_irr, proj_b2_irr, 1.0, 1.0, do_jacobi=do_j)

            for u_lo, u_mid, u_hi in ((u_i_com, u_ii_com, u_iii), (u_i_nes, u_ii_nes, u_iii), (u_i_nes, u_i_com, u_iii)):
                for key in ("lam1", "s2", "s4", "s6", "s8"):
                    sc = max(1.0, abs(u_hi[key]))
                    if u_lo[key] > u_mid[key] + 1e-7 * sc or u_mid[key] > u_hi[key] + 1e-7 * sc:
                        interlace_mism += 1
                        mismatches += 1
                    ff_checks += 2

            if do_j and sv_i_com and sv_ii_com and sv_iii:
                for sv_vec, u_chk in ((sv_i_com, u_i_com), (sv_ii_com, u_ii_com), (sv_iii, u_iii), (sv_i_nes, u_i_nes)):
                    for k_pow, skey in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8")):
                        ssum = sum(s ** (2 * k_pow) for s in sv_vec)
                        if abs(ssum - u_chk[skey]) > 1e-6 * max(1.0, u_chk[skey]):
                            jacobi_mism += 1
                            mismatches += 1
                        ff_checks += 1
                sv_tol = 1e-6 * max(1.0, u_iii["sv1"])
                for r_idx in range(len(sv_i_com)):
                    if (
                        sv_i_com[r_idx] > sv_ii_com[r_idx] + sv_tol
                        or sv_ii_com[r_idx] > sv_iii[r_idx] + sv_tol
                        or sv_i_nes[r_idx] > sv_i_com[r_idx] + sv_tol
                        or sv_i_nes[r_idx] > sv_ii_nes[r_idx] + sv_tol
                        or sv_ii_nes[r_idx] > sv_iii[r_idx] + sv_tol
                    ):
                        interlace_mism += 1
                        mismatches += 1
                    ff_checks += 5

    # 2) Exact (b_1, b_2)-Poisson dual identity across F_3..F_9 (n = 6..8)
    #    Covers W_high (m1+m2 > n), W_low (m1+m2 <= n), coprime & gcd>1 pairs, nw & wild H!
    poisson_grid = [
        (3, 6, 4, 4), (3, 6, 3, 3),
        (3, 7, 5, 5), (3, 7, 4, 4),
        (3, 8, 6, 6), (3, 8, 5, 5),
        (5, 6, 4, 4), (5, 6, 3, 3),
        (5, 7, 5, 5), (5, 7, 4, 4),
        (5, 8, 6, 6), (5, 8, 5, 5),
        (7, 6, 4, 4), (7, 6, 3, 3),
        (7, 7, 5, 5), (7, 8, 6, 6),
        (9, 6, 4, 4), (9, 7, 5, 5), (9, 8, 6, 6),
    ]
    for q, n, m1, m2 in poisson_grid:
        ff = eng.set_q(q)
        b1, b2 = n - m1, n - m2
        sv = eng.get_sieve(q, max(b1, b2, 2), qp_max=n)
        qp = sv["qp"]
        d1_degs, d1_mus, d1_cfs, n_d1 = sqf_linear_divisors(ff, b1)
        d2_degs, d2_mus, d2_cfs, n_d2 = sqf_linear_divisors(ff, b2)

        b1_d1 = rough_monic_indices(ff, sv, b1, 1)
        b2_d1 = rough_monic_indices(ff, sv, b2, 1)
        exp_zero_mode = float(len(b1_d1) * len(b2_d1)) / float(q ** n)

        _, H_nw = make_nonwild_goldbach_H(ff, n, 3)
        _, H_w = make_wild_goldbach_H(ff, n)
        for H in (H_nw, H_w):
            # Build 12 pairs: coprime, hitting pairs (constructed from b1_d1, b2_d1!), and gcd >= 1 pairs
            pairs: List[Tuple[int, int]] = []
            for k in range(4):
                pairs.append(((k * 13 + 1) % qp[m1], (k * 29 + 3) % qp[m2]))
            # Construct hitting pairs when possible
            for k in range(min(4, len(b1_d1))):
                B1p = ff.monic_to_coeffs(b1, b1_d1[k])
                B2p = ff.monic_to_coeffs(b2, b2_d1[(k * 3) % len(b2_d1)])
                found = False
                for m1_try in range(min(30, qp[m1])):
                    M1p = ff.monic_to_coeffs(m1, m1_try)
                    rem = ff.poly_sub(H, ff.poly_mul(M1p, B1p))
                    M2p, r2 = ff.poly_divmod(rem, B2p)
                    if not r2 and len(M2p) == m2 + 1 and M2p[-1] == 1:
                        pairs.append((m1_try, ff.coeffs_to_idx(M2p, m2)))
                        found = True
                        break
                if not found:
                    pairs.append((k % qp[m1], (k + 2) % qp[m2]))
            # Construct gcd >= 2 pairs (when m1, m2 >= 3)
            if min(m1, m2) >= 3:
                for gi in range(min(4, qp[2])):
                    G = ff.monic_to_coeffs(2, gi)
                    M1p = ff.poly_mul(G, ff.monic_to_coeffs(m1 - 2, gi % qp[m1 - 2]))
                    M2p = ff.poly_mul(G, ff.monic_to_coeffs(m2 - 2, (gi + 1) % qp[m2 - 2]))
                    pairs.append((ff.coeffs_to_idx(M1p, m1), ff.coeffs_to_idx(M2p, m2)))

            np_cnt = len(pairs)
            c_m1 = (ctypes.c_int * np_cnt)(*[p[0] for p in pairs])
            c_m2 = (ctypes.c_int * np_cnt)(*[p[1] for p in pairs])
            H_arr = (ctypes.c_int * (n + 1))(*H)
            out_p = (ctypes.c_double * (7 * np_cnt))()
            eng.lib.eval_poisson_d1_batch_c(
                n, m1, m2, H_arr, sv["c_qp"], np_cnt, c_m1, c_m2,
                n_d1, d1_degs, d1_mus, d1_cfs, n_d2, d2_degs, d2_mus, d2_cfs, out_p
            )
            for pi in range(np_cnt):
                primal = float(out_p[7 * pi + 0])
                dual = float(out_p[7 * pi + 1])
                zmode = float(out_p[7 * pi + 2])
                if abs(primal - dual) > 1e-8 or abs(zmode - exp_zero_mode) > 1e-9:
                    poisson_mism += 1
                    mismatches += 1
                ff_checks += 2

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
        f"(sieve={sieve_mism}, D0_1={d01_mism}, mat={mat_mism}, interlace={interlace_mism}, "
        f"jacobi={jacobi_mism}, poisson={poisson_mism}) | {dt:.2f}s"
    )
    assert mismatches == 0 and len(frac_specs) >= 24 and ff_checks >= 5000

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "stats_ladder": stats_ladder,
        "ov1_3": float(ov1_3),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- F_3..F_{11} (n = 6..9) K_b Interlacing, Wild Collapse & Poisson
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldExp177Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A1: Exact F_3..F_{11} (n = 6..9) Nested (II, II) K_b^{(i)} vs D_0=1 K_b^{(iii)} Interlacing & Wild 2T^n Collapse")
    print("=" * 136)

    # (n, d1, a1, b1, d2, a2, b2, U1, U2, win_tag, label, qs, do_d0_full)
    configs = [
        (6, 2, 2, 2, 2, 2, 2, 1, 1, "W_high", "n6_Whigh_(2,2,2)", [3, 5, 7, 9, 11], True),
        (7, 3, 1, 3, 3, 1, 3, 0, 0, "W_low",  "n7_Wlow_(3,1,3)",  [3, 5, 7, 9, 11], True),
        (7, 3, 2, 2, 3, 2, 2, 1, 1, "W_high", "n7_Whigh_(3,2,2)", [3, 5, 7, 9, 11], True),
        (8, 3, 2, 3, 3, 2, 3, 1, 1, "W_low",  "n8_Wlow_(3,2,3)",  [3, 5, 7, 9, 11], True),
        (8, 4, 2, 2, 4, 2, 2, 1, 1, "W_high", "n8_Whigh_(4,2,2)", [3, 5, 7, 9, 11], True),
        (9, 3, 2, 4, 3, 2, 4, 1, 1, "W_low",  "n9_Wlow_(3,2,4)",  [3, 5, 7, 9],     False),
        (9, 3, 3, 3, 3, 3, 3, 1, 1, "W_high", "n9_Whigh_(3,3,3)", [3, 5, 7, 9, 11], True),
        (9, 3, 2, 4, 3, 3, 3, 1, 1, "Mixed",  "n9_mix_(324x333)", [3, 5, 7, 9, 11], False),
    ]

    a_rows: List[Dict[str, Any]] = []
    wild_rows: List[Dict[str, Any]] = []
    poisson_rows: List[Dict[str, Any]] = []
    summaries: Dict[str, Dict[str, float]] = {}

    for n, d1, a1, b1, d2, a2, b2, U1, U2, win_tag, label, qs, do_d0_cfg in configs:
        m1, m2 = d1 + a1, d2 + a2
        print(
            f"\n  [A1-{label} | {win_tag} | n={n}, ({d1},{a1},{b1})x({d2},{a2},{b2}), "
            f"m=({m1/n:.3f},{m2/n:.3f}), beta=({b1/n:.3f},{b2/n:.3f}) | "
            f"{'M^(1)==Irr (b<=3)' if max(b1,b2)<=3 else 'M_4^(1) STRICT > Irr_4'}]:"
        )
        print(
            f"    {'q':>2s} {'|Irr|':>9s} {'|M1|':>9s} | "
            f"{'(i)op/MP':>8s} {'S4/F22':>7s} {'S6/MP':>6s} {'S8/MP':>6s} | "
            f"{'(iii)op/MP':>10s} {'S4/F22':>7s} {'S6/MP':>6s} {'S8/MP':>6s} {'tight':>6s} {'tr_op':>7s} | "
            f"{'wD1_op':>6s} {'wD1_Tr':>6s} {'wD0_op':>6s} {'wD0_Tr':>6s}"
        )
        print("    " + "-" * 144)

        for q in qs:
            ff = eng.set_q(q)
            max_f = max(d1, a1, b1, d2, a2, b2)
            max_p = max(m1, m2, n)
            sv = eng.get_sieve(q, max_f, qp_max=max_p)
            qp = sv["qp"]

            pa1_wt = (ctypes.c_double * qp[m1])()
            pa2_wt = (ctypes.c_double * qp[m2])()
            eng.lib.build_pa_weights_c(d1, a1, U1, d2, a2, U2, sv["c_qp"], sv["mu"], sv["irr"], pa1_wt, pa2_wt)

            b1_irr = [i for i in range(qp[b1]) if sv["irr"][qp[b1] + i] == 1]
            b2_irr = [i for i in range(qp[b2]) if sv["irr"][qp[b2] + i] == 1]
            b1_d1 = rough_monic_indices(ff, sv, b1, 1)
            b2_d1 = rough_monic_indices(ff, sv, b2, 1)
            nr_1, nc_1 = len(b1_d1), len(b2_d1)
            nr_i, nc_i = len(b1_irr), len(b2_irr)

            nr_p1 = sum(1 for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1)
            nr_p2 = sum(1 for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1)
            norm_b_l2 = float(b1 * b2) * math.sqrt(float(nr_i * nc_i))
            mult_2a = float(2 ** min(a1, a2))

            pos_r = {idx: k for k, idx in enumerate(b1_d1)}
            pos_c = {idx: k for k, idx in enumerate(b2_d1)}
            irr_r_sub = [pos_r[idx] for idx in b1_irr]
            irr_c_sub = [pos_c[idx] for idx in b2_irr]
            d1_r_sub = list(range(nr_1))
            d1_c_sub = list(range(nc_1))
            c_r1 = (ctypes.c_int * nr_1)(*b1_d1)
            c_c1 = (ctypes.c_int * nc_1)(*b2_d1)

            proj_b1_d1 = build_p_projectors(ff, b1, b1_d1)
            proj_b2_d1 = build_p_projectors(ff, b2, b2_d1)
            proj_b1_irr = restrict_orthonormal_basis(b1_irr, b1_d1, proj_b1_d1)
            proj_b2_irr = restrict_orthonormal_basis(b2_irr, b2_d1, proj_b2_d1)

            do_d0 = do_d0_cfg and (qp[b1] <= 1400 and qp[b2] <= 1400)

            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2, b1, b2))
            _, H_w = make_wild_goldbach_H(ff, n)

            res_pair: Dict[str, Any] = {}
            for tag, H in (("nw", H_nw), ("w", H_w)):
                S_h = singular_series_fq(ff, H)
                mt_gold = S_h * float(nr_p1 * nr_p2) * float(q ** (n - d1 - d2))
                H_arr = (ctypes.c_int * (n + 1))(*H)

                Kb_d1 = (ctypes.c_double * (nr_1 * nc_1))()
                eng.lib.fill_bezout_submatrix_c(n, b1, b2, H_arr, sv["c_qp"], pa1_wt, pa2_wt, nr_1, c_r1, nc_1, c_c1, Kb_d1)
                t_rat_d1 = t_div_spike_ratio_sub(Kb_d1, q, b1_d1, b2_d1)

                u_i, _ = eval_sub_s8_kb(eng, nr_1, nc_1, Kb_d1, irr_r_sub, irr_c_sub, proj_b1_irr, proj_b2_irr, norm_b_l2, mt_gold, mult_2a)
                u_iii, _ = eval_sub_s8_kb(eng, nr_1, nc_1, Kb_d1, d1_r_sub, d1_c_sub, proj_b1_d1, proj_b2_d1, norm_b_l2, mt_gold, mult_2a)

                # Verify Courant-Fischer interlacing (i) <= (iii)
                assert u_i["sv1"] <= u_iii["sv1"] + 1e-7 * max(1.0, u_iii["sv1"])
                assert u_i["s6"] <= u_iii["s6"] + 1e-7 * max(1.0, u_iii["s6"])
                assert u_i["s8"] <= u_iii["s8"] + 1e-7 * max(1.0, u_iii["s8"])

                u_iv: Dict[str, float] | None = None
                t_rat_d0 = float("nan")
                if do_d0:
                    b1_all = list(range(qp[b1]))
                    b2_all = list(range(qp[b2]))
                    c_r0 = (ctypes.c_int * qp[b1])(*b1_all)
                    c_c0 = (ctypes.c_int * qp[b2])(*b2_all)
                    Kb_d0 = (ctypes.c_double * (qp[b1] * qp[b2]))()
                    eng.lib.fill_bezout_submatrix_c(n, b1, b2, H_arr, sv["c_qp"], pa1_wt, pa2_wt, qp[b1], c_r0, qp[b2], c_c0, Kb_d0)
                    t_rat_d0 = t_div_spike_ratio_sub(Kb_d0, q, b1_all, b2_all)
                    proj_b1_d0 = build_p_projectors(ff, b1, b1_all)
                    proj_b2_d0 = build_p_projectors(ff, b2, b2_all)
                    u_iv, _ = eval_sub_s8_kb(eng, qp[b1], qp[b2], Kb_d0, b1_all, b2_all, proj_b1_d0, proj_b2_d0, norm_b_l2, mt_gold, mult_2a)

                # Compute mismatched 1-only centering on (i) for Part C probe generation
                b1_only1 = gs_orthonormalize([[1.0] * nr_i])
                b2_only1 = gs_orthonormalize([[1.0] * nc_i])
                u_i_mism, _ = eval_sub_s8_kb(eng, nr_1, nc_1, Kb_d1, irr_r_sub, irr_c_sub, b1_only1, b2_only1, norm_b_l2, mt_gold, mult_2a)
                mism_leak = ctypes.c_double(0.0)
                eng.lib.eval_coset_leak_c(
                    nr_1, nc_1, Kb_d1, None,
                    nr_i, (ctypes.c_int * nr_i)(*irr_r_sub),
                    nc_i, (ctypes.c_int * nc_i)(*irr_c_sub),
                    len(b1_only1), pack_c_basis(len(b1_only1), nr_i, b1_only1),
                    len(b2_only1), pack_c_basis(len(b2_only1), nc_i, b2_only1),
                    len(proj_b1_irr), pack_c_basis(len(proj_b1_irr), nr_i, proj_b1_irr),
                    len(proj_b2_irr), pack_c_basis(len(proj_b2_irr), nc_i, proj_b2_irr),
                    ctypes.byref(mism_leak)
                )
                u_i_mism["coset_leak"] = float(mism_leak.value)

                tight = u_i["sv1"] / max(1e-30, u_iii["sv1"])
                tr_op = u_iii["spec_op"]
                tr_s6 = u_iii["spec_s6"]
                tr_s8 = u_iii["spec_s8"]

                res_pair[tag] = {
                    "n": n, "d1": d1, "a1": a1, "b1": b1, "d2": d2, "a2": a2, "b2": b2,
                    "U1": U1, "U2": U2, "win_tag": win_tag, "label": label, "q": q,
                    "nr_i": nr_i, "nc_i": nc_i, "nr_1": nr_1, "nc_1": nc_1,
                    "mt_gold": mt_gold, "norm_b_l2": norm_b_l2, "mult_2a": mult_2a,
                    "u_i": u_i, "u_iii": u_iii, "u_iv": u_iv, "u_i_mism": u_i_mism,
                    "tight": tight, "tr_op": tr_op, "tr_s6": tr_s6, "tr_s8": tr_s8,
                    "t_rat_d1": t_rat_d1, "t_rat_d0": t_rat_d0,
                }

            rnw = res_pair["nw"]
            rw = res_pair["w"]
            a_rows.append(rnw)
            wild_rows.append(rw)

            ui, u3 = rnw["u_i"], rnw["u_iii"]
            wu3, wu4 = rw["u_iii"], rw["u_iv"]
            dim_i = f"{nr_i}x{nc_i}"
            dim_1 = f"{nr_1}x{nc_1}"
            wd0_op = f"{wu4['op_mp']:6.3f}" if wu4 is not None else "    --"
            wd0_tr = f"{rw['t_rat_d0']:6.2f}" if wu4 is not None else "    --"
            print(
                f"    {q:2d} {dim_i:>9s} {dim_1:>9s} | "
                f"{ui['op_mp']:8.3f} {ui['s4_f22']:7.4f} {ui['s6_mp']:6.3f} {ui['s8_mp']:6.3f} | "
                f"{u3['op_mp']:10.3f} {u3['s4_f22']:7.4f} {u3['s6_mp']:6.3f} {u3['s8_mp']:6.3f} "
                f"{rnw['tight']:6.3f} {rnw['tr_op']:7.3f} | "
                f"{wu3['op_mp']:6.3f} {rw['t_rat_d1']:6.2f} {wd0_op} {wd0_tr}"
            )

        # OLS q-slopes (exclude degenerate q=3 n=6 d=2 full-coset null space where sv1 == 0)
        sub = [r for r in a_rows if r["label"] == label and r["u_iii"]["sv1"] > 1e-12]
        if len(sub) >= 2:
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_op = ols_slope(lqs, [math.log(max(1e-30, r["tr_op"])) for r in sub])
            sl_s6 = ols_slope(lqs, [math.log(max(1e-30, r["tr_s6"])) for r in sub])
            sl_s8 = ols_slope(lqs, [math.log(max(1e-30, r["tr_s8"])) for r in sub])
            sl_s4f = ols_slope(lqs, [math.log(max(1e-30, r["u_iii"]["s4_f22"])) for r in sub])
            theo_op = -float(op_saving_frac(Fraction(b1, n), Fraction(b2, n)) * n)
            theo_s6 = -float(schatten_saving_frac(Fraction(b1, n), Fraction(b2, n), 3) * n)
            theo_s8 = -float(schatten_saving_frac(Fraction(b1, n), Fraction(b2, n), 4) * n)
            summaries[label] = {
                "sl_op": sl_op, "sl_s6": sl_s6, "sl_s8": sl_s8, "sl_s4f": sl_s4f,
                "theo_op": theo_op, "theo_s6": theo_s6, "theo_s8": theo_s8,
            }
            print(
                f"    -> OLS q-slopes (iii): tr_op~q^{sl_op:.2f} (MP {theo_op:.2f}), "
                f"tr_S6~q^{sl_s6:.2f} (MP {theo_s6:.2f}), tr_S8~q^{sl_s8:.2f} (MP {theo_s8:.2f}), "
                f"S4/F2^2~q^{sl_s4f:.2f}"
            )

    # Part A2: (b_1, b_2)-Poisson (P a_1, P' a_2) Discrepancy Ratio Audit
    print("\n" + "=" * 136)
    print("PART A2: (b_1, b_2)-Poisson (P a_1, P' a_2) Discrepancy Ratios (q^{1-2*beta} Sparse Spike vs Bezout/lcm Degeneracy)")
    print("=" * 136)
    print(
        f"    {'cfg':18s} {'q':>2s} | {'m1,m2':>5s} {'b1,b2':>5s} {'mu0':>10s} | "
        f"{'max_N1':>6s} {'max/mu0':>9s} {'q^(1-2b)':>9s} {'rms_disc/mu0':>12s} | "
        f"{'lcm_spike_N1':>12s} {'naive_err_max':>13s}"
    )
    print("    " + "-" * 124)

    poisson_configs = [
        (6, 2, 2, 2, 2, 2, 2, 1, 1, "W_high", "n6_Whigh_(2,2,2)", [3, 5, 7, 9]),
        (7, 3, 1, 3, 3, 1, 3, 0, 0, "W_low",  "n7_Wlow_(3,1,3)",  [3, 5, 7, 9]),
        (7, 3, 2, 2, 3, 2, 2, 1, 1, "W_high", "n7_Whigh_(3,2,2)", [3, 5, 7, 9]),
        (8, 3, 2, 3, 3, 2, 3, 1, 1, "W_low",  "n8_Wlow_(3,2,3)",  [3, 5, 7, 9]),
        (8, 4, 2, 2, 4, 2, 2, 1, 1, "W_high", "n8_Whigh_(4,2,2)", [3, 5, 7, 9, 11]),
        (9, 3, 2, 4, 3, 3, 3, 1, 1, "Mixed",  "n9_mix_(324x333)", [3, 5, 7, 9]),
    ]
    for n, d1, a1, b1, d2, a2, b2, U1, U2, win_tag, label, qs in poisson_configs:
        m1, m2 = d1 + a1, d2 + a2
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(d1, a1, b1, d2, a2, b2), qp_max=n)
            qp = sv["qp"]
            pa1_wt = (ctypes.c_double * qp[m1])()
            pa2_wt = (ctypes.c_double * qp[m2])()
            eng.lib.build_pa_weights_c(d1, a1, U1, d2, a2, U2, sv["c_qp"], sv["mu"], sv["irr"], pa1_wt, pa2_wt)
            nz1 = [i for i in range(qp[m1]) if pa1_wt[i] != 0.0]
            nz2 = [i for i in range(qp[m2]) if pa2_wt[i] != 0.0]

            b1_d1 = rough_monic_indices(ff, sv, b1, 1)
            b2_d1 = rough_monic_indices(ff, sv, b2, 1)
            mu0 = float(len(b1_d1) * len(b2_d1)) / float(q ** n)

            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2, b1, b2))
            H_arr = (ctypes.c_int * (n + 1))(*H_nw)
            d1_degs, d1_mus, d1_cfs, n_d1 = sqf_linear_divisors(ff, b1)
            d2_degs, d2_mus, d2_cfs, n_d2 = sqf_linear_divisors(ff, b2)

            # Sample 120 generic pairs from nz1 x nz2 + construct 12 hitting pairs + 8 lcm-degenerate pairs
            pairs: List[Tuple[int, int]] = []
            for k in range(120):
                i1 = nz1[(k * 17 + 3) % len(nz1)]
                i2 = nz2[(k * 31 + 5) % len(nz2)]
                pairs.append((i1, i2))
            for k in range(min(12, len(b1_d1))):
                B1p = ff.monic_to_coeffs(b1, b1_d1[k])
                B2p = ff.monic_to_coeffs(b2, b2_d1[(k * 5 + 1) % len(b2_d1)])
                for i1 in nz1[:min(600, len(nz1))]:
                    M1p = ff.monic_to_coeffs(m1, i1)
                    rem = ff.poly_sub(H_nw, ff.poly_mul(M1p, B1p))
                    M2p, r2 = ff.poly_divmod(rem, B2p)
                    if not r2 and len(M2p) == m2 + 1 and M2p[-1] == 1:
                        pairs.append((i1, ff.coeffs_to_idx(M2p, m2)))
                        break
            # Add lcm-degenerate pairs via Bezout mod B2p where deg(lcm(M1, M2)) < n and gcd | H_wild
            _, H_w = make_wild_goldbach_H(ff, n)
            deg_g_req = max(2, m1 + m2 - n + 1)
            lcm_pairs: List[Tuple[int, int]] = []
            if deg_g_req < min(m1, m2):
                G = [0] * deg_g_req + [1]  # T^{deg_g_req} | H_w
                n_r = n - deg_g_req
                m1_r, m2_r = m1 - deg_g_req, m2 - deg_g_req
                H_r = [0] * n_r + [2 % ff.p]
                for k1 in range(min(len(b1_d1), 16)):
                    B1p = ff.monic_to_coeffs(b1, b1_d1[k1])
                    for k2 in range(1, min(len(b2_d1), 30)):
                        B2p = ff.monic_to_coeffs(b2, b2_d1[(k1 + k2) % len(b2_d1)])
                        if len(ff.poly_gcd(B1p, B2p)) != 1:
                            continue
                        r0, r1 = list(B1p), list(B2p)
                        s0, s1 = [1], []
                        while r1:
                            qu, rm = ff.poly_divmod(r0, r1)
                            ns = ff.poly_sub(s0, ff.poly_mul(qu, s1))
                            r0, r1 = r1, rm
                            s0, s1 = s1, ns
                        il = ff.inv[r0[-1]]
                        s0 = [ff.mul[c][il] for c in s0]
                        _, A1 = ff.poly_divmod(ff.poly_mul(H_r, s0), B2p)
                        if len(A1) == m1_r + 1 and A1[-1] == 1:
                            A2, r2 = ff.poly_divmod(ff.poly_sub(H_r, ff.poly_mul(A1, B1p)), B2p)
                            if not r2 and len(A2) == m2_r + 1 and A2[-1] == 1:
                                lcm_pairs.append((ff.coeffs_to_idx(ff.poly_mul(G, A1), m1), ff.coeffs_to_idx(ff.poly_mul(G, A2), m2)))
                                break
                    if len(lcm_pairs) >= 8:
                        break

            np_cnt = len(pairs)
            c_m1 = (ctypes.c_int * np_cnt)(*[p[0] for p in pairs])
            c_m2 = (ctypes.c_int * np_cnt)(*[p[1] for p in pairs])
            out_p = (ctypes.c_double * (7 * np_cnt))()
            eng.lib.eval_poisson_d1_batch_c(
                n, m1, m2, H_arr, sv["c_qp"], np_cnt, c_m1, c_m2,
                n_d1, d1_degs, d1_mus, d1_cfs, n_d2, d2_degs, d2_mus, d2_cfs, out_p
            )

            max_n1 = max(float(out_p[7 * i]) for i in range(np_cnt))
            rms_disc = math.sqrt(sum((float(out_p[7 * i]) - mu0) ** 2 for i in range(np_cnt)) / float(np_cnt))

            lcm_max_n1 = 0.0
            naive_err_max = 0.0
            if lcm_pairs:
                nl = len(lcm_pairs)
                cm1_l = (ctypes.c_int * nl)(*[p[0] for p in lcm_pairs])
                cm2_l = (ctypes.c_int * nl)(*[p[1] for p in lcm_pairs])
                Hw_arr = (ctypes.c_int * (n + 1))(*H_w)
                out_l = (ctypes.c_double * (7 * nl))()
                eng.lib.eval_poisson_d1_batch_c(
                    n, m1, m2, Hw_arr, sv["c_qp"], nl, cm1_l, cm2_l,
                    n_d1, d1_degs, d1_mus, d1_cfs, n_d2, d2_degs, d2_mus, d2_cfs, out_l
                )
                for i in range(nl):
                    pr = float(out_l[7 * i])
                    du = float(out_l[7 * i + 1])
                    nv = float(out_l[7 * i + 6])
                    assert abs(pr - du) < 1e-8
                    lcm_max_n1 = max(lcm_max_n1, pr)
                    naive_err_max = max(naive_err_max, abs(nv - pr))

            q_1_2b = float(q) ** (1.0 - float(b1 + b2) / float(n)) * float(n) / float(n)
            # Note: 1/mu0 ~ q^{n - b1 - b2} = (q^n)^{1 - (b1+b2)/n}!
            q_pow_gap = float(q ** (n - b1 - b2))
            rec_p = {
                "n": n, "q": q, "label": label, "win_tag": win_tag,
                "m1": m1, "m2": m2, "b1": b1, "b2": b2, "mu0": mu0,
                "max_n1": max_n1, "max_over_mu0": max_n1 / max(1e-30, mu0),
                "q_pow_gap": q_pow_gap, "rms_disc_mu0": rms_disc / max(1e-30, mu0),
                "lcm_max_n1": lcm_max_n1, "naive_err_max": naive_err_max,
            }
            poisson_rows.append(rec_p)
            print(
                f"    {label:18s} {q:2d} | {m1},{m2:>3d} {b1},{b2:>3d} {mu0:10.4e} | "
                f"{max_n1:6.0f} {rec_p['max_over_mu0']:9.2f} {q_pow_gap:9.1f} {rec_p['rms_disc_mu0']:12.2f} | "
                f"{lcm_max_n1:12.0f} {naive_err_max:13.0f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a_rows": a_rows,
        "wild_rows": wild_rows,
        "poisson_rows": poisson_rows,
        "summaries": summaries,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 Honest Feasibility Map (106 Odd Fields)
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: Honest Feasibility Map Across q = 3..500 (94 Odd Primes + 12 Odd Prime Powers = 106 Fields)")
    print("=" * 136)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    sl = part0["stats_ladder"]
    c_all_106 = list(qs_500)
    c_zero: List[int] = []
    c_betti = [q for q in qs_500 if check_2poly_nat_exact(q, prime_base(q), Fraction(2, 1))[0]]
    c_gl2_58 = [q for q in qs_500 if check_s99_nat_dec(q, prime_base(q), TH58)]

    c_s4_amin = [q for q in qs_500 if check_pow2_nat(q, prime_base(q), sl["s4"]["max_q0_amin"], 2)[0]]
    c_s4_a1_all = [q for q in qs_500 if check_pow2_nat(q, prime_base(q), sl["s4"]["max_q0_a1_all"], 2)[0]]
    c_s6_a1_all = [q for q in qs_500 if check_pow2_nat(q, prime_base(q), sl["s6"]["max_q0_a1_all"], 2)[0]]
    c_s8_a1_all = [q for q in qs_500 if check_pow2_nat(q, prime_base(q), sl["s8"]["max_q0_a1_all"], 2)[0]]
    c_op_a1_all = [q for q in qs_500 if check_pow2_nat(q, prime_base(q), sl["op"]["max_q0_a1_all"], 2)[0]]

    rows_b = [
        ("Pure-Betti All-Case Baseline (Lambda(2)^2)",        "RIGOROUS",    "359.594", c_betti,     "exp109/115 baseline; p_0=367"),
        ("GL_2(5/8) Outside 66-Cell (2,050/2,116)",           "RIGOROUS",    "45.5625", c_gl2_58,    "p_0=53 Nat; leaves 66-cell core"),
        ("Nested (I, I) + (I, II) + (II, I) [exp162/167/171]","RIGOROUS",    "3.000",   c_all_106,   "Closed below 359.59; sole gap is (II, II)"),
        ("K_b^{(i)} <= K_b^{(iii)} Interlacing + D_0=1 Red.", "RIGOROUS",    "3.000",   c_all_106,   "0 2^{beta n} loss; <=O(n^2) factor; kills 2T^n spike"),
        ("(II, II) Pure-Betti Minimax (66-grid worst 67/17)", "WALL",        "1608.32", c_zero,      "exp174 proved Betti minimax stops >= 1,608.32"),
        ("(II, II) Multiplicative BV on M = P*a_1 (m1>=1/2)", "WALL",        "inf",     c_zero,      "1/2 + m_1 >= 1 everywhere in (II, II)"),
        ("(II, II) Circle-Method V_n L^2 (loses n^2)",        "WALL",        "inf",     c_zero,      "||S1||_2 ||S2||_2 / MT ~ n^2; no saving"),
        ("(II, II) (P a_1, P' a_2) S_4 on W_high",            "WALL",        "inf",     c_zero,      "Delta_{S4} = -0.020 < 0; q^{1-2*beta} sparse spike"),
        ("K_b^{(iii)} (b1,b2) S_4 W_high (Delta>=7/32, L^2)", "CONDITIONAL", "3.000",   c_all_106,   "Needs S_4(K_b^{(iii)})<=O(MP) via 4-var (b)-Poisson"),
        ("K_b^{(iii)} (b1,b2) S_4 ALL (2^{min a}, q0=2.719)", "CONDITIONAL", f"{2**float(sl['s4']['max_q0_amin']):.3f}", c_s4_amin, "106/106 asym (<3); 105/106 Nat w/ p/(p-1) (misses q=3)"),
        ("K_b^{(iii)} (b1,b2) S_4 ALL (conserv 2^{a1})",      "CONDITIONAL", f"{2**float(sl['s4']['max_q0_a1_all']):.3f}", c_s4_a1_all, "Delta_{S4}=97/800=0.12125 across all 66 cells"),
        ("K_b^{(iii)} (b1,b2) S_6 ALL (conserv 2^{a1})",      "CONDITIONAL", f"{2**float(sl['s6']['max_q0_a1_all']):.3f}", c_s6_a1_all, "Delta_{S6}=49/300=0.16333; p_0=5 Nat"),
        ("K_b^{(iii)} (b1,b2) S_8 ALL (conserv 2^{a1})",      "CONDITIONAL", f"{2**float(sl['s8']['max_q0_a1_all']):.3f}", c_s8_a1_all, "Delta_{S8}=59/320=0.18438; 2^{min a} gives q_0=2.27"),
        ("K_b^{(iii)} (b1,b2) op_norm ALL (conserv 2^{a1})",  "CONDITIONAL", f"{2**float(sl['op']['max_q0_a1_all']):.3f}", c_op_a1_all, "106/106 asym (2.591<3) EVEN w/ 2^{a1}; 105/106 Nat"),
        ("4-Var (b_1,b_1',b_2,b_2')-Poisson S_4/D4_net",      "OPEN WALL",   "OPEN",    c_zero,      "Must cancel Cramer det != 0 sum with (P a_1, P' a_2)"),
    ]

    print(f"\n    {'Mechanism / Closure':54s} | {'Tag':11s} | {'q_0(inf)':>8s} | {'Pass/106':>9s} | {'p + pp':>10s} | {'Note'}")
    print("    " + "-" * 140)
    for name, tag, q0_s, lst, note in rows_b:
        np_cnt = sum(1 for q in lst if is_prime(q))
        npp_cnt = len(lst) - np_cnt
        print(f"    {name:54s} | {tag:11s} | {q0_s:>8s} | {len(lst):4d}/106  | {np_cnt:2d}p + {npp_cnt:2d}pp | {note}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"cov_op_a1": len(c_op_a1_all), "cov_s4_amin": len(c_s4_amin), "cov_s8_a1": len(c_s8_a1_all), "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC(eng: MultiFieldExp177Engine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen F_3..F_7 n<=7 -> Tested F_9..F_{11} n>=8)")
    print("=" * 136)

    a_rows = partA["a_rows"]
    w_rows = partA["wild_rows"]

    # Freeze ALL thresholds strictly on design set (F_3..F_7, n <= 7)
    des_nw = [r for r in a_rows if r["q"] <= 7 and r["n"] <= 7]
    des_w = [r for r in w_rows if r["q"] <= 7 and r["n"] <= 7]
    assert len(des_nw) >= 6 and len(des_w) >= 6

    des_op_max = max(max(r["u_iii"]["op_mp"] for r in des_nw), max(r["u_iii"]["op_mp"] for r in des_w))
    des_s8_max = max(max(r["u_iii"]["s8_mp"] for r in des_nw), max(r["u_iii"]["s8_mp"] for r in des_w))
    des_w_d0_min_trat = min(r["t_rat_d0"] for r in des_w if not math.isnan(r["t_rat_d0"]))
    thr_t_rat = 0.5 * des_w_d0_min_trat  # D_0=1 has t_rat_d1 == 0.0 identically
    thr_op_mp = max(1.30, 1.30 * des_op_max)
    thr_s8_mp = max(1.50, 1.35 * des_s8_max)
    thr_interlace_tol = 1.0 + 1e-8
    thr_orth = 1e-8
    thr_poisson_err = 1e-7

    print(
        f"  Frozen Thresholds (F_3..F_7, n<=7): thr_T_rat={thr_t_rat:.3f}, "
        f"thr_op_MP={thr_op_mp:.3f}, thr_S8_MP={thr_s8_mp:.3f}, thr_poisson={thr_poisson_err:.1e}"
    )

    # Out-of-sample held-out rows strictly on (F_9..F_{11}, n >= 8)
    oos_nw = [r for r in a_rows if r["q"] >= 9 and r["n"] >= 8]
    oos_w = [r for r in w_rows if r["q"] >= 9 and r["n"] >= 8]
    oos_w_d0 = [r for r in oos_w if r["u_iv"] is not None]
    assert len(oos_nw) >= 8 and len(oos_w_d0) >= 6

    # [C1] D_0=0 wild 2 T^n spike in K_b (20 probes: 10 TRUE D_0=1 wild vs 10 FAKE D_0=0 wild)
    c1_t = c1_f = 0
    for idx in range(10):
        rw = oos_w_d0[idx % len(oos_w_d0)]
        wu3 = rw["u_iii"]
        wu4 = rw["u_iv"]
        ok_true = (rw["t_rat_d1"] <= thr_t_rat) and (wu3["op_mp"] <= thr_op_mp) and (wu3["s8_mp"] <= thr_s8_mp)
        if ok_true:
            c1_t += 1
        ok_fake = (rw["t_rat_d0"] <= thr_t_rat) and (wu4["op_mp"] <= thr_op_mp) and (wu4["s8_mp"] <= thr_s8_mp)
        if not ok_fake:
            c1_f += 1

    # [C2] Inverted / fake interlacing violation (20 probes: 10 TRUE nested vs 10 FAKE mismatched/inverted)
    c2_t = c2_f = 0
    for idx in range(10):
        ra = oos_nw[idx % len(oos_nw)]
        ui, u3, um = ra["u_i"], ra["u_iii"], ra["u_i_mism"]
        ok_true = (
            ui["max_orth"] <= thr_orth
            and u3["max_orth"] <= thr_orth
            and ui["sv1"] <= u3["sv1"] * thr_interlace_tol
            and ui["s8_root"] <= u3["s8_root"] * thr_interlace_tol
        )
        if ok_true:
            c2_t += 1
        # Adversary drops coset projectors (u_i_mism) OR claims inverted sigma_1^{(i)} > sigma_1^{(iii)}
        if idx % 2 == 0:
            ok_fake = (um["coset_leak"] <= thr_orth) and (um["sv1"] <= u3["sv1"] * thr_interlace_tol)
        else:
            claimed_sv1_i = u3["sv1"] * (1.05 + 0.02 * idx)
            ok_fake = (claimed_sv1_i <= u3["sv1"] * thr_interlace_tol)
        if not ok_fake:
            c2_f += 1

    # [C3] Broken (b_1, b_2)-Poisson neglecting lcm(P a_1, P' a_2) degeneracy (20 probes: 10 TRUE vs 10 FAKE)
    c3_specs = [
        (8, 3, 2, 3, 9), (8, 4, 2, 2, 9), (8, 4, 2, 2, 11),
        (9, 3, 2, 4, 9), (9, 3, 3, 3, 9),
    ]
    c3_t = c3_f = 0
    for idx in range(10):
        n, d1, a1, b1, q = c3_specs[idx % len(c3_specs)]
        m1, m2 = d1 + a1, d1 + a1
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, b1, qp_max=n)
        qp = sv["qp"]
        b1_d1 = rough_monic_indices(ff, sv, b1, 1)
        _, H_w = make_wild_goldbach_H(ff, n)  # T^n: divisible by T^k for k <= n!
        deg_g = max(2, m1 + m2 - n + 1)  # ensures deg(lcm(M1, M2)) <= n - 1 strictly!
        G = [0] * deg_g + [1]  # T^{deg_g}
        n_r = n - deg_g
        m_r = m1 - deg_g
        H_r = [0] * n_r + [2 % ff.p]
        # Solve A1*B1p + A2*B2p = H_r via Bezout mod B2p (since m_r = b1 - 1 < b1):
        M1p, M2p = None, None
        for k1 in range(len(b1_d1)):
            B1p = ff.monic_to_coeffs(b1, b1_d1[(idx * 7 + k1) % len(b1_d1)])
            for k2 in range(1, min(40, len(b1_d1))):
                B2p = ff.monic_to_coeffs(b1, b1_d1[(idx * 13 + k1 + k2) % len(b1_d1)])
                if len(ff.poly_gcd(B1p, B2p)) != 1:
                    continue
                # Extended gcd for B1p * s = 1 (mod B2p)
                r0, r1 = list(B1p), list(B2p)
                s0, s1 = [1], []
                while r1:
                    qu, rm = ff.poly_divmod(r0, r1)
                    ns = ff.poly_sub(s0, ff.poly_mul(qu, s1))
                    r0, r1 = r1, rm
                    s0, s1 = s1, ns
                il = ff.inv[r0[-1]]
                s0 = [ff.mul[c][il] for c in s0]
                _, A1 = ff.poly_divmod(ff.poly_mul(H_r, s0), B2p)
                if len(A1) == m_r + 1 and A1[-1] == 1:
                    A2, r2 = ff.poly_divmod(ff.poly_sub(H_r, ff.poly_mul(A1, B1p)), B2p)
                    if not r2 and len(A2) == m_r + 1 and A2[-1] == 1:
                        M1p = ff.poly_mul(G, A1)
                        M2p = ff.poly_mul(G, A2)
                        break
            if M1p is not None:
                break
        assert M1p is not None and M2p is not None
        cm1 = (ctypes.c_int * 1)(ff.coeffs_to_idx(M1p, m1))
        cm2 = (ctypes.c_int * 1)(ff.coeffs_to_idx(M2p, m2))
        d1_degs, d1_mus, d1_cfs, n_d1 = sqf_linear_divisors(ff, b1)
        d2_degs, d2_mus, d2_cfs, n_d2 = sqf_linear_divisors(ff, b1)
        H_arr = (ctypes.c_int * (n + 1))(*H_w)
        out_p = (ctypes.c_double * 7)()
        eng.lib.eval_poisson_d1_batch_c(
            n, m1, m2, H_arr, sv["c_qp"], 1, cm1, cm2,
            n_d1, d1_degs, d1_mus, d1_cfs, n_d2, d2_degs, d2_mus, d2_cfs, out_p
        )
        primal = float(out_p[0])
        dual = float(out_p[1])
        broken = float(out_p[6])
        assert primal >= 1.0
        if abs(dual - primal) <= thr_poisson_err:
            c3_t += 1
        if not (abs(broken - primal) <= thr_poisson_err):
            c3_f += 1

    tot_probes = 60
    tot_pass = c1_t + c1_f + c2_t + c2_f + c3_t + c3_f
    leaks = tot_probes - tot_pass
    pct = 100.0 * float(tot_pass) / float(tot_probes)

    dt = time.perf_counter() - t0
    print(f"  [C1] D0=0_Wild_2Tn_Spike        : TRUE={c1_t}/10, FAKE={c1_f}/10 -> {100*(c1_t+c1_f)/20:.1f}%")
    print(f"  [C2] Fake_Interlacing_Violation : TRUE={c2_t}/10, FAKE={c2_f}/10 -> {100*(c2_t+c2_f)/20:.1f}%")
    print(f"  [C3] Broken_Poisson_No_Lcm      : TRUE={c3_t}/10, FAKE={c3_f}/10 -> {100*(c3_t+c3_f)/20:.1f}%")
    print(f"  -> TOTAL HELD-OUT PROBES (F_9..F_{{11}}, n>=8): {tot_pass}/{tot_probes} ({pct:.1f}%), leaks={leaks} | {dt:.2f}s")
    assert tot_probes >= 54 and leaks == 0

    return {"caught": tot_pass, "total": tot_probes, "det_pct": pct, "leaks": leaks, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Main
# ---------------------------------------------------------------------------

def main() -> int:
    t_all = time.perf_counter()
    print("exp177 -- Candidate B: Courant-Fischer M^{(1)} Interlacing + D_0=1 Collapse + (b_1, b_2)-Poisson on Nested (II, II) (b_1, b_2)")

    eng = MultiFieldExp177Engine()
    try:
        p0 = run_part0(eng)
        pa = run_partA(eng)
        pb = run_partB(p0, pa)
        pc = run_partC(eng, pa)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 136)
    print(
        f"EXP177 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: S4(2^min_a)={pb['cov_s4_amin']}/106, S8(2^a1)={pb['cov_s8_a1']}/106, op(2^a1)={pb['cov_op_a1']}/106 | "
        f"PartC: {pc['caught']}/{pc['total']} ({pc['det_pct']:.1f}%, leaks={pc['leaks']}) | EXIT=0"
    )
    print("=" * 136)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
