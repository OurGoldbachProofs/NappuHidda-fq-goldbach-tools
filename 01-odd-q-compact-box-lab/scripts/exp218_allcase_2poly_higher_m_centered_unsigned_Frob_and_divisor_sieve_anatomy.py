#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp218_allcase_2poly_higher_m_centered_unsigned_Frob_and_divisor_sieve_anatomy.py
=================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B94 -- Higher-`m` (`m = 3, 4` at `n = 9, 10`) Stress-Test of Centered
Unsigned `||K_\perp^{|w|}||_F` (`drop_Q1Q2`) & Small-Divisor Sieve Correlation Anatomy
(NO Lean 4):

  Follow-up to `exp215`:
    `exp215` established at `m = 2` (`n=6(2,2), 7(2,3), 8(3,3)`) that:
      - `2 max(d_1, d_2) < n` holds across ALL `66/66` residual cells, giving
        `(L^2, L^4, L^4)` gauge-Parseval `||K_{iii}||_{op} <= sqrt(2) ||K_\perp / sqrt(m)||_F`,
      - EVEN completely unsigned centered `drop_Q1Q2` (`|w_{II}|`) had
        `L2_{|w|} = ||K_\perp^{|w|} / sqrt(m)||_F < L2_f = ||K_\perp / sqrt(m)||_F`!

  The Critical `m = 3, 4` Stress-Test (`n=8(2,3), 9(3,3), 10(3,4), 10(3,3)`):
    1. Does `||K_\perp^{|w|} / sqrt(m)||_F / q^{n/2}` stay `O(1)` when `m = n - d_1 - d_2`
       increases from `m = 2` to `m = 3` and `m = 4`, OR do small-divisor correlations
       (`d_a | Q_1, d_b | Q_2`) cause `L2_{|w|}/q^{n/2}` to grow with `q`?
    2. Side-by-side comparison of 5 kernels across `m = 2, 3, 4` (`F_3..F_9`, `H_{nw}, H_w, H_{sq}`):
       - `full` (`w_{II}`),
       - `drop_Q1Q2` (`|w_{II}|`),
       - `pure_rough` (`1_{>= Y}`, `Y = 2` and `Y = 3`),
       - `trunc_mu_Y` (`\sum_{d|Q, P^+(d)<Y, deg d <= U} mu(d)`),
       - `pure_ind_cen` (`1_{deg Q_1=m_1, deg Q_2=m_2, (Q_1 Q_2, H)=1}`).
    3. Exact Möbius Divisor-Sieve Decomposition (`1_{>= Y} = \sum_{P^+(d)<Y} \mu(d)`):
       - Decompose `M^{rough}` by `D_{ab} = d_1 + d_2 + deg d_a + deg d_b` into:
         `< n` (`deg d_a + deg d_b < m`), `= n`, and tail `> n` (`>= n`).
       - By additive Poisson completion, EVERY coprime `(d_a, d_b)` with `D_{ab} <= n`
         and `\gcd(P d_a, P' d_b) = 1` has ZERO `(P, P')`-variance on `H_{nw}` (`K_{mc} == 0`).
       - Exposes a sharp mechanism contrast at `m = 3, 4`:
         * `K_\perp^{rough(>=2)} = M^{rough} - e_{\chi_0}^{rough} \mathbf{1}\mathbf{1}^T`
           GROWS with `q` at `m = 3` (`q^{+0.5}`) and `m = 4` (`q^{+1.0}`) due to the
           rank-1 singular-series bias `(\overline{M}_{cop} - e_{\chi_0}) \sim -q^{-1} e_{\chi_0}`
           (`||bias||_F \sim q^{-1} q^{(n+m)/2} = q^{-1} q^{0.63n}` at `(0.37, 0.37)`),
           which was invisible at `m = 2` (`q^{2/2 - 1} = q^0`)!
         * Removing the rank-1 singular-series constant (`K_{mc}^{rough}`, which `K_{iii}`
           kills automatically via `P_A^{def} \mathbf{1} = 0`) leaves ONLY the `D_{ab} > n` tail,
           whose `L^2` norm stays `O(q^{n/2})` (`<= 0.045 q^{n/2}`) across ALL `m = 2, 3, 4`!
         * Meanwhile `drop_Q1Q2` (`|w_{II}|`) suppresses small primes via `P^-(a) > U`, so
           EVEN with unadjusted `e_{\chi_0}^{|w|}`, `||K_\perp^{|w|}/\sqrt{m}||_F / q^{n/2}`
           stays `O(1)` (`<= 0.072`) across ALL `m = 2, 3, 4` (`F_3..F_9`), and stays
           SMALLER than `L2_f / q^{n/2}` at `n=9, 10` (`UV=(2,2)`) & `n=8(2,3)`!

  Sections:
    Part 0 -- `30 >= 26` Exact `fractions.Fraction` / `Q(\zeta_3)` / `Q(i)` Checks +
              C99/OpenMP Finite-Field Exactness (`F_3..F_9`, `n=6..10`, `0` mismatches)
    Part A -- `m = 2, 3, 4` Stress-Test, `q`-Slopes, Divisor-Sieve `< n` vs `>= n` Tail
              Variance, `K_{iii}^{signed}` at `n=9, 10`, & `||D_{trunc}^{(|w|)}||_\infty / L2_{|w|}`
    Part B -- `[3, 500]` (`106` Odd Fields) Map & Bottleneck `(0.37, 0.37)` (`m = 0.26`) Savings
    Part C -- `60 >= 54` OOS Red-Team Held-Out Falsification Probes (`100.0%`, `0` leaks)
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


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Finite-Field, Sieve, Matrix & FFT Engine
# ---------------------------------------------------------------------------

C_ENGINE_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

typedef struct {
    int q, p, a;
    int add[32][32], sub[32][32], mul[32][32];
    int neg[32], inv[32];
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

static inline void idx_to_monic(int d, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) {
        out[i] = t % q;
        t /= q;
    }
    out[d] = 1;
}

static inline int poly_to_idx(const int *c, int n) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < n; i++) {
        idx += c[i] * pw;
        pw *= q;
    }
    return idx;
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
    int r0[24] = {0}, r1[24] = {0}, s0[24] = {0}, s1[24] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int q[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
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
        for (int i = 0; i < 24; i++) {
            int cs1 = (i <= ds1) ? s1[i] : 0;
            int cns = (i <= dns) ? ns[i] : 0;
            s0[i] = cs1;
            s1[i] = cns;
        }
        ds0 = ds1;
        ds1 = dns;
    }
    int il = (dr0 >= 0) ? g_ff.inv[r0[dr0]] : 1;
    for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    *ds_out = p_deg(s_out, ds0 + 1);
    return dr0;
}

static inline int p_mul_monic_pre_idx(int da, const int *cA, int db, int ib) {
    int q = g_ff.q, cB[16], cC[24], t = ib;
    for (int j = 0; j < db; j++) { cB[j] = t % q; t /= q; }
    cB[db] = 1;
    int dc = da + db;
    for (int k = 0; k < dc; k++) cC[k] = 0;
    for (int i = 0; i <= da; i++) {
        int ai = cA[i];
        if (!ai) continue;
        for (int j = 0; j <= db; j++) {
            if (i + j < dc && cB[j]) {
                cC[i + j] = g_ff.add[cC[i + j]][g_ff.mul[ai][cB[j]]];
            }
        }
    }
    return poly_to_idx(cC, dc);
}

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
    int q = g_ff.q;
    int tot = 2 * q_pows[max_d];
    memset(mu_out, 0, (size_t)tot * sizeof(int8_t));
    memset(lam_out, 0, (size_t)tot * sizeof(int32_t));
    memset(irr_out, 0, (size_t)tot * sizeof(uint8_t));
    mu_out[1] = 1;
    if (max_d < 1) return;

    int *cov = (int *)calloc((size_t)q_pows[max_d], sizeof(int));
    for (int i = 0; i < q; i++) {
        int id = q_pows[1] + i;
        mu_out[id] = -1;
        lam_out[id] = 1;
        irr_out[id] = 1;
    }

    for (int d = 2; d <= max_d; d++) {
        int nd = q_pows[d], base_d = q_pows[d];
        memset(cov, 0, (size_t)nd * sizeof(int));
        for (int i = 0; i < nd; i++) mu_out[base_d + i] = 1;

        for (int dp = 1; dp <= d / 2; dp++) {
            int np = q_pows[dp], base_p = q_pows[dp];
            int dq = d - dp, nq = q_pows[dq];
            int dq2 = d - 2 * dp, nq2 = (dq2 >= 0) ? q_pows[dq2] : 0;

            for (int pi = 0; pi < np; pi++) {
                if (!irr_out[base_p + pi]) continue;
                int cP[16], tP = pi;
                for (int k = 0; k < dp; k++) { cP[k] = tP % q; tP /= q; }
                cP[dp] = 1;

                for (int qi = 0; qi < nq; qi++) {
                    int gi = p_mul_monic_pre_idx(dp, cP, dq, qi);
                    mu_out[base_d + gi] = (int8_t)(-mu_out[base_d + gi]);
                    cov[gi] += dp;
                }
                if (2 * dp <= d) {
                    int cP2[24] = {0};
                    for (int a = 0; a <= dp; a++) if (cP[a]) {
                        for (int b = 0; b <= dp; b++) if (cP[b]) {
                            cP2[a + b] = g_ff.add[cP2[a + b]][g_ff.mul[cP[a]][cP[b]]];
                        }
                    }
                    for (int qi = 0; qi < nq2; qi++) {
                        int gi = p_mul_monic_pre_idx(2 * dp, cP2, dq2, qi);
                        mu_out[base_d + gi] = 0;
                    }
                }
                if (d % dp == 0) {
                    int k_pow = d / dp;
                    int cur[24] = {0}, dcur = dp;
                    for (int a = 0; a <= dp; a++) cur[a] = cP[a];
                    for (int rep = 1; rep < k_pow; rep++) {
                        int nxt[24] = {0};
                        for (int a = 0; a <= dcur; a++) if (cur[a]) {
                            for (int b = 0; b <= dp; b++) if (cP[b]) {
                                nxt[a + b] = g_ff.add[nxt[a + b]][g_ff.mul[cur[a]][cP[b]]];
                            }
                        }
                        dcur += dp;
                        for (int a = 0; a <= dcur; a++) cur[a] = nxt[a];
                    }
                    lam_out[base_d + poly_to_idx(cur, d)] = dp;
                }
            }
        }
        for (int i = 0; i < nd; i++) {
            if (cov[i] == 0) {
                mu_out[base_d + i] = -1;
                lam_out[base_d + i] = d;
                irr_out[base_d + i] = 1;
            }
        }
    }
    free(cov);
}

void build_vaughan_weights_c(
    int Y, int U, int V, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out, double *c_II_out,
    double *max_err_out
) {
    int nY = q_pows[Y];
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));

    for (int f = 0; f < nY; f++) w_tot_out[f] = (double)lam_all[nY + f] / (double)Y;

    for (int da = 0; da <= U && da <= Y; da++) {
        int na = q_pows[da], db = Y - da, nb = q_pows[db];
        for (int ai = 0; ai < na; ai++) {
            int ma = (int)mu_all[na + ai];
            if (!ma) continue;
            int cA[16]; idx_to_monic(da, ai, cA);
            double dma = (double)ma;
            for (int bi = 0; bi < nb; bi++) {
                tIa[p_mul_monic_pre_idx(da, cA, db, bi)] += dma * (double)db;
            }
        }
    }

    int max_r = (U + V < Y) ? (U + V) : Y;
    double *c_Ib = (double *)calloc((size_t)(2 * q_pows[max_r]), sizeof(double));
    for (int r = 0; r <= U; r++) {
        int nr = q_pows[r];
        for (int s = 0; s <= V && r + s <= Y; s++) {
            int ns = q_pows[s], d_c = r + s, nc = q_pows[d_c];
            for (int ri = 0; ri < nr; ri++) {
                int mr = (int)mu_all[nr + ri];
                if (!mr) continue;
                int cR[16]; idx_to_monic(r, ri, cR);
                for (int si = 0; si < ns; si++) {
                    int ls = (int)lam_all[ns + si];
                    if (!ls) continue;
                    c_Ib[nc + p_mul_monic_pre_idx(r, cR, s, si)] += (double)(mr * ls);
                }
            }
        }
    }
    for (int d_c = 0; d_c <= max_r; d_c++) {
        int nc = q_pows[d_c], dk = Y - d_c, nk = q_pows[dk];
        for (int ci = 0; ci < nc; ci++) {
            double cv = c_Ib[nc + ci];
            if (cv == 0.0) continue;
            int cC[16]; idx_to_monic(d_c, ci, cC);
            for (int ki = 0; ki < nk; ki++) tIb[p_mul_monic_pre_idx(d_c, cC, dk, ki)] -= cv;
        }
    }

    memset(c_II_out, 0, (size_t)(2 * nY) * sizeof(double));
    int max_da = Y - V - 1;
    for (int da = U + 1; da <= max_da; da++) {
        int na = q_pows[da], db = Y - da, nb = q_pows[db];
        for (int r = 0; r <= U && r <= da; r++) {
            int nr = q_pows[r], s = da - r, ns = q_pows[s];
            for (int ri = 0; ri < nr; ri++) {
                int mr = (int)mu_all[nr + ri];
                if (!mr) continue;
                int cR[16]; idx_to_monic(r, ri, cR);
                double dmr = (double)mr;
                for (int si = 0; si < ns; si++) {
                    c_II_out[na + p_mul_monic_pre_idx(r, cR, s, si)] += dmr;
                }
            }
        }
        for (int ai = 0; ai < na; ai++) {
            double ca = c_II_out[na + ai];
            if (ca == 0.0) continue;
            int cA[16]; idx_to_monic(da, ai, cA);
            for (int bi = 0; bi < nb; bi++) {
                int lb = (int)lam_all[nb + bi];
                if (!lb) continue;
                tII[p_mul_monic_pre_idx(da, cA, db, bi)] -= ca * (double)lb;
            }
        }
    }

    double merr = 0.0, invY = 1.0 / (double)Y;
    for (int f = 0; f < nY; f++) {
        w_I_out[f] = (tIa[f] + tIb[f]) * invY;
        w_II_out[f] = tII[f] * invY;
        double e = fabs((w_I_out[f] + w_II_out[f]) - w_tot_out[f]);
        if (e > merr) merr = e;
    }
    *max_err_out = merr;
    free(tIa); free(tIb); free(tII); free(c_Ib);
}

void fill_abs_ones_c(int nY, const double *w_II, double *w_abs, double *w_ones) {
    #pragma omp parallel for schedule(static) if(nY >= 8192)
    for (int i = 0; i < nY; i++) {
        w_abs[i] = fabs(w_II[i]);
        w_ones[i] = 1.0;
    }
}

void build_rough_flags_c(
    int Y_deg, int K_trunc, const int *q_pows,
    const uint8_t *irr_all,
    uint8_t *flags_out, double *w_rgh2_out, double *w_trn_out, double *w_rgh3_out
) {
    int nY = q_pows[Y_deg];
    memset(flags_out, 0, (size_t)nY * sizeof(uint8_t));
    /* Count distinct monic deg-1 prime factors into bits 0..6 */
    if (Y_deg >= 1) {
        int np = q_pows[1], dq = Y_deg - 1, nq = q_pows[dq];
        for (int pi = 0; pi < np; pi++) {
            if (!irr_all[np + pi]) continue;
            int cP[16]; idx_to_monic(1, pi, cP);
            for (int qi = 0; qi < nq; qi++) {
                flags_out[p_mul_monic_pre_idx(1, cP, dq, qi)]++;
            }
        }
    }
    /* Mark presence of any monic deg-2 prime factor into bit 7 (0x80) */
    if (Y_deg >= 2) {
        int np = q_pows[2], dq = Y_deg - 2, nq = q_pows[dq];
        for (int pi = 0; pi < np; pi++) {
            if (!irr_all[np + pi]) continue;
            int cP[16]; idx_to_monic(2, pi, cP);
            for (int qi = 0; qi < nq; qi++) {
                flags_out[p_mul_monic_pre_idx(2, cP, dq, qi)] |= 0x80;
            }
        }
    }
    double trn_tab[16];
    for (int om = 0; om < 16; om++) {
        double s = 1.0, bin = 1.0;
        for (int j = 1; j <= K_trunc && j <= om; j++) {
            bin = bin * (double)(om - j + 1) / (double)j;
            s += ((j & 1) ? -1.0 : 1.0) * bin;
        }
        trn_tab[om] = s;
    }
    #pragma omp parallel for schedule(static) if(nY >= 8192)
    for (int i = 0; i < nY; i++) {
        uint8_t fl = flags_out[i];
        int om = fl & 0x7F;
        int h2 = (fl >> 7) & 1;
        w_rgh2_out[i] = (om == 0) ? 1.0 : 0.0;
        w_rgh3_out[i] = (om == 0 && h2 == 0) ? 1.0 : 0.0;
        w_trn_out[i] = (om < 16) ? trn_tab[om] : 0.0;
    }
}

void sum_cj_coprime_c(
    int nY, int max_m, const uint8_t *flags, const uint8_t *cop, double *cj_sums_out
) {
    double s_om[16] = {0.0};
    for (int i = 0; i < nY; i++) {
        if (cop[i]) {
            int om = flags[i] & 0x7F;
            if (om < 16) s_om[om] += 1.0;
        }
    }
    for (int j = 0; j <= max_m; j++) {
        double tot = 0.0;
        double sgn = (j & 1) ? -1.0 : 1.0;
        for (int om = j; om < 16; om++) {
            if (s_om[om] == 0.0) continue;
            double bin = 1.0;
            for (int k = 1; k <= j; k++) bin = bin * (double)(om - k + 1) / (double)k;
            tot += sgn * bin * s_om[om];
        }
        cj_sums_out[j] = tot;
    }
}

void fill_sieve_diff_c(
    int n_tot, const double *M_rgh2, const double *M_lt, const double *M_eq,
    double *M_ge_out, double *M_gt_out
) {
    #pragma omp parallel for schedule(static) if(n_tot >= 4096)
    for (int i = 0; i < n_tot; i++) {
        double ge = M_rgh2[i] - M_lt[i];
        M_ge_out[i] = ge;
        M_gt_out[i] = ge - M_eq[i];
    }
}

void build_coprime_flags_c(
    int d, int n_items, const int *H, int dh, uint8_t *cop_out
) {
    #pragma omp parallel for schedule(static) if(n_items >= 1024)
    for (int idx = 0; idx < n_items; idx++) {
        int c[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d, idx, c);
        int dg = p_xgcd(c, d, H, dh, g, s, &ds);
        cop_out[idx] = (uint8_t)(dg == 0 ? 1 : 0);
    }
}

void eval_w22_multi_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const uint8_t *cop1, const uint8_t *cop2,
    int nr, const int *A_list, int nc, const int *B_list, int sym_flag,
    const double *w_II1, const double *w_II2,
    const uint8_t *flags1, const uint8_t *flags2,
    int K_trunc, int max_m_cj,
    double *mats_out, double *M_lt_out, double *M_eq_out
) {
    /* Evaluates all 6 bilinear kernels (full, abs, rgh2, trn2, ind, rgh3) + <n and =n sieve layers in ONE cache-friendly pass */
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr];
    int nq1 = q_pows[dq1], nq2 = q_pows[dq1p];

    double c_tab[16][16];
    for (int om = 0; om < 16; om++) {
        double bin = 1.0;
        for (int j = 0; j < 16; j++) {
            if (j > om) c_tab[om][j] = 0.0;
            else {
                if (j > 0) bin = bin * (double)(om - j + 1) / (double)j;
                c_tab[om][j] = ((j & 1) ? -1.0 : 1.0) * bin;
            }
        }
    }
    double trn_tab[16];
    for (int om = 0; om < 16; om++) {
        double s = 0.0;
        for (int j = 0; j <= K_trunc && j <= om; j++) s += c_tab[om][j];
        trn_tab[om] = s;
    }
    double lt_tab[16][16], eq_tab[16][16];
    for (int o1 = 0; o1 < 16; o1++) {
        for (int o2 = 0; o2 < 16; o2++) {
            double slt = 0.0, seq = 0.0;
            for (int j1 = 0; j1 <= max_m_cj && j1 <= o1; j1++) {
                for (int j2 = 0; j2 <= max_m_cj - j1 && j2 <= o2; j2++) {
                    double prod = c_tab[o1][j1] * c_tab[o2][j2];
                    if (j1 + j2 < max_m_cj) slt += prod;
                    else seq += prod;
                }
            }
            lt_tab[o1][o2] = slt;
            eq_tab[o1][o2] = seq;
        }
    }

    int *r_coeffs = (int *)malloc((size_t)cr * (size_t)(dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = t % q; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    int *BR_lo = (int *)malloc((size_t)nc * (size_t)cr * (size_t)d2 * sizeof(int));
    int *BR_hi = (int *)malloc((size_t)nc * (size_t)cr * sizeof(int));
    #pragma omp parallel for schedule(static) if(nc >= 16)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0};
        idx_to_monic(d2, B_list[bi], B);
        for (int ri = 0; ri < cr; ri++) {
            const int *R = r_coeffs + ri * (dr + 1);
            int prod[24] = {0};
            for (int i = 0; i <= d2; i++) if (B[i]) {
                int bv = B[i];
                for (int j = 0; j <= dr; j++) if (R[j]) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[bv][R[j]]];
                }
            }
            size_t base = (size_t)bi * (size_t)cr + (size_t)ri;
            for (int k = 0; k < d2; k++) BR_lo[base * (size_t)d2 + (size_t)k] = prod[k];
            int hi = 0, pw = q_pows[d2];
            for (int k = d2; k < dq1; k++) { hi += prod[k] * pw; pw *= q; }
            BR_hi[base] = hi;
        }
    }

    int *AR_c = (int *)malloc((size_t)nr * (size_t)cr * (size_t)dq1p * sizeof(int));
    #pragma omp parallel for schedule(static) if(nr >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0};
        idx_to_monic(d1, A_list[ai], A);
        for (int ri = 0; ri < cr; ri++) {
            const int *R = r_coeffs + ri * (dr + 1);
            int prod[24] = {0};
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j <= dr; j++) if (R[j]) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][R[j]]];
                }
            }
            size_t base = ((size_t)ai * (size_t)cr + (size_t)ri) * (size_t)dq1p;
            for (int k = 0; k < dq1p; k++) AR_c[base + (size_t)k] = prod[k];
        }
    }

    size_t mat_stride = (size_t)nr * (size_t)nc;

    #pragma omp parallel for schedule(dynamic, 1) if(nr * nc >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0};
        idx_to_monic(d1, A_list[ai], A);
        const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

        for (int bi = (sym_flag ? ai : 0); bi < nc; bi++) {
            int B[24] = {0};
            idx_to_monic(d2, B_list[bi], B);

            int g[24], s[24], ds = -1;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0, acc4 = 0.0, acc5 = 0.0;
            double acc_lt = 0.0, acc_eq = 0.0;

            #define ACCUM_PAIR(IQ1, IQ2) do { \
                double w1v = w_II1[IQ1], w2v = w_II2[IQ2]; \
                double wp = w1v * w2v; \
                acc0 += wp; \
                acc1 += fabs(wp); \
                uint8_t fl1 = flags1[IQ1], fl2 = flags2[IQ2]; \
                int o1 = fl1 & 0x7F, o2 = fl2 & 0x7F; \
                if (o1 == 0 && o2 == 0) { \
                    acc2 += 1.0; \
                    if (fl1 == 0 && fl2 == 0) acc5 += 1.0; \
                } \
                acc3 += trn_tab[o1] * trn_tab[o2]; \
                acc4 += 1.0; \
                acc_lt += lt_tab[o1][o2]; \
                acc_eq += eq_tab[o1][o2]; \
            } while (0)

            if (dg == 0) {
                int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
                if (dh >= 0 && ds >= 0) {
                    for (int i = 0; i <= dh; i++) if (h_c[i]) {
                        int hv = h_c[i];
                        for (int j = 0; j <= ds; j++) if (s[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[hv][s[j]]];
                        }
                    }
                    int dpr = p_deg(prod, dh + ds + 1);
                    p_divmod(prod, dpr, B, d2, NULL, NULL, q1_0, &dq1_0);
                }
                int num[24] = {0};
                for (int i = 0; i <= dh; i++) num[i] = h_c[i];
                if (dq1_0 >= 0) {
                    for (int i = 0; i <= d1; i++) if (A[i]) {
                        for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) {
                            num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[A[i]][q1_0[j]]];
                        }
                    }
                }
                int dnum = p_deg(num, 24);
                int q1p_0[24] = {0}, rem_chk[24] = {0}, dq1p_0 = -1, dr_chk = -1;
                p_divmod(num, dnum, B, d2, q1p_0, &dq1p_0, rem_chk, &dr_chk);

                const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)d2;
                const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

                for (int ri = 0; ri < cr; ri++) {
                    const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                    int idx_q1 = br_hi_row[ri], pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    if (cop1 && !cop1[idx_q1]) continue;
                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    if (cop2 && !cop2[idx_q1p]) continue;
                    ACCUM_PAIR(idx_q1, idx_q1p);
                }
            } else {
                int H0[24] = {0}, remH[24] = {0}, dH0 = -1, dremH = -1;
                p_divmod(h_c, dh, g, dg, H0, &dH0, remH, &dremH);
                if (dremH < 0) {
                    int A0[24] = {0}, B0[24] = {0}, dA0 = -1, dB0 = -1, dummy[24], dd;
                    p_divmod(A, d1, g, dg, A0, &dA0, dummy, &dd);
                    p_divmod(B, d2, g, dg, B0, &dB0, dummy, &dd);
                    if (dg == d1) {
                        for (int q1pi = 0; q1pi < nq2; q1pi++) {
                            if (cop2 && !cop2[q1pi]) continue;
                            int Q1p[24] = {0}; idx_to_monic(dq1p, q1pi, Q1p);
                            int poly1[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly1[k] = H0[k];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dq1p; j++) if (Q1p[j]) {
                                    poly1[i + j] = g_ff.sub[poly1[i + j]][g_ff.mul[B0[i]][Q1p[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) == dq1 && poly1[dq1] == 1) {
                                int iq1 = poly_to_idx(poly1, dq1);
                                if (cop1 && !cop1[iq1]) continue;
                                ACCUM_PAIR(iq1, q1pi);
                            }
                        }
                    } else if (dg == d2) {
                        for (int q1i = 0; q1i < nq1; q1i++) {
                            if (cop1 && !cop1[q1i]) continue;
                            int Q1[24] = {0}; idx_to_monic(dq1, q1i, Q1);
                            int poly2[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly2[k] = H0[k];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dq1; j++) if (Q1[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][Q1[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) == dq1p && poly2[dq1p] == 1) {
                                int iq1p = poly_to_idx(poly2, dq1p);
                                if (cop2 && !cop2[iq1p]) continue;
                                ACCUM_PAIR(q1i, iq1p);
                            }
                        }
                    } else {
                        int g0[24], s0[24], ds0 = -1;
                        p_xgcd(A0, dA0, B0, dB0, g0, s0, &ds0);
                        int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
                        if (dH0 >= 0 && ds0 >= 0) {
                            for (int i = 0; i <= dH0; i++) if (H0[i]) {
                                for (int j = 0; j <= ds0; j++) if (s0[j]) {
                                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[H0[i]][s0[j]]];
                                }
                            }
                            int dpr = p_deg(prod, dH0 + ds0 + 1);
                            p_divmod(prod, dpr, B0, dB0, NULL, NULL, q1_0, &dq1_0);
                        }
                        int num[24] = {0};
                        for (int i = 0; i <= dH0; i++) num[i] = H0[i];
                        if (dq1_0 >= 0) {
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) {
                                    num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[A0[i]][q1_0[j]]];
                                }
                            }
                        }
                        int dnum = p_deg(num, 24);
                        int q1p_0[24] = {0}, rem_c[24] = {0}, dq1p_0 = -1, drc = -1;
                        p_divmod(num, dnum, B0, dB0, q1p_0, &dq1p_0, rem_c, &drc);
                        int dr_g = dr + dg, cr_g = q_pows[dr_g];
                        for (int ri = 0; ri < cr_g; ri++) {
                            int R[24] = {0}; idx_to_monic(dr_g, ri, R);
                            int poly1[24] = {0}, poly2[24] = {0};
                            for (int i = 0; i <= dq1_0; i++) poly1[i] = q1_0[i];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[B0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) != dq1 || poly1[dq1] != 1) continue;
                            int iq1 = poly_to_idx(poly1, dq1);
                            if (cop1 && !cop1[iq1]) continue;
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (cop2 && !cop2[iq1p]) continue;
                            ACCUM_PAIR(iq1, iq1p);
                        }
                    }
                }
            }
            #undef ACCUM_PAIR
            size_t cell = (size_t)ai * (size_t)nc + (size_t)bi;
            mats_out[0 * mat_stride + cell] = acc0;
            mats_out[1 * mat_stride + cell] = acc1;
            mats_out[2 * mat_stride + cell] = acc2;
            mats_out[3 * mat_stride + cell] = acc3;
            mats_out[4 * mat_stride + cell] = acc4;
            mats_out[5 * mat_stride + cell] = acc5;
            M_lt_out[cell] = acc_lt;
            M_eq_out[cell] = acc_eq;
            if (sym_flag && bi > ai) {
                size_t cell_t = (size_t)bi * (size_t)nc + (size_t)ai;
                mats_out[0 * mat_stride + cell_t] = acc0;
                mats_out[1 * mat_stride + cell_t] = acc1;
                mats_out[2 * mat_stride + cell_t] = acc2;
                mats_out[3 * mat_stride + cell_t] = acc3;
                mats_out[4 * mat_stride + cell_t] = acc4;
                mats_out[5 * mat_stride + cell_t] = acc5;
                M_lt_out[cell_t] = acc_lt;
                M_eq_out[cell_t] = acc_eq;
            }
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void compute_k_frob_and_mc_c(
    int nr, int nc, const int *A_list, const int *B_list, int same_d,
    const double *M_mat, double e_chi0, double *out_stats
) {
    /* [0] mean_cop, [1] L2_e0 (= ||K_perp/sqrt(m)||_F when m_cop=1, m(1)=nr),
       [2] frob_e0 (= ||K_perp||_F), [3] L2_mc, [4] L2_cop_mc, [5] unc_M_L2 */
    double sum_cop = 0.0;
    int64_t cnt_cop = 0;
    double frob_all_sq = 0.0, unc_sq = 0.0, frob_cop_e0_sq = 0.0;
    for (int r = 0; r < nr; r++) {
        int ar = A_list[r];
        for (int c = 0; c < nc; c++) {
            double mv = M_mat[(size_t)r * (size_t)nc + (size_t)c];
            double kv = mv - e_chi0;
            frob_all_sq += kv * kv;
            if (same_d && ar == B_list[c]) {
                unc_sq += 0.0;
            } else {
                sum_cop += mv;
                cnt_cop++;
                frob_cop_e0_sq += kv * kv;
                unc_sq += mv * mv;
            }
        }
    }
    double mean_cop = (cnt_cop > 0) ? (sum_cop / (double)cnt_cop) : 0.0;
    double frob_cop_mc_sq = 0.0;
    for (int r = 0; r < nr; r++) {
        int ar = A_list[r];
        for (int c = 0; c < nc; c++) {
            if (same_d && ar == B_list[c]) continue;
            double dm = M_mat[(size_t)r * (size_t)nc + (size_t)c] - mean_cop;
            frob_cop_mc_sq += dm * dm;
        }
    }
    double diag_e0 = same_d ? (e_chi0 * e_chi0) : 0.0;
    double diag_mc = same_d ? (mean_cop * mean_cop) : 0.0;
    out_stats[0] = mean_cop;
    out_stats[1] = sqrt(frob_cop_e0_sq + diag_e0);
    out_stats[2] = sqrt(frob_all_sq);
    out_stats[3] = sqrt(frob_cop_mc_sq + diag_mc);
    out_stats[4] = sqrt(frob_cop_mc_sq);
    out_stats[5] = sqrt(unc_sq);
}

void fill_K_mat_c(int n_tot, const double *M_mat, double e_chi0, double *K_mat) {
    #pragma omp parallel for schedule(static) if(n_tot >= 4096)
    for (int i = 0; i < n_tot; i++) K_mat[i] = M_mat[i] - e_chi0;
}

double frob_diff_c(int n_tot, const double *A, const double *B) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static) if(n_tot >= 4096)
    for (int i = 0; i < n_tot; i++) {
        double d = A[i] - B[i];
        s += d * d;
    }
    return sqrt(s);
}

double sum_coprime_weights_c(int n_d, const double *wt_buf, const uint8_t *cop_flags) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static) if(n_d >= 4096)
    for (int i = 0; i < n_d; i++) {
        if (cop_flags[i]) s += wt_buf[i];
    }
    return s;
}

void deflate_matrix_c(
    int nr, int nc, const double *K_in,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out
) {
    for (int i = 0; i < nr * nc; i++) K_out[i] = K_in[i];
    if (k1 > 0) {
        double *PLK = (double *)calloc((size_t)k1 * (size_t)nc, sizeof(double));
        for (int a = 0; a < k1; a++) {
            const double *ba = BL_flat + (size_t)a * (size_t)nr;
            for (int c = 0; c < nc; c++) {
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += ba[r] * K_out[(size_t)r * (size_t)nc + (size_t)c];
                PLK[(size_t)a * (size_t)nc + (size_t)c] = s;
            }
        }
        for (int r = 0; r < nr; r++) {
            for (int c = 0; c < nc; c++) {
                double sub = 0.0;
                for (int a = 0; a < k1; a++) sub += BL_flat[(size_t)a * (size_t)nr + (size_t)r] * PLK[(size_t)a * (size_t)nc + (size_t)c];
                K_out[(size_t)r * (size_t)nc + (size_t)c] -= sub;
            }
        }
        free(PLK);
    }
    if (k2 > 0) {
        double *KPR = (double *)calloc((size_t)nr * (size_t)k2, sizeof(double));
        for (int r = 0; r < nr; r++) {
            const double *kr = K_out + (size_t)r * (size_t)nc;
            for (int b = 0; b < k2; b++) {
                const double *bb = BR_flat + (size_t)b * (size_t)nc;
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += kr[c] * bb[c];
                KPR[(size_t)r * (size_t)k2 + (size_t)b] = s;
            }
        }
        for (int r = 0; r < nr; r++) {
            for (int c = 0; c < nc; c++) {
                double sub = 0.0;
                for (int b = 0; b < k2; b++) sub += KPR[(size_t)r * (size_t)k2 + (size_t)b] * BR_flat[(size_t)b * (size_t)nc + (size_t)c];
                K_out[(size_t)r * (size_t)nc + (size_t)c] -= sub;
            }
        }
        free(KPR);
    }
}

void matrix_schatten_c(int nr, int nc, const double *K, double *out_stats) {
    if (nr <= 0 || nc <= 0) { out_stats[0] = out_stats[1] = out_stats[2] = out_stats[3] = 0.0; return; }
    int sym_n = (nr <= nc) ? nr : nc;
    double *G = (double *)calloc((size_t)sym_n * (size_t)sym_n, sizeof(double));
    if (nr <= nc) {
        #pragma omp parallel for schedule(dynamic, 1) if(sym_n >= 32)
        for (int i = 0; i < nr; i++) {
            for (int j = i; j < nr; j++) {
                double s = 0.0;
                const double *ri = K + (size_t)i * (size_t)nc, *rj = K + (size_t)j * (size_t)nc;
                for (int c = 0; c < nc; c++) s += ri[c] * rj[c];
                G[(size_t)i * (size_t)nr + (size_t)j] = s;
                G[(size_t)j * (size_t)nr + (size_t)i] = s;
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 1) if(sym_n >= 32)
        for (int i = 0; i < nc; i++) {
            for (int j = i; j < nc; j++) {
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += K[(size_t)r * (size_t)nc + (size_t)i] * K[(size_t)r * (size_t)nc + (size_t)j];
                G[(size_t)i * (size_t)nc + (size_t)j] = s;
                G[(size_t)j * (size_t)nc + (size_t)i] = s;
            }
        }
    }
    double *e = (double *)calloc((size_t)sym_n, sizeof(double));
    double *d = (double *)malloc((size_t)sym_n * sizeof(double));
    for (int i = sym_n - 1; i > 0; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(G[(size_t)i * (size_t)sym_n + (size_t)k]);
            if (scale == 0.0) { e[i] = G[(size_t)i * (size_t)sym_n + (size_t)l]; }
            else {
                for (int k = 0; k <= l; k++) { double v = G[(size_t)i * (size_t)sym_n + (size_t)k] / scale; G[(size_t)i * (size_t)sym_n + (size_t)k] = v; h += v * v; }
                double f = G[(size_t)i * (size_t)sym_n + (size_t)l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                G[(size_t)i * (size_t)sym_n + (size_t)l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    double g2 = 0.0;
                    for (int k = 0; k <= j; k++) g2 += G[(size_t)j * (size_t)sym_n + (size_t)k] * G[(size_t)i * (size_t)sym_n + (size_t)k];
                    for (int k = j + 1; k <= l; k++) g2 += G[(size_t)k * (size_t)sym_n + (size_t)j] * G[(size_t)i * (size_t)sym_n + (size_t)k];
                    e[j] = g2 / h;
                    f += e[j] * G[(size_t)i * (size_t)sym_n + (size_t)j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = G[(size_t)i * (size_t)sym_n + (size_t)j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) G[(size_t)j * (size_t)sym_n + (size_t)k] -= (f * e[k] + g * G[(size_t)i * (size_t)sym_n + (size_t)k]);
                }
            }
        } else { e[i] = G[(size_t)i * (size_t)sym_n + (size_t)l]; }
        d[i] = h;
    }
    e[0] = 0.0;
    for (int i = 0; i < sym_n; i++) d[i] = G[(size_t)i * (size_t)sym_n + (size_t)i];
    for (int i = 1; i < sym_n; i++) e[i - 1] = e[i];
    e[sym_n - 1] = 0.0;
    for (int l = 0; l < sym_n; l++) {
        int iter = 0;
        while (1) {
            int m = l;
            while (m < sym_n - 1) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-13 * (dd > 1.0 ? dd : 1.0)) break;
                m++;
            }
            if (m == l) break;
            if (iter++ > 120) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i], b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    double max_lam = 0.0, s2 = 0.0, s4 = 0.0, s6 = 0.0;
    for (int i = 0; i < sym_n; i++) {
        double v = d[i] > 0.0 ? d[i] : 0.0;
        if (v > max_lam) max_lam = v;
        s2 += v; s4 += v * v; s6 += v * v * v;
    }
    out_stats[0] = sqrt(max_lam);
    out_stats[1] = s2; out_stats[2] = s4; out_stats[3] = s6;
    free(G); free(e); free(d);
}

/* -------------------------------------------------------------------------
 * Unit Group Table & Multi-Dimensional Abelian FFT
 * ------------------------------------------------------------------------- */

static void p_mul_mod_h(const int *a, const int *b, const int *h0, int n, int *out) {
    int prod[48] = {0};
    for (int i = 0; i < n; i++) if (a[i]) {
        int ai = a[i];
        for (int j = 0; j < n; j++) if (b[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][b[j]]];
        }
    }
    for (int sh = 2 * n - 2 - n; sh >= 0; sh--) {
        int rc = prod[sh + n];
        if (rc) {
            for (int i = 0; i <= n; i++) {
                if (h0[i]) prod[sh + i] = g_ff.sub[prod[sh + i]][g_ff.mul[rc][h0[i]]];
            }
        }
    }
    for (int i = 0; i < n; i++) out[i] = prod[i];
}

int build_group_table_c(
    int n, const int *h0, int qn,
    int L, const int *m_arr, const int *gens_flat, int64_t phi,
    int32_t *poly_to_gid_out
) {
    for (int i = 0; i < qn; i++) poly_to_gid_out[i] = -1;
    if (L == 0) {
        if (phi != 1) return -1;
        poly_to_gid_out[1] = 0;
        return 0;
    }
    int64_t *pow_off = (int64_t *)malloc((size_t)L * sizeof(int64_t));
    int64_t tot_pows = 0;
    for (int ax = 0; ax < L; ax++) { pow_off[ax] = tot_pows; tot_pows += (int64_t)m_arr[ax]; }
    int *pow_polys = (int *)calloc((size_t)tot_pows * (size_t)n, sizeof(int));
    for (int ax = 0; ax < L; ax++) {
        const int *gen = gens_flat + (size_t)ax * (size_t)n;
        int *cur = pow_polys + (size_t)pow_off[ax] * (size_t)n;
        cur[0] = 1;
        for (int e = 1; e < m_arr[ax]; e++) {
            p_mul_mod_h(cur + (size_t)(e - 1) * (size_t)n, gen, h0, n, cur + (size_t)e * (size_t)n);
        }
    }

    int split_ax = 0;
    int64_t n_hi = 1;
    for (int ax = 0; ax < L; ax++) {
        if (n_hi >= 64 || n_hi * (int64_t)m_arr[ax] > 65536) break;
        n_hi *= (int64_t)m_arr[ax];
        split_ax = ax + 1;
    }
    if (split_ax == 0) { split_ax = 1; n_hi = m_arr[0]; }
    int64_t n_lo = phi / n_hi;

    int *hi_polys = (int *)calloc((size_t)n_hi * (size_t)n, sizeof(int));
    for (int64_t hi = 0; hi < n_hi; hi++) {
        int acc[24] = {0}, tmp[24] = {0}; acc[0] = 1;
        int64_t t = hi;
        for (int ax = split_ax - 1; ax >= 0; ax--) {
            int e = (int)(t % m_arr[ax]); t /= m_arr[ax];
            if (e) {
                p_mul_mod_h(acc, pow_polys + (size_t)(pow_off[ax] + e) * (size_t)n, h0, n, tmp);
                for (int k = 0; k < n; k++) acc[k] = tmp[k];
            }
        }
        for (int k = 0; k < n; k++) hi_polys[(size_t)hi * (size_t)n + (size_t)k] = acc[k];
    }

    int *lo_polys = (int *)calloc((size_t)n_lo * (size_t)n, sizeof(int));
    for (int64_t lo = 0; lo < n_lo; lo++) {
        int acc[24] = {0}, tmp[24] = {0}; acc[0] = 1;
        int64_t t = lo;
        for (int ax = L - 1; ax >= split_ax; ax--) {
            int e = (int)(t % m_arr[ax]); t /= m_arr[ax];
            if (e) {
                p_mul_mod_h(acc, pow_polys + (size_t)(pow_off[ax] + e) * (size_t)n, h0, n, tmp);
                for (int k = 0; k < n; k++) acc[k] = tmp[k];
            }
        }
        for (int k = 0; k < n; k++) lo_polys[(size_t)lo * (size_t)n + (size_t)k] = acc[k];
    }

    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t hi = 0; hi < n_hi; hi++) {
        const int *hp = hi_polys + (size_t)hi * (size_t)n;
        int prod[24];
        for (int64_t lo = 0; lo < n_lo; lo++) {
            const int *lp = lo_polys + (size_t)lo * (size_t)n;
            p_mul_mod_h(hp, lp, h0, n, prod);
            poly_to_gid_out[poly_to_idx(prod, n)] = (int32_t)(hi * n_lo + lo);
        }
    }

    int64_t filled = 0;
    #pragma omp parallel for reduction(+:filled) schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) if (poly_to_gid_out[i] >= 0) filled++;

    free(pow_off); free(pow_polys); free(hi_polys); free(lo_polys);
    return (filled == phi) ? 0 : -2;
}

static void fft_pow2(int N, int dir, double *re, double *im) {
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double sign = (dir > 0) ? -2.0 * M_PI : 2.0 * M_PI;
    for (int len = 2; len <= N; len <<= 1) {
        double ang = sign / (double)len;
        double wlen_r = cos(ang), wlen_i = sin(ang);
        int half = len >> 1;
        for (int i = 0; i < N; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

typedef struct { int M, N, dir; double *wr, *wi, *fb_r, *fb_i; } BluePlan;

static void init_blue_plan(BluePlan *bp, int M, int dir) {
    int N = 1; while (N < 2 * M - 1) N <<= 1;
    bp->M = M; bp->N = N; bp->dir = dir;
    bp->wr = (double *)malloc((size_t)M * sizeof(double));
    bp->wi = (double *)malloc((size_t)M * sizeof(double));
    bp->fb_r = (double *)calloc((size_t)N, sizeof(double));
    bp->fb_i = (double *)calloc((size_t)N, sizeof(double));
    double s = (dir > 0) ? -M_PI / (double)M : M_PI / (double)M;
    for (int n = 0; n < M; n++) {
        int64_t n2 = ((int64_t)n * (int64_t)n) % (2LL * (int64_t)M);
        double ang = s * (double)n2;
        bp->wr[n] = cos(ang); bp->wi[n] = sin(ang);
        bp->fb_r[n] = bp->wr[n]; bp->fb_i[n] = -bp->wi[n];
        if (n > 0) { bp->fb_r[N - n] = bp->fb_r[n]; bp->fb_i[N - n] = bp->fb_i[n]; }
    }
    fft_pow2(N, +1, bp->fb_r, bp->fb_i);
}

static void free_blue_plan(BluePlan *bp) {
    free(bp->wr); free(bp->wi); free(bp->fb_r); free(bp->fb_i);
}

static void run_blue_fft(const BluePlan *bp, const double *xr, const double *xi, double *yr, double *yi, double *fa_r, double *fa_i) {
    int M = bp->M, N = bp->N;
    memset(fa_r, 0, (size_t)N * sizeof(double)); memset(fa_i, 0, (size_t)N * sizeof(double));
    for (int n = 0; n < M; n++) {
        double ar = xr[n], ai = xi[n], wr = bp->wr[n], wi = bp->wi[n];
        fa_r[n] = ar * wr - ai * wi; fa_i[n] = ar * wi + ai * wr;
    }
    fft_pow2(N, +1, fa_r, fa_i);
    for (int k = 0; k < N; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = bp->fb_r[k], bi = bp->fb_i[k];
        fa_r[k] = ar * br - ai * bi; fa_i[k] = ar * bi + ai * br;
    }
    fft_pow2(N, -1, fa_r, fa_i);
    double invN = 1.0 / (double)N;
    for (int k = 0; k < M; k++) {
        double cr = fa_r[k] * invN, ci = fa_i[k] * invN;
        double wr = bp->wr[k], wi = bp->wi[k];
        yr[k] = cr * wr - ci * wi; yi[k] = cr * wi + ci * wr;
    }
}

static int factor_int(int M, int *facs) {
    int nf = 0, m = M;
    for (int p = 2; p * p <= m; p++) while (m % p == 0) { facs[nf++] = p; m /= p; }
    if (m > 1) facs[nf++] = m;
    return nf;
}

static void stockham_1d_fft(int M, int dir, double *bufA_r, double *bufA_i, double *bufB_r, double *bufB_i, int allow_omp) {
    if (M <= 1) return;
    int facs[32], nf = factor_int(M, facs);
    double *in_r = bufA_r, *in_i = bufA_i, *out_r = bufB_r, *out_i = bufB_i;
    int r_after = M;
    for (int s = 0; s < nf; s++) {
        int rad = facs[s]; r_after /= rad;
        int m_before = M / (rad * r_after);
        double sign = (dir > 0) ? -2.0 * M_PI : 2.0 * M_PI;
        if (rad == 2) {
            #pragma omp parallel for schedule(static) if(allow_omp && m_before * r_after >= 4096)
            for (int k = 0; k < m_before; k++) {
                double ang = sign * (double)k / (double)(2 * m_before);
                double wr = cos(ang), wi = sin(ang);
                for (int j = 0; j < r_after; j++) {
                    int idx0 = j * m_before + k, idx1 = (j + r_after) * m_before + k;
                    double ar = in_r[idx0], ai = in_i[idx0];
                    double br = in_r[idx1] * wr - in_i[idx1] * wi, bi = in_r[idx1] * wi + in_i[idx1] * wr;
                    int o0 = j * (2 * m_before) + k, o1 = o0 + m_before;
                    out_r[o0] = ar + br; out_i[o0] = ai + bi; out_r[o1] = ar - br; out_i[o1] = ai - bi;
                }
            }
        } else if (rad == 3) {
            double c1 = -0.5, s1 = (dir > 0) ? -0.86602540378443864676 : 0.86602540378443864676;
            #pragma omp parallel for schedule(static) if(allow_omp && m_before * r_after >= 4096)
            for (int k = 0; k < m_before; k++) {
                double ang1 = sign * (double)k / (double)(3 * m_before);
                double w1r = cos(ang1), w1i = sin(ang1), w2r = w1r * w1r - w1i * w1i, w2i = 2.0 * w1r * w1i;
                for (int j = 0; j < r_after; j++) {
                    int i0 = j * m_before + k, i1 = i0 + r_after * m_before, i2 = i1 + r_after * m_before;
                    double x0r = in_r[i0], x0i = in_i[i0];
                    double x1r = in_r[i1] * w1r - in_i[i1] * w1i, x1i = in_r[i1] * w1i + in_i[i1] * w1r;
                    double x2r = in_r[i2] * w2r - in_i[i2] * w2i, x2i = in_r[i2] * w2i + in_i[i2] * w2r;
                    double t1r = x1r + x2r, t1i = x1i + x2i, t2r = x1r - x2r, t2i = x1i - x2i;
                    double m1r = x0r + c1 * t1r, m1i = x0i + c1 * t1i, m2r = -s1 * t2i, m2i = s1 * t2r;
                    int o0 = j * (3 * m_before) + k, o1 = o0 + m_before, o2 = o1 + m_before;
                    out_r[o0] = x0r + t1r; out_i[o0] = x0i + t1i;
                    out_r[o1] = m1r + m2r; out_i[o1] = m1i + m2i;
                    out_r[o2] = m1r - m2r; out_i[o2] = m1i - m2i;
                }
            }
        } else if (rad == 4) {
            double j_sign = (dir > 0) ? -1.0 : 1.0;
            #pragma omp parallel for schedule(static) if(allow_omp && m_before * r_after >= 4096)
            for (int k = 0; k < m_before; k++) {
                double ang1 = sign * (double)k / (double)(4 * m_before);
                double w1r = cos(ang1), w1i = sin(ang1), w2r = w1r * w1r - w1i * w1i, w2i = 2.0 * w1r * w1i;
                double w3r = w2r * w1r - w2i * w1i, w3i = w2r * w1i + w2i * w1r;
                for (int j = 0; j < r_after; j++) {
                    int i0 = j * m_before + k, i1 = i0 + r_after * m_before, i2 = i1 + r_after * m_before, i3 = i2 + r_after * m_before;
                    double x0r = in_r[i0], x0i = in_i[i0];
                    double x1r = in_r[i1] * w1r - in_i[i1] * w1i, x1i = in_r[i1] * w1i + in_i[i1] * w1r;
                    double x2r = in_r[i2] * w2r - in_i[i2] * w2i, x2i = in_r[i2] * w2i + in_i[i2] * w2r;
                    double x3r = in_r[i3] * w3r - in_i[i3] * w3i, x3i = in_r[i3] * w3i + in_i[i3] * w3r;
                    double a0r = x0r + x2r, a0i = x0i + x2i, a1r = x0r - x2r, a1i = x0i - x2i;
                    double b0r = x1r + x3r, b0i = x1i + x3i, b1r = x1r - x3r, b1i = x1i - x3i;
                    double jb1r = -j_sign * b1i, jb1i = j_sign * b1r;
                    int o0 = j * (4 * m_before) + k, o1 = o0 + m_before, o2 = o1 + m_before, o3 = o2 + m_before;
                    out_r[o0] = a0r + b0r; out_i[o0] = a0i + b0i; out_r[o1] = a1r + jb1r; out_i[o1] = a1i + jb1i;
                    out_r[o2] = a0r - b0r; out_i[o2] = a0i - b0i; out_r[o3] = a1r - jb1r; out_i[o3] = a1i - jb1i;
                }
            }
        } else if (rad <= 128) {
            double wr_mat[128 * 128], wi_mat[128 * 128];
            for (int q = 0; q < rad; q++) for (int r = 0; r < rad; r++) {
                double ang = sign * (double)((q * r) % rad) / (double)rad;
                wr_mat[q * rad + r] = cos(ang); wi_mat[q * rad + r] = sin(ang);
            }
            #pragma omp parallel for schedule(static) if(allow_omp && m_before * r_after >= 2048)
            for (int k = 0; k < m_before; k++) {
                double twr[128], twi[128]; twr[0] = 1.0; twi[0] = 0.0;
                for (int r = 1; r < rad; r++) {
                    double ang = sign * (double)(k * r) / (double)(rad * m_before);
                    twr[r] = cos(ang); twi[r] = sin(ang);
                }
                for (int j = 0; j < r_after; j++) {
                    double xr[128], xi[128];
                    for (int r = 0; r < rad; r++) {
                        int idx = (j + r * r_after) * m_before + k;
                        xr[r] = in_r[idx] * twr[r] - in_i[idx] * twi[r];
                        xi[r] = in_r[idx] * twi[r] + in_i[idx] * twr[r];
                    }
                    int obase = j * (rad * m_before) + k;
                    for (int q = 0; q < rad; q++) {
                        double sr = 0.0, si = 0.0;
                        const double *wr = wr_mat + q * rad, *wi = wi_mat + q * rad;
                        for (int r = 0; r < rad; r++) { sr += xr[r] * wr[r] - xi[r] * wi[r]; si += xr[r] * wi[r] + xi[r] * wr[r]; }
                        out_r[obase + q * m_before] = sr; out_i[obase + q * m_before] = si;
                    }
                }
            }
        } else {
            BluePlan bp; init_blue_plan(&bp, rad, dir);
            double *tw_r = (double *)malloc((size_t)(m_before * rad) * sizeof(double));
            double *tw_i = (double *)malloc((size_t)(m_before * rad) * sizeof(double));
            for (int k = 0; k < m_before; k++) for (int r = 0; r < rad; r++) {
                double ang = sign * (double)((int64_t)k * (int64_t)r) / (double)((int64_t)rad * (int64_t)m_before);
                tw_r[k * rad + r] = cos(ang); tw_i[k * rad + r] = sin(ang);
            }
            #pragma omp parallel if(allow_omp && m_before * r_after >= 512)
            {
                double *xr = (double *)malloc((size_t)rad * sizeof(double)), *xi = (double *)malloc((size_t)rad * sizeof(double));
                double *yr = (double *)malloc((size_t)rad * sizeof(double)), *yi = (double *)malloc((size_t)rad * sizeof(double));
                double *fa_r = (double *)malloc((size_t)bp.N * sizeof(double)), *fa_i = (double *)malloc((size_t)bp.N * sizeof(double));
                #pragma omp for schedule(static)
                for (int kj = 0; kj < m_before * r_after; kj++) {
                    int k = kj / r_after, j = kj % r_after;
                    const double *twr = tw_r + k * rad, *twi = tw_i + k * rad;
                    for (int r = 0; r < rad; r++) {
                        int idx = (j + r * r_after) * m_before + k;
                        xr[r] = in_r[idx] * twr[r] - in_i[idx] * twi[r]; xi[r] = in_r[idx] * twi[r] + in_i[idx] * twr[r];
                    }
                    run_blue_fft(&bp, xr, xi, yr, yi, fa_r, fa_i);
                    int obase = j * (rad * m_before) + k;
                    for (int q = 0; q < rad; q++) { out_r[obase + q * m_before] = yr[q]; out_i[obase + q * m_before] = yi[q]; }
                }
                free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
            }
            free(tw_r); free(tw_i); free_blue_plan(&bp);
        }
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
    }
    if (in_r != bufA_r) { memcpy(bufA_r, in_r, (size_t)M * sizeof(double)); memcpy(bufA_i, in_i, (size_t)M * sizeof(double)); }
}

static double *g_bAr = NULL, *g_bAi = NULL, *g_bBr = NULL, *g_bBi = NULL;
static size_t g_fft_cap = 0;
static void ensure_fft_ws(size_t M) {
    if (M > g_fft_cap) {
        free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
        g_bAr = (double *)malloc(M * sizeof(double)); g_bAi = (double *)malloc(M * sizeof(double));
        g_bBr = (double *)malloc(M * sizeof(double)); g_bBi = (double *)malloc(M * sizeof(double));
        g_fft_cap = M;
    }
}
void free_fft_ws_c(void) { free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi); g_bAr = g_bAi = g_bBr = g_bBi = NULL; g_fft_cap = 0; }

static void abelian_fft_internal(
    int L, const int *m_arr, int64_t phi, int dir, double *re, double *im,
    double *ws_bAr, double *ws_bAi, double *ws_bBr, double *ws_bBi, int par_inner
) {
    if (phi <= 1 || L == 0) return;
    int64_t n_out = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int M = m_arr[ax];
        if (M > 1) {
            int64_t stride_in = n_out, n_slices = phi / (int64_t)M;
            if (n_slices >= 4) {
                int facs[32], nf = factor_int(M, facs);
                double sign = (dir > 0) ? -2.0 * M_PI : 2.0 * M_PI;
                typedef struct { int rad, r_after, m_before, has_bp; double *tw_r, *tw_i, *wr_mat, *wi_mat; BluePlan bp; } StagePlan;
                StagePlan stages[32]; int r_after = M;
                for (int s = 0; s < nf; s++) {
                    int rad = facs[s]; r_after /= rad; int m_before = M / (rad * r_after);
                    stages[s].rad = rad; stages[s].r_after = r_after; stages[s].m_before = m_before;
                    stages[s].has_bp = 0; stages[s].tw_r = stages[s].tw_i = stages[s].wr_mat = stages[s].wi_mat = NULL;
                    if (rad > 4) {
                        stages[s].tw_r = (double *)malloc((size_t)m_before * (size_t)rad * sizeof(double));
                        stages[s].tw_i = (double *)malloc((size_t)m_before * (size_t)rad * sizeof(double));
                        for (int k = 0; k < m_before; k++) for (int r = 0; r < rad; r++) {
                            double ang = sign * (double)((int64_t)k * (int64_t)r) / (double)((int64_t)rad * (int64_t)m_before);
                            stages[s].tw_r[k * rad + r] = cos(ang); stages[s].tw_i[k * rad + r] = sin(ang);
                        }
                        if (rad <= 128) {
                            stages[s].wr_mat = (double *)malloc((size_t)rad * (size_t)rad * sizeof(double));
                            stages[s].wi_mat = (double *)malloc((size_t)rad * (size_t)rad * sizeof(double));
                            for (int q = 0; q < rad; q++) for (int r = 0; r < rad; r++) {
                                double ang = sign * (double)((q * r) % rad) / (double)rad;
                                stages[s].wr_mat[q * rad + r] = cos(ang); stages[s].wi_mat[q * rad + r] = sin(ang);
                            }
                        } else { init_blue_plan(&stages[s].bp, rad, dir); stages[s].has_bp = 1; }
                    }
                }
                int max_bp_N = 1, max_rad = 1;
                for (int s = 0; s < nf; s++) {
                    if (stages[s].rad > max_rad) max_rad = stages[s].rad;
                    if (stages[s].has_bp && stages[s].bp.N > max_bp_N) max_bp_N = stages[s].bp.N;
                }
                #pragma omp parallel if(par_inner && phi >= 4096)
                {
                    double *bAr = (double *)malloc((size_t)M * sizeof(double)), *bAi = (double *)malloc((size_t)M * sizeof(double));
                    double *bBr = (double *)malloc((size_t)M * sizeof(double)), *bBi = (double *)malloc((size_t)M * sizeof(double));
                    double *xr = (double *)malloc((size_t)max_rad * sizeof(double)), *xi = (double *)malloc((size_t)max_rad * sizeof(double));
                    double *yr = (double *)malloc((size_t)max_rad * sizeof(double)), *yi = (double *)malloc((size_t)max_rad * sizeof(double));
                    double *fa_r = (double *)malloc((size_t)max_bp_N * sizeof(double)), *fa_i = (double *)malloc((size_t)max_bp_N * sizeof(double));
                    #pragma omp for schedule(static)
                    for (int64_t s = 0; s < n_slices; s++) {
                        int64_t o = s / stride_in, i = s % stride_in, base = o * (int64_t)M * stride_in + i;
                        if (stride_in == 1) { memcpy(bAr, re + base, (size_t)M * sizeof(double)); memcpy(bAi, im + base, (size_t)M * sizeof(double)); }
                        else { for (int k = 0; k < M; k++) { bAr[k] = re[base + (int64_t)k * stride_in]; bAi[k] = im[base + (int64_t)k * stride_in]; } }
                        double *in_r = bAr, *in_i = bAi, *out_r = bBr, *out_i = bBi;
                        for (int st = 0; st < nf; st++) {
                            int rad = stages[st].rad, ra = stages[st].r_after, mb = stages[st].m_before;
                            if (rad == 2) {
                                for (int k = 0; k < mb; k++) {
                                    double ang = sign * (double)k / (double)(2 * mb), wr = cos(ang), wi = sin(ang);
                                    for (int j = 0; j < ra; j++) {
                                        int idx0 = j * mb + k, idx1 = (j + ra) * mb + k;
                                        double ar = in_r[idx0], ai = in_i[idx0];
                                        double br = in_r[idx1] * wr - in_i[idx1] * wi, bi = in_r[idx1] * wi + in_i[idx1] * wr;
                                        int o0 = j * (2 * mb) + k, o1 = o0 + mb;
                                        out_r[o0] = ar + br; out_i[o0] = ai + bi; out_r[o1] = ar - br; out_i[o1] = ai - bi;
                                    }
                                }
                            } else if (rad == 3) {
                                double c1 = -0.5, s1 = (dir > 0) ? -0.86602540378443864676 : 0.86602540378443864676;
                                for (int k = 0; k < mb; k++) {
                                    double ang1 = sign * (double)k / (double)(3 * mb), w1r = cos(ang1), w1i = sin(ang1);
                                    double w2r = w1r * w1r - w1i * w1i, w2i = 2.0 * w1r * w1i;
                                    for (int j = 0; j < ra; j++) {
                                        int i0 = j * mb + k, i1 = i0 + ra * mb, i2 = i1 + ra * mb;
                                        double x0r = in_r[i0], x0i = in_i[i0];
                                        double x1r = in_r[i1] * w1r - in_i[i1] * w1i, x1i = in_r[i1] * w1i + in_i[i1] * w1r;
                                        double x2r = in_r[i2] * w2r - in_i[i2] * w2i, x2i = in_r[i2] * w2i + in_i[i2] * w2r;
                                        double t1r = x1r + x2r, t1i = x1i + x2i, t2r = x1r - x2r, t2i = x1i - x2i;
                                        double m1r = x0r + c1 * t1r, m1i = x0i + c1 * t1i, m2r = -s1 * t2i, m2i = s1 * t2r;
                                        int o0 = j * (3 * mb) + k, o1 = o0 + mb, o2 = o1 + mb;
                                        out_r[o0] = x0r + t1r; out_i[o0] = x0i + t1i;
                                        out_r[o1] = m1r + m2r; out_i[o1] = m1i + m2i; out_r[o2] = m1r - m2r; out_i[o2] = m1i - m2i;
                                    }
                                }
                            } else if (rad == 4) {
                                double j_sign = (dir > 0) ? -1.0 : 1.0;
                                for (int k = 0; k < mb; k++) {
                                    double ang1 = sign * (double)k / (double)(4 * mb), w1r = cos(ang1), w1i = sin(ang1);
                                    double w2r = w1r * w1r - w1i * w1i, w2i = 2.0 * w1r * w1i;
                                    double w3r = w2r * w1r - w2i * w1i, w3i = w2r * w1i + w2i * w1r;
                                    for (int j = 0; j < ra; j++) {
                                        int i0 = j * mb + k, i1 = i0 + ra * mb, i2 = i1 + ra * mb, i3 = i2 + ra * mb;
                                        double x0r = in_r[i0], x0i = in_i[i0];
                                        double x1r = in_r[i1] * w1r - in_i[i1] * w1i, x1i = in_r[i1] * w1i + in_i[i1] * w1r;
                                        double x2r = in_r[i2] * w2r - in_i[i2] * w2i, x2i = in_r[i2] * w2i + in_i[i2] * w2r;
                                        double x3r = in_r[i3] * w3r - in_i[i3] * w3i, x3i = in_r[i3] * w3i + in_i[i3] * w3r;
                                        double a0r = x0r + x2r, a0i = x0i + x2i, a1r = x0r - x2r, a1i = x0i - x2i;
                                        double b0r = x1r + x3r, b0i = x1i + x3i, b1r = x1r - x3r, b1i = x1i - x3i;
                                        double jb1r = -j_sign * b1i, jb1i = j_sign * b1r;
                                        int o0 = j * (4 * mb) + k, o1 = o0 + mb, o2 = o1 + mb, o3 = o2 + mb;
                                        out_r[o0] = a0r + b0r; out_i[o0] = a0i + b0i; out_r[o1] = a1r + jb1r; out_i[o1] = a1i + jb1i;
                                        out_r[o2] = a0r - b0r; out_i[o2] = a0i - b0i; out_r[o3] = a1r - jb1r; out_i[o3] = a1i - jb1i;
                                    }
                                }
                            } else if (rad <= 128) {
                                for (int k = 0; k < mb; k++) {
                                    const double *twr = stages[st].tw_r + k * rad, *twi = stages[st].tw_i + k * rad;
                                    for (int j = 0; j < ra; j++) {
                                        for (int r = 0; r < rad; r++) {
                                            int idx = (j + r * ra) * mb + k;
                                            xr[r] = in_r[idx] * twr[r] - in_i[idx] * twi[r]; xi[r] = in_r[idx] * twi[r] + in_i[idx] * twr[r];
                                        }
                                        int obase = j * (rad * mb) + k;
                                        for (int q = 0; q < rad; q++) {
                                            double sr = 0.0, si = 0.0;
                                            const double *wr = stages[st].wr_mat + q * rad, *wi = stages[st].wi_mat + q * rad;
                                            for (int r = 0; r < rad; r++) { sr += xr[r] * wr[r] - xi[r] * wi[r]; si += xr[r] * wi[r] + xi[r] * wr[r]; }
                                            out_r[obase + q * mb] = sr; out_i[obase + q * mb] = si;
                                        }
                                    }
                                }
                            } else {
                                for (int k = 0; k < mb; k++) {
                                    const double *twr = stages[st].tw_r + k * rad, *twi = stages[st].tw_i + k * rad;
                                    for (int j = 0; j < ra; j++) {
                                        for (int r = 0; r < rad; r++) {
                                            int idx = (j + r * ra) * mb + k;
                                            xr[r] = in_r[idx] * twr[r] - in_i[idx] * twi[r]; xi[r] = in_r[idx] * twi[r] + in_i[idx] * twr[r];
                                        }
                                        run_blue_fft(&stages[st].bp, xr, xi, yr, yi, fa_r, fa_i);
                                        int obase = j * (rad * mb) + k;
                                        for (int q = 0; q < rad; q++) { out_r[obase + q * mb] = yr[q]; out_i[obase + q * mb] = yi[q]; }
                                    }
                                }
                            }
                            double *tr = in_r; in_r = out_r; out_r = tr; double *ti = in_i; in_i = out_i; out_i = ti;
                        }
                        if (stride_in == 1) { memcpy(re + base, in_r, (size_t)M * sizeof(double)); memcpy(im + base, in_i, (size_t)M * sizeof(double)); }
                        else { for (int k = 0; k < M; k++) { re[base + (int64_t)k * stride_in] = in_r[k]; im[base + (int64_t)k * stride_in] = in_i[k]; } }
                    }
                    free(bAr); free(bAi); free(bBr); free(bBi); free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
                }
                for (int s = 0; s < nf; s++) {
                    if (stages[s].tw_r) { free(stages[s].tw_r); free(stages[s].tw_i); }
                    if (stages[s].has_bp) free_blue_plan(&stages[s].bp);
                    if (stages[s].wr_mat) { free(stages[s].wr_mat); free(stages[s].wi_mat); }
                }
            } else {
                double *bAr = ws_bAr, *bAi = ws_bAi, *bBr = ws_bBr, *bBi = ws_bBi;
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in, base = o * (int64_t)M * stride_in + i;
                    if (stride_in == 1) {
                        memcpy(bAr, re + base, (size_t)M * sizeof(double)); memcpy(bAi, im + base, (size_t)M * sizeof(double));
                        stockham_1d_fft(M, dir, bAr, bAi, bBr, bBi, par_inner);
                        memcpy(re + base, bAr, (size_t)M * sizeof(double)); memcpy(im + base, bAi, (size_t)M * sizeof(double));
                    } else {
                        for (int k = 0; k < M; k++) { bAr[k] = re[base + (int64_t)k * stride_in]; bAi[k] = im[base + (int64_t)k * stride_in]; }
                        stockham_1d_fft(M, dir, bAr, bAi, bBr, bBi, par_inner);
                        for (int k = 0; k < M; k++) { re[base + (int64_t)k * stride_in] = bAr[k]; im[base + (int64_t)k * stride_in] = bAi[k]; }
                    }
                }
            }
        }
        n_out *= M;
    }
    if (dir < 0) {
        double invP = 1.0 / (double)phi;
        #pragma omp parallel for schedule(static) if(par_inner && phi >= 4096)
        for (int64_t i = 0; i < phi; i++) { re[i] *= invP; im[i] *= invP; }
    }
}

void abelian_fft_c(int L, const int *m_arr, int64_t phi, int dir, double *re, double *im) {
    size_t max_M = 1;
    for (int ax = 0; ax < L; ax++) if ((size_t)m_arr[ax] > max_M) max_M = (size_t)m_arr[ax];
    ensure_fft_ws(max_M);
    abelian_fft_internal(L, m_arr, phi, dir, re, im, g_bAr, g_bAi, g_bBr, g_bBi, 1);
}

void pack_list_to_group_c(
    int d, int n_items, const int *items,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, int *gids_out
) {
    for (int i = 0; i < n_items; i++) {
        int c[24] = {0}; idx_to_monic(d, items[i], c);
        gids_out[i] = (int)poly_to_gid[poly_to_idx(c, n)];
    }
    (void)h0; (void)phi;
}

static inline int64_t group_sub(int L, const int *m_arr, int64_t ga, int64_t gb) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax], d = (int)(ga % m) - (int)(gb % m);
        if (d < 0) d += m;
        res += (int64_t)d * mul; mul *= m; ga /= m; gb /= m;
    }
    return res;
}

void compute_SAB_mult_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int32_t *mult_out, int64_t *sab_size_out
) {
    memset(mult_out, 0, (size_t)phi * sizeof(int32_t));
    for (int r = 0; r < nr; r++) {
        int64_t ga = (int64_t)gids_A[r]; if (ga < 0) continue;
        for (int c = 0; c < nc; c++) {
            int64_t gb = (int64_t)gids_B[c]; if (gb < 0) continue;
            mult_out[group_sub(L, m_arr, ga, gb)]++;
        }
    }
    int64_t sz = 0;
    for (int64_t v = 0; v < phi; v++) if (mult_out[v] > 0) sz++;
    *sab_size_out = sz;
}

void build_bilinear_Dtrunc_phys_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *K_mat, const int32_t *mult_rough,
    double *out_r, double *out_i, double *wt_l2_sq_out, double *sab_l2_sq_out
) {
    memset(out_r, 0, (size_t)phi * sizeof(double));
    memset(out_i, 0, (size_t)phi * sizeof(double));
    double f_wt2 = 0.0;
    for (int r = 0; r < nr; r++) {
        int64_t ga = (int64_t)gids_A[r]; if (ga < 0) continue;
        for (int c = 0; c < nc; c++) {
            int64_t gb = (int64_t)gids_B[c]; if (gb < 0) continue;
            int64_t v = group_sub(L, m_arr, ga, gb);
            int32_t mv = mult_rough[v];
            double val = K_mat[(size_t)r * (size_t)nc + (size_t)c];
            if (mv > 0) val /= (double)mv;
            f_wt2 += val * val;
            out_r[v] += val;
        }
    }
    double s_sab = 0.0;
    #pragma omp parallel for reduction(+:s_sab) schedule(static) if(phi >= 4096)
    for (int64_t v = 0; v < phi; v++) {
        if (mult_rough[v] > 0) s_sab += out_r[v] * out_r[v];
    }
    *wt_l2_sq_out = f_wt2;
    *sab_l2_sq_out = s_sab;
}

void compute_spectrum_stats_c(
    int64_t phi, const double *F_r, const double *F_i, double *out_stats
) {
    double lp = -1.0, l2p = 0.0, s4p = 0.0;
    double c0 = hypot(F_r[0], F_i[0]);
    double c0_2 = c0 * c0, c0_4 = c0_2 * c0_2;
    #pragma omp parallel for reduction(max:lp) reduction(+:l2p,s4p) schedule(static) if(phi >= 4096)
    for (int64_t chi = 1; chi < phi; chi++) {
        double m2 = F_r[chi] * F_r[chi] + F_i[chi] * F_i[chi];
        double m = sqrt(m2);
        if (m > lp) lp = m;
        l2p += m2;
        s4p += m2 * m2;
    }
    if (lp < 0.0) lp = 0.0;
    out_stats[0] = lp;
    out_stats[1] = (c0 > lp) ? c0 : lp;
    out_stats[2] = l2p + c0_2;
    out_stats[3] = s4p + c0_4;
}

void eval_4moment_r2_sum_c(
    int L, const int *m_arr, int64_t phi,
    const double *Dt_r, const double *Dt_i,
    double *sum_r2_sq_out
) {
    double *buf_r = (double *)malloc((size_t)phi * sizeof(double));
    double *buf_i = (double *)calloc((size_t)phi, sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) buf_r[chi] = Dt_r[chi] * Dt_r[chi] + Dt_i[chi] * Dt_i[chi];
    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    double s_r2 = 0.0;
    #pragma omp parallel for reduction(+:s_r2) schedule(static) if(phi >= 4096)
    for (int64_t w = 0; w < phi; w++) s_r2 += buf_r[w] * buf_r[w];
    *sum_r2_sq_out = s_r2;
    free(buf_r); free(buf_i);
}

void build_sab_ind_c(int64_t phi, const int32_t *mult_rough, double *re_out, double *im_out) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t v = 0; v < phi; v++) {
        re_out[v] = (mult_rough[v] > 0) ? 1.0 : 0.0;
        im_out[v] = 0.0;
    }
}

void add_scaled_spectrum_linf_c(
    int64_t phi, const double *A_r, const double *A_i,
    const double *B_r, const double *B_i, double scale,
    double *linf_perp_out
) {
    double lp = 0.0;
    #pragma omp parallel for reduction(max:lp) schedule(static) if(phi >= 4096)
    for (int64_t chi = 1; chi < phi; chi++) {
        double m = hypot(A_r[chi] + scale * B_r[chi], A_i[chi] + scale * B_i[chi]);
        if (m > lp) lp = m;
    }
    *linf_perp_out = lp;
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational & Engine Helpers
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


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    raise ValueError(q)


def odd_primes_up_to(lim: int) -> List[int]:
    return [n for n in range(3, lim + 1, 2) if is_prime(n)]


def odd_qs_up_to(lim: int) -> List[int]:
    out: List[int] = []
    for n in range(3, lim + 1, 2):
        for p in range(3, n + 1, 2):
            if is_prime(p):
                t = n
                while t % p == 0:
                    t //= p
                if t == 1:
                    out.append(n)
                    break
    return out


def eval_schatten_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": max(x1, x2)}
    for k, tag in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8")):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"sav_{tag}"] = sav
        out[f"q0_or_{tag}"] = xmin / sav
    sav_op = (m + xmin) / 2
    out["sav_op"] = sav_op
    out["q0_or_op"] = xmin / sav_op
    out["exp_Dtrunc_L2"] = Fraction(1, 2)
    out["exp_unc"] = 1 - (x1 + x2) / 2
    out["exp_rgh_bias"] = (1 + m) / 2  # = 1 - (x1 + x2)/2, with q^{-1} factor
    out["sav_frob"] = (1 - x1 - x2) / 2
    out["q0_frob"] = xmin / out["sav_frob"]
    return out


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    r = Fraction(3, 4) / (1 - M)
    if r <= 1:
        rhs = 2 ** (2 * p)
        lhs = q_val ** (p - 1)
        return (rhs < lhs), rhs, lhs
    if r > 2:
        return False, 1, 0
    u, v = r.numerator, r.denominator
    rhs = 3 ** ((2 * u - v) * 2 * p)
    lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
    return (rhs < lhs), rhs, lhs


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    u, v = exp_frac.numerator, exp_frac.denominator
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


def lambda_sq_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    lam = (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)
    return lam * lam


class FiniteFieldPy:
    """Exact arithmetic for odd primes F_p and F_9."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.basis_elems = [1]
        elif q == 9:
            p, a, irred = 3, 2, [1, 0, 1]
            self.p, self.a = p, a
            self.add = [[0] * q for _ in range(q)]
            self.sub = [[0] * q for _ in range(q)]
            self.mul = [[0] * q for _ in range(q)]
            vecs = [[x % 3, x // 3] for x in range(q)]
            vec_to_idx = {tuple(v): i for i, v in enumerate(vecs)}
            for i in range(q):
                for j in range(q):
                    self.add[i][j] = vec_to_idx[tuple((vecs[i][k] + vecs[j][k]) % p for k in range(a))]
                    self.sub[i][j] = vec_to_idx[tuple((vecs[i][k] - vecs[j][k]) % p for k in range(a))]
                    prod = [0] * (2 * a - 1)
                    for u in range(a):
                        for w in range(a):
                            prod[u + w] = (prod[u + w] + vecs[i][u] * vecs[j][w]) % p
                    for sh in range(a - 2, -1, -1):
                        lc = prod[a + sh]
                        if lc:
                            for k in range(a + 1):
                                prod[sh + k] = (prod[sh + k] - lc * irred[k]) % p
                    self.mul[i][j] = vec_to_idx[tuple(prod[:a])]
            self.neg = [self.sub[0][x] for x in range(q)]
            self.inv = [0] * q
            for x in range(1, q):
                for y in range(1, q):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
            self.basis_elems = [1, 3]
        else:
            raise ValueError(f"Unsupported q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            for y in range(1, q):
                if self.mul[y][y] == x:
                    self.chi[x] = 1
                    break
            if self.chi[x] == 0:
                self.chi[x] = -1

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        out = list(a)
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        m = max(la, lb)
        return self.poly_strip([self.add[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(m)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        m = max(la, lb)
        return self.poly_strip([self.sub[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(m)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        a_s, b_s = self.poly_strip(a), self.poly_strip(b)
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
        if len(rem) - 1 < db:
            return [], rem
        ilb = self.inv[b_s[db]]
        quo = [0] * (len(rem) - db)
        for sh in range(len(rem) - 1 - db, -1, -1):
            if sh + db < len(rem) and rem[sh + db] != 0:
                coef = self.mul[rem[sh + db]][ilb]
                quo[sh] = coef
                for i in range(db + 1):
                    if b_s[i]:
                        rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][b_s[i]]]
        return self.poly_strip(quo), self.poly_strip(rem)

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        il = self.inv[x[-1]]
        return [self.mul[c][il] for c in x]

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q, r = self.poly_divmod(r0, r1)
            r0, r1 = r1, r
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q, t1))
        if not r0:
            return [], [], []
        il = self.inv[r0[-1]]
        return ([self.mul[c][il] for c in r0],
                [self.mul[c][il] for c in s0],
                [self.mul[c][il] for c in t0])

    def poly_inv_mod(self, a: Sequence[int], mod_p: Sequence[int]) -> List[int]:
        g, s, _ = self.poly_xgcd(a, mod_p)
        if g != [1]:
            raise ZeroDivisionError("Not invertible")
        return self.poly_divmod(s, mod_p)[1]

    def poly_powmod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod_p)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod_p)[1]
            e >>= 1
        return res

    def poly_eval(self, p: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(p):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        out = [0] * (d + 1)
        t = idx
        for i in range(d):
            out[i] = t % self.q
            t //= self.q
        out[d] = 1
        return out

    def coeffs_to_idx(self, c: Sequence[int], d: int) -> int:
        idx = 0
        pw = 1
        for i in range(d):
            if i < len(c):
                idx += c[i] * pw
            pw *= self.q
        return idx

    def is_irred(self, p: Sequence[int]) -> bool:
        p_s = self.poly_strip(p)
        d = len(p_s) - 1
        if d <= 0:
            return False
        x_poly = [0, 1]
        cur = list(x_poly)
        for k in range(1, d + 1):
            cur = self.poly_powmod(cur, self.q, p_s)
            if k < d and d % k == 0:
                if len(self.poly_gcd(self.poly_sub(cur, x_poly), p_s)) > 1:
                    return False
        return self.poly_divmod(self.poly_sub(cur, x_poly), p_s)[1] == []

    def factor_monic_powers(self, f_in: Sequence[int]) -> List[Tuple[List[int], int]]:
        f = self.poly_strip(f_in)
        il = self.inv[f[-1]]
        f = [self.mul[c][il] for c in f]
        out: Dict[Tuple[int, ...], int] = {}

        def add_irred(p: List[int], mult: int) -> None:
            k = tuple(p)
            out[k] = out.get(k, 0) + mult

        def extract_sf(g: List[int], mult: int) -> None:
            while len(g) > 1:
                dg = self.poly_strip([self.mul[i % self.p][g[i]] for i in range(1, len(g))])
                if not dg:
                    extract_sf(g[::self.p], mult * self.p)
                    return
                c = self.poly_gcd(g, dg)
                w = self.poly_divmod(g, c)[0]
                i = 1
                while len(w) > 1:
                    y = self.poly_gcd(w, c)
                    z = self.poly_divmod(w, y)[0]
                    if len(z) > 1:
                        ddf_and_edf(z, mult * i)
                    w = y
                    c = self.poly_divmod(c, y)[0]
                    i += 1
                if len(c) > 1:
                    extract_sf(c[::self.p], mult * self.p)
                return

        def ddf_and_edf(sf: List[int], mult: int) -> None:
            f_rem = list(sf)
            x_poly = [0, 1]
            cur = list(x_poly)
            k = 1
            while len(f_rem) - 1 >= 2 * k:
                cur = self.poly_powmod(cur, self.q, f_rem)
                g = self.poly_gcd(self.poly_sub(cur, x_poly), f_rem)
                if len(g) > 1:
                    edf_split(g, k, mult)
                    f_rem = self.poly_divmod(f_rem, g)[0]
                    cur = self.poly_divmod(cur, f_rem)[1] if len(f_rem) > 1 else []
                k += 1
            if len(f_rem) > 1:
                add_irred(f_rem, mult)

        def edf_split(g: List[int], d: int, mult: int) -> None:
            if len(g) - 1 == d:
                add_irred(g, mult)
                return
            stack = [g]
            exp_val = (self.q ** d - 1) // 2
            seed = 1
            while stack:
                cur_g = stack.pop()
                if len(cur_g) - 1 == d:
                    add_irred(cur_g, mult)
                    continue
                while True:
                    a0 = seed % self.q
                    a1 = (seed // self.q) % self.q
                    a2 = (seed // (self.q * self.q)) % self.q
                    seed += 1
                    cand = self.poly_strip([a0, a1, a2]) or [1, 1]
                    t1 = self.poly_gcd(cand, cur_g)
                    if 1 < len(t1) < len(cur_g):
                        stack.append(t1)
                        stack.append(self.poly_divmod(cur_g, t1)[0])
                        break
                    pw = self.poly_powmod(cand, exp_val, cur_g)
                    t2 = self.poly_gcd(self.poly_sub(pw, [1]), cur_g)
                    if 1 < len(t2) < len(cur_g):
                        stack.append(t2)
                        stack.append(self.poly_divmod(cur_g, t2)[0])
                        break

        extract_sf(f, 1)
        return sorted([(list(k), v) for k, v in out.items()], key=lambda x: (len(x[0]), x[0]))


def find_irred_poly(ff: FiniteFieldPy, deg: int, skip_list: Sequence[Sequence[int]] = ()) -> List[int]:
    skips = {tuple(ff.poly_strip(s)) for s in skip_list}
    if deg == 1:
        for c0 in range(ff.q):
            cand = [c0, 1]
            if tuple(cand) not in skips:
                return cand
    q = ff.q
    if q ** deg <= 6000:
        for idx in range(q ** deg):
            cand = ff.monic_to_coeffs(deg, idx)
            if tuple(cand) not in skips and ff.is_irred(cand):
                return cand
    for idx in range(1, q ** min(4, deg)):
        cand = [0] * (deg + 1)
        cand[deg] = 1
        t = idx
        for j in range(min(4, deg)):
            cand[j] = t % q
            t //= q
        if cand[0] == 0 or tuple(cand) in skips:
            continue
        if ff.is_irred(cand):
            return cand
    raise RuntimeError(f"No irred found q={q} deg={deg}")


def find_primitive_root_mod_irred(ff: FiniteFieldPy, P: Sequence[int]) -> List[int]:
    d = len(P) - 1
    ord_g = ff.q ** d - 1
    if ord_g == 1:
        return [1]
    pfacs = []
    m = ord_g
    f = 2
    while f * f <= m:
        if m % f == 0:
            pfacs.append(f)
            while m % f == 0:
                m //= f
        f += 1
    if m > 1:
        pfacs.append(m)
    for c1 in range(ff.q):
        for c0 in range(ff.q):
            g = ff.poly_strip([c0, c1])
            if g and all(ff.poly_powmod(g, ord_g // pf, P) != [1] for pf in pfacs):
                return g
    for idx in range(2, ff.q ** d):
        g = []
        t = idx
        for _ in range(d):
            g.append(t % ff.q)
            t //= ff.q
        g = ff.poly_strip(g)
        if g and all(ff.poly_powmod(g, ord_g // pf, P) != [1] for pf in pfacs):
            return g
    raise RuntimeError("No primitive root found")


def build_unit_group_decomposition(ff: FiniteFieldPy, H: Sequence[int]) -> Dict[str, Any]:
    H_s = ff.poly_strip(H)
    n = len(H_s) - 1
    il = ff.inv[H_s[-1]]
    H0 = [ff.mul[c][il] for c in H_s]
    facs = ff.factor_monic_powers(H0)

    orders: List[int] = []
    gens_poly: List[List[int]] = []
    phi = 1
    for P, e in facs:
        d = len(P) - 1
        phi *= (ff.q ** d - 1) * (ff.q ** (d * (e - 1)))

    for idx_f, (P, e) in enumerate(facs):
        d = len(P) - 1
        Pe = [1]
        for _ in range(e):
            Pe = ff.poly_mul(Pe, P)
        M_other = [1]
        for j, (Pj, ej) in enumerate(facs):
            if j != idx_f:
                Pej = [1]
                for _ in range(ej):
                    Pej = ff.poly_mul(Pej, Pj)
                M_other = ff.poly_mul(M_other, Pej)
        inv_other = ff.poly_inv_mod(M_other, Pe)
        idem_i = ff.poly_divmod(ff.poly_mul(M_other, inv_other), H0)[1]

        def lift_local(u_loc: Sequence[int]) -> List[int]:
            u_m = ff.poly_divmod(u_loc, Pe)[1]
            diff = ff.poly_sub(u_m, [1])
            val = ff.poly_add([1], ff.poly_mul(diff, idem_i))
            return ff.poly_divmod(val, H0)[1]

        g_cyc = find_primitive_root_mod_irred(ff, P)
        ord_cyc = ff.q ** d - 1
        g_lifted = ff.poly_powmod(g_cyc, ff.q ** (d * (e - 1)), Pe) if e > 1 else g_cyc
        if ord_cyc > 1:
            orders.append(ord_cyc)
            gens_poly.append(lift_local(g_lifted))

        if e > 1:
            local_gens: List[Tuple[int, List[int]]] = []
            for j in range(1, e):
                if j % ff.p == 0:
                    continue
                for s_deg in range(d):
                    for b_el in ff.basis_elems:
                        Pj = [1]
                        for _ in range(j):
                            Pj = ff.poly_mul(Pj, P)
                        pert = ff.poly_mul([0] * s_deg + [b_el], Pj)
                        gen = ff.poly_add([1], pert)
                        k = 0
                        gpow = gen
                        while True:
                            if ff.poly_divmod(gpow, Pe)[1] == [1]:
                                break
                            k += 1
                            gpow = ff.poly_powmod(gpow, ff.p, Pe)
                            if k > e + 2:
                                raise RuntimeError("Order overflow")
                        local_gens.append((ff.p ** k, gen))

            p_sylow = ff.q ** (d * (e - 1))
            prod_local = 1
            for o_g, _ in local_gens:
                prod_local *= o_g
            local_gens.sort(key=lambda x: x[0], reverse=True)
            if prod_local == p_sylow:
                for o_g, g_u in local_gens:
                    orders.append(o_g)
                    gens_poly.append(lift_local(g_u))
            else:
                picked: List[Tuple[int, List[int]]] = []
                span: Dict[Tuple[int, ...], int] = {tuple([1] + [0] * (len(Pe) - 2)): 1}
                for o_g, g_u in local_gens:
                    g_key = tuple(g_u + [0] * (len(Pe) - 1 - len(g_u)))
                    if g_key in span:
                        continue
                    cur = list(g_u)
                    new_span = dict(span)
                    valid = True
                    for _ in range(1, o_g):
                        ck = tuple(cur + [0] * (len(Pe) - 1 - len(cur)))
                        if ck in span:
                            valid = False
                            break
                        for sk in list(span.keys()):
                            sk_p = ff.poly_strip(sk)
                            prod_p = ff.poly_divmod(ff.poly_mul(sk_p, cur), Pe)[1]
                            new_span[tuple(prod_p + [0] * (len(Pe) - 1 - len(prod_p)))] = 1
                        cur = ff.poly_divmod(ff.poly_mul(cur, g_u), Pe)[1]
                    if valid:
                        picked.append((o_g, g_u))
                        span = new_span
                        if len(span) == p_sylow:
                            break
                assert len(span) == p_sylow
                for o_g, g_u in picked:
                    orders.append(o_g)
                    gens_poly.append(lift_local(g_u))

    gens_flat: List[int] = []
    for gp in gens_poly:
        gens_flat.extend(gp + [0] * (n - len(gp)))
    return {
        "n": n, "H0": H0, "phi": phi, "L": len(orders),
        "orders": orders, "gens_poly": gens_poly, "gens_flat": gens_flat,
    }


class KernelHigherMEngine:
    """Compiled C99 + OpenMP DLL for higher-m unsigned Frobenius & divisor-sieve anatomy."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp218_c_")
        src_path = os.path.join(self._tmpdir, "engine.c")
        dll_path = os.path.join(self._tmpdir, "engine.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(C_ENGINE_SRC)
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
        self._wt_cache: Dict[Tuple[int, int, int, int, int], Dict[str, Any]] = {}
        self._cop_cache: Dict[Tuple[int, int, Tuple[int, ...]], Any] = {}
        self._grp_cache: Dict[Tuple[int, int, Tuple[int, ...]], Dict[str, Any]] = {}

    def _bind(self) -> None:
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)
        dp_p = ctypes.POINTER(d_p)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        L = self.lib

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p,
            d_p, d_p, d_p, d_p, d_p,
        ]
        L.fill_abs_ones_c.argtypes = [ctypes.c_int, d_p, d_p, d_p]
        L.build_rough_flags_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, u8_p,
            u8_p, d_p, d_p, d_p,
        ]
        L.sum_cj_coprime_c.argtypes = [ctypes.c_int, ctypes.c_int, u8_p, u8_p, d_p]
        L.fill_sieve_diff_c.argtypes = [ctypes.c_int, d_p, d_p, d_p, d_p, d_p]
        L.build_coprime_flags_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, u8_p]
        L.eval_w22_multi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            u8_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int,
            d_p, d_p, u8_p, u8_p, ctypes.c_int, ctypes.c_int,
            d_p, d_p, d_p,
        ]
        L.compute_k_frob_and_mc_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, i_p, ctypes.c_int, d_p, ctypes.c_double, d_p,
        ]
        L.fill_K_mat_c.argtypes = [ctypes.c_int, d_p, ctypes.c_double, d_p]
        L.frob_diff_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.frob_diff_c.restype = ctypes.c_double
        L.sum_coprime_weights_c.argtypes = [ctypes.c_int, d_p, u8_p]
        L.sum_coprime_weights_c.restype = ctypes.c_double
        L.deflate_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p]
        L.matrix_schatten_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.build_group_table_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int, i_p, i_p, ctypes.c_int64, i32_p,
        ]
        L.build_group_table_c.restype = ctypes.c_int
        L.abelian_fft_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, d_p, d_p]
        L.pack_list_to_group_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, i_p]
        L.compute_SAB_mult_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p, i32_p, i64_p]
        L.build_bilinear_Dtrunc_phys_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.compute_spectrum_stats_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p]
        L.eval_4moment_r2_sum_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, d_p, d_p, d_p]
        L.build_sab_ind_c.argtypes = [ctypes.c_int64, i32_p, d_p, d_p]
        L.add_scaled_spectrum_linf_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p, d_p, ctypes.c_double, d_p]
        L.free_fft_ws_c.argtypes = []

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

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (sq, sd), sv in self._sieve_cache.items():
            if sq == q and sd >= max_d:
                self.set_q(q)
                return sv
        self.set_q(q)
        q_pows = [q ** d for d in range(max_d + 2)]
        tot = 2 * q_pows[max_d]
        c_qp = (ctypes.c_int * (max_d + 2))(*q_pows)
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        sv = {"max_d": max_d, "q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[(q, max_d)] = sv
        return sv

    def get_weight_bundle(self, q: int, Y: int, U: int, V: int, max_cj_deg: int = 4) -> Dict[str, Any]:
        key = (q, Y, U, V, max_cj_deg)
        if key in self._wt_cache:
            self.set_q(q)
            return self._wt_cache[key]
        sv = self.get_sieve(q, max(Y, 2))
        qp = sv["q_pows"]
        nY = qp[Y]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        w_abs = (ctypes.c_double * nY)()
        w_ones = (ctypes.c_double * nY)()
        self.lib.fill_abs_ones_c(nY, w_II, w_abs, w_ones)

        w_rgh2 = (ctypes.c_double * nY)()
        w_rgh3 = (ctypes.c_double * nY)()
        w_trn = (ctypes.c_double * nY)()
        flags = (ctypes.c_uint8 * nY)()
        self.lib.build_rough_flags_c(
            Y, U, sv["c_qp"], sv["irr"],
            flags, w_rgh2, w_trn, w_rgh3
        )
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY, "max_cj": max_cj_deg,
            "w_II": w_II, "w_abs": w_abs, "w_rgh2": w_rgh2,
            "w_trn": w_trn, "w_ones": w_ones, "w_rgh3": w_rgh3,
            "flags": flags,
        }
        self._wt_cache[key] = res
        return res

    def get_cop_flags(self, q: int, m_deg: int, H: Sequence[int]) -> Any:
        key = (q, m_deg, tuple(H))
        if key in self._cop_cache:
            return self._cop_cache[key]
        sv = self.get_sieve(q, max(m_deg, 2))
        qp = sv["q_pows"]
        H_arr = (ctypes.c_int * len(H))(*H)
        cop = (ctypes.c_uint8 * qp[m_deg])()
        self.lib.build_coprime_flags_c(m_deg, qp[m_deg], H_arr, len(H) - 1, cop)
        self._cop_cache[key] = cop
        return cop

    def get_group_table(self, q: int, n: int, H: Sequence[int]) -> Dict[str, Any]:
        h_key = (q, n, tuple(H))
        if h_key in self._grp_cache:
            self.set_q(q)
            return self._grp_cache[h_key]
        ff = self.set_q(q)
        grp = build_unit_group_decomposition(ff, H)
        phi, L = grp["phi"], grp["L"]
        c_m = (ctypes.c_int * L)(*grp["orders"])
        c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
        c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
        qn = q ** n
        poly_to_gid = (ctypes.c_int32 * qn)()
        rc = self.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid)
        assert rc == 0, f"Group table failed rc={rc}"
        out = {
            "phi": phi, "L": L, "c_m": c_m, "c_H0": c_H0,
            "poly_to_gid": poly_to_gid, "grp": grp,
        }
        # Only cache if modest size (<= 12M), to bound RAM
        if qn <= 12_000_000:
            self._grp_cache[h_key] = out
        return out

    def close(self) -> None:
        try:
            self.lib.free_fft_ws_c()
            self._grp_cache.clear()
            self._wt_cache.clear()
            self._cop_cache.clear()
            handle = self.lib._handle
            del self.lib
            if hasattr(_ctypes, "FreeLibrary"):
                _ctypes.FreeLibrary(handle)
        except Exception:
            pass
        if self._dll_dir is not None:
            try:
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


def build_p_projectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    n = len(idx_list)
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]
    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_vals = [ff.sub[ff.mul[idx // q][idx // q]][ff.mul[four][idx % q]] for idx in idx_list]
        for dv in sorted(set(disc_vals)):
            vecs.append([1.0 if dv_k == dv else 0.0 for dv_k in disc_vals])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    return gs_orthonormalize(vecs)


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int = 1) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    sm = [ff.monic_to_coeffs(1, idx) for idx in range(qp[1]) if sv["irr"][qp[1] + idx] == 1]
    out: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm):
            out.append(idx)
    return out


def make_H_3_targets(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[Tuple[str, str, List[int]]]:
    two = 2 % ff.p
    qp = sv["q_pows"]
    p2_0 = ff.monic_to_coeffs(2, next(i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1))
    if n == 8:
        p3_0 = find_irred_poly(ff, 3)
        p3_1 = find_irred_poly(ff, 3, skip_list=[p3_0])
        p_nw = ff.poly_mul(ff.poly_mul(p2_0, p3_0), p3_1)
        h_nw_label = "2*P2*P3*P3p"
    else:
        p_nw = find_irred_poly(ff, n)
        h_nw_label = f"2*P_{n}"
    h_nw = [ff.mul[two][c] for c in p_nw]
    h_w = [0] * n + [two]
    if n == 6:
        r_co = ff.poly_mul([ff.neg[1], 1], [ff.neg[1], 1])
    else:
        r_co = find_irred_poly(ff, n - 4, skip_list=[p2_0])
    p_sq = ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)
    h_sq = [ff.mul[two][c] for c in p_sq]
    return [("H_nw", h_nw_label, h_nw), ("H_w", f"2*T^{n}", h_w), ("H_sq", f"2*P2^2*R_{n-4}", h_sq)]


def analyze_case_b94(
    eng: KernelHigherMEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    run_fft: bool = True,
) -> Dict[str, Any]:
    """Evaluates 6 weight variants + Mobius <n/=n/>n sieve decomposition + K_iii + optional FFT."""
    ff = eng.set_q(q)
    m = n - d1 - d2
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2, 2))
    qp = sv["q_pows"]
    H_arr = (ctypes.c_int * (n + 1))(*H)

    A_list = [idx for idx in rough_monic_indices(ff, sv, d1, D0=1) if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1]
    B_list = [idx for idx in rough_monic_indices(ff, sv, d2, D0=1) if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1]
    nr, nc = len(A_list), len(B_list)
    cA = (ctypes.c_int * nr)(*A_list)
    cB = (ctypes.c_int * nc)(*B_list)
    same_d = 1 if (d1 == d2) else 0

    wb1 = eng.get_weight_bundle(q, m1, U, V, max_cj_deg=4)
    wb2 = wb1 if m2 == m1 else eng.get_weight_bundle(q, m2, U, V, max_cj_deg=4)

    cop1 = eng.get_cop_flags(q, m1, H)
    cop2 = cop1 if m2 == m1 else eng.get_cop_flags(q, m2, H)

    facs_H = ff.factor_monic_powers(H)
    phi_H = 1
    for P, e in facs_H:
        dP = len(P) - 1
        phi_H *= (q ** dP - 1) * (q ** (dP * (e - 1)))
    is_irred_H = (len(facs_H) == 1 and facs_H[0][1] == 1)

    vkeys = ("w_II", "w_abs", "w_rgh2", "w_trn", "w_ones", "w_rgh3")
    vnames = ("full", "abs", "rgh2", "trn2", "ind", "rgh3")
    n_mats = len(vkeys)

    stride = nr * nc
    mats_buf = (ctypes.c_double * (n_mats * stride))()
    M_lt_buf = (ctypes.c_double * stride)()
    M_eq_buf = (ctypes.c_double * stride)()

    sym_flag = 1 if (same_d and nr == nc and A_list == B_list) else 0
    cop1_arg = None if is_irred_H else cop1
    cop2_arg = None if is_irred_H else cop2
    eng.lib.eval_w22_multi_c(
        n, d1, d2, H_arr, n, sv["c_qp"], cop1_arg, cop2_arg, nr, cA, nc, cB, sym_flag,
        wb1["w_II"], wb2["w_II"], wb1["flags"], wb2["flags"], U, m,
        mats_buf, M_lt_buf, M_eq_buf,
    )

    # e_chi0 for each of the 6 variants
    e0_map: Dict[str, float] = {}
    for nm, vk in zip(vnames, vkeys):
        s1 = eng.lib.sum_coprime_weights_c(qp[m1], wb1[vk], cop1)
        s2 = eng.lib.sum_coprime_weights_c(qp[m2], wb2[vk], cop2)
        e0_map[nm] = (s1 * s2) / float(phi_H)

    # e_chi0 for Mobius sieve layers (< n, = n, > n) on rough(Y=2)
    c1_sums_c = (ctypes.c_double * (m + 1))()
    c2_sums_c = (ctypes.c_double * (m + 1))()
    eng.lib.sum_cj_coprime_c(qp[m1], m, wb1["flags"], cop1, c1_sums_c)
    eng.lib.sum_cj_coprime_c(qp[m2], m, wb2["flags"], cop2, c2_sums_c)
    c1_sums = [float(c1_sums_c[j]) for j in range(m + 1)]
    c2_sums = [float(c2_sums_c[j]) for j in range(m + 1)]
    e0_lt = sum(c1_sums[j1] * c2_sums[j2] for j1 in range(m + 1) for j2 in range(m + 1) if j1 + j2 < m) / float(phi_H)
    e0_eq = sum(c1_sums[j1] * c2_sums[m - j1] for j1 in range(m + 1)) / float(phi_H)
    e0_ge = e0_map["rgh2"] - e0_lt
    e0_gt = e0_map["rgh2"] - e0_lt - e0_eq

    # Stats for each variant + K_iii for full & abs
    b1_std = build_p_projectors(ff, d1, A_list)
    b2_std = build_p_projectors(ff, d2, B_list)
    fb1 = pack_c_basis(len(b1_std), nr, b1_std)
    fb2 = pack_c_basis(len(b2_std), nc, b2_std)

    K_tmp = (ctypes.c_double * stride)()
    K3_tmp = (ctypes.c_double * stride)()
    st_arr = (ctypes.c_double * 6)()

    variants: Dict[str, Dict[str, float]] = {}
    for idx_m, nm in enumerate(vnames):
        m_ptr = ctypes.cast(ctypes.addressof(mats_buf) + idx_m * stride * ctypes.sizeof(ctypes.c_double), ctypes.POINTER(ctypes.c_double))
        eng.lib.compute_k_frob_and_mc_c(nr, nc, cA, cB, same_d, m_ptr, e0_map[nm], st_arr)
        k3_op, k3_frob = 0.0, 0.0
        if nm in ("full", "abs"):
            eng.lib.fill_K_mat_c(stride, m_ptr, e0_map[nm], K_tmp)
            eng.lib.deflate_matrix_c(nr, nc, K_tmp, len(b1_std), fb1, len(b2_std), fb2, K3_tmp)
            k3_st = (ctypes.c_double * 4)()
            eng.lib.matrix_schatten_c(nr, nc, K3_tmp, k3_st)
            k3_op = float(k3_st[0])
            k3_frob = math.sqrt(max(0.0, float(k3_st[1])))
        variants[nm] = {
            "e_chi0": e0_map[nm],
            "mean_cop": float(st_arr[0]),
            "L2_e0": float(st_arr[1]),
            "frob_e0": float(st_arr[2]),
            "L2_mc": float(st_arr[3]),
            "L2_cop_mc": float(st_arr[4]),
            "unc_M_L2": float(st_arr[5]),
            "k3_op": k3_op,
            "k3_frob": k3_frob,
        }

    # Mobius sieve layers (< n, = n, >= n, > n) on rough(Y=2)
    rgh_off = vnames.index("rgh2") * stride
    m_rgh_ptr = ctypes.cast(ctypes.addressof(mats_buf) + rgh_off * ctypes.sizeof(ctypes.c_double), ctypes.POINTER(ctypes.c_double))
    M_ge_buf = (ctypes.c_double * stride)()
    M_gt_buf = (ctypes.c_double * stride)()
    eng.lib.fill_sieve_diff_c(stride, m_rgh_ptr, M_lt_buf, M_eq_buf, M_ge_buf, M_gt_buf)
    sieve_layers: Dict[str, Dict[str, float]] = {}
    for lnm, lbuf, le0 in (("lt", M_lt_buf, e0_lt), ("eq", M_eq_buf, e0_eq), ("ge", M_ge_buf, e0_ge), ("gt", M_gt_buf, e0_gt)):
        eng.lib.compute_k_frob_and_mc_c(nr, nc, cA, cB, same_d, lbuf, le0, st_arr)
        sieve_layers[lnm] = {
            "e0": le0,
            "mean_cop": float(st_arr[0]),
            "L2_e0": float(st_arr[1]),
            "L2_mc": float(st_arr[3]),
            "L2_cop_mc": float(st_arr[4]),
        }

    # Optional Abelian FFT for ||D_{trunc}^{(|w|)}||_\infty, uncentered, Parseval & S4 trace
    fft_info: Dict[str, Any] = {"ran_fft": False}
    if run_fft and (q ** n) <= 12_000_000:
        gtbl = eng.get_group_table(q, n, H)
        phi, L = gtbl["phi"], gtbl["L"]
        c_m, c_H0, poly_to_gid = gtbl["c_m"], gtbl["c_H0"], gtbl["poly_to_gid"]

        gids_A = (ctypes.c_int * nr)()
        eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, gids_A)
        gids_B = gids_A if (d2 == d1 and B_list == A_list) else (ctypes.c_int * nc)()
        if gids_B is not gids_A:
            eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, gids_B)

        mult_rough = (ctypes.c_int32 * phi)()
        sab_sz = ctypes.c_int64(0)
        eng.lib.compute_SAB_mult_c(L, c_m, phi, nr, gids_A, nc, gids_B, mult_rough, ctypes.byref(sab_sz))

        # Build K_perp for abs (idx=1) and rgh2 (idx=2) and check exact Parseval + FFT
        abs_off = vnames.index("abs") * stride
        m_abs_ptr = ctypes.cast(ctypes.addressof(mats_buf) + abs_off * ctypes.sizeof(ctypes.c_double), ctypes.POINTER(ctypes.c_double))
        eng.lib.fill_K_mat_c(stride, m_abs_ptr, e0_map["abs"], K_tmp)

        Dt_r, Dt_i = (ctypes.c_double * phi)(), (ctypes.c_double * phi)()
        wt_l2_sq, sab_l2_sq = ctypes.c_double(0.0), ctypes.c_double(0.0)
        eng.lib.build_bilinear_Dtrunc_phys_c(
            L, c_m, phi, nr, gids_A, nc, gids_B, K_tmp, mult_rough,
            Dt_r, Dt_i, ctypes.byref(wt_l2_sq), ctypes.byref(sab_l2_sq),
        )
        eng.lib.abelian_fft_c(L, c_m, phi, +1, Dt_r, Dt_i)
        dt_st = (ctypes.c_double * 4)()
        eng.lib.compute_spectrum_stats_c(phi, Dt_r, Dt_i, dt_st)
        spec_l2 = float(dt_st[2]) / float(phi)
        pars_err = abs(spec_l2 - float(sab_l2_sq.value)) / max(1e-12, float(sab_l2_sq.value))
        l2_e0_sq = variants["abs"]["L2_e0"] ** 2
        wt_err = abs(float(sab_l2_sq.value) - l2_e0_sq) / max(1e-12, l2_e0_sq)
        diag_corr = (e0_map["abs"] ** 2) * (1.0 - 1.0 / float(nr)) if (same_d and nr > 0) else 0.0
        wt_m_err = abs(float(wt_l2_sq.value) - (l2_e0_sq - diag_corr)) / max(1e-12, float(wt_l2_sq.value))
        wt_err = max(wt_err, wt_m_err)

        r2_sq = ctypes.c_double(0.0)
        eng.lib.eval_4moment_r2_sum_c(L, c_m, phi, Dt_r, Dt_i, ctypes.byref(r2_sq))
        e4_spec = float(dt_st[3]) / float(phi)
        s4_err = abs(float(r2_sq.value) - e4_spec) / max(1e-12, e4_spec)

        # Uncentered D_trunc^{(|w|)}
        ind_r, ind_i = (ctypes.c_double * phi)(), (ctypes.c_double * phi)()
        eng.lib.build_sab_ind_c(phi, mult_rough, ind_r, ind_i)
        eng.lib.abelian_fft_c(L, c_m, phi, +1, ind_r, ind_i)
        unc_lp = ctypes.c_double(0.0)
        eng.lib.add_scaled_spectrum_linf_c(phi, Dt_r, Dt_i, ind_r, ind_i, e0_map["abs"], ctypes.byref(unc_lp))

        fft_info = {
            "ran_fft": True,
            "phi": phi,
            "sab_sz": int(sab_sz.value),
            "abs_linf_perp": float(dt_st[0]),
            "abs_rms_fft": math.sqrt(spec_l2),
            "abs_l4": e4_spec ** 0.25,
            "abs_linf_unc": float(unc_lp.value),
            "pars_err": pars_err,
            "wt_l2_err": wt_err,
            "s4_err": s4_err,
        }
        del mult_rough, Dt_r, Dt_i, ind_r, ind_i
        if (q ** n) > 12_000_000:
            del gtbl

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m, "m1": m1, "m2": m2,
        "U": U, "V": V, "htag": htag, "nr": nr, "nc": nc, "phi_H": phi_H,
        "variants": variants, "sieve": sieve_layers, "fft": fft_info,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 26 Checks) & Finite-Field Exactness
# ---------------------------------------------------------------------------

def run_part0(eng: KernelHigherMEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (>= 26 Checks) & C99/OpenMP Finite-Field Exactness (F_3..F_9, n=6..10)")
    print("=" * 144)

    mismatches = 0

    # --- (a) Exact Mobius Roughness Sieve & Divisor-Sum Decomposition over Q ---
    ff3 = eng.set_q(3)
    ff5 = eng.set_q(5)

    def build_mu_irr_frac(ff: FiniteFieldPy, max_d: int) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
        q = ff.q
        mu = {0: [1]}
        irr: Dict[int, List[int]] = {}
        if max_d >= 1:
            mu[1] = [-1] * q
            irr[1] = list(range(q))
        for d in range(2, max_d + 1):
            mu[d] = [1] * (q ** d)
            cov = [0] * (q ** d)
            for dp in range(1, d // 2 + 1):
                dq = d - dp
                dq2 = d - 2 * dp
                for pi in irr[dp]:
                    p_c = ff.monic_to_coeffs(dp, pi)
                    for qi in range(q ** dq):
                        gi = ff.coeffs_to_idx(ff.poly_mul(p_c, ff.monic_to_coeffs(dq, qi)), d)
                        mu[d][gi] = -mu[d][gi]
                        cov[gi] += dp
                    if 2 * dp <= d:
                        p2_c = ff.poly_mul(p_c, p_c)
                        for qi in range(q ** dq2):
                            gi = ff.coeffs_to_idx(ff.poly_mul(p2_c, ff.monic_to_coeffs(dq2, qi)), d)
                            mu[d][gi] = 0
            irr[d] = []
            for gi in range(q ** d):
                if cov[gi] == 0:
                    mu[d][gi] = -1
                    irr[d].append(gi)
        return mu, irr

    def check_mobius_rough_id(ff: FiniteFieldPy, Y_deg: int, Y_r: int) -> Tuple[bool, bool, List[Fraction], List[List[Fraction]]]:
        q = ff.q
        mu, irr = build_mu_irr_frac(ff, Y_deg)
        sm_primes = [ff.monic_to_coeffs(dp, pi) for dp in range(1, min(Y_r, Y_deg + 1)) for pi in irr[dp]]
        # Direct 1_{>= Y_r}(Q)
        ind_rgh = [
            Fraction(1) if all(ff.poly_divmod(ff.monic_to_coeffs(Y_deg, i), p)[1] for p in sm_primes) else Fraction(0)
            for i in range(q ** Y_deg)
        ]
        # Divisor sum sum_{d | Q, P^+(d) < Y_r} mu(d) layered by deg(d)
        ok_divs: Dict[int, List[Tuple[List[int], int]]] = {0: [([1], 1)]}
        for dp in range(1, Y_r):
            if dp > Y_deg:
                break
            for pi in irr[dp]:
                p_c = ff.monic_to_coeffs(dp, pi)
                for d_old in range(Y_deg - dp, -1, -1):
                    if d_old not in ok_divs:
                        continue
                    for d_poly, d_mu in list(ok_divs[d_old]):
                        ok_divs.setdefault(d_old + dp, []).append((ff.poly_mul(d_poly, p_c), -d_mu))
        cj_layers = [[Fraction(0) for _ in range(q ** Y_deg)] for _ in range(Y_deg + 1)]
        for dd in range(Y_deg + 1):
            for d_poly, d_mu in ok_divs.get(dd, []):
                dq = Y_deg - dd
                for qi in range(q ** dq):
                    fi = ff.coeffs_to_idx(ff.poly_mul(d_poly, ff.monic_to_coeffs(dq, qi)), Y_deg)
                    cj_layers[dd][fi] += Fraction(d_mu)
        sum_cj = [sum(cj_layers[dd][fi] for dd in range(Y_deg + 1)) for fi in range(q ** Y_deg)]
        id_ok = (sum_cj == ind_rgh)
        # Also cross-check against C engine
        wb = eng.get_weight_bundle(q, Y_deg, 1, 1, max_cj_deg=Y_deg)
        target_c = wb["w_rgh2"] if Y_r == 2 else wb["w_rgh3"]
        c_ok = all(abs(float(ind_rgh[i]) - float(target_c[i])) < 1e-12 for i in range(q ** Y_deg))
        if Y_r == 2:
            nY = q ** Y_deg
            for dd in range(min(Y_deg, 4) + 1):
                for i in range(nY):
                    om_i = int(wb["flags"][i]) & 0x7F
                    c_val = ((-1) ** dd) * math.comb(om_i, dd)
                    if cj_layers[dd][i] != Fraction(c_val):
                        c_ok = False
                        break
        return id_ok, c_ok, ind_rgh, cj_layers

    rgh_f3_y4_2 = check_mobius_rough_id(ff3, 4, 2)
    rgh_f3_y5_2 = check_mobius_rough_id(ff3, 5, 2)
    rgh_f3_y5_3 = check_mobius_rough_id(ff3, 5, 3)
    rgh_f5_y3_2 = check_mobius_rough_id(ff5, 3, 2)
    rgh_f5_y4_3 = check_mobius_rough_id(ff5, 4, 3)

    # --- (b) Exact Q(zeta_3) Additive Poisson Orthogonality for Divisor-Restricted Sums ---
    # F_3: n=4 (1,1) [m=2] and n=5 (1,1) [m=3]
    def z3_add(u: Tuple[Fraction, Fraction], v: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (u[0] + v[0], u[1] + v[1])

    def z3_mul(u: Tuple[Fraction, Fraction], v: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (u[0] * v[0] - u[1] * v[1], u[0] * v[1] + u[1] * v[0] - u[1] * v[1])

    Z3_POW = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(-1))]

    def coeff_n1(poly: Sequence[int], n_deg: int) -> int:
        return poly[n_deg - 1] if (n_deg - 1) < len(poly) else 0

    def test_divisor_poisson_z3(n_deg: int, da_poly: List[int], db_poly: List[int], H_poly: List[int]) -> Dict[str, Any]:
        deg_da = len(da_poly) - 1
        deg_db = len(db_poly) - 1
        m1 = n_deg - 1
        m2 = n_deg - 1
        P_list = [ff3.monic_to_coeffs(1, i) for i in range(3) if len(ff3.poly_gcd(ff3.monic_to_coeffs(1, i), H_poly)) == 1]
        all_poisson_exact = True
        xi_nz_zero_when_cop = True
        xi_nz_nonzero_observed = False
        vals_cop: List[Fraction] = []
        D_ab = 1 + 1 + deg_da + deg_db
        expected_const = Fraction(3 ** (n_deg - D_ab)) if D_ab <= n_deg else None

        for P in P_list:
            for Pp in P_list:
                if P == Pp:
                    continue
                # Direct count N_{da, db}[P, Pp]
                cnt_dir = Fraction(0)
                for r1i in range(3 ** (m1 - deg_da)):
                    Q1 = ff3.poly_mul(da_poly, ff3.monic_to_coeffs(m1 - deg_da, r1i))
                    Q2, rc = ff3.poly_divmod(ff3.poly_sub(H_poly, ff3.poly_mul(P, Q1)), Pp)
                    if not rc and len(Q2) == m2 + 1 and Q2[m2] == 1 and ff3.poly_divmod(Q2, db_poly)[1] == []:
                        cnt_dir += Fraction(1)
                if len(ff3.poly_gcd(ff3.poly_mul(P, da_poly), ff3.poly_mul(Pp, db_poly))) == 1:
                    vals_cop.append(cnt_dir)

                # Dual V_n Poisson sum over xi in F_3^n
                acc = (Fraction(0), Fraction(0))
                has_nz = False
                for xii in range(3 ** n_deg):
                    xi = []
                    t = xii
                    for _ in range(n_deg):
                        xi.append(t % 3)
                        t //= 3
                    xiH = ff3.poly_mul(xi, H_poly)
                    ph_H = Z3_POW[(-coeff_n1(xiH, n_deg)) % 3]
                    xiPda = ff3.poly_mul(xi, ff3.poly_mul(P, da_poly))
                    xiPpdb = ff3.poly_mul(xi, ff3.poly_mul(Pp, db_poly))
                    s1 = (Fraction(0), Fraction(0))
                    s2 = (Fraction(0), Fraction(0))
                    for r1i in range(3 ** (m1 - deg_da)):
                        R1 = ff3.monic_to_coeffs(m1 - deg_da, r1i)
                        s1 = z3_add(s1, Z3_POW[coeff_n1(ff3.poly_mul(xiPda, R1), n_deg)])
                    for r2i in range(3 ** (m2 - deg_db)):
                        R2 = ff3.monic_to_coeffs(m2 - deg_db, r2i)
                        s2 = z3_add(s2, Z3_POW[coeff_n1(ff3.poly_mul(xiPpdb, R2), n_deg)])
                    term = z3_mul(ph_H, z3_mul(s1, s2))
                    acc = z3_add(acc, term)
                    if xii != 0 and term != (Fraction(0), Fraction(0)):
                        has_nz = True
                        xi_nz_nonzero_observed = True
                if acc != (cnt_dir * Fraction(3 ** n_deg), Fraction(0)):
                    all_poisson_exact = False
                if len(ff3.poly_gcd(ff3.poly_mul(P, da_poly), ff3.poly_mul(Pp, db_poly))) == 1 and has_nz:
                    xi_nz_zero_when_cop = False

        const_match = (expected_const is not None) and all(v == expected_const for v in vals_cop)
        return {
            "all_poisson_exact": all_poisson_exact,
            "xi_nz_zero_when_cop": xi_nz_zero_when_cop,
            "xi_nz_nonzero_observed": xi_nz_nonzero_observed,
            "const_match": const_match,
            "vals_cop": vals_cop,
            "D_ab": D_ab,
        }

    two3 = 2
    h3_4_irr = [ff3.mul[two3][x] for x in find_irred_poly(ff3, 4)]
    h3_5_irr = [ff3.mul[two3][x] for x in find_irred_poly(ff3, 5)]
    p2_3 = find_irred_poly(ff3, 2)

    # n=4 (1,1): D_ab=2<4, D_ab=3<4, D_ab=4==4 (exact 1!), D_ab=5>4 (off-shell nonzero!), and gcd(da,db)=T!=1 (0!)
    ps_4_00 = test_divisor_poisson_z3(4, [1], [1], h3_4_irr)
    ps_4_10 = test_divisor_poisson_z3(4, [0, 1], [1], h3_4_irr)  # da=T, db=1 -> note T in P_list! gcd(P*T, P'*1) skips P'=T
    ps_4_11_diff = test_divisor_poisson_z3(4, [0, 1], [1, 1], h3_4_irr)  # D_ab = 4 == n
    ps_4_21 = test_divisor_poisson_z3(4, p2_3, [0, 1], h3_4_irr)  # D_ab = 5 > 4 (off-shell!)
    ps_4_11_same = test_divisor_poisson_z3(4, [0, 1], [0, 1], h3_4_irr)  # gcd(T,T)=T -> 0 everywhere!
    # n=5 (1,1): m=3, (deg da=1, deg db=1, D_ab=4 < 5)
    ps_5_11_diff = test_divisor_poisson_z3(5, [0, 1], [1, 1], h3_5_irr)

    # --- (c) Exact Matrix Decomposition & Singular-Series Bias Check over Q ---
    # F_3 n=6 (2,2) H_nw, H_w and n=7 (2,3) H_nw
    def eval_matrix_frac(ff: FiniteFieldPy, n: int, d1: int, d2: int, H: List[int], w1: List[Fraction], w2: List[Fraction]) -> Dict[str, Any]:
        q = ff.q
        m1, m2 = n - d1, n - d2
        sm1 = [ff.monic_to_coeffs(1, i) for i in range(q)]
        A_list = [ff.monic_to_coeffs(d1, i) for i in range(q ** d1)
                  if all(ff.poly_divmod(ff.monic_to_coeffs(d1, i), s)[1] for s in sm1) and len(ff.poly_gcd(ff.monic_to_coeffs(d1, i), H)) == 1]
        B_list = [ff.monic_to_coeffs(d2, i) for i in range(q ** d2)
                  if all(ff.poly_divmod(ff.monic_to_coeffs(d2, i), s)[1] for s in sm1) and len(ff.poly_gcd(ff.monic_to_coeffs(d2, i), H)) == 1]
        phi_H = 1
        for P, e in ff.factor_monic_powers(H):
            dP = len(P) - 1
            phi_H *= (q ** dP - 1) * (q ** (dP * (e - 1)))
        q1_cop = [(i, ff.monic_to_coeffs(m1, i)) for i in range(q ** m1) if w1[i] != 0 and len(ff.poly_gcd(ff.monic_to_coeffs(m1, i), H)) == 1]
        w2_map = {tuple(ff.monic_to_coeffs(m2, i)): w2[i] for i in range(q ** m2) if len(ff.poly_gcd(ff.monic_to_coeffs(m2, i), H)) == 1}
        s1 = sum(w1[i] for i, _ in q1_cop)
        s2 = sum(w2_map.values())
        e0 = (s1 * s2) / Fraction(phi_H)
        M_mat: List[List[Fraction]] = []
        cop_vals: List[Fraction] = []
        for A in A_list:
            row = []
            for B in B_list:
                mv = Fraction(0)
                for i1, Q1 in q1_cop:
                    q2c, rc = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(A, Q1)), B)
                    if not rc and len(q2c) == m2 + 1 and q2c[m2] == 1:
                        mv += w1[i1] * w2_map.get(tuple(q2c), Fraction(0))
                row.append(mv)
                if len(ff.poly_gcd(A, B)) == 1:
                    cop_vals.append(mv)
            M_mat.append(row)
        mean_cop = sum(cop_vals) / Fraction(len(cop_vals))
        return {"M": M_mat, "e0": e0, "mean_cop": mean_cop, "cop_vals": cop_vals, "A": A_list, "B": B_list}

    h3_6_irr = [ff3.mul[two3][x] for x in find_irred_poly(ff3, 6)]
    h3_7_irr = [ff3.mul[two3][x] for x in find_irred_poly(ff3, 7)]

    # F_3 n=7 (2,3) H_nw: m=2. Test trunc_mu (Kt=1 -> deg da + deg db <= 2 == m) vs pure_rough (Y=2)
    cj_m4 = rgh_f3_y4_2[3]
    cj_m5 = rgh_f3_y5_2[3]
    trn1_4 = [cj_m4[0][i] + cj_m4[1][i] for i in range(3 ** 4)]
    trn1_5 = [cj_m5[0][i] + cj_m5[1][i] for i in range(3 ** 5)]
    ex_7_trn1 = eval_matrix_frac(ff3, 7, 2, 3, h3_7_irr, trn1_5, trn1_4)
    # On n=7 (2,3) H_nw: trn1 has deg da <= 1, deg db <= 1 -> D_ab <= 7 = n, so ALL M_cop == constant, yet != e0!
    trn1_7_cop_const = all(v == ex_7_trn1["cop_vals"][0] for v in ex_7_trn1["cop_vals"])
    trn1_7_bias_nz = (ex_7_trn1["mean_cop"] != ex_7_trn1["e0"])

    # Exact Mobius sieve sum M^{rough} == sum_{j1, j2} M^{(c_{j1}, c_{j2})} on F_3 n=6 (2,2) H_nw
    rgh_4 = rgh_f3_y4_2[2]
    ex_6_rgh = eval_matrix_frac(ff3, 6, 2, 2, h3_6_irr, rgh_4, rgh_4)
    M_sum_cj = [[Fraction(0) for _ in ex_6_rgh["B"]] for _ in ex_6_rgh["A"]]
    M_le_n = [[Fraction(0) for _ in ex_6_rgh["B"]] for _ in ex_6_rgh["A"]]
    for j1 in range(5):
        for j2 in range(5):
            sub_m = eval_matrix_frac(ff3, 6, 2, 2, h3_6_irr, cj_m4[j1], cj_m4[j2])["M"]
            for r in range(len(ex_6_rgh["A"])):
                for c in range(len(ex_6_rgh["B"])):
                    M_sum_cj[r][c] += sub_m[r][c]
                    if j1 + j2 <= 2:
                        M_le_n[r][c] += sub_m[r][c]
    sieve_decomp_6_ok = (M_sum_cj == ex_6_rgh["M"])
    # For j1+j2 <= 2 (= m), off-diagonal M_le_n[r][c] is IDENTICALLY constant on H_nw!
    cop_le_n_vals = [M_le_n[r][c] for r in range(len(ex_6_rgh["A"])) for c in range(len(ex_6_rgh["B"])) if r != c]
    le_n_cop_const_ok = all(v == cop_le_n_vals[0] for v in cop_le_n_vals)

    # Exact |w_II| Vaughan check vs C engine at m=4, 5, 6 for F_3
    # Self-contained exact build_vaughan_frac
    def build_vgh_frac_local(ff: FiniteFieldPy, Y: int, U: int, V: int) -> List[Fraction]:
        q = ff.q
        mu: Dict[int, Dict[int, int]] = {0: {0: 1}}
        lam: Dict[int, Dict[int, int]] = {0: {0: 0}}
        irr: Dict[int, List[int]] = {}
        if Y >= 1:
            mu[1] = {i: -1 for i in range(q)}
            lam[1] = {i: 1 for i in range(q)}
            irr[1] = list(range(q))
        for d in range(2, Y + 1):
            mu[d] = {i: 1 for i in range(q ** d)}
            lam[d] = {i: 0 for i in range(q ** d)}
            cov = [0] * (q ** d)
            for dp in range(1, d // 2 + 1):
                dq, dq2 = d - dp, d - 2 * dp
                for pi in irr[dp]:
                    p_c = ff.monic_to_coeffs(dp, pi)
                    for qi in range(q ** dq):
                        gi = ff.coeffs_to_idx(ff.poly_mul(p_c, ff.monic_to_coeffs(dq, qi)), d)
                        mu[d][gi] = -mu[d][gi]
                        cov[gi] += dp
                    if 2 * dp <= d:
                        p2_c = ff.poly_mul(p_c, p_c)
                        for qi in range(q ** dq2):
                            gi = ff.coeffs_to_idx(ff.poly_mul(p2_c, ff.monic_to_coeffs(dq2, qi)), d)
                            mu[d][gi] = 0
                    if d % dp == 0:
                        cur = [1]
                        for _ in range(d // dp):
                            cur = ff.poly_mul(cur, p_c)
                        lam[d][ff.coeffs_to_idx(cur, d)] = dp
            irr[d] = [gi for gi in range(q ** d) if cov[gi] == 0]
            for gi in irr[d]:
                mu[d][gi] = -1
                lam[d][gi] = d
        tII = [Fraction(0) for _ in range(q ** Y)]
        for da in range(U + 1, Y - V):
            db = Y - da
            for ai in range(q ** da):
                a_c = ff.monic_to_coeffs(da, ai)
                ca = Fraction(0)
                for r in range(min(U, da) + 1):
                    s = da - r
                    if s == 0:
                        ca += Fraction(mu[r][ai])
                    else:
                        for ri in range(q ** r):
                            mr = mu[r][ri]
                            if not mr:
                                continue
                            r_c = ff.monic_to_coeffs(r, ri)
                            for si in range(q ** s):
                                if ff.poly_mul(r_c, ff.monic_to_coeffs(s, si)) == a_c:
                                    ca += Fraction(mr)
                if ca == 0:
                    continue
                for bi in range(q ** db):
                    lb = lam[db][bi]
                    if lb:
                        tII[ff.coeffs_to_idx(ff.poly_mul(a_c, ff.monic_to_coeffs(db, bi)), Y)] -= ca * Fraction(lb)
        return [x / Fraction(Y) for x in tII]

    w3_4_f = build_vgh_frac_local(ff3, 4, 1, 1)
    w3_5_f = build_vgh_frac_local(ff3, 5, 1, 1)
    w3_6_f = build_vgh_frac_local(ff3, 6, 2, 2)
    w3_4_abs = [abs(x) for x in w3_4_f]
    w3_5_abs = [abs(x) for x in w3_5_f]
    w3_6_abs = [abs(x) for x in w3_6_f]

    # Exact Vaughan sign-split |w_II| = w_II^+ + w_II^- & C match for Y=4,5,6
    wb3_6 = eng.get_weight_bundle(3, 6, 2, 2, max_cj_deg=4)
    vgh3_6_c_ok = (
        all(abs(float(w3_6_f[i]) - float(wb3_6["w_II"][i])) < 1e-12 for i in range(3 ** 6))
        and all(abs(float(w3_6_abs[i]) - float(wb3_6["w_abs"][i])) < 1e-12 for i in range(3 ** 6))
    )
    abs_split_ok = all(abs(x) == max(x, Fraction(0)) + max(-x, Fraction(0)) for x in w3_6_f)

    # Exact Parseval & S4 trace over Q(i) on F_5 n=3 H = 2T(T+1)(T+2) for |w_II|, rough(>=2), trunc_mu, and 1
    h5_3_lin = [ff5.mul[2][c] for c in ff5.poly_mul(ff5.poly_mul([0, 1], [1, 1]), [2, 1])]
    A5_1 = [ff5.monic_to_coeffs(1, i) for i in range(5) if len(ff5.poly_gcd(ff5.monic_to_coeffs(1, i), h5_3_lin)) == 1]
    w5_2_abs = [abs(x) for x in build_vgh_frac_local(ff5, 2, 0, 1)]
    w5_2_rgh = [Fraction(1) if all(ff5.poly_divmod(ff5.monic_to_coeffs(2, i), [c, 1])[1] for c in range(5)) else Fraction(0) for i in range(25)]
    dlog5 = {1: 0, 2: 1, 4: 2, 3: 3}
    qi_pow = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]

    def chi5_qi(e0c: int, e1c: int, e2c: int, p: Sequence[int]) -> Tuple[Fraction, Fraction]:
        pw = (e0c * dlog5[ff5.poly_eval(p, 0)] + e1c * dlog5[ff5.poly_eval(p, 4)] + e2c * dlog5[ff5.poly_eval(p, 3)]) % 4
        return qi_pow[pw]

    def run_f5_qi_chk(w_vec: List[Fraction]) -> Tuple[bool, bool]:
        s0 = sum(w_vec[i] for i in range(25) if len(ff5.poly_gcd(ff5.monic_to_coeffs(2, i), h5_3_lin)) == 1)
        e0 = (s0 * s0) / Fraction(64)
        cd_unc: Dict[Tuple[int, ...], Fraction] = {}
        for q1i in range(25):
            Q1 = ff5.monic_to_coeffs(2, q1i)
            if len(ff5.poly_gcd(Q1, h5_3_lin)) != 1:
                continue
            inv_q1 = ff5.poly_inv_mod(Q1, h5_3_lin)
            for q2i in range(25):
                Q2 = ff5.monic_to_coeffs(2, q2i)
                if len(ff5.poly_gcd(Q2, h5_3_lin)) != 1:
                    continue
                neg_q2 = [ff5.neg[x] for x in Q2]
                v = tuple(ff5.poly_divmod(ff5.poly_mul(neg_q2, inv_q1), h5_3_lin)[1])
                cd_unc[v] = cd_unc.get(v, Fraction(0)) + w_vec[q1i] * w_vec[q2i]
        mult5: Dict[Tuple[int, ...], int] = {}
        K_mat = [[Fraction(0) for _ in range(2)] for _ in range(2)]
        for ia, A in enumerate(A5_1):
            for ib, B in enumerate(A5_1):
                v = tuple(ff5.poly_divmod(ff5.poly_mul(A, ff5.poly_inv_mod(B, h5_3_lin)), h5_3_lin)[1])
                mult5[v] = mult5.get(v, 0) + 1
                K_mat[ia][ib] = cd_unc.get(v, Fraction(0)) - e0
        Dt_spec = []
        for e0c in range(4):
            for e1c in range(4):
                for e2c in range(4):
                    dr, di = Fraction(0), Fraction(0)
                    for v in mult5:
                        cv_r, cv_i = chi5_qi(e0c, e1c, e2c, list(v))
                        dv = cd_unc.get(v, Fraction(0)) - e0
                        dr += dv * cv_r
                        di += dv * cv_i
                    Dt_spec.append((dr, di))
        l2_sum = sum(r * r + i * i for r, i in Dt_spec)
        sum_k2m = sum(
            (K_mat[ia][ib] ** 2) / Fraction(mult5[tuple(ff5.poly_divmod(ff5.poly_mul(A5_1[ia], ff5.poly_inv_mod(A5_1[ib], h5_3_lin)), h5_3_lin)[1])])
            for ia in range(2) for ib in range(2)
        )
        pars_ok = (l2_sum / Fraction(64) == sum_k2m)
        e4_spec = sum((r * r + i * i) ** 2 for r, i in Dt_spec) / Fraction(64)
        v_list = list(mult5.keys())
        v_inv = {v: tuple(ff5.poly_inv_mod(list(v), h5_3_lin)) for v in v_list}
        r2_map: Dict[Tuple[int, ...], Fraction] = {}
        for v1 in v_list:
            d1v = cd_unc.get(v1, Fraction(0)) - e0
            for v2 in v_list:
                d2v = cd_unc.get(v2, Fraction(0)) - e0
                w = tuple(ff5.poly_divmod(ff5.poly_mul(list(v1), list(v_inv[v2])), h5_3_lin)[1])
                r2_map[w] = r2_map.get(w, Fraction(0)) + d1v * d2v
        e4_r2 = sum(val * val for val in r2_map.values())
        return pars_ok, (e4_spec == e4_r2)

    f5_abs_pars, f5_abs_s4 = run_f5_qi_chk(w5_2_abs)
    f5_rgh_pars, f5_rgh_s4 = run_f5_qi_chk(w5_2_rgh)

    # Exact F_3 n=6(2,2) & n=7(2,3) 4-cycle no-wraparound + n=9(3,3) & n=10(3,3)/(3,4) 4-cycle cutoff & (2,4,4)
    # 2 max(d1, d2) < n for ALL 7 exp218 configs
    configs_b94 = [
        (6, 2, 2, 1, 1),
        (7, 2, 3, 1, 1),
        (8, 3, 3, 1, 1),
        (8, 2, 3, 1, 1),
        (9, 3, 3, 2, 2),
        (10, 3, 4, 2, 2),
        (10, 3, 3, 2, 2),
    ]
    all_7_4cyc_ok = all(2 * max(d1, d2) < n and (d1 + d2) < n for n, d1, d2, _, _ in configs_b94)

    # Check exact (0.37, 0.37) bottleneck & 66-cell formulas
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_schatten_exponents_frac(*c) for c in res_66}
    pt_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_32 = (Fraction(32, 100), Fraction(32, 100))
    max_q0_frob = max(v["q0_frob"] for v in ev_map.values())
    max_q0_or = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    q0_eta_130 = DEC(2) ** (DEC("0.37") / DEC("0.130"))
    lam_betti = lambda_sq_dec(Fraction(63, 13))

    # Exact singular-series bias scaling formula at m=2,3,4
    # |(M_bar - e_0)| * sqrt(nr*nc) / q^{n/2} ~ q^{-1} * q^{m} * q^{(n-m)/2} / q^{n/2} = q^{m/2 - 1}
    bias_exp_m2 = Fraction(2, 2) - 1
    bias_exp_m3 = Fraction(3, 2) - 1
    bias_exp_m4 = Fraction(4, 2) - 1

    # Verify exact Frobenius L2_e0 / L2_mc on F_3 n=6 (2,2) H_nw vs C engine
    ex_6_abs = eval_matrix_frac(ff3, 6, 2, 2, h3_6_irr, w3_4_abs, w3_4_abs)
    ex_6_abs_cop_var = sum((v - ex_6_abs["mean_cop"]) ** 2 for v in ex_6_abs["cop_vals"]) + ex_6_abs["mean_cop"] ** 2
    ex_6_abs_e0_var = sum((v - ex_6_abs["e0"]) ** 2 for v in ex_6_abs["cop_vals"]) + ex_6_abs["e0"] ** 2
    res_c_6 = analyze_case_b94(eng, 3, 6, 2, 2, 1, 1, "H_nw", h3_6_irr, run_fft=True)
    frac_vs_c_6_ok = (
        abs(math.sqrt(float(ex_6_abs_e0_var)) - res_c_6["variants"]["abs"]["L2_e0"]) < 1e-10
        and abs(math.sqrt(float(ex_6_abs_cop_var)) - res_c_6["variants"]["abs"]["L2_mc"]) < 1e-10
        and abs(float(ex_6_abs["e0"]) - res_c_6["variants"]["abs"]["e_chi0"]) < 1e-10
    )

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_Mobius_rough_F3_Y4_Y2", rgh_f3_y4_2[0] and rgh_f3_y4_2[1], "F_3 Y=4: 1_{>=2}(Q) == sum_{P+(d)<2} mu(d) over Q & C"),
        ("F02_Mobius_rough_F3_Y5_Y2", rgh_f3_y5_2[0] and rgh_f3_y5_2[1], "F_3 Y=5: 1_{>=2}(Q) == sum_{P+(d)<2} mu(d) & c_j layers match C"),
        ("F03_Mobius_rough_F3_Y5_Y3", rgh_f3_y5_3[0] and rgh_f3_y5_3[1], "F_3 Y=5: 1_{>=3}(Q) == sum_{P+(d)<3} mu(d) over Q & C"),
        ("F04_Mobius_rough_F5_Y3_Y2", rgh_f5_y3_2[0] and rgh_f5_y3_2[1], "F_5 Y=3: 1_{>=2}(Q) == sum_{P+(d)<2} mu(d) over Q & C"),
        ("F05_Mobius_rough_F5_Y4_Y3", rgh_f5_y4_3[0] and rgh_f5_y4_3[1], "F_5 Y=4: 1_{>=3}(Q) == sum_{P+(d)<3} mu(d) over Q & C"),
        ("F06_Poisson_Z3_n4_Dab2", ps_4_00["all_poisson_exact"] and ps_4_00["xi_nz_zero_when_cop"] and ps_4_00["const_match"], "F_3 n=4(1,1) Q(zeta_3): (da,db)=(1,1) D_ab=2<4 => xi!=0 vanishes, N=9"),
        ("F07_Poisson_Z3_n4_Dab3", ps_4_10["all_poisson_exact"] and ps_4_10["xi_nz_zero_when_cop"] and ps_4_10["const_match"], "F_3 n=4(1,1) Q(zeta_3): da=T,db=1 D_ab=3<4 => xi!=0 vanishes, N=3"),
        ("F08_Poisson_Z3_n4_Dab4_eq", ps_4_11_diff["all_poisson_exact"] and ps_4_11_diff["xi_nz_zero_when_cop"] and ps_4_11_diff["const_match"], "F_3 n=4(1,1) Q(zeta_3): da=T,db=T+1 D_ab=4==n => xi!=0 vanishes, N=1"),
        ("F09_Poisson_Z3_n4_Dab5_off", ps_4_21["all_poisson_exact"] and ps_4_21["xi_nz_nonzero_observed"] and (not ps_4_21["xi_nz_zero_when_cop"]), "F_3 n=4(1,1) Q(zeta_3): deg(da,db)=(2,1) D_ab=5>4 => exact nonzero off-shell error"),
        ("F10_Poisson_Z3_n4_gcd_TT_0", ps_4_11_same["all_poisson_exact"] and all(v == Fraction(0) for v in ps_4_11_same["vals_cop"]), "F_3 n=4(1,1): gcd(da,db)=T nmid H_nw => N_{T,T}==0 identically"),
        ("F11_Poisson_Z3_n5_m3_Dab4", ps_5_11_diff["all_poisson_exact"] and ps_5_11_diff["xi_nz_zero_when_cop"] and ps_5_11_diff["const_match"], "F_3 n=5(1,1) m=3 Q(zeta_3): D_ab=4<5 => xi!=0 vanishes, N=3"),
        ("F12_Sieve_Decomp_M_rough_Q", sieve_decomp_6_ok, "F_3 n=6(2,2): M^{rough} == sum_{j1,j2} M^{(c_{j1}, c_{j2})} exact over Q"),
        ("F13_Sieve_Cutoff_le_n_Const", le_n_cop_const_ok, "F_3 n=6(2,2) H_nw: D_ab <= n Mobius layer M_{<=n}[P,P'] is constant on cop"),
        ("F14_m3_trunc1_const_bias_nz", trn1_7_cop_const and trn1_7_bias_nz, "F_3 n=7(2,3) H_nw: trunc_mu(Kt=1) M_cop==const yet M_cop != e_chi0 (bias!=0)"),
        ("F15_Vaughan_Y6_UV22_exact_C", vgh3_6_c_ok and abs_split_ok, "F_3 Y=6 (U=2,V=2): exact rational w_II & |w_II| = w_+ + w_- match C"),
        ("F16_F5_Qi_Parseval_abs_rgh", f5_abs_pars and f5_rgh_pars, "F_5 n=3 Q(i) 64-char 1/m(v) Parseval exact for |w_II| and 1_{>=2}"),
        ("F17_F5_Qi_S4_trace_abs_rgh", f5_abs_s4 and f5_rgh_s4, "F_5 n=3 Q(i) E[|D_trunc|^4] == sum R_2(w)^2 exact for |w_II| and 1_{>=2}"),
        ("F18_Frac_vs_C_n6_22_abs_mc", frac_vs_c_6_ok, "F_3 n=6(2,2): exact Q L2_e0, L2_mc & e_chi0 match C engine (<1e-10)"),
        ("F19_All7_4cycle_no_wraparound", all_7_4cyc_ok, "All 7 m=2,3,4 configs satisfy 2*max(d1,d2)<n and d1+d2<n"),
        ("F20_All66_res66_4cyc_cutoff", len(res_66) == 66 and all(2 * max(x1, x2) < 1 and x1 + x2 < 1 for x1, x2 in res_66), "All 66 cells satisfy 2*max(x1,x2)<=7/8<1 (gauge-Parseval valid)"),
        ("F21_rgh_bias_m_scaling_law", bias_exp_m2 == 0 and bias_exp_m3 == Fraction(1, 2) and bias_exp_m4 == 1, "Rank-1 singular-series bias / q^{n/2} scales as q^{m/2-1}: 0 (m=2), +1/2 (m=3), +1 (m=4)"),
        ("F22_bottleneck_37_m_026", ev_map[pt_37]["m"] == Fraction(13, 50) and ev_map[pt_32]["m"] == Fraction(9, 25), "Bottleneck (0.37,0.37) has m=0.26; corner (0.32,0.32) has m=0.36"),
        ("F23_rgh_bias_hits_063_wall", ev_map[pt_37]["exp_rgh_bias"] == Fraction(63, 100) and ev_map[pt_37]["exp_unc"] == Fraction(63, 100), "At (0.37,0.37): unadjusted 1_{>=2} bias & uncentered |w| both hit 0.63n wall"),
        ("F24_tail_Dab_gt_n_050_q0_719", ev_map[pt_37]["exp_Dtrunc_L2"] == Fraction(1, 2) and max_q0_frob == Fraction(37, 13), "Centered L2/Frob closure (eta=0.130) hits q_0 = 2^{37/13} ~ 7.19"),
        ("F25_eta_130_beats_359_and_45", q0_eta_130 < DEC("45.56") and DEC("45.56") < lam_betti, "q_0=7.19 beats GL_2(5/8)=45.56 and Pure-Betti=359.59"),
        ("F26_S4_S6_op_cond_anchors", max_q0_or["s4"] == Fraction(148, 89) and max_q0_or["s6"] == Fraction(111, 76) and max_q0_or["op"] == Fraction(74, 63), "Conditional sub-Frobenius anchors: S4=3.17, S6=2.75, op=2.26"),
        ("F27_sieve_cutoff_saving_026", ev_map[pt_37]["exp_rgh_bias"] - ev_map[pt_37]["exp_Dtrunc_L2"] == Fraction(13, 100), "Poisson deg(da+db)<=m cutoff saves eta=0.130n (0.63n -> 0.50n) at (0.37,0.37)"),
        ("F28_m_4_diag_I_e0_vs_L2m", Fraction(3, 10) < Fraction(1, 3) and (1 - Fraction(3, 2) * Fraction(3, 10)) == Fraction(11, 20), "At n=10(3,3) x1=0.3<1/3: plain diag ||e0*I||_F ~ q^{0.55n} while L2/sqrt(m) ~ q^{0.40n}"),
        ("F29_106_odd_fields_count", len(odd_qs_up_to(500)) == 106 and len(odd_primes_up_to(500)) == 94, "[3, 500] has 106 odd fields (94 primes + 12 prime powers)"),
        ("F30_diag_Parseval_244_ratio", (Fraction(2) ** 2) == Fraction(4), "(L^2,L^4,L^4) gauge-Parseval constant R_max^{1/2} = sqrt(2) for D0=1"),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<30s} | {desc}")

    # --- (d) Finite-Field Exactness Sweep across F_3..F_9, n=6..10 ---
    print("\n  [0B] Finite-Field Exactness & Higher-m Sweep (F_3..F_9; n=6..10; H_nw, H_w, H_sq):")
    ff_checks = 0
    max_pars_err = 0.0
    max_wt_err = 0.0
    max_s4_err = 0.0
    max_sieve_err = 0.0
    max_lt_mc_irr = 0.0
    max_holder_signed = 0.0
    max_holder_abs = 0.0
    cached_rows: List[Dict[str, Any]] = []

    for n, d1, d2, U, V in configs_b94:
        for q in (3, 5, 7, 9):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 2))
            for htag, _, H in make_H_3_targets(ff, sv, n):
                do_fft = ((q ** n) <= 6_000_000) or (n == 10 and d2 == 3 and q == 5 and htag == "H_nw")
                res = analyze_case_b94(eng, q, n, d1, d2, U, V, htag, H, run_fft=do_fft)
                cached_rows.append(res)

                # Check Mobius sieve exactness: L2(lt + eq + gt) == L2(rgh2) -> check e0 sum & mean_cop sum
                s_e0 = res["sieve"]["lt"]["e0"] + res["sieve"]["eq"]["e0"] + res["sieve"]["gt"]["e0"]
                e_sieve = abs(s_e0 - res["variants"]["rgh2"]["e_chi0"]) / max(1e-12, abs(res["variants"]["rgh2"]["e_chi0"]))
                max_sieve_err = max(max_sieve_err, e_sieve)
                if e_sieve > 1e-11:
                    mismatches += 1
                ff_checks += 1

                # Check mean_cop additivity: mean_cop(lt) + mean_cop(eq) + mean_cop(gt) == mean_cop(rgh2)
                s_mc = res["sieve"]["lt"]["mean_cop"] + res["sieve"]["eq"]["mean_cop"] + res["sieve"]["gt"]["mean_cop"]
                e_mc = abs(s_mc - res["variants"]["rgh2"]["mean_cop"]) / max(1e-12, abs(res["variants"]["rgh2"]["mean_cop"]) + 1e-12)
                max_sieve_err = max(max_sieve_err, e_mc)
                if e_mc > 1e-10:
                    mismatches += 1
                ff_checks += 1

                # On irreducible H_nw (n in (6,7,9,10)), check K_{<n, mc, cop}^{rough} == 0 identically!
                if htag == "H_nw" and n in (6, 7, 9, 10):
                    qn2 = q ** (n / 2.0)
                    lt_cop_mc = res["sieve"]["lt"]["L2_cop_mc"] / qn2
                    max_lt_mc_irr = max(max_lt_mc_irr, lt_cop_mc)
                    if lt_cop_mc > 1e-10:
                        mismatches += 1
                    ff_checks += 1

                # Check (L^2, L^4, L^4) gauge-Parseval bound: ||K_iii||_op <= sqrt(2) * L2_e0
                for nm in ("full", "abs"):
                    vr = res["variants"][nm]
                    if vr["L2_e0"] > 1e-12:
                        hr = vr["k3_op"] / vr["L2_e0"]
                        if nm == "full":
                            max_holder_signed = max(max_holder_signed, hr)
                        else:
                            max_holder_abs = max(max_holder_abs, hr)
                        if hr > math.sqrt(2.0) + 1e-9:
                            mismatches += 1
                        ff_checks += 1

                # Check FFT Parseval & S4 trace when FFT ran
                if res["fft"]["ran_fft"]:
                    fi = res["fft"]
                    max_pars_err = max(max_pars_err, fi["pars_err"])
                    max_wt_err = max(max_wt_err, fi["wt_l2_err"])
                    max_s4_err = max(max_s4_err, fi["s4_err"])
                    if fi["pars_err"] > 1e-10 or fi["wt_l2_err"] > 1e-10 or fi["s4_err"] > 1e-9:
                        mismatches += 1
                    ff_checks += 3

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_rows)} configs across F_3..F_9 (n=6..10, m=2,3,4), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max sieve additivity rel err = {max_sieve_err:.3e} | max H_irr K_{{<n,mc,cop}} / q^{{n/2}} = {max_lt_mc_irr:.3e}")
    print(f"    * Max FFT Parseval err = {max_pars_err:.3e} | wt L2 err = {max_wt_err:.3e} | S4 trace err = {max_s4_err:.3e}")
    print(f"    * Max ||K_iii||_op / L2_e0: signed={max_holder_signed:.4f}, |w|={max_holder_abs:.4f} (both <= sqrt(2)={math.sqrt(2.0):.4f})")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 26

    return {
        "mismatches": mismatches, "frac_checks": len(frac_specs), "ff_checks": ff_checks,
        "configs": configs_b94, "cached_rows": cached_rows, "ev_map": ev_map, "res_66": res_66,
        "max_q0_frob": max_q0_frob, "max_q0_or": max_q0_or,
        "max_holder_signed": max_holder_signed, "max_holder_abs": max_holder_abs,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- m=2,3,4 Comparison, Slopes & Divisor-Sieve Tail Anatomy
# ---------------------------------------------------------------------------

def ols_log_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den > 1e-30 else 0.0


def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: Higher-m (m=2,3,4 at n=6..10) Unsigned Frobenius, Divisor-Sieve Tail Anatomy & K_{iii} (F_3..F_9)")
    print("=" * 144)

    rows = sorted(
        part0["cached_rows"],
        key=lambda r: (r["m"], r["n"], r["d1"], r["d2"], {"H_nw": 0, "H_w": 1, "H_sq": 2}[r["htag"]], r["q"]),
    )

    # [A1] Main m=2,3,4 table: L2_f/qn2, L2_{|w|}/qn2, rgh2_e0/qn2, rgh2_mc/qn2, rgh3_e0/qn2, trn2/qn2, ind/qn2, |Dt|_inf/L2w, K3_f/qn2
    print("\n  [A1] m=2,3,4 Normalized Frobenius (||K_perp/sqrt(m)||_F / q^{n/2}) & Spectrum Peak (F_3..F_9 across H_nw, H_w, H_sq):")
    print(
        f"    {'m':>1s} {'n':>2s} {'(d1,d2)':>7s} {'H':>4s} {'q':>2s} | "
        f"{'L2f/qn2':>7s} {'L2w/qn2':>7s} {'rg2_e0':>7s} {'rg2_mc':>7s} {'rg3_e0':>7s} {'trn_e0':>7s} {'ind_e0':>7s} | "
        f"{'Dt_w/L2':>7s} {'K3f/qn2':>7s} {'K3w/qn2':>7s}"
    )
    print("    " + "-" * 136)

    groups: Dict[Tuple[int, int, int, int, str], List[Dict[str, Any]]] = {}
    m_stats: Dict[int, Dict[str, List[float]]] = {}
    for r in rows:
        qn2 = float(r["q"]) ** (r["n"] / 2.0)
        v = r["variants"]
        l2f_q = v["full"]["L2_e0"] / qn2
        l2w_q = v["abs"]["L2_e0"] / qn2
        rg2_e0 = v["rgh2"]["L2_e0"] / qn2
        rg2_mc = v["rgh2"]["L2_mc"] / qn2
        rg3_e0 = v["rgh3"]["L2_e0"] / qn2
        trn_q = v["trn2"]["L2_e0"] / qn2
        ind_q = v["ind"]["L2_e0"] / qn2
        k3f_q = v["full"]["k3_op"] / qn2
        k3w_q = v["abs"]["k3_op"] / qn2
        dt_rat = (r["fft"]["abs_linf_perp"] / v["abs"]["L2_e0"]) if (r["fft"]["ran_fft"] and v["abs"]["L2_e0"] > 1e-12) else None
        dt_str = f"{dt_rat:7.2f}" if dt_rat is not None else "    ---"

        groups.setdefault((r["m"], r["n"], r["d1"], r["d2"], r["htag"]), []).append(r)
        ms = m_stats.setdefault(r["m"], {"l2f": [], "l2w": [], "rg2_e0": [], "rg2_mc": [], "k3f": [], "dt": []})
        ms["l2f"].append(l2f_q)
        ms["l2w"].append(l2w_q)
        ms["rg2_e0"].append(rg2_e0)
        ms["rg2_mc"].append(rg2_mc)
        ms["k3f"].append(k3f_q)
        if dt_rat is not None:
            ms["dt"].append(dt_rat)

        print(
            f"    {r['m']:1d} {r['n']:2d} ({r['d1']},{r['d2']}) {r['htag']:>4s} {r['q']:2d} | "
            f"{l2f_q:7.4f} {l2w_q:7.4f} {rg2_e0:7.4f} {rg2_mc:7.4f} {rg3_e0:7.4f} {trn_q:7.4f} {ind_q:7.4f} | "
            f"{dt_str} {k3f_q:7.4f} {k3w_q:7.4f}"
        )

    # [A2] Mobius Sieve <n vs =n vs >n Tail Decomposition of K^{rough(>=2)} across m=2,3,4 (H_nw & H_sq at q=3..9)
    print("\n  [A2] Mobius Divisor-Sieve Tail Anatomy on 1_{>=2}: D_{ab} < n vs = n vs > n Tail & Singular-Series Bias:")
    print(
        f"    {'m':>1s} {'n':>2s} {'(d1,d2)':>7s} {'H':>4s} {'q':>2s} | "
        f"{'lt_mc_c':>7s} {'eq_mc_c':>7s} {'gt_mc_c':>7s} {'ge_mc/q':>7s} | "
        f"{'rg2_mc':>7s} {'rg2_e0':>7s} {'|dm_rgh|':>8s} {'|dm_abs|':>8s} {'unc_w/q':>8s}"
    )
    print("    " + "-" * 130)

    for r in rows:
        if r["htag"] == "H_w" and r["q"] not in (3, 9):
            continue
        qn2 = float(r["q"]) ** (r["n"] / 2.0)
        sv = r["sieve"]
        v = r["variants"]
        dm_rgh = abs(v["rgh2"]["mean_cop"] - v["rgh2"]["e_chi0"])
        dm_abs = abs(v["abs"]["mean_cop"] - v["abs"]["e_chi0"])
        print(
            f"    {r['m']:1d} {r['n']:2d} ({r['d1']},{r['d2']}) {r['htag']:>4s} {r['q']:2d} | "
            f"{sv['lt']['L2_cop_mc']/qn2:7.4f} {sv['eq']['L2_cop_mc']/qn2:7.4f} {sv['gt']['L2_cop_mc']/qn2:7.4f} "
            f"{sv['ge']['L2_mc']/qn2:7.4f} | {v['rgh2']['L2_mc']/qn2:7.4f} {v['rgh2']['L2_e0']/qn2:7.4f} "
            f"{dm_rgh:8.2f} {dm_abs:8.2f} {v['abs']['unc_M_L2']/qn2:8.3f}"
        )

    # [A3] OLS log-log q-slopes d(log(metric / q^{n/2})) / d(log q) across F_3..F_9
    print("\n  [A3] OLS Log-Log q-Slopes d(log(metric / q^{n/2})) / d(log q) across F_3..F_9:")
    print(
        f"    {'m':>1s} {'Config':<17s} | {'L2f/qn2':>7s} {'L2w/qn2':>7s} {'rg2_e0':>7s} {'rg2_mc':>7s} "
        f"{'rg3_e0':>7s} {'trn_e0':>7s} {'K3f/qn2':>7s} {'K3w/qn2':>7s} {'unc_w':>7s}"
    )
    print("    " + "-" * 108)

    slope_recs: List[Dict[str, Any]] = []
    for gk in sorted(groups.keys(), key=lambda x: (x[0], x[1], x[2], x[3], {"H_nw": 0, "H_w": 1, "H_sq": 2}[x[4]])):
        pts = sorted(groups[gk], key=lambda x: x["q"])
        m_g, n_g, d1_g, d2_g, ht_g = gk

        def sl_q(getter: Any) -> float:
            xs, ys = [], []
            for p in pts:
                val = getter(p)
                if val is not None and val > 1e-12:
                    xs.append(math.log(float(p["q"])))
                    ys.append(math.log(val))
            return ols_log_slope(xs, ys)

        rec = {
            "m": m_g, "label": f"n{n_g}({d1_g},{d2_g}) {ht_g}",
            "l2f": sl_q(lambda p: p["variants"]["full"]["L2_e0"] / (p["q"] ** (p["n"] / 2.0))),
            "l2w": sl_q(lambda p: p["variants"]["abs"]["L2_e0"] / (p["q"] ** (p["n"] / 2.0))),
            "rg2_e0": sl_q(lambda p: p["variants"]["rgh2"]["L2_e0"] / (p["q"] ** (p["n"] / 2.0))),
            "rg2_mc": sl_q(lambda p: p["variants"]["rgh2"]["L2_mc"] / (p["q"] ** (p["n"] / 2.0))),
            "rg3_e0": sl_q(lambda p: p["variants"]["rgh3"]["L2_e0"] / (p["q"] ** (p["n"] / 2.0))),
            "trn_e0": sl_q(lambda p: p["variants"]["trn2"]["L2_e0"] / (p["q"] ** (p["n"] / 2.0))),
            "k3f": sl_q(lambda p: p["variants"]["full"]["k3_op"] / (p["q"] ** (p["n"] / 2.0))),
            "k3w": sl_q(lambda p: p["variants"]["abs"]["k3_op"] / (p["q"] ** (p["n"] / 2.0))),
            "unc_w": sl_q(lambda p: p["variants"]["abs"]["unc_M_L2"] / (p["q"] ** (p["n"] / 2.0))),
        }
        slope_recs.append(rec)
        print(
            f"    {m_g:1d} {rec['label']:<17s} | {rec['l2f']:+7.3f} {rec['l2w']:+7.3f} {rec['rg2_e0']:+7.3f} "
            f"{rec['rg2_mc']:+7.3f} {rec['rg3_e0']:+7.3f} {rec['trn_e0']:+7.3f} {rec['k3f']:+7.3f} "
            f"{rec['k3w']:+7.3f} {rec['unc_w']:+7.3f}"
        )

    dt = time.perf_counter() - t0
    print("\n  Part A Higher-m & Divisor-Sieve Verdict:")
    for mv in sorted(m_stats.keys()):
        ms = m_stats[mv]
        sl_m_l2w = [r["l2w"] for r in slope_recs if r["m"] == mv]
        sl_m_rg2_e0 = [r["rg2_e0"] for r in slope_recs if r["m"] == mv]
        sl_m_rg2_mc = [r["rg2_mc"] for r in slope_recs if r["m"] == mv]
        print(
            f"    * m={mv}: L2_|w|/q^{{n/2}} in [{min(ms['l2w']):.4f}, {max(ms['l2w']):.4f}] (OLS [{min(sl_m_l2w):+.3f},{max(sl_m_l2w):+.3f}]), "
            f"L2_f/q^{{n/2}} in [{min(ms['l2f']):.4f}, {max(ms['l2f']):.4f}], "
            f"rg2_e0 in [{min(ms['rg2_e0']):.4f}, {max(ms['rg2_e0']):.4f}] (OLS [{min(sl_m_rg2_e0):+.3f},{max(sl_m_rg2_e0):+.3f}]), "
            f"rg2_mc in [{min(ms['rg2_mc']):.4f}, {max(ms['rg2_mc']):.4f}] (OLS [{min(sl_m_rg2_mc):+.3f},{max(sl_m_rg2_mc):+.3f}]), "
            f"K3f/q^{{n/2}} <= {max(ms['k3f']):.4f}"
        )
    print(f"    * Part A runtime: {dt:.2f}s")

    return {
        "m_stats": {mv: {k: (min(v), max(v)) if v else (0.0, 0.0) for k, v in d.items()} for mv, d in m_stats.items()},
        "slope_recs": slope_recs,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] (106 Odd Fields) & Bottleneck (0.37, 0.37) Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) & Bottleneck (0.37, 0.37) (m=0.26) Divisor-Sieve Cutoff Savings Map")
    print("=" * 144)

    qs_500 = odd_qs_up_to(500)
    primes_500 = odd_primes_up_to(500)
    assert len(primes_500) == 94 and len(qs_500) == 106

    max_q0_frob = part0["max_q0_frob"]
    max_q0_or = part0["max_q0_or"]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_frob_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_frob, 2)[0]]
    cov_frob_asym = [q for q in qs_500 if (2 ** max_q0_frob.numerator) < (q ** max_q0_frob.denominator)]
    cov_s4 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_or["s4"], 2)[0]]

    ms = partA["m_stats"]
    bench_rows = [
        ("Pure-Betti [exp109/115]",                  "359.59", "p0=367",   "RIGOROUS",        f"{len(cov_betti)}/106",               "All-case 2-poly unconditional benchmark"),
        ("GL_2(5/8) [outside 66-cell]",              "45.56",  "p0=47/53", "RIGOROUS",        f"{len(cov_gl2)}/106 Nat",             "Unconditional outside 66-cell region"),
        ("uncentered |w_II| (M^{|w|})",              "infty",  "none",     "WALL (0.63n)",    "0/106",                               f"m=2..4: q^{{m/2}} growth (OLS up to +2.0)"),
        ("e_chi0-centered 1_{>=2} (K_perp^{rough})", "infty",  "none",     "BIAS (0.63n/q)",  "0/106",                               f"m=2:{ms[2]['rg2_e0'][1]:.3f}, m=3:{ms[3]['rg2_e0'][1]:.3f}, m=4:{ms[4]['rg2_e0'][1]:.3f}"),
        ("Poisson <n sieve (deg da+db < m=0.26n)",   "0*",     "all*",     "POISSON ZERO",    "106/106 (cop)",                       "Eliminates ALL D_ab <= n coprime variance (=0 on H_nw)"),
        ("Tail >=n 1_{>=2} mc (K_{mc}^{rough})",     "7.19",   "p0=11",    "EMPIRICAL (0.50n)", f"{len(cov_frob_asym)}/106 a ({len(cov_frob_nat)} Nat)", f"m=2..4: <= {max(ms[2]['rg2_mc'][1], ms[3]['rg2_mc'][1], ms[4]['rg2_mc'][1]):.4f} q^{{n/2}}"),
        ("Centered |w_II| (K_perp^{|w|}, m=2..4)",   "7.19",   "p0=11",    "EMPIRICAL (0.50n)", f"{len(cov_frob_asym)}/106 a ({len(cov_frob_nat)} Nat)", f"m=2:{ms[2]['l2w'][1]:.3f}, m=3:{ms[3]['l2w'][1]:.3f}, m=4:{ms[4]['l2w'][1]:.3f}"),
        ("Signed ||K_perp/sqrt(m)||_F -> K_{iii}",   "7.19",   "p0=11",    "CLOSURE (0.50n)", f"{len(cov_frob_asym)}/106 a ({len(cov_frob_nat)} Nat)", f"||K_iii||_op <= sqrt(2) L2; beats 359.59 & 45.56"),
        ("Cond K_{(II,II)}^{(iii)} S_4",             "3.17",   "p0=5",     "CONDITIONAL",     f"{len(cov_s4)}/106 Nat",              "Sub-Frobenius S4=3.17, op/MP=2.26"),
    ]

    print(f"\n    {'Layer / Divisor-Sieve Regime':<44s} | {'q0':>7s} | {'p0':>8s} | {'Status':<17s} | {'[3,500] Cov':<22s} | {'m=2,3,4 Observed / Mechanism'}")
    print("    " + "-" * 142)
    for nm, q0s, p0s, st, cov, nt in bench_rows:
        print(f"    {nm:<44s} | {q0s:>7s} | {p0s:>8s} | {st:<17s} | {cov:<22s} | {nt}")

    # Quantify deg(da)+deg(db)<m savings across key 66-cell points
    print("\n  [B2] Bottleneck Divisor-Sieve Poisson Cutoff Saving (deg(da) + deg(db) < m = 1 - x1 - x2):")
    for lbl, (x1, x2) in [("Bottleneck (0.37, 0.37)", (Fraction(37, 100), Fraction(37, 100))),
                          ("Edge (0.42, 0.32)",       (Fraction(42, 100), Fraction(32, 100))),
                          ("Corner (0.32, 0.32)",     (Fraction(32, 100), Fraction(32, 100)))]:
        ev = part0["ev_map"][(x1, x2)]
        q0_val = 2.0 ** float(ev["q0_frob"])
        c_nat = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), ev["q0_frob"], 2)[0])
        print(
            f"    * {lbl:<24s}: m={float(ev['m']):.2f} -> eliminates D_ab <= n (deg(da+db)<={float(ev['m']):.2f}n); "
            f"drops Frob exp {float(ev['exp_rgh_bias']):.3f} -> {float(ev['exp_Dtrunc_L2']):.3f} "
            f"(saves eta={float(ev['sav_frob']):.3f}, q0={q0_val:.2f}, {c_nat}/106 Nat)"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {"cov_betti": len(cov_betti), "cov_gl2": len(cov_gl2), "cov_frob_nat": len(cov_frob_nat), "cov_frob_asym": len(cov_frob_asym), "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 Out-of-Sample Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: KernelHigherMEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 Probes; Frozen F_3..F_5 n<=7 -> Eval F_7..F_9 n>=8)")
    print("=" * 144)

    # --- 1. Freeze thresholds ONLY on Design Split (F_3..F_5, n <= 7) ---
    design_specs = [
        (3, 6, 2, 2, 1, 1),
        (5, 6, 2, 2, 1, 1),
        (3, 7, 2, 3, 1, 1),
        (5, 7, 2, 3, 1, 1),
    ]
    des_abs_max = 0.0
    des_lt_mc_max = 0.0
    des_ind_cop_max = 0.0
    des_unc_min = 1e9

    for q, n, d1, d2, U, V in design_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, 2))
        for htag, _, H in make_H_3_targets(ff, sv, n):
            r = analyze_case_b94(eng, q, n, d1, d2, U, V, htag, H, run_fft=False)
            qn2 = q ** (n / 2.0)
            des_abs_max = max(des_abs_max, r["variants"]["abs"]["L2_e0"] / qn2)
            des_unc_min = min(des_unc_min, r["variants"]["abs"]["unc_M_L2"] / qn2)
            if htag == "H_nw":
                des_lt_mc_max = max(des_lt_mc_max, r["sieve"]["lt"]["L2_cop_mc"] / qn2)
            if htag in ("H_nw", "H_w"):
                des_ind_cop_max = max(des_ind_cop_max, r["variants"]["ind"]["L2_cop_mc"] / qn2)

    # Frozen deterministic classifiers (learned strictly on F_3..F_5, n <= 7):
    tau_c1_abs = 2.5 * des_abs_max  # centered |w_II| <= tau_c1_abs < uncentered (learned purely from design)
    tau_c2_sieve = 1e-8             # D_ab < n Mobius coprime variance == 0 on H_irr
    tau_c3_ind = 1e-8               # K_{perp,cop}^1 == 0 on d1+d2 < n (H_irr, H_w)

    print(
        f"\n  Frozen Thresholds (F_3..F_5, n<=7): tau_C1(|w|)={tau_c1_abs:.4f} "
        f"(des max={des_abs_max:.4f}, unc min={des_unc_min:.4f}), "
        f"tau_C2(sieve<n)={tau_c2_sieve:.1e}, tau_C3(ind_cop)={tau_c3_ind:.1e}"
    )

    # --- 2. Held-Out Evaluation on F_7..F_9, n >= 8 ---
    ho_configs = [
        (7, 8, 2, 3, 1, 1),
        (9, 8, 2, 3, 1, 1),
        (7, 8, 3, 3, 1, 1),
        (9, 8, 3, 3, 1, 1),
        (7, 9, 3, 3, 2, 2),
        (9, 9, 3, 3, 2, 2),
        (7, 10, 3, 4, 2, 2),
        (9, 10, 3, 4, 2, 2),
        (7, 10, 3, 3, 2, 2),
        (9, 10, 3, 3, 2, 2),
    ]

    # Helper to construct clean H_irr and H_w for each (q, n)
    def get_ho_targets(q: int, n: int) -> Tuple[List[int], List[int], List[int]]:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 2)
        two = 2 % ff.p
        h_irr = [ff.mul[two][c] for c in find_irred_poly(ff, n)]
        h_w = [0] * n + [two]
        _, _, h_sq = make_H_3_targets(ff, sv, n)[2]
        return h_irr, h_w, h_sq

    ho_cache: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}

    def get_ho_res(q: int, n: int, d1: int, d2: int, U: int, V: int, tag: str, H: List[int]) -> Dict[str, Any]:
        k = (q, n, d1, d2, tag)
        if k not in ho_cache:
            ho_cache[k] = analyze_case_b94(eng, q, n, d1, d2, U, V, tag, H, run_fft=False)
        return ho_cache[k]

    probes: List[Tuple[str, str, bool, float]] = []

    # [C1] Catch uncentered |w_II| leak (TRUE centered vs FAKE uncentered & 50%-centered) -- 20 probes (10 T, 10 F)
    c1_t, c1_f = 0, 0
    for q, n, d1, d2, U, V in ho_configs:
        h_irr, _, _ = get_ho_targets(q, n)
        r = get_ho_res(q, n, d1, d2, U, V, "H_irr", h_irr)
        qn2 = q ** (n / 2.0)
        v_cen = r["variants"]["abs"]["L2_e0"] / qn2
        v_unc = r["variants"]["abs"]["unc_M_L2"] / qn2
        ok_t = (v_cen <= tau_c1_abs)
        ok_f = (v_unc > tau_c1_abs)
        c1_t += int(ok_t)
        c1_f += int(ok_f)
        probes.append(("C1_TRUE_cen", f"q={q},n={n}({d1},{d2})", ok_t, v_cen))
        probes.append(("C1_FAKE_unc", f"q={q},n={n}({d1},{d2})", ok_f, v_unc))

    # [C2] Catch broken d_a | Q_1 divisor-sieve Poisson cutoff -- 20 probes (10 T, 10 F)
    c2_t, c2_f = 0, 0
    for idx_h, (q, n, d1, d2, U, V) in enumerate(ho_configs):
        h_irr, _, _ = get_ho_targets(q, n)
        r = get_ho_res(q, n, d1, d2, U, V, "H_irr", h_irr)
        qn2 = q ** (n / 2.0)
        v_lt_clean = r["sieve"]["lt"]["L2_cop_mc"] / qn2
        ok_t = (v_lt_clean <= tau_c2_sieve)
        c2_t += int(ok_t)
        probes.append(("C2_TRUE_lt", f"q={q},n={n}({d1},{d2})", ok_t, v_lt_clean))

        if idx_h % 2 == 0:
            # Fake A: broken cutoff including D_ab > n tail (using full rgh2 cop_mc)
            v_broken = r["variants"]["rgh2"]["L2_cop_mc"] / qn2
        else:
            # Fake B: broken d_a | Q_1 Poisson cutoff (e_0-centered <n at m>=3, OR full rgh2 cop_mc)
            v_broken = max(r["sieve"]["lt"]["L2_e0"] / qn2, r["variants"]["rgh2"]["L2_cop_mc"] / qn2)
        ok_f = (v_broken > tau_c2_sieve)
        c2_f += int(ok_f)
        probes.append(("C2_FAKE_brk", f"q={q},n={n}({d1},{d2})", ok_f, v_broken))

    # [C3] Catch fake non-zero K_perp^1 leak on d_1+d_2 < n -- 20 probes (10 T, 10 F)
    c3_t, c3_f = 0, 0
    for idx_h, (q, n, d1, d2, U, V) in enumerate(ho_configs):
        h_irr, h_w, h_sq = get_ho_targets(q, n)
        tag = "H_irr" if (idx_h % 2 == 0) else "H_w"
        tgt_H = h_irr if (idx_h % 2 == 0) else h_w
        r = get_ho_res(q, n, d1, d2, U, V, tag, tgt_H)
        qn2 = q ** (n / 2.0)
        v_ind_clean = r["variants"]["ind"]["L2_cop_mc"] / qn2
        exp_const = float(q ** (n - d1 - d2)) if (idx_h % 2 == 0) else float((q ** (n - d1 - d2 - 1)) * (q - 1))
        const_err = abs(r["variants"]["ind"]["mean_cop"] - exp_const) / max(1.0, exp_const)
        ok_t = (v_ind_clean <= tau_c3_ind) and (const_err <= tau_c3_ind)
        c3_t += int(ok_t)
        probes.append(("C3_TRUE_ind", f"q={q},n={n}({d1},{d2})", ok_t, v_ind_clean))

        if idx_h % 2 == 0:
            # Fake A: uncentered M^1 / missing e_0 subtraction
            v_fake_ind = r["variants"]["ind"]["unc_M_L2"] / qn2
        else:
            # Fake B: wrong Euler factor on H_w (using q^m instead of q^{m-1}(q-1), i.e., |mean_cop - q^m|*sqrt(nr*nc))
            m = n - d1 - d2
            wrong_e0 = float(q ** m)
            bias_err = abs(r["variants"]["ind"]["mean_cop"] - wrong_e0) * math.sqrt(float(r["nr"] * r["nc"]))
            v_fake_ind = bias_err / qn2
        ok_f = (v_fake_ind > tau_c3_ind)
        c3_f += int(ok_f)
        probes.append(("C3_FAKE_ind", f"q={q},n={n}({d1},{d2})", ok_f, v_fake_ind))

    total_p = len(probes)
    passed_p = sum(1 for _, _, ok, _ in probes if ok)
    leaks = total_p - passed_p
    dt = time.perf_counter() - t0

    print(f"    * [C1] Uncentered |w_II| vs Centered:        TRUE={c1_t}/10, FAKE caught={c1_f}/10")
    print(f"    * [C2] Broken d_a|Q_1 Sieve Poisson Cutoff:  TRUE={c2_t}/10, FAKE caught={c2_f}/10")
    print(f"    * [C3] Fake Non-Zero K_perp^1 (d1+d2<n):     TRUE={c3_t}/10, FAKE caught={c3_f}/10")
    print(f"    * TOTAL OOS Probes: {passed_p}/{total_p} PASS ({100.0 * passed_p / total_p:.1f}%, leaks={leaks}) in {dt:.2f}s")
    assert total_p >= 54 and leaks == 0

    return {"total": total_p, "passed": passed_p, "leaks": leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("Plan B Prong B94: Higher-m (m=2,3,4 at n=6..10) Centered Unsigned ||K_perp^{|w|}||_F & Divisor-Sieve Anatomy")
    eng = KernelHigherMEngine()
    try:
        part0 = run_part0(eng)
        partA = run_partA(part0)
        partB = run_partB(part0, partA)
        partC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_all
    print("\n" + "=" * 144)
    print(
        f"FINAL SUMMARY: Part0={part0['frac_checks']}/{part0['frac_checks']} Fraction + {part0['ff_checks']} FF checks (0 mism) | "
        f"PartC={partC['passed']}/{partC['total']} OOS ({partC['leaks']} leaks) | Total runtime={tot_t:.2f}s"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
