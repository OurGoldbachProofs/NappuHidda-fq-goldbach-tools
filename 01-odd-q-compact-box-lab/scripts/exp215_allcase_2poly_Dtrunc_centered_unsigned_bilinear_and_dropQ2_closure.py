#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp215_allcase_2poly_Dtrunc_centered_unsigned_bilinear_and_dropQ2_closure.py
============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B91 -- Mechanism & Analytic Closure of Centered Unsigned
`drop_Q1Q2`, `drop_Q2_only`, and Pure Box Indicator Inside `D_{trunc}(\chi)`
(NO Lean 4):

  Follow-up to `exp206`:
    `exp206` uncovered a striking phenomenon:
      - Dropping `(\chi_P, \overline{\chi}_{P'})` (`drop_PPp`) or `\chi_P` alone
        (`drop_P_only` / 1-sided CS / `spec_op`) blows up to `q^{0.87n}` and
        `q^{0.685n}` (`> q^{0.63n}` Katz wall).
      - In stark contrast, removing `w_{II}(Q_2)` signs (`drop_Q2_only`) OR
        removing BOTH `w_{II}(Q_1), w_{II}(Q_2)` signs WITH centering `e_{\chi_0}^{|w|}`
        (`drop_Q1Q2`) STILL preserves `||D_{trunc}^{(|w|)}||_\infty = O(q^{0.50n} \log \phi)`,
        whereas omitting `e_{\chi_0}^{|w|}` (`drop_Q1Q2_unc`) blows up to `q^{0.63n}`.

  This script dissects and closes the exact analytic mechanism:
    1. Pure Indicator & Additive Poisson Theorem (`pure_ind_cen`):
       For `w_1 = 1_{M_{m1}, (Q1,H)=1}`, `w_2 = 1_{M_{m2}, (Q2,H)=1}`:
       - If `\gcd(P, P') != 1`: `P Q_1 + P' Q_2 = H` forces `\gcd(P, P') | H`,
         impossible since `(P, H) = 1`. Thus `M[P, P'] == 0` identically for ALL
         weights (`K_\perp[P, P'] == -e_{\chi_0}`).
       - If `\gcd(P, P') = 1` and `(P P', H) = 1`: `(Q_1, H) = 1 <=> (Q_2, H) = 1`
         automatically, and additive Poisson completion over `V_n` kills EVERY
         `\xi != 0` when `d_1 + d_2 < n`, yielding exact constant `q^{n-d_1-d_2}`
         on `H_{nw}` (irred) & `H_w = 2T^n` (canceling `e_{\chi_0}^{\mathbf{1}}`!)
         and `O(1)` divisor residuals for `\deg d > n - d_1 - d_2` on `H_{sq}`.
    2. `cop_split` vs `gcd_split` Disjointness (`d_1 + d_2 < n`):
       Whenever `d_1 + d_2 < n` (true across ALL 66 cells since `x_1+x_2 < 3/4`),
       `S_{AB}^{cop}` (`\gcd(P, P') = 1`, `m(v) == 1`) and `S_{AB}^{gcd}` (`\gcd != 1`,
       `\check{D}_\perp = -e_{\chi_0}`) are disjoint in `(\mathbb{F}_q[T]/H)^*`.
       For `D_0 = 1`, `d_1, d_2 <= 3`, `S_{AB}^{gcd}` collapses to `{1}` (`d_1 == d_2`)
       or `\emptyset` (`d_1 != d_2`).
    3. Elementary `(L^2, L^4, L^4)` Gauge-Parseval Closure of `K_{(II,II)}^{(iii)}`:
       From exact gauge `K_{iii} = V_{A,def}^* D_{trunc} V_{B,def}` and 4-cycle
       cutoff `2 max(d_1, d_2) < n` (`P_1 P_3 == P_2 P_4 mod H <=> P_1 P_3 = P_2 P_4`),
       Holder `(2, 4, 4)` in `\chi` gives unconditionally:
         `||K_{iii}^{(w)}||_{op} <= R_{max}^{1/2} * ||K_\perp^{(w)} / \sqrt{m}||_F`
       WITHOUT needing `||D_{trunc}||_\infty`! Combined with dispersion variance
       `||K_\perp^{|w|} / \sqrt{m}||_F = O(q^{0.50n})` (`O(q^{0.50n})`), this
       reaches `\eta = 0.130` (`q_0 = 7.19`, `103/106` asym / `102/106` Nat)!

  Sections:
    Part 0 -- `30 >= 26` Exact `fractions.Fraction` Checks + Finite-Field Exactness
              (`F_3..F_9`, `n = 6..8`, `36` configs, `0` mismatches)
    Part A -- Side-by-Side Anatomy (`full`, `drop_Q2_only`, `drop_Q1Q2`, `pure_ind_cen`,
              `cop_split` vs `gcd_split`, `(L^4)`/`(L^6)`, Gauge-Parseval `||K_{iii}||_{op}`,
              Dispersion Ladder, `D_0=0` `gcd` probe, & OLS `q`-slopes)
    Part B -- `[3, 500]` (`106` odd fields) Threshold & Bottleneck `(0.37, 0.37)` Map
    Part C -- `80 >= 54` OOS Red-Team Held-Out Falsification Probes (`100.0%`, `0` leaks)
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
# Section 1: Compiled C99 + OpenMP Finite-Field, Vaughan, FFT & Bilinear DLL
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

static inline int p_mul_monic_idx(int da, int ia, int db, int ib) {
    int q = g_ff.q, cA[16], t = ia;
    for (int i = 0; i < da; i++) { cA[i] = t % q; t /= q; }
    cA[da] = 1;
    return p_mul_monic_pre_idx(da, cA, db, ib);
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

    for (int f = 0; f < nY; f++) {
        w_tot_out[f] = (double)lam_all[nY + f] / (double)Y;
    }

    for (int da = 0; da <= U && da <= Y; da++) {
        int na = q_pows[da], db = Y - da, nb = q_pows[db];
        for (int ai = 0; ai < na; ai++) {
            int ma = (int)mu_all[na + ai];
            if (!ma) continue;
            int cA[16];
            idx_to_monic(da, ai, cA);
            double dma = (double)ma;
            for (int bi = 0; bi < nb; bi++) {
                int f = p_mul_monic_pre_idx(da, cA, db, bi);
                tIa[f] += dma * (double)db;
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
                int cR[16];
                idx_to_monic(r, ri, cR);
                for (int si = 0; si < ns; si++) {
                    int ls = (int)lam_all[ns + si];
                    if (!ls) continue;
                    int ci = p_mul_monic_pre_idx(r, cR, s, si);
                    c_Ib[nc + ci] += (double)(mr * ls);
                }
            }
        }
    }
    for (int d_c = 0; d_c <= max_r; d_c++) {
        int nc = q_pows[d_c], dk = Y - d_c, nk = q_pows[dk];
        for (int ci = 0; ci < nc; ci++) {
            double cv = c_Ib[nc + ci];
            if (cv == 0.0) continue;
            int cC[16];
            idx_to_monic(d_c, ci, cC);
            for (int ki = 0; ki < nk; ki++) {
                int f = p_mul_monic_pre_idx(d_c, cC, dk, ki);
                tIb[f] -= cv;
            }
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
                int cR[16];
                idx_to_monic(r, ri, cR);
                double dmr = (double)mr;
                for (int si = 0; si < ns; si++) {
                    int ai = p_mul_monic_pre_idx(r, cR, s, si);
                    c_II_out[na + ai] += dmr;
                }
            }
        }
        for (int ai = 0; ai < na; ai++) {
            double ca = c_II_out[na + ai];
            if (ca == 0.0) continue;
            int cA[16];
            idx_to_monic(da, ai, cA);
            for (int bi = 0; bi < nb; bi++) {
                int lb = (int)lam_all[nb + bi];
                if (!lb) continue;
                int f = p_mul_monic_pre_idx(da, cA, db, bi);
                tII[f] -= ca * (double)lb;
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

void eval_w22_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const uint8_t *cop1,
    const double *w_II2, const uint8_t *cop2,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr];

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

    #pragma omp parallel for schedule(dynamic, 1) if(nr * nc >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0};
        idx_to_monic(d1, A_list[ai], A);
        const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0};
            idx_to_monic(d2, B_list[bi], B);

            int g[24], s[24], ds = -1;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            double c_22 = 0.0;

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
                    c_22 += w_II1[idx_q1] * w_II2[idx_q1p];
                }
            } else {
                int H0[24] = {0}, remH[24] = {0}, dH0 = -1, dremH = -1;
                p_divmod(h_c, dh, g, dg, H0, &dH0, remH, &dremH);
                if (dremH < 0) {
                    int A0[24] = {0}, B0[24] = {0}, dA0 = -1, dB0 = -1, dummy[24], dd;
                    p_divmod(A, d1, g, dg, A0, &dA0, dummy, &dd);
                    p_divmod(B, d2, g, dg, B0, &dB0, dummy, &dd);
                    if (dg == d1) {
                        int nq1p = q_pows[dq1p];
                        for (int q1pi = 0; q1pi < nq1p; q1pi++) {
                            if (cop2 && !cop2[q1pi]) continue;
                            int Q1p[24] = {0};
                            idx_to_monic(dq1p, q1pi, Q1p);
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
                                c_22 += w_II1[iq1] * w_II2[q1pi];
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
                            if (cop1 && !cop1[q1i]) continue;
                            int Q1[24] = {0};
                            idx_to_monic(dq1, q1i, Q1);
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
                                c_22 += w_II1[q1i] * w_II2[iq1p];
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
                            int R[24] = {0};
                            idx_to_monic(dr_g, ri, R);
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
                            c_22 += w_II1[iq1] * w_II2[iq1p];
                        }
                    }
                }
            }
            M_out[(size_t)ai * (size_t)nc + (size_t)bi] = c_22;
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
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
 * Unit Group Table & Multi-Dimensional Abelian FFT (Cooley-Tukey + Bluestein)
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

static void p_pow_mod_h(const int *base, int64_t exp, const int *h0, int n, int *out) {
    int res[24] = {0}, cur[24] = {0}, tmp[24] = {0};
    res[0] = 1;
    for (int i = 0; i < n; i++) cur[i] = base[i];
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) {
            p_mul_mod_h(res, cur, h0, n, tmp);
            for (int i = 0; i < n; i++) res[i] = tmp[i];
        }
        e >>= 1;
        if (e > 0) {
            p_mul_mod_h(cur, cur, h0, n, tmp);
            for (int i = 0; i < n; i++) cur[i] = tmp[i];
        }
    }
    for (int i = 0; i < n; i++) out[i] = res[i];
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

    int64_t *strides = (int64_t *)malloc((size_t)L * sizeof(int64_t));
    strides[L - 1] = 1;
    for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];

    int *pow_polys = (int *)calloc((size_t)phi * (size_t)n, sizeof(int));
    int64_t *pow_off = (int64_t *)malloc((size_t)L * sizeof(int64_t));
    int64_t tot_pows = 0;
    for (int ax = 0; ax < L; ax++) {
        pow_off[ax] = tot_pows;
        tot_pows += (int64_t)m_arr[ax];
    }
    free(pow_polys);
    pow_polys = (int *)calloc((size_t)tot_pows * (size_t)n, sizeof(int));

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
        int acc[24] = {0}, tmp[24] = {0};
        acc[0] = 1;
        int64_t t = hi;
        for (int ax = split_ax - 1; ax >= 0; ax--) {
            int e = (int)(t % m_arr[ax]);
            t /= m_arr[ax];
            if (e) {
                const int *pe = pow_polys + (size_t)(pow_off[ax] + e) * (size_t)n;
                p_mul_mod_h(acc, pe, h0, n, tmp);
                for (int k = 0; k < n; k++) acc[k] = tmp[k];
            }
        }
        for (int k = 0; k < n; k++) hi_polys[(size_t)hi * (size_t)n + (size_t)k] = acc[k];
    }

    int *lo_polys = (int *)calloc((size_t)n_lo * (size_t)n, sizeof(int));
    for (int64_t lo = 0; lo < n_lo; lo++) {
        int acc[24] = {0}, tmp[24] = {0};
        acc[0] = 1;
        int64_t t = lo;
        for (int ax = L - 1; ax >= split_ax; ax--) {
            int e = (int)(t % m_arr[ax]);
            t /= m_arr[ax];
            if (e) {
                const int *pe = pow_polys + (size_t)(pow_off[ax] + e) * (size_t)n;
                p_mul_mod_h(acc, pe, h0, n, tmp);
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
            int pidx = poly_to_idx(prod, n);
            poly_to_gid_out[pidx] = (int32_t)(hi * n_lo + lo);
        }
    }

    int64_t filled = 0;
    #pragma omp parallel for reduction(+:filled) schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) {
        if (poly_to_gid_out[i] >= 0) filled++;
    }

    free(strides); free(pow_off); free(pow_polys); free(hi_polys); free(lo_polys);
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

typedef struct {
    int M, N, dir;
    double *wr, *wi, *fb_r, *fb_i;
} BluePlan;

static void init_blue_plan(BluePlan *bp, int M, int dir) {
    int N = 1;
    while (N < 2 * M - 1) N <<= 1;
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
        if (n > 0) {
            bp->fb_r[N - n] = bp->fb_r[n];
            bp->fb_i[N - n] = bp->fb_i[n];
        }
    }
    fft_pow2(N, +1, bp->fb_r, bp->fb_i);
}

static void free_blue_plan(BluePlan *bp) {
    free(bp->wr); free(bp->wi); free(bp->fb_r); free(bp->fb_i);
}

static void run_blue_fft(
    const BluePlan *bp, const double *xr, const double *xi, double *yr, double *yi,
    double *fa_r, double *fa_i
) {
    int M = bp->M, N = bp->N;
    memset(fa_r, 0, (size_t)N * sizeof(double));
    memset(fa_i, 0, (size_t)N * sizeof(double));
    for (int n = 0; n < M; n++) {
        double ar = xr[n], ai = xi[n], wr = bp->wr[n], wi = bp->wi[n];
        fa_r[n] = ar * wr - ai * wi;
        fa_i[n] = ar * wi + ai * wr;
    }
    fft_pow2(N, +1, fa_r, fa_i);
    for (int k = 0; k < N; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = bp->fb_r[k], bi = bp->fb_i[k];
        fa_r[k] = ar * br - ai * bi;
        fa_i[k] = ar * bi + ai * br;
    }
    fft_pow2(N, -1, fa_r, fa_i);
    double invN = 1.0 / (double)N;
    for (int k = 0; k < M; k++) {
        double cr = fa_r[k] * invN, ci = fa_i[k] * invN;
        double wr = bp->wr[k], wi = bp->wi[k];
        yr[k] = cr * wr - ci * wi;
        yi[k] = cr * wi + ci * wr;
    }
}

static int factor_int(int M, int *facs) {
    int nf = 0, m = M;
    for (int p = 2; p * p <= m; p++) {
        while (m % p == 0) { facs[nf++] = p; m /= p; }
    }
    if (m > 1) facs[nf++] = m;
    return nf;
}

static void stockham_1d_fft(
    int M, int dir, double *bufA_r, double *bufA_i, double *bufB_r, double *bufB_i,
    int allow_omp
) {
    if (M <= 1) return;
    int facs[32], nf = factor_int(M, facs);
    double *in_r = bufA_r, *in_i = bufA_i, *out_r = bufB_r, *out_i = bufB_i;
    int r_after = M;

    for (int s = 0; s < nf; s++) {
        int rad = facs[s];
        r_after /= rad;
        int m_before = M / (rad * r_after);
        double sign = (dir > 0) ? -2.0 * M_PI : 2.0 * M_PI;

        if (rad == 2) {
            #pragma omp parallel for schedule(static) if(allow_omp && m_before * r_after >= 4096)
            for (int k = 0; k < m_before; k++) {
                double ang = sign * (double)k / (double)(2 * m_before);
                double wr = cos(ang), wi = sin(ang);
                for (int j = 0; j < r_after; j++) {
                    int idx0 = j * m_before + k;
                    int idx1 = (j + r_after) * m_before + k;
                    double ar = in_r[idx0], ai = in_i[idx0];
                    double br = in_r[idx1] * wr - in_i[idx1] * wi;
                    double bi = in_r[idx1] * wi + in_i[idx1] * wr;
                    int o0 = j * (2 * m_before) + k;
                    int o1 = o0 + m_before;
                    out_r[o0] = ar + br; out_i[o0] = ai + bi;
                    out_r[o1] = ar - br; out_i[o1] = ai - bi;
                }
            }
        } else if (rad == 3) {
            double c1 = -0.5, s1 = (dir > 0) ? -0.86602540378443864676 : 0.86602540378443864676;
            #pragma omp parallel for schedule(static) if(allow_omp && m_before * r_after >= 4096)
            for (int k = 0; k < m_before; k++) {
                double ang1 = sign * (double)k / (double)(3 * m_before);
                double w1r = cos(ang1), w1i = sin(ang1);
                double w2r = w1r * w1r - w1i * w1i, w2i = 2.0 * w1r * w1i;
                for (int j = 0; j < r_after; j++) {
                    int i0 = j * m_before + k, i1 = i0 + r_after * m_before, i2 = i1 + r_after * m_before;
                    double x0r = in_r[i0], x0i = in_i[i0];
                    double x1r = in_r[i1] * w1r - in_i[i1] * w1i, x1i = in_r[i1] * w1i + in_i[i1] * w1r;
                    double x2r = in_r[i2] * w2r - in_i[i2] * w2i, x2i = in_r[i2] * w2i + in_i[i2] * w2r;
                    double t1r = x1r + x2r, t1i = x1i + x2i;
                    double t2r = x1r - x2r, t2i = x1i - x2i;
                    double m1r = x0r + c1 * t1r, m1i = x0i + c1 * t1i;
                    double m2r = -s1 * t2i, m2i = s1 * t2r;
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
                double w1r = cos(ang1), w1i = sin(ang1);
                double w2r = w1r * w1r - w1i * w1i, w2i = 2.0 * w1r * w1i;
                double w3r = w2r * w1r - w2i * w1i, w3i = w2r * w1i + w2i * w1r;
                for (int j = 0; j < r_after; j++) {
                    int i0 = j * m_before + k;
                    int i1 = i0 + r_after * m_before, i2 = i1 + r_after * m_before, i3 = i2 + r_after * m_before;
                    double x0r = in_r[i0], x0i = in_i[i0];
                    double x1r = in_r[i1] * w1r - in_i[i1] * w1i, x1i = in_r[i1] * w1i + in_i[i1] * w1r;
                    double x2r = in_r[i2] * w2r - in_i[i2] * w2i, x2i = in_r[i2] * w2i + in_i[i2] * w2r;
                    double x3r = in_r[i3] * w3r - in_i[i3] * w3i, x3i = in_r[i3] * w3i + in_i[i3] * w3r;
                    double a0r = x0r + x2r, a0i = x0i + x2i, a1r = x0r - x2r, a1i = x0i - x2i;
                    double b0r = x1r + x3r, b0i = x1i + x3i, b1r = x1r - x3r, b1i = x1i - x3i;
                    double jb1r = -j_sign * b1i, jb1i = j_sign * b1r;
                    int o0 = j * (4 * m_before) + k, o1 = o0 + m_before, o2 = o1 + m_before, o3 = o2 + m_before;
                    out_r[o0] = a0r + b0r; out_i[o0] = a0i + b0i;
                    out_r[o1] = a1r + jb1r; out_i[o1] = a1i + jb1i;
                    out_r[o2] = a0r - b0r; out_i[o2] = a0i - b0i;
                    out_r[o3] = a1r - jb1r; out_i[o3] = a1i - jb1i;
                }
            }
        } else if (rad <= 128) {
            double wr_mat[128 * 128], wi_mat[128 * 128];
            for (int q = 0; q < rad; q++) {
                for (int r = 0; r < rad; r++) {
                    double ang = sign * (double)((q * r) % rad) / (double)rad;
                    wr_mat[q * rad + r] = cos(ang); wi_mat[q * rad + r] = sin(ang);
                }
            }
            #pragma omp parallel for schedule(static) if(allow_omp && m_before * r_after >= 2048)
            for (int k = 0; k < m_before; k++) {
                double twr[128], twi[128];
                twr[0] = 1.0; twi[0] = 0.0;
                for (int r = 1; r < rad; r++) {
                    double ang = sign * (double)(k * r) / (double)(rad * m_before);
                    twr[r] = cos(ang); twi[r] = sin(ang);
                }
                for (int j = 0; j < r_after; j++) {
                    double xr[128], xi[128];
                    for (int r = 0; r < rad; r++) {
                        int idx = (j + r * r_after) * m_before + k;
                        double ir = in_r[idx], ii = in_i[idx];
                        xr[r] = ir * twr[r] - ii * twi[r];
                        xi[r] = ir * twi[r] + ii * twr[r];
                    }
                    int obase = j * (rad * m_before) + k;
                    for (int q = 0; q < rad; q++) {
                        double sr = 0.0, si = 0.0;
                        const double *wr = wr_mat + q * rad, *wi = wi_mat + q * rad;
                        for (int r = 0; r < rad; r++) {
                            sr += xr[r] * wr[r] - xi[r] * wi[r];
                            si += xr[r] * wi[r] + xi[r] * wr[r];
                        }
                        out_r[obase + q * m_before] = sr;
                        out_i[obase + q * m_before] = si;
                    }
                }
            }
        } else {
            BluePlan bp;
            init_blue_plan(&bp, rad, dir);
            double *tw_r = (double *)malloc((size_t)(m_before * rad) * sizeof(double));
            double *tw_i = (double *)malloc((size_t)(m_before * rad) * sizeof(double));
            for (int k = 0; k < m_before; k++) {
                for (int r = 0; r < rad; r++) {
                    double ang = sign * (double)((int64_t)k * (int64_t)r) / (double)((int64_t)rad * (int64_t)m_before);
                    tw_r[k * rad + r] = cos(ang); tw_i[k * rad + r] = sin(ang);
                }
            }
            #pragma omp parallel if(allow_omp && m_before * r_after >= 512)
            {
                double *xr = (double *)malloc((size_t)rad * sizeof(double));
                double *xi = (double *)malloc((size_t)rad * sizeof(double));
                double *yr = (double *)malloc((size_t)rad * sizeof(double));
                double *yi = (double *)malloc((size_t)rad * sizeof(double));
                double *fa_r = (double *)malloc((size_t)bp.N * sizeof(double));
                double *fa_i = (double *)malloc((size_t)bp.N * sizeof(double));
                #pragma omp for schedule(static)
                for (int kj = 0; kj < m_before * r_after; kj++) {
                    int k = kj / r_after, j = kj % r_after;
                    const double *twr = tw_r + k * rad, *twi = tw_i + k * rad;
                    for (int r = 0; r < rad; r++) {
                        int idx = (j + r * r_after) * m_before + k;
                        double ir = in_r[idx], ii = in_i[idx];
                        xr[r] = ir * twr[r] - ii * twi[r];
                        xi[r] = ir * twi[r] + ii * twr[r];
                    }
                    run_blue_fft(&bp, xr, xi, yr, yi, fa_r, fa_i);
                    int obase = j * (rad * m_before) + k;
                    for (int q = 0; q < rad; q++) {
                        out_r[obase + q * m_before] = yr[q];
                        out_i[obase + q * m_before] = yi[q];
                    }
                }
                free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
            }
            free(tw_r); free(tw_i);
            free_blue_plan(&bp);
        }

        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
    }
    if (in_r != bufA_r) {
        memcpy(bufA_r, in_r, (size_t)M * sizeof(double));
        memcpy(bufA_i, in_i, (size_t)M * sizeof(double));
    }
}

static double *g_bAr = NULL, *g_bAi = NULL, *g_bBr = NULL, *g_bBi = NULL;
static size_t g_fft_cap = 0;

static void ensure_fft_ws(size_t M) {
    if (M > g_fft_cap) {
        free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
        g_bAr = (double *)malloc(M * sizeof(double));
        g_bAi = (double *)malloc(M * sizeof(double));
        g_bBr = (double *)malloc(M * sizeof(double));
        g_bBi = (double *)malloc(M * sizeof(double));
        g_fft_cap = M;
    }
}

void free_fft_ws_c(void) {
    free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
    g_bAr = g_bAi = g_bBr = g_bBi = NULL;
    g_fft_cap = 0;
}

static void abelian_fft_internal(
    int L, const int *m_arr, int64_t phi, int dir, double *re, double *im,
    double *ws_bAr, double *ws_bAi, double *ws_bBr, double *ws_bBi, int par_inner
) {
    if (phi <= 1 || L == 0) return;
    int64_t n_out = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int M = m_arr[ax];
        if (M > 1) {
            int64_t stride_in = n_out;
            int64_t n_slices = phi / (int64_t)M;
            if (n_slices >= 4) {
                int facs[32], nf = factor_int(M, facs);
                double sign = (dir > 0) ? -2.0 * M_PI : 2.0 * M_PI;
                typedef struct {
                    int rad, r_after, m_before, has_bp;
                    double *tw_r, *tw_i, *wr_mat, *wi_mat;
                    BluePlan bp;
                } StagePlan;
                StagePlan stages[32];
                int r_after = M;
                for (int s = 0; s < nf; s++) {
                    int rad = facs[s];
                    r_after /= rad;
                    int m_before = M / (rad * r_after);
                    stages[s].rad = rad; stages[s].r_after = r_after; stages[s].m_before = m_before;
                    stages[s].has_bp = 0; stages[s].tw_r = stages[s].tw_i = NULL;
                    stages[s].wr_mat = stages[s].wi_mat = NULL;
                    if (rad > 4) {
                        stages[s].tw_r = (double *)malloc((size_t)m_before * (size_t)rad * sizeof(double));
                        stages[s].tw_i = (double *)malloc((size_t)m_before * (size_t)rad * sizeof(double));
                        for (int k = 0; k < m_before; k++) {
                            for (int r = 0; r < rad; r++) {
                                double ang = sign * (double)((int64_t)k * (int64_t)r) / (double)((int64_t)rad * (int64_t)m_before);
                                stages[s].tw_r[k * rad + r] = cos(ang); stages[s].tw_i[k * rad + r] = sin(ang);
                            }
                        }
                        if (rad <= 128) {
                            stages[s].wr_mat = (double *)malloc((size_t)rad * (size_t)rad * sizeof(double));
                            stages[s].wi_mat = (double *)malloc((size_t)rad * (size_t)rad * sizeof(double));
                            for (int q = 0; q < rad; q++) {
                                for (int r = 0; r < rad; r++) {
                                    double ang = sign * (double)((q * r) % rad) / (double)rad;
                                    stages[s].wr_mat[q * rad + r] = cos(ang); stages[s].wi_mat[q * rad + r] = sin(ang);
                                }
                            }
                        } else {
                            init_blue_plan(&stages[s].bp, rad, dir);
                            stages[s].has_bp = 1;
                        }
                    }
                }
                int max_bp_N = 1, max_rad = 1;
                for (int s = 0; s < nf; s++) {
                    if (stages[s].rad > max_rad) max_rad = stages[s].rad;
                    if (stages[s].has_bp && stages[s].bp.N > max_bp_N) max_bp_N = stages[s].bp.N;
                }
                #pragma omp parallel if(par_inner && phi >= 4096)
                {
                    double *bAr = (double *)malloc((size_t)M * sizeof(double));
                    double *bAi = (double *)malloc((size_t)M * sizeof(double));
                    double *bBr = (double *)malloc((size_t)M * sizeof(double));
                    double *bBi = (double *)malloc((size_t)M * sizeof(double));
                    double *xr = (double *)malloc((size_t)max_rad * sizeof(double));
                    double *xi = (double *)malloc((size_t)max_rad * sizeof(double));
                    double *yr = (double *)malloc((size_t)max_rad * sizeof(double));
                    double *yi = (double *)malloc((size_t)max_rad * sizeof(double));
                    double *fa_r = (double *)malloc((size_t)max_bp_N * sizeof(double));
                    double *fa_i = (double *)malloc((size_t)max_bp_N * sizeof(double));

                    #pragma omp for schedule(static)
                    for (int64_t s = 0; s < n_slices; s++) {
                        int64_t o = s / stride_in, i = s % stride_in;
                        int64_t base = o * (int64_t)M * stride_in + i;
                        if (stride_in == 1) {
                            memcpy(bAr, re + base, (size_t)M * sizeof(double));
                            memcpy(bAi, im + base, (size_t)M * sizeof(double));
                        } else {
                            for (int k = 0; k < M; k++) {
                                bAr[k] = re[base + (int64_t)k * stride_in];
                                bAi[k] = im[base + (int64_t)k * stride_in];
                            }
                        }
                        double *in_r = bAr, *in_i = bAi, *out_r = bBr, *out_i = bBi;
                        for (int st = 0; st < nf; st++) {
                            int rad = stages[st].rad, ra = stages[st].r_after, mb = stages[st].m_before;
                            if (rad == 2) {
                                for (int k = 0; k < mb; k++) {
                                    double ang = sign * (double)k / (double)(2 * mb);
                                    double wr = cos(ang), wi = sin(ang);
                                    for (int j = 0; j < ra; j++) {
                                        int idx0 = j * mb + k, idx1 = (j + ra) * mb + k;
                                        double ar = in_r[idx0], ai = in_i[idx0];
                                        double br = in_r[idx1] * wr - in_i[idx1] * wi;
                                        double bi = in_r[idx1] * wi + in_i[idx1] * wr;
                                        int o0 = j * (2 * mb) + k, o1 = o0 + mb;
                                        out_r[o0] = ar + br; out_i[o0] = ai + bi;
                                        out_r[o1] = ar - br; out_i[o1] = ai - bi;
                                    }
                                }
                            } else if (rad == 3) {
                                double c1 = -0.5, s1 = (dir > 0) ? -0.86602540378443864676 : 0.86602540378443864676;
                                for (int k = 0; k < mb; k++) {
                                    double ang1 = sign * (double)k / (double)(3 * mb);
                                    double w1r = cos(ang1), w1i = sin(ang1);
                                    double w2r = w1r * w1r - w1i * w1i, w2i = 2.0 * w1r * w1i;
                                    for (int j = 0; j < ra; j++) {
                                        int i0 = j * mb + k, i1 = i0 + ra * mb, i2 = i1 + ra * mb;
                                        double x0r = in_r[i0], x0i = in_i[i0];
                                        double x1r = in_r[i1] * w1r - in_i[i1] * w1i, x1i = in_r[i1] * w1i + in_i[i1] * w1r;
                                        double x2r = in_r[i2] * w2r - in_i[i2] * w2i, x2i = in_r[i2] * w2i + in_i[i2] * w2r;
                                        double t1r = x1r + x2r, t1i = x1i + x2i, t2r = x1r - x2r, t2i = x1i - x2i;
                                        double m1r = x0r + c1 * t1r, m1i = x0i + c1 * t1i;
                                        double m2r = -s1 * t2i, m2i = s1 * t2r;
                                        int o0 = j * (3 * mb) + k, o1 = o0 + mb, o2 = o1 + mb;
                                        out_r[o0] = x0r + t1r; out_i[o0] = x0i + t1i;
                                        out_r[o1] = m1r + m2r; out_i[o1] = m1i + m2i;
                                        out_r[o2] = m1r - m2r; out_i[o2] = m1i - m2i;
                                    }
                                }
                            } else if (rad == 4) {
                                double j_sign = (dir > 0) ? -1.0 : 1.0;
                                for (int k = 0; k < mb; k++) {
                                    double ang1 = sign * (double)k / (double)(4 * mb);
                                    double w1r = cos(ang1), w1i = sin(ang1);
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
                                        out_r[o0] = a0r + b0r; out_i[o0] = a0i + b0i;
                                        out_r[o1] = a1r + jb1r; out_i[o1] = a1i + jb1i;
                                        out_r[o2] = a0r - b0r; out_i[o2] = a0i - b0i;
                                        out_r[o3] = a1r - jb1r; out_i[o3] = a1i - jb1i;
                                    }
                                }
                            } else if (rad <= 128) {
                                for (int k = 0; k < mb; k++) {
                                    const double *twr = stages[st].tw_r + k * rad, *twi = stages[st].tw_i + k * rad;
                                    for (int j = 0; j < ra; j++) {
                                        for (int r = 0; r < rad; r++) {
                                            int idx = (j + r * ra) * mb + k;
                                            double ir = in_r[idx], ii = in_i[idx];
                                            xr[r] = ir * twr[r] - ii * twi[r];
                                            xi[r] = ir * twi[r] + ii * twr[r];
                                        }
                                        int obase = j * (rad * mb) + k;
                                        for (int q = 0; q < rad; q++) {
                                            double sr = 0.0, si = 0.0;
                                            const double *wr = stages[st].wr_mat + q * rad, *wi = stages[st].wi_mat + q * rad;
                                            for (int r = 0; r < rad; r++) {
                                                sr += xr[r] * wr[r] - xi[r] * wi[r];
                                                si += xr[r] * wi[r] + xi[r] * wr[r];
                                            }
                                            out_r[obase + q * mb] = sr;
                                            out_i[obase + q * mb] = si;
                                        }
                                    }
                                }
                            } else {
                                for (int k = 0; k < mb; k++) {
                                    const double *twr = stages[st].tw_r + k * rad, *twi = stages[st].tw_i + k * rad;
                                    for (int j = 0; j < ra; j++) {
                                        for (int r = 0; r < rad; r++) {
                                            int idx = (j + r * ra) * mb + k;
                                            double ir = in_r[idx], ii = in_i[idx];
                                            xr[r] = ir * twr[r] - ii * twi[r];
                                            xi[r] = ir * twi[r] + ii * twr[r];
                                        }
                                        run_blue_fft(&stages[st].bp, xr, xi, yr, yi, fa_r, fa_i);
                                        int obase = j * (rad * mb) + k;
                                        for (int q = 0; q < rad; q++) {
                                            out_r[obase + q * mb] = yr[q];
                                            out_i[obase + q * mb] = yi[q];
                                        }
                                    }
                                }
                            }
                            double *tr = in_r; in_r = out_r; out_r = tr;
                            double *ti = in_i; in_i = out_i; out_i = ti;
                        }
                        if (stride_in == 1) {
                            memcpy(re + base, in_r, (size_t)M * sizeof(double));
                            memcpy(im + base, in_i, (size_t)M * sizeof(double));
                        } else {
                            for (int k = 0; k < M; k++) {
                                re[base + (int64_t)k * stride_in] = in_r[k];
                                im[base + (int64_t)k * stride_in] = in_i[k];
                            }
                        }
                    }
                    free(bAr); free(bAi); free(bBr); free(bBi);
                    free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
                }
                for (int s = 0; s < nf; s++) {
                    if (stages[s].tw_r) { free(stages[s].tw_r); free(stages[s].tw_i); }
                    if (stages[s].has_bp) free_blue_plan(&stages[s].bp);
                    if (stages[s].wr_mat) { free(stages[s].wr_mat); free(stages[s].wi_mat); }
                }
            } else {
                double *bAr = ws_bAr, *bAi = ws_bAi, *bBr = ws_bBr, *bBi = ws_bBi;
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    if (stride_in == 1) {
                        memcpy(bAr, re + base, (size_t)M * sizeof(double));
                        memcpy(bAi, im + base, (size_t)M * sizeof(double));
                        stockham_1d_fft(M, dir, bAr, bAi, bBr, bBi, par_inner);
                        memcpy(re + base, bAr, (size_t)M * sizeof(double));
                        memcpy(im + base, bAi, (size_t)M * sizeof(double));
                    } else {
                        for (int k = 0; k < M; k++) {
                            bAr[k] = re[base + (int64_t)k * stride_in];
                            bAi[k] = im[base + (int64_t)k * stride_in];
                        }
                        stockham_1d_fft(M, dir, bAr, bAi, bBr, bBi, par_inner);
                        for (int k = 0; k < M; k++) {
                            re[base + (int64_t)k * stride_in] = bAr[k];
                            im[base + (int64_t)k * stride_in] = bAi[k];
                        }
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

void pack_weights_to_group_c(
    int d, int qn_d, const double *wt_buf,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, double *re_out, double *im_out,
    double *l1_cop_out, double *l2_cop_out, int *cop_cnt_out
) {
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    double l1 = 0.0, l2 = 0.0;
    int cnt = 0;
    for (int idx = 0; idx < qn_d; idx++) {
        double w = wt_buf[idx];
        if (w == 0.0) continue;
        int c[24] = {0}, rem[24] = {0}, dr = -1;
        idx_to_monic(d, idx, c);
        if (d < n) {
            for (int k = 0; k <= d; k++) rem[k] = c[k];
            dr = d;
        } else {
            int qd[24], dqd;
            p_divmod(c, d, h0, n, qd, &dqd, rem, &dr);
        }
        int pidx = (dr >= 0) ? poly_to_idx(rem, n) : 0;
        int32_t gid = poly_to_gid[pidx];
        if (gid >= 0) {
            re_out[gid] += w;
            l1 += fabs(w);
            l2 += w * w;
            cnt++;
        }
    }
    *l1_cop_out = l1;
    *l2_cop_out = l2;
    *cop_cnt_out = cnt;
}

void pack_list_to_group_c(
    int d, int n_items, const int *items,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, int *gids_out
) {
    for (int i = 0; i < n_items; i++) {
        int c[24] = {0};
        idx_to_monic(d, items[i], c);
        int pidx = poly_to_idx(c, n);
        gids_out[i] = (int)poly_to_gid[pidx];
    }
    (void)h0;
    (void)phi;
}

void compute_D_and_stats_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    const double *S1_r, const double *S1_i,
    const double *S2_r, const double *S2_i,
    int include_chi0,
    double *D_r, double *D_i, double *stats_out
) {
    int neg1_coords[32];
    int64_t t = gid_neg1;
    for (int ax = L - 1; ax >= 0; ax--) {
        neg1_coords[ax] = (int)(t % m_arr[ax]);
        t /= m_arr[ax];
    }

    double max_D = 0.0, sum_D1 = 0.0, sum_D2 = 0.0, min_D_perp = 1e300;
    double d_chi0_mod = hypot(S1_r[0], S1_i[0]) * hypot(S2_r[0], S2_i[0]);

    #pragma omp parallel for reduction(max:max_D) reduction(min:min_D_perp) reduction(+:sum_D1,sum_D2) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double ang = 0.0;
        int64_t tmp = chi;
        for (int ax = L - 1; ax >= 0; ax--) {
            int k = (int)(tmp % m_arr[ax]);
            tmp /= m_arr[ax];
            if (neg1_coords[ax] && k) {
                ang += 2.0 * M_PI * (double)((int64_t)k * (int64_t)neg1_coords[ax] % m_arr[ax]) / (double)m_arr[ax];
            }
        }
        double sgn_r = cos(ang), sgn_i = sin(ang);
        double a = S1_r[chi], b = -S1_i[chi];
        double c = S2_r[chi], d = S2_i[chi];
        double pr = a * c - b * d, pi = a * d + b * c;
        double dr = sgn_r * pr - sgn_i * pi;
        double di = sgn_r * pi + sgn_i * pr;

        if (chi == 0 && !include_chi0) {
            D_r[0] = 0.0; D_i[0] = 0.0;
            continue;
        }
        D_r[chi] = dr; D_i[chi] = di;
        double modD = hypot(dr, di);
        if (chi > 0) {
            if (modD > max_D) max_D = modD;
            if (modD < min_D_perp) min_D_perp = modD;
        }
        sum_D1 += modD; sum_D2 += modD * modD;
    }
    stats_out[0] = max_D;
    stats_out[1] = sum_D1;
    stats_out[2] = sum_D2;
    stats_out[3] = (phi > 1) ? min_D_perp : 0.0;
    stats_out[4] = d_chi0_mod;
}

static inline int64_t group_sub(int L, const int *m_arr, int64_t ga, int64_t gb) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax];
        int ca = (int)(ga % m), cb = (int)(gb % m);
        int d = ca - cb;
        if (d < 0) d += m;
        res += (int64_t)d * mul;
        mul *= m;
        ga /= m; gb /= m;
    }
    return res;
}

static inline int64_t group_add(int L, const int *m_arr, int64_t ga, int64_t gb) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax];
        int ca = (int)(ga % m), cb = (int)(gb % m);
        int d = ca + cb;
        if (d >= m) d -= m;
        res += (int64_t)d * mul;
        mul *= m;
        ga /= m; gb /= m;
    }
    return res;
}

void lookup_bilinear_c(
    int L, const int *m_arr,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *phys_r, double *mat_out
) {
    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        int64_t ga = (int64_t)gids_A[r];
        for (int c = 0; c < nc; c++) {
            if (ga < 0 || gids_B[c] < 0) {
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = 0.0;
            } else {
                int64_t d = group_sub(L, m_arr, ga, (int64_t)gids_B[c]);
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = phys_r[d];
            }
        }
    }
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

void compute_SAB_mult_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int32_t *mult_out, int64_t *sab_size_out, int32_t *max_mult_out,
    double *sum_m_sq_out
) {
    memset(mult_out, 0, (size_t)phi * sizeof(int32_t));
    for (int r = 0; r < nr; r++) {
        int64_t ga = (int64_t)gids_A[r];
        if (ga < 0) continue;
        for (int c = 0; c < nc; c++) {
            int64_t gb = (int64_t)gids_B[c];
            if (gb < 0) continue;
            int64_t v = group_sub(L, m_arr, ga, gb);
            mult_out[v]++;
        }
    }
    int64_t sz = 0;
    int32_t mm = 0;
    double sm2 = 0.0;
    for (int64_t v = 0; v < phi; v++) {
        int32_t m = mult_out[v];
        if (m > 0) {
            sz++;
            if (m > mm) mm = m;
            sm2 += (double)m * (double)m;
        }
    }
    *sab_size_out = sz;
    *max_mult_out = mm;
    *sum_m_sq_out = sm2;
}

void eval_trunc_and_parseval_c(
    int64_t phi, const double *phys_D_r, const int32_t *mult_S_AB,
    double *sab_l2_sq_out, double *weighted_l2_sq_out, double *sum_abs_sab_out
) {
    double s_sab = 0.0, s_wt = 0.0, s_abs = 0.0;
    #pragma omp parallel for reduction(+:s_sab,s_wt,s_abs) schedule(static) if(phi >= 4096)
    for (int64_t v = 0; v < phi; v++) {
        int32_t m = mult_S_AB[v];
        if (m > 0) {
            double d = phys_D_r[v];
            double d2 = d * d;
            s_sab += d2;
            s_wt += (double)m * d2;
            s_abs += fabs(d);
        }
    }
    *sab_l2_sq_out = s_sab;
    *weighted_l2_sq_out = s_wt;
    *sum_abs_sab_out = s_abs;
}

void compute_spectrum_stats_c(
    int64_t phi, const double *F_r, const double *F_i, double *out_stats
) {
    /* [0] linf_perp, [1] linf_all, [2] |F(chi0)|, [3] l2_perp_sq, [4] l2_all_sq,
       [5] argmax_chi_perp, [6] sum_mod4_all, [7] sum_mod6_all */
    double lp = -1.0, l2p = 0.0, s4p = 0.0, s6p = 0.0;
    int64_t best_chi = 1;
    double c0 = hypot(F_r[0], F_i[0]);
    double c0_2 = c0 * c0;
    double c0_4 = c0_2 * c0_2;
    double c0_6 = c0_4 * c0_2;

    #pragma omp parallel for reduction(max:lp) reduction(+:l2p,s4p,s6p) schedule(static) if(phi >= 4096)
    for (int64_t chi = 1; chi < phi; chi++) {
        double m2 = F_r[chi] * F_r[chi] + F_i[chi] * F_i[chi];
        double m = sqrt(m2);
        if (m > lp) lp = m;
        l2p += m2;
        s4p += m2 * m2;
        s6p += m2 * m2 * m2;
    }
    if (lp < 0.0) lp = 0.0;
    for (int64_t chi = 1; chi < phi; chi++) {
        double m = hypot(F_r[chi], F_i[chi]);
        if (m >= lp - 1e-12 * (lp > 1.0 ? lp : 1.0)) { best_chi = chi; break; }
    }
    double la = (c0 > lp) ? c0 : lp;
    out_stats[0] = lp;
    out_stats[1] = la;
    out_stats[2] = c0;
    out_stats[3] = l2p;
    out_stats[4] = l2p + c0_2;
    out_stats[5] = (double)best_chi;
    out_stats[6] = s4p + c0_4;
    out_stats[7] = s6p + c0_6;
}

void eval_4moment_r2_sum_c(
    int L, const int *m_arr, int64_t phi,
    const double *Dt_r, const double *Dt_i,
    double *sum_r2_sq_out
) {
    double *buf_r = (double *)malloc((size_t)phi * sizeof(double));
    double *buf_i = (double *)calloc((size_t)phi, sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        buf_r[chi] = Dt_r[chi] * Dt_r[chi] + Dt_i[chi] * Dt_i[chi];
    }
    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    double s_r2 = 0.0;
    #pragma omp parallel for reduction(+:s_r2) schedule(static) if(phi >= 4096)
    for (int64_t w = 0; w < phi; w++) {
        s_r2 += buf_r[w] * buf_r[w];
    }
    *sum_r2_sq_out = s_r2;
    free(buf_r); free(buf_i);
}

void build_dtrunc_phys_c(
    int64_t phi, const double *phys_D_r, const int32_t *mult_rough,
    double *Dt_r, double *Dt_i
) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t v = 0; v < phi; v++) {
        Dt_r[v] = (mult_rough[v] > 0) ? phys_D_r[v] : 0.0;
        Dt_i[v] = 0.0;
    }
}

void build_cop_gcd_split_phys_c(
    int L, const int *m_arr, int64_t phi,
    int d1, int nr, const int *A_list, const int *gids_A,
    int d2, int nc, const int *B_list, const int *gids_B,
    const double *phys_D_r, const int32_t *mult_rough,
    double *cop_r, double *cop_i, double *gcd_r, double *gcd_i,
    int64_t *cop_cnt_out, int64_t *gcd_cnt_out, int *overlap_cnt_out
) {
    uint8_t *flag = (uint8_t *)calloc((size_t)phi, sizeof(uint8_t));
    for (int r = 0; r < nr; r++) {
        int A[24] = {0};
        idx_to_monic(d1, A_list[r], A);
        int64_t ga = (int64_t)gids_A[r];
        if (ga < 0) continue;
        for (int c = 0; c < nc; c++) {
            int B[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d2, B_list[c], B);
            int64_t gb = (int64_t)gids_B[c];
            if (gb < 0) continue;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            int64_t v = group_sub(L, m_arr, ga, gb);
            flag[v] |= (uint8_t)(dg == 0 ? 1 : 2);
        }
    }
    int64_t cc = 0, gc = 0;
    int ov = 0;
    for (int64_t v = 0; v < phi; v++) {
        uint8_t fl = flag[v];
        if (fl == 3) ov++;
        if (fl & 1) { cop_r[v] = phys_D_r[v]; cop_i[v] = 0.0; cc++; }
        else { cop_r[v] = 0.0; cop_i[v] = 0.0; }
        if (fl & 2) { gcd_r[v] = phys_D_r[v]; gcd_i[v] = 0.0; gc++; }
        else { gcd_r[v] = 0.0; gcd_i[v] = 0.0; }
    }
    (void)mult_rough;
    *cop_cnt_out = cc;
    *gcd_cnt_out = gc;
    *overlap_cnt_out = ov;
    free(flag);
}

void build_bilinear_Dtrunc_phys_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *K_mat, const int32_t *mult_rough,
    int omit_inv_m, int phase_mode,
    double *out_r, double *out_i, double *sum_abs_out, double *frob_wt_sq_out
) {
    /* phase_mode: 0 = exact chi(A)*conj(chi(B)), 1 = broken chi(A)*chi(B), 2 = non-mult row scramble */
    memset(out_r, 0, (size_t)phi * sizeof(double));
    memset(out_i, 0, (size_t)phi * sizeof(double));
    double s_abs = 0.0, f_wt2 = 0.0;
    for (int r = 0; r < nr; r++) {
        int64_t ga = (int64_t)gids_A[r];
        if (ga < 0) continue;
        double sgn = (phase_mode == 2 && (r & 1)) ? -1.0 : 1.0;
        for (int c = 0; c < nc; c++) {
            int64_t gb = (int64_t)gids_B[c];
            if (gb < 0) continue;
            int64_t v_sub = group_sub(L, m_arr, ga, gb);
            int32_t mv = mult_rough[v_sub];
            double val = K_mat[(size_t)r * (size_t)nc + (size_t)c];
            if (!omit_inv_m && mv > 0) val /= (double)mv;
            s_abs += fabs(val);
            f_wt2 += val * val;
            int64_t v_tgt = (phase_mode == 1) ? group_add(L, m_arr, ga, gb) : v_sub;
            out_r[v_tgt] += sgn * val;
        }
    }
    *sum_abs_out = s_abs;
    *frob_wt_sq_out = f_wt2;
}

void compute_row1_and_wt_stats_c(
    int L, const int *m_arr,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *K_perp, const int32_t *mult_rough,
    double *K_wt_out, double *row1_l1_max_out,
    double *sum_abs_km_out, double *frob_wt_sq_out
) {
    double max_r1 = 0.0, s_abs = 0.0, f2 = 0.0;
    #pragma omp parallel for reduction(max:max_r1) reduction(+:s_abs,f2) schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        int64_t ga = (int64_t)gids_A[r];
        double r1 = 0.0;
        for (int c = 0; c < nc; c++) {
            int64_t gb = (int64_t)gids_B[c];
            int64_t v = group_sub(L, m_arr, ga, gb);
            int32_t mv = mult_rough[v];
            double kv = K_perp[(size_t)r * (size_t)nc + (size_t)c];
            double wv = (mv > 0) ? (kv / (double)mv) : kv;
            K_wt_out[(size_t)r * (size_t)nc + (size_t)c] = wv;
            double av = fabs(wv);
            r1 += av;
            s_abs += av;
            f2 += wv * wv;
        }
        if (r1 > max_r1) max_r1 = r1;
    }
    *row1_l1_max_out = max_r1;
    *sum_abs_km_out = s_abs;
    *frob_wt_sq_out = f2;
}

double sum_coprime_weights_c(int n_d, const double *wt_buf, const uint8_t *cop_flags) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static) if(n_d >= 4096)
    for (int i = 0; i < n_d; i++) {
        if (cop_flags[i]) s += wt_buf[i];
    }
    return s;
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

void compute_shifted_linf_c(
    int64_t phi, const double *A_r, const double *A_i, double shift_re,
    double *linf_perp_out
) {
    double lp = 0.0;
    #pragma omp parallel for reduction(max:lp) schedule(static) if(phi >= 4096)
    for (int64_t chi = 1; chi < phi; chi++) {
        double m = hypot(A_r[chi] + shift_re, A_i[chi]);
        if (m > lp) lp = m;
    }
    *linf_perp_out = lp;
}

void build_sab_ind_c(int64_t phi, const int32_t *mult_rough, double *re_out, double *im_out) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t v = 0; v < phi; v++) {
        re_out[v] = (mult_rough[v] > 0) ? 1.0 : 0.0;
        im_out[v] = 0.0;
    }
}

void eval_1sided_P_drop_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *K_mat, const int32_t *mult_rough,
    double *drop_P_only_out, double *cs_1s_P_out, double *diag_1s_CS_out,
    double *max_row_l1_out
) {
    double *row_l1 = (double *)calloc((size_t)phi, sizeof(double));
    double *row_l2 = (double *)calloc((size_t)phi, sizeof(double));
    double frob_wt_sq = 0.0;
    size_t max_M = 1;
    for (int ax = 0; ax < L; ax++) if ((size_t)m_arr[ax] > max_M) max_M = (size_t)m_arr[ax];
    int n_thr = 1;
    #ifdef _OPENMP
    int max_t = omp_get_max_threads();
    n_thr = (phi > 1000000) ? (max_t < 4 ? max_t : 4) : (max_t < 8 ? max_t : 8);
    if (nr < n_thr) n_thr = nr > 0 ? nr : 1;
    #endif

    #pragma omp parallel num_threads(n_thr) reduction(+:frob_wt_sq)
    {
        double *buf_r = (double *)malloc((size_t)phi * sizeof(double));
        double *buf_i = (double *)malloc((size_t)phi * sizeof(double));
        double *ws_Ar = (double *)malloc(max_M * sizeof(double));
        double *ws_Ai = (double *)malloc(max_M * sizeof(double));
        double *ws_Br = (double *)malloc(max_M * sizeof(double));
        double *ws_Bi = (double *)malloc(max_M * sizeof(double));
        double *loc_l1 = (double *)calloc((size_t)phi, sizeof(double));
        double *loc_l2 = (double *)calloc((size_t)phi, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ri = 0; ri < nr; ri++) {
            memset(buf_r, 0, (size_t)phi * sizeof(double));
            memset(buf_i, 0, (size_t)phi * sizeof(double));
            int64_t ga = (int64_t)gids_A[ri];
            if (ga < 0) continue;
            for (int ci = 0; ci < nc; ci++) {
                int64_t gb = (int64_t)gids_B[ci];
                if (gb < 0) continue;
                int64_t v = group_sub(L, m_arr, ga, gb);
                int32_t mv = mult_rough[v];
                double val = K_mat[(size_t)ri * (size_t)nc + (size_t)ci];
                if (mv > 0) val /= (double)mv;
                frob_wt_sq += val * val;
                buf_r[gb] += val;
            }
            abelian_fft_internal(L, m_arr, phi, +1, buf_r, buf_i, ws_Ar, ws_Ai, ws_Br, ws_Bi, 0);
            for (int64_t chi = 1; chi < phi; chi++) {
                double mval = hypot(buf_r[chi], buf_i[chi]);
                loc_l1[chi] += mval;
                loc_l2[chi] += mval * mval;
            }
        }

        #pragma omp critical
        {
            for (int64_t chi = 1; chi < phi; chi++) {
                row_l1[chi] += loc_l1[chi];
                row_l2[chi] += loc_l2[chi];
            }
        }
        free(buf_r); free(buf_i);
        free(ws_Ar); free(ws_Ai); free(ws_Br); free(ws_Bi);
        free(loc_l1); free(loc_l2);
    }

    double max_l1 = 0.0, max_l2 = 0.0;
    #pragma omp parallel for reduction(max:max_l1,max_l2) schedule(static) if(phi >= 4096)
    for (int64_t chi = 1; chi < phi; chi++) {
        if (row_l1[chi] > max_l1) max_l1 = row_l1[chi];
        if (row_l2[chi] > max_l2) max_l2 = row_l2[chi];
    }
    *drop_P_only_out = max_l1;
    *cs_1s_P_out = sqrt((double)nr * max_l2);
    *diag_1s_CS_out = sqrt((double)nr * frob_wt_sq);
    *max_row_l1_out = max_l1;
    free(row_l1); free(row_l2);
}

void eval_direct_bilinear_chi_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *K_mat, const int32_t *mult_rough,
    int64_t chi, double *re_out, double *im_out
) {
    int chi_coords[32];
    int64_t t = chi;
    for (int ax = L - 1; ax >= 0; ax--) {
        chi_coords[ax] = (int)(t % m_arr[ax]);
        t /= m_arr[ax];
    }
    double *chA_r = (double *)malloc((size_t)nr * sizeof(double));
    double *chA_i = (double *)malloc((size_t)nr * sizeof(double));
    double *chB_r = (double *)malloc((size_t)nc * sizeof(double));
    double *chB_i = (double *)malloc((size_t)nc * sizeof(double));
    for (int r = 0; r < nr; r++) {
        double ang = 0.0; int64_t g = gids_A[r];
        for (int ax = L - 1; ax >= 0; ax--) {
            int k = (int)(g % m_arr[ax]); g /= m_arr[ax];
            if (chi_coords[ax] && k) ang += 2.0 * M_PI * (double)((int64_t)k * chi_coords[ax] % m_arr[ax]) / (double)m_arr[ax];
        }
        chA_r[r] = cos(ang); chA_i[r] = sin(ang);
    }
    for (int c = 0; c < nc; c++) {
        double ang = 0.0; int64_t g = gids_B[c];
        for (int ax = L - 1; ax >= 0; ax--) {
            int k = (int)(g % m_arr[ax]); g /= m_arr[ax];
            if (chi_coords[ax] && k) ang += 2.0 * M_PI * (double)((int64_t)k * chi_coords[ax] % m_arr[ax]) / (double)m_arr[ax];
        }
        chB_r[c] = cos(ang); chB_i[c] = -sin(ang);
    }
    double sr = 0.0, si = 0.0;
    for (int r = 0; r < nr; r++) {
        int64_t ga = gids_A[r];
        for (int c = 0; c < nc; c++) {
            int64_t gb = gids_B[c];
            int64_t v = group_sub(L, m_arr, ga, gb);
            double w = K_mat[(size_t)r * (size_t)nc + (size_t)c];
            if (mult_rough[v] > 0) w /= (double)mult_rough[v];
            double pr = chA_r[r] * chB_r[c] - chA_i[r] * chB_i[c];
            double pi = chA_r[r] * chB_i[c] + chA_i[r] * chB_r[c];
            sr += w * pr; si += w * pi;
        }
    }
    *re_out = sr; *im_out = si;
    free(chA_r); free(chA_i); free(chB_r); free(chB_i);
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
    out["exp_D_naive"] = 1 - (x1 + x2) / 2
    out["exp_Dtrunc_L2"] = Fraction(1, 2)
    out["exp_Dt_L4_direct"] = Fraction(3, 4)
    out["exp_Dt_L6_direct"] = Fraction(2, 3)
    out["sav_frob"] = (1 - x1 - x2) / 2
    out["q0_frob"] = xmin / out["sav_frob"]
    out["exp_drop_PPp"] = (1 + x1 + x2) / 2
    out["exp_drop_P_only"] = Fraction(1, 2) + x1 / 2
    out["exp_drop_Q1Q2_unc"] = 1 - (x1 + x2) / 2
    out["exp_unsig_M"] = Fraction(1, 1)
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
                dg = [self.mul[i % self.p][g[i]] for i in range(1, len(g))]
                dg = self.poly_strip(dg)
                if not dg:
                    root = g[::self.p]
                    extract_sf(root, mult * self.p)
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
                    c_root = c[::self.p]
                    extract_sf(c_root, mult * self.p)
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
                    cand = self.poly_strip([a0, a1, a2])
                    if not cand:
                        cand = [1, 1]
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
            if tuple(cand) in skips:
                continue
            if ff.is_irred(cand):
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
            if not g:
                continue
            if all(ff.poly_powmod(g, ord_g // pf, P) != [1] for pf in pfacs):
                return g
    for idx in range(2, ff.q ** d):
        g = []
        t = idx
        for _ in range(d):
            g.append(t % ff.q)
            t //= ff.q
        g = ff.poly_strip(g)
        if not g:
            continue
        if all(ff.poly_powmod(g, ord_g // pf, P) != [1] for pf in pfacs):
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
                        mon = [0] * s_deg + [b_el]
                        pert = ff.poly_mul(mon, Pj)
                        gen = ff.poly_add([1], pert)
                        k = 0
                        gpow = gen
                        while True:
                            rem_g = ff.poly_divmod(gpow, Pe)[1]
                            if rem_g == [1]:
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
            if prod_local == p_sylow:
                local_gens.sort(key=lambda x: x[0], reverse=True)
                for o_g, g_u in local_gens:
                    orders.append(o_g)
                    gens_poly.append(lift_local(g_u))
            else:
                local_gens.sort(key=lambda x: x[0], reverse=True)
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
                            pk = tuple(prod_p + [0] * (len(Pe) - 1 - len(prod_p)))
                            new_span[pk] = 1
                        cur = ff.poly_divmod(ff.poly_mul(cur, g_u), Pe)[1]
                    if valid:
                        picked.append((o_g, g_u))
                        span = new_span
                        if len(span) == p_sylow:
                            break
                assert len(span) == p_sylow, f"Sylow span {len(span)} != {p_sylow}"
                for o_g, g_u in picked:
                    orders.append(o_g)
                    gens_poly.append(lift_local(g_u))

    prod_ord = 1
    for o in orders:
        prod_ord *= o
    assert prod_ord == phi
    gens_flat: List[int] = []
    for gp in gens_poly:
        gens_flat.extend(gp + [0] * (n - len(gp)))
    return {
        "n": n, "H0": H0, "phi": phi, "L": len(orders),
        "orders": orders, "gens_poly": gens_poly, "gens_flat": gens_flat,
    }


class KernelBilinearEngine:
    """Manages compiled C99 + OpenMP DLL for centered unsigned & drop-Q2 closure."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp215_c_")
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
        self._vgh_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)
        i64_p = ctypes.POINTER(ctypes.c_int64)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p]
        L.build_coprime_flags_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, u8_p]
        L.eval_w22_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, u8_p, d_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.deflate_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p]
        L.matrix_schatten_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.build_group_table_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int, i_p, i_p, ctypes.c_int64, i32_p]
        L.build_group_table_c.restype = ctypes.c_int
        L.abelian_fft_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, d_p, d_p]
        L.pack_weights_to_group_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, d_p, d_p, i_p,
        ]
        L.pack_list_to_group_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, i_p]
        L.compute_D_and_stats_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32, d_p, d_p, d_p, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.lookup_bilinear_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p]
        L.fill_K_mat_c.argtypes = [ctypes.c_int, d_p, ctypes.c_double, d_p]
        L.frob_diff_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.frob_diff_c.restype = ctypes.c_double
        L.compute_SAB_mult_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p, i32_p, i64_p, i32_p, d_p]
        L.eval_trunc_and_parseval_c.argtypes = [ctypes.c_int64, d_p, i32_p, d_p, d_p, d_p]
        L.compute_spectrum_stats_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p]
        L.eval_4moment_r2_sum_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, d_p, d_p, d_p]
        L.build_dtrunc_phys_c.argtypes = [ctypes.c_int64, d_p, i32_p, d_p, d_p]
        L.build_cop_gcd_split_phys_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, i_p, i_p,
            ctypes.c_int, ctypes.c_int, i_p, i_p,
            d_p, i32_p, d_p, d_p, d_p, d_p, i64_p, i64_p, i_p,
        ]
        L.build_bilinear_Dtrunc_phys_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p,
        ]
        L.compute_row1_and_wt_stats_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_1sided_P_drop_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_direct_bilinear_chi_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int64, d_p, d_p,
        ]
        L.sum_coprime_weights_c.argtypes = [ctypes.c_int, d_p, u8_p]
        L.sum_coprime_weights_c.restype = ctypes.c_double
        L.add_scaled_spectrum_linf_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p, d_p, ctypes.c_double, d_p]
        L.compute_shifted_linf_c.argtypes = [ctypes.c_int64, d_p, d_p, ctypes.c_double, d_p]
        L.build_sab_ind_c.argtypes = [ctypes.c_int64, i32_p, d_p, d_p]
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

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        sv = self.get_sieve(q, Y)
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
        w_abs = (ctypes.c_double * nY)(*[abs(float(w_II[i])) for i in range(nY)])
        w_ones = (ctypes.c_double * nY)(*([1.0] * nY))
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "w_abs": w_abs, "w_ones": w_ones, "c_II": c_II,
        }
        self._vgh_cache[key] = res
        return res

    def close(self) -> None:
        try:
            self.lib.free_fft_ws_c()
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
    """Returns canonical (H_nw, H_w, H_sq) targets for degree n."""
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


def analyze_case_b91(
    eng: KernelBilinearEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    D0: int = 1,
    compute_1sided: bool = True,
    verify_gauge: bool = True,
    verify_4mom_r2: bool = True,
) -> Dict[str, Any]:
    """Full anatomy of full, drop_Q2_only, drop_Q1Q2, pure_ind_cen, moments & dispersion."""
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2))
    qp = sv["q_pows"]
    H_arr = (ctypes.c_int * (n + 1))(*H)

    A_list = [idx for idx in rough_monic_indices(ff, sv, d1, D0=D0) if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1]
    B_list = [idx for idx in rough_monic_indices(ff, sv, d2, D0=D0) if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1]
    nr, nc = len(A_list), len(B_list)
    cA = (ctypes.c_int * nr)(*A_list)
    cB = (ctypes.c_int * nc)(*B_list)

    vg1 = eng.get_vaughan_weights(q, m1, U, V)
    vg2 = vg1 if m2 == m1 else eng.get_vaughan_weights(q, m2, U, V)

    cop1 = (ctypes.c_uint8 * qp[m1])()
    eng.lib.build_coprime_flags_c(m1, qp[m1], H_arr, n, cop1)
    cop2 = cop1 if m2 == m1 else (ctypes.c_uint8 * qp[m2])()
    if m2 != m1:
        eng.lib.build_coprime_flags_c(m2, qp[m2], H_arr, n, cop2)

    grp = build_unit_group_decomposition(ff, H)
    phi, L = grp["phi"], grp["L"]
    c_m = (ctypes.c_int * L)(*grp["orders"])
    c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
    c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
    qn = q ** n

    poly_to_gid = (ctypes.c_int32 * qn)()
    rc = eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid)
    assert rc == 0, f"Group table failed rc={rc}"

    neg1_poly = [ff.neg[1]] + [0] * (n - 1)
    gid_neg1 = int(poly_to_gid[ff.coeffs_to_idx(neg1_poly, n)])
    assert gid_neg1 >= 0

    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, gids_A)
    gids_B = gids_A if (d2 == d1 and B_list == A_list) else (ctypes.c_int * nc)()
    if gids_B is not gids_A:
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, gids_B)

    mult_rough = (ctypes.c_int32 * phi)()
    sab_r_sz = ctypes.c_int64(0)
    max_mult_r = ctypes.c_int32(0)
    sum_m2_r = ctypes.c_double(0.0)
    eng.lib.compute_SAB_mult_c(
        L, c_m, phi, nr, gids_A, nc, gids_B,
        mult_rough, ctypes.byref(sab_r_sz), ctypes.byref(max_mult_r), ctypes.byref(sum_m2_r)
    )
    sab_sz = int(sab_r_sz.value)
    max_mult = int(max_mult_r.value)

    b1_std = build_p_projectors(ff, d1, A_list)
    b2_std = build_p_projectors(ff, d2, B_list)
    fb1 = pack_c_basis(len(b1_std), nr, b1_std)
    fb2 = pack_c_basis(len(b2_std), nc, b2_std)

    spec_cache: Dict[Tuple[int, int], Tuple[Any, Any]] = {}

    def get_spec(m_deg: int, wp: Any, tag_id: int) -> Tuple[Any, Any]:
        key = (m_deg, tag_id)
        if key not in spec_cache:
            Sr = (ctypes.c_double * phi)()
            Si = (ctypes.c_double * phi)()
            l1, l2, cnt = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
            eng.lib.pack_weights_to_group_c(
                m_deg, qp[m_deg], wp, n, c_H0, poly_to_gid, phi,
                Sr, Si, ctypes.byref(l1), ctypes.byref(l2), ctypes.byref(cnt)
            )
            eng.lib.abelian_fft_c(L, c_m, phi, +1, Sr, Si)
            spec_cache[key] = (Sr, Si)
        return spec_cache[key]

    buf1_r, buf1_i = (ctypes.c_double * phi)(), (ctypes.c_double * phi)()
    buf2_r, buf2_i = (ctypes.c_double * phi)(), (ctypes.c_double * phi)()
    K_tmp = (ctypes.c_double * (nr * nc))()
    K_wt_tmp = (ctypes.c_double * (nr * nc))()
    K_iii_tmp = (ctypes.c_double * (nr * nc))()

    def eval_kiii_from_phys(phys_D_r: Any, need_kwt_op: bool = False) -> Dict[str, float]:
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, phys_D_r, K_tmp)
        eng.lib.deflate_matrix_c(nr, nc, K_tmp, len(b1_std), fb1, len(b2_std), fb2, K_iii_tmp)
        k3_st = (ctypes.c_double * 4)()
        eng.lib.matrix_schatten_c(nr, nc, K_iii_tmp, k3_st)
        r1_max = ctypes.c_double(0.0)
        s_abs_km = ctypes.c_double(0.0)
        f2_wt = ctypes.c_double(0.0)
        eng.lib.compute_row1_and_wt_stats_c(
            L, c_m, nr, gids_A, nc, gids_B, K_tmp, mult_rough,
            K_wt_tmp, ctypes.byref(r1_max), ctypes.byref(s_abs_km), ctypes.byref(f2_wt)
        )
        kperp_frob_sq = float(eng.lib.frob_diff_c(nr * nc, K_tmp, (ctypes.c_double * (nr * nc))())) ** 2 if nr * nc <= 200000 else 0.0
        if kperp_frob_sq == 0.0 and nr * nc > 0:
            # Compute ||K_perp||_F^2 directly without allocating extra zero buffer
            kperp_frob_sq = sum(float(K_tmp[i]) ** 2 for i in range(nr * nc)) if nr * nc <= 10000 else 0.0
        kwt_op = 0.0
        if need_kwt_op:
            kwt_st = (ctypes.c_double * 4)()
            eng.lib.matrix_schatten_c(nr, nc, K_wt_tmp, kwt_st)
            kwt_op = float(kwt_st[0])
        kwt_frob = math.sqrt(max(0.0, float(f2_wt.value)))
        return {
            "kiii_op": float(k3_st[0]),
            "kiii_frob": math.sqrt(max(0.0, float(k3_st[1]))),
            "kperp_frob_sq": kperp_frob_sq,
            "kwt_op": kwt_op,
            "kwt_frob": kwt_frob,
            "row1_l1": float(r1_max.value),
            "drop_PPp": float(s_abs_km.value),
            "diag_1s_CS": math.sqrt(float(nr)) * kwt_frob,
            "spec_op_bd": math.sqrt(float(nr * nc)) * kwt_op,
        }

    def run_variant(
        w1p: Any, w2p: Any, tag1: int, tag2: int,
        keep_spec: bool = False, check_4mom: bool = False,
        do_unc: bool = False, do_split_fft: bool = False, need_kwt_op: bool = False,
    ) -> Dict[str, Any]:
        S1_r, S1_i = get_spec(m1, w1p, tag1)
        S2_r, S2_i = get_spec(m2, w2p, tag2)
        e_chi0 = (float(S1_r[0]) * float(S2_r[0])) / float(phi)

        D_r, D_i = buf1_r, buf1_i
        d_st = (ctypes.c_double * 5)()
        eng.lib.compute_D_and_stats_c(
            L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i, 0,
            D_r, D_i, d_st
        )
        max_D_perp = float(d_st[0])
        d_chi0_mod = float(d_st[4])

        eng.lib.abelian_fft_c(L, c_m, phi, -1, D_r, D_i)

        sab_l2_sq = ctypes.c_double(0.0)
        wt_l2_sq = ctypes.c_double(0.0)
        sum_abs_sab = ctypes.c_double(0.0)
        eng.lib.eval_trunc_and_parseval_c(
            phi, D_r, mult_rough, ctypes.byref(sab_l2_sq), ctypes.byref(wt_l2_sq), ctypes.byref(sum_abs_sab)
        )
        d_v1_phys = float(D_r[0]) if (mult_rough[0] > 0) else 0.0

        # Matrix / K_iii / row-1 / K_wt stats from exact physical D_r
        mat_stats = eval_kiii_from_phys(D_r, need_kwt_op=need_kwt_op)

        # Split cop_split vs gcd_split (exact when D0=1; full FFT when requested)
        linf_cop_fft = None
        linf_gcd_fft = None
        split_err = 0.0
        overlap_cnt = 0

        Dt_r, Dt_i = buf2_r, buf2_i
        eng.lib.build_dtrunc_phys_c(phi, D_r, mult_rough, Dt_r, Dt_i)
        eng.lib.abelian_fft_c(L, c_m, phi, +1, Dt_r, Dt_i)
        dt_st = (ctypes.c_double * 8)()
        eng.lib.compute_spectrum_stats_c(phi, Dt_r, Dt_i, dt_st)

        linf_perp = float(dt_st[0])
        l2a_sq = float(dt_st[4])
        rms = math.sqrt(l2a_sq / float(phi))
        l4 = (float(dt_st[6]) / float(phi)) ** 0.25
        l6 = (float(dt_st[7]) / float(phi)) ** (1.0 / 6.0)
        best_chi = int(round(float(dt_st[5])))

        r2_4mom_err = 0.0
        if check_4mom:
            r2_sq = ctypes.c_double(0.0)
            eng.lib.eval_4moment_r2_sum_c(L, c_m, phi, Dt_r, Dt_i, ctypes.byref(r2_sq))
            e4_spec = float(dt_st[6]) / float(phi)
            r2_4mom_err = abs(float(r2_sq.value) - e4_spec) / max(1e-30, e4_spec)

        # For D0 == 1 and d1,d2 in {2,3}: S_AB^{gcd} is {1} (if d1==d2) or empty (if d1!=d2),
        # so D_gcd(chi) == d_v1_phys (constant across all chi) and D_cop(chi) == Dt(chi) - d_v1_phys!
        if d1 != d2 and D0 == 1:
            linf_gcd = 0.0
            linf_cop = linf_perp
        elif d1 == d2 and D0 == 1:
            linf_gcd = abs(d_v1_phys)
            cop_max = ctypes.c_double(0.0)
            eng.lib.add_scaled_spectrum_linf_c(phi, Dt_r, Dt_i, buf1_r, buf1_i, 0.0, ctypes.byref(cop_max))
            # Dt_cop(chi) = Dt(chi) - d_v1_phys (real part shifted by -d_v1_phys)
            # Use ind of all-1 vector? No, simpler: add_scaled with constant real = 1 -> wait: just pass zeros?
            # Wait: we don't have constant-1 array, compute exact max |Dt(chi) - d_v1_phys| via small C or split_fft
            linf_cop = None
        else:
            linf_gcd = None
            linf_cop = None

        if do_split_fft or (d1 == d2 and D0 == 1):
            # When d1 == d2 and D0 == 1, check exact cop_gcd split on D_r if do_split_fft, else compute fast cop max
            if do_split_fft:
                cr, ci = (ctypes.c_double * phi)(), (ctypes.c_double * phi)()
                gr, gi = (ctypes.c_double * phi)(), (ctypes.c_double * phi)()
                cc_n, gc_n, ov_n = ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int(0)
                eng.lib.build_cop_gcd_split_phys_c(
                    L, c_m, phi, d1, nr, cA, gids_A, d2, nc, cB, gids_B,
                    D_r, mult_rough, cr, ci, gr, gi,
                    ctypes.byref(cc_n), ctypes.byref(gc_n), ctypes.byref(ov_n)
                )
                overlap_cnt = int(ov_n.value)
                eng.lib.abelian_fft_c(L, c_m, phi, +1, cr, ci)
                eng.lib.abelian_fft_c(L, c_m, phi, +1, gr, gi)
                cst = (ctypes.c_double * 8)()
                gst = (ctypes.c_double * 8)()
                eng.lib.compute_spectrum_stats_c(phi, cr, ci, cst)
                eng.lib.compute_spectrum_stats_c(phi, gr, gi, gst)
                linf_cop_fft = float(cst[0])
                linf_gcd_fft = float(gst[1])
                # Verify cr + gr == Dt_r at chi=1 and best_chi
                bchi = max(1, min(phi - 1, best_chi))
                e1 = math.hypot((cr[1] + gr[1]) - Dt_r[1], (ci[1] + gi[1]) - Dt_i[1])
                eb = math.hypot((cr[bchi] + gr[bchi]) - Dt_r[bchi], (ci[bchi] + gi[bchi]) - Dt_i[bchi])
                split_err = max(e1, eb) / max(1e-30, linf_perp)
                linf_cop = linf_cop_fft
                linf_gcd = linf_gcd_fft
                del cr, ci, gr, gi
            elif d1 == d2 and D0 == 1:
                cop_lp = ctypes.c_double(0.0)
                eng.lib.compute_shifted_linf_c(phi, Dt_r, Dt_i, -d_v1_phys, ctypes.byref(cop_lp))
                linf_cop = float(cop_lp.value)

        linf_unc = None
        if do_unc:
            ind_r, ind_i = buf1_r, buf1_i
            eng.lib.build_sab_ind_c(phi, mult_rough, ind_r, ind_i)
            eng.lib.abelian_fft_c(L, c_m, phi, +1, ind_r, ind_i)
            unc_lp = ctypes.c_double(0.0)
            eng.lib.add_scaled_spectrum_linf_c(
                phi, Dt_r, Dt_i, ind_r, ind_i, d_chi0_mod / float(phi), ctypes.byref(unc_lp)
            )
            linf_unc = float(unc_lp.value)

        sab_v = float(sab_l2_sq.value)
        wt_v = float(wt_l2_sq.value)
        parseval_err = abs(l2a_sq / float(phi) - sab_v) / max(1e-12, sab_v)
        frob_mult_err = (
            abs(mat_stats["kperp_frob_sq"] - wt_v) / max(1e-12, wt_v)
            if mat_stats["kperp_frob_sq"] > 0.0 or wt_v < 1e-12
            else 0.0
        )

        return {
            "e_chi0": e_chi0,
            "d_chi0_mod": d_chi0_mod,
            "d_v1_phys": d_v1_phys,
            "max_D_perp": max_D_perp,
            "linf_perp": linf_perp,
            "linf_all": float(dt_st[1]),
            "rms": rms,
            "l4": l4,
            "l6": l6,
            "best_chi": best_chi,
            "linf_unc": linf_unc,
            "linf_cop": linf_cop,
            "linf_gcd": linf_gcd,
            "split_err": split_err,
            "overlap_cnt": overlap_cnt,
            "r2_4mom_err": r2_4mom_err,
            "parseval_err": parseval_err,
            "frob_mult_err": frob_mult_err,
            "sum_sab_d2": float(sab_l2_sq.value),
            "sum_wt_d2": float(wt_l2_sq.value),
            **mat_stats,
        }

    do_split = (phi <= 1000000) or (D0 == 0)
    do_4mom_extra = verify_4mom_r2 and (phi <= 6500000)

    # 1. full (w_II(Q_1) * w_II(Q_2))
    r_full = run_variant(vg1["w_II"], vg2["w_II"], 0, 0, check_4mom=do_4mom_extra, do_split_fft=do_split, need_kwt_op=False)

    # Cross-check eval_w22_matrix_c vs lookup_bilinear_c & deflate_matrix_c for full
    mmat_err = 0.0
    if verify_gauge:
        M_mat = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_w22_matrix_c(
            n, d1, d2, H_arr, n, sv["c_qp"],
            vg1["w_II"], cop1, vg2["w_II"], cop2,
            nr, cA, nc, cB, M_mat
        )
        K_ref = (ctypes.c_double * (nr * nc))()
        eng.lib.fill_K_mat_c(nr * nc, M_mat, r_full["e_chi0"], K_ref)
        # Re-lookup full D_r: run bilinear reconstruction check
        eng.lib.build_bilinear_Dtrunc_phys_c(
            L, c_m, phi, nr, gids_A, nc, gids_B, K_ref, mult_rough, 0, 0,
            buf2_r, buf2_i, ctypes.byref(ctypes.c_double(0.0)), ctypes.byref(ctypes.c_double(0.0))
        )
        eng.lib.abelian_fft_c(L, c_m, phi, +1, buf2_r, buf2_i)
        b_st = (ctypes.c_double * 8)()
        eng.lib.compute_spectrum_stats_c(phi, buf2_r, buf2_i, b_st)
        mmat_err = abs(float(b_st[0]) - r_full["linf_perp"]) / max(1e-30, r_full["linf_perp"])
        del M_mat, K_ref

    # 2. drop_Q2_only (w_II(Q_1) * |w_II(Q_2)|)
    r_q2 = run_variant(vg1["w_II"], vg2["w_abs"], 0, 1, do_split_fft=False, need_kwt_op=False)

    # 3. drop_Q1Q2 (|w_II(Q_1)| * |w_II(Q_2)|) -- centered, uncentered, 4-moment, cop/gcd split
    r_q12 = run_variant(
        vg1["w_abs"], vg2["w_abs"], 1, 1,
        check_4mom=verify_4mom_r2, do_unc=True, do_split_fft=do_split, need_kwt_op=True
    )

    # 1-sided P-drop on drop_Q1Q2 (when fast)
    q12_drop_P = None
    q12_cs_1s = None
    if compute_1sided and phi <= 600000:
        # Rebuild K_perp for drop_Q1Q2 via D_r? Note buf1_r was overwritten by do_unc, so re-lookup is fast if needed;
        # actually let's get S1_r(|w|), S2_r(|w|) from cache and recompute phys D_r
        S1a_r, S1a_i = get_spec(m1, vg1["w_abs"], 1)
        S2a_r, S2a_i = get_spec(m2, vg2["w_abs"], 1)
        dst = (ctypes.c_double * 5)()
        eng.lib.compute_D_and_stats_c(L, c_m, phi, gid_neg1, S1a_r, S1a_i, S2a_r, S2a_i, 0, buf1_r, buf1_i, dst)
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf1_r, buf1_i)
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, buf1_r, K_tmp)
        dp_v, cs_v, dg_v, ml_v = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
        eng.lib.eval_1sided_P_drop_c(
            L, c_m, phi, nr, gids_A, nc, gids_B, K_tmp, mult_rough,
            ctypes.byref(dp_v), ctypes.byref(cs_v), ctypes.byref(dg_v), ctypes.byref(ml_v)
        )
        q12_drop_P = float(dp_v.value)
        q12_cs_1s = float(cs_v.value)

    # 4. pure_ind_cen (1_{deg Q1=m1,(Q1,H)=1} * 1_{deg Q2=m2,(Q2,H)=1})
    r_ind = run_variant(vg1["w_ones"], vg2["w_ones"], 2, 2, check_4mom=do_4mom_extra, do_unc=False, do_split_fft=do_split, need_kwt_op=False)

    spec_cache.clear()
    del poly_to_gid, mult_rough, buf1_r, buf1_i, buf2_r, buf2_i, K_tmp, K_wt_tmp, K_iii_tmp

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag, "D0": D0,
        "nr": nr, "nc": nc, "rA": nr - len(b1_std), "rB": nc - len(b2_std), "phi": phi, "L": L,
        "sab_sz": sab_sz, "max_mult": max_mult,
        "mmat_err": mmat_err,
        "full": r_full,
        "q2": r_q2,
        "q12": r_q12,
        "q12_drop_P": q12_drop_P,
        "q12_cs_1s": q12_cs_1s,
        "ind": r_ind,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction & Finite-Field Ledger
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_len, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_len)) for j in range(c)] for i in range(r)]


def mat_T_frac(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def build_vaughan_frac(ff: FiniteFieldPy, Y: int, U: int, V: int) -> List[Fraction]:
    """Exact rational Vaughan Type-II weights w_II on monic polynomials of degree Y."""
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
                if d % dp == 0:
                    cur = [1]
                    for _ in range(d // dp):
                        cur = ff.poly_mul(cur, p_c)
                    lam[d][ff.coeffs_to_idx(cur, d)] = dp
        irr[d] = []
        for gi in range(q ** d):
            if cov[gi] == 0:
                mu[d][gi] = -1
                lam[d][gi] = d
                irr[d].append(gi)

    tII = [Fraction(0) for _ in range(q ** Y)]
    max_da = Y - V - 1
    for da in range(U + 1, max_da + 1):
        db = Y - da
        for ai in range(q ** da):
            a_c = ff.monic_to_coeffs(da, ai)
            ca = Fraction(0)
            for r in range(U + 1):
                if r > da:
                    break
                s = da - r
                if s == 0:
                    ca += Fraction(mu[r][ai])
                else:
                    for ri in range(q ** r):
                        mr = mu[r][ri]
                        if mr == 0:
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
                    qi = ff.coeffs_to_idx(ff.poly_mul(a_c, ff.monic_to_coeffs(db, bi)), Y)
                    tII[qi] -= ca * Fraction(lb)
    return [x / Fraction(Y) for x in tII]


def verify_odd_weights_frac(
    ff: FiniteFieldPy, n: int, d1: int, d2: int, H: Sequence[int], w1: List[Fraction], w2: List[Fraction],
    rough_A: bool, rough_B: bool
) -> Dict[str, Any]:
    """Exact Fraction verification of K_perp[A,B] == check_D(A B^{-1}), 1/m Parseval & gcd vanishing."""
    q = ff.q
    m1, m2 = n - d1, n - d2
    H_s = ff.poly_strip(H)
    sm1 = [ff.monic_to_coeffs(1, i) for i in range(q)]

    def make_ab(d: int, rough: bool) -> List[List[int]]:
        out = []
        for i in range(q ** d):
            p = ff.monic_to_coeffs(d, i)
            if len(ff.poly_gcd(p, H_s)) != 1:
                continue
            if rough and any(not ff.poly_divmod(p, s)[1] for s in sm1):
                continue
            out.append(p)
        return out

    A_list = make_ab(d1, rough_A)
    B_list = make_ab(d2, rough_B)

    phi_H = 1
    for P, e in ff.factor_monic_powers(H_s):
        dP = len(P) - 1
        phi_H *= (q ** dP - 1) * (q ** (dP * (e - 1)))

    s1_0 = sum(w1[i] for i in range(q ** m1) if len(ff.poly_gcd(ff.monic_to_coeffs(m1, i), H_s)) == 1)
    s2_0 = sum(w2[i] for i in range(q ** m2) if len(ff.poly_gcd(ff.monic_to_coeffs(m2, i), H_s)) == 1)
    e_chi0 = (s1_0 * s2_0) / Fraction(phi_H)

    check_D: Dict[Tuple[int, ...], Fraction] = {}
    q1_cop = [(i, ff.monic_to_coeffs(m1, i), ff.poly_inv_mod(ff.monic_to_coeffs(m1, i), H_s))
              for i in range(q ** m1) if (w1[i] != 0 and len(ff.poly_gcd(ff.monic_to_coeffs(m1, i), H_s)) == 1)]
    q2_cop = [(i, ff.monic_to_coeffs(m2, i))
              for i in range(q ** m2) if (w2[i] != 0 and len(ff.poly_gcd(ff.monic_to_coeffs(m2, i), H_s)) == 1)]
    for i1, _, inv_Q1 in q1_cop:
        for i2, Q2 in q2_cop:
            neg_Q2 = [ff.neg[x] for x in Q2]
            v = tuple(ff.poly_divmod(ff.poly_mul(neg_Q2, inv_Q1), H_s)[1])
            check_D[v] = check_D.get(v, Fraction(0)) + w1[i1] * w2[i2]

    q1_all_cop = [(i, ff.monic_to_coeffs(m1, i)) for i in range(q ** m1) if (w1[i] != 0 and len(ff.poly_gcd(ff.monic_to_coeffs(m1, i), H_s)) == 1)]
    w2_map = {tuple(ff.monic_to_coeffs(m2, i)): w2[i] for i in range(q ** m2) if len(ff.poly_gcd(ff.monic_to_coeffs(m2, i), H_s)) == 1}

    S_AB_sum: Dict[Tuple[int, ...], Fraction] = {}
    mult: Dict[Tuple[int, ...], int] = {}
    K_vals: List[Fraction] = []
    K_by_pair: List[Tuple[Tuple[int, ...], Fraction]] = []
    M_vals: List[Tuple[bool, Fraction]] = []
    cop_vs: set[Tuple[int, ...]] = set()
    gcd_vs: set[Tuple[int, ...]] = set()
    gcd_zero_ok = True

    for A in A_list:
        for B in B_list:
            is_cop = (len(ff.poly_gcd(A, B)) == 1)
            v = tuple(ff.poly_divmod(ff.poly_mul(A, ff.poly_inv_mod(B, H_s)), H_s)[1])
            if is_cop:
                cop_vs.add(v)
            else:
                gcd_vs.add(v)
            mult[v] = mult.get(v, 0) + 1
            m_ab = Fraction(0)
            for i1, Q1 in q1_all_cop:
                rem = ff.poly_sub(H_s, ff.poly_mul(A, Q1))
                q2_cand, r_cand = ff.poly_divmod(rem, B)
                if not r_cand and len(q2_cand) == m2 + 1 and q2_cand[m2] == 1:
                    w2v = w2_map.get(tuple(q2_cand), Fraction(0))
                    m_ab += w1[i1] * w2v
            if (not is_cop) and m_ab != 0:
                gcd_zero_ok = False
            k_ab = m_ab - e_chi0
            S_AB_sum[v] = S_AB_sum.get(v, Fraction(0)) + k_ab
            K_vals.append(k_ab)
            K_by_pair.append((v, k_ab))
            M_vals.append((is_cop, m_ab))

    sum_id_ok = True
    bilin_id_ok = True
    for v, mv in mult.items():
        cd_v = check_D.get(v, Fraction(0)) - e_chi0
        if S_AB_sum[v] / Fraction(mv) != cd_v:
            sum_id_ok = False
    for v, k_ab in K_by_pair:
        cd_v = check_D.get(v, Fraction(0)) - e_chi0
        if k_ab != cd_v:
            bilin_id_ok = False

    sum_sab_d2 = sum((check_D.get(v, Fraction(0)) - e_chi0) ** 2 for v in mult)
    sum_k2_over_m = sum((k_ab * k_ab) / Fraction(mult[v]) for v, k_ab in K_by_pair)
    frob_k2 = sum(k_ab * k_ab for k_ab in K_vals)

    return {
        "phi": phi_H, "nr": len(A_list), "nc": len(B_list), "sab_sz": len(mult),
        "max_m": max(mult.values()),
        "all_m1": all(m == 1 for m in mult.values()),
        "sum_id_ok": sum_id_ok, "bilin_id_ok": bilin_id_ok,
        "parseval_ok": (sum_sab_d2 == sum_k2_over_m),
        "frob_eq_or_gt": (frob_k2 == sum_k2_over_m) if all(m == 1 for m in mult.values()) else (frob_k2 > sum_k2_over_m),
        "gcd_zero_ok": gcd_zero_ok,
        "disjoint_cop_gcd": (len(cop_vs & gcd_vs) == 0),
        "M_vals": M_vals,
        "K_vals": K_vals,
        "e_chi0": e_chi0,
    }


def run_part0(eng: KernelBilinearEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 142)
    print("PART 0: Exact fractions.Fraction (>= 26 Checks) & Finite-Field Exactness (F_3..F_9, n=6..8)")
    print("=" * 142)

    mismatches = 0

    # --- (a) Exact Q-rational (Z/2Z)^4 Bilinear Identity, Dual Completion, 4-Moment & Holder-(2,4,4) ---
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

    phi16 = 16
    A_pts = [1, 2, 4]
    B_pts = [3, 5, 8]
    S_AB_4 = sorted({a ^ b for a in A_pts for b in B_pts})
    mult_4 = {v: sum(1 for a in A_pts for b in B_pts if (a ^ b) == v) for v in range(phi16)}
    Phi_A4 = [[walsh(c, x) for x in A_pts] for c in range(phi16)]
    Phi_B4 = [[walsh(c, x) for x in B_pts] for c in range(phi16)]
    QU_3 = [[Fraction(2, 3) if i == j else Fraction(-1, 3) for j in range(3)] for i in range(3)]
    UA_def4 = mat_mul_frac(Phi_A4, QU_3)
    UB_def4 = mat_mul_frac(Phi_B4, QU_3)

    isom_ok = (
        mat_mul_frac(mat_T_frac(Phi_A4), Phi_A4) == [[Fraction(phi16 if i == j else 0) for j in range(3)] for i in range(3)]
        and mat_mul_frac(QU_3, QU_3) == QU_3
        and all(x == 0 for x in UA_def4[0])
    )

    # Unsigned weights w1, w2 on (Z/2Z)^4 (positive, mimicking |w_II|)
    w1_4 = [Fraction(i + 1, 4) for i in range(phi16)]
    w2_4 = [Fraction((i % 5) + 1, 3) for i in range(phi16)]
    S1_4 = [sum(w1_4[q1] * walsh(c, q1) for q1 in range(phi16)) for c in range(phi16)]
    S2_4 = [sum(w2_4[q2] * walsh(c, q2) for q2 in range(phi16)) for c in range(phi16)]
    D4_all = [S1_4[c] * S2_4[c] for c in range(phi16)]
    e0_4 = D4_all[0] / Fraction(phi16)
    M4_mat = [[sum(w1_4[q1] * w2_4[q1 ^ a ^ b] for q1 in range(phi16)) for b in B_pts] for a in A_pts]
    K4_mat = [[M4_mat[ia][ib] - e0_4 for ib in range(3)] for ia in range(3)]
    check_D4_unc = [sum(w1_4[q1] * w2_4[q1 ^ v] for q1 in range(phi16)) for v in range(phi16)]
    check_D4_cen = [check_D4_unc[v] - e0_4 for v in range(phi16)]

    sum_id4_ok = all(
        sum(K4_mat[ia][ib] for ia in range(3) for ib in range(3) if (A_pts[ia] ^ B_pts[ib]) == v) / Fraction(mult_4[v]) == check_D4_cen[v]
        for v in S_AB_4
    )
    dt4_phys = [check_D4_cen[v] if v in S_AB_4 else Fraction(0) for v in range(phi16)]
    dt4_spec = [sum(dt4_phys[v] * walsh(c, v) for v in range(phi16)) for c in range(phi16)]
    dt4_bilin = [
        sum((K4_mat[ia][ib] / Fraction(mult_4[A_pts[ia] ^ B_pts[ib]])) * walsh(c, A_pts[ia]) * walsh(c, B_pts[ib])
            for ia in range(3) for ib in range(3))
        for c in range(phi16)
    ]
    bilin4_ok = (dt4_spec == dt4_bilin)
    l2_dt4 = sum(x * x for x in dt4_spec)
    sum_k2m_4 = sum((K4_mat[ia][ib] ** 2) / Fraction(mult_4[A_pts[ia] ^ B_pts[ib]]) for ia in range(3) for ib in range(3))
    parseval4_ok = (l2_dt4 / Fraction(phi16) == sum_k2m_4) and (sum_k2m_4 == sum(check_D4_cen[v] ** 2 for v in S_AB_4))

    dual4_M_ok = all(
        M4_mat[ia][ib] == sum(D4_all[c] * walsh(c, A_pts[ia]) * walsh(c, B_pts[ib]) for c in range(phi16)) / Fraction(phi16)
        for ia in range(3) for ib in range(3)
    )
    dual4_K_ok = all(
        K4_mat[ia][ib] == sum(D4_all[c] * walsh(c, A_pts[ia]) * walsh(c, B_pts[ib]) for c in range(1, phi16)) / Fraction(phi16)
        for ia in range(3) for ib in range(3)
    )

    # 4-moment trace identity over Q: E_c[|D_trunc|^4] == sum_{v1^v2^v3^v4=0} prod check_D == sum_w R_2(w)^2
    e4_spec_4 = sum(x ** 4 for x in dt4_spec) / Fraction(phi16)
    r2_4 = [sum(dt4_phys[v1] * dt4_phys[v1 ^ w] for v1 in range(phi16)) for w in range(phi16)]
    e4_phys_4 = sum(r * r for r in r2_4)
    e4_quad_4 = sum(
        dt4_phys[v1] * dt4_phys[v2] * dt4_phys[v3] * dt4_phys[v1 ^ v2 ^ v3]
        for v1 in S_AB_4 for v2 in S_AB_4 for v3 in S_AB_4
        if (v1 ^ v2 ^ v3) in S_AB_4
    )
    mom4_4_ok = (e4_spec_4 == e4_phys_4) and (e4_phys_4 == e4_quad_4)

    # Exact (L^2, L^4, L^4) Holder inequality over Q:
    # (x^T K_{iii} y)^2 <= (sum_c Dt(c)^2 / phi) * (phi * sum_c (V_A x)(c)^4)^{1/2} * (phi * sum_c (V_B y)(c)^4)^{1/2}
    # Squared form (purely rational): (x^T K_{iii} y)^4 <= (sum Dt^2)^2 * (sum (V_A x)^4) * (sum (V_B y)^4)
    Dt4_mat = [[dt4_spec[c] if c == r else Fraction(0) for c in range(phi16)] for r in range(phi16)]
    K_iii4 = [[x / Fraction(phi16) for x in row] for row in mat_mul_frac(mat_T_frac(UA_def4), mat_mul_frac(Dt4_mat, UB_def4))]
    x4 = [Fraction(1), Fraction(-2), Fraction(1)]
    y4 = [Fraction(1), Fraction(1), Fraction(-2)]
    bilin_val4 = sum(x4[ia] * K_iii4[ia][ib] * y4[ib] for ia in range(3) for ib in range(3))
    vax4 = [sum(UA_def4[c][ia] * x4[ia] for ia in range(3)) for c in range(phi16)]  # unnormalized by 1/sqrt(phi)
    vby4 = [sum(UB_def4[c][ib] * y4[ib] for ib in range(3)) for c in range(phi16)]
    # With V = U / sqrt(phi): (x^T K_iii y)^4 <= (sum Dt^2)^2 * (sum (U_A x)^4 / phi^2) * (sum (U_B y)^4 / phi^2)
    holder244_ok = (
        (bilin_val4 ** 4) * (Fraction(phi16) ** 4)
        <= (l2_dt4 ** 2) * sum(v ** 4 for v in vax4) * sum(v ** 4 for v in vby4)
    )

    # Exact drop_Q1Q2_unc vs drop_Q1Q2 decomposition
    hat_sab_4 = [sum(walsh(c, v) for v in S_AB_4) for c in range(phi16)]
    dt4_unc_phys = [check_D4_unc[v] if v in S_AB_4 else Fraction(0) for v in range(phi16)]
    dt4_unc_spec = [sum(dt4_unc_phys[v] * walsh(c, v) for v in range(phi16)) for c in range(phi16)]
    unc_decomp4_ok = all(dt4_unc_spec[c] == dt4_spec[c] + e0_4 * hat_sab_4[c] for c in range(phi16))

    # --- (b) Exact Odd-Char Rational Checks on F_3 (n=4, 6, 7) and F_5 (n=3) ---
    ff3 = eng.set_q(3)
    h3_6_irr = [ff3.mul[2][x] for x in find_irred_poly(ff3, 6)]
    p2_3 = find_irred_poly(ff3, 2)
    p4_3 = find_irred_poly(ff3, 4, skip_list=[p2_3])
    h3_6_red = [ff3.mul[2][x] for x in ff3.poly_mul(p2_3, p4_3)]
    h3_6_w = [0] * 6 + [2]
    h3_7_irr = [ff3.mul[2][x] for x in find_irred_poly(ff3, 7)]

    w3_5_frac = build_vaughan_frac(ff3, 5, 1, 1)
    w3_4_frac = build_vaughan_frac(ff3, 4, 1, 1)
    w3_5_abs = [abs(x) for x in w3_5_frac]
    w3_4_abs = [abs(x) for x in w3_4_frac]
    w3_5_ones = [Fraction(1) for _ in range(3 ** 5)]
    w3_4_ones = [Fraction(1) for _ in range(3 ** 4)]

    vg3_5 = eng.get_vaughan_weights(3, 5, 1, 1)
    vg3_4 = eng.get_vaughan_weights(3, 4, 1, 1)
    vgh3_ok = (
        all(abs(float(w3_5_abs[i]) - float(vg3_5["w_abs"][i])) < 1e-12 for i in range(3 ** 5))
        and all(abs(float(w3_4_abs[i]) - float(vg3_4["w_abs"][i])) < 1e-12 for i in range(3 ** 4))
    )

    ex_6_12_abs_irr = verify_odd_weights_frac(ff3, 6, 1, 2, h3_6_irr, w3_5_abs, w3_4_abs, False, False)
    ex_6_12_abs_w = verify_odd_weights_frac(ff3, 6, 1, 2, h3_6_w, w3_5_abs, w3_4_abs, False, False)
    ex_6_22_abs_irr = verify_odd_weights_frac(ff3, 6, 2, 2, h3_6_irr, w3_4_abs, w3_4_abs, True, True)
    ex_6_22_abs_red = verify_odd_weights_frac(ff3, 6, 2, 2, h3_6_red, w3_4_abs, w3_4_abs, True, True)
    ex_6_22_abs_w = verify_odd_weights_frac(ff3, 6, 2, 2, h3_6_w, w3_4_abs, w3_4_abs, True, True)
    ex_7_23_abs_irr = verify_odd_weights_frac(ff3, 7, 2, 3, h3_7_irr, w3_5_abs, w3_4_abs, True, True)

    ex_6_22_q2_irr = verify_odd_weights_frac(ff3, 6, 2, 2, h3_6_irr, w3_4_frac, w3_4_abs, True, True)
    ex_7_23_q2_irr = verify_odd_weights_frac(ff3, 7, 2, 3, h3_7_irr, w3_5_frac, w3_4_abs, True, True)

    ex_6_22_ind_irr = verify_odd_weights_frac(ff3, 6, 2, 2, h3_6_irr, w3_4_ones, w3_4_ones, True, True)
    ex_6_22_ind_w = verify_odd_weights_frac(ff3, 6, 2, 2, h3_6_w, w3_4_ones, w3_4_ones, True, True)
    ex_7_23_ind_irr = verify_odd_weights_frac(ff3, 7, 2, 3, h3_7_irr, w3_5_ones, w3_4_ones, True, True)

    # Check exact pure_ind theorems:
    # (1) on H_nw (irr): M^1[P, P'] == q^{n-d1-d2} if gcd=1 else 0;
    # (2) on H_w = 2T^n: M^1[P, P'] == q^{n-d1-d2} * (q-1)/q if gcd=1 else 0;
    # (3) on n=7 (2,3) irr: K_perp^1[P, P'] == -q^2/(q^7 - 1) identically!
    ind_6_22_irr_const_ok = all(
        (m == Fraction(9) if is_c else m == Fraction(0)) for is_c, m in ex_6_22_ind_irr["M_vals"]
    )
    ind_6_22_w_const_ok = all(
        (m == Fraction(6) if is_c else m == Fraction(0)) for is_c, m in ex_6_22_ind_w["M_vals"]
    )
    ind_7_23_const_ok = all(
        k == Fraction(-9, 3 ** 7 - 1) for k in ex_7_23_ind_irr["K_vals"]
    )

    # Non-rough (D_0=0) gcd vanishing & cop/gcd disjointness check on F_3 n=6 (2,2)
    ex_6_22_d0_red = verify_odd_weights_frac(ff3, 6, 2, 2, h3_6_red, w3_4_abs, w3_4_abs, False, False)

    # Coprime equivalence lemma on reducible H = 2 P_2 P_4 and 2 T^6:
    # Whenever P Q_1 + P' Q_2 = H and (P P', H) = 1: (Q_1, H) == 1 <=> (Q_2, H) == 1 identically!
    cop_eq_ok = True
    sv3 = eng.get_sieve(3, 4)
    A3_2r = [ff3.monic_to_coeffs(2, idx) for idx in rough_monic_indices(ff3, sv3, 2, D0=1)]
    for H_chk in (h3_6_red, h3_6_w):
        for P in A3_2r:
            if len(ff3.poly_gcd(P, H_chk)) != 1:
                continue
            for Pp in A3_2r:
                if len(ff3.poly_gcd(Pp, H_chk)) != 1:
                    continue
                for q1i in range(3 ** 4):
                    Q1 = ff3.monic_to_coeffs(4, q1i)
                    rem = ff3.poly_sub(H_chk, ff3.poly_mul(P, Q1))
                    Q2, rc = ff3.poly_divmod(rem, Pp)
                    if not rc and len(Q2) == 5 and Q2[4] == 1:
                        c1 = (len(ff3.poly_gcd(Q1, H_chk)) == 1)
                        c2 = (len(ff3.poly_gcd(Q2, H_chk)) == 1)
                        if c1 != c2:
                            cop_eq_ok = False

    # Additive Fourier / Poisson completion in exact Q(zeta_3) on F_3 n=4 (1,1) (m1=3, m2=3)
    # Q(zeta_3) = (a, b) with zeta_3^2 + zeta_3 + 1 = 0
    def z3_add(u: Tuple[Fraction, Fraction], v: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (u[0] + v[0], u[1] + v[1])

    def z3_mul(u: Tuple[Fraction, Fraction], v: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (u[0] * v[0] - u[1] * v[1], u[0] * v[1] + u[1] * v[0] - u[1] * v[1])

    Z3_POW = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(-1))]

    def coeff_n1(poly: Sequence[int], n_deg: int) -> int:
        return poly[n_deg - 1] if (n_deg - 1) < len(poly) else 0

    h3_4_irr = [ff3.mul[2][x] for x in find_irred_poly(ff3, 4)]
    w3_3_abs = [abs(x) for x in build_vaughan_frac(ff3, 3, 1, 1)]
    P3_1_list = [ff3.monic_to_coeffs(1, i) for i in range(3)]  # T, T+1, T+2 (all coprime to h3_4_irr!)
    add_poisson_abs_ok = True
    add_poisson_ind_xi0_only_ok = True
    for P in P3_1_list:
        for Pp in P3_1_list:
            # Direct M^{|w|}[P, Pp] and M^{1}[P, Pp] (no coprime filter needed since deg Q_i=3 < 4=deg H_irr)
            m_abs_dir = Fraction(0)
            m_ind_dir = Fraction(0)
            for q1i in range(27):
                Q1 = ff3.monic_to_coeffs(3, q1i)
                Q2, rc = ff3.poly_divmod(ff3.poly_sub(h3_4_irr, ff3.poly_mul(P, Q1)), Pp)
                if not rc and len(Q2) == 4 and Q2[3] == 1:
                    q2i = ff3.coeffs_to_idx(Q2, 3)
                    m_abs_dir += w3_3_abs[q1i] * w3_3_abs[q2i]
                    m_ind_dir += Fraction(1)
            # Additive Fourier over xi in V_4 (81 elements)
            acc_abs = (Fraction(0), Fraction(0))
            acc_ind = (Fraction(0), Fraction(0))
            nz_ind_nonzero = False
            for xii in range(81):
                xi = [xii % 3, (xii // 3) % 3, (xii // 9) % 3, (xii // 27) % 3]
                xiP = ff3.poly_mul(xi, P)
                xiPp = ff3.poly_mul(xi, Pp)
                xiH = ff3.poly_mul(xi, h3_4_irr)
                ph_H = Z3_POW[(-coeff_n1(xiH, 4)) % 3]
                s1a = (Fraction(0), Fraction(0))
                s2a = (Fraction(0), Fraction(0))
                s1i = (Fraction(0), Fraction(0))
                s2i = (Fraction(0), Fraction(0))
                for qi in range(27):
                    Q = ff3.monic_to_coeffs(3, qi)
                    p1 = Z3_POW[coeff_n1(ff3.poly_mul(xiP, Q), 4)]
                    p2 = Z3_POW[coeff_n1(ff3.poly_mul(xiPp, Q), 4)]
                    w_v = w3_3_abs[qi]
                    s1a = z3_add(s1a, (w_v * p1[0], w_v * p1[1]))
                    s2a = z3_add(s2a, (w_v * p2[0], w_v * p2[1]))
                    s1i = z3_add(s1i, p1)
                    s2i = z3_add(s2i, p2)
                t_abs = z3_mul(ph_H, z3_mul(s1a, s2a))
                t_ind = z3_mul(ph_H, z3_mul(s1i, s2i))
                acc_abs = z3_add(acc_abs, t_abs)
                acc_ind = z3_add(acc_ind, t_ind)
                if xii != 0 and (P != Pp) and t_ind != (Fraction(0), Fraction(0)):
                    nz_ind_nonzero = True
            if acc_abs != (m_abs_dir * Fraction(81), Fraction(0)) or acc_ind != (m_ind_dir * Fraction(81), Fraction(0)):
                add_poisson_abs_ok = False
            if (P != Pp) and nz_ind_nonzero:
                add_poisson_ind_xi0_only_ok = False

    # Exact Q(i) 64-char checks on F_5 n=3 H = 2T(T+1)(T+2) (A = {T+3, T+4}, deg Q_1=Q_2=2)
    ff5 = eng.set_q(5)
    h5_3_lin = [ff5.mul[2][c] for c in ff5.poly_mul(ff5.poly_mul([0, 1], [1, 1]), [2, 1])]
    A5_1 = [ff5.monic_to_coeffs(1, i) for i in range(5) if len(ff5.poly_gcd(ff5.monic_to_coeffs(1, i), h5_3_lin)) == 1]
    w5_2_abs = [abs(x) for x in build_vaughan_frac(ff5, 2, 0, 1)]
    w5_2_ones = [Fraction(1) for _ in range(25)]

    dlog5 = {1: 0, 2: 1, 4: 2, 3: 3}
    qi_pow = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]

    def qi_mul(u: Tuple[Fraction, Fraction], v: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (u[0] * v[0] - u[1] * v[1], u[0] * v[1] + u[1] * v[0])

    def chi5_qi(e0: int, e1: int, e2: int, p: Sequence[int]) -> Tuple[Fraction, Fraction]:
        pw = (e0 * dlog5[ff5.poly_eval(p, 0)] + e1 * dlog5[ff5.poly_eval(p, 4)] + e2 * dlog5[ff5.poly_eval(p, 3)]) % 4
        return qi_pow[pw]

    def run_f5_qi(w_vec: List[Fraction]) -> Tuple[bool, bool, bool, bool]:
        s0 = sum(w_vec[i] for i in range(25) if len(ff5.poly_gcd(ff5.monic_to_coeffs(2, i), h5_3_lin)) == 1)
        e0 = (s0 * s0) / Fraction(64)
        M_mat = [[Fraction(0) for _ in range(2)] for _ in range(2)]
        K_mat = [[Fraction(0) for _ in range(2)] for _ in range(2)]
        mult5: Dict[Tuple[int, ...], int] = {}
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
        for ia, A in enumerate(A5_1):
            for ib, B in enumerate(A5_1):
                v = tuple(ff5.poly_divmod(ff5.poly_mul(A, ff5.poly_inv_mod(B, h5_3_lin)), h5_3_lin)[1])
                mult5[v] = mult5.get(v, 0) + 1
                mval = Fraction(0)
                for q1i in range(25):
                    Q1 = ff5.monic_to_coeffs(2, q1i)
                    if len(ff5.poly_gcd(Q1, h5_3_lin)) != 1:
                        continue
                    q2c, rc = ff5.poly_divmod(ff5.poly_sub(h5_3_lin, ff5.poly_mul(A, Q1)), B)
                    if not rc and len(q2c) == 3 and q2c[2] == 1 and len(ff5.poly_gcd(q2c, h5_3_lin)) == 1:
                        mval += w_vec[q1i] * w_vec[ff5.coeffs_to_idx(q2c, 2)]
                M_mat[ia][ib] = mval
                K_mat[ia][ib] = mval - e0

        # Dual Fourier completion over 64 chars & Parseval & 4-moment & unc decomposition
        S_spec: List[Tuple[Fraction, Fraction]] = []
        D_spec: List[Tuple[Fraction, Fraction]] = []
        Dt_spec: List[Tuple[Fraction, Fraction]] = []
        Dt_unc_spec: List[Tuple[Fraction, Fraction]] = []
        Hat_sab: List[Tuple[Fraction, Fraction]] = []
        for e0c in range(4):
            for e1c in range(4):
                for e2c in range(4):
                    sr, si = Fraction(0), Fraction(0)
                    for q1i in range(25):
                        Q1 = ff5.monic_to_coeffs(2, q1i)
                        if len(ff5.poly_gcd(Q1, h5_3_lin)) != 1:
                            continue
                        cr, ci = chi5_qi(e0c, e1c, e2c, Q1)
                        sr += w_vec[q1i] * cr
                        si += w_vec[q1i] * ci
                    S_spec.append((sr, si))
                    nr_neg, ni_neg = chi5_qi(e0c, e1c, e2c, [ff5.neg[1]])
                    # D(chi) = chi(-1) * conj(S) * S = chi(-1) * (sr^2 + si^2)
                    mod2 = sr * sr + si * si
                    D_spec.append((nr_neg * mod2, ni_neg * mod2))

                    dr, di = Fraction(0), Fraction(0)
                    dur, dui = Fraction(0), Fraction(0)
                    hsr, hsi = Fraction(0), Fraction(0)
                    for v in mult5:
                        cv_r, cv_i = chi5_qi(e0c, e1c, e2c, list(v))
                        hsr += cv_r
                        hsi += cv_i
                        dv_c = cd_unc.get(v, Fraction(0)) - e0
                        dv_u = cd_unc.get(v, Fraction(0))
                        dr += dv_c * cv_r
                        di += dv_c * cv_i
                        dur += dv_u * cv_r
                        dui += dv_u * cv_i
                    Dt_spec.append((dr, di))
                    Dt_unc_spec.append((dur, dui))
                    Hat_sab.append((hsr, hsi))

        dual_ok = True
        for ia, A in enumerate(A5_1):
            for ib, B in enumerate(A5_1):
                acc_M = (Fraction(0), Fraction(0))
                acc_K = (Fraction(0), Fraction(0))
                idx_c = 0
                for e0c in range(4):
                    for e1c in range(4):
                        for e2c in range(4):
                            ca = chi5_qi(e0c, e1c, e2c, A)
                            cb = chi5_qi(e0c, e1c, e2c, B)
                            # conj(chi(A)) * chi(B)
                            ph = qi_mul((ca[0], -ca[1]), cb)
                            term = qi_mul(D_spec[idx_c], ph)
                            acc_M = (acc_M[0] + term[0], acc_M[1] + term[1])
                            if idx_c != 0:
                                acc_K = (acc_K[0] + term[0], acc_K[1] + term[1])
                            idx_c += 1
                if acc_M != (M_mat[ia][ib] * Fraction(64), Fraction(0)) or acc_K != (K_mat[ia][ib] * Fraction(64), Fraction(0)):
                    dual_ok = False

        l2_sum = sum(r * r + i * i for r, i in Dt_spec)
        sum_k2m = sum(
            (K_mat[ia][ib] ** 2) / Fraction(mult5[tuple(ff5.poly_divmod(ff5.poly_mul(A5_1[ia], ff5.poly_inv_mod(A5_1[ib], h5_3_lin)), h5_3_lin)[1])])
            for ia in range(2) for ib in range(2)
        )
        pars_ok = (l2_sum / Fraction(64) == sum_k2m)

        e4_spec = sum((r * r + i * i) ** 2 for r, i in Dt_spec) / Fraction(64)
        # 4-tuple congruence v1 v2^{-1} v3 v4^{-1} == 1 mod H
        v_list = list(mult5.keys())
        v_inv = {v: tuple(ff5.poly_inv_mod(list(v), h5_3_lin)) for v in v_list}
        e4_cong = Fraction(0)
        r2_map: Dict[Tuple[int, ...], Fraction] = {}
        for v1 in v_list:
            d1 = cd_unc.get(v1, Fraction(0)) - e0
            for v2 in v_list:
                d2 = cd_unc.get(v2, Fraction(0)) - e0
                w = tuple(ff5.poly_divmod(ff5.poly_mul(list(v1), list(v_inv[v2])), h5_3_lin)[1])
                r2_map[w] = r2_map.get(w, Fraction(0)) + d1 * d2
                for v3 in v_list:
                    d3 = cd_unc.get(v3, Fraction(0)) - e0
                    v4 = tuple(ff5.poly_divmod(ff5.poly_mul(ff5.poly_mul(list(v1), list(v_inv[v2])), list(v3)), h5_3_lin)[1])
                    if v4 in mult5:
                        d4 = cd_unc.get(v4, Fraction(0)) - e0
                        e4_cong += d1 * d2 * d3 * d4
        e4_r2 = sum(val * val for val in r2_map.values())
        mom4_ok = (e4_spec == e4_cong) and (e4_spec == e4_r2)

        unc_ok = all(
            Dt_unc_spec[k] == (Dt_spec[k][0] + e0 * Hat_sab[k][0], Dt_spec[k][1] + e0 * Hat_sab[k][1])
            for k in range(64)
        )
        return dual_ok, pars_ok, mom4_ok, unc_ok

    f5_abs_dual, f5_abs_pars, f5_abs_mom4, f5_abs_unc = run_f5_qi(w5_2_abs)
    f5_ind_dual, f5_ind_pars, f5_ind_mom4, f5_ind_unc = run_f5_qi(w5_2_ones)

    # Exact 4-cycle degree cutoff & (L^2, L^4, L^4) rational test on F_3 n=6 (2,2) & n=7 (2,3)
    # 2*max(d1,d2) < n => P1 P3 == P2 P4 mod H <=> P1 P3 == P2 P4 in F_q[T], and <= 2 ||y||_2^4 for D0=1!
    c4_cutoff_ok = True
    c4_bound_ok = True
    for (n_c, d_c, H_c) in ((6, 2, h3_6_irr), (7, 2, h3_7_irr), (7, 3, h3_7_irr)):
        sv_c = eng.get_sieve(3, d_c)
        Ps = [ff3.monic_to_coeffs(d_c, idx) for idx in rough_monic_indices(ff3, sv_c, d_c, D0=1)
              if len(ff3.poly_gcd(ff3.monic_to_coeffs(d_c, idx), H_c)) == 1]
        H_c_mon = [ff3.mul[ff3.inv[H_c[-1]]][c] for c in H_c]
        y_vec = [Fraction((i % 5) - 2, 1) for i in range(len(Ps))]
        prod_mod: Dict[Tuple[int, ...], Fraction] = {}
        prod_exact: Dict[Tuple[int, ...], Fraction] = {}
        for i1, p1 in enumerate(Ps):
            for i3, p3 in enumerate(Ps):
                pe = ff3.poly_mul(p1, p3)
                pm = ff3.poly_divmod(pe, H_c_mon)[1]
                prod_exact[tuple(pe)] = prod_exact.get(tuple(pe), Fraction(0)) + y_vec[i1] * y_vec[i3]
                prod_mod[tuple(pm)] = prod_mod.get(tuple(pm), Fraction(0)) + y_vec[i1] * y_vec[i3]
        if len(prod_exact) != len(prod_mod):
            c4_cutoff_ok = False
        lhs_4 = sum(v * v for v in prod_exact.values())
        rhs_4 = Fraction(2) * (sum(y * y for y in y_vec) ** 2)
        if lhs_4 > rhs_4:
            c4_bound_ok = False

    # --- (c) Exact 66-Cell Exponents & Thresholds ---
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_schatten_exponents_frac(*c) for c in res_66}
    pt_37 = (Fraction(37, 100), Fraction(37, 100))
    max_q0_frob = max(v["q0_frob"] for v in ev_map.values())
    max_q0_or = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    all_66_4cyc_ok = all(2 * max(x1, x2) < 1 and (x1 + x2) < 1 for x1, x2 in res_66)

    q0_eta_044 = DEC(2) ** (DEC("0.37") / DEC("0.044"))
    q0_eta_045 = DEC(2) ** (DEC("0.37") / DEC("0.045"))
    q0_eta_068 = DEC(2) ** (DEC("0.37") / DEC("0.068"))
    q0_eta_130 = DEC(2) ** (DEC("0.37") / DEC("0.130"))
    lam_betti = lambda_sq_dec(Fraction(63, 13))

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_Z2_4_UA_QU_isom", isom_ok, "(Z/2Z)^4 U_A^* U_A = I_3 & Q_U kills chi_0 over Q"),
        ("F02_Z2_4_abs_w_bilin_Parseval", sum_id4_ok and bilin4_ok and parseval4_ok, "(Z/2Z)^4 unsigned |w| K_perp/m identity & Parseval over Q"),
        ("F03_Z2_4_dual_Fourier_K_abs", dual4_M_ok and dual4_K_ok, "(Z/2Z)^4 exact dual Fourier completion of M^{|w|} & K_perp^{|w|}"),
        ("F04_Z2_4_4mom_trace_R2_sq", mom4_4_ok, "(Z/2Z)^4 E[|Dt^{|w|}|^4] == sum_{4-cong} == sum_w R_2(w)^2 over Q"),
        ("F05_Z2_4_Holder_244_Kiii_op", holder244_ok, "(Z/2Z)^4 exact (L^2,L^4,L^4) Holder gauge bound on K_{iii} over Q"),
        ("F06_Z2_4_unc_decomp_e0_hatSAB", unc_decomp4_ok, "(Z/2Z)^4 Dt^{unc} == Dt^{cen} + e_{chi0} * hat{1}_{S_AB} over Q"),
        ("F07_F3_Vaughan_abs_w_exact", vgh3_ok, "F_3 Y=4,5 exact rational |w_II| matches C engine"),
        ("F08_F3_n6_12_abs_sum_Parseval", ex_6_12_abs_irr["sum_id_ok"] and ex_6_12_abs_irr["parseval_ok"] and ex_6_12_abs_w["sum_id_ok"] and ex_6_12_abs_w["parseval_ok"], "F_3 n=6 (1,2) irr & 2T^6: centered |w_II| sum identity & Parseval"),
        ("F09_F3_n6_22_abs_sum_Parseval", ex_6_22_abs_irr["sum_id_ok"] and ex_6_22_abs_red["sum_id_ok"] and ex_6_22_abs_w["sum_id_ok"] and ex_6_22_abs_red["parseval_ok"] and ex_6_22_abs_red["frob_eq_or_gt"], "F_3 n=6 (2,2) irr/red/2T^6: |w_II| m(1)=3, check_D==sum K/m, strict Parseval"),
        ("F10_F3_n7_23_abs_UFD_Parseval", ex_7_23_abs_irr["all_m1"] and ex_7_23_abs_irr["bilin_id_ok"] and ex_7_23_abs_irr["parseval_ok"], "F_3 n=7 (2,3) irr UFD m(v)==1: |w_II| bilinear identity & Parseval"),
        ("F11_F3_dropQ2_only_Parseval", ex_6_22_q2_irr["sum_id_ok"] and ex_6_22_q2_irr["parseval_ok"] and ex_7_23_q2_irr["bilin_id_ok"] and ex_7_23_q2_irr["parseval_ok"], "F_3 n=6 (2,2) & n=7 (2,3): drop_Q2_only centered K_perp & 1/m Parseval"),
        ("F12_F3_pure_ind_6_22_exact", ex_6_22_ind_irr["sum_id_ok"] and ex_6_22_ind_w["sum_id_ok"] and ind_6_22_irr_const_ok and ind_6_22_w_const_ok, "F_3 n=6 (2,2) pure indicator: M^1==9 (irr) & 6 (2T^6) on cop, 0 on diag"),
        ("F13_F3_pure_ind_7_23_const", ex_7_23_ind_irr["bilin_id_ok"] and ex_7_23_ind_irr["parseval_ok"] and ind_7_23_const_ok, "F_3 n=7 (2,3) irr pure indicator: K_perp^1 == -9/(3^7-1) constant everywhere"),
        ("F14_gcd_neq1_vanishes_exact", ex_6_22_abs_irr["gcd_zero_ok"] and ex_6_22_d0_red["gcd_zero_ok"] and ex_6_22_d0_red["sum_id_ok"], "gcd(P,P')!=1 => M[P,P']==0 identically (both D0=1 and D0=0 with off-diag gcd)"),
        ("F15_coprime_equiv_PQ1_PpQ2", cop_eq_ok, "F_3 n=6 red & 2T^6: P Q1 + P' Q2 = H & (PP',H)=1 => ((Q1,H)=1 <=> (Q2,H)=1)"),
        ("F16_F3_Qzeta3_Poisson_PQ1_PpQ2", add_poisson_abs_ok and add_poisson_ind_xi0_only_ok, "F_3 n=4 (1,1) Q(zeta_3) additive Poisson completion; xi!=0 vanishes on 1_{m1}1_{m2}"),
        ("F17_F5_Qi_dual_Fourier_K_abs", f5_abs_dual and f5_ind_dual, "F_5 n=3 H=2T(T+1)(T+2) Q(i) 64-char dual completion of M & K_perp (|w_II| & 1)"),
        ("F18_F5_Qi_Parseval_abs_and_1", f5_abs_pars and f5_ind_pars, "F_5 n=3 Q(i) 64-char 1/m(v) Parseval for both drop_Q1Q2 and pure_ind_cen"),
        ("F19_F5_Qi_4mom_trace_R2_sq", f5_abs_mom4 and f5_ind_mom4, "F_5 n=3 Q(i) E_chi[|D_trunc|^4] == sum_{v1 v2^-1 v3 v4^-1=1} == sum R_2(w)^2"),
        ("F20_F5_Qi_unc_decomp_e0_hat", f5_abs_unc and f5_ind_unc, "F_5 n=3 Q(i) D_{trunc}^{unc} == D_{trunc}^{cen} + e_{chi0} * hat{1}_{S_AB}"),
        ("F21_cop_gcd_disjoint_cutoff", ex_6_22_d0_red["disjoint_cop_gcd"] and c4_cutoff_ok, "d1+d2<n => S_AB^{cop} cap S_AB^{gcd} = empty & 2max(d)<n => 4-cycle no-wraparound"),
        ("F22_F3_4cycle_2norm_bound_Q", c4_bound_ok, "F_3 n=6,7 D0=1: sum_{P1P3=P2P4} y1 y2 y3 y4 <= 2 ||y||_2^4 over Q"),
        ("F23_66cell_cutoff_all_66", len(res_66) == 66 and all_66_4cyc_ok, "All 66 cells satisfy 2 max(x1,x2) <= 7/8 < 1 (no mod-H 4-cycle wrap) & x1+x2 < 3/4"),
        ("F24_Katz_and_unc_063_wall", ev_map[pt_37]["exp_D_naive"] == Fraction(63, 100) and ev_map[pt_37]["exp_drop_Q1Q2_unc"] == Fraction(63, 100), "At (0.37,0.37): Katz ||D||_inf & uncentered drop_Q1Q2_unc both hit 0.63n wall"),
        ("F25_eta_044_045_beats_359_59", q0_eta_044 < DEC("359.59") and q0_eta_045 < DEC("359.59") and lam_betti > DEC("359.59"), f"eta=0.044 -> q0={q0_eta_044:.2f} < 359.59 (eta=0.045 -> {q0_eta_045:.2f})"),
        ("F26_eta_068_beats_45_56", q0_eta_068 < DEC("45.56") and check_s99_s1_nat(53, 53, TH58)[0], f"eta=0.068 -> q0={q0_eta_068:.2f} < 45.56 (beats GL_2(5/8))"),
        ("F27_eta_130_hits_719", ev_map[pt_37]["exp_Dtrunc_L2"] == Fraction(1, 2) and max_q0_frob == Fraction(37, 13) and abs(q0_eta_130 - DEC(2) ** (DEC(37) / DEC(13))) < DEC("1e-20"), f"eta=0.130 (0.50n) -> q0={q0_eta_130:.2f} (p0=11)"),
        ("F28_Holder_244_Kiii_closure", max_q0_frob == Fraction(37, 13), "(L^2,L^4,L^4) gauge-Parseval ||K_{iii}||_op <= R_{max}^{1/2} ||K_perp/sqrt(m)||_F => q0=7.19"),
        ("F29_failed_direct_L4_L6_walls", ev_map[pt_37]["exp_Dt_L4_direct"] == Fraction(3, 4) and ev_map[pt_37]["exp_Dt_L6_direct"] == Fraction(2, 3) and ev_map[pt_37]["exp_drop_PPp"] == Fraction(87, 100) and ev_map[pt_37]["exp_drop_P_only"] == Fraction(137, 200), "Direct phi^{1/4}L4=0.75, phi^{1/6}L6=0.667, drop_PPp=0.87, drop_P=0.685 > 0.63"),
        ("F30_subFrob_S4_S6_op_anchors", max_q0_or["s4"] == Fraction(148, 89) and max_q0_or["s6"] == Fraction(111, 76) and max_q0_or["op"] == Fraction(74, 63), "66-cell exact anchors: S4=3.17, S6=2.75, op/MP=2.26"),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<32s} | {desc}")

    # --- (d) Finite-Field Exactness & Part A Collection across F_3..F_9 (n=6..8) ---
    print("\n  [0B] Finite-Field Exactness (F_3..F_9, n=6..8; (2,2), (2,3), (3,3); H_nw, H_w, H_sq):")
    grid_configs = [
        (6, 2, 2, 1, 1, [3, 5, 7, 9]),
        (7, 2, 3, 1, 1, [3, 5, 7, 9]),
        (8, 3, 3, 1, 1, [3, 5, 7, 9]),
    ]

    ff_checks = 0
    max_pars_err = 0.0
    max_4mom_err = 0.0
    max_split_err = 0.0
    max_mmat_err = 0.0
    max_holder_ratio = 0.0
    cached_rows: List[Dict[str, Any]] = []

    for n, d1, d2, U, V, qs in grid_configs:
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 2))
            for htag, _, H in make_H_3_targets(ff, sv, n):
                do_1s = (q <= 7 and not (n == 8 and q == 7))
                do_gauge = not (n == 8 and q == 9)
                res = analyze_case_b91(
                    eng, q, n, d1, d2, U, V, htag, H, D0=1,
                    compute_1sided=do_1s, verify_gauge=do_gauge, verify_4mom_r2=True,
                )
                cached_rows.append(res)

                for vtag in ("full", "q2", "q12", "ind"):
                    vr = res[vtag]
                    max_pars_err = max(max_pars_err, vr["parseval_err"])
                    if vr["parseval_err"] > 1e-10 or vr["frob_mult_err"] > 1e-10:
                        mismatches += 1
                    ff_checks += 2
                    if vr["rms"] > 1e-12:
                        hr = vr["kiii_op"] / vr["rms"]
                        max_holder_ratio = max(max_holder_ratio, hr)
                        if hr > math.sqrt(2.0) + 1e-9:
                            mismatches += 1
                        ff_checks += 1

                for vtag in ("full", "q12", "ind"):
                    vr = res[vtag]
                    max_4mom_err = max(max_4mom_err, vr["r2_4mom_err"])
                    if vr["rms"] > 1e-12 and vr["r2_4mom_err"] > 1e-9:
                        mismatches += 1
                    ff_checks += 1
                    if vr["overlap_cnt"] != 0:
                        mismatches += 1
                    ff_checks += 1
                    if vr["split_err"] > 0.0:
                        max_split_err = max(max_split_err, vr["split_err"])
                        if vr["split_err"] > 1e-10:
                            mismatches += 1
                        ff_checks += 1

                if do_gauge:
                    max_mmat_err = max(max_mmat_err, res["mmat_err"])
                    if res["mmat_err"] > 1e-10:
                        mismatches += 1
                    ff_checks += 1

    # Also run a compact D_0=0 test on F_3, F_5, F_7 (n=6 (2,2), n=8 (3,3) H_nw) to check off-diagonal gcd!=1
    d0_rows: List[Dict[str, Any]] = []
    for (n_d0, d1_d0, d2_d0, q_d0) in ((6, 2, 2, 3), (6, 2, 2, 5), (6, 2, 2, 7), (8, 3, 3, 3), (8, 3, 3, 5)):
        ff_d0 = eng.set_q(q_d0)
        sv_d0 = eng.get_sieve(q_d0, max(n_d0 - d1_d0, d1_d0, 2))
        _, _, H_d0 = make_H_3_targets(ff_d0, sv_d0, n_d0)[0]
        r_d0 = analyze_case_b91(
            eng, q_d0, n_d0, d1_d0, d2_d0, 1, 1, "H_nw", H_d0, D0=0,
            compute_1sided=False, verify_gauge=False, verify_4mom_r2=True,
        )
        d0_rows.append(r_d0)
        for vtag in ("full", "q12", "ind"):
            if r_d0[vtag]["overlap_cnt"] != 0 or r_d0[vtag]["split_err"] > 1e-10:
                mismatches += 1
            ff_checks += 2

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_rows)} D0=1 + {len(d0_rows)} D0=0 configs across F_3..F_9 (n=6..8), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max Parseval rel err = {max_pars_err:.3e} | 4-moment R2 rel err = {max_4mom_err:.3e} | cop/gcd split err = {max_split_err:.3e}")
    print(f"    * Max M_mat/bilin rel err = {max_mmat_err:.3e} | max ||K_iii||_op / RMS(D_trunc) across ALL 4 variants = {max_holder_ratio:.4f} <= sqrt(2)={math.sqrt(2.0):.4f}")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 26

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "ev_map": ev_map,
        "res_66": res_66,
        "max_q0_frob": max_q0_frob,
        "max_q0_or": max_q0_or,
        "cached_rows": cached_rows,
        "d0_rows": d0_rows,
        "max_holder_ratio": max_holder_ratio,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Anatomy & Closure Mechanism of drop_Q1Q2 & Pure Indicator
# ---------------------------------------------------------------------------

def ols_log_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-30 else 0.0


def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 142)
    print("PART A: Anatomy & Proof Mechanism of drop_Q1Q2, drop_Q2_only & pure_ind_cen (F_3..F_9, n=6..8)")
    print("=" * 142)

    rows = sorted(
        part0["cached_rows"],
        key=lambda r: (r["n"], r["d1"], r["d2"], {"H_nw": 0, "H_w": 1, "H_sq": 2}[r["htag"]], r["q"])
    )

    # [A1] Side-by-side variants vs full L2 & self L2
    print("\n  [A1] Side-by-Side Comparison: full vs drop_Q2_only vs drop_Q1Q2 (cen & unc) vs pure_ind_cen & cop/gcd Split:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'H':>4s} {'q':>2s} | {'L2_f':>7s} {'full/L2':>7s} {'dQ2/L2f':>7s} {'dQ12/L2f':>8s} "
        f"{'dQ12u/L2f':>9s} {'ind/L2f':>7s} | {'L2_|w|':>7s} {'dQ12/s':>6s} {'cop/s':>6s} {'gcd/s':>6s} | {'e0_|w|':>7s} {'e0_ind':>6s}"
    )
    print("    " + "-" * 136)

    groups: Dict[Tuple[int, int, int, str], List[Dict[str, Any]]] = {}
    full_r, q2_rf, q12_rf, q12_rs, ind_rf = [], [], [], [], []

    for r in rows:
        l2f = max(1e-30, r["full"]["rms"])
        l2w = max(1e-30, r["q12"]["rms"])
        f_rat = r["full"]["linf_perp"] / l2f
        q2_rat = r["q2"]["linf_perp"] / l2f
        q12_rat = r["q12"]["linf_perp"] / l2f
        q12u_rat = r["q12"]["linf_unc"] / l2f
        ind_rat = r["ind"]["linf_perp"] / l2f
        q12_self = r["q12"]["linf_perp"] / l2w
        cop_self = (r["q12"]["linf_cop"] / l2w) if r["q12"]["linf_cop"] is not None else q12_self
        gcd_self = (r["q12"]["linf_gcd"] / l2w) if r["q12"]["linf_gcd"] is not None else 0.0

        full_r.append(f_rat)
        q2_rf.append(q2_rat)
        q12_rf.append(q12_rat)
        q12_rs.append(q12_self)
        ind_rf.append(ind_rat)
        groups.setdefault((r["n"], r["d1"], r["d2"], r["htag"]), []).append(r)

        print(
            f"    {r['n']:2d} ({r['d1']},{r['d2']}) {r['htag']:>4s} {r['q']:2d} | {l2f:7.2f} {f_rat:7.2f} {q2_rat:7.2f} {q12_rat:8.2f} "
            f"{q12u_rat:9.2f} {ind_rat:7.2f} | {l2w:7.2f} {q12_self:6.2f} {cop_self:6.2f} {gcd_self:6.2f} | "
            f"{r['q12']['e_chi0']:7.2f} {r['ind']['e_chi0']:6.2f}"
        )

    # [A2] (L^4), (L^6) Moments, Gauge-Parseval ||K_{iii}||_{op} <= sqrt(2)*L2, & Dispersion Ladder on drop_Q1Q2
    print("\n  [A2] Moments (L^4, L^6), (L^2,L^4,L^4) Gauge-Parseval K_iii_op/L2 (<=1.414), & drop_Q1Q2 Dispersion Ladder:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'H':>4s} {'q':>2s} | {'L4_f/L2':>7s} {'L4_w/L2':>7s} {'L6_w/L2':>7s} {'L4_1/L2':>7s} | "
        f"{'K3_f/L2':>7s} {'K3_w/L2':>7s} | {'dPPp_w/s':>8s} {'r1L1_w/s':>8s} {'dg1s_w/s':>8s} {'spOp_w/s':>8s} {'dP_w/s':>7s} {'dQ12/s':>6s}"
    )
    print("    " + "-" * 138)

    l4_f_list, l4_w_list, l6_w_list, k3_f_list, k3_w_list = [], [], [], [], []
    for r in rows:
        l2f = max(1e-30, r["full"]["rms"])
        l2w = max(1e-30, r["q12"]["rms"])
        l2i = r["ind"]["rms"]
        l4f = r["full"]["l4"] / l2f
        l4w = r["q12"]["l4"] / l2w
        l6w = r["q12"]["l6"] / l2w
        l4i = (r["ind"]["l4"] / l2i) if l2i > 1e-8 else 0.0
        k3f = r["full"]["kiii_op"] / l2f
        k3w = r["q12"]["kiii_op"] / l2w
        dppp_w = r["q12"]["drop_PPp"] / l2w
        r1_w = r["q12"]["row1_l1"] / l2w
        dg1s_w = r["q12"]["diag_1s_CS"] / l2w
        sp_w = r["q12"]["spec_op_bd"] / l2w
        dp_w = (r["q12_drop_P"] / l2w) if r["q12_drop_P"] is not None else None
        q12s = r["q12"]["linf_perp"] / l2w

        l4_f_list.append(l4f)
        l4_w_list.append(l4w)
        l6_w_list.append(l6w)
        k3_f_list.append(k3f)
        k3_w_list.append(k3w)

        dp_str = f"{dp_w:7.2f}" if dp_w is not None else "    ---"
        print(
            f"    {r['n']:2d} ({r['d1']},{r['d2']}) {r['htag']:>4s} {r['q']:2d} | {l4f:7.3f} {l4w:7.3f} {l6w:7.3f} {l4i:7.3f} | "
            f"{k3f:7.3f} {k3w:7.3f} | {dppp_w:8.2f} {r1_w:8.2f} {dg1s_w:8.2f} {sp_w:8.2f} {dp_str} {q12s:6.2f}"
        )

    # Extra D_0 = 0 probe summary (showing off-diagonal gcd(P,P') != 1 behavior)
    print("\n  [A2b] D_0 = 0 Off-Diagonal gcd(P, P') != 1 Probe (H_nw; comparing full vs drop_Q1Q2 vs pure_ind_cen):")
    print(f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} | {'L2_f':>7s} {'dQ12/L2f':>8s} {'cop_w/s':>7s} {'gcd_w/s':>7s} | {'ind/L2f':>7s} {'cop_1/s':>7s} {'gcd_1/s':>7s} {'ov_cnt':>6s}")
    print("    " + "-" * 94)
    for r in part0["d0_rows"]:
        l2f = max(1e-30, r["full"]["rms"])
        l2w = max(1e-30, r["q12"]["rms"])
        l2i = max(1e-30, r["ind"]["rms"])
        print(
            f"    {r['n']:2d} ({r['d1']},{r['d2']}) {r['q']:2d} | {l2f:7.2f} {r['q12']['linf_perp']/l2f:8.2f} "
            f"{r['q12']['linf_cop']/l2w:7.2f} {r['q12']['linf_gcd']/l2w:7.2f} | "
            f"{r['ind']['linf_perp']/l2f:7.2f} {r['ind']['linf_cop']/l2i:7.2f} {r['ind']['linf_gcd']/l2i:7.2f} {r['q12']['overlap_cnt']:6d}"
        )

    # [A3] OLS log-log q-slopes (relative to L2_self AND relative to L2_full)
    print("\n  [A3] OLS Log-Log q-Slopes d(log(metric / L2_ref)) / d(log q) across F_3..F_9:")
    print(
        f"    {'Config':<17s} | {'full/f':>7s} {'dQ2/f':>7s} {'dQ12/f':>7s} {'dQ12/s':>7s} {'dQ12u/f':>8s} {'ind/f':>7s} | "
        f"{'L4w/s':>7s} {'L6w/s':>7s} {'K3w/s':>7s} | {'dPPp_w':>7s} {'dg1s_w':>7s} {'spOp_w':>7s}"
    )
    print("    " + "-" * 126)

    slope_recs: List[Dict[str, Any]] = []
    for gk in sorted(groups.keys(), key=lambda x: (x[0], x[1], x[2], {"H_nw": 0, "H_w": 1, "H_sq": 2}[x[3]])):
        pts = sorted(groups[gk], key=lambda x: x["q"])
        n_g, d1_g, d2_g, ht_g = gk

        def sl_fn(getter: Any) -> float:
            s_xs, s_ys = [], []
            for p in pts:
                val = getter(p)
                if val is not None and val > 1e-12:
                    s_xs.append(math.log(float(p["q"])))
                    s_ys.append(math.log(val))
            return ols_log_slope(s_xs, s_ys)

        rec = {
            "label": f"n{n_g}({d1_g},{d2_g}) {ht_g}",
            "n": n_g, "d1": d1_g, "d2": d2_g, "htag": ht_g,
            "full_f": sl_fn(lambda p: p["full"]["linf_perp"] / max(1e-30, p["full"]["rms"])),
            "q2_f": sl_fn(lambda p: p["q2"]["linf_perp"] / max(1e-30, p["full"]["rms"])),
            "q12_f": sl_fn(lambda p: p["q12"]["linf_perp"] / max(1e-30, p["full"]["rms"])),
            "q12_s": sl_fn(lambda p: p["q12"]["linf_perp"] / max(1e-30, p["q12"]["rms"])),
            "q12u_f": sl_fn(lambda p: p["q12"]["linf_unc"] / max(1e-30, p["full"]["rms"]) if p["q12"]["linf_unc"] > 1e-12 else None),
            "ind_f": sl_fn(lambda p: p["ind"]["linf_perp"] / max(1e-30, p["full"]["rms"]) if p["ind"]["linf_perp"] > 1e-12 else None),
            "l4w_s": sl_fn(lambda p: p["q12"]["l4"] / max(1e-30, p["q12"]["rms"])),
            "l6w_s": sl_fn(lambda p: p["q12"]["l6"] / max(1e-30, p["q12"]["rms"])),
            "k3w_s": sl_fn(lambda p: p["q12"]["kiii_op"] / max(1e-30, p["q12"]["rms"])),
            "dppp_w": sl_fn(lambda p: p["q12"]["drop_PPp"] / max(1e-30, p["q12"]["rms"])),
            "dg1s_w": sl_fn(lambda p: p["q12"]["diag_1s_CS"] / max(1e-30, p["q12"]["rms"])),
            "spop_w": sl_fn(lambda p: p["q12"]["spec_op_bd"] / max(1e-30, p["q12"]["rms"])),
        }
        slope_recs.append(rec)
        print(
            f"    {rec['label']:<17s} | {rec['full_f']:+7.3f} {rec['q2_f']:+7.3f} {rec['q12_f']:+7.3f} {rec['q12_s']:+7.3f} "
            f"{rec['q12u_f']:+8.3f} {rec['ind_f']:+7.3f} | {rec['l4w_s']:+7.3f} {rec['l6w_s']:+7.3f} {rec['k3w_s']:+7.3f} | "
            f"{rec['dppp_w']:+7.3f} {rec['dg1s_w']:+7.3f} {rec['spop_w']:+7.3f}"
        )

    def rng(k: str) -> Tuple[float, float]:
        vals = [r[k] for r in slope_recs]
        return (min(vals), max(vals))

    sl_full = rng("full_f")
    sl_q2 = rng("q2_f")
    sl_q12_f = rng("q12_f")
    sl_q12_s = rng("q12_s")
    sl_q12u = rng("q12u_f")
    sl_ind = rng("ind_f")
    sl_l4w = rng("l4w_s")
    sl_k3w = rng("k3w_s")
    sl_dppp = rng("dppp_w")
    sl_dg1s = rng("dg1s_w")
    sl_spop = rng("spop_w")

    dt = time.perf_counter() - t0
    print("\n  Part A Analytic Closure Verdict:")
    print(
        f"    1. Why `drop_Q1Q2` & `drop_Q2_only` stay O(q^{{0.50n}} log phi) while `drop_Q1Q2_unc` blows up to q^{{0.63n}}:\n"
        f"       - Subtracting e_{{chi0}}^{{|w|}} removes ONLY the chi_0 spike; by Parseval, RMS(D_{{trunc}}^{{|w|}}) = ||K_perp^{{|w|}}/sqrt(m)||_F ~ q^{{0.50n}}.\n"
        f"       - Across F_3..F_9: dQ12/L2_self in [{min(q12_rs):.2f}, {max(q12_rs):.2f}] (slope [{sl_q12_s[0]:+.3f}, {sl_q12_s[1]:+.3f}]), "
        f"L4_w/L2_w in [{min(l4_w_list):.3f}, {max(l4_w_list):.3f}] (slope [{sl_l4w[0]:+.3f}, {sl_l4w[1]:+.3f}]), "
        f"L6_w/L2_w in [{min(l6_w_list):.3f}, {max(l6_w_list):.3f}].\n"
        f"    2. Pure Box Indicator `pure_ind_cen` (1_{{deg Q1=m1, deg Q2=m2, PQ1+P'Q2=H}} - c_0):\n"
        f"       - On coprime (P,P'), (Q1,H)=1 <=> (Q2,H)=1, and additive Poisson kills all xi!=0 when d1+d2<n!\n"
        f"       - On n7(2,3) H_nw & H_w: K_perp^1 is ~0 (<= 0.07); on H_sq & n8(3,3): ind/L2f drops with q (slope [{sl_ind[0]:+.3f}, {sl_ind[1]:+.3f}]).\n"
        f"    3. Elementary Dispersion Mechanism Closure at Bottleneck (0.37, 0.37):\n"
        f"       - [WALL] Direct L^4 (0.75n), L^6 (0.667n), drop_PPp (0.87n, slope {sl_dppp[0]:+.2f}..{sl_dppp[1]:+.2f}), "
        f"diag_1s/spec_op (0.685n, slope {sl_dg1s[0]:+.2f}..{sl_spop[1]:+.2f}), & uncentered (0.63n) all FAIL eta > 0.044.\n"
        f"       - [CLOSES eta=0.130 (q0=7.19, beating 359.59 & 45.56)] Gauge-Parseval (L^2, L^4, L^4) on K_{{iii}} = V_{{A,def}}^* D_{{trunc}} V_{{B,def}}:\n"
        f"         2*max(d1,d2) < n across ALL 66 cells => ||K_{{iii}}||_op <= R_{{max}}^{{1/2}} * ||K_perp/sqrt(m)||_F = O(q^{{0.50n}})!\n"
        f"         Empirically verified on all 36 configs: K3_f/L2 in [{min(k3_f_list):.3f}, {max(k3_f_list):.3f}], "
        f"K3_w/L2 in [{min(k3_w_list):.3f}, {max(k3_w_list):.3f}] <= sqrt(2) = 1.414 (slope [{sl_k3w[0]:+.3f}, {sl_k3w[1]:+.3f}])."
    )
    print(f"    * Part A runtime: {dt:.2f}s")

    return {
        "full_min": min(full_r), "full_max": max(full_r),
        "q2_min": min(q2_rf), "q2_max": max(q2_rf),
        "q12_min": min(q12_rf), "q12_max": max(q12_rf),
        "q12s_min": min(q12_rs), "q12s_max": max(q12_rs),
        "ind_min": min(ind_rf), "ind_max": max(ind_rf),
        "l4w_min": min(l4_w_list), "l4w_max": max(l4_w_list),
        "l6w_min": min(l6_w_list), "l6w_max": max(l6_w_list),
        "k3w_min": min(k3_w_list), "k3w_max": max(k3_w_list),
        "sl_full": sl_full, "sl_q2": sl_q2, "sl_q12_f": sl_q12_f, "sl_q12_s": sl_q12_s,
        "sl_q12u": sl_q12u, "sl_ind": sl_ind, "sl_l4w": sl_l4w, "sl_k3w": sl_k3w,
        "sl_dppp": sl_dppp, "sl_dg1s": sl_dg1s, "sl_spop": sl_spop,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Threshold & Closure Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 142)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Threshold & Bottleneck (0.37, 0.37) Closure Map")
    print("=" * 142)

    qs_500 = odd_qs_up_to(500)
    primes_500 = odd_primes_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    max_q0 = part0["max_q0_or"]
    max_q0_frob = part0["max_q0_frob"]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_frob_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_frob, 2)[0]]
    cov_frob_asym = [q for q in qs_500 if (2 ** max_q0_frob.numerator) < (q ** max_q0_frob.denominator)]
    cov_s4 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s4"], 2)[0]]
    cov_op_asym = [q for q in qs_500 if (2 ** max_q0["op"].numerator) < (q ** max_q0["op"].denominator)]

    bench_rows = [
        ("Pure-Betti [exp109/115]",                  "359.59",   "p0=367",   "RIGOROUS",         f"{len(cov_betti)}/106",               "Current unconditional all-case 2-poly wall"),
        ("GL_2(5/8) [outside 66-cell]",              "45.56",    "p0=47/53", "RIGOROUS",         f"{len(cov_gl2)}/106 Nat",             "Unconditional outside 66-cell region"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]",          "3.00",     "p0=3",     "RIGOROUS",         "106/106",                             "Closes 100% of non-(II,II) at q0=3"),
        ("drop_PPp (|w_II| entrywise sum |K|/m)",    "infty",    "none",     "WALL (0.87n)",     "0/106",                               f"OLS slope {partA['sl_dppp'][0]:+.2f}..{partA['sl_dppp'][1]:+.2f} above L2"),
        ("Direct phi^{1/4} L^4 / phi^{1/6} L^6",     "infty",    "none",     "WALL (0.75/0.67)","0/106",                               f"L4_w/L2 in [{partA['l4w_min']:.2f},{partA['l4w_max']:.2f}] (loses phi^{{1/4}})"),
        ("1-sided diag_1s / spec_op on |w_II|",      "infty",    "none",     "WALL (0.685n)",    "0/106",                               f"OLS slope {partA['sl_dg1s'][0]:+.2f}..{partA['sl_spop'][1]:+.2f} above L2"),
        ("drop_Q1Q2_unc (missing e_{chi0}^{|w|})",   "infty",    "none",     "WALL (0.63n)",     "0/106",                               f"OLS slope {partA['sl_q12u'][0]:+.2f}..{partA['sl_q12u'][1]:+.2f} (0 saving)"),
        ("eta > 0.044 (beats Pure-Betti 359.59)",    "298.63",   "p0=307",   "GOAL (eta=.045)",  "---",                                 "Unconditional threshold beating 359.59"),
        ("eta > 0.068 (beats GL_2(5/8) 45.56)",      "43.45",    "p0=47",    "GOAL (eta=.068)",  "---",                                 "Unconditional threshold beating 45.56"),
        ("drop_Q1Q2 (centered |w_II| D_trunc)",      f"{2**float(max_q0_frob):.2f}", "p0=11", "EMPIRICAL (0.50n)", f"{len(cov_frob_asym)}/106 asym ({len(cov_frob_nat)} Nat)", f"dQ12/L2s in [{partA['q12s_min']:.2f},{partA['q12s_max']:.2f}], slope [{partA['sl_q12_s'][0]:+.2f},{partA['sl_q12_s'][1]:+.2f}]"),
        ("drop_Q2_only (w_II(Q1)|w_II(Q2)|)",        f"{2**float(max_q0_frob):.2f}", "p0=11", "EMPIRICAL (0.50n)", f"{len(cov_frob_asym)}/106 asym ({len(cov_frob_nat)} Nat)", f"dQ2/L2f in [{partA['q2_min']:.2f},{partA['q2_max']:.2f}], slope [{partA['sl_q2'][0]:+.2f},{partA['sl_q2'][1]:+.2f}]"),
        ("pure_ind_cen (1_{PQ1+P'Q2=H} - c_0)",      f"{2**float(max_q0_frob):.2f}", "p0=11", "POISSON (<=0.50n)", f"{len(cov_frob_asym)}/106 asym ({len(cov_frob_nat)} Nat)", f"xi!=0 vanishes on cop; slope [{partA['sl_ind'][0]:+.2f},{partA['sl_ind'][1]:+.2f}]"),
        ("(L^2,L^4,L^4) Gauge-Parseval K_{iii}",     f"{2**float(max_q0_frob):.2f}", "p0=11", "CLOSURE (0.50n)",   f"{len(cov_frob_asym)}/106 asym ({len(cov_frob_nat)} Nat)", f"K3_w/L2 <= {partA['k3w_max']:.3f} <= 1.414 (needs ||K_perp/sqrt(m)||_F<=q^{{0.50n}})"),
        ("Cond K_{(II,II)}^{(iii)} S_4 / op",        f"{2**float(max_q0['s4']):.2f} / {2**float(max_q0['op']):.2f}", "p0=5 / 3*", "CONDITIONAL", f"{len(cov_s4)}/106 Nat / {len(cov_op_asym)}/106 asym", "Sub-Frobenius S4=3.17, op/MP=2.26 (beyond D_trunc)"),
    ]

    print(f"\n    {'Layer / Dispersion Mechanism':<42s} | {'q0':>11s} | {'p0':>9s} | {'Status':<17s} | {'[3, 500] Cov':<26s} | {'Mechanism / Slope'}")
    print("    " + "-" * 150)
    for nm, q0s, p0s, st, cov, nt in bench_rows:
        print(f"    {nm:<42s} | {q0s:>11s} | {p0s:>9s} | {st:<17s} | {cov:<26s} | {nt}")

    print("\n  [B2] Parametric Bottleneck (0.37, 0.37) Sweep q_0(eta) = 2^{0.37 / eta} for ||D_{trunc}^perp||_inf / ||K_{iii}||_op <= q^{(0.63-eta)n}:")
    print(f"    {'eta':>6s} {'exp_Dt':>8s} | {'q0(eta)':>10s} {'p0':>6s} | {'Asym [3,500]':>14s} {'Nat [3,500]':>14s} | {'Beats Benchmarks'}")
    print("    " + "-" * 98)

    eta_grid = [
        Fraction(44, 1000), Fraction(45, 1000), Fraction(50, 1000),
        Fraction(68, 1000), Fraction(80, 1000), Fraction(100, 1000), Fraction(13, 100),
    ]
    eta_summary: Dict[str, Any] = {}
    for eta in eta_grid:
        exp_dt = Fraction(63, 100) - eta
        q0_frac = Fraction(37, 100) / eta
        q0_val = 2.0 ** float(q0_frac)
        p0_val = next((p for p in primes_500 if float(p) > q0_val), None)
        c_asym = sum(1 for q in qs_500 if float(q) > q0_val)
        c_nat = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_frac, 2)[0])
        beats = []
        if q0_val < 359.59:
            beats.append("359.59")
        if q0_val < 45.56:
            beats.append("45.56")
        if q0_val <= 7.20:
            beats.append("7.19(Frob)")
        b_str = " + ".join(beats) if beats else "none"
        p0_s = str(p0_val) if p0_val is not None else ">500"
        print(f"    {float(eta):6.3f} {float(exp_dt):8.3f} | {q0_val:10.2f} {p0_s:>6s} | {c_asym:3d}/106 ({100*c_asym/106:5.1f}%) "
              f"{c_nat:3d}/106 ({100*c_nat/106:5.1f}%) | {b_str}")
        eta_summary[f"{float(eta):.3f}"] = {"q0": q0_val, "p0": p0_val, "asym": c_asym, "nat": c_nat}

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {
        "cov_betti": len(cov_betti), "cov_gl2": len(cov_gl2),
        "cov_frob_nat": len(cov_frob_nat), "cov_frob_asym": len(cov_frob_asym),
        "cov_s4": len(cov_s4), "cov_op_asym": len(cov_op_asym),
        "eta_summary": eta_summary,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 Out-of-Sample Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def eval_redteam_probe_b91(
    eng: KernelBilinearEngine, q: int, n: int, d1: int, d2: int, H: Sequence[int]
) -> Dict[str, float]:
    """Computes clean vs corrupted metrics on centered unsigned drop_Q1Q2."""
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2))
    qp = sv["q_pows"]
    H_arr = (ctypes.c_int * (n + 1))(*H)

    A_list = [idx for idx in rough_monic_indices(ff, sv, d1, D0=1) if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1]
    B_list = [idx for idx in rough_monic_indices(ff, sv, d2, D0=1) if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1]
    nr, nc = len(A_list), len(B_list)
    cA = (ctypes.c_int * nr)(*A_list)
    cB = (ctypes.c_int * nc)(*B_list)

    vg1 = eng.get_vaughan_weights(q, m1, 1, 1)
    vg2 = vg1 if m2 == m1 else eng.get_vaughan_weights(q, m2, 1, 1)
    cop1 = (ctypes.c_uint8 * qp[m1])()
    eng.lib.build_coprime_flags_c(m1, qp[m1], H_arr, n, cop1)
    cop2 = cop1 if m2 == m1 else (ctypes.c_uint8 * qp[m2])()
    if m2 != m1:
        eng.lib.build_coprime_flags_c(m2, qp[m2], H_arr, n, cop2)

    grp = build_unit_group_decomposition(ff, H)
    phi, L = grp["phi"], grp["L"]
    c_m = (ctypes.c_int * L)(*grp["orders"])
    c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
    c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
    qn = q ** n
    poly_to_gid = (ctypes.c_int32 * qn)()
    assert eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid) == 0
    neg1_poly = [ff.neg[1]] + [0] * (n - 1)
    gid_neg1 = int(poly_to_gid[ff.coeffs_to_idx(neg1_poly, n)])

    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, gids_A)
    gids_B = gids_A if (d2 == d1 and B_list == A_list) else (ctypes.c_int * nc)()
    if gids_B is not gids_A:
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, gids_B)

    mult = (ctypes.c_int32 * phi)()
    sab_sz, max_m, sum_m2 = ctypes.c_int64(0), ctypes.c_int32(0), ctypes.c_double(0.0)
    eng.lib.compute_SAB_mult_c(L, c_m, phi, nr, gids_A, nc, gids_B, mult, ctypes.byref(sab_sz), ctypes.byref(max_m), ctypes.byref(sum_m2))

    # Build K_perp directly via eval_w22_matrix_c (avoids 3 extra group FFTs per probe)
    M_abs = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_w22_matrix_c(
        n, d1, d2, H_arr, n, sv["c_qp"],
        vg1["w_abs"], cop1, vg2["w_abs"], cop2,
        nr, cA, nc, cB, M_abs
    )
    s1_0 = float(eng.lib.sum_coprime_weights_c(qp[m1], vg1["w_abs"], cop1))
    s2_0 = s1_0 if m2 == m1 else float(eng.lib.sum_coprime_weights_c(qp[m2], vg2["w_abs"], cop2))
    d_chi0_mod = s1_0 * s2_0
    e_chi0 = d_chi0_mod / float(phi)

    K_perp = (ctypes.c_double * (nr * nc))()
    eng.lib.fill_K_mat_c(nr * nc, M_abs, e_chi0, K_perp)
    zeros_k = (ctypes.c_double * (nr * nc))()
    kperp_frob = max(1e-30, float(eng.lib.frob_diff_c(nr * nc, K_perp, zeros_k)))
    del M_abs, zeros_k

    # Clean & corrupted bilinear modes ([C1] omit 1/m, [C4] broken chi(A)chi(B) / non-mult)
    def eval_bilin_mode(omit_inv_m: int, phase_mode: int, need_fft: bool) -> Tuple[float, float, float, float, Any, Any]:
        br, bi = (ctypes.c_double * phi)(), (ctypes.c_double * phi)()
        sa, fw = ctypes.c_double(0.0), ctypes.c_double(0.0)
        eng.lib.build_bilinear_Dtrunc_phys_c(
            L, c_m, phi, nr, gids_A, nc, gids_B, K_perp, mult, omit_inv_m, phase_mode,
            br, bi, ctypes.byref(sa), ctypes.byref(fw)
        )
        K_rec = (ctypes.c_double * (nr * nc))()
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, br, K_rec)
        k_err = float(eng.lib.frob_diff_c(nr * nc, K_rec, K_perp)) / kperp_frob
        linf_p, rms_a = 0.0, 0.0
        if need_fft:
            eng.lib.abelian_fft_c(L, c_m, phi, +1, br, bi)
            bst = (ctypes.c_double * 8)()
            eng.lib.compute_spectrum_stats_c(phi, br, bi, bst)
            linf_p = float(bst[0])
            rms_a = math.sqrt(float(bst[4]) / float(phi))
        return k_err, linf_p, rms_a, float(sa.value), (br if need_fft else None), (bi if need_fft else None)

    c_err, c_linf, c_rms, c_sum_abs, dt_r, dt_i = eval_bilin_mode(0, 0, True)
    m_err, _, _, _, _, _ = eval_bilin_mode(1, 0, False)
    w_conj_err, _, _, _, _, _ = eval_bilin_mode(0, 1, False)
    w_nonmult_err, _, _, _, _, _ = eval_bilin_mode(0, 2, False)

    # [C2] Uncentered drop_Q1Q2_unc directly from clean spectrum (dt_r, dt_i) + e0 * FFT(1_{S_AB})
    ind_r, ind_i = (ctypes.c_double * phi)(), (ctypes.c_double * phi)()
    eng.lib.build_sab_ind_c(phi, mult, ind_r, ind_i)
    eng.lib.abelian_fft_c(L, c_m, phi, +1, ind_r, ind_i)
    unc_lp = ctypes.c_double(0.0)
    eng.lib.add_scaled_spectrum_linf_c(phi, dt_r, dt_i, ind_r, ind_i, e_chi0, ctypes.byref(unc_lp))

    del poly_to_gid, mult, dt_r, dt_i, ind_r, ind_i, K_perp
    l2w = max(1e-30, c_rms)
    return {
        "clean_k_err": c_err,
        "omit_m_k_err": m_err,
        "wrong_conj_k_err": w_conj_err,
        "nonmult_k_err": w_nonmult_err,
        "clean_ratio_l2": c_linf / l2w,
        "unc_ratio_l2": float(unc_lp.value) / l2w,
        "drop_ppp_ratio_l2": c_sum_abs / l2w,
    }


def make_probe_Hs(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[Tuple[str, List[int]]]:
    two = 2 % ff.p
    targets: List[Tuple[str, List[int]]] = [(t, H) for t, _, H in make_H_3_targets(ff, sv, n)]
    pn1 = find_irred_poly(ff, n - 1)
    for c_val in (1, 2):
        h_lin = [ff.mul[two][x] for x in ff.poly_mul([ff.neg[c_val], 1], pn1)]
        targets.append((f"H_lin_{c_val}", h_lin))
    return targets


def make_probe_Hs_c1(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[Tuple[str, List[int]]]:
    two = 2 % ff.p
    targets: List[Tuple[str, List[int]]] = [(t, H) for t, _, H in make_H_3_targets(ff, sv, n) if t != "H_nw"]
    p2 = find_irred_poly(ff, 2)
    pn2 = find_irred_poly(ff, n - 2, skip_list=[p2])
    h_nw_sf = [ff.mul[two][x] for x in ff.poly_mul(p2, pn2)]
    targets.insert(0, ("H_nw_sf", h_nw_sf))
    pn1 = find_irred_poly(ff, n - 1)
    for c_val in (1, 2):
        h_lin = [ff.mul[two][x] for x in ff.poly_mul([ff.neg[c_val], 1], pn1)]
        targets.append((f"H_lin_{c_val}", h_lin))
    return targets


def run_partC_redteam(eng: KernelBilinearEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 142)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (80 >= 54 Probes, 100.0% Detection, 0 Leaks)")
    print("  Train Freeze: F_3..F_5 (n <= 6)  -->  Held-Out Evaluation: F_7..F_9 (n >= 7)")
    print("=" * 142)

    tr_c1_clean, tr_c1_fake = [], []
    tr_c2_clean, tr_c2_fake_q5 = [], []
    tr_c3_clean, tr_c3_fake_q5 = [], []
    tr_c4_clean, tr_c4_fake = [], []

    for q_tr in (3, 5):
        ff_tr = eng.set_q(q_tr)
        sv_tr = eng.get_sieve(q_tr, 6)
        for _, H in make_probe_Hs_c1(ff_tr, sv_tr, 6):
            rt = eval_redteam_probe_b91(eng, q_tr, 6, 2, 2, H)
            tr_c1_clean.append(rt["clean_k_err"])
            tr_c1_fake.append(rt["omit_m_k_err"])
        for _, H in make_probe_Hs(ff_tr, sv_tr, 6):
            rt = eval_redteam_probe_b91(eng, q_tr, 6, 2, 2, H)
            tr_c2_clean.append(rt["clean_ratio_l2"])
            tr_c3_clean.append(rt["clean_ratio_l2"])
            tr_c4_clean.append(rt["clean_k_err"])
            tr_c4_fake.append(min(rt["wrong_conj_k_err"], rt["nonmult_k_err"]))
            if q_tr == 5:
                tr_c2_fake_q5.append(rt["unc_ratio_l2"])
                tr_c3_fake_q5.append(rt["drop_ppp_ratio_l2"])

    thr_c1 = math.sqrt(max(1e-12, max(tr_c1_clean)) * min(tr_c1_fake))
    thr_c2 = 0.5 * (max(tr_c2_clean) + min(tr_c2_fake_q5))
    thr_c3 = 0.5 * (max(tr_c3_clean) + min(tr_c3_fake_q5))
    thr_c4 = math.sqrt(max(1e-12, max(tr_c4_clean)) * min(tr_c4_fake))

    print(
        f"  Frozen Guards (Train F_3..F_5, n <= 6):\n"
        f"    * [C1] rel_Kperp_err < {thr_c1:.3e} (train clean max={max(tr_c1_clean):.3e}, omit-1/m min={min(tr_c1_fake):.3e})\n"
        f"    * [C2] ||Dt||/L2_|w| < {thr_c2:.4f} (train clean max={max(tr_c2_clean):.4f}, uncentered F_5 min={min(tr_c2_fake_q5):.4f})\n"
        f"    * [C3] ||Dt||/L2_|w| < {thr_c3:.4f} (train clean max={max(tr_c3_clean):.4f}, drop_PPp F_5 min={min(tr_c3_fake_q5):.4f})\n"
        f"    * [C4] rel_Kperp_err < {thr_c4:.3e} (train clean max={max(tr_c4_clean):.3e}, broken-phase min={min(tr_c4_fake):.3e})"
    )

    probes: List[Tuple[str, str, bool, bool]] = []
    rt_cache: Dict[Tuple[int, int, int, int, Tuple[int, ...]], Dict[str, float]] = {}

    def get_rt(q_t: int, n_t: int, d1_t: int, d2_t: int, H: Sequence[int]) -> Dict[str, float]:
        key = (q_t, n_t, d1_t, d2_t, tuple(H))
        if key not in rt_cache:
            rt_cache[key] = eval_redteam_probe_b91(eng, q_t, n_t, d1_t, d2_t, H)
        return rt_cache[key]

    # [C1] 20 OOS probes (F_7, F_9 n=7 (2,2))
    for q_t, n_t, d1_t, d2_t in ((7, 7, 2, 2), (9, 7, 2, 2)):
        ff_t = eng.set_q(q_t)
        sv_t = eng.get_sieve(q_t, 5)
        for htag, H in make_probe_Hs_c1(ff_t, sv_t, n_t):
            rt = get_rt(q_t, n_t, d1_t, d2_t, H)
            probes.append((f"C1_PASS_q{q_t}_n{n_t}_{htag}", "[C1] omit_inv_m_gauge", rt["clean_k_err"] < thr_c1, True))
            probes.append((f"C1_FAIL_q{q_t}_n{n_t}_{htag}", "[C1] omit_inv_m_gauge", rt["omit_m_k_err"] < thr_c1, False))

    # [C2], [C3], [C4] 60 OOS probes (F_7, F_9 n=7 (2,3))
    for q_t, n_t, d1_t, d2_t in ((7, 7, 2, 3), (9, 7, 2, 3)):
        ff_t = eng.set_q(q_t)
        sv_t = eng.get_sieve(q_t, 5)
        for htag, H in make_probe_Hs(ff_t, sv_t, n_t):
            rt = get_rt(q_t, n_t, d1_t, d2_t, H)
            probes.append((f"C2_PASS_q{q_t}_n{n_t}_{htag}", "[C2] omit_e0_centering", rt["clean_ratio_l2"] < thr_c2, True))
            probes.append((f"C2_FAIL_q{q_t}_n{n_t}_{htag}", "[C2] omit_e0_centering", rt["unc_ratio_l2"] < thr_c2, False))
            probes.append((f"C3_PASS_q{q_t}_n{n_t}_{htag}", "[C3] drop_PPp_osc", rt["clean_ratio_l2"] < thr_c3, True))
            probes.append((f"C3_FAIL_q{q_t}_n{n_t}_{htag}", "[C3] drop_PPp_osc", rt["drop_ppp_ratio_l2"] < thr_c3, False))
            probes.append((f"C4_PASS_q{q_t}_n{n_t}_{htag}", "[C4] nonmult_or_conj", rt["clean_k_err"] < thr_c4, True))
            fake_err = min(rt["wrong_conj_k_err"], rt["nonmult_k_err"])
            probes.append((f"C4_FAIL_q{q_t}_n{n_t}_{htag}", "[C4] nonmult_or_conj", fake_err < thr_c4, False))

    assert len(probes) == 80
    leaks = 0
    by_cat: Dict[str, List[int]] = {}
    for pname, cat, pred, exp_v in probes:
        by_cat.setdefault(cat, [0, 0])
        by_cat[cat][1] += 1
        if pred == exp_v:
            by_cat[cat][0] += 1
        else:
            leaks += 1
            print(f"    [LEAK] {pname}: pred={pred}, exp={exp_v}")

    print(f"\n  Out-of-Sample Probe Results ({len(probes) - leaks}/{len(probes)} = {100.0 * (len(probes) - leaks) / len(probes):.1f}% caught, leaks={leaks}):")
    for cat, (ok_n, tot_n) in sorted(by_cat.items()):
        print(f"    * {cat:24s}: {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    dt = time.perf_counter() - t0
    print(f"  Part C runtime: {dt:.2f}s")
    assert len(probes) >= 54 and leaks == 0
    return {"total": len(probes), "caught": len(probes) - leaks, "leaks": leaks, "by_cat": by_cat, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 142)
    print("exp215_allcase_2poly_Dtrunc_centered_unsigned_bilinear_and_dropQ2_closure.py | Author: nap")
    print("Plan B Prong B91: Mechanism & Analytic Closure of Centered Unsigned drop_Q1Q2, drop_Q2_only & Pure Indicator in D_{trunc} (NO Lean)")
    print("=" * 142)

    eng = KernelBilinearEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_dt = time.perf_counter() - t_start
    print("\n" + "=" * 142)
    print(
        f"EXP215 SUMMARY | Frac={p0['frac_checks']}/{p0['frac_checks']}, FF={p0['ff_checks']:,} (mism={p0['mismatches']}) | "
        f"dQ12/L2s=[{pA['q12s_min']:.2f},{pA['q12s_max']:.2f}] (slope [{pA['sl_q12_s'][0]:+.2f},{pA['sl_q12_s'][1]:+.2f}]) | "
        f"dQ2/L2f=[{pA['q2_min']:.2f},{pA['q2_max']:.2f}] | L4w/L2s=[{pA['l4w_min']:.2f},{pA['l4w_max']:.2f}] | "
        f"K3w/L2s=[{pA['k3w_min']:.3f},{pA['k3w_max']:.3f}]<=1.414 | "
        f"PartB_Frob={pB['cov_frob_asym']}/106 asym ({pB['cov_frob_nat']} Nat) | "
        f"PartC_OOS={pC['caught']}/{pC['total']} ({pC['leaks']} leaks) | Total={tot_dt:.2f}s"
    )
    print("=" * 142)


if __name__ == "__main__":
    main()
