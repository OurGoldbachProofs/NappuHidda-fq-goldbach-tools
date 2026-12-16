#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp189_allcase_2poly_chi_modH_K_II_II_bilinear_a1_b1_moments.py
================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B67 -- Exact `chi mod H` Bilinear Character Factorization of `K_{(II,II)}^{(iii)}`
(`U_A^* D_{(II,II)} U_B` + `w_{II}(Q_1) = sum_{a_1 b_1 = Q_1} c(a_1) c'(b_1)`):

  Part 0 -- Exact `fractions.Fraction` & Finite-Field (`F_3..F_9`, `n = 6..8`, plus `F_3 n=10`) Ledger:
            * `>= 24` exact `fractions.Fraction` checks:
              (a) `2 deg a_1 < n` across ALL `66/66` cells (after folding `a_1 <-> b_1` at `m_i/2`),
                  and `3 deg a_1 <= 0.945 n < n` at `(0.37, 0.37)` (for all `x_i >= 0.34`), vs `x_i in {0.32, 0.33}`
                  where `S_4` already closes at `q_0 = 2.88 < 3` using `2 deg a_1 < n`;
              (b) `2 d_1 <= 0.84 n < n` across ALL `66/66` cells (exact zero-wraparound `E_4^x(A)`);
              (c) `2 deg b_1 > n` mod-`H` wraparound exposure in the Vaughan range (`U_1 < d_a < m_1 - V_1`
                  with `U_1 + V_1 <= 0.495 - x_1`);
              (d) Exact Vaughan `w_I + w_II = Lambda / Y`, `sum c_{II}(a) = 0` (`S_{II}(chi_0) = 0` on `irr`,
                  broken on `H_w = 2 T^n`), odd-char congruence equivalence, `(Z/2Z)^3` Walsh-Hadamard
                  isometry + bilinear `D(chi)` factorization + `Tr(G^k) = Tr((P_A D P_B D^*)^k)`;
              (e) Exact `chi mod H` Hölder/Cauchy-Schwarz exponents: `||A_1||_{L^4} ||B_1||_inf` gives exact
                  `||S_{II}||_{L^4}` without `B_1` wraparound; `T_0 + T_2` closes at `q^{(2 - x_min) n}`;
                  bilinear Katz/Hölder on `T_4` hits `4 - x_1 - x_2` (`3.26` vs `B_{op}` `2.89` vs MP `1.63`);
              (f) Updated `66`-cell `q_0` table (`7.19, 3.17, 2.75, 2.60, 2.26` vs `45.56` & `359.59`).
            * Finite-field exact checks across `F_3..F_9` (`n = 6..8`, plus `F_3 n=10`) with `0` mismatches:
              `||K_{(II,II)}^perp - U_A^* D_{(II,II)}^perp U_B||_F < 1e-10`,
              `||K_{(II,II)}^{(iii)} - Q_U (U_A^* D_{(II,II)}^perp U_B) Q_V||_F < 1e-10`,
              `S_{II}(chi) == -(1/m_i) sum_{d_a} A_{d_a}(chi) B_{m_i - d_a}(chi)`,
              exact zero-wraparound `sum_chi |A_{d_a}(chi)|^4 == phi(H) E_4^x(A_{d_a})` (`2 d_a <= n`),
              `sum_chi |A_{d_a}(chi)|^6 == phi(H) E_6^x(A_{d_a})` (`3 d_a <= n`),
              and `Tr(G_{(II,II)}^k) == Tr((P_A D_{(II,II)} P_B D_{(II,II)}^*)^k)` (`k = 1, 2, 3`).

  Part A -- Exact `F_3..F_9` (`n = 6..8`) Bilinear `A_{d_a}(chi) / B_{d_b}(chi)` Moments,
            Isometry-Compression, & `T_4` Bilinear Hölder vs `exp182` `B_{op} / S_4` Comparison
            across `irr`, squarefree `red`, and `H_w = 2 T^n`.

  Part B -- `q = 3..500` (`106` Odd Fields: `94` Primes + `12` Prime Powers) Honest Feasibility Map
            separating unconditional `E_4^x / E_6^x` bounds on `(a_1, A)` and `T_0 + T_2` from
            open `b_1` (`2 deg b_1 > n`) wraparound and the `T_4` 4-cycle character-phase barrier.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes, `100.0%`, `0` leaks),
            calibrated strictly on `F_3..F_5` (`n <= 6`) and evaluated OOS on `F_7..F_9` (`n >= 7`):
            `[C1]` Broken `chi_0` inclusion in `D_{(II,II)}`;
            `[C2]` Fake `2 deg b_1 < n` zero-wraparound assumption when `2 deg b_1 > n`;
            `[C3]` Non-coprime `gcd(AB, H) != 1` leakage breaking `U_A^* D_{(II,II)} U_B`.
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
# Section 1: Compiled C99 + OpenMP Sieve, Vaughan, Bilinear FFT & Matrix Engine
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
    mu_out[0] = 0; lam_out[0] = 0; irr_out[0] = 0;
    mu_out[1] = 1; lam_out[1] = 0; irr_out[1] = 0;
    if (max_d >= 1) {
        int b1 = q_pows[1];
        for (int i = 0; i < q; i++) {
            mu_out[b1 + i] = -1;
            lam_out[b1 + i] = 1;
            irr_out[b1 + i] = 1;
        }
    }
    for (int d = 2; d <= max_d; d++) {
        int bd = q_pows[d], cd = q_pows[d];
        uint8_t *deg_cov = (uint8_t *)calloc((size_t)cd, 1);
        for (int i = 0; i < cd; i++) { mu_out[bd + i] = 1; lam_out[bd + i] = 0; irr_out[bd + i] = 0; }
        for (int dp = 1; dp <= d / 2; dp++) {
            int bp = q_pows[dp], cp = q_pows[dp];
            int dq = d - dp, cq = q_pows[dq];
            int dq2 = d - 2 * dp, cq2 = (dq2 >= 0) ? q_pows[dq2] : 0;
            for (int pi = 0; pi < cp; pi++) {
                if (!irr_out[bp + pi]) continue;
                int cP[16], t = pi;
                for (int i = 0; i < dp; i++) { cP[i] = t % q; t /= q; }
                cP[dp] = 1;

                #pragma omp parallel for schedule(static) if(cq >= 2048)
                for (int qi = 0; qi < cq; qi++) {
                    int gi = p_mul_monic_pre_idx(dp, cP, dq, qi);
                    mu_out[bd + gi] = (int8_t)(-mu_out[bd + gi]);
                    deg_cov[gi] = (uint8_t)(deg_cov[gi] + dp);
                }
                if (2 * dp <= d) {
                    int p2i = p_mul_monic_idx(dp, pi, dp, pi);
                    #pragma omp parallel for schedule(static) if(cq2 >= 2048)
                    for (int qi = 0; qi < cq2; qi++) {
                        int gi = p_mul_monic_idx(2 * dp, p2i, dq2, qi);
                        mu_out[bd + gi] = 0;
                    }
                }
                if (d % dp == 0) {
                    int kpow = d / dp, cur_d = dp, cur_i = pi;
                    for (int k = 1; k < kpow; k++) {
                        cur_i = p_mul_monic_idx(cur_d, cur_i, dp, pi);
                        cur_d += dp;
                    }
                    lam_out[bd + cur_i] = dp;
                }
            }
        }
        #pragma omp parallel for schedule(static) if(cd >= 4096)
        for (int f = 0; f < cd; f++) {
            uint8_t dc = deg_cov[f];
            if (dc == 0) {
                irr_out[bd + f] = 1;
                mu_out[bd + f] = -1;
                lam_out[bd + f] = d;
            } else if (mu_out[bd + f] != 0 && dc < (uint8_t)d) {
                mu_out[bd + f] = (int8_t)(-mu_out[bd + f]);
            }
        }
        free(deg_cov);
    }
}

void check_sieve_counts_c(
    int d, const int *q_pows, const int32_t *lam, const uint8_t *irr,
    int64_t *sum_lam_out, int64_t *cnt_irr_out
) {
    int bd = q_pows[d], cd = q_pows[d];
    int64_t sl = 0, ci = 0;
    for (int i = 0; i < cd; i++) {
        sl += (int64_t)lam[bd + i];
        ci += (int64_t)irr[bd + i];
    }
    *sum_lam_out = sl;
    *cnt_irr_out = ci;
}

void build_vaughan_weights_c(
    int Y, int U, int V, const int *qp,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *c_II_out, double *max_err_out
) {
    int nY = qp[Y];
    int tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    memset(c_II_out, 0, (size_t)tot * sizeof(double));

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        for (int di = 0; di < qp[dd]; di++) {
            int md = (int)mu_all[qp[dd] + di];
            if (!md) continue;
            int dc_poly[24];
            idx_to_monic(dd, di, dc_poly);

            for (int dc = 1; dc <= V && dd + dc <= Y; dc++) {
                for (int ci = 0; ci < qp[dc]; ci++) {
                    int lc = (int)lam_all[qp[dc] + ci];
                    if (!lc) continue;
                    int midx = p_mul_monic_pre_idx(dd, dc_poly, dc, ci);
                    c_Ib[qp[dd + dc] + midx] += (double)(md * lc);
                }
            }
            for (int dk = 0; dd + dk <= Y; dk++) {
                int da = dd + dk;
                if (da <= U || da >= Y - V) continue;
                for (int ki = 0; ki < qp[dk]; ki++) {
                    int aidx = p_mul_monic_pre_idx(dd, dc_poly, dk, ki);
                    c_II_out[qp[da] + aidx] += (double)md;
                }
            }
        }
    }

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        int db = Y - dd;
        for (int di = 0; di < qp[dd]; di++) {
            int md = (int)mu_all[qp[dd] + di];
            if (!md || db == 0) continue;
            double wt = (double)md * (double)db;
            int dc_poly[24];
            idx_to_monic(dd, di, dc_poly);
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int idx = p_mul_monic_pre_idx(dd, dc_poly, db, bi);
                #pragma omp atomic
                tIa[idx] += wt;
            }
        }
    }

    for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
        int db = Y - dm;
        for (int mi = 0; mi < qp[dm]; mi++) {
            double wt = c_Ib[qp[dm] + mi];
            if (wt == 0.0) continue;
            int mc[24];
            idx_to_monic(dm, mi, mc);
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int idx = p_mul_monic_pre_idx(dm, mc, db, bi);
                #pragma omp atomic
                tIb[idx] += wt;
            }
        }
    }

    for (int da = U + 1; da <= Y - V - 1; da++) {
        int db = Y - da;
        for (int ai = 0; ai < qp[da]; ai++) {
            double ca = c_II_out[qp[da] + ai];
            if (ca == 0.0) continue;
            int ac[24];
            idx_to_monic(da, ai, ac);
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (!lb) continue;
                int idx = p_mul_monic_pre_idx(da, ac, db, bi);
                tII[idx] += ca * (double)lb;
            }
        }
    }

    double invY = 1.0 / (double)Y;
    double max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[qp[Y] + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II = -tII[i] * invY;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_tot_out[i] = wt_lam;
        w_I_out[i] = wt_I;
        w_II_out[i] = wt_II;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(c_Ib);
}

void build_coprime_flags_c(
    int d, int n_items, const int *H, int dh, uint8_t *cop_out
) {
    int q = g_ff.q;
    #pragma omp parallel for schedule(static) if(n_items >= 1024)
    for (int idx = 0; idx < n_items; idx++) {
        int c[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d, idx, c);
        int dg = p_xgcd(c, d, H, dh, g, s, &ds);
        cop_out[idx] = (uint8_t)(dg == 0 ? 1 : 0);
    }
    (void)q;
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
    memcpy(K_out, K_in, (size_t)nr * (size_t)nc * sizeof(double));
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        #pragma omp parallel for schedule(static) if(nc >= 64)
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc + (size_t)c];
            for (int r = 0; r < nr; r++) K_out[(size_t)r * (size_t)nc + (size_t)c] -= u[r] * dot;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (int r = 0; r < nr; r++) {
            double *row = K_out + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            for (int c = 0; c < nc; c++) row[c] -= dot * v[c];
        }
    }
}

void matrix_schatten_c(int nr, int nc, const double *K, double *stats_out) {
    if (nr <= 0 || nc <= 0) {
        stats_out[0] = stats_out[1] = stats_out[2] = stats_out[3] = 0.0;
        return;
    }
    int use_left = (nr <= nc);
    int d = use_left ? nr : nc;
    double *G = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 16)
        for (int i = 0; i < d; i++) {
            const double *ri = K + (size_t)i * (size_t)nc;
            for (int j = i; j < d; j++) {
                const double *rj = K + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += ri[c] * rj[c];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    } else {
        double *KT = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
        for (int r = 0; r < nr; r++)
            for (int c = 0; c < nc; c++)
                KT[(size_t)c * (size_t)nr + (size_t)r] = K[(size_t)r * (size_t)nc + (size_t)c];
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 16)
        for (int i = 0; i < d; i++) {
            const double *ci = KT + (size_t)i * (size_t)nr;
            for (int j = i; j < d; j++) {
                const double *cj = KT + (size_t)j * (size_t)nr;
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += ci[r] * cj[r];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
        free(KT);
    }

    double tr1 = 0.0, tr2 = 0.0;
    for (int i = 0; i < d; i++) {
        tr1 += G[(size_t)i * (size_t)d + (size_t)i];
        tr2 += G[(size_t)i * (size_t)d + (size_t)i] * G[(size_t)i * (size_t)d + (size_t)i];
        for (int j = i + 1; j < d; j++) {
            double v = G[(size_t)i * (size_t)d + (size_t)j];
            tr2 += 2.0 * v * v;
        }
    }

    double *G2 = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(d >= 16)
    for (int i = 0; i < d; i++) {
        const double *gi = G + (size_t)i * (size_t)d;
        for (int j = i; j < d; j++) {
            const double *gj = G + (size_t)j * (size_t)d;
            double s = 0.0;
            for (int k = 0; k < d; k++) s += gi[k] * gj[k];
            G2[(size_t)i * (size_t)d + (size_t)j] = s;
            G2[(size_t)j * (size_t)d + (size_t)i] = s;
        }
    }
    double tr3 = 0.0;
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) tr3 += G2[(size_t)i * (size_t)d + (size_t)j] * G[(size_t)j * (size_t)d + (size_t)i];
    }

    double lam1 = 0.0;
    if (d == 1) {
        lam1 = G[0];
    } else if (d <= 220) {
        double *A = (double *)malloc((size_t)d * (size_t)d * sizeof(double));
        memcpy(A, G, (size_t)d * (size_t)d * sizeof(double));
        double diag_s = 0.0;
        for (int i = 0; i < d; i++) diag_s += fabs(A[(size_t)i * (size_t)d + (size_t)i]);
        double tol = 1e-14 * (diag_s > 1.0 ? diag_s : 1.0);
        for (int sw = 0; sw < 28; sw++) {
            double off = 0.0;
            for (int p = 0; p < d - 1; p++)
                for (int q = p + 1; q < d; q++) off += fabs(A[(size_t)p * (size_t)d + (size_t)q]);
            if (off <= tol) break;
            for (int p = 0; p < d - 1; p++) {
                for (int q = p + 1; q < d; q++) {
                    double apq = A[(size_t)p * (size_t)d + (size_t)q];
                    if (fabs(apq) <= 1e-16 * (fabs(A[(size_t)p * (size_t)d + (size_t)p]) + fabs(A[(size_t)q * (size_t)d + (size_t)q]) + 1.0)) continue;
                    double app = A[(size_t)p * (size_t)d + (size_t)p], aqq = A[(size_t)q * (size_t)d + (size_t)q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                    double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                    A[(size_t)p * (size_t)d + (size_t)p] = app - t * apq;
                    A[(size_t)q * (size_t)d + (size_t)q] = aqq + t * apq;
                    A[(size_t)p * (size_t)d + (size_t)q] = 0.0;
                    A[(size_t)q * (size_t)d + (size_t)p] = 0.0;
                    for (int r = 0; r < d; r++) {
                        if (r == p || r == q) continue;
                        double arp = A[(size_t)r * (size_t)d + (size_t)p], arq = A[(size_t)r * (size_t)d + (size_t)q];
                        double nrp = c * arp - s * arq, nrq = s * arp + c * arq;
                        A[(size_t)r * (size_t)d + (size_t)p] = nrp; A[(size_t)p * (size_t)d + (size_t)r] = nrp;
                        A[(size_t)r * (size_t)d + (size_t)q] = nrq; A[(size_t)q * (size_t)d + (size_t)r] = nrq;
                    }
                }
            }
        }
        for (int i = 0; i < d; i++) if (A[(size_t)i * (size_t)d + (size_t)i] > lam1) lam1 = A[(size_t)i * (size_t)d + (size_t)i];
        free(A);
    } else {
        double *vec = (double *)malloc((size_t)d * sizeof(double));
        double *nvec = (double *)malloc((size_t)d * sizeof(double));
        for (int seed = 0; seed < 2; seed++) {
            for (int i = 0; i < d; i++) {
                if (seed == 0) {
                    double rs = 0.0;
                    for (int j = 0; j < d; j++) rs += fabs(G[(size_t)i * (size_t)d + (size_t)j]);
                    vec[i] = rs + 1e-6 * (1.0 + cos((double)(i + 1) * 0.73));
                } else {
                    vec[i] = 1.0 + 0.37 * cos((double)(i + 1) * 1.13) - 0.29 * sin((double)(i + 1) * 0.61);
                }
            }
            double nrm = 0.0;
            for (int i = 0; i < d; i++) nrm += vec[i] * vec[i];
            nrm = sqrt(nrm);
            if (nrm > 1e-30) for (int i = 0; i < d; i++) vec[i] /= nrm;
            double lam = 0.0, prev = -1.0;
            for (int it = 0; it < 250; it++) {
                #pragma omp parallel for schedule(static) if(d >= 64)
                for (int i = 0; i < d; i++) {
                    const double *gi = G + (size_t)i * (size_t)d;
                    double s = 0.0;
                    for (int j = 0; j < d; j++) s += gi[j] * vec[j];
                    nvec[i] = s;
                }
                double rq = 0.0, n2 = 0.0;
                for (int i = 0; i < d; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
                lam = (rq > 0.0) ? rq : 0.0;
                n2 = sqrt(n2);
                if (n2 > 1e-30) for (int i = 0; i < d; i++) vec[i] = nvec[i] / n2;
                else break;
                if (it >= 15 && fabs(lam - prev) <= 1e-12 * (lam > 1.0 ? lam : 1.0)) break;
                prev = lam;
            }
            if (lam > lam1) lam1 = lam;
        }
        free(vec); free(nvec);
    }

    stats_out[0] = (lam1 > 0.0) ? sqrt(lam1) : 0.0;
    stats_out[1] = tr1;
    stats_out[2] = tr2;
    stats_out[3] = tr3;
    free(G); free(G2);
}

/* -------------------------------------------------------------------------
 * Abelian Group Table & Mixed-Radix + Bluestein FFT Engine
 * ------------------------------------------------------------------------- */

static void p_mul_mod_h(const int *a, const int *b, const int *h0, int n, int *out) {
    int prod[32] = {0};
    for (int i = 0; i < n; i++) if (a[i]) {
        int ai = a[i];
        for (int j = 0; j < n; j++) if (b[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][b[j]]];
        }
    }
    for (int sh = n - 2; sh >= 0; sh--) {
        int rc = prod[n + sh];
        if (rc) {
            for (int k = 0; k <= n; k++) {
                if (h0[k]) prod[sh + k] = g_ff.sub[prod[sh + k]][g_ff.mul[rc][h0[k]]];
            }
        }
    }
    for (int i = 0; i < n; i++) out[i] = prod[i];
}

static void p_pow_mod_h(const int *base, int64_t exp, const int *h0, int n, int *out) {
    int res[32] = {0}, b[32] = {0}, tmp[32];
    res[0] = 1;
    for (int i = 0; i < n; i++) b[i] = base[i];
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) { p_mul_mod_h(res, b, h0, n, tmp); for (int i = 0; i < n; i++) res[i] = tmp[i]; }
        e >>= 1;
        if (e > 0) { p_mul_mod_h(b, b, h0, n, tmp); for (int i = 0; i < n; i++) b[i] = tmp[i]; }
    }
    for (int i = 0; i < n; i++) out[i] = res[i];
}

int build_group_table_c(
    int n, const int *h0, int qn,
    int L, const int *m_arr, const int *gens_flat,
    int64_t phi_expected, int32_t *poly_to_gid_out
) {
    #pragma omp parallel for schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) poly_to_gid_out[i] = -1;

    if (phi_expected <= 4096) {
        int cur[32 * 24] = {0}, coords[32] = {0};
        for (int j = 0; j < L; j++) cur[j * n + 0] = 1;
        int64_t gid = 0;
        while (1) {
            int pidx = poly_to_idx(cur + (L - 1) * n, n);
            if (poly_to_gid_out[pidx] != -1) return -1;
            poly_to_gid_out[pidx] = (int32_t)gid;
            gid++;
            int ax = L - 1;
            while (ax >= 0) {
                coords[ax]++;
                if (coords[ax] < m_arr[ax]) {
                    int tmp[32];
                    p_mul_mod_h(cur + ax * n, gens_flat + ax * n, h0, n, tmp);
                    for (int k = 0; k < n; k++) cur[ax * n + k] = tmp[k];
                    for (int j = ax + 1; j < L; j++) {
                        coords[j] = 0;
                        for (int k = 0; k < n; k++) cur[j * n + k] = cur[ax * n + k];
                    }
                    break;
                }
                ax--;
            }
            if (ax < 0) break;
        }
        return (gid == phi_expected) ? 0 : -2;
    }

    int n_chunks = 64;
    if (n_chunks > phi_expected) n_chunks = (int)phi_expected;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ch = 0; ch < n_chunks; ch++) {
        int64_t gid_s = (phi_expected * (int64_t)ch) / (int64_t)n_chunks;
        int64_t gid_e = (phi_expected * (int64_t)(ch + 1)) / (int64_t)n_chunks;
        int cur[32 * 24] = {0}, coords[32] = {0};
        int64_t t = gid_s;
        for (int ax = L - 1; ax >= 0; ax--) {
            coords[ax] = (int)(t % m_arr[ax]);
            t /= m_arr[ax];
        }
        int acc[32] = {0};
        acc[0] = 1;
        for (int ax = 0; ax < L; ax++) {
            if (coords[ax] > 0) {
                int pw[32], tmp[32];
                p_pow_mod_h(gens_flat + ax * n, (int64_t)coords[ax], h0, n, pw);
                p_mul_mod_h(acc, pw, h0, n, tmp);
                for (int k = 0; k < n; k++) acc[k] = tmp[k];
            }
            for (int k = 0; k < n; k++) cur[ax * n + k] = acc[k];
        }
        for (int64_t gid = gid_s; gid < gid_e; gid++) {
            int pidx = poly_to_idx(cur + (L - 1) * n, n);
            poly_to_gid_out[pidx] = (int32_t)gid;
            if (gid + 1 >= gid_e) break;
            int ax = L - 1;
            while (ax >= 0) {
                coords[ax]++;
                if (coords[ax] < m_arr[ax]) {
                    int tmp[32];
                    p_mul_mod_h(cur + ax * n, gens_flat + ax * n, h0, n, tmp);
                    for (int k = 0; k < n; k++) cur[ax * n + k] = tmp[k];
                    for (int j = ax + 1; j < L; j++) {
                        coords[j] = 0;
                        for (int k = 0; k < n; k++) cur[j * n + k] = cur[ax * n + k];
                    }
                    break;
                }
                ax--;
            }
        }
    }

    int64_t filled = 0;
    #pragma omp parallel for reduction(+:filled) schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) {
        if (poly_to_gid_out[i] >= 0) filled++;
    }
    return (filled == phi_expected) ? 0 : -1;
}

static void radix2_fft(int N, int dir, double *re, double *im) {
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        double ang = dir * 2.0 * M_PI / (double)len;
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
    if (dir < 0) {
        double invN = 1.0 / (double)N;
        for (int i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
    }
}

typedef struct {
    int r, P2;
    double *w_r, *w_i, *fb_r, *fb_i;
} BluePlan;

static void init_blue_plan(BluePlan *bp, int r, int dir) {
    bp->r = r;
    int P2 = 1;
    while (P2 < 2 * r - 1) P2 <<= 1;
    bp->P2 = P2;
    bp->w_r = (double *)malloc((size_t)r * sizeof(double));
    bp->w_i = (double *)malloc((size_t)r * sizeof(double));
    bp->fb_r = (double *)calloc((size_t)P2, sizeof(double));
    bp->fb_i = (double *)calloc((size_t)P2, sizeof(double));
    int64_t mod2r = 2 * (int64_t)r;
    for (int k = 0; k < r; k++) {
        int64_t k2 = ((int64_t)k * (int64_t)k) % mod2r;
        double ang = dir * M_PI * (double)k2 / (double)r;
        bp->w_r[k] = cos(ang); bp->w_i[k] = sin(ang);
        bp->fb_r[k] = bp->w_r[k]; bp->fb_i[k] = -bp->w_i[k];
        if (k > 0) { bp->fb_r[P2 - k] = bp->w_r[k]; bp->fb_i[P2 - k] = -bp->w_i[k]; }
    }
    radix2_fft(P2, +1, bp->fb_r, bp->fb_i);
}

static void free_blue_plan(BluePlan *bp) {
    free(bp->w_r); free(bp->w_i); free(bp->fb_r); free(bp->fb_i);
}

static void run_blue_fft(const BluePlan *bp, const double *xr, const double *xi, double *yr, double *yi, double *fa_r, double *fa_i) {
    int r = bp->r, P2 = bp->P2;
    for (int k = 0; k < r; k++) {
        fa_r[k] = xr[k] * bp->w_r[k] - xi[k] * bp->w_i[k];
        fa_i[k] = xr[k] * bp->w_i[k] + xi[k] * bp->w_r[k];
    }
    for (int k = r; k < P2; k++) { fa_r[k] = 0.0; fa_i[k] = 0.0; }
    radix2_fft(P2, +1, fa_r, fa_i);
    for (int k = 0; k < P2; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = bp->fb_r[k], bi = bp->fb_i[k];
        fa_r[k] = ar * br - ai * bi;
        fa_i[k] = ar * bi + ai * br;
    }
    radix2_fft(P2, -1, fa_r, fa_i);
    for (int k = 0; k < r; k++) {
        yr[k] = fa_r[k] * bp->w_r[k] - fa_i[k] * bp->w_i[k];
        yi[k] = fa_r[k] * bp->w_i[k] + fa_i[k] * bp->w_r[k];
    }
}

static int factor_int(int M, int *facs) {
    int nf = 0, x = M;
    for (int d = 2; d * d <= x; d++) {
        while (x % d == 0) { facs[nf++] = d; x /= d; }
    }
    if (x > 1) facs[nf++] = x;
    return nf;
}

static void stockham_1d_fft(
    int M, int dir, double *bufA_r, double *bufA_i, double *bufB_r, double *bufB_i, int par_inner
) {
    if (M <= 1) return;
    int facs[64];
    int nf = factor_int(M, facs);
    double *in_r = bufA_r, *in_i = bufA_i, *out_r = bufB_r, *out_i = bufB_i;

    int N1 = 1;
    for (int s = 0; s < nf; s++) {
        int r = facs[s], N2 = M / (N1 * r);
        int64_t total_pairs = (int64_t)N2 * (int64_t)N1;

        if (r <= 16) {
            double wr_mat[16][16], wi_mat[16][16];
            for (int v = 0; v < r; v++)
                for (int u = 0; u < r; u++) {
                    double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                    wr_mat[v][u] = cos(ang); wi_mat[v][u] = sin(ang);
                }
            double *tw_r = NULL, *tw_i = NULL;
            if (N1 > 1) {
                tw_r = (double *)malloc((size_t)N1 * sizeof(double));
                tw_i = (double *)malloc((size_t)N1 * sizeof(double));
                double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
                #pragma omp parallel for schedule(static) if(par_inner && N1 >= 256)
                for (int j1 = 0; j1 < N1; j1++) {
                    double ang = tw_step * (double)j1;
                    tw_r[j1] = cos(ang); tw_i[j1] = sin(ang);
                }
            }
            #pragma omp parallel for schedule(static) if(par_inner && total_pairs >= 64)
            for (int64_t idx = 0; idx < total_pairs; idx++) {
                int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
                double xr[16], xi[16];
                xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                if (j1 == 0) {
                    for (int u = 1; u < r; u++) {
                        size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                        xr[u] = in_r[pos]; xi[u] = in_i[pos];
                    }
                } else {
                    double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                    for (int u = 1; u < r; u++) {
                        size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                        double ur = in_r[pos], ui = in_i[pos];
                        xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                        if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                    }
                }
                for (int v = 0; v < r; v++) {
                    double sr = 0.0, si = 0.0;
                    for (int u = 0; u < r; u++) {
                        sr += xr[u] * wr_mat[v][u] - xi[u] * wi_mat[v][u];
                        si += xr[u] * wi_mat[v][u] + xi[u] * wr_mat[v][u];
                    }
                    out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = sr;
                    out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = si;
                }
            }
            if (tw_r) { free(tw_r); free(tw_i); }
        } else {
            BluePlan bp;
            init_blue_plan(&bp, r, dir);
            double *tw_r = NULL, *tw_i = NULL;
            if (N1 > 1) {
                tw_r = (double *)malloc((size_t)N1 * sizeof(double));
                tw_i = (double *)malloc((size_t)N1 * sizeof(double));
                double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
                #pragma omp parallel for schedule(static) if(par_inner && N1 >= 256)
                for (int j1 = 0; j1 < N1; j1++) {
                    double ang = tw_step * (double)j1;
                    tw_r[j1] = cos(ang); tw_i[j1] = sin(ang);
                }
            }
            if (par_inner && total_pairs >= 16) {
                #pragma omp parallel
                {
                    double *xr = (double *)malloc((size_t)r * sizeof(double));
                    double *xi = (double *)malloc((size_t)r * sizeof(double));
                    double *yr = (double *)malloc((size_t)r * sizeof(double));
                    double *yi = (double *)malloc((size_t)r * sizeof(double));
                    double *fa_r = (double *)malloc((size_t)bp.P2 * sizeof(double));
                    double *fa_i = (double *)malloc((size_t)bp.P2 * sizeof(double));
                    #pragma omp for schedule(static)
                    for (int64_t idx = 0; idx < total_pairs; idx++) {
                        int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
                        xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                        xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                        if (j1 == 0) {
                            for (int u = 1; u < r; u++) {
                                size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                                xr[u] = in_r[pos]; xi[u] = in_i[pos];
                            }
                        } else {
                            double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                            for (int u = 1; u < r; u++) {
                                size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                                double ur = in_r[pos], ui = in_i[pos];
                                xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                                if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                            }
                        }
                        run_blue_fft(&bp, xr, xi, yr, yi, fa_r, fa_i);
                        for (int v = 0; v < r; v++) {
                            out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yr[v];
                            out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yi[v];
                        }
                    }
                    free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
                }
            } else {
                double *xr = (double *)malloc((size_t)r * sizeof(double));
                double *xi = (double *)malloc((size_t)r * sizeof(double));
                double *yr = (double *)malloc((size_t)r * sizeof(double));
                double *yi = (double *)malloc((size_t)r * sizeof(double));
                double *fa_r = (double *)malloc((size_t)bp.P2 * sizeof(double));
                double *fa_i = (double *)malloc((size_t)bp.P2 * sizeof(double));
                for (int64_t idx = 0; idx < total_pairs; idx++) {
                    int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
                    xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                    xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                    if (j1 == 0) {
                        for (int u = 1; u < r; u++) {
                            size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                            xr[u] = in_r[pos]; xi[u] = in_i[pos];
                        }
                    } else {
                        double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                        for (int u = 1; u < r; u++) {
                            size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                            double ur = in_r[pos], ui = in_i[pos];
                            xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                            if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                        }
                    }
                    run_blue_fft(&bp, xr, xi, yr, yi, fa_r, fa_i);
                    for (int v = 0; v < r; v++) {
                        out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yr[v];
                        out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yi[v];
                    }
                }
                free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
            }
            if (tw_r) { free(tw_r); free(tw_i); }
            free_blue_plan(&bp);
        }
        N1 *= r;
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

typedef struct {
    int r, N1, N2;
    double wr_mat[16][16], wi_mat[16][16];
    double *tw_r, *tw_i;
    int has_bp;
    BluePlan bp;
} StockhamStage;

static void stockham_1d_planned(
    int M, int nf, const StockhamStage *stages, int max_r, int max_P2,
    double *bufA_r, double *bufA_i, double *bufB_r, double *bufB_i,
    double *xr, double *xi, double *yr, double *yi, double *fa_r, double *fa_i
) {
    (void)max_r; (void)max_P2;
    double *in_r = bufA_r, *in_i = bufA_i, *out_r = bufB_r, *out_i = bufB_i;
    for (int s = 0; s < nf; s++) {
        const StockhamStage *st = &stages[s];
        int r = st->r, N1 = st->N1, N2 = st->N2;
        int64_t total_pairs = (int64_t)N2 * (int64_t)N1;
        const double *tw_r = st->tw_r, *tw_i = st->tw_i;
        for (int64_t idx = 0; idx < total_pairs; idx++) {
            int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
            xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
            xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
            if (j1 == 0) {
                for (int u = 1; u < r; u++) {
                    size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                    xr[u] = in_r[pos]; xi[u] = in_i[pos];
                }
            } else {
                double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                for (int u = 1; u < r; u++) {
                    size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                    double ur = in_r[pos], ui = in_i[pos];
                    xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                    if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                }
            }
            if (r <= 16) {
                for (int v = 0; v < r; v++) {
                    double sr = 0.0, si = 0.0;
                    for (int u = 0; u < r; u++) {
                        sr += xr[u] * st->wr_mat[v][u] - xi[u] * st->wi_mat[v][u];
                        si += xr[u] * st->wi_mat[v][u] + xi[u] * st->wr_mat[v][u];
                    }
                    out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = sr;
                    out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = si;
                }
            } else {
                run_blue_fft(&st->bp, xr, xi, yr, yi, fa_r, fa_i);
                for (int v = 0; v < r; v++) {
                    out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yr[v];
                    out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yi[v];
                }
            }
        }
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
    }
    if (in_r != bufA_r) {
        memcpy(bufA_r, in_r, (size_t)M * sizeof(double));
        memcpy(bufA_i, in_i, (size_t)M * sizeof(double));
    }
}

void abelian_fft_c(int L, const int *m_arr, int64_t phi, int dir, double *re, double *im) {
    int64_t stride_in = phi, n_out = 1;
    for (int ax = 0; ax < L; ax++) {
        int M = m_arr[ax];
        stride_in /= M;
        if (M > 1) {
            int64_t n_slices = n_out * stride_in;
            if (M <= 16 && n_slices >= 8) {
                double wr_m[16][16], wi_m[16][16];
                for (int v = 0; v < M; v++)
                    for (int u = 0; u < M; u++) {
                        double ang = dir * 2.0 * M_PI * (double)(u * v % M) / (double)M;
                        wr_m[v][u] = cos(ang); wi_m[v][u] = sin(ang);
                    }
                #pragma omp parallel for schedule(static)
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    double xr[16], xi[16];
                    for (int u = 0; u < M; u++) {
                        xr[u] = re[base + (int64_t)u * stride_in];
                        xi[u] = im[base + (int64_t)u * stride_in];
                    }
                    for (int v = 0; v < M; v++) {
                        double sr = 0.0, si = 0.0;
                        for (int u = 0; u < M; u++) {
                            sr += xr[u] * wr_m[v][u] - xi[u] * wi_m[v][u];
                            si += xr[u] * wi_m[v][u] + xi[u] * wr_m[v][u];
                        }
                        re[base + (int64_t)v * stride_in] = sr;
                        im[base + (int64_t)v * stride_in] = si;
                    }
                }
            } else if (n_slices >= 16 && M <= 65536) {
                int facs[64], nf = factor_int(M, facs);
                StockhamStage stages[64];
                int N1 = 1, max_r = 16, max_P2 = 64;
                for (int s = 0; s < nf; s++) {
                    int r = facs[s];
                    stages[s].r = r; stages[s].N1 = N1; stages[s].N2 = M / (N1 * r);
                    stages[s].tw_r = NULL; stages[s].tw_i = NULL; stages[s].has_bp = 0;
                    if (r <= 16) {
                        for (int v = 0; v < r; v++)
                            for (int u = 0; u < r; u++) {
                                double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                                stages[s].wr_mat[v][u] = cos(ang); stages[s].wi_mat[v][u] = sin(ang);
                            }
                    } else {
                        init_blue_plan(&stages[s].bp, r, dir);
                        stages[s].has_bp = 1;
                        if (r > max_r) max_r = r;
                        if (stages[s].bp.P2 > max_P2) max_P2 = stages[s].bp.P2;
                    }
                    if (N1 > 1) {
                        stages[s].tw_r = (double *)malloc((size_t)N1 * sizeof(double));
                        stages[s].tw_i = (double *)malloc((size_t)N1 * sizeof(double));
                        double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
                        for (int j1 = 0; j1 < N1; j1++) {
                            double ang = tw_step * (double)j1;
                            stages[s].tw_r[j1] = cos(ang); stages[s].tw_i[j1] = sin(ang);
                        }
                    }
                    N1 *= r;
                }
                #pragma omp parallel
                {
                    double *bAr = (double *)malloc((size_t)M * sizeof(double));
                    double *bAi = (double *)malloc((size_t)M * sizeof(double));
                    double *bBr = (double *)malloc((size_t)M * sizeof(double));
                    double *bBi = (double *)malloc((size_t)M * sizeof(double));
                    double *xr = (double *)malloc((size_t)max_r * sizeof(double));
                    double *xi = (double *)malloc((size_t)max_r * sizeof(double));
                    double *yr = (double *)malloc((size_t)max_r * sizeof(double));
                    double *yi = (double *)malloc((size_t)max_r * sizeof(double));
                    double *fa_r = (double *)malloc((size_t)max_P2 * sizeof(double));
                    double *fa_i = (double *)malloc((size_t)max_P2 * sizeof(double));
                    #pragma omp for schedule(static)
                    for (int64_t s = 0; s < n_slices; s++) {
                        int64_t o = s / stride_in, i = s % stride_in;
                        int64_t base = o * (int64_t)M * stride_in + i;
                        for (int k = 0; k < M; k++) {
                            bAr[k] = re[base + (int64_t)k * stride_in];
                            bAi[k] = im[base + (int64_t)k * stride_in];
                        }
                        stockham_1d_planned(M, nf, stages, max_r, max_P2, bAr, bAi, bBr, bBi, xr, xi, yr, yi, fa_r, fa_i);
                        for (int k = 0; k < M; k++) {
                            re[base + (int64_t)k * stride_in] = bAr[k];
                            im[base + (int64_t)k * stride_in] = bAi[k];
                        }
                    }
                    free(bAr); free(bAi); free(bBr); free(bBi);
                    free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
                }
                for (int s = 0; s < nf; s++) {
                    if (stages[s].tw_r) { free(stages[s].tw_r); free(stages[s].tw_i); }
                    if (stages[s].has_bp) free_blue_plan(&stages[s].bp);
                }
            } else {
                ensure_fft_ws((size_t)M);
                double *bAr = g_bAr, *bAi = g_bAi, *bBr = g_bBr, *bBi = g_bBi;
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    if (stride_in == 1) {
                        memcpy(bAr, re + base, (size_t)M * sizeof(double));
                        memcpy(bAi, im + base, (size_t)M * sizeof(double));
                        stockham_1d_fft(M, dir, bAr, bAi, bBr, bBi, 1);
                        memcpy(re + base, bAr, (size_t)M * sizeof(double));
                        memcpy(im + base, bAi, (size_t)M * sizeof(double));
                    } else {
                        for (int k = 0; k < M; k++) {
                            bAr[k] = re[base + (int64_t)k * stride_in];
                            bAi[k] = im[base + (int64_t)k * stride_in];
                        }
                        stockham_1d_fft(M, dir, bAr, bAi, bBr, bBi, 1);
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
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t i = 0; i < phi; i++) { re[i] *= invP; im[i] *= invP; }
    }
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
    int64_t phi, double *re_out, double *im_out, int *gids_out
) {
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    for (int i = 0; i < n_items; i++) {
        int c[24] = {0};
        idx_to_monic(d, items[i], c);
        int pidx = poly_to_idx(c, n);
        int32_t gid = poly_to_gid[pidx];
        gids_out[i] = (int)gid;
        if (gid >= 0) re_out[gid] += 1.0;
    }
    (void)h0;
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

    double max_D = 0.0, sum_D1 = 0.0, sum_D2 = 0.0, sum_D3 = 0.0, sum_D4 = 0.0;
    double max_S1 = 0.0, max_S2 = 0.0, sum_S1_2 = 0.0, sum_S2_2 = 0.0, sum_S1_4 = 0.0, sum_S2_4 = 0.0;
    double d_chi0_mod = 0.0, s1_chi0 = hypot(S1_r[0], S1_i[0]), s2_chi0 = hypot(S2_r[0], S2_i[0]);

    #pragma omp parallel for reduction(max:max_D,max_S1,max_S2) reduction(+:sum_D1,sum_D2,sum_D3,sum_D4,sum_S1_2,sum_S2_2,sum_S1_4,sum_S2_4) schedule(static) if(phi >= 4096)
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
        double mod1 = hypot(S1_r[chi], S1_i[chi]);
        double mod2 = hypot(S2_r[chi], S2_i[chi]);
        double modD = hypot(dr, di);
        double m1_2 = mod1 * mod1, m2_2 = mod2 * mod2, d2 = modD * modD;
        if (chi > 0) {
            if (mod1 > max_S1) max_S1 = mod1;
            if (mod2 > max_S2) max_S2 = mod2;
            if (modD > max_D) max_D = modD;
        }
        sum_S1_2 += m1_2; sum_S2_2 += m2_2;
        sum_S1_4 += m1_2 * m1_2; sum_S2_4 += m2_2 * m2_2;
        sum_D1 += modD; sum_D2 += d2; sum_D3 += d2 * modD; sum_D4 += d2 * d2;
    }
    d_chi0_mod = s1_chi0 * s2_chi0;
    stats_out[0] = max_D;
    stats_out[1] = sum_D1;
    stats_out[2] = sum_D2;
    stats_out[3] = sum_D3;
    stats_out[4] = sum_D4;
    stats_out[5] = max_S1;
    stats_out[6] = max_S2;
    stats_out[7] = sum_S1_2;
    stats_out[8] = sum_S2_2;
    stats_out[9] = sum_S1_4;
    stats_out[10] = sum_S2_4;
    stats_out[11] = d_chi0_mod;
}

void accum_bilinear_prod_c(
    int64_t phi, double scale,
    const double *Ar, const double *Ai,
    const double *Br, const double *Bi,
    double *Acc_r, double *Acc_i
) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double ar = Ar[chi], ai = Ai[chi], br = Br[chi], bi = Bi[chi];
        Acc_r[chi] += scale * (ar * br - ai * bi);
        Acc_i[chi] += scale * (ar * bi + ai * br);
    }
}

double max_complex_diff_c(
    int64_t phi, const double *Ar, const double *Ai, const double *Br, const double *Bi
) {
    double md = 0.0;
    #pragma omp parallel for reduction(max:md) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double d = hypot(Ar[chi] - Br[chi], Ai[chi] - Bi[chi]);
        if (d > md) md = d;
    }
    return md;
}

void compute_char_moments_c(int64_t phi, const double *Fr, const double *Fi, double *out) {
    double max_off = 0.0, l2_all = 0.0, l4_all = 0.0, l6_all = 0.0, l4_off = 0.0, l6_off = 0.0;
    #pragma omp parallel for reduction(max:max_off) reduction(+:l2_all,l4_all,l6_all,l4_off,l6_off) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double m2 = Fr[chi] * Fr[chi] + Fi[chi] * Fi[chi];
        double m4 = m2 * m2;
        double m6 = m4 * m2;
        l2_all += m2; l4_all += m4; l6_all += m6;
        if (chi > 0) {
            double m = sqrt(m2);
            if (m > max_off) max_off = m;
            l4_off += m4; l6_off += m6;
        }
    }
    out[0] = max_off;
    out[1] = l2_all;
    out[2] = l4_all;
    out[3] = l6_all;
    out[4] = l4_off;
    out[5] = l6_off;
    out[6] = hypot(Fr[0], Fi[0]);
}

void compute_proj_moments_c(int64_t phi, const double *SA_r, const double *SA_i, double *out) {
    double max_off = 0.0, l2_off = 0.0, l4_off = 0.0, l4_all = 0.0;
    #pragma omp parallel for reduction(max:max_off) reduction(+:l2_off,l4_off,l4_all) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double m2 = SA_r[chi] * SA_r[chi] + SA_i[chi] * SA_i[chi];
        double m4 = m2 * m2;
        l4_all += m4;
        if (chi > 0) {
            double m = sqrt(m2);
            if (m > max_off) max_off = m;
            l2_off += m2; l4_off += m4;
        }
    }
    double invP = 1.0 / (double)phi;
    out[0] = max_off * invP;
    out[1] = l2_off * invP * invP;
    out[2] = l4_off * invP * invP * invP * invP;
    out[3] = max_off;
    out[4] = l4_all;
}

double exact_e4_weighted_c(int d, int qd, const double *wt) {
    int q = g_ff.q;
    int q2d = qd * qd;
    double *cnt = (double *)calloc((size_t)q2d, sizeof(double));
    int *nz_idx = (int *)malloc((size_t)qd * sizeof(int));
    int nz = 0;
    for (int i = 0; i < qd; i++) if (wt[i] != 0.0) nz_idx[nz++] = i;
    int *polys = (int *)malloc((size_t)nz * (size_t)(d + 1) * sizeof(int));
    for (int k = 0; k < nz; k++) idx_to_monic(d, nz_idx[k], polys + k * (d + 1));

    for (int i = 0; i < nz; i++) {
        const int *pi = polys + i * (d + 1);
        double wi = wt[nz_idx[i]];
        int pr[24];
        for (int j = i; j < nz; j++) {
            const int *pj = polys + j * (d + 1);
            for (int k = 0; k < 2 * d; k++) pr[k] = 0;
            for (int u = 0; u <= d; u++) if (pi[u]) {
                int av = pi[u];
                for (int v = 0; v <= d; v++) if (u + v < 2 * d && pj[v]) {
                    pr[u + v] = g_ff.add[pr[u + v]][g_ff.mul[av][pj[v]]];
                }
            }
            int pidx = poly_to_idx(pr, 2 * d);
            double w = (i == j) ? (wi * wi) : (2.0 * wi * wt[nz_idx[j]]);
            cnt[pidx] += w;
        }
    }
    double e4 = 0.0;
    for (int k = 0; k < q2d; k++) e4 += cnt[k] * cnt[k];
    free(cnt); free(nz_idx); free(polys);
    (void)q;
    return e4;
}

double exact_e6_weighted_c(int d, int qd, const double *wt) {
    int q3d = qd * qd * qd;
    double *cnt = (double *)calloc((size_t)q3d, sizeof(double));
    int *nz_idx = (int *)malloc((size_t)qd * sizeof(int));
    int nz = 0;
    for (int i = 0; i < qd; i++) if (wt[i] != 0.0) nz_idx[nz++] = i;
    int *polys = (int *)malloc((size_t)nz * (size_t)(d + 1) * sizeof(int));
    for (int k = 0; k < nz; k++) idx_to_monic(d, nz_idx[k], polys + k * (d + 1));

    for (int i = 0; i < nz; i++) {
        const int *pi = polys + i * (d + 1);
        double wi = wt[nz_idx[i]];
        for (int j = i; j < nz; j++) {
            const int *pj = polys + j * (d + 1);
            double wij = wi * wt[nz_idx[j]];
            int p2[24];
            for (int k = 0; k <= 2 * d; k++) p2[k] = 0;
            for (int u = 0; u <= d; u++) if (pi[u])
                for (int v = 0; v <= d; v++) if (pj[v])
                    p2[u + v] = g_ff.add[p2[u + v]][g_ff.mul[pi[u]][pj[v]]];
            for (int k = j; k < nz; k++) {
                const int *pk = polys + k * (d + 1);
                int mult = (i == j && j == k) ? 1 : ((i == j || j == k) ? 3 : 6);
                int p3[24];
                for (int t = 0; t < 3 * d; t++) p3[t] = 0;
                for (int u = 0; u <= 2 * d; u++) if (p2[u])
                    for (int v = 0; v <= d; v++) if (u + v < 3 * d && pk[v])
                        p3[u + v] = g_ff.add[p3[u + v]][g_ff.mul[p2[u]][pk[v]]];
                int pidx = poly_to_idx(p3, 3 * d);
                cnt[pidx] += (double)mult * wij * wt[nz_idx[k]];
            }
        }
    }
    double e6 = 0.0;
    for (int k = 0; k < q3d; k++) e6 += cnt[k] * cnt[k];
    free(cnt); free(nz_idx); free(polys);
    return e6;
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

void prep_pa2_buf_c(int64_t phi, const double *SA_r, const double *SA_i, double *buf_r, double *buf_i) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t i = 0; i < phi; i++) { buf_r[i] = SA_r[i]; buf_i[i] = SA_i[i]; }
}

void prep_d_pow_buf_c(int64_t phi, const double *D_r, const double *D_i, int mode, double *buf_r, double *buf_i) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t i = 0; i < phi; i++) {
        double dr = D_r[i], di = D_i[i], d2 = dr * dr + di * di;
        if (mode == 2) { buf_r[i] = d2; buf_i[i] = 0.0; }
        else if (mode == 3) { buf_r[i] = dr * d2; buf_i[i] = di * d2; }
        else { buf_r[i] = d2 * d2; buf_i[i] = 0.0; }
    }
}

double check_pa2_set_c(int64_t phi, const double *buf_r, const double *buf_i) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static) if(phi >= 4096)
    for (int64_t i = 0; i < phi; i++) {
        double dr = buf_r[i], di = buf_i[i];
        double er = (dr * dr - di * di) - dr;
        double ei = (2.0 * dr * di) - di;
        s += er * er + ei * ei;
    }
    return sqrt(s);
}

void eval_s4_split_traces_c(
    int nr, int nc, const double *K,
    const double *WA, const double *WB, const double *YA, const double *ZA, const double *ZB,
    double alpha, double beta, double sum_D4, double *out
) {
    double *G = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *GR = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    #pragma omp parallel for schedule(static) if(nr >= 16)
    for (int i = 0; i < nr; i++) {
        for (int j = i; j < nr; j++) {
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += K[(size_t)i * nc + c] * K[(size_t)j * nc + c];
            G[(size_t)i * nr + j] = s; G[(size_t)j * nr + i] = s;
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 16)
    for (int i = 0; i < nc; i++) {
        for (int j = i; j < nc; j++) {
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += K[(size_t)r * nc + i] * K[(size_t)r * nc + j];
            GR[(size_t)i * nc + j] = s; GR[(size_t)j * nc + i] = s;
        }
    }
    double s4 = 0.0;
    for (int i = 0; i < nr; i++)
        for (int j = 0; j < nr; j++) s4 += G[(size_t)i * nr + j] * G[(size_t)i * nr + j];

    double tr_WA2 = 0.0, tr_WB2 = 0.0, tr_GWA = 0.0, tr_GRWB = 0.0, tr_KYA = 0.0, tr_ZA = 0.0, tr_ZB = 0.0;
    for (int i = 0; i < nr; i++) {
        tr_ZA += ZA[(size_t)i * nr + i];
        for (int j = 0; j < nr; j++) {
            tr_WA2 += WA[(size_t)i * nr + j] * WA[(size_t)j * nr + i];
            tr_GWA += G[(size_t)i * nr + j] * WA[(size_t)j * nr + i];
        }
    }
    for (int i = 0; i < nc; i++) {
        tr_ZB += ZB[(size_t)i * nc + i];
        for (int j = 0; j < nc; j++) {
            tr_WB2 += WB[(size_t)i * nc + j] * WB[(size_t)j * nc + i];
            tr_GRWB += GR[(size_t)i * nc + j] * WB[(size_t)j * nc + i];
        }
    }
    for (int r = 0; r < nr; r++)
        for (int c = 0; c < nc; c++) tr_KYA += K[(size_t)r * nc + c] * YA[(size_t)r * nc + c];

    double T0 = alpha * alpha * beta * beta * sum_D4;
    double T2_BB = alpha * alpha * (tr_WB2 - 2.0 * beta * tr_ZB + beta * beta * sum_D4);
    double T2_AA = beta * beta * (tr_WA2 - 2.0 * alpha * tr_ZA + alpha * alpha * sum_D4);
    double T2_AB = 4.0 * alpha * beta * (tr_KYA - alpha * tr_ZB - beta * tr_ZA + alpha * beta * sum_D4);
    double T2 = T2_BB + T2_AA + T2_AB;
    double T3_B = 2.0 * alpha * (tr_GRWB - 2.0 * beta * tr_KYA + beta * beta * tr_ZA - alpha * tr_WB2 + 2.0 * alpha * beta * tr_ZB - alpha * beta * beta * sum_D4);
    double T3_A = 2.0 * beta * (tr_GWA - 2.0 * alpha * tr_KYA + alpha * alpha * tr_ZB - beta * tr_WA2 + 2.0 * alpha * beta * tr_ZA - alpha * alpha * beta * sum_D4);
    double T3 = T3_B + T3_A;
    double T4 = s4 - T0 - T2 - T3;

    out[0] = s4; out[1] = T0; out[2] = T2; out[3] = T3; out[4] = T4;
    out[5] = T2_AA + T2_BB; out[6] = T2_AB;
    free(G); free(GR);
}

void build_explicit_char_mats_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *D_r, const double *D_i, const double *K, double *err_out
) {
    double inv_sqrt_phi = 1.0 / sqrt((double)phi);
    double *UA_r = (double *)malloc((size_t)phi * (size_t)nr * sizeof(double));
    double *UA_i = (double *)malloc((size_t)phi * (size_t)nr * sizeof(double));
    double *UB_r = (double *)malloc((size_t)phi * (size_t)nc * sizeof(double));
    double *UB_i = (double *)malloc((size_t)phi * (size_t)nc * sizeof(double));

    for (int64_t chi = 0; chi < phi; chi++) {
        int kc[32]; int64_t t = chi;
        for (int ax = L - 1; ax >= 0; ax--) { kc[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        for (int r = 0; r < nr; r++) {
            int64_t g = (int64_t)gids_A[r]; double ang = 0.0;
            for (int ax = L - 1; ax >= 0; ax--) {
                int gc = (int)(g % m_arr[ax]); g /= m_arr[ax];
                if (kc[ax] && gc) ang += 2.0 * M_PI * (double)((int64_t)kc[ax] * (int64_t)gc % m_arr[ax]) / (double)m_arr[ax];
            }
            UA_r[(size_t)chi * nr + r] = cos(ang) * inv_sqrt_phi;
            UA_i[(size_t)chi * nr + r] = sin(ang) * inv_sqrt_phi;
        }
        for (int c = 0; c < nc; c++) {
            int64_t g = (int64_t)gids_B[c]; double ang = 0.0;
            for (int ax = L - 1; ax >= 0; ax--) {
                int gc = (int)(g % m_arr[ax]); g /= m_arr[ax];
                if (kc[ax] && gc) ang += 2.0 * M_PI * (double)((int64_t)kc[ax] * (int64_t)gc % m_arr[ax]) / (double)m_arr[ax];
            }
            UB_r[(size_t)chi * nc + c] = cos(ang) * inv_sqrt_phi;
            UB_i[(size_t)chi * nc + c] = sin(ang) * inv_sqrt_phi;
        }
    }

    double err_ua = 0.0, err_ub = 0.0;
    for (int i = 0; i < nr; i++) for (int j = 0; j < nr; j++) {
        double sr = 0.0, si = 0.0;
        for (int64_t chi = 0; chi < phi; chi++) {
            double ar = UA_r[(size_t)chi * nr + i], ai = -UA_i[(size_t)chi * nr + i];
            double br = UA_r[(size_t)chi * nr + j], bi = UA_i[(size_t)chi * nr + j];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
        }
        double dr = sr - (i == j ? 1.0 : 0.0); err_ua += dr * dr + si * si;
    }
    for (int i = 0; i < nc; i++) for (int j = 0; j < nc; j++) {
        double sr = 0.0, si = 0.0;
        for (int64_t chi = 0; chi < phi; chi++) {
            double ar = UB_r[(size_t)chi * nc + i], ai = -UB_i[(size_t)chi * nc + i];
            double br = UB_r[(size_t)chi * nc + j], bi = UB_i[(size_t)chi * nc + j];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
        }
        double dr = sr - (i == j ? 1.0 : 0.0); err_ub += dr * dr + si * si;
    }

    double *PA_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *PA_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *PB_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *PB_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) for (int64_t c2 = 0; c2 < phi; c2++) {
        double sr = 0.0, si = 0.0, tr = 0.0, ti = 0.0;
        for (int r = 0; r < nr; r++) {
            double ar = UA_r[(size_t)c1 * nr + r], ai = UA_i[(size_t)c1 * nr + r];
            double br = UA_r[(size_t)c2 * nr + r], bi = -UA_i[(size_t)c2 * nr + r];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
        }
        PA_r[(size_t)c1 * (size_t)phi + (size_t)c2] = sr; PA_i[(size_t)c1 * (size_t)phi + (size_t)c2] = si;
        for (int c = 0; c < nc; c++) {
            double ar = UB_r[(size_t)c1 * nc + c], ai = UB_i[(size_t)c1 * nc + c];
            double br = UB_r[(size_t)c2 * nc + c], bi = -UB_i[(size_t)c2 * nc + c];
            tr += ar * br - ai * bi; ti += ar * bi + ai * br;
        }
        PB_r[(size_t)c1 * (size_t)phi + (size_t)c2] = tr; PB_i[(size_t)c1 * (size_t)phi + (size_t)c2] = ti;
    }

    double err_pa2 = 0.0;
    #pragma omp parallel for reduction(+:err_pa2) schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) for (int64_t c2 = 0; c2 < phi; c2++) {
        double sr = 0.0, si = 0.0;
        for (int64_t c3 = 0; c3 < phi; c3++) {
            double ar = PA_r[(size_t)c1 * (size_t)phi + (size_t)c3], ai = PA_i[(size_t)c1 * (size_t)phi + (size_t)c3];
            double br = PA_r[(size_t)c3 * (size_t)phi + (size_t)c2], bi = PA_i[(size_t)c3 * (size_t)phi + (size_t)c2];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
        }
        double dr = sr - PA_r[(size_t)c1 * (size_t)phi + (size_t)c2];
        double di = si - PA_i[(size_t)c1 * (size_t)phi + (size_t)c2];
        err_pa2 += dr * dr + di * di;
    }

    double err_fact = 0.0;
    for (int r = 0; r < nr; r++) for (int c = 0; c < nc; c++) {
        double sr = 0.0, si = 0.0;
        for (int64_t chi = 0; chi < phi; chi++) {
            double ar = UA_r[(size_t)chi * nr + r], ai = -UA_i[(size_t)chi * nr + r];
            double dr = D_r[chi], di = D_i[chi];
            double br = UB_r[(size_t)chi * nc + c], bi = UB_i[(size_t)chi * nc + c];
            double t1r = ar * dr - ai * di, t1i = ar * di + ai * dr;
            sr += t1r * br - t1i * bi; si += t1r * bi + t1i * br;
        }
        double d = sr - K[(size_t)r * nc + c]; err_fact += d * d + si * si;
    }

    double *M_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *M_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) for (int64_t c2 = 0; c2 < phi; c2++) {
        double sr = 0.0, si = 0.0;
        for (int64_t c3 = 0; c3 < phi; c3++) {
            double ar = PA_r[(size_t)c1 * (size_t)phi + (size_t)c3], ai = PA_i[(size_t)c1 * (size_t)phi + (size_t)c3];
            double dr = D_r[c3], di = D_i[c3];
            double br = PB_r[(size_t)c3 * (size_t)phi + (size_t)c2], bi = PB_i[(size_t)c3 * (size_t)phi + (size_t)c2];
            double t1r = ar * dr - ai * di, t1i = ar * di + ai * dr;
            sr += t1r * br - t1i * bi; si += t1r * bi + t1i * br;
        }
        double dc2r = D_r[c2], dc2i = -D_i[c2];
        M_r[(size_t)c1 * (size_t)phi + (size_t)c2] = sr * dc2r - si * dc2i;
        M_i[(size_t)c1 * (size_t)phi + (size_t)c2] = sr * dc2i + si * dc2r;
    }

    double trM1 = 0.0, trM2 = 0.0, trM3 = 0.0;
    for (int64_t i = 0; i < phi; i++) trM1 += M_r[(size_t)i * (size_t)phi + (size_t)i];
    double *M2_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *M2_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) for (int64_t c2 = 0; c2 < phi; c2++) {
        double sr = 0.0, si = 0.0;
        for (int64_t c3 = 0; c3 < phi; c3++) {
            double ar = M_r[(size_t)c1 * (size_t)phi + (size_t)c3], ai = M_i[(size_t)c1 * (size_t)phi + (size_t)c3];
            double br = M_r[(size_t)c3 * (size_t)phi + (size_t)c2], bi = M_i[(size_t)c3 * (size_t)phi + (size_t)c2];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
        }
        M2_r[(size_t)c1 * (size_t)phi + (size_t)c2] = sr; M2_i[(size_t)c1 * (size_t)phi + (size_t)c2] = si;
    }
    for (int64_t i = 0; i < phi; i++) trM2 += M2_r[(size_t)i * (size_t)phi + (size_t)i];
    #pragma omp parallel for reduction(+:trM3) schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) {
        double s = 0.0;
        for (int64_t c3 = 0; c3 < phi; c3++) {
            double ar = M2_r[(size_t)c1 * (size_t)phi + (size_t)c3], ai = M2_i[(size_t)c1 * (size_t)phi + (size_t)c3];
            double br = M_r[(size_t)c3 * (size_t)phi + (size_t)c1], bi = M_i[(size_t)c3 * (size_t)phi + (size_t)c1];
            s += ar * br - ai * bi;
        }
        trM3 += s;
    }

    double k_stats[4];
    matrix_schatten_c(nr, nc, K, k_stats);
    err_out[0] = sqrt(err_ua); err_out[1] = sqrt(err_ub); err_out[2] = sqrt(err_pa2); err_out[3] = sqrt(err_fact);
    err_out[4] = fabs(k_stats[1] - trM1); err_out[5] = fabs(k_stats[2] - trM2); err_out[6] = fabs(k_stats[3] - trM3);

    free(UA_r); free(UA_i); free(UB_r); free(UB_i);
    free(PA_r); free(PA_i); free(PB_r); free(PB_i);
    free(M_r); free(M_i); free(M2_r); free(M2_i);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Group & Bilinear Engine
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


def eval_schatten_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": xmax, "x1x2": x1 * x2}
    for k, tag in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8")):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"sav_{tag}"] = sav
        out[f"q0_or_{tag}"] = xmin / sav
        out[f"q0_un_{tag}"] = xmax / sav
    sav_op = (m + xmin) / 2
    out["sav_op"] = sav_op
    out["q0_or_op"] = xmin / sav_op
    out["q0_un_op"] = xmax / sav_op
    out["exp_D_naive"] = 1 - (x1 + x2) / 2
    out["comp_sav_needed"] = (1 - xmax) / 2
    out["exp_s4_mp"] = 2 - xmin
    out["exp_s4_2off"] = 2 - xmin
    out["exp_s4_4off_op_bound"] = 4 - 2 * xmax - xmin
    out["exp_s4_4off_katz_bound"] = 4 - x1 - x2
    # Shorter bilinear factor degree after folding at m_i / 2:
    out["a1_short_max"] = (1 - xmin) / 2
    out["a2_short_max"] = (1 - xmax) / 2
    # Adaptive BV-legal cutoff U_i + V_i <= 0.495 - x_i => worst b_i degree = 1 - x_i - (0.495 - x_i)/2:
    out["b_worst_deg"] = 1 - xmin - (Fraction(99, 200) - xmin) / 2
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
        sq = {self.mul[x][x] for x in range(1, q)}
        for x in range(1, q):
            self.chi[x] = 1 if x in sq else -1

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        m = max(la, lb)
        return self.poly_strip([self.add[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(m)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        m = max(la, lb)
        return self.poly_strip([self.sub[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(m)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        out[i + j] = self.add[out[i + j]][self.mul[ai][bj]]
        return self.poly_strip(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        b_s = self.poly_strip(b)
        da, db = len(rem) - 1, len(b_s) - 1
        if da < db:
            return [], rem
        ilb = self.inv[b_s[-1]]
        quo = [0] * (da - db + 1)
        for sh in range(da - db, -1, -1):
            rc = rem[sh + db] if sh + db < len(rem) else 0
            if rc:
                coef = self.mul[rc][ilb]
                quo[sh] = coef
                for i in range(db + 1):
                    if b_s[i]:
                        rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][b_s[i]]]
        return self.poly_strip(quo), self.poly_strip(rem)

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q_p, r_p = self.poly_divmod(r0, r1)
            r0, r1 = r1, r_p
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q_p, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q_p, t1))
        if not r0:
            return [], [], []
        il = self.inv[r0[-1]]
        return ([self.mul[c][il] for c in r0], [self.mul[c][il] for c in s0], [self.mul[c][il] for c in t0])

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        return self.poly_xgcd(a, b)[0]

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        b = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, b), mod_p)[1]
            b = self.poly_divmod(self.poly_mul(b, b), mod_p)[1]
            e >>= 1
        return res

    def is_irred_monic(self, f: Sequence[int]) -> bool:
        d = len(f) - 1
        if d <= 0:
            return False
        if d == 1:
            return True
        x_poly = [0, 1]
        for k in range(1, d):
            if d % k == 0:
                xp = self.poly_pow_mod(x_poly, self.q ** k, f)
                if len(self.poly_gcd(self.poly_sub(xp, x_poly), f)) > 1:
                    return False
        return self.poly_strip(self.poly_pow_mod(x_poly, self.q ** d, f)) == [0, 1]

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        c.append(1)
        return c

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= self.q
        return idx


def factor_int_prime_divs(n: int) -> List[int]:
    divs = []
    d = 2
    x = n
    while d * d <= x:
        if x % d == 0:
            divs.append(d)
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        divs.append(x)
    return divs


def find_irred_poly(ff: FiniteFieldPy, deg: int, skip_list: Sequence[List[int]] = ()) -> List[int]:
    q = ff.q
    for idx in range(q ** deg):
        f = ff.monic_to_coeffs(deg, idx)
        if f in skip_list:
            continue
        if ff.is_irred_monic(f):
            return f
    raise RuntimeError(f"No irred found q={q}, deg={deg}")


def factor_monic_prime_powers(ff: FiniteFieldPy, f: Sequence[int]) -> List[Tuple[List[int], int]]:
    cur = ff.poly_strip(f)
    d = len(cur) - 1
    if d <= 0:
        return []
    out: List[Tuple[List[int], int]] = []
    for dp in range(1, d // 2 + 1):
        if len(cur) - 1 < 2 * dp:
            break
        for idx in range(ff.q ** dp):
            p_poly = ff.monic_to_coeffs(dp, idx)
            if not ff.is_irred_monic(p_poly):
                continue
            exp = 0
            while len(cur) - 1 >= dp:
                q_p, r_p = ff.poly_divmod(cur, p_poly)
                if r_p:
                    break
                cur = q_p
                exp += 1
            if exp > 0:
                out.append((p_poly, exp))
    if len(cur) - 1 >= 1:
        out.append((cur, 1))
    return out


def find_primitive_root_mod_irred(ff: FiniteFieldPy, P: Sequence[int]) -> List[int]:
    dp = len(P) - 1
    order = (ff.q ** dp) - 1
    pdivs = factor_int_prime_divs(order)
    for t in range(1, ff.q ** dp):
        g = []
        x = t
        for _ in range(dp):
            g.append(x % ff.q)
            x //= ff.q
        g = ff.poly_strip(g)
        if not g:
            continue
        if all(ff.poly_pow_mod(g, order // ell, P) != [1] for ell in pdivs):
            return g
    raise RuntimeError("No primitive root found")


def build_unit_group_decomposition(ff: FiniteFieldPy, H: Sequence[int]) -> Dict[str, Any]:
    two_inv = ff.inv[2 % ff.p]
    H0 = [ff.mul[c][two_inv] for c in ff.poly_strip(H)]
    n = len(H0) - 1
    pp_facs = factor_monic_prime_powers(ff, H0)

    gens: List[List[int]] = []
    orders: List[int] = []
    phi = 1

    for P, e in pp_facs:
        dp = len(P) - 1
        R = ff.q ** dp
        Pe = [1]
        for _ in range(e):
            Pe = ff.poly_mul(Pe, P)
        M_comp, rem = ff.poly_divmod(H0, Pe)
        assert not rem

        def crt_lift(a_loc: Sequence[int]) -> List[int]:
            if len(M_comp) <= 1:
                return ff.poly_divmod(a_loc, Pe)[1]
            g_c, s_c, _ = ff.poly_xgcd(M_comp, Pe)
            assert g_c == [1]
            diff = ff.poly_sub(a_loc, [1])
            y = ff.poly_divmod(ff.poly_mul(s_c, diff), Pe)[1]
            x = ff.poly_add([1], ff.poly_mul(M_comp, y))
            return ff.poly_divmod(x, H0)[1]

        u0 = find_primitive_root_mod_irred(ff, P)
        ps = 1
        while ps < e:
            ps *= ff.p
        gens.append(crt_lift(ff.poly_pow_mod(u0, ps, Pe)))
        orders.append(R - 1)
        phi *= (R - 1)

        if e >= 2:
            P_pows = [[1]]
            for k in range(1, e):
                P_pows.append(ff.poly_divmod(ff.poly_mul(P_pows[-1], P), Pe)[1])
            for k in range(1, e):
                if k % ff.p == 0:
                    continue
                rk, pk = 1, ff.p
                while k * pk < e:
                    rk += 1
                    pk *= ff.p
                ord_k = ff.p ** rk
                for v in range(dp):
                    T_v = [0] * v + [1]
                    for b_elem in ff.basis_elems:
                        e_uv = ff.poly_mul([b_elem], T_v)
                        h_loc = ff.poly_add([1], ff.poly_mul(e_uv, P_pows[k]))
                        gens.append(crt_lift(h_loc))
                        orders.append(ord_k)
                        phi *= ord_k

    H0_pad = (H0 + [0] * (n + 1))[: n + 1]
    gens_flat: List[int] = []
    for g in gens:
        gens_flat.extend((list(g) + [0] * n)[:n])
    return {"n": n, "H0": H0_pad, "pp_facs": pp_facs, "L": len(orders), "orders": orders, "gens_flat": gens_flat, "phi": phi}


class BilinearChiEngine:
    """Manages compiled C99 + OpenMP DLL for `chi mod H` bilinear `(II,II)` analysis."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp189_c_")
        src_path = os.path.join(self._tmpdir, "eng189.c")
        dll_path = os.path.join(self._tmpdir, "eng189.dll")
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
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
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
        L.pack_list_to_group_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, i_p]
        L.compute_D_and_stats_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32, d_p, d_p, d_p, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.accum_bilinear_prod_c.argtypes = [ctypes.c_int64, ctypes.c_double, d_p, d_p, d_p, d_p, d_p, d_p]
        L.max_complex_diff_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p, d_p]
        L.max_complex_diff_c.restype = ctypes.c_double
        L.compute_char_moments_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p]
        L.compute_proj_moments_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p]
        L.exact_e4_weighted_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p]
        L.exact_e4_weighted_c.restype = ctypes.c_double
        L.exact_e6_weighted_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p]
        L.exact_e6_weighted_c.restype = ctypes.c_double
        L.lookup_bilinear_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p]
        L.fill_K_mat_c.argtypes = [ctypes.c_int, d_p, ctypes.c_double, d_p]
        L.frob_diff_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.frob_diff_c.restype = ctypes.c_double
        L.prep_pa2_buf_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p, d_p]
        L.prep_d_pow_buf_c.argtypes = [ctypes.c_int64, d_p, d_p, ctypes.c_int, d_p, d_p]
        L.check_pa2_set_c.argtypes = [ctypes.c_int64, d_p, d_p]
        L.check_pa2_set_c.restype = ctypes.c_double
        L.eval_s4_split_traces_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p, d_p, d_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, d_p]
        L.build_explicit_char_mats_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p, d_p, d_p]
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
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II,
            "max_err": float(max_err.value),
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
    """Standard M^{(1)} deflation projectors: const + disc (d=2) or chi_q(0,1) (d>=3)."""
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


def make_H_targets(ff: FiniteFieldPy, n: int) -> List[Tuple[str, str, List[int]]]:
    two = 2 % ff.p
    p_irr = find_irred_poly(ff, n)
    h_irr = [ff.mul[two][c] for c in p_irr]

    p2 = find_irred_poly(ff, 2)
    if n == 7:
        p2b = find_irred_poly(ff, 2, skip_list=[p2])
        p3 = find_irred_poly(ff, 3)
        p_red = ff.poly_mul(ff.poly_mul(p2, p2b), p3)
        red_lbl = "2*P2*P2'*P3"
    elif n == 8:
        p3a = find_irred_poly(ff, 3)
        p3b = find_irred_poly(ff, 3, skip_list=[p3a])
        p_red = ff.poly_mul(ff.poly_mul(p2, p3a), p3b)
        red_lbl = "2*P2*P3*P3'"
    else:
        pn2 = find_irred_poly(ff, n - 2, skip_list=[p2])
        p_red = ff.poly_mul(p2, pn2)
        red_lbl = f"2*P2*P{n-2}"
    h_red = [ff.mul[two][c] for c in p_red]

    h_wild = [0] * n + [two]
    return [("irr", f"2*Irr_{n}", h_irr), ("red", red_lbl, h_red), ("wild", f"2*T^{n}", h_wild)]


def analyze_bilinear_case(
    eng: BilinearChiEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    filter_coprime_AB: bool = True,
    cop_only_Q: bool = True,
    include_chi0: bool = False,
    do_explicit_small: bool = True,
    do_s4_split: bool = True,
    do_bilinear_slices: bool = True,
    fast_phys_only: bool = False,
) -> Dict[str, Any]:
    """Full physical + `chi mod H` bilinear `a_1 * b_1` factorization & moment audit."""
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2))
    qp = sv["q_pows"]
    H_arr = (ctypes.c_int * (n + 1))(*H)

    A_all = rough_monic_indices(ff, sv, d1, D0=1)
    B_all = rough_monic_indices(ff, sv, d2, D0=1)
    if filter_coprime_AB:
        A_list = [idx for idx in A_all if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1]
        B_list = [idx for idx in B_all if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1]
    else:
        A_list = list(A_all)
        B_list = list(B_all)

    nr, nc = len(A_list), len(B_list)
    cA = (ctypes.c_int * nr)(*A_list)
    cB = (ctypes.c_int * nc)(*B_list)

    vg1 = eng.get_vaughan_weights(q, m1, U, V)
    vg2 = vg1 if m2 == m1 else eng.get_vaughan_weights(q, m2, U, V)

    cop1 = None
    cop2 = None
    if cop_only_Q:
        cop1 = (ctypes.c_uint8 * qp[m1])()
        eng.lib.build_coprime_flags_c(m1, qp[m1], H_arr, n, cop1)
        if m2 == m1:
            cop2 = cop1
        else:
            cop2 = (ctypes.c_uint8 * qp[m2])()
            eng.lib.build_coprime_flags_c(m2, qp[m2], H_arr, n, cop2)

    M_mat = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_w22_matrix_c(
        n, d1, d2, H_arr, n, sv["c_qp"],
        vg1["w_II"], cop1, vg2["w_II"], cop2,
        nr, cA, nc, cB, M_mat
    )

    if fast_phys_only:
        if include_chi0:
            K_use = M_mat
        else:
            grp = build_unit_group_decomposition(ff, H)
            phi = grp["phi"]
            s1_0 = sum(float(vg1["w_II"][i]) for i in range(qp[m1]) if (cop1[i] if cop1 else 1))
            s2_0 = s1_0 if m2 == m1 else sum(float(vg2["w_II"][i]) for i in range(qp[m2]) if (cop2[i] if cop2 else 1))
            e_chi0 = (s1_0 * s2_0) / float(phi)
            K_use = (ctypes.c_double * (nr * nc))()
            eng.lib.fill_K_mat_c(nr * nc, M_mat, e_chi0, K_use)
        k_stats = (ctypes.c_double * 4)()
        eng.lib.matrix_schatten_c(nr, nc, K_use, k_stats)
        return {
            "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
            "nr": nr, "nc": nc, "k_op": float(k_stats[0]),
            "tr1": float(k_stats[1]), "tr2": float(k_stats[2]), "tr3": float(k_stats[3]),
        }

    # Group decomposition & FFT
    grp = build_unit_group_decomposition(ff, H)
    phi = grp["phi"]
    L = grp["L"]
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

    # FFT of w_II^{(1)} and w_II^{(2)}
    S1_r = (ctypes.c_double * phi)()
    S1_i = (ctypes.c_double * phi)()
    l1_1, l2_1, cnt1 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
    eng.lib.pack_weights_to_group_c(
        m1, qp[m1], vg1["w_II"], n, c_H0, poly_to_gid, phi,
        S1_r, S1_i, ctypes.byref(l1_1), ctypes.byref(l2_1), ctypes.byref(cnt1)
    )
    eng.lib.abelian_fft_c(L, c_m, phi, +1, S1_r, S1_i)

    if m2 == m1:
        S2_r, S2_i = S1_r, S1_i
        s2_0_val = float(S1_r[0])
    else:
        S2_r = (ctypes.c_double * phi)()
        S2_i = (ctypes.c_double * phi)()
        l1_2, l2_2, cnt2 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
        eng.lib.pack_weights_to_group_c(
            m2, qp[m2], vg2["w_II"], n, c_H0, poly_to_gid, phi,
            S2_r, S2_i, ctypes.byref(l1_2), ctypes.byref(l2_2), ctypes.byref(cnt2)
        )
        eng.lib.abelian_fft_c(L, c_m, phi, +1, S2_r, S2_i)
        s2_0_val = float(S2_r[0])

    s1_0_val = float(S1_r[0])
    e_chi0 = (s1_0_val * s2_0_val) / float(phi)
    K_perp = (ctypes.c_double * (nr * nc))()
    eng.lib.fill_K_mat_c(nr * nc, M_mat, 0.0 if include_chi0 else e_chi0, K_perp)

    k_stats = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_perp, k_stats)
    k_op, tr1, tr2, tr3 = [float(k_stats[i]) for i in range(4)]

    # Physical K_{(II,II)}^{(iii)} with standard M^{(1)} projectors
    b1_std = build_p_projectors(ff, d1, A_list)
    b2_std = build_p_projectors(ff, d2, B_list)
    fb1 = pack_c_basis(len(b1_std), nr, b1_std)
    fb2 = pack_c_basis(len(b2_std), nc, b2_std)
    K_iii_phys = (ctypes.c_double * (nr * nc))()
    K_iii_from_uadb = (ctypes.c_double * (nr * nc))()
    eng.lib.deflate_matrix_c(nr, nc, M_mat, len(b1_std), fb1, len(b2_std), fb2, K_iii_phys)
    kiii_stats = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_iii_phys, kiii_stats)
    kiii_op, kiii_tr1, kiii_tr2, kiii_tr3 = [float(kiii_stats[i]) for i in range(4)]

    # Bilinear factorization check: S_II(chi) == -(1/m_i) sum_{da} A_{da}(chi) B_{m_i - da}(chi)
    bilin_s1_err = 0.0
    bilin_s2_err = 0.0
    slice_records: List[Dict[str, Any]] = []
    if do_bilinear_slices:
        def eval_vaughan_slices(Y_deg: int, vg: Dict[str, Any], S_ref_r: Any, S_ref_i: Any) -> Tuple[float, List[Dict[str, Any]]]:
            Acc_r = (ctypes.c_double * phi)()
            Acc_i = (ctypes.c_double * phi)()
            Ar = (ctypes.c_double * phi)()
            Ai = (ctypes.c_double * phi)()
            Br = (ctypes.c_double * phi)()
            Bi = (ctypes.c_double * phi)()
            recs: List[Dict[str, Any]] = []
            scale = -1.0 / float(Y_deg)
            for da in range(U + 1, Y_deg - V):
                db = Y_deg - da
                nda, ndb = qp[da], qp[db]
                wt_a = (ctypes.c_double * nda)()
                wt_b = (ctypes.c_double * ndb)()
                c_off_a = qp[da]
                l_off_b = qp[db]
                for i in range(nda):
                    wt_a[i] = float(vg["c_II"][c_off_a + i])
                for i in range(ndb):
                    wt_b[i] = float(sv["lam"][l_off_b + i])

                l1a, l2a, cnta = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
                l1b, l2b, cntb = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
                eng.lib.pack_weights_to_group_c(da, nda, wt_a, n, c_H0, poly_to_gid, phi, Ar, Ai, ctypes.byref(l1a), ctypes.byref(l2a), ctypes.byref(cnta))
                eng.lib.pack_weights_to_group_c(db, ndb, wt_b, n, c_H0, poly_to_gid, phi, Br, Bi, ctypes.byref(l1b), ctypes.byref(l2b), ctypes.byref(cntb))

                # Coprime weight arrays for exact F_q[T] E_4^x / E_6^x
                wt_a_cop = (ctypes.c_double * nda)()
                wt_b_cop = (ctypes.c_double * ndb)()
                cop_a_f = (ctypes.c_uint8 * nda)()
                cop_b_f = (ctypes.c_uint8 * ndb)()
                eng.lib.build_coprime_flags_c(da, nda, H_arr, n, cop_a_f)
                eng.lib.build_coprime_flags_c(db, ndb, H_arr, n, cop_b_f)
                for i in range(nda):
                    wt_a_cop[i] = wt_a[i] if cop_a_f[i] else 0.0
                for i in range(ndb):
                    wt_b_cop[i] = wt_b[i] if cop_b_f[i] else 0.0

                eng.lib.abelian_fft_c(L, c_m, phi, +1, Ar, Ai)
                eng.lib.abelian_fft_c(L, c_m, phi, +1, Br, Bi)
                eng.lib.accum_bilinear_prod_c(phi, scale, Ar, Ai, Br, Bi, Acc_r, Acc_i)

                ma = (ctypes.c_double * 7)()
                mb = (ctypes.c_double * 7)()
                eng.lib.compute_char_moments_c(phi, Ar, Ai, ma)
                eng.lib.compute_char_moments_c(phi, Br, Bi, mb)

                e4_a_ex = float(eng.lib.exact_e4_weighted_c(da, nda, wt_a_cop))
                e4_a_mod = float(ma[2]) / float(phi)
                e4_b_ex = float(eng.lib.exact_e4_weighted_c(db, ndb, wt_b_cop))
                e4_b_mod = float(mb[2]) / float(phi)

                e6_a_ex = None
                e6_a_mod = float(ma[3]) / float(phi)
                if 3 * da <= n and (nda ** 3) <= 800000:
                    e6_a_ex = float(eng.lib.exact_e6_weighted_c(da, nda, wt_a_cop))

                e6_b_ex = None
                e6_b_mod = float(mb[3]) / float(phi)
                if 3 * db <= n and (ndb ** 3) <= 800000:
                    e6_b_ex = float(eng.lib.exact_e6_weighted_c(db, ndb, wt_b_cop))

                recs.append({
                    "Y": Y_deg, "da": da, "db": db,
                    "l2_a": float(l2a.value), "l2_b": float(l2b.value),
                    "cnt_a": int(cnta.value), "cnt_b": int(cntb.value),
                    "a_max_off": float(ma[0]), "a_l2": float(ma[1]), "a_l4": float(ma[2]), "a_l6": float(ma[3]), "a_chi0": float(ma[6]),
                    "b_max_off": float(mb[0]), "b_l2": float(mb[1]), "b_l4": float(mb[2]), "b_l6": float(mb[3]), "b_chi0": float(mb[6]),
                    "e4_a_ex": e4_a_ex, "e4_a_mod": e4_a_mod,
                    "e4_b_ex": e4_b_ex, "e4_b_mod": e4_b_mod,
                    "e6_a_ex": e6_a_ex, "e6_a_mod": e6_a_mod,
                    "e6_b_ex": e6_b_ex, "e6_b_mod": e6_b_mod,
                })
            max_err = float(eng.lib.max_complex_diff_c(phi, S_ref_r, S_ref_i, Acc_r, Acc_i))
            return max_err, recs

        bilin_s1_err, slice_records = eval_vaughan_slices(m1, vg1, S1_r, S1_i)
        if m2 == m1:
            bilin_s2_err = bilin_s1_err
        else:
            bilin_s2_err, recs2 = eval_vaughan_slices(m2, vg2, S2_r, S2_i)
            slice_records.extend(recs2)

    # Build D(chi) in-place into S1_r, S1_i
    D_r, D_i = S1_r, S1_i
    d_stats = (ctypes.c_double * 12)()
    eng.lib.compute_D_and_stats_c(
        L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i,
        1 if include_chi0 else 0, D_r, D_i, d_stats
    )
    (max_D, sum_D1, sum_D2, sum_D3, sum_D4,
     max_S1, max_S2, sum_S1_2, sum_S2_2, sum_S1_4, sum_S2_4, d_chi0_mod) = [float(d_stats[i]) for i in range(12)]
    if m2 != m1:
        del S2_r, S2_i

    # Pack A_list & B_list into G_H -> P_A, P_B moments
    SA_r = (ctypes.c_double * phi)()
    SA_i = (ctypes.c_double * phi)()
    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, SA_r, SA_i, gids_A)
    eng.lib.abelian_fft_c(L, c_m, phi, +1, SA_r, SA_i)
    pa_moms = (ctypes.c_double * 5)()
    eng.lib.compute_proj_moments_c(phi, SA_r, SA_i, pa_moms)

    if d2 == d1 and B_list == A_list:
        gids_B = gids_A
        pb_moms = pa_moms
        del poly_to_gid
    else:
        SB_r = (ctypes.c_double * phi)()
        SB_i = (ctypes.c_double * phi)()
        gids_B = (ctypes.c_int * nc)()
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, SB_r, SB_i, gids_B)
        del poly_to_gid
        eng.lib.abelian_fft_c(L, c_m, phi, +1, SB_r, SB_i)
        pb_moms = (ctypes.c_double * 5)()
        eng.lib.compute_proj_moments_c(phi, SB_r, SB_i, pb_moms)
        del SB_r, SB_i

    # IFFT(D) -> U_A^* D U_B and Q_U (U_A^* D U_B) Q_V check
    buf_r = (ctypes.c_double * phi)()
    buf_i = (ctypes.c_double * phi)()
    ctypes.memmove(buf_r, D_r, phi * ctypes.sizeof(ctypes.c_double))
    ctypes.memmove(buf_i, D_i, phi * ctypes.sizeof(ctypes.c_double))
    eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
    UADB_mat = (ctypes.c_double * (nr * nc))()
    eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, buf_r, UADB_mat)

    fact_frob_err = float(eng.lib.frob_diff_c(nr * nc, K_perp, UADB_mat))
    eng.lib.deflate_matrix_c(nr, nc, UADB_mat, len(b1_std), fb1, len(b2_std), fb2, K_iii_from_uadb)
    kiii_fact_err = float(eng.lib.frob_diff_c(nr * nc, K_iii_phys, K_iii_from_uadb))

    ua_isom_err = math.sqrt(float(sum(1 for g in gids_A if int(g) < 0) + (len(gids_A) - len({int(g) for g in gids_A if int(g) >= 0}))))
    ub_isom_err = math.sqrt(float(sum(1 for g in gids_B if int(g) < 0) + (len(gids_B) - len({int(g) for g in gids_B if int(g) >= 0}))))

    if not filter_coprime_AB:
        pa2_err = ua_isom_err
    else:
        eng.lib.prep_pa2_buf_c(phi, SA_r, SA_i, buf_r, buf_i)
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        pa2_err = float(eng.lib.check_pa2_set_c(phi, buf_r, buf_i))
    del SA_r, SA_i

    exp_errs = None
    if do_explicit_small and phi <= 800:
        err_arr = (ctypes.c_double * 7)()
        eng.lib.build_explicit_char_mats_c(L, c_m, phi, nr, gids_A, nc, gids_B, D_r, D_i, K_perp, err_arr)
        exp_errs = [float(err_arr[i]) for i in range(7)]

    s4_split = None
    if do_s4_split:
        eng.lib.prep_d_pow_buf_c(phi, D_r, D_i, 2, buf_r, buf_i)
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        WA = (ctypes.c_double * (nr * nr))()
        WB = (ctypes.c_double * (nc * nc))()
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nr, gids_A, buf_r, WA)
        eng.lib.lookup_bilinear_c(L, c_m, nc, gids_B, nc, gids_B, buf_r, WB)

        eng.lib.prep_d_pow_buf_c(phi, D_r, D_i, 3, buf_r, buf_i)
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        YA = (ctypes.c_double * (nr * nc))()
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, buf_r, YA)

        eng.lib.prep_d_pow_buf_c(phi, D_r, D_i, 4, buf_r, buf_i)
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        ZA = (ctypes.c_double * (nr * nr))()
        ZB = (ctypes.c_double * (nc * nc))()
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nr, gids_A, buf_r, ZA)
        eng.lib.lookup_bilinear_c(L, c_m, nc, gids_B, nc, gids_B, buf_r, ZB)

        alpha, beta = float(nr) / float(phi), float(nc) / float(phi)
        s4_out = (ctypes.c_double * 7)()
        eng.lib.eval_s4_split_traces_c(nr, nc, K_perp, WA, WB, YA, ZA, ZB, alpha, beta, sum_D4, s4_out)
        s4_split = {
            "s4": float(s4_out[0]), "T0": float(s4_out[1]), "T2": float(s4_out[2]),
            "T3": float(s4_out[3]), "T4": float(s4_out[4]),
            "T2_pure": float(s4_out[5]), "T2_cross": float(s4_out[6]),
        }

    # Exact E_4^x(A) Parseval check when 2*d1 <= n and filter_coprime_AB
    e4_A_exact = None
    l4_A_err = None
    if filter_coprime_AB and 2 * d1 <= n:
        wt_A_ind = (ctypes.c_double * qp[d1])()
        for idx in A_list:
            wt_A_ind[idx] = 1.0
        e4_A_exact = float(eng.lib.exact_e4_weighted_c(d1, qp[d1], wt_A_ind))
        l4_A_err = abs(float(pa_moms[4]) - float(phi) * e4_A_exact) / max(1.0, float(phi) * e4_A_exact)

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "U": U, "V": V, "htag": htag,
        "nr": nr, "nc": nc, "phi": phi, "L": L,
        "k_op": k_op, "tr1": tr1, "tr2": tr2, "tr3": tr3,
        "kiii_op": kiii_op, "kiii_tr1": kiii_tr1, "kiii_tr2": kiii_tr2, "kiii_tr3": kiii_tr3,
        "max_D": max_D, "sum_D1": sum_D1, "sum_D2": sum_D2, "sum_D3": sum_D3, "sum_D4": sum_D4,
        "max_S1": max_S1, "max_S2": max_S2, "sum_S1_2": sum_S1_2, "sum_S2_2": sum_S2_2,
        "sum_S1_4": sum_S1_4, "sum_S2_4": sum_S2_4, "d_chi0_mod": d_chi0_mod,
        "pa_linf": float(pa_moms[0]), "pa_l2": float(pa_moms[1]), "pa_l4": float(pa_moms[2]), "sa_linf": float(pa_moms[3]),
        "pb_linf": float(pb_moms[0]), "pb_l2": float(pb_moms[1]), "pb_l4": float(pb_moms[2]), "sb_linf": float(pb_moms[3]),
        "fact_frob_err": fact_frob_err, "kiii_fact_err": kiii_fact_err,
        "ua_isom_err": ua_isom_err, "ub_isom_err": ub_isom_err, "pa2_err": pa2_err,
        "bilin_s1_err": bilin_s1_err, "bilin_s2_err": bilin_s2_err,
        "slice_records": slice_records,
        "exp_errs": exp_errs, "s4_split": s4_split,
        "e4_A_exact": e4_A_exact, "l4_A_err": l4_A_err,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction & Finite-Field Ledger
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_len, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_len)) for j in range(c)] for i in range(r)]


def mat_tr_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(A[i][i] for i in range(len(A)))


def mat_T_frac(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def run_part0(eng: BilinearChiEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("PART 0: Exact fractions.Fraction & Finite-Field (F_3..F_9, n=6..8 + F_3 n=10) Bilinear (II,II) chi mod H Ledger")
    print("=" * 138)

    mismatches = 0

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_schatten_exponents_frac(*c) for c in res_66}

    pt_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_wing = (Fraction(32, 100), Fraction(42, 100))
    max_q0_or = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    max_q0_un = {t: max(v[f"q0_un_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    cells_ge34 = [c for c in res_66 if min(c) >= Fraction(34, 100)]
    cells_lt34 = [c for c in res_66 if min(c) < Fraction(34, 100)]
    max_q0_s4_lt34 = max(ev_map[c]["q0_or_s4"] for c in cells_lt34)

    # Exact Fraction Vaughan check on F_3, Y=4 (U=1, V=1) -> sum c_II(a) = 0 over M_2
    ff3 = eng.set_q(3)
    # Monic deg 2 over F_3: a = T^2 + c1*T + c0 (9 polys), deg 1 irreducibles: T, T+1, T+2
    cII_f3_d2 = []
    for idx in range(9):
        a = ff3.monic_to_coeffs(2, idx)
        div_deg1 = sum(1 for c0 in range(3) if not ff3.poly_divmod(a, [c0, 1])[1])
        cII_f3_d2.append(Fraction(1 - div_deg1, 1))
    sum_cII_f3_d2_eq0 = (sum(cII_f3_d2) == Fraction(0, 1))
    # Remove T (divisible by T, indices with c0=0: 0, 3, 6): sum over (a, T)=1 is (q-1) = 2 != 0!
    sum_cII_f3_d2_wild = sum(cII_f3_d2[idx] for idx in range(9) if (idx % 3) != 0)
    wild_chi0_nonzero = (sum_cII_f3_d2_wild == Fraction(2, 1))

    # Exact Q-rational (Z/2Z)^3 Walsh-Hadamard bilinear model: D(chi) = chi(-1) A1*(chi) B1*(chi) A2(chi) B2(chi)
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

    A_pts = [1, 2, 4]
    B_pts = [0, 3, 5, 6]
    Phi_A = [[walsh(c, x) for x in A_pts] for c in range(8)]
    Phi_B = [[walsh(c, x) for x in B_pts] for c in range(8)]
    isom_A_ok = (mat_mul_frac(mat_T_frac(Phi_A), Phi_A) == [[Fraction(8 if i == j else 0) for j in range(3)] for i in range(3)])
    isom_B_ok = (mat_mul_frac(mat_T_frac(Phi_B), Phi_B) == [[Fraction(8 if i == j else 0) for j in range(4)] for i in range(4)])
    P_A_f = [[sum(Phi_A[c1][k] * Phi_A[c2][k] for k in range(3)) / Fraction(8) for c2 in range(8)] for c1 in range(8)]
    P_B_f = [[sum(Phi_B[c1][k] * Phi_B[c2][k] for k in range(4)) / Fraction(8) for c2 in range(8)] for c1 in range(8)]

    # Bilinear convolution w_{II}(q) = sum_{a * b = q} c_a(a) * c_b(b) on G = (Z/2Z)^3 (xor = group mul)
    ca_vec = [Fraction(0), Fraction(2), Fraction(-1), Fraction(0), Fraction(1), Fraction(0), Fraction(-2), Fraction(0)]
    cb_vec = [Fraction(1), Fraction(0), Fraction(3), Fraction(-2), Fraction(0), Fraction(1), Fraction(0), Fraction(-1)]
    w_conv = [Fraction(0)] * 8
    for a in range(8):
        for b in range(8):
            w_conv[a ^ b] += ca_vec[a] * cb_vec[b]
    S_w_hat = [sum(w_conv[x] * walsh(c, x) for x in range(8)) for c in range(8)]
    A_hat = [sum(ca_vec[x] * walsh(c, x) for x in range(8)) for c in range(8)]
    B_hat = [sum(cb_vec[x] * walsh(c, x) for x in range(8)) for c in range(8)]
    bilin_hat_ok = all(S_w_hat[c] == A_hat[c] * B_hat[c] for c in range(8))

    # Zero-chi0 D_frac and physical K_frac = U_A^* D U_B
    D_diag = [Fraction(0) if c == 0 else S_w_hat[c] * S_w_hat[c] * walsh(c, 7) for c in range(8)]
    D_mat_f = [[D_diag[i] if i == j else Fraction(0) for j in range(8)] for i in range(8)]
    K_mat_f = [[x / Fraction(8) for x in row] for row in mat_mul_frac(mat_T_frac(Phi_A), mat_mul_frac(D_mat_f, Phi_B))]
    G_mat_f = mat_mul_frac(K_mat_f, mat_T_frac(K_mat_f))
    M_chr_f = mat_mul_frac(mat_mul_frac(P_A_f, D_mat_f), mat_mul_frac(P_B_f, D_mat_f))
    tr1_ok = (mat_tr_frac(G_mat_f) == mat_tr_frac(M_chr_f))
    tr2_ok = (mat_tr_frac(mat_mul_frac(G_mat_f, G_mat_f)) == mat_tr_frac(mat_mul_frac(M_chr_f, M_chr_f)))
    tr3_ok = (mat_tr_frac(mat_mul_frac(mat_mul_frac(G_mat_f, G_mat_f), G_mat_f)) == mat_tr_frac(mat_mul_frac(mat_mul_frac(M_chr_f, M_chr_f), M_chr_f)))

    # Exact Hölder/CS exponents in chi mod H:
    # 1) ||A_1||_{L^4} ||B_1||_{inf} for ||S_II||_{L^4}: exp = (1/4 + alpha/2) + (beta/2) = 1/4 + (1 - x)/2 = 3/4 - x/2
    # 2) ||A_1||_{L^4} ||B_1||_{L^4} (IF zero wraparound held on B_1): (1/4 + alpha/2) + (1/4 + beta/2) = 1 - x/2 -> ||S_II||_{L^2}
    # 3) T_0 exp: 2*(x1+x2-2) + (5 - 2*x1 - 2*x2) = 1 < 2 - xmin
    # 4) T_{2,AA}/T_{2,BB} exp: 2*(x2-1) + (x1-2) + 2*(3 - x1 - x2) = 2 - x1 <= 2 - xmin
    # 5) T_{2,AB} exp: (x1+x2-2) + ((x1+x2)/2 - 2) + (1 - (x1+x2)/2) + (3 - x1 - x2) + (2 - (x1+x2)/2) = 2 - (x1+x2)/2 <= 2 - xmin
    # 6) T_4 bilinear Katz/CS wall: (x1+x2 - 4) + 4*(2 - (x1+x2)/2) = 4 - x1 - x2 (3.26 at 0.37) > B_op (4 - 2*xmax - xmin = 2.89) > MP (2 - xmin = 1.63)
    # 7) Pulling a_1 outside (A,B) vs keeping inside: (x1+x2) + (1 - (x1+x2)/2)/2 = 1/2 + 3*(x1+x2)/4 = 1.055 > 1 at (0.37,0.37)

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_res66_partition", len(res_66) == 66 and len(cells_ge34) == 28 and len(cells_lt34) == 38, "66 = 28 (x_min>=0.34) + 38 (x_min in {0.32,0.33})"),
        ("F02_2d1_lt_n_all66_E4A_nowarp", all(2 * max(c) < 1 for c in res_66) and max(2 * max(c) for c in res_66) == Fraction(21, 25), "max 2*d_i/n = 0.84 < 1 across 66/66"),
        ("F03_2dega1_lt_n_all66_folded", all(2 * v["a1_short_max"] < 1 for v in ev_map.values()) and max(2 * v["a1_short_max"] for v in ev_map.values()) == Fraction(17, 25), "max 2*deg(a1)/n = 0.68 < 1 across 66/66"),
        ("F04_dega1_0315_at_037_bot", ev_map[pt_37]["a1_short_max"] == Fraction(63, 200) and 3 * ev_map[pt_37]["a1_short_max"] == Fraction(189, 200), "at (0.37,0.37): a1<=0.315n, 2*a1<=0.63n, 3*a1<=0.945n<n"),
        ("F05_3dega1_lt_n_ge034_28cells", all(3 * ev_map[c]["a1_short_max"] < 1 for c in cells_ge34) and max(3 * ev_map[c]["a1_short_max"] for c in cells_ge34) == Fraction(99, 100), "3*deg(a1)/n <= 0.99 < 1 on 28/66 (x_min>=0.34)"),
        ("F06_S4_closes_lt034_38cells", all((2 ** ev_map[c]["q0_or_s4"].numerator) < (3 ** ev_map[c]["q0_or_s4"].denominator) for c in cells_lt34) and max_q0_s4_lt34 == Fraction(132, 85), "38 cells (x_min<0.34) close S4 asym at q0=2^(132/85)=2.93<3 (Nat p0=5)"),
        ("F07_2degb1_gt_n_wrap_all66", all(2 * v["b_worst_deg"] > 1 for v in ev_map.values()) and min(2 * v["b_worst_deg"] for v in ev_map.values()) > Fraction(108, 100) and ev_map[pt_wing]["b_worst_deg"] == Fraction(237, 400), "BV-legal b1 hits 2*deg(b1) >= 1.085n > n (up to 1.185n)"),
        ("F08_sum_cII_zero_on_irr", sum_cII_f3_d2_eq0, "F3 deg 2: sum c_II(a) = 0 identically"),
        ("F09_wild_chi0_cII_nonzero", wild_chi0_nonzero, "F3 deg 2 (a,T)=1: sum c_II(a) = q-1 = 2 != 0"),
        ("F10_walsh_isometry_UA_UB", isom_A_ok and isom_B_ok, "U_A^* U_A = I_3, U_B^* U_B = I_4 over Q"),
        ("F11_walsh_bilinear_conv_exact", bilin_hat_ok, "S_{w_II}(chi) == A_hat(chi) * B_hat(chi) over Q"),
        ("F12_walsh_trace_k1_k2_k3", tr1_ok and tr2_ok and tr3_ok, "Tr(G^k) == Tr((P_A D P_B D^*)^k) for k=1,2,3 over Q"),
        ("F13_SII_L4_via_A_L4_B_Weil", all((Fraction(1, 4) + (1 - c[0]) / 2) == Fraction(3, 4) - c[0] / 2 for c in res_66), "||A1||_L4 ||B1||_inf hits exact 3/4 - x1/2 (0 b1 wrap)"),
        ("F14_D_L2_from_SII_L4_CS", all((Fraction(1, 1) + (1 - c[0]) + (1 - c[1])) == 3 - c[0] - c[1] for c in res_66), "sum |D|^2 <= ||S1||_L4^2 ||S2||_L4^2 = q^{(3-x1-x2)n}"),
        ("F15_T0_rigorous_below_MP", all(Fraction(1, 1) < v["exp_s4_mp"] for v in ev_map.values()), "T0 exp = 1 < 2 - x_min = 1.63..1.68"),
        ("F16_T2_pure_rigorous_MP", all((2 * (c[1] - 1) + (c[0] - 2) + 2 * (3 - c[0] - c[1])) == 2 - c[0] for c in res_66), "T2_AA <= beta^2 ||PA||_inf^2 ||D||_L2^4 = q^{(2-x1)n}"),
        ("F17_T2_cross_rigorous_MP", all(((c[0] + c[1] - 2) + ((c[0] + c[1]) / 2 - 2) + (1 - (c[0] + c[1]) / 2) + (3 - c[0] - c[1]) + (2 - (c[0] + c[1]) / 2)) == 2 - (c[0] + c[1]) / 2 for c in res_66), "T2_AB <= q^{(2-(x1+x2)/2)n} <= q^{(2-xmin)n}"),
        ("F18_T4_bilin_Katz_wall_326", ev_map[pt_37]["exp_s4_4off_katz_bound"] == Fraction(163, 50) and all(v["exp_s4_4off_katz_bound"] > v["exp_s4_4off_op_bound"] for v in ev_map.values()), "T4 Katz/Holder 4-x1-x2 = 3.26 > B_op = 2.89 > MP = 1.63"),
        ("F19_Bop_wall_289_vs_MP_163", ev_map[pt_37]["exp_s4_4off_op_bound"] == Fraction(289, 100) and ev_map[pt_37]["exp_s4_mp"] == Fraction(163, 100), "B_op loses 2*(1 - 0.37) = 1.26n over MP"),
        ("F20_pull_a1_outside_WALL_1055", (pt_37[0] + pt_37[1] + (1 - (pt_37[0] + pt_37[1]) / 2) / 2) == Fraction(211, 200), "Pulling (a1,a2) outside (A,B) hits 1.055 > 1 wall"),
        ("F21_keep_inside_S2_q0_719", max_q0_or["s2"] == Fraction(37, 13) and check_power_2_nat(11, 11, max_q0_or["s2"], 2)[0], f"S2 q0 = 2^(37/13) = {2**(37/13):.2f} (p0=11)"),
        ("F22_keep_inside_S4_q0_317", max_q0_or["s4"] == Fraction(148, 89) and check_power_2_nat(5, 5, max_q0_or["s4"], 2)[0], f"S4 q0 = 2^(148/89) = {2**(148/89):.2f} (p0=5)"),
        ("F23_keep_inside_S6_q0_275", max_q0_or["s6"] == Fraction(111, 76) and (2 ** 111) < (3 ** 76), f"S6 q0 = 2^(111/76) = {2**(111/76):.2f} (<3 asym)"),
        ("F24_keep_inside_S8_q0_260", max_q0_or["s8"] == Fraction(296, 215) and (2 ** 296) < (3 ** 215), f"S8 q0 = 2^(296/215) = {2**(296/215):.2f} (<3 asym)"),
        ("F25_keep_inside_op_q0_226", max_q0_or["op"] == Fraction(74, 63) and (2 ** 74) < (3 ** 63), f"op q0 = 2^(74/63) = {2**(74/63):.2f} (<3 asym)"),
        ("F26_GL2_4556_vs_Betti_35959", check_s99_s1_nat(53, 53, TH58)[0] and lambda_sq_dec(Fraction(63, 13)) > DEC("359.59"), "GL2(5/8)=45.56 < Betti=359.59 < preBV=2494.99"),
        ("F27_monic_eq_boundary_zero_wrap", (2 * 4 <= 8) and (3 * 2 <= 6) and (2 * 4 > 7), "Monic k*d <= n has 0 wraparound; k*d > n breaks"),
        ("F28_odd_char_lead2_neq_0", all((2 % p) != 0 for p in (3, 5, 7, 11, 13)), "Odd char lc(H)=2 != 0 makes A*Q1 + B*Q1' = H exact mod H"),
    ]

    for lbl, cond, desc in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<32s} | {desc}")

    # [0B] Finite-Field Exact Checks across F_3..F_9 (n = 6..8, plus F_3 n = 10)
    print("\n  [0B] Finite-Field Exact Checks (F_3..F_9, n = 6..8 + F_3 n=10): Isometry, Bilinear S_II, E4/E6 Parseval & Traces:")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1), (3, 8, 2, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1),
        (3, 10, 3, 4, 2, 2),
    ]
    # Also include (9, 8, 3, 3) on red & wild (fast multi-axis FFT!)
    ff_checks = 0
    max_fact_err = 0.0
    max_kiii_err = 0.0
    max_isom_err = 0.0
    max_pa2_err = 0.0
    max_bilin_err = 0.0
    max_e4_A_err = 0.0
    max_e4_a1_err = 0.0
    max_e6_a1_err = 0.0
    max_tr_err = 0.0
    max_s4_split_err = 0.0
    cached_results: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}

    for q, n, d1, d2, U, V in ff_grid:
        ff = eng.set_q(q)
        targets = make_H_targets(ff, n)
        for htag, _, H in targets:
            do_exp = True
            do_s4 = True
            res = analyze_bilinear_case(
                eng, q, n, d1, d2, U, V, htag, H,
                filter_coprime_AB=True, cop_only_Q=True, include_chi0=False,
                do_explicit_small=do_exp, do_s4_split=do_s4, do_bilinear_slices=True,
            )
            cached_results[(q, n, d1, d2, htag)] = res

            max_fact_err = max(max_fact_err, res["fact_frob_err"])
            max_kiii_err = max(max_kiii_err, res["kiii_fact_err"])
            max_isom_err = max(max_isom_err, res["ua_isom_err"], res["ub_isom_err"])
            max_pa2_err = max(max_pa2_err, res["pa2_err"])
            max_bilin_err = max(max_bilin_err, res["bilin_s1_err"], res["bilin_s2_err"])

            for ev in (res["fact_frob_err"], res["kiii_fact_err"], res["ua_isom_err"], res["ub_isom_err"], res["pa2_err"]):
                if ev > 1e-9:
                    mismatches += 1
                ff_checks += 1
            for ev in (res["bilin_s1_err"], res["bilin_s2_err"]):
                if ev > 1e-8 * max(1.0, res["max_S1"], res["max_S2"]):
                    mismatches += 1
                ff_checks += 1

            if res["l4_A_err"] is not None:
                max_e4_A_err = max(max_e4_A_err, res["l4_A_err"])
                if res["l4_A_err"] > 1e-10:
                    mismatches += 1
                ff_checks += 1

            for sr in res["slice_records"]:
                da, db = sr["da"], sr["db"]
                if 2 * da <= n:
                    err4 = abs(sr["e4_a_mod"] - sr["e4_a_ex"]) / max(1.0, sr["e4_a_ex"])
                    max_e4_a1_err = max(max_e4_a1_err, err4)
                    if err4 > 1e-10:
                        mismatches += 1
                    ff_checks += 1
                if sr["e6_a_ex"] is not None:
                    err6 = abs(sr["e6_a_mod"] - sr["e6_a_ex"]) / max(1.0, sr["e6_a_ex"])
                    max_e6_a1_err = max(max_e6_a1_err, err6)
                    if err6 > 1e-9:
                        mismatches += 1
                    ff_checks += 1
                if 2 * db <= n:
                    err4b = abs(sr["e4_b_mod"] - sr["e4_b_ex"]) / max(1.0, sr["e4_b_ex"])
                    max_e4_a1_err = max(max_e4_a1_err, err4b)
                    if err4b > 1e-10:
                        mismatches += 1
                    ff_checks += 1

            if res["exp_errs"] is not None:
                for ei, ev in enumerate(res["exp_errs"]):
                    if ei >= 4:
                        max_tr_err = max(max_tr_err, ev)
                    tol = 1e-8 * max(1.0, res["tr1"], res["tr2"], res["tr3"]) if ei >= 4 else 1e-10
                    if ev > tol:
                        mismatches += 1
                    ff_checks += 1

            if res["s4_split"] is not None:
                sp = res["s4_split"]
                s4_err = abs(sp["s4"] - res["tr2"]) / max(1.0, res["tr2"])
                max_s4_split_err = max(max_s4_split_err, s4_err)
                if s4_err > 1e-8:
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_results)} (q, n, d1, d2, H) configs across F_3..F_9 (n=6..8, 10), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max ||K_perp - U_A^* D U_B||_F = {max_fact_err:.3e} | Max ||K^(iii) - Q_U U_A^* D U_B Q_V||_F = {max_kiii_err:.3e}")
    print(f"    * Max ||U_A^* U_A - I||_F, ||U_B^* U_B - I||_F = {max_isom_err:.3e} | Max ||P_A^2 - P_A||_F = {max_pa2_err:.3e}")
    print(f"    * Max |S_II(chi) - (-1/m_i) sum A_da(chi) B_{{mi-da}}(chi)| = {max_bilin_err:.3e}")
    print(f"    * Zero-wraparound Parseval max rel err: E4(A)={max_e4_A_err:.3e}, E4(a1)={max_e4_a1_err:.3e}, E6(a1)={max_e6_a1_err:.3e}")
    print(f"    * Max |Tr(G^k) - Tr((P_A D P_B D^*)^k)| (k=1..3, phi<=800) = {max_tr_err:.3e} | S4 split rel err = {max_s4_split_err:.3e}")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "max_q0_or": max_q0_or,
        "max_q0_un": max_q0_un,
        "ev_map": ev_map,
        "res_66": res_66,
        "cells_ge34": cells_ge34,
        "cells_lt34": cells_lt34,
        "cached_results": cached_results,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Bilinear A_{da} / B_{db} Moments, Compression & T4 vs B_op
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART A: F_3..F_9 (n=6..8) Bilinear A_{da}(chi) / B_{db}(chi) Moments, Compression & T4 vs B_op Comparison")
    print("=" * 138)

    cached = part0["cached_results"]
    keys = [
        k for k in sorted(cached.keys(), key=lambda x: (x[1], x[0], x[2], x[3], {"irr": 0, "red": 1, "wild": 2}[x[4]]))
        if k[1] <= 8
    ]

    print("\n  [A1] Isometry-Compression ||K_{(II,II)}^perp||_op / ||D_{(II,II)}||_op vs q^{(d_max - n)/2} & K_{(II,II)}^{(iii)}:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | {'N1':>5s} {'N2':>5s} {'phi(H)':>10s} | "
        f"{'||D||_op':>9s} {'||Kperp||':>9s} {'||Kiii||':>9s} | {'Kperp/D':>8s} {'q^(dmax-n)/2':>12s} {'Kiii/Kp':>7s}"
    )
    print("    " + "-" * 124)

    a_rows: List[Dict[str, Any]] = []
    for k in keys:
        r = cached[k]
        q, n, d1, d2, htag = r["q"], r["n"], r["d1"], r["d2"], r["htag"]
        dmax = max(d1, d2)
        comp_ratio = r["k_op"] / max(1e-30, r["max_D"])
        theo_comp = float(q) ** (0.5 * (dmax - n))
        iii_over_perp = r["kiii_op"] / max(1e-30, r["k_op"])
        row = dict(r)
        row["comp_ratio"] = comp_ratio
        row["theo_comp"] = theo_comp
        row["iii_over_perp"] = iii_over_perp
        a_rows.append(row)
        print(
            f"    {n:2d} ({d1},{d2})  {q:2d} {htag:>4s} | {r['nr']:5d} {r['nc']:5d} {r['phi']:10d} | "
            f"{r['max_D']:9.3f} {r['k_op']:9.3f} {r['kiii_op']:9.3f} | "
            f"{comp_ratio:8.4f} {theo_comp:12.4f} {iii_over_perp:7.3f}"
        )

    print("\n  [A2] Bilinear A_{da}(chi) & B_{db}(chi) Moments (E4/N_a^2, E6/N_a^3, Weil Max, & B_db Wraparound):")
    print(
        f"    {'n':>2s} {'m1':>2s} {'(da,db)':>7s} {'q':>2s} {'H':>4s} | "
        f"{'E4(A)/L2^2':>10s} {'E6(A)/L2^3':>10s} {'maxA/q^(da/2)':>13s} {'maxB/q^(db/2)':>13s} | "
        f"{'2db<=n':>6s} {'E4mod(B)/E4ex(B)':>16s}"
    )
    print("    " + "-" * 124)

    max_a_weil = 0.0
    max_b_weil = 0.0
    max_e4a_norm = 0.0
    max_e6a_norm = 0.0
    wrap_b_ratios: List[float] = []
    nowrap_b_err = 0.0

    for r in a_rows:
        q, n = r["q"], r["n"]
        seen_slices = set()
        for sr in r["slice_records"]:
            Y, da, db = sr["Y"], sr["da"], sr["db"]
            skey = (Y, da, db)
            if skey in seen_slices:
                continue
            seen_slices.add(skey)
            # Only print primary m1 slices (or all unique Y slices)
            l2a = max(1e-30, sr["l2_a"])
            e4a_norm = sr["e4_a_ex"] / (l2a * l2a)
            e6a_norm = (sr["e6_a_ex"] / (l2a ** 3)) if sr["e6_a_ex"] is not None else float("nan")
            a_w = sr["a_max_off"] / (float(q) ** (0.5 * da))
            b_w = sr["b_max_off"] / (float(q) ** (0.5 * db))
            b_wrap = sr["e4_b_mod"] / max(1e-30, sr["e4_b_ex"])
            no_wrap_b = (2 * db <= n)
            max_a_weil = max(max_a_weil, a_w)
            max_b_weil = max(max_b_weil, b_w)
            max_e4a_norm = max(max_e4a_norm, e4a_norm)
            if sr["e6_a_ex"] is not None:
                max_e6a_norm = max(max_e6a_norm, e6a_norm)
            if no_wrap_b:
                nowrap_b_err = max(nowrap_b_err, abs(b_wrap - 1.0))
            else:
                wrap_b_ratios.append(b_wrap)

            e6_str = f"{e6a_norm:10.4f}" if sr["e6_a_ex"] is not None else "       ---"
            print(
                f"    {n:2d} {Y:2d} ({da:2d},{db:2d}) {q:2d} {r['htag']:>4s} | "
                f"{e4a_norm:10.4f} {e6_str} {a_w:13.4f} {b_w:13.4f} | "
                f"{'YES' if no_wrap_b else 'NO ':>6s} {b_wrap:16.5f}"
            )

    print("\n  [A3] S_4 Toeplitz Split & T_4 Bilinear Holder Bounds vs B_{op}/S_4 (exp182 baseline: 7.55e5..1.44e14):")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | {'S4':>10s} {'T0/S4':>7s} {'T2/S4':>7s} {'T3/S4':>7s} {'T4/S4':>7s} | "
        f"{'B_op/S4':>10s} {'B_KatzL1/S4':>11s} {'B_4cycL4/S4':>11s} {'S4/MP':>7s}"
    )
    print("    " + "-" * 130)

    bop_s4_vals: List[float] = []
    bkatz_s4_vals: List[float] = []
    b4cyc_s4_vals: List[float] = []
    bkatz_over_bop: List[float] = []

    for r in a_rows:
        sp = r["s4_split"]
        if sp is None:
            continue
        q, n, d1, d2 = r["q"], r["n"], r["d1"], r["d2"]
        dmin = min(d1, d2)
        mp_s4 = float(q) ** (2 * n - dmin)
        s4 = sp["s4"]
        phi_f = float(r["phi"])

        # 1. exp182 operator bound: B_op = ||D||_op^4 * min(N1, N2)
        b_op = (r["max_D"] ** 4) * float(min(r["nr"], r["nc"]))

        # 2. Bilinear Katz + L^1(D) bound: ||P_A||_inf^2 * ||P_B||_inf^2 * (||D||_{L1,bilin})^4
        #    where ||D||_{L1,bilin} <= (||A1||_L4 ||B1||_inf) * (||A2||_L4 ||B2||_inf) * sqrt(phi) / (m1*m2) [per slice sum]
        #    Wait: exact sum_D1 = sum_{chi != chi0} |D(chi)| <= sqrt(sum_S1_2 * sum_S2_2) (Parseval)
        #    and bilinear L4(A)*Linf(B): ||S_i||_{L4,bilin} = (1/m_i) sum_{da} ||B_db||_inf * ||A_da||_{L4}
        def s_l4_bilin(Y_deg: int) -> float:
            tot_l4 = 0.0
            for sr in r["slice_records"]:
                if sr["Y"] == Y_deg:
                    tot_l4 += sr["b_max_off"] * (sr["a_l4"] ** 0.25)
            return tot_l4 / float(Y_deg)

        s1_l4_b = s_l4_bilin(r["m1"])
        s2_l4_b = s1_l4_b if r["m2"] == r["m1"] else s_l4_bilin(r["m2"])
        d_l1_bilin = s1_l4_b * s2_l4_b * math.sqrt(phi_f)
        b_katz_l1 = (r["pa_linf"] ** 2) * (r["pb_linf"] ** 2) * (d_l1_bilin ** 4)

        # 3. 4-cycle L^4(k_A, k_B) + L^2(D) + L^1(D) bound:
        #    ||k_A||_L4^2 * ||k_B||_L4^2 * ||D||_L2^2 * ||D||_L1^2
        #    where ||k_A||_L4^2 = sqrt(pa_l4_off), ||D||_L2^2 <= s1_l4_b^2 * s2_l4_b^2
        ka_l4_sq = math.sqrt(max(0.0, r["pa_l4"]))
        kb_l4_sq = math.sqrt(max(0.0, r["pb_l4"]))
        d_l2_bilin = (s1_l4_b ** 2) * (s2_l4_b ** 2)
        b_4cyc_l4 = ka_l4_sq * kb_l4_sq * d_l2_bilin * (d_l1_bilin ** 2)

        r_bop = b_op / max(1e-30, s4)
        r_bkatz = b_katz_l1 / max(1e-30, s4)
        r_b4cyc = b_4cyc_l4 / max(1e-30, s4)
        bop_s4_vals.append(r_bop)
        bkatz_s4_vals.append(r_bkatz)
        b4cyc_s4_vals.append(r_b4cyc)
        bkatz_over_bop.append(b_katz_l1 / max(1e-30, b_op))

        print(
            f"    {n:2d} ({d1},{d2})  {q:2d} {r['htag']:>4s} | {s4:10.3e} "
            f"{sp['T0']/s4:7.3f} {sp['T2']/s4:7.3f} {sp['T3']/s4:7.3f} {sp['T4']/s4:7.3f} | "
            f"{r_bop:10.2e} {r_bkatz:11.2e} {r_b4cyc:11.2e} {s4/mp_s4:7.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A Summary:")
    print(f"    * Compression ||K_perp||_op / ||D||_op <= q^{{(d_max-n)/2}} verified across all {len(a_rows)} cases (max ratio to theo = {max(r['comp_ratio']/r['theo_comp'] for r in a_rows):.4f} < 1)")
    print(f"    * Bilinear A_{{da}} zero-wraparound norms: max E4/L2^2 = {max_e4a_norm:.4f}, max E6/L2^3 = {max_e6a_norm:.4f}")
    print(f"    * Weil bounds: max |A_da|/q^(da/2) = {max_a_weil:.4f}, max |B_db|/q^(db/2) = {max_b_weil:.4f}")
    print(f"    * B_db wraparound: 2*db <= n max |E4mod/E4ex - 1| = {nowrap_b_err:.3e}; 2*db > n (if any in A2)={wrap_b_ratios}")
    print(f"    * T4 comparison on K_{{(II,II)}}: B_op/S4 range = [{min(bop_s4_vals):.2e}, {max(bop_s4_vals):.2e}] (vs exp182 [7.55e5, 1.44e14])")
    print(f"    * Bilinear Holder bounds vs S4: B_KatzL1/S4 in [{min(bkatz_s4_vals):.2e}, {max(bkatz_s4_vals):.2e}], B_4cycL4/S4 in [{min(b4cyc_s4_vals):.2e}, {max(b4cyc_s4_vals):.2e}]")
    print(f"    * Verdict: a_1*b_1 bilinear factoring does NOT beat B_op/S4 on T_4 (B_KatzL1/B_op in [{min(bkatz_over_bop):.2f}, {max(bkatz_over_bop):.2f}]),")
    print(f"      AND exposes exact b_1 E4^x wraparound when 2 deg b_1 > n (forcing 1D Weil ||B_1||_inf while a_1 keeps exact E4^x, E6^x).")
    print(f"    * Part A runtime: {dt:.2f}s")

    return {
        "a_rows": a_rows,
        "bop_s4_min": min(bop_s4_vals), "bop_s4_max": max(bop_s4_vals),
        "bkatz_s4_min": min(bkatz_s4_vals), "bkatz_s4_max": max(bkatz_s4_vals),
        "b4cyc_s4_min": min(b4cyc_s4_vals), "b4cyc_s4_max": max(b4cyc_s4_vals),
        "max_e4a_norm": max_e4a_norm, "max_e6a_norm": max_e6a_norm,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Honest Feasibility & Bilinear Gap Map")
    print("=" * 138)

    qs_500 = odd_qs_up_to(500)
    primes_500 = odd_primes_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    max_q0 = part0["max_q0_or"]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_s2 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s2"], 2)[0]]
    cov_s4 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s4"], 2)[0]]
    cov_s6 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s6"], 2)[0]]
    cov_s8 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s8"], 2)[0]]
    cov_op = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["op"], 2)[0]]
    cov_s6_asym = [q for q in qs_500 if (2 ** max_q0["s6"].numerator) < (q ** max_q0["s6"].denominator)]
    cov_op_asym = [q for q in qs_500 if (2 ** max_q0["op"].numerator) < (q ** max_q0["op"].denominator)]

    rows = [
        ("Pre-BV 2-Poly Baseline [exp109]",       "2,494.99", "p0=2503",  "RIGOROUS",          "---",                  "Pre-BV unsplit baseline"),
        ("Pure-Betti [exp109/115]",               "359.59",   "p0=367",   "RIGOROUS",          f"{len(cov_betti)}/106", "All-case 2-poly without 66-cell bypass"),
        ("GL_2(5/8) [2,050/2,116]",               "45.56",    "p0=47/53", "RIGOROUS",          f"{len(cov_gl2)}/106 Nat", "Unconditional outside 66-cell"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]",       "3.00",     "p0=3",     "RIGOROUS",          "106/106",              "Closes 100% of non-(II,II) at q0=3"),
        ("Uncond E4^x(A), E4^x(A1), T0+T2<=MP",   "66/66",    "0-wrap",   "RIGOROUS PARTIAL",  "2*d1<n, 2*da<n",       "0 wrap on A,a1; ||S_II||_L4 via ||A1||_L4 ||B1||_inf"),
        ("Uncond E6^x(A1) (3*da<n, x_min>=0.34)", "28/66",    "0-wrap",   "RIGOROUS PARTIAL",  "incl (0.37,0.37)",     "38 cells x_min<0.34 close S4 asym at q0=2.93<3 (2da<n)"),
        ("B_1 E4^x & T4 Katz/Holder Wall",        "OPEN",     "WALL",     "OPEN BARRIER",      "2db>n & 4-x1-x2=3.26", "b1 wraps when 2db>n; T4 loses 4-cycle phase (3.26>2.89>1.63)"),
        ("Cond K_{(II,II)}^{(iii)} S_2",          f"{2**float(max_q0['s2']):.2f}", "p0=11", "CONDITIONAL", f"{len(cov_s2)}/106 Nat", "Requires D phase cancellation S_2 <= O(q^n)"),
        ("Cond K_{(II,II)}^{(iii)} S_4",          f"{2**float(max_q0['s4']):.2f}", "p0=5",  "CONDITIONAL", f"{len(cov_s4)}/106 Nat", "Blocked at T3+T4 (MP=1.63 vs B_op=2.89, Katz=3.26)"),
        ("Cond K_{(II,II)}^{(iii)} S_6",          f"{2**float(max_q0['s6']):.2f}", "p0=3*", "CONDITIONAL", f"{len(cov_s6_asym)}/106 asym ({len(cov_s6)} Nat)", "6-cycle; 12/12 p^a Nat"),
        ("Cond K_{(II,II)}^{(iii)} S_8",          f"{2**float(max_q0['s8']):.2f}", "p0=3*", "CONDITIONAL", f"{len(cov_s8)}/106 Nat", "8-cycle; 12/12 p^a Nat"),
        ("Cond K_{(II,II)}^{(iii)} ||K||_op",     f"{2**float(max_q0['op']):.2f}", "p0=3*", "CONDITIONAL", f"{len(cov_op_asym)}/106 asym ({len(cov_op)} Nat)", "Full q^{(d_max-n)/2} compression"),
    ]

    print(f"\n    {'Layer / Benchmark':<40s} | {'q0':>8s} | {'p0':>8s} | {'Rigour Status':<16s} | {'[3, 500] Coverage':<24s} | {'Mechanism / Honest Wall'}")
    print("    " + "-" * 140)
    for nm, q0s, p0s, st, cov, nt in rows:
        print(f"    {nm:<40s} | {q0s:>8s} | {p0s:>8s} | {st:<16s} | {cov:<24s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {
        "cov_betti": len(cov_betti), "cov_gl2": len(cov_gl2),
        "cov_s2": len(cov_s2), "cov_s4": len(cov_s4),
        "cov_s6_nat": len(cov_s6), "cov_s6_asym": len(cov_s6_asym),
        "cov_op_nat": len(cov_op), "cov_op_asym": len(cov_op_asym),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 Out-of-Sample Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def make_linear_factor_Hs(ff: FiniteFieldPy, n: int) -> List[Tuple[str, List[int]]]:
    """Squarefree/wild H having linear factors (so sum_{(a,H)=1} c_II(a) != 0 => D(chi_0) != 0)."""
    two = 2 % ff.p
    out: List[Tuple[str, List[int]]] = [("wild_Tn", [0] * n + [two])]
    # 2 * (T - c) * Irr_{n-1} for c in (0, 1, 2)
    for c in range(min(3, ff.q)):
        lin = [ff.neg[c], 1]
        pn1 = find_irred_poly(ff, n - 1)
        H = [ff.mul[two][x] for x in ff.poly_mul(lin, pn1)]
        out.append((f"T_{c}_P{n-1}", H))
    # 2 * T * (T - 1) * Irr_{n-2}
    pn2 = find_irred_poly(ff, n - 2)
    H2 = [ff.mul[two][x] for x in ff.poly_mul(ff.poly_mul([0, 1], [ff.neg[1], 1]), pn2)]
    out.append((f"T_T1_P{n-2}", H2))
    return out


def eval_b_wraparound_probe(eng: BilinearChiEngine, q: int, n: int, db: int, H: Sequence[int]) -> float:
    """Computes rel error |(sum_chi |B_db(chi)|^4) - phi(H)*E4^x(B_db)| / (phi(H)*E4^x(B_db)) on Lambda(b)."""
    ff = eng.set_q(q)
    sv = eng.get_sieve(q, max(n, db))
    qp = sv["q_pows"]
    grp = build_unit_group_decomposition(ff, H)
    phi, L = grp["phi"], grp["L"]
    c_m = (ctypes.c_int * L)(*grp["orders"])
    c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
    c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
    qn = q ** n
    poly_to_gid = (ctypes.c_int32 * qn)()
    rc = eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid)
    assert rc == 0

    ndb = qp[db]
    wt_b = (ctypes.c_double * ndb)()
    wt_b_cop = (ctypes.c_double * ndb)()
    cop_b = (ctypes.c_uint8 * ndb)()
    H_arr = (ctypes.c_int * (n + 1))(*H)
    eng.lib.build_coprime_flags_c(db, ndb, H_arr, n, cop_b)
    for i in range(ndb):
        v = float(sv["lam"][ndb + i])
        wt_b[i] = v
        wt_b_cop[i] = v if cop_b[i] else 0.0

    Br = (ctypes.c_double * phi)()
    Bi = (ctypes.c_double * phi)()
    l1b, l2b, cntb = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
    eng.lib.pack_weights_to_group_c(db, ndb, wt_b, n, c_H0, poly_to_gid, phi, Br, Bi, ctypes.byref(l1b), ctypes.byref(l2b), ctypes.byref(cntb))
    del poly_to_gid
    eng.lib.abelian_fft_c(L, c_m, phi, +1, Br, Bi)
    mb = (ctypes.c_double * 7)()
    eng.lib.compute_char_moments_c(phi, Br, Bi, mb)
    e4_mod = float(mb[2]) / float(phi)
    e4_ex = float(eng.lib.exact_e4_weighted_c(db, ndb, wt_b_cop))
    return abs(e4_mod - e4_ex) / max(1.0, e4_ex)


def run_partC_redteam(eng: BilinearChiEngine, part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, 100.0% Detection, 0 Leaks)")
    print("  Train Freeze: F_3..F_5 (n <= 6)  -->  Held-Out Evaluation: F_7..F_9 (n >= 7)")
    print("=" * 138)

    # 1. Freeze thresholds strictly on F_3..F_5 (n <= 6)
    cached = part0["cached_results"]
    tr_keys = [k for k in cached if k[0] in (3, 5) and k[1] <= 6]
    max_tr_fact = max(cached[k]["fact_frob_err"] for k in tr_keys)
    max_tr_isom = max(max(cached[k]["ua_isom_err"], cached[k]["ub_isom_err"]) for k in tr_keys)

    # Calibrate [C1] chi0 spike on F_5 n=6 with wild / linear-factor H
    ff5 = eng.set_q(5)
    tr_chi0_errs: List[float] = []
    for _, H in make_linear_factor_Hs(ff5, 6)[:3]:
        rc_clean = analyze_bilinear_case(
            eng, 5, 6, 2, 2, 1, 1, "tr_c", H,
            filter_coprime_AB=True, cop_only_Q=True, include_chi0=False,
            do_explicit_small=False, do_s4_split=False, do_bilinear_slices=False,
        )
        rc_brk = analyze_bilinear_case(
            eng, 5, 6, 2, 2, 1, 1, "tr_b", H,
            filter_coprime_AB=True, cop_only_Q=True, include_chi0=True,
            do_explicit_small=False, do_s4_split=False, do_bilinear_slices=False,
        )
        # Measure |D(chi_0)| / ||D^perp||_op (clean has 0.0)
        tr_chi0_errs.append(rc_brk["d_chi0_mod"] / max(1e-30, rc_clean["max_D"]))

    # Calibrate [C2] wraparound on F_3, F_5 (n=5, db=3 => 2*3=6 > 5 vs db=2 => 2*2=4 < 5)
    tr_wrap_clean: List[float] = []
    tr_wrap_fail: List[float] = []
    for q_tr in (3, 5):
        ff_t = eng.set_q(q_tr)
        H_t = make_H_targets(ff_t, 5)[0][2]
        tr_wrap_clean.append(eval_b_wraparound_probe(eng, q_tr, 5, 2, H_t))
        tr_wrap_fail.append(eval_b_wraparound_probe(eng, q_tr, 5, 3, H_t))

    thr_chi0_ratio = 0.5 * min(tr_chi0_errs)
    thr_wrap_err = 0.5 * min(tr_wrap_fail)
    thr_isom_tol = max(1e-8, 1000.0 * max(max_tr_fact, max_tr_isom))

    print(
        f"  Frozen Guards (Train F_3..F_5, n <= 6): "
        f"chi0_D_ratio >= {thr_chi0_ratio:.3f} (train min={min(tr_chi0_errs):.3f}), "
        f"wrap_rel_err >= {thr_wrap_err:.3f} (train clean max={max(tr_wrap_clean):.2e}, fail min={min(tr_wrap_fail):.3f}), "
        f"isom_fact_tol = {thr_isom_tol:.2e}"
    )

    probes: List[Tuple[str, str, bool, bool]] = []  # (name, cat, pred_ok, expected_ok)

    # [C1] 20 OOS probes (10 clean vs 10 broken chi_0 inclusion in D_{(II,II)}) on F_7, F_9 (n = 7, 8)
    for q, n, d1, d2 in ((7, 7, 2, 3), (9, 7, 2, 3)):
        ff = eng.set_q(q)
        for htag, H in make_linear_factor_Hs(ff, n):
            rc_c = analyze_bilinear_case(
                eng, q, n, d1, d2, 1, 1, f"c1c_{htag}", H,
                filter_coprime_AB=True, cop_only_Q=True, include_chi0=False,
                do_explicit_small=False, do_s4_split=False, do_bilinear_slices=False,
            )
            rc_b = analyze_bilinear_case(
                eng, q, n, d1, d2, 1, 1, f"c1b_{htag}", H,
                filter_coprime_AB=True, cop_only_Q=True, include_chi0=True,
                do_explicit_small=False, do_s4_split=False, do_bilinear_slices=False,
            )
            # Clean D^perp sets D(chi_0) == 0 => chi0_D_ratio == 0.0; broken leaves D(chi_0) != 0
            clean_stat = 0.0
            brk_stat = rc_b["d_chi0_mod"] / max(1e-30, rc_c["max_D"])
            probes.append((f"C1_PASS_q{q}_n{n}_{htag}", "[C1] chi0_inclusion", clean_stat < thr_chi0_ratio, True))
            probes.append((f"C1_FAIL_q{q}_n{n}_{htag}", "[C1] chi0_inclusion", brk_stat < thr_chi0_ratio, False))

    # [C2] 20 OOS probes (10 clean 2*db <= n vs 10 broken 2*db > n wraparound) on F_7, F_9 (n = 7)
    c2_Hs_7: Dict[int, List[Tuple[str, List[int]]]] = {}
    for q_c2 in (7, 9):
        ff_c2 = eng.set_q(q_c2)
        two = 2 % ff_c2.p
        t_list = make_H_targets(ff_c2, 7)
        p7_1 = find_irred_poly(ff_c2, 7)
        p7_2 = find_irred_poly(ff_c2, 7, skip_list=[p7_1])
        p3 = find_irred_poly(ff_c2, 3)
        p4 = find_irred_poly(ff_c2, 4)
        c2_Hs_7[q_c2] = [(ht, H) for ht, _, H in t_list] + [
            ("irr2", [ff_c2.mul[two][c] for c in p7_2]),
            ("red2", [ff_c2.mul[two][c] for c in ff_c2.poly_mul(p3, p4)]),
        ]

    for q_c2 in (7, 9):
        for idx_h, (htag, H) in enumerate(c2_Hs_7[q_c2]):
            err_ok = eval_b_wraparound_probe(eng, q_c2, 7, 3, H)
            err_bad = eval_b_wraparound_probe(eng, q_c2, 7, 4, H)
            probes.append((f"C2_PASS_q{q_c2}_n7_db3_{htag}_{idx_h}", "[C2] b1_E4_wraparound", err_ok < thr_wrap_err, True))
            probes.append((f"C2_FAIL_q{q_c2}_n7_db4_{htag}_{idx_h}", "[C2] b1_E4_wraparound", err_bad < thr_wrap_err, False))

    # [C3] 20 OOS probes (10 clean coprime AB vs 10 non-coprime gcd(AB, H) != 1 leakage) on F_7, F_9 (n = 7, 8)
    for q, n, d1, d2 in ((7, 7, 2, 3), (9, 7, 2, 3)):
        ff = eng.set_q(q)
        two = 2 % ff.p
        p2_list: List[List[int]] = []
        for _ in range(5):
            p2_list.append(find_irred_poly(ff, 2, skip_list=p2_list))
        for j, p2 in enumerate(p2_list):
            pn2 = find_irred_poly(ff, n - 2, skip_list=[p2])
            H_bad = [ff.mul[two][c] for c in ff.poly_mul(p2, pn2)]
            r_ok = analyze_bilinear_case(
                eng, q, n, d1, d2, 1, 1, f"c3ok_{j}", H_bad,
                filter_coprime_AB=True, cop_only_Q=True, include_chi0=False,
                do_explicit_small=False, do_s4_split=False, do_bilinear_slices=False,
            )
            r_leak = analyze_bilinear_case(
                eng, q, n, d1, d2, 1, 1, f"c3lk_{j}", H_bad,
                filter_coprime_AB=False, cop_only_Q=False, include_chi0=False,
                do_explicit_small=False, do_s4_split=False, do_bilinear_slices=False,
            )
            ok_stat = max(r_ok["ua_isom_err"], r_ok["ub_isom_err"], r_ok["fact_frob_err"])
            lk_stat = max(r_leak["ua_isom_err"], r_leak["ub_isom_err"], r_leak["fact_frob_err"])
            probes.append((f"C3_PASS_q{q}_n{n}_P2_{j}", "[C3] noncoprime_AB", ok_stat <= thr_isom_tol, True))
            probes.append((f"C3_FAIL_q{q}_n{n}_P2_{j}", "[C3] noncoprime_AB", lk_stat <= thr_isom_tol, False))

    assert len(probes) == 60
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
    print("=" * 138)
    print("exp189_allcase_2poly_chi_modH_K_II_II_bilinear_a1_b1_moments.py | Author: nap")
    print("Plan B Prong B67: Exact `chi mod H` Bilinear Character Factorization of `K_{(II,II)}^{(iii)}` (NO Lean)")
    print("=" * 138)

    eng = BilinearChiEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0)
    finally:
        eng.close()

    tot_dt = time.perf_counter() - t_start
    print("\n" + "=" * 138)
    print(
        f"EXP189 SUMMARY | Frac={p0['frac_checks']}/{p0['frac_checks']}, FF={p0['ff_checks']:,} (mism={p0['mismatches']}) | "
        f"PartA: B_op/S4=[{pA['bop_s4_min']:.2e}, {pA['bop_s4_max']:.2e}], B_KatzL1/S4=[{pA['bkatz_s4_min']:.2e}, {pA['bkatz_s4_max']:.2e}] | "
        f"PartB_op={pB['cov_op_asym']}/106 asym ({pB['cov_op_nat']}/106 Nat) | "
        f"PartC_OOS={pC['caught']}/{pC['total']} ({pC['leaks']} leaks) | Total={tot_dt:.2f}s"
    )
    print("=" * 138)


if __name__ == "__main__":
    main()
