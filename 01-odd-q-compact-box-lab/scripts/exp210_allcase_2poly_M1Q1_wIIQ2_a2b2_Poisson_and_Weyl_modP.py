#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp210_allcase_2poly_M1Q1_wIIQ2_a2b2_Poisson_and_Weyl_modP.py
==============================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B87 -- 1-Sided `M^{(1)}(Q_1) * w_{II}(Q_2)` & `unw(Q_1) * w_{II}(Q_2)`,
`d | (T^q - T)` Type-I Sieve Decomposition, `Q_2 = a_2 b_2` Bilinear Splitting,
`a_2`-Cauchy-Schwarz / `b_2`-Cauchy-Schwarz, & `b_2`-Poisson mod `P` (NO Lean 4):

  Direct follow-up to `exp209` (`Sec 204`):
    (i) `exp209` proved that inside `f_hat_{P,P'}(xi) = sum_{r in V_m} f_{P,P'}(r) psi_xi(r)`,
        replacing `w_{II}(Q_1)` with `1_{M_{m_1}^{(1)}}(Q_1)` (`M1_Q1_wII_Q2`) STILL keeps
        `max_{P,P',xi} |f_hat_{P,P'}(xi)| / q^{m/2} <= 1.3333` (`xi != 0: 1.2438`) and
        fixed-`P'` `col / q^{n-m} <= 1.2582`, while splitting `w_{II}(Q_2)` at `floor(m_2/2)`
        (`le1_x_le2`) drops `col / q^{n-m}` to `0.1220` (`OLS -0.217 < 0`).
    (ii) By `exp205`'s exact Parseval consequence, ANY uniform bound
         `|f_hat_{P,P'}^{M^{(1)}}(xi)| <= O(q^{m/2})` (even WITHOUT `(P, P')`
         cancellation!) implies `alpha = m/2`, dropping `q_0` from `359.59` to
         `51.71` (`2^{74/13} = 51.7077`, `p_0 = 59`, `84/106` Nat, `~7x` below world record),
         and with `(P, P')` or `col` averaging drops to `7.19` (`102/106` Nat).

  Part 0 -- Exact `fractions.Fraction` (`28 >= 26` Checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`) Exactness Ledger (`0` Mismatches):
            * Exact `1`-sided `d | (T^q - T)` inclusion-exclusion on `Q_1 = Q_1^* - P' r`:
              `w^{(M1)}(Q_1) = sum_{d | T^q - T} mu(d) 1_{d | Q_1}`, affine shift
              `r_0 + d V_{m - deg d}` when `deg d <= m` (`(d, P') = 1`), and character
              factorization `psi_xi(r_0 + d s) = psi_xi(r_0) psi_{M_d^T xi}(s)`.
            * Exact `Q_2 = a_2 b_2` bilinear decomposition inside `r in V_m`:
              `Q_2^* + P r = a_2 b_2 <=> a_2 b_2 == Q_2^* (mod P)` with automatic
              `deg(a_2 b_2 - Q_2^*) < m_2 = d_1 + m`; exact `a_2`-CS & `b_2`-CS
              identities splitting `Delta_{b_2} = 0` vs `b_2^{(1)} != b_2^{(2)}`
              (and `d_b <= d_1 => Off_{a_2} == 0` when `gcd(Q_2^*, P) = 1`), plus
              exact `b_2`-Poisson mod `P` (`b_2 = b_2^*(a_2) + P u`, `u in V_{m - deg a_2}`).
            * Exact `66`-cell `(x_1, x_2)` degree bounds (`m_2 in [0.58, 0.68]`,
              `deg a_2 / n <= 0.34`, `deg b_2 / n >= 0.29`, `x_1 in [0.32, 0.42]`,
              `m in [0.26, 0.36]`), proving where `a_2`-CS diagonal wall `(m + d_a)/2`
              and `b_2`-Weil mod `P` (`m_2/2`) exceed `(3/4) m` (and `m`).

  Part A -- `F_3..F_9` (`n = 6..8` covering `(2,2)`, `(2,3)`, `(3,3)`, `(3,4)`, `H_{nw}, H_w, H_{sq}`):
            * A1: Tests `unw_Q1_wII_Q2` (NO `M^{(1)}` on `Q_1`) vs `M1_Q1_wII_Q2` vs
              `U1_rough` (`max deg d <= 1` on `T^q - T`) vs `U2_rough` (`max deg d <= 2`)
              and `w_{II}` midpoint splits (`le2` vs `gt2`), reporting exact `xi = 0`,
              `xi != 0`, `col / q^{n-m}`, `kurtosis`, and OLS `q`-slopes honestly.
            * A2: Evaluates exact `a_2`-CS (`\Delta_{b_2} = 0` vs `b_2^{(1)} != b_2^{(2)}`)
              and `b_2`-CS (eliminating `a_2` in `<= floor(m_2/2)` vs `> floor(m_2/2)`)
              inside BOTH `M1_Q1_wII_Q2` and `unw_Q1_wII_Q2`, plus `b_2`-Poisson /
              `r`-shifted correlation mod `P` (`|Off(xi != 0)| / |Off(xi = 0)|`) and
              fixed-`P'` `P`-averaged `col` CS ratios, with exact OLS `q`-slopes.

  Part B -- `q = 3..500` (`106` Odd Fields): Complete `66`-cell `a_2`-CS, `b_2`-CS,
            and `b_2`-Poisson / Weil mod `P` exponent table toward `alpha = m/2`
            (`51.71`, `84/106` Nat) & `alpha = m` (`7.19`, `102/106` Nat) vs `359.59`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` Probes,
            `100.0%`, `0` leaks), thresholds frozen strictly on `F_3..F_5` (`n <= 6`)
            and evaluated OOS on `F_7..F_9` (`n >= 7`):
            * `[C1]` Dropping `Delta_{b_2} != 0` (`Off_{a_2}`) in `a_2`-CS;
            * `[C2]` Corrupting `d | (T^q - T)` sieve parity (`mu(d) -> +1` / parity flip);
            * `[C3]` Replacing signed `w_{II}(Q_2)` with unsigned `|w_{II}(Q_2)|`;
            * `[C4]` Breaking `Q_2 = a_2 b_2` mod `P` congruence / top-shell box `deg < m_2`.
"""

from __future__ import annotations

import _ctypes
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

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP V_m-DFT, T^q-T Truncation & a_2/b_2-CS DLL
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
    int add[32][32], sub[32][32], mul[32][32];
    int neg[32], inv[32], frob[32], tr[32], chi[32];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr,
    const int *frob_arr, const int *tr_arr, const int *chi_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i]  = neg_arr[i];
        g_ff.inv[i]  = inv_arr[i];
        g_ff.frob[i] = frob_arr[i];
        g_ff.tr[i]   = tr_arr[i];
        g_ff.chi[i]  = chi_arr[i];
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
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) { out[i] = t % q; t /= q; }
    out[d] = 1;
}

static inline int poly_to_idx(const int *c, int n) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < n; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

static int p_mul_monic_pre_idx(int da, const int *a, int db, int b_idx) {
    int q = g_ff.q, b[24], t = b_idx;
    for (int j = 0; j < db; j++) { b[j] = t % q; t /= q; }
    b[db] = 1;
    int deg = da + db;
    int prod[24];
    for (int k = 0; k < deg; k++) prod[k] = 0;
    for (int i = 0; i <= da; i++) {
        int ai = a[i];
        if (!ai) continue;
        for (int j = 0; j <= db; j++) {
            int k = i + j;
            if (k < deg && b[j]) {
                prod[k] = g_ff.add[prod[k]][g_ff.mul[ai][b[j]]];
            }
        }
    }
    return poly_to_idx(prod, deg);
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
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    while (dr1 >= 0) {
        int quo[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, quo, &dq, rem, &dr);
        int ns[24] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (quo[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[quo[i]][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, 24);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = dns;
    }
    if (dr0 >= 0) {
        int il = g_ff.inv[r0[dr0]];
        for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
        for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
        *ds_out = p_deg(s_out, ds0 + 1);
    } else {
        *ds_out = -1;
    }
    return dr0;
}

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
    int tot = 2 * q_pows[max_d];
    for (int i = 0; i < tot; i++) { mu_out[i] = 0; lam_out[i] = 0; irr_out[i] = 0; }
    mu_out[1] = 1;
    for (int d = 1; d <= max_d; d++) {
        int bd = q_pows[d], cd = q_pows[d];
        for (int i = 0; i < cd; i++) irr_out[bd + i] = 1;
    }
    for (int d = 1; d <= max_d; d++) {
        int bd = q_pows[d], cd = q_pows[d];
        for (int i = 0; i < cd; i++) {
            if (!irr_out[bd + i]) continue;
            int pc[24];
            idx_to_monic(d, i, pc);
            lam_out[bd + i] = d;
            mu_out[bd + i] = -1;
            for (int e = 2; d * e <= max_d; e++) {
                int td = d * e, bt = q_pows[td], ct = q_pows[td];
                int prev_d = td - d, bp = q_pows[prev_d], cp = q_pows[prev_d];
                for (int r = 0; r < cp; r++) {
                    if (irr_out[bp + r]) {
                        int pr = p_mul_monic_pre_idx(d, pc, prev_d, r);
                        if (irr_out[bt + pr]) {}
                    }
                }
                (void)ct;
            }
            for (int m = 1; m <= max_d - d; m++) {
                int td = d + m, bt = q_pows[td], bm = q_pows[m], cm = q_pows[m];
                #pragma omp parallel for schedule(static) if(cm >= 512)
                for (int mi = 0; mi < cm; mi++) {
                    int pr = p_mul_monic_pre_idx(d, pc, m, mi);
                    irr_out[bt + pr] = 0;
                    if (mu_out[bm + mi] != 0) {
                        int m_c[24];
                        idx_to_monic(m, mi, m_c);
                        int rem[24], dr = -1;
                        p_divmod(m_c, m, pc, d, NULL, NULL, rem, &dr);
                        if (dr >= 0) mu_out[bt + pr] = (int8_t)(-mu_out[bm + mi]);
                    }
                }
            }
            int cur[24];
            memcpy(cur, pc, sizeof(cur));
            int cur_d = d;
            for (int e = 2; d * e <= max_d; e++) {
                int nxt_idx = p_mul_monic_pre_idx(d, pc, cur_d, poly_to_idx(cur, cur_d));
                cur_d += d;
                idx_to_monic(cur_d, nxt_idx, cur);
                lam_out[q_pows[cur_d] + nxt_idx] = d;
            }
        }
    }
}

void build_d0_mask_c(int d, const int *q_pows, uint8_t *mask_out) {
    int q = g_ff.q, cd = q_pows[d];
    #pragma omp parallel for schedule(static) if(cd >= 1024)
    for (int idx = 0; idx < cd; idx++) {
        int c[24], t = idx;
        for (int k = 0; k < d; k++) { c[k] = t % q; t /= q; }
        c[d] = 1;
        uint8_t ok = 1;
        for (int x = 0; x < q; x++) {
            int acc = 1;
            for (int k = d - 1; k >= 0; k--) acc = g_ff.add[g_ff.mul[acc][x]][c[k]];
            if (acc == 0) { ok = 0; break; }
        }
        mask_out[idx] = ok;
    }
}

void build_uk_rough_weights_c(
    int d, int K_max, const int *q_pows, double *w_out
) {
    int q = g_ff.q, cd = q_pows[d];
    #pragma omp parallel for schedule(static) if(cd >= 1024)
    for (int idx = 0; idx < cd; idx++) {
        int c[24], t = idx;
        for (int k = 0; k < d; k++) { c[k] = t % q; t /= q; }
        c[d] = 1;
        int z = 0;
        for (int x = 0; x < q; x++) {
            int acc = 1;
            for (int k = d - 1; k >= 0; k--) acc = g_ff.add[g_ff.mul[acc][x]][c[k]];
            if (acc == 0) z++;
        }
        int lim = (K_max < z) ? K_max : z;
        double val = 0.0;
        int64_t comb = 1;
        for (int j = 0; j <= lim; j++) {
            val += (j & 1) ? -(double)comb : (double)comb;
            if (j < lim) comb = (comb * (z - j)) / (j + 1);
        }
        w_out[idx] = val;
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

void build_vaughan_split_c(
    int Y, int U, int V, const int *qp,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *w_II_le_out, double *w_II_gt_out,
    double *c_II_out, double *max_err_out
) {
    int nY = qp[Y];
    int tot = 2 * nY;
    int half = Y / 2;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII_le = (double *)calloc((size_t)nY, sizeof(double));
    double *tII_gt = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    double *c_II = (double *)calloc((size_t)tot, sizeof(double));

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
                    c_II[qp[da] + aidx] += (double)md;
                }
            }
        }
    }

    if (c_II_out) memcpy(c_II_out, c_II, (size_t)tot * sizeof(double));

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
        double *dst = (da <= half) ? tII_le : tII_gt;
        for (int ai = 0; ai < qp[da]; ai++) {
            double ca = c_II[qp[da] + ai];
            if (ca == 0.0) continue;
            int ac[24];
            idx_to_monic(da, ai, ac);
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (!lb) continue;
                int idx = p_mul_monic_pre_idx(da, ac, db, bi);
                dst[idx] += ca * (double)lb;
            }
        }
    }

    double invY = 1.0 / (double)Y;
    double max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[qp[Y] + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II_le = -tII_le[i] * invY;
        double wt_II_gt = -tII_gt[i] * invY;
        double wt_II = wt_II_le + wt_II_gt;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_tot_out[i] = wt_lam;
        w_I_out[i] = wt_I;
        w_II_out[i] = wt_II;
        w_II_le_out[i] = wt_II_le;
        w_II_gt_out[i] = wt_II_gt;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII_le); free(tII_gt); free(c_Ib); free(c_II);
}

static void vm_dft_separable(
    int m_deg, int cr, const int *q_pows,
    const double *C1, const double *S1,
    double *re, double *im
) {
    int q = g_ff.q;
    double ur[32], ui[32];
    for (int ax = 0; ax < m_deg; ax++) {
        int stride = q_pows[ax];
        int block = q * stride;
        for (int base = 0; base < cr; base += block) {
            for (int off = 0; off < stride; off++) {
                for (int a = 0; a < q; a++) {
                    int idx = base + a * stride + off;
                    ur[a] = re[idx];
                    ui[a] = im[idx];
                }
                for (int x = 0; x < q; x++) {
                    double sr = 0.0, si = 0.0;
                    const double *cx = C1 + x * q;
                    const double *sx = S1 + x * q;
                    for (int a = 0; a < q; a++) {
                        sr += ur[a] * cx[a] - ui[a] * sx[a];
                        si += ur[a] * sx[a] + ui[a] * cx[a];
                    }
                    int idx = base + x * stride + off;
                    re[idx] = sr;
                    im[idx] = si;
                }
            }
        }
    }
}

void eval_fhat_ablation_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w1_in, const double *w2_in,
    int nr, const int *A_list, int nc, const int *B_list,
    double *Fhat_out, double *Fhat_l4_out, double *col_l2_out,
    double *stats_out
) {
    int q = g_ff.q, p = g_ff.p;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr];

    double *C1 = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    for (int x = 0; x < q; x++) {
        for (int a = 0; a < q; a++) {
            int trv = g_ff.tr[g_ff.mul[x][a]];
            C1[x * q + a] = cos(two_pi_over_p * (double)trv);
            S1[x * q + a] = -sin(two_pi_over_p * (double)trv);
        }
    }

    int *r_coeffs = (int *)malloc((size_t)cr * (size_t)(dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = t % q; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    int *BR_lo = (int *)malloc((size_t)nc * (size_t)cr * (size_t)(d2 > 0 ? d2 : 1) * sizeof(int));
    int *BR_hi = (int *)malloc((size_t)nc * (size_t)cr * sizeof(int));
    #pragma omp parallel for schedule(static) if(nc >= 16)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int k = 0; k < d2; k++) { B[k] = idx % q; idx /= q; }
        B[d2] = 1;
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
        int A[16] = {0}, idx = A_list[ai];
        for (int k = 0; k < d1; k++) { A[k] = idx % q; idx /= q; }
        A[d1] = 1;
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

    int n_thr = 1;
    #ifdef _OPENMP
    n_thr = omp_get_max_threads();
    #endif
    if (n_thr < 1) n_thr = 1;

    double *thr_Fhat    = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_Fhat_l4 = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_col_l2  = col_l2_out ? (double *)calloc((size_t)n_thr * (size_t)cr * (size_t)nc, sizeof(double)) : NULL;

    double *thr_mx_all = (double *)calloc((size_t)n_thr, sizeof(double));
    double *thr_mx_0   = (double *)calloc((size_t)n_thr, sizeof(double));
    double *thr_mx_nz  = (double *)calloc((size_t)n_thr, sizeof(double));
    double *thr_mx_csr = (double *)calloc((size_t)n_thr, sizeof(double));
    int64_t n_cop_pairs = 0;

    #pragma omp parallel reduction(+:n_cop_pairs)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_Fh  = thr_Fhat    + (size_t)tid * (size_t)cr;
        double *my_Fl4 = thr_Fhat_l4 + (size_t)tid * (size_t)cr;
        double *my_col = thr_col_l2 ? (thr_col_l2 + (size_t)tid * (size_t)cr * (size_t)nc) : NULL;
        double *dft_re = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_im = (double *)malloc((size_t)cr * sizeof(double));
        double l_mx_all = 0.0, l_mx_0 = 0.0, l_mx_nz = 0.0, l_mx_csr = 0.0;

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
            A[d1] = 1;
            const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

            for (int bi = 0; bi < nc; bi++) {
                int B[24] = {0}, idx2 = B_list[bi];
                for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
                B[d2] = 1;
                int g[24], s[24], ds = -1;
                if (p_xgcd(A, d1, B, d2, g, s, &ds) != 0) continue;
                n_cop_pairs += 1;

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

                const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)(d2 > 0 ? d2 : 1);
                const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

                double s_v1sq = 0.0, s_v2sq = 0.0;
                for (int ri = 0; ri < cr; ri++) {
                    const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                    int idx_q1 = br_hi_row[ri], pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    double v1 = w1_in ? w1_in[idx_q1] : 1.0;
                    double v2 = w2_in[idx_q1p];
                    s_v1sq += v1 * v1;
                    s_v2sq += v2 * v2;
                    dft_re[ri] = v1 * v2;
                    dft_im[ri] = 0.0;
                }
                double cs_r = sqrt(s_v1sq * s_v2sq);
                if (cs_r > l_mx_csr) l_mx_csr = cs_r;

                vm_dft_separable(dr, cr, q_pows, C1, S1, dft_re, dft_im);
                for (int xi = 0; xi < cr; xi++) {
                    double a2 = dft_re[xi] * dft_re[xi] + dft_im[xi] * dft_im[xi];
                    double a_abs = sqrt(a2);
                    if (a_abs > l_mx_all) l_mx_all = a_abs;
                    if (xi == 0 && a_abs > l_mx_0) l_mx_0 = a_abs;
                    if (xi > 0 && a_abs > l_mx_nz) l_mx_nz = a_abs;
                    my_Fh[xi] += a2;
                    my_Fl4[xi] += a2 * a2;
                    if (my_col) my_col[(size_t)xi * (size_t)nc + (size_t)bi] += a2;
                }
            }
        }
        thr_mx_all[tid] = l_mx_all;
        thr_mx_0[tid]   = l_mx_0;
        thr_mx_nz[tid]  = l_mx_nz;
        thr_mx_csr[tid] = l_mx_csr;
        free(dft_re); free(dft_im);
    }

    for (int xi = 0; xi < cr; xi++) {
        double fh = 0.0, fl4 = 0.0;
        for (int t = 0; t < n_thr; t++) {
            fh  += thr_Fhat[(size_t)t * (size_t)cr + (size_t)xi];
            fl4 += thr_Fhat_l4[(size_t)t * (size_t)cr + (size_t)xi];
        }
        if (Fhat_out) Fhat_out[xi] = fh;
        if (Fhat_l4_out) Fhat_l4_out[xi] = fl4;
    }
    if (col_l2_out) {
        size_t csz = (size_t)cr * (size_t)nc;
        for (size_t j = 0; j < csz; j++) {
            double acc = 0.0;
            for (int t = 0; t < n_thr; t++) acc += thr_col_l2[(size_t)t * csz + j];
            col_l2_out[j] = acc;
        }
    }

    double g_all = 0.0, g_0 = 0.0, g_nz = 0.0, g_csr = 0.0;
    for (int t = 0; t < n_thr; t++) {
        if (thr_mx_all[t] > g_all) g_all = thr_mx_all[t];
        if (thr_mx_0[t]   > g_0)   g_0   = thr_mx_0[t];
        if (thr_mx_nz[t]  > g_nz)  g_nz  = thr_mx_nz[t];
        if (thr_mx_csr[t] > g_csr) g_csr = thr_mx_csr[t];
    }
    if (stats_out) {
        stats_out[0] = g_all;
        stats_out[1] = g_0;
        stats_out[2] = g_nz;
        stats_out[3] = g_csr;
        stats_out[4] = (double)n_cop_pairs;
    }

    if (thr_col_l2) free(thr_col_l2);
    free(thr_Fhat); free(thr_Fhat_l4);
    free(thr_mx_all); free(thr_mx_0); free(thr_mx_nz); free(thr_mx_csr);
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
    free(C1); free(S1);
}

typedef struct {
    int key;
    int r_idx;
    double wt;
} HitItem;

typedef struct {
    int8_t da;
    int32_t ai;
    int32_t bi;
    double c_ii;
    double lam_b;
} FacEntry;

static void sort_hits_by_key(HitItem *arr, int n) {
    for (int gap = n / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < n; i++) {
            HitItem tmp = arr[i];
            int j = i;
            while (j >= gap && arr[j - gap].key > tmp.key) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = tmp;
        }
    }
}

/*
 * Exact Q_2 = a_2 b_2 bilinear anatomy + a_2-CS & b_2-CS (Diag vs Off) across (P, P', xi):
 * out_stats[0..31] captures maxima, col averages, and exact Off/Diag ratios at xi=0 and xi!=0.
 */
void eval_a2b2_cs_anatomy_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w1_in, const int8_t *mu_all, const int32_t *lam_all,
    const double *c_II_all,
    int nr, const int *A_list, int nc, const int *B_list,
    double *out_stats
) {
    int q = g_ff.q, p = g_ff.p;
    int dq1 = n - d1, m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr];
    int nQ2 = q_pows[m2];
    int half_m2 = m2 / 2;

    double L2_cII[16] = {0};
    double L2_lam[16] = {0};
    for (int da = 2; da <= m2 - 2; da++) {
        int db = m2 - da;
        double sc = 0.0, sl = 0.0;
        int ca = q_pows[da], cb = q_pows[db];
        for (int ai = 0; ai < ca; ai++) {
            double cv = c_II_all[ca + ai];
            sc += cv * cv;
        }
        for (int bi = 0; bi < cb; bi++) {
            double lv = (double)lam_all[cb + bi];
            sl += lv * lv;
        }
        L2_cII[da] = sc;
        L2_lam[db] = sl;
    }

    /* Build sparse CSR factorization table of Q_2 in M_{m2} */
    int32_t *q2_cnt = (int32_t *)calloc((size_t)nQ2, sizeof(int32_t));
    for (int da = 2; da <= m2 - 2; da++) {
        int db = m2 - da;
        int ca = q_pows[da], cb = q_pows[db];
        for (int ai = 0; ai < ca; ai++) {
            if (c_II_all[ca + ai] == 0.0) continue;
            int ac[24];
            idx_to_monic(da, ai, ac);
            for (int bi = 0; bi < cb; bi++) {
                if (!lam_all[cb + bi]) continue;
                int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
                q2_cnt[q2i]++;
            }
        }
    }
    int32_t *q2_off = (int32_t *)malloc((size_t)(nQ2 + 1) * sizeof(int32_t));
    q2_off[0] = 0;
    for (int i = 0; i < nQ2; i++) q2_off[i + 1] = q2_off[i] + q2_cnt[i];
    int32_t tot_fac = q2_off[nQ2];
    FacEntry *facs = (FacEntry *)malloc((size_t)(tot_fac > 0 ? tot_fac : 1) * sizeof(FacEntry));
    memset(q2_cnt, 0, (size_t)nQ2 * sizeof(int32_t));
    for (int da = 2; da <= m2 - 2; da++) {
        int db = m2 - da;
        int ca = q_pows[da], cb = q_pows[db];
        for (int ai = 0; ai < ca; ai++) {
            double cv = c_II_all[ca + ai];
            if (cv == 0.0) continue;
            int ac[24];
            idx_to_monic(da, ai, ac);
            for (int bi = 0; bi < cb; bi++) {
                int lv = (int)lam_all[cb + bi];
                if (!lv) continue;
                int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
                int pos = q2_off[q2i] + q2_cnt[q2i]++;
                facs[pos].da = (int8_t)da;
                facs[pos].ai = ai;
                facs[pos].bi = bi;
                facs[pos].c_ii = cv;
                facs[pos].lam_b = (double)lv;
            }
        }
    }
    free(q2_cnt);

    double *C1 = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    for (int x = 0; x < q; x++) {
        for (int a = 0; a < q; a++) {
            int trv = g_ff.tr[g_ff.mul[x][a]];
            C1[x * q + a] = cos(two_pi_over_p * (double)trv);
            S1[x * q + a] = -sin(two_pi_over_p * (double)trv);
        }
    }

    int *r_coeffs = (int *)malloc((size_t)cr * (size_t)(dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = t % q; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    int *BR_lo = (int *)malloc((size_t)nc * (size_t)cr * (size_t)(d2 > 0 ? d2 : 1) * sizeof(int));
    int *BR_hi = (int *)malloc((size_t)nc * (size_t)cr * sizeof(int));
    #pragma omp parallel for schedule(static) if(nc >= 16)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int k = 0; k < d2; k++) { B[k] = idx % q; idx /= q; }
        B[d2] = 1;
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

    int *AR_c = (int *)malloc((size_t)nr * (size_t)cr * (size_t)m2 * sizeof(int));
    #pragma omp parallel for schedule(static) if(nr >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int k = 0; k < d1; k++) { A[k] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int ri = 0; ri < cr; ri++) {
            const int *R = r_coeffs + ri * (dr + 1);
            int prod[24] = {0};
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j <= dr; j++) if (R[j]) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][R[j]]];
                }
            }
            size_t base = ((size_t)ai * (size_t)cr + (size_t)ri) * (size_t)m2;
            for (int k = 0; k < m2; k++) AR_c[base + (size_t)k] = prod[k];
        }
    }

    int *sub_tab = (int *)malloc((size_t)cr * (size_t)cr * sizeof(int));
    for (int r1 = 0; r1 < cr; r1++) {
        int d_a[16] = {0}, x1 = r1;
        for (int k = 0; k < dr; k++) { d_a[k] = x1 % q; x1 /= q; }
        for (int r2 = 0; r2 < cr; r2++) {
            int x2 = r2, ti = 0, pw = 1;
            for (int k = 0; k < dr; k++) {
                int bdig = x2 % q; x2 /= q;
                ti += g_ff.sub[d_a[k]][bdig] * pw;
                pw *= q;
            }
            sub_tab[r1 * cr + r2] = ti;
        }
    }

    int n_thr = 1;
    #ifdef _OPENMP
    n_thr = omp_get_max_threads();
    #endif
    if (n_thr < 1) n_thr = 1;

    /* Per-thread accumulators (32 doubles per thread) */
    const int NST = 32;
    double *thr_mx = (double *)calloc((size_t)n_thr * (size_t)NST, sizeof(double));
    /* col_cs_a2_le2[xi * nc + bi] and col_cs_hyb[xi * nc + bi] */
    double *thr_col_a2 = (double *)calloc((size_t)n_thr * (size_t)cr * (size_t)nc, sizeof(double));
    double *thr_col_hyb = (double *)calloc((size_t)n_thr * (size_t)cr * (size_t)nc, sizeof(double));
    double *thr_col_dg = (double *)calloc((size_t)n_thr * (size_t)nc, sizeof(double));

    int64_t n_cop_pairs = 0;
    int64_t n_db_le_d1_hits = 0;
    double sum_off_viol_on_dble = 0.0;

    #pragma omp parallel reduction(+:n_cop_pairs,n_db_le_d1_hits,sum_off_viol_on_dble)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_mx = thr_mx + (size_t)tid * (size_t)NST;
        double *my_ca2 = thr_col_a2 + (size_t)tid * (size_t)cr * (size_t)nc;
        double *my_chyb = thr_col_hyb + (size_t)tid * (size_t)cr * (size_t)nc;
        double *my_cdg = thr_col_dg + (size_t)tid * (size_t)nc;

        int max_hits = cr * 8 + 16;
        HitItem *hits_a = (HitItem *)malloc((size_t)max_hits * sizeof(HitItem));
        HitItem *hits_b = (HitItem *)malloc((size_t)max_hits * sizeof(HitItem));

        double *c_re = (double *)malloc((size_t)cr * sizeof(double));
        double *c_im = (double *)malloc((size_t)cr * sizeof(double));
        double *f_le_re = (double *)malloc((size_t)cr * sizeof(double));
        double *f_le_im = (double *)malloc((size_t)cr * sizeof(double));
        double *f_gt_re = (double *)malloc((size_t)cr * sizeof(double));
        double *f_gt_im = (double *)malloc((size_t)cr * sizeof(double));

        double *a2_sum_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *a2_off_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *b2_sum_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *b2_off_xi = (double *)malloc((size_t)cr * sizeof(double));

        double *cs_a2_le = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_a2_all = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_b2_gt = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_b2_le = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_b2_all = (double *)malloc((size_t)cr * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
            A[d1] = 1;
            const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)m2;

            for (int bi = 0; bi < nc; bi++) {
                int B[24] = {0}, idx2 = B_list[bi];
                for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
                B[d2] = 1;
                int g[24], s[24], ds = -1;
                if (p_xgcd(A, d1, B, d2, g, s, &ds) != 0) continue;
                n_cop_pairs += 1;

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

                /* Check gcd(Q_2^*, P) == 1 (i.e. gcd(H, P) == 1) */
                int ghp[24], shp[24], dshp = -1;
                int d_gcd_hp = p_xgcd(h_c, dh, A, d1, ghp, shp, &dshp);
                int q2_cop_P = (d_gcd_hp == 0) ? 1 : 0;

                const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)(d2 > 0 ? d2 : 1);
                const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

                int r_q2[1024];
                double r_w1[1024];
                for (int ri = 0; ri < cr; ri++) {
                    const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                    int idx_q1 = br_hi_row[ri], pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    const int *ar = AR_row + (size_t)ri * (size_t)m2;
                    int idx_q2 = 0, pw2 = 1;
                    for (int k = 0; k < m2; k++) {
                        idx_q2 += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    r_q2[ri] = idx_q2;
                    r_w1[ri] = w1_in ? w1_in[idx_q1] : 1.0;
                }

                memset(f_le_re, 0, (size_t)cr * sizeof(double));
                memset(f_le_im, 0, (size_t)cr * sizeof(double));
                memset(f_gt_re, 0, (size_t)cr * sizeof(double));
                memset(f_gt_im, 0, (size_t)cr * sizeof(double));
                memset(cs_a2_le, 0, (size_t)cr * sizeof(double));
                memset(cs_a2_all, 0, (size_t)cr * sizeof(double));
                memset(cs_b2_gt, 0, (size_t)cr * sizeof(double));
                memset(cs_b2_le, 0, (size_t)cr * sizeof(double));
                memset(cs_b2_all, 0, (size_t)cr * sizeof(double));

                double cs_a2_le_diag = 0.0, cs_a2_all_diag = 0.0;
                double cs_b2_gt_diag = 0.0, cs_b2_le_diag = 0.0, cs_b2_all_diag = 0.0;
                double inv_m2 = 1.0 / (double)m2;

                double sum_a2_diag_le = 0.0, sum_a2_off0_le = 0.0, sum_a2_offnz_max_le = 0.0;
                double sum_a2_off0_abs_le = 0.0;

                for (int da = 2; da <= m2 - 2; da++) {
                    int db = m2 - da;
                    int nh = 0;
                    for (int ri = 0; ri < cr; ri++) {
                        double w1 = r_w1[ri];
                        if (w1 == 0.0) continue;
                        int q2i = r_q2[ri];
                        for (int k = q2_off[q2i]; k < q2_off[q2i + 1]; k++) {
                            if (facs[k].da != da) continue;
                            double fv = -w1 * facs[k].c_ii * facs[k].lam_b * inv_m2;
                            if (da <= half_m2) f_le_re[ri] += fv;
                            else               f_gt_re[ri] += fv;
                            hits_a[nh].key = facs[k].ai;
                            hits_a[nh].r_idx = ri;
                            hits_a[nh].wt = w1 * facs[k].lam_b;
                            hits_b[nh].key = facs[k].bi;
                            hits_b[nh].r_idx = ri;
                            hits_b[nh].wt = w1 * facs[k].c_ii;
                            nh++;
                        }
                    }

                    /* a_2-CS autocorrelation */
                    double diag_a2 = 0.0;
                    memset(c_re, 0, (size_t)cr * sizeof(double));
                    memset(c_im, 0, (size_t)cr * sizeof(double));
                    if (nh > 0) {
                        sort_hits_by_key(hits_a, nh);
                        int pos = 0;
                        while (pos < nh) {
                            int end = pos + 1;
                            int kcur = hits_a[pos].key;
                            while (end < nh && hits_a[end].key == kcur) end++;
                            for (int u = pos; u < end; u++) {
                                double wu = hits_a[u].wt;
                                int ru = hits_a[u].r_idx;
                                diag_a2 += wu * wu;
                                c_re[0] += wu * wu;
                                const int *st_row = sub_tab + ru * cr;
                                for (int v = pos; v < end; v++) {
                                    if (u == v) continue;
                                    int t = st_row[hits_a[v].r_idx];
                                    c_re[t] += wu * hits_a[v].wt;
                                }
                            }
                            pos = end;
                        }
                    }
                    vm_dft_separable(dr, cr, q_pows, C1, S1, c_re, c_im);
                    double max_off_nz = 0.0;
                    for (int xi = 0; xi < cr; xi++) {
                        double tot_xi = c_re[xi];
                        if (tot_xi < 0.0) tot_xi = 0.0;
                        a2_sum_xi[xi] = tot_xi;
                        double off_xi = tot_xi - diag_a2;
                        a2_off_xi[xi] = off_xi;
                        if (xi > 0 && fabs(off_xi) > max_off_nz) max_off_nz = fabs(off_xi);
                    }
                    if (q2_cop_P && db <= d1) {
                        n_db_le_d1_hits++;
                        for (int xi = 0; xi < cr; xi++) {
                            double df = fabs(a2_off_xi[xi]);
                            if (df > sum_off_viol_on_dble) sum_off_viol_on_dble = df;
                        }
                    }

                    double l2a = L2_cII[da];
                    double d_term_a = sqrt(l2a * diag_a2) * inv_m2;
                    cs_a2_all_diag += d_term_a;
                    if (da <= half_m2) {
                        cs_a2_le_diag += d_term_a;
                        sum_a2_diag_le += diag_a2;
                        sum_a2_off0_le += a2_off_xi[0];
                        sum_a2_off0_abs_le += fabs(a2_off_xi[0]);
                        sum_a2_offnz_max_le += max_off_nz;
                    }
                    for (int xi = 0; xi < cr; xi++) {
                        double term = sqrt(l2a * a2_sum_xi[xi]) * inv_m2;
                        cs_a2_all[xi] += term;
                        if (da <= half_m2) cs_a2_le[xi] += term;
                    }

                    /* b_2-CS autocorrelation */
                    double diag_b2 = 0.0;
                    memset(c_re, 0, (size_t)cr * sizeof(double));
                    memset(c_im, 0, (size_t)cr * sizeof(double));
                    if (nh > 0) {
                        sort_hits_by_key(hits_b, nh);
                        int pos = 0;
                        while (pos < nh) {
                            int end = pos + 1;
                            int kcur = hits_b[pos].key;
                            while (end < nh && hits_b[end].key == kcur) end++;
                            for (int u = pos; u < end; u++) {
                                double wu = hits_b[u].wt;
                                int ru = hits_b[u].r_idx;
                                diag_b2 += wu * wu;
                                c_re[0] += wu * wu;
                                const int *st_row = sub_tab + ru * cr;
                                for (int v = pos; v < end; v++) {
                                    if (u == v) continue;
                                    int t = st_row[hits_b[v].r_idx];
                                    c_re[t] += wu * hits_b[v].wt;
                                }
                            }
                            pos = end;
                        }
                    }
                    vm_dft_separable(dr, cr, q_pows, C1, S1, c_re, c_im);
                    for (int xi = 0; xi < cr; xi++) {
                        double tot_xi = c_re[xi];
                        if (tot_xi < 0.0) tot_xi = 0.0;
                        b2_sum_xi[xi] = tot_xi;
                        b2_off_xi[xi] = tot_xi - diag_b2;
                    }
                    double l2b = L2_lam[db];
                    double d_term_b = sqrt(l2b * diag_b2) * inv_m2;
                    cs_b2_all_diag += d_term_b;
                    if (da > half_m2) cs_b2_gt_diag += d_term_b;
                    else              cs_b2_le_diag += d_term_b;
                    for (int xi = 0; xi < cr; xi++) {
                        double term = sqrt(l2b * b2_sum_xi[xi]) * inv_m2;
                        cs_b2_all[xi] += term;
                        if (da > half_m2) cs_b2_gt[xi] += term;
                        else              cs_b2_le[xi] += term;
                    }
                }

                vm_dft_separable(dr, cr, q_pows, C1, S1, f_le_re, f_le_im);
                vm_dft_separable(dr, cr, q_pows, C1, S1, f_gt_re, f_gt_im);

                if (cs_a2_le_diag > my_mx[0]) my_mx[0] = cs_a2_le_diag;
                if (cs_a2_all_diag > my_mx[1]) my_mx[1] = cs_a2_all_diag;
                if (cs_b2_gt_diag > my_mx[2]) my_mx[2] = cs_b2_gt_diag;
                if (cs_b2_le_diag > my_mx[3]) my_mx[3] = cs_b2_le_diag;
                if (cs_a2_le_diag + cs_b2_gt_diag > my_mx[4]) my_mx[4] = cs_a2_le_diag + cs_b2_gt_diag;

                my_cdg[bi] += cs_a2_le_diag * cs_a2_le_diag;

                if (sum_a2_diag_le > 1e-15) {
                    double r0 = fabs(sum_a2_off0_le) / sum_a2_diag_le;
                    double rnz = sum_a2_offnz_max_le / sum_a2_diag_le;
                    if (r0 > my_mx[20]) my_mx[20] = r0;
                    if (rnz > my_mx[21]) my_mx[21] = rnz;
                    if (sum_a2_off0_abs_le > 1e-15) {
                        double p_rat = sum_a2_offnz_max_le / sum_a2_off0_abs_le;
                        if (p_rat > my_mx[22]) my_mx[22] = p_rat;
                    }
                }

                for (int xi = 0; xi < cr; xi++) {
                    double fle = hypot(f_le_re[xi], f_le_im[xi]);
                    double fgt = hypot(f_gt_re[xi], f_gt_im[xi]);
                    double fall = hypot(f_le_re[xi] + f_gt_re[xi], f_le_im[xi] + f_gt_im[xi]);

                    if (fall > my_mx[5]) my_mx[5] = fall;
                    if (fle > my_mx[6])  my_mx[6] = fle;
                    if (fgt > my_mx[7])  my_mx[7] = fgt;

                    if (cs_a2_le[xi] > my_mx[8])  my_mx[8] = cs_a2_le[xi];
                    if (cs_a2_all[xi] > my_mx[9]) my_mx[9] = cs_a2_all[xi];
                    if (cs_b2_gt[xi] > my_mx[10]) my_mx[10] = cs_b2_gt[xi];
                    if (cs_b2_le[xi] > my_mx[11]) my_mx[11] = cs_b2_le[xi];
                    double ch = cs_a2_le[xi] + cs_b2_gt[xi];
                    if (ch > my_mx[12]) my_mx[12] = ch;

                    if (xi == 0) {
                        if (fall > my_mx[13]) my_mx[13] = fall;
                        if (cs_a2_le[0] > my_mx[14]) my_mx[14] = cs_a2_le[0];
                        if (cs_b2_gt[0] > my_mx[15]) my_mx[15] = cs_b2_gt[0];
                        if (ch > my_mx[16]) my_mx[16] = ch;
                    } else {
                        if (fall > my_mx[17]) my_mx[17] = fall;
                        if (cs_a2_le[xi] > my_mx[18]) my_mx[18] = cs_a2_le[xi];
                        if (ch > my_mx[19]) my_mx[19] = ch;
                    }
                    my_ca2[(size_t)xi * (size_t)nc + (size_t)bi] += cs_a2_le[xi] * cs_a2_le[xi];
                    my_chyb[(size_t)xi * (size_t)nc + (size_t)bi] += ch * ch;
                }
            }
        }
        free(hits_a); free(hits_b);
        free(c_re); free(c_im);
        free(f_le_re); free(f_le_im); free(f_gt_re); free(f_gt_im);
        free(a2_sum_xi); free(a2_off_xi); free(b2_sum_xi); free(b2_off_xi);
        free(cs_a2_le); free(cs_a2_all); free(cs_b2_gt); free(cs_b2_le); free(cs_b2_all);
    }

    for (int k = 0; k < 25; k++) {
        double gmx = 0.0;
        for (int t = 0; t < n_thr; t++) {
            double v = thr_mx[(size_t)t * (size_t)NST + (size_t)k];
            if (v > gmx) gmx = v;
        }
        out_stats[k] = gmx;
    }

    double max_col_a2 = 0.0, max_col_hyb = 0.0, max_col_dg = 0.0;
    size_t csz = (size_t)cr * (size_t)nc;
    for (size_t j = 0; j < csz; j++) {
        double a2v = 0.0, hv = 0.0;
        for (int t = 0; t < n_thr; t++) {
            a2v += thr_col_a2[(size_t)t * csz + j];
            hv  += thr_col_hyb[(size_t)t * csz + j];
        }
        if (a2v > max_col_a2) max_col_a2 = a2v;
        if (hv  > max_col_hyb) max_col_hyb = hv;
    }
    for (int bi = 0; bi < nc; bi++) {
        double dv = 0.0;
        for (int t = 0; t < n_thr; t++) dv += thr_col_dg[(size_t)t * (size_t)nc + (size_t)bi];
        if (dv > max_col_dg) max_col_dg = dv;
    }
    out_stats[25] = max_col_a2;
    out_stats[26] = max_col_hyb;
    out_stats[27] = max_col_dg;
    out_stats[28] = (double)n_cop_pairs;
    out_stats[29] = (double)n_db_le_d1_hits;
    out_stats[30] = sum_off_viol_on_dble;

    free(thr_mx); free(thr_col_a2); free(thr_col_hyb); free(thr_col_dg);
    free(q2_off); free(facs);
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c); free(sub_tab);
    free(C1); free(S1);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, & C99/OpenMP Engine Helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    k = 3
    while k * k <= n:
        if n % k == 0:
            return False
        k += 2
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0 and is_prime(p):
            return p
    return q


def odd_qs_up_to(lim: int) -> List[int]:
    out: List[int] = []
    for n in range(3, lim + 1, 2):
        p = prime_base(n)
        t = n
        while t % p == 0:
            t //= p
        if t == 1:
            out.append(n)
    return out


def pi_q_exact(q: int, d: int) -> int:
    mu = [0] * (d + 1)
    mu[1] = 1
    for i in range(1, d + 1):
        for j in range(2 * i, d + 1, i):
            mu[j] -= mu[i]
    return sum(mu[k] * (q ** (d // k)) for k in range(1, d + 1) if d % k == 0) // d


def m1_rough_count_exact(q: int, d: int) -> int:
    if d <= 0:
        return 1
    lim = min(d, q)
    tot = 0
    for j in range(lim + 1):
        sign = -1 if (j & 1) else 1
        tot += sign * math.comb(q, j) * (q ** (d - j))
    return tot


def phi1_frac(q: int) -> Fraction:
    return Fraction(q - 1, q) ** q


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    num, den = exp_frac.numerator, exp_frac.denominator
    rhs = base_int ** (num * p)
    lhs = q_val ** (den * (p - 1))
    return (rhs < lhs), rhs, lhs


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    r = Fraction(3, 4) / (1 - M)
    if r <= 1:
        rhs = 4 ** p
        lhs = q_val ** (p - 1)
        return (rhs < lhs), rhs, lhs
    if r <= 2:
        u, v = r.numerator, r.denominator
        rhs = 3 ** ((2 * u - v) * 2 * p)
        lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
        return (rhs < lhs), rhs, lhs
    raise ValueError("M > 5/8")


def eval_res66_per_t_frac(x1: Fraction, x2: Fraction, alpha: Fraction, oriented: bool = True) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    x2_eff = xmin if oriented else x2
    eff_alpha = min(m, alpha)
    sav_s2 = eff_alpha / 2
    q0_s2 = (x2_eff / sav_s2) if sav_s2 > 0 else Fraction(10**9, 1)
    gap = max(Fraction(0, 1), m - alpha)
    return {
        "m": m,
        "xmin": xmin,
        "alpha": alpha,
        "gap": gap,
        "exp_s2": 1 + gap,
        "sav_s2": sav_s2,
        "q0_s2": q0_s2,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class FiniteFieldPy:
    """Exact arithmetic over F_q (odd q <= 32, primes and prime powers)."""

    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        a = 0
        t = q
        while t > 1:
            t //= self.p
            a += 1
        self.a = a
        if a == 1:
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
            self.frob = list(range(q))
            self.tr = list(range(q))
        else:
            irred = self._find_irred(self.p, a)
            elems = []
            for x in range(q):
                c = []
                tmp = x
                for _ in range(a):
                    c.append(tmp % self.p)
                    tmp //= self.p
                elems.append(c)

            def to_int(c: Sequence[int]) -> int:
                v, pw = 0, 1
                for ci in c:
                    v += (ci % self.p) * pw
                    pw *= self.p
                return v

            def mul_mod(c1: Sequence[int], c2: Sequence[int]) -> int:
                prod = [0] * (2 * a)
                for i, v1 in enumerate(c1):
                    for j, v2 in enumerate(c2):
                        prod[i + j] = (prod[i + j] + v1 * v2) % self.p
                for deg in range(2 * a - 1, a - 1, -1):
                    coef = prod[deg]
                    if coef:
                        sh = deg - a
                        for k in range(a + 1):
                            prod[sh + k] = (prod[sh + k] - coef * irred[k]) % self.p
                return to_int(prod[:a])

            self.add = [[to_int([(elems[i][k] + elems[j][k]) % self.p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.sub = [[to_int([(elems[i][k] - elems[j][k]) % self.p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.mul = [[mul_mod(elems[i], elems[j]) for j in range(q)] for i in range(q)]
            self.frob = [0] * q
            for i in range(q):
                cur = 1
                for _ in range(self.p):
                    cur = self.mul[cur][i]
                self.frob[i] = cur
            self.tr = [0] * q
            for i in range(q):
                s = 0
                cur = i
                for _ in range(a):
                    s = self.add[s][cur]
                    cur = self.frob[cur]
                self.tr[i] = s

        self.neg = [self.sub[0][i] for i in range(q)]
        self.inv = [0] * q
        for i in range(1, q):
            for j in range(1, q):
                if self.mul[i][j] == 1:
                    self.inv[i] = j
                    break
        self.chi = [0] * q
        sq = {self.mul[x][x] for x in range(1, q)}
        for x in range(1, q):
            self.chi[x] = 1 if x in sq else -1

    @staticmethod
    def _find_irred(p: int, a: int) -> List[int]:
        def pmod(f: List[int], g: List[int]) -> List[int]:
            r = list(f)
            dg = len(g) - 1
            while len(r) - 1 >= dg:
                if r[-1]:
                    sh = len(r) - 1 - dg
                    c = (r[-1] * pow(g[-1], p - 2, p)) % p
                    for i in range(dg + 1):
                        r[sh + i] = (r[sh + i] - c * g[i]) % p
                r.pop()
            while r and r[-1] == 0:
                r.pop()
            return r

        for idx in range(p ** a):
            c = []
            t = idx
            for _ in range(a):
                c.append(t % p)
                t //= p
            f = c + [1]
            if f[0] == 0:
                continue
            ok = True
            for d in range(1, a // 2 + 1):
                for j in range(p ** d):
                    gc = []
                    tj = j
                    for _ in range(d):
                        gc.append(tj % p)
                        tj //= p
                    g = gc + [1]
                    if not pmod(f, g):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return f
        raise RuntimeError("No irred found")

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            if va == 0:
                continue
            for j, vb in enumerate(b):
                if vb != 0:
                    out[i + j] = self.add[out[i + j]][self.mul[va][vb]]
        return self.poly_strip(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        bp = self.poly_strip(b)
        db = len(bp) - 1
        if len(rem) - 1 < db:
            return [], rem
        ilb = self.inv[bp[db]]
        qo = [0] * (len(rem) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][ilb]
            qo[sh] = coef
            for i in range(db + 1):
                if bp[i]:
                    rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][bp[i]]]
            rem = self.poly_strip(rem)
        return self.poly_strip(qo), rem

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
            q_p, r_p = self.poly_divmod(r0, r1)
            r0, r1 = r1, r_p
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q_p, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q_p, t1))
        if not r0:
            return [], [], []
        il = self.inv[r0[-1]]
        return (
            [self.mul[c][il] for c in r0],
            [self.mul[c][il] for c in s0],
            [self.mul[c][il] for c in t0],
        )

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        if len(a) <= 1:
            return []
        out = []
        for k in range(1, len(a)):
            km = k % self.p
            out.append(self.mul[a[k]][km] if km else 0)
        return self.poly_strip(out)

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        rem = self.poly_strip(f)
        if len(rem) <= 1:
            return []
        il = self.inv[rem[-1]]
        rem = [self.mul[c][il] for c in rem]

        def powmod_x(xp: List[int]) -> List[int]:
            res = [1]
            base = list(xp)
            e = self.q
            while e > 0:
                if e & 1:
                    _, res = self.poly_divmod(self.poly_mul(res, base), rem)
                e >>= 1
                if e > 0:
                    _, base = self.poly_divmod(self.poly_mul(base, base), rem)
            return res

        degs: List[int] = []
        xp = self.poly_divmod([0, 1], rem)[1]
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = powmod_x(xp)
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), rem)
            while len(g) - 1 > 0:
                for _ in range((len(g) - 1) // k):
                    degs.append(k)
                rem, _ = self.poly_divmod(rem, g)
                g = self.poly_gcd(rem, g)
            xp = self.poly_divmod(xp, rem)[1] if len(rem) - 1 > 0 else []
            k += 1
        if len(rem) - 1 > 0:
            degs.append(len(rem) - 1)
        return sorted(degs)

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        c[d] = 1
        return c

    def deg_lt_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * d
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        return self.poly_strip(c)

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        q = self.q
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= q
        return idx


class MultiFieldVmDFTEngine:
    """Manages compiled C99 + OpenMP DLL inside `tempfile.TemporaryDirectory()`."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp210_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng210.c")
        dll_path = os.path.join(self._tmpdir, "eng210.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-march=native", "-ffast-math", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{res.stderr}")
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(dll_path)
        self._bind()
        self._active_q: int | None = None
        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._d0_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._uk_cache: Dict[Tuple[int, int, int], Any] = {}
        self._vgh_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)
        i64_p = ctypes.POINTER(ctypes.c_int64)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_d0_mask_c.argtypes = [ctypes.c_int, i_p, u8_p]
        L.build_uk_rough_weights_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, d_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_split_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_fhat_ablation_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, d_p, d_p,
        ]
        L.eval_a2b2_cs_anatomy_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i8_p, i32_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p,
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
            frob_a = (ctypes.c_int * q)(*ff.frob)
            tr_a = (ctypes.c_int * q)(*ff.tr)
            chi_a = (ctypes.c_int * q)(*ff.chi)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, frob_a, tr_a, chi_a)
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

    def get_d0_mask(self, q: int, d: int) -> Dict[str, Any]:
        key = (q, d)
        if key in self._d0_cache:
            return self._d0_cache[key]
        sv = self.get_sieve(q, max(d, 4))
        cd = sv["q_pows"][d]
        mask = (ctypes.c_uint8 * cd)()
        self.lib.build_d0_mask_c(d, sv["c_qp"], mask)
        m1_arr = (ctypes.c_double * cd)(*[1.0 if mask[i] else 0.0 for i in range(cd)])
        cnt = int(sum(mask[i] for i in range(cd)))
        res = {"mask": mask, "m1_arr": m1_arr, "count": cnt, "cd": cd}
        self._d0_cache[key] = res
        return res

    def get_uk_weights(self, q: int, d: int, K_max: int) -> Any:
        key = (q, d, K_max)
        if key in self._uk_cache:
            return self._uk_cache[key]
        sv = self.get_sieve(q, max(d, 4))
        cd = sv["q_pows"][d]
        arr = (ctypes.c_double * cd)()
        self.lib.build_uk_rough_weights_c(d, K_max, sv["c_qp"], arr)
        self._uk_cache[key] = arr
        return arr

    def get_vaughan_weights(self, q: int, Y: int, U: int = 1, V: int = 1) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        self.set_q(q)
        sv = self.get_sieve(q, max(Y, 4))
        qp = sv["q_pows"]
        nY = qp[Y]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        w_II_le = (ctypes.c_double * nY)()
        w_II_gt = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_split_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, w_II_le, w_II_gt, c_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10

        w_II_abs = (ctypes.c_double * nY)(*[abs(float(w_II[i])) for i in range(nY)])
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY, "irrY": pi_q_exact(q, Y),
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II,
            "w_II_le": w_II_le, "w_II_gt": w_II_gt,
            "w_II_abs": w_II_abs, "c_II": c_II,
            "max_err": float(max_err.value),
        }
        self._vgh_cache[key] = res
        return res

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
        try:
            self._tmpdir_obj.cleanup()
        except Exception:
            shutil.rmtree(self._tmpdir, ignore_errors=True)


def rough_monic_indices_fast(eng: MultiFieldVmDFTEngine, sv: Dict[str, Any], q: int, d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    if D0 >= d:
        return []
    if D0 == 1:
        m = eng.get_d0_mask(q, d)["mask"]
        return [i for i in range(qp[d]) if m[i]]
    ff = eng.set_q(q)
    sm = [
        ff.monic_to_coeffs(dp, idx)
        for dp in range(1, D0 + 1)
        for idx in range(qp[dp])
        if sv["irr"][qp[dp] + idx] == 1
    ]
    return [
        idx for idx in range(qp[d])
        if all(ff.poly_divmod(ff.monic_to_coeffs(d, idx), p)[1] for p in sm)
    ]


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    cand = [1, 1] + [0] * (n - 2) + [two]
    if ff.poly_deriv(cand) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(cand)):
        return cand
    for c_hi in (0, 1):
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
                    if ff.poly_deriv(H) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(H)):
                        return H
    return cand


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    H = [0] * (n + 1)
    H[n] = 2 % ff.p
    return H


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> Tuple[List[int], List[int]]:
    qp = sv["q_pows"]
    two = 2 % ff.p
    p2_0 = ff.monic_to_coeffs(2, next(i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1))
    if n >= 8:
        r_co = [1, 1, 0, 0, 1] if n == 8 else ([1, 1] + [0] * (n - 6) + [1])
        H = [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)]
        return H, p2_0
    r_co = [1] + [0] * (n - 3) + [1]
    H = [ff.mul[two][c] for c in ff.poly_mul(p2_0, r_co)]
    return H, p2_0


def make_H_by_mode(ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
    if h_mode == "H_nw":
        return make_nonwild_goldbach_H(ff, n, max(d1, d2))
    if h_mode == "H_w":
        return make_wild_goldbach_H(ff, n)
    H, _ = make_sq_goldbach_H(ff, sv, n)
    return H


def run_fhat_ablation(
    eng: MultiFieldVmDFTEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    w1_ptr: Any, w2_ptr: Any, D0: int = 1,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    qp = sv["q_pows"]
    A1 = rough_monic_indices_fast(eng, sv, q, d1, D0)
    B1 = rough_monic_indices_fast(eng, sv, q, d2, D0)
    nr, nc = len(A1), len(B1)
    cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
    H = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
    cm = qp[m_deg]

    Fhat = (ctypes.c_double * cm)()
    Fhat_l4 = (ctypes.c_double * cm)()
    col_l2 = (ctypes.c_double * (cm * nc))()
    stats = (ctypes.c_double * 5)()
    eng.lib.eval_fhat_ablation_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w1_ptr, w2_ptr, nr, cA, nc, cB,
        Fhat, Fhat_l4, col_l2, stats
    )

    fh_l = [float(Fhat[i]) for i in range(cm)]
    l4_l = [float(Fhat_l4[i]) for i in range(cm)]
    col_l = [float(col_l2[i]) for i in range(cm * nc)]
    n_cop = max(1, int(round(float(stats[4]))))

    q_m2 = float(q) ** (0.5 * m_deg)
    q_nm = float(q ** (n - m_deg))
    q_d1m = float(q ** (d1 + m_deg))
    e_fh = sum(fh_l) / float(cm)
    col_mean = max(1e-30, e_fh / max(1, nc))

    l4_ratios = [l4_l[xi] / max(1e-30, fh_l[xi] ** 2) for xi in range(cm)]
    l4_0 = l4_ratios[0]
    l4_max_nz = max(l4_ratios[1:]) if cm > 1 else l4_0
    kurt_0 = n_cop * l4_0
    kurt_max_nz = n_cop * l4_max_nz

    max_col_all = max(col_l) if col_l else 0.0
    max_col_nz = max(col_l[nc:]) if cm > 1 and col_l else max_col_all

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m1": y1, "m2": y2, "tgt": h_mode,
        "cm": cm, "nr": nr, "nc": nc, "n_cop": n_cop,
        "max_fhat_qm2": float(stats[0]) / q_m2,
        "max_fhat0_qm2": float(stats[1]) / q_m2,
        "max_fhatnz_qm2": float(stats[2]) / q_m2,
        "max_csr_qm2": float(stats[3]) / q_m2,
        "e_fh": e_fh,
        "fh0_e": fh_l[0] / max(1e-30, e_fh),
        "max_fh_e": max(fh_l) / max(1e-30, e_fh),
        "col_over_qnm": max_col_all / q_nm,
        "col_nz_over_qnm": max_col_nz / q_nm,
        "col_over_qd1m": max_col_all / q_d1m,
        "col_over_mean": max_col_all / col_mean,
        "kurt_0": kurt_0, "kurt_max_nz": kurt_max_nz,
    }


def run_a2b2_cs_anatomy(
    eng: MultiFieldVmDFTEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    w1_ptr: Any, D0: int = 1,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
    A1 = rough_monic_indices_fast(eng, sv, q, d1, D0)
    B1 = rough_monic_indices_fast(eng, sv, q, d2, D0)
    nr, nc = len(A1), len(B1)
    cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
    H = make_H_by_mode(ff, sv, n, d1, d2, h_mode)

    st = (ctypes.c_double * 32)()
    eng.lib.eval_a2b2_cs_anatomy_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w1_ptr, sv["mu"], sv["lam"], vg2["c_II"],
        nr, cA, nc, cB, st
    )

    q_m2 = float(q) ** (0.5 * m_deg)
    q_d1m = float(q ** (d1 + m_deg))
    q_nm = float(q ** (n - m_deg))
    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m1": y1, "m2": y2, "tgt": h_mode,
        "cs_a2_le_diag_qm2": float(st[0]) / q_m2,
        "cs_a2_all_diag_qm2": float(st[1]) / q_m2,
        "cs_b2_gt_diag_qm2": float(st[2]) / q_m2,
        "cs_b2_le_diag_qm2": float(st[3]) / q_m2,
        "cs_hyb_diag_qm2": float(st[4]) / q_m2,
        "f_all_qm2": float(st[5]) / q_m2,
        "f_le_qm2": float(st[6]) / q_m2,
        "f_gt_qm2": float(st[7]) / q_m2,
        "cs_a2_le_qm2": float(st[8]) / q_m2,
        "cs_a2_all_qm2": float(st[9]) / q_m2,
        "cs_b2_gt_qm2": float(st[10]) / q_m2,
        "cs_b2_le_qm2": float(st[11]) / q_m2,
        "cs_hyb_qm2": float(st[12]) / q_m2,
        "f_0_qm2": float(st[13]) / q_m2,
        "cs_a2_le_0_qm2": float(st[14]) / q_m2,
        "cs_b2_gt_0_qm2": float(st[15]) / q_m2,
        "cs_hyb_0_qm2": float(st[16]) / q_m2,
        "f_nz_qm2": float(st[17]) / q_m2,
        "cs_a2_le_nz_qm2": float(st[18]) / q_m2,
        "cs_hyb_nz_qm2": float(st[19]) / q_m2,
        "off0_over_diag": float(st[20]),
        "offnz_over_diag": float(st[21]),
        "offnz_over_off0": float(st[22]),
        "col_cs_a2_over_qd1m": float(st[25]) / q_d1m,
        "col_cs_hyb_over_qd1m": float(st[26]) / q_d1m,
        "col_cs_dg_over_qd1m": float(st[27]) / q_d1m,
        "col_cs_a2_over_qnm": float(st[25]) / q_nm,
        "n_cop": int(round(float(st[28]))),
        "n_db_le_d1_hits": int(round(float(st[29]))),
        "off_viol_on_dble": float(st[30]),
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 28 Checks) & Finite-Field Exactness
# ---------------------------------------------------------------------------

def exact_qomega_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
    """Exact p-th root-of-unity value psi_a(b) for prime q = p in Q(zeta_p) basis (1, zeta, ..., zeta^{p-2})."""
    assert ff.a == 1
    p = ff.p
    acc = 0
    for k in range(m_deg):
        va = a_coeffs[k] if k < len(a_coeffs) else 0
        vb = b_coeffs[k] if k < len(b_coeffs) else 0
        acc = (acc + va * vb) % p
    e = (p - acc) % p  # exp(-2*pi*i * acc / p) = zeta_p^{p - acc}
    vec = [Fraction(0, 1)] * (p - 1)
    if e < p - 1:
        vec[e] = Fraction(1, 1)
    else:
        for j in range(p - 1):
            vec[j] = Fraction(-1, 1)
    return tuple(vec)


def qcyc_add(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a + b for a, b in zip(x, y))


def qcyc_scale(s: Fraction, x: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(s * a for a in x)


def qcyc_mul(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    """Exact multiplication in Q[zeta_p] / (1 + zeta + ... + zeta^{p-1})."""
    deg = p - 1
    raw = [Fraction(0, 1)] * (2 * deg - 1)
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            raw[i + j] += a * b
    # Reduce exponents >= p-1 using zeta^{p-1} = -1 - zeta - ... - zeta^{p-2} and zeta^p = 1
    out = [Fraction(0, 1)] * deg
    for k, v in enumerate(raw):
        r = k % p
        if r < deg:
            out[r] += v
        else:
            for j in range(deg):
                out[j] -= v
    return tuple(out)


def qcyc_conj(x: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    """Complex conjugate in Q(zeta_p): zeta^j -> zeta^{p-j}."""
    deg = p - 1
    out = [Fraction(0, 1)] * deg
    out[0] += x[0]
    for j in range(1, deg):
        e = p - j
        if e < deg:
            out[e] += x[j]
        else:
            for k in range(deg):
                out[k] -= x[j]
    return tuple(out)


def qcyc_norm2(x: Tuple[Fraction, ...], p: int) -> Fraction:
    """Exact real-rational |x|^2 = x * conj(x) in Q(zeta_p)."""
    prod = qcyc_mul(x, qcyc_conj(x, p), p)
    assert all(prod[j] == 0 for j in range(1, len(prod)))
    return prod[0]


def exact_fraction_f3_audit(
    eng: MultiFieldVmDFTEngine, n: int, d1: int, d2: int, h_mode: str = "H_nw"
) -> Dict[str, Any]:
    """Exact Fraction + Q(omega) audit on F_3 for 1-sided Type-I, d|(T^3-T) sieve, a_2 b_2, a_2/b_2-CS, & b_2-Poisson mod P."""
    ff = FiniteFieldPy(3)
    p = 3
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(3, max(y1, y2, 5))
    qp = sv["q_pows"]
    vg2 = eng.get_vaughan_weights(3, y2, 1, 1)
    d0_m1 = eng.get_d0_mask(3, y1)["mask"]
    u1_w1 = eng.get_uk_weights(3, y1, 1)
    c_II_all = vg2["c_II"]

    # Exact Fraction Vaughan weights & c_II
    denom_y2 = y2
    wII_q = [Fraction(round(float(vg2["w_II"][i]) * denom_y2), denom_y2) for i in range(qp[y2])]
    wII_le_q = [Fraction(round(float(vg2["w_II_le"][i]) * denom_y2), denom_y2) for i in range(qp[y2])]
    wII_gt_q = [Fraction(round(float(vg2["w_II_gt"][i]) * denom_y2), denom_y2) for i in range(qp[y2])]
    assert all(abs(float(wII_q[i]) - float(vg2["w_II"][i])) < 1e-12 for i in range(qp[y2]))

    # Enumerate all 8 monic divisors d | (T^3 - T) over F_3
    # T^3 - T = T (T - 1) (T - 2)
    lin_factors = [[0, 1], [2, 1], [1, 1]]  # T, T - 1 = T + 2, T - 2 = T + 1
    divs_tqt: List[Tuple[List[int], int]] = []
    for mask in range(8):
        dp = [1]
        mu_d = 1
        for bit in range(3):
            if (mask >> bit) & 1:
                dp = ff.poly_mul(dp, lin_factors[bit])
                mu_d = -mu_d
        divs_tqt.append((dp, mu_d))

    # Check exact inclusion-exclusion on M_{y1}
    ie_m1_ok = True
    ie_u1_ok = True
    for q1i in range(qp[y1]):
        q1p = ff.monic_to_coeffs(y1, q1i)
        s_all = sum(mu_d for dp, mu_d in divs_tqt if not ff.poly_divmod(q1p, dp)[1])
        s_u1 = sum(mu_d for dp, mu_d in divs_tqt if len(dp) - 1 <= 1 and not ff.poly_divmod(q1p, dp)[1])
        if s_all != (1 if d0_m1[q1i] else 0):
            ie_m1_ok = False
        if s_u1 != int(round(float(u1_w1[q1i]))):
            ie_u1_ok = False

    A1 = rough_monic_indices_fast(eng, sv, 3, d1, 1 if d1 >= 2 else 0)
    B1 = rough_monic_indices_fast(eng, sv, 3, d2, 1 if d2 >= 2 else 0)
    H = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
    cm = qp[m_deg]

    # Pick first 3 coprime pairs (P, P') (all pairs for F_3 if small)
    pairs: List[Tuple[List[int], List[int]]] = []
    for a_idx in A1:
        Ap = ff.monic_to_coeffs(d1, a_idx)
        for b_idx in B1:
            Bp = ff.monic_to_coeffs(d2, b_idx)
            if len(ff.poly_gcd(Ap, Bp)) == 1:
                pairs.append((Ap, Bp))
                if len(pairs) >= 4:
                    break
        if len(pairs) >= 4:
            break

    subbox_ok = True
    ie_fhat_ok = True
    u1_fhat_ok = True
    box_cond_ok = True
    a2b2_fhat_ok = True
    split_fhat_ok = True
    a2_cs_ok = True
    b2_cs_ok = True
    dble_zero_off_ok = True
    shift_pu_ok = True
    poisson_modP_ok = True
    parseval_ok = True
    diag_wall_ok = True

    zero_cyc = (Fraction(0), Fraction(0))

    for Ap, Bp in pairs:
        # Find Q1*, Q2* with P Q1* + P' Q2* = H, floor(Q1*/P') = T^m
        q1_star: List[int] = []
        q2_star: List[int] = []
        for q1i in range(qp[y1]):
            Q1p = ff.monic_to_coeffs(y1, q1i)
            qo, _ = ff.poly_divmod(Q1p, Bp)
            if qo == [0] * m_deg + [1]:
                rem = ff.poly_sub(H, ff.poly_mul(Ap, Q1p))
                Q2p, r2 = ff.poly_divmod(rem, Bp)
                if not r2 and len(Q2p) == y2 + 1 and Q2p[-1] == 1:
                    q1_star, q2_star = Q1p, Q2p
                    break
        assert q1_star and q2_star

        # Build exact r -> (Q1, Q2, w_M1, w_U1, w_II)
        q1_r_list = []
        q2_r_list = []
        f_unw = []
        f_m1 = []
        f_u1 = []
        for ri in range(cm):
            rp = ff.deg_lt_to_coeffs(m_deg, ri)
            q1p = ff.poly_sub(q1_star, ff.poly_mul(Bp, rp))
            q2p = ff.poly_add(q2_star, ff.poly_mul(Ap, rp))
            q1i = ff.coeffs_to_idx(q1p, y1)
            q2i = ff.coeffs_to_idx(q2p, y2)
            q1_r_list.append(q1p)
            q2_r_list.append(q2p)
            w2v = wII_q[q2i]
            f_unw.append(w2v)
            f_m1.append(w2v if d0_m1[q1i] else Fraction(0))
            f_u1.append(w2v * Fraction(int(round(float(u1_w1[q1i]))), 1))

        # Check Q2* + P r = a_2 b_2 <=> a_2 b_2 == Q2* (mod P) with automatic deg(a_2 b_2 - Q2*) < m_2
        q2_set = {tuple(q2_r_list[ri]): ri for ri in range(cm)}
        for q2i in range(qp[y2]):
            q2p = ff.monic_to_coeffs(y2, q2i)
            diff_q2 = ff.poly_sub(q2p, q2_star)
            if len(diff_q2) - 1 >= y2:
                box_cond_ok = False
            _, rem_p = ff.poly_divmod(diff_q2, Ap)
            in_class = (not rem_p)
            if in_class != (tuple(q2p) in q2_set):
                box_cond_ok = False

        # DFT helper
        def dft_qcyc(vec: List[Fraction]) -> List[Tuple[Fraction, Fraction]]:
            out = []
            for xi in range(cm):
                xp = ff.deg_lt_to_coeffs(m_deg, xi)
                acc = zero_cyc
                for ri in range(cm):
                    if vec[ri] == 0:
                        continue
                    rp = ff.deg_lt_to_coeffs(m_deg, ri)
                    ch = exact_qomega_char(ff, xp, rp, m_deg)
                    acc = qcyc_add(acc, qcyc_scale(vec[ri], ch))
                out.append(acc)
            return out

        fh_unw = dft_qcyc(f_unw)
        fh_m1 = dft_qcyc(f_m1)
        fh_u1 = dft_qcyc(f_u1)

        # Parseval check for both unw and M1
        for f_vec, fh_vec in ((f_unw, fh_unw), (f_m1, fh_m1)):
            lhs = sum(x * x for x in f_vec)
            rhs = sum(qcyc_norm2(z, p) for z in fh_vec) / Fraction(cm, 1)
            if lhs != rhs:
                parseval_ok = False

        # Check d | (T^3 - T) affine subbox shift & inclusion-exclusion for M1 & U1
        for xi in range(cm):
            xp = ff.deg_lt_to_coeffs(m_deg, xi)
            sum_ie = zero_cyc
            sum_u1 = zero_cyc
            for dp, mu_d in divs_tqt:
                dd = len(dp) - 1
                sols_r = [ri for ri in range(cm) if not ff.poly_divmod(q1_r_list[ri], dp)[1]]
                if dd <= m_deg:
                    if len(sols_r) != 3 ** (m_deg - dd):
                        subbox_ok = False
                    # Find canonical r0 in V_dd: P' r0 == Q1* (mod d)
                    g_dp, s_dp, _ = ff.poly_xgcd(Bp, dp)
                    assert g_dp == [1]
                    _, r0_p = ff.poly_divmod(ff.poly_mul(q1_star, s_dp), dp)
                    # Build M_d^T xp in V_{m - dd}
                    md_t_xp = []
                    for l in range(m_deg - dd):
                        acc_c = 0
                        for j in range(dd + 1):
                            xc = xp[l + j] if (l + j) < len(xp) else 0
                            acc_c = ff.add[acc_c][ff.mul[dp[j]][xc]]
                        md_t_xp.append(acc_c)
                    # Evaluate via subbox s in V_{m - dd}
                    sub_sum = zero_cyc
                    seen_r = set()
                    for si in range(3 ** (m_deg - dd)):
                        sp = ff.deg_lt_to_coeffs(m_deg - dd, si)
                        rp_s = ff.poly_add(r0_p, ff.poly_mul(dp, sp))
                        ri_s = ff.coeffs_to_idx(rp_s, m_deg)
                        seen_r.add(ri_s)
                        ch_s = exact_qomega_char(ff, md_t_xp, sp, m_deg - dd)
                        sub_sum = qcyc_add(sub_sum, qcyc_scale(f_unw[ri_s], ch_s))
                    if seen_r != set(sols_r):
                        subbox_ok = False
                    ch_r0 = exact_qomega_char(ff, xp, r0_p, m_deg)
                    fac_sum = qcyc_mul(ch_r0, sub_sum, p)
                    # Compare to direct sum over sols_r
                    dir_sum = zero_cyc
                    for ri in sols_r:
                        rp = ff.deg_lt_to_coeffs(m_deg, ri)
                        dir_sum = qcyc_add(dir_sum, qcyc_scale(f_unw[ri], exact_qomega_char(ff, xp, rp, m_deg)))
                    if fac_sum != dir_sum:
                        subbox_ok = False
                else:
                    if len(sols_r) > 1:
                        subbox_ok = False
                    dir_sum = zero_cyc
                    for ri in sols_r:
                        rp = ff.deg_lt_to_coeffs(m_deg, ri)
                        dir_sum = qcyc_add(dir_sum, qcyc_scale(f_unw[ri], exact_qomega_char(ff, xp, rp, m_deg)))

                term = qcyc_scale(Fraction(mu_d, 1), dir_sum)
                sum_ie = qcyc_add(sum_ie, term)
                if dd <= 1:
                    sum_u1 = qcyc_add(sum_u1, term)

            if sum_ie != fh_m1[xi]:
                ie_fhat_ok = False
            if sum_u1 != fh_u1[xi]:
                u1_fhat_ok = False

        # Exact Q_2 = a_2 b_2 bilinear expansion + a_2-CS / b_2-CS / b_2-Poisson mod P
        for use_m1 in (False, True):
            w1_vec = [Fraction(1 if d0_m1[ff.coeffs_to_idx(q1_r_list[ri], y1)] else 0) for ri in range(cm)] if use_m1 else [Fraction(1)] * cm
            fh_ref = fh_m1 if use_m1 else fh_unw
            half_m2 = y2 // 2

            tot_rebuilt = [zero_cyc] * cm
            le_rebuilt = [zero_cyc] * cm
            gt_rebuilt = [zero_cyc] * cm

            for da in range(2, y2 - 1):
                db = y2 - da
                ca, cb = qp[da], qp[db]
                S_a2: Dict[int, List[Tuple[Fraction, Tuple[Fraction, Fraction]]]] = {}
                T_b2: Dict[int, List[Tuple[Fraction, Tuple[Fraction, Fraction]]]] = {}

                # Exact r_0 -> (a2, b2) map
                f_da_xi = [zero_cyc] * cm
                for ai in range(ca):
                    c_a2 = Fraction(int(round(float(c_II_all[ca + ai]))), 1)
                    if c_a2 == 0:
                        continue
                    ap2 = ff.monic_to_coeffs(da, ai)
                    for bi in range(cb):
                        l_b2 = Fraction(int(sv["lam"][cb + bi]), 1)
                        if l_b2 == 0:
                            continue
                        bp2 = ff.monic_to_coeffs(db, bi)
                        q2p = ff.poly_mul(ap2, bp2)
                        tup = tuple(q2p)
                        if tup not in q2_set:
                            continue
                        ri = q2_set[tup]
                        w1v = w1_vec[ri]
                        if w1v == 0:
                            continue
                        rp = ff.deg_lt_to_coeffs(m_deg, ri)
                        w_full = Fraction(-1, y2) * c_a2 * l_b2 * w1v
                        for xi in range(cm):
                            xp = ff.deg_lt_to_coeffs(m_deg, xi)
                            ch = exact_qomega_char(ff, xp, rp, m_deg)
                            f_da_xi[xi] = qcyc_add(f_da_xi[xi], qcyc_scale(w_full, ch))

                for xi in range(cm):
                    tot_rebuilt[xi] = qcyc_add(tot_rebuilt[xi], f_da_xi[xi])
                    if da <= half_m2:
                        le_rebuilt[xi] = qcyc_add(le_rebuilt[xi], f_da_xi[xi])
                    else:
                        gt_rebuilt[xi] = qcyc_add(gt_rebuilt[xi], f_da_xi[xi])

                # Exact a_2-CS & b_2-CS checks for da (without filtering c_II != 0 or lam != 0 on outside L^2)
                l2_cII = sum(Fraction(int(round(float(c_II_all[ca + ai]))), 1) ** 2 for ai in range(ca))
                l2_lam = sum(Fraction(int(sv["lam"][cb + bi]), 1) ** 2 for bi in range(cb))

                # Collect hits by a2 and b2
                hits_by_a2: Dict[int, List[Tuple[int, int, Fraction]]] = {}
                hits_by_b2: Dict[int, List[Tuple[int, int, Fraction]]] = {}
                for ri in range(cm):
                    w1v = w1_vec[ri]
                    if w1v == 0:
                        continue
                    q2p = q2_r_list[ri]
                    for ai in range(ca):
                        ap2 = ff.monic_to_coeffs(da, ai)
                        bp2, rem = ff.poly_divmod(q2p, ap2)
                        if not rem and len(bp2) == db + 1 and bp2[-1] == 1:
                            bi = ff.coeffs_to_idx(bp2, db)
                            l_b2 = Fraction(int(sv["lam"][cb + bi]), 1)
                            c_a2 = Fraction(int(round(float(c_II_all[ca + ai]))), 1)
                            if l_b2 != 0:
                                hits_by_a2.setdefault(ai, []).append((ri, bi, l_b2 * w1v))
                            if c_a2 != 0:
                                hits_by_b2.setdefault(bi, []).append((ri, ai, c_a2 * w1v))

                # Autocorrelation DFT for a2
                diag_a2 = Fraction(0, 1)
                C_a2 = [Fraction(0, 1)] * cm
                Off_a2 = [Fraction(0, 1)] * cm
                for ai, hlst in hits_by_a2.items():
                    for r1, b1, wt1 in hlst:
                        p1 = ff.deg_lt_to_coeffs(m_deg, r1)
                        for r2, b2, wt2 in hlst:
                            prod_w = wt1 * wt2
                            p2 = ff.deg_lt_to_coeffs(m_deg, r2)
                            ti = ff.coeffs_to_idx(ff.poly_sub(p1, p2), m_deg)
                            C_a2[ti] += prod_w
                            if b1 == b2:
                                diag_a2 += prod_w
                            else:
                                Off_a2[ti] += prod_w
                                # Verify Delta_b2 != 0 congruence lock when gcd(Q2*, P)==1:
                                if len(ff.poly_gcd(q2_star, Ap)) == 1:
                                    b1p = ff.monic_to_coeffs(db, b1)
                                    b2p = ff.monic_to_coeffs(db, b2)
                                    u_poly, rem_u = ff.poly_divmod(ff.poly_sub(b1p, b2p), Ap)
                                    if rem_u or len(u_poly) - 1 >= m_deg - da:
                                        shift_pu_ok = False
                                    ap2 = ff.monic_to_coeffs(da, ai)
                                    if ff.poly_sub(ff.deg_lt_to_coeffs(m_deg, r1), ff.deg_lt_to_coeffs(m_deg, r2)) != ff.poly_mul(ap2, u_poly):
                                        shift_pu_ok = False

                sum_S2_dft = dft_qcyc(C_a2)
                off_S2_dft = dft_qcyc(Off_a2)
                if db <= d1 and len(ff.poly_gcd(q2_star, Ap)) == 1:
                    if any(v != 0 for v in Off_a2):
                        dble_zero_off_ok = False

                # Exact mean over xi of sum |S|^2 == diag_a2
                if sum(sum_S2_dft[xi][0] for xi in range(cm)) / Fraction(cm, 1) != diag_a2:
                    diag_wall_ok = False
                if any(v != 0 for v in Off_a2):
                    if max(sum_S2_dft[xi][0] for xi in range(cm)) <= diag_a2:
                        diag_wall_ok = False

                for xi in range(cm):
                    if sum_S2_dft[xi][1] != 0 or sum_S2_dft[xi][0] < 0:
                        a2_cs_ok = False
                    if sum_S2_dft[xi][0] != diag_a2 + off_S2_dft[xi][0]:
                        a2_cs_ok = False
                    lhs_cs = Fraction(y2 * y2, 1) * qcyc_norm2(f_da_xi[xi], p)
                    rhs_cs = l2_cII * sum_S2_dft[xi][0]
                    if lhs_cs > rhs_cs:
                        a2_cs_ok = False

                # Autocorrelation DFT for b2
                diag_b2 = Fraction(0, 1)
                C_b2 = [Fraction(0, 1)] * cm
                Off_b2 = [Fraction(0, 1)] * cm
                for bi, hlst in hits_by_b2.items():
                    for r1, a1_i, wt1 in hlst:
                        p1 = ff.deg_lt_to_coeffs(m_deg, r1)
                        for r2, a2_i, wt2 in hlst:
                            prod_w = wt1 * wt2
                            p2 = ff.deg_lt_to_coeffs(m_deg, r2)
                            ti = ff.coeffs_to_idx(ff.poly_sub(p1, p2), m_deg)
                            C_b2[ti] += prod_w
                            if a1_i == a2_i:
                                diag_b2 += prod_w
                            else:
                                Off_b2[ti] += prod_w

                sum_T2_dft = dft_qcyc(C_b2)
                if da <= d1 and len(ff.poly_gcd(q2_star, Ap)) == 1:
                    if any(v != 0 for v in Off_b2):
                        dble_zero_off_ok = False
                for xi in range(cm):
                    if sum_T2_dft[xi][1] != 0 or sum_T2_dft[xi][0] < 0:
                        b2_cs_ok = False
                    lhs_cs = Fraction(y2 * y2, 1) * qcyc_norm2(f_da_xi[xi], p)
                    rhs_cs = l2_lam * sum_T2_dft[xi][0]
                    if lhs_cs > rhs_cs:
                        b2_cs_ok = False

                # b_2-Poisson mod P check when db >= d1 and !use_m1
                if (not use_m1) and db >= d1:
                    # Pick sample a2 coprime to P and verify b2 = b2*(a2) + P u, u in V_{m - da}, psi_xi(r) = psi_xi(r*) psi_{M_a2^T xi}(u)
                    # Also verify additive mod-P orthogonality: 1_{a2 b2 == Q2* mod P} = q^{-d1} sum_{nu in V_{d1}} psi_nu^{(P)}(a2 b2 - Q2*)
                    for ai in range(min(ca, 9)):
                        ap2 = ff.monic_to_coeffs(da, ai)
                        if len(ff.poly_gcd(ap2, Ap)) != 1:
                            continue
                        _, s_ap, _ = ff.poly_xgcd(ap2, Ap)
                        _, b2_modP = ff.poly_divmod(ff.poly_mul(q2_star, s_ap), Ap)
                        # Write monic b2 = T^{db} + b2_tilde: T^{db} + b2_tilde == b2_modP (mod P)
                        t_db = [0] * db + [1]
                        _, rem_tdb = ff.poly_divmod(t_db, Ap)
                        _, b2_tilde0 = ff.poly_divmod(ff.poly_sub(b2_modP, rem_tdb), Ap)
                        b2_star = ff.poly_add(t_db, b2_tilde0)
                        r_star, rem_r = ff.poly_divmod(ff.poly_sub(ff.poly_mul(ap2, b2_star), q2_star), Ap)
                        if rem_r or len(r_star) - 1 >= m_deg:
                            poisson_modP_ok = False
                        # Direct S(a2; xi) vs u in V_{m - da}
                        for xi in range(min(cm, 3)):
                            xp = ff.deg_lt_to_coeffs(m_deg, xi)
                            ma2_t_xp = []
                            for l in range(m_deg - da):
                                acc_c = 0
                                for j in range(da + 1):
                                    xc = xp[l + j] if (l + j) < len(xp) else 0
                                    acc_c = ff.add[acc_c][ff.mul[ap2[j]][xc]]
                                ma2_t_xp.append(acc_c)
                            s_dir = zero_cyc
                            for bi in range(cb):
                                bp2 = ff.monic_to_coeffs(db, bi)
                                _, rem_c = ff.poly_divmod(ff.poly_sub(ff.poly_mul(ap2, bp2), q2_star), Ap)
                                if not rem_c:
                                    ri_b = q2_set[tuple(ff.poly_mul(ap2, bp2))]
                                    rp_b = ff.deg_lt_to_coeffs(m_deg, ri_b)
                                    l_b2 = Fraction(int(sv["lam"][cb + bi]), 1)
                                    s_dir = qcyc_add(s_dir, qcyc_scale(l_b2, exact_qomega_char(ff, xp, rp_b, m_deg)))
                            s_poi = zero_cyc
                            for ui in range(3 ** (m_deg - da)):
                                up = ff.deg_lt_to_coeffs(m_deg - da, ui)
                                bp2 = ff.poly_add(b2_star, ff.poly_mul(Ap, up))
                                bi = ff.coeffs_to_idx(bp2, db)
                                l_b2 = Fraction(int(sv["lam"][cb + bi]), 1)
                                if l_b2 != 0:
                                    s_poi = qcyc_add(s_poi, qcyc_scale(l_b2, exact_qomega_char(ff, ma2_t_xp, up, m_deg - da)))
                            s_poi = qcyc_mul(exact_qomega_char(ff, xp, r_star, m_deg), s_poi, p)
                            if s_dir != s_poi:
                                poisson_modP_ok = False
                        # Check additive mod-P indicator orthogonality on sample b2
                        for bi in range(min(cb, 9)):
                            bp2 = ff.monic_to_coeffs(db, bi)
                            _, rem_c = ff.poly_divmod(ff.poly_sub(ff.poly_mul(ap2, bp2), q2_star), Ap)
                            ind = Fraction(1 if not rem_c else 0, 1)
                            sum_nu = zero_cyc
                            for nui in range(qp[d1]):
                                nup = ff.deg_lt_to_coeffs(d1, nui)
                                sum_nu = qcyc_add(sum_nu, exact_qomega_char(ff, nup, rem_c, d1))
                            if sum_nu[1] != 0 or sum_nu[0] / Fraction(qp[d1], 1) != ind:
                                poisson_modP_ok = False

            for xi in range(cm):
                if tot_rebuilt[xi] != fh_ref[xi]:
                    a2b2_fhat_ok = False
                if qcyc_add(le_rebuilt[xi], gt_rebuilt[xi]) != fh_ref[xi]:
                    split_fhat_ok = False

    return {
        "ie_m1_ok": ie_m1_ok,
        "ie_u1_ok": ie_u1_ok,
        "subbox_ok": subbox_ok,
        "ie_fhat_ok": ie_fhat_ok,
        "u1_fhat_ok": u1_fhat_ok,
        "box_cond_ok": box_cond_ok,
        "a2b2_fhat_ok": a2b2_fhat_ok,
        "split_fhat_ok": split_fhat_ok,
        "a2_cs_ok": a2_cs_ok,
        "b2_cs_ok": b2_cs_ok,
        "dble_zero_off_ok": dble_zero_off_ok,
        "shift_pu_ok": shift_pu_ok,
        "poisson_modP_ok": poisson_modP_ok,
        "parseval_ok": parseval_ok,
        "diag_wall_ok": diag_wall_ok,
    }


def run_part0(eng: MultiFieldVmDFTEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (28 >= 26 Checks) & F_3..F_9 (n = 6..8) M1/unw/a2b2/Poisson Exactness Ledger")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66

    ev_full = {c: eval_res66_per_t_frac(*c, alpha=1 - c[0] - c[1], oriented=True) for c in res_66}
    ev_half = {c: eval_res66_per_t_frac(*c, alpha=(1 - c[0] - c[1]) / 2, oriented=True) for c in res_66}
    ev_34pct = {c: eval_res66_per_t_frac(*c, alpha=(1 - c[0] - c[1]) * Fraction(17, 50), oriented=True) for c in res_66}

    min_x1 = min(x1 for x1, _ in res_66)
    max_x1 = max(x1 for x1, _ in res_66)
    min_m = min(v["m"] for v in ev_full.values())
    max_m = max(v["m"] for v in ev_full.values())
    m2_vals = {c: 1 - c[1] for c in res_66}
    min_m2 = min(m2_vals.values())
    max_m2 = max(m2_vals.values())
    half_m2_vals = {c: m2_vals[c] / 2 for c in res_66}

    # Exact a_2-CS diagonal exponent at midpoint da = m_2 / 2: gamma_diag = (m + m_2/2) / 2
    gamma_diag_mid = {c: (ev_full[c]["m"] + half_m2_vals[c]) / 2 for c in res_66}
    # Parseval consequence: |f_hat| <= q^gamma => sum |S2| <= q^{n + 3m/2 - 2gamma}, so alpha = 3m/2 - 2gamma
    alpha_diag_mid = {c: Fraction(3, 2) * ev_full[c]["m"] - 2 * gamma_diag_mid[c] for c in res_66}
    cells_m2_gt_m = [c for c in res_66 if half_m2_vals[c] > ev_full[c]["m"]]
    cells_m2_ge_m = [c for c in res_66 if half_m2_vals[c] >= ev_full[c]["m"]]
    cells_2x1_x2_ge1 = [c for c in res_66 if 2 * c[0] + c[1] >= 1]

    q0_full = max(v["q0_s2"] for v in ev_full.values())
    q0_half = max(v["q0_s2"] for v in ev_half.values())
    q0_34pct = max(v["q0_s2"] for v in ev_34pct.values())
    q0_betti = Fraction(262144, 729)

    qs_500 = odd_qs_up_to(500)
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > q0_betti]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_full_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_full, 2)[0]]
    cov_half_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_half, 2)[0]]
    cov_34_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_34pct, 2)[0]]

    # 1) d | (T^q - T) inclusion-exclusion & 1-sided Euler factor Phi_1(q)^{-1}
    d0_ie_ok = True
    for q_chk, d_lim in [(3, 5), (5, 4), (7, 3)]:
        for d_chk in range(1, d_lim + 1):
            if eng.get_d0_mask(q_chk, d_chk)["count"] != m1_rough_count_exact(q_chk, d_chk):
                d0_ie_ok = False
    phi1_3 = phi1_frac(3)
    phi1_inv_3 = Fraction(1, 1) / phi1_3
    d_ge_q_exact = (Fraction(eng.get_d0_mask(3, 4)["count"], 3 ** 4) == phi1_3)

    # 2) Pure Q[T] polynomial degree & involution checks
    def p_strip(a: List[Fraction]) -> List[Fraction]:
        r = list(a)
        while r and r[-1] == 0:
            r.pop()
        return r

    def p_add(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        return p_strip([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(max(len(a), len(b)))])

    def p_sub(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        return p_strip([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(max(len(a), len(b)))])

    def p_mul(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        out = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            for j, vb in enumerate(b):
                out[i + j] += va * vb
        return p_strip(out)

    P_q = [Fraction(2), Fraction(-1), Fraction(1)]
    Pp_q = [Fraction(1), Fraction(3), Fraction(1)]
    Q1s_q = [Fraction(1), Fraction(0), Fraction(-2), Fraction(1), Fraction(1)]
    Q2s_q = [Fraction(-1), Fraction(2), Fraction(1), Fraction(0), Fraction(1)]
    r_q = [Fraction(5), Fraction(-3)]
    H_q = p_add(p_mul(P_q, Q1s_q), p_mul(Pp_q, Q2s_q))
    Q1r_q = p_sub(Q1s_q, p_mul(Pp_q, r_q))
    Q2r_q = p_add(Q2s_q, p_mul(P_q, r_q))
    H_uv_q = p_add(p_mul(P_q, Q1r_q), p_mul(Pp_q, Q2r_q))
    deg_arith_ok = all(
        (d2 + (n - d1 - d2) == (n - d1)) and (d1 + (n - d1 - d2) == (n - d2))
        for n, d1, d2 in [(6, 2, 2), (7, 2, 3), (7, 2, 2), (8, 3, 3), (8, 2, 3), (8, 3, 4)]
    )

    # 3) Exact F_3 Q(omega) audits across (6,2,2), (6,1,2), (7,2,2) for H_nw and H_w
    au_622_nw = exact_fraction_f3_audit(eng, 6, 2, 2, "H_nw")
    au_622_hw = exact_fraction_f3_audit(eng, 6, 2, 2, "H_w")
    au_612_nw = exact_fraction_f3_audit(eng, 6, 1, 2, "H_nw")
    au_612_hw = exact_fraction_f3_audit(eng, 6, 1, 2, "H_w")
    au_722_nw = exact_fraction_f3_audit(eng, 7, 2, 2, "H_nw")
    all_au = [au_622_nw, au_622_hw, au_612_nw, au_612_hw, au_722_nw]

    # 4) Vaughan w_II = sum w_II^{(da)} exact Fraction check on F_3 Y=4,5
    vg_3_4 = eng.get_vaughan_weights(3, 4, 1, 1)
    vg_3_5 = eng.get_vaughan_weights(3, 5, 1, 1)
    w_mean_zero_ok = abs(sum(float(vg_3_4["w_II"][i]) for i in range(81))) < 1e-12
    w_split_ok = (
        all(abs((vg_3_4["w_II_le"][i] + vg_3_4["w_II_gt"][i]) - vg_3_4["w_II"][i]) < 1e-12 for i in range(81))
        and all(abs((vg_3_5["w_II_le"][i] + vg_3_5["w_II_gt"][i]) - vg_3_5["w_II"][i]) < 1e-12 for i in range(243))
    )

    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_D0_incl_excl_exact", d0_ie_ok and d_ge_q_exact, "|M_d^{(1)}| == q^d sum (-1)^j C(q,j) q^{-j}; d>=q -> Phi_1(q)"),
        ("F02_M1_U1_root_sum_id", all(x["ie_m1_ok"] and x["ie_u1_ok"] for x in all_au), "1_{M1}(Q1) == sum_{j<=z} (-1)^j C(z,j) & U1 == 1 - z(Q1)"),
        ("F03_Vaughan_wII_split", w_mean_zero_ok and w_split_ok, "sum w_II(M4) == 0 & w_II == w_II^{<= floor(Y/2)} + w_II^{> floor(Y/2)}"),
        ("F04_deg_arith_and_inv", deg_arith_ok and H_uv_q == H_q, "d2+m=m1, d1+m=m2 & P(Q1*-P'r)+P'(Q2*+Pr)==H"),
        ("F05_Q2_box_top_shell", all(x["box_cond_ok"] for x in all_au), "Q2*+Pr = a2*b2 <=> a2*b2 == Q2* (mod P) & deg(a2*b2-Q2*) < m2 auto"),
        ("F06_TqT_affine_subbox", all(x["subbox_ok"] for x in all_au), "d|T^q-T, deg d<=m => r0+d V_{m-deg d} & psi_xi(r0+ds) factorizes"),
        ("F07_F3_M1_U1_IE_Qomega", all(x["ie_fhat_ok"] and x["u1_fhat_ok"] for x in all_au), "f_hat^{M1}(xi) == sum_{d|T^3-T} mu(d) S_d(xi) & U1 exact in Q(omega)"),
        ("F08_F3_a2b2_bilinear_id", all(x["a2b2_fhat_ok"] for x in all_au), "f_hat^{unw,M1}(xi) == sum_{da=2}^{m2-2} f_hat_{da}(xi) exact in Q(omega)"),
        ("F09_F3_m2_midpoint_id", all(x["split_fhat_ok"] for x in all_au), "f_hat^{(*)}(xi) == f_hat^{(*),<=}(xi) + f_hat^{(*),>}(xi) exact"),
        ("F10_F3_a2CS_diag_off", all(x["a2_cs_ok"] for x in all_au), "|f_hat_{da}|^2 <= m2^{-2} L2(c_II)(Diag_{a2}+Off_{a2}(xi)) exact"),
        ("F11_F3_dble_d1_Off_zero", all(x["dble_zero_off_ok"] for x in all_au), "gcd(Q2*,P)=1 & d_b<=d1 (or d_a<=d1) => Off == 0 identically"),
        ("F12_F3_Delta_b2_Pu_shift", all(x["shift_pu_ok"] for x in all_au), "gcd(Q2*,P)=1 & d_b>d1 => b2^(1)-b2^(2)=P*u (deg u<m-da) & psi_xi(a2*u)"),
        ("F13_F3_b2CS_diag_off", all(x["b2_cs_ok"] for x in all_au), "|f_hat_{da}|^2 <= m2^{-2} L2(Lam)(Diag_{b2}+Off_{b2}(xi)) exact"),
        ("F14_F3_b2_Poisson_modP", all(x["poisson_modP_ok"] for x in all_au), "b2 = b2*(a2)+P*u (u in V_{m-da}) & mod-P additive Fourier exact"),
        ("F15_F3_unw_M1_Parseval", all(x["parseval_ok"] for x in all_au), "V_m Parseval exact for BOTH unw_Q1_wII_Q2 & M1_Q1_wII_Q2"),
        ("F16_F3_a2CS_diag_wall", all(x["diag_wall_ok"] for x in all_au), "E_xi[sum|S|^2] == Diag_{a2}, and Off!=0 => max_xi sum|S|^2 > Diag_{a2}"),
        ("F17_M1_1sided_Phi1_cost", phi1_inv_3 == Fraction(27, 8), f"1-sided M1 Euler factor Phi_1(3)^(-1) = 27/8 = {float(phi1_inv_3):.3f} -> e=2.718"),
        ("F18_res66_x1_x2_m_range", len(res_66) == 66 and min_x1 == Fraction(8, 25) and max_x1 == Fraction(21, 50) and min_m == Fraction(13, 50) and max_m == Fraction(9, 25), "66 cells: x1,x2 in [0.32,0.42], m in [0.26,0.36]"),
        ("F19_res66_m2_a2_b2_bnds", min_m2 == Fraction(29, 50) and max_m2 == Fraction(17, 25) and max(half_m2_vals.values()) == Fraction(17, 50) and min(half_m2_vals.values()) == Fraction(29, 100), "m2 in [0.58,0.68], deg a2/n <= 0.34, deg b2/n >= 0.29"),
        ("F20_res66_2da_and_m2mx1", all(2 * half_m2_vals[c] == m2_vals[c] and m2_vals[c] - c[0] == ev_full[c]["m"] for c in res_66), "2*(m2/2) == m2 & m2 - x1 == m across all 66 cells"),
        ("F21_res66_a2CS_diag_wall", all(gamma_diag_mid[c] > Fraction(3, 4) * ev_full[c]["m"] and alpha_diag_mid[c] < 0 for c in res_66), "Midpoint da=m2/2: gamma_diag=(m+m2/2)/2 > 3m/4 (alpha<0) on ALL 66 cells"),
        ("F22_res66_m2_2_vs_m_57", len(cells_m2_gt_m) == 57 and len(cells_m2_ge_m) == 60 and cells_m2_ge_m == cells_2x1_x2_ge1, "m2/2 > m on 57/66 cells (60/66 for >=, 2*x1+x2>=1), so Diag >= q^m trivial there"),
        ("F23_res66_a2CS_cutoff", all(ev_full[c]["m"] / 2 <= Fraction(9, 50) and ev_full[c]["m"] / 2 < half_m2_vals[c] for c in res_66), "alpha>0 in 1-pair a2-CS requires da < m/2 <= 0.18 << m2/2 in [0.29,0.34]"),
        ("F24_res66_Weil_modP_wall", all(half_m2_vals[c] > Fraction(3, 4) * ev_full[c]["m"] for c in res_66), "b2-Weil mod P gives m2/2 in [0.29,0.34] > 3m/4 on ALL 66 cells"),
        ("F25_alpha_m2_5171_84Nat", q0_half == Fraction(74, 13) and len(cov_half_nat) == 84 and check_power_2_nat(59, 59, q0_half, 2)[0], f"alpha=m/2 => 2^(74/13)={2**float(q0_half):.4f} (p0=59, 84/106 Nat, ~7x below 359.59)"),
        ("F26_alpha_m_719_102Nat", q0_full == Fraction(37, 13) and len(cov_full_nat) == 102 and check_power_2_nat(11, 11, q0_full, 2)[0], f"alpha=m => 2^(37/13)={2**float(q0_full):.4f} (p0=11, 102/106 Nat, 50x below 359.59)"),
        ("F27_beat_35959_gamma058m", (2 ** float(q0_34pct)) < float(q0_betti) and len(cov_34_nat) == 28 and len(cov_betti) == 24 and len(cov_gl2) == 86, f"Beat 359.59 needs alpha>=0.34m (gamma<=0.58m -> {2**float(q0_34pct):.2f}, 28/106)"),
        ("F28_cell_37_37_exact_pin", ev_full[pt_37_37]["m"] == Fraction(13, 50) and m2_vals[pt_37_37] == Fraction(63, 100) and gamma_diag_mid[pt_37_37] == Fraction(23, 80) and ev_half[pt_37_37]["q0_s2"] == Fraction(74, 13), "(0.37,0.37): m=0.26, m2=0.63, m2/2=0.315, gamma_diag=0.2875 > 0.26"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<27s} | {info}")

    # [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8): C99 vs Python & Identities
    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8), unw / M1 / U1 / a2b2-CS:")
    ff_grid = [
        (3, 6, 2, 2), (3, 7, 2, 3), (3, 7, 2, 2), (3, 8, 3, 3), (3, 8, 2, 3), (3, 8, 3, 4),
        (5, 6, 2, 2), (5, 7, 2, 3), (5, 7, 2, 2), (5, 8, 3, 3), (5, 8, 2, 3), (5, 8, 3, 4),
        (7, 6, 2, 2), (7, 7, 2, 3), (7, 7, 2, 2), (7, 8, 3, 3), (7, 8, 2, 3), (7, 8, 3, 4),
        (9, 6, 2, 2), (9, 7, 2, 3), (9, 7, 2, 2), (9, 8, 3, 3), (9, 8, 3, 4),
    ]
    ff_checks = 0
    sieve_mism = uk_mism = split_mism = cs_mism = dble_mism = 0

    for q, n, d1, d2 in ff_grid:
        y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
        sv = eng.get_sieve(q, max(y1, y2, 4))
        for dc in (y1, y2):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(dc, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != sv["q_pows"][dc] or int(c_ic.value) != pi_q_exact(q, dc):
                sieve_mism += 1; mismatches += 1
            if eng.get_d0_mask(q, dc)["count"] != m1_rough_count_exact(q, dc):
                sieve_mism += 1; mismatches += 1
            uk_full = eng.get_uk_weights(q, dc, q)
            d0_m = eng.get_d0_mask(q, dc)["m1_arr"]
            for idx_s in range(0, sv["q_pows"][dc], max(1, sv["q_pows"][dc] // 64)):
                if abs(uk_full[idx_s] - d0_m[idx_s]) > 1e-12:
                    uk_mism += 1; mismatches += 1
            vg = eng.get_vaughan_weights(q, dc, 1, 1)
            for idx_s in range(0, vg["nY"], max(1, vg["nY"] // 64)):
                if abs((vg["w_II_le"][idx_s] + vg["w_II_gt"][idx_s]) - vg["w_II"][idx_s]) > 1e-11:
                    split_mism += 1; mismatches += 1
            ff_checks += 4

        # Check exact agreement between C eval_fhat_ablation_c and eval_a2b2_cs_anatomy_c on H_nw & H_w
        m1_q1 = eng.get_d0_mask(q, y1)["m1_arr"]
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        for htag in ("H_nw", "H_w"):
            for w1p in (None, m1_q1):
                ab = run_fhat_ablation(eng, q, n, d1, d2, htag, w1p, vg2["w_II"], D0=1)
                cs = run_a2b2_cs_anatomy(eng, q, n, d1, d2, htag, w1p, D0=1)
                if abs(ab["max_fhat_qm2"] - cs["f_all_qm2"]) > 1e-8:
                    split_mism += 1; mismatches += 1
                if abs(ab["max_fhat0_qm2"] - cs["f_0_qm2"]) > 1e-8:
                    split_mism += 1; mismatches += 1
                if ab["max_fhat_qm2"] > cs["cs_hyb_qm2"] + 1e-8:
                    cs_mism += 1; mismatches += 1
                if cs["f_le_qm2"] > cs["cs_a2_le_qm2"] + 1e-8:
                    cs_mism += 1; mismatches += 1
                if cs["f_gt_qm2"] > cs["cs_b2_gt_qm2"] + 1e-8:
                    cs_mism += 1; mismatches += 1
                if cs["off_viol_on_dble"] > 1e-8:
                    dble_mism += 1; mismatches += 1
                ff_checks += 6

    dt = time.perf_counter() - t_start
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mismatches} "
        f"(sieve={sieve_mism}, uk={uk_mism}, split={split_mism}, cs_ineq={cs_mism}, dble_lock={dble_mism}) | {dt:.2f}s"
    )
    assert len(frac_checks) >= 26 and mismatches == 0
    return {
        "n_frac": len(frac_checks),
        "n_ff": ff_checks,
        "mismatches": mismatches,
        "qs_500": qs_500,
        "res_66": res_66,
        "ev_full": ev_full,
        "ev_half": ev_half,
        "ev_34pct": ev_34pct,
        "gamma_diag_mid": gamma_diag_mid,
        "alpha_diag_mid": alpha_diag_mid,
        "cov_betti": cov_betti,
        "cov_gl2": cov_gl2,
        "cov_full_nat": cov_full_nat,
        "cov_half_nat": cov_half_nat,
        "cov_34_nat": cov_34_nat,
        "q0_full": q0_full,
        "q0_half": q0_half,
        "q0_34pct": q0_34pct,
        "phi1_inv_3": phi1_3 ** -1,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A1 & Part A2 -- unw vs M1 vs U1 & a2-CS / b2-CS / Poisson
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldVmDFTEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    configs = [
        (6, 2, 2, "n6_(2,2)_m2", [3, 5, 7, 9]),
        (7, 2, 3, "n7_(2,3)_m2", [3, 5, 7, 9]),
        (7, 2, 2, "n7_(2,2)_m3", [3, 5, 7, 9]),
        (8, 3, 3, "n8_(3,3)_m2", [3, 5, 7, 9]),
        (8, 2, 3, "n8_(2,3)_m3", [3, 5, 7]),
        (8, 3, 4, "n8_(3,4)_m1", [3, 5, 7, 9]),
    ]

    a1_modes = [
        "unw_Q1_wII_Q2",
        "U1_rough_wII_Q2",
        "U2_rough_wII_Q2",
        "M1_Q1_wII_Q2",
        "unw_Q1_wII_le2",
        "unw_Q1_wII_gt2",
        "M1_Q1_wII_le2",
        "M1_Q1_wII_gt2",
        "unw_Q1_abs_Q2",
        "M1_Q1_abs_Q2",
    ]
    a1_rows: List[Dict[str, Any]] = []
    a2_rows: List[Dict[str, Any]] = []

    for n, d1, d2, label, qs in configs:
        y1, y2 = n - d1, n - d2
        for q in qs:
            vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
            m1_q1 = eng.get_d0_mask(q, y1)["m1_arr"]
            u1_q1 = eng.get_uk_weights(q, y1, 1)
            u2_q1 = eng.get_uk_weights(q, y1, 2)
            tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
            for htag in tgts:
                mode_w = {
                    "unw_Q1_wII_Q2":   (None,  vg2["w_II"]),
                    "U1_rough_wII_Q2": (u1_q1, vg2["w_II"]),
                    "U2_rough_wII_Q2": (u2_q1, vg2["w_II"]),
                    "M1_Q1_wII_Q2":    (m1_q1, vg2["w_II"]),
                    "unw_Q1_wII_le2":  (None,  vg2["w_II_le"]),
                    "unw_Q1_wII_gt2":  (None,  vg2["w_II_gt"]),
                    "M1_Q1_wII_le2":   (m1_q1, vg2["w_II_le"]),
                    "M1_Q1_wII_gt2":   (m1_q1, vg2["w_II_gt"]),
                    "unw_Q1_abs_Q2":   (None,  vg2["w_II_abs"]),
                    "M1_Q1_abs_Q2":    (m1_q1, vg2["w_II_abs"]),
                }
                for mname in a1_modes:
                    w1p, w2p = mode_w[mname]
                    ab = run_fhat_ablation(eng, q, n, d1, d2, htag, w1p, w2p, D0=1)
                    ab["label"] = label
                    ab["mode"] = mname
                    a1_rows.append(ab)

                for wtag, w1p in (("unw_Q1", None), ("U1_Q1", u1_q1), ("M1_Q1", m1_q1)):
                    cs = run_a2b2_cs_anatomy(eng, q, n, d1, d2, htag, w1p, D0=1)
                    cs["label"] = label
                    cs["wtag"] = wtag
                    a2_rows.append(cs)

    print("\n" + "=" * 144)
    print("PART A1: unw_Q1_wII_Q2 vs U1/U2_rough vs M1_Q1_wII_Q2 & Midpoint Splits across F_3..F_9 (n = 6..8)")
    print("=" * 144)
    print(
        f"    {'mode':<16s} | {'max|fh|/qm2':>11s} {'(xi=0)':>8s} {'(xi!=0)':>8s} | "
        f"{'col/q^(n-m)':>11s} {'col/q^(d1+m)':>12s} {'kurt_0':>7s} {'kurt_nz':>7s} | "
        f"{'OLS|fh|':>8s} {'OLS_q59':>8s} {'OLS(0)':>8s} {'OLS(nz)':>8s} {'OLS_col':>8s}"
    )
    print("    " + "-" * 139)

    a1_summary: Dict[str, Dict[str, float]] = {}
    for mname in a1_modes:
        sub = [r for r in a1_rows if r["mode"] == mname]
        mx_all = max(r["max_fhat_qm2"] for r in sub)
        mx_0 = max(r["max_fhat0_qm2"] for r in sub)
        mx_nz = max(r["max_fhatnz_qm2"] for r in sub)
        mx_col = max(r["col_over_qnm"] for r in sub)
        mx_cd1 = max(r["col_over_qd1m"] for r in sub)
        mx_k0 = max(r["kurt_0"] for r in sub)
        mx_knz = max(r["kurt_max_nz"] for r in sub)

        sl_all_l, sl_q59_l, sl_0_l, sl_nz_l, sl_col_l = [], [], [], [], []
        for _, _, _, label, _ in configs:
            for htag in ("H_nw", "H_w"):
                csub = [
                    r for r in sub
                    if r["label"] == label and r["tgt"] == htag
                    and r["m"] >= 2 and r["max_fhat_qm2"] > 1e-12
                    and r["max_fhat0_qm2"] > 1e-12 and r["max_fhatnz_qm2"] > 1e-12
                ]
                if len(csub) >= 2:
                    lqs = [math.log(float(r["q"])) for r in csub]
                    sl_all_l.append(ols_slope(lqs, [math.log(r["max_fhat_qm2"]) for r in csub]))
                    sl_0_l.append(ols_slope(lqs, [math.log(r["max_fhat0_qm2"]) for r in csub]))
                    sl_nz_l.append(ols_slope(lqs, [math.log(r["max_fhatnz_qm2"]) for r in csub]))
                    sl_col_l.append(ols_slope(lqs, [math.log(max(1e-15, r["col_over_qnm"])) for r in csub]))
                csub59 = [r for r in csub if r["q"] >= 5]
                if len(csub59) >= 2:
                    lqs59 = [math.log(float(r["q"])) for r in csub59]
                    sl_q59_l.append(ols_slope(lqs59, [math.log(r["max_fhat_qm2"]) for r in csub59]))
        mean_all = sum(sl_all_l) / len(sl_all_l)
        mean_q59 = sum(sl_q59_l) / len(sl_q59_l)
        mean_0 = sum(sl_0_l) / len(sl_0_l)
        mean_nz = sum(sl_nz_l) / len(sl_nz_l)
        mean_col = sum(sl_col_l) / len(sl_col_l)
        a1_summary[mname] = {
            "mx_all": mx_all, "mx_0": mx_0, "mx_nz": mx_nz,
            "mx_col": mx_col, "mx_cd1": mx_cd1, "mx_k0": mx_k0, "mx_knz": mx_knz,
            "sl_all": mean_all, "sl_q59": mean_q59, "sl_0": mean_0, "sl_nz": mean_nz, "sl_col": mean_col,
        }
        print(
            f"    {mname:<16s} | {mx_all:11.4f} {mx_0:8.4f} {mx_nz:8.4f} | "
            f"{mx_col:11.5f} {mx_cd1:12.5f} {mx_k0:7.2f} {mx_knz:7.2f} | "
            f"{mean_all:+8.3f} {mean_q59:+8.3f} {mean_0:+8.3f} {mean_nz:+8.3f} {mean_col:+8.3f}"
        )

    print("\n  [A1-Detail] Scaling across F_3..F_9 on m=2 (`n8_(3,3)`) & m=3 (`n7_(2,2)`, `n8_(2,3)`) for H_nw & H_w:")
    for label, qs_sel in [("n7_(2,2)_m3", [3, 5, 7, 9]), ("n8_(3,3)_m2", [3, 5, 7, 9]), ("n8_(2,3)_m3", [3, 5, 7])]:
        for htag in ("H_nw", "H_w"):
            for mname in ("unw_Q1_wII_Q2", "U1_rough_wII_Q2", "M1_Q1_wII_Q2"):
                pts = [next(r for r in a1_rows if r["label"] == label and r["tgt"] == htag and r["q"] == q and r["mode"] == mname) for q in qs_sel]
                lqs = [math.log(float(r["q"])) for r in pts]
                sl0 = ols_slope(lqs, [math.log(max(1e-12, r["max_fhat0_qm2"])) for r in pts])
                slnz = ols_slope(lqs, [math.log(max(1e-12, r["max_fhatnz_qm2"])) for r in pts])
                vstr = ", ".join(f"q{r['q']}:({r['max_fhat0_qm2']:.3f},{r['max_fhatnz_qm2']:.3f})" for r in pts)
                print(f"    {label} {htag:<4s} {mname:<15s} | (0,nz)/qm2: {vstr:<52s} | OLS(0,nz)=({sl0:+.3f},{slnz:+.3f})")

    print("\n" + "=" * 144)
    print("PART A2: a_2-CS & b_2-CS (Diag vs Off) and b_2-Poisson mod P inside M1_Q1_wII_Q2, U1_Q1, & unw_Q1 (F_3..F_9)")
    print("=" * 144)
    print(
        f"    {'wtag':<7s} | {'act_fh':>7s} {'a2_dg':>7s} {'a2_tot':>7s} {'a2_0':>7s} {'a2_nz':>7s} | "
        f"{'b2_gt':>7s} {'b2_gtd':>7s} {'hyb_CS':>7s} | "
        f"{'Off0/Dg':>7s} {'Offnz/Dg':>8s} {'Offnz/0':>7s} | "
        f"{'col_a2/qd1m':>11s} {'col_dg/qd1m':>11s}"
    )
    print("    " + "-" * 138)

    a2_summary: Dict[str, Dict[str, float]] = {}
    for wtag in ("unw_Q1", "U1_Q1", "M1_Q1"):
        sub = [r for r in a2_rows if r["wtag"] == wtag]
        sm = {
            "act_fh": max(r["f_all_qm2"] for r in sub),
            "a2_dg": max(r["cs_a2_le_diag_qm2"] for r in sub),
            "a2_tot": max(r["cs_a2_le_qm2"] for r in sub),
            "a2_0": max(r["cs_a2_le_0_qm2"] for r in sub),
            "a2_nz": max(r["cs_a2_le_nz_qm2"] for r in sub),
            "b2_gt": max(r["cs_b2_gt_qm2"] for r in sub),
            "b2_gtd": max(r["cs_b2_gt_diag_qm2"] for r in sub),
            "hyb": max(r["cs_hyb_qm2"] for r in sub),
            "off0_dg": max(r["off0_over_diag"] for r in sub),
            "offnz_dg": max(r["offnz_over_diag"] for r in sub),
            "offnz_0": max(r["offnz_over_off0"] for r in sub),
            "col_a2": max(r["col_cs_a2_over_qd1m"] for r in sub),
            "col_dg": max(r["col_cs_dg_over_qd1m"] for r in sub),
        }

        # Honest OLS q-slopes across m >= 2 (and separately on m_2 >= 5 where gt2 is non-empty)
        sl_act, sl_dg, sl_a2tot, sl_a20, sl_a2nz, sl_b2gt, sl_hyb, sl_col = [], [], [], [], [], [], [], []
        for _, _, _, label, _ in configs:
            for htag in ("H_nw", "H_w"):
                csub = [r for r in sub if r["label"] == label and r["tgt"] == htag and r["m"] >= 2]
                if len(csub) >= 2:
                    lqs = [math.log(float(r["q"])) for r in csub]
                    sl_act.append(ols_slope(lqs, [math.log(max(1e-12, r["f_all_qm2"])) for r in csub]))
                    sl_dg.append(ols_slope(lqs, [math.log(max(1e-12, r["cs_a2_le_diag_qm2"])) for r in csub]))
                    sl_a2tot.append(ols_slope(lqs, [math.log(max(1e-12, r["cs_a2_le_qm2"])) for r in csub]))
                    sl_a20.append(ols_slope(lqs, [math.log(max(1e-12, r["cs_a2_le_0_qm2"])) for r in csub]))
                    sl_a2nz.append(ols_slope(lqs, [math.log(max(1e-12, r["cs_a2_le_nz_qm2"])) for r in csub]))
                    sl_hyb.append(ols_slope(lqs, [math.log(max(1e-12, r["cs_hyb_qm2"])) for r in csub]))
                    sl_col.append(ols_slope(lqs, [math.log(max(1e-12, r["col_cs_a2_over_qd1m"])) for r in csub]))
                    if all(r["cs_b2_gt_qm2"] > 1e-12 for r in csub):
                        sl_b2gt.append(ols_slope(lqs, [math.log(r["cs_b2_gt_qm2"]) for r in csub]))
        sm["sl_act"] = sum(sl_act) / len(sl_act)
        sm["sl_dg"] = sum(sl_dg) / len(sl_dg)
        sm["sl_a2tot"] = sum(sl_a2tot) / len(sl_a2tot)
        sm["sl_a20"] = sum(sl_a20) / len(sl_a20)
        sm["sl_a2nz"] = sum(sl_a2nz) / len(sl_a2nz)
        sm["sl_b2gt"] = sum(sl_b2gt) / len(sl_b2gt)
        sm["sl_hyb"] = sum(sl_hyb) / len(sl_hyb)
        sm["sl_col"] = sum(sl_col) / len(sl_col)
        a2_summary[wtag] = sm
        print(
            f"    {wtag:<7s} | {sm['act_fh']:7.3f} {sm['a2_dg']:7.3f} {sm['a2_tot']:7.3f} {sm['a2_0']:7.3f} {sm['a2_nz']:7.3f} | "
            f"{sm['b2_gt']:7.3f} {sm['b2_gtd']:7.3f} {sm['hyb']:7.3f} | "
            f"{sm['off0_dg']:7.3f} {sm['offnz_dg']:8.3f} {sm['offnz_0']:7.3f} | "
            f"{sm['col_a2']:11.3f} {sm['col_dg']:11.3f}"
        )

    print("\n  [A2-OLS] Honest Log-q Slopes of CS Bounds / q^{m/2} across m >= 2 (`F_3..F_9`):")
    for wtag in ("unw_Q1", "U1_Q1", "M1_Q1"):
        sm = a2_summary[wtag]
        print(
            f"    {wtag:<7s} | OLS act={sm['sl_act']:+.3f} | a2_dg={sm['sl_dg']:+.3f}, "
            f"a2_tot={sm['sl_a2tot']:+.3f} (xi0={sm['sl_a20']:+.3f}, nz={sm['sl_a2nz']:+.3f}) | "
            f"b2_gt={sm['sl_b2gt']:+.3f}, hyb_CS={sm['sl_hyb']:+.3f} | col_a2/q^(d1+m)={sm['sl_col']:+.3f}"
        )

    print("\n  [A2-Detail] b_2-Poisson / Off-Diagonal Split (d_b > d_1 vs d_b <= d_1) on H_nw & H_w:")
    for label, qs_sel in [("n7_(2,2)_m3", [3, 5, 7, 9]), ("n8_(2,3)_m3", [3, 5, 7]), ("n8_(3,3)_m2", [3, 5, 7, 9])]:
        for wtag in ("unw_Q1", "M1_Q1"):
            pts = [next(r for r in a2_rows if r["label"] == label and r["tgt"] == "H_nw" and r["q"] == q and r["wtag"] == wtag) for q in qs_sel]
            s_str = ", ".join(
                f"q{r['q']}:(act={r['f_all_qm2']:.2f},dg={r['cs_a2_le_diag_qm2']:.2f},tot={r['cs_a2_le_qm2']:.2f},Off0/D={r['off0_over_diag']:.2f},Offnz/D={r['offnz_over_diag']:.2f})"
                for r in pts
            )
            print(f"    {label} {wtag:<6s} | {s_str}")

    dt = time.perf_counter() - t_start
    print(f"\n  Part A1 + A2 completed cleanly in {dt:.2f}s.")
    return {
        "a1_rows": a1_rows, "a1_summary": a1_summary,
        "a2_rows": a2_rows, "a2_summary": a2_summary,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) 66-Cell Exponent Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields) 66-Cell a_2-CS & b_2-Poisson Exponent Table vs alpha=m/2 (51.71) & alpha=m (7.19)")
    print("=" * 144)

    res_66 = part0["res_66"]
    ev_full = part0["ev_full"]
    gamma_diag_mid = part0["gamma_diag_mid"]
    alpha_diag_mid = part0["alpha_diag_mid"]

    # Compute exact 66-cell exponent table across key cells and extrema
    max_da_floor = max((1 - c[1]) / 2 for c in res_66)
    min_db_floor = min((1 - c[1]) / 2 for c in res_66)
    max_gamma_mid = max(gamma_diag_mid.values())
    min_gamma_mid = min(gamma_diag_mid.values())
    min_alpha_mid = min(alpha_diag_mid.values())
    max_alpha_mid = max(alpha_diag_mid.values())
    n_cells_db_le_x1_at_mid = sum(1 for c in res_66 if (1 - c[1]) / 2 <= c[0])
    # Wait: d_b <= x_1 at da = m_2/2 means m_2/2 <= x_1! While d_a >= m at da = m_2/2 means m_2/2 >= m <=> 2 x_1 + x_2 >= 1!
    n_cells_da_ge_m_at_mid = sum(1 for c in res_66 if (1 - c[1]) / 2 >= ev_full[c]["m"])

    # Also compute exact exponent table for da = theta * m_2/2 (e.g. theta = 0, m/2, m, m_2/2)
    def cutoff_for_alpha(target_frac_m: Fraction) -> Fraction:
        # alpha = 3m/2 - 2*gamma >= target_frac_m * m => gamma <= (3/4 - target/2) * m
        # Diagonal a_2-CS gamma = (m + da)/2 <= (3/4 - target/2) * m => da <= (1/2 - target) * m
        return Fraction(1, 2) - target_frac_m

    a1s = partA["a1_summary"]
    a2s = partA["a2_summary"]

    table = [
        ("Pure-Betti All-Case [exp109/115]",    "359.59",  "p0=367", "RIGOROUS",    f"{len(part0['cov_betti'])}/106",
         "262144/729; current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell",           "45.56",   "p0=53",  "RIGOROUS",    f"{len(part0['cov_gl2'])}/106 Nat",
         "729/16; covers 2,050/2,116 cells"),
        ("M1(Q1) 1-Sided Euler Phi_1(q)^{-1}",  f"<= {float(part0['phi1_inv_3']):.3f}", "O(1)", "RIGOROUS",
         "3.375 -> e=2.718", "1-sided M1(Q1) only; ZERO Betti q-exponent loss"),
        ("A1 unw_Q1_wII_Q2 vs M1_Q1_wII_Q2",    f"{a1s['unw_Q1_wII_Q2']['mx_all']:.3f} vs {a1s['M1_Q1_wII_Q2']['mx_all']:.3f}",
         "F3..F9", "EMPIRICAL",
         f"OLS: {a1s['unw_Q1_wII_Q2']['sl_all']:+.3f} vs {a1s['M1_Q1_wII_Q2']['sl_all']:+.3f}",
         f"xi!=0: {a1s['unw_Q1_wII_Q2']['mx_nz']:.3f} vs {a1s['M1_Q1_wII_Q2']['mx_nz']:.3f} (unw OLS_nz={a1s['unw_Q1_wII_Q2']['sl_nz']:+.3f})"),
        ("A1 U1_rough (max deg d<=1) on T^q-T", f"{a1s['U1_rough_wII_Q2']['mx_all']:.3f} (nz:{a1s['U1_rough_wII_Q2']['mx_nz']:.3f})",
         "F3..F9", "EMPIRICAL",
         f"OLS(0,nz)=({a1s['U1_rough_wII_Q2']['sl_0']:+.3f},{a1s['U1_rough_wII_Q2']['sl_nz']:+.3f})",
         f"col/q^(n-m)<={a1s['U1_rough_wII_Q2']['mx_col']:.4f} (OLS {a1s['U1_rough_wII_Q2']['sl_col']:+.3f})"),
        ("A2 1-Pair a_2-CS (da<=m2/2, M1_Q1)",  f"act={a2s['M1_Q1']['act_fh']:.2f}->CS={a2s['M1_Q1']['a2_tot']:.2f}",
         "WALL", "RIGOROUS/EMP",
         f"OLS dg={a2s['M1_Q1']['sl_dg']:+.3f}, tot={a2s['M1_Q1']['sl_a2tot']:+.3f}",
         f"Diag wall (m+m2/2)/2 in [{float(min_gamma_mid):.4f},{float(max_gamma_mid):.4f}] > 3m/4 -> alpha<0!"),
        ("A2 1-Pair a_2-CS (da<=m2/2, unw_Q1)", f"dg={a2s['unw_Q1']['a2_dg']:.2f}->tot={a2s['unw_Q1']['a2_tot']:.2f}",
         "WALL", "EMPIRICAL",
         f"Off0/D<={a2s['unw_Q1']['off0_dg']:.1f}, Offnz/0<={a2s['unw_Q1']['offnz_0']:.2f}",
         f"OLS tot={a2s['unw_Q1']['sl_a2tot']:+.3f} (xi0:{a2s['unw_Q1']['sl_a20']:+.3f}, nz:{a2s['unw_Q1']['sl_a2nz']:+.3f})"),
        ("A2 1-Pair b_2-CS (da>m2/2, M1_Q1)",   f"gt={a2s['M1_Q1']['b2_gt']:.2f} (dg:{a2s['M1_Q1']['b2_gtd']:.2f})",
         "WALL", "EMPIRICAL",
         f"OLS b2_gt={a2s['M1_Q1']['sl_b2gt']:+.3f}, hyb={a2s['M1_Q1']['sl_hyb']:+.3f}",
         f"d_b >= 0.29 in 66-cell -> Diag wall (m+d_b)/2 > 3m/4"),
        ("b_2-Weil / Poisson mod P (m2/2)",     "gamma=m2/2", "WALL", "RIGOROUS",
         "m2/2 in [0.29,0.34] > 3m/4", f"{n_cells_da_ge_m_at_mid}/66 cells even have m2/2 >= m (trivial q^m better)"),
        ("Beat 359.59 (alpha=0.34m, gamma=0.58m)", f"{2**float(part0['q0_34pct']):.2f}", "p0=359", "CONDITIONAL",
         f"{len(part0['cov_34_nat'])}/106 Nat", "1-pair a2-CS needs da < 0.16m (impossible up to 0.34)"),
        ("|f_hat|<=O(q^{m/2}) -> alpha = m/2",  f"{2**float(part0['q0_half']):.2f}", "p0=59", "CONDITIONAL",
         f"{len(part0['cov_half_nat'])}/106 Nat", "NO (P,P') cancel needed; 2^{74/13}, ~7x below 359.59"),
        ("With (P,P') / col cancel -> alpha=m", f"{2**float(part0['q0_full']):.2f}", "p0=11", "CONDITIONAL",
         f"{len(part0['cov_full_nat'])}/106 Nat", "2^{37/13}, 50x below 359.59; needs col/q^(n-m) = O(1)"),
    ]

    print(f"\n    {'Layer / Closure':<39s} | {'q0 / Val':>16s} | {'p0 / Tag':>8s} | {'Rigour':<12s} | {'[3,500] / Obs':<31s} | {'Notes / Honest Structural Finding'}")
    print("    " + "-" * 144)
    for nm, q0s, p0s, rig, cov, nt in table:
        print(f"    {nm:<39s} | {q0s:>16s} | {p0s:>8s} | {rig:<12s} | {cov:<31s} | {nt}")

    # Representative 66-cell breakdown table
    rep_cells = [
        (Fraction(32, 100), Fraction(32, 100)),
        (Fraction(32, 100), Fraction(42, 100)),
        (Fraction(42, 100), Fraction(32, 100)),
        (Fraction(35, 100), Fraction(35, 100)),
        (Fraction(37, 100), Fraction(37, 100)),
    ]
    print("\n  [B-66Cell] Representative Cells: m, m_2, da<=m_2/2, db>=m_2/2, Diag Wall (m+m_2/2)/2, & Targets:")
    print(
        f"    {'(x1, x2)':<14s} | {'m':>6s} {'m2':>6s} {'m2/2':>6s} | "
        f"{'3m/4':>6s} {'g_diag':>7s} {'a_diag':>7s} | {'db<=x1@mid':>10s} {'da>=m@mid':>9s} | "
        f"{'q0(m/2)':>8s} {'q0(m)':>7s}"
    )
    print("    " + "-" * 108)
    for c in rep_cells:
        x1, x2 = c
        m = ev_full[c]["m"]
        m2 = 1 - x2
        hm2 = m2 / 2
        gd = gamma_diag_mid[c]
        ad = alpha_diag_mid[c]
        q0_h = 2 ** float(part0["ev_half"][c]["q0_s2"])
        q0_f = 2 ** float(ev_full[c]["q0_s2"])
        print(
            f"    ({float(x1):.2f}, {float(x2):.2f})   | {float(m):6.3f} {float(m2):6.3f} {float(hm2):6.3f} | "
            f"{float(Fraction(3,4)*m):6.3f} {float(gd):7.4f} {float(ad):+7.4f} | "
            f"{str(hm2 <= x1):>10s} {str(hm2 >= m):>9s} | {q0_h:8.2f} {q0_f:7.2f}"
        )
    print(
        f"    Summary across all 66 cells: da/n <= {float(max_da_floor):.2f}, db/n >= {float(min_db_floor):.2f}; "
        f"db<=x1 at midpoint in {n_cells_db_le_x1_at_mid}/66 cells; da>=m in {n_cells_da_ge_m_at_mid}/66 cells; "
        f"alpha_diag_mid in [{float(min_alpha_mid):+.4f}, {float(max_alpha_mid):+.4f}] (< 0 everywhere!)."
    )
    _ = cutoff_for_alpha(Fraction(1, 2))

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"table_len": len(table), "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 (60) Out-of-Sample Red-Team Held-Out Falsification
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldVmDFTEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen F_3..F_5 n<=6 -> OOS F_7..F_9 n>=7)")
    print("=" * 144)

    # 1) Freeze ALL thresholds strictly on F_3..F_5 (n <= 6)
    train_specs = [
        (3, 6, 2, 3, "H_nw"), (3, 6, 2, 3, "H_w"),
        (3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"),
        (3, 6, 1, 2, "H_nw"), (3, 6, 1, 2, "H_w"),
        (5, 6, 2, 3, "H_nw"), (5, 6, 2, 3, "H_w"),
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w"),
        (5, 6, 1, 2, "H_nw"), (5, 6, 1, 2, "H_w"),
    ]

    # [C1] Dropping Delta_{b2} != 0 (Off_{a2}) in a_2-CS: measure relative excess max_xi sum |S(a2;xi)|^2 vs claimed Diag_{a2}
    def eval_c1_a2cs_off_leak(q: int, n: int, d1: int, d2: int, htag: str, use_m1: bool, drop_off: bool) -> float:
        y1, y2 = n - d1, n - d2
        w1p = eng.get_d0_mask(q, y1)["m1_arr"] if use_m1 else None
        cs = run_a2b2_cs_anatomy(eng, q, n, d1, d2, htag, w1p, D0=1)
        if not drop_off:
            # Valid bound: f_le <= cs_a2_le (excess = 0) and cs_a2_le_tot vs diag + off
            return max(0.0, cs["f_le_qm2"] - cs["cs_a2_le_qm2"]) / max(1e-12, cs["cs_a2_le_qm2"])
        # Claiming Diag-only bound: cs_a2_le_qm2 <= cs_a2_le_diag_qm2
        return max(0.0, cs["cs_a2_le_qm2"] - cs["cs_a2_le_diag_qm2"]) / max(1e-12, cs["cs_a2_le_diag_qm2"])

    tr_c1 = max(
        eval_c1_a2cs_off_leak(q, n, d1, d2, hm, um, False)
        for q, n, d1, d2, hm in train_specs for um in (False, True)
    )
    thr_c1 = max(1e-6, 100.0 * tr_c1)

    # [C2] Corrupting d | (T^q - T) sieve parity (mu(d) -> +1 or sign-flipped deg-1 sieve term)
    def eval_c2_sieve_parity_err(q: int, n: int, d1: int, d2: int, htag: str, corrupt_mode: str) -> float:
        ff = eng.set_q(q)
        y1 = n - d1
        sv = eng.get_sieve(q, max(y1, n - d2, 4))
        qp = sv["q_pows"]
        d0_m = eng.get_d0_mask(q, y1)["m1_arr"]
        vg2 = eng.get_vaughan_weights(q, n - d2, 1, 1)
        if corrupt_mode == "clean":
            w_arr = d0_m
        else:
            # Corrupt inclusion-exclusion parity:
            # "all_pos": sum_{j<=z} (+1) C(z,j) = 2^z instead of sum (-1)^j C(z,j) = 1_{z=0}
            # "flip_u1": 1 + z instead of 1 - z
            w_arr = (ctypes.c_double * qp[y1])()
            for idx in range(qp[y1]):
                c = ff.monic_to_coeffs(y1, idx)
                z = sum(1 for x in range(q) if ff.poly_eval(c, x) == 0)
                if corrupt_mode == "all_pos":
                    w_arr[idx] = float(2 ** z)
                else:
                    w_arr[idx] = float(1 + z)
        ab_ref = run_fhat_ablation(eng, q, n, d1, d2, htag, d0_m, vg2["w_II"], D0=1)
        ab_tst = run_fhat_ablation(eng, q, n, d1, d2, htag, w_arr, vg2["w_II"], D0=1)
        return abs(ab_tst["max_fhat_qm2"] - ab_ref["max_fhat_qm2"]) / max(1e-12, ab_ref["max_fhat_qm2"])

    tr_c2 = max(eval_c2_sieve_parity_err(q, n, d1, d2, hm, "clean") for q, n, d1, d2, hm in train_specs)
    thr_c2 = max(1e-6, 100.0 * tr_c2)

    # [C3] Unsigned |w_{II}(Q_2)| vs signed w_{II}(Q_2) (xi=0 concentration / q^{m/2} blow-up)
    def eval_c3_fh0_over_e_qm2(q: int, n: int, d1: int, d2: int, htag: str, use_m1: bool, unsigned_w2: bool) -> float:
        y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        w1p = eng.get_d0_mask(q, y1)["m1_arr"] if use_m1 else None
        w2p = vg2["w_II_abs"] if unsigned_w2 else vg2["w_II"]
        ab = run_fhat_ablation(eng, q, n, d1, d2, htag, w1p, w2p, D0=1)
        return ab["fh0_e"] / (float(q) ** (0.5 * m_deg))

    tr_c3_max = max(
        eval_c3_fh0_over_e_qm2(q, n, d1, d2, hm, um, False)
        for q, n, d1, d2, hm in train_specs for um in (False, True)
    )
    thr_c3 = max(0.55, 1.25 * tr_c3_max)

    # [C4] Breaking Q_2 = a_2 b_2 mod P / top-shell box deg(a_2 b_2 - Q_2^*) < m_2 (degree shift >= m_2)
    def eval_c4_box_violation(q: int, n: int, d1: int, d2: int, htag: str, break_box: bool) -> float:
        ff = eng.set_q(q)
        y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
        sv = eng.get_sieve(q, max(y1, y2, 4))
        qp = sv["q_pows"]
        A1 = rough_monic_indices_fast(eng, sv, q, d1, 1 if d1 >= 2 else 0)
        B1 = rough_monic_indices_fast(eng, sv, q, d2, 1 if d2 >= 2 else 0)
        H = make_H_by_mode(ff, sv, n, d1, d2, htag)
        Ap, Bp = [], []
        for ai in A1:
            cA = ff.monic_to_coeffs(d1, ai)
            for bi in B1:
                cB = ff.monic_to_coeffs(d2, bi)
                if len(ff.poly_gcd(cA, cB)) == 1:
                    Ap, Bp = cA, cB
                    break
            if Ap:
                break
        q1_star: List[int] = []
        q2_star: List[int] = []
        for q1i in range(qp[y1]):
            Q1p = ff.monic_to_coeffs(y1, q1i)
            qo, _ = ff.poly_divmod(Q1p, Bp)
            if qo == [0] * m_deg + [1]:
                rem = ff.poly_sub(H, ff.poly_mul(Ap, Q1p))
                Q2p, r2 = ff.poly_divmod(rem, Bp)
                if not r2 and len(Q2p) == y2 + 1 and Q2p[-1] == 1:
                    q1_star, q2_star = Q1p, Q2p
                    break
        lim_r = min(qp[m_deg], 27)
        bad = 0
        for ri in range(lim_r):
            if not break_box:
                rp = ff.deg_lt_to_coeffs(m_deg, ri)
            else:
                raw = []
                tmp = ri
                for _ in range(m_deg):
                    raw.append(tmp % q)
                    tmp //= q
                rp = raw + [1]  # deg(r) == m => deg(P r) == m_2, breaks Q_2 monic deg m_2 & top-shell!
            q2_r = ff.poly_add(q2_star, ff.poly_mul(Ap, rp))
            if len(q2_r) != y2 + 1 or q2_r[-1] != 1 or len(ff.poly_sub(q2_r, q2_star)) - 1 >= y2:
                bad += 1
        return float(bad) / float(lim_r)

    tr_c4 = max(eval_c4_box_violation(q, n, d1, d2, hm, False) for q, n, d1, d2, hm in train_specs)
    thr_c4 = max(1e-6, 100.0 * tr_c4)

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: "
        f"thr_C1_a2off={thr_c1:.2e}, thr_C2_sieve={thr_c2:.2e}, thr_C3_fh0/(E*qm2)={thr_c3:.3f} (tr_max={tr_c3_max:.3f}), thr_C4_box={thr_c4:.2e}"
    )

    # 2) Held-out OOS probes strictly on F_7..F_9, n >= 7 (60 probes: 16 valid + 44 adversarial across C1..C4)
    probes: List[Tuple[str, str, bool, float, float]] = []

    # 16 OOS VALID probes (should NOT trip)
    valid_oos = [
        (7, 7, 2, 2, "H_nw", True),  (7, 7, 2, 2, "H_w", True),
        (7, 7, 2, 3, "H_nw", True),  (7, 7, 2, 3, "H_w", False),
        (7, 8, 2, 3, "H_nw", True),  (7, 8, 2, 3, "H_w", True),
        (7, 8, 3, 3, "H_nw", True),  (7, 8, 3, 3, "H_sq", True),
        (7, 8, 3, 4, "H_nw", True),  (7, 8, 3, 4, "H_w", False),
        (9, 7, 2, 2, "H_nw", True),  (9, 7, 2, 2, "H_w", True),
        (9, 7, 2, 3, "H_nw", True),  (9, 8, 3, 3, "H_nw", True),
        (9, 8, 3, 3, "H_sq", True),  (9, 8, 3, 4, "H_nw", True),
    ]
    for q, n, d1, d2, hm, um in valid_oos:
        v1 = eval_c1_a2cs_off_leak(q, n, d1, d2, hm, um, False)
        v2 = eval_c2_sieve_parity_err(q, n, d1, d2, hm, "clean")
        v3 = eval_c3_fh0_over_e_qm2(q, n, d1, d2, hm, um, False)
        v4 = eval_c4_box_violation(q, n, d1, d2, hm, False)
        tripped = (v1 > thr_c1) or (v2 > thr_c2) or (v3 > thr_c3) or (v4 > thr_c4)
        probes.append(("VALID", f"q{q}_n{n}_{d1}{d2}_{hm}_{'M1' if um else 'unw'}", not tripped, v3, thr_c3))

    # 11 OOS [C1] adversarial probes: dropping Delta_{b2} != 0 in a_2-CS (on d_b > d_1 configs!)
    c1_oos = [
        (7, 7, 2, 2, "H_nw", False), (7, 7, 2, 2, "H_w", False),
        (7, 7, 2, 2, "H_nw", True),  (7, 7, 2, 2, "H_w", True),
        (7, 8, 2, 3, "H_nw", False), (7, 8, 2, 3, "H_w", False),
        (7, 8, 2, 3, "H_nw", True),  (7, 8, 2, 3, "H_w", True),
        (7, 8, 2, 3, "H_sq", True),
        (9, 7, 2, 2, "H_nw", False), (9, 7, 2, 2, "H_w", True),
    ]
    for q, n, d1, d2, hm, um in c1_oos:
        val = eval_c1_a2cs_off_leak(q, n, d1, d2, hm, um, True)
        probes.append(("C1_dropOff", f"q{q}_n{n}_{d1}{d2}_{hm}_{'M1' if um else 'unw'}", val > thr_c1, val, thr_c1))

    # 11 OOS [C2] adversarial probes: corrupting d | (T^q - T) sieve parity
    c2_oos = [
        (7, 7, 2, 2, "H_nw", "all_pos"), (7, 7, 2, 2, "H_w", "flip_u1"),
        (7, 7, 2, 3, "H_nw", "all_pos"), (7, 8, 2, 3, "H_nw", "flip_u1"),
        (7, 8, 3, 3, "H_nw", "all_pos"), (7, 8, 3, 3, "H_sq", "flip_u1"),
        (7, 8, 3, 4, "H_w", "all_pos"),
        (9, 7, 2, 2, "H_nw", "all_pos"), (9, 7, 2, 3, "H_w", "flip_u1"),
        (9, 8, 3, 3, "H_nw", "all_pos"), (9, 8, 3, 4, "H_nw", "flip_u1"),
    ]
    for q, n, d1, d2, hm, cmode in c2_oos:
        val = eval_c2_sieve_parity_err(q, n, d1, d2, hm, cmode)
        probes.append(("C2_sievePar", f"q{q}_n{n}_{d1}{d2}_{hm}_{cmode}", val > thr_c2, val, thr_c2))

    # 11 OOS [C3] adversarial probes: unsigned |w_{II}(Q_2)|
    c3_oos = [
        (7, 7, 2, 2, "H_nw", False), (7, 7, 2, 2, "H_w", True),
        (7, 7, 2, 3, "H_nw", True),  (7, 8, 2, 3, "H_nw", False),
        (7, 8, 2, 3, "H_w", True),   (7, 8, 3, 3, "H_nw", True),
        (7, 8, 3, 3, "H_sq", True),
        (9, 7, 2, 2, "H_nw", True),  (9, 7, 2, 3, "H_w", True),
        (9, 8, 3, 3, "H_nw", False), (9, 8, 3, 3, "H_w", True),
    ]
    for q, n, d1, d2, hm, um in c3_oos:
        val = eval_c3_fh0_over_e_qm2(q, n, d1, d2, hm, um, True)
        probes.append(("C3_absWII", f"q{q}_n{n}_{d1}{d2}_{hm}_{'M1' if um else 'unw'}", val > thr_c3, val, thr_c3))

    # 11 OOS [C4] adversarial probes: breaking Q_2^* + P r top-shell box deg < m_2
    c4_oos = [
        (7, 7, 2, 2, "H_nw"), (7, 7, 2, 2, "H_w"),
        (7, 7, 2, 3, "H_nw"), (7, 8, 2, 3, "H_nw"),
        (7, 8, 3, 3, "H_nw"), (7, 8, 3, 3, "H_sq"),
        (7, 8, 3, 4, "H_w"),
        (9, 7, 2, 2, "H_nw"), (9, 7, 2, 3, "H_w"),
        (9, 8, 3, 3, "H_nw"), (9, 8, 3, 4, "H_nw"),
    ]
    for q, n, d1, d2, hm in c4_oos:
        val = eval_c4_box_violation(q, n, d1, d2, hm, True)
        probes.append(("C4_Q2Box", f"q{q}_n{n}_{d1}{d2}_{hm}", val > thr_c4, val, thr_c4))

    total = len(probes)
    caught = sum(1 for _, _, ok, _, _ in probes if ok)
    gen_leaks = total - caught
    det_pct = 100.0 * caught / max(1, total)

    for cat in ("VALID", "C1_dropOff", "C2_sievePar", "C3_absWII", "C4_Q2Box"):
        sub = [p for p in probes if p[0] == cat]
        sc = sum(1 for p in sub if p[2])
        mn = min(p[3] for p in sub)
        mx = max(p[3] for p in sub)
        print(f"    [{cat:<12s}] {sc:2d}/{len(sub):2d} PASS | val range=[{mn:.4f}, {mx:.4f}] (thr={sub[0][4]:.4f})")

    dt = time.perf_counter() - t_start
    print(f"\n  Part C completed in {dt:.2f}s: {caught}/{total} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total >= 54 and gen_leaks == 0
    return {"total": total, "caught": caught, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t0 = time.perf_counter()
    eng = MultiFieldVmDFTEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
        tot_t = time.perf_counter() - t0
        print("\n" + "=" * 144)
        print(
            f"EXP210 ALL-COMPLETE in {tot_t:.2f}s | "
            f"Part0={p0['n_frac']} Frac + {p0['n_ff']:,} FF (mismatches={p0['mismatches']}) | "
            f"PartB={pB['table_len']} rows | PartC={pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
        )
        print("=" * 144)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
