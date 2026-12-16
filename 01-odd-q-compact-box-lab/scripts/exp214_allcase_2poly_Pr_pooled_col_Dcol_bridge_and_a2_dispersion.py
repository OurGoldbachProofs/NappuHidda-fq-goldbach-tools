#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp214_allcase_2poly_Pr_pooled_col_Dcol_bridge_and_a2_dispersion.py
===================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B90 -- `(P, r)`-Pooled `col(P', xi) == D_{col}[P']` Bridge,
`Q_U`-Deflated `col^{(iii)}(P', xi)`, `r_1 = r_2` vs `P | (a_2 b_2 - a_2' b_2')`
Anatomy, `1`-Sided `|w_{II}|` Drop Inside `col`, and `a_2`-Outside Dispersion:

  Direct follow-up to `exp210` (`Sec 207`), `exp209`, & `exp205`:
    (1) At `xi = 0`, `col(P', 0) := sum_P |f_hat_{P,P'}(0)|^2 == D_{col}[P']`
        identically! Thus `col(P', xi)` unifies `S_2` `V_m`-DFT and `BLM Wall #2`.
        Similarly, `col^{(Q_U)}(P', 0) == (K^T Q_U K)_{P',P'}` and
        `col^{(iii)}(P', 0) == D_{col}^{(iii)}[P']`, while summing `col^{(iii)}(P', xi)`
        over `P'` gives `F_hat^{(iii)}(xi)`.
    (2) Pooling `P` (`deg P = d_1 >= 0.32 n`) with `r in V_m` gives ambient dimension
        `d_1 + m = m_2 in [0.58 n, 0.68 n]`, strictly twice `m_2 / 2` (`m_2 - m_2/2
        = m_2/2 >= 0.29 n` saving!), overcoming the `1`-pair `a_2`-CS diagonal wall
        `m_2/2 >= m` on `60/66` cells.

  Part 0 -- Exact `fractions.Fraction` (`28 >= 26` Checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`) Exactness Ledger (`0` Mismatches):
            * Exact `Q(omega)` checks on `F_3` (`n=6 (2,2)`, `n=7 (2,3)`, `n=7 (2,2)`):
              - `col(P', 0) == D_{col}[P']`, `col^{(Q_U)}(P', 0)`, `col^{(iii)}(P', 0)`;
              - `E_xi[col(P', xi)] == Diag_r^{col}(P')` and `r_1 = r_2` vs `r_1 != r_2`
                (`a_2^{(1)} b_2^{(1)} - a_2^{(2)} b_2^{(2)} == P (r_1 - r_2)`);
              - `r = T^m - quo(Q_1, P')` independence of `P`;
              - `(P, r)`-pooled `S(P', xi) = sum_P f_hat_{P,P'}(xi)` `1`-step `a_2`-CS
                and `b_2`-CS (and `Q_U`-orthogonal `S_u(P', xi)`), vs `P`-summed
                `col(P', xi)` `a_2`-CS, plus `1`-sided `|w_{II}|` drop invariance
                of `Diag_r^{col}(P')`;
              - Exact `66`-cell `(x_1, x_2)` exponent checks (`2 x_1 < 1` on `66/66`,
                `m_2/2` vs `x_1` [`6/66` strict, `9/66` `>=`, `57/66` `<`],
                `(1 - x_2)/2 < 1/2` on `66/66`, `3 m_2 / 4 < x_1 + m/2` on `57/66`).
            * Finite-field exactness across `F_3..F_9` (`n = 6..8`) with `0` mismatches.

  Part A -- `F_3..F_9` (`n = 6..8`, `(2,2)`, `(2,3)`, `(3,3)`, `(3,4)`, `H_{nw}, H_w, H_{sq}`):
            * A1: `col(P', xi)`, `col^{(Q_U)}(P', xi)`, `col^{(iii)}(P', xi)` normalized
              by `q^{n-m}` and `q^{d_1+m}` (`L^inf` over `P'` vs mean over `P'`) at
              `xi = 0` & `xi != 0`, plus `F_hat(xi) / t_0` & `F_hat^{(iii)}(xi) / t_0^{(iii)}`
              for `both_wII` & `M1_Q1_wII_Q2` + exact OLS `q`-slopes.
            * A2: Fixed-`P'` `r_1 = r_2` (`Diag_r^{col}`) vs `r_1 != r_2` (`Off_r^{col}` with
              `P | (a_2^{(1)} b_2^{(1)} - a_2^{(2)} b_2^{(2)})`), and `1`-sided `|w_{II}|`
              drop on `(Q_1)` vs `(Q_2)` (`1sided_abs_Q2`, `1sided_abs_Q1`, `M1_Q1_wII_Q2`,
              `wII_Q1_M1_Q2`, `both_wII`, `both_abs`) inside `col` & `col^{(iii)}`.
            * A3: `(P, r)`-pooled `S(P', xi)` `a_2`-outside & `b_2`-outside CS vs
              `1`-pair `a_2`-CS and `|S(P', xi)|^2 / q^{d_1 + m}`, across `both_wII`,
              `M1_Q1_wII_Q2`, and `Q_U`-orthogonal `S_u(P', xi)`, with OLS `q`-slopes.

  Part B -- `q = 3..500` (`106` Odd Fields) `66`-cell Margin Ledger toward
            `D_{col}` (`q_0 = 2.408 / 2.939`) & `alpha = m` (`q_0 = 7.19`, `102/106` Nat)
            vs `alpha = m/2` (`51.71`, `84/106` Nat) & `Pure-Betti` (`359.59`, `24/106`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` Probes,
            `100.0%`, `0` leaks), thresholds frozen strictly on `F_3..F_5` (`n <= 6`)
            and tested OOS on `F_7..F_9` (`n >= 7`):
            * `[C1]` Dropping `r_1 = r_2` diagonal (`Diag_r^{col}`) in `col(P', xi)`;
            * `[C2]` Breaking `col(P', 0) == D_{col}[P']` (missing coprime excision / `Q_U`);
            * `[C3]` Unsigned `|w_{II}|` over `(Q_1, Q_2)` (`both_abs`);
            * `[C4]` Dropping `b_2^{(1)} != b_2^{(2)}` off-diagonal in `(P, r)`-pooled `a_2`-CS.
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
# Section 1: Compiled C99 + OpenMP Column / D_col / Pooled-(P, r) Engine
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
        for (int i = dr0 + 1; i < 24; i++) g_out[i] = 0;
        for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
        for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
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
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) irr_out[cd + idx] = 1;
    }
    for (int d = 1; d <= max_d / 2; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int cP[24];
            idx_to_monic(d, idx, cP);
            for (int e = d; d + e <= max_d; e++) {
                int ce = q_pows[e], cde = q_pows[d + e];
                for (int ib = 0; ib < ce; ib++) {
                    int m_idx = p_mul_monic_pre_idx(d, cP, e, ib);
                    irr_out[cde + m_idx] = 0;
                }
            }
        }
    }
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int cP[24];
            idx_to_monic(d, idx, cP);
            int p_pow = idx;
            for (int k = 1, dk = d; dk <= max_d; k++, dk += d) {
                int cdk = q_pows[dk];
                lam_out[cdk + p_pow] = d;
                if (k == 1) mu_out[cdk + p_pow] = -1;
                if (dk + d <= max_d) {
                    p_pow = p_mul_monic_pre_idx(d, cP, dk, p_pow);
                }
            }
        }
    }
    for (int d = 2; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (irr_out[cd + idx]) continue;
            int cF[24], rem_f[24], q_f[24], dq_f, dr_f;
            idx_to_monic(d, idx, cF);
            int found_p = 0;
            for (int dp = 1; dp <= d / 2 && !found_p; dp++) {
                int cdp = q_pows[dp];
                for (int ip = 0; ip < cdp; ip++) {
                    if (!irr_out[cdp + ip]) continue;
                    int cP[24];
                    idx_to_monic(dp, ip, cP);
                    p_divmod(cF, d, cP, dp, q_f, &dq_f, rem_f, &dr_f);
                    if (dr_f < 0) {
                        int iq = poly_to_idx(q_f, dq_f);
                        int rem2[24], dr2;
                        p_divmod(q_f, dq_f, cP, dp, NULL, NULL, rem2, &dr2);
                        mu_out[cd + idx] = (dr2 < 0) ? 0 : (int8_t)(-mu_out[q_pows[dq_f] + iq]);
                        found_p = 1;
                        break;
                    }
                }
            }
        }
    }
}

void build_d0_mask_c(int d, const int *q_pows, uint8_t *mask_out) {
    int q = g_ff.q, cd = q_pows[d];
    #pragma omp parallel for schedule(static) if(cd >= 2048)
    for (int idx = 0; idx < cd; idx++) {
        int c[24], t = idx;
        for (int k = 0; k < d; k++) { c[k] = t % q; t /= q; }
        c[d] = 1;
        uint8_t ok = 1;
        for (int x = 0; x < q; x++) {
            int acc = 1;
            for (int k = d - 1; k >= 0; k--) {
                acc = g_ff.add[g_ff.mul[acc][x]][c[k]];
            }
            if (acc == 0) { ok = 0; break; }
        }
        mask_out[idx] = ok;
    }
}

void build_vaughan_split_c(
    int Y, int U, int V, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *w_II_le_out, double *w_II_gt_out,
    double *c_II_out, double *max_err_out
) {
    int nY = q_pows[Y];
    int tot = 2 * nY;
    int half_Y = Y / 2;
    double *tIa  = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb  = (double *)calloc((size_t)nY, sizeof(double));
    double *tII  = (double *)calloc((size_t)nY, sizeof(double));
    double *tII_le = (double *)calloc((size_t)nY, sizeof(double));
    double *tII_gt = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    double *c_II = (double *)calloc((size_t)tot, sizeof(double));

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md) continue;
            int dc_poly[24];
            idx_to_monic(dd, di, dc_poly);

            for (int dc = 1; dc <= V && dd + dc <= Y; dc++) {
                for (int ci = 0; ci < q_pows[dc]; ci++) {
                    int lc = (int)lam_all[q_pows[dc] + ci];
                    if (!lc) continue;
                    int midx = p_mul_monic_pre_idx(dd, dc_poly, dc, ci);
                    c_Ib[q_pows[dd + dc] + midx] += (double)(md * lc);
                }
            }
            for (int dk = 0; dd + dk <= Y; dk++) {
                int da = dd + dk;
                if (da <= U || da >= Y - V) continue;
                for (int ki = 0; ki < q_pows[dk]; ki++) {
                    int aidx = p_mul_monic_pre_idx(dd, dc_poly, dk, ki);
                    c_II[q_pows[da] + aidx] += (double)md;
                }
            }
        }
    }

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        int db = Y - dd;
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md || db == 0) continue;
            double wt = (double)md * (double)db;
            int dc_poly[24];
            idx_to_monic(dd, di, dc_poly);
            for (int bi = 0; bi < q_pows[db]; bi++) {
                int idx = p_mul_monic_pre_idx(dd, dc_poly, db, bi);
                tIa[idx] += wt;
            }
        }
    }

    for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
        int db = Y - dm;
        for (int mi = 0; mi < q_pows[dm]; mi++) {
            double wt = c_Ib[q_pows[dm] + mi];
            if (wt == 0.0) continue;
            int mc[24];
            idx_to_monic(dm, mi, mc);
            for (int bi = 0; bi < q_pows[db]; bi++) {
                int idx = p_mul_monic_pre_idx(dm, mc, db, bi);
                tIb[idx] += wt;
            }
        }
    }

    for (int da = U + 1; da <= Y - V - 1; da++) {
        int ca = q_pows[da], db = Y - da, cb = q_pows[db];
        for (int ia = 0; ia < ca; ia++) {
            double cv = c_II[ca + ia];
            if (cv == 0.0) continue;
            int cA[24];
            idx_to_monic(da, ia, cA);
            for (int ib = 0; ib < cb; ib++) {
                int lv = lam_all[cb + ib];
                if (!lv) continue;
                int qi = p_mul_monic_pre_idx(da, cA, db, ib);
                double contrib = cv * (double)lv;
                tII[qi] += contrib;
                if (da <= half_Y) tII_le[qi] += contrib;
                else tII_gt[qi] += contrib;
            }
        }
    }

    if (c_II_out) memcpy(c_II_out, c_II, (size_t)tot * sizeof(double));
    double invY = 1.0 / (double)Y;
    double max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[nY + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II = -tII[i] * invY;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_tot_out[i]   = wt_lam;
        w_I_out[i]     = wt_I;
        w_II_out[i]    = wt_II;
        w_II_le_out[i] = -tII_le[i] * invY;
        w_II_gt_out[i] = -tII_gt[i] * invY;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(tII_le); free(tII_gt); free(c_Ib); free(c_II);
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

/*
 * Fast 2-pass exact evaluator for:
 *   - col_raw(P', xi) = sum_{P cop P'} |f_hat_{P,P'}(xi)|^2
 *   - col_qu(P', xi)  = ||(Q_U M_hat(xi))_{., P'}||_2^2
 *   - col_iii(P', xi) = ||(Q_U M_hat(xi) Q_V)_{., P'}||_2^2
 *   - diag_r_col(P')  = sum_{P cop P'} sum_r f_{P,P'}(r)^2   (r_1 = r_2, t = 0)
 *   - diag_r_qu(P'), diag_r_iii(P')
 *   - S(P', xi)       = sum_{P cop P'} f_hat_{P,P'}(xi)
 *   - D_col(P')       = sum_{P cop P'} K_{P,P'}^2  (verified == col_raw(P', 0))
 */
void eval_col_dcol_qu_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w1_in, const double *w2_in,
    int nr, const int *A_list, int nc, const int *B_list,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int excise_cop,
    double *col_raw_out, double *col_qu_out, double *col_iii_out,
    double *diag_raw_out, double *diag_qu_out, double *diag_iii_out,
    double *dcol_direct_out,
    double *S_re_out, double *S_im_out,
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

    size_t csz = (size_t)cr * (size_t)nc;
    double *col_raw_buf = (double *)calloc(csz, sizeof(double));
    double *dcol_buf    = (double *)calloc((size_t)nc, sizeof(double));
    double *diag_raw_buf = (double *)calloc((size_t)nc, sizeof(double));
    double *S_re_buf = (double *)calloc(csz, sizeof(double));
    double *S_im_buf = (double *)calloc(csz, sizeof(double));

    double *U_re = (k1 > 0) ? (double *)calloc((size_t)cr * (size_t)k1 * (size_t)nc, sizeof(double)) : NULL;
    double *U_im = (k1 > 0) ? (double *)calloc((size_t)cr * (size_t)k1 * (size_t)nc, sizeof(double)) : NULL;
    double *Ur_buf = (k1 > 0) ? (double *)calloc((size_t)cr * (size_t)k1 * (size_t)nc, sizeof(double)) : NULL;

    double *thr_MV_re = (k2 > 0 && col_iii_out) ? (double *)calloc((size_t)n_thr * (size_t)cr * (size_t)nr * (size_t)k2, sizeof(double)) : NULL;
    double *thr_MV_im = (k2 > 0 && col_iii_out) ? (double *)calloc((size_t)n_thr * (size_t)cr * (size_t)nr * (size_t)k2, sizeof(double)) : NULL;
    double *thr_FV_r  = (k2 > 0 && diag_iii_out) ? (double *)calloc((size_t)n_thr * (size_t)cr * (size_t)nr * (size_t)k2, sizeof(double)) : NULL;

    double *thr_mx_fh = (double *)calloc((size_t)n_thr, sizeof(double));
    double *thr_mx_fh0 = (double *)calloc((size_t)n_thr, sizeof(double));
    double *thr_mx_fhnz = (double *)calloc((size_t)n_thr, sizeof(double));
    int64_t n_cop_pairs = 0;

    /* Pass 1: iterate over columns bi in parallel (NO contention on col_raw, dcol, diag_raw, S_re, U_re!) */
    #pragma omp parallel reduction(+:n_cop_pairs)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_MV_re = thr_MV_re ? (thr_MV_re + (size_t)tid * (size_t)cr * (size_t)nr * (size_t)k2) : NULL;
        double *my_MV_im = thr_MV_im ? (thr_MV_im + (size_t)tid * (size_t)cr * (size_t)nr * (size_t)k2) : NULL;
        double *my_FV_r  = thr_FV_r  ? (thr_FV_r  + (size_t)tid * (size_t)cr * (size_t)nr * (size_t)k2) : NULL;
        double *dft_re = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_im = (double *)malloc((size_t)cr * sizeof(double));
        double *f_vec  = (double *)malloc((size_t)cr * sizeof(double));
        double l_mx = 0.0, l_mx0 = 0.0, l_mxnz = 0.0;

        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0}, idx2 = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;
            const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)(d2 > 0 ? d2 : 1);
            const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

            double dc_acc = 0.0, dg_acc = 0.0;
            for (int ai = 0; ai < nr; ai++) {
                int A[24] = {0}, idx1 = A_list[ai];
                for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
                A[d1] = 1;
                int g[24], s[24], ds = -1;
                int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
                if (excise_cop && dg != 0) continue;
                if (dg != 0) continue;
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
                const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

                double k_sum = 0.0;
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
                    double v2 = w2_in ? w2_in[idx_q1p] : 1.0;
                    double fv = v1 * v2;
                    f_vec[ri] = fv;
                    dft_re[ri] = fv;
                    dft_im[ri] = 0.0;
                    k_sum += fv;
                    dg_acc += fv * fv;
                    if (Ur_buf && fv != 0.0) {
                        for (int b1 = 0; b1 < k1; b1++) {
                            Ur_buf[((size_t)ri * (size_t)k1 + (size_t)b1) * (size_t)nc + (size_t)bi]
                                += BL_flat[(size_t)b1 * (size_t)nr + (size_t)ai] * fv;
                        }
                    }
                    if (my_FV_r && fv != 0.0) {
                        for (int b2 = 0; b2 < k2; b2++) {
                            my_FV_r[((size_t)ri * (size_t)nr + (size_t)ai) * (size_t)k2 + (size_t)b2]
                                += fv * BR_flat[(size_t)b2 * (size_t)nc + (size_t)bi];
                        }
                    }
                }
                dc_acc += k_sum * k_sum;
                vm_dft_separable(dr, cr, q_pows, C1, S1, dft_re, dft_im);
                for (int xi = 0; xi < cr; xi++) {
                    double vr = dft_re[xi], vi = dft_im[xi];
                    double a2 = vr * vr + vi * vi;
                    double aa = sqrt(a2);
                    if (aa > l_mx) l_mx = aa;
                    if (xi == 0 && aa > l_mx0) l_mx0 = aa;
                    if (xi > 0 && aa > l_mxnz) l_mxnz = aa;
                    size_t cpos = (size_t)xi * (size_t)nc + (size_t)bi;
                    col_raw_buf[cpos] += a2;
                    S_re_buf[cpos] += vr;
                    S_im_buf[cpos] += vi;
                    if (U_re) {
                        for (int b1 = 0; b1 < k1; b1++) {
                            double u = BL_flat[(size_t)b1 * (size_t)nr + (size_t)ai];
                            size_t upos = ((size_t)xi * (size_t)k1 + (size_t)b1) * (size_t)nc + (size_t)bi;
                            U_re[upos] += u * vr;
                            U_im[upos] += u * vi;
                        }
                    }
                    if (my_MV_re) {
                        for (int b2 = 0; b2 < k2; b2++) {
                            double v = BR_flat[(size_t)b2 * (size_t)nc + (size_t)bi];
                            size_t mpos = ((size_t)xi * (size_t)nr + (size_t)ai) * (size_t)k2 + (size_t)b2;
                            my_MV_re[mpos] += vr * v;
                            my_MV_im[mpos] += vi * v;
                        }
                    }
                }
            }
            dcol_buf[bi] = dc_acc;
            diag_raw_buf[bi] = dg_acc;
        }
        thr_mx_fh[tid] = l_mx;
        thr_mx_fh0[tid] = l_mx0;
        thr_mx_fhnz[tid] = l_mxnz;
        free(dft_re); free(dft_im); free(f_vec);
    }

    if (col_raw_out) memcpy(col_raw_out, col_raw_buf, csz * sizeof(double));
    if (dcol_direct_out) memcpy(dcol_direct_out, dcol_buf, (size_t)nc * sizeof(double));
    if (diag_raw_out) memcpy(diag_raw_out, diag_raw_buf, (size_t)nc * sizeof(double));
    if (S_re_out) memcpy(S_re_out, S_re_buf, csz * sizeof(double));
    if (S_im_out) memcpy(S_im_out, S_im_buf, csz * sizeof(double));

    if (col_qu_out) {
        for (int xi = 0; xi < cr; xi++) {
            for (int bi = 0; bi < nc; bi++) {
                double val = col_raw_buf[(size_t)xi * (size_t)nc + (size_t)bi];
                if (U_re) {
                    for (int b1 = 0; b1 < k1; b1++) {
                        size_t upos = ((size_t)xi * (size_t)k1 + (size_t)b1) * (size_t)nc + (size_t)bi;
                        val -= (U_re[upos] * U_re[upos] + U_im[upos] * U_im[upos]);
                    }
                }
                col_qu_out[(size_t)xi * (size_t)nc + (size_t)bi] = (val > 0.0) ? val : 0.0;
            }
        }
    }
    if (diag_qu_out) {
        for (int bi = 0; bi < nc; bi++) {
            double val = diag_raw_buf[bi];
            if (Ur_buf) {
                for (int ri = 0; ri < cr; ri++) {
                    for (int b1 = 0; b1 < k1; b1++) {
                        double uv = Ur_buf[((size_t)ri * (size_t)k1 + (size_t)b1) * (size_t)nc + (size_t)bi];
                        val -= uv * uv;
                    }
                }
            }
            diag_qu_out[bi] = (val > 0.0) ? val : 0.0;
        }
    }

    if (col_iii_out) {
        /* Build R_re, R_im = Q_U (M_hat V) of shape (cr, nr, k2) */
        size_t msz = (size_t)cr * (size_t)nr * (size_t)k2;
        double *R_re = (k2 > 0) ? (double *)calloc(msz, sizeof(double)) : NULL;
        double *R_im = (k2 > 0) ? (double *)calloc(msz, sizeof(double)) : NULL;
        double *FV_r = (k2 > 0 && diag_iii_out) ? (double *)calloc(msz, sizeof(double)) : NULL;

        if (k2 > 0) {
            for (int t = 0; t < n_thr; t++) {
                const double *sr = thr_MV_re + (size_t)t * msz;
                const double *si = thr_MV_im + (size_t)t * msz;
                for (size_t j = 0; j < msz; j++) { R_re[j] += sr[j]; R_im[j] += si[j]; }
                if (FV_r) {
                    const double *sf = thr_FV_r + (size_t)t * msz;
                    for (size_t j = 0; j < msz; j++) FV_r[j] += sf[j];
                }
            }
            /* Project left by Q_U: subtract sum_{b1} u_{b1} <u_{b1}, R_re> */
            for (int xi = 0; xi < cr; xi++) {
                for (int b2 = 0; b2 < k2; b2++) {
                    for (int b1 = 0; b1 < k1; b1++) {
                        const double *u = BL_flat + (size_t)b1 * (size_t)nr;
                        double dr_v = 0.0, di_v = 0.0, df_v = 0.0;
                        for (int ai = 0; ai < nr; ai++) {
                            size_t mpos = ((size_t)xi * (size_t)nr + (size_t)ai) * (size_t)k2 + (size_t)b2;
                            dr_v += u[ai] * R_re[mpos];
                            di_v += u[ai] * R_im[mpos];
                            if (FV_r) df_v += u[ai] * FV_r[mpos];
                        }
                        for (int ai = 0; ai < nr; ai++) {
                            size_t mpos = ((size_t)xi * (size_t)nr + (size_t)ai) * (size_t)k2 + (size_t)b2;
                            R_re[mpos] -= u[ai] * dr_v;
                            R_im[mpos] -= u[ai] * di_v;
                            if (FV_r) FV_r[mpos] -= u[ai] * df_v;
                        }
                    }
                }
            }
        }

        /* Pass 2: for each column bi, compute ||(Q_U M_hat)_{.,bi} - R v_{bi}||^2 */
        /* Note ||Q_U c - R v||^2 = ||Q_U c||^2 - 2 Re <c, R v> + ||R v||^2 */
        /* Precompute Gram matrices G_re[xi][b2a][b2b] = sum_ai conj(R[xi,ai,b2a]) R[xi,ai,b2b] */
        double *G_re = (k2 > 0) ? (double *)calloc((size_t)cr * (size_t)k2 * (size_t)k2, sizeof(double)) : NULL;
        double *GF_r = (k2 > 0 && FV_r) ? (double *)calloc((size_t)cr * (size_t)k2 * (size_t)k2, sizeof(double)) : NULL;
        if (k2 > 0) {
            #pragma omp parallel for schedule(static) if(cr >= 8)
            for (int xi = 0; xi < cr; xi++) {
                for (int b2a = 0; b2a < k2; b2a++) {
                    for (int b2b = 0; b2b < k2; b2b++) {
                        double acc = 0.0, accf = 0.0;
                        for (int ai = 0; ai < nr; ai++) {
                            size_t pa = ((size_t)xi * (size_t)nr + (size_t)ai) * (size_t)k2 + (size_t)b2a;
                            size_t pb = ((size_t)xi * (size_t)nr + (size_t)ai) * (size_t)k2 + (size_t)b2b;
                            acc += R_re[pa] * R_re[pb] + R_im[pa] * R_im[pb];
                            if (FV_r) accf += FV_r[pa] * FV_r[pb];
                        }
                        G_re[((size_t)xi * (size_t)k2 + (size_t)b2a) * (size_t)k2 + (size_t)b2b] = acc;
                        if (GF_r) GF_r[((size_t)xi * (size_t)k2 + (size_t)b2a) * (size_t)k2 + (size_t)b2b] = accf;
                    }
                }
            }
        }

        /* Initialize col_iii with col_qu + v^T G v */
        for (int xi = 0; xi < cr; xi++) {
            for (int bi = 0; bi < nc; bi++) {
                double val = col_raw_buf[(size_t)xi * (size_t)nc + (size_t)bi];
                if (U_re) {
                    for (int b1 = 0; b1 < k1; b1++) {
                        size_t upos = ((size_t)xi * (size_t)k1 + (size_t)b1) * (size_t)nc + (size_t)bi;
                        val -= (U_re[upos] * U_re[upos] + U_im[upos] * U_im[upos]);
                    }
                }
                if (k2 > 0) {
                    double vgv = 0.0;
                    for (int b2a = 0; b2a < k2; b2a++) {
                        double va = BR_flat[(size_t)b2a * (size_t)nc + (size_t)bi];
                        for (int b2b = 0; b2b < k2; b2b++) {
                            double vb = BR_flat[(size_t)b2b * (size_t)nc + (size_t)bi];
                            vgv += va * vb * G_re[((size_t)xi * (size_t)k2 + (size_t)b2a) * (size_t)k2 + (size_t)b2b];
                        }
                    }
                    val += vgv;
                }
                col_iii_out[(size_t)xi * (size_t)nc + (size_t)bi] = val;
            }
        }
        if (diag_iii_out) {
            for (int bi = 0; bi < nc; bi++) {
                double val = diag_raw_buf[bi];
                if (Ur_buf) {
                    for (int ri = 0; ri < cr; ri++) {
                        for (int b1 = 0; b1 < k1; b1++) {
                            double uv = Ur_buf[((size_t)ri * (size_t)k1 + (size_t)b1) * (size_t)nc + (size_t)bi];
                            val -= uv * uv;
                        }
                    }
                }
                if (k2 > 0 && GF_r) {
                    double vgv = 0.0;
                    for (int ri = 0; ri < cr; ri++) {
                        for (int b2a = 0; b2a < k2; b2a++) {
                            double va = BR_flat[(size_t)b2a * (size_t)nc + (size_t)bi];
                            for (int b2b = 0; b2b < k2; b2b++) {
                                double vb = BR_flat[(size_t)b2b * (size_t)nc + (size_t)bi];
                                vgv += va * vb * GF_r[((size_t)ri * (size_t)k2 + (size_t)b2a) * (size_t)k2 + (size_t)b2b];
                            }
                        }
                    }
                    val += vgv;
                }
                diag_iii_out[bi] = val;
            }
        }

        if (k2 > 0) {
            /* Subtract 2 Re <c, R v_bi> via Pass 2 */
            #pragma omp parallel
            {
                double *dft_re = (double *)malloc((size_t)cr * sizeof(double));
                double *dft_im = (double *)malloc((size_t)cr * sizeof(double));
                double *rv_re  = (double *)malloc((size_t)cr * (size_t)nr * sizeof(double));
                double *rv_im  = (double *)malloc((size_t)cr * (size_t)nr * sizeof(double));
                double *fv_loc = FV_r ? (double *)malloc((size_t)cr * (size_t)nr * sizeof(double)) : NULL;

                #pragma omp for schedule(dynamic, 1)
                for (int bi = 0; bi < nc; bi++) {
                    int B[24] = {0}, idx2 = B_list[bi];
                    for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
                    B[d2] = 1;
                    const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)(d2 > 0 ? d2 : 1);
                    const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

                    for (int xi = 0; xi < cr; xi++) {
                        for (int ai = 0; ai < nr; ai++) {
                            double rr = 0.0, ri_v = 0.0, rf = 0.0;
                            for (int b2 = 0; b2 < k2; b2++) {
                                double vb = BR_flat[(size_t)b2 * (size_t)nc + (size_t)bi];
                                size_t mpos = ((size_t)xi * (size_t)nr + (size_t)ai) * (size_t)k2 + (size_t)b2;
                                rr += R_re[mpos] * vb;
                                ri_v += R_im[mpos] * vb;
                                if (fv_loc) rf += FV_r[mpos] * vb;
                            }
                            rv_re[(size_t)xi * (size_t)nr + (size_t)ai] = rr;
                            rv_im[(size_t)xi * (size_t)nr + (size_t)ai] = ri_v;
                            if (fv_loc) fv_loc[(size_t)xi * (size_t)nr + (size_t)ai] = rf;
                        }
                    }

                    double cross_dg = 0.0;
                    for (int ai = 0; ai < nr; ai++) {
                        int A[24] = {0}, idx1 = A_list[ai];
                        for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
                        A[d1] = 1;
                        int g[24], s[24], ds = -1;
                        if (p_xgcd(A, d1, B, d2, g, s, &ds) != 0) continue;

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
                        const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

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
                            double v2 = w2_in ? w2_in[idx_q1p] : 1.0;
                            double fv = v1 * v2;
                            dft_re[ri] = fv;
                            dft_im[ri] = 0.0;
                            if (fv_loc) cross_dg += fv * fv_loc[(size_t)ri * (size_t)nr + (size_t)ai];
                        }
                        vm_dft_separable(dr, cr, q_pows, C1, S1, dft_re, dft_im);
                        for (int xi = 0; xi < cr; xi++) {
                            double cr_v = dft_re[xi] * rv_re[(size_t)xi * (size_t)nr + (size_t)ai]
                                        + dft_im[xi] * rv_im[(size_t)xi * (size_t)nr + (size_t)ai];
                            col_iii_out[(size_t)xi * (size_t)nc + (size_t)bi] -= 2.0 * cr_v;
                        }
                    }
                    if (diag_iii_out) {
                        double dv = diag_iii_out[bi] - 2.0 * cross_dg;
                        diag_iii_out[bi] = (dv > 0.0) ? dv : 0.0;
                    }
                    for (int xi = 0; xi < cr; xi++) {
                        double vv = col_iii_out[(size_t)xi * (size_t)nc + (size_t)bi];
                        if (vv < 0.0) col_iii_out[(size_t)xi * (size_t)nc + (size_t)bi] = 0.0;
                    }
                }
                free(dft_re); free(dft_im); free(rv_re); free(rv_im);
                if (fv_loc) free(fv_loc);
            }
        }
        if (G_re) free(G_re);
        if (GF_r) free(GF_r);
        if (R_re) free(R_re);
        if (R_im) free(R_im);
        if (FV_r) free(FV_r);
    }

    double g_mx = 0.0, g_mx0 = 0.0, g_mxnz = 0.0;
    for (int t = 0; t < n_thr; t++) {
        if (thr_mx_fh[t] > g_mx) g_mx = thr_mx_fh[t];
        if (thr_mx_fh0[t] > g_mx0) g_mx0 = thr_mx_fh0[t];
        if (thr_mx_fhnz[t] > g_mxnz) g_mxnz = thr_mx_fhnz[t];
    }
    if (stats_out) {
        stats_out[0] = g_mx;
        stats_out[1] = g_mx0;
        stats_out[2] = g_mxnz;
        stats_out[3] = (double)n_cop_pairs;
    }

    if (thr_MV_re) free(thr_MV_re);
    if (thr_MV_im) free(thr_MV_im);
    if (thr_FV_r) free(thr_FV_r);
    if (U_re) free(U_re);
    if (U_im) free(U_im);
    if (Ur_buf) free(Ur_buf);
    free(col_raw_buf); free(dcol_buf); free(diag_raw_buf); free(S_re_buf); free(S_im_buf);
    free(thr_mx_fh); free(thr_mx_fh0); free(thr_mx_fhnz);
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
    free(C1); free(S1);
}

typedef struct {
    int32_t a2i;
    int32_t b2i;
    int32_t ri;
    int32_t ai;
    double wt;
} PoolHit;

typedef struct {
    int8_t da;
    int32_t ai;
    int32_t bi;
    double c_ii;
    double lam_b;
} FacEntry;

static void sort_pool_hits(PoolHit *arr, int n) {
    for (int gap = n / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < n; i++) {
            PoolHit tmp = arr[i];
            int j = i;
            while (j >= gap) {
                PoolHit *p = &arr[j - gap];
                int gt = (p->a2i > tmp.a2i) || (p->a2i == tmp.a2i && p->b2i > tmp.b2i);
                if (!gt) break;
                arr[j] = *p;
                j -= gap;
            }
            arr[j] = tmp;
        }
    }
}

/*
 * Exact (P, r)-pooled S(P', xi) = sum_P f_hat_{P, P'}(xi) (or Q_U row-weighted
 * S_u(P', xi) = sum_P u(P) f_hat_{P, P'}(xi)) and 1-step a_2-CS / b_2-CS over (P, b_2),
 * side-by-side with 1-pair a_2-CS summed over P and col(P', xi) = sum_P |f_hat|^2!
 *
 * out_stats[0..31]:
 *   [0] max_{P',xi} |S(P', xi)|^2 / q^{m_2}
 *   [1] max_{P'} |S(P', 0)|^2 / q^{m_2}
 *   [2] max_{P',xi!=0} |S(P', xi)|^2 / q^{m_2}
 *   [3] max_{P',xi} CS_a2_pool_le (using a2-CS for da <= m2/2)
 *   [4] max_{P',xi} CS_a2_pool_le_diagP (only b2^(1)=b2^(2), P1=P2)
 *   [5] max_{P',xi} CS_a2_pool_le_diagAll (all b2^(1)=b2^(2), incl P1!=P2)
 *   [6] max_{P',xi} CS_a2_pool_le_off (b2^(1)!=b2^(2))
 *   [7] max_{P',xi} CS_hyb_pool (a2-CS for da<=m2/2 + b2-CS for da>m2/2)
 *   [8] max_{P',xi} CS_hyb_pool_diagP
 *   [9] max_{P',xi} CS_hyb_pool_0 (at xi=0)
 *  [10] max_{P',xi!=0} CS_hyb_pool_nz (at xi!=0)
 *  [11] max_{P',xi} CS_a2_pool_le_0 (at xi=0)
 *  [12] max_{P',xi!=0} CS_a2_pool_le_nz (at xi!=0)
 *  [13] max_{P',xi} |S_le(P', xi)|^2
 *  [14] max_{P',xi} |S_gt(P', xi)|^2
 *  [15] max_{P',xi} CS_b2_pool_gt
 *  [16] max_{P',xi} CS_b2_pool_gt_diagP
 *  [17] max_{P',xi} 1-pair a2-CS summed over P: sum_P CS_{a2, le}(P, P', xi)
 *  [18] max_{P',xi} col(P', xi) = sum_P |f_hat(P, P', xi)|^2
 *  [19] max_{P'} Diag_r^{col}(P') = sum_P sum_r f_{P,P'}(r)^2
 *  [20] max_{P',xi} |Off_r^{col}(P', xi)| = max |col(P', xi) - Diag_r^{col}(P')|
 *  [21] max_{P',xi!=0} |Off_r^{col}(P', xi)|
 *  [22] max_{P',xi} CS_a2_pool_all (for all da=2..m2-2)
 *  [23] max_{P',xi} CS_a2_pool_all_diagP
 *  [24] max_{P',xi} (sum_{da<=m2/2} sqrt(CS_a2_pool))^2 (triangle bound on |S_le|^2)
 *  [25] max_{P',xi} (sum_da sqrt(CS_hyb_pool))^2 (triangle bound on |S|^2)
 *  [26] max_{P',xi} (sum_da sqrt(CS_hyb_pool_diagP))^2 (diag-only bound on |S|^2)
 *  [27] max_xi mean_{P'} |S(P', xi)|^2
 *  [28] max_xi mean_{P'} CS_hyb_pool
 *  [29] max_xi mean_{P'} CS_hyb_pool_diagP
 *  [30] n_cop_pairs
 *  [31] exact_S_match_err (max ||S - sum_da S_da||)
 */
void eval_pooled_Pr_a2cs_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w1_in, const double *row_wt_in,
    const int32_t *lam_all, const double *c_II_all,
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

    int n_thr = 1;
    #ifdef _OPENMP
    n_thr = omp_get_max_threads();
    #endif
    if (n_thr < 1) n_thr = 1;

    const int NST = 32;
    double *thr_mx = (double *)calloc((size_t)n_thr * (size_t)NST, sizeof(double));
    double *thr_sum_S2   = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_sum_hyb  = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_sum_hybd = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    int64_t n_cop_pairs = 0;

    #pragma omp parallel reduction(+:n_cop_pairs)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_mx = thr_mx + (size_t)tid * (size_t)NST;
        double *my_sum_S2   = thr_sum_S2   + (size_t)tid * (size_t)cr;
        double *my_sum_hyb  = thr_sum_hyb  + (size_t)tid * (size_t)cr;
        double *my_sum_hybd = thr_sum_hybd + (size_t)tid * (size_t)cr;

        int *ai_q2 = (int *)malloc((size_t)nr * (size_t)cr * sizeof(int));
        double *ai_w1 = (double *)malloc((size_t)nr * (size_t)cr * sizeof(double));
        uint8_t *ai_cop = (uint8_t *)malloc((size_t)nr * sizeof(uint8_t));

        int max_hits = nr * cr * 4 + 64;
        PoolHit *hits_a = (PoolHit *)malloc((size_t)max_hits * sizeof(PoolHit));
        PoolHit *hits_b = (PoolHit *)malloc((size_t)max_hits * sizeof(PoolHit));

        double *c_re = (double *)malloc((size_t)cr * sizeof(double));
        double *c_im = (double *)malloc((size_t)cr * sizeof(double));
        double *b_re = (double *)malloc((size_t)cr * sizeof(double));
        double *b_im = (double *)malloc((size_t)cr * sizeof(double));
        double *s_re = (double *)malloc((size_t)cr * sizeof(double));
        double *s_im = (double *)malloc((size_t)cr * sizeof(double));

        double *S_tot_re = (double *)malloc((size_t)cr * sizeof(double));
        double *S_tot_im = (double *)malloc((size_t)cr * sizeof(double));
        double *S_le_re  = (double *)malloc((size_t)cr * sizeof(double));
        double *S_le_im  = (double *)malloc((size_t)cr * sizeof(double));
        double *S_gt_re  = (double *)malloc((size_t)cr * sizeof(double));
        double *S_gt_im  = (double *)malloc((size_t)cr * sizeof(double));
        double *S_dir_re = (double *)malloc((size_t)cr * sizeof(double));
        double *S_dir_im = (double *)malloc((size_t)cr * sizeof(double));
        double *col_xi   = (double *)malloc((size_t)cr * sizeof(double));

        double *cs_a2_le      = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_a2_le_dA   = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_a2_all     = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_b2_gt      = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_hyb        = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_a2_le_rt   = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_hyb_rt     = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_hyb_d_rt   = (double *)malloc((size_t)cr * sizeof(double));
        double *cs_1p_a2_le   = (double *)malloc((size_t)cr * sizeof(double));
        double *row_a2_tmp    = (double *)malloc((size_t)nr * (size_t)cr * sizeof(double));
        double *sum_a2_norm    = (double *)malloc((size_t)cr * sizeof(double));
        double *sum_a2_diagAll = (double *)malloc((size_t)cr * sizeof(double));
        double *sum_b2_norm    = (double *)malloc((size_t)cr * sizeof(double));
        int *row_list          = (int *)malloc((size_t)nr * sizeof(int));
        uint8_t *seen_r        = (uint8_t *)malloc((size_t)nr * sizeof(uint8_t));

        double inv_m2 = 1.0 / (double)m2;
        double inv_m2_sq = inv_m2 * inv_m2;

        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0}, idx2 = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;
            const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)(d2 > 0 ? d2 : 1);
            const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

            memset(S_dir_re, 0, (size_t)cr * sizeof(double));
            memset(S_dir_im, 0, (size_t)cr * sizeof(double));
            memset(col_xi, 0, (size_t)cr * sizeof(double));
            double diag_r_col = 0.0;

            for (int ai = 0; ai < nr; ai++) {
                int A[24] = {0}, idx1 = A_list[ai];
                for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
                A[d1] = 1;
                int g[24], s[24], ds = -1;
                if (p_xgcd(A, d1, B, d2, g, s, &ds) != 0) {
                    ai_cop[ai] = 0;
                    continue;
                }
                ai_cop[ai] = 1;
                n_cop_pairs += 1;
                double rwt = row_wt_in ? row_wt_in[ai] : 1.0;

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
                const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)m2;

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
                    double w1v = (w1_in ? w1_in[idx_q1] : 1.0) * rwt;
                    ai_q2[(size_t)ai * (size_t)cr + (size_t)ri] = idx_q2;
                    ai_w1[(size_t)ai * (size_t)cr + (size_t)ri] = w1v;

                    double w2v = 0.0;
                    for (int k = q2_off[idx_q2]; k < q2_off[idx_q2 + 1]; k++) {
                        w2v -= facs[k].c_ii * facs[k].lam_b * inv_m2;
                    }
                    double fv = w1v * w2v;
                    c_re[ri] = fv;
                    c_im[ri] = 0.0;
                    diag_r_col += fv * fv;
                }
                vm_dft_separable(dr, cr, q_pows, C1, S1, c_re, c_im);
                for (int xi = 0; xi < cr; xi++) {
                    col_xi[xi] += c_re[xi] * c_re[xi] + c_im[xi] * c_im[xi];
                    S_dir_re[xi] += c_re[xi];
                    S_dir_im[xi] += c_im[xi];
                }
            }

            memset(S_tot_re, 0, (size_t)cr * sizeof(double));
            memset(S_tot_im, 0, (size_t)cr * sizeof(double));
            memset(S_le_re,  0, (size_t)cr * sizeof(double));
            memset(S_le_im,  0, (size_t)cr * sizeof(double));
            memset(S_gt_re,  0, (size_t)cr * sizeof(double));
            memset(S_gt_im,  0, (size_t)cr * sizeof(double));
            memset(cs_a2_le,    0, (size_t)cr * sizeof(double));
            memset(cs_a2_le_dA, 0, (size_t)cr * sizeof(double));
            memset(cs_a2_all,   0, (size_t)cr * sizeof(double));
            memset(cs_b2_gt,    0, (size_t)cr * sizeof(double));
            memset(cs_hyb,      0, (size_t)cr * sizeof(double));
            memset(cs_a2_le_rt, 0, (size_t)cr * sizeof(double));
            memset(cs_hyb_rt,   0, (size_t)cr * sizeof(double));
            memset(cs_hyb_d_rt, 0, (size_t)cr * sizeof(double));
            memset(cs_1p_a2_le, 0, (size_t)cr * sizeof(double));

            double cs_a2_le_diagP = 0.0, cs_a2_all_diagP = 0.0;
            double cs_b2_gt_diagP = 0.0, cs_hyb_diagP = 0.0;

            for (int da = 2; da <= m2 - 2; da++) {
                int db = m2 - da;
                int n_hits = 0;
                if (da <= half_m2) {
                    for (int ai = 0; ai < nr; ai++) {
                        if (!ai_cop[ai]) continue;
                        for (int ri = 0; ri < cr; ri++) {
                            double w1v = ai_w1[(size_t)ai * (size_t)cr + (size_t)ri];
                            if (w1v == 0.0) continue;
                            int q2i = ai_q2[(size_t)ai * (size_t)cr + (size_t)ri];
                            for (int k = q2_off[q2i]; k < q2_off[q2i + 1]; k++) {
                                if (facs[k].da != da) continue;
                                if (n_hits >= max_hits) {
                                    max_hits *= 2;
                                    hits_a = (PoolHit *)realloc(hits_a, (size_t)max_hits * sizeof(PoolHit));
                                    hits_b = (PoolHit *)realloc(hits_b, (size_t)max_hits * sizeof(PoolHit));
                                }
                                hits_a[n_hits].a2i = facs[k].ai;
                                hits_a[n_hits].b2i = facs[k].bi;
                                hits_a[n_hits].ri  = ri;
                                hits_a[n_hits].ai  = ai;
                                hits_a[n_hits].wt  = facs[k].lam_b * w1v;
                                n_hits++;
                            }
                        }
                    }
                } else {
                    for (int ai = 0; ai < nr; ai++) {
                        if (!ai_cop[ai]) continue;
                        for (int ri = 0; ri < cr; ri++) {
                            double w1v = ai_w1[(size_t)ai * (size_t)cr + (size_t)ri];
                            if (w1v == 0.0) continue;
                            int q2i = ai_q2[(size_t)ai * (size_t)cr + (size_t)ri];
                            for (int k = q2_off[q2i]; k < q2_off[q2i + 1]; k++) {
                                if (facs[k].da != da) continue;
                                if (n_hits >= max_hits) {
                                    max_hits *= 2;
                                    hits_a = (PoolHit *)realloc(hits_a, (size_t)max_hits * sizeof(PoolHit));
                                    hits_b = (PoolHit *)realloc(hits_b, (size_t)max_hits * sizeof(PoolHit));
                                }
                                hits_b[n_hits].a2i = facs[k].bi; /* sort key1 = b2i */
                                hits_b[n_hits].b2i = facs[k].ai; /* sort key2 = a2i */
                                hits_b[n_hits].ri  = ri;
                                hits_b[n_hits].ai  = ai;
                                hits_b[n_hits].wt  = facs[k].c_ii * w1v;
                                n_hits++;
                            }
                        }
                    }
                }
                if (n_hits == 0) continue;

                memset(s_re, 0, (size_t)cr * sizeof(double));
                memset(s_im, 0, (size_t)cr * sizeof(double));
                for (int xi = 0; xi < cr; xi++) { sum_a2_norm[xi] = 0.0; sum_a2_diagAll[xi] = 0.0; sum_b2_norm[xi] = 0.0; }
                double diagP_a2 = 0.0, diagP_b2 = 0.0;

                if (da <= half_m2) {
                    sort_pool_hits(hits_a, n_hits);
                    memset(row_a2_tmp, 0, (size_t)nr * (size_t)cr * sizeof(double));

                    int idx = 0;
                    while (idx < n_hits) {
                        int a2i = hits_a[idx].a2i;
                        double c_a2 = c_II_all[q_pows[da] + a2i];
                        memset(c_re, 0, (size_t)cr * sizeof(double));
                        memset(c_im, 0, (size_t)cr * sizeof(double));

                        int j = idx;
                        while (j < n_hits && hits_a[j].a2i == a2i) {
                            int b2i = hits_a[j].b2i;
                            memset(b_re, 0, (size_t)cr * sizeof(double));
                            memset(b_im, 0, (size_t)cr * sizeof(double));
                            int k = j;
                            while (k < n_hits && hits_a[k].a2i == a2i && hits_a[k].b2i == b2i) {
                                double w = hits_a[k].wt;
                                int ri = hits_a[k].ri;
                                c_re[ri] += w;
                                b_re[ri] += w;
                                diagP_a2 += w * w;
                                k++;
                            }
                            vm_dft_separable(dr, cr, q_pows, C1, S1, b_re, b_im);
                            for (int xi = 0; xi < cr; xi++) {
                                sum_a2_diagAll[xi] += b_re[xi] * b_re[xi] + b_im[xi] * b_im[xi];
                            }
                            j = k;
                        }

                        int row_list_cnt = 0;
                        memset(seen_r, 0, (size_t)nr * sizeof(uint8_t));
                        for (int p_h = idx; p_h < j; p_h++) {
                            int ai_h = hits_a[p_h].ai;
                            if (!seen_r[ai_h]) { seen_r[ai_h] = 1; row_list[row_list_cnt++] = ai_h; }
                        }
                        for (int u = 0; u < row_list_cnt; u++) {
                            int ai_h = row_list[u];
                            memset(b_re, 0, (size_t)cr * sizeof(double));
                            memset(b_im, 0, (size_t)cr * sizeof(double));
                            for (int p_h = idx; p_h < j; p_h++) {
                                if (hits_a[p_h].ai == ai_h) b_re[hits_a[p_h].ri] += hits_a[p_h].wt;
                            }
                            vm_dft_separable(dr, cr, q_pows, C1, S1, b_re, b_im);
                            double *dst = row_a2_tmp + (size_t)ai_h * (size_t)cr;
                            for (int xi = 0; xi < cr; xi++) {
                                dst[xi] += b_re[xi] * b_re[xi] + b_im[xi] * b_im[xi];
                            }
                        }

                        vm_dft_separable(dr, cr, q_pows, C1, S1, c_re, c_im);
                        double coef = -c_a2 * inv_m2;
                        for (int xi = 0; xi < cr; xi++) {
                            sum_a2_norm[xi] += c_re[xi] * c_re[xi] + c_im[xi] * c_im[xi];
                            s_re[xi] += coef * c_re[xi];
                            s_im[xi] += coef * c_im[xi];
                        }
                        idx = j;
                    }
                } else {
                    sort_pool_hits(hits_b, n_hits);
                    int idx = 0;
                    while (idx < n_hits) {
                        int b2i = hits_b[idx].a2i;
                        double l_b2 = (double)lam_all[q_pows[db] + b2i];
                        memset(c_re, 0, (size_t)cr * sizeof(double));
                        memset(c_im, 0, (size_t)cr * sizeof(double));
                        int j = idx;
                        while (j < n_hits && hits_b[j].a2i == b2i) {
                            double w = hits_b[j].wt;
                            c_re[hits_b[j].ri] += w;
                            diagP_b2 += w * w;
                            j++;
                        }
                        vm_dft_separable(dr, cr, q_pows, C1, S1, c_re, c_im);
                        double coef = -l_b2 * inv_m2;
                        for (int xi = 0; xi < cr; xi++) {
                            sum_b2_norm[xi] += c_re[xi] * c_re[xi] + c_im[xi] * c_im[xi];
                            s_re[xi] += coef * c_re[xi];
                            s_im[xi] += coef * c_im[xi];
                        }
                        idx = j;
                    }
                }

                double l2c = L2_cII[da] * inv_m2_sq;
                double l2l = L2_lam[db] * inv_m2_sq;

                double da_diagP_a2 = l2c * diagP_a2;
                double da_diagP_b2 = l2l * diagP_b2;
                cs_a2_all_diagP += da_diagP_a2;
                if (da <= half_m2) {
                    cs_a2_le_diagP += da_diagP_a2;
                    cs_hyb_diagP   += da_diagP_a2;
                } else {
                    cs_b2_gt_diagP += da_diagP_b2;
                    cs_hyb_diagP   += da_diagP_b2;
                }
                double s_hyb_d = (da <= half_m2) ? da_diagP_a2 : da_diagP_b2;
                double rt_hyb_d = sqrt(s_hyb_d > 0.0 ? s_hyb_d : 0.0);

                for (int xi = 0; xi < cr; xi++) {
                    S_tot_re[xi] += s_re[xi];
                    S_tot_im[xi] += s_im[xi];
                    double a2_bnd = l2c * sum_a2_norm[xi];
                    double a2_dA  = l2c * sum_a2_diagAll[xi];
                    double b2_bnd = l2l * sum_b2_norm[xi];
                    cs_a2_all[xi] += a2_bnd;
                    if (da <= half_m2) {
                        S_le_re[xi] += s_re[xi];
                        S_le_im[xi] += s_im[xi];
                        cs_a2_le[xi]    += a2_bnd;
                        cs_a2_le_dA[xi] += a2_dA;
                        cs_hyb[xi]      += a2_bnd;
                        cs_a2_le_rt[xi] += sqrt(a2_bnd > 0.0 ? a2_bnd : 0.0);
                        cs_hyb_rt[xi]   += sqrt(a2_bnd > 0.0 ? a2_bnd : 0.0);
                        for (int ai = 0; ai < nr; ai++) {
                            if (ai_cop[ai]) {
                                cs_1p_a2_le[xi] += l2c * row_a2_tmp[(size_t)ai * (size_t)cr + (size_t)xi];
                            }
                        }
                    } else {
                        S_gt_re[xi] += s_re[xi];
                        S_gt_im[xi] += s_im[xi];
                        cs_b2_gt[xi]  += b2_bnd;
                        cs_hyb[xi]    += b2_bnd;
                        cs_hyb_rt[xi] += sqrt(b2_bnd > 0.0 ? b2_bnd : 0.0);
                    }
                    cs_hyb_d_rt[xi] += rt_hyb_d;
                }
            }

            if (diag_r_col > my_mx[19]) my_mx[19] = diag_r_col;
            if (cs_a2_le_diagP > my_mx[4]) my_mx[4] = cs_a2_le_diagP;
            if (cs_hyb_diagP > my_mx[8])   my_mx[8] = cs_hyb_diagP;
            if (cs_b2_gt_diagP > my_mx[16]) my_mx[16] = cs_b2_gt_diagP;
            if (cs_a2_all_diagP > my_mx[23]) my_mx[23] = cs_a2_all_diagP;

            for (int xi = 0; xi < cr; xi++) {
                double e1 = fabs(S_dir_re[xi] - S_tot_re[xi]) + fabs(S_dir_im[xi] - S_tot_im[xi]);
                if (e1 > my_mx[31]) my_mx[31] = e1;

                double s2 = S_tot_re[xi] * S_tot_re[xi] + S_tot_im[xi] * S_tot_im[xi];
                double sle2 = S_le_re[xi] * S_le_re[xi] + S_le_im[xi] * S_le_im[xi];
                double sgt2 = S_gt_re[xi] * S_gt_re[xi] + S_gt_im[xi] * S_gt_im[xi];
                double off_col = fabs(col_xi[xi] - diag_r_col);
                double off_a2 = fabs(cs_a2_le[xi] - cs_a2_le_dA[xi]);
                double tri_le = cs_a2_le_rt[xi] * cs_a2_le_rt[xi];
                double tri_hy = cs_hyb_rt[xi] * cs_hyb_rt[xi];
                double tri_hd = cs_hyb_d_rt[xi] * cs_hyb_d_rt[xi];

                my_sum_S2[xi]   += s2;
                my_sum_hyb[xi]  += tri_hy;
                my_sum_hybd[xi] += tri_hd;

                if (s2 > my_mx[0]) my_mx[0] = s2;
                if (xi == 0 && s2 > my_mx[1]) my_mx[1] = s2;
                if (xi > 0  && s2 > my_mx[2]) my_mx[2] = s2;

                if (cs_a2_le[xi] > my_mx[3]) my_mx[3] = cs_a2_le[xi];
                if (cs_a2_le_dA[xi] > my_mx[5]) my_mx[5] = cs_a2_le_dA[xi];
                if (off_a2 > my_mx[6]) my_mx[6] = off_a2;
                if (cs_hyb[xi] > my_mx[7]) my_mx[7] = cs_hyb[xi];
                if (xi == 0 && cs_hyb[xi] > my_mx[9])  my_mx[9] = cs_hyb[xi];
                if (xi > 0  && cs_hyb[xi] > my_mx[10]) my_mx[10] = cs_hyb[xi];
                if (xi == 0 && cs_a2_le[xi] > my_mx[11]) my_mx[11] = cs_a2_le[xi];
                if (xi > 0  && cs_a2_le[xi] > my_mx[12]) my_mx[12] = cs_a2_le[xi];
                if (sle2 > my_mx[13]) my_mx[13] = sle2;
                if (sgt2 > my_mx[14]) my_mx[14] = sgt2;
                if (cs_b2_gt[xi] > my_mx[15]) my_mx[15] = cs_b2_gt[xi];
                if (cs_1p_a2_le[xi] > my_mx[17]) my_mx[17] = cs_1p_a2_le[xi];
                if (col_xi[xi] > my_mx[18]) my_mx[18] = col_xi[xi];
                if (off_col > my_mx[20]) my_mx[20] = off_col;
                if (xi > 0 && off_col > my_mx[21]) my_mx[21] = off_col;
                if (cs_a2_all[xi] > my_mx[22]) my_mx[22] = cs_a2_all[xi];
                if (tri_le > my_mx[24]) my_mx[24] = tri_le;
                if (tri_hy > my_mx[25]) my_mx[25] = tri_hy;
                if (tri_hd > my_mx[26]) my_mx[26] = tri_hd;
            }
        }

        free(ai_q2); free(ai_w1); free(ai_cop);
        free(hits_a); free(hits_b);
        free(c_re); free(c_im); free(b_re); free(b_im); free(s_re); free(s_im);
        free(S_tot_re); free(S_tot_im); free(S_le_re); free(S_le_im);
        free(S_gt_re); free(S_gt_im); free(S_dir_re); free(S_dir_im); free(col_xi);
        free(cs_a2_le); free(cs_a2_le_dA); free(cs_a2_all); free(cs_b2_gt);
        free(cs_hyb); free(cs_a2_le_rt); free(cs_hyb_rt); free(cs_hyb_d_rt);
        free(cs_1p_a2_le); free(row_a2_tmp);
        free(sum_a2_norm); free(sum_a2_diagAll); free(sum_b2_norm);
        free(row_list); free(seen_r);
    }

    for (int j = 0; j < NST; j++) out_stats[j] = 0.0;
    for (int t = 0; t < n_thr; t++) {
        for (int j = 0; j < NST; j++) {
            double v = thr_mx[(size_t)t * (size_t)NST + (size_t)j];
            if (v > out_stats[j]) out_stats[j] = v;
        }
    }
    double mx_mean_s2 = 0.0, mx_mean_hyb = 0.0, mx_mean_hybd = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
        for (int t = 0; t < n_thr; t++) {
            a0 += thr_sum_S2[(size_t)t * (size_t)cr + (size_t)xi];
            a1 += thr_sum_hyb[(size_t)t * (size_t)cr + (size_t)xi];
            a2 += thr_sum_hybd[(size_t)t * (size_t)cr + (size_t)xi];
        }
        a0 /= (double)(nc > 0 ? nc : 1);
        a1 /= (double)(nc > 0 ? nc : 1);
        a2 /= (double)(nc > 0 ? nc : 1);
        if (a0 > mx_mean_s2)   mx_mean_s2 = a0;
        if (a1 > mx_mean_hyb)  mx_mean_hyb = a1;
        if (a2 > mx_mean_hybd) mx_mean_hybd = a2;
    }
    out_stats[27] = mx_mean_s2;
    out_stats[28] = mx_mean_hyb;
    out_stats[29] = mx_mean_hybd;
    out_stats[30] = (double)n_cop_pairs;

    free(thr_mx); free(thr_sum_S2); free(thr_sum_hyb); free(thr_sum_hybd);
    free(q2_off); free(facs);
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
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
    r = int(math.isqrt(n))
    for d in range(3, r + 1, 2):
        if n % d == 0:
            return False
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0:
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
    if d <= 0:
        return 0
    mu = [0] * (d + 1)
    mu[1] = 1
    for i in range(1, d + 1):
        for j in range(2 * i, d + 1, i):
            mu[j] -= mu[i]
    return sum(mu[k] * (q ** (d // k)) for k in range(1, d + 1) if d % k == 0) // d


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
    """Exact polynomial arithmetic over finite field F_q (odd prime power q)."""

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


class MultiFieldColBridgeEngine:
    """Manages compiled C99 + OpenMP DLL inside `tempfile.TemporaryDirectory()`."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp214_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng214.c")
        dll_path = os.path.join(self._tmpdir, "eng214.dll")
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
        self._vgh_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_d0_mask_c.argtypes = [ctypes.c_int, i_p, u8_p]
        L.build_vaughan_split_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_col_dcol_qu_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_pooled_Pr_a2cs_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, i32_p, d_p,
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
            "Y": Y, "U": U, "V": V, "nY": nY,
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


def rough_monic_indices_fast(eng: MultiFieldColBridgeEngine, sv: Dict[str, Any], q: int, d: int, D0: int) -> List[int]:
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


def build_p_projectors(
    ff: FiniteFieldPy, d: int, idx_list: Sequence[int], H_div: Sequence[int] | None = None,
) -> List[List[float]]:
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
    if H_div is not None:
        for k, idx in enumerate(idx_list):
            Ap = ff.monic_to_coeffs(d, idx)
            if not ff.poly_divmod(H_div, Ap)[1]:
                v = [0.0] * n
                v[k] = 1.0
                vecs.append(v)
    return gs_orthonormalize(vecs)


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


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


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    qp = sv["q_pows"]
    two = 2 % ff.p
    p2_0 = ff.monic_to_coeffs(2, next(i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1))
    if n >= 8:
        r_co = [1, 1, 0, 0, 1] if n == 8 else ([1, 1] + [0] * (n - 6) + [1])
        return [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)]
    r_co = [1] + [0] * (n - 3) + [1]
    return [ff.mul[two][c] for c in ff.poly_mul(p2_0, r_co)]


def make_H_by_mode(ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
    if h_mode == "H_nw":
        return make_nonwild_goldbach_H(ff, n, max(d1, d2))
    if h_mode == "H_w":
        return make_wild_goldbach_H(ff, n)
    return make_sq_goldbach_H(ff, sv, n)


def run_col_dcol_bridge(
    eng: MultiFieldColBridgeEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    w1_ptr: Any, w2_ptr: Any, D0: int = 1, compute_iii: bool = True,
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

    bas_L = build_p_projectors(ff, d1, A1, H)
    bas_R = build_p_projectors(ff, d2, B1, H)
    k1, k2 = len(bas_L), len(bas_R)
    BL_c = pack_c_basis(k1, nr, bas_L)
    BR_c = pack_c_basis(k2, nc, bas_R)

    col_raw = (ctypes.c_double * (cm * nc))()
    col_qu = (ctypes.c_double * (cm * nc))()
    col_iii = (ctypes.c_double * (cm * nc))() if compute_iii else None
    diag_raw = (ctypes.c_double * nc)()
    diag_qu = (ctypes.c_double * nc)()
    diag_iii = (ctypes.c_double * nc)() if compute_iii else None
    dcol_dir = (ctypes.c_double * nc)()
    S_re = (ctypes.c_double * (cm * nc))()
    S_im = (ctypes.c_double * (cm * nc))()
    stats = (ctypes.c_double * 4)()

    eng.lib.eval_col_dcol_qu_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w1_ptr, w2_ptr, nr, cA, nc, cB,
        k1, BL_c, k2, BR_c, 1,
        col_raw, col_qu, col_iii,
        diag_raw, diag_qu, diag_iii,
        dcol_dir, S_re, S_im, stats
    )

    q_nm = float(q ** (n - m_deg))
    q_d1m = float(q ** (d1 + m_deg))
    q_m2 = float(q) ** (0.5 * m_deg)

    raw_l = [float(col_raw[i]) for i in range(cm * nc)]
    qu_l = [float(col_qu[i]) for i in range(cm * nc)]
    iii_l = [float(col_iii[i]) for i in range(cm * nc)] if col_iii is not None else qu_l
    dg_raw_l = [float(diag_raw[i]) for i in range(nc)]
    dg_qu_l = [float(diag_qu[i]) for i in range(nc)]
    dg_iii_l = [float(diag_iii[i]) for i in range(nc)] if diag_iii is not None else dg_qu_l
    dcol_l = [float(dcol_dir[i]) for i in range(nc)]
    S2_l = [float(S_re[i]) ** 2 + float(S_im[i]) ** 2 for i in range(cm * nc)]

    # F_hat(xi) = sum_{P'} col(P', xi); t_0 = E_xi[F_hat(xi)] = sum_{P'} diag_r(P')
    fh_raw = [sum(raw_l[xi * nc + bi] for bi in range(nc)) for xi in range(cm)]
    fh_qu = [sum(qu_l[xi * nc + bi] for bi in range(nc)) for xi in range(cm)]
    fh_iii = [sum(iii_l[xi * nc + bi] for bi in range(nc)) for xi in range(cm)]

    t0_raw = sum(dg_raw_l)
    t0_qu = sum(dg_qu_l)
    t0_iii = sum(dg_iii_l)

    off_raw_l = [abs(raw_l[xi * nc + bi] - dg_raw_l[bi]) for xi in range(cm) for bi in range(nc)]
    off_iii_l = [abs(iii_l[xi * nc + bi] - dg_iii_l[bi]) for xi in range(cm) for bi in range(nc)]

    dcol_match_err = max(abs(raw_l[bi] - dcol_l[bi]) for bi in range(nc))
    parseval_raw_err = abs(sum(fh_raw) / cm - t0_raw) / max(1e-30, t0_raw)
    parseval_iii_err = abs(sum(fh_iii) / cm - t0_iii) / max(1e-30, t0_iii)

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m1": y1, "m2": y2, "tgt": h_mode,
        "cm": cm, "nr": nr, "nc": nc, "n_cop": int(round(float(stats[3]))),
        "max_fh_qm2": float(stats[0]) / q_m2,
        "max_fh0_qm2": float(stats[1]) / q_m2,
        "max_fhnz_qm2": float(stats[2]) / q_m2,
        # Column L^inf & Mean normalized by q^{n-m} and q^{d1+m}
        "col_max_qnm": max(raw_l) / q_nm,
        "col_0_max_qnm": max(raw_l[:nc]) / q_nm,
        "col_nz_max_qnm": (max(raw_l[nc:]) if cm > 1 else max(raw_l[:nc])) / q_nm,
        "col_mean_qnm": (sum(raw_l) / (cm * nc)) / q_nm,
        "col_max_qd1m": max(raw_l) / q_d1m,
        "col_0_max_qd1m": max(raw_l[:nc]) / q_d1m,
        "col_nz_max_qd1m": (max(raw_l[nc:]) if cm > 1 else max(raw_l[:nc])) / q_d1m,
        "col_mean_qd1m": (sum(raw_l) / (cm * nc)) / q_d1m,
        # Q_U-deflated column
        "col_qu_max_qnm": max(qu_l) / q_nm,
        "col_qu_max_qd1m": max(qu_l) / q_d1m,
        # (Q_U, Q_V)-deflated col^{(iii)}
        "col_iii_max_qnm": max(iii_l) / q_nm,
        "col_iii_0_max_qnm": max(iii_l[:nc]) / q_nm,
        "col_iii_nz_max_qnm": (max(iii_l[nc:]) if cm > 1 else max(iii_l[:nc])) / q_nm,
        "col_iii_mean_qnm": (sum(iii_l) / (cm * nc)) / q_nm,
        "col_iii_max_qd1m": max(iii_l) / q_d1m,
        "col_iii_0_max_qd1m": max(iii_l[:nc]) / q_d1m,
        "col_iii_nz_max_qd1m": (max(iii_l[nc:]) if cm > 1 else max(iii_l[:nc])) / q_d1m,
        "col_iii_mean_qd1m": (sum(iii_l) / (cm * nc)) / q_d1m,
        # r1 = r2 Diag vs r1 != r2 Off inside col
        "diag_max_qd1m": max(dg_raw_l) / q_d1m,
        "diag_mean_qd1m": (sum(dg_raw_l) / nc) / q_d1m,
        "off_max_qd1m": max(off_raw_l) / q_d1m,
        "off_nz_max_qd1m": (max(off_raw_l[nc:]) if cm > 1 else max(off_raw_l[:nc])) / q_d1m,
        "off_max_over_diag": max(off_raw_l) / max(1e-30, max(dg_raw_l)),
        "diag_iii_max_qd1m": max(dg_iii_l) / q_d1m,
        "off_iii_max_qd1m": max(off_iii_l) / q_d1m,
        "col_over_meanDiag": max(raw_l) / max(1e-30, t0_raw / max(1, nc)),
        "col_iii_over_meanDiag": max(iii_l) / max(1e-30, t0_iii / max(1, nc)),
        "diag_over_meanDiag": max(dg_raw_l) / max(1e-30, t0_raw / max(1, nc)),
        "off_over_meanDiag": max(off_raw_l) / max(1e-30, t0_raw / max(1, nc)),
        # Global F_hat / t_0
        "Fhat_0_t0": fh_raw[0] / max(1e-30, t0_raw),
        "Fhat_max_t0": max(fh_raw) / max(1e-30, t0_raw),
        "Fhat_nz_t0": (max(fh_raw[1:]) if cm > 1 else fh_raw[0]) / max(1e-30, t0_raw),
        "Fhat_qu_max_t0": max(fh_qu) / max(1e-30, t0_qu),
        "Fhat_iii_0_t0": fh_iii[0] / max(1e-30, t0_iii),
        "Fhat_iii_max_t0": max(fh_iii) / max(1e-30, t0_iii),
        "Fhat_iii_nz_t0": (max(fh_iii[1:]) if cm > 1 else fh_iii[0]) / max(1e-30, t0_iii),
        # S(P', xi) = sum_P f_hat_{P, P'}(xi)
        "S2_max_qd1m": max(S2_l) / q_d1m,
        "S2_0_max_qd1m": max(S2_l[:nc]) / q_d1m,
        "S2_nz_max_qd1m": (max(S2_l[nc:]) if cm > 1 else max(S2_l[:nc])) / q_d1m,
        "S2_max_q2d1m": max(S2_l) / float(q ** (2 * d1 + m_deg)),
        # Exactness errors
        "dcol_match_err": dcol_match_err,
        "parseval_raw_err": parseval_raw_err,
        "parseval_iii_err": parseval_iii_err,
        # Keep raw arrays for Part 0 / Part C checks
        "_raw_l": raw_l, "_dcol_l": dcol_l, "_iii_l": iii_l, "_dg_raw_l": dg_raw_l,
    }


def run_pooled_Pr_a2cs(
    eng: MultiFieldColBridgeEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    w1_ptr: Any, row_wt_ptr: Any = None, D0: int = 1,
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
    eng.lib.eval_pooled_Pr_a2cs_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w1_ptr, row_wt_ptr, sv["lam"], vg2["c_II"],
        nr, cA, nc, cB, st
    )

    q_m2 = float(q ** y2)        # q^{m_2} = q^{d_1 + m}
    q_nm = float(q ** (n - m_deg))
    q_2d1m = float(q ** (2 * d1 + m_deg))
    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m1": y1, "m2": y2, "tgt": h_mode,
        "S2_max_qm2": float(st[0]) / q_m2,
        "S2_0_qm2": float(st[1]) / q_m2,
        "S2_nz_qm2": float(st[2]) / q_m2,
        "S2_max_q2d1m": float(st[0]) / q_2d1m,
        "cs_a2_le_qm2": float(st[3]) / q_m2,
        "cs_a2_le_dgP_qm2": float(st[4]) / q_m2,
        "cs_a2_le_dgAll_qm2": float(st[5]) / q_m2,
        "cs_a2_le_off_qm2": float(st[6]) / q_m2,
        "cs_hyb_qm2": float(st[7]) / q_m2,
        "cs_hyb_dgP_qm2": float(st[8]) / q_m2,
        "cs_hyb_0_qm2": float(st[9]) / q_m2,
        "cs_hyb_nz_qm2": float(st[10]) / q_m2,
        "cs_a2_le_0_qm2": float(st[11]) / q_m2,
        "cs_a2_le_nz_qm2": float(st[12]) / q_m2,
        "Sle2_qm2": float(st[13]) / q_m2,
        "Sgt2_qm2": float(st[14]) / q_m2,
        "cs_b2_gt_qm2": float(st[15]) / q_m2,
        "cs_b2_gt_dgP_qm2": float(st[16]) / q_m2,
        "cs_1p_a2_le_qm2": float(st[17]) / q_m2,
        "col_max_qm2": float(st[18]) / q_m2,
        "col_max_qnm": float(st[18]) / q_nm,
        "diag_r_col_qm2": float(st[19]) / q_m2,
        "off_r_col_qm2": float(st[20]) / q_m2,
        "off_r_col_nz_qm2": float(st[21]) / q_m2,
        "cs_a2_all_qm2": float(st[22]) / q_m2,
        "cs_a2_all_dgP_qm2": float(st[23]) / q_m2,
        "tri_a2_le_qm2": float(st[24]) / q_m2,
        "tri_hyb_qm2": float(st[25]) / q_m2,
        "tri_hyb_dgP_qm2": float(st[26]) / q_m2,
        "mean_S2_qm2": float(st[27]) / q_m2,
        "mean_tri_hyb_qm2": float(st[28]) / q_m2,
        "mean_tri_hyb_dgP_qm2": float(st[29]) / q_m2,
        "n_cop": int(round(float(st[30]))),
        "S_match_err": float(st[31]),
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 28 Checks) & Finite-Field Exactness
# ---------------------------------------------------------------------------

def exact_qomega_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
    """Exact p-th root-of-unity value conj(psi_a(b)) in Q(zeta_p) basis (1, zeta, ..., zeta^{p-2})."""
    assert ff.a == 1
    p = ff.p
    acc = 0
    for k in range(m_deg):
        va = a_coeffs[k] if k < len(a_coeffs) else 0
        vb = b_coeffs[k] if k < len(b_coeffs) else 0
        acc = (acc + va * vb) % p
    e = (p - acc) % p
    vec = [Fraction(0, 1)] * (p - 1)
    if e < p - 1:
        vec[e] = Fraction(1, 1)
    else:
        for j in range(p - 1):
            vec[j] = Fraction(-1, 1)
    return tuple(vec)


def qcyc_add(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a + b for a, b in zip(x, y))


def qcyc_sub(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a - b for a, b in zip(x, y))


def qcyc_scale(s: Fraction, x: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(s * a for a in x)


def qcyc_mul(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    deg = p - 1
    raw = [Fraction(0, 1)] * (2 * deg - 1)
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            raw[i + j] += a * b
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
    prod = qcyc_mul(x, qcyc_conj(x, p), p)
    assert all(prod[j] == 0 for j in range(1, len(prod)))
    return prod[0]


def orth_proj_frac(cols: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    """Exact orthogonal projector onto span(cols) over Q^N via Gram-Schmidt."""
    n = len(cols[0])
    basis: List[List[Fraction]] = []
    norms: List[Fraction] = []
    for col in cols:
        w = list(col)
        for b, bn in zip(basis, norms):
            dot = sum(w[i] * b[i] for i in range(n))
            w = [w[i] - (dot / bn) * b[i] for i in range(n)]
        nm = sum(x * x for x in w)
        if nm > 0:
            basis.append(w)
            norms.append(nm)
    P = [[Fraction(0, 1) for _ in range(n)] for _ in range(n)]
    for b, bn in zip(basis, norms):
        for i in range(n):
            for j in range(n):
                P[i][j] += (b[i] * b[j]) / bn
    return P


def exact_fraction_f3_col_bridge_audit(
    eng: MultiFieldColBridgeEngine, n: int, d1: int, d2: int, h_mode: str = "H_nw"
) -> Dict[str, Any]:
    """Exact Fraction + Q(omega) audit on F_3 for col(P',0)==D_col[P'], Q_U/Q_V col^{(iii)},
    r_1=r_2 vs P|(a2 b2 - a2' b2'), 1-sided |w_II| invariance of Diag_r, and (P,r)-pooled a2/b2-CS."""
    ff = FiniteFieldPy(3)
    p = 3
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(3, max(y1, y2, 5))
    qp = sv["q_pows"]
    vg1 = eng.get_vaughan_weights(3, y1, 1, 1)
    vg2 = eng.get_vaughan_weights(3, y2, 1, 1)
    d0_m1 = eng.get_d0_mask(3, y1)["mask"]
    c_II_all = vg2["c_II"]

    wII1_q = [Fraction(round(float(vg1["w_II"][i]) * y1), y1) for i in range(qp[y1])]
    wII2_q = [Fraction(round(float(vg2["w_II"][i]) * y2), y2) for i in range(qp[y2])]
    assert all(abs(float(wII1_q[i]) - float(vg1["w_II"][i])) < 1e-12 for i in range(qp[y1]))
    assert all(abs(float(wII2_q[i]) - float(vg2["w_II"][i])) < 1e-12 for i in range(qp[y2]))

    A1 = rough_monic_indices_fast(eng, sv, 3, d1, 1)
    B1 = rough_monic_indices_fast(eng, sv, 3, d2, 1)
    nr, nc = len(A1), len(B1)
    H = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
    cm = qp[m_deg]

    # Exact rational Q_U and Q_V projectors matching build_p_projectors
    def exact_proj_Q(d_p: int, idx_l: Sequence[int]) -> List[List[Fraction]]:
        sz = len(idx_l)
        vecs: List[List[Fraction]] = [[Fraction(1, 1)] * sz]
        if d_p == 2 and sz > 4:
            disc_vals = [ff.sub[ff.mul[idx // 3][idx // 3]][idx % 3] for idx in idx_l]
            for dv in sorted(set(disc_vals)):
                vecs.append([Fraction(1 if dv_k == dv else 0, 1) for dv_k in disc_vals])
        elif d_p >= 3 and sz > 6:
            for c_pt in (0, 1):
                vecs.append([Fraction(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d_p, idx), c_pt)], 1) for idx in idx_l])
        for k_i, idx in enumerate(idx_l):
            Ap = ff.monic_to_coeffs(d_p, idx)
            if not ff.poly_divmod(H, Ap)[1]:
                v = [Fraction(0, 1)] * sz
                v[k_i] = Fraction(1, 1)
                vecs.append(v)
        P_pr = orth_proj_frac(vecs)
        return [[Fraction(1 if i == j else 0, 1) - P_pr[i][j] for j in range(sz)] for i in range(sz)]

    Q_U = exact_proj_Q(d1, A1)
    Q_V = exact_proj_Q(d2, B1)
    zero_cyc = (Fraction(0, 1), Fraction(0, 1))

    def dft_qcyc(vec: List[Fraction]) -> List[Tuple[Fraction, Fraction]]:
        out = []
        for xi in range(cm):
            xp = ff.deg_lt_to_coeffs(m_deg, xi)
            acc = zero_cyc
            for ri in range(cm):
                if vec[ri] == 0:
                    continue
                rp = ff.deg_lt_to_coeffs(m_deg, ri)
                acc = qcyc_add(acc, qcyc_scale(vec[ri], exact_qomega_char(ff, xp, rp, m_deg)))
            out.append(acc)
        return out

    col0_eq_dcol_ok = True
    qu_iii_dcol_ok = True
    parseval_col_ok = True
    r_split_Pdiv_ok = True
    r_indep_P_ok = True
    onesided_diag_ok = True
    pooled_a2cs_ok = True
    pooled_b2cs_ok = True
    pooled_qu_cs_ok = True
    col_1pair_cs_ok = True
    fhat_sum_ok = True
    p_div_q2_ok = True

    # Test both both_wII and M1_Q1_wII_Q2
    for w_mode in ("both_wII", "M1_Q1_wII_Q2", "1sided_abs_Q2", "1sided_abs_Q1"):
        K_mat = [[Fraction(0, 1) for _ in range(nc)] for _ in range(nr)]
        F_r = [[[Fraction(0, 1) for _ in range(nc)] for _ in range(nr)] for _ in range(cm)]
        Mhat = [[[(Fraction(0, 1), Fraction(0, 1)) for _ in range(nc)] for _ in range(nr)] for _ in range(cm)]
        q1_star_map: Dict[Tuple[int, int], List[int]] = {}
        q2_star_map: Dict[Tuple[int, int], List[int]] = {}
        cop_mask = [[False] * nc for _ in range(nr)]

        for ai, a_idx in enumerate(A1):
            Ap = ff.monic_to_coeffs(d1, a_idx)
            for bi, b_idx in enumerate(B1):
                Bp = ff.monic_to_coeffs(d2, b_idx)
                if len(ff.poly_gcd(Ap, Bp)) != 1:
                    continue
                cop_mask[ai][bi] = True
                # Find Q1*, Q2*
                q1s: List[int] = []
                q2s: List[int] = []
                for q1i in range(qp[y1]):
                    Q1p = ff.monic_to_coeffs(y1, q1i)
                    qo, _ = ff.poly_divmod(Q1p, Bp)
                    if qo == [0] * m_deg + [1]:
                        rem = ff.poly_sub(H, ff.poly_mul(Ap, Q1p))
                        Q2p, r2 = ff.poly_divmod(rem, Bp)
                        if not r2 and len(Q2p) == y2 + 1 and Q2p[-1] == 1:
                            q1s, q2s = Q1p, Q2p
                            break
                q1_star_map[(ai, bi)] = q1s
                q2_star_map[(ai, bi)] = q2s
                f_vec: List[Fraction] = []
                for ri in range(cm):
                    rp = ff.deg_lt_to_coeffs(m_deg, ri)
                    q1p = ff.poly_sub(q1s, ff.poly_mul(Bp, rp))
                    q2p = ff.poly_add(q2s, ff.poly_mul(Ap, rp))
                    # Verify r = T^m - quo(Q1, P') independent of P!
                    quo_q1, _ = ff.poly_divmod(q1p, Bp)
                    tm_minus_r = ff.poly_sub([0] * m_deg + [1], rp)
                    if quo_q1 != tm_minus_r:
                        r_indep_P_ok = False
                    q1i = ff.coeffs_to_idx(q1p, y1)
                    q2i = ff.coeffs_to_idx(q2p, y2)
                    if w_mode == "both_wII":
                        v1, v2 = wII1_q[q1i], wII2_q[q2i]
                    elif w_mode == "M1_Q1_wII_Q2":
                        v1, v2 = Fraction(1 if d0_m1[q1i] else 0, 1), wII2_q[q2i]
                    elif w_mode == "1sided_abs_Q2":
                        v1, v2 = wII1_q[q1i], abs(wII2_q[q2i])
                    else:
                        v1, v2 = abs(wII1_q[q1i]), wII2_q[q2i]
                    fv = v1 * v2
                    f_vec.append(fv)
                    F_r[ri][ai][bi] = fv
                    K_mat[ai][bi] += fv

                fh = dft_qcyc(f_vec)
                for xi in range(cm):
                    Mhat[xi][ai][bi] = fh[xi]

        # 1) Check col(P', 0) == D_col[P'] and col^{(Q_U)}, col^{(iii)}
        D_col_dir = [sum(K_mat[ai][bi] ** 2 for ai in range(nr)) for bi in range(nc)]
        col_mat = [[sum(qcyc_norm2(Mhat[xi][ai][bi], p) for ai in range(nr)) for bi in range(nc)] for xi in range(cm)]
        if any(col_mat[0][bi] != D_col_dir[bi] for bi in range(nc)):
            col0_eq_dcol_ok = False

        # Q_U K and Q_U K Q_V at xi=0 vs Q_U Mhat(xi) and Q_U Mhat(xi) Q_V
        QU_K = [[sum(Q_U[i][k] * K_mat[k][j] for k in range(nr)) for j in range(nc)] for i in range(nr)]
        QU_K_QV = [[sum(QU_K[i][k] * Q_V[k][j] for k in range(nc)) for j in range(nc)] for i in range(nr)]
        Dcol_qu_dir = [sum(QU_K[ai][bi] ** 2 for ai in range(nr)) for bi in range(nc)]
        Dcol_iii_dir = [sum(QU_K_QV[ai][bi] ** 2 for ai in range(nr)) for bi in range(nc)]

        col_qu_mat = [[Fraction(0, 1)] * nc for _ in range(cm)]
        col_iii_mat = [[Fraction(0, 1)] * nc for _ in range(cm)]
        for xi in range(cm):
            # Q_U * Mhat[xi]
            qu_m = [[zero_cyc for _ in range(nc)] for _ in range(nr)]
            for i in range(nr):
                for j in range(nc):
                    acc = zero_cyc
                    for k in range(nr):
                        if Q_U[i][k] != 0:
                            acc = qcyc_add(acc, qcyc_scale(Q_U[i][k], Mhat[xi][k][j]))
                    qu_m[i][j] = acc
            # (Q_U * Mhat[xi]) * Q_V
            qu_m_qv = [[zero_cyc for _ in range(nc)] for _ in range(nr)]
            for i in range(nr):
                for j in range(nc):
                    acc = zero_cyc
                    for k in range(nc):
                        if Q_V[k][j] != 0:
                            acc = qcyc_add(acc, qcyc_scale(Q_V[k][j], qu_m[i][k]))
                    qu_m_qv[i][j] = acc
            for bi in range(nc):
                col_qu_mat[xi][bi] = sum(qcyc_norm2(qu_m[ai][bi], p) for ai in range(nr))
                col_iii_mat[xi][bi] = sum(qcyc_norm2(qu_m_qv[ai][bi], p) for ai in range(nr))

        if any(col_qu_mat[0][bi] != Dcol_qu_dir[bi] for bi in range(nc)):
            qu_iii_dcol_ok = False
        if any(col_iii_mat[0][bi] != Dcol_iii_dir[bi] for bi in range(nc)):
            qu_iii_dcol_ok = False

        # F_hat(xi) == sum_{P'} col(P', xi) and F_hat^{(iii)}(xi) == sum_{P'} col^{(iii)}(P', xi)
        for xi in range(cm):
            fhat_dir = sum(qcyc_norm2(Mhat[xi][ai][bi], p) for ai in range(nr) for bi in range(nc))
            if sum(col_mat[xi]) != fhat_dir:
                fhat_sum_ok = False
        if sum(col_iii_mat[0]) != sum(Dcol_iii_dir):
            fhat_sum_ok = False

        # Parseval E_xi[col(P', xi)] == Diag_r^{col}(P') & r_1=r_2 vs r_1!=r_2
        Diag_r_col = [sum(F_r[ri][ai][bi] ** 2 for ai in range(nr) for ri in range(cm)) for bi in range(nc)]
        for bi in range(nc):
            if sum(col_mat[xi][bi] for xi in range(cm)) / Fraction(cm, 1) != Diag_r_col[bi]:
                parseval_col_ok = False

        if w_mode == "both_wII":
            diag_both_ref = list(Diag_r_col)
        elif w_mode in ("1sided_abs_Q2", "1sided_abs_Q1"):
            if Diag_r_col != diag_both_ref:
                onesided_diag_ok = False

        # Exact Off_r^{col}(P', xi) & P | (a2^(1) b2^(1) - a2^(2) b2^(2)) check on sample P'
        if w_mode in ("both_wII", "M1_Q1_wII_Q2"):
            for bi in range(min(nc, 2)):
                Bp = ff.monic_to_coeffs(d2, B1[bi])
                # Autocorrelation C_col[t] = sum_P sum_r f_{P, P'}(r) f_{P, P'}(r - t)
                C_col = [Fraction(0, 1)] * cm
                for ai in range(nr):
                    if not cop_mask[ai][bi]:
                        continue
                    Ap = ff.monic_to_coeffs(d1, A1[ai])
                    q2s = q2_star_map[(ai, bi)]
                    for r1 in range(cm):
                        if F_r[r1][ai][bi] == 0:
                            continue
                        p1 = ff.deg_lt_to_coeffs(m_deg, r1)
                        q2_1 = ff.poly_add(q2s, ff.poly_mul(Ap, p1))
                        for r2 in range(cm):
                            if F_r[r2][ai][bi] == 0:
                                continue
                            p2 = ff.deg_lt_to_coeffs(m_deg, r2)
                            t_p = ff.poly_sub(p1, p2)
                            ti = ff.coeffs_to_idx(t_p, m_deg)
                            C_col[ti] += F_r[r1][ai][bi] * F_r[r2][ai][bi]
                            if r1 != r2:
                                q2_2 = ff.poly_add(q2s, ff.poly_mul(Ap, p2))
                                q_diff, rem_p = ff.poly_divmod(ff.poly_sub(q2_1, q2_2), Ap)
                                if rem_p or q_diff != t_p:
                                    r_split_Pdiv_ok = False
                                # Also check P | gcd(H - P' Q2^(1), H - P' Q2^(2))
                                g1 = ff.poly_sub(H, ff.poly_mul(Bp, q2_1))
                                g2 = ff.poly_sub(H, ff.poly_mul(Bp, q2_2))
                                if ff.poly_divmod(g1, Ap)[1] or ff.poly_divmod(g2, Ap)[1]:
                                    p_div_q2_ok = False
                if C_col[0] != Diag_r_col[bi]:
                    r_split_Pdiv_ok = False
                col_from_t = dft_qcyc(C_col)
                off_only = [Fraction(0, 1)] + C_col[1:]
                off_from_t = dft_qcyc(off_only)
                for xi in range(cm):
                    if col_from_t[xi][1] != 0 or col_from_t[xi][0] != col_mat[xi][bi]:
                        r_split_Pdiv_ok = False
                    if col_from_t[xi][0] != Diag_r_col[bi] + off_from_t[xi][0]:
                        r_split_Pdiv_ok = False

            # Exact (P, r)-pooled S(P', xi) = sum_P f_hat_{P, P'}(xi) and 1-step a2-CS / b2-CS
            # Plus Q_U-orthogonal S_u(P', xi) = sum_P u(P) f_hat_{P, P'}(xi) with u = Q_U[:, 0]
            u_row = [Q_U[ai][0] for ai in range(nr)]
            for bi in range(min(nc, 2)):
                for row_w in ([Fraction(1, 1)] * nr, u_row):
                    is_qu_vec = (row_w is u_row)
                    for da in range(2, y2 - 1):
                        db = y2 - da
                        ca, cb = qp[da], qp[db]
                        l2_cII = sum(Fraction(int(round(float(c_II_all[ca + a2i]))), 1) ** 2 for a2i in range(ca))
                        l2_lam = sum(Fraction(int(sv["lam"][cb + b2i]), 1) ** 2 for b2i in range(cb))

                        S_da = [zero_cyc] * cm
                        phi_a2: Dict[int, List[Tuple[Fraction, Fraction]]] = {}
                        psi_b2: Dict[int, List[Tuple[Fraction, Fraction]]] = {}
                        col_da_lhs = Fraction(0, 1)
                        col_da_1pair_cs = [Fraction(0, 1)] * cm

                        for ai in range(nr):
                            if not cop_mask[ai][bi]:
                                continue
                            Ap = ff.monic_to_coeffs(d1, A1[ai])
                            Bp = ff.monic_to_coeffs(d2, B1[bi])
                            q1s, q2s = q1_star_map[(ai, bi)], q2_star_map[(ai, bi)]
                            rw = row_w[ai]
                            phi_single_p: Dict[int, List[Tuple[Fraction, Fraction]]] = {}
                            f_single_p = [zero_cyc] * cm

                            for ri in range(cm):
                                rp = ff.deg_lt_to_coeffs(m_deg, ri)
                                q1p = ff.poly_sub(q1s, ff.poly_mul(Bp, rp))
                                q2p = ff.poly_add(q2s, ff.poly_mul(Ap, rp))
                                q1i = ff.coeffs_to_idx(q1p, y1)
                                w1v = wII1_q[q1i] if w_mode == "both_wII" else Fraction(1 if d0_m1[q1i] else 0, 1)
                                w1_rw = w1v * rw
                                if w1_rw == 0:
                                    continue
                                for a2i in range(ca):
                                    ap2 = ff.monic_to_coeffs(da, a2i)
                                    bp2, rem = ff.poly_divmod(q2p, ap2)
                                    if not rem and len(bp2) == db + 1 and bp2[-1] == 1:
                                        b2i = ff.coeffs_to_idx(bp2, db)
                                        c_a2 = Fraction(int(round(float(c_II_all[ca + a2i]))), 1)
                                        l_b2 = Fraction(int(sv["lam"][cb + b2i]), 1)
                                        if c_a2 == 0 or l_b2 == 0:
                                            continue
                                        if a2i not in phi_a2:
                                            phi_a2[a2i] = [zero_cyc] * cm
                                        if b2i not in psi_b2:
                                            psi_b2[b2i] = [zero_cyc] * cm
                                        if a2i not in phi_single_p:
                                            phi_single_p[a2i] = [zero_cyc] * cm
                                        for xi in range(cm):
                                            xp = ff.deg_lt_to_coeffs(m_deg, xi)
                                            ch = exact_qomega_char(ff, xp, rp, m_deg)
                                            term_full = qcyc_scale(Fraction(-1, y2) * c_a2 * l_b2 * w1_rw, ch)
                                            S_da[xi] = qcyc_add(S_da[xi], term_full)
                                            phi_a2[a2i][xi] = qcyc_add(phi_a2[a2i][xi], qcyc_scale(l_b2 * w1_rw, ch))
                                            psi_b2[b2i][xi] = qcyc_add(psi_b2[b2i][xi], qcyc_scale(c_a2 * w1_rw, ch))
                                            if not is_qu_vec:
                                                f_single_p[xi] = qcyc_add(f_single_p[xi], term_full)
                                                phi_single_p[a2i][xi] = qcyc_add(
                                                    phi_single_p[a2i][xi], qcyc_scale(l_b2 * w1v, ch)
                                                )
                            if not is_qu_vec:
                                for xi in range(cm):
                                    if xi == 0:
                                        col_da_lhs += qcyc_norm2(f_single_p[xi], p)
                                    rhs_p = (l2_cII / Fraction(y2 * y2, 1)) * sum(
                                        qcyc_norm2(phi_single_p[a2i][xi], p) for a2i in phi_single_p
                                    )
                                    col_da_1pair_cs[xi] += rhs_p

                        for xi in range(cm):
                            lhs = Fraction(y2 * y2, 1) * qcyc_norm2(S_da[xi], p)
                            rhs_a2 = l2_cII * sum(qcyc_norm2(phi_a2[a2i][xi], p) for a2i in phi_a2)
                            rhs_b2 = l2_lam * sum(qcyc_norm2(psi_b2[b2i][xi], p) for b2i in psi_b2)
                            if lhs > rhs_a2:
                                if is_qu_vec:
                                    pooled_qu_cs_ok = False
                                else:
                                    pooled_a2cs_ok = False
                            if lhs > rhs_b2:
                                if is_qu_vec:
                                    pooled_qu_cs_ok = False
                                else:
                                    pooled_b2cs_ok = False
                        if (not is_qu_vec) and col_da_lhs > col_da_1pair_cs[0]:
                            col_1pair_cs_ok = False

    return {
        "col0_eq_dcol_ok": col0_eq_dcol_ok,
        "qu_iii_dcol_ok": qu_iii_dcol_ok,
        "parseval_col_ok": parseval_col_ok,
        "r_split_Pdiv_ok": r_split_Pdiv_ok,
        "r_indep_P_ok": r_indep_P_ok,
        "onesided_diag_ok": onesided_diag_ok,
        "pooled_a2cs_ok": pooled_a2cs_ok,
        "pooled_b2cs_ok": pooled_b2cs_ok,
        "pooled_qu_cs_ok": pooled_qu_cs_ok,
        "col_1pair_cs_ok": col_1pair_cs_ok,
        "fhat_sum_ok": fhat_sum_ok,
        "p_div_q2_ok": p_div_q2_ok,
    }


def run_part0(eng: MultiFieldColBridgeEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 146)
    print("PART 0: Exact fractions.Fraction (28 >= 26 Checks) & F_3..F_9 (n = 6..8) col/D_col Bridge Exactness Ledger")
    print("=" * 146)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66

    ev_full = {c: eval_res66_per_t_frac(*c, alpha=1 - c[0] - c[1], oriented=True) for c in res_66}
    ev_half = {c: eval_res66_per_t_frac(*c, alpha=(1 - c[0] - c[1]) / 2, oriented=True) for c in res_66}

    m_vals = {c: ev_full[c]["m"] for c in res_66}
    m2_vals = {c: 1 - c[1] for c in res_66}
    hm2_vals = {c: m2_vals[c] / 2 for c in res_66}
    gamma_pool_mid = {c: Fraction(3, 4) * m2_vals[c] for c in res_66}
    p_uncanc_rms = {c: c[0] + m_vals[c] / 2 for c in res_66}

    cells_2x1_lt_1 = [c for c in res_66 if 2 * c[0] < 1]
    cells_m2_2_gt_x1 = [c for c in res_66 if hm2_vals[c] > c[0]]
    cells_m2_2_ge_x1 = [c for c in res_66 if hm2_vals[c] >= c[0]]
    cells_m2_2_lt_x1 = [c for c in res_66 if hm2_vals[c] < c[0]]
    cells_pool_lt_p_unc = [c for c in res_66 if gamma_pool_mid[c] < p_uncanc_rms[c]]
    cells_pool_le_p_unc = [c for c in res_66 if gamma_pool_mid[c] <= p_uncanc_rms[c]]
    cells_hm2_lt_half = [c for c in res_66 if hm2_vals[c] < Fraction(1, 2)]
    cells_mp2_lt_m2 = [c for c in res_66 if 1 - (c[0] + c[1]) / 2 < m2_vals[c]]

    q0_full = max(v["q0_s2"] for v in ev_full.values())
    q0_half = max(v["q0_s2"] for v in ev_half.values())
    q0_betti = Fraction(262144, 729)
    # BLM k=8 D_col <= O(q^{1-x2}) exact exponents from exp200/exp208
    exp_k8_or = max(min(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)
    exp_k8_un = max(max(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)

    qs_500 = odd_qs_up_to(500)
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > q0_betti]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_full_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_full, 2)[0]]
    cov_half_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_half, 2)[0]]

    # Pure Q[T] polynomial check of (P, r) -> (Q_1, Q_2) & r = T^m - quo(Q_1, P')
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
    r1_q = [Fraction(5), Fraction(-3)]
    r2_q = [Fraction(-2), Fraction(4)]
    H_q = p_add(p_mul(P_q, Q1s_q), p_mul(Pp_q, Q2s_q))
    Q2_1 = p_add(Q2s_q, p_mul(P_q, r1_q))
    Q2_2 = p_add(Q2s_q, p_mul(P_q, r2_q))
    diff_q2_q = p_sub(Q2_1, Q2_2)
    pt_q = p_mul(P_q, p_sub(r1_q, r2_q))

    # Exact F_3 Q(omega) audits on n=6 (2,2) & n=7 (2,3) & n=7 (2,2)
    au_622_nw = exact_fraction_f3_col_bridge_audit(eng, 6, 2, 2, "H_nw")
    au_622_hw = exact_fraction_f3_col_bridge_audit(eng, 6, 2, 2, "H_w")
    au_723_nw = exact_fraction_f3_col_bridge_audit(eng, 7, 2, 3, "H_nw")
    au_723_hw = exact_fraction_f3_col_bridge_audit(eng, 7, 2, 3, "H_w")
    au_722_nw = exact_fraction_f3_col_bridge_audit(eng, 7, 2, 2, "H_nw")
    all_au = [au_622_nw, au_622_hw, au_723_nw, au_723_hw, au_722_nw]

    pt_32_42 = (Fraction(8, 25), Fraction(21, 50))
    pt_32_32 = (Fraction(8, 25), Fraction(8, 25))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_42_32 = (Fraction(21, 50), Fraction(8, 25))

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_col_0_eq_Dcol_F3_n6_n7", all(x["col0_eq_dcol_ok"] for x in all_au), "col(P', 0) == D_{col}[P'] identically on F3 n=6(2,2) & n=7(2,3),(2,2) (H_nw, H_w)"),
        ("F02_col_QU_iii_eq_Dcol_iii", all(x["qu_iii_dcol_ok"] for x in all_au), "col^{(Q_U)}(P',0)==(K^T Q_U K)_{P',P'} & col^{(iii)}(P',0)==D_{col}^{(iii)}[P']"),
        ("F03_sum_Pp_col_eq_Fhat_iii", all(x["fhat_sum_ok"] for x in all_au), "sum_{P'} col(P', xi) == F_hat(xi) & sum_{P'} col^{(iii)}(P',0) == S_2^{(iii)}"),
        ("F04_Vm_Parseval_col_exact", all(x["parseval_col_ok"] for x in all_au), "E_{xi in V_m}[col(P', xi)] == Diag_r^{col}(P') = sum_{P,r} f_{P,P'}(r)^2"),
        ("F05_col_r_diag_off_Qomega", all(x["r_split_Pdiv_ok"] for x in all_au), "col(P',xi) == Diag_r^{col}(P') + Off_r^{col}(P',xi) & Q2^(1)-Q2^(2) == P(r1-r2)"),
        ("F06_P_div_H_minus_Pp_Q2", all(x["p_div_q2_ok"] for x in all_au), "r1 != r2 => P | gcd(H - P' Q2^(1), H - P' Q2^(2)) identically"),
        ("F07_r_eq_Tm_minus_quo_Q1", all(x["r_indep_P_ok"] for x in all_au), "quo(Q1, P') == T^m - r => r depends ONLY on (Q1, P'), independent of P"),
        ("F08_QT_Q2_diff_eq_Pt", diff_q2_q == pt_q and len(H_q) == 7, "Over Q[T]: (Q2*+P r1)-(Q2*+P r2) == P(r1-r2) & deg conservation"),
        ("F09_1sided_abs_Diag_r_inv", all(x["onesided_diag_ok"] for x in all_au), "(w1*|w2|)^2 == (|w1|*w2)^2 == (w1*w2)^2 => Diag_r^{col}(P') invariant under 1-sided |w_II|"),
        ("F10_pooled_Pr_S_a2CS_exact", all(x["pooled_a2cs_ok"] for x in all_au), "(P,r)-pooled |S_{da}(P',xi)|^2 <= m2^{-2} L2(c_II) sum_{a2} |sum_{P,b2}|^2 in Q(omega)"),
        ("F11_pooled_Pr_S_b2CS_exact", all(x["pooled_b2cs_ok"] for x in all_au), "(P,r)-pooled |S_{da}(P',xi)|^2 <= m2^{-2} L2(Lam) sum_{b2} |sum_{P,a2}|^2 in Q(omega)"),
        ("F12_pooled_QU_vec_CS_exact", all(x["pooled_qu_cs_ok"] for x in all_au), "Q_U-orthogonal S_u(P',xi) = sum_P u(P) f_hat_{P,P'}(xi) obeys exact a2/b2-CS"),
        ("F13_col_1pair_Psum_CS_exact", all(x["col_1pair_cs_ok"] for x in all_au), "sum_P |f_hat_{P,P',da}|^2 <= m2^{-2} L2(c_II) sum_P sum_{a2} |sum_{b2}|^2 exact"),
        ("F14_Pr_pool_dim_eq_m2", all(c[0] + m_vals[c] == m2_vals[c] for c in res_66), "(P, r)-pooled ambient d_1 + m == 1 - x_2 = m_2 in [0.58, 0.68] on 66/66"),
        ("F15_pool_twice_half_m2", all(m2_vals[c] - hm2_vals[c] == hm2_vals[c] and hm2_vals[c] >= Fraction(29, 100) for c in res_66), "m_2 - m_2/2 == m_2/2 >= 0.29 on ALL 66/66 cells (vs 1-pair m_2/2 >= m on 60/66)"),
        ("F16_2x1_lt_1_all_66", len(cells_2x1_lt_1) == 66 and max(2 * c[0] for c in res_66) == Fraction(21, 25), "2 x_1 <= 0.84 < 1 on ALL 66/66 cells"),
        ("F17_m2_2_vs_x1_6_9_57", len(cells_m2_2_gt_x1) == 6 and len(cells_m2_2_ge_x1) == 9 and len(cells_m2_2_lt_x1) == 57, "m_2/2 > x_1 on 6/66 cells (>= on 9/66, < on 57/66)"),
        ("F18_pin_3242_vs_3232_m2_2", hm2_vals[pt_32_42] == Fraction(29, 100) < pt_32_42[0] and hm2_vals[pt_32_32] == Fraction(17, 50) > pt_32_32[0], "(0.32,0.42): m_2/2=0.29 < x_1=0.32; (0.32,0.32): m_2/2=0.34 > x_1=0.32"),
        ("F19_pin_3737_4232_m2_2", hm2_vals[pt_37_37] == Fraction(63, 200) < pt_37_37[0] and hm2_vals[pt_42_32] == Fraction(17, 50) < pt_42_32[0], "(0.37,0.37): 0.315 < 0.37; (0.42,0.32): 0.34 < 0.42"),
        ("F20_1mx2_half_lt_half_66", len(cells_hm2_lt_half) == 66 and max(hm2_vals.values()) == Fraction(17, 50), "(1 - x_2)/2 = m_2/2 <= 0.34 < 0.50 on ALL 66/66 cells"),
        ("F21_pool_diag_3m2_4_lt_m2", all(gamma_pool_mid[c] < m2_vals[c] and m2_vals[c] - gamma_pool_mid[c] >= Fraction(29, 200) for c in res_66), "(P,r)-pooled Diag gamma=3m2/4 < m2 by m2/4 >= 0.145 on ALL 66/66"),
        ("F22_pool_diag_vs_Puncanc", len(cells_pool_lt_p_unc) == 57 and len(cells_pool_le_p_unc) == 60, "3 m_2/4 < x_1 + m/2 <=> 2 x_1 + x_2 > 1 on 57/66 (<= on 60/66)"),
        ("F23_MP2_vs_Dcol_30_6_30", len(cells_mp2_lt_m2) == 30 and sum(1 for c in res_66 if 1 - (c[0]+c[1])/2 == m2_vals[c]) == 6, "D_col MP_2 < m_2 iff x_1 > x_2 (30/66 strict, 6/66 tie, 30/66 fail)"),
        ("F24_BLM_k8_Dcol_q0_lt_3", exp_k8_or == Fraction(592, 467) and exp_k8_un == Fraction(14, 9) and 2 ** float(exp_k8_un) < 3.0, f"D_col <= O(q^m2) => BLM k=8 q0 = {2**float(exp_k8_or):.3f}/{2**float(exp_k8_un):.3f} < 3 (106/106)"),
        ("F25_alpha_m_719_102Nat", q0_full == Fraction(37, 13) and len(cov_full_nat) == 102 and check_power_2_nat(11, 11, q0_full, 2)[0], f"col<=O(q^m2) => F_hat<=O(q^n) => alpha=m => 2^(37/13)={2**float(q0_full):.4f} (p0=11, 102/106)"),
        ("F26_alpha_m2_5171_84Nat", q0_half == Fraction(74, 13) and len(cov_half_nat) == 84 and check_power_2_nat(59, 59, q0_half, 2)[0], f"alpha=m/2 => 2^(74/13)={2**float(q0_half):.4f} (p0=59, 84/106 Nat)"),
        ("F27_PureBetti_35959_GL2_4556", len(cov_betti) == 24 and len(cov_gl2) == 86 and q0_betti == Fraction(262144, 729), "Pure-Betti 359.59 (24/106) & GL_2(5/8) 45.56 (86/106 Nat)"),
        ("F28_cell_37_37_bridge_pin", m_vals[pt_37_37] == Fraction(13, 50) and m2_vals[pt_37_37] == Fraction(63, 100) and gamma_pool_mid[pt_37_37] == Fraction(189, 400) and p_uncanc_rms[pt_37_37] == Fraction(1, 2), "(0.37,0.37): m=0.26, m2=0.63, 3m2/4=0.4725 < x1+m/2=0.50"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<28s} | {info}")

    # [0B] Finite-field exactness across F_3..F_9 (n = 6..8): C99 vs Python & identities
    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8): col(P',0)==D_col, Parseval, & Pooled-(P,r) CS:")
    ff_grid = [
        (3, 6, 2, 2), (3, 7, 2, 3), (3, 7, 2, 2), (3, 8, 3, 3), (3, 8, 2, 3), (3, 8, 3, 4),
        (5, 6, 2, 2), (5, 7, 2, 3), (5, 7, 2, 2), (5, 8, 3, 3), (5, 8, 2, 3), (5, 8, 3, 4),
        (7, 6, 2, 2), (7, 7, 2, 3), (7, 7, 2, 2), (7, 8, 3, 3), (7, 8, 2, 3), (7, 8, 3, 4),
        (9, 6, 2, 2), (9, 7, 2, 3), (9, 7, 2, 2), (9, 8, 3, 3), (9, 8, 3, 4),
    ]
    ff_checks = 0
    dcol_mism = pars_mism = smat_mism = cs_mism = rdiag_mism = 0

    for q, n, d1, d2 in ff_grid:
        y1, y2 = n - d1, n - d2
        vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        m1_q1 = eng.get_d0_mask(q, y1)["m1_arr"]
        for htag in ("H_nw", "H_w"):
            for w1p, w2p, check_pool in (
                (vg1["w_II"], vg2["w_II"], True),
                (m1_q1, vg2["w_II"], True),
                (vg1["w_II"], vg2["w_II_abs"], False),
            ):
                br = run_col_dcol_bridge(eng, q, n, d1, d2, htag, w1p, w2p, D0=1, compute_iii=True)
                if br["dcol_match_err"] > 1e-8:
                    dcol_mism += 1; mismatches += 1
                if br["parseval_raw_err"] > 1e-8 or br["parseval_iii_err"] > 1e-8:
                    pars_mism += 1; mismatches += 1
                if w1p is vg1["w_II"] and w2p is vg2["w_II"]:
                    dg_both = br["_dg_raw_l"]
                elif w2p is vg2["w_II_abs"]:
                    if max(abs(a - b) for a, b in zip(br["_dg_raw_l"], dg_both)) > 1e-8:
                        rdiag_mism += 1; mismatches += 1
                ff_checks += 3

                if check_pool:
                    pl = run_pooled_Pr_a2cs(eng, q, n, d1, d2, htag, w1p, None, D0=1)
                    if pl["S_match_err"] > 1e-8:
                        smat_mism += 1; mismatches += 1
                    if pl["Sle2_qm2"] > pl["tri_a2_le_qm2"] + 1e-8 or pl["S2_max_qm2"] > pl["tri_hyb_qm2"] + 1e-8:
                        cs_mism += 1; mismatches += 1
                    if abs(pl["col_max_qm2"] - br["col_max_qd1m"]) > 1e-8:
                        dcol_mism += 1; mismatches += 1
                    ff_checks += 3

    dt = time.perf_counter() - t_start
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mismatches} "
        f"(dcol={dcol_mism}, parseval={pars_mism}, S_match={smat_mism}, cs_ineq={cs_mism}, 1sided_diag={rdiag_mism}) | {dt:.2f}s"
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
        "m_vals": m_vals,
        "m2_vals": m2_vals,
        "hm2_vals": hm2_vals,
        "gamma_pool_mid": gamma_pool_mid,
        "p_uncanc_rms": p_uncanc_rms,
        "cov_betti": cov_betti,
        "cov_gl2": cov_gl2,
        "cov_full_nat": cov_full_nat,
        "cov_half_nat": cov_half_nat,
        "q0_full": q0_full,
        "q0_half": q0_half,
        "exp_k8_or": exp_k8_or,
        "exp_k8_un": exp_k8_un,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- F_3..F_9 (n = 6..8) col/D_col Bridge, 1-Sided Drop, & Pooled CS
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldColBridgeEngine) -> Dict[str, Any]:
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
        "both_wII",
        "M1_Q1_wII_Q2",
        "wII_Q1_M1_Q2",
        "1sided_abs_Q2",
        "1sided_abs_Q1",
        "unw_Q1_wII_Q2",
        "both_abs",
    ]

    a1_rows: List[Dict[str, Any]] = []
    a3_rows: List[Dict[str, Any]] = []

    for n, d1, d2, label, qs in configs:
        y1, y2 = n - d1, n - d2
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
            vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
            vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
            m1_q1 = eng.get_d0_mask(q, y1)["m1_arr"]
            m1_q2 = eng.get_d0_mask(q, y2)["m1_arr"]
            A1 = rough_monic_indices_fast(eng, sv, q, d1, 1)
            nr = len(A1)
            # First Q_U row vector (normalized to max |u|=1/sqrt(1) -> sum u^2 = nr so scale matches)
            H_nw_tmp = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            bas_L_nw = build_p_projectors(ff, d1, A1, H_nw_tmp)
            # Pick a Q_U-orthogonal direction (orthogonal to 1_P): second basis vector scaled by sqrt(nr)
            if len(bas_L_nw) >= 2:
                qu_vec = (ctypes.c_double * nr)(*[math.sqrt(float(nr)) * v for v in bas_L_nw[1]])
            else:
                qu_vec = (ctypes.c_double * nr)(*[1.0 if i % 2 == 0 else -1.0 for i in range(nr)])

            tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
            for htag in tgts:
                mode_w = {
                    "both_wII":      (vg1["w_II"],     vg2["w_II"]),
                    "M1_Q1_wII_Q2":  (m1_q1,           vg2["w_II"]),
                    "wII_Q1_M1_Q2":  (vg1["w_II"],     m1_q2),
                    "1sided_abs_Q2": (vg1["w_II"],     vg2["w_II_abs"]),
                    "1sided_abs_Q1": (vg1["w_II_abs"], vg2["w_II"]),
                    "unw_Q1_wII_Q2": (None,            vg2["w_II"]),
                    "both_abs":      (vg1["w_II_abs"], vg2["w_II_abs"]),
                }
                for mname in a1_modes:
                    w1p, w2p = mode_w[mname]
                    br = run_col_dcol_bridge(eng, q, n, d1, d2, htag, w1p, w2p, D0=1, compute_iii=True)
                    br["label"] = label
                    br["mode"] = mname
                    # Drop heavy arrays after keeping summary
                    br_slim = {k: v for k, v in br.items() if not k.startswith("_")}
                    a1_rows.append(br_slim)

                # Pooled (P, r) a_2-CS across both_wII, M1_Q1_wII_Q2, unw_Q1_wII_Q2, & Q_U-orth S_u(P', xi)
                for wtag, w1p, rwt in (
                    ("both_wII",     vg1["w_II"], None),
                    ("M1_Q1_wII_Q2", m1_q1,       None),
                    ("unw_Q1_wII",   None,        None),
                    ("both_QU_vec",  vg1["w_II"], qu_vec),
                    ("M1_QU_vec",    m1_q1,       qu_vec),
                ):
                    pl = run_pooled_Pr_a2cs(eng, q, n, d1, d2, htag, w1p, rwt, D0=1)
                    pl["label"] = label
                    pl["wtag"] = wtag
                    a3_rows.append(pl)

    # Print Part A1: col(P', xi) vs col^{(Q_U)} vs col^{(iii)} & F_hat / t_0
    print("\n" + "=" * 146)
    print("PART A1: col(P', xi) == D_col[P'] (xi=0) & col^{(iii)}(P', xi) Bridge, L^inf vs Mean, and F_hat/t_0 (F_3..F_9)")
    print("=" * 146)
    print(
        f"    {'mode':<14s} | {'col/qnm':>8s} {'(xi=0)':>7s} {'(nz)':>7s} {'mean':>7s} | "
        f"{'col/qd1m':>8s} {'(xi=0)':>7s} {'(nz)':>7s} | "
        f"{'iii/qnm':>8s} {'iii/qd1m':>8s} {'(0)':>7s} {'(nz)':>7s} | "
        f"{'Fh/t0':>7s} {'Fhiii/t0':>8s}"
    )
    print("    " + "-" * 138)

    a1_summary: Dict[str, Dict[str, float]] = {}
    for mname in a1_modes:
        sub = [r for r in a1_rows if r["mode"] == mname]
        sm: Dict[str, float] = {
            "col_qnm": max(r["col_max_qnm"] for r in sub),
            "col0_qnm": max(r["col_0_max_qnm"] for r in sub),
            "colnz_qnm": max(r["col_nz_max_qnm"] for r in sub),
            "col_mn_qnm": max(r["col_mean_qnm"] for r in sub),
            "col_qd1m": max(r["col_max_qd1m"] for r in sub),
            "col0_qd1m": max(r["col_0_max_qd1m"] for r in sub),
            "colnz_qd1m": max(r["col_nz_max_qd1m"] for r in sub),
            "col_mn_qd1m": max(r["col_mean_qd1m"] for r in sub),
            "iii_qnm": max(r["col_iii_max_qnm"] for r in sub),
            "iii_qd1m": max(r["col_iii_max_qd1m"] for r in sub),
            "iii0_qd1m": max(r["col_iii_0_max_qd1m"] for r in sub),
            "iiinz_qd1m": max(r["col_iii_nz_max_qd1m"] for r in sub),
            "fh_t0": max(r["Fhat_max_t0"] for r in sub),
            "fhiii_t0": max(r["Fhat_iii_max_t0"] for r in sub),
            "fhiii_0_t0": max(r["Fhat_iii_0_t0"] for r in sub),
            "fhiii_nz_t0": max(r["Fhat_iii_nz_t0"] for r in sub),
            "diag_qd1m": max(r["diag_max_qd1m"] for r in sub),
            "off_qd1m": max(r["off_max_qd1m"] for r in sub),
            "off_nz_qd1m": max(r["off_nz_max_qd1m"] for r in sub),
            "off_diag_rat": max(r["off_max_over_diag"] for r in sub),
            "diag_iii_qd1m": max(r["diag_iii_max_qd1m"] for r in sub),
            "off_iii_qd1m": max(r["off_iii_max_qd1m"] for r in sub),
            "col_mnD": max(r["col_over_meanDiag"] for r in sub),
            "iii_mnD": max(r["col_iii_over_meanDiag"] for r in sub),
        }

        # Honest OLS q-slopes across m >= 2 (H_nw & H_w)
        sl_cqnm, sl_cqd1, sl_iiiq, sl_iiid, sl_fh, sl_fhi, sl_dg, sl_off, sl_cmnD, sl_imnD = [], [], [], [], [], [], [], [], [], []
        for _, _, _, label, _ in configs:
            for htag in ("H_nw", "H_w"):
                csub = [r for r in sub if r["label"] == label and r["tgt"] == htag and r["m"] >= 2]
                if len(csub) >= 2:
                    lqs = [math.log(float(r["q"])) for r in csub]
                    sl_cqnm.append(ols_slope(lqs, [math.log(max(1e-12, r["col_max_qnm"])) for r in csub]))
                    sl_cqd1.append(ols_slope(lqs, [math.log(max(1e-12, r["col_max_qd1m"])) for r in csub]))
                    sl_iiiq.append(ols_slope(lqs, [math.log(max(1e-12, r["col_iii_max_qnm"])) for r in csub]))
                    sl_iiid.append(ols_slope(lqs, [math.log(max(1e-12, r["col_iii_max_qd1m"])) for r in csub]))
                    sl_fh.append(ols_slope(lqs, [math.log(max(1e-12, r["Fhat_max_t0"])) for r in csub]))
                    sl_fhi.append(ols_slope(lqs, [math.log(max(1e-12, r["Fhat_iii_max_t0"])) for r in csub]))
                    sl_dg.append(ols_slope(lqs, [math.log(max(1e-12, r["diag_max_qd1m"])) for r in csub]))
                    sl_off.append(ols_slope(lqs, [math.log(max(1e-12, r["off_max_qd1m"])) for r in csub]))
                    sl_cmnD.append(ols_slope(lqs, [math.log(max(1e-12, r["col_over_meanDiag"])) for r in csub]))
                    sl_imnD.append(ols_slope(lqs, [math.log(max(1e-12, r["col_iii_over_meanDiag"])) for r in csub]))
        sm["sl_cqnm"] = sum(sl_cqnm) / len(sl_cqnm)
        sm["sl_cqd1"] = sum(sl_cqd1) / len(sl_cqd1)
        sm["sl_iiiq"] = sum(sl_iiiq) / len(sl_iiiq)
        sm["sl_iiid"] = sum(sl_iiid) / len(sl_iiid)
        sm["sl_fh"] = sum(sl_fh) / len(sl_fh)
        sm["sl_fhi"] = sum(sl_fhi) / len(sl_fhi)
        sm["sl_dg"] = sum(sl_dg) / len(sl_dg)
        sm["sl_off"] = sum(sl_off) / len(sl_off)
        sm["sl_cmnD"] = sum(sl_cmnD) / len(sl_cmnD)
        sm["sl_imnD"] = sum(sl_imnD) / len(sl_imnD)
        a1_summary[mname] = sm

        print(
            f"    {mname:<14s} | {sm['col_qnm']:8.4f} {sm['col0_qnm']:7.4f} {sm['colnz_qnm']:7.4f} {sm['col_mn_qnm']:7.4f} | "
            f"{sm['col_qd1m']:8.4f} {sm['col0_qd1m']:7.4f} {sm['colnz_qd1m']:7.4f} | "
            f"{sm['iii_qnm']:8.4f} {sm['iii_qd1m']:8.4f} {sm['iii0_qd1m']:7.4f} {sm['iiinz_qd1m']:7.4f} | "
            f"{sm['fh_t0']:7.3f} {sm['fhiii_t0']:8.3f}"
        )

    print("\n  [A1-OLS] Honest Log-q Slopes across m >= 2 (`F_3..F_9`, H_nw & H_w) + H_nw-only col^{(iii)}/q^(d1+m):")
    for mname in a1_modes:
        sm = a1_summary[mname]
        sub_nw = [r for r in a1_rows if r["mode"] == mname and r["tgt"] == "H_nw" and r["m"] >= 2]
        sl_nw_iiid = []
        for _, _, _, label, _ in configs:
            cs = [r for r in sub_nw if r["label"] == label]
            if len(cs) >= 2:
                sl_nw_iiid.append(ols_slope([math.log(float(r["q"])) for r in cs], [math.log(max(1e-12, r["col_iii_max_qd1m"])) for r in cs]))
        nw_sl = sum(sl_nw_iiid) / len(sl_nw_iiid)
        print(
            f"    {mname:<14s} | col/q^(n-m)={sm['sl_cqnm']:+.3f}, col/mnD={sm['sl_cmnD']:+.3f} (mx={sm['col_mnD']:.2f}) | "
            f"iii/q^(d1+m)={sm['sl_iiid']:+.3f} (H_nw:{nw_sl:+.3f}), iii/mnD={sm['sl_imnD']:+.3f} (mx={sm['iii_mnD']:.2f}) | "
            f"Fh/t0={sm['sl_fh']:+.3f}, Fhiii/t0={sm['sl_fhi']:+.3f}"
        )

    # Print Part A2: r1=r2 Diag vs r1!=r2 Off inside col(P', xi) + 1-sided |w_II| drop
    print("\n" + "=" * 146)
    print("PART A2: Fixed-P' P-Pooled Bilinear col(P', xi) = Diag_r(t=0) + Off_r(t!=0) & 1-Sided |w_{II}| Drop (Q_1 vs Q_2)")
    print("=" * 146)
    print(
        f"    {'mode':<14s} | {'Diag/qd1m':>9s} {'Off/qd1m':>9s} {'Offnz/qd1m':>10s} {'Off/Diag':>8s} | "
        f"{'Diag_iii':>8s} {'Off_iii':>8s} | {'OLS_Diag':>8s} {'OLS_Off':>8s} | {'n8_(3,3) H_nw q3->q9 col_iii/qd1m'}"
    )
    print("    " + "-" * 136)
    for mname in a1_modes:
        sm = a1_summary[mname]
        pts33 = [next(r for r in a1_rows if r["mode"] == mname and r["label"] == "n8_(3,3)_m2" and r["tgt"] == "H_nw" and r["q"] == q) for q in [3, 5, 7, 9]]
        pstr = ", ".join(f"q{r['q']}:{r['col_iii_max_qd1m']:.3f}" for r in pts33)
        print(
            f"    {mname:<14s} | {sm['diag_qd1m']:9.4f} {sm['off_qd1m']:9.4f} {sm['off_nz_qd1m']:10.4f} {sm['off_diag_rat']:8.3f} | "
            f"{sm['diag_iii_qd1m']:8.4f} {sm['off_iii_qd1m']:8.4f} | {sm['sl_dg']:+8.3f} {sm['sl_off']:+8.3f} | {pstr}"
        )

    print("\n  [A2-Detail] Why `1sided_abs_Q2` vs `1sided_abs_Q1` behave differently on H_nw & H_w (n7_(2,2)_m3 & n8_(3,4)_m1):")
    for label, qs_sel in [("n7_(2,2)_m3", [3, 5, 7, 9]), ("n8_(3,4)_m1", [3, 5, 7, 9])]:
        for htag in ("H_nw", "H_w"):
            for mname in ("both_wII", "M1_Q1_wII_Q2", "1sided_abs_Q2", "1sided_abs_Q1", "both_abs"):
                pts = [next(r for r in a1_rows if r["mode"] == mname and r["label"] == label and r["tgt"] == htag and r["q"] == q) for q in qs_sel]
                lqs = [math.log(float(r["q"])) for r in pts]
                sl_c = ols_slope(lqs, [math.log(max(1e-12, r["col_iii_max_qd1m"])) for r in pts])
                sl_o = ols_slope(lqs, [math.log(max(1e-12, r["off_max_qd1m"])) for r in pts])
                vstr = ", ".join(f"q{r['q']}:({r['col_max_qd1m']:.2f},{r['col_iii_max_qd1m']:.2f})" for r in pts)
                print(f"    {label} {htag:<4s} {mname:<14s} | (col,iii)/qd1m: {vstr:<54s} | OLS(iii,Off)=({sl_c:+.3f},{sl_o:+.3f})")

    # Print Part A3: (P, r)-Pooled S(P', xi) & a_2-outside / b_2-outside CS
    print("\n" + "=" * 146)
    print("PART A3: (P, r)-Pooled S(P', xi) = sum_P f_hat_{P,P'}(xi) & a_2-Outside CS vs 1-Pair P-Summed CS (Norm by q^{m_2} = q^{d1+m})")
    print("=" * 146)
    print(
        f"    {'wtag':<13s} | {'|S|^2/qm2':>9s} {'(xi=0)':>8s} {'(nz)':>8s} {'mean|S|^2':>9s} | "
        f"{'CS_a2le':>8s} {'dgP_le':>7s} {'dgAll':>7s} {'Off_a2':>8s} | "
        f"{'tri_hyb':>8s} {'hyb_dgP':>7s} {'mean_hyb':>8s} | {'1p_a2_P':>8s}"
    )
    print("    " + "-" * 138)

    a3_summary: Dict[str, Dict[str, float]] = {}
    for wtag in ("both_wII", "M1_Q1_wII_Q2", "unw_Q1_wII", "both_QU_vec", "M1_QU_vec"):
        sub = [r for r in a3_rows if r["wtag"] == wtag]
        sm = {
            "s2_mx": max(r["S2_max_qm2"] for r in sub),
            "s2_0": max(r["S2_0_qm2"] for r in sub),
            "s2_nz": max(r["S2_nz_qm2"] for r in sub),
            "s2_mn": max(r["mean_S2_qm2"] for r in sub),
            "cs_le": max(r["cs_a2_le_qm2"] for r in sub),
            "dgP_le": max(r["cs_a2_le_dgP_qm2"] for r in sub),
            "dgAll": max(r["cs_a2_le_dgAll_qm2"] for r in sub),
            "off_le": max(r["cs_a2_le_off_qm2"] for r in sub),
            "tri_hyb": max(r["tri_hyb_qm2"] for r in sub),
            "hyb_dgP": max(r["tri_hyb_dgP_qm2"] for r in sub),
            "mn_hyb": max(r["mean_tri_hyb_qm2"] for r in sub),
            "p1_a2": max(r["cs_1p_a2_le_qm2"] for r in sub),
        }
        sl_s2, sl_csle, sl_dg, sl_hyb, sl_hybd, sl_1p = [], [], [], [], [], []
        for _, _, _, label, _ in configs:
            for htag in ("H_nw", "H_w"):
                csub = [r for r in sub if r["label"] == label and r["tgt"] == htag and r["m"] >= 2]
                if len(csub) >= 2:
                    lqs = [math.log(float(r["q"])) for r in csub]
                    sl_s2.append(ols_slope(lqs, [math.log(max(1e-12, r["S2_max_qm2"])) for r in csub]))
                    sl_csle.append(ols_slope(lqs, [math.log(max(1e-12, r["cs_a2_le_qm2"])) for r in csub]))
                    sl_dg.append(ols_slope(lqs, [math.log(max(1e-12, r["cs_a2_le_dgP_qm2"])) for r in csub]))
                    sl_hyb.append(ols_slope(lqs, [math.log(max(1e-12, r["tri_hyb_qm2"])) for r in csub]))
                    sl_hybd.append(ols_slope(lqs, [math.log(max(1e-12, r["tri_hyb_dgP_qm2"])) for r in csub]))
                    sl_1p.append(ols_slope(lqs, [math.log(max(1e-12, r["cs_1p_a2_le_qm2"])) for r in csub]))
        sm["sl_s2"] = sum(sl_s2) / len(sl_s2)
        sm["sl_csle"] = sum(sl_csle) / len(sl_csle)
        sm["sl_dg"] = sum(sl_dg) / len(sl_dg)
        sm["sl_hyb"] = sum(sl_hyb) / len(sl_hyb)
        sm["sl_hybd"] = sum(sl_hybd) / len(sl_hybd)
        sm["sl_1p"] = sum(sl_1p) / len(sl_1p)
        a3_summary[wtag] = sm
        print(
            f"    {wtag:<13s} | {sm['s2_mx']:9.3f} {sm['s2_0']:8.3f} {sm['s2_nz']:8.3f} {sm['s2_mn']:9.3f} | "
            f"{sm['cs_le']:8.3f} {sm['dgP_le']:7.3f} {sm['dgAll']:7.3f} {sm['off_le']:8.3f} | "
            f"{sm['tri_hyb']:8.3f} {sm['hyb_dgP']:7.3f} {sm['mn_hyb']:8.3f} | {sm['p1_a2']:8.3f}"
        )

    print("\n  [A3-OLS] Log-q Slopes of Pooled-(P,r) |S|^2 / q^{m_2} & a_2-CS / q^{m_2} across m >= 2 (`F_3..F_9`):")
    for wtag in ("both_wII", "M1_Q1_wII_Q2", "unw_Q1_wII", "both_QU_vec", "M1_QU_vec"):
        sm = a3_summary[wtag]
        print(
            f"    {wtag:<13s} | OLS |S|^2={sm['sl_s2']:+.3f} | "
            f"CS_a2le={sm['sl_csle']:+.3f} (dgP={sm['sl_dg']:+.3f}) | "
            f"tri_hyb={sm['sl_hyb']:+.3f} (hyb_dgP={sm['sl_hybd']:+.3f}) | 1p_a2_P={sm['sl_1p']:+.3f}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a1_rows": a1_rows, "a1_summary": a1_summary,
        "a3_rows": a3_rows, "a3_summary": a3_summary,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) 66-Cell Margin Ledger
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART B: q = 3..500 (106 Odd Fields) 66-Cell Margin Ledger for (P,r)-Pooled col(P', xi) == D_{col}[P'] & alpha = m")
    print("=" * 146)

    res_66 = part0["res_66"]
    m_vals = part0["m_vals"]
    m2_vals = part0["m2_vals"]
    hm2_vals = part0["hm2_vals"]
    gamma_pool_mid = part0["gamma_pool_mid"]
    p_uncanc_rms = part0["p_uncanc_rms"]

    a1s = partA["a1_summary"]
    a3s = partA["a3_summary"]

    table = [
        ("Pure-Betti All-Case [exp109/115]",    "359.59",  "p0=367", "RIGOROUS",    f"{len(part0['cov_betti'])}/106",
         "262144/729; current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell",           "45.56",   "p0=53",  "RIGOROUS",    f"{len(part0['cov_gl2'])}/106 Nat",
         "729/16; 2,050/2,116 cells"),
        ("col^{(iii)} <= O(q^{m_2}) -> alpha=m", f"{2**float(part0['q0_full']):.2f}", "p0=11", "CONDITIONAL",
         f"{len(part0['cov_full_nat'])}/106 Nat", "Sum over P' gives F_hat^{(iii)}<=O(q^n) -> alpha=m!"),
        ("col(P',0)==D_{col} <= O(q^{m_2}) [BLM]", f"{2**float(part0['exp_k8_or']):.3f}/{2**float(part0['exp_k8_un']):.3f}",
         "p0=3", "CONDITIONAL", "106/106 (<3)", "Simultaneously closes BLM Wall #2 (k=8)!"),
        ("1-Pair |f_hat| <= O(q^{m/2}) -> a=m/2", f"{2**float(part0['q0_half']):.2f}", "p0=59", "CONDITIONAL",
         f"{len(part0['cov_half_nat'])}/106 Nat", "2^{74/13}; ~7x below 359.59"),
        ("col^{(iii)}/q^{d1+m} [both_wII]",     f"{a1s['both_wII']['iii_qd1m']:.3f} (0:{a1s['both_wII']['iii0_qd1m']:.3f})",
         "F3..F9", "EMPIRICAL", f"OLS {a1s['both_wII']['sl_iiid']:+.3f} (nz:{a1s['both_wII']['iiinz_qd1m']:.3f})",
         f"Fh_iii/t0 <= {a1s['both_wII']['fhiii_t0']:.3f} (OLS {a1s['both_wII']['sl_fhi']:+.3f})"),
        ("col^{(iii)}/q^{d1+m} [M1_Q1_wII_Q2]", f"{a1s['M1_Q1_wII_Q2']['iii_qd1m']:.3f} (0:{a1s['M1_Q1_wII_Q2']['iii0_qd1m']:.3f})",
         "F3..F9", "EMPIRICAL", f"OLS {a1s['M1_Q1_wII_Q2']['sl_iiid']:+.3f} (nz:{a1s['M1_Q1_wII_Q2']['iiinz_qd1m']:.3f})",
         f"col_raw/qnm <= {a1s['M1_Q1_wII_Q2']['col_qnm']:.3f} (OLS {a1s['M1_Q1_wII_Q2']['sl_cqnm']:+.3f})"),
        ("1-Sided |w_II(Q2)| vs |w_II(Q1)|",    f"{a1s['1sided_abs_Q2']['iii_qd1m']:.2f} vs {a1s['1sided_abs_Q1']['iii_qd1m']:.2f}",
         "F3..F9", "EMPIRICAL", f"OLS: {a1s['1sided_abs_Q2']['sl_iiid']:+.3f} vs {a1s['1sided_abs_Q1']['sl_iiid']:+.3f}",
         f"Q2-abs keeps Q1 sign (m1>=m2); Q1-abs Off/qd1m={a1s['1sided_abs_Q1']['off_qd1m']:.2f}"),
        ("(P,r)-Pooled a2-CS [both_wII]",       f"dgP={a3s['both_wII']['dgP_le']:.2f}->hyb={a3s['both_wII']['tri_hyb']:.2f}",
         "F3..F9", "RIGOROUS/EMP", f"OLS dgP={a3s['both_wII']['sl_dg']:+.3f}, hyb={a3s['both_wII']['sl_hyb']:+.3f}",
         f"|S|^2/qm2 <= {a3s['both_wII']['s2_mx']:.2f} (OLS {a3s['both_wII']['sl_s2']:+.3f}); Diag wall 3m2/4"),
        ("(P,r)-Pooled a2-CS [M1_Q1_wII_Q2]",   f"act={a3s['M1_Q1_wII_Q2']['s2_mx']:.2f}->hyb={a3s['M1_Q1_wII_Q2']['tri_hyb']:.2f}",
         "WALL", "EMPIRICAL", f"OLS |S|^2={a3s['M1_Q1_wII_Q2']['sl_s2']:+.3f}, hyb={a3s['M1_Q1_wII_Q2']['sl_hyb']:+.3f}",
         "M1_Q1 >= 0 & Lam >= 0 at xi=0 => no cancellation in Phi(a2)"),
        ("(P,r)-Pooled QU-vec [both_QU_vec]",   f"act={a3s['both_QU_vec']['s2_mx']:.2f}->hyb={a3s['both_QU_vec']['tri_hyb']:.2f}",
         "F3..F9", "EMPIRICAL", f"OLS |S|^2={a3s['both_QU_vec']['sl_s2']:+.3f}, hyb={a3s['both_QU_vec']['sl_hyb']:+.3f}",
         "Q_U row cancellation drops |S|^2, a2-CS still loses Off_b2"),
        ("Both-Unsigned |w_II| [both_abs]",     f"{a1s['both_abs']['iii_qd1m']:.2f} (Fh/t0:{a1s['both_abs']['fh_t0']:.1f})",
         "WALL", "WALL", f"OLS iii={a1s['both_abs']['sl_iiid']:+.3f}, Off={a1s['both_abs']['sl_off']:+.3f}",
         "Destroys all sign cancellation (grows as ~q^m)"),
    ]

    print(f"\n    {'Layer / Bridge':<39s} | {'q0 / Val':>18s} | {'p0 / Tag':>8s} | {'Rigour':<12s} | {'[3,500] / Obs':<31s} | {'Notes / Structural Finding'}")
    print("    " + "-" * 146)
    for nm, q0s, p0s, rig, cov, nt in table:
        print(f"    {nm:<39s} | {q0s:>18s} | {p0s:>8s} | {rig:<12s} | {cov:<31s} | {nt}")

    rep_cells = [
        (Fraction(32, 100), Fraction(32, 100)),
        (Fraction(32, 100), Fraction(42, 100)),
        (Fraction(42, 100), Fraction(32, 100)),
        (Fraction(35, 100), Fraction(35, 100)),
        (Fraction(37, 100), Fraction(37, 100)),
    ]
    print("\n  [B-66Cell] Representative Cells: (P,r)-Pooled m_2 = x_1 + m vs m_2/2 vs x_1 & Diag Wall 3m_2/4:")
    print(
        f"    {'(x1, x2)':<14s} | {'m':>5s} {'m2':>5s} {'m2/2':>5s} {'x1':>5s} | "
        f"{'m2/2>x1':>7s} {'m2/2>=m':>7s} {'2x1<1':>5s} | {'3m2/4':>6s} {'x1+m/2':>6s} {'marg':>7s} | "
        f"{'q0(m)':>7s} {'q0(m/2)':>7s}"
    )
    print("    " + "-" * 114)
    for c in rep_cells:
        x1, x2 = c
        m, m2, hm2 = m_vals[c], m2_vals[c], hm2_vals[c]
        g_p = gamma_pool_mid[c]
        p_u = p_uncanc_rms[c]
        q0_f = 2 ** float(part0["ev_full"][c]["q0_s2"])
        q0_h = 2 ** float(part0["ev_half"][c]["q0_s2"])
        print(
            f"    ({float(x1):.2f}, {float(x2):.2f})   | {float(m):5.2f} {float(m2):5.2f} {float(hm2):5.3f} {float(x1):5.2f} | "
            f"{str(hm2 > x1):>7s} {str(hm2 >= m):>7s} {str(2*x1 < 1):>5s} | "
            f"{float(g_p):6.4f} {float(p_u):6.4f} {float(p_u - g_p):+7.4f} | {q0_f:7.2f} {q0_h:7.2f}"
        )
    _ = len(res_66)
    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"table_len": len(table), "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 (60) Out-of-Sample Red-Team Held-Out Falsification
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldColBridgeEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen F_3..F_5 n<=6 -> OOS F_7..F_9 n>=7)")
    print("=" * 146)

    # 1) Freeze ALL thresholds strictly on F_3..F_5 (n <= 6)
    train_specs = [
        (3, 6, 2, 3, "H_nw"), (3, 6, 2, 3, "H_w"),
        (3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"),
        (3, 6, 1, 2, "H_nw"), (3, 6, 1, 2, "H_w"),
        (5, 6, 2, 3, "H_nw"), (5, 6, 2, 3, "H_w"),
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w"),
        (5, 6, 1, 2, "H_nw"), (5, 6, 1, 2, "H_w"),
    ]

    # [C1] Dropping r_1 = r_2 diagonal (Diag_r^{col}) in col(P', xi):
    # Check relative error |col(P', xi) - Off_r^{col}(P', xi)| / col(P', xi) == Diag_r^{col}(P') / col(P', xi)
    def eval_c1_drop_r_diag(q: int, n: int, d1: int, d2: int, htag: str, use_m1: bool, drop_diag: bool) -> float:
        y1, y2 = n - d1, n - d2
        vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        w1p = eng.get_d0_mask(q, y1)["m1_arr"] if use_m1 else vg1["w_II"]
        br = run_col_dcol_bridge(eng, q, n, d1, d2, htag, w1p, vg2["w_II"], D0=1, compute_iii=False)
        if not drop_diag:
            return br["parseval_raw_err"]
        # Claiming col(P', xi) == Off_r^{col}(P', xi) drops Diag_r^{col}(P') >= 0!
        return br["diag_max_qd1m"] / max(1e-12, br["col_max_qd1m"])

    tr_c1 = max(eval_c1_drop_r_diag(q, n, d1, d2, hm, um, False) for q, n, d1, d2, hm in train_specs for um in (False, True))
    thr_c1 = max(1e-6, 100.0 * tr_c1)

    # [C2] Breaking col(P', 0) == D_{col}[P'] (e.g. omitting coprime excision or breaking V_m-DFT conjugation / Q_U on H_w)
    def eval_c2_break_col_dcol(q: int, n: int, d1: int, d2: int, htag: str, mode_c2: str) -> float:
        y1, y2 = n - d1, n - d2
        vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        br = run_col_dcol_bridge(eng, q, n, d1, d2, htag, vg1["w_II"], vg2["w_II"], D0=1, compute_iii=True)
        if mode_c2 == "clean":
            return br["dcol_match_err"] / max(1e-12, max(br["_dcol_l"]))
        if mode_c2 == "use_xi_nonzero_as_dcol":
            # Pretend col(P', xi != 0) equals D_col[P']
            nc = br["nc"]
            col_nz = br["_raw_l"][nc:2 * nc] if br["cm"] > 1 else br["_raw_l"][:nc]
            return max(abs(a - b) for a, b in zip(col_nz, br["_dcol_l"])) / max(1e-12, max(br["_dcol_l"]))
        # "drop_coprime_dcol": compare D_col without coprime excision (or drop Q_U on H_w -> col_raw vs col_iii)
        return abs(br["col_0_max_qd1m"] - br["col_iii_0_max_qd1m"]) / max(1e-12, br["col_iii_0_max_qd1m"])

    tr_c2 = max(eval_c2_break_col_dcol(q, n, d1, d2, hm, "clean") for q, n, d1, d2, hm in train_specs)
    thr_c2 = max(1e-6, 100.0 * tr_c2)

    # [C3] Unsigned |w_{II}| over (Q_1, Q_2) (both_abs) blowing up unprojected F_hat(0)/t_0 / q^{m/2}
    def eval_c3_abs_both_ratio(q: int, n: int, d1: int, d2: int, htag: str, unsigned_both: bool) -> float:
        y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
        vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        w1p = vg1["w_II_abs"] if unsigned_both else vg1["w_II"]
        w2p = vg2["w_II_abs"] if unsigned_both else vg2["w_II"]
        br = run_col_dcol_bridge(eng, q, n, d1, d2, htag, w1p, w2p, D0=1, compute_iii=False)
        return br["Fhat_0_t0"] / (float(q) ** (0.5 * m_deg))

    tr_c3_max = max(eval_c3_abs_both_ratio(q, n, d1, d2, hm, False) for q, n, d1, d2, hm in train_specs)
    thr_c3 = 1.25 * tr_c3_max

    # [C4] Dropping b_2^{(1)} != b_2^{(2)} off-diagonal in (P, r)-pooled a_2-CS
    def eval_c4_pooled_drop_off(q: int, n: int, d1: int, d2: int, htag: str, use_m1: bool, drop_off: bool) -> float:
        y1 = n - d1
        vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
        w1p = eng.get_d0_mask(q, y1)["m1_arr"] if use_m1 else vg1["w_II"]
        pl = run_pooled_Pr_a2cs(eng, q, n, d1, d2, htag, w1p, None, D0=1)
        if not drop_off:
            return max(0.0, pl["Sle2_qm2"] - pl["tri_a2_le_qm2"]) / max(1e-12, pl["tri_a2_le_qm2"])
        # Claiming CS_a2_le <= Diag_{b2, P} (dropping Off_{b2} and cross-P Diag_{b2, !=P})
        return max(0.0, pl["cs_a2_le_qm2"] - pl["cs_a2_le_dgP_qm2"]) / max(1e-12, pl["cs_a2_le_dgP_qm2"])

    tr_c4 = max(eval_c4_pooled_drop_off(q, n, d1, d2, hm, um, False) for q, n, d1, d2, hm in train_specs for um in (False, True))
    thr_c4 = max(1e-6, 100.0 * tr_c4)

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: "
        f"thr_C1_diag={thr_c1:.2e}, thr_C2_dcol={thr_c2:.2e}, thr_C3_Fh0/(t0*qm2)={thr_c3:.3f} (tr_max={tr_c3_max:.3f}), thr_C4_poolOff={thr_c4:.2e}"
    )

    # 2) Held-out OOS probes strictly on F_7..F_9, n >= 7 (60 probes: 16 valid + 44 adversarial)
    probes: List[Tuple[str, str, bool, float, float]] = []

    valid_oos = [
        (7, 7, 2, 2, "H_nw", False), (7, 7, 2, 2, "H_w", True),
        (7, 7, 2, 3, "H_nw", False), (7, 7, 2, 3, "H_w", True),
        (7, 8, 2, 3, "H_nw", False), (7, 8, 2, 3, "H_w", True),
        (7, 8, 3, 3, "H_nw", False), (7, 8, 3, 3, "H_sq", True),
        (7, 8, 3, 4, "H_nw", False), (7, 8, 3, 4, "H_w", True),
        (9, 7, 2, 2, "H_nw", False), (9, 7, 2, 2, "H_w", True),
        (9, 7, 2, 3, "H_nw", False), (9, 8, 3, 3, "H_nw", True),
        (9, 8, 3, 3, "H_sq", False), (9, 8, 3, 4, "H_nw", True),
    ]
    for q, n, d1, d2, hm, um in valid_oos:
        v1 = eval_c1_drop_r_diag(q, n, d1, d2, hm, um, False)
        v2 = eval_c2_break_col_dcol(q, n, d1, d2, hm, "clean")
        v3 = eval_c3_abs_both_ratio(q, n, d1, d2, hm, False)
        v4 = eval_c4_pooled_drop_off(q, n, d1, d2, hm, um, False)
        tripped = (v1 > thr_c1) or (v2 > thr_c2) or (v3 > thr_c3) or (v4 > thr_c4)
        probes.append(("VALID", f"q{q}_n{n}_{d1}{d2}_{hm}_{'M1' if um else 'both'}", not tripped, v3, thr_c3))

    c1_oos = [
        (7, 7, 2, 2, "H_nw", False), (7, 7, 2, 2, "H_w", True),
        (7, 7, 2, 3, "H_nw", False), (7, 8, 2, 3, "H_w", True),
        (7, 8, 3, 3, "H_nw", False), (7, 8, 3, 3, "H_sq", True),
        (7, 8, 3, 4, "H_nw", False),
        (9, 7, 2, 2, "H_nw", True),  (9, 7, 2, 3, "H_w", False),
        (9, 8, 3, 3, "H_nw", True),  (9, 8, 3, 4, "H_w", False),
    ]
    for q, n, d1, d2, hm, um in c1_oos:
        val = eval_c1_drop_r_diag(q, n, d1, d2, hm, um, True)
        probes.append(("C1_dropRdiag", f"q{q}_n{n}_{d1}{d2}_{hm}_{'M1' if um else 'both'}", val > thr_c1, val, thr_c1))

    c2_oos = [
        (7, 7, 2, 2, "H_nw", "use_xi_nonzero_as_dcol"), (7, 7, 2, 2, "H_w", "drop_qu_hw"),
        (7, 7, 2, 3, "H_nw", "use_xi_nonzero_as_dcol"), (7, 7, 2, 3, "H_w", "drop_qu_hw"),
        (7, 8, 2, 3, "H_nw", "use_xi_nonzero_as_dcol"), (7, 8, 3, 3, "H_w", "drop_qu_hw"),
        (7, 8, 3, 3, "H_sq", "drop_qu_hw"),             (7, 8, 3, 4, "H_w", "drop_qu_hw"),
        (9, 7, 2, 2, "H_w", "drop_qu_hw"),              (9, 7, 2, 3, "H_nw", "use_xi_nonzero_as_dcol"),
        (9, 8, 3, 3, "H_w", "drop_qu_hw"),
    ]
    for q, n, d1, d2, hm, cmode in c2_oos:
        val = eval_c2_break_col_dcol(q, n, d1, d2, hm, cmode)
        probes.append(("C2_brkDcol", f"q{q}_n{n}_{d1}{d2}_{hm}_{cmode[:6]}", val > thr_c2, val, thr_c2))

    c3_oos = [
        (7, 7, 2, 2, "H_nw"), (7, 7, 2, 2, "H_w"),
        (7, 7, 2, 3, "H_nw"), (7, 8, 2, 3, "H_nw"),
        (7, 8, 3, 3, "H_nw"), (7, 8, 3, 3, "H_sq"),
        (7, 8, 3, 4, "H_nw"),
        (9, 7, 2, 2, "H_nw"), (9, 7, 2, 3, "H_w"),
        (9, 8, 3, 3, "H_nw"), (9, 8, 3, 4, "H_nw"),
    ]
    for q, n, d1, d2, hm in c3_oos:
        val = eval_c3_abs_both_ratio(q, n, d1, d2, hm, True)
        probes.append(("C3_bothAbs", f"q{q}_n{n}_{d1}{d2}_{hm}", val > thr_c3, val, thr_c3))

    c4_oos = [
        (7, 7, 2, 2, "H_nw", False), (7, 7, 2, 2, "H_w", True),
        (7, 7, 2, 3, "H_nw", False), (7, 8, 2, 3, "H_w", True),
        (7, 8, 3, 3, "H_nw", False), (7, 8, 3, 3, "H_sq", True),
        (7, 8, 3, 4, "H_nw", True),
        (9, 7, 2, 2, "H_nw", False), (9, 7, 2, 3, "H_w", True),
        (9, 8, 3, 3, "H_nw", False), (9, 8, 3, 4, "H_w", True),
    ]
    for q, n, d1, d2, hm, um in c4_oos:
        val = eval_c4_pooled_drop_off(q, n, d1, d2, hm, um, True)
        probes.append(("C4_poolOff", f"q{q}_n{n}_{d1}{d2}_{hm}_{'M1' if um else 'both'}", val > thr_c4, val, thr_c4))

    total = len(probes)
    caught = sum(1 for _, _, ok, _, _ in probes if ok)
    gen_leaks = total - caught
    det_pct = 100.0 * caught / total

    for cat in ("VALID", "C1_dropRdiag", "C2_brkDcol", "C3_bothAbs", "C4_poolOff"):
        sub = [p for p in probes if p[0] == cat]
        n_ok = sum(1 for p in sub if p[2])
        mn_v = min(p[3] for p in sub)
        mx_v = max(p[3] for p in sub)
        thr_v = sub[0][4]
        print(f"    [{cat:<12s}] {n_ok:2d}/{len(sub):2d} PASS | val range=[{mn_v:.4e}, {mx_v:.4e}] | frozen_thr={thr_v:.4e}")

    dt = time.perf_counter() - t_start
    print(f"\n  OOS Summary: {caught}/{total} PASS ({det_pct:.1f}%), leaks={gen_leaks} | {dt:.2f}s")
    assert total >= 54 and gen_leaks == 0
    return {"total": total, "caught": caught, "leaks": gen_leaks, "det_pct": det_pct, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 146)
    print("exp214_allcase_2poly_Pr_pooled_col_Dcol_bridge_and_a2_dispersion.py | Author: nap")
    print("=" * 146)
    eng = MultiFieldColBridgeEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t0
    print("\n" + "=" * 146)
    print(
        f"FINAL SUMMARY | Part0: {p0['n_frac']} exact Fraction + {p0['n_ff']:,} FF checks (mismatches={p0['mismatches']}) | "
        f"PartB: {pB['table_len']} rows | PartC OOS: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}) | "
        f"Total time={tot_t:.2f}s"
    )
    print("=" * 146)


if __name__ == "__main__":
    main()
