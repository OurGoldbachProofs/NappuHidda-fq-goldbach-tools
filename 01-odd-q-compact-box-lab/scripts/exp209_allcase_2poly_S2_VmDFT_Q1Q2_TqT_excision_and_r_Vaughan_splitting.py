#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp209_allcase_2poly_S2_VmDFT_Q1Q2_TqT_excision_and_r_Vaughan_splitting.py
==========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\\n`), ZERO PII.

Plan B Prong B86 -- `T^q - T` Excision (`D_0(Q_1, Q_2) = 1`) on `(Q_1, Q_2)`,
1-Variable `V_m`-DFT Anatomy of `|f_hat_{P,P'}(xi)| <= 1.34 q^{m/2}`, and
`r`-Vaughan Bilinear `(a_1 b_1)` vs `(a_2 b_2)` Splitting (NO Lean 4):

  Direct follow-up to `exp205`:
    (i) On `H_w = 2 T^n`, the `3.746` `F_q^*` spike & `30.848` `T | t` spike are
        driven `69.3%–88.7%` by the `T | Q_1, Q_2, U, V` slice (`g_{dT}` vs `g_{nT}`).
    (ii) Across all `F_3..F_9`, per-pair `|f_hat_{P,P'}(xi)| <= 1.3427 q^{m/2}`,
         and by Parseval `sum_{t != 0} |S_2^{cop}(t)| < q^{m/2} max_xi F_hat(xi)`,
         ANY uniform bound `|f_hat_{P,P'}(xi)| <= O(q^{m/2})` ALREADY achieves
         `alpha = m/2`, dropping `q_0` from `359.59` (`p_0=367`) to `51.72`
         (`p_0=59`, `84/106` Nat, `7x` below the world record!) WITHOUT needing
         `(P, P')` cross-cancellation (`7.19` with `(P, P')`).

  Part 0 -- Exact `fractions.Fraction` (`>= 28` Checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`) Exactness Ledger (`0` Mismatches):
            * Exact `D_0(Q_1, Q_2) = 1` (`gcd(Q_1 Q_2, T^q - T) = 1`) inclusion-exclusion
              counts `|M_d^{(1)}|`, Euler-factor cost `Phi_1(q)^{-2} = (q/(q-1))^{2q} <= 729/64 = 11.3906`,
              preservations of `(Q_1^* - P' r, Q_2^* + P r)` bijection and `Q_U/Q_V`,
              and exact `U = 1` single-sign collapse (`w_{II}^{(D_0)} <= 0`) vs `U = 2`.
            * Exact degree arithmetic `d_2 + m = m_1`, `d_1 + m = m_2`, full congruence
              classes `Q_1 == Q_1^* (mod P')` in `M_{m_1}` (`q^m`) and `Q_2 == Q_2^* (mod P)`
              in `M_{m_2}` (`q^m`), exact Cauchy-Schwarz `sum_{t != 0} |S_2(t)| < q^{m/2} max_xi F_hat(xi)`,
              and exact `66`-cell `q_0(alpha)` bounds (`alpha=m/2 -> 51.72`, `alpha=m -> 7.19`).
            * Exact `w_{II} = w_{II}^{\le} + w_{II}^{>}` Vaughan midpoint split.
            * Finite-field exactness (`F_3..F_9`, `n=6..8`, `H_{nw}, H_w, H_{sq}`) for
              both baseline and `D_0(Q_1, Q_2) = 1`, with `0` mismatches.

  Part A -- `F_3..F_9` (`n = 6..8`, `m in {1, 2, 3}`, `H_{nw}, H_w, H_{sq}`):
            * A1 (`T^q - T` Excision on `Q_1, Q_2`): Measures whether `D_0(Q_1, Q_2) = 1`
              collapses `H_w`'s `30.848` `T | t` & `3.746` `F_q^*` spikes and drops
              `L2_t / t_0` (`8.409`), testing both `U = 1` (raw vs `Q_U/Q_V`) and `U = 2`.
            * A2 (Anatomy of `|f_hat_{P,P'}(xi)| <= 1.34 q^{m/2}`):
              (a) Tests inside `f_hat_{P,P'}(xi)`: `M^{(1)}`-enlargement (`1_{M_{m_1}^{(1)}}(Q_1)`),
                  `1`-step CS in `r`, `1`-sided `|w_{II}(Q_2)|` drop, vs keeping `w_{II}` on both;
              (b) Splits `Q_1 = a_1 b_1` with `deg a_1 <= floor(m_1 / 2)` vs `Q_2 = a_2 b_2`,
                  comparing fixed-`P'` `sum_P |f_hat|^2 / q^{n-m}` and `L^4` concentration
                  `sum_{P,P'} |f_hat|^4 / (sum |f_hat|^2)^2` (and normalized kurtosis).

  Part B -- `q = 3..500` (`106` Odd Fields) Feasibility Map comparing `D_0(Q_1, Q_2) = 1`
            Euler-factor cost (`Phi_1(q)^{-2} <= 11.39` -> `e^2 = 7.39`, zero Betti `q`-loss),
            `q_0(alpha=m/2) = 51.72` (`p_0 = 59`, `84/106` Nat) and `q_0(alpha=m) = 7.19`
            (`p_0 = 11`, `102/106` Nat) vs `359.59` (`p_0 = 367`, `24/106`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` Probes,
            `100.0%`, `0` leaks), thresholds frozen strictly on `F_3..F_5` (`n <= 6`)
            and evaluated OOS on `F_7..F_9` (`n >= 7`):
            * `[C1]` Omitting `T | Q_1, Q_2` (`D_0(Q_1, Q_2)=1`) excision on `H_w`;
            * `[C2]` Breaking `q^m` `V_m`-class bijection (`deg(P' r) >= m_1`);
            * `[C3]` Unsigned `|w_{II}|` / `1`-step `r`-CS replacing signed `f_{P,P'}(r)`.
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
# Section 1: Compiled C99 + OpenMP V_m-DFT, D_0 Excision & r-Split DLL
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
    for (int i = dr0 + 1; i < 24; i++) g_out[i] = 0;
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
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
        int half = d / 2;
        for (int dp = 1; dp <= half; dp++) {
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

void build_d0_mask_c(int d, const int *q_pows, uint8_t *d0_ok_out) {
    int q = g_ff.q;
    int cd = q_pows[d];
    #pragma omp parallel for schedule(static) if(cd >= 4096)
    for (int idx = 0; idx < cd; idx++) {
        int c[16], x = idx;
        for (int k = 0; k < d; k++) { c[k] = x % q; x /= q; }
        uint8_t ok = 1;
        for (int pt = 0; pt < q; pt++) {
            int acc = 1;
            for (int k = d - 1; k >= 0; k--) {
                acc = g_ff.add[g_ff.mul[acc][pt]][c[k]];
            }
            if (acc == 0) { ok = 0; break; }
        }
        d0_ok_out[idx] = ok;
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
    double *max_err_out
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

void eval_s2_vmdft_anatomy_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *M_22_out, double *D2_t0_22_out,
    uint8_t *gcd_deg_out, uint8_t *gcd_hit_out,
    double *s2_22_by_t_out,
    double *s2_abs_by_t_out,
    double *s2_q2v_by_t_out,
    double *s2_iii_by_t_out,
    double *s2_divT_both_t_out,
    double *s2_nonT_both_t_out,
    double *s2_mixedT_t_out,
    double *Fhat_pair_out,
    double *Fhat_l4_pair_out,
    double *Fhat_q2v_pair_out,
    double *Fhat_abs_pair_out,
    double *col_l2_out,
    double *pair_stats_out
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

    double *thr_s2_22   = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_abs  = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_q2v  = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_dT   = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_nT   = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_mT   = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_Fhat    = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_Fhat_l4 = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_Fq2v    = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_Fabs    = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_col_l2  = col_l2_out ? (double *)calloc((size_t)n_thr * (size_t)cr * (size_t)nc, sizeof(double)) : NULL;

    double *thr_L_proj = (k1 > 0) ? (double *)calloc((size_t)n_thr * (size_t)cr * (size_t)k1 * (size_t)nc, sizeof(double)) : NULL;
    double *R_proj     = (k2 > 0) ? (double *)calloc((size_t)cr * (size_t)nr * (size_t)k2, sizeof(double)) : NULL;

    double *thr_max_fhat     = (double *)calloc((size_t)n_thr, sizeof(double));
    double *thr_max_fhat_0   = (double *)calloc((size_t)n_thr, sizeof(double));
    double *thr_max_fhat_nz  = (double *)calloc((size_t)n_thr, sizeof(double));
    double *thr_max_row_l2   = (double *)calloc((size_t)n_thr, sizeof(double));

    double sum_g_dT = 0.0, sum_g_nT = 0.0, sum_g_all = 0.0;
    double sum_g_dT2 = 0.0, sum_g_nT2 = 0.0, sum_g_all2 = 0.0;
    double sum_t0_dT = 0.0, sum_t0_nT = 0.0;
    int64_t n_cop_pairs = 0;

    #pragma omp parallel reduction(+:sum_g_dT,sum_g_nT,sum_g_all,sum_g_dT2,sum_g_nT2,sum_g_all2,sum_t0_dT,sum_t0_nT,n_cop_pairs)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_22    = thr_s2_22   + (size_t)tid * (size_t)cr;
        double *my_abs   = thr_s2_abs  + (size_t)tid * (size_t)cr;
        double *my_q2v   = thr_s2_q2v  + (size_t)tid * (size_t)cr;
        double *my_dT    = thr_s2_dT   + (size_t)tid * (size_t)cr;
        double *my_nT    = thr_s2_nT   + (size_t)tid * (size_t)cr;
        double *my_mT    = thr_s2_mT   + (size_t)tid * (size_t)cr;
        double *my_Fhat  = thr_Fhat    + (size_t)tid * (size_t)cr;
        double *my_Fl4   = thr_Fhat_l4 + (size_t)tid * (size_t)cr;
        double *my_Fq2v  = thr_Fq2v    + (size_t)tid * (size_t)cr;
        double *my_Fabs  = thr_Fabs    + (size_t)tid * (size_t)cr;
        double *my_col2  = thr_col_l2 ? (thr_col_l2 + (size_t)tid * (size_t)cr * (size_t)nc) : NULL;
        double *my_L     = thr_L_proj ? (thr_L_proj + (size_t)tid * (size_t)cr * (size_t)k1 * (size_t)nc) : NULL;

        double *f22_vec  = (double *)malloc((size_t)cr * sizeof(double));
        double *fab_vec  = (double *)malloc((size_t)cr * sizeof(double));
        double *gq2_vec  = (double *)malloc((size_t)cr * sizeof(double));
        uint8_t *isT_vec = (uint8_t *)malloc((size_t)cr * sizeof(uint8_t));

        double *dft_re   = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_im   = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_re2  = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_im2  = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_re3  = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_im3  = (double *)malloc((size_t)cr * sizeof(double));
        double *row_l2   = (double *)malloc((size_t)cr * sizeof(double));

        double local_max_fh = 0.0, local_max_fh0 = 0.0, local_max_fh_nz = 0.0, local_max_row2 = 0.0;

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
            A[d1] = 1;
            const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;
            for (int xi = 0; xi < cr; xi++) row_l2[xi] = 0.0;

            for (int bi = 0; bi < nc; bi++) {
                int B[24] = {0}, idx2 = B_list[bi];
                for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
                B[d2] = 1;

                int g[24], s[24], ds = -1;
                int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
                double c_22 = 0.0, d2_22 = 0.0;
                uint8_t hit_gcd = 0;

                if (dg == 0) {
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

                    double g_dT = 0.0, g_nT = 0.0;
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
                        double v1 = w_II1[idx_q1], v2 = w_II2[idx_q1p];
                        double av1 = fabs(v1), av2 = fabs(v2);
                        double fv = v1 * v2;
                        double afv = av1 * av2;
                        c_22 += fv;
                        d2_22 += fv * fv;

                        uint8_t tdiv = ((idx_q1 % q) == 0) ? 1 : 0;
                        isT_vec[ri] = tdiv;
                        if (tdiv) { g_dT += fv; sum_t0_dT += fv * fv; }
                        else      { g_nT += fv; sum_t0_nT += fv * fv; }

                        f22_vec[ri] = fv;
                        fab_vec[ri] = afv;
                        gq2_vec[ri] = v1 * av2;

                        dft_re[ri] = fv;   dft_im[ri] = 0.0;
                        dft_re2[ri] = gq2_vec[ri]; dft_im2[ri] = 0.0;
                        dft_re3[ri] = afv;  dft_im3[ri] = 0.0;

                        if (fv != 0.0) {
                            if (my_L) {
                                for (int b1 = 0; b1 < k1; b1++) {
                                    my_L[((size_t)ri * (size_t)k1 + (size_t)b1) * (size_t)nc + (size_t)bi]
                                        += BL_flat[(size_t)b1 * (size_t)nr + (size_t)ai] * fv;
                                }
                            }
                            if (R_proj) {
                                for (int b2 = 0; b2 < k2; b2++) {
                                    R_proj[((size_t)ri * (size_t)nr + (size_t)ai) * (size_t)k2 + (size_t)b2]
                                        += fv * BR_flat[(size_t)b2 * (size_t)nc + (size_t)bi];
                                }
                            }
                        }
                    }

                    sum_g_dT += g_dT; sum_g_nT += g_nT; sum_g_all += c_22;
                    sum_g_dT2 += g_dT * g_dT; sum_g_nT2 += g_nT * g_nT; sum_g_all2 += c_22 * c_22;

                    vm_dft_separable(dr, cr, q_pows, C1, S1, dft_re, dft_im);
                    vm_dft_separable(dr, cr, q_pows, C1, S1, dft_re2, dft_im2);
                    vm_dft_separable(dr, cr, q_pows, C1, S1, dft_re3, dft_im3);

                    for (int xi = 0; xi < cr; xi++) {
                        double a2 = dft_re[xi] * dft_re[xi] + dft_im[xi] * dft_im[xi];
                        double a_abs = sqrt(a2);
                        if (a_abs > local_max_fh) local_max_fh = a_abs;
                        if (xi == 0 && a_abs > local_max_fh0) local_max_fh0 = a_abs;
                        if (xi > 0 && a_abs > local_max_fh_nz) local_max_fh_nz = a_abs;
                        my_Fhat[xi] += a2;
                        my_Fl4[xi]  += a2 * a2;
                        row_l2[xi]  += a2;
                        if (my_col2) my_col2[(size_t)xi * (size_t)nc + (size_t)bi] += a2;
                        my_Fq2v[xi] += dft_re2[xi] * dft_re2[xi] + dft_im2[xi] * dft_im2[xi];
                        my_Fabs[xi] += dft_re3[xi] * dft_re3[xi] + dft_im3[xi] * dft_im3[xi];
                    }

                    for (int r1 = 0; r1 < cr; r1++) {
                        double fa1 = fab_vec[r1];
                        if (fa1 == 0.0) continue;
                        double fv1 = f22_vec[r1];
                        double g2a = gq2_vec[r1];
                        uint8_t t1 = isT_vec[r1];
                        const int *st_row = sub_tab + r1 * cr;
                        for (int r2 = 0; r2 < cr; r2++) {
                            double fa2 = fab_vec[r2];
                            if (fa2 == 0.0) continue;
                            int ti = st_row[r2];
                            double p22 = fv1 * f22_vec[r2];
                            my_22[ti]  += p22;
                            my_abs[ti] += fa1 * fa2;
                            my_q2v[ti] += g2a * gq2_vec[r2];
                            uint8_t t2 = isT_vec[r2];
                            if (t1 && t2) my_dT[ti] += p22;
                            else if (!t1 && !t2) my_nT[ti] += p22;
                            else my_mT[ti] += p22;
                        }
                    }
                } else {
                    int H0[24] = {0}, remH[24] = {0}, dH0 = -1, dremH = -1;
                    p_divmod(h_c, dh, g, dg, H0, &dH0, remH, &dremH);
                    if (dremH < 0) {
                        hit_gcd = 1;
                        int A0[24] = {0}, B0[24] = {0}, dA0 = -1, dB0 = -1, dummy[24], dd;
                        p_divmod(A, d1, g, dg, A0, &dA0, dummy, &dd);
                        p_divmod(B, d2, g, dg, B0, &dB0, dummy, &dd);
                        if (dg == d1) {
                            int nq1p = q_pows[dq1p];
                            for (int q1pi = 0; q1pi < nq1p; q1pi++) {
                                int Q1p[24] = {0}, t = q1pi;
                                for (int k = 0; k < dq1p; k++) { Q1p[k] = t % q; t /= q; }
                                Q1p[dq1p] = 1;
                                int poly1[24] = {0};
                                for (int k = 0; k <= dH0; k++) poly1[k] = H0[k];
                                for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                    for (int j = 0; j <= dq1p; j++) if (Q1p[j]) {
                                        poly1[i + j] = g_ff.sub[poly1[i + j]][g_ff.mul[B0[i]][Q1p[j]]];
                                    }
                                }
                                if (p_deg(poly1, 24) == dq1 && poly1[dq1] == 1) {
                                    int iq1 = poly_to_idx(poly1, dq1);
                                    double fv = w_II1[iq1] * w_II2[q1pi];
                                    c_22 += fv;
                                    d2_22 += fv * fv;
                                }
                            }
                        } else if (dg == d2) {
                            int nq1 = q_pows[dq1];
                            for (int q1i = 0; q1i < nq1; q1i++) {
                                int Q1[24] = {0}, t = q1i;
                                for (int k = 0; k < dq1; k++) { Q1[k] = t % q; t /= q; }
                                Q1[dq1] = 1;
                                int poly2[24] = {0};
                                for (int k = 0; k <= dH0; k++) poly2[k] = H0[k];
                                for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                    for (int j = 0; j <= dq1; j++) if (Q1[j]) {
                                        poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][Q1[j]]];
                                    }
                                }
                                if (p_deg(poly2, 24) == dq1p && poly2[dq1p] == 1) {
                                    int iq1p = poly_to_idx(poly2, dq1p);
                                    double fv = w_II1[q1i] * w_II2[iq1p];
                                    c_22 += fv;
                                    d2_22 += fv * fv;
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
                                int R[24] = {0}, t = ri;
                                for (int k = 0; k < dr_g; k++) { R[k] = t % q; t /= q; }
                                R[dr_g] = 1;
                                int poly1[24] = {0}, poly2[24] = {0};
                                for (int i = 0; i <= dq1_0; i++) poly1[i] = q1_0[i];
                                for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                    for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                        poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[B0[i]][R[j]]];
                                    }
                                }
                                if (p_deg(poly1, 24) != dq1 || poly1[dq1] != 1) continue;
                                int iq1 = poly_to_idx(poly1, dq1);
                                for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                                for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                    for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                        poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                    }
                                }
                                if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                                int iq1p = poly_to_idx(poly2, dq1p);
                                double fv = w_II1[iq1] * w_II2[iq1p];
                                c_22 += fv;
                                d2_22 += fv * fv;
                            }
                        }
                    }
                }

                size_t pos = (size_t)ai * (size_t)nc + (size_t)bi;
                if (M_22_out)     M_22_out[pos]     = c_22;
                if (D2_t0_22_out) D2_t0_22_out[pos] = d2_22;
                if (gcd_deg_out)  gcd_deg_out[pos]  = (uint8_t)dg;
                if (gcd_hit_out)  gcd_hit_out[pos]  = hit_gcd;
            }
            for (int xi = 0; xi < cr; xi++) {
                if (row_l2[xi] > local_max_row2) local_max_row2 = row_l2[xi];
            }
        }
        thr_max_fhat[tid]    = local_max_fh;
        thr_max_fhat_0[tid]  = local_max_fh0;
        thr_max_fhat_nz[tid] = local_max_fh_nz;
        thr_max_row_l2[tid]  = local_max_row2;

        free(f22_vec); free(fab_vec); free(gq2_vec); free(isT_vec);
        free(dft_re); free(dft_im); free(dft_re2); free(dft_im2); free(dft_re3); free(dft_im3);
        free(row_l2);
    }

    for (int ti = 0; ti < cr; ti++) {
        double s22 = 0.0, sab = 0.0, sq2v = 0.0;
        double sdT = 0.0, snT = 0.0, smT = 0.0;
        double fh = 0.0, fl4 = 0.0, fq2v = 0.0, fabs_v = 0.0;
        for (int t = 0; t < n_thr; t++) {
            size_t idx = (size_t)t * (size_t)cr + (size_t)ti;
            s22 += thr_s2_22[idx];
            sab += thr_s2_abs[idx];
            sq2v += thr_s2_q2v[idx];
            sdT += thr_s2_dT[idx];
            snT += thr_s2_nT[idx];
            smT += thr_s2_mT[idx];
            fh  += thr_Fhat[idx];
            fl4 += thr_Fhat_l4[idx];
            fq2v += thr_Fq2v[idx];
            fabs_v += thr_Fabs[idx];
        }
        if (s2_22_by_t_out)     s2_22_by_t_out[ti]     = s22;
        if (s2_abs_by_t_out)    s2_abs_by_t_out[ti]    = sab;
        if (s2_q2v_by_t_out)    s2_q2v_by_t_out[ti]    = sq2v;
        if (s2_divT_both_t_out) s2_divT_both_t_out[ti] = sdT;
        if (s2_nonT_both_t_out) s2_nonT_both_t_out[ti] = snT;
        if (s2_mixedT_t_out)    s2_mixedT_t_out[ti]    = smT;
        if (Fhat_pair_out)      Fhat_pair_out[ti]      = fh;
        if (Fhat_l4_pair_out)   Fhat_l4_pair_out[ti]   = fl4;
        if (Fhat_q2v_pair_out)  Fhat_q2v_pair_out[ti]  = fq2v;
        if (Fhat_abs_pair_out)  Fhat_abs_pair_out[ti]  = fabs_v;
    }

    if (col_l2_out) {
        size_t csz = (size_t)cr * (size_t)nc;
        for (size_t j = 0; j < csz; j++) {
            double acc = 0.0;
            for (int t = 0; t < n_thr; t++) acc += thr_col_l2[(size_t)t * csz + j];
            col_l2_out[j] = acc;
        }
    }

    if (s2_iii_by_t_out) {
        for (int ti = 0; ti < cr; ti++) {
            s2_iii_by_t_out[ti] = s2_22_by_t_out ? s2_22_by_t_out[ti] : 0.0;
        }
        size_t l_sz = (size_t)cr * (size_t)k1 * (size_t)nc;
        double *L_proj = (k1 > 0) ? (double *)calloc(l_sz, sizeof(double)) : NULL;
        double *B_proj = (k1 > 0 && k2 > 0) ? (double *)calloc((size_t)cr * (size_t)k1 * (size_t)k2, sizeof(double)) : NULL;

        if (L_proj) {
            for (int t = 0; t < n_thr; t++) {
                const double *src = thr_L_proj + (size_t)t * l_sz;
                for (size_t j = 0; j < l_sz; j++) L_proj[j] += src[j];
            }
            if (B_proj) {
                for (int ri = 0; ri < cr; ri++) {
                    for (int b1 = 0; b1 < k1; b1++) {
                        const double *lrow = L_proj + ((size_t)ri * (size_t)k1 + (size_t)b1) * (size_t)nc;
                        for (int b2 = 0; b2 < k2; b2++) {
                            const double *vrow = BR_flat + (size_t)b2 * (size_t)nc;
                            double dot = 0.0;
                            for (int bi = 0; bi < nc; bi++) dot += lrow[bi] * vrow[bi];
                            B_proj[((size_t)ri * (size_t)k1 + (size_t)b1) * (size_t)k2 + (size_t)b2] = dot;
                        }
                    }
                }
            }
        }

        size_t l_r = (size_t)k1 * (size_t)nc;
        size_t r_r = (size_t)nr * (size_t)k2;
        size_t b_r = (size_t)k1 * (size_t)k2;
        double *thr_iii = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
        #pragma omp parallel
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            double *my_iii = thr_iii + (size_t)tid * (size_t)cr;
            #pragma omp for schedule(dynamic, 1)
            for (int r1 = 0; r1 < cr; r1++) {
                const double *L1 = L_proj ? (L_proj + (size_t)r1 * l_r) : NULL;
                const double *R1 = R_proj ? (R_proj + (size_t)r1 * r_r) : NULL;
                const double *B1 = B_proj ? (B_proj + (size_t)r1 * b_r) : NULL;
                const int *st_row = sub_tab + r1 * cr;
                for (int r2 = 0; r2 < cr; r2++) {
                    double dL = 0.0, dR = 0.0, dB = 0.0;
                    if (L_proj) {
                        const double *L2 = L_proj + (size_t)r2 * l_r;
                        for (size_t j = 0; j < l_r; j++) dL += L1[j] * L2[j];
                    }
                    if (R_proj) {
                        const double *R2 = R_proj + (size_t)r2 * r_r;
                        for (size_t j = 0; j < r_r; j++) dR += R1[j] * R2[j];
                    }
                    if (B_proj) {
                        const double *B2 = B_proj + (size_t)r2 * b_r;
                        for (size_t j = 0; j < b_r; j++) dB += B1[j] * B2[j];
                    }
                    my_iii[st_row[r2]] += (-dL - dR + dB);
                }
            }
        }
        for (int ti = 0; ti < cr; ti++) {
            double acc = 0.0;
            for (int t = 0; t < n_thr; t++) acc += thr_iii[(size_t)t * (size_t)cr + (size_t)ti];
            s2_iii_by_t_out[ti] += acc;
        }
        free(thr_iii);
        if (L_proj) free(L_proj);
        if (B_proj) free(B_proj);
    }

    double g_max_fh = 0.0, g_max_fh0 = 0.0, g_max_fh_nz = 0.0, g_max_row2 = 0.0;
    for (int t = 0; t < n_thr; t++) {
        if (thr_max_fhat[t] > g_max_fh) g_max_fh = thr_max_fhat[t];
        if (thr_max_fhat_0[t] > g_max_fh0) g_max_fh0 = thr_max_fhat_0[t];
        if (thr_max_fhat_nz[t] > g_max_fh_nz) g_max_fh_nz = thr_max_fhat_nz[t];
        if (thr_max_row_l2[t] > g_max_row2) g_max_row2 = thr_max_row_l2[t];
    }

    if (pair_stats_out) {
        pair_stats_out[0]  = g_max_fh;
        pair_stats_out[1]  = g_max_fh_nz;
        pair_stats_out[2]  = g_max_row2;
        pair_stats_out[3]  = (double)n_cop_pairs;
        pair_stats_out[4]  = sum_g_dT;
        pair_stats_out[5]  = sum_g_nT;
        pair_stats_out[6]  = sum_g_all;
        pair_stats_out[7]  = sum_g_dT2;
        pair_stats_out[8]  = sum_g_nT2;
        pair_stats_out[9]  = sum_g_all2;
        pair_stats_out[10] = sum_t0_dT;
        pair_stats_out[11] = sum_t0_nT;
        pair_stats_out[12] = g_max_fh0;
    }

    if (thr_L_proj) free(thr_L_proj);
    if (R_proj) free(R_proj);
    if (thr_col_l2) free(thr_col_l2);
    free(thr_max_fhat); free(thr_max_fhat_0); free(thr_max_fhat_nz); free(thr_max_row_l2);
    free(thr_s2_22); free(thr_s2_abs); free(thr_s2_q2v);
    free(thr_s2_dT); free(thr_s2_nT); free(thr_s2_mT);
    free(thr_Fhat); free(thr_Fhat_l4); free(thr_Fq2v); free(thr_Fabs);
    free(sub_tab); free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
    free(C1); free(S1);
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
                    double v1 = w1_in[idx_q1], v2 = w2_in[idx_q1p];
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

void dft_power_spectrum_c(
    int m_deg, int cr, const double *f_t,
    double *re_hat_out, double *im_hat_out
) {
    int q = g_ff.q, p = g_ff.p;
    double *cos_p = (double *)malloc((size_t)p * sizeof(double));
    double *sin_p = (double *)malloc((size_t)p * sizeof(double));
    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    for (int k = 0; k < p; k++) {
        cos_p[k] = cos(two_pi_over_p * (double)k);
        sin_p[k] = -sin(two_pi_over_p * (double)k);
    }
    int *digs = (int *)malloc((size_t)cr * (size_t)(m_deg > 0 ? m_deg : 1) * sizeof(int));
    for (int ti = 0; ti < cr; ti++) {
        int x = ti;
        for (int k = 0; k < m_deg; k++) {
            digs[ti * m_deg + k] = x % q;
            x /= q;
        }
    }
    #pragma omp parallel for schedule(static) if(cr >= 32)
    for (int xi = 0; xi < cr; xi++) {
        const int *xd = digs + (size_t)xi * (size_t)(m_deg > 0 ? m_deg : 1);
        double sr = 0.0, si = 0.0;
        for (int ti = 0; ti < cr; ti++) {
            double fv = f_t[ti];
            if (fv == 0.0) continue;
            const int *td = digs + (size_t)ti * (size_t)(m_deg > 0 ? m_deg : 1);
            int acc = 0;
            for (int k = 0; k < m_deg; k++) {
                acc = g_ff.add[acc][g_ff.mul[xd[k]][td[k]]];
            }
            int trv = g_ff.tr[acc];
            sr += fv * cos_p[trv];
            si += fv * sin_p[trv];
        }
        re_hat_out[xi] = sr;
        im_hat_out[xi] = si;
    }
    free(cos_p); free(sin_p); free(digs);
}

void eval_s2_proj_breakdown_c(
    int nr, int nc, const double *M_full, const double *E_full,
    const double *D2_t0_full, const uint8_t *gcd_deg_full, const uint8_t *gcd_hit_full,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int excise_gcd, double *K_out, double *stats_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    double *A = (double *)malloc(n_ent * sizeof(double));
    double s2_std = 0.0, s2_cop = 0.0, s2_gcd = 0.0, s2_hit = 0.0;
    double t0_all = 0.0, t0_cop = 0.0, t0_gcd = 0.0;

    for (size_t idx = 0; idx < n_ent; idx++) {
        uint8_t dg = gcd_deg_full ? gcd_deg_full[idx] : 0;
        uint8_t gh = gcd_hit_full ? gcd_hit_full[idx] : 0;
        double m = M_full[idx];
        double e = E_full ? E_full[idx] : 0.0;
        double d2 = D2_t0_full ? D2_t0_full[idx] : m;
        if (excise_gcd && dg > 0) {
            A[idx] = 0.0;
            d2 = 0.0;
        } else {
            A[idx] = m - e;
        }
        double v = A[idx];
        double v2 = v * v;
        s2_std += v2;
        t0_all += d2;
        if (dg == 0) {
            s2_cop += v2;
            t0_cop += d2;
        } else {
            s2_gcd += v2;
            t0_gcd += d2;
            if (gh) s2_hit += v2;
        }
    }

    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        #pragma omp parallel for schedule(static) if(nc >= 64)
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * A[(size_t)r * (size_t)nc + (size_t)c];
            for (int r = 0; r < nr; r++) A[(size_t)r * (size_t)nc + (size_t)c] -= u[r] * dot;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (int r = 0; r < nr; r++) {
            double *row = A + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            for (int c = 0; c < nc; c++) row[c] -= dot * v[c];
        }
    }

    double s2_iii = 0.0, max_orth = 0.0;
    for (size_t idx = 0; idx < n_ent; idx++) s2_iii += A[idx] * A[idx];
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * A[(size_t)r * (size_t)nc + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        for (int r = 0; r < nr; r++) {
            const double *row = A + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    if (K_out) memcpy(K_out, A, n_ent * sizeof(double));

    stats_out[0] = s2_std;
    stats_out[1] = s2_cop;
    stats_out[2] = s2_gcd;
    stats_out[3] = s2_hit;
    stats_out[4] = t0_all;
    stats_out[5] = t0_cop;
    stats_out[6] = t0_gcd;
    stats_out[7] = s2_iii;
    stats_out[8] = max_orth;

    free(A);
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
    """Exact |M_d^{(1)}| = #{f monic deg d : gcd(f, T^q - T) = 1} via inclusion-exclusion."""
    if d <= 0:
        return 1
    lim = min(d, q)
    tot = 0
    for j in range(lim + 1):
        sign = -1 if (j & 1) else 1
        tot += sign * math.comb(q, j) * (q ** (d - j))
    return tot


def phi1_frac(q: int) -> Fraction:
    """Exact Euler factor Phi_1(q) = (1 - 1/q)^q."""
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
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp209_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng209.c")
        dll_path = os.path.join(self._tmpdir, "eng209.dll")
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
        self._run_cache: Dict[Tuple[int, int, int, int, str, int, int, int, int], Dict[str, Any]] = {}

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
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_split_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p,
            d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_s2_vmdft_anatomy_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            d_p, d_p, u8_p, u8_p,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p,
            d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_fhat_ablation_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, d_p, d_p,
        ]
        L.dft_power_spectrum_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p]
        L.eval_s2_proj_breakdown_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, u8_p, u8_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p,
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
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_split_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, w_II_le, w_II_gt, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10

        d0m = self.get_d0_mask(q, Y)["mask"]
        w_II_d0 = (ctypes.c_double * nY)()
        w_II_le_d0 = (ctypes.c_double * nY)()
        w_II_gt_d0 = (ctypes.c_double * nY)()
        w_II_abs = (ctypes.c_double * nY)()
        w_II_d0_abs = (ctypes.c_double * nY)()
        for i in range(nY):
            v = float(w_II[i])
            vl = float(w_II_le[i])
            vg = float(w_II_gt[i])
            w_II_abs[i] = abs(v)
            if d0m[i]:
                w_II_d0[i] = v
                w_II_le_d0[i] = vl
                w_II_gt_d0[i] = vg
                w_II_d0_abs[i] = abs(v)

        l2_II = sum(float(w_II[i]) ** 2 for i in range(nY))
        l2_II_d0 = sum(float(w_II_d0[i]) ** 2 for i in range(nY))
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY, "irrY": pi_q_exact(q, Y),
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II,
            "w_II_le": w_II_le, "w_II_gt": w_II_gt,
            "w_II_d0": w_II_d0, "w_II_le_d0": w_II_le_d0, "w_II_gt_d0": w_II_gt_d0,
            "w_II_abs": w_II_abs, "w_II_d0_abs": w_II_d0_abs,
            "l2_II": l2_II, "l2_II_d0": l2_II_d0, "max_err": float(max_err.value),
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
    ff: FiniteFieldPy, sv: Dict[str, Any], d: int, idx_list: Sequence[int],
    mode: str = "divH", H_div: Sequence[int] | None = None,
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

    if mode == "divH" and H_div is not None:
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


def run_single_vmdft(
    eng: MultiFieldVmDFTEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    D0: int = 1, q_d0_excise: int = 0, U: int = 1, V: int = 1,
) -> Dict[str, Any]:
    cache_key = (q, n, d1, d2, h_mode, D0, q_d0_excise, U, V)
    if cache_key in eng._run_cache:
        return eng._run_cache[cache_key]

    ff = eng.set_q(q)
    y1, y2 = n - d1, n - d2
    m_deg = n - d1 - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    qp = sv["q_pows"]
    A1 = rough_monic_indices_fast(eng, sv, q, d1, D0)
    B1 = rough_monic_indices_fast(eng, sv, q, d2, D0)
    nr, nc = len(A1), len(B1)
    cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
    vg1 = eng.get_vaughan_weights(q, y1, U, V)
    vg2 = eng.get_vaughan_weights(q, y2, U, V)
    w1_ptr = vg1["w_II_d0"] if q_d0_excise else vg1["w_II"]
    w2_ptr = vg2["w_II_d0"] if q_d0_excise else vg2["w_II"]
    l2_1 = vg1["l2_II_d0"] if q_d0_excise else vg1["l2_II"]
    l2_2 = vg2["l2_II_d0"] if q_d0_excise else vg2["l2_II"]

    H = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
    b1_d = build_p_projectors(ff, sv, d1, A1, "divH", H_div=H)
    b2_d = build_p_projectors(ff, sv, d2, B1, "divH", H_div=H)
    k1, k2 = len(b1_d), len(b2_d)
    fb1 = pack_c_basis(k1, nr, b1_d)
    fb2 = pack_c_basis(k2, nc, b2_d)

    cm = qp[m_deg]
    M_22 = (ctypes.c_double * (nr * nc))()
    D2_t0 = (ctypes.c_double * (nr * nc))()
    gcd_deg = (ctypes.c_uint8 * (nr * nc))()
    gcd_hit = (ctypes.c_uint8 * (nr * nc))()

    s2_22_t = (ctypes.c_double * cm)()
    s2_ab_t = (ctypes.c_double * cm)()
    s2_q2v_t = (ctypes.c_double * cm)()
    s2_iii_t = (ctypes.c_double * cm)()
    s2_dT_t = (ctypes.c_double * cm)()
    s2_nT_t = (ctypes.c_double * cm)()
    s2_mT_t = (ctypes.c_double * cm)()

    Fhat_pair = (ctypes.c_double * cm)()
    Fhat_l4_pair = (ctypes.c_double * cm)()
    Fhat_q2v_pair = (ctypes.c_double * cm)()
    Fhat_abs_pair = (ctypes.c_double * cm)()
    col_l2 = (ctypes.c_double * (cm * nc))()
    pair_stats = (ctypes.c_double * 13)()

    eng.lib.eval_s2_vmdft_anatomy_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w1_ptr, w2_ptr, nr, cA, nc, cB, k1, fb1, k2, fb2,
        M_22, D2_t0, gcd_deg, gcd_hit,
        s2_22_t, s2_ab_t, s2_q2v_t, s2_iii_t,
        s2_dT_t, s2_nT_t, s2_mT_t,
        Fhat_pair, Fhat_l4_pair, Fhat_q2v_pair, Fhat_abs_pair, col_l2, pair_stats
    )

    E_zero = (ctypes.c_double * (nr * nc))()
    st_cop = (ctypes.c_double * 9)()
    eng.lib.eval_s2_proj_breakdown_c(
        nr, nc, M_22, E_zero, D2_t0, gcd_deg, gcd_hit,
        k1, fb1, k2, fb2, 1, None, st_cop
    )
    st_all = (ctypes.c_double * 9)()
    eng.lib.eval_s2_proj_breakdown_c(
        nr, nc, M_22, E_zero, D2_t0, gcd_deg, gcd_hit,
        k1, fb1, k2, fb2, 0, None, st_all
    )

    re_22 = (ctypes.c_double * cm)()
    im_22 = (ctypes.c_double * cm)()
    eng.lib.dft_power_spectrum_c(m_deg, cm, s2_22_t, re_22, im_22)

    re_q2v = (ctypes.c_double * cm)()
    im_q2v = (ctypes.c_double * cm)()
    eng.lib.dft_power_spectrum_c(m_deg, cm, s2_q2v_t, re_q2v, im_q2v)

    re_iii = (ctypes.c_double * cm)()
    im_iii = (ctypes.c_double * cm)()
    eng.lib.dft_power_spectrum_c(m_deg, cm, s2_iii_t, re_iii, im_iii)

    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    qn_f = float(q ** n)
    mp_std = max(1e-30, float(nr * nc) * l2_1 * l2_2 / qn_f)
    mp_iii = max(1e-30, float(eff_r * eff_c) * l2_1 * l2_2 / qn_f)

    t_cats: List[str] = ["zero"]
    xi_cats: List[str] = ["xi=0"]
    for ti in range(1, cm):
        tp = ff.deg_lt_to_coeffs(m_deg, ti)
        dt = len(tp) - 1
        if dt == 0:
            t_cats.append("Fq*")
        elif not ff.poly_divmod(H, tp)[1]:
            t_cats.append("t|H")
        elif len(ff.poly_gcd(H, tp)) - 1 >= 1:
            t_cats.append("gcdH")
        elif dt == m_deg - 1:
            t_cats.append("deg=m-1")
        else:
            t_cats.append("gen")
        xi_cats.append("deg=0(Fq*)" if dt == 0 else f"deg={dt}")

    col_l2_l = [float(col_l2[i]) for i in range(cm * nc)]
    out = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m1": y1, "m2": y2,
        "tgt": h_mode, "D0": D0, "q_d0_excise": q_d0_excise, "U": U, "V": V,
        "H": H, "nr": nr, "nc": nc, "k1": k1, "k2": k2, "cm": cm,
        "mp_std": mp_std, "mp_iii": mp_iii,
        "l2_II_1": l2_1, "l2_II_2": l2_2,
        "s2_std": float(st_all[0]), "s2_cop_std": float(st_cop[1]),
        "s2_cop_iii": float(st_cop[7]), "s2_t0_cop": float(st_cop[5]),
        "s2_t0_all": float(st_all[4]), "max_orth": float(st_cop[8]),
        "arr22": [float(s2_22_t[i]) for i in range(cm)],
        "arr_ab": [float(s2_ab_t[i]) for i in range(cm)],
        "arr_q2v": [float(s2_q2v_t[i]) for i in range(cm)],
        "arr_iii": [float(s2_iii_t[i]) for i in range(cm)],
        "arr_dT": [float(s2_dT_t[i]) for i in range(cm)],
        "arr_nT": [float(s2_nT_t[i]) for i in range(cm)],
        "arr_mT": [float(s2_mT_t[i]) for i in range(cm)],
        "re_22": [float(re_22[i]) for i in range(cm)],
        "im_22": [float(im_22[i]) for i in range(cm)],
        "re_q2v": [float(re_q2v[i]) for i in range(cm)],
        "im_q2v": [float(im_q2v[i]) for i in range(cm)],
        "re_iii": [float(re_iii[i]) for i in range(cm)],
        "im_iii": [float(im_iii[i]) for i in range(cm)],
        "fhat_pair": [float(Fhat_pair[i]) for i in range(cm)],
        "fhat_l4_pair": [float(Fhat_l4_pair[i]) for i in range(cm)],
        "fhat_q2v_pair": [float(Fhat_q2v_pair[i]) for i in range(cm)],
        "fhat_abs_pair": [float(Fhat_abs_pair[i]) for i in range(cm)],
        "max_abs_fhat": float(pair_stats[0]),
        "max_abs_fhat_0": float(pair_stats[12]),
        "max_abs_fhat_nz": float(pair_stats[1]),
        "max_row_l2": float(pair_stats[2]),
        "max_col_l2": max(col_l2_l) if col_l2_l else 0.0,
        "n_cop": int(round(float(pair_stats[3]))),
        "sum_g_dT": float(pair_stats[4]),
        "sum_g_nT": float(pair_stats[5]),
        "sum_g_all": float(pair_stats[6]),
        "sum_t0_dT": float(pair_stats[10]),
        "sum_t0_nT": float(pair_stats[11]),
        "t_cats": t_cats,
        "xi_cats": xi_cats,
    }
    eng._run_cache[cache_key] = out
    return out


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
    l4_mean = sum(l4_ratios) / float(cm)
    kurt_0 = n_cop * l4_0
    kurt_max_nz = n_cop * l4_max_nz
    kurt_mean = n_cop * l4_mean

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
        "l4_0": l4_0, "l4_max_nz": l4_max_nz, "l4_mean": l4_mean,
        "kurt_0": kurt_0, "kurt_max_nz": kurt_max_nz, "kurt_mean": kurt_mean,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 28 Checks) & Finite-Field Exactness
# ---------------------------------------------------------------------------

def exact_fraction_f3_n6_audit(
    eng: MultiFieldVmDFTEngine, h_mode: str = "H_nw", q_d0_excise: int = 0
) -> Dict[str, Any]:
    """Pure-Fraction + Q(omega) exact verification on F_3, n=6 (2,2) for V_m-DFT & D_0(Q_1,Q_2)=1."""
    ff = FiniteFieldPy(3)
    n, d1, d2, m_deg = 6, 2, 2, 2
    y1 = y2 = 4
    sv = eng.get_sieve(3, 4)
    qp = sv["q_pows"]
    vg = eng.get_vaughan_weights(3, 4, 1, 1)
    d0_m = eng.get_d0_mask(3, 4)["mask"]

    w_src = vg["w_II_d0"] if q_d0_excise else vg["w_II"]
    wII_q = [Fraction(round(float(w_src[i]) * 4), 4) for i in range(qp[4])]
    assert all(float(wII_q[i]) == float(w_src[i]) for i in range(qp[4]))

    A1 = rough_monic_indices_fast(eng, sv, 3, d1, 1)
    B1 = rough_monic_indices_fast(eng, sv, 3, d2, 1)
    nr, nc = len(A1), len(B1)
    H = make_nonwild_goldbach_H(ff, n, 2) if h_mode == "H_nw" else make_wild_goldbach_H(ff, n)

    cm = qp[m_deg]  # 9
    f_by_pair: Dict[Tuple[int, int], List[Fraction]] = {}
    f_q2v_by_pair: Dict[Tuple[int, int], List[Fraction]] = {}
    w12_by_pair: Dict[Tuple[int, int], List[Tuple[Fraction, Fraction]]] = {}
    isT_by_pair: Dict[Tuple[int, int], List[bool]] = {}
    K_cop = [[Fraction(0, 1) for _ in range(nc)] for _ in range(nr)]

    inv_t_mism = 0
    cong_mism = 0
    t_lock_mism = 0
    biject_mism = 0

    for ai, a_idx in enumerate(A1):
        Ap = ff.monic_to_coeffs(d1, a_idx)
        for bi, b_idx in enumerate(B1):
            Bp = ff.monic_to_coeffs(d2, b_idx)
            if len(ff.poly_gcd(Ap, Bp)) - 1 != 0:
                continue
            sols_r = [Fraction(0, 1)] * cm
            sols_q2v = [Fraction(0, 1)] * cm
            w12_lst: List[Tuple[Fraction, Fraction]] = [(Fraction(0), Fraction(0))] * cm
            q1_list: List[List[int]] = [[] for _ in range(cm)]
            q2_list: List[List[int]] = [[] for _ in range(cm)]
            isT_lst = [False] * cm
            q1_star: List[int] = []
            q2_star: List[int] = []
            for ri in range(cm):
                Rp = ff.monic_to_coeffs(m_deg, ri)
                for q1_idx in range(qp[y1]):
                    Q1p = ff.monic_to_coeffs(y1, q1_idx)
                    qo, _ = ff.poly_divmod(Q1p, Bp)
                    if qo == Rp:
                        rem = ff.poly_sub(H, ff.poly_mul(Ap, Q1p))
                        Q2p, r2 = ff.poly_divmod(rem, Bp)
                        if not r2 and len(Q2p) == y2 + 1 and Q2p[-1] == 1:
                            q2_idx = ff.coeffs_to_idx(Q2p, y2)
                            w1, w2 = wII_q[q1_idx], wII_q[q2_idx]
                            sols_r[ri] = w1 * w2
                            sols_q2v[ri] = w1 * abs(w2)
                            w12_lst[ri] = (w1, w2)
                            q1_list[ri] = Q1p
                            q2_list[ri] = Q2p
                            isT_lst[ri] = (Q1p[0] == 0)
                            if ri == 0:
                                q1_star, q2_star = Q1p, Q2p
                            if h_mode == "H_w":
                                if (Q1p[0] == 0) != (Q2p[0] == 0):
                                    t_lock_mism += 1
                            if q_d0_excise and (not d0_m[q1_idx] or not d0_m[q2_idx]):
                                if sols_r[ri] != 0:
                                    t_lock_mism += 1
                            break

            # Exact Q_1(r) = Q_1^* - P' r, Q_2(r) = Q_2^* + P r full congruence class bijection
            seen_q1 = set()
            seen_q2 = set()
            for ri in range(cm):
                r_poly = ff.deg_lt_to_coeffs(m_deg, ri)
                q1_r = ff.poly_sub(q1_star, ff.poly_mul(Bp, r_poly))
                q2_r = ff.poly_add(q2_star, ff.poly_mul(Ap, r_poly))
                if len(q1_r) != y1 + 1 or q1_r[-1] != 1 or len(q2_r) != y2 + 1 or q2_r[-1] != 1:
                    biject_mism += 1
                _, rem1 = ff.poly_divmod(ff.poly_sub(q1_r, q1_star), Bp)
                _, rem2 = ff.poly_divmod(ff.poly_sub(q2_r, q2_star), Ap)
                if rem1 or rem2:
                    biject_mism += 1
                if ff.poly_add(ff.poly_mul(Ap, q1_r), ff.poly_mul(Bp, q2_r)) != H:
                    biject_mism += 1
                seen_q1.add(tuple(q1_r))
                seen_q2.add(tuple(q2_r))
            if len(seen_q1) != cm or len(seen_q2) != cm:
                biject_mism += 1

            f_by_pair[(ai, bi)] = sols_r
            f_q2v_by_pair[(ai, bi)] = sols_q2v
            w12_by_pair[(ai, bi)] = w12_lst
            isT_by_pair[(ai, bi)] = isT_lst
            K_cop[ai][bi] = sum(sols_r)

            for r1 in range(cm):
                R1p = ff.monic_to_coeffs(m_deg, r1)
                for r2 in range(cm):
                    R2p = ff.monic_to_coeffs(m_deg, r2)
                    tp = ff.poly_sub(R1p, R2p)
                    Q1p, Q2p = q1_list[r1], q2_list[r1]
                    Up, Vp = q1_list[r2], q2_list[r2]
                    if ff.poly_sub(Q1p, ff.poly_mul(Bp, tp)) != Up:
                        inv_t_mism += 1
                    if ff.poly_add(Q2p, ff.poly_mul(Ap, tp)) != Vp:
                        inv_t_mism += 1
                    if tp:
                        if ff.poly_divmod(ff.poly_sub(Q1p, Up), tp)[1]:
                            cong_mism += 1
                        if ff.poly_divmod(ff.poly_sub(Q2p, Vp), tp)[1]:
                            cong_mism += 1
                        if h_mode == "H_w" and tp[0] == 0:
                            if not ((Q1p[0] == 0) == (Q2p[0] == 0) == (Up[0] == 0) == (Vp[0] == 0)):
                                t_lock_mism += 1

    s2_t = [Fraction(0, 1)] * cm
    s2_abs_t = [Fraction(0, 1)] * cm
    s2_q2v_t = [Fraction(0, 1)] * cm
    s2_cs_lhs_t = [Fraction(0, 1)] * cm
    s2_cs_rhs_t = [Fraction(0, 1)] * cm
    s2_dT_t = [Fraction(0, 1)] * cm
    s2_nT_t = [Fraction(0, 1)] * cm
    s2_mT_t = [Fraction(0, 1)] * cm

    for r1 in range(cm):
        c1 = ff.deg_lt_to_coeffs(m_deg, r1)
        for r2 in range(cm):
            c2 = ff.deg_lt_to_coeffs(m_deg, r2)
            ti = ff.coeffs_to_idx(ff.poly_sub(c1, c2), m_deg)
            for k_pair, lst in w12_by_pair.items():
                w1, w2 = lst[r1]
                u1, u2 = lst[r2]
                p22 = w1 * u1 * w2 * u2
                s2_t[ti] += p22
                s2_abs_t[ti] += abs(w1) * abs(u1) * abs(w2) * abs(u2)
                s2_q2v_t[ti] += w1 * u1 * abs(w2) * abs(u2)
                s2_cs_lhs_t[ti] += (w1 * u1) ** 2
                s2_cs_rhs_t[ti] += (w2 * u2) ** 2
                t1, t2 = isT_by_pair[k_pair][r1], isT_by_pair[k_pair][r2]
                if t1 and t2:
                    s2_dT_t[ti] += p22
                elif (not t1) and (not t2):
                    s2_nT_t[ti] += p22
                else:
                    s2_mT_t[ti] += p22

    def q3_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def q3_norm2(x: Tuple[Fraction, Fraction]) -> Fraction:
        return x[0] * x[0] - x[0] * x[1] + x[1] * x[1]

    omega_pows = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(-1))]

    def q3_dft_1d(arr: List[Fraction]) -> List[Tuple[Fraction, Fraction]]:
        out: List[Tuple[Fraction, Fraction]] = []
        for xi in range(cm):
            x0, x1 = xi % 3, xi // 3
            acc = (Fraction(0), Fraction(0))
            for ri in range(cm):
                r0, r1 = ri % 3, ri // 3
                dot = (x0 * r0 + x1 * r1) % 3
                w = omega_pows[(3 - dot) % 3]
                acc = q3_add(acc, (arr[ri] * w[0], arr[ri] * w[1]))
            out.append(acc)
        return out

    f_hat_from_t = q3_dft_1d(s2_t)
    f_hat_q2v_from_t = q3_dft_1d(s2_q2v_t)
    f_hat_from_pair: List[Fraction] = [Fraction(0, 1)] * cm
    f_hat_q2v_from_pair: List[Fraction] = [Fraction(0, 1)] * cm
    xi0_pair_ok = True
    hat_M_re = [[[Fraction(0, 1) for _ in range(nc)] for _ in range(nr)] for _ in range(cm)]
    hat_M_im = [[[Fraction(0, 1) for _ in range(nc)] for _ in range(nr)] for _ in range(cm)]

    for (ai, bi), lst in f_by_pair.items():
        fh = q3_dft_1d(lst)
        fq = q3_dft_1d(f_q2v_by_pair[(ai, bi)])
        if fh[0][1] != 0 or fh[0][0] != sum(lst) or fh[0][0] ** 2 != K_cop[ai][bi] ** 2:
            xi0_pair_ok = False
        for xi in range(cm):
            f_hat_from_pair[xi] += q3_norm2(fh[xi])
            f_hat_q2v_from_pair[xi] += q3_norm2(fq[xi])
            hat_M_re[xi][ai][bi] = fh[xi][0]
            hat_M_im[xi][ai][bi] = fh[xi][1]

    def apply_quv(mat: List[List[Fraction]]) -> List[List[Fraction]]:
        rm = [sum(mat[r][c] for c in range(nc)) / Fraction(nc, 1) for r in range(nr)]
        cmn = [sum(mat[r][c] for r in range(nr)) / Fraction(nr, 1) for c in range(nc)]
        gm = sum(mat[r][c] for r in range(nr) for c in range(nc)) / Fraction(nr * nc, 1)
        return [[mat[r][c] - rm[r] - cmn[c] + gm for c in range(nc)] for r in range(nr)]

    F_q = []
    for ri in range(cm):
        Fr = [[Fraction(0, 1) for _ in range(nc)] for _ in range(nr)]
        for (ai, bi), lst in f_by_pair.items():
            Fr[ai][bi] = lst[ri]
        F_q.append(apply_quv(Fr))

    K_iii_q = apply_quv(K_cop)
    s2_iii_exact = sum(K_iii_q[r][c] ** 2 for r in range(nr) for c in range(nc))
    s2_iii_t_q = [Fraction(0, 1)] * cm
    for r1 in range(cm):
        c1 = ff.deg_lt_to_coeffs(m_deg, r1)
        for r2 in range(cm):
            c2 = ff.deg_lt_to_coeffs(m_deg, r2)
            ti = ff.coeffs_to_idx(ff.poly_sub(c1, c2), m_deg)
            ip = sum(F_q[r1][r][c] * F_q[r2][r][c] for r in range(nr) for c in range(nc))
            s2_iii_t_q[ti] += ip

    f_hat_iii_from_t = q3_dft_1d(s2_iii_t_q)
    f_hat_iii_from_M: List[Fraction] = []
    for xi in range(cm):
        qre = apply_quv(hat_M_re[xi])
        qim = apply_quv(hat_M_im[xi])
        nm2 = sum(q3_norm2((qre[r][c], qim[r][c])) for r in range(nr) for c in range(nc))
        f_hat_iii_from_M.append(nm2)

    s2_cop_std_q = sum(K_cop[r][c] ** 2 for r in range(nr) for c in range(nc))
    mean_fhat = sum(f_hat_from_pair) / Fraction(cm, 1)
    parseval_lhs = sum(x * x for x in s2_t)
    parseval_rhs = sum(f_hat_from_pair[xi] ** 2 for xi in range(cm)) / Fraction(cm, 1)
    decouple_lhs = sum(s2_t[ti] ** 2 for ti in range(1, cm))
    decouple_rhs = sum((f_hat_from_pair[xi] - mean_fhat) ** 2 for xi in range(cm)) / Fraction(cm, 1)
    max_fhat = max(f_hat_from_pair)
    cs_chain_ok = (
        (sum(abs(s2_t[ti]) for ti in range(1, cm)) ** 2)
        <= Fraction(cm - 1, 1) * decouple_lhs
        <= Fraction(cm, 1) * parseval_lhs
        == sum(f_hat_from_pair[xi] ** 2 for xi in range(cm))
        <= Fraction(cm, 1) * (max_fhat ** 2)
    )
    if sum(abs(s2_t[ti]) for ti in range(1, cm)) > 0:
        cs_strict_ok = (sum(abs(s2_t[ti]) for ti in range(1, cm)) ** 2) < Fraction(cm, 1) * (max_fhat ** 2)
    else:
        cs_strict_ok = True

    wt_indices = [ti for ti in range(cm) if ti % 3 == 0]
    w0_indices = [ti for ti in range(cm) if ti < 3]
    poisson_wt_ok = (sum(s2_t[ti] for ti in wt_indices)
                     == sum(f_hat_from_pair[xi] for xi in w0_indices) / Fraction(len(w0_indices), 1))
    poisson_w0_ok = (sum(s2_t[ti] for ti in w0_indices)
                     == sum(f_hat_from_pair[xi] for xi in wt_indices) / Fraction(len(wt_indices), 1))

    res_split_ok = all(s2_t[ti] == s2_dT_t[ti] + s2_nT_t[ti] + s2_mT_t[ti] for ti in range(cm))
    dT_zero_if_d0 = True if not q_d0_excise else (
        all(s2_dT_t[ti] == 0 for ti in range(cm)) and all(s2_mT_t[ti] == 0 for ti in range(cm))
    )

    return {
        "inv_t_mism": inv_t_mism,
        "cong_mism": cong_mism,
        "t_lock_mism": t_lock_mism,
        "biject_mism": biject_mism,
        "xi0_pair_ok": xi0_pair_ok,
        "xi0_global_ok": (f_hat_from_pair[0] == s2_cop_std_q and s2_cop_std_q == sum(s2_t)),
        "t0_mean_ok": (s2_t[0] == mean_fhat),
        "pos_def_ok": all(f_hat_from_t[xi][1] == 0 and f_hat_from_t[xi][0] == f_hat_from_pair[xi] and f_hat_from_pair[xi] >= 0 for xi in range(cm)),
        "parseval_ok": (parseval_lhs == parseval_rhs),
        "decouple_ok": (decouple_lhs == decouple_rhs and decouple_rhs == parseval_rhs - s2_t[0] ** 2),
        "cs_chain_ok": (cs_chain_ok and cs_strict_ok),
        "q2v_dft_ok": (all(f_hat_q2v_from_t[xi][1] == 0 and f_hat_q2v_from_t[xi][0] == f_hat_q2v_from_pair[xi] and f_hat_q2v_from_pair[xi] >= 0 for xi in range(cm))
                       and f_hat_q2v_from_pair[0] == sum(s2_q2v_t)
                       and sum(f_hat_q2v_from_pair) / Fraction(cm, 1) == s2_t[0]),
        "iii_dft_ok": (all(f_hat_iii_from_t[xi][1] == 0 and f_hat_iii_from_t[xi][0] == f_hat_iii_from_M[xi] and f_hat_iii_from_M[xi] >= 0 for xi in range(cm))
                       and f_hat_iii_from_M[0] == s2_iii_exact
                       and sum(f_hat_iii_from_M) / Fraction(cm, 1) == s2_iii_t_q[0]),
        "poisson_wt_ok": poisson_wt_ok,
        "poisson_w0_ok": poisson_w0_ok,
        "res_split_ok": res_split_ok,
        "dT_zero_if_d0": dT_zero_if_d0,
        "parity_ok": all(s2_t[ti] == s2_t[ff.coeffs_to_idx(ff.poly_sub([], ff.deg_lt_to_coeffs(m_deg, ti)), m_deg)] for ti in range(cm)),
        "cs_ok": all(s2_t[ti] ** 2 <= s2_cs_lhs_t[ti] * s2_cs_rhs_t[ti] for ti in range(cm)),
        "abs_ok": all(abs(s2_t[ti]) <= s2_abs_t[ti] for ti in range(cm)),
    }


def run_part0(eng: MultiFieldVmDFTEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (>= 28 Checks) & F_3..F_9 (n = 6..8) D_0(Q_1,Q_2)=1 / V_m-DFT Exactness Ledger")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66

    ev_full = {c: eval_res66_per_t_frac(*c, alpha=1 - c[0] - c[1], oriented=True) for c in res_66}
    ev_half = {c: eval_res66_per_t_frac(*c, alpha=(1 - c[0] - c[1]) / 2, oriented=True) for c in res_66}
    ev_unor = {c: eval_res66_per_t_frac(*c, alpha=1 - c[0] - c[1], oriented=False) for c in res_66}
    ev_zero = {c: eval_res66_per_t_frac(*c, alpha=Fraction(0, 1), oriented=True) for c in res_66}
    ev_34pct = {c: eval_res66_per_t_frac(*c, alpha=(1 - c[0] - c[1]) * Fraction(17, 50), oriented=True) for c in res_66}

    min_m = min(v["m"] for v in ev_full.values())
    max_m = max(v["m"] for v in ev_full.values())
    q0_full = max(v["q0_s2"] for v in ev_full.values())
    q0_half = max(v["q0_s2"] for v in ev_half.values())
    q0_unor = max(v["q0_s2"] for v in ev_unor.values())
    q0_34pct = max(v["q0_s2"] for v in ev_34pct.values())
    q0_betti = Fraction(262144, 729)

    qs_500 = odd_qs_up_to(500)
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > q0_betti]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_full_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_full, 2)[0]]
    cov_full_asym = [q for q in qs_500 if (2 ** q0_full.numerator) < (q ** q0_full.denominator)]
    cov_half_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_half, 2)[0]]
    cov_unor_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_unor, 2)[0]]
    cov_34_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_34pct, 2)[0]]

    # 1) D_0(Q) = 1 inclusion-exclusion & Euler factor Phi_1(q)^{-2} checks
    d0_ie_ok = True
    for q_chk, d_lim in [(3, 5), (5, 4), (7, 3)]:
        for d_chk in range(1, d_lim + 1):
            c_cnt = eng.get_d0_mask(q_chk, d_chk)["count"]
            if c_cnt != m1_rough_count_exact(q_chk, d_chk):
                d0_ie_ok = False
    phi1_3 = phi1_frac(3)
    phi1_inv2_3 = Fraction(1, 1) / (phi1_3 * phi1_3)
    phi1_mono_ok = all((phi1_frac(qs_500[i]) < phi1_frac(qs_500[i + 1])) for i in range(len(qs_500) - 1))
    d_ge_q_exact = (Fraction(eng.get_d0_mask(3, 4)["count"], 3 ** 4) == phi1_3)

    # 2) Pure Q[T] polynomial degree & involution checks
    def poly_strip_q(a: List[Fraction]) -> List[Fraction]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_sub_q(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        n_l = max(len(a), len(b))
        return poly_strip_q([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(n_l)])

    def poly_add_q(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        n_l = max(len(a), len(b))
        return poly_strip_q([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(n_l)])

    def poly_mul_q(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        out = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            for j, vb in enumerate(b):
                out[i + j] += va * vb
        return poly_strip_q(out)

    P_q = [Fraction(2), Fraction(-1), Fraction(1)]
    Pp_q = [Fraction(1), Fraction(3), Fraction(1)]
    Q1_q = [Fraction(1), Fraction(0), Fraction(-2), Fraction(1), Fraction(1)]
    Q2_q = [Fraction(-1), Fraction(2), Fraction(1), Fraction(0), Fraction(1)]
    t_q = [Fraction(5), Fraction(-3)]
    H_q = poly_add_q(poly_mul_q(P_q, Q1_q), poly_mul_q(Pp_q, Q2_q))
    U_q = poly_sub_q(Q1_q, poly_mul_q(Pp_q, t_q))
    V_q = poly_add_q(Q2_q, poly_mul_q(P_q, t_q))
    H_uv_q = poly_add_q(poly_mul_q(P_q, U_q), poly_mul_q(Pp_q, V_q))
    deg_arith_ok = all(
        (d2 + (n - d1 - d2) == (n - d1)) and (d1 + (n - d1 - d2) == (n - d2))
        for n, d1, d2 in [(6, 2, 2), (7, 2, 3), (7, 2, 2), (8, 3, 3), (8, 2, 3), (8, 3, 4)]
    )

    # 3) Vaughan U=1 D_0 single-sign collapse & midpoint split exact Fraction checks on F_3
    vg_3_4 = eng.get_vaughan_weights(3, 4, 1, 1)
    vg_3_5 = eng.get_vaughan_weights(3, 5, 1, 1)
    w_mean_zero_ok = abs(sum(float(vg_3_4["w_II"][i]) for i in range(81))) < 1e-12
    w_d0_nonpos_ok = all(float(vg_3_4["w_II_d0"][i]) <= 1e-15 for i in range(81)) and all(float(vg_3_5["w_II_d0"][i]) <= 1e-15 for i in range(243))
    w_split_exact_ok = (
        all(abs((vg_3_4["w_II_le"][i] + vg_3_4["w_II_gt"][i]) - vg_3_4["w_II"][i]) < 1e-12 for i in range(81))
        and all(abs((vg_3_5["w_II_le"][i] + vg_3_5["w_II_gt"][i]) - vg_3_5["w_II"][i]) < 1e-12 for i in range(243))
    )

    # 4) Exact F_3, n=6 (2,2) audits for BOTH baseline and D_0(Q_1,Q_2)=1 (H_nw & H_w)
    f3_nw_b = exact_fraction_f3_n6_audit(eng, "H_nw", q_d0_excise=0)
    f3_hw_b = exact_fraction_f3_n6_audit(eng, "H_w", q_d0_excise=0)
    f3_nw_d0 = exact_fraction_f3_n6_audit(eng, "H_nw", q_d0_excise=1)
    f3_hw_d0 = exact_fraction_f3_n6_audit(eng, "H_w", q_d0_excise=1)
    all_f3 = [f3_nw_b, f3_hw_b, f3_nw_d0, f3_hw_d0]

    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_32_32 = (Fraction(8, 25), Fraction(8, 25))
    pt_32_42 = (Fraction(8, 25), Fraction(21, 50))

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_D0_incl_excl_exact", d0_ie_ok and d_ge_q_exact, "|M_d^{(1)}| == q^d sum (-1)^j C(q,j) q^{-j} & d>=q -> Phi_1(q)"),
        ("F02_Phi1_inv2_729_64", phi1_3 == Fraction(8, 27) and phi1_inv2_3 == Fraction(729, 64) and phi1_mono_ok, f"Phi_1(3)^(-2) = 729/64 = {float(phi1_inv2_3):.6f} <= 11.3906, monotone -> e^2"),
        ("F03_U1_D0_single_sign", w_mean_zero_ok and w_d0_nonpos_ok, "sum w_II(M_4)=0, while D_0=1 forces c_II=1 & w_II^{(D0)} <= 0"),
        ("F04_Vaughan_midpoint_split", w_split_exact_ok, "w_II == w_II^{<= floor(Y/2)} + w_II^{> floor(Y/2)} exact (Y=4,5)"),
        ("F05_deg_arith_m1_m2_inv", deg_arith_ok and H_uv_q == H_q and poly_sub_q(Q1_q, U_q) == poly_mul_q(Pp_q, t_q), "d2+m=m1, d1+m=m2 & PU + P'V == PQ1 + P'Q2 == H"),
        ("F06_Vm_congruence_biject", all(x["biject_mism"] == 0 for x in all_f3), "Q1(r)=Q1*-P'r -> Q1* mod P' (q^m) & Q2(r)=Q2*+Pr -> Q2* mod P (q^m)"),
        ("F07_F3_involution_D0", all(x["inv_t_mism"] == 0 for x in all_f3), "0 involution mismatches on base & D_0(Q1,Q2)=1 (H_nw & H_w)"),
        ("F08_F3_t_lock_D0_pres", all(x["cong_mism"] == 0 and x["t_lock_mism"] == 0 for x in all_f3), "Q1==U, Q2==V (mod t) & D_0(Q1,Q2)=1 preserves Q_U/Q_V & bijection"),
        ("F09_F3_D0_dT_mT_vanish", f3_nw_d0["dT_zero_if_d0"] and f3_hw_d0["dT_zero_if_d0"], "D_0(Q1,Q2)=1 zeroes S_{2,dT}(t) == S_{2,mT}(t) == 0 identically"),
        ("F10_F3_t_parity_exact", all(x["parity_ok"] for x in all_f3), "S2^{cop}(-t) == S2^{cop}(t) exact (base & D_0)"),
        ("F11_F3_fhat0_pair_sq", all(x["xi0_pair_ok"] for x in all_f3), "f_hat_{P,P'}(0)^2 == K_cop[P,P']^2 (base & D_0)"),
        ("F12_F3_Fhat0_eq_S2_sum_t", all(x["xi0_global_ok"] for x in all_f3), "F_hat(0) == S2^{cop,std} == sum_t S2^{cop}(t) (base & D_0)"),
        ("F13_F3_t0_eq_E_xi_Fhat", all(x["t0_mean_ok"] for x in all_f3), "S2^{cop}(0) == q^{-m} sum_xi F_hat(xi) == E_xi[F_hat] (base & D_0)"),
        ("F14_F3_Qomega_pos_def", all(x["pos_def_ok"] for x in all_f3), "F_hat(xi) == sum |f_hat_{P,P'}(xi)|^2 >= 0 (Im==0, base & D_0)"),
        ("F15_F3_Parseval_Qomega", all(x["parseval_ok"] and x["decouple_ok"] for x in all_f3), "Parseval & xi=0 vs xi!=0 decoupling exact (base & D_0)"),
        ("F16_F3_CS_sum_S2_lt_qm2", all(x["cs_chain_ok"] for x in all_f3), "sum_{t!=0}|S2(t)| < q^{m/2} max_xi F_hat(xi) exact chain (base & D_0)"),
        ("F17_F3_dropQ2V_QUV_DFT", all(x["q2v_dft_ok"] and x["iii_dft_ok"] for x in all_f3), "F_hat^{drop,Q2V} & F_hat^{(iii)} == ||Q_U M_hat Q_V||_F^2 >= 0 (base & D_0)"),
        ("F18_F3_Poisson_WT_W0", all(x["poisson_wt_ok"] and x["poisson_w0_ok"] for x in all_f3), "V_m Poisson summation on W_T={T|t} & W_0=F_q (base & D_0)"),
        ("F19_F3_CS_and_abs_ineq", all(x["cs_ok"] and x["abs_ok"] and x["res_split_ok"] for x in all_f3), "1-sided CS, |w_II| triangle, & (dT,nT,mT) split exact"),
        ("F20_res66_m_026_to_036", min_m == Fraction(13, 50) and max_m == Fraction(9, 25), "m in [0.26, 0.36] across all 66 residual cells"),
        ("F21_alpha_eq_m_q0_719", q0_full == Fraction(37, 13) and len(cov_full_nat) == 102 and len(cov_full_asym) == 103 and check_power_2_nat(11, 11, q0_full, 2)[0], f"alpha=m => 2^(37/13)={2**float(q0_full):.4f} (p0=11, 102/106 Nat)"),
        ("F22_alpha_m2_q0_5172", q0_half == Fraction(74, 13) and len(cov_half_nat) == 84 and check_power_2_nat(59, 59, q0_half, 2)[0], f"|f_hat|<=O(q^(m/2)) => alpha=m/2 => 2^(74/13)={2**float(q0_half):.2f} (p0=59, 84/106 Nat)"),
        ("F23_50x_and_7x_below_359", q0_betti / Fraction(74, 13) > 6 and len(cov_betti) == 24 and len(cov_gl2) == 86, "359.59/51.72 = 6.95x (~7x), 359.59/7.19 = 50.0x, Betti=24/106, GL2=86/106"),
        ("F24_unoriented_939_100", q0_unor == Fraction(42, 13) and len(cov_unor_nat) == 100, f"Unoriented alpha=m -> 2^(42/13)={2**float(q0_unor):.4f} (100/106 Nat)"),
        ("F25_beat_35959_needs_34pct", (2 ** float(q0_34pct)) < float(q0_betti) and len(cov_34_nat) == 28, f"alpha=0.34m -> {2**float(q0_34pct):.2f} < 359.59 (28/106 Nat)"),
        ("F26_zero_sav_alpha0_WALL", all(v["sav_s2"] == 0 and v["gap"] == v["m"] for v in ev_zero.values()), "alpha=0 => S2 ~ q^{n+m} WALL"),
        ("F27_critical_cells_pin", ev_full[pt_37_37]["q0_s2"] == Fraction(37, 13) and ev_full[pt_32_32]["q0_s2"] == Fraction(16, 9) and ev_full[pt_32_42]["q0_s2"] == Fraction(32, 13), "(0.37,0.37) pins 7.19/51.72; (0.32,0.32)->3.43; (0.32,0.42)->5.51"),
        ("F28_D0_zero_Betti_exp_loss", q0_half == Fraction(74, 13) and q0_full == Fraction(37, 13) and len(qs_500) == 106, "Phi_1(q)^{-2} <= 11.39 is O(1) Euler factor: 0 q-exponent loss on q0"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<29s} | {info}")

    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8), BOTH Base & D_0(Q_1,Q_2)=1:")
    ff_grid = [
        (3, 6, 2, 2), (3, 7, 2, 3), (3, 7, 2, 2), (3, 8, 3, 3), (3, 8, 2, 3), (3, 8, 3, 4), (3, 8, 4, 4),
        (5, 6, 2, 2), (5, 7, 2, 3), (5, 7, 2, 2), (5, 8, 3, 3), (5, 8, 2, 3), (5, 8, 3, 4), (5, 8, 4, 4),
        (7, 6, 2, 2), (7, 7, 2, 3), (7, 7, 2, 2), (7, 8, 3, 3), (7, 8, 2, 3), (7, 8, 3, 4), (7, 8, 4, 4),
        (9, 6, 2, 2), (9, 7, 2, 3), (9, 7, 2, 2), (9, 8, 3, 3), (9, 8, 3, 4),
    ]
    ff_checks = 0
    s2_mism = dft_mism = pars_mism = pois_mism = tspl_mism = iii_mism = d0_mism = 0

    for q, n, d1, d2 in ff_grid:
        m_deg = n - d1 - d2
        sv = eng.get_sieve(q, max(n - d1, n - d2, 4))
        for dc in (n - d1, n - d2):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(dc, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != sv["q_pows"][dc] or int(c_ic.value) != pi_q_exact(q, dc):
                mismatches += 1
            if eng.get_d0_mask(q, dc)["count"] != m1_rough_count_exact(q, dc):
                d0_mism += 1; mismatches += 1
            vg_chk = eng.get_vaughan_weights(q, dc, 1, 1)
            for idx_s in range(0, vg_chk["nY"], max(1, vg_chk["nY"] // 64)):
                if abs((vg_chk["w_II_le"][idx_s] + vg_chk["w_II_gt"][idx_s]) - vg_chk["w_II"][idx_s]) > 1e-11:
                    d0_mism += 1; mismatches += 1
            ff_checks += 4

        tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
        for htag in tgts:
            for q_d0 in (0, 1):
                res = run_single_vmdft(eng, q, n, d1, d2, htag, D0=1, q_d0_excise=q_d0)
                cm = res["cm"]
                sc = max(1e-12, res["s2_cop_std"] if res["s2_cop_std"] > 0 else res["s2_t0_cop"], 1.0)
                if abs(sum(res["arr22"]) - res["s2_cop_std"]) / sc > 1e-8 or abs(res["arr22"][0] - res["s2_t0_cop"]) / sc > 1e-8:
                    s2_mism += 1; mismatches += 1
                ff_checks += 2

                for xi in range(cm):
                    if abs(res["fhat_pair"][xi] - res["re_22"][xi]) / sc > 1e-7 or abs(res["im_22"][xi]) / sc > 1e-7:
                        dft_mism += 1; mismatches += 1
                    if abs(res["fhat_q2v_pair"][xi] - res["re_q2v"][xi]) / max(1.0, res["fhat_q2v_pair"][0]) > 1e-7:
                        dft_mism += 1; mismatches += 1
                    if res["re_iii"][xi] < -1e-7 * sc or abs(res["im_iii"][xi]) / sc > 1e-7:
                        iii_mism += 1; mismatches += 1
                ff_checks += 4 * cm

                if abs(res["fhat_pair"][0] - res["s2_cop_std"]) / sc > 1e-8:
                    dft_mism += 1; mismatches += 1
                if abs(sum(res["fhat_pair"]) / cm - res["s2_t0_cop"]) / sc > 1e-8:
                    dft_mism += 1; mismatches += 1
                if abs(res["re_iii"][0] - res["s2_cop_iii"]) / max(1.0, res["s2_cop_iii"]) > 1e-8:
                    iii_mism += 1; mismatches += 1
                if abs(sum(res["re_iii"]) / cm - res["arr_iii"][0]) / max(1.0, res["arr_iii"][0]) > 1e-8:
                    iii_mism += 1; mismatches += 1
                ff_checks += 4

                t0 = res["arr22"][0]
                l2_all = sum(x * x for x in res["arr22"])
                l2_nz = sum(res["arr22"][ti] ** 2 for ti in range(1, cm))
                fhat_l2 = sum(x * x for x in res["fhat_pair"]) / float(cm)
                fhat_var = sum((x - t0) ** 2 for x in res["fhat_pair"]) / float(cm)
                if abs(l2_all - fhat_l2) / max(1.0, l2_all) > 1e-7 or abs(l2_nz - fhat_var) / max(1.0, l2_all) > 1e-7:
                    pars_mism += 1; mismatches += 1
                sum_abs_nz = sum(abs(res["arr22"][ti]) for ti in range(1, cm))
                cs_ub = math.sqrt(float(cm)) * max(res["fhat_pair"])
                if sum_abs_nz > cs_ub * (1.0 + 1e-9) + 1e-12:
                    pars_mism += 1; mismatches += 1
                ff_checks += 3

                w0_idx = [ti for ti in range(cm) if ti < q]
                wt_perp_0 = [xi for xi in range(cm) if xi % q == 0]
                lhs_w0 = sum(res["arr22"][ti] for ti in w0_idx)
                rhs_w0 = sum(res["fhat_pair"][xi] for xi in wt_perp_0) / len(wt_perp_0)
                if abs(lhs_w0 - rhs_w0) / sc > 1e-7:
                    pois_mism += 1; mismatches += 1
                ff_checks += 1
                if m_deg >= 2:
                    lhs_wt = sum(res["arr22"][ti] for ti in wt_perp_0)
                    rhs_wt = sum(res["fhat_pair"][xi] for xi in w0_idx) / len(w0_idx)
                    if abs(lhs_wt - rhs_wt) / sc > 1e-7:
                        pois_mism += 1; mismatches += 1
                    ff_checks += 1

                for ti in range(cm):
                    if abs(res["arr22"][ti] - (res["arr_dT"][ti] + res["arr_nT"][ti] + res["arr_mT"][ti])) / sc > 1e-8:
                        tspl_mism += 1; mismatches += 1
                    if q_d0 == 1 and (abs(res["arr_dT"][ti]) > 1e-12 or abs(res["arr_mT"][ti]) > 1e-12):
                        d0_mism += 1; mismatches += 1
                if abs((res["sum_g_dT"] + res["sum_g_nT"]) - res["sum_g_all"]) / max(1.0, abs(res["sum_g_all"]) + sc) > 1e-8:
                    tspl_mism += 1; mismatches += 1
                ff_checks += cm + 1

    dt = time.perf_counter() - t_start
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mismatches} "
        f"(s2={s2_mism}, dft={dft_mism}, pars={pars_mism}, poisson={pois_mism}, T_split={tspl_mism}, Q_proj={iii_mism}, D0={d0_mism}) | {dt:.2f}s"
    )
    assert len(frac_checks) >= 26 and mismatches == 0
    return {
        "n_frac": len(frac_checks),
        "n_ff": ff_checks,
        "mismatches": mismatches,
        "qs_500": qs_500,
        "cov_betti": cov_betti,
        "cov_gl2": cov_gl2,
        "cov_full_nat": cov_full_nat,
        "cov_full_asym": cov_full_asym,
        "cov_half_nat": cov_half_nat,
        "cov_unor_nat": cov_unor_nat,
        "cov_34_nat": cov_34_nat,
        "q0_full": q0_full,
        "q0_half": q0_half,
        "q0_unor": q0_unor,
        "q0_34pct": q0_34pct,
        "phi1_inv2_3": phi1_inv2_3,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A1 & Part A2 -- D_0(Q_1, Q_2) = 1 Excision & r-Vaughan Anatomy
# ---------------------------------------------------------------------------

def summarize_vmdft(res: Dict[str, Any]) -> Dict[str, Any]:
    cm = res["cm"]
    qm = float(cm)
    q = res["q"]
    m_deg = res["m"]
    t0_cop = max(1e-30, res["arr22"][0])
    t0_iii = max(1e-30, res["arr_iii"][0])

    fh = res["fhat_pair"]
    fh_iii = res["re_iii"]
    e_fh = max(1e-30, sum(fh) / qm)
    e_iii = max(1e-30, sum(fh_iii) / qm)

    xi_cats = res["xi_cats"]
    deg0_vals = [fh[i] / e_fh for i in range(cm) if xi_cats[i] == "deg=0(Fq*)"]
    deg0_iii_vals = [fh_iii[i] / e_iii for i in range(cm) if xi_cats[i] == "deg=0(Fq*)"]

    arr22 = res["arr22"]
    arr_iii = res["arr_iii"]
    t_divT_idx = [ti for ti in range(1, cm) if (ti % q == 0)]
    max_Tdiv_norm = max((abs(arr22[ti]) * qm / t0_cop for ti in t_divT_idx), default=0.0)
    max_Tdiv_iii = max((abs(arr_iii[ti]) * qm / t0_iii for ti in t_divT_idx), default=0.0)

    l2_t_t0 = math.sqrt(qm * sum(arr22[ti] ** 2 for ti in range(1, cm))) / t0_cop
    l2_iii_t0 = math.sqrt(qm * sum(arr_iii[ti] ** 2 for ti in range(1, cm))) / t0_iii
    q_m2 = float(q) ** (0.5 * m_deg)
    q_nm = float(q ** (res["n"] - m_deg))

    return {
        "q": q, "n": res["n"], "d1": res["d1"], "d2": res["d2"], "m": m_deg,
        "m1": res["m1"], "m2": res["m2"],
        "tgt": res["tgt"], "q_d0": res["q_d0_excise"], "U": res["U"], "cm": cm,
        "t0_cop": res["arr22"][0], "t0_iii": res["arr_iii"][0],
        "max_fh_e": max(fh) / e_fh, "fh0_e": fh[0] / e_fh,
        "max_iii_e": max(fh_iii) / e_iii, "iii0_e": fh_iii[0] / e_iii,
        "deg0_star": max(deg0_vals) if deg0_vals else 0.0,
        "iii_deg0_star": max(deg0_iii_vals) if deg0_iii_vals else 0.0,
        "max_Tdiv_norm": max_Tdiv_norm,
        "max_Tdiv_iii": max_Tdiv_iii,
        "l2_t_t0": l2_t_t0,
        "l2_iii_t0": l2_iii_t0,
        "fhat_over_qm2": res["max_abs_fhat"] / q_m2,
        "fhat0_over_qm2": res["max_abs_fhat_0"] / q_m2,
        "fhatnz_over_qm2": res["max_abs_fhat_nz"] / q_m2,
        "col_over_qnm": res["max_col_l2"] / q_nm,
    }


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

    # ------------------------------------------------------------------
    # PART A1: D_0(Q_1, Q_2) = 1 (T^q - T excision on Q_1, Q_2)
    # ------------------------------------------------------------------
    a1_pairs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    a1_u2_rows: List[Dict[str, Any]] = []

    for n, d1, d2, label, qs in configs:
        for q in qs:
            tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
            for htag in tgts:
                rb = summarize_vmdft(run_single_vmdft(eng, q, n, d1, d2, htag, D0=1, q_d0_excise=0, U=1, V=1))
                rd = summarize_vmdft(run_single_vmdft(eng, q, n, d1, d2, htag, D0=1, q_d0_excise=1, U=1, V=1))
                rb["label"] = label
                rd["label"] = label
                a1_pairs.append((label, rb, rd))
                if (n - d1 >= 5) and (n - d2 >= 5):
                    ru2 = summarize_vmdft(run_single_vmdft(eng, q, n, d1, d2, htag, D0=1, q_d0_excise=1, U=2, V=1))
                    ru2["label"] = label
                    a1_u2_rows.append(ru2)

    print("\n" + "=" * 144)
    print("PART A1: T^q - T Excision D_0(Q_1, Q_2) = 1 on (Q_1, Q_2) vs Baseline across F_3..F_9 (n = 6..8)")
    print("=" * 144)
    print(
        f"    {'cfg':<11s} {'tgt':<4s} {'q':>2s} | "
        f"{'b_T|t':>7s} {'D0_T|t':>7s} {'D0i_T|t':>7s} | "
        f"{'b_d0*':>6s} {'D0_d0*':>6s} {'D0i_d0*':>7s} | "
        f"{'b_L2':>6s} {'D0_L2':>6s} {'b_L2i':>6s} {'D0_L2i':>6s} | "
        f"{'b_F0/E':>6s} {'D0_F0':>6s} {'D0i_0':>6s} {'D0i_mx':>6s} | "
        f"{'t0_D0/b':>7s} {'Phi1^2':>6s}"
    )
    print("    " + "-" * 140)
    for label, rb, rd in a1_pairs:
        if rb["m"] >= 2 or rb["q"] in (3, 9):
            ratio_t0 = rd["t0_cop"] / max(1e-30, rb["t0_cop"])
            phi1_sq = float(phi1_frac(rb["q"]) ** 2)
            print(
                f"    {label:<11s} {rb['tgt']:<4s} {rb['q']:2d} | "
                f"{rb['max_Tdiv_norm']:7.3f} {rd['max_Tdiv_norm']:7.3f} {rd['max_Tdiv_iii']:7.3f} | "
                f"{rb['deg0_star']:6.3f} {rd['deg0_star']:6.3f} {rd['iii_deg0_star']:7.3f} | "
                f"{rb['l2_t_t0']:6.3f} {rd['l2_t_t0']:6.3f} {rb['l2_iii_t0']:6.3f} {rd['l2_iii_t0']:6.3f} | "
                f"{rb['fh0_e']:6.2f} {rd['fh0_e']:6.2f} {rd['iii0_e']:6.3f} {rd['max_iii_e']:6.3f} | "
                f"{ratio_t0:7.3f} {phi1_sq:6.3f}"
            )

    print("\n  [A1-U2] D_0(Q_1, Q_2) = 1 with U = 2, V = 1 (restores deg-2 oscillation when m_1, m_2 >= 5):")
    print(
        f"    {'cfg':<11s} {'tgt':<4s} {'q':>2s} | "
        f"{'D0U2_T|t':>8s} {'D0U2i_T|t':>9s} {'D0U2_d0*':>8s} | "
        f"{'D0U2_L2':>7s} {'D0U2_L2i':>8s} {'F0/E':>6s} {'iii0/E':>6s} {'iiimx/E':>7s} | {'|fh|/qm2':>8s}"
    )
    print("    " + "-" * 114)
    for r in a1_u2_rows:
        print(
            f"    {r['label']:<11s} {r['tgt']:<4s} {r['q']:2d} | "
            f"{r['max_Tdiv_norm']:8.3f} {r['max_Tdiv_iii']:9.3f} {r['iii_deg0_star']:8.3f} | "
            f"{r['l2_t_t0']:7.3f} {r['l2_iii_t0']:8.3f} {r['fh0_e']:6.2f} {r['iii0_e']:6.3f} {r['max_iii_e']:7.3f} | "
            f"{r['fhat_over_qm2']:8.4f}"
        )

    # OLS slopes for A1 (Base vs D0, strictly over non-empty D0 support max_iii_e > 1e-12)
    print("\n  [A1-OLS] Log-q Slopes across F_3..F_9 (Base vs D_0(Q_1, Q_2)=1, non-empty support):")
    a1_ols: List[Dict[str, Any]] = []
    for _, _, _, label, _ in configs:
        for htag in ("H_nw", "H_w", "H_sq"):
            sub_pairs = [
                (rb, rd) for lb, rb, rd in a1_pairs
                if lb == label and rb["tgt"] == htag and rd["t0_cop"] > 1e-15 and rb["t0_cop"] > 1e-15
            ]
            if len(sub_pairs) < 2:
                continue
            sub_b = [p[0] for p in sub_pairs]
            sub_d = [p[1] for p in sub_pairs]
            m_v = sub_b[0]["m"]
            lqs = [math.log(float(x["q"])) for x in sub_b]
            sl_b_l2i = ols_slope(lqs, [math.log(max(1e-15, x["l2_iii_t0"])) for x in sub_b])
            sl_d_l2i = ols_slope(lqs, [math.log(max(1e-15, x["l2_iii_t0"])) for x in sub_d])
            nz_l2 = [(rb, rd) for rb, rd in sub_pairs if rb["l2_t_t0"] > 1e-12 and rd["l2_t_t0"] > 1e-12]
            if len(nz_l2) >= 2:
                lqs_l2 = [math.log(float(x[0]["q"])) for x in nz_l2]
                sl_b_l2_s = f"{ols_slope(lqs_l2, [math.log(x[0]['l2_t_t0']) for x in nz_l2]):+.3f}"
                sl_d_l2_s = f"{ols_slope(lqs_l2, [math.log(x[1]['l2_t_t0']) for x in nz_l2]):+.3f}"
            else:
                sl_b_l2_s, sl_d_l2_s = "  n/a ", "  n/a "
            sl_d_iiimx = ols_slope(lqs, [math.log(max(1e-15, x["max_iii_e"])) for x in sub_d])
            sl_d_fh = ols_slope(lqs, [math.log(max(1e-15, x["fhat_over_qm2"])) for x in sub_d])
            sl_d_fhnz = ols_slope(lqs, [math.log(max(1e-15, x["fhatnz_over_qm2"])) for x in sub_d])
            q_rng = f"q{sub_b[0]['q']}..{sub_b[-1]['q']}"
            a1_ols.append({
                "label": label, "tgt": htag, "m": m_v, "q_rng": q_rng,
                "sl_b_l2i": sl_b_l2i, "sl_d_l2i": sl_d_l2i,
                "sl_d_iiimx": sl_d_iiimx, "sl_d_fh": sl_d_fh, "sl_d_fhnz": sl_d_fhnz,
            })
            print(
                f"    {label:<11s} {htag:<4s} (m={m_v}, {q_rng:<5s}) | "
                f"L2_raw(b/D0)={sl_b_l2_s}/{sl_d_l2_s}, "
                f"L2_iii(b/D0)={sl_b_l2i:+.3f}/{sl_d_l2i:+.3f} (a_D0i/m={1.0 - sl_d_l2i/m_v:.3f}) | "
                f"D0_iiimx={sl_d_iiimx:+.3f}, D0_|fh|={sl_d_fh:+.3f} (nz={sl_d_fhnz:+.3f})"
            )

    # ------------------------------------------------------------------
    # PART A2: Anatomy of |f_hat_{P,P'}(xi)| <= 1.34 q^{m/2}
    # ------------------------------------------------------------------
    a2a_modes = [
        "both_wII", "D0_both_wII",
        "M1_Q1_wII_Q2", "M1_Q1_D0_Q2", "wII_Q1_M1_Q2",
        "1sided_abs_Q2", "1sided_abs_Q1",
    ]
    a2a_rows: List[Dict[str, Any]] = []
    a2b_rows: List[Dict[str, Any]] = []

    a2_configs = [
        (6, 2, 2, "n6_(2,2)_m2", [3, 5, 7, 9]),
        (7, 2, 3, "n7_(2,3)_m2", [3, 5, 7, 9]),
        (7, 2, 2, "n7_(2,2)_m3", [3, 5, 7, 9]),
        (8, 3, 3, "n8_(3,3)_m2", [3, 5, 7, 9]),
        (8, 2, 3, "n8_(2,3)_m3", [3, 5, 7]),
        (8, 3, 4, "n8_(3,4)_m1", [3, 5, 7, 9]),
    ]

    for n, d1, d2, label, qs in a2_configs:
        y1, y2 = n - d1, n - d2
        for q in qs:
            vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
            vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
            m1_q1 = eng.get_d0_mask(q, y1)["m1_arr"]
            m1_q2 = eng.get_d0_mask(q, y2)["m1_arr"]
            tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
            for htag in tgts:
                mode_w = {
                    "both_wII":      (vg1["w_II"],     vg2["w_II"]),
                    "D0_both_wII":   (vg1["w_II_d0"],  vg2["w_II_d0"]),
                    "M1_Q1_wII_Q2":  (m1_q1,           vg2["w_II"]),
                    "M1_Q1_D0_Q2":   (m1_q1,           vg2["w_II_d0"]),
                    "wII_Q1_M1_Q2":  (vg1["w_II"],     m1_q2),
                    "1sided_abs_Q2": (vg1["w_II"],     vg2["w_II_abs"]),
                    "1sided_abs_Q1": (vg1["w_II_abs"], vg2["w_II"]),
                }
                for mname in a2a_modes:
                    w1p, w2p = mode_w[mname]
                    ab = run_fhat_ablation(eng, q, n, d1, d2, htag, w1p, w2p, D0=1)
                    ab["label"] = label
                    ab["mode"] = mname
                    a2a_rows.append(ab)

                # A2(b): Inside w_II(Q_1) (a_1 b_1), split deg a_1 <= floor(m_1 / 2) vs Q_2 (a_2 b_2)
                if y1 >= 5 or y2 >= 5:
                    split_w = {
                        "full_x_full":   (vg1["w_II"],    vg2["w_II"]),
                        "le1_x_full2":   (vg1["w_II_le"], vg2["w_II"]),
                        "gt1_x_full2":   (vg1["w_II_gt"], vg2["w_II"]),
                        "le1_x_le2":     (vg1["w_II_le"], vg2["w_II_le"]),
                        "le1_x_gt2":     (vg1["w_II_le"], vg2["w_II_gt"]),
                        "gt1_x_le2":     (vg1["w_II_gt"], vg2["w_II_le"]),
                        "gt1_x_gt2":     (vg1["w_II_gt"], vg2["w_II_gt"]),
                        "D0_le1_x_le2":  (vg1["w_II_le_d0"], vg2["w_II_le_d0"]),
                    }
                    for sname, (w1p, w2p) in split_w.items():
                        ab = run_fhat_ablation(eng, q, n, d1, d2, htag, w1p, w2p, D0=1)
                        ab["label"] = label
                        ab["mode"] = sname
                        a2b_rows.append(ab)

    print("\n" + "=" * 144)
    print("PART A2(a): Inside f_hat_{P,P'}(xi) -- M^{(1)}-Enlargement, 1-Step r-CS, & 1-Sided |w_{II}| Drop (F_3..F_9)")
    print("=" * 144)
    print(
        f"    {'mode':<15s} | {'max|fh|/qm2':>11s} {'(xi=0)':>8s} {'(xi!=0)':>8s} {'CS_r/qm2':>8s} | "
        f"{'col/q^(n-m)':>11s} {'kurt_0':>7s} {'kurt_nz':>7s} | {'OLS|fh|/qm2':>11s} {'OLS(xi!=0)':>10s} {'OLS_CSr':>8s}"
    )
    print("    " + "-" * 124)
    a2a_summary: Dict[str, Dict[str, float]] = {}
    for mname in a2a_modes:
        sub = [r for r in a2a_rows if r["mode"] == mname]
        mx_all = max(r["max_fhat_qm2"] for r in sub)
        mx_0 = max(r["max_fhat0_qm2"] for r in sub)
        mx_nz = max(r["max_fhatnz_qm2"] for r in sub)
        mx_csr = max(r["max_csr_qm2"] for r in sub)
        mx_col = max(r["col_over_qnm"] for r in sub)
        mx_k0 = max(r["kurt_0"] for r in sub)
        mx_knz = max(r["kurt_max_nz"] for r in sub)

        # Average OLS slope across m >= 2 configs (strictly non-zero support)
        sl_all_l, sl_nz_l, sl_csr_l = [], [], []
        for _, _, _, label, _ in a2_configs:
            for htag in ("H_nw", "H_w"):
                csub = [
                    r for r in sub
                    if r["label"] == label and r["tgt"] == htag
                    and r["m"] >= 2 and r["max_fhat_qm2"] > 1e-12 and r["max_fhatnz_qm2"] > 1e-12
                ]
                if len(csub) >= 2:
                    lqs = [math.log(float(r["q"])) for r in csub]
                    sl_all_l.append(ols_slope(lqs, [math.log(r["max_fhat_qm2"]) for r in csub]))
                    sl_nz_l.append(ols_slope(lqs, [math.log(r["max_fhatnz_qm2"]) for r in csub]))
                    sl_csr_l.append(ols_slope(lqs, [math.log(max(1e-12, r["max_csr_qm2"])) for r in csub]))
        mean_sl_all = sum(sl_all_l) / len(sl_all_l)
        mean_sl_nz = sum(sl_nz_l) / len(sl_nz_l)
        mean_sl_csr = sum(sl_csr_l) / len(sl_csr_l)
        a2a_summary[mname] = {
            "mx_all": mx_all, "mx_0": mx_0, "mx_nz": mx_nz, "mx_csr": mx_csr,
            "mx_col": mx_col, "mx_k0": mx_k0, "mx_knz": mx_knz,
            "sl_all": mean_sl_all, "sl_nz": mean_sl_nz, "sl_csr": mean_sl_csr,
        }
        print(
            f"    {mname:<15s} | {mx_all:11.4f} {mx_0:8.4f} {mx_nz:8.4f} {mx_csr:8.3f} | "
            f"{mx_col:11.5f} {mx_k0:7.2f} {mx_knz:7.2f} | {mean_sl_all:+11.3f} {mean_sl_nz:+10.3f} {mean_sl_csr:+8.3f}"
        )

    # Also show m=3 detail for A2(a) on (7,2,2) and (8,2,3) H_nw & H_w
    print("\n  [A2(a)-m3-Detail] Scaling on m=3 (`n7_(2,2)` q=3..9 & `n8_(2,3)` q=3..7, H_w):")
    for label, qs_sel in [("n7_(2,2)_m3", [3, 5, 7, 9]), ("n8_(2,3)_m3", [3, 5, 7])]:
        for mname in ("both_wII", "D0_both_wII", "M1_Q1_wII_Q2", "M1_Q1_D0_Q2", "1sided_abs_Q2"):
            pts = [
                next(r for r in a2a_rows if r["label"] == label and r["tgt"] == "H_w" and r["q"] == q and r["mode"] == mname)
                for q in qs_sel
            ]
            vals_str = ", ".join(f"q{r['q']}:({r['max_fhat0_qm2']:.3f},{r['max_fhatnz_qm2']:.3f})" for r in pts)
            csr_str = ", ".join(f"q{r['q']}:{r['max_csr_qm2']:.2f}" for r in pts)
            print(f"    {label} {mname:<14s} | (xi0,nz)/q^(m/2): {vals_str} | CS_r/q^(m/2): {csr_str}")

    print("\n" + "=" * 144)
    print("PART A2(b): Vaughan a_1 b_1 vs a_2 b_2 Split (deg a_i <= floor(m_i/2)) -- Fixed-P' L^2 & L^4 Concentration")
    print("=" * 144)
    print(
        f"    {'split_mode':<14s} | {'max|fh|/qm2':>11s} {'(xi!=0)':>8s} | "
        f"{'col/q^(n-m)':>11s} {'col/q^(d1+m)':>12s} {'col/mean':>8s} | "
        f"{'L4_0':>9s} {'L4_max_nz':>9s} {'kurt_0':>7s} {'kurt_nz':>7s} | {'OLS_col/qnm':>11s}"
    )
    print("    " + "-" * 126)
    a2b_modes = ["full_x_full", "le1_x_full2", "gt1_x_full2", "le1_x_le2", "le1_x_gt2", "gt1_x_le2", "gt1_x_gt2", "D0_le1_x_le2"]
    a2b_summary: Dict[str, Dict[str, float]] = {}
    for sname in a2b_modes:
        sub = [r for r in a2b_rows if r["mode"] == sname]
        mx_fh = max(r["max_fhat_qm2"] for r in sub)
        mx_nz = max(r["max_fhatnz_qm2"] for r in sub)
        mx_col = max(r["col_over_qnm"] for r in sub)
        mx_cd1 = max(r["col_over_qd1m"] for r in sub)
        mx_cmn = max(r["col_over_mean"] for r in sub)
        mn_l4_0 = min(r["l4_0"] for r in sub)
        mx_l4_0 = max(r["l4_0"] for r in sub)
        mx_l4_nz = max(r["l4_max_nz"] for r in sub)
        mx_k0 = max(r["kurt_0"] for r in sub)
        mx_knz = max(r["kurt_max_nz"] for r in sub)

        sl_col_l = []
        for label_c in ("n7_(2,3)_m2", "n7_(2,2)_m3", "n8_(3,3)_m2", "n8_(2,3)_m3", "n8_(3,4)_m1"):
            for htag in ("H_nw", "H_w"):
                csub = [
                    r for r in sub
                    if r["label"] == label_c and r["tgt"] == htag and r["col_over_qnm"] > 1e-12
                ]
                if len(csub) >= 2:
                    lqs = [math.log(float(r["q"])) for r in csub]
                    sl_col_l.append(ols_slope(lqs, [math.log(r["col_over_qnm"]) for r in csub]))
        mean_sl_col = sum(sl_col_l) / len(sl_col_l)
        a2b_summary[sname] = {
            "mx_fh": mx_fh, "mx_nz": mx_nz, "mx_col": mx_col, "mx_cd1": mx_cd1,
            "mx_cmn": mx_cmn, "mn_l4_0": mn_l4_0, "mx_l4_0": mx_l4_0, "mx_l4_nz": mx_l4_nz,
            "mx_k0": mx_k0, "mx_knz": mx_knz, "sl_col": mean_sl_col,
        }
        print(
            f"    {sname:<14s} | {mx_fh:11.4f} {mx_nz:8.4f} | "
            f"{mx_col:11.5f} {mx_cd1:12.5f} {mx_cmn:8.2f} | "
            f"{mx_l4_0:9.5f} {mx_l4_nz:9.5f} {mx_k0:7.2f} {mx_knz:7.2f} | {mean_sl_col:+11.3f}"
        )

    # Also show L4 scaling with q on n8_(3,3)_m2
    print("\n  [A2(b)-L4-Scaling] L^4 = sum|f_hat|^4 / (sum|f_hat|^2)^2 & Kurtosis on n8_(3,3)_m2 H_nw (q=3..9):")
    for sname in ("full_x_full", "le1_x_le2", "le1_x_gt2", "gt1_x_gt2", "D0_le1_x_le2"):
        pts = [next(r for r in a2b_rows if r["label"] == "n8_(3,3)_m2" and r["tgt"] == "H_nw" and r["q"] == q and r["mode"] == sname) for q in (3, 5, 7, 9)]
        s_str = ", ".join(f"q{r['q']}:L4={r['l4_max_nz']:.5f}(k={r['kurt_max_nz']:.2f})" for r in pts)
        print(f"    {sname:<14s} | {s_str}")

    dt = time.perf_counter() - t_start
    print(f"\n  Part A1 + A2 completed cleanly in {dt:.2f}s.")
    return {
        "a1_pairs": a1_pairs, "a1_u2": a1_u2_rows, "a1_ols": a1_ols,
        "a2a_rows": a2a_rows, "a2a_summary": a2a_summary,
        "a2b_rows": a2b_rows, "a2b_summary": a2b_summary,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields) Feasibility Map: D_0(Q_1, Q_2)=1 Cost, |f_hat| <= O(q^{m/2}) -> 51.72, & L^4")
    print("=" * 144)

    a1_pairs = partA["a1_pairs"]
    a1_u2 = partA["a1_u2"]
    a2a = partA["a2a_summary"]
    a2b = partA["a2b_summary"]

    hw_base = [rb for _, rb, _ in a1_pairs if rb["tgt"] == "H_w"]
    hw_d0 = [rd for _, _, rd in a1_pairs if rd["tgt"] == "H_w"]
    all_d0 = [rd for _, _, rd in a1_pairs]

    b_hw_T = max(r["max_Tdiv_norm"] for r in hw_base)
    d0_hw_T = max(r["max_Tdiv_norm"] for r in hw_d0)
    d0i_hw_T = max(r["max_Tdiv_iii"] for r in hw_d0)
    b_hw_d0s = max(r["deg0_star"] for r in hw_base)
    d0_hw_d0s = max(r["deg0_star"] for r in hw_d0)
    d0i_hw_d0s = max(r["iii_deg0_star"] for r in hw_d0)
    b_hw_l2 = max(r["l2_t_t0"] for r in hw_base)
    d0_hw_l2i = max(r["l2_iii_t0"] for r in hw_d0)
    d0_all_iiimx = max(r["max_iii_e"] for r in all_d0)
    d0_all_iii0 = max(r["iii0_e"] for r in all_d0)
    u2_m6_hw = [r for r in a1_u2 if r["tgt"] == "H_w" and r["m1"] >= 6]
    u2_hw_l2i = max(r["l2_iii_t0"] for r in u2_m6_hw)
    u2_hw_T = max(r["max_Tdiv_iii"] for r in u2_m6_hw)

    qs_500 = part0["qs_500"]
    phi1_inv2_q3 = float(part0["phi1_inv2_3"])
    phi1_inv2_q499 = float(Fraction(1, 1) / (phi1_frac(qs_500[-1]) ** 2))

    table = [
        ("Pure-Betti All-Case [exp109/115]",    "359.59",  "p0=367", "RIGOROUS",    f"{len(part0['cov_betti'])}/106",  "262144/729; current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell",           "45.56",   "p0=53",  "RIGOROUS",    f"{len(part0['cov_gl2'])}/106 Nat", "729/16; 2,050/2,116 cells"),
        ("D_0(Q1,Q2)=1 Euler Cost Phi_1(q)^{-2}", f"<= {phi1_inv2_q3:.2f}", "O(1)", "RIGOROUS", f"{phi1_inv2_q499:.2f}..{phi1_inv2_q3:.2f} (-> e^2=7.39)", "729/64 at q=3; ZERO q-exponent Betti loss"),
        ("|f_hat|<=O(q^{m/2}) -> alpha = m/2",  f"{2**float(part0['q0_half']):.2f}", "p0=59", "CONDITIONAL", f"{len(part0['cov_half_nat'])}/106 Nat", "sum_{t!=0}|S2|<q^{m/2}max F_hat; 7x below 359.59, NO (P,P') cancel"),
        ("With (P,P') cancel -> alpha = m",     f"{2**float(part0['q0_full']):.2f}", "p0=11", "CONDITIONAL", f"{len(part0['cov_full_nat'])}/106 Nat ({len(part0['cov_full_asym'])} as)", "2^{37/13}; needs F_hat^{(iii)}<=O(t0) / L2_iii=O(1)"),
        ("A1 H_w T|t & Fq* Collapse (D0 U=1)",  f"{b_hw_T:.1f}->{d0i_hw_T:.2f}", "F3..F9", "EMPIRICAL", f"deg0*: {b_hw_d0s:.3f}->{d0_hw_d0s:.3f} (iii:{d0i_hw_d0s:.3f})", f"L2_iii(H_w): {b_hw_l2:.3f}->{d0_hw_l2i:.3f}; iiimx/E<={d0_all_iiimx:.3f}"),
        ("A1 H_w D_0 + U=2 (n8_(2,3), m1=6)",   f"T|t<={u2_hw_T:.2f}", "q5..q7", "EMPIRICAL", f"L2_iii(H_w)<={u2_hw_l2i:.3f} (vs 5.765)", "Restores deg-2 oscillation on m1>=6; drops L2_iii 5.77->0.89"),
        ("A2(a) both_wII vs M1_Q1_wII_Q2",      f"{a2a['both_wII']['mx_all']:.3f} vs {a2a['M1_Q1_wII_Q2']['mx_all']:.3f}", "F3..F9", "EMPIRICAL", f"OLS: {a2a['both_wII']['sl_all']:+.2f} vs {a2a['M1_Q1_wII_Q2']['sl_all']:+.2f}", "1_{M^{(1)}}(Q1)*w_II(Q2) stays O(q^{m/2}); 1-step r-CS blows up"),
        ("A2(a) 1-Sided |w_II(Q2)| vs CS_r",    f"{a2a['1sided_abs_Q2']['mx_all']:.3f} vs {a2a['both_wII']['mx_csr']:.2f}", "F3..F9", "EMPIRICAL", f"OLS_CSr={a2a['both_wII']['sl_csr']:+.3f} (q^{{m/2}})", "r-CS destroys psi_xi(r); 1-sided |w_II(Q2)| keeps Q1 sign"),
        ("A2(b) Vaughan Split & L^4 Kurtosis",  f"k<={a2b['le1_x_le2']['mx_knz']:.2f}", "F3..F9", "EMPIRICAL", f"col/q^(n-m)<={a2b['full_x_full']['mx_col']:.4f}", f"L4/full kurt<={a2b['full_x_full']['mx_knz']:.2f}: near-uniform across (P,P')"),
    ]

    print(f"\n    {'Layer / Closure':<38s} | {'q0 / Val':>14s} | {'p0 / Tag':>8s} | {'Rigour':<11s} | {'[3,500] / Obs':<36s} | {'Notes / Honest Structural Finding'}")
    print("    " + "-" * 144)
    for nm, q0s, p0s, rig, cov, nt in table:
        print(f"    {nm:<38s} | {q0s:>14s} | {p0s:>8s} | {rig:<11s} | {cov:<36s} | {nt}")

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "b_hw_T": b_hw_T, "d0_hw_T": d0_hw_T, "d0i_hw_T": d0i_hw_T,
        "b_hw_d0s": b_hw_d0s, "d0_hw_d0s": d0_hw_d0s, "d0i_hw_d0s": d0i_hw_d0s,
        "b_hw_l2": b_hw_l2, "d0_hw_l2i": d0_hw_l2i,
        "d0_all_iiimx": d0_all_iiimx, "d0_all_iii0": d0_all_iii0,
        "u2_hw_l2i": u2_hw_l2i, "u2_hw_T": u2_hw_T,
        "phi1_inv2_q3": phi1_inv2_q3, "phi1_inv2_q499": phi1_inv2_q499,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 (60) Out-of-Sample Red-Team Held-Out Falsification
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldVmDFTEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen F_3..F_5 n<=6 -> OOS F_7..F_9 n>=7)")
    print("=" * 144)

    # 1) Freeze ALL thresholds strictly on F_3..F_5 (n <= 6) covering m = 1, 2, 3
    train_specs = [
        (3, 6, 2, 3, "H_nw"), (3, 6, 2, 3, "H_w"),
        (3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"),
        (3, 6, 1, 2, "H_nw"), (3, 6, 1, 2, "H_w"),
        (5, 6, 2, 3, "H_nw"), (5, 6, 2, 3, "H_w"),
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w"),
        (5, 6, 1, 2, "H_nw"), (5, 6, 1, 2, "H_w"),
    ]
    train_d0 = [run_single_vmdft(eng, q, n, d1, d2, hm, D0=1, q_d0_excise=1) for q, n, d1, d2, hm in train_specs]
    train_base = [run_single_vmdft(eng, q, n, d1, d2, hm, D0=1, q_d0_excise=0) for q, n, d1, d2, hm in train_specs]
    train_sm_b = [summarize_vmdft(r) for r in train_base]

    # [C1] Threshold: T | Q_1, Q_2 slice leakage ratio (|S_{2,dT}| + |S_{2,mT}|) / t0 (== 0 under D_0(Q_1,Q_2)=1)
    def t_slice_leak_ratio(res: Dict[str, Any]) -> float:
        t0 = max(1e-30, res["arr22"][0])
        return (sum(abs(x) for x in res["arr_dT"]) + sum(abs(x) for x in res["arr_mT"])) / t0

    tr_c1 = max(t_slice_leak_ratio(r) for r in train_d0)
    thr_c1_t_leak = max(1e-6, 100.0 * tr_c1)

    # [C2] Threshold: V_m-class bijection integrity (deg(P' r) < m_1 & monicity/F_hat(0)==S2_cop)
    def vm_biject_violation_rate(q: int, n: int, d1: int, d2: int, h_mode: str, break_deg: bool) -> float:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, 4))
        m_deg = n - d1 - d2
        y1 = n - d1
        A1 = rough_monic_indices_fast(eng, sv, q, d1, 1 if d1 >= 2 else 0)
        B1 = rough_monic_indices_fast(eng, sv, q, d2, 1 if d2 >= 2 else 0)
        H = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
        # Pick first coprime pair (P, P')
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
        assert Ap and Bp
        # Find Q1* (deg m_1, monic, P Q1* + P' Q2* = H)
        q1_star: List[int] = []
        for q1_idx in range(sv["q_pows"][y1]):
            Q1p = ff.monic_to_coeffs(y1, q1_idx)
            qo, _ = ff.poly_divmod(Q1p, Bp)
            if len(qo) == m_deg + 1 and qo[-1] == 1 and all(c == 0 for c in qo[:-1]):
                q1_star = Q1p
                break
        if not break_deg:
            bad = 0
            seen = set()
            lim_r = min(sv["q_pows"][m_deg], 27)
            for ri in range(lim_r):
                rp = ff.deg_lt_to_coeffs(m_deg, ri)
                q1_r = ff.poly_sub(q1_star, ff.poly_mul(Bp, rp))
                if len(q1_r) != y1 + 1 or q1_r[-1] != 1:
                    bad += 1
                seen.add(tuple(q1_r))
            return float(bad) / float(lim_r)
        # Break bijection: allow deg(r) == m so deg(P' r) == d2 + m == m_1!
        bad = 0
        lim_r = min(sv["q_pows"][m_deg], 27)
        for ri in range(lim_r):
            raw = [0] * m_deg
            tmp = ri
            for k in range(m_deg):
                raw[k] = tmp % q
                tmp //= q
            rp = raw + [1]  # Exact monic of degree m -> deg(P' r) == m_1!
            q1_r = ff.poly_sub(q1_star, ff.poly_mul(Bp, rp))
            if len(q1_r) != y1 + 1 or q1_r[-1] != 1:
                bad += 1
        return float(bad) / float(lim_r)

    tr_c2 = max(vm_biject_violation_rate(q, n, d1, d2, hm, False) for q, n, d1, d2, hm in train_specs)
    thr_c2_bij = max(1e-6, 100.0 * tr_c2)

    # [C3] Threshold: Signed F_hat^{(iii)}(0)/E vs unsigned |w_II| F_hat^{|II|}(0)/E (and 1-step r-CS)
    def fhat_abs0_e(res: Dict[str, Any]) -> float:
        cm = res["cm"]
        e_abs = max(1e-30, sum(res["fhat_abs_pair"]) / float(cm))
        return res["fhat_abs_pair"][0] / e_abs

    max_tr_iii0 = max(s["iii0_e"] for s in train_sm_b)
    thr_c3_iii0 = max(2.20, 1.25 * max_tr_iii0)

    print(
        f"  Frozen Thresholds (strictly F_3..F_5 n<=6): "
        f"C1_T_Leak<={thr_c1_t_leak:.1e}, C2_BijViol<={thr_c2_bij:.1e}, C3_Signed0/E<={thr_c3_iii0:.3f}"
    )

    # 2) Held-out OOS evaluation strictly on F_7..F_9 (n = 7, 8)
    oos_specs = [
        (7, 7, 2, 3, "H_nw"), (7, 7, 2, 3, "H_w"),
        (7, 7, 2, 2, "H_nw"), (7, 7, 2, 2, "H_w"),
        (7, 8, 3, 3, "H_nw"), (7, 8, 3, 3, "H_w"), (7, 8, 3, 3, "H_sq"),
        (9, 7, 2, 3, "H_w"),  (9, 7, 2, 2, "H_w"),  (9, 8, 3, 3, "H_w"),
    ]
    oos_d0 = [run_single_vmdft(eng, q, n, d1, d2, hm, D0=1, q_d0_excise=1) for q, n, d1, d2, hm in oos_specs]
    oos_base = [run_single_vmdft(eng, q, n, d1, d2, hm, D0=1, q_d0_excise=0) for q, n, d1, d2, hm in oos_specs]
    oos_sm_b = [summarize_vmdft(r) for r in oos_base]
    oos_sm_d0 = [summarize_vmdft(r) for r in oos_d0]
    oos_hw_base = [run_single_vmdft(eng, q, n, d1, d2, "H_w", D0=1, q_d0_excise=0) for q, n, d1, d2, _ in oos_specs]

    gen_leaks = 0
    for rd, sd, (q, n, d1, d2, hm) in zip(oos_d0, oos_sm_d0, oos_specs):
        if t_slice_leak_ratio(rd) > thr_c1_t_leak:
            gen_leaks += 1
        if vm_biject_violation_rate(q, n, d1, d2, hm, False) > thr_c2_bij:
            gen_leaks += 1
    for sb in oos_sm_b:
        if sb["iii0_e"] > thr_c3_iii0:
            gen_leaks += 1

    probes: List[Tuple[str, str, bool, bool]] = []

    # [C1] 20 probes: 10 genuine D_0(Q_1, Q_2)=1 (0 T|Q1,Q2 leakage) vs 10 omitting T|Q1,Q2 on H_w
    for rep in range(10):
        r_good = oos_d0[rep]
        r_bad = oos_hw_base[rep]
        v_good = t_slice_leak_ratio(r_good)
        v_bad = t_slice_leak_ratio(r_bad)
        probes.append((f"C1_PASS_D0_q{r_good['q']}_n{r_good['n']}_{r_good['tgt']}_{rep}", "C1_OmitTqT_Hw", v_good <= thr_c1_t_leak, True))
        probes.append((f"C1_FAIL_noD0_q{r_bad['q']}_n{r_bad['n']}_Hw_{rep}", "C1_OmitTqT_Hw", v_bad <= thr_c1_t_leak, False))

    # [C2] 20 probes: 10 exact V_m bijection (deg r < m) vs 10 broken V_m bijection (deg(P' r) >= m_1)
    for rep in range(10):
        q, n, d1, d2, hm = oos_specs[rep]
        v_good = vm_biject_violation_rate(q, n, d1, d2, hm, False)
        v_bad = vm_biject_violation_rate(q, n, d1, d2, hm, True)
        probes.append((f"C2_PASS_VmBij_q{q}_n{n}_{hm}_{rep}", "C2_BreakVmBiject", v_good <= thr_c2_bij, True))
        probes.append((f"C2_FAIL_DegPR_q{q}_n{n}_{hm}_{rep}", "C2_BreakVmBiject", v_bad <= thr_c2_bij, False))

    # [C3] 20 probes: 10 genuine signed F_hat^{(iii)}(0)/E vs 10 unsigned |w_II| F_hat^{|II|}(0)/E
    for rep in range(10):
        sb = oos_sm_b[rep]
        rb = oos_base[rep]
        v_good = sb["iii0_e"]
        v_bad = fhat_abs0_e(rb)
        probes.append((f"C3_PASS_Signed_q{sb['q']}_n{sb['n']}_{sb['tgt']}_{rep}", "C3_UnsignedAbs", v_good <= thr_c3_iii0, True))
        probes.append((f"C3_FAIL_AbsWII_q{sb['q']}_n{sb['n']}_{sb['tgt']}_{rep}", "C3_UnsignedAbs", v_bad <= thr_c3_iii0, False))

    by_cls: Dict[str, List[int]] = {}
    for _, cls_nm, pred, exp in probes:
        by_cls.setdefault(cls_nm, [0, 0])
        by_cls[cls_nm][1] += 1
        if pred == exp:
            by_cls[cls_nm][0] += 1

    caught = sum(v[0] for v in by_cls.values())
    total = len(probes)
    det_pct = 100.0 * caught / max(1, total)
    for cls_nm, (hit, tot) in by_cls.items():
        print(f"    [{cls_nm:<17s}] {hit}/{tot} correct ({100.0 * hit / tot:.1f}%)")
    dt = time.perf_counter() - t_start
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total >= 54 and caught == total and gen_leaks == 0
    return {"caught": caught, "total": total, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = MultiFieldVmDFTEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()
    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 144)
    print(
        f"EXP209 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Fraction + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: H_w T|t {pB['b_hw_T']:.2f}->{pB['d0i_hw_T']:.2f}, deg0* {pB['b_hw_d0s']:.3f}->{pB['d0_hw_d0s']:.3f}, "
        f"L2_iii {pB['b_hw_l2']:.3f}->{pB['d0_hw_l2i']:.3f} (U=2: {pB['u2_hw_l2i']:.3f}), "
        f"Phi1^-2<={pB['phi1_inv2_q3']:.2f} | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
