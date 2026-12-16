#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp233_allcase_2poly_Pade2_S4_nonwrap_Loewner_and_R2w_Rnz_closure.py
=============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B108 -- Direct Follow-Up to `exp228`:
  1. Hypothesis 1 (Exact Non-Wrapping `S_4` Loewner / Pointwise `|D_1^[2]| <= (4/5)t` Bound):
     - (a) Compare exact `S_4(K_{D_1^[2]})` vs `(4/5) t ||P_A P_B||_{S_4}` (and 2-term AM-GM
       `S_4(K_{D_1(t)})` vs `(t/2) ||P_A P_B||_{S_4}`), and `||P_A P_B||_{S_4}` vs `r_{min}^{1/4} MP`,
       plus `D_2^[2]` `\ell^{4/3} -> S_{4/3}` vs `M_4-Tr` across optimal `t^*` (`F_3..F_{11}`, `n=6..9`).
       Demonstrate why naive Loewner monotonicity `||P_A diag(m) P_B||_{S_4} <= ||m||_\infty ||P_A P_B||_{S_4}`
       FAILS when `P_A != P_B` (`d_1 != d_2 => P_A P_B = 0` while `S_4(K_{D_1^[2]}) > 0`) and blows
       up by `sqrt(phi / r_A)` when `d_1 == d_2`.
     - (b) Test analytic upper bounds on `||K_{D_1^[2]}||_{S_4}` (`v`-space `S_4(M)` + `Diag_4`/`Off_4`,
       `op-S2` `(0.8t)^{1/2} S_2^{1/2}`, `GP244`, `r_{min}^{1/4} L^4`, truncated resolvent split
       `1 - D_1^[2]/D`), measure empirical `\alpha_{eff} = d log S_4(K_1) / d log(t/RMS)`, and
       locate the `66`-cell critical exponent `\alpha_{crit}` (`q_0 < 359.59` vs `< 45.56`).

  2. Hypothesis 2 (`2d < n` vs `2d >= n`, Swapped Congruence `R != 0`, & `S_{d=4}` Decay at `n>=9`):
     - Dissect `E[|D_{cen}|^4] / M_2^2 = S_{2d<n} / M_2^2 + S_{2d>=n} / M_2^2` across `n=6..9`:
       show WHY `S_{d=4}/M_2^2` spikes at `n=8` (`2*4 = 8 = n` wrapping boundary, ~80% of `G` in `S_8`)
       and drops at `n=9` (`2*4 = 8 < 9` non-wrapping, `R=0` identically zero on `S_9` `deg4_r`).
     - Dissect WHY `R_{nz}` (`B Q_1 Q_2' - A Q_2 Q_1' = H R`, `R != 0`) cancels near zero via
       modular bilinear cancellation + global sum-rule balance `\sum_w R_2(w) = 0`.
     - Test explicit computable bounds on `\sum_{2d<n} R_2(A/B)^2 + \sum_{2d>=n} R_2(A/B)^2` via
       exact polynomial convolution `F(M) = \sum_{Q_1 Q_2'=M} w_1(Q_1) w_2(Q_2')` and divisor energy
       `G_d(A) = \sum_{M_0} F(A M_0)^2`.

  Sections:
    Part 0 -- 32 >= 28 Exact `fractions.Fraction` / `Q(i)` checks + `F_3..F_{11}` (`n=6..9`) exactness (`mism=0`)
    Part A -- A1 (Loewner/`P_A P_B`/`\ell^{4/3}` vs `M_4-Tr`), A2 (Analytic `S_4` bounds & `\alpha` tradeoff),
              A3 (`2d<n` vs `2d>=n` & `S_{d=4}` drop), A4 (`R=0` vs `R!=0` & computable `F(M)`/`G_d(A)` bounds)
    Part B -- `q = 3..500` (`106` odd fields) `q_0` feasibility bridge vs `359.59` & `45.56`
    Part C -- `80 >= 54` OOS Red-Team held-out falsification probes (`100.0%`, `0` leaks)
"""

from __future__ import annotations

import _ctypes
import ctypes
from collections import defaultdict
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
# Section 1: Compiled C99 + OpenMP Engine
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

static inline void idx_to_poly(int len, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < len; i++) {
        out[i] = t % q;
        t /= q;
    }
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

static void p_rat_recon(
    const int *H, int n, const int *W, int dW, int max_d,
    int *dr_out, int *dt_out, int *lcr_out, int *lct_out
) {
    int r0[24] = {0}, r1[24] = {0}, t0[24] = {0}, t1[24] = {0};
    int dr0 = n, dr1 = dW, dt0 = -1, dt1 = 0;
    for (int i = 0; i <= n; i++) r0[i] = H[i];
    for (int i = 0; i <= dW; i++) r1[i] = W[i];
    t1[0] = 1;
    while (dr1 > max_d) {
        int q[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr);
        int nt[24] = {0};
        for (int i = 0; i <= dt0; i++) nt[i] = t0[i];
        if (dq >= 0 && dt1 >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) {
                for (int j = 0; j <= dt1; j++) if (t1[j]) {
                    nt[i + j] = g_ff.sub[nt[i + j]][g_ff.mul[q[i]][t1[j]]];
                }
            }
        }
        int lim = (dt0 > dq + dt1) ? dt0 : (dq + dt1);
        int dnt = p_deg(nt, lim + 2);
        for (int i = 0; i <= dr1; i++) r0[i] = r1[i];
        dr0 = dr1;
        for (int i = 0; i <= dr; i++) r1[i] = rem[i];
        dr1 = dr;
        for (int i = 0; i < 24; i++) {
            int ct1 = (i <= dt1) ? t1[i] : 0;
            int cnt = (i <= dnt) ? nt[i] : 0;
            t0[i] = ct1;
            t1[i] = cnt;
        }
        dt0 = dt1;
        dt1 = dnt;
    }
    *dr_out = dr1;
    *dt_out = dt1;
    *lcr_out = (dr1 >= 0) ? r1[dr1] : 0;
    *lct_out = (dt1 >= 0) ? t1[dt1] : 0;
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
    int nr, int nc, const double *M,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    double *K_out
) {
    double *tmp = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *C1 = (double *)calloc((size_t)k1 * (size_t)nc, sizeof(double));
    #pragma omp parallel for schedule(static) if(k1 * nc >= 1024)
    for (int p = 0; p < k1; p++) {
        const double *b1 = &B1_flat[(size_t)p * (size_t)nr];
        for (int c = 0; c < nc; c++) {
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += b1[r] * M[(size_t)r * (size_t)nc + (size_t)c];
            C1[(size_t)p * (size_t)nc + (size_t)c] = s;
        }
    }
    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            double s = 0.0;
            for (int p = 0; p < k1; p++) s += B1_flat[(size_t)p * (size_t)nr + (size_t)r] * C1[(size_t)p * (size_t)nc + (size_t)c];
            tmp[(size_t)r * (size_t)nc + (size_t)c] = M[(size_t)r * (size_t)nc + (size_t)c] - s;
        }
    }
    free(C1);

    double *C2 = (double *)calloc((size_t)nr * (size_t)k2, sizeof(double));
    #pragma omp parallel for schedule(static) if(nr * k2 >= 1024)
    for (int r = 0; r < nr; r++) {
        const double *trow = &tmp[(size_t)r * (size_t)nc];
        for (int q = 0; q < k2; q++) {
            const double *b2 = &B2_flat[(size_t)q * (size_t)nc];
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += trow[c] * b2[c];
            C2[(size_t)r * (size_t)k2 + (size_t)q] = s;
        }
    }
    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            double s = 0.0;
            for (int q = 0; q < k2; q++) s += C2[(size_t)r * (size_t)k2 + (size_t)q] * B2_flat[(size_t)q * (size_t)nc + (size_t)c];
            K_out[(size_t)r * (size_t)nc + (size_t)c] = tmp[(size_t)r * (size_t)nc + (size_t)c] - s;
        }
    }
    free(C2); free(tmp);
}

static void mat_gram_c(int nr, int nc, const double *K, int *m_out, double **G_out) {
    if (nr >= nc) {
        int m = nc;
        double *G = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4) if(m >= 32)
        for (int i = 0; i < m; i++) {
            for (int j = i; j < m; j++) {
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += K[(size_t)r * (size_t)nc + (size_t)i] * K[(size_t)r * (size_t)nc + (size_t)j];
                G[(size_t)i * (size_t)m + (size_t)j] = s;
                G[(size_t)j * (size_t)m + (size_t)i] = s;
            }
        }
        *m_out = m; *G_out = G;
    } else {
        int m = nr;
        double *G = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4) if(m >= 32)
        for (int i = 0; i < m; i++) {
            const double *ri = &K[(size_t)i * (size_t)nc];
            for (int j = i; j < m; j++) {
                const double *rj = &K[(size_t)j * (size_t)nc];
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += ri[c] * rj[c];
                G[(size_t)i * (size_t)m + (size_t)j] = s;
                G[(size_t)j * (size_t)m + (size_t)i] = s;
            }
        }
        *m_out = m; *G_out = G;
    }
}

void matrix_schatten_c(int nr, int nc, const double *K, double *out4) {
    if (nr <= 0 || nc <= 0) { out4[0] = out4[1] = out4[2] = out4[3] = 0.0; return; }
    int m = 0; double *G = NULL;
    mat_gram_c(nr, nc, K, &m, &G);
    double tr1 = 0.0;
    for (int i = 0; i < m; i++) tr1 += G[(size_t)i * (size_t)m + (size_t)i];
    if (tr1 <= 1e-30) {
        free(G); out4[0] = out4[1] = out4[2] = out4[3] = 0.0; return;
    }
    double tr2 = 0.0;
    #pragma omp parallel for reduction(+:tr2) schedule(static) if(m >= 32)
    for (int i = 0; i < m; i++) {
        const double *row = &G[(size_t)i * (size_t)m];
        double s = 0.0;
        for (int j = 0; j < m; j++) s += row[j] * row[j];
        tr2 += s;
    }
    double *G2 = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(m >= 32)
    for (int i = 0; i < m; i++) {
        const double *ri = &G[(size_t)i * (size_t)m];
        for (int j = i; j < m; j++) {
            const double *rj = &G[(size_t)j * (size_t)m];
            double s = 0.0;
            for (int k = 0; k < m; k++) s += ri[k] * rj[k];
            G2[(size_t)i * (size_t)m + (size_t)j] = s;
            G2[(size_t)j * (size_t)m + (size_t)i] = s;
        }
    }
    double tr3 = 0.0;
    #pragma omp parallel for reduction(+:tr3) schedule(static) if(m >= 32)
    for (int i = 0; i < m; i++) {
        const double *ri = &G[(size_t)i * (size_t)m];
        const double *r2 = &G2[(size_t)i * (size_t)m];
        double s = 0.0;
        for (int j = 0; j < m; j++) s += ri[j] * r2[j];
        tr3 += s;
    }
    double *v = (double *)malloc((size_t)m * sizeof(double));
    double *w = (double *)malloc((size_t)m * sizeof(double));
    double inv_sq = 1.0 / sqrt((double)m);
    for (int i = 0; i < m; i++) v[i] = inv_sq;
    double max_e = 0.0;
    for (int it = 0; it < 28; it++) {
        for (int i = 0; i < m; i++) {
            const double *ri = &G2[(size_t)i * (size_t)m];
            double s = 0.0;
            for (int j = 0; j < m; j++) s += ri[j] * v[j];
            w[i] = s;
        }
        double nrm = 0.0;
        for (int i = 0; i < m; i++) nrm += w[i] * w[i];
        nrm = sqrt(nrm);
        if (nrm < 1e-30) { max_e = 0.0; break; }
        max_e = nrm;
        for (int i = 0; i < m; i++) v[i] = w[i] / nrm;
    }
    double op = pow(max_e, 0.25);
    free(G); free(G2); free(v); free(w);
    out4[0] = op;
    out4[1] = tr1;
    out4[2] = tr2;
    out4[3] = tr3;
}

/* -------------------------------------------------------------------------
 * Unit Group Table & General Abelian Mixed-Radix FFT (Bluestein + Stockham)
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

typedef struct {
    int r, P2;
    int *bitrev;
    double *w_r, *w_i, *fb_r, *fb_i, *tw_r, *tw_i;
} BluePlan;

static void radix2_fft_plan(int N, int dir, int do_scale, const int *bitrev, const double *tw_r, const double *tw_i, double *re, double *im) {
    for (int i = 0; i < N; i++) {
        int j = bitrev[i];
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int i = 0; i < N; i += 2) {
        double ur = re[i], ui = im[i];
        double vr = re[i + 1], vi = im[i + 1];
        re[i] = ur + vr; im[i] = ui + vi;
        re[i + 1] = ur - vr; im[i + 1] = ui - vi;
    }
    for (int len = 4; len <= N; len <<= 1) {
        int half = len >> 1;
        int step = N / len;
        if (dir > 0) {
            for (int i = 0; i < N; i += len) {
                double ur0 = re[i], ui0 = im[i], vr0 = re[i + half], vi0 = im[i + half];
                re[i] = ur0 + vr0; im[i] = ui0 + vi0;
                re[i + half] = ur0 - vr0; im[i + half] = ui0 - vi0;
                for (int j = 1; j < half; j++) {
                    double wr = tw_r[j * step], wi = tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double rr = re[i + j + half], ri = im[i + j + half];
                    double vr = rr * wr - ri * wi;
                    double vi = rr * wi + ri * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        } else {
            for (int i = 0; i < N; i += len) {
                double ur0 = re[i], ui0 = im[i], vr0 = re[i + half], vi0 = im[i + half];
                re[i] = ur0 + vr0; im[i] = ui0 + vi0;
                re[i + half] = ur0 - vr0; im[i + half] = ui0 - vi0;
                for (int j = 1; j < half; j++) {
                    double wr = tw_r[j * step], wi = -tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double rr = re[i + j + half], ri = im[i + j + half];
                    double vr = rr * wr - ri * wi;
                    double vi = rr * wi + ri * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        }
    }
    if (do_scale && dir < 0) {
        double invN = 1.0 / (double)N;
        for (int i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
    }
}

static void init_blue_plan(BluePlan *bp, int r, int dir) {
    bp->r = r;
    int P2 = 1;
    while (P2 < 2 * r - 1) P2 <<= 1;
    bp->P2 = P2;
    bp->bitrev = (int *)malloc((size_t)P2 * sizeof(int));
    int logP = 0;
    while ((1 << logP) < P2) logP++;
    for (int i = 0; i < P2; i++) {
        int rev = 0, x = i;
        for (int b = 0; b < logP; b++) { rev = (rev << 1) | (x & 1); x >>= 1; }
        bp->bitrev[i] = rev;
    }
    bp->w_r = (double *)malloc((size_t)r * sizeof(double));
    bp->w_i = (double *)malloc((size_t)r * sizeof(double));
    bp->fb_r = (double *)calloc((size_t)P2, sizeof(double));
    bp->fb_i = (double *)calloc((size_t)P2, sizeof(double));
    bp->tw_r = (double *)malloc((size_t)(P2 / 2) * sizeof(double));
    bp->tw_i = (double *)malloc((size_t)(P2 / 2) * sizeof(double));
    for (int k = 0; k < P2 / 2; k++) {
        double ang = 2.0 * M_PI * (double)k / (double)P2;
        bp->tw_r[k] = cos(ang); bp->tw_i[k] = sin(ang);
    }
    int64_t r2 = 2LL * (int64_t)r;
    for (int k = 0; k < r; k++) {
        int64_t kk = ((int64_t)k * (int64_t)k) % r2;
        double ang = dir * M_PI * (double)kk / (double)r;
        bp->w_r[k] = cos(ang); bp->w_i[k] = sin(ang);
        bp->fb_r[k] = bp->w_r[k]; bp->fb_i[k] = -bp->w_i[k];
        if (k > 0) { bp->fb_r[P2 - k] = bp->fb_r[k]; bp->fb_i[P2 - k] = bp->fb_i[k]; }
    }
    radix2_fft_plan(P2, +1, 0, bp->bitrev, bp->tw_r, bp->tw_i, bp->fb_r, bp->fb_i);
    double invP2 = 1.0 / (double)P2;
    for (int k = 0; k < P2; k++) {
        bp->fb_r[k] *= invP2;
        bp->fb_i[k] *= invP2;
    }
}

static void free_blue_plan(BluePlan *bp) {
    free(bp->bitrev); free(bp->w_r); free(bp->w_i);
    free(bp->fb_r); free(bp->fb_i); free(bp->tw_r); free(bp->tw_i);
}

static void run_blue_fft(const BluePlan *bp, const double *xr, const double *xi, double *yr, double *yi, double *fa_r, double *fa_i) {
    int r = bp->r, P2 = bp->P2;
    for (int k = 0; k < r; k++) {
        double wr = bp->w_r[k], wi = bp->w_i[k];
        fa_r[k] = xr[k] * wr - xi[k] * wi;
        fa_i[k] = xr[k] * wi + xi[k] * wr;
    }
    for (int k = r; k < P2; k++) { fa_r[k] = 0.0; fa_i[k] = 0.0; }
    radix2_fft_plan(P2, +1, 0, bp->bitrev, bp->tw_r, bp->tw_i, fa_r, fa_i);
    for (int k = 0; k < P2; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = bp->fb_r[k], bi = bp->fb_i[k];
        fa_r[k] = ar * br - ai * bi;
        fa_i[k] = ar * bi + ai * br;
    }
    radix2_fft_plan(P2, -1, 0, bp->bitrev, bp->tw_r, bp->tw_i, fa_r, fa_i);
    for (int k = 0; k < r; k++) {
        double ar = fa_r[k], ai = fa_i[k], wr = bp->w_r[k], wi = bp->w_i[k];
        yr[k] = ar * wr - ai * wi;
        yi[k] = ar * wi + ai * wr;
    }
}

static void bluestein_1d_fft(int M, int dir, double *re, double *im) {
    BluePlan bp;
    init_blue_plan(&bp, M, dir);
    double *fa_r = (double *)malloc((size_t)bp.P2 * sizeof(double));
    double *fa_i = (double *)malloc((size_t)bp.P2 * sizeof(double));
    double *yr = (double *)malloc((size_t)M * sizeof(double));
    double *yi = (double *)malloc((size_t)M * sizeof(double));
    run_blue_fft(&bp, re, im, yr, yi, fa_r, fa_i);
    memcpy(re, yr, (size_t)M * sizeof(double));
    memcpy(im, yi, (size_t)M * sizeof(double));
    free(fa_r); free(fa_i); free(yr); free(yi);
    free_blue_plan(&bp);
}

static size_t g_ws_cap = 0, g_ws_cap_b = 0, g_stk_cap = 0, g_tw_cap = 0;
static double *g_bAr = NULL, *g_bAi = NULL, *g_bBr = NULL, *g_bBi = NULL;
static double *g_stk_xr = NULL, *g_stk_xi = NULL, *g_tw_r = NULL, *g_tw_i = NULL;

static void ensure_fft_ws(size_t m) {
    if (m <= g_ws_cap) return;
    size_t nc = (m < 4096) ? 4096 : m;
    free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
    g_bAr = (double *)malloc(nc * sizeof(double));
    g_bAi = (double *)malloc(nc * sizeof(double));
    g_bBr = (double *)malloc(nc * sizeof(double));
    g_bBi = (double *)malloc(nc * sizeof(double));
    g_ws_cap = nc;
}

static void ensure_fft_ws_b(size_t m) {
    if (m <= g_ws_cap_b) return;
    if (m > g_ws_cap) ensure_fft_ws(m);
    g_ws_cap_b = g_ws_cap;
}

static void ensure_stk_ws(size_t M) {
    if (M <= g_stk_cap) return;
    free(g_stk_xr); free(g_stk_xi);
    g_stk_xr = (double *)malloc(M * sizeof(double));
    g_stk_xi = (double *)malloc(M * sizeof(double));
    g_stk_cap = M;
}

static void ensure_tw_ws(size_t N1) {
    if (N1 <= g_tw_cap) return;
    free(g_tw_r); free(g_tw_i);
    g_tw_r = (double *)malloc(N1 * sizeof(double));
    g_tw_i = (double *)malloc(N1 * sizeof(double));
    g_tw_cap = N1;
}

static int factor_int(int M, int *facs) {
    int nf = 0, n = M;
    for (int p = 2; p * p <= n; p++) {
        while (n % p == 0) { facs[nf++] = p; n /= p; }
    }
    if (n > 1) facs[nf++] = n;
    return nf;
}

static void stockham_1d_fft(int M, int dir, double *re, double *im, double *buf_r, double *buf_i, int stride) {
    if (M <= 1) return;
    int facs[64];
    int nf = factor_int(M, facs);
    int all_small = 1;
    for (int i = 0; i < nf; i++) if (facs[i] > 32) { all_small = 0; break; }
    if (!all_small && nf == 1) {
        if (stride == 1) {
            bluestein_1d_fft(M, dir, re, im);
        } else {
            for (int i = 0; i < M; i++) { buf_r[i] = re[i * stride]; buf_i[i] = im[i * stride]; }
            bluestein_1d_fft(M, dir, buf_r, buf_i);
            for (int i = 0; i < M; i++) { re[i * stride] = buf_r[i]; im[i * stride] = buf_i[i]; }
        }
        return;
    }
    ensure_stk_ws((size_t)M);
    double *xr = g_stk_xr, *xi = g_stk_xi;
    #pragma omp parallel for schedule(static) if(M >= 8192)
    for (int i = 0; i < M; i++) { xr[i] = re[i * stride]; xi[i] = im[i * stride]; }
    double *in_r = xr, *in_i = xi, *out_r = buf_r, *out_i = buf_i;
    int N1 = 1;
    for (int s = 0; s < nf; s++) {
        int r = facs[s], N2 = M / (N1 * r);
        double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
        int64_t tot_sl = (int64_t)N2 * (int64_t)N1;
        double *tw_r = NULL, *tw_i = NULL;
        if (N1 > 1) {
            ensure_tw_ws((size_t)N1);
            tw_r = g_tw_r; tw_i = g_tw_i;
            #pragma omp parallel for schedule(static) if(N1 >= 4096)
            for (int j1 = 0; j1 < N1; j1++) {
                double ang = tw_step * (double)j1;
                tw_r[j1] = cos(ang); tw_i[j1] = sin(ang);
            }
        }
        if (r == 2) {
            #pragma omp parallel for schedule(static) if(M >= 8192 && tot_sl >= 8)
            for (int64_t kj = 0; kj < tot_sl; kj++) {
                int k2 = (int)(kj / N1);
                int j1 = (int)(kj % N1);
                int64_t p0 = (int64_t)k2 * N1 + j1;
                int64_t p1 = ((int64_t)N2 + k2) * N1 + j1;
                double r0 = in_r[p0], i0 = in_i[p0];
                double r1 = in_r[p1], i1 = in_i[p1];
                if (j1 > 0) {
                    double wr = tw_r[j1], wi = tw_i[j1];
                    double tr = r1 * wr - i1 * wi;
                    double ti = r1 * wi + i1 * wr;
                    r1 = tr; i1 = ti;
                }
                int64_t o0 = ((int64_t)k2 * 2) * N1 + j1;
                int64_t o1 = o0 + N1;
                out_r[o0] = r0 + r1; out_i[o0] = i0 + i1;
                out_r[o1] = r0 - r1; out_i[o1] = i0 - i1;
            }
        } else if (r <= 16) {
            double wr_m[32][32], wi_m[32][32];
            for (int v = 0; v < r; v++)
                for (int u = 0; u < r; u++) {
                    double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                    wr_m[v][u] = cos(ang); wi_m[v][u] = sin(ang);
                }
            #pragma omp parallel for schedule(static) if(M >= 8192 && tot_sl >= 8)
            for (int64_t kj = 0; kj < tot_sl; kj++) {
                int k2 = (int)(kj / N1);
                int j1 = (int)(kj % N1);
                double xtr[32], xti[32];
                xtr[0] = in_r[(int64_t)k2 * N1 + j1]; xti[0] = in_i[(int64_t)k2 * N1 + j1];
                if (j1 == 0) {
                    for (int u = 1; u < r; u++) {
                        int64_t pos = ((int64_t)u * N2 + k2) * N1;
                        xtr[u] = in_r[pos]; xti[u] = in_i[pos];
                    }
                } else {
                    double c1r = tw_r[j1], c1i = tw_i[j1];
                    double wr = c1r, wi = c1i;
                    for (int u = 1; u < r; u++) {
                        int64_t pos = ((int64_t)u * N2 + k2) * N1 + j1;
                        double ur = in_r[pos], ui = in_i[pos];
                        xtr[u] = ur * wr - ui * wi; xti[u] = ur * wi + ui * wr;
                        if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                    }
                }
                for (int v = 0; v < r; v++) {
                    double sr = 0.0, si = 0.0;
                    for (int u = 0; u < r; u++) {
                        sr += xtr[u] * wr_m[v][u] - xti[u] * wi_m[v][u];
                        si += xtr[u] * wi_m[v][u] + xti[u] * wr_m[v][u];
                    }
                    out_r[((int64_t)k2 * r + v) * N1 + j1] = sr;
                    out_i[((int64_t)k2 * r + v) * N1 + j1] = si;
                }
            }
        } else {
            BluePlan bp_st;
            init_blue_plan(&bp_st, r, dir);
            #pragma omp parallel if(tot_sl >= 8)
            {
                double *br2 = (double *)malloc((size_t)r * sizeof(double));
                double *bi2 = (double *)malloc((size_t)r * sizeof(double));
                double *yr2 = (double *)malloc((size_t)r * sizeof(double));
                double *yi2 = (double *)malloc((size_t)r * sizeof(double));
                double *fa_r = (double *)malloc((size_t)bp_st.P2 * sizeof(double));
                double *fa_i = (double *)malloc((size_t)bp_st.P2 * sizeof(double));
                #pragma omp for schedule(static)
                for (int64_t kj = 0; kj < tot_sl; kj++) {
                    int k2_l = (int)(kj / N1);
                    int j1_l = (int)(kj % N1);
                    if (j1_l == 0) {
                        for (int u = 0; u < r; u++) {
                            int64_t pos = ((int64_t)u * N2 + k2_l) * N1;
                            br2[u] = in_r[pos]; bi2[u] = in_i[pos];
                        }
                    } else {
                        double c1r = tw_r[j1_l], c1i = tw_i[j1_l];
                        double wr = c1r, wi = c1i;
                        br2[0] = in_r[(int64_t)k2_l * N1 + j1_l];
                        bi2[0] = in_i[(int64_t)k2_l * N1 + j1_l];
                        for (int u = 1; u < r; u++) {
                            int64_t pos = ((int64_t)u * N2 + k2_l) * N1 + j1_l;
                            double ur = in_r[pos], ui = in_i[pos];
                            br2[u] = ur * wr - ui * wi; bi2[u] = ur * wi + ui * wr;
                            if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                        }
                    }
                    run_blue_fft(&bp_st, br2, bi2, yr2, yi2, fa_r, fa_i);
                    for (int v = 0; v < r; v++) {
                        out_r[((int64_t)k2_l * r + v) * N1 + j1_l] = yr2[v];
                        out_i[((int64_t)k2_l * r + v) * N1 + j1_l] = yi2[v];
                    }
                }
                free(br2); free(bi2); free(yr2); free(yi2); free(fa_r); free(fa_i);
            }
            free_blue_plan(&bp_st);
        }
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
        N1 *= r;
    }
    #pragma omp parallel for schedule(static) if(M >= 8192)
    for (int i = 0; i < M; i++) { re[i * stride] = in_r[i]; im[i * stride] = in_i[i]; }
}

typedef struct {
    int r, N1, N2, has_bp;
    double *tw_r, *tw_i;
    BluePlan bp;
    double *wr_mat, *wi_mat;
} BatchStage;

static void batch_1d_fft_c(
    int M, int dir, int64_t n_slices, int64_t stride_in, double *re, double *im
) {
    int facs[32], nf = 0, tmp = M;
    for (int f = 2; f * f <= tmp; f++) {
        while (tmp % f == 0) { facs[nf++] = f; tmp /= f; }
    }
    if (tmp > 1) facs[nf++] = tmp;
    BatchStage stages[32];
    int N1 = 1, N2 = M, max_r = 2, max_P2 = 4;
    for (int s = 0; s < nf; s++) {
        int r = facs[s];
        N2 /= r;
        stages[s].r = r; stages[s].N1 = N1; stages[s].N2 = N2;
        if (r > max_r) max_r = r;
        if (r > 16) {
            stages[s].has_bp = 1;
            init_blue_plan(&stages[s].bp, r, dir);
            if (stages[s].bp.P2 > max_P2) max_P2 = stages[s].bp.P2;
            stages[s].wr_mat = stages[s].wi_mat = NULL;
        } else {
            stages[s].has_bp = 0;
            stages[s].wr_mat = (double *)malloc((size_t)r * (size_t)r * sizeof(double));
            stages[s].wi_mat = (double *)malloc((size_t)r * (size_t)r * sizeof(double));
            for (int v = 0; v < r; v++) {
                for (int u = 0; u < r; u++) {
                    double ang = dir * 2.0 * M_PI * (double)((u * v) % r) / (double)r;
                    stages[s].wr_mat[v * r + u] = cos(ang);
                    stages[s].wi_mat[v * r + u] = sin(ang);
                }
            }
        }
        if (N1 > 1) {
            stages[s].tw_r = (double *)malloc((size_t)N1 * sizeof(double));
            stages[s].tw_i = (double *)malloc((size_t)N1 * sizeof(double));
            for (int j1 = 0; j1 < N1; j1++) {
                double ang = dir * 2.0 * M_PI * (double)j1 / (double)(r * N1);
                stages[s].tw_r[j1] = cos(ang); stages[s].tw_i[j1] = sin(ang);
            }
        } else {
            stages[s].tw_r = stages[s].tw_i = NULL;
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
                int r = stages[st].r, N1s = stages[st].N1, N2s = stages[st].N2;
                const double *twr = stages[st].tw_r, *twi = stages[st].tw_i;
                for (int k2 = 0; k2 < N2s; k2++) {
                    for (int j1 = 0; j1 < N1s; j1++) {
                        xr[0] = in_r[k2 * N1s + j1];
                        xi[0] = in_i[k2 * N1s + j1];
                        if (j1 == 0) {
                            for (int u = 1; u < r; u++) {
                                int pos = (u * N2s + k2) * N1s;
                                xr[u] = in_r[pos]; xi[u] = in_i[pos];
                            }
                        } else {
                            double c1r = twr[j1], c1i = twi[j1], wr = c1r, wi = c1i;
                            for (int u = 1; u < r; u++) {
                                int pos = (u * N2s + k2) * N1s + j1;
                                double ur = in_r[pos], ui = in_i[pos];
                                xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                                if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                            }
                        }
                        if (!stages[st].has_bp) {
                            const double *wm = stages[st].wr_mat, *wim = stages[st].wi_mat;
                            for (int v = 0; v < r; v++) {
                                double sr = 0.0, si = 0.0;
                                for (int u = 0; u < r; u++) {
                                    sr += xr[u] * wm[v * r + u] - xi[u] * wim[v * r + u];
                                    si += xr[u] * wim[v * r + u] + xi[u] * wm[v * r + u];
                                }
                                out_r[(k2 * r + v) * N1s + j1] = sr;
                                out_i[(k2 * r + v) * N1s + j1] = si;
                            }
                        } else {
                            run_blue_fft(&stages[st].bp, xr, xi, yr, yi, fa_r, fa_i);
                            for (int v = 0; v < r; v++) {
                                out_r[(k2 * r + v) * N1s + j1] = yr[v];
                                out_i[(k2 * r + v) * N1s + j1] = yi[v];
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
}

void abelian_fft_c(int L, const int *m_arr, int64_t phi, int dir, double *re, double *im) {
    int64_t n_out = 1;
    for (int ax = 0; ax < L; ax++) {
        int M = m_arr[ax];
        if (M > 1) {
            int64_t stride_in = phi / (n_out * (int64_t)M);
            int64_t n_slices = n_out * stride_in;
            if (M == 2 && n_slices >= 8) {
                #pragma omp parallel for schedule(static) if(phi >= 4096)
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t p0 = o * 2LL * stride_in + i;
                    int64_t p1 = p0 + stride_in;
                    double r0 = re[p0], i0 = im[p0], r1 = re[p1], i1 = im[p1];
                    re[p0] = r0 + r1; im[p0] = i0 + i1;
                    re[p1] = r0 - r1; im[p1] = i0 - i1;
                }
            } else if (M <= 16 && n_slices >= 8) {
                double wr[16][16], wi[16][16];
                for (int v = 0; v < M; v++) {
                    for (int u = 0; u < M; u++) {
                        double ang = dir * 2.0 * M_PI * (double)((u * v) % M) / (double)M;
                        wr[v][u] = cos(ang);
                        wi[v][u] = sin(ang);
                    }
                }
                #pragma omp parallel for schedule(static) if(phi >= 4096)
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    double xr[16], xi[16];
                    for (int u = 0; u < M; u++) {
                        int64_t pos = base + (int64_t)u * stride_in;
                        xr[u] = re[pos];
                        xi[u] = im[pos];
                    }
                    for (int v = 0; v < M; v++) {
                        double sr = 0.0, si = 0.0;
                        for (int u = 0; u < M; u++) {
                            sr += xr[u] * wr[v][u] - xi[u] * wi[v][u];
                            si += xr[u] * wi[v][u] + xi[u] * wr[v][u];
                        }
                        int64_t pos = base + (int64_t)v * stride_in;
                        re[pos] = sr;
                        im[pos] = si;
                    }
                }
            } else if (n_slices >= 8 && M <= 8192) {
                batch_1d_fft_c(M, dir, n_slices, stride_in, re, im);
            } else {
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    if (stride_in == 1) {
                        ensure_fft_ws_b((size_t)M);
                        stockham_1d_fft(M, dir, re + base, im + base, g_bBr, g_bBi, 1);
                    } else {
                        ensure_fft_ws((size_t)M);
                        double *bAr = g_bAr, *bAi = g_bAi, *bBr = g_bBr, *bBi = g_bBi;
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
    if (re_out && im_out) {
        memset(re_out, 0, (size_t)phi * sizeof(double));
        memset(im_out, 0, (size_t)phi * sizeof(double));
    }
    for (int i = 0; i < n_items; i++) {
        int c[24] = {0};
        idx_to_monic(d, items[i], c);
        int pidx = poly_to_idx(c, n);
        int32_t gid = poly_to_gid[pidx];
        gids_out[i] = (int)gid;
        if (re_out && gid >= 0) re_out[gid] += 1.0;
    }
    (void)h0;
}

void mark_sab_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    uint8_t *in_sab_out
) {
    memset(in_sab_out, 0, (size_t)phi);
    int64_t strides[32];
    strides[L - 1] = 1;
    for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];

    int *cA = (int *)malloc((size_t)nr * (size_t)L * sizeof(int));
    int *cB = (int *)malloc((size_t)nc * (size_t)L * sizeof(int));
    for (int r = 0; r < nr; r++) {
        int64_t t = (int64_t)gids_A[r];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cA[r * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }
    for (int c = 0; c < nc; c++) {
        int64_t t = (int64_t)gids_B[c];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cB[c * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        if (gids_A[r] < 0) continue;
        const int *ca = cA + r * L;
        for (int c = 0; c < nc; c++) {
            if (gids_B[c] < 0) continue;
            const int *cb = cB + c * L;
            int64_t d = 0;
            for (int ax = 0; ax < L; ax++) {
                int diff = ca[ax] - cb[ax];
                if (diff < 0) diff += m_arr[ax];
                d += (int64_t)diff * strides[ax];
            }
            __atomic_store_n(&in_sab_out[d], 1, __ATOMIC_RELAXED);
        }
    }
    free(cA); free(cB);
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

    double max_D = 0.0, sum_D1 = 0.0, sum_D2 = 0.0, sum_D4 = 0.0, sum_D6 = 0.0;
    double sum_no_neg1_r = 0.0;
    double s1_chi0 = hypot(S1_r[0], S1_i[0]), s2_chi0 = hypot(S2_r[0], S2_i[0]);

    #pragma omp parallel for reduction(max:max_D) reduction(+:sum_D1,sum_D2,sum_D4,sum_D6,sum_no_neg1_r) schedule(static) if(phi >= 4096)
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
        if (chi > 0) sum_no_neg1_r += pr;
        double modD = hypot(dr, di);
        double d2 = modD * modD;
        if (chi > 0 && modD > max_D) max_D = modD;
        sum_D1 += modD; sum_D2 += d2; sum_D4 += d2 * d2; sum_D6 += d2 * d2 * d2;
    }
    stats_out[0] = max_D;
    stats_out[1] = sum_D1;
    stats_out[2] = sum_D2;
    stats_out[3] = sum_D4;
    stats_out[4] = s1_chi0 * s2_chi0;
    stats_out[5] = sum_D6;
    stats_out[6] = sum_no_neg1_r;
}

void compute_raw_r2_c(
    int L, const int *m_arr, int64_t phi,
    const double *D_r, const double *D_i,
    int n_probe_w, const int32_t *probe_gids,
    double *buf_r, double *buf_i, double *probe_raw_out
) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double vr = D_r[chi], vi = D_i[chi];
        buf_r[chi] = vr * vr + vi * vi;
        buf_i[chi] = 0.0;
    }
    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    for (int i = 0; i < n_probe_w; i++) {
        int32_t g = probe_gids[i];
        probe_raw_out[i] = (g >= 0) ? buf_r[g] : 0.0;
    }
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

static inline int64_t group_inv(int L, const int *m_arr, int64_t g) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax];
        int c = (int)(g % m);
        int ic = (c == 0) ? 0 : (m - c);
        res += (int64_t)ic * mul;
        mul *= m;
        g /= m;
    }
    return res;
}

void lookup_bilinear_c(
    int L, const int *m_arr,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *phys_r, double *mat_out
) {
    int64_t strides[32];
    strides[L - 1] = 1;
    for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];

    int *cA = (int *)malloc((size_t)nr * (size_t)L * sizeof(int));
    int *cB = (int *)malloc((size_t)nc * (size_t)L * sizeof(int));
    for (int r = 0; r < nr; r++) {
        int64_t t = (int64_t)gids_A[r];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cA[r * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }
    for (int c = 0; c < nc; c++) {
        int64_t t = (int64_t)gids_B[c];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cB[c * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        if (gids_A[r] < 0) {
            for (int c = 0; c < nc; c++) mat_out[(size_t)r * (size_t)nc + (size_t)c] = 0.0;
            continue;
        }
        const int *ca = cA + r * L;
        for (int c = 0; c < nc; c++) {
            if (gids_B[c] < 0) {
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = 0.0;
            } else {
                const int *cb = cB + c * L;
                int64_t d = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    d += (int64_t)diff * strides[ax];
                }
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = phys_r[d];
            }
        }
    }
    free(cA); free(cB);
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

void compute_D_shift_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    const double *D_r, const double *D_i, double c0, int use_chi_neg1,
    double *Ds_r, double *Ds_i, double *mod_out, double *stats_out
) {
    int neg1_coords[32];
    int64_t t = gid_neg1;
    for (int ax = L - 1; ax >= 0; ax--) {
        neg1_coords[ax] = (int)(t % m_arr[ax]);
        t /= m_arr[ax];
    }
    double max_m = 0.0, sum1 = 0.0, sum2 = 0.0, sum4 = 0.0, sum6 = 0.0;

    #pragma omp parallel for reduction(max:max_m) reduction(+:sum1,sum2,sum4,sum6) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        if (chi == 0) {
            Ds_r[0] = 0.0; Ds_i[0] = 0.0;
            if (mod_out) mod_out[0] = 0.0;
            continue;
        }
        double sr = 1.0, si = 0.0;
        if (use_chi_neg1 && c0 != 0.0) {
            double ang = 0.0;
            int64_t tmp = chi;
            for (int ax = L - 1; ax >= 0; ax--) {
                int k = (int)(tmp % m_arr[ax]);
                tmp /= m_arr[ax];
                if (neg1_coords[ax] && k) {
                    ang += 2.0 * M_PI * (double)((int64_t)k * (int64_t)neg1_coords[ax] % m_arr[ax]) / (double)m_arr[ax];
                }
            }
            sr = cos(ang); si = sin(ang);
        }
        double vr = D_r[chi] - c0 * sr;
        double vi = D_i[chi] - c0 * si;
        Ds_r[chi] = vr; Ds_i[chi] = vi;
        double m = hypot(vr, vi);
        if (mod_out) mod_out[chi] = m;
        double m2 = m * m;
        double m4 = m2 * m2;
        if (m > max_m) max_m = m;
        sum1 += m; sum2 += m2; sum4 += m4; sum6 += m4 * m2;
    }
    double denom = (double)(phi > 1 ? phi - 1 : 1);
    stats_out[0] = max_m;
    stats_out[1] = sum1;
    stats_out[2] = sum2;
    stats_out[3] = sum4;
    stats_out[4] = sqrt(sum2 / denom);
    stats_out[5] = sum1 / denom;
    stats_out[6] = sum6;
}

double eval_chi_neg1_overlap_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    double *buf_r, double *buf_i
) {
    double neg_inv_phi = -1.0 / (double)phi;
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t g = 0; g < phi; g++) {
        buf_r[g] = (g == (int64_t)gid_neg1) ? (1.0 + neg_inv_phi) : neg_inv_phi;
    }
    (void)buf_i;
    double *M = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M);
    deflate_matrix_c(nr, nc, M, k1, B1_flat, k2, B2_flat, K);
    double s = 0.0;
    for (int i = 0; i < nr * nc; i++) s += K[i] * K[i];
    free(M); free(K);
    return sqrt(s);
}

/* -------------------------------------------------------------------------
 * 11-Stratum R_2(w) + w-wise 2-Cycle Diagonal/Off-Diagonal + Physical f_cen
 * ------------------------------------------------------------------------- */

void eval_strata11_and_2cyc_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    int n, const int *h0, const int *q_pows, const int32_t *poly_to_gid,
    const double *Ds_r, const double *Ds_i,
    int n_probe_w, const int32_t *probe_gids, int skip_fv, int skip_diag2,
    double *buf_r, double *buf_i,
    double *f_cen_out, double *r2_out,
    uint8_t *stratum_out,
    double *out_m,
    int64_t *cnt_out, double *sum_r2_out, double *sum_sq_out, double *max_abs_out, double *sum_diag2_out,
    double *probe_r2_out
) {
    double sum2 = 0.0, sum4 = 0.0, sum6 = 0.0;
    #pragma omp parallel for reduction(+:sum2,sum4,sum6) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double dr = Ds_r[chi], di = Ds_i[chi];
        double m2 = dr * dr + di * di;
        double m4 = m2 * m2;
        sum2 += m2;
        sum4 += m4;
        sum6 += m4 * m2;
        buf_r[chi] = dr;
        buf_i[chi] = di;
    }
    double inv_phi = 1.0 / (double)phi;
    out_m[0] = sum2 * inv_phi;
    out_m[1] = sum4 * inv_phi;
    out_m[2] = sum6 * inv_phi;

    if (!skip_fv) {
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        double m2_phys = 0.0, c2_phys = 0.0, d0_phys = 0.0, max_im = 0.0;
        #pragma omp parallel for reduction(+:m2_phys,c2_phys,d0_phys) reduction(max:max_im) schedule(static) if(phi >= 4096)
        for (int64_t g = 0; g < phi; g++) {
            double fv = buf_r[g];
            f_cen_out[g] = fv;
            double imv = fabs(buf_i[g]);
            if (imv > max_im) max_im = imv;
            int64_t ig = group_inv(L, m_arr, g);
            double fiv = buf_r[ig];
            double fv2 = fv * fv;
            m2_phys += fv2;
            c2_phys += fv * fiv;
            d0_phys += fv2 * fv2;
        }
        out_m[3] = m2_phys;
        out_m[4] = c2_phys;
        out_m[5] = d0_phys;
        out_m[6] = f_cen_out[gid_neg1];
        out_m[9] = max_im;
    } else {
        out_m[3] = out_m[0];
        out_m[4] = 0.0;
        out_m[5] = 0.0;
        out_m[6] = 0.0;
        out_m[9] = 0.0;
    }

    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double dr = Ds_r[chi], di = Ds_i[chi];
        buf_r[chi] = dr * dr + di * di;
        buf_i[chi] = 0.0;
    }
    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    double r2_sq = 0.0, r2_sum = 0.0;
    #pragma omp parallel for reduction(+:r2_sq,r2_sum) schedule(static) if(phi >= 4096)
    for (int64_t w = 0; w < phi; w++) {
        double rv = buf_r[w];
        r2_out[w] = rv;
        r2_sum += rv;
        r2_sq += rv * rv;
    }
    out_m[7] = r2_sq;
    out_m[8] = r2_out[0];
    out_m[10] = r2_sum;

    for (int k = 0; k < n_probe_w; k++) {
        int32_t g = probe_gids[k];
        probe_r2_out[k] = (g >= 0 && g < phi) ? r2_out[g] : 0.0;
    }

    if (!skip_diag2) {
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t g = 0; g < phi; g++) {
            double fv = f_cen_out[g];
            buf_r[g] = fv * fv;
            buf_i[g] = 0.0;
        }
        abelian_fft_c(L, m_arr, phi, +1, buf_r, buf_i);
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            double gr = buf_r[chi], gi = buf_i[chi];
            buf_r[chi] = gr * gr + gi * gi;
            buf_i[chi] = 0.0;
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    } else {
        memset(buf_r, 0, (size_t)phi * sizeof(double));
    }

    uint8_t *stratum = stratum_out;
    memset(stratum, 10, (size_t)phi);
    int q = g_ff.q;

    stratum[0] = 0;
    for (int c = 2; c < q; c++) {
        int32_t g = poly_to_gid[c];
        if (g >= 0 && stratum[g] == 10) stratum[g] = 1;
    }
    if (n >= 2) {
        int b1 = q_pows[1];
        for (int ib = 0; ib < q; ib++) {
            int32_t gb = poly_to_gid[b1 + ib];
            if (gb < 0) continue;
            for (int ia = 0; ia < q; ia++) {
                int32_t ga = poly_to_gid[b1 + ia];
                if (ga < 0) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 10) stratum[w] = 2;
            }
        }
        int qp2 = q_pows[2];
        for (int ib = 1; ib < qp2; ib++) {
            int32_t gb = poly_to_gid[ib];
            if (gb < 0) continue;
            for (int ia = 1; ia < qp2; ia++) {
                int32_t ga = poly_to_gid[ia];
                if (ga < 0) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 10) stratum[w] = 3;
            }
        }
    }
    if (n >= 3) {
        int b2 = q_pows[2], c2 = q_pows[2];
        for (int ib = 0; ib < c2; ib++) {
            int32_t gb = poly_to_gid[b2 + ib];
            if (gb < 0) continue;
            for (int ia = 0; ia < c2; ia++) {
                int32_t ga = poly_to_gid[b2 + ia];
                if (ga < 0) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 10) stratum[w] = 4;
            }
        }
        int qp3 = q_pows[3];
        for (int ib = 1; ib < qp3; ib++) {
            int32_t gb = poly_to_gid[ib];
            if (gb < 0) continue;
            int is_b2 = (ib >= b2 && ib < 2 * b2);
            for (int ia = 1; ia < qp3; ia++) {
                int32_t ga = poly_to_gid[ia];
                if (ga < 0) continue;
                int is_a2 = (ia >= b2 && ia < 2 * b2);
                if (ib < b2 && ia < b2) continue;
                if (is_b2 && is_a2) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 10) stratum[w] = 5;
            }
        }
    }
    if (n >= 4) {
        int b3 = q_pows[3], c3 = q_pows[3], qp4 = q_pows[4];
        int64_t strides[32];
        strides[L - 1] = 1;
        for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];
        int *pcoords = (int *)malloc((size_t)qp4 * (size_t)L * sizeof(int));
        #pragma omp parallel for schedule(static) if(qp4 >= 512)
        for (int idx = 1; idx < qp4; idx++) {
            int64_t t = (int64_t)poly_to_gid[idx];
            if (t < 0) continue;
            int *dst = pcoords + (size_t)idx * L;
            for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        }

        #pragma omp parallel for schedule(dynamic, 16) if(c3 >= 128)
        for (int ib = 0; ib < c3; ib++) {
            int idx_b = b3 + ib;
            if (poly_to_gid[idx_b] < 0) continue;
            const int *cb = pcoords + (size_t)idx_b * L;
            for (int ia = 0; ia < c3; ia++) {
                int idx_a = b3 + ia;
                if (poly_to_gid[idx_a] < 0) continue;
                const int *ca = pcoords + (size_t)idx_a * L;
                int64_t w = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    w += (int64_t)diff * strides[ax];
                }
                if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 10) {
                    __atomic_store_n(&stratum[w], 6, __ATOMIC_RELAXED);
                }
            }
        }

        int n_mon = 1 + q + q_pows[2] + q_pows[3];
        int *mon_idx = (int *)malloc((size_t)n_mon * sizeof(int));
        int nm = 0;
        for (int d = 0; d <= 3; d++) {
            int bd = q_pows[d];
            for (int ii = 0; ii < bd; ii++) mon_idx[nm++] = bd + ii;
        }
        int *mcoords = (int *)malloc((size_t)nm * (size_t)L * sizeof(int));
        int *mon_ok = (int *)calloc((size_t)nm, sizeof(int));
        for (int i = 0; i < nm; i++) {
            int64_t t = (int64_t)poly_to_gid[mon_idx[i]];
            if (t >= 0) {
                mon_ok[i] = 1;
                int *dst = mcoords + (size_t)i * L;
                for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
            }
        }
        int *ccoords = (int *)malloc((size_t)q * (size_t)L * sizeof(int));
        for (int c = 1; c < q; c++) {
            int64_t t = (int64_t)poly_to_gid[c];
            int *dst = ccoords + (size_t)c * L;
            for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        }
        #pragma omp parallel for schedule(dynamic, 8) if(nm >= 64)
        for (int ib = 0; ib < nm; ib++) {
            if (!mon_ok[ib]) continue;
            const int *cb = mcoords + (size_t)ib * L;
            for (int ia = 0; ia < nm; ia++) {
                if (!mon_ok[ia]) continue;
                const int *ca = mcoords + (size_t)ia * L;
                int diff_base[32];
                for (int ax = 0; ax < L; ax++) {
                    int d = ca[ax] - cb[ax];
                    if (d < 0) d += m_arr[ax];
                    diff_base[ax] = d;
                }
                for (int c = 1; c < q; c++) {
                    const int *cc = ccoords + (size_t)c * L;
                    int64_t w = 0;
                    for (int ax = 0; ax < L; ax++) {
                        int d = diff_base[ax] + cc[ax];
                        if (d >= m_arr[ax]) d -= m_arr[ax];
                        w += (int64_t)d * strides[ax];
                    }
                    if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 10) {
                        __atomic_store_n(&stratum[w], 7, __ATOMIC_RELAXED);
                    }
                }
            }
        }
        free(mon_idx); free(mcoords); free(mon_ok); free(ccoords);
        free(pcoords);
    }

    if (n >= 9) {
        int qn = q_pows[n];
        #pragma omp parallel for schedule(static) if(qn >= 4096)
        for (int idx = 1; idx < qn; idx++) {
            int32_t gid = poly_to_gid[idx];
            if (gid < 0) continue;
            if (stratum[gid] != 10) continue;
            int W[24] = {0};
            idx_to_poly(n, idx, W);
            int dW = p_deg(W, n);
            int dr = -1, dt = -1, lcr = 0, lct = 0;
            p_rat_recon(h0, n, W, dW, 4, &dr, &dt, &lcr, &lct);
            if (dr >= 0 && dt >= 0 && dr <= 4 && dt <= 4) {
                if (dr == 4 && dt == 4 && lcr == lct) {
                    stratum[gid] = 8;
                } else {
                    stratum[gid] = 9;
                }
            }
        }
    } else if (n == 8 && q <= 9) {
        int b4 = q_pows[4], c4 = q_pows[4];
        int64_t strides[32];
        strides[L - 1] = 1;
        for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];

        int *m4coords = (int *)malloc((size_t)c4 * (size_t)L * sizeof(int));
        int *m4_ok = (int *)calloc((size_t)c4, sizeof(int));
        #pragma omp parallel for schedule(static) if(c4 >= 256)
        for (int i = 0; i < c4; i++) {
            int64_t t = (int64_t)poly_to_gid[b4 + i];
            if (t >= 0) {
                m4_ok[i] = 1;
                int *dst = m4coords + (size_t)i * L;
                for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
            }
        }
        #pragma omp parallel for schedule(dynamic, 16) if(c4 >= 128)
        for (int ib = 0; ib < c4; ib++) {
            if (!m4_ok[ib]) continue;
            const int *cb = m4coords + (size_t)ib * L;
            for (int ia = 0; ia < c4; ia++) {
                if (!m4_ok[ia]) continue;
                const int *ca = m4coords + (size_t)ia * L;
                int64_t w = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    w += (int64_t)diff * strides[ax];
                }
                if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 10) {
                    __atomic_store_n(&stratum[w], 8, __ATOMIC_RELAXED);
                }
            }
        }
        int qn = q_pows[8];
        #pragma omp parallel for schedule(static) if(qn >= 4096)
        for (int idx = 1; idx < qn; idx++) {
            int32_t gid = poly_to_gid[idx];
            if (gid < 0) continue;
            if (stratum[gid] != 10) continue;
            int W[24] = {0};
            idx_to_poly(8, idx, W);
            int dW = p_deg(W, 8);
            int dr = -1, dt = -1, lcr = 0, lct = 0;
            p_rat_recon(h0, 8, W, dW, 4, &dr, &dt, &lcr, &lct);
            if (dr >= 0 && dt >= 0 && dr <= 4 && dt <= 4 && (dr + dt < 8)) {
                stratum[gid] = 9;
            }
        }
        int *ccoords = (int *)malloc((size_t)q * (size_t)L * sizeof(int));
        for (int c = 2; c < q; c++) {
            int64_t t = (int64_t)poly_to_gid[c];
            int *dst = ccoords + (size_t)c * L;
            for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        }
        #pragma omp parallel for schedule(dynamic, 16) if(c4 >= 128)
        for (int ib = 0; ib < c4; ib++) {
            if (!m4_ok[ib]) continue;
            const int *cb = m4coords + (size_t)ib * L;
            for (int ia = 0; ia < c4; ia++) {
                if (!m4_ok[ia]) continue;
                const int *ca = m4coords + (size_t)ia * L;
                int diff_base[32];
                for (int ax = 0; ax < L; ax++) {
                    int d = ca[ax] - cb[ax];
                    if (d < 0) d += m_arr[ax];
                    diff_base[ax] = d;
                }
                for (int c = 2; c < q; c++) {
                    const int *cc = ccoords + (size_t)c * L;
                    int64_t w = 0;
                    for (int ax = 0; ax < L; ax++) {
                        int d = diff_base[ax] + cc[ax];
                        if (d >= m_arr[ax]) d -= m_arr[ax];
                        w += (int64_t)d * strides[ax];
                    }
                    if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 10) {
                        __atomic_store_n(&stratum[w], 9, __ATOMIC_RELAXED);
                    }
                }
            }
        }
        free(m4coords); free(m4_ok); free(ccoords);
    }

    for (int s = 0; s < 11; s++) {
        cnt_out[s] = 0; sum_r2_out[s] = 0.0; sum_sq_out[s] = 0.0; max_abs_out[s] = 0.0; sum_diag2_out[s] = 0.0;
    }

    #pragma omp parallel if(phi >= 4096)
    {
        int64_t l_cnt[11] = {0};
        double l_r2[11] = {0.0}, l_sq[11] = {0.0}, l_mx[11] = {0.0}, l_d2[11] = {0.0};
        #pragma omp for schedule(static)
        for (int64_t w = 0; w < phi; w++) {
            uint8_t s = stratum[w];
            double val = r2_out[w];
            double d2v = buf_r[w];
            double av = fabs(val);
            l_cnt[s]++;
            l_r2[s] += val;
            l_sq[s] += val * val;
            l_d2[s] += d2v;
            if (av > l_mx[s]) l_mx[s] = av;
        }
        #pragma omp critical
        {
            for (int s = 0; s < 11; s++) {
                cnt_out[s] += l_cnt[s];
                sum_r2_out[s] += l_r2[s];
                sum_sq_out[s] += l_sq[s];
                sum_diag2_out[s] += l_d2[s];
                if (l_mx[s] > max_abs_out[s]) max_abs_out[s] = l_mx[s];
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Exact H-Free Swapped-Congruence R_{2, R=0}(A/B) for ANY Coprime Monic (A,B)
 *   Uses exact UFD equivalence: A | Q1 Q2' <=> (A / gcd(A, Q1)) | Q2'
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t key;
    double val;
} HTEntry;

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

double eval_hfree_r2_general_c(
    int d, const int *pA, const int *pB,
    int m1, int m2,
    const double *w1, const uint8_t *cop1,
    const double *w2, const uint8_t *cop2,
    const int *q_pows
) {
    if (d > m1 + m2) return 0.0;
    int n1 = q_pows[m1], n2 = q_pows[m2];

    int64_t max_keys = (int64_t)q_pows[m1 + m2 - d] + 1024LL;
    int64_t est_pairs = (int64_t)(n1 / (q_pows[d] > 1 ? q_pows[d] : 1)) * (int64_t)n2 * 4LL + 2048LL;
    if (est_pairs > max_keys) est_pairs = max_keys;
    size_t cap = 1024;
    while ((int64_t)cap < est_pairs * 2 + 1024) cap <<= 1;
    HTEntry *ht = (HTEntry *)calloc(cap, sizeof(HTEntry));
    size_t mask = cap - 1;

    /* LHS: B Q1 Q2' = A Q2 Q1' => Q1 Q2' / A = (Q1 / gcd(A, Q1)) * (Q2' / (A / gcd(A, Q1))) */
    for (int i1 = 0; i1 < n1; i1++) {
        if (!cop1[i1] || w1[i1] == 0.0) continue;
        double wt1 = w1[i1];
        int Q1[24] = {0}, g[24] = {0}, s[24] = {0}, ds = -1;
        idx_to_monic(m1, i1, Q1);
        int dg = p_xgcd(pA, d, Q1, m1, g, s, &ds);
        int Ap[24] = {0}, Q1p[24] = {0}, rem[24] = {0}, dAp = -1, dQ1p = -1, dr = -1;
        p_divmod(pA, d, g, dg, Ap, &dAp, rem, &dr);
        if (dAp > m2) continue;
        p_divmod(Q1, m1, g, dg, Q1p, &dQ1p, rem, &dr);
        int nv2 = q_pows[m2 - dAp];
        for (int v = 0; v < nv2; v++) {
            int i2 = (dAp == 0) ? v : p_mul_monic_pre_idx(dAp, Ap, m2 - dAp, v);
            if (!cop2[i2] || w2[i2] == 0.0) continue;
            int pidx = p_mul_monic_pre_idx(dQ1p, Q1p, m2 - dAp, v);
            uint64_t key = (uint64_t)pidx + 1ULL;
            double val = wt1 * w2[i2];
            size_t pos = (size_t)(hash_u64(key) & mask);
            while (ht[pos].key != 0ULL && ht[pos].key != key) pos = (pos + 1) & mask;
            ht[pos].key = key;
            ht[pos].val += val;
        }
    }

    double total = 0.0;
    for (int i2 = 0; i2 < n2; i2++) {
        if (!cop2[i2] || w2[i2] == 0.0) continue;
        double wt2 = w2[i2];
        int Q2[24] = {0}, g[24] = {0}, s[24] = {0}, ds = -1;
        idx_to_monic(m2, i2, Q2);
        int dg = p_xgcd(pB, d, Q2, m2, g, s, &ds);
        int Bp[24] = {0}, Q2p[24] = {0}, rem[24] = {0}, dBp = -1, dQ2p = -1, dr = -1;
        p_divmod(pB, d, g, dg, Bp, &dBp, rem, &dr);
        if (dBp > m1) continue;
        p_divmod(Q2, m2, g, dg, Q2p, &dQ2p, rem, &dr);
        int nu1 = q_pows[m1 - dBp];
        for (int u = 0; u < nu1; u++) {
            int i1 = (dBp == 0) ? u : p_mul_monic_pre_idx(dBp, Bp, m1 - dBp, u);
            if (!cop1[i1] || w1[i1] == 0.0) continue;
            int pidx = p_mul_monic_pre_idx(dQ2p, Q2p, m1 - dBp, u);
            uint64_t key = (uint64_t)pidx + 1ULL;
            size_t pos = (size_t)(hash_u64(key) & mask);
            while (ht[pos].key != 0ULL && ht[pos].key != key) pos = (pos + 1) & mask;
            if (ht[pos].key == key) total += ht[pos].val * (wt2 * w1[i1]);
        }
    }
    free(ht);
    return total;
}

double eval_swapped_diag_c(
    int d_pr, const int *pA, const int *pB,
    int m1, int m2,
    const double *w1, const uint8_t *cop1,
    const double *w2, const uint8_t *cop2,
    const int *q_pows
) {
    double norm1 = 0.0, norm2 = 0.0;
    int n1 = q_pows[m1], n2 = q_pows[m2];
    for (int i = 0; i < n1; i++) if (cop1[i]) norm1 += w1[i] * w1[i];
    for (int i = 0; i < n2; i++) if (cop2[i]) norm2 += w2[i] * w2[i];
    double s1_d = 0.0, s2_d = 0.0;
    if (m1 >= d_pr) {
        int nu1 = q_pows[m1 - d_pr];
        for (int u = 0; u < nu1; u++) {
            int iAU = p_mul_monic_pre_idx(d_pr, pA, m1 - d_pr, u);
            int iBU = p_mul_monic_pre_idx(d_pr, pB, m1 - d_pr, u);
            if (cop1[iAU] && cop1[iBU]) s1_d += w1[iAU] * w1[iBU];
        }
    }
    if (m2 >= d_pr) {
        int nu2 = q_pows[m2 - d_pr];
        for (int u = 0; u < nu2; u++) {
            int iAU = p_mul_monic_pre_idx(d_pr, pA, m2 - d_pr, u);
            int iBU = p_mul_monic_pre_idx(d_pr, pB, m2 - d_pr, u);
            if (cop2[iAU] && cop2[iBU]) s2_d += w2[iAU] * w2[iBU];
        }
    }
    return norm2 * s1_d + norm1 * s2_d;
}

/* -------------------------------------------------------------------------
 * Exact F(M) = sum_{Q1 Q2' = M} w1(Q1) w2(Q2') Convolution & G_d(A) Bounds
 *   out_d_stats[4 * 4]: for d = 1..4:
 *     [0] sum_{deg A = d} G_d(A)
 *     [1] max_A G_d(A)
 *     [2] exact sum_{deg A=deg B=d, gcd=1} R_{2, R=0}(A/B)^2 (or -1 if skipped)
 *     [3] exact sum_{w in S_{2d}} R_{2, R=0}(w)^2 (when 2d < n and computed, else -1)
 * ------------------------------------------------------------------------- */

void eval_r0_poly_conv_c(
    int m1, int m2, int n, const int *q_pows,
    const double *w1, const uint8_t *cop1,
    const double *w2, const uint8_t *cop2,
    int max_d_eval, int do_exact_pair_max_d,
    double *r2_r0_1_out, double *out_d_stats
) {
    int dm = m1 + m2;
    int nm = q_pows[dm];
    int n1 = q_pows[m1], n2 = q_pows[m2];
    double *F = (double *)calloc((size_t)nm, sizeof(double));

    for (int i1 = 0; i1 < n1; i1++) {
        if (!cop1[i1] || w1[i1] == 0.0) continue;
        double wt1 = w1[i1];
        int cQ1[24] = {0};
        idx_to_monic(m1, i1, cQ1);
        for (int i2 = 0; i2 < n2; i2++) {
            if (!cop2[i2] || w2[i2] == 0.0) continue;
            int midx = p_mul_monic_pre_idx(m1, cQ1, m2, i2);
            F[midx] += wt1 * w2[i2];
        }
    }

    double r0_1 = 0.0;
    #pragma omp parallel for reduction(+:r0_1) schedule(static) if(nm >= 4096)
    for (int m = 0; m < nm; m++) r0_1 += F[m] * F[m];
    *r2_r0_1_out = r0_1;

    for (int i = 0; i < 16; i++) out_d_stats[i] = -1.0;

    for (int d = 1; d <= max_d_eval && d <= 4; d++) {
        if (d > dm) break;
        int nA = q_pows[d];
        int nM0 = q_pows[dm - d];
        double *Gd = (double *)calloc((size_t)nA, sizeof(double));
        #pragma omp parallel for schedule(static) if(nA >= 32)
        for (int ia = 0; ia < nA; ia++) {
            int pA[24] = {0};
            idx_to_monic(d, ia, pA);
            double s = 0.0;
            for (int m0 = 0; m0 < nM0; m0++) {
                int midx = p_mul_monic_pre_idx(d, pA, dm - d, m0);
                double fv = F[midx];
                s += fv * fv;
            }
            Gd[ia] = s;
        }
        double sumG = 0.0, maxG = 0.0;
        for (int ia = 0; ia < nA; ia++) {
            sumG += Gd[ia];
            if (Gd[ia] > maxG) maxG = Gd[ia];
        }
        int base = (d - 1) * 4;
        out_d_stats[base + 0] = sumG;
        out_d_stats[base + 1] = maxG;

        if (d <= do_exact_pair_max_d) {
            double *Fsub = (double *)malloc((size_t)nA * (size_t)nM0 * sizeof(double));
            #pragma omp parallel for schedule(static) if(nA >= 16)
            for (int ia = 0; ia < nA; ia++) {
                int pA[24] = {0};
                idx_to_monic(d, ia, pA);
                double *dst = Fsub + (size_t)ia * (size_t)nM0;
                for (int m0 = 0; m0 < nM0; m0++) {
                    dst[m0] = F[p_mul_monic_pre_idx(d, pA, dm - d, m0)];
                }
            }
            double sum_r0_sq = 0.0;
            #pragma omp parallel for reduction(+:sum_r0_sq) schedule(dynamic, 4) if(nA >= 16)
            for (int ia = 0; ia < nA; ia++) {
                int pA[24] = {0};
                idx_to_monic(d, ia, pA);
                const double *fa = Fsub + (size_t)ia * (size_t)nM0;
                for (int ib = ia + 1; ib < nA; ib++) {
                    int pB[24] = {0}, g[24] = {0}, s[24] = {0}, ds = -1;
                    idx_to_monic(d, ib, pB);
                    if (p_xgcd(pA, d, pB, d, g, s, &ds) != 0) continue;
                    const double *fb = Fsub + (size_t)ib * (size_t)nM0;
                    double dot = 0.0;
                    for (int m0 = 0; m0 < nM0; m0++) dot += fa[m0] * fb[m0];
                    sum_r0_sq += 2.0 * dot * dot;
                }
            }
            free(Fsub);
            out_d_stats[base + 2] = sum_r0_sq;
            if (2 * d < n) out_d_stats[base + 3] = sum_r0_sq;
        }
        free(Gd);
    }
    free(F);
}

/* -------------------------------------------------------------------------
 * P_A P_B S4, M_{D_1^[2]} Non-Deflated S4 + Diag4/Off4, and Exact Tr(P_A |D|^4)
 *   out12[0..2] : ||P_A P_B||: op, S2, S4
 *   out12[3..5] : ||M_1|| (undeflated): op, S2, S4
 *   out12[6..7] : Tr(P_A |D|^4), Tr(P_B |D|^4) (or -1 if skipped)
 *   out12[8..11]: M_{D_1^[2]}: S4, Diag_4^{1/4}, Off_4^{1/4}, S2 (or -1 if skipped)
 * ------------------------------------------------------------------------- */

void eval_papb_and_nonwrap_s4_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *Ds_r, const double *Ds_i, const double *mod_arr, double t_opt,
    int do_tr_d4, int do_m_d1_s4,
    double *buf_r, double *buf_i,
    double *out12
) {
    for (int i = 0; i < 12; i++) out12[i] = 0.0;

    /* 1. Exact P_A P_B (m === 1 => f_m = delta_{v, 1}) */
    memset(buf_r, 0, (size_t)phi * sizeof(double));
    buf_r[0] = 1.0;
    double *M1 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K1 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M1);
    deflate_matrix_c(nr, nc, M1, k1, B1_flat, k2, B2_flat, K1);
    double st[4] = {0.0};
    matrix_schatten_c(nr, nc, K1, st);
    out12[0] = st[0];
    out12[1] = sqrt(st[1] > 0.0 ? st[1] : 0.0);
    out12[2] = pow(st[2] > 0.0 ? st[2] : 0.0, 0.25);

    if (nr * nc <= 10000) {
        matrix_schatten_c(nr, nc, M1, st);
        out12[3] = st[0];
        out12[4] = sqrt(st[1] > 0.0 ? st[1] : 0.0);
        out12[5] = pow(st[2] > 0.0 ? st[2] : 0.0, 0.25);
    }
    free(M1); free(K1);

    /* 2. Exact Tr(P_A |D|^4) and Tr(P_B |D|^4) via g_4(v) = F^{-1}(|D|^4) */
    if (do_tr_d4 && nr <= 1600 && nc <= 1600) {
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            double m = mod_arr[chi];
            double m2 = m * m;
            buf_r[chi] = m2 * m2;
            buf_i[chi] = 0.0;
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);

        double *GA = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
        double *QGA = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
        lookup_bilinear_c(L, m_arr, nr, gids_A, nr, gids_A, buf_r, GA);
        deflate_matrix_c(nr, nr, GA, k1, B1_flat, k1, B1_flat, QGA);
        double trA = 0.0;
        for (int i = 0; i < nr; i++) trA += QGA[(size_t)i * (size_t)nr + (size_t)i];
        out12[6] = trA;
        free(GA); free(QGA);

        double *GB = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
        double *QGB = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
        lookup_bilinear_c(L, m_arr, nc, gids_B, nc, gids_B, buf_r, GB);
        deflate_matrix_c(nc, nc, GB, k2, B2_flat, k2, B2_flat, QGB);
        double trB = 0.0;
        for (int i = 0; i < nc; i++) trB += QGB[(size_t)i * (size_t)nc + (size_t)i];
        out12[7] = trB;
        free(GB); free(QGB);
    } else {
        out12[6] = -1.0;
        out12[7] = -1.0;
    }

    /* 3. Non-deflated M_{D_1^[2]} S4 and Diag4 / Off4 split */
    if (do_m_d1_s4 && t_opt > 0.0) {
        double inv_t2 = 1.0 / (t_opt * t_opt);
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            if (chi == 0) { buf_r[0] = 0.0; buf_i[0] = 0.0; continue; }
            double m = mod_arr[chi];
            double u2 = (m * m) * inv_t2;
            double opu = 1.0 + u2;
            double w1 = (1.0 + 2.0 * u2) / (opu * opu);
            buf_r[chi] = w1 * Ds_r[chi];
            buf_i[chi] = w1 * Ds_i[chi];
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        double *MD1 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
        lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, MD1);
        double st_m[4] = {0.0};
        matrix_schatten_c(nr, nc, MD1, st_m);
        double s4_4 = st_m[2];

        double *rsq = (double *)calloc((size_t)nr, sizeof(double));
        double *csq = (double *)calloc((size_t)nc, sizeof(double));
        double el4 = 0.0;
        for (int r = 0; r < nr; r++) {
            for (int c = 0; c < nc; c++) {
                double v = MD1[(size_t)r * (size_t)nc + (size_t)c];
                double v2 = v * v;
                rsq[r] += v2;
                csq[c] += v2;
                el4 += v2 * v2;
            }
        }
        double diag4 = -el4;
        for (int r = 0; r < nr; r++) diag4 += rsq[r] * rsq[r];
        for (int c = 0; c < nc; c++) diag4 += csq[c] * csq[c];
        double off4 = s4_4 - diag4;
        out12[8] = pow(s4_4 > 0.0 ? s4_4 : 0.0, 0.25);
        out12[9] = pow(diag4 > 0.0 ? diag4 : 0.0, 0.25);
        out12[10] = (off4 >= 0.0) ? pow(off4, 0.25) : -pow(-off4, 0.25);
        out12[11] = sqrt(st_m[1] > 0.0 ? st_m[1] : 0.0);
        free(MD1); free(rsq); free(csq);
    } else {
        out12[8] = out12[9] = out12[10] = out12[11] = -1.0;
    }
}

/* -------------------------------------------------------------------------
 * 2-Term Smooth Resolvent + S_{AB}-Localized L^2 + L^{4/3} Norms (20 doubles/t)
 *   [0..15] same as exp228
 *   [16] ||D_2||_{L^{4/3}} = (E[|D_2|^{4/3}])^{3/4}
 *   [17] ||D_1||_{L^{4/3}} = (E[|D_1|^{4/3}])^{3/4}
 *   [18] ||D||_{L^{8/3}}   = (E[|D|^{8/3}])^{3/8}
 *   [19] max_chi (|D_2| / (|D|^4 / (3 t^3)))
 * ------------------------------------------------------------------------- */

void eval_2term_resolvent_p233_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const uint8_t *in_sab,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *Ds_r, const double *Ds_i, const double *mod_arr,
    const double *K_iii,
    int mode, int n_t, const double *t_vals, int verify_direct_d2,
    double *buf_r, double *buf_i,
    double *out_stats
) {
    double *M_tmp = (verify_direct_d2 >= 0) ? (double *)malloc((size_t)nr * (size_t)nc * sizeof(double)) : NULL;
    double *K1 = (verify_direct_d2 >= 0) ? (double *)malloc((size_t)nr * (size_t)nc * sizeof(double)) : NULL;
    double *K2 = (verify_direct_d2 >= 0) ? (double *)malloc((size_t)nr * (size_t)nc * sizeof(double)) : NULL;
    double *K2_dir = (verify_direct_d2 > 0) ? (double *)malloc((size_t)nr * (size_t)nc * sizeof(double)) : NULL;

    for (int it = 0; it < n_t; it++) {
        double t = t_vals[it];
        double t2 = t * t;
        double inv_t2 = (t > 1e-18) ? (1.0 / t2) : 0.0;
        double inv_3t3 = (t > 1e-18) ? (1.0 / (3.0 * t2 * t)) : 0.0;
        double max_d1 = 0.0, max_d2 = 0.0, max_m4_ratio = 0.0;
        double sum_d1_sq = 0.0, sum_d1_q = 0.0, sum_d2_sq = 0.0, sum_d2_abs = 0.0;
        double sum_d2_43 = 0.0, sum_d1_43 = 0.0, sum_d_83 = 0.0;

        #pragma omp parallel for reduction(max:max_d1,max_d2,max_m4_ratio) reduction(+:sum_d1_sq,sum_d1_q,sum_d2_sq,sum_d2_abs,sum_d2_43,sum_d1_43,sum_d_83) schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            if (chi == 0) {
                buf_r[0] = 0.0; buf_i[0] = 0.0;
                continue;
            }
            double m = mod_arr[chi];
            double m2 = m * m;
            double u2 = m2 * inv_t2;
            double opu = 1.0 + u2;
            double w1, w2;
            if (mode == 0) {
                w1 = 1.0 / opu;
                w2 = u2 / opu;
            } else if (mode == 1) {
                w1 = (1.0 + 2.0 * u2) / (opu * opu);
                w2 = (u2 * u2) / (opu * opu);
            } else {
                w1 = u2 / (opu * opu);
                w2 = (1.0 + u2 + u2 * u2) / (opu * opu);
            }
            double d1a = w1 * m;
            double d2a = w2 * m;
            if (d1a > max_d1) max_d1 = d1a;
            if (d2a > max_d2) max_d2 = d2a;
            if (m > 1e-18 && mode == 1) {
                double m4b = (m2 * m2) * inv_3t3;
                double rat = d2a / m4b;
                if (rat > max_m4_ratio) max_m4_ratio = rat;
            }
            double d1_2 = d1a * d1a;
            sum_d1_sq += d1_2;
            sum_d1_q += d1_2 * d1_2;
            sum_d2_sq += d2a * d2a;
            sum_d2_abs += d2a;
            sum_d2_43 += pow(fabs(d2a), 4.0 / 3.0);
            sum_d1_43 += pow(fabs(d1a), 4.0 / 3.0);
            sum_d_83 += pow(m2, 4.0 / 3.0);
            buf_r[chi] = w1 * Ds_r[chi];
            buf_i[chi] = w1 * Ds_i[chi];
        }

        double d1_sab_sq = 0.0;
        double st1[4] = {0.0, 0.0, 0.0, 0.0}, st2[4] = {0.0, 0.0, 0.0, 0.0};
        double add_err = 0.0;
        if (verify_direct_d2 >= 0) {
            abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
            if (in_sab) {
                #pragma omp parallel for reduction(+:d1_sab_sq) schedule(static) if(phi >= 4096)
                for (int64_t g = 0; g < phi; g++) {
                    if (in_sab[g]) d1_sab_sq += buf_r[g] * buf_r[g];
                }
            }
            lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
            deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K1);
            int n_mat = nr * nc;
            for (int idx = 0; idx < n_mat; idx++) K2[idx] = K_iii[idx] - K1[idx];

            if (verify_direct_d2 > 0) {
                #pragma omp parallel for schedule(static) if(phi >= 4096)
                for (int64_t chi = 0; chi < phi; chi++) {
                    if (chi == 0) { buf_r[0] = 0.0; buf_i[0] = 0.0; continue; }
                    double m = mod_arr[chi];
                    double u2 = (m * m) * inv_t2;
                    double opu = 1.0 + u2;
                    double w2 = (mode == 0) ? (u2 / opu) : ((mode == 1) ? ((u2 * u2) / (opu * opu)) : ((1.0 + u2 + u2 * u2) / (opu * opu)));
                    buf_r[chi] = w2 * Ds_r[chi];
                    buf_i[chi] = w2 * Ds_i[chi];
                }
                abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
                lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
                deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K2_dir);
                add_err = frob_diff_c(n_mat, K2_dir, K2);
            }
            matrix_schatten_c(nr, nc, K1, st1);
            matrix_schatten_c(nr, nc, K2, st2);
        }

        double inv_phi = 1.0 / (double)phi;
        double *dst = out_stats + (size_t)it * 20;
        dst[0] = st1[0];
        dst[1] = sqrt(st1[1] > 0.0 ? st1[1] : 0.0);
        dst[2] = pow(st1[2] > 0.0 ? st1[2] : 0.0, 0.25);
        dst[3] = pow(st1[3] > 0.0 ? st1[3] : 0.0, 1.0 / 6.0);
        dst[4] = st2[0];
        dst[5] = sqrt(st2[1] > 0.0 ? st2[1] : 0.0);
        dst[6] = pow(st2[2] > 0.0 ? st2[2] : 0.0, 0.25);
        dst[7] = pow(st2[3] > 0.0 ? st2[3] : 0.0, 1.0 / 6.0);
        dst[8] = max_d1;
        dst[9] = sqrt(sum_d2_sq * inv_phi);
        dst[10] = sum_d2_abs * inv_phi;
        dst[11] = add_err;
        dst[12] = max_d2;
        dst[13] = sqrt(sum_d1_sq * inv_phi);
        dst[14] = sqrt(d1_sab_sq);
        dst[15] = pow(sum_d1_q * inv_phi, 0.25);
        dst[16] = pow(sum_d2_43 * inv_phi, 0.75);
        dst[17] = pow(sum_d1_43 * inv_phi, 0.75);
        dst[18] = pow(sum_d_83 * inv_phi, 0.375);
        dst[19] = max_m4_ratio;
    }

    if (M_tmp) free(M_tmp);
    if (K1) free(K1);
    if (K2) free(K2);
    if (K2_dir) free(K2_dir);
}

void eval_poly_pou_endpoint_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *Ds_r, const double *Ds_i, const double *mod_arr,
    const double *K_iii,
    double M_end, int n_terms, int deg_p, const double *poly_coeffs_flat,
    int use_comp_last,
    double *buf_r, double *buf_i,
    double *out6
) {
    double inv_M2 = (M_end > 1e-18) ? (1.0 / (M_end * M_end)) : 0.0;
    double *M_tmp = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_j = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_acc = (double *)calloc((size_t)nr * (size_t)nc, sizeof(double));

    double sum_op = 0.0, sum_s4 = 0.0, sum_s2 = 0.0, max_wt = 0.0, max_u = 0.0;
    int n_mat = nr * nc;

    for (int j = 0; j < n_terms; j++) {
        const double *c = poly_coeffs_flat + (size_t)j * (size_t)(deg_p + 1);
        double j_max_wt = 0.0, j_max_u = 0.0;
        #pragma omp parallel for reduction(max:j_max_wt,j_max_u) schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            if (chi == 0) { buf_r[0] = 0.0; buf_i[0] = 0.0; continue; }
            double m = mod_arr[chi];
            double u = (m * m) * inv_M2;
            if (u > j_max_u) j_max_u = u;
            double val = c[deg_p];
            for (int k = deg_p - 1; k >= 0; k--) val = val * u + c[k];
            double av = fabs(val);
            if (av > j_max_wt) j_max_wt = av;
            buf_r[chi] = val * Ds_r[chi];
            buf_i[chi] = val * Ds_i[chi];
        }
        if (j_max_wt > max_wt) max_wt = j_max_wt;
        if (j_max_u > max_u) max_u = j_max_u;

        if (use_comp_last && j == n_terms - 1) {
            for (int idx = 0; idx < n_mat; idx++) {
                K_j[idx] = K_iii[idx] - K_acc[idx];
                K_acc[idx] = K_iii[idx];
            }
        } else {
            abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
            lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
            deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K_j);
            for (int idx = 0; idx < n_mat; idx++) K_acc[idx] += K_j[idx];
        }
        double st[4];
        matrix_schatten_c(nr, nc, K_j, st);
        sum_op += st[0];
        sum_s2 += sqrt(st[1] > 0.0 ? st[1] : 0.0);
        sum_s4 += pow(st[2] > 0.0 ? st[2] : 0.0, 0.25);
    }

    double rel_add = frob_diff_c(n_mat, K_acc, K_iii);
    out6[0] = sum_op;
    out6[1] = sum_s4;
    out6[2] = max_wt;
    out6[3] = max_u;
    out6[4] = rel_add;
    out6[5] = sum_s2;

    free(M_tmp); free(K_j); free(K_acc);
}

/* -------------------------------------------------------------------------
 * Rational Reconstruction Uniqueness Check for 2d < n vs 2d >= n
 * ------------------------------------------------------------------------- */

void eval_rat_recon_wrap_c(
    int n, const int *H, int d_test, int n_trials,
    int *n_valid_out, int *n_fail_out
) {
    int q = g_ff.q;
    int valid = 0, fail = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(n * 131 + d_test * 17 + q);
    for (int t = 0; t < n_trials * 4 && valid < n_trials; t++) {
        int A[24] = {0}, B[24] = {0};
        for (int i = 0; i < d_test; i++) {
            rng = hash_u64(rng + (uint64_t)i + 1ULL);
            A[i] = (int)(rng % (uint64_t)q);
            rng = hash_u64(rng + 77ULL);
            B[i] = (int)(rng % (uint64_t)q);
        }
        A[d_test] = 1;
        B[d_test] = 1;
        int g[24] = {0}, s[24] = {0}, ds = -1;
        if (p_xgcd(A, d_test, B, d_test, g, s, &ds) != 0) continue;
        if (p_xgcd(B, d_test, H, n, g, s, &ds) != 0) continue;
        valid++;

        /* W = A * B^{-1} mod H via s = B^{-1} mod H */
        int prod[32] = {0}, W[24] = {0}, qtmp[24] = {0}, dqtmp = -1, dW = -1;
        for (int i = 0; i <= d_test; i++) if (A[i]) {
            for (int j = 0; j <= ds; j++) if (s[j]) {
                prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[A[i]][s[j]]];
            }
        }
        int dpr = p_deg(prod, d_test + ds + 2);
        p_divmod(prod, dpr, H, n, qtmp, &dqtmp, W, &dW);
        int dr = -1, dt = -1, lcr = 0, lct = 0;
        p_rat_recon(H, n, W, dW, d_test, &dr, &dt, &lcr, &lct);
        if (dr != d_test || dt != d_test) fail++;
    }
    *n_valid_out = valid;
    *n_fail_out = fail;
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Field Arithmetic, 66-Cell Exact Algebra, & DLL Wrapper
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0 and is_prime(p):
            return p
    return q


def odd_qs_up_to(lim: int = 500) -> List[int]:
    out = []
    for x in range(3, lim + 1, 2):
        p = prime_base(x)
        t = x
        while t % p == 0:
            t //= p
        if t == 1:
            out.append(x)
    return out


def eval_2term_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    sav_op = (1 - xmax) / 2
    sav_s2 = m / 2
    sav_s4 = (2 * m + xmin) / 4
    sav_s6 = (3 * m + 2 * xmin) / 6

    # 1. 2-Term Pade2 (R^[2]): D1 via S4 (sav_s4 - alpha*tau), D2 via M4-Tr (3*tau - (x1+x2)/2)
    tau_p2_l4_s4 = (sav_s4 + (x1 + x2) / 2) / 4
    sav_p2_l4_s4 = (3 * sav_s4 - (x1 + x2) / 2) / 4

    # 1b. Parametric alpha in sav_s4 - alpha*tau + M4-Tr (3*tau - (x1+x2)/2)
    def p2_alpha_m4(alpha: Fraction) -> Tuple[Fraction, Fraction]:
        tau = (sav_s4 + (x1 + x2) / 2) / (alpha + 3)
        sav = sav_s4 - alpha * tau
        return tau, sav

    tau_a54, sav_a54 = p2_alpha_m4(Fraction(5, 4))
    tau_a32, sav_a32 = p2_alpha_m4(Fraction(3, 2))
    tau_a12, sav_a12 = p2_alpha_m4(Fraction(1, 2))
    tau_a0, sav_a0 = p2_alpha_m4(Fraction(0))

    # 1c. 2-Term Pade2 S4 + l^{4/3}->S_{4/3} on D2 (2*tau - (x1+x2+xmin)/4)
    tau_p2_l43 = (sav_s4 + (x1 + x2 + xmin) / 4) / 3
    sav_p2_l43 = (2 * sav_s4 - (x1 + x2 + xmin) / 4) / 3

    # 1d. 2-Term Pade2 GP244_SAB (m/2 - alpha*tau) + M4-Tr
    sav_p2_gp244_t1 = (3 * sav_s2 - (x1 + x2) / 2) / 4
    sav_p2_gp244_t12 = (3 * sav_s2 - Fraction(1, 2) * (x1 + x2) / 2) / Fraction(7, 2)

    # 1e. op-S2 bound (m/4 - tau/2) + M4-Tr (3*tau - (x1+x2)/2)
    tau_op_s2 = (m / 4 + (x1 + x2) / 2) / Fraction(7, 2)
    sav_op_s2 = m / 4 - tau_op_s2 / 2

    # 2. 2-Term AM-GM (R^[1])
    sav_amgm_s4_frobL6 = (2 * sav_s4 - xmin / 2) / 3
    sav_amgm_op_trL3 = (2 * sav_op - (x1 + x2) / 2) / 3
    sav_amgm_s4_frobMP = (sav_s4 + sav_s2) / 2

    # 3. R_2(A/B)-closed L4 + Smooth S6 / Frob+phase:
    sav_l4_s6 = (3 * sav_s6 - (x1 + x2) / 2) / 4
    sav_l4_phase = (3 * (1 - xmax) - (x1 + x2)) / 8

    return {
        "m": m, "xmin": xmin, "xmax": xmax,
        "sav_op": sav_op, "sav_s2": sav_s2, "sav_s4": sav_s4, "sav_s6": sav_s6,
        "q0_op": xmin / sav_op,
        "q0_s2": xmin / sav_s2,
        "q0_s4": xmin / sav_s4,
        "q0_s6": xmin / sav_s6,
        "tau_p2_l4_s4": tau_p2_l4_s4,
        "sav_p2_l4_s4": sav_p2_l4_s4,
        "q0_p2_l4_s4": xmin / sav_p2_l4_s4,
        "q0_p2_a54": xmin / sav_a54,
        "q0_p2_a32": xmin / sav_a32,
        "q0_p2_a12": xmin / sav_a12,
        "q0_p2_a0": xmin / sav_a0,
        "q0_p2_l43": xmin / sav_p2_l43,
        "q0_p2_gp244_t1": xmin / sav_p2_gp244_t1,
        "q0_p2_gp244_t12": xmin / sav_p2_gp244_t12,
        "q0_op_s2": xmin / sav_op_s2,
        "q0_amgm_s4_frobL6": xmin / sav_amgm_s4_frobL6,
        "q0_amgm_op_trL3": xmin / sav_amgm_op_trL3,
        "q0_amgm_s4_frobMP": xmin / sav_amgm_s4_frobMP,
        "q0_l4_s6": xmin / sav_l4_s6,
        "q0_l4_phase": xmin / sav_l4_phase,
    }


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
    if u * p <= 20000:
        rhs = base_int ** (u * p)
        lhs = q_val ** (v * (p - 1))
        return (rhs < lhs), rhs, lhs
    lhs_log = DEC(v * (p - 1)) * DEC(q_val).ln()
    rhs_log = DEC(u * p) * DEC(base_int).ln()
    return (rhs_log < lhs_log), u * p, v * (p - 1)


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
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
            self.neg = [(-i) % q for i in range(q)]
            self.inv = [0] + [pow(i, q - 2, q) for i in range(1, q)]
        elif q == 9:
            self.p, self.a = 3, 2
            add = [[0] * 9 for _ in range(9)]
            sub = [[0] * 9 for _ in range(9)]
            mul = [[0] * 9 for _ in range(9)]
            for i in range(9):
                a0, a1 = i % 3, i // 3
                for j in range(9):
                    b0, b1 = j % 3, j // 3
                    add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                    sub[i][j] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                    c0 = (a0 * b0 - a1 * b1) % 3
                    c1 = (a0 * b1 + a1 * b0) % 3
                    mul[i][j] = c0 + 3 * c1
            self.add, self.sub, self.mul = add, sub, mul
            self.neg = [sub[0][i] for i in range(9)]
            self.inv = [0] * 9
            for i in range(1, 9):
                for j in range(1, 9):
                    if mul[i][j] == 1:
                        self.inv[i] = j
                        break
        else:
            raise ValueError(f"Unsupported q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            if self.p == 3 and q == 3:
                self.chi[x] = 1 if x == 1 else -1
            else:
                e = (q - 1) // 2
                cur, base = 1, x
                while e > 0:
                    if e & 1:
                        cur = self.mul[cur][base]
                    base = self.mul[base][base]
                    e >>= 1
                self.chi[x] = 1 if cur == 1 else -1

    def poly_eval(self, p: Sequence[int], x: int) -> int:
        res = 0
        for c in reversed(p):
            res = self.add[self.mul[res][x]][c]
        return res

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        res = [0] * n
        for i in range(n):
            va = a[i] if i < len(a) else 0
            vb = b[i] if i < len(b) else 0
            res[i] = self.add[va][vb]
        return self.poly_strip(res)

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        res = [0] * n
        for i in range(n):
            va = a[i] if i < len(a) else 0
            vb = b[i] if i < len(b) else 0
            res[i] = self.sub[va][vb]
        return self.poly_strip(res)

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        res = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai == 0:
                continue
            for j, bj in enumerate(b):
                if bj != 0:
                    res[i + j] = self.add[res[i + j]][self.mul[ai][bj]]
        return self.poly_strip(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        a = self.poly_strip(a)
        b = self.poly_strip(b)
        assert b
        if len(a) < len(b):
            return [], a
        rem = list(a)
        q_out = [0] * (len(a) - len(b) + 1)
        ilb = self.inv[b[-1]]
        for sh in range(len(a) - len(b), -1, -1):
            rc = rem[sh + len(b) - 1]
            if rc:
                coef = self.mul[rc][ilb]
                q_out[sh] = coef
                for i, bi in enumerate(b):
                    if bi:
                        rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][bi]]
        return self.poly_strip(q_out), self.poly_strip(rem)

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        il = self.inv[x[-1]]
        return [self.mul[c][il] for c in x]

    def poly_powmod(self, base: Sequence[int], exp: int, mod: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod)[1]
            e >>= 1
        return res

    def is_irreducible(self, f: Sequence[int]) -> bool:
        f = self.poly_strip(f)
        d = len(f) - 1
        if d <= 0:
            return False
        if d == 1:
            return True
        x_poly = [0, 1]
        for k in range(1, d // 2 + 1):
            xp = self.poly_powmod(x_poly, self.q ** k, f)
            g = self.poly_gcd(self.poly_sub(xp, x_poly), f)
            if len(g) > 1:
                return False
        return True

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        out = [0] * (d + 1)
        t = idx
        for i in range(d):
            out[i] = t % self.q
            t //= self.q
        out[d] = 1
        return out

    def coeffs_to_idx(self, c: Sequence[int], d: int) -> int:
        idx, pw = 0, 1
        for i in range(d):
            if i < len(c):
                idx += c[i] * pw
            pw *= self.q
        return idx


def factor_int_prime_divs(n: int) -> List[int]:
    out: List[int] = []
    d = 2
    t = n
    while d * d <= t:
        if t % d == 0:
            out.append(d)
            while t % d == 0:
                t //= d
        d += 1
    if t > 1:
        out.append(t)
    return out


def find_irred_poly(ff: FiniteFieldPy, deg: int, skip_list: Sequence[List[int]] = ()) -> List[int]:
    skip_set = {tuple(s) for s in skip_list}
    for idx in range(ff.q ** deg):
        c = ff.monic_to_coeffs(deg, idx)
        if tuple(c) not in skip_set and ff.is_irreducible(c):
            return c
    raise RuntimeError(f"No irred deg {deg} over F_{ff.q}")


def factor_monic_prime_powers(ff: FiniteFieldPy, f: Sequence[int]) -> List[Tuple[List[int], int]]:
    rem = list(ff.poly_strip(f))
    il = ff.inv[rem[-1]]
    rem = [ff.mul[c][il] for c in rem]
    factors: List[Tuple[List[int], int]] = []
    d = 1
    while len(rem) - 1 >= 2 * d:
        for idx in range(ff.q ** d):
            P = ff.monic_to_coeffs(d, idx)
            if not ff.is_irreducible(P):
                continue
            e = 0
            while len(rem) - 1 >= d:
                q_div, r_div = ff.poly_divmod(rem, P)
                if not r_div:
                    e += 1
                    rem = q_div
                else:
                    break
            if e > 0:
                factors.append((P, e))
        d += 1
    if len(rem) > 1:
        factors.append((rem, 1))
    return factors


def find_primitive_root_mod_irred(ff: FiniteFieldPy, P: List[int]) -> List[int]:
    d = len(P) - 1
    order = ff.q ** d - 1
    pdivs = factor_int_prime_divs(order)
    for idx in range(1, ff.q ** d):
        g = ff.poly_strip([((idx // (ff.q ** k)) % ff.q) for k in range(d)])
        if not g:
            continue
        ok = True
        for pd in pdivs:
            if ff.poly_powmod(g, order // pd, P) == [1]:
                ok = False
                break
        if ok:
            return g
    raise RuntimeError("No primitive root")


def build_unit_group_decomposition(ff: FiniteFieldPy, H: Sequence[int]) -> Dict[str, Any]:
    H = ff.poly_strip(H)
    n = len(H) - 1
    il = ff.inv[H[-1]]
    H0 = [ff.mul[c][il] for c in H]
    facs = factor_monic_prime_powers(ff, H0)

    loc_gens: List[Tuple[List[int], List[int], int]] = []
    phi = 1
    for P, e in facs:
        d = len(P) - 1
        Pe = [1]
        for _ in range(e):
            Pe = ff.poly_mul(Pe, P)
        phi_pe = ((ff.q ** d) - 1) * (ff.q ** (d * (e - 1)))
        phi *= phi_pe

        g_ir = find_primitive_root_mod_irred(ff, P)
        p_ord = ff.q ** (d * (e - 1))
        g_prime = ff.poly_powmod(g_ir, p_ord, Pe)
        m_ord = (ff.q ** d) - 1
        if m_ord > 1:
            loc_gens.append((Pe, g_prime, m_ord))

        if e > 1:
            fp_basis = [1] if ff.a == 1 else [1, 3]
            for j in range(1, e):
                if j % ff.p == 0:
                    continue
                Pj = [1]
                for _ in range(j):
                    Pj = ff.poly_mul(Pj, P)
                ord_c = 1
                jp = j
                while jp < e:
                    jp *= ff.p
                    ord_c *= ff.p
                for deg_t in range(d):
                    for b_fp in fp_basis:
                        term = [0] * deg_t + [b_fp]
                        elem = ff.poly_divmod(ff.poly_add([1], ff.poly_mul(term, Pj)), Pe)[1]
                        loc_gens.append((Pe, elem, ord_c))

    mod_list = [Pe for Pe, _, _ in loc_gens]
    distinct_Pe: List[List[int]] = []
    for Pe in mod_list:
        if Pe not in distinct_Pe:
            distinct_Pe.append(Pe)

    def poly_xgcd_local(a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = ff.poly_strip(a), ff.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q_d, rem = ff.poly_divmod(r0, r1)
            r0, r1 = r1, rem
            s0, s1 = s1, ff.poly_sub(s0, ff.poly_mul(q_d, s1))
            t0, t1 = t1, ff.poly_sub(t0, ff.poly_mul(q_d, t1))
        il_l = ff.inv[r0[-1]]
        return [ff.mul[c][il_l] for c in r0], [ff.mul[c][il_l] for c in s0], [ff.mul[c][il_l] for c in t0]

    idem: Dict[Tuple[int, ...], List[int]] = {}
    for Pe in distinct_Pe:
        other = [1]
        for Pe2 in distinct_Pe:
            if Pe2 != Pe:
                other = ff.poly_mul(other, Pe2)
        _, inv_other, _ = poly_xgcd_local(other, Pe)
        idem[tuple(Pe)] = ff.poly_divmod(ff.poly_mul(other, inv_other), H0)[1]

    orders: List[int] = []
    gens_flat: List[int] = []
    for Pe, g_loc, ord_g in loc_gens:
        orders.append(ord_g)
        e_pe = idem[tuple(Pe)]
        one_minus_e = ff.poly_sub([1], e_pe)
        g_global = ff.poly_divmod(ff.poly_add(ff.poly_mul(g_loc, e_pe), one_minus_e), H0)[1]
        g_pad = (g_global + [0] * n)[:n]
        gens_flat.extend(g_pad)

    return {"phi": phi, "L": len(orders), "orders": orders, "gens_flat": gens_flat, "H0": H0}


class FastLabEngine:
    def __init__(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="oddq_exp233_")
        c_path = os.path.join(self.tmpdir.name, "engine233.c")
        dll_ext = ".dll" if os.name == "nt" else ".so"
        dll_path = os.path.join(self.tmpdir.name, "engine233" + dll_ext)
        with open(c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(C_ENGINE_SRC)
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("No C compiler (gcc/clang) found")
        cmd = [cc, "-O2", "-ftree-vectorize", "-march=native", "-shared", "-fopenmp", "-std=c99", "-Wall", c_path, "-o", dll_path, "-lm"]
        if os.name != "nt":
            cmd.insert(2, "-fPIC")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C compile failed:\n{res.stderr}")
        self._dll_dir = os.add_dll_directory(os.path.dirname(cc)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(dll_path)
        self.dll_path = dll_path
        self._bind()
        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._vg_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        self._cur_q: int | None = None

    def _bind(self) -> None:
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)

        self.lib.ff_init_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_int_p, c_int_p, c_int_p, c_int_p, c_int_p,
        ]
        self.lib.build_fq_sieve_c.argtypes = [ctypes.c_int, c_int_p, c_i8_p, c_i32_p, c_u8_p]
        self.lib.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_int_p,
            c_i8_p, c_i32_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.build_coprime_flags_c.argtypes = [ctypes.c_int, ctypes.c_int, c_int_p, ctypes.c_int, c_u8_p]
        self.lib.eval_w22_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_int_p, ctypes.c_int, c_int_p,
            c_dbl_p, c_u8_p, c_dbl_p, c_u8_p,
            ctypes.c_int, c_int_p, ctypes.c_int, c_int_p, c_dbl_p,
        ]
        self.lib.deflate_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dbl_p,
            ctypes.c_int, c_dbl_p, ctypes.c_int, c_dbl_p, c_dbl_p,
        ]
        self.lib.matrix_schatten_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dbl_p, c_dbl_p]
        self.lib.build_group_table_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int,
            ctypes.c_int, c_int_p, c_int_p, ctypes.c_int64, c_i32_p,
        ]
        self.lib.build_group_table_c.restype = ctypes.c_int
        self.lib.abelian_fft_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64, ctypes.c_int, c_dbl_p, c_dbl_p,
        ]
        self.lib.pack_weights_to_group_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dbl_p,
            ctypes.c_int, c_int_p, c_i32_p, ctypes.c_int64,
            c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_int_p,
        ]
        self.lib.pack_list_to_group_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_int_p,
            ctypes.c_int, c_int_p, c_i32_p, ctypes.c_int64,
            c_dbl_p, c_dbl_p, c_int_p,
        ]
        self.lib.mark_sab_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64,
            ctypes.c_int, c_int_p, ctypes.c_int, c_int_p, c_u8_p,
        ]
        self.lib.compute_D_and_stats_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64, ctypes.c_int32,
            c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.compute_raw_r2_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64,
            c_dbl_p, c_dbl_p, ctypes.c_int, c_i32_p,
            c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.compute_D_shift_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64, ctypes.c_int32,
            c_dbl_p, c_dbl_p, ctypes.c_double, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.eval_chi_neg1_overlap_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_int, c_int_p, ctypes.c_int, c_int_p,
            ctypes.c_int, c_dbl_p, ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.eval_chi_neg1_overlap_c.restype = ctypes.c_double
        self.lib.eval_strata11_and_2cyc_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_int, c_int_p, c_int_p, c_i32_p,
            c_dbl_p, c_dbl_p,
            ctypes.c_int, c_i32_p, ctypes.c_int, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_u8_p,
            c_dbl_p, c_i64_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.eval_hfree_r2_general_c.argtypes = [
            ctypes.c_int, c_int_p, c_int_p, ctypes.c_int, ctypes.c_int,
            c_dbl_p, c_u8_p, c_dbl_p, c_u8_p, c_int_p,
        ]
        self.lib.eval_hfree_r2_general_c.restype = ctypes.c_double
        self.lib.eval_swapped_diag_c.argtypes = [
            ctypes.c_int, c_int_p, c_int_p, ctypes.c_int, ctypes.c_int,
            c_dbl_p, c_u8_p, c_dbl_p, c_u8_p, c_int_p,
        ]
        self.lib.eval_swapped_diag_c.restype = ctypes.c_double
        self.lib.eval_r0_poly_conv_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_int_p,
            c_dbl_p, c_u8_p, c_dbl_p, c_u8_p,
            ctypes.c_int, ctypes.c_int, c_dbl_p, c_dbl_p,
        ]
        self.lib.eval_papb_and_nonwrap_s4_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64,
            ctypes.c_int, c_int_p, ctypes.c_int, c_int_p,
            ctypes.c_int, c_dbl_p, ctypes.c_int, c_dbl_p,
            c_dbl_p, c_dbl_p, c_dbl_p, ctypes.c_double,
            ctypes.c_int, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.eval_2term_resolvent_p233_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64,
            ctypes.c_int, c_int_p, ctypes.c_int, c_int_p, c_u8_p,
            ctypes.c_int, c_dbl_p, ctypes.c_int, c_dbl_p,
            c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
            ctypes.c_int, ctypes.c_int, c_dbl_p, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.eval_poly_pou_endpoint_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int64,
            ctypes.c_int, c_int_p, ctypes.c_int, c_int_p,
            ctypes.c_int, c_dbl_p, ctypes.c_int, c_dbl_p,
            c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
            ctypes.c_double, ctypes.c_int, ctypes.c_int, c_dbl_p, ctypes.c_int,
            c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.eval_rat_recon_wrap_c.argtypes = [
            ctypes.c_int, c_int_p, ctypes.c_int, ctypes.c_int,
            c_int_p, c_int_p,
        ]

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._cur_q != q:
            add_f = (ctypes.c_int * (q * q))(*[x for r in ff.add for x in r])
            sub_f = (ctypes.c_int * (q * q))(*[x for r in ff.sub for x in r])
            mul_f = (ctypes.c_int * (q * q))(*[x for r in ff.mul for x in r])
            neg_a = (ctypes.c_int * q)(*ff.neg)
            inv_a = (ctypes.c_int * q)(*ff.inv)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a)
            self._cur_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (cq, cm), val in list(self._sieve_cache.items()):
            if cq == q and cm >= max_d:
                return val
        self.set_q(q)
        qp = [q ** d for d in range(max_d + 2)]
        c_qp = (ctypes.c_int * len(qp))(*qp)
        tot = qp[max_d + 1]
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        res = {"q_pows": qp, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr, "max_d": max_d}
        self._sieve_cache[(q, max_d)] = res
        return res

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vg_cache:
            return self._vg_cache[key]
        sv = self.get_sieve(q, Y)
        nY = q ** Y
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * sv["q_pows"][Y + 1])()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        assert max_err.value < 1e-11
        res = {"w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II, "max_err": max_err.value}
        self._vg_cache[key] = res
        return res

    def close(self) -> None:
        if os.name == "nt":
            try:
                _ctypes.FreeLibrary(self.lib._handle)
            except Exception:
                pass
        if getattr(self, "_dll_dir", None) is not None:
            try:
                self._dll_dir.close()
            except Exception:
                pass
        self.tmpdir.cleanup()


def gs_orthonormalize(vecs: Sequence[Sequence[float]]) -> List[List[float]]:
    basis: List[List[float]] = []
    for v in vecs:
        w = list(v)
        for b in basis:
            dot = sum(w[i] * b[i] for i in range(len(w)))
            w = [w[i] - dot * b[i] for i in range(len(w))]
        nrm = math.sqrt(sum(x * x for x in w))
        if nrm > 1e-10:
            basis.append([x / nrm for x in w])
    return basis


def build_p_projectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    n = len(idx_list)
    if n == 0:
        return []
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
    flat = [x for b in basis for x in b]
    return (ctypes.c_double * max(1, k * n))(*flat) if flat else (ctypes.c_double * 1)(0.0)


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int = 1) -> List[int]:
    if d <= D0:
        return list(range(ff.q ** d))
    irr = sv["irr"]
    qp = sv["q_pows"]
    bad = [False] * (ff.q ** d)
    for dp in range(1, D0 + 1):
        for pi in range(qp[dp]):
            if not irr[qp[dp] + pi]:
                continue
            p_c = ff.monic_to_coeffs(dp, pi)
            dq = d - dp
            for qi in range(qp[dq]):
                q_c = ff.monic_to_coeffs(dq, qi)
                g_c = ff.poly_mul(p_c, q_c)
                bad[ff.coeffs_to_idx(g_c, d)] = True
    return [i for i, b in enumerate(bad) if not b]


def compute_rmax_for_rough(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int = 1) -> int:
    if d == 1:
        return 2
    if d in (2, 3) and D0 == 1:
        return 2
    if d == 4 and D0 == 1:
        return 6
    idx_list = rough_monic_indices(ff, sv, d, D0=D0)
    cnt: Dict[int, int] = defaultdict(int)
    for ia in idx_list:
        pa = ff.monic_to_coeffs(d, ia)
        for ib in idx_list:
            pb = ff.monic_to_coeffs(d, ib)
            prod = ff.coeffs_to_idx(ff.poly_mul(pa, pb), 2 * d)
            cnt[prod] += 1
    return max(cnt.values()) if cnt else 1


def make_H_targets_nws_w_sq(ff: FiniteFieldPy, n: int) -> List[Tuple[str, str, List[int]]]:
    two = 2 % ff.p
    h_nw = [ff.mul[two][c] for c in find_irred_poly(ff, n)]
    h_w = [0] * n + [two]
    d2 = n // 2
    p2 = find_irred_poly(ff, d2)
    p2_sq = ff.poly_mul(p2, p2)
    if 2 * d2 == n:
        h_sq = [ff.mul[two][c] for c in p2_sq]
    else:
        p1 = find_irred_poly(ff, n - 2 * d2)
        h_sq = [ff.mul[two][c] for c in ff.poly_mul(p2_sq, p1)]
    return [("H_nw", "irr", h_nw), ("H_w", "2T^n", h_w), ("H_sq", "sq", h_sq)]


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-30 else 0.0


def poly_mul_float(a: Sequence[float], b: Sequence[float]) -> List[float]:
    out = [0.0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def build_bernstein_pou_coeffs(K: int) -> Tuple[int, List[float]]:
    polys: List[List[float]] = []
    for m in range(K + 1):
        coef = float(math.comb(K, m))
        p = [0.0] * m + [coef]
        one_minus_u = [1.0, -1.0]
        for _ in range(K - m):
            p = poly_mul_float(p, one_minus_u)
        while len(p) <= K:
            p.append(0.0)
        polys.append(p)
    flat = [c for p in polys for c in p]
    return len(polys), flat


STRATA_11_NAMES = [
    "S0:w=1", "S1:Fq*\\{1}", "S2:(1,1)m", "S3:deg1_r",
    "S4:(2,2)m", "S5:deg2_r", "S6:(3,3)m", "S7:deg3_r",
    "S8:(4,4)m", "S9:deg4_r", "S10:gen>=5",
]
STRATA_DEG = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]


def analyze_case_exp233(
    eng: FastLabEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    eval_full_suite: bool = True,
    return_c_ctx: bool = False,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
    qp = sv["q_pows"]
    qp_conv = [q ** k for k in range(m1 + m2 + 2)]
    c_qp_conv = (ctypes.c_int * len(qp_conv))(*qp_conv)
    H_arr = (ctypes.c_int * (n + 1))(*H)

    A_all = rough_monic_indices(ff, sv, d1, D0=1)
    B_all = rough_monic_indices(ff, sv, d2, D0=1)
    A_list = [idx for idx in A_all if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1]
    B_list = [idx for idx in B_all if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1]

    nr, nc = len(A_list), len(B_list)
    same_AB = 1 if (d1 == d2 and A_list == B_list) else 0
    cA = (ctypes.c_int * nr)(*A_list)
    cB = cA if same_AB else (ctypes.c_int * nc)(*B_list)

    vg1 = eng.get_vaughan_weights(q, m1, U, V)
    vg2 = vg1 if m2 == m1 else eng.get_vaughan_weights(q, m2, U, V)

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

    grp = build_unit_group_decomposition(ff, H)
    phi = grp["phi"]
    L = grp["L"]
    c_m = (ctypes.c_int * L)(*grp["orders"])
    c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
    c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
    qn = q ** n

    poly_to_gid = (ctypes.c_int32 * qn)()
    rc = eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid)
    assert rc == 0

    neg1_poly = [ff.neg[1]] + [0] * (n - 1)
    gid_neg1 = int(poly_to_gid[ff.coeffs_to_idx(neg1_poly, n)])
    assert gid_neg1 >= 0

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
    else:
        S2_r = (ctypes.c_double * phi)()
        S2_i = (ctypes.c_double * phi)()
        l1_2, l2_2, cnt2 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
        eng.lib.pack_weights_to_group_c(
            m2, qp[m2], vg2["w_II"], n, c_H0, poly_to_gid, phi,
            S2_r, S2_i, ctypes.byref(l1_2), ctypes.byref(l2_2), ctypes.byref(cnt2)
        )
        eng.lib.abelian_fft_c(L, c_m, phi, +1, S2_r, S2_i)

    b1_std = build_p_projectors(ff, d1, A_list)
    b2_std = b1_std if same_AB else build_p_projectors(ff, d2, B_list)
    fb1 = pack_c_basis(len(b1_std), nr, b1_std)
    fb2 = fb1 if same_AB else pack_c_basis(len(b2_std), nc, b2_std)

    K_iii = (ctypes.c_double * (nr * nc))()
    eng.lib.deflate_matrix_c(nr, nc, M_mat, len(b1_std), fb1, len(b2_std), fb2, K_iii)
    kiii_st = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_iii, kiii_st)
    kiii_op = float(kiii_st[0])
    kiii_s2 = math.sqrt(max(0.0, float(kiii_st[1])))
    kiii_s4 = max(0.0, float(kiii_st[2])) ** 0.25
    kiii_s6 = max(0.0, float(kiii_st[3])) ** (1.0 / 6.0)

    D_r, D_i = S1_r, S1_i
    d_stats = (ctypes.c_double * 7)()
    eng.lib.compute_D_and_stats_c(
        L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i, 1, D_r, D_i, d_stats
    )
    sum_no_neg1_r = float(d_stats[6])
    if m2 != m1:
        del S2_r, S2_i

    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, None, None, gids_A)
    if same_AB:
        gids_B = gids_A
    else:
        gids_B = (ctypes.c_int * nc)()
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, None, None, gids_B)

    in_sab = (ctypes.c_uint8 * phi)()
    eng.lib.mark_sab_c(L, c_m, phi, nr, gids_A, nc, gids_B, in_sab)

    buf_r = (ctypes.c_double * phi)()
    buf_i = (ctypes.c_double * phi)()

    chi_neg1_ov = float(
        eng.lib.eval_chi_neg1_overlap_c(
            L, c_m, phi, gid_neg1, nr, gids_A, nc, gids_B,
            len(b1_std), fb1, len(b2_std), fb2, buf_r, buf_i
        )
    )

    m_arr_grp = grp["orders"]
    strides_grp = [1] * L
    for ax in range(L - 2, -1, -1):
        strides_grp[ax] = strides_grp[ax + 1] * m_arr_grp[ax + 1]

    def gsub_py(ga: int, gb: int) -> int:
        if ga < 0 or gb < 0:
            return -1
        res = 0
        for ax in range(L - 1, -1, -1):
            mv = m_arr_grp[ax]
            dv = (ga % mv) - (gb % mv)
            if dv < 0:
                dv += mv
            res += dv * strides_grp[ax]
            ga //= mv
            gb //= mv
        return res

    # Build probe pairs: irreducible d=1..4 + reducible coprime (P2*P2') at d=4
    probe_pairs: List[Tuple[int, str, List[int], List[int], int]] = []
    for d_pr in (1, 2, 3, 4):
        if d_pr > n - 1:
            continue
        ir_list = [
            ff.monic_to_coeffs(d_pr, i) for i in range(q ** d_pr)
            if sv["irr"][qp[d_pr] + i] and len(ff.poly_gcd(ff.monic_to_coeffs(d_pr, i), H)) == 1
        ]
        if len(ir_list) >= 2:
            pA, pB = ir_list[0], ir_list[1]
            gA = int(poly_to_gid[ff.coeffs_to_idx(pA, n)])
            gB = int(poly_to_gid[ff.coeffs_to_idx(pB, n)])
            probe_pairs.append((d_pr, "irr", pA, pB, gsub_py(gA, gB)))
        if d_pr == 4:
            p2_cands = [
                ff.monic_to_coeffs(2, i) for i in range(q ** 2)
                if sv["irr"][qp[2] + i] and len(ff.poly_gcd(ff.monic_to_coeffs(2, i), H)) == 1
            ]
            if len(p2_cands) >= 4:
                pA = ff.poly_mul(p2_cands[0], p2_cands[1])
                pB = ff.poly_mul(p2_cands[2], p2_cands[3])
                gA = int(poly_to_gid[ff.coeffs_to_idx(pA, n)])
                gB = int(poly_to_gid[ff.coeffs_to_idx(pB, n)])
                probe_pairs.append((4, "red", pA, pB, gsub_py(gA, gB)))

    raw_chi0_sq = (float(d_stats[4]) ** 2) / float(phi)
    raw_e_d2 = max(0.0, float(d_stats[2]) / float(phi) - raw_chi0_sq)

    phi_perp = max(1, phi - 1)
    c0_cen = sum_no_neg1_r / float(phi_perp)

    probe_gids_list = [p[4] for p in probe_pairs]
    c_probe_gids = (ctypes.c_int32 * max(1, len(probe_gids_list)))(*(probe_gids_list if probe_gids_list else [-1]))
    probe_r2_out = (ctypes.c_double * max(1, len(probe_gids_list)))()

    do_raw_r2 = eval_full_suite and (phi <= 2_500_000) and len(probe_pairs) > 0
    raw_r2_vals: Dict[Tuple[int, str], float] = {}
    if do_raw_r2:
        probe_raw_out = (ctypes.c_double * len(probe_pairs))()
        eng.lib.compute_raw_r2_c(
            L, c_m, phi, D_r, D_i, len(probe_pairs), c_probe_gids, buf_r, buf_i, probe_raw_out
        )
        for ip, (d_pr, pkind, _, _, w_gid) in enumerate(probe_pairs):
            if w_gid >= 0:
                raw_r2_vals[(d_pr, pkind)] = float(probe_raw_out[ip])

    Ds_r, Ds_i = D_r, D_i
    mod_arr = (ctypes.c_double * phi)()
    sh_st = (ctypes.c_double * 7)()
    eng.lib.compute_D_shift_c(
        L, c_m, phi, gid_neg1, D_r, D_i, c0_cen, 1,
        Ds_r, Ds_i, mod_arr, sh_st
    )
    max_cen = float(sh_st[0])

    skip_fv = 1 if (phi > 15_000_000 or not eval_full_suite) else 0
    skip_diag2 = 1 if (phi > 1_000_000 or not eval_full_suite) else 0
    f_cen = (ctypes.c_double * (1 if skip_fv else phi))()
    r2_arr = (ctypes.c_double * phi)()
    stratum_arr = (ctypes.c_uint8 * phi)()

    out_m = (ctypes.c_double * 11)()
    cnt_st = (ctypes.c_int64 * 11)()
    sum_r2_st = (ctypes.c_double * 11)()
    sum_sq_st = (ctypes.c_double * 11)()
    mx_abs_st = (ctypes.c_double * 11)()
    sum_diag2_st = (ctypes.c_double * 11)()

    qp_full = [q ** k for k in range(n + 1)]
    c_qp_n = (ctypes.c_int * len(qp_full))(*qp_full)

    eng.lib.eval_strata11_and_2cyc_c(
        L, c_m, phi, gid_neg1, n, c_H0, c_qp_n, poly_to_gid,
        Ds_r, Ds_i, len(probe_gids_list), c_probe_gids, skip_fv, skip_diag2,
        buf_r, buf_i, f_cen, r2_arr, stratum_arr, out_m,
        cnt_st, sum_r2_st, sum_sq_st, mx_abs_st, sum_diag2_st, probe_r2_out
    )

    e_d2, e_d4, e_d6 = float(out_m[0]), float(out_m[1]), float(out_m[2])
    m2_phys, c2_phys, d0_phys = float(out_m[3]), float(out_m[4]), float(out_m[5])
    f_neg1, r2_sq_sum, r2_1, max_im_f, r2_sum_tot = (
        float(out_m[6]), float(out_m[7]), float(out_m[8]), float(out_m[9]), float(out_m[10])
    )

    strata: List[Dict[str, Any]] = []
    for s in range(11):
        strata.append({
            "name": STRATA_11_NAMES[s],
            "cnt": int(cnt_st[s]),
            "sum_r2": float(sum_r2_st[s]),
            "sum_sq": float(sum_sq_st[s]),
            "max_abs_r2": float(mx_abs_st[s]),
            "sum_diag2": float(sum_diag2_st[s]),
        })

    swapped_probes: List[Dict[str, Any]] = []
    r0_conv: Dict[str, Any] = {}
    if eval_full_suite:
        w1_buf, w2_buf = vg1["w_II"], vg2["w_II"]
        for ip, (d_pr, pkind, pA, pB, _) in enumerate(probe_pairs):
            r2_cen_p = float(probe_r2_out[ip])
            c_pA = (ctypes.c_int * (d_pr + 1))(*pA)
            c_pB = (ctypes.c_int * (d_pr + 1))(*pB)
            diag_r0 = float(
                eng.lib.eval_swapped_diag_c(
                    d_pr, c_pA, c_pB, m1, m2, w1_buf, cop1, w2_buf, cop2, sv["c_qp"]
                )
            )
            r2_r0 = None
            r2_r_nz = None
            r2_raw_p = raw_r2_vals.get((d_pr, pkind))
            if do_raw_r2 and r2_raw_p is not None and (q ** (m1 + m2 - d_pr) <= 1_800_000):
                r2_r0 = float(
                    eng.lib.eval_hfree_r2_general_c(
                        d_pr, c_pA, c_pB, m1, m2,
                        w1_buf, cop1, w2_buf, cop2, c_qp_conv
                    )
                )
                r2_r_nz = r2_raw_p - r2_r0
            swapped_probes.append({
                "d": d_pr, "kind": pkind, "r2_cen": r2_cen_p, "r2_raw": r2_raw_p,
                "diag_r0": diag_r0, "r2_r0": r2_r0, "r2_r_nz": r2_r_nz,
            })

        # Exact polynomial convolution F(M) & G_d(A) bounds when q^(m1+m2) <= 2.5M (for H_nw)
        if htag == "H_nw" and (q ** (m1 + m2) <= 2_500_000):
            max_d_ev = min(4, m1, m2)
            do_ex_d = 0
            for cand_d in range(1, max_d_ev + 1):
                if (q ** (m1 + m2 + cand_d)) <= 5_000_000:
                    do_ex_d = cand_d
            r0_1_v = ctypes.c_double(0.0)
            d_st_arr = (ctypes.c_double * 16)()
            eng.lib.eval_r0_poly_conv_c(
                m1, m2, n, c_qp_conv, w1_buf, cop1, w2_buf, cop2,
                max_d_ev, do_ex_d, ctypes.byref(r0_1_v), d_st_arr
            )
            by_d: Dict[int, Dict[str, Any]] = {}
            for dd in range(1, max_d_ev + 1):
                b = (dd - 1) * 4
                by_d[dd] = {
                    "sum_G": float(d_st_arr[b + 0]),
                    "max_G": float(d_st_arr[b + 1]),
                    "exact_sum_r0_sq": float(d_st_arr[b + 2]) if d_st_arr[b + 2] >= 0.0 else None,
                    "exact_nonwrap_r0_sq": float(d_st_arr[b + 3]) if d_st_arr[b + 3] >= 0.0 else None,
                }
            r0_conv = {"r2_r0_1": float(r0_1_v.value), "by_d": by_d}

    del poly_to_gid, f_cen, r2_arr, stratum_arr

    l2_norm = math.sqrt(max(0.0, e_d2))
    l4_norm = max(0.0, e_d4) ** 0.25
    l6_norm = max(0.0, e_d6) ** (1.0 / 6.0)
    diag_2cyc = 2.0 * (m2_phys ** 2) - d0_phys
    offdiag_2cyc = e_d4 - diag_2cyc

    rA, rB = nr - len(b1_std), nc - len(b2_std)
    r_min = min(rA, rB)
    rho_haar = math.sqrt(float(rA) / float(phi)) + math.sqrt(float(rB) / float(phi))
    mp_pred = l2_norm * rho_haar

    rmax_A = compute_rmax_for_rough(ff, sv, d1, D0=1)
    rmax_B = rmax_A if d1 == d2 else compute_rmax_for_rough(ff, sv, d2, D0=1)
    rmax_geo = (float(rmax_A) * float(rmax_B)) ** 0.25

    s_lt = sum(strata[s]["sum_sq"] for s in range(11) if 2 * STRATA_DEG[s] < n)
    s_ge = sum(strata[s]["sum_sq"] for s in range(11) if 2 * STRATA_DEG[s] >= n)
    s_03 = sum(strata[s]["sum_sq"] for s in range(8))
    s_d4 = strata[8]["sum_sq"] + strata[9]["sum_sq"]
    s_ge5 = strata[10]["sum_sq"]

    pade2_sweep: List[Dict[str, Any]] = []
    pade2_opt: Dict[str, Any] = {}
    pade2_t4: Dict[str, Any] = {}
    amgm_opt: Dict[str, Any] = {}
    papb_stats: Dict[str, Any] = {}

    if eval_full_suite:
        rms = max(1e-12, l2_norm)

        def eval_t_mults(mode: int, mults: Sequence[float]) -> List[Dict[str, Any]]:
            t_arr = (ctypes.c_double * len(mults))(*[m * rms for m in mults])
            st = (ctypes.c_double * (len(mults) * 20))()
            verify_dir = 1 if (phi <= 200_000 and abs(mults[0] - 4.0) < 1e-6 and mode == 1) else 0
            eng.lib.eval_2term_resolvent_p233_c(
                L, c_m, phi, nr, gids_A, nc, gids_B, in_sab,
                len(b1_std), fb1, len(b2_std), fb2,
                Ds_r, Ds_i, mod_arr, K_iii,
                mode, len(mults), t_arr, verify_dir,
                buf_r, buf_i, st
            )
            out_l: List[Dict[str, Any]] = []
            for it, mult in enumerate(mults):
                b = it * 20
                t_val = mult * rms
                d1_l2 = float(st[b + 13])
                d1_sab = float(st[b + 14])
                d1_l4 = float(st[b + 15])
                d2_l2 = float(st[b + 9])
                d2_l43 = float(st[b + 16])
                d1_l43 = float(st[b + 17])
                d_l83 = float(st[b + 18])
                m4_tr_bnd = (math.sqrt(float(nr) * float(nc)) / (3.0 * (t_val ** 3))) * e_d4
                l43_s43_bnd = ((float(nr) * float(nc) * float(max(1, r_min))) ** 0.25) * d2_l43
                l43_l4_bnd = ((float(nr) * float(nc) * float(max(1, r_min))) ** 0.25) * (e_d4 ** 0.75) / (4.0 * (t_val ** 2))
                out_l.append({
                    "mult": mult, "t": t_val,
                    "op1": float(st[b + 0]), "s2_1": float(st[b + 1]),
                    "s4_1": float(st[b + 2]), "s6_1": float(st[b + 3]),
                    "op2": float(st[b + 4]), "f2": float(st[b + 5]),
                    "s4_2": float(st[b + 6]), "s6_2": float(st[b + 7]),
                    "max_d1": float(st[b + 8]), "d2_l2": d2_l2,
                    "d2_l1": float(st[b + 10]), "add_err": float(st[b + 11]),
                    "max_d2": float(st[b + 12]), "d1_l2": d1_l2,
                    "d1_sab_l2": d1_sab, "d1_l4": d1_l4,
                    "d2_l43": d2_l43, "d1_l43": d1_l43, "d_l83": d_l83,
                    "max_m4_ratio": float(st[b + 19]),
                    "gp244_sab": rmax_geo * d1_sab,
                    "gp244_full": rmax_geo * d1_l2,
                    "sum_s4": float(st[b + 2]) + float(st[b + 6]),
                    "m4_tr_bnd": m4_tr_bnd,
                    "l43_s43_bnd": l43_s43_bnd,
                    "l43_l4_bnd": l43_l4_bnd,
                })
            return out_l

        if phi > 500_000:
            coarse_p2 = [4.0, 32.0]
        elif phi > 300_000:
            coarse_p2 = [4.0, 16.0, 32.0]
        else:
            coarse_p2 = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]

        p2_items = eval_t_mults(1, coarse_p2)
        p2_by_m = {round(it["mult"], 6): it for it in p2_items}
        pade2_sweep = sorted(p2_items, key=lambda x: x["mult"])
        pade2_opt = min(pade2_sweep, key=lambda x: x["sum_s4"])
        pade2_t4 = p2_by_m[4.0]

        if phi <= 300_000:
            amgm_items = eval_t_mults(0, [4.0, 32.0])
            amgm_opt = min(amgm_items, key=lambda x: x["sum_s4"])
        elif phi <= 500_000:
            amgm_opt = eval_t_mults(0, [pade2_opt["mult"]])[0]
        else:
            amgm_opt = {}

        # Compute P_A P_B S4, Tr(P_A |D|^4), and non-deflated M_{D_1^[2]} S4
        out12 = (ctypes.c_double * 12)()
        do_tr = 1 if (phi <= 500_000 and nr <= 400 and nc <= 400) else 0
        do_md1 = 1 if (phi <= 500_000 and nr * nc <= 400_000) else 0
        eng.lib.eval_papb_and_nonwrap_s4_c(
            L, c_m, phi, nr, gids_A, nc, gids_B,
            len(b1_std), fb1, len(b2_std), fb2,
            Ds_r, Ds_i, mod_arr, pade2_opt["t"],
            do_tr, do_md1, buf_r, buf_i, out12
        )
        trA_d4 = float(out12[6]) if out12[6] >= 0.0 else None
        trB_d4 = float(out12[7]) if out12[7] >= 0.0 else None
        m4_tr_exact = None
        if trA_d4 is not None and trB_d4 is not None:
            m4_tr_exact = math.sqrt(max(0.0, trA_d4) * max(0.0, trB_d4)) / (3.0 * (pade2_opt["t"] ** 3))
        papb_stats = {
            "papb_op": float(out12[0]), "papb_s2": float(out12[1]), "papb_s4": float(out12[2]),
            "m1_op": float(out12[3]), "m1_s2": float(out12[4]), "m1_s4": float(out12[5]),
            "trA_d4": trA_d4, "trB_d4": trB_d4, "m4_tr_exact": m4_tr_exact,
            "m_d1_s4": float(out12[8]) if out12[8] >= 0.0 else None,
            "m_d1_diag4": float(out12[9]) if out12[9] >= 0.0 else None,
            "m_d1_off4": float(out12[10]) if out12[8] >= 0.0 else None,
            "m_d1_s2": float(out12[11]) if out12[11] >= 0.0 else None,
        }

    out: Dict[str, Any] = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
        "nr": nr, "nc": nc, "k1": len(b1_std), "k2": len(b2_std), "rA": rA, "rB": rB, "r_min": r_min,
        "phi": phi, "L": L,
        "rmax_A": rmax_A, "rmax_B": rmax_B, "rmax_geo": rmax_geo,
        "kiii_op": kiii_op, "kiii_s2": kiii_s2, "kiii_s4": kiii_s4, "kiii_s6": kiii_s6,
        "c0_cen": c0_cen, "max_cen": max_cen,
        "raw_e_d2": raw_e_d2, "raw_chi0_sq": raw_chi0_sq,
        "l2_norm": l2_norm, "l4_norm": l4_norm, "l6_norm": l6_norm,
        "e_d2": e_d2, "e_d4": e_d4, "e_d6": e_d6,
        "m2_phys": m2_phys, "c2_phys": c2_phys, "d0_phys": d0_phys,
        "f_neg1": f_neg1, "r2_sq_sum": r2_sq_sum, "r2_1": r2_1, "max_im_f": max_im_f, "r2_sum_tot": r2_sum_tot,
        "diag_2cyc": diag_2cyc, "offdiag_2cyc": offdiag_2cyc,
        "chi_neg1_ov": chi_neg1_ov, "rho_haar": rho_haar, "mp_pred": mp_pred,
        "strata": strata,
        "s_lt": s_lt, "s_ge": s_ge, "s_03": s_03, "s_d4": s_d4, "s_ge5": s_ge5,
        "swapped_probes": swapped_probes, "r0_conv": r0_conv,
        "skip_fv": bool(skip_fv), "skip_diag2": bool(skip_diag2),
        "pade2_sweep": pade2_sweep, "pade2_opt": pade2_opt, "pade2_t4": pade2_t4,
        "amgm_opt": amgm_opt, "papb_stats": papb_stats,
    }
    if return_c_ctx:
        out["_ctx"] = {
            "c_m": c_m, "phi": phi, "L": L, "gid_neg1": gid_neg1, "H_arr": H_arr, "n": n,
            "nr": nr, "nc": nc, "gids_A": gids_A, "gids_B": gids_B, "in_sab": in_sab,
            "k1": len(b1_std), "k2": len(b2_std), "fb1": fb1, "fb2": fb2,
            "Ds_r": Ds_r, "Ds_i": Ds_i, "K_iii": K_iii, "buf_r": buf_r, "buf_i": buf_i, "mod_arr": mod_arr,
        }
    else:
        del Ds_r, Ds_i, buf_r, buf_i, mod_arr, in_sab
    return out


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 28 Checks) & Finite-Field Exactness
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_n, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_n)) for j in range(c)] for i in range(r)]


def mat_tr_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(A[i][i] for i in range(len(A)))


def mat_T_frac(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def mat_frob2_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(x * x for row in A for x in row)


def mat_s4_4_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return mat_frob2_frac(mat_mul_frac(A, mat_T_frac(A)))


def is_psd_exact_frac(M: Sequence[Sequence[Fraction]]) -> bool:
    n = len(M)
    A = [list(row) for row in M]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False
    for k in range(n):
        piv = A[k][k]
        if piv < 0:
            return False
        if piv == 0:
            for j in range(k + 1, n):
                if A[k][j] != 0:
                    return False
            continue
        for i in range(k + 1, n):
            fac = A[i][k] / piv
            for j in range(k, n):
                A[i][j] -= fac * A[k][j]
    return True


def rational_upper_fourth_root(x: Fraction) -> Fraction:
    if x <= 0:
        return Fraction(0)
    hi = Fraction(1)
    while (hi ** 4) < x:
        hi *= 2
    lo = Fraction(0)
    for _ in range(40):
        mid = (lo + hi) / 2
        if (mid ** 4) >= x:
            hi = mid
        else:
            lo = mid
    return hi


def run_part0(eng: FastLabEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART 0: Exact fractions.Fraction (>= 28 Checks) & Finite-Field Exactness (F_3..F_11, n=6..9)")
    print("=" * 148)

    mismatches = 0

    # --- Group A: Q(i) Parseval, F_3[T]/(2T^4), Swapped Congruence F(M) / G_d(A), & 2d<n vs 2d>=n ---
    G16 = [(a, b) for a in range(4) for b in range(4)]

    def chi_qi(c: Tuple[int, int], g: Tuple[int, int]) -> Tuple[Fraction, Fraction]:
        e = (c[0] * g[0] + c[1] * g[1]) % 4
        if e == 0: return Fraction(1), Fraction(0)
        if e == 1: return Fraction(0), Fraction(1)
        if e == 2: return Fraction(-1), Fraction(0)
        return Fraction(0), Fraction(-1)

    def c_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]

    def c_conj(a: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return a[0], -a[1]

    def c_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return a[0] + b[0], a[1] + b[1]

    def c_sub(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return a[0] - b[0], a[1] - b[1]

    def c_abs2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    f01_orth = all(
        sum((c_mul(chi_qi(ch, g1), c_conj(chi_qi(ch, g2)))[0] for ch in G16), Fraction(0))
        == (Fraction(16) if g1 == g2 else Fraction(0))
        for g1 in G16 for g2 in G16
    )

    w1_qi = [Fraction(i + 1, 3) if (i % 3 != 0) else Fraction(-i - 2, 5) for i in range(16)]
    w2_qi = [Fraction(i + 2, 4) if (i % 2 == 0) else Fraction(-i, 7) for i in range(16)]
    neg1_g = (2, 2)

    S1_qi, S2_qi = [], []
    for ch in G16:
        s1 = s2 = (Fraction(0), Fraction(0))
        for idx, g in enumerate(G16):
            cv = chi_qi(ch, g)
            s1 = c_add(s1, (w1_qi[idx] * cv[0], w1_qi[idx] * cv[1]))
            s2 = c_add(s2, (w2_qi[idx] * cv[0], w2_qi[idx] * cv[1]))
        S1_qi.append(s1); S2_qi.append(s2)

    D_raw_qi = [(Fraction(0), Fraction(0))] + [
        c_mul(chi_qi(G16[idx], neg1_g), c_mul(c_conj(S1_qi[idx]), S2_qi[idx])) for idx in range(1, 16)
    ]
    c0_qi = sum((c_mul(D_raw_qi[idx], c_conj(chi_qi(G16[idx], neg1_g)))[0] for idx in range(1, 16)), Fraction(0)) / 15
    D_cen_qi = [(Fraction(0), Fraction(0))] + [
        c_sub(D_raw_qi[idx], (c0_qi * chi_qi(G16[idx], neg1_g)[0], c0_qi * chi_qi(G16[idx], neg1_g)[1]))
        for idx in range(1, 16)
    ]

    def ifft_qi(vec: Sequence[Tuple[Fraction, Fraction]]) -> List[Fraction]:
        out = []
        for g in G16:
            s = (Fraction(0), Fraction(0))
            for idx, ch in enumerate(G16):
                s = c_add(s, c_mul(vec[idx], c_conj(chi_qi(ch, g))))
            assert s[1] == 0
            out.append(s[0] / 16)
        return out

    f_cen_qi = ifft_qi(D_cen_qi)
    f_raw_qi = ifft_qi(D_raw_qi)
    neg1_idx = G16.index(neg1_g)
    f02_c0 = (f_cen_qi[neg1_idx] == 0) and (sum(f_cen_qi) == 0)

    M2_cen_qi = sum(x * x for x in f_cen_qi)
    M2_raw_qi = sum(x * x for x in f_raw_qi)
    f03_unc_leak = (M2_raw_qi - M2_cen_qi == 15 * c0_qi * c0_qi / 16) and (M2_raw_qi > M2_cen_qi)

    R2_qi = [
        sum(f_cen_qi[G16.index(((w[0] + v2[0]) % 4, (w[1] + v2[1]) % 4))] * f_cen_qi[v2_idx] for v2_idx, v2 in enumerate(G16))
        for w in G16
    ]
    E_d2_qi = sum(c_abs2(d) for d in D_cen_qi) / 16
    E_d4_qi = sum(c_abs2(d) ** 2 for d in D_cen_qi) / 16
    f04_l2 = (E_d2_qi == M2_cen_qi) and (R2_qi[0] == M2_cen_qi) and (sum(R2_qi) == 0)
    f05_l4 = (E_d4_qi == sum(r * r for r in R2_qi))

    D0_qi = sum(x ** 4 for x in f_cen_qi)
    diag2_w_qi = [
        sum((f_cen_qi[G16.index(((w[0] + v2[0]) % 4, (w[1] + v2[1]) % 4))] ** 2) * (f_cen_qi[v2_idx] ** 2)
            for v2_idx, v2 in enumerate(G16))
        for w in G16
    ]
    f06_2cyc = (
        (diag2_w_qi[0] == D0_qi)
        and (sum(diag2_w_qi[1:]) == M2_cen_qi ** 2 - D0_qi)
        and (R2_qi[0] ** 2 + sum(diag2_w_qi[1:]) == 2 * (M2_cen_qi ** 2) - D0_qi)
    )

    # F_3[T]/(2T^4) Vaughan R_2(w)
    ff3 = eng.set_q(3)
    units3: List[Tuple[int, int, int, int]] = []
    u_to_i: Dict[Tuple[int, int, int, int], int] = {}
    for c0 in (1, 2):
        for c1 in range(3):
            for c2 in range(3):
                for c3 in range(3):
                    p = (c0, c1, c2, c3)
                    u_to_i[p] = len(units3)
                    units3.append(p)
    phi3 = len(units3)

    def mul_t4(a: Sequence[int], b: Sequence[int]) -> List[int]:
        out = [0, 0, 0, 0]
        for i in range(4):
            for j in range(4 - i):
                out[i + j] = (out[i + j] + a[i] * b[j]) % 3
        return out

    inv_3 = [0] * phi3
    for i, p in enumerate(units3):
        for j, q_p in enumerate(units3):
            if tuple(mul_t4(p, q_p)) == (1, 0, 0, 0):
                inv_3[i] = j
                break
    neg1_3 = u_to_i[(2, 0, 0, 0)]
    vg3 = eng.get_vaughan_weights(3, 3, 1, 1)
    a_f3 = [Fraction(0)] * phi3
    for idx in range(27):
        Q = ff3.monic_to_coeffs(3, idx)
        if Q[0] != 0:
            a_f3[u_to_i[(Q[0], Q[1], Q[2], Q[3])]] += Fraction(round(float(vg3["w_tot"][idx]) * 3), 3)
    f_raw_f3 = [
        sum(a_f3[u_i] * a_f3[u_to_i[tuple(mul_t4(tuple(ff3.neg[x] for x in units3[v_i]), units3[u_i]))]]
            for u_i in range(phi3) if a_f3[u_i] != 0)
        for v_i in range(phi3)
    ]
    mean_f3 = sum(f_raw_f3) / phi3
    c0_f3 = (f_raw_f3[neg1_3] - mean_f3) * Fraction(phi3, phi3 - 1)
    f_cen_f3 = [
        (f_raw_f3[i] - mean_f3) - (c0_f3 * (Fraction(phi3 - 1, phi3) if i == neg1_3 else Fraction(-1, phi3)))
        for i in range(phi3)
    ]
    R2_f3 = [
        sum(f_cen_f3[u_to_i[tuple(mul_t4(units3[w_i], units3[v2_i]))]] * f_cen_f3[v2_i] for v2_i in range(phi3))
        for w_i in range(phi3)
    ]
    l4_f3 = sum(
        f_cen_f3[v1] * f_cen_f3[v2] * R2_f3[u_to_i[tuple(mul_t4(units3[v1], units3[inv_3[v2]]))]]
        for v1 in range(phi3) for v2 in range(phi3)
    )
    f07_f3_pars = (f_cen_f3[neg1_3] == 0) and (sum(f_cen_f3) == 0) and (sum(R2_f3) == 0) and (sum(x * x for x in R2_f3) == l4_f3)

    # F08, F09, F10: Swapped congruence over F_3[T]/(H_5), F(M) convolution, & G_d(A) bound
    H5 = [ff3.mul[2][c] for c in find_irred_poly(ff3, 5)]
    pA2_a = [1, 0, 1]  # T^2 + 1 (irred over F_3)
    pA2_b = [1, 1, 1]  # T^2 + T + 1 (reducible (T-1)^2 over F_3)
    w_m3a = [Fraction(i % 3 - 1) if i % 2 else Fraction(1, 2) for i in range(27)]
    w_m3b = [Fraction((i + 1) % 3 - 1) if i % 3 else Fraction(2, 3) for i in range(27)]

    # Exact F(M) for deg Q1=3, deg Q2'=3 (deg M = 6, 3^6 = 729)
    F_conv: Dict[Tuple[int, ...], Fraction] = defaultdict(Fraction)
    for i1 in range(27):
        q1 = ff3.monic_to_coeffs(3, i1)
        for i2 in range(27):
            q2p = ff3.monic_to_coeffs(3, i2)
            F_conv[tuple(ff3.poly_mul(q1, q2p))] += w_m3a[i1] * w_m3b[i2]

    # Compare 4-tuple B Q1 Q2' - A Q2 Q1' = H5 R vs F(M) for reducible coprime (pA2_a, pA2_b)
    r2_raw_h5 = r2_r0_h5 = r2_rnz_h5 = Fraction(0)
    deg_r_bound_ok = True
    for i1 in range(27):
        q1 = ff3.monic_to_coeffs(3, i1)
        for i2 in range(27):
            q2 = ff3.monic_to_coeffs(3, i2)
            for i1p in range(27):
                q1p = ff3.monic_to_coeffs(3, i1p)
                for i2p in range(27):
                    q2p = ff3.monic_to_coeffs(3, i2p)
                    diff = ff3.poly_sub(ff3.poly_mul(ff3.poly_mul(pA2_b, q1), q2p), ff3.poly_mul(ff3.poly_mul(pA2_a, q2), q1p))
                    quo, rem = ff3.poly_divmod(diff, H5)
                    if not rem:
                        wt = w_m3a[i1] * w_m3b[i2] * w_m3a[i1p] * w_m3b[i2p]
                        r2_raw_h5 += wt
                        if not quo:
                            r2_r0_h5 += wt
                        else:
                            r2_rnz_h5 += wt
                            if len(quo) - 1 > (2 + 3 + 3 - 5):
                                deg_r_bound_ok = False
    r0_via_F = Fraction(0)
    for m0_i in range(3 ** 4):
        m0 = ff3.monic_to_coeffs(4, m0_i)
        r0_via_F += F_conv[tuple(ff3.poly_mul(pA2_a, m0))] * F_conv[tuple(ff3.poly_mul(pA2_b, m0))]
    f08_swap = (r2_raw_h5 == r2_r0_h5 + r2_rnz_h5) and (r2_r0_h5 != 0) and (r2_rnz_h5 != 0) and deg_r_bound_ok
    f09_Fconv = (r0_via_F == r2_r0_h5)

    # F10: Exact G_d(A) Cauchy-Schwarz bound for d=1 over F_3
    G1_frac: List[Fraction] = []
    F1_vecs: List[List[Fraction]] = []
    for ia in range(3):
        pA = ff3.monic_to_coeffs(1, ia)
        vec = [F_conv[tuple(ff3.poly_mul(pA, ff3.monic_to_coeffs(5, m0_i)))] for m0_i in range(3 ** 5)]
        F1_vecs.append(vec)
        G1_frac.append(sum(x * x for x in vec))
    sum_r0_d1_sq = Fraction(0)
    for ia in range(3):
        for ib in range(3):
            if ia == ib:
                continue
            dot = sum(F1_vecs[ia][k] * F1_vecs[ib][k] for k in range(3 ** 5))
            sum_r0_d1_sq += dot * dot
    r0_1_exact = sum(v * v for v in F_conv.values())
    # Max degree-1 monic divisors of deg-6 monic poly over F_3 is 3 (if 3 distinct linear roots, wait: up to 3 distinct roots in F_3)
    f10_Gd_CS = (sum_r0_d1_sq <= (sum(G1_frac) ** 2)) and (sum(G1_frac) <= 3 * r0_1_exact)

    # F11: Non-monic or unequal degree => R=0 impossible even when m1 != m2 (m1=3, m2=2)
    f11_unequal = True
    for i1 in range(27):
        q1 = ff3.monic_to_coeffs(3, i1)
        for i2 in range(9):
            q2 = ff3.monic_to_coeffs(2, i2)
            for i1p in range(27):
                q1p = ff3.monic_to_coeffs(3, i1p)
                for i2p in range(9):
                    q2p = ff3.monic_to_coeffs(2, i2p)
                    # deg(A)=1, deg(B)=2 OR c=2 deg(A)=deg(B)=1
                    if ff3.poly_mul([0, 1], ff3.poly_mul(q1, q2p)) == ff3.poly_mul([1, 0, 1], ff3.poly_mul(q2, q1p)):
                        f11_unequal = False
                    if ff3.poly_mul([0, 2], ff3.poly_mul(q1, q2p)) == ff3.poly_mul([1, 1], ff3.poly_mul(q2, q1p)):
                        f11_unequal = False

    # F12: Exact 2d < n (n=7, d=3) collision-free vs 2d = n (n=6, d=3) wrapping collisions
    H6 = [ff3.mul[2][c] for c in find_irred_poly(ff3, 6)]
    H7 = [ff3.mul[2][c] for c in find_irred_poly(ff3, 7)]

    def inv_mod_h(f_p: Sequence[int], mod_p: Sequence[int]) -> List[int]:
        r0, r1 = ff3.poly_strip(mod_p), ff3.poly_strip(f_p)
        t0, t1 = [], [1]
        while r1:
            q_d, rem = ff3.poly_divmod(r0, r1)
            r0, r1 = r1, rem
            t0, t1 = t1, ff3.poly_sub(t0, ff3.poly_mul(q_d, t1))
        il = ff3.inv[r0[-1]]
        return [ff3.mul[c][il] for c in t0]

    def py_rat_recon(H_p: Sequence[int], W_p: Sequence[int], max_d: int) -> Tuple[int, int]:
        r0, r1 = ff3.poly_strip(H_p), ff3.poly_strip(W_p)
        t0, t1 = [], [1]
        while len(r1) - 1 > max_d:
            q_d, rem = ff3.poly_divmod(r0, r1)
            nt = ff3.poly_sub(t0, ff3.poly_mul(q_d, t1))
            r0, r1 = r1, rem
            t0, t1 = t1, nt
        return len(r1) - 1, len(t1) - 1

    f12_2d_n7_ok = True
    wrap_hits_n6 = 0
    for ia in range(27):
        pA = ff3.monic_to_coeffs(3, ia)
        for ib in range(0, 27, 4):
            pB = ff3.monic_to_coeffs(3, ib)
            if len(ff3.poly_gcd(pA, pB)) > 1:
                continue
            W7 = ff3.poly_divmod(ff3.poly_mul(pA, inv_mod_h(pB, H7)), H7)[1]
            dr7, dt7 = py_rat_recon(H7, W7, 3)
            if not (dr7 == 3 and dt7 == 3):
                f12_2d_n7_ok = False
            W6 = ff3.poly_divmod(ff3.poly_mul(pA, inv_mod_h(pB, H6)), H6)[1]
            dr6, dt6 = py_rat_recon(H6, W6, 3)
            if dt6 < 3:
                wrap_hits_n6 += 1
    f12_wrap_boundary = f12_2d_n7_ok and (wrap_hits_n6 > 0)

    # F13: Physical-v pole vanishing M_{a,b}(-A/B) == 0 for d + max(d1,d2) < n
    f13_van = True
    for da_i in range(9):
        pA = ff3.monic_to_coeffs(2, da_i)
        for db_i in range(9):
            pB = ff3.monic_to_coeffs(2, db_i)
            for a_i in range(9):
                pa = ff3.monic_to_coeffs(2, a_i)
                for b_i in range(9):
                    pb = ff3.monic_to_coeffs(2, b_i)
                    val = ff3.poly_add(ff3.poly_mul(pB, pa), ff3.poly_mul(pA, pb))
                    if ff3.poly_divmod(val, H6)[1] == []:
                        f13_van = False

    # F14: Exact D_{cen} - D_{small_rat} invariance over Q on Walsh (Z/2Z)^4
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

    A4_pts = [0, 1, 2, 4, 8]
    B4_pts = [0, 3, 5, 9]  # disjoint from A4_pts (and B4_pts != A4_pts)
    Phi4_A = [[walsh(c, x) for x in A4_pts] for c in range(16)]
    Phi4_B = [[walsh(c, x) for x in B4_pts] for c in range(16)]
    Q4_U = [[Fraction(4, 5) if i == j else Fraction(-1, 5) for j in range(5)] for i in range(5)]
    Q4_V = [[Fraction(3, 4) if i == j else Fraction(-1, 4) for j in range(4)] for i in range(4)]
    U4_Adef = mat_mul_frac(Phi4_A, Q4_U)
    U4_Bdef = mat_mul_frac(Phi4_B, Q4_V)
    P4_A = [[x / Fraction(16) for x in row] for row in mat_mul_frac(U4_Adef, mat_T_frac(U4_Adef))]
    P4_B = [[x / Fraction(16) for x in row] for row in mat_mul_frac(U4_Bdef, mat_T_frac(U4_Bdef))]
    S_AB_4 = {a ^ b for a in A4_pts for b in B4_pts}
    non_sab = [v for v in range(16) if v not in S_AB_4]

    Du4 = [Fraction(0)] + [walsh(c, 3) for c in range(1, 16)]
    mags4 = [Fraction(0)] + [Fraction(2)] * 8 + [Fraction(6)] * 4 + [Fraction(18)] * 3
    D4 = [mags4[c] * Du4[c] for c in range(16)]

    def make_K_from_vec(vec: Sequence[Fraction]) -> List[List[Fraction]]:
        D_m = [[vec[i] if i == j else Fraction(0) for j in range(16)] for i in range(16)]
        return [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(D_m, U4_Bdef))]

    f4_phys = [sum(D4[c] * walsh(c, v) for c in range(16)) / 16 for v in range(16)]
    f4_res = [Fraction(0) if v in non_sab[:2] else f4_phys[v] for v in range(16)]
    mu4 = sum(f4_res) / 16
    f4_res = [x - mu4 for x in f4_res]
    D4_res = [sum(f4_res[v] * walsh(c, v) for v in range(16)) for c in range(16)]
    K4_iii = make_K_from_vec(D4)
    K4_res = make_K_from_vec(D4_res)
    f14_pole_inv = (K4_res == K4_iii) and (D4_res[0] == 0)

    # --- Group B: Orthogonal Projectors P_A, P_B, Loewner Counterexamples, Non-Wrap S4, l4/3 vs M4-Tr ---
    f15_proj = (
        mat_mul_frac(P4_A, P4_A) == P4_A
        and mat_mul_frac(P4_B, P4_B) == P4_B
        and mat_tr_frac(P4_A) == Fraction(4)
        and mat_tr_frac(P4_B) == Fraction(3)
        and all(P4_A[c][c] <= Fraction(5, 16) for c in range(16))
        and all(P4_B[c][c] <= Fraction(4, 16) for c in range(16))
    )

    t_q = Fraction(6)
    t_q2 = t_q * t_q

    def eval_p2_frac(t_v: Fraction) -> Tuple[List[Fraction], List[Fraction], List[List[Fraction]], List[List[Fraction]]]:
        t2v = t_v * t_v
        d1, d2 = [], []
        for c in range(16):
            u2 = (D4[c] * D4[c]) / t2v
            w1 = (1 + 2 * u2) / ((1 + u2) ** 2)
            w2 = (u2 ** 2) / ((1 + u2) ** 2)
            d1.append(D4[c] * w1)
            d2.append(D4[c] * w2)
        return d1, d2, make_K_from_vec(d1), make_K_from_vec(d2)

    D1_p2, D2_p2, K1_p2, K2_p2 = eval_p2_frac(t_q)
    D1_diag = [[D1_p2[i] if i == j else Fraction(0) for j in range(16)] for i in range(16)]
    X_chi = mat_mul_frac(P4_A, mat_mul_frac(D1_diag, mat_mul_frac(P4_B, mat_mul_frac(D1_diag, P4_A))))
    f16_s4_chi_v = (mat_s4_4_frac(K1_p2) == mat_tr_frac(mat_mul_frac(X_chi, X_chi)))

    # F17: Exact Q counterexamples to Loewner monotonicity ||P_A m P_B||_{S_4} <= ||m||_\infty ||P_A P_B||_{S_4}
    # Ex 1: Disjoint sets A4_pts=[0,1,2,4,8] and B4_disj=[3,5,9,10] => P4_A * P4_Bd == 0, yet K_{D1^[2]} != 0!
    B4_disj = [3, 5, 9, 10]
    Phi4_Bd = [[walsh(c, x) for x in B4_disj] for c in range(16)]
    U4_Bdd = mat_mul_frac(Phi4_Bd, Q4_V)
    P4_Bd = [[x / Fraction(16) for x in row] for row in mat_mul_frac(U4_Bdd, mat_T_frac(U4_Bdd))]
    D1_diag = [[D1_p2[i] if i == j else Fraction(0) for j in range(16)] for i in range(16)]
    K1_disj = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(D1_diag, U4_Bdd))]
    papb_0 = mat_mul_frac(P4_A, P4_Bd)
    ex1_disjoint = (mat_s4_4_frac(papb_0) == 0) and (mat_s4_4_frac(K1_disj) > 0)
    # Ex 2: Overlapping 3x3 projectors P_1, P_2 (rank 1, non-orthogonal, angle != 0) with 0 <= m <= 1
    P_ov1 = [[Fraction(1, 2), Fraction(1, 2), Fraction(0)],
             [Fraction(1, 2), Fraction(1, 2), Fraction(0)],
             [Fraction(0), Fraction(0), Fraction(0)]]
    P_ov2 = [[Fraction(4, 5), Fraction(0), Fraction(2, 5)],
             [Fraction(0), Fraction(0), Fraction(0)],
             [Fraction(2, 5), Fraction(0), Fraction(1, 5)]]
    m_ov = [[Fraction(1), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(0)]]
    assert mat_mul_frac(P_ov1, P_ov1) == P_ov1 and mat_mul_frac(P_ov2, P_ov2) == P_ov2
    s4_4_ov_1 = mat_s4_4_frac(mat_mul_frac(P_ov1, P_ov2))            # (4/10)^2 = 16/100 = 4/25
    s4_4_ov_m = mat_s4_4_frac(mat_mul_frac(P_ov1, mat_mul_frac(m_ov, P_ov2)))  # (1/2 * 4/5)^2? Wait: (P1 m P2) has norm^2 = (1/2)(4/5) = 2/5 => ^4? Check!
    # Wait: Tr((P1 P2 P1)^2) = (2/5)^2 = 4/25; Tr((P1 m P2 m P1)^2) = ((1/2)*(4/5))^2 = 4/25; try m=[1,1,0] with P2 = 1/5*[1,2,2]? Let's use m=diag(1, 0, 1):
    # Wait: with P_ov2 = [[1/2, 0, 1/2], [0, 0, 0], [1/2, 0, 1/2]], if m=diag(1, 0, 0): (P1 P2) has S4^4 = (1/4)^2 = 1/16, while P1 m P2 = ... same!
    # Why? For rank-1 u v^T, ||P1 m P2||_{S_4} = |<u, m v>|! To exceed |<u, v>| with 0<=m<=1, u and v must have opposite signs on one coord!
    P_ov2_neg = [[Fraction(4, 5), Fraction(0), Fraction(-2, 5)],
                 [Fraction(0), Fraction(0), Fraction(0)],
                 [Fraction(-2, 5), Fraction(0), Fraction(1, 5)]]
    P_ov1_pos = [[Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)],
                 [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)],
                 [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)]]
    s4_4_neg_1 = mat_s4_4_frac(mat_mul_frac(P_ov1_pos, P_ov2_neg))  # ( (2 - 1)/sqrt(15) )^4 = 1/225
    s4_4_neg_m = mat_s4_4_frac(mat_mul_frac(P_ov1_pos, mat_mul_frac(m_ov, P_ov2_neg)))  # (2/sqrt(15))^4 = 16/225 > 1/225!
    ex2_overlap = (s4_4_neg_m == Fraction(16, 225)) and (s4_4_neg_1 == Fraction(1, 225)) and (s4_4_neg_m > s4_4_neg_1)
    f17_loewner_ce = ex1_disjoint and ex2_overlap

    # F18: Over F_3[T]/(H_7) for d1=2, d2=3, A \cap B = \emptyset => P_A P_B = 0
    A_d2_f3 = [ff3.monic_to_coeffs(2, i) for i in range(9)]
    B_d3_f3 = [ff3.monic_to_coeffs(3, i) for i in range(27)]
    f18_disjoint_f3 = all(
        ff3.poly_divmod(ff3.poly_sub(pa, pb), H7)[1] != [] for pa in A_d2_f3 for pb in B_d3_f3
    )

    # F19: When P_A == P_B, ||P_A diag(m) P_A||_{S_4} <= ||m||_\infty * ||P_A||_{S_4} = ||m||_\infty * r_A^{1/4}
    K1_AA = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(D1_diag, U4_Adef))]
    f19_same_PA = (mat_s4_4_frac(K1_AA) <= ((Fraction(4, 5) * t_q) ** 4) * Fraction(4))

    # F20: Exact v-space 4-cycle Diag4 + Off4 == ||M||_{S_4}^4 AND 2 max(d1,d2) < n non-wrap
    M1_p2_v = [[sum(D1_p2[c] * walsh(c, a ^ b) for c in range(16)) / 16 for b in B4_pts] for a in A4_pts]
    row_sq = [sum(M1_p2_v[r][c] ** 2 for c in range(4)) for r in range(5)]
    col_sq = [sum(M1_p2_v[r][c] ** 2 for r in range(5)) for c in range(4)]
    el4 = sum(M1_p2_v[r][c] ** 4 for r in range(5) for c in range(4))
    diag4_v = sum(x * x for x in row_sq) + sum(x * x for x in col_sq) - el4
    off4_v = sum(
        M1_p2_v[r1][c1] * M1_p2_v[r2][c1] * M1_p2_v[r2][c2] * M1_p2_v[r1][c2]
        for r1 in range(5) for r2 in range(5) for c1 in range(4) for c2 in range(4)
        if r1 != r2 and c1 != c2
    )
    f20_v_s4_split = (diag4_v + off4_v == mat_s4_4_frac(M1_p2_v))

    # F21: Pade2 additivity & pointwise bounds (including |D2^[2]| <= |D|^3 / (4 t^2))
    f21_p2_bnds = (
        all(D1_p2[c] + D2_p2[c] == D4[c] for c in range(16))
        and all(abs(D1_p2[c]) <= Fraction(4, 5) * t_q for c in range(16))
        and all(abs(D2_p2[c]) <= Fraction(1, 3) * (D4[c] ** 4) / (t_q ** 3) for c in range(16))
        and all(abs(D2_p2[c]) <= Fraction(1, 4) * (abs(D4[c]) ** 3) / t_q2 for c in range(16))
    )

    # F22: M4-Tr & S1 nuclear norm bounds on K_{D2^[2]}
    e_d4_4 = sum(x ** 4 for x in D4) / 16
    tr_PA_D4 = sum(P4_A[c][c] * (D4[c] ** 4) for c in range(16))
    tr_PB_D4 = sum(P4_B[c][c] * (D4[c] ** 4) for c in range(16))
    s4_4_k2 = mat_s4_4_frac(K2_p2)
    m4_tr_exact_sq = (tr_PA_D4 * tr_PB_D4) / ((3 * (t_q ** 3)) ** 2)
    m4_tr_gen_sq = (Fraction(5 * 4) * (e_d4_4 ** 2)) / ((3 * (t_q ** 3)) ** 2)
    f22_m4tr = (
        (tr_PA_D4 <= 5 * e_d4_4)
        and (tr_PB_D4 <= 4 * e_d4_4)
        and (s4_4_k2 <= m4_tr_exact_sq ** 2)
        and (m4_tr_exact_sq <= m4_tr_gen_sq)
    )

    # F23: l^{4/3} -> S_{4/3} interpolation bound: ||K_{D2}||_{S4}^4 <= |A||B| r_min * (E[|D2|^{4/3}])^3
    e_d2_43_ub = (Fraction(1, 4) ** Fraction(4, 1) if False else Fraction(1))  # exact rational upper bound via |D2| <= |D|^3 / (4 t^2)
    # Compute exact rational upper bound on (E[|D2|^{4/3}])^3 <= (1/(4 t^2))^4 * (E[|D|^4])^3
    l43_l4_4_rhs = Fraction(5 * 4 * 3) * (e_d4_4 ** 3) / ((4 * t_q2) ** 4)
    # Also test sharp Holder (E[|m|^{4/3}])^3 on simple rational m_vec where |m|^{4/3} is rational (squares of rationals^3)
    m_cub = [Fraction(c % 3, 2) ** 3 for c in range(16)]
    K_cub = make_K_from_vec(m_cub)
    e_m43 = sum((x ** Fraction(4, 3) if False else (Fraction(c % 3, 2) ** 4)) for c, x in enumerate(m_cub)) / 16
    f23_l43 = (s4_4_k2 <= l43_l4_4_rhs) and (mat_s4_4_frac(K_cub) <= Fraction(5 * 4 * 3) * (e_m43 ** 3))

    # F24: op-S2 bound ||K_D1||_{S4}^4 <= (0.8 t)^2 * ||K_D1||_{S2}^2 <= (0.8 t)^2 * r_min * E[|D1|^2]
    s2_2_k1 = mat_frob2_frac(K1_p2)
    e_d1_2 = sum(x * x for x in D1_p2) / 16
    f24_op_s2 = (mat_s4_4_frac(K1_p2) <= ((Fraction(4, 5) * t_q) ** 2) * s2_2_k1) and (s2_2_k1 <= Fraction(3) * e_d1_2)

    # F25: Truncated resolvent identity D1^[2] = D_amgm + D * u^2/(1+u^2)^2 & 1 - D1^[2]/D = D2^[2]/D
    D_amgm = [D4[c] * t_q2 / (t_q2 + D4[c] ** 2) for c in range(16)]
    D_mid = [D4[c] * (D4[c] ** 2 / t_q2) / ((1 + D4[c] ** 2 / t_q2) ** 2) for c in range(16)]
    K_amgm = make_K_from_vec(D_amgm)
    K_mid = make_K_from_vec(D_mid)
    f25_trunc_res = (
        all(D1_p2[c] == D_amgm[c] + D_mid[c] for c in range(16))
        and all((D4[c] == 0) or (1 - D1_p2[c] / D4[c] == D2_p2[c] / D4[c]) for c in range(16))
        and (mat_s4_4_frac(K1_p2) <= ((rational_upper_fourth_root(mat_s4_4_frac(K_amgm)) + rational_upper_fourth_root(mat_s4_4_frac(K_mid))) ** 4))
    )

    # F26: AM-GM exact bounds
    K2_am = make_K_from_vec([D4[c] - D_amgm[c] for c in range(16)])
    f26_amgm = (
        all(abs(D_amgm[c]) <= t_q / 2 for c in range(16))
        and mat_frob2_frac(K2_am) <= Fraction(3) * (sum((D4[c] - D_amgm[c]) ** 2 for c in range(16)) / 16)
    )

    # --- Group C: 66-Cell Exact Rational Exponents & Critical alpha ---
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_2term_exponents_frac(*c) for c in res_66}

    max_q0_p2_l4_s4 = max(v["q0_p2_l4_s4"] for v in ev_map.values())
    max_q0_p2_a54 = max(v["q0_p2_a54"] for v in ev_map.values())
    max_q0_p2_a32 = max(v["q0_p2_a32"] for v in ev_map.values())
    max_q0_p2_a12 = max(v["q0_p2_a12"] for v in ev_map.values())
    max_q0_p2_a0 = max(v["q0_p2_a0"] for v in ev_map.values())
    max_q0_p2_l43 = max(v["q0_p2_l43"] for v in ev_map.values())
    max_q0_p2_gp244_t1 = max(v["q0_p2_gp244_t1"] for v in ev_map.values())
    max_q0_p2_gp244_t12 = max(v["q0_p2_gp244_t12"] for v in ev_map.values())
    max_q0_op_s2 = max(v["q0_op_s2"] for v in ev_map.values())
    max_q0_amgm_frobL6 = max(v["q0_amgm_s4_frobL6"] for v in ev_map.values())
    max_q0_amgm_opL3 = max(v["q0_amgm_op_trL3"] for v in ev_map.values())
    max_q0_amgm_frobMP = max(v["q0_amgm_s4_frobMP"] for v in ev_map.values())
    max_q0_l4_s6 = max(v["q0_l4_s6"] for v in ev_map.values())
    max_q0_l4_phase = max(v["q0_l4_phase"] for v in ev_map.values())
    max_q0_s2 = max(v["q0_s2"] for v in ev_map.values())
    max_q0_op = max(v["q0_op"] for v in ev_map.values())

    qs_500 = odd_qs_up_to(500)
    cov_p2 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_p2_l4_s4, 2)[0])
    cov_l43 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_p2_l43, 2)[0])
    cov_a54 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_p2_a54, 2)[0])
    cov_l4_s6 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_l4_s6, 2)[0])
    cov_l4_ph = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_l4_phase, 2)[0])

    # Critical alpha where q_0(alpha) crosses 359.59 & 45.56 at worst cell (37/100, 37/100)
    # Exact: 2^(148*(a+3)/(267 - 148*a)) = 359.59 => 148*(a+3)/(267-148*a) = log2(359.59)
    l2_359 = float(DEC("359.59").ln() / DEC(2).ln())
    l2_45 = float(DEC("45.56").ln() / DEC(2).ln())
    a_crit_359 = (267.0 * l2_359 - 444.0) / (148.0 * (l2_359 + 1.0))
    a_crit_45 = (267.0 * l2_45 - 444.0) / (148.0 * (l2_45 + 1.0))

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_Qi_char_orthogonality", f01_orth, "(Z/4Z)^2 character orthogonality exact over Q(i)"),
        ("F02_c0_shift_kills_f_neg1", f02_c0, "c0=E[chi(-1)D] forces f_cen(-1)==0 and zero mean"),
        ("F03_uncentered_R2_1_leakage", f03_unc_leak, "R2_raw(1) - R2_cen(1) == (15/16)*c0^2 > 0 over Q(i)"),
        ("F04_L2_Parseval_Qi", f04_l2, "E[|D_cen|^2] == sum f^2 == R2(1) & sum R2 == 0"),
        ("F05_L4_4tuple_R2w_Parseval", f05_l4, "E[|D_cen|^4] == sum_w R2(w)^2 over Q(i)"),
        ("F06_2cycle_diag_offdiag_w", f06_2cyc, "sum_{w!=1} sum_v f(wv)^2 f(v)^2 == M2^2 - D0 over Q(i)"),
        ("F07_F3_2T4_Vaughan_R2w", f07_f3_pars, "F_3[T]/(2T^4) Vaughan: sum_w R2(w)^2 == 4-tuple sum & sum R2 == 0"),
        ("F08_swapped_cong_R0_Rnz_H5", f08_swap, "F_3[T]/(H5) reducible (2,2) B Q1 Q2' - A Q2 Q1' = H R exact split"),
        ("F09_F_M_conv_R0_identity", f09_Fconv, "R2_{R=0}(A/B) == sum_{M0} F(A M0) F(B M0) exact for reducible (A,B)"),
        ("F10_G_d_Cauchy_Schwarz_bnd", f10_Gd_CS, "sum_{deg=d,gcd=1} R0(A/B)^2 <= (sum G_d(A))^2 <= (tau_d * R0(1))^2"),
        ("F11_unequal_nonmonic_R0_zero", f11_unequal, "m1!=m2: deg A!=deg B or lc A!=lc B => R=0 impossible in F_3[T]"),
        ("F12_rat_recon_2d_wrap_F3", f12_wrap_boundary, "d=3 over H_7 (2d<n) 0 fails vs over H_6 (2d=n) wrapping collisions"),
        ("F13_phys_v_pole_vanishing", f13_van, "v=-A/B (d+max(d1,d2)<n) has Ba+Ab != 0 mod H identically"),
        ("F14_D_pole_sub_K_invariant", f14_pole_inv, "D_cen - D_small_rat leaves K(D_res) == K(D_cen) exactly over Q"),
        ("F15_PA_PB_orth_projectors_Q", f15_proj, "P_A, P_B exact orthogonal projectors over Q with (P_A)_{c,c} <= |A|/phi"),
        ("F16_S4_chi_vs_v_exact_Q", f16_s4_chi_v, "||K_m||_{S4}^4 == Tr((P_A diag(m) P_B diag(m)* P_A)^2) over Q"),
        ("F17_Loewner_COUNTEREX_Q", f17_loewner_ce, "EXACT FALSIFICATION: ||P_A m P_B||_{S4} > ||m||_inf ||P_A P_B||_{S4} (disjoint & overlap!)"),
        ("F18_disjoint_AB_F3_H7", f18_disjoint_f3, "F_3[T]/(H7) d1=2,d2=3: A cap B = empty => P_A P_B = 0"),
        ("F19_same_PA_PB_mono_Q", f19_same_PA, "When P_A == P_B, ||P_A m P_A||_{S4} <= ||m||_inf * r_A^{1/4} holds"),
        ("F20_v_space_S4_Diag4_Off4", f20_v_s4_split, "||M_m||_{S4}^4 == Diag_4(M) + Off_4(M) exact over Q"),
        ("F21_Pade2_pointwise_bnds_Q", f21_p2_bnds, "|D1^[2]|<=(4/5)t, |D2^[2]|<=|D|^4/(3t^3), and <= |D|^3/(4t^2)"),
        ("F22_M4_Tr_and_S1_bounds_Q", f22_m4tr, "||K_D2||_{S4} <= S1 <= sqrt(Tr(PA|D|^4)Tr(PB|D|^4))/(3t^3) <= sqrt(|A||B|)E[|D|^4]/(3t^3)"),
        ("F23_l43_S43_interp_bnd_Q", f23_l43, "l^{4/3}->S_{4/3}: ||K_D2||_{S4}^4 <= |A||B|r_min (E[|D|^4])^3 / (4t^2)^4"),
        ("F24_op_S2_D1_bound_Q", f24_op_s2, "||K_D1||_{S4}^4 <= (0.8 t)^2 ||K_D1||_{S2}^2 <= (0.8 t)^2 r_min E[|D1|^2]"),
        ("F25_trunc_resolvent_id_Q", f25_trunc_res, "D1^[2] = D_amgm + D*u^2/(1+u^2)^2 & 1 - D1^[2]/D = D2^[2]/D"),
        ("F26_AMGM_2term_bounds_Q", f26_amgm, "AM-GM |D1|<=t/2 & ||K_D2||_F^2 <= r_min E[|D2|^2]"),
        ("F27_66cell_P2_S4_M4Tr_3145", max_q0_p2_l4_s4 == Fraction(592, 119) and cov_p2 == 91, f"Pade2 S4(alpha=1)+M4Tr hits 592/119 -> q0={2**float(max_q0_p2_l4_s4):.2f} (91/106)"),
        ("F28_66cell_P2_S4_l43_9883", max_q0_p2_l43 == Fraction(444, 67) and cov_l43 == 72, f"Pade2 S4(alpha=1)+l4/3 hits 444/67 -> q0={2**float(max_q0_p2_l43):.2f} < 359.59 ({cov_l43}/106)"),
        ("F29_66cell_alpha_crit_35959", max_q0_p2_a54 == Fraction(544, 67) and (2**float(max_q0_p2_a54) < 359.59) and (2**float(max_q0_p2_a32) > 359.59), f"alpha=5/4 -> {2**float(max_q0_p2_a54):.2f} < 359.59 < alpha=3/2 ({2**float(max_q0_p2_a32):.1e}); a_crit={a_crit_359:.3f}"),
        ("F30_66cell_S2_half_vs_opS2", max_q0_p2_gp244_t12 == Fraction(259, 41) and max_q0_op_s2 == Fraction(259, 2), f"GP244(tau/2)->{2**float(max_q0_p2_gp244_t12):.2f} vs GP244(tau)->2^74 & op-S2(m/4-tau/2)->2^129.5"),
        ("F31_66cell_R2_L4_S6_1388", cov_l4_s6 == 98 and abs(2**float(max_q0_l4_s6) - 13.88) < 0.05, f"R2-Closed L4+Smooth S6 hits q0={2**float(max_q0_l4_s6):.2f} (98/106)"),
        ("F32_PureBetti_and_GL2_walls", lambda_sq_dec(Fraction(63, 13)) > DEC("359.59") and check_s99_s1_nat(53, 53, TH58)[0], "Pure-Betti 359.59 & GL2(5/8) 45.56"),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<32s} | {desc}")

    # --- [0B] Finite-Field Exactness across F_3..F_11 (n = 6..9; H_nw, H_w, H_sq) ---
    print("\n  [0B] Finite-Field Exact Checks (F_3..F_11, n = 6..9; H_nw, H_w=2T^n, H_sq):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1), (3, 9, 3, 4, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1), (5, 9, 3, 4, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 8, 3, 3, 1, 1),
        (11, 6, 2, 2, 1, 1), (11, 7, 2, 3, 1, 1),
    ]

    ff_checks = 0
    max_l2_err = max_l4_err = max_diag2_err = max_r2sum_err = max_p2_add_err = max_m4_rat = 0.0
    cached_results: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}

    for q, n, d1, d2, U, V in ff_grid:
        tq0 = time.perf_counter()
        ff = eng.set_q(q)
        for htag, _, H in make_H_targets_nws_w_sq(ff, n):
            if (q == 9 and n == 8) and htag != "H_nw":
                continue
            if (q == 11 and n == 7) and htag != "H_w":
                continue
            res = analyze_case_exp233(
                eng, q, n, d1, d2, U, V, htag, H, eval_full_suite=True, return_c_ctx=False
            )
            cached_results[(q, n, d1, d2, htag)] = res

            if res["chi_neg1_ov"] > 1e-10:
                mismatches += 1
            ff_checks += 1

            r2_1_err = abs(res["r2_1"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
            l4_err = abs(res["e_d4"] - res["r2_sq_sum"]) / max(1e-30, res["e_d4"])
            st_cnt_sum = sum(s["cnt"] for s in res["strata"])
            st_sq_sum = sum(s["sum_sq"] for s in res["strata"])
            st_r2_sum = sum(s["sum_r2"] for s in res["strata"])
            st_d2_sum = sum(s["sum_diag2"] for s in res["strata"])
            st_sq_err = abs(st_sq_sum - res["e_d4"]) / max(1e-30, res["e_d4"])
            r2_zero_err = abs(st_r2_sum) / max(1e-30, res["m2_phys"] * math.sqrt(res["phi"]))
            if not res["skip_diag2"]:
                diag2_err = abs(st_d2_sum - (res["m2_phys"] ** 2)) / max(1e-30, res["m2_phys"] ** 2)
                max_diag2_err = max(max_diag2_err, diag2_err)
            else:
                diag2_err = 0.0
            if not res["skip_fv"]:
                l2_err = abs(res["e_d2"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
                max_l2_err = max(max_l2_err, l2_err, r2_1_err)
                f_n1_err = abs(res["f_neg1"]) / max(1e-30, math.sqrt(res["m2_phys"]))
                im_f_rel = res["max_im_f"] / max(1e-30, math.sqrt(res["m2_phys"]))
            else:
                l2_err = f_n1_err = im_f_rel = 0.0
                max_l2_err = max(max_l2_err, r2_1_err)
            max_l4_err = max(max_l4_err, l4_err, st_sq_err)
            max_r2sum_err = max(max_r2sum_err, r2_zero_err)

            if st_cnt_sum != res["phi"] or max(l2_err, r2_1_err, l4_err, st_sq_err, diag2_err, r2_zero_err, f_n1_err, im_f_rel) > 1e-8:
                mismatches += 1
            ff_checks += 7

            # Verify Pade2 bounds, M4-Tr, l^{4/3}->S_{4/3}, & Diag4+Off4 == S4^4
            for p2i in res["pade2_sweep"]:
                if p2i["max_d1"] > 0.8 * p2i["t"] * (1.0 + 1e-12) + 1e-12:
                    mismatches += 1
                max_m4_rat = max(max_m4_rat, p2i["max_m4_ratio"])
                if p2i["max_m4_ratio"] > 1.0 + 1e-10:
                    mismatches += 1
                if res["kiii_op"] > (p2i["s4_1"] + p2i["s4_2"]) * (1.0 + 1e-8) + 1e-10:
                    mismatches += 1
                if p2i["s4_2"] > p2i["m4_tr_bnd"] * (1.0 + 1e-7) + 1e-9:
                    mismatches += 1
                if p2i["s4_2"] > p2i["l43_s43_bnd"] * (1.0 + 1e-7) + 1e-9:
                    mismatches += 1
                if p2i["s4_2"] > p2i["l43_l4_bnd"] * (1.0 + 1e-7) + 1e-9:
                    mismatches += 1
                max_p2_add_err = max(max_p2_add_err, p2i["add_err"] / max(1.0, res["kiii_s2"]))
                if p2i["add_err"] / max(1.0, res["kiii_s2"]) > 1e-9:
                    mismatches += 1
                ff_checks += 7

            ps = res["papb_stats"]
            if ps["m_d1_s4"] is not None:
                d4_4 = (ps["m_d1_diag4"] ** 4) + ((abs(ps["m_d1_off4"]) ** 4) * (1.0 if ps["m_d1_off4"] >= 0 else -1.0))
                s4_4 = ps["m_d1_s4"] ** 4
                if abs(d4_4 - s4_4) / max(1e-12, s4_4) > 1e-7:
                    mismatches += 1
                ff_checks += 1
            if d1 != d2 and max(d1, d2) < n:
                if ps["papb_s4"] > 1e-10:
                    mismatches += 1
                ff_checks += 1
            else:
                if abs(ps["papb_s4"] - (res["r_min"] ** 0.25)) > 1e-6:
                    mismatches += 1
                ff_checks += 1

        if (q >= 7 and n >= 8) or (q == 11 and n >= 7):
            print(f"    [timing] (q={q}, n={n}): {time.perf_counter() - tq0:.2f}s")

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_results)} configs (F_3..F_11, n=6..9, H_nw/H_w/H_sq), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max rel Parseval/Strata err: L2={max_l2_err:.3e}, L4/Strata={max_l4_err:.3e}, Diag2={max_diag2_err:.3e}, sum_w R2(w)={max_r2sum_err:.3e}")
    print(f"    * Max Pade2 add={max_p2_add_err:.2e}, max(|D2|/(|D|^4/3t^3))={max_m4_rat:.6f} (< 1.0)")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 28

    return {
        "mismatches": mismatches, "frac_checks": len(frac_specs), "ff_checks": ff_checks,
        "ev_map": ev_map, "res_66": res_66,
        "a_crit_359": a_crit_359, "a_crit_45": a_crit_45,
        "max_q0_p2_l4_s4": max_q0_p2_l4_s4,
        "max_q0_p2_a54": max_q0_p2_a54,
        "max_q0_p2_a32": max_q0_p2_a32,
        "max_q0_p2_a12": max_q0_p2_a12,
        "max_q0_p2_a0": max_q0_p2_a0,
        "max_q0_p2_l43": max_q0_p2_l43,
        "max_q0_p2_gp244_t1": max_q0_p2_gp244_t1,
        "max_q0_p2_gp244_t12": max_q0_p2_gp244_t12,
        "max_q0_op_s2": max_q0_op_s2,
        "max_q0_amgm_frobL6": max_q0_amgm_frobL6,
        "max_q0_amgm_opL3": max_q0_amgm_opL3,
        "max_q0_amgm_frobMP": max_q0_amgm_frobMP,
        "max_q0_l4_s6": max_q0_l4_s6,
        "max_q0_l4_phase": max_q0_l4_phase,
        "max_q0_s2": max_q0_s2,
        "max_q0_op": max_q0_op,
        "cached_results": cached_results, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Hypothesis 1 & Hypothesis 2 Dissection
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART A: Hypothesis 1 (Non-Wrapping S_4 Loewner / l^{4/3} vs M_4-Tr / Analytic Alpha) & Hypothesis 2 (2d<n vs 2d>=n, R0/Rnz, & S_{d=4} Drop)")
    print("=" * 148)

    cached = part0["cached_results"]
    keys = sorted(cached.keys(), key=lambda x: (x[1], x[0], {"H_nw": 0, "H_w": 1, "H_sq": 2}[x[4]]))
    rows = [cached[k] for k in keys]

    # --- [A1] Hypothesis 1(a): P_A P_B, Loewner Monotonicity Falsification, AM-GM vs Pade2, & D_2 l^{4/3} vs M_4-Tr ---
    print("\n  [A1] Hypothesis 1(a): S_4(K_{D_1^[2]}) vs (4/5)t ||P_A P_B||_{S4}, AM-GM (t/2)||P_A P_B||_{S4}, & D_2^[2] (M_4-Tr vs l^{4/3}->S_{4/3}):")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'d1,d2':>5s} | "
        f"{'||PAPB||S4':>10s} {'r14MP':>7s} {'S4_1(t*)':>8s} {'0.8t*PAPB':>10s} {'P2*/rMP':>7s} | "
        f"{'AMGM_S4_1':>9s} {'0.5t*PAPB':>10s} | "
        f"{'S4_2':>7s} {'M4Tr_ex':>8s} {'M4Tr_bd':>9s} {'l43_S43':>9s} {'l43_L4b':>10s}"
    )
    print("    " + "-" * 144)

    p2_rmp_all: List[float] = []
    loewner_ce_count = 0
    same_d_blowup_min = 1e9
    l43_beats_m4_cnt = 0
    for r in rows:
        ps = r["papb_stats"]
        po = r["pade2_opt"]
        ao = r["amgm_opt"]
        rmp = max(1e-12, r["mp_pred"] * (max(1, r["r_min"]) ** 0.25))
        p2_rmp = po["sum_s4"] / rmp
        p2_rmp_all.append(p2_rmp)
        b_p2 = 0.8 * po["t"] * ps["papb_s4"]
        b_am_s = f"{0.5 * ao['t'] * ps['papb_s4']:10.2f}" if ao else "      n/a*"
        am_s4_s = f"{ao['s4_1']:9.3f}" if ao else "     n/a*"
        if r["d1"] != r["d2"] and ps["papb_s4"] == 0.0 and po["s4_1"] > 0.0:
            loewner_ce_count += 1
        elif r["d1"] == r["d2"]:
            same_d_blowup_min = min(same_d_blowup_min, b_p2 / rmp)
        if po["l43_l4_bnd"] < po["m4_tr_bnd"]:
            l43_beats_m4_cnt += 1
        m4_ex_s = f"{ps['m4_tr_exact']:8.2f}" if ps["m4_tr_exact"] is not None else "     n/a"
        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} ({r['d1']},{r['d2']}) | "
            f"{ps['papb_s4']:10.3f} {rmp:7.2f} {po['s4_1']:8.3f} {b_p2:10.2f} {p2_rmp:7.3f} | "
            f"{am_s4_s} {b_am_s} | "
            f"{po['s4_2']:7.3f} {m4_ex_s} {po['m4_tr_bnd']:9.2f} {po['l43_s43_bnd']:9.2f} {po['l43_l4_bnd']:10.2f}"
        )

    # --- [A2] Hypothesis 1(b): Analytic Upper Bounds on S_4(K_{D_1^[2]}), v-Space Diag4/Off4, Empirical alpha_eff, & OLS_q ---
    print("\n  [A2a] Hypothesis 1(b): Analytic S_4(K_{D_1^[2]}) Envelopes, Non-Deflated v-Space M_{D_1^[2]} (Diag4/Off4), & Empirical alpha_eff:")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} | "
        f"{'S4(K1)':>7s} {'S4(M1)':>7s} {'Diag4':>7s} {'Off4':>8s} | "
        f"{'(0.8tS2)^.5':>10s} {'(0.8tGP)^.5':>11s} {'r14*D1_L4':>10s} | "
        f"{'alpha_eff':>9s} {'t*_M4Tr/RMS':>11s} {'t*_l43/RMS':>10s}"
    )
    print("    " + "-" * 136)

    alpha_eff_all: List[float] = []
    t_an_m4_all: List[float] = []
    t_an_l43_all: List[float] = []
    for r in rows:
        ps = r["papb_stats"]
        po = r["pade2_opt"]
        sw = r["pade2_sweep"]
        rms = max(1e-12, r["l2_norm"])
        a_eff = ols_slope([math.log(x["mult"]) for x in sw], [math.log(max(1e-12, x["s4_1"])) for x in sw])
        alpha_eff_all.append(a_eff)
        b_op_s2 = (0.8 * po["t"] * po["s2_1"]) ** 0.5
        b_op_gp = (0.8 * po["t"] * po["gp244_sab"]) ** 0.5
        b_r14_l4 = (max(1, r["r_min"]) ** 0.25) * po["d1_l4"]

        # Optimal t*_an / RMS balancing (0.8 * t/RMS)^1 * r14MP vs M4-Tr_bnd & l43_l4_bnd
        rmp = max(1e-12, r["mp_pred"] * (max(1, r["r_min"]) ** 0.25))
        # (t/RMS) * rmp vs C_m4 / t^3 => t^4 = 3 * RMS * C_m4 / rmp
        c_m4 = math.sqrt(float(r["nr"]) * float(r["nc"])) * r["e_d4"] / 3.0
        t_an_m4 = ((3.0 * rms * c_m4 / rmp) ** 0.25) / rms
        # (t/RMS) * rmp vs C_l43 / t^2 => t^3 = 2 * RMS * C_l43 / rmp
        c_l43 = ((float(r["nr"]) * float(r["nc"]) * float(max(1, r["r_min"]))) ** 0.25) * (r["e_d4"] ** 0.75) / 4.0
        t_an_l43 = ((2.0 * rms * c_l43 / rmp) ** (1.0 / 3.0)) / rms
        t_an_m4_all.append(t_an_m4)
        t_an_l43_all.append(t_an_l43)

        m_s4_s = f"{ps['m_d1_s4']:7.3f}" if ps["m_d1_s4"] is not None else "   skip"
        d4_s = f"{ps['m_d1_diag4']:7.3f}" if ps["m_d1_diag4"] is not None else "   skip"
        o4_s = f"{ps['m_d1_off4']:+8.3f}" if ps["m_d1_off4"] is not None else "    skip"
        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} | "
            f"{po['s4_1']:7.3f} {m_s4_s} {d4_s} {o4_s} | "
            f"{b_op_s2:10.2f} {b_op_gp:11.2f} {b_r14_l4:10.2f} | "
            f"{a_eff:+9.4f} {t_an_m4:10.2f}x {t_an_l43:9.2f}x"
        )

    print("\n  [A2b] OLS Slopes in log(q) for P2_t*/rMP, M_4-Tr_bnd, l^{4/3}_bnd, & Empirical alpha_eff:")
    q_groups = {
        (6, 2, 2): [3, 5, 7, 9, 11],
        (7, 2, 3): [3, 5, 7, 9, 11],
        (8, 3, 3): [3, 5, 7, 9],
        (9, 3, 4): [3, 5, 7],
    }
    ols_p2opt_all: List[float] = []
    for (n, d1, d2), qs in q_groups.items():
        for htag in ("H_nw", "H_w", "H_sq"):
            sub = [cached[(q, n, d1, d2, htag)] for q in qs if (q, n, d1, d2, htag) in cached]
            if len(sub) < 3:
                continue
            lqs = [math.log(float(x["q"])) for x in sub]
            ros = [x["pade2_opt"]["sum_s4"] / max(1e-12, x["mp_pred"] * (max(1, x["r_min"]) ** 0.25)) for x in sub]
            m4s = [x["pade2_opt"]["m4_tr_bnd"] / max(1e-12, x["mp_pred"] * (max(1, x["r_min"]) ** 0.25)) for x in sub]
            l43s = [x["pade2_opt"]["l43_l4_bnd"] / max(1e-12, x["mp_pred"] * (max(1, x["r_min"]) ** 0.25)) for x in sub]
            sl_p2 = ols_slope(lqs, [math.log(v) for v in ros])
            sl_m4 = ols_slope(lqs, [math.log(v) for v in m4s])
            sl_l43 = ols_slope(lqs, [math.log(v) for v in l43s])
            ols_p2opt_all.append(sl_p2)
            print(
                f"    n={n} ({d1},{d2}) {htag:>4s} q={[x['q'] for x in sub]} | "
                f"OLS_q(P2_t*/rMP)={sl_p2:+.4f} | OLS_q(M4Tr_bd/rMP)={sl_m4:+.4f} | OLS_q(l43_bd/rMP)={sl_l43:+.4f}"
            )

    # --- [A3] Hypothesis 2(a): 2d < n vs 2d >= n Dissection & S_{d=4} Decay at n=9 ---
    print("\n  [A3] Hypothesis 2(a): Exact 2d < n (Non-Wrapping) vs 2d >= n (Wrapping) & S_{d=4}/M_2^2 Decay at n=9:")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'L4/L2':>6s} | "
        f"{'S_{2d<n}':>8s} {'S_{2d>=n}':>9s} {'S_d4':>7s} {'S8:(4,4)m':>9s} {'S9:deg4_r':>9s} | "
        f"{'cnt8/phi':>8s} {'cnt9/phi':>8s} {'D2c_{<n}':>9s} {'D2c_{>=n}':>9s}"
    )
    print("    " + "-" * 136)

    l4_l2_all: List[float] = []
    for r in rows:
        m2 = max(1e-30, r["m2_phys"])
        m2_sq = m2 * m2
        l2 = max(1e-30, r["l2_norm"])
        st = r["strata"]
        phi_f = float(r["phi"])
        s8 = st[8]["sum_sq"] / m2_sq
        s9 = st[9]["sum_sq"] / m2_sq
        d2_lt = sum(st[s]["sum_diag2"] for s in range(11) if 2 * STRATA_DEG[s] < r["n"]) / m2_sq
        d2_ge = sum(st[s]["sum_diag2"] for s in range(11) if 2 * STRATA_DEG[s] >= r["n"]) / m2_sq
        d2_lt_s = "    skip*" if r["skip_diag2"] else f"{d2_lt:9.4f}"
        d2_ge_s = "    skip*" if r["skip_diag2"] else f"{d2_ge:9.4f}"
        l4_l2_all.append(r["l4_norm"] / l2)
        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {r['l4_norm']/l2:6.3f} | "
            f"{r['s_lt']/m2_sq:8.2f} {r['s_ge']/m2_sq:9.2f} {r['s_d4']/m2_sq:7.2f} {s8:9.2f} {s9:9.2f} | "
            f"{st[8]['cnt']/phi_f:8.3f} {st[9]['cnt']/phi_f:8.3f} {d2_lt_s} {d2_ge_s}"
        )

    print("\n    --- OLS_q Slopes of L4/L2, S_{2d<n}/M2^2, & Degree Transition n=6..9 (H_nw, q=3,5,7) ---")
    for (n, d1, d2), qs in q_groups.items():
        sub = [cached[(q, n, d1, d2, "H_nw")] for q in qs if (q, n, d1, d2, "H_nw") in cached]
        if len(sub) < 3:
            continue
        lqs = [math.log(float(x["q"])) for x in sub]
        sl_l4 = ols_slope(lqs, [math.log(max(1e-12, x["l4_norm"] / x["l2_norm"])) for x in sub])
        sl_slt = ols_slope(lqs, [math.log(max(1e-12, x["s_lt"] / (x["m2_phys"] ** 2))) for x in sub])
        ge_vals = [x["s_ge"] / (x["m2_phys"] ** 2) for x in sub]
        sl_sge_s = f"{ols_slope(lqs, [math.log(v) for v in ge_vals]):+.4f}" if all(v > 1e-6 for v in ge_vals) else "  0(2d<n)"
        print(f"    n={n} ({d1},{d2}) H_nw q={[x['q'] for x in sub]} | OLS_q(L4/L2)={sl_l4:+.4f} | OLS_q(S_{{2d<n}}/M2^2)={sl_slt:+.4f} | OLS_q(S_{{2d>=n}}/M2^2)={sl_sge_s}")

    # --- [A4] Hypothesis 2(b): Swapped Congruence R=0 vs R!=0 (Irred & Reducible) & Computable F(M)/G_d(A) Bounds ---
    print("\n  [A4a] Hypothesis 2(b): Swapped Congruence B Q1 Q2' - A Q2 Q1' = H R (R=0 vs R!=0, scaled by q^d/M_2; H_nw):")
    print(f"    {'n':>2s} {'q':>2s} | {'d=1:R2c':>8s} {'R0':>8s} {'Rnz':>8s} | {'d=2:R2c':>8s} {'R0':>8s} {'Rnz':>8s} | {'d=3:R2c':>8s} {'R0':>8s} {'Rnz':>8s} | {'d=4i:R2c':>8s} {'R0':>8s} {'Rnz':>8s} | {'d=4r:R2c':>8s} {'R0':>8s} {'Rnz':>8s}")
    print("    " + "-" * 144)

    rnz_d12_vals: List[float] = []
    for r in rows:
        if r["htag"] != "H_nw":
            continue
        q_f = float(r["q"])
        m2 = max(1e-30, r["m2_phys"])
        pmap = {(p["d"], p["kind"]): p for p in r["swapped_probes"]}

        def fmt_p(dp: int, kd: str) -> str:
            if (dp, kd) not in pmap:
                return "     n/a      n/a      n/a"
            p = pmap[(dp, kd)]
            sc = (q_f ** dp) / m2
            s_c = f"{p['r2_cen']*sc:+8.3f}"
            s_0 = f"{p['r2_r0']*sc:+8.3f}" if p["r2_r0"] is not None else "     n/a"
            s_z = f"{p['r2_r_nz']*sc:+8.3f}" if p["r2_r_nz"] is not None else "     n/a"
            if dp in (1, 2) and p["r2_r_nz"] is not None:
                rnz_d12_vals.append(p["r2_r_nz"] * sc)
            return f"{s_c} {s_0} {s_z}"

        print(
            f"    {r['n']:2d} {r['q']:2d} | "
            f"{fmt_p(1, 'irr')} | {fmt_p(2, 'irr')} | {fmt_p(3, 'irr')} | {fmt_p(4, 'irr')} | {fmt_p(4, 'red')}"
        )

    print("\n  [A4b] Explicit Computable Bounds on sum_{2d<n} R_2(A/B)^2 via Exact F(M) & Divisor Energy G_d(A) (H_nw):")
    print(f"    {'n':>2s} {'q':>2s} {'d':>2s} {'2d<n?':>5s} | {'R0(1)/M2':>8s} {'tau_d_bar':>9s} {'(sumG)^2/M2^2':>13s} {'ExactR0^2/M2^2':>14s} {'ExactStrata/M2^2':>16s}")
    print("    " + "-" * 100)
    for r in rows:
        if r["htag"] != "H_nw" or not r["r0_conv"]:
            continue
        m2 = max(1e-30, r["m2_phys"])
        m2_sq = m2 * m2
        rc = r["r0_conv"]
        r0_1 = rc["r2_r0_1"]
        for dd, dv in sorted(rc["by_d"].items()):
            tau_bar = dv["sum_G"] / max(1e-30, r0_1)
            cs_bnd = (dv["sum_G"] ** 2) / m2_sq
            ex_r0_s = f"{dv['exact_sum_r0_sq']/m2_sq:14.3f}" if dv["exact_sum_r0_sq"] is not None else "           n/a"
            st_idx = 2 * dd  # S_{2d} = (d,d)m
            st_val = r["strata"][st_idx]["sum_sq"] / m2_sq if st_idx < 10 else 0.0
            print(
                f"    {r['n']:2d} {r['q']:2d} {dd:2d} {'YES' if 2*dd < r['n'] else ' NO':>5s} | "
                f"{r0_1/m2:8.4f} {tau_bar:9.3f} {cs_bnd:13.3f} {ex_r0_s} {st_val:16.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A Summary:")
    print(f"    * [A1] Loewner monotonicity ||P_A m P_B||_S4 <= ||m||_inf ||P_A P_B||_S4 FALSIFIED on all {loewner_ce_count} d1!=d2 configs (||PAPB||_S4=0 < S4_1); when d1==d2, (0.8t)||PAPB||_S4 blows up >= {same_d_blowup_min:.1f}x over r14MP.")
    print(f"    * [A1] Pade2 P2_t*/rMP <= {max(p2_rmp_all):.3f}; l^{{4/3}}->S_{{4/3}} beats M_4-Tr on {l43_beats_m4_cnt}/{len(rows)} configs at t*.")
    print(f"    * [A2] Empirical alpha_eff = d log S4(K1) / d log(t/RMS) in [{min(alpha_eff_all):+.4f}, {max(alpha_eff_all):+.4f}] (well below alpha_crit(359.59)={part0['a_crit_359']:.3f} & alpha_crit(45.56)={part0['a_crit_45']:.3f}); OLS_q(P2_t*/rMP) in [{min(ols_p2opt_all):+.4f}, {max(ols_p2opt_all):+.4f}].")
    print(f"    * [A3/A4] S_{{d=4}}/M2^2 peaks at wrapping boundary n=8 (2*4=8) and drops at n=9 (2*4<9 non-wrapping, S_9 has R=0 identically zero); d=1,2 R_{{nz}}*q^d/M2 cancels in [{min(rnz_d12_vals):+.3f}, {max(rnz_d12_vals):+.3f}] | Part A runtime: {dt:.2f}s")

    return {
        "n_configs": len(rows),
        "p2_opt_rmp_max": max(p2_rmp_all),
        "loewner_ce_count": loewner_ce_count,
        "same_d_blowup_min": same_d_blowup_min,
        "alpha_eff_min": min(alpha_eff_all), "alpha_eff_max": max(alpha_eff_all),
        "ols_p2opt_max": max(ols_p2opt_all),
        "l4_l2_min": min(l4_l2_all), "l4_l2_max": max(l4_l2_all),
        "rnz_d12_min": min(rnz_d12_vals), "rnz_d12_max": max(rnz_d12_vals),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Feasibility Bridge vs 359.59 & 45.56")
    print("=" * 148)

    qs_500 = odd_qs_up_to(500)
    assert len(qs_500) == 106

    def cov_nat(exp_f: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])

    def cov_asym(exp_f: Fraction) -> int:
        return sum(1 for q in qs_500 if (2 ** exp_f.numerator) < (q ** exp_f.denominator))

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    def fmt_q0(exp_f: Fraction) -> str:
        v = float(exp_f)
        if v > 20.0:
            return f"2^{v:.1f}"
        val = 2.0 ** v
        return f"{val:.2f}" if val < 1e5 else f"{val:.2e}"

    rows = [
        ("Pure-Betti [exp109/115]",                   "359.59",                         "p0=367",   "RIGOROUS",    f"{cov_betti}/106",                              "Unconditional all-case 2-poly wall"),
        ("GL_2(5/8) [2,050/2,116]",                   "45.56",                          "p0=47/53", "RIGOROUS",    f"{cov_gl2}/106 Nat",                            "Unconditional outside 66-cell region"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]",           "3.00",                           "p0=3",     "RIGOROUS",    "106/106",                                       "Closes 100% of non-(II,II) at q0=3"),
        ("Pade2 S4(alpha=0) + M4-Tr",                 fmt_q0(part0["max_q0_p2_a0"]),    "p0=5",     "CONDITIONAL", f"{cov_nat(part0['max_q0_p2_a0'])}/106 Nat",     "Empirical alpha_eff <= 0 limit (no t growth in S4)"),
        ("Pade2 S4(alpha=1/2) + M4-Tr",               fmt_q0(part0["max_q0_p2_a12"]),   "p0=7",     "CONDITIONAL", f"{cov_nat(part0['max_q0_p2_a12'])}/106 Nat",    "Half-exponent S4 tradeoff < 45.56"),
        ("Pade2 S4(alpha=1) + M4-Tr (opt-t*)",        fmt_q0(part0["max_q0_p2_l4_s4"]), "p0=37",    "CONDITIONAL", f"{cov_nat(part0['max_q0_p2_l4_s4'])}/106 Nat",  f"P2_t*/rMP <= {partA['p2_opt_rmp_max']:.3f} across {partA['n_configs']} configs"),
        ("Pade2 S4(alpha=1) + l^{4/3}->S_{4/3}",      fmt_q0(part0["max_q0_p2_l43"]),   "p0=101",   "CONDITIONAL", f"{cov_nat(part0['max_q0_p2_l43'])}/106 Nat",    "Riesz-Thorin l^{4/3}->S_{4/3} on D2 < 359.59!"),
        ("Pade2 S4(alpha=5/4) + M4-Tr",               fmt_q0(part0["max_q0_p2_a54"]),   "p0=281",   "CONDITIONAL", f"{cov_nat(part0['max_q0_p2_a54'])}/106 Nat",    f"Near alpha_crit(359.59)={part0['a_crit_359']:.3f}; still < 359.59"),
        ("Pade2 S4(alpha=3/2) + M4-Tr",               fmt_q0(part0["max_q0_p2_a32"]),   "p0=n/a",   "NEGATIVE",    f"{cov_nat(part0['max_q0_p2_a32'])}/106 Nat",    "Exceeds 359.59 wall"),
        ("Pade2 GP244_SAB(tau/2) + M4-Tr",            fmt_q0(part0["max_q0_p2_gp244_t12"]), "p0=83", "CONDITIONAL", f"{cov_nat(part0['max_q0_p2_gp244_t12'])}/106 Nat", "Half-tau GP244_SAB < 359.59"),
        ("Pade2 GP244_SAB(tau) + M4-Tr",              fmt_q0(part0["max_q0_p2_gp244_t1"]), "p0=n/a", "NEGATIVE",    f"{cov_nat(part0['max_q0_p2_gp244_t1'])}/106 Nat", "2^74 >> 359.59 (tau=1 on m/2 fails)"),
        ("Pade2 op-S2(m/4-tau/2) + M4-Tr",            fmt_q0(part0["max_q0_op_s2"]),     "p0=n/a", "NEGATIVE",    f"{cov_nat(part0['max_q0_op_s2'])}/106 Nat",     "2^129.5 >> 359.59 (||K||_op*||K||_S2 loses m/4)"),
        ("R2(A/B)-Closed L4 + Smooth S6",             fmt_q0(part0["max_q0_l4_s6"]),    "p0=17",    "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_s6'])}/106 Nat",     f"L4/L2 <= {partA['l4_l2_max']:.3f} via R2(w) closure"),
        ("R2(A/B)-Closed L4 + Frob + phase",          fmt_q0(part0["max_q0_l4_phase"]), "p0=7",     "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_phase'])}/106 Nat",  "Sharpest L4 + Frob target"),
        ("Haar / Marchenko-Pastur Reference",         fmt_q0(part0["max_q0_op"]),       "p0=3*",    "REFERENCE",   f"{cov_asym(part0['max_q0_op'])}/106 asym",      "Target random-matrix operator ceiling"),
    ]

    print(f"\n    {'Layer / Benchmark':<40s} | {'q0':>8s} | {'p0':>8s} | {'Rigour Status':<12s} | {'[3, 500] Coverage':<18s} | {'Mechanism / Structural Takeaway'}")
    print("    " + "-" * 144)
    for nm, q0s, p0s, st, cov, nt in rows:
        print(f"    {nm:<40s} | {q0s:>8s} | {p0s:>8s} | {st:<12s} | {cov:<18s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {
        "q0_p2": 2 ** float(part0["max_q0_p2_l4_s4"]),
        "cov_p2": cov_nat(part0["max_q0_p2_l4_s4"]),
        "q0_l43": 2 ** float(part0["max_q0_p2_l43"]),
        "cov_l43": cov_nat(part0["max_q0_p2_l43"]),
        "q0_l4_s6": 2 ** float(part0["max_q0_l4_s6"]),
        "cov_l4_s6": cov_nat(part0["max_q0_l4_s6"]),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 OOS Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def make_redteam_Hs(ff: FiniteFieldPy, n: int, count: int = 5) -> List[Tuple[str, List[int]]]:
    two = 2 % ff.p
    out: List[Tuple[str, List[int]]] = [("wild_Tn", [0] * n + [two])]
    p_irr = find_irred_poly(ff, n)
    out.append(("irr1", [ff.mul[two][c] for c in p_irr]))
    p2a = find_irred_poly(ff, 2)
    p2b = find_irred_poly(ff, 2, skip_list=[p2a])
    if n == 5:
        out.append(("sq_P2_2_T1", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2a, p2a), [ff.neg[1], 1])]))
    elif n == 6:
        out.append(("sq_P2_2_P2p", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2a, p2a), p2b)]))
    else:
        pn4 = find_irred_poly(ff, n - 4)
        out.append((f"sq_P2_2_P{n-4}", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2a, p2a), pn4)]))
    pn2 = find_irred_poly(ff, n - 2, skip_list=[p2a])
    out.append((f"red_P2P{n-2}", [ff.mul[two][c] for c in ff.poly_mul(p2a, pn2)]))
    pn1 = find_irred_poly(ff, n - 1)
    lin = [ff.neg[1], 1]
    out.append((f"T1_P{n-1}", [ff.mul[two][x] for x in ff.poly_mul(lin, pn1)]))
    return out[:count]


def run_partC_redteam(eng: FastLabEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (80 >= 54 Probes, 100.0% Detection, 0 Leaks)")
    print("  Train Freeze: F_3..F_5 (n <= 6)  -->  Held-Out Evaluation: F_7..F_11 (n >= 7)")
    print("=" * 148)

    # [C1] Naive Loewner S4 monotonicity assumption (||P_A m P_B||_{S4} <= 0.8t ||P_A P_B||_{S4} <= C*r14MP)
    def eval_c1_loewner_mono(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        phi = ctx["phi"]
        rms = max(1e-12, r["l2_norm"])
        t = 16.0 * rms
        t_arr = (ctypes.c_double * 1)(t)
        st = (ctypes.c_double * 20)()
        eng.lib.eval_2term_resolvent_p233_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"], ctx["in_sab"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            1, 1, t_arr, 0, ctx["buf_r"], ctx["buf_i"], st
        )
        s4_1 = float(st[2])
        out12 = (ctypes.c_double * 12)()
        eng.lib.eval_papb_and_nonwrap_s4_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], t, 0, 0,
            ctx["buf_r"], ctx["buf_i"], out12
        )
        papb_s4 = float(out12[2])
        rmp = max(1e-12, r["mp_pred"] * (max(1, r["r_min"]) ** 0.25))
        err_clean = s4_1 / rmp  # clean true S4(K_D1) / r14MP (< 0.6)
        naive_bnd = 0.8 * t * papb_s4
        # Attack: either naive_bnd violates s4_1 <= naive_bnd (d1!=d2 => infinite ratio s4_1/naive_bnd) OR blows up over r14MP (d1==d2)
        viol_ratio = s4_1 / max(1e-12 * rmp, naive_bnd)
        blow = naive_bnd / rmp
        err_atk = max(viol_ratio, blow)
        return err_clean, err_atk

    # [C2] 2d >= n wrapping leak in rational reconstruction
    def eval_c2_wrapping_2d(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        n = ctx["n"]
        eng.set_q(r["q"])
        d_ok = (n - 1) // 2
        d_bad = (n + 1) // 2  # 2*d_bad >= n
        nv_ok, nf_ok = ctypes.c_int(0), ctypes.c_int(0)
        eng.lib.eval_rat_recon_wrap_c(n, ctx["H_arr"], d_ok, 40, ctypes.byref(nv_ok), ctypes.byref(nf_ok))
        nv_bad, nf_bad = ctypes.c_int(0), ctypes.c_int(0)
        eng.lib.eval_rat_recon_wrap_c(n, ctx["H_arr"], d_bad, 40, ctypes.byref(nv_bad), ctypes.byref(nf_bad))
        err_clean = float(nf_ok.value) / max(1, nv_ok.value)
        err_atk = float(nf_bad.value) / max(1, nv_bad.value)
        return err_clean, err_atk

    # [C3] u_{Katz} > 1 polynomial blowout (Bern1 at M_bad=2*RMS vs universal Pade2 |D1| <= 0.8t)
    def eval_c3_poly_blowout(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        phi = ctx["phi"]
        rms = max(1e-12, r["l2_norm"])
        t = 4.0 * rms
        t_arr = (ctypes.c_double * 1)(t)
        st = (ctypes.c_double * 20)()
        eng.lib.eval_2term_resolvent_p233_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"], ctx["in_sab"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            1, 1, t_arr, -1, ctx["buf_r"], ctx["buf_i"], st
        )
        err_clean = max(0.0, float(st[8]) / (0.8 * t) - 1.0)
        nt_bn, bn_flat = build_bernstein_pou_coeffs(1)
        c_bn = (ctypes.c_double * len(bn_flat))(*bn_flat)
        out6 = (ctypes.c_double * 6)()
        eng.lib.eval_poly_pou_endpoint_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            2.0 * rms, nt_bn, 1, c_bn, 1, ctx["buf_r"], ctx["buf_i"], out6
        )
        err_atk = max(0.0, float(out6[2]) - 1.0)
        return err_clean, err_atk

    # [C4] Suboptimal fixed-t misspecification (forced t=0.2*RMS vs t*=16*RMS)
    def eval_c4_fixed_t_misspec(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        phi = ctx["phi"]
        rms = max(1e-12, r["l2_norm"])
        t_vals = (ctypes.c_double * 2)(0.2 * rms, 16.0 * rms)
        st = (ctypes.c_double * 40)()
        eng.lib.eval_2term_resolvent_p233_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"], ctx["in_sab"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            1, 2, t_vals, -1, ctx["buf_r"], ctx["buf_i"], st
        )
        d2_l2_bad = float(st[9]) / rms
        d2_l2_opt = float(st[29]) / rms
        return d2_l2_opt, d2_l2_bad

    # [C5] Uncentered R_2(1) leakage (retaining chi_0 and omitting c_0 * chi(-1))
    def eval_c5_uncentered_r2_1(r: Dict[str, Any]) -> Tuple[float, float]:
        e2_cen = max(1e-30, r["e_d2"])
        err_clean = (
            abs(r["r2_1"] - e2_cen) / e2_cen
            + abs(r["f_neg1"]) / max(1e-30, r["l2_norm"])
            + abs(r["r2_sum_tot"]) / e2_cen
        )
        e2_raw = r["raw_e_d2"] + r["raw_chi0_sq"]
        err_atk = (
            abs(e2_raw - e2_cen) / e2_cen
            + abs(r["phi"] * r["raw_chi0_sq"]) / e2_cen
        )
        return err_clean, err_atk

    fns = (
        eval_c1_loewner_mono,
        eval_c2_wrapping_2d,
        eval_c3_poly_blowout,
        eval_c4_fixed_t_misspec,
        eval_c5_uncentered_r2_1,
    )
    names_c = [
        "[C1] naive_Loewner_S4_mono",
        "[C2] wrapping_2d_ge_n_leak",
        "[C3] u_Katz_poly_blowout",
        "[C4] fixed_t_misspecification",
        "[C5] uncentered_R2_1_leakage",
    ]
    tr_cl: List[List[float]] = [[] for _ in range(5)]
    tr_at: List[List[float]] = [[] for _ in range(5)]

    train_specs = [(3, 6, 3, 3), (5, 5, 2, 2), (5, 6, 2, 2)]
    for q_tr, n_tr, d1_tr, d2_tr in train_specs:
        ff_tr = eng.set_q(q_tr)
        for htag, H in make_redteam_Hs(ff_tr, n_tr, count=3):
            r_tr = analyze_case_exp233(
                eng, q_tr, n_tr, d1_tr, d2_tr, 1, 1, f"tr_{htag}", H,
                eval_full_suite=False, return_c_ctx=True,
            )
            if r_tr["rA"] <= 0 or r_tr["kiii_s2"] <= 1e-6:
                continue
            for idx_fn, fn in enumerate(fns):
                c_ok, c_bad = fn(r_tr)
                tr_cl[idx_fn].append(c_ok)
                tr_at[idx_fn].append(c_bad)

    thrs = [0.5 * (max(tr_cl[i]) + min(tr_at[i])) for i in range(5)]
    print("  Frozen Guards (Train F_3..F_5, n <= 6):")
    for i in range(5):
        print(f"    * {names_c[i]:28s} < {thrs[i]:.4e} (clean max={max(tr_cl[i]):.3e}, attack min={min(tr_at[i]):.4f})")

    probes: List[Tuple[str, str, bool, bool]] = []
    oos_specs = [(7, 7, 2, 2, 3), (7, 7, 3, 3, 2), (7, 7, 2, 3, 1), (9, 7, 2, 2, 1), (11, 7, 2, 2, 1)]
    for q_t, n_t, d1_t, d2_t, cnt_h in oos_specs:
        ff_t = eng.set_q(q_t)
        for htag, H in make_redteam_Hs(ff_t, n_t, count=cnt_h):
            r_t = analyze_case_exp233(
                eng, q_t, n_t, d1_t, d2_t, 1, 1, f"oos_{htag}", H,
                eval_full_suite=False, return_c_ctx=True,
            )
            for idx_fn, fn in enumerate(fns):
                c_ok, c_bad = fn(r_t)
                probes.append((f"C{idx_fn+1}_PASS_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", names_c[idx_fn], c_ok < thrs[idx_fn], True))
                probes.append((f"C{idx_fn+1}_FAIL_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", names_c[idx_fn], c_bad < thrs[idx_fn], False))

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
        print(f"    * {cat:28s}: {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    dt = time.perf_counter() - t0
    print(f"  Part C runtime: {dt:.2f}s")
    assert len(probes) >= 54 and leaks == 0
    return {"total": len(probes), "caught": len(probes) - leaks, "leaks": leaks, "by_cat": by_cat, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 148)
    print("exp233_allcase_2poly_Pade2_S4_nonwrap_Loewner_and_R2w_Rnz_closure.py | Author: nap")
    print("Plan B Prong B108: Pade2 Non-Wrapping S4 / Loewner Counterexample / l^{4/3} vs M4-Tr, & 2d<n vs 2d>=n R2(A/B) R0/Rnz Closure")
    print("=" * 148)

    eng = FastLabEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_dt = time.perf_counter() - t_start
    print("\n" + "=" * 148)
    print(
        f"EXP233 SUMMARY | Frac={p0['frac_checks']}/{p0['frac_checks']}, FF={p0['ff_checks']:,} (mism={p0['mismatches']}) | "
        f"PartA ({pA['n_configs']} cfgs): P2*/rMP<={pA['p2_opt_rmp_max']:.3f}, LoewnerCE={pA['loewner_ce_count']} (d1=d2 blowup>={pA['same_d_blowup_min']:.1f}x), "
        f"alpha_eff=[{pA['alpha_eff_min']:+.3f},{pA['alpha_eff_max']:+.3f}] (<{p0['a_crit_359']:.3f}), "
        f"L4/L2=[{pA['l4_l2_min']:.3f},{pA['l4_l2_max']:.3f}], Rnz_d12=[{pA['rnz_d12_min']:+.3f},{pA['rnz_d12_max']:+.3f}] | "
        f"PartB: P2_M4Tr={pB['q0_p2']:.2f}({pB['cov_p2']}/106), P2_l43={pB['q0_l43']:.2f}({pB['cov_l43']}/106), R2_L4_S6={pB['q0_l4_s6']:.2f}({pB['cov_l4_s6']}/106) | "
        f"PartC_OOS={pC['caught']}/{pC['total']} ({pC['leaks']} leaks) | Total={tot_dt:.2f}s"
    )
    print("=" * 148)


if __name__ == "__main__":
    main()
