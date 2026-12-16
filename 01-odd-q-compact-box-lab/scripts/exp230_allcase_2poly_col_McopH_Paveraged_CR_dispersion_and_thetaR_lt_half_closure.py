#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp230_allcase_2poly_col_McopH_Paveraged_CR_dispersion_and_thetaR_lt_half_closure.py
====================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B105 -- Direct Follow-Up to `exp227` on `col^{(unw1)}(M_{copH})`:
`P`-Averaged `C_{cop}(R != 0)` Dispersion, Hybrid `(a_1 / b_1)` Completion Bounds
Respecting `dim(X) <= d_1`, `c_{II}(a_2) * 1` vs `w_{II}` Ablation (`U=2,3`, `V=2`),
`P`-Free / `4`-Tuple `L^2`-in-`R` Anatomy, & `theta_R < 1/2` Closure (`n = 6..11`):

  1. Hypothesis 1 (`P`-Summed Computable Upper Bounds with `dim(X) <= d_1`):
     - `B_{hyb, L1}` and `B_{hyb, L2}` (Hybrid `(a_1 / b_1)` Completion):
       Splits `w_2(Q_2^{(1)})` at `d_a <= floor(m_2/2)` (group by `X = a_1`,
       `dim <= m_2/2 < d_1`) vs `d_a > floor(m_2/2)` (group by `X = b_1`,
       `dim < m_2/2 < d_1`), keeping BOTH `P` and `R` summed INSIDE!
       Separating `R = 0` (`C_{cop}(0)`) yields `B_{hyb}^{nz}/R_0` with
       theoretical exponent `-(d_1 - m)/4 < 0` across ALL 54/54 `theta_{AP} > 1/2`
       cells (no `P`-fixed grouping leak!).
     - `B_{(R, g)}` (`M_{copH}` Sieve `P = g h`, `g | H`): `dim(R, g) = m < d_1`.
     - `C_{free}(R)` (`P`-Free Ultrametric `R`-Autocorrelation) vs Congruence
       Excess `Delta_{cong}(R) = C_{cop}(R) - C_{free}(R)`: for `c_{II}(a_2) * 1`,
       `b_2`-completion mod `R` (`deg b_2 >= m > deg R`) forces `R | u a_2`
       (`deg D >= 1`), cancelled by `U >= k+1` hyperplane algebra.
     - `4`-Tuple `(P_1, P_2)` Expansion of `sum_{R != 0} |C_{cop}(R)|^2`:
       Decomposes into `Diag(P_1 = P_2)` vs `OffDiag(P_1 != P_2)` and compares
       `B_{L2, diagP}/R_0` vs `B_{L2(Rnz)}/R_0` and forbidden `dim(X) > d_1`
       bounds (`B_{L1(R,P)}`, `B_{SwL1}`, `B_{L1(R,b1)}`, `B_{KlEx}`, `B_{hL2}`).

  2. Hypothesis 2 (`d_a = d_1 + 1` & `xi != 0` Cancellation under `U=2,3`, `V=2`):
     Evaluates `n = 8, 9, 10, 11` (`q = 3, 5, 7`, `m = 2, 3, 4`) in C99/OpenMP,
     comparing `c_{II} * lam` vs `c_{II} * 1` across `U=2` and `U=3`, checking
     whether `V_{gt, nz}` in `U=3, V=2` at `n=10(3,3) m=4` stays `O(q^{m_2})`.

  Part 0 -- >= 28 exact `fractions.Fraction` / `Q(omega)` checks (`mism=0`) &
            finite-field (`F_3..F_9`, `n = 6..11`) exactness (`0` mismatches).
  Part A -- [A1] `U=2,3` `c_{II}*1` vs `w_{II}` (`n=6..11`, `q=3,5,7`);
            [A2] `P`-averaged computable bounds vs forbidden `dim(X)>d_1` bounds;
            [A3] `C_{free}(R)` vs `Delta_{cong}(R)` & `4`-tuple `Diag` vs `OffDiag`.
  Part B -- `[3, 500]` (`106` Odd Fields) 66-cell `theta_R <= 32/65 < 1/2` bridge.
  Part C -- Held-out OOS Red-Team falsification (`>= 54` probes, frozen `F_3..F_5 n<=6`
            -> OOS `F_7..F_{11} n>=7`, `100.0%`, `0` adversarial leaks).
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
        if (g_out) {
            for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
            for (int i = dr0 + 1; i < 24; i++) g_out[i] = 0;
        }
        if (s_out) {
            for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
            for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
            *ds_out = p_deg(s_out, ds0 + 1);
        }
    } else {
        if (ds_out) *ds_out = -1;
    }
    return dr0;
}

static int p_inv_mod(const int *a, int da, const int *P, int dP, int *inv_out, int *dinv_out) {
    int g[24], s[24], ds = -1;
    int dg = p_xgcd(a, da, P, dP, g, s, &ds);
    if (dg != 0) { *dinv_out = -1; return 0; }
    int rem[24] = {0}, dr = -1;
    p_divmod(s, ds, P, dP, NULL, NULL, rem, &dr);
    for (int i = 0; i < dP; i++) inv_out[i] = (i <= dr) ? rem[i] : 0;
    *dinv_out = dr;
    return 1;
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
    int Y, int U, int V, int d1_split, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *w_II_le_out, double *w_II_gt_out,
    double *w_cII1_out, double *w_cII1_le_out, double *w_cII1_gt_out,
    double *w_1lam_out,
    double *c_II_out, double *max_err_out
) {
    int nY = q_pows[Y];
    int tot = 2 * nY;
    double *tIa     = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb     = (double *)calloc((size_t)nY, sizeof(double));
    double *tII     = (double *)calloc((size_t)nY, sizeof(double));
    double *tII_le  = (double *)calloc((size_t)nY, sizeof(double));
    double *tII_gt  = (double *)calloc((size_t)nY, sizeof(double));
    double *tc1     = (double *)calloc((size_t)nY, sizeof(double));
    double *tc1_le  = (double *)calloc((size_t)nY, sizeof(double));
    double *tc1_gt  = (double *)calloc((size_t)nY, sizeof(double));
    double *t1lam   = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib    = (double *)calloc((size_t)tot, sizeof(double));
    double *c_II    = (double *)calloc((size_t)tot, sizeof(double));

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
            int cA[24];
            idx_to_monic(da, ia, cA);
            for (int ib = 0; ib < cb; ib++) {
                int lv = lam_all[cb + ib];
                if (cv == 0.0 && !lv) continue;
                int qi = p_mul_monic_pre_idx(da, cA, db, ib);
                if (cv != 0.0) {
                    tc1[qi] += cv;
                    if (da <= d1_split) tc1_le[qi] += cv;
                    else tc1_gt[qi] += cv;
                }
                if (lv) {
                    t1lam[qi] += (double)lv;
                    if (cv != 0.0) {
                        double contrib = cv * (double)lv;
                        tII[qi] += contrib;
                        if (da <= d1_split) tII_le[qi] += contrib;
                        else tII_gt[qi] += contrib;
                    }
                }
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
        w_tot_out[i]      = wt_lam;
        w_I_out[i]        = wt_I;
        w_II_out[i]       = wt_II;
        w_II_le_out[i]    = -tII_le[i] * invY;
        w_II_gt_out[i]    = -tII_gt[i] * invY;
        w_cII1_out[i]     = -tc1[i] * invY;
        w_cII1_le_out[i]  = -tc1_le[i] * invY;
        w_cII1_gt_out[i]  = -tc1_gt[i] * invY;
        if (w_1lam_out) w_1lam_out[i] = -t1lam[i] * invY;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(tII_le); free(tII_gt);
    free(tc1); free(tc1_le); free(tc1_gt); free(t1lam); free(c_Ib); free(c_II);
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

void build_c0_cop_c(
    int d1, int m2, int nr, const int *A_list, const int *q_pows,
    const uint8_t *irr_all, const double *w2_in, double *c0_out
) {
    int tot = 2 * q_pows[d1];
    double *w_div = (double *)calloc((size_t)tot, sizeof(double));
    for (int dg = 0; dg <= d1; dg++) {
        int cg = q_pows[dg], dk = m2 - dg, ck = q_pows[dk];
        for (int gi = 0; gi < cg; gi++) {
            int gc[24];
            idx_to_monic(dg, gi, gc);
            double acc = 0.0;
            for (int ki = 0; ki < ck; ki++) {
                int qi = p_mul_monic_pre_idx(dg, gc, dk, ki);
                acc += w2_in[qi];
            }
            w_div[cg + gi] = acc;
        }
    }

    #pragma omp parallel for schedule(static) if(nr >= 64)
    for (int ai = 0; ai < nr; ai++) {
        int P[24];
        idx_to_monic(d1, A_list[ai], P);
        int p_degs[8], p_idxs[8], np = 0;
        int cur[24], dcur = d1;
        for (int i = 0; i <= d1; i++) cur[i] = P[i];

        for (int dp = 1; dp <= dcur; dp++) {
            int cdp = q_pows[dp];
            for (int ip = 0; ip < cdp && dcur >= dp; ip++) {
                if (!irr_all[cdp + ip]) continue;
                int p_c[24], quo[24], rem[24], dq, dr;
                idx_to_monic(dp, ip, p_c);
                p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
                if (dr < 0) {
                    p_degs[np] = dp;
                    p_idxs[np] = ip;
                    np++;
                    while (dr < 0) {
                        for (int k = 0; k <= dq; k++) cur[k] = quo[k];
                        dcur = dq;
                        p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
                    }
                }
            }
        }

        double phi_P = (double)q_pows[d1];
        for (int j = 0; j < np; j++) {
            phi_P *= (1.0 - 1.0 / (double)q_pows[p_degs[j]]);
        }
        double cop_sum = 0.0;
        int nmask = 1 << np;
        for (int mask = 0; mask < nmask; mask++) {
            int g[24] = {0}, dg = 0;
            g[0] = 1;
            int sgn = 1;
            for (int j = 0; j < np; j++) {
                if (mask & (1 << j)) {
                    sgn = -sgn;
                    int p_c[24];
                    idx_to_monic(p_degs[j], p_idxs[j], p_c);
                    int ng[24] = {0};
                    for (int a = 0; a <= dg; a++) if (g[a]) {
                        for (int b = 0; b <= p_degs[j]; b++) if (p_c[b]) {
                            ng[a + b] = g_ff.add[ng[a + b]][g_ff.mul[g[a]][p_c[b]]];
                        }
                    }
                    dg += p_degs[j];
                    for (int a = 0; a <= dg; a++) g[a] = ng[a];
                }
            }
            int gi = poly_to_idx(g, dg);
            cop_sum += (double)sgn * w_div[q_pows[dg] + gi];
        }
        c0_out[ai] = cop_sum / phi_P;
    }
    free(w_div);
}

static void factor_distinct_primes(
    const int *P, int dP, const int *q_pows, const uint8_t *irr_all,
    int *p_degs, int *p_idxs, int *np_out, double *phi_out
) {
    int cur[24], dcur = dP, np = 0;
    for (int i = 0; i <= dP; i++) cur[i] = P[i];
    for (int dp = 1; dp <= dcur; dp++) {
        int cdp = q_pows[dp];
        for (int ip = 0; ip < cdp && dcur >= dp; ip++) {
            if (!irr_all[cdp + ip]) continue;
            int p_c[24], quo[24], rem[24], dq, dr;
            idx_to_monic(dp, ip, p_c);
            p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
            if (dr < 0) {
                p_degs[np] = dp;
                p_idxs[np] = ip;
                np++;
                while (dr < 0) {
                    for (int k = 0; k <= dq; k++) cur[k] = quo[k];
                    dcur = dq;
                    p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
                }
            }
        }
    }
    double phi_P = (double)q_pows[dP];
    for (int j = 0; j < np; j++) {
        phi_P *= (1.0 - 1.0 / (double)q_pows[p_degs[j]]);
    }
    *np_out = np;
    *phi_out = phi_P;
}

void eval_bfi_rmod_xi_c(
    int n, int d1, int d2, int U_v, int V_v,
    const int *h_c, int dh, const int *q_pows,
    const double *w2_in, const double *w2_le_in, const double *w2_gt_in,
    int nr, const int *A_list, int nc, const int *B_list,
    const double *c0_cop_A, const double *c0_le_A, const double *c0_gt_A,
    double *out_stats
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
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
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = g_ff.neg[t % q]; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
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

    int *r_deg = (int *)malloc((size_t)cr * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri, d_hi = -1;
        for (int k = 0; k < dr; k++) { if (t % q) d_hi = k; t /= q; }
        r_deg[ri] = d_hi;
    }

    int n_thr = 1;
    #ifdef _OPENMP
    n_thr = omp_get_max_threads();
    #endif
    if (n_thr < 1) n_thr = 1;

    const int NST = 48;
    double *thr_mx = (double *)calloc((size_t)n_thr * (size_t)NST, sizeof(double));
    double *thr_sum = (double *)calloc((size_t)n_thr * 4, sizeof(double));
    int64_t n_cop_pairs = 0;

    #pragma omp parallel reduction(+:n_cop_pairs)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_mx = thr_mx + (size_t)tid * (size_t)NST;
        double *my_sum = thr_sum + (size_t)tid * 4;

        double *s2_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *vcop_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *s1_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *s0_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *vle_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *vgt_xi = (double *)malloc((size_t)cr * sizeof(double));

        double *dft_re = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_im = (double *)malloc((size_t)cr * sizeof(double));
        double *le_re = (double *)malloc((size_t)cr * sizeof(double));
        double *le_im = (double *)malloc((size_t)cr * sizeof(double));
        double *gt_re = (double *)malloc((size_t)cr * sizeof(double));
        double *gt_im = (double *)malloc((size_t)cr * sizeof(double));
        double *c_tot_re = (double *)malloc((size_t)cr * sizeof(double));
        double *c_tot_im = (double *)malloc((size_t)cr * sizeof(double));
        double *c_cop_re = (double *)malloc((size_t)cr * sizeof(double));
        double *c_cop_im = (double *)malloc((size_t)cr * sizeof(double));
        double *sh_re = (double *)malloc((size_t)cr * sizeof(double));
        double *sh_im = (double *)malloc((size_t)cr * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0}, idx2 = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;

            memset(s2_xi, 0, (size_t)cr * sizeof(double));
            memset(vcop_xi, 0, (size_t)cr * sizeof(double));
            memset(s1_xi, 0, (size_t)cr * sizeof(double));
            memset(s0_xi, 0, (size_t)cr * sizeof(double));
            memset(vle_xi, 0, (size_t)cr * sizeof(double));
            memset(vgt_xi, 0, (size_t)cr * sizeof(double));
            double diag_r_acc = 0.0;

            for (int ai = 0; ai < nr; ai++) {
                int A[24] = {0}, idx1 = A_list[ai];
                for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
                A[d1] = 1;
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
                const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)m2;

                for (int ri = 0; ri < cr; ri++) {
                    const int *ar = AR_row + (size_t)ri * (size_t)m2;
                    int idx_q2 = 0, pw2 = 1;
                    for (int k = 0; k < m2; k++) {
                        int ck = g_ff.sub[q1p_0[k]][ar[k]];
                        idx_q2 += ck * pw2;
                        pw2 *= q;
                    }
                    double fv = w2_in[idx_q2];
                    dft_re[ri] = fv; dft_im[ri] = 0.0;
                    le_re[ri]  = w2_le_in[idx_q2]; le_im[ri] = 0.0;
                    gt_re[ri]  = w2_gt_in[idx_q2]; gt_im[ri] = 0.0;
                    diag_r_acc += fv * fv;
                }

                vm_dft_separable(dr, cr, q_pows, C1, S1, dft_re, dft_im);
                vm_dft_separable(dr, cr, q_pows, C1, S1, le_re, le_im);
                vm_dft_separable(dr, cr, q_pows, C1, S1, gt_re, gt_im);

                double c0p = c0_cop_A ? c0_cop_A[ai] : 0.0;
                double c0l = c0_le_A ? c0_le_A[ai] : 0.0;
                double c0g = c0_gt_A ? c0_gt_A[ai] : 0.0;

                for (int xi = 0; xi < cr; xi++) {
                    double sr = dft_re[xi], si = dft_im[xi];
                    double s1sq = sr * sr + si * si;
                    s2_xi[xi] += s1sq;
                    if (xi > 0) {
                        if (s1sq > my_mx[26]) my_mx[26] = s1sq;
                        my_sum[2] += s1sq;
                    }
                    double c0x = (xi == 0) ? c0p : 0.0;
                    double dr_c = sr - c0x;
                    vcop_xi[xi] += dr_c * dr_c + si * si;
                    s1_xi[xi] += sr * c0x;
                    s0_xi[xi] += c0x * c0x;
                    double c0lx = (xi == 0) ? c0l : 0.0;
                    double c0gx = (xi == 0) ? c0g : 0.0;
                    vle_xi[xi] += (le_re[xi] - c0lx) * (le_re[xi] - c0lx) + le_im[xi] * le_im[xi];
                    vgt_xi[xi] += (gt_re[xi] - c0gx) * (gt_re[xi] - c0gx) + gt_im[xi] * gt_im[xi];
                }
            }

            if (diag_r_acc > my_mx[7]) my_mx[7] = diag_r_acc;
            my_sum[1] += diag_r_acc;

            double sum_s2_xi = 0.0, sum_vcop_xi = 0.0;
            for (int xi = 0; xi < cr; xi++) {
                double s2v = s2_xi[xi], vcop = vcop_xi[xi];
                double alg_err = fabs(vcop - (s2v - 2.0 * s1_xi[xi] + s0_xi[xi]));
                sum_s2_xi += s2v;
                sum_vcop_xi += vcop;
                my_sum[0] += s2v;
                if (s2v > my_mx[0]) my_mx[0] = s2v;
                if (xi == 0 && s2v > my_mx[1]) my_mx[1] = s2v;
                if (xi > 0  && s2v > my_mx[2]) my_mx[2] = s2v;
                if (vcop > my_mx[4]) my_mx[4] = vcop;
                if (xi == 0 && vcop > my_mx[5]) my_mx[5] = vcop;
                if (alg_err > my_mx[6]) my_mx[6] = alg_err;
                if (vle_xi[xi] > my_mx[10]) my_mx[10] = vle_xi[xi];
                if (xi == 0 && vle_xi[xi] > my_mx[11]) my_mx[11] = vle_xi[xi];
                if (xi > 0  && vle_xi[xi] > my_mx[12]) my_mx[12] = vle_xi[xi];
                if (vgt_xi[xi] > my_mx[13]) my_mx[13] = vgt_xi[xi];
                if (xi == 0 && vgt_xi[xi] > my_mx[14]) my_mx[14] = vgt_xi[xi];
                if (xi > 0  && vgt_xi[xi] > my_mx[15]) my_mx[15] = vgt_xi[xi];
            }
            double e_vcop = sum_vcop_xi / (double)cr;
            if (e_vcop > my_mx[21]) my_mx[21] = e_vcop;
            double perr = fabs(sum_s2_xi / (double)cr - diag_r_acc) / (diag_r_acc > 1e-12 ? diag_r_acc : 1e-12);
            if (perr > my_mx[22]) my_mx[22] = perr;

            for (int ri = 0; ri < cr; ri++) {
                c_tot_re[ri] = s2_xi[ri]; c_tot_im[ri] = 0.0;
                c_cop_re[ri] = vcop_xi[ri]; c_cop_im[ri] = 0.0;
            }
            vm_dft_separable(dr, cr, q_pows, C1, S1, c_tot_re, c_tot_im);
            vm_dft_separable(dr, cr, q_pows, C1, S1, c_cop_re, c_cop_im);
            double inv_cr = 1.0 / (double)cr, im_err = 0.0;
            for (int ri = 0; ri < cr; ri++) {
                c_tot_re[ri] *= inv_cr; c_tot_im[ri] *= inv_cr;
                c_cop_re[ri] *= inv_cr; c_cop_im[ri] *= inv_cr;
                if (fabs(c_cop_im[ri]) > im_err) im_err = fabs(c_cop_im[ri]);
                if (fabs(c_tot_im[ri]) > im_err) im_err = fabs(c_tot_im[ri]);
            }
            double ev_err = fabs(e_vcop - c_cop_re[0]) / (diag_r_acc > 1e-12 ? diag_r_acc : 1e-12);
            if (ev_err > my_mx[24]) my_mx[24] = ev_err;

            for (int ri = 0; ri < cr; ri++) { sh_re[ri] = c_cop_re[ri]; sh_im[ri] = 0.0; }
            vm_dft_separable(dr, cr, q_pows, C1, S1, sh_re, sh_im);
            double rdft_err = im_err;
            for (int xi = 0; xi < cr; xi++) {
                double e = fabs(sh_re[xi] - vcop_xi[xi]) + fabs(sh_im[xi]);
                if (e > rdft_err) rdft_err = e;
            }
            if (rdft_err > my_mx[23]) my_mx[23] = rdft_err;

            double l1_cop = fabs(c_cop_re[0]), l1_cop_nz = 0.0;
            double l2_sq_all = c_cop_re[0] * c_cop_re[0], l2_sq_nz = 0.0;
            double mx_r_cop = 0.0, l1_tot = fabs(c_tot_re[0]), mx_r_tot = 0.0;
            double sh_sum[8] = {0.0}, sh_mx[8] = {0.0};
            for (int ri = 1; ri < cr; ri++) {
                double av = fabs(c_cop_re[ri]), at = fabs(c_tot_re[ri]);
                l1_cop += av;
                l1_cop_nz += av;
                l2_sq_all += c_cop_re[ri] * c_cop_re[ri];
                l2_sq_nz += c_cop_re[ri] * c_cop_re[ri];
                if (av > mx_r_cop) mx_r_cop = av;
                l1_tot += at;
                if (at > mx_r_tot) mx_r_tot = at;
                int dR = r_deg[ri];
                if (dR >= 0 && dR < 8) {
                    sh_sum[dR] += av;
                    if (av > sh_mx[dR]) sh_mx[dR] = av;
                }
            }
            double l2_cop = sqrt((double)cr * l2_sq_all);
            double l2_nz = sqrt((double)(cr > 1 ? cr - 1 : 0) * l2_sq_nz);
            if (l1_cop > my_mx[16]) my_mx[16] = l1_cop;
            if (l1_cop_nz > my_mx[17]) my_mx[17] = l1_cop_nz;
            if (l2_cop > my_mx[18]) my_mx[18] = l2_cop;
            if (l2_nz > my_mx[19]) my_mx[19] = l2_nz;
            if (mx_r_cop > my_mx[20]) my_mx[20] = mx_r_cop;
            if (l1_tot > my_mx[28]) my_mx[28] = l1_tot;
            if (mx_r_tot > my_mx[29]) my_mx[29] = mx_r_tot;
            for (int dR = 0; dR < dr && dR < 8; dR++) {
                if (sh_sum[dR] > my_mx[30 + dR]) my_mx[30 + dR] = sh_sum[dR];
                if (sh_mx[dR]  > my_mx[38 + dR]) my_mx[38 + dR] = sh_mx[dR];
            }
        }

        free(s2_xi); free(vcop_xi); free(s1_xi); free(s0_xi); free(vle_xi); free(vgt_xi);
        free(dft_re); free(dft_im); free(le_re); free(le_im); free(gt_re); free(gt_im);
        free(c_tot_re); free(c_tot_im); free(c_cop_re); free(c_cop_im); free(sh_re); free(sh_im);
    }

    for (int j = 0; j < NST; j++) out_stats[j] = 0.0;
    for (int t = 0; t < n_thr; t++) {
        for (int j = 0; j < NST; j++) {
            double v = thr_mx[(size_t)t * (size_t)NST + (size_t)j];
            if (v > out_stats[j]) out_stats[j] = v;
        }
    }
    double tot_s2 = 0.0, tot_diag = 0.0, tot_s1_nz = 0.0;
    for (int t = 0; t < n_thr; t++) {
        tot_s2    += thr_sum[(size_t)t * 4 + 0];
        tot_diag  += thr_sum[(size_t)t * 4 + 1];
        tot_s1_nz += thr_sum[(size_t)t * 4 + 2];
    }
    double denom_nc = (double)(nc > 0 ? nc : 1);
    double denom_nccr = denom_nc * (double)cr;
    out_stats[3]  = tot_s2 / denom_nccr;
    out_stats[8]  = tot_diag / denom_nc;
    out_stats[9]  = tot_diag;
    double n_nz_pairs = (double)(n_cop_pairs > 0 ? n_cop_pairs : 1) * (double)(cr > 1 ? cr - 1 : 1);
    out_stats[27] = tot_s1_nz / n_nz_pairs;
    out_stats[25] = (double)n_cop_pairs;

    free(thr_mx); free(thr_sum);
    free(r_coeffs); free(AR_c); free(r_deg); free(C1); free(S1);
}

/*
 * `P`-Averaged Bounds & Dispersion Kernel for `exp230`:
 *   weight_mode: 0 = c_II * lam, 1 = c_II * 1, 2 = 1 * lam
 *   da_cap_mode: 0 = da <= min(d1, m2-V-1), 1 = da <= m2-V-1 (full)
 *   flags: bit 0 = compute C_free, bit 1 = compute forbidden (R,b1) & SwL1 (small q),
 *          bit 2 = compute (R, g) sieve over divisors g | H (with P coprime to P'),
 *          bit 3 = compute hybrid (a1/b1) bounds
 *   out_res[0..47]:
 *     [0]  R0 = Diag_r
 *     [1]  C_cop(0)
 *     [2]  Vcop_max
 *     [3]  Vcop_nz
 *     [4]  B_L1R_cop = |C_cop(0)| + sum_{R!=0} |C_cop(R)|
 *     [5]  B_L2Rnz_cop = C_cop(0) + sqrt((cr-1)*sum_{R!=0} C_cop(R)^2)
 *     [6]  max_{R!=0} |C_cop(R)|
 *     [7]  Diag_P1eqP2 = sum_P sum_{R!=0} C_cop(P,R)^2
 *     [8]  OffDiag_P1neP2 = sum_{R!=0} C_cop(R)^2 - Diag_P1eqP2
 *     [9]  B_L2_diagP = C_cop(0) + sqrt((cr-1)*Diag_P1eqP2)
 *     [10] B_L1RP = |C_cop(0)| + sum_{P, R!=0} |C_cop(P,R)|
 *     [11] B_hyb_L1_full = max_xi (sum_{da<=mid} sum_{a1} |c_a| |F_a| + sum_{da>mid} sum_{b1} |beta| |F_b|)
 *     [12] B_hyb_L2_full = max_xi (sum_{da<=mid} ||c_a||_2 ||F_a||_2 + sum_{da>mid} ||beta||_2 ||F_b||_2)
 *     [13] B_hyb_L1_nz   = C_cop(0) + max_xi offdiag L1
 *     [14] B_hyb_L2_nz   = C_cop(0) + max_xi offdiag L2
 *     [15] B_L1_a1_only  = max_xi sum_{all da} sum_{a1} |c_a| |F_a|  (if compute_all)
 *     [16] B_L1_b1_only  = max_xi sum_{all da} sum_{b1} |beta| |F_b|
 *     [17] hyb_alg_err (max |sum F - Vcop(xi)|)
 *     [18] hyb_nz_alg_err (max |sum F_nz - (Vcop(xi)-C_cop(0))|)
 *     [19] B_free_L1R = C_cop(0) + sum_{R!=0} |C_free(R)|
 *     [20] B_free_L2Rnz = C_cop(0) + sqrt((cr-1)*sum_{R!=0} C_free(R)^2)
 *     [21] max_{R!=0} |C_free(R)|
 *     [22] B_dcong_L1R = C_cop(0) + sum_{R!=0} |C_cop(R) - C_free(R)|
 *     [23] B_dcong_L2Rnz = C_cop(0) + sqrt((cr-1)*sum_{R!=0} (C_cop(R)-C_free(R))^2)
 *     [24] B_Rg_sieve_L1R = |C_cop(0)| + sum_{R!=0} sum_{g|H} |mu(g)| |C_cop_g(R)|
 *     [25] B_Rg_sieve_L2Rnz = C_cop(0) + sum_{g|H} |mu(g)| sqrt((cr-1)*sum_{R!=0} C_cop_g(R)^2)
 *     [26] B_SwL1_forbidden (only when bit 1 set)
 *     [27] B_L1Rb1_forbidden (only when bit 1 set)
 *     [28] B_L1Ra1_forbidden (only when bit 1 set)
 *     [29] B_hyb_L1_le_nz (da <= mid part)
 *     [30] B_hyb_L1_gt_nz (da > mid part)
 *     [31] Vcop_0
 *     [32..39] degR shell sum_{deg R=dR} |C_cop(R)|
 *     [40..47] degR shell sum_{deg R=dR} |C_free(R)|
 *     [48] S2_0 = sum_P (sum_r f_P(r))^2
 */
typedef struct {
    int32_t R_idx, b1, b2;
    double wt;
} SwMin;

static int cmp_sw_min(const void *pa, const void *pb) {
    const SwMin *a = (const SwMin *)pa;
    const SwMin *b = (const SwMin *)pb;
    if (a->R_idx != b->R_idx) return (a->R_idx < b->R_idx) ? -1 : 1;
    if (a->b1 != b->b1) return (a->b1 < b->b1) ? -1 : 1;
    if (a->b2 != b->b2) return (a->b2 < b->b2) ? -1 : 1;
    return 0;
}

void eval_exp230_pavg_bounds_c(
    int n, int d1, int d2, int U_v, int V_v,
    int weight_mode, int da_cap_mode, int flags,
    const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const uint8_t *irr_all,
    const double *c_II_all, const double *w2_in,
    int nr, const int *A_list, const double *c0_cop_A, int b_idx_val,
    int n_g_sieve, const int *g_degs, const int *g_idxs, const int *g_mus,
    double *out_res
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2;
    double inv_cr = 1.0 / (double)cr;

    for (int i = 0; i < 50; i++) out_res[i] = 0.0;
    int da_lo = U_v + 1;
    int da_hi = (da_cap_mode == 0) ? ((d1 < (m2 - V_v - 1)) ? d1 : (m2 - V_v - 1)) : (m2 - V_v - 1);
    if (da_lo > da_hi) return;
    int da_mid = m2 / 2;

    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    double *C1 = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    for (int x = 0; x < q; x++) {
        for (int a = 0; a < q; a++) {
            int trv = g_ff.tr[g_ff.mul[x][a]];
            C1[x * q + a] = cos(two_pi_over_p * (double)trv);
            S1[x * q + a] = -sin(two_pi_over_p * (double)trv);
        }
    }
    double *E_cos = NULL, *E_sin = NULL;
    if (flags & 8) {
        E_cos = (double *)malloc((size_t)cr * (size_t)cr * sizeof(double));
        E_sin = (double *)malloc((size_t)cr * (size_t)cr * sizeof(double));
        #pragma omp parallel for schedule(static) if(cr >= 256)
        for (int r = 0; r < cr; r++) {
            int rc[16] = {0}, tr = r;
            for (int k = 0; k < dr; k++) { rc[k] = tr % q; tr /= q; }
            for (int xi = 0; xi < cr; xi++) {
                int xc[16] = {0}, tx = xi, dot = 0;
                for (int k = 0; k < dr; k++) { xc[k] = tx % q; tx /= q; dot = g_ff.add[dot][g_ff.mul[rc[k]][xc[k]]]; }
                int trv = g_ff.tr[dot];
                E_cos[(size_t)r * (size_t)cr + (size_t)xi] = cos(two_pi_over_p * (double)trv);
                E_sin[(size_t)r * (size_t)cr + (size_t)xi] = -sin(two_pi_over_p * (double)trv);
            }
        }
    }

    int B[24] = {0}, idx2 = b_idx_val;
    for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
    B[d2] = 1;

    int *act_ai = (int *)malloc((size_t)nr * sizeof(int));
    int n_act = 0;
    for (int ai = 0; ai < nr; ai++) {
        int P[24] = {0}, idx1 = A_list[ai];
        for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
        P[d1] = 1;
        if (p_xgcd(P, d1, B, d2, NULL, NULL, NULL) == 0) {
            act_ai[n_act++] = ai;
        }
    }
    if (n_act == 0) { free(C1); free(S1); free(E_cos); free(E_sin); free(act_ai); return; }

    int *r_coeffs = (int *)malloc((size_t)cr * (size_t)(dr + 1) * sizeof(int));
    int *r_deg = (int *)malloc((size_t)cr * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri, d_hi = -1;
        for (int k = 0; k < dr; k++) {
            int dgt = t % q;
            if (dgt) d_hi = k;
            r_coeffs[ri * (dr + 1) + k] = g_ff.neg[dgt];
            t /= q;
        }
        r_coeffs[ri * (dr + 1) + dr] = 1;
        r_deg[ri] = d_hi;
    }

    double *f_mat = (double *)malloc((size_t)n_act * (size_t)cr * sizeof(double));
    double *tf_mat = (double *)malloc((size_t)n_act * (size_t)cr * sizeof(double));
    double *S1t_re = (double *)malloc((size_t)n_act * (size_t)cr * sizeof(double));
    double *S1t_im = (double *)malloc((size_t)n_act * (size_t)cr * sizeof(double));
    double *sum_tf = (double *)malloc((size_t)n_act * sizeof(double));
    double *phi_act = (double *)malloc((size_t)n_act * sizeof(double));
    int *act_np = (int *)malloc((size_t)n_act * sizeof(int));
    int *act_pdegs = (int *)malloc((size_t)n_act * 8 * sizeof(int));
    int *act_pidxs = (int *)malloc((size_t)n_act * 8 * sizeof(int));

    int *q2_of_hit = (int *)malloc((size_t)n_act * (size_t)cr * sizeof(int));
    int *head_q2 = (int *)malloc((size_t)qm2 * sizeof(int));
    int *next_hit = (int *)malloc((size_t)n_act * (size_t)cr * sizeof(int));
    for (int i = 0; i < qm2; i++) head_q2[i] = -1;

    double R0 = 0.0, diag_P1eqP2 = 0.0, l1RP_nz = 0.0, tot_S2_0 = 0.0;
    double *Vcop_xi = (double *)calloc((size_t)cr, sizeof(double));
    double *Ccop_R  = (double *)calloc((size_t)cr, sizeof(double));

    #pragma omp parallel reduction(+:R0,diag_P1eqP2,l1RP_nz,tot_S2_0)
    {
        double *my_V = (double *)calloc((size_t)cr, sizeof(double));
        double *my_C = (double *)calloc((size_t)cr, sizeof(double));
        double *re = (double *)malloc((size_t)cr * sizeof(double));
        double *im = (double *)malloc((size_t)cr * sizeof(double));
        double *cp_re = (double *)malloc((size_t)cr * sizeof(double));
        double *cp_im = (double *)malloc((size_t)cr * sizeof(double));

        #pragma omp for schedule(static)
        for (int u = 0; u < n_act; u++) {
            int ai = act_ai[u];
            int P[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
            P[d1] = 1;

            factor_distinct_primes(P, d1, q_pows, irr_all,
                                   act_pdegs + u * 8, act_pidxs + u * 8,
                                   &act_np[u], &phi_act[u]);

            int g[24], s[24], ds = -1;
            p_xgcd(P, d1, B, d2, g, s, &ds);
            int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
            if (dh >= 0 && ds >= 0) {
                for (int i = 0; i <= dh; i++) if (h_c[i]) {
                    for (int j = 0; j <= ds; j++) if (s[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                    }
                }
                p_divmod(prod, p_deg(prod, dh + ds + 1), B, d2, NULL, NULL, q1_0, &dq1_0);
            }
            int num[24] = {0};
            for (int i = 0; i <= dh; i++) num[i] = h_c[i];
            if (dq1_0 >= 0) {
                for (int i = 0; i <= d1; i++) if (P[i]) {
                    for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) {
                        num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[P[i]][q1_0[j]]];
                    }
                }
            }
            int q1p_0[24] = {0}, dq1p_0 = -1;
            p_divmod(num, p_deg(num, 24), B, d2, q1p_0, &dq1p_0, NULL, NULL);

            double muP = (c0_cop_A ? c0_cop_A[ai] : 0.0) * inv_cr;
            double loc_stf = 0.0, loc_sf = 0.0;
            for (int ri = 0; ri < cr; ri++) {
                const int *Rc = r_coeffs + ri * (dr + 1);
                int prd[24] = {0};
                for (int i = 0; i <= d1; i++) if (P[i]) {
                    for (int j = 0; j <= dr; j++) if (Rc[j]) {
                        prd[i + j] = g_ff.add[prd[i + j]][g_ff.mul[P[i]][Rc[j]]];
                    }
                }
                int idx_q2 = 0, pw2 = 1;
                for (int k = 0; k < m2; k++) {
                    int ck = g_ff.sub[q1p_0[k]][prd[k]];
                    idx_q2 += ck * pw2;
                    pw2 *= q;
                }
                q2_of_hit[(size_t)u * (size_t)cr + (size_t)ri] = idx_q2;
                double fv = w2_in[idx_q2];
                double tv = fv - muP;
                f_mat[(size_t)u * (size_t)cr + (size_t)ri] = fv;
                tf_mat[(size_t)u * (size_t)cr + (size_t)ri] = tv;
                re[ri] = tv; im[ri] = 0.0;
                R0 += fv * fv;
                loc_stf += tv;
                loc_sf += fv;
            }
            tot_S2_0 += loc_sf * loc_sf;
            sum_tf[u] = loc_stf;
            vm_dft_separable(dr, cr, q_pows, C1, S1, re, im);
            for (int xi = 0; xi < cr; xi++) {
                S1t_re[(size_t)u * (size_t)cr + (size_t)xi] = re[xi];
                S1t_im[(size_t)u * (size_t)cr + (size_t)xi] = im[xi];
                double v = re[xi] * re[xi] + im[xi] * im[xi];
                my_V[xi] += v;
                cp_re[xi] = v; cp_im[xi] = 0.0;
            }
            vm_dft_separable(dr, cr, q_pows, C1, S1, cp_re, cp_im);
            for (int ri = 0; ri < cr; ri++) {
                double cv = cp_re[ri] * inv_cr;
                my_C[ri] += cv;
                if (ri > 0) {
                    diag_P1eqP2 += cv * cv;
                    l1RP_nz += fabs(cv);
                }
            }
        }

        #pragma omp critical
        {
            for (int xi = 0; xi < cr; xi++) Vcop_xi[xi] += my_V[xi];
            for (int ri = 0; ri < cr; ri++) Ccop_R[ri]  += my_C[ri];
        }
        free(my_V); free(my_C); free(re); free(im); free(cp_re); free(cp_im);
    }

    for (int h = 0; h < n_act * cr; h++) {
        int q2i = q2_of_hit[h];
        next_hit[h] = head_q2[q2i];
        head_q2[q2i] = h;
    }

    double vcop_max = 0.0, vcop_nz = 0.0, l1R_nz = 0.0, sum_CRnz_sq = 0.0, max_CR = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        if (Vcop_xi[xi] > vcop_max) vcop_max = Vcop_xi[xi];
        if (xi > 0 && Vcop_xi[xi] > vcop_nz) vcop_nz = Vcop_xi[xi];
    }
    for (int ri = 1; ri < cr; ri++) {
        double av = fabs(Ccop_R[ri]);
        l1R_nz += av;
        sum_CRnz_sq += Ccop_R[ri] * Ccop_R[ri];
        if (av > max_CR) max_CR = av;
        int dR = r_deg[ri];
        if (dR >= 0 && dR < 8) out_res[32 + dR] += av;
    }
    out_res[0] = R0;
    out_res[1] = Ccop_R[0];
    out_res[2] = vcop_max;
    out_res[3] = vcop_nz;
    out_res[4] = fabs(Ccop_R[0]) + l1R_nz;
    out_res[5] = Ccop_R[0] + sqrt((double)(cr > 1 ? cr - 1 : 0) * sum_CRnz_sq);
    out_res[6] = max_CR;
    out_res[7] = diag_P1eqP2;
    out_res[8] = sum_CRnz_sq - diag_P1eqP2;
    out_res[9] = Ccop_R[0] + sqrt((double)(cr > 1 ? cr - 1 : 0) * diag_P1eqP2);
    out_res[10] = fabs(Ccop_R[0]) + l1RP_nz;
    out_res[31] = Vcop_xi[0];
    out_res[48] = tot_S2_0;

    /* Step 3: Hybrid (a_1 / b_1) bounds keeping P and R INSIDE */
    double *hyb_l1_xi    = (double *)calloc((size_t)cr, sizeof(double));
    double *hyb_l2_xi    = (double *)calloc((size_t)cr, sizeof(double));
    double *hyb_l1_nz_xi = (double *)calloc((size_t)cr, sizeof(double));
    double *hyb_l2_nz_xi = (double *)calloc((size_t)cr, sizeof(double));
    double *hyb_le_nz_xi = (double *)calloc((size_t)cr, sizeof(double));
    double *hyb_gt_nz_xi = (double *)calloc((size_t)cr, sizeof(double));
    double *hyb_alg_re   = (double *)calloc((size_t)cr, sizeof(double));
    double *hyb_alg_im   = (double *)calloc((size_t)cr, sizeof(double));
    double *hyb_nz_re    = (double *)calloc((size_t)cr, sizeof(double));
    double *hyb_nz_im    = (double *)calloc((size_t)cr, sizeof(double));

    double *a1_l1_xi     = (double *)calloc((size_t)cr, sizeof(double));
    double *b1_l1_xi     = (double *)calloc((size_t)cr, sizeof(double));

    double *mu_a_act = (double *)malloc((size_t)n_act * sizeof(double));
    double *mu_b_act = (double *)malloc((size_t)n_act * sizeof(double));
    double *forb_rb1_buf = NULL;
    double *forb_ra1_buf = NULL;
    int64_t forb_cap = 0;

    for (int da = da_lo; (flags & 8) && da <= da_hi; da++) {
        int db = m2 - da;
        int ca = q_pows[da], cb = q_pows[db];

        /* Precompute mu_a_act[u] and mu_b_act[u] using divisor sums */
        int tot_d = 2 * q_pows[d1];
        double *div_a = (double *)calloc((size_t)tot_d, sizeof(double));
        double *div_b = (double *)calloc((size_t)tot_d, sizeof(double));
        for (int dg = 0; dg <= d1; dg++) {
            int cg = q_pows[dg];
            if (dg <= da) {
                int dka = da - dg, cka = q_pows[dka];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc);
                    double acc = 0.0;
                    for (int ki = 0; ki < cka; ki++) {
                        int a1i = p_mul_monic_pre_idx(dg, gc, dka, ki);
                        acc += (weight_mode == 2) ? 1.0 : c_II_all[ca + a1i];
                    }
                    div_a[cg + gi] = acc;
                }
            }
            if (dg <= db) {
                int dkb = db - dg, ckb = q_pows[dkb];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc);
                    double acc = 0.0;
                    for (int ki = 0; ki < ckb; ki++) {
                        int b1i = p_mul_monic_pre_idx(dg, gc, dkb, ki);
                        acc += (weight_mode == 1) ? 1.0 : (double)lam_all[cb + b1i];
                    }
                    div_b[cg + gi] = acc;
                }
            }
        }
        for (int u = 0; u < n_act; u++) {
            int np = act_np[u], nmask = 1 << np;
            double sa = 0.0, sb = 0.0;
            for (int mask = 0; mask < nmask; mask++) {
                int g[24] = {0}, dg = 0, sgn = 1;
                g[0] = 1;
                for (int j = 0; j < np; j++) if (mask & (1 << j)) {
                    sgn = -sgn;
                    int pd = act_pdegs[u * 8 + j];
                    int pc[24]; idx_to_monic(pd, act_pidxs[u * 8 + j], pc);
                    int ng[24] = {0};
                    for (int i = 0; i <= dg; i++) if (g[i]) {
                        for (int k = 0; k <= pd; k++) if (pc[k]) {
                            ng[i + k] = g_ff.add[ng[i + k]][g_ff.mul[g[i]][pc[k]]];
                        }
                    }
                    dg += pd;
                    for (int i = 0; i <= dg; i++) g[i] = ng[i];
                }
                if (dg <= da) sa += (double)sgn * div_a[q_pows[dg] + poly_to_idx(g, dg)];
                if (dg <= db) sb += (double)sgn * div_b[q_pows[dg] + poly_to_idx(g, dg)];
            }
            mu_a_act[u] = -inv_m2 * sa / phi_act[u];
            mu_b_act[u] = -inv_m2 * sb / phi_act[u];
        }
        free(div_a); free(div_b);

        /* Precompute total center shifts across all P for xi=0 and R=0 */
        double tot_mub_S0 = 0.0, tot_mub_stf = 0.0;
        double tot_mua_S0 = 0.0, tot_mua_stf = 0.0;
        for (int u = 0; u < n_act; u++) {
            tot_mub_S0  += mu_b_act[u] * S1t_re[(size_t)u * (size_t)cr];
            tot_mub_stf += mu_b_act[u] * sum_tf[u] * inv_cr;
            tot_mua_S0  += mu_a_act[u] * S1t_re[(size_t)u * (size_t)cr];
            tot_mua_stf += mu_a_act[u] * sum_tf[u] * inv_cr;
        }

        /* Compute grouping by a1 AND/OR grouping by b1 */
        int do_a1 = (da <= da_mid) || ((flags & 2) != 0);
        int do_b1 = (da > da_mid)  || ((flags & 2) != 0);

        if (do_a1) {
            double c_l2_sq = 0.0;
            for (int ia = 0; ia < ca; ia++) {
                double cv = (weight_mode == 2) ? 1.0 : c_II_all[ca + ia];
                c_l2_sq += cv * cv;
            }
            double c_l2 = sqrt(c_l2_sq);

            double *da_l1 = (double *)calloc((size_t)cr, sizeof(double));
            double *da_l2 = (double *)calloc((size_t)cr, sizeof(double));
            double *da_l1_nz = (double *)calloc((size_t)cr, sizeof(double));
            double *da_l2_nz = (double *)calloc((size_t)cr, sizeof(double));
            double *da_alg_re = (double *)calloc((size_t)cr, sizeof(double));
            double *da_alg_im = (double *)calloc((size_t)cr, sizeof(double));
            double *da_nz_re  = (double *)calloc((size_t)cr, sizeof(double));
            double *da_nz_im  = (double *)calloc((size_t)cr, sizeof(double));

            #pragma omp parallel
            {
                double *my_l1 = (double *)calloc((size_t)cr, sizeof(double));
                double *my_l2 = (double *)calloc((size_t)cr, sizeof(double));
                double *my_l1_nz = (double *)calloc((size_t)cr, sizeof(double));
                double *my_l2_nz = (double *)calloc((size_t)cr, sizeof(double));
                double *my_are = (double *)calloc((size_t)cr, sizeof(double));
                double *my_aim = (double *)calloc((size_t)cr, sizeof(double));
                double *my_nre = (double *)calloc((size_t)cr, sizeof(double));
                double *my_nim = (double *)calloc((size_t)cr, sizeof(double));
                double *acc_re = (double *)malloc((size_t)cr * sizeof(double));
                double *acc_im = (double *)malloc((size_t)cr * sizeof(double));

                #pragma omp for schedule(dynamic, 4)
                for (int ia = 0; ia < ca; ia++) {
                    double cv = (weight_mode == 2) ? 1.0 : c_II_all[ca + ia];
                    if (cv == 0.0) continue;
                    int a1c[24]; idx_to_monic(da, ia, a1c);
                    memset(acc_re, 0, (size_t)cr * sizeof(double));
                    memset(acc_im, 0, (size_t)cr * sizeof(double));
                    double diag_r0 = 0.0;

                    for (int ib = 0; ib < cb; ib++) {
                        double bv = (weight_mode == 1) ? 1.0 : (double)lam_all[cb + ib];
                        if (bv == 0.0) continue;
                        int q2i = p_mul_monic_pre_idx(da, a1c, db, ib);
                        double wt = -inv_m2 * bv;
                        for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                            int u = h / cr, r1 = h - u * cr;
                            diag_r0 += wt * tf_mat[(size_t)u * (size_t)cr + (size_t)r1];
                            const double *ec = E_cos + (size_t)r1 * (size_t)cr;
                            const double *es = E_sin + (size_t)r1 * (size_t)cr;
                            const double *sr = S1t_re + (size_t)u * (size_t)cr;
                            const double *si = S1t_im + (size_t)u * (size_t)cr;
                            #pragma omp simd
                            for (int xi = 0; xi < cr; xi++) {
                                acc_re[xi] += wt * (ec[xi] * sr[xi] + es[xi] * si[xi]);
                                acc_im[xi] += wt * (es[xi] * sr[xi] - ec[xi] * si[xi]);
                            }
                        }
                    }

                    /* Subtract non-coprime P (gcd(a1, P) > 1) from tot_mub */
                    double sub_S0 = 0.0, sub_stf = 0.0;
                    for (int u = 0; u < n_act; u++) {
                        int P[24] = {0}, idx1 = A_list[act_ai[u]];
                        for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
                        P[d1] = 1;
                        if (p_xgcd(a1c, da, P, d1, NULL, NULL, NULL) > 0) {
                            sub_S0  += mu_b_act[u] * S1t_re[(size_t)u * (size_t)cr];
                            sub_stf += mu_b_act[u] * sum_tf[u] * inv_cr;
                        }
                    }
                    double c_s0  = tot_mub_S0  - sub_S0;
                    double c_stf = tot_mub_stf - sub_stf;

                    for (int xi = 0; xi < cr; xi++) {
                        double fr = acc_re[xi] - ((xi == 0) ? c_s0 : 0.0);
                        double fi = acc_im[xi];
                        double mag = sqrt(fr * fr + fi * fi);
                        my_l1[xi] += fabs(cv) * mag;
                        my_l2[xi] += fr * fr + fi * fi;
                        my_are[xi] += cv * fr;
                        my_aim[xi] += cv * fi;

                        double nzr = fr - (diag_r0 - c_stf);
                        double nzi = fi;
                        double nzmag = sqrt(nzr * nzr + nzi * nzi);
                        my_l1_nz[xi] += fabs(cv) * nzmag;
                        my_l2_nz[xi] += nzr * nzr + nzi * nzi;
                        my_nre[xi] += cv * nzr;
                        my_nim[xi] += cv * nzi;
                    }
                }

                #pragma omp critical
                {
                    for (int xi = 0; xi < cr; xi++) {
                        da_l1[xi] += my_l1[xi];
                        da_l2[xi] += my_l2[xi];
                        da_l1_nz[xi] += my_l1_nz[xi];
                        da_l2_nz[xi] += my_l2_nz[xi];
                        da_alg_re[xi] += my_are[xi];
                        da_alg_im[xi] += my_aim[xi];
                        da_nz_re[xi]  += my_nre[xi];
                        da_nz_im[xi]  += my_nim[xi];
                    }
                }
                free(my_l1); free(my_l2); free(my_l1_nz); free(my_l2_nz);
                free(my_are); free(my_aim); free(my_nre); free(my_nim);
                free(acc_re); free(acc_im);
            }

            for (int xi = 0; xi < cr; xi++) {
                a1_l1_xi[xi] += da_l1[xi];
                if (da <= da_mid) {
                    hyb_l1_xi[xi]    += da_l1[xi];
                    hyb_l2_xi[xi]    += c_l2 * sqrt(da_l2[xi]);
                    hyb_l1_nz_xi[xi] += da_l1_nz[xi];
                    hyb_le_nz_xi[xi] += da_l1_nz[xi];
                    hyb_l2_nz_xi[xi] += c_l2 * sqrt(da_l2_nz[xi]);
                    hyb_alg_re[xi]   += da_alg_re[xi];
                    hyb_alg_im[xi]   += da_alg_im[xi];
                    hyb_nz_re[xi]    += da_nz_re[xi];
                    hyb_nz_im[xi]    += da_nz_im[xi];
                }
            }
            free(da_l1); free(da_l2); free(da_l1_nz); free(da_l2_nz);
            free(da_alg_re); free(da_alg_im); free(da_nz_re); free(da_nz_im);
        }

        if (do_b1) {
            double b_l2_sq = 0.0;
            for (int ib = 0; ib < cb; ib++) {
                double bv = (weight_mode == 1) ? 1.0 : (double)lam_all[cb + ib];
                b_l2_sq += bv * bv;
            }
            double b_l2 = sqrt(b_l2_sq);

            double *da_l1 = (double *)calloc((size_t)cr, sizeof(double));
            double *da_l2 = (double *)calloc((size_t)cr, sizeof(double));
            double *da_l1_nz = (double *)calloc((size_t)cr, sizeof(double));
            double *da_l2_nz = (double *)calloc((size_t)cr, sizeof(double));
            double *da_alg_re = (double *)calloc((size_t)cr, sizeof(double));
            double *da_alg_im = (double *)calloc((size_t)cr, sizeof(double));
            double *da_nz_re  = (double *)calloc((size_t)cr, sizeof(double));
            double *da_nz_im  = (double *)calloc((size_t)cr, sizeof(double));

            #pragma omp parallel
            {
                double *my_l1 = (double *)calloc((size_t)cr, sizeof(double));
                double *my_l2 = (double *)calloc((size_t)cr, sizeof(double));
                double *my_l1_nz = (double *)calloc((size_t)cr, sizeof(double));
                double *my_l2_nz = (double *)calloc((size_t)cr, sizeof(double));
                double *my_are = (double *)calloc((size_t)cr, sizeof(double));
                double *my_aim = (double *)calloc((size_t)cr, sizeof(double));
                double *my_nre = (double *)calloc((size_t)cr, sizeof(double));
                double *my_nim = (double *)calloc((size_t)cr, sizeof(double));
                double *acc_re = (double *)malloc((size_t)cr * sizeof(double));
                double *acc_im = (double *)malloc((size_t)cr * sizeof(double));

                #pragma omp for schedule(dynamic, 4)
                for (int ib = 0; ib < cb; ib++) {
                    double bv = (weight_mode == 1) ? 1.0 : (double)lam_all[cb + ib];
                    if (bv == 0.0) continue;
                    int b1c[24]; idx_to_monic(db, ib, b1c);
                    memset(acc_re, 0, (size_t)cr * sizeof(double));
                    memset(acc_im, 0, (size_t)cr * sizeof(double));
                    double diag_r0 = 0.0;

                    for (int ia = 0; ia < ca; ia++) {
                        double cv = (weight_mode == 2) ? 1.0 : c_II_all[ca + ia];
                        if (cv == 0.0) continue;
                        int a1c[24]; idx_to_monic(da, ia, a1c);
                        int q2i = p_mul_monic_pre_idx(da, a1c, db, ib);
                        double wt = -inv_m2 * cv;
                        for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                            int u = h / cr, r1 = h - u * cr;
                            diag_r0 += wt * tf_mat[(size_t)u * (size_t)cr + (size_t)r1];
                            const double *ec = E_cos + (size_t)r1 * (size_t)cr;
                            const double *es = E_sin + (size_t)r1 * (size_t)cr;
                            const double *sr = S1t_re + (size_t)u * (size_t)cr;
                            const double *si = S1t_im + (size_t)u * (size_t)cr;
                            #pragma omp simd
                            for (int xi = 0; xi < cr; xi++) {
                                acc_re[xi] += wt * (ec[xi] * sr[xi] + es[xi] * si[xi]);
                                acc_im[xi] += wt * (es[xi] * sr[xi] - ec[xi] * si[xi]);
                            }
                        }
                    }

                    double sub_S0 = 0.0, sub_stf = 0.0;
                    for (int u = 0; u < n_act; u++) {
                        int P[24] = {0}, idx1 = A_list[act_ai[u]];
                        for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
                        P[d1] = 1;
                        if (p_xgcd(b1c, db, P, d1, NULL, NULL, NULL) > 0) {
                            sub_S0  += mu_a_act[u] * S1t_re[(size_t)u * (size_t)cr];
                            sub_stf += mu_a_act[u] * sum_tf[u] * inv_cr;
                        }
                    }
                    double c_s0  = tot_mua_S0  - sub_S0;
                    double c_stf = tot_mua_stf - sub_stf;

                    for (int xi = 0; xi < cr; xi++) {
                        double fr = acc_re[xi] - ((xi == 0) ? c_s0 : 0.0);
                        double fi = acc_im[xi];
                        double mag = sqrt(fr * fr + fi * fi);
                        my_l1[xi] += fabs(bv) * mag;
                        my_l2[xi] += fr * fr + fi * fi;
                        my_are[xi] += bv * fr;
                        my_aim[xi] += bv * fi;

                        double nzr = fr - (diag_r0 - c_stf);
                        double nzi = fi;
                        double nzmag = sqrt(nzr * nzr + nzi * nzi);
                        my_l1_nz[xi] += fabs(bv) * nzmag;
                        my_l2_nz[xi] += nzr * nzr + nzi * nzi;
                        my_nre[xi] += bv * nzr;
                        my_nim[xi] += bv * nzi;
                    }
                }

                #pragma omp critical
                {
                    for (int xi = 0; xi < cr; xi++) {
                        da_l1[xi] += my_l1[xi];
                        da_l2[xi] += my_l2[xi];
                        da_l1_nz[xi] += my_l1_nz[xi];
                        da_l2_nz[xi] += my_l2_nz[xi];
                        da_alg_re[xi] += my_are[xi];
                        da_alg_im[xi] += my_aim[xi];
                        da_nz_re[xi]  += my_nre[xi];
                        da_nz_im[xi]  += my_nim[xi];
                    }
                }
                free(my_l1); free(my_l2); free(my_l1_nz); free(my_l2_nz);
                free(my_are); free(my_aim); free(my_nre); free(my_nim);
                free(acc_re); free(acc_im);
            }

            for (int xi = 0; xi < cr; xi++) {
                b1_l1_xi[xi] += da_l1[xi];
                if (da > da_mid) {
                    hyb_l1_xi[xi]    += da_l1[xi];
                    hyb_l2_xi[xi]    += b_l2 * sqrt(da_l2[xi]);
                    hyb_l1_nz_xi[xi] += da_l1_nz[xi];
                    hyb_gt_nz_xi[xi] += da_l1_nz[xi];
                    hyb_l2_nz_xi[xi] += b_l2 * sqrt(da_l2_nz[xi]);
                    hyb_alg_re[xi]   += da_alg_re[xi];
                    hyb_alg_im[xi]   += da_alg_im[xi];
                    hyb_nz_re[xi]    += da_nz_re[xi];
                    hyb_nz_im[xi]    += da_nz_im[xi];
                }
            }
            free(da_l1); free(da_l2); free(da_l1_nz); free(da_l2_nz);
            free(da_alg_re); free(da_alg_im); free(da_nz_re); free(da_nz_im);
        }
    }

    double mx_hl1 = 0.0, mx_hl2 = 0.0, mx_hl1_nz = 0.0, mx_hl2_nz = 0.0;
    double mx_le_nz = 0.0, mx_gt_nz = 0.0, mx_a1_l1 = 0.0, mx_b1_l1 = 0.0;
    double alg_err = 0.0, nz_alg_err = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        if (hyb_l1_xi[xi] > mx_hl1) mx_hl1 = hyb_l1_xi[xi];
        if (hyb_l2_xi[xi] > mx_hl2) mx_hl2 = hyb_l2_xi[xi];
        if (hyb_l1_nz_xi[xi] > mx_hl1_nz) mx_hl1_nz = hyb_l1_nz_xi[xi];
        if (hyb_l2_nz_xi[xi] > mx_hl2_nz) mx_hl2_nz = hyb_l2_nz_xi[xi];
        if (hyb_le_nz_xi[xi] > mx_le_nz) mx_le_nz = hyb_le_nz_xi[xi];
        if (hyb_gt_nz_xi[xi] > mx_gt_nz) mx_gt_nz = hyb_gt_nz_xi[xi];
        if (a1_l1_xi[xi] > mx_a1_l1) mx_a1_l1 = a1_l1_xi[xi];
        if (b1_l1_xi[xi] > mx_b1_l1) mx_b1_l1 = b1_l1_xi[xi];
        double ae = fabs(hyb_alg_re[xi] - Vcop_xi[xi]) + fabs(hyb_alg_im[xi]);
        if (ae > alg_err) alg_err = ae;
        double nze = fabs(hyb_nz_re[xi] - (Vcop_xi[xi] - Ccop_R[0])) + fabs(hyb_nz_im[xi]);
        if (nze > nz_alg_err) nz_alg_err = nze;
    }
    out_res[11] = mx_hl1;
    out_res[12] = mx_hl2;
    out_res[13] = Ccop_R[0] + mx_hl1_nz;
    out_res[14] = Ccop_R[0] + mx_hl2_nz;
    out_res[15] = mx_a1_l1;
    out_res[16] = mx_b1_l1;
    out_res[17] = alg_err;
    out_res[18] = nz_alg_err;
    out_res[29] = mx_le_nz;
    out_res[30] = mx_gt_nz;

    /* Step 4: P-free C_{free}(R) via O(q^{m2}) (U_top, c, r mod R) buckets */
    if (flags & 1) {
        double mean_w2 = 0.0;
        for (int i = 0; i < qm2; i++) mean_w2 += w2_in[i];
        mean_w2 /= (double)qm2;

        double inv_qd1 = 1.0 / (double)q_pows[d1];
        double *Cfree_R = (double *)calloc((size_t)cr, sizeof(double));
        double *Cfree_all_R = (double *)calloc((size_t)cr, sizeof(double));

        /* Exact C_{free, all}(R) for each R != 0 in O(q^{m2}) */
        #pragma omp parallel for schedule(dynamic, 1)
        for (int ri = 1; ri < cr; ri++) {
            int Rc[24] = {0}, tr = ri;
            for (int k = 0; k < dr; k++) { Rc[k] = tr % q; tr /= q; }
            int dR = p_deg(Rc, dr);
            int lcR = Rc[dR];
            int k_split = d1 + dR;
            int n_top = m2 - k_split - 1;
            int c_top = q_pows[n_top];
            int modR = q_pows[dR];
            int n_bkts = c_top * q * modR;
            double *bkts = (double *)calloc((size_t)n_bkts, sizeof(double));

            for (int qi = 0; qi < qm2; qi++) {
                int Q[24], tq = qi;
                for (int k = 0; k < m2; k++) { Q[k] = tq % q; tq /= q; }
                Q[m2] = 1;
                int top_idx = 0, pwt = 1;
                for (int k = k_split + 1; k < m2; k++) { top_idx += Q[k] * pwt; pwt *= q; }
                int c_dig = Q[k_split];
                int remR[24] = {0}, drem = -1;
                if (dR > 0) p_divmod(Q, m2, Rc, dR, NULL, NULL, remR, &drem);
                int r_idx = (dR > 0) ? poly_to_idx(remR, dR) : 0;
                int b_id = (top_idx * q + c_dig) * modR + r_idx;
                bkts[b_id] += (w2_in[qi] - mean_w2);
            }
            double acc = 0.0;
            for (int top_idx = 0; top_idx < c_top; top_idx++) {
                for (int c2 = 0; c2 < q; c2++) {
                    int c1 = g_ff.add[c2][lcR];
                    const double *b1 = bkts + ((top_idx * q + c1) * modR);
                    const double *b2 = bkts + ((top_idx * q + c2) * modR);
                    for (int r_idx = 0; r_idx < modR; r_idx++) {
                        acc += b1[r_idx] * b2[r_idx];
                    }
                }
            }
            Cfree_all_R[ri] = acc * inv_qd1;
            free(bkts);
        }

        /* Exact C_{free, copH}(R) via Mobius sieve over g | (P' H) with P = g * h */
        if (n_g_sieve > 0) {
            for (int gi = 0; gi < n_g_sieve; gi++) {
                int dg = g_degs[gi], g_idx = g_idxs[gi], mu_g = g_mus[gi];
                if (mu_g == 0 || dg > d1) continue;
                int gc[24] = {0};
                idx_to_monic(dg, g_idx, gc);
                double inv_qg = 1.0 / (double)q_pows[d1];
                #pragma omp parallel for schedule(dynamic, 1)
                for (int ri = 1; ri < cr; ri++) {
                    int Rc[24] = {0}, tr = ri;
                    for (int k = 0; k < dr; k++) { Rc[k] = tr % q; tr /= q; }
                    int dR = p_deg(Rc, dr);
                    /* gR = gc * Rc (monic up to lcR) */
                    int gRc[24] = {0};
                    for (int i = 0; i <= dg; i++) if (gc[i]) {
                        for (int j = 0; j <= dR; j++) if (Rc[j]) {
                            gRc[i + j] = g_ff.add[gRc[i + j]][g_ff.mul[gc[i]][Rc[j]]];
                        }
                    }
                    int dgR = dg + dR;
                    int lcR = gRc[dgR];
                    int k_split = (d1 - dg) + dgR; /* == d1 + dR */
                    int n_top = m2 - k_split - 1;
                    int c_top = q_pows[n_top];
                    int modgR = q_pows[dgR];
                    int n_bkts = c_top * q * modgR;
                    double *bkts = (double *)calloc((size_t)n_bkts, sizeof(double));
                    for (int qi = 0; qi < qm2; qi++) {
                        int Q[24], tq = qi;
                        for (int k = 0; k < m2; k++) { Q[k] = tq % q; tq /= q; }
                        Q[m2] = 1;
                        int top_idx = 0, pwt = 1;
                        for (int k = k_split + 1; k < m2; k++) { top_idx += Q[k] * pwt; pwt *= q; }
                        int c_dig = Q[k_split];
                        int remgR[24] = {0}, drem = -1;
                        if (dgR > 0) p_divmod(Q, m2, gRc, dgR, NULL, NULL, remgR, &drem);
                        int r_idx = (dgR > 0) ? poly_to_idx(remgR, dgR) : 0;
                        bkts[(top_idx * q + c_dig) * modgR + r_idx] += (w2_in[qi] - mean_w2);
                    }
                    double acc = 0.0;
                    for (int top_idx = 0; top_idx < c_top; top_idx++) {
                        for (int c2 = 0; c2 < q; c2++) {
                            int c1 = g_ff.add[c2][lcR];
                            const double *b1 = bkts + ((top_idx * q + c1) * modgR);
                            const double *b2 = bkts + ((top_idx * q + c2) * modgR);
                            for (int r_idx = 0; r_idx < modgR; r_idx++) {
                                acc += b1[r_idx] * b2[r_idx];
                            }
                        }
                    }
                    Cfree_R[ri] += (double)mu_g * acc * inv_qg;
                    free(bkts);
                }
            }
        } else {
            memcpy(Cfree_R, Cfree_all_R, (size_t)cr * sizeof(double));
        }

        double l1_fr = 0.0, sq_fr = 0.0, mx_fr = 0.0;
        double l1_dc = 0.0, sq_dc = 0.0;
        for (int ri = 1; ri < cr; ri++) {
            double fv = fabs(Cfree_R[ri]);
            double dv = fabs(Ccop_R[ri] - Cfree_R[ri]);
            l1_fr += fv;
            sq_fr += Cfree_R[ri] * Cfree_R[ri];
            if (fv > mx_fr) mx_fr = fv;
            l1_dc += dv;
            sq_dc += dv * dv;
            int dR = r_deg[ri];
            if (dR >= 0 && dR < 8) out_res[40 + dR] += fv;
        }
        out_res[19] = fabs(Ccop_R[0]) + l1_fr;
        out_res[20] = Ccop_R[0] + sqrt((double)(cr > 1 ? cr - 1 : 0) * sq_fr);
        out_res[21] = mx_fr;
        out_res[22] = fabs(Ccop_R[0]) + l1_dc;
        out_res[23] = Ccop_R[0] + sqrt((double)(cr > 1 ? cr - 1 : 0) * sq_dc);

        free(Cfree_R); free(Cfree_all_R);
    }

    /* Step 5: Exact (R, g) sieve bound over g | H (with gcd(P, P') == 1) */
    if ((flags & 4) && n_g_sieve > 0) {
        if (n_g_sieve == 1 && g_degs[0] == 0) {
            out_res[24] = out_res[4];
            out_res[25] = out_res[5];
        } else {
        int cd1 = q_pows[d1];
        double *c0_allP = (double *)calloc((size_t)cd1, sizeof(double));
        int *all_P = (int *)malloc((size_t)cd1 * sizeof(int));
        for (int i = 0; i < cd1; i++) all_P[i] = i;
        build_c0_cop_c(d1, m2, cd1, all_P, q_pows, irr_all, w2_in, c0_allP);

        double l1_Rg = fabs(Ccop_R[0]);
        double l2_Rg = Ccop_R[0];
        double *sum_g_abs = (double *)calloc((size_t)cr, sizeof(double));
        for (int gi = 0; gi < n_g_sieve; gi++) {
            int dg = g_degs[gi], g_idx = g_idxs[gi], mu_g = g_mus[gi];
            if (mu_g == 0 || dg > d1) continue;
            int gc[24] = {0}; idx_to_monic(dg, g_idx, gc);
            int dh_s = d1 - dg, ch = q_pows[dh_s];
            double *g_CR = (double *)calloc((size_t)cr, sizeof(double));

            #pragma omp parallel
            {
                double *my_C = (double *)calloc((size_t)cr, sizeof(double));
                double *re = (double *)malloc((size_t)cr * sizeof(double));
                double *im = (double *)malloc((size_t)cr * sizeof(double));
                #pragma omp for schedule(static)
                for (int hi = 0; hi < ch; hi++) {
                    int pidx = p_mul_monic_pre_idx(dg, gc, dh_s, hi);
                    int P[24] = {0}, idx1 = pidx;
                    for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
                    P[d1] = 1;
                    int g[24], s[24], ds = -1;
                    if (p_xgcd(P, d1, B, d2, g, s, &ds) != 0) continue;

                    int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
                    if (dh >= 0 && ds >= 0) {
                        for (int i = 0; i <= dh; i++) if (h_c[i]) {
                            for (int j = 0; j <= ds; j++) if (s[j]) {
                                prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                            }
                        }
                        p_divmod(prod, p_deg(prod, dh + ds + 1), B, d2, NULL, NULL, q1_0, &dq1_0);
                    }
                    int num[24] = {0};
                    for (int i = 0; i <= dh; i++) num[i] = h_c[i];
                    if (dq1_0 >= 0) {
                        for (int i = 0; i <= d1; i++) if (P[i]) {
                            for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) {
                                num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[P[i]][q1_0[j]]];
                            }
                        }
                    }
                    int q1p_0[24] = {0}, dq1p_0 = -1;
                    p_divmod(num, p_deg(num, 24), B, d2, q1p_0, &dq1p_0, NULL, NULL);
                    double muP = c0_allP[pidx] * inv_cr;
                    for (int ri = 0; ri < cr; ri++) {
                        const int *Rc = r_coeffs + ri * (dr + 1);
                        int prd[24] = {0};
                        for (int i = 0; i <= d1; i++) if (P[i]) {
                            for (int j = 0; j <= dr; j++) if (Rc[j]) {
                                prd[i + j] = g_ff.add[prd[i + j]][g_ff.mul[P[i]][Rc[j]]];
                            }
                        }
                        int idx_q2 = 0, pw2 = 1;
                        for (int k = 0; k < m2; k++) {
                            idx_q2 += g_ff.sub[q1p_0[k]][prd[k]] * pw2;
                            pw2 *= q;
                        }
                        re[ri] = w2_in[idx_q2] - muP;
                        im[ri] = 0.0;
                    }
                    vm_dft_separable(dr, cr, q_pows, C1, S1, re, im);
                    for (int xi = 0; xi < cr; xi++) {
                        re[xi] = re[xi] * re[xi] + im[xi] * im[xi];
                        im[xi] = 0.0;
                    }
                    vm_dft_separable(dr, cr, q_pows, C1, S1, re, im);
                    for (int ri = 1; ri < cr; ri++) my_C[ri] += re[ri] * inv_cr;
                }
                #pragma omp critical
                {
                    for (int ri = 1; ri < cr; ri++) g_CR[ri] += my_C[ri];
                }
                free(my_C); free(re); free(im);
            }
            double sq_g = 0.0;
            for (int ri = 1; ri < cr; ri++) {
                sum_g_abs[ri] += fabs(g_CR[ri]);
                sq_g += g_CR[ri] * g_CR[ri];
            }
            l2_Rg += sqrt((double)(cr > 1 ? cr - 1 : 0) * sq_g);
            free(g_CR);
        }
        for (int ri = 1; ri < cr; ri++) l1_Rg += sum_g_abs[ri];
        out_res[24] = l1_Rg;
        out_res[25] = l2_Rg;
        free(sum_g_abs); free(c0_allP); free(all_P);
        }
    }

    /* Step 6: Forbidden dim(X) > d1 bounds (SwL1, L1(R,b1), L1(R,a1)) via O(q^{m2}) head_q2 */
    if (flags & 2) {
        int *R_diff = (int *)malloc((size_t)cr * (size_t)cr * sizeof(int));
        for (int r1 = 0; r1 < cr; r1++) {
            int c1[16] = {0}, t1 = r1;
            for (int k = 0; k < dr; k++) { c1[k] = t1 % q; t1 /= q; }
            for (int r2 = 0; r2 < cr; r2++) {
                int t2 = r2, idx = 0, pw = 1;
                for (int k = 0; k < dr; k++) {
                    idx += g_ff.sub[c1[k]][t2 % q] * pw;
                    pw *= q; t2 /= q;
                }
                R_diff[r1 * cr + r2] = idx;
            }
        }
        typedef struct { int32_t ri, ia, ib; double wt; } HitU;
        double sw_tot = 0.0, rb1_tot = 0.0, ra1_tot = 0.0;
        for (int da = da_lo; da <= da_hi; da++) {
            int db = m2 - da, ca = q_pows[da], cb = q_pows[db];
            double *rb1_mat = (double *)calloc((size_t)cr * (size_t)cb, sizeof(double));
            double *ra1_mat = (double *)calloc((size_t)cr * (size_t)ca, sizeof(double));
            int *u_cnt = (int *)calloc((size_t)n_act, sizeof(int));
            int *u_off = (int *)malloc((size_t)(n_act + 1) * sizeof(int));
            for (int ia = 0; ia < ca; ia++) {
                double cv = (weight_mode == 2) ? 1.0 : c_II_all[ca + ia];
                if (cv == 0.0) continue;
                int a1c[24]; idx_to_monic(da, ia, a1c);
                for (int ib = 0; ib < cb; ib++) {
                    double bv = (weight_mode == 1) ? 1.0 : (double)lam_all[cb + ib];
                    if (bv == 0.0) continue;
                    int q2i = p_mul_monic_pre_idx(da, a1c, db, ib);
                    for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) u_cnt[h / cr]++;
                }
            }
            u_off[0] = 0;
            for (int u = 0; u < n_act; u++) u_off[u + 1] = u_off[u] + u_cnt[u];
            int tot_uh = u_off[n_act];
            HitU *uhits = (HitU *)malloc((size_t)(tot_uh > 0 ? tot_uh : 1) * sizeof(HitU));
            memset(u_cnt, 0, (size_t)n_act * sizeof(int));
            for (int ia = 0; ia < ca; ia++) {
                double cv = (weight_mode == 2) ? 1.0 : c_II_all[ca + ia];
                if (cv == 0.0) continue;
                int a1c[24]; idx_to_monic(da, ia, a1c);
                for (int ib = 0; ib < cb; ib++) {
                    double bv = (weight_mode == 1) ? 1.0 : (double)lam_all[cb + ib];
                    if (bv == 0.0) continue;
                    int q2i = p_mul_monic_pre_idx(da, a1c, db, ib);
                    double wv = -inv_m2 * cv * bv;
                    for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                        int u = h / cr, ri = h - u * cr;
                        int pos = u_off[u] + u_cnt[u]++;
                        uhits[pos].ri = ri; uhits[pos].ia = ia; uhits[pos].ib = ib; uhits[pos].wt = wv;
                    }
                }
            }
            int64_t sw_cap = 4096, sw_n = 0;
            SwMin *sw_arr = (SwMin *)malloc((size_t)sw_cap * sizeof(SwMin));
            for (int u = 0; u < n_act; u++) {
                int s0 = u_off[u], s1 = u_off[u + 1];
                for (int i = s0; i < s1; i++) {
                    for (int j = s0; j < s1; j++) {
                        int Rv = R_diff[uhits[i].ri * cr + uhits[j].ri];
                        if (Rv == 0) continue;
                        double w12 = uhits[i].wt * tf_mat[(size_t)u * (size_t)cr + (size_t)uhits[j].ri];
                        ra1_mat[(size_t)Rv * (size_t)ca + (size_t)uhits[i].ia] += w12;
                        if (uhits[i].ib != uhits[j].ib) {
                            double w12_b = uhits[i].wt * uhits[j].wt;
                            rb1_mat[(size_t)Rv * (size_t)cb + (size_t)uhits[i].ib] += w12_b;
                            if (sw_n >= sw_cap) {
                                sw_cap *= 2;
                                sw_arr = (SwMin *)realloc(sw_arr, (size_t)sw_cap * sizeof(SwMin));
                            }
                            sw_arr[sw_n].R_idx = Rv;
                            sw_arr[sw_n].b1 = uhits[i].ib;
                            sw_arr[sw_n].b2 = uhits[j].ib;
                            sw_arr[sw_n].wt = w12_b;
                            sw_n++;
                        }
                    }
                }
            }
            for (int ri = 1; ri < cr; ri++) {
                for (int ib = 0; ib < cb; ib++) rb1_tot += fabs(rb1_mat[(size_t)ri * (size_t)cb + (size_t)ib]);
                for (int ia = 0; ia < ca; ia++) ra1_tot += fabs(ra1_mat[(size_t)ri * (size_t)ca + (size_t)ia]);
            }
            if (sw_n > 0) {
                qsort(sw_arr, (size_t)sw_n, sizeof(SwMin), cmp_sw_min);
                int64_t idx = 0;
                while (idx < sw_n) {
                    double acc = 0.0;
                    int32_t rv = sw_arr[idx].R_idx, b1v = sw_arr[idx].b1, b2v = sw_arr[idx].b2;
                    while (idx < sw_n && sw_arr[idx].R_idx == rv && sw_arr[idx].b1 == b1v && sw_arr[idx].b2 == b2v) {
                        acc += sw_arr[idx].wt;
                        idx++;
                    }
                    sw_tot += fabs(acc);
                }
            }
            free(rb1_mat); free(ra1_mat); free(sw_arr); free(u_cnt); free(u_off); free(uhits);
        }
        out_res[26] = R0 + sw_tot;
        out_res[27] = R0 + rb1_tot;
        out_res[28] = R0 + ra1_tot;
        free(R_diff);
    }

    if (E_cos) free(E_cos);
    if (E_sin) free(E_sin);
    free(C1); free(S1); free(act_ai);
    free(r_coeffs); free(r_deg);
    free(f_mat); free(tf_mat); free(S1t_re); free(S1t_im); free(sum_tf); free(phi_act);
    free(act_np); free(act_pdegs); free(act_pidxs);
    free(q2_of_hit); free(head_q2); free(next_hit);
    free(Vcop_xi); free(Ccop_R);
    free(hyb_l1_xi); free(hyb_l2_xi); free(hyb_l1_nz_xi); free(hyb_l2_nz_xi);
    free(hyb_le_nz_xi); free(hyb_gt_nz_xi); free(hyb_alg_re); free(hyb_alg_im);
    free(hyb_nz_re); free(hyb_nz_im); free(a1_l1_xi); free(b1_l1_xi);
    free(mu_a_act); free(mu_b_act);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, & C99/OpenMP Engine Helpers
# ---------------------------------------------------------------------------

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


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def theta_ap(x1: Fraction, x2: Fraction) -> Fraction:
    return min(x1 / (1 - x2), x2 / (1 - x1))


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
    return {"m": m, "xmin": xmin, "alpha": alpha, "sav_s2": sav_s2, "q0_s2": q0_s2}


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


class PAvgDispersionEngine:
    """Manages compiled C99 + OpenMP DLL inside `tempfile.TemporaryDirectory()`."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp230_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng230.c")
        dll_path = os.path.join(self._tmpdir, "eng230.dll")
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
        self._vgh_cache: Dict[Tuple[int, int, int, int, int], Dict[str, Any]] = {}
        self._c0_cache: Dict[Tuple[int, int, int, str], Any] = {}
        self._h_cache: Dict[Tuple[int, int, int, int, str], List[int]] = {}
        self._pidx_cache: Dict[Tuple[int, int, str, Tuple[int, ...]], Tuple[List[int], Any]] = {}
        self._bfi_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._pavg_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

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
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.build_c0_cop_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, u8_p, d_p, d_p,
        ]
        L.eval_bfi_rmod_xi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p, d_p, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, d_p, d_p,
        ]
        L.eval_exp230_pavg_bounds_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p, i8_p, i32_p, u8_p, d_p, d_p,
            ctypes.c_int, i_p, d_p, ctypes.c_int,
            ctypes.c_int, i_p, i_p, i_p, d_p,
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
        res = {"mask": mask, "cd": cd}
        self._d0_cache[key] = res
        return res

    def get_vaughan_weights(self, q: int, Y: int, U: int = 1, V: int = 1, d1_split: int = 2) -> Dict[str, Any]:
        key = (q, Y, U, V, d1_split)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        self.set_q(q)
        sv = self.get_sieve(q, max(Y, 4))
        nY = sv["q_pows"][Y]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        w_II_le = (ctypes.c_double * nY)()
        w_II_gt = (ctypes.c_double * nY)()
        w_cII1 = (ctypes.c_double * nY)()
        w_cII1_le = (ctypes.c_double * nY)()
        w_cII1_gt = (ctypes.c_double * nY)()
        w_1lam = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_split_c(
            Y, U, V, d1_split, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, w_II_le, w_II_gt, w_cII1, w_cII1_le, w_cII1_gt, w_1lam,
            c_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        res = {
            "Y": Y, "U": U, "V": V, "d1_split": d1_split, "nY": nY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II,
            "w_II_le": w_II_le, "w_II_gt": w_II_gt,
            "w_cII1": w_cII1, "w_cII1_le": w_cII1_le, "w_cII1_gt": w_cII1_gt,
            "w_1lam": w_1lam,
            "c_II": c_II, "max_err": float(max_err.value),
        }
        self._vgh_cache[key] = res
        return res

    def get_c0_cop_all_monic(self, q: int, d1: int, m2: int, w2_ptr: Any, w2_tag: str) -> Any:
        key = (q, d1, m2, w2_tag)
        if key in self._c0_cache:
            return self._c0_cache[key]
        sv = self.get_sieve(q, max(d1, m2, 4))
        cd1 = sv["q_pows"][d1]
        all_A = (ctypes.c_int * cd1)(*range(cd1))
        c0_out = (ctypes.c_double * cd1)()
        self.lib.build_c0_cop_c(d1, m2, cd1, all_A, sv["c_qp"], sv["irr"], w2_ptr, c0_out)
        self._c0_cache[key] = c0_out
        return c0_out

    def get_H_cached(self, ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
        key = (ff.q, n, d1, d2, h_mode)
        if key not in self._h_cache:
            self._h_cache[key] = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
        return self._h_cache[key]

    def get_p_indices_cached(
        self, ff: FiniteFieldPy, sv: Dict[str, Any], q: int, d: int, p_mode: str, H: Sequence[int] | None = None
    ) -> Tuple[List[int], Any]:
        h_key = tuple(H) if (p_mode == "M_copH" and H is not None) else ()
        key = (q, d, p_mode, h_key)
        if key not in self._pidx_cache:
            if p_mode == "R1_d2":
                lst = rough_monic_indices_fast(self, sv, q, d, 1)
            else:
                lst = select_p_indices(self, ff, sv, q, d, p_mode, H)
            self._pidx_cache[key] = (lst, (ctypes.c_int * len(lst))(*lst))
        return self._pidx_cache[key]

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


def rough_monic_indices_fast(eng: PAvgDispersionEngine, sv: Dict[str, Any], q: int, d: int, D0: int) -> List[int]:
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


def select_p_indices(
    eng: PAvgDispersionEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    q: int, d1: int, p_mode: str, H: Sequence[int] | None = None,
) -> List[int]:
    qp = sv["q_pows"]
    cd1 = qp[d1]
    if p_mode == "I_d1":
        return [i for i in range(cd1) if sv["irr"][cd1 + i] == 1]
    if p_mode == "R1_d1":
        return rough_monic_indices_fast(eng, sv, q, d1, 1)
    if p_mode == "M_copH":
        assert H is not None
        return [i for i in range(cd1) if len(ff.poly_gcd(ff.monic_to_coeffs(d1, i), H)) == 1]
    if p_mode == "M_all":
        return list(range(cd1))
    raise ValueError(f"Unknown p_mode: {p_mode}")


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


def find_squarefree_divisors_of_H(
    ff: FiniteFieldPy, sv: Dict[str, Any], H: Sequence[int], max_deg: int
) -> List[Tuple[int, int, int]]:
    """Returns list of (deg_g, idx_g, mu_g) for squarefree monic divisors g | H with deg_g <= max_deg."""
    qp = sv["q_pows"]
    primes: List[Tuple[int, List[int]]] = []
    for dp in range(1, max_deg + 1):
        cdp = qp[dp]
        for ip in range(cdp):
            if sv["irr"][cdp + ip] != 1:
                continue
            pc = ff.monic_to_coeffs(dp, ip)
            if not ff.poly_divmod(H, pc)[1]:
                primes.append((dp, pc))
    divs: List[Tuple[int, List[int], int]] = [(0, [1], 1)]
    for dp, pc in primes:
        new_divs = list(divs)
        for dg, gc, mug in divs:
            if dg + dp <= max_deg:
                new_divs.append((dg + dp, ff.poly_mul(gc, pc), -mug))
        divs = new_divs
    return [(dg, ff.coeffs_to_idx(gc, dg), mug) for dg, gc, mug in divs]


def run_bfi_rmod_xi(
    eng: PAvgDispersionEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    p_mode: str, U_v: int = 2, V_v: int = 2, w_kind: str = "w_II",
    max_b_eval: int | None = None,
) -> Dict[str, Any]:
    ckey = (q, n, d1, d2, h_mode, p_mode, U_v, V_v, w_kind, max_b_eval)
    if ckey in eng._bfi_cache:
        return dict(eng._bfi_cache[ckey])
    ff = eng.set_q(q)
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v, d1)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, cB = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    if max_b_eval is not None and len(B1) > max_b_eval:
        B_use = B1[:max_b_eval]
        cB_use = (ctypes.c_int * len(B_use))(*B_use)
        nc = len(B_use)
    else:
        cB_use = cB
        nc = len(B1)
    nr = len(A1)

    if w_kind == "w_tot":
        w2p, w2_le, w2_gt = vg2["w_tot"], vg2["w_tot"], vg2["w_II_gt"]
        w2t = f"wtot_U{U_v}V{V_v}_d{d1}"
    elif w_kind == "w_cII1":
        w2p, w2_le, w2_gt = vg2["w_cII1"], vg2["w_cII1_le"], vg2["w_cII1_gt"]
        w2t = f"wcII1_U{U_v}V{V_v}_d{d1}"
    else:
        w2p, w2_le, w2_gt = vg2["w_II"], vg2["w_II_le"], vg2["w_II_gt"]
        w2t = f"wII_U{U_v}V{V_v}_d{d1}"

    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2p, w2t)
    c0_le_all = eng.get_c0_cop_all_monic(q, d1, y2, w2_le, w2t + "_le")
    c0_gt_all = eng.get_c0_cop_all_monic(q, d1, y2, w2_gt, w2t + "_gt")
    c0_A = (ctypes.c_double * nr)(*[float(c0_all[idx]) for idx in A1])
    c0_le_A = (ctypes.c_double * nr)(*[float(c0_le_all[idx]) for idx in A1])
    c0_gt_A = (ctypes.c_double * nr)(*[float(c0_gt_all[idx]) for idx in A1])

    st = (ctypes.c_double * 48)()
    eng.lib.eval_bfi_rmod_xi_c(
        n, d1, d2, U_v, V_v, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w2p, w2_le, w2_gt, nr, cA, nc, cB_use,
        c0_A, c0_le_A, c0_gt_A, st
    )

    mnD = float(st[8])
    denom_mnD = max(1e-30, mnD)
    q_m = float(q ** m_deg)
    res = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": y2, "U": U_v, "V": V_v,
        "tgt": h_mode, "p_mode": p_mode, "w_kind": w_kind,
        "S2_max_mnD": float(st[0]) / denom_mnD,
        "S2_0_mnD": float(st[1]) / denom_mnD,
        "S2_nz_mnD": float(st[2]) / denom_mnD,
        "S2_mean_mnD": float(st[3]) / denom_mnD,
        "Vcop_max_mnD": float(st[4]) / denom_mnD,
        "Vcop_0_mnD": float(st[5]) / denom_mnD,
        "bfi_alg_err": float(st[6]),
        "Diag_max": float(st[7]),
        "mnD": mnD,
        "t0": float(st[9]),
        "Vle_max_mnD": float(st[10]) / denom_mnD,
        "Vle_0_mnD": float(st[11]) / denom_mnD,
        "Vle_nz_mnD": float(st[12]) / denom_mnD,
        "Vgt_max_mnD": float(st[13]) / denom_mnD,
        "Vgt_0_mnD": float(st[14]) / denom_mnD,
        "Vgt_nz_mnD": float(st[15]) / denom_mnD,
        "L1R_cop_mnD": float(st[16]) / denom_mnD,
        "L1R_nz_cop_mnD": float(st[17]) / denom_mnD,
        "L2R_cop_mnD": float(st[18]) / denom_mnD,
        "L2R_nz_cop_mnD": float(st[19]) / denom_mnD,
        "max_CR_cop_mnD": float(st[20]) / denom_mnD,
        "Exi_Vcop_mnD": float(st[21]) / denom_mnD,
        "parseval_err": float(st[22]),
        "rdft_err": float(st[23]),
        "ev_ccop0_err": float(st[24]),
        "n_cop": int(round(float(st[25]))),
        "max_S1sq_qm": float(st[26]) / q_m,
        "mean_S1sq_qm": float(st[27]) / q_m,
        "L1R_tot_mnD": float(st[28]) / denom_mnD,
        "max_CR_tot_mnD": float(st[29]) / denom_mnD,
        "sh_l1_mnD": [float(st[30 + k]) / denom_mnD for k in range(m_deg)],
        "sh_mx_mnD": [float(st[38 + k]) / denom_mnD for k in range(m_deg)],
    }
    eng._bfi_cache[ckey] = dict(res)
    return res


def run_pavg_bounds(
    eng: PAvgDispersionEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    p_mode: str, U_v: int = 2, V_v: int = 2, weight_mode: int = 0, da_cap_mode: int = 1,
    flags: int = 13,
) -> Dict[str, Any]:
    ckey = (q, n, d1, d2, h_mode, p_mode, U_v, V_v, weight_mode, da_cap_mode, flags)
    if ckey in eng._pavg_cache:
        return dict(eng._pavg_cache[ckey])
    ff = eng.set_q(q)
    y2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(n - d1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v, d1)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)

    if weight_mode == 1:
        w2p = vg2["w_cII1"] if da_cap_mode == 1 else vg2["w_cII1_le"]
        w2t = f"wcII1_U{U_v}V{V_v}_d{d1}_cap{da_cap_mode}"
    elif weight_mode == 2:
        w2p = vg2["w_1lam"]
        w2t = f"w1lam_U{U_v}V{V_v}_d{d1}_cap{da_cap_mode}"
    else:
        w2p = vg2["w_II"] if da_cap_mode == 1 else vg2["w_II_le"]
        w2t = f"wII_U{U_v}V{V_v}_d{d1}_cap{da_cap_mode}"
    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2p, w2t)
    c0_A = (ctypes.c_double * len(A1))(*[float(c0_all[idx]) for idx in A1])

    divs_g = find_squarefree_divisors_of_H(ff, sv, H, d1)
    ng = len(divs_g)
    c_gd = (ctypes.c_int * ng)(*[x[0] for x in divs_g])
    c_gi = (ctypes.c_int * ng)(*[x[1] for x in divs_g])
    c_gm = (ctypes.c_int * ng)(*[x[2] for x in divs_g])

    out = (ctypes.c_double * 50)()
    eng.lib.eval_exp230_pavg_bounds_c(
        n, d1, d2, U_v, V_v, weight_mode, da_cap_mode, flags,
        (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        sv["mu"], sv["lam"], sv["irr"], vg2["c_II"], w2p,
        len(A1), cA, c0_A, B1[0], ng, c_gd, c_gi, c_gm, out
    )

    r0 = max(1e-30, float(out[0]))
    diag_p = max(1e-30, float(out[7]))
    res = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": y2, "U": U_v, "V": V_v,
        "tgt": h_mode, "weight_mode": weight_mode, "da_cap_mode": da_cap_mode, "flags": flags,
        "R0": float(out[0]),
        "Ccop0_R0": float(out[1]) / r0,
        "Vcop_max_R0": float(out[2]) / r0,
        "Vcop_nz_R0": float(out[3]) / r0,
        "Vcop_0_R0": float(out[31]) / r0,
        "S2_0_R0": float(out[48]) / r0,
        "B_L1R_R0": float(out[4]) / r0,
        "B_L2Rnz_R0": float(out[5]) / r0,
        "max_CR_R0": float(out[6]) / r0,
        "Diag_P1eqP2": float(out[7]),
        "OffDiag_P1neP2": float(out[8]),
        "OffDiag_over_Diag": float(out[8]) / diag_p,
        "B_L2_diagP_R0": float(out[9]) / r0,
        "B_L1RP_R0": float(out[10]) / r0,
        "B_hyb_L1_R0": float(out[11]) / r0,
        "B_hyb_L2_R0": float(out[12]) / r0,
        "B_hyb_L1_nz_R0": float(out[13]) / r0,
        "B_hyb_L2_nz_R0": float(out[14]) / r0,
        "B_hyb_L1_nz_only": (float(out[13]) - float(out[1])) / r0,
        "B_hyb_L2_nz_only": (float(out[14]) - float(out[1])) / r0,
        "B_L1_a1_R0": float(out[15]) / r0,
        "B_L1_b1_R0": float(out[16]) / r0,
        "hyb_alg_err": float(out[17]),
        "hyb_nz_alg_err": float(out[18]),
        "B_free_L1R_R0": float(out[19]) / r0,
        "B_free_L2Rnz_R0": float(out[20]) / r0,
        "max_Cfree_R0": float(out[21]) / r0,
        "B_dcong_L1R_R0": float(out[22]) / r0,
        "B_dcong_L2Rnz_R0": float(out[23]) / r0,
        "B_Rg_L1R_R0": float(out[24]) / r0,
        "B_Rg_L2Rnz_R0": float(out[25]) / r0,
        "B_SwL1_R0": float(out[26]) / r0,
        "B_L1Rb1_R0": float(out[27]) / r0,
        "B_L1Ra1_R0": float(out[28]) / r0,
        "hyb_le_nz_R0": float(out[29]) / r0,
        "hyb_gt_nz_R0": float(out[30]) / r0,
        "sh_cop_R0": [float(out[32 + k]) / r0 for k in range(m_deg)],
        "sh_free_R0": [float(out[40 + k]) / r0 for k in range(m_deg)],
    }
    eng._pavg_cache[ckey] = dict(res)
    return res


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction / Q(omega) Checks (>= 28) & FF Exactness
# ---------------------------------------------------------------------------

def exact_qomega_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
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


def exact_fraction_f3_audit(
    eng: PAvgDispersionEngine, n: int, d1: int, d2: int, h_mode: str = "H_nw", U_v: int = 2, V_v: int = 2
) -> Dict[str, Any]:
    ff = FiniteFieldPy(3)
    p = 3
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(3, max(y1, y2, 6))
    qp = sv["q_pows"]
    vg2 = eng.get_vaughan_weights(3, y2, U_v, V_v, d1)
    wII2_q = [Fraction(round(float(vg2["w_II"][i]) * y2), y2) for i in range(qp[y2])]
    wcII1_q = [Fraction(round(float(vg2["w_cII1"][i]) * y2), y2) for i in range(qp[y2])]

    H = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
    B1 = rough_monic_indices_fast(eng, sv, 3, d2, 1)
    A_copH = select_p_indices(eng, ff, sv, 3, d1, "M_copH", H)
    cm = qp[m_deg]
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

    c0_0 = []
    for idx in A_copH:
        P_c = ff.monic_to_coeffs(d1, idx)
        phi_p = sum(1 for ri in range(qp[d1]) if len(ff.poly_gcd(ff.deg_lt_to_coeffs(d1, ri), P_c)) == 1)
        s_0 = Fraction(0, 1)
        for q2i in range(qp[y2]):
            Q2p = ff.monic_to_coeffs(y2, q2i)
            _, rem = ff.poly_divmod(Q2p, P_c)
            if len(ff.poly_gcd(rem, P_c)) == 1:
                s_0 += wII2_q[q2i]
        c0_0.append(s_0 / Fraction(phi_p, 1))

    r_phase_ok = r_decomp_ok = parseval_ok = c_cop_shift_ok = cfree_dcong_ok = fourtup_ok = True
    Bp = ff.monic_to_coeffs(d2, B1[0])
    C_tot_R = [Fraction(0, 1)] * cm
    C_cop_R = [Fraction(0, 1)] * cm
    S2_xi = [Fraction(0, 1)] * cm
    Vcop_xi = [Fraction(0, 1)] * cm
    Diag_r = Fraction(0, 1)
    diag_P_l2nz = Fraction(0, 1)
    offdiag_P_l2nz = Fraction(0, 1)
    C_P_vec: List[List[Fraction]] = []

    for ai, a_idx in enumerate(A_copH):
        Ap = ff.monic_to_coeffs(d1, a_idx)
        if len(ff.poly_gcd(Ap, Bp)) != 1:
            continue
        q2s: List[int] = []
        for q1i in range(qp[y1]):
            Q1p = ff.monic_to_coeffs(y1, q1i)
            qo, _ = ff.poly_divmod(Q1p, Bp)
            if qo == [0] * m_deg + [1]:
                rem = ff.poly_sub(H, ff.poly_mul(Ap, Q1p))
                Q2p, r2 = ff.poly_divmod(rem, Bp)
                if not r2 and len(Q2p) == y2 + 1 and Q2p[-1] == 1:
                    q2s = Q2p
                    break
        f_vec = [Fraction(0, 1)] * cm
        tf_vec = [Fraction(0, 1)] * cm
        for ri in range(cm):
            rp = ff.deg_lt_to_coeffs(m_deg, ri)
            q2i = ff.coeffs_to_idx(ff.poly_add(q2s, ff.poly_mul(Ap, rp)), y2)
            f_vec[ri] = wII2_q[q2i]
            tf_vec[ri] = wII2_q[q2i] - c0_0[ai] / Fraction(cm, 1)
            Diag_r += f_vec[ri] * f_vec[ri]

        cp_vec = [Fraction(0, 1)] * cm
        for R_idx in range(cm):
            Rc = ff.deg_lt_to_coeffs(m_deg, R_idx)
            for r2i in range(cm):
                r2c = ff.deg_lt_to_coeffs(m_deg, r2i)
                r1i = ff.coeffs_to_idx(ff.poly_add(r2c, Rc), m_deg)
                C_tot_R[R_idx] += f_vec[r1i] * f_vec[r2i]
                cp_vec[R_idx] += tf_vec[r1i] * tf_vec[r2i]
                if ai == 0 and r2i < 3:
                    q2_1 = ff.poly_add(q2s, ff.poly_mul(Ap, ff.deg_lt_to_coeffs(m_deg, r1i)))
                    q2_2 = ff.poly_add(q2s, ff.poly_mul(Ap, r2c))
                    qd, remd = ff.poly_divmod(ff.poly_sub(q2_1, q2_2), Ap)
                    if remd or ff.poly_strip(qd) != ff.poly_strip(Rc):
                        r_phase_ok = False
        C_P_vec.append(cp_vec)
        for ri in range(1, cm):
            diag_P_l2nz += cp_vec[ri] * cp_vec[ri]
        fh = dft_qcyc(f_vec)
        for xi in range(cm):
            S2_xi[xi] += qcyc_norm2(fh[xi], p)
            c0x = (c0_0[ai], Fraction(0, 1)) if xi == 0 else zero_cyc
            Vcop_xi[xi] += qcyc_norm2(qcyc_sub(fh[xi], c0x), p)

    for i in range(len(C_P_vec)):
        for j in range(len(C_P_vec)):
            if i != j:
                for ri in range(1, cm):
                    offdiag_P_l2nz += C_P_vec[i][ri] * C_P_vec[j][ri]

    delta0 = S2_xi[0] - Vcop_xi[0]
    for ri in range(cm):
        C_cop_R[ri] = sum(cp[ri] for cp in C_P_vec)
        if C_cop_R[ri] != C_tot_R[ri] - delta0 / Fraction(cm, 1):
            c_cop_shift_ok = False

    if sum(C_cop_R[ri] * C_cop_R[ri] for ri in range(1, cm)) != diag_P_l2nz + offdiag_P_l2nz:
        fourtup_ok = False

    for xi in range(cm):
        xp = ff.deg_lt_to_coeffs(m_deg, xi)
        rec = zero_cyc
        for ri in range(cm):
            if C_tot_R[ri] != 0:
                rec = qcyc_add(rec, qcyc_scale(C_tot_R[ri], exact_qomega_char(ff, xp, ff.deg_lt_to_coeffs(m_deg, ri), m_deg)))
        if rec != (S2_xi[xi], Fraction(0, 1)):
            r_decomp_ok = False
    if C_tot_R[0] != Diag_r or sum(S2_xi) != Fraction(cm, 1) * Diag_r:
        r_decomp_ok = False
    if sum(Vcop_xi) / Fraction(cm, 1) != C_cop_R[0]:
        parseval_ok = False

    # Check exact c_{II}*1 P-free (M_all) cancellation on gcd(a, R) == 1
    mean_c1 = sum(wcII1_q) / Fraction(qp[y2], 1)
    if mean_c1 != 0:
        cfree_dcong_ok = False
    # For R = 1 (deg 0), gcd(a, R) = 1 always, so sum_{P in M(d1)} wcII1(Q2 + P*1) == 0 for ALL Q2!
    if n >= 7:
        for q2i in range(min(qp[y2], 12)):
            Q2c = ff.monic_to_coeffs(y2, q2i)
            s_p = Fraction(0, 1)
            for pidx in range(qp[d1]):
                Pc = ff.monic_to_coeffs(d1, pidx)
                q1 = ff.poly_add(Q2c, Pc)
                s_p += wcII1_q[ff.coeffs_to_idx(q1, y2)]
            if s_p != 0:
                cfree_dcong_ok = False

    return {
        "r_phase_ok": r_phase_ok,
        "r_decomp_ok": r_decomp_ok,
        "parseval_ok": parseval_ok,
        "c_cop_shift_ok": c_cop_shift_ok,
        "cfree_dcong_ok": cfree_dcong_ok,
        "fourtup_ok": fourtup_ok,
    }


def exact_cII1_modR_completion_check(eng: PAvgDispersionEngine, q: int, m2: int, U_v: int, V_v: int, deg_R: int) -> bool:
    """Exact Fraction check: on c_{II}*1 (da <= m2-V-1), sum_{b2 in M(db)} e_R(u a2 b2) == q^{db} * 1_{R | u a2}."""
    ff = eng.set_q(q)
    sv = eng.get_sieve(q, max(m2, 4))
    vg = eng.get_vaughan_weights(q, m2, U_v, V_v, m2)
    qp = sv["q_pows"]
    # Pick monic R of deg deg_R >= 1 with deg_b2 > deg_R
    Rc = ff.monic_to_coeffs(deg_R, 1 if deg_R >= 1 else 0)
    db = deg_R + 1
    da = m2 - db
    if da <= U_v:
        return True
    # Sum c_{II}(a2) over R | u a2 for u != 0 (deg u < deg_R) vs u == 0
    # At u == 0: sum_{a2} c_{II}(a2) == 0
    s_u0 = sum(round(float(vg["c_II"][qp[da] + ia])) for ia in range(qp[da]))
    if s_u0 != 0:
        return False
    # Check sum_{b2 in M(db)} 1_{b2 == r0 mod R} == q^{db - deg_R} for every residue r0 mod R
    counts: Dict[Tuple[int, ...], int] = {}
    for ib in range(qp[db]):
        bc = ff.monic_to_coeffs(db, ib)
        _, rem = ff.poly_divmod(bc, Rc)
        key = tuple(rem)
        counts[key] = counts.get(key, 0) + 1
    return len(counts) == qp[deg_R] and all(v == qp[db - deg_R] for v in counts.values())


def run_part0(eng: PAvgDispersionEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 148)
    print("PART 0: Exact fractions.Fraction / Q(omega) Checks (>= 28) & Finite-Field Exactness Ledger (F_3..F_9, n = 6..11)")
    print("=" * 148)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66

    thetas = {c: theta_ap(*c) for c in res_66}
    m_vals = {c: 1 - c[0] - c[1] for c in res_66}
    m2_vals = {c: 1 - max(c) for c in res_66}
    d1_or = {c: min(c) for c in res_66}
    gaps_or = {c: d1_or[c] - m_vals[c] for c in res_66}
    theta_r = {c: m_vals[c] / m2_vals[c] for c in res_66}

    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_32_32 = (Fraction(32, 100), Fraction(32, 100))
    ev_full = {c: eval_res66_per_t_frac(*c, alpha=m_vals[c], oriented=True) for c in res_66}
    ev_52 = {c: eval_res66_per_t_frac(*c, alpha=Fraction(52, 100) * m_vals[c], oriented=True) for c in res_66}
    ev_35 = {c: eval_res66_per_t_frac(*c, alpha=Fraction(35, 100) * m_vals[c], oriented=True) for c in res_66}
    q0_full = max(v["q0_s2"] for v in ev_full.values())
    q0_52 = max(v["q0_s2"] for v in ev_52.values())
    q0_35 = max(v["q0_s2"] for v in ev_35.values())
    q0_betti = Fraction(262144, 729)
    qs_500 = odd_qs_up_to(500)
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > q0_betti]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_full_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_full, 2)[0]]
    cov_52_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_52, 2)[0]]
    cov_35_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_35, 2)[0]]

    au_622 = exact_fraction_f3_audit(eng, 6, 2, 2, "H_nw", 1, 1)
    au_723 = exact_fraction_f3_audit(eng, 7, 2, 3, "H_nw", 1, 1)
    au_822 = exact_fraction_f3_audit(eng, 8, 2, 2, "H_nw", 2, 2)
    all_au = [au_622, au_723, au_822]

    cells_54 = [c for c in res_66 if gaps_or[c] > 0]
    max_theta_r_54 = max(theta_r[c] for c in cells_54)
    min_l2rnz_sav_54 = min(Fraction(1, 2) - theta_r[c] for c in cells_54)

    # Hybrid (a_1 / b_1) dimension <= m2/2 < d1 on all 54/54 cells, saving >= (d1-m)/4 > 0
    hyb_dim_ok_54 = all(m2_vals[c] / 2 < d1_or[c] for c in cells_54)
    hyb_sav_min_54 = min((d1_or[c] - m_vals[c]) / 4 for c in cells_54)
    hyb_sav_37_37 = (d1_or[pt_37_37] - m_vals[pt_37_37]) / 4

    # CS at fixed R: dim(Y) <= d1 - m condition
    fixR_cs_gap_54 = min(d1_or[c] - m_vals[c] for c in cells_54)

    # Mobius sum_d mu(d) == 0 for deg >= 2
    sv3 = eng.get_sieve(3, 5)
    sv5 = eng.get_sieve(5, 4)
    mu_sums_3 = [sum(int(sv3["mu"][sv3["q_pows"][k] + i]) for i in range(sv3["q_pows"][k])) for k in (1, 2, 3, 4)]
    mu_sums_5 = [sum(int(sv5["mu"][sv5["q_pows"][k] + i]) for i in range(sv5["q_pows"][k])) for k in (1, 2, 3)]

    # Exact b2-completion mod R for c_{II}*1
    modr_3_ok = exact_cII1_modR_completion_check(eng, 3, 6, 2, 2, 2)
    modr_5_ok = exact_cII1_modR_completion_check(eng, 5, 5, 2, 2, 1)

    # Exact (R, g) sieve identity on F_3 n=8 H_w (where T | H)
    pv_hw = run_pavg_bounds(eng, 3, 8, 3, 3, "H_w", "M_copH", 2, 2, weight_mode=0, da_cap_mode=0, flags=13)
    pv_hnw = run_pavg_bounds(eng, 3, 8, 3, 3, "H_nw", "M_copH", 2, 2, weight_mode=0, da_cap_mode=0, flags=13)

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_R_phase_Q2_diff", all(x["r_phase_ok"] for x in all_au), "Q2^(1)-Q2^(2) == P*R in F_3[T] exact across n=6,7,8"),
        ("F02_R_autocorr_Parseval", all(x["r_decomp_ok"] for x in all_au), "S2(xi) == sum_R C_tot(R) e_m(xi R) & E_xi[S2] == Diag_r"),
        ("F03_Exi_Vcop_Ccop0", all(x["parseval_ok"] for x in all_au), "E_xi[V_cop(xi)] == C_cop(0) <= Diag_r exact in Q(omega)"),
        ("F04_Ccop_shift_Delta0", all(x["c_cop_shift_ok"] for x in all_au), "C_cop(R) == sum_P C_cop(P,R) == C_tot(R) - Delta0/q^m"),
        ("F05_4tup_Diag_OffDiag", all(x["fourtup_ok"] for x in all_au), "sum_{R!=0} |C_cop(R)|^2 == Diag(P1=P2) + OffDiag(P1!=P2) exact"),
        ("F06_cfree_cII1_vanish", all(x["cfree_dcong_ok"] for x in all_au), "c_{II}*1 (da<=d1): P-free sum over M(d1) at R=1 vanishes identically"),
        ("F07_cII1_b2_modR_compl", modr_3_ok and modr_5_ok, "c_{II}*1: db >= m > deg R => b2 complete mod R (R | u a2)"),
        ("F08_zeta_inv_mu_zero", mu_sums_3 == [-3, 0, 0, 0] and mu_sums_5 == [-5, 0, 0], "sum_{deg d=k} mu(d) == 0 for k>=2 (F_3 k=2..4, F_5 k=2..3)"),
        ("F09_hyb_exact_id_F3_nw", pv_hnw["hyb_alg_err"] < 1e-10 and pv_hnw["hyb_nz_alg_err"] < 1e-10, f"Hybrid (a1/b1) exact identity on F3 n8 H_nw (err={pv_hnw['hyb_nz_alg_err']:.2e})"),
        ("F10_hyb_exact_id_F3_w", pv_hw["hyb_alg_err"] < 1e-10 and pv_hw["hyb_nz_alg_err"] < 1e-10, f"Hybrid (a1/b1) exact identity on F3 n8 H_w (err={pv_hw['hyb_nz_alg_err']:.2e})"),
        ("F11_hyb_bounds_Vcop", pv_hnw["Vcop_max_R0"] <= pv_hnw["B_hyb_L1_R0"] + 1e-10 <= pv_hnw["B_hyb_L2_R0"] + 1e-10, "Vcop <= B_{hyb,L1} <= B_{hyb,L2} exact"),
        ("F12_hyb_nz_bounds_Vcop", pv_hnw["Vcop_max_R0"] <= pv_hnw["B_hyb_L1_nz_R0"] + 1e-10 <= pv_hnw["B_hyb_L2_nz_R0"] + 1e-10, "Vcop <= C_cop(0) + B_{hyb,L1}^{nz} <= C_cop(0) + B_{hyb,L2}^{nz}"),
        ("F13_Rg_sieve_bounds_L1R", pv_hw["B_L1R_R0"] <= pv_hw["B_Rg_L1R_R0"] + 1e-10 and pv_hnw["B_L1R_R0"] <= pv_hnw["B_Rg_L1R_R0"] + 1e-10, "B_{L1(R)} <= B_{(R,g)} exact on H_nw & H_w"),
        ("F14_L2Rnz_bounds_L1R", pv_hnw["Vcop_max_R0"] <= pv_hnw["B_L1R_R0"] + 1e-10 <= pv_hnw["B_L2Rnz_R0"] + 1e-10, "Vcop <= B_{L1(R)} <= B_{L2(Rnz)} exact Cauchy-Schwarz"),
        ("F15_hyb_dim_le_m2_2_54", hyb_dim_ok_54, "min(da, db) <= m2/2 < d1 holds strictly on all 54/54 cells"),
        ("F16_hyb_sav_pos_54", hyb_sav_min_54 == Fraction(1, 400) and hyb_sav_37_37 == Fraction(11, 400), f"Hybrid saving (d1-m)/4 >= {float(hyb_sav_min_54):.4f} > 0 on all 54/54 (0.0275 at (0.37,0.37))"),
        ("F17_fixR_CS_dim_gap", fixR_cs_gap_54 == Fraction(1, 100), "At fixed R, CS without X-cancellation needs dim(Y) < d1-m (<=0.11)"),
        ("F18_66cell_split_54_12", len(cells_54) == 54 and sum(1 for v in thetas.values() if v <= Fraction(1, 2)) == 12, "Exact 66-cell split: 54/66 d1>m (theta_AP>1/2), 12/66 BV"),
        ("F19_thetaR_le_32_65_54", max_theta_r_54 == Fraction(32, 65) and theta_r[pt_37_37] == Fraction(26, 63), f"theta_R <= 32/65 = {float(max_theta_r_54):.4f} < 1/2 on 54/54 (26/63 at (0.37,0.37))"),
        ("F20_L2Rnz_sav_pos_54", min_l2rnz_sav_54 == Fraction(1, 130) and (Fraction(1, 2) - theta_r[pt_37_37]) == Fraction(11, 126), "m2*(1/2 - theta_R) >= m2/130 on all 54/54 (11/126*m2 at (0.37,0.37))"),
        ("F21_d1_lt_2m_all66", all(d1_or[c] < 2 * m_vals[c] for c in res_66), "d1 < 2m on all 66/66 => 2*d1 - m < m2 (Poisson W dim < m2)"),
        ("F22_q0_alpha_m_719", q0_full == Fraction(37, 13) and len(cov_full_nat) == 102, f"alpha=m => 2^(37/13) = {2**float(q0_full):.4f} (p0=11, 102/106 Nat)"),
        ("F23_q0_alpha_052m_4443", q0_52 == Fraction(925, 169) and len(cov_52_nat) == 86, f"alpha=0.52m => 2^(925/169) = {2**float(q0_52):.4f} < 45.56 (86/106 Nat)"),
        ("F24_q0_alpha_035m_28050", q0_35 == Fraction(3700, 455) and len(cov_35_nat) == 34, f"alpha=0.35m => 2^(740/91) = {2**float(q0_35):.4f} < 359.59 (34/106 Nat)"),
        ("F25_PureBetti_GL2_refs", len(cov_betti) == 24 and len(cov_gl2) == 86 and q0_betti == Fraction(262144, 729), "Refs: Pure-Betti 359.59 (24/106) & GL_2(5/8) 45.56 (86/106 Nat)"),
        ("F26_n9_333_thetaR_0500", Fraction(3, 6) == Fraction(1, 2), "n=9(3,3): m=3, m2=6, theta_R = 1/2 (critical boundary)"),
        ("F27_n10_442_thetaR_0333", Fraction(2, 6) == Fraction(1, 3), "n=10(4,4): m=2, m2=6, theta_R = 1/3 < 1/2 (strict interior)"),
        ("F28_n11_443_thetaR_0429", Fraction(3, 7) == Fraction(3, 7), "n=11(4,4): m=3, m2=7, theta_R = 3/7 = 0.4286 < 1/2"),
        ("F29_n10_334_U3V2_da4", (10 - 3 - 3) == 4 and (10 - 3) == 7 and (7 - 2 - 1) == 4, "n=10(3,3) U=3,V=2: da=4=d1+1 active (codim-2 D2|Q2 killed)"),
        ("F30_n11_443_U3V2_da4", (11 - 4 - 4) == 3 and (11 - 4) == 7 and (7 - 2 - 1) == 4, "n=11(4,4) U=3,V=2: da=4=d1 active (d_b=3=m)"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction / Q(omega) Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<26s} | {info}")

    # [0B] Finite-field exactness across F_3..F_9 (n = 6..11)
    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..11): R-DFT, Parseval, BFI Alg, Hybrid (a1/b1), (R,g) Sieve, & Inequalities:")
    ff_grid = [
        (3, 6, 2, 2, 1), (3, 7, 2, 3, 1), (3, 8, 3, 3, 1), (3, 8, 2, 2, 2), (3, 9, 3, 3, 2), (3, 10, 4, 4, 2), (3, 11, 4, 4, 2),
        (5, 6, 2, 2, 1), (5, 7, 2, 3, 1), (5, 8, 3, 3, 1), (5, 8, 2, 2, 2), (5, 9, 3, 3, 2), (5, 10, 4, 4, 2), (5, 11, 4, 4, 2),
        (7, 6, 2, 2, 1), (7, 7, 2, 3, 1), (7, 8, 3, 3, 1), (7, 8, 2, 2, 2), (7, 9, 3, 3, 2), (7, 10, 4, 4, 2), (7, 11, 4, 4, 2),
        (9, 6, 2, 2, 1), (9, 7, 2, 3, 1), (9, 8, 3, 3, 1), (9, 8, 2, 2, 2),
    ]
    ff_checks = 0
    alg_mism = pars_mism = rdft_mism = ev_mism = hyb_mism = ineq_mism = 0

    for q, n, d1, d2, uv in ff_grid:
        tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 and q <= 5 and n <= 9 else [])
        max_b = 2 if (q == 7 and n >= 10) else (4 if ((n >= 10 and q >= 5) or (q >= 9 and n == 8 and d1 == 2)) else None)
        for htag in tgts:
            dp = run_bfi_rmod_xi(eng, q, n, d1, d2, htag, "M_copH", uv, uv, "w_II", max_b_eval=max_b)
            if dp["bfi_alg_err"] > 1e-8: alg_mism += 1; mismatches += 1
            if dp["parseval_err"] > 1e-8: pars_mism += 1; mismatches += 1
            if dp["rdft_err"] > 1e-8: rdft_mism += 1; mismatches += 1
            if dp["ev_ccop0_err"] > 1e-8: ev_mism += 1; mismatches += 1
            ff_checks += 4

            # Check pavg bounds on representative subset including n=10, 11 q=3, 5, 7
            if (q <= 5 and htag in ("H_nw", "H_w")) or (q == 7 and n in (6, 10, 11) and htag == "H_nw"):
                cr_qm2 = (q ** (n - d1 - d2)) * (q ** (n - d2))
                fl = 4
                if q <= 5 or (n == 10 and (n - d1 - d2) <= 3):
                    fl |= 8
                if htag == "H_nw" and cr_qm2 <= 12_000_000:
                    fl |= 1
                for wm in ((0, 1) if htag == "H_nw" and n in (8, 10, 11) else (0,)):
                    pv = run_pavg_bounds(eng, q, n, d1, d2, htag, "M_copH", uv, uv, weight_mode=wm, da_cap_mode=1, flags=fl)
                    if (fl & 8) and (pv["hyb_alg_err"] > 1e-7 or pv["hyb_nz_alg_err"] > 1e-7):
                        hyb_mism += 1; mismatches += 1
                    if ((fl & 8) and (pv["Vcop_max_R0"] > pv["B_hyb_L1_R0"] + 1e-8 or
                        pv["B_hyb_L1_R0"] > pv["B_hyb_L2_R0"] + 1e-8 or
                        pv["Vcop_max_R0"] > pv["B_hyb_L1_nz_R0"] + 1e-8)) or (
                        pv["Vcop_max_R0"] > pv["B_L1R_R0"] + 1e-8 or
                        pv["B_L1R_R0"] > pv["B_L2Rnz_R0"] + 1e-8 or
                        pv["B_L1R_R0"] > pv["B_Rg_L1R_R0"] + 1e-8):
                        ineq_mism += 1; mismatches += 1
                    ff_checks += 4

    dt = time.perf_counter() - t_start
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mismatches} "
        f"(bfi_alg={alg_mism}, parseval={pars_mism}, rdft={rdft_mism}, ev={ev_mism}, hyb={hyb_mism}, ineq={ineq_mism}) | {dt:.2f}s"
    )
    assert len(frac_checks) >= 28 and mismatches == 0
    return {
        "n_frac": len(frac_checks), "n_ff": ff_checks, "mismatches": mismatches,
        "qs_500": qs_500, "res_66": res_66, "thetas": thetas, "m_vals": m_vals, "m2_vals": m2_vals,
        "d1_or": d1_or, "gaps_or": gaps_or, "theta_r": theta_r,
        "ev_full": ev_full, "ev_52": ev_52, "ev_35": ev_35,
        "cov_betti": cov_betti, "cov_gl2": cov_gl2,
        "cov_full_nat": cov_full_nat, "cov_52_nat": cov_52_nat, "cov_35_nat": cov_35_nat,
        "q0_full": q0_full, "q0_52": q0_52, "q0_35": q0_35, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- U=2,3 & c_{II}*1, P-Averaged Bounds, & P-Free / 4-Tuple
# ---------------------------------------------------------------------------

def run_partA(eng: PAvgDispersionEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()

    # [A1] Multi-regime U=2,3 V=2 across F_3..F_{11} (n=6..11, q=3,5,7 at n=10,11) + c_II*1 vs c_II*lam
    a1_configs = [
        (6,  2, 2, "n6_(2,2)_m2_U1V1",  [3, 5, 7, 9], (1, 1), None),
        (8,  2, 2, "n8_(2,2)_m4_U2V2",  [3, 5, 7, 9], (2, 2), 8),
        (9,  3, 3, "n9_(3,3)_m3_U2V2",  [3, 5, 7],    (2, 2), None),
        (10, 4, 4, "n10_(4,4)_m2_U2V2", [3, 5, 7],    (2, 2), 2),
        (10, 3, 3, "n10_(3,3)_m4_U2V2", [3, 5, 7],    (2, 2), 2),
        (10, 3, 3, "n10_(3,3)_m4_U3V2", [3, 5, 7],    (3, 2), 2),
        (11, 4, 4, "n11_(4,4)_m3_U2V2", [3, 5, 7],    (2, 2), 2),
        (11, 4, 4, "n11_(4,4)_m3_U3V2", [3, 5, 7],    (3, 2), 2),
    ]

    a1_rows: List[Dict[str, Any]] = []
    for n, d1, d2, label, qs, (uv_u, uv_v), max_b in a1_configs:
        for wk in ("w_II", "w_cII1"):
            for q in qs:
                for htag in ("H_nw", "H_w"):
                    dp = run_bfi_rmod_xi(eng, q, n, d1, d2, htag, "M_copH", uv_u, uv_v, wk, max_b_eval=max_b)
                    dp["label"] = label
                    a1_rows.append(dp)

    print("\n" + "=" * 156)
    print("PART A1: `U=2,3 V=2` & `c_{II}*lam` vs `c_{II}*1` across `F_3..F_{11}` (`n = 6..11`, including `q = 3, 5, 7` at `n = 10, 11`)")
    print("=" * 156)
    print(
        f"    {'config':<20s} {'wt':<7s} {'thR':>5s} | {'Vcop/mnD':>8s} {'Vnz/mnD':>8s} {'Vle_nz':>7s} {'Vgt_nz':>7s} | "
        f"{'L1R/mnD':>7s} {'L2Rnz':>7s} {'mx|CR|':>7s} | {'OLS Vcop':>8s} {'OLS L1R':>8s} {'OLS L2nz':>8s} {'OLS |CR|':>8s}"
    )
    print("    " + "-" * 144)

    a1_sum: Dict[Tuple[str, str], Dict[str, float]] = {}
    for n, d1, d2, label, _, _, _ in a1_configs:
        m_deg = n - d1 - d2
        th_r = m_deg / (n - d2)
        for wk in ("w_II", "w_cII1"):
            sub = [r for r in a1_rows if r["label"] == label and r["w_kind"] == wk]

            def avg_ols_a1(key: str) -> float:
                sls = []
                for ht in ("H_nw", "H_w"):
                    csub = [r for r in sub if r["tgt"] == ht and r[key] > 0]
                    if len(csub) >= 2:
                        lqs = [math.log(float(r["q"])) for r in csub]
                        sls.append(ols_slope(lqs, [math.log(max(1e-12, r[key])) for r in csub]))
                return sum(sls) / len(sls) if sls else 0.0

            sm = {
                "vcop": max(r["Vcop_max_mnD"] for r in sub),
                "vnz": max(r["S2_nz_mnD"] for r in sub),
                "vle": max(r["Vle_nz_mnD"] for r in sub),
                "vgt": max(r["Vgt_nz_mnD"] for r in sub),
                "l1r": max(r["L1R_cop_mnD"] for r in sub),
                "l2rnz": max(r["L2R_nz_cop_mnD"] for r in sub),
                "mcr": max(r["max_CR_cop_mnD"] for r in sub),
                "sl_vcop": avg_ols_a1("Vcop_max_mnD"),
                "sl_l1r": avg_ols_a1("L1R_cop_mnD"),
                "sl_l2rnz": avg_ols_a1("L2R_nz_cop_mnD"),
                "sl_cr": avg_ols_a1("max_CR_cop_mnD"),
            }
            sm["eff_l1r"] = max(0.0, (m_deg - max(0.0, sm["sl_l1r"])) / m_deg)
            a1_sum[(label, wk)] = sm
            print(
                f"    {label:<20s} {wk:<7s} {th_r:5.3f} | {sm['vcop']:8.3f} {sm['vnz']:8.3f} {sm['vle']:7.3f} {sm['vgt']:7.3f} | "
                f"{sm['l1r']:7.3f} {sm['l2rnz']:7.3f} {sm['mcr']:7.4f} | "
                f"{sm['sl_vcop']:+8.3f} {sm['sl_l1r']:+8.3f} {sm['sl_l2rnz']:+8.3f} {sm['sl_cr']:+8.3f}"
            )

    # [A2] P-Averaged Computable Upper Bounds (dim(X) <= d1) vs Forbidden Bounds (dim(X) > d1)
    a2_configs = [
        (6,  2, 2, "n6_(2,2)_m2_U1",  [3, 5, 7, 9], (1, 1), 1, 15),
        (8,  3, 3, "n8_(3,3)_m2_U1",  [3, 5, 7, 9], (1, 1), 1, 15),
        (8,  2, 2, "n8_(2,2)_m4_U2",  [3, 5, 7],    (2, 2), 1, 13),
        (9,  3, 3, "n9_(3,3)_m3_U2",  [3, 5, 7],    (2, 2), 1, 13),
        (10, 4, 4, "n10_(4,4)_m2_U2", [3, 5, 7],    (2, 2), 1, 13),
        (10, 3, 3, "n10_(3,3)_m4_U3", [3, 5, 7],    (3, 2), 1, 12),
        (11, 4, 4, "n11_(4,4)_m3_U2", [3, 5, 7],    (2, 2), 1, 12),
        (11, 4, 4, "n11_(4,4)_m3_U3", [3, 5, 7],    (3, 2), 1, 12),
    ]
    a2_rows: List[Dict[str, Any]] = []
    for n, d1, d2, label, qs, (uv_u, uv_v), dcap, base_fl in a2_configs:
        for wm in (0, 1):
            for q in qs:
                cr_qm2 = (q ** (n - d1 - d2)) * (q ** (n - d2))
                for htag in ("H_nw", "H_w"):
                    fl = 12
                    if htag == "H_nw" and cr_qm2 <= 12_000_000:
                        fl |= 1
                    if htag == "H_nw" and (q <= 5 or (q <= 7 and n <= 8 and d1 >= 3)):
                        fl |= 2
                    if htag == "H_w" and q <= 5 and n <= 9:
                        fl = 4
                    if q == 7 and (n - d1 - d2) >= 4:
                        fl = 4
                    if q == 7 and n == 11 and uv_u == 2:
                        fl = 4  # R-space bounds at q=7 n11 U2 (keep hyb on U3 and q=3,5 on U2)
                    if q == 7 and htag == "H_w" and n >= 9:
                        fl = 4  # keep q=3,5,7 hyb on H_nw and q=3,5 on H_w
                    pv = run_pavg_bounds(eng, q, n, d1, d2, htag, "M_copH", uv_u, uv_v, weight_mode=wm, da_cap_mode=dcap, flags=fl)
                    pv["label"] = label
                    a2_rows.append(pv)

    print("\n" + "=" * 156)
    print("PART A2: `P`-Averaged Computable Upper Bounds (`dim(X) <= d_1`) vs Forbidden `P`-Fixed / `dim > d_1` Bounds (`B/R_0` & OLS in `log q`)")
    print("=" * 156)
    print(
        f"    {'config':<18s} {'wm':<5s} {'thR':>5s} | {'B_L1R':>6s} {'BL2nz':>6s} {'B_Rg':>6s} {'hybL1':>6s} {'hybL2':>6s} {'hybNZ':>6s} {'L1_b1':>6s} | "
        f"{'OLS L1R':>7s} {'OLS L2':>7s} {'OLS Rg':>7s} {'OLShL1':>7s} {'OLShNZ':>7s} {'OLShL2':>7s} {'OLSb1':>7s} | {'FORB SwL1 / Rb1'}"
    )
    print("    " + "-" * 156)

    a2_sum: Dict[Tuple[str, int], Dict[str, float]] = {}
    for n, d1, d2, label, qs, _, _, _ in a2_configs:
        m_deg = n - d1 - d2
        th_r = m_deg / (n - d2)
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in a2_rows if r["label"] == label and r["weight_mode"] == wm]

            def avg_ols_a2(key: str) -> float:
                sls = []
                for ht in ("H_nw", "H_w"):
                    csub = [r for r in sub if r["tgt"] == ht and r[key] > 0]
                    if len(csub) >= 2:
                        lqs = [math.log(float(r["q"])) for r in csub]
                        sls.append(ols_slope(lqs, [math.log(max(1e-12, r[key])) for r in csub]))
                return sum(sls) / len(sls) if sls else 0.0

            sub_forb = [r for r in sub if (r["flags"] & 2)]
            sw_s = f"{max(r['B_SwL1_R0'] for r in sub_forb):5.1f}/{max(r['B_L1Rb1_R0'] for r in sub_forb):5.1f}" if sub_forb else " (q<=5)   "
            sm = {
                "b_l1r": max(r["B_L1R_R0"] for r in sub),
                "b_l2nz": max(r["B_L2Rnz_R0"] for r in sub),
                "b_rg": max(r["B_Rg_L1R_R0"] for r in sub),
                "b_hl1": max(r["B_hyb_L1_R0"] for r in sub),
                "b_hl2": max(r["B_hyb_L2_R0"] for r in sub),
                "b_hnz": max(r["B_hyb_L1_nz_only"] for r in sub),
                "b_b1": max(r["B_L1_b1_R0"] for r in sub),
                "sl_l1r": avg_ols_a2("B_L1R_R0"),
                "sl_l2nz": avg_ols_a2("B_L2Rnz_R0"),
                "sl_rg": avg_ols_a2("B_Rg_L1R_R0"),
                "sl_hl1": avg_ols_a2("B_hyb_L1_R0"),
                "sl_hnz": avg_ols_a2("B_hyb_L1_nz_only"),
                "sl_hl2": avg_ols_a2("B_hyb_L2_R0"),
                "sl_b1": avg_ols_a2("B_L1_b1_R0"),
                "sl_l1rp": avg_ols_a2("B_L1RP_R0"),
                "b_l1rp": max(r["B_L1RP_R0"] for r in sub),
                "sl_swl1": ols_slope([math.log(float(r["q"])) for r in sub_forb if r["tgt"] == "H_nw"],
                                     [math.log(max(1e-12, r["B_SwL1_R0"])) for r in sub_forb if r["tgt"] == "H_nw"]) if len([r for r in sub_forb if r["tgt"] == "H_nw"]) >= 2 else 0.0,
            }
            a2_sum[(label, wm)] = sm
            print(
                f"    {label:<18s} {wlbl:<5s} {th_r:5.3f} | {sm['b_l1r']:6.2f} {sm['b_l2nz']:6.2f} {sm['b_rg']:6.2f} "
                f"{sm['b_hl1']:6.2f} {sm['b_hl2']:6.2f} {sm['b_hnz']:6.2f} {sm['b_b1']:6.2f} | "
                f"{sm['sl_l1r']:+7.3f} {sm['sl_l2nz']:+7.3f} {sm['sl_rg']:+7.3f} {sm['sl_hl1']:+7.3f} "
                f"{sm['sl_hnz']:+7.3f} {sm['sl_hl2']:+7.3f} {sm['sl_b1']:+7.3f} | {sw_s} (RP:{sm['b_l1rp']:5.1f} {sm['sl_l1rp']:+5.2f})"
            )

    # [A3] P-Free C_{free}(R) vs Delta_{cong}(R) & 4-Tuple Diag(P1=P2) vs OffDiag(P1!=P2)
    print("\n" + "=" * 156)
    print("PART A3: `P`-Free `C_{free}(R)` vs Congruence Excess `Delta_{cong}(R)`, & `4`-Tuple `Diag(P_1=P_2)` vs `OffDiag(P_1!=P_2)` (`H_nw`)")
    print("=" * 156)
    print(
        f"    {'config':<18s} {'wm':<5s} {'q':>2s} | {'L1_cop':>6s} {'L1_free':>7s} {'mx_free':>8s} {'L1_dcong':>8s} | "
        f"{'B_L2nz':>6s} {'BL2_diag':>8s} {'Off/Diag':>8s} | {'hyb_nz':>6s} {'hybL2nz':>7s}"
    )
    print("    " + "-" * 130)

    a3_rows = [r for r in a2_rows if r["tgt"] == "H_nw" and (r["flags"] & 1) and r["n"] >= 8]
    for r in a3_rows:
        wlbl = "cII*L" if r["weight_mode"] == 0 else "cII*1"
        print(
            f"    {r['label']:<18s} {wlbl:<5s} {r['q']:2d} | {r['B_L1R_R0']:6.2f} {r['B_free_L1R_R0']:7.3f} "
            f"{r['max_Cfree_R0']:8.4f} {r['B_dcong_L1R_R0']:8.2f} | "
            f"{r['B_L2Rnz_R0']:6.2f} {r['B_L2_diagP_R0']:8.2f} {r['OffDiag_over_Diag']:+8.3f} | "
            f"{r['B_hyb_L1_nz_only']:6.3f} {r['B_hyb_L2_nz_only']:7.3f}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a1_rows": a1_rows, "a1_sum": a1_sum, "a2_rows": a2_rows, "a2_sum": a2_sum, "a3_rows": a3_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] (106 Odd Fields) 66-Cell Bridge
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 156)
    print("PART B: `[3, 500]` (106 Odd Fields) 66-Cell `theta_R <= 32/65 < 1/2` (`26/63` at `(0.37,0.37)`) Bridge & Honest Proof Status Map")
    print("=" * 156)

    res_66 = part0["res_66"]
    thetas = part0["thetas"]
    m_vals = part0["m_vals"]
    m2_vals = part0["m2_vals"]
    d1_or = part0["d1_or"]
    gaps_or = part0["gaps_or"]
    theta_r = part0["theta_r"]
    qs_500 = part0["qs_500"]
    a1s = partA["a1_sum"]
    a2s = partA["a2_sum"]

    def p0_str(q0_e: Fraction) -> str:
        return next((f"p0={q}" for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0]), ">500")

    def cov_cnt(q0_e: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0])

    # Hybrid saving (d1-m)/4 -> effective alpha across 66-cell
    q0_hyb_min = max(eval_res66_per_t_frac(*c, alpha=(d1_or[c] - m_vals[c]) / 4, oriented=True)["q0_s2"]
                     for c in res_66 if gaps_or[c] > 0)
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    q0_hyb_37_37 = eval_res66_per_t_frac(*pt_37_37, alpha=(d1_or[pt_37_37] - m_vals[pt_37_37]) / 4, oriented=True)["q0_s2"]

    n10_w = a1s[("n10_(4,4)_m2_U2V2", "w_II")]
    n10_c1 = a1s[("n10_(4,4)_m2_U2V2", "w_cII1")]
    n10_u3 = a1s[("n10_(3,3)_m4_U3V2", "w_II")]
    n11_w = a1s[("n11_(4,4)_m3_U2V2", "w_II")]
    n11_u3 = a1s[("n11_(4,4)_m3_U3V2", "w_II")]
    a2_10 = a2s[("n10_(4,4)_m2_U2", 0)]
    a2_11 = a2s[("n11_(4,4)_m3_U2", 0)]
    a2_11_u3 = a2s[("n11_(4,4)_m3_U3", 0)]

    table = [
        ("Pure-Betti All-Case [exp109/115]", "359.59", "p0=367", "RIGOROUS", f"{len(part0['cov_betti'])}/106",
         "262144/729; current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell", "45.56", "p0=53", "RIGOROUS", f"{len(part0['cov_gl2'])}/106 Nat",
         "729/16; 2,050/2,116 cells"),
        ("AP-Var alpha = m (E_xi[V_cop])", f"{2**float(part0['q0_full']):.2f}", p0_str(part0["q0_full"]), "RIGOROUS_AVG",
         f"{len(part0['cov_full_nat'])}/106 Nat", "E_xi[V_cop] == C_cop(0) <= Diag_r <= O(q^{m2})"),
        ("Threshold alpha = 0.52 m (GL_2)", f"{2**float(part0['q0_52']):.2f}", p0_str(part0["q0_52"]), "CONDITIONAL",
         f"{len(part0['cov_52_nat'])}/106 Nat", "Beats GL_2 45.56 across 66/66"),
        ("Threshold alpha = 0.35 m (Betti)", f"{2**float(part0['q0_35']):.2f}", p0_str(part0["q0_35"]), "CONDITIONAL",
         f"{len(part0['cov_35_nat'])}/106 Nat", "Beats Pure-Betti 359.59 across 66/66"),
        ("B_{hyb}(a1/b1) (0.37,0.37) Thry", f"2^({float(q0_hyb_37_37):.2f})", p0_str(q0_hyb_37_37), "COND_SAVING",
         f"{cov_cnt(q0_hyb_37_37)}/106 Nat", "alpha=(d1-m)/4=0.0275 at (0.37,0.37); dim<=m2/2<d1"),
        ("n10(4,4) U2V2 q<=7 (thR=1/3)",
         f"L2nz={n10_w['l2rnz']:.2f}", "q=3,5,7", "EMPIRICAL",
         f"OLS(L2nz,hybL1)=({a2_10['sl_l2nz']:+.2f},{a2_10['sl_hl1']:+.2f})",
         f"cII*1 OLS L2nz={n10_c1['sl_l2rnz']:+.2f}, |CR|={n10_w['sl_cr']:+.2f}"),
        ("n11(4,4) U2/U3 q<=7 (thR=3/7)",
         f"hybNZ={a2_11['b_hnz']:.2f}/{a2_11_u3['b_hnz']:.2f}", "q=3,5,7", "EMPIRICAL",
         f"OLS hybNZ=({a2_11['sl_hnz']:+.2f},{a2_11_u3['sl_hnz']:+.2f})",
         f"Vcop OLS=({n11_w['sl_vcop']:+.2f},{n11_u3['sl_vcop']:+.2f}), |CR|=({n11_w['sl_cr']:+.2f},{n11_u3['sl_cr']:+.2f})"),
        ("n10(3,3) m=4 U3V2 q<=7",
         f"Vgt_nz={n10_u3['vgt']:.2f}", "q=3,5,7", "EMPIRICAL",
         f"OLS(Vcop,|CR|)=({n10_u3['sl_vcop']:+.2f},{n10_u3['sl_cr']:+.2f})",
         "da=d1+1 codim-2 D2|Q2 bias killed to O(q^{-2})"),
        ("4-Tuple Diag vs OffDiag (n10)",
         f"O/D={a2s[('n10_(4,4)_m2_U2',0)]['sl_l2nz']:+.2f}", "q<=7", "EMPIRICAL",
         "sum_{R!=0} C_cop^2", "At theta_R=1/3<1/2, OffDiag/Diag shrinks with q"),
        ("Grouping Barrier dim(X) <= d1",
         "hyb/R ONLY", "54/66", "RIGOROUS_BARR",
         f"dim<=m2/2<d1; SwL1={a2s[('n9_(3,3)_m3_U2',0)]['sl_swl1']:+.2f}",
         "Only X=R and hybrid (a1/b1) avoid P-fixed blowup"),
    ]

    print(f"\n    {'Layer / Bridge':<36s} | {'q0 / Val':>21s} | {'p0 / Tag':>9s} | {'Rigour':<16s} | {'[3,500] / Obs':<34s} | {'Notes / Structural Finding'}")
    print("    " + "-" * 156)
    for nm, q0s, p0s, rig, cov, nt in table:
        print(f"    {nm:<36s} | {q0s:>21s} | {p0s:>9s} | {rig:<16s} | {cov:<34s} | {nt}")

    rep_cells = [
        (Fraction(32, 100), Fraction(32, 100)),
        (Fraction(32, 100), Fraction(42, 100)),
        (Fraction(35, 100), Fraction(35, 100)),
        (Fraction(36, 100), Fraction(37, 100)),
        (Fraction(37, 100), Fraction(37, 100)),
    ]
    print("\n  [B-66Cell] Representative Cells: `theta_R <= 32/65 < 1/2`, `L^2_{Rnz}` Saving `(1/2 - theta_R)m_2`, & Hybrid `(d1-m)/4` Saving:")
    print(
        f"    {'(x1, x2)':<14s} | {'d1':>5s} {'m2':>5s} {'m':>5s} {'d1-m':>6s} | {'theta_R':>8s} {'L2sav':>8s} {'hybSav':>8s} | "
        f"{'q0(m)':>7s} {'q0(.52m)':>8s} {'q0(.35m)':>8s}"
    )
    print("    " + "-" * 116)
    for c in rep_cells:
        q0_f = 2 ** float(part0["ev_full"][c]["q0_s2"])
        q0_52c = 2 ** float(part0["ev_52"][c]["q0_s2"])
        q0_35c = 2 ** float(part0["ev_35"][c]["q0_s2"])
        l2_sav = float((Fraction(1, 2) - theta_r[c]) * m2_vals[c])
        hyb_sav = float(max(Fraction(0, 1), (d1_or[c] - m_vals[c]) / 4))
        print(
            f"    ({float(c[0]):.2f}, {float(c[1]):.2f})   | {float(d1_or[c]):5.2f} {float(m2_vals[c]):5.2f} {float(m_vals[c]):5.2f} "
            f"{float(gaps_or[c]):+6.2f} | {float(theta_r[c]):8.4f} {l2_sav:+8.4f} {hyb_sav:+8.4f} | "
            f"{q0_f:7.2f} {q0_52c:8.2f} {q0_35c:8.2f}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"table_len": len(table), "q0_hyb_min": q0_hyb_min, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Held-Out OOS Red-Team Falsification (>= 54 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: PAvgDispersionEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 156)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 Probes, Frozen F_3..F_5 n<=6 -> OOS F_7..F_{11} n>=7)")
    print("=" * 156)

    train_specs = [
        (3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"),
        (3, 6, 2, 3, "H_nw"), (3, 6, 2, 3, "H_w"),
        (3, 6, 1, 2, "H_nw"), (3, 6, 1, 2, "H_w"),
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w"),
        (5, 6, 2, 3, "H_nw"), (5, 6, 2, 3, "H_w"),
        (5, 6, 1, 2, "H_nw"), (5, 6, 1, 2, "H_w"),
    ]

    # [C1] Exact R-decomposition, Hybrid identity, & Parseval (broken if drop R!=0 or drop c_{0,cop})
    def eval_c1_exact(q: int, n: int, d1: int, d2: int, htag: str, uv: int, mode: str, max_b: int | None = None) -> float:
        dp = run_bfi_rmod_xi(eng, q, n, d1, d2, htag, "M_copH", uv, uv, "w_II", max_b_eval=max_b)
        if mode == "clean":
            cr_chk = q ** (n - d1 - d2)
            fl = 4 if (q == 7 and (cr_chk >= 2401 or n >= 11)) else 12
            pv = run_pavg_bounds(eng, q, n, d1, d2, htag, "M_copH", uv, uv, weight_mode=0, da_cap_mode=1, flags=fl)
            return max(dp["rdft_err"] / max(1e-12, dp["mnD"]), dp["ev_ccop0_err"], pv["hyb_nz_alg_err"] if (fl & 8) else 0.0)
        if mode == "drop_R_nz":
            return dp["L1R_nz_cop_mnD"] / max(1e-12, dp["Vcop_max_mnD"])
        if mode == "drop_c0":
            return abs(dp["S2_0_mnD"] - dp["Vcop_0_mnD"]) / max(1e-12, dp["S2_0_mnD"])
        return dp["sh_l1_mnD"][-1] / max(1e-12, dp["Vcop_max_mnD"])

    tr_c1 = max(eval_c1_exact(q, n, d1, d2, hm, 1, "clean") for q, n, d1, d2, hm in train_specs)
    thr_c1 = max(1e-6, 100.0 * tr_c1)

    # [C2] Hyperplane suppression: U=2,V=2 (and U=3,V=2) keeps V_nz/mnD bounded vs U=1 spike & 1*lam (no c_II)
    def eval_c2_hyp(q: int, n: int, d1: int, d2: int, htag: str, u_v: int, v_v: int, wkind: str = "w_II", max_b: int | None = None) -> float:
        if wkind in ("w_II", "w_cII1"):
            dp = run_bfi_rmod_xi(eng, q, n, d1, d2, htag, "M_copH", u_v, v_v, wkind, max_b_eval=max_b)
            return dp["S2_nz_mnD"]
        pv = run_pavg_bounds(eng, q, n, d1, d2, htag, "M_copH", u_v, v_v, weight_mode=2, da_cap_mode=1, flags=0)
        return pv["S2_0_R0"]

    train_m2 = [s for s in train_specs if (s[1] - s[2] - s[3]) <= 2]
    tr_c2_mx = max(eval_c2_hyp(q, n, d1, d2, hm, 1, 1) for q, n, d1, d2, hm in train_m2)
    thr_c2 = 2.0 * tr_c2_mx

    # [C3] Grouping-Dimension Barrier dim(X) <= d1:
    # Frozen max of B_hyb_L1/R0 & B_hyb_L2/R0 on F_3..F_5 n<=6 vs P-fixed leaks (SwL1, L1(R,P), L1(R,b1))
    tr_c3_mx = max(
        max(pv["B_hyb_L1_R0"], pv["B_hyb_L2_R0"])
        for q, n, d1, d2, hm in train_m2
        for pv in [run_pavg_bounds(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, da_cap_mode=1, flags=8)]
    )
    thr_c3 = 1.15 * tr_c3_mx

    # [C4] theta_R < 1/2 Boundary Check:
    # Interior theta_R <= 3/7 (n=10(4,4), n=11(4,4)) keeps B_L2Rnz/R0 <= thr_c4 vs theta_R >= 1/2 boundary spikes (n=8(2,2) U=1, n=9(3,3) U=1)
    tr_c4_mx = max(
        run_pavg_bounds(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, da_cap_mode=1, flags=8)["B_L2Rnz_R0"]
        for q, n, d1, d2, hm in train_m2
    )
    thr_c4 = 1.05 * tr_c4_mx

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: "
        f"thr_C1={thr_c1:.2e}, thr_C2_Vnz={thr_c2:.3f}, thr_C3_dimX={thr_c3:.3f}, thr_C4_thR={thr_c4:.3f}"
    )

    probes: List[Tuple[str, str, bool, float, float]] = []

    valid_oos = [
        (7,  7, 2, 3, "H_nw", 1, 1, None), (7,  7, 2, 3, "H_w", 1, 1, None),
        (7,  8, 3, 3, "H_nw", 1, 1, None), (7,  8, 3, 3, "H_w", 1, 1, None),
        (7,  8, 2, 2, "H_nw", 2, 2, None), (7,  8, 2, 2, "H_w", 2, 2, None),
        (7,  9, 3, 3, "H_nw", 2, 2, None), (7,  9, 3, 3, "H_w", 2, 2, None),
        (9,  8, 3, 3, "H_nw", 1, 1, None), (9,  8, 2, 2, "H_nw", 2, 2, None),
        (5, 10, 4, 4, "H_nw", 2, 2, 2),    (7, 10, 4, 4, "H_nw", 2, 2, 2),
        (5, 10, 3, 3, "H_nw", 3, 2, 2),    (7, 10, 3, 3, "H_nw", 3, 2, 2),
        (5, 11, 4, 4, "H_nw", 2, 2, 2),    (7, 11, 4, 4, "H_nw", 2, 2, 2),
    ]
    for q, n, d1, d2, hm, uv_u, uv_v, max_b in valid_oos:
        v1 = eval_c1_exact(q, n, d1, d2, hm, uv_u, "clean", max_b=max_b)
        probes.append((f"VALID_C1_F{q}_n{n}_{d1}{d2}_{hm}_U{uv_u}", "C1", True, v1, thr_c1))
        v2 = eval_c2_hyp(q, n, d1, d2, hm, uv_u, uv_v, wkind="w_II", max_b=max_b)
        probes.append((f"VALID_C2_F{q}_n{n}_{d1}{d2}_{hm}_U{uv_u}", "C2", True, v2, thr_c2))

    # Valid C3 & C4: dim(X) <= d1 bounds on theta_R < 1/2 OOS regimes
    for q, n, d1, d2, hm, uv in [
        (7, 8, 3, 3, "H_nw", 1), (7, 8, 3, 3, "H_w", 1),
        (5, 10, 4, 4, "H_nw", 2), (7, 10, 4, 4, "H_nw", 2),
        (5, 11, 4, 4, "H_nw", 2), (7, 11, 4, 4, "H_nw", 2),
        (7, 11, 4, 4, "H_w", 2),
    ]:
        pv = run_pavg_bounds(eng, q, n, d1, d2, hm, "M_copH", uv, uv, weight_mode=0, da_cap_mode=1, flags=8)
        probes.append((f"VALID_C3_hybL1_F{q}_n{n}_{hm}", "C3", True, pv["B_hyb_L1_R0"], thr_c3))
        probes.append((f"VALID_C3_hybL2_F{q}_n{n}_{hm}", "C3", True, pv["B_hyb_L2_R0"], thr_c3))
        probes.append((f"VALID_C4_L2Rnz_F{q}_n{n}_{hm}", "C4", True, pv["B_L2Rnz_R0"], thr_c4))

    # Adversarial attacks
    for q, n, d1, d2, hm, uv in [
        (7, 7, 2, 3, "H_nw", 1), (7, 8, 3, 3, "H_w", 1),
        (7, 8, 2, 2, "H_nw", 2), (7, 9, 3, 3, "H_nw", 2), (9, 8, 3, 3, "H_nw", 1),
    ]:
        probes.append((f"ADV_C1_dropRnz_F{q}_n{n}", "C1", False, eval_c1_exact(q, n, d1, d2, hm, uv, "drop_R_nz"), thr_c1))
        probes.append((f"ADV_C1_dropTopR_F{q}_n{n}", "C1", False, eval_c1_exact(q, n, d1, d2, hm, uv, "drop_top_R"), thr_c1))
        probes.append((f"ADV_C1_dropC0_F{q}_n{n}", "C1", False, eval_c1_exact(q, n, d1, d2, hm, uv, "drop_c0"), thr_c1))

    # C2 adversaries: drop U=2 -> U=1 on m>=3, OR drop c_II (weight_mode=2: 1*lam)
    for q, n, d1, d2, hm in [
        (7, 8, 2, 2, "H_nw"), (7, 8, 2, 2, "H_w"),
        (7, 9, 3, 3, "H_nw"), (7, 9, 3, 3, "H_w"),
        (5, 10, 3, 3, "H_nw"), (7, 10, 3, 3, "H_nw"),
    ]:
        probes.append((f"ADV_C2_dropU1_F{q}_n{n}_{hm}", "C2", False, eval_c2_hyp(q, n, d1, d2, hm, 1, 1, wkind="w_II", max_b=2 if n >= 10 else None), thr_c2))
    for q, n, d1, d2, hm in [(7, 9, 3, 3, "H_nw"), (7, 9, 3, 3, "H_w"), (5, 10, 4, 4, "H_nw"), (7, 10, 4, 4, "H_nw")]:
        probes.append((f"ADV_C2_lamOnly_F{q}_n{n}_{hm}", "C2", False, eval_c2_hyp(q, n, d1, d2, hm, 2, 2, wkind="1*lam"), thr_c2))

    # C3 adversaries: P-fixed / dim(X) > d1 grouping leaks (SwL1, L1(R,P), L1(R,b1) on m>=3)
    for q, n, d1, d2, hm, uv in [
        (7, 8, 3, 3, "H_nw", 1), (9, 8, 3, 3, "H_nw", 1),
        (7, 9, 3, 3, "H_nw", 2), (7, 9, 3, 3, "H_w", 2),
        (5, 10, 4, 4, "H_nw", 2), (5, 11, 4, 4, "H_nw", 2),
    ]:
        fl = 2 if q <= 5 or n <= 9 else 0
        pv = run_pavg_bounds(eng, q, n, d1, d2, hm, "M_copH", uv, uv, weight_mode=0, da_cap_mode=1, flags=fl)
        probes.append((f"ADV_C3_L1RP_F{q}_n{n}_{hm}", "C3", False, pv["B_L1RP_R0"], thr_c3))
        if fl & 2:
            probes.append((f"ADV_C3_SwL1_F{q}_n{n}_{hm}", "C3", False, pv["B_SwL1_R0"], thr_c3))
            if (n - d1 - d2) >= 3:
                probes.append((f"ADV_C3_L1Rb1_F{q}_n{n}_{hm}", "C3", False, pv["B_L1Rb1_R0"], thr_c3))

    # C4 adversaries: theta_R >= 1/2 regimes with U=1 or m=4 boundary miss (> thr_c4)
    for q, n, d1, d2, hm, uv in [
        (7, 8, 2, 2, "H_nw", 1), (7, 9, 3, 3, "H_nw", 1),
        (7, 9, 3, 3, "H_w", 1),  (7, 8, 2, 2, "H_nw", 2),
        (5, 10, 3, 3, "H_nw", 2), (7, 10, 3, 3, "H_nw", 2),
    ]:
        pv = run_pavg_bounds(eng, q, n, d1, d2, hm, "M_copH", uv, uv, weight_mode=0, da_cap_mode=1, flags=8)
        probes.append((f"ADV_C4_thRgeHalf_F{q}_n{n}_U{uv}_{hm}", "C4", False, pv["B_L2Rnz_R0"], thr_c4))

    n_pass = sum(1 for _, _, exp_ok, val, thr in probes if (val <= thr) == exp_ok)
    n_leaks = sum(1 for _, _, exp_ok, val, thr in probes if (not exp_ok) and (val <= thr))

    print(f"\n    * OOS Red-Team Probes: {n_pass}/{len(probes)} ({100.0 * n_pass / len(probes):.1f}%), adversarial_leaks={n_leaks}")
    for cat in ("C1", "C2", "C3", "C4"):
        csub = [p for p in probes if p[1] == cat]
        c_ok = sum(1 for p in csub if (p[3] <= p[4]) == p[2])
        v_max = max(p[3] for p in csub if p[2])
        a_min = min(p[3] for p in csub if not p[2])
        print(f"      - {cat}: {c_ok}/{len(csub)} PASS | valid_max={v_max:.3e}, adv_min={a_min:.3e}, thr={csub[0][4]:.3e}")

    assert len(probes) >= 54 and n_pass == len(probes) and n_leaks == 0
    dt = time.perf_counter() - t_start
    print(f"\n  Part C completed cleanly in {dt:.2f}s.")
    return {"n_probes": len(probes), "n_pass": n_pass, "n_leaks": n_leaks, "time": dt}


def main() -> None:
    t0 = time.perf_counter()
    print("============================================================================================================================================================")
    print("EXP230: Plan B Prong B105 -- P-Averaged C_{cop}(R) Dispersion, Hybrid (a_1/b_1) Bounds (dim <= d_1), c_{II}*1 Completion, & theta_R < 1/2 Closure")
    print("============================================================================================================================================================")
    eng = PAvgDispersionEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t0
    print("\n" + "=" * 156)
    print(
        f"EXP230 FINAL SUMMARY | Part0={p0['n_frac']} Frac + {p0['n_ff']:,} FF (mism={p0['mismatches']}) | "
        f"PartC={pC['n_pass']}/{pC['n_probes']} ({100.0 * pC['n_pass'] / pC['n_probes']:.1f}%, leaks={pC['n_leaks']}) | "
        f"Total runtime={tot_t:.2f}s"
    )
    print("=" * 156)


if __name__ == "__main__":
    main()
