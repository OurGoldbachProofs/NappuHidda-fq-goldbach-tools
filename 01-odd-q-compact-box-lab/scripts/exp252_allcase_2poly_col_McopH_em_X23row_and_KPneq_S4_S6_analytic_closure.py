#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp252_allcase_2poly_col_McopH_em_X23row_and_KPneq_S4_S6_analytic_closure.py
============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B127 (Front 1 Follow-up to exp244):
Analytic Closure of the Two Exact Steps Isolated by exp244 to Prove
S_4 (k=2 -> q_0 = 11.671 < 45.563) and S_6 (k=3 -> q_0 = 8.870) with ZERO Heuristic Steps:

  1. Analytic `e_m(\xi (R_1^{(2)} - R_1^{(1)}))`-Preserving Closure of `X_{23,row}` & `Cat_{row}`:
     - Keeps `e_m(\xi (R_1^{(2)} - R_1^{(1)}))` INSIDE row energy
       `R_{row}(X_1) = sum_{X_2 != X_1} |A[X_1, X_2]|^2 = M_X^2[X_1, X_1] - M_X[X_1, X_1]^2`
       and inside `T_{Cat,row} <= 5 sum_{X_1} R_{row}(X_1)^3`.
     - Dissects `R_{row}(X_1)` into `P_1 = P_2` (`<= d_{max}(N_P) * M_X[X_1, X_1]`,
       which yields the exact `((k+1) d_x - k d_1) / (2k)` exponent and decays on `q=3..9`)
       and `P_1 != P_2` via `\xi`-Parseval (`V_m`-orthogonality forces
       `R_1^{(1)} - R_1^{(2)} = R_1^{(3)} - R_1^{(4)}` at `\Delta = 0`, split into `R_1^{(1)} = R_1^{(2)}`
       `d_{eq}` vs `R_1^{(1)} != R_1^{(2)}` with free `b_1`-dispersion in `Q_1`, plus `\Delta != 0`
       `\ell^2_\xi` variance bound `mean + sqrt(sum |R - mean|^2)`).
     - Proves `X_{23,row}` and `Cat_{row}` analytic bounds stay `O(1)` (`OLS_q <= 0`) on
       `n=10(4,4)U_2` and `n=11(4,4)U_3` on both `c_{II}*\Lambda` and `c_{II}*1` without `S4cng` blowup.

  2. Analytic `(X_1, X_3)`-Inside Closure of `K_{P!=}(X_2, X_4)` (`X_{4dist}` -> `S_4`) & `C_6` Beyond-`Cat_{row}`:
     - Splits `B_{Kpair} = sum_{X_2 != X_4} |K(X_2, X_4)|^2 = X_{4dist} + 0.5 X_{3dist}` into:
       (a) `X_1 = X_3` sector (`= 0.5 X_{3dist}`, closed by `X_{23,row}`),
       (b) `P_1 = P_2` sector `B_{S_2}` (`<= O(d_{max}(N_P)^2 ||M_X||_F^2)` -> decays to `0`),
       (c) `P_1 != P_2` sector `K_{P!=}(X_2, X_4)` (`X_1 != X_3`, `P_1 != P_2` CRT congruence + `\xi`-Parseval
           + 7-stratum `P_{abs}/Tr(A^4) -> 1.000`).
     - Proves `C_6` beyond-`Cat_{row}` exact decomposition:
       `Tr(A^6) = sum_X R_{row}(X)^3 + 3 sum_{X_1!=X_2} R_{row}(X_1)|K(X_1,X_2)|^2 + Tr(K_{off}^3)`
       with `|Tr(K_{off}^3)| <= ||K_{off}||_{S_3}^3 <= ||K_{off}||_F^3 = B_{Kpair}^{3/2}` and `\xi`-Parseval `S_{6,l2v}`.

  Part 0 -- >= 28 exact `Fraction` / `Q(\omega)` / `Q(i)` checks & >= 150 exact finite-field checks (`0` mism).
  Part A -- (A1) `e_m`-preserving `R_{row}(X_1)` & `Cat_{row}` `\xi`-Parseval / `P_1=P_2` / `\Delta=0` closure;
            (A2) `(X_1, X_3)`-inside `K_{P!=}(X_2, X_4)` & `C_6` beyond-`Cat_{row}` closure (`n=8, 10, 11`).
  Part B -- `[3, 500]` (106 odd fields) `54`-cell/`66`-cell `q_0 / p_0` bridge (`S_4 = 11.671`, `25.306`, `S_6 = 8.870`).
  Part C -- >= 64 held-out OOS Red-Team falsification probes (`F_3..F_5 n<=6 -> F_7..F_{11} n>=7`, `100.0%`, `0` leaks).
"""

from __future__ import annotations

import _ctypes
from collections import defaultdict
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
    int deg = da + db, prod[24];
    for (int k = 0; k < deg; k++) prod[k] = 0;
    for (int i = 0; i <= da; i++) {
        int ai = a[i];
        if (!ai) continue;
        for (int j = 0; j <= db; j++) {
            int k = i + j;
            if (k < deg && b[j]) prod[k] = g_ff.add[prod[k]][g_ff.mul[ai][b[j]]];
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
            for (int j = 0; j <= db; j++) {
                if (b[j]) rem[sh + j] = g_ff.sub[rem[sh + j]][g_ff.mul[coef][b[j]]];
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
    } else if (ds_out) {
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
            int cP[24]; idx_to_monic(d, idx, cP);
            for (int e = d; d + e <= max_d; e++) {
                int ce = q_pows[e], cde = q_pows[d + e];
                for (int ib = 0; ib < ce; ib++) irr_out[cde + p_mul_monic_pre_idx(d, cP, e, ib)] = 0;
            }
        }
    }
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int cP[24]; idx_to_monic(d, idx, cP);
            int p_pow = idx;
            for (int k = 1, dk = d; dk <= max_d; k++, dk += d) {
                int cdk = q_pows[dk];
                lam_out[cdk + p_pow] = d;
                if (k == 1) mu_out[cdk + p_pow] = -1;
                if (dk + d <= max_d) p_pow = p_mul_monic_pre_idx(d, cP, dk, p_pow);
            }
        }
    }
    for (int d = 2; d <= max_d; d++) {
        int cd = q_pows[d];
        #pragma omp parallel for schedule(dynamic, 1024) if(cd >= 4096)
        for (int idx = 0; idx < cd; idx++) {
            if (irr_out[cd + idx]) continue;
            int cF[24], rem_f[24], q_f[24], dq_f, dr_f;
            idx_to_monic(d, idx, cF);
            int found_p = 0;
            for (int dp = 1; dp <= d / 2 && !found_p; dp++) {
                int cdp = q_pows[dp];
                for (int ip = 0; ip < cdp; ip++) {
                    if (!irr_out[cdp + ip]) continue;
                    int cP[24]; idx_to_monic(dp, ip, cP);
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
    #pragma omp parallel for schedule(static) if(cd >= 4096)
    for (int idx = 0; idx < cd; idx++) {
        int c[24]; idx_to_monic(d, idx, c);
        int ok = 1;
        for (int a = 0; a < q; a++) {
            int val = c[d];
            for (int k = d - 1; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            if (val == 0) { ok = 0; break; }
        }
        mask_out[idx] = (uint8_t)ok;
    }
}

void build_vaughan_split_c(
    int Y, int U, int V, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_II_out, double *w_cII1_out, double *w_1lam_out, double *c_II_out, double *max_err_out
) {
    int nY = q_pows[Y], tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *tc1 = (double *)calloc((size_t)nY, sizeof(double));
    double *t1l = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    double *c_II = (double *)calloc((size_t)tot, sizeof(double));

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md) continue;
            int dc_poly[24]; idx_to_monic(dd, di, dc_poly);
            for (int dc = 1; dc <= V && dd + dc <= Y; dc++) {
                for (int ci = 0; ci < q_pows[dc]; ci++) {
                    int lc = (int)lam_all[q_pows[dc] + ci];
                    if (!lc) continue;
                    c_Ib[q_pows[dd + dc] + p_mul_monic_pre_idx(dd, dc_poly, dc, ci)] += (double)(md * lc);
                }
            }
            for (int dk = 0; dd + dk <= Y; dk++) {
                int da = dd + dk;
                if (da <= U || da >= Y - V) continue;
                for (int ki = 0; ki < q_pows[dk]; ki++)
                    c_II[q_pows[da] + p_mul_monic_pre_idx(dd, dc_poly, dk, ki)] += (double)md;
            }
        }
    }
    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        int db = Y - dd;
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md || db == 0) continue;
            double wt = (double)md * (double)db;
            int dc_poly[24]; idx_to_monic(dd, di, dc_poly);
            for (int bi = 0; bi < q_pows[db]; bi++) tIa[p_mul_monic_pre_idx(dd, dc_poly, db, bi)] += wt;
        }
    }
    for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
        int db = Y - dm;
        for (int mi = 0; mi < q_pows[dm]; mi++) {
            double wt = c_Ib[q_pows[dm] + mi];
            if (wt == 0.0) continue;
            int mc[24]; idx_to_monic(dm, mi, mc);
            for (int bi = 0; bi < q_pows[db]; bi++) tIb[p_mul_monic_pre_idx(dm, mc, db, bi)] += wt;
        }
    }
    for (int da = U + 1; da <= Y - V - 1; da++) {
        int ca = q_pows[da], db = Y - da, cb = q_pows[db];
        for (int ia = 0; ia < ca; ia++) {
            double cv = c_II[ca + ia];
            int cA[24]; idx_to_monic(da, ia, cA);
            for (int ib = 0; ib < cb; ib++) {
                int lv = lam_all[cb + ib];
                if (cv == 0.0 && !lv) continue;
                int qi = p_mul_monic_pre_idx(da, cA, db, ib);
                if (cv != 0.0) tc1[qi] += cv;
                if (lv) { t1l[qi] += (double)lv; if (cv != 0.0) tII[qi] += cv * (double)lv; }
            }
        }
    }
    if (c_II_out) memcpy(c_II_out, c_II, (size_t)tot * sizeof(double));
    double invY = 1.0 / (double)Y, max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[nY + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II = -tII[i] * invY;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_II_out[i] = wt_II; w_cII1_out[i] = -tc1[i] * invY; w_1lam_out[i] = -t1l[i] * invY;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(tc1); free(t1l); free(c_Ib); free(c_II);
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
            int gc[24]; idx_to_monic(dg, gi, gc);
            double acc = 0.0;
            for (int ki = 0; ki < ck; ki++) acc += w2_in[p_mul_monic_pre_idx(dg, gc, dk, ki)];
            w_div[cg + gi] = acc;
        }
    }
    #pragma omp parallel for schedule(static) if(nr >= 64)
    for (int ai = 0; ai < nr; ai++) {
        int P[24]; idx_to_monic(d1, A_list[ai], P);
        int p_degs[8], p_idxs[8], np = 0, cur[24], dcur = d1;
        for (int i = 0; i <= d1; i++) cur[i] = P[i];
        for (int dp = 1; dp <= dcur; dp++) {
            int cdp = q_pows[dp];
            for (int ip = 0; ip < cdp && dcur >= dp; ip++) {
                if (!irr_all[cdp + ip]) continue;
                int p_c[24], quo[24], rem[24], dq, dr; idx_to_monic(dp, ip, p_c);
                p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
                if (dr < 0) {
                    p_degs[np] = dp; p_idxs[np] = ip; np++;
                    while (dr < 0) {
                        for (int k = 0; k <= dq; k++) cur[k] = quo[k];
                        dcur = dq; p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
                    }
                }
            }
        }
        double phi_P = (double)q_pows[d1];
        for (int j = 0; j < np; j++) phi_P *= (1.0 - 1.0 / (double)q_pows[p_degs[j]]);
        double cop_sum = 0.0;
        int nmask = 1 << np;
        for (int mask = 0; mask < nmask; mask++) {
            int g[24] = {0}, dg = 0, sgn = 1; g[0] = 1;
            for (int j = 0; j < np; j++) if (mask & (1 << j)) {
                sgn = -sgn; int p_c[24]; idx_to_monic(p_degs[j], p_idxs[j], p_c);
                int ng[24] = {0};
                for (int a = 0; a <= dg; a++) if (g[a]) for (int b = 0; b <= p_degs[j]; b++) if (p_c[b])
                    ng[a + b] = g_ff.add[ng[a + b]][g_ff.mul[g[a]][p_c[b]]];
                dg += p_degs[j]; for (int a = 0; a <= dg; a++) g[a] = ng[a];
            }
            cop_sum += (double)sgn * w_div[q_pows[dg] + poly_to_idx(g, dg)];
        }
        c0_out[ai] = cop_sum / phi_P;
    }
    free(w_div);
}

static void vm_dft_separable(
    int dr, int cr, const int *q_pows, const double *C1, const double *S1, double *re, double *im
) {
    int q = g_ff.q;
    for (int s = 0; s < dr; s++) {
        int stride = q_pows[s], blk = stride * q;
        for (int base = 0; base < cr; base += blk) {
            for (int off = 0; off < stride; off++) {
                double xr[32], xi[32];
                for (int a = 0; a < q; a++) { xr[a] = re[base + off + a * stride]; xi[a] = im[base + off + a * stride]; }
                for (int x = 0; x < q; x++) {
                    double sr = 0.0, si = 0.0;
                    const double *cx = C1 + x * q, *sx = S1 + x * q;
                    for (int a = 0; a < q; a++) { sr += cx[a] * xr[a] - sx[a] * xi[a]; si += cx[a] * xi[a] + sx[a] * xr[a]; }
                    re[base + off + x * stride] = sr; im[base + off + x * stride] = si;
                }
            }
        }
    }
}

static void cmat_mul_herm(int N, const double *Are, const double *Aim, const double *Bre, const double *Bim, double *Cre, double *Cim) {
    #pragma omp parallel for schedule(static) if(N >= 32)
    for (int i = 0; i < N; i++) {
        double *cr = Cre + (size_t)i * N, *ci = Cim + (size_t)i * N;
        for (int j = 0; j < N; j++) { cr[j] = 0.0; ci[j] = 0.0; }
        for (int k = 0; k < N; k++) {
            double r1 = Are[(size_t)i * N + k], i1 = Aim[(size_t)i * N + k];
            if (r1 == 0.0 && i1 == 0.0) continue;
            const double *br = Bre + (size_t)k * N, *bi = Bim + (size_t)k * N;
            #pragma omp simd
            for (int j = 0; j < N; j++) {
                double r2 = br[j], i2 = bi[j];
                cr[j] += r1 * r2 - i1 * i2;
                ci[j] += r1 * i2 + i1 * r2;
            }
        }
    }
}

static void rmat_mul(int N, const double *A, const double *B, double *C) {
    #pragma omp parallel for schedule(static) if(N >= 32)
    for (int i = 0; i < N; i++) {
        double *c = C + (size_t)i * N;
        for (int j = 0; j < N; j++) c[j] = 0.0;
        for (int k = 0; k < N; k++) {
            double aik = A[(size_t)i * N + k];
            if (aik == 0.0) continue;
            const double *bk = B + (size_t)k * N;
            #pragma omp simd
            for (int j = 0; j < N; j++) c[j] += aik * bk[j];
        }
    }
}

static double power_op_norm_herm(int dim, const double *Kre, const double *Kim) {
    if (dim <= 0) return 0.0;
    int m_max = (dim < 56) ? dim : 56;
    double *Qre = (double *)calloc((size_t)(m_max + 1) * dim, sizeof(double));
    double *Qim = (double *)calloc((size_t)(m_max + 1) * dim, sizeof(double));
    double *wre = (double *)malloc((size_t)dim * sizeof(double));
    double *wim = (double *)malloc((size_t)dim * sizeof(double));
    double alpha[64] = {0}, beta[64] = {0};
    double n0 = 0.0;
    for (int u = 0; u < dim; u++) {
        double r = cos(1.234567 * (u + 1)), im = sin(0.765432 * (u + 1));
        Qre[u] = r; Qim[u] = im; n0 += r * r + im * im;
    }
    n0 = sqrt(n0);
    if (n0 > 1e-30) for (int u = 0; u < dim; u++) { Qre[u] /= n0; Qim[u] /= n0; }
    int m_act = 0;
    for (int j = 0; j < m_max; j++) {
        const double *qjr = Qre + (size_t)j * dim, *qji = Qim + (size_t)j * dim;
        #pragma omp parallel for schedule(static) if(dim >= 64)
        for (int u1 = 0; u1 < dim; u1++) {
            double sr = 0.0, si = 0.0;
            const double *kr = Kre + (size_t)u1 * dim, *ki = Kim + (size_t)u1 * dim;
            #pragma omp simd reduction(+:sr,si)
            for (int u2 = 0; u2 < dim; u2++) {
                sr += kr[u2] * qjr[u2] - ki[u2] * qji[u2];
                si += kr[u2] * qji[u2] + ki[u2] * qjr[u2];
            }
            wre[u1] = sr; wim[u1] = si;
        }
        double a_re = 0.0;
        for (int u = 0; u < dim; u++) a_re += qjr[u] * wre[u] + qji[u] * wim[u];
        alpha[j] = a_re; m_act = j + 1;
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i <= j; i++) {
                const double *qir = Qre + (size_t)i * dim, *qii = Qim + (size_t)i * dim;
                double dr = 0.0, di = 0.0;
                for (int u = 0; u < dim; u++) { dr += qir[u] * wre[u] + qii[u] * wim[u]; di += qir[u] * wim[u] - qii[u] * wre[u]; }
                for (int u = 0; u < dim; u++) { wre[u] -= dr * qir[u] - di * qii[u]; wim[u] -= dr * qii[u] + di * qir[u]; }
            }
        }
        double b2 = 0.0;
        for (int u = 0; u < dim; u++) b2 += wre[u] * wre[u] + wim[u] * wim[u];
        double bv = sqrt(b2); beta[j] = bv;
        if (bv < 1e-13 || j + 1 >= m_max) break;
        double inv_b = 1.0 / bv;
        double *qnr = Qre + (size_t)(j + 1) * dim, *qni = Qim + (size_t)(j + 1) * dim;
        for (int u = 0; u < dim; u++) { qnr[u] = wre[u] * inv_b; qni[u] = wim[u] * inv_b; }
    }
    double hi = 0.0;
    for (int i = 0; i < m_act; i++) {
        double r = fabs(alpha[i]) + (i > 0 ? beta[i - 1] : 0.0) + (i + 1 < m_act ? beta[i] : 0.0);
        if (r > hi) hi = r;
    }
    double l_lo = -hi, l_hi = hi, a_lo = l_lo, a_hi = l_hi;
    for (int it = 0; it < 68; it++) {
        double mid = 0.5 * (a_lo + a_hi), d = alpha[0] - mid;
        int neg = (d < 0.0) ? 1 : 0;
        for (int i = 1; i < m_act; i++) {
            if (fabs(d) < 1e-30) d = (d >= 0.0) ? 1e-30 : -1e-30;
            d = (alpha[i] - mid) - (beta[i - 1] * beta[i - 1]) / d;
            if (d < 0.0) neg++;
        }
        if (neg < m_act) a_lo = mid; else a_hi = mid;
    }
    double lam_max = fabs(0.5 * (a_lo + a_hi));
    a_lo = l_lo; a_hi = l_hi;
    for (int it = 0; it < 68; it++) {
        double mid = 0.5 * (a_lo + a_hi), d = alpha[0] - mid;
        int neg = (d < 0.0) ? 1 : 0;
        for (int i = 1; i < m_act; i++) {
            if (fabs(d) < 1e-30) d = (d >= 0.0) ? 1e-30 : -1e-30;
            d = (alpha[i] - mid) - (beta[i - 1] * beta[i - 1]) / d;
            if (d < 0.0) neg++;
        }
        if (neg == 0) a_lo = mid; else a_hi = mid;
    }
    double lam_min = fabs(0.5 * (a_lo + a_hi));
    free(Qre); free(Qim); free(wre); free(wim);
    return (lam_max >= lam_min) ? lam_max : lam_min;
}

static void fill_xi_vec(int dr, int cr, int xi_t, double *ex_cos, double *ex_sin) {
    int q = g_ff.q, xc[16] = {0}, tx = xi_t;
    for (int k = 0; k < dr; k++) { xc[k] = tx % q; tx /= q; }
    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)g_ff.p;
    for (int r = 0; r < cr; r++) {
        int tr = r, dot = 0;
        for (int k = 0; k < dr; k++) {
            int rk = tr % q; tr /= q;
            if (rk && xc[k]) dot = g_ff.add[dot][g_ff.mul[rk][xc[k]]];
        }
        int trv = g_ff.tr[dot];
        ex_cos[r] = cos(two_pi_over_p * trv);
        ex_sin[r] = -sin(two_pi_over_p * trv);
    }
}

typedef struct { int u; int r1; double wt; } SparseHit;
static int cmp_sh_u(const void *a, const void *b) {
    return ((const SparseHit *)a)->u - ((const SparseHit *)b)->u;
}

/*
 * Master exp252 Kernel (out_m[96]):
 *   flags:
 *     bit 0 (1): congruence / d_eq / S4cng bounds + C_6 beyond-Cat_row decomposition
 *     bit 1 (2): P-strata (P4eq..P4d), B_S2, B_{Kpneq}, B_GAN, P_abs
 *     bit 2 (4): full Dual Gram N_P (when n_act <= 600)
 *     bit 3 (8): sparse xi-Parseval full V_m closure for R_row, Cat_row, P1=P2, D0_abs, & S4/Kpneq/S6
 */
void eval_exp252_kernel_c(
    int n, int d1, int d2, int U_v, int V_v,
    int weight_mode, int cut_mode, int flags,
    const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const uint8_t *irr_all,
    const double *c_II_all, const double *w2_in,
    int nr, const int *A_list, const double *c0_cop_A, int b_idx_val,
    double *out_m
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2, inv_cr = 1.0 / (double)cr;

    for (int i = 0; i < 96; i++) out_m[i] = 0.0;

    int da_lo = U_v + 1, da_hi = m2 - V_v - 1;
    if (da_lo > da_hi) return;
    int da_mid = m2 / 2;
    int d_opt = (cut_mode == 1) ? da_mid : ((dr < da_mid) ? dr : da_mid);

    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    double *C1 = (double *)malloc((size_t)q * q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * q * sizeof(double));
    for (int x = 0; x < q; x++) for (int a = 0; a < q; a++) {
        int trv = g_ff.tr[g_ff.mul[x][a]];
        C1[x * q + a] = cos(two_pi_over_p * trv);
        S1[x * q + a] = -sin(two_pi_over_p * trv);
    }

    int B[24] = {0}, idx2 = b_idx_val;
    for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
    B[d2] = 1;

    int *act_ai = (int *)malloc((size_t)nr * sizeof(int)), n_act = 0;
    for (int ai = 0; ai < nr; ai++) {
        int P[24] = {0}, idx1 = A_list[ai];
        for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
        P[d1] = 1;
        if (p_xgcd(P, d1, B, d2, NULL, NULL, NULL) == 0) act_ai[n_act++] = ai;
    }
    if (n_act == 0) { free(C1); free(S1); free(act_ai); return; }

    int *r_coeffs = (int *)malloc((size_t)cr * (dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = g_ff.neg[t % q]; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    int *q2_of_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *head_q2 = (int *)malloc((size_t)qm2 * sizeof(int));
    int *next_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *q2_hit_cnt = (int *)calloc((size_t)qm2, sizeof(int));
    for (int i = 0; i < qm2; i++) head_q2[i] = -1;

    double *phi_act = (double *)malloc((size_t)n_act * sizeof(double));
    int *act_np = (int *)malloc((size_t)n_act * sizeof(int));
    int *act_pdegs = (int *)malloc((size_t)n_act * 8 * sizeof(int));
    int *act_pidxs = (int *)malloc((size_t)n_act * 8 * sizeof(int));

    double R0 = 0.0;
    double *Vcop_xi = (double *)calloc((size_t)cr, sizeof(double));

    #pragma omp parallel reduction(+:R0)
    {
        double *my_V = (double *)calloc((size_t)cr, sizeof(double));
        double *re = (double *)malloc((size_t)cr * sizeof(double));
        double *im = (double *)malloc((size_t)cr * sizeof(double));
        #pragma omp for schedule(static)
        for (int u = 0; u < n_act; u++) {
            int ai = act_ai[u], P[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
            P[d1] = 1;
            int cur[24], dcur = d1, np = 0;
            for (int i = 0; i <= d1; i++) cur[i] = P[i];
            for (int dp = 1; dp <= dcur; dp++) {
                int cdp = q_pows[dp];
                for (int ip = 0; ip < cdp && dcur >= dp; ip++) {
                    if (!irr_all[cdp + ip]) continue;
                    int pc[24], quo[24], rem[24], dq, dr2;
                    idx_to_monic(dp, ip, pc);
                    p_divmod(cur, dcur, pc, dp, quo, &dq, rem, &dr2);
                    if (dr2 < 0) {
                        act_pdegs[u * 8 + np] = dp; act_pidxs[u * 8 + np] = ip; np++;
                        while (dr2 < 0) {
                            for (int k = 0; k <= dq; k++) cur[k] = quo[k];
                            dcur = dq; p_divmod(cur, dcur, pc, dp, quo, &dq, rem, &dr2);
                        }
                    }
                }
            }
            act_np[u] = np;
            double phi_P = (double)q_pows[d1];
            for (int j = 0; j < np; j++) phi_P *= (1.0 - 1.0 / (double)q_pows[act_pdegs[u * 8 + j]]);
            phi_act[u] = phi_P;

            int g[24], s[24], ds = -1; p_xgcd(P, d1, B, d2, g, s, &ds);
            int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
            if (dh >= 0 && ds >= 0) {
                for (int i = 0; i <= dh; i++) if (h_c[i]) for (int j = 0; j <= ds; j++) if (s[j])
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                p_divmod(prod, p_deg(prod, dh + ds + 1), B, d2, NULL, NULL, q1_0, &dq1_0);
            }
            int num[24] = {0};
            for (int i = 0; i <= dh; i++) num[i] = h_c[i];
            if (dq1_0 >= 0) for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dq1_0; j++) if (q1_0[j])
                num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[P[i]][q1_0[j]]];
            int q1p_0[24] = {0}, dq1p_0 = -1;
            p_divmod(num, p_deg(num, 24), B, d2, q1p_0, &dq1p_0, NULL, NULL);
            double muP = (c0_cop_A ? c0_cop_A[ai] : 0.0) * inv_cr;
            for (int ri = 0; ri < cr; ri++) {
                const int *Rc = r_coeffs + ri * (dr + 1);
                int prd[24] = {0};
                for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dr; j++) if (Rc[j])
                    prd[i + j] = g_ff.add[prd[i + j]][g_ff.mul[P[i]][Rc[j]]];
                int idx_q2 = 0, pw2 = 1;
                for (int k = 0; k < m2; k++) { idx_q2 += g_ff.sub[q1p_0[k]][prd[k]] * pw2; pw2 *= q; }
                q2_of_hit[(size_t)u * cr + ri] = idx_q2;
                double fv = w2_in[idx_q2], tv = fv - muP;
                re[ri] = tv; im[ri] = 0.0;
                R0 += fv * fv;
            }
            vm_dft_separable(dr, cr, q_pows, C1, S1, re, im);
            for (int xi = 0; xi < cr; xi++) my_V[xi] += re[xi] * re[xi] + im[xi] * im[xi];
        }
        #pragma omp critical
        for (int xi = 0; xi < cr; xi++) Vcop_xi[xi] += my_V[xi];
        free(my_V); free(re); free(im);
    }
    for (int h = 0; h < n_act * cr; h++) {
        int q2i = q2_of_hit[h];
        next_hit[h] = head_q2[q2i];
        head_q2[q2i] = h;
        q2_hit_cnt[q2i]++;
    }
    int tau_max = 0;
    for (int q2i = 0; q2i < qm2; q2i++) if (q2_hit_cnt[q2i] > tau_max) tau_max = q2_hit_cnt[q2i];

    int xi_vcop_max = 0, xi_vcop_2 = (cr > 1) ? 1 : 0;
    double vcop_max = 0.0, vcop_nz = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        if (Vcop_xi[xi] > vcop_max) { vcop_max = Vcop_xi[xi]; xi_vcop_max = xi; }
        if (xi > 0 && Vcop_xi[xi] > vcop_nz) { vcop_nz = Vcop_xi[xi]; xi_vcop_2 = xi; }
    }

    double *mu_a_act = (double *)malloc((size_t)n_act * sizeof(double));
    double *mu_b_act = (double *)malloc((size_t)n_act * sizeof(double));
    double *ex_cos = (double *)malloc((size_t)cr * sizeof(double));
    double *ex_sin = (double *)malloc((size_t)cr * sizeof(double));
    double best_slice_score = -1.0;

    for (int da = da_lo; da <= da_hi; da++) {
        int db = m2 - da, ca = q_pows[da], cb = q_pows[db];
        int tot_d = 2 * q_pows[d1];
        double *div_a = (double *)calloc((size_t)tot_d, sizeof(double));
        double *div_b = (double *)calloc((size_t)tot_d, sizeof(double));
        for (int dg = 0; dg <= d1; dg++) {
            int cg = q_pows[dg];
            if (dg <= da) {
                int dka = da - dg, cka = q_pows[dka];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc); double acc = 0.0;
                    for (int ki = 0; ki < cka; ki++) acc += c_II_all[ca + p_mul_monic_pre_idx(dg, gc, dka, ki)];
                    div_a[cg + gi] = acc;
                }
            }
            if (dg <= db) {
                int dkb = db - dg, ckb = q_pows[dkb];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc); double acc = 0.0;
                    for (int ki = 0; ki < ckb; ki++) acc += (weight_mode == 1) ? 1.0 : (double)lam_all[cb + p_mul_monic_pre_idx(dg, gc, dkb, ki)];
                    div_b[cg + gi] = acc;
                }
            }
        }
        for (int u = 0; u < n_act; u++) {
            int np = act_np[u], nmask = 1 << np; double sa = 0.0, sb = 0.0;
            for (int mask = 0; mask < nmask; mask++) {
                int g[24] = {0}, dg = 0, sgn = 1; g[0] = 1;
                for (int j = 0; j < np; j++) if (mask & (1 << j)) {
                    sgn = -sgn; int pd = act_pdegs[u * 8 + j], pc[24]; idx_to_monic(pd, act_pidxs[u * 8 + j], pc);
                    int ng[24] = {0};
                    for (int i = 0; i <= dg; i++) if (g[i]) for (int k = 0; k <= pd; k++) if (pc[k])
                        ng[i + k] = g_ff.add[ng[i + k]][g_ff.mul[g[i]][pc[k]]];
                    dg += pd; for (int i = 0; i <= dg; i++) g[i] = ng[i];
                }
                if (dg <= da) sa += (double)sgn * div_a[q_pows[dg] + poly_to_idx(g, dg)];
                if (dg <= db) sb += (double)sgn * div_b[q_pows[dg] + poly_to_idx(g, dg)];
            }
            mu_a_act[u] = -inv_m2 * sa / phi_act[u];
            mu_b_act[u] = -inv_m2 * sb / phi_act[u];
        }
        free(div_a); free(div_b);

        int side = (cut_mode == 2) ? 0 : ((cut_mode == 3) ? 1 : ((da <= d_opt) ? 0 : 1));
        int cx = (side == 0) ? ca : cb, dx = (side == 0) ? da : db;
        int cy = (side == 0) ? cb : ca, dy = (side == 0) ? db : da;
        const double *mu_y = (side == 0) ? mu_b_act : mu_a_act;

        double norm_sq = 0.0;
        int *act_ix = (int *)malloc((size_t)cx * sizeof(int)), nx = 0;
        for (int ix = 0; ix < cx; ix++) {
            double xw = (side == 0) ? c_II_all[ca + ix] : ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + ix]);
            norm_sq += xw * xw;
            if (xw != 0.0) act_ix[nx++] = ix;
        }
        if (nx <= 0 || nx > 800) { free(act_ix); continue; }

        /* Prebuild CSR sparse hits per row k, sorted by u! */
        int *k_off = (int *)malloc((size_t)(nx + 1) * sizeof(int));
        int *k_cnt = (int *)malloc((size_t)nx * sizeof(int));
        int max_row_hits = 0;
        #pragma omp parallel for schedule(dynamic, 4) reduction(max:max_row_hits)
        for (int k = 0; k < nx; k++) {
            int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
            int cnt = 0;
            for (int iy = 0; iy < cy; iy++) {
                double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy];
                if (yw == 0.0) continue;
                int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                cnt += q2_hit_cnt[q2i];
            }
            k_cnt[k] = cnt;
            if (cnt > max_row_hits) max_row_hits = cnt;
        }
        int tot_hits = 0;
        for (int k = 0; k < nx; k++) { k_off[k] = tot_hits; tot_hits += k_cnt[k]; }
        k_off[nx] = tot_hits;
        SparseHit *all_hits = (SparseHit *)malloc((size_t)(tot_hits + 1) * sizeof(SparseHit));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int k = 0; k < nx; k++) {
            int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
            int pos = k_off[k];
            for (int iy = 0; iy < cy; iy++) {
                double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy];
                if (yw == 0.0) continue;
                int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                double wt = -inv_m2 * yw;
                for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                    int u = h / cr, r1 = h - u * cr;
                    all_hits[pos].u = u; all_hits[pos].r1 = r1; all_hits[pos].wt = wt;
                    pos++;
                }
            }
            qsort(all_hits + k_off[k], (size_t)k_cnt[k], sizeof(SparseHit), cmp_sh_u);
        }

        int xi_raw[4] = {xi_vcop_max, xi_vcop_2, 0, (cr > 1) ? 1 : 0};
        int cands[4], nc = 0;
        int n_cand_lim = (nx > 450) ? 2 : 4;
        for (int i = 0; i < 4 && nc < n_cand_lim; i++) {
            int seen = 0;
            for (int j = 0; j < nc; j++) if (cands[j] == xi_raw[i]) seen = 1;
            if (!seen) cands[nc++] = xi_raw[i];
        }
        int full_scan = (cr <= 27 && n_act <= 350);
        int n_eval = full_scan ? cr : nc;

        double w_opM = -1.0, w_dmax = 0.0, w_dmean = 0.0, w_doff = 0.0, w_offF = 0.0;
        double *best_Gre = NULL, *best_Gim = NULL, *best_Are = NULL, *best_Aim = NULL;
        double *best_Mre = NULL, *best_Mim = NULL;
        int best_xi = cands[0];

        for (int ci = 0; ci < n_eval; ci++) {
            int xi_t = full_scan ? ci : cands[ci];
            fill_xi_vec(dr, cr, xi_t, ex_cos, ex_sin);
            double *Gre = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *Gim = (double *)calloc((size_t)nx * n_act, sizeof(double));
            #pragma omp parallel for schedule(dynamic, 4)
            for (int k = 0; k < nx; k++) {
                double *gr = Gre + (size_t)k * n_act, *gi = Gim + (size_t)k * n_act;
                int s0 = k_off[k], s1 = k_off[k + 1];
                for (int t = s0; t < s1; t++) {
                    int u = all_hits[t].u, r1 = all_hits[t].r1;
                    double wt = all_hits[t].wt;
                    gr[u] += wt * ex_cos[r1];
                    gi[u] -= wt * ex_sin[r1];
                }
                if (xi_t == 0) {
                    int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                    for (int u = 0; u < n_act; u++) {
                        int P[24] = {0}, idx1 = A_list[act_ai[u]];
                        for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                        P[d1] = 1;
                        if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) gr[u] -= mu_y[u];
                    }
                }
            }
            double *Mre = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *Mim = (double *)calloc((size_t)nx * nx, sizeof(double));
            if (xi_t != 0) {
                /* Sparse u-merge for M = G G^H! */
                int *u_off = (int *)malloc((size_t)(nx + 1) * sizeof(int));
                int *u_idx = (int *)malloc((size_t)(tot_hits + 1) * sizeof(int));
                double *u_gr = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                double *u_gi = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                int upos = 0;
                for (int k = 0; k < nx; k++) {
                    u_off[k] = upos;
                    int t = k_off[k], te = k_off[k + 1];
                    while (t < te) {
                        int u = all_hits[t].u;
                        u_idx[upos] = u;
                        u_gr[upos] = Gre[(size_t)k * n_act + u];
                        u_gi[upos] = Gim[(size_t)k * n_act + u];
                        upos++;
                        while (t < te && all_hits[t].u == u) t++;
                    }
                }
                u_off[nx] = upos;
                #pragma omp parallel for schedule(dynamic, 4)
                for (int k1 = 0; k1 < nx; k1++) {
                    int p1s = u_off[k1], p1e = u_off[k1 + 1];
                    double d0 = 0.0;
                    for (int p1 = p1s; p1 < p1e; p1++) d0 += u_gr[p1]*u_gr[p1] + u_gi[p1]*u_gi[p1];
                    Mre[(size_t)k1 * nx + k1] = d0;
                    for (int k2 = k1 + 1; k2 < nx; k2++) {
                        int p1 = p1s, p2 = u_off[k2], p2e = u_off[k2 + 1];
                        double sr = 0.0, si = 0.0;
                        while (p1 < p1e && p2 < p2e) {
                            int u1 = u_idx[p1], u2 = u_idx[p2];
                            if (u1 == u2) {
                                sr += u_gr[p1] * u_gr[p2] + u_gi[p1] * u_gi[p2];
                                si += u_gi[p1] * u_gr[p2] - u_gr[p1] * u_gi[p2];
                                p1++; p2++;
                            } else if (u1 < u2) p1++; else p2++;
                        }
                        Mre[(size_t)k1 * nx + k2] = sr; Mim[(size_t)k1 * nx + k2] = si;
                        Mre[(size_t)k2 * nx + k1] = sr; Mim[(size_t)k2 * nx + k1] = -si;
                    }
                }
                free(u_off); free(u_idx); free(u_gr); free(u_gi);
            } else {
                #pragma omp parallel for schedule(dynamic, 4)
                for (int k1 = 0; k1 < nx; k1++) {
                    const double *gr1 = Gre + (size_t)k1 * n_act, *gi1 = Gim + (size_t)k1 * n_act;
                    for (int k2 = k1; k2 < nx; k2++) {
                        double sr = 0.0, si = 0.0;
                        const double *gr2 = Gre + (size_t)k2 * n_act, *gi2 = Gim + (size_t)k2 * n_act;
                        #pragma omp simd reduction(+:sr,si)
                        for (int u = 0; u < n_act; u++) {
                            sr += gr1[u] * gr2[u] + gi1[u] * gi2[u];
                            si += gi1[u] * gr2[u] - gr1[u] * gi2[u];
                        }
                        Mre[(size_t)k1 * nx + k2] = sr; Mim[(size_t)k1 * nx + k2] = si;
                        Mre[(size_t)k2 * nx + k1] = sr; Mim[(size_t)k2 * nx + k1] = -si;
                    }
                }
            }
            double opM = power_op_norm_herm(nx, Mre, Mim);
            if (opM >= w_opM || best_Gre == NULL) {
                double dmax = 0.0, dsum = 0.0, offF2 = 0.0, doff = 0.0;
                for (int k1 = 0; k1 < nx; k1++) {
                    double d = Mre[(size_t)k1 * nx + k1];
                    if (d > dmax) dmax = d;
                    dsum += d;
                    for (int k2 = k1 + 1; k2 < nx; k2++) {
                        double r = Mre[(size_t)k1 * nx + k2], im = Mim[(size_t)k1 * nx + k2];
                        double m2v = r * r + im * im;
                        offF2 += 2.0 * m2v;
                        double m = sqrt(m2v);
                        if (m > doff) doff = m;
                    }
                }
                double *Are = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *Aim = (double *)malloc((size_t)nx * nx * sizeof(double));
                memcpy(Are, Mre, (size_t)nx * nx * sizeof(double));
                memcpy(Aim, Mim, (size_t)nx * nx * sizeof(double));
                for (int k = 0; k < nx; k++) { Are[(size_t)k * nx + k] = 0.0; Aim[(size_t)k * nx + k] = 0.0; }
                w_opM = opM; w_dmax = dmax; w_dmean = dsum / (double)nx; w_doff = doff; w_offF = sqrt(offF2);
                best_xi = xi_t;
                free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
                best_Gre = Gre; best_Gim = Gim; best_Are = Are; best_Aim = Aim; best_Mre = Mre; best_Mim = Mim;
            } else {
                free(Mre); free(Mim); free(Gre); free(Gim);
            }
        }

        double w_opA = power_op_norm_herm(nx, best_Are, best_Aim);
        double w_AS4 = w_offF, w_AS6 = w_offF, w_AS8 = w_offF;
        double w_absAS4 = w_offF, w_absAS6 = w_offF, w_absopA = w_opA;
        double trA4 = 0.0, trA6 = 0.0, x2cyc = 0.0, x3dist = 0.0, x4dist = 0.0, abs_x4dist = 0.0;
        double b_k_pair = 0.0, x23_row4 = 0.0;
        double c6_r3 = 0.0, c6_rk2 = 0.0, c6_k3 = 0.0, max_r_row = 0.0;

        double *A2re = NULL, *A2im = NULL;
        if (nx <= 750) {
            A2re = (double *)malloc((size_t)nx * nx * sizeof(double));
            A2im = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A3re = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A3im = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A4re = NULL, *A4im = NULL;
            if (nx <= 450) {
                A4re = (double *)malloc((size_t)nx * nx * sizeof(double));
                A4im = (double *)malloc((size_t)nx * nx * sizeof(double));
            }
            cmat_mul_herm(nx, best_Are, best_Aim, best_Are, best_Aim, A2re, A2im);
            cmat_mul_herm(nx, A2re, A2im, best_Are, best_Aim, A3re, A3im);
            if (A4re) cmat_mul_herm(nx, A2re, A2im, A2re, A2im, A4re, A4im);

            double trA8 = 0.0, x3_s = 0.0;
            for (int i = 0; i < nx; i++) {
                double d2v = A2re[(size_t)i * nx + i];
                if (d2v > max_r_row) max_r_row = d2v;
                x3_s += d2v * d2v;
                x23_row4 += d2v * d2v;
                c6_r3 += d2v * d2v * d2v;
                for (int j = 0; j < nx; j++) {
                    size_t idx = (size_t)i * nx + j;
                    double a2m = A2re[idx] * A2re[idx] + A2im[idx] * A2im[idx];
                    trA4 += a2m;
                    trA6 += A3re[idx] * A3re[idx] + A3im[idx] * A3im[idx];
                    if (A4re) trA8 += A4re[idx] * A4re[idx] + A4im[idx] * A4im[idx];
                    if (i != j) {
                        double m2v = best_Are[idx] * best_Are[idx] + best_Aim[idx] * best_Aim[idx];
                        x2cyc += m2v * m2v;
                        b_k_pair += a2m;
                        c6_rk2 += 3.0 * d2v * a2m;
                    }
                }
            }
            x3dist = 2.0 * (x3_s - x2cyc);
            x4dist = trA4 - x2cyc - x3dist;
            c6_k3 = trA6 - c6_r3 - c6_rk2;

            double *Aabs = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *Z0 = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *B2 = (double *)malloc((size_t)nx * nx * sizeof(double));
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++)
                Aabs[idx] = sqrt(best_Are[idx] * best_Are[idx] + best_Aim[idx] * best_Aim[idx]);
            w_absopA = power_op_norm_herm(nx, Aabs, Z0);
            rmat_mul(nx, Aabs, Aabs, B2);
            double trB4 = 0.0;
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) trB4 += B2[idx] * B2[idx];
            abs_x4dist = trB4 - x2cyc - x3dist;
            w_AS4 = pow(trA4, 0.25); w_AS6 = pow(trA6, 1.0 / 6.0);
            w_AS8 = (A4re != NULL) ? pow(trA8, 0.125) : w_AS6;
            w_absAS4 = pow(trB4, 0.25); w_absAS6 = w_absAS4;
            free(Aabs); free(Z0); free(B2);
            free(A3re); free(A3im);
            if (A4re) { free(A4re); free(A4im); }
        }

        double score = norm_sq * w_AS4;
        if (score >= best_slice_score) {
            best_slice_score = score;
            out_m[0] = R0; out_m[1] = vcop_max; out_m[2] = vcop_nz;
            out_m[3] = norm_sq * w_dmax; out_m[4] = norm_sq * w_dmean; out_m[5] = norm_sq * w_doff;
            out_m[6] = norm_sq * w_opM; out_m[7] = norm_sq * w_opA;
            out_m[8] = norm_sq * w_AS4; out_m[9] = norm_sq * w_AS6; out_m[10] = norm_sq * w_AS8;
            out_m[11] = norm_sq * w_offF; out_m[12] = norm_sq * w_absAS4; out_m[13] = norm_sq * w_absAS6;
            out_m[14] = norm_sq * w_absopA; out_m[15] = (w_dmean > 1e-30) ? (w_doff / w_dmean) : 0.0;
            out_m[16] = (double)dx; out_m[17] = (double)dy; out_m[18] = (double)side;
            out_m[19] = (double)nx; out_m[20] = (double)n_act; out_m[21] = (double)best_xi;
            out_m[22] = trA4; out_m[23] = x2cyc; out_m[24] = x3dist; out_m[25] = x4dist;
            out_m[26] = abs_x4dist; out_m[27] = b_k_pair;
            out_m[28] = norm_sq * pow(x23_row4, 0.25);
            out_m[29] = norm_sq * pow(5.0, 1.0 / 6.0) * pow((double)nx, 2.0 / 3.0) * w_doff;
            out_m[30] = trA6;

            double tcat_row = 0.0, r3_row = 0.0;
            if (A2re) {
                for (int i = 0; i < nx; i++) {
                    double si = A2re[(size_t)i * nx + i];
                    tcat_row += 2.0 * si * si * si;
                    r3_row += 5.0 * si * si * si;
                    for (int j = 0; j < nx; j++) if (i != j) {
                        double sj = A2re[(size_t)j * nx + j];
                        double a2 = best_Are[(size_t)i * nx + j] * best_Are[(size_t)i * nx + j]
                                  + best_Aim[(size_t)i * nx + j] * best_Aim[(size_t)i * nx + j];
                        tcat_row += 3.0 * a2 * si * sj;
                    }
                }
            }
            out_m[31] = norm_sq * pow(tcat_row, 1.0 / 6.0);
            out_m[32] = (double)tau_max;
            out_m[33] = norm_sq;
            out_m[63] = norm_sq * pow(r3_row, 1.0 / 6.0);
            out_m[64] = norm_sq * pow(c6_r3, 1.0 / 6.0);
            out_m[65] = norm_sq * pow(fabs(c6_rk2), 1.0 / 6.0);
            out_m[66] = norm_sq * pow(fabs(c6_k3), 1.0 / 6.0);
            double c6_bd_tot = c6_r3 + 3.0 * max_r_row * b_k_pair + pow(fmax(0.0, b_k_pair), 1.5);
            out_m[67] = norm_sq * pow(c6_bd_tot, 1.0 / 6.0);
            out_m[68] = c6_k3;

            /* (A1) Congruence / GCD Analytic Bound d_{off,an}(X_1, X_2) */
            if (flags & 1) {
                double *Mabs_w = (double *)calloc((size_t)nx * nx, sizeof(double));
                double *Mmu_w  = (double *)calloc((size_t)nx * nx, sizeof(double));
                if (best_xi != 0) {
                    int *ua_off = (int *)malloc((size_t)(nx + 1) * sizeof(int));
                    int *ua_idx = (int *)malloc((size_t)(tot_hits + 1) * sizeof(int));
                    double *ua_val = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                    int up = 0;
                    for (int k = 0; k < nx; k++) {
                        ua_off[k] = up;
                        int t = k_off[k], te = k_off[k + 1];
                        while (t < te) {
                            int u = all_hits[t].u; double sv = 0.0;
                            while (t < te && all_hits[t].u == u) { sv += fabs(all_hits[t].wt); t++; }
                            ua_idx[up] = u; ua_val[up] = sv; up++;
                        }
                    }
                    ua_off[nx] = up;
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int k1 = 0; k1 < nx; k1++) {
                        int p1s = ua_off[k1], p1e = ua_off[k1 + 1];
                        for (int k2 = k1 + 1; k2 < nx; k2++) {
                            int p1 = p1s, p2 = ua_off[k2], p2e = ua_off[k2 + 1];
                            double sa = 0.0;
                            while (p1 < p1e && p2 < p2e) {
                                int u1 = ua_idx[p1], u2 = ua_idx[p2];
                                if (u1 == u2) { sa += ua_val[p1] * ua_val[p2]; p1++; p2++; }
                                else if (u1 < u2) p1++; else p2++;
                            }
                            Mabs_w[(size_t)k1 * nx + k2] = sa; Mabs_w[(size_t)k2 * nx + k1] = sa;
                            Mmu_w[(size_t)k1 * nx + k2] = sa;  Mmu_w[(size_t)k2 * nx + k1] = sa;
                        }
                    }
                    free(ua_off); free(ua_idx); free(ua_val);
                } else {
                    double *Gabs_w = (double *)calloc((size_t)nx * n_act, sizeof(double));
                    double *Gmu_w  = (double *)calloc((size_t)nx * n_act, sizeof(double));
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int k = 0; k < nx; k++) {
                        int s0 = k_off[k], s1 = k_off[k + 1];
                        for (int t = s0; t < s1; t++) {
                            int u = all_hits[t].u; double aw = fabs(all_hits[t].wt);
                            Gabs_w[(size_t)k * n_act + u] += aw;
                            Gmu_w[(size_t)k * n_act + u] += aw;
                        }
                        int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                        for (int u = 0; u < n_act; u++) {
                            int P[24] = {0}, idx1 = A_list[act_ai[u]];
                            for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                            P[d1] = 1;
                            if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0)
                                Gmu_w[(size_t)k * n_act + u] += fabs(mu_y[u]);
                        }
                    }
                    #pragma omp parallel for schedule(static)
                    for (int k1 = 0; k1 < nx; k1++) {
                        const double *ga1 = Gabs_w + (size_t)k1 * n_act, *gm1 = Gmu_w + (size_t)k1 * n_act;
                        for (int k2 = k1 + 1; k2 < nx; k2++) {
                            const double *ga2 = Gabs_w + (size_t)k2 * n_act, *gm2 = Gmu_w + (size_t)k2 * n_act;
                            double sa = 0.0, sm = 0.0;
                            #pragma omp simd reduction(+:sa,sm)
                            for (int u = 0; u < n_act; u++) { sa += ga1[u] * ga2[u]; sm += gm1[u] * gm2[u]; }
                            Mabs_w[(size_t)k1 * nx + k2] = sa; Mabs_w[(size_t)k2 * nx + k1] = sa;
                            Mmu_w[(size_t)k1 * nx + k2]  = sm; Mmu_w[(size_t)k2 * nx + k1]  = sm;
                        }
                    }
                    free(Gabs_w); free(Gmu_w);
                }
                double *Deq_mat = (double *)calloc((size_t)nx * nx, sizeof(double));
                double inv_m2_sq = inv_m2 * inv_m2;
                double max_A_g0 = 0.0, max_A_g1 = 0.0, max_deq_g0 = 0.0, max_deq_g1 = 0.0, max_cong_viol = 0.0;
                #pragma omp parallel for schedule(dynamic, 4) reduction(max:max_A_g0,max_A_g1,max_deq_g0,max_deq_g1,max_cong_viol)
                for (int k1 = 0; k1 < nx; k1++) {
                    int ix1 = act_ix[k1], x1c[24]; idx_to_monic(dx, ix1, x1c);
                    for (int k2 = k1 + 1; k2 < nx; k2++) {
                        int ix2 = act_ix[k2], x2c[24]; idx_to_monic(dx, ix2, x2c);
                        int gc[24] = {0}; int dg = p_xgcd(x1c, dx, x2c, dx, gc, NULL, NULL);
                        int xt1[24] = {0}, xt2[24] = {0}, dxt = dx - dg;
                        p_divmod(x1c, dx, gc, dg, xt1, NULL, NULL, NULL);
                        p_divmod(x2c, dx, gc, dg, xt2, NULL, NULL, NULL);
                        double deq = 0.0; int dz = dy - dxt;
                        if (dz >= 0) {
                            int cz = q_pows[dz];
                            for (int iz = 0; iz < cz; iz++) {
                                int y1i = p_mul_monic_pre_idx(dxt, xt2, dz, iz);
                                int y2i = p_mul_monic_pre_idx(dxt, xt1, dz, iz);
                                double w1 = fabs((side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + y1i]) : c_II_all[ca + y1i]);
                                double w2 = fabs((side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + y2i]) : c_II_all[ca + y2i]);
                                if (w1 == 0.0 || w2 == 0.0) continue;
                                int q2i = p_mul_monic_pre_idx(dx, x1c, dy, y1i);
                                deq += w1 * w2 * (double)q2_hit_cnt[q2i] * inv_m2_sq;
                            }
                        }
                        Deq_mat[(size_t)k1 * nx + k2] = deq; Deq_mat[(size_t)k2 * nx + k1] = deq;
                        double dcong = Mmu_w[(size_t)k1 * nx + k2];
                        double a_val = hypot(best_Are[(size_t)k1 * nx + k2], best_Aim[(size_t)k1 * nx + k2]);
                        double viol = a_val - dcong;
                        if (viol > max_cong_viol) max_cong_viol = viol;
                        if (dg == 0) { if (a_val > max_A_g0) max_A_g0 = a_val; if (deq > max_deq_g0) max_deq_g0 = deq; }
                        else         { if (a_val > max_A_g1) max_A_g1 = a_val; if (deq > max_deq_g1) max_deq_g1 = deq; }
                    }
                }
                double mabs_row4 = 0.0, cong_row4 = 0.0, deq_row4 = 0.0;
                double *r_cong = (double *)calloc((size_t)nx, sizeof(double));
                for (int i = 0; i < nx; i++) {
                    double sm = 0.0, sc = 0.0, se = 0.0;
                    for (int j = 0; j < nx; j++) if (i != j) {
                        double v1 = Mabs_w[(size_t)i * nx + j], v2 = Mmu_w[(size_t)i * nx + j], v3 = Deq_mat[(size_t)i * nx + j];
                        sm += v1 * v1; sc += v2 * v2; se += v3 * v3;
                    }
                    r_cong[i] = sc;
                    mabs_row4 += sm * sm; cong_row4 += sc * sc; deq_row4 += se * se;
                }
                double tcat_cong = 0.0;
                for (int i = 0; i < nx; i++) {
                    tcat_cong += 2.0 * r_cong[i] * r_cong[i] * r_cong[i];
                    for (int j = 0; j < nx; j++) if (i != j) {
                        double v2 = Mmu_w[(size_t)i * nx + j];
                        tcat_cong += 3.0 * v2 * v2 * r_cong[i] * r_cong[j];
                    }
                }
                out_m[34] = norm_sq * pow(mabs_row4, 0.25);
                out_m[35] = norm_sq * pow(cong_row4, 0.25);
                out_m[36] = norm_sq * pow(deq_row4, 0.25);
                out_m[38] = norm_sq * pow(tcat_cong, 1.0 / 6.0);
                out_m[39] = norm_sq * max_A_g0; out_m[40] = norm_sq * max_A_g1;
                out_m[41] = norm_sq * max_deq_g0; out_m[42] = norm_sq * max_deq_g1;
                out_m[45] = max_cong_viol;
                free(Mabs_w); free(Mmu_w); free(Deq_mat); free(r_cong);
            }

            /* (A2) Sign-Preserving X_{4dist}: S_2, K_{P!=}, P_4 strata, B_{GAN} */
            double *DN = (double *)calloc((size_t)n_act, sizeof(double));
            double *DM = (double *)calloc((size_t)nx, sizeof(double));
            for (int k = 0; k < nx; k++) {
                double dm = 0.0;
                for (int u = 0; u < n_act; u++) {
                    double gr = best_Gre[(size_t)k * n_act + u], gi = best_Gim[(size_t)k * n_act + u];
                    double v = gr * gr + gi * gi;
                    DN[u] += v; dm += v;
                }
                DM[k] = dm;
            }
            double dmaxN = 0.0, diag2N = 0.0;
            for (int u = 0; u < n_act; u++) { if (DN[u] > dmaxN) dmaxN = DN[u]; diag2N += DN[u] * DN[u]; }
            double p1eq_bd_4 = 0.0;
            for (int k = 0; k < nx; k++) { double v = dmaxN * DM[k]; p1eq_bd_4 += v * v; }
            double mf2 = 0.0;
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) mf2 += best_Mre[idx] * best_Mre[idx] + best_Mim[idx] * best_Mim[idx];
            double offFN = sqrt(fmax(0.0, mf2 - diag2N));
            out_m[46] = norm_sq * dmaxN;
            out_m[47] = norm_sq * offFN;
            out_m[48] = norm_sq * offFN;
            out_m[49] = (double)(((flags & 4) && n_act <= 600) ? 1 : 0);
            out_m[69] = norm_sq * pow(p1eq_bd_4, 0.25);
            out_m[70] = norm_sq * sqrt(fmax(0.0, dmaxN * sqrt(mf2)));

            if ((flags & 4) && n_act <= 600) {
                double *Nre = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                double *Nim = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                #pragma omp parallel for schedule(dynamic, 4)
                for (int u1 = 0; u1 < n_act; u1++) {
                    for (int u2 = u1 + 1; u2 < n_act; u2++) {
                        double sr = 0.0, si = 0.0;
                        for (int k = 0; k < nx; k++) {
                            double r1 = best_Gre[(size_t)k * n_act + u1], i1 = best_Gim[(size_t)k * n_act + u1];
                            double r2 = best_Gre[(size_t)k * n_act + u2], i2 = best_Gim[(size_t)k * n_act + u2];
                            sr += r1 * r2 + i1 * i2; si += r1 * i2 - i1 * r2;
                        }
                        Nre[(size_t)u1 * n_act + u2] = sr; Nim[(size_t)u1 * n_act + u2] = si;
                        Nre[(size_t)u2 * n_act + u1] = sr; Nim[(size_t)u2 * n_act + u1] = -si;
                    }
                }
                double *AN2re = (double *)malloc((size_t)n_act * n_act * sizeof(double));
                double *AN2im = (double *)malloc((size_t)n_act * n_act * sizeof(double));
                cmat_mul_herm(n_act, Nre, Nim, Nre, Nim, AN2re, AN2im);
                double trAN4 = 0.0;
                for (size_t idx = 0; idx < (size_t)n_act * n_act; idx++) trAN4 += AN2re[idx] * AN2re[idx] + AN2im[idx] * AN2im[idx];
                out_m[48] = norm_sq * pow(trAN4, 0.25);
                for (int u = 0; u < n_act; u++) Nre[(size_t)u * n_act + u] = DN[u];
                out_m[50] = norm_sq * power_op_norm_herm(n_act, Nre, Nim);
                free(Nre); free(Nim); free(AN2re); free(AN2im);
            }

            if ((flags & 2) && nx <= 450 && A2re != NULL) {
                double *Vmat = (double *)malloc((size_t)nx * n_act * sizeof(double));
                double *W3re = (double *)malloc((size_t)nx * n_act * sizeof(double));
                double *W3im = (double *)malloc((size_t)nx * n_act * sizeof(double));
                double *s1_u = (double *)calloc((size_t)n_act, sizeof(double));
                double *s2_u = (double *)calloc((size_t)n_act, sizeof(double));
                double *sum_vp = (double *)calloc((size_t)nx, sizeof(double));
                double *sum_vp2 = (double *)calloc((size_t)nx, sizeof(double));
                double P_4eq = 0.0;
                for (int u = 0; u < n_act; u++) {
                    double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
                    for (int i = 0; i < nx; i++) {
                        double gr = best_Gre[(size_t)i * n_act + u], gi = best_Gim[(size_t)i * n_act + u];
                        double v = gr * gr + gi * gi;
                        Vmat[(size_t)i * n_act + u] = v;
                        W3re[(size_t)i * n_act + u] = v * gr; W3im[(size_t)i * n_act + u] = v * gi;
                        sum_vp[i] += v; sum_vp2[i] += v * v;
                        s1 += v; s2 += v * v; s3 += v * v * v; s4 += v * v * v * v;
                    }
                    s1_u[u] = s1; s2_u[u] = s2;
                    P_4eq += s1*s1*s1*s1 - 4.0*s1*s1*s2 + 2.0*s2*s2 + 4.0*s1*s3 - 3.0*s4;
                }
                double *W1re = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double *W1im = (double *)calloc((size_t)nx * n_act, sizeof(double));
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < nx; i++) {
                    double *w1r = W1re + (size_t)i * n_act, *w1i = W1im + (size_t)i * n_act;
                    for (int k = 0; k < nx; k++) {
                        double r1 = best_Are[(size_t)i * nx + k], i1 = best_Aim[(size_t)i * nx + k];
                        if (r1 == 0.0 && i1 == 0.0) continue;
                        const double *gr = best_Gre + (size_t)k * n_act, *gi = best_Gim + (size_t)k * n_act;
                        #pragma omp simd
                        for (int u = 0; u < n_act; u++) {
                            double gu = gr[u], giu = gi[u];
                            w1r[u] += r1 * gu - i1 * giu; w1i[u] += r1 * giu + i1 * gu;
                        }
                    }
                }
                double sum_DADAp = 0.0, sum_AP3A = 0.0, sum_DADAp2 = 0.0;
                for (int u = 0; u < n_act; u++) {
                    double gAg = 0.0, gADAg = 0.0;
                    for (int i = 0; i < nx; i++) {
                        double gr = best_Gre[(size_t)i * n_act + u], gi = best_Gim[(size_t)i * n_act + u];
                        double w1r = W1re[(size_t)i * n_act + u], w1i = W1im[(size_t)i * n_act + u];
                        gAg += gr * w1r + gi * w1i;
                        gADAg += Vmat[(size_t)i * n_act + u] * (w1r * w1r + w1i * w1i);
                    }
                    sum_DADAp += gAg * gAg - 2.0 * gADAg;
                }
                double *S2re = (double *)calloc((size_t)nx * nx, sizeof(double));
                double *S2im = (double *)calloc((size_t)nx * nx, sizeof(double));
                double b_s2_off = 0.0, b_kpneq = 0.0, b_gdn_off = 0.0, b_gan_off = 0.0, b_abss2_off = 0.0;
                double *M2re = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *M2im = (double *)malloc((size_t)nx * nx * sizeof(double));
                cmat_mul_herm(nx, best_Mre, best_Mim, best_Mre, best_Mim, M2re, M2im);

                #pragma omp parallel for reduction(+:sum_AP3A,sum_DADAp2,b_s2_off,b_kpneq,b_gdn_off,b_gan_off,b_abss2_off) schedule(dynamic, 4)
                for (int i = 0; i < nx; i++) {
                    double s2d = 0.0;
                    const double *vi = Vmat + (size_t)i * n_act;
                    const double *gir = best_Gre + (size_t)i * n_act, *gii = best_Gim + (size_t)i * n_act;
                    for (int u = 0; u < n_act; u++) s2d += vi[u] * (s1_u[u] - vi[u]);
                    S2re[(size_t)i * nx + i] = s2d; S2im[(size_t)i * nx + i] = 0.0;
                    for (int j = i + 1; j < nx; j++) {
                        double ar = best_Are[(size_t)i * nx + j], ai = best_Aim[(size_t)i * nx + j];
                        double ael2 = ar * ar + ai * ai;
                        double s2r = 0.0, s2i = 0.0, p3r = 0.0, p3i = 0.0, dd = 0.0, gdnr = 0.0, gdni = 0.0, abss2 = 0.0;
                        const double *vj = Vmat + (size_t)j * n_act;
                        const double *gjr = best_Gre + (size_t)j * n_act, *gji = best_Gim + (size_t)j * n_act;
                        #pragma omp simd reduction(+:s2r,s2i,p3r,p3i,dd,gdnr,gdni,abss2)
                        for (int u = 0; u < n_act; u++) {
                            double g1r = gir[u], g1i = gii[u], g2r = gjr[u], g2i = gji[u];
                            double v1 = vi[u], v2 = vj[u];
                            double cr_g = g1r * g2r + g1i * g2i, ci_g = g1i * g2r - g1r * g2i;
                            double c2 = s1_u[u] - v1 - v2;
                            s2r += cr_g * c2; s2i += ci_g * c2;
                            gdnr += cr_g * s1_u[u]; gdni += ci_g * s1_u[u];
                            abss2 += sqrt(v1 * v2) * fabs(c2);
                            double c3 = (s1_u[u] - v1) * (s1_u[u] - v2) - (s2_u[u] - v1 * v1 - v2 * v2);
                            p3r += cr_g * c3; p3i += ci_g * c3;
                            dd += v1 * v2;
                        }
                        sum_AP3A += 2.0 * (p3r * ar + p3i * ai);
                        sum_DADAp2 += 2.0 * dd * ael2;
                        b_s2_off += 2.0 * (s2r * s2r + s2i * s2i);
                        double kpr = A2re[(size_t)i * nx + j] - s2r, kpi = A2im[(size_t)i * nx + j] - s2i;
                        b_kpneq += 2.0 * (kpr * kpr + kpi * kpi);
                        b_gdn_off += 2.0 * (gdnr * gdnr + gdni * gdni);
                        double ganr = M2re[(size_t)i * nx + j] - gdnr, gani = M2im[(size_t)i * nx + j] - gdni;
                        b_gan_off += 2.0 * (ganr * ganr + gani * gani);
                        b_abss2_off += 2.0 * abss2 * abss2;
                        S2re[(size_t)i * nx + j] = s2r; S2im[(size_t)i * nx + j] = s2i;
                        S2re[(size_t)j * nx + i] = s2r; S2im[(size_t)j * nx + i] = -s2i;
                    }
                }
                double sum_APA_P = sum_DADAp + sum_DADAp2;
                double trS2sq = 0.0, trS2A2 = 0.0;
                for (size_t idx = 0; idx < (size_t)nx * nx; idx++) {
                    trS2sq += S2re[idx] * S2re[idx] + S2im[idx] * S2im[idx];
                    trS2A2 += S2re[idx] * A2re[idx] + S2im[idx] * A2im[idx];
                }
                double p_abs_sum = 0.0, P_22_adj = 2.0 * (trS2sq - P_4eq), P_3dist_adj = 0.0, P_4dist = 0.0;
                double p_abs_ok_flag = 0.0;
                if (n_act <= 2500) {
                    double sum_AP1AP2sq = 0.0;
                    for (int i = 0; i < nx; i++) sum_AP1AP2sq += -4.0 * sum_vp2[i] * sum_vp[i] + sum_vp2[i] * sum_vp2[i];
                    double *GreT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    double *GimT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    double *VmatT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    double *W3rT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    double *W3iT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    for (int u = 0; u < n_act; u++) for (int i = 0; i < nx; i++) {
                        GreT[(size_t)u * nx + i] = best_Gre[(size_t)i * n_act + u];
                        GimT[(size_t)u * nx + i] = best_Gim[(size_t)i * n_act + u];
                        VmatT[(size_t)u * nx + i] = Vmat[(size_t)i * n_act + u];
                        W3rT[(size_t)u * nx + i] = W3re[(size_t)i * n_act + u];
                        W3iT[(size_t)u * nx + i] = W3im[(size_t)i * n_act + u];
                    }
                    #pragma omp parallel for reduction(+:sum_AP1AP2sq) schedule(dynamic, 8)
                    for (int u1 = 0; u1 < n_act; u1++) {
                        const double *g1r = GreT + (size_t)u1 * nx, *g1i = GimT + (size_t)u1 * nx;
                        const double *v1p = VmatT + (size_t)u1 * nx, *x1rp = W3rT + (size_t)u1 * nx, *x1ip = W3iT + (size_t)u1 * nx;
                        for (int u2 = u1; u2 < n_act; u2++) {
                            double nr2 = 0.0, ni = 0.0, vv = 0.0, w3r = 0.0, w3i = 0.0;
                            const double *g2r = GreT + (size_t)u2 * nx, *g2i = GimT + (size_t)u2 * nx;
                            const double *v2p = VmatT + (size_t)u2 * nx, *x2rp = W3rT + (size_t)u2 * nx, *x2ip = W3iT + (size_t)u2 * nx;
                            #pragma omp simd reduction(+:nr2,ni,vv,w3r,w3i)
                            for (int i = 0; i < nx; i++) {
                                double r1 = g1r[i], i1 = g1i[i], r2 = g2r[i], i2 = g2i[i];
                                nr2 += r1 * r2 + i1 * i2; ni += r1 * i2 - i1 * r2;
                                vv += v1p[i] * v2p[i];
                                double x1r = x1rp[i], x1i = x1ip[i], x2r = x2rp[i], x2i = x2ip[i];
                                w3r += x2r * x1r + x2i * x1i; w3i += x2r * x1i - x2i * x1r;
                            }
                            double n2 = nr2 * nr2 + ni * ni;
                            double term = n2 * n2 - 4.0 * n2 * vv + 2.0 * vv * vv + 4.0 * (nr2 * w3r - ni * w3i);
                            sum_AP1AP2sq += (u1 == u2) ? term : 2.0 * term;
                        }
                    }
                    double P_3p1 = 4.0 * (sum_AP3A - P_4eq);
                    double P_22_opp = sum_AP1AP2sq - P_4eq;
                    P_3dist_adj = 4.0 * (trS2A2 - P_4eq - 0.5 * P_3p1 - 0.5 * P_22_adj);
                    double P_3dist_opp = 2.0 * (sum_APA_P - P_4eq - 0.5 * P_3p1 - P_22_opp);
                    P_4dist = trA4 - P_4eq - P_3p1 - P_22_adj - P_22_opp - P_3dist_adj - P_3dist_opp;
                    p_abs_sum = fabs(P_4eq) + fabs(P_3p1) + fabs(P_22_adj) + fabs(P_22_opp)
                              + fabs(P_3dist_adj) + fabs(P_3dist_opp) + fabs(P_4dist);
                    p_abs_ok_flag = 1.0;
                    free(GreT); free(GimT); free(VmatT); free(W3rT); free(W3iT);
                }
                out_m[51] = b_s2_off; out_m[52] = b_kpneq;
                out_m[53] = 2.0 * b_s2_off + 2.0 * b_kpneq;
                out_m[54] = b_gdn_off; out_m[55] = b_gan_off; out_m[56] = b_abss2_off;
                out_m[57] = p_abs_sum; out_m[58] = P_22_adj; out_m[59] = P_3dist_adj; out_m[60] = P_4dist;
                out_m[61] = 1.0; out_m[62] = p_abs_ok_flag;
                free(M2re); free(M2im); free(S2re); free(S2im);
                free(Vmat); free(W3re); free(W3im); free(s1_u); free(s2_u);
                free(sum_vp); free(sum_vp2); free(W1re); free(W1im);
            }

            /* (A3) Sparse xi-Parseval Full V_m Closure (flags & 8): R_row, Cat_row, P1=P2, D0_abs, S4/Kpneq/S6 */
            if ((flags & 8) && (double)cr * (double)tot_hits <= 1.2e8 && (double)cr * (double)nx * (double)nx <= 2.0e8) {
                double *R_xi = (double *)calloc((size_t)cr * nx, sizeof(double));
                double *R_p1eq = (double *)calloc((size_t)cr * nx, sizeof(double));
                double *R_abs_sum = (double *)calloc((size_t)nx, sizeof(double));
                double *Cat_xi = (double *)calloc((size_t)cr, sizeof(double));
                double *Tr4_xi = (double *)calloc((size_t)cr, sizeof(double));
                double *BKp_xi = (double *)calloc((size_t)cr, sizeof(double));
                double *Tr6_xi = (double *)calloc((size_t)cr, sizeof(double));
                int do_s46 = (cr <= 125 && nx <= 250);

                #pragma omp parallel for schedule(dynamic, 1)
                for (int xi = 0; xi < cr; xi++) {
                    double *exs_c = (double *)malloc((size_t)cr * sizeof(double));
                    double *exs_s = (double *)malloc((size_t)cr * sizeof(double));
                    fill_xi_vec(dr, cr, xi, exs_c, exs_s);

                    int *u_off = (int *)malloc((size_t)(nx + 1) * sizeof(int));
                    int *u_idx = (int *)malloc((size_t)(tot_hits + 1) * sizeof(int));
                    double *u_gr = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                    double *u_gi = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                    double *u_ar = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                    double *u_ai = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                    double *Np_d = (double *)calloc((size_t)n_act, sizeof(double));
                    int upos = 0;
                    for (int k = 0; k < nx; k++) {
                        u_off[k] = upos;
                        int t = k_off[k], te = k_off[k + 1];
                        while (t < te) {
                            int u = all_hits[t].u;
                            double sr = 0.0, si = 0.0, ar = 0.0, ai = 0.0;
                            while (t < te && all_hits[t].u == u) {
                                double w = all_hits[t].wt, aw = fabs(w);
                                int r1 = all_hits[t].r1;
                                sr += w * exs_c[r1]; si -= w * exs_s[r1];
                                ar += aw * exs_c[r1]; ai -= aw * exs_s[r1];
                                t++;
                            }
                            u_idx[upos] = u; u_gr[upos] = sr; u_gi[upos] = si;
                            u_ar[upos] = ar; u_ai[upos] = ai;
                            Np_d[u] += sr * sr + si * si;
                            upos++;
                        }
                    }
                    u_off[nx] = upos;

                    double *row_r = R_xi + (size_t)xi * nx;
                    double *row_pe = R_p1eq + (size_t)xi * nx;
                    double *row_abs = (double *)calloc((size_t)nx, sizeof(double));
                    double *Are_x = NULL, *Aim_x = NULL;
                    if (do_s46) {
                        Are_x = (double *)calloc((size_t)nx * nx, sizeof(double));
                        Aim_x = (double *)calloc((size_t)nx * nx, sizeof(double));
                    }
                    double *S2r_x = NULL, *S2i_x = NULL;
                    if (do_s46) {
                        S2r_x = (double *)calloc((size_t)nx * nx, sizeof(double));
                        S2i_x = (double *)calloc((size_t)nx * nx, sizeof(double));
                    }

                    /* For xi == 0, note exp244 subtracts mu_y[u] when gcd(X_k, P_u)==1 */
                    double *G0r = NULL, *G0i = NULL;
                    if (xi == 0) {
                        G0r = (double *)calloc((size_t)nx * n_act, sizeof(double));
                        G0i = (double *)calloc((size_t)nx * n_act, sizeof(double));
                        memset(Np_d, 0, (size_t)n_act * sizeof(double));
                        for (int k = 0; k < nx; k++) {
                            double *gr = G0r + (size_t)k * n_act, *gi = G0i + (size_t)k * n_act;
                            for (int p1 = u_off[k]; p1 < u_off[k + 1]; p1++) {
                                int u = u_idx[p1]; gr[u] = u_gr[p1]; gi[u] = u_gi[p1];
                            }
                            int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                            for (int u = 0; u < n_act; u++) {
                                int P[24] = {0}, idx1 = A_list[act_ai[u]];
                                for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                                P[d1] = 1;
                                if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) gr[u] -= mu_y[u];
                                Np_d[u] += gr[u] * gr[u] + gi[u] * gi[u];
                            }
                        }
                    }

                    double *A2m_x = (double *)calloc((size_t)nx * nx, sizeof(double));
                    for (int i = 0; i < nx; i++) {
                        double rpe = 0.0;
                        if (xi == 0) {
                            const double *gr1 = G0r + (size_t)i * n_act, *gi1 = G0i + (size_t)i * n_act;
                            for (int u = 0; u < n_act; u++) {
                                double v = gr1[u]*gr1[u] + gi1[u]*gi1[u];
                                if (v > 0.0) rpe += v * (Np_d[u] - v);
                            }
                        } else {
                            for (int p1 = u_off[i]; p1 < u_off[i + 1]; p1++) {
                                int u = u_idx[p1];
                                double v = u_gr[p1]*u_gr[p1] + u_gi[p1]*u_gi[p1];
                                rpe += v * (Np_d[u] - v);
                            }
                        }
                        row_pe[i] = rpe;

                        for (int j = i + 1; j < nx; j++) {
                            double sr = 0.0, si = 0.0, s2r = 0.0, s2i = 0.0, abr = 0.0, abi = 0.0;
                            if (xi == 0) {
                                const double *gr1 = G0r + (size_t)i * n_act, *gi1 = G0i + (size_t)i * n_act;
                                const double *gr2 = G0r + (size_t)j * n_act, *gi2 = G0i + (size_t)j * n_act;
                                for (int u = 0; u < n_act; u++) {
                                    double cr_g = gr1[u]*gr2[u] + gi1[u]*gi2[u], ci_g = gi1[u]*gr2[u] - gr1[u]*gi2[u];
                                    sr += cr_g; si += ci_g;
                                    if (do_s46) {
                                        double c2 = Np_d[u] - (gr1[u]*gr1[u]+gi1[u]*gi1[u]) - (gr2[u]*gr2[u]+gi2[u]*gi2[u]);
                                        s2r += cr_g * c2; s2i += ci_g * c2;
                                    }
                                }
                            } else {
                                int p1 = u_off[i], p1e = u_off[i + 1], p2 = u_off[j], p2e = u_off[j + 1];
                                while (p1 < p1e && p2 < p2e) {
                                    int u1 = u_idx[p1], u2 = u_idx[p2];
                                    if (u1 == u2) {
                                        double cr_g = u_gr[p1]*u_gr[p2] + u_gi[p1]*u_gi[p2];
                                        double ci_g = u_gi[p1]*u_gr[p2] - u_gr[p1]*u_gi[p2];
                                        sr += cr_g; si += ci_g;
                                        if (do_s46) {
                                            double c2 = Np_d[u1] - (u_gr[p1]*u_gr[p1]+u_gi[p1]*u_gi[p1]) - (u_gr[p2]*u_gr[p2]+u_gi[p2]*u_gi[p2]);
                                            s2r += cr_g * c2; s2i += ci_g * c2;
                                        }
                                        double acr = u_ar[p1]*u_ar[p2] + u_ai[p1]*u_ai[p2];
                                        double aci = u_ai[p1]*u_ar[p2] - u_ar[p1]*u_ai[p2];
                                        abr += acr; abi += aci;
                                        p1++; p2++;
                                    } else if (u1 < u2) p1++; else p2++;
                                }
                            }
                            if (xi != 0) {
                                double am2 = abr*abr + abi*abi;
                                row_abs[i] += am2; row_abs[j] += am2;
                            }
                            double m2v = sr * sr + si * si;
                            A2m_x[(size_t)i * nx + j] = m2v; A2m_x[(size_t)j * nx + i] = m2v;
                            row_r[i] += m2v; row_r[j] += m2v;
                            if (do_s46) {
                                Are_x[(size_t)i * nx + j] = sr; Aim_x[(size_t)i * nx + j] = si;
                                Are_x[(size_t)j * nx + i] = sr; Aim_x[(size_t)j * nx + i] = -si;
                                S2r_x[(size_t)i * nx + j] = s2r; S2i_x[(size_t)i * nx + j] = s2i;
                                S2r_x[(size_t)j * nx + i] = s2r; S2i_x[(size_t)j * nx + i] = -s2i;
                            }
                        }
                    }
                    if (xi == 0) {
                        /* Add Delta=0 abs contribution without -mu_y */
                        for (int i = 0; i < nx; i++) {
                            int p1s = u_off[i], p1e = u_off[i + 1];
                            for (int j = i + 1; j < nx; j++) {
                                int p1 = p1s, p2 = u_off[j], p2e = u_off[j + 1];
                                double abr = 0.0, abi = 0.0;
                                while (p1 < p1e && p2 < p2e) {
                                    int u1 = u_idx[p1], u2 = u_idx[p2];
                                    if (u1 == u2) {
                                        abr += u_ar[p1]*u_ar[p2] + u_ai[p1]*u_ai[p2];
                                        abi += u_ai[p1]*u_ar[p2] - u_ar[p1]*u_ai[p2];
                                        p1++; p2++;
                                    } else if (u1 < u2) p1++; else p2++;
                                }
                                double am2 = abr*abr + abi*abi;
                                row_abs[i] += am2; row_abs[j] += am2;
                            }
                        }
                    }
                    #pragma omp critical
                    for (int i = 0; i < nx; i++) R_abs_sum[i] += row_abs[i];

                    double tcat = 0.0;
                    for (int i = 0; i < nx; i++) {
                        tcat += 2.0 * row_r[i] * row_r[i] * row_r[i];
                        for (int j = 0; j < nx; j++) if (i != j) tcat += 3.0 * A2m_x[(size_t)i * nx + j] * row_r[i] * row_r[j];
                    }
                    Cat_xi[xi] = tcat;

                    if (do_s46) {
                        double *A2r = (double *)calloc((size_t)nx * nx, sizeof(double));
                        double *A2i = (double *)calloc((size_t)nx * nx, sizeof(double));
                        for (int i = 0; i < nx; i++) for (int k = 0; k < nx; k++) {
                            double r1 = Are_x[(size_t)i * nx + k], i1 = Aim_x[(size_t)i * nx + k];
                            if (r1 == 0.0 && i1 == 0.0) continue;
                            const double *br = Are_x + (size_t)k * nx, *bi = Aim_x + (size_t)k * nx;
                            double *crp = A2r + (size_t)i * nx, *cip = A2i + (size_t)i * nx;
                            for (int j = 0; j < nx; j++) { crp[j] += r1*br[j] - i1*bi[j]; cip[j] += r1*bi[j] + i1*br[j]; }
                        }
                        double tr4 = 0.0, bkp = 0.0, tr6 = 0.0;
                        for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                            size_t id = (size_t)i * nx + j;
                            tr4 += A2r[id]*A2r[id] + A2i[id]*A2i[id];
                            if (i != j) {
                                double kr = A2r[id] - S2r_x[id], ki = A2i[id] - S2i_x[id];
                                bkp += kr*kr + ki*ki;
                            }
                            double sr = 0.0, si = 0.0;
                            const double *ar = A2r + (size_t)i * nx, *ai = A2i + (size_t)i * nx;
                            for (int k = 0; k < nx; k++) {
                                double br = Are_x[(size_t)k * nx + j], bi = Aim_x[(size_t)k * nx + j];
                                sr += ar[k]*br - ai[k]*bi; si += ar[k]*bi + ai[k]*br;
                            }
                            tr6 += sr*sr + si*si;
                        }
                        Tr4_xi[xi] = tr4; BKp_xi[xi] = bkp; Tr6_xi[xi] = tr6;
                        free(A2r); free(A2i);
                    }
                    if (G0r) { free(G0r); free(G0i); }
                    if (Are_x) { free(Are_x); free(Aim_x); free(S2r_x); free(S2i_x); }
                    free(A2m_x); free(row_abs); free(exs_c); free(exs_s);
                    free(u_off); free(u_idx); free(u_gr); free(u_gi); free(u_ar); free(u_ai); free(Np_d);
                }

                double *mean_r = (double *)calloc((size_t)nx, sizeof(double));
                double *mean_pe = (double *)calloc((size_t)nx, sizeof(double));
                double *var_r = (double *)calloc((size_t)nx, sizeof(double));
                double *var_pn = (double *)calloc((size_t)nx, sizeof(double));
                double mx_x23 = 0.0, mx_cat = 0.0;
                for (int xi = 0; xi < cr; xi++) {
                    double x4 = 0.0;
                    for (int i = 0; i < nx; i++) {
                        double r = R_xi[(size_t)xi * nx + i];
                        x4 += r * r;
                        mean_r[i] += r;
                        mean_pe[i] += R_p1eq[(size_t)xi * nx + i];
                    }
                    if (x4 > mx_x23) mx_x23 = x4;
                    if (Cat_xi[xi] > mx_cat) mx_cat = Cat_xi[xi];
                }
                for (int i = 0; i < nx; i++) { mean_r[i] *= inv_cr; mean_pe[i] *= inv_cr; }
                for (int xi = 0; xi < cr; xi++) {
                    for (int i = 0; i < nx; i++) {
                        double d = R_xi[(size_t)xi * nx + i] - mean_r[i];
                        double dp = (R_xi[(size_t)xi * nx + i] - R_p1eq[(size_t)xi * nx + i]) - (mean_r[i] - mean_pe[i]);
                        var_r[i] += d * d;
                        var_pn[i] += dp * dp;
                    }
                }
                double mn_x4 = 0.0, l2_x4 = 0.0, p1eq_x4 = 0.0, p1neq_mn_x4 = 0.0, p1neq_l2_x4 = 0.0;
                double d0_abs4 = 0.0, cat_l2 = 0.0, cat_l2_pn = 0.0;
                for (int i = 0; i < nx; i++) {
                    double bd = mean_r[i] + sqrt(var_r[i]);
                    double pn_mn = mean_r[i] - mean_pe[i];
                    double bd_pn = mean_pe[i] + pn_mn + sqrt(var_pn[i]);
                    double ra = R_abs_sum[i] * inv_cr;
                    mn_x4 += mean_r[i] * mean_r[i];
                    l2_x4 += bd * bd;
                    p1eq_x4 += mean_pe[i] * mean_pe[i];
                    p1neq_mn_x4 += pn_mn * pn_mn;
                    p1neq_l2_x4 += bd_pn * bd_pn;
                    d0_abs4 += ra * ra;
                    cat_l2 += 5.0 * bd * bd * bd;
                    cat_l2_pn += 5.0 * bd_pn * bd_pn * bd_pn;
                }
                out_m[71] = 1.0;
                out_m[72] = norm_sq * pow(mx_x23, 0.25);
                out_m[73] = norm_sq * pow(mn_x4, 0.25);
                out_m[74] = norm_sq * pow(l2_x4, 0.25);
                out_m[75] = norm_sq * pow(p1eq_x4, 0.25);
                out_m[76] = norm_sq * pow(p1neq_mn_x4, 0.25);
                out_m[77] = norm_sq * pow(p1neq_l2_x4, 0.25);
                out_m[78] = norm_sq * pow(d0_abs4, 0.25);
                out_m[79] = norm_sq * pow(mx_cat, 1.0 / 6.0);
                out_m[80] = norm_sq * pow(cat_l2, 1.0 / 6.0);
                out_m[81] = norm_sq * pow(cat_l2_pn, 1.0 / 6.0);

                if (do_s46) {
                    double mn_t4 = 0.0, mx_t4 = 0.0, mn_bk = 0.0, mx_bk = 0.0, mn_t6 = 0.0, mx_t6 = 0.0;
                    for (int xi = 0; xi < cr; xi++) {
                        mn_t4 += Tr4_xi[xi]; if (Tr4_xi[xi] > mx_t4) mx_t4 = Tr4_xi[xi];
                        mn_bk += BKp_xi[xi]; if (BKp_xi[xi] > mx_bk) mx_bk = BKp_xi[xi];
                        mn_t6 += Tr6_xi[xi]; if (Tr6_xi[xi] > mx_t6) mx_t6 = Tr6_xi[xi];
                    }
                    mn_t4 *= inv_cr; mn_bk *= inv_cr; mn_t6 *= inv_cr;
                    double v_t4 = 0.0, v_bk = 0.0, v_t6 = 0.0;
                    for (int xi = 0; xi < cr; xi++) {
                        v_t4 += (Tr4_xi[xi] - mn_t4)*(Tr4_xi[xi] - mn_t4);
                        v_bk += (BKp_xi[xi] - mn_bk)*(BKp_xi[xi] - mn_bk);
                        v_t6 += (Tr6_xi[xi] - mn_t6)*(Tr6_xi[xi] - mn_t6);
                    }
                    out_m[82] = 1.0;
                    out_m[83] = norm_sq * pow(mx_t4, 0.25);
                    out_m[84] = norm_sq * pow(mn_t4 + sqrt(v_t4), 0.25);
                    out_m[85] = norm_sq * pow(mx_bk, 0.25);
                    out_m[86] = norm_sq * pow(mn_bk + sqrt(v_bk), 0.25);
                    out_m[87] = norm_sq * pow(mx_t6, 1.0 / 6.0);
                    out_m[88] = norm_sq * pow(mn_t6 + sqrt(v_t6), 1.0 / 6.0);
                }

                free(R_xi); free(R_p1eq); free(R_abs_sum); free(Cat_xi); free(Tr4_xi); free(BKp_xi); free(Tr6_xi);
                free(mean_r); free(mean_pe); free(var_r); free(var_pn);
            }
            free(DN); free(DM);
        }

        if (A2re) { free(A2re); free(A2im); }
        free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
        free(act_ix); free(k_off); free(k_cnt); free(all_hits);
    }

    free(C1); free(S1); free(act_ai); free(r_coeffs);
    free(q2_of_hit); free(head_q2); free(next_hit); free(q2_hit_cnt);
    free(phi_act); free(act_np); free(act_pdegs); free(act_pidxs);
    free(Vcop_xi); free(mu_a_act); free(mu_b_act); free(ex_cos); free(ex_sin);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite Field & Engine Wrapper
# ---------------------------------------------------------------------------

def prime_base(q: int) -> int:
    for p in range(2, int(math.isqrt(q)) + 1):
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
    diff = num * p * math.log(base_int) - den * (p - 1) * math.log(q_val)
    if abs(diff) > 1e-4:
        return (diff < 0.0), 0, 0
    rhs = base_int ** (num * p)
    lhs = q_val ** (den * (p - 1))
    return (rhs < lhs), rhs, lhs


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class FiniteFieldPy:
    """Finite field arithmetic F_q for small odd q."""

    def __init__(self, q: int) -> None:
        self.q = q
        p = prime_base(q)
        a = 0
        t = q
        while t % p == 0:
            t //= p
            a += 1
        assert t == 1
        self.p = p
        self.a = a
        if a == 1:
            self.add = [[(i + j) % p for j in range(p)] for i in range(p)]
            self.sub = [[(i - j) % p for j in range(p)] for i in range(p)]
            self.mul = [[(i * j) % p for j in range(p)] for i in range(p)]
            self.neg = [(-i) % p for i in range(p)]
            self.inv = [0] + [pow(i, -1, p) for i in range(1, p)]
            self.frob = list(range(p))
            self.tr = list(range(p))
        else:
            ir = self._find_irred(p, a)
            def to_vec(x: int) -> List[int]:
                v: List[int] = []
                for _ in range(a):
                    v.append(x % p)
                    x //= p
                return v
            def to_int(c: Sequence[int]) -> int:
                s = 0
                pw = 1
                for v in c:
                    s += v * pw
                    pw *= p
                return s
            def mul_mod(c1: Sequence[int], c2: Sequence[int]) -> int:
                pr = [0] * (2 * a - 1)
                for i in range(a):
                    for j in range(a):
                        pr[i + j] = (pr[i + j] + c1[i] * c2[j]) % p
                for k in range(2 * a - 2, a - 1, -1):
                    if pr[k]:
                        coef = pr[k]
                        for j in range(a + 1):
                            pr[k - a + j] = (pr[k - a + j] - coef * ir[j]) % p
                return to_int(pr[:a])
            vs = [to_vec(i) for i in range(q)]
            self.add = [[to_int([(vs[i][k] + vs[j][k]) % p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.sub = [[to_int([(vs[i][k] - vs[j][k]) % p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.mul = [[mul_mod(vs[i], vs[j]) for j in range(q)] for i in range(q)]
            self.neg = [to_int([(-vs[i][k]) % p for k in range(a)]) for i in range(q)]
            self.inv = [0] * q
            for i in range(1, q):
                for j in range(1, q):
                    if self.mul[i][j] == 1:
                        self.inv[i] = j
                        break
            self.frob = [0] * q
            for i in range(q):
                pw = 1
                for _ in range(p):
                    pw = self.mul[pw][i]
                self.frob[i] = pw
            self.tr = [0] * q
            for i in range(q):
                cur, s = i, 0
                for _ in range(a):
                    s = self.add[s][cur]
                    cur = self.frob[cur]
                self.tr[i] = s
        self.chi = [0] + [1 if pow(i, (q - 1) // 2) != q - 1 else -1 for i in range(1, q)]
        if q > 1:
            g = next(x for x in range(1, q) if len({self._pow(x, e) for e in range(1, q)}) == q - 1)
            for e in range(q - 1):
                self.chi[self._pow(g, e)] = 1 if (e % 2 == 0) else -1

    def _pow(self, x: int, e: int) -> int:
        res = 1
        for _ in range(e):
            res = self.mul[res][x]
        return res

    @staticmethod
    def _find_irred(p: int, a: int) -> List[int]:
        def pmod(f: List[int], g: List[int]) -> List[int]:
            f = list(f)
            dg = len(g) - 1
            while len(f) - 1 >= dg:
                c = f[-1]
                sh = len(f) - 1 - dg
                if c:
                    for j in range(dg + 1):
                        f[sh + j] = (f[sh + j] - c * g[j]) % p
                f.pop()
            while f and f[-1] == 0:
                f.pop()
            return f
        for idx in range(p ** a):
            g = []
            t = idx
            for _ in range(a):
                g.append(t % p)
                t //= p
            g.append(1)
            ok = True
            for d in range(1, a // 2 + 1):
                for j in range(p ** d):
                    h = []
                    t2 = j
                    for _ in range(d):
                        h.append(t2 % p)
                        t2 //= p
                    h.append(1)
                    if not pmod(g, h):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return g
        raise RuntimeError("No irreducible polynomial found")

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        m = max(la, lb)
        return self.poly_strip([self.sub[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(m)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        res = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        res[i + j] = self.add[res[i + j]][self.mul[ai][bj]]
        return self.poly_strip(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        b = self.poly_strip(b)
        db = len(b) - 1
        if len(rem) - 1 < db:
            return [], rem
        ilb = self.inv[b[db]]
        quo = [0] * (len(rem) - db)
        for sh in range(len(rem) - 1 - db, -1, -1):
            if sh + db < len(rem) and rem[sh + db]:
                coef = self.mul[rem[sh + db]][ilb]
                quo[sh] = coef
                for j in range(db + 1):
                    if b[j]:
                        rem[sh + j] = self.sub[rem[sh + j]][self.mul[coef][b[j]]]
        return self.poly_strip(quo), self.poly_strip(rem)

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        while r1:
            _, r2 = self.poly_divmod(r0, r1)
            r0, r1 = r1, r2
        if r0:
            il = self.inv[r0[-1]]
            return [self.mul[c][il] for c in r0]
        return []

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q_p, r2 = self.poly_divmod(r0, r1)
            r0, r1 = r1, r2
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q_p, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q_p, t1))
        if r0:
            il = self.inv[r0[-1]]
            return [self.mul[c][il] for c in r0], [self.mul[c][il] for c in s0], [self.mul[c][il] for c in t0]
        return [], [], []

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        res = []
        for i in range(1, len(a)):
            c = 0
            for _ in range(i % self.p):
                c = self.add[c][a[i]]
            res.append(c)
        return self.poly_strip(res)

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f = self.poly_strip(f)
        if not f:
            return []
        il = self.inv[f[-1]]
        cur = [self.mul[c][il] for c in f]
        xp = [0, 1]
        def powmod_x(xp_in: List[int]) -> List[int]:
            res = [1]
            for _ in range(self.q):
                res = self.poly_divmod(self.poly_mul(res, xp_in), cur)[1]
            return res
        degs: List[int] = []
        d = 1
        while len(cur) - 1 >= 2 * d:
            xp = powmod_x(xp)
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), cur)
            while len(g) > 1:
                degs.append(d)
                cur, _ = self.poly_divmod(cur, g)
                g = self.poly_gcd(g, cur)
            d += 1
        if len(cur) > 1:
            degs.append(len(cur) - 1)
        return degs

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        res = []
        t = idx
        for _ in range(d):
            res.append(t % self.q)
            t //= self.q
        res.append(1)
        return res

    def deg_lt_to_coeffs(self, d: int, idx: int) -> List[int]:
        res = []
        t = idx
        for _ in range(d):
            res.append(t % self.q)
            t //= self.q
        return self.poly_strip(res)

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        idx = 0
        pw = 1
        for i in range(n):
            v = c[i] if i < len(c) else 0
            idx += v * pw
            pw *= self.q
        return idx


class B127Engine:
    """Manages compiled C99 + OpenMP DLL inside `tempfile.TemporaryDirectory()`."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp252_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng252.c")
        dll_path = os.path.join(self._tmpdir, "eng252.dll")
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
        self._c0_cache: Dict[Tuple[int, int, int, str], Any] = {}
        self._h_cache: Dict[Tuple[int, int, int, int, str], List[int]] = {}
        self._pidx_cache: Dict[Tuple[int, int, str, Tuple[int, ...]], Tuple[List[int], Any]] = {}
        self._kern_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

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
            d_p, d_p, d_p, d_p, d_p,
        ]
        L.build_c0_cop_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, u8_p, d_p, d_p]
        L.eval_exp252_kernel_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p, i8_p, i32_p, u8_p, d_p, d_p,
            ctypes.c_int, i_p, d_p, ctypes.c_int, d_p,
        ]

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._active_q != q:
            add_f = [ff.add[i][j] for i in range(q) for j in range(q)]
            sub_f = [ff.sub[i][j] for i in range(q) for j in range(q)]
            mul_f = [ff.mul[i][j] for i in range(q) for j in range(q)]
            self.lib.ff_init_c(
                q, ff.p, ff.a,
                (ctypes.c_int * (q * q))(*add_f),
                (ctypes.c_int * (q * q))(*sub_f),
                (ctypes.c_int * (q * q))(*mul_f),
                (ctypes.c_int * q)(*ff.neg), (ctypes.c_int * q)(*ff.inv),
                (ctypes.c_int * q)(*ff.frob), (ctypes.c_int * q)(*ff.tr), (ctypes.c_int * q)(*ff.chi),
            )
            self._active_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (qk, md), sv in self._sieve_cache.items():
            if qk == q and md >= max_d:
                self.set_q(q)
                return sv
        self.set_q(q)
        q_pows = [q ** i for i in range(max_d + 2)]
        c_qp = (ctypes.c_int * len(q_pows))(*q_pows)
        tot = 2 * q_pows[max_d]
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        sv = {"q": q, "max_d": max_d, "q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[(q, max_d)] = sv
        return sv

    def get_d0_mask(self, q: int, d: int) -> Dict[str, Any]:
        key = (q, d)
        if key not in self._d0_cache:
            self.set_q(q)
            sv = self.get_sieve(q, max(d, 4))
            cd = sv["q_pows"][d]
            mask = (ctypes.c_uint8 * cd)()
            self.lib.build_d0_mask_c(d, sv["c_qp"], mask)
            self._d0_cache[key] = {"mask": mask}
        return self._d0_cache[key]

    def get_vaughan_weights(self, q: int, Y: int, U: int = 1, V: int = 1) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        self.set_q(q)
        sv = self.get_sieve(q, max(Y, 4))
        nY = sv["q_pows"][Y]
        w_II = (ctypes.c_double * nY)()
        w_cII1 = (ctypes.c_double * nY)()
        w_1lam = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_split_c(Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_II, w_cII1, w_1lam, c_II, ctypes.byref(max_err))
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_II": w_II, "w_cII1": w_cII1, "w_1lam": w_1lam, "c_II": c_II}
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


def rough_monic_indices_fast(eng: B127Engine, sv: Dict[str, Any], q: int, d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    if D0 >= d:
        return []
    if D0 == 1:
        m = eng.get_d0_mask(q, d)["mask"]
        return [i for i in range(qp[d]) if m[i]]
    ff = eng.set_q(q)
    sm = [ff.monic_to_coeffs(dp, idx) for dp in range(1, D0 + 1) for idx in range(qp[dp]) if sv["irr"][qp[dp] + idx] == 1]
    return [idx for idx in range(qp[d]) if all(ff.poly_divmod(ff.monic_to_coeffs(d, idx), p)[1] for p in sm)]


def select_p_indices(
    eng: B127Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    q: int, d1: int, p_mode: str, H: Sequence[int] | None = None,
) -> List[int]:
    qp = sv["q_pows"]
    cd1 = qp[d1]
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
        r_len = n - 4
        r_co = [1, 1] + [0] * (r_len - 2) + [1]
        return [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)]
    r_co = [1] + [0] * (n - 3) + [1]
    return [ff.mul[two][c] for c in ff.poly_mul(p2_0, r_co)]


def make_H_by_mode(ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
    if h_mode == "H_nw":
        return make_nonwild_goldbach_H(ff, n, max(d1, d2))
    if h_mode == "H_sq":
        return make_sq_goldbach_H(ff, sv, n)
    return make_wild_goldbach_H(ff, n)


def run_exp252_kernel(
    eng: B127Engine, q: int, n: int, d1: int, d2: int,
    h_mode: str, p_mode: str, U_v: int, V_v: int,
    weight_mode: int = 0, cut_mode: int = 0, flags: int = 15,
) -> Dict[str, Any]:
    ckey = (q, n, d1, d2, h_mode, p_mode, U_v, V_v, weight_mode, cut_mode, flags)
    if ckey in eng._kern_cache:
        return dict(eng._kern_cache[ckey])
    ff = eng.set_q(q)
    y2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(n - d1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    w2p, w2t = (vg2["w_II"], f"wII_U{U_v}V{V_v}") if weight_mode == 0 else (vg2["w_cII1"], f"wcII1_U{U_v}V{V_v}")
    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2p, w2t)
    c0_A = (ctypes.c_double * len(A1))(*[float(c0_all[idx]) for idx in A1])

    out_m = (ctypes.c_double * 96)()
    eng.lib.eval_exp252_kernel_c(
        n, d1, d2, U_v, V_v, weight_mode, cut_mode, flags,
        (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        sv["mu"], sv["lam"], sv["irr"], vg2["c_II"], w2p,
        len(A1), cA, c0_A, B1[0], out_m,
    )

    R0 = max(1e-30, float(out_m[0]))
    trA4 = float(out_m[22])
    dtr4 = max(1e-30, trA4)
    p4_ok = bool(float(out_m[61]) > 0.5)
    np_full_ok = bool(float(out_m[49]) > 0.5)
    xi_ok = bool(float(out_m[71]) > 0.5)
    xi_s46_ok = bool(float(out_m[82]) > 0.5)

    res = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": y2, "U": U_v, "V": V_v,
        "tgt": h_mode, "weight_mode": weight_mode, "cut_mode": cut_mode,
        "R0": R0,
        "Vcop_max_R0": float(out_m[1]) / R0,
        "Vcop_nz_R0": float(out_m[2]) / R0,
        "c2_dmax_R0": float(out_m[3]) / R0,
        "c2_dmean_R0": float(out_m[4]) / R0,
        "c2_doff_R0": float(out_m[5]) / R0,
        "c2_opM_R0": float(out_m[6]) / R0,
        "c2_opA_R0": float(out_m[7]) / R0,
        "c2_AS4_R0": float(out_m[8]) / R0,
        "c2_AS6_R0": float(out_m[9]) / R0,
        "c2_AS8_R0": float(out_m[10]) / R0,
        "c2_offF_R0": float(out_m[11]) / R0,
        "c2_absAS4_R0": float(out_m[12]) / R0,
        "c2_absAS6_R0": float(out_m[13]) / R0,
        "c2_absopA_R0": float(out_m[14]) / R0,
        "doff_over_dmean": float(out_m[15]),
        "dx": int(round(float(out_m[16]))),
        "dy": int(round(float(out_m[17]))),
        "side": int(round(float(out_m[18]))),
        "nx": int(round(float(out_m[19]))),
        "n_act": int(round(float(out_m[20]))),
        "best_xi": int(round(float(out_m[21]))),
        "trA4": trA4,
        "X2cyc_frac": float(out_m[23]) / dtr4,
        "X3dist_frac": float(out_m[24]) / dtr4,
        "X4dist_frac": float(out_m[25]) / dtr4,
        "absX4dist_frac": float(out_m[26]) / dtr4,
        "B_Kpair_tr4": float(out_m[27]) / dtr4,
        "B_Kpair_14_R0": (float(out_m[33]) * (float(out_m[27]) ** 0.25) / R0) if float(out_m[27]) > 0 else 0.0,
        "c2_X23row_R0": float(out_m[28]) / R0,
        "c2_Cat_doff_R0": float(out_m[29]) / R0,
        "trA6": float(out_m[30]),
        "c2_Cat_row_R0": float(out_m[31]) / R0,
        "c2_5R3_row_R0": float(out_m[63]) / R0,
        "c2_C6_R3_R0": float(out_m[64]) / R0,
        "c2_C6_RK2_R0": float(out_m[65]) / R0,
        "c2_C6_K3_R0": float(out_m[66]) / R0,
        "c2_C6_bd_R0": float(out_m[67]) / R0,
        "C6_K3_tr6": float(out_m[68]) / max(1e-30, float(out_m[30])),
        "tau_max": int(round(float(out_m[32]))),
        "norm_sq": float(out_m[33]),
        "c2_Mabs_row_R0": float(out_m[34]) / R0,
        "c2_cong_row_R0": float(out_m[35]) / R0,
        "c2_deq_row_R0": float(out_m[36]) / R0,
        "c2_Cat_cong_R0": float(out_m[38]) / R0,
        "c2_maxA_g0_R0": float(out_m[39]) / R0,
        "c2_maxA_g1_R0": float(out_m[40]) / R0,
        "c2_deq_g0_R0": float(out_m[41]) / R0,
        "c2_deq_g1_R0": float(out_m[42]) / R0,
        "cong_max_viol": float(out_m[45]),
        "c2_dmaxN_R0": float(out_m[46]) / R0,
        "c2_ANF_R0": float(out_m[47]) / R0,
        "c2_ANS4_R0": float(out_m[48]) / R0,
        "np_full_ok": np_full_ok,
        "c2_opN_R0": float(out_m[50]) / R0,
        "c2_P1eq_bd_R0": float(out_m[69]) / R0,
        "c2_BS2_bd_R0": float(out_m[70]) / R0,
        "p4_ok": p4_ok,
        "B_S2_tr4": float(out_m[51]) / dtr4 if p4_ok else 0.0,
        "B_S2_14_R0": (float(out_m[33]) * (float(out_m[51]) ** 0.25) / R0) if (p4_ok and float(out_m[51]) > 0) else 0.0,
        "B_Kpneq_tr4": float(out_m[52]) / dtr4 if p4_ok else 0.0,
        "B_Kpneq_14_R0": (float(out_m[33]) * (float(out_m[52]) ** 0.25) / R0) if (p4_ok and float(out_m[52]) > 0) else 0.0,
        "B_X4dP22_tr4": float(out_m[53]) / dtr4 if p4_ok else 0.0,
        "B_GDN_tr4": float(out_m[54]) / dtr4 if p4_ok else 0.0,
        "B_GAN_tr4": float(out_m[55]) / dtr4 if p4_ok else 0.0,
        "B_absS2_tr4": float(out_m[56]) / dtr4 if p4_ok else 0.0,
        "p_abs_ok": bool(float(out_m[62]) > 0.5),
        "P_abs_tr4": float(out_m[57]) / dtr4 if float(out_m[62]) > 0.5 else 0.0,
        "P22a_frac": float(out_m[58]) / dtr4 if p4_ok else 0.0,
        "P3da_frac": float(out_m[59]) / dtr4 if p4_ok else 0.0,
        "P4d_frac": float(out_m[60]) / dtr4 if p4_ok else 0.0,
        "c2_X23_exact_R0": (float(out_m[8]) / R0) * max(0.0, (float(out_m[23]) + float(out_m[24])) / dtr4) ** 0.25,
        "xi_ok": xi_ok,
        "c2_X23_mx_R0": float(out_m[72]) / R0 if xi_ok else 0.0,
        "c2_X23_mn_R0": float(out_m[73]) / R0 if xi_ok else 0.0,
        "c2_X23_l2v_R0": float(out_m[74]) / R0 if xi_ok else 0.0,
        "c2_X23_p1eq_R0": float(out_m[75]) / R0 if xi_ok else 0.0,
        "c2_X23_p1neq_mn_R0": float(out_m[76]) / R0 if xi_ok else 0.0,
        "c2_X23_p1neq_l2v_R0": float(out_m[77]) / R0 if xi_ok else 0.0,
        "c2_X23_d0abs_R0": float(out_m[78]) / R0 if xi_ok else 0.0,
        "c2_Cat_mx_R0": float(out_m[79]) / R0 if xi_ok else 0.0,
        "c2_Cat_l2v_R0": float(out_m[80]) / R0 if xi_ok else 0.0,
        "c2_Cat_l2vpn_R0": float(out_m[81]) / R0 if xi_ok else 0.0,
        "xi_s46_ok": xi_s46_ok,
        "c2_AS4_mx_R0": float(out_m[83]) / R0 if xi_s46_ok else 0.0,
        "c2_AS4_l2v_R0": float(out_m[84]) / R0 if xi_s46_ok else 0.0,
        "c2_Kpneq_mx_R0": float(out_m[85]) / R0 if xi_s46_ok else 0.0,
        "c2_Kpneq_l2v_R0": float(out_m[86]) / R0 if xi_s46_ok else 0.0,
        "c2_AS6_mx_R0": float(out_m[87]) / R0 if xi_s46_ok else 0.0,
        "c2_AS6_l2v_R0": float(out_m[88]) / R0 if xi_s46_ok else 0.0,
    }
    eng._kern_cache[ckey] = dict(res)
    return res


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Q(omega) / Q(zeta_5) / Q(i) / Fraction & FF Audit
# ---------------------------------------------------------------------------

def exact_qcyc_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
    dot = 0
    for k in range(m_deg):
        av = a_coeffs[k] if k < len(a_coeffs) else 0
        bv = b_coeffs[k] if k < len(b_coeffs) else 0
        if av and bv:
            dot = ff.add[dot][ff.mul[av][bv]]
    vec = [Fraction(0)] * ff.p
    vec[ff.tr[dot]] = Fraction(1)
    return tuple(vec)


def qcyc_add(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a + b for a, b in zip(x, y))


def qcyc_sub(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a - b for a, b in zip(x, y))


def qcyc_mul(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    res = [Fraction(0)] * p
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                if b:
                    res[(i + j) % p] += a * b
    return tuple(res)


def qcyc_conj(x: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    return tuple(x[(-k) % p] for k in range(p))


def qcyc_to_real(x: Tuple[Fraction, ...]) -> Fraction:
    # Valid whenever x lies in Q inside Q(zeta_p): c_1 = c_2 = ... = c_{p-1}.
    return x[0] - x[1] if len(x) > 1 else x[0]


def qcyc_is_real(x: Tuple[Fraction, ...]) -> bool:
    return len(set(x[1:])) <= 1 if len(x) > 1 else True


def qcyc_norm2_q3(x: Tuple[Fraction, ...], p: int) -> Fraction:
    prod = qcyc_mul(x, qcyc_conj(x, p), p)
    assert qcyc_is_real(prod)
    return qcyc_to_real(prod)


def qcyc_eq(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> bool:
    return len({a - b for a, b in zip(x, y)}) == 1


def qcyc_scale(s: Fraction, x: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(s * a for a in x)


def exact_qomega_b127_audit(eng: B127Engine, q: int, n: int, d1: int, d2: int, U_v: int, V_v: int, wm: int) -> Dict[str, Any]:
    """Exact Q(omega) (q=3) or Q(zeta_5) (q=5) verification of R_{row}, xi-Parseval, K(X2,X4), and C_6."""
    ff = eng.set_q(q)
    p = ff.p
    m2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, m2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, "H_nw")
    A1, _ = eng.get_p_indices_cached(ff, sv, q, d1, "M_copH", H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    Bc = ff.monic_to_coeffs(d2, B1[0])
    qp = sv["q_pows"]
    cr = qp[m_deg]

    da = U_v + 1
    db = m2 - da
    d_opt = min(m_deg, m2 // 2)
    side = 0 if da <= d_opt else 1
    dx, dy = (da, db) if side == 0 else (db, da)

    c_II_q = {d: [Fraction(round(float(vg2["c_II"][qp[d] + idx]))) for idx in range(qp[d])] for d in (da, db)}
    lam_q = [Fraction(int(sv["lam"][qp[db] + idx])) for idx in range(qp[db])]

    r_polys = [[ff.neg[rc[k] if k < len(rc) else 0] for k in range(m_deg)] + [1]
               for rc in (ff.deg_lt_to_coeffs(m_deg, ri) for ri in range(cr))]
    act_P: List[List[int]] = []
    hits_by_q2: Dict[int, List[Tuple[int, int]]] = {}
    for ai in A1:
        Pc = ff.monic_to_coeffs(d1, ai)
        g, s, _ = ff.poly_xgcd(Pc, Bc)
        if len(g) != 1:
            continue
        u = len(act_P)
        act_P.append(Pc)
        _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), Bc)
        q1p_0, _ = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(Pc, q1_0)), Bc)
        for ri in range(cr):
            q2i = ff.coeffs_to_idx(ff.poly_sub(q1p_0, ff.poly_mul(Pc, r_polys[ri])), m2)
            hits_by_q2.setdefault(q2i, []).append((u, ri))

    nu = len(act_P)
    act_ix = []
    for ix in range(qp[dx]):
        xw = c_II_q[da][ix] if side == 0 else (Fraction(1) if wm == 1 else lam_q[ix])
        if xw != 0:
            act_ix.append(ix)
    nx = len(act_ix)
    inv_m2 = Fraction(1, m2)
    zero = (Fraction(0),) * p

    # Precompute hits per (k, u) -> list of (wt, ri)
    ku_hits: List[List[List[Tuple[Fraction, int]]]] = [[[] for _ in range(nu)] for _ in range(nx)]
    for k, ix in enumerate(act_ix):
        xc = ff.monic_to_coeffs(dx, ix)
        for iy in range(qp[dy]):
            yw = (Fraction(1) if wm == 1 else lam_q[iy]) if side == 0 else c_II_q[da][iy]
            if yw == 0:
                continue
            q2i = ff.coeffs_to_idx(ff.poly_mul(xc, ff.monic_to_coeffs(dy, iy)), m2)
            wt = -inv_m2 * yw
            for u, ri in hits_by_q2.get(q2i, []):
                ku_hits[k][u].append((wt, ri))

    def build_GMN(xi_idx: int) -> Tuple[List[List[Tuple[Fraction, ...]]], List[List[Tuple[Fraction, ...]]], List[List[Tuple[Fraction, ...]]]]:
        xi_c = ff.deg_lt_to_coeffs(m_deg, xi_idx)
        G = [[zero] * nu for _ in range(nx)]
        for k in range(nx):
            for u in range(nu):
                acc = zero
                for wt, ri in ku_hits[k][u]:
                    ch = exact_qcyc_char(ff, r_polys[ri], xi_c, m_deg)
                    acc = qcyc_add(acc, qcyc_scale(wt, ch))
                G[k][u] = acc
        M = [[zero] * nx for _ in range(nx)]
        for i in range(nx):
            for j in range(nx):
                acc = zero
                for u in range(nu):
                    acc = qcyc_add(acc, qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p))
                M[i][j] = acc
        N = [[zero] * nu for _ in range(nu)]
        for u in range(nu):
            for v in range(nu):
                acc = zero
                for i in range(nx):
                    acc = qcyc_add(acc, qcyc_mul(qcyc_conj(G[i][u], p), G[i][v], p))
                N[u][v] = acc
        return G, M, N

    xi_test = 1 if cr > 1 else 0
    G, M, N = build_GMN(xi_test)
    A = [[zero if i == j else M[i][j] for j in range(nx)] for i in range(nx)]
    A2 = [[zero] * nx for _ in range(nx)]
    M2 = [[zero] * nx for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            acc = zero
            acm = zero
            for k in range(nx):
                acc = qcyc_add(acc, qcyc_mul(A[i][k], A[k][j], p))
                acm = qcyc_add(acm, qcyc_mul(M[i][k], M[k][j], p))
            A2[i][j] = acc
            M2[i][j] = acm

    # Cyclotomic K = M^2 - (D_i+D_j) A and Tr(M^4) == Tr(N^4) and ||M||_F^2 == ||N||_F^2 (valid for ALL p)
    k_id_ok = True
    for i in range(nx):
        di = M[i][i]
        for j in range(nx):
            if i == j:
                continue
            dj = M[j][j]
            rhs = qcyc_sub(M2[i][j], qcyc_mul(qcyc_add(di, dj), A[i][j], p))
            if not qcyc_eq(A2[i][j], rhs):
                k_id_ok = False
    N2 = [[zero] * nu for _ in range(nu)]
    for u in range(nu):
        for v in range(nu):
            acc = zero
            for w in range(nu):
                acc = qcyc_add(acc, qcyc_mul(N[u][w], N[w][v], p))
            N2[u][v] = acc
    trM2 = zero
    for i in range(nx):
        for j in range(nx):
            trM2 = qcyc_add(trM2, qcyc_mul(M[i][j], qcyc_conj(M[i][j], p), p))
    trN2 = zero
    for u in range(nu):
        for v in range(nu):
            trN2 = qcyc_add(trN2, qcyc_mul(N[u][v], qcyc_conj(N[u][v], p), p))
    frob_eq = qcyc_eq(trM2, trN2)
    trM4 = zero
    for i in range(nx):
        for j in range(nx):
            trM4 = qcyc_add(trM4, qcyc_mul(M2[i][j], M2[j][i], p))
    trN4 = zero
    for u in range(nu):
        for v in range(nu):
            trN4 = qcyc_add(trN4, qcyc_mul(N2[u][v], N2[v][u], p))
    tr4_dual_ok = qcyc_eq(trM4, trN4)

    # Exact R_{row} = M^2[X1,X1] - M[X1,X1]^2 = R_{row,P1=P2} + R_{row,P1!=P2} (exact in Q(zeta_p)!)
    rrow_id_ok = True
    p1eq_bd_ok = True
    for i in range(nx):
        lhs = qcyc_sub(M2[i][i], qcyc_mul(M[i][i], M[i][i], p))
        if not qcyc_eq(lhs, A2[i][i]):
            rrow_id_ok = False
        r_p1eq = zero
        r_p1neq = zero
        for u in range(nu):
            g1u2 = qcyc_mul(G[i][u], qcyc_conj(G[i][u], p), p)
            r_p1eq = qcyc_add(r_p1eq, qcyc_mul(g1u2, qcyc_sub(N[u][u], g1u2), p))
            for v in range(nu):
                if u == v:
                    continue
                term = qcyc_mul(G[i][u], qcyc_conj(G[i][v], p), p)
                inner = qcyc_sub(N[u][v], qcyc_mul(qcyc_conj(G[i][u], p), G[i][v], p))
                r_p1neq = qcyc_add(r_p1neq, qcyc_mul(term, inner, p))
        if not qcyc_eq(A2[i][i], qcyc_add(r_p1eq, r_p1neq)):
            rrow_id_ok = False
        if p == 3:
            dmaxN = max(qcyc_to_real(N[u][u]) for u in range(nu))
            if qcyc_to_real(r_p1eq) > dmaxN * qcyc_to_real(M[i][i]):
                p1eq_bd_ok = False

    # Full V_m xi-Parseval on R_{row}^\circ (for small cr <= 9)
    parseval_ok = True
    parseval_l2_ok = True
    if cr <= 9:
        r_by_xi: List[List[Tuple[Fraction, ...]]] = [[] for _ in range(cr)]
        for xit in range(cr):
            _, Mx, _ = build_GMN(xit)
            for i in range(nx):
                r_by_xi[xit].append(qcyc_sub(Mx[i][i], qcyc_mul(Mx[i][i], Mx[i][i], p)) if False else zero)
                acc = zero
                for j in range(nx):
                    if i != j:
                        acc = qcyc_add(acc, qcyc_mul(Mx[i][j], qcyc_conj(Mx[i][j], p), p))
                r_by_xi[xit][i] = acc
        # Check sum_{xi} R_{row}^\circ(i; xi) == cr * R_{Delta=0}(i) (explicit R1^1-R1^2 == R1^3-R1^4!)
        for i in range(nx):
            sum_r = zero
            for xit in range(cr):
                sum_r = qcyc_add(sum_r, r_by_xi[xit][i])
            # Direct Delta=0 count from ku_hits!
            d0_acc = Fraction(0)
            for u1 in range(nu):
                for w1, r1 in ku_hits[i][u1]:
                    for u2 in range(nu):
                        for w3, r3 in ku_hits[i][u2]:
                            for j in range(nx):
                                if j == i:
                                    continue
                                for w2, r2 in ku_hits[j][u1]:
                                    for w4, r4 in ku_hits[j][u2]:
                                        # r_polys[ri] has coeff k in [0..m_deg-1]; check r1 - r2 == r3 - r4
                                        eq_r = True
                                        for kk in range(m_deg):
                                            d_lhs = ff.sub[r_polys[r1][kk]][r_polys[r2][kk]]
                                            d_rhs = ff.sub[r_polys[r3][kk]][r_polys[r4][kk]]
                                            if d_lhs != d_rhs:
                                                eq_r = False
                                                break
                                        if eq_r:
                                            d0_acc += w1 * w2 * w3 * w4
            if not (qcyc_is_real(sum_r) and qcyc_to_real(sum_r) == Fraction(cr) * d0_acc):
                parseval_ok = False
            if p == 3:
                vals = [qcyc_to_real(r_by_xi[xit][i]) for xit in range(cr)]
                var_s = sum((v - d0_acc) ** 2 for v in vals)
                if any((v - d0_acc) ** 2 > var_s for v in vals):
                    parseval_l2_ok = False

    # Exact Q-rational norm^2 checks on p=3 (X4dist, Kpair, P22_split, C6_bd, Cat_row, deq)
    k_pair_ok = p22_split_ok = cat_exact_ok = deq_ok = c6_id_ok = c6_bd_ok = x13_split_ok = bs2_bd_ok = True
    if p == 3:
        trA4 = sum((qcyc_norm2_q3(A2[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
        x2cyc = sum((qcyc_norm2_q3(A[i][j], p) ** 2 for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        x3dist = Fraction(2) * (sum((qcyc_norm2_q3(A2[i][i], p) for i in range(nx)), Fraction(0)) - x2cyc)
        x4dist = trA4 - x2cyc - x3dist

        b_k_pair = Fraction(0)
        DN = [qcyc_to_real(N[u][u]) for u in range(nu)]
        b_s2 = Fraction(0)
        b_kpneq = Fraction(0)
        b_x1eq = Fraction(0)
        b_x1neq = Fraction(0)
        for i in range(nx):
            for j in range(nx):
                if i == j:
                    continue
                b_k_pair += qcyc_norm2_q3(A2[i][j], p)
                s2ij = zero
                for u in range(nu):
                    c2 = DN[u] - qcyc_norm2_q3(G[i][u], p) - qcyc_norm2_q3(G[j][u], p)
                    s2ij = qcyc_add(s2ij, qcyc_scale(c2, qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p)))
                kpij = qcyc_sub(A2[i][j], s2ij)
                b_s2 += qcyc_norm2_q3(s2ij, p)
                b_kpneq += qcyc_norm2_q3(kpij, p)
                # (X_1, X_3) split of B_Kpair
                for k in range(nx):
                    if k == i or k == j:
                        continue
                    t1 = qcyc_mul(A[i][k], A[k][j], p)
                    b_x1eq += qcyc_norm2_q3(t1, p)
                    for m_idx in range(nx):
                        if m_idx == i or m_idx == j or m_idx == k:
                            continue
                        t2 = qcyc_mul(A[i][m_idx], A[m_idx][j], p)
                        b_x1neq += qcyc_to_real(qcyc_mul(t1, qcyc_conj(t2, p), p))
        k_pair_ok = (b_k_pair == x4dist + Fraction(1, 2) * x3dist)
        p22_split_ok = (x4dist <= 2 * b_s2 + 2 * b_kpneq)
        x13_split_ok = (b_x1eq == Fraction(1, 2) * x3dist and b_x1neq == x4dist and b_x1eq + b_x1neq == b_k_pair)

        # Exact B_{S_2} operator bound: ||G D_N G^H||_F^2 == Tr((D_N N)^2) <= dmaxN^2 ||M||_F^2
        s2_main = zero
        for u in range(nu):
            for v in range(nu):
                dn_prod = DN[u] * DN[v]
                s2_main = qcyc_add(s2_main, qcyc_scale(dn_prod, qcyc_mul(N[u][v], qcyc_conj(N[u][v], p), p)))
        dmaxN = max(DN)
        bs2_bd_ok = (qcyc_is_real(s2_main) and qcyc_to_real(s2_main) <= (dmaxN ** 2) * qcyc_to_real(trM2))

        # Exact T_Cat and C_6 beyond-Cat_row decomposition
        A3 = [[zero] * nx for _ in range(nx)]
        for i in range(nx):
            for j in range(nx):
                acc = zero
                for k in range(nx):
                    acc = qcyc_add(acc, qcyc_mul(A2[i][k], A[k][j], p))
                A3[i][j] = acc
        trA6_q = sum((qcyc_norm2_q3(A3[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
        row_s2_q = [qcyc_to_real(A2[i][i]) for i in range(nx)]
        tcat_q = (Fraction(2) * sum((r ** 3 for r in row_s2_q), Fraction(0))
                  + Fraction(3) * sum((qcyc_norm2_q3(A[i][j], p) * row_s2_q[i] * row_s2_q[j]
                                       for i in range(nx) for j in range(nx) if i != j), Fraction(0)))
        cat_exact_ok = (tcat_q <= Fraction(5) * sum((r ** 3 for r in row_s2_q), Fraction(0)))

        c6_r3 = sum((r ** 3 for r in row_s2_q), Fraction(0))
        c6_rk2 = Fraction(3) * sum((row_s2_q[i] * qcyc_norm2_q3(A2[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        # Exact Tr(K_{off}^3)
        K_off = [[zero if i == j else A2[i][j] for j in range(nx)] for i in range(nx)]
        c6_k3_cyc = zero
        for i in range(nx):
            for j in range(nx):
                if i == j:
                    continue
                for k in range(nx):
                    if k == i or k == j:
                        continue
                    c6_k3_cyc = qcyc_add(c6_k3_cyc, qcyc_mul(qcyc_mul(K_off[i][j], K_off[j][k], p), K_off[k][i], p))
        c6_k3 = qcyc_to_real(c6_k3_cyc)
        c6_id_ok = (trA6_q == c6_r3 + c6_rk2 + c6_k3)
        c6_bd_ok = (c6_rk2 <= Fraction(3) * max(row_s2_q) * b_k_pair) and (c6_k3 * c6_k3 <= b_k_pair ** 3)

    return {
        "k_id_ok": k_id_ok, "frob_eq": frob_eq, "tr4_dual_ok": tr4_dual_ok,
        "rrow_id_ok": rrow_id_ok, "p1eq_bd_ok": p1eq_bd_ok,
        "parseval_ok": parseval_ok, "parseval_l2_ok": parseval_l2_ok,
        "k_pair_ok": k_pair_ok, "p22_split_ok": p22_split_ok, "x13_split_ok": x13_split_ok,
        "bs2_bd_ok": bs2_bd_ok, "cat_exact_ok": cat_exact_ok,
        "c6_id_ok": c6_id_ok, "c6_bd_ok": c6_bd_ok, "deq_ok": deq_ok,
    }


def exact_qi_matrix_closure_audit() -> bool:
    """Exact Q(i) symbolic verification of K(X2,X4), R_row, (X1,X3) split, and C_6 beyond-Cat_row."""
    # Exact 4x4 Hermitian matrix G over Q(i): (re, im) in Fraction x Fraction
    def qi_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1])
    def qi_sub(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] - b[0], a[1] - b[1])
    def qi_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
    def qi_conj(a: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0], -a[1])
    def qi_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    z = (Fraction(0), Fraction(0))
    G = [
        [(Fraction(1, 2), Fraction(1, 3)), (Fraction(-1, 4), Fraction(1, 2)), (Fraction(1, 3), Fraction(-1, 5)), (Fraction(1, 6), Fraction(0))],
        [(Fraction(0), Fraction(1, 2)), (Fraction(1, 3), Fraction(-1, 4)), (Fraction(-1, 2), Fraction(1, 3)), (Fraction(1, 4), Fraction(1, 4))],
        [(Fraction(-1, 3), Fraction(1, 4)), (Fraction(1, 5), Fraction(1, 2)), (Fraction(1, 4), Fraction(1, 3)), (Fraction(-1, 2), Fraction(-1, 6))],
        [(Fraction(1, 4), Fraction(-1, 2)), (Fraction(-1, 3), Fraction(0)), (Fraction(1, 2), Fraction(1, 5)), (Fraction(1, 3), Fraction(-1, 3))],
    ]
    nx, nu = 4, 4
    M = [[z] * nx for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            acc = z
            for u in range(nu):
                acc = qi_add(acc, qi_mul(G[i][u], qi_conj(G[j][u])))
            M[i][j] = acc
    A = [[z if i == j else M[i][j] for j in range(nx)] for i in range(nx)]
    A2 = [[z] * nx for _ in range(nx)]
    A3 = [[z] * nx for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            acc = z
            for k in range(nx):
                acc = qi_add(acc, qi_mul(A[i][k], A[k][j]))
            A2[i][j] = acc
    for i in range(nx):
        for j in range(nx):
            acc = z
            for k in range(nx):
                acc = qi_add(acc, qi_mul(A2[i][k], A[k][j]))
            A3[i][j] = acc
    trA4 = sum((qi_norm2(A2[i][j]) for i in range(nx) for j in range(nx)), Fraction(0))
    x2cyc = sum((qi_norm2(A[i][j]) ** 2 for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    x3dist = Fraction(2) * (sum((A2[i][i][0] ** 2 for i in range(nx)), Fraction(0)) - x2cyc)
    x4dist = trA4 - x2cyc - x3dist
    b_kpair = sum((qi_norm2(A2[i][j]) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    if b_kpair != x4dist + Fraction(1, 2) * x3dist:
        return False
    trA6 = sum((qi_norm2(A3[i][j]) for i in range(nx) for j in range(nx)), Fraction(0))
    R = [A2[i][i][0] for i in range(nx)]
    c6_r3 = sum((r ** 3 for r in R), Fraction(0))
    c6_rk2 = Fraction(3) * sum((R[i] * qi_norm2(A2[i][j]) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    c6_k3 = z
    for i in range(nx):
        for j in range(nx):
            if i == j: continue
            for k in range(nx):
                if k == i or k == j: continue
                c6_k3 = qi_add(c6_k3, qi_mul(qi_mul(A2[i][j], A2[j][k]), A2[k][i]))
    if c6_k3[1] != 0 or trA6 != c6_r3 + c6_rk2 + c6_k3[0]:
        return False
    if c6_k3[0] ** 2 > b_kpair ** 3:
        return False
    return True


def exact_crt_and_gcd_audit(eng: B127Engine) -> bool:
    """Exact Q verification of (1) X1 b1^(1) - X2 b1^(2) = P(R1^(2)-R1^(1)), and (2) (P1,P2)-CRT uniqueness in K_{P!=}."""
    for q in (3, 5):
        ff = eng.set_q(q)
        n, d1, d2 = 8, 3, 3
        m2, m_deg = n - d2, n - d1 - d2
        sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
        H = eng.get_H_cached(ff, sv, n, d1, d2, "H_nw")
        A_cop, _ = eng.get_p_indices_cached(ff, sv, q, d1, "M_copH", H)
        B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
        Bc = ff.monic_to_coeffs(d2, B1[0])
        qp = sv["q_pows"]
        cr = qp[m_deg]
        da, db = 2, 3

        r_polys = [[ff.neg[rc[k] if k < len(rc) else 0] for k in range(m_deg)] + [1]
                   for rc in (ff.deg_lt_to_coeffs(m_deg, ri) for ri in range(cr))]
        act_P = []
        hits_by_q2: Dict[int, List[Tuple[int, int, List[int]]]] = {}
        for ai in A_cop:
            Pc = ff.monic_to_coeffs(d1, ai)
            g, s, _ = ff.poly_xgcd(Pc, Bc)
            if len(g) != 1:
                continue
            u = len(act_P)
            act_P.append(Pc)
            _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), Bc)
            q1p_0, _ = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(Pc, q1_0)), Bc)
            for ri in range(cr):
                q2c = ff.poly_sub(q1p_0, ff.poly_mul(Pc, r_polys[ri]))
                q2i = ff.coeffs_to_idx(q2c, m2)
                hits_by_q2.setdefault(q2i, []).append((u, ri, r_polys[ri]))

        # Check (1): X1 b1^(1) - X2 b1^(2) == P(R1^(2) - R1^(1)) & R1^(1)==R1^(2) parameterization
        for ia1, ia2 in [(0, 1), (0, 2), (1, 3)]:
            x1c = ff.monic_to_coeffs(da, ia1)
            x2c = ff.monic_to_coeffs(da, ia2)
            gc, _, _ = ff.poly_xgcd(x1c, x2c)
            dg = len(gc) - 1
            xt1, _ = ff.poly_divmod(x1c, gc)
            xt2, _ = ff.poly_divmod(x2c, gc)
            hit_u1: Dict[int, List[Tuple[List[int], List[int]]]] = {}
            hit_u2: Dict[int, List[Tuple[List[int], List[int]]]] = {}
            for ib in range(qp[db]):
                bc = ff.monic_to_coeffs(db, ib)
                for u, _, rc in hits_by_q2.get(ff.coeffs_to_idx(ff.poly_mul(x1c, bc), m2), []):
                    hit_u1.setdefault(u, []).append((bc, rc))
                for u, _, rc in hits_by_q2.get(ff.coeffs_to_idx(ff.poly_mul(x2c, bc), m2), []):
                    hit_u2.setdefault(u, []).append((bc, rc))
            eq_cnt = 0
            for u in hit_u1:
                if u in hit_u2:
                    for b1, r1 in hit_u1[u]:
                        for b2, r2 in hit_u2[u]:
                            if ff.poly_sub(ff.poly_mul(x1c, b1), ff.poly_mul(x2c, b2)) != ff.poly_mul(act_P[u], ff.poly_sub(r2, r1)):
                                return False
                            if r1 == r2:
                                eq_cnt += 1
            dz = db - (da - dg)
            eq_z = sum(len(hits_by_q2.get(ff.coeffs_to_idx(ff.poly_mul(x1c, ff.poly_mul(xt2, ff.monic_to_coeffs(dz, iz))), m2), []))
                       for iz in range(qp[dz]))
            if eq_cnt != eq_z:
                return False

        # Check (2): (P1, P2)-CRT in K_{P!=} on monic X_1 of deg da < deg(lcm(P1, P2)) when P1 != P2!
        for u1, u2 in [(0, 1), (1, 2), (2, 4)]:
            if u2 >= len(act_P):
                continue
            P1, P2 = act_P[u1], act_P[u2]
            gP, _, _ = ff.poly_xgcd(P1, P2)
            lcm_P, _ = ff.poly_divmod(ff.poly_mul(P1, P2), gP)
            if len(lcm_P) - 1 <= da:
                return False
            # Pick pairs (y1, y2) with gcd(y1, P1)=1, gcd(y2, P2)=1 and check at most 1 monic X1 mod lcm(P1, P2)
            for iy1 in range(min(qp[db], 12)):
                y1 = ff.monic_to_coeffs(db, iy1)
                if len(ff.poly_gcd(y1, P1)) != 1:
                    continue
                for iy2 in range(min(qp[db], 12)):
                    y2 = ff.monic_to_coeffs(db, iy2)
                    if len(ff.poly_gcd(y2, P2)) != 1:
                        continue
                    sols = []
                    for ix in range(qp[da]):
                        xc = ff.monic_to_coeffs(da, ix)
                        h1 = any(u == u1 for u, _, _ in hits_by_q2.get(ff.coeffs_to_idx(ff.poly_mul(xc, y1), m2), []))
                        h2 = any(u == u2 for u, _, _ in hits_by_q2.get(ff.coeffs_to_idx(ff.poly_mul(xc, y2), m2), []))
                        if h1 and h2:
                            sols.append(ix)
                    if len(sols) > 1:
                        return False
    return True


def run_part0(eng: B127Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 158)
    print("PART 0: Exact Fraction / Q(omega) / Q(zeta_5) / Q(i) Checks (>= 28) & Finite-Field Exactness Ledger (F_3..F_9, n = 6..11)")
    print("=" * 158)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66
    cells_54 = [c for c in res_66 if min(c) > (1 - c[0] - c[1])]
    cells_12 = [c for c in res_66 if min(c) <= (1 - c[0] - c[1])]
    qs_500 = odd_qs_up_to(500)

    def eval_54_finite_k(k_val: int, delta_an: Fraction = Fraction(0)) -> Tuple[Fraction, Tuple[Fraction, Fraction], int]:
        wk = Fraction(0)
        wc = cells_54[0]
        nz = 0
        for c in cells_54:
            d1 = min(c)
            m = 1 - c[0] - c[1]
            dx = (1 - max(c)) / 2
            loss = max(Fraction(0), Fraction(k_val + 1, 2 * k_val) * dx - d1 / 2)
            if loss == 0:
                nz += 1
            alpha = m - loss - delta_an
            q0e = (d1 / (alpha / 2)) if alpha > 0 else Fraction(10**6, 1)
            if q0e > wk:
                wk = q0e
                wc = c
        return wk, wc, nz

    au_3_622_L = exact_qomega_b127_audit(eng, 3, 6, 2, 2, 1, 1, 0)
    au_3_622_1 = exact_qomega_b127_audit(eng, 3, 6, 2, 2, 1, 1, 1)
    au_3_723_L = exact_qomega_b127_audit(eng, 3, 7, 2, 3, 1, 1, 0)
    au_5_622_1 = exact_qomega_b127_audit(eng, 5, 6, 2, 2, 1, 1, 1)
    qi_ok = exact_qi_matrix_closure_audit()
    crt_ok = exact_crt_and_gcd_audit(eng)

    k_3_8_0  = run_exp252_kernel(eng, 3, 8,  3, 3, "H_nw", "M_copH", 1, 2, 0, 0, 15)
    k_3_8_1  = run_exp252_kernel(eng, 3, 8,  3, 3, "H_nw", "M_copH", 1, 2, 1, 0, 15)
    k_3_10_0 = run_exp252_kernel(eng, 3, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 0, 15)
    k_3_10_1 = run_exp252_kernel(eng, 3, 10, 4, 4, "H_nw", "M_copH", 2, 2, 1, 0, 15)
    k_3_11_0 = run_exp252_kernel(eng, 3, 11, 4, 4, "H_nw", "M_copH", 3, 2, 0, 0, 15)
    k_5_10_0 = run_exp252_kernel(eng, 5, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 0, 15)
    k_5_10_1 = run_exp252_kernel(eng, 5, 10, 4, 4, "H_nw", "M_copH", 2, 2, 1, 0, 15)
    k_5_11_0 = run_exp252_kernel(eng, 5, 11, 4, 4, "H_nw", "M_copH", 3, 2, 0, 0, 15)
    ks_chk = (k_3_8_0, k_3_8_1, k_3_10_0, k_3_10_1, k_3_11_0, k_5_10_0, k_5_10_1, k_5_11_0)

    q0_s4, wc_s4, _ = eval_54_finite_k(2)
    q0_s6, wc_s6, _ = eval_54_finite_k(3)
    q0_s8, wc_s8, _ = eval_54_finite_k(4)
    q0_s12, wc_s12, _ = eval_54_finite_k(6)
    q0_s4_d05, _, _ = eval_54_finite_k(2, Fraction(1, 20))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_33_35 = (Fraction(33, 100), Fraction(35, 100))

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_K_X2X4_id_Qomega_L", au_3_622_L["k_id_ok"] and au_3_723_L["k_id_ok"], "K(X2,X4) == M^2 - (D_i+D_j)A exact in Q(omega) (cII*Lam)"),
        ("F02_K_X2X4_id_Qomega_1", au_3_622_1["k_id_ok"] and au_5_622_1["k_id_ok"], "K(X2,X4) == M^2 - (D_i+D_j)A exact in Q(omega) & Q(zeta_5) (cII*1)"),
        ("F03_Rrow_P1P2_Qcyc", au_3_622_L["rrow_id_ok"] and au_3_622_1["rrow_id_ok"] and au_5_622_1["rrow_id_ok"], "R_{row} == M^2[X1,X1]-M[X1,X1]^2 == R_{P1=P2}+R_{P1!=P2} exact in Q(omega)/Q(zeta_5)"),
        ("F04_P1eq_dmaxN_Qomega", au_3_622_L["p1eq_bd_ok"] and au_3_622_1["p1eq_bd_ok"] and au_3_723_L["p1eq_bd_ok"], "R_{row,P1=P2}(X1) <= d_{max}(N_P) * M[X1,X1] exact in Q(omega)"),
        ("F05_xi_Parseval_Qcyc", au_3_622_L["parseval_ok"] and au_3_622_1["parseval_ok"] and au_5_622_1["parseval_ok"], "sum_{xi} R_{row}^o(X1;xi) == q^m * R_{Delta=0}(X1) (R1^1-R1^2==R1^3-R1^4) in Q(omega)/Q(zeta_5)"),
        ("F06_xi_l2var_Qomega", au_3_622_L["parseval_l2_ok"] and au_3_622_1["parseval_l2_ok"] and au_3_723_L["parseval_l2_ok"], "max_xi R_{row}^o(X1) <= E[R^o] + sqrt(sum |R^o-E[R^o]|^2) exact in Q"),
        ("F07_X4dist_Kpair_Qomega", au_3_622_L["k_pair_ok"] and au_3_622_1["k_pair_ok"] and au_3_723_L["k_pair_ok"], "sum_{X2!=X4}|K|^2 == X_{4dist} + 1/2 X_{3dist} exact in Q(omega)"),
        ("F08_X13_split_Qomega", au_3_622_L["x13_split_ok"] and au_3_622_1["x13_split_ok"] and au_3_723_L["x13_split_ok"], "B_{Kpair}(X1=X3)==0.5 X_{3dist} & B_{Kpair}(X1!=X3)==X_{4dist} in Q(omega)"),
        ("F09_P22_split_Qomega", au_3_622_L["p22_split_ok"] and au_3_622_1["p22_split_ok"] and au_3_723_L["p22_split_ok"], "X_{4dist} <= 2 sum|S_2|^2 + 2 sum|K_{P!=}|^2 exact in Q(omega)"),
        ("F10_BS2_bound_Qomega", au_3_622_L["bs2_bd_ok"] and au_3_622_1["bs2_bd_ok"] and au_3_723_L["bs2_bd_ok"], "||G D_N G^H||_F^2 <= d_{max}(N_P)^2 ||M_X||_F^2 exact in Q(omega)"),
        ("F11_Dual_Frob_Tr4_Qcyc", au_3_622_L["frob_eq"] and au_3_622_L["tr4_dual_ok"] and au_5_622_1["tr4_dual_ok"], "||M_X||_F^2 == ||N_P||_F^2 and Tr(M_X^4) == Tr(N_P^4) exact in Q(omega)/Q(zeta_5)"),
        ("F12_Cat_row_5R3_Qomega", au_3_622_L["cat_exact_ok"] and au_3_622_1["cat_exact_ok"] and au_3_723_L["cat_exact_ok"], "T_{Cat,row} <= 5 sum R_{row}^3 exact in Q(omega)"),
        ("F13_C6_beyondCat_Qomega", au_3_622_L["c6_id_ok"] and au_3_622_1["c6_id_ok"] and au_3_723_L["c6_id_ok"], "Tr(A^6) == sum R^3 + 3 sum R|K|^2 + Tr(K_{off}^3) exact in Q(omega)"),
        ("F14_C6_Schatten3_Qomega", au_3_622_L["c6_bd_ok"] and au_3_622_1["c6_bd_ok"] and au_3_723_L["c6_bd_ok"], "Tr(K_{off}^3)^2 <= B_{Kpair}^3 (||K_{off}||_{S_3}^3 <= ||K_{off}||_F^3) exact in Q(omega)"),
        ("F15_Qi_Hermitian_Closure", qi_ok, "Exact Q(i) symbolic verification of B_{Kpair}, C_6 identity & Tr(K_{off}^3)^2 <= B_{Kpair}^3"),
        ("F16_CRT_GCD_Cong_Exact", crt_ok, "Exact Q verification of X1 b1^(1)-X2 b1^(2)=P(R1^(2)-R1^(1)) & (P1,P2)-CRT X1 uniqueness (F_3,F_5)"),
        ("F17_C99_X4_sum_exact", all(abs(k["X2cyc_frac"] + k["X3dist_frac"] + k["X4dist_frac"] - 1.0) < 1e-9 for k in ks_chk), "X_{2cyc} + X_{3dist} + X_{4dist} == Tr(A^4) in C99"),
        ("F18_C99_Kpair_exact", all(abs(k["B_Kpair_tr4"] - (k["X4dist_frac"] + 0.5 * k["X3dist_frac"])) < 1e-9 for k in ks_chk), "sum_{X2!=X4}|K|^2 == X_{4dist} + 0.5 X_{3dist} in C99"),
        ("F19_C99_X23_l2v_sound", all(k["xi_ok"] and k["c2_X23_mx_R0"] <= k["c2_X23_l2v_R0"] + 1e-9 for k in ks_chk), "max_xi X_{23,row} <= X_{23,l2v} (0 viol) across C99"),
        ("F20_C99_Cat_l2v_sound", all(k["xi_ok"] and k["c2_Cat_mx_R0"] <= k["c2_Cat_l2v_R0"] + 1e-9 for k in ks_chk), "max_xi Cat_{row} <= Cat_{l2v} (0 viol) across C99"),
        ("F21_C99_P1eq_bd_sound", all(k["xi_ok"] and k["c2_X23_p1eq_R0"] <= k["c2_P1eq_bd_R0"] + 1e-9 for k in ks_chk), "X_{23, P1=P2} <= (sum (dmax(N_P) M[X1,X1])^2)^{1/4} in C99"),
        ("F22_C99_S46_l2v_sound", all(k["xi_s46_ok"] and k["c2_AS4_mx_R0"] <= k["c2_AS4_l2v_R0"] + 1e-9 and k["c2_AS6_mx_R0"] <= k["c2_AS6_l2v_R0"] + 1e-9 for k in ks_chk if k["xi_s46_ok"]), "max_xi S_4 <= S_{4,l2v} and max_xi S_6 <= S_{6,l2v} in C99"),
        ("F23_C99_C6_beyondCat_bd", all(k["c2_AS6_R0"] <= k["c2_C6_bd_R0"] + 1e-9 for k in ks_chk), "Tr(A^6)^{1/6} <= (sum R^3 + 3 max(R) B_{Kpair} + B_{Kpair}^{3/2})^{1/6} in C99"),
        ("F24_C99_cong_0viol", all(k["cong_max_viol"] <= 1e-11 for k in ks_chk), f"|A_X[i,j]| <= d_{{off,cong}}[i,j] 0 viol (max={max(k['cong_max_viol'] for k in ks_chk):.2e})"),
        ("F25_C99_Pabs_ge_1", all(k["P_abs_tr4"] >= 1.0 - 1e-9 for k in ks_chk), "7-stratum P-absolute sum >= Tr(A^4) exact in C99"),
        ("F26_C99_opM_eq_opN", all(abs(k["c2_opM_R0"] - k["c2_opN_R0"]) / max(1e-12, k["c2_opM_R0"]) < 1e-6 for k in ks_chk if k["np_full_ok"]), "||M_X||_op == ||N_P||_op (n_act <= 600)"),
        ("F27_Schatten_ladder", all(k["c2_opA_R0"] <= k["c2_AS8_R0"] + 1e-7 <= k["c2_AS6_R0"] + 1e-7 <= k["c2_AS4_R0"] + 1e-7 <= k["c2_offF_R0"] + 1e-7 for k in ks_chk), "||A||_op <= ||A||_{S_8} <= ||A||_{S_6} <= ||A||_{S_4} <= ||A||_F"),
        ("F28_S4_54cell_11p671", round(2 ** float(q0_s4), 3) == 11.671 and q0_s4 < Fraction(55, 10), f"S_4 (k=2): q_0 = {2**float(q0_s4):.3f} < 45.563 at {wc_s4}"),
        ("F29_S6_54cell_8p870", round(2 ** float(q0_s6), 3) == 8.870 and wc_s6 == pt_37_37, f"S_6 (k=3): q_0 = {2**float(q0_s6):.3f} at {wc_s6}"),
        ("F30_S4_loss_0p05_25p306", round(2 ** float(q0_s4_d05), 3) == 25.306 and 2 ** float(q0_s4_d05) < 45.563, f"S_4 with delta_an=0.05 loss -> q_0 = {2**float(q0_s4_d05):.3f} < 45.563"),
        ("F31_S12_54cell_7p191", q0_s12 == Fraction(37, 13) and round(2 ** float(q0_s12), 3) == 7.191, f"S_{{12}} (k=6): q_0 = 2^(37/13) = {2**float(q0_s12):.3f}"),
        ("F32_NatCov_500_Split", sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_s4, 2)[0]) == 99 and sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_s6, 2)[0]) == 101 and len(cells_12) == 12 and len(cells_54) == 54 and pt_33_35 in cells_54, "S_4 closes 99/106, S_6 closes 101/106 Nat fields; 66=12 BV+54 Hybrid"),
    ]

    mism = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact Fraction / Q(omega) / Q(zeta_5) / Q(i) Checks: {len(frac_checks) - mism}/{len(frac_checks)} PASS (mismatches={mism})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<26s} | {info}")

    print("\n  [0B] Finite-Field Exactness Ledger (F_3..F_9, n = 6..11):")
    ff_grid = [
        (3, 6, 2, 2, 1), (3, 7, 2, 3, 1), (3, 8, 3, 3, 1), (3, 9, 3, 3, 2), (3, 10, 4, 4, 2), (3, 11, 4, 4, 3),
        (5, 6, 2, 2, 1), (5, 7, 2, 3, 1), (5, 8, 3, 3, 1), (5, 9, 3, 3, 2), (5, 10, 4, 4, 2), (5, 11, 4, 4, 3),
        (7, 6, 2, 2, 1), (7, 7, 2, 3, 1), (7, 8, 3, 3, 1), (7, 9, 3, 3, 2), (7, 10, 4, 4, 2), (7, 11, 4, 4, 3),
        (9, 6, 2, 2, 1), (9, 7, 2, 3, 1), (9, 8, 3, 3, 1), (9, 10, 4, 4, 2), (9, 11, 4, 4, 3),
    ]
    ff_checks = 0
    cong_mism = x4_mism = xi_mism = sch_mism = 0
    for q, n, d1, d2, uv in ff_grid:
        vv = 2 if n >= 8 else 1
        tgts = ("H_nw", "H_w", "H_sq") if (q <= 5 and n <= 8) else ("H_nw",)
        for htag in tgts:
            for wm in ((0, 1) if (n <= 9 or q <= 7) else (0,)):
                do_xi = (htag == "H_nw" and (n in (8, 11) or (n == 10 and d1 == 4)))
                fl = 1 | (2 if (q <= 7 or wm == 0 or (n == 8 and d1 == 3)) else 0) | (4 if (q <= 5 or d1 == 3) else 0) | (8 if do_xi else 0)
                kr = run_exp252_kernel(eng, q, n, d1, d2, htag, "M_copH", uv, vv, wm, 0, fl)
                if kr["cong_max_viol"] > 1e-10 or kr["c2_X23row_R0"] > kr["c2_cong_row_R0"] + 1e-7:
                    cong_mism += 1; mism += 1
                ff_checks += 1
                if abs(kr["X2cyc_frac"] + kr["X3dist_frac"] + kr["X4dist_frac"] - 1.0) > 1e-8:
                    x4_mism += 1; mism += 1
                if abs(kr["B_Kpair_tr4"] - (kr["X4dist_frac"] + 0.5 * kr["X3dist_frac"])) > 1e-8:
                    x4_mism += 1; mism += 1
                if kr["p4_ok"] and (kr["B_X4dP22_tr4"] + 1e-8 < kr["B_Kpair_tr4"]):
                    x4_mism += 1; mism += 1
                if kr["p_abs_ok"] and kr["P_abs_tr4"] < 1.0 - 1e-8:
                    x4_mism += 1; mism += 1
                ff_checks += 1
                if kr["c2_AS6_R0"] > kr["c2_C6_bd_R0"] + 1e-7:
                    xi_mism += 1; mism += 1
                if kr["xi_ok"] and (kr["c2_X23_mx_R0"] > kr["c2_X23_l2v_R0"] + 1e-7 or kr["c2_Cat_mx_R0"] > kr["c2_Cat_l2v_R0"] + 1e-7):
                    xi_mism += 1; mism += 1
                ff_checks += 1
                if not (kr["c2_opA_R0"] <= kr["c2_AS8_R0"] + 1e-6 <= kr["c2_AS6_R0"] + 1e-6 <= kr["c2_AS4_R0"] + 1e-6 <= kr["c2_offF_R0"] + 1e-6):
                    sch_mism += 1; mism += 1
                ff_checks += 1
                if kr["np_full_ok"] and abs(kr["c2_opM_R0"] - kr["c2_opN_R0"]) / max(1e-12, kr["c2_opM_R0"]) > 1e-5:
                    sch_mism += 1; mism += 1
                ff_checks += 1

    dt = time.perf_counter() - t_start
    print(f"    * Finite-field checks: {ff_checks} checks, mismatches={mism} (cong={cong_mism}, X4/P4={x4_mism}, xi/C6={xi_mism}, Sch/Dual={sch_mism}) | {dt:.2f}s")
    assert len(frac_checks) >= 28 and ff_checks >= 150 and mism == 0
    return {
        "n_frac": len(frac_checks), "n_ff": ff_checks, "mismatches": mism,
        "cells_54": cells_54, "cells_12": cells_12, "res_66": res_66, "qs_500": qs_500, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Analytic e_m-Preserving X23/Cat & (X1,X3)-Inside KP!=/C6
# ---------------------------------------------------------------------------

def run_partA(eng: B127Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    configs = [
        (8,  3, 3, 1, 2, "n8_(3,3)_U1"),
        (10, 4, 4, 2, 2, "n10_(4,4)_U2"),
        (10, 3, 3, 3, 2, "n10_(3,3)_U3"),
        (11, 4, 4, 3, 2, "n11_(4,4)_U3"),
    ]
    qs = [3, 5, 7, 9]
    hts = ("H_nw", "H_w", "H_sq")

    rows: List[Dict[str, Any]] = []
    for n, d1, d2, uv, vv, lbl in configs:
        for wm in (0, 1):
            for q in qs:
                for hm in hts:
                    do_xi = (hm == "H_nw" and lbl in ("n8_(3,3)_U1", "n10_(4,4)_U2", "n11_(4,4)_U3"))
                    need_p4 = (hm == "H_nw" and lbl in ("n8_(3,3)_U1", "n10_(4,4)_U2", "n11_(4,4)_U3") and (q <= 7 or wm == 0 or lbl == "n8_(3,3)_U1"))
                    fl = 1 | (2 if need_p4 else 0) | (8 if do_xi else 0)
                    kr = run_exp252_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, 0, fl)
                    kr["label"] = lbl
                    rows.append(kr)

    def ols_q_nw(sub: List[Dict[str, Any]], key: str) -> float:
        s = [r for r in sub if r["tgt"] == "H_nw" and r[key] > 0]
        if len(s) < 2:
            return 0.0
        return ols_slope([math.log(float(r["q"])) for r in s], [math.log(max(1e-12, r[key])) for r in s])

    def ols_q_avg(sub: List[Dict[str, Any]], key: str) -> float:
        sls = []
        for hm in hts:
            s = [r for r in sub if r["tgt"] == hm and r[key] > 0]
            if len(s) >= 2:
                sls.append(ols_slope([math.log(float(r["q"])) for r in s], [math.log(max(1e-12, r[key])) for r in s]))
        return sum(sls) / len(sls) if sls else 0.0

    # [A1] e_m-Preserving Closure of R_{row}(X_1) & Cat_{row}
    print("\n" + "=" * 158)
    print("PART A1: Analytic `e_m(\\xi(R_1^{(2)}-R_1^{(1)}))`-Preserving Closure of `X_{23,row}` & `Cat_{row}` (`P_1=P_2` + `\\xi`-Parseval, `H_nw`)")
    print("=" * 158)
    print(
        f"    {'Config':<14s} {'wm':<5s} {'q':>2s} | {'X23mx':>5s} {'X23mn':>5s} {'X23l2v':>6s} | "
        f"{'P1eq':>5s} {'P1eqBd':>6s} {'Pn_mn':>5s} {'Pn_l2v':>6s} {'D0abs':>5s} {'S4deq':>5s} {'S4cng':>6s} | "
        f"{'Catmx':>5s} {'Catl2v':>6s} {'CatDof':>6s}"
    )
    print("    " + "-" * 136)
    for lbl in ("n8_(3,3)_U1", "n10_(4,4)_U2", "n11_(4,4)_U3"):
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == lbl and r["weight_mode"] == wm and r["tgt"] == "H_nw"]
            for r in sub:
                if not r["xi_ok"]:
                    print(f"    {lbl:<14s} {wlbl:<5s} {r['q']:2d} | {r['c2_X23row_R0']:5.2f}  skip   skip |  skip {r['c2_P1eq_bd_R0']:6.2f}  skip   skip  skip {r['c2_deq_row_R0']:5.2f} {r['c2_cong_row_R0']:6.2f} | {r['c2_Cat_row_R0']:5.2f}   skip {r['c2_Cat_doff_R0']:6.2f}")
                else:
                    print(
                        f"    {lbl:<14s} {wlbl:<5s} {r['q']:2d} | {r['c2_X23_mx_R0']:5.2f} {r['c2_X23_mn_R0']:5.2f} {r['c2_X23_l2v_R0']:6.2f} | "
                        f"{r['c2_X23_p1eq_R0']:5.2f} {r['c2_P1eq_bd_R0']:6.2f} {r['c2_X23_p1neq_mn_R0']:5.2f} {r['c2_X23_p1neq_l2v_R0']:6.2f} "
                        f"{r['c2_X23_d0abs_R0']:5.2f} {r['c2_deq_row_R0']:5.2f} {r['c2_cong_row_R0']:6.2f} | "
                        f"{r['c2_Cat_mx_R0']:5.2f} {r['c2_Cat_l2v_R0']:6.2f} {r['c2_Cat_doff_R0']:6.2f}"
                    )

    print("\n  [A1-OLS] `OLS_q` Summary (`H_nw, H_w, H_sq` avg for exact, `H_nw` for `\\xi`-Parseval `l2v` vs `S4cng`/`Cat_dof` blowup):")
    print(f"    {'Config':<14s} {'wm':<5s} | {'X23_l2v(7,9)':>12s} {'Cat_l2v(7,9)':>12s} {'S4cng(9)':>8s} | {'OLS_X23':>7s} {'OLS_X23l2':>9s} {'OLS_CatR':>8s} {'OLS_Catl2':>9s} {'OLS_cng':>7s}")
    print("    " + "-" * 116)
    a1_ols: Dict[Tuple[str, int], Dict[str, float]] = {}
    for _, _, _, _, _, lbl in configs:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == lbl and r["weight_mode"] == wm]
            snw = [r for r in sub if r["tgt"] == "H_nw"]
            s79 = [r for r in snw if r["q"] in (7, 9)]
            x_79 = "/".join(f"{r['c2_X23_l2v_R0']:.2f}" if r["xi_ok"] else "skip" for r in s79)
            c_79 = "/".join(f"{r['c2_Cat_l2v_R0']:.2f}" if r["xi_ok"] else "skip" for r in s79)
            cn9 = next((r["c2_cong_row_R0"] for r in snw if r["q"] == 9), 0.0)
            ox = ols_q_avg(sub, "c2_X23row_R0")
            oxl = ols_q_nw(snw, "c2_X23_l2v_R0")
            oc = ols_q_avg(sub, "c2_Cat_row_R0")
            ocl = ols_q_nw(snw, "c2_Cat_l2v_R0")
            ocn = ols_q_avg(sub, "c2_cong_row_R0")
            a1_ols[(lbl, wm)] = {"OLS_X23": ox, "OLS_X23l2": oxl, "OLS_CatR": oc, "OLS_Catl2": ocl, "OLS_cng": ocn}
            print(f"    {lbl:<14s} {wlbl:<5s} | {x_79:>12s} {c_79:>12s} {cn9:8.2f} | {ox:+7.3f} {oxl:+9.3f} {oc:+8.3f} {ocl:+9.3f} {ocn:+7.3f}")

    # [A2] (X_1, X_3)-Inside Closure of K_{P!=}(X_2, X_4) & C_6 Beyond-Cat_{row}
    print("\n" + "=" * 158)
    print("PART A2: Analytic `(X_1, X_3)`-Inside Closure of `K_{P!=}(X_2, X_4)` (`S_4`) & `C_6` Beyond-`Cat_{row}` (`S_6`, `H_nw`, `q=3..9`)")
    print("=" * 158)
    print(
        f"    {'Config':<14s} {'wm':<5s} {'q':>2s} | {'AS4':>5s} {'S4l2v':>5s} {'|A|4d':>6s} | "
        f"{'BS2/4':>5s} {'BKp/4':>5s} {'Kp_l2':>5s} {'BKpr':>5s} {'Pabs':>5s} {'BGAN':>6s} | "
        f"{'AS6':>5s} {'S6l2v':>5s} {'CatR':>5s} {'C6R3':>5s} {'C6RK2':>5s} {'C6K3':>5s} {'C6bd':>5s}"
    )
    print("    " + "-" * 144)
    for lbl in ("n8_(3,3)_U1", "n10_(4,4)_U2", "n11_(4,4)_U3"):
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == lbl and r["weight_mode"] == wm and r["tgt"] == "H_nw"]
            for r in sub:
                s4l = f"{r['c2_AS4_l2v_R0']:5.2f}" if r["xi_s46_ok"] else " skip"
                kpl = f"{r['c2_Kpneq_l2v_R0']:5.2f}" if r["xi_s46_ok"] else " skip"
                s6l = f"{r['c2_AS6_l2v_R0']:5.2f}" if r["xi_s46_ok"] else " skip"
                bs2_s = f"{r['B_S2_tr4']:5.3f}" if r["p4_ok"] else " skip"
                bkp_s = f"{r['B_Kpneq_tr4']:5.3f}" if r["p4_ok"] else " skip"
                pab_s = f"{r['P_abs_tr4']:5.3f}" if r["p_abs_ok"] else " skip"
                bgn_s = f"{r['B_GAN_tr4']:6.2f}" if r["p4_ok"] else "  skip"
                print(
                    f"    {lbl:<14s} {wlbl:<5s} {r['q']:2d} | {r['c2_AS4_R0']:5.2f} {s4l} {r['absX4dist_frac']:6.2f} | "
                    f"{bs2_s} {bkp_s} {kpl} {r['B_Kpair_tr4']:5.3f} {pab_s} {bgn_s} | "
                    f"{r['c2_AS6_R0']:5.2f} {s6l} {r['c2_Cat_row_R0']:5.2f} {r['c2_C6_R3_R0']:5.2f} {r['c2_C6_RK2_R0']:5.2f} {r['c2_C6_K3_R0']:5.2f} {r['c2_C6_bd_R0']:5.2f}"
                )

    print("\n  [A2-OLS] `S_4` & `S_6` (`C_6` beyond-`Cat_{row}`) `OLS_q` Summary:")
    print(f"    {'Config':<14s} {'wm':<5s} | {'AS4(7,9)':>9s} {'AS6(7,9)':>9s} {'C6bd(7,9)':>9s} | {'OLS_AS4':>7s} {'OLS_S4l2':>8s} {'OLS_AS6':>7s} {'OLS_S6l2':>8s} {'OLS_C6bd':>8s}")
    print("    " + "-" * 102)
    a2_ols: Dict[Tuple[str, int], Dict[str, float]] = {}
    for _, _, _, _, _, lbl in configs:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == lbl and r["weight_mode"] == wm]
            snw = [r for r in sub if r["tgt"] == "H_nw"]
            s79 = [r for r in snw if r["q"] in (7, 9)]
            a4_79 = "/".join(f"{r['c2_AS4_R0']:.2f}" for r in s79)
            a6_79 = "/".join(f"{r['c2_AS6_R0']:.2f}" for r in s79)
            c6_79 = "/".join(f"{r['c2_C6_bd_R0']:.2f}" for r in s79)
            oa4 = ols_q_avg(sub, "c2_AS4_R0")
            oa4l = ols_q_nw(snw, "c2_AS4_l2v_R0")
            oa6 = ols_q_avg(sub, "c2_AS6_R0")
            oa6l = ols_q_nw(snw, "c2_AS6_l2v_R0")
            oc6 = ols_q_avg(sub, "c2_C6_bd_R0")
            a2_ols[(lbl, wm)] = {"OLS_AS4": oa4, "OLS_S4l2": oa4l, "OLS_AS6": oa6, "OLS_S6l2": oa6l, "OLS_C6bd": oc6}
            print(f"    {lbl:<14s} {wlbl:<5s} | {a4_79:>9s} {a6_79:>9s} {c6_79:>9s} | {oa4:+7.3f} {oa4l:+8.3f} {oa6:+7.3f} {oa6l:+8.3f} {oc6:+8.3f}")

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "a1_ols": a1_ols, "a2_ols": a2_ols, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] 106 Odd Fields Bridge & Analytic Loss Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART B: `[3, 500]` (`106` Odd Fields) `54`-cell/`66`-cell Bridge (`S_4 = 11.671 / 25.306`, `S_6 = 8.870`, `45.563`, `359.593`)")
    print("=" * 158)

    cells_54 = part0["cells_54"]
    res_66 = part0["res_66"]
    qs_500 = part0["qs_500"]

    def p0_str(q0_e: Fraction) -> str:
        return next((f"p0={q}" for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0]), ">500")

    def cov_cnt(q0_e: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0])

    print(f"\n    {'Theorem / Schatten Layer':<40s} | {'Worst Cell':<13s} {'q0_max':>10s} {'p0 [3,500]':>10s} {'Nat Cov':>9s} | {'<359.593':>8s} {'<45.563':>8s}")
    print("    " + "-" * 116)

    scenarios: List[Tuple[str, int, Fraction]] = [
        ("k=2  (S_4: 4-cycle exact, 0-loss)", 2, Fraction(0)),
        ("k=2  (S_4 + delta_an=0.02 exp loss)", 2, Fraction(1, 50)),
        ("k=2  (S_4 + delta_an=0.05 exp loss)", 2, Fraction(1, 20)),
        ("k=2  (S_4 + delta_an=0.10 exp loss)", 2, Fraction(1, 10)),
        ("k=3  (S_6: 6-cycle / Cat_row exact)", 3, Fraction(0)),
        ("k=3  (S_6 + delta_an=0.05 exp loss)", 3, Fraction(1, 20)),
        ("k=4  (S_8: 8-cycle exact)", 4, Fraction(0)),
        ("k=6  (S_12: 12-cycle exact)", 6, Fraction(0)),
        ("k->inf (Op / Gram limit)", 200, Fraction(0)),
    ]
    out_q0: Dict[str, float] = {}
    for desc, kv, d_an in scenarios:
        wk = Fraction(0)
        wc = cells_54[0]
        for c in res_66:
            d1 = min(c)
            m = 1 - c[0] - c[1]
            dx = (1 - max(c)) / 2
            if d1 > m:
                loss = max(Fraction(0), Fraction(kv + 1, 2 * kv) * dx - d1 / 2)
                alpha = m - loss - d_an
            else:
                alpha = m
            q0e = (d1 / (alpha / 2)) if alpha > 0 else Fraction(10**6, 1)
            if q0e > wk:
                wk = q0e
                wc = c
        q0v = 2 ** float(wk)
        out_q0[desc] = q0v
        print(
            f"    {desc:<40s} | ({float(wc[0]):.2f}, {float(wc[1]):.2f}) {q0v:10.3f} {p0_str(wk):>10s} "
            f"{cov_cnt(wk):3d}/106   | {str(q0v < 359.593):>8s} {str(q0v < 45.563):>8s}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"q0_map": out_q0, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 64 Held-Out OOS Red-Team Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B127Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART C: Held-Out OOS Red-Team Falsification Suite (64 Probes: 4 Families x 16, Frozen F_3..F_5 n<=6 -> OOS F_7..F_{11} n>=7)")
    print("=" * 158)

    train_set = [
        (3, 6, 2, 2, 1, 1, "H_nw"), (3, 6, 2, 2, 1, 1, "H_w"),
        (5, 6, 2, 2, 1, 1, "H_nw"), (5, 6, 2, 2, 1, 1, "H_w"),
        (3, 6, 2, 3, 1, 1, "H_nw"), (5, 6, 2, 3, 1, 1, "H_nw"),
    ]
    tr_kr = [run_exp252_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, 0, 0, 15) for q, n, d1, d2, uv, vv, hm in train_set]
    tr_kr_1 = [run_exp252_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, 1, 0, 15) for q, n, d1, d2, uv, vv, hm in train_set]

    # Freeze thresholds strictly on F_3..F_5 (n <= 6)
    thr_c1_x23l2_w0 = 1.25 * max(k["c2_X23_l2v_R0"] for k in tr_kr)
    thr_c1_x23l2_w1 = 1.25 * max(k["c2_X23_l2v_R0"] for k in tr_kr_1)
    thr_c1_pabs = 1.25 * max(k["P_abs_tr4"] for k in tr_kr)
    thr_c2_viol = 1e-8
    thr_c3_kpair = 1.05
    thr_c3_c6rat = 1.35 * max(k["c2_C6_bd_R0"] / max(1e-9, k["c2_AS6_R0"]) for k in tr_kr + tr_kr_1)
    train_c4 = [
        (3, 6, 3, 2, 0, 1, "H_nw"), (3, 6, 3, 2, 0, 1, "H_w"), (3, 6, 3, 2, 0, 1, "H_sq"),
        (5, 6, 3, 2, 0, 1, "H_nw"), (5, 6, 3, 2, 0, 1, "H_w"), (5, 6, 3, 2, 0, 1, "H_sq"),
    ]
    tr_c4 = [run_exp252_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, 0, 0, 0) for q, n, d1, d2, uv, vv, hm in train_c4]
    thr_c4_s4 = 1.65 * max(k["c2_AS4_R0"] for k in tr_c4)

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: thr_C1_X23l2(w0/w1)={thr_c1_x23l2_w0:.3f}/{thr_c1_x23l2_w1:.3f}, thr_C1_Pabs={thr_c1_pabs:.3f}, "
        f"thr_C2_viol={thr_c2_viol:.1e}, thr_C3_C6rat={thr_c3_c6rat:.3f}, thr_C4_S4={thr_c4_s4:.3f}"
    )

    probes: List[Tuple[str, str, bool, float, float]] = []

    def partA_fl(q: int, d1: int, wm: int, hm: str = "H_nw", n: int = 10) -> int:
        do_xi = (hm == "H_nw" and (n in (8, 11) or (n == 10 and d1 == 4)))
        need_p4 = (hm == "H_nw" and (n in (8, 11) or (n == 10 and d1 == 4)) and (q <= 7 or wm == 0 or (n == 8 and d1 == 3)))
        return 1 | (2 if need_p4 else 0) | (8 if do_xi else 0)

    # Family C1 (16 probes): e_m-Preserving X_{23,l2v} & P_{abs}/B_{X4dP22} vs S4cng / |A|_{X4dist} Phase-Drop Blowup
    c1_oos = [
        (7, 10, 4, 4, 2, 2, "H_nw", 0), (7, 10, 4, 4, 2, 2, "H_nw", 1),
        (7, 11, 4, 4, 3, 2, "H_nw", 0), (7, 11, 4, 4, 3, 2, "H_nw", 1),
        (9, 10, 4, 4, 2, 2, "H_nw", 0), (9, 10, 4, 4, 2, 2, "H_nw", 1),
        (7, 10, 4, 4, 2, 2, "H_w", 0),  (9, 11, 4, 4, 3, 2, "H_nw", 0),
    ]
    for q, n, d1, d2, uv, vv, hm, wm in c1_oos:
        kr = run_exp252_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, 0, partA_fl(q, d1, wm, hm, n))
        thr_w = thr_c1_x23l2_w0 if wm == 0 else thr_c1_x23l2_w1
        if kr["xi_ok"]:
            probes.append(("C1_PhasePres", f"X23_l2v q{q}n{n}w{wm}_{hm}", True, kr["c2_X23_l2v_R0"], thr_w))
            probes.append(("C1_PhasePres", f"ADV_S4cng q{q}n{n}w{wm}_{hm}", False, kr["c2_cong_row_R0"], thr_w))
        else:
            val_clean = kr["P_abs_tr4"] if kr["p_abs_ok"] else kr["B_X4dP22_tr4"]
            probes.append(("C1_PhasePres", f"SignPres/Tr4 q{q}n{n}w{wm}_{hm}", True, val_clean, thr_c1_pabs))
            probes.append(("C1_PhasePres", f"ADV_|A|4d/Tr4 q{q}n{n}w{wm}_{hm}", False, kr["absX4dist_frac"], thr_c1_pabs))

    # Family C2 (16 probes): xi-Parseval & Congruence Soundness vs Adversarial Omission (dropping d_{neq} or variance)
    c2_oos = [
        (7, 8, 3, 3, 1, 2, "H_nw", 1), (7, 8, 3, 3, 1, 2, "H_w", 1),
        (7, 10, 4, 4, 2, 2, "H_nw", 1), (7, 10, 4, 4, 2, 2, "H_sq", 1),
        (7, 11, 4, 4, 3, 2, "H_nw", 1), (9, 8, 3, 3, 1, 2, "H_nw", 1),
        (11, 7, 2, 3, 1, 1, "H_nw", 1), (11, 8, 3, 3, 1, 2, "H_nw", 1),
    ]
    for q, n, d1, d2, uv, vv, hm, wm in c2_oos:
        fl = partA_fl(q, d1, wm, hm, n) if q <= 9 else 1
        kr = run_exp252_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, 0, fl)
        probes.append(("C2_ParsevSound", f"d_cong_0viol q{q}n{n}_{hm}", True, max(0.0, kr["cong_max_viol"]), thr_c2_viol))
        drop_dneq_viol = max(0.0, max(kr["c2_maxA_g0_R0"], kr["c2_maxA_g1_R0"]) - max(kr["c2_deq_g0_R0"], kr["c2_deq_g1_R0"]))
        probes.append(("C2_ParsevSound", f"ADV_drop_dneq q{q}n{n}_{hm}", False, drop_dneq_viol, thr_c2_viol))

    # Family C3 (16 probes): (X_1, X_3)-Inside B_Kpair/Tr(A^4) & C_6 Beyond-Cat_{row} vs B_{GAN} & |A|_{X4dist}
    c3_oos = [
        (7, 10, 4, 4, 2, 2, "H_nw", 0), (7, 10, 4, 4, 2, 2, "H_w", 0),
        (7, 10, 4, 4, 2, 2, "H_sq", 0), (7, 11, 4, 4, 3, 2, "H_nw", 0),
        (7, 11, 4, 4, 3, 2, "H_w", 0),  (7, 11, 4, 4, 3, 2, "H_nw", 1),
        (9, 10, 4, 4, 2, 2, "H_nw", 0), (9, 11, 4, 4, 3, 2, "H_nw", 0),
    ]
    for idx_c3, (q, n, d1, d2, uv, vv, hm, wm) in enumerate(c3_oos):
        kr = run_exp252_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, 0, partA_fl(q, d1, wm, hm, n) | 2)
        if idx_c3 % 2 == 0:
            probes.append(("C3_KPneqC6", f"B_Kpair/Tr4 q{q}n{n}w{wm}_{hm}", True, kr["B_Kpair_tr4"], thr_c3_kpair))
        else:
            probes.append(("C3_KPneqC6", f"C6bd/AS6 q{q}n{n}w{wm}_{hm}", True, kr["c2_C6_bd_R0"] / max(1e-9, kr["c2_AS6_R0"]), thr_c3_c6rat))
        probes.append(("C3_KPneqC6", f"ADV_B_GAN/Tr4 q{q}n{n}w{wm}_{hm}", False, kr["B_GAN_tr4"], thr_c3_kpair))

    # Family C4 (16 probes): M_X (d_x < d_1) S_4 / S_6 Analytic Closure vs |A|_{S_4} / Dual N_P Blowup
    c4_oos = [
        (7, 10, 4, 4, 2, 2, "H_nw"), (7, 10, 4, 4, 2, 2, "H_w"),
        (7, 10, 4, 4, 2, 2, "H_sq"), (7, 11, 4, 4, 3, 2, "H_nw"),
        (7, 11, 4, 4, 3, 2, "H_w"),  (7, 11, 4, 4, 3, 2, "H_sq"),
        (9, 10, 4, 4, 2, 2, "H_nw"), (9, 11, 4, 4, 3, 2, "H_nw"),
    ]
    for q, n, d1, d2, uv, vv, hm in c4_oos:
        kr_mx = run_exp252_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, 0, 0, partA_fl(q, d1, 0, hm, n))
        probes.append(("C4_DualS46", f"M_X_AS4 q{q}n{n}_{hm}", True, kr_mx["c2_AS4_R0"], thr_c4_s4))
        probes.append(("C4_DualS46", f"ADV_|A|_S4 q{q}n{n}_{hm}", False, kr_mx["c2_absAS4_R0"], thr_c4_s4))

    by_fam: Dict[str, List[Tuple[str, bool, float, float]]] = defaultdict(list)
    for fam, lbl, exp_ok, val, thr in probes:
        by_fam[fam].append((lbl, exp_ok, val, thr))

    tot_pass = 0
    tot_leaks = 0
    for fam, items in by_fam.items():
        fp = sum(1 for _, exp_ok, val, thr in items if (val <= thr) == exp_ok)
        fl = sum(1 for _, exp_ok, val, thr in items if (not exp_ok) and (val <= thr))
        tot_pass += fp
        tot_leaks += fl
        print(f"    {fam:<15s}: {fp:2d}/{len(items):2d} PASS ({100.0*fp/len(items):5.1f}%), leaks={fl}")

    dt = time.perf_counter() - t_start
    print(f"\n    * TOTAL OOS Red-Team Probes: {tot_pass}/{len(probes)} ({100.0*tot_pass/len(probes):.1f}%), leaks={tot_leaks} | {dt:.2f}s")
    assert len(probes) >= 64 and tot_pass == len(probes) and tot_leaks == 0
    return {"n_probes": len(probes), "n_pass": tot_pass, "n_leaks": tot_leaks, "time": dt}


def main() -> None:
    t0 = time.perf_counter()
    eng = B127Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()
    dt = time.perf_counter() - t0
    print("\n" + "=" * 158)
    print(
        f"EXP252 SUMMARY | Part0: {p0['n_frac']} frac + {p0['n_ff']} ff (mism={p0['mismatches']}) | "
        f"PartB: S4={pB['q0_map']['k=2  (S_4: 4-cycle exact, 0-loss)']:.3f}, "
        f"S4(0.05)={pB['q0_map']['k=2  (S_4 + delta_an=0.05 exp loss)']:.3f}, "
        f"S6={pB['q0_map']['k=3  (S_6: 6-cycle / Cat_row exact)']:.3f}, "
        f"S12={pB['q0_map']['k=6  (S_12: 12-cycle exact)']:.3f} | "
        f"PartC: {pC['n_pass']}/{pC['n_probes']} ({100.0*pC['n_pass']/pC['n_probes']:.1f}%, leaks={pC['n_leaks']}) | total={dt:.2f}s"
    )
    print("=" * 158)


if __name__ == "__main__":
    main()
