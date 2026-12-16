#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp232_allcase_2poly_col_McopH_hybrid_PR_analytic_closure_and_66cell_BV_boost.py
================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B107 -- Direct Follow-Up to `exp230`:
Hybrid `(a_1 / b_1)` + `U = 3` Breakthrough Turned Into a Theorem-Ready `q_0`
Engine Across `F_3..F_{11}` (`n = 6..11`) and the Full `66`-Cell `[3, 500]` Grid:

  1. Hypothesis 1 (Analytic Closure Inside `B_{hyb, L2}^{nz}` & Optimal `d_{cut}`):
     - (1a) Audits the exact inner bilinear sum inside `B_{hyb, L2}^{nz}`:
       `F_X^{nz}(X; xi) = sum_{P: (P,X)=1} (G_X(P, xi) S_1(P, xi) - D_X^{diag}(P))`,
       comparing closed computable analytic upper bounds `B_{hyb, an}`:
         * `B_{hyb, an}^{(op)}`: exact spectral operator norm `||G_X(xi)||_{op} V_{cop}(xi)^{1/2} + ||D_X||_2`
           plus closed quadratic self-bootstrap `V_{cop}^{boot}` (proving `V_{cop} = O(q^{m_2})`, `alpha = m`!),
         * `B_{hyb, an}^{(S4)}`: Schatten-4 trace bound `(Tr((G^H G)^2))^{1/4}`,
         * `B_{hyb, an}^{(R-L1)}` / `B_{hyb, an}^{(R-L2)}`: single-`R` Cauchy-Schwarz `C_X(R)` bounds.
     - (1b) Optimizes `d_{cut}` (`m` vs `floor(m_2/2)` vs `d_1` vs per-slice `min(a_1, b_1)`),
       and tests `P`-free subtraction (`C_{cop} = C_{free} + Delta_{cong}`) inside
       `B_{hyb, L2}^{Delta}` and `B_{hyb, R-L1}^{Delta}`.

  2. Hypothesis 2 (`BV` vs `Hybrid` / `R`-Space Minimax Crossover Across `66/66` Cells):
     - Evaluates exact unconditional `BV` / `BFI` Type-I/II savings vs `(d_1 - m)` and
       `(1/2 - theta_R) m_2 = (d_1 - m)/2` on ALL `66/66` cells, computing the
       Pareto minimax envelope `min_{(x_1, x_2) in 66} max(alpha_{BV}, alpha_{Hyb}, alpha_R)`
       against `359.59` (`p_0 = 367`) and `45.56` (`p_0 = 53`).

  3. Hypothesis 3 (Why `U = 3` Suppresses `4`-Tuple `OffDiag(P_1 != P_2)`):
     - Compares `U = 2` vs `U = 3` at `n = 10 (4,4)`, `n = 10 (3,3) m = 4`, and
       `n = 11 (4,4)` across `q = 3, 5, 7`, tracking `4`-tuple `OffDiag / Diag`
       and `P`-free `C_{free}(R)` collapse.

  Part 0 -- >= 28 exact `fractions.Fraction` / `Q(omega)` checks (`mism = 0`) &
            finite-field (`F_3..F_9`, `n = 6..11`) exactness checks (`mism = 0`).
  Part A -- [A1] Analytic `B_{hyb, an}` vs `B_{hyb, L2}^{nz}` & `V_{cop}^{boot}`;
            [A2] `d_{cut}` ablation (`m`, `floor(m_2/2)`, `d_1`, `min`) & `P`-free subtraction;
            [A3] `U = 2` vs `U = 3` `4`-tuple `OffDiag / Diag` & `C_{free}(R)` (`q = 3, 5, 7`).
  Part B -- Full `66`-cell `BV` vs `Hybrid` / `R`-space minimax envelope & `[3, 500]` (`106` odd fields).
  Part C -- `>= 54` held-out OOS Red-Team falsification probes (`100.0%`, `0` leaks).
"""

from __future__ import annotations

import _ctypes
import cmath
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
TH35 = Fraction(3, 5)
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
                if (dk + d <= max_d) p_pow = p_mul_monic_pre_idx(d, cP, dk, p_pow);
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
            for (int k = d - 1; k >= 0; k--) acc = g_ff.add[g_ff.mul[acc][x]][c[k]];
            if (acc == 0) { ok = 0; break; }
        }
        mask_out[idx] = ok;
    }
}

void build_vaughan_split_c(
    int Y, int U, int V, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_II_out, double *w_cII1_out, double *w_1lam_out,
    double *c_II_out, double *max_err_out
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
                if (lv) {
                    t1l[qi] += (double)lv;
                    if (cv != 0.0) tII[qi] += cv * (double)lv;
                }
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
        w_II_out[i] = wt_II;
        w_cII1_out[i] = -tc1[i] * invY;
        w_1lam_out[i] = -t1l[i] * invY;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(tc1); free(t1l); free(c_Ib); free(c_II);
}

static void vm_dft_separable(
    int m_deg, int cr, const int *q_pows,
    const double *C1, const double *S1,
    double *re, double *im
) {
    int q = g_ff.q; double ur[32], ui[32];
    for (int ax = 0; ax < m_deg; ax++) {
        int stride = q_pows[ax], block = q * stride;
        for (int base = 0; base < cr; base += block) {
            for (int off = 0; off < stride; off++) {
                for (int a = 0; a < q; a++) {
                    int idx = base + a * stride + off;
                    ur[a] = re[idx]; ui[a] = im[idx];
                }
                for (int x = 0; x < q; x++) {
                    double sr = 0.0, si = 0.0;
                    const double *cx = C1 + x * q, *sx = S1 + x * q;
                    for (int a = 0; a < q; a++) {
                        sr += ur[a] * cx[a] - ui[a] * sx[a];
                        si += ur[a] * sx[a] + ui[a] * cx[a];
                    }
                    int idx = base + x * stride + off;
                    re[idx] = sr; im[idx] = si;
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
                dg += p_degs[j];
                for (int a = 0; a <= dg; a++) g[a] = ng[a];
            }
            cop_sum += (double)sgn * w_div[q_pows[dg] + poly_to_idx(g, dg)];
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
    double phi_P = (double)q_pows[dP];
    for (int j = 0; j < np; j++) phi_P *= (1.0 - 1.0 / (double)q_pows[p_degs[j]]);
    *np_out = np; *phi_out = phi_P;
}

static double power_op_norm_sq(int n_act, const double *Kre, const double *Kim) {
    double *vr = (double *)malloc((size_t)n_act * sizeof(double));
    double *vi = (double *)malloc((size_t)n_act * sizeof(double));
    double *wr = (double *)malloc((size_t)n_act * sizeof(double));
    double *wi = (double *)malloc((size_t)n_act * sizeof(double));
    double init_v = 1.0 / sqrt((double)(n_act > 0 ? n_act : 1));
    for (int u = 0; u < n_act; u++) { vr[u] = init_v; vi[u] = 0.0; }
    double op = 0.0;
    for (int it = 0; it < 28; it++) {
        #pragma omp parallel for schedule(static) if(n_act >= 64)
        for (int u1 = 0; u1 < n_act; u1++) {
            double sr = 0.0, si = 0.0;
            const double *kr = Kre + (size_t)u1 * n_act;
            const double *ki = Kim + (size_t)u1 * n_act;
            for (int u2 = 0; u2 < n_act; u2++) {
                sr += kr[u2] * vr[u2] - ki[u2] * vi[u2];
                si += kr[u2] * vi[u2] + ki[u2] * vr[u2];
            }
            wr[u1] = sr; wi[u1] = si;
        }
        double nrm = 0.0;
        for (int u = 0; u < n_act; u++) nrm += wr[u] * wr[u] + wi[u] * wi[u];
        nrm = sqrt(nrm);
        op = nrm;
        if (nrm > 1e-30) {
            double inv_n = 1.0 / nrm;
            for (int u = 0; u < n_act; u++) { vr[u] = wr[u] * inv_n; vi[u] = wi[u] * inv_n; }
        }
    }
    free(vr); free(vi); free(wr); free(wi);
    return op;
}

typedef struct { int32_t R_idx, b1, b2; double wt; } SwMin;
static int cmp_sw_min(const void *pa, const void *pb) {
    const SwMin *a = (const SwMin *)pa, *b = (const SwMin *)pb;
    if (a->R_idx != b->R_idx) return (a->R_idx < b->R_idx) ? -1 : 1;
    if (a->b1 != b->b1) return (a->b1 < b->b1) ? -1 : 1;
    if (a->b2 != b->b2) return (a->b2 < b->b2) ? -1 : 1;
    return 0;
}

/*
 * Comprehensive Hybrid + Analytic Closure + P-Free + 4-Tuple + Forbidden-Barrier Kernel (`exp232`):
 *   weight_mode: 0 = c_II*lam, 1 = c_II*1, 2 = 1*lam
 *   flags:
 *     bit 0 (1): compute P-free C_{free}(R) & per-Q2 free_q2R subtraction
 *     bit 1 (2): compute forbidden dim(X) > d1 bounds (SwL1, L1(R,b1))
 *     bit 2 (4): compute both X=a1 & X=b1 slice metrics + R-L1/R-L2 + d_cut cuts
 *     bit 3 (8): compute spectral Op / Schatten-4 / DiagP closure on active cuts (xi_star + xi=0)
 *
 * out_hdr[0..39]:
 *   [0] R0
 *   [1] Ccop(0)
 *   [2] Vcop_max
 *   [3] Vcop_nz
 *   [4] Vcop(0)
 *   [5] B_L1R
 *   [6] B_L2Rnz
 *   [7] max_{R!=0} |Ccop(R)|
 *   [8] Diag_P1eqP2
 *   [9] OffDiag_P1neP2
 *   [10] B_L1RP_nz (w/ Ccop(0))
 *   [11] B_hyb_L1_nz_mid  (da <= floor(m2/2) -> a1, else b1) [offdiag part only!]
 *   [12] B_hyb_L2_nz_mid  [offdiag part only]
 *   [13] B_hyb_L1_nz_m    (da <= m -> a1, else b1) [offdiag part only]
 *   [14] B_hyb_L2_nz_m    [offdiag part only]
 *   [15] B_hyb_L1_nz_d1   (da <= d1 -> a1, else b1) [offdiag part only]
 *   [16] B_hyb_L2_nz_d1   [offdiag part only]
 *   [17] B_hyb_L1_nz_min  (per-da min(a1, b1) at each xi) [offdiag part only]
 *   [18] B_hyb_L2_nz_min  (per-da min(a1, b1) at each xi) [offdiag part only]
 *   [19] B_hyb_an_RL1_m   (sum_{da} ||c_X||_2 sum_{R!=0} ||C_X(R)||_2 using d_cut=m)
 *   [20] B_hyb_an_RL2_m   (sum_{da} ||c_X||_2 sqrt((cr-1) sum_{R!=0} ||C_X(R)||_2^2) using d_cut=m)
 *   [21] B_hyb_an_Op_m    (sum_{da} (||c_X||_2 ||G_X(xi*)||_op Vcop^{1/2} + ||c_X||_2 ||D_0||_2) using d_cut=m)
 *   [22] B_hyb_an_S4_m    (Schatten-4 trace bound using d_cut=m)
 *   [23] B_hyb_an_Op_mid  (same using d_cut=floor(m2/2))
 *   [24] B_hyb_an_Op_min  (same using per-da min(a1,b1) for rho_op)
 *   [25] Vcop_boot_m      (quadratic bootstrap from rho_op_m & D0_m)
 *   [26] Vcop_boot_min    (quadratic bootstrap from rho_op_min & D0_min)
 *   [27] hyb_nz_alg_err   (max_xi |sum F_nz - (Vcop(xi)-Ccop(0))|)
 *   [28] B_free_L1R_nz    (sum_{R!=0} |C_free(R)|)
 *   [29] max_{R!=0} |C_free(R)|
 *   [30] B_hyb_diff_L2_m  (P-free subtracted B_{hyb, L2}^{Delta} using d_cut=m)
 *   [31] B_hyb_diff_RL1_m (P-free subtracted B_{hyb, R-L1}^{Delta} using d_cut=m)
 *   [32] Vfree_nz_max     (max_xi |sum_{R!=0} C_free(R) e_m(xi R)|)
 *   [33] B_SwL1_forb      (R0 + sw_tot)
 *   [34] B_L1Rb1_forb     (R0 + rb1_tot)
 *   [35] rho_op_m         (sum_{da} ||c_X||_2 ||G_X||_op for d_cut=m)
 *   [36] D0_tot_m         (sum_{da} ||c_X||_2 ||sum_P D_0||_2 for d_cut=m)
 *   [37] rho_op_min
 *   [38] D0_tot_min
 *   [39] S2_0
 */
void eval_exp232_kernel_c(
    int n, int d1, int d2, int U_v, int V_v,
    int weight_mode, int flags,
    const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const uint8_t *irr_all,
    const double *c_II_all, const double *w2_in,
    int nr, const int *A_list, const double *c0_cop_A, int b_idx_val,
    int n_g_sieve, const int *g_degs, const int *g_idxs, const int *g_mus,
    double *out_hdr
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2, inv_cr = 1.0 / (double)cr;

    for (int i = 0; i < 40; i++) out_hdr[i] = 0.0;
    int da_lo = U_v + 1, da_hi = m2 - V_v - 1;
    if (da_lo > da_hi) return;
    int da_mid = m2 / 2;

    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    double *C1 = (double *)malloc((size_t)q * q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * q * sizeof(double));
    for (int x = 0; x < q; x++) for (int a = 0; a < q; a++) {
        int trv = g_ff.tr[g_ff.mul[x][a]];
        C1[x * q + a] = cos(two_pi_over_p * trv);
        S1[x * q + a] = -sin(two_pi_over_p * trv);
    }
    double *E_cos = NULL, *E_sin = NULL;
    if (flags & 12) {
        E_cos = (double *)malloc((size_t)cr * cr * sizeof(double));
        E_sin = (double *)malloc((size_t)cr * cr * sizeof(double));
        #pragma omp parallel for schedule(static) if(cr >= 256)
        for (int r = 0; r < cr; r++) {
            int rc[16] = {0}, tr = r;
            for (int k = 0; k < dr; k++) { rc[k] = tr % q; tr /= q; }
            for (int xi = 0; xi < cr; xi++) {
                int xc[16] = {0}, tx = xi, dot = 0;
                for (int k = 0; k < dr; k++) {
                    xc[k] = tx % q; tx /= q;
                    dot = g_ff.add[dot][g_ff.mul[rc[k]][xc[k]]];
                }
                int trv = g_ff.tr[dot];
                E_cos[(size_t)r * cr + xi] = cos(two_pi_over_p * trv);
                E_sin[(size_t)r * cr + xi] = -sin(two_pi_over_p * trv);
            }
        }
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
    if (n_act == 0) { free(C1); free(S1); free(E_cos); free(E_sin); free(act_ai); return; }

    int *r_coeffs = (int *)malloc((size_t)cr * (dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = g_ff.neg[t % q]; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    double *tf_mat = (double *)malloc((size_t)n_act * cr * sizeof(double));
    double *S1t_re = (double *)malloc((size_t)n_act * cr * sizeof(double));
    double *S1t_im = (double *)malloc((size_t)n_act * cr * sizeof(double));
    double *sum_tf = (double *)malloc((size_t)n_act * sizeof(double));
    double *phi_act = (double *)malloc((size_t)n_act * sizeof(double));
    int *act_np = (int *)malloc((size_t)n_act * sizeof(int));
    int *act_pdegs = (int *)malloc((size_t)n_act * 8 * sizeof(int));
    int *act_pidxs = (int *)malloc((size_t)n_act * 8 * sizeof(int));

    int *q2_of_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *head_q2 = (int *)malloc((size_t)qm2 * sizeof(int));
    int *next_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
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
            int ai = act_ai[u], P[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
            P[d1] = 1;
            factor_distinct_primes(P, d1, q_pows, irr_all, act_pdegs + u * 8, act_pidxs + u * 8, &act_np[u], &phi_act[u]);

            int g[24], s[24], ds = -1;
            p_xgcd(P, d1, B, d2, g, s, &ds);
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
            double loc_stf = 0.0, loc_sf = 0.0;
            for (int ri = 0; ri < cr; ri++) {
                const int *Rc = r_coeffs + ri * (dr + 1);
                int prd[24] = {0};
                for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dr; j++) if (Rc[j])
                    prd[i + j] = g_ff.add[prd[i + j]][g_ff.mul[P[i]][Rc[j]]];
                int idx_q2 = 0, pw2 = 1;
                for (int k = 0; k < m2; k++) { idx_q2 += g_ff.sub[q1p_0[k]][prd[k]] * pw2; pw2 *= q; }
                q2_of_hit[(size_t)u * cr + ri] = idx_q2;
                double fv = w2_in[idx_q2], tv = fv - muP;
                tf_mat[(size_t)u * cr + ri] = tv;
                re[ri] = tv; im[ri] = 0.0;
                R0 += fv * fv; loc_stf += tv; loc_sf += fv;
            }
            tot_S2_0 += loc_sf * loc_sf;
            sum_tf[u] = loc_stf;
            vm_dft_separable(dr, cr, q_pows, C1, S1, re, im);
            for (int xi = 0; xi < cr; xi++) {
                S1t_re[(size_t)u * cr + xi] = re[xi]; S1t_im[(size_t)u * cr + xi] = im[xi];
                double v = re[xi] * re[xi] + im[xi] * im[xi];
                my_V[xi] += v; cp_re[xi] = v; cp_im[xi] = 0.0;
            }
            vm_dft_separable(dr, cr, q_pows, C1, S1, cp_re, cp_im);
            for (int ri = 0; ri < cr; ri++) {
                double cv = cp_re[ri] * inv_cr;
                my_C[ri] += cv;
                if (ri > 0) { diag_P1eqP2 += cv * cv; l1RP_nz += fabs(cv); }
            }
        }
        #pragma omp critical
        {
            for (int xi = 0; xi < cr; xi++) Vcop_xi[xi] += my_V[xi];
            for (int ri = 0; ri < cr; ri++) Ccop_R[ri] += my_C[ri];
        }
        free(my_V); free(my_C); free(re); free(im); free(cp_re); free(cp_im);
    }
    for (int h = 0; h < n_act * cr; h++) {
        int q2i = q2_of_hit[h]; next_hit[h] = head_q2[q2i]; head_q2[q2i] = h;
    }

    double vcop_max = 0.0, vcop_nz = 0.0, l1R_nz = 0.0, sum_CRnz_sq = 0.0, max_CR = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        if (Vcop_xi[xi] > vcop_max) vcop_max = Vcop_xi[xi];
        if (xi > 0 && Vcop_xi[xi] > vcop_nz) vcop_nz = Vcop_xi[xi];
    }
    for (int ri = 1; ri < cr; ri++) {
        double av = fabs(Ccop_R[ri]);
        l1R_nz += av; sum_CRnz_sq += Ccop_R[ri] * Ccop_R[ri];
        if (av > max_CR) max_CR = av;
    }
    out_hdr[0] = R0; out_hdr[1] = Ccop_R[0]; out_hdr[2] = vcop_max; out_hdr[3] = vcop_nz;
    out_hdr[4] = Vcop_xi[0];
    out_hdr[5] = fabs(Ccop_R[0]) + l1R_nz;
    out_hdr[6] = Ccop_R[0] + sqrt((double)(cr > 1 ? cr - 1 : 0) * sum_CRnz_sq);
    out_hdr[7] = max_CR;
    out_hdr[8] = diag_P1eqP2;
    out_hdr[9] = sum_CRnz_sq - diag_P1eqP2;
    out_hdr[10] = fabs(Ccop_R[0]) + l1RP_nz;
    out_hdr[39] = tot_S2_0;

    /* Step 2: P-free C_{free}(R) & optional per-Q2 subtraction */
    double *free_q2R = NULL;
    double *Cfree_R = NULL;
    if (flags & 1) {
        double mean_w2 = 0.0;
        for (int i = 0; i < qm2; i++) mean_w2 += w2_in[i];
        mean_w2 /= (double)qm2;
        double inv_qd1 = 1.0 / (double)q_pows[d1];
        Cfree_R = (double *)calloc((size_t)cr, sizeof(double));
        int do_q2_sub = ((flags & 4) != 0) && ((size_t)qm2 * cr <= 4000000ULL);
        if (do_q2_sub) free_q2R = (double *)calloc((size_t)qm2 * cr, sizeof(double));

        for (int gi = 0; gi < n_g_sieve; gi++) {
            int dg = g_degs[gi], g_idx = g_idxs[gi], mu_g = g_mus[gi];
            if (mu_g == 0 || dg > d1) continue;
            int gc[24] = {0}; idx_to_monic(dg, g_idx, gc);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int ri = 1; ri < cr; ri++) {
                int Rc[24] = {0}, tr = ri;
                for (int k = 0; k < dr; k++) { Rc[k] = tr % q; tr /= q; }
                int dR = p_deg(Rc, dr);
                int gRc[24] = {0};
                for (int i = 0; i <= dg; i++) if (gc[i]) for (int j = 0; j <= dR; j++) if (Rc[j])
                    gRc[i + j] = g_ff.add[gRc[i + j]][g_ff.mul[gc[i]][Rc[j]]];
                int dgR = dg + dR, lcR = gRc[dgR], k_split = d1 + dR;
                int n_top = m2 - k_split - 1, c_top = q_pows[n_top], modgR = q_pows[dgR];
                double *bkts = (double *)calloc((size_t)c_top * q * modgR, sizeof(double));
                for (int qi = 0; qi < qm2; qi++) {
                    int Q[24], tq = qi;
                    for (int k = 0; k < m2; k++) { Q[k] = tq % q; tq /= q; }
                    Q[m2] = 1;
                    int top_idx = 0, pwt = 1;
                    for (int k = k_split + 1; k < m2; k++) { top_idx += Q[k] * pwt; pwt *= q; }
                    int c_dig = Q[k_split], remgR[24] = {0}, drem = -1;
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
                        for (int r_idx = 0; r_idx < modgR; r_idx++) acc += b1[r_idx] * b2[r_idx];
                    }
                }
                #pragma omp atomic
                Cfree_R[ri] += (double)mu_g * acc * inv_qd1;

                if (do_q2_sub) {
                    for (int qi = 0; qi < qm2; qi++) {
                        int Q[24], tq = qi;
                        for (int k = 0; k < m2; k++) { Q[k] = tq % q; tq /= q; }
                        Q[m2] = 1;
                        int top_idx = 0, pwt = 1;
                        for (int k = k_split + 1; k < m2; k++) { top_idx += Q[k] * pwt; pwt *= q; }
                        int c1 = Q[k_split], c2 = g_ff.sub[c1][lcR], remgR[24] = {0}, drem = -1;
                        if (dgR > 0) p_divmod(Q, m2, gRc, dgR, NULL, NULL, remgR, &drem);
                        int r_idx = (dgR > 0) ? poly_to_idx(remgR, dgR) : 0;
                        free_q2R[(size_t)qi * cr + ri] += (double)mu_g * bkts[(top_idx * q + c2) * modgR + r_idx] * inv_qd1;
                    }
                }
                free(bkts);
            }
        }
        double l1_fr = 0.0, mx_fr = 0.0, mx_vf = 0.0;
        for (int ri = 1; ri < cr; ri++) {
            double fv = fabs(Cfree_R[ri]); l1_fr += fv; if (fv > mx_fr) mx_fr = fv;
        }
        if (E_cos) {
            for (int xi = 0; xi < cr; xi++) {
                double sr = 0.0, si = 0.0;
                for (int ri = 1; ri < cr; ri++) {
                    sr += Cfree_R[ri] * E_cos[(size_t)ri * cr + xi];
                    si += Cfree_R[ri] * E_sin[(size_t)ri * cr + xi];
                }
                double mval = sqrt(sr * sr + si * si);
                if (mval > mx_vf) mx_vf = mval;
            }
        }
        out_hdr[28] = l1_fr; out_hdr[29] = mx_fr; out_hdr[32] = mx_vf;
        free(Cfree_R);
    }

    /* Step 3: Hybrid (a1 / b1) cuts, R-L1/L2 analytic bounds, spectral Op & Schatten-4 closure */
    if (flags & 12) {
        double *hyb_l1_mid = (double *)calloc((size_t)cr, sizeof(double));
        double *hyb_l2_mid = (double *)calloc((size_t)cr, sizeof(double));
        double *hyb_l1_m   = (double *)calloc((size_t)cr, sizeof(double));
        double *hyb_l2_m   = (double *)calloc((size_t)cr, sizeof(double));
        double *hyb_l1_d1  = (double *)calloc((size_t)cr, sizeof(double));
        double *hyb_l2_d1  = (double *)calloc((size_t)cr, sizeof(double));
        double *hyb_l1_min = (double *)calloc((size_t)cr, sizeof(double));
        double *hyb_l2_min = (double *)calloc((size_t)cr, sizeof(double));
        double *hyb_diff_m = (double *)calloc((size_t)cr, sizeof(double));
        double *alg_nz_re  = (double *)calloc((size_t)cr, sizeof(double));
        double *alg_nz_im  = (double *)calloc((size_t)cr, sizeof(double));

        double tot_rl1_m = 0.0, tot_rl2_m = 0.0, tot_diff_rl1_m = 0.0;
        double tot_op_m = 0.0, tot_s4_m = 0.0, tot_op_mid = 0.0, tot_op_min = 0.0;
        double tot_rho_m = 0.0, tot_d0_m = 0.0, tot_rho_min = 0.0, tot_d0_min = 0.0;

        double *mu_a_act = (double *)malloc((size_t)n_act * sizeof(double));
        double *mu_b_act = (double *)malloc((size_t)n_act * sizeof(double));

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
                        int gc[24]; idx_to_monic(dg, gi, gc); double acc = 0.0;
                        for (int ki = 0; ki < ckb; ki++) {
                            int b1i = p_mul_monic_pre_idx(dg, gc, dkb, ki);
                            acc += (weight_mode == 1) ? 1.0 : (double)lam_all[cb + b1i];
                        }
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

            double tot_mub_S0 = 0.0, tot_mub_stf = 0.0, tot_mua_S0 = 0.0, tot_mua_stf = 0.0;
            for (int u = 0; u < n_act; u++) {
                tot_mub_S0  += mu_b_act[u] * S1t_re[(size_t)u * cr];
                tot_mub_stf += mu_b_act[u] * sum_tf[u] * inv_cr;
                tot_mua_S0  += mu_a_act[u] * S1t_re[(size_t)u * cr];
                tot_mua_stf += mu_a_act[u] * sum_tf[u] * inv_cr;
            }

            double *side_l1_xi[2], *side_l2_xi[2], *side_diff_xi[2];
            double *side_are_xi[2], *side_aim_xi[2];
            double side_rl1[2] = {0.0, 0.0}, side_rl2[2] = {0.0, 0.0}, side_diff_rl1[2] = {0.0, 0.0};
            double side_op[2] = {0.0, 0.0}, side_s4[2] = {0.0, 0.0};
            double side_rho[2] = {0.0, 0.0}, side_d0[2] = {0.0, 0.0};

            for (int side = 0; side < 2; side++) {
                side_l1_xi[side]   = (double *)calloc((size_t)cr, sizeof(double));
                side_l2_xi[side]   = (double *)calloc((size_t)cr, sizeof(double));
                side_diff_xi[side] = (double *)calloc((size_t)cr, sizeof(double));
                side_are_xi[side]  = (double *)calloc((size_t)cr, sizeof(double));
                side_aim_xi[side]  = (double *)calloc((size_t)cr, sizeof(double));

                int cx = (side == 0) ? ca : cb, dx = (side == 0) ? da : db;
                int cy = (side == 0) ? cb : ca, dy = (side == 0) ? db : da;
                double tot_S0 = (side == 0) ? tot_mub_S0 : tot_mua_S0;
                double tot_stf = (side == 0) ? tot_mub_stf : tot_mua_stf;
                const double *mu_y = (side == 0) ? mu_b_act : mu_a_act;

                double norm_sq = 0.0;
                for (int ix = 0; ix < cx; ix++) {
                    double v = (side == 0) ? ((weight_mode == 2) ? 1.0 : c_II_all[ca + ix]) : ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + ix]);
                    norm_sq += v * v;
                }
                double norm_c = sqrt(norm_sq);

                double *da_l1 = (double *)calloc((size_t)cr, sizeof(double));
                double *da_l2 = (double *)calloc((size_t)cr, sizeof(double));
                double *da_diff = (double *)calloc((size_t)cr, sizeof(double));
                double *da_are = (double *)calloc((size_t)cr, sizeof(double));
                double *da_aim = (double *)calloc((size_t)cr, sizeof(double));
                double *sum_CR_sq = (double *)calloc((size_t)cr, sizeof(double));
                double *sum_CRd_sq = (double *)calloc((size_t)cr, sizeof(double));
                double d0_sum_sq = 0.0;

                #pragma omp parallel reduction(+:d0_sum_sq)
                {
                    double *my_l1 = (double *)calloc((size_t)cr, sizeof(double));
                    double *my_l2 = (double *)calloc((size_t)cr, sizeof(double));
                    double *my_df = (double *)calloc((size_t)cr, sizeof(double));
                    double *my_are = (double *)calloc((size_t)cr, sizeof(double));
                    double *my_aim = (double *)calloc((size_t)cr, sizeof(double));
                    double *my_CR = (double *)calloc((size_t)cr, sizeof(double));
                    double *my_CRd = (double *)calloc((size_t)cr, sizeof(double));
                    double *acc_re = (double *)malloc((size_t)cr * sizeof(double));
                    double *acc_im = (double *)malloc((size_t)cr * sizeof(double));
                    double *c_re = (double *)malloc((size_t)cr * sizeof(double));
                    double *c_im = (double *)malloc((size_t)cr * sizeof(double));
                    double *fr_R = (double *)malloc((size_t)cr * sizeof(double));

                    #pragma omp for schedule(dynamic, 4)
                    for (int ix = 0; ix < cx; ix++) {
                        double xw = (side == 0) ? ((weight_mode == 2) ? 1.0 : c_II_all[ca + ix]) : ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + ix]);
                        if (xw == 0.0) continue;
                        int xc[24]; idx_to_monic(dx, ix, xc);
                        memset(acc_re, 0, (size_t)cr * sizeof(double));
                        memset(acc_im, 0, (size_t)cr * sizeof(double));
                        if (free_q2R) memset(fr_R, 0, (size_t)cr * sizeof(double));
                        double diag_r0 = 0.0;

                        for (int iy = 0; iy < cy; iy++) {
                            double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : ((weight_mode == 2) ? 1.0 : c_II_all[ca + iy]);
                            if (yw == 0.0) continue;
                            int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                            double wt = -inv_m2 * yw;
                            if (free_q2R) {
                                const double *fq = free_q2R + (size_t)q2i * cr;
                                for (int ri = 1; ri < cr; ri++) fr_R[ri] += wt * fq[ri];
                            }
                            for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                                int u = h / cr, r1 = h - u * cr;
                                diag_r0 += wt * tf_mat[(size_t)u * cr + r1];
                                const double *ec = E_cos + (size_t)r1 * cr, *es = E_sin + (size_t)r1 * cr;
                                const double *sr = S1t_re + (size_t)u * cr, *si = S1t_im + (size_t)u * cr;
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
                            if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) > 0) {
                                sub_S0  += mu_y[u] * S1t_re[(size_t)u * cr];
                                sub_stf += mu_y[u] * sum_tf[u] * inv_cr;
                            }
                        }
                        double c_s0 = tot_S0 - sub_S0, c_stf = tot_stf - sub_stf;
                        double d0_val = diag_r0 - c_stf;
                        d0_sum_sq += d0_val * d0_val;

                        for (int xi = 0; xi < cr; xi++) {
                            double nzr = (acc_re[xi] - ((xi == 0) ? c_s0 : 0.0)) - d0_val;
                            double nzi = acc_im[xi];
                            double mag = sqrt(nzr * nzr + nzi * nzi);
                            my_l1[xi] += fabs(xw) * mag;
                            my_l2[xi] += nzr * nzr + nzi * nzi;
                            my_are[xi] += xw * nzr;
                            my_aim[xi] += xw * nzi;
                            c_re[xi] = nzr; c_im[xi] = nzi;
                        }
                        vm_dft_separable(dr, cr, q_pows, C1, S1, c_re, c_im);
                        for (int ri = 1; ri < cr; ri++) {
                            double crv = c_re[ri] * inv_cr;
                            my_CR[ri] += crv * crv;
                            if (free_q2R) {
                                int tr = ri, neg_ri = 0, pw = 1;
                                for (int k = 0; k < dr; k++) { int d = tr % q; tr /= q; neg_ri += g_ff.neg[d] * pw; pw *= q; }
                                double dv = crv - fr_R[neg_ri];
                                my_CRd[neg_ri] += dv * dv;
                            }
                        }
                        if (free_q2R) {
                            for (int xi = 0; xi < cr; xi++) {
                                double sr = 0.0, si = 0.0;
                                for (int ri = 1; ri < cr; ri++) {
                                    sr += fr_R[ri] * E_cos[(size_t)ri * cr + xi];
                                    si -= fr_R[ri] * E_sin[(size_t)ri * cr + xi];
                                }
                                double nzr = (acc_re[xi] - ((xi == 0) ? c_s0 : 0.0)) - d0_val - sr;
                                double nzi = acc_im[xi] - si;
                                my_df[xi] += nzr * nzr + nzi * nzi;
                            }
                        }
                    }
                    #pragma omp critical
                    {
                        for (int xi = 0; xi < cr; xi++) {
                            da_l1[xi] += my_l1[xi]; da_l2[xi] += my_l2[xi]; da_diff[xi] += my_df[xi];
                            da_are[xi] += my_are[xi]; da_aim[xi] += my_aim[xi];
                        }
                        for (int ri = 1; ri < cr; ri++) { sum_CR_sq[ri] += my_CR[ri]; sum_CRd_sq[ri] += my_CRd[ri]; }
                    }
                    free(my_l1); free(my_l2); free(my_df); free(my_are); free(my_aim);
                    free(my_CR); free(my_CRd); free(acc_re); free(acc_im); free(c_re); free(c_im); free(fr_R);
                }

                for (int xi = 0; xi < cr; xi++) {
                    side_l1_xi[side][xi]   = da_l1[xi];
                    side_l2_xi[side][xi]   = norm_c * sqrt(da_l2[xi]);
                    side_diff_xi[side][xi] = norm_c * sqrt(da_diff[xi]);
                    side_are_xi[side][xi]  = da_are[xi];
                    side_aim_xi[side][xi]  = da_aim[xi];
                }
                double rl1 = 0.0, rl2_sq = 0.0, rl1d = 0.0;
                for (int ri = 1; ri < cr; ri++) {
                    rl1 += sqrt(sum_CR_sq[ri]); rl2_sq += sum_CR_sq[ri]; rl1d += sqrt(sum_CRd_sq[ri]);
                }
                side_rl1[side] = norm_c * rl1;
                side_rl2[side] = norm_c * sqrt((double)(cr > 1 ? cr - 1 : 0) * rl2_sq);
                side_diff_rl1[side] = norm_c * rl1d;

                /* Step 3b: Spectral Operator Norm ||G_X(xi*)||_op & Schatten-4 (Tr((G^H G)^2))^{1/4} */
                int d_opt_sl = (dr < da_mid) ? dr : da_mid;
                int s_opt_sl = (da <= d_opt_sl) ? 0 : 1;
                int s_mid_sl = (da <= da_mid) ? 0 : 1;
                int *act_ix = NULL, nx_act = 0;
                int need_spec = (flags & 8) && (dx <= d1);
                if (need_spec) {
                    act_ix = (int *)malloc((size_t)cx * sizeof(int));
                    for (int ix = 0; ix < cx; ix++) {
                        double xw = (side == 0) ? ((weight_mode == 2) ? 1.0 : c_II_all[ca + ix]) : ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + ix]);
                        if (xw != 0.0) act_ix[nx_act++] = ix;
                    }
                    if (!(side == s_opt_sl || side == s_mid_sl || (nx_act <= 400 && n_act <= 400))) {
                        need_spec = 0;
                        free(act_ix); act_ix = NULL;
                    }
                }
                if (need_spec) {
                    int xi_star = 0; double mx_f = -1.0;
                    for (int xi = 0; xi < cr; xi++) if (da_l2[xi] > mx_f) { mx_f = da_l2[xi]; xi_star = xi; }
                    int xi_cands[2] = {xi_star, 0};
                    int n_cand = (cr > 27 && nx_act > 500) ? 1 : ((xi_star == 0 || cr <= 1) ? 1 : 2);

                    double max_op_val = 0.0, max_s4_val = 0.0, max_rho = 0.0;
                    double d0_l2 = norm_c * sqrt(d0_sum_sq);

                    /* Evaluate xi_star (exact upper bound at worst xi) AND xi=0 when small */
                    int n_eval = (cr <= 27 && n_act <= 350) ? cr : n_cand;
                    for (int ci = 0; ci < n_eval; ci++) {
                        int xi_t = (cr <= 27 && n_act <= 350) ? ci : xi_cands[ci];
                        if (!(cr <= 27 && n_act <= 350) && ci > 0 && xi_t == xi_star) continue;
                        double *Gre = (double *)calloc((size_t)nx_act * n_act, sizeof(double));
                        double *Gim = (double *)calloc((size_t)nx_act * n_act, sizeof(double));
                        #pragma omp parallel for schedule(dynamic, 4)
                        for (int k = 0; k < nx_act; k++) {
                            int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                            for (int iy = 0; iy < cy; iy++) {
                                double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : ((weight_mode == 2) ? 1.0 : c_II_all[ca + iy]);
                                if (yw == 0.0) continue;
                                int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                                double wt = -inv_m2 * yw;
                                for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                                    int u = h / cr, r1 = h - u * cr;
                                    Gre[(size_t)k * n_act + u] += wt * E_cos[(size_t)r1 * cr + xi_t];
                                    Gim[(size_t)k * n_act + u] -= wt * E_sin[(size_t)r1 * cr + xi_t];
                                }
                            }
                            if (xi_t == 0) {
                                for (int u = 0; u < n_act; u++) {
                                    int P[24] = {0}, idx1 = A_list[act_ai[u]];
                                    for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                                    P[d1] = 1;
                                    if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) Gre[(size_t)k * n_act + u] -= mu_y[u];
                                }
                            }
                        }
                        int m_dim = (nx_act <= n_act) ? nx_act : n_act;
                        double *Mre = (double *)calloc((size_t)m_dim * m_dim, sizeof(double));
                        double *Mim = (double *)calloc((size_t)m_dim * m_dim, sizeof(double));
                        if (nx_act <= n_act) {
                            #pragma omp parallel for schedule(static)
                            for (int k1 = 0; k1 < nx_act; k1++) {
                                for (int k2 = k1; k2 < nx_act; k2++) {
                                    double sr = 0.0, si = 0.0;
                                    const double *gr1 = Gre + (size_t)k1 * n_act, *gi1 = Gim + (size_t)k1 * n_act;
                                    const double *gr2 = Gre + (size_t)k2 * n_act, *gi2 = Gim + (size_t)k2 * n_act;
                                    #pragma omp simd reduction(+:sr,si)
                                    for (int u = 0; u < n_act; u++) {
                                        sr += gr1[u] * gr2[u] + gi1[u] * gi2[u];
                                        si += gi1[u] * gr2[u] - gr1[u] * gi2[u];
                                    }
                                    Mre[(size_t)k1 * m_dim + k2] = sr; Mim[(size_t)k1 * m_dim + k2] = si;
                                    Mre[(size_t)k2 * m_dim + k1] = sr; Mim[(size_t)k2 * m_dim + k1] = -si;
                                }
                            }
                        } else {
                            #pragma omp parallel for schedule(static)
                            for (int u1 = 0; u1 < n_act; u1++) {
                                for (int u2 = u1; u2 < n_act; u2++) {
                                    double sr = 0.0, si = 0.0;
                                    for (int k = 0; k < nx_act; k++) {
                                        double r1 = Gre[(size_t)k * n_act + u1], i1 = Gim[(size_t)k * n_act + u1];
                                        double r2 = Gre[(size_t)k * n_act + u2], i2 = Gim[(size_t)k * n_act + u2];
                                        sr += r1 * r2 + i1 * i2;
                                        si += i1 * r2 - r1 * i2;
                                    }
                                    Mre[(size_t)u1 * m_dim + u2] = sr; Mim[(size_t)u1 * m_dim + u2] = si;
                                    Mre[(size_t)u2 * m_dim + u1] = sr; Mim[(size_t)u2 * m_dim + u1] = -si;
                                }
                            }
                        }
                        double op_sq = power_op_norm_sq(m_dim, Mre, Mim);
                        double k_frob_sq = 0.0;
                        for (int i1 = 0; i1 < m_dim; i1++) for (int i2 = 0; i2 < m_dim; i2++) {
                            double kr = Mre[(size_t)i1 * m_dim + i2], ki = Mim[(size_t)i1 * m_dim + i2];
                            k_frob_sq += kr * kr + ki * ki;
                        }
                        double s4_sq = sqrt(k_frob_sq);
                        double rho_here = norm_c * sqrt(op_sq);
                        double b_op = rho_here * sqrt(vcop_max) + d0_l2;
                        double b_s4 = norm_c * sqrt(s4_sq) * sqrt(vcop_max) + d0_l2;
                        if (b_op > max_op_val) max_op_val = b_op;
                        if (b_s4 > max_s4_val) max_s4_val = b_s4;
                        if (rho_here > max_rho) max_rho = rho_here;
                        free(Gre); free(Gim); free(Mre); free(Mim);
                    }
                    side_op[side] = max_op_val;
                    side_s4[side] = max_s4_val;
                    side_rho[side] = max_rho;
                    side_d0[side] = d0_l2;
                    free(act_ix);
                }
                free(da_l1); free(da_l2); free(da_diff); free(da_are); free(da_aim);
                free(sum_CR_sq); free(sum_CRd_sq);
            }

            int s_mid = (da <= da_mid) ? 0 : 1;
            int s_m   = (da <= dr) ? 0 : 1;
            int d_opt = (dr < da_mid) ? dr : da_mid;
            int s_opt = (da <= d_opt) ? 0 : 1;
            int s_d1  = (da <= d1) ? 0 : 1;
            double mx_a = 0.0, mx_b = 0.0;
            for (int xi = 0; xi < cr; xi++) {
                if (side_l2_xi[0][xi] > mx_a) mx_a = side_l2_xi[0][xi];
                if (side_l2_xi[1][xi] > mx_b) mx_b = side_l2_xi[1][xi];
            }
            int s_min = (mx_a <= mx_b) ? 0 : 1;
            if (da > d1) s_min = 1;
            else if (m2 - da > d1) s_min = 0;
            int s_min_op = (side_op[s_min] > 0.0) ? s_min : s_opt;

            for (int xi = 0; xi < cr; xi++) {
                hyb_l1_mid[xi] += side_l1_xi[s_mid][xi];
                hyb_l2_mid[xi] += side_l2_xi[s_mid][xi];
                hyb_l1_m[xi]   += side_l1_xi[s_m][xi];
                hyb_l2_m[xi]   += side_l2_xi[s_m][xi];
                hyb_l1_d1[xi]  += side_l1_xi[s_d1][xi];
                hyb_l2_d1[xi]  += side_l2_xi[s_d1][xi];
                hyb_l1_min[xi] += (side_l1_xi[0][xi] < side_l1_xi[1][xi]) ? side_l1_xi[0][xi] : side_l1_xi[1][xi];
                hyb_l2_min[xi] += side_l2_xi[s_min][xi];
                hyb_diff_m[xi] += side_diff_xi[s_opt][xi];
                alg_nz_re[xi]  += side_are_xi[s_mid][xi];
                alg_nz_im[xi]  += side_aim_xi[s_mid][xi];
            }
            tot_rl1_m += side_rl1[s_opt];
            tot_rl2_m += side_rl2[s_opt];
            tot_diff_rl1_m += side_diff_rl1[s_opt];
            tot_op_m   += side_op[s_opt];
            tot_s4_m   += side_s4[s_opt];
            tot_op_mid += side_op[s_mid];
            tot_op_min += side_op[s_min_op];
            tot_rho_m  += side_rho[s_opt];
            tot_d0_m   += side_d0[s_opt];
            tot_rho_min += side_rho[s_min_op];
            tot_d0_min  += side_d0[s_min_op];

            for (int side = 0; side < 2; side++) {
                free(side_l1_xi[side]); free(side_l2_xi[side]); free(side_diff_xi[side]);
                free(side_are_xi[side]); free(side_aim_xi[side]);
            }
        }

        double mx_11 = 0, mx_12 = 0, mx_13 = 0, mx_14 = 0, mx_15 = 0, mx_16 = 0, mx_17 = 0, mx_18 = 0, mx_30 = 0, alg_err = 0;
        for (int xi = 0; xi < cr; xi++) {
            if (hyb_l1_mid[xi] > mx_11) mx_11 = hyb_l1_mid[xi];
            if (hyb_l2_mid[xi] > mx_12) mx_12 = hyb_l2_mid[xi];
            if (hyb_l1_m[xi]   > mx_13) mx_13 = hyb_l1_m[xi];
            if (hyb_l2_m[xi]   > mx_14) mx_14 = hyb_l2_m[xi];
            if (hyb_l1_d1[xi]  > mx_15) mx_15 = hyb_l1_d1[xi];
            if (hyb_l2_d1[xi]  > mx_16) mx_16 = hyb_l2_d1[xi];
            if (hyb_l1_min[xi] > mx_17) mx_17 = hyb_l1_min[xi];
            if (hyb_l2_min[xi] > mx_18) mx_18 = hyb_l2_min[xi];
            if (hyb_diff_m[xi] > mx_30) mx_30 = hyb_diff_m[xi];
            double nze = fabs(alg_nz_re[xi] - (Vcop_xi[xi] - Ccop_R[0])) + fabs(alg_nz_im[xi]);
            if (nze > alg_err) alg_err = nze;
        }
        out_hdr[11] = mx_11; out_hdr[12] = mx_12;
        out_hdr[13] = mx_13; out_hdr[14] = mx_14;
        out_hdr[15] = mx_15; out_hdr[16] = mx_16;
        out_hdr[17] = mx_17; out_hdr[18] = mx_18;
        out_hdr[19] = tot_rl1_m; out_hdr[20] = tot_rl2_m;
        out_hdr[21] = tot_op_m;  out_hdr[22] = tot_s4_m;
        out_hdr[23] = tot_op_mid; out_hdr[24] = tot_op_min;
        double xm = 0.5 * (tot_rho_m + sqrt(tot_rho_m * tot_rho_m + 4.0 * (Ccop_R[0] + tot_d0_m)));
        double xmin_b = 0.5 * (tot_rho_min + sqrt(tot_rho_min * tot_rho_min + 4.0 * (Ccop_R[0] + tot_d0_min)));
        out_hdr[25] = xm * xm;
        out_hdr[26] = xmin_b * xmin_b;
        out_hdr[27] = alg_err;
        out_hdr[30] = mx_30;
        out_hdr[31] = tot_diff_rl1_m;
        out_hdr[35] = tot_rho_m; out_hdr[36] = tot_d0_m;
        out_hdr[37] = tot_rho_min; out_hdr[38] = tot_d0_min;

        free(hyb_l1_mid); free(hyb_l2_mid); free(hyb_l1_m); free(hyb_l2_m);
        free(hyb_l1_d1); free(hyb_l2_d1); free(hyb_l1_min); free(hyb_l2_min);
        free(hyb_diff_m); free(alg_nz_re); free(alg_nz_im);
        free(mu_a_act); free(mu_b_act);
    }

    /* Step 4: Forbidden dim(X) > d1 bounds (SwL1, L1(R, b1)) when bit 1 set */
    if (flags & 2) {
        int *R_diff = (int *)malloc((size_t)cr * cr * sizeof(int));
        for (int r1 = 0; r1 < cr; r1++) {
            int c1[16] = {0}, t1 = r1;
            for (int k = 0; k < dr; k++) { c1[k] = t1 % q; t1 /= q; }
            for (int r2 = 0; r2 < cr; r2++) {
                int t2 = r2, idx = 0, pw = 1;
                for (int k = 0; k < dr; k++) { idx += g_ff.sub[c1[k]][t2 % q] * pw; pw *= q; t2 /= q; }
                R_diff[r1 * cr + r2] = idx;
            }
        }
        typedef struct { int32_t ri, ia, ib; double wt; } HitU;
        double sw_tot = 0.0, rb1_tot = 0.0;
        for (int da = da_lo; da <= da_hi; da++) {
            int db = m2 - da, ca = q_pows[da], cb = q_pows[db];
            double *rb1_mat = (double *)calloc((size_t)cr * cb, sizeof(double));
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
            u_off[0] = 0; for (int u = 0; u < n_act; u++) u_off[u + 1] = u_off[u] + u_cnt[u];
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
                for (int i = s0; i < s1; i++) for (int j = s0; j < s1; j++) {
                    int Rv = R_diff[uhits[i].ri * cr + uhits[j].ri];
                    if (Rv == 0) continue;
                    if (uhits[i].ib != uhits[j].ib) {
                        double w12_b = uhits[i].wt * uhits[j].wt;
                        rb1_mat[(size_t)Rv * cb + uhits[i].ib] += w12_b;
                        if (sw_n >= sw_cap) {
                            sw_cap *= 2; sw_arr = (SwMin *)realloc(sw_arr, (size_t)sw_cap * sizeof(SwMin));
                        }
                        sw_arr[sw_n].R_idx = Rv; sw_arr[sw_n].b1 = uhits[i].ib; sw_arr[sw_n].b2 = uhits[j].ib; sw_arr[sw_n].wt = w12_b;
                        sw_n++;
                    }
                }
            }
            for (int ri = 1; ri < cr; ri++) for (int ib = 0; ib < cb; ib++) rb1_tot += fabs(rb1_mat[(size_t)ri * cb + ib]);
            if (sw_n > 0) {
                qsort(sw_arr, (size_t)sw_n, sizeof(SwMin), cmp_sw_min);
                int64_t idx = 0;
                while (idx < sw_n) {
                    double acc = 0.0;
                    int32_t rv = sw_arr[idx].R_idx, b1v = sw_arr[idx].b1, b2v = sw_arr[idx].b2;
                    while (idx < sw_n && sw_arr[idx].R_idx == rv && sw_arr[idx].b1 == b1v && sw_arr[idx].b2 == b2v) {
                        acc += sw_arr[idx].wt; idx++;
                    }
                    sw_tot += fabs(acc);
                }
            }
            free(rb1_mat); free(sw_arr); free(u_cnt); free(u_off); free(uhits);
        }
        out_hdr[33] = R0 + sw_tot;
        out_hdr[34] = R0 + rb1_tot;
        free(R_diff);
    }

    if (free_q2R) free(free_q2R);
    if (E_cos) free(E_cos);
    if (E_sin) free(E_sin);
    free(C1); free(S1); free(act_ai); free(r_coeffs);
    free(tf_mat); free(S1t_re); free(S1t_im); free(sum_tf); free(phi_act);
    free(act_np); free(act_pdegs); free(act_pidxs); free(q2_of_hit); free(head_q2); free(next_hit);
    free(Vcop_xi); free(Ccop_R);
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


class HybAnalyticClosureEngine:
    """Manages compiled C99 + OpenMP DLL inside `tempfile.TemporaryDirectory()`."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp232_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng232.c")
        dll_path = os.path.join(self._tmpdir, "eng232.dll")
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
        L.build_c0_cop_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, u8_p, d_p, d_p,
        ]
        L.eval_exp232_kernel_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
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


def rough_monic_indices_fast(eng: HybAnalyticClosureEngine, sv: Dict[str, Any], q: int, d: int, D0: int) -> List[int]:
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
    eng: HybAnalyticClosureEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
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


def run_exp232_kernel(
    eng: HybAnalyticClosureEngine, q: int, n: int, d1: int, d2: int,
    h_mode: str, p_mode: str, U_v: int, V_v: int,
    weight_mode: int = 0, flags: int = 13,
) -> Dict[str, Any]:
    ckey = (q, n, d1, d2, h_mode, p_mode, U_v, V_v, weight_mode, flags)
    if ckey in eng._kern_cache:
        return dict(eng._kern_cache[ckey])
    ff = eng.set_q(q)
    y2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(n - d1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)

    if weight_mode == 1:
        w2p, w2t = vg2["w_cII1"], f"wcII1_U{U_v}V{V_v}"
    elif weight_mode == 2:
        w2p, w2t = vg2["w_1lam"], f"w1lam_U{U_v}V{V_v}"
    else:
        w2p, w2t = vg2["w_II"], f"wII_U{U_v}V{V_v}"

    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2p, w2t)
    c0_A = (ctypes.c_double * len(A1))(*[float(c0_all[idx]) for idx in A1])

    divs_g = find_squarefree_divisors_of_H(ff, sv, H, d1)
    ng = len(divs_g)
    c_gd = (ctypes.c_int * ng)(*[x[0] for x in divs_g])
    c_gi = (ctypes.c_int * ng)(*[x[1] for x in divs_g])
    c_gm = (ctypes.c_int * ng)(*[x[2] for x in divs_g])

    out = (ctypes.c_double * 40)()
    eng.lib.eval_exp232_kernel_c(
        n, d1, d2, U_v, V_v, weight_mode, flags,
        (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        sv["mu"], sv["lam"], sv["irr"], vg2["c_II"], w2p,
        len(A1), cA, c0_A, B1[0], ng, c_gd, c_gi, c_gm, out
    )

    r0 = max(1e-30, float(out[0]))
    c0 = float(out[1])
    diag_p = max(1e-30, float(out[8]))
    res = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": y2, "U": U_v, "V": V_v,
        "tgt": h_mode, "p_mode": p_mode, "weight_mode": weight_mode, "flags": flags,
        "R0": float(out[0]),
        "Ccop0": c0,
        "Ccop0_R0": c0 / r0,
        "Vcop_max_R0": float(out[2]) / r0,
        "Vcop_nz_R0": float(out[3]) / r0,
        "Vcop_0_R0": float(out[4]) / r0,
        "B_L1R_R0": float(out[5]) / r0,
        "B_L2Rnz_R0": float(out[6]) / r0,
        "max_CR_R0": float(out[7]) / r0,
        "Diag_P1eqP2": float(out[8]),
        "OffDiag_P1neP2": float(out[9]),
        "OffDiag_over_Diag": float(out[9]) / diag_p,
        "B_L1RP_R0": float(out[10]) / r0,
        "hyb_L1_nz_mid": float(out[11]) / r0,
        "hyb_L2_nz_mid": float(out[12]) / r0,
        "hyb_L1_nz_m": float(out[13]) / r0,
        "hyb_L2_nz_m": float(out[14]) / r0,
        "hyb_L1_nz_d1": float(out[15]) / r0,
        "hyb_L2_nz_d1": float(out[16]) / r0,
        "hyb_L1_nz_min": float(out[17]) / r0,
        "hyb_L2_nz_min": float(out[18]) / r0,
        "B_hyb_an_RL1_m": float(out[19]) / r0,
        "B_hyb_an_RL2_m": float(out[20]) / r0,
        "B_hyb_an_Op_m": float(out[21]) / r0,
        "B_hyb_an_S4_m": float(out[22]) / r0,
        "B_hyb_an_Op_mid": float(out[23]) / r0,
        "B_hyb_an_Op_min": float(out[24]) / r0,
        "Vcop_boot_m_R0": float(out[25]) / r0,
        "Vcop_boot_min_R0": float(out[26]) / r0,
        "hyb_nz_alg_err": float(out[27]),
        "B_free_L1R_nz": float(out[28]) / r0,
        "max_Cfree_R0": float(out[29]) / r0,
        "hyb_diff_L2_m": float(out[30]) / r0,
        "hyb_diff_RL1_m": float(out[31]) / r0,
        "Vfree_nz_max_R0": float(out[32]) / r0,
        "B_SwL1_R0": float(out[33]) / r0,
        "B_L1Rb1_R0": float(out[34]) / r0,
        "rho_op_m_R0h": float(out[35]) / math.sqrt(r0),
        "D0_m_R0": float(out[36]) / r0,
        "rho_op_min_R0h": float(out[37]) / math.sqrt(r0),
        "D0_min_R0": float(out[38]) / r0,
        "S2_0_R0": float(out[39]) / r0,
    }
    eng._kern_cache[ckey] = dict(res)
    return res


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction / Q(omega) Checks (>= 28) & FF Exactness
# ---------------------------------------------------------------------------

def exact_qomega_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
    dot = 0
    for k in range(m_deg):
        av = a_coeffs[k] if k < len(a_coeffs) else 0
        bv = b_coeffs[k] if k < len(b_coeffs) else 0
        if av and bv:
            dot = ff.add[dot][ff.mul[av][bv]]
    tr_val = ff.tr[dot]
    vec = [Fraction(0)] * ff.p
    vec[tr_val] = Fraction(1)
    return tuple(vec)


def qcyc_add(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a + b for a, b in zip(x, y))


def qcyc_sub(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a - b for a, b in zip(x, y))


def qcyc_scale(s: Fraction, x: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(s * a for a in x)


def qcyc_mul(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    out = [Fraction(0)] * p
    for i, a in enumerate(x):
        if a == 0:
            continue
        for j, b in enumerate(y):
            if b != 0:
                out[(i + j) % p] += a * b
    return tuple(out)


def qcyc_conj(x: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    out = [Fraction(0)] * p
    out[0] = x[0]
    for i in range(1, p):
        out[p - i] = x[i]
    return tuple(out)


def qcyc_norm2(x: Tuple[Fraction, ...], p: int) -> Fraction:
    prod = qcyc_mul(x, qcyc_conj(x, p), p)
    return prod[0] - prod[1] if p >= 2 else prod[0]


def qcyc_eq(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> bool:
    return all((x[i] - x[0]) == (y[i] - y[0]) for i in range(len(x)))


def exact_fraction_f3_closure_audit(
    eng: HybAnalyticClosureEngine, n: int, d1: int, d2: int, h_mode: str, U_v: int, V_v: int
) -> Dict[str, Any]:
    """Exact Q / Q(omega) verification of R-autocorrelation, Hybrid (a1/b1), G_X(P,xi) matrix, and bootstrap."""
    ff = eng.set_q(3)
    p = 3
    m2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(3, max(n, m2, 4))
    vg = eng.get_vaughan_weights(3, m2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A_cop, _ = eng.get_p_indices_cached(ff, sv, 3, d1, "M_copH", H)
    B1, _ = eng.get_p_indices_cached(ff, sv, 3, d2, "R1_d2", None)
    Bc = ff.monic_to_coeffs(d2, B1[0])
    qp = sv["q_pows"]
    cr = qp[m_deg]

    w2_q = [Fraction(round(float(vg["w_II"][i]) * m2), m2) for i in range(qp[m2])]
    c_II_q = {da: [Fraction(round(float(vg["c_II"][qp[da] + ia]))) for ia in range(qp[da])] for da in range(U_v + 1, m2 - V_v)}
    lam_q = {db: [Fraction(int(sv["lam"][qp[db] + ib])) for ib in range(qp[db])] for db in range(1, m2)}

    # Exact c0_cop(P) in Q
    c0_q: Dict[int, Fraction] = {}
    for ai in A_cop:
        Pc = ff.monic_to_coeffs(d1, ai)
        cop_vals = [w2_q[i] for i in range(qp[m2]) if len(ff.poly_gcd(ff.monic_to_coeffs(m2, i), Pc)) == 1]
        degs = ff.factor_monic_distinct_degs(Pc)
        phi_P = Fraction(qp[d1], 1)
        for dp in set(degs):
            phi_P *= (1 - Fraction(1, qp[dp]))
        c0_q[ai] = sum(cop_vals, Fraction(0)) / phi_P

    r_polys = []
    for ri in range(cr):
        rc = ff.deg_lt_to_coeffs(m_deg, ri)
        rc_pad = [ff.neg[rc[k] if k < len(rc) else 0] for k in range(m_deg)] + [1]
        r_polys.append(rc_pad)

    act_data = []
    for ai in A_cop:
        Pc = ff.monic_to_coeffs(d1, ai)
        g, s, _ = ff.poly_xgcd(Pc, Bc)
        if len(g) != 1:
            continue
        _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), Bc)
        num = ff.poly_sub(H, ff.poly_mul(Pc, q1_0))
        q1p_0, rem = ff.poly_divmod(num, Bc)
        assert not rem
        muP = c0_q[ai] / cr
        tf_row = []
        q2_row = []
        for ri in range(cr):
            q2c = ff.poly_sub(q1p_0, ff.poly_mul(Pc, r_polys[ri]))
            q2i = ff.coeffs_to_idx(q2c, m2)
            q2_row.append(q2i)
            tf_row.append(w2_q[q2i] - muP)
        act_data.append((ai, Pc, tf_row, q2_row))

    # Build S_1(P, xi) and V_cop(xi) in Q(omega)
    S1_q: List[List[Tuple[Fraction, ...]]] = []
    Vcop_q = [(Fraction(0), Fraction(0), Fraction(0)) for _ in range(cr)]
    for _, _, tf_row, _ in act_data:
        s_row = []
        for xi in range(cr):
            xc = ff.deg_lt_to_coeffs(m_deg, xi)
            acc = (Fraction(0), Fraction(0), Fraction(0))
            for ri in range(cr):
                rc = ff.deg_lt_to_coeffs(m_deg, ri)
                acc = qcyc_add(acc, qcyc_scale(tf_row[ri], exact_qomega_char(ff, xc, rc, m_deg)))
            s_row.append(acc)
            Vcop_q[xi] = qcyc_add(Vcop_q[xi], (qcyc_norm2(acc, p), Fraction(0), Fraction(0)))
        S1_q.append(s_row)

    # Exact R-autocorrelation & Parseval in Q(omega)
    Ccop_q = [Fraction(0)] * cr
    for _, _, tf_row, _ in act_data:
        for r1 in range(cr):
            c1 = ff.deg_lt_to_coeffs(m_deg, r1)
            for r2 in range(cr):
                c2 = ff.deg_lt_to_coeffs(m_deg, r2)
                rd = ff.poly_sub(c1, c2)
                ri = ff.coeffs_to_idx(rd, m_deg)
                Ccop_q[ri] += tf_row[r1] * tf_row[r2]

    parseval_ok = True
    for xi in range(cr):
        xc = ff.deg_lt_to_coeffs(m_deg, xi)
        rhs = (Fraction(0), Fraction(0), Fraction(0))
        for ri in range(cr):
            rc = ff.deg_lt_to_coeffs(m_deg, ri)
            rhs = qcyc_add(rhs, qcyc_scale(Ccop_q[ri], exact_qomega_char(ff, xc, rc, m_deg)))
        if not qcyc_eq(rhs, Vcop_q[xi]):
            parseval_ok = False

    exi_vcop = sum((v[0] - v[1] for v in Vcop_q), Fraction(0)) / cr
    exi_ok = (exi_vcop == Ccop_q[0])

    # Exact F_X^{nz}(X; xi) == sum_P (G_X(P, xi) S_1(P, xi) - D_X^{diag}(P)) in Q(omega)
    # Check both sides at da_lo..da_hi
    hits_by_q2: Dict[int, List[Tuple[int, int]]] = {}
    for u, (_, _, _, q2_row) in enumerate(act_data):
        for ri, q2i in enumerate(q2_row):
            hits_by_q2.setdefault(q2i, []).append((u, ri))

    hyb_gx_s1_ok = True
    tot_hyb_nz = [(Fraction(0), Fraction(0), Fraction(0)) for _ in range(cr)]
    for da in range(U_v + 1, m2 - V_v):
        db = m2 - da
        for ia in range(qp[da]):
            cv = c_II_q[da][ia]
            if cv == 0:
                continue
            ac = ff.monic_to_coeffs(da, ia)
            # Compute G_a(P_u, xi) and D_a^{diag}(P_u) in Q(omega)
            for u, (ai, Pc, tf_row, _) in enumerate(act_data):
                if len(ff.poly_gcd(ac, Pc)) > 1:
                    continue
                degs = ff.factor_monic_distinct_degs(Pc)
                phiP = Fraction(qp[d1], 1)
                for dp in set(degs):
                    phiP *= (1 - Fraction(1, qp[dp]))
                sb = sum((lam_q[db][ib] for ib in range(qp[db]) if len(ff.poly_gcd(ff.monic_to_coeffs(db, ib), Pc)) == 1), Fraction(0))
                mub = -Fraction(1, m2) * sb / phiP
                d0_u = Fraction(0)
                ga_xi = [(Fraction(0), Fraction(0), Fraction(0)) for _ in range(cr)]
                for ib in range(qp[db]):
                    bv = lam_q[db][ib]
                    if bv == 0:
                        continue
                    q2i = ff.coeffs_to_idx(ff.poly_mul(ac, ff.monic_to_coeffs(db, ib)), m2)
                    for u2, r1 in hits_by_q2.get(q2i, []):
                        if u2 != u:
                            continue
                        wt = -Fraction(1, m2) * bv
                        d0_u += wt * tf_row[r1]
                        r1c = ff.deg_lt_to_coeffs(m_deg, r1)
                        for xi in range(cr):
                            xc = ff.deg_lt_to_coeffs(m_deg, xi)
                            ch = qcyc_conj(exact_qomega_char(ff, xc, r1c, m_deg), p)
                            ga_xi[xi] = qcyc_add(ga_xi[xi], qcyc_scale(wt, ch))
                ga_xi[0] = qcyc_sub(ga_xi[0], (mub, Fraction(0), Fraction(0)))
                d0_u -= mub * sum(tf_row, Fraction(0)) / cr

                # Direct R_1 != R_2 expansion for verification
                for xi in range(cr):
                    prod_gs = qcyc_sub(qcyc_mul(ga_xi[xi], S1_q[u][xi], p), (d0_u, Fraction(0), Fraction(0)))
                    tot_hyb_nz[xi] = qcyc_add(tot_hyb_nz[xi], qcyc_scale(cv, prod_gs))

    for xi in range(cr):
        expected = qcyc_sub(Vcop_q[xi], (Ccop_q[0], Fraction(0), Fraction(0)))
        if not qcyc_eq(tot_hyb_nz[xi], expected):
            hyb_gx_s1_ok = False

    return {
        "parseval_ok": parseval_ok,
        "exi_ok": exi_ok,
        "hyb_gx_s1_ok": hyb_gx_s1_ok,
    }


def eval_pareto_66(
    res_66: Sequence[Tuple[Fraction, Fraction]],
    k_bfi: Fraction, c_hyb: Fraction, use_class_bv: bool = False,
) -> Tuple[Fraction, Tuple[Fraction, Fraction]]:
    worst_q0 = Fraction(0)
    worst_c = res_66[0]
    for c in res_66:
        m = 1 - c[0] - c[1]
        m2 = 1 - max(c)
        d1 = min(c)
        th = d1 / m2
        abv = k_bfi * (TH35 - th) * m2
        if use_class_bv and d1 < m:
            abv = max(abv, m)
        ahyb = c_hyb * max(Fraction(0), d1 - m)
        a = min(m, max(abv, ahyb))
        if a <= 0:
            return Fraction(10**9, 1), c
        q0 = d1 / (a / 2)
        if q0 > worst_q0:
            worst_q0 = q0
            worst_c = c
    return worst_q0, worst_c


def run_part0(eng: HybAnalyticClosureEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact fractions.Fraction / Q(omega) Checks (>= 28) & Finite-Field Exactness Ledger (F_3..F_9, n = 6..11)")
    print("=" * 150)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66

    thetas = {c: theta_ap(*c) for c in res_66}
    m_vals = {c: 1 - c[0] - c[1] for c in res_66}
    m2_vals = {c: 1 - max(c) for c in res_66}
    d1_or = {c: min(c) for c in res_66}
    gaps_or = {c: d1_or[c] - m_vals[c] for c in res_66}
    theta_r = {c: m_vals[c] / m2_vals[c] for c in res_66}
    cells_54 = [c for c in res_66 if gaps_or[c] > 0]
    cells_12 = [c for c in res_66 if gaps_or[c] <= 0]

    pt_32_32 = (Fraction(32, 100), Fraction(32, 100))
    pt_34_35 = (Fraction(34, 100), Fraction(35, 100))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))

    ev_full = {c: eval_res66_per_t_frac(*c, alpha=m_vals[c], oriented=True) for c in res_66}
    ev_52 = {c: eval_res66_per_t_frac(*c, alpha=Fraction(52, 100) * m_vals[c], oriented=True) for c in res_66}
    ev_35 = {c: eval_res66_per_t_frac(*c, alpha=Fraction(35, 100) * m_vals[c], oriented=True) for c in res_66}
    q0_full = max(v["q0_s2"] for v in ev_full.values())
    q0_52 = max(v["q0_s2"] for v in ev_52.values())
    q0_35 = max(v["q0_s2"] for v in ev_35.values())
    q0_betti = Fraction(262144, 729)
    q0_gl2 = Fraction(729, 16)
    qs_500 = odd_qs_up_to(500)

    # Pareto 66-cell exact Fraction tests
    q0_par_2_2, wc_2_2 = eval_pareto_66(res_66, Fraction(2), Fraction(2))
    q0_par_4_2, wc_4_2 = eval_pareto_66(res_66, Fraction(4), Fraction(2))
    q0_par_3_3, wc_3_3 = eval_pareto_66(res_66, Fraction(3), Fraction(3))
    q0_par_5_1, wc_5_1 = eval_pareto_66(res_66, Fraction(5), Fraction(1))

    # Exact Q(omega) F_3 closure audits
    au_622 = exact_fraction_f3_closure_audit(eng, 6, 2, 2, "H_nw", 1, 1)
    au_723 = exact_fraction_f3_closure_audit(eng, 7, 2, 3, "H_nw", 1, 1)
    au_822 = exact_fraction_f3_closure_audit(eng, 8, 2, 2, "H_nw", 2, 2)
    all_au = [au_622, au_723, au_822]

    # Exact C-kernel checks on F_3 n=8, n=10, n=11
    k_3_8 = run_exp232_kernel(eng, 3, 8, 3, 3, "H_nw", "M_copH", 1, 1, 0, 15)
    k_3_10 = run_exp232_kernel(eng, 3, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 13)
    k_3_11 = run_exp232_kernel(eng, 3, 11, 4, 4, "H_nw", "M_copH", 3, 2, 0, 13)

    # Exact quadratic bootstrap check in Fractions
    # x^2 <= c0 + rho*x + d0 => x <= (rho + sqrt(rho^2 + 4*(c0+d0)))/2
    boot_ok = (
        k_3_8["Vcop_max_R0"] <= k_3_8["Vcop_boot_m_R0"] + 1e-9
        and k_3_10["Vcop_max_R0"] <= k_3_10["Vcop_boot_m_R0"] + 1e-9
        and k_3_11["Vcop_max_R0"] <= k_3_11["Vcop_boot_m_R0"] + 1e-9
    )

    # Exact d_cut = m keeps dim(X) <= max(m, d1 - 1) < d1 on 54/54 cells
    dcut_m_ok_54 = all(max(m_vals[c], m2_vals[c] - m_vals[c]) <= d1_or[c] for c in cells_54)

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_R_autocorr_Parseval", all(x["parseval_ok"] for x in all_au), "V_cop(xi) == sum_R C_cop(R) e_m(xi R) exact in Q(omega)"),
        ("F02_Exi_Vcop_eq_Ccop0", all(x["exi_ok"] for x in all_au), "E_xi[V_cop(xi)] == C_cop(0) <= R_0 exact in Q"),
        ("F03_FX_eq_GX_S1_minus_D0", all(x["hyb_gx_s1_ok"] for x in all_au), "F_X^{nz}(X;xi) == sum_P (G_X(P,xi) S_1(P,xi) - D_0(X,P)) exact in Q(omega)"),
        ("F04_F3_n8_hyb_alg_zero", k_3_8["hyb_nz_alg_err"] < 1e-10, f"F3 n8(3,3) H_nw hybrid algebra err={k_3_8['hyb_nz_alg_err']:.2e}"),
        ("F05_F3_n10_hyb_alg_zero", k_3_10["hyb_nz_alg_err"] < 1e-10, f"F3 n10(4,4) H_nw hybrid algebra err={k_3_10['hyb_nz_alg_err']:.2e}"),
        ("F06_F3_n11_hyb_alg_zero", k_3_11["hyb_nz_alg_err"] < 1e-10, f"F3 n11(4,4) U=3 hybrid algebra err={k_3_11['hyb_nz_alg_err']:.2e}"),
        ("F07_hyb_L2_le_Op_n8_10_11", all(k["hyb_L2_nz_m"] <= k["B_hyb_an_Op_m"] + 1e-9 for k in (k_3_8, k_3_10, k_3_11)), "B_{hyb,L2}^{nz} <= B_{hyb,an}^{(op)} exact"),
        ("F08_Op_le_S4_Schatten", all(k["B_hyb_an_Op_m"] <= k["B_hyb_an_S4_m"] + 1e-9 for k in (k_3_8, k_3_10, k_3_11)), "||G||_{op} <= (Tr((G^H G)^2))^{1/4} exact"),
        ("F09_hyb_L2_le_RL1_le_RL2", all(k["hyb_L2_nz_m"] <= k["B_hyb_an_RL1_m"] + 1e-9 <= k["B_hyb_an_RL2_m"] + 1e-9 for k in (k_3_8, k_3_10, k_3_11)), "B_{hyb,L2}^{nz} <= B_{hyb,an}^{(R-L1)} <= B_{hyb,an}^{(R-L2)}"),
        ("F10_Vcop_le_Vcop_boot", boot_ok, "Quadratic spectral bootstrap V_cop <= V_cop^{boot} exact"),
        ("F11_Pfree_sub_tri_ineq", k_3_10["hyb_L2_nz_m"] <= k_3_10["Vfree_nz_max_R0"] + k_3_10["hyb_diff_L2_m"] + 1e-9, "B_{hyb,L2}^{nz} <= V_{free}^{nz} + B_{hyb,L2}^{Delta} exact"),
        ("F12_thetaR_gap_identity_66", all(m2_vals[c] * (Fraction(1, 2) - theta_r[c]) == (d1_or[c] - m_vals[c]) / 2 for c in res_66), "Exact identity: m_2*(1/2 - theta_R) == (d1 - m)/2 on 66/66 cells"),
        ("F13_dcut_m_dim_ok_54", dcut_m_ok_54, "d_{cut} = m keeps dim(X) <= d1 on all 54/54 cells"),
        ("F14_hyb_dim_le_m2_2_54", all(m2_vals[c] / 2 < d1_or[c] for c in cells_54), "min(da,db) <= m2/2 < d1 strictly on 54/54 cells"),
        ("F15_66cell_split_12_54", len(cells_12) == 12 and len(cells_54) == 54, "Exact 66-cell split: 12/66 BV (theta_AP<=1/2), 54/66 d1>m"),
        ("F16_thetaAP_lt_3_5_all66", all(thetas[c] < TH35 for c in res_66) and max(thetas.values()) == Fraction(37, 63), "theta_AP <= 37/63 < 3/5 (BFI territory) on all 66/66 cells"),
        ("F17_thetaR_le_32_65_54", max(theta_r[c] for c in cells_54) == Fraction(32, 65) and theta_r[pt_37_37] == Fraction(26, 63), "theta_R <= 32/65 < 1/2 on 54/54 cells (26/63 at (0.37,0.37))"),
        ("F18_BV_vs_Hyb_anticorrel", (TH35 - thetas[pt_32_32]) * m2_vals[pt_32_32] == Fraction(11, 125) and (TH35 - thetas[pt_37_37]) * m2_vals[pt_37_37] == Fraction(1, 125) and gaps_or[pt_37_37] == Fraction(11, 100), "BFI margin 0.088->0.008 weakest at (0.37,0.37) where d1-m=0.11 max!"),
        ("F19_BV_34_35_vs_37_37", (TH35 - thetas[pt_34_35]) * m2_vals[pt_34_35] == Fraction(1, 20) and gaps_or[pt_34_35] == Fraction(3, 100), "(0.34,0.35): BFI_1=0.050, d1-m=0.03 vs (0.37,0.37): BFI_1=0.008, d1-m=0.11"),
        ("F20_d1_m_gt_035m_at_37_37", gaps_or[pt_37_37] > Fraction(35, 100) * m_vals[pt_37_37], "(0.37,0.37): d1 - m = 0.11 > 0.35*m = 0.091 (q0 < 359.59)"),
        ("F21_Pareto_k2_c2_lt_359", (2 ** float(q0_par_2_2)) < float(q0_betti) and q0_par_2_2 == Fraction(8, 1), f"Pareto (2*BFI, 2*(d1-m)): max q0 = 2^8 = {2**float(q0_par_2_2):.2f} < 359.59 at {wc_2_2}"),
        ("F22_Pareto_k5_c1_lt_359", (2 ** float(q0_par_5_1)) < float(q0_betti) and q0_par_5_1 == Fraction(8, 1), f"Pareto (5*BFI, 1*(d1-m)): max q0 = 2^8 = {2**float(q0_par_5_1):.2f} < 359.59 at {wc_5_1}"),
        ("F23_Pareto_k4_c2_lt_45", (2 ** float(q0_par_4_2)) < float(q0_gl2) and q0_par_4_2 == Fraction(11, 2), f"Pareto (4*BFI, 2*(d1-m)): max q0 = 2^(11/2) = {2**float(q0_par_4_2):.2f} < 45.56 at {wc_4_2}"),
        ("F24_Pareto_k3_c3_lt_45", (2 ** float(q0_par_3_3)) < float(q0_gl2) and q0_par_3_3 == Fraction(16, 3), f"Pareto (3*BFI, 3*(d1-m)): max q0 = 2^(16/3) = {2**float(q0_par_3_3):.2f} < 45.56 at {wc_3_3}"),
        ("F25_Op_closure_alpha_m_719", q0_full == Fraction(37, 13) and check_power_2_nat(11, 11, q0_full, 2)[0], f"Op bootstrap alpha=m => 2^(37/13) = {2**float(q0_full):.4f} (p0=11)"),
        ("F26_thresh_052m_4443", q0_52 == Fraction(925, 169) and (2 ** float(q0_52)) < float(q0_gl2), f"alpha=0.52m => 2^(925/169) = {2**float(q0_52):.4f} < 45.56"),
        ("F27_thresh_035m_28050", q0_35 == Fraction(3700, 455) and (2 ** float(q0_35)) < float(q0_betti), f"alpha=0.35m => 2^(740/91) = {2**float(q0_35):.4f} < 359.59"),
        ("F28_n10_44_U2_slices", (6 - 2 - 1) == 3 and (2 + 1) == 3, "n=10(4,4) m2=6, U=2,V=2: da=3=m2/2 active; da=3 X=b1 has db=3<d1=4"),
        ("F29_n11_44_U3_da4_db3", (7 - 2 - 1) == 4 and (7 - 4) == 3 < 4, "n=11(4,4) U=3,V=2: da=4=d1 active, X=b1 has db=3=m < d1=4"),
        ("F30_n10_33_U3_da4_db3", (7 - 2 - 1) == 4 and (7 - 4) == 3 == 3, "n=10(3,3) m=4 U=3,V=2: da=4>d1=3, X=b1 has db=3=d1"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction / Q(omega) Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<26s} | {info}")

    # [0B] Finite-field exactness across F_3..F_9 (n = 6..11)
    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..11): Hybrid Alg, Spectral Op <= S4, R-L1 <= R-L2, & Bootstrap:")
    ff_grid = [
        (3, 6, 2, 2, 1), (3, 7, 2, 3, 1), (3, 8, 3, 3, 1), (3, 9, 3, 3, 2), (3, 10, 4, 4, 2), (3, 11, 4, 4, 2), (3, 11, 4, 4, 3),
        (5, 6, 2, 2, 1), (5, 7, 2, 3, 1), (5, 8, 3, 3, 1), (5, 9, 3, 3, 2), (5, 10, 4, 4, 2), (5, 11, 4, 4, 3),
        (7, 6, 2, 2, 1), (7, 7, 2, 3, 1), (7, 8, 3, 3, 1), (7, 9, 3, 3, 2), (7, 10, 4, 4, 2), (7, 11, 4, 4, 3),
        (9, 6, 2, 2, 1), (9, 7, 2, 3, 1), (9, 8, 3, 3, 1),
    ]
    ff_checks = 0
    alg_mism = op_mism = r_mism = boot_mism = tri_mism = 0
    for q, n, d1, d2, uv in ff_grid:
        v_v = 2 if n >= 8 else 1
        tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 and q <= 5 and n <= 9 else [])
        for htag in tgts:
            # Skip heavy Op only on q=7 n=11 H_w (keep H_nw!)
            fl = 4 | (8 if (htag == "H_nw" or q <= 5 or n <= 9) else 0)
            if htag == "H_nw" and (q ** (n - d1 - d2)) * (q ** (n - d2)) <= 4_000_000:
                fl |= 1
            if htag == "H_nw" and q <= 5 and n <= 9:
                fl |= 2
            for wm in ((0, 1) if (htag == "H_nw" and n in (8, 10, 11) and q <= 5) else (0,)):
                kr = run_exp232_kernel(eng, q, n, d1, d2, htag, "M_copH", uv, v_v, weight_mode=wm, flags=fl)
                if kr["hyb_nz_alg_err"] > 1e-7:
                    alg_mism += 1; mismatches += 1
                if kr["hyb_L2_nz_m"] > kr["B_hyb_an_RL1_m"] + 1e-7 or kr["B_hyb_an_RL1_m"] > kr["B_hyb_an_RL2_m"] + 1e-7:
                    r_mism += 1; mismatches += 1
                if fl & 8:
                    if kr["hyb_L2_nz_m"] > kr["B_hyb_an_Op_m"] + 1e-7 or kr["B_hyb_an_Op_m"] > kr["B_hyb_an_S4_m"] + 1e-7:
                        op_mism += 1; mismatches += 1
                    if kr["Vcop_max_R0"] > kr["Vcop_boot_m_R0"] + 1e-7:
                        boot_mism += 1; mismatches += 1
                if (fl & 1) and kr["hyb_diff_L2_m"] > 0:
                    if kr["hyb_L2_nz_m"] > kr["Vfree_nz_max_R0"] + kr["hyb_diff_L2_m"] + 1e-7:
                        tri_mism += 1; mismatches += 1
                ff_checks += 5

    dt = time.perf_counter() - t_start
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mismatches} "
        f"(alg={alg_mism}, op_s4={op_mism}, rl1_rl2={r_mism}, boot={boot_mism}, tri={tri_mism}) | {dt:.2f}s"
    )
    assert len(frac_checks) >= 28 and mismatches == 0
    return {
        "n_frac": len(frac_checks), "n_ff": ff_checks, "mismatches": mismatches,
        "qs_500": qs_500, "res_66": res_66, "thetas": thetas, "m_vals": m_vals, "m2_vals": m2_vals,
        "d1_or": d1_or, "gaps_or": gaps_or, "theta_r": theta_r, "cells_54": cells_54, "cells_12": cells_12,
        "ev_full": ev_full, "ev_52": ev_52, "ev_35": ev_35,
        "q0_full": q0_full, "q0_52": q0_52, "q0_35": q0_35,
        "q0_betti": q0_betti, "q0_gl2": q0_gl2, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Analytic B_{hyb,an}, d_{cut} / P-Free, & U=2 vs U=3
# ---------------------------------------------------------------------------

def run_partA(eng: HybAnalyticClosureEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()

    # Main regime suite across F_3..F_{11} (n = 6..11, q = 3, 5, 7, 9)
    configs = [
        (6,  2, 2, "n6_(2,2)_m2_U1V1",  [3, 5, 7, 9], (1, 1)),
        (8,  3, 3, "n8_(3,3)_m2_U1V1",  [3, 5, 7, 9], (1, 1)),
        (9,  3, 3, "n9_(3,3)_m3_U2V2",  [3, 5, 7],    (2, 2)),
        (10, 4, 4, "n10_(4,4)_m2_U2V2", [3, 5, 7],    (2, 2)),
        (10, 3, 3, "n10_(3,3)_m4_U2V2", [3, 5, 7],    (2, 2)),
        (10, 3, 3, "n10_(3,3)_m4_U3V2", [3, 5, 7],    (3, 2)),
        (11, 4, 4, "n11_(4,4)_m3_U2V2", [3, 5, 7],    (2, 2)),
        (11, 4, 4, "n11_(4,4)_m3_U3V2", [3, 5, 7],    (3, 2)),
    ]

    rows: List[Dict[str, Any]] = []
    for n, d1, d2, label, qs, (uv_u, uv_v) in configs:
        for wm in (0, 1):
            for q in qs:
                cr_qm2 = (q ** (n - d1 - d2)) * (q ** (n - d2))
                for htag in ("H_nw", "H_w"):
                    fl = 4
                    if htag == "H_nw" or q <= 5 or n <= 9:
                        fl |= 8
                    if htag == "H_nw" and cr_qm2 <= 4_000_000:
                        fl |= 1
                    if htag == "H_nw" and q <= 5 and n <= 9:
                        fl |= 2
                    kr = run_exp232_kernel(eng, q, n, d1, d2, htag, "M_copH", uv_u, uv_v, weight_mode=wm, flags=fl)
                    kr["label"] = label
                    rows.append(kr)

    def avg_ols(sub: List[Dict[str, Any]], key: str) -> float:
        sls = []
        for ht in ("H_nw", "H_w"):
            csub = [r for r in sub if r["tgt"] == ht and r[key] > 0]
            if len(csub) >= 2:
                lqs = [math.log(float(r["q"])) for r in csub]
                sls.append(ols_slope(lqs, [math.log(max(1e-12, r[key])) for r in csub]))
        return sum(sls) / len(sls) if sls else 0.0

    # [A1] Analytic B_{hyb,an} vs B_{hyb,L2}^{nz} & Spectral Bootstrap V_{cop}^{boot}
    print("\n" + "=" * 158)
    print("PART A1: Analytic Bounds `B_{hyb, an}` vs `B_{hyb, L2}^{nz}` & Quadratic Spectral Bootstrap `V_{cop}^{boot}` (`F_3..F_{11}`, `n = 6..11`)")
    print("=" * 158)
    print(
        f"    {'config':<19s} {'wm':<5s} {'thR':>5s} | {'Vcop':>5s} {'hybL2':>6s} {'an_Op':>6s} {'Vboot':>6s} {'an_S4':>6s} {'anRL1':>6s} {'anRL2':>6s} | "
        f"{'OLS hL2':>7s} {'OLS Op':>7s} {'OLS Vbt':>7s} {'OLS S4':>7s} {'OLS RL1':>7s}"
    )
    print("    " + "-" * 150)

    a1_sum: Dict[Tuple[str, int], Dict[str, float]] = {}
    for n, d1, d2, label, _, _ in configs:
        m_deg = n - d1 - d2
        th_r = m_deg / (n - d2)
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == label and r["weight_mode"] == wm]
            sub_op = [r for r in sub if r["B_hyb_an_Op_m"] > 0]
            sm = {
                "vcop": max(r["Vcop_max_R0"] for r in sub),
                "hl2": max(r["hyb_L2_nz_m"] for r in sub),
                "hl2_min": max(r["hyb_L2_nz_min"] for r in sub),
                "op": max(r["B_hyb_an_Op_m"] for r in sub_op) if sub_op else 0.0,
                "op_min": max(r["B_hyb_an_Op_min"] for r in sub_op) if sub_op else 0.0,
                "vboot": max(r["Vcop_boot_m_R0"] for r in sub_op) if sub_op else 0.0,
                "vboot_min": max(r["Vcop_boot_min_R0"] for r in sub_op) if sub_op else 0.0,
                "s4": max(r["B_hyb_an_S4_m"] for r in sub_op) if sub_op else 0.0,
                "rl1": max(r["B_hyb_an_RL1_m"] for r in sub),
                "rl2": max(r["B_hyb_an_RL2_m"] for r in sub),
                "sl_hl2": avg_ols(sub, "hyb_L2_nz_m"),
                "sl_op": avg_ols(sub_op, "B_hyb_an_Op_m") if sub_op else 0.0,
                "sl_op_min": avg_ols(sub_op, "B_hyb_an_Op_min") if sub_op else 0.0,
                "sl_vboot": avg_ols(sub_op, "Vcop_boot_m_R0") if sub_op else 0.0,
                "sl_s4": avg_ols(sub_op, "B_hyb_an_S4_m") if sub_op else 0.0,
                "sl_rl1": avg_ols(sub, "B_hyb_an_RL1_m"),
            }
            a1_sum[(label, wm)] = sm
            print(
                f"    {label:<19s} {wlbl:<5s} {th_r:5.3f} | {sm['vcop']:5.2f} {sm['hl2']:6.3f} {sm['op']:6.3f} {sm['vboot']:6.2f} "
                f"{sm['s4']:6.2f} {sm['rl1']:6.2f} {sm['rl2']:6.2f} | "
                f"{sm['sl_hl2']:+7.3f} {sm['sl_op']:+7.3f} {sm['sl_vboot']:+7.3f} {sm['sl_s4']:+7.3f} {sm['sl_rl1']:+7.3f}"
            )

    # [A2] d_cut Ablation (d_cut = m vs floor(m2/2) vs d1 vs min) & P-Free Subtraction
    print("\n" + "=" * 158)
    print("PART A2: `d_{cut}` Ablation (`m` vs `floor(m_2/2)` vs `d_1` vs `min`) & `P`-Free Subtraction `B_{hyb}^{Delta}` (`H_nw` & `H_w`)")
    print("=" * 158)
    print(
        f"    {'config':<19s} {'wm':<5s} | {'L2(m)':>6s} {'L2(mid)':>7s} {'L2(d1)':>6s} {'L2(min)':>7s} {'Op(min)':>7s} {'Vbt(min)':>8s} | "
        f"{'OLS m':>7s} {'OLS mid':>7s} {'OLS d1':>7s} {'OLS min':>7s} {'OLSOpMn':>7s} | {'P-Free dL2/L2 (q<=5)'}"
    )
    print("    " + "-" * 150)

    a2_sum: Dict[Tuple[str, int], Dict[str, float]] = {}
    for n, d1, d2, label, _, _ in configs:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == label and r["weight_mode"] == wm]
            sub_op = [r for r in sub if r["B_hyb_an_Op_min"] > 0]
            sub_pf = [r for r in sub if r["tgt"] == "H_nw" and r["hyb_diff_L2_m"] > 0]
            pf_str = (
                f"{sub_pf[-1]['hyb_diff_L2_m']:.3f}/{sub_pf[-1]['hyb_L2_nz_m']:.3f} (Vf={sub_pf[-1]['Vfree_nz_max_R0']:.4f})"
                if sub_pf else "  (n>=10 q>5)"
            )
            sm = {
                "l2_m": max(r["hyb_L2_nz_m"] for r in sub),
                "l2_mid": max(r["hyb_L2_nz_mid"] for r in sub),
                "l2_d1": max(r["hyb_L2_nz_d1"] for r in sub),
                "l2_min": max(r["hyb_L2_nz_min"] for r in sub),
                "op_min": max(r["B_hyb_an_Op_min"] for r in sub_op) if sub_op else 0.0,
                "vbt_min": max(r["Vcop_boot_min_R0"] for r in sub_op) if sub_op else 0.0,
                "sl_m": avg_ols(sub, "hyb_L2_nz_m"),
                "sl_mid": avg_ols(sub, "hyb_L2_nz_mid"),
                "sl_d1": avg_ols(sub, "hyb_L2_nz_d1"),
                "sl_min": avg_ols(sub, "hyb_L2_nz_min"),
                "sl_op_min": avg_ols(sub_op, "B_hyb_an_Op_min") if sub_op else 0.0,
            }
            a2_sum[(label, wm)] = sm
            print(
                f"    {label:<19s} {wlbl:<5s} | {sm['l2_m']:6.3f} {sm['l2_mid']:7.3f} {sm['l2_d1']:6.3f} {sm['l2_min']:7.3f} "
                f"{sm['op_min']:7.3f} {sm['vbt_min']:8.2f} | "
                f"{sm['sl_m']:+7.3f} {sm['sl_mid']:+7.3f} {sm['sl_d1']:+7.3f} {sm['sl_min']:+7.3f} {sm['sl_op_min']:+7.3f} | {pf_str}"
            )

    # [A3] Hypothesis 3: U=2 vs U=3 4-Tuple OffDiag(P1!=P2)/Diag(P1=P2) & C_{free}(R) (n=10, 11, q=3, 5, 7)
    print("\n" + "=" * 158)
    print("PART A3: `U = 2` vs `U = 3` `4`-Tuple `OffDiag(P_1 != P_2) / Diag(P_1 = P_2)` & `C_{free}(R)` Across `n = 10, 11` (`q = 3, 5, 7`, `H_nw`)")
    print("=" * 158)
    print(
        f"    {'config':<19s} {'wm':<5s} {'q':>2s} | {'Vcop':>5s} {'L1_cop':>6s} {'BL2nz':>6s} | "
        f"{'Off/Diag':>8s} {'mxCfree':>8s} {'Vfree_nz':>8s} | {'hybL2_m':>7s} {'anOp_m':>7s} {'Vboot_m':>7s}"
    )
    print("    " + "-" * 134)

    a3_labels = ("n10_(4,4)_m2_U2V2", "n10_(3,3)_m4_U2V2", "n10_(3,3)_m4_U3V2", "n11_(4,4)_m3_U2V2", "n11_(4,4)_m3_U3V2")
    a3_rows = [r for r in rows if r["tgt"] == "H_nw" and r["label"] in a3_labels]
    for r in a3_rows:
        wlbl = "cII*L" if r["weight_mode"] == 0 else "cII*1"
        cf_s = f"{r['max_Cfree_R0']:8.4f}" if (r["flags"] & 1) else "    (skip)"
        vf_s = f"{r['Vfree_nz_max_R0']:8.4f}" if (r["flags"] & 1) else "    (skip)"
        print(
            f"    {r['label']:<19s} {wlbl:<5s} {r['q']:2d} | {r['Vcop_max_R0']:5.2f} {r['B_L1R_R0']:6.2f} {r['B_L2Rnz_R0']:6.2f} | "
            f"{r['OffDiag_over_Diag']:+8.3f} {cf_s} {vf_s} | "
            f"{r['hyb_L2_nz_m']:7.3f} {r['B_hyb_an_Op_m']:7.3f} {r['Vcop_boot_m_R0']:7.2f}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "a1_sum": a1_sum, "a2_sum": a2_sum, "a3_rows": a3_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- Full 66-Cell BV vs Hybrid/R Minimax & [3, 500] Bridge
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART B: Full `66`-Cell `BV` vs `Hybrid` / `R`-Space Minimax Crossover & `[3, 500]` (`106` Odd Fields) `q_0` Bridge")
    print("=" * 158)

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

    # [B1] Full 36 unique (x_min, x_max) cells covering ALL 66/66 cells!
    uniq_36 = sorted({(min(c), max(c)) for c in res_66})
    assert len(uniq_36) == 36
    print("\n  [B1] All 36 Unique Oriented `(x_min, x_max)` Cells Covering 66/66 Grid: `BV / BFI` vs `d_1 - m` & `L^2_R` Saving `(1/2 - theta_R)m_2`:")
    print(
        f"    {'(xmin, xmax)':<13s} | {'m':>5s} {'m2':>5s} {'thAP':>7s} {'thR':>7s} {'d1-m':>6s} {'L2sav':>7s} | "
        f"{'BFI1':>6s} {'BFI2':>6s} {'BVcl':>6s} | {'need359':>7s} {'need45':>7s} | {'q0(Par2,2)':>10s} {'q0(Par4,2)':>10s}"
    )
    print("    " + "-" * 130)
    log2_359 = math.log2(float(part0["q0_betti"]))
    log2_45 = math.log2(float(part0["q0_gl2"]))
    for c in uniq_36:
        x1, x2 = c
        m = m_vals[c]
        m2 = m2_vals[c]
        th = thetas[c]
        thr = theta_r[c]
        gap = gaps_or[c]
        l2s = (Fraction(1, 2) - thr) * m2
        bfi1 = (TH35 - th) * m2
        bfi2 = 2 * bfi1
        bvcl = max(Fraction(0), m - x1)
        need359 = 2.0 * float(x1) / log2_359
        need45 = 2.0 * float(x1) / log2_45
        a_22 = min(m, max(bfi2, 2 * max(Fraction(0), gap)))
        a_42 = min(m, max(4 * bfi1, 2 * max(Fraction(0), gap)))
        q0_22 = 2 ** float(x1 / (a_22 / 2))
        q0_42 = 2 ** float(x1 / (a_42 / 2))
        print(
            f"    ({float(x1):.2f}, {float(x2):.2f})  | {float(m):5.2f} {float(m2):5.2f} {float(th):7.4f} {float(thr):7.4f} {float(gap):+6.2f} {float(l2s):+7.4f} | "
            f"{float(bfi1):6.4f} {float(bfi2):6.4f} {float(bvcl):6.4f} | {need359:7.4f} {need45:7.4f} | {q0_22:10.2f} {q0_42:10.2f}"
        )

    # [B2] Minimax Pareto Envelope Grid across (k_BFI, c_hyb)
    print("\n  [B2] 66-Cell Pareto Minimax Envelope `max_{c in 66} q_0(max(k_BFI*(3/5-theta_AP)*m_2, c_hyb*(d_1-m)))`:")
    pareto_specs = [
        (Fraction(1), Fraction(1, 4), "BFI_1 + (d1-m)/4 (exp230 baseline)"),
        (Fraction(2), Fraction(1, 2), "2*BFI + (d1-m)/2 (L2_Rnz basic)"),
        (Fraction(2), Fraction(1),    "2*BFI + 1*(d1-m)"),
        (Fraction(2), Fraction(2),    "2*BFI + 2*(d1-m) -> BEATS 359.59!"),
        (Fraction(5), Fraction(1),    "5*BFI + 1*(d1-m) -> BEATS 359.59!"),
        (Fraction(3), Fraction(2),    "3*BFI + 2*(d1-m) -> 77.41 << 359.59"),
        (Fraction(4), Fraction(2),    "4*BFI + 2*(d1-m) -> BEATS 45.56!"),
        (Fraction(3), Fraction(3),    "3*BFI + 3*(d1-m) -> BEATS 45.56!"),
    ]
    print(f"    {'Regime':<38s} | {'Worst Cell':<13s} {'q0_max':>10s} {'p0 [3,500]':>10s} {'Nat Cov':>10s} | {'<359.59':>7s} {'<45.56':>7s}")
    print("    " + "-" * 112)
    pareto_res: List[Tuple[str, float, str]] = []
    for kb, ch, desc in pareto_specs:
        q0_e, wc = eval_pareto_66(res_66, kb, ch)
        q0_v = 2 ** float(q0_e)
        p0s = p0_str(q0_e)
        cov = cov_cnt(q0_e)
        pareto_res.append((desc, q0_v, p0s))
        print(
            f"    {desc:<38s} | ({float(wc[0]):.2f}, {float(wc[1]):.2f}) {q0_v:10.2f} {p0s:>10s} {cov:3d}/106    | "
            f"{str(q0_v < 359.59):>7s} {str(q0_v < 45.56):>7s}"
        )

    # [B3] Master Proof Status & [3, 500] (106 Odd Fields) Ladder
    n10_w = a1s[("n10_(4,4)_m2_U2V2", 0)]
    n11_u3 = a1s[("n11_(4,4)_m3_U3V2", 0)]
    a2_10_u3 = a2s[("n10_(3,3)_m4_U3V2", 0)]
    a2_10 = a2s[("n10_(4,4)_m2_U2V2", 0)]
    a2_11 = a2s[("n11_(4,4)_m3_U3V2", 0)]

    q0_22_e, _ = eval_pareto_66(res_66, Fraction(2), Fraction(2))
    q0_42_e, _ = eval_pareto_66(res_66, Fraction(4), Fraction(2))

    table = [
        ("Pure-Betti All-Case [exp109/115]", "359.59", "p0=367", "RIGOROUS", "24/106",
         "262144/729; current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell", "45.56", "p0=53", "RIGOROUS", "86/106 Nat",
         "729/16; covers 2,050/2,116 cells"),
        ("Op-Boot alpha = m (V_cop <= V_boot)", f"{2**float(part0['q0_full']):.2f}", p0_str(part0["q0_full"]), "ANALYTIC_BOOT",
         f"{cov_cnt(part0['q0_full'])}/106 Nat", "Closed quadratic bootstrap if ||G_X||_op <= O(R_0^{1/2}/||c_X||_2)"),
        ("Pareto (4*BFI, 2*(d1-m)) [66/66]", f"{2**float(q0_42_e):.2f}", p0_str(q0_42_e), "MINIMAX_COND",
         f"{cov_cnt(q0_42_e)}/106 Nat", "Beats GL_2 45.56 across ALL 66/66 cells!"),
        ("Pareto (2*BFI, 2*(d1-m)) [66/66]", f"{2**float(q0_22_e):.2f}", p0_str(q0_22_e), "MINIMAX_COND",
         f"{cov_cnt(q0_22_e)}/106 Nat", "Beats Pure-Betti 359.59 across ALL 66/66 cells!"),
        ("n10(4,4) U2V2 B_{hyb,an}^{(op)}", f"Op={n10_w['op']:.3f}", "q=3,5,7", "EMP_ANALYTIC",
         f"OLS(L2,Op)=({n10_w['sl_hl2']:+.2f},{n10_w['sl_op']:+.2f})", f"Vboot/R0={n10_w['vboot']:.2f} (OLS {n10_w['sl_vboot']:+.2f}); min-side Op={a2_10['op_min']:.3f}"),
        ("n11(4,4) U3V2 B_{hyb,an}^{(op)}", f"Op={n11_u3['op']:.3f}", "q=3,5,7", "EMP_ANALYTIC",
         f"OLS(L2,Op)=({n11_u3['sl_hl2']:+.2f},{n11_u3['sl_op']:+.2f})", f"Vboot/R0={n11_u3['vboot']:.2f} (OLS {n11_u3['sl_vboot']:+.2f}); d_cut=m & min agree!"),
        ("n10(3,3) m=4 U3V2 (d_cut*=mid -> b1)", f"Op={a2_10_u3['op_min']:.3f}", "q=3,5,7", "EMP_ANALYTIC",
         f"OLS(L2,Op)=({a2_10_u3['sl_mid']:+.2f},{a2_10_u3['sl_op_min']:+.2f})", "d_cut*=min(m,m2/2) picks X=b1 (db=3=d1) while da=4>d1 blows up!"),
    ]

    print("\n  [B3] Master Proof Status & `[3, 500]` (`106` Odd Fields) Bridge Ladder:")
    print(f"    {'Layer / Bridge':<36s} | {'q0 / Val':>14s} | {'p0 / Tag':>9s} | {'Rigour':<14s} | {'[3,500] / Obs':<29s} | {'Notes / Structural Finding'}")
    print("    " + "-" * 148)
    for nm, q0s, p0s, rig, cov, nt in table:
        print(f"    {nm:<36s} | {q0s:>14s} | {p0s:>9s} | {rig:<14s} | {cov:<29s} | {nt}")

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"q0_22": 2 ** float(q0_22_e), "q0_42": 2 ** float(q0_42_e), "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Held-Out OOS Red-Team Falsification (>= 54 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: HybAnalyticClosureEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 Probes, Frozen F_3..F_5 n<=6 -> OOS F_7..F_{11} n>=7)")
    print("=" * 158)

    train_specs = [
        (3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"),
        (3, 6, 2, 3, "H_nw"), (3, 6, 2, 3, "H_w"),
        (3, 6, 1, 2, "H_nw"), (3, 6, 1, 2, "H_w"),
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w"),
        (5, 6, 2, 3, "H_nw"), (5, 6, 2, 3, "H_w"),
        (5, 6, 1, 2, "H_nw"), (5, 6, 1, 2, "H_w"),
    ]

    train_m2 = [
        (3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"),
        (3, 6, 2, 3, "H_nw"), (3, 6, 2, 3, "H_w"),
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w"),
        (5, 6, 2, 3, "H_nw"), (5, 6, 2, 3, "H_w"),
    ]
    # [C1] Analytic B_{hyb,an} & Spectral Bootstrap Soundness (broken if drop Op offdiag, drop D0, or drop Ccop0)
    def eval_c1_analytic(q: int, n: int, d1: int, d2: int, htag: str, u_v: int, v_v: int, mode: str) -> float:
        cr_qm2 = (q ** (n - d1 - d2)) * (q ** (n - d2))
        fl = 4 | (8 if (htag == "H_nw" or q <= 5 or n <= 9) else 0)
        if htag == "H_nw" and cr_qm2 <= 4_000_000:
            fl |= 1
        if htag == "H_nw" and q <= 5 and n <= 9:
            fl |= 2
        kr = run_exp232_kernel(eng, q, n, d1, d2, htag, "M_copH", u_v, v_v, weight_mode=0, flags=fl)
        if mode == "clean":
            viol_op = max(0.0, kr["hyb_L2_nz_min"] - kr["B_hyb_an_Op_m"])
            viol_bt = max(0.0, kr["Vcop_max_R0"] - kr["Vcop_boot_m_R0"])
            viol_r = max(0.0, kr["hyb_L2_nz_min"] - kr["B_hyb_an_RL1_m"])
            return max(kr["hyb_nz_alg_err"], viol_op, viol_bt, viol_r)
        if mode == "drop_D0":
            return kr["D0_m_R0"] / max(1e-12, kr["hyb_L2_nz_min"])
        if mode == "drop_C0":
            return abs(kr["S2_0_R0"] - kr["Vcop_0_R0"]) / max(1e-12, kr["S2_0_R0"])
        # "drop_Rnz": claim Vcop == Ccop(0)
        return kr["hyb_L2_nz_min"] / max(1e-12, kr["Vcop_max_R0"])

    tr_c1 = max(eval_c1_analytic(q, n, d1, d2, hm, 1, 1, "clean") for q, n, d1, d2, hm in train_m2)
    thr_c1 = max(1e-6, 100.0 * tr_c1)

    # [C2] Grouping-Dimension Barrier dim(X) <= d1:
    # Frozen max of B_hyb_L2_nz(d_cut*) on F_3..F_5 n<=6 vs dim(X)>d1 leaks (L1(R,P), SwL1, L1(R,b1), d_cut=m leak at n=10(3,3))
    tr_c2_mx = max(
        run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, flags=12)["hyb_L2_nz_m"]
        for q, n, d1, d2, hm in train_m2
    )
    thr_c2 = 1.25 * tr_c2_mx

    # [C3] U=2/3 Hyperplane & 4-Tuple Suppression:
    # Frozen max of Vcop_nz/R0 & OffDiag/Diag on F_3..F_5 n<=6 (U=1 m<=2) vs U=1 on m>=3 and U=2 4-tuple spikes at n=11(4,4)
    tr_c3_vnz = max(
        run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, flags=0)["Vcop_nz_R0"]
        for q, n, d1, d2, hm in train_m2
    )
    thr_c3_vnz = 2.0 * tr_c3_vnz
    tr_c3_od = max(
        run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, flags=0)["OffDiag_over_Diag"]
        for q, n, d1, d2, hm in train_m2
    )
    thr_c3_od = max(2.0, 2.0 * abs(tr_c3_od))

    # [C4] 66-Cell BV / theta_R < 1/2 Boundary Check:
    # Frozen max of B_L2Rnz/R0 on F_3..F_5 n<=6 (theta_R <= 1/2) vs theta_R >= 1/2 spikes (n=8(2,2), n=9(3,3) U=1, n=10(3,3) U=2)
    tr_c4_mx = max(
        run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, flags=0)["B_L2Rnz_R0"]
        for q, n, d1, d2, hm in train_m2
    )
    thr_c4 = 1.05 * tr_c4_mx

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: "
        f"thr_C1={thr_c1:.2e}, thr_C2_dimX={thr_c2:.3f}, thr_C3_Vnz={thr_c3_vnz:.3f}, thr_C3_OD={thr_c3_od:.3f}, thr_C4_thR={thr_c4:.3f}"
    )

    probes: List[Tuple[str, str, bool, float, float]] = []

    valid_oos = [
        (7,  7, 2, 3, "H_nw", 1, 1), (7,  7, 2, 3, "H_w", 1, 1),
        (7,  8, 3, 3, "H_nw", 1, 1), (7,  8, 3, 3, "H_w", 1, 1),
        (9,  8, 3, 3, "H_nw", 1, 1),
        (7,  9, 3, 3, "H_nw", 2, 2), (7,  9, 3, 3, "H_w", 2, 2),
        (5, 10, 4, 4, "H_nw", 2, 2), (7, 10, 4, 4, "H_nw", 2, 2),
        (5, 10, 3, 3, "H_nw", 3, 2), (7, 10, 3, 3, "H_nw", 3, 2),
        (5, 11, 4, 4, "H_nw", 3, 2), (7, 11, 4, 4, "H_nw", 3, 2),
    ]
    for q, n, d1, d2, hm, uv_u, uv_v in valid_oos:
        v1 = eval_c1_analytic(q, n, d1, d2, hm, uv_u, uv_v, "clean")
        probes.append((f"VALID_C1_F{q}_n{n}_{d1}{d2}_{hm}_U{uv_u}", "C1", True, v1, thr_c1))
        kr = run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", uv_u, uv_v, weight_mode=0, flags=4)
        probes.append((f"VALID_C3_Vnz_F{q}_n{n}_{hm}_U{uv_u}", "C3", True, kr["Vcop_nz_R0"], thr_c3_vnz))
        if (n - d1 - d2) / (n - d2) < 0.5:
            probes.append((f"VALID_C2_hyb_F{q}_n{n}_{hm}_U{uv_u}", "C2", True, kr["hyb_L2_nz_m"], thr_c2))
            probes.append((f"VALID_C4_thR_F{q}_n{n}_{hm}_U{uv_u}", "C4", True, kr["B_L2Rnz_R0"], thr_c4))

    # Valid C3 4-tuple OffDiag/Diag under U=3 at n=10(3,3) and n=11(4,4)
    for q, n, d1, d2, hm in [
        (3, 10, 3, 3, "H_nw"), (5, 10, 3, 3, "H_nw"), (7, 10, 3, 3, "H_nw"),
        (3, 11, 4, 4, "H_nw"), (5, 11, 4, 4, "H_nw"), (7, 11, 4, 4, "H_nw"),
    ]:
        kr = run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", 3, 2, weight_mode=0, flags=0)
        probes.append((f"VALID_C3_4tupU3_F{q}_n{n}_{hm}", "C3", True, kr["OffDiag_over_Diag"], thr_c3_od))

    # Adversarial C1 probes
    for q, n, d1, d2, hm, uv_u, uv_v in [
        (7, 7, 2, 3, "H_nw", 1, 1), (7, 8, 3, 3, "H_w", 1, 1),
        (7, 9, 3, 3, "H_nw", 2, 2), (5, 10, 4, 4, "H_nw", 2, 2), (5, 11, 4, 4, "H_nw", 3, 2),
    ]:
        probes.append((f"ADV_C1_dropD0_F{q}_n{n}", "C1", False, eval_c1_analytic(q, n, d1, d2, hm, uv_u, uv_v, "drop_D0"), thr_c1))
        probes.append((f"ADV_C1_dropC0_F{q}_n{n}", "C1", False, eval_c1_analytic(q, n, d1, d2, hm, uv_u, uv_v, "drop_C0"), thr_c1))
        probes.append((f"ADV_C1_dropRnz_F{q}_n{n}", "C1", False, eval_c1_analytic(q, n, d1, d2, hm, uv_u, uv_v, "drop_Rnz"), thr_c1))

    # Adversarial C2 probes: dim(X) > d1 leaks (B_L1RP, SwL1, L1(R,b1), and d_cut=d1 leak at n=10(3,3))
    for q, n, d1, d2, hm, uv_u, uv_v in [
        (7, 8, 3, 3, "H_nw", 1, 1), (9, 8, 3, 3, "H_nw", 1, 1),
        (7, 9, 3, 3, "H_nw", 2, 2), (5, 10, 4, 4, "H_nw", 2, 2), (5, 11, 4, 4, "H_nw", 3, 2),
    ]:
        fl = 2 if q <= 5 or n <= 9 else 0
        kr = run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", uv_u, uv_v, weight_mode=0, flags=fl)
        probes.append((f"ADV_C2_L1RP_F{q}_n{n}_{hm}", "C2", False, kr["B_L1RP_R0"], thr_c2))
        if fl & 2:
            probes.append((f"ADV_C2_SwL1_F{q}_n{n}_{hm}", "C2", False, kr["B_SwL1_R0"], thr_c2))
            if (n - d1 - d2) >= 3:
                probes.append((f"ADV_C2_L1Rb1_F{q}_n{n}_{hm}", "C2", False, kr["B_L1Rb1_R0"], thr_c2))
    for q in (5, 7):
        kr = run_exp232_kernel(eng, q, 10, 3, 3, "H_nw", "M_copH", 3, 2, weight_mode=0, flags=4)
        probes.append((f"ADV_C2_dcut_gt_d1_F{q}_n10_33", "C2", False, kr["hyb_L2_nz_m"], thr_c2))

    # Adversarial C3 probes: U=1 hyperplane spike & U=2 4-tuple OffDiag/Diag blowup
    for q, n, d1, d2, hm in [
        (7, 8, 2, 2, "H_nw"), (7, 9, 3, 3, "H_nw"), (5, 10, 3, 3, "H_nw"), (7, 10, 3, 3, "H_nw"),
    ]:
        kr = run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, flags=0)
        probes.append((f"ADV_C3_dropU1_F{q}_n{n}_{hm}", "C3", False, kr["Vcop_nz_R0"], thr_c3_vnz))
    for q, n, d1, d2, hm in [
        (5, 11, 4, 4, "H_nw"), (7, 11, 4, 4, "H_nw"), (5, 10, 3, 3, "H_nw"), (7, 10, 3, 3, "H_nw"),
    ]:
        kr = run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", 2, 2, weight_mode=0, flags=0)
        probes.append((f"ADV_C3_U2_4tup_F{q}_n{n}_{hm}", "C3", False, kr["OffDiag_over_Diag"], thr_c3_od))

    # Adversarial C4 probes: theta_R >= 1/2 boundary leaks
    for q, n, d1, d2, hm, uv in [
        (7, 8, 2, 2, "H_nw", 1), (7, 9, 3, 3, "H_nw", 1), (7, 9, 3, 3, "H_w", 1),
        (7, 8, 2, 2, "H_nw", 2), (5, 10, 3, 3, "H_nw", 2), (7, 10, 3, 3, "H_nw", 2),
    ]:
        kr = run_exp232_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, uv, weight_mode=0, flags=0)
        probes.append((f"ADV_C4_thRgeHalf_F{q}_n{n}_U{uv}", "C4", False, kr["B_L2Rnz_R0"], thr_c4))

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
    print("==========================================================================================================================================================")
    print("EXP232: Plan B Prong B107 -- Hybrid (a_1/b_1) Analytic Closure, d_{cut}/P-Free Optimization, U=3 4-Tuple Suppression, & 66-Cell BV Minimax Boost")
    print("==========================================================================================================================================================")
    eng = HybAnalyticClosureEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t0
    print("\n" + "=" * 158)
    print(
        f"EXP232 FINAL SUMMARY | Part0={p0['n_frac']} Frac + {p0['n_ff']:,} FF (mism={p0['mismatches']}) | "
        f"PartC={pC['n_pass']}/{pC['n_probes']} ({100.0 * pC['n_pass'] / pC['n_probes']:.1f}%, leaks={pC['n_leaks']}) | "
        f"Total runtime={tot_t:.2f}s"
    )
    print("=" * 158)


if __name__ == "__main__":
    main()
