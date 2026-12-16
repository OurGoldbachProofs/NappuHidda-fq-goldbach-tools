#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp216_allcase_2poly_col_BFI_dispersion_level_3fifths_and_unwQ1_AP_variance.py
==============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B92 -- BFI Level-3/5 AP-Variance Dispersion on `col^{(unw1)}` with
Monic `\\mathcal{M}_{d_1}` Relaxation:

  Direct follow-up to `exp214` (`Sec 211`):
    (1) With `w_1(Q_1) === 1` (`unw_Q1_wII_Q2`), `col^{(unw1)}(P', xi)` reduces
        identically to the 1-variable Type-II Arithmetic-Progression Variance:
          sum_{P} | sum_{deg Q_2 = m_2, P' Q_2 === H (mod P)} e_m(xi r(Q_2)) w_{II}(Q_2) |^2,
        with `r(Q_2) = T^m - quo(Q_1, P')` and `Q_1 = (H - P' Q_2) / P`.
    (2) By positivity of |.|^2, `col_{\\mathcal{I}_{d_1}}(P', xi) <= col_{\\mathcal{M}_{d_1}}(P', xi)`,
        relaxing primality of `P` to all monics `\\mathcal{M}_{d_1}` (or `gcd(P, P'H)=1`).
    (3) Across ALL 66 cells (`5/8 < x_1+x_2 < 3/4, min > 5/16`):
          theta_{AP} = min(x_1/(1-x_2), x_2/(1-x_1)) <= 37/63 = 0.58730... < 3/5 = 0.600
        on 66/66 cells — strictly inside Fouvry-Iwaniec / BFI `< 3/5` dispersion territory!

  Part 0 -- Exact `fractions.Fraction` (`>= 28` checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`, `H_{nw}, H_w, H_{sq}`) Exactness Ledger (`0` mismatches).
  Part A -- Anatomy of Monic-Relaxed `col_{\\mathcal{M}_{d_1}}^{(unw1)}` (`I_d1`, `R1_d1`,
            `M_copH`, `M_all`, `M_all+D0Q2`) & BFI `V = S_2 - 2 S_1 + S_0`,
            `b_2` Diag/Off, Kloosterman Completion & Swapped `P R` Across `F_3..F_9`.
  Part B -- `[3, 500]` (`106` Odd Fields) 66-Cell `theta_{AP}` Dispersion Map & `q_0` Bridge.
  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` Probes,
            `100.0%`, `0` leaks), frozen on `F_3..F_5 (n<=6)` -> OOS `F_7..F_9 (n>=7)`.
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
TH35 = Fraction(3, 5)


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Engine for col / BFI Dispersion / Kloosterman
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

/*
 * Precompute exact BFI coprime AP expectation:
 *   c0_cop(P) = (1 / phi(P)) * sum_{deg Q2 = m2, gcd(Q2, P) = 1} w2(Q2)
 * using inclusion-exclusion over squarefree divisors g | P.
 */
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
 * Fast 2-pass exact evaluator from exp214 (for col, col^{(Q_U)}, col^{(iii)}, D_col).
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
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = g_ff.neg[t % q]; t /= q; }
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
        free(dft_re); free(dft_im);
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
    int8_t da;
    int32_t a2i;
    int32_t b2i;
    double contrib;
} FacEntry216;

typedef struct {
    int32_t da;
    int32_t b2i;
    int32_t ri;
    double wt;
} B2Hit;

static void sort_b2_hits(B2Hit *arr, int n) {
    for (int gap = n / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < n; i++) {
            B2Hit tmp = arr[i];
            int j = i;
            while (j >= gap) {
                B2Hit *p = &arr[j - gap];
                int gt = (p->da > tmp.da) || (p->da == tmp.da && p->b2i > tmp.b2i);
                if (!gt) break;
                arr[j] = *p;
                j -= gap;
            }
            arr[j] = tmp;
        }
    }
}

/*
 * Fast BFI Dispersion & b_2-Diag/Off evaluator for col^{(unw1)} / col(P', xi):
 *   out_stats[0..31]:
 *     [0]  max_{P',xi} S_2(P', xi)
 *     [1]  max_{P'} S_2(P', 0)
 *     [2]  max_{P',xi!=0} S_2(P', xi)
 *     [3]  mean_{P',xi} S_2(P', xi)
 *     [4]  max_{P',xi} V_cop(P', xi)
 *     [5]  max_{P'} V_cop(P', 0)
 *     [6]  max_{P',xi} |V_cop - (S2 - 2 Re(S1_cop) + S0_cop)| (algebraic identity err)
 *     [7]  max_{P',xi} V_mean(P', xi)
 *     [8]  max_{P'} V_mean(P', 0)
 *     [9]  max_{P',xi} V_QU(P', xi)
 *     [10] max_{P'} V_QU(P', 0)
 *     [11] max_{P'} Diag_r(P')
 *     [12] mean_{P'} Diag_r(P') (= t_0 / nc)
 *     [13] t_0 = sum_{P'} Diag_r(P')
 *     [14] max_xi F_hat(xi)
 *     [15] F_hat(0)
 *     [16] max_{xi!=0} F_hat(xi)
 *     [17] max_xi F_hat_QU(xi)
 *     [18] max_{P',xi} |S_2 - Diag_r|
 *     [19] max_{P',xi} sum_{da} S_2^{(da)}
 *     [20] max_{P',xi} sum_{da} S_2^{(da), diag_b2}
 *     [21] max_{P',xi} sum_{da} |S_2^{(da), off_b2}|
 *     [22] mean_{P',xi} sum_{da} S_2^{(da)}
 *     [23] mean_{P',xi} sum_{da} S_2^{(da), diag_b2}
 *     [24] mean_{P',xi} sum_{da} |S_2^{(da), off_b2}|
 *     [25] max_{P'} sum_{da} S_2^{(da)}(P', 0)
 *     [26] max_{P'} sum_{da} S_2^{(da), diag_b2}(P', 0)
 *     [27] max_{P'} sum_{da} |S_2^{(da), off_b2}|(P', 0)
 *     [28] max_{P',xi} sum_{da <= m2/2} S_2^{(da)}
 *     [29] max_{P',xi} sum_{da <= m2/2} S_2^{(da), diag_b2}
 *     [30] max parseval err |E_xi[S_2] - Diag_r| / Diag_r
 *     [31] n_cop_pairs
 */
void eval_bfi_dispersion_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w1_in, const double *w2_in, const uint8_t *q2_mask,
    const int32_t *lam_all, const double *c_II_all,
    int nr, const int *A_list, int nc, const int *B_list,
    const double *c0_cop_A, int k1, const double *BL_flat,
    int compute_b2_split, double *out_stats
) {
    int q = g_ff.q, p = g_ff.p;
    int dq1 = n - d1, m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr], nQ2 = q_pows[m2];
    int half_m2 = m2 / 2;
    double inv_m2 = 1.0 / (double)m2;

    int32_t *q2_off = NULL;
    FacEntry216 *facs = NULL;
    if (compute_b2_split) {
        int32_t *q2_cnt = (int32_t *)calloc((size_t)nQ2, sizeof(int32_t));
        for (int da = 2; da <= m2 - 2; da++) {
            int db = m2 - da, ca = q_pows[da], cb = q_pows[db];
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
        q2_off = (int32_t *)malloc((size_t)(nQ2 + 1) * sizeof(int32_t));
        q2_off[0] = 0;
        for (int i = 0; i < nQ2; i++) q2_off[i + 1] = q2_off[i] + q2_cnt[i];
        int32_t tot_fac = q2_off[nQ2];
        facs = (FacEntry216 *)malloc((size_t)(tot_fac > 0 ? tot_fac : 1) * sizeof(FacEntry216));
        memset(q2_cnt, 0, (size_t)nQ2 * sizeof(int32_t));
        for (int da = 2; da <= m2 - 2; da++) {
            int db = m2 - da, ca = q_pows[da], cb = q_pows[db];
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
                    facs[pos].a2i = ai;
                    facs[pos].b2i = bi;
                    facs[pos].contrib = -cv * (double)lv * inv_m2;
                }
            }
        }
        free(q2_cnt);
    }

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
    double *thr_sum = (double *)calloc((size_t)n_thr * 8, sizeof(double));
    double *thr_Fh = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_Fh_qu = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    int64_t n_cop_pairs = 0;

    #pragma omp parallel reduction(+:n_cop_pairs)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_mx = thr_mx + (size_t)tid * (size_t)NST;
        double *my_sum = thr_sum + (size_t)tid * 8;
        double *my_Fh = thr_Fh + (size_t)tid * (size_t)cr;
        double *my_Fh_qu = thr_Fh_qu + (size_t)tid * (size_t)cr;

        double *s2_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *v_cop_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *s1_cop_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *s0_cop_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *sumS_re = (double *)malloc((size_t)cr * sizeof(double));
        double *sumS_im = (double *)malloc((size_t)cr * sizeof(double));
        double *uS_re = (k1 > 0) ? (double *)malloc((size_t)k1 * (size_t)cr * sizeof(double)) : NULL;
        double *uS_im = (k1 > 0) ? (double *)malloc((size_t)k1 * (size_t)cr * sizeof(double)) : NULL;

        double *dft_re = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_im = (double *)malloc((size_t)cr * sizeof(double));
        double *da_re = (double *)malloc((size_t)16 * (size_t)cr * sizeof(double));
        double *da_im = (double *)malloc((size_t)16 * (size_t)cr * sizeof(double));
        double *b2_re = (double *)malloc((size_t)cr * sizeof(double));
        double *b2_im = (double *)malloc((size_t)cr * sizeof(double));

        double *sda_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *sda_diag_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *sda_off_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *sda_le_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *sda_le_diag_xi = (double *)malloc((size_t)cr * sizeof(double));

        int max_bh = cr * 16 + 64;
        B2Hit *bhits = (B2Hit *)malloc((size_t)max_bh * sizeof(B2Hit));

        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0}, idx2 = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;
            const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)(d2 > 0 ? d2 : 1);
            const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

            memset(s2_xi, 0, (size_t)cr * sizeof(double));
            memset(v_cop_xi, 0, (size_t)cr * sizeof(double));
            memset(s1_cop_xi, 0, (size_t)cr * sizeof(double));
            memset(s0_cop_xi, 0, (size_t)cr * sizeof(double));
            memset(sumS_re, 0, (size_t)cr * sizeof(double));
            memset(sumS_im, 0, (size_t)cr * sizeof(double));
            if (uS_re) {
                memset(uS_re, 0, (size_t)k1 * (size_t)cr * sizeof(double));
                memset(uS_im, 0, (size_t)k1 * (size_t)cr * sizeof(double));
            }
            memset(sda_xi, 0, (size_t)cr * sizeof(double));
            memset(sda_diag_xi, 0, (size_t)cr * sizeof(double));
            memset(sda_off_xi, 0, (size_t)cr * sizeof(double));
            memset(sda_le_xi, 0, (size_t)cr * sizeof(double));
            memset(sda_le_diag_xi, 0, (size_t)cr * sizeof(double));

            double diag_r_acc = 0.0;
            int n_cop_bi = 0;

            for (int ai = 0; ai < nr; ai++) {
                int A[24] = {0}, idx1 = A_list[ai];
                for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
                A[d1] = 1;
                int g[24], s[24], ds = -1;
                if (p_xgcd(A, d1, B, d2, g, s, &ds) != 0) continue;
                n_cop_pairs += 1;
                n_cop_bi += 1;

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

                int nb_tot = 0;
                if (compute_b2_split) {
                    for (int da = 2; da <= m2 - 2; da++) {
                        memset(da_re + (size_t)da * (size_t)cr, 0, (size_t)cr * sizeof(double));
                        memset(da_im + (size_t)da * (size_t)cr, 0, (size_t)cr * sizeof(double));
                    }
                }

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
                    double v1 = w1_in ? w1_in[idx_q1] : 1.0;
                    double v2 = (q2_mask && !q2_mask[idx_q2]) ? 0.0 : (w2_in ? w2_in[idx_q2] : 1.0);
                    double fv = v1 * v2;
                    dft_re[ri] = fv;
                    dft_im[ri] = 0.0;
                    diag_r_acc += fv * fv;

                    if (compute_b2_split && v1 != 0.0 && (!q2_mask || q2_mask[idx_q2])) {
                        for (int k = q2_off[idx_q2]; k < q2_off[idx_q2 + 1]; k++) {
                            int da = (int)facs[k].da;
                            double c = v1 * facs[k].contrib;
                            da_re[(size_t)da * (size_t)cr + (size_t)ri] += c;
                            if (nb_tot >= max_bh) {
                                max_bh *= 2;
                                bhits = (B2Hit *)realloc(bhits, (size_t)max_bh * sizeof(B2Hit));
                            }
                            bhits[nb_tot].da = da;
                            bhits[nb_tot].b2i = facs[k].b2i;
                            bhits[nb_tot].ri = ri;
                            bhits[nb_tot].wt = c;
                            nb_tot++;
                        }
                    }
                }

                vm_dft_separable(dr, cr, q_pows, C1, S1, dft_re, dft_im);
                double c0p = c0_cop_A ? c0_cop_A[ai] : 0.0;
                for (int xi = 0; xi < cr; xi++) {
                    double sr = dft_re[xi], si = dft_im[xi];
                    double s2v = sr * sr + si * si;
                    s2_xi[xi] += s2v;
                    sumS_re[xi] += sr;
                    sumS_im[xi] += si;
                    if (uS_re) {
                        for (int b1 = 0; b1 < k1; b1++) {
                            double u = BL_flat[(size_t)b1 * (size_t)nr + (size_t)ai];
                            uS_re[(size_t)b1 * (size_t)cr + (size_t)xi] += u * sr;
                            uS_im[(size_t)b1 * (size_t)cr + (size_t)xi] += u * si;
                        }
                    }
                    double c0x = (xi == 0) ? c0p : 0.0;
                    double dr_c = sr - c0x;
                    v_cop_xi[xi] += dr_c * dr_c + si * si;
                    s1_cop_xi[xi] += sr * c0x;
                    s0_cop_xi[xi] += c0x * c0x;
                }

                if (compute_b2_split) {
                    for (int da = 2; da <= m2 - 2; da++) {
                        double *dre = da_re + (size_t)da * (size_t)cr;
                        double *dim = da_im + (size_t)da * (size_t)cr;
                        vm_dft_separable(dr, cr, q_pows, C1, S1, dre, dim);
                        for (int xi = 0; xi < cr; xi++) {
                            double val = dre[xi] * dre[xi] + dim[xi] * dim[xi];
                            sda_xi[xi] += val;
                            if (da <= half_m2) sda_le_xi[xi] += val;
                        }
                    }
                    sort_b2_hits(bhits, nb_tot);
                    int p_idx = 0;
                    while (p_idx < nb_tot) {
                        int dav = bhits[p_idx].da;
                        int b2v = bhits[p_idx].b2i;
                        int j = p_idx + 1;
                        while (j < nb_tot && bhits[j].da == dav && bhits[j].b2i == b2v) j++;
                        if (j - p_idx == 1) {
                            double w2 = bhits[p_idx].wt * bhits[p_idx].wt;
                            for (int xi = 0; xi < cr; xi++) {
                                sda_diag_xi[xi] += w2;
                                if (dav <= half_m2) sda_le_diag_xi[xi] += w2;
                            }
                        } else {
                            memset(b2_re, 0, (size_t)cr * sizeof(double));
                            memset(b2_im, 0, (size_t)cr * sizeof(double));
                            for (int t = p_idx; t < j; t++) b2_re[bhits[t].ri] += bhits[t].wt;
                            vm_dft_separable(dr, cr, q_pows, C1, S1, b2_re, b2_im);
                            for (int xi = 0; xi < cr; xi++) {
                                double w2 = b2_re[xi] * b2_re[xi] + b2_im[xi] * b2_im[xi];
                                sda_diag_xi[xi] += w2;
                                if (dav <= half_m2) sda_le_diag_xi[xi] += w2;
                            }
                        }
                        p_idx = j;
                    }
                }
            }

            if (diag_r_acc > my_mx[11]) my_mx[11] = diag_r_acc;
            my_sum[1] += diag_r_acc;

            double sum_s2_over_xi = 0.0;
            for (int xi = 0; xi < cr; xi++) {
                double s2v = s2_xi[xi];
                double vcop = v_cop_xi[xi];
                double alg_err = fabs(vcop - (s2v - 2.0 * s1_cop_xi[xi] + s0_cop_xi[xi]));
                double sm2 = sumS_re[xi] * sumS_re[xi] + sumS_im[xi] * sumS_im[xi];
                double vmn = s2v - sm2 / (double)(n_cop_bi > 0 ? n_cop_bi : 1);
                if (vmn < 0.0) vmn = 0.0;
                double vqu = s2v;
                if (uS_re) {
                    for (int b1 = 0; b1 < k1; b1++) {
                        double ur = uS_re[(size_t)b1 * (size_t)cr + (size_t)xi];
                        double ui = uS_im[(size_t)b1 * (size_t)cr + (size_t)xi];
                        vqu -= (ur * ur + ui * ui);
                    }
                }
                if (vqu < 0.0) vqu = 0.0;
                double off_r = fabs(s2v - diag_r_acc);

                sum_s2_over_xi += s2v;
                my_sum[0] += s2v;
                my_Fh[xi] += s2v;
                my_Fh_qu[xi] += vqu;

                if (s2v > my_mx[0]) my_mx[0] = s2v;
                if (xi == 0 && s2v > my_mx[1]) my_mx[1] = s2v;
                if (xi > 0  && s2v > my_mx[2]) my_mx[2] = s2v;
                if (vcop > my_mx[4]) my_mx[4] = vcop;
                if (xi == 0 && vcop > my_mx[5]) my_mx[5] = vcop;
                if (alg_err > my_mx[6]) my_mx[6] = alg_err;
                if (vmn > my_mx[7]) my_mx[7] = vmn;
                if (xi == 0 && vmn > my_mx[8]) my_mx[8] = vmn;
                if (vqu > my_mx[9]) my_mx[9] = vqu;
                if (xi == 0 && vqu > my_mx[10]) my_mx[10] = vqu;
                if (off_r > my_mx[18]) my_mx[18] = off_r;

                if (compute_b2_split) {
                    double sd_v = sda_xi[xi];
                    double sg_v = sda_diag_xi[xi];
                    double so_v = fabs(sd_v - sg_v);
                    my_sum[2] += sd_v;
                    my_sum[3] += sg_v;
                    my_sum[4] += so_v;
                    if (sd_v > my_mx[19]) my_mx[19] = sd_v;
                    if (sg_v > my_mx[20]) my_mx[20] = sg_v;
                    if (so_v > my_mx[21]) my_mx[21] = so_v;
                    if (xi == 0) {
                        if (sd_v > my_mx[25]) my_mx[25] = sd_v;
                        if (sg_v > my_mx[26]) my_mx[26] = sg_v;
                        if (so_v > my_mx[27]) my_mx[27] = so_v;
                    }
                    if (sda_le_xi[xi] > my_mx[28]) my_mx[28] = sda_le_xi[xi];
                    if (sda_le_diag_xi[xi] > my_mx[29]) my_mx[29] = sda_le_diag_xi[xi];
                }
            }
            double perr = fabs(sum_s2_over_xi / (double)cr - diag_r_acc) / (diag_r_acc > 1e-12 ? diag_r_acc : 1e-12);
            if (perr > my_mx[30]) my_mx[30] = perr;
        }

        free(s2_xi); free(v_cop_xi); free(s1_cop_xi); free(s0_cop_xi);
        free(sumS_re); free(sumS_im);
        if (uS_re) free(uS_re);
        if (uS_im) free(uS_im);
        free(dft_re); free(dft_im); free(da_re); free(da_im); free(b2_re); free(b2_im);
        free(sda_xi); free(sda_diag_xi); free(sda_off_xi); free(sda_le_xi); free(sda_le_diag_xi);
        free(bhits);
    }

    for (int j = 0; j < NST; j++) out_stats[j] = 0.0;
    for (int t = 0; t < n_thr; t++) {
        for (int j = 0; j < NST; j++) {
            double v = thr_mx[(size_t)t * (size_t)NST + (size_t)j];
            if (v > out_stats[j]) out_stats[j] = v;
        }
    }
    double tot_s2 = 0.0, tot_diag = 0.0, tot_sda = 0.0, tot_sdg = 0.0, tot_soff = 0.0;
    for (int t = 0; t < n_thr; t++) {
        tot_s2 += thr_sum[(size_t)t * 8 + 0];
        tot_diag += thr_sum[(size_t)t * 8 + 1];
        tot_sda += thr_sum[(size_t)t * 8 + 2];
        tot_sdg += thr_sum[(size_t)t * 8 + 3];
        tot_soff += thr_sum[(size_t)t * 8 + 4];
    }
    double denom_nc = (double)(nc > 0 ? nc : 1);
    double denom_nccr = denom_nc * (double)cr;
    out_stats[3]  = tot_s2 / denom_nccr;
    out_stats[12] = tot_diag / denom_nc;
    out_stats[13] = tot_diag;
    out_stats[22] = tot_sda / denom_nccr;
    out_stats[23] = tot_sdg / denom_nccr;
    out_stats[24] = tot_soff / denom_nccr;

    double mx_fh = 0.0, fh0 = 0.0, mx_fhnz = 0.0, mx_fh_qu = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        double a = 0.0, b = 0.0;
        for (int t = 0; t < n_thr; t++) {
            a += thr_Fh[(size_t)t * (size_t)cr + (size_t)xi];
            b += thr_Fh_qu[(size_t)t * (size_t)cr + (size_t)xi];
        }
        if (a > mx_fh) mx_fh = a;
        if (xi == 0) fh0 = a;
        if (xi > 0 && a > mx_fhnz) mx_fhnz = a;
        if (b > mx_fh_qu) mx_fh_qu = b;
    }
    out_stats[14] = mx_fh;
    out_stats[15] = fh0;
    out_stats[16] = (cr > 1) ? mx_fhnz : fh0;
    out_stats[17] = mx_fh_qu;
    out_stats[31] = (double)n_cop_pairs;

    free(thr_mx); free(thr_sum); free(thr_Fh); free(thr_Fh_qu);
    if (q2_off) free(q2_off);
    if (facs) free(facs);
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
    free(C1); free(S1);
}

/*
 * Exact Kloosterman / additive completion mod P & smooth Poisson dual truncation
 * at xi = 0 (for da = 2 .. m2/2), plus swapped (R, b2) split a2^(1) b2^(1) - a2^(2) b2^(2) = P R.
 *
 * out_kloo[0..7]:
 *   [0] max |S_direct - S_kloo| (exact completion error)
 *   [1] max |A_hat(h) - A_hat_dual_trunc(h)| (exact Poisson dual error)
 *   [2] sum S_2^{(da)}(0) across sampled (P', P, da)
 *   [3] sum S_2^{(da), h=0}(0)
 *   [4] sum S_2^{(da), h!=0}(0)
 *   [5] sum S_2^{(da), diag_b2}(0)
 *   [6] sum S_2^{(da), R=0}(0) (r1 = r2 in P R = a2^(1) b2^(1) - a2^(2) b2^(2))
 *   [7] mean active dual-truncated fraction q^{-d_k} across active h modes
 */
void eval_kloosterman_completion_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const double *c_II_all,
    int nr, const int *A_list, int nc, const int *B_list, int max_nc_sample,
    double *out_kloo
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
    int half_m2 = m2 / 2;
    int cd1 = q_pows[d1];
    int n_b_use = (nc < max_nc_sample) ? nc : max_nc_sample;
    double inv_m2 = 1.0 / (double)m2;
    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;

    double *cos_t = (double *)malloc((size_t)p * sizeof(double));
    double *sin_t = (double *)malloc((size_t)p * sizeof(double));
    for (int t = 0; t < p; t++) {
        cos_t[t] = cos(two_pi_over_p * (double)t);
        sin_t[t] = sin(two_pi_over_p * (double)t);
    }
    double *C1 = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    for (int x = 0; x < q; x++) {
        for (int a = 0; a < q; a++) {
            int trv = g_ff.tr[g_ff.mul[x][a]];
            C1[x * q + a] = cos_t[trv];
            S1[x * q + a] = -sin_t[trv];
        }
    }

    int *d_list_idx = (int *)malloc((size_t)(1 + q) * sizeof(int));
    int *d_list_deg = (int *)malloc((size_t)(1 + q) * sizeof(int));
    int *d_list_mu  = (int *)malloc((size_t)(1 + q) * sizeof(int));
    int n_d = 0;
    d_list_idx[n_d] = 0; d_list_deg[n_d] = 0; d_list_mu[n_d] = 1; n_d++;
    for (int ci = 0; ci < q; ci++) {
        d_list_idx[n_d] = ci; d_list_deg[n_d] = 1; d_list_mu[n_d] = (int)mu_all[q + ci]; n_d++;
    }

    double max_kloo_err = 0.0, max_dual_err = 0.0;
    double tot_s2 = 0.0, tot_s2_h0 = 0.0, tot_s2_hnz = 0.0, tot_s2_diag = 0.0, tot_s2_r0 = 0.0;
    double sum_act_frac = 0.0;
    int64_t cnt_act = 0;

    #pragma omp parallel reduction(max:max_kloo_err,max_dual_err) reduction(+:tot_s2,tot_s2_h0,tot_s2_hnz,tot_s2_diag,tot_s2_r0,sum_act_frac,cnt_act)
    {
        double *wt_u = (double *)malloc((size_t)cd1 * sizeof(double));
        double *kl_re = (double *)malloc((size_t)cd1 * sizeof(double));
        double *kl_im = (double *)malloc((size_t)cd1 * sizeof(double));
        double *Ah_d_re = (double *)malloc((size_t)cd1 * sizeof(double));
        double *Ah_d_im = (double *)malloc((size_t)cd1 * sizeof(double));
        uint8_t *active_h = (uint8_t *)malloc((size_t)cd1 * sizeof(uint8_t));
        int *b2_u = (int *)malloc((size_t)q_pows[m2] * sizeof(int));
        int *lp_map = (int *)malloc((size_t)cd1 * sizeof(int));

        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < n_b_use; bi++) {
            int B[24] = {0}, idx2 = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;

            for (int ai = 0; ai < nr; ai++) {
                int P[24] = {0}, idx1 = A_list[ai];
                for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
                P[d1] = 1;

                int g[24], s[24], ds = -1;
                if (p_xgcd(P, d1, B, d2, g, s, &ds) != 0) continue;
                int H_mod[24] = {0}, dHm = -1;
                p_divmod(h_c, dh, P, d1, NULL, NULL, H_mod, &dHm);
                int B_inv[24] = {0}, dBi = -1;
                if (!p_inv_mod(B, d2, P, d1, B_inv, &dBi)) continue;

                /* Build bilinear residue table C_P[a][b] = (T^{a+b} mod P)_{d1-1} and lp_map[u] */
                int CP[8][8];
                for (int a = 0; a < d1; a++) {
                    for (int b = 0; b < d1; b++) {
                        int mon[24] = {0}, rem_m[24] = {0}, dr_m = -1;
                        mon[a + b] = 1;
                        p_divmod(mon, a + b, P, d1, NULL, NULL, rem_m, &dr_m);
                        CP[a][b] = (dr_m >= d1 - 1) ? rem_m[d1 - 1] : 0;
                    }
                }
                for (int ui = 0; ui < cd1; ui++) {
                    int uc[8], tu = ui;
                    for (int b = 0; b < d1; b++) { uc[b] = tu % q; tu /= q; }
                    int vidx = 0, pw = 1;
                    for (int a = 0; a < d1; a++) {
                        int acc = 0;
                        for (int b = 0; b < d1; b++) {
                            if (CP[a][b] && uc[b]) acc = g_ff.add[acc][g_ff.mul[CP[a][b]][uc[b]]];
                        }
                        vidx += acc * pw;
                        pw *= q;
                    }
                    lp_map[ui] = vidx;
                }

                /* u0 = H * B^{-1} mod P */
                int u0_raw[24] = {0}, u0[24] = {0}, du0 = -1;
                if (dHm >= 0 && dBi >= 0) {
                    for (int i = 0; i <= dHm; i++) if (H_mod[i]) {
                        for (int j = 0; j <= dBi; j++) if (B_inv[j]) {
                            u0_raw[i + j] = g_ff.add[u0_raw[i + j]][g_ff.mul[H_mod[i]][B_inv[j]]];
                        }
                    }
                    p_divmod(u0_raw, dHm + dBi, P, d1, NULL, NULL, u0, &du0);
                }

                for (int da = 2; da <= half_m2; da++) {
                    int db = m2 - da, ca = q_pows[da], cb = q_pows[db];

                    /* Direct AP sum and R=0 (r1=r2) check via Q2 mod P == u0 */
                    double s_dir = 0.0, s_diag_b2 = 0.0;
                    double *r_acc = (double *)calloc((size_t)q_pows[dr], sizeof(double));
                    memset(wt_u, 0, (size_t)cd1 * sizeof(double));

                    for (int b2i = 0; b2i < cb; b2i++) {
                        int lv = (int)lam_all[cb + b2i];
                        b2_u[b2i] = -1;
                        if (!lv) continue;
                        int b2c[24];
                        idx_to_monic(db, b2i, b2c);
                        int b2inv[24] = {0}, db2i = -1;
                        if (!p_inv_mod(b2c, db, P, d1, b2inv, &db2i)) continue;

                        /* target_a2 = u0 * b2^{-1} mod P */
                        int ta_raw[24] = {0}, ta[24] = {0}, dta = -1;
                        if (du0 >= 0 && db2i >= 0) {
                            for (int i = 0; i <= du0; i++) if (u0[i]) {
                                for (int j = 0; j <= db2i; j++) if (b2inv[j]) {
                                    ta_raw[i + j] = g_ff.add[ta_raw[i + j]][g_ff.mul[u0[i]][b2inv[j]]];
                                }
                            }
                            p_divmod(ta_raw, du0 + db2i, P, d1, NULL, NULL, ta, &dta);
                        }
                        int target_idx = poly_to_idx(ta, d1);
                        b2_u[b2i] = target_idx;
                        wt_u[target_idx] += (double)lv;
                    }

                    for (int a2i = 0; a2i < ca; a2i++) {
                        double cv = c_II_all[ca + a2i];
                        if (cv == 0.0) continue;
                        int a2c[24], a2m[24] = {0}, da2m = -1;
                        idx_to_monic(da, a2i, a2c);
                        p_divmod(a2c, da, P, d1, NULL, NULL, a2m, &da2m);
                        int a2m_idx = poly_to_idx(a2m, d1);
                        for (int b2i = 0; b2i < cb; b2i++) {
                            if (b2_u[b2i] != a2m_idx) continue;
                            double lv = (double)lam_all[cb + b2i];
                            double contrib = -cv * lv * inv_m2;
                            s_dir += contrib;
                            s_diag_b2 += contrib * contrib;
                            int q2i = p_mul_monic_pre_idx(da, a2c, db, b2i);
                            /* Find r(Q2) mod q^dr: Q2 = Q2* + P r, wait at xi=0 we want exact r = T^m - quo((H-P'Q2)/P, P') */
                            int q2c[24];
                            idx_to_monic(m2, q2i, q2c);
                            int pq2[24] = {0};
                            for (int i = 0; i <= d2; i++) if (B[i]) {
                                for (int j = 0; j <= m2; j++) if (q2c[j]) {
                                    pq2[i + j] = g_ff.add[pq2[i + j]][g_ff.mul[B[i]][q2c[j]]];
                                }
                            }
                            int diff_h[24] = {0};
                            for (int k = 0; k <= n; k++) {
                                int hv = (k <= dh) ? h_c[k] : 0;
                                diff_h[k] = g_ff.sub[hv][pq2[k]];
                            }
                            int ddif = p_deg(diff_h, n + 1);
                            int q1c[24] = {0}, dq1c = -1;
                            p_divmod(diff_h, ddif, P, d1, q1c, &dq1c, NULL, NULL);
                            int quoc[24] = {0}, dquoc = -1;
                            p_divmod(q1c, dq1c, B, d2, quoc, &dquoc, NULL, NULL);
                            int rc[24] = {0};
                            for (int k = 0; k < dr; k++) rc[k] = g_ff.neg[(k <= dquoc) ? quoc[k] : 0];
                            int ri_v = poly_to_idx(rc, dr);
                            r_acc[ri_v] += contrib;
                        }
                    }
                    double s_r0 = 0.0;
                    for (int ri_v = 0; ri_v < q_pows[dr]; ri_v++) s_r0 += r_acc[ri_v] * r_acc[ri_v];
                    free(r_acc);

                    /* Dual truncation support of A_hat(h) & exact A_hat(h) check */
                    memset(Ah_d_re, 0, (size_t)cd1 * sizeof(double));
                    memset(Ah_d_im, 0, (size_t)cd1 * sizeof(double));
                    memset(active_h, 0, (size_t)cd1 * sizeof(uint8_t));
                    int n_act = 0;

                    for (int di_k = 0; di_k < n_d; di_k++) {
                        int dg = d_list_deg[di_k], dk = da - dg, md = d_list_mu[di_k];
                        if (dk < 0 || md == 0) continue;
                        int dc_poly[24];
                        idx_to_monic(dg, d_list_idx[di_k], dc_poly);
                        double qdk = (double)q_pows[dk];

                        for (int hi = 0; hi < cd1; hi++) {
                            int hc[24] = {0}, t = hi;
                            for (int k = 0; k < d1; k++) { hc[k] = t % q; t /= q; }
                            int dhh = p_deg(hc, d1);
                            int prod[24] = {0}, rem_hd[24] = {0}, dr_hd = -1;
                            if (dhh >= 0) {
                                for (int i = 0; i <= dhh; i++) if (hc[i]) {
                                    for (int j = 0; j <= dg; j++) if (dc_poly[j]) {
                                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[hc[i]][dc_poly[j]]];
                                    }
                                }
                                p_divmod(prod, dhh + dg, P, d1, NULL, NULL, rem_hd, &dr_hd);
                            }
                            if (dr_hd < d1 - dk) {
                                if (!active_h[hi]) { active_h[hi] = 1; n_act++; }
                                /* psi_P(h * d * T^{dk}) = exp(2pi i / p * Tr((rem_hd * T^{dk} mod P)_{d1-1})) */
                                int shifted[24] = {0}, rem_sh[24] = {0}, dr_sh = -1;
                                if (dr_hd >= 0) {
                                    for (int k = 0; k <= dr_hd; k++) shifted[k + dk] = rem_hd[k];
                                    p_divmod(shifted, dr_hd + dk, P, d1, NULL, NULL, rem_sh, &dr_sh);
                                }
                                int c_top = (dr_sh >= d1 - 1) ? rem_sh[d1 - 1] : 0;
                                int trv = g_ff.tr[c_top];
                                Ah_d_re[hi] += (double)md * qdk * cos_t[trv];
                                Ah_d_im[hi] += (double)md * qdk * sin_t[trv];
                            }
                        }
                    }

                    /* Fast Kloosterman sum via linear map lp_map + separable V_{d1}-DFT */
                    memset(kl_re, 0, (size_t)cd1 * sizeof(double));
                    memset(kl_im, 0, (size_t)cd1 * sizeof(double));
                    for (int ui = 0; ui < cd1; ui++) {
                        if (wt_u[ui] != 0.0) kl_re[lp_map[ui]] += wt_u[ui];
                    }
                    vm_dft_separable(d1, cd1, q_pows, C1, S1, kl_re, kl_im);

                    /* Optional direct A_hat(h) verification on bi == 0 (fast subset when cd1 >= 729) */
                    if (bi == 0 && (cd1 <= 343 || ai < 32)) {
                        for (int hi = 0; hi < cd1; hi++) {
                            if (cd1 > 343 && (hi & 3)) continue;
                            int hc[24] = {0}, t = hi;
                            for (int k = 0; k < d1; k++) { hc[k] = t % q; t /= q; }
                            int dhh = p_deg(hc, d1);
                            double ar = 0.0, aim = 0.0;
                            for (int a2i = 0; a2i < ca; a2i++) {
                                double cv = c_II_all[ca + a2i];
                                if (cv == 0.0) continue;
                                int a2c[24], prod[24] = {0}, rem[24] = {0}, drp = -1;
                                idx_to_monic(da, a2i, a2c);
                                if (dhh >= 0) {
                                    for (int i = 0; i <= dhh; i++) if (hc[i]) {
                                        for (int j = 0; j <= da; j++) if (a2c[j]) {
                                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[hc[i]][a2c[j]]];
                                        }
                                    }
                                    p_divmod(prod, dhh + da, P, d1, NULL, NULL, rem, &drp);
                                }
                                int c_top = (drp >= d1 - 1) ? rem[d1 - 1] : 0;
                                int trv = g_ff.tr[c_top];
                                ar  += cv * cos_t[trv];
                                aim += cv * sin_t[trv];
                            }
                            double derr = fabs(ar - Ah_d_re[hi]) + fabs(aim - Ah_d_im[hi]);
                            if (derr > max_dual_err) max_dual_err = derr;
                        }
                    }

                    double kloo_re = 0.0, kloo_im = 0.0, h0_re = 0.0, hnz_re = 0.0;
                    for (int hi = 0; hi < cd1; hi++) {
                        if (!active_h[hi]) continue;
                        double kr = kl_re[hi], ki = kl_im[hi];
                        double term_re = -(kr * Ah_d_re[hi] - ki * Ah_d_im[hi]) * inv_m2 / (double)cd1;
                        double term_im = -(kr * Ah_d_im[hi] + ki * Ah_d_re[hi]) * inv_m2 / (double)cd1;
                        kloo_re += term_re;
                        kloo_im += term_im;
                        if (hi == 0) h0_re += term_re;
                        else hnz_re += term_re;
                    }
                    double kerr = fabs(kloo_re - s_dir) + fabs(kloo_im);
                    if (kerr > max_kloo_err) max_kloo_err = kerr;

                    tot_s2 += s_dir * s_dir;
                    tot_s2_h0 += h0_re * h0_re;
                    tot_s2_hnz += hnz_re * hnz_re;
                    tot_s2_diag += s_diag_b2;
                    tot_s2_r0 += s_r0;
                    sum_act_frac += (double)n_act / (double)cd1;
                    cnt_act += 1;
                }
            }
        }
        free(wt_u); free(kl_re); free(kl_im); free(Ah_d_re); free(Ah_d_im); free(active_h); free(b2_u); free(lp_map);
    }

    out_kloo[0] = max_kloo_err;
    out_kloo[1] = max_dual_err;
    out_kloo[2] = tot_s2;
    out_kloo[3] = tot_s2_h0;
    out_kloo[4] = tot_s2_hnz;
    out_kloo[5] = tot_s2_diag;
    out_kloo[6] = tot_s2_r0;
    out_kloo[7] = (cnt_act > 0) ? (sum_act_frac / (double)cnt_act) : 0.0;

    free(cos_t); free(sin_t); free(C1); free(S1);
    free(d_list_idx); free(d_list_deg); free(d_list_mu);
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

    def poly_inv_mod(self, a: Sequence[int], mod_p: Sequence[int]) -> List[int]:
        g, s, _ = self.poly_xgcd(a, mod_p)
        assert len(g) == 1
        _, rem = self.poly_divmod(s, mod_p)
        return rem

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


class MultiFieldBfiDispEngine:
    """Manages compiled C99 + OpenMP DLL inside `tempfile.TemporaryDirectory()`."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp216_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng216.c")
        dll_path = os.path.join(self._tmpdir, "eng216.dll")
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
        self._proj_cache: Dict[Tuple[int, int, Tuple[int, ...], Tuple[int, ...]], Tuple[int, Any]] = {}
        self._h_cache: Dict[Tuple[int, int, int, int, str], List[int]] = {}
        self._pidx_cache: Dict[Tuple[int, int, str, Tuple[int, ...]], Tuple[List[int], Any]] = {}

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
        L.build_c0_cop_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, u8_p, d_p, d_p,
        ]
        L.eval_col_dcol_qu_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_bfi_dispersion_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, u8_p, i32_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, d_p, ctypes.c_int, d_p,
        ]
        L.eval_kloosterman_completion_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            i8_p, i32_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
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

    def get_packed_projectors(
        self, ff: FiniteFieldPy, d: int, idx_list: Sequence[int], H_div: Sequence[int] | None, tag: str
    ) -> Tuple[int, Any]:
        key = (ff.q, d, (len(idx_list), idx_list[0] if idx_list else -1, hash(tag)), tuple(H_div) if H_div else ())
        if key in self._proj_cache:
            return self._proj_cache[key]
        bas = build_p_projectors(ff, d, idx_list, H_div)
        k = len(bas)
        c_buf = pack_c_basis(k, len(idx_list), bas)
        self._proj_cache[key] = (k, c_buf)
        return k, c_buf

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


def rough_monic_indices_fast(eng: MultiFieldBfiDispEngine, sv: Dict[str, Any], q: int, d: int, D0: int) -> List[int]:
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
    eng: MultiFieldBfiDispEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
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
    eng: MultiFieldBfiDispEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    p_mode: str, w1_ptr: Any, w2_ptr: Any, compute_iii: bool = True,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    qp = sv["q_pows"]
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, cB = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    nr, nc = len(A1), len(B1)
    cm = qp[m_deg]

    k1, BL_c = eng.get_packed_projectors(ff, d1, A1, H, p_mode)
    k2, BR_c = eng.get_packed_projectors(ff, d2, B1, H, "R1_d2")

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

    raw_l = list(col_raw)
    qu_l = list(col_qu)
    iii_l = list(col_iii) if col_iii is not None else qu_l
    dg_raw_l = list(diag_raw)
    dg_qu_l = list(diag_qu)
    dg_iii_l = list(diag_iii) if diag_iii is not None else dg_qu_l
    dcol_l = list(dcol_dir)

    fh_raw = [sum(raw_l[xi * nc:(xi + 1) * nc]) for xi in range(cm)]
    fh_qu = [sum(qu_l[xi * nc:(xi + 1) * nc]) for xi in range(cm)]
    fh_iii = [sum(iii_l[xi * nc:(xi + 1) * nc]) for xi in range(cm)] if col_iii is not None else fh_qu

    t0_raw = sum(dg_raw_l)
    t0_qu = sum(dg_qu_l)
    t0_iii = sum(dg_iii_l)
    mnD_raw = t0_raw / max(1, nc)
    mnD_qu = t0_qu / max(1, nc)
    mnD_iii = t0_iii / max(1, nc)

    dcol_match_err = max(abs(raw_l[bi] - dcol_l[bi]) for bi in range(nc))
    parseval_raw_err = abs(sum(fh_raw) / cm - t0_raw) / max(1e-30, t0_raw)
    parseval_iii_err = abs(sum(fh_iii) / cm - t0_iii) / max(1e-30, t0_iii)

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m1": y1, "m2": y2, "tgt": h_mode, "p_mode": p_mode,
        "cm": cm, "nr": nr, "nc": nc, "n_cop": int(round(float(stats[3]))),
        "col_max_qnm": max(raw_l) / q_nm,
        "col_0_max_qnm": max(raw_l[:nc]) / q_nm,
        "col_nz_max_qnm": (max(raw_l[nc:]) if cm > 1 else max(raw_l[:nc])) / q_nm,
        "col_max_qd1m": max(raw_l) / q_d1m,
        "col_0_max_qd1m": max(raw_l[:nc]) / q_d1m,
        "col_nz_max_qd1m": (max(raw_l[nc:]) if cm > 1 else max(raw_l[:nc])) / q_d1m,
        "col_qu_max_qd1m": max(qu_l) / q_d1m,
        "col_qu_0_qd1m": max(qu_l[:nc]) / q_d1m,
        "col_iii_max_qnm": max(iii_l) / q_nm,
        "col_iii_max_qd1m": max(iii_l) / q_d1m,
        "col_iii_0_max_qd1m": max(iii_l[:nc]) / q_d1m,
        "col_iii_nz_max_qd1m": (max(iii_l[nc:]) if cm > 1 else max(iii_l[:nc])) / q_d1m,
        "col_over_mnD": max(raw_l) / max(1e-30, mnD_raw),
        "col_qu_over_mnD": max(qu_l) / max(1e-30, mnD_qu),
        "col_iii_over_mnD": max(iii_l) / max(1e-30, mnD_iii),
        "mnD_qd1m": mnD_raw / q_d1m,
        "Fhat_0_t0": fh_raw[0] / max(1e-30, t0_raw),
        "Fhat_max_t0": max(fh_raw) / max(1e-30, t0_raw),
        "Fhat_qu_max_t0": max(fh_qu) / max(1e-30, t0_qu),
        "Fhat_iii_max_t0": max(fh_iii) / max(1e-30, t0_iii),
        "dcol_match_err": dcol_match_err,
        "parseval_raw_err": parseval_raw_err,
        "parseval_iii_err": parseval_iii_err,
        "_raw_l": raw_l, "_iii_l": iii_l, "_qu_l": qu_l, "_dg_raw_l": dg_raw_l,
    }


def run_bfi_dispersion(
    eng: MultiFieldBfiDispEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    p_mode: str, w1_ptr: Any, w2_ptr: Any, w2_tag: str,
    q2_mask: Any = None, compute_b2_split: bool = True,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, cB = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    nr, nc = len(A1), len(B1)

    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2_ptr, w2_tag)
    c0_A = (ctypes.c_double * nr)(*[float(c0_all[idx]) for idx in A1])
    k1, BL_c = eng.get_packed_projectors(ff, d1, A1, H, p_mode)

    st = (ctypes.c_double * 32)()
    eng.lib.eval_bfi_dispersion_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w1_ptr, w2_ptr, q2_mask, sv["lam"], vg2["c_II"],
        nr, cA, nc, cB, c0_A, k1, BL_c, 1 if compute_b2_split else 0, st
    )

    q_m2 = float(q ** y2)
    mnD = float(st[12])
    t0 = float(st[13])
    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m1": y1, "m2": y2, "tgt": h_mode, "p_mode": p_mode,
        "S2_max_qm2": float(st[0]) / q_m2,
        "S2_0_qm2": float(st[1]) / q_m2,
        "S2_nz_qm2": float(st[2]) / q_m2,
        "S2_mean_qm2": float(st[3]) / q_m2,
        "Vcop_max_qm2": float(st[4]) / q_m2,
        "Vcop_0_qm2": float(st[5]) / q_m2,
        "bfi_alg_err": float(st[6]),
        "Vmean_max_qm2": float(st[7]) / q_m2,
        "Vmean_0_qm2": float(st[8]) / q_m2,
        "Vqu_max_qm2": float(st[9]) / q_m2,
        "Vqu_0_qm2": float(st[10]) / q_m2,
        "Diag_max_qm2": float(st[11]) / q_m2,
        "mnD_qm2": mnD / q_m2,
        "t0": t0,
        "S2_over_mnD": float(st[0]) / max(1e-30, mnD),
        "Vcop_over_mnD": float(st[4]) / max(1e-30, mnD),
        "Vmean_over_mnD": float(st[7]) / max(1e-30, mnD),
        "Vqu_over_mnD": float(st[9]) / max(1e-30, mnD),
        "Fh_max_t0": float(st[14]) / max(1e-30, t0),
        "Fh_0_t0": float(st[15]) / max(1e-30, t0),
        "Fh_nz_t0": float(st[16]) / max(1e-30, t0),
        "Fh_qu_t0": float(st[17]) / max(1e-30, t0),
        "Offr_over_mnD": float(st[18]) / max(1e-30, mnD),
        "S2da_max_qm2": float(st[19]) / q_m2,
        "S2da_diag_max_qm2": float(st[20]) / q_m2,
        "S2da_off_max_qm2": float(st[21]) / q_m2,
        "S2da_mean_qm2": float(st[22]) / q_m2,
        "S2da_diag_mean_qm2": float(st[23]) / q_m2,
        "S2da_off_mean_qm2": float(st[24]) / q_m2,
        "S2da_rat_mean": float(st[22]) / max(1e-30, float(st[23])),
        "S2da_off_rat_mean": float(st[24]) / max(1e-30, float(st[23])),
        "S2da_0_rat": float(st[25]) / max(1e-30, float(st[26])),
        "S2da_le_max_qm2": float(st[28]) / q_m2,
        "S2da_le_diag_qm2": float(st[29]) / q_m2,
        "parseval_err": float(st[30]),
        "n_cop": int(round(float(st[31]))),
    }


def run_kloosterman_completion(
    eng: MultiFieldBfiDispEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    p_mode: str, max_nc_sample: int = 4,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y2 = n - d2
    sv = eng.get_sieve(q, max(n - d1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, cB = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    nr, nc = len(A1), len(B1)
    out = (ctypes.c_double * 8)()
    eng.lib.eval_kloosterman_completion_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        sv["mu"], sv["lam"], vg2["c_II"], nr, cA, nc, cB, max_nc_sample, out
    )
    tot_s2 = float(out[2])
    tot_dg = max(1e-30, float(out[5]))
    return {
        "kloo_match_err": float(out[0]),
        "dual_trunc_err": float(out[1]),
        "tot_s2": tot_s2,
        "h0_frac": float(out[3]) / max(1e-30, tot_s2),
        "hnz_over_diag": float(out[4]) / tot_dg,
        "s2_over_diag": tot_s2 / tot_dg,
        "r0_over_diag": float(out[6]) / tot_dg,
        "active_h_frac": float(out[7]),
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 28 Checks) & Finite-Field Exactness
# ---------------------------------------------------------------------------

def exact_qomega_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
    """Exact p-th root-of-unity value conj(psi_a(b)) in Q(zeta_p) basis."""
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


def exact_psi_P(ff: FiniteFieldPy, h_c: Sequence[int], z_c: Sequence[int], P_c: Sequence[int], d1: int) -> Tuple[Fraction, ...]:
    """Exact additive character psi_P(h * z) = exp(2pi i / p * Tr((h*z mod P)_{d1-1})) in Q(zeta_p)."""
    assert ff.a == 1
    p = ff.p
    _, rem = ff.poly_divmod(ff.poly_mul(h_c, z_c), P_c)
    c_top = rem[d1 - 1] if len(rem) >= d1 else 0
    e = c_top % p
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


def exact_fraction_f3_unw1_bfi_audit(
    eng: MultiFieldBfiDispEngine, n: int, d1: int, d2: int, h_mode: str = "H_nw"
) -> Dict[str, Any]:
    """Exact Fraction + Q(omega) audit on F_3 for col^{(unw1)}, monic relaxation,
    Q_U centering, BFI V = S2 - 2 S1 + S0, b2 diag/off, and Kloosterman completion."""
    ff = FiniteFieldPy(3)
    p = 3
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(3, max(y1, y2, 5))
    qp = sv["q_pows"]
    vg2 = eng.get_vaughan_weights(3, y2, 1, 1)
    c_II_all = vg2["c_II"]
    wII2_q = [Fraction(round(float(vg2["w_II"][i]) * y2), y2) for i in range(qp[y2])]
    assert all(abs(float(wII2_q[i]) - float(vg2["w_II"][i])) < 1e-12 for i in range(qp[y2]))

    H = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
    B1 = rough_monic_indices_fast(eng, sv, 3, d2, 1)
    A_irr = select_p_indices(eng, ff, sv, 3, d1, "I_d1", H)
    A_r1  = select_p_indices(eng, ff, sv, 3, d1, "R1_d1", H)
    A_copH = select_p_indices(eng, ff, sv, 3, d1, "M_copH", H)
    A_all = select_p_indices(eng, ff, sv, 3, d1, "M_all", H)
    cm = qp[m_deg]
    zero_cyc = (Fraction(0, 1), Fraction(0, 1))
    one_cyc = (Fraction(1, 1), Fraction(0, 1))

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

    ap_congr_eq_ok = True
    phase_quo_ok = True
    positivity_chain_ok = True
    qu_centering_ok = True
    bfi_alg_ok = True
    vaughan_mean0_ok = (sum(wII2_q) == 0)
    b2_diag_off_ok = True
    p_div_diff_ok = True
    kloo_exact_ok = True
    dual_trunc_ok = True
    da_gt_d1_vanish_ok = True

    # Build M_hat[xi][ai][bi] for ALL monics A_all and compare against direct AP Q_2 === H(P')^{-1} (mod P)
    nr_all, nc = len(A_all), len(B1)
    S_all = [[[(Fraction(0, 1), Fraction(0, 1)) for _ in range(nc)] for _ in range(nr_all)] for _ in range(cm)]
    K_all = [[Fraction(0, 1) for _ in range(nc)] for _ in range(nr_all)]

    for ai, a_idx in enumerate(A_all):
        Ap = ff.monic_to_coeffs(d1, a_idx)
        for bi, b_idx in enumerate(B1):
            Bp = ff.monic_to_coeffs(d2, b_idx)
            if len(ff.poly_gcd(Ap, Bp)) != 1:
                continue

            # Method 1: (P, r) parameterization as in col^{(unw1)}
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
            f_vec: List[Fraction] = []
            for ri in range(cm):
                rp = ff.deg_lt_to_coeffs(m_deg, ri)
                q2p = ff.poly_add(q2s, ff.poly_mul(Ap, rp))
                q2i = ff.coeffs_to_idx(q2p, y2)
                f_vec.append(wII2_q[q2i])
                K_all[ai][bi] += wII2_q[q2i]
            fh_pr = dft_qcyc(f_vec)

            # Method 2: Direct congruence Q_2 in M_{m2} with P' Q_2 === H (mod P)
            # Check Q_1 = (H - P' Q_2)/P automatically monic of deg m_1 and r = T^m - quo(Q_1, P')
            Bp_inv = ff.poly_inv_mod(Bp, Ap)
            _, target_u = ff.poly_divmod(ff.poly_mul(H, Bp_inv), Ap)
            quo_q2s, _ = ff.poly_divmod(q2s, Ap)
            u0 = ff.poly_sub(quo_q2s, [0] * m_deg + [1])

            fh_ap = [zero_cyc] * cm
            for q2i in range(qp[y2]):
                Q2p = ff.monic_to_coeffs(y2, q2i)
                _, rem_p = ff.poly_divmod(Q2p, Ap)
                if rem_p != target_u:
                    continue
                diff_h = ff.poly_sub(H, ff.poly_mul(Bp, Q2p))
                Q1p, r_p = ff.poly_divmod(diff_h, Ap)
                if r_p or len(Q1p) != y1 + 1 or Q1p[-1] != 1:
                    ap_congr_eq_ok = False
                    continue
                quo_q1, _ = ff.poly_divmod(Q1p, Bp)
                r_p_rec = ff.poly_sub([0] * m_deg + [1], quo_q1)
                quo_q2, _ = ff.poly_divmod(Q2p, Ap)
                q2_tm = ff.poly_sub(quo_q2, [0] * m_deg + [1])
                w2v = wII2_q[q2i]
                for xi in range(cm):
                    xp = ff.deg_lt_to_coeffs(m_deg, xi)
                    ch_r = exact_qomega_char(ff, xp, r_p_rec, m_deg)
                    fh_ap[xi] = qcyc_add(fh_ap[xi], qcyc_scale(w2v, ch_r))
                    # Verify phase factorization: e_m(xi * r) == e_m(-xi * u0) * e_m(xi * (quo(Q2, P) - T^m))
                    ch_u0 = exact_qomega_char(ff, xp, [ff.neg[c] for c in u0] + [0] * max(0, m_deg - len(u0)), m_deg)
                    ch_q2 = exact_qomega_char(ff, xp, q2_tm, m_deg)
                    if qcyc_mul(ch_u0, ch_q2, p) != ch_r:
                        phase_quo_ok = False

            for xi in range(cm):
                S_all[xi][ai][bi] = fh_pr[xi]
                if fh_pr[xi] != fh_ap[xi]:
                    ap_congr_eq_ok = False

    # Positivity chain: col_I <= col_R1 <= col_copH <= col_all
    set_irr = set(A_irr)
    set_r1 = set(A_r1)
    set_copH = set(A_copH)
    for bi in range(nc):
        for xi in range(cm):
            c_irr = sum(qcyc_norm2(S_all[xi][ai][bi], p) for ai, idx in enumerate(A_all) if idx in set_irr)
            c_r1 = sum(qcyc_norm2(S_all[xi][ai][bi], p) for ai, idx in enumerate(A_all) if idx in set_r1)
            c_cop = sum(qcyc_norm2(S_all[xi][ai][bi], p) for ai, idx in enumerate(A_all) if idx in set_copH)
            c_all = sum(qcyc_norm2(S_all[xi][ai][bi], p) for ai in range(nr_all))
            if not (c_irr <= c_r1 <= c_cop <= c_all):
                positivity_chain_ok = False

    # Q_U centering & BFI V = S2 - 2 Re(S1) + S0 on A_copH and A_all
    for A_sub in (A_copH, A_all):
        pos_map = {idx: k for k, idx in enumerate(A_all)}
        nr_s = len(A_sub)
        Q_U = exact_proj_Q(d1, A_sub)
        P_U = [[Fraction(1 if i == j else 0, 1) - Q_U[i][j] for j in range(nr_s)] for i in range(nr_s)]

        # Precompute c0_cop(P) for each P in A_sub
        c0_cop = []
        for idx in A_sub:
            P_c = ff.monic_to_coeffs(d1, idx)
            phi_p = 0
            cop_s = Fraction(0, 1)
            for q2i in range(qp[y2]):
                Q2p = ff.monic_to_coeffs(y2, q2i)
                if len(ff.poly_gcd(Q2p, P_c)) == 1:
                    cop_s += wII2_q[q2i]
            # Exact phi(P)
            for r_i in range(qp[d1]):
                rc = ff.deg_lt_to_coeffs(d1, r_i)
                if len(ff.poly_gcd(rc, P_c)) == 1:
                    phi_p += 1
            c0_cop.append(cop_s / Fraction(phi_p, 1))

        for bi in range(nc):
            # Check (K^T Q_U K)_{bi, bi} == col^{(Q_U)}(bi, 0)
            k_vec = [K_all[pos_map[idx]][bi] for idx in A_sub]
            qu_k = [sum(Q_U[i][j] * k_vec[j] for j in range(nr_s)) for i in range(nr_s)]
            dcol_qu_dir = sum(x * x for x in qu_k)

            for xi in range(cm):
                s_vec = [S_all[xi][pos_map[idx]][bi] for idx in A_sub]
                qu_s = [zero_cyc] * nr_s
                pu_s = [zero_cyc] * nr_s
                for i in range(nr_s):
                    a1, a2 = zero_cyc, zero_cyc
                    for j in range(nr_s):
                        if Q_U[i][j] != 0:
                            a1 = qcyc_add(a1, qcyc_scale(Q_U[i][j], s_vec[j]))
                        if P_U[i][j] != 0:
                            a2 = qcyc_add(a2, qcyc_scale(P_U[i][j], s_vec[j]))
                    qu_s[i], pu_s[i] = a1, a2
                s2 = sum(qcyc_norm2(x, p) for x in s_vec)
                v_qu = sum(qcyc_norm2(x, p) for x in qu_s)
                norm_pu = sum(qcyc_norm2(x, p) for x in pu_s)
                if v_qu != s2 - norm_pu or v_qu > s2:
                    qu_centering_ok = False
                if xi == 0 and v_qu != dcol_qu_dir:
                    qu_centering_ok = False

                # BFI dispersion V = S2 - 2 Re(S1) + S0 for both c0_cop and c_mean
                m_vec = [(c0_cop[i], Fraction(0, 1)) if xi == 0 else zero_cyc for i in range(nr_s)]
                v_dir = sum(qcyc_norm2(qcyc_sub(s_vec[i], m_vec[i]), p) for i in range(nr_s))
                s1_re = Fraction(0, 1)
                for i in range(nr_s):
                    prod_c = qcyc_mul(s_vec[i], qcyc_conj(m_vec[i], p), p)
                    # Re(prod) in Q(zeta_3): 1 -> 1, zeta_3 -> -1/2, so a + b*(-1/2)
                    s1_re += prod_c[0] - prod_c[1] * Fraction(1, 2)
                s0 = sum(qcyc_norm2(m_vec[i], p) for i in range(nr_s))
                if v_dir != s2 - 2 * s1_re + s0:
                    bfi_alg_ok = False

                # Constant mean c_mean
                sum_s = zero_cyc
                for sv_i in s_vec:
                    sum_s = qcyc_add(sum_s, sv_i)
                c_mn = qcyc_scale(Fraction(1, nr_s), sum_s)
                v_mn = sum(qcyc_norm2(qcyc_sub(s_vec[i], c_mn), p) for i in range(nr_s))
                if v_mn != s2 - Fraction(nr_s, 1) * qcyc_norm2(c_mn, p) or v_mn < v_qu:
                    qu_centering_ok = False

    # Diagonal b2^(1)=b2^(2) vs Off-diagonal b2^(1)!=b2^(2) & Kloosterman completion on sample P'
    for bi in range(min(nc, 2)):
        Bp = ff.monic_to_coeffs(d2, B1[bi])
        for ai, a_idx in enumerate(A_copH[:min(len(A_copH), 4)]):
            Ap = ff.monic_to_coeffs(d1, a_idx)
            if len(ff.poly_gcd(Ap, Bp)) != 1:
                continue
            Bp_inv = ff.poly_inv_mod(Bp, Ap)
            _, u_H = ff.poly_divmod(ff.poly_mul(H, Bp_inv), Ap)

            for da in range(2, y2 - 1):
                db = y2 - da
                ca, cb = qp[da], qp[db]
                # Check Vaughan da > d1 vanishing for D_0(P) == 1
                if da >= d1 + 1 and a_idx in set_r1:
                    s_da0 = Fraction(0, 1)
                    for a2i in range(ca):
                        c_a2 = Fraction(int(round(float(c_II_all[ca + a2i]))), 1)
                        if c_a2 == 0:
                            continue
                        a2c = ff.monic_to_coeffs(da, a2i)
                        for b2i in range(cb):
                            lv = Fraction(int(sv["lam"][cb + b2i]), 1)
                            if lv == 0:
                                continue
                            b2c = ff.monic_to_coeffs(db, b2i)
                            q2c = ff.poly_mul(a2c, b2c)
                            if ff.poly_divmod(q2c, Ap)[1] == u_H:
                                s_da0 += Fraction(-1, y2) * c_a2 * lv
                    if s_da0 != 0:
                        da_gt_d1_vanish_ok = False

                if da > y2 // 2:
                    continue
                # Check b2^(1) = b2^(2) vs b2^(1) != b2^(2) and P | (a2^(1) b2^(1) - a2^(2) b2^(2))
                hits = []
                s_da_dir = Fraction(0, 1)
                diag_b2 = Fraction(0, 1)
                off_b2 = Fraction(0, 1)
                by_b2: Dict[int, Fraction] = {}
                for a2i in range(ca):
                    c_a2 = Fraction(int(round(float(c_II_all[ca + a2i]))), 1)
                    if c_a2 == 0:
                        continue
                    a2c = ff.monic_to_coeffs(da, a2i)
                    for b2i in range(cb):
                        lv = Fraction(int(sv["lam"][cb + b2i]), 1)
                        if lv == 0:
                            continue
                        b2c = ff.monic_to_coeffs(db, b2i)
                        q2c = ff.poly_mul(a2c, b2c)
                        if ff.poly_divmod(q2c, Ap)[1] == u_H:
                            wt = Fraction(-1, y2) * c_a2 * lv
                            s_da_dir += wt
                            by_b2[b2i] = by_b2.get(b2i, Fraction(0, 1)) + wt
                            hits.append((a2c, b2c, wt))
                for v in by_b2.values():
                    diag_b2 += v * v
                for a1c, b1c, w1 in hits:
                    for a2c, b2c, w2 in hits:
                        if b1c != b2c:
                            off_b2 += w1 * w2
                            diff_ab = ff.poly_sub(ff.poly_mul(a1c, b1c), ff.poly_mul(a2c, b2c))
                            R_p, rem_ab = ff.poly_divmod(diff_ab, Ap)
                            if rem_ab or len(R_p) > m_deg:
                                p_div_diff_ok = False
                            # Inverse determinant: a1 * b2^{-1} - a2 * b1^{-1} === 0 (mod P)
                            b1i = ff.poly_inv_mod(b1c, Ap)
                            b2i_m = ff.poly_inv_mod(b2c, Ap)
                            det_m = ff.poly_sub(ff.poly_mul(a1c, b2i_m), ff.poly_mul(a2c, b1i))
                            if ff.poly_divmod(det_m, Ap)[1]:
                                p_div_diff_ok = False
                if s_da_dir * s_da_dir != diag_b2 + off_b2:
                    b2_diag_off_ok = False

                # Exact Kloosterman / additive completion & smooth Poisson dual truncation in Q(zeta_3)
                kloo_sum = zero_cyc
                d_items = [([1], 0, Fraction(1, 1))] + [([ci, 1], 1, Fraction(-1, 1)) for ci in range(3)]
                for hi in range(qp[d1]):
                    hc = ff.deg_lt_to_coeffs(d1, hi)
                    # Direct A_hat(h)
                    ah_dir = zero_cyc
                    for a2i in range(ca):
                        c_a2 = Fraction(int(round(float(c_II_all[ca + a2i]))), 1)
                        if c_a2 == 0:
                            continue
                        a2c = ff.monic_to_coeffs(da, a2i)
                        ah_dir = qcyc_add(ah_dir, qcyc_scale(c_a2, exact_psi_P(ff, hc, a2c, Ap, d1)))

                    # Dual truncated A_hat(h)
                    ah_dual = zero_cyc
                    for dc_p, dg, md in d_items:
                        dk = da - dg
                        if dk < 0:
                            continue
                        _, rem_hd = ff.poly_divmod(ff.poly_mul(hc, dc_p), Ap)
                        if len(rem_hd) - 1 < d1 - dk:
                            t_dk = [0] * dk + [1]
                            ph = exact_psi_P(ff, hc, ff.poly_mul(dc_p, t_dk), Ap, d1)
                            ah_dual = qcyc_add(ah_dual, qcyc_scale(md * Fraction(3 ** dk, 1), ph))
                    if ah_dir != ah_dual:
                        dual_trunc_ok = False

                    # Kloo(h) = sum_{b2 cop P} Lam(b2) psi_P(-h u_H b2^{-1})
                    kl_h = zero_cyc
                    for b2i in range(cb):
                        lv = Fraction(int(sv["lam"][cb + b2i]), 1)
                        if lv == 0:
                            continue
                        b2c = ff.monic_to_coeffs(db, b2i)
                        if len(ff.poly_gcd(b2c, Ap)) != 1:
                            continue
                        b2_inv = ff.poly_inv_mod(b2c, Ap)
                        u_target = ff.poly_mul(u_H, b2_inv)
                        neg_hc = [ff.neg[c] for c in hc]
                        kl_h = qcyc_add(kl_h, qcyc_scale(lv, exact_psi_P(ff, neg_hc, u_target, Ap, d1)))

                    kloo_sum = qcyc_add(kloo_sum, qcyc_mul(kl_h, ah_dual, p))

                s_kloo = qcyc_scale(Fraction(-1, y2 * qp[d1]), kloo_sum)
                if s_kloo != (s_da_dir, Fraction(0, 1)):
                    kloo_exact_ok = False

    return {
        "ap_congr_eq_ok": ap_congr_eq_ok,
        "phase_quo_ok": phase_quo_ok,
        "positivity_chain_ok": positivity_chain_ok,
        "qu_centering_ok": qu_centering_ok,
        "bfi_alg_ok": bfi_alg_ok,
        "vaughan_mean0_ok": vaughan_mean0_ok,
        "b2_diag_off_ok": b2_diag_off_ok,
        "p_div_diff_ok": p_div_diff_ok,
        "kloo_exact_ok": kloo_exact_ok,
        "dual_trunc_ok": dual_trunc_ok,
        "da_gt_d1_vanish_ok": da_gt_d1_vanish_ok,
    }


def run_part0(eng: MultiFieldBfiDispEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 146)
    print("PART 0: Exact fractions.Fraction (>= 28 Checks) & F_3..F_9 (n = 6..8) BFI Dispersion / AP-Variance Exactness Ledger")
    print("=" * 146)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66

    thetas = {c: theta_ap(*c) for c in res_66}
    m_vals = {c: 1 - c[0] - c[1] for c in res_66}
    m2_vals = {c: 1 - max(c) for c in res_66}  # oriented m_2 = 1 - max(x1, x2) when x_min is modulus
    m2_raw_vals = {c: 1 - c[1] for c in res_66}

    n_lt_3_5 = sum(1 for v in thetas.values() if v < TH35)
    n_lt_7_12 = sum(1 for v in thetas.values() if v < Fraction(7, 12))
    n_lt_4_7 = sum(1 for v in thetas.values() if v < Fraction(4, 7))
    n_le_4_7 = sum(1 for v in thetas.values() if v <= Fraction(4, 7))
    n_le_37_63 = sum(1 for v in thetas.values() if v <= Fraction(37, 63))
    n_lt_1_2 = sum(1 for v in thetas.values() if v < Fraction(1, 2))
    n_le_1_2 = sum(1 for v in thetas.values() if v <= Fraction(1, 2))
    max_theta = max(thetas.values())
    min_theta = min(thetas.values())

    pt_32_32 = (Fraction(32, 100), Fraction(32, 100))
    pt_32_42 = (Fraction(32, 100), Fraction(42, 100))
    pt_36_37 = (Fraction(36, 100), Fraction(37, 100))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))

    ev_full = {c: eval_res66_per_t_frac(*c, alpha=m_vals[c], oriented=True) for c in res_66}
    ev_half = {c: eval_res66_per_t_frac(*c, alpha=m_vals[c] / 2, oriented=True) for c in res_66}
    q0_full = max(v["q0_s2"] for v in ev_full.values())
    q0_half = max(v["q0_s2"] for v in ev_half.values())
    q0_betti = Fraction(262144, 729)
    exp_k8_or = max(min(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)
    exp_k8_un = max(max(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)

    qs_500 = odd_qs_up_to(500)
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > q0_betti]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_full_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_full, 2)[0]]
    cov_half_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_half, 2)[0]]

    # Exact Q(omega) audits on F_3 (n=6 (2,2), n=7 (2,3), n=7 (2,2) for H_nw & H_w)
    au_622_nw = exact_fraction_f3_unw1_bfi_audit(eng, 6, 2, 2, "H_nw")
    au_622_hw = exact_fraction_f3_unw1_bfi_audit(eng, 6, 2, 2, "H_w")
    au_723_nw = exact_fraction_f3_unw1_bfi_audit(eng, 7, 2, 3, "H_nw")
    au_723_hw = exact_fraction_f3_unw1_bfi_audit(eng, 7, 2, 3, "H_w")
    au_722_nw = exact_fraction_f3_unw1_bfi_audit(eng, 7, 2, 2, "H_nw")
    all_au = [au_622_nw, au_622_hw, au_723_nw, au_723_hw, au_722_nw]

    # Exact Q[T] check of P * Q_1 + P' * Q_2 = H and deg(Q_2^{(1)} - Q_2^{(2)}) < m_2
    def p_sub(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        r = [(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(max(len(a), len(b)))]
        while r and r[-1] == 0:
            r.pop()
        return r

    def p_mul(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        out = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            for j, vb in enumerate(b):
                out[i + j] += va * vb
        while out and out[-1] == 0:
            out.pop()
        return out

    P_q = [Fraction(2), Fraction(-1), Fraction(1)]
    r1_q = [Fraction(3), Fraction(-2)]
    r2_q = [Fraction(-1), Fraction(5)]
    Q2s_q = [Fraction(1), Fraction(-2), Fraction(0), Fraction(3), Fraction(1)]
    diff_q = p_sub(p_mul(P_q, r1_q), p_mul(P_q, r2_q))
    pt_q = p_mul(P_q, p_sub(r1_q, r2_q))

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_thetaAP_lt_3_5_all66", n_lt_3_5 == 66 and max_theta == Fraction(37, 63), f"theta_AP < 3/5 (0.600) on 66/66 cells; max = 37/63 = {float(max_theta):.6f}"),
        ("F02_thetaAP_bfi_margin_4_315", TH35 - max_theta == Fraction(4, 315) and (1 - max_theta) == Fraction(26, 63), "Strict BFI margin 3/5 - 37/63 = 4/315 > 0; 1 - theta_AP >= 26/63 > 2/5 on 66/66"),
        ("F03_thetaAP_lt_7_12_65of66", n_lt_7_12 == 65 and thetas[pt_37_37] > Fraction(7, 12), "theta_AP < 7/12 (0.5833) on 65/66 cells (only (0.37,0.37) is 37/63 > 7/12)"),
        ("F04_thetaAP_lt_4_7_59of66", n_lt_4_7 == 59 and n_le_4_7 == 61 and thetas[pt_36_37] == Fraction(4, 7), "theta_AP < 4/7 (0.5714) on 59/66 (<= 4/7 on 61/66; (0.36,0.37),(0.37,0.36) = 4/7)"),
        ("F05_thetaAP_le_37_63_all66", n_le_37_63 == 66 and min_theta == Fraction(8, 17), "theta_AP <= 37/63 on 66/66; min = 8/17 = 0.470588 at (0.32,0.32)"),
        ("F06_thetaAP_lt_1_2_count", n_lt_1_2 == 8 and n_le_1_2 == 12, "theta_AP < 1/2 (classical Bombieri-Vinogradov!) on 8/66 cells (<= 1/2 on 12/66)"),
        ("F07_oriented_vs_unoriented", all(min(c[0] / (1 - c[1]), c[1] / (1 - c[0])) == min(c) / (1 - max(c)) for c in res_66), "For x1,x2 <= 0.42 < 1/2, min(x1/(1-x2), x2/(1-x1)) == x_min/(1-x_max) identically"),
        ("F08_cell_32_42_orientation", thetas[pt_32_42] == Fraction(16, 29) < TH35 and Fraction(42, 100) / (1 - Fraction(32, 100)) == Fraction(21, 34) > TH35, "(0.32,0.42): oriented 16/29=0.5517 < 3/5 (unoriented 21/34=0.6176 > 3/5)"),
        ("F09_m2_minus_x1_eq_m_pos", all(m2_vals[c] - min(c) == m_vals[c] and m_vals[c] >= Fraction(13, 50) for c in res_66), "m_2 - x_min == m >= 0.26 > 0 on ALL 66/66 cells (non-trivial AP length > modulus)"),
        ("F10_AP_congr_eq_col_unw1", all(x["ap_congr_eq_ok"] for x in all_au), "col^{(unw1)}(P',xi) == sum_P |sum_{P'Q2===H(mod P)} e_m(xi r(Q2)) w_II(Q2)|^2 exact in Q(omega)"),
        ("F11_phase_quo_factorization", all(x["phase_quo_ok"] for x in all_au), "e_m(xi r(Q2)) == e_m(-xi u0(P,P',H)) * e_m(xi (quo(Q2,P)-T^m)) exact in Q(omega)"),
        ("F12_positivity_I_le_M_chain", all(x["positivity_chain_ok"] for x in all_au), "col_{I_{d1}} <= col_{R1_{d1}} <= col_{M_copH} <= col_{M_all} exact across all P', xi"),
        ("F13_QU_orthogonal_centering", all(x["qu_centering_ok"] for x in all_au), "col^{(Q_U)} == ||Q_U S||^2 == ||S||^2 - ||P_U S||^2 <= V_mean <= col_raw exact"),
        ("F14_BFI_V_eq_S2_2S1_S0", all(x["bfi_alg_ok"] for x in all_au), "BFI dispersion V(P'; M) == S_2 - 2 Re(S_1) + S_0 exact in Q(omega) for M_copH & M_all"),
        ("F15_vaughan_U1V1_mean_zero", all(x["vaughan_mean0_ok"] for x in all_au), "U=V=1 Vaughan sum_{Q2 in M_{m2}} w_{II}(Q2) == 0 identically (exact c_II zero-mean)"),
        ("F16_b2_diag_plus_off_exact", all(x["b2_diag_off_ok"] for x in all_au), "S_2^{(da)} == S_2^{(da), diag(b2)} + S_2^{(da), off(b2)} exact in Q"),
        ("F17_P_div_a2b2_diff_and_det", all(x["p_div_diff_ok"] for x in all_au), "P | (a2^(1) b2^(1) - a2^(2) b2^(2)) = P R (deg R < m) & a2^(1) b2^(2)^{-1} - a2^(2) b2^(1)^{-1} === 0 (mod P)"),
        ("F18_QT_Q2_diff_eq_PR", diff_q == pt_q and len(Q2s_q) == 5, "Over Q[T]: (Q2*+P r1)-(Q2*+P r2) == P(r1-r2) with deg < m2"),
        ("F19_Kloosterman_completion", all(x["kloo_exact_ok"] for x in all_au), "S_{P,P'}^{(da)}(0) == -(m2 q^{d1})^{-1} sum_{h mod P} Kloo(h) A_hat(h) exact in Q(omega)"),
        ("F20_Poisson_dual_truncation", all(x["dual_trunc_ok"] for x in all_au), "A_hat(h) == sum_{deg d<=1} mu(d) q^{dk} 1_{deg(hd mod P)<d1-dk} psi_P(hd T^{dk}) exact"),
        ("F21_da_gt_d1_vanish_D0P", all(x["da_gt_d1_vanish_ok"] for x in all_au), "For D_0(P)=1 and U=1, every slice da >= d_1 + 1 vanishes identically at xi = 0!"),
        ("F22_half_m2_vs_d1_54_57", sum(1 for c in res_66 if m2_vals[c] / 2 < min(c)) == 54 and sum(1 for c in res_66 if m2_raw_vals[c] / 2 < c[0]) == 57, "Oriented m2/2 < x_min on 54/66 (<= on 58/66); unoriented (1-x2)/2 < x1 on 57/66"),
        ("F23_5_8_vs_3_5_barrier", all(thetas[c] < TH35 < TH58 for c in res_66) and (TH58 - TH35 == Fraction(1, 40)), "theta_AP < 3/5 < 5/8 with 1/40 gap on 66/66 cells"),
        ("F24_BLM_k8_Dcol_q0_lt_3", exp_k8_or == Fraction(592, 467) and exp_k8_un == Fraction(14, 9) and 2 ** float(exp_k8_un) < 3.0, f"col(P',0)==D_col <= O(q^{{m2}}) => BLM k=8 q0={2**float(exp_k8_or):.3f}/{2**float(exp_k8_un):.3f} < 3"),
        ("F25_alpha_m_719_102Nat", q0_full == Fraction(37, 13) and len(cov_full_nat) == 102 and check_power_2_nat(11, 11, q0_full, 2)[0], f"AP-variance O(q^{{m2}}) => alpha=m => 2^(37/13)={2**float(q0_full):.4f} (p0=11, 102/106 Nat)"),
        ("F26_alpha_m2_5171_84Nat", q0_half == Fraction(74, 13) and len(cov_half_nat) == 84 and check_power_2_nat(59, 59, q0_half, 2)[0], f"Half-saving alpha=m/2 => 2^(74/13)={2**float(q0_half):.4f} (p0=59, 84/106 Nat)"),
        ("F27_PureBetti_GL2_refs", len(cov_betti) == 24 and len(cov_gl2) == 86 and q0_betti == Fraction(262144, 729), "Refs: Pure-Betti 359.59 (24/106) & GL_2(5/8) 45.56 (86/106 Nat)"),
        ("F28_partial_saving_thresholds", (Fraction(37, 13) / Fraction(34, 100) < 8.49) and (Fraction(37, 13) / Fraction(52, 100) < 5.50), "Saving >= 33.6% of m beats 359.59; >= 51.7% of m beats 45.56"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<28s} | {info}")

    # [0B] Finite-field exactness across F_3..F_9 (n = 6..8, H_nw, H_w, H_sq)
    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8): Monotonicity, BFI Dispersion, Parseval, & Kloosterman:")
    ff_grid = [
        (3, 6, 2, 2), (3, 7, 2, 3), (3, 7, 2, 2), (3, 8, 3, 3), (3, 8, 2, 3), (3, 8, 3, 4),
        (5, 6, 2, 2), (5, 7, 2, 3), (5, 7, 2, 2), (5, 8, 3, 3), (5, 8, 2, 3), (5, 8, 3, 4),
        (7, 6, 2, 2), (7, 7, 2, 3), (7, 7, 2, 2), (7, 8, 3, 3), (7, 8, 2, 3), (7, 8, 3, 4),
        (9, 6, 2, 2), (9, 7, 2, 3), (9, 7, 2, 2), (9, 8, 3, 3), (9, 8, 3, 4),
    ]
    ff_checks = 0
    mono_mism = alg_mism = pars_mism = dcol_mism = kloo_mism = dual_mism = 0

    for q, n, d1, d2 in ff_grid:
        y2 = n - d2
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
        for htag in tgts:
            vals_by_pm = {}
            do_col_raw = (q <= 5)
            for pm in ("I_d1", "R1_d1", "M_copH", "M_all"):
                if pm == "R1_d1" and d1 <= 3:
                    vals_by_pm[pm] = vals_by_pm["I_d1"]
                    continue
                if pm == "M_all" and htag == "H_nw":
                    vals_by_pm[pm] = vals_by_pm["M_copH"]
                    continue
                dp = run_bfi_dispersion(eng, q, n, d1, d2, htag, pm, None, vg2["w_II"], "w_II", compute_b2_split=False)
                if dp["bfi_alg_err"] > 1e-8:
                    alg_mism += 1; mismatches += 1
                if dp["parseval_err"] > 1e-8:
                    pars_mism += 1; mismatches += 1
                if do_col_raw:
                    br = run_col_dcol_bridge(eng, q, n, d1, d2, htag, pm, None, vg2["w_II"], compute_iii=False)
                    vals_by_pm[pm] = br
                    if br["parseval_raw_err"] > 1e-8:
                        pars_mism += 1; mismatches += 1
                    if abs(dp["S2_max_qm2"] - br["col_max_qd1m"]) > 1e-8 or br["dcol_match_err"] > 1e-8:
                        dcol_mism += 1; mismatches += 1
                    ff_checks += 3
                else:
                    vals_by_pm[pm] = dp
                    ff_checks += 2

            # Monotonicity check:
            # Always I_d1 <= R1_d1 <= M_all; on H_nw/H_w (where I_d1 is coprime to H), also R1_d1 <= M_copH <= M_all
            if do_col_raw:
                r_i = vals_by_pm["I_d1"]["_raw_l"]
                r_r1 = vals_by_pm["R1_d1"]["_raw_l"]
                r_ch = vals_by_pm["M_copH"]["_raw_l"]
                r_ma = vals_by_pm["M_all"]["_raw_l"]
                for x0, x1, x2, x3 in zip(r_i, r_r1, r_ch, r_ma):
                    if x0 > x1 + 1e-9 or x1 > x3 + 1e-9 or x2 > x3 + 1e-9:
                        mono_mism += 1; mismatches += 1
                        break
                    if htag != "H_sq" and x1 > x2 + 1e-9:
                        mono_mism += 1; mismatches += 1
                        break
            else:
                if (vals_by_pm["I_d1"]["S2_max_qm2"] > vals_by_pm["R1_d1"]["S2_max_qm2"] + 1e-9 or
                    vals_by_pm["R1_d1"]["S2_max_qm2"] > vals_by_pm["M_all"]["S2_max_qm2"] + 1e-9 or
                    vals_by_pm["M_copH"]["S2_max_qm2"] > vals_by_pm["M_all"]["S2_max_qm2"] + 1e-9):
                    mono_mism += 1; mismatches += 1
            ff_checks += 1

            # Kloosterman completion & Poisson dual truncation check on q <= 7 (and q=9 n<=7)
            if q <= 7 or n <= 7:
                kl = run_kloosterman_completion(eng, q, n, d1, d2, htag, "M_copH", max_nc_sample=2)
                if kl["kloo_match_err"] > 1e-8:
                    kloo_mism += 1; mismatches += 1
                if kl["dual_trunc_err"] > 1e-8:
                    dual_mism += 1; mismatches += 1
                ff_checks += 2

    dt = time.perf_counter() - t_start
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mismatches} "
        f"(mono={mono_mism}, bfi_alg={alg_mism}, parseval={pars_mism}, dcol={dcol_mism}, kloo={kloo_mism}, dual={dual_mism}) | {dt:.2f}s"
    )
    assert len(frac_checks) >= 26 and mismatches == 0
    return {
        "n_frac": len(frac_checks),
        "n_ff": ff_checks,
        "mismatches": mismatches,
        "qs_500": qs_500,
        "res_66": res_66,
        "thetas": thetas,
        "m_vals": m_vals,
        "m2_vals": m2_vals,
        "ev_full": ev_full,
        "ev_half": ev_half,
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
# Section 4: Part A -- Monic Relaxation col_M^{(unw1)} & BFI Dispersion Anatomy
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldBfiDispEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    configs = [
        (6, 2, 2, "n6_(2,2)_m2", [3, 5, 7, 9]),
        (7, 2, 3, "n7_(2,3)_m2", [3, 5, 7, 9]),
        (7, 2, 2, "n7_(2,2)_m3", [3, 5, 7, 9]),
        (8, 3, 3, "n8_(3,3)_m2", [3, 5, 7, 9]),
        (8, 2, 3, "n8_(2,3)_m3", [3, 5, 7]),
        (8, 3, 4, "n8_(3,4)_m1", [3, 5, 7, 9]),
    ]

    a1_specs = [
        ("I_d1__both_wII",    "I_d1",   "both_wII"),
        ("I_d1__M1_Q1",       "I_d1",   "M1_Q1_wII_Q2"),
        ("I_d1__unw_Q1",      "I_d1",   "unw_Q1_wII_Q2"),
        ("R1_d1__unw_Q1",     "R1_d1",  "unw_Q1_wII_Q2"),
        ("M_copH__unw_Q1",    "M_copH", "unw_Q1_wII_Q2"),
        ("M_all__unw_Q1",     "M_all",  "unw_Q1_wII_Q2"),
        ("M_all__unw_D0Q2",   "M_all",  "unw_Q1_D0Q2"),
        ("M_all__M1_Q1",      "M_all",  "M1_Q1_wII_Q2"),
        ("M_copH__both_abs",  "M_copH", "both_abs"),
    ]

    a1_rows: List[Dict[str, Any]] = []
    a2_rows: List[Dict[str, Any]] = []
    kloo_rows: List[Dict[str, Any]] = []

    for n, d1, d2, label, qs in configs:
        y1, y2 = n - d1, n - d2
        for q in qs:
            sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
            vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
            vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
            m1_q1 = eng.get_d0_mask(q, y1)["m1_arr"]
            d0_q2_mask = eng.get_d0_mask(q, y2)["mask"]
            w2_d0 = (ctypes.c_double * len(d0_q2_mask))(*[
                float(vg2["w_II"][i]) if d0_q2_mask[i] else 0.0 for i in range(len(d0_q2_mask))
            ])

            tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
            for htag in tgts:
                mode_w = {
                    "both_wII":     (vg1["w_II"],     vg2["w_II"]),
                    "M1_Q1_wII_Q2": (m1_q1,           vg2["w_II"]),
                    "unw_Q1_wII_Q2": (None,           vg2["w_II"]),
                    "unw_Q1_D0Q2":  (None,            w2_d0),
                    "both_abs":     (vg1["w_II_abs"], vg2["w_II_abs"]),
                }
                for (tag, pm, wname) in a1_specs:
                    if tag == "R1_d1__unw_Q1" and d1 <= 3:
                        prev = dict(a1_rows[-1])
                        prev["tag"] = tag
                        prev["p_mode"] = pm
                        a1_rows.append(prev)
                        continue
                    if tag == "M_all__unw_Q1" and htag == "H_nw":
                        prev_ch = dict(a1_rows[-1])
                        prev_ch["tag"] = tag
                        prev_ch["p_mode"] = pm
                        a1_rows.append(prev_ch)
                        continue
                    w1p, w2p = mode_w[wname]
                    do_iii = (n - d1 - d2 >= 2) or (q <= 5)
                    br = run_col_dcol_bridge(eng, q, n, d1, d2, htag, pm, w1p, w2p, compute_iii=do_iii)
                    br["label"] = label
                    br["tag"] = tag
                    a1_rows.append({k: v for k, v in br.items() if not k.startswith("_")})

                # BFI Dispersion dissection for unw_Q1_wII_Q2 across I_d1, R1_d1, M_copH, M_all (+ M_all+D0Q2)
                for dtag, pm, w2p, w2t, q2m in (
                    ("I_d1__unw_Q1",   "I_d1",   vg2["w_II"], "w_II",    None),
                    ("R1_d1__unw_Q1",  "R1_d1",  vg2["w_II"], "w_II",    None),
                    ("M_copH__unw_Q1", "M_copH", vg2["w_II"], "w_II",    None),
                    ("M_all__unw_Q1",  "M_all",  vg2["w_II"], "w_II",    None),
                    ("M_all__D0Q2",    "M_all",  w2_d0,       "w_II_d0", d0_q2_mask),
                ):
                    if dtag == "R1_d1__unw_Q1" and d1 <= 3:
                        prev_dp = dict(a2_rows[-1])
                        prev_dp["dtag"] = dtag
                        prev_dp["p_mode"] = pm
                        a2_rows.append(prev_dp)
                        continue
                    if dtag == "M_all__unw_Q1" and htag == "H_nw":
                        prev_dp = dict(a2_rows[-1])
                        prev_dp["dtag"] = dtag
                        prev_dp["p_mode"] = pm
                        a2_rows.append(prev_dp)
                        continue
                    dp = run_bfi_dispersion(
                        eng, q, n, d1, d2, htag, pm, None, w2p, w2t,
                        q2_mask=q2m, compute_b2_split=True
                    )
                    dp["label"] = label
                    dp["dtag"] = dtag
                    a2_rows.append(dp)

                # Kloosterman completion & swapped P R stats for m >= 2 (up to q <= 9, sampling B_list)
                if n - d1 - d2 >= 2 and htag in ("H_nw", "H_w"):
                    nsamp = 2 if (q == 9 and n >= 8) else 4
                    for kpm in ("I_d1", "M_copH", "M_all"):
                        if kpm == "M_all" and htag == "H_nw":
                            prev_kl = dict(kloo_rows[-1])
                            prev_kl["p_mode"] = kpm
                            kloo_rows.append(prev_kl)
                            continue
                        kl = run_kloosterman_completion(eng, q, n, d1, d2, htag, kpm, max_nc_sample=nsamp)
                        kl["label"] = label
                        kl["q"] = q
                        kl["n"] = n
                        kl["tgt"] = htag
                        kl["p_mode"] = kpm
                        kloo_rows.append(kl)

    # Print Part A1
    print("\n" + "=" * 146)
    print("PART A1: Monic Relaxation `I_d1 -> R1_d1 -> M_copH -> M_all` on `col^{(unw1)}(P', xi)` vs `M1_Q1` & `both_wII` (F_3..F_9)")
    print("=" * 146)
    print(
        f"    {'tag':<18s} | {'col/qnm':>8s} {'col/qd1m':>8s} {'QU/qd1m':>8s} {'iii/qd1m':>8s} | "
        f"{'col/mnD':>8s} {'iii/mnD':>8s} | {'Fh/t0':>7s} {'Fhiii/t0':>8s} | {'OLS col/mnD (nw, w)':>21s} {'OLS iii/mnD'}"
    )
    print("    " + "-" * 138)

    a1_summary: Dict[str, Dict[str, float]] = {}
    for tag, _, _ in a1_specs:
        sub = [r for r in a1_rows if r["tag"] == tag]
        sm: Dict[str, float] = {
            "col_qnm": max(r["col_max_qnm"] for r in sub),
            "col_qd1m": max(r["col_max_qd1m"] for r in sub),
            "qu_qd1m": max(r["col_qu_max_qd1m"] for r in sub),
            "iii_qd1m": max(r["col_iii_max_qd1m"] for r in sub),
            "col_mnD": max(r["col_over_mnD"] for r in sub),
            "qu_mnD": max(r["col_qu_over_mnD"] for r in sub),
            "iii_mnD": max(r["col_iii_over_mnD"] for r in sub),
            "fh_t0": max(r["Fhat_max_t0"] for r in sub),
            "fhqu_t0": max(r["Fhat_qu_max_t0"] for r in sub),
            "fhiii_t0": max(r["Fhat_iii_max_t0"] for r in sub),
        }

        def avg_ols(tgt_list: Sequence[str], key: str) -> float:
            sls = []
            for _, _, _, label, _ in configs:
                for ht in tgt_list:
                    csub = [r for r in sub if r["label"] == label and r["tgt"] == ht and r["m"] >= 2]
                    if len(csub) >= 2:
                        lqs = [math.log(float(r["q"])) for r in csub]
                        sls.append(ols_slope(lqs, [math.log(max(1e-12, r[key])) for r in csub]))
            return sum(sls) / len(sls)

        sm["sl_cqnm"] = avg_ols(("H_nw", "H_w"), "col_max_qnm")
        sm["sl_cqd1"] = avg_ols(("H_nw", "H_w"), "col_max_qd1m")
        sm["sl_qud1"] = avg_ols(("H_nw", "H_w"), "col_qu_max_qd1m")
        sm["sl_iiid"] = avg_ols(("H_nw", "H_w"), "col_iii_max_qd1m")
        sm["sl_cmnD"] = avg_ols(("H_nw", "H_w"), "col_over_mnD")
        sm["sl_cmnD_nw"] = avg_ols(("H_nw",), "col_over_mnD")
        sm["sl_cmnD_w"] = avg_ols(("H_w",), "col_over_mnD")
        sm["sl_imnD"] = avg_ols(("H_nw", "H_w"), "col_iii_over_mnD")
        sm["sl_imnD_nw"] = avg_ols(("H_nw",), "col_iii_over_mnD")
        sm["sl_imnD_w"] = avg_ols(("H_w",), "col_iii_over_mnD")
        sm["sl_fh"] = avg_ols(("H_nw", "H_w"), "Fhat_max_t0")
        sm["sl_fhi"] = avg_ols(("H_nw", "H_w"), "Fhat_iii_max_t0")
        a1_summary[tag] = sm

        print(
            f"    {tag:<18s} | {sm['col_qnm']:8.4f} {sm['col_qd1m']:8.4f} {sm['qu_qd1m']:8.4f} {sm['iii_qd1m']:8.4f} | "
            f"{sm['col_mnD']:8.3f} {sm['iii_mnD']:8.3f} | {sm['fh_t0']:7.3f} {sm['fhiii_t0']:8.3f} | "
            f"{sm['sl_cmnD']:+.3f} ({sm['sl_cmnD_nw']:+.3f},{sm['sl_cmnD_w']:+.3f}) | "
            f"{sm['sl_imnD']:+.3f} ({sm['sl_imnD_nw']:+.3f},{sm['sl_imnD_w']:+.3f})"
        )

    print("\n  [A1-Detail] Why `T | P` (`H_w`) Matters When Relaxing `I_d1 -> M_all` (`n7_(2,2)_m3` & `n8_(3,3)_m2`, `col/mnD` across q=3..9):")
    for label in ("n7_(2,2)_m3", "n8_(3,3)_m2"):
        for ht in ("H_nw", "H_w"):
            for tag in ("I_d1__unw_Q1", "M_copH__unw_Q1", "M_all__unw_Q1", "M_all__unw_D0Q2"):
                pts = [next(r for r in a1_rows if r["tag"] == tag and r["label"] == label and r["tgt"] == ht and r["q"] == q) for q in (3, 5, 7, 9)]
                lqs = [math.log(float(r["q"])) for r in pts]
                sl_c = ols_slope(lqs, [math.log(max(1e-12, r["col_over_mnD"])) for r in pts])
                sl_q = ols_slope(lqs, [math.log(max(1e-12, r["col_qu_over_mnD"])) for r in pts])
                sl_i = ols_slope(lqs, [math.log(max(1e-12, r["col_iii_over_mnD"])) for r in pts])
                pstr = ", ".join(f"q{r['q']}:({r['col_over_mnD']:.2f},{r['col_iii_over_mnD']:.2f})" for r in pts)
                print(f"    {label} {ht:<4s} {tag:<16s} | (col,iii)/mnD: {pstr:<46s} | OLS(col,QU,iii)=({sl_c:+.3f},{sl_q:+.3f},{sl_i:+.3f})")

    # Print Part A2: BFI V = S2 - 2 S1 + S0, b2 Diag vs Off, Kloosterman completion
    print("\n" + "=" * 146)
    print("PART A2: BFI Dispersion `V = S_2 - 2 S_1 + S_0`, `b_2` Diag/Off (`P | a_2 b_2 - a_2' b_2'`), & Kloosterman Completion")
    print("=" * 146)
    print(
        f"    {'dtag':<16s} | {'S2/mnD':>7s} {'Vcop/mnD':>8s} {'Vmn/mnD':>8s} {'Vqu/mnD':>8s} | "
        f"{'S2da/mn':>7s} {'dgB2/mn':>7s} {'offB2/mn':>8s} {'S2/dgB2':>7s} | "
        f"{'OLS S2/mnD':>10s} {'OLS Vcop':>9s} {'OLS Vqu':>9s} {'OLS offB2':>9s}"
    )
    print("    " + "-" * 138)

    a2_summary: Dict[str, Dict[str, float]] = {}
    for dtag in ("I_d1__unw_Q1", "R1_d1__unw_Q1", "M_copH__unw_Q1", "M_all__unw_Q1", "M_all__D0Q2"):
        sub = [r for r in a2_rows if r["dtag"] == dtag]
        sm = {
            "s2_mnD": max(r["S2_over_mnD"] for r in sub),
            "vcop_mnD": max(r["Vcop_over_mnD"] for r in sub),
            "vmn_mnD": max(r["Vmean_over_mnD"] for r in sub),
            "vqu_mnD": max(r["Vqu_over_mnD"] for r in sub),
            "s2da_mn": max(r["S2da_mean_qm2"] for r in sub),
            "dgb2_mn": max(r["S2da_diag_mean_qm2"] for r in sub),
            "offb2_mn": max(r["S2da_off_mean_qm2"] for r in sub),
            "rat_mn": max(r["S2da_rat_mean"] for r in sub),
            "rat_0": max(r["S2da_0_rat"] for r in sub),
        }

        def avg_ols_a2(tgt_list: Sequence[str], key: str) -> float:
            sls = []
            for _, _, _, label, _ in configs:
                for ht in tgt_list:
                    csub = [r for r in sub if r["label"] == label and r["tgt"] == ht and r["m"] >= 2]
                    if len(csub) >= 2:
                        lqs = [math.log(float(r["q"])) for r in csub]
                        sls.append(ols_slope(lqs, [math.log(max(1e-12, r[key])) for r in csub]))
            return sum(sls) / len(sls)

        sm["sl_s2"] = avg_ols_a2(("H_nw", "H_w"), "S2_over_mnD")
        sm["sl_vcop"] = avg_ols_a2(("H_nw", "H_w"), "Vcop_over_mnD")
        sm["sl_vqu"] = avg_ols_a2(("H_nw", "H_w"), "Vqu_over_mnD")
        sm["sl_offb2"] = avg_ols_a2(("H_nw", "H_w"), "S2da_off_mean_qm2")
        sm["sl_rat"] = avg_ols_a2(("H_nw", "H_w"), "S2da_rat_mean")
        sm["sl_vcop_nw"] = avg_ols_a2(("H_nw",), "Vcop_over_mnD")
        sm["sl_vcop_w"] = avg_ols_a2(("H_w",), "Vcop_over_mnD")
        a2_summary[dtag] = sm
        print(
            f"    {dtag:<16s} | {sm['s2_mnD']:7.3f} {sm['vcop_mnD']:8.3f} {sm['vmn_mnD']:8.3f} {sm['vqu_mnD']:8.3f} | "
            f"{sm['s2da_mn']:7.3f} {sm['dgb2_mn']:7.3f} {sm['offb2_mn']:8.3f} {sm['rat_mn']:7.3f} | "
            f"{sm['sl_s2']:+10.3f} {sm['sl_vcop']:+9.3f} {sm['sl_vqu']:+9.3f} {sm['sl_offb2']:+9.3f}"
        )

    print("\n  [A2-Kloosterman & Swapped (P,a2)->PR] Smooth a_2 = d*k Dual Truncation & h=0 vs h!=0 at xi=0 (da <= m_2/2):")
    kloo_summary: Dict[str, Dict[str, float]] = {}
    for kpm in ("I_d1", "M_copH", "M_all"):
        sub = [r for r in kloo_rows if r["p_mode"] == kpm]
        mx_err = max(max(r["kloo_match_err"], r["dual_trunc_err"]) for r in sub)
        mn_h0 = sum(r["h0_frac"] for r in sub) / len(sub)
        mn_hnz_dg = sum(r["hnz_over_diag"] for r in sub) / len(sub)
        mn_s2_dg = sum(r["s2_over_diag"] for r in sub) / len(sub)
        mn_r0_dg = sum(r["r0_over_diag"] for r in sub) / len(sub)
        mn_act = sum(r["active_h_frac"] for r in sub) / len(sub)

        # OLS of s2_over_diag and hnz_over_diag across q
        sl_s2d, sl_hnzd, sl_act = [], [], []
        for _, _, _, label, _ in configs:
            for ht in ("H_nw", "H_w"):
                csub = [r for r in sub if r["label"] == label and r["tgt"] == ht]
                if len(csub) >= 2:
                    lqs = [math.log(float(r["q"])) for r in csub]
                    sl_s2d.append(ols_slope(lqs, [math.log(max(1e-12, r["s2_over_diag"])) for r in csub]))
                    sl_hnzd.append(ols_slope(lqs, [math.log(max(1e-12, r["hnz_over_diag"])) for r in csub]))
                    sl_act.append(ols_slope(lqs, [math.log(max(1e-12, r["active_h_frac"])) for r in csub]))
        kloo_summary[kpm] = {
            "mx_err": mx_err, "mn_h0": mn_h0, "mn_hnz_dg": mn_hnz_dg,
            "mn_s2_dg": mn_s2_dg, "mn_r0_dg": mn_r0_dg, "mn_act": mn_act,
            "sl_s2d": sum(sl_s2d) / len(sl_s2d),
            "sl_hnzd": sum(sl_hnzd) / len(sl_hnzd),
            "sl_act": sum(sl_act) / len(sl_act),
        }
        ks = kloo_summary[kpm]
        print(
            f"    {kpm:<8s} | kloo/dual_err={ks['mx_err']:.2e} | mean(h0/S2)={ks['mn_h0']:.3f} | "
            f"mean(S2/Diag_b2)={ks['mn_s2_dg']:.3f} (OLS {ks['sl_s2d']:+.3f}), "
            f"hnz/Diag_b2={ks['mn_hnz_dg']:.3f} (OLS {ks['sl_hnzd']:+.3f}) | "
            f"R0/Diag={ks['mn_r0_dg']:.3f} | active_h={ks['mn_act']:.3f} (OLS {ks['sl_act']:+.3f})"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a1_rows": a1_rows, "a1_summary": a1_summary,
        "a2_rows": a2_rows, "a2_summary": a2_summary,
        "kloo_rows": kloo_rows, "kloo_summary": kloo_summary,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] (106 Odd Fields) 66-Cell theta_AP Dispersion Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART B: `[3, 500]` (106 Odd Fields) 66-Cell `theta_{AP} < 3/5` BFI Dispersion Map & `q_0` Bridge")
    print("=" * 146)

    res_66 = part0["res_66"]
    thetas = part0["thetas"]
    m_vals = part0["m_vals"]
    m2_vals = part0["m2_vals"]
    qs_500 = part0["qs_500"]
    a1s = partA["a1_summary"]
    a2s = partA["a2_summary"]

    # Partial power-saving regimes for AP variance: col <= O(q^{m_2 + m - alpha})
    def eval_partial_alpha(frac_of_m: Fraction) -> Tuple[Fraction, int]:
        ev = {c: eval_res66_per_t_frac(*c, alpha=frac_of_m * m_vals[c], oriented=True) for c in res_66}
        q0_e = max(v["q0_s2"] for v in ev.values())
        cov = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0])
        return q0_e, cov

    q0_60, cov_60 = eval_partial_alpha(Fraction(3, 5))
    q0_52, cov_52 = eval_partial_alpha(Fraction(52, 100))
    q0_35, cov_35 = eval_partial_alpha(Fraction(35, 100))

    # BFI-level proportional saving: delta_sav = (3/5 - theta_AP) * m_2 -> alpha = min(m, c_bfi * (3/5 - theta_AP) * m_2)
    def eval_bfi_gap_saving(c_mult: Fraction) -> Tuple[Fraction, int, float]:
        q0s = []
        alps = []
        for c in res_66:
            gap_35 = TH35 - thetas[c]
            alp = min(m_vals[c], c_mult * gap_35 * m2_vals[c])
            alps.append(float(alp / m_vals[c]))
            q0s.append(eval_res66_per_t_frac(*c, alpha=alp, oriented=True)["q0_s2"])
        q0_e = max(q0s)
        cov = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0])
        return q0_e, cov, min(alps)

    q0_bfi25, cov_bfi25, min_f25 = eval_bfi_gap_saving(Fraction(25, 1))
    p0_bfi25 = next((f"p0={q}" for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_bfi25, 2)[0]), ">500")

    table = [
        ("Pure-Betti All-Case [exp109/115]",    "359.59",  "p0=367", "RIGOROUS",    f"{len(part0['cov_betti'])}/106",
         "262144/729; current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell",           "45.56",   "p0=53",  "RIGOROUS",    f"{len(part0['cov_gl2'])}/106 Nat",
         "729/16; 2,050/2,116 cells"),
        ("AP-Var O(q^{m2}) -> alpha=m",         f"{2**float(part0['q0_full']):.2f}", "p0=11", "CONDITIONAL",
         f"{len(part0['cov_full_nat'])}/106 Nat", "theta_AP < 3/5 on 66/66 => col^{(unw1)} <= O(q^{m2}) -> 7.19!"),
        ("col(P',0)==D_col <= O(q^{m2}) [BLM]", f"{2**float(part0['exp_k8_or']):.3f}/{2**float(part0['exp_k8_un']):.3f}",
         "p0=3", "CONDITIONAL", "106/106 (<3)", "Simultaneously closes BLM Wall #2 (k=8)!"),
        ("Half-Saving alpha=m/2",               f"{2**float(part0['q0_half']):.2f}", "p0=59", "CONDITIONAL",
         f"{len(part0['cov_half_nat'])}/106 Nat", "2^{74/13}; ~7x below 359.59"),
        ("Partial alpha=0.60*m",                f"{2**float(q0_60):.2f}", f"p0={next(q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_60, 2)[0])}",
         "CONDITIONAL", f"{cov_60}/106 Nat", "60% of full m saving already beats GL_2 45.56!"),
        ("Partial alpha=0.52*m",                f"{2**float(q0_52):.2f}", f"p0={next(q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_52, 2)[0])}",
         "CONDITIONAL", f"{cov_52}/106 Nat", "Exact threshold beating GL_2 45.56 (q0 < 45.56)"),
        ("Partial alpha=0.35*m",                f"{2**float(q0_35):.2f}", f"p0={next(q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_35, 2)[0])}",
         "CONDITIONAL", f"{cov_35}/106 Nat", "Threshold beating Pure-Betti 359.59 (alpha >= 0.336*m)"),
        ("BFI Gap 25*(3/5-theta_AP)*m2",        f"{2**float(q0_bfi25):.2f}", p0_bfi25,
         "CONDITIONAL", f"{cov_bfi25}/106 Nat", f"Worst cell (0.37,0.37) min(alpha/m)={min_f25:.3f} (beats 45.56!)"),
        ("I_d1 unw_Q1 [col^{(iii)}/mnD]",       f"mx={a1s['I_d1__unw_Q1']['iii_mnD']:.2f}", "F3..F9", "EMPIRICAL",
         f"OLS {a1s['I_d1__unw_Q1']['sl_imnD']:+.3f} (nw:{a1s['I_d1__unw_Q1']['sl_imnD_nw']:+.3f})",
         f"col/mnD OLS {a1s['I_d1__unw_Q1']['sl_cmnD']:+.3f}; Fhiii/t0 <= {a1s['I_d1__unw_Q1']['fhiii_t0']:.3f}"),
        ("M_copH unw_Q1 [col^{(iii)}/mnD]",     f"mx={a1s['M_copH__unw_Q1']['iii_mnD']:.2f}", "F3..F9", "EMPIRICAL",
         f"OLS {a1s['M_copH__unw_Q1']['sl_imnD']:+.3f} (nw:{a1s['M_copH__unw_Q1']['sl_imnD_nw']:+.3f})",
         f"gcd(P,P'H)=1 monic relaxation; col/mnD OLS {a1s['M_copH__unw_Q1']['sl_cmnD']:+.3f}"),
        ("M_all unw_Q1 [incl T|P on H_w]",      f"mx={a1s['M_all__unw_Q1']['iii_mnD']:.2f}", "F3..F9", "EMPIRICAL",
         f"OLS {a1s['M_all__unw_Q1']['sl_imnD']:+.3f} (w:{a1s['M_all__unw_Q1']['sl_imnD_w']:+.3f})",
         f"col/mnD w-OLS={a1s['M_all__unw_Q1']['sl_cmnD_w']:+.3f} vs nw={a1s['M_all__unw_Q1']['sl_cmnD_nw']:+.3f}"),
        ("BFI V_cop/mnD [M_copH vs M_all]",     f"{a2s['M_copH__unw_Q1']['vcop_mnD']:.2f} vs {a2s['M_all__unw_Q1']['vcop_mnD']:.2f}",
         "F3..F9", "EMPIRICAL", f"OLS {a2s['M_copH__unw_Q1']['sl_vcop']:+.3f} vs {a2s['M_all__unw_Q1']['sl_vcop']:+.3f}",
         f"S2/diag_b2 mean <= {a2s['M_copH__unw_Q1']['rat_mn']:.3f}"),
    ]

    print(f"\n    {'Layer / Bridge':<39s} | {'q0 / Val':>18s} | {'p0 / Tag':>8s} | {'Rigour':<12s} | {'[3,500] / Obs':<31s} | {'Notes / Structural Finding'}")
    print("    " + "-" * 146)
    for nm, q0s, p0s, rig, cov, nt in table:
        print(f"    {nm:<39s} | {q0s:>18s} | {p0s:>8s} | {rig:<12s} | {cov:<31s} | {nt}")

    rep_cells = [
        (Fraction(32, 100), Fraction(32, 100)),
        (Fraction(32, 100), Fraction(42, 100)),
        (Fraction(35, 100), Fraction(35, 100)),
        (Fraction(36, 100), Fraction(37, 100)),
        (Fraction(37, 100), Fraction(37, 100)),
    ]
    print("\n  [B-66Cell] Representative Cells: theta_{AP} = x_min/(1-x_max) < 3/5 = 0.600 & BFI Saving Margins:")
    print(
        f"    {'(x1, x2)':<14s} | {'xmin':>5s} {'m2':>5s} {'m':>5s} | {'theta_AP':>10s} {'float':>7s} {'3/5-th':>7s} | "
        f"{'m2/2>x1':>7s} {'<4/7':>5s} {'<7/12':>5s} {'<3/5':>5s} | {'q0(m)':>7s} {'q0(m/2)':>7s}"
    )
    print("    " + "-" * 114)
    for c in rep_cells:
        th = thetas[c]
        m = m_vals[c]
        m2 = m2_vals[c]
        xm = min(c)
        q0_f = 2 ** float(part0["ev_full"][c]["q0_s2"])
        q0_h = 2 ** float(part0["ev_half"][c]["q0_s2"])
        print(
            f"    ({float(c[0]):.2f}, {float(c[1]):.2f})   | {float(xm):5.2f} {float(m2):5.2f} {float(m):5.2f} | "
            f"{str(th):>10s} {float(th):7.4f} {float(TH35 - th):+7.4f} | "
            f"{str(m2/2 > xm):>7s} {str(th < Fraction(4,7)):>5s} {str(th < Fraction(7,12)):>5s} {str(th < TH35):>5s} | "
            f"{q0_f:7.2f} {q0_h:7.2f}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"table_len": len(table), "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldBfiDispEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen F_3..F_5 n<=6 -> OOS F_7..F_9 n>=7)")
    print("=" * 146)

    train_specs = [
        (3, 6, 2, 3, "H_nw"), (3, 6, 2, 3, "H_w"),
        (3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"),
        (3, 6, 1, 2, "H_nw"), (3, 6, 1, 2, "H_w"),
        (5, 6, 2, 3, "H_nw"), (5, 6, 2, 3, "H_w"),
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w"),
        (5, 6, 1, 2, "H_nw"), (5, 6, 1, 2, "H_w"),
    ]

    # [C1] Monotonicity violation: col_{I_d1} <= col_{M_copH} <= col_{M_all}
    def eval_c1_mono(q: int, n: int, d1: int, d2: int, htag: str, p_hi: str, flip: bool) -> float:
        y2 = n - d2
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        br_lo = run_col_dcol_bridge(eng, q, n, d1, d2, htag, "I_d1", None, vg2["w_II"], compute_iii=False)
        br_hi = run_col_dcol_bridge(eng, q, n, d1, d2, htag, p_hi, None, vg2["w_II"], compute_iii=False)
        a_l, b_l = br_lo["_raw_l"], br_hi["_raw_l"]
        if flip:
            a_l, b_l = b_l, a_l  # Falsely claim col_{M} <= col_{I}
        mx = max(max(b_l), 1e-12)
        return max(0.0, max(x - y for x, y in zip(a_l, b_l))) / mx

    tr_c1 = max(
        eval_c1_mono(q, n, d1, d2, hm, "M_all" if (hm == "H_w" and d1 == 1) else pm, False)
        for q, n, d1, d2, hm in train_specs for pm in ("M_copH", "M_all")
    )
    thr_c1 = max(1e-6, 100.0 * tr_c1)

    # [C2] Broken BFI dispersion algebra V = S_2 - 2 Re(S_1) + S_0 or broken Kloosterman completion
    def eval_c2_disp(q: int, n: int, d1: int, d2: int, htag: str, p_mode: str, mode_c2: str) -> float:
        y2 = n - d2
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        dp = run_bfi_dispersion(eng, q, n, d1, d2, htag, p_mode, None, vg2["w_II"], "w_II", compute_b2_split=False)
        if mode_c2 == "clean":
            return dp["bfi_alg_err"] / max(1e-12, dp["S2_max_qm2"] * float(q ** y2))
        if mode_c2 == "drop_S1_S0":
            # Pretend V_cop == S_2 (dropping -2 S_1 + S_0)
            return abs(dp["Vcop_0_qm2"] - dp["S2_0_qm2"]) / max(1e-12, dp["S2_0_qm2"])
        # "drop_off_b2": claim S2da == S2da_diag_b2 (ignoring P | a2 b2 - a2' b2' off-diagonal)
        dp2 = run_bfi_dispersion(eng, q, n, d1, d2, htag, p_mode, None, vg2["w_II"], "w_II", compute_b2_split=True)
        return abs(dp2["S2da_mean_qm2"] - dp2["S2da_diag_mean_qm2"]) / max(1e-12, dp2["S2da_diag_mean_qm2"])

    tr_c2 = max(eval_c2_disp(q, n, d1, d2, hm, pm, "clean") for q, n, d1, d2, hm in train_specs for pm in ("I_d1", "M_copH"))
    thr_c2 = max(1e-6, 100.0 * tr_c2)

    # [C3] Unsigned |w_{II}(Q_2)| leak on col^{(unw1)} (F_hat(0)/t_0 / q^{m/2})
    def eval_c3_abs_q2(q: int, n: int, d1: int, d2: int, htag: str, p_mode: str, abs_q2: bool) -> float:
        y2, m_deg = n - d2, n - d1 - d2
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        w2p = vg2["w_II_abs"] if abs_q2 else vg2["w_II"]
        w2t = "w_II_abs" if abs_q2 else "w_II"
        dp = run_bfi_dispersion(eng, q, n, d1, d2, htag, p_mode, None, w2p, w2t, compute_b2_split=False)
        return dp["Fh_0_t0"] / (float(q) ** (0.5 * m_deg))

    tr_c3_max = max(eval_c3_abs_q2(q, n, d1, d2, hm, pm, False) for q, n, d1, d2, hm in train_specs for pm in ("I_d1", "M_copH"))
    thr_c3 = 1.15 * tr_c3_max

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: "
        f"thr_C1_mono={thr_c1:.2e}, thr_C2_disp={thr_c2:.2e}, thr_C3_Fh0/(t0*qm2)={thr_c3:.3f} (tr_max={tr_c3_max:.3f})"
    )

    probes: List[Tuple[str, str, bool, float, float]] = []

    valid_oos = [
        (7, 7, 2, 2, "H_nw", "I_d1"),   (7, 7, 2, 2, "H_w",  "M_copH"),
        (7, 7, 2, 3, "H_nw", "I_d1"),   (7, 7, 2, 3, "H_w",  "M_copH"),
        (7, 8, 2, 3, "H_nw", "I_d1"),   (7, 8, 2, 3, "H_w",  "M_copH"),
        (7, 8, 3, 3, "H_nw", "I_d1"),   (7, 8, 3, 3, "H_sq", "M_copH"),
        (7, 8, 3, 4, "H_nw", "I_d1"),   (7, 8, 3, 4, "H_w",  "M_copH"),
        (9, 7, 2, 2, "H_nw", "M_copH"), (9, 7, 2, 2, "H_w",  "I_d1"),
        (9, 7, 2, 3, "H_nw", "M_copH"), (9, 8, 3, 3, "H_nw", "I_d1"),
        (9, 8, 3, 3, "H_sq", "M_copH"), (9, 8, 3, 4, "H_nw", "M_copH"),
    ]
    for q, n, d1, d2, hm, pm in valid_oos:
        p_hi = "M_all" if hm == "H_sq" else (pm if pm != "I_d1" else "M_copH")
        v1 = eval_c1_mono(q, n, d1, d2, hm, p_hi, False)
        v2 = eval_c2_disp(q, n, d1, d2, hm, pm, "clean")
        v3 = eval_c3_abs_q2(q, n, d1, d2, hm, pm, False)
        tripped = (v1 > thr_c1) or (v2 > thr_c2) or (v3 > thr_c3)
        probes.append(("VALID", f"q{q}_n{n}_{d1}{d2}_{hm}_{pm}", not tripped, v3, thr_c3))

    c1_oos = [
        (7, 7, 2, 2, "H_nw", "M_copH"), (7, 7, 2, 2, "H_w", "M_all"),
        (7, 7, 2, 3, "H_nw", "M_copH"), (7, 7, 2, 3, "H_w", "M_all"),
        (7, 8, 2, 3, "H_nw", "M_copH"), (7, 8, 3, 3, "H_nw", "M_copH"),
        (7, 8, 3, 3, "H_sq", "M_all"),  (7, 8, 3, 4, "H_nw", "M_copH"),
        (7, 8, 3, 4, "H_w",  "M_all"),  (9, 7, 2, 2, "H_nw", "M_copH"),
        (9, 7, 2, 3, "H_nw", "M_copH"), (9, 7, 2, 3, "H_w",  "M_all"),
        (9, 8, 3, 3, "H_nw", "M_copH"), (9, 8, 3, 3, "H_sq", "M_all"),
        (9, 8, 3, 4, "H_nw", "M_copH"),
    ]
    for q, n, d1, d2, hm, pm in c1_oos:
        val = eval_c1_mono(q, n, d1, d2, hm, pm, True)
        probes.append(("C1_monoBrk", f"q{q}_n{n}_{d1}{d2}_{hm}_{pm}", val > thr_c1, val, thr_c1))

    c2_oos = [
        (7, 7, 2, 2, "H_nw", "M_copH", "drop_S1_S0"), (7, 7, 2, 2, "H_w",  "M_all",  "drop_S1_S0"),
        (7, 7, 2, 3, "H_nw", "M_copH", "drop_S1_S0"), (7, 7, 2, 3, "H_nw", "I_d1",   "drop_off_b2"),
        (7, 8, 2, 3, "H_nw", "M_copH", "drop_off_b2"), (7, 8, 3, 3, "H_nw", "M_copH", "drop_S1_S0"),
        (7, 8, 3, 3, "H_sq", "M_copH", "drop_off_b2"), (7, 8, 3, 4, "H_nw", "M_copH", "drop_S1_S0"),
        (7, 8, 3, 4, "H_w",  "M_all",  "drop_off_b2"), (9, 7, 2, 2, "H_nw", "M_copH", "drop_S1_S0"),
        (9, 7, 2, 3, "H_nw", "M_copH", "drop_off_b2"), (9, 7, 2, 3, "H_w",  "M_all",  "drop_S1_S0"),
        (9, 8, 3, 3, "H_nw", "M_copH", "drop_off_b2"), (9, 8, 3, 3, "H_w",  "M_all",  "drop_S1_S0"),
        (9, 8, 3, 4, "H_nw", "M_copH", "drop_off_b2"),
    ]
    for q, n, d1, d2, hm, pm, cmode in c2_oos:
        val = eval_c2_disp(q, n, d1, d2, hm, pm, cmode)
        probes.append(("C2_dispBrk", f"q{q}_n{n}_{d1}{d2}_{hm}_{cmode}", val > thr_c2, val, thr_c2))

    c3_oos = [
        (7, 7, 2, 2, "H_nw", "I_d1"),   (7, 7, 2, 2, "H_w",  "M_copH"),
        (7, 7, 2, 3, "H_nw", "I_d1"),   (7, 7, 2, 3, "H_w",  "M_copH"),
        (7, 8, 2, 3, "H_nw", "I_d1"),   (7, 8, 3, 3, "H_nw", "M_copH"),
        (7, 8, 3, 3, "H_sq", "M_copH"), (7, 8, 3, 4, "H_nw", "I_d1"),
        (9, 7, 2, 2, "H_nw", "M_copH"), (9, 7, 2, 3, "H_nw", "M_copH"),
        (9, 7, 2, 3, "H_w",  "I_d1"),   (9, 8, 3, 3, "H_nw", "I_d1"),
        (9, 8, 3, 3, "H_sq", "M_copH"), (9, 8, 3, 4, "H_nw", "M_copH"),
    ]
    for q, n, d1, d2, hm, pm in c3_oos:
        val = eval_c3_abs_q2(q, n, d1, d2, hm, pm, True)
        probes.append(("C3_unwAbsQ2", f"q{q}_n{n}_{d1}{d2}_{hm}_{pm}", val > thr_c3, val, thr_c3))

    total = len(probes)
    caught = sum(1 for _, _, ok, _, _ in probes if ok)
    gen_leaks = total - caught
    det_pct = 100.0 * caught / total

    for cat in ("VALID", "C1_monoBrk", "C2_dispBrk", "C3_unwAbsQ2"):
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
    print("exp216_allcase_2poly_col_BFI_dispersion_level_3fifths_and_unwQ1_AP_variance.py | Author: nap")
    print("=" * 146)
    eng = MultiFieldBfiDispEngine()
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
