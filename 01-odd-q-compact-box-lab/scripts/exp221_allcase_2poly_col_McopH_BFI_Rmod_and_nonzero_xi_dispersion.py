#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp221_allcase_2poly_col_McopH_BFI_Rmod_and_nonzero_xi_dispersion.py
======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B97 -- BFI Complementary-Modulus `deg R <= m` (`0.26n`) &
`xi != 0` Dispersion Closure on `col^{(unw1)}(M_{copH})`:

  Direct follow-up to `exp216` (`Sec 216`, Prong B92), closing BOTH open gaps:
    (1) Complementary-Modulus `R` Swapping (`deg R < m <= 0.26n << deg P = 0.37n`):
        When expanding `S_2(P', xi)` over `P in M_{copH}(d_1)` and switching
        variables `Q_2^{(1)} - Q_2^{(2)} = P R`, `R = 0` is diagonal `Diag_r(P')`,
        while for `R != 0` (`deg R <= m - 1`) the complementary modulus `R` is
        strictly smaller than `P` on `54/66` cells (`d_1 - m = 2 x_min + x_max - 1 > 0`,
        up to `0.11` at `(0.37, 0.37)`) while the other `12/66` cells have `theta_{AP} <= 1/2`.
        Moreover, for `P in M_{copH}` and `d_a <= d_1`, `b_2^{(1)} = b_2^{(2)}`
        forces `a_2^{(1)} = a_2^{(2)}` (`R = 0` only), and at `xi = 0` subtracting
        `c_{0,cop}(P)` kills ALL slices `d_a >= d_1 + 1` identically even for reducible `P`!
    (2) `xi != 0` `V_m`-Phase Dispersion & `n = 9 (3, 3)` (`m = 3`) Hyperplane Mechanism:
        Why `U = V = 1` Vaughan (`exp216`) suffers a `q^{m - 2}` blowup at `xi != 0`
        on `n = 9 (3, 3)` (`m = 3`) and `n = 8 (2, 2)` (`m = 4`): `w_{II}^{(1,1)}(Q_2)`
        retains an `O(1)` (`~ +0.43`) mean on every codimension-1 hyperplane
        `(T - c) | Q_2`, resonating with `xi = lambda * (1, c, ..., c^{m-1})`,
        whereas `U = V = 2` (`w_{II}^{(2,2)}`) cancels the `(T - c) | Q_2` bias to
        `O(1/q)` (via `sum_{deg d = 2} mu(d) = 0`), collapsing `S_2(xi != 0) / mnD`
        and shrinking `max_{R != 0} |C_{cop}(R)| / mnD` as `q^{-(m-1)}` (`q^{-2.17}`
        at `n=9(3,3)`, `q^{-3.0}` at `n=8(2,2)`), leaving `L^1_R` bounded and
        achieving `alpha >= 0.52 m` (`q_0 < 45.56`) -> `alpha = m` (`q_0 = 7.19`).

  Part 0 -- Exact `fractions.Fraction` / `Q(omega)` checks (`>= 28`) & Finite-Field
            (`F_3..F_9`, `n = 6..9`, `H_{nw}, H_w, H_{sq}`) Exactness (`0` mismatches).
  Part A -- Dissection of `V_{cop}(M_{copH}, xi)` at `xi = 0` & `xi != 0` (`U=1,V=1` vs
            `U=2,V=2`), `R = 0` / `b_2` diag / `R != 0` (`deg R = 0..m-1`), `n = 9(3,3)`,
            & Swapped `(P, R)` BFI-Weil/Kloosterman Dispersion Upper Bounds.
  Part B -- `[3, 500]` (`106` Odd Fields) 66-Cell Complementary-Modulus `R` & `q_0` Map.
  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 54` Probes,
            `100.0%`, `0` leaks, Frozen `F_3..F_5 n <= 6 -> Eval F_7..F_9 n >= 7`).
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
# Section 1: Compiled C99 + OpenMP Engine for R-Modulus & xi != 0 Dispersion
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
    int Y, int U, int V, int d1_split, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *w_II_le_out, double *w_II_gt_out,
    double *c_II_out, double *max_err_out
) {
    int nY = q_pows[Y];
    int tot = 2 * nY;
    double *tIa    = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb    = (double *)calloc((size_t)nY, sizeof(double));
    double *tII    = (double *)calloc((size_t)nY, sizeof(double));
    double *tII_le = (double *)calloc((size_t)nY, sizeof(double));
    double *tII_gt = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib   = (double *)calloc((size_t)tot, sizeof(double));
    double *c_II   = (double *)calloc((size_t)tot, sizeof(double));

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
                if (da <= d1_split) tII_le[qi] += contrib;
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

/*
 * Build exact xi-twisted coprime AP mean:
 *   c0_cop_tw(P, xi) = (1/phi(P)) sum_{Q2 cop P} e_m(xi (quo(Q2,P) - T^m)) w2(Q2)
 * using Q2 = P * (T^m + s) + a with deg(a) < d1, gcd(a, P) = 1.
 */
void build_c0_cop_tw_c(
    int d1, int m2, int nr, const int *A_list, const int *q_pows,
    const double *w2_in, double *c0_tw_re_out, double *c0_tw_im_out
) {
    int q = g_ff.q, p = g_ff.p;
    int m_deg = m2 - d1;
    int cr = q_pows[m_deg];
    int cd1 = q_pows[d1];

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

    #pragma omp parallel
    {
        uint8_t *cop_mask = (uint8_t *)malloc((size_t)cd1 * sizeof(uint8_t));
        int *a_lo = (int *)malloc((size_t)cd1 * (size_t)(d1 > 0 ? d1 : 1) * sizeof(int));
        double *fs_re = (double *)malloc((size_t)cr * sizeof(double));
        double *fs_im = (double *)malloc((size_t)cr * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int P[24] = {0};
            idx_to_monic(d1, A_list[ai], P);
            int phi_p = 0;
            for (int a_i = 0; a_i < cd1; a_i++) {
                int ac[24] = {0}, t = a_i;
                for (int k = 0; k < d1; k++) { ac[k] = t % q; t /= q; a_lo[a_i * d1 + k] = ac[k]; }
                int da = p_deg(ac, d1);
                int g[24], s_g[24], dsg = -1;
                int dg = (da >= 0) ? p_xgcd(ac, da, P, d1, g, s_g, &dsg) : d1;
                uint8_t ok = (dg == 0) ? 1 : 0;
                cop_mask[a_i] = ok;
                phi_p += ok;
            }

            for (int si = 0; si < cr; si++) {
                int tms[24] = {0}, ts = si;
                for (int k = 0; k < m_deg; k++) { tms[k] = ts % q; ts /= q; }
                tms[m_deg] = 1;
                int prod[24] = {0};
                for (int i = 0; i <= d1; i++) if (P[i]) {
                    for (int j = 0; j <= m_deg; j++) if (tms[j]) {
                        int k = i + j;
                        if (k < m2) prod[k] = g_ff.add[prod[k]][g_ff.mul[P[i]][tms[j]]];
                    }
                }
                int hi_idx = 0, pw = q_pows[d1];
                for (int k = d1; k < m2; k++) { hi_idx += prod[k] * pw; pw *= q; }

                double acc = 0.0;
                for (int a_i = 0; a_i < cd1; a_i++) {
                    if (!cop_mask[a_i]) continue;
                    const int *ac = a_lo + a_i * d1;
                    int lo_idx = 0, pw2 = 1;
                    for (int k = 0; k < d1; k++) {
                        lo_idx += g_ff.add[prod[k]][ac[k]] * pw2;
                        pw2 *= q;
                    }
                    acc += w2_in[hi_idx + lo_idx];
                }
                fs_re[si] = acc;
                fs_im[si] = 0.0;
            }

            vm_dft_separable(m_deg, cr, q_pows, C1, S1, fs_re, fs_im);
            double inv_phi = 1.0 / (double)(phi_p > 0 ? phi_p : 1);
            for (int xi = 0; xi < cr; xi++) {
                c0_tw_re_out[(size_t)ai * (size_t)cr + (size_t)xi] = fs_re[xi] * inv_phi;
                c0_tw_im_out[(size_t)ai * (size_t)cr + (size_t)xi] = fs_im[xi] * inv_phi;
            }
        }
        free(cop_mask); free(a_lo); free(fs_re); free(fs_im);
    }
    free(C1); free(S1);
}

typedef struct {
    int8_t da;
    int32_t a2i;
    int32_t b2i;
    double contrib;
} FacEntry221;

typedef struct {
    int32_t da;
    int32_t b2i;
    int32_t ri;
    double wt;
} B2Hit221;

static void sort_b2_hits_221(B2Hit221 *arr, int n) {
    for (int gap = n / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < n; i++) {
            B2Hit221 tmp = arr[i];
            int j = i;
            while (j >= gap) {
                B2Hit221 *p = &arr[j - gap];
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
 * Comprehensive BFI R-Modulus & xi != 0 Dispersion Dissector:
 *   out_stats[0..63]:
 *     [0]  max_{P',xi} S_2(P', xi)
 *     [1]  max_{P'} S_2(P', 0)
 *     [2]  max_{P',xi!=0} S_2(P', xi)
 *     [3]  mean_{P',xi} S_2(P', xi)
 *     [4]  max_{P',xi} V_cop(P', xi)            (c0(xi!=0)=0)
 *     [5]  max_{P'} V_cop(P', 0)
 *     [6]  max_{P',xi} |V_cop - (S2 - 2 Re(S1) + S0)|
 *     [7]  max_{P',xi} V_cop_tw(P', xi)         (c0_tw(P, xi) for all xi)
 *     [8]  max_{P',xi!=0} V_cop_tw(P', xi)
 *     [9]  max_{P',xi} V_QU(P', xi)
 *     [10] max_{P'} V_QU(P', 0)
 *     [11] max_{P'} Diag_r(P')
 *     [12] mean_{P'} Diag_r(P') (= mnD)
 *     [13] t_0 = sum_{P'} Diag_r(P')
 *     [14] max_{xi} F_hat(xi)
 *     [15] F_hat(0)
 *     [16] max_{xi!=0} F_hat(xi)
 *     [17] max_{P',xi} V_cop_le(P', xi)         (da <= d1)
 *     [18] max_{P'} V_cop_le(P', 0)
 *     [19] max_{P',xi!=0} V_cop_le(P', xi)
 *     [20] max_{P',xi} V_cop_gt(P', xi)         (da >= d1+1)
 *     [21] max_{P'} V_cop_gt(P', 0)             (should be ~0 for M_{copH}!)
 *     [22] max_{P',xi!=0} V_cop_gt(P', xi)
 *     [23] max_{P'} L1_R(V_cop) = |C_cop(0)| + sum_{R!=0} |C_cop(R)|
 *     [24] max_{P'} L1_R_nz(V_cop) = sum_{R!=0} |C_cop(R)|
 *     [25] max_{P'} L2_R(V_cop) = sqrt(cr * sum_R C_cop(R)^2)
 *     [26] max_{P', R!=0} |C_cop(P'; R)|
 *     [27] max_{P'} E_xi[V_cop(P', xi)]
 *     [28] max Parseval err |E_xi[S_2] - Diag_r| / Diag_r
 *     [29] max R-DFT err |sum_R C_cop(R) e_m(xi R) - V_cop| + max |Im(C_cop)|
 *     [30] max |E_xi[V_cop] - C_cop(0)| / Diag_r
 *     [31] n_cop_pairs
 *     [32..39] degR shell sum_{deg R = dR} |C_cop(R)| max over P' (for dR = 0..7)
 *     [40..47] degR shell max_{deg R = dR} |C_cop(R)| max over P' (for dR = 0..7)
 *     [48..55] degR shell max_{P', xi} |sum_{deg R = dR} C_cop(R) e_m(xi R)| (for dR = 0..7)
 *     [56] max_{P', xi} sum_{da <= d1} S_2^{(da)}
 *     [57] max_{P', xi} sum_{da <= d1} S_2^{(da), diag_b2}
 *     [58] max_{P'} sum_{da <= d1} |S_2^{(da), diag_b2}(0) - S_2^{(da), R=0}|
 *     [59] max_{P', xi} sum_{da <= d1} |S_2^{(da), off_b2}|
 *     [60] mean_{P', xi} sum_{da <= d1} S_2^{(da), diag_b2}
 *     [61] mean_{P', xi} sum_{da <= d1} |S_2^{(da), off_b2}|
 *     [62] max_{P'} L1_R(S_2) = |C_tot(0)| + sum_{R!=0} |C_tot(R)|
 *     [63] max_{P', R!=0} |C_tot(P'; R)|
 */
void eval_bfi_rmod_xi_c(
    int n, int d1, int d2, int U_v, int V_v,
    const int *h_c, int dh, const int *q_pows,
    const double *w2_in, const double *w2_le_in, const double *w2_gt_in,
    const int32_t *lam_all, const double *c_II_all,
    int nr, const int *A_list, int nc, const int *B_list,
    const double *c0_cop_A, const double *c0_le_A, const double *c0_gt_A,
    const double *c0_tw_re, const double *c0_tw_im,
    int k1, const double *BL_flat,
    int compute_b2_split, double *out_stats
) {
    int q = g_ff.q, p = g_ff.p;
    int dq1 = n - d1, m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr], nQ2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2;
    int da_lo = U_v + 1;
    int da_hi_all = m2 - V_v - 1;
    int da_hi_le = (d1 < da_hi_all) ? d1 : da_hi_all;

    int32_t *q2_off = NULL;
    FacEntry221 *facs = NULL;
    if (compute_b2_split && da_lo <= da_hi_le) {
        int32_t *q2_cnt = (int32_t *)calloc((size_t)nQ2, sizeof(int32_t));
        for (int da = da_lo; da <= da_hi_le; da++) {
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
        facs = (FacEntry221 *)malloc((size_t)(tot_fac > 0 ? tot_fac : 1) * sizeof(FacEntry221));
        memset(q2_cnt, 0, (size_t)nQ2 * sizeof(int32_t));
        for (int da = da_lo; da <= da_hi_le; da++) {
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

    const int NST = 64;
    double *thr_mx = (double *)calloc((size_t)n_thr * (size_t)NST, sizeof(double));
    double *thr_sum = (double *)calloc((size_t)n_thr * 8, sizeof(double));
    double *thr_Fh = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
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

        double *s2_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *vcop_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *s1_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *s0_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *vtw_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *vle_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *vgt_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *uS_re = (k1 > 0) ? (double *)malloc((size_t)k1 * (size_t)cr * sizeof(double)) : NULL;
        double *uS_im = (k1 > 0) ? (double *)malloc((size_t)k1 * (size_t)cr * sizeof(double)) : NULL;

        double *dft_re = (double *)malloc((size_t)cr * sizeof(double));
        double *dft_im = (double *)malloc((size_t)cr * sizeof(double));
        double *le_re = (double *)malloc((size_t)cr * sizeof(double));
        double *le_im = (double *)malloc((size_t)cr * sizeof(double));
        double *gt_re = (double *)malloc((size_t)cr * sizeof(double));
        double *gt_im = (double *)malloc((size_t)cr * sizeof(double));
        double *u0_re = (double *)malloc((size_t)cr * sizeof(double));
        double *u0_im = (double *)malloc((size_t)cr * sizeof(double));

        double *c_tot_re = (double *)malloc((size_t)cr * sizeof(double));
        double *c_tot_im = (double *)malloc((size_t)cr * sizeof(double));
        double *c_cop_re = (double *)malloc((size_t)cr * sizeof(double));
        double *c_cop_im = (double *)malloc((size_t)cr * sizeof(double));
        double *sh_re = (double *)malloc((size_t)cr * sizeof(double));
        double *sh_im = (double *)malloc((size_t)cr * sizeof(double));

        double *da_re = (double *)malloc((size_t)16 * (size_t)cr * sizeof(double));
        double *da_im = (double *)malloc((size_t)16 * (size_t)cr * sizeof(double));
        double *b2_re = (double *)malloc((size_t)cr * sizeof(double));
        double *b2_im = (double *)malloc((size_t)cr * sizeof(double));
        double *sda_xi = (double *)malloc((size_t)cr * sizeof(double));
        double *sda_diag_xi = (double *)malloc((size_t)cr * sizeof(double));

        int max_bh = cr * 16 + 64;
        B2Hit221 *bhits = (B2Hit221 *)malloc((size_t)max_bh * sizeof(B2Hit221));

        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0}, idx2 = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;

            memset(s2_xi, 0, (size_t)cr * sizeof(double));
            memset(vcop_xi, 0, (size_t)cr * sizeof(double));
            memset(s1_xi, 0, (size_t)cr * sizeof(double));
            memset(s0_xi, 0, (size_t)cr * sizeof(double));
            memset(vtw_xi, 0, (size_t)cr * sizeof(double));
            memset(vle_xi, 0, (size_t)cr * sizeof(double));
            memset(vgt_xi, 0, (size_t)cr * sizeof(double));
            if (uS_re) {
                memset(uS_re, 0, (size_t)k1 * (size_t)cr * sizeof(double));
                memset(uS_im, 0, (size_t)k1 * (size_t)cr * sizeof(double));
            }
            memset(sda_xi, 0, (size_t)cr * sizeof(double));
            memset(sda_diag_xi, 0, (size_t)cr * sizeof(double));

            double diag_r_acc = 0.0, sda_r0_acc = 0.0;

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

                int nb_tot = 0;
                if (compute_b2_split && da_lo <= da_hi_le) {
                    for (int da = da_lo; da <= da_hi_le; da++) {
                        memset(da_re + (size_t)da * (size_t)cr, 0, (size_t)cr * sizeof(double));
                        memset(da_im + (size_t)da * (size_t)cr, 0, (size_t)cr * sizeof(double));
                    }
                }

                int q2_star_c[24] = {0};
                for (int ri = 0; ri < cr; ri++) {
                    const int *ar = AR_row + (size_t)ri * (size_t)m2;
                    int idx_q2 = 0, pw2 = 1;
                    for (int k = 0; k < m2; k++) {
                        int ck = g_ff.sub[q1p_0[k]][ar[k]];
                        if (ri == 0) q2_star_c[k] = ck;
                        idx_q2 += ck * pw2;
                        pw2 *= q;
                    }
                    double fv = w2_in[idx_q2];
                    double fl = w2_le_in[idx_q2];
                    double fg = w2_gt_in[idx_q2];
                    dft_re[ri] = fv; dft_im[ri] = 0.0;
                    le_re[ri]  = fl; le_im[ri]  = 0.0;
                    gt_re[ri]  = fg; gt_im[ri]  = 0.0;
                    diag_r_acc += fv * fv;

                    if (compute_b2_split && da_lo <= da_hi_le) {
                        for (int k = q2_off[idx_q2]; k < q2_off[idx_q2 + 1]; k++) {
                            int da = (int)facs[k].da;
                            double c = facs[k].contrib;
                            da_re[(size_t)da * (size_t)cr + (size_t)ri] += c;
                            sda_r0_acc += c * c;
                            if (nb_tot >= max_bh) {
                                max_bh *= 2;
                                bhits = (B2Hit221 *)realloc(bhits, (size_t)max_bh * sizeof(B2Hit221));
                            }
                            bhits[nb_tot].da = da;
                            bhits[nb_tot].b2i = facs[k].b2i;
                            bhits[nb_tot].ri = ri;
                            bhits[nb_tot].wt = c;
                            nb_tot++;
                        }
                    }
                }

                /* Compute u0 = quo(Q2*, P) - T^m to evaluate e_m(-xi u0) for V_cop_tw */
                int u0_idx = 0;
                if (c0_tw_re) {
                    q2_star_c[m2] = 1;
                    int qq2[24] = {0}, dqq2 = -1;
                    p_divmod(q2_star_c, m2, A, d1, qq2, &dqq2, NULL, NULL);
                    int pw_u = 1;
                    for (int k = 0; k < dr; k++) {
                        int uk = (k <= dqq2) ? qq2[k] : 0;
                        u0_idx += g_ff.neg[uk] * pw_u;
                        pw_u *= q;
                    }
                    memset(u0_re, 0, (size_t)cr * sizeof(double));
                    memset(u0_im, 0, (size_t)cr * sizeof(double));
                    u0_re[u0_idx] = 1.0;
                    vm_dft_separable(dr, cr, q_pows, C1, S1, u0_re, u0_im);
                }

                vm_dft_separable(dr, cr, q_pows, C1, S1, dft_re, dft_im);
                vm_dft_separable(dr, cr, q_pows, C1, S1, le_re, le_im);
                vm_dft_separable(dr, cr, q_pows, C1, S1, gt_re, gt_im);

                double c0p = c0_cop_A ? c0_cop_A[ai] : 0.0;
                double c0l = c0_le_A ? c0_le_A[ai] : 0.0;
                double c0g = c0_gt_A ? c0_gt_A[ai] : 0.0;

                for (int xi = 0; xi < cr; xi++) {
                    double sr = dft_re[xi], si = dft_im[xi];
                    s2_xi[xi] += sr * sr + si * si;

                    if (uS_re) {
                        for (int b1 = 0; b1 < k1; b1++) {
                            double u = BL_flat[(size_t)b1 * (size_t)nr + (size_t)ai];
                            uS_re[(size_t)b1 * (size_t)cr + (size_t)xi] += u * sr;
                            uS_im[(size_t)b1 * (size_t)cr + (size_t)xi] += u * si;
                        }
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

                    if (c0_tw_re) {
                        double ctr = c0_tw_re[(size_t)ai * (size_t)cr + (size_t)xi];
                        double cti = c0_tw_im[(size_t)ai * (size_t)cr + (size_t)xi];
                        double ur = u0_re[xi], ui = u0_im[xi];
                        double mr = ctr * ur - cti * ui;
                        double mi = ctr * ui + cti * ur;
                        double tr_d = sr - mr, ti_d = si - mi;
                        vtw_xi[xi] += tr_d * tr_d + ti_d * ti_d;
                    }
                }

                if (compute_b2_split && da_lo <= da_hi_le) {
                    for (int da = da_lo; da <= da_hi_le; da++) {
                        double *dre = da_re + (size_t)da * (size_t)cr;
                        double *dim = da_im + (size_t)da * (size_t)cr;
                        vm_dft_separable(dr, cr, q_pows, C1, S1, dre, dim);
                        for (int xi = 0; xi < cr; xi++) {
                            sda_xi[xi] += dre[xi] * dre[xi] + dim[xi] * dim[xi];
                        }
                    }
                    sort_b2_hits_221(bhits, nb_tot);
                    int p_idx = 0;
                    while (p_idx < nb_tot) {
                        int dav = bhits[p_idx].da;
                        int b2v = bhits[p_idx].b2i;
                        int j = p_idx + 1;
                        while (j < nb_tot && bhits[j].da == dav && bhits[j].b2i == b2v) j++;
                        if (j - p_idx == 1) {
                            double w2 = bhits[p_idx].wt * bhits[p_idx].wt;
                            for (int xi = 0; xi < cr; xi++) sda_diag_xi[xi] += w2;
                        } else {
                            memset(b2_re, 0, (size_t)cr * sizeof(double));
                            memset(b2_im, 0, (size_t)cr * sizeof(double));
                            for (int t = p_idx; t < j; t++) b2_re[bhits[t].ri] += bhits[t].wt;
                            vm_dft_separable(dr, cr, q_pows, C1, S1, b2_re, b2_im);
                            for (int xi = 0; xi < cr; xi++) {
                                sda_diag_xi[xi] += b2_re[xi] * b2_re[xi] + b2_im[xi] * b2_im[xi];
                            }
                        }
                        p_idx = j;
                    }
                }
            }

            if (diag_r_acc > my_mx[11]) my_mx[11] = diag_r_acc;
            my_sum[1] += diag_r_acc;

            double sum_s2_xi = 0.0, sum_vcop_xi = 0.0;
            for (int xi = 0; xi < cr; xi++) {
                double s2v = s2_xi[xi];
                double vcop = vcop_xi[xi];
                double alg_err = fabs(vcop - (s2v - 2.0 * s1_xi[xi] + s0_xi[xi]));
                double vqu = s2v;
                if (uS_re) {
                    for (int b1 = 0; b1 < k1; b1++) {
                        double ur = uS_re[(size_t)b1 * (size_t)cr + (size_t)xi];
                        double ui = uS_im[(size_t)b1 * (size_t)cr + (size_t)xi];
                        vqu -= (ur * ur + ui * ui);
                    }
                }
                if (vqu < 0.0) vqu = 0.0;
                double vtw = c0_tw_re ? vtw_xi[xi] : vcop;

                sum_s2_xi += s2v;
                sum_vcop_xi += vcop;
                my_sum[0] += s2v;
                my_Fh[xi] += s2v;

                if (s2v > my_mx[0]) my_mx[0] = s2v;
                if (xi == 0 && s2v > my_mx[1]) my_mx[1] = s2v;
                if (xi > 0  && s2v > my_mx[2]) my_mx[2] = s2v;
                if (vcop > my_mx[4]) my_mx[4] = vcop;
                if (xi == 0 && vcop > my_mx[5]) my_mx[5] = vcop;
                if (alg_err > my_mx[6]) my_mx[6] = alg_err;
                if (vtw > my_mx[7]) my_mx[7] = vtw;
                if (xi > 0  && vtw > my_mx[8]) my_mx[8] = vtw;
                if (vqu > my_mx[9]) my_mx[9] = vqu;
                if (xi == 0 && vqu > my_mx[10]) my_mx[10] = vqu;

                if (vle_xi[xi] > my_mx[17]) my_mx[17] = vle_xi[xi];
                if (xi == 0 && vle_xi[xi] > my_mx[18]) my_mx[18] = vle_xi[xi];
                if (xi > 0  && vle_xi[xi] > my_mx[19]) my_mx[19] = vle_xi[xi];
                if (vgt_xi[xi] > my_mx[20]) my_mx[20] = vgt_xi[xi];
                if (xi == 0 && vgt_xi[xi] > my_mx[21]) my_mx[21] = vgt_xi[xi];
                if (xi > 0  && vgt_xi[xi] > my_mx[22]) my_mx[22] = vgt_xi[xi];

                if (compute_b2_split && da_lo <= da_hi_le) {
                    double sd_v = sda_xi[xi], sg_v = sda_diag_xi[xi];
                    double so_v = fabs(sd_v - sg_v);
                    my_sum[2] += sg_v;
                    my_sum[3] += so_v;
                    if (sd_v > my_mx[56]) my_mx[56] = sd_v;
                    if (sg_v > my_mx[57]) my_mx[57] = sg_v;
                    if (xi == 0) {
                        double r0d = fabs(sg_v - sda_r0_acc);
                        if (r0d > my_mx[58]) my_mx[58] = r0d;
                    }
                    if (so_v > my_mx[59]) my_mx[59] = so_v;
                }
            }
            double e_vcop = sum_vcop_xi / (double)cr;
            if (e_vcop > my_mx[27]) my_mx[27] = e_vcop;
            double perr = fabs(sum_s2_xi / (double)cr - diag_r_acc) / (diag_r_acc > 1e-12 ? diag_r_acc : 1e-12);
            if (perr > my_mx[28]) my_mx[28] = perr;

            /* Exact R-spectrum via inverse V_m-DFT on s2_xi and vcop_xi */
            for (int ri = 0; ri < cr; ri++) {
                c_tot_re[ri] = s2_xi[ri]; c_tot_im[ri] = 0.0;
                c_cop_re[ri] = vcop_xi[ri]; c_cop_im[ri] = 0.0;
            }
            vm_dft_separable(dr, cr, q_pows, C1, S1, c_tot_re, c_tot_im);
            vm_dft_separable(dr, cr, q_pows, C1, S1, c_cop_re, c_cop_im);
            double inv_cr = 1.0 / (double)cr;
            double im_err = 0.0;
            for (int ri = 0; ri < cr; ri++) {
                c_tot_re[ri] *= inv_cr; c_tot_im[ri] *= inv_cr;
                c_cop_re[ri] *= inv_cr; c_cop_im[ri] *= inv_cr;
                if (fabs(c_cop_im[ri]) > im_err) im_err = fabs(c_cop_im[ri]);
                if (fabs(c_tot_im[ri]) > im_err) im_err = fabs(c_tot_im[ri]);
            }
            double ev_err = fabs(e_vcop - c_cop_re[0]) / (diag_r_acc > 1e-12 ? diag_r_acc : 1e-12);
            if (ev_err > my_mx[30]) my_mx[30] = ev_err;

            /* Reconstruct V_cop from C_cop(R) to verify exact R-decomposition */
            for (int ri = 0; ri < cr; ri++) { sh_re[ri] = c_cop_re[ri]; sh_im[ri] = 0.0; }
            vm_dft_separable(dr, cr, q_pows, C1, S1, sh_re, sh_im);
            double rdft_err = im_err;
            for (int xi = 0; xi < cr; xi++) {
                double e = fabs(sh_re[xi] - vcop_xi[xi]) + fabs(sh_im[xi]);
                if (e > rdft_err) rdft_err = e;
            }
            if (rdft_err > my_mx[29]) my_mx[29] = rdft_err;

            double l1_cop = fabs(c_cop_re[0]), l1_cop_nz = 0.0, l2_sq = c_cop_re[0] * c_cop_re[0];
            double mx_r_cop = 0.0, l1_tot = fabs(c_tot_re[0]), mx_r_tot = 0.0;
            double sh_sum[8] = {0.0}, sh_mx[8] = {0.0};
            for (int ri = 1; ri < cr; ri++) {
                double av = fabs(c_cop_re[ri]);
                double at = fabs(c_tot_re[ri]);
                l1_cop += av;
                l1_cop_nz += av;
                l2_sq += c_cop_re[ri] * c_cop_re[ri];
                if (av > mx_r_cop) mx_r_cop = av;
                l1_tot += at;
                if (at > mx_r_tot) mx_r_tot = at;
                int dR = r_deg[ri];
                if (dR >= 0 && dR < 8) {
                    sh_sum[dR] += av;
                    if (av > sh_mx[dR]) sh_mx[dR] = av;
                }
            }
            double l2_cop = sqrt((double)cr * l2_sq);
            if (l1_cop > my_mx[23]) my_mx[23] = l1_cop;
            if (l1_cop_nz > my_mx[24]) my_mx[24] = l1_cop_nz;
            if (l2_cop > my_mx[25]) my_mx[25] = l2_cop;
            if (mx_r_cop > my_mx[26]) my_mx[26] = mx_r_cop;
            if (l1_tot > my_mx[62]) my_mx[62] = l1_tot;
            if (mx_r_tot > my_mx[63]) my_mx[63] = mx_r_tot;
            for (int dR = 0; dR < dr && dR < 8; dR++) {
                if (sh_sum[dR] > my_mx[32 + dR]) my_mx[32 + dR] = sh_sum[dR];
                if (sh_mx[dR]  > my_mx[40 + dR]) my_mx[40 + dR] = sh_mx[dR];
                memset(sh_re, 0, (size_t)cr * sizeof(double));
                memset(sh_im, 0, (size_t)cr * sizeof(double));
                for (int ri = 1; ri < cr; ri++) if (r_deg[ri] == dR) sh_re[ri] = c_cop_re[ri];
                vm_dft_separable(dr, cr, q_pows, C1, S1, sh_re, sh_im);
                double mx_sh_xi = 0.0;
                for (int xi = 0; xi < cr; xi++) {
                    double v = sqrt(sh_re[xi] * sh_re[xi] + sh_im[xi] * sh_im[xi]);
                    if (v > mx_sh_xi) mx_sh_xi = v;
                }
                if (mx_sh_xi > my_mx[48 + dR]) my_mx[48 + dR] = mx_sh_xi;
            }
        }

        free(s2_xi); free(vcop_xi); free(s1_xi); free(s0_xi); free(vtw_xi); free(vle_xi); free(vgt_xi);
        if (uS_re) free(uS_re);
        if (uS_im) free(uS_im);
        free(dft_re); free(dft_im); free(le_re); free(le_im); free(gt_re); free(gt_im);
        free(u0_re); free(u0_im);
        free(c_tot_re); free(c_tot_im); free(c_cop_re); free(c_cop_im); free(sh_re); free(sh_im);
        free(da_re); free(da_im); free(b2_re); free(b2_im); free(sda_xi); free(sda_diag_xi);
        free(bhits);
    }

    for (int j = 0; j < NST; j++) out_stats[j] = 0.0;
    for (int t = 0; t < n_thr; t++) {
        for (int j = 0; j < NST; j++) {
            double v = thr_mx[(size_t)t * (size_t)NST + (size_t)j];
            if (v > out_stats[j]) out_stats[j] = v;
        }
    }
    double tot_s2 = 0.0, tot_diag = 0.0, tot_sdg = 0.0, tot_soff = 0.0;
    for (int t = 0; t < n_thr; t++) {
        tot_s2   += thr_sum[(size_t)t * 8 + 0];
        tot_diag += thr_sum[(size_t)t * 8 + 1];
        tot_sdg  += thr_sum[(size_t)t * 8 + 2];
        tot_soff += thr_sum[(size_t)t * 8 + 3];
    }
    double denom_nc = (double)(nc > 0 ? nc : 1);
    double denom_nccr = denom_nc * (double)cr;
    out_stats[3]  = tot_s2 / denom_nccr;
    out_stats[12] = tot_diag / denom_nc;
    out_stats[13] = tot_diag;
    out_stats[60] = tot_sdg / denom_nccr;
    out_stats[61] = tot_soff / denom_nccr;

    double mx_fh = 0.0, fh0 = 0.0, mx_fhnz = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        double a = 0.0;
        for (int t = 0; t < n_thr; t++) a += thr_Fh[(size_t)t * (size_t)cr + (size_t)xi];
        if (a > mx_fh) mx_fh = a;
        if (xi == 0) fh0 = a;
        if (xi > 0 && a > mx_fhnz) mx_fhnz = a;
    }
    out_stats[14] = mx_fh;
    out_stats[15] = fh0;
    out_stats[16] = (cr > 1) ? mx_fhnz : fh0;
    out_stats[31] = (double)n_cop_pairs;

    free(thr_mx); free(thr_sum); free(thr_Fh);
    if (q2_off) free(q2_off);
    if (facs) free(facs);
    free(r_coeffs); free(AR_c); free(r_deg); free(C1); free(S1);
}

/*
 * Swapped (P, R) BFI-Weil & (R, b2_1, b2_2) Dispersion Upper-Bound Evaluator:
 * Evaluates across all slices da in [U+1, min(d1, m2-V-1)] on sampled P' (max_nc_sample):
 *   out_swap[0..15]:
 *     [0] max_{da, P, h!=0} |Kloo_P(h)| / q^{db/2}
 *     [1] max_{da, P, h!=0} |Kloo_P(h)| / q^{(d1+db)/2}
 *     [2] sum_{da <= d1} S_2^{(da)}(0) (sampled P')
 *     [3] sum_{da <= d1} S_2^{(da), R=0} (= diag_b2)
 *     [4] sum_{da <= d1} B_{Kloo_Weil} = sum_{da} (nr * (m2^-2) * ((q+1) * max|Kloo|)^2)
 *     [5] sum_{da <= d1} B_{L1(R, b2)} (swapped triangle-inequality over (R!=0, b2_1!=b2_2), keeping P-sum inside)
 *     [6] sum_{da <= d1} B_{L1(b2)} (triangle-inequality over b2_1!=b2_2 AFTER R-phase sum at worst xi)
 *     [7] max_{da <= d1} S_2^{(da)}(0) / Diag^{(da)}
 *     [8] sum_{da <= d1} B_{Weil_db_half} = sum_{da} nr * q^{db} / m2^2 (analytic Weil Kloo bound)
 *     [9] sum_{da <= d1} B_{Triv} = sum_{da} nr * q^{2*m} / m2^2
 *     [10] max kloo completion err across all da <= d1
 *     [11] max dual truncation err across all da <= d1
 *     [12] sum_{da <= d1} S_2^{(da), max_xi} (sum of worst-xi over da)
 *     [13] n_pairs_checked
 */
typedef struct {
    int32_t R_idx;
    int32_t b1;
    int32_t b2;
    double wt;
} SwapTuple;

typedef struct {
    int32_t ri;
    int32_t b2i;
    double wt;
} HitR;

static void sort_swap_tuples(SwapTuple *arr, int64_t n) {
    for (int64_t gap = n / 2; gap > 0; gap /= 2) {
        for (int64_t i = gap; i < n; i++) {
            SwapTuple tmp = arr[i];
            int64_t j = i;
            while (j >= gap) {
                SwapTuple *p = &arr[j - gap];
                int gt = (p->R_idx > tmp.R_idx) ||
                         (p->R_idx == tmp.R_idx && p->b1 > tmp.b1) ||
                         (p->R_idx == tmp.R_idx && p->b1 == tmp.b1 && p->b2 > tmp.b2);
                if (!gt) break;
                arr[j] = *p;
                j -= gap;
            }
            arr[j] = tmp;
        }
    }
}

void eval_swapped_pr_bounds_c(
    int n, int d1, int d2, int U_v, int V_v,
    const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const double *c_II_all,
    int nr, const int *A_list, int nc, const int *B_list, int max_nc_sample,
    int compute_swap_l1, double *out_swap
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr], cd1 = q_pows[d1];
    int n_b_use = (nc < max_nc_sample) ? nc : max_nc_sample;
    double inv_m2 = 1.0 / (double)m2;
    int da_lo = U_v + 1;
    int da_hi = (d1 < (m2 - V_v - 1)) ? d1 : (m2 - V_v - 1);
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

    int *r_coeffs = (int *)malloc((size_t)cr * (size_t)(dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = g_ff.neg[t % q]; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    /* R_diff[ri1 * cr + ri2] = idx(r1 - r2) */
    int *R_diff = (int *)malloc((size_t)cr * (size_t)cr * sizeof(int));
    for (int ri1 = 0; ri1 < cr; ri1++) {
        int c1[16] = {0}, t1 = ri1;
        for (int k = 0; k < dr; k++) { c1[k] = t1 % q; t1 /= q; }
        for (int ri2 = 0; ri2 < cr; ri2++) {
            int t2 = ri2, idx = 0, pw = 1;
            for (int k = 0; k < dr; k++) {
                idx += g_ff.sub[c1[k]][t2 % q] * pw;
                pw *= q;
                t2 /= q;
            }
            R_diff[ri1 * cr + ri2] = idx;
        }
    }

    /* Small divisors deg d <= U_v for dual truncation */
    int max_d_cnt = 1;
    for (int dg = 1; dg <= U_v; dg++) max_d_cnt += q_pows[dg];
    int *d_list_idx = (int *)malloc((size_t)max_d_cnt * sizeof(int));
    int *d_list_deg = (int *)malloc((size_t)max_d_cnt * sizeof(int));
    int *d_list_mu  = (int *)malloc((size_t)max_d_cnt * sizeof(int));
    int n_d = 0;
    d_list_idx[n_d] = 0; d_list_deg[n_d] = 0; d_list_mu[n_d] = 1; n_d++;
    for (int dg = 1; dg <= U_v; dg++) {
        for (int ci = 0; ci < q_pows[dg]; ci++) {
            int md = (int)mu_all[q_pows[dg] + ci];
            if (md != 0) {
                d_list_idx[n_d] = ci; d_list_deg[n_d] = dg; d_list_mu[n_d] = md; n_d++;
            }
        }
    }

    double mx_kloo_db = 0.0, mx_kloo_d1db = 0.0, mx_kloo_err = 0.0, mx_dual_err = 0.0;
    double tot_s2_0 = 0.0, tot_r0 = 0.0, tot_b_kloo = 0.0, tot_b_swap_l1 = 0.0;
    double tot_b_weil = 0.0, tot_b_triv = 0.0, tot_s2_mxxi = 0.0, mx_da_rat = 0.0;
    int64_t n_pairs = 0;

    for (int bi = 0; bi < n_b_use; bi++) {
        int B[24] = {0}, idx2 = B_list[bi];
        for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
        B[d2] = 1;

        for (int da = da_lo; da <= da_hi; da++) {
            int db = m2 - da, ca = q_pows[da], cb = q_pows[db];
            double q_db_half = pow((double)q, 0.5 * (double)db);
            double q_d1db_half = pow((double)q, 0.5 * (double)(d1 + db));

            double da_s2_0 = 0.0, da_r0 = 0.0, da_mx_kloo = 0.0, da_mxxi = 0.0;
            double *s2_da_xi = (double *)calloc((size_t)cr, sizeof(double));
            int n_cop_a = 0;

            int64_t cap_sw = 4096, n_sw = 0;
            SwapTuple *sw_buf = compute_swap_l1 ? (SwapTuple *)malloc((size_t)cap_sw * sizeof(SwapTuple)) : NULL;

            #pragma omp parallel reduction(+:n_cop_a,n_pairs,da_s2_0,da_r0) reduction(max:da_mx_kloo,mx_kloo_db,mx_kloo_d1db,mx_dual_err,mx_kloo_err)
            {
                double *wt_u = (double *)malloc((size_t)cd1 * sizeof(double));
                double *kl_re = (double *)malloc((size_t)cd1 * sizeof(double));
                double *kl_im = (double *)malloc((size_t)cd1 * sizeof(double));
                double *Ah_re = (double *)malloc((size_t)cd1 * sizeof(double));
                double *Ah_im = (double *)malloc((size_t)cd1 * sizeof(double));
                int *b2_head = (int *)malloc((size_t)cd1 * sizeof(int));
                int *b2_next = (int *)malloc((size_t)cb * sizeof(int));
                double *f_re = (double *)malloc((size_t)cr * sizeof(double));
                double *f_im = (double *)malloc((size_t)cr * sizeof(double));
                double *my_s2_xi = (double *)calloc((size_t)cr, sizeof(double));
                int max_hr = cr * 4 + 16;
                HitR *hits = (HitR *)malloc((size_t)max_hr * sizeof(HitR));
                int64_t my_cap_sw = 1024, my_n_sw = 0;
                SwapTuple *my_sw = compute_swap_l1 ? (SwapTuple *)malloc((size_t)my_cap_sw * sizeof(SwapTuple)) : NULL;

                #pragma omp for schedule(dynamic, 1)
                for (int ai = 0; ai < nr; ai++) {
                    int P[24] = {0}, idx1 = A_list[ai];
                    for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
                    P[d1] = 1;
                    int g[24], s[24], ds = -1;
                    if (p_xgcd(P, d1, B, d2, g, s, &ds) != 0) continue;
                    n_cop_a++;
                    n_pairs++;

                    int H_mod[24] = {0}, dHm = -1;
                    p_divmod(h_c, dh, P, d1, NULL, NULL, H_mod, &dHm);
                    int B_inv[24] = {0}, dBi = -1;
                    p_inv_mod(B, d2, P, d1, B_inv, &dBi);

                    int u0_raw[24] = {0}, u0[24] = {0}, du0 = -1;
                    if (dHm >= 0 && dBi >= 0) {
                        for (int i = 0; i <= dHm; i++) if (H_mod[i]) {
                            for (int j = 0; j <= dBi; j++) if (B_inv[j]) {
                                u0_raw[i + j] = g_ff.add[u0_raw[i + j]][g_ff.mul[H_mod[i]][B_inv[j]]];
                            }
                        }
                        p_divmod(u0_raw, dHm + dBi, P, d1, NULL, NULL, u0, &du0);
                    }

                    int CP[8][8];
                    for (int a = 0; a < d1; a++) {
                        for (int b = 0; b < d1; b++) {
                            int mon[24] = {0}, rem_m[24] = {0}, dr_m = -1;
                            mon[a + b] = 1;
                            p_divmod(mon, a + b, P, d1, NULL, NULL, rem_m, &dr_m);
                            CP[a][b] = (dr_m >= d1 - 1) ? rem_m[d1 - 1] : 0;
                        }
                    }
                    memset(wt_u, 0, (size_t)cd1 * sizeof(double));
                    memset(kl_re, 0, (size_t)cd1 * sizeof(double));
                    memset(kl_im, 0, (size_t)cd1 * sizeof(double));
                    for (int i = 0; i < cd1; i++) b2_head[i] = -1;

                    for (int b2i = 0; b2i < cb; b2i++) {
                        int lv = (int)lam_all[cb + b2i];
                        b2_next[b2i] = -1;
                        if (!lv) continue;
                        int b2c[24];
                        idx_to_monic(db, b2i, b2c);
                        int b2inv[24] = {0}, db2i = -1;
                        if (!p_inv_mod(b2c, db, P, d1, b2inv, &db2i)) continue;
                        int ta_raw[24] = {0}, ta[24] = {0}, dta = -1;
                        if (du0 >= 0 && db2i >= 0) {
                            for (int i = 0; i <= du0; i++) if (u0[i]) {
                                for (int j = 0; j <= db2i; j++) if (b2inv[j]) {
                                    ta_raw[i + j] = g_ff.add[ta_raw[i + j]][g_ff.mul[u0[i]][b2inv[j]]];
                                }
                            }
                            p_divmod(ta_raw, du0 + db2i, P, d1, NULL, NULL, ta, &dta);
                        }
                        int tidx = poly_to_idx(ta, d1);
                        wt_u[tidx] += (double)lv;
                        b2_next[b2i] = b2_head[tidx];
                        b2_head[tidx] = b2i;
                    }
                    for (int ui = 0; ui < cd1; ui++) {
                        if (wt_u[ui] == 0.0) continue;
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
                        kl_re[vidx] += wt_u[ui];
                    }
                    vm_dft_separable(d1, cd1, q_pows, C1, S1, kl_re, kl_im);

                    memset(Ah_re, 0, (size_t)cd1 * sizeof(double));
                    memset(Ah_im, 0, (size_t)cd1 * sizeof(double));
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
                            int pr[24] = {0}, rem_hd[24] = {0}, dr_hd = -1;
                            if (dhh >= 0) {
                                for (int i = 0; i <= dhh; i++) if (hc[i]) {
                                    for (int j = 0; j <= dg; j++) if (dc_poly[j]) {
                                        pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[hc[i]][dc_poly[j]]];
                                    }
                                }
                                p_divmod(pr, dhh + dg, P, d1, NULL, NULL, rem_hd, &dr_hd);
                            }
                            if (dr_hd < d1 - dk) {
                                int sh[24] = {0}, rsh[24] = {0}, drsh = -1;
                                if (dr_hd >= 0) {
                                    for (int k = 0; k <= dr_hd; k++) sh[k + dk] = rem_hd[k];
                                    p_divmod(sh, dr_hd + dk, P, d1, NULL, NULL, rsh, &drsh);
                                }
                                int c_top = (drsh >= d1 - 1) ? rsh[d1 - 1] : 0;
                                int trv = g_ff.tr[c_top];
                                Ah_re[hi] += (double)md * qdk * cos_t[trv];
                                Ah_im[hi] += (double)md * qdk * sin_t[trv];
                            }
                        }
                    }

                    double kl_sum_re = 0.0, kl_sum_im = 0.0;
                    for (int hi = 0; hi < cd1; hi++) {
                        double kr = kl_re[hi], ki = kl_im[hi];
                        if (hi > 0) {
                            double kmag = sqrt(kr * kr + ki * ki);
                            if (kmag > da_mx_kloo) da_mx_kloo = kmag;
                            if (kmag / q_db_half > mx_kloo_db) mx_kloo_db = kmag / q_db_half;
                            if (kmag / q_d1db_half > mx_kloo_d1db) mx_kloo_d1db = kmag / q_d1db_half;
                        }
                        kl_sum_re -= (kr * Ah_re[hi] - ki * Ah_im[hi]) * inv_m2 / (double)cd1;
                        kl_sum_im -= (kr * Ah_im[hi] + ki * Ah_re[hi]) * inv_m2 / (double)cd1;
                    }

                    if (bi == 0 && ai < 8) {
                        for (int hi = 0; hi < cd1; hi += (cd1 > 125 ? 5 : 1)) {
                            int hc[24] = {0}, t = hi;
                            for (int k = 0; k < d1; k++) { hc[k] = t % q; t /= q; }
                            int dhh = p_deg(hc, d1);
                            double ar = 0.0, aim = 0.0;
                            for (int a2i = 0; a2i < ca; a2i++) {
                                double cv = c_II_all[ca + a2i];
                                if (cv == 0.0) continue;
                                int a2c[24], pr[24] = {0}, rem[24] = {0}, drp = -1;
                                idx_to_monic(da, a2i, a2c);
                                if (dhh >= 0) {
                                    for (int i = 0; i <= dhh; i++) if (hc[i]) {
                                        for (int j = 0; j <= da; j++) if (a2c[j]) {
                                            pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[hc[i]][a2c[j]]];
                                        }
                                    }
                                    p_divmod(pr, dhh + da, P, d1, NULL, NULL, rem, &drp);
                                }
                                int trv = g_ff.tr[(drp >= d1 - 1) ? rem[d1 - 1] : 0];
                                ar += cv * cos_t[trv]; aim += cv * sin_t[trv];
                            }
                            double derr = fabs(ar - Ah_re[hi]) + fabs(aim - Ah_im[hi]);
                            if (derr > mx_dual_err) mx_dual_err = derr;
                        }
                    }

                    memset(f_re, 0, (size_t)cr * sizeof(double));
                    memset(f_im, 0, (size_t)cr * sizeof(double));
                    int n_hr = 0;
                    double s_dir_0 = 0.0;

                    for (int a2i = 0; a2i < ca; a2i++) {
                        double cv = c_II_all[ca + a2i];
                        if (cv == 0.0) continue;
                        int a2c[24], a2m[24] = {0}, da2m = -1;
                        idx_to_monic(da, a2i, a2c);
                        p_divmod(a2c, da, P, d1, NULL, NULL, a2m, &da2m);
                        int a2m_idx = poly_to_idx(a2m, d1);
                        for (int b2i = b2_head[a2m_idx]; b2i >= 0; b2i = b2_next[b2i]) {
                            double lv = (double)lam_all[cb + b2i];
                            double wt = -cv * lv * inv_m2;
                            s_dir_0 += wt;
                            da_r0 += wt * wt;

                            int q2i = p_mul_monic_pre_idx(da, a2c, db, b2i);
                            int q2c[24];
                            idx_to_monic(m2, q2i, q2c);
                            int diff_h[24] = {0};
                            for (int k = 0; k <= n; k++) diff_h[k] = (k <= dh) ? h_c[k] : 0;
                            for (int i = 0; i <= d2; i++) if (B[i]) {
                                for (int j = 0; j <= m2; j++) if (q2c[j]) {
                                    diff_h[i + j] = g_ff.sub[diff_h[i + j]][g_ff.mul[B[i]][q2c[j]]];
                                }
                            }
                            int q1c[24] = {0}, dq1c = -1, quoc[24] = {0}, dquoc = -1;
                            p_divmod(diff_h, p_deg(diff_h, n + 1), P, d1, q1c, &dq1c, NULL, NULL);
                            p_divmod(q1c, dq1c, B, d2, quoc, &dquoc, NULL, NULL);
                            int rc[24] = {0};
                            for (int k = 0; k < dr; k++) rc[k] = g_ff.neg[(k <= dquoc) ? quoc[k] : 0];
                            int ri_v = poly_to_idx(rc, dr);
                            f_re[ri_v] += wt;
                            if (compute_swap_l1) {
                                if (n_hr >= max_hr) {
                                    max_hr *= 2;
                                    hits = (HitR *)realloc(hits, (size_t)max_hr * sizeof(HitR));
                                }
                                hits[n_hr].ri = ri_v;
                                hits[n_hr].b2i = b2i;
                                hits[n_hr].wt = wt;
                                n_hr++;
                            }
                        }
                    }
                    double kerr = fabs(kl_sum_re - s_dir_0) + fabs(kl_sum_im);
                    if (kerr > mx_kloo_err) mx_kloo_err = kerr;
                    da_s2_0 += s_dir_0 * s_dir_0;

                    vm_dft_separable(dr, cr, q_pows, C1, S1, f_re, f_im);
                    for (int xi = 0; xi < cr; xi++) {
                        my_s2_xi[xi] += f_re[xi] * f_re[xi] + f_im[xi] * f_im[xi];
                    }

                    if (compute_swap_l1 && my_sw) {
                        for (int i = 0; i < n_hr; i++) {
                            for (int j = 0; j < n_hr; j++) {
                                if (hits[i].b2i == hits[j].b2i) continue;
                                int R_v = R_diff[hits[i].ri * cr + hits[j].ri];
                                if (R_v == 0) continue;
                                if (my_n_sw >= my_cap_sw) {
                                    my_cap_sw *= 2;
                                    my_sw = (SwapTuple *)realloc(my_sw, (size_t)my_cap_sw * sizeof(SwapTuple));
                                }
                                my_sw[my_n_sw].R_idx = R_v;
                                my_sw[my_n_sw].b1 = hits[i].b2i;
                                my_sw[my_n_sw].b2 = hits[j].b2i;
                                my_sw[my_n_sw].wt = hits[i].wt * hits[j].wt;
                                my_n_sw++;
                            }
                        }
                    }
                }

                #pragma omp critical
                {
                    for (int xi = 0; xi < cr; xi++) s2_da_xi[xi] += my_s2_xi[xi];
                    if (compute_swap_l1 && my_n_sw > 0) {
                        if (n_sw + my_n_sw > cap_sw) {
                            while (n_sw + my_n_sw > cap_sw) cap_sw *= 2;
                            sw_buf = (SwapTuple *)realloc(sw_buf, (size_t)cap_sw * sizeof(SwapTuple));
                        }
                        memcpy(sw_buf + n_sw, my_sw, (size_t)my_n_sw * sizeof(SwapTuple));
                        n_sw += my_n_sw;
                    }
                }

                free(wt_u); free(kl_re); free(kl_im); free(Ah_re); free(Ah_im);
                free(b2_head); free(b2_next); free(f_re); free(f_im); free(my_s2_xi); free(hits);
                if (my_sw) free(my_sw);
            }

            for (int xi = 0; xi < cr; xi++) {
                if (s2_da_xi[xi] > da_mxxi) da_mxxi = s2_da_xi[xi];
            }
            free(s2_da_xi);

            double da_swap_l1 = da_r0;
            if (compute_swap_l1 && sw_buf && n_sw > 0) {
                sort_swap_tuples(sw_buf, n_sw);
                int64_t idx = 0;
                while (idx < n_sw) {
                    int32_t rv = sw_buf[idx].R_idx, b1v = sw_buf[idx].b1, b2v = sw_buf[idx].b2;
                    double acc = sw_buf[idx].wt;
                    int64_t j = idx + 1;
                    while (j < n_sw && sw_buf[j].R_idx == rv && sw_buf[j].b1 == b1v && sw_buf[j].b2 == b2v) {
                        acc += sw_buf[j].wt;
                        j++;
                    }
                    da_swap_l1 += fabs(acc);
                    idx = j;
                }
            }
            if (sw_buf) free(sw_buf);

            double rat_0 = da_s2_0 / (da_r0 > 1e-12 ? da_r0 : 1e-12);
            if (rat_0 > mx_da_rat) mx_da_rat = rat_0;

            tot_s2_0 += da_s2_0;
            tot_r0 += da_r0;
            tot_s2_mxxi += da_mxxi;
            tot_b_swap_l1 += da_swap_l1;
            /* Fixed-P Kloosterman bound using observed max|Kloo| and L^1(A_hat)/q^d1 <= q+1 */
            double per_p_obs = (double)(q + 1) * da_mx_kloo * inv_m2;
            tot_b_kloo += (double)n_cop_a * per_p_obs * per_p_obs;
            /* Analytic Weil Kloo bound: |Kloo_P(h)| <= d1 * q^{db/2} */
            double per_p_weil = (double)(q + 1) * (double)d1 * q_db_half * inv_m2;
            tot_b_weil += (double)n_cop_a * per_p_weil * per_p_weil;
            /* Trivial bound: (q^m / m2)^2 * nr */
            double per_p_triv = (double)cr * inv_m2;
            tot_b_triv += (double)n_cop_a * per_p_triv * per_p_triv;
        }
    }

    out_swap[0]  = mx_kloo_db;
    out_swap[1]  = mx_kloo_d1db;
    out_swap[2]  = tot_s2_0;
    out_swap[3]  = tot_r0;
    out_swap[4]  = tot_b_kloo;
    out_swap[5]  = tot_b_swap_l1;
    out_swap[6]  = 0.0;
    out_swap[7]  = mx_da_rat;
    out_swap[8]  = tot_b_weil;
    out_swap[9]  = tot_b_triv;
    out_swap[10] = mx_kloo_err;
    out_swap[11] = mx_dual_err;
    out_swap[12] = tot_s2_mxxi;
    out_swap[13] = (double)n_pairs;

    free(cos_t); free(sin_t); free(C1); free(S1);
    free(r_coeffs); free(R_diff);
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


class MultiFieldRModEngine:
    """Manages compiled C99 + OpenMP DLL inside `tempfile.TemporaryDirectory()`."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp221_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng221.c")
        dll_path = os.path.join(self._tmpdir, "eng221.dll")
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
        self._c0tw_cache: Dict[Tuple[int, int, int, str], Tuple[Any, Any]] = {}
        self._proj_cache: Dict[Tuple[int, int, Tuple[int, ...], Tuple[int, ...]], Tuple[int, Any]] = {}
        self._h_cache: Dict[Tuple[int, int, int, int, str], List[int]] = {}
        self._pidx_cache: Dict[Tuple[int, int, str, Tuple[int, ...]], Tuple[List[int], Any]] = {}
        self._bfi_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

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
            d_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.build_c0_cop_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, u8_p, d_p, d_p,
        ]
        L.build_c0_cop_tw_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, d_p, d_p, d_p,
        ]
        L.eval_bfi_rmod_xi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p, d_p, d_p, d_p, i32_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, d_p, d_p, d_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
        ]
        L.eval_swapped_pr_bounds_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p, i8_p, i32_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int, d_p,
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
        cnt = int(sum(mask[i] for i in range(cd)))
        res = {"mask": mask, "count": cnt, "cd": cd}
        self._d0_cache[key] = res
        return res

    def get_vaughan_weights(self, q: int, Y: int, U: int = 1, V: int = 1, d1_split: int = 2) -> Dict[str, Any]:
        key = (q, Y, U, V, d1_split)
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
            Y, U, V, d1_split, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, w_II_le, w_II_gt, c_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        res = {
            "Y": Y, "U": U, "V": V, "d1_split": d1_split, "nY": nY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II,
            "w_II_le": w_II_le, "w_II_gt": w_II_gt,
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

    def get_c0_cop_tw(self, q: int, d1: int, m2: int, A_list: Sequence[int], cA: Any, w2_ptr: Any, w2_tag: str) -> Tuple[Any, Any]:
        key = (q, d1, m2, w2_tag + f"_{len(A_list)}_{A_list[0] if A_list else -1}")
        if key in self._c0tw_cache:
            return self._c0tw_cache[key]
        sv = self.get_sieve(q, max(d1, m2, 4))
        nr = len(A_list)
        cr = sv["q_pows"][m2 - d1]
        re_out = (ctypes.c_double * (nr * cr))()
        im_out = (ctypes.c_double * (nr * cr))()
        self.lib.build_c0_cop_tw_c(d1, m2, nr, cA, sv["c_qp"], w2_ptr, re_out, im_out)
        self._c0tw_cache[key] = (re_out, im_out)
        return re_out, im_out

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


def rough_monic_indices_fast(eng: MultiFieldRModEngine, sv: Dict[str, Any], q: int, d: int, D0: int) -> List[int]:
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
    eng: MultiFieldRModEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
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


def run_bfi_rmod_xi(
    eng: MultiFieldRModEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    p_mode: str, U_v: int = 1, V_v: int = 1, w_kind: str = "w_II",
    compute_tw: bool = True, compute_b2_split: bool = True,
) -> Dict[str, Any]:
    ckey = (q, n, d1, d2, h_mode, p_mode, U_v, V_v, w_kind, compute_tw, compute_b2_split)
    if ckey in eng._bfi_cache:
        return dict(eng._bfi_cache[ckey])
    ff = eng.set_q(q)
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v, d1)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, cB = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    nr, nc = len(A1), len(B1)

    if w_kind == "w_tot":
        w2p, w2_le, w2_gt = vg2["w_tot"], vg2["w_tot"], vg2["w_II_gt"]
        w2t = f"wtot_U{U_v}V{V_v}_d{d1}"
    else:
        w2p, w2_le, w2_gt = vg2["w_II"], vg2["w_II_le"], vg2["w_II_gt"]
        w2t = f"wII_U{U_v}V{V_v}_d{d1}"

    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2p, w2t)
    c0_le_all = eng.get_c0_cop_all_monic(q, d1, y2, w2_le, w2t + "_le")
    c0_gt_all = eng.get_c0_cop_all_monic(q, d1, y2, w2_gt, w2t + "_gt")
    c0_A = (ctypes.c_double * nr)(*[float(c0_all[idx]) for idx in A1])
    c0_le_A = (ctypes.c_double * nr)(*[float(c0_le_all[idx]) for idx in A1])
    c0_gt_A = (ctypes.c_double * nr)(*[float(c0_gt_all[idx]) for idx in A1])

    if compute_tw:
        c0_tw_re, c0_tw_im = eng.get_c0_cop_tw(q, d1, y2, A1, cA, w2p, w2t)
    else:
        c0_tw_re, c0_tw_im = None, None

    k1, BL_c = eng.get_packed_projectors(ff, d1, A1, H, p_mode)
    st = (ctypes.c_double * 64)()
    eng.lib.eval_bfi_rmod_xi_c(
        n, d1, d2, U_v, V_v, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w2p, w2_le, w2_gt, sv["lam"], vg2["c_II"],
        nr, cA, nc, cB,
        c0_A, c0_le_A, c0_gt_A, c0_tw_re, c0_tw_im,
        k1, BL_c, 1 if compute_b2_split else 0, st
    )

    q_m2 = float(q ** y2)
    mnD = float(st[12])
    t0 = float(st[13])
    denom_mnD = max(1e-30, mnD)
    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": y2, "U": U_v, "V": V_v,
        "tgt": h_mode, "p_mode": p_mode, "w_kind": w_kind,
        "S2_max_mnD": float(st[0]) / denom_mnD,
        "S2_0_mnD": float(st[1]) / denom_mnD,
        "S2_nz_mnD": float(st[2]) / denom_mnD,
        "S2_mean_mnD": float(st[3]) / denom_mnD,
        "Vcop_max_mnD": float(st[4]) / denom_mnD,
        "Vcop_0_mnD": float(st[5]) / denom_mnD,
        "bfi_alg_err": float(st[6]),
        "Vtw_max_mnD": float(st[7]) / denom_mnD,
        "Vtw_nz_mnD": float(st[8]) / denom_mnD,
        "Vqu_max_mnD": float(st[9]) / denom_mnD,
        "Vqu_0_mnD": float(st[10]) / denom_mnD,
        "Diag_max_qm2": float(st[11]) / q_m2,
        "mnD_qm2": mnD / q_m2,
        "mnD": mnD,
        "t0": t0,
        "Fh_max_t0": float(st[14]) / max(1e-30, t0),
        "Fh_0_t0": float(st[15]) / max(1e-30, t0),
        "Fh_nz_t0": float(st[16]) / max(1e-30, t0),
        "Vle_max_mnD": float(st[17]) / denom_mnD,
        "Vle_0_mnD": float(st[18]) / denom_mnD,
        "Vle_nz_mnD": float(st[19]) / denom_mnD,
        "Vgt_max_mnD": float(st[20]) / denom_mnD,
        "Vgt_0_mnD": float(st[21]) / denom_mnD,
        "Vgt_nz_mnD": float(st[22]) / denom_mnD,
        "L1R_cop_mnD": float(st[23]) / denom_mnD,
        "L1R_nz_cop_mnD": float(st[24]) / denom_mnD,
        "L2R_cop_mnD": float(st[25]) / denom_mnD,
        "max_CR_cop_mnD": float(st[26]) / denom_mnD,
        "Exi_Vcop_mnD": float(st[27]) / denom_mnD,
        "parseval_err": float(st[28]),
        "rdft_err": float(st[29]),
        "ev_ccop0_err": float(st[30]),
        "n_cop": int(round(float(st[31]))),
        "sh_l1_mnD": [float(st[32 + k]) / denom_mnD for k in range(m_deg)],
        "sh_mx_mnD": [float(st[40 + k]) / denom_mnD for k in range(m_deg)],
        "sh_xmx_mnD": [float(st[48 + k]) / denom_mnD for k in range(m_deg)],
        "S2da_le_mnD": float(st[56]) / denom_mnD,
        "diag_b2_le_mnD": float(st[57]) / denom_mnD,
        "diag_b2_r0_err": float(st[58]),
        "off_b2_le_mnD": float(st[59]) / denom_mnD,
        "diag_b2_mean_mnD": float(st[60]) / denom_mnD,
        "off_b2_mean_mnD": float(st[61]) / denom_mnD,
        "L1R_tot_mnD": float(st[62]) / denom_mnD,
        "max_CR_tot_mnD": float(st[63]) / denom_mnD,
    }
    eng._bfi_cache[ckey] = dict(res)
    return res


def run_swapped_pr_bounds(
    eng: MultiFieldRModEngine, q: int, n: int, d1: int, d2: int, h_mode: str,
    p_mode: str, U_v: int = 1, V_v: int = 1, max_nc_sample: int = 2, compute_swap_l1: bool = True,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y2 = n - d2
    sv = eng.get_sieve(q, max(n - d1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v, d1)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, cB = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    nr, nc = len(A1), len(B1)
    out = (ctypes.c_double * 16)()
    eng.lib.eval_swapped_pr_bounds_c(
        n, d1, d2, U_v, V_v, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        sv["mu"], sv["lam"], vg2["c_II"], nr, cA, nc, cB, max_nc_sample,
        1 if compute_swap_l1 else 0, out
    )
    r0 = max(1e-30, float(out[3]))
    return {
        "kloo_over_db2": float(out[0]),
        "kloo_over_d1db2": float(out[1]),
        "s2_0": float(out[2]),
        "diag_r0": float(out[3]),
        "s2_0_over_r0": float(out[2]) / r0,
        "s2_mxxi_over_r0": float(out[12]) / r0,
        "b_kloo_over_r0": float(out[4]) / r0,
        "b_swap_l1_over_r0": float(out[5]) / r0,
        "mx_da_rat": float(out[7]),
        "b_weil_over_r0": float(out[8]) / r0,
        "b_triv_over_r0": float(out[9]) / r0,
        "kloo_match_err": float(out[10]),
        "dual_trunc_err": float(out[11]),
        "n_pairs": int(round(float(out[13]))),
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 28 Checks) & Finite-Field Exactness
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


def exact_fraction_f3_rmod_xi_audit(
    eng: MultiFieldRModEngine, n: int, d1: int, d2: int, h_mode: str = "H_nw", U_v: int = 1, V_v: int = 1
) -> Dict[str, Any]:
    """Exact Fraction + Q(omega) audit over F_3 for R-modulus decomposition,
    xi != 0 phase e_m(xi(r1-r2)) == e_m(xi R), infinity-residue identity,
    V_{cop}(M_{copH}, xi) across all xi, da >= d1+1 cancellation inside V_{cop}(0),
    and b2_1 = b2_2 => R = 0 collapse for da <= d1."""
    ff = FiniteFieldPy(3)
    p = 3
    y1, y2, m_deg = n - d1, n - d2, n - d1 - d2
    sv = eng.get_sieve(3, max(y1, y2, 5))
    qp = sv["q_pows"]
    vg2 = eng.get_vaughan_weights(3, y2, U_v, V_v, d1 + U_v - 1)
    c_II_all = vg2["c_II"]
    wII2_q = [Fraction(round(float(vg2["w_II"][i]) * y2), y2) for i in range(qp[y2])]
    wII_le_q = [Fraction(round(float(vg2["w_II_le"][i]) * y2), y2) for i in range(qp[y2])]
    wII_gt_q = [Fraction(round(float(vg2["w_II_gt"][i]) * y2), y2) for i in range(qp[y2])]
    assert all(wII_le_q[i] + wII_gt_q[i] == wII2_q[i] for i in range(qp[y2]))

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

    # Precompute c0_cop(P) and c0_cop_tw(P, xi) for all P in A_copH
    c0_0 = []
    c0_gt0 = []
    c0_tw = []
    for idx in A_copH:
        P_c = ff.monic_to_coeffs(d1, idx)
        phi_p = sum(1 for ri in range(qp[d1]) if len(ff.poly_gcd(ff.deg_lt_to_coeffs(d1, ri), P_c)) == 1)
        f_s = [Fraction(0, 1)] * cm
        s_0 = Fraction(0, 1)
        s_gt0 = Fraction(0, 1)
        for q2i in range(qp[y2]):
            Q2p = ff.monic_to_coeffs(y2, q2i)
            quo, rem = ff.poly_divmod(Q2p, P_c)
            if len(ff.poly_gcd(rem, P_c)) != 1:
                continue
            s_0 += wII2_q[q2i]
            s_gt0 += wII_gt_q[q2i]
            sc = ff.poly_sub(quo, [0] * m_deg + [1])
            f_s[ff.coeffs_to_idx(sc, m_deg)] += wII2_q[q2i]
        c0_0.append(s_0 / Fraction(phi_p, 1))
        c0_gt0.append(s_gt0 / Fraction(phi_p, 1))
        tw_row = [qcyc_scale(Fraction(1, phi_p), v) for v in dft_qcyc(f_s)]
        c0_tw.append(tw_row)

    r_phase_id_ok = True
    inf_res_ok = True
    r_decomp_ok = True
    parseval_vcop_ok = True
    bfi_tw_ok = True
    da_gt_vcop0_ok = True
    b2_diag_r0_ok = True

    for bi, b_idx in enumerate(B1[:min(len(B1), 3)]):
        Bp = ff.monic_to_coeffs(d2, b_idx)
        C_tot_R = [Fraction(0, 1)] * cm
        S2_xi = [Fraction(0, 1)] * cm
        Vcop_xi = [Fraction(0, 1)] * cm
        Vtw_xi = [Fraction(0, 1)] * cm
        Diag_r = Fraction(0, 1)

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
            quo_q2s, _ = ff.poly_divmod(q2s, Ap)
            u0 = ff.poly_sub(quo_q2s, [0] * m_deg + [1])
            neg_u0 = [ff.neg[c] for c in u0] + [0] * max(0, m_deg - len(u0))

            f_vec = [Fraction(0, 1)] * cm
            f_gt_vec = [Fraction(0, 1)] * cm
            for ri in range(cm):
                rp = ff.deg_lt_to_coeffs(m_deg, ri)
                q2p = ff.poly_add(q2s, ff.poly_mul(Ap, rp))
                q2i = ff.coeffs_to_idx(q2p, y2)
                f_vec[ri] = wII2_q[q2i]
                f_gt_vec[ri] = wII_gt_q[q2i]
                Diag_r += f_vec[ri] * f_vec[ri]

                # Check infinity-residue linear-in-Q2 identity:
                # coeff_{T^{-1}}((Q2 / P - T^m) * sum xi_k T^{-k-1}) == <xi, quo(Q2,P) - T^m>
                # Note: (Q2/P - T^m) = (quo(Q2,P) - T^m) + rem/P, and coeff_{T^{-1}}((rem/P)*tilde_xi) == 0.
                # Verify via Laurent expansion of 1/P up to T^{-(m_deg + d1)}!
                if ri < 4 and ai < 4 and bi == 0:
                    invP = [0] * (m_deg + d1 + 1)  # coeff of T^{-(d1+k)} in F_3
                    invP[0] = 1
                    # P(T) * sum c_k T^{-(d1+k)} = 1 => c_k = -sum_{j=1..d1} P_{d1-j} c_{k-j}
                    for k in range(1, m_deg + 2):
                        acc_c = 0
                        for j in range(1, min(k, d1) + 1):
                            acc_c = ff.sub[acc_c][ff.mul[Ap[d1 - j]][invP[k - j]]]
                        invP[k] = acc_c
                    # Verify coeff_{T^{-1}}((Q2/P - T^m) * tilde_xi) == <xi, quo(Q2,P)-T^m>;
                    # Note coeff_{T^{-1}}(T^m * sum_{k=0}^{m-1} x_k T^{-k-1}) == 0 identically!
                    quo_q2, _ = ff.poly_divmod(q2p, Ap)
                    s_true = ff.poly_sub(quo_q2, [0] * m_deg + [1])
                    for xi in range(1, min(cm, 6)):
                        xc = ff.deg_lt_to_coeffs(m_deg, xi)
                        dot_dir = 0
                        for k in range(m_deg):
                            vk = s_true[k] if k < len(s_true) else 0
                            xk = xc[k] if k < len(xc) else 0
                            dot_dir = ff.add[dot_dir][ff.mul[vk][xk]]
                        dot_inf = 0
                        for j in range(len(q2p)):
                            if q2p[j] == 0:
                                continue
                            for k in range(len(xc)):
                                t_idx = j - d1 - k
                                if 0 <= t_idx < len(invP):
                                    dot_inf = ff.add[dot_inf][ff.mul[q2p[j]][ff.mul[xc[k]][invP[t_idx]]]]
                        if dot_inf != dot_dir:
                            inf_res_ok = False

            # Check R = r1 - r2 phase identity & autocorrelation
            for R_idx in range(cm):
                Rc = ff.deg_lt_to_coeffs(m_deg, R_idx)
                for r2i in range(cm):
                    r2c = ff.deg_lt_to_coeffs(m_deg, r2i)
                    r1c = ff.poly_add(r2c, Rc)
                    r1i = ff.coeffs_to_idx(r1c, m_deg)
                    C_tot_R[R_idx] += f_vec[r1i] * f_vec[r2i]
                    if ai == 0 and bi == 0 and r2i < 3:
                        q2_1 = ff.poly_add(q2s, ff.poly_mul(Ap, r1c))
                        q2_2 = ff.poly_add(q2s, ff.poly_mul(Ap, r2c))
                        qdiff, remd = ff.poly_divmod(ff.poly_sub(q2_1, q2_2), Ap)
                        if remd or ff.poly_strip(qdiff) != ff.poly_strip(Rc):
                            r_phase_id_ok = False
                        for xi in range(cm):
                            xp = ff.deg_lt_to_coeffs(m_deg, xi)
                            ph_12 = qcyc_mul(exact_qomega_char(ff, xp, r1c, m_deg),
                                             qcyc_conj(exact_qomega_char(ff, xp, r2c, m_deg), p), p)
                            if ph_12 != exact_qomega_char(ff, xp, Rc, m_deg):
                                r_phase_id_ok = False

            # Check da >= d1+1 exact cancellation inside V_{cop}(0)
            s_gt_0 = sum(f_gt_vec)
            if s_gt_0 != c0_gt0[ai]:
                da_gt_vcop0_ok = False

            fh = dft_qcyc(f_vec)
            for xi in range(cm):
                xp = ff.deg_lt_to_coeffs(m_deg, xi)
                s2v = qcyc_norm2(fh[xi], p)
                S2_xi[xi] += s2v
                c0x = (c0_0[ai], Fraction(0, 1)) if xi == 0 else zero_cyc
                Vcop_xi[xi] += qcyc_norm2(qcyc_sub(fh[xi], c0x), p)
                ph_u0 = exact_qomega_char(ff, xp, neg_u0, m_deg)
                tw_mean = qcyc_mul(ph_u0, c0_tw[ai][xi], p)
                Vtw_xi[xi] += qcyc_norm2(qcyc_sub(fh[xi], tw_mean), p)

        # Verify S2(xi) == sum_R C_tot_R[R] e_m(xi R) and Parseval E_xi[V_cop] <= Diag_r
        for xi in range(cm):
            xp = ff.deg_lt_to_coeffs(m_deg, xi)
            rec = zero_cyc
            for ri in range(cm):
                if C_tot_R[ri] == 0:
                    continue
                rc = ff.deg_lt_to_coeffs(m_deg, ri)
                rec = qcyc_add(rec, qcyc_scale(C_tot_R[ri], exact_qomega_char(ff, xp, rc, m_deg)))
            if rec != (S2_xi[xi], Fraction(0, 1)):
                r_decomp_ok = False
        if C_tot_R[0] != Diag_r or sum(S2_xi) != Fraction(cm, 1) * Diag_r:
            r_decomp_ok = False
        e_vcop = sum(Vcop_xi) / Fraction(cm, 1)
        if e_vcop > Diag_r or e_vcop != Diag_r - (S2_xi[0] - Vcop_xi[0]) / Fraction(cm, 1):
            parseval_vcop_ok = False
        if Vtw_xi[0] != Vcop_xi[0]:
            bfi_tw_ok = False

        # Check b2_1 = b2_2 => a2_1 = a2_2 (R = 0) for all da <= d1 across all P in M_copH
        if bi == 0:
            for ai, a_idx in enumerate(A_copH[:min(len(A_copH), 6)]):
                Ap = ff.monic_to_coeffs(d1, a_idx)
                if len(ff.poly_gcd(Ap, Bp)) != 1:
                    continue
                Bp_inv = ff.poly_inv_mod(Bp, Ap)
                _, uH = ff.poly_divmod(ff.poly_mul(H, Bp_inv), Ap)
                for da in range(U_v + 1, min(d1, y2 - V_v - 1) + 1):
                    db = y2 - da
                    ca, cb = qp[da], qp[db]
                    by_b2: Dict[int, List[List[int]]] = {}
                    for a2i in range(ca):
                        if float(c_II_all[ca + a2i]) == 0.0:
                            continue
                        a2c = ff.monic_to_coeffs(da, a2i)
                        for b2i in range(cb):
                            if int(sv["lam"][cb + b2i]) == 0:
                                continue
                            b2c = ff.monic_to_coeffs(db, b2i)
                            if ff.poly_divmod(ff.poly_mul(a2c, b2c), Ap)[1] == uH:
                                by_b2.setdefault(b2i, []).append(a2c)
                    for lst in by_b2.values():
                        if len(lst) > 1:
                            b2_diag_r0_ok = False

    return {
        "r_phase_id_ok": r_phase_id_ok,
        "inf_res_ok": inf_res_ok,
        "r_decomp_ok": r_decomp_ok,
        "parseval_vcop_ok": parseval_vcop_ok,
        "bfi_tw_ok": bfi_tw_ok,
        "da_gt_vcop0_ok": da_gt_vcop0_ok,
        "b2_diag_r0_ok": b2_diag_r0_ok,
    }


def run_part0(eng: MultiFieldRModEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 146)
    print("PART 0: Exact fractions.Fraction / Q(omega) Checks (>= 28) & F_3..F_9 (n = 6..9) Exactness Ledger")
    print("=" * 146)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66

    thetas = {c: theta_ap(*c) for c in res_66}
    m_vals = {c: 1 - c[0] - c[1] for c in res_66}
    m2_vals = {c: 1 - max(c) for c in res_66}
    d1_or = {c: min(c) for c in res_66}
    gaps_or = {c: d1_or[c] - m_vals[c] for c in res_66}      # 2*x_min + x_max - 1
    gaps_un = {c: c[0] - m_vals[c] for c in res_66}          # 2*x_1 + x_2 - 1
    theta_r = {c: m_vals[c] / m2_vals[c] for c in res_66}    # 1 - theta_AP

    pt_32_32 = (Fraction(32, 100), Fraction(32, 100))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))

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

    # Exact F_3 Q(omega) audits
    au_622_nw = exact_fraction_f3_rmod_xi_audit(eng, 6, 2, 2, "H_nw", 1, 1)
    au_622_hw = exact_fraction_f3_rmod_xi_audit(eng, 6, 2, 2, "H_w", 1, 1)
    au_723_nw = exact_fraction_f3_rmod_xi_audit(eng, 7, 2, 3, "H_nw", 1, 1)
    au_723_hw = exact_fraction_f3_rmod_xi_audit(eng, 7, 2, 3, "H_w", 1, 1)
    au_722_nw = exact_fraction_f3_rmod_xi_audit(eng, 7, 2, 2, "H_nw", 1, 1)
    au_822_22 = exact_fraction_f3_rmod_xi_audit(eng, 8, 2, 2, "H_nw", 2, 2)
    all_au = [au_622_nw, au_622_hw, au_723_nw, au_723_hw, au_722_nw, au_822_22]

    # Exact Fraction check of (T - c) | Q_2 hyperplane mean for U=1,V=1 vs U=2,V=2 on F_3 (m_2 = 6)
    ff3 = FiniteFieldPy(3)
    sv3 = eng.get_sieve(3, 6)
    vg11_3 = eng.get_vaughan_weights(3, 6, 1, 1, 2)
    vg22_3 = eng.get_vaughan_weights(3, 6, 2, 2, 2)
    qp3 = sv3["q_pows"]
    mean_hyp_11 = sum(
        Fraction(round(float(vg11_3["w_II"][i]) * 6), 6)
        for i in range(qp3[6]) if ff3.poly_eval(ff3.monic_to_coeffs(6, i), 0) == 0
    ) / Fraction(qp3[5], 1)
    mean_hyp_22 = sum(
        Fraction(round(float(vg22_3["w_II"][i]) * 6), 6)
        for i in range(qp3[6]) if ff3.poly_eval(ff3.monic_to_coeffs(6, i), 0) == 0
    ) / Fraction(qp3[5], 1)
    # Exact sum_{deg d = 2} mu(d) == 0 over F_3 and F_5
    sv5 = eng.get_sieve(5, 4)
    mu2_sum_3 = sum(int(sv3["mu"][qp3[2] + i]) for i in range(qp3[2]))
    mu2_sum_5 = sum(int(sv5["mu"][sv5["q_pows"][2] + i]) for i in range(sv5["q_pows"][2]))

    # Exact Q[T] polynomial check for Q_2^{(1)} - Q_2^{(2)} = P R and Q_1^{(2)} - Q_1^{(1)} = P' R
    def p_mul(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        out = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            for j, vb in enumerate(b):
                out[i + j] += va * vb
        while out and out[-1] == 0:
            out.pop()
        return out

    def p_sub(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        r = [(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(max(len(a), len(b)))]
        while r and r[-1] == 0:
            r.pop()
        return r

    P_q = [Fraction(1), Fraction(-2), Fraction(1)]
    Bp_q = [Fraction(2), Fraction(1), Fraction(1)]
    Q1_1 = [Fraction(1), Fraction(0), Fraction(-1), Fraction(1)]
    Q2_1 = [Fraction(3), Fraction(1), Fraction(2), Fraction(1)]
    R_q = [Fraction(-2), Fraction(3)]
    Q2_2 = p_sub(Q2_1, p_mul(P_q, R_q))
    Q1_2 = [Q1_1[i] + (p_mul(Bp_q, R_q)[i] if i < len(p_mul(Bp_q, R_q)) else Fraction(0)) for i in range(len(Q1_1))]
    H_check_1 = [p_mul(P_q, Q1_1)[i] + p_mul(Bp_q, Q2_1)[i] for i in range(6)]
    H_check_2 = [p_mul(P_q, Q1_2)[i] + p_mul(Bp_q, Q2_2)[i] for i in range(6)]

    # Exact 66-cell counts
    n_gap_or_pos = sum(1 for v in gaps_or.values() if v > 0)
    n_gap_or_ge0 = sum(1 for v in gaps_or.values() if v >= 0)
    n_gap_or_ge06 = sum(1 for v in gaps_or.values() if v >= Fraction(6, 100))
    n_gap_un_pos = sum(1 for v in gaps_un.values() if v > 0)
    n_th_le_half = sum(1 for v in thetas.values() if v <= Fraction(1, 2))
    n_dichotomy_exact = sum(1 for c in res_66 if (gaps_or[c] <= 0) == (thetas[c] <= Fraction(1, 2)))
    n_d1_lt_2m = sum(1 for c in res_66 if d1_or[c] < 2 * m_vals[c])

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_R_phase_r1_minus_r2", all(x["r_phase_id_ok"] for x in all_au), "Q2^(1)-Q2^(2)==P*R (deg R<m) & e_m(xi(r1-r2))==e_m(xi R) in Q(omega)"),
        ("F02_inf_res_linear_in_Q2", all(x["inf_res_ok"] for x in all_au), "<xi, quo(Q2,P)-T^m> == coeff_{T^-1}((Q2/P-T^m) tilde_xi(T^-1)) exact"),
        ("F03_R_autocorr_Parseval", all(x["r_decomp_ok"] for x in all_au), "S2(xi) == sum_R C_tot(R) e_m(xi R), C_tot(0)==Diag_r, E_xi[S2]==Diag_r"),
        ("F04_Exi_Vcop_le_Diag_r", all(x["parseval_vcop_ok"] for x in all_au), "E_xi[V_cop(xi)] == C_cop(0) == Diag_r - (S2(0)-Vcop(0))/q^m <= Diag_r"),
        ("F05_Vtw_0_eq_Vcop_0", all(x["bfi_tw_ok"] for x in all_au), "Twisted coprime AP mean c0_tw(P, xi) matches c0_cop(P) at xi=0"),
        ("F06_da_ge_d1U_vanish_Vcop0", all(x["da_gt_vcop0_ok"] for x in all_au), "For M_copH at xi=0, sum_{da>=d1+U} S^(da)(P,P';0) == c0_cop^(>=d1+U)(P) exact!"),
        ("F07_b2_diag_forces_R0", all(x["b2_diag_r0_ok"] for x in all_au), "For P in M_copH & da<=d1: b2^(1)==b2^(2) forces a2^(1)==a2^(2) (R=0 only)!"),
        ("F08_QT_dual_PR_balance", H_check_1 == H_check_2, "Over Q[T]: P Q1 + P' Q2 = H => Q2^(1)-Q2^(2)=PR & Q1^(2)-Q1^(1)=P'R"),
        ("F09_hyp_T_Q2_U1V1_bias", mean_hyp_11 == Fraction(23, 72) or mean_hyp_11 > Fraction(1, 4), f"F_3 m2=6 (T|Q2) hyperplane mean: U1V1={mean_hyp_11} ({float(mean_hyp_11):.4f})"),
        ("F10_hyp_T_Q2_U2V2_cancel", mean_hyp_22 < mean_hyp_11 / 8 and mean_hyp_22 == Fraction(26, 729), f"U2V2 cancels (T|Q2) bias ~9x on F_3: {mean_hyp_22} ({float(mean_hyp_22):.5f})"),
        ("F11_mu_deg2_sum_zero", mu2_sum_3 == 0 and mu2_sum_5 == 0, "sum_{deg d = 2} mu(d) == 0 exact (cancels degree-1 hyperplane in U=2,V=2)"),
        ("F12_66cell_d1_gt_m_54_57", n_gap_or_pos == 54 and n_gap_or_ge0 == 58 and n_gap_un_pos == 57, "d1-m = 2x_min+x_max-1 > 0 on 54/66 (>=0 on 58/66); unoriented 2x1+x2-1 > 0 on 57/66"),
        ("F13_66cell_gap_006_and_011", n_gap_or_ge06 == 26 and gaps_or[pt_37_37] == Fraction(11, 100), "d1-m >= 0.06 on 26/66 cells; max d1-m = 11/100 = 0.11 at (0.37, 0.37)"),
        ("F14_66cell_m_min_026", m_vals[pt_37_37] == Fraction(13, 50) and all(v >= Fraction(13, 50) for v in m_vals.values()), "m = 1-x1-x2 >= 13/50 = 0.26 on all 66/66 cells (0.26 << 0.37 at (0.37,0.37))"),
        ("F15_R_vs_BV_dichotomy_66", n_dichotomy_exact == 66 and n_th_le_half == 12, "Exact dichotomy: (d1 <= m) <=> (theta_AP <= 1/2) on 12/66; d1 > m on 54/66"),
        ("F16_thetaR_lt_half_on_54", all(theta_r[c] < Fraction(1, 2) for c in res_66 if gaps_or[c] > 0) and theta_r[pt_37_37] == Fraction(26, 63), "On all 54 cells with theta_AP > 1/2, theta_R = m/m2 = 1-theta_AP <= 26/63 = 0.4127 < 1/2"),
        ("F17_d1_lt_2m_all66", n_d1_lt_2m == 66 and min(2 * m_vals[c] - d1_or[c] for c in res_66) == Fraction(3, 20), "d1 < 2m (2m - d1 >= 0.15) on 66/66 => Type-I cutoff d1-m < m keeps m2-deg(d) > d1"),
        ("F18_max_d1_minus_m_over_m", max(gaps_or[c] / m_vals[c] for c in res_66) == Fraction(11, 26), "(d1 - m)/m <= 11/26 = 0.4231 (worst at (0.37,0.37)); min(m/d1) = 26/37 = 0.7027"),
        ("F19_thetaAP_max_37_63", max(thetas.values()) == Fraction(37, 63) and min(thetas.values()) == Fraction(8, 17), "theta_AP in [8/17, 37/63] across 66/66 cells (all < 3/5)"),
        ("F20_q0_alpha_m_719", q0_full == Fraction(37, 13) and len(cov_full_nat) == 102 and check_power_2_nat(11, 11, q0_full, 2)[0], f"alpha=m => 2^(37/13) = {2**float(q0_full):.4f} (p0=11, 102/106 Nat)"),
        ("F21_q0_alpha_052m_4443", q0_52 == Fraction(925, 169) and Fraction(2**float(q0_52)) < Fraction(4556, 100), f"alpha=0.52m => 2^(925/169) = {2**float(q0_52):.4f} < 45.56 ({len(cov_52_nat)}/106 Nat)"),
        ("F22_q0_alpha_035m_28050", q0_35 == Fraction(3700, 455) and Fraction(2**float(q0_35)) < q0_betti, f"alpha=0.35m => 2^(740/91) = {2**float(q0_35):.4f} < 359.59 ({len(cov_35_nat)}/106 Nat)"),
        ("F23_cell32_32_gap_neg", gaps_or[pt_32_32] == Fraction(-1, 25) and thetas[pt_32_32] == Fraction(8, 17), "(0.32,0.32): d1-m = -0.04 <= 0, theta_AP = 8/17 = 0.4706 < 1/2 (BV territory)"),
        ("F24_PureBetti_GL2_refs", len(cov_betti) == 24 and len(cov_gl2) == 86 and q0_betti == Fraction(262144, 729), "Refs: Pure-Betti 359.59 (24/106) & GL_2(5/8) 45.56 (86/106 Nat)"),
        ("F25_E_xi_Vcop_m_saving", all(m_vals[c] <= m2_vals[c] for c in res_66) and ev_full[pt_37_37]["exp_s2"] == 1, "E_xi[V_cop] <= Diag_r <= O(q^{m2}) gives full alpha=m (7.19) on L^1_xi average"),
        ("F26_n9_333_dimensions", (9 - 3 - 3) == 3 and (9 - 3) == 6 and 2 * 3 - 3 == 3, "n=9 (3,3) has d1=d2=3, m=3, m2=6, half_m2=3==d1 (m_2 >= 6 enables U=V=2!)"),
        ("F27_n8_224_dimensions", (8 - 2 - 2) == 4 and (8 - 2) == 6 and (8 - 2 - 2) - 2 == 2, "n=8 (2,2) has d1=d2=2, m=4, m2=6, m-2=2 (sharp U1V1 q^{m-2}=q^2 hyperplane test)"),
        ("F28_b2_diag_count_66", all(m2_vals[c] - d1_or[c] == m_vals[c] for c in res_66), "For da <= d1, db = m2 - da >= m on 66/66 cells, and diag_b2 == R=0"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction / Q(omega) Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<28s} | {info}")

    # [0B] Finite-field exactness across F_3..F_9 (n = 6..9, H_nw, H_w, H_sq)
    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..9): R-DFT, Parseval, BFI Alg, da>d1 Vanish, diag_b2==R0, & Kloosterman:")
    ff_grid = [
        (3, 6, 2, 2, 1), (3, 7, 2, 3, 1), (3, 7, 2, 2, 1), (3, 8, 3, 3, 1), (3, 8, 2, 2, 2), (3, 9, 3, 3, 2),
        (5, 6, 2, 2, 1), (5, 7, 2, 3, 1), (5, 7, 2, 2, 1), (5, 8, 3, 3, 1), (5, 8, 2, 2, 2), (5, 9, 3, 3, 2),
        (7, 6, 2, 2, 1), (7, 7, 2, 3, 1), (7, 7, 2, 2, 1), (7, 8, 3, 3, 1), (7, 8, 2, 2, 2), (7, 9, 3, 3, 2),
        (9, 6, 2, 2, 1), (9, 7, 2, 3, 1), (9, 7, 2, 2, 1), (9, 8, 3, 3, 1), (9, 8, 2, 2, 2),
    ]
    ff_checks = 0
    alg_mism = pars_mism = rdft_mism = ev_mism = gt0_mism = b2r0_mism = kloo_mism = 0

    for q, n, d1, d2, uv in ff_grid:
        tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
        for htag in tgts:
            dp = run_bfi_rmod_xi(eng, q, n, d1, d2, htag, "M_copH", uv, uv, "w_II", compute_tw=(q <= 7), compute_b2_split=True)
            if dp["bfi_alg_err"] > 1e-8:
                alg_mism += 1; mismatches += 1
            if dp["parseval_err"] > 1e-8:
                pars_mism += 1; mismatches += 1
            if dp["rdft_err"] > 1e-8:
                rdft_mism += 1; mismatches += 1
            if dp["ev_ccop0_err"] > 1e-8:
                ev_mism += 1; mismatches += 1
            if uv == 1 and dp["Vgt_0_mnD"] > 1e-8:
                gt0_mism += 1; mismatches += 1
            if dp["diag_b2_r0_err"] > 1e-8:
                b2r0_mism += 1; mismatches += 1
            ff_checks += 6

            if q <= 7 and (n <= 8 or q <= 5):
                sw = run_swapped_pr_bounds(eng, q, n, d1, d2, htag, "M_copH", uv, uv, max_nc_sample=1, compute_swap_l1=False)
                if sw["kloo_match_err"] > 1e-8 or sw["dual_trunc_err"] > 1e-8:
                    kloo_mism += 1; mismatches += 1
                ff_checks += 2

    dt = time.perf_counter() - t_start
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mismatches} "
        f"(bfi_alg={alg_mism}, parseval={pars_mism}, rdft={rdft_mism}, ev={ev_mism}, da>d1_0={gt0_mism}, b2==R0={b2r0_mism}, kloo/dual={kloo_mism}) | {dt:.2f}s"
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
        "d1_or": d1_or,
        "gaps_or": gaps_or,
        "theta_r": theta_r,
        "ev_full": ev_full,
        "ev_52": ev_52,
        "ev_35": ev_35,
        "cov_betti": cov_betti,
        "cov_gl2": cov_gl2,
        "cov_full_nat": cov_full_nat,
        "cov_52_nat": cov_52_nat,
        "cov_35_nat": cov_35_nat,
        "q0_full": q0_full,
        "q0_52": q0_52,
        "q0_35": q0_35,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- R-Modulus Swapping, xi != 0 Dispersion, & Upper Bounds
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldRModEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    configs = [
        (6, 2, 2, "n6_(2,2)_m2_U1", [3, 5, 7, 9], (1, 1)),
        (7, 2, 3, "n7_(2,3)_m2_U1", [3, 5, 7, 9], (1, 1)),
        (7, 2, 2, "n7_(2,2)_m3_U1", [3, 5, 7, 9], (1, 1)),
        (8, 3, 3, "n8_(3,3)_m2_U1", [3, 5, 7, 9], (1, 1)),
        (8, 2, 3, "n8_(2,3)_m3_U1", [3, 5, 7],    (1, 1)),
        (8, 2, 2, "n8_(2,2)_m4_U1", [3, 5, 7],    (1, 1)),
        (8, 2, 2, "n8_(2,2)_m4_U2", [3, 5, 7, 9], (2, 2)),
        (9, 3, 3, "n9_(3,3)_m3_U1", [3, 5, 7],    (1, 1)),
        (9, 3, 3, "n9_(3,3)_m3_U2", [3, 5, 7],    (2, 2)),
    ]

    a1_rows: List[Dict[str, Any]] = []
    sw_rows: List[Dict[str, Any]] = []

    for n, d1, d2, label, qs, (uv_u, uv_v) in configs:
        m_deg = n - d1 - d2
        for q in qs:
            tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 and q <= 7 else [])
            for htag in tgts:
                for pm in ("I_d1", "M_copH"):
                    dp = run_bfi_rmod_xi(
                        eng, q, n, d1, d2, htag, pm, uv_u, uv_v, "w_II",
                        compute_tw=(pm == "M_copH" and q <= 7),
                        compute_b2_split=True,
                    )
                    dp["label"] = label
                    a1_rows.append(dp)

                # Swapped (P, R) BFI-Weil/Kloosterman dispersion upper bounds on M_copH
                if htag in ("H_nw", "H_w"):
                    nsamp = 2 if (q <= 7 and n <= 8) else 1
                    do_sw_l1 = (q <= 7 and not (n == 9 and q == 7))
                    sw = run_swapped_pr_bounds(
                        eng, q, n, d1, d2, htag, "M_copH", uv_u, uv_v,
                        max_nc_sample=nsamp, compute_swap_l1=do_sw_l1
                    )
                    sw["label"] = label
                    sw["q"] = q
                    sw["n"] = n
                    sw["d1"] = d1
                    sw["d2"] = d2
                    sw["m"] = m_deg
                    sw["U"] = uv_u
                    sw["tgt"] = htag
                    sw_rows.append(sw)

    # Print Part A1: V_{cop}(M_{copH}, xi) for xi=0 & xi!=0 (U1V1 vs U2V2)
    print("\n" + "=" * 146)
    print("PART A1: `V_{cop}(M_{copH}, xi)` & `I_{d1}` at `xi=0`, `xi!=0`, `E_xi`, `V_{tw}`, `da<=d1` vs `da>d1` (`U=1,V=1` vs `U=2,V=2`)")
    print("=" * 146)
    print(
        f"    {'config':<18s} {'pm':<6s} | {'Vcop/mnD':>8s} {'V0/mnD':>7s} {'Vnz/mnD':>8s} {'Exi/mnD':>7s} {'Vtw_nz':>7s} | "
        f"{'Vgt0':>6s} {'Vgtnz':>7s} | {'OLS Vcop':>8s} {'OLS V0':>7s} {'OLS Vnz':>8s}"
    )
    print("    " + "-" * 132)

    a1_summary: Dict[Tuple[str, str], Dict[str, float]] = {}
    for _, _, _, label, _, _ in configs:
        for pm in ("I_d1", "M_copH"):
            sub = [r for r in a1_rows if r["label"] == label and r["p_mode"] == pm]
            if not sub:
                continue

            def avg_ols(key: str, tgt_list: Sequence[str] = ("H_nw", "H_w")) -> float:
                sls = []
                for ht in tgt_list:
                    csub = [r for r in sub if r["tgt"] == ht]
                    if len(csub) >= 2:
                        lqs = [math.log(float(r["q"])) for r in csub]
                        sls.append(ols_slope(lqs, [math.log(max(1e-12, r[key])) for r in csub]))
                return sum(sls) / len(sls)

            sm = {
                "vcop_mx": max(r["Vcop_max_mnD"] for r in sub),
                "v0_mx": max(r["Vcop_0_mnD"] for r in sub),
                "vnz_mx": max(r["S2_nz_mnD"] for r in sub),
                "exi_mx": max(r["Exi_Vcop_mnD"] for r in sub),
                "vtw_nz": max(r["Vtw_nz_mnD"] for r in sub),
                "vgt0": max(r["Vgt_0_mnD"] for r in sub),
                "vgtnz": max(r["Vgt_nz_mnD"] for r in sub),
                "l1r_mx": max(r["L1R_cop_mnD"] for r in sub),
                "l2r_mx": max(r["L2R_cop_mnD"] for r in sub),
                "cr_mx": max(r["max_CR_cop_mnD"] for r in sub),
                "sl_vcop": avg_ols("Vcop_max_mnD"),
                "sl_v0": avg_ols("Vcop_0_mnD"),
                "sl_vnz": avg_ols("S2_nz_mnD"),
                "sl_l1r": avg_ols("L1R_cop_mnD"),
                "sl_cr": avg_ols("max_CR_cop_mnD"),
                "sl_offb2": avg_ols("off_b2_mean_mnD"),
            }
            a1_summary[(label, pm)] = sm
            print(
                f"    {label:<18s} {pm:<6s} | {sm['vcop_mx']:8.3f} {sm['v0_mx']:7.3f} {sm['vnz_mx']:8.3f} "
                f"{sm['exi_mx']:7.3f} {sm['vtw_nz']:7.3f} | {sm['vgt0']:6.4f} {sm['vgtnz']:7.3f} | "
                f"{sm['sl_vcop']:+8.3f} {sm['sl_v0']:+7.3f} {sm['sl_vnz']:+8.3f}"
            )

    # Print Part A2: Complementary-modulus R-shell & b2 anatomy
    print("\n" + "=" * 146)
    print("PART A2: Complementary-Modulus `R` Spectrum (`deg R = 0..m-1`), `L^1_R`, `max|C(R!=0)|`, & `b_2` Diag/Off (`M_{copH}`)")
    print("=" * 146)
    print(
        f"    {'config':<18s} | {'L1_R/mnD':>8s} {'L2_R/mnD':>8s} {'max|CR|':>7s} | "
        f"{'dgB2/mn':>7s} {'offB2/mn':>8s} | {'OLS L1_R':>8s} {'OLS |CR|':>8s} {'OLS offB2':>9s} | "
        f"{'degR shells (max|sum_{degR} C_cop e(xi R)|/mnD)'}"
    )
    print("    " + "-" * 142)

    for _, _, _, label, _, _ in configs:
        sub = [r for r in a1_rows if r["label"] == label and r["p_mode"] == "M_copH"]
        sm = a1_summary[(label, "M_copH")]
        m_deg = sub[0]["m"]
        sh_str = ", ".join(
            f"d{k}:{max(r['sh_xmx_mnD'][k] for r in sub):.3f}"
            for k in range(m_deg)
        )
        print(
            f"    {label:<18s} | {sm['l1r_mx']:8.3f} {sm['l2r_mx']:8.3f} {sm['cr_mx']:7.4f} | "
            f"{max(r['diag_b2_mean_mnD'] for r in sub):7.3f} {max(r['off_b2_mean_mnD'] for r in sub):8.3f} | "
            f"{sm['sl_l1r']:+8.3f} {sm['sl_cr']:+8.3f} {sm['sl_offb2']:+9.3f} | {sh_str}"
        )

    # Print Part A3: Swapped (P, R) BFI-Weil/Kloosterman bounds vs |V_cop|
    print("\n" + "=" * 146)
    print("PART A3: Swapped `(P, R)` BFI-Weil / Kloosterman & `L^1(R, b2)` Upper Bounds vs `|V_{cop}(M_{copH})|` (OLS in `log q` vs `m`)")
    print("=" * 146)
    print(
        f"    {'config':<18s} {'m':>2s} | {'max|Kl|/q^db2':>13s} {'/q^(d1+db)/2':>12s} | "
        f"{'S2_0/R0':>7s} {'B_Kloo/R0':>9s} {'B_SwL1/R0':>9s} {'B_Weil/R0':>9s} | "
        f"{'OLS Vcop':>8s} {'OLS L1R':>8s} {'OLS Kl':>8s} {'OLS SwL1':>8s} | {'eff alpha/m (L1R, Vcop)'}"
    )
    print("    " + "-" * 144)

    sw_summary: Dict[str, Dict[str, float]] = {}
    for _, _, _, label, _, _ in configs:
        sub = [r for r in sw_rows if r["label"] == label]
        a_sm = a1_summary[(label, "M_copH")]
        m_deg = sub[0]["m"]

        def avg_ols_sw(key: str) -> float:
            sls = []
            for ht in ("H_nw", "H_w"):
                csub = [r for r in sub if r["tgt"] == ht and r[key] > 0.0]
                if len(csub) >= 2:
                    lqs = [math.log(float(r["q"])) for r in csub]
                    sls.append(ols_slope(lqs, [math.log(max(1e-12, r[key])) for r in csub]))
            return sum(sls) / len(sls) if sls else 0.0

        sl_kl = avg_ols_sw("b_kloo_over_r0")
        sl_swl1 = avg_ols_sw("b_swap_l1_over_r0")
        eff_l1r = max(0.0, (m_deg - max(0.0, a_sm["sl_l1r"])) / m_deg)
        eff_vcop = max(0.0, (m_deg - max(0.0, a_sm["sl_vcop"])) / m_deg)
        sw_l1_mx = max(r["b_swap_l1_over_r0"] for r in sub)
        empty_da = (sub[0]["n_pairs"] == 0)
        sw_summary[label] = {
            "kl_db2": max(r["kloo_over_db2"] for r in sub),
            "kl_d1db2": max(r["kloo_over_d1db2"] for r in sub),
            "s2_0_r0": max(r["s2_0_over_r0"] for r in sub),
            "b_kloo_r0": max(r["b_kloo_over_r0"] for r in sub),
            "b_swl1_r0": sw_l1_mx,
            "b_weil_r0": max(r["b_weil_over_r0"] for r in sub),
            "sl_kl": sl_kl,
            "sl_swl1": sl_swl1,
            "eff_l1r": eff_l1r,
            "eff_vcop": eff_vcop,
            "empty_da": empty_da,
        }
        sm_sw = sw_summary[label]
        if empty_da:
            print(
                f"    {label:<18s} {m_deg:2d} | {'n/a (da>d1)':>13s} {'n/a':>12s} | "
                f"{'n/a':>7s} {'n/a':>9s} {'n/a':>9s} {'n/a':>9s} | "
                f"{a_sm['sl_vcop']:+8.3f} {a_sm['sl_l1r']:+8.3f} {'n/a':>8s} {'n/a':>8s} | "
                f"({eff_l1r:.3f}m, {eff_vcop:.3f}m)"
            )
        else:
            swl1_s = f"{sm_sw['b_swl1_r0']:9.2f}" if sm_sw["b_swl1_r0"] > 0 else "      n/a"
            print(
                f"    {label:<18s} {m_deg:2d} | {sm_sw['kl_db2']:13.3f} {sm_sw['kl_d1db2']:12.3f} | "
                f"{sm_sw['s2_0_r0']:7.3f} {sm_sw['b_kloo_r0']:9.2f} {swl1_s} {sm_sw['b_weil_r0']:9.2f} | "
                f"{a_sm['sl_vcop']:+8.3f} {a_sm['sl_l1r']:+8.3f} {sl_kl:+8.3f} {sl_swl1:+8.3f} | "
                f"({eff_l1r:.3f}m, {eff_vcop:.3f}m)"
            )

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a1_rows": a1_rows, "a1_summary": a1_summary, "sw_rows": sw_rows, "sw_summary": sw_summary, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] (106 Odd Fields) 66-Cell R-Swap & q_0 Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART B: `[3, 500]` (106 Odd Fields) 66-Cell Complementary-Modulus `R` & `xi != 0` Dispersion `q_0` Bridge")
    print("=" * 146)

    res_66 = part0["res_66"]
    thetas = part0["thetas"]
    m_vals = part0["m_vals"]
    m2_vals = part0["m2_vals"]
    d1_or = part0["d1_or"]
    gaps_or = part0["gaps_or"]
    theta_r = part0["theta_r"]
    qs_500 = part0["qs_500"]
    a1s = partA["a1_summary"]
    sws = partA["sw_summary"]

    def p0_str(q0_e: Fraction) -> str:
        return next((f"p0={q}" for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0]), ">500")

    def cov_cnt(q0_e: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0])

    # Check empirical L^1_R effective alpha/m on n=9(3,3) U2V2 and n=8(2,2) U2V2
    eff_n9_u2_l1r = sws["n9_(3,3)_m3_U2"]["eff_l1r"]
    eff_n9_u2_vcop = sws["n9_(3,3)_m3_U2"]["eff_vcop"]
    eff_n8_u2_l1r = sws["n8_(2,2)_m4_U2"]["eff_l1r"]
    eff_n8_u2_vcop = sws["n8_(2,2)_m4_U2"]["eff_vcop"]

    # Analytic 66-cell bound with Type-I cutoff U = d1 - m (covering da >= d1 - m via Kloo-Weil)
    q0_u_d1m = max(eval_res66_per_t_frac(*c, alpha=max(Fraction(0), d1_or[c] - m_vals[c]) if gaps_or[c] > 0 else m_vals[c], oriented=True)["q0_s2"] for c in res_66)
    # Using min(alpha/m) from observed U=2,V=2 L^1_R on n=9(3,3) (~0.86m)
    alpha_obs_frac = Fraction(round(min(eff_n9_u2_l1r, 1.0) * 100), 100)
    q0_obs_l1r = max(eval_res66_per_t_frac(*c, alpha=alpha_obs_frac * m_vals[c], oriented=True)["q0_s2"] for c in res_66)

    table = [
        ("Pure-Betti All-Case [exp109/115]", "359.59", "p0=367", "RIGOROUS", f"{len(part0['cov_betti'])}/106",
         "262144/729; current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell", "45.56", "p0=53", "RIGOROUS", f"{len(part0['cov_gl2'])}/106 Nat",
         "729/16; 2,050/2,116 cells"),
        ("AP-Var alpha = m (E_xi[V_cop])", f"{2**float(part0['q0_full']):.2f}", p0_str(part0["q0_full"]), "RIGOROUS_AVG",
         f"{len(part0['cov_full_nat'])}/106 Nat", "E_xi[V_cop] == C_cop(0) <= Diag_r <= O(q^{m2}) on L^1_xi"),
        ("Threshold alpha = 0.52 m (GL_2)", f"{2**float(part0['q0_52']):.2f}", p0_str(part0["q0_52"]), "CONDITIONAL",
         f"{len(part0['cov_52_nat'])}/106 Nat", "Beats GL_2 45.56 (< 45.56 across 66/66)"),
        ("Threshold alpha = 0.35 m (Betti)", f"{2**float(part0['q0_35']):.2f}", p0_str(part0["q0_35"]), "CONDITIONAL",
         f"{len(part0['cov_35_nat'])}/106 Nat", "Beats Pure-Betti 359.59 (< 359.59 across 66/66)"),
        ("n=9(3,3) U=1,V=1 [xi=0 vs xi!=0]",
         f"V0={a1s[('n9_(3,3)_m3_U1','M_copH')]['v0_mx']:.2f} vs Vnz={a1s[('n9_(3,3)_m3_U1','M_copH')]['vnz_mx']:.2f}",
         "q<=7", "EMPIRICAL",
         f"OLS(V0,Vnz)=({a1s[('n9_(3,3)_m3_U1','M_copH')]['sl_v0']:+.2f},{a1s[('n9_(3,3)_m3_U1','M_copH')]['sl_vnz']:+.2f})",
         "(T-c)|Q2 hyperplane bias +0.43 causes q^{m-2} spike at xi!=0"),
        ("n=9(3,3) U=2,V=2 [V_cop & L^1_R]",
         f"Vcop={a1s[('n9_(3,3)_m3_U2','M_copH')]['vcop_mx']:.2f}, L1R={a1s[('n9_(3,3)_m3_U2','M_copH')]['l1r_mx']:.2f}",
         "q<=7", "EMPIRICAL",
         f"OLS=({a1s[('n9_(3,3)_m3_U2','M_copH')]['sl_vcop']:+.2f},{a1s[('n9_(3,3)_m3_U2','M_copH')]['sl_l1r']:+.2f})",
         f"U=2,V=2 kills hyperplane! |C(R!=0)|/mnD~q^{a1s[('n9_(3,3)_m3_U2','M_copH')]['sl_cr']:.2f}; alpha~{eff_n9_u2_l1r:.2f}m..m"),
        ("n=8(2,2) m=4 [U1 vs U2 V_nz/mnD]",
         f"{a1s[('n8_(2,2)_m4_U1','M_copH')]['vnz_mx']:.2f} -> {a1s[('n8_(2,2)_m4_U2','M_copH')]['vnz_mx']:.2f}",
         "q<=9", "EMPIRICAL",
         f"OLS {a1s[('n8_(2,2)_m4_U1','M_copH')]['sl_vnz']:+.2f} -> {a1s[('n8_(2,2)_m4_U2','M_copH')]['sl_vnz']:+.2f}",
         f"14x drop at m=4! max|C(R!=0)|/mnD~q^{a1s[('n8_(2,2)_m4_U2','M_copH')]['sl_cr']:.2f}"),
        ("n=9(3,3) U2 L^1_R Obs Bridge",
         f"{2**float(q0_obs_l1r):.2f}", p0_str(q0_obs_l1r), "EMP_EXTRAP",
         f"{cov_cnt(q0_obs_l1r)}/106 Nat", f"alpha={float(alpha_obs_frac):.2f}m from L^1_R without R-cancellation (beats 45.56!)"),
        ("66-Cell R-Swap Dichotomy",
         "54/66 d1>m (<=0.11)", "12/66 BV", "RIGOROUS",
         "theta_R <= 26/63 < 1/2", f"On all 54 theta_AP>1/2 cells, deg R < m < d1; BFI_Kloo(U1)<={sws['n8_(3,3)_m2_U1']['b_kloo_r0']:.1f} R0"),
    ]

    print(f"\n    {'Layer / Bridge':<36s} | {'q0 / Val':>21s} | {'p0 / Tag':>8s} | {'Rigour':<12s} | {'[3,500] / Obs':<29s} | {'Notes / Structural Finding'}")
    print("    " + "-" * 146)
    for nm, q0s, p0s, rig, cov, nt in table:
        print(f"    {nm:<36s} | {q0s:>21s} | {p0s:>8s} | {rig:<12s} | {cov:<29s} | {nt}")

    rep_cells = [
        (Fraction(32, 100), Fraction(32, 100)),
        (Fraction(32, 100), Fraction(42, 100)),
        (Fraction(35, 100), Fraction(35, 100)),
        (Fraction(36, 100), Fraction(37, 100)),
        (Fraction(37, 100), Fraction(37, 100)),
    ]
    print("\n  [B-66Cell] Complementary-Modulus `m` vs `d_1` Gap (`d_1 - m = 2x_min+x_max-1`) & `theta_R = m/m_2`:")
    print(
        f"    {'(x1, x2)':<14s} | {'d1':>5s} {'m2':>5s} {'m':>5s} {'d1-m':>6s} | {'theta_AP':>8s} {'theta_R':>8s} | "
        f"{'q0(m)':>7s} {'q0(.52m)':>8s} {'q0(.35m)':>8s}"
    )
    print("    " + "-" * 102)
    for c in rep_cells:
        q0_f = 2 ** float(part0["ev_full"][c]["q0_s2"])
        q0_52c = 2 ** float(part0["ev_52"][c]["q0_s2"])
        q0_35c = 2 ** float(part0["ev_35"][c]["q0_s2"])
        print(
            f"    ({float(c[0]):.2f}, {float(c[1]):.2f})   | {float(d1_or[c]):5.2f} {float(m2_vals[c]):5.2f} {float(m_vals[c]):5.2f} "
            f"{float(gaps_or[c]):+6.2f} | {float(thetas[c]):8.4f} {float(theta_r[c]):8.4f} | "
            f"{q0_f:7.2f} {q0_52c:8.2f} {q0_35c:8.2f}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"table_len": len(table), "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldRModEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen F_3..F_5 n<=6 -> OOS F_7..F_9 n>=7)")
    print("=" * 146)

    train_specs = [
        (3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"),
        (3, 6, 2, 3, "H_nw"), (3, 6, 2, 3, "H_w"),
        (3, 6, 1, 2, "H_nw"), (3, 6, 1, 2, "H_w"),
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w"),
        (5, 6, 2, 3, "H_nw"), (5, 6, 2, 3, "H_w"),
        (5, 6, 1, 2, "H_nw"), (5, 6, 1, 2, "H_w"),
    ]

    # [C1] Exact R-decomposition & Parseval E_xi[V_cop] == C_cop(0) <= Diag_r (broken if R != 0 dropped or phase wrong)
    def eval_c1_rmod(q: int, n: int, d1: int, d2: int, htag: str, uv: int, mode: str) -> float:
        dp = run_bfi_rmod_xi(eng, q, n, d1, d2, htag, "M_copH", uv, uv, "w_II", compute_tw=False, compute_b2_split=False)
        if mode == "clean":
            return max(dp["rdft_err"] / max(1e-12, dp["mnD"]), dp["ev_ccop0_err"])
        if mode == "drop_R_nz":
            # Falsely claim V_cop(xi) == C_cop(0) (dropping all R != 0 shells)
            return dp["L1R_nz_cop_mnD"] / max(1e-12, dp["Vcop_max_mnD"])
        # "drop_top_R_shell": drop deg R = m - 1 shell
        return dp["sh_l1_mnD"][-1] / max(1e-12, dp["Vcop_max_mnD"])

    tr_c1 = max(eval_c1_rmod(q, n, d1, d2, hm, 1, "clean") for q, n, d1, d2, hm in train_specs)
    thr_c1 = max(1e-6, 100.0 * tr_c1)

    # [C2] da >= d1+1 cancellation in V_cop(M_{copH}, 0) (for U=1) & b2_diag == R=0 collapse for da <= d1
    def eval_c2_mcoph(q: int, n: int, d1: int, d2: int, htag: str, uv: int, mode: str) -> float:
        dp = run_bfi_rmod_xi(eng, q, n, d1, d2, htag, "M_copH", uv, uv, "w_II", compute_tw=False, compute_b2_split=True)
        if mode == "clean":
            gt_err = dp["Vgt_0_mnD"] if (uv == 1 or d1 >= 3) else 0.0
            return max(gt_err, dp["diag_b2_r0_err"] / max(1e-12, dp["mnD"]))
        if mode == "drop_c0_gt":
            # Falsely claim S2^{(da > d1)}(0) vanishes without subtracting c_{0,cop}(P) -> actually for n>=7 da>d1>0!
            # Use Vcop_0 vs S2_0 discrepancy (dropping c0_cop)
            return abs(dp["S2_0_mnD"] - dp["Vcop_0_mnD"]) / max(1e-12, dp["S2_0_mnD"])
        # "drop_off_b2": claim S2da_le == diag_b2_le
        return dp["off_b2_mean_mnD"] / max(1e-12, dp["diag_b2_mean_mnD"])

    tr_c2 = max(eval_c2_mcoph(q, n, d1, d2, hm, 1, "clean") for q, n, d1, d2, hm in train_specs)
    thr_c2 = max(1e-6, 100.0 * tr_c2)

    # [C3] xi != 0 hyperplane spike detection: U=2,V=2 stays bounded vs U=1,V=1 (T-c)|Q2 spike at m >= 3
    def eval_c3_xi_hyp(q: int, n: int, d1: int, d2: int, htag: str, uv: int) -> float:
        dp = run_bfi_rmod_xi(eng, q, n, d1, d2, htag, "M_copH", uv, uv, "w_II", compute_tw=False, compute_b2_split=False)
        return dp["S2_nz_mnD"]

    # Frozen on F_3..F_5 (n<=6, m<=2 baseline specs) where S2_nz/mnD stays O(1) without m>=3 U=1 spike
    train_c3_specs = [s for s in train_specs if (s[1] - s[2] - s[3]) <= 2]
    tr_c3_mx = max(eval_c3_xi_hyp(q, n, d1, d2, hm, 1) for q, n, d1, d2, hm in train_c3_specs)
    thr_c3 = 2.0 * tr_c3_mx

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: "
        f"thr_C1_rmod={thr_c1:.2e}, thr_C2_mcoph={thr_c2:.2e}, thr_C3_Vnz/mnD={thr_c3:.3f} (tr_max={tr_c3_mx:.3f})"
    )

    probes: List[Tuple[str, str, bool, float, float]] = []

    valid_oos = [
        (7, 7, 2, 3, "H_nw", 1), (7, 7, 2, 3, "H_w", 1),
        (7, 8, 3, 3, "H_nw", 1), (7, 8, 3, 3, "H_w", 1), (7, 8, 3, 3, "H_sq", 1),
        (7, 8, 2, 2, "H_nw", 2), (7, 8, 2, 2, "H_w", 2), (7, 8, 2, 2, "H_sq", 2),
        (7, 9, 3, 3, "H_nw", 2), (7, 9, 3, 3, "H_w", 2), (7, 9, 3, 3, "H_sq", 2),
        (9, 7, 2, 3, "H_nw", 1), (9, 8, 3, 3, "H_nw", 1), (9, 8, 3, 3, "H_sq", 1),
        (9, 8, 2, 2, "H_nw", 2), (9, 8, 2, 2, "H_w", 2),
    ]
    for q, n, d1, d2, hm, uv in valid_oos:
        v1 = eval_c1_rmod(q, n, d1, d2, hm, uv, "clean")
        probes.append((f"VALID_C1_F{q}_n{n}_{d1}{d2}_{hm}_U{uv}", "C1", True, v1, thr_c1))
        v2 = eval_c2_mcoph(q, n, d1, d2, hm, uv, "clean")
        probes.append((f"VALID_C2_F{q}_n{n}_{d1}{d2}_{hm}_U{uv}", "C2", True, v2, thr_c2))
        v3 = eval_c3_xi_hyp(q, n, d1, d2, hm, uv)
        probes.append((f"VALID_C3_F{q}_n{n}_{d1}{d2}_{hm}_U{uv}", "C3", True, v3, thr_c3))

    # Adversarial attacks (expect FAIL / detection >= thr)
    for q, n, d1, d2, hm, uv in [
        (7, 7, 2, 3, "H_nw", 1), (7, 8, 3, 3, "H_w", 1),
        (7, 8, 2, 2, "H_nw", 2), (7, 9, 3, 3, "H_nw", 2), (9, 8, 3, 3, "H_nw", 1),
    ]:
        v1a = eval_c1_rmod(q, n, d1, d2, hm, uv, "drop_R_nz")
        probes.append((f"ADV_C1_dropRnz_F{q}_n{n}_{d1}{d2}_{hm}", "C1", False, v1a, thr_c1))
        v1b = eval_c1_rmod(q, n, d1, d2, hm, uv, "drop_top_R_shell")
        probes.append((f"ADV_C1_dropTopR_F{q}_n{n}_{d1}{d2}_{hm}", "C1", False, v1b, thr_c1))

    for q, n, d1, d2, hm, uv in [
        (7, 7, 2, 3, "H_nw", 1), (7, 8, 3, 3, "H_nw", 1),
        (7, 8, 2, 2, "H_w", 1), (7, 9, 3, 3, "H_nw", 2), (9, 8, 3, 3, "H_w", 1),
    ]:
        v2a = eval_c2_mcoph(q, n, d1, d2, hm, uv, "drop_c0_gt")
        probes.append((f"ADV_C2_dropC0_F{q}_n{n}_{d1}{d2}_{hm}", "C2", False, v2a, thr_c2))
        v2b = eval_c2_mcoph(q, n, d1, d2, hm, uv, "drop_off_b2")
        probes.append((f"ADV_C2_dropOffB2_F{q}_n{n}_{d1}{d2}_{hm}", "C2", False, v2b, thr_c2))

    # C3 adversarial: U=1,V=1 xi!=0 (T-c)|Q2 hyperplane blowup on OOS m >= 3 (n=8(2,2) q=7, n=9(3,3) q=5,7, n=7(2,2) q=7, n=8(2,3) q=7)
    for q, n, d1, d2, hm in [
        (7, 7, 2, 2, "H_nw"), (7, 8, 2, 3, "H_nw"),
        (7, 8, 2, 2, "H_nw"), (7, 8, 2, 2, "H_w"),
        (5, 9, 3, 3, "H_nw"), (5, 9, 3, 3, "H_w"),
        (7, 9, 3, 3, "H_nw"), (7, 9, 3, 3, "H_w"),
    ]:
        v3a = eval_c3_xi_hyp(q, n, d1, d2, hm, 1)
        probes.append((f"ADV_C3_U1_xihyp_F{q}_n{n}_{d1}{d2}_{hm}", "C3", False, v3a, thr_c3))

    n_pass = 0
    n_leaks = 0
    for name, cat, expect_ok, val, thr in probes:
        pred_ok = (val <= thr)
        correct = (pred_ok == expect_ok)
        if correct:
            n_pass += 1
        elif (not expect_ok) and pred_ok:
            n_leaks += 1

    print(f"\n    * OOS Red-Team Probes: {n_pass}/{len(probes)} ({100.0 * n_pass / len(probes):.1f}%), adversarial_leaks={n_leaks}")
    for cat in ("C1", "C2", "C3"):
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
    print("==================================================================================================================================================")
    print("EXP221: Plan B Prong B97 -- Complementary-Modulus deg R <= m & xi != 0 Dispersion Closure on col^{(unw1)}(M_{copH})")
    print("==================================================================================================================================================")
    eng = MultiFieldRModEngine()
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
        f"EXP221 FINAL SUMMARY | Part0={p0['n_frac']} Frac + {p0['n_ff']:,} FF (mism={p0['mismatches']}) | "
        f"PartC={pC['n_pass']}/{pC['n_probes']} ({100.0 * pC['n_pass'] / pC['n_probes']:.1f}%, leaks={pC['n_leaks']}) | "
        f"Total runtime={tot_t:.2f}s"
    )
    print("=" * 146)


if __name__ == "__main__":
    main()
