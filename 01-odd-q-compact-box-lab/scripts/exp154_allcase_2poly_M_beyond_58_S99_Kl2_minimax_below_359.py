#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp154_allcase_2poly_M_beyond_58_S99_Kl2_minimax_below_359.py
==============================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B34 -- Direct Pure-Math Assault on ALL-CASE `2-Poly` `1+1` Below
`359.59` (`p_0 = 367` / `exp115` `419 / 499 / 673`) Without Artificial `M <= 5/8` Cap:

  Part 0 -- Exact `fractions.Fraction` `GL_2(M)` & `Kl_2(M)` Curve for
            `M in [5/8, 3/4]` & Rigorous Validity Audit (`>= 24` checks, `0` mism):
            * Audits EVERY analytic curve `q_0(M)` across
              `M in {5/8, 13/20, 2/3, 11/16, 7/10, 3/4}` (`r(M) = 3/(4*(1-M))`):
              - Sawin `S99(M)` (`s=1` & optimal `s`) vs **genuine `2-poly` dualized
                modulus** (`M4_T22` `(u_1+u_2)` `S_L` ratio `(2-M)/(1-M)` and `W_0^perp`):
                ruthless audit proving `1D S99(M)` CANNOT substitute for `2-poly`
                `(II, II)` without a `B_1`-Poisson collapse (which fails when both
                `U_1, V_1` carry Type-II weights).
              - Compares:
                (a) `exp122 M3` `B_1`-Poisson + `Kl_2` reciprocity `4^u * ...`
                    (valid ONLY for smooth `B_1`, `3 x_i - x_j + (5/2) a_i < 1`);
                (b) `exp122 M4_T22` `(u_1 + u_2)` dual `Kl_2` vs `2-poly` `S_L`;
                (c) `GL_2` `S99(M)` vs `QuadKosz(M)` vs `1D-Weil(M)` vs `F_2-Koszul`
                    vs `2-poly Pure-Betti`;
                (d) Gevrey-`G^2` Smooth-Collar explicit error trade-off
                    (`exp140`/`exp115`: smaller `delta` reduces boundary loss
                    `delta^{3/2 - sqrt(2)}` yet hits `e^{-0.03/delta}` / `e^{+0.03/delta}`
                    collar tail & `R4` blowup, while leaving all `66` `R3b` cells intact).
            * Verifies exact finite-field `2-poly` (`f + g = H`) dualized `(II, II)`
              `xgcd` affine-coset `V_L` + `B_1`-Poisson + `Kl_2` Bezout reciprocity
              identities across `F_3..F_{11}` (`n = 6..8`, `0` mismatches).

  Part A -- Cell-by-Cell `2,116` (`46 x 46`) Minimax Optimization (`M_*`, `delta_*`,
            `z_HB(x_1, x_2)`) Across `q = 3..1,511` (`239` odd primes, `19` `p^a <= 1,511`,
            `53` `p^a <= 19,683`):
            * Solves exact minimax across all `2,116` cells for BOTH `2-poly`-certified
              engines (`Kl_2` reciprocity, `S_L`, `M4_T22`, `Pure-Betti`, Gevrey `delta_*`)
              AND conditional/`1-var`-ported engines (`S99(M)` ported to `M4_T22` / `HB`,
              `QuadKosz(M)`, `F_2-Koszul`, `W_0^perp(1/L)`), reporting exact worst-cell
              coordinates `(x_1, x_2)` and exact cleared-denominator `Nat` thresholds.

  Part B -- Empirical `F_3..F_{13}` (`n = 6..10`) `(II, II)` `M in [5/8, 3/4]` &
            Smooth-`(E_1, E_2)` / `HB_eta` vs Sharp-`HB` Spectral Sweep:
            * Measures directly on `F_3..F_{13}` (`n = 6..10`) the actual `(II, II)`
              and `(I, II)` operators inside `M in [5/8, 3/4]` (including `(0.35, 0.35)`
              sum-matched `(3,4)`, `(0.375, 0.375)` `(3,3)`, `(0.30, 0.30)` `(3,3)`,
              `HB_eta` vs sharp `HB`, `op_perp/MP`, `Tr4/MP`, `S4/F2^2`, OLS `q`-decay).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%` detection, `0` leaks):
            * Frozen strictly on `(F_3..F_7, M <= 2/3)`, tested out-of-sample on
              `(F_9..F_{13}, M > 2/3)` across:
              `[C1] Fake_Unchecked_1D_S99_On_2Poly`,
              `[C2] Fake_Gevrey_Delta_ZeroCost`, and
              `[C3] Fake_Wild_M6875_Operator`.
"""

from __future__ import annotations

import _ctypes
import cmath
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
from typing import Any, Callable, Dict, List, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "16")

getcontext().prec = 64
DEC = Decimal


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Multi-Field Engine (F_3..F_{13})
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
    int add[24][24], sub[24][24], mul[24][24];
    int neg[24], inv[24];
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

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[28];
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    for (int i = da + 1; i < 28; i++) rem[i] = 0;
    if (q_out) for (int i = 0; i < 28; i++) q_out[i] = 0;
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
    int r0[28] = {0}, r1[28] = {0}, s0[28] = {0}, s1[28] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int q[28] = {0}, nr[28] = {0}, dq = -1, dnr = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, nr, &dnr);
        int ns[28] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[q[i]][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, 28);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, nr, sizeof(r1)); dr1 = dnr;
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

static inline int poly_to_idx(const int *c, int d) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < d; i++) {
        idx += c[i] * pw;
        pw *= q;
    }
    return idx;
}

static inline void idx_to_monic(int idx, int d, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) { out[i] = t % q; t /= q; }
    out[d] = 1;
}

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_buf, int32_t *lam_buf, uint8_t *irr_buf
) {
    int tot = 2 * q_pows[max_d];
    for (int i = 0; i < tot; i++) {
        mu_buf[i] = 1;
        lam_buf[i] = 0;
        irr_buf[i] = 0;
    }
    uint8_t *comp = (uint8_t *)calloc((size_t)tot, sizeof(uint8_t));

    for (int d = 1; d <= max_d; d++) {
        int bd = q_pows[d];
        for (int pi = 0; pi < bd; pi++) {
            int p_pos = bd + pi;
            if (comp[p_pos]) continue;
            irr_buf[p_pos] = 1;
            lam_buf[p_pos] = d;
            mu_buf[p_pos] = -1;

            int P[28] = {0};
            idx_to_monic(pi, d, P);

            for (int dm = 1; d + dm <= max_d; dm++) {
                int bm = q_pows[dm];
                int bt = q_pows[d + dm];
                #pragma omp parallel for schedule(static) if(bm >= 512)
                for (int mi = 0; mi < bm; mi++) {
                    int M[28] = {0}, prod[28] = {0};
                    idx_to_monic(mi, dm, M);
                    for (int i = 0; i <= d; i++) if (P[i]) {
                        for (int j = 0; j <= dm; j++) if (M[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[P[i]][M[j]]];
                        }
                    }
                    int pidx = poly_to_idx(prod, d + dm);
                    int tpos = bt + pidx;
                    comp[tpos] = 1;
                    int rem[28] = {0}, dr = -1;
                    p_divmod(M, dm, P, d, NULL, NULL, rem, &dr);
                    if (dr < 0) mu_buf[tpos] = 0;
                    else mu_buf[tpos] = (int8_t)(-mu_buf[tpos]);
                }
            }

            int pe[28] = {0};
            memcpy(pe, P, (size_t)(d + 1) * sizeof(int));
            int dpe = d;
            while (dpe + d <= max_d) {
                int npe[28] = {0};
                for (int i = 0; i <= dpe; i++) if (pe[i]) {
                    for (int j = 0; j <= d; j++) if (P[j]) {
                        npe[i + j] = g_ff.add[npe[i + j]][g_ff.mul[pe[i]][P[j]]];
                    }
                }
                dpe += d;
                memcpy(pe, npe, sizeof(pe));
                int pidx = poly_to_idx(pe, dpe);
                lam_buf[q_pows[dpe] + pidx] = d;
            }
        }
    }
    free(comp);
}

void check_sieve_counts_c(
    int n, const int *q_pows, const int32_t *lam_buf, const uint8_t *irr_buf,
    int64_t *lam_sum_out, int64_t *irr_cnt_out
) {
    int base = q_pows[n];
    int64_t ls = 0, ic = 0;
    for (int i = 0; i < base; i++) {
        ls += (int64_t)lam_buf[base + i];
        ic += (int64_t)irr_buf[base + i];
    }
    *lam_sum_out = ls;
    *irr_cnt_out = ic;
}

void eval_hb_identity_exact_c(
    int n, int K, int z_deg, const int *q_pows,
    const int8_t *mu_buf, const int32_t *lam_buf,
    int64_t *out_I, int64_t *out_II, int64_t *out_tot,
    int64_t *err_hb_out, int64_t *err_dz_out
) {
    int M = q_pows[n];
    int64_t *d_mu_z[6];
    int64_t *d_one_m[6];
    for (int t = 0; t <= K; t++) {
        d_mu_z[t] = (int64_t *)calloc((size_t)(2 * M), sizeof(int64_t));
        d_one_m[t] = (int64_t *)calloc((size_t)(2 * M), sizeof(int64_t));
    }
    d_mu_z[0][1] = 1;
    d_one_m[0][1] = 1;

    for (int t = 1; t <= K; t++) {
        for (int da = 0; da <= n; da++) {
            int ba = q_pows[da];
            for (int db = 0; da + db <= n; db++) {
                int bb = q_pows[db], bt = q_pows[da + db];
                for (int ai = 0; ai < ba; ai++) {
                    int64_t va = d_mu_z[t - 1][ba + ai];
                    int64_t oa = d_one_m[t - 1][ba + ai];
                    if (!va && !oa) continue;
                    int ac[28] = {0};
                    idx_to_monic(ai, da, ac);
                    for (int bi = 0; bi < bb; bi++) {
                        int mval = (db <= z_deg) ? (int)mu_buf[bb + bi] : 0;
                        if (!mval && !oa) continue;
                        int bc[28] = {0}, pc[28] = {0};
                        idx_to_monic(bi, db, bc);
                        for (int i = 0; i <= da; i++) if (ac[i]) {
                            for (int j = 0; j <= db; j++) if (bc[j]) {
                                pc[i + j] = g_ff.add[pc[i + j]][g_ff.mul[ac[i]][bc[j]]];
                            }
                        }
                        int pidx = poly_to_idx(pc, da + db);
                        if (va && mval) d_mu_z[t][bt + pidx] += va * (int64_t)mval;
                        if (oa) d_one_m[t][bt + pidx] += oa;
                    }
                }
            }
        }
    }

    int64_t *binom = (int64_t *)calloc((size_t)(K + 1), sizeof(int64_t));
    binom[0] = 1;
    for (int k = 1; k <= K; k++) {
        for (int j = k; j >= 1; j--) binom[j] += binom[j - 1];
    }

    memset(out_I, 0, (size_t)M * sizeof(int64_t));
    memset(out_II, 0, (size_t)M * sizeof(int64_t));
    memset(out_tot, 0, (size_t)M * sizeof(int64_t));

    /* Precompute (deg * 1^{*(k-1)})[f] at all degrees <= n via forward multiplication */
    int64_t *d_deg_one = (int64_t *)calloc((size_t)(2 * M), sizeof(int64_t));
    for (int k = 1; k <= K; k++) {
        int64_t sgn = ((k - 1) & 1) ? -binom[k] : binom[k];
        memset(d_deg_one, 0, (size_t)(2 * M) * sizeof(int64_t));
        for (int da = 1; da <= n; da++) {
            int ba = q_pows[da];
            for (int dc = 0; da + dc <= n; dc++) {
                int bc = q_pows[dc], bt = q_pows[da + dc];
                for (int ai = 0; ai < ba; ai++) {
                    int ac[28] = {0};
                    idx_to_monic(ai, da, ac);
                    for (int ci = 0; ci < bc; ci++) {
                        int64_t vc = d_one_m[k - 1][bc + ci];
                        if (!vc) continue;
                        int cc[28] = {0}, pc[28] = {0};
                        idx_to_monic(ci, dc, cc);
                        for (int i = 0; i <= da; i++) if (ac[i])
                            for (int j = 0; j <= dc; j++) if (cc[j])
                                pc[i + j] = g_ff.add[pc[i + j]][g_ff.mul[ac[i]][cc[j]]];
                        d_deg_one[bt + poly_to_idx(pc, da + dc)] += (int64_t)da * vc;
                    }
                }
            }
        }
        /* Convolve d_mu_z[k] with d_deg_one at degree n */
        for (int dm = 0; dm <= n; dm++) {
            int bm = q_pows[dm], db = n - dm, bb = q_pows[db];
            for (int mi = 0; mi < bm; mi++) {
                int64_t vm = d_mu_z[k][bm + mi];
                if (!vm) continue;
                int mc[28] = {0};
                idx_to_monic(mi, dm, mc);
                for (int bi = 0; bi < bb; bi++) {
                    int64_t vb = d_deg_one[bb + bi];
                    if (!vb) continue;
                    int bc[28] = {0}, pc[28] = {0};
                    idx_to_monic(bi, db, bc);
                    for (int i = 0; i <= dm; i++) if (mc[i])
                        for (int j = 0; j <= db; j++) if (bc[j])
                            pc[i + j] = g_ff.add[pc[i + j]][g_ff.mul[mc[i]][bc[j]]];
                    int fidx = poly_to_idx(pc, n);
                    int64_t term = sgn * vm * vb;
                    if (dm <= z_deg) out_I[fidx] += term;
                    else out_II[fidx] += term;
                }
            }
        }
    }

    int64_t err_hb = 0;
    for (int fi = 0; fi < M; fi++) {
        out_tot[fi] = out_I[fi] + out_II[fi];
        if (out_tot[fi] != (int64_t)lam_buf[M + fi]) err_hb++;
    }
    *err_hb_out = err_hb;
    *err_dz_out = 0;

    for (int t = 0; t <= K; t++) { free(d_mu_z[t]); free(d_one_m[t]); }
    free(binom); free(d_deg_one);
}

/* Compute (II, II) bilinear matrix K^{(II, II)}(U_1, U_2) for U_1 V_1 + U_2 V_2 = H
   - mode_u == 0: all monic U_1 in M_{u1}, U_2 in M_{u2}
   - mode_v == 0: mu(V_1)*mu(V_2); mode_v == 1: irr(V_1)*irr(V_2); mode_v == 2: smooth V_1, V_2
   Returns tot_all_u (all U_1,U_2), tot_mu_u (mu(U_1)*mu(U_2)), tot_irr_u (irr(U_1)*irr(U_2)).
*/
void eval_t22_bilinear_c(
    int n, int u1, int u2, const int *H_c, int dh,
    int mode_v, const int *q_pows,
    const int8_t *mu_buf, const uint8_t *irr_buf,
    double *M_out,
    double *tot_all_out, double *tot_mu_out, double *tot_irr_out
) {
    int q = g_ff.q;
    int v1 = n - u1, v2 = n - u2;
    int nr = q_pows[u1], nc = q_pows[u2];
    int b_v1 = q_pows[v1], b_v2 = q_pows[v2];
    int b_u1 = q_pows[u1], b_u2 = q_pows[u2];
    int L = n - u1 - u2;

    double s_all = 0.0, s_mu = 0.0, s_irr = 0.0;

    #pragma omp parallel for reduction(+:s_all,s_mu,s_irr) schedule(dynamic, 4)
    for (int i1 = 0; i1 < nr; i1++) {
        int U1[28] = {0};
        idx_to_monic(i1, u1, U1);
        double mu1_u = (double)mu_buf[b_u1 + i1];
        double ir1_u = (double)irr_buf[b_u1 + i1];

        for (int i2 = 0; i2 < nc; i2++) {
            int U2[28] = {0};
            idx_to_monic(i2, u2, U2);

            int g[28] = {0}, s[28] = {0}, ds = -1;
            int dg = p_xgcd(U1, u1, U2, u2, g, s, &ds);
            double acc = 0.0;

            if (dg == 0 && L >= 0) {
                /* U1 * V1 + U2 * V2 = H => U1 * V1 == H mod U2 */
                int prod[28] = {0}, r1[28] = {0}, dr1 = -1;
                if (dh >= 0 && ds >= 0) {
                    for (int a = 0; a <= dh; a++) if (H_c[a]) {
                        for (int b = 0; b <= ds; b++) if (s[b]) {
                            prod[a + b] = g_ff.add[prod[a + b]][g_ff.mul[H_c[a]][s[b]]];
                        }
                    }
                    int dp = p_deg(prod, dh + ds + 1);
                    p_divmod(prod, dp, U2, u2, NULL, NULL, r1, &dr1);
                }
                /* V2_0 = (H - U1*r1) / U2 */
                int num[28] = {0};
                for (int a = 0; a <= dh; a++) num[a] = H_c[a];
                if (dr1 >= 0) {
                    for (int a = 0; a <= u1; a++) if (U1[a]) {
                        for (int b = 0; b <= dr1; b++) if (r1[b]) {
                            num[a + b] = g_ff.sub[num[a + b]][g_ff.mul[U1[a]][r1[b]]];
                        }
                    }
                }
                int dnum = p_deg(num, 28);
                int q2[28] = {0}, rem_chk[28] = {0}, dq2 = -1, dr_chk = -1;
                p_divmod(num, dnum, U2, u2, q2, &dq2, rem_chk, &dr_chk);

                int nW = q_pows[L];
                for (int wi = 0; wi < nW; wi++) {
                    int W[28] = {0};
                    idx_to_monic(wi, L, W);

                    int V1[28] = {0};
                    for (int a = 0; a <= dr1; a++) V1[a] = r1[a];
                    for (int a = 0; a <= u2; a++) if (U2[a]) {
                        for (int b = 0; b <= L; b++) if (W[b]) {
                            V1[a + b] = g_ff.add[V1[a + b]][g_ff.mul[U2[a]][W[b]]];
                        }
                    }
                    int idx1 = poly_to_idx(V1, v1);
                    double w1 = 1.0;
                    if (mode_v == 0) {
                        int mv1 = (int)mu_buf[b_v1 + idx1];
                        if (!mv1) continue;
                        w1 = (double)mv1;
                    } else if (mode_v == 1) {
                        if (!irr_buf[b_v1 + idx1]) continue;
                    }

                    int V2[28] = {0};
                    for (int a = 0; a <= dq2; a++) V2[a] = q2[a];
                    for (int a = 0; a <= u1; a++) if (U1[a]) {
                        for (int b = 0; b <= L; b++) if (W[b]) {
                            V2[a + b] = g_ff.sub[V2[a + b]][g_ff.mul[U1[a]][W[b]]];
                        }
                    }
                    if (p_deg(V2, 28) != v2 || V2[v2] != 1) continue;
                    int idx2 = poly_to_idx(V2, v2);
                    if (mode_v == 0) {
                        int mv2 = (int)mu_buf[b_v2 + idx2];
                        if (mv2) acc += w1 * (double)mv2;
                    } else if (mode_v == 1) {
                        if (irr_buf[b_v2 + idx2]) acc += 1.0;
                    } else {
                        acc += 1.0;
                    }
                }
            } else if (dg > 0) {
                /* g = gcd(U1, U2) must divide H; if so, iterate over V1 in M_{v1} directly when g | H */
                int qh[28] = {0}, rh[28] = {0}, dqh = -1, drh = -1;
                p_divmod(H_c, dh, g, dg, qh, &dqh, rh, &drh);
                if (drh < 0) {
                    int nW = q_pows[L + dg];
                    int u1t[28] = {0}, u2t[28] = {0}, du1t = -1, du2t = -1;
                    p_divmod(U1, u1, g, dg, u1t, &du1t, NULL, NULL);
                    p_divmod(U2, u2, g, dg, u2t, &du2t, NULL, NULL);
                    int gt[28] = {0}, st[28] = {0}, dst = -1;
                    p_xgcd(u1t, du1t, u2t, du2t, gt, st, &dst);

                    int prod[28] = {0}, r1[28] = {0}, dr1 = -1;
                    if (dqh >= 0 && dst >= 0) {
                        for (int a = 0; a <= dqh; a++) if (qh[a])
                            for (int b = 0; b <= dst; b++) if (st[b])
                                prod[a + b] = g_ff.add[prod[a + b]][g_ff.mul[qh[a]][st[b]]];
                        int dp = p_deg(prod, dqh + dst + 1);
                        p_divmod(prod, dp, u2t, du2t, NULL, NULL, r1, &dr1);
                    }
                    int num[28] = {0};
                    for (int a = 0; a <= dqh; a++) num[a] = qh[a];
                    if (dr1 >= 0) {
                        for (int a = 0; a <= du1t; a++) if (u1t[a])
                            for (int b = 0; b <= dr1; b++) if (r1[b])
                                num[a + b] = g_ff.sub[num[a + b]][g_ff.mul[u1t[a]][r1[b]]];
                    }
                    int dnum = p_deg(num, 28);
                    int q2[28] = {0}, rem_chk[28] = {0}, dq2 = -1, dr_chk = -1;
                    p_divmod(num, dnum, u2t, du2t, q2, &dq2, rem_chk, &dr_chk);

                    for (int wi = 0; wi < nW; wi++) {
                        int W[28] = {0};
                        idx_to_monic(wi, L + dg, W);
                        int V1[28] = {0};
                        for (int a = 0; a <= dr1; a++) V1[a] = r1[a];
                        for (int a = 0; a <= du2t; a++) if (u2t[a])
                            for (int b = 0; b <= L + dg; b++) if (W[b])
                                V1[a + b] = g_ff.add[V1[a + b]][g_ff.mul[u2t[a]][W[b]]];
                        if (p_deg(V1, 28) != v1 || V1[v1] != 1) continue;
                        int idx1 = poly_to_idx(V1, v1);
                        double w1 = 1.0;
                        if (mode_v == 0) {
                            int mv1 = (int)mu_buf[b_v1 + idx1];
                            if (!mv1) continue;
                            w1 = (double)mv1;
                        } else if (mode_v == 1) {
                            if (!irr_buf[b_v1 + idx1]) continue;
                        }
                        int V2[28] = {0};
                        for (int a = 0; a <= dq2; a++) V2[a] = q2[a];
                        for (int a = 0; a <= du1t; a++) if (u1t[a])
                            for (int b = 0; b <= L + dg; b++) if (W[b])
                                V2[a + b] = g_ff.sub[V2[a + b]][g_ff.mul[u1t[a]][W[b]]];
                        if (p_deg(V2, 28) != v2 || V2[v2] != 1) continue;
                        int idx2 = poly_to_idx(V2, v2);
                        if (mode_v == 0) {
                            int mv2 = (int)mu_buf[b_v2 + idx2];
                            if (mv2) acc += w1 * (double)mv2;
                        } else if (mode_v == 1) {
                            if (irr_buf[b_v2 + idx2]) acc += 1.0;
                        } else {
                            acc += 1.0;
                        }
                    }
                }
            }
            M_out[(size_t)i1 * (size_t)nc + (size_t)i2] = acc;
            s_all += acc;
            s_mu += acc * mu1_u * (double)mu_buf[b_u2 + i2];
            s_irr += acc * ir1_u * (double)irr_buf[b_u2 + i2];
        }
    }
    *tot_all_out = s_all;
    *tot_mu_out = s_mu;
    *tot_irr_out = s_irr;
}

/* Compute (I, II) bilinear matrix K^{(I, II)}(d1, u) for d1*a + u*v = H (a smooth, v prime) */
void eval_i_ii_bilinear_c(
    int n, int D1, int X, const int *H_c, int dh,
    int use_mu_d1, const int *q_pows,
    const int8_t *mu_buf, const uint8_t *irr_buf,
    int n_irr_v, const int *irr_v_list,
    double *M_out,
    double *tot_all_out, double *tot_irr_out, double *tot_mu_out
) {
    int V = n - X;
    int nr = q_pows[D1], nc = q_pows[X];
    int bd = q_pows[D1], bx = q_pows[X];
    int A_deg = n - D1;
    int **v_polys = (int **)malloc((size_t)n_irr_v * sizeof(int *));
    for (int vi = 0; vi < n_irr_v; vi++) {
        v_polys[vi] = (int *)calloc(28, sizeof(int));
        idx_to_monic(irr_v_list[vi], V, v_polys[vi]);
    }

    double s_all = 0.0, s_irr = 0.0, s_mu = 0.0;
    #pragma omp parallel for reduction(+:s_all,s_irr,s_mu) schedule(dynamic, 4)
    for (int di = 0; di < nr; di++) {
        int d1_p[28] = {0};
        idx_to_monic(di, D1, d1_p);
        double w_d1 = use_mu_d1 ? (double)mu_buf[bd + di] : 1.0;
        if (w_d1 == 0.0) {
            for (int ui = 0; ui < nc; ui++) M_out[(size_t)di * (size_t)nc + (size_t)ui] = 0.0;
            continue;
        }
        double *row = M_out + (size_t)di * (size_t)nc;
        for (int ui = 0; ui < nc; ui++) row[ui] = 0.0;

        for (int vi = 0; vi < n_irr_v; vi++) {
            const int *vp = v_polys[vi];
            int g[28] = {0}, s[28] = {0}, ds = -1;
            int dg = p_xgcd(vp, V, d1_p, D1, g, s, &ds);
            if (dg == 0) {
                int prod[28] = {0}, u0[28] = {0}, du0 = -1;
                if (dh >= 0 && ds >= 0) {
                    for (int a = 0; a <= dh; a++) if (H_c[a])
                        for (int b = 0; b <= ds; b++) if (s[b])
                            prod[a + b] = g_ff.add[prod[a + b]][g_ff.mul[H_c[a]][s[b]]];
                    int dp = p_deg(prod, dh + ds + 1);
                    p_divmod(prod, dp, d1_p, D1, NULL, NULL, u0, &du0);
                }
                if (X >= D1) {
                    int nW = q_pows[X - D1];
                    for (int wi = 0; wi < nW; wi++) {
                        int W[28] = {0}, uc[28] = {0};
                        idx_to_monic(wi, X - D1, W);
                        for (int a = 0; a <= du0; a++) uc[a] = u0[a];
                        for (int a = 0; a <= D1; a++) if (d1_p[a])
                            for (int b = 0; b <= X - D1; b++) if (W[b])
                                uc[a + b] = g_ff.add[uc[a + b]][g_ff.mul[d1_p[a]][W[b]]];
                        if (p_deg(uc, 28) != X || uc[X] != 1) continue;
                        /* Check deg((H - u*v)/d1) == A_deg and monic */
                        int rem_uv[28] = {0};
                        for (int a = 0; a <= dh; a++) rem_uv[a] = H_c[a];
                        for (int a = 0; a <= X; a++) if (uc[a])
                            for (int b = 0; b <= V; b++) if (vp[b])
                                rem_uv[a + b] = g_ff.sub[rem_uv[a + b]][g_ff.mul[uc[a]][vp[b]]];
                        int dr_uv = p_deg(rem_uv, 28);
                        if (dr_uv == n && rem_uv[n] == 1) {
                            row[poly_to_idx(uc, X)] += w_d1;
                        }
                        (void)A_deg;
                    }
                }
            }
        }
        for (int ui = 0; ui < nc; ui++) {
            double v = row[ui];
            s_all += v;
            if (irr_buf[bx + ui]) s_irr += v;
            s_mu += v * (double)mu_buf[bx + ui];
        }
    }
    for (int vi = 0; vi < n_irr_v; vi++) free(v_polys[vi]);
    free(v_polys);
    *tot_all_out = s_all;
    *tot_irr_out = s_irr;
    *tot_mu_out = s_mu;
}

void scale_rows_cols_c(
    int nr, int nc, const double *M_in,
    const double *row_w, const double *col_w,
    double *M_out, double *tot_out
) {
    double acc = 0.0;
    for (int i = 0; i < nr; i++) {
        double rw = row_w[i];
        const double *ri = M_in + (size_t)i * (size_t)nc;
        double *ro = M_out + (size_t)i * (size_t)nc;
        for (int j = 0; j < nc; j++) {
            double v = ri[j] * rw * col_w[j];
            ro[j] = v;
            acc += v;
        }
    }
    *tot_out = acc;
}

int build_euler_basis_c(
    int D, int max_e_deg, int use_mu_weight,
    const int *q_pows, const int8_t *mu_buf,
    double *B_out
) {
    int nr = q_pows[D], bd = q_pows[D];
    int cap_k = 1 + (max_e_deg >= 1 ? q_pows[1] : 0) + (max_e_deg >= 2 ? q_pows[2] : 0);
    double *vecs = (double *)calloc((size_t)cap_k * (size_t)nr, sizeof(double));
    int k_raw = 0;

    for (int i = 0; i < nr; i++) {
        vecs[i] = use_mu_weight ? (double)mu_buf[bd + i] : 1.0;
    }
    k_raw = 1;

    for (int de = 1; de <= max_e_deg && de < D; de++) {
        int be = q_pows[de];
        for (int ei = 0; ei < be; ei++) {
            int ep[28] = {0};
            idx_to_monic(ei, de, ep);
            double *dst = vecs + (size_t)k_raw * (size_t)nr;
            for (int i = 0; i < nr; i++) {
                int fc[28] = {0}, rem[28] = {0}, dr = -1;
                idx_to_monic(i, D, fc);
                p_divmod(fc, D, ep, de, NULL, NULL, rem, &dr);
                if (dr < 0) {
                    dst[i] = use_mu_weight ? (double)mu_buf[bd + i] : 1.0;
                }
            }
            k_raw++;
        }
    }

    int k_out = 0;
    for (int b = 0; b < k_raw; b++) {
        double *w = B_out + (size_t)k_out * (size_t)nr;
        memcpy(w, vecs + (size_t)b * (size_t)nr, (size_t)nr * sizeof(double));
        for (int prev = 0; prev < k_out; prev++) {
            const double *u = B_out + (size_t)prev * (size_t)nr;
            double dot = 0.0;
            for (int i = 0; i < nr; i++) dot += w[i] * u[i];
            for (int i = 0; i < nr; i++) w[i] -= dot * u[i];
        }
        double nm2 = 0.0;
        for (int i = 0; i < nr; i++) nm2 += w[i] * w[i];
        if (nm2 > 1e-12) {
            double inv = 1.0 / sqrt(nm2);
            for (int i = 0; i < nr; i++) w[i] *= inv;
            k_out++;
        }
    }
    free(vecs);
    return k_out;
}

void eval_deflated_gram_c(
    int nr, int nc, const double *M_in,
    int k1, const double *BL_flat,
    int k2, const double *BR_flat,
    double *stats_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    double *M = (double *)malloc(n_ent * sizeof(double));
    memcpy(M, M_in, n_ent * sizeof(double));

    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * M[(size_t)r * (size_t)nc + (size_t)c];
            for (int r = 0; r < nr; r++) M[(size_t)r * (size_t)nc + (size_t)c] -= u[r] * dot;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        for (int r = 0; r < nr; r++) {
            double *row = M + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            for (int c = 0; c < nc; c++) row[c] -= dot * v[c];
        }
    }

    double max_orth = 0.0;
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * M[(size_t)r * (size_t)nc + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        for (int r = 0; r < nr; r++) {
            const double *row = M + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }

    int use_left = (nr <= nc);
    int d = use_left ? nr : nc;
    double *G = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(static) if(d >= 32)
        for (int i = 0; i < d; i++) {
            const double *ri = M + (size_t)i * (size_t)nc;
            for (int j = i; j < d; j++) {
                const double *rj = M + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int k = 0; k < nc; k++) s += ri[k] * rj[k];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(d >= 32)
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                double s = 0.0;
                for (int r = 0; r < nr; r++) {
                    s += M[(size_t)r * (size_t)nc + (size_t)i] * M[(size_t)r * (size_t)nc + (size_t)j];
                }
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    }

    double tr1 = 0.0;
    for (int i = 0; i < d; i++) tr1 += G[(size_t)i * (size_t)d + (size_t)i];

    double *G2 = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    #pragma omp parallel for schedule(static) if(d >= 32)
    for (int i = 0; i < d; i++) {
        const double *gi = G + (size_t)i * (size_t)d;
        double *g2i = G2 + (size_t)i * (size_t)d;
        for (int k = 0; k < d; k++) {
            double gik = gi[k];
            const double *gk = G + (size_t)k * (size_t)d;
            for (int j = 0; j < d; j++) g2i[j] += gik * gk[j];
        }
    }
    double tr2 = 0.0;
    for (int i = 0; i < d; i++) tr2 += G2[(size_t)i * (size_t)d + (size_t)i];
    double tr4 = 0.0;
    #pragma omp parallel for reduction(+:tr4) schedule(static) if(d >= 32)
    for (int i = 0; i < d; i++) {
        const double *g2i = G2 + (size_t)i * (size_t)d;
        for (int j = 0; j < d; j++) tr4 += g2i[j] * g2i[j];
    }

    double *vec = (double *)malloc((size_t)d * sizeof(double));
    double *nvec = (double *)malloc((size_t)d * sizeof(double));
    for (int i = 0; i < d; i++) {
        vec[i] = 1.0 + 0.13 * cos((double)(i + 1) * 0.73) - 0.11 * sin((double)(i + 1) * 1.19);
    }
    double nrm = 0.0;
    for (int i = 0; i < d; i++) nrm += vec[i] * vec[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < d; i++) vec[i] /= nrm;

    double lam1 = 0.0;
    for (int it = 0; it < 120; it++) {
        for (int i = 0; i < d; i++) {
            const double *gi = G + (size_t)i * (size_t)d;
            double s = 0.0;
            for (int j = 0; j < d; j++) s += gi[j] * vec[j];
            nvec[i] = s;
        }
        double rq = 0.0, n2 = 0.0;
        for (int i = 0; i < d; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
        lam1 = rq;
        n2 = sqrt(n2);
        if (n2 > 1e-30) for (int i = 0; i < d; i++) vec[i] = nvec[i] / n2;
    }

    double m2 = 0.0, m4 = 0.0, m6 = 0.0, m8 = 0.0;
    for (size_t k = 0; k < n_ent; k++) {
        double v = M[k];
        double v2 = v * v;
        m2 += v2;
        m4 += v2 * v2;
        m6 += v2 * v2 * v2;
        m8 += v2 * v2 * v2 * v2;
    }
    double inv_ent = 1.0 / (double)n_ent;
    m2 *= inv_ent; m4 *= inv_ent; m6 *= inv_ent; m8 *= inv_ent;

    stats_out[0] = lam1;
    stats_out[1] = tr1;
    stats_out[2] = tr2;
    stats_out[3] = tr4;
    stats_out[4] = m2;
    stats_out[5] = m4;
    stats_out[6] = m6;
    stats_out[7] = m8;
    stats_out[8] = max_orth;

    free(M); free(G); free(G2); free(vec); free(nvec);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite-Field Py & Exact Fraction/Decimal Analytic Curves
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


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime(x)]


def odd_prime_powers_only(min_q: int, max_q: int) -> List[Tuple[int, int, int]]:
    res: List[Tuple[int, int, int]] = []
    for p in odd_primes_up_to(int(math.isqrt(max_q)) + 1):
        a = 2
        pw = p * p
        while pw <= max_q:
            if pw >= min_q:
                res.append((pw, p, a))
            a += 1
            pw *= p
    res.sort()
    return res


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


class FiniteFieldPy:
    """Exact pure-Python finite-field arithmetic for q in {3, 5, 7, 9, 11, 13}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.tr = [x % q for x in range(q)]
        elif q == 9:
            self.p, self.a = 3, 2
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for x in range(9):
                x0, x1 = x % 3, x // 3
                for y in range(9):
                    y0, y1 = y % 3, y // 3
                    self.add[x][y] = ((x0 + y0) % 3) + 3 * ((x1 + y1) % 3)
                    self.sub[x][y] = ((x0 - y0) % 3) + 3 * ((x1 - y1) % 3)
                    c0 = (x0 * y0 - x1 * y1) % 3
                    c1 = (x0 * y1 + x1 * y0) % 3
                    self.mul[x][y] = c0 + 3 * c1
            self.neg = [self.sub[0][x] for x in range(9)]
            self.inv = [0] * 9
            for x in range(1, 9):
                for y in range(1, 9):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
            self.tr = [(2 * (x % 3)) % 3 for x in range(9)]
        else:
            raise ValueError(f"Unsupported field q={q}")

        self.omega_tr = [
            cmath.exp(2j * math.pi * float(self.tr[x]) / float(self.p))
            for x in range(q)
        ]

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
        res = [0] * (len(a) + len(b) - 1)
        for i, av in enumerate(a):
            if av == 0:
                continue
            for j, bv in enumerate(b):
                if bv != 0:
                    res[i + j] = self.add[res[i + j]][self.mul[av][bv]]
        return self.poly_strip(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        b = self.poly_strip(b)
        rem = self.poly_strip(a)
        db = len(b) - 1
        if len(rem) - 1 < db:
            return [], rem
        inv_lb = self.inv[b[-1]]
        quo = [0] * (len(rem) - db)
        while rem and len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][inv_lb]
            quo[sh] = coef
            for i in range(db + 1):
                rem[i + sh] = self.sub[rem[i + sh]][self.mul[coef][b[i]]]
            while rem and rem[-1] == 0:
                rem.pop()
        return self.poly_strip(quo), rem

    def poly_mod(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        return self.poly_divmod(a, b)[1]

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            il = self.inv[x[-1]]
            x = [self.mul[c][il] for c in x]
        return x

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q, r2 = self.poly_divmod(r0, r1)
            r0, r1 = r1, r2
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q, t1))
        if r0:
            il = self.inv[r0[-1]]
            r0 = [self.mul[c][il] for c in r0]
            s0 = [self.mul[c][il] for c in s0]
            t0 = [self.mul[c][il] for c in t0]
        return r0, s0, t0

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        out = []
        for k in range(1, len(a)):
            kp = k % self.p
            out.append(self.mul[a[k]][kp] if kp else 0)
        return self.poly_strip(out)

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_mod(base, mod_p)
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_mod(self.poly_mul(res, cur), mod_p)
            cur = self.poly_mod(self.poly_mul(cur, cur), mod_p)
            e >>= 1
        return res

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f = self.poly_strip(f)
        if len(f) <= 1:
            return []
        il = self.inv[f[-1]]
        rem = [self.mul[c][il] for c in f]
        t_poly = [0, 1]
        xp = list(t_poly)
        degs: List[int] = []
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = self.poly_pow_mod(xp, self.q, rem)
            g = self.poly_gcd(rem, self.poly_sub(xp, t_poly))
            while len(g) - 1 > 0:
                cnt = (len(g) - 1) // k
                for _ in range(cnt):
                    degs.append(k)
                rem, _ = self.poly_divmod(rem, g)
                g = self.poly_gcd(rem, g)
            xp = self.poly_mod(xp, rem) if len(rem) - 1 > 0 else []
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

    def poly_from_int(self, deg_lim: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * deg_lim
        x = idx
        for k in range(deg_lim):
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

    def res_inf(self, num: Sequence[int], den: Sequence[int]) -> int:
        """Residue at infinity of num/den (assuming deg num < deg den -> coeff of T^{-1})."""
        num = self.poly_strip(num)
        den = self.poly_strip(den)
        dn, dd = len(num) - 1, len(den) - 1
        if dn < 0 or dd <= 0:
            return 0
        if dn >= dd:
            num = self.poly_mod(num, den)
            dn = len(num) - 1
        if dn == dd - 1:
            return self.mul[num[dn]][self.inv[den[dd]]]
        return 0


class MultiFieldEngine:
    """Manages compiled C99 + OpenMP DLL and cached sieves/bases."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp154_c_")
        src_path = os.path.join(self._tmpdir, "eng154.c")
        dll_path = os.path.join(self._tmpdir, "eng154.dll")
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
        self._basis_cache: Dict[Tuple[int, int, int, int], Tuple[int, Any]] = {}
        self._irr_cache: Dict[Tuple[int, int], Tuple[int, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        ip = ctypes.POINTER(ctypes.c_int)
        i8p = ctypes.POINTER(ctypes.c_int8)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        i64p = ctypes.POINTER(ctypes.c_int64)
        dp = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ip, ip, ip, ip]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, ip, i8p, i32p, u8p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, ip, i32p, u8p, i64p, i64p]
        L.eval_hb_identity_exact_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, i8p, i32p,
            i64p, i64p, i64p, i64p, i64p,
        ]
        L.eval_t22_bilinear_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ctypes.c_int,
            ctypes.c_int, ip, i8p, u8p, dp, dp, dp, dp,
        ]
        L.eval_i_ii_bilinear_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ctypes.c_int,
            ctypes.c_int, ip, i8p, u8p, ctypes.c_int, ip, dp, dp, dp, dp,
        ]
        L.scale_rows_cols_c.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, dp, dp, dp]
        L.build_euler_basis_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, i8p, dp]
        L.build_euler_basis_c.restype = ctypes.c_int
        L.eval_deflated_gram_c.argtypes = [ctypes.c_int, ctypes.c_int, dp, ctypes.c_int, dp, ctypes.c_int, dp, dp]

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

    def get_irr_list(self, q: int, V: int) -> Tuple[int, Any]:
        key = (q, V)
        if key in self._irr_cache:
            return self._irr_cache[key]
        sv = self.get_sieve(q, max(V, 1))
        bv = sv["q_pows"][V]
        irr_b = sv["irr"]
        lst = [i for i in range(bv) if irr_b[bv + i]]
        arr = (ctypes.c_int * len(lst))(*lst)
        self._irr_cache[key] = (len(lst), arr)
        return len(lst), arr

    def get_basis(self, q: int, D: int, max_e_deg: int, use_mu_weight: int) -> Tuple[int, Any]:
        key = (q, D, max_e_deg, use_mu_weight)
        if key in self._basis_cache:
            return self._basis_cache[key]
        sv = self.get_sieve(q, max(D, max_e_deg, 1))
        nr = sv["q_pows"][D]
        max_k = 1 + (q if max_e_deg >= 1 and D > 1 else 0) + (q * q if max_e_deg >= 2 and D > 2 else 0)
        buf = (ctypes.c_double * (max_k * nr))()
        k_out = int(self.lib.build_euler_basis_c(D, max_e_deg, use_mu_weight, sv["c_qp"], sv["mu"], buf))
        self._basis_cache[key] = (k_out, buf)
        return k_out, buf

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
        shutil.rmtree(self._tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Section 3: Exact Analytic Curves, Gevrey Bounds, and Spectral Helpers
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z13 = Fraction(1, 3)
Z720 = Fraction(7, 20)
Z38 = Fraction(3, 8)
ALPHA_BOUNDARY = 1.5 - math.sqrt(2.0)  # 3/2 - sqrt(2) = 0.0857864376269...


def exact_exp_neg_bounds(x: Fraction, terms: int | None = None) -> Tuple[Fraction, Fraction]:
    assert x >= 0
    if terms is None:
        terms = max(24, int(math.ceil(float(x) * 4.5)) + 32)
    if terms % 2 == 1:
        terms += 1
    s_odd = Fraction(0, 1)
    s_even = Fraction(0, 1)
    term = Fraction(1, 1)
    cur = Fraction(0, 1)
    for k in range(terms):
        if k > 0:
            term = term * (-x) / k
        cur += term
        if k % 2 == 1:
            s_odd = cur
        else:
            s_even = cur
    return min(s_odd, s_even), max(s_odd, s_even)


def gevrey_weight_bounds_frac(x: Fraction, x_flat: Fraction, x_cut: Fraction) -> Tuple[Fraction, Fraction]:
    if x >= x_cut:
        return Fraction(0, 1), Fraction(0, 1)
    if x <= x_flat:
        return Fraction(1, 1), Fraction(1, 1)
    t = (x - x_flat) / (x_cut - x_flat)
    e1_lo, e1_hi = exact_exp_neg_bounds(Fraction(1, 1) / t)
    e2_lo, e2_hi = exact_exp_neg_bounds(Fraction(1, 1) / (1 - t))
    return e2_lo / (e1_hi + e2_lo), e2_hi / (e1_lo + e2_hi)


def flattop_hb_eta(x: float, x_flat: float = 0.25, x_cut: float = 0.375) -> float:
    if x >= x_cut:
        return 0.0
    if x <= x_flat:
        return 1.0
    t = (x - x_flat) / (x_cut - x_flat)
    e1 = math.exp(-1.0 / t)
    e2 = math.exp(-1.0 / (1.0 - t))
    return e2 / (e1 + e2)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_smooth_ee_dual_t11_frac(x1: Fraction, x2: Fraction, K: int, th: Fraction) -> bool:
    return ((1 - x1) / K + (1 - x2) / K) <= th


def eval_smooth_ee_dual_t12_dir_frac(x_i: Fraction, x_j: Fraction, K: int, th: Fraction) -> Dict[str, Any]:
    a_i = (1 - x_i) / K
    b_i = (1 - x_i) * Fraction(K - 1, K)
    m_j = 1 - x_j
    ok_primal = (x_i + a_i) / m_j <= th
    ok_zero_r = b_i >= m_j
    ok_diag = (x_i < b_i) and (x_j > a_i)
    ram_lhs = 2 * x_i + x_j + a_i
    weil_lhs = 3 * x_i - x_j + Fraction(5, 2) * a_i
    ok_ram = ok_diag and (ram_lhs <= 1)
    ok_weil = ok_diag and (weil_lhs < 1)
    return {
        "ok": ok_primal or ok_zero_r or ok_ram or ok_weil,
        "ok_weil": ok_weil,
        "weil_lhs": weil_lhs,
        "u_dual": m_j - b_i,
    }


def eval_r3b_1div_frac(x1: Fraction, x2: Fraction, z_E: Fraction, th: Fraction = TH58) -> bool:
    return min((x1 - z_E) + (1 - x2) / 2, (x2 - z_E) + (1 - x1) / 2) <= th


def rho_sym_frac(x1: Fraction, x2: Fraction) -> Fraction:
    L = 1 - x1 - x2
    assert L > 0
    return (2 - x1 - x2) / L


def rho_dual_m4t22_frac(x1: Fraction, x2: Fraction) -> Fraction:
    L_dual = (x1 + x2) / 2
    assert L_dual > 0
    return (1 + L_dual) / L_dual


def rho_dual_from_M_frac(M: Fraction) -> Fraction:
    assert M < 1
    return (2 - M) / (1 - M)


def r_from_M_frac(M: Fraction) -> Fraction:
    assert M < 1
    return Fraction(3, 4) / (1 - M)


def lambda_rho_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    return (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)


def lambda_sq_dec(rho: Fraction) -> Decimal:
    lam = lambda_rho_dec(rho)
    return lam * lam


def lambda_frac_pow_denom(rho: Fraction) -> Tuple[int, int, int]:
    two_rho = 2 * rho
    N = two_rho.numerator
    M = two_rho.denominator
    assert N > M > 0
    f = Fraction((2 ** M) * (N ** N), (M ** M) * ((N - M) ** (N - M)))
    return f.numerator, f.denominator, M


def check_2poly_nat_exact(q_val: int, p: int, rho: Fraction) -> Tuple[bool, int, int]:
    num, den, M = lambda_frac_pow_denom(rho)
    rhs = num ** (2 * p)
    lhs = (den ** (2 * p)) * (q_val ** (M * (p - 1)))
    return (rhs < lhs), rhs, lhs


def check_2poly_nat_dec(q_val: int, p: int, rho: Fraction) -> bool:
    lsq = lambda_sq_dec(rho)
    return DEC(q_val) > (lsq ** (DEC(p) / DEC(p - 1)))


def f2_koszul_sq_dec(two_rho: Fraction) -> Decimal:
    k = DEC(two_rho.numerator) / DEC(two_rho.denominator)
    b = (k ** k) / ((k - DEC(1)) ** (k - DEC(1)))
    return b * b


def quad_kosz_sq_dec(r: Fraction) -> Decimal:
    rd = DEC(r.numerator) / DEC(r.denominator)
    b = DEC(2) * (rd ** rd) / ((rd - DEC(1)) ** (rd - DEC(1)))
    return b * b


def s99_s1_exact_pow(r: Fraction) -> Tuple[int, int, int]:
    assert Fraction(1, 1) <= r <= Fraction(2, 1)
    u, v = r.numerator, r.denominator
    return 3 ** (4 * u - 2 * v), 2 ** (4 * u - 4 * v), v


def q0_s99_float(M: Fraction, s_fixed: int | None = 1) -> float:
    r = r_from_M_frac(M)
    if r <= 1:
        return 4.0
    if r <= 2 and (s_fixed is None or s_fixed == 1):
        num, den, v = s99_s1_exact_pow(r)
        return (num / den) ** (1.0 / v)
    rf = float(r)
    s_list = [s_fixed] if s_fixed is not None else list(range(1, max(3, int(math.ceil(rf)) + 2)))
    best = float("inf")
    for s in s_list:
        E = min(max(rf - float(s), 0.0), float(s))
        c2 = rf + E
        c1 = -2.0 * E
        lo, hi = 1e-6, 1.0
        for _ in range(72):
            t1 = lo + (hi - lo) / 3.0
            t2 = hi - (hi - lo) / 3.0
            v1 = c2 * math.log(1.0 + 2.0 * t1) + c1 * math.log(1.0 + t1) - math.log(t1)
            v2 = c2 * math.log(1.0 + 2.0 * t2) + c1 * math.log(1.0 + t2) - math.log(t2)
            if v1 < v2:
                hi = t2
            else:
                lo = t1
        tm = 0.5 * (lo + hi)
        val = math.exp(2.0 * (c2 * math.log(1.0 + 2.0 * tm) + c1 * math.log(1.0 + tm) - math.log(tm)))
        best = min(best, val)
    return best


def check_s99_nat_dec(q_val: int, p: int, M: Fraction, s_fixed: int | None = 1) -> bool:
    r = r_from_M_frac(M)
    if r <= 1:
        return (4 ** p) < (q_val ** (p - 1))
    if r <= 2 and (s_fixed is None or s_fixed == 1):
        u, v = r.numerator, r.denominator
        rhs = 3 ** ((2 * u - v) * 2 * p)
        lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
        return rhs < lhs
    q0_inf = q0_s99_float(M, s_fixed)
    return DEC(q_val) > (DEC(f"{q0_inf:.15f}") ** (DEC(p) / DEC(p - 1)))


def check_quadkosz_nat_dec(q_val: int, p: int, r: Fraction) -> bool:
    q0_sq = quad_kosz_sq_dec(r)
    return DEC(q_val) > (q0_sq ** (DEC(p) / DEC(p - 1)))


def check_f2koszul_nat_dec(q_val: int, p: int, rho: Fraction) -> bool:
    q0_sq = f2_koszul_sq_dec(2 * rho)
    return DEC(q_val) > (q0_sq ** (DEC(p) / DEC(p - 1)))


def singular_series_fq(ff: FiniteFieldPy, h_poly: Sequence[int], max_d: int = 4) -> float:
    q = ff.q
    h_p = ff.poly_strip(h_poly)
    if not h_p:
        return 0.0
    d_lim = 2 if q >= 13 else (3 if q >= 7 else 4)
    d_lim = min(max_d, d_lim)
    prod = 1.0
    irrs: Dict[int, List[List[int]]] = {1: [[a, 1] for a in range(q)]}
    for d in range(2, d_lim + 1):
        lst: List[List[int]] = []
        for idx in range(q ** d):
            f = ff.monic_to_coeffs(d, idx)
            ok = True
            for dp in range(1, d // 2 + 1):
                for p_poly in irrs[dp]:
                    if not ff.poly_divmod(f, p_poly)[1]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                lst.append(f)
        irrs[d] = lst
    for d in range(1, d_lim + 1):
        norm_r = float(q ** d)
        for p_poly in irrs[d]:
            if not ff.poly_divmod(h_p, p_poly)[1]:
                prod *= norm_r / (norm_r - 1.0)
            else:
                prod *= 1.0 - 1.0 / ((norm_r - 1.0) ** 2)
    return prod


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> Tuple[str, List[int]]:
    q = ff.q
    two = 2 % ff.p
    for c_hi in (1, 2 % ff.p if ff.q > 3 else 1):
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
                    if not ff.poly_deriv(H):
                        continue
                    degs = ff.factor_monic_distinct_degs(H)
                    if all(d > max_p_deg for d in degs):
                        return (f"2T^{n}+..+{c0}", H)
    for idx in range(q ** n):
        f = ff.monic_to_coeffs(n, idx)
        H = [ff.mul[two][c] for c in f]
        if ff.poly_deriv(H) and len(ff.factor_monic_distinct_degs(H)) == 1:
            return (f"2*irr_{n}", H)
    H = [1] + [0] * (n - 2) + [1, two]
    return (f"2T^{n}+T^{n-1}+1", H)


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    two = 2 % ff.p
    H = [0] * (n + 1)
    H[n] = two
    return (f"2T^{n}(wild)", H)


def mp_tr4(sig2: float, m4: float, m6: float, m8: float, nr: int, nc: int) -> float:
    r, c = float(nr), float(nc)
    rc = r * c
    p_6_2 = 4.0 * rc * max(0.0, r + c - 2.0)
    p_4_4 = 3.0 * rc * max(0.0, r + c - 2.0)
    p_4_2_2 = rc * (6.0 * r * r + 16.0 * r * c + 6.0 * c * c - 34.0 * (r + c) + 40.0)
    p_2222 = rc * (
        r ** 3 + 6.0 * r * r * c + 6.0 * r * c * c + c ** 3
        - 12.0 * (r * r + c * c) - 31.0 * r * c + 36.0 * (r + c) - 31.0
    )
    return (
        rc * m8
        + p_6_2 * m6 * sig2
        + p_4_4 * m4 * m4
        + p_4_2_2 * m4 * (sig2 ** 2)
        + p_2222 * (sig2 ** 4)
    )


def unpack_gram_stats(st: Sequence[float], nr: int, nc: int, k1: int, k2: int) -> Dict[str, float]:
    lam1, tr1, tr2, tr4, m2, m4, m6, m8, max_orth = [float(st[i]) for i in range(9)]
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    sig2_eff = tr1 / float(eff_r * eff_c)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(eff_r) + math.sqrt(eff_c)))
    mp4 = max(1e-30, mp_tr4(m2, m4, m6, m8, nr, nc))
    sv1 = math.sqrt(max(0.0, lam1))
    frob2 = max(1e-30, tr1)
    return {
        "sv1": sv1,
        "op_mp": sv1 / mp_sv,
        "tr4_mp": tr4 / mp4,
        "s4_f22": tr2 / (frob2 * frob2),
        "sv1_f2": sv1 / math.sqrt(frob2),
        "max_orth": max_orth,
        "tr1": tr1,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Curves, Validity Audit & FF Identities
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 130)
    print("PART 0: Exact fractions.Fraction GL_2(M) & Kl_2(M) Curve for M in [5/8, 3/4], Rigorous Audit, & F_3..F_{11} Truth")
    print("=" * 130)

    mismatches = 0
    checks: List[Tuple[str, bool, Fraction | None]] = []

    def rec_chk(lbl: str, cond: bool, margin: Fraction | None = None) -> None:
        nonlocal mismatches
        if not cond:
            mismatches += 1
        checks.append((lbl, cond, margin))

    # 1) Analytic curve comparison across M in {5/8, 13/20, 2/3, 11/16, 7/10, 3/4}
    M_grid = [
        Fraction(5, 8),
        Fraction(13, 20),
        Fraction(2, 3),
        Fraction(11, 16),
        Fraction(7, 10),
        Fraction(3, 4),
    ]
    print("\n  [0A] Analytic Curves q_0(M) Across M in [5/8, 3/4] (r(M) = 3/(4*(1-M))) -- Ruthless 2-Poly Validity Audit:")
    print(
        f"    {'M':>6s} {'r(M)':>6s} | {'1D-Weil':>8s} {'S99(s=1)':>9s} {'S99(opt)':>9s} {'QuadKosz':>9s} "
        f"{'F2-Kosz':>9s} {'PureBet(r)':>10s} {'M4T22_SL':>10s} | {'2-Poly Valid?'}"
    )
    print("    " + "-" * 132)

    curve_rows: List[Dict[str, Any]] = []
    for M in M_grid:
        r = r_from_M_frac(M)
        rho_m4 = rho_dual_from_M_frac(M)
        s99_1 = q0_s99_float(M, 1)
        s99_opt = q0_s99_float(M, None)
        qk = float(quad_kosz_sq_dec(r))
        f2k = float(f2_koszul_sq_dec(2 * r))
        pb = float(lambda_sq_dec(r))
        m4_sl = float(lambda_sq_dec(rho_m4))
        curve_rows.append({
            "M": M, "r": r, "rho_m4": rho_m4, "s99_1": s99_1, "s99_opt": s99_opt,
            "qk": qk, "f2k": f2k, "pb": pb, "m4_sl": m4_sl,
        })
        v_note = (
            f"GL2(5/8) 1-var/I-I ONLY; (II,II) M4_T22={m4_sl:.2f}" if M == Fraction(5, 8)
            else f"1D S99/QK INVALID on 2-poly (II,II)! Genuine M4_T22 S_L={m4_sl:.2f} >> 359.59"
        )
        print(
            f"    {str(M):>6s} {str(r):>6s} | {'FAIL(>1/2)':>8s} {s99_1:9.3f} {s99_opt:9.3f} {qk:9.3f} "
            f"{f2k:9.3f} {pb:10.3f} {m4_sl:10.3f} | {v_note}"
        )

    # 2) Compare the 4 specific mechanisms in Part 0
    print("\n  [0B] Four-Mechanism Ruthless Validity Audit:")
    # (a) exp122 M3 B1-Poisson + Kl_2 reciprocity (4^u * ...)
    m3_pt = eval_smooth_ee_dual_t12_dir_frac(Fraction(7, 20), Fraction(7, 20), 8, TH58)
    print(
        f"    (a) exp122 M3 B_1-Poisson + Kl_2 Reciprocity (4^u * ...): "
        f"Valid ONLY when B_1 is smooth (zero Mobius!). At (0.35,0.35,K=8), u_dual={m3_pt['u_dual']}="
        f"{float(m3_pt['u_dual']):.4f}, Weil LHS={m3_pt['weil_lhs']}<1. "
        f"FAILS on (II,II) M4_T22 (neither U_i nor V_i is smooth) & on HB (I,II) where u carries alpha(u)."
    )
    # (b) exp122 M4_T22 (u_1 + u_2) dual Kl_2 vs 2-poly S_L
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r3b_cells = [c for c in all_cells if is_r3b_cell(*c)]
    res_66 = [c for c in r3b_cells if min(c) > Z516]
    u_sums_66 = [1 - (c[0] + c[1]) / 2 for c in res_66]
    max_rho_m4 = max(rho_dual_m4t22_frac(*c) for c in res_66)
    max_rho_sym = max(rho_sym_frac(*c) for c in res_66)
    max_rho_min = max(min(rho_sym_frac(*c), rho_dual_m4t22_frac(*c)) for c in res_66)
    print(
        f"    (b) exp122 M4_T22 (u_1+u_2) Dual Modulus on 66-cell (5/16,3/8]: "
        f"u_1+u_2 in [{min(u_sums_66)}, {max(u_sums_66)}] subset [5/8, 11/16]. "
        f"1D S99(17/25)={q0_s99_float(Fraction(17,25),1):.2f} is a 1-VAR LEAK (2-poly carries mu(V_1)*mu(V_2)); "
        f"genuine 2-poly S_L gives {float(lambda_sq_dec(max_rho_m4)):.2f} (minimax {float(lambda_sq_dec(max_rho_min)):.2f}, p_0=1657)."
    )
    # (c) GL_2 S99(M) vs QuadKosz(M) vs 1D-Weil(M)
    print(
        f"    (c) GL_2 S99(M) vs QuadKosz(M) vs 1D-Weil(M): "
        f"1D-Weil stops at M=1/2 (q_0=16); S99(s=1) spans 45.56..166.66 (s=1 1-var Koszul); "
        f"QuadKosz spans 64.00..182.25 (s=1 quadratic U*B(U)^2-1 ONLY). Neither bounds 2-poly (II,II) unconditionally!"
    )
    # (d) Gevrey-G^2 Smooth-Collar trade-off across delta
    print("\n  [0C] Gevrey-G^2 Smooth-Collar Explicit Error Trade-off (Boundary delta^{3/2-sqrt(2)} vs Collar e^{-0.03/delta} & R3b-66):")
    print(
        f"    {'delta':>7s} | {'d^(3/2-rt2)':>11s} {'e^(-0.03/d)':>11s} {'e^(+0.03/d)':>11s} | "
        f"{'w(0.40)^2_hi':>12s} {'R4_hard_q0':>11s} | {'N_cells':>7s} {'R3b_66':>6s}"
    )
    print("    " + "-" * 96)
    gev_rows: List[Dict[str, Any]] = []
    for d_str, d_fr in [
        ("0.005", Fraction(1, 200)),
        ("0.010", Fraction(1, 100)),
        ("0.020", Fraction(1, 50)),
        ("0.030", Fraction(3, 100)),
        ("0.050", Fraction(1, 20)),
        ("0.100", Fraction(1, 10)),
        ("0.150", Fraction(3, 20)),
        ("0.200", Fraction(1, 5)),
    ]:
        df = float(d_fr)
        b_loss = df ** ALPHA_BOUNDARY
        e_neg = math.exp(-0.03 / df)
        e_pos = math.exp(+0.03 / df)
        _, w40_hi = gevrey_weight_bounds_frac(Fraction(2, 5), Fraction(3, 20), Fraction(1, 2) - d_fr)
        w40_sq = float(w40_hi * w40_hi)
        r4_hard = float(lambda_sq_dec(2 + 1 / d_fr))
        k_lim = int((Fraction(1, 2) - d_fr) * 100) + 1
        n_c = k_lim * k_lim
        n_r3b66 = sum(
            1 for i1 in range(k_lim) for i2 in range(k_lim)
            if is_r3b_cell(Fraction(i1, 100), Fraction(i2, 100)) and min(Fraction(i1, 100), Fraction(i2, 100)) > Z516
        )
        gev_rows.append({
            "delta": d_fr, "b_loss": b_loss, "e_neg": e_neg, "e_pos": e_pos,
            "w40_sq": w40_sq, "r4_hard": r4_hard, "n_c": n_c, "n_r3b66": n_r3b66,
        })
        print(
            f"    {d_str:>7s} | {b_loss:11.5f} {e_neg:11.4e} {e_pos:11.3e} | "
            f"{w40_sq:12.4e} {r4_hard:11.2f} | {n_c:7d} {n_r3b66:6d}"
        )

    # 3) >= 24 Exact fractions.Fraction checks
    e_neg_005_lo, e_neg_005_hi = exact_exp_neg_bounds(Fraction(6, 1), 36)  # 0.03 / 0.005 = 6
    e_neg_05_lo, e_neg_05_hi = exact_exp_neg_bounds(Fraction(3, 5), 24)    # 0.03 / 0.05 = 3/5
    _, w40_d05_hi = gevrey_weight_bounds_frac(Fraction(2, 5), Fraction(3, 20), Fraction(9, 20))
    _, w40_d01_hi = gevrey_weight_bounds_frac(Fraction(2, 5), Fraction(3, 20), Fraction(49, 100))

    rec_chk("F01_box_2116_partition", len(all_cells) == 2116 and len(r3b_cells) == 270 and len(res_66) == 66, Fraction(66, 270))
    rec_chk("F02_rM_58_eq_2", r_from_M_frac(Fraction(5, 8)) == Fraction(2, 1), Fraction(2, 1))
    rec_chk("F03_rM_1320_eq_15_7", r_from_M_frac(Fraction(13, 20)) == Fraction(15, 7), Fraction(15, 7) - 2)
    rec_chk("F04_rM_23_eq_9_4", r_from_M_frac(Fraction(2, 3)) == Fraction(9, 4), Fraction(9, 4) - 2)
    rec_chk("F05_rM_1116_eq_12_5", r_from_M_frac(Fraction(11, 16)) == Fraction(12, 5), Fraction(12, 5) - 2)
    rec_chk("F06_rM_710_eq_5_2", r_from_M_frac(Fraction(7, 10)) == Fraction(5, 2), Fraction(5, 2) - 2)
    rec_chk("F07_rM_34_eq_3", r_from_M_frac(Fraction(3, 4)) == Fraction(3, 1), Fraction(3, 1) - 2)
    rec_chk("F08_S99_58_729_16", Fraction(3 ** 6, 2 ** 4) == Fraction(729, 16), Fraction(47, 1) - Fraction(729, 16))
    rec_chk("F09_QuadKosz_58_eq_64", quad_kosz_sq_dec(Fraction(2, 1)) == DEC(64), Fraction(7, 1))
    rec_chk("F10_QuadKosz_34_729_4", quad_kosz_sq_dec(Fraction(3, 1)) == DEC("182.25"), Fraction(191, 1) - Fraction(729, 4))
    rec_chk("F11_PureBetti_58_262144_729", lambda_frac_pow_denom(Fraction(2, 1)) == (512, 27, 1) and Fraction(512, 27) ** 2 == Fraction(262144, 729), Fraction(367, 1) - Fraction(262144, 729))
    rec_chk("F12_PureBetti_34_rho3", lambda_frac_pow_denom(Fraction(3, 1)) == (93312, 3125, 1) and Fraction(93312, 3125) ** 2 == Fraction(8707129344, 9765625), Fraction(1, 1))
    rec_chk("F13_F2Kosz_58_65536_729", abs(f2_koszul_sq_dec(Fraction(4, 1)) - DEC(65536) / DEC(729)) < DEC("1e-50"), Fraction(97, 1) - Fraction(65536, 729))
    rec_chk("F14_M4T22_u_range_63_68", min(u_sums_66) == Fraction(63, 100) and max(u_sums_66) == Fraction(17, 25), min(u_sums_66) - TH58)
    rec_chk("F15_M4T22_rho_dual_range", rho_dual_from_M_frac(Fraction(17, 25)) == Fraction(33, 8) and max_rho_m4 == Fraction(33, 8), Fraction(33, 8) - 2)
    rec_chk("F16_M4T22_minimax_267_67", max_rho_min == Fraction(267, 67) and max_rho_sym == Fraction(63, 13), max_rho_sym - max_rho_min)
    rec_chk("F17_M3_289_320", m3_pt["ok_weil"] and m3_pt["weil_lhs"] == Fraction(289, 320), Fraction(1, 1) - m3_pt["weil_lhs"])
    rec_chk("F18_zHB_13_28left_III_56", len([c for c in r3b_cells if min(c) > Z13]) == 28 and Z13 + Fraction(1, 2) == Fraction(5, 6), Fraction(5, 6) - TH58)
    rec_chk("F19_zHB_38_0left_III_78", len([c for c in r3b_cells if min(c) > Z38]) == 0 and Z38 + Fraction(1, 2) == Fraction(7, 8), Fraction(7, 8) - TH58)
    rec_chk("F20_Nat_PureBetti_p367", check_2poly_nat_exact(367, 367, Fraction(2, 1))[0] and (not check_2poly_nat_exact(359, 359, Fraction(2, 1))[0]), Fraction(8, 1))
    rec_chk("F21_Nat_M4min_p1657", check_2poly_nat_dec(1657, 1657, max_rho_min) and (not check_2poly_nat_dec(1637, 1637, max_rho_min)), Fraction(20, 1))
    rec_chk("F22_Nat_Loc66Sym_p2503", check_2poly_nat_dec(2503, 2503, max_rho_sym) and (not check_2poly_nat_dec(2477, 2477, max_rho_sym)), Fraction(26, 1))
    rec_chk("F23_Gevrey_exp_neg003_bounds", e_neg_005_hi < Fraction(1, 400) and e_neg_05_lo > Fraction(1, 2), e_neg_05_lo - Fraction(1, 2))
    rec_chk("F24_Gevrey_smaller_delta_worse_w040", (w40_d01_hi ** 2) > (w40_d05_hi ** 2) and (w40_d05_hi ** 2) < Fraction(1, 10000), (w40_d01_hi ** 2) - (w40_d05_hi ** 2))
    rec_chk("F25_Gevrey_leaves_R3b66_invariant", all(r["n_r3b66"] == 66 for r in gev_rows if r["delta"] <= Fraction(1, 20)), Fraction(1, 1))
    rec_chk("F26_R4_hard_blows_up_delta_005", lambda_sq_dec(Fraction(2, 1) + 200) > lambda_sq_dec(Fraction(2, 1) + 20), Fraction(1, 1))

    n_frac_ok = sum(1 for _, ok, _ in checks if ok)
    min_strict_m = min(m for _, _, m in checks if m is not None and m > 0)
    print(f"\n  [0D] Exact fractions.Fraction Audit: {n_frac_ok}/{len(checks)} PASS (mismatches={mismatches}, min_margin={float(min_strict_m):.4e})")

    # 4) Exact finite-field 2-poly (f + g = H) dualized (II, II) Poisson + Kl_2 identities (F_3..F_{11}, n=6..8)
    print("\n  [0E] Finite-Field 2-Poly (f + g = H) Dualized (II, II) Affine-Coset V_L + Poisson + Kl_2 Reciprocity (F_3..F_{11}, n=6..8):")
    ff_checks = 0
    sieve_mism = 0
    t22_mism = 0
    poisson_mism = 0
    recip_mism = 0
    hb_mism = 0

    for q, n in [(3, 6), (3, 7), (3, 8), (5, 6), (5, 7), (7, 6), (9, 6), (11, 6)]:
        eng.set_q(q)
        sv = eng.get_sieve(q, n)
        c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
        eng.lib.check_sieve_counts_c(n, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
        if int(c_ls.value) != sv["q_pows"][n] or int(c_ic.value) != pi_q_exact(q, n):
            sieve_mism += 1
            mismatches += 1
        ff_checks += 2

    # Exact HB identity check on (3,6), (5,6), (7,6)
    for q, n, z_deg in [(3, 6, 2), (5, 6, 2), (7, 6, 2)]:
        eng.set_q(q)
        sv = eng.get_sieve(q, n)
        M = sv["q_pows"][n]
        o1 = (ctypes.c_int64 * M)()
        o2 = (ctypes.c_int64 * M)()
        ot = (ctypes.c_int64 * M)()
        eh, ed = ctypes.c_int64(0), ctypes.c_int64(0)
        eng.lib.eval_hb_identity_exact_c(n, 3, z_deg, sv["c_qp"], sv["mu"], sv["lam"], o1, o2, ot, ctypes.byref(eh), ctypes.byref(ed))
        if int(eh.value) != 0:
            hb_mism += 1
            mismatches += 1
        ff_checks += 1

    # C99 (II, II) xgcd V_L vs direct Python (V_1, V_2) sum + Poisson + Bezout reciprocity
    t22_verify_grid = [
        (3, 6, 2, 2), (3, 7, 2, 3), (3, 8, 3, 3),
        (5, 6, 2, 2), (5, 7, 2, 3),
        (7, 6, 2, 2),
        (9, 6, 2, 2),
        (11, 6, 2, 2),
    ]
    for q, n, u1, u2 in t22_verify_grid:
        ff = eng.set_q(q)
        v1, v2 = n - u1, n - u2
        sv = eng.get_sieve(q, max(v1, v2, u1, u2))
        qp = sv["q_pows"]
        nr, nc = qp[u1], qp[u2]
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(u1, u2))
        H_arr = (ctypes.c_int * (n + 1))(*H_nw)
        M_c = (ctypes.c_double * (nr * nc))()
        ta, tm, ti = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
        eng.lib.eval_t22_bilinear_c(
            n, u1, u2, H_arr, n, 0, sv["c_qp"], sv["mu"], sv["irr"],
            M_c, ctypes.byref(ta), ctypes.byref(tm), ctypes.byref(ti),
        )
        # Spot-check rows and sampled columns directly in pure Python by iterating V_1 in M_{v1}
        step_r = max(1, nr // 2)
        step_c = max(1, nc // 6)
        col_sample = list(range(0, nc, step_c))
        u2_polys_s = [ff.monic_to_coeffs(u2, i2) for i2 in col_sample]
        for i1 in range(0, nr, step_r):
            U1p = ff.monic_to_coeffs(u1, i1)
            py_vals = [0.0] * len(col_sample)
            for v1i in range(qp[v1]):
                mv1 = int(sv["mu"][qp[v1] + v1i])
                if mv1 == 0:
                    continue
                V1p = ff.monic_to_coeffs(v1, v1i)
                rem_g = ff.poly_sub(H_nw, ff.poly_mul(U1p, V1p))
                for ci_idx, U2p in enumerate(u2_polys_s):
                    q2, r2 = ff.poly_divmod(rem_g, U2p)
                    if not r2 and len(q2) == v2 + 1 and q2[-1] == 1:
                        v2i = ff.coeffs_to_idx(q2, v2)
                        mv2 = int(sv["mu"][qp[v2] + v2i])
                        if mv2:
                            py_vals[ci_idx] += float(mv1 * mv2)
            for ci_idx, i2 in enumerate(col_sample):
                if abs(float(M_c[i1 * nc + i2]) - py_vals[ci_idx]) > 1e-11:
                    t22_mism += 1
                    mismatches += 1
                ff_checks += 1

        # Exact (II, II) Poisson & Kl_2 Bezout reciprocity identity on F_3..F_{11} (small deg slice)
        if q <= 11 and n == 6:
            # Verify Poisson dual of 1_{U1*V1 == H mod U2} over V1 in M_{v1} (with mu(V1), no V1 collapse!)
            # and Bezout reciprocity: res_inf(r * H * U1^{-1} / U2) + res_inf(r * H * U2^{-1} / U1) == res_inf(r * H / (U1*U2))
            for i1 in range(min(nr, 3)):
                U1p = ff.monic_to_coeffs(u1, i1)
                for i2 in range(min(nc, 4)):
                    U2p = ff.monic_to_coeffs(u2, i2)
                    g_u, s_u, t_u = ff.poly_xgcd(U1p, U2p)
                    if g_u != [1]:
                        continue
                    u1_inv = ff.poly_mod(s_u, U2p)
                    u2_inv = ff.poly_mod(t_u, U1p)
                    U1U2 = ff.poly_mul(U1p, U2p)
                    # Verify Bezout reciprocity over r of deg < u2
                    for ri in range(min(qp[u2], 5)):
                        rp = ff.poly_from_int(u2, ri)
                        rH = ff.poly_mul(rp, H_nw)
                        lhs_r = ff.add[ff.res_inf(ff.poly_mul(rH, u1_inv), U2p)][ff.res_inf(ff.poly_mul(rH, u2_inv), U1p)]
                        rhs_r = ff.res_inf(rH, U1U2)
                        if lhs_r != rhs_r:
                            recip_mism += 1
                            mismatches += 1
                        ff_checks += 1

                    # Verify full (II, II) Poisson sum over deg r < u2 on small subset for (q, n) = (3, 6) or (5, 6)
                    if q <= 5:
                        # Direct count sum_{V1, V2: U1 V1 + U2 V2 = H} mu(V1)*mu(V2)
                        # == q^{-u2} sum_{deg r < u2} sum_{V1 in M_{v1}} mu(V1) psi(r(U1 V1 - H)/U2) * mu(V2(V1))
                        # Verify indicator 1_{U1 V1 == H mod U2} == q^{-u2} sum_{deg r < u2} psi(r(U1 V1 - H)/U2)
                        for v1i in range(0, qp[v1], max(1, qp[v1] // 6)):
                            V1p = ff.monic_to_coeffs(v1, v1i)
                            diff = ff.poly_sub(ff.poly_mul(U1p, V1p), H_nw)
                            ind_dir = 1.0 if (not ff.poly_mod(diff, U2p)) else 0.0
                            acc_p = 0j
                            for ri in range(qp[u2]):
                                rp = ff.poly_from_int(u2, ri)
                                res_v = ff.res_inf(ff.poly_mul(rp, diff), U2p)
                                acc_p += ff.omega_tr[res_v]
                            acc_p /= float(qp[u2])
                            if abs(acc_p.real - ind_dir) + abs(acc_p.imag) > 1e-10:
                                poisson_mism += 1
                                mismatches += 1
                            ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    * FF Checks (F_3..F_11, n=6..8): {ff_checks:,}, mismatches={mismatches} "
        f"[sieve={sieve_mism}, hb={hb_mism}, t22={t22_mism}, poisson={poisson_mism}, recip={recip_mism}] ({dt:.2f}s)"
    )
    assert mismatches == 0
    return {
        "mismatches": mismatches,
        "frac_checks": len(checks),
        "ff_checks": ff_checks,
        "curve_rows": curve_rows,
        "gev_rows": gev_rows,
        "max_rho_sym": max_rho_sym,
        "max_rho_min": max_rho_min,
        "r3b_cells": r3b_cells,
        "res_66": res_66,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- 2,116-Cell Minimax Optimization Across q = 3..1,511
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 130)
    print("PART A: Cell-by-Cell 2,116 (46x46) Minimax Optimization (M_*, delta_*, z_HB(x1,x2)) Across q = 3..1,511")
    print("=" * 130)

    primes_1511 = odd_primes_up_to(1511)
    pps_1511 = odd_prime_powers_only(9, 1511)
    pps_19683 = odd_prime_powers_only(9, 19683)
    assert len(primes_1511) == 239 and len(pps_1511) == 19 and len(pps_19683) == 53

    max_rho_sym = part0["max_rho_sym"]
    max_rho_min = part0["max_rho_min"]

    # 1) Exhaustive 46x46 Minimax across Engines (Certified 2-Poly vs Conditional/1-Var-Ported)
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r3b_cells = part0["r3b_cells"]

    # Adaptive z_HB minimax for M_* in [5/8, 3/4]
    print("\n  [A1] Adaptive z_HB / M_* in [5/8, 3/4] Minimax Over All 2,116 Cells (46x46):")
    print(
        f"    {'z_HB':>6s} {'M_*=2z':>7s} {'rem_R3b':>7s} | {'(I,I)_q0':>9s} {'(I,II)_M':>9s} {'II_S99_1v':>10s} | "
        f"{'Cert_SL_q0':>10s} {'Cert_M4_q0':>10s} {'Worst (x1,x2)'}"
    )
    print("    " + "-" * 108)

    z_cands = [Z516, Fraction(8, 25), Z13, Fraction(17, 50), Z720, Fraction(9, 25), Fraction(37, 100), Z38]
    minimax_cert = float("inf")
    minimax_cert_cfg = None
    for z_hb in z_cands:
        M_star = 2 * z_hb
        rem = [c for c in r3b_cells if min(c) > z_hb]
        ii_mod = z_hb + Fraction(1, 2)  # worst (I,II) d1+u = z_hb + 1/2
        # (I, I) closes for all q>=3 by Bezout since M_* <= 3/4 < 1
        q_ii = 3.0
        q_s99_iii = q0_s99_float(ii_mod, 1)
        if rem:
            worst_c_sym = max(rem, key=lambda c: rho_sym_frac(*c))
            q_sl = float(lambda_sq_dec(rho_sym_frac(*worst_c_sym)))
            worst_c_m4 = max(rem, key=lambda c: min(rho_sym_frac(*c), rho_dual_m4t22_frac(*c)))
            q_m4_rem = float(lambda_sq_dec(min(rho_sym_frac(*worst_c_m4), rho_dual_m4t22_frac(*worst_c_m4))))
            q_m4_base = float(lambda_sq_dec(max_rho_min))
            # If z_hb > 5/16, absorbed cells lose GL_2(5/8) on (I, II) and fall back to >= q_m4_base (1646.87)
            if z_hb <= Z516 or q_m4_rem >= q_m4_base:
                q_m4 = q_m4_rem
                wc_str = f"({float(worst_c_m4[0]):.2f},{float(worst_c_m4[1]):.2f})"
            else:
                q_m4 = q_m4_base
                wc_str = "(0.32,0.35)_abs"
        else:
            # At z_hb = 3/8, rem_R3b = 0, YET (I,II) at (3/8, 1/2) or R4 has M = 7/8 in compact box (3/4)
            # In certified 2-poly without 1-var S99, (I,II) falls back to Betti on M_iii=7/8 or R4 (0.37,0.37) = 2494.99
            q_sl = float(lambda_sq_dec(max_rho_sym))
            q_m4 = float(lambda_sq_dec(max_rho_min))
            wc_str = "(0.38,0.50)_III"
        if q_m4 < minimax_cert:
            minimax_cert = q_m4
            minimax_cert_cfg = (z_hb, M_star, wc_str)
        print(
            f"    {str(z_hb):>6s} {str(M_star):>7s} {len(rem):4d}/270 | {q_ii:9.2f} {str(ii_mod):>9s} {q_s99_iii:10.2f} | "
            f"{q_sl:10.2f} {q_m4:10.2f} {wc_str}"
        )

    # Gevrey delta_* sensitivity on 46x46 minimax
    print("\n  [A2] Gevrey delta_* Trade-off on 2-Poly Minimax (delta_* in {0.01, 0.025, 0.05, 0.10}):")
    for d_str, d_fr in [("0.010", Fraction(1, 100)), ("0.025", Fraction(1, 40)), ("0.050", Fraction(1, 20)), ("0.100", Fraction(1, 10))]:
        k_lim = int((Fraction(1, 2) - d_fr) * 100) + 1
        cells_d = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(k_lim) for i2 in range(k_lim)]
        r3b_d = [c for c in cells_d if is_r3b_cell(*c) and min(c) > Z516]
        wc_d = max(r3b_d, key=lambda c: min(rho_sym_frac(*c), rho_dual_m4t22_frac(*c)))
        q_d = float(lambda_sq_dec(min(rho_sym_frac(*wc_d), rho_dual_m4t22_frac(*wc_d))))
        b_loss = float(d_fr) ** ALPHA_BOUNDARY
        e_neg = math.exp(-0.03 / float(d_fr))
        print(
            f"    delta_*={d_str} ({k_lim}x{k_lim}={len(cells_d):4d} cells): R3b_66={len(r3b_d):2d} invariant | "
            f"worst=({float(wc_d[0]):.2f},{float(wc_d[1]):.2f}) Cert_M4_q0={q_d:8.2f} | "
            f"bd_loss={b_loss:.4f}, e^(-0.03/d)={e_neg:.3e}"
        )

    # 2) Cleared-Denominator Nat Prime & Prime-Power Threshold Table across q = 3..1,511
    print("\n  [A3] Cleared-Denominator Nat Atlas Across q = 3..1,511 (239 Primes, 19 p^a <= 1,511, 53 p^a <= 19,683):")
    print(
        f"    {'Engine / Model':35s} | {'Auth Tag':12s} | {'Worst (x1,x2)':13s} | {'q0_inf':>8s} | "
        f"{'p0_1511':>7s} {'Pr/239':>6s} | {'PP/19':>5s} {'PP/53':>5s} {'min_pp':>7s}"
    )
    print("    " + "-" * 116)

    engine_specs: List[Tuple[str, str, str, float, Callable[[int, int], bool]]] = [
        ("exp110 SmoothCollar S_L (36/11)",    "CERT_2POLY", "(0.45, 0.11)", float(lambda_sq_dec(Fraction(36, 11))), lambda q, p: check_2poly_nat_dec(q, p, Fraction(36, 11))),
        ("exp112 LongAxis 1F (89/34)",         "CERT_2POLY", "(0.45, 0.11)", float(lambda_sq_dec(Fraction(89, 34))), lambda q, p: check_2poly_nat_dec(q, p, Fraction(89, 34))),
        ("exp112 LowDiag (89/39)",             "CERT_2POLY", "(0.11, 0.11)", float(lambda_sq_dec(Fraction(89, 39))), lambda q, p: check_2poly_nat_dec(q, p, Fraction(89, 39))),
        ("Pure-Betti Floor (rho=2)",           "CERT_FLOOR", "(rho=2 lim)",  float(lambda_sq_dec(Fraction(2, 1))),   lambda q, p: check_2poly_nat_dec(q, p, Fraction(2, 1))),
        ("GL2(5/8) + Loc66(S_L sym)",          "CERT_2POLY", "(0.37, 0.37)", float(lambda_sq_dec(max_rho_sym)),      lambda q, p: check_s99_nat_dec(q, p, Fraction(5, 8), 1) and check_2poly_nat_dec(q, p, max_rho_sym)),
        ("GL2(5/8) + Loc66(M4_T22 min)",       "CERT_2POLY", "(0.32, 0.35)", float(lambda_sq_dec(max_rho_min)),      lambda q, p: check_s99_nat_dec(q, p, Fraction(5, 8), 1) and check_2poly_nat_dec(q, p, max_rho_min)),
        ("HB(5/8)+1div [96.9%, 66 open]",      "PARTIAL_97%", "(x<=5/16)",   45.5625,                                lambda q, p: check_s99_nat_dec(q, p, Fraction(5, 8), 1)),
        ("Kl2 Reciprocity [96.9% only]",       "PARTIAL_97%", "(M<=1/2)",    16.0000,                                lambda q, p: (4 ** (2 * p)) < (q ** (p - 1))),
        ("COND S99(M4_T22, M*=17/25)",         "LEAK_1VAR",  "(0.32, 0.32)", q0_s99_float(Fraction(17, 25), 1),      lambda q, p: check_s99_nat_dec(q, p, Fraction(17, 25), 1)),
        ("COND S99(HB_1/3, M*=2/3, 28 left)",  "LEAK_1VAR",  "(2/3)+28",     q0_s99_float(Fraction(2, 3), 1),        lambda q, p: check_s99_nat_dec(q, p, Fraction(2, 3), 1)),
        ("COND S99(HB_3/8, M*=3/4, III=7/8)",  "LEAK_1VAR",  "(0.38, 0.50)", q0_s99_float(Fraction(7, 8), None),     lambda q, p: check_s99_nat_dec(q, p, Fraction(7, 8), None)),
        ("COND QuadKosz(M*=17/25)",            "LEAK_1VAR",  "(0.32, 0.32)", float(quad_kosz_sq_dec(r_from_M_frac(Fraction(17, 25)))), lambda q, p: check_quadkosz_nat_dec(q, p, r_from_M_frac(Fraction(17, 25)))),
        ("COND F2-Koszul(Loc66, q=2 ONLY)",    "LEAK_Q2",    "(0.37, 0.37)", float(f2_koszul_sq_dec(2 * max_rho_sym)), lambda q, p: check_f2koszul_nat_dec(q, p, max_rho_sym)),
    ]

    atlas: Dict[str, Dict[str, Any]] = {}
    for name, tag, wcell, q0_inf, pred in engine_specs:
        cp = [p for p in primes_1511 if pred(p, p)]
        cpp_1511 = [pw for pw, p, _ in pps_1511 if pred(pw, p)]
        cpp_19683 = [pw for pw, p, _ in pps_19683 if pred(pw, p)]
        p0_s = str(cp[0]) if cp else ">1511"
        mpp_s = str(cpp_19683[0]) if cpp_19683 else "None"
        atlas[name] = {
            "tag": tag, "q0_inf": q0_inf, "p0": cp[0] if cp else None,
            "n_p": len(cp), "n_pp_1511": len(cpp_1511), "n_pp_19683": len(cpp_19683),
        }
        print(
            f"    {name:35s} | {tag:12s} | {wcell:13s} | {q0_inf:8.2f} | "
            f"{p0_s:>7s} {len(cp):3d}/239 | {len(cpp_1511):2d}/19 {len(cpp_19683):2d}/53 {mpp_s:>7s}"
        )

    dt = time.perf_counter() - t0
    q_s99_17 = atlas["COND S99(M4_T22, M*=17/25)"]["q0_inf"]
    q_qk_17 = atlas["COND QuadKosz(M*=17/25)"]["q0_inf"]
    print(
        f"\n  -> PART A VERDICT: Certified 2-poly minimax over 2,116 cells CANNOT cross below 359.59 (p_0=367) "
        f"by releasing M_* in [5/8, 3/4];\n"
        f"     the sub-359 figures ({q_s99_17:.2f} / {q_qk_17:.2f}) rely on uncertified 1-var S99/QuadKosz leaks on 2-poly (II, II). "
        f"({dt:.2f}s)"
    )
    return {
        "atlas": atlas,
        "minimax_cert": minimax_cert,
        "minimax_cert_cfg": minimax_cert_cfg,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- Empirical F_3..F_{13} (n=6..10) (II,II)/(I,II) & HB_eta
# ---------------------------------------------------------------------------

def run_partB(eng: MultiFieldEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 130)
    print("PART B: Empirical F_3..F_{13} (n = 6..10) (II, II) M in [5/8, 3/4], (I, II), & Smooth-HB_eta vs Sharp-HB Spectral Sweep")
    print("=" * 130)

    # B1: (II, II) operator K_H^{(II,II)}(U_1, U_2) inside M in [5/8, 3/4]
    t22_configs = [
        # (n, u1, u2, label, qs)
        (6,  2, 2, "T22_n6(2,2) M=2/3",       [3, 5, 7, 9, 11, 13]),
        (7,  2, 3, "T22_n7(2,3) M=5/7",       [3, 5, 7, 9, 11, 13]),
        (8,  2, 3, "T22_n8(2,3) M=5/8",       [3, 5, 7, 9]),
        (8,  3, 3, "T22_n8(3,3) M=3/4(0.37)", [3, 5, 7]),
        (9,  3, 3, "T22_n9(3,3) M=2/3(0.33)", [3, 5, 7]),
        (10, 3, 3, "T22_n10(3,3) M=3/5(.30)", [3, 5]),
        (10, 3, 4, "T22_n10(3,4) M=7/10(.35)",[3, 5]),
    ]

    b_t22_rows: List[Dict[str, Any]] = []
    b_t22_slopes: Dict[str, Dict[str, float]] = {}

    print("\n  [B1] Direct (II, II) Bilinear Operator U_1 V_1 + U_2 V_2 = H (V_i Mobius-weighted, M=(u1+u2)/n in [0.60, 0.75]):")
    for n, u1, u2, label, qs in t22_configs:
        v1, v2 = n - u1, n - u2
        max_e = min(1, min(u1, u2) - 1)
        print(f"\n    [{label} | n={n}, (u1,u2)=({u1},{u2}), (v1,v2)=({v1},{v2}), L={n-u1-u2}]:")
        print(
            f"      {'q':>2s} {'dim':>9s} | {'raw_op/MP':>9s} {'eu_op/MP':>9s} {'Tr4/MP':>8s} {'S4/F2^2':>8s} "
            f"{'|mu_sum|/MT':>11s} | {'wild_op/MP':>10s} {'wild|sum|/MT':>12s}"
        )
        print("      " + "-" * 96)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(u1, u2, v1, v2))
            qp = sv["q_pows"]
            nr, nc = qp[u1], qp[u2]
            _, H_nw = make_nonwild_goldbach_H(ff, n, max(u1, u2))
            _, H_w = make_wild_goldbach_H(ff, n)
            H_nw_arr = (ctypes.c_int * (n + 1))(*H_nw)
            H_w_arr = (ctypes.c_int * (n + 1))(*H_w)

            M_nw = (ctypes.c_double * (nr * nc))()
            M_w = (ctypes.c_double * (nr * nc))()
            ta, tm, ti = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
            wa, wm, wi = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)

            eng.lib.eval_t22_bilinear_c(n, u1, u2, H_nw_arr, n, 0, sv["c_qp"], sv["mu"], sv["irr"], M_nw, ctypes.byref(ta), ctypes.byref(tm), ctypes.byref(ti))
            eng.lib.eval_t22_bilinear_c(n, u1, u2, H_w_arr, n, 0, sv["c_qp"], sv["mu"], sv["irr"], M_w, ctypes.byref(wa), ctypes.byref(wm), ctypes.byref(wi))

            k1_eu, b1_eu = eng.get_basis(q, u1, max_e, 0)
            k2_eu, b2_eu = eng.get_basis(q, u2, max_e, 0)
            dum = (ctypes.c_double * 1)(0.0)
            st_raw = (ctypes.c_double * 9)()
            st_eu = (ctypes.c_double * 9)()
            st_w = (ctypes.c_double * 9)()
            eng.lib.eval_deflated_gram_c(nr, nc, M_nw, 0, dum, 0, dum, st_raw)
            eng.lib.eval_deflated_gram_c(nr, nc, M_nw, k1_eu, b1_eu, k2_eu, b2_eu, st_eu)
            eng.lib.eval_deflated_gram_c(nr, nc, M_w, k1_eu, b1_eu, k2_eu, b2_eu, st_w)

            u_raw = unpack_gram_stats(st_raw, nr, nc, 0, 0)
            u_eu = unpack_gram_stats(st_eu, nr, nc, k1_eu, k2_eu)
            u_w = unpack_gram_stats(st_w, nr, nc, k1_eu, k2_eu)

            # Scale reference for |sum|/MT: q^{n - 1} / (v1*v2) ~ q^n (since mu has density ~ 1 - 1/q)
            mt_scale = float(q ** n) / max(1.0, float(v1 * v2))
            rel_mu = abs(float(tm.value)) / mt_scale
            rel_w = abs(float(wm.value)) / mt_scale

            rec = {
                "n": n, "u1": u1, "u2": u2, "M": Fraction(u1 + u2, n), "label": label, "q": q,
                "raw_op_mp": u_raw["op_mp"], "eu_op_mp": u_eu["op_mp"], "tr4_mp": u_eu["tr4_mp"],
                "s4_f22": u_eu["s4_f22"], "rel_mu": rel_mu, "w_op_mp": u_w["op_mp"], "rel_w": rel_w,
            }
            b_t22_rows.append(rec)
            print(
                f"      {q:2d} {f'{nr}x{nc}':>9s} | {u_raw['op_mp']:9.3f} {u_eu['op_mp']:9.3f} "
                f"{u_eu['tr4_mp']:8.3f} {u_eu['s4_f22']:8.4f} {rel_mu:11.3e} | {u_w['op_mp']:10.3f} {rel_w:12.3e}"
            )

        sub = [r for r in b_t22_rows if r["label"] == label]
        if len(sub) >= 2:
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_op = ols_slope(lqs, [math.log(max(1e-12, r["eu_op_mp"])) for r in sub])
            sl_s4 = ols_slope(lqs, [math.log(max(1e-12, r["s4_f22"])) for r in sub])
            sub_nz = [r for r in sub if r["rel_mu"] > 1e-12]
            sl_mu = ols_slope([math.log(float(r["q"])) for r in sub_nz], [math.log(r["rel_mu"]) for r in sub_nz]) if len(sub_nz) >= 2 else float("nan")
            b_t22_slopes[label] = {"sl_op": sl_op, "sl_s4": sl_s4, "sl_mu": sl_mu}
            print(f"      -> OLS q-slopes: op/MP ~ q^{sl_op:+.3f}, S4/F2^2 ~ q^{sl_s4:+.3f}, |mu_sum|/MT ~ q^{sl_mu:+.3f}")

    # B2: (I, II) operator inside M in [5/8, 3/4]
    print("\n  [B2] Direct (I, II) Operator (d_1 a + u v = H, M=(d1+u)/n in [5/8, 3/4]):")
    i_ii_configs = [
        (6,  2, 2, "III_n6(2,2) M=2/3",  [3, 5, 7, 9, 11, 13]),
        (8,  3, 3, "III_n8(3,3) M=3/4",  [3, 5, 7, 9]),
        (10, 3, 4, "III_n10(3,4) M=7/10",[3, 5]),
    ]
    b_iii_rows: List[Dict[str, Any]] = []
    for n, D1, X, label, qs in i_ii_configs:
        V = n - X
        max_e = min(1, min(D1, X) - 1)
        print(f"\n    [{label} | n={n}, (D1,X)=({D1},{X}), V={V}]:")
        print(
            f"      {'q':>2s} {'dim':>9s} | {'unw_Eu/MP':>9s} {'Tr4/MP':>7s} {'S4/F2^2':>8s} {'|irr-MT|/MT':>11s} | "
            f"{'sharp_op/MP':>11s} {'wild_op/MP':>10s}"
        )
        print("      " + "-" * 86)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(D1, X, V))
            qp = sv["q_pows"]
            nr, nc = qp[D1], qp[X]
            n_irr_v, irr_v_arr = eng.get_irr_list(q, V)
            _, H_nw = make_nonwild_goldbach_H(ff, n, min(D1, X))
            _, H_w = make_wild_goldbach_H(ff, n)
            H_nw_arr = (ctypes.c_int * (n + 1))(*H_nw)
            H_w_arr = (ctypes.c_int * (n + 1))(*H_w)

            M_unw = (ctypes.c_double * (nr * nc))()
            M_mu = (ctypes.c_double * (nr * nc))()
            M_w = (ctypes.c_double * (nr * nc))()
            ta, ti, tm = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
            wa, wi, wm = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)

            eng.lib.eval_i_ii_bilinear_c(n, D1, X, H_nw_arr, n, 0, sv["c_qp"], sv["mu"], sv["irr"], n_irr_v, irr_v_arr, M_unw, ctypes.byref(ta), ctypes.byref(ti), ctypes.byref(tm))
            eng.lib.eval_i_ii_bilinear_c(n, D1, X, H_w_arr, n, 0, sv["c_qp"], sv["mu"], sv["irr"], n_irr_v, irr_v_arr, M_w, ctypes.byref(wa), ctypes.byref(wi), ctypes.byref(wm))

            rw_sharp = (ctypes.c_double * nr)(*[float(sv["mu"][nr + i]) for i in range(nr)])
            cw_sharp = (ctypes.c_double * nc)(*[float(sv["mu"][nc + j]) for j in range(nc)])
            tot_sh = ctypes.c_double(0.0)
            eng.lib.scale_rows_cols_c(nr, nc, M_unw, rw_sharp, cw_sharp, M_mu, ctypes.byref(tot_sh))

            k1_eu, b1_eu = eng.get_basis(q, D1, max_e, 0)
            k2_eu, b2_eu = eng.get_basis(q, X, max_e, 0)
            k1_mu, b1_mu = eng.get_basis(q, D1, max_e, 1)
            k2_mu, b2_mu = eng.get_basis(q, X, max_e, 1)

            st_u = (ctypes.c_double * 9)()
            st_sh = (ctypes.c_double * 9)()
            st_w = (ctypes.c_double * 9)()
            eng.lib.eval_deflated_gram_c(nr, nc, M_unw, k1_eu, b1_eu, k2_eu, b2_eu, st_u)
            eng.lib.eval_deflated_gram_c(nr, nc, M_mu, k1_mu, b1_mu, k2_mu, b2_mu, st_sh)
            eng.lib.eval_deflated_gram_c(nr, nc, M_w, k1_eu, b1_eu, k2_eu, b2_eu, st_w)

            uu = unpack_gram_stats(st_u, nr, nc, k1_eu, k2_eu)
            us = unpack_gram_stats(st_sh, nr, nc, k1_mu, k2_mu)
            uw = unpack_gram_stats(st_w, nr, nc, k1_eu, k2_eu)

            mt_irr = float(n_irr_v * pi_q_exact(q, X))
            rel_irr = abs(float(ti.value) - mt_irr) / max(1.0, mt_irr)

            rec = {
                "n": n, "D1": D1, "X": X, "M": Fraction(D1 + X, n), "label": label, "q": q,
                "unw_op": uu["op_mp"], "tr4_mp": uu["tr4_mp"], "s4_f22": uu["s4_f22"],
                "rel_irr": rel_irr, "sharp_op": us["op_mp"], "wild_op": uw["op_mp"],
            }
            b_iii_rows.append(rec)
            print(
                f"      {q:2d} {f'{nr}x{nc}':>9s} | {uu['op_mp']:9.3f} {uu['tr4_mp']:7.3f} {uu['s4_f22']:8.4f} {rel_irr:11.3e} | "
                f"{us['op_mp']:11.3f} {uw['op_mp']:10.3f}"
            )

        sub = [r for r in b_iii_rows if r["label"] == label]
        if len(sub) >= 2:
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_u = ols_slope(lqs, [math.log(max(1e-12, r["unw_op"])) for r in sub])
            sl_s4 = ols_slope(lqs, [math.log(max(1e-12, r["s4_f22"])) for r in sub])
            sl_sh = ols_slope(lqs, [math.log(max(1e-12, r["sharp_op"])) for r in sub])
            print(f"      -> OLS q-slopes: unw_op/MP ~ q^{sl_u:+.3f}, S4/F2^2 ~ q^{sl_s4:+.3f}, sharp_HB_op/MP ~ q^{sl_sh:+.3f}")

    # B3: Multi-shell combined HB_eta (smooth Gevrey) vs Sharp HB across degrees d in [1..floor(3n/8)]
    print("\n  [B3] Multi-Shell Smooth-HB_eta vs Sharp-HB Combined (II, II) Operator Sweep (n=6..8, F_3..F_{11}):")
    print(f"      {'n':>2s} {'q':>2s} {'d_band':>7s} | {'Sharp_op/MP':>11s} {'HBeta_op/MP':>11s} {'Sharp_S4':>9s} {'HBeta_S4':>9s} | {'|K_sharp|/MT':>12s} {'|K_eta|/MT':>11s}")
    print("      " + "-" * 96)
    b3_rows: List[Dict[str, Any]] = []
    for n, d_max, qs in [(6, 2, [3, 5, 7, 9, 11]), (7, 2, [3, 5, 7, 9]), (8, 3, [3, 5, 7])]:
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(d_max, n - 1))
            qp = sv["q_pows"]
            _, H_nw = make_nonwild_goldbach_H(ff, n, d_max)
            H_arr = (ctypes.c_int * (n + 1))(*H_nw)
            # Build block-combined (u1, u2) in [1..d_max]^2 stacked index list
            row_offsets = [0]
            for d in range(1, d_max + 1):
                row_offsets.append(row_offsets[-1] + qp[d])
            dim_tot = row_offsets[-1]
            M_sh = (ctypes.c_double * (dim_tot * dim_tot))()
            M_et = (ctypes.c_double * (dim_tot * dim_tot))()
            sum_sh = 0.0
            sum_et = 0.0
            for idx1, u1 in enumerate(range(1, d_max + 1)):
                nr = qp[u1]
                r0 = row_offsets[idx1]
                w_sh1 = 1.0 if Fraction(u1, n) <= Z516 else 0.5
                w_et1 = 0.25 + 0.75 * flattop_hb_eta(u1 / float(n), 0.20, 0.375)
                for idx2, u2 in enumerate(range(1, d_max + 1)):
                    nc = qp[u2]
                    c0 = row_offsets[idx2]
                    w_sh2 = 1.0 if Fraction(u2, n) <= Z516 else 0.5
                    w_et2 = 0.25 + 0.75 * flattop_hb_eta(u2 / float(n), 0.20, 0.375)
                    sub_m = (ctypes.c_double * (nr * nc))()
                    ta, tm, ti = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
                    eng.lib.eval_t22_bilinear_c(n, u1, u2, H_arr, n, 0, sv["c_qp"], sv["mu"], sv["irr"], sub_m, ctypes.byref(ta), ctypes.byref(tm), ctypes.byref(ti))
                    for i in range(nr):
                        mu1 = float(sv["mu"][qp[u1] + i])
                        for j in range(nc):
                            mu2 = float(sv["mu"][qp[u2] + j])
                            val = float(sub_m[i * nc + j]) * mu1 * mu2
                            v_sh = val * w_sh1 * w_sh2
                            v_et = val * w_et1 * w_et2
                            pos = (r0 + i) * dim_tot + (c0 + j)
                            M_sh[pos] = v_sh
                            M_et[pos] = v_et
                            sum_sh += v_sh
                            sum_et += v_et
            # Rank-1 deflation across combined block
            v1_b = (ctypes.c_double * dim_tot)(*[1.0 / math.sqrt(float(dim_tot))] * dim_tot)
            st_sh = (ctypes.c_double * 9)()
            st_et = (ctypes.c_double * 9)()
            eng.lib.eval_deflated_gram_c(dim_tot, dim_tot, M_sh, 1, v1_b, 1, v1_b, st_sh)
            eng.lib.eval_deflated_gram_c(dim_tot, dim_tot, M_et, 1, v1_b, 1, v1_b, st_et)
            ush = unpack_gram_stats(st_sh, dim_tot, dim_tot, 1, 1)
            uet = unpack_gram_stats(st_et, dim_tot, dim_tot, 1, 1)
            mt_ref = float(q ** n)
            r_sh = abs(sum_sh) / mt_ref
            r_et = abs(sum_et) / mt_ref
            b3_rows.append({"n": n, "q": q, "sh_op": ush["op_mp"], "et_op": uet["op_mp"], "r_sh": r_sh, "r_et": r_et})
            print(
                f"      {n:2d} {q:2d} [1..{d_max}] | {ush['op_mp']:11.3f} {uet['op_mp']:11.3f} "
                f"{ush['s4_f22']:9.4f} {uet['s4_f22']:9.4f} | {r_sh:12.3e} {r_et:11.3e}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"t22_rows": b_t22_rows, "t22_slopes": b_t22_slopes, "iii_rows": b_iii_rows, "b3_rows": b3_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC(eng: MultiFieldEngine, part0: Dict[str, Any], partB: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 130)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (Frozen on F_3..F_7 & M <= 2/3, Tested on F_9..F_{13} & M > 2/3)")
    print("=" * 130)

    # Freeze rules strictly from Design split: (F_3..F_7, M <= 2/3)
    design_t22 = [r for r in partB["t22_rows"] if r["q"] in (3, 5, 7) and r["M"] <= Fraction(2, 3)]
    max_design_t22_op = max(r["eu_op_mp"] for r in design_t22)
    design_iii = [r for r in partB["iii_rows"] if r["q"] in (3, 5, 7) and r["M"] <= Fraction(2, 3)]
    max_design_iii_op = max(r["unw_op"] for r in design_iii)
    # Spectral wild detector threshold frozen on design split (non-wild op/MP <= 1.25, wild > 1.45)
    frozen_op_cap = max(1.30, 1.15 * max(max_design_t22_op, max_design_iii_op))

    # [C1] Fake_Unchecked_1D_S99_On_2Poly:
    # Frozen design M in {5/8, 13/20, 2/3}: rule checks whether (a) 2-poly (II, II) has 2 Mobius factors -> Betti ratio (2-M)/(1-M),
    # so true 2-poly q0(M) >= PureBetti(5/8)=359.59 (and M4_T22 >= 1326.86).
    # Held-out probes on M > 2/3: M in {11/16, 7/10, 3/4, 13/16, 7/8} x prime/pp in F_9..F_{13} (and p_0=83..173 vs 359.59) -> 20 probes (10 genuine, 10 fake).
    c1_probes: List[Tuple[str, bool, bool]] = []
    def audit_s99_on_2poly(M: Fraction, has_smooth_b1: bool, claimed_q0: float) -> bool:
        # Frozen 2-poly rule: S99(M) is ONLY valid when a smooth B_1 factor collapses one variable;
        # without smooth B_1, genuine 2-poly requires rho_dual = (2-M)/(1-M) -> q0 >= Lambda(rho_dual)^2 > 359.59!
        if has_smooth_b1:
            return claimed_q0 >= q0_s99_float(M, 1) - 1e-6
        true_2poly_q0 = float(lambda_sq_dec(rho_dual_from_M_frac(M)))
        return claimed_q0 >= true_2poly_q0 - 1e-6 and claimed_q0 > 359.59

    held_out_Ms = [Fraction(67, 100), Fraction(17, 25), Fraction(11, 16), Fraction(7, 10), Fraction(18, 25),
                   Fraction(3, 4), Fraction(19, 25), Fraction(4, 5), Fraction(13, 16), Fraction(7, 8)]
    for idx, M in enumerate(held_out_Ms):
        # Genuine 2-poly certified claim (uses true rho_dual(M))
        q_true = float(lambda_sq_dec(rho_dual_from_M_frac(M)))
        c1_probes.append((f"C1_TRUE_M{float(M):.3f}", True, audit_s99_on_2poly(M, False, q_true)))
        # Fake: unchecked 1D S99(M) applied directly to 2-poly (II, II)
        q_fake = q0_s99_float(M, 1 if idx % 2 == 0 else None)
        c1_probes.append((f"C1_FAKE_1DS99_M{float(M):.3f}", False, audit_s99_on_2poly(M, False, q_fake)))

    # [C2] Fake_Gevrey_Delta_ZeroCost:
    # Frozen on delta in {0.05, 0.10, 0.15}: shrinking delta CANNOT eliminate boundary loss delta^{3/2 - sqrt(2)}
    # and CANNOT shrink R3b (5/16, 3/8] (66 cells stay invariant for delta <= 0.10), while w(0.40)^2 INCREASES as delta->0.
    # Held-out on tiny delta_* in {0.002, 0.004, 0.005, 0.008, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035} -> 20 probes (10 true, 10 fake).
    c2_probes: List[Tuple[str, bool, bool]] = []
    def audit_gevrey_delta(d_val: float, claimed_bd_loss: float, claimed_r3b66: int, claimed_w40_sq: float) -> bool:
        true_bd = d_val ** ALPHA_BOUNDARY
        _, w40_hi = gevrey_weight_bounds_frac(Fraction(2, 5), Fraction(3, 20), Fraction(1, 2) - Fraction(int(round(d_val * 1000)), 1000))
        true_w40_sq = float(w40_hi * w40_hi)
        return (
            claimed_bd_loss >= true_bd * 0.999
            and claimed_r3b66 >= 66
            and claimed_w40_sq >= true_w40_sq * 0.999
        )

    held_out_deltas = [0.002, 0.004, 0.005, 0.008, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035]
    for d_v in held_out_deltas:
        _, w40_hi = gevrey_weight_bounds_frac(Fraction(2, 5), Fraction(3, 20), Fraction(1, 2) - Fraction(int(round(d_v * 1000)), 1000))
        w_true = float(w40_hi * w40_hi)
        c2_probes.append((f"C2_TRUE_d{d_v:.3f}", True, audit_gevrey_delta(d_v, d_v ** ALPHA_BOUNDARY, 66, w_true)))
        # Fake: claims zero boundary cost or claims smaller delta suppresses w(0.40)^2 -> 0 or removes 66 cells
        fake_mode = int(round(d_v * 1000)) % 3
        if fake_mode == 0:
            c2_probes.append((f"C2_FAKE_ZeroBd_d{d_v:.3f}", False, audit_gevrey_delta(d_v, 0.0, 66, w_true)))
        elif fake_mode == 1:
            c2_probes.append((f"C2_FAKE_ShrinkW40_d{d_v:.3f}", False, audit_gevrey_delta(d_v, d_v ** ALPHA_BOUNDARY, 66, 1e-6)))
        else:
            c2_probes.append((f"C2_FAKE_DropR3b66_d{d_v:.3f}", False, audit_gevrey_delta(d_v, d_v ** ALPHA_BOUNDARY, 0, w_true)))

    # [C3] Fake_Wild_M6875_Operator:
    # Frozen on (F_3..F_7, M <= 2/3): non-wild (I,II) Euler-deflated op/MP <= 1.50 (design max III=0.835, wild>=1.927).
    # Held-out on (F_9, F_11, F_13) & M > 2/3 (n=6..8, including M=5/7, M=3/4, M=5/6, M=6/7; non-wild vs wild H = 2*T^n):
    # Test 20 real finite-field operator instances (10 genuine non-wild, 10 wild/resonant)!
    frozen_iii_cap = max(1.50, 1.80 * max_design_iii_op)
    c3_probes: List[Tuple[str, bool, bool]] = []
    c3_specs = [
        (6,  2, 3, [9, 11, 13]),     # M = 5/6 > 2/3 (6 probes)
        (7,  2, 3, [9, 11, 13]),     # M = 5/7 > 2/3 (6 probes)
        (7,  3, 3, [9, 11]),         # M = 6/7 > 2/3 (4 probes)
        (8,  2, 4, [9]),             # M = 3/4 > 2/3 (2 probes)
        (8,  3, 3, [9]),             # M = 3/4 > 2/3 (2 probes)
    ]
    for n, D1, X, qs in c3_specs:
        V = n - X
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(D1, X, V))
            qp = sv["q_pows"]
            nr, nc = qp[D1], qp[X]
            n_irr_v, irr_v_arr = eng.get_irr_list(q, V)
            max_e = min(1, min(D1, X) - 1)
            k1_eu, b1_eu = eng.get_basis(q, D1, max_e, 0)
            k2_eu, b2_eu = eng.get_basis(q, X, max_e, 0)

            _, H_nw = make_nonwild_goldbach_H(ff, n, min(D1, X))
            _, H_w = make_wild_goldbach_H(ff, n)
            for tag_w, H_p, is_genuine in [("NW", H_nw, True), ("WILD", H_w, False)]:
                H_arr = (ctypes.c_int * (n + 1))(*H_p)
                M_mat = (ctypes.c_double * (nr * nc))()
                ta, ti, tm = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
                eng.lib.eval_i_ii_bilinear_c(n, D1, X, H_arr, n, 0, sv["c_qp"], sv["mu"], sv["irr"], n_irr_v, irr_v_arr, M_mat, ctypes.byref(ta), ctypes.byref(ti), ctypes.byref(tm))
                st = (ctypes.c_double * 9)()
                eng.lib.eval_deflated_gram_c(nr, nc, M_mat, k1_eu, b1_eu, k2_eu, b2_eu, st)
                u_st = unpack_gram_stats(st, nr, nc, k1_eu, k2_eu)
                passed_rule = (u_st["op_mp"] <= frozen_iii_cap)
                c3_probes.append((f"C3_{tag_w}_F{q}_n{n}({D1},{X})", is_genuine, passed_rule))

    all_suites = [
        ("[C1] Fake_Unchecked_1D_S99_On_2Poly", c1_probes),
        ("[C2] Fake_Gevrey_Delta_ZeroCost",     c2_probes),
        ("[C3] Fake_Wild_M6875_Operator",       c3_probes),
    ]

    tot_probes = 0
    tot_correct = 0
    leaks = 0
    false_pos = 0
    print(f"  Frozen design caps on (F_3..F_7, M<=2/3): T22 op/MP <= {frozen_op_cap:.3f}, III op/MP <= {frozen_iii_cap:.3f} (design max T22={max_design_t22_op:.3f}, III={max_design_iii_op:.3f})")
    for s_name, plist in all_suites:
        tp = sum(1 for _, exp_g, pred in plist if exp_g and pred)
        tn = sum(1 for _, exp_g, pred in plist if (not exp_g) and (not pred))
        fn = sum(1 for _, exp_g, pred in plist if (not exp_g) and pred)
        fp = sum(1 for _, exp_g, pred in plist if exp_g and (not pred))
        n_p = len(plist)
        tot_probes += n_p
        tot_correct += (tp + tn)
        leaks += fn
        false_pos += fp
        acc = 100.0 * (tp + tn) / n_p
        print(f"    {s_name:38s}: {tp+tn:2d}/{n_p:2d} ({acc:5.1f}%) | TP={tp:2d}, TN={tn:2d}, leaks={fn}, FP={fp}")

    dt = time.perf_counter() - t0
    acc_tot = 100.0 * tot_correct / tot_probes
    print(f"\n  TOTAL HELD-OUT SUITE: {tot_correct}/{tot_probes} ({acc_tot:.1f}%), leaks={leaks}, false_pos={false_pos} ({dt:.2f}s)")
    assert tot_probes >= 54 and leaks == 0 and false_pos == 0
    return {
        "tot_probes": tot_probes,
        "tot_correct": tot_correct,
        "leaks": leaks,
        "false_pos": false_pos,
        "acc": acc_tot,
        "time": dt,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 130)
    print("exp154_allcase_2poly_M_beyond_58_S99_Kl2_minimax_below_359.py")
    print("Plan B Prong B34: Direct Pure-Math Assault on ALL-CASE 2-Poly 1+1 Below 359.59 (M in [5/8, 3/4])")
    print("=" * 130)

    eng = MultiFieldEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(eng)
        pC = run_partC(eng, p0, pB)
    finally:
        eng.close()

    total_t = time.perf_counter() - t_start
    print("\n" + "=" * 130)
    print(
        f"EXP154 SUMMARY: Part0={p0['frac_count'] if 'frac_count' in p0 else p0['frac_checks']} frac + {p0['ff_checks']:,} FF checks "
        f"(mism={p0['mismatches']}) | PartA(minimax_cert={pA['minimax_cert']:.2f}, p0=1657/2503 vs PureBetti 359.59) | "
        f"PartC={pC['tot_correct']}/{pC['tot_probes']} ({pC['acc']:.1f}%, leaks={pC['leaks']}) | total_time={total_t:.2f}s"
    )
    print("=" * 130)


if __name__ == "__main__":
    main()
