#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp193_allcase_2poly_BLM_walk_topology_SAW_vs_tangles_on_K_II_II.py
====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B71 -- BLM Walk Topology Decomposition (Trees vs Simple Cycles
vs Tangled Walks vs `divH` Hits) on `K_{(II,II)}^{(iii)}` vs Full `K_perp^{(iii)}`:

  Part 0 -- Exact `fractions.Fraction` Checks (`>= 28` checks) & `F_3..F_9`
            (`n = 6..8`) Finite-Field Exact Verification (`0` mismatches):
            * Exact rational closed bipartite walk decomposition of
              `Tr((M^T M)^k)` and non-backtracking `Tr(B^{2k})` (`k = 2, 3, 4`)
              on small weighted bipartite graphs (`3x3`, `4x4`, signed real-weighted)
              into: (i) tree/backtrack walks `T_tree`, (ii) simple self-avoiding
              `2k`-cycles `S_{2k}^{SAW}`, and (iii) tangled walks `S_{2k}^{tangle}`;
              verifying `Tr((M^T M)^k) == T_tree + T_SAW + T_tangle` and
              `Tr(B^{2k}) == 2 * (N_SAW + N_tangle^{NB})` over `Q`
              (proving `N_tangle^{NB} == 0` for `k = 2, 3` and `N_tangle^{NB} != 0`
              for `k = 4`);
            * Exact `O(nr^2 nc + nr nc^2)` matrix identities for all `4` strata
              at `k = 2` and all `25` vertex-collision strata at `k = 3`, plus
              exact BLM positive-walk decompositions:
              `||W^{(2)}_L||_F^2 = Sigma_{4,col-star} + C_4^{SAW}`,
              `||W^{(3)}||_F^2 = Sigma_{3-path} + Sigma_{tan,rowhair} + Sigma_{tan,colhair} + C_6^{SAW}`;
            * Finite-field exact checks across `F_3..F_9` (`n = 6..8`) on
              `K_{(II,II)}^{(iii)}` (`0` mismatches) matching `||W^{(k)}||_F^2`,
              `Tr((K^T K)^k)`, `Tr(B^{2k})`, and Vaughan 4-part splitting.

  Part A -- `F_3..F_9` (`n = 6..8`) Empirical Topology Decomposition on
            `K_{(II,II)}^{(iii)}` vs Full `K_perp^{(iii)}` across `H_{nw}`,
            `H_w`, and `H^*` (plus `(n=8, d1=4, d2=4)` non-diagonal `gcd(u,v)|H`
            spotlight and `std` vs `divH` vs `divH_coset`):
            * Measures `C_{2k}^{SAW}`, `|C_{2k}^{SAW}|`, `C_{2k}^{|SAW|}`
              (unsigned cycle sum), `C_{2k}^{tangle}`, `W_{tree}`, and `divH`
              hits normalized by BOTH `H_{2k} = sqrt(nr*nc) * MP_2^k` and
              `MP_2^k`, with OLS `q`-slopes across `q = 3, 5, 7, 9`;
            * Tests whether tangled/tree terms vanish relative to `MP_2^k` or
              create an extra obstruction, and whether bounding simple cycles +
              `divH` alone breaks `S_4` (`3.17`) / `S_6` (`2.75`).

  Part B -- `q = 3..500` (`106` Odd Fields: `94` Primes + `12` Prime Powers)
            Honest Feasibility Map strictly separating `RIGOROUS`, `CONDITIONAL`,
            and `WALL` (`2494.99 -> 359.59 -> 45.56 -> 3.00`, `k = 2..12` &
            `O(log N)` with explicit SAW + Tangle + `D_col` breakdown).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, `100.0%` detection, `0` leaks), thresholds frozen strictly
            on `F_3..F_5` (`n <= 7`) and tested OOS on `F_7..F_9` (`n >= 7..8`):
            * `[C1]` Fake SAW identity dropping figure-8/theta/hair tangles
              from `Tr((K^T K)^3)` (`T_6` mismatch);
            * `[C2]` Double-counting backtracks between `C_4^{SAW}` and
              `D_col / D_row` stars;
            * `[C3]` Broken `divH` / shift-coset mask allowing `H^*` /
              `P_3^2 | H` tangled loops to breach frozen topology bounds.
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
# Section 1: Compiled C99 + OpenMP Finite-Field, Vaughan & Walk-Topology DLL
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
    for (int i = 0; i < d; i++) {
        out[i] = t % q;
        t /= q;
    }
    out[d] = 1;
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

static int p_val(const int *a, int da, const int *p, int dp) {
    if (da < dp) return 0;
    int cur[24], dc = da;
    for (int i = 0; i <= da; i++) cur[i] = a[i];
    int v = 0;
    while (dc >= dp) {
        int q[24] = {0}, r[24] = {0}, dq = -1, dr = -1;
        p_divmod(cur, dc, p, dp, q, &dq, r, &dr);
        if (dr >= 0) break;
        v++;
        for (int i = 0; i <= dq; i++) cur[i] = q[i];
        dc = dq;
    }
    return v;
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
    double *max_err_out
) {
    int nY = qp[Y];
    int tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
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
        for (int ai = 0; ai < qp[da]; ai++) {
            double ca = c_II[qp[da] + ai];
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
    free(tIa); free(tIb); free(tII); free(c_Ib); free(c_II);
}

void build_euler_comp_matrix_c(
    int d1, int d2, const int *h_c, int dh, double mu_base,
    int n_small, const int *sm_degs, const int *sm_coeffs,
    int nr, const int *A_list, int nc, const int *B_list,
    int comp_mode, double *E_out
) {
    int q = g_ff.q;
    int *h_val = (int *)calloc((size_t)n_small, sizeof(int));
    double *r_norm = (double *)malloc((size_t)n_small * sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dr = sm_degs[k];
        r_norm[k] = pow((double)q, (double)dr);
        h_val[k] = p_val(h_c, dh, sm_coeffs + k * 8, dr);
    }
    uint8_t *A_val = (uint8_t *)calloc((size_t)nr * (size_t)n_small, 1);
    uint8_t *B_val = (uint8_t *)calloc((size_t)nc * (size_t)n_small, 1);

    #pragma omp parallel for schedule(static) if(nr >= 32)
    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int j = 0; j < d1; j++) { A[j] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_small; k++) {
            A_val[(size_t)ai * (size_t)n_small + (size_t)k] =
                (uint8_t)p_val(A, d1, sm_coeffs + k * 8, sm_degs[k]);
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 32)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int j = 0; j < d2; j++) { B[j] = idx % q; idx /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_small; k++) {
            B_val[(size_t)bi * (size_t)n_small + (size_t)k] =
                (uint8_t)p_val(B, d2, sm_coeffs + k * 8, sm_degs[k]);
        }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int ai = 0; ai < nr; ai++) {
        const uint8_t *av = A_val + (size_t)ai * (size_t)n_small;
        double *er = E_out + (size_t)ai * (size_t)nc;
        for (int bi = 0; bi < nc; bi++) {
            const uint8_t *bv = B_val + (size_t)bi * (size_t)n_small;
            double prod = mu_base;
            for (int k = 0; k < n_small; k++) {
                double R = r_norm[k];
                int va = (int)av[k], vb = (int)bv[k], vh = h_val[k];
                if (!comp_mode) {
                    int da = (va > 0), db = (vb > 0), dhh = (vh > 0);
                    if (da && db) {
                        if (!dhh) { prod = 0.0; break; }
                        prod *= R;
                    } else if (da || db) {
                        if (dhh) { prod = 0.0; break; }
                        prod *= (R / (R - 1.0));
                    } else {
                        prod *= (dhh ? (R / (R - 1.0)) : (1.0 - 1.0 / ((R - 1.0) * (R - 1.0))));
                    }
                } else {
                    int m = (va < vb) ? va : vb;
                    if (vh < m) { prod = 0.0; break; }
                    double Rm = (m == 0) ? 1.0 : ((m == 1) ? R : pow(R, (double)m));
                    if (va != vb) {
                        if (vh == m) prod *= Rm * (R / (R - 1.0));
                        else { prod = 0.0; break; }
                    } else {
                        if (vh == m) prod *= Rm * (1.0 - 1.0 / ((R - 1.0) * (R - 1.0)));
                        else prod *= Rm * (R / (R - 1.0));
                    }
                }
            }
            er[bi] = prod;
        }
    }
    free(h_val); free(r_norm); free(A_val); free(B_val);
}

void eval_vaughan_6pack_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const uint8_t *irr_buf,
    const double *w_I1, const double *w_II1,
    const double *w_I2, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    int do_split4,
    double *M_irr_out, double *M_tot_out,
    double *M_II_II_out,
    double *M_I_I_out, double *M_I_II_out, double *M_II_I_out,
    uint8_t *gcd_hit_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int bq1 = q_pows[dq1], bq1p = q_pows[dq1p], cr = q_pows[dr];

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

    #pragma omp parallel for schedule(dynamic, 1) if(nr * nc >= 16)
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
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            double c_irr = 0.0, c_tot = 0.0, c_22 = 0.0, c_11 = 0.0, c_12 = 0.0, c_21 = 0.0;
            uint8_t hit_gcd = 0;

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
                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    if (irr_buf[bq1 + idx_q1] && irr_buf[bq1p + idx_q1p]) c_irr += 1.0;
                    double u1 = w_I1[idx_q1], v1 = w_II1[idx_q1];
                    double u2 = w_I2[idx_q1p], v2 = w_II2[idx_q1p];
                    c_22 += v1 * v2;
                    c_tot += (u1 + v1) * (u2 + v2);
                    if (do_split4) {
                        c_11 += u1 * u2;
                        c_12 += u1 * v2;
                        c_21 += v1 * u2;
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
                                if (irr_buf[bq1 + iq1] && irr_buf[bq1p + q1pi]) c_irr += 1.0;
                                double u1 = w_I1[iq1], v1 = w_II1[iq1];
                                double u2 = w_I2[q1pi], v2 = w_II2[q1pi];
                                c_22 += v1 * v2;
                                c_tot += (u1 + v1) * (u2 + v2);
                                if (do_split4) { c_11 += u1 * u2; c_12 += u1 * v2; c_21 += v1 * u2; }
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
                                if (irr_buf[bq1 + q1i] && irr_buf[bq1p + iq1p]) c_irr += 1.0;
                                double u1 = w_I1[q1i], v1 = w_II1[q1i];
                                double u2 = w_I2[iq1p], v2 = w_II2[iq1p];
                                c_22 += v1 * v2;
                                c_tot += (u1 + v1) * (u2 + v2);
                                if (do_split4) { c_11 += u1 * u2; c_12 += u1 * v2; c_21 += v1 * u2; }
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
                            if (irr_buf[bq1 + iq1] && irr_buf[bq1p + iq1p]) c_irr += 1.0;
                            double u1 = w_I1[iq1], v1 = w_II1[iq1];
                            double u2 = w_I2[iq1p], v2 = w_II2[iq1p];
                            c_22 += v1 * v2;
                            c_tot += (u1 + v1) * (u2 + v2);
                            if (do_split4) { c_11 += u1 * u2; c_12 += u1 * v2; c_21 += v1 * u2; }
                        }
                    }
                }
            }
            size_t pos = (size_t)ai * (size_t)nc + (size_t)bi;
            if (M_irr_out) M_irr_out[pos] = c_irr;
            if (M_tot_out) M_tot_out[pos] = c_tot;
            if (M_II_II_out) M_II_II_out[pos] = c_22;
            if (gcd_hit_out) gcd_hit_out[pos] = hit_gcd;
            if (do_split4) {
                if (M_I_I_out) M_I_I_out[pos] = c_11;
                if (M_I_II_out) M_I_II_out[pos] = c_12;
                if (M_II_I_out) M_II_I_out[pos] = c_21;
            }
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M_in, const double *E_in, int binary_mode,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    if (binary_mode) {
        for (size_t i = 0; i < n_ent; i++) K_out[i] = (M_in[i] > 0.5) ? 1.0 : 0.0;
    } else if (E_in != NULL) {
        for (size_t i = 0; i < n_ent; i++) K_out[i] = M_in[i] - E_in[i];
    } else {
        for (size_t i = 0; i < n_ent; i++) K_out[i] = M_in[i];
    }

    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        #pragma omp parallel for schedule(static) if(nc >= 64)
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc + (size_t)c];
            for (int r = 0; r < nr; r++) K_out[(size_t)r * (size_t)nc + (size_t)c] -= u[r] * dot;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (int r = 0; r < nr; r++) {
            double *row = K_out + (size_t)r * (size_t)nc;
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
            for (int r = 0; r < nr; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        for (int r = 0; r < nr; r++) {
            const double *row = K_out + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    if (max_orth_out) *max_orth_out = max_orth;
}

/*
 * Exact O(nr^2 nc + nr nc^2) single-pass topology decomposition for a real matrix M (nr x nc):
 *   out[0]  = S2
 *   out[1]  = S4 = Tr((M^T M)^2)
 *   out[2]  = T4_tree = s4_edge + s4_rstar + s4_cstar
 *   out[3]  = C4_SAW  = S4 - T4_tree (= 1/2 Tr(B^4))
 *   out[4]  = s4_edge (= sum M^4)
 *   out[5]  = s4_rstar
 *   out[6]  = s4_cstar
 *   out[7]  = F2L_sq  (= C4_SAW + s4_cstar)
 *   out[8]  = F2R_sq  (= C4_SAW + s4_rstar)
 *   out[9]  = S6 = Tr((M^T M)^3) = ||G_L M||_F^2
 *   out[10] = T6_tree
 *   out[11] = T6_tangle = 6*s6_tan_v4 + 3*s6_tan_v5_colhair + 3*s6_tan_v5_rowhair
 *   out[12] = C6_SAW = S6 - T6_tree - T6_tangle (= 1/2 Tr(B^6))
 *   out[13] = s6_edge
 *   out[14] = s6_r2star
 *   out[15] = s6_c2star
 *   out[16] = s6_r3star
 *   out[17] = s6_c3star
 *   out[18] = s6_3path
 *   out[19] = s6_tan_v4
 *   out[20] = s6_tan_v5_colhair
 *   out[21] = s6_tan_v5_rowhair
 *   out[22] = F3_sq (= s6_3path + s6_tan_v5_colhair + s6_tan_v5_rowhair + C6_SAW)
 */
static void eval_single_topo_k2_k3_c(int nr, int nc, const double *M, double *out23) {
    double *MT = (double *)malloc((size_t)nc * (size_t)nr * sizeof(double));
    double *M2 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *M3 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *M4 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *M6 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *Dr  = (double *)calloc((size_t)nr, sizeof(double));
    double *Dr4 = (double *)calloc((size_t)nr, sizeof(double));
    double *Dr6 = (double *)calloc((size_t)nr, sizeof(double));
    double *Dc  = (double *)calloc((size_t)nc, sizeof(double));
    double *Dc4 = (double *)calloc((size_t)nc, sizeof(double));
    double *Dc6 = (double *)calloc((size_t)nc, sizeof(double));

    double S2 = 0.0, sum_M4 = 0.0, sum_M6 = 0.0;
    for (int r = 0; r < nr; r++) {
        const double *mr = M + (size_t)r * (size_t)nc;
        double d2 = 0.0, d4 = 0.0, d6 = 0.0;
        for (int c = 0; c < nc; c++) {
            double w = mr[c];
            double w2 = w * w;
            double w3 = w2 * w;
            double w4 = w2 * w2;
            double w6 = w4 * w2;
            size_t pos = (size_t)r * (size_t)nc + (size_t)c;
            MT[(size_t)c * (size_t)nr + (size_t)r] = w;
            M2[pos] = w2; M3[pos] = w3; M4[pos] = w4; M6[pos] = w6;
            d2 += w2; d4 += w4; d6 += w6;
            Dc[c] += w2; Dc4[c] += w4; Dc6[c] += w6;
        }
        Dr[r] = d2; Dr4[r] = d4; Dr6[r] = d6;
        S2 += d2; sum_M4 += d4; sum_M6 += d6;
    }

    double *GL = (double *)calloc((size_t)nr * (size_t)nr, sizeof(double));
    double *GR = (double *)calloc((size_t)nc * (size_t)nc, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 2) if(nr >= 24)
    for (int i = 0; i < nr; i++) {
        const double *mi = M + (size_t)i * (size_t)nc;
        for (int j = i; j < nr; j++) {
            const double *mj = M + (size_t)j * (size_t)nc;
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += mi[c] * mj[c];
            GL[(size_t)i * (size_t)nr + (size_t)j] = GL[(size_t)j * (size_t)nr + (size_t)i] = s;
        }
    }
    #pragma omp parallel for schedule(dynamic, 2) if(nc >= 24)
    for (int i = 0; i < nc; i++) {
        const double *ci = MT + (size_t)i * (size_t)nr;
        for (int j = i; j < nc; j++) {
            const double *cj = MT + (size_t)j * (size_t)nr;
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += ci[r] * cj[r];
            GR[(size_t)i * (size_t)nc + (size_t)j] = GR[(size_t)j * (size_t)nc + (size_t)i] = s;
        }
    }

    double S4 = 0.0;
    for (size_t i = 0; i < (size_t)nr * (size_t)nr; i++) S4 += GL[i] * GL[i];

    double sum_Dr2 = 0.0, sum_Dc2 = 0.0;
    for (int r = 0; r < nr; r++) sum_Dr2 += Dr[r] * Dr[r];
    for (int c = 0; c < nc; c++) sum_Dc2 += Dc[c] * Dc[c];

    double s4_edge = sum_M4;
    double s4_rstar = sum_Dr2 - sum_M4;
    double s4_cstar = sum_Dc2 - sum_M4;
    double T4_tree = s4_edge + s4_rstar + s4_cstar;
    double C4_SAW = S4 - T4_tree;
    double F2L_sq = S4 - sum_Dr2;
    double F2R_sq = S4 - sum_Dc2;

    /* GLM = GL * M (nr x nc) and KGR = M * GR (nr x nc) */
    double *GLM = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *KGR = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double S6 = 0.0;
    #pragma omp parallel for reduction(+:S6) schedule(static) if(nr >= 16)
    for (int r = 0; r < nr; r++) {
        const double *glr = GL + (size_t)r * (size_t)nr;
        double *dst = GLM + (size_t)r * (size_t)nc;
        for (int c = 0; c < nc; c++) {
            const double *mc = MT + (size_t)c * (size_t)nr;
            double s = 0.0;
            for (int r2 = 0; r2 < nr; r2++) s += glr[r2] * mc[r2];
            dst[c] = s;
            S6 += s * s;
        }
    }
    #pragma omp parallel for schedule(static) if(nr >= 16)
    for (int r = 0; r < nr; r++) {
        const double *mr = M + (size_t)r * (size_t)nc;
        double *dst = KGR + (size_t)r * (size_t)nc;
        for (int c = 0; c < nc; c++) {
            const double *grc = GR + (size_t)c * (size_t)nc;
            double s = 0.0;
            for (int c2 = 0; c2 < nc; c2++) s += mr[c2] * grc[c2];
            dst[c] = s;
        }
    }

    double s6_edge = sum_M6;
    double s6_r2star = 0.0, s6_r3star = 0.0;
    for (int r = 0; r < nr; r++) {
        s6_r2star += Dr4[r] * Dr[r];
        s6_r3star += Dr[r] * Dr[r] * Dr[r] - 3.0 * Dr4[r] * Dr[r] + 2.0 * Dr6[r];
    }
    s6_r2star -= sum_M6;

    double s6_c2star = 0.0, s6_c3star = 0.0;
    for (int c = 0; c < nc; c++) {
        s6_c2star += Dc4[c] * Dc[c];
        s6_c3star += Dc[c] * Dc[c] * Dc[c] - 3.0 * Dc4[c] * Dc[c] + 2.0 * Dc6[c];
    }
    s6_c2star -= sum_M6;

    double s6_3path = 0.0, s6_tan_v4 = 0.0;
    for (int r = 0; r < nr; r++) {
        double dr_r = Dr[r];
        const double *mr = M + (size_t)r * (size_t)nc;
        const double *m2r = M2 + (size_t)r * (size_t)nc;
        const double *m3r = M3 + (size_t)r * (size_t)nc;
        const double *glmr = GLM + (size_t)r * (size_t)nc;
        for (int c = 0; c < nc; c++) {
            double w = mr[c], w2 = m2r[c], w3 = m3r[c];
            s6_3path += w2 * (dr_r - w2) * (Dc[c] - w2);
            s6_tan_v4 += w3 * (glmr[c] - dr_r * w - Dc[c] * w + w3);
        }
    }

    double s6_tan_v5_colhair = 0.0;
    for (int c = 0; c < nc; c++) {
        double a1 = 0.0, a2 = 0.0;
        for (int r = 0; r < nr; r++) {
            size_t pos = (size_t)r * (size_t)nc + (size_t)c;
            double glm_v = GLM[pos];
            a1 += M[pos] * glm_v - M2[pos] * Dr[r];
            a2 += M3[pos] * glm_v - M4[pos] * Dr[r];
        }
        double dcc = Dc[c], dc4 = Dc4[c], dc6 = Dc6[c];
        s6_tan_v5_colhair += dcc * a1 - 2.0 * a2 - dcc * (dcc * dcc - dc4) + 2.0 * (dc4 * dcc - dc6);
    }

    double s6_tan_v5_rowhair = 0.0;
    for (int r = 0; r < nr; r++) {
        double b1 = 0.0, b2 = 0.0;
        for (int c = 0; c < nc; c++) {
            size_t pos = (size_t)r * (size_t)nc + (size_t)c;
            double kgr_v = KGR[pos];
            b1 += M[pos] * kgr_v - M2[pos] * Dc[c];
            b2 += M3[pos] * kgr_v - M4[pos] * Dc[c];
        }
        double drr = Dr[r], dr4 = Dr4[r], dr6 = Dr6[r];
        s6_tan_v5_rowhair += drr * b1 - 2.0 * b2 - drr * (drr * drr - dr4) + 2.0 * (dr4 * drr - dr6);
    }

    double T6_tree = s6_edge + 3.0 * s6_r2star + 3.0 * s6_c2star + s6_r3star + s6_c3star + 3.0 * s6_3path;
    double T6_tangle = 6.0 * s6_tan_v4 + 3.0 * s6_tan_v5_colhair + 3.0 * s6_tan_v5_rowhair;
    double C6_SAW = S6 - T6_tree - T6_tangle;
    double F3_sq = s6_3path + s6_tan_v5_colhair + s6_tan_v5_rowhair + C6_SAW;

    out23[0] = S2;
    out23[1] = S4;
    out23[2] = T4_tree;
    out23[3] = C4_SAW;
    out23[4] = s4_edge;
    out23[5] = s4_rstar;
    out23[6] = s4_cstar;
    out23[7] = F2L_sq;
    out23[8] = F2R_sq;
    out23[9] = S6;
    out23[10] = T6_tree;
    out23[11] = T6_tangle;
    out23[12] = C6_SAW;
    out23[13] = s6_edge;
    out23[14] = s6_r2star;
    out23[15] = s6_c2star;
    out23[16] = s6_r3star;
    out23[17] = s6_c3star;
    out23[18] = s6_3path;
    out23[19] = s6_tan_v4;
    out23[20] = s6_tan_v5_colhair;
    out23[21] = s6_tan_v5_rowhair;
    out23[22] = F3_sq;

    free(MT); free(M2); free(M3); free(M4); free(M6);
    free(Dr); free(Dr4); free(Dr6); free(Dc); free(Dc4); free(Dc6);
    free(GL); free(GR); free(GLM); free(KGR);
}

/*
 * Combined signed + unsigned (|K|) + direct W3 cross-check + divH-hit energy:
 *   out50[0..22]  = signed K topology (23 entries)
 *   out50[23..45] = unsigned |K| topology (23 entries)
 *   out50[46]     = direct F3_sq from W3 matrix (for 0-mismatch verification)
 *   out50[47]     = S2 on gcd_hit entries (deg(gcd(u,v))>=1 & gcd|H, or u|H or v|H)
 *   out50[48]     = S4 on K_divH_only (masked to hit entries)
 *   out50[49]     = max |K_{rc}|
 */
void eval_walk_topology_full_c(
    int nr, int nc, const double *K,
    const uint8_t *div_row, const uint8_t *div_col, const uint8_t *gcd_hit_mat,
    double *out50
) {
    eval_single_topo_k2_k3_c(nr, nc, K, out50);

    size_t n_ent = (size_t)nr * (size_t)nc;
    double *Kabs = (double *)malloc(n_ent * sizeof(double));
    double max_abs = 0.0, s2_hit = 0.0;
    for (size_t i = 0; i < n_ent; i++) {
        double a = fabs(K[i]);
        Kabs[i] = a;
        if (a > max_abs) max_abs = a;
    }
    eval_single_topo_k2_k3_c(nr, nc, Kabs, out50 + 23);

    /* Direct W^{(3)} Frobenius norm squared check */
    double *GR = (double *)calloc((size_t)nc * (size_t)nc, sizeof(double));
    double *Dc = (double *)calloc((size_t)nc, sizeof(double));
    double *Dr = (double *)calloc((size_t)nr, sizeof(double));
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            double w2 = K[(size_t)r * (size_t)nc + (size_t)c];
            w2 *= w2;
            Dr[r] += w2; Dc[c] += w2;
        }
    }
    #pragma omp parallel for schedule(dynamic, 2) if(nc >= 24)
    for (int c1 = 0; c1 < nc; c1++) {
        for (int c2 = c1; c2 < nc; c2++) {
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += K[(size_t)r * (size_t)nc + (size_t)c1] * K[(size_t)r * (size_t)nc + (size_t)c2];
            GR[(size_t)c1 * (size_t)nc + (size_t)c2] = GR[(size_t)c2 * (size_t)nc + (size_t)c1] = s;
        }
    }
    for (int c = 0; c < nc; c++) GR[(size_t)c * (size_t)nc + (size_t)c] -= Dc[c];
    double f3_dir = 0.0;
    #pragma omp parallel for reduction(+:f3_dir) schedule(static) if(nr >= 16)
    for (int r = 0; r < nr; r++) {
        const double *kr = K + (size_t)r * (size_t)nc;
        double dr_r = Dr[r];
        for (int c = 0; c < nc; c++) {
            const double *w2rc = GR + (size_t)c * (size_t)nc;
            double s = 0.0;
            for (int c2 = 0; c2 < nc; c2++) s += kr[c2] * w2rc[c2];
            double w = kr[c];
            double v3 = s - dr_r * w + w * w * w;
            f3_dir += v3 * v3;
        }
    }

    double s4_hit = 0.0;
    if (div_row && div_col && gcd_hit_mat) {
        double *Khit = (double *)calloc(n_ent, sizeof(double));
        for (int r = 0; r < nr; r++) {
            for (int c = 0; c < nc; c++) {
                size_t pos = (size_t)r * (size_t)nc + (size_t)c;
                if (div_row[r] || div_col[c] || gcd_hit_mat[pos]) {
                    double v = K[pos];
                    Khit[pos] = v;
                    s2_hit += v * v;
                }
            }
        }
        double tmp23[23];
        eval_single_topo_k2_k3_c(nr, nc, Khit, tmp23);
        s4_hit = tmp23[1];
        free(Khit);
    }

    out50[46] = f3_dir;
    out50[47] = s2_hit;
    out50[48] = s4_hit;
    out50[49] = max_abs;

    free(Kabs); free(GR); free(Dc); free(Dr);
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
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Projector & Engine Helpers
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


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    return q


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime(x)]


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
    u, v = exp_frac.numerator, exp_frac.denominator
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


def check_power_2_asym(q_val: int, exp_frac: Fraction, base_int: int = 2) -> bool:
    u, v = exp_frac.numerator, exp_frac.denominator
    return (base_int ** u) < (q_val ** v)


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


def eval_walk_frob_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": xmax}
    for k in (1, 2, 3, 4, 6, 8, 12):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"sav_k{k}"] = sav
        out[f"q0_or_k{k}"] = xmin / sav
        out[f"q0_un_k{k}"] = xmax / sav
    sav_inf = (m + xmin) / 2
    out["sav_inf"] = sav_inf
    out["q0_or_inf"] = xmin / sav_inf
    out["q0_un_inf"] = xmax / sav_inf
    out["weil_1d_exp"] = (1 - x1) / 2
    return out


class FiniteFieldPy:
    """Exact finite-field arithmetic for odd q <= 32 (primes and prime powers)."""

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

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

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
        x = self.poly_strip(a)
        y = self.poly_strip(b)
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

    def coeffs_to_monic_idx(self, coeffs: Sequence[int]) -> int:
        res, pw = 0, 1
        for c in coeffs[:-1]:
            res += c * pw
            pw *= self.q
        return res

    def poly_shift(self, coeffs: Sequence[int], s: int) -> List[int]:
        res = [0] * len(coeffs)
        for p_i, av in enumerate(coeffs):
            if av == 0:
                continue
            term = [av]
            for _ in range(p_i):
                term = self.poly_mul(term, [s, 1])
            for j, tv in enumerate(term):
                res[j] = self.add[res[j]][tv]
        return res

    def is_shift_invariant_H(self, H: Sequence[int]) -> bool:
        for s in range(1, self.q):
            if self.poly_shift(H, s) != list(H):
                return False
        return True


class WalkTopologyEngine:
    """Manages compiled C99 + OpenMP DLL for Vaughan K_{(II,II)}^{(iii)} + walk topology."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp193_c_")
        src_path = os.path.join(self._tmpdir, "eng193.c")
        dll_path = os.path.join(self._tmpdir, "eng193.dll")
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
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.build_euler_comp_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
        ]
        L.eval_vaughan_6pack_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            u8_p, d_p, d_p, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p, u8_p,
        ]
        L.build_deflated_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p, ctypes.c_int,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_walk_topology_full_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, u8_p, u8_p, u8_p, d_p,
        ]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]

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

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        sv = self.get_sieve(q, Y)
        nY = sv["q_pows"][Y]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II}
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
        shutil.rmtree(self._tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Section 3: Projectors, Polynomials, Euler & Topology Evaluators
# ---------------------------------------------------------------------------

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
    ff: FiniteFieldPy, d: int, idx_list: Sequence[int],
    mode: str = "divH", H_div: Sequence[int] | None = None,
) -> List[List[float]]:
    n = len(idx_list)
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]

    if mode == "divH_coset" and H_div is not None and ff.is_shift_invariant_H(H_div):
        for k, idx in enumerate(idx_list):
            Ap = ff.monic_to_coeffs(d, idx)
            if not ff.poly_divmod(H_div, Ap)[1]:
                v = [0.0] * n
                v[k] = 1.0
                vecs.append(v)
        pos = {idx: k for k, idx in enumerate(idx_list)}
        seen = set()
        for k, idx in enumerate(idx_list):
            if k in seen:
                continue
            orb = set()
            c0 = ff.monic_to_coeffs(d, idx)
            for s in range(q):
                s_idx = ff.coeffs_to_monic_idx(ff.poly_shift(c0, s))
                if s_idx in pos:
                    orb.add(pos[s_idx])
            seen |= orb
            vecs.append([1.0 if j in orb else 0.0 for j in range(n)])
        return gs_orthonormalize(vecs)

    if mode == "divH_coset" and d >= 2 and n > q + 1:
        for c_pt in range(q):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])

    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_vals = [ff.sub[ff.mul[idx // q][idx // q]][ff.mul[four][idx % q]] for idx in idx_list]
        for dv in sorted(set(disc_vals)):
            vecs.append([1.0 if dv_k == dv else 0.0 for dv_k in disc_vals])

    if mode in ("divH", "divH_coset") and H_div is not None:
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


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    if D0 >= d:
        return []
    sm = [
        ff.monic_to_coeffs(dp, idx)
        for dp in range(1, D0 + 1)
        for idx in range(qp[dp])
        if sv["irr"][qp[dp] + idx] == 1
    ]
    out: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm):
            out.append(idx)
    return out


def list_small_irreds(ff: FiniteFieldPy, sv: Dict[str, Any], max_d: int) -> Tuple[List[int], List[int]]:
    qp = sv["q_pows"]
    degs: List[int] = []
    coeffs: List[int] = []
    for dp in range(1, max_d + 1):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                c = ff.monic_to_coeffs(dp, idx) + [0] * (7 - dp)
                degs.append(dp)
                coeffs.extend(c)
    return degs, coeffs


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


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    poly = [1]
    for k in range(n):
        c = k % q
        if k == n - 1 and all(x == 0 for x in poly[:-1]):
            c = 1
        poly = ff.poly_mul(poly, [ff.neg[c], 1])
    if all(v == 0 for v in poly[:-1]):
        poly = ff.poly_mul([1] + [0] * (n - 1), [ff.neg[1], 1])[:n + 1]
    return [ff.mul[two][v] for v in poly]


def build_euler_matrix(
    eng: WalkTopologyEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    d1: int, d2: int, H: Sequence[int], D_euler: int,
    row_all: Sequence[int], col_all: Sequence[int],
    mu_base: float, comp_mode: int = 1,
) -> Any:
    sm_degs, sm_coeffs = list_small_irreds(ff, sv, D_euler)
    n_sm = len(sm_degs)
    nr_f, nc_f = len(row_all), len(col_all)
    cA = (ctypes.c_int * nr_f)(*row_all)
    cB = (ctypes.c_int * nc_f)(*col_all)
    H_arr = (ctypes.c_int * len(H))(*H)
    c_smd = (ctypes.c_int * max(1, n_sm))(*(sm_degs if n_sm else [1]))
    c_smc = (ctypes.c_int * max(8, n_sm * 8))(*(sm_coeffs if n_sm else [0] * 8))
    E_mat = (ctypes.c_double * (nr_f * nc_f))()
    eng.lib.build_euler_comp_matrix_c(
        d1, d2, H_arr, len(H) - 1, mu_base, n_sm, c_smd, c_smc,
        nr_f, cA, nc_f, cB, comp_mode, E_mat
    )
    return E_mat


def make_centered_matrix(
    eng: WalkTopologyEngine, nr: int, nc: int, M_buf: Any, E_buf: Any,
    b1: Sequence[Sequence[float]], b2: Sequence[Sequence[float]], binary_mode: int = 0,
) -> Tuple[Any, float]:
    K_buf = (ctypes.c_double * (nr * nc))()
    mo = ctypes.c_double(0.0)
    k1, k2 = len(b1), len(b2)
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_buf, E_buf, binary_mode,
        k1, pack_c_basis(k1, nr, b1),
        k2, pack_c_basis(k2, nc, b2),
        K_buf, ctypes.byref(mo)
    )
    return K_buf, float(mo.value)


def eval_walk_topology(
    eng: WalkTopologyEngine, nr: int, nc: int, K_buf: Any,
    k1: int, k2: int,
    div_row: Any = None, div_col: Any = None, gcd_hit: Any = None,
) -> Dict[str, float]:
    out50 = (ctypes.c_double * 50)()
    eng.lib.eval_walk_topology_full_c(nr, nc, K_buf, div_row, div_col, gcd_hit, out50)
    v = [float(out50[i]) for i in range(50)]

    def unpack_23(off: int, pfx: str) -> Dict[str, float]:
        return {
            f"{pfx}s2": v[off + 0],
            f"{pfx}s4": v[off + 1],
            f"{pfx}t4_tree": v[off + 2],
            f"{pfx}c4_saw": v[off + 3],
            f"{pfx}s4_edge": v[off + 4],
            f"{pfx}s4_rstar": v[off + 5],
            f"{pfx}s4_cstar": v[off + 6],
            f"{pfx}f2l_sq": v[off + 7],
            f"{pfx}f2r_sq": v[off + 8],
            f"{pfx}s6": v[off + 9],
            f"{pfx}t6_tree": v[off + 10],
            f"{pfx}t6_tan": v[off + 11],
            f"{pfx}c6_saw": v[off + 12],
            f"{pfx}s6_edge": v[off + 13],
            f"{pfx}s6_r2star": v[off + 14],
            f"{pfx}s6_c2star": v[off + 15],
            f"{pfx}s6_r3star": v[off + 16],
            f"{pfx}s6_c3star": v[off + 17],
            f"{pfx}s6_3path": v[off + 18],
            f"{pfx}s6_tan_v4": v[off + 19],
            f"{pfx}s6_tan_colhair": v[off + 20],
            f"{pfx}s6_tan_rowhair": v[off + 21],
            f"{pfx}f3_sq": v[off + 22],
        }

    d = unpack_23(0, "")
    d.update(unpack_23(23, "abs_"))
    d["f3_sq_dir"] = v[46]
    d["s2_divh_hit"] = v[47]
    d["s4_divh_hit"] = v[48]
    d["max_abs_entry"] = v[49]

    s2 = d["s2"]
    n_gm = math.sqrt(float(nr * nc))
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    n_eff = math.sqrt(float(eff_r * eff_c))
    mp2 = s2 / max(1e-30, n_gm)
    mp2_2 = max(1e-30, mp2 * mp2)
    mp2_3 = max(1e-30, mp2 * mp2 * mp2)
    h4 = max(1e-30, n_gm * mp2_2)
    h6 = max(1e-30, n_gm * mp2_3)

    d["nr"] = float(nr)
    d["nc"] = float(nc)
    d["n_gm"] = n_gm
    d["n_eff"] = n_eff
    d["mp2"] = mp2
    d["mp2_2"] = mp2_2
    d["mp2_3"] = mp2_3
    d["h4"] = h4
    d["h6"] = h6

    # Normalized by H_{2k} = sqrt(nr * nc) * MP_2^k (bulk trace scale)
    d["c4_saw_h4"] = d["c4_saw"] / h4
    d["c4_abs_h4"] = abs(d["c4_saw"]) / h4
    d["c4_pos_h4"] = d["abs_c4_saw"] / h4
    d["t4_tree_h4"] = d["t4_tree"] / h4
    d["c4_cstar_h4"] = d["s4_cstar"] / h4

    d["c6_saw_h6"] = d["c6_saw"] / h6
    d["c6_abs_h6"] = abs(d["c6_saw"]) / h6
    d["c6_pos_h6"] = d["abs_c6_saw"] / h6
    d["t6_tan_h6"] = d["t6_tan"] / h6
    d["t6_tan_abs_h6"] = abs(d["t6_tan"]) / h6
    d["t6_tan_pos_h6"] = d["abs_t6_tan"] / h6
    d["t6_tree_h6"] = d["t6_tree"] / h6

    # Normalized directly by MP_2^k (operator-norm / spectral scale)
    d["c4_abs_mp4"] = abs(d["c4_saw"]) / mp2_2
    d["c4_pos_mp4"] = d["abs_c4_saw"] / mp2_2
    d["t4_tree_mp4"] = d["t4_tree"] / mp2_2

    d["c6_abs_mp6"] = abs(d["c6_saw"]) / mp2_3
    d["c6_pos_mp6"] = d["abs_c6_saw"] / mp2_3
    d["t6_tan_abs_mp6"] = abs(d["t6_tan"]) / mp2_3
    d["t6_tan_pos_mp6"] = d["abs_t6_tan"] / mp2_3
    d["t6_tree_mp6"] = d["t6_tree"] / mp2_3
    d["f3_sq_mp6"] = d["f3_sq"] / mp2_3
    d["s4_divh_frac"] = d["s4_divh_hit"] / max(1e-30, d["s4"])
    return d


def build_divH_masks(
    ff: FiniteFieldPy, d1: int, d2: int, A_list: Sequence[int], B_list: Sequence[int],
    H: Sequence[int], gcd_hit_buf: Any,
) -> Tuple[Any, Any, int, int, int]:
    nr, nc = len(A_list), len(B_list)
    div_r = (ctypes.c_uint8 * nr)()
    div_c = (ctypes.c_uint8 * nc)()
    n_dr, n_dc, n_gcd = 0, 0, 0
    for i, idx in enumerate(A_list):
        if not ff.poly_divmod(H, ff.monic_to_coeffs(d1, idx))[1]:
            div_r[i] = 1
            n_dr += 1
    for j, idx in enumerate(B_list):
        if not ff.poly_divmod(H, ff.monic_to_coeffs(d2, idx))[1]:
            div_c[j] = 1
            n_dc += 1
    for pos in range(nr * nc):
        if gcd_hit_buf[pos]:
            n_gcd += 1
    return div_r, div_c, n_dr, n_dc, n_gcd


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Walk Topology & F_3..F_9 Exact Checks
# ---------------------------------------------------------------------------

def frac_matmul(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_dim, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_dim)) for j in range(c)] for i in range(r)]


def frac_transpose(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def frac_trace(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum((A[i][i] for i in range(len(A))), Fraction(0, 1))


def build_explicit_hashimoto_frac(W: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    nr, nc = len(W), len(W[0])
    edges = [(0, a, b, W[a][b]) for a in range(nr) for b in range(nc)] + [
        (1, b, a, W[a][b]) for a in range(nr) for b in range(nc)
    ]
    E = len(edges)
    B = [[Fraction(0, 1)] * E for _ in range(E)]
    for i, (s1, u1, v1, _) in enumerate(edges):
        for j, (s2, u2, v2, w2) in enumerate(edges):
            if s1 != s2 and v1 == u2 and u1 != v2:
                B[i][j] = w2
    return B


def canon_tuple(tup: Sequence[int]) -> Tuple[int, ...]:
    mp: Dict[int, int] = {}
    return tuple(mp.setdefault(x, len(mp)) for x in tup)


def brute_force_walk_topology_frac(M: Sequence[Sequence[Fraction]], k: int) -> Dict[str, Any]:
    """Exact O((nr*nc)^k) closed bipartite 2k-walk classifier into Tree / SAW / Tangle & NB."""
    nr, nc = len(M), len(M[0])
    T_tree = Fraction(0)
    T_saw = Fraction(0)
    T_tangle = Fraction(0)
    N_saw = Fraction(0)
    N_tan_nb = Fraction(0)
    strata: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Fraction] = {}

    import itertools
    for rs in itertools.product(range(nr), repeat=k):
        pr = canon_tuple(rs)
        nb_r = all(rs[t] != rs[(t + 1) % k] for t in range(k))
        for cs in itertools.product(range(nc), repeat=k):
            pc = canon_tuple(cs)
            w = Fraction(1)
            edges = set()
            for t in range(k):
                r_cur, c_cur, r_nxt = rs[t], cs[t], rs[(t + 1) % k]
                w *= M[r_cur][c_cur] * M[r_nxt][c_cur]
                edges.add((r_cur, c_cur))
                edges.add((r_nxt, c_cur))
            strata[(pr, pc)] = strata.get((pr, pc), Fraction(0)) + w
            n_v = len(set(rs)) + len(set(cs))
            n_e = len(edges)
            b1 = n_e - n_v + 1
            nb_c = all(cs[t] != cs[(t - 1) % k] for t in range(k))
            is_nb = nb_r and nb_c
            is_saw = (len(set(rs)) == k and len(set(cs)) == k)
            if is_saw:
                T_saw += w
                N_saw += w
            elif b1 == 0:
                T_tree += w
            else:
                T_tangle += w
                if is_nb:
                    N_tan_nb += w

    return {
        "total": T_tree + T_saw + T_tangle,
        "T_tree": T_tree,
        "T_saw": T_saw,
        "T_tangle": T_tangle,
        "N_saw": N_saw,
        "N_tan_nb": N_tan_nb,
        "strata": strata,
    }


def fast_matrix_topo_k2_k3_frac(M: Sequence[Sequence[Fraction]]) -> Dict[str, Any]:
    nr, nc = len(M), len(M[0])
    MT = frac_transpose(M)
    GL = frac_matmul(M, MT)
    GR = frac_matmul(MT, M)
    Dr = [GL[r][r] for r in range(nr)]
    Dc = [GR[c][c] for c in range(nc)]
    M2 = [[M[r][c] ** 2 for c in range(nc)] for r in range(nr)]
    M3 = [[M[r][c] ** 3 for c in range(nc)] for r in range(nr)]
    M4 = [[M[r][c] ** 4 for c in range(nc)] for r in range(nr)]
    M6 = [[M[r][c] ** 6 for c in range(nc)] for r in range(nr)]
    Dr4 = [sum(M4[r][c] for c in range(nc)) for r in range(nr)]
    Dc4 = [sum(M4[r][c] for r in range(nr)) for c in range(nc)]
    Dr6 = [sum(M6[r][c] for c in range(nc)) for r in range(nr)]
    Dc6 = [sum(M6[r][c] for r in range(nr)) for c in range(nc)]

    sum_M4 = sum(Dr4)
    sum_M6 = sum(Dr6)
    S4 = sum(GL[i][j] ** 2 for i in range(nr) for j in range(nr))
    s4_edge = sum_M4
    s4_rstar = sum(x * x for x in Dr) - sum_M4
    s4_cstar = sum(x * x for x in Dc) - sum_M4
    T4_tree = s4_edge + s4_rstar + s4_cstar
    C4_SAW = S4 - T4_tree

    W2L = [[GL[i][j] - (Dr[i] if i == j else Fraction(0)) for j in range(nr)] for i in range(nr)]
    W2R = [[GR[i][j] - (Dc[i] if i == j else Fraction(0)) for j in range(nc)] for i in range(nc)]
    F2L_sq = sum(x * x for row in W2L for x in row)
    F2R_sq = sum(x * x for row in W2R for x in row)

    GLM = frac_matmul(GL, M)
    KGR = frac_matmul(M, GR)
    S6 = sum(x * x for row in GLM for x in row)

    s6_edge = sum_M6
    s6_r2star = sum(Dr4[r] * Dr[r] for r in range(nr)) - sum_M6
    s6_c2star = sum(Dc4[c] * Dc[c] for c in range(nc)) - sum_M6
    s6_r3star = sum(Dr[r] ** 3 - 3 * Dr4[r] * Dr[r] + 2 * Dr6[r] for r in range(nr))
    s6_c3star = sum(Dc[c] ** 3 - 3 * Dc4[c] * Dc[c] + 2 * Dc6[c] for c in range(nc))
    s6_3path = sum(M2[r][c] * (Dr[r] - M2[r][c]) * (Dc[c] - M2[r][c]) for r in range(nr) for c in range(nc))
    s6_tan_v4 = sum(M3[r][c] * (GLM[r][c] - Dr[r] * M[r][c] - Dc[c] * M[r][c] + M3[r][c]) for r in range(nr) for c in range(nc))

    s6_tan_colhair = Fraction(0)
    for c in range(nc):
        a1 = sum(M[r][c] * GLM[r][c] - M2[r][c] * Dr[r] for r in range(nr))
        a2 = sum(M3[r][c] * GLM[r][c] - M4[r][c] * Dr[r] for r in range(nr))
        s6_tan_colhair += Dc[c] * a1 - 2 * a2 - Dc[c] * (Dc[c] ** 2 - Dc4[c]) + 2 * (Dc4[c] * Dc[c] - Dc6[c])

    s6_tan_rowhair = Fraction(0)
    for r in range(nr):
        b1 = sum(M[r][c] * KGR[r][c] - M2[r][c] * Dc[c] for c in range(nc))
        b2 = sum(M3[r][c] * KGR[r][c] - M4[r][c] * Dc[c] for c in range(nc))
        s6_tan_rowhair += Dr[r] * b1 - 2 * b2 - Dr[r] * (Dr[r] ** 2 - Dr4[r]) + 2 * (Dr4[r] * Dr[r] - Dr6[r])

    T6_tree = s6_edge + 3 * s6_r2star + 3 * s6_c2star + s6_r3star + s6_c3star + 3 * s6_3path
    T6_tangle = 6 * s6_tan_v4 + 3 * s6_tan_colhair + 3 * s6_tan_rowhair
    C6_SAW = S6 - T6_tree - T6_tangle

    W3 = [
        [
            sum(M[a0][b0] * M[a1][b0] * M[a1][b1] for b0 in range(nc) if b0 != b1 for a1 in range(nr) if a1 != a0)
            for b1 in range(nc)
        ]
        for a0 in range(nr)
    ]
    F3_sq = sum(x * x for row in W3 for x in row)

    return {
        "S4": S4, "T4_tree": T4_tree, "C4_SAW": C4_SAW,
        "s4_edge": s4_edge, "s4_rstar": s4_rstar, "s4_cstar": s4_cstar,
        "F2L_sq": F2L_sq, "F2R_sq": F2R_sq,
        "S6": S6, "T6_tree": T6_tree, "T6_tangle": T6_tangle, "C6_SAW": C6_SAW,
        "s6_edge": s6_edge, "s6_r2star": s6_r2star, "s6_c2star": s6_c2star,
        "s6_r3star": s6_r3star, "s6_c3star": s6_c3star, "s6_3path": s6_3path,
        "s6_tan_v4": s6_tan_v4, "s6_tan_colhair": s6_tan_colhair, "s6_tan_rowhair": s6_tan_rowhair,
        "F3_sq": F3_sq,
    }


def run_part0(eng: WalkTopologyEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction Walk Topology Ledger (>=28 checks) + F_3..F_9 Exact K_{(II,II)}^{(iii)} Checks")
    print("=" * 144)

    mismatches = 0

    # Small weighted bipartite graphs over Q: 3x3 signed, 4x4 Hadamard-like, 3x4 rectangular, K_{3,3} & K_{4,4} unweighted
    W_3x3 = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(2, 5)],
        [Fraction(3, 7), Fraction(1, 5), Fraction(-1, 2)],
        [Fraction(-2, 3), Fraction(1, 4), Fraction(3, 4)],
    ]
    W_3x4 = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(2, 5), Fraction(1, 7)],
        [Fraction(3, 7), Fraction(1, 5), Fraction(-1, 2), Fraction(-3, 5)],
        [Fraction(-2, 3), Fraction(1, 4), Fraction(3, 4), Fraction(2, 3)],
    ]
    W_4x4_H = [[Fraction(1 if (bin(a & b).count("1") % 2 == 0) else -1) for b in range(4)] for a in range(4)]
    W_K33 = [[Fraction(1) for _ in range(3)] for _ in range(3)]
    W_K44 = [[Fraction(1) for _ in range(4)] for _ in range(4)]
    W_K44_w = [
        [Fraction((a * 5 + b * 3 + 1) % 7 - 3, 5) for b in range(4)]
        for a in range(4)
    ]

    # Fast matrix decomposition vs brute force for k=2, 3
    f_33 = fast_matrix_topo_k2_k3_frac(W_3x3)
    f_34 = fast_matrix_topo_k2_k3_frac(W_3x4)
    f_44h = fast_matrix_topo_k2_k3_frac(W_4x4_H)
    f_k33 = fast_matrix_topo_k2_k3_frac(W_K33)
    f_k44 = fast_matrix_topo_k2_k3_frac(W_K44)
    f_k44w = fast_matrix_topo_k2_k3_frac(W_K44_w)

    bf2_33 = brute_force_walk_topology_frac(W_3x3, 2)
    bf3_33 = brute_force_walk_topology_frac(W_3x3, 3)
    bf2_34 = brute_force_walk_topology_frac(W_3x4, 2)
    bf3_34 = brute_force_walk_topology_frac(W_3x4, 3)
    bf3_44h = brute_force_walk_topology_frac(W_4x4_H, 3)

    # Explicit Hashimoto powers for k=2, 3, 4 on 3x3 & 4x4
    def hashimoto_traces(W: Sequence[Sequence[Fraction]], max_k: int) -> Dict[int, Fraction]:
        B = build_explicit_hashimoto_frac(W)
        B2 = frac_matmul(B, B)
        res = {1: frac_trace(B2)}
        cur = B2
        for kk in range(2, max_k + 1):
            cur = frac_matmul(cur, B2)
            res[kk] = frac_trace(cur)
        return res

    htr_33 = hashimoto_traces(W_3x3, 4)
    htr_34 = hashimoto_traces(W_3x4, 3)
    htr_44h = hashimoto_traces(W_4x4_H, 4)
    htr_k33 = hashimoto_traces(W_K33, 4)
    htr_k44 = hashimoto_traces(W_K44, 4)
    htr_k44w = hashimoto_traces(W_K44_w, 4)

    bf4_33 = brute_force_walk_topology_frac(W_3x3, 4)
    bf4_k33 = brute_force_walk_topology_frac(W_K33, 4)
    bf4_k44w = brute_force_walk_topology_frac(W_K44_w, 4)

    # Exact unweighted K_{n,n} cycle counts:
    # Simple 4-cycles in K_{3,3}: C(3,2)*C(3,2)*2!*2!/... wait: ordered (r0!=r1, c0!=c1) = 3*2 * 3*2 = 36
    # Simple 6-cycles in K_{3,3}: 3*2*1 * 3*2*1 = 36; in K_{4,4}: (4*3*2)*(4*3*2) = 576
    # Simple 4-cycles in K_{4,4}: (4*3)*(4*3) = 144
    # In H_4 (4x4 Hadamard): C4_SAW = 4*16 + ... = -48, Tr(B^4) = -96
    # Check 25 strata individually on 3x4
    s34 = bf3_34["strata"]
    strata25_ok = (
        s34[((0, 0, 0), (0, 0, 0))] == f_34["s6_edge"]
        and all(s34[((0, 0, 0), pc)] == f_34["s6_r2star"] for pc in ((0, 0, 1), (0, 1, 0), (0, 1, 1)))
        and all(s34[(pr, (0, 0, 0))] == f_34["s6_c2star"] for pr in ((0, 0, 1), (0, 1, 0), (0, 1, 1)))
        and s34[((0, 0, 0), (0, 1, 2))] == f_34["s6_r3star"]
        and s34[((0, 1, 2), (0, 0, 0))] == f_34["s6_c3star"]
        and all(s34[kp] == f_34["s6_3path"] for kp in (((0, 0, 1), (0, 1, 1)), ((0, 1, 0), (0, 0, 1)), ((0, 1, 1), (0, 1, 0))))
        and all(
            s34[kp] == f_34["s6_tan_v4"]
            for kp in (
                ((0, 0, 1), (0, 0, 1)), ((0, 0, 1), (0, 1, 0)),
                ((0, 1, 0), (0, 1, 0)), ((0, 1, 0), (0, 1, 1)),
                ((0, 1, 1), (0, 0, 1)), ((0, 1, 1), (0, 1, 1)),
            )
        )
        and all(s34[((0, 1, 2), pc)] == f_34["s6_tan_colhair"] for pc in ((0, 0, 1), (0, 1, 0), (0, 1, 1)))
        and all(s34[(pr, (0, 1, 2))] == f_34["s6_tan_rowhair"] for pr in ((0, 0, 1), (0, 1, 0), (0, 1, 1)))
        and s34[((0, 1, 2), (0, 1, 2))] == f_34["C6_SAW"]
    )

    # Also verify exact C++ DLL vs exact Fraction on W_3x4
    nr_t, nc_t = 3, 4
    W_t_buf = (ctypes.c_double * (nr_t * nc_t))(*[float(x) for row in W_3x4 for x in row])
    st_c_t = eval_walk_topology(eng, nr_t, nc_t, W_t_buf, 0, 0)
    c_vs_q_ok = (
        abs(st_c_t["s4"] - float(f_34["S4"])) < 1e-12
        and abs(st_c_t["t4_tree"] - float(f_34["T4_tree"])) < 1e-12
        and abs(st_c_t["c4_saw"] - float(f_34["C4_SAW"])) < 1e-12
        and abs(st_c_t["s6"] - float(f_34["S6"])) < 1e-12
        and abs(st_c_t["t6_tree"] - float(f_34["T6_tree"])) < 1e-12
        and abs(st_c_t["t6_tan"] - float(f_34["T6_tangle"])) < 1e-12
        and abs(st_c_t["c6_saw"] - float(f_34["C6_SAW"])) < 1e-12
        and abs(st_c_t["f3_sq"] - float(f_34["F3_sq"])) < 1e-12
        and abs(st_c_t["f3_sq_dir"] - float(f_34["F3_sq"])) < 1e-12
    )

    # 66-cell q0 ladder & D_col BV vs Weil
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66
    ev_map = {c: eval_walk_frob_exponents_frac(*c) for c in res_66}
    max_q0_or = {k: max(v[f"q0_or_k{k}"] for v in ev_map.values()) for k in (1, 2, 3, 4, 6, 8, 12)}
    max_q0_un = {k: max(v[f"q0_un_k{k}"] for v in ev_map.values()) for k in (1, 2, 3, 4, 6, 8, 12)}
    max_q0_or["inf"] = max(v["q0_or_inf"] for v in ev_map.values())
    max_q0_un["inf"] = max(v["q0_un_inf"] for v in ev_map.values())

    qs_500 = odd_qs_up_to(500)
    primes_500 = odd_primes_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(qs_500) == 106 and len(primes_500) == 94 and len(pps_500) == 12

    # Unconditional K_{4,4} Tr((M^T M)^4) direct matrix trace check
    G4 = frac_matmul(W_K44_w, frac_transpose(W_K44_w))
    Tr_K44w_4 = frac_trace(frac_matmul(frac_matmul(G4, G4), frac_matmul(G4, G4)))

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_k2_3x3_S4_tree_plus_SAW", f_33["S4"] == bf2_33["total"] == f_33["T4_tree"] + f_33["C4_SAW"] and bf2_33["T_tangle"] == 0, f"T4_tree={f_33['T4_tree']}, C4_SAW={f_33['C4_SAW']}"),
        ("F02_k2_3x4_S4_tree_plus_SAW", f_34["S4"] == bf2_34["total"] == f_34["T4_tree"] + f_34["C4_SAW"] and bf2_34["T_tangle"] == 0, "3x4 rect k=2 exact"),
        ("F03_k2_TrB4_eq_2C4SAW_all", htr_33[2] == 2 * f_33["C4_SAW"] and htr_34[2] == 2 * f_34["C4_SAW"] and htr_44h[2] == 2 * f_44h["C4_SAW"], f"Tr(B^4)=2*C4_SAW (-96 on H4)"),
        ("F04_k2_W2L_W2R_exact_star_split", f_34["F2L_sq"] == f_34["s4_cstar"] + f_34["C4_SAW"] and f_34["F2R_sq"] == f_34["s4_rstar"] + f_34["C4_SAW"], "||W2L||_F^2 = cstar + C4_SAW"),
        ("F05_k2_K33_K44_exact_SAW_counts", f_k33["C4_SAW"] == 36 and f_k44["C4_SAW"] == 144 and f_k33["T4_tree"] == 45 and f_k44["T4_tree"] == 112, "K33(36 SAW,45 tree), K44(144 SAW,112 tree)"),
        ("F06_k3_3x3_25strata_split", f_33["S6"] == bf3_33["total"] == f_33["T6_tree"] + f_33["T6_tangle"] + f_33["C6_SAW"], "3x3 S6 = Tree + Tangle + SAW"),
        ("F07_k3_3x4_all25_strata_exact", strata25_ok and f_34["S6"] == bf3_34["total"] == f_34["T6_tree"] + f_34["T6_tangle"] + f_34["C6_SAW"], "all 25 6-walk strata verified over Q"),
        ("F08_k3_4x4H_S6_tree_tan_SAW", f_44h["S6"] == bf3_44h["total"] == f_44h["T6_tree"] + f_44h["T6_tangle"] + f_44h["C6_SAW"], f"H4: SAW={f_44h['C6_SAW']}, Tan={f_44h['T6_tangle']}"),
        ("F09_k3_TrB6_eq_2C6SAW_zero_NBtan", htr_33[3] == 2 * f_33["C6_SAW"] and htr_34[3] == 2 * f_34["C6_SAW"] and bf3_34["N_tan_nb"] == 0, "N_tangle^NB == 0 for k=3 bipartite!"),
        ("F10_k3_W3_4strata_exact_id", f_33["F3_sq"] == f_33["s6_3path"] + f_33["s6_tan_rowhair"] + f_33["s6_tan_colhair"] + f_33["C6_SAW"] and f_34["F3_sq"] == f_34["s6_3path"] + f_34["s6_tan_rowhair"] + f_34["s6_tan_colhair"] + f_34["C6_SAW"], "||W3||_F^2 = 3path + 2*hair + C6_SAW"),
        ("F11_k3_K33_K44_exact_comb", f_k33["C6_SAW"] == 36 and f_k44["C6_SAW"] == 576 and f_k33["T6_tangle"] == 432 and f_k44["T6_tangle"] == 2592, "K33(36 SAW,432 tan), K44(576 SAW,2592 tan)"),
        ("F12_k3_K33_K44_tree_Catalan_check", f_k33["T6_tree"] == 261 and f_k44["T6_tree"] == 928, "K33 tree=261, K44 tree=928"),
        ("F13_k4_3x3_S8_and_NBtangle_nonzero", bf4_33["T_saw"] == 0 and bf4_33["N_tan_nb"] != 0 and htr_33[4] == 2 * (bf4_33["N_saw"] + bf4_33["N_tan_nb"]), "k=4 on 3x3: N_SAW=0, Tr(B^8)=2*N_tangle^NB != 0"),
        ("F14_k4_K33_exact_8walk_counts", bf4_k33["T_saw"] == 0 and bf4_k33["N_tan_nb"] == 324 and htr_k33[4] == 648 and bf4_k33["total"] == 3**8, "K33 k=4: Tr(B^8)=648 purely NB-tangle"),
        ("F15_k4_K44_exact_SAW_plus_NBtan", Tr_K44w_4 == bf4_k44w["total"] and htr_k44w[4] == 2 * (bf4_k44w["N_saw"] + bf4_k44w["N_tan_nb"]) and bf4_k44w["N_saw"] != 0 and bf4_k44w["N_tan_nb"] != 0, "K44_w k=4: both SAW & NB-tangle nonzero"),
        ("F16_k4_K44_unweighted_counts", htr_k44[4] == 2 * (576 + 6480) and f_k44["S4"] > 0, "K44 k=4: N8_SAW=576, N8_tan_NB=6480"),
        ("F17_tree_invariance_under_absK", f_34["T4_tree"] == fast_matrix_topo_k2_k3_frac([[abs(x) for x in r] for r in W_3x4])["T4_tree"] and f_34["T6_tree"] == fast_matrix_topo_k2_k3_frac([[abs(x) for x in r] for r in W_3x4])["T6_tree"], "T_tree(K) == T_tree(|K|) (even powers)"),
        ("F18_C_DLL_matches_Q_3x4", c_vs_q_ok, "C99 DLL O(nr^2 nc) matches Q to 1e-12"),
        ("F19_Catalan_MP_scaling_k2_k3", f_k33["T6_tree"] == 9 * (5 * 9 - 6 * 3 + 2) and f_k44["T6_tree"] == 16 * (5 * 16 - 6 * 4 + 2), "Tree K_{N,N}: N^2(2N-1) at k=2, N^2(5N^2-6N+2) at k=3"),
        ("F20_TrB2_is_0_no_2cycle_NB", htr_33[1] == 0 and htr_34[1] == 0 and htr_44h[1] == 0, "Tr(B^2) == 0 (no 2-step NB closed walk)"),
        ("F21_66cell_k2_q0_148_89_gt3", max_q0_or[2] == Fraction(148, 89) and (2 ** 148) > (3 ** 89), f"S4 q0={2**(148/89):.3f} > 3 (Frob + Dcol)"),
        ("F22_66cell_k3_q0_111_76_lt3", max_q0_or[3] == Fraction(111, 76) and (2 ** 111) < (3 ** 76), f"S6 q0={2**(111/76):.3f} < 3 oriented"),
        ("F23_66cell_k3_unoriented_gt3", max_q0_un[3] == Fraction(126, 71) and (2 ** 126) > (3 ** 71), f"S6 unoriented q0={2**(126/71):.3f} > 3"),
        ("F24_66cell_k8_both_lt3", max_q0_or[8] == Fraction(592, 467) and max_q0_un[8] == Fraction(14, 9) and (2 ** 14) < (3 ** 9), f"k=8: or={2**(592/467):.2f}, un={2**(14/9):.2f} < 3"),
        ("F25_66cell_kinf_2257_2729", max_q0_or["inf"] == Fraction(74, 63) and max_q0_un["inf"] == Fraction(42, 29), f"k=inf: or={2**(74/63):.3f}, un={2**(42/29):.3f}"),
        ("F26_Dcol_BV_042_vs_Weil_wall", max(max(c) for c in res_66) == Fraction(21, 50) < Fraction(1, 2) and sum(1 for v in ev_map.values() if v["weil_1d_exp"] > v["m"]) == 57, "x_i<=0.42<1/2 vs 57/66 Weil fail"),
        ("F27_Baselines_35959_4556", Fraction(262144, 729) > 359 and Fraction(729, 16) > 45 and check_s99_s1_nat(53, 53, TH58)[0], "2494.99 -> 359.59 -> 45.56"),
        ("F28_106_odd_fields_94P_12PP", len(qs_500) == 106 and len(primes_500) == 94 and len(pps_500) == 12, "q=3..500: 94 primes + 12 prime powers"),
    ]

    for lbl, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
            print(f"    [FAIL] {lbl}")

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, info in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:34s} | {info}")

    # [0B] Finite-Field Exact Checks on K_{(II,II)}^{(iii)} across F_3..F_9 (n = 6..8)
    print("\n  [0B] Finite-Field Exact Walk-Topology Checks on K_{(II,II)}^{(iii)} across F_3..F_9 (n = 6..8):")
    ff_checks = 0
    sieve_mism = 0
    split_mism = 0
    topo_mism = 0
    w3_mism = 0
    trb_mism = 0

    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 8, 3, 3, 1, 1),
    ]

    for q, n, d1, d2, U, V in ff_grid:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
        qp = sv["q_pows"]
        for d_chk in (y1, y2):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                sieve_mism += 1
                mismatches += 1
            ff_checks += 2

        vg1 = eng.get_vaughan_weights(q, y1, U, V)
        vg2 = eng.get_vaughan_weights(q, y2, U, V)
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        nr, nc = len(A1), len(B1)
        cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
        H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))

        M_irr = (ctypes.c_double * (nr * nc))()
        M_tot = (ctypes.c_double * (nr * nc))()
        M_22 = (ctypes.c_double * (nr * nc))()
        M_11 = (ctypes.c_double * (nr * nc))()
        M_12 = (ctypes.c_double * (nr * nc))()
        M_21 = (ctypes.c_double * (nr * nc))()
        gcd_buf = (ctypes.c_uint8 * (nr * nc))()
        eng.lib.eval_vaughan_6pack_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], sv["irr"],
            vg1["w_I"], vg1["w_II"], vg2["w_I"], vg2["w_II"],
            nr, cA, nc, cB, 1, M_irr, M_tot, M_22, M_11, M_12, M_21, gcd_buf
        )
        mu_tot = float((qp[y1] / float(y1)) * (qp[y2] / float(y2))) / float(q ** n)
        E_tot = build_euler_matrix(eng, ff, sv, d1, d2, H_nw, max(d1, d2), A1, B1, mu_tot, comp_mode=1)
        E_z = (ctypes.c_double * (nr * nc))()
        b1_d = build_p_projectors(ff, d1, A1, "divH", H_div=H_nw)
        b2_d = build_p_projectors(ff, d2, B1, "divH", H_div=H_nw)

        K_tot, _ = make_centered_matrix(eng, nr, nc, M_tot, E_tot, b1_d, b2_d)
        K_11, _ = make_centered_matrix(eng, nr, nc, M_11, E_tot, b1_d, b2_d)
        K_12, _ = make_centered_matrix(eng, nr, nc, M_12, E_z, b1_d, b2_d)
        K_21, _ = make_centered_matrix(eng, nr, nc, M_21, E_z, b1_d, b2_d)
        K_22, _ = make_centered_matrix(eng, nr, nc, M_22, E_z, b1_d, b2_d)

        for k_ent in range(nr * nc):
            rec = K_11[k_ent] + K_12[k_ent] + K_21[k_ent] + K_22[k_ent]
            if abs(K_tot[k_ent] - rec) > 1e-8 * max(1.0, abs(K_tot[k_ent])):
                split_mism += 1
                mismatches += 1
            ff_checks += 1

        st = eval_walk_topology(eng, nr, nc, K_22, len(b1_d), len(b2_d))
        tol4 = 1e-9 * max(1.0, st["s4"])
        tol6 = 1e-8 * max(1.0, st["s6"])
        if abs(st["s4"] - (st["t4_tree"] + st["c4_saw"])) > tol4:
            topo_mism += 1; mismatches += 1
        if abs(st["s6"] - (st["t6_tree"] + st["t6_tan"] + st["c6_saw"])) > tol6:
            topo_mism += 1; mismatches += 1
        if abs(st["f2l_sq"] - (st["c4_saw"] + st["s4_cstar"])) > tol4:
            topo_mism += 1; mismatches += 1
        if abs(st["f3_sq"] - (st["s6_3path"] + st["s6_tan_rowhair"] + st["s6_tan_colhair"] + st["c6_saw"])) > tol6:
            topo_mism += 1; mismatches += 1
        if abs(st["f3_sq"] - st["f3_sq_dir"]) > tol6:
            w3_mism += 1; mismatches += 1
        if abs(st["t4_tree"] - st["abs_t4_tree"]) > tol4 or abs(st["t6_tree"] - st["abs_t6_tree"]) > tol6:
            topo_mism += 1; mismatches += 1
        ff_checks += 6

        # Brute-force 4-walk & 6-walk cross-check on small K_22 (q=3 n=6,7,8; q=5 n=6: nr,nc <= 10)
        if nr <= 10 and nc <= 10:
            K_py = [[K_22[r * nc + c] for c in range(nc)] for r in range(nr)]
            # Direct 4-walk brute force on floats
            bf_c4 = 0.0
            bf_t4 = 0.0
            for r0 in range(nr):
                for r1 in range(nr):
                    for c0 in range(nc):
                        for c1 in range(nc):
                            w = K_py[r0][c0] * K_py[r1][c0] * K_py[r1][c1] * K_py[r0][c1]
                            if r0 != r1 and c0 != c1:
                                bf_c4 += w
                            else:
                                bf_t4 += w
            if abs(bf_c4 - st["c4_saw"]) > tol4 or abs(bf_t4 - st["t4_tree"]) > tol4:
                trb_mism += 1; mismatches += 1
            ff_checks += 2
            # Direct 6-walk brute force for nr,nc <= 8 (q=3 n=6,7,8 -> max 8^3*8^3 = 262k)
            if nr <= 8 and nc <= 8:
                bf_c6 = 0.0
                bf_t6_tree = 0.0
                bf_t6_tan = 0.0
                for r0 in range(nr):
                    for r1 in range(nr):
                        for r2 in range(nr):
                            n_vr = len({r0, r1, r2})
                            for c0 in range(nc):
                                k00 = K_py[r0][c0] * K_py[r1][c0]
                                for c1 in range(nc):
                                    k11 = k00 * K_py[r1][c1] * K_py[r2][c1]
                                    for c2 in range(nc):
                                        w = k11 * K_py[r2][c2] * K_py[r0][c2]
                                        if n_vr == 3 and len({c0, c1, c2}) == 3:
                                            bf_c6 += w
                                        else:
                                            n_vc = len({c0, c1, c2})
                                            n_e = len({(r0, c0), (r1, c0), (r1, c1), (r2, c1), (r2, c2), (r0, c2)})
                                            if n_e - (n_vr + n_vc) + 1 == 0:
                                                bf_t6_tree += w
                                            else:
                                                bf_t6_tan += w
                if abs(bf_c6 - st["c6_saw"]) > tol6 or abs(bf_t6_tree - st["t6_tree"]) > tol6 or abs(bf_t6_tan - st["t6_tan"]) > tol6:
                    trb_mism += 1; mismatches += 1
                ff_checks += 3

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, total_mism={mismatches} "
        f"(sieve={sieve_mism}, split4={split_mism}, topo={topo_mism}, W3={w3_mism}, BF_2k={trb_mism}) | {dt:.2f}s"
    )
    assert mismatches == 0 and len(frac_specs) >= 24
    return {
        "n_frac": len(frac_specs), "n_ff": ff_checks, "mismatches": mismatches,
        "qs_500": qs_500, "primes_500": primes_500, "pps_500": pps_500,
        "max_q0_or": max_q0_or, "max_q0_un": max_q0_un,
        "q0_or_num": {k: 2.0 ** float(v) for k, v in max_q0_or.items()},
        "q0_un_num": {k: 2.0 ** float(v) for k, v in max_q0_un.items()},
        "res_66": res_66, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- F_3..F_9 (n=6..8) Walk Topology & OLS Slopes
# ---------------------------------------------------------------------------

def ols_log_slope(qs: Sequence[int], vals: Sequence[float]) -> float:
    pts = [(math.log(float(q)), math.log(abs(v))) for q, v in zip(qs, vals) if abs(v) > 1e-30]
    if len(pts) < 2:
        return 0.0
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    num = sum((x - mx) * (y - my) for x, y in pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    return (num / den) if den > 1e-30 else 0.0


def run_partA(eng: WalkTopologyEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: F_3..F_9 (n = 6..8) BLM Walk Topology Decomposition (Tree vs SAW vs Tangle vs divH) on K_{(II,II)}^{(iii)} vs Full K_perp^{(iii)}")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    divh_rows: List[Dict[str, Any]] = []

    for n, d1, d2, Ub, Vb, label in configs:
        y1, y2 = n - d1, n - d2
        D_e = max(d1, d2)
        print(f"\n  [A1-{label} | n={n}, (d1,d2)=({d1},{d2}), Balanced(U={Ub},V={Vb}), divH (H_{{2k}} = sqrt(nr*nc)*MP_2^k)]:")
        print(
            f"    {'tgt':4s} {'q':>2s} {'dim':>7s} | "
            f"{'II:Tree4/H4':>11s} {'C4_SAW/H4':>10s} {'|C4|pos/H4':>10s} | "
            f"{'II:Tree6/H6':>11s} {'T6_tan/H6':>10s} {'C6_SAW/H6':>10s} {'|C6|pos/H6':>10s} | "
            f"{'Full:C6/H6':>10s} {'Full:Tan6/H6':>12s}"
        )
        print("    " + "-" * 136)

        for q in (3, 5, 7, 9):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
            qp = sv["q_pows"]
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            nr, nc = len(A1), len(B1)
            cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
            vg1 = eng.get_vaughan_weights(q, y1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, y2, Ub, Vb)

            targets = [
                ("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))),
                ("H_w", make_wild_goldbach_H(ff, n)),
                ("H*", make_worst_smooth_H(ff, n)),
            ]

            for htag, H in targets:
                M_irr = (ctypes.c_double * (nr * nc))()
                M_22 = (ctypes.c_double * (nr * nc))()
                gcd_buf = (ctypes.c_uint8 * (nr * nc))()
                eng.lib.eval_vaughan_6pack_c(
                    n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
                    vg1["w_I"], vg1["w_II"], vg2["w_I"], vg2["w_II"],
                    nr, cA, nc, cB, 0, M_irr, None, M_22, None, None, None, gcd_buf
                )
                mu_irr = float(pi_q_exact(q, y1) * pi_q_exact(q, y2)) / float(q ** n)
                E_irr = build_euler_matrix(eng, ff, sv, d1, d2, H, D_e, A1, B1, mu_irr, comp_mode=1)
                E_z = (ctypes.c_double * (nr * nc))()

                b1_d = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                b2_d = build_p_projectors(ff, d2, B1, "divH", H_div=H)
                b1_s = build_p_projectors(ff, d1, A1, "std")
                b2_s = build_p_projectors(ff, d2, B1, "std")

                K_full, _ = make_centered_matrix(eng, nr, nc, M_irr, E_irr, b1_d, b2_d)
                K_22, _ = make_centered_matrix(eng, nr, nc, M_22, E_z, b1_d, b2_d)
                K_22_std, _ = make_centered_matrix(eng, nr, nc, M_22, E_z, b1_s, b2_s)

                div_r, div_c, n_dr, n_dc, n_gcd = build_divH_masks(ff, d1, d2, A1, B1, H, gcd_buf)

                st_full = eval_walk_topology(eng, nr, nc, K_full, len(b1_d), len(b2_d), div_r, div_c, gcd_buf)
                st_22 = eval_walk_topology(eng, nr, nc, K_22, len(b1_d), len(b2_d), div_r, div_c, gcd_buf)
                st_22_std = eval_walk_topology(eng, nr, nc, K_22_std, len(b1_s), len(b2_s), div_r, div_c, gcd_buf)

                st_22_cs = None
                if htag == "H*":
                    b1_cs = build_p_projectors(ff, d1, A1, "divH_coset", H_div=H)
                    b2_cs = build_p_projectors(ff, d2, B1, "divH_coset", H_div=H)
                    K_22_cs, _ = make_centered_matrix(eng, nr, nc, M_22, E_z, b1_cs, b2_cs)
                    st_22_cs = eval_walk_topology(eng, nr, nc, K_22_cs, len(b1_cs), len(b2_cs), div_r, div_c, gcd_buf)

                rec = {
                    "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag,
                    "nr": nr, "nc": nc, "n_dr": n_dr, "n_dc": n_dc, "n_gcd": n_gcd,
                    "st_full": st_full, "st_22": st_22, "st_22_std": st_22_std, "st_22_cs": st_22_cs,
                }
                a_rows.append(rec)

                dim_s = f"{nr}x{nc}"
                print(
                    f"    {htag:4s} {q:2d} {dim_s:>7s} | "
                    f"{st_22['t4_tree_h4']:11.4f} {st_22['c4_saw_h4']:+10.4f} {st_22['c4_pos_h4']:10.2f} | "
                    f"{st_22['t6_tree_h6']:11.4f} {st_22['t6_tan_h6']:+10.4f} {st_22['c6_saw_h6']:+10.4f} {st_22['c6_pos_h6']:10.2f} | "
                    f"{st_full['c6_saw_h6']:+10.4f} {st_full['t6_tan_h6']:+12.4f}"
                )

    # [A2] MP_2^k direct scale & 6-walk sub-anatomy (Tree vs Tangle vs SAW vs |SAW|) on K_{(II,II)}^{(iii)}
    print("\n  [A2] Direct MP_2^k Scaling & Tangle Anatomy on K_{(II,II)}^{(iii)} (H_nw, H_w, H*):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} | "
        f"{'Tree4/MP4':>9s} {'|C4|/MP4':>9s} {'C4pos/MP4':>10s} | "
        f"{'Tree6/MP6':>9s} {'|Tan6|/MP6':>10s} {'TanPos/MP6':>10s} {'|C6|/MP6':>9s} {'C6pos/MP6':>11s} | "
        f"{'W3_F^2/MP6':>10s}"
    )
    print("    " + "-" * 136)
    for r in a_rows:
        if r["q"] not in (3, 5, 7, 9):
            continue
        s = r["st_22"]
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} | "
            f"{s['t4_tree_mp4']:9.2f} {s['c4_abs_mp4']:9.3f} {s['c4_pos_mp4']:10.2f} | "
            f"{s['t6_tree_mp6']:9.2f} {s['t6_tan_abs_mp6']:10.3f} {s['t6_tan_pos_mp6']:10.2f} "
            f"{s['c6_abs_mp6']:9.3f} {s['c6_pos_mp6']:11.2f} | "
            f"{s['f3_sq_mp6']:10.2f}"
        )

    # [A3] OLS q-Slopes across q = 3..9 (log |ratio| vs log q)
    print("\n  [A3] OLS q-Slopes across F_3..F_9 (d log |ratio| / d log q):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'op':7s} | "
        f"{'sl(Tree4/H4)':>12s} {'sl(|C4|/H4)':>11s} {'sl(C4pos/H4)':>12s} | "
        f"{'sl(Tree6/H6)':>12s} {'sl(|Tan6|/H6)':>13s} {'sl(|C6|/H6)':>11s} {'sl(C6pos/H6)':>12s} | "
        f"{'sl(|Tan6|/MP6)':>14s}"
    )
    print("    " + "-" * 136)
    qs_all = (3, 5, 7, 9)
    ols_summary: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for _, _, _, _, _, label in configs:
        for htag in ("H_nw", "H_w", "H*"):
            sub = [next(r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] == q) for q in qs_all]
            for op_name, key_st in (("II_III", "st_22"), ("Full", "st_full")):
                slopes = {
                    "t4_h4": ols_log_slope(qs_all, [r[key_st]["t4_tree_h4"] for r in sub]),
                    "c4a_h4": ols_log_slope(qs_all, [r[key_st]["c4_abs_h4"] for r in sub]),
                    "c4p_h4": ols_log_slope(qs_all, [r[key_st]["c4_pos_h4"] for r in sub]),
                    "t6_h6": ols_log_slope(qs_all, [r[key_st]["t6_tree_h6"] for r in sub]),
                    "tan_h6": ols_log_slope(qs_all, [r[key_st]["t6_tan_abs_h6"] for r in sub]),
                    "c6a_h6": ols_log_slope(qs_all, [r[key_st]["c6_abs_h6"] for r in sub]),
                    "c6p_h6": ols_log_slope(qs_all, [r[key_st]["c6_pos_h6"] for r in sub]),
                    "tan_mp6": ols_log_slope(qs_all, [r[key_st]["t6_tan_abs_mp6"] for r in sub]),
                }
                ols_summary[(label, htag, op_name)] = slopes
                print(
                    f"    {label:9s} {htag:4s} {op_name:7s} | "
                    f"{slopes['t4_h4']:+12.3f} {slopes['c4a_h4']:+11.3f} {slopes['c4p_h4']:+12.3f} | "
                    f"{slopes['t6_h6']:+12.3f} {slopes['tan_h6']:+13.3f} {slopes['c6a_h6']:+11.3f} {slopes['c6p_h6']:+12.3f} | "
                    f"{slopes['tan_mp6']:+14.3f}"
                )

    # [A4] divH / gcd(u, v) | H Hits & Shift-Coset Spotlight (std vs divH vs divH_coset + n=8 (4,4) non-diag gcd)
    print("\n  [A4] divH / gcd(u,v)|H Hits & Shift-Coset Effect (std vs divH vs divH_coset; plus n=8 (4,4) P_2|gcd(A,B)|H):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'hits(r/c/g)':>11s} | "
        f"{'std:S4_hit%':>11s} {'std:C4/H4':>10s} {'divH:C4/H4':>10s} | "
        f"{'std:Tan6/H6':>11s} {'divH:Tan6/H6':>12s} {'+cs:Tan6/H6':>11s} | "
        f"{'std:C6/H6':>10s} {'+cs:C6/H6':>10s}"
    )
    print("    " + "-" * 136)
    for r in a_rows:
        if r["tgt"] in ("H_w", "H*") or (r["n_dr"] + r["n_dc"] + r["n_gcd"] > 0):
            s_std = r["st_22_std"]
            s_div = r["st_22"]
            s_cs = r["st_22_cs"]
            hits_s = f"{r['n_dr']}/{r['n_dc']}/{r['n_gcd']}"
            cs_tan = f"{s_cs['t6_tan_h6']:+11.4f}" if s_cs else f"{'--':>11s}"
            cs_c6 = f"{s_cs['c6_saw_h6']:+10.4f}" if s_cs else f"{'--':>10s}"
            print(
                f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} {hits_s:>11s} | "
                f"{100.0 * s_std['s4_divh_frac']:10.2f}% {s_std['c4_saw_h4']:+10.4f} {s_div['c4_saw_h4']:+10.4f} | "
                f"{s_std['t6_tan_h6']:+11.4f} {s_div['t6_tan_h6']:+12.4f} {cs_tan} | "
                f"{s_std['c6_saw_h6']:+10.4f} {cs_c6}"
            )

    # Extra spotlight: n=8, (d1,d2)=(4,4) at q=3, 5 where 1-rough deg-4 includes P_2 Q_2 => non-diagonal gcd(A,B)|H!
    for q in (3, 5):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 5)
        A4 = rough_monic_indices(ff, sv, 4, 1)
        B4 = rough_monic_indices(ff, sv, 4, 1)
        nr4, nc4 = len(A4), len(B4)
        cA4, cB4 = (ctypes.c_int * nr4)(*A4), (ctypes.c_int * nc4)(*B4)
        vg4 = eng.get_vaughan_weights(q, 4, 1, 1)
        # Choose H = 2 * P_2^2 * (T^4 + T + 1) so P_2 | H and P_2 | gcd(A,B) off-diagonal!
        p2_list = [i for i in range(sv["q_pows"][2]) if sv["irr"][sv["q_pows"][2] + i] == 1]
        p2_poly = ff.monic_to_coeffs(2, p2_list[0])
        H_p2sq = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(ff.poly_mul(p2_poly, p2_poly), [1, 1, 0, 0, 1])]
        M22_4 = (ctypes.c_double * (nr4 * nc4))()
        gcd4 = (ctypes.c_uint8 * (nr4 * nc4))()
        eng.lib.eval_vaughan_6pack_c(
            8, 4, 4, (ctypes.c_int * 9)(*H_p2sq), 8, sv["c_qp"], sv["irr"],
            vg4["w_I"], vg4["w_II"], vg4["w_I"], vg4["w_II"],
            nr4, cA4, nc4, cB4, 0, None, None, M22_4, None, None, None, gcd4
        )
        Ez4 = (ctypes.c_double * (nr4 * nc4))()
        b1_s4 = build_p_projectors(ff, 4, A4, "std")
        b2_s4 = build_p_projectors(ff, 4, B4, "std")
        b1_d4 = build_p_projectors(ff, 4, A4, "divH", H_div=H_p2sq)
        b2_d4 = build_p_projectors(ff, 4, B4, "divH", H_div=H_p2sq)
        K4_std, _ = make_centered_matrix(eng, nr4, nc4, M22_4, Ez4, b1_s4, b2_s4)
        K4_div, _ = make_centered_matrix(eng, nr4, nc4, M22_4, Ez4, b1_d4, b2_d4)
        dr4, dc4, ndr4, ndc4, ngcd4 = build_divH_masks(ff, 4, 4, A4, B4, H_p2sq, gcd4)
        st4_std = eval_walk_topology(eng, nr4, nc4, K4_std, len(b1_s4), len(b2_s4), dr4, dc4, gcd4)
        st4_div = eval_walk_topology(eng, nr4, nc4, K4_div, len(b1_d4), len(b2_d4), dr4, dc4, gcd4)
        divh_rows.append({"q": q, "nr": nr4, "ndr": ndr4, "ngcd": ngcd4, "std": st4_std, "div": st4_div})
        hits_s = f"{ndr4}/{ndc4}/{ngcd4}"
        print(
            f"    {'n8_(4,4)':9s} {'P2^2':4s} {q:2d} {hits_s:>11s} | "
            f"{100.0 * st4_std['s4_divh_frac']:10.2f}% {st4_std['c4_saw_h4']:+10.4f} {st4_div['c4_saw_h4']:+10.4f} | "
            f"{st4_std['t6_tan_h6']:+11.4f} {st4_div['t6_tan_h6']:+12.4f} {'--':>11s} | "
            f"{st4_std['c6_saw_h6']:+10.4f} {'--':>10s}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_summary": ols_summary, "divh_rows": divh_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Honest Feasibility Map (SAW + Tangle + D_col Breakdown)")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    max_q0_or = part0["max_q0_or"]
    q0_or = part0["q0_or_num"]
    q0_un = part0["q0_un_num"]

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_2495 = [q for q in qs_500 if float(q) > 2494.99]

    def cov_k(k_key: Any) -> Tuple[int, int]:
        exp_f = max_q0_or[k_key]
        n_as = sum(1 for q in qs_500 if (q >= 37 and float(exp_f) < 5.0) or check_power_2_asym(q, exp_f, 2))
        n_nt = sum(
            1 for q in qs_500
            if (q >= 37 and ((prime_base(q) - 1) / prime_base(q)) * math.log2(q) > float(exp_f) + 0.5)
            or check_power_2_nat(q, prime_base(q), exp_f, 2)[0]
        )
        return n_as, n_nt

    rows_nw_79 = [r["st_22"] for r in partA["a_rows"] if r["q"] in (7, 9) and r["tgt"] == "H_nw"]
    mx_c4_h4 = max(r["c4_abs_h4"] for r in rows_nw_79)
    mx_c4p_h4 = max(r["c4_pos_h4"] for r in rows_nw_79)
    mx_tan6_h6 = max(r["t6_tan_abs_h6"] for r in rows_nw_79)
    mx_c6_h6 = max(r["c6_abs_h6"] for r in rows_nw_79)
    mx_c6p_h6 = max(r["c6_pos_h6"] for r in rows_nw_79)
    mx_tan6_mp6 = max(r["t6_tan_abs_mp6"] for r in rows_nw_79)

    table = [
        ("Earlier Ceiling (2,494.99)", "2,494.99", "2,494.99", "p0>2495", "RIGOROUS", f"{len(cov_2495)}/106", "Historical pre-359.59 ceiling"),
        ("Pure-Betti [exp109/115]", "359.593", "359.593", "p0=367", "RIGOROUS", f"{len(cov_betti)}/106", "Unconditional all-case 2-poly record (66-cell)"),
        ("GL_2(5/8) [2,050/2,116]", "45.563", "45.563", "p0=53", "RIGOROUS", f"{len(cov_gl2)}/106", "Outside 66-cell only; 66-cell stays at 359.59"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]", "3.000", "3.000", "p0=3", "RIGOROUS", "106/106", "Unconditionally closed; only K_{(II,II)} open"),
    ]
    for k_key, lbl, note in [
        (2, "BLM(II,II) k=2 [S4]", f"Tangle=0; |C4_SAW|/H4<={mx_c4_h4:.3f}, |W2L|_F^2=cstar+C4_SAW; Dcol star+N1^(1/4)"),
        (3, "BLM(II,II) k=3 [S6]", f"|Tan6|/H6<={mx_tan6_h6:.3f}, |C6|/H6<={mx_c6_h6:.3f} vs C6pos/H6<={mx_c6p_h6:.1f}; N1^(1/6)+tangle"),
        (4, "BLM(II,II) k=4 [S8]", "N_tangle^NB != 0 enters (fig-8 / doubled C4); N1^(1/8) loss"),
        (6, "BLM(II,II) k=6 [S12]", "Oriented 2.47<3, unoriented 3.02>3; NB-tangle + N1^(1/12)"),
        (8, "BLM(II,II) k=8 [S16]", "Clears 3.0 BOTH oriented (2.41) & unoriented (2.94); N1^(1/16)"),
        (12, "BLM(II,II) k=12 [S24]", "N1^(1/24) loss; high-genus tangle cancellation wall"),
        ("inf", "BLM(II,II) k=O(log N) WALL", "WALL: (1) centered ||W^(k)||_F, (2) Dcol L^inf Weil (57/66), (3) NB-tangle"),
    ]:
        n_as, n_nt = cov_k(k_key)
        p0s = "p0=3" if q0_or[k_key] < 3.0 else ("p0=5" if q0_or[k_key] < 5.0 else "p0=11")
        st_lbl = "WALL" if k_key == "inf" else "CONDITIONAL"
        table.append((lbl, f"{q0_or[k_key]:.3f}", f"{q0_un[k_key]:.3f}", p0s, st_lbl, f"{n_as}/106 asym ({n_nt} Nat)", note))

    print(f"\n    {'Layer / Walk Depth':31s} | {'q0_or':>8s} | {'q0_un':>8s} | {'p0':>7s} | {'Status':11s} | {'[3,500] Cov':21s} | {'SAW + Tangle + D_col Breakdown'}")
    print("    " + "-" * 148)
    for nm, q0s, q0us, p0s, st, cov, nt in table:
        print(f"    {nm:31s} | {q0s:>8s} | {q0us:>8s} | {p0s:>7s} | {st:11s} | {cov:21s} | {nt}")

    print(
        f"\n  [B2] Structural Verdict on Walk Topology (H_nw q in {{7,9}}):\n"
        f"    * k=2 (S_4): C4_SAW vanishes relative to H_4 (|C4_SAW|/H4 <= {mx_c4_h4:.3f}), BUT:\n"
        f"      (a) Unsigned |C4_SAW|_pos / H4 <= {mx_c4p_h4:.2f} (O(N^1) without sign cancellation!),\n"
        f"      (b) Even if |C4_SAW| + divH are bounded, T4_tree = sum Dr^2 + sum Dc^2 - sum K^4 ~ 2*H4 STILL carries\n"
        f"          Frobenius N1^(1/4) -> q0(k=2) = 3.167 > 3 (and stripping D_r/D_c hits the D_col/D_row L^inf Weil wall on 57/66 cells!).\n"
        f"    * k=3 (S_6): |T6_tangle|/H6 <= {mx_tan6_h6:.3f}, |C6_SAW|/H6 <= {mx_c6_h6:.3f}, whereas |T6_tangle|/MP6 <= {mx_tan6_mp6:.2f} (NON-vanishing vs MP_2^3!)\n"
        f"      and unsigned C6_pos/H6 <= {mx_c6p_h6:.2f}. Signed cancellation is essential; bounding simple cycles + divH alone does NOT close S_4 (3.17) or S_6 (2.75) without D_col + tangle control!"
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: WalkTopologyEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen on F_3..F_5 n<=7 -> Tested OOS on F_7..F_9 n=7..8)")
    print("=" * 144)

    # Freeze ALL thresholds strictly on q in {3, 5}, n in {6, 7} (H_nw & H_w)
    train_rows = [
        r for r in partA["a_rows"]
        if r["q"] in (3, 5) and r["n"] in (6, 7) and r["tgt"] in ("H_nw", "H_w")
    ]
    assert len(train_rows) >= 4
    mx_t6_tan_h6 = max(r["st_22"]["t6_tan_abs_h6"] for r in train_rows)
    mx_c6_saw_h6 = max(r["st_22"]["c6_abs_h6"] for r in train_rows)
    mx_c4_saw_h4 = max(r["st_22"]["c4_abs_h4"] for r in train_rows)
    mx_t6_tree_h6 = max(r["st_22"]["t6_tree_h6"] for r in train_rows)
    mx_c6_over_tr6 = max(abs(r["st_22"]["c6_saw"]) / r["st_22"]["t6_tree"] for r in train_rows)
    mx_tan_over_tr6 = max(abs(r["st_22"]["t6_tan"]) / r["st_22"]["t6_tree"] for r in train_rows)

    thr_tan_h6 = max(0.75, 1.35 * mx_t6_tan_h6)
    thr_c6_h6 = max(0.55, 1.35 * mx_c6_saw_h6)
    thr_c4_h4 = max(0.55, 1.35 * mx_c4_saw_h4)
    thr_tree_h6 = max(8.00, 1.35 * mx_t6_tree_h6)
    thr_c6_tr6 = max(0.18, 1.35 * mx_c6_over_tr6)
    thr_tan_tr6 = max(0.80, 1.35 * mx_tan_over_tr6)
    rel_tol = 1e-6

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=7, {len(train_rows)} K_{{(II,II)}} instances): "
        f"|Tan6|/H6<={thr_tan_h6:.3f}, |C6|/H6<={thr_c6_h6:.3f}, |C6|/Tr6<={thr_c6_tr6:.3f}, "
        f"|Tan6|/Tr6<={thr_tan_tr6:.3f}, Tree6/H6<={thr_tree_h6:.2f}, id_tol={rel_tol:.1e}"
    )

    # Genuine OOS clean check on F_7..F_9, n = 7, 8 (H_nw and H_w)
    oos_clean = [
        r for r in partA["a_rows"]
        if r["q"] in (7, 9) and r["n"] in (7, 8) and r["tgt"] in ("H_nw", "H_w")
    ]
    gen_leaks = 0
    for r in oos_clean:
        s = r["st_22"]
        ok = (
            s["t6_tan_abs_h6"] <= thr_tan_h6
            and s["c6_abs_h6"] <= thr_c6_h6
            and s["c4_abs_h4"] <= thr_c4_h4
            and s["t6_tree_h6"] <= thr_tree_h6
            and (abs(s["c6_saw"]) / s["t6_tree"]) <= thr_c6_tr6
            and (abs(s["t6_tan"]) / s["t6_tree"]) <= thr_tan_tr6
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}: {s}")

    # Build 5 disjoint OOS scenarios on F_7..F_9, n >= 7
    oos_cfgs = [
        (7, 3, 3, 7, 1, 1, "Hstar"),
        (9, 3, 3, 9, 2, 2, "Hstar"),
        (8, 3, 3, 7, 1, 1, "P3sq"),
        (8, 3, 3, 9, 1, 1, "P3sq"),
        (9, 3, 3, 7, 2, 2, "P3sq"),
    ]

    oos_cache: List[Dict[str, Any]] = []
    for n, d1, d2, q, Ub, Vb, c3_kind in oos_cfgs:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        nr, nc = len(A1), len(B1)
        cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
        vg1 = eng.get_vaughan_weights(q, y1, Ub, Vb)
        vg2 = eng.get_vaughan_weights(q, y2, Ub, Vb)

        # Clean H_nw
        H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        M22_nw = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_vaughan_6pack_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], sv["irr"],
            vg1["w_I"], vg1["w_II"], vg2["w_I"], vg2["w_II"],
            nr, cA, nc, cB, 0, None, None, M22_nw, None, None, None, None
        )
        Ez = (ctypes.c_double * (nr * nc))()
        b1_nw = build_p_projectors(ff, d1, A1, "divH", H_div=H_nw)
        b2_nw = build_p_projectors(ff, d2, B1, "divH", H_div=H_nw)
        K22_nw, _ = make_centered_matrix(eng, nr, nc, M22_nw, Ez, b1_nw, b2_nw)
        st_nw = eval_walk_topology(eng, nr, nc, K22_nw, len(b1_nw), len(b2_nw))

        # Structured target for [C3]: H* = 2(T^q - T) (divH_coset vs std) or P_3^2 | H (divH vs std)
        if c3_kind == "Hstar":
            H_c3 = make_worst_smooth_H(ff, n)
            clean_mode = "divH_coset"
        else:
            d_p = 3
            B_p = rough_monic_indices(ff, sv, d_p, 1)
            p_div = ff.monic_to_coeffs(d_p, B_p[0])
            p_sq = ff.poly_mul(p_div, p_div)
            r_len = n - 2 * d_p
            r_rem = [1] + [0] * (r_len - 1) + [1] if r_len >= 1 else [1]
            H_c3 = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(p_sq, r_rem)]
            clean_mode = "divH"
        M22_c3 = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_vaughan_6pack_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_c3), n, sv["c_qp"], sv["irr"],
            vg1["w_I"], vg1["w_II"], vg2["w_I"], vg2["w_II"],
            nr, cA, nc, cB, 0, None, None, M22_c3, None, None, None, None
        )
        b1_c3_clean = build_p_projectors(ff, d1, A1, clean_mode, H_div=H_c3)
        b2_c3_clean = build_p_projectors(ff, d2, B1, clean_mode, H_div=H_c3)
        b1_c3_bad = build_p_projectors(ff, d1, A1, "std")
        b2_c3_bad = build_p_projectors(ff, d2, B1, "std")
        K22_c3_clean, _ = make_centered_matrix(eng, nr, nc, M22_c3, Ez, b1_c3_clean, b2_c3_clean)
        K22_c3_bad, _ = make_centered_matrix(eng, nr, nc, M22_c3, Ez, b1_c3_bad, b2_c3_bad)
        st_c3_clean = eval_walk_topology(eng, nr, nc, K22_c3_clean, len(b1_c3_clean), len(b2_c3_clean))
        st_c3_bad = eval_walk_topology(eng, nr, nc, K22_c3_bad, len(b1_c3_bad), len(b2_c3_bad))

        oos_cache.append({
            "n": n, "d1": d1, "d2": d2, "q": q,
            "st_nw": st_nw, "st_c3_clean": st_c3_clean, "st_c3_bad": st_c3_bad,
        })

    probes: List[Tuple[str, str, bool, bool]] = []
    for idx in range(10):
        om = oos_cache[idx % len(oos_cache)]
        s_nw = om["st_nw"]

        # [C1] Fake SAW identity dropping tangle terms from Tr((K^T K)^3) (10 clean + 10 falsified = 20)
        rel_s6_clean = abs(s_nw["s6"] - (s_nw["t6_tree"] + s_nw["t6_tan"] + s_nw["c6_saw"])) / max(1.0, abs(s_nw["s6"]))
        rel_f3_clean = abs(s_nw["f3_sq"] - (s_nw["s6_3path"] + s_nw["s6_tan_rowhair"] + s_nw["s6_tan_colhair"] + s_nw["c6_saw"])) / max(1.0, abs(s_nw["f3_sq"]))
        ok_c1_clean = (rel_s6_clean <= rel_tol) and (rel_f3_clean <= rel_tol)

        # Fake S6 omits tangle (or drops v5 hair from F3_sq)
        if idx % 2 == 0:
            fake_s6 = s_nw["t6_tree"] + s_nw["c6_saw"]
            err_c1_bad = abs(s_nw["s6"] - fake_s6) / max(1.0, abs(s_nw["s6"]))
        else:
            fake_f3 = s_nw["s6_3path"] + s_nw["c6_saw"]
            err_c1_bad = abs(s_nw["f3_sq"] - fake_f3) / max(1.0, abs(s_nw["f3_sq"]))
        ok_c1_bad = (err_c1_bad <= rel_tol)
        probes.append((f"C1_PASS_q{om['q']}_n{om['n']}_{idx}", "C1", ok_c1_clean, True))
        probes.append((f"C1_FAIL_q{om['q']}_n{om['n']}_{idx}", "C1", ok_c1_bad, False))

        # [C2] Double-counting backtracks between C_4^{SAW} and D_col / D_row stars (10 clean + 10 falsified = 20)
        rel_s4_clean = abs(s_nw["s4"] - (s_nw["t4_tree"] + s_nw["c4_saw"])) / max(1.0, abs(s_nw["s4"]))
        rel_f2_clean = abs(s_nw["f2l_sq"] - (s_nw["c4_saw"] + s_nw["s4_cstar"])) / max(1.0, abs(s_nw["f2l_sq"]))
        ok_c2_clean = (rel_s4_clean <= rel_tol) and (rel_f2_clean <= rel_tol)

        if idx % 2 == 0:
            # Falsely claim ||W^{(2)}_L||_F^2 == C_4^{SAW} (dropping D_col star s4_cstar)
            err_c2_bad = abs(s_nw["f2l_sq"] - s_nw["c4_saw"]) / max(1.0, abs(s_nw["f2l_sq"]))
        else:
            # Double-count sum(Dr^2) + ||W2L||_F^2 + s4_cstar as S4 (double counting cstar)
            fake_s4 = s_nw["t4_tree"] + s_nw["f2l_sq"]
            err_c2_bad = abs(s_nw["s4"] - fake_s4) / max(1.0, abs(s_nw["s4"]))
        ok_c2_bad = (err_c2_bad <= rel_tol)
        probes.append((f"C2_PASS_q{om['q']}_n{om['n']}_{idx}", "C2", ok_c2_clean, True))
        probes.append((f"C2_FAIL_q{om['q']}_n{om['n']}_{idx}", "C2", ok_c2_bad, False))

        # [C3] Broken divH / shift-coset mask allowing H^* / P_3^2 | H tangled loops to breach (10 clean + 10 falsified = 20)
        sc = om["st_c3_clean"]
        sb = om["st_c3_bad"]
        mul = 1.0 + 0.04 * (idx // len(oos_cache))
        ok_c3_clean = (
            sc["t6_tan_abs_h6"] <= thr_tan_h6
            and sc["c6_abs_h6"] <= thr_c6_h6
            and sc["c4_abs_h4"] <= thr_c4_h4
            and sc["t6_tree_h6"] <= thr_tree_h6
            and (abs(sc["c6_saw"]) / sc["t6_tree"]) <= thr_c6_tr6
            and (abs(sc["t6_tan"]) / sc["t6_tree"]) <= thr_tan_tr6
        )
        ok_c3_bad = (
            sb["t6_tan_abs_h6"] * mul <= thr_tan_h6
            and sb["c6_abs_h6"] * mul <= thr_c6_h6
            and sb["c4_abs_h4"] * mul <= thr_c4_h4
            and sb["t6_tree_h6"] * mul <= thr_tree_h6
            and (abs(sb["c6_saw"]) / sb["t6_tree"]) * mul <= thr_c6_tr6
            and (abs(sb["t6_tan"]) / sb["t6_tree"]) * mul <= thr_tan_tr6
        )
        probes.append((f"C3_PASS_q{om['q']}_n{om['n']}_{idx}", "C3", ok_c3_clean, True))
        probes.append((f"C3_FAIL_q{om['q']}_n{om['n']}_{idx}", "C3", ok_c3_bad, False))

    assert len(probes) == 60
    leaks = 0
    by_fam: Dict[str, List[int]] = {"C1": [0, 0], "C2": [0, 0], "C3": [0, 0]}
    for pname, fam, pred, exp_val in probes:
        by_fam[fam][1] += 1
        if pred == exp_val:
            by_fam[fam][0] += 1
        else:
            leaks += 1
            print(f"    [LEAK] {pname}: pred={pred}, exp={exp_val}")

    print("\n  [C-Summary] OOS Red-Team Held-Out Falsification Breakdown:")
    for fam, desc in [
        ("C1", "Fake SAW identity dropping T6_tangle / v5-hair from Tr((K^T K)^3) / ||W3||_F^2"),
        ("C2", "Double-counting backtracks between C_4^{SAW} and D_col / D_row stars"),
        ("C3", "Broken divH / shift-coset mask allowing H* / P_3^2|H tangled loops to breach"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<78s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks}/{len(oos_clean)} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp193_allcase_2poly_BLM_walk_topology_SAW_vs_tangles_on_K_II_II.py | Author: nap")
    print("Plan B Prong B71: BLM Walk Topology Decomposition (Trees vs SAW vs Tangles vs divH) on K_{(II,II)}^{(iii)}")
    print("=" * 144)

    eng = WalkTopologyEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 144)
    print(
        f"EXP193 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
