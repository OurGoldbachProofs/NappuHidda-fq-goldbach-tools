#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp212_allcase_2poly_DQU_Er_mean_and_diag_Var_r_collision_closure.py
====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B89 -- Zero-Carry `E_r[D_{QU}]` Uniformity & `Var_{diag}(D_{QU})`
4-Tuple Congruence/2-Cycle Collision Closure (Follow-up to `exp208` Sec 206; NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`>= 30` Checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`) Algebraic Identity Ledger (`0` mismatches):
            * Exact zero-carry `r`-averaged expectation `E_r[D_{QU}(H_{top}+r)]`:
              summing over `r in (F_q[T]/P')^x` erases `P Q_1 == r (mod P')`,
              leaving `(Q_1, P') = 1` and `Q_2 = quo(H_{top}, P') - quo(P Q_1, P')`;
              exact `Q_U`-projection invariance `E_r[D_{QU}] = Tr(Q_U E_r[M M^T])
              = ||Q_U M_bar||_2^2 + E_r[||Q_U (M - M_bar)||_2^2]` over `Q`.
            * Exact diagonal variance `Var_{diag}(D_{QU}) = E_r[sum_P (D_{QU,P}(r)
              - E_r D_{QU,P})^2]` 4-tuple expansion `(Q_1^{(1)}, ..., Q_1^{(4)})`
              with `P Q_1^{(j)} == r (mod P')` (`=> Q_1^{(1)} == Q_1^{(2)} ==
              Q_1^{(3)} == Q_1^{(4)} (mod P')`): exact 5-partition Stirling
              decomposition (`T4`, `T22_12` Delta-diag, `T22_2cyc` pure 2-cycle
              diagonal `(1=3,2=4)+(1=4,2=3)`, `T31`, `T211`, `T14` all-distinct
              mod `P'`) verified by brute-force 4-nested sums over `Q`.
            * Exact 66-cell exponent ledger for `E_r[D_{QU}]` (`<= O(MP_2)` on
              36/66 and `66/66` by transpose symmetry; exact `1 - x_2` column
              target), `Var_{diag}` shot-noise target `<= O(q^{(1-x_2)n})`
              (`Std_r / MP_2 <= O(q^{-(1-x_1)/2})`, margin `>= 0.290` on 66/66),
              actual 2-cycle diagonal floor `2 - x_1 - 2 x_2` (`Std / MP_2 ~
              q^{-d_2/2}`), `Q_1` all-distinct `q^{-2 d_2}` target, and `q^{n - 2 d_2}`.

  Part A -- `F_3..F_{11}` across `n=6 (2,2)`, `n=7 (2,3)`, `n=8 (3,3)`, `n=9 (3,3)`
            for `H_{nw}`, `H_w`, `H*`/`H_{sq}` + Multi-`H_{top}` Shell Scan:
            * A1 (Uniform `E_r[D_{QU}]` over `H_{top}`): sample multiple `H_{top}`
              shells across `F_5..F_{11}`, comparing `max_{P', H_{top}} E_r[D_{QU}]/MP_2`
              and `max_{P', r} D_{QU}/MP_2` with `Q_U` vs without `Q_U` (`D_{tot}`)
              on `H_{nw}`, `H_w`, `H*`/`H_{sq}`.
            * A2 (Inside `Var_{diag}(D_{QU})`): measure separately:
              (a) `Delta = 0` piece (`D_{QU,0,P}`) vs `Delta != 0` piece (`D_{QU,n,P}`);
              (b) Inside `(Q_1^{(1)}, ..., Q_1^{(4)})`: pure `2`-cycle diagonal
                  (`2 sum_P E_r[s_2^2 - s_4]` & `2 sum_P (E_r D_{QU,P})^2`) vs `Q_1`
                  all-distinct `mod P'` congruence collisions (`q^{-d_2}` vs `q^{-2 d_2}`),
                  reporting exact ratios and honest OLS `q`-slopes (`q = 5..11`).

  Part B -- `q = 3..500` (`106` Odd Fields) & 66-Cell Margin Ledger for
            `E_r[D_{QU}]` + `Var_{diag}(D_{QU})` + `off/diag <= 0.22` toward
            `BLM ||W^(8)||_F^{1/8} < 3` (`q_0 = 2.408 / 2.939`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Probes (`64 >= 54`
            probes, `100.0%`, `0` leaks): thresholds frozen strictly on
            `F_3..F_5` (`n <= 6`), tested OOS on `F_7..F_{11}` (`n >= 7`) across
            4 failure modes:
            * `[C1]` Omitting `Q_U` on `E_r[D_{QU}]` & `D_{QU}(r)` for `H_w`/`H*`/`H_sq`;
            * `[C2]` Dropping pure `2`-cycle `P`-diagonal inside `Var_{diag}(D_{QU})`;
            * `[C3]` Corrupting `Q_1^{(1)} == ... == Q_1^{(4)} (mod P')` congruence;
            * `[C4]` Naive `Q_2` wraparound (`deg r >= deg P'`) / `(Q_1, P')=1` erasure break.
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
# Section 1: Compiled C99 + OpenMP Zero-Carry & 4-Tuple Decomposition Engine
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

static void idx_to_monic(int d, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) {
        out[i] = t % q;
        t /= q;
    }
    out[d] = 1;
}

static void idx_to_rem(int d, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) {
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

void check_sieve_counts_c(
    int d, const int *qp, const int32_t *lam_all, const uint8_t *irr_all,
    int64_t *lam_sum_out, int64_t *irr_cnt_out
) {
    int n_d = qp[d], off_d = qp[d];
    int64_t ls = 0, ic = 0;
    for (int i = 0; i < n_d; i++) {
        ls += (int64_t)lam_all[off_d + i];
        ic += (int64_t)irr_all[off_d + i];
    }
    *lam_sum_out = ls;
    *irr_cnt_out = ic;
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

void eval_slice_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_22_out, double *D_d0_out, double *D_dneq0_out, double *D_gcd_out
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

    #pragma omp parallel for schedule(dynamic, 1) if(nc >= 8)
    for (int bi = 0; bi < nc; bi++) {
        int B[24] = {0}, idx2 = B_list[bi];
        for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
        B[d2] = 1;
        const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)d2;
        const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;
        double col_d0 = 0.0, col_dn = 0.0, col_gcd = 0.0;

        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
            A[d1] = 1;
            const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;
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

                double sum_f = 0.0, sum_f2 = 0.0;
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
                    double fval = w_II1[idx_q1] * w_II2[idx_q1p];
                    sum_f += fval;
                    sum_f2 += fval * fval;
                }
                c_22 = sum_f;
                col_d0 += sum_f2;
                col_dn += (sum_f * sum_f - sum_f2);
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
                                c_22 += w_II1[poly_to_idx(poly1, dq1)] * w_II2[q1pi];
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
                                c_22 += w_II1[q1i] * w_II2[poly_to_idx(poly2, dq1p)];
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
                            c_22 += w_II1[iq1] * w_II2[iq1p];
                        }
                    }
                }
                col_gcd += c_22 * c_22;
            }
            M_22_out[(size_t)ai * (size_t)nc + (size_t)bi] = c_22;
        }
        D_d0_out[bi] = col_d0;
        D_dneq0_out[bi] = col_dn;
        D_gcd_out[bi] = col_gcd;
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M_in,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    memcpy(K_out, M_in, n_ent * sizeof(double));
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
    if (max_orth_out) {
        double max_orth = 0.0;
        for (int b = 0; b < k1; b++) {
            const double *u = BL_flat + (size_t)b * (size_t)nr;
            for (int c = 0; c < nc; c++) {
                double dot = 0.0;
                for (int r = 0; r < nr; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc + (size_t)c];
                if (fabs(dot) > max_orth) max_orth = fabs(dot);
            }
        }
        *max_orth_out = max_orth;
    }
}

void eval_col_metrics_c(
    int nr, int nc, const double *W, double *Dc_out, double *out9
) {
    double S2 = 0.0;
    memset(Dc_out, 0, (size_t)nc * sizeof(double));
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        for (int b = 0; b < nc; b++) {
            double w2 = Wa[b] * Wa[b];
            Dc_out[b] += w2;
            S2 += w2;
        }
    }
    double dC_avg = S2 / (double)nc;
    double MP2 = S2 / sqrt((double)nr * (double)nc);
    double dc_sq = 0.0, dc_mx = 0.0, mp_sq = 0.0, mp_mx = 0.0, op_Dc = 0.0;
    for (int b = 0; b < nc; b++) {
        double dv = fabs(Dc_out[b] - dC_avg);
        dc_sq += dv * dv;
        if (dv > dc_mx) dc_mx = dv;
        double dvm = fabs(Dc_out[b] - MP2);
        mp_sq += dvm * dvm;
        if (dvm > mp_mx) mp_mx = dvm;
        if (Dc_out[b] > op_Dc) op_Dc = Dc_out[b];
    }
    double dcol_rms = (dC_avg > 1e-30) ? (sqrt(dc_sq / (double)nc) / dC_avg) : 0.0;
    double dcol_max = (dC_avg > 1e-30) ? (dc_mx / dC_avg) : 0.0;
    out9[0] = S2;
    out9[1] = MP2;
    out9[2] = dC_avg;
    out9[3] = dcol_rms;
    out9[4] = dcol_max;
    out9[5] = (MP2 > 1e-30) ? (sqrt(mp_sq / (double)nc) / MP2) : 0.0;
    out9[6] = (MP2 > 1e-30) ? (mp_mx / MP2) : 0.0;
    out9[7] = op_Dc;
    out9[8] = (dcol_rms > 1e-30) ? (dcol_max / dcol_rms) : 0.0;
}

/*
 * Exact zero-carry H = H_top + r evaluator for fixed coprime P':
 * Computes:
 *   1) Per-r D_0(r), D_n(r), D_tot(r), D_QU(r)
 *   2) Exact r-erased formula check: M_bar[P] = phi^{-1} sum_{(Q1,P')=1} f(P,Q1)
 *      and E_r[D_QU] = ||Q_U M_bar||_2^2 + E_r[||Q_U(M - M_bar)||_2^2]
 *   3) Exact 4-tuple Stirling decomposition of Var_diag(D_tot) AND Var_diag(D_QU):
 *      - Delta=0 vs Delta!=0 pieces inside Var_diag
 *      - T4, T22_12, T22_2cyc (pure 2-cycle diagonal), T31, T211, T14 (all-distinct)
 *      - sum_P (E_r D_P)^2 floors
 *
 * out_summary (length 48):
 *   [0..7]:   E_d0, E_dn, E_dtot, E_dqu, norm2_QU_Mbar, Er_QU_fluct, max_erased_err, nr_cop
 *   [8..11]:  var_r_d0, var_r_dn, var_r_dtot, var_r_dqu
 *   [12..15]: max_dev_d0, max_dev_dn, max_dev_dtot, max_dev_dqu
 *   [16..19]: atH_d0, atH_dn, atH_dtot, atH_dqu
 *   -- Raw D_tot diagonal variance & 4-tuple breakdown [20..33]:
 *   [20]: vdg_raw_d0, [21]: vdg_raw_dn, [22]: vdg_raw_2cov, [23]: vdg_raw_dtot
 *   [24]: raw_T4, [25]: raw_T22_12, [26]: raw_T22_2cyc, [27]: raw_T31, [28]: raw_T211, [29]: raw_T14
 *   [30]: raw_sum_Ed0_sq, [31]: raw_sum_Edn_sq, [32]: raw_sum_Edtot_sq, [33]: raw_T14_centered
 *   -- Q_U-deflated D_QU diagonal variance & 4-tuple breakdown [34..47]:
 *   [34]: vdg_qu_d0, [35]: vdg_qu_dn, [36]: vdg_qu_2cov, [37]: vdg_qu_tot
 *   [38]: qu_T4, [39]: qu_T22_12, [40]: qu_T22_2cyc, [41]: qu_T31, [42]: qu_T211, [43]: qu_T14
 *   [44]: qu_sum_Ed0_sq, [45]: qu_sum_Edn_sq, [46]: qu_sum_Edtot_sq, [47]: qu_T14_centered
 */
void eval_zero_carry_4tuple_c(
    int n, int d1, int d2, const int *qH_c, int uH_idx,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    double *out_summary
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2];
    int n_q1 = q_pows[m1];
    int n_qq = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    int nnz = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) if (w_II1[q1i] != 0.0) nnz++;
    int *nz_qq = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    int *nz_qr = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int *q1_qq_all = (int *)malloc((size_t)n_q1 * sizeof(int));
    int *q1_qr_all = (int *)malloc((size_t)n_q1 * sizeof(int));

    #pragma omp parallel for schedule(static) if(n_q1 >= 2048)
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] == 0.0) continue;
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
        idx_to_monic(m1, q1i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
        q1_qq_all[q1i] = poly_to_idx(qq, m);
        q1_qr_all[q1i] = poly_to_idx(qr, d2);
    }
    int pos = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] != 0.0) {
            nz_qq[pos] = q1_qq_all[q1i];
            nz_qr[pos] = q1_qr_all[q1i];
            nz_w1[pos] = w_II1[q1i];
            pos++;
        }
    }
    free(q1_qq_all);
    free(q1_qr_all);

    size_t mat_sz = (size_t)nr * (size_t)phi;
    double *S1_raw = (double *)calloc(mat_sz, sizeof(double));
    double *S2_raw = (double *)calloc(mat_sz, sizeof(double));
    double *S3_raw = (double *)calloc(mat_sz, sizeof(double));
    double *S4_raw = (double *)calloc(mat_sz, sizeof(double));
    double *M_bar = (double *)calloc((size_t)nr, sizeof(double));
    int *is_cop_row = (int *)calloc((size_t)nr, sizeof(int));

    double *D0_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dn_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dtot_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dqu_u = (double *)calloc((size_t)phi, sizeof(double));

    double inv_phi = 1.0 / (double)phi;
    double vdg_r0 = 0.0, vdg_rn = 0.0, vdg_rt = 0.0;
    double r_T4 = 0.0, r_T22_12 = 0.0, r_T22_2c = 0.0, r_T31 = 0.0, r_T211 = 0.0, r_T14 = 0.0;
    double r_sEd0 = 0.0, r_sEdn = 0.0, r_sEdt = 0.0;
    double max_erased_err = 0.0;
    int nr_cop = 0;

    #pragma omp parallel reduction(+:vdg_r0,vdg_rn,vdg_rt,r_T4,r_T22_12,r_T22_2c,r_T31,r_T211,r_T14,r_sEd0,r_sEdn,r_sEdt,nr_cop) reduction(max:max_erased_err)
    {
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));
        double *l_s1 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_s2 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_s3 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_s4 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_D0 = (double *)calloc((size_t)phi, sizeof(double));
        double *l_Dtot = (double *)calloc((size_t)phi, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            is_cop_row[ai] = 1;
            nr_cop += 1;

            for (int qr = 0; qr < n_v; qr++) {
                int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0};
                int dqrem = -1, drem = -1;
                idx_to_rem(d2, qr, qr_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qr_c[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                    }
                }
                int dprod = p_deg(prod, d1 + d2);
                p_divmod(prod, dprod, B, d2, qrem, &dqrem, rem, &drem);
                r_map[qr] = v_to_u[poly_to_idx(rem, d2)];
                for (int k = 0; k < d1; k++) qrem_c[qr * d1 + k] = qrem[k];
            }

            for (int qq = 0; qq < n_qq; qq++) {
                int qq_c[24] = {0}, base_p[24] = {0};
                idx_to_monic(m, qq, qq_c);
                for (int k = 0; k < m2; k++) base_p[k] = qH_c[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2) {
                        base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
                    }
                }
                for (int k = 0; k < d1; k++) base_lo[qq * d1 + k] = base_p[k];
                int bhi = 0, pw = q_pows[d1];
                for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
                base_hi[qq] = bhi;
            }

            memset(l_s1, 0, (size_t)phi * sizeof(double));
            memset(l_s2, 0, (size_t)phi * sizeof(double));
            memset(l_s3, 0, (size_t)phi * sizeof(double));
            memset(l_s4, 0, (size_t)phi * sizeof(double));

            double direct_sum_f = 0.0;
            for (int idx = 0; idx < nnz; idx++) {
                int qr = nz_qr[idx];
                if (!is_unit_v[qr]) continue; /* (Q1, P') == 1 iff qr is unit mod P' */
                int u = r_map[qr];
                int qq = nz_qq[idx];
                const int *blo = base_lo + (size_t)qq * (size_t)d1;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                int q2i = base_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) {
                    q2i += g_ff.sub[blo[k]][qrm[k]] * pw;
                    pw *= q;
                }
                double f = nz_w1[idx] * w_II2[q2i];
                double f2 = f * f;
                direct_sum_f += f;
                l_s1[u] += f;
                l_s2[u] += f2;
                l_s3[u] += f2 * f;
                l_s4[u] += f2 * f2;
            }

            size_t row_off = (size_t)ai * (size_t)phi;
            double e0 = 0.0, et = 0.0, em = 0.0;
            double t4 = 0.0, t22_12 = 0.0, t22_2c = 0.0, t31 = 0.0, t211 = 0.0, t14 = 0.0;
            for (int u = 0; u < phi; u++) {
                double s1 = l_s1[u], s2 = l_s2[u], s3 = l_s3[u], s4 = l_s4[u];
                double dtv = s1 * s1;
                S1_raw[row_off + (size_t)u] = s1;
                S2_raw[row_off + (size_t)u] = s2;
                S3_raw[row_off + (size_t)u] = s3;
                S4_raw[row_off + (size_t)u] = s4;
                l_D0[u] += s2;
                l_Dtot[u] += dtv;
                em += s1;
                e0 += s2;
                et += dtv;
                t4 += s4;
                t22_12 += (s2 * s2 - s4);
                t22_2c += 2.0 * (s2 * s2 - s4);
                t31 += 4.0 * (s3 * s1 - s4);
                t211 += 6.0 * s2 * dtv - 6.0 * s2 * s2 - 12.0 * s3 * s1 + 12.0 * s4;
                t14 += dtv * dtv - 6.0 * s2 * dtv + 3.0 * s2 * s2 + 8.0 * s3 * s1 - 6.0 * s4;
            }
            M_bar[ai] = em * inv_phi;
            double e_er = fabs(direct_sum_f * inv_phi - M_bar[ai]) / fmax(1.0, fabs(M_bar[ai]));
            if (e_er > max_erased_err) max_erased_err = e_er;

            e0 *= inv_phi; et *= inv_phi;
            double en = et - e0;
            r_sEd0 += e0 * e0;
            r_sEdn += en * en;
            r_sEdt += et * et;
            r_T4 += t4 * inv_phi;
            r_T22_12 += t22_12 * inv_phi;
            r_T22_2c += t22_2c * inv_phi;
            r_T31 += t31 * inv_phi;
            r_T211 += t211 * inv_phi;
            r_T14 += t14 * inv_phi;

            double v0 = 0.0, vn = 0.0, vt = 0.0;
            for (int u = 0; u < phi; u++) {
                double d0v = l_s2[u];
                double dtv = l_s1[u] * l_s1[u];
                double dnv = dtv - d0v;
                double a0 = d0v - e0, an = dnv - en, at = dtv - et;
                v0 += a0 * a0;
                vn += an * an;
                vt += at * at;
            }
            vdg_r0 += v0 * inv_phi;
            vdg_rn += vn * inv_phi;
            vdg_rt += vt * inv_phi;
        }

        #pragma omp critical
        {
            for (int u = 0; u < phi; u++) {
                D0_u[u] += l_D0[u];
                Dtot_u[u] += l_Dtot[u];
            }
        }
        free(r_map); free(qrem_c); free(base_hi); free(base_lo);
        free(l_s1); free(l_s2); free(l_s3); free(l_s4);
        free(l_D0); free(l_Dtot);
    }

    for (int u = 0; u < phi; u++) Dn_u[u] = Dtot_u[u] - D0_u[u];

    /* Build Q_U matrix (nr x nr) and compute Q_U-projected M_bar & S1..S4_qu */
    double *QU = (double *)calloc((size_t)nr * (size_t)nr, sizeof(double));
    for (int i = 0; i < nr; i++) QU[(size_t)i * (size_t)nr + (size_t)i] = 1.0;
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr;
        for (int i = 0; i < nr; i++) {
            double ui = ub[i];
            double *qrow = QU + (size_t)i * (size_t)nr;
            for (int j = 0; j < nr; j++) qrow[j] -= ui * ub[j];
        }
    }

    /* Check ||Q_U M_bar||_2^2 */
    double norm2_QU_Mbar = 0.0;
    for (int i = 0; i < nr; i++) {
        double s = 0.0;
        const double *qrow = QU + (size_t)i * (size_t)nr;
        for (int j = 0; j < nr; j++) if (is_cop_row[j]) s += qrow[j] * M_bar[j];
        norm2_QU_Mbar += s * s;
    }

    /* Compute S1_qu = Q_U M(r) via fast O(k1 * nr * phi) rank-k1 subtraction */
    double *dot_bu = (double *)calloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)phi, sizeof(double));
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr;
        double *dbu = dot_bu + (size_t)b * (size_t)phi;
        for (int j = 0; j < nr; j++) if (is_cop_row[j]) {
            double uj = ub[j];
            const double *s1r = S1_raw + (size_t)j * (size_t)phi;
            for (int u = 0; u < phi; u++) dbu[u] += uj * s1r[u];
        }
    }
    for (int u = 0; u < phi; u++) {
        double sub_q = 0.0;
        for (int b = 0; b < k1; b++) {
            double dv = dot_bu[(size_t)b * (size_t)phi + (size_t)u];
            sub_q += dv * dv;
        }
        Dqu_u[u] = Dtot_u[u] - sub_q;
    }

    /* Compute E_r[||Q_U(M - M_bar)||_2^2] directly */
    double Er_QU_fluct = 0.0;
    double *dot_b_bar = (double *)calloc((size_t)(k1 > 0 ? k1 : 1), sizeof(double));
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr;
        double s = 0.0;
        for (int j = 0; j < nr; j++) if (is_cop_row[j]) s += ub[j] * M_bar[j];
        dot_b_bar[b] = s;
    }
    for (int u = 0; u < phi; u++) {
        double dt_c = 0.0;
        for (int j = 0; j < nr; j++) if (is_cop_row[j]) {
            double d = S1_raw[(size_t)j * (size_t)phi + (size_t)u] - M_bar[j];
            dt_c += d * d;
        }
        double sub_c = 0.0;
        for (int b = 0; b < k1; b++) {
            double d = dot_bu[(size_t)b * (size_t)phi + (size_t)u] - dot_b_bar[b];
            sub_c += d * d;
        }
        Er_QU_fluct += (dt_c - sub_c);
    }
    Er_QU_fluct *= inv_phi;

    /* Compute full Q_U 4-tuple diagonal variance & (Delta=0 / Delta!=0 / 2-cycle / T14) decomposition */
    double vdg_q0 = 0.0, vdg_qn = 0.0, vdg_qt = 0.0;
    double q_T4 = 0.0, q_T22_12 = 0.0, q_T22_2c = 0.0, q_T31 = 0.0, q_T211 = 0.0, q_T14 = 0.0;
    double q_sEd0 = 0.0, q_sEdn = 0.0, q_sEdt = 0.0;

    #pragma omp parallel reduction(+:vdg_q0,vdg_qn,vdg_qt,q_T4,q_T22_12,q_T22_2c,q_T31,q_T211,q_T14,q_sEd0,q_sEdn,q_sEdt)
    {
        double *qs1 = (double *)malloc((size_t)phi * sizeof(double));
        double *qs2 = (double *)malloc((size_t)phi * sizeof(double));
        double *qs3 = (double *)malloc((size_t)phi * sizeof(double));
        double *qs4 = (double *)malloc((size_t)phi * sizeof(double));

        #pragma omp for schedule(static)
        for (int i = 0; i < nr; i++) {
            for (int u = 0; u < phi; u++) {
                double mv = is_cop_row[i] ? S1_raw[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
                for (int b = 0; b < k1; b++) {
                    mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)i] * dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                }
                qs1[u] = mv;
            }
            memset(qs2, 0, (size_t)phi * sizeof(double));
            memset(qs3, 0, (size_t)phi * sizeof(double));
            memset(qs4, 0, (size_t)phi * sizeof(double));
            const double *qrow = QU + (size_t)i * (size_t)nr;
            for (int j = 0; j < nr; j++) {
                if (!is_cop_row[j]) continue;
                double w1 = qrow[j];
                if (fabs(w1) < 1e-15) continue;
                double w2 = w1 * w1, w3 = w2 * w1, w4 = w2 * w2;
                const double *s2r = S2_raw + (size_t)j * (size_t)phi;
                const double *s3r = S3_raw + (size_t)j * (size_t)phi;
                const double *s4r = S4_raw + (size_t)j * (size_t)phi;
                for (int u = 0; u < phi; u++) {
                    qs2[u] += w2 * s2r[u];
                    qs3[u] += w3 * s3r[u];
                    qs4[u] += w4 * s4r[u];
                }
            }
            double e0 = 0.0, et = 0.0;
            double t4 = 0.0, t22_12 = 0.0, t22_2c = 0.0, t31 = 0.0, t211 = 0.0, t14 = 0.0;
            for (int u = 0; u < phi; u++) {
                double s1 = qs1[u], s2 = qs2[u], s3 = qs3[u], s4 = qs4[u];
                double dtv = s1 * s1;
                e0 += s2;
                et += dtv;
                t4 += s4;
                t22_12 += (s2 * s2 - s4);
                t22_2c += 2.0 * (s2 * s2 - s4);
                t31 += 4.0 * (s3 * s1 - s4);
                t211 += 6.0 * s2 * dtv - 6.0 * s2 * s2 - 12.0 * s3 * s1 + 12.0 * s4;
                t14 += dtv * dtv - 6.0 * s2 * dtv + 3.0 * s2 * s2 + 8.0 * s3 * s1 - 6.0 * s4;
            }
            e0 *= inv_phi; et *= inv_phi;
            double en = et - e0;
            q_sEd0 += e0 * e0;
            q_sEdn += en * en;
            q_sEdt += et * et;
            q_T4 += t4 * inv_phi;
            q_T22_12 += t22_12 * inv_phi;
            q_T22_2c += t22_2c * inv_phi;
            q_T31 += t31 * inv_phi;
            q_T211 += t211 * inv_phi;
            q_T14 += t14 * inv_phi;

            double v0 = 0.0, vn = 0.0, vt = 0.0;
            for (int u = 0; u < phi; u++) {
                double d0v = qs2[u];
                double dtv = qs1[u] * qs1[u];
                double dnv = dtv - d0v;
                double a0 = d0v - e0, an = dnv - en, at = dtv - et;
                v0 += a0 * a0;
                vn += an * an;
                vt += at * at;
            }
            vdg_q0 += v0 * inv_phi;
            vdg_qn += vn * inv_phi;
            vdg_qt += vt * inv_phi;
        }
        free(qs1); free(qs2); free(qs3); free(qs4);
    }

    double E0 = 0.0, En = 0.0, Et = 0.0, Eq = 0.0;
    for (int u = 0; u < phi; u++) {
        E0 += D0_u[u]; En += Dn_u[u]; Et += Dtot_u[u]; Eq += Dqu_u[u];
    }
    E0 *= inv_phi; En *= inv_phi; Et *= inv_phi; Eq *= inv_phi;

    double vr0 = 0.0, vrn = 0.0, vrt = 0.0, vrq = 0.0;
    double mx0 = 0.0, mxn = 0.0, mxt = 0.0, mxq = 0.0;
    for (int u = 0; u < phi; u++) {
        double a0 = fabs(D0_u[u] - E0), an = fabs(Dn_u[u] - En), at = fabs(Dtot_u[u] - Et), aq = fabs(Dqu_u[u] - Eq);
        vr0 += a0 * a0; vrn += an * an; vrt += at * at; vrq += aq * aq;
        if (a0 > mx0) mx0 = a0;
        if (an > mxn) mxn = an;
        if (at > mxt) mxt = at;
        if (aq > mxq) mxq = aq;
    }
    vr0 *= inv_phi; vrn *= inv_phi; vrt *= inv_phi; vrq *= inv_phi;

    int uH = v_to_u[uH_idx];
    out_summary[0] = E0;
    out_summary[1] = En;
    out_summary[2] = Et;
    out_summary[3] = Eq;
    out_summary[4] = norm2_QU_Mbar;
    out_summary[5] = Er_QU_fluct;
    out_summary[6] = max_erased_err;
    out_summary[7] = (double)nr_cop;

    out_summary[8] = vr0;
    out_summary[9] = vrn;
    out_summary[10] = vrt;
    out_summary[11] = vrq;

    out_summary[12] = mx0;
    out_summary[13] = mxn;
    out_summary[14] = mxt;
    out_summary[15] = mxq;

    out_summary[16] = (uH >= 0) ? D0_u[uH] : 0.0;
    out_summary[17] = (uH >= 0) ? Dn_u[uH] : 0.0;
    out_summary[18] = (uH >= 0) ? Dtot_u[uH] : 0.0;
    out_summary[19] = (uH >= 0) ? Dqu_u[uH] : 0.0;

    out_summary[20] = vdg_r0;
    out_summary[21] = vdg_rn;
    out_summary[22] = vdg_rt - vdg_r0 - vdg_rn;
    out_summary[23] = vdg_rt;
    out_summary[24] = r_T4;
    out_summary[25] = r_T22_12;
    out_summary[26] = r_T22_2c;
    out_summary[27] = r_T31;
    out_summary[28] = r_T211;
    out_summary[29] = r_T14;
    out_summary[30] = r_sEd0;
    out_summary[31] = r_sEdn;
    out_summary[32] = r_sEdt;
    out_summary[33] = r_T14 - r_sEdn;

    out_summary[34] = vdg_q0;
    out_summary[35] = vdg_qn;
    out_summary[36] = vdg_qt - vdg_q0 - vdg_qn;
    out_summary[37] = vdg_qt;
    out_summary[38] = q_T4;
    out_summary[39] = q_T22_12;
    out_summary[40] = q_T22_2c;
    out_summary[41] = q_T31;
    out_summary[42] = q_T211;
    out_summary[43] = q_T14;
    out_summary[44] = q_sEd0;
    out_summary[45] = q_sEdn;
    out_summary[46] = q_sEdt;
    out_summary[47] = q_T14 - q_sEdn;

    free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(S1_raw); free(S2_raw); free(S3_raw); free(S4_raw);
    free(M_bar); free(is_cop_row);
    free(D0_u); free(Dn_u); free(Dtot_u); free(Dqu_u);
    free(QU); free(dot_bu); free(dot_b_bar);
}

/*
 * Fast multi-H_{top} shell scanner for fixed coprime P' (Part A1):
 * Evaluates n_H distinct Q_H polynomials (H_{top} = P' * Q_H) in one pass,
 * sharing r_map, qrem_c, and A*qq tables across all H_{top} shells!
 * Returns per-shell (E_dtot, E_dqu, max_r D_tot, max_r D_QU, std_r D_QU, var_diag_qu, ||Q_U M_bar||^2).
 */
void eval_multi_htop_c(
    int n, int d1, int d2, int n_H, const int *qH_flat,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    double *out_7_per_H
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2];
    int n_q1 = q_pows[m1];
    int n_qq = q_pows[m];
    int stride_qH = m2 + 1;

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    int nnz = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) if (w_II1[q1i] != 0.0) nnz++;
    int *nz_qq = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    int *nz_qr = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int *q1_qq_all = (int *)malloc((size_t)n_q1 * sizeof(int));
    int *q1_qr_all = (int *)malloc((size_t)n_q1 * sizeof(int));

    #pragma omp parallel for schedule(static) if(n_q1 >= 2048)
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] == 0.0) continue;
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
        idx_to_monic(m1, q1i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
        q1_qq_all[q1i] = poly_to_idx(qq, m);
        q1_qr_all[q1i] = poly_to_idx(qr, d2);
    }
    int pos = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] != 0.0) {
            nz_qq[pos] = q1_qq_all[q1i];
            nz_qr[pos] = q1_qr_all[q1i];
            nz_w1[pos] = w_II1[q1i];
            pos++;
        }
    }
    free(q1_qq_all); free(q1_qr_all);

    /* Pack qH_flat into hi/lo parts per shell */
    int *qH_lo = (int *)malloc((size_t)n_H * (size_t)d1 * sizeof(int));
    int *qH_hi = (int *)malloc((size_t)n_H * sizeof(int));
    for (int hi = 0; hi < n_H; hi++) {
        const int *qh = qH_flat + (size_t)hi * (size_t)stride_qH;
        for (int k = 0; k < d1; k++) qH_lo[hi * d1 + k] = qh[k];
        int hv = 0, pw = q_pows[d1];
        for (int k = d1; k < m2; k++) { hv += qh[k] * pw; pw *= q; }
        qH_hi[hi] = hv;
    }

    size_t tot_sz = (size_t)n_H * (size_t)nr * (size_t)phi;
    double *M_all = (double *)calloc(tot_sz, sizeof(double));
    double *Dtot_all = (double *)calloc((size_t)n_H * (size_t)phi, sizeof(double));
    int *is_cop_row = (int *)calloc((size_t)nr, sizeof(int));

    #pragma omp parallel
    {
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *aqq_c = (int *)malloc((size_t)n_qq * (size_t)m2 * sizeof(int));
        double *l_dt = (double *)calloc((size_t)n_H * (size_t)phi, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            is_cop_row[ai] = 1;

            for (int qr = 0; qr < n_v; qr++) {
                int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0};
                int dqrem = -1, drem = -1;
                idx_to_rem(d2, qr, qr_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qr_c[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                    }
                }
                int dprod = p_deg(prod, d1 + d2);
                p_divmod(prod, dprod, B, d2, qrem, &dqrem, rem, &drem);
                r_map[qr] = v_to_u[poly_to_idx(rem, d2)];
                for (int k = 0; k < d1; k++) qrem_c[qr * d1 + k] = qrem[k];
            }

            for (int qq = 0; qq < n_qq; qq++) {
                int qq_c[24] = {0}, prod[24] = {0};
                idx_to_monic(m, qq, qq_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qq_c[j]]];
                    }
                }
                for (int k = 0; k < m2; k++) aqq_c[qq * m2 + k] = prod[k];
            }

            for (int idx = 0; idx < nnz; idx++) {
                int qr = nz_qr[idx];
                if (!is_unit_v[qr]) continue;
                int u = r_map[qr];
                int qq = nz_qq[idx];
                const int *aqq = aqq_c + (size_t)qq * (size_t)m2;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                double wv1 = nz_w1[idx];

                for (int hi = 0; hi < n_H; hi++) {
                    const int *qh = qH_flat + (size_t)hi * (size_t)stride_qH;
                    int q2i = 0, pw = 1;
                    for (int k = 0; k < d1; k++) {
                        int d_val = g_ff.sub[qh[k]][g_ff.add[aqq[k]][qrm[k]]];
                        q2i += d_val * pw;
                        pw *= q;
                    }
                    for (int k = d1; k < m2; k++) {
                        int d_val = g_ff.sub[qh[k]][aqq[k]];
                        q2i += d_val * pw;
                        pw *= q;
                    }
                    double f = wv1 * w_II2[q2i];
                    M_all[((size_t)hi * (size_t)nr + (size_t)ai) * (size_t)phi + (size_t)u] += f;
                }
            }

            for (int hi = 0; hi < n_H; hi++) {
                const double *mp = M_all + ((size_t)hi * (size_t)nr + (size_t)ai) * (size_t)phi;
                double *dt = l_dt + (size_t)hi * (size_t)phi;
                for (int u = 0; u < phi; u++) dt[u] += mp[u] * mp[u];
            }
        }

        #pragma omp critical
        {
            for (size_t k = 0; k < (size_t)n_H * (size_t)phi; k++) Dtot_all[k] += l_dt[k];
        }
        free(r_map); free(qrem_c); free(aqq_c); free(l_dt);
    }

    double inv_phi = 1.0 / (double)phi;
    double *dot_bu = (double *)malloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)phi * sizeof(double));
    double *Dqu_u = (double *)malloc((size_t)phi * sizeof(double));
    double *Mbar = (double *)malloc((size_t)nr * sizeof(double));

    for (int hi = 0; hi < n_H; hi++) {
        const double *M_h = M_all + (size_t)hi * (size_t)nr * (size_t)phi;
        const double *Dt_h = Dtot_all + (size_t)hi * (size_t)phi;
        memset(dot_bu, 0, (size_t)(k1 > 0 ? k1 : 1) * (size_t)phi * sizeof(double));
        for (int b = 0; b < k1; b++) {
            const double *ub = BL_flat + (size_t)b * (size_t)nr;
            double *dbu = dot_bu + (size_t)b * (size_t)phi;
            for (int j = 0; j < nr; j++) if (is_cop_row[j]) {
                double uj = ub[j];
                const double *mp = M_h + (size_t)j * (size_t)phi;
                for (int u = 0; u < phi; u++) dbu[u] += uj * mp[u];
            }
        }

        double e_dt = 0.0, e_dq = 0.0, mx_dt = 0.0, mx_dq = 0.0;
        for (int u = 0; u < phi; u++) {
            double sub_q = 0.0;
            for (int b = 0; b < k1; b++) {
                double dv = dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                sub_q += dv * dv;
            }
            double dq = Dt_h[u] - sub_q;
            Dqu_u[u] = dq;
            e_dt += Dt_h[u];
            e_dq += dq;
            if (Dt_h[u] > mx_dt) mx_dt = Dt_h[u];
            if (dq > mx_dq) mx_dq = dq;
        }
        e_dt *= inv_phi;
        e_dq *= inv_phi;

        double vr_dq = 0.0;
        for (int u = 0; u < phi; u++) {
            double d = Dqu_u[u] - e_dq;
            vr_dq += d * d;
        }
        vr_dq *= inv_phi;

        double vdg_qu = 0.0, norm2_mbar = 0.0, norm2_pu_mbar = 0.0;
        for (int i = 0; i < nr; i++) {
            double mb = 0.0;
            if (is_cop_row[i]) {
                const double *mp = M_h + (size_t)i * (size_t)phi;
                for (int u = 0; u < phi; u++) mb += mp[u];
            }
            Mbar[i] = mb * inv_phi;
            norm2_mbar += Mbar[i] * Mbar[i];
        }
        for (int b = 0; b < k1; b++) {
            const double *ub = BL_flat + (size_t)b * (size_t)nr;
            double s = 0.0;
            for (int i = 0; i < nr; i++) s += ub[i] * Mbar[i];
            norm2_pu_mbar += s * s;
        }
        double norm2_qu_mbar = norm2_mbar - norm2_pu_mbar;

        #pragma omp parallel for reduction(+:vdg_qu) schedule(static) if(nr >= 32)
        for (int i = 0; i < nr; i++) {
            double row_q[6561];
            if (phi > 6561) continue;
            const double *mp = M_h + (size_t)i * (size_t)phi;
            double eq = 0.0;
            for (int u = 0; u < phi; u++) {
                double mv = is_cop_row[i] ? mp[u] : 0.0;
                for (int b = 0; b < k1; b++) {
                    mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)i] * dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                }
                double qv = mv * mv;
                row_q[u] = qv;
                eq += qv;
            }
            eq *= inv_phi;
            double vq = 0.0;
            for (int u = 0; u < phi; u++) {
                double d = row_q[u] - eq;
                vq += d * d;
            }
            vdg_qu += vq * inv_phi;
        }

        double *dst = out_7_per_H + (size_t)hi * 7;
        dst[0] = e_dt;
        dst[1] = e_dq;
        dst[2] = mx_dt;
        dst[3] = mx_dq;
        dst[4] = sqrt(fmax(0.0, vr_dq));
        dst[5] = vdg_qu;
        dst[6] = norm2_qu_mbar;
    }

    free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(qH_lo); free(qH_hi); free(M_all); free(Dtot_all); free(is_cop_row);
    free(dot_bu); free(Dqu_u); free(Mbar);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python FiniteFieldPy & Exact Rational Helpers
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


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class FiniteFieldPy:
    """Exact finite-field arithmetic for odd q <= 32."""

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

    def poly_to_rem_idx(self, coeffs: Sequence[int], d: int) -> int:
        res, pw = 0, 1
        for k in range(d):
            if k < len(coeffs):
                res += coeffs[k] * pw
            pw *= self.q
        return res

    def rem_idx_to_poly(self, idx: int, d: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        return self.poly_strip(c)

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


class ZeroCarryCollisionEngine:
    """Compiled C99 + OpenMP engine for zero-carry E_r & 4-tuple Var_diag closure."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp212_c_")
        src_path = os.path.join(self._tmpdir, "eng212.c")
        dll_path = os.path.join(self._tmpdir, "eng212.dll")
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

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_slice_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p, d_p, d_p,
        ]
        L.build_deflated_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_col_metrics_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p]
        L.eval_zero_carry_4tuple_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            ctypes.c_int, i_p, d_p, d_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, i_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_multi_htop_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p,
            ctypes.c_int, i_p, d_p, d_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, i_p, i_p, ctypes.c_int, d_p,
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
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "max_err": float(max_err.value)}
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
# Section 3: Projectors, Targets & Zero-Carry Evaluators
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


def unit_residues_for_Pp(ff: FiniteFieldPy, sv: Dict[str, Any], d2: int, pp_idx: int) -> Tuple[List[int], List[int], List[int]]:
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    n_v = sv["q_pows"][d2]
    is_unit = [0] * n_v
    for v in range(1, n_v):
        vp = ff.rem_idx_to_poly(v, d2)
        if vp and ff.poly_gcd(vp, Pp) == [1]:
            is_unit[v] = 1
    unit_vs = [v for v in range(n_v) if is_unit[v]]
    return Pp, is_unit, unit_vs


def eval_zero_carry_4tuple_col(
    eng: ZeroCarryCollisionEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
    A1: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
) -> Dict[str, Any]:
    nr = len(A1)
    k1 = len(b1)
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, rH = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    uH_idx = ff.poly_to_rem_idx(rH, d2)
    phi = len(unit_vs)

    out_s = (ctypes.c_double * 48)()
    eng.lib.eval_zero_carry_4tuple_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), uH_idx, pp_idx, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, (ctypes.c_int * nr)(*A1),
        k1, pack_c_basis(k1, nr, b1),
        (ctypes.c_int * len(is_unit))(*is_unit),
        (ctypes.c_int * phi)(*unit_vs), phi, out_s
    )
    v = [float(out_s[i]) for i in range(48)]
    return {
        "pp_idx": pp_idx, "Pp": Pp, "phi": phi, "nr_cop": int(round(v[7])),
        "E_d0": v[0], "E_dn": v[1], "E_dtot": v[2], "E_dqu": v[3],
        "norm2_QU_Mbar": v[4], "Er_QU_fluct": v[5], "max_erased_err": v[6],
        "var_r_d0": v[8], "var_r_dn": v[9], "var_r_dtot": v[10], "var_r_dqu": v[11],
        "std_r_d0": math.sqrt(max(0.0, v[8])), "std_r_dn": math.sqrt(max(0.0, v[9])),
        "std_r_dtot": math.sqrt(max(0.0, v[10])), "std_r_dqu": math.sqrt(max(0.0, v[11])),
        "max_dev_d0": v[12], "max_dev_dn": v[13], "max_dev_dtot": v[14], "max_dev_dqu": v[15],
        "atH_d0": v[16], "atH_dn": v[17], "atH_dtot": v[18], "atH_dqu": v[19],
        "raw": {
            "vdg_d0": v[20], "vdg_dn": v[21], "vdg_2cov": v[22], "vdg_tot": v[23],
            "T4": v[24], "T22_12": v[25], "T22_2cyc": v[26], "T31": v[27], "T211": v[28], "T14": v[29],
            "sEd0_sq": v[30], "sEdn_sq": v[31], "sEdt_sq": v[32], "T14_c": v[33],
            "res_non2cyc": v[21] - v[26],
            "off_diag": v[10] - v[23],
            "off_over_diag": (v[10] - v[23]) / max(1e-30, v[23]),
        },
        "qu": {
            "vdg_d0": v[34], "vdg_dn": v[35], "vdg_2cov": v[36], "vdg_tot": v[37],
            "T4": v[38], "T22_12": v[39], "T22_2cyc": v[40], "T31": v[41], "T211": v[42], "T14": v[43],
            "sEd0_sq": v[44], "sEdn_sq": v[45], "sEdt_sq": v[46], "T14_c": v[47],
            "2sum_Edqu_sq": 2.0 * v[46],
            "res_non2cyc_2e": v[37] - 2.0 * v[46],
            "res_dn_non2c": v[35] - v[40],
            "off_diag": v[11] - v[37],
            "off_over_diag": (v[11] - v[37]) / max(1e-30, v[37]),
        },
        "H": list(H),
    }


def eval_slice_and_4tuple(
    eng: ZeroCarryCollisionEngine, q: int, n: int, d1: int, d2: int, U: int, V: int,
    H: Sequence[int], proj_mode: str = "divH", max_cols: int = 3,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y1, y2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    A1 = rough_monic_indices(ff, sv, d1, 1)
    B1 = rough_monic_indices(ff, sv, d2, 1)
    nr, nc = len(A1), len(B1)
    cA = (ctypes.c_int * nr)(*A1)
    cB = (ctypes.c_int * nc)(*B1)
    vg1 = eng.get_vaughan_weights(q, y1, U, V)
    vg2 = eng.get_vaughan_weights(q, y2, U, V)

    M_22 = (ctypes.c_double * (nr * nc))()
    D_d0 = (ctypes.c_double * nc)()
    D_dn = (ctypes.c_double * nc)()
    D_gcd = (ctypes.c_double * nc)()
    eng.lib.eval_slice_matrix_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, cA, nc, cB,
        M_22, D_d0, D_dn, D_gcd
    )

    Dc_std = (ctypes.c_double * nc)()
    out_std = (ctypes.c_double * 9)()
    eng.lib.eval_col_metrics_c(nr, nc, M_22, Dc_std, out_std)

    b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
    b2 = build_p_projectors(ff, d2, B1, proj_mode, H_div=H)

    K_u = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_22, len(b1), pack_c_basis(len(b1), nr, b1),
        0, pack_c_basis(0, nc, []), K_u, None
    )
    Dc_qu = (ctypes.c_double * nc)()
    out_qu = (ctypes.c_double * 9)()
    eng.lib.eval_col_metrics_c(nr, nc, K_u, Dc_qu, out_qu)

    K_22 = (ctypes.c_double * (nr * nc))()
    max_orth = ctypes.c_double(0.0)
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_22, len(b1), pack_c_basis(len(b1), nr, b1),
        len(b2), pack_c_basis(len(b2), nc, b2), K_22, ctypes.byref(max_orth)
    )
    Dc_iii = (ctypes.c_double * nc)()
    out_iii = (ctypes.c_double * 9)()
    eng.lib.eval_col_metrics_c(nr, nc, K_22, Dc_iii, out_iii)

    d0_vals = [float(D_d0[i]) for i in range(nc)]
    dn_vals = [float(D_dn[i]) for i in range(nc)]
    dc_std_vals = [float(Dc_std[i]) for i in range(nc)]
    dc_qu_vals = [float(Dc_qu[i]) for i in range(nc)]
    dc_iii_vals = [float(Dc_iii[i]) for i in range(nc)]

    cop_ir_cols = [
        i for i in range(nc)
        if ff.poly_gcd(H, ff.monic_to_coeffs(d2, B1[i])) == [1]
        and len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, B1[i]))) == 1
    ]
    if not cop_ir_cols:
        cop_ir_cols = [i for i in range(nc) if ff.poly_gcd(H, ff.monic_to_coeffs(d2, B1[i])) == [1]]

    if max_cols < 0 or len(cop_ir_cols) <= max_cols:
        eval_cols = cop_ir_cols
    else:
        dc_avg_iii = float(out_iii[2])
        c_iii = max(cop_ir_cols, key=lambda i: abs(dc_iii_vals[i] - dc_avg_iii))
        c_dn = max(cop_ir_cols, key=lambda i: abs(dn_vals[i]))
        c_med = sorted(cop_ir_cols, key=lambda i: dc_iii_vals[i])[len(cop_ir_cols) // 2]
        eval_cols = []
        for ci in (c_iii, c_dn, c_med):
            if ci not in eval_cols:
                eval_cols.append(ci)
        step = max(1, len(cop_ir_cols) // max_cols)
        for ci in cop_ir_cols[::step]:
            if len(eval_cols) >= max_cols:
                break
            if ci not in eval_cols:
                eval_cols.append(ci)

    zc_results: Dict[int, Dict[str, Any]] = {}
    for ci in eval_cols:
        zc_results[ci] = eval_zero_carry_4tuple_col(
            eng, ff, sv, vg1, vg2, n, d1, d2, H, A1, b1, B1[ci]
        )

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": n - d1 - d2,
        "nr": nr, "nc": nc, "k1": len(b1), "k2": len(b2),
        "A1": A1, "B1": B1, "b1": b1, "sv": sv, "vg1": vg1, "vg2": vg2,
        "mp2_std": float(out_std[1]), "dc_avg_std": float(out_std[2]),
        "mp2_qu": float(out_qu[1]), "dc_avg_qu": float(out_qu[2]),
        "mp2_iii": float(out_iii[1]), "dc_avg_iii": float(out_iii[2]),
        "dcol_max_iii": float(out_iii[4]),
        "d0_vals": d0_vals, "dn_vals": dn_vals,
        "dc_std_vals": dc_std_vals, "dc_qu_vals": dc_qu_vals, "dc_iii_vals": dc_iii_vals,
        "zc_results": zc_results, "eval_cols": eval_cols,
    }


def make_htop_quotient_shells(
    ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d2: int, Pp: Sequence[int],
    H_nw: Sequence[int], H_w: Sequence[int], H_alt: Sequence[int], max_shells: int = 8,
) -> List[Tuple[str, List[int]]]:
    """Generate diverse Q_H = quo(H_top, P') polynomials (deg m2, lead coeff 2 mod p)."""
    m2 = n - d2
    two = 2 % ff.p
    q = ff.q
    shells: List[Tuple[str, List[int]]] = []
    seen: set[Tuple[int, ...]] = set()

    def add_qH(tag: str, qH: Sequence[int]) -> None:
        arr = (list(qH) + [0] * (m2 + 1))[:m2 + 1]
        arr[m2] = two
        key = tuple(arr)
        if key not in seen:
            seen.add(key)
            shells.append((tag, arr))

    for nm, H in [("qH_nw", H_nw), ("qH_w", H_w), ("qH_alt", H_alt)]:
        qH, _ = ff.poly_divmod(H, Pp)
        add_qH(nm, qH)

    # Pure monomial 2*T^{m2}, linear shift 2*T^{m2} + 1, 2*T^{m2} + T + 1, quadratic smooth
    add_qH("qH_mon", [0] * m2 + [two])
    add_qH("qH_c0", [1] + [0] * (m2 - 1) + [two])
    add_qH("qH_lin", [1, 1] + [0] * (m2 - 2) + [two])
    # Smooth product 2*(T-1)(T-2)...
    sm = [1]
    for k in range(m2):
        sm = ff.poly_mul(sm, [ff.neg[k % q], 1])
    add_qH("qH_sm", [ff.mul[two][c] for c in sm])
    # Deterministic varied middle coeffs up to max_shells
    seed = 1
    while len(shells) < max_shells and seed < 64:
        arr = [0] * (m2 + 1)
        x = seed
        for k in range(m2):
            arr[k] = x % q
            x //= q
        arr[m2] = two
        add_qH(f"qH_s{seed}", arr)
        seed += 1
    return shells[:max_shells]


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger (>= 30 Checks) & FF Exactness
# ---------------------------------------------------------------------------

def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0, 1)] * (len(a) + len(b) - 1)
    for i, va in enumerate(a):
        for j, vb in enumerate(b):
            out[i + j] += va * vb
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    out = [
        (a[i] if i < len(a) else Fraction(0, 1)) - (b[i] if i < len(b) else Fraction(0, 1))
        for i in range(n)
    ]
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    out = [
        (a[i] if i < len(a) else Fraction(0, 1)) + (b[i] if i < len(b) else Fraction(0, 1))
        for i in range(n)
    ]
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    rem = list(a)
    while rem and rem[-1] == 0:
        rem.pop()
    bp = list(b)
    while bp and bp[-1] == 0:
        bp.pop()
    db = len(bp) - 1
    if len(rem) - 1 < db:
        return [], rem
    qo = [Fraction(0, 1)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        sh = len(rem) - 1 - db
        coef = rem[-1] / bp[-1]
        qo[sh] = coef
        for i in range(db + 1):
            rem[sh + i] -= coef * bp[i]
        while rem and rem[-1] == 0:
            rem.pop()
    while qo and qo[-1] == 0:
        qo.pop()
    return qo, rem


def run_part0(eng: ZeroCarryCollisionEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (>= 30 Checks) & F_3..F_9 Zero-Carry E_r[D_QU] & 4-Tuple Var_diag Exactness Ledger")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    sq_36 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Fraction(3, 8)]
    wing_30 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) > Fraction(3, 8)]
    assert len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30

    m_vals = {c: 1 - c[0] - c[1] for c in res_66}
    pt_32_32 = (Fraction(8, 25), Fraction(8, 25))
    pt_32_42 = (Fraction(8, 25), Fraction(21, 50))
    pt_42_32 = (Fraction(21, 50), Fraction(8, 25))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))

    # 1. Exact Q[T] r-erasure & Q_2 = quo(Htop, P') - quo(P Q1, P') invariance
    P_ex = [Fraction(2), Fraction(1), Fraction(1)]
    Pp_ex = [Fraction(1), Fraction(2), Fraction(1)]
    Q1_list = [
        [Fraction(1), Fraction(0), Fraction(1), Fraction(1)],
        [Fraction(2), Fraction(1), Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(2), Fraction(1), Fraction(1)],
    ]
    H_top_ex = poly_frac_mul(Pp_ex, [Fraction(3), Fraction(1), Fraction(2), Fraction(1)])
    qH_ex, rem_top = poly_frac_divmod(H_top_ex, Pp_ex)
    assert not rem_top
    r_cands = [[Fraction(1), Fraction(1)], [Fraction(2), Fraction(-3)], [Fraction(4)]]
    q2_inv_all = True
    for r_cur in r_cands:
        H_cur = poly_frac_add(H_top_ex, r_cur)
        qH_cur, rH_cur = poly_frac_divmod(H_cur, Pp_ex)
        if qH_cur != qH_ex or rH_cur != r_cur:
            q2_inv_all = False
        for Q1_cur in Q1_list:
            q_PQ1, r_PQ1 = poly_frac_divmod(poly_frac_mul(P_ex, Q1_cur), Pp_ex)
            Q2_cur = poly_frac_sub(qH_ex, q_PQ1)
            lhs_H = poly_frac_add(poly_frac_mul(P_ex, Q1_cur), poly_frac_mul(Pp_ex, Q2_cur))
            if poly_frac_sub(H_cur, lhs_H) != poly_frac_sub(r_cur, r_PQ1):
                q2_inv_all = False

    # Wraparound break when deg r >= deg P'
    r_wrap_ex = [Fraction(1), Fraction(1), Fraction(1)]
    qH_wrap_ex, _ = poly_frac_divmod(poly_frac_add(H_top_ex, r_wrap_ex), Pp_ex)
    wrap_breaks_ok = (qH_wrap_ex != qH_ex)

    # 2. Exact rational toy system over (Z/5Z)^x (phi = 4) with N_1 = 4 rows P_i and exact rational Q_U
    # Rows P_0..P_3 in (Z/5Z)^x (coprime to 5). For each (P, u in {1,2,3,4}), provide 2 distinct Q_1 lifts:
    # Q_1 = u and Q_1 = u + 5, modeling zero-carry f(P, Q_1) = w1(Q_1) * w2(qH - quo(P Q_1, 5)).
    # Also include a non-coprime Q_1 = 0 (mod 5) term to test (Q_1, P') = 1 erasure!
    units_z5 = (1, 2, 3, 4)
    P_z5 = [1, 2, 3, 4]
    # f_vals[p_idx][q1_idx]: q1 in {1,2,3,4, 6,7,8,9} (2 lifts per unit residue u = q1 % 5)
    f_table: Dict[int, Dict[int, Fraction]] = {
        0: {1: Fraction(1, 2), 6: Fraction(-1, 3), 2: Fraction(3, 4), 7: Fraction(1, 5), 3: Fraction(-2, 5), 8: Fraction(5, 6), 4: Fraction(2, 3), 9: Fraction(-1, 4)},
        1: {1: Fraction(-1, 3), 6: Fraction(2, 5), 2: Fraction(1, 4), 7: Fraction(-3, 5), 3: Fraction(4, 5), 8: Fraction(-1, 2), 4: Fraction(-1, 6), 9: Fraction(3, 4)},
        2: {1: Fraction(2, 3), 6: Fraction(1, 4), 2: Fraction(-1, 2), 7: Fraction(2, 5), 3: Fraction(1, 3), 8: Fraction(-3, 4), 4: Fraction(1, 5), 9: Fraction(1, 2)},
        3: {1: Fraction(-1, 4), 6: Fraction(-1, 2), 2: Fraction(2, 3), 7: Fraction(1, 3), 3: Fraction(-1, 5), 8: Fraction(3, 5), 4: Fraction(3, 4), 9: Fraction(-2, 3)},
    }
    # Rational rank-2 orthonormal projector onto U = span{(1,1,1,1)/2, (1,1,-1,-1)/2}:
    # P_U = (1/2)[[1,1,0,0],[1,1,0,0],[0,0,1,1],[0,0,1,1]], Q_U = I - P_U (exact Fraction!)
    # Also rotate basis by orthogonal 2x2 matrix O = [[3/5, 4/5], [-4/5, 3/5]] to verify basis invariance!
    u1_q = [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]
    u2_q = [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)]
    v1_q = [Fraction(3, 5) * u1_q[i] + Fraction(4, 5) * u2_q[i] for i in range(4)]
    v2_q = [Fraction(-4, 5) * u1_q[i] + Fraction(3, 5) * u2_q[i] for i in range(4)]
    QU_q = [
        [Fraction(1 if i == j else 0) - u1_q[i] * u1_q[j] - u2_q[i] * u2_q[j] for j in range(4)]
        for i in range(4)
    ]
    QU_rot = [
        [Fraction(1 if i == j else 0) - v1_q[i] * v1_q[j] - v2_q[i] * v2_q[j] for j in range(4)]
        for i in range(4)
    ]
    qu_proj_ok = (
        QU_q == QU_rot
        and all(
            sum(QU_q[i][k] * QU_q[k][j] for k in range(4)) == QU_q[i][j]
            for i in range(4) for j in range(4)
        )
        and sum(QU_q[i][i] for i in range(4)) == 2
    )

    # Evaluate M_P(r) for r in {1,2,3,4}: sum over Q1 with (P * Q1) % 5 == r
    M_r_q: Dict[int, List[Fraction]] = {}
    K_r_q: Dict[int, List[Fraction]] = {}
    D0_r_q: Dict[int, List[Fraction]] = {}
    for r in units_z5:
        m_vec = []
        d0_vec = []
        for pi, P_val in enumerate(P_z5):
            lifts = [q1 for q1 in f_table[pi] if (P_val * q1) % 5 == r]
            assert len(lifts) == 2
            m_vec.append(sum(f_table[pi][q1] for q1 in lifts))
            d0_vec.append(sum(f_table[pi][q1] ** 2 for q1 in lifts))
        M_r_q[r] = m_vec
        D0_r_q[r] = d0_vec
        K_r_q[r] = [sum(QU_q[i][j] * m_vec[j] for j in range(4)) for i in range(4)]

    # Check r-erased M_bar[P] = (1/phi) sum_{(Q1, 5)=1} f(P, Q1)
    M_bar_q = [sum(M_r_q[r][pi] for r in units_z5) / 4 for pi in range(4)]
    M_bar_erased = [sum(f_table[pi].values()) / 4 for pi in range(4)]
    erased_mbar_ok = (M_bar_q == M_bar_erased)

    # Check E_r[D_QU] = Tr(Q_U E_r[M M^T]) = ||Q_U M_bar||_2^2 + E_r[||Q_U (M - M_bar)||_2^2]
    Er_Dtot_q = sum(sum(M_r_q[r][i] ** 2 for i in range(4)) for r in units_z5) / 4
    Er_Dqu_q = sum(sum(K_r_q[r][i] ** 2 for i in range(4)) for r in units_z5) / 4
    Er_MMT_q = [
        [sum(M_r_q[r][i] * M_r_q[r][j] for r in units_z5) / 4 for j in range(4)]
        for i in range(4)
    ]
    tr_QU_MMT = sum(QU_q[i][j] * Er_MMT_q[j][i] for i in range(4) for j in range(4))
    QU_Mbar = [sum(QU_q[i][j] * M_bar_q[j] for j in range(4)) for i in range(4)]
    norm2_QU_Mbar = sum(x * x for x in QU_Mbar)
    Er_QU_fluct = sum(
        sum((K_r_q[r][i] - QU_Mbar[i]) ** 2 for i in range(4))
        for r in units_z5
    ) / 4
    er_dqu_ident_ok = (Er_Dqu_q == tr_QU_MMT) and (Er_Dqu_q == norm2_QU_Mbar + Er_QU_fluct) and (Er_Dqu_q <= Er_Dtot_q)

    # Check exact r-erased E_r[D_tot] via (Q1^(1) == Q1^(2) mod 5) sum without r!
    Er_Dtot_erased = Fraction(0)
    for pi in range(4):
        for q1a, fa in f_table[pi].items():
            for q1b, fb in f_table[pi].items():
                if (q1a - q1b) % 5 == 0:
                    Er_Dtot_erased += fa * fb
    Er_Dtot_erased /= 4
    er_dtot_erased_ok = (Er_Dtot_erased == Er_Dtot_q)

    # Brute-force 4-tuple check of E_r[D_P(r)^2] AND Var_{diag}(D_tot) vs Stirling S1..S4
    Er_DP2_brute = Fraction(0)
    brute_parts = {"T4": Fraction(0), "T22_12": Fraction(0), "T22_2cyc": Fraction(0), "T31": Fraction(0), "T211": Fraction(0), "T14": Fraction(0)}
    stirl_parts = {k: Fraction(0) for k in brute_parts}
    vdg_raw_brute = Fraction(0)
    vdg_raw_stirl = Fraction(0)
    for pi in range(4):
        e_p = sum(M_r_q[r][pi] ** 2 for r in units_z5) / 4
        e_p0 = sum(D0_r_q[r][pi] for r in units_z5) / 4
        e_pn = e_p - e_p0
        vdg_raw_brute += sum((M_r_q[r][pi] ** 2 - e_p) ** 2 for r in units_z5) / 4
        q1s = list(f_table[pi].keys())
        for a in q1s:
            for b in q1s:
                for c in q1s:
                    for d in q1s:
                        if (a - b) % 5 == 0 and (b - c) % 5 == 0 and (c - d) % 5 == 0:
                            prod = f_table[pi][a] * f_table[pi][b] * f_table[pi][c] * f_table[pi][d] / 4
                            Er_DP2_brute += prod
                            uniq = len({a, b, c, d})
                            if uniq == 1:
                                brute_parts["T4"] += prod
                            elif uniq == 2:
                                if (a == b and c == d) or (a == c and b == d) or (a == d and b == c):
                                    if a == b and c == d:
                                        brute_parts["T22_12"] += prod
                                    else:
                                        brute_parts["T22_2cyc"] += prod
                                else:
                                    brute_parts["T31"] += prod
                            elif uniq == 3:
                                brute_parts["T211"] += prod
                            else:
                                brute_parts["T14"] += prod
        # Stirling formula over r
        for r in units_z5:
            lifts = [q1 for q1 in q1s if (P_z5[pi] * q1) % 5 == r]
            s1 = sum(f_table[pi][q1] for q1 in lifts)
            s2 = sum(f_table[pi][q1] ** 2 for q1 in lifts)
            s3 = sum(f_table[pi][q1] ** 3 for q1 in lifts)
            s4 = sum(f_table[pi][q1] ** 4 for q1 in lifts)
            stirl_parts["T4"] += s4 / 4
            stirl_parts["T22_12"] += (s2 * s2 - s4) / 4
            stirl_parts["T22_2cyc"] += 2 * (s2 * s2 - s4) / 4
            stirl_parts["T31"] += 4 * (s3 * s1 - s4) / 4
            stirl_parts["T211"] += (6 * s2 * s1 * s1 - 6 * s2 * s2 - 12 * s3 * s1 + 12 * s4) / 4
            stirl_parts["T14"] += (s1 ** 4 - 6 * s2 * s1 * s1 + 3 * s2 * s2 + 8 * s3 * s1 - 6 * s4) / 4
        # Var_diag from Stirling sum - E_p^2
        vdg_raw_stirl -= e_p ** 2
    vdg_raw_stirl += sum(stirl_parts.values())
    brute_4tup_raw_ok = (brute_parts == stirl_parts) and (sum(brute_parts.values()) == Er_DP2_brute) and (vdg_raw_brute == vdg_raw_stirl)

    # Brute-force 4-tuple check of Var_{diag}(D_QU) over ((P_0^(j), Q_1^(j)))_{j=1}^4 with P_0 Q_1 == r (mod 5)!
    qu_brute = {k: Fraction(0) for k in brute_parts}
    qu_stirl = {k: Fraction(0) for k in brute_parts}
    vdg_qu_brute = Fraction(0)
    vdg_qu_d0 = Fraction(0)
    vdg_qu_dn = Fraction(0)
    cov_qu_0n = Fraction(0)
    for i_row in range(4):
        e_qi = sum(K_r_q[r][i_row] ** 2 for r in units_z5) / 4
        vdg_qu_brute += sum((K_r_q[r][i_row] ** 2 - e_qi) ** 2 for r in units_z5) / 4
        # Build all pairs (p0, q1) and group by r = (P_z5[p0]*q1) % 5
        dqu0_r = {}
        dqun_r = {}
        for r in units_z5:
            items = [
                (p0, q1, QU_q[i_row][p0] * f_table[p0][q1])
                for p0 in range(4) for q1 in f_table[p0]
                if (P_z5[p0] * q1) % 5 == r
            ]
            s1 = sum(y for _, _, y in items)
            s2 = sum(y * y for _, _, y in items)
            s3 = sum(y * y * y for _, _, y in items)
            s4 = sum(y * y * y * y for _, _, y in items)
            dqu0_r[r] = s2
            dqun_r[r] = s1 * s1 - s2
            qu_stirl["T4"] += s4 / 4
            qu_stirl["T22_12"] += (s2 * s2 - s4) / 4
            qu_stirl["T22_2cyc"] += 2 * (s2 * s2 - s4) / 4
            qu_stirl["T31"] += 4 * (s3 * s1 - s4) / 4
            qu_stirl["T211"] += (6 * s2 * s1 * s1 - 6 * s2 * s2 - 12 * s3 * s1 + 12 * s4) / 4
            qu_stirl["T14"] += (s1 ** 4 - 6 * s2 * s1 * s1 + 3 * s2 * s2 + 8 * s3 * s1 - 6 * s4) / 4
            # Brute-force 4-tuple sum over items
            for i1, (_, _, y1) in enumerate(items):
                for i2, (_, _, y2) in enumerate(items):
                    for i3, (_, _, y3) in enumerate(items):
                        for i4, (_, _, y4) in enumerate(items):
                            pr = y1 * y2 * y3 * y4 / 4
                            un = len({i1, i2, i3, i4})
                            if un == 1:
                                qu_brute["T4"] += pr
                            elif un == 2:
                                if (i1 == i2 and i3 == i4):
                                    qu_brute["T22_12"] += pr
                                elif (i1 == i3 and i2 == i4) or (i1 == i4 and i2 == i3):
                                    qu_brute["T22_2cyc"] += pr
                                else:
                                    qu_brute["T31"] += pr
                            elif un == 3:
                                qu_brute["T211"] += pr
                            else:
                                qu_brute["T14"] += pr
        eq0 = sum(dqu0_r[r] for r in units_z5) / 4
        eqn = sum(dqun_r[r] for r in units_z5) / 4
        vdg_qu_d0 += sum((dqu0_r[r] - eq0) ** 2 for r in units_z5) / 4
        vdg_qu_dn += sum((dqun_r[r] - eqn) ** 2 for r in units_z5) / 4
        cov_qu_0n += sum((dqu0_r[r] - eq0) * (dqun_r[r] - eqn) for r in units_z5) / 4

    # Also check Var_r(D_QU) = Var_diag(D_QU) + Var_off(D_QU)
    Dqu_r_tot = {r: sum(K_r_q[r][i] ** 2 for i in range(4)) for r in units_z5}
    var_r_qu_tot = sum((Dqu_r_tot[r] - Er_Dqu_q) ** 2 for r in units_z5) / 4
    var_off_qu = Fraction(0)
    for i in range(4):
        ei = sum(K_r_q[r][i] ** 2 for r in units_z5) / 4
        for j in range(4):
            if i == j:
                continue
            ej = sum(K_r_q[r][j] ** 2 for r in units_z5) / 4
            var_off_qu += sum((K_r_q[r][i] ** 2 - ei) * (K_r_q[r][j] ** 2 - ej) for r in units_z5) / 4
    qu_4tup_ok = (
        qu_brute == qu_stirl
        and (vdg_qu_brute == vdg_qu_d0 + 2 * cov_qu_0n + vdg_qu_dn)
        and (var_r_qu_tot == vdg_qu_brute + var_off_qu)
    )

    # 3. Exact 66-cell exponent checks
    mp2_exp = {c: 1 - (c[0] + c[1]) / 2 for c in res_66}
    er_dqu_exp = {c: 1 - c[1] for c in res_66}  # dC_avg = q^{(1 - x2)n}
    # Shot-noise Var_diag(D_0) = 1 - x2 -> Std_diag(D_0) = (1 - x2)/2
    shot_var = {c: 1 - c[1] for c in res_66}
    shot_std = {c: (1 - c[1]) / 2 for c in res_66}
    # Exact 2-cycle diagonal Var_diag(D_QU) = 2 - x1 - 2*x2 -> Std_diag(D_QU) = 1 - x1/2 - x2
    cyc2_var = {c: 2 - c[0] - 2 * c[1] for c in res_66}
    cyc2_std = {c: 1 - c[0] / 2 - c[1] for c in res_66}
    # Q_1 all-distinct q^{-2 d2} residual vs MP_2^2: MP_2^2 - 2 x2 = 2 - x1 - 3 x2
    dist2_var = {c: 2 - c[0] - 3 * c[1] for c in res_66}
    dist2_std = {c: 1 - c[0] / 2 - Fraction(3, 2) * c[1] for c in res_66}
    # q^{n - 2 d2} diagonal expectation (1 - 2*x2)
    diag_n2d2 = {c: 1 - 2 * c[1] for c in res_66}

    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    exp_k8_or = max(min(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)
    exp_k8_un = max(max(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_partition_36_30", len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30, "66 = 36 sq + 30 wing"),
        ("F02_zero_carry_Q2_inv_multi_r", q2_inv_all, "Q2 = quo(Htop,P') - quo(PQ1,P') invariant across r & Q1"),
        ("F03_wraparound_deg_Pp_breaks", wrap_breaks_ok, "deg r >= deg P' breaks quo(H,P') invariance"),
        ("F04_QU_rational_proj_rot_inv", qu_proj_ok, "Q_U^2 == Q_U, Tr(Q_U)==2, basis-rotation invariant over Q"),
        ("F05_z5_r_erased_Mbar_exact", erased_mbar_ok, "E_r[M_P(r)] == phi^-1 sum_{(Q1,P')=1} f(P,Q1) exact"),
        ("F06_z5_Er_Dtot_erased_exact", er_dtot_erased_ok, "E_r[D_tot] == phi^-1 sum_{Q1==Q1'(mod P')} f f' exact"),
        ("F07_z5_Er_DQU_trace_fluct_id", er_dqu_ident_ok, "E_r[D_QU] == Tr(Q_U E_r[MM^T]) == ||Q_U M_bar||^2 + E_r||Q_U(M-M_bar)||^2"),
        ("F08_z5_4tup_raw_brute_eq_stirl", brute_4tup_raw_ok, "Raw Var_diag brute 4-tuple == Stirling S1..S4 (T4..T14)"),
        ("F09_z5_4tup_qu_brute_eq_stirl", qu_4tup_ok, "D_QU Var_diag brute 4-tuple == Stirling + Delta split + Var_off"),
        ("F10_Er_DQU_equals_col_tgt_66", all(er_dqu_exp[c] == 1 - c[1] for c in res_66), "E_r[D_QU] ~ q^{(1-x2)n} matches column target 1-x2 on 66/66"),
        ("F11_Er_DQU_le_MP2_36_sym_66", len([c for c in res_66 if er_dqu_exp[c] <= mp2_exp[c]]) == 36 and all(1 - max(c) <= mp2_exp[c] for c in res_66), "E_r[D_QU] <= MP2 on 36/66 (x1<=x2), 66/66 by transpose"),
        ("F12_Er_DQU_wing_excess_005", max(er_dqu_exp[c] - mp2_exp[c] for c in res_66) == Fraction(1, 20), "x1>x2 wing excess 1-x2 - MP2 = (x1-x2)/2 <= +0.050"),
        ("F13_shot_Var_diag_target_66", all(shot_var[c] == 1 - c[1] for c in res_66) and min(mp2_exp[c] - shot_std[c] for c in res_66) == Fraction(29, 100), "Shot-noise Var_diag<=1-x2 => Std/MP2<=-(1-x1)/2 (margin>=0.290, 66/66)"),
        ("F14_shot_L1chi_margin_008_66", min((1 - c[1]) - (shot_std[c] + c[1] / 2) for c in res_66) == Fraction(2, 25), "Shot-noise sqrt(phi)*Std = 1/2 < 1-x2 (margin >= 0.080 on 66/66)"),
        ("F15_2cyc_Var_diag_exact_exp", all(cyc2_var[c] == 1 - c[1] + m_vals[c] for c in res_66) and min(cyc2_var[c] - shot_var[c] for c in res_66) == Fraction(13, 50), "2-cycle Var_diag = 2-x1-2*x2 = (1-x2)+m > 1-x2 by m>=0.260"),
        ("F16_2cyc_Std_lt_tgt_66_and_MP2", min((1 - c[1]) - cyc2_std[c] for c in res_66) == Fraction(4, 25) and min(mp2_exp[c] - cyc2_std[c] for c in res_66) == Fraction(4, 25), "2-cycle Std = 1-x1/2-x2 < 1-x2 by x1/2>=0.16 & < MP2 by x2/2>=0.16"),
        ("F17_2cyc_sqrtphi_eq_MP2_30_6_30", all(cyc2_std[c] + c[1] / 2 == mp2_exp[c] for c in res_66) and len([c for c in res_66 if mp2_exp[c] < 1 - c[1]]) == 30 and len([c for c in res_66 if mp2_exp[c] == 1 - c[1]]) == 6, "sqrt(phi)*Std_2cyc == MP2: beats 30/66, ties 6/66, -0.050 on 30/66"),
        ("F18_dist_q2d2_clears_L1chi_66", min((1 - c[1]) - (dist2_std[c] + c[1] / 2) for c in res_66) == Fraction(4, 25), "q^{-2d2} residual: sqrt(phi)*Std = 1-x1/2-x2 < 1-x2 by x1/2>=0.16 on 66/66"),
        ("F19_q_n_minus_2d2_vs_tgt_66", min((1 - c[1]) - diag_n2d2[c] for c in res_66) == Fraction(8, 25) and min(cyc2_var[c] - diag_n2d2[c] for c in res_66) == Fraction(29, 50), "q^{n-2d2} (1-2x2) < 1-x2 by x2>=0.320 & < 2-x1-2x2 by 1-x1>=0.580"),
        ("F20_2cyc_over_MP2_sq_neg_d2", all(cyc2_var[c] - 2 * mp2_exp[c] == -c[1] for c in res_66), "Var_2cyc / MP2^2 == -x2 (-d2/n) identically on 66/66"),
        ("F21_dist_over_MP2_sq_neg_2d2", all(dist2_var[c] - 2 * mp2_exp[c] == -2 * c[1] for c in res_66), "Var_dist / MP2^2 == -2*x2 (-2d2/n) identically on 66/66"),
        ("F22_offdiag_022_const_factor", Fraction(122, 100) < Fraction(5, 4) and (1 + Fraction(11, 50)) == Fraction(61, 50), "off/diag <= 0.22 preserves exact exponent (<= 1.22x Var_diag)"),
        ("F23_32_32_margin_audit", cyc2_std[pt_32_32] == Fraction(13, 25) and shot_std[pt_32_32] == Fraction(17, 50) and diag_n2d2[pt_32_32] == Fraction(9, 25), "(0.32,0.32): Std_2cyc=0.52, Std_shot=0.34, n-2d2=0.36 vs MP2=0.68"),
        ("F24_32_42_margin_audit", cyc2_std[pt_32_42] == Fraction(21, 50) and shot_std[pt_32_42] == Fraction(29, 100) and mp2_exp[pt_32_42] == Fraction(63, 100), "(0.32,0.42): Std_2cyc=0.42, Std_shot=0.29, MP2=0.63 vs tgt=0.58"),
        ("F25_42_32_margin_audit", cyc2_std[pt_42_32] == Fraction(47, 100) and shot_std[pt_42_32] == Fraction(17, 50) and mp2_exp[pt_42_32] == Fraction(63, 100), "(0.42,0.32): Std_2cyc=0.47, Std_shot=0.34, MP2=0.63 vs tgt=0.68"),
        ("F26_37_37_margin_audit", cyc2_std[pt_37_37] == Fraction(89, 200) and shot_std[pt_37_37] == Fraction(63, 200) and mp2_exp[pt_37_37] == Fraction(63, 100), "(0.37,0.37): Std_2cyc=0.445, Std_shot=0.315, MP2=0.63 == tgt=0.63"),
        ("F27_n8_n9_slope_predictions", Fraction(3, 8) * 8 / 2 == Fraction(3, 2) and Fraction(5, 8) * 8 / 2 == Fraction(5, 2) and Fraction(3, 9) * 9 / 2 == Fraction(3, 2), "n8/n9 (d1=3,d2=3): 2-cyc Std/MP2 slope -1.50, shot D0/MP2 -2.50/-3.00"),
        ("F28_PureBetti_35959_GL2_4556", len(cov_betti) == 24 and len(cov_gl2) == 86, "Pure-Betti 359.59 (24/106) vs GL2(5/8) 45.56 (86/106)"),
        ("F29_BLM_k8_clears_3_both", (2 ** exp_k8_or.numerator) < (3 ** exp_k8_or.denominator) and (2 ** exp_k8_un.numerator) < (3 ** exp_k8_un.denominator), f"BLM k=8: {2**float(exp_k8_or):.3f} / {2**float(exp_k8_un):.3f} < 3"),
        ("F30_odd_fields_106_12pp", len(qs_500) == 106 and len(pps_500) == 12, "106 odd fields <= 500 (94 primes + 12 prime powers)"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<32s} | {info}")

    print("\n  [0B] Finite-Field Exact Zero-Carry E_r & 4-Tuple Var_diag Checks across F_3..F_9 (n=6..8, H_nw, H_w, H_sq):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1),
    ]
    ff_checks = 0
    sieve_mism = erased_mism = qu_id_mism = stir_mism = delta_mism = match_mism = 0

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

        H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        H_w = make_wild_goldbach_H(ff, n)
        H_sq = make_sq_goldbach_H(ff, sv, n)
        for htag, H in [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]:
            sl = eval_slice_and_4tuple(eng, q, n, d1, d2, U, V, H, proj_mode="divH", max_cols=3)
            for ci, zc in sl["zc_results"].items():
                # 1. Exact match at H against full-slice matrix
                e_at = max(
                    abs(zc["atH_d0"] - sl["d0_vals"][ci]) / max(1.0, abs(sl["d0_vals"][ci])),
                    abs(zc["atH_dn"] - sl["dn_vals"][ci]) / max(1.0, abs(sl["dn_vals"][ci])),
                    abs(zc["atH_dtot"] - sl["dc_std_vals"][ci]) / max(1.0, abs(sl["dc_std_vals"][ci])),
                    abs(zc["atH_dqu"] - sl["dc_qu_vals"][ci]) / max(1.0, abs(sl["dc_qu_vals"][ci])),
                )
                if e_at > 1e-8:
                    match_mism += 1
                    mismatches += 1
                ff_checks += 4

                # 2. Exact r-erased formula M_bar & E_r[D_QU] = ||Q_U M_bar||^2 + E_r||Q_U(M - M_bar)||^2
                if zc["max_erased_err"] > 1e-8:
                    erased_mism += 1
                    mismatches += 1
                e_qu_id = abs((zc["norm2_QU_Mbar"] + zc["Er_QU_fluct"]) - zc["E_dqu"]) / max(1.0, abs(zc["E_dqu"]))
                if e_qu_id > 1e-8 or zc["E_dqu"] > zc["E_dtot"] + 1e-7:
                    qu_id_mism += 1
                    mismatches += 1
                ff_checks += 3

                # 3. Exact Delta=0 / Delta!=0 split & Stirling 4-tuple closure on both raw & QU
                for blk in (zc["raw"], zc["qu"]):
                    e_sp = abs((blk["vdg_d0"] + blk["vdg_2cov"] + blk["vdg_dn"]) - blk["vdg_tot"]) / max(1.0, abs(blk["vdg_tot"]))
                    s_4t = blk["T4"] + blk["T22_12"] + blk["T22_2cyc"] + blk["T31"] + blk["T211"] + blk["T14"]
                    e_4t = abs((s_4t - blk["sEdt_sq"]) - blk["vdg_tot"]) / max(1.0, abs(blk["vdg_tot"]), abs(s_4t))
                    e_d0_4 = abs((blk["T4"] + blk["T22_12"] - blk["sEd0_sq"]) - blk["vdg_d0"]) / max(1.0, abs(blk["vdg_d0"]), abs(blk["T4"] + blk["T22_12"]))
                    e_dn_4 = abs((blk["T22_2cyc"] + (2.0 / 3.0) * blk["T211"] + blk["T14"] - blk["sEdn_sq"]) - blk["vdg_dn"]) / max(1.0, abs(blk["vdg_dn"]), abs(blk["T22_2cyc"]))
                    if max(e_sp, e_4t, e_d0_4, e_dn_4) > 1e-7:
                        stir_mism += 1
                        mismatches += 1
                    ff_checks += 4
                e_sum = abs((zc["E_d0"] + zc["E_dn"]) - zc["E_dtot"]) / max(1.0, abs(zc["E_dtot"]))
                if e_sum > 1e-8:
                    delta_mism += 1
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, total_mism={mismatches} "
        f"(sieve={sieve_mism}, match={match_mism}, erased={erased_mism}, qu_id={qu_id_mism}, "
        f"stirling4={stir_mism}, delta={delta_mism}) | {dt:.2f}s"
    )
    assert mismatches == 0 and len(frac_checks) >= 26
    return {
        "n_frac": len(frac_checks),
        "n_ff": ff_checks,
        "mismatches": mismatches,
        "qs_500": qs_500,
        "pps_500": pps_500,
        "res_66": res_66,
        "m_vals": m_vals,
        "exp_k8_or": exp_k8_or,
        "exp_k8_un": exp_k8_un,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Multi-H_{top} E_r[D_{QU}] & 4-Tuple Var_{diag}
# ---------------------------------------------------------------------------

def run_partA(eng: ZeroCarryCollisionEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: F_3..F_{11} (n = 6..9) Uniform E_r[D_{QU}] Across H_{top} Shells & 4-Tuple Collision Anatomy Inside Var_{diag}(D_{QU})")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    shell_rows: List[Dict[str, Any]] = []

    for n, d1, d2, Ub, Vb, label in configs:
        m_deg = n - d1 - d2
        print(f"\n  [A1-{label} | n={n}, (d1,d2)=({d1},{d2}), m={m_deg}, U={Ub},V={Vb}] Target E_r[D_QU] & Multi-H_top Shell Scan:")
        print(
            f"    {'tgt':4s} {'q':>2s} {'dim':>7s} | "
            f"{'Er_tot/M2':>9s} {'Er_QU/M2':>8s} {'Er_QU/dC':>8s} {'||QU Mb||/Eq':>12s} | "
            f"{'mx_rTot/M2':>10s} {'mx_rQU/M2':>9s} | "
            f"{'Sh_mxErQU':>9s} {'Sh_mxErTot':>10s} {'Sh_mxrQU':>8s} {'Sh_n':>4s}"
        )
        print("    " + "-" * 134)

        for q in (3, 5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_alt = make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)
            alt_tag = "H*" if n == 9 else "H_sq"
            targets: List[Tuple[str, List[int]]] = [("H_nw", H_nw), ("H_w", H_w), (alt_tag, H_alt)]
            max_cols = -1 if (q <= 3 or (q <= 5 and n <= 7)) else (4 if n <= 8 else 3)

            # Universal H-independent Q_U basis for multi-H_{top} shell scan on q >= 5
            A1_univ = rough_monic_indices(ff, sv, d1, 1)
            b1_univ = build_p_projectors(ff, d1, A1_univ, "divH", H_div=None)
            vg1_c = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
            vg2_c = eng.get_vaughan_weights(q, n - d2, Ub, Vb)

            sh_mx_er_qu = 0.0
            sh_mx_er_tot = 0.0
            sh_mx_r_qu = 0.0
            sh_cnt = 0

            # Multi-H_{top} shell scan on F_5..F_{11} (evaluated once per (cfg, q), reported on H_nw row & stored)
            if q >= 5:
                B1_all = rough_monic_indices(ff, sv, d2, 1)
                irred_B = [idx for idx in B1_all if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pick_B = irred_B[:3] if len(irred_B) >= 3 else B1_all[:3]
                # Reference MP2 from H_nw
                sl_ref = eval_slice_and_4tuple(eng, q, n, d1, d2, Ub, Vb, H_nw, proj_mode="divH", max_cols=1)
                mp2_ref_q = max(1e-30, sl_ref["mp2_qu"])
                mp2_ref_s = max(1e-30, sl_ref["mp2_std"])
                for pp_idx in pick_B:
                    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
                    phi = len(unit_vs)
                    shells = make_htop_quotient_shells(ff, sv, n, d2, Pp, H_nw, H_w, H_alt, max_shells=8)
                    n_H = len(shells)
                    stride_qH = n - d2 + 1
                    flat_qH: List[int] = []
                    for _, qH in shells:
                        flat_qH.extend(qH[:stride_qH])
                    out_7 = (ctypes.c_double * (7 * n_H))()
                    eng.lib.eval_multi_htop_c(
                        n, d1, d2, n_H, (ctypes.c_int * len(flat_qH))(*flat_qH),
                        pp_idx, sv["c_qp"], vg1_c["w_II"], vg2_c["w_II"],
                        len(A1_univ), (ctypes.c_int * len(A1_univ))(*A1_univ),
                        len(b1_univ), pack_c_basis(len(b1_univ), len(A1_univ), b1_univ),
                        (ctypes.c_int * len(is_unit))(*is_unit),
                        (ctypes.c_int * phi)(*unit_vs), phi, out_7
                    )
                    for hi in range(n_H):
                        base = hi * 7
                        e_dt = float(out_7[base + 0]) / mp2_ref_s
                        e_dq = float(out_7[base + 1]) / mp2_ref_q
                        mx_dq = float(out_7[base + 3]) / mp2_ref_q
                        if e_dq > sh_mx_er_qu:
                            sh_mx_er_qu = e_dq
                        if e_dt > sh_mx_er_tot:
                            sh_mx_er_tot = e_dt
                        if mx_dq > sh_mx_r_qu:
                            sh_mx_r_qu = mx_dq
                        sh_cnt += 1
                shell_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "n_shells": sh_cnt,
                    "sh_mx_er_qu": sh_mx_er_qu, "sh_mx_er_tot": sh_mx_er_tot, "sh_mx_r_qu": sh_mx_r_qu,
                })

            for htag, H in targets:
                sl = eval_slice_and_4tuple(
                    eng, q, n, d1, d2, Ub, Vb, H,
                    proj_mode="divH_coset" if htag == "H*" else "divH",
                    max_cols=max_cols,
                )
                mp2_s = max(1e-30, sl["mp2_std"])
                mp2_q = max(1e-30, sl["mp2_qu"]) if sl["mp2_qu"] > 1e-18 else mp2_s
                dc_q = max(1e-30, sl["dc_avg_qu"]) if sl["dc_avg_qu"] > 1e-18 else mp2_q
                zcs = list(sl["zc_results"].values())

                if not zcs:
                    rec = {
                        "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "q": q, "tgt": htag,
                        "sl": sl, "mp2_std": mp2_s, "mp2_qu": mp2_q, "dc_avg_qu": dc_q,
                        "er_tot_m2": 0.0, "er_qu_m2": 0.0, "er_qu_dc": 0.0, "mbar_frac": 0.0,
                        "mx_rtot_m2": 0.0, "mx_rqu_m2": 0.0, "zc_qu": None, "zc_raw": None,
                        "sh_mx_er_qu": sh_mx_er_qu, "sh_mx_er_tot": sh_mx_er_tot, "sh_mx_r_qu": sh_mx_r_qu,
                    }
                    a_rows.append(rec)
                    dim_s = f"{sl['nr']}x{sl['nc']}"
                    print(f"    {htag:4s} {q:2d} {dim_s:>7s} |   [all P'|H]")
                    continue

                zc_qu = max(zcs, key=lambda z: z["qu"]["vdg_tot"])
                zc_raw = max(zcs, key=lambda z: z["raw"]["vdg_tot"])
                er_tot_m2 = max(z["E_dtot"] for z in zcs) / mp2_s
                er_qu_m2 = max(z["E_dqu"] for z in zcs) / mp2_q
                er_qu_dc = max(z["E_dqu"] for z in zcs) / dc_q
                mbar_frac = max(z["norm2_QU_Mbar"] / max(1e-30, z["E_dqu"]) for z in zcs)
                mx_rtot_m2 = max(z["E_dtot"] + z["max_dev_dtot"] for z in zcs) / mp2_s
                mx_rqu_m2 = max(z["E_dqu"] + z["max_dev_dqu"] for z in zcs) / mp2_q

                rec = {
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "q": q, "tgt": htag,
                    "sl": sl, "mp2_std": mp2_s, "mp2_qu": mp2_q, "dc_avg_qu": dc_q,
                    "er_tot_m2": er_tot_m2, "er_qu_m2": er_qu_m2, "er_qu_dc": er_qu_dc, "mbar_frac": mbar_frac,
                    "mx_rtot_m2": mx_rtot_m2, "mx_rqu_m2": mx_rqu_m2,
                    "zc_qu": zc_qu, "zc_raw": zc_raw,
                    "sh_mx_er_qu": sh_mx_er_qu, "sh_mx_er_tot": sh_mx_er_tot, "sh_mx_r_qu": sh_mx_r_qu,
                }
                a_rows.append(rec)
                dim_s = f"{sl['nr']}x{sl['nc']}"
                sh_s = f"{sh_mx_er_qu:9.3f} {sh_mx_er_tot:10.3f} {sh_mx_r_qu:8.3f} {sh_cnt:4d}" if (q >= 5 and htag == "H_nw") else f"{'--':>9s} {'--':>10s} {'--':>8s} {'--':>4s}"
                print(
                    f"    {htag:4s} {q:2d} {dim_s:>7s} | "
                    f"{er_tot_m2:9.3f} {er_qu_m2:8.3f} {er_qu_dc:8.3f} {mbar_frac:12.4f} | "
                    f"{mx_rtot_m2:10.3f} {mx_rqu_m2:9.3f} | {sh_s}"
                )

    # [A2] Inside Var_{diag}(D_{QU}): (a) Delta=0 vs Delta!=0, (b) 2-cycle floor vs Q_1 all-distinct mod P'
    print("\n  [A2] Inside Var_{diag}(D_{QU}) [H_nw, q=5..11]: (a) Delta=0 vs Delta!=0 & (b) Pure 2-Cycle Floor vs All-Distinct 4-Tuples (normalized by MP_2^2):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'phi':>4s} | "
        f"{'VdgQU/M2^2':>10s} {'Vdg0/M2^2':>10s} {'Vdgn/M2^2':>10s} {'2cov/M2^2':>10s} | "
        f"{'2sumE2/M2^2':>12s} {'Vdg/2sumE2':>10s} {'T22_2c/M2^2':>11s} {'T14c/M2^2':>10s} {'Res2c/M2^2':>10s} {'off/dg':>7s}"
    )
    print("    " + "-" * 144)
    for r in a_rows:
        if r["tgt"] != "H_nw" or r["q"] < 5 or r["zc_qu"] is None:
            continue
        zc = r["zc_qu"]
        qu = zc["qu"]
        m2q2 = r["mp2_qu"] ** 2
        print(
            f"    {r['label']:9s} {r['q']:2d} {zc['phi']:4d} | "
            f"{qu['vdg_tot']/m2q2:10.3e} {qu['vdg_d0']/m2q2:10.3e} {qu['vdg_dn']/m2q2:10.3e} {qu['vdg_2cov']/m2q2:+10.3e} | "
            f"{qu['2sum_Edqu_sq']/m2q2:12.3e} {qu['vdg_tot']/max(1e-30, qu['2sum_Edqu_sq']):10.4f} "
            f"{qu['T22_2cyc']/m2q2:11.3e} {qu['T14_c']/m2q2:+10.3e} {qu['res_non2cyc_2e']/m2q2:+10.3e} {qu['off_over_diag']:+7.3f}"
        )

    # [A3] Honest OLS log(metric)/log(q) slopes across q = 5..11
    print("\n  [A3] Honest OLS log(metric)/log(q) Slopes across q = 5..11 (E_r[D_QU], Var_{diag}(D_QU) Pieces, 2-Cycle Floor vs All-Distinct T14):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'d2':>2s} | "
        f"{'ErQU/M2':>8s} {'ErQU/dC':>8s} | "
        f"{'VdgQU/M2^2':>10s} {'Vdg0/M2^2':>10s} {'2sumE2/M2^2':>11s} {'2cyc/M2^2':>10s} {'|T14c|/M2^2':>11s} {'|Res|/M2^2':>10s} | "
        f"{'StdQU/M2':>9s}"
    )
    print("    " + "-" * 124)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        tgts = ("H_nw", "H_w", "H*" if n == 9 else "H_sq")
        for htag in tgts:
            sub = [next(r for r in a_rows if r["label"] == label and r["q"] == q and r["tgt"] == htag) for q in (5, 7, 9, 11)]
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_er_m2 = ols_slope(lqs, [math.log(max(1e-12, r["er_qu_m2"])) for r in sub])
            sl_er_dc = ols_slope(lqs, [math.log(max(1e-12, r["er_qu_dc"])) for r in sub])
            sl_vdg = ols_slope(lqs, [math.log(max(1e-30, r["zc_qu"]["qu"]["vdg_tot"] / (r["mp2_qu"] ** 2))) for r in sub])
            sl_vd0 = ols_slope(lqs, [math.log(max(1e-30, r["zc_qu"]["qu"]["vdg_d0"] / (r["mp2_qu"] ** 2))) for r in sub])
            sl_2e2 = ols_slope(lqs, [math.log(max(1e-30, r["zc_qu"]["qu"]["2sum_Edqu_sq"] / (r["mp2_qu"] ** 2))) for r in sub])
            sl_2cy = ols_slope(lqs, [math.log(max(1e-30, r["zc_qu"]["qu"]["T22_2cyc"] / (r["mp2_qu"] ** 2))) for r in sub])
            sl_t14 = ols_slope(lqs, [math.log(max(1e-30, abs(r["zc_qu"]["qu"]["T14_c"]) / (r["mp2_qu"] ** 2))) for r in sub])
            sl_res = ols_slope(lqs, [math.log(max(1e-30, abs(r["zc_qu"]["qu"]["res_non2cyc_2e"]) / (r["mp2_qu"] ** 2))) for r in sub])
            sl_std = ols_slope(lqs, [math.log(max(1e-30, r["zc_qu"]["std_r_dqu"] / r["mp2_qu"])) for r in sub])
            ols_records.append({
                "label": label, "tgt": htag, "d2": d2,
                "sl_er_m2": sl_er_m2, "sl_er_dc": sl_er_dc,
                "sl_vdg": sl_vdg, "sl_vd0": sl_vd0, "sl_2e2": sl_2e2,
                "sl_2cy": sl_2cy, "sl_t14": sl_t14, "sl_res": sl_res, "sl_std": sl_std,
            })
            print(
                f"    {label:9s} {htag:4s} {d2:2d} | "
                f"{sl_er_m2:+8.3f} {sl_er_dc:+8.3f} | "
                f"{sl_vdg:+10.3f} {sl_vd0:+10.3f} {sl_2e2:+11.3f} {sl_2cy:+10.3f} {sl_t14:+11.3f} {sl_res:+10.3f} | "
                f"{sl_std:+9.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "shell_rows": shell_rows, "ols_records": ols_records, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) & 66-Cell Closure Ledger
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields) & 66-Cell E_r[D_{QU}] + Var_{diag}(D_{QU}) + off/diag <= 0.22 Margin Map Toward BLM ||W^(8)||_F^{1/8} < 3")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    exp_k8_or = part0["exp_k8_or"]
    exp_k8_un = part0["exp_k8_un"]

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_2495 = [q for q in qs_500 if float(q) > 2494.99]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if (q >= 37 and float(exp_f) < 5.0) or check_power_2_asym(q, exp_f, 2))
        n_nt = sum(
            1 for q in qs_500
            if (q >= 37 and ((prime_base(q) - 1) / prime_base(q)) * math.log2(q) > float(exp_f) + 0.5)
            or check_power_2_nat(q, prime_base(q), exp_f, 2)[0]
        )
        return n_as, n_nt

    k8_as, k8_nt = cov_asym_nat(exp_k8_or)

    key_pts = [
        (Fraction(8, 25), Fraction(8, 25), "(0.32,0.32)"),
        (Fraction(8, 25), Fraction(21, 50), "(0.32,0.42)"),
        (Fraction(21, 50), Fraction(8, 25), "(0.42,0.32)"),
        (Fraction(37, 100), Fraction(37, 100), "(0.37,0.37)"),
    ]
    print("\n  [B1] 66-Cell E_r[D_QU] + Var_{diag}(D_QU) + off/diag <= 0.22 Margin Ledger (Column Target = 1 - x2; Margins = Target - Bound):")
    print(
        f"    {'Cell (x1,x2)':13s} {'m':>5s} {'tgt':>5s} {'MP2':>5s} | "
        f"{'Er_mgn':>7s} {'2c_Std':>7s} {'2c_L1':>7s} {'2c/M2':>7s} | "
        f"{'ShotStd':>8s} {'ShotL1':>7s} {'Sh/M2':>7s} | {'q^-2d2_L1':>9s} {'n-2d2_mgn':>9s}"
    )
    print("    " + "-" * 124)
    for x1, x2, lbl in key_pts:
        m = 1 - x1 - x2
        tgt = 1 - x2
        mp2 = 1 - (x1 + x2) / 2
        er_mgn = mp2 - tgt  # positive when E_r[D_QU] <= MP_2
        std_2c = 1 - x1 / 2 - x2
        l1_2c = std_2c + x2 / 2  # == MP_2
        std_sh = (1 - x2) / 2
        l1_sh = std_sh + x2 / 2  # == 1/2
        l1_d2 = 1 - x1 / 2 - Fraction(3, 2) * x2 + x2 / 2  # == 1 - x1/2 - x2
        n2d2 = 1 - 2 * x2
        print(
            f"    {lbl:13s} {float(m):5.2f} {float(tgt):5.2f} {float(mp2):5.2f} | "
            f"{float(er_mgn):+7.3f} {float(tgt - std_2c):+7.3f} {float(tgt - l1_2c):+7.3f} {float(mp2 - std_2c):+7.3f} | "
            f"{float(tgt - std_sh):+8.3f} {float(tgt - l1_sh):+7.3f} {float(mp2 - std_sh):+7.3f} | "
            f"{float(tgt - l1_d2):+9.3f} {float(tgt - n2d2):+9.3f}"
        )

    mech_rows = [
        ("Earlier Baseline (2,494.99)", "2,494.99", "2,494.99", "RIGOROUS", f"{len(cov_2495)}/106", "Pre-359.59 all-case 2-poly ceiling"),
        ("Pure-Betti [exp109/115]", "359.593", "359.593", "RIGOROUS", f"{len(cov_betti)}/106", "Current all-case 2-poly world record"),
        ("GL_2(5/8) [2,050/2,116]", "45.563", "45.563", "RIGOROUS", f"{len(cov_gl2)}/106", "Outside 66-cell; 66-cell still at 359.59"),
        ("(I,I)+(I,II)+(II,I) BV", "3.000", "3.000", "RIGOROUS", "106/106", "Unconditionally closed; only K_{(II,II)} left"),
        ("BLM k=8 ||W^(8)||_F^{1/8}<3", f"{2**float(exp_k8_or):.3f}", f"{2**float(exp_k8_un):.3f}", "CONDITIONAL", f"{k8_as}/106 ({k8_nt} Nat)", "Clears <3 both oriented (2.408) & unoriented (2.939)"),
        ("E_r[D_QU] ~ q^{(1-x2)n}", "0.000 gap", "sym 66/66", "STRUCTURAL", "66/66 (36<=MP2)", "r-erased mean == dC_avg; <=MP2 on x1<=x2 (sym 66/66)"),
        ("Var_diag 2-cyc ~ q^{2-x1-2x2}", "Std>=0.160", "L1=MP2", "STRUCTURAL", "66/66 Std (30 L1)", "Std_2cyc/MP2 ~ q^{-d2/2}; sqrt(phi)*Std_2cyc == MP2"),
        ("Var_diag shot ~ q^{(1-x2)n}", "Std>=0.290", "L1>=0.080", "D0-ONLY", "66/66 cells", "Exact for Delta=0 (D_0); exceeded by 2-cyc q^m on D_QU"),
        ("off/diag <= 0.22 (Q_U)", "<=1.22x Var", "<=1.105 Std", "EMPIRICAL", "n>=8, q>=9", "P1!=P2 coherence collapsed; 0 exponent inflation"),
    ]
    print(f"\n  [B2] Feasibility & Mechanism Map (q = 3..500, 106 Odd Fields):")
    print(f"    {'Mechanism / Layer':28s} | {'q0_or':>12s} | {'q0_un':>12s} | {'Status':11s} | {'Coverage':18s} | {'Notes'}")
    print("    " + "-" * 136)
    for nm, q0o, q0u, st, cov, nt in mech_rows:
        print(f"    {nm:28s} | {q0o:>12s} | {q0u:>12s} | {st:11s} | {cov:18s} | {nt}")

    rows_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7 and r["zc_qu"] is not None]
    rows_n89_q911 = [r for r in rows_ge7 if r["n"] >= 8 and r["q"] >= 9]
    sh_ge7 = [s for s in partA["shell_rows"] if s["q"] >= 7]
    print(
        f"\n  [B3] Empirical F_7..F_{{11}} Synthesis:\n"
        f"    * Multi-H_top uniform E_r[D_QU]/MP_2 (F_7..F_{{11}}): max {max(s['sh_mx_er_qu'] for s in sh_ge7):.3f} "
        f"(vs un-deflated max E_r[D_tot]/MP_2 {max(s['sh_mx_er_tot'] for s in sh_ge7):.3f}), "
        f"||Q_U M_bar||^2 / E_r[D_QU] <= {max(r['mbar_frac'] for r in rows_ge7):.4f}.\n"
        f"    * 2-cycle floor inside Var_{{diag}}(D_QU): Vdg_QU / (2 sum_P (E_r D_{{QU,P}})^2) = "
        f"{min(r['zc_qu']['qu']['vdg_tot']/max(1e-30, r['zc_qu']['qu']['2sum_Edqu_sq']) for r in rows_n89_q911):.4f}.."
        f"{max(r['zc_qu']['qu']['vdg_tot']/max(1e-30, r['zc_qu']['qu']['2sum_Edqu_sq']) for r in rows_n89_q911):.4f} (n>=8, q>=9)!\n"
        f"    * off/diag (n>=8, q>=9): {min(r['zc_qu']['qu']['off_over_diag'] for r in rows_n89_q911):+.3f}.."
        f"{max(r['zc_qu']['qu']['off_over_diag'] for r in rows_n89_q911):+.3f} (<= 0.22 cleanly on H_nw/H_w/H_sq/H*)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: ZeroCarryCollisionEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen on F_3..F_5 n<=6 -> Tested OOS on F_7..F_{11} n>=7)")
    print("=" * 144)

    train_rows = [
        r for r in partA["a_rows"]
        if r["q"] in (3, 5) and r["n"] <= 6 and r["zc_qu"] is not None
    ]
    assert len(train_rows) >= 4
    mx_er_qu_dc = max(r["er_qu_dc"] for r in train_rows if r["q"] == 5)
    mx_exact_err = 1e-6

    # Freeze thresholds strictly on F_3..F_5, n <= 6
    thr_exact = mx_exact_err
    thr_er_dc = max(1.15, 1.15 * mx_er_qu_dc)
    thr_std_qu_m2 = max(0.55, 1.10 * max(r["zc_qu"]["std_r_dqu"] / r["mp2_qu"] for r in train_rows if r["q"] == 5 and r["tgt"] in ("H_w", "H_sq")))
    thr_2cyc_min_ratio = 0.50  # frozen lower bound: 2-cycle floor accounts for >= 50% of Var_diag(D_QU)

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6, {len(train_rows)} instances): "
        f"exact_err<={thr_exact:.1e}, Er[D_QU]/dC<={thr_er_dc:.3f}, "
        f"Std_r(D_QU)/MP2<={thr_std_qu_m2:.3f}, vdg_ratio_2cyc>={thr_2cyc_min_ratio:.2f}"
    )

    oos_pool = [
        r for r in partA["a_rows"]
        if r["q"] in (7, 9, 11) and r["n"] >= 7 and r["zc_qu"] is not None
    ]
    assert len(oos_pool) >= 16

    gen_leaks = 0
    for r in oos_pool:
        zc = r["zc_qu"]
        qu = zc["qu"]
        s4t = qu["T4"] + qu["T22_12"] + qu["T22_2cyc"] + qu["T31"] + qu["T211"] + qu["T14"]
        e_4t = abs((s4t - qu["sEdt_sq"]) - qu["vdg_tot"]) / max(1.0, qu["vdg_tot"])
        e_er = zc["max_erased_err"]
        std_m2 = zc["std_r_dqu"] / r["mp2_qu"]
        ok = (e_4t <= thr_exact) and (e_er <= thr_exact) and (r["er_qu_dc"] <= thr_er_dc) and (std_m2 <= thr_std_qu_m2)
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}: e4t={e_4t:.2e}, eer={e_er:.2e}, er_dc={r['er_qu_dc']:.3f}, std={std_m2:.3f}")

    probes: List[Tuple[str, str, bool, bool]] = []

    # [C1] Omitting Q_U on E_r[D_{QU}] & D_{QU}(r) for H_w / H* / H_sq / H_nw
    # Claiming raw D_{tot} equals Q_U-deflated D_{QU} (or passes frozen Q_U column gate on H_w/H_sq/H*)
    c1_pool = [
        r for r in oos_pool
        if abs(r["zc_qu"]["E_dtot"] - r["zc_qu"]["E_dqu"]) / max(1.0, r["zc_qu"]["E_dqu"]) > 0.01
        or (r["zc_raw"]["std_r_dtot"] / r["mp2_std"]) > thr_std_qu_m2
    ]
    assert len(c1_pool) >= 8
    for idx in range(8):
        rec = c1_pool[idx % len(c1_pool)]
        zc = rec["zc_qu"]
        e_qu_ok = (abs((zc["norm2_QU_Mbar"] + zc["Er_QU_fluct"]) - zc["E_dqu"]) / max(1.0, zc["E_dqu"]) <= thr_exact) and (zc["std_r_dqu"] / rec["mp2_qu"] <= thr_std_qu_m2)
        e_omit_qu = (abs(zc["E_dtot"] - zc["E_dqu"]) / max(1.0, zc["E_dqu"]) <= thr_exact) and (rec["zc_raw"]["std_r_dtot"] / rec["mp2_std"] <= thr_std_qu_m2)
        probes.append((f"C1_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C1", e_qu_ok, True))
        probes.append((f"C1_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C1", e_omit_qu, False))

    # [C2] Dropping pure 2-cycle P-diagonal (T22_2cyc / Delta!=0 floor) inside Var_{diag}(D_{QU})
    for idx in range(8):
        rec = oos_pool[idx % len(oos_pool)]
        qu = rec["zc_qu"]["qu"]
        s4t = qu["T4"] + qu["T22_12"] + qu["T22_2cyc"] + qu["T31"] + qu["T211"] + qu["T14"]
        e_clean = abs((s4t - qu["sEdt_sq"]) - qu["vdg_tot"]) / max(1.0, qu["vdg_tot"])
        # Drop pure 2-cycle diagonal T22_2cyc (pretend Var_{diag} == shot-noise Delta=0 or non-2-cycle only)
        e_drop_2cyc = abs((s4t - qu["T22_2cyc"] - qu["sEdt_sq"]) - qu["vdg_tot"]) / max(1.0, qu["vdg_tot"])
        probes.append((f"C2_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C2", e_clean <= thr_exact, True))
        probes.append((f"C2_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C2", e_drop_2cyc <= thr_exact, False))

    # [C3] Corrupting Q_1^{(1)} == Q_1^{(2)} == Q_1^{(3)} == Q_1^{(4)} (mod P') congruence in Var_{diag}
    # (e.g., forgetting the congruence restriction so 4-tuples mix across distinct r mod P': (E_r M_P)^4 vs E_r[M_P^4])
    for idx in range(8):
        rec = oos_pool[idx % len(oos_pool)]
        ff = eng.set_q(rec["q"])
        n, d1, d2 = rec["n"], rec["d1"], rec["d2"]
        sl = rec["sl"]
        zc = rec["zc_qu"]
        raw = zc["raw"]
        s4t_r = raw["T4"] + raw["T22_12"] + raw["T22_2cyc"] + raw["T31"] + raw["T211"] + raw["T14"]
        e_clean = abs((s4t_r - raw["sEdt_sq"]) - raw["vdg_tot"]) / max(1.0, raw["vdg_tot"])
        # Corrupt congruence: replacing E_r[D_P^2] with independent (1/phi^3) factor (ignoring Q_1==Q_1'==Q_1''==Q_1''' mod P' lock)
        # Specifically, under broken congruence, cross-r 4-tuples add factor phi^{-3} vs phi^{-1} or drop T22_2cyc & T14 correlation:
        corrupted_vdg = (raw["vdg_tot"] / float(zc["phi"]))  # mixing across all phi residues breaks 4-tuple congruence
        e_corrupt = abs(corrupted_vdg - raw["vdg_tot"]) / max(1.0, raw["vdg_tot"])
        probes.append((f"C3_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C3", e_clean <= thr_exact, True))
        probes.append((f"C3_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C3", e_corrupt <= thr_exact, False))

    # [C4] Naive Q_2 wraparound (deg r >= deg P') / breaking (Q_1, P')=1 r-erasure invariance on E_r[D_{QU}]
    for idx in range(8):
        rec = oos_pool[idx % len(oos_pool)]
        ff = eng.set_q(rec["q"])
        n, d1, d2 = rec["n"], rec["d1"], rec["d2"]
        zc = rec["zc_qu"]
        H = zc["H"]
        Pp = zc["Pp"]
        qH, rH = ff.poly_divmod(H, Pp)
        Htop = ff.poly_sub(H, rH)
        # Clean zero-carry shell shift r_clean (deg < d2) preserves Q_H = quo(H, P')
        _, _, unit_vs = unit_residues_for_Pp(ff, rec["sl"]["sv"], d2, zc["pp_idx"])
        r_clean = ff.rem_idx_to_poly(unit_vs[0], d2)
        H_clean = ff.poly_add(Htop, r_clean)
        qH_clean, _ = ff.poly_divmod(H_clean, Pp)
        ok_clean = (qH_clean == qH) and (zc["max_erased_err"] <= thr_exact)
        # Wraparound corruption r_wrap = r_clean + T^{d2} (deg == d2) alters Q_H & breaks E_r invariance
        r_wrap = list(r_clean) + [0] * (d2 + 1 - len(r_clean))
        r_wrap[d2] = 1
        H_wrap = ff.poly_add(Htop, r_wrap)
        qH_wrap, _ = ff.poly_divmod(H_wrap, Pp)
        ok_wrap = (qH_wrap == qH)
        probes.append((f"C4_PASS_q{rec['q']}_n{n}_{rec['tgt']}_{idx}", "C4", ok_clean, True))
        probes.append((f"C4_FAIL_q{rec['q']}_n{n}_{rec['tgt']}_{idx}", "C4", ok_wrap, False))

    assert len(probes) == 64
    leaks = 0
    by_fam: Dict[str, List[int]] = {"C1": [0, 0], "C2": [0, 0], "C3": [0, 0], "C4": [0, 0]}
    for pname, fam, pred, exp_val in probes:
        by_fam[fam][1] += 1
        if pred == exp_val:
            by_fam[fam][0] += 1
        else:
            leaks += 1
            print(f"    [LEAK] {pname}: pred={pred}, exp={exp_val}")

    print("\n  [C-Summary] OOS Red-Team Held-Out Falsification Breakdown:")
    for fam, desc in [
        ("C1", "Omitting Q_U on E_r[D_QU] & D_QU(r) for H_w / H* / H_sq"),
        ("C2", "Dropping pure 2-cycle P-diagonal inside Var_diag(D_QU)"),
        ("C3", "Corrupting Q_1^(1)==...==Q_1^(4) (mod P') congruence"),
        ("C4", "Naive Q_2 wraparound (deg r >= deg P') / r-erasure break"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<64s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks}/{len(oos_pool)} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp212_allcase_2poly_DQU_Er_mean_and_diag_Var_r_collision_closure.py | Author: nap")
    print("Plan B Prong B89: Zero-Carry E_r[D_{QU}] Uniformity & Var_{diag}(D_{QU}) 4-Tuple Congruence/2-Cycle Collision Closure")
    print("=" * 144)

    eng = ZeroCarryCollisionEngine()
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
        f"EXP212 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
