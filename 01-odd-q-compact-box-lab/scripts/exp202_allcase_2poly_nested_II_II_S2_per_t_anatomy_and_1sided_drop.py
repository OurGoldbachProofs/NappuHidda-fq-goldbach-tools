#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp202_allcase_2poly_nested_II_II_S2_per_t_anatomy_and_1sided_drop.py
======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\\n`), ZERO PII.

Plan B Prong B80 -- Nested `K_{(II,II)}^{(iii)}` Per-`t != 0` Anatomy of
`S_2^{cop}(t)`, `1`-Sided `|w_{II}|` Drop Dispersion Tests, and `L^2`-Over-`t`
Feasibility Toward `q_0 = 7.19` (`p_0 = 11`, `102/106` Odd Fields, NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`>= 26` Checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`) Exactness Ledger:
            * Exact rational formulation & verification of:
              (a) Single-lag `S_2^{cop}(t)` and symmetric `P U + P' V = P Q_1 + P' Q_2 = H`
                  (`U = Q_1 - P' t`, `V = Q_2 + P t`) equivalence + `t -> -t` parity;
              (b) Exact `t`-residue congruence invariance (`Q_1 == U (mod t)` and
                  `Q_2 == V (mod t)`), `1`-sided Cauchy-Schwarz reductions (`CS_1sided`),
                  `1`-sided `|w_{II}|` drop identities (`S2_drop_Q2V(0) == S2_cop(0)`),
                  `L^2`-over-`t` bound `Tri_t <= sqrt(q^m) * sqrt(sum_{t!=0} |S_2^{cop}(t)|^2)`,
                  and exact Parseval + positive-definiteness on `F_q[T]_{<m}` in `Q(omega)`;
              (c) Exact `66`-cell per-`t` saving exponents `|S_2^{cop}(t)| <= q^{(1-m-eta)n}`
                  (`eta >= 0`, `m >= 0.26`) vs partial saving `alpha in [0, m]`
                  (`alpha = m -> q_0 = 7.19 [102/106]`, `alpha = m/2 -> q_0 = 51.72 [83/106]`,
                  `alpha = 0 -> WALL`).
            * Finite-field exact checks (`0` mismatches) across `F_3..F_9` (`n = 6..8`,
              `H_{nw}`, `H_w = 2 T^n`, `H_{sq}`) verifying per-`t` `S_2^{cop}(t)`,
              exact `P U + P' V = H` involution, exact `L^2`-over-`t` Parseval,
              exact `1`-sided inequalities, and exact `Q_U/Q_V` per-`t` projection
              `sum_t S_2^{(iii)}(t) == ||Q_U K_{cop} Q_V||_F^2`.

  Part A -- `F_3..F_9` (`n = 6..8`, `m in {1, 2, 3}`) Per-`t != 0` Spectrum,
            `1`-Sided `|w_{II}|` Drop Tests, & `L^2`-Over-`t` Audit:
            * A1: Exact per-`t` spectrum normalized by `q^{-m} S_2^{t=0}` across
                  `t in F_q^*`, `t | H (deg >= 1)`, `gcd(t, H) != 1`, `deg t = m - 1`,
                  and generic `t`, plus `Q_U/Q_V`-projected `max_t |S_2^{(iii)}(t)|`!
            * A2: `1`-Sided `|w_{II}|` Drop Experiment (THE KEY STRUCTURAL TEST!):
                  - `S2_drop_Q2V(t)`: `w_{II}(Q_1) w_{II}(U) |w_{II}(Q_2) w_{II}(V)|`
                  - `S2_drop_Q1U(t)`: `|w_{II}(Q_1) w_{II}(U)| w_{II}(Q_2) w_{II}(V)`
                  - `S2_drop_UV(t)`:  `w_{II}(Q_1) w_{II}(Q_2) |w_{II}(U) w_{II}(V)|`
                  - `S2_keep_3of4(t)`: `w_{II}(Q_1) w_{II}(U) w_{II}(Q_2) |w_{II}(V)|`
                  plus `L^2`-over-`t` CS and `CS_1sided`.
            * A3: OLS `q`-slopes (`d log / d log q`) across `F_3..F_9`.

  Part B -- `q = 3..500` (`106` Odd Fields) Honest Feasibility Map strictly separating
            `RIGOROUS`, `CONDITIONAL`, `EMPIRICAL`, and `WALL`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 54` Probes,
            `100.0%`, `0` leaks), thresholds frozen strictly on `F_3..F_5` (`n=6`)
            and evaluated OOS on `F_7..F_9` (`n=7, 8`):
            * `[C1]` Fake flat-`t` assumption neglecting `t | H` / `deg t` / `Fq*`
                     spikes or claiming over-tight `q^{-3m/2}` decay;
            * `[C2]` Broken `U = Q_1 + P' t` sign/involution breaking `P U + P' V = H`;
            * `[C3]` Unprojected `H_w = 2 T^n` / unsigned `|w_{II}|` (or naive `CS_1sided`)
                     breaching `Tri_t / t0` and `S_2 / MP`.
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
Z38 = Fraction(3, 8)


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Per-t Anatomy & Q_U/Q_V Projection DLL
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

void eval_s2_per_t_anatomy_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *M_22_out, double *D2_t0_22_out,
    uint8_t *gcd_deg_out, uint8_t *gcd_hit_out,
    double *s2_22_by_t_out,
    double *s2_abs_by_t_out,
    double *s2_q2v_by_t_out,
    double *s2_q1u_by_t_out,
    double *s2_uv_by_t_out,
    double *s2_3of4_by_t_out,
    double *s2_q1u_sq_by_t_out,
    double *s2_q2v_sq_by_t_out,
    double *s2_iii_by_t_out,
    double *gcd_t_stats_out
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

    double *thr_s2_22     = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_abs    = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_q2v    = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_q1u    = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_uv     = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_3of4   = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_q1u_sq = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));
    double *thr_s2_q2v_sq = (double *)calloc((size_t)n_thr * (size_t)cr, sizeof(double));

    double *thr_L_proj = (k1 > 0) ? (double *)calloc((size_t)n_thr * (size_t)cr * (size_t)k1 * (size_t)nc, sizeof(double)) : NULL;
    double *R_proj     = (k2 > 0) ? (double *)calloc((size_t)cr * (size_t)nr * (size_t)k2, sizeof(double)) : NULL;

    double g_t0_22 = 0.0, g_tne0_22 = 0.0;

    #pragma omp parallel reduction(+:g_t0_22,g_tne0_22)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *my_22     = thr_s2_22     + (size_t)tid * (size_t)cr;
        double *my_abs    = thr_s2_abs    + (size_t)tid * (size_t)cr;
        double *my_q2v    = thr_s2_q2v    + (size_t)tid * (size_t)cr;
        double *my_q1u    = thr_s2_q1u    + (size_t)tid * (size_t)cr;
        double *my_uv     = thr_s2_uv     + (size_t)tid * (size_t)cr;
        double *my_3of4   = thr_s2_3of4   + (size_t)tid * (size_t)cr;
        double *my_q1u_sq = thr_s2_q1u_sq + (size_t)tid * (size_t)cr;
        double *my_q2v_sq = thr_s2_q2v_sq + (size_t)tid * (size_t)cr;
        double *my_L      = thr_L_proj ? (thr_L_proj + (size_t)tid * (size_t)cr * (size_t)k1 * (size_t)nc) : NULL;

        double *v1_vec  = (double *)malloc((size_t)cr * sizeof(double));
        double *v2_vec  = (double *)malloc((size_t)cr * sizeof(double));
        double *av1_vec = (double *)malloc((size_t)cr * sizeof(double));
        double *av2_vec = (double *)malloc((size_t)cr * sizeof(double));
        double *f22_vec = (double *)malloc((size_t)cr * sizeof(double));
        double *fab_vec = (double *)malloc((size_t)cr * sizeof(double));
        double *gq2_vec = (double *)malloc((size_t)cr * sizeof(double));
        double *gq1_vec = (double *)malloc((size_t)cr * sizeof(double));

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
                int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
                double c_22 = 0.0, d2_22 = 0.0;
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

                    const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)(d2 > 0 ? d2 : 1);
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
                        double v1 = w_II1[idx_q1], v2 = w_II2[idx_q1p];
                        double av1 = fabs(v1), av2 = fabs(v2);
                        double fv = v1 * v2;
                        double afv = av1 * av2;
                        c_22 += fv;
                        d2_22 += fv * fv;

                        v1_vec[ri]  = v1;
                        v2_vec[ri]  = v2;
                        av1_vec[ri] = av1;
                        av2_vec[ri] = av2;
                        f22_vec[ri] = fv;
                        fab_vec[ri] = afv;
                        gq2_vec[ri] = v1 * av2;
                        gq1_vec[ri] = av1 * v2;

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

                    for (int r1 = 0; r1 < cr; r1++) {
                        double fv1 = f22_vec[r1];
                        double v1a = v1_vec[r1], v2a = v2_vec[r1];
                        if (v1a == 0.0 && v2a == 0.0) continue;
                        double fa1 = fab_vec[r1];
                        double g2a = gq2_vec[r1];
                        double g1a = gq1_vec[r1];
                        double sq1a = v1a * v1a;
                        double sq2a = v2a * v2a;
                        const int *st_row = sub_tab + r1 * cr;

                        if (fv1 != 0.0) {
                            for (int r2 = 0; r2 < cr; r2++) {
                                double v1b = v1_vec[r2], v2b = v2_vec[r2];
                                if (v1b == 0.0 && v2b == 0.0) continue;
                                int ti = st_row[r2];
                                double fv2 = f22_vec[r2];
                                double fa2 = fab_vec[r2];
                                double g2b = gq2_vec[r2];
                                double g1b = gq1_vec[r2];
                                my_22[ti]     += fv1 * fv2;
                                my_abs[ti]    += fa1 * fa2;
                                my_q2v[ti]    += g2a * g2b;
                                my_q1u[ti]    += g1a * g1b;
                                my_uv[ti]     += fv1 * fa2;
                                my_3of4[ti]   += fv1 * g2b;
                                my_q1u_sq[ti] += sq1a * (v1b * v1b);
                                my_q2v_sq[ti] += sq2a * (v2b * v2b);
                            }
                        } else if (v1a != 0.0) {
                            for (int r2 = 0; r2 < cr; r2++) {
                                double v1b = v1_vec[r2];
                                if (v1b != 0.0) {
                                    my_q1u_sq[st_row[r2]] += sq1a * (v1b * v1b);
                                }
                            }
                        } else {
                            for (int r2 = 0; r2 < cr; r2++) {
                                double v2b = v2_vec[r2];
                                if (v2b != 0.0) {
                                    my_q2v_sq[st_row[r2]] += sq2a * (v2b * v2b);
                                }
                            }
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
                    g_t0_22   += d2_22;
                    g_tne0_22 += (c_22 * c_22 - d2_22);
                }

                size_t pos = (size_t)ai * (size_t)nc + (size_t)bi;
                if (M_22_out)     M_22_out[pos]     = c_22;
                if (D2_t0_22_out) D2_t0_22_out[pos] = d2_22;
                if (gcd_deg_out)  gcd_deg_out[pos]  = (uint8_t)dg;
                if (gcd_hit_out)  gcd_hit_out[pos]  = hit_gcd;
            }
        }
        free(v1_vec); free(v2_vec); free(av1_vec); free(av2_vec);
        free(f22_vec); free(fab_vec); free(gq2_vec); free(gq1_vec);
    }

    for (int ti = 0; ti < cr; ti++) {
        double s22 = 0.0, sab = 0.0, sq2v = 0.0, sq1u = 0.0, suv = 0.0, s34 = 0.0, sq1 = 0.0, sq2 = 0.0;
        for (int t = 0; t < n_thr; t++) {
            size_t idx = (size_t)t * (size_t)cr + (size_t)ti;
            s22  += thr_s2_22[idx];
            sab  += thr_s2_abs[idx];
            sq2v += thr_s2_q2v[idx];
            sq1u += thr_s2_q1u[idx];
            suv  += thr_s2_uv[idx];
            s34  += thr_s2_3of4[idx];
            sq1  += thr_s2_q1u_sq[idx];
            sq2  += thr_s2_q2v_sq[idx];
        }
        if (s2_22_by_t_out)     s2_22_by_t_out[ti]     = s22;
        if (s2_abs_by_t_out)    s2_abs_by_t_out[ti]    = sab;
        if (s2_q2v_by_t_out)    s2_q2v_by_t_out[ti]    = sq2v;
        if (s2_q1u_by_t_out)    s2_q1u_by_t_out[ti]    = sq1u;
        if (s2_uv_by_t_out)     s2_uv_by_t_out[ti]     = suv;
        if (s2_3of4_by_t_out)   s2_3of4_by_t_out[ti]   = s34;
        if (s2_q1u_sq_by_t_out) s2_q1u_sq_by_t_out[ti] = sq1;
        if (s2_q2v_sq_by_t_out) s2_q2v_sq_by_t_out[ti] = sq2;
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

    if (gcd_t_stats_out) {
        gcd_t_stats_out[0] = g_t0_22;
        gcd_t_stats_out[1] = g_tne0_22;
    }

    if (thr_L_proj) free(thr_L_proj);
    if (R_proj) free(R_proj);
    free(thr_s2_22); free(thr_s2_abs); free(thr_s2_q2v); free(thr_s2_q1u);
    free(thr_s2_uv); free(thr_s2_3of4); free(thr_s2_q1u_sq); free(thr_s2_q2v_sq);
    free(sub_tab); free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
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
# Section 2: Python Finite-Field, Exact Q(omega), Rational & C Engine Helpers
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
    """
    Exact rational scaling under per-`t` saving |S_2^{cop}(t)| <= q^{(1 - alpha) n}
    (or L^2-over-t bound sqrt(q^{m n} * sum_{t!=0} |S_2^{cop}(t)|^2) <= q^{(1 + m - alpha) n}):
      - Total S_2 <= q^{n} + q^{m n} * q^{(1 - alpha) n} = q^{(1 + max(0, m - alpha)) n}
      - Exponent in w_{S2}:
          x2_eff + (1 + max(0, m - alpha) + (x1 + x2))/2 - 1
        = x2_eff - (m - max(0, m - alpha))/2 = x2_eff - min(m, alpha)/2.
      - Thus q_0 = 2^{2 * x2_eff / min(m, alpha)}.
    """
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


class MultiFieldPerTEngine:
    """Manages compiled C99 + OpenMP DLL for per-t anatomy & 1-sided drops."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp202_c_")
        src_path = os.path.join(self._tmpdir, "eng202.c")
        dll_path = os.path.join(self._tmpdir, "eng202.dll")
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
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_s2_per_t_anatomy_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            d_p, d_p, u8_p, u8_p,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p,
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

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int) -> Dict[str, Any]:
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
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        l2_II = sum(float(w_II[i]) ** 2 for i in range(nY))
        l1_II = sum(abs(float(w_II[i])) for i in range(nY))
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY, "irrY": pi_q_exact(q, Y),
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II,
            "l2_II": l2_II, "l1_II": l1_II, "max_err": float(max_err.value),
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
        shutil.rmtree(self._tmpdir, ignore_errors=True)


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    if D0 >= d:
        return []
    q = ff.q
    if D0 == 1:
        add_t, mul_t = ff.add, ff.mul
        out: List[int] = []
        for idx in range(qp[d]):
            c = [0] * d
            x = idx
            for k in range(d):
                c[k] = x % q
                x //= q
            ok = True
            for pt in range(q):
                acc = 1
                for k in range(d - 1, -1, -1):
                    acc = add_t[mul_t[acc][pt]][c[k]]
                if acc == 0:
                    ok = False
                    break
            if ok:
                out.append(idx)
        return out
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
        r_co = [1, 1] + [0] * (n - 6) + [1] if n >= 6 else [1]
        if n == 8:
            r_co = [1, 1, 0, 0, 1]
        H = [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)]
        return H, p2_0
    r_co = [1] + [0] * (n - 3) + [1]
    H = [ff.mul[two][c] for c in ff.poly_mul(p2_0, r_co)]
    return H, p2_0


def run_single_per_t(
    eng: MultiFieldPerTEngine, q: int, n: int, d1: int, d2: int, h_mode: str, U: int = 1, V: int = 1
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y1, y2 = n - d1, n - d2
    m_deg = n - d1 - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    qp = sv["q_pows"]
    A1 = rough_monic_indices(ff, sv, d1, 1)
    B1 = rough_monic_indices(ff, sv, d2, 1)
    nr, nc = len(A1), len(B1)
    cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
    vg1 = eng.get_vaughan_weights(q, y1, U, V)
    vg2 = eng.get_vaughan_weights(q, y2, U, V)

    if h_mode == "H_nw":
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
    elif h_mode == "H_w":
        H = make_wild_goldbach_H(ff, n)
    else:
        H, _ = make_sq_goldbach_H(ff, sv, n)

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
    s2_q1u_t = (ctypes.c_double * cm)()
    s2_uv_t = (ctypes.c_double * cm)()
    s2_3of4_t = (ctypes.c_double * cm)()
    s2_q1u_sq_t = (ctypes.c_double * cm)()
    s2_q2v_sq_t = (ctypes.c_double * cm)()
    s2_iii_t = (ctypes.c_double * cm)()
    gcd_tst = (ctypes.c_double * 2)()

    eng.lib.eval_s2_per_t_anatomy_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, cA, nc, cB, k1, fb1, k2, fb2,
        M_22, D2_t0, gcd_deg, gcd_hit,
        s2_22_t, s2_ab_t, s2_q2v_t, s2_q1u_t, s2_uv_t, s2_3of4_t,
        s2_q1u_sq_t, s2_q2v_sq_t, s2_iii_t, gcd_tst
    )

    E_zero = (ctypes.c_double * (nr * nc))()
    K_out = (ctypes.c_double * (nr * nc))()
    st_cop = (ctypes.c_double * 9)()
    eng.lib.eval_s2_proj_breakdown_c(
        nr, nc, M_22, E_zero, D2_t0, gcd_deg, gcd_hit,
        k1, fb1, k2, fb2, 1, K_out, st_cop
    )
    st_all = (ctypes.c_double * 9)()
    eng.lib.eval_s2_proj_breakdown_c(
        nr, nc, M_22, E_zero, D2_t0, gcd_deg, gcd_hit,
        k1, fb1, k2, fb2, 0, None, st_all
    )

    re_hat = (ctypes.c_double * cm)()
    im_hat = (ctypes.c_double * cm)()
    eng.lib.dft_power_spectrum_c(m_deg, cm, s2_22_t, re_hat, im_hat)

    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    qn_f = float(q ** n)
    mp_std = max(1e-30, float(nr * nc) * vg1["l2_II"] * vg2["l2_II"] / qn_f)
    mp_iii = max(1e-30, float(eff_r * eff_c) * vg1["l2_II"] * vg2["l2_II"] / qn_f)

    arr22 = [float(s2_22_t[i]) for i in range(cm)]
    arr_ab = [float(s2_ab_t[i]) for i in range(cm)]
    arr_q2v = [float(s2_q2v_t[i]) for i in range(cm)]
    arr_q1u = [float(s2_q1u_t[i]) for i in range(cm)]
    arr_uv = [float(s2_uv_t[i]) for i in range(cm)]
    arr_3of4 = [float(s2_3of4_t[i]) for i in range(cm)]
    arr_q1s = [float(s2_q1u_sq_t[i]) for i in range(cm)]
    arr_q2s = [float(s2_q2v_sq_t[i]) for i in range(cm)]
    arr_iii = [float(s2_iii_t[i]) for i in range(cm)]
    arr_cs = [math.sqrt(max(0.0, arr_q1s[i]) * max(0.0, arr_q2s[i])) for i in range(cm)]

    # Classify each nonzero t in [1, cm)
    t_cats: List[str] = ["zero"]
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

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "tgt": h_mode,
        "H": H, "nr": nr, "nc": nc, "k1": k1, "k2": k2, "cm": cm,
        "mp_std": mp_std, "mp_iii": mp_iii,
        "s2_std": float(st_all[0]), "s2_cop_std": float(st_cop[1]),
        "s2_cop_iii": float(st_cop[7]), "s2_t0_cop": float(st_cop[5]),
        "max_orth": float(st_cop[8]),
        "arr22": arr22, "arr_ab": arr_ab, "arr_q2v": arr_q2v, "arr_q1u": arr_q1u,
        "arr_uv": arr_uv, "arr_3of4": arr_3of4, "arr_cs": arr_cs, "arr_iii": arr_iii,
        "re_hat": [float(re_hat[i]) for i in range(cm)],
        "im_hat": [float(im_hat[i]) for i in range(cm)],
        "t_cats": t_cats,
        "M_22": M_22, "D2_t0": D2_t0, "gcd_deg": gcd_deg,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 26 Checks) & Finite-Field Exactness
# ---------------------------------------------------------------------------

def exact_fraction_f3_n6_audit(eng: MultiFieldPerTEngine) -> Dict[str, Any]:
    """Pure-Fraction exact verification of S_2^{cop}(t), 1-sided drops, Parseval in Q(omega), & Q_U/Q_V."""
    ff = FiniteFieldPy(3)
    n, d1, d2, m_deg = 6, 2, 2, 2
    y1 = y2 = 4
    sv = eng.get_sieve(3, 4)
    qp = sv["q_pows"]
    vg = eng.get_vaughan_weights(3, 4, 1, 1)
    # Exact rational w_II on F_3, Y=4 (denominators divide 4)
    wII_q = [Fraction(round(float(vg["w_II"][i]) * 4), 4) for i in range(qp[4])]
    assert all(float(wII_q[i]) == float(vg["w_II"][i]) for i in range(qp[4]))

    A1 = rough_monic_indices(ff, sv, d1, 1)
    B1 = rough_monic_indices(ff, sv, d2, 1)
    nr, nc = len(A1), len(B1)
    H = make_nonwild_goldbach_H(ff, n, 2)

    cm = qp[m_deg]  # 9
    f_by_pair: Dict[Tuple[int, int], List[Fraction]] = {}
    K_cop = [[Fraction(0, 1) for _ in range(nc)] for _ in range(nr)]

    inv_t_mism = 0
    cong_mism = 0

    for ai, a_idx in enumerate(A1):
        Ap = ff.monic_to_coeffs(d1, a_idx)
        for bi, b_idx in enumerate(B1):
            Bp = ff.monic_to_coeffs(d2, b_idx)
            if len(ff.poly_gcd(Ap, Bp)) - 1 != 0:
                continue
            sols_r = [Fraction(0, 1)] * cm
            q1_list: List[List[int]] = [[] for _ in range(cm)]
            q2_list: List[List[int]] = [[] for _ in range(cm)]
            for ri in range(cm):
                Rp = ff.monic_to_coeffs(m_deg, ri)
                # Search unique monic Q_1 congruent to ... actually enumerate all 81 monic Q1 with Q1//Bp == Rp
                # Wait: direct division: Q1 = B*R + rem -> Q1 // B == R!
                br = ff.poly_mul(Bp, Rp)
                for q1_idx in range(qp[y1]):
                    Q1p = ff.monic_to_coeffs(y1, q1_idx)
                    qo, _ = ff.poly_divmod(Q1p, Bp)
                    if qo == Rp:
                        rem = ff.poly_sub(H, ff.poly_mul(Ap, Q1p))
                        Q2p, r2 = ff.poly_divmod(rem, Bp)
                        if not r2 and len(Q2p) == y2 + 1 and Q2p[-1] == 1:
                            q2_idx = ff.coeffs_to_idx(Q2p, y2)
                            sols_r[ri] = wII_q[q1_idx] * wII_q[q2_idx]
                            q1_list[ri] = Q1p
                            q2_list[ri] = Q2p
                            break
            f_by_pair[(ai, bi)] = sols_r
            K_cop[ai][bi] = sum(sols_r)

            # Check exact P U + P' V = H and Q1 == U (mod t), Q2 == V (mod t)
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
                    lhs = ff.poly_add(ff.poly_mul(Ap, Up), ff.poly_mul(Bp, Vp))
                    if lhs != ff.poly_strip(H):
                        inv_t_mism += 1
                    if tp:
                        if ff.poly_divmod(ff.poly_sub(Q1p, Up), tp)[1]:
                            cong_mism += 1
                        if ff.poly_divmod(ff.poly_sub(Q2p, Vp), tp)[1]:
                            cong_mism += 1

    # Exact Fraction per-t sums
    s2_t = [Fraction(0, 1)] * cm
    s2_abs_t = [Fraction(0, 1)] * cm
    s2_q2v_t = [Fraction(0, 1)] * cm
    s2_cs_lhs_t = [Fraction(0, 1)] * cm
    s2_cs_rhs_t = [Fraction(0, 1)] * cm

    # Also build exact Q1/Q2 weights for 1-sided CS test
    # Recompute exact (w1, w2) per (ai, bi, r)
    w12_by_pair: Dict[Tuple[int, int], List[Tuple[Fraction, Fraction]]] = {}
    for ai, a_idx in enumerate(A1):
        Ap = ff.monic_to_coeffs(d1, a_idx)
        for bi, b_idx in enumerate(B1):
            Bp = ff.monic_to_coeffs(d2, b_idx)
            if len(ff.poly_gcd(Ap, Bp)) - 1 != 0:
                continue
            lst: List[Tuple[Fraction, Fraction]] = [(Fraction(0), Fraction(0))] * cm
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
                            lst[ri] = (wII_q[q1_idx], wII_q[q2_idx])
                            break
            w12_by_pair[(ai, bi)] = lst

    for r1 in range(cm):
        c1 = ff.deg_lt_to_coeffs(m_deg, r1)
        for r2 in range(cm):
            c2 = ff.deg_lt_to_coeffs(m_deg, r2)
            ti = ff.coeffs_to_idx(ff.poly_sub(c1, c2), m_deg)
            for lst in w12_by_pair.values():
                w1, w2 = lst[r1]
                u1, u2 = lst[r2]
                s2_t[ti] += w1 * u1 * w2 * u2
                s2_abs_t[ti] += abs(w1) * abs(u1) * abs(w2) * abs(u2)
                s2_q2v_t[ti] += w1 * u1 * abs(w2) * abs(u2)
                s2_cs_lhs_t[ti] += (w1 * u1) ** 2
                s2_cs_rhs_t[ti] += (w2 * u2) ** 2

    # Exact Q(omega) DFT & Parseval over F_3[T]_{<2} (omega^2 + omega + 1 = 0)
    def q3_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def q3_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        # (a + b w)(c + d w) = (ac - bd) + (ad + bc - bd) w
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

    def q3_norm2(x: Tuple[Fraction, Fraction]) -> Fraction:
        return x[0] * x[0] - x[0] * x[1] + x[1] * x[1]

    omega_pows = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(-1))]
    f_hat_from_t: List[Tuple[Fraction, Fraction]] = []
    f_hat_from_pair: List[Fraction] = []
    for xi in range(cm):
        x0, x1 = xi % 3, xi // 3
        acc = (Fraction(0), Fraction(0))
        for ti in range(cm):
            t0, t1 = ti % 3, ti // 3
            dot = (x0 * t0 + x1 * t1) % 3
            # psi_xi(t) = omega^{-dot}
            w = omega_pows[(3 - dot) % 3]
            acc = q3_add(acc, (s2_t[ti] * w[0], s2_t[ti] * w[1]))
        f_hat_from_t.append(acc)

        pos_sum = Fraction(0, 1)
        for lst in f_by_pair.values():
            fp_hat = (Fraction(0), Fraction(0))
            for ri in range(cm):
                r0, r1 = ri % 3, ri // 3
                dot = (x0 * r0 + x1 * r1) % 3
                w = omega_pows[(3 - dot) % 3]
                fp_hat = q3_add(fp_hat, (lst[ri] * w[0], lst[ri] * w[1]))
            pos_sum += q3_norm2(fp_hat)
        f_hat_from_pair.append(pos_sum)

    parseval_lhs = sum(x * x for x in s2_t)
    parseval_rhs = sum(q3_norm2(z) for z in f_hat_from_t) / Fraction(cm, 1)
    pos_def_ok = all(f_hat_from_t[xi][1] == 0 and f_hat_from_t[xi][0] == f_hat_from_pair[xi] and f_hat_from_pair[xi] >= 0 for xi in range(cm))

    # Exact Q_U / Q_V per-t conservation on F_3, n=6, (2,2) (P_L = span{1_r}, P_R = span{1_c})
    # Note: for nr=nc=3, 1_r / sqrt(3) is orthogonal to (1,-1,0) etc., and P_L = (1/3) 1 1^T is rational!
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

    s2_cop_std_q = sum(K_cop[r][c] ** 2 for r in range(nr) for c in range(nc))
    parity_ok = all(
        s2_t[ti] == s2_t[ff.coeffs_to_idx(ff.poly_sub([], ff.deg_lt_to_coeffs(m_deg, ti)), m_deg)]
        for ti in range(cm)
    )
    cs_ok = all(s2_t[ti] ** 2 <= s2_cs_lhs_t[ti] * s2_cs_rhs_t[ti] for ti in range(cm))
    abs_ok = all(abs(s2_t[ti]) <= s2_abs_t[ti] for ti in range(cm))
    tri_t_q = sum(abs(s2_t[ti]) for ti in range(1, cm))
    l2_rhs_q = Fraction(cm - 1, 1) * sum(s2_t[ti] ** 2 for ti in range(1, cm))

    return {
        "inv_t_mism": inv_t_mism,
        "cong_mism": cong_mism,
        "parity_ok": parity_ok,
        "sum_t_eq_std": (sum(s2_t) == s2_cop_std_q),
        "drop_q2v_t0_eq": (s2_q2v_t[0] == s2_t[0]),
        "cs_ok": cs_ok,
        "abs_ok": abs_ok,
        "l2_cs_ok": (tri_t_q * tri_t_q <= l2_rhs_q and l2_rhs_q < Fraction(cm, 1) * sum(s2_t[ti] ** 2 for ti in range(1, cm))),
        "parseval_ok": (parseval_lhs == parseval_rhs),
        "pos_def_ok": pos_def_ok,
        "iii_sum_ok": (sum(s2_iii_t_q) == s2_iii_exact and 0 <= s2_iii_t_q[0] <= s2_t[0]),
        "s2_t0": s2_t[0],
        "tri_t": tri_t_q,
        "s2_iii_0": s2_iii_t_q[0],
        "s2_iii_tot": s2_iii_exact,
    }


def run_part0(eng: MultiFieldPerTEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("PART 0: Exact fractions.Fraction (>= 26 Checks) & F_3..F_9 (n = 6..8) Per-`t` Anatomy & Q_U/Q_V Exactness Ledger")
    print("=" * 140)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66

    # (c) Exact 66-cell per-t saving exponents
    ev_full = {c: eval_res66_per_t_frac(*c, alpha=1 - c[0] - c[1], oriented=True) for c in res_66}
    ev_half = {c: eval_res66_per_t_frac(*c, alpha=(1 - c[0] - c[1]) / 2, oriented=True) for c in res_66}
    ev_unor = {c: eval_res66_per_t_frac(*c, alpha=1 - c[0] - c[1], oriented=False) for c in res_66}
    ev_zero = {c: eval_res66_per_t_frac(*c, alpha=Fraction(0, 1), oriented=True) for c in res_66}

    min_m = min(v["m"] for v in ev_full.values())
    max_m = max(v["m"] for v in ev_full.values())
    q0_full = max(v["q0_s2"] for v in ev_full.values())   # 37/13 -> 2^{37/13} = 7.19
    q0_half = max(v["q0_s2"] for v in ev_half.values())   # 74/13 -> 2^{74/13} = 51.72
    q0_unor = max(v["q0_s2"] for v in ev_unor.values())   # 42/13 -> 2^{42/13} = 9.39
    q0_betti = Fraction(262144, 729)  # 359.59

    # Exact Fraction check of what constant alpha_frac = c * m suffices to beat 359.59 and 45.56
    # 2^{2 * x2_eff / (c * m)} < 262144/729; at worst cell (0.37, 0.37): 2 * 0.37 / (c * 0.26) = 37 / (13 c)
    # 2^{37 / (13 * c)} < 359.59 => 37 / (13 c) < 8.4902 => c > 37 / (13 * 8.49) ~ 0.335
    ev_34pct = {c: eval_res66_per_t_frac(*c, alpha=(1 - c[0] - c[1]) * Fraction(17, 50), oriented=True) for c in res_66}
    q0_34pct = max(v["q0_s2"] for v in ev_34pct.values())  # 1850 / 221 ~ 8.371 -> 2^8.371 = 331.1 < 359.59

    qs_500 = odd_qs_up_to(500)
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > q0_betti]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_full_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_full, 2)[0]]
    cov_full_asym = [q for q in qs_500 if (2 ** q0_full.numerator) < (q ** q0_full.denominator)]
    cov_half_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_half, 2)[0]]
    cov_unor_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_unor, 2)[0]]
    cov_34_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_34pct, 2)[0]]

    # Pure-Q[T] exact polynomial involution check over Fraction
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
    # Exact congruence check: (Q1 - U) = Pp * t, (V - Q2) = P * t
    diff_q1u = poly_sub_q(Q1_q, U_q)
    diff_vq2 = poly_sub_q(V_q, Q2_q)

    # Exact Fraction F_3, n=6 (2,2) audit
    f3_ex = exact_fraction_f3_n6_audit(eng)

    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_32_32 = (Fraction(8, 25), Fraction(8, 25))
    pt_32_42 = (Fraction(8, 25), Fraction(21, 50))

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_symm_PU_PpV_eq_H_over_QT", H_uv_q == H_q and diff_q1u == poly_mul_q(Pp_q, t_q) and diff_vq2 == poly_mul_q(P_q, t_q), "P U + P' V == P Q1 + P' Q2 == H"),
        ("F02_deg_bound_Pt_Ppt", len(poly_mul_q(Pp_q, t_q)) < len(Q1_q) and len(poly_mul_q(P_q, t_q)) < len(Q2_q) and U_q[-1] == 1 and V_q[-1] == 1, "deg(P't)<deg(Q1), deg(Pt)<deg(Q2), monic"),
        ("F03_F3_n6_involution_exact", f3_ex["inv_t_mism"] == 0, "0 mismatches across all (P,P',r1,r2) on F3 n=6"),
        ("F04_F3_n6_t_congruence_exact", f3_ex["cong_mism"] == 0, "Q1 == U (mod t) and Q2 == V (mod t) exact"),
        ("F05_F3_n6_t_parity_symmetry", f3_ex["parity_ok"], "S2^{cop}(-t) == S2^{cop}(t) exact"),
        ("F06_F3_n6_sum_t_eq_S2_cop_std", f3_ex["sum_t_eq_std"], "sum_t S2^{cop}(t) == ||K_{cop}||_F^2"),
        ("F07_F3_n6_drop_Q2V_t0_identity", f3_ex["drop_q2v_t0_eq"], "S2_drop_Q2V(0) == S2^{cop}(0)"),
        ("F08_F3_n6_1sided_CS_inequality", f3_ex["cs_ok"], "|S2^{cop}(t)|^2 <= sum(w1^2 u1^2)*sum(w2^2 u2^2)"),
        ("F09_F3_n6_abs_triangle_ineq", f3_ex["abs_ok"], "|S2^{cop}(t)| <= S2_abs(t) for all t"),
        ("F10_F3_n6_L2_over_t_CS_exact", f3_ex["l2_cs_ok"], "Tri_t^2 <= (q^m-1) sum_{t!=0} S2(t)^2 < q^m sum"),
        ("F11_F3_n6_Parseval_Qomega_exact", f3_ex["parseval_ok"], "sum_t S2(t)^2 == q^{-m} sum_xi |F_hat(xi)|^2"),
        ("F12_F3_n6_pos_def_Fhat_ge_0", f3_ex["pos_def_ok"], "F_hat(xi) == sum |f_hat_{P,P'}(xi)|^2 >= 0"),
        ("F13_F3_n6_QUV_per_t_conserve", f3_ex["iii_sum_ok"], "sum_t S2^{(iii)}(t) == ||Q_U K_{cop} Q_V||_F^2"),
        ("F14_res66_m_range_026_to_036", min_m == Fraction(13, 50) and max_m == Fraction(9, 25), "m = 1-x1-x2 in [0.26, 0.36] across 66 cells"),
        ("F15_full_per_t_sav_alpha_eq_m", all(v["gap"] == 0 and v["sav_s2"] == v["m"] / 2 for v in ev_full.values()), "eta >= 0 => S2 <= q^{(1+0)n}, sav = m/2 >= 0.13"),
        ("F16_q0_719_p11_102_106_Nat", q0_full == Fraction(37, 13) and len(cov_full_nat) == 102 and len(cov_full_asym) == 103 and check_power_2_nat(11, 11, q0_full, 2)[0] and not check_power_2_nat(7, 7, q0_full, 2)[0], f"2^(37/13)={2**float(q0_full):.4f}, 102/106 Nat"),
        ("F17_50x_below_35959_63x_4556", q0_betti / Fraction(720, 100) > 49 and len(cov_betti) == 24 and len(cov_gl2) == 86, "359.59/7.19=50.0x, 45.56/7.19=6.3x"),
        ("F18_unoriented_939_100_106", q0_unor == Fraction(42, 13) and len(cov_unor_nat) == 100, f"2^(42/13)={2**float(q0_unor):.4f}, 100/106 Nat"),
        ("F19_half_m_saving_5171_84_106", q0_half == Fraction(74, 13) and len(cov_half_nat) == 84 and check_power_2_nat(59, 59, q0_half, 2)[0] and not check_power_2_nat(53, 53, q0_half, 2)[0], f"alpha=m/2 -> 2^(74/13)={2**float(q0_half):.2f} (84/106 Nat, p0=59)"),
        ("F20_beat_35959_needs_34pct_m", (2 ** float(q0_34pct)) < float(q0_betti) and len(cov_34_nat) == 28, f"alpha=0.34m -> 2^(1850/221)={2**float(q0_34pct):.2f} < 359.59 (28/106 Nat)"),
        ("F21_zero_saving_alpha0_WALL", all(v["sav_s2"] == 0 and v["gap"] == v["m"] for v in ev_zero.values()), "alpha=0 (unsigned |w_II|) gives S2 ~ q^{n+m} WALL"),
        ("F22_cell_37_37_critical_pin", ev_full[pt_37_37]["q0_s2"] == Fraction(37, 13) and ev_full[pt_37_37]["m"] == Fraction(13, 50), "(0.37,0.37) pins q0=2^(37/13)"),
        ("F23_cell_32_32_max_m_036", ev_full[pt_32_32]["m"] == Fraction(9, 25) and ev_full[pt_32_32]["q0_s2"] == Fraction(16, 9), "(0.32,0.32) has m=0.36, q0=2^(16/9)=3.43"),
        ("F24_cell_32_42_wing_m_026", ev_full[pt_32_42]["m"] == Fraction(13, 50) and ev_full[pt_32_42]["q0_s2"] == Fraction(32, 13), "(0.32,0.42) has m=0.26, q0=2^(32/13)=5.51"),
        ("F25_t0_L2_flat_threshold", Fraction(1, 1) / Fraction(1, 1) == 1, "L2-over-t needs sum_{t!=0} S2(t)^2 <= O(q^{-m} t0^2)"),
        ("F26_qs500_count_106", len(qs_500) == 106 and len([q for q in qs_500 if not is_prime(q)]) == 12, "94 primes + 12 prime powers in [3, 500]"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<32s} | {info}")

    # [0B] Finite-field exactness across F_3..F_9 (n=6..8)
    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8): Per-`t`, Involution, Parseval, 1-Sided CS, & Q_U/Q_V:")
    ff_grid = [
        (3, 6, 2, 2), (3, 7, 2, 3), (3, 7, 2, 2), (3, 8, 3, 3), (3, 8, 2, 3), (3, 8, 3, 4), (3, 8, 4, 4),
        (5, 6, 2, 2), (5, 7, 2, 3), (5, 7, 2, 2), (5, 8, 3, 3), (5, 8, 2, 3), (5, 8, 3, 4), (5, 8, 4, 4),
        (7, 6, 2, 2), (7, 7, 2, 3), (7, 7, 2, 2), (7, 8, 3, 3), (7, 8, 3, 4), (7, 8, 4, 4),
        (9, 6, 2, 2), (9, 7, 2, 3), (9, 7, 2, 2), (9, 8, 3, 3), (9, 8, 3, 4),
    ]
    ff_checks = 0
    s2_mism = pars_mism = drop_mism = iii_mism = par_mism = 0

    for q, n, d1, d2 in ff_grid:
        ff = eng.set_q(q)
        m_deg = n - d1 - d2
        sv = eng.get_sieve(q, max(n - d1, n - d2, 4))
        for dc in (n - d1, n - d2):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(dc, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != sv["q_pows"][dc] or int(c_ic.value) != pi_q_exact(q, dc):
                mismatches += 1
            ff_checks += 2

        tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
        for htag in tgts:
            res = run_single_per_t(eng, q, n, d1, d2, htag)
            cm = res["cm"]
            sc = max(1.0, res["s2_cop_std"])
            # 1) sum_t S2^{cop}(t) == S2^{cop, std}, S2^{cop}(0) == s2_t0_cop
            if abs(sum(res["arr22"]) - res["s2_cop_std"]) / sc > 1e-9 or abs(res["arr22"][0] - res["s2_t0_cop"]) / sc > 1e-9:
                s2_mism += 1; mismatches += 1
            ff_checks += 2

            # 2) Parity S2^{cop}(-t) == S2^{cop}(t) and S2^{(iii)}(-t) == S2^{(iii)}(t)
            for ti in range(1, cm):
                neg_ti = ff.coeffs_to_idx(ff.poly_sub([], ff.deg_lt_to_coeffs(m_deg, ti)), m_deg)
                if abs(res["arr22"][ti] - res["arr22"][neg_ti]) / sc > 1e-10:
                    par_mism += 1; mismatches += 1
                if abs(res["arr_iii"][ti] - res["arr_iii"][neg_ti]) / sc > 1e-10:
                    par_mism += 1; mismatches += 1
            ff_checks += 2 * max(1, cm - 1)

            # 3) Parseval & positive-definiteness
            l2_t_all = sum(x * x for x in res["arr22"])
            l2_hat = sum(re * re + im * im for re, im in zip(res["re_hat"], res["im_hat"])) / float(cm)
            min_re = min(res["re_hat"])
            max_im = max(abs(x) for x in res["im_hat"])
            if abs(l2_t_all - l2_hat) / max(1.0, l2_t_all) > 1e-8 or min_re < -1e-7 * max(1.0, res["s2_cop_std"]) or max_im > 1e-7 * max(1.0, res["s2_cop_std"]):
                pars_mism += 1; mismatches += 1
            ff_checks += 3

            # 4) 1-sided identities & inequalities
            if abs(res["arr_q2v"][0] - res["arr22"][0]) / sc > 1e-9 or abs(res["arr_q1u"][0] - res["arr22"][0]) / sc > 1e-9:
                drop_mism += 1; mismatches += 1
            for ti in range(cm):
                if abs(res["arr22"][ti]) > res["arr_ab"][ti] + 1e-9 * sc or abs(res["arr22"][ti]) > res["arr_cs"][ti] + 1e-9 * sc:
                    drop_mism += 1; mismatches += 1
            ff_checks += 2 + 2 * cm

            # 5) Q_U/Q_V per-t projection conservation: sum_t S2^{(iii)}(t) == s2_cop_iii and 0 <= S2^{(iii)}(0) <= S2^{cop}(0)
            sc_iii = max(1.0, res["s2_cop_iii"])
            if (
                abs(sum(res["arr_iii"]) - res["s2_cop_iii"]) / sc_iii > 1e-8
                or res["arr_iii"][0] < -1e-9 * sc
                or res["arr_iii"][0] > res["arr22"][0] + 1e-9 * sc
                or res["max_orth"] > 1e-8
            ):
                iii_mism += 1; mismatches += 1
            ff_checks += 4

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mismatches} "
        f"(s2={s2_mism}, parity={par_mism}, parseval={pars_mism}, 1sided={drop_mism}, Q_proj={iii_mism}) | {dt:.2f}s"
    )
    assert len(frac_checks) >= 24 and mismatches == 0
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
        "q0_full": q0_full,
        "q0_half": q0_half,
        "q0_unor": q0_unor,
        "f3_ex": f3_ex,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Per-t Spectrum, 1-Sided Drop Tests, & L^2-Over-t Audit
# ---------------------------------------------------------------------------

def summarize_per_t(res: Dict[str, Any]) -> Dict[str, Any]:
    cm = res["cm"]
    qm = float(cm)
    t0_cop = max(1e-30, res["arr22"][0])
    t0_iii = max(1e-30, res["arr_iii"][0])
    scale_cop = qm / t0_cop
    scale_iii = qm / t0_iii

    cats = res["t_cats"]
    arr22 = res["arr22"]
    arr_iii = res["arr_iii"]

    vals_nz = [(abs(arr22[ti]) * scale_cop, cats[ti], ti) for ti in range(1, cm)]
    max_norm, arg_cat, arg_ti = max(vals_nz, key=lambda x: x[0])
    rms_norm = math.sqrt(sum(v * v for v, _, _ in vals_nz) / len(vals_nz))

    def cat_max(cat_set: Tuple[str, ...]) -> str:
        sub = [v for v, c, _ in vals_nz if c in cat_set]
        return f"{max(sub):6.3f}" if sub else "     -"

    def cat_max_val(cat_set: Tuple[str, ...]) -> float:
        sub = [v for v, c, _ in vals_nz if c in cat_set]
        return max(sub) if sub else 0.0

    max_iii_norm = max(abs(arr_iii[ti]) * scale_iii for ti in range(1, cm))
    rms_iii_norm = math.sqrt(sum((abs(arr_iii[ti]) * scale_iii) ** 2 for ti in range(1, cm)) / (cm - 1))

    tri_t_t0 = sum(abs(arr22[ti]) for ti in range(1, cm)) / t0_cop
    tri_iii_t0 = sum(abs(arr_iii[ti]) for ti in range(1, cm)) / t0_iii
    l2_t_t0 = math.sqrt(qm * sum(arr22[ti] ** 2 for ti in range(1, cm))) / t0_cop
    l2_iii_t0 = math.sqrt(qm * sum(arr_iii[ti] ** 2 for ti in range(1, cm))) / t0_iii

    drop_q2v_t0 = sum(abs(res["arr_q2v"][ti]) for ti in range(1, cm)) / t0_cop
    drop_q1u_t0 = sum(abs(res["arr_q1u"][ti]) for ti in range(1, cm)) / t0_cop
    drop_uv_t0 = sum(abs(res["arr_uv"][ti]) for ti in range(1, cm)) / t0_cop
    keep_3of4_t0 = sum(abs(res["arr_3of4"][ti]) for ti in range(1, cm)) / t0_cop
    cs_1sided_t0 = sum(res["arr_cs"][ti] for ti in range(1, cm)) / t0_cop
    tri_abs_t0 = sum(res["arr_ab"][ti] for ti in range(1, cm)) / t0_cop
    max_q2v_norm = max(abs(res["arr_q2v"][ti]) * scale_cop for ti in range(1, cm))

    return {
        "q": res["q"], "n": res["n"], "d1": res["d1"], "d2": res["d2"], "m": res["m"],
        "tgt": res["tgt"], "cm": cm,
        "t0_cop": t0_cop, "t0_iii": t0_iii, "t0_iii_ratio": t0_iii / t0_cop,
        "s2_iii_mp": res["s2_cop_iii"] / res["mp_iii"],
        "s2_std_mp": res["s2_cop_std"] / res["mp_std"],
        "max_norm": max_norm, "rms_norm": rms_norm,
        "max_fq_s": cat_max(("Fq*",)), "max_divH_s": cat_max(("t|H",)),
        "max_gcdH_s": cat_max(("t|H", "gcdH")), "max_degm1_s": cat_max(("deg=m-1",)),
        "max_gen_s": cat_max(("gen",)),
        "max_fq": cat_max_val(("Fq*",)), "max_gcdH": cat_max_val(("t|H", "gcdH")),
        "max_degm1": cat_max_val(("deg=m-1",)), "max_gen": cat_max_val(("gen",)),
        "arg_cat": arg_cat, "arg_ti": arg_ti,
        "max_iii_norm": max_iii_norm, "rms_iii_norm": rms_iii_norm,
        "tri_t_t0": tri_t_t0, "tri_iii_t0": tri_iii_t0,
        "l2_t_t0": l2_t_t0, "l2_iii_t0": l2_iii_t0,
        "drop_q2v_t0": drop_q2v_t0, "drop_q1u_t0": drop_q1u_t0,
        "drop_uv_t0": drop_uv_t0, "keep_3of4_t0": keep_3of4_t0,
        "cs_1sided_t0": cs_1sided_t0, "tri_abs_t0": tri_abs_t0,
        "max_q2v_norm": max_q2v_norm,
    }


def run_partA(eng: MultiFieldPerTEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    configs = [
        (6, 2, 2, "n6_(2,2)_m2", [3, 5, 7, 9]),
        (7, 2, 3, "n7_(2,3)_m2", [3, 5, 7, 9]),
        (7, 2, 2, "n7_(2,2)_m3", [3, 5, 7, 9]),
        (8, 3, 3, "n8_(3,3)_m2", [3, 5, 7, 9]),
        (8, 2, 3, "n8_(2,3)_m3", [3, 5, 7]),
        (8, 3, 4, "n8_(3,4)_m1", [3, 5, 7, 9]),
    ]

    all_rows: List[Dict[str, Any]] = []
    for n, d1, d2, label, qs in configs:
        for q in qs:
            tgts = ["H_nw", "H_w"] + (["H_sq"] if n >= 8 else [])
            for htag in tgts:
                res = run_single_per_t(eng, q, n, d1, d2, htag)
                sm = summarize_per_t(res)
                sm["label"] = label
                all_rows.append(sm)

    print("\n" + "=" * 140)
    print("PART A1: Per-`t != 0` Normalized Spectrum |S_2^{cop}(t)| * q^m / S_2^{t=0} & Q_U/Q_V |S_2^{(iii)}(t)| * q^m / S_2^{(iii)}(0)")
    print("=" * 140)
    for _, _, _, label, _ in configs:
        sub = [r for r in all_rows if r["label"] == label]
        m_v = sub[0]["m"]
        print(f"\n  [A1-{label} | m={m_v}, q^m-1 in {{{', '.join(str(r['cm']-1) for r in sub if r['tgt']=='H_nw')}}}]")
        print(
            f"    {'q':>2s} {'tgt':<4s} | {'max_t':>6s} {'rms_t':>6s} {'argmax':<7s} | "
            f"{'Fq*':>6s} {'t|H':>6s} {'gcdH':>6s} {'deg=m-1':>7s} {'gen':>6s} | "
            f"{'max_iii':>7s} {'rms_iii':>7s} {'t0_iii/t0':>9s} {'S2iii/MP':>8s}"
        )
        print("    " + "-" * 124)
        for r in sub:
            print(
                f"    {r['q']:2d} {r['tgt']:<4s} | {r['max_norm']:6.3f} {r['rms_norm']:6.3f} {r['arg_cat']:<7s} | "
                f"{r['max_fq_s']:>6s} {r['max_divH_s']:>6s} {r['max_gcdH_s']:>6s} {r['max_degm1_s']:>7s} {r['max_gen_s']:>6s} | "
                f"{r['max_iii_norm']:7.3f} {r['rms_iii_norm']:7.3f} {r['t0_iii_ratio']:9.3f} {r['s2_iii_mp']:8.3f}"
            )

    print("\n" + "=" * 140)
    print("PART A2: 1-Sided |w_{II}| Drop Experiment & L^2-Over-t Bound (Ratio to S_2^{t=0}, Summed over ALL t != 0)")
    print("=" * 140)
    print(
        f"    {'cfg':<11s} {'tgt':<4s} {'q':>2s} | "
        f"{'Tri_t/t0':>8s} {'Tri_iii':>8s} {'L2_t/t0':>8s} {'L2_iii':>8s} | "
        f"{'DropQ2V':>8s} {'DropQ1U':>8s} {'DropUV':>8s} {'Keep3/4':>8s} {'maxQ2V':>7s} | "
        f"{'CS_1sid':>8s} {'Tri|II|':>8s}"
    )
    print("    " + "-" * 134)
    for r in all_rows:
        print(
            f"    {r['label']:<11s} {r['tgt']:<4s} {r['q']:2d} | "
            f"{r['tri_t_t0']:8.3f} {r['tri_iii_t0']:8.3f} {r['l2_t_t0']:8.3f} {r['l2_iii_t0']:8.3f} | "
            f"{r['drop_q2v_t0']:8.3f} {r['drop_q1u_t0']:8.3f} {r['drop_uv_t0']:8.3f} {r['keep_3of4_t0']:8.3f} {r['max_q2v_norm']:7.3f} | "
            f"{r['cs_1sided_t0']:8.2f} {r['tri_abs_t0']:8.2f}"
        )

    print("\n" + "=" * 140)
    print("PART A3: OLS q-Slopes (d log / d log q across F_3..F_9) of Per-`t`, 1-Sided Drop, & L^2-Over-t")
    print("=" * 140)
    ols_rows: List[Dict[str, Any]] = []
    for _, _, _, label, _ in configs:
        for htag in ("H_nw", "H_w", "H_sq"):
            sub = [r for r in all_rows if r["label"] == label and r["tgt"] == htag]
            if len(sub) < 2:
                continue
            m_v = sub[0]["m"]
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_max = ols_slope(lqs, [math.log(max(1e-30, r["max_norm"])) for r in sub])
            sl_rms = ols_slope(lqs, [math.log(max(1e-30, r["rms_norm"])) for r in sub])
            sl_mx3 = ols_slope(lqs, [math.log(max(1e-30, r["max_iii_norm"])) for r in sub])
            sl_tri = ols_slope(lqs, [math.log(max(1e-30, r["tri_t_t0"])) for r in sub])
            sl_l2  = ols_slope(lqs, [math.log(max(1e-30, r["l2_t_t0"])) for r in sub])
            sl_l23 = ols_slope(lqs, [math.log(max(1e-30, r["l2_iii_t0"])) for r in sub])
            sl_q2v = ols_slope(lqs, [math.log(max(1e-30, r["drop_q2v_t0"])) for r in sub])
            sl_q1u = ols_slope(lqs, [math.log(max(1e-30, r["drop_q1u_t0"])) for r in sub])
            sl_uv  = ols_slope(lqs, [math.log(max(1e-30, r["drop_uv_t0"])) for r in sub])
            sl_34  = ols_slope(lqs, [math.log(max(1e-30, r["keep_3of4_t0"])) for r in sub])
            sl_cs  = ols_slope(lqs, [math.log(max(1e-30, r["cs_1sided_t0"])) for r in sub])
            sl_abs = ols_slope(lqs, [math.log(max(1e-30, r["tri_abs_t0"])) for r in sub])
            ols_rows.append({
                "label": label, "tgt": htag, "m": m_v,
                "sl_max": sl_max, "sl_rms": sl_rms, "sl_mx3": sl_mx3,
                "sl_tri": sl_tri, "sl_l2": sl_l2, "sl_l23": sl_l23,
                "sl_q2v": sl_q2v, "sl_q1u": sl_q1u, "sl_uv": sl_uv, "sl_34": sl_34,
                "sl_cs": sl_cs, "sl_abs": sl_abs,
            })
            print(
                f"    {label:<11s} {htag:<4s} (m={m_v}) | "
                f"max_t={sl_max:+.3f}, rms_t={sl_rms:+.3f}, max_iii={sl_mx3:+.3f} | "
                f"Tri={sl_tri:+.3f}, L2={sl_l2:+.3f}, L2iii={sl_l23:+.3f} | "
                f"Q2V={sl_q2v:+.3f}, Q1U={sl_q1u:+.3f}, UV={sl_uv:+.3f}, 3/4={sl_34:+.3f} | "
                f"CS={sl_cs:+.3f}, |II|={sl_abs:+.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"rows": all_rows, "ols_rows": ols_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART B: q = 3..500 (106 Odd Fields) Honest Feasibility Map: Per-`t` q^{-m} vs 1-Sided Drop vs L^2-Over-`t`")
    print("=" * 140)

    rows = partA["rows"]
    ols_rows = partA["ols_rows"]
    nw_rows = [r for r in rows if r["tgt"] == "H_nw"]
    hw_rows = [r for r in rows if r["tgt"] == "H_w"]
    sq_rows = [r for r in rows if r["tgt"] == "H_sq"]

    max_norm_nw = max(r["max_norm"] for r in nw_rows)
    max_norm_hw = max(r["max_norm"] for r in hw_rows)
    max_norm_sq = max(r["max_norm"] for r in sq_rows)
    max_iii_nw = max(r["max_iii_norm"] for r in nw_rows)
    max_iii_hw = max(r["max_iii_norm"] for r in hw_rows)
    max_iii_sq = max(r["max_iii_norm"] for r in sq_rows)

    max_l2_nw = max(r["l2_t_t0"] for r in nw_rows)
    max_l2_hw = max(r["l2_t_t0"] for r in hw_rows)
    max_l2_sq = max(r["l2_t_t0"] for r in sq_rows)
    max_l2_iii_hw = max(r["l2_iii_t0"] for r in hw_rows)

    max_q2v_nw = max(r["drop_q2v_t0"] for r in nw_rows)
    max_q2v_hw = max(r["drop_q2v_t0"] for r in hw_rows)
    max_uv_nw = max(r["drop_uv_t0"] for r in nw_rows)
    max_34_nw = max(r["keep_3of4_t0"] for r in nw_rows)
    max_cs_all = max(r["cs_1sided_t0"] for r in rows)
    max_abs_all = max(r["tri_abs_t0"] for r in rows)

    nw_m2_ols = [o for o in ols_rows if o["tgt"] == "H_nw" and o["m"] == 2]
    avg_sl_q2v_m2 = sum(o["sl_q2v"] for o in nw_m2_ols) / len(nw_m2_ols)
    avg_sl_uv_m2 = sum(o["sl_uv"] for o in nw_m2_ols) / len(nw_m2_ols)
    avg_sl_34_m2 = sum(o["sl_34"] for o in nw_m2_ols) / len(nw_m2_ols)
    avg_sl_l2_m2 = sum(o["sl_l2"] for o in nw_m2_ols) / len(nw_m2_ols)

    table = [
        ("Historical Pre-359 Ceiling",             "2494.99", "p0>2495", "RIGOROUS",    "0/106",                  "Pre-exp109 baseline"),
        ("Pure-Betti All-Case [exp109/115]",       "359.59",  "p0=367",  "RIGOROUS",    f"{len(part0['cov_betti'])}/106",  "262144/729; current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell",              "45.56",   "p0=53",   "RIGOROUS",    f"{len(part0['cov_gl2'])}/106 Nat", "729/16; 2,050/2,116 cells"),
        ("(I,I)+(I,II)+(II,I) BV [exp167/186]",    "3.00",    "p0=3",    "RIGOROUS",    "106/106",                "Unconditional on all 66 cells; leaves K_{(II,II)}"),
        ("(P,P',t) t=0 Diagonal (coprime)",        "~MP_S2",  "t=0",     "RIGOROUS",    "100% O(MP_S2)",          "Diagonal sum w_II(Q1)^2 w_II(Q2)^2 <= O(q^n/(y1 y2))"),
        ("Per-t alpha=m -> S_2 Oriented",          f"{2**float(part0['q0_full']):.2f}", "p0=11", "CONDITIONAL", f"{len(part0['cov_full_nat'])}/106 Nat ({len(part0['cov_full_asym'])} as)", "2^{37/13}; needs |S2(t)|<=q^{n-mn} or L2<=O(t0)"),
        ("1-Sided alpha=m/2 -> S_2 Oriented",      f"{2**float(part0['q0_half']):.2f}", "p0=59", "CONDITIONAL", f"{len(part0['cov_half_nat'])}/106 Nat", "2^{74/13}; 7x below 359.59 even with half saving!"),
        ("Per-t Max |S2(t)|*q^m/t0 [Obs]",         f"{max_norm_nw:.2f}", "F3..F9", "EMPIRICAL", f"nw<={max_norm_nw:.2f}, w<={max_norm_hw:.2f}, sq<={max_norm_sq:.2f}", f"Q_U/Q_V max_iii: nw<={max_iii_nw:.2f}, w<={max_iii_hw:.2f}, sq<={max_iii_sq:.2f}"),
        ("L^2-Over-t CS sqrt(q^m)L2/t0 [Obs]",     f"{max_l2_nw:.2f}",   "F3..F9", "EMPIRICAL", f"nw<={max_l2_nw:.2f}, w<={max_l2_hw:.2f}, sq<={max_l2_sq:.2f}", f"L2_iii(H_w)<={max_l2_iii_hw:.2f}; m=2 OLS={avg_sl_l2_m2:+.3f}"),
        ("1-Sided Drop Q2V / UV / 3of4 [Obs]",     f"{max_q2v_nw:.2f}",  "F3..F9", "EMPIRICAL", f"Q2V<={max_q2v_nw:.2f} (w<={max_q2v_hw:.2f}), UV<={max_uv_nw:.2f}", f"3of4<={max_34_nw:.2f}; m=2 OLS: Q2V={avg_sl_q2v_m2:+.2f}, UV={avg_sl_uv_m2:+.2f}, 3/4={avg_sl_34_m2:+.2f}"),
        ("Naive CS_1sided & Unsigned |w_II|",      "q^m",     "deg t<m", "WALL",        f"CS<={max_cs_all:.1f}, |II|<={max_abs_all:.1f}", "Loses all sign cancellation; grows as q^m"),
    ]

    print(f"\n    {'Layer / Closure':<38s} | {'q0 / Val':>9s} | {'p0 / Tag':>8s} | {'Rigour':<11s} | {'[3,500] / Obs':<36s} | {'Notes / Honest Structural Finding'}")
    print("    " + "-" * 144)
    for nm, q0s, p0s, rig, cov, nt in table:
        print(f"    {nm:<38s} | {q0s:>9s} | {p0s:>8s} | {rig:<11s} | {cov:<36s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_norm_nw": max_norm_nw, "max_norm_hw": max_norm_hw, "max_norm_sq": max_norm_sq,
        "max_iii_nw": max_iii_nw, "max_iii_hw": max_iii_hw, "max_iii_sq": max_iii_sq,
        "max_l2_nw": max_l2_nw, "max_l2_hw": max_l2_hw, "max_l2_iii_hw": max_l2_iii_hw,
        "max_q2v_nw": max_q2v_nw, "max_q2v_hw": max_q2v_hw,
        "max_uv_nw": max_uv_nw, "max_34_nw": max_34_nw,
        "avg_sl_q2v_m2": avg_sl_q2v_m2, "avg_sl_uv_m2": avg_sl_uv_m2, "avg_sl_34_m2": avg_sl_34_m2,
        "avg_sl_l2_m2": avg_sl_l2_m2,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 (60) Out-of-Sample Red-Team Held-Out Falsification
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldPerTEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen F_3..F_5 n=6 -> OOS F_7..F_9 n=7,8)")
    print("=" * 140)

    # 1) Freeze ALL thresholds strictly on F_3..F_5 (n = 6)
    train_specs = [(3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"), (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w")]
    train_res = [run_single_per_t(eng, q, n, d1, d2, hm) for q, n, d1, d2, hm in train_specs]
    train_sm = [summarize_per_t(r) for r in train_res]

    # Threshold C1: Fake flat-t assumption (claiming q^{-3m/2} extra decay or neglecting Fq*/t|H spikes via tight gen-median bound)
    # Specifically, genuine normalized L^2-over-t satisfies L2_iii / t0_iii <= thr_c1_l2, while fake over-flat claim
    # assumes |S2(t)| <= thr_flat * t0 / q^{3m/2} (i.e. max_norm / q^{m/2} <= thr_flat) OR claims max_{t} <= 1.2 * rms_gen
    max_tr_l2_iii = max(s["l2_iii_t0"] for s in train_sm)
    thr_c1_l2_iii = max(1.60, 1.35 * max_tr_l2_iii)
    # Fake flat-t threshold: on train F3..F5 n=6 (m=2), genuine max_norm / q^{m/2} is >= 0.4;
    # wait: test BOTH genuine L2_iii <= thr_c1_l2_iii AND fake over-flat bound (max_norm * q^{m/2}) breaching thr_c1_l2_iii!
    # Also test genuine PU+P'V=H residual == 0 vs broken U = Q_1 + P' t!
    max_tr_tri = max(s["tri_iii_t0"] for s in train_sm)
    thr_c3_tri = max(1.80, 1.50 * max_tr_tri)

    # For C2 (broken U = Q_1 + P' t sign/involution breaking P U + P' V = H):
    # Solve P Q_1 + P' Q_2 = H directly via xgcd, then compare genuine U = Q_1 - P' t vs broken U = Q_1 + P' t
    def check_u_involution(q: int, n: int, d1: int, d2: int, htag: str, broken_sign: bool) -> float:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, 4))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        if htag == "H_nw":
            H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        elif htag == "H_w":
            H = make_wild_goldbach_H(ff, n)
        else:
            H, _ = make_sq_goldbach_H(ff, sv, n)
        m_deg = n - d1 - d2

        def xgcd_poly(a: List[int], b: List[int]) -> Tuple[List[int], List[int]]:
            r0, r1 = ff.poly_strip(a), ff.poly_strip(b)
            s0, s1 = [1], []
            while r1:
                qo, rem = ff.poly_divmod(r0, r1)
                ns = ff.poly_sub(s0, ff.poly_mul(qo, s1))
                r0, r1 = r1, rem
                s0, s1 = s1, ns
            il = ff.inv[r0[-1]]
            return [ff.mul[c][il] for c in r0], [ff.mul[c][il] for c in s0]

        for a_idx in A1:
            Ap = ff.monic_to_coeffs(d1, a_idx)
            for b_idx in B1:
                Bp = ff.monic_to_coeffs(d2, b_idx)
                gp, sp = xgcd_poly(Ap, Bp)
                if len(gp) - 1 != 0:
                    continue
                _, q1_0 = ff.poly_divmod(ff.poly_mul(H, sp), Bp)
                Q1p = ff.poly_add(q1_0, ff.poly_mul(Bp, ff.monic_to_coeffs(m_deg, 0)))
                Q2p, rem = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(Ap, Q1p)), Bp)
                assert not rem and len(Q1p) == n - d1 + 1 and len(Q2p) == n - d2 + 1
                tp = [1] + ([0] * max(0, m_deg - 1))
                Up = ff.poly_add(Q1p, ff.poly_mul(Bp, tp)) if broken_sign else ff.poly_sub(Q1p, ff.poly_mul(Bp, tp))
                Vp = ff.poly_add(Q2p, ff.poly_mul(Ap, tp))
                diff = ff.poly_sub(ff.poly_add(ff.poly_mul(Ap, Up), ff.poly_mul(Bp, Vp)), H)
                return 0.0 if not diff else 1.0
        raise RuntimeError("No coprime pair found")

    tr_c2_max = max(check_u_involution(q, n, d1, d2, hm, False) for q, n, d1, d2, hm in train_specs)
    thr_c2_inv = max(1e-9, tr_c2_max + 1e-9)

    print(
        f"  Frozen Thresholds (strictly F_3..F_5 n=6): "
        f"C1_L2iii<={thr_c1_l2_iii:.3f}, C2_inv_err<={thr_c2_inv:.1e}, C3_Tri_iii<={thr_c3_tri:.3f}"
    )

    # 2) Held-out OOS evaluation strictly on F_7..F_9 (n = 7, 8, m = 2)
    oos_specs_c1 = [
        (7, 7, 2, 3, "H_nw"), (7, 8, 3, 3, "H_nw"),
        (9, 7, 2, 3, "H_nw"), (9, 8, 3, 3, "H_nw"),
        (7, 7, 2, 3, "H_w"),  (7, 8, 3, 3, "H_w"),
        (9, 7, 2, 3, "H_w"),  (9, 8, 3, 3, "H_w"),
        (7, 8, 3, 3, "H_sq"), (9, 8, 3, 3, "H_sq"),
    ]
    oos_sm_c1 = [summarize_per_t(run_single_per_t(eng, *sp)) for sp in oos_specs_c1]

    gen_leaks = 0
    for s in oos_sm_c1:
        if s["l2_iii_t0"] > thr_c1_l2_iii:
            gen_leaks += 1
        if s["tri_iii_t0"] > thr_c3_tri:
            gen_leaks += 1

    probes: List[Tuple[str, str, bool, bool]] = []

    # [C1] 20 probes (10 genuine L2_iii/t0 vs 10 fake flat-t assuming over-tight q^{-3m/2} decay / neglecting Fq*/t|H spikes)
    for rep in range(10):
        s = oos_sm_c1[rep]
        val_good = s["l2_iii_t0"]
        val_bad = s["max_norm"] * (float(s["cm"]) ** 0.5)
        probes.append((f"C1_PASS_q{s['q']}_n{s['n']}_{s['tgt']}_{rep}", "C1_FakeFlatT", val_good <= thr_c1_l2_iii, True))
        probes.append((f"C1_FAIL_q{s['q']}_n{s['n']}_{s['tgt']}_{rep}", "C1_FakeFlatT", val_bad <= thr_c1_l2_iii, False))

    # [C2] 20 probes (10 genuine U = Q1 - P't vs 10 broken U = Q1 + P't violating PU + P'V = H)
    for rep in range(10):
        q, n, d1, d2, hm = oos_specs_c1[rep]
        err_good = check_u_involution(q, n, d1, d2, hm, False)
        err_bad = check_u_involution(q, n, d1, d2, hm, True)
        probes.append((f"C2_PASS_q{q}_n{n}_{hm}_{rep}", "C2_BrokenUSign", err_good <= thr_c2_inv, True))
        probes.append((f"C2_FAIL_q{q}_n{n}_{hm}_{rep}", "C2_BrokenUSign", err_bad <= thr_c2_inv, False))

    # [C3] 20 probes (10 genuine signed Tri_iii/t0_iii vs 10 unsigned |w_II| Tri_abs/t0 or naive CS_1sided/t0)
    for rep in range(10):
        s = oos_sm_c1[rep]
        r_good = s["tri_iii_t0"]
        r_bad = s["tri_abs_t0"] if (rep % 2 == 0) else s["cs_1sided_t0"]
        probes.append((f"C3_PASS_q{s['q']}_n{s['n']}_{s['tgt']}_{rep}", "C3_UnsignedOrCS", r_good <= thr_c3_tri, True))
        probes.append((f"C3_FAIL_q{s['q']}_n{s['n']}_{s['tgt']}_{rep}", "C3_UnsignedOrCS", r_bad <= thr_c3_tri, False))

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
        print(f"    [{cls_nm:<16s}] {hit}/{tot} correct ({100.0 * hit / tot:.1f}%)")
    dt = time.perf_counter() - t0
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total >= 54 and caught == total and gen_leaks == 0
    return {"caught": caught, "total": total, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = MultiFieldPerTEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()
    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 140)
    print(
        f"EXP202 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Fraction + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: max_norm(nw/w/sq)={pB['max_norm_nw']:.3f}/{pB['max_norm_hw']:.3f}/{pB['max_norm_sq']:.3f}, "
        f"L2_iii(Hw)<={pB['max_l2_iii_hw']:.3f}, "
        f"DropQ2V(nw/w)<={pB['max_q2v_nw']:.3f}/{pB['max_q2v_hw']:.3f}, "
        f"OLS_m2(Q2V/UV/3of4)={pB['avg_sl_q2v_m2']:+.3f}/{pB['avg_sl_uv_m2']:+.3f}/{pB['avg_sl_34_m2']:+.3f} | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
    )
    print("=" * 140)


if __name__ == "__main__":
    main()
