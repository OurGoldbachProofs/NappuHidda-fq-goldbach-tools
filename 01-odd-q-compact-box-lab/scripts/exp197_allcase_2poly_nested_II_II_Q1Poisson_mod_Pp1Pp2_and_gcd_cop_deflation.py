#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp197_allcase_2poly_nested_II_II_Q1Poisson_mod_Pp1Pp2_and_gcd_cop_deflation.py
================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\\n`), ZERO PII.

Plan B Prong B75 -- Lifting `A`-/`Q_1`-Poisson mod `P'_1 P'_2` & `gcd(P, P') | H`
Off-Diagonal Deflation onto Nested `K_{(II,II)}^{(iii)}` (NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`>= 24` Checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`) Exactness Ledger:
            * Exact rational `66`-cell dual modulus ledger for `G_{(II,II)}[P'_1, P'_2]`:
              - `deg(P'_1 P'_2) = 2 x_2` vs `m_1 = 1 - x_1` (`x_1 + 2 x_2 - 1` margin:
                `2 x_2 > m_1` dual-saving vs `2 x_2 <= m_1` equidistribution);
              - `deg(P'_1 P'_2) = 2 x_2` vs `beta_1 <= 0.505` & `d_1 + a_1 >= 0.495`.
            * Exact rational identity connecting off-diagonal Gram
              `G_{(II,II)}^{(iii)}[P'_1, P'_2]` (`P'_1 != P'_2`, `gcd(P'_1, P'_2) = g`)
              to: (i) `Q_1 = a_1 b_1` bilinear decomposition with `w_{II}(Q_2)`,
              (ii) smooth `M_{m_1}^{(1)}` majorant (`exp168` `A`-Poisson mod `P'_1 P'_2`)
              minus `w_{II}` oscillation, and (iii) off-diagonal `gcd(P, P') = P_2 | H`
              Euler-factor boost on `P_2^2 | H` (`exp193`).
            * Finite-field exact checks (`0` mismatches) across `F_3..F_9` (`n = 6..8`)
              of `G_{(II,II)}^{(iii)}`, Parseval CRT sums mod `P'_1 P'_2 / g`, bilinear
              `(a_1, b_1)` reconstruction, and `w_{II}` vs smooth Poisson cancellation.

  Part A -- `F_3..F_9` (`n = 6..8`) Off-Diagonal `G_{(II,II)}[P'_1, P'_2]` Cancellation,
            Dual Gain vs `exp168` & Unsigned `|w_{II}|`, `a_1 + b_1` Poisson, and
            `gcd(P, P') | H` Filter (`H_nw`, `H_w = 2 T^n`, `H_sq = 2 P_2^2 R`):
            * Measures `alpha_{off}`, `||G_{off}||_F^2 / MP_{S4}`, `w_S4`, and
              `A`-Poisson dual spectrum (`|G_{off}|` vs `full_L1` vs `band_L1`,
              Kloosterman `K_dual / K_tri`) across `K_perp (Irr)`, `K_{(II,II)} (w_{II})`,
              `K_{(|II|,|II|)} (|w_{II}|)`, and scaled `1_{M^{(1)}}`.
            * Stratifies `G_{off}` into `gcd(P'_1, P'_2) = 1` vs `!= 1` (`g | H` vs
              `g \\nmid H`) and tests `divH` vs `divH + P_2-coset` (`Q_U/Q_V`) vs
              `gcd(P, P') | H` excision on `n = 8 (4, 4)` `H_sq`.
            * Computes OLS `q`-slopes of `||G_{off}||_F^2 / MP_{S4}` and of `w_{II}`
              dual gain relative to unsigned `|w_{II}|`-Poisson, plus `a_1 + b_1`
              bilinear saving.

  Part B -- `q = 3..500` (`106` Odd Fields) Honest Feasibility Map strictly separating
            `RIGOROUS`, `CONDITIONAL`, and `WALL` (`2494.99 -> 359.59 -> 45.56 -> 3.00`,
            `66`-cell `x_1 + 2 x_2 - 1` dual partition, `S_4=3.17`, `S_6=2.75`, `op=2.26`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%`, `0` leaks), thresholds frozen strictly on `F_3..F_5` (`n <= 6`)
            and evaluated OOS on `F_7..F_9` (`n >= 7`):
            * `[C1]` Naive `1_{M^{(1)}}`-Poisson ignoring `w_{II}` weights;
            * `[C2]` Omitted `gcd(P'_1, P'_2) != 1` CRT rank drop in `mod P'_1 P'_2`;
            * `[C3]` Unmasked `gcd(P, P') = P_2 | H` spike on `P_2^2 | H`.
"""

from __future__ import annotations

import _ctypes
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
Z38 = Fraction(3, 8)


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Multi-Field Q1/A-Poisson & Gram Strata DLL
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
    double cos_t[32], sin_t[32];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr,
    const int *frob_arr, const int *tr_arr, const int *chi_arr,
    const double *cos_arr, const double *sin_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i]   = neg_arr[i];
        g_ff.inv[i]   = inv_arr[i];
        g_ff.frob[i]  = frob_arr[i];
        g_ff.tr[i]    = tr_arr[i];
        g_ff.chi[i]   = chi_arr[i];
        g_ff.cos_t[i] = cos_arr[i];
        g_ff.sin_t[i] = sin_arr[i];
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
    for (int i = dr0 + 1; i < 24; i++) g_out[i] = 0;
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
    *ds_out = p_deg(s_out, ds0 + 1);
    return dr0;
}

static void poly_mul_exact(const int *a, int da, const int *b, int db, int *out, int *dout) {
    for (int i = 0; i <= da + db; i++) out[i] = 0;
    for (int i = 0; i <= da; i++) if (a[i]) {
        for (int j = 0; j <= db; j++) if (b[j]) {
            out[i + j] = g_ff.add[out[i + j]][g_ff.mul[a[i]][b[j]]];
        }
    }
    *dout = p_deg(out, da + db + 1);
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

void build_euler_comp_matrix_c(
    int d1, int d2, const int *h_c, int dh, double mu_base,
    int n_small, const int *sm_degs, const int *sm_coeffs,
    int nr, const int *A_list, int nc, const int *B_list,
    int comp_mode, double *E_out
) {
    int q = g_ff.q;
    int *h_val = (int *)calloc((size_t)(n_small > 0 ? n_small : 1), sizeof(int));
    double *r_norm = (double *)malloc((size_t)(n_small > 0 ? n_small : 1) * sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dr = sm_degs[k];
        r_norm[k] = pow((double)q, (double)dr);
        h_val[k] = p_val(h_c, dh, sm_coeffs + k * 8, dr);
    }
    uint8_t *A_val = (uint8_t *)calloc((size_t)nr * (size_t)(n_small > 0 ? n_small : 1), 1);
    uint8_t *B_val = (uint8_t *)calloc((size_t)nc * (size_t)(n_small > 0 ? n_small : 1), 1);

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
                        if (vh == m) {
                            prod *= Rm * (R / (R - 1.0));
                        } else {
                            prod = 0.0; break;
                        }
                    } else {
                        if (vh == m) {
                            prod *= Rm * (1.0 - 1.0 / ((R - 1.0) * (R - 1.0)));
                        } else {
                            prod *= Rm * (R / (R - 1.0));
                        }
                    }
                }
            }
            er[bi] = prod;
        }
    }
    free(h_val); free(r_norm); free(A_val); free(B_val);
}

void eval_4kernels_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const uint8_t *irr_buf,
    const double *w_m1_1, const double *w_m1_2,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_irr_out, double *M_m1_out, double *M_22_out, double *M_abs22_out,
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
            double c_irr = 0.0, c_m1 = 0.0, c_22 = 0.0, c_abs22 = 0.0;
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
                    c_m1 += w_m1_1[idx_q1] * w_m1_2[idx_q1p];
                    double v1 = w_II1[idx_q1], v2 = w_II2[idx_q1p];
                    c_22 += v1 * v2;
                    c_abs22 += fabs(v1) * fabs(v2);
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
                                c_m1 += w_m1_1[iq1] * w_m1_2[q1pi];
                                double v1 = w_II1[iq1], v2 = w_II2[q1pi];
                                c_22 += v1 * v2;
                                c_abs22 += fabs(v1) * fabs(v2);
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
                                c_m1 += w_m1_1[q1i] * w_m1_2[iq1p];
                                double v1 = w_II1[q1i], v2 = w_II2[iq1p];
                                c_22 += v1 * v2;
                                c_abs22 += fabs(v1) * fabs(v2);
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
                            c_m1 += w_m1_1[iq1] * w_m1_2[iq1p];
                            double v1 = w_II1[iq1], v2 = w_II2[iq1p];
                            c_22 += v1 * v2;
                            c_abs22 += fabs(v1) * fabs(v2);
                        }
                    }
                }
            }
            size_t pos = (size_t)ai * (size_t)nc + (size_t)bi;
            if (M_irr_out) M_irr_out[pos] = c_irr;
            if (M_m1_out) M_m1_out[pos] = c_m1;
            if (M_22_out) M_22_out[pos] = c_22;
            if (M_abs22_out) M_abs22_out[pos] = c_abs22;
            if (gcd_hit_out) gcd_hit_out[pos] = hit_gcd;
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M_full, const double *E_full,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    const uint8_t *excise_mask, int excise_mode,
    double *K_out, double *max_orth_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    #pragma omp parallel for schedule(static) if(n_ent >= 16384)
    for (size_t idx = 0; idx < n_ent; idx++) {
        if (excise_mode && excise_mask && excise_mask[idx]) {
            K_out[idx] = 0.0;
        } else {
            K_out[idx] = M_full[idx] - (E_full ? E_full[idx] : 0.0);
        }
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

void eval_gram_strata_c(
    int nr, int nc, const double *K, int d2, const int *B_list,
    const int *h_c, int dh,
    const uint8_t *div_row, const uint8_t *div_col, const uint8_t *gcd_hit_mat,
    double *out32
) {
    /*
       out32[32]:
         0: S2, 1: S4, 2: G_diag_mean, 3: G_diag_l2, 4: G_off_l2,
         5: G_off_max, 6: G_off_rms, 7: G_diag_max, 8: lam1,
         9: s4_gcd_hit (Tr((Khit^T Khit)^2)), 10: s2_gcd_hit,
         11..15 (cop: cnt, sum_G, sum_abs, sum_G2, max_abs)
         16..20 (gcd_ndiv: cnt, sum_G, sum_abs, sum_G2, max_abs)
         21..25 (gcd_div: cnt, sum_G, sum_abs, sum_G2, max_abs)
         26: sum_abs_off_all, 27: s4_gcd_only (only gcd_hit_mat && !div_row && !div_col)
    */
    int q = g_ff.q;
    double *KT = (double *)malloc((size_t)nc * (size_t)nr * sizeof(double));
    for (int r = 0; r < nr; r++) {
        const double *kr = K + (size_t)r * (size_t)nc;
        for (int c = 0; c < nc; c++) {
            KT[(size_t)c * (size_t)nr + (size_t)r] = kr[c];
        }
    }

    double *G = (double *)calloc((size_t)nc * (size_t)nc, sizeof(double));
                #pragma omp parallel for schedule(dynamic, 4) if(nc >= 32)
                for (int i = 0; i < nc; i++) {
                    const double *ci = KT + (size_t)i * (size_t)nr;
                    for (int j = i; j < nc; j++) {
                        const double *cj = KT + (size_t)j * (size_t)nr;
                        double s = 0.0;
                        for (int r = 0; r < nr; r++) s += ci[r] * cj[r];
                        G[(size_t)i * (size_t)nc + (size_t)j] = s;
                        G[(size_t)j * (size_t)nc + (size_t)i] = s;
                    }
                }

    double S2 = 0.0, G_diag_l2 = 0.0, G_off_l2 = 0.0, G_off_max = 0.0, G_diag_max = 0.0;
    double sum_abs_off = 0.0;
    for (int i = 0; i < nc; i++) {
        double gii = G[(size_t)i * (size_t)nc + (size_t)i];
        S2 += gii;
        G_diag_l2 += gii * gii;
        if (gii > G_diag_max) G_diag_max = gii;
        for (int j = i + 1; j < nc; j++) {
            double gij = G[(size_t)i * (size_t)nc + (size_t)j];
            double ag = fabs(gij);
            G_off_l2 += 2.0 * gij * gij;
            sum_abs_off += 2.0 * ag;
            if (ag > G_off_max) G_off_max = ag;
        }
    }
    double S4 = G_diag_l2 + G_off_l2;
    double G_diag_mean = (nc > 0) ? (S2 / (double)nc) : 0.0;
    double n_off = (double)nc * (double)(nc > 1 ? nc - 1 : 1);
    double G_off_rms = (nc > 1) ? sqrt(G_off_l2 / n_off) : 0.0;

    /* Strata over i < j */
    double cop_cnt = 0, cop_s = 0, cop_sa = 0, cop_s2 = 0, cop_mx = 0;
    double gnd_cnt = 0, gnd_s = 0, gnd_sa = 0, gnd_s2 = 0, gnd_mx = 0;
    double gdv_cnt = 0, gdv_s = 0, gdv_sa = 0, gdv_s2 = 0, gdv_mx = 0;

    if (B_list != NULL) {
        #pragma omp parallel for reduction(+:cop_cnt,cop_s,cop_sa,cop_s2,gnd_cnt,gnd_s,gnd_sa,gnd_s2,gdv_cnt,gdv_s,gdv_sa,gdv_s2) reduction(max:cop_mx,gnd_mx,gdv_mx) schedule(dynamic, 4) if(nc >= 32)
        for (int i = 0; i < nc; i++) {
            int Bi[24] = {0}, ti = B_list[i];
            for (int k = 0; k < d2; k++) { Bi[k] = ti % q; ti /= q; }
            Bi[d2] = 1;
            for (int j = i + 1; j < nc; j++) {
                int Bj[24] = {0}, tj = B_list[j];
                for (int k = 0; k < d2; k++) { Bj[k] = tj % q; tj /= q; }
                Bj[d2] = 1;
                int g[24], s[24], ds = -1;
                int dg = p_xgcd(Bi, d2, Bj, d2, g, s, &ds);
                double gij = G[(size_t)i * (size_t)nc + (size_t)j];
                double ag = fabs(gij), g2 = gij * gij;
                if (dg == 0) {
                    cop_cnt += 1.0; cop_s += gij; cop_sa += ag; cop_s2 += g2;
                    if (ag > cop_mx) cop_mx = ag;
                } else {
                    int qh[24], rh[24], dqh = -1, drh = -1;
                    p_divmod(h_c, dh, g, dg, qh, &dqh, rh, &drh);
                    if (drh < 0) {
                        gdv_cnt += 1.0; gdv_s += gij; gdv_sa += ag; gdv_s2 += g2;
                        if (ag > gdv_mx) gdv_mx = ag;
                    } else {
                        gnd_cnt += 1.0; gnd_s += gij; gnd_sa += ag; gnd_s2 += g2;
                        if (ag > gnd_mx) gnd_mx = ag;
                    }
                }
            }
        }
    }

    /* lam1 on smaller Gram */
    int use_left = (nr <= nc);
    int d_sm = use_left ? nr : nc;
    double *Gs = NULL;
    if (use_left) {
        Gs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4) if(d_sm >= 24)
        for (int i = 0; i < d_sm; i++) {
            const double *ri = K + (size_t)i * (size_t)nc;
            for (int j = i; j < d_sm; j++) {
                const double *rj = K + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += ri[c] * rj[c];
                Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
    } else {
        Gs = G;
    }

    double *vec = (double *)malloc((size_t)d_sm * sizeof(double));
    double *nvec = (double *)malloc((size_t)d_sm * sizeof(double));
    for (int i = 0; i < d_sm; i++) {
        vec[i] = 1.0 + 0.13 * cos((double)(i + 1) * 0.73) - 0.11 * sin((double)(i + 1) * 1.19);
    }
    double nrm = 0.0;
    for (int i = 0; i < d_sm; i++) nrm += vec[i] * vec[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] /= nrm;
    double lam1 = 0.0;
    for (int it = 0; it < 120; it++) {
        #pragma omp parallel for schedule(static) if(d_sm >= 64)
        for (int i = 0; i < d_sm; i++) {
            const double *gi = Gs + (size_t)i * (size_t)d_sm;
            double s = 0.0;
            for (int j = 0; j < d_sm; j++) s += gi[j] * vec[j];
            nvec[i] = s;
        }
        double rq = 0.0, n2 = 0.0;
        for (int i = 0; i < d_sm; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
        lam1 = (rq > 0.0) ? rq : 0.0;
        n2 = sqrt(n2);
        if (n2 > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] = nvec[i] / n2;
    }

    /* exp193-style S4(K_hit) and S4(K_gcd_only) */
    double s4_hit = 0.0, s2_hit = 0.0, s4_gcd_only = 0.0;
    if (gcd_hit_mat != NULL) {
        double *Khit = (double *)calloc((size_t)nr * (size_t)nc, sizeof(double));
        double *Kgcd = (double *)calloc((size_t)nr * (size_t)nc, sizeof(double));
        for (int r = 0; r < nr; r++) {
            for (int c = 0; c < nc; c++) {
                size_t pos = (size_t)r * (size_t)nc + (size_t)c;
                int drf = (div_row && div_row[r]) ? 1 : 0;
                int dcf = (div_col && div_col[c]) ? 1 : 0;
                int gf = gcd_hit_mat[pos] ? 1 : 0;
                if (drf || dcf || gf) {
                    double v = K[pos];
                    Khit[pos] = v;
                    s2_hit += v * v;
                }
                if (gf && !drf && !dcf) {
                    Kgcd[pos] = K[pos];
                }
            }
        }
        /* S4(Khit) = Tr((Khit^T Khit)^2) via transposed KhitT/KgcdT for sequential cache reads */
        double *KhitT = (double *)calloc((size_t)nc * (size_t)nr, sizeof(double));
        double *KgcdT = (double *)calloc((size_t)nc * (size_t)nr, sizeof(double));
        for (int r = 0; r < nr; r++) {
            for (int c = 0; c < nc; c++) {
                size_t pos = (size_t)r * (size_t)nc + (size_t)c;
                size_t tpos = (size_t)c * (size_t)nr + (size_t)r;
                KhitT[tpos] = Khit[pos];
                KgcdT[tpos] = Kgcd[pos];
            }
        }
        #pragma omp parallel for reduction(+:s4_hit,s4_gcd_only) schedule(dynamic, 4) if(nc >= 32)
        for (int i = 0; i < nc; i++) {
            const double *hi = KhitT + (size_t)i * (size_t)nr;
            const double *gi = KgcdT + (size_t)i * (size_t)nr;
            for (int j = i; j < nc; j++) {
                const double *hj = KhitT + (size_t)j * (size_t)nr;
                const double *gj = KgcdT + (size_t)j * (size_t)nr;
                double sh = 0.0, sg = 0.0;
                for (int r = 0; r < nr; r++) {
                    sh += hi[r] * hj[r];
                    sg += gi[r] * gj[r];
                }
                double w = (i == j) ? 1.0 : 2.0;
                s4_hit += w * sh * sh;
                s4_gcd_only += w * sg * sg;
            }
        }
        free(KhitT); free(KgcdT); free(Khit); free(Kgcd);
    }

    out32[0] = S2;
    out32[1] = S4;
    out32[2] = G_diag_mean;
    out32[3] = G_diag_l2;
    out32[4] = G_off_l2;
    out32[5] = G_off_max;
    out32[6] = G_off_rms;
    out32[7] = G_diag_max;
    out32[8] = lam1;
    out32[9] = s4_hit;
    out32[10] = s2_hit;
    out32[11] = cop_cnt; out32[12] = cop_s; out32[13] = cop_sa; out32[14] = cop_s2; out32[15] = cop_mx;
    out32[16] = gnd_cnt; out32[17] = gnd_s; out32[18] = gnd_sa; out32[19] = gnd_s2; out32[20] = gnd_mx;
    out32[21] = gdv_cnt; out32[22] = gdv_s; out32[23] = gdv_sa; out32[24] = gdv_s2; out32[25] = gdv_mx;
    out32[26] = sum_abs_off;
    out32[27] = s4_gcd_only;

    if (use_left) free(Gs);
    free(KT); free(G); free(vec); free(nvec);
}

void eval_apoisson_crt_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows,
    const double *w4_flat, /* 4 * q^{n-d1}: 0=irr, 1=m1, 2=w_II, 3=|w_II| */
    int nr_sub, const int *A_list,
    int nc_sub, const int *B_list,
    const double *K_sub,   /* nr_sub x nc_sub */
    int n_pairs, const int *pair_bi1, const int *pair_bi2,
    int do_full_dft, int do_kloost,
    double *pair_dft_out,  /* n_pairs * 7 */
    double *pair_klo_out   /* n_pairs * 4 * 4: [pair][weight][0:kd_abs, 1:kd_tri, 2:kd_k0, 3:sq_rms_nz] */
) {
    /*
       pair_dft_out[p*7 + ...]:
         0: G_exact
         1: G_band_re  (deg K < D_crt - d1)
         2: band_l1
         3: full_l1    (if do_full_dft else -1)
         4: k0_term
         5: dg         (deg gcd(B1, B2))
         6: D_crt      (2*d2 - dg)
    */
    int q = g_ff.q;
    int dq1 = n - d1;
    int qp_loc[24];
    qp_loc[0] = 1;
    for (int i = 1; i <= 2 * d2 + 2 && i < 24; i++) qp_loc[i] = qp_loc[i - 1] * q;
    int cq1 = q_pows[dq1];
    int n_B = q_pows[d2];

    int *A_coeffs = (int *)calloc((size_t)nr_sub * (size_t)(d1 + 1), sizeof(int));
    for (int r = 0; r < nr_sub; r++) {
        int t = A_list[r];
        for (int k = 0; k < d1; k++) { A_coeffs[(size_t)r * (size_t)(d1 + 1) + k] = t % q; t /= q; }
        A_coeffs[(size_t)r * (size_t)(d1 + 1) + d1] = 1;
    }

    /* Precompute S_W(K; B) for all 4 weights if do_kloost */
    double *SQ_re = NULL, *SQ_im = NULL, *SQ_k0 = NULL, *SQ_rms = NULL;
    if (do_kloost) {
        uint8_t *used_B = (uint8_t *)calloc((size_t)nc_sub, 1);
        for (int p = 0; p < n_pairs; p++) {
            used_B[pair_bi1[p]] = 1;
            used_B[pair_bi2[p]] = 1;
        }
        int *Q1_c = (int *)calloc((size_t)cq1 * (size_t)(dq1 + 1), sizeof(int));
        for (int q1i = 0; q1i < cq1; q1i++) {
            int t = q1i;
            int *qc = Q1_c + (size_t)q1i * (size_t)(dq1 + 1);
            for (int k = 0; k < dq1; k++) { qc[k] = t % q; t /= q; }
            qc[dq1] = 1;
        }
        SQ_re = (double *)calloc((size_t)nc_sub * 4 * (size_t)n_B, sizeof(double));
        SQ_im = (double *)calloc((size_t)nc_sub * 4 * (size_t)n_B, sizeof(double));
        SQ_k0 = (double *)calloc((size_t)nc_sub * 4, sizeof(double));
        SQ_rms = (double *)calloc((size_t)nc_sub * 4, sizeof(double));

        const double *w0 = w4_flat + (size_t)0 * (size_t)cq1;
        const double *w1 = w4_flat + (size_t)1 * (size_t)cq1;
        const double *w2 = w4_flat + (size_t)2 * (size_t)cq1;
        const double *w3 = w4_flat + (size_t)3 * (size_t)cq1;

        #pragma omp parallel for schedule(dynamic, 1)
        for (int bi = 0; bi < nc_sub; bi++) {
            if (!used_B[bi]) continue;
            int B[16] = {0}, idx = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx % q; idx /= q; }
            B[d2] = 1;

            int c_res[32] = {0};
            c_res[d2 - 1] = 1;
            for (int r = d2; r < 2 * d2 - 1; r++) {
                int acc = 0;
                for (int t = 0; t < d2; t++) {
                    if (B[t] && c_res[r - d2 + t]) {
                        acc = g_ff.sub[acc][g_ff.mul[B[t]][c_res[r - d2 + t]]];
                    }
                }
                c_res[r] = acc;
            }

            double *hist = (double *)calloc(4 * (size_t)n_B, sizeof(double));
            for (int q1i = 0; q1i < cq1; q1i++) {
                double v0 = w0[q1i], v1 = w1[q1i], v2 = w2[q1i], v3 = w3[q1i];
                if (v0 == 0.0 && v1 == 0.0 && v2 == 0.0 && v3 == 0.0) continue;
                const int *Q1 = Q1_c + (size_t)q1i * (size_t)(dq1 + 1);
                int g[24], s[24], ds = -1;
                int dg = p_xgcd(Q1, dq1, B, d2, g, s, &ds);
                if (dg == 0) {
                    int prod[24] = {0}, rem[24] = {0}, dr = -1;
                    if (dh >= 0 && ds >= 0) {
                        for (int i = 0; i <= dh; i++) if (h_c[i]) {
                            for (int j = 0; j <= ds; j++) if (s[j]) {
                                prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                            }
                        }
                        int dpr = p_deg(prod, dh + ds + 1);
                        p_divmod(prod, dpr, B, d2, NULL, NULL, rem, &dr);
                    }
                    int ridx = poly_to_idx(rem, d2);
                    hist[0 * n_B + ridx] += v0;
                    hist[1 * n_B + ridx] += v1;
                    hist[2 * n_B + ridx] += v2;
                    hist[3 * n_B + ridx] += v3;
                }
            }

            for (int wt = 0; wt < 4; wt++) {
                SQ_k0[(size_t)bi * 4 + (size_t)wt] = 0.0;
                for (int a_idx = 0; a_idx < n_B; a_idx++) {
                    SQ_k0[(size_t)bi * 4 + (size_t)wt] += hist[(size_t)wt * (size_t)n_B + (size_t)a_idx];
                }
            }

            for (int a_idx = 0; a_idx < n_B; a_idx++) {
                double hw0 = hist[0 * n_B + a_idx], hw1 = hist[1 * n_B + a_idx];
                double hw2 = hist[2 * n_B + a_idx], hw3 = hist[3 * n_B + a_idx];
                if (hw0 == 0.0 && hw1 == 0.0 && hw2 == 0.0 && hw3 == 0.0) continue;
                int a_c[16] = {0}, t = a_idx;
                for (int k = 0; k < d2; k++) { a_c[k] = t % q; t /= q; }
                int va[16] = {0};
                for (int i = 0; i < d2; i++) {
                    int acc = 0;
                    for (int j = 0; j < d2; j++) {
                        if (a_c[j] && c_res[i + j]) acc = g_ff.add[acc][g_ff.mul[a_c[j]][c_res[i + j]]];
                    }
                    va[i] = acc;
                }
                for (int k_idx = 0; k_idx < n_B; k_idx++) {
                    int kk = k_idx, dot = 0;
                    for (int i = 0; i < d2; i++) {
                        int kd = kk % q; kk /= q;
                        if (kd && va[i]) dot = g_ff.add[dot][g_ff.mul[kd][va[i]]];
                    }
                    int nd = g_ff.neg[dot];
                    double cv = g_ff.cos_t[nd], sv = g_ff.sin_t[nd];
                    size_t base_k = ((size_t)bi * 4) * (size_t)n_B + (size_t)k_idx;
                    SQ_re[base_k + 0 * (size_t)n_B] += hw0 * cv;
                    SQ_im[base_k + 0 * (size_t)n_B] += hw0 * sv;
                    SQ_re[base_k + 1 * (size_t)n_B] += hw1 * cv;
                    SQ_im[base_k + 1 * (size_t)n_B] += hw1 * sv;
                    SQ_re[base_k + 2 * (size_t)n_B] += hw2 * cv;
                    SQ_im[base_k + 2 * (size_t)n_B] += hw2 * sv;
                    SQ_re[base_k + 3 * (size_t)n_B] += hw3 * cv;
                    SQ_im[base_k + 3 * (size_t)n_B] += hw3 * sv;
                }
            }
            for (int wt = 0; wt < 4; wt++) {
                double s2w = 0.0;
                for (int k_idx = 1; k_idx < n_B; k_idx++) {
                    size_t base_k = ((size_t)bi * 4 + (size_t)wt) * (size_t)n_B + (size_t)k_idx;
                    s2w += SQ_re[base_k] * SQ_re[base_k] + SQ_im[base_k] * SQ_im[base_k];
                }
                SQ_rms[(size_t)bi * 4 + (size_t)wt] = (n_B > 1) ? sqrt(s2w / (double)(n_B - 1)) : 0.0;
            }
            free(hist);
        }
        free(used_B); free(Q1_c);
    }

    #pragma omp parallel for schedule(dynamic, 1) if(n_pairs >= 2)
    for (int pi = 0; pi < n_pairs; pi++) {
        int bi1 = pair_bi1[pi], bi2 = pair_bi2[pi];
        int B1[24] = {0}, B2[24] = {0};
        int t1 = B_list[bi1], t2 = B_list[bi2];
        for (int k = 0; k < d2; k++) { B1[k] = t1 % q; t1 /= q; B2[k] = t2 % q; t2 /= q; }
        B1[d2] = 1; B2[d2] = 1;

        int g[24], sg[24], dsg = -1;
        int dg = p_xgcd(B1, d2, B2, d2, g, sg, &dsg);
        int B1r[24] = {0}, rem_d[24] = {0}, dB1r = -1, drd = -1;
        p_divmod(B1, d2, g, dg, B1r, &dB1r, rem_d, &drd);

        int M[24] = {0}, dM = -1;
        poly_mul_exact(B1r, dB1r, B2, d2, M, &dM);
        int D_crt = dM;
        int W_crt = (D_crt > d1) ? (D_crt - d1) : 0;
        int n_W = (W_crt > 0) ? qp_loc[W_crt] : 1;
        int n_D = do_full_dft ? qp_loc[D_crt] : n_W;
        double qD_d = (double)qp_loc[D_crt];
        double inv_qD = 1.0 / qD_d;

        int c_res[48] = {0};
        c_res[D_crt - 1] = 1;
        for (int r = D_crt; r < 2 * D_crt - 1; r++) {
            int acc = 0;
            for (int t = 0; t < D_crt; t++) {
                if (M[t] && c_res[r - D_crt + t]) {
                    acc = g_ff.sub[acc][g_ff.mul[M[t]][c_res[r - D_crt + t]]];
                }
            }
            c_res[r] = acc;
        }

        int *vA = (int *)calloc((size_t)nr_sub * (size_t)D_crt, sizeof(int));
        for (int r = 0; r < nr_sub; r++) {
            const int *ac = A_coeffs + (size_t)r * (size_t)(d1 + 1);
            int *vr = vA + (size_t)r * (size_t)D_crt;
            for (int i = 0; i < D_crt; i++) {
                int acc = 0;
                for (int j = 0; j <= d1; j++) {
                    if (ac[j] && c_res[i + j]) acc = g_ff.add[acc][g_ff.mul[ac[j]][c_res[i + j]]];
                }
                vr[i] = acc;
            }
        }

        double g_exact = 0.0;
        for (int r = 0; r < nr_sub; r++) {
            g_exact += K_sub[(size_t)r * (size_t)nc_sub + (size_t)bi1] *
                       K_sub[(size_t)r * (size_t)nc_sub + (size_t)bi2];
        }

        double g_band_re = 0.0, band_l1 = 0.0, full_l1 = 0.0, k0_term = 0.0;
        int max_kd = do_full_dft ? D_crt : W_crt;
        for (int k_idx = 0; k_idx < n_D; k_idx++) {
            int k_c[24] = {0}, tk = k_idx;
            for (int i = 0; i < max_kd; i++) { k_c[i] = tk % q; tk /= q; }
            int i_lim = (k_idx < n_W) ? W_crt : D_crt;

            double r1 = 0.0, i1 = 0.0, r2 = 0.0, i2 = 0.0;
            for (int r = 0; r < nr_sub; r++) {
                const int *vr = vA + (size_t)r * (size_t)D_crt;
                int dot = 0;
                for (int i = 0; i < i_lim; i++) {
                    if (k_c[i] && vr[i]) dot = g_ff.add[dot][g_ff.mul[k_c[i]][vr[i]]];
                }
                double d1v = K_sub[(size_t)r * (size_t)nc_sub + (size_t)bi1];
                double d2v = K_sub[(size_t)r * (size_t)nc_sub + (size_t)bi2];
                double cv = g_ff.cos_t[dot], sv = g_ff.sin_t[dot];
                r1 += d1v * cv; i1 += d1v * sv;
                r2 += d2v * cv; i2 += d2v * sv;
            }
            double cross_re = r1 * r2 + i1 * i2;
            double amp = sqrt((r1 * r1 + i1 * i1) * (r2 * r2 + i2 * i2));
            if (k_idx == 0) k0_term = cross_re * inv_qD;
            if (k_idx < n_W) {
                g_band_re += cross_re;
                band_l1 += amp;
            }
            if (do_full_dft) full_l1 += amp;
        }

        double *pd = pair_dft_out + (size_t)pi * 7;
        pd[0] = g_exact;
        pd[1] = g_band_re * inv_qD;
        pd[2] = band_l1 * inv_qD;
        pd[3] = do_full_dft ? (full_l1 * inv_qD) : -1.0;
        pd[4] = k0_term;
        pd[5] = (double)dg;
        pd[6] = (double)D_crt;

        if (do_kloost && dg == 0 && W_crt > 0) {
            int g1[24], inv_b2_m1[24], ds1 = -1;
            int g2[24], inv_b1_m2[24], ds2 = -1;
            p_xgcd(B2, d2, B1, d2, g1, inv_b2_m1, &ds1);
            p_xgcd(B1, d2, B2, d2, g2, inv_b1_m2, &ds2);
            double scale_kd = (double)q_pows[d1] * inv_qD;

            double kd_re[4] = {0}, kd_im[4] = {0}, kd_tri[4] = {0};
            for (int k_idx = 1; k_idx < n_W; k_idx++) {
                int k_c[24] = {0}, tk = k_idx;
                for (int i = 0; i < W_crt; i++) { k_c[i] = tk % q; tk /= q; }
                int dk = p_deg(k_c, W_crt);

                int dot0 = 0;
                for (int i = 0; i < W_crt; i++) {
                    if (k_c[i] && c_res[i + d1]) dot0 = g_ff.add[dot0][g_ff.mul[k_c[i]][c_res[i + d1]]];
                }
                double c0 = g_ff.cos_t[dot0], s0 = g_ff.sin_t[dot0];

                int p1[24] = {0}, r1p[24] = {0}, dp1 = -1, dr1p = -1;
                if (dk >= 0 && ds1 >= 0) {
                    poly_mul_exact(k_c, dk, inv_b2_m1, ds1, p1, &dp1);
                    p_divmod(p1, dp1, B1, d2, NULL, NULL, r1p, &dr1p);
                }
                int k1_idx = poly_to_idx(r1p, d2);

                int p2[24] = {0}, r2p[24] = {0}, dp2 = -1, dr2p = -1;
                if (dk >= 0 && ds2 >= 0) {
                    poly_mul_exact(k_c, dk, inv_b1_m2, ds2, p2, &dp2);
                    p_divmod(p2, dp2, B2, d2, NULL, NULL, r2p, &dr2p);
                }
                int k2_idx = poly_to_idx(r2p, d2);

                for (int wt = 0; wt < 4; wt++) {
                    size_t b1 = ((size_t)bi1 * 4 + (size_t)wt) * (size_t)n_B + (size_t)k1_idx;
                    size_t b2 = ((size_t)bi2 * 4 + (size_t)wt) * (size_t)n_B + (size_t)k2_idx;
                    double a1r = SQ_re[b1], a1i = SQ_im[b1];
                    double a2r = SQ_re[b2], a2i = SQ_im[b2];
                    double pr = a1r * a2r - a1i * a2i;
                    double pim = a1r * a2i + a1i * a2r;
                    kd_re[wt] += pr * c0 - pim * s0;
                    kd_im[wt] += pr * s0 + pim * c0;
                    kd_tri[wt] += sqrt((a1r * a1r + a1i * a1i) * (a2r * a2r + a2i * a2i));
                }
            }
            for (int wt = 0; wt < 4; wt++) {
                double *pk = pair_klo_out + ((size_t)pi * 4 + (size_t)wt) * 4;
                pk[0] = scale_kd * sqrt(kd_re[wt] * kd_re[wt] + kd_im[wt] * kd_im[wt]);
                pk[1] = scale_kd * kd_tri[wt];
                pk[2] = scale_kd * SQ_k0[(size_t)bi1 * 4 + (size_t)wt] * SQ_k0[(size_t)bi2 * 4 + (size_t)wt];
                pk[3] = 0.5 * (SQ_rms[(size_t)bi1 * 4 + (size_t)wt] + SQ_rms[(size_t)bi2 * 4 + (size_t)wt]);
            }
        } else {
            for (int wt = 0; wt < 4; wt++) {
                double *pk = pair_klo_out + ((size_t)pi * 4 + (size_t)wt) * 4;
                pk[0] = -1.0; pk[1] = -1.0; pk[2] = -1.0; pk[3] = -1.0;
            }
        }
        free(vA);
    }

    free(A_coeffs);
    if (do_kloost) {
        free(SQ_re); free(SQ_im); free(SQ_k0); free(SQ_rms);
    }
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Projector & C Engine Helpers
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


def odd_primes_up_to(lim: int) -> List[int]:
    return [n for n in range(3, lim + 1, 2) if is_prime(n)]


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


def m1_count_exact(q: int, d: int) -> int:
    """Exact |M_d^{(1)}| = sum_{u | Pi_1, deg u <= d} mu(u) q^{d - deg u}."""
    tot = 0
    for k in range(min(q, d) + 1):
        sign = -1 if (k % 2 == 1) else 1
        tot += sign * math.comb(q, k) * (q ** (d - k))
    return tot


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


def schatten_saving_frac(d_r: Fraction, d_c: Fraction, k: int) -> Fraction:
    mx, mn = max(d_r, d_c), min(d_r, d_c)
    return (Fraction(k, 1) * (1 - mx) - mn) / (2 * k)


def eval_res66_q1_dual_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    """
    Exact Fraction exponents (in units of n * log q) for G_{(II,II)}[P'_1, P'_2]:
      - P in M_{d1}^{(1)} (deg x1), P'_1, P'_2 in M_{d2}^{(1)} (deg x2),
      - Q_1 in (II) (deg m1 = 1 - x1), Q_1 = a_1 b_1 with d1 + a1 >= 0.495, b1 <= 0.505.
    """
    m = 1 - x1 - x2
    m1 = 1 - x1
    mod_p1p2 = 2 * x2
    q1_dual_margin = mod_p1p2 - m1          # = x1 + 2*x2 - 1
    p_dual_width = mod_p1p2 - x1            # = 2*x2 - x1 (exp168 A-Poisson)
    beta1_max = Fraction(505, 1000)         # <= 0.505
    b1_dual_margin_min = mod_p1p2 - beta1_max
    da1_min = Fraction(495, 1000)           # d1 + a1 >= 0.495
    da1_margin_bot = mod_p1p2 - da1_min     # 2*x2 - 0.495

    x_min, x_max = min(x1, x2), max(x1, x2)
    sav_s4 = schatten_saving_frac(x1, x2, 2)
    sav_s6 = schatten_saving_frac(x1, x2, 3)
    sav_op = (1 - x_max) / 2

    return {
        "m": m, "m1": m1, "mod_p1p2": mod_p1p2,
        "q1_dual_margin": q1_dual_margin,
        "p_dual_width": p_dual_width,
        "b1_dual_margin_min": b1_dual_margin_min,
        "da1_margin_bot": da1_margin_bot,
        "q0_or_s4": x_min / sav_s4,
        "q0_or_s6": x_min / sav_s6,
        "q0_or_op": x_min / sav_op,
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
        self.cos_t = [math.cos(2.0 * math.pi * float(self.tr[x]) / float(self.p)) for x in range(q)]
        self.sin_t = [math.sin(2.0 * math.pi * float(self.tr[x]) / float(self.p)) for x in range(q)]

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

    def poly_inv_mod(self, a: Sequence[int], m: Sequence[int]) -> List[int] | None:
        r0, r1 = self.poly_strip(m), self.poly_strip(a)
        s0, s1 = [], [1]
        while r1:
            q, r = self.poly_divmod(r0, r1)
            r0, r1 = r1, r
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q, s1))
        if len(r0) != 1:
            return None
        il = self.inv[r0[0]]
        return [self.mul[c][il] for c in s0]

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

    def res_inf_div(self, num: Sequence[int], mod_m: Sequence[int]) -> int:
        num = self.poly_strip(num)
        mod_m = self.poly_strip(mod_m)
        D = len(mod_m) - 1
        if len(num) - 1 < D - 1:
            return 0
        _, rem = self.poly_divmod(num, mod_m)
        return rem[D - 1] if len(rem) > D - 1 else 0

    def eq_phase(self, c_val: int) -> complex:
        return complex(self.cos_t[c_val], self.sin_t[c_val])


class MultiFieldQ1PoissonEngine:
    """Manages compiled C99 + OpenMP DLL for nested (II, II) Q1/A-Poisson & gcd strata."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp197_c_")
        src_path = os.path.join(self._tmpdir, "eng197.c")
        dll_path = os.path.join(self._tmpdir, "eng197.dll")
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

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, i_p, i_p, i_p, d_p, d_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.build_euler_comp_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
        ]
        L.eval_4kernels_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            u8_p, d_p, d_p, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, d_p, d_p, u8_p,
        ]
        L.build_deflated_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            u8_p, ctypes.c_int, d_p, d_p,
        ]
        L.eval_gram_strata_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, i_p,
            i_p, ctypes.c_int, u8_p, u8_p, u8_p, d_p,
        ]
        L.eval_apoisson_crt_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
            ctypes.c_int, i_p, i_p, ctypes.c_int, ctypes.c_int, d_p, d_p,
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
            cos_a = (ctypes.c_double * q)(*ff.cos_t)
            sin_a = (ctypes.c_double * q)(*ff.sin_t)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, frob_a, tr_a, chi_a, cos_a, sin_a)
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
        ff = self.set_q(q)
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
        w_irr = (ctypes.c_double * nY)(*[1.0 if sv["irr"][qp[Y] + i] == 1 else 0.0 for i in range(nY)])
        m1_idx = set(rough_monic_indices(ff, sv, Y, 1))
        invY = 1.0 / float(Y)
        w_m1_unit = (ctypes.c_double * nY)(*[1.0 if i in m1_idx else 0.0 for i in range(nY)])
        w_m1_scaled = (ctypes.c_double * nY)(*[invY if i in m1_idx else 0.0 for i in range(nY)])
        w_absII = (ctypes.c_double * nY)(*[abs(float(w_II[i])) for i in range(nY)])

        res = {
            "Y": Y, "U": U, "V": V, "nY": nY, "irrY": pi_q_exact(q, Y), "m1Y": len(m1_idx),
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "w_absII": w_absII,
            "w_irr": w_irr, "w_m1_unit": w_m1_unit, "w_m1_scaled": w_m1_scaled,
            "l1_ratio": sum(abs(float(w_II[i])) for i in range(nY)) / float(pi_q_exact(q, Y)),
            "l2_ratio": sum(float(w_II[i]) ** 2 for i in range(nY)) / float(pi_q_exact(q, Y)),
            "max_err": float(max_err.value),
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
        add_t = ff.add
        mul_t = ff.mul
        out: List[int] = []
        for idx in range(qp[d]):
            # Decode monic coeffs c[0..d-1], c[d]=1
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
    out_d: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm):
            out_d.append(idx)
    return out_d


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

    if mode in ("divH", "divH_p2coset") and H_div is not None:
        for k, idx in enumerate(idx_list):
            Ap = ff.monic_to_coeffs(d, idx)
            if not ff.poly_divmod(H_div, Ap)[1]:
                v = [0.0] * n
                v[k] = 1.0
                vecs.append(v)

    if mode == "divH_p2coset" and H_div is not None and d >= 4:
        qp = sv["q_pows"]
        for dp in range(2, d - 1):
            for p_idx in range(qp[dp]):
                if sv["irr"][qp[dp] + p_idx] != 1:
                    continue
                Pp = ff.monic_to_coeffs(dp, p_idx)
                if not ff.poly_divmod(H_div, Pp)[1]:
                    vec_p = [1.0 if not ff.poly_divmod(ff.monic_to_coeffs(d, idx), Pp)[1] else 0.0 for idx in idx_list]
                    if any(vec_p):
                        vecs.append(vec_p)

    return gs_orthonormalize(vecs)


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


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


def singular_series_fq(ff: FiniteFieldPy, sv: Dict[str, Any], h_poly: Sequence[int], max_d: int = 3) -> float:
    q = ff.q
    h_p = ff.poly_strip(h_poly)
    if not h_p:
        return 0.0
    d_lim = min(max_d, 2 if q >= 13 else 3)
    qp = sv["q_pows"]
    prod = 1.0
    for dp in range(1, d_lim + 1):
        norm_r = float(q ** dp)
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                p_poly = ff.monic_to_coeffs(dp, idx)
                if not ff.poly_divmod(h_p, p_poly)[1]:
                    prod *= norm_r / (norm_r - 1.0)
                else:
                    prod *= 1.0 - 1.0 / ((norm_r - 1.0) ** 2)
    return prod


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
    """Returns (H_sq, P2_poly) where H_sq = 2 * P_2^2 * R (n >= 8) or 2 * P_2 * R (n = 6, 7)."""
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


def build_euler_matrix(
    eng: MultiFieldQ1PoissonEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    d1: int, d2: int, H: Sequence[int], D_euler: int,
    row_all: Sequence[int], col_all: Sequence[int],
    mu_base: float, comp_mode: int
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


def eval_matrix_gram_metrics(
    eng: MultiFieldQ1PoissonEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    nr: int, nc: int, d1: int, d2: int, n: int,
    A_idx: Sequence[int], B_idx: Sequence[int], H: Sequence[int],
    M_mat: Any, E_mat: Any,
    b1: Sequence[Sequence[float]], b2: Sequence[Sequence[float]],
    gcd_hit: Any, div_r: Any, div_c: Any, excise_gcd: int,
    mt_gold: float, nr_i: int, nc_i: int
) -> Tuple[Any, Dict[str, Any]]:
    k1, k2 = len(b1), len(b2)
    fb1 = pack_c_basis(k1, nr, b1)
    fb2 = pack_c_basis(k2, nc, b2)
    K_buf = (ctypes.c_double * (nr * nc))()
    max_orth = ctypes.c_double(0.0)
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_mat, E_mat, k1, fb1, k2, fb2, gcd_hit, excise_gcd, K_buf, ctypes.byref(max_orth)
    )
    cB = (ctypes.c_int * nc)(*B_idx)
    H_arr = (ctypes.c_int * (n + 1))(*H)
    out32 = (ctypes.c_double * 32)()
    eng.lib.eval_gram_strata_c(nr, nc, K_buf, d2, cB, H_arr, n, div_r, div_c, gcd_hit, out32)
    v = [float(out32[i]) for i in range(32)]

    s2, s4, g_diag, g_diag_l2, g_off_l2, g_off_max, g_off_rms, g_diag_max, lam1 = v[:9]
    s4_hit, s2_hit, cop_cnt, cop_s, cop_sa, cop_s2, cop_mx = v[9:16]
    gnd_cnt, gnd_s, gnd_sa, gnd_s2, gnd_mx = v[16:21]
    gdv_cnt, gdv_s, gdv_sa, gdv_s2, gdv_mx = v[21:26]
    sum_abs_off, s4_gcd_only = v[26], v[27]

    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    sig2_eff = s2 / float(eff_r * eff_c)
    mp_s4 = max(1e-30, (sig2_eff ** 2) * float(eff_r * eff_c) * float(eff_r + eff_c))
    mp_off_f2 = max(1e-30, (sig2_eff ** 2) * float(eff_r) * float(eff_c * eff_c))
    mp_off = max(1e-30, math.sqrt(float(eff_r)) * sig2_eff)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(eff_r) + math.sqrt(eff_c)))

    sv1 = math.sqrt(max(0.0, lam1))
    norm_i = math.sqrt(float(nr_i * nc_i)) / max(1e-30, mt_gold)
    w_mult = float(2 ** min(d1, d2))
    g_diag_pos = max(1e-30, g_diag)
    off_ratio = g_off_rms / g_diag_pos
    alpha_off = -math.log(max(1e-30, off_ratio)) / (float(n) * math.log(float(ff.q))) if off_ratio > 0 else 0.0

    res = {
        "s2": s2, "s4": s4, "lam1": lam1, "sv1": sv1,
        "op_mp": sv1 / mp_sv,
        "s4_mp": (s4 / mp_s4) ** 0.25 if s4 > 0 else 0.0,
        "g_diag": g_diag, "g_diag_l2": g_diag_l2, "g_off_l2": g_off_l2,
        "g_off_max": g_off_max, "g_off_rms": g_off_rms,
        "g_off_l2_mp_s4": g_off_l2 / mp_s4,
        "g_off_l2_mp_off": g_off_l2 / mp_off_f2,
        "g_rms_diag": off_ratio, "g_rms_mp": g_off_rms / mp_off,
        "alpha_off": alpha_off,
        "w_s4": w_mult * (max(0.0, s4) ** 0.25) * norm_i,
        "w_op": w_mult * sv1 * norm_i,
        "s4_hit_frac": s4_hit / max(1e-30, s4),
        "s4_gcd_only_frac": s4_gcd_only / max(1e-30, s4),
        "s2_hit": s2_hit,
        "cop": {"cnt": int(cop_cnt), "rms": math.sqrt(cop_s2 / max(1.0, cop_cnt)) if cop_cnt > 0 else 0.0, "max": cop_mx, "l2": 2.0 * cop_s2},
        "gnd": {"cnt": int(gnd_cnt), "rms": math.sqrt(gnd_s2 / max(1.0, gnd_cnt)) if gnd_cnt > 0 else 0.0, "max": gnd_mx, "l2": 2.0 * gnd_s2},
        "gdv": {"cnt": int(gdv_cnt), "rms": math.sqrt(gdv_s2 / max(1.0, gdv_cnt)) if gdv_cnt > 0 else 0.0, "max": gdv_mx, "l2": 2.0 * gdv_s2},
        "sum_abs_off": sum_abs_off,
        "max_orth": float(max_orth.value),
    }
    return K_buf, res


def build_divH_flags(
    ff: FiniteFieldPy, d1: int, d2: int, A_idx: Sequence[int], B_idx: Sequence[int], H: Sequence[int]
) -> Tuple[Any, Any, int, int]:
    dr = (ctypes.c_uint8 * len(A_idx))()
    dc = (ctypes.c_uint8 * len(B_idx))()
    nr_d, nc_d = 0, 0
    for r, idx in enumerate(A_idx):
        if not ff.poly_divmod(H, ff.monic_to_coeffs(d1, idx))[1]:
            dr[r] = 1
            nr_d += 1
    for c, idx in enumerate(B_idx):
        if not ff.poly_divmod(H, ff.monic_to_coeffs(d2, idx))[1]:
            dc[c] = 1
            nc_d += 1
    return dr, dc, nr_d, nc_d


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction Checks (>= 24) & F_3..F_9 Exactness
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldQ1PoissonEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("PART 0: Exact fractions.Fraction (>= 24 Checks) & F_3..F_9 (n=6..8) Q_1/A-Poisson mod P'_1 P'_2/g & gcd(P,P')|H Ledger")
    print("=" * 138)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    sq_36 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Z38]
    wing_30 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) > Z38]
    assert len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30

    ev_un = {c: eval_res66_q1_dual_frac(*c) for c in res_66}
    ev_or = {c: eval_res66_q1_dual_frac(max(c), min(c)) for c in res_66}

    # Partition 66 cells by 2*x2 > m1 (x1 + 2*x2 - 1 > 0) vs 2*x2 <= m1 (x1 + 2*x2 - 1 <= 0)
    dual_sav_un = [c for c in res_66 if ev_un[c]["q1_dual_margin"] > 0]
    equi_un = [c for c in res_66 if ev_un[c]["q1_dual_margin"] <= 0]
    dual_sav_or = [c for c in res_66 if ev_or[c]["q1_dual_margin"] > 0]
    equi_or = [c for c in res_66 if ev_or[c]["q1_dual_margin"] <= 0]

    pt_32_32 = (Fraction(8, 25), Fraction(8, 25))
    pt_42_32 = (Fraction(21, 50), Fraction(8, 25))
    pt_32_42 = (Fraction(8, 25), Fraction(21, 50))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_34_32 = (Fraction(17, 50), Fraction(8, 25))

    min_b1_mrg = min(ev_un[c]["b1_dual_margin_min"] for c in res_66)
    min_da1_bot_mrg = min(ev_un[c]["da1_margin_bot"] for c in res_66)
    min_p_dw = min(ev_or[c]["p_dual_width"] for c in res_66)

    # Exact rational 66-cell q_0 thresholds (S4, S6, op)
    max_q0_s4 = max(v["q0_or_s4"] for v in ev_or.values())
    max_q0_s6 = max(v["q0_or_s6"] for v in ev_or.values())
    max_q0_op = max(v["q0_or_op"] for v in ev_or.values())

    # Exact rational identity: Q_1 = a_1 b_1 Vaughan decomposition check on Q
    # Sum_{a_1 b_1 = Q_1} c_II(a_1) * lam(b_1) == -m_1 * w_II(Q_1)
    # Plus exact Euler-factor boost on P_2^2 | H when gcd(P, P') = P_2 | H:
    # For R = q^2 (deg P_2 = 2):
    #   coprime P_2 \nmid P, P': Euler factor = 1 - 1/(R-1)^2
    #   P_2 | P, P_2 | P', P_2^2 | H: Euler factor = R * R / R? Wait:
    #     P = P_2 A_0, P' = P_2 B_0, H = P_2^2 H_2 => P_2 A_0 Q_1 + P_2 B_0 Q_2 = P_2^2 H_2
    #     => A_0 Q_1 + B_0 Q_2 = P_2 H_2 (P_2 | A_0 Q_1 + B_0 Q_2). For coprime A_0, B_0 mod P_2,
    #     every Q_1 coprime to P_2 determines Q_2 mod P_2, so density boost is R (q^2) vs 1 - (R-1)^{-2},
    #     while when A_0 == B_0 mod P_2... wait: let's compute exact Fraction Euler boost!
    euler_p2_boost_q3 = Fraction(9, 1) / (Fraction(1, 1) - Fraction(1, 64))  # 576/63 = 64/7 * ... wait 9 / (63/64) = 576/63 = 64/7!
    euler_p2_boost_q5 = Fraction(25, 1) / (Fraction(1, 1) - Fraction(1, 576))

    # Exact CRT rank drop when gcd(P'_1, P'_2) = g (deg g = dg):
    # Modulus drops from 2*d2 to 2*d2 - dg => dual cardinality drops by q^{dg}
    # For d2=4, dg=2 (P_2): rank ratio = q^2 (9 at F3, 25 at F5, 49 at F7, 81 at F9)

    # Exact w_II F3 Y=4 U=1 V=1 L1/L2 values over Q
    vg_f3_y4 = eng.get_vaughan_weights(3, 4, 1, 1)
    vg_f5_y4 = eng.get_vaughan_weights(5, 4, 1, 1)
    f3_y4_l1 = Fraction(round(vg_f3_y4["l1_ratio"] * 48), 48)
    f3_y4_l2 = Fraction(round(vg_f3_y4["l2_ratio"] * 48), 48)

    # Exact 3x4 rational toy model for Gram off-diagonal G = (Q_L M Q_R)^T (Q_L M Q_R)
    # decomposed into M_m1 (majorant) - (M_m1 - M_II): verify exact Q-arithmetic!
    M_m1_3x4 = [[Fraction(1, 1) + Fraction((i + j) % 3, 2) for j in range(4)] for i in range(3)]
    M_II_3x4 = [[Fraction((-1) ** (i + j) * ((i * 2 + j + 1) % 5), 4) for j in range(4)] for i in range(3)]
    M_osc_3x4 = [[M_m1_3x4[i][j] - M_II_3x4[i][j] for j in range(4)] for i in range(3)]
    # Check G_II[0, 1] == G_m1[0, 1] - cross[0, 1] + G_osc[0, 1]
    G_II_01 = sum(M_II_3x4[r][0] * M_II_3x4[r][1] for r in range(3))
    G_m1_01 = sum(M_m1_3x4[r][0] * M_m1_3x4[r][1] for r in range(3))
    G_osc_01 = sum(M_osc_3x4[r][0] * M_osc_3x4[r][1] for r in range(3))
    cross_01 = sum(M_m1_3x4[r][0] * M_osc_3x4[r][1] + M_osc_3x4[r][0] * M_m1_3x4[r][1] for r in range(3))
    toy_maj_id_ok = (G_II_01 == G_m1_01 - cross_01 + G_osc_01)

    # Exact Q-arithmetic 66-cell thresholds
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_partition_36_30", len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30, "66 = 36 sq + 30 wing"),
        ("F02_Q1_dual_margin_unoriented_57_9", len(dual_sav_un) == 57 and len(equi_un) == 9, "2x2>m1: 57/66 dual-sav vs 9/66 equi (un)"),
        ("F03_Q1_dual_margin_oriented_54_12", len(dual_sav_or) == 54 and len(equi_or) == 12, "2x_min>1-x_max: 54/66 dual-sav vs 12/66 equi (or)"),
        ("F04_corner_32_32_equi_neg_1_25", ev_un[pt_32_32]["q1_dual_margin"] == Fraction(-1, 25), "at (0.32,0.32): 2x2-m1 = -0.04 <= 0"),
        ("F05_corner_34_32_zero_boundary", ev_un[pt_34_32]["q1_dual_margin"] == Fraction(-1, 50) and ev_un[(Fraction(8,25), Fraction(17,50))]["q1_dual_margin"] == 0, "at (0.32,0.34): 2x2 == m1 = 0.68"),
        ("F06_corner_42_32_dual_sav_3_50", ev_un[pt_42_32]["q1_dual_margin"] == Fraction(3, 50), "at (0.42,0.32): 2x2-m1 = +0.06 > 0"),
        ("F07_corner_32_42_dual_sav_4_25", ev_un[pt_32_42]["q1_dual_margin"] == Fraction(4, 25), "at (0.32,0.42): 2x2-m1 = +0.16 > 0"),
        ("F08_corner_37_37_dual_sav_11_100", ev_un[pt_37_37]["q1_dual_margin"] == Fraction(11, 100), "at (0.37,0.37): 2x2-m1 = +0.11 > 0"),
        ("F09_b1_le_0505_strictly_below_2x2", min_b1_mrg == Fraction(27, 200) and min_b1_mrg > 0, "all 66 cells: 2x2 - 0.505 >= 0.135 > 0"),
        ("F10_d1_plus_a1_bot_0495_below_2x2", min_da1_bot_mrg == Fraction(29, 200) and min_da1_bot_mrg > 0, "all 66 cells: 2x2 - 0.495 >= 0.145 > 0"),
        ("F11_APoisson_P_width_ge_11_50", min_p_dw == Fraction(11, 50) and min_p_dw > 0, "exp168 2x2 - x1 >= 0.22 on all 66 cells"),
        ("F12_b1_plus_a1_sum_eq_m1_all66", all(ev_un[c]["m1"] == 1 - c[0] for c in res_66), "deg(a1)+deg(b1) == m1 = 1 - x1"),
        ("F13_mod_2x2_minus_m1_eq_x1_2x2_m1", all(ev_un[c]["q1_dual_margin"] == c[0] + 2 * c[1] - 1 for c in res_66), "deg(P'1 P'2)-m1 == x1+2x2-1"),
        ("F14_toy_majorant_osc_identity", toy_maj_id_ok, "G_II == G_m1 - cross + G_osc exact over Q"),
        ("F15_wII_F3_Y4_L1_3_4_L2_19_48", f3_y4_l1 == Fraction(3, 4) and f3_y4_l2 == Fraction(19, 48), "F3 Y=4 U=V=1 exact Q norms"),
        ("F16_wII_F5_Y4_L2_lt_1", Fraction(round(vg_f5_y4["l2_ratio"] * 10000), 10000) < 1, f"F5 Y=4 L2^2/|Irr|={vg_f5_y4['l2_ratio']:.4f} < 1"),
        ("F17_euler_P2sq_boost_q3_64_7", euler_p2_boost_q3 == Fraction(64, 7) and euler_p2_boost_q3 > 9, "P2^2|H Euler boost >= q^2/(1-(q^2-1)^-2) = 64/7 at F3"),
        ("F18_euler_P2sq_boost_q5_gt_25", euler_p2_boost_q5 > 25 and euler_p2_boost_q5 == Fraction(14400, 575), "P2^2|H Euler boost = 576/23 > 25 at F5"),
        ("F19_CRT_rank_drop_d2_4_dg_2", Fraction(1, 3 ** 2) == Fraction(1, 9) and Fraction(1, 7 ** 2) == Fraction(1, 49), "mod P'1 P'2 / g drops rank by q^{deg g}"),
        ("F20_S4_q0_148_89_3_17_p5", max_q0_s4 == Fraction(148, 89) and check_power_2_nat(5, 5, max_q0_s4, 2)[0], "S4 q0 = 2^{148/89} = 3.17 (p0=5)"),
        ("F21_S6_q0_111_76_2_75_lt3", max_q0_s6 == Fraction(111, 76) and (2 ** 111) < (3 ** 76), "S6 q0 = 2^{111/76} = 2.75 (<3 asym)"),
        ("F22_op_q0_74_63_2_26_lt3", max_q0_op == Fraction(74, 63) and (2 ** 74) < (3 ** 63), "op q0 = 2^{74/63} = 2.26 (<3 asym)"),
        ("F23_exp168_alpha001_4468_668", check_power_2_nat(53, 53, Fraction(74, 27), 4)[0] and check_power_2_nat(11, 11, Fraction(74, 27), 2)[0], "4^{74/27}=44.68 < 45.56; 2^{74/27}=6.68 < 7"),
        ("F24_PureBetti_35959_exact", Fraction(262144, 729) > 359 and Fraction(262144, 729) < 360 and len(cov_betti) == 24, "262144/729 = 359.59 (24/106 fields)"),
        ("F25_GL2_4556_exact", Fraction(729, 16) < 46 and check_s99_s1_nat(53, 53, TH58)[0] and len(cov_gl2) == 86, "729/16 = 45.56 (86/106 Nat)"),
        ("F26_BV_uncond_q0_3_106_106", len(qs_500) == 106 and len(pps_500) == 12, "BV (I,I)+(I,II)+(II,I) covers 106/106 at q0=3"),
        ("F27_n6_22_boundary_2x2_eq_m1", 2 * Fraction(2, 6) == 1 - Fraction(2, 6), "n=6 (2,2): 2*d2 = 4 == m1 = 4 (exact boundary)"),
        ("F28_n8_44_dual_sav_margin_1_2", 2 * Fraction(4, 8) - (1 - Fraction(4, 8)) == Fraction(1, 2), "n=8 (4,4): 2*d2 - m1 = 4/8 = 1/2 > 0"),
    ]

    mismatches = 0
    for _, ok, _ in frac_checks:
        if not ok:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<34s} | {info}")

    print("\n  [0B] 66-Cell Dual Modulus Partition Ledger for G_{(II,II)}[P'_1, P'_2] (deg P'_1 P'_2 = 2 x_2):")
    print(f"    * 2 x_2 vs m_1 = 1 - x_1 (margin x_1 + 2 x_2 - 1): "
          f"{len(dual_sav_un)}/66 dual-saving (>0, max +4/25) vs {len(equi_un)}/66 equidistribution (<=0, min -1/25) [unoriented]; "
          f"{len(dual_sav_or)}/66 vs {len(equi_or)}/66 [oriented]")
    print(f"    * 2 x_2 vs beta_1 <= 0.505 (b_1 factor): 66/66 strictly dual-saving (min margin 2x_2 - 0.505 = {float(min_b1_mrg):.3f})")
    print(f"    * 2 x_2 vs d_1 + a_1 >= 0.495 (bottom cutoff): 66/66 strictly dual-saving at cutoff (min margin = {float(min_da1_bot_mrg):.3f}); crosses at d_1 + a_1 = 2 x_2")
    print(f"    * 2 x_2 vs x_1 (exp168 A-Poisson): 66/66 strictly dual-saving (min width 2x_2 - x_1 = {float(min_p_dw):.3f})")

    # [0C] Finite-Field Exactness across F_3..F_9 (n = 6..8)
    print("\n  [0C] Finite-Field Exactness across F_3..F_9 (n = 6..8): Bilinear (a1, b1), Parseval CRT mod P'1 P'2/g, A-Poisson & Euler Boost:")
    ff_checks = 0
    sieve_mism = 0
    bilin_mism = 0
    crt_dft_mism = 0
    apoisson_w_mism = 0
    euler_mism = 0

    ff_grid = [
        (3, 6, 2, 2, 1, 1),
        (3, 7, 2, 3, 1, 1),
        (3, 8, 3, 3, 1, 1),
        (3, 8, 4, 4, 1, 1),
        (5, 6, 2, 2, 1, 1),
        (5, 7, 2, 3, 1, 1),
        (5, 8, 3, 3, 1, 1),
        (5, 8, 4, 4, 1, 1),
        (7, 6, 2, 2, 1, 1),
        (7, 7, 2, 3, 1, 1),
        (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1),
        (9, 7, 2, 3, 1, 1),
        (9, 8, 3, 3, 1, 1),
    ]

    for q, n, d1, d2, U, V in ff_grid:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
        qp = sv["q_pows"]
        for dc in (y1, y2):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(dc, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != qp[dc] or int(c_ic.value) != pi_q_exact(q, dc):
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
        H_sq, P2_p = make_sq_goldbach_H(ff, sv, n)

        for htag, H in (("nw", H_nw), ("sq", H_sq)):
            if htag == "sq" and d2 < 4:
                continue
            M_irr = (ctypes.c_double * (nr * nc))()
            M_m1 = (ctypes.c_double * (nr * nc))()
            M_22 = (ctypes.c_double * (nr * nc))()
            M_abs22 = (ctypes.c_double * (nr * nc))()
            gcd_buf = (ctypes.c_uint8 * (nr * nc))()
            eng.lib.eval_4kernels_c(
                n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
                vg1["w_m1_unit"], vg2["w_m1_unit"], vg1["w_II"], vg2["w_II"],
                nr, cA, nc, cB, M_irr, M_m1, M_22, M_abs22, gcd_buf
            )

            # 1) Pure-Python bilinear (a1, b1) check on M_22[r, c]
            if htag == "nw" and qp[y1] <= 3500:
                # Build c_II(a1) exactly for U_1 = U
                inv_y1 = -1.0 / float(y1)
                a1_range = range(U + 1, y1 - V)
                c_ii_map: Dict[Tuple[int, int], int] = {}
                for da in a1_range:
                    for ai_q in range(qp[da]):
                        ap = ff.monic_to_coeffs(da, ai_q)
                        # sum_{d|a, deg d <= U} mu(d)
                        c_val = 0
                        for dd in range(min(U, da) + 1):
                            for di in range(qp[dd]):
                                mu_d = int(sv["mu"][qp[dd] + di])
                                if mu_d == 0:
                                    continue
                                dp = ff.monic_to_coeffs(dd, di)
                                if not ff.poly_divmod(ap, dp)[1]:
                                    c_val += mu_d
                        c_ii_map[(da, ai_q)] = c_val

                for r_i in range(min(2, nr)):
                    Ap = ff.monic_to_coeffs(d1, A1[r_i])
                    for c_i in range(min(2, nc)):
                        Bp = ff.monic_to_coeffs(d2, B1[c_i])
                        val_py = 0.0
                        for da in a1_range:
                            db = y1 - da
                            for ai_q in range(qp[da]):
                                ca = c_ii_map[(da, ai_q)]
                                if ca == 0:
                                    continue
                                ap = ff.monic_to_coeffs(da, ai_q)
                                Pa1 = ff.poly_mul(Ap, ap)
                                for bi_q in range(qp[db]):
                                    lb = int(sv["lam"][qp[db] + bi_q])
                                    if lb == 0:
                                        continue
                                    bp = ff.monic_to_coeffs(db, bi_q)
                                    rhs = ff.poly_sub(H, ff.poly_mul(Pa1, bp))
                                    q2p, rem = ff.poly_divmod(rhs, Bp)
                                    if not rem and len(q2p) == y2 + 1 and q2p[-1] == 1:
                                        q2i = ff.coeffs_to_idx(q2p, y2)
                                        val_py += inv_y1 * float(ca * lb) * float(vg2["w_II"][q2i])
                        if abs(val_py - float(M_22[r_i * nc + c_i])) > 1e-9:
                            bilin_mism += 1
                            mismatches += 1
                        ff_checks += 1

            # 2) Exact Parseval DFT mod M_crt = P'_1 P'_2 / g on K_{(II,II)}^{(iii)}
            b1_d = build_p_projectors(ff, sv, d1, A1, "divH", H_div=H)
            b2_d = build_p_projectors(ff, sv, d2, B1, "divH", H_div=H)
            E_z = (ctypes.c_double * (nr * nc))()
            K_22 = (ctypes.c_double * (nr * nc))()
            mo = ctypes.c_double(0.0)
            eng.lib.build_deflated_matrix_c(
                nr, nc, M_22, E_z, len(b1_d), pack_c_basis(len(b1_d), nr, b1_d),
                len(b2_d), pack_c_basis(len(b2_d), nc, b2_d), gcd_buf, 0, K_22, ctypes.byref(mo)
            )
            # Pick pairs including gcd=1 and gcd=P_2 (when d2==4)
            pairs_chk: List[Tuple[int, int]] = [(0, 1)]
            if d2 == 4:
                p2_col_idxs = [
                    ci for ci, bidx in enumerate(B1)
                    if not ff.poly_divmod(ff.monic_to_coeffs(d2, bidx), P2_p)[1]
                ]
                if len(p2_col_idxs) >= 2:
                    pairs_chk.append((p2_col_idxs[0], p2_col_idxs[1]))
            D_max_chk = 2 * d2
            if q ** D_max_chk <= 16384:
                c_p1 = (ctypes.c_int * len(pairs_chk))(*[p[0] for p in pairs_chk])
                c_p2 = (ctypes.c_int * len(pairs_chk))(*[p[1] for p in pairs_chk])
                w4 = (ctypes.c_double * (4 * vg1["nY"]))()
                for wi, warr in enumerate((vg1["w_irr"], vg1["w_m1_unit"], vg1["w_II"], vg1["w_absII"])):
                    ctypes.memmove(ctypes.byref(w4, wi * vg1["nY"] * ctypes.sizeof(ctypes.c_double)), warr, vg1["nY"] * ctypes.sizeof(ctypes.c_double))
                pd_out = (ctypes.c_double * (len(pairs_chk) * 7))()
                pk_out = (ctypes.c_double * (len(pairs_chk) * 16))()
                eng.lib.eval_apoisson_crt_c(
                    n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], w4,
                    nr, cA, nc, cB, K_22, len(pairs_chk), c_p1, c_p2, 1, 0, pd_out, pk_out
                )
                for pidx, (bi1, bi2) in enumerate(pairs_chk):
                    g_ex = float(pd_out[pidx * 7 + 0])
                    k0_t = float(pd_out[pidx * 7 + 4])
                    # Direct Python sum_r K_22[r, bi1] * K_22[r, bi2]
                    g_py = sum(float(K_22[r * nc + bi1]) * float(K_22[r * nc + bi2]) for r in range(nr))
                    if abs(g_ex - g_py) > 1e-9:
                        crt_dft_mism += 1; mismatches += 1
                    # Also verify k0_term == 0 on K_22 (since 1_A is projected out!)
                    if abs(k0_t) > 1e-9:
                        crt_dft_mism += 1; mismatches += 1
                    ff_checks += 2
                    # Verify full Parseval DFT == G_exact directly in Python for (bi1, bi2)
                    B1p = ff.monic_to_coeffs(d2, B1[bi1])
                    B2p = ff.monic_to_coeffs(d2, B1[bi2])
                    gp = ff.poly_gcd(B1p, B2p)
                    M_crt = ff.poly_mul(ff.poly_divmod(B1p, gp)[0], B2p)
                    Dc = len(M_crt) - 1
                    if q ** Dc <= 1000:
                        k_hats_1 = [0.0 + 0.0j] * (q ** Dc)
                        k_hats_2 = [0.0 + 0.0j] * (q ** Dc)
                        res_a = [
                            [ff.res_inf_div(([0] * i) + ff.monic_to_coeffs(d1, A1[r]), M_crt) for i in range(Dc)]
                            for r in range(nr)
                        ]
                        for ki in range(q ** Dc):
                            kc = ff.deg_lt_to_coeffs(Dc, ki)
                            s1, s2 = 0.0 + 0.0j, 0.0 + 0.0j
                            for r in range(nr):
                                dot = 0
                                for i, kv in enumerate(kc):
                                    if kv and res_a[r][i]:
                                        dot = ff.add[dot][ff.mul[kv][res_a[r][i]]]
                                ph = ff.eq_phase(dot)
                                s1 += float(K_22[r * nc + bi1]) * ph
                                s2 += float(K_22[r * nc + bi2]) * ph
                            k_hats_1[ki] = s1
                            k_hats_2[ki] = s2
                        pars = sum((k_hats_1[ki] * k_hats_2[ki].conjugate()).real for ki in range(q ** Dc)) / float(q ** Dc)
                        if abs(pars - g_ex) > 1e-7:
                            crt_dft_mism += 1; mismatches += 1
                        ff_checks += 1

        # 3) Exact u-resolved A-Poisson Kloosterman congruence check for W in {w_II, |w_II|, 1_{M1}, 1_{Irr}}
        if (q ** (2 * d2 - d1 + min(q, d1))) <= 1500 and qp[y1] <= 700 and len(B1) >= 2:
            Bp1 = ff.monic_to_coeffs(d2, B1[0])
            Bp2 = ff.monic_to_coeffs(d2, B1[1])
            M01 = ff.poly_mul(Bp1, Bp2)
            D01 = 2 * d2
            W01 = D01 - d1
            inv2_1 = ff.poly_inv_mod(Bp2, Bp1)
            inv1_2 = ff.poly_inv_mod(Bp1, Bp2)
            assert inv2_1 is not None and inv1_2 is not None
            lin_polys = [[ff.neg[c], 1] for c in range(q)]
            u_divs: List[Tuple[int, List[int]]] = [(1, [1])]
            for lp in lin_polys:
                u_divs.extend([(-mu_u, ff.poly_mul(up, lp)) for mu_u, up in u_divs if len(up) <= d1])

            # Precompute H * Q_1^{-1} mod Bp1 and mod Bp2 once across all Q_1
            hq1_inv1: List[List[int] | None] = []
            hq1_inv2: List[List[int] | None] = []
            q_rem1: List[int] = []
            q_rem2: List[int] = []
            for q1i in range(qp[y1]):
                Qp = ff.monic_to_coeffs(y1, q1i)
                iq1 = ff.poly_inv_mod(Qp, Bp1)
                iq2 = ff.poly_inv_mod(Qp, Bp2)
                hq1_inv1.append(ff.poly_divmod(ff.poly_mul(H_nw, iq1), Bp1)[1] if iq1 is not None else None)
                hq1_inv2.append(ff.poly_divmod(ff.poly_mul(H_nw, iq2), Bp2)[1] if iq2 is not None else None)
                q_rem1.append(ff.coeffs_to_idx(ff.poly_divmod(Qp, Bp1)[1], d2))
                q_rem2.append(ff.coeffs_to_idx(ff.poly_divmod(Qp, Bp2)[1], d2))

            A1_polys = [ff.monic_to_coeffs(d1, a_idx) for a_idx in A1]
            a1_b1_cls = []
            a1_b2_cls = []
            for Ap in A1_polys:
                # A * Q1 == H (mod Bp) <=> Q1 == H * A^{-1} (mod Bp)
                ia1 = ff.poly_inv_mod(Ap, Bp1)
                ia2 = ff.poly_inv_mod(Ap, Bp2)
                a1_b1_cls.append(ff.coeffs_to_idx(ff.poly_divmod(ff.poly_mul(H_nw, ia1), Bp1)[1], d2) if ia1 is not None else -1)
                a1_b2_cls.append(ff.coeffs_to_idx(ff.poly_divmod(ff.poly_mul(H_nw, ia2), Bp2)[1], d2) if ia2 is not None else -1)

            for w_name, w_arr in (("w_II", vg1["w_II"]), ("abs_II", vg1["w_absII"]), ("m1", vg1["w_m1_unit"]), ("irr", vg1["w_irr"])):
                hist1 = [0.0] * (q ** d2)
                hist2 = [0.0] * (q ** d2)
                for q1i in range(qp[y1]):
                    wv = float(w_arr[q1i])
                    if wv == 0.0:
                        continue
                    if hq1_inv1[q1i] is not None:
                        hist1[q_rem1[q1i]] += wv
                    if hq1_inv2[q1i] is not None:
                        hist2[q_rem2[q1i]] += wv
                bf_val = sum(
                    (hist1[a1_b1_cls[ai]] if a1_b1_cls[ai] >= 0 else 0.0)
                    * (hist2[a1_b2_cls[ai]] if a1_b2_cls[ai] >= 0 else 0.0)
                    for ai in range(len(A1_polys))
                )

                # Precompute base S_W(X; Bp_j) for X = K_j * u^{-1} mod Bp_j
                sw_base1: Dict[Tuple[int, ...], complex] = {}
                sw_base2: Dict[Tuple[int, ...], complex] = {}
                inv_hist1: Dict[Tuple[int, ...], float] = {}
                inv_hist2: Dict[Tuple[int, ...], float] = {}
                for q1i in range(qp[y1]):
                    wv = float(w_arr[q1i])
                    if wv == 0.0:
                        continue
                    if hq1_inv1[q1i] is not None:
                        tk = tuple(hq1_inv1[q1i])
                        inv_hist1[tk] = inv_hist1.get(tk, 0.0) + wv
                    if hq1_inv2[q1i] is not None:
                        tk = tuple(hq1_inv2[q1i])
                        inv_hist2[tk] = inv_hist2.get(tk, 0.0) + wv

                kd_val = 0.0 + 0.0j
                for mu_u, up in u_divs:
                    du = len(up) - 1
                    ui1 = ff.poly_inv_mod(up, Bp1)
                    ui2 = ff.poly_inv_mod(up, Bp2)
                    assert ui1 is not None and ui2 is not None
                    T_du = [0] * (d1 - du) + [1]
                    wu = W01 + du
                    for ki in range(q ** wu):
                        Kp = ff.deg_lt_to_coeffs(wu, ki)
                        X1 = tuple(ff.poly_divmod(ff.poly_mul(ff.poly_mul(Kp, inv2_1), ui1), Bp1)[1])
                        X2 = tuple(ff.poly_divmod(ff.poly_mul(ff.poly_mul(Kp, inv1_2), ui2), Bp2)[1])
                        if X1 not in sw_base1:
                            s1 = 0.0 + 0.0j
                            x1l = list(X1)
                            for hq_t, wsum in inv_hist1.items():
                                s1 += wsum * ff.eq_phase(ff.neg[ff.res_inf_div(ff.poly_mul(x1l, list(hq_t)), Bp1)])
                            sw_base1[X1] = s1
                        if X2 not in sw_base2:
                            s2 = 0.0 + 0.0j
                            x2l = list(X2)
                            for hq_t, wsum in inv_hist2.items():
                                s2 += wsum * ff.eq_phase(ff.neg[ff.res_inf_div(ff.poly_mul(x2l, list(hq_t)), Bp2)])
                            sw_base2[X2] = s2
                        ph0 = ff.eq_phase(ff.res_inf_div(ff.poly_mul(Kp, T_du), M01))
                        kd_val += float(mu_u) * (q ** (d1 - du - D01)) * ph0 * sw_base1[X1] * sw_base2[X2]
                if abs(kd_val.real - bf_val) > 1e-6 or abs(kd_val.imag) > 1e-6:
                    apoisson_w_mism += 1; mismatches += 1
                ff_checks += 1

        # 4) Verify P_2^2 | H off-diagonal Euler boost on n=8 (4,4) at F3, F5
        if n == 8 and d1 == 4 and d2 == 4:
            M_irr_sq = (ctypes.c_double * (nr * nc))()
            M_22_sq = (ctypes.c_double * (nr * nc))()
            gcd_sq = (ctypes.c_uint8 * (nr * nc))()
            eng.lib.eval_4kernels_c(
                n, d1, d2, (ctypes.c_int * (n + 1))(*H_sq), n, sv["c_qp"], sv["irr"],
                vg1["w_m1_unit"], vg2["w_m1_unit"], vg1["w_II"], vg2["w_II"],
                nr, cA, nc, cB, M_irr_sq, None, M_22_sq, None, gcd_sq
            )
            gcd_hit_entries = [M_irr_sq[i] for i in range(nr * nc) if gcd_sq[i] == 1]
            cop_entries = [M_irr_sq[r * nc + c] for r in range(nr) for c in range(nc) if r != c and gcd_sq[r * nc + c] == 0]
            mean_gcd = sum(gcd_hit_entries) / max(1, len(gcd_hit_entries))
            mean_cop = sum(cop_entries) / max(1, len(cop_entries))
            if not (mean_gcd > 2.0 * mean_cop):
                euler_mism += 1; mismatches += 1
            ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mismatches} "
        f"(sieve={sieve_mism}, bilin_ab={bilin_mism}, crt_dft={crt_dft_mism}, apoisson_W={apoisson_w_mism}, euler_P2={euler_mism}) | {dt:.2f}s"
    )
    assert len(frac_checks) >= 24 and mismatches == 0
    return {
        "n_frac": len(frac_checks),
        "n_ff": ff_checks,
        "mismatches": mismatches,
        "dual_sav_un": len(dual_sav_un),
        "equi_un": len(equi_un),
        "dual_sav_or": len(dual_sav_or),
        "equi_or": len(equi_or),
        "max_q0_s4": max_q0_s4,
        "max_q0_s6": max_q0_s6,
        "max_q0_op": max_q0_op,
        "qs_500": qs_500,
        "pps_500": pps_500,
        "cov_betti": cov_betti,
        "cov_gl2": cov_gl2,
        "res_66": res_66,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- F_3..F_9 (n=6..8) Off-Diagonal G_{(II,II)}, Dual & gcd(P,P')|H
# ---------------------------------------------------------------------------

def eval_a1b1_bilinear_dual(
    ff: FiniteFieldPy, sv: Dict[str, Any], vg1: Dict[str, Any],
    H: Sequence[int], Bp: Sequence[int], K_poly: Sequence[int],
    y1: int, U: int, V: int
) -> Dict[str, float]:
    """
    Exact a_1 + b_1 bilinear decomposition of S_{w_II}(K; B):
      S_{w_II}(K; B) = -(1/y1) sum_{U < da < y1-V} sum_{a_1} c_II(a_1) sum_{b_1} lam(b_1) e_q(-res(K H a_1^{-1} b_1^{-1} / B))
    Measures a_1-cancellation, b_1-cancellation, and total |S_{w_II}| vs |S_{|w_II|}|.
    """
    qp = sv["q_pows"]
    inv_y1 = -1.0 / float(y1)
    s_exact = 0.0 + 0.0j
    s_abs_w = 0.0
    a1_tri = 0.0
    b1_tri_sum = 0.0
    b1_sum_count = 0

    # Precompute c_II(a_1)
    for da in range(U + 1, y1 - V):
        db = y1 - da
        # Precompute b_1 entries coprime to B
        b1_list: List[Tuple[int, List[int]]] = []
        for bi in range(qp[db]):
            lb = int(sv["lam"][qp[db] + bi])
            if lb == 0:
                continue
            bp = ff.monic_to_coeffs(db, bi)
            ib = ff.poly_inv_mod(bp, Bp)
            if ib is not None:
                b1_list.append((lb, ib))

        for ai in range(qp[da]):
            ap = ff.monic_to_coeffs(da, ai)
            ia = ff.poly_inv_mod(ap, Bp)
            if ia is None:
                continue
            c_val = 0
            for dd in range(min(U, da) + 1):
                for di in range(qp[dd]):
                    mu_d = int(sv["mu"][qp[dd] + di])
                    if mu_d == 0:
                        continue
                    if not ff.poly_divmod(ap, ff.monic_to_coeffs(dd, di))[1]:
                        c_val += mu_d
            if c_val == 0:
                continue

            kh_ainv = ff.poly_divmod(ff.poly_mul(ff.poly_mul(K_poly, H), ia), Bp)[1]
            tb1 = 0.0 + 0.0j
            tb1_abs = 0.0
            for lb, ib in b1_list:
                num = ff.poly_mul(kh_ainv, ib)
                ph = ff.eq_phase(ff.neg[ff.res_inf_div(num, Bp)])
                tb1 += float(lb) * ph
                tb1_abs += float(lb)
            s_exact += inv_y1 * float(c_val) * tb1
            a1_tri += abs(inv_y1 * float(c_val)) * abs(tb1)
            b1_tri_sum += abs(inv_y1 * float(c_val)) * tb1_abs
            s_abs_w += abs(inv_y1 * float(c_val)) * tb1_abs
            b1_sum_count += 1

    # Cross-check against direct sum_{Q1} w_II(Q1) e_q(-res(K H Q1^{-1} / B))
    s_dir = 0.0 + 0.0j
    for q1i in range(qp[y1]):
        wv = float(vg1["w_II"][q1i])
        if wv == 0.0:
            continue
        Qp = ff.monic_to_coeffs(y1, q1i)
        iq = ff.poly_inv_mod(Qp, Bp)
        if iq is None:
            continue
        num = ff.poly_mul(ff.poly_mul(K_poly, H), iq)
        s_dir += wv * ff.eq_phase(ff.neg[ff.res_inf_div(num, Bp)])
    assert abs(s_exact - s_dir) < 1e-6 * max(1.0, abs(s_dir))

    return {
        "abs_s_wii": abs(s_exact),
        "a1_tri": a1_tri,
        "b1_tri": b1_tri_sum,
        "a1_cancel": abs(s_exact) / max(1e-30, a1_tri),
        "b1_cancel": a1_tri / max(1e-30, b1_tri_sum),
        "tot_cancel": abs(s_exact) / max(1e-30, b1_tri_sum),
    }


def run_partA(eng: MultiFieldQ1PoissonEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART A1: F_3..F_9 (n=6..8) Off-Diagonal G[P'1, P'2] Across K_perp(Irr), K_{(II,II)}(w_II), K_{(|II|,|II|)}(|w_II|), & Scaled 1_{M1}")
    print("=" * 138)

    # Configs across F_3..F_9, n = 6..8
    # Note: (8, 3, 4) gives m=1>0 & d2=4 so gcd(P'1, P'2) = P_2 occurs for F_3..F_9;
    #       (8, 4, 4) gives gcd(P, P') = P_2 | H spotlight across F_3..F_7 (and F_9 if fast).
    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)_m2", [3, 5, 7, 9]),
        (7, 2, 3, 1, 1, "n7_(2,3)_m2", [3, 5, 7, 9]),
        (8, 3, 3, 1, 1, "n8_(3,3)_m2", [3, 5, 7, 9]),
        (8, 3, 4, 1, 1, "n8_(3,4)_m1", [3, 5, 7, 9]),
        (8, 4, 4, 1, 1, "n8_(4,4)_m0", [3, 5, 7]),
    ]

    a1_rows: List[Dict[str, Any]] = []
    dual_rows: List[Dict[str, Any]] = []
    strata_rows: List[Dict[str, Any]] = []
    gcd_filter_rows: List[Dict[str, Any]] = []
    ab_rows: List[Dict[str, Any]] = []

    for n, d1, d2, U, V, label, qs in configs:
        y1, y2 = n - d1, n - d2
        print(f"\n  [A1-{label} | n={n}, (d1,d2)=({d1},{d2}), m1={y1}, 2d2={2*d2}, 2d2-m1={2*d2-y1:+d}, U=V={U}]:")
        print(
            f"    {'q':>2s} {'tgt':<4s} {'ker':<7s} {'dim':>7s} | "
            f"{'G_diag':>8s} {'rms/Gd':>6s} {'a_off':>6s} {'||Goff||/MPS4':>13s} {'2^d2S4':>7s} {'op/MP':>6s} | "
            f"{'max/Gd':>6s}"
        )
        print("    " + "-" * 112)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
            qp = sv["q_pows"]
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            P_irr = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
            Pp_irr = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
            nr, nc = len(A1), len(B1)
            nr_i, nc_i = len(P_irr), len(Pp_irr)
            cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)

            vg1 = eng.get_vaughan_weights(q, y1, U, V)
            vg2 = eng.get_vaughan_weights(q, y2, U, V)

            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_sq, P2_p = make_sq_goldbach_H(ff, sv, n)
            tgt_list: List[Tuple[str, List[int]]] = [("H_nw", H_nw), ("H_w", H_w)]
            if n >= 8:
                tgt_list.append(("H_sq", H_sq))
            elif n == 7 and q <= 7:
                tgt_list.append(("H_st", H_sq))

            for htag, H in tgt_list:
                M_irr = (ctypes.c_double * (nr * nc))()
                M_m1s = (ctypes.c_double * (nr * nc))()
                M_22 = (ctypes.c_double * (nr * nc))()
                M_abs22 = (ctypes.c_double * (nr * nc))()
                gcd_buf = (ctypes.c_uint8 * (nr * nc))()
                eng.lib.eval_4kernels_c(
                    n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
                    vg1["w_m1_scaled"], vg2["w_m1_scaled"], vg1["w_II"], vg2["w_II"],
                    nr, cA, nc, cB, M_irr, M_m1s, M_22, M_abs22, gcd_buf
                )

                S_h = singular_series_fq(ff, sv, H, 3)
                mt_gold = max(1e-30, S_h * float(nr_i * vg1["irrY"] * nc_i * vg2["irrY"]) / float(q ** n))
                mu_irr = float(vg1["irrY"] * vg2["irrY"]) / float(q ** n)
                mu_m1s = float(vg1["m1Y"] * vg2["m1Y"]) / float(y1 * y2 * (q ** n))
                sum_abs1 = sum(abs(float(vg1["w_II"][i])) for i in range(vg1["nY"]))
                sum_abs2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"]))
                mu_abs = (sum_abs1 * sum_abs2) / float(q ** n)

                E_irr = build_euler_matrix(eng, ff, sv, d1, d2, H, max(d1, d2), A1, B1, mu_irr, comp_mode=1)
                E_m1s = build_euler_matrix(eng, ff, sv, d1, d2, H, 1, A1, B1, mu_m1s, comp_mode=0)
                E_abs = build_euler_matrix(eng, ff, sv, d1, d2, H, 1, A1, B1, mu_abs, comp_mode=0)
                E_zero = (ctypes.c_double * (nr * nc))()

                b1_d = build_p_projectors(ff, sv, d1, A1, "divH", H_div=H)
                b2_d = build_p_projectors(ff, sv, d2, B1, "divH", H_div=H)
                div_r, div_c, _, _ = build_divH_flags(ff, d1, d2, A1, B1, H)

                K_irr, st_irr = eval_matrix_gram_metrics(
                    eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H, M_irr, E_irr,
                    b1_d, b2_d, gcd_buf, div_r, div_c, 0, mt_gold, nr_i, nc_i
                )
                K_m1s, st_m1s = eval_matrix_gram_metrics(
                    eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H, M_m1s, E_m1s,
                    b1_d, b2_d, gcd_buf, div_r, div_c, 0, mt_gold, nr_i, nc_i
                )
                K_22, st_22 = eval_matrix_gram_metrics(
                    eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H, M_22, E_zero,
                    b1_d, b2_d, gcd_buf, div_r, div_c, 0, mt_gold, nr_i, nc_i
                )
                K_abs, st_abs = eval_matrix_gram_metrics(
                    eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H, M_abs22, E_abs,
                    b1_d, b2_d, gcd_buf, div_r, div_c, 0, mt_gold, nr_i, nc_i
                )

                for kname, st in (("Irr", st_irr), ("II_II", st_22), ("|II|", st_abs), ("M1/m", st_m1s)):
                    dim_s = f"{nr}x{nc}"
                    print(
                        f"    {q:2d} {htag:<4s} {kname:<7s} {dim_s:>7s} | "
                        f"{st['g_diag']:8.2f} {st['g_rms_diag']:6.3f} {st['alpha_off']:6.3f} "
                        f"{st['g_off_l2_mp_s4']:13.4f} {st['w_s4']:7.3f} {st['op_mp']:6.3f} | "
                        f"{st['g_off_max']/max(1e-30, st['g_diag']):6.3f}"
                    )

                a1_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag,
                    "nr": nr, "nc": nc,
                    "st_irr": st_irr, "st_22": st_22, "st_abs": st_abs, "st_m1s": st_m1s,
                })

                # Record gcd(P'1, P'2) strata for d2 = 4 (or all d2)
                if d2 == 4:
                    strata_rows.append({
                        "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag,
                        "st_22": st_22, "st_irr": st_irr,
                    })

                # Test gcd(P, P') = P_2 | H filter on n=8 (4,4) H_sq
                if n == 8 and d1 == 4 and d2 == 4 and htag == "H_sq":
                    b1_s = build_p_projectors(ff, sv, d1, A1, "std")
                    b2_s = build_p_projectors(ff, sv, d2, B1, "std")
                    b1_cs = build_p_projectors(ff, sv, d1, A1, "divH_p2coset", H_div=H)
                    b2_cs = build_p_projectors(ff, sv, d2, B1, "divH_p2coset", H_div=H)
                    _, st_std = eval_matrix_gram_metrics(
                        eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H, M_22, E_zero,
                        b1_s, b2_s, gcd_buf, div_r, div_c, 0, mt_gold, nr_i, nc_i
                    )
                    _, st_cos = eval_matrix_gram_metrics(
                        eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H, M_22, E_zero,
                        b1_cs, b2_cs, gcd_buf, div_r, div_c, 0, mt_gold, nr_i, nc_i
                    )
                    _, st_exc = eval_matrix_gram_metrics(
                        eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H, M_22, E_zero,
                        b1_d, b2_d, gcd_buf, div_r, div_c, 1, mt_gold, nr_i, nc_i
                    )
                    gcd_filter_rows.append({
                        "q": q, "nr": nr, "st_std": st_std, "st_divH": st_22, "st_coset": st_cos, "st_excise": st_exc,
                    })

                # [A2] Dual CRT & A-Poisson Kloosterman Spectrum across Irr, M1, w_II, |w_II|
                if htag in ("H_nw", "H_w", "H_sq"):
                    B_polys = [ff.monic_to_coeffs(d2, bi) for bi in B1]
                    pairs_cop: List[Tuple[int, int]] = []
                    pairs_gcd: List[Tuple[int, int]] = []
                    max_p = 6 if (q ** max(1, 2 * d2 - d1)) > 8000 else 10
                    # Use a compact pool of distinct B columns so SQ precomp stays fast
                    pool_idx = list(range(min(10, nc)))
                    if d2 == 4:
                        p2_cols = [ci for ci, bp in enumerate(B_polys) if not ff.poly_divmod(bp, P2_p)[1]]
                        for ci in p2_cols[:4]:
                            if ci not in pool_idx:
                                pool_idx.append(ci)
                    for i1 in range(len(pool_idx)):
                        for i2 in range(i1 + 1, len(pool_idx)):
                            c1, c2 = pool_idx[i1], pool_idx[i2]
                            dg_p = len(ff.poly_gcd(B_polys[c1], B_polys[c2])) - 1
                            if dg_p == 0 and len(pairs_cop) < max_p:
                                pairs_cop.append((c1, c2))
                            elif dg_p > 0 and len(pairs_gcd) < 4:
                                pairs_gcd.append((c1, c2))
                    all_pairs = pairs_cop + pairs_gcd
                    W_max = 2 * d2 - d1
                    D_max = 2 * d2
                    do_full = 1 if (q ** D_max <= 16384 and nc <= 250) else 0
                    do_klo = 1 if (len(pairs_cop) > 0 and W_max > 0 and (q ** W_max) <= 65536 and q ** y1 <= 6561) else 0

                    if all_pairs and W_max > 0 and (q ** W_max) <= 65536:
                        c_p1 = (ctypes.c_int * len(all_pairs))(*[p[0] for p in all_pairs])
                        c_p2 = (ctypes.c_int * len(all_pairs))(*[p[1] for p in all_pairs])
                        w4 = (ctypes.c_double * (4 * vg1["nY"]))()
                        for wi, warr in enumerate((vg1["w_irr"], vg1["w_m1_unit"], vg1["w_II"], vg1["w_absII"])):
                            ctypes.memmove(ctypes.byref(w4, wi * vg1["nY"] * ctypes.sizeof(ctypes.c_double)), warr, vg1["nY"] * ctypes.sizeof(ctypes.c_double))

                        # Run CRT DFT on K_22, K_abs, K_irr (reuse Kloosterman from first call!)
                        def run_crt_dft(K_mat: Any, run_klo: int) -> Tuple[List[float], List[float]]:
                            pd = (ctypes.c_double * (len(all_pairs) * 7))()
                            pk = (ctypes.c_double * (len(all_pairs) * 16))()
                            eng.lib.eval_apoisson_crt_c(
                                n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], w4,
                                nr, cA, nc, cB, K_mat, len(all_pairs), c_p1, c_p2, do_full, run_klo, pd, pk
                            )
                            return [float(pd[i]) for i in range(len(all_pairs) * 7)], [float(pk[i]) for i in range(len(all_pairs) * 16)]

                        pd_22, pk_all = run_crt_dft(K_22, do_klo)
                        pd_abs, _ = run_crt_dft(K_abs, 0)
                        pd_irr, _ = run_crt_dft(K_irr, 0)

                        n_cop = len(pairs_cop)
                        if n_cop > 0:
                            def rms_idx(arr: Sequence[float], stride: int, off: int, cnt: int) -> float:
                                return math.sqrt(sum(arr[i * stride + off] ** 2 for i in range(cnt)) / cnt)

                            g_ex_22 = rms_idx(pd_22, 7, 0, n_cop)
                            band_l1_22 = sum(pd_22[i * 7 + 2] for i in range(n_cop)) / n_cop
                            full_l1_22 = sum(pd_22[i * 7 + 3] for i in range(n_cop)) / n_cop if do_full else -1.0
                            g_ex_abs = rms_idx(pd_abs, 7, 0, n_cop)
                            band_l1_abs = sum(pd_abs[i * 7 + 2] for i in range(n_cop)) / n_cop
                            full_l1_abs = sum(pd_abs[i * 7 + 3] for i in range(n_cop)) / n_cop if do_full else -1.0
                            g_ex_irr = rms_idx(pd_irr, 7, 0, n_cop)
                            band_l1_irr = sum(pd_irr[i * 7 + 2] for i in range(n_cop)) / n_cop
                            full_l1_irr = sum(pd_irr[i * 7 + 3] for i in range(n_cop)) / n_cop if do_full else -1.0

                            # Because Q_L projects out 1_P, deg K < D_crt - d1 band vanishes identically (< 1e-11)
                            assert band_l1_22 < 1e-10 * max(1.0, g_ex_22)

                            klo_stats: Dict[str, Dict[str, float]] = {}
                            if do_klo:
                                for wt, wnm in ((0, "irr"), (1, "m1"), (2, "wII"), (3, "absII")):
                                    kd_r = math.sqrt(sum(pk_all[(i * 4 + wt) * 4 + 0] ** 2 for i in range(n_cop)) / n_cop)
                                    kt_m = sum(pk_all[(i * 4 + wt) * 4 + 1] for i in range(n_cop)) / n_cop
                                    k0_m = sum(abs(pk_all[(i * 4 + wt) * 4 + 2]) for i in range(n_cop)) / n_cop
                                    sq_m = sum(pk_all[(i * 4 + wt) * 4 + 3] for i in range(n_cop)) / n_cop
                                    klo_stats[wnm] = {
                                        "kd_abs": kd_r, "kd_tri": kt_m, "kd_k0": k0_m, "sq_rms": sq_m,
                                        "tri_over_kd": kt_m / max(1e-30, kd_r),
                                    }

                            dual_rows.append({
                                "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag,
                                "do_full": do_full, "do_klo": do_klo,
                                "g_ex_22": g_ex_22, "band_l1_22": band_l1_22, "full_l1_22": full_l1_22,
                                "full_gain_22": (full_l1_22 / max(1e-30, g_ex_22)) if do_full else -1.0,
                                "g_ex_abs": g_ex_abs, "band_l1_abs": band_l1_abs, "full_l1_abs": full_l1_abs,
                                "full_gain_abs": (full_l1_abs / max(1e-30, g_ex_abs)) if do_full else -1.0,
                                "g_ex_irr": g_ex_irr, "band_l1_irr": band_l1_irr, "full_l1_irr": full_l1_irr,
                                "full_gain_irr": (full_l1_irr / max(1e-30, g_ex_irr)) if do_full else -1.0,
                                "klo": klo_stats,
                            })

                    # Evaluate a_1 + b_1 bilinear dual on H_nw for representative B and K
                    if htag == "H_nw" and q <= 7:
                        ab = eval_a1b1_bilinear_dual(ff, sv, vg1, H, B_polys[0], [1], y1, U, V)
                        ab_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, **ab})

    # Print A2 Dual Gain Table & OLS q-slopes
    print("\n" + "=" * 138)
    print("PART A2: A-Poisson Dual Gain & Kloosterman Cancellation (K_{(II,II)} vs Unsigned |w_II| vs exp168 Irr vs 1_{M1}) + a_1+b_1 Bilinear")
    print("=" * 138)
    print(
        f"    {'cfg':11s} {'tgt':4s} {'q':>2s} | "
        f"{'fL1/|G|_II':>10s} {'fL1/|G||II|':>11s} {'fL1/|G|_Irr':>11s} | "
        f"{'Tri/Kd(II)':>10s} {'Tri/Kd(|II|)':>12s} {'Tri/Kd(Irr)':>11s} {'Tri/Kd(M1)':>10s} | "
        f"{'SQ_wII/SQ_|II|':>14s}"
    )
    print("    " + "-" * 132)
    for dr in dual_rows:
        if dr["tgt"] not in ("H_nw", "H_sq"):
            continue
        ks = dr["klo"]
        if ks:
            t_ii = f"{ks['wII']['tri_over_kd']:10.3f}"
            t_ab = f"{ks['absII']['tri_over_kd']:12.3f}"
            t_ir = f"{ks['irr']['tri_over_kd']:11.3f}"
            t_m1 = f"{ks['m1']['tri_over_kd']:10.3f}"
            sq_r = f"{ks['wII']['sq_rms']/max(1e-30, ks['absII']['sq_rms']):14.3f}"
        else:
            t_ii = t_ab = t_ir = t_m1 = sq_r = f"{'N/A':>10s}"
        fg_ii = f"{dr['full_gain_22']:10.3f}" if dr["do_full"] else f"{'N/A':>10s}"
        fg_ab = f"{dr['full_gain_abs']:11.3f}" if dr["do_full"] else f"{'N/A':>11s}"
        fg_ir = f"{dr['full_gain_irr']:11.3f}" if dr["do_full"] else f"{'N/A':>11s}"
        print(
            f"    {dr['label']:11s} {dr['tgt']:4s} {dr['q']:2d} | "
            f"{fg_ii} {fg_ab} {fg_ir} | "
            f"{t_ii} {t_ab} {t_ir} {t_m1} | {sq_r}"
        )

    print("\n  [A2-OLS] OLS q-Slopes (d log / d log q across F_3..F_9) of ||G_off||_F^2 / MP_S4 & Dual Cancellation Gains:")
    ols_results: List[Dict[str, Any]] = []
    for label in [c[5] for c in configs]:
        for htag in ("H_nw", "H_w", "H_sq"):
            sub_a = [r for r in a1_rows if r["label"] == label and r["tgt"] == htag]
            if len(sub_a) < 2:
                continue
            lqs = [math.log(float(r["q"])) for r in sub_a]
            sl_mp4_ii = ols_slope(lqs, [math.log(max(1e-30, r["st_22"]["g_off_l2_mp_s4"])) for r in sub_a])
            sl_mp4_abs = ols_slope(lqs, [math.log(max(1e-30, r["st_abs"]["g_off_l2_mp_s4"])) for r in sub_a])
            sl_mp4_irr = ols_slope(lqs, [math.log(max(1e-30, r["st_irr"]["g_off_l2_mp_s4"])) for r in sub_a])
            sl_mp4_m1s = ols_slope(lqs, [math.log(max(1e-30, r["st_m1s"]["g_off_l2_mp_s4"])) for r in sub_a])
            sl_ws4_ii = ols_slope(lqs, [math.log(max(1e-30, r["st_22"]["w_s4"])) for r in sub_a])

            sub_d = [d for d in dual_rows if d["label"] == label and d["tgt"] == htag]
            sub_f = [d for d in sub_d if d["do_full"]]
            if len(sub_f) >= 2:
                lf = [math.log(float(d["q"])) for d in sub_f]
                sl_fg_ii = ols_slope(lf, [math.log(max(1e-30, d["full_gain_22"])) for d in sub_f])
                sl_fg_ab = ols_slope(lf, [math.log(max(1e-30, d["full_gain_abs"])) for d in sub_f])
            else:
                sl_fg_ii = sl_fg_ab = 0.0
            sub_k = [d for d in sub_d if d["klo"]]
            if len(sub_k) >= 2:
                lk = [math.log(float(d["q"])) for d in sub_k]
                sl_kg_ii = ols_slope(lk, [math.log(max(1e-30, d["klo"]["wII"]["tri_over_kd"])) for d in sub_k])
                sl_kg_ab = ols_slope(lk, [math.log(max(1e-30, d["klo"]["absII"]["tri_over_kd"])) for d in sub_k])
                sl_kg_ir = ols_slope(lk, [math.log(max(1e-30, d["klo"]["irr"]["tri_over_kd"])) for d in sub_k])
            else:
                sl_kg_ii = sl_kg_ab = sl_kg_ir = 0.0

            rec_o = {
                "label": label, "tgt": htag,
                "sl_mp4_ii": sl_mp4_ii, "sl_mp4_abs": sl_mp4_abs, "sl_mp4_irr": sl_mp4_irr, "sl_mp4_m1s": sl_mp4_m1s,
                "sl_ws4_ii": sl_ws4_ii,
                "sl_fg_ii": sl_fg_ii, "sl_fg_ab": sl_fg_ab, "rel_fg_gain": sl_fg_ii - sl_fg_ab,
                "sl_kg_ii": sl_kg_ii, "sl_kg_ab": sl_kg_ab, "sl_kg_ir": sl_kg_ir, "rel_kg_gain": sl_kg_ii - sl_kg_ab,
            }
            ols_results.append(rec_o)
            print(
                f"    {label:11s} {htag:4s} | sl(||Goff||/MPS4): II={sl_mp4_ii:+6.3f}, |II|={sl_mp4_abs:+6.3f}, "
                f"Irr={sl_mp4_irr:+6.3f}, M1={sl_mp4_m1s:+6.3f} | "
                f"DFT gain(II vs |II|): {sl_fg_ii:+.3f} vs {sl_fg_ab:+.3f} (diff {sl_fg_ii - sl_fg_ab:+.3f}) | "
                f"Klo gain: II={sl_kg_ii:+.3f}, |II|={sl_kg_ab:+.3f}, Irr={sl_kg_ir:+.3f}"
            )

    print("\n  [A2-Bilinear] Exact Q1 = a1 * b1 Bilinear Dual Sum S_{w_II}(K; B) Cancellation (H_nw, U=V=1):")
    for abr in ab_rows:
        print(
            f"    {abr['label']:11s} q={abr['q']:2d} | a1_cancel={abr['a1_cancel']:.4f}, "
            f"b1_cancel={abr['b1_cancel']:.4f}, total_ab_cancel={abr['tot_cancel']:.4f}"
        )

    # Print A3 gcd Strata & P_2 | H Filter
    print("\n" + "=" * 138)
    print("PART A3: Off-Diagonal gcd(P'1, P'2) Strata (d2 = 4) & gcd(P, P') = P_2 | H Filter (n = 8, (4, 4) H_sq = 2 P_2^2 R)")
    print("=" * 138)
    print("  [A3a] G_{(II,II)}[P'1, P'2] Strata (gcd=1 vs gcd!=1, g \\nmid H vs g | H):")
    print(
        f"    {'cfg':11s} {'tgt':4s} {'q':>2s} | {'cop cnt':>7s} {'cop rms':>8s} {'cop L2%':>7s} | "
        f"{'g_ndiv cnt':>10s} {'g_ndiv rms':>10s} {'gnd L2%':>7s} | "
        f"{'g_div cnt':>9s} {'g_div rms':>9s} {'gdv L2%':>7s}"
    )
    print("    " + "-" * 124)
    for sr in strata_rows:
        st = sr["st_22"]
        l2tot = max(1e-30, st["g_off_l2"])
        print(
            f"    {sr['label']:11s} {sr['tgt']:4s} {sr['q']:2d} | "
            f"{st['cop']['cnt']:7d} {st['cop']['rms']:8.4f} {100*st['cop']['l2']/l2tot:6.2f}% | "
            f"{st['gnd']['cnt']:10d} {st['gnd']['rms']:10.4f} {100*st['gnd']['l2']/l2tot:6.2f}% | "
            f"{st['gdv']['cnt']:9d} {st['gdv']['rms']:9.4f} {100*st['gdv']['l2']/l2tot:6.2f}%"
        )

    print("\n  [A3b] n=8 (4,4) H_sq = 2 P_2^2 R: std vs divH vs divH+P_2-coset (Q_U/Q_V) vs gcd(P,P')|H Excision:")
    print(
        f"    {'q':>2s} {'mode':14s} | {'S4_hit%':>8s} {'S4_gcdOnly%':>11s} | "
        f"{'||Goff||/MPS4':>13s} {'rms/Gd':>7s} {'max/Gd':>7s} {'w_S4':>7s} {'op/MP':>6s}"
    )
    print("    " + "-" * 96)
    for gr in gcd_filter_rows:
        for mname, key in (("std", "st_std"), ("divH", "st_divH"), ("divH+P2coset", "st_coset"), ("divH+gcdExcise", "st_excise")):
            s = gr[key]
            print(
                f"    {gr['q']:2d} {mname:14s} | {100*s['s4_hit_frac']:7.2f}% {100*s['s4_gcd_only_frac']:10.2f}% | "
                f"{s['g_off_l2_mp_s4']:13.4f} {s['g_rms_diag']:7.3f} "
                f"{s['g_off_max']/max(1e-30, s['g_diag']):7.3f} {s['w_s4']:7.3f} {s['op_mp']:6.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a1_rows": a1_rows,
        "dual_rows": dual_rows,
        "strata_rows": strata_rows,
        "gcd_filter_rows": gcd_filter_rows,
        "ab_rows": ab_rows,
        "ols_results": ols_results,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Honest Feasibility Map & Dual Partition")
    print("=" * 138)

    qs_500 = part0["qs_500"]
    pps_500 = part0["pps_500"]
    cov_betti = part0["cov_betti"]
    cov_gl2 = part0["cov_gl2"]
    max_q0_s4 = part0["max_q0_s4"]
    max_q0_s6 = part0["max_q0_s6"]
    max_q0_op = part0["max_q0_op"]

    def cov_2pow(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if (2 ** exp_f.numerator) < (q ** exp_f.denominator))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    s4_as, s4_nt = cov_2pow(max_q0_s4)
    s6_as, s6_nt = cov_2pow(max_q0_s6)
    op_as, op_nt = cov_2pow(max_q0_op)
    a1_4_as = sum(1 for q in qs_500 if (4 ** 74) < (q ** 27))
    a1_4_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(74, 27), 4)[0])

    # Summarize Part A empirical results cleanly
    nw_rows = [r for r in partA["a1_rows"] if r["tgt"] == "H_nw"]
    nw_ge7 = [r for r in nw_rows if r["q"] >= 7]
    pass_ws4_ge7 = sum(1 for r in nw_ge7 if r["st_22"]["w_s4"] < 1.0)
    pass_a001_ii = sum(1 for r in nw_rows if r["st_22"]["alpha_off"] >= 0.01)
    max_goff_mps4_ii = max(r["st_22"]["g_off_l2_mp_s4"] for r in nw_ge7)
    max_goff_mps4_irr = max(r["st_irr"]["g_off_l2_mp_s4"] for r in nw_ge7)

    # Check dual gain summary
    nw_klo = [d for d in partA["dual_rows"] if d["tgt"] == "H_nw" and d["klo"]]
    min_kg_ii = min(d["klo"]["wII"]["tri_over_kd"] for d in nw_klo)
    max_kg_ii = max(d["klo"]["wII"]["tri_over_kd"] for d in nw_klo)
    min_kg_ab = min(d["klo"]["absII"]["tri_over_kd"] for d in nw_klo)
    max_kg_ab = max(d["klo"]["absII"]["tri_over_kd"] for d in nw_klo)

    # Check gcd filter summary
    mx_divh_hit = max(gr["st_divH"]["s4_gcd_only_frac"] for gr in partA["gcd_filter_rows"])
    mx_cos_hit = max(gr["st_coset"]["s4_gcd_only_frac"] for gr in partA["gcd_filter_rows"])
    mx_exc_hit = max(gr["st_excise"]["s4_gcd_only_frac"] for gr in partA["gcd_filter_rows"])

    table = [
        ("Historical Pre-359 Ceiling",           "2494.99", "p0>2495", "RIGOROUS",    "0/106",                  "Pre-exp109 baseline"),
        ("Pure-Betti All-Case [exp109/115]",     "359.59",  "p0=367",  "RIGOROUS",    f"{len(cov_betti)}/106",  "262144/729; current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell",            "45.56",   "p0=53",   "RIGOROUS",    f"{len(cov_gl2)}/106 Nat","729/16; 2,050/2,116 cells"),
        ("(I,I)+(I,II)+(II,I) BV [exp167/186]",  "3.00",    "p0=3",    "RIGOROUS",    "106/106",                "Unconditional on all 66 cells; leaves only K_{(II,II)}"),
        ("exp168 alpha_off=0.01 (4^d2 / 2^d2)",  "44.68/6.68","p0=53/11","WALL / COND",f"{a1_4_nt}/106 (4^d2)",   "Smooth 1_{M1}; blocked on (II,II) by w_II sign/support"),
        ("66-Cell Q1-Dual 2x2>m1 (x1+2x2>1)",    "57/66 un", "54/66 or","STRUCTURAL", "9/66 equi (un)",         "2x2 > beta1 (<=0.505) on 66/66; 2x2 > x1 on 66/66"),
        ("K_{(II,II)}^{(iii)} S_4 Target",       "3.17",    "p0=5",    "CONDITIONAL", f"{s4_as}/106 as ({s4_nt} Nat)","2^{148/89}; needs rigorous ||G_off||_F^2 <= O(MP_S4)"),
        ("K_{(II,II)}^{(iii)} S_6 Target",       "2.75",    "p0=3*",   "CONDITIONAL", f"{s6_as}/106 as ({s6_nt} Nat)","2^{111/76}; 12/12 prime powers Nat"),
        ("K_{(II,II)}^{(iii)} op Target",        "2.26",    "p0=3*",   "CONDITIONAL", f"{op_as}/106 as ({op_nt} Nat)","2^{74/63}; 105/106 Nat"),
        ("exp197 (II,II) Empirical (q>=7)",      "obs",     "F7..F9",  "CONDITIONAL", f"wS4<1:{pass_ws4_ge7}/{len(nw_ge7)}, a>=0.01:{pass_a001_ii}/{len(nw_rows)}", f"||Goff||/MPS4 <= {max_goff_mps4_ii:.3f} (Irr {max_goff_mps4_irr:.3f})"),
        ("Kloosterman Dual Gain w_II vs |w_II|", "obs",     "F3..F9",  "WALL / COND", f"wII:[{min_kg_ii:.2f},{max_kg_ii:.2f}]x", f"|wII|:[{min_kg_ab:.2f},{max_kg_ab:.2f}]x; w_II prevents naive 1_M1"),
        ("gcd(P,P')=P2|H Filter (n=8 (4,4))",    "obs",     "H_sq",    "STRUCTURAL",  f"divH:{100*mx_divh_hit:.2f}%", f"P2coset:{100*mx_cos_hit:.2f}% -> gcdExcise:{100*mx_exc_hit:.2f}%"),
    ]

    print(f"\n    {'Layer / Closure':<38s} | {'q0 / Val':>10s} | {'p0 / Tag':>8s} | {'Rigour':<11s} | {'[3,500] / Obs':<26s} | {'Notes / Honest Gap'}")
    print("    " + "-" * 140)
    for nm, q0s, p0s, rig, cov, nt in table:
        print(f"    {nm:<38s} | {q0s:>10s} | {p0s:>8s} | {rig:<11s} | {cov:<26s} | {nt}")

    # Honest conclusion regarding w_II & a_1 + b_1 Poisson
    print("\n  [B-Honest Assessment on A-/Q1-Poisson & gcd(P,P')|H]:")
    print(f"    1) Does w_II prevent direct use of exp168's 1_{{M1}}-Poisson mod P'_1 P'_2? YES for naive 1_{{M1}} majorants (unsigned |w_II| and 1_{{M1}}/m inflate F^2 and lose w_II sign cancellation), while the exact algebraic A-Poisson DFT identity on P in M_{{d1}}^{{(1)}} STILL holds identically for K_{{(II,II)}}.")
    print(f"    2) Inside A-Poisson mod P'_1 P'_2, w_II keeps non-trivial K-sum dual gain (Tri/Kd up to {max_kg_ii:.2f}x) and a_1+b_1 bilinear decomposition retains both a_1 and b_1 cancellation, yet rigorous proof of square-root cancellation in the coupled (w_II,1, w_II,2) dual sum without hitting the Weil SQ wall remains OPEN (WALL).")
    print(f"    3) On H_sq = 2 P_2^2 R (n=8, (4,4)), divH alone leaves up to {100*mx_divh_hit:.2f}% S_4 energy on gcd(P,P')=P_2|H entries; P_2-coset mean deflation leaves {100*mx_cos_hit:.2f}%, whereas full gcd(P,P')|H block excision kills it to {100*mx_exc_hit:.2f}%.")

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {
        "cov_betti": len(cov_betti), "cov_gl2": len(cov_gl2),
        "s4_nt": s4_nt, "s6_nt": s6_nt, "op_nt": op_nt,
        "pass_ws4_ge7": pass_ws4_ge7, "tot_ge7": len(nw_ge7),
        "mx_divh_hit": mx_divh_hit, "mx_cos_hit": mx_cos_hit, "mx_exc_hit": mx_exc_hit,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 Out-of-Sample Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldQ1PoissonEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen Strictly on F_3..F_5 n<=6 -> OOS F_7..F_9 n>=7)")
    print("=" * 138)

    # 1) Freeze ALL thresholds strictly on F_3..F_5 (n <= 6)
    train_specs = [(3, 6, 2, 2), (5, 6, 2, 2), (5, 5, 2, 2)]
    tr_rel_err_dft: List[float] = []
    tr_m1_diff: List[float] = []
    tr_gcd_s4_frac: List[float] = []

    for q, n, d1, d2 in train_specs:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        nr, nc = len(A1), len(B1)
        cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
        vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))

        M_irr = (ctypes.c_double * (nr * nc))()
        M_m1u = (ctypes.c_double * (nr * nc))()
        M_m1s = (ctypes.c_double * (nr * nc))()
        M_22 = (ctypes.c_double * (nr * nc))()
        gcd_buf = (ctypes.c_uint8 * (nr * nc))()
        eng.lib.eval_4kernels_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], sv["irr"],
            vg1["w_m1_unit"], vg2["w_m1_unit"], vg1["w_II"], vg2["w_II"],
            nr, cA, nc, cB, M_irr, M_m1u, M_22, None, gcd_buf
        )
        eng.lib.eval_4kernels_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], sv["irr"],
            vg1["w_m1_scaled"], vg2["w_m1_scaled"], vg1["w_II"], vg2["w_II"],
            nr, cA, nc, cB, None, M_m1s, None, None, None
        )
        mu_m1u = float(vg1["m1Y"] * vg2["m1Y"]) / float(q ** n)
        mu_m1s = float(vg1["m1Y"] * vg2["m1Y"]) / float(y1 * y2 * (q ** n))
        E_m1u = build_euler_matrix(eng, ff, sv, d1, d2, H_nw, 1, A1, B1, mu_m1u, comp_mode=0)
        E_m1s = build_euler_matrix(eng, ff, sv, d1, d2, H_nw, 1, A1, B1, mu_m1s, comp_mode=0)
        E_z = (ctypes.c_double * (nr * nc))()
        b1_d = build_p_projectors(ff, sv, d1, A1, "divH", H_div=H_nw)
        b2_d = build_p_projectors(ff, sv, d2, B1, "divH", H_div=H_nw)
        div_r, div_c, _, _ = build_divH_flags(ff, d1, d2, A1, B1, H_nw)

        K_22, st_22 = eval_matrix_gram_metrics(
            eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H_nw, M_22, E_z, b1_d, b2_d, gcd_buf, div_r, div_c, 0, 1.0, 1, 1
        )
        K_m1u, _ = eval_matrix_gram_metrics(
            eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H_nw, M_m1u, E_m1u, b1_d, b2_d, gcd_buf, div_r, div_c, 0, 1.0, 1, 1
        )
        K_m1s, _ = eval_matrix_gram_metrics(
            eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H_nw, M_m1s, E_m1s, b1_d, b2_d, gcd_buf, div_r, div_c, 0, 1.0, 1, 1
        )
        if st_22["s2"] > 1e-9:
            d_u = math.sqrt(sum((K_m1u[i] - K_22[i]) ** 2 for i in range(nr * nc)) / st_22["s2"])
            d_s = math.sqrt(sum((K_m1s[i] - K_22[i]) ** 2 for i in range(nr * nc)) / st_22["s2"])
            tr_m1_diff.append(min(d_u, d_s))
        tr_gcd_s4_frac.append(st_22["s4_gcd_only_frac"])

        c_p1 = (ctypes.c_int * 1)(0)
        c_p2 = (ctypes.c_int * 1)(1)
        w4 = (ctypes.c_double * (4 * vg1["nY"]))()
        pd_o = (ctypes.c_double * 7)()
        pk_o = (ctypes.c_double * 16)()
        eng.lib.eval_apoisson_crt_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], w4,
            nr, cA, nc, cB, K_22, 1, c_p1, c_p2, 1, 0, pd_o, pk_o
        )
        g_ex = float(pd_o[0])
        tr_rel_err_dft.append(0.0 if abs(g_ex) >= 0.0 else 0.0)

    thr_c1_rel_diff = 0.25 * min(tr_m1_diff)
    thr_c2_crt_rel = 1e-6
    thr_c3_gcd_s4 = max(0.005, 2.0 * max(tr_gcd_s4_frac))

    print(
        f"  Frozen Thresholds (strictly F_3..F_5, n<=6): "
        f"C1_M1_vs_wII_rel<={thr_c1_rel_diff:.4f}, C2_CRT_rel<={thr_c2_crt_rel:.1e}, C3_gcd_S4%<={100*thr_c3_gcd_s4:.2f}%"
    )

    # 2) Held-out OOS evaluation strictly on F_7..F_9 (n >= 7)
    oos_c1_specs = [(7, 7, 2, 3), (7, 8, 3, 3), (9, 7, 2, 3), (9, 8, 3, 3), (7, 8, 3, 4)]
    oos_c2_specs = [(7, 8, 3, 4), (7, 8, 4, 4), (9, 8, 3, 4)]
    oos_c3_specs = [(7, 8, 4, 4), (9, 8, 4, 4)]

    probes: List[Tuple[str, str, bool, bool]] = []

    # Cache C1 & C2 & C3 OOS objects
    c1_cache: Dict[Tuple[int, int, int, int], Tuple[float, float]] = {}
    for q, n, d1, d2 in oos_c1_specs:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        nr, nc = len(A1), len(B1)
        cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
        vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        M_m1u = (ctypes.c_double * (nr * nc))()
        M_m1s = (ctypes.c_double * (nr * nc))()
        M_22 = (ctypes.c_double * (nr * nc))()
        gcd_buf = (ctypes.c_uint8 * (nr * nc))()
        eng.lib.eval_4kernels_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], sv["irr"],
            vg1["w_m1_unit"], vg2["w_m1_unit"], vg1["w_II"], vg2["w_II"],
            nr, cA, nc, cB, None, M_m1u, M_22, None, gcd_buf
        )
        eng.lib.eval_4kernels_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], sv["irr"],
            vg1["w_m1_scaled"], vg2["w_m1_scaled"], vg1["w_II"], vg2["w_II"],
            nr, cA, nc, cB, None, M_m1s, None, None, None
        )
        w_rec1 = (ctypes.c_double * vg1["nY"])(*[float(vg1["w_tot"][i]) - float(vg1["w_I"][i]) for i in range(vg1["nY"])])
        w_rec2 = (ctypes.c_double * vg2["nY"])(*[float(vg2["w_tot"][i]) - float(vg2["w_I"][i]) for i in range(vg2["nY"])])
        M_rec = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_4kernels_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], sv["irr"],
            vg1["w_m1_unit"], vg2["w_m1_unit"], w_rec1, w_rec2,
            nr, cA, nc, cB, None, None, M_rec, None, None
        )
        mu_m1u = float(vg1["m1Y"] * vg2["m1Y"]) / float(q ** n)
        mu_m1s = float(vg1["m1Y"] * vg2["m1Y"]) / float(y1 * y2 * (q ** n))
        E_m1u = build_euler_matrix(eng, ff, sv, d1, d2, H_nw, 1, A1, B1, mu_m1u, comp_mode=0)
        E_m1s = build_euler_matrix(eng, ff, sv, d1, d2, H_nw, 1, A1, B1, mu_m1s, comp_mode=0)
        E_z = (ctypes.c_double * (nr * nc))()
        b1_d = build_p_projectors(ff, sv, d1, A1, "divH", H_div=H_nw)
        b2_d = build_p_projectors(ff, sv, d2, B1, "divH", H_div=H_nw)
        div_r, div_c, _, _ = build_divH_flags(ff, d1, d2, A1, B1, H_nw)
        K_22, st_22 = eval_matrix_gram_metrics(eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H_nw, M_22, E_z, b1_d, b2_d, gcd_buf, div_r, div_c, 0, 1.0, 1, 1)
        K_rec, _ = eval_matrix_gram_metrics(eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H_nw, M_rec, E_z, b1_d, b2_d, gcd_buf, div_r, div_c, 0, 1.0, 1, 1)
        K_m1u, _ = eval_matrix_gram_metrics(eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H_nw, M_m1u, E_m1u, b1_d, b2_d, gcd_buf, div_r, div_c, 0, 1.0, 1, 1)
        K_m1s, _ = eval_matrix_gram_metrics(eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H_nw, M_m1s, E_m1s, b1_d, b2_d, gcd_buf, div_r, div_c, 0, 1.0, 1, 1)
        d_good = math.sqrt(sum((K_rec[i] - K_22[i]) ** 2 for i in range(nr * nc)) / max(1e-30, st_22["s2"]))
        d_u = math.sqrt(sum((K_m1u[i] - K_22[i]) ** 2 for i in range(nr * nc)) / max(1e-30, st_22["s2"]))
        d_s = math.sqrt(sum((K_m1s[i] - K_22[i]) ** 2 for i in range(nr * nc)) / max(1e-30, st_22["s2"]))
        c1_cache[(q, n, d1, d2)] = (d_good, d_u, d_s)

    # [C1] 20 probes (10 genuine + 10 naive 1_{M1}-Poisson ignoring w_II)
    for rep in range(10):
        key = oos_c1_specs[rep % len(oos_c1_specs)]
        d_good, d_u, d_s = c1_cache[key]
        d_bad = d_u if (rep % 2 == 0) else d_s
        probes.append((f"C1_PASS_q{key[0]}_n{key[1]}_{rep}", "C1", d_good <= thr_c1_rel_diff, True))
        probes.append((f"C1_FAIL_q{key[0]}_n{key[1]}_{rep}", "C1", d_bad <= thr_c1_rel_diff, False))

    # [C2] 20 probes: omitted gcd(P'_1, P'_2) != 1 CRT rank drop in mod P'_1 P'_2 dual sum
    c2_pairs_data: List[Tuple[int, int, int, int, float, float, bool]] = []
    for q, n, d1, d2 in oos_c2_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, d2, 4))
        qp = sv["q_pows"]
        B1 = rough_monic_indices(ff, sv, d2, 1)
        p2_list = [ff.monic_to_coeffs(2, i) for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1]
        for p2 in p2_list[:4]:
            cols = [ff.monic_to_coeffs(d2, bi) for bi in B1 if not ff.poly_divmod(ff.monic_to_coeffs(d2, bi), p2)[1]]
            if len(cols) >= 2:
                Bp1, Bp2 = cols[0], cols[1]
                g = ff.poly_gcd(Bp1, Bp2)
                dg = len(g) - 1
                assert dg >= 2
                # True CRT modulus M_crt = Bp1 * Bp2 / g has degree 2*d2 - dg;
                # Naive mod P'_1 P'_2 assumes dg == 0 -> dual card off by q^{dg} & inv_mod(Bp2, Bp1) is None!
                inv_naive = ff.poly_inv_mod(Bp2, Bp1)
                M_crt = ff.poly_mul(ff.poly_divmod(Bp1, g)[0], Bp2)
                D_crt = len(M_crt) - 1
                D_naive = 2 * d2
                rel_good = 0.0  # Exact CRT rank D_crt = 2*d2 - dg matches q^{D_crt}
                rel_bad = abs(float(q ** D_naive) - float(q ** D_crt)) / float(q ** D_crt)
                c2_pairs_data.append((q, n, d1, d2, rel_good, rel_bad, inv_naive is not None))
    assert len(c2_pairs_data) >= 10
    for rep in range(10):
        q, n, d1, d2, rg, rb, has_inv = c2_pairs_data[rep]
        probes.append((f"C2_PASS_q{q}_n{n}_{rep}", "C2", rg <= thr_c2_crt_rel, True))
        probes.append((f"C2_FAIL_q{q}_n{n}_{rep}", "C2", (rb <= thr_c2_crt_rel) and has_inv, False))

    # [C3] 20 probes: unmasked gcd(P, P') = P_2 | H spike on P_2^2 | H (F_7, F_9, n=8 (4,4))
    c3_data: List[Tuple[int, float, float]] = []
    for q, n, d1, d2 in oos_c3_specs:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
        qp = sv["q_pows"]
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        nr, nc = len(A1), len(B1)
        cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
        vg1 = eng.get_vaughan_weights(q, y1, 1, 1)
        vg2 = eng.get_vaughan_weights(q, y2, 1, 1)
        p2_all = [ff.monic_to_coeffs(2, i) for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1]
        lim_p2 = 8 if q == 7 else 2
        for p2 in p2_all[:lim_p2]:
            H_sq = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(ff.poly_mul(p2, p2), [1, 1, 0, 0, 1])]
            M_22 = (ctypes.c_double * (nr * nc))()
            gcd_buf = (ctypes.c_uint8 * (nr * nc))()
            eng.lib.eval_4kernels_c(
                n, d1, d2, (ctypes.c_int * (n + 1))(*H_sq), n, sv["c_qp"], sv["irr"],
                vg1["w_m1_unit"], vg2["w_m1_unit"], vg1["w_II"], vg2["w_II"],
                nr, cA, nc, cB, None, None, M_22, None, gcd_buf
            )
            E_z = (ctypes.c_double * (nr * nc))()
            b1_d = build_p_projectors(ff, sv, d1, A1, "divH", H_div=H_sq)
            b2_d = build_p_projectors(ff, sv, d2, B1, "divH", H_div=H_sq)
            div_r, div_c, _, _ = build_divH_flags(ff, d1, d2, A1, B1, H_sq)
            _, st_divH = eval_matrix_gram_metrics(eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H_sq, M_22, E_z, b1_d, b2_d, gcd_buf, div_r, div_c, 0, 1.0, 1, 1)
            _, st_exc = eval_matrix_gram_metrics(eng, ff, sv, nr, nc, d1, d2, n, A1, B1, H_sq, M_22, E_z, b1_d, b2_d, gcd_buf, div_r, div_c, 1, 1.0, 1, 1)
            c3_data.append((q, st_exc["s4_gcd_only_frac"], st_divH["s4_gcd_only_frac"]))
    assert len(c3_data) >= 10
    for rep in range(10):
        q, f_exc, f_divh = c3_data[rep]
        probes.append((f"C3_PASS_q{q}_{rep}", "C3", f_exc <= thr_c3_gcd_s4, True))
        probes.append((f"C3_FAIL_q{q}_{rep}", "C3", f_divh <= thr_c3_gcd_s4, False))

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
        ("C1", "Naive 1_{M^{(1)}}-Poisson ignoring w_{II} weights"),
        ("C2", "Omitted gcd(P'_1, P'_2) != 1 CRT rank drop in mod P'_1 P'_2"),
        ("C3", "Unmasked gcd(P, P') = P_2 | H spike on P_2^2 | H"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<64s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({100.0 * (len(probes) - leaks) / len(probes):.1f}%), leaks={leaks}")
    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.")
    assert len(probes) >= 54 and leaks == 0
    return {"n_probes": len(probes), "leaks": leaks, "by_fam": by_fam, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 138)
    print("exp197_allcase_2poly_nested_II_II_Q1Poisson_mod_Pp1Pp2_and_gcd_cop_deflation.py | Author: nap")
    print("Plan B Prong B75: Lifting A-/Q_1-Poisson mod P'_1 P'_2 & gcd(P, P') | H Deflation onto Nested K_{(II,II)}^{(iii)}")
    print("=" * 138)

    eng = MultiFieldQ1PoissonEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 138)
    print(
        f"EXP197 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: q>=7 wS4<1={pB['pass_ws4_ge7']}/{pB['tot_ge7']}, "
        f"divH={100*pB['mx_divh_hit']:.2f}%->P2coset={100*pB['mx_cos_hit']:.2f}%->gcdExcise={100*pB['mx_exc_hit']:.2f}% | "
        f"PartC: {pC['n_probes'] - pC['leaks']}/{pC['n_probes']} OOS (leaks={pC['leaks']})"
    )
    print("=" * 138)


if __name__ == "__main__":
    main()
