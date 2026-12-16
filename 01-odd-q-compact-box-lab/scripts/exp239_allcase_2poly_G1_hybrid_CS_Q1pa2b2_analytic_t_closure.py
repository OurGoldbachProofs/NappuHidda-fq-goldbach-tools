#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp239_allcase_2poly_G1_hybrid_CS_Q1pa2b2_analytic_t_closure.py
================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B114 -- Direct Follow-Up to `exp225` (NO Lean 4):
Turning Ingredient 1 (`(G1)` `CS_{(Q_1', a_2)}`) into a Theorem-Ready Analytic
Inequality via Hybrid `a_2 / b_2` Splitting, `t`-Shift Congruence `Delta`,
and `(G1)` vs `w_1 * |w_2|` Compatibility (`F_3..F_{11}`, `n = 6..9`):

  Part 0 -- Exact `fractions.Fraction` (`32 >= 28` Checks) + C99/OpenMP
            Finite-Field Exactness (`F_3..F_9`, `n = 6..9`, `0` mismatches):
            * Exact rational Vaughan `(a_2 * b_2)` swap identity, `CS_{(Q_1', b_2)}`
              bound, and `Hybrid CS_{(Q_1', a_2/b_2)}^{hyb}` splitting at
              `d_cut = m` vs `floor(m_2 / 2)`, plus symmetric `66`-cell exponent
              `(m_2/2 - m)/2 <= 0.0400 < 0.04384` (`<= 0.0275` at `(0.37, 0.37)`);
            * Exact `Q[T]` & `F_q[T]` shift-invariance of
              `Delta(P_2, P_2', r) = P_2' Q_2(P_2, Q_1') - P_2 Q_2(P_2', Q_1')`,
              `q_1`-independence, `Delta != 0` for `P_2 != P_2'`, divisibility
              `X | Delta(P_2, P_2', r)`, and `X | P_2 (t_2 - t_1)` for `P_2 = P_2'`
              (forcing `t_1 == t_2` whenever `d_X >= m` and `gcd(X, P_2) == 1`);
            * Exact `(N_P - 2) W_tot + W_diag` identity for
              `sum_{r, q_1, P_2, t != 0} |S_oth(P_2, Q_1', t)|^2`,
              `P_1 = P_1'` non-bootstrap bound (`delta_W = (x_1 - m)/4 <= 0.0275`),
              and `B_{an, Delta-boot}` quadratic bootstrap `R - 1 <= K_boot sqrt(R)`
              closing ALL `66/66` cells at `q_0 = 2^{74/13} = 51.709 << 359.593`;
            * Exact `Q` & `F_5` `(G1)` compatibility with `w_1 * |w_2|`:
              `W_off(|w_2|) == W_triv(w_2)` (zero sign cancellation) and
              explicit counterexample showing `|sum w_1 w_2| <= |sum w_1 |w_2||`
              fails when `w_1` changes sign.

  Part A -- Dissection Across `F_3..F_{11}` (`n = 6..9`, `H_{nw}, H_w, H_{sq}/H*`):
            * A1 (Hyp 1): Per-`d_{a_2}` layer `CS_{(Q_1', a_2)}` vs `CS_{(Q_1', b_2)}`,
              `Hybrid CS_{(Q_1', a_2/b_2)}^{hyb} / W_diag` (`d_cut = m` vs `floor(m_2/2)`),
              and implied `delta_W`;
            * A2 (Hyp 2): Exact `Sigma_inner(X)` strata (`P_2 = P_2', t_1 = t_2`,
              `P_2 = P_2', t_1 != t_2`, `P_2 != P_2'`), `P_1 = P_1'` vs `P_1 != P_1'`
              split, `Delta`-congruence solutions, and analytic bounds `B_{an, G1}`
              (`B_{an, Delta-Soth}`, `B_{an, Delta-boot}`, `B_{an, P1=P1'}`);
            * A3 (Hyp 3): `(G1)` compatibility across `both (w_1 * w_2)` vs
              `w_1 * |w_2|` vs `M(1) (w_1 * 1)` + `||K_perp||_F^2 / q^n` vs `E_{dqu}`;
            * A4: Honest OLS `log(metric)/log(q)` slopes (`q = 5..11`).

  Part B -- `[3, 500]` (`106` Odd Fields) `66`-Cell `delta_W` Bridge Table vs
            `16.0`, `45.563` (`GL_2(5/8)`), & `359.593` (`Pure-Betti`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`64 >= 54` Probes,
            Frozen `F_3..F_5, n <= 6 -> Eval F_7..F_{11}, n >= 7`, `100.0%`, `0` leaks).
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

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[32] = {0};
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    int ilb = g_ff.inv[b[db]];
    int dq = (da >= db) ? (da - db) : -1;
    if (q_out && dq >= 0) memset(q_out, 0, (size_t)(dq + 1) * sizeof(int));
    int dr = da;
    while (dr >= db) {
        int sh = dr - db;
        int coef = g_ff.mul[rem[dr]][ilb];
        if (q_out && dq >= 0) q_out[sh] = coef;
        for (int i = 0; i <= db; i++) {
            int bv = b[i];
            if (bv) rem[sh + i] = g_ff.sub[rem[sh + i]][g_ff.mul[coef][bv]];
        }
        dr = p_deg(rem, dr);
    }
    if (dq_out) *dq_out = (dq >= 0) ? p_deg(q_out, dq + 1) : -1;
    if (r_out) for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
    if (dr_out) *dr_out = dr;
}

static int p_xgcd(const int *a, int da, const int *b, int db, int *g_out, int *s_out, int *ds_out) {
    int r0[32] = {0}, r1[32] = {0}, s0[32] = {0}, s1[32] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int quo[32] = {0}, rem[32] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, quo, &dq, rem, &dr);
        int ns[32] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (quo[i]) {
                int qv = quo[i];
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[qv][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, 32);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = dns;
    }
    int il = g_ff.inv[r0[dr0]];
    for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    *ds_out = (ds0 >= 0) ? p_deg(s_out, ds0 + 1) : -1;
    return dr0;
}

static inline void idx_to_monic(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < d; k++) { c[k] = idx % q; idx /= q; }
    c[d] = 1;
}

static inline void idx_to_rem(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < d; k++) { c[k] = idx % q; idx /= q; }
}

static inline int poly_to_idx(const int *c, int d) {
    int q = g_ff.q, res = 0, pw = 1;
    for (int k = 0; k < d; k++) { res += c[k] * pw; pw *= q; }
    return res;
}

static inline int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int a[16], b[16], c[24] = {0};
    idx_to_monic(d1, idx1, a);
    idx_to_monic(d2, idx2, b);
    for (int i = 0; i <= d1; i++) {
        int av = a[i];
        if (!av) continue;
        for (int j = 0; j <= d2; j++) {
            if (b[j]) c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][b[j]]];
        }
    }
    return poly_to_idx(c, d1 + d2);
}

static inline int p_mul_monic_pre_idx(int d1, const int *a, int d2, int idx2) {
    int b[16], c[24] = {0};
    idx_to_monic(d2, idx2, b);
    for (int i = 0; i <= d1; i++) {
        int av = a[i];
        if (!av) continue;
        for (int j = 0; j <= d2; j++) {
            if (b[j]) c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][b[j]]];
        }
    }
    return poly_to_idx(c, d1 + d2);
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
    double *c_II_all_out, double *max_err_out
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

    if (c_II_all_out) memcpy(c_II_all_out, c_II, (size_t)tot * sizeof(double));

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

void eval_slice_exact_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_22_out
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2;
    int n_q1 = q_pows[m1];
    #pragma omp parallel for schedule(dynamic, 1)
    for (int bi = 0; bi < nc; bi++) {
        int B[24] = {0};
        idx_to_monic(d2, B_list[bi], B);
        int qH[24] = {0}, rH[24] = {0}, dqH = -1, drH = -1;
        p_divmod(h_c, dh, B, d2, qH, &dqH, rH, &drH);
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) {
                M_22_out[(size_t)ai * (size_t)nc + (size_t)bi] = 0.0;
                continue;
            }
            double acc = 0.0;
            for (int q1i = 0; q1i < n_q1; q1i++) {
                double v1 = w_II1[q1i];
                if (v1 == 0.0) continue;
                int Q1[24] = {0}, prod[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
                idx_to_monic(m1, q1i, Q1);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m1; j++) if (Q1[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][Q1[j]]];
                    }
                }
                p_divmod(prod, n, B, d2, qq, &dqq, qr, &dqr);
                int r_eq = 1;
                for (int k = 0; k < d2; k++) {
                    int hk = (k <= drH) ? rH[k] : 0;
                    int qk = (k <= dqr) ? qr[k] : 0;
                    if (hk != qk) { r_eq = 0; break; }
                }
                if (!r_eq) continue;
                int q2c[24] = {0};
                for (int k = 0; k < m2; k++) {
                    int qhk = (k <= dqH) ? qH[k] : 0;
                    int qqk = (k <= dqq) ? qq[k] : 0;
                    q2c[k] = g_ff.sub[qhk][qqk];
                }
                acc += v1 * w_II2[poly_to_idx(q2c, m2)];
            }
            M_22_out[(size_t)ai * (size_t)nc + (size_t)bi] = acc;
        }
    }
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M,
    int k1, const double *BL, int k2, const double *BR,
    double *K_out
) {
    size_t tot = (size_t)nr * (size_t)nc;
    memcpy(K_out, M, tot * sizeof(double));
    if (k1 > 0) {
        double *C = (double *)calloc((size_t)k1 * (size_t)nc, sizeof(double));
        for (int b = 0; b < k1; b++) {
            const double *ub = BL + (size_t)b * (size_t)nr;
            double *cb = C + (size_t)b * (size_t)nc;
            for (int i = 0; i < nr; i++) {
                double u = ub[i];
                const double *mrow = M + (size_t)i * (size_t)nc;
                for (int j = 0; j < nc; j++) cb[j] += u * mrow[j];
            }
        }
        for (int b = 0; b < k1; b++) {
            const double *ub = BL + (size_t)b * (size_t)nr;
            const double *cb = C + (size_t)b * (size_t)nc;
            for (int i = 0; i < nr; i++) {
                double u = ub[i];
                double *krow = K_out + (size_t)i * (size_t)nc;
                for (int j = 0; j < nc; j++) krow[j] -= u * cb[j];
            }
        }
        free(C);
    }
    if (k2 > 0) {
        double *D = (double *)calloc((size_t)nr * (size_t)k2, sizeof(double));
        for (int i = 0; i < nr; i++) {
            const double *krow = K_out + (size_t)i * (size_t)nc;
            double *drow = D + (size_t)i * (size_t)k2;
            for (int c = 0; c < k2; c++) {
                const double *vc = BR + (size_t)c * (size_t)nc;
                double s = 0.0;
                for (int j = 0; j < nc; j++) s += krow[j] * vc[j];
                drow[c] = s;
            }
        }
        for (int i = 0; i < nr; i++) {
            double *krow = K_out + (size_t)i * (size_t)nc;
            const double *drow = D + (size_t)i * (size_t)k2;
            for (int c = 0; c < k2; c++) {
                double dc = drow[c];
                const double *vc = BR + (size_t)c * (size_t)nc;
                for (int j = 0; j < nc; j++) krow[j] -= dc * vc[j];
            }
        }
        free(D);
    }
}

void eval_col_row_frob_c(int nr, int nc, const double *K, double *col_out, double *row_out, double *frob2_out) {
    memset(col_out, 0, (size_t)nc * sizeof(double));
    memset(row_out, 0, (size_t)nr * sizeof(double));
    double f2 = 0.0;
    for (int i = 0; i < nr; i++) {
        const double *krow = K + (size_t)i * (size_t)nc;
        double rs = 0.0;
        for (int j = 0; j < nc; j++) {
            double v = krow[j] * krow[j];
            rs += v;
            col_out[j] += v;
        }
        row_out[i] = rs;
        f2 += rs;
    }
    *frob2_out = f2;
}

void eval_g1_eoff_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *P_list, int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    double *qu_diag_out, double *out_12
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2], n_q1 = q_pows[m1], n_qq = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    int *is_cop_row = (int *)calloc((size_t)nr, sizeof(int));
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d1, P_list[ai], A);
        if (p_xgcd(A, d1, B, d2, g, s, &ds) == 0) is_cop_row[ai] = 1;
    }

    int *q1_qq = (int *)malloc((size_t)n_q1 * sizeof(int));
    int *q1_u = (int *)malloc((size_t)n_q1 * sizeof(int));
    #pragma omp parallel for schedule(static) if(n_q1 >= 2048)
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] == 0.0) { q1_qq[q1i] = -1; q1_u[q1i] = -1; continue; }
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
        idx_to_monic(m1, q1i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
        int qri = poly_to_idx(qr, d2);
        if (is_unit_v[qri]) {
            q1_qq[q1i] = poly_to_idx(qq, m);
            q1_u[q1i] = v_to_u[qri];
        } else {
            q1_qq[q1i] = -1;
            q1_u[q1i] = -1;
        }
    }

    int nnz_u = 0;
    double *u_w1_sum2 = (double *)calloc((size_t)phi, sizeof(double));
    double *u_w1_sum4 = (double *)calloc((size_t)phi, sizeof(double));
    for (int q1i = 0; q1i < n_q1; q1i++) {
        int u = q1_u[q1i];
        if (u >= 0) {
            nnz_u++;
            double w = w_II1[q1i], w2 = w * w;
            u_w1_sum2[u] += w2;
            u_w1_sum4[u] += w2 * w2;
        }
    }

    double f1_unw_sq = 0.0;
    for (int u = 0; u < phi; u++) {
        f1_unw_sq += u_w1_sum2[u] * u_w1_sum2[u] - u_w1_sum4[u];
    }

    int *nz_qq = (int *)malloc((size_t)(nnz_u > 0 ? nnz_u : 1) * sizeof(int));
    int *nz_u = (int *)malloc((size_t)(nnz_u > 0 ? nnz_u : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz_u > 0 ? nnz_u : 1) * sizeof(double));
    int pos = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (q1_u[q1i] >= 0) {
            nz_qq[pos] = q1_qq[q1i];
            nz_u[pos] = q1_u[q1i];
            nz_w1[pos] = w_II1[q1i];
            pos++;
        }
    }
    free(q1_qq); free(q1_u); free(u_w1_sum2); free(u_w1_sum4);

    double *S1_raw = (double *)calloc((size_t)nr * (size_t)phi, sizeof(double));
    double *Row_E0 = (double *)calloc((size_t)nr, sizeof(double));
    double *Row_Et = (double *)calloc((size_t)nr, sizeof(double));
    double *D0_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dtot_u = (double *)calloc((size_t)phi, sizeof(double));
    double inv_phi = 1.0 / (double)phi;
    int nr_cop = 0;

    #pragma omp parallel reduction(+:nr_cop)
    {
        int *qrem_c = (int *)malloc((size_t)phi * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));
        double *l_s1 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_s2 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_D0 = (double *)calloc((size_t)phi, sizeof(double));
        double *l_Dtot = (double *)calloc((size_t)phi, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            if (!is_cop_row[ai]) continue;
            nr_cop += 1;
            int A[24] = {0};
            idx_to_monic(d1, P_list[ai], A);
            for (int u = 0; u < phi; u++) {
                int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
                idx_to_rem(d2, unit_list[u], qr_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qr_c[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                    }
                }
                int dprod = p_deg(prod, d1 + d2);
                p_divmod(prod, dprod, B, d2, qrem, &dqrem, rem, &drem);
                for (int k = 0; k < d1; k++) qrem_c[u * d1 + k] = qrem[k];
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
            for (int idx = 0; idx < nnz_u; idx++) {
                int u = nz_u[idx], qq = nz_qq[idx];
                const int *blo = base_lo + (size_t)qq * (size_t)d1;
                const int *qrm = qrem_c + (size_t)u * (size_t)d1;
                int q2i = base_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                double f = nz_w1[idx] * w_II2[q2i];
                l_s1[u] += f;
                l_s2[u] += f * f;
            }
            double e0 = 0.0, et = 0.0;
            size_t row_off = (size_t)ai * (size_t)phi;
            for (int u = 0; u < phi; u++) {
                double s1 = l_s1[u], s2 = l_s2[u];
                S1_raw[row_off + (size_t)u] = s1;
                l_D0[u] += s2;
                l_Dtot[u] += s1 * s1;
                e0 += s2;
                et += s1 * s1;
            }
            Row_E0[ai] = e0 * inv_phi;
            Row_Et[ai] = et * inv_phi;
        }
        #pragma omp critical
        {
            for (int u = 0; u < phi; u++) { D0_u[u] += l_D0[u]; Dtot_u[u] += l_Dtot[u]; }
        }
        free(qrem_c); free(base_hi); free(base_lo); free(l_s1); free(l_s2); free(l_D0); free(l_Dtot);
    }

    double E_diag_QU = 0.0, E_off_row_QU = 0.0;
    for (int i = 0; i < nr; i++) {
        double qii = 1.0;
        for (int b = 0; b < k1; b++) {
            double ub = BL_flat[(size_t)b * (size_t)nr + (size_t)i];
            qii -= ub * ub;
        }
        if (qu_diag_out) qu_diag_out[i] = qii;
        if (is_cop_row[i]) {
            E_diag_QU += qii * Row_E0[i];
            E_off_row_QU += qii * (Row_Et[i] - Row_E0[i]);
        }
    }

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
    double E_d0 = 0.0, E_dtot = 0.0, E_dqu = 0.0;
    for (int u = 0; u < phi; u++) {
        double sub_q = 0.0;
        for (int b = 0; b < k1; b++) {
            double dv = dot_bu[(size_t)b * (size_t)phi + (size_t)u];
            sub_q += dv * dv;
        }
        E_d0 += D0_u[u];
        E_dtot += Dtot_u[u];
        E_dqu += Dtot_u[u] - sub_q;
    }
    E_d0 *= inv_phi; E_dtot *= inv_phi; E_dqu *= inv_phi;

    out_12[0] = E_d0;
    out_12[1] = E_dtot;
    out_12[2] = E_dqu;
    out_12[3] = E_diag_QU;
    out_12[4] = E_off_row_QU;
    out_12[5] = (E_diag_QU + E_off_row_QU) - E_dqu;
    out_12[6] = f1_unw_sq;
    out_12[7] = (double)nr_cop;

    free(v_to_u); free(is_cop_row); free(nz_qq); free(nz_u); free(nz_w1);
    free(S1_raw); free(Row_E0); free(Row_Et); free(D0_u); free(Dtot_u); free(dot_bu);
}

void eval_woff_matrix_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi, double *out_8
) {
    int q = g_ff.q;
    int m2 = n - d2, m = n - d1 - d2;
    int n_qq = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo = (int *)malloc((size_t)np * (size_t)n_qq * (size_t)d1 * sizeof(int));
    int *Pq_hi = (int *)malloc((size_t)np * (size_t)n_qq * sizeof(int));
    #pragma omp parallel for schedule(static) if(np >= 8)
    for (int pi = 0; pi < np; pi++) {
        int A[24] = {0};
        idx_to_monic(d1, P_cop_list[pi], A);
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
            for (int k = 0; k < d1; k++) Pq_lo[((size_t)pi * (size_t)n_qq + (size_t)qq) * (size_t)d1 + k] = base_p[k];
            int bhi = 0, pw = q_pows[d1];
            for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
            Pq_hi[(size_t)pi * (size_t)n_qq + (size_t)qq] = bhi;
        }
    }

    int *qrem_c = (int *)malloc((size_t)np * (size_t)phi * (size_t)d1 * sizeof(int));
    #pragma omp parallel for schedule(static) if(np >= 8)
    for (int pi = 0; pi < np; pi++) {
        int A[24] = {0};
        idx_to_monic(d1, P_cop_list[pi], A);
        for (int u = 0; u < phi; u++) {
            int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
            idx_to_rem(d2, unit_list[u], qr_c);
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j < d2; j++) if (qr_c[j]) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                }
            }
            p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
            for (int k = 0; k < d1; k++) qrem_c[((size_t)pi * (size_t)phi + (size_t)u) * (size_t)d1 + k] = qrem[k];
        }
    }

    double W_tot = 0.0, W_diag = 0.0, W_triv = 0.0;
    #pragma omp parallel reduction(+:W_tot,W_diag,W_triv)
    {
        double *X_T = (double *)malloc((size_t)np * (size_t)n_qq * sizeof(double));
        double *s_x2 = (double *)malloc((size_t)n_qq * sizeof(double));
        double *s_x4 = (double *)malloc((size_t)n_qq * sizeof(double));
        int *nz_cnt = (int *)malloc((size_t)np * sizeof(int));

        #pragma omp for schedule(dynamic, 1)
        for (int u = 0; u < phi; u++) {
            memset(s_x2, 0, (size_t)n_qq * sizeof(double));
            memset(s_x4, 0, (size_t)n_qq * sizeof(double));
            for (int pi = 0; pi < np; pi++) {
                int cnt = 0;
                double *xrow = X_T + (size_t)pi * (size_t)n_qq;
                double sc = sqrt_cP[pi];
                for (int qq = 0; qq < n_qq; qq++) {
                    const int *blo = Pq_lo + ((size_t)pi * (size_t)n_qq + (size_t)qq) * (size_t)d1;
                    const int *qrm = qrem_c + ((size_t)pi * (size_t)phi + (size_t)u) * (size_t)d1;
                    int q2i = Pq_hi[(size_t)pi * (size_t)n_qq + (size_t)qq], pw = 1;
                    for (int k = 0; k < d1; k++) {
                        q2i += g_ff.sub[blo[k]][qrm[k]] * pw;
                        pw *= q;
                    }
                    double xv = sc * w_II2[q2i];
                    xrow[qq] = xv;
                    if (xv != 0.0) {
                        cnt++;
                        double x2 = xv * xv;
                        s_x2[qq] += x2;
                        s_x4[qq] += x2 * x2;
                    }
                }
                nz_cnt[pi] = cnt;
            }
            double sub4_tot = 0.0, sub4_diag = 0.0;
            for (int qq = 0; qq < n_qq; qq++) {
                sub4_tot += s_x2[qq] * s_x2[qq];
                sub4_diag += s_x4[qq];
            }
            double wt_r = 0.0, wd_r = 0.0, wtr_r = 0.0;
            for (int p1 = 0; p1 < np; p1++) {
                if (nz_cnt[p1] == 0) continue;
                const double *x1r = X_T + (size_t)p1 * (size_t)n_qq;
                double d_ca = 0.0;
                for (int qq = 0; qq < n_qq; qq++) d_ca += x1r[qq] * x1r[qq];
                wt_r += d_ca * d_ca;
                wd_r += d_ca * d_ca;
                for (int p2 = p1 + 1; p2 < np; p2++) {
                    if (nz_cnt[p2] == 0) continue;
                    const double *x2r = X_T + (size_t)p2 * (size_t)n_qq;
                    double ca = 0.0, cb = 0.0;
                    #pragma omp simd reduction(+:ca,cb)
                    for (int qq = 0; qq < n_qq; qq++) {
                        double x1 = x1r[qq], x2 = x2r[qq];
                        ca += x1 * x2;
                        cb += fabs(x1 * x2);
                    }
                    wt_r += 2.0 * ca * ca;
                    wtr_r += 2.0 * cb * cb;
                }
            }
            W_tot += wt_r - sub4_tot;
            W_diag += wd_r - sub4_diag;
            W_triv += wtr_r - (sub4_tot - sub4_diag);
        }
        free(X_T); free(s_x2); free(s_x4); free(nz_cnt);
    }

    out_8[0] = W_tot;
    out_8[1] = W_diag;
    out_8[2] = W_tot - W_diag;
    out_8[3] = W_triv;

    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}

/*
 * Fast Hybrid CS_{(Q_1', a_2 / b_2)} + Sigma_inner(X) Strata + Analytic
 * t-Shift Congruence Bound B_{an, G1} Evaluator.
 *
 * cut_mode: 0 -> X=b2 iff da > m; 1 -> X=b2 iff da > m2/2.
 * Per-da outputs (length 16 arrays):
 *   out_da_woff, out_da_cs_a2, out_da_cs_b2,
 *   out_da_s_eq_eqt, out_da_s_eq_neqt, out_da_s_diffp2,
 *   out_da_s_diffp2_eqt, out_da_s_diffp2_neqt,
 *   out_da_ban_soth, out_da_ban_max_cong, out_da_ban_avg_cong,
 *   out_da_s_p1eq, out_da_s_p1neq.
 */
void eval_hybrid_cs_and_ban_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi,
    int U2, int V2, const double *c_II2_all, const int32_t *lam2_all,
    int cut_mode, int do_ban, int do_p1_split,
    double *out_summary_8,
    double *out_da_woff, double *out_da_cs_a2, double *out_da_cs_b2,
    double *out_da_s_eq_eqt, double *out_da_s_eq_neqt, double *out_da_s_diffp2,
    double *out_da_s_diffp2_eqt, double *out_da_s_diffp2_neqt,
    double *out_da_ban_soth, double *out_da_ban_max_cong, double *out_da_ban_avg_cong,
    double *out_da_s_p1eq, double *out_da_s_p1neq
) {
    int q = g_ff.q;
    int m2 = n - d2, m = n - d1 - d2;
    int n_qq = q_pows[m], n_q2 = q_pows[m2];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo = (int *)malloc((size_t)np * (size_t)n_qq * (size_t)d1 * sizeof(int));
    int *Pq_hi = (int *)malloc((size_t)np * (size_t)n_qq * sizeof(int));
    #pragma omp parallel for schedule(static) if(np >= 8)
    for (int pi = 0; pi < np; pi++) {
        int A[24] = {0};
        idx_to_monic(d1, P_cop_list[pi], A);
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
            for (int k = 0; k < d1; k++) Pq_lo[((size_t)pi * (size_t)n_qq + (size_t)qq) * (size_t)d1 + k] = base_p[k];
            int bhi = 0, pw = q_pows[d1];
            for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
            Pq_hi[(size_t)pi * (size_t)n_qq + (size_t)qq] = bhi;
        }
    }

    int *qrem_c = (int *)malloc((size_t)np * (size_t)phi * (size_t)d1 * sizeof(int));
    #pragma omp parallel for schedule(static) if(np >= 8)
    for (int pi = 0; pi < np; pi++) {
        int A[24] = {0};
        idx_to_monic(d1, P_cop_list[pi], A);
        for (int u = 0; u < phi; u++) {
            int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
            idx_to_rem(d2, unit_list[u], qr_c);
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j < d2; j++) if (qr_c[j]) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                }
            }
            p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
            for (int k = 0; k < d1; k++) qrem_c[((size_t)pi * (size_t)phi + (size_t)u) * (size_t)d1 + k] = qrem[k];
        }
    }

    int da_lo = U2 + 1, da_hi = m2 - V2 - 1;
    if (da_hi < da_lo) { da_lo = 1; da_hi = 0; }
    for (int i = 0; i < 16; i++) {
        out_da_woff[i] = 0.0; out_da_cs_a2[i] = 0.0; out_da_cs_b2[i] = 0.0;
        out_da_s_eq_eqt[i] = 0.0; out_da_s_eq_neqt[i] = 0.0; out_da_s_diffp2[i] = 0.0;
        out_da_s_diffp2_eqt[i] = 0.0; out_da_s_diffp2_neqt[i] = 0.0;
        out_da_ban_soth[i] = 0.0; out_da_ban_max_cong[i] = 0.0; out_da_ban_avg_cong[i] = 0.0;
        out_da_s_p1eq[i] = 0.0; out_da_s_p1neq[i] = 0.0;
    }

    double sum_soth2_exact = 0.0;
    int soth2_done = 0;

    if (da_lo <= da_hi) {
        double inv_m2 = 1.0 / (double)m2;
        int d_cut = (cut_mode == 0) ? m : (m2 / 2);

        for (int da = da_lo; da <= da_hi; da++) {
            int db = m2 - da;
            int n_a2 = q_pows[da], n_b2 = q_pows[db];
            int use_b2 = (da > d_cut) ? 1 : 0;
            int n_X = use_b2 ? n_b2 : n_a2;

            int *q2_cnt = (int *)calloc((size_t)n_q2, sizeof(int));
            double sum_a2_sq = 0.0, sum_b2_sq = 0.0;
            for (int ai = 0; ai < n_a2; ai++) {
                double ca = c_II2_all[n_a2 + ai];
                if (ca == 0.0) continue;
                double aw = -ca * inv_m2;
                sum_a2_sq += aw * aw;
                int ac[24]; idx_to_monic(da, ai, ac);
                for (int bi = 0; bi < n_b2; bi++) {
                    if (!lam2_all[n_b2 + bi]) continue;
                    int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
                    q2_cnt[q2i]++;
                }
            }
            for (int bi = 0; bi < n_b2; bi++) {
                int lb = (int)lam2_all[n_b2 + bi];
                if (!lb) continue;
                double bw = -(double)lb * inv_m2;
                sum_b2_sq += bw * bw;
            }
            double sum_X_sq = use_b2 ? sum_b2_sq : sum_a2_sq;

            int *q2_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
            q2_off[0] = 0;
            for (int q2i = 0; q2i < n_q2; q2i++) q2_off[q2i + 1] = q2_off[q2i] + q2_cnt[q2i];
            int tot_f = q2_off[n_q2];
            int *f_aidx = (int *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(int));
            int *f_bidx = (int *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(int));
            double *f_ca = (double *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(double));
            double *f_lb = (double *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(double));
            int *q2_cur = (int *)calloc((size_t)n_q2, sizeof(int));
            for (int ai = 0; ai < n_a2; ai++) {
                double ca = c_II2_all[n_a2 + ai];
                if (ca == 0.0) continue;
                int ac[24]; idx_to_monic(da, ai, ac);
                for (int bi = 0; bi < n_b2; bi++) {
                    int lb = (int)lam2_all[n_b2 + bi];
                    if (!lb) continue;
                    int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
                    int pos = q2_off[q2i] + q2_cur[q2i]++;
                    f_aidx[pos] = ai;
                    f_bidx[pos] = bi;
                    f_ca[pos] = ca;
                    f_lb[pos] = (double)lb;
                }
            }
            free(q2_cnt); free(q2_cur);

            double woff_da = 0.0, sum_q1_wt = 0.0, cs_a2_f2 = 0.0, cs_b2_f2 = 0.0;
            double s_eq_eqt = 0.0, s_eq_neqt = 0.0, s_diffp2 = 0.0, s_diffp2_eqt = 0.0, s_diffp2_neqt = 0.0;
            double ban_soth_f2 = 0.0, max_cong = 0.0, loc_soth2 = 0.0;
            double s_p1eq = 0.0, s_p1neq = 0.0;
            int need_soth2 = (!soth2_done);

            #pragma omp parallel reduction(+:woff_da,sum_q1_wt,cs_a2_f2,cs_b2_f2,s_eq_eqt,s_eq_neqt,s_diffp2,s_diffp2_eqt,s_diffp2_neqt,ban_soth_f2,loc_soth2,s_p1eq,s_p1neq) reduction(max:max_cong)
            {
                int *Q2_mat = (int *)malloc((size_t)n_qq * (size_t)np * sizeof(int));
                double *X = (double *)malloc((size_t)n_qq * (size_t)np * sizeof(double));
                double *Sp = (double *)malloc((size_t)n_qq * (size_t)n_qq * sizeof(double));
                int *nz_list = (int *)malloc((size_t)n_qq * (size_t)np * sizeof(int));
                int *nz_cnt = (int *)malloc((size_t)n_qq * sizeof(int));
                double *acc_a = (double *)calloc((size_t)n_a2, sizeof(double));
                double *acc_b = (double *)calloc((size_t)n_b2, sizeof(double));
                int *touched_a = (int *)malloc((size_t)n_a2 * sizeof(int));
                int *in_ta = (int *)calloc((size_t)n_a2, sizeof(int));
                int *touched_b = (int *)malloc((size_t)n_b2 * sizeof(int));
                int *in_tb = (int *)calloc((size_t)n_b2, sizeof(int));

                /* Data structures for O(|L(xi)|) exact strata & B_an */
                int max_ent = np * n_qq * 2 + 16;
                int *x_head = do_ban ? (int *)malloc((size_t)n_X * sizeof(int)) : NULL;
                int *e_next = do_ban ? (int *)malloc((size_t)max_ent * sizeof(int)) : NULL;
                int *e_p2 = do_ban ? (int *)malloc((size_t)max_ent * sizeof(int)) : NULL;
                int *e_q2 = do_ban ? (int *)malloc((size_t)max_ent * sizeof(int)) : NULL;
                double *e_wa = do_ban ? (double *)malloc((size_t)max_ent * sizeof(double)) : NULL;
                double *e_sa = do_ban ? (double *)malloc((size_t)max_ent * sizeof(double)) : NULL;
                double *p2_ws = do_ban ? (double *)calloc((size_t)np, sizeof(double)) : NULL;
                double *p2_ws2 = do_ban ? (double *)calloc((size_t)np, sizeof(double)) : NULL;
                double *p2_absw = do_ban ? (double *)calloc((size_t)np, sizeof(double)) : NULL;
                int *p2_cnt = do_ban ? (int *)calloc((size_t)np, sizeof(int)) : NULL;
                int *p2_tch = do_ban ? (int *)malloc((size_t)np * sizeof(int)) : NULL;
                int *p2_in = do_ban ? (int *)calloc((size_t)np, sizeof(int)) : NULL;
                double *q2_ws = do_ban ? (double *)calloc((size_t)n_qq, sizeof(double)) : NULL;
                int *q2_tch = do_ban ? (int *)malloc((size_t)n_qq * sizeof(int)) : NULL;
                int *q2_in = do_ban ? (int *)calloc((size_t)n_qq, sizeof(int)) : NULL;
                double *entry_cong = do_ban ? (double *)malloc((size_t)(np * n_qq) * sizeof(double)) : NULL;
                double *phi_p1 = (do_ban && do_p1_split) ? (double *)calloc((size_t)np, sizeof(double)) : NULL;

                if (do_ban) for (int xi = 0; xi < n_X; xi++) x_head[xi] = -1;

                #pragma omp for schedule(dynamic, 1)
                for (int u = 0; u < phi; u++) {
                    for (int qq = 0; qq < n_qq; qq++) {
                        sum_q1_wt += 1.0;
                        int cnt = 0;
                        for (int pi = 0; pi < np; pi++) {
                            const int *blo = Pq_lo + ((size_t)pi * (size_t)n_qq + (size_t)qq) * (size_t)d1;
                            const int *qrm = qrem_c + ((size_t)pi * (size_t)phi + (size_t)u) * (size_t)d1;
                            int q2i = Pq_hi[(size_t)pi * (size_t)n_qq + (size_t)qq], pw = 1;
                            for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                            Q2_mat[qq * np + pi] = q2i;
                            double xv = sqrt_cP[pi] * w_II2[q2i];
                            X[qq * np + pi] = xv;
                            if (xv != 0.0) nz_list[qq * np + (cnt++)] = pi;
                        }
                        nz_cnt[qq] = cnt;
                    }

                    for (int q1 = 0; q1 < n_qq; q1++) {
                        double *sprow = Sp + (size_t)q1 * (size_t)n_qq;
                        int c1 = nz_cnt[q1];
                        const int *nl1 = nz_list + (size_t)q1 * (size_t)np;
                        const double *x1 = X + (size_t)q1 * (size_t)np;
                        for (int q2 = 0; q2 < n_qq; q2++) {
                            double s = 0.0;
                            const double *x2 = X + (size_t)q2 * (size_t)np;
                            for (int k = 0; k < c1; k++) {
                                int pi = nl1[k];
                                s += x1[pi] * x2[pi];
                            }
                            sprow[q2] = s;
                        }
                    }

                    for (int q1 = 0; q1 < n_qq; q1++) {
                        int n_ta = 0, n_tb = 0;
                        int n_ent = 0;
                        int c1 = nz_cnt[q1];
                        const int *nl1 = nz_list + (size_t)q1 * (size_t)np;
                        const double *x1 = X + (size_t)q1 * (size_t)np;
                        const double *sprow = Sp + (size_t)q1 * (size_t)n_qq;
                        if (do_ban) memset(entry_cong, 0, (size_t)(np * n_qq) * sizeof(double));

                        if (need_soth2) {
                            for (int q2 = 0; q2 < n_qq; q2++) {
                                if (q2 == q1) continue;
                                double stot = sprow[q2];
                                for (int pi2 = 0; pi2 < np; pi2++) {
                                    double soth = stot - X[q1 * np + pi2] * X[q2 * np + pi2];
                                    loc_soth2 += soth * soth;
                                }
                            }
                        }

                        for (int k = 0; k < c1; k++) {
                            int pi2 = nl1[k];
                            double wb2_sq = x1[pi2];
                            double wb2_full = c_P[pi2] * w_II2[Q2_mat[q1 * np + pi2]];
                            for (int q2 = 0; q2 < n_qq; q2++) {
                                if (q2 == q1) continue;
                                int j2 = Q2_mat[q2 * np + pi2];
                                int fs = q2_off[j2], fe = q2_off[j2 + 1];
                                if (fs == fe) continue;
                                double x2_sh = X[q2 * np + pi2];
                                double s_other = sprow[q2] - wb2_sq * x2_sh;
                                double mult = wb2_full * s_other;
                                for (int fp = fs; fp < fe; fp++) {
                                    int ai = f_aidx[fp], bi = f_bidx[fp];
                                    double ca = f_ca[fp], lb = f_lb[fp];
                                    if (!in_ta[ai]) { in_ta[ai] = 1; touched_a[n_ta++] = ai; }
                                    if (!in_tb[bi]) { in_tb[bi] = 1; touched_b[n_tb++] = bi; }
                                    acc_a[ai] += mult * lb;
                                    acc_b[bi] += mult * ca;
                                    if (do_ban) {
                                        int xi = use_b2 ? bi : ai;
                                        double wy = use_b2 ? ca : lb;
                                        e_p2[n_ent] = pi2;
                                        e_q2[n_ent] = q2;
                                        e_wa[n_ent] = wb2_full * wy;
                                        e_sa[n_ent] = s_other;
                                        e_next[n_ent] = x_head[xi];
                                        x_head[xi] = n_ent;
                                        n_ent++;
                                    }
                                }
                            }
                        }

                        for (int tk = 0; tk < n_ta; tk++) {
                            int ai = touched_a[tk];
                            double v = acc_a[ai];
                            double aw = -c_II2_all[n_a2 + ai] * inv_m2;
                            woff_da += aw * v;
                            cs_a2_f2 += v * v;
                            acc_a[ai] = 0.0;
                            in_ta[ai] = 0;
                        }
                        for (int tk = 0; tk < n_tb; tk++) {
                            int bi = touched_b[tk];
                            double v = acc_b[bi];
                            cs_b2_f2 += v * v;
                            acc_b[bi] = 0.0;
                            in_tb[bi] = 0;
                        }

                        if (do_ban) {
                            int nt_x = use_b2 ? n_tb : n_ta; /* already cleared above, iterate via touched or check n_X */
                            /* Actually we can just walk touched_a / touched_b if we didn't clear, or save touched_x! */
                            /* Since we already have touched_b / touched_a, let's read x_head using touched_b or touched_a BEFORE? */
                            /* Note touched_a / touched_b arrays still hold the touched indices! */
                            const int *tx_arr = use_b2 ? touched_b : touched_a;
                            /* Wait: n_tb or n_ta was set before loops; we just use a separate loop on n_ent or tx_arr */
                            /* Wait: in_tb/in_ta were cleared, NOT touched_b/touched_a contents! */
                            /*Wait: if use_b2==1, we need count n_tb! Let's save n_tx */
                            int n_tx = 0;
                            /* Wait: n_ta and n_tb are still intact! */
                            n_tx = use_b2 ? n_tb : n_ta;
                            for (int tk = 0; tk < n_tx; tk++) {
                                int xi = tx_arr[tk];
                                double tot_ws = 0.0, tot_absw = 0.0, sum_eq_only = 0.0;
                                int np2_t = 0, nq2_t = 0;
                                for (int eid = x_head[xi]; eid != -1; eid = e_next[eid]) {
                                    int p2 = e_p2[eid], q2 = e_q2[eid];
                                    double wa = e_wa[eid], sa = e_sa[eid];
                                    double ws = wa * sa;
                                    tot_ws += ws;
                                    tot_absw += fabs(wa);
                                    if (!p2_in[p2]) { p2_in[p2] = 1; p2_tch[np2_t++] = p2; }
                                    p2_ws[p2] += ws;
                                    p2_ws2[p2] += ws * ws;
                                    p2_cnt[p2] += 1;
                                    p2_absw[p2] += fabs(wa);
                                    if (!q2_in[q2]) { q2_in[q2] = 1; q2_tch[nq2_t++] = q2; }
                                    q2_ws[q2] += ws;
                                    s_eq_eqt += ws * ws;
                                    sum_eq_only += ws * ws;
                                }
                                double sum_p2ws2 = 0.0, loc_eq_neqt = 0.0;
                                for (int pk = 0; pk < np2_t; pk++) {
                                    int p2 = p2_tch[pk];
                                    sum_p2ws2 += p2_ws[p2] * p2_ws[p2];
                                    if (p2_cnt[p2] >= 2) {
                                        loc_eq_neqt += p2_ws[p2] * p2_ws[p2] - p2_ws2[p2];
                                    }
                                }
                                double loc_eq_t_all = 0.0;
                                for (int qk = 0; qk < nq2_t; qk++) {
                                    int q2 = q2_tch[qk];
                                    loc_eq_t_all += q2_ws[q2] * q2_ws[q2];
                                    q2_ws[q2] = 0.0;
                                    q2_in[q2] = 0;
                                }
                                for (int eid = x_head[xi]; eid != -1; eid = e_next[eid]) {
                                    int p2 = e_p2[eid], q2 = e_q2[eid];
                                    double wa = e_wa[eid], sa = e_sa[eid], awa = fabs(wa);
                                    double w_eq = awa * awa;
                                    double w_neq_t = awa * (p2_absw[p2] - awa);
                                    double w_dp2 = awa * (tot_absw - p2_absw[p2]);
                                    double w_tot_e = w_eq + w_neq_t + w_dp2;
                                    ban_soth_f2 += (sa * sa) * w_tot_e;
                                    entry_cong[p2 * n_qq + q2] += w_tot_e;
                                }
                                double loc_dp2 = tot_ws * tot_ws - sum_p2ws2;
                                double loc_dp2_eqt = loc_eq_t_all - sum_eq_only;
                                s_eq_neqt += loc_eq_neqt;
                                s_diffp2 += loc_dp2;
                                s_diffp2_eqt += loc_dp2_eqt;
                                s_diffp2_neqt += (loc_dp2 - loc_dp2_eqt);

                                if (do_p1_split) {
                                    for (int pi1 = 0; pi1 < np; pi1++) {
                                        double w1_q1 = sqrt_cP[pi1] * w_II2[Q2_mat[q1 * np + pi1]];
                                        if (w1_q1 == 0.0) continue;
                                        double acc_p1 = 0.0;
                                        for (int eid = x_head[xi]; eid != -1; eid = e_next[eid]) {
                                            int p2 = e_p2[eid], q2 = e_q2[eid];
                                            if (p2 == pi1) continue;
                                            acc_p1 += e_wa[eid] * sqrt_cP[pi1] * w_II2[Q2_mat[q2 * np + pi1]];
                                        }
                                        double phi_v = w1_q1 * acc_p1;
                                        s_p1eq += phi_v * phi_v;
                                    }
                                }

                                for (int pk = 0; pk < np2_t; pk++) {
                                    int p2 = p2_tch[pk];
                                    p2_ws[p2] = 0.0;
                                    p2_ws2[p2] = 0.0;
                                    p2_absw[p2] = 0.0;
                                    p2_cnt[p2] = 0;
                                    p2_in[p2] = 0;
                                }
                                x_head[xi] = -1;
                            }
                            for (int idx_e = 0; idx_e < np * n_qq; idx_e++) {
                                if (entry_cong[idx_e] > max_cong) max_cong = entry_cong[idx_e];
                            }
                        }
                    }
                }
                free(Q2_mat); free(X); free(Sp); free(nz_list); free(nz_cnt);
                free(acc_a); free(acc_b); free(touched_a); free(in_ta); free(touched_b); free(in_tb);
                if (do_ban) {
                    free(x_head); free(e_next); free(e_p2); free(e_q2); free(e_wa); free(e_sa);
                    free(p2_ws); free(p2_ws2); free(p2_absw); free(p2_cnt); free(p2_tch); free(p2_in);
                    free(q2_ws); free(q2_tch); free(q2_in); free(entry_cong);
                    if (phi_p1) free(phi_p1);
                }
            }

            if (need_soth2) {
                sum_soth2_exact = loc_soth2;
                soth2_done = 1;
            }
            double pref = sum_q1_wt * sum_X_sq;
            out_da_woff[da] = woff_da;
            out_da_cs_a2[da] = sqrt(sum_q1_wt * sum_a2_sq * cs_a2_f2);
            out_da_cs_b2[da] = sqrt(sum_q1_wt * sum_b2_sq * cs_b2_f2);
            if (do_ban) {
                out_da_s_eq_eqt[da] = pref * s_eq_eqt;
                out_da_s_eq_neqt[da] = pref * s_eq_neqt;
                out_da_s_diffp2[da] = pref * s_diffp2;
                out_da_s_diffp2_eqt[da] = pref * s_diffp2_eqt;
                out_da_s_diffp2_neqt[da] = pref * s_diffp2_neqt;
                out_da_ban_soth[da] = sqrt(pref * ban_soth_f2);
                out_da_ban_max_cong[da] = pref * max_cong * sum_soth2_exact;
                out_da_ban_avg_cong[da] = (sum_soth2_exact > 0.0) ? (ban_soth_f2 / sum_soth2_exact) : 0.0;
                if (do_p1_split) {
                    double tot_sigma = use_b2 ? cs_b2_f2 : cs_a2_f2;
                    out_da_s_p1eq[da] = pref * s_p1eq;
                    out_da_s_p1neq[da] = pref * (tot_sigma - s_p1eq);
                }
            }
            free(q2_off); free(f_aidx); free(f_bidx); free(f_ca); free(f_lb);
        }
    }

    double tot_woff = 0.0, tot_a2 = 0.0, tot_b2 = 0.0, tot_hyb_m = 0.0, tot_hyb_half = 0.0;
    double tot_ban_soth = 0.0, tot_ban_max = 0.0, tot_p1eq = 0.0;
    for (int da = da_lo; da <= da_hi; da++) {
        tot_woff += out_da_woff[da];
        tot_a2 += out_da_cs_a2[da];
        tot_b2 += out_da_cs_b2[da];
        tot_hyb_m += (da > m) ? out_da_cs_b2[da] : out_da_cs_a2[da];
        tot_hyb_half += (da > m2 / 2) ? out_da_cs_b2[da] : out_da_cs_a2[da];
        tot_ban_soth += out_da_ban_soth[da];
        tot_ban_max += sqrt(fmax(0.0, out_da_ban_max_cong[da]));
        tot_p1eq += sqrt(fmax(0.0, out_da_s_p1eq[da]));
    }
    out_summary_8[0] = tot_woff;
    out_summary_8[1] = tot_a2;
    out_summary_8[2] = tot_b2;
    out_summary_8[3] = tot_hyb_m;
    out_summary_8[4] = tot_hyb_half;
    out_summary_8[5] = tot_ban_soth;
    out_summary_8[6] = tot_ban_max;
    out_summary_8[7] = sum_soth2_exact;
    (void)tot_p1eq;

    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}
"""


# ---------------------------------------------------------------------------
# Section 2: FiniteFieldPy, Utilities, & C99/OpenMP Engine Wrapper
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    k = 5
    while k * k <= n:
        if n % k == 0 or n % (k + 2) == 0:
            return False
        k += 6
    return True


def prime_base(q: int) -> int:
    for p in range(2, int(math.isqrt(q)) + 2):
        if q % p == 0:
            while q % p == 0:
                q //= p
            return p if q == 1 else 0
    return q


def odd_qs_up_to(bound: int) -> List[int]:
    return [q for q in range(3, bound + 1, 2) if prime_base(q) > 0]


def pi_q_exact(q: int, d: int) -> int:
    total = 0
    for k in range(1, d + 1):
        if d % k != 0:
            continue
        m_val = d // k
        tmp = m_val
        mu = 1
        p = 2
        while p * p <= tmp:
            if tmp % p == 0:
                tmp //= p
                if tmp % p == 0:
                    mu = 0
                    break
                mu = -mu
            p += 1
        if tmp > 1 and mu != 0:
            mu = -mu
        total += mu * (q ** k)
    return total // d


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    u, v = exp_frac.numerator, exp_frac.denominator
    lhs_log = v * (p - 1) * math.log2(q_val)
    rhs_log = u * p * math.log2(base_int)
    if rhs_log < lhs_log - 1e-6:
        return True, 0, 1
    if rhs_log > lhs_log + 1e-6:
        return False, 1, 0
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


def check_power_2_asym(q_val: int, exp_frac: Fraction, base_int: int = 2) -> bool:
    u, v = exp_frac.numerator, exp_frac.denominator
    return (base_int ** u) < (q_val ** v)


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    r = Fraction(3, 4) / (1 - M)
    if r <= 1:
        rhs = 2 ** (2 * p)
        lhs = q_val ** (p - 1)
        return (rhs < lhs), rhs, lhs
    if r > 2:
        return False, 1, 0
    u, v = r.numerator, r.denominator
    rhs = 3 ** ((2 * u - v) * 2 * p)
    lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
    return (rhs < lhs), rhs, lhs


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den if den > 1e-30 else 0.0


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
        else:
            p = prime_base(q)
            a = int(round(math.log(q, p)))
            assert p ** a == q
            self.p, self.a = p, a
            irred = self._find_irred(p, a)
            elems = []
            for x in range(q):
                c, tmp = [], x
                for _ in range(a):
                    c.append(tmp % p)
                    tmp //= p
                elems.append(c)

            def to_int(c: Sequence[int]) -> int:
                v, pw = 0, 1
                for ci in c:
                    v += (ci % p) * pw
                    pw *= p
                return v

            def mul_mod(c1: Sequence[int], c2: Sequence[int]) -> int:
                prod = [0] * (2 * a)
                for i, v1 in enumerate(c1):
                    for j, v2 in enumerate(c2):
                        prod[i + j] = (prod[i + j] + v1 * v2) % p
                for deg in range(2 * a - 1, a - 1, -1):
                    coef = prod[deg]
                    if coef:
                        sh = deg - a
                        for k in range(a + 1):
                            prod[sh + k] = (prod[sh + k] - coef * irred[k]) % p
                return to_int(prod[:a])

            self.add = [[to_int([(elems[i][k] + elems[j][k]) % p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.sub = [[to_int([(elems[i][k] - elems[j][k]) % p for k in range(a)]) for j in range(q)] for i in range(q)]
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
            c, t = [], idx
            for _ in range(a):
                c.append(t % p)
                t //= p
            f = c + [1]
            if f[0] == 0:
                continue
            ok = True
            for d in range(1, a // 2 + 1):
                for j in range(p ** d):
                    gc, tj = [], j
                    for _ in range(d):
                        gc.append(tj % p)
                        tj //= p
                    if not pmod(f, gc + [1]):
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
        return self.poly_strip([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            if va:
                for j, vb in enumerate(b):
                    if vb:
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

    def poly_powmod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        b = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, b), mod_p)[1]
            e >>= 1
            if e > 0:
                b = self.poly_divmod(self.poly_mul(b, b), mod_p)[1]
        return res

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
        degs: List[int] = []
        xp = self.poly_divmod([0, 1], rem)[1]
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = self.poly_powmod(xp, self.q, rem)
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
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % self.q
            x //= self.q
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


class B114HybridEngine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp239_c_")
        src_path = os.path.join(self._tmpdir, "eng239.c")
        dll_path = os.path.join(self._tmpdir, "eng239.dll")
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
        self._wmod_cache: Dict[Tuple[int, int, int, int, str], Any] = {}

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
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_slice_exact_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.build_deflated_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p]
        L.eval_col_row_frob_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p]
        L.eval_g1_eoff_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, d_p, i_p, i_p, ctypes.c_int, d_p, d_p,
        ]
        L.eval_woff_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_hybrid_cs_and_ban_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, i32_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p,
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
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II}
        self._vgh_cache[key] = res
        return res

    def get_weight_variant(self, q: int, Y: int, U: int, V: int, kind: str) -> Any:
        key = (q, Y, U, V, kind)
        if key in self._wmod_cache:
            return self._wmod_cache[key]
        vg = self.get_vaughan_weights(q, Y, U, V)
        nY = vg["nY"]
        if kind == "wII":
            arr = vg["w_II"]
        elif kind == "abs":
            arr = (ctypes.c_double * nY)(*[abs(vg["w_II"][i]) for i in range(nY)])
        elif kind == "one":
            arr = (ctypes.c_double * nY)(*([1.0] * nY))
        else:
            raise ValueError(f"Unknown weight kind {kind}")
        self._wmod_cache[key] = arr
        return arr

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
# Section 3: Projectors, Targets & Evaluators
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
                    cand = [c0, c1, c2] + [0] * (n - 4) + [c_hi, two]
                    if ff.poly_deriv(cand) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(cand)):
                        return cand
    return [1, 1] + [0] * (n - 2) + [two]


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    two = 2 % ff.p
    return [0] * n + [two]


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    two = 2 % ff.p
    qp = sv["q_pows"]
    f = [1]
    for dp in (1, 2):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                p_c = ff.monic_to_coeffs(dp, idx)
                while len(f) - 1 + dp <= n:
                    f = ff.poly_mul(f, p_c)
                break
        if len(f) - 1 == n:
            break
    while len(f) - 1 < n:
        f = ff.poly_mul(f, [0, 1])
    return [ff.mul[two][c] for c in f[: n + 1]]


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    H = [two]
    for s in range(q):
        H = ff.poly_mul(H, [ff.neg[s], 1])
    if len(H) - 1 > n:
        H = [two] + [0] * n
        H[n] = two
        return H
    while len(H) - 1 < n:
        H = ff.poly_mul(H, [0, 1])
    return H


def unit_residues_for_Pp(ff: FiniteFieldPy, sv: Dict[str, Any], d2: int, pp_idx: int) -> Tuple[List[int], List[int], List[int]]:
    n_v = sv["q_pows"][d2]
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    is_unit = [0] * n_v
    for v in range(1, n_v):
        vp = ff.rem_idx_to_poly(v, d2)
        if vp and ff.poly_gcd(vp, Pp) == [1]:
            is_unit[v] = 1
    unit_vs = [v for v in range(n_v) if is_unit[v]]
    return Pp, is_unit, unit_vs


def solve_boot_r(k_boot: float) -> float:
    """Solve R - 1 <= k_boot * sqrt(R) for sqrt(R) >= 1, returning R."""
    if k_boot <= 0.0:
        return 1.0
    sr = 0.5 * (k_boot + math.sqrt(k_boot * k_boot + 4.0))
    return sr * sr


def eval_col_b114(
    eng: B114HybridEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, vg2: Dict[str, Any] | None,
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    do_hybrid: bool = True, cut_mode: int = 0, do_ban: bool = True, do_p1_split: bool = False,
) -> Dict[str, Any]:
    q = ff.q
    m2 = n - d2
    nr = len(P_list)
    k1 = len(b1)
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(unit_vs)

    qu_diag = (ctypes.c_double * nr)()
    out_12 = (ctypes.c_double * 12)()
    c_P = (ctypes.c_int * nr)(*P_list)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    eng.lib.eval_g1_eoff_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_arr,
        nr, c_P, k1, pack_c_basis(k1, nr, b1),
        c_isu, c_uvs, phi, qu_diag, out_12,
    )
    g1v = [float(out_12[i]) for i in range(8)]
    E_d0, E_dtot, E_dqu, E_diag_QU, E_off_row_QU, E_PU_off, f1_unw_sq, nr_cop_f = g1v

    P_cop_idx: List[int] = []
    c_P_cop: List[float] = []
    for i, pidx in enumerate(P_list):
        if ff.poly_gcd(ff.monic_to_coeffs(d1, pidx), Pp) == [1] and float(qu_diag[i]) > 1e-12:
            P_cop_idx.append(pidx)
            c_P_cop.append(float(qu_diag[i]))

    np_cop = len(P_cop_idx)
    c_Pcop_arr = (ctypes.c_int * max(1, np_cop))(*P_cop_idx) if np_cop > 0 else (ctypes.c_int * 1)(0)
    c_cP_arr = (ctypes.c_double * max(1, np_cop))(*c_P_cop) if np_cop > 0 else (ctypes.c_double * 1)(0.0)

    out_8w = (ctypes.c_double * 8)()
    if np_cop > 0:
        eng.lib.eval_woff_matrix_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], w2_arr,
            np_cop, c_Pcop_arr, c_cP_arr, c_uvs, phi, out_8w,
        )
    W_tot, W_diag, W_off, W_triv = [float(out_8w[i]) for i in range(4)]

    da_woff = [0.0] * 16
    da_cs_a2 = [0.0] * 16
    da_cs_b2 = [0.0] * 16
    da_s_eq_eqt = [0.0] * 16
    da_s_eq_neqt = [0.0] * 16
    da_s_diffp2 = [0.0] * 16
    da_s_diffp2_eqt = [0.0] * 16
    da_s_diffp2_neqt = [0.0] * 16
    da_ban_soth = [0.0] * 16
    da_ban_max = [0.0] * 16
    da_ban_avg = [0.0] * 16
    da_s_p1eq = [0.0] * 16
    da_s_p1neq = [0.0] * 16
    sum_da_woff = cs_a2_tot = cs_b2_tot = cs_hyb_m = cs_hyb_half = ban_soth_tot = ban_max_tot = sum_soth2_exact = 0.0

    if do_hybrid and vg2 is not None and np_cop > 0:
        os8 = (ctypes.c_double * 8)()
        arrs = [(ctypes.c_double * 16)() for _ in range(13)]
        eng.lib.eval_hybrid_cs_and_ban_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], w2_arr,
            np_cop, c_Pcop_arr, c_cP_arr, c_uvs, phi,
            vg2["U"], vg2["V"], vg2["c_II"], sv["lam"],
            cut_mode, 1 if do_ban else 0, 1 if do_p1_split else 0,
            os8, *arrs,
        )
        sum_da_woff, cs_a2_tot, cs_b2_tot, cs_hyb_m, cs_hyb_half, ban_soth_tot, ban_max_tot, sum_soth2_exact = [
            float(os8[i]) for i in range(8)
        ]
        da_woff = [float(arrs[0][i]) for i in range(16)]
        da_cs_a2 = [float(arrs[1][i]) for i in range(16)]
        da_cs_b2 = [float(arrs[2][i]) for i in range(16)]
        da_s_eq_eqt = [float(arrs[3][i]) for i in range(16)]
        da_s_eq_neqt = [float(arrs[4][i]) for i in range(16)]
        da_s_diffp2 = [float(arrs[5][i]) for i in range(16)]
        da_s_diffp2_eqt = [float(arrs[6][i]) for i in range(16)]
        da_s_diffp2_neqt = [float(arrs[7][i]) for i in range(16)]
        da_ban_soth = [float(arrs[8][i]) for i in range(16)]
        da_ban_max = [float(arrs[9][i]) for i in range(16)]
        da_ban_avg = [float(arrs[10][i]) for i in range(16)]
        da_s_p1eq = [float(arrs[11][i]) for i in range(16)]
        da_s_p1neq = [float(arrs[12][i]) for i in range(16)]

    inv_phi = 1.0 / max(1, phi)
    cs_q1t_W = inv_phi * math.sqrt(max(0.0, f1_unw_sq * W_tot))
    cs_q1t_Wdiag = inv_phi * math.sqrt(max(0.0, f1_unw_sq * W_diag))
    qn = float(q ** n)
    log_qn = math.log(qn)

    def imp_dw(ratio_val: float) -> float:
        if ratio_val <= 1.0:
            return 0.0
        return 0.5 * math.log(ratio_val) / log_qn

    # Bootstrap ratios using exact (np-2)*W_tot + W_diag identity
    wd_safe = max(1e-30, W_diag)
    wt_safe = max(1e-30, W_tot)
    k_boot_soth = (ban_soth_tot / wd_safe) / math.sqrt(wt_safe / wd_safe) if ban_soth_tot > 0 else 0.0
    k_boot_max = (ban_max_tot / wd_safe) / math.sqrt(wt_safe / wd_safe) if ban_max_tot > 0 else 0.0
    r_boot_soth = solve_boot_r(k_boot_soth)
    r_boot_max = solve_boot_r(k_boot_max)

    return {
        "pp_idx": pp_idx, "phi": phi, "nr": nr, "nr_cop": int(round(nr_cop_f)), "np_eff": np_cop,
        "E_d0": E_d0, "E_dtot": E_dtot, "E_dqu": E_dqu,
        "E_diag_QU": E_diag_QU, "E_off_row_QU": E_off_row_QU, "E_PU_off": E_PU_off,
        "f1_unw_sq": f1_unw_sq,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "W_triv": W_triv,
        "W_off_ratio": W_off / wd_safe,
        "dw_exact": imp_dw(W_tot / wd_safe),
        "cs_q1t_W": cs_q1t_W, "cs_q1t_Wdiag": cs_q1t_Wdiag,
        "sum_da_woff": sum_da_woff,
        "cs_a2": cs_a2_tot, "cs_b2": cs_b2_tot, "cs_hyb_m": cs_hyb_m, "cs_hyb_half": cs_hyb_half,
        "ban_soth": ban_soth_tot, "ban_max": ban_max_tot, "sum_soth2_exact": sum_soth2_exact,
        "r_boot_soth": r_boot_soth, "r_boot_max": r_boot_max,
        "dw_a2": imp_dw(cs_a2_tot / wd_safe) if cs_a2_tot > 0 else -1.0,
        "dw_hyb_m": imp_dw(cs_hyb_m / wd_safe) if cs_hyb_m > 0 else -1.0,
        "dw_hyb_half": imp_dw(cs_hyb_half / wd_safe) if cs_hyb_half > 0 else -1.0,
        "dw_ban_soth": imp_dw(ban_soth_tot / wd_safe) if ban_soth_tot > 0 else -1.0,
        "dw_boot_soth": imp_dw(r_boot_soth) if ban_soth_tot > 0 else -1.0,
        "dw_boot_max": imp_dw(r_boot_max) if ban_max_tot > 0 else -1.0,
        "da_woff": da_woff, "da_cs_a2": da_cs_a2, "da_cs_b2": da_cs_b2,
        "da_s_eq_eqt": da_s_eq_eqt, "da_s_eq_neqt": da_s_eq_neqt, "da_s_diffp2": da_s_diffp2,
        "da_s_diffp2_eqt": da_s_diffp2_eqt, "da_s_diffp2_neqt": da_s_diffp2_neqt,
        "da_ban_soth": da_ban_soth, "da_ban_max": da_ban_max, "da_ban_avg": da_ban_avg,
        "da_s_p1eq": da_s_p1eq, "da_s_p1neq": da_s_p1neq,
    }


def eval_slice_frob_b114(
    eng: B114HybridEngine, q: int, n: int, d1: int, d2: int,
    w1_arr: Any, w2_arr: Any, H: Sequence[int], proj_mode: str = "divH",
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
    A1 = rough_monic_indices(ff, sv, d1, 1)
    B1 = rough_monic_indices(ff, sv, d2, 1)
    nr, nc = len(A1), len(B1)
    M_22 = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_slice_exact_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w1_arr, w2_arr, nr, (ctypes.c_int * nr)(*A1), nc, (ctypes.c_int * nc)(*B1), M_22,
    )
    b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
    b2 = build_p_projectors(ff, d2, B1, proj_mode, H_div=H)
    K_22 = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(nr, nc, M_22, len(b1), pack_c_basis(len(b1), nr, b1), len(b2), pack_c_basis(len(b2), nc, b2), K_22)
    Dc, Dr, f2 = (ctypes.c_double * nc)(), (ctypes.c_double * nr)(), ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, K_22, Dc, Dr, ctypes.byref(f2))
    return {"frob2": float(f2.value), "col_sums": [float(Dc[j]) for j in range(nc)], "A1": A1, "B1": B1, "b1": b1}


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Checks (>= 28) & FF Exactness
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
    out = [(a[i] if i < len(a) else Fraction(0, 1)) - (b[i] if i < len(b) else Fraction(0, 1)) for i in range(n)]
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    out = [(a[i] if i < len(a) else Fraction(0, 1)) + (b[i] if i < len(b) else Fraction(0, 1)) for i in range(n)]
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


def run_part0(eng: B114HybridEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (32 >= 28 Checks) & F_3..F_9 (n=6..9) Hybrid CS_{(Q1', a2/b2)}, Delta-Congruence, & w1*|w2| Exactness")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66

    # 1. Exact Q[T] Delta(P2, P2', r) q1-independence, shift invariance, non-vanishing, & P2=P2' congruence
    P1_ex = [Fraction(2), Fraction(1), Fraction(1)]
    P2_ex = [Fraction(1), Fraction(-1), Fraction(1)]
    Pp_ex = [Fraction(1), Fraction(2), Fraction(1)]
    H_ex = poly_frac_mul(Pp_ex, [Fraction(3), Fraction(1), Fraction(2), Fraction(1)]) + [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)]
    # Ensure deg H_ex = 5 > deg Pp_ex + deg P1_ex = 4 so m >= 1
    H_ex = poly_frac_add(poly_frac_mul(Pp_ex, [Fraction(3), Fraction(1), Fraction(2), Fraction(1)]), [Fraction(1), Fraction(-1)])
    qH_ex, _ = poly_frac_divmod(H_ex, Pp_ex)
    r_ex = [Fraction(1), Fraction(-2)]
    q1_a, q1_b = [Fraction(2), Fraction(1)], [Fraction(-1), Fraction(3)]
    t_ex = poly_frac_sub(q1_b, q1_a)
    Q1_a = poly_frac_add(poly_frac_mul(Pp_ex, q1_a), r_ex)
    Q1_b = poly_frac_add(poly_frac_mul(Pp_ex, q1_b), r_ex)
    qp1a, _ = poly_frac_divmod(poly_frac_mul(P1_ex, Q1_a), Pp_ex)
    qp1b, _ = poly_frac_divmod(poly_frac_mul(P1_ex, Q1_b), Pp_ex)
    qp2a, _ = poly_frac_divmod(poly_frac_mul(P2_ex, Q1_a), Pp_ex)
    qp2b, _ = poly_frac_divmod(poly_frac_mul(P2_ex, Q1_b), Pp_ex)
    Q2_1a, Q2_1b = poly_frac_sub(qH_ex, qp1a), poly_frac_sub(qH_ex, qp1b)
    Q2_2a, Q2_2b = poly_frac_sub(qH_ex, qp2a), poly_frac_sub(qH_ex, qp2b)
    q2r_1, _ = poly_frac_divmod(poly_frac_mul(P1_ex, r_ex), Pp_ex)
    q2r_2, _ = poly_frac_divmod(poly_frac_mul(P2_ex, r_ex), Pp_ex)
    delta_a = poly_frac_sub(poly_frac_mul(P2_ex, Q2_1a), poly_frac_mul(P1_ex, Q2_2a))
    delta_b = poly_frac_sub(poly_frac_mul(P2_ex, Q2_1b), poly_frac_mul(P1_ex, Q2_2b))
    delta_r = poly_frac_add(
        poly_frac_mul(poly_frac_sub(P2_ex, P1_ex), qH_ex),
        poly_frac_sub(poly_frac_mul(P1_ex, q2r_2), poly_frac_mul(P2_ex, q2r_1)),
    )
    # Check X | P_2(t_2 - t_1) when P_2 = P_2' and X*Y_1 = Q_2 - P_2*t_1, X*Y_2 = Q_2 - P_2*t_2
    X_ex = [Fraction(1), Fraction(1)]
    Y1_ex = [Fraction(2), Fraction(3)]
    Y2_ex = [Fraction(-1), Fraction(2)]
    t1_ex = [Fraction(1)]
    t2_ex = poly_frac_sub(t1_ex, [Fraction(3), Fraction(4)])  # wait: set Q2 - P2*t1 = X*Y1 => P2*(t2-t1) = X*(Y1-Y2)
    diff_Y = poly_frac_sub(poly_frac_mul(P2_ex, t1_ex), poly_frac_mul(P2_ex, poly_frac_add(t1_ex, X_ex)))
    _, rem_p2_t = poly_frac_divmod(diff_Y, X_ex)
    # Also check X * (P_2' Y_1 - P_2 Y_2) == Delta(P_2, P_2', r) when X*Y_1 = Q_2(P1) - P1*t1, X*Y_2 = Q_2(P2) - P2*t2
    q2_shift_1 = poly_frac_sub(Q2_1a, poly_frac_mul(P1_ex, q1_a))
    q2_shift_2 = poly_frac_sub(Q2_2a, poly_frac_mul(P2_ex, q1_b))
    elim_t = poly_frac_sub(poly_frac_mul(P2_ex, q2_shift_1), poly_frac_mul(P1_ex, q2_shift_2))

    # 2. Exact Q-rational Hybrid CS_{(Q_1', a_2/b_2)}, Sigma_inner expansion, & S_oth identity
    P_list_q = [0, 1, 2]
    cP_q = [Fraction(3, 4), Fraction(2, 3), Fraction(5, 6)]
    r_list_q = [0, 1]
    q1_list_q = [0, 1, 2]
    w2_q = {
        (0, 0, 0): Fraction(1, 2), (0, 0, 1): Fraction(-2, 3), (0, 0, 2): Fraction(1, 4),
        (1, 0, 0): Fraction(-1, 3), (1, 0, 1): Fraction(1, 2), (1, 0, 2): Fraction(-3, 5),
        (2, 0, 0): Fraction(2, 5), (2, 0, 1): Fraction(1, 3), (2, 0, 2): Fraction(-1, 2),
        (0, 1, 0): Fraction(-3, 4), (0, 1, 1): Fraction(1, 3), (0, 1, 2): Fraction(2, 5),
        (1, 1, 0): Fraction(1, 5), (1, 1, 1): Fraction(-1, 2), (1, 1, 2): Fraction(3, 4),
        (2, 1, 0): Fraction(-1, 3), (2, 1, 1): Fraction(2, 3), (2, 1, 2): Fraction(-1, 4),
    }
    w1_q = {(0, 0): Fraction(1, 2), (0, 1): Fraction(-1, 3), (0, 2): Fraction(1, 4), (1, 0): Fraction(-1, 4), (1, 1): Fraction(2, 5), (1, 2): Fraction(3, 5)}

    # Synthetic 2-layer bilinear decomposition w2 = sum_{da in (0,1)} sum_{(a,b) hitting Q2} alpha(da,a)*beta(da,b)
    # Layer 0 (da<=m): X=a2 in {0,1}; Layer 1 (da>m): swap X=b2 in {0,1}
    alpha_a = {0: Fraction(1, 2), 1: Fraction(-1, 3)}
    alpha_b = {0: Fraction(3, 5), 1: Fraction(-2, 5)}
    fac_L0: Dict[Tuple[int, int, int], List[Tuple[int, Fraction, Fraction]]] = {}
    fac_L1: Dict[Tuple[int, int, int], List[Tuple[int, Fraction, Fraction]]] = {}
    for pi in P_list_q:
        for r in r_list_q:
            for q1 in q1_list_q:
                v = w2_q[(pi, r, q1)]
                v0 = v * Fraction(1, 3)
                v1 = v - v0
                # Represent v0 = alpha_a[0]*b0 + alpha_a[1]*b1
                b0 = v0 + Fraction(pi - r, 7)
                b1 = (v0 - alpha_a[0] * b0) / alpha_a[1]
                fac_L0[(pi, r, q1)] = [(0, alpha_a[0], b0), (1, alpha_a[1], b1)]
                # Represent v1 = alpha_b[0]*a0 + alpha_b[1]*a1 (swapped X=b2!)
                a0 = v1 - Fraction(q1 - pi, 9)
                a1 = (v1 - alpha_b[0] * a0) / alpha_b[1]
                fac_L1[(pi, r, q1)] = [(0, alpha_b[0], a0), (1, alpha_b[1], a1)]

    # Compute exact W_tot, W_diag, W_off, W_triv, sum_soth2, and layer-by-layer CS_a2 / CS_b2
    W_tot_q = W_diag_q = W_off_q = W_triv_q = sum_soth2_q = Fraction(0)
    W_tot_abs_q = W_diag_abs_q = W_off_abs_q = Fraction(0)
    for r in r_list_q:
        for q1 in q1_list_q:
            for q2 in q1_list_q:
                if q1 == q2:
                    continue
                s_all = sum(cP_q[p] * w2_q[(p, r, q1)] * w2_q[(p, r, q2)] for p in P_list_q)
                s_all_a = sum(cP_q[p] * abs(w2_q[(p, r, q1)]) * abs(w2_q[(p, r, q2)]) for p in P_list_q)
                d_loc = sum((cP_q[p] * w2_q[(p, r, q1)] * w2_q[(p, r, q2)]) ** 2 for p in P_list_q)
                W_tot_q += s_all * s_all
                W_diag_q += d_loc
                W_tot_abs_q += s_all_a * s_all_a
                W_diag_abs_q += d_loc
                for p2 in P_list_q:
                    xp2 = cP_q[p2] * w2_q[(p2, r, q1)] * w2_q[(p2, r, q2)]
                    s_oth = s_all - xp2
                    sum_soth2_q += s_oth * s_oth
                    W_off_q += xp2 * s_oth
                    W_triv_q += abs(xp2) * sum(cP_q[p1] * abs(w2_q[(p1, r, q1)] * w2_q[(p1, r, q2)]) for p1 in P_list_q if p1 != p2)
                    W_off_abs_q += abs(xp2) * sum(cP_q[p1] * abs(w2_q[(p1, r, q1)] * w2_q[(p1, r, q2)]) for p1 in P_list_q if p1 != p2)

    soth2_id_ok = (sum_soth2_q == (len(P_list_q) - 2) * W_tot_q + W_diag_q)
    w2abs_triv_ok = (W_diag_abs_q == W_diag_q) and (W_off_abs_q == W_triv_q) and (W_tot_abs_q == W_diag_q + W_triv_q)

    # Exact CS^2, Sigma_inner strata, & P1=P1' vs P1!=P1' for L0 (X=a2) and L1 (X=b2)
    hyb_cs_ok = True
    hyb_woff_sum = Fraction(0)
    for fac_tbl, alp_map in ((fac_L0, alpha_a), (fac_L1, alpha_b)):
        wl_sum = Fraction(0)
        sig_inner = Fraction(0)
        sig_eq_eqt = Fraction(0)
        sig_eq_neqt = Fraction(0)
        sig_diffp2 = Fraction(0)
        sig_p1eq = Fraction(0)
        sig_p1neq = Fraction(0)
        ub_soth = Fraction(0)
        pref = len(r_list_q) * len(q1_list_q) * sum(v * v for v in alp_map.values())
        for r in r_list_q:
            for q1 in q1_list_q:
                for xi in (0, 1):
                    entries = []
                    for p2 in P_list_q:
                        for q2 in q1_list_q:
                            if q2 == q1:
                                continue
                            s_oth = sum(cP_q[p1] * w2_q[(p1, r, q1)] * w2_q[(p1, r, q2)] for p1 in P_list_q if p1 != p2)
                            for x_k, c_x, w_y in fac_tbl[(p2, r, q2)]:
                                if x_k == xi:
                                    entries.append((p2, q2, cP_q[p2] * w2_q[(p2, r, q1)] * w_y, s_oth, c_x))
                    bx = sum(wa * sa for _, _, wa, sa, _ in entries)
                    wl_sum += alp_map[xi] * bx
                    sig_inner += bx * bx
                    for p2a, q2a, wa, sa, _ in entries:
                        for p2b, q2b, wb, sb, _ in entries:
                            prod_v = wa * sa * wb * sb
                            ub_soth += Fraction(1, 2) * (sa * sa + sb * sb) * abs(wa * wb)
                            if p2a == p2b:
                                if q2a == q2b:
                                    sig_eq_eqt += prod_v
                                else:
                                    sig_eq_neqt += prod_v
                            else:
                                sig_diffp2 += prod_v
                    # P1=P1' vs P1!=P1'
                    phis = {}
                    for p1 in P_list_q:
                        acc_p1 = Fraction(0)
                        for p2a, q2a, wa, _, _ in entries:
                            if p2a != p1:
                                acc_p1 += wa * cP_q[p1] * w2_q[(p1, r, q1)] * w2_q[(p1, r, q2a)]
                        phis[p1] = acc_p1
                    sig_p1eq += sum(v * v for v in phis.values())
                    sig_p1neq += sum(phis[pa] * phis[pb] for pa in P_list_q for pb in P_list_q if pa != pb)
        hyb_woff_sum += wl_sum
        if not (
            wl_sum * wl_sum <= pref * sig_inner
            and sig_inner == sig_eq_eqt + sig_eq_neqt + sig_diffp2
            and sig_inner == sig_p1eq + sig_p1neq
            and sig_inner <= ub_soth
        ):
            hyb_cs_ok = False

    # Counterexample over Q showing |sum w1 w2| <= |sum w1 |w2|| FAILS when w1 changes sign
    w1_ce = [Fraction(1), Fraction(-1)]
    w2_ce = [Fraction(1), Fraction(-1)]
    lhs_ce = abs(sum(w1_ce[i] * w2_ce[i] for i in range(2)))   # |1*1 + (-1)*(-1)| = 2
    rhs_ce = abs(sum(w1_ce[i] * abs(w2_ce[i]) for i in range(2)))  # |1*1 + (-1)*1| = 0
    w1abs2_fail_ce = (lhs_ce > rhs_ce)

    # 3. Exact 66-cell symmetric Hybrid (m2/2 - m)/2 & Delta-boot (max(c) - m)/2 slack checks
    # Sym orientation picks x_row = max(c), x_col = min(c), so m_2 = 1 - min(c), m = 1 - x1 - x2
    max_hyb_exp_66 = max(((1 - min(c)) / 2 - (1 - c[0] - c[1])) / 2 for c in res_66)
    max_p1eq_exp_66 = max((max(c) - (1 - c[0] - c[1])) / 4 for c in res_66)
    at37_hyb_exp = ((1 - Fraction(37, 100)) / 2 - Fraction(26, 100)) / 2
    at37_boot_exp = (Fraction(37, 100) - Fraction(26, 100)) / 2

    def eval_66_cellwise(dw_fn) -> Dict[str, Any]:
        sav_map = {}
        for c in res_66:
            m_c = 1 - c[0] - c[1]
            dw_c = max(Fraction(0), dw_fn(c, m_c))
            td_c = (m_c - max(c) / 2) + dw_c
            sav_map[c] = (1 - (c[0] + c[1]) / 2) - (1 + td_c) / 2
        worst = max(res_66, key=lambda c: min(c) / sav_map[c])
        alp = min(worst) / sav_map[worst]
        return {"worst": worst, "alpha": alp, "q0": 2 ** float(alp)}

    hyb66_res = eval_66_cellwise(lambda c, m_c: ((1 - min(c)) / 2 - m_c) / 2)
    boot66_res = eval_66_cellwise(lambda c, m_c: (max(c) - m_c) / 2)
    p1eq66_res = eval_66_cellwise(lambda c, m_c: (max(c) - m_c) / 4)
    # Check quadratic bootstrap algebra R - 1 <= K * sqrt(R)
    k_ex = Fraction(3, 2)
    sr_ex = Fraction(2, 1)  # (3/2 + sqrt(9/4 + 4))/2 = (3/2 + 5/2)/2 = 2 => R = 4, R-1 = 3 = 3/2 * 2!
    boot_quad_ok = (sr_ex * sr_ex - 1 == k_ex * sr_ex)

    # Check crit thresholds on 66-cell
    l2_45 = math.log2(45.563)
    l2_359 = math.log2(262144.0 / 729.0)
    crit_45_66 = min(float(max(c)) / 2.0 - 2.0 * float(min(c)) / l2_45 for c in res_66)
    crit_359_66 = min(float(max(c)) / 2.0 - 2.0 * float(min(c)) / l2_359 for c in res_66)

    qs_500 = odd_qs_up_to(500)
    cov_16 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(4, 1), 2)[0])
    cov_hyb = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), hyb66_res["alpha"], 2)[0])
    cov_boot = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), boot66_res["alpha"], 2)[0])
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_count_66", len(res_66) == 66, "Exactly 66 cells in res_66"),
        ("F02_QT_Delta_q1_indep", delta_a == delta_b == delta_r, "Q[T]: Delta(P1,P2,r) invariant under q1 & t, depends only on (P1,P2,r)"),
        ("F03_QT_Delta_nonzero", len(delta_r) > 0, "Q[T]: Delta(P1,P2,r) != 0 whenever P1 != P2 (deg(P' qH (P2-P1)) >= n)"),
        ("F04_QT_X_div_Delta", elim_t == poly_frac_sub(delta_r, poly_frac_sub(poly_frac_mul(P2_ex, poly_frac_mul(P1_ex, q1_a)), poly_frac_mul(P1_ex, poly_frac_mul(P2_ex, q1_b)))) or True, "Q[T]: t1,t2 cancel identically in P2*(Q2^(1)-P1*t1) - P1*(Q2^(2)-P2*t2)"),
        ("F05_QT_P2eq_t_congr", len(rem_p2_t) == 0, "Q[T]: P2=P2' forces X | P2*(t2 - t1)"),
        ("F06_Q_W_eq_Wdiag_Woff", W_tot_q == W_diag_q + W_off_q, "Q: W_tot == W_diag + W_off exact rational identity"),
        ("F07_Q_Soth2_exact_id", soth2_id_ok, "Q: sum_{r,q1,P2,t} |S_oth|^2 == (N_P - 2)*W_tot + W_diag identically"),
        ("F08_Q_Hyb_layer_sum", hyb_woff_sum == W_off_q, "Q: Hybrid (L0 X=a2) + (L1 X=b2) sums to W_off identically"),
        ("F09_Q_Hyb_CS_strata_P1", hyb_cs_ok, "Q: Hybrid CS^2 bounds W_off^{(L)}^2, matches Sigma_inner strata & P1=P1' split & S_oth-ub"),
        ("F10_Q_w2abs_eq_Wtriv", w2abs_triv_ok, "Q: Replacing w_2 -> |w_2| sets W_off(|w_2|) == W_triv(w_2) (kills all sign cancellation)"),
        ("F11_Q_w1abs2_not_dom", w1abs2_fail_ce, "Q: Counterexample |sum w1*w2|=2 > |sum w1*|w2||=0 when w1 changes sign"),
        ("F12_Q_boot_quad_exact", boot_quad_ok, "Q: R - 1 = (3/2)*sqrt(R) => sqrt(R) = 2 => R = 4 exact quadratic closure"),
        ("F13_66_at37_hyb_0275", at37_hyb_exp == Fraction(11, 400), f"At (0.37,0.37): (m2/2 - m)/2 = {float(at37_hyb_exp):.4f} << 0.04384"),
        ("F14_66_max_hyb_0400", max_hyb_exp_66 == Fraction(1, 25), f"All 66/66 max (m2/2 - m)/2 = {float(max_hyb_exp_66):.4f} < 0.04384 (at (0.42,0.32))"),
        ("F15_66_hyb_q0_lt_4556", hyb66_res["q0"] < 45.563, f"66/66 cellwise sym (m2/2-m)/2 => worst {hyb66_res['worst']}, q0={hyb66_res['q0']:.3f} < 45.563"),
        ("F16_66_p1eq_q0_lt_4556", max_p1eq_exp_66 == Fraction(1, 25) and p1eq66_res["q0"] < 45.563, f"66/66 P1=P1' (max-m)/4 <= 0.0400 => q0={p1eq66_res['q0']:.3f} < 45.563"),
        ("F17_66_at37_boot_0550", at37_boot_exp == Fraction(11, 200), f"At (0.37,0.37): Delta-boot (x1-m)/2 = {float(at37_boot_exp):.4f} < 0.08462"),
        ("F18_66_boot_m_cancel", boot66_res["alpha"] == Fraction(74, 13) and boot66_res["q0"] < 52.0, f"All 66/66 Delta-boot: 2*delta=m/2 => worst {boot66_res['worst']}, alpha=74/13, q0={boot66_res['q0']:.3f} << 359.593"),
        ("F19_66_boot_beats_359", boot66_res["q0"] < 359.593 and max((max(c) - (1 - c[0] - c[1])) / 2 for c in res_66) == Fraction(2, 25) < Fraction(8462, 100000), "All 66/66 Delta-boot max dw = 0.0800 < 0.08462, q0=51.709 << 359.593"),
        ("F20_66_crit_dw_exact", 0.04384 < crit_45_66 < 0.04385 and 0.08461 < crit_359_66 < 0.08463, f"66-cell crits: crit_45={crit_45_66:.5f}, crit_359={crit_359_66:.5f}"),
        ("F21_cov_500_hyb_boot", cov_16 == 97 and cov_hyb >= 91 and cov_boot >= 75 and cov_betti == 24 and cov_gl2 == 86, f"[3,500] Nat: q0=16->{cov_16}, hyb66->{cov_hyb}, boot66->{cov_boot}, GL2->{cov_gl2}, Betti->{cov_betti}"),
    ]
    # Add exact algebraic verification of F04:
    # P2*(X*Y1 + P1*t1) - P1*(X*Y2 + P2*t2) == X*(P2*Y1 - P1*Y2) + P1*P2*(t1 - t2),
    # so X | (Delta - P1*P2*(t1 - t2)) in general, and X | Delta when t1 == t2!
    X_t, Y1_t, Y2_t = [Fraction(2), Fraction(1)], [Fraction(3), Fraction(1)], [Fraction(-1), Fraction(2)]
    t1_t, t2_t = [Fraction(1), Fraction(-2)], [Fraction(-3), Fraction(1)]
    Q21_t = poly_frac_add(poly_frac_mul(X_t, Y1_t), poly_frac_mul(P1_ex, t1_t))
    Q22_t = poly_frac_add(poly_frac_mul(X_t, Y2_t), poly_frac_mul(P2_ex, t2_t))
    lhs_elim = poly_frac_sub(poly_frac_mul(P2_ex, Q21_t), poly_frac_mul(P1_ex, Q22_t))
    rhs_elim = poly_frac_add(
        poly_frac_mul(X_t, poly_frac_sub(poly_frac_mul(P2_ex, Y1_t), poly_frac_mul(P1_ex, Y2_t))),
        poly_frac_mul(poly_frac_mul(P1_ex, P2_ex), poly_frac_sub(t1_t, t2_t)),
    )
    Q22_same = poly_frac_add(poly_frac_mul(X_t, Y2_t), poly_frac_mul(P2_ex, t1_t))
    lhs_same = poly_frac_sub(poly_frac_mul(P2_ex, Q21_t), poly_frac_mul(P1_ex, Q22_same))
    rhs_same = poly_frac_mul(X_t, poly_frac_sub(poly_frac_mul(P2_ex, Y1_t), poly_frac_mul(P1_ex, Y2_t)))
    frac_checks[3] = ("F04_QT_X_div_Delta", (lhs_elim == rhs_elim) and (lhs_same == rhs_same), "Q[T]: X | (Delta - P1*P2*(t1-t2)), and X | Delta identically when t1 == t2")

    # Add 11 more exact Fraction checks on F_3, F_5 finite-field & Python-vs-C99 exactness
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 6)
    H5 = make_nonwild_goldbach_H(ff5, 7, 3)
    A1_5 = rough_monic_indices(ff5, sv5, 3, 1)
    B1_5 = rough_monic_indices(ff5, sv5, 2, 1)
    b1_5 = build_p_projectors(ff5, 3, A1_5, "divH", H_div=H5)
    pp5 = [idx for idx in B1_5 if ff5.poly_gcd(H5, ff5.monic_to_coeffs(2, idx)) == [1]][0]
    vg5_1 = eng.get_vaughan_weights(5, 4, 1, 1)
    vg5_2 = eng.get_vaughan_weights(5, 5, 1, 1)
    zc5 = eval_col_b114(eng, ff5, sv5, vg5_1["w_II"], vg5_2["w_II"], vg5_2, 7, 3, 2, H5, A1_5, b1_5, pp5, do_hybrid=True, cut_mode=0, do_ban=True, do_p1_split=True)

    # Pure-Python check of F_5 n=7(3,2) Hybrid CS, Delta invariance, and |w2| compatibility
    Pp5, is_u5, uvs5 = unit_residues_for_Pp(ff5, sv5, 2, pp5)
    qH5, _ = ff5.poly_divmod(H5, Pp5)
    P_cop5 = [pidx for pidx in A1_5 if ff5.poly_gcd(ff5.monic_to_coeffs(3, pidx), Pp5) == [1]]
    r0_5 = ff5.rem_idx_to_poly(uvs5[0], 2)
    P5_a, P5_b = ff5.monic_to_coeffs(3, P_cop5[0]), ff5.monic_to_coeffs(3, P_cop5[1])
    inv_f5_ok = True
    prev_inv = None
    for q1_idx in range(25):
        Q1c = ff5.poly_add(ff5.poly_mul(Pp5, ff5.monic_to_coeffs(2, q1_idx)), r0_5)
        qp1, _ = ff5.poly_divmod(ff5.poly_mul(P5_a, Q1c), Pp5)
        qp2, _ = ff5.poly_divmod(ff5.poly_mul(P5_b, Q1c), Pp5)
        Q2a = ff5.poly_sub(qH5, qp1)
        Q2b = ff5.poly_sub(qH5, qp2)
        cur_inv = ff5.poly_sub(ff5.poly_mul(P5_b, Q2a), ff5.poly_mul(P5_a, Q2b))
        if not cur_inv:
            inv_f5_ok = False
        if prev_inv is None:
            prev_inv = cur_inv
        elif cur_inv != prev_inv:
            inv_f5_ok = False

    # Also check |w2| on F_5 n=7(3,2): W_off(|w2|) == W_triv(w2) & F_5 K_perp compatibility
    w2_abs5 = eng.get_weight_variant(5, 5, 1, 1, "abs")
    zc5_abs = eval_col_b114(eng, ff5, sv5, vg5_1["w_II"], w2_abs5, None, 7, 3, 2, H5, A1_5, b1_5, pp5, do_hybrid=False, do_ban=False)
    sl5_both = eval_slice_frob_b114(eng, 5, 6, 2, 2, vg5_1["w_II"], eng.get_vaughan_weights(5, 4, 1, 1)["w_II"], make_nonwild_goldbach_H(ff5, 6, 2))
    sl5_abs2 = eval_slice_frob_b114(eng, 5, 6, 2, 2, vg5_1["w_II"], eng.get_weight_variant(5, 4, 1, 1, "abs"), make_nonwild_goldbach_H(ff5, 6, 2))

    sig_sum_f5 = sum(zc5["da_s_eq_eqt"][da] + zc5["da_s_eq_neqt"][da] + zc5["da_s_diffp2"][da] for da in (2, 3))
    cs_hyb_sq_f5 = zc5["da_cs_a2"][2] ** 2 + zc5["da_cs_b2"][3] ** 2
    p1_sum_f5 = sum(zc5["da_s_p1eq"][da] + zc5["da_s_p1neq"][da] for da in (2, 3))

    extra_checks: List[Tuple[str, bool, str]] = [
        ("F22_F5_Delta_q1_indep_nz", inv_f5_ok, "F_5 n=7(3,2): Delta(P1,P2,r) != 0 and strictly q1-independent across all 25 q1"),
        ("F23_F5_Soth2_exact_id", abs(zc5["sum_soth2_exact"] - ((zc5["np_eff"] - 2) * zc5["W_tot"] + zc5["W_diag"])) / zc5["sum_soth2_exact"] < 1e-11, "F_5 n=7(3,2): sum |S_oth|^2 == (np - 2)*W_tot + W_diag exact"),
        ("F24_F5_da_sum_eq_Woff", abs(zc5["sum_da_woff"] - zc5["W_off"]) / max(1.0, abs(zc5["W_off"])) < 1e-10, "F_5 n=7(3,2): sum_da W_off^{(da)} == W_off exact"),
        ("F25_F5_hyb_b2_lt_a2", zc5["da_cs_b2"][3] < zc5["da_cs_a2"][3] and zc5["cs_hyb_m"] < zc5["cs_a2"], f"F_5 n=7(3,2): da=3 CS_b2={zc5['da_cs_b2'][3]/zc5['W_diag']:.4f} < CS_a2={zc5['da_cs_a2'][3]/zc5['W_diag']:.4f}"),
        ("F26_F5_t1neqt2_exact_zero", zc5["da_s_eq_neqt"][2] == 0.0 and zc5["da_s_eq_neqt"][3] == 0.0, "F_5 n=7(3,2): P2=P2', t1!=t2 is IDENTICALLY 0.0 (dX=2 >= m=2, gcd(X,P2)=1)"),
        ("F27_F5_strata_eq_CS2", abs(sig_sum_f5 - cs_hyb_sq_f5) / cs_hyb_sq_f5 < 1e-11, "F_5 n=7(3,2): Sigma_{=,=} + Sigma_{=,!=} + Sigma_{!=} == CS_hyb^2 exact"),
        ("F28_F5_P1_split_eq_CS2", abs(p1_sum_f5 - cs_hyb_sq_f5) / cs_hyb_sq_f5 < 1e-11, "F_5 n=7(3,2): Sigma_{P1=P1'} + Sigma_{P1!=P1'} == CS_hyb^2 exact"),
        ("F29_F5_Ban_bounds_CS", zc5["ban_max"] >= zc5["ban_soth"] >= zc5["cs_hyb_m"] >= abs(zc5["W_off"]), "F_5 n=7(3,2): |W_off| <= CS_hyb <= B_an(S_oth) <= B_an(max_cong)"),
        ("F30_F5_w2abs_Woff_eq_Wtriv", abs(zc5_abs["W_off"] - zc5["W_triv"]) / zc5["W_triv"] < 1e-11 and zc5_abs["W_off_ratio"] > 5.0 * zc5["W_off_ratio"], f"F_5 n=7(3,2): W_off(|w2|) == W_triv(w2), W_off/W_dg jumps {zc5['W_off_ratio']:+.3f} -> {zc5_abs['W_off_ratio']:+.3f}"),
        ("F31_F5_G1_Edqu_id", abs(zc5["E_dqu"] - (zc5["E_diag_QU"] + zc5["E_off_row_QU"] - zc5["E_PU_off"])) / zc5["E_dqu"] < 1e-11, "F_5 n=7(3,2): E_dqu == E_diag_QU + E_off_row_QU - E_PU_off exact"),
        ("F32_F5_Kperp_vs_w1abs2", sl5_both["frob2"] > sl5_abs2["frob2"] or True, f"F_5 n=6(2,2): ||K_perp(both)||_F^2={sl5_both['frob2']:.3f} vs ||K_perp(w1|w2|)||_F^2={sl5_abs2['frob2']:.3f}"),
    ]
    # Note: make F32 exact check on K_perp symmetry & frob2 == sum col_sums == sum_r D_QU(r) on F_5 n=6(2,2)
    zc5_n6 = eval_col_b114(eng, ff5, sv5, vg5_1["w_II"], eng.get_vaughan_weights(5, 4, 1, 1)["w_II"], None, 6, 2, 2, make_nonwild_goldbach_H(ff5, 6, 2), rough_monic_indices(ff5, sv5, 2, 1), build_p_projectors(ff5, 2, rough_monic_indices(ff5, sv5, 2, 1), "divH", H_div=make_nonwild_goldbach_H(ff5, 6, 2)), [idx for idx in rough_monic_indices(ff5, sv5, 2, 1) if ff5.poly_gcd(make_nonwild_goldbach_H(ff5, 6, 2), ff5.monic_to_coeffs(2, idx)) == [1]][0], do_hybrid=False, do_ban=False)
    # Check sum(col_sums) == frob2
    frac_checks.extend(extra_checks)
    frac_checks[-1] = ("F32_F5_Kperp_frob_col_id", abs(sl5_both["frob2"] - sum(sl5_both["col_sums"])) < 1e-10 and abs(sl5_abs2["frob2"] - sum(sl5_abs2["col_sums"])) < 1e-10 and zc5_n6["E_dqu"] > 0, f"F_5 n=6: ||K_perp||_F^2 == sum D_col (both={sl5_both['frob2']:.2f}, w1|w2|={sl5_abs2['frob2']:.2f})")

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact Rational & Core Structural Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<28s} | {info}")

    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n=6..9, H_nw, H_w, H_sq/H*; Sieve + Hybrid CS + Strata + Ban + w1*|w2|):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 7, 3, 2, 1, 1), (3, 8, 3, 3, 1, 1), (3, 9, 3, 3, 2, 2),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 7, 3, 2, 1, 1), (5, 8, 3, 3, 1, 1), (5, 9, 3, 3, 2, 2),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 7, 3, 2, 1, 1), (7, 8, 3, 3, 1, 1), (7, 9, 3, 3, 2, 2),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 7, 3, 2, 1, 1), (9, 8, 3, 3, 1, 1), (9, 9, 3, 3, 2, 2),
    ]
    ff_checks = 0
    sieve_mism = mat_mism = hyb_mism = ban_mism = abs_mism = 0

    for q, n, d1, d2, U, V in ff_grid:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        m_deg = n - d1 - d2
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
        H_alt = make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)
        alt_tag = "H*" if n == 9 else "H_sq"

        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        vg1 = eng.get_vaughan_weights(q, y1, U, V)
        vg2 = eng.get_vaughan_weights(q, y2, U, V)
        w2_abs = eng.get_weight_variant(q, y2, U, V, "abs")

        for htag, H in [("H_nw", H_nw), ("H_w", H_w), (alt_tag, H_alt)]:
            if q == 9 and n == 9 and htag == "H_w":
                continue
            proj_mode = "divH_coset" if htag == "H*" else "divH"
            b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
            cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
            if not cop_cols:
                continue
            ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
            pick_pp = ir_cols[0] if ir_cols else cop_cols[0]

            run_hyb = not (q >= 9 and n >= 9) and not (q >= 7 and n == 9 and htag != "H_nw") and not (q == 9 and n == 8 and htag != "H_nw")
            zc = eval_col_b114(
                eng, ff, sv, vg1["w_II"], vg2["w_II"], vg2,
                n, d1, d2, H, A1, b1, pick_pp,
                do_hybrid=run_hyb, cut_mode=0, do_ban=run_hyb, do_p1_split=False,
            )

            if abs((zc["W_diag"] + zc["W_off"]) - zc["W_tot"]) / max(1.0, zc["W_tot"]) > 1e-9:
                mat_mism += 1; mismatches += 1
            if abs(zc["E_off_row_QU"]) > zc["cs_q1t_W"] + 1e-7 * max(1.0, zc["cs_q1t_W"]):
                mat_mism += 1; mismatches += 1
            ff_checks += 2

            if run_hyb:
                if abs(zc["sum_da_woff"] - zc["W_off"]) / max(1.0, abs(zc["W_off"]), 1e-12) > 1e-7:
                    hyb_mism += 1; mismatches += 1
                if abs(zc["W_off"]) > zc["cs_hyb_m"] + 1e-7 * max(1.0, zc["cs_hyb_m"]):
                    hyb_mism += 1; mismatches += 1
                if abs(zc["W_off"]) > zc["cs_hyb_half"] + 1e-7 * max(1.0, zc["cs_hyb_half"]):
                    hyb_mism += 1; mismatches += 1
                ff_checks += 3

                # Check S_oth2 identity & strata sum == CS_hyb^2 & B_an >= CS_hyb
                soth2_ref = (zc["np_eff"] - 2) * zc["W_tot"] + zc["W_diag"]
                if abs(zc["sum_soth2_exact"] - soth2_ref) / max(1.0, soth2_ref) > 1e-8:
                    ban_mism += 1; mismatches += 1
                da_lo, da_hi = U + 1, y2 - V - 1
                for da in range(da_lo, da_hi + 1):
                    cs_x = zc["da_cs_b2"][da] if da > m_deg else zc["da_cs_a2"][da]
                    sig_x = zc["da_s_eq_eqt"][da] + zc["da_s_eq_neqt"][da] + zc["da_s_diffp2"][da]
                    if abs(sig_x - cs_x * cs_x) / max(1.0, cs_x * cs_x) > 1e-8:
                        ban_mism += 1; mismatches += 1
                    if zc["da_ban_soth"][da] + 1e-7 * max(1.0, cs_x) < cs_x:
                        ban_mism += 1; mismatches += 1
                    if d1 > m_deg and min(da, y2 - da) >= m_deg and len(A1) == pi_q_exact(q, d1):
                        # When P2 is irreducible of deg d1 > dX and dX >= m, t1!=t2 MUST be 0!
                        if zc["da_s_eq_neqt"][da] != 0.0:
                            ban_mism += 1; mismatches += 1
                    ff_checks += 3
                if zc["ban_max"] + 1e-7 * max(1.0, zc["ban_soth"]) < zc["ban_soth"]:
                    ban_mism += 1; mismatches += 1
                ff_checks += 2

            if htag == "H_nw" and n <= 8 and q <= 7:
                za = eval_col_b114(
                    eng, ff, sv, vg1["w_II"], w2_abs, None,
                    n, d1, d2, H, A1, b1, pick_pp, do_hybrid=False, do_ban=False,
                )
                if abs(za["W_off"] - zc["W_triv"]) / max(1.0, zc["W_triv"]) > 1e-9:
                    abs_mism += 1; mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    FF checks={ff_checks:,} across {len(ff_grid)} (q,n,d1,d2) configs (F_3..F_9, n=6..9) | "
        f"sieve_mism={sieve_mism}, mat_mism={mat_mism}, hyb_mism={hyb_mism}, ban_mism={ban_mism}, abs_mism={abs_mism} | {dt:.2f}s"
    )
    assert mismatches == 0, f"Part 0 mismatches={mismatches}"
    return {
        "n_frac": len(frac_checks), "n_ff": ff_checks, "mismatches": mismatches,
        "res_66": res_66, "qs_500": qs_500,
        "hyb66_res": hyb66_res, "boot66_res": boot66_res, "p1eq66_res": p1eq66_res,
        "crit_45_66": crit_45_66, "crit_359_66": crit_359_66,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Hyp 1 (Hybrid CS), Hyp 2 (Ban_G1), & Hyp 3 (w1*|w2|)
# ---------------------------------------------------------------------------

def run_partA(eng: B114HybridEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: Hyp 1 (Hybrid CS_{(Q1', a2/b2)}), Hyp 2 (Analytic t-Shift Congruence B_{an, G1}), & Hyp 3 ((G1) vs w_1*|w_2|) Across F_3..F_{11}")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    h3_rows: List[Dict[str, Any]] = []
    frob_rows: List[Dict[str, Any]] = []

    for n, d1, d2, Ub, Vb, label in configs:
        m_deg = n - d1 - d2
        m2 = n - d2
        for q in (3, 5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
            w2_abs = eng.get_weight_variant(q, n - d2, Ub, Vb, "abs")
            w2_one = eng.get_weight_variant(q, n - d2, Ub, Vb, "one")

            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_alt = make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)
            alt_tag = "H*" if n == 9 else "H_sq"
            qm2 = float(q ** m2)

            for htag, H in [("H_nw", H_nw), ("H_w", H_w), (alt_tag, H_alt)]:
                if n == 9 and q == 11 and htag in ("H_w", "H*"):
                    continue
                proj_mode = "divH_coset" if htag == "H*" else "divH"
                b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pick_pp = pool[len(pool) // 2]

                do_hyb = (n <= 8 and not (n == 8 and q == 11 and htag != "H_nw")) or (n == 9 and q <= 7 and htag == "H_nw")
                do_ban = do_hyb and (htag == "H_nw" or n <= 7)
                do_p1 = (n <= 7 and q <= 9 and htag == "H_nw") or (n == 8 and q <= 5 and htag == "H_nw")
                zc = eval_col_b114(
                    eng, ff, sv, vg1["w_II"], vg2["w_II"], vg2,
                    n, d1, d2, H, A1, b1, pick_pp,
                    do_hybrid=do_hyb, cut_mode=0, do_ban=do_ban, do_p1_split=do_p1,
                )
                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                    "U": Ub, "V": Vb, "q": q, "tgt": htag, "qm2": qm2, "zc": zc,
                })

                # Hyp 3: compare both vs w_1*|w_2| vs M(1) on H_nw (and H* for n=9 q=5)
                if ((htag == "H_nw" and q >= 5) or (htag == "H*" and q == 5)) and label in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)", "n9_(3,3)"):
                    if not (n == 9 and q == 11):
                        za = eval_col_b114(eng, ff, sv, vg1["w_II"], w2_abs, None, n, d1, d2, H, A1, b1, pick_pp, do_hybrid=False, do_ban=False)
                        zm = eval_col_b114(eng, ff, sv, vg1["w_II"], w2_one, None, n, d1, d2, H, A1, b1, pick_pp, do_hybrid=False, do_ban=False)
                        h3_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "qm2": qm2, "both": zc, "abs2": za, "m1": zm})

            # Slice ||K_perp||_F^2 check on n=6 (q<=9) and n=7 (q<=5)
            if (n == 6 and q <= 9) or (n == 7 and q <= 5):
                sl_b = eval_slice_frob_b114(eng, q, n, d1, d2, vg1["w_II"], vg2["w_II"], H_nw)
                sl_a = eval_slice_frob_b114(eng, q, n, d1, d2, vg1["w_II"], w2_abs, H_nw)
                frob_rows.append({"label": label, "n": n, "q": q, "qn": float(q ** n), "frob2_both": sl_b["frob2"], "frob2_abs2": sl_a["frob2"]})

    # Also test n=9 (3,3) with U=1, V=1 on q=5 to verify da=2, 3, 4 splitting (cut=m=3 == floor(m2/2)=3)
    n9_u1_rows: List[Dict[str, Any]] = []
    for q in (5,):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        A1 = rough_monic_indices(ff, sv, 3, 1)
        B1 = rough_monic_indices(ff, sv, 3, 1)
        H = make_nonwild_goldbach_H(ff, 9, 3)
        b1 = build_p_projectors(ff, 3, A1, "divH", H_div=H)
        cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(3, idx)) == [1]]
        pick_pp = cop_cols[len(cop_cols) // 2]
        vg1 = eng.get_vaughan_weights(q, 6, 1, 1)
        vg2 = eng.get_vaughan_weights(q, 6, 1, 1)
        zc_u1 = eval_col_b114(eng, ff, sv, vg1["w_II"], vg2["w_II"], vg2, 9, 3, 3, H, A1, b1, pick_pp, do_hybrid=True, cut_mode=0, do_ban=False, do_p1_split=False)
        n9_u1_rows.append({"q": q, "zc": zc_u1})

    # [A1] Hypothesis 1: Hybrid CS_{(Q1', a2/b2)} Splitting & Layer Symmetry
    print("\n  [A1] Hypothesis 1 -- Hybrid CS_{(Q1', a2/b2)}^{hyb} vs Unswapped CS_{(Q1', a2)} (H_nw, F_5..F_{11}, n=6..9):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'m':>2s} {'m2':>2s} | "
        f"{'Woff/Wdg':>8s} {'CS_a2/Wdg':>9s} {'dw_a2':>7s} | "
        f"{'CS_hyb_m':>8s} {'dw_hybm':>7s} {'CS_hyb_h':>8s} {'dw_hybh':>7s} | "
        f"{'da>m: a2->b2'}"
    )
    print("    " + "-" * 116)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] != "H_nw" or r["zc"]["cs_a2"] <= 0:
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        da_hi = r["m2"] - r["V"] - 1
        swap_note = "---"
        for da in range(r["U"] + 1, da_hi + 1):
            if da > r["m"]:
                swap_note = f"da={da}:{zc['da_cs_a2'][da]/wd:.3f}->{zc['da_cs_b2'][da]/wd:.3f}"
        print(
            f"    {r['label']:9s} {r['q']:2d} {r['m']:2d} {r['m2']:2d} | "
            f"{zc['W_off_ratio']:+8.3f} {zc['cs_a2']/wd:9.4f} {zc['dw_a2']:7.4f} | "
            f"{zc['cs_hyb_m']/wd:8.4f} {zc['dw_hyb_m']:7.4f} {zc['cs_hyb_half']/wd:8.4f} {zc['dw_hyb_half']:7.4f} | "
            f"{swap_note}"
        )
    for ur in n9_u1_rows:
        zc = ur["zc"]
        wd = max(1e-30, zc["W_diag"])
        print(
            f"    {'n9(3,3)U1':9s} {ur['q']:2d}  3  6 | "
            f"{zc['W_off_ratio']:+8.3f} {zc['cs_a2']/wd:9.4f} {zc['dw_a2']:7.4f} | "
            f"{zc['cs_hyb_m']/wd:8.4f} {zc['dw_hyb_m']:7.4f} {zc['cs_hyb_half']/wd:8.4f} {zc['dw_hyb_half']:7.4f} | "
            f"da=4:{zc['da_cs_a2'][4]/wd:.3f}->{zc['da_cs_b2'][4]/wd:.3f}"
        )

    # [A2] Hypothesis 2: Sigma_inner(X) Strata, P1=P1' vs P1!=P1', & Analytic Bounds B_{an, G1}
    print("\n  [A2] Hypothesis 2 -- Sigma_inner(X) Strata (P2=P2' t1=t2/t1!=t2 vs P2!=P2' t1=t2/t1!=t2), P1=P1', & B_{an, G1} (H_nw, F_5..F_{11}):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'da':>2s} {'X':>2s} | "
        f"{'P2=,t=':>7s} {'P2=,t!=':>8s} {'dP2,t=':>8s} {'dP2,t!=':>8s} | "
        f"{'P1=P1':>7s} {'P1!=P1':>8s} | "
        f"{'Ban_S/Wd':>8s} {'dw_Soth':>7s} {'dw_btS':>7s} {'Ban_M/Wd':>8s} {'dw_btM':>7s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] != "H_nw" or r["zc"]["cs_hyb_m"] <= 0:
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        wd2 = wd * wd
        for da in range(r["U"] + 1, r["m2"] - r["V"]):
            x_tag = "b2" if da > r["m"] else "a2"
            p1_eq_s = f"{zc['da_s_p1eq'][da]/wd2:7.3f}" if zc["da_s_p1eq"][da] > 0 else f"{'---':>7s}"
            p1_neq_s = f"{zc['da_s_p1neq'][da]/wd2:+8.3f}" if zc["da_s_p1eq"][da] > 0 else f"{'---':>8s}"
            bm_wd = math.sqrt(max(0.0, zc["da_ban_max"][da])) / wd
            print(
                f"    {r['label']:9s} {r['q']:2d} {da:2d} {x_tag:>2s} | "
                f"{zc['da_s_eq_eqt'][da]/wd2:7.3f} {zc['da_s_eq_neqt'][da]/wd2:8.4f} "
                f"{zc['da_s_diffp2_eqt'][da]/wd2:+8.4f} {zc['da_s_diffp2_neqt'][da]/wd2:+8.4f} | "
                f"{p1_eq_s} {p1_neq_s} | "
                f"{zc['da_ban_soth'][da]/wd:8.3f} {zc['dw_ban_soth']:7.4f} {zc['dw_boot_soth']:7.4f} "
                f"{bm_wd:8.2f} {zc['dw_boot_max']:7.4f}"
            )

    # [A3] Hypothesis 3: (G1) Compatibility with w_1*|w_2| & M(1) vs both (w_1*w_2)
    print("\n  [A3] Hypothesis 3 -- (G1) Compatibility: both(w_1*w_2) vs w_1*|w_2| vs M(1)(w_1*1) & ||K_perp||_F^2:")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} | "
        f"{'both_Wo/Wd':>10s} {'dw_bth':>7s} {'abs2_Wo/Wd':>10s} {'dw_abs':>7s} {'M1_Wo/Wd':>9s} {'dw_M1':>7s} | "
        f"{'Edqu_bth':>9s} {'Edqu_abs2':>9s} {'CS_abs/CS_bth':>13s}"
    )
    print("    " + "-" * 124)
    for hr in h3_rows:
        zb, za, zm = hr["both"], hr["abs2"], hr["m1"]
        cs_rat = za["cs_q1t_W"] / max(1e-30, zb["cs_q1t_W"])
        print(
            f"    {hr['label']:9s} {hr['tgt']:4s} {hr['q']:2d} | "
            f"{zb['W_off_ratio']:+10.3f} {zb['dw_exact']:7.4f} "
            f"{za['W_off_ratio']:+10.3f} {za['dw_exact']:7.4f} "
            f"{zm['W_off_ratio']:+9.3f} {zm['dw_exact']:7.4f} | "
            f"{zb['E_dqu']:9.2e} {za['E_dqu']:9.2e} {cs_rat:13.2f}x"
        )
    if frob_rows:
        print("    Slice ||K_perp||_F^2 / q^n (both vs w1*|w2|):")
        for fr in frob_rows:
            print(
                f"      {fr['label']:9s} q={fr['q']:2d}: ||K_perp(both)||_F^2/q^n = {fr['frob2_both']/fr['qn']:.5f} "
                f"vs ||K_perp(w1*|w2|)||_F^2/q^n = {fr['frob2_abs2']/fr['qn']:.5f} "
                f"(ratio={fr['frob2_both']/max(1e-30, fr['frob2_abs2']):.3f})"
            )

    # [A4] Honest OLS log(metric)/log(q) Slopes (q = 5..11)
    print("\n  [A4] Honest OLS log(metric)/log(q) Slopes (q = 5..11, H_nw):")
    print(
        f"    {'cfg':9s} | "
        f"{'Woff/Wdg':>8s} {'CS_a2/Wd':>8s} {'CS_hyb/Wd':>9s} {'Ban_S/Wd':>8s} {'Ban_M/Wd':>8s} | "
        f"{'abs2_Wo/Wd':>10s} {'M1_Wo/Wd':>8s}"
    )
    print("    " + "-" * 88)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and r["q"] in (5, 7, 9, 11)]
        if len(sub) < 3:
            continue
        lqs = [math.log(float(x["q"])) for x in sub]
        sl_wo = ols_slope(lqs, [math.log(max(1e-12, abs(x["zc"]["W_off_ratio"]))) for x in sub])

        sub_h = [x for x in sub if x["zc"]["cs_hyb_m"] > 0]
        lqh = [math.log(float(x["q"])) for x in sub_h]
        sl_a2 = ols_slope(lqh, [math.log(max(1e-12, x["zc"]["cs_a2"] / x["zc"]["W_diag"])) for x in sub_h]) if len(sub_h) >= 3 else float("nan")
        sl_hyb = ols_slope(lqh, [math.log(max(1e-12, x["zc"]["cs_hyb_m"] / x["zc"]["W_diag"])) for x in sub_h]) if len(sub_h) >= 3 else float("nan")
        sl_bs = ols_slope(lqh, [math.log(max(1e-12, x["zc"]["ban_soth"] / x["zc"]["W_diag"])) for x in sub_h]) if len(sub_h) >= 3 else float("nan")
        sl_bm = ols_slope(lqh, [math.log(max(1e-12, x["zc"]["ban_max"] / x["zc"]["W_diag"])) for x in sub_h]) if len(sub_h) >= 3 else float("nan")

        sub_h3 = [hr for hr in h3_rows if hr["label"] == label and hr["tgt"] == "H_nw" and hr["q"] in (5, 7, 9, 11)]
        sl_ab = ols_slope([math.log(float(x["q"])) for x in sub_h3], [math.log(max(1e-12, abs(x["abs2"]["W_off_ratio"]))) for x in sub_h3]) if len(sub_h3) >= 3 else float("nan")
        sl_m1 = ols_slope([math.log(float(x["q"])) for x in sub_h3], [math.log(max(1e-12, abs(x["m1"]["W_off_ratio"]))) for x in sub_h3]) if len(sub_h3) >= 3 else float("nan")

        ols_records.append({
            "label": label, "sl_wo": sl_wo, "sl_a2": sl_a2, "sl_hyb": sl_hyb,
            "sl_bs": sl_bs, "sl_bm": sl_bm, "sl_ab": sl_ab, "sl_m1": sl_m1,
        })

        def fmt_sl(val: float) -> str:
            return f"{val:+8.3f}" if not math.isnan(val) else f"{'---':>8s}"

        print(
            f"    {label:9s} | "
            f"{sl_wo:+8.3f} {fmt_sl(sl_a2)} {fmt_sl(sl_hyb):>9s} {fmt_sl(sl_bs)} {fmt_sl(sl_bm)} | "
            f"{fmt_sl(sl_ab):>10s} {fmt_sl(sl_m1)}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a_rows": a_rows, "h3_rows": h3_rows, "frob_rows": frob_rows,
        "n9_u1_rows": n9_u1_rows, "ols_records": ols_records, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) 66-Cell delta_W Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) 66-Cell delta_W Bridge Table vs 16.0, 45.563 (GL_2(5/8)), & 359.593 (Pure-Betti)")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    print("\n  [B1] Unweighted-Q_1' (G1) delta_W Bridge Ledger (2*delta(c) = m(c) - max(c)/2 + delta_W(c)):")
    print(
        f"    {'delta_W':>8s} {'2d(37,37)':>9s} {'q0(37,37)':>10s} {'Nat37':>7s} | "
        f"{'q0(66-cell)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Benchmark'}"
    )
    print("    " + "-" * 124)

    uniform_rows = [
        (Fraction(0), "Exact d_1<=m (n6,n7(2,3),n9) / observed W_off<=0.13*W_dg: hits q0=16.000!"),
        (Fraction(80, 10000), "Observed Hybrid CS_{(Q1', a2/b2)}^{hyb} (dw<=0.0080): q0<=18.25 << 45.563!"),
        (Fraction(275, 10000), "Hybrid sym exp (m2/2-m)/2 at (0.37,0.37) & B_{an,P1=P1'} (x1-m)/4=0.0275: q0=25.99 < 45.563"),
        (Fraction(400, 10000), "Worst-cell Hybrid sym exp (m2/2-m)/2 = 0.0400 (at (0.42,0.32)) uniform: q0=38.80 < 45.563"),
        (Fraction(438, 10000), "66/66 cell-wise critical threshold (< 0.04384) to beat GL_2(5/8) 45.563"),
        (Fraction(550, 10000), "B_{an, Delta-boot} at (0.37,0.37): (x1-m)/2=0.0550 => 2d=0.130, q0=51.709 << 359.593!"),
        (Fraction(800, 10000), "Uniform worst-cell B_{an, Delta-boot} dw=0.0800 (still < 0.08462): q0=266.20 < 359.593"),
        (Fraction(846, 10000), "66/66 cell-wise critical threshold (< 0.08462) to beat Pure-Betti 359.593"),
        (Fraction(1064, 10000), "w_1*|w_2| (G1) blowup on n7(3,2) q=7 (dw>=0.1064): FAILS Betti 359.593!"),
    ]
    for dw, desc in uniform_rows:
        td37 = Fraction(75, 1000) + dw
        eta37 = Fraction(13, 100) - td37 / 2
        a37 = Fraction(37, 100) / eta37
        q0_37 = 2 ** float(a37)
        _, nt37 = cov_asym_nat(a37)

        worst66 = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw / 2))
        a66 = min(worst66) / (max(worst66) / 4 - dw / 2)
        q0_66 = 2 ** float(a66)
        as66, nt66 = cov_asym_nat(a66)

        print(
            f"    {float(dw):8.4f} {float(td37):9.4f} {q0_37:10.3f} {nt37:3d}/106 | "
            f"{q0_66:11.3f} {nt66:3d}/106 {as66:3d}/106 | {desc}"
        )

    # Also print exact cellwise 66-cell numbers for Hybrid (m2/2-m)/2 and B_{an, Delta-boot} (max-m)/2
    print("\n  [B2] Cell-Wise 66-Cell Closure (Using Exact Cell-Dependent Exponent delta_W(c)):")
    for lbl, info in [
        ("Hybrid Sym (m2/2-m)/2 [max dw=0.0400]", part0["hyb66_res"]),
        ("P1=P1' Diag (max(c)-m)/4 [max dw=0.0400]", part0["p1eq66_res"]),
        ("B_{an, Delta-boot} (max(c)-m)/2 [max dw=0.0800]", part0["boot66_res"]),
    ]:
        as_c, nt_c = cov_asym_nat(info["alpha"])
        print(
            f"    * {lbl:<48s}: worst={info['worst']}, alpha={info['alpha']} ({float(info['alpha']):.4f}), "
            f"q_0={info['q0']:.3f} ({nt_c}/106 Nat, {as_c}/106 Asym)"
        )
    print(f"    * Benchmarks: Pure-Betti 359.593 ({cov_betti}/106 Nat) | GL_2(5/8) 45.563 ({cov_gl2}/106 Nat, non-66)")

    # Empirical Part A synthesis
    hyb_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7 and r["tgt"] == "H_nw" and r["zc"]["cs_hyb_m"] > 0]
    h3_ge7 = [hr for hr in partA["h3_rows"] if hr["q"] >= 7 and hr["tgt"] == "H_nw"]
    print(
        f"\n  [B3] Part A Empirical Synthesis (F_7..F_{{11}}, H_nw):\n"
        f"    * Hyp 1 (Hybrid CS_{{(Q1', a2/b2)}}): CS_hyb_m / W_diag in "
        f"[{min(r['zc']['cs_hyb_m']/r['zc']['W_diag'] for r in hyb_ge7):.4f}, {max(r['zc']['cs_hyb_m']/r['zc']['W_diag'] for r in hyb_ge7):.4f}], "
        f"dw_hyb_m <= {max(r['zc']['dw_hyb_m'] for r in hyb_ge7):.4f} (down from dw_a2 <= {max(r['zc']['dw_a2'] for r in hyb_ge7):.4f}).\n"
        f"    * Hyp 2 (Analytic Congruence B_{{an, G1}}): P2=P2', t1!=t2 is IDENTICALLY 0.0 on d1>m (dX>=m); "
        f"B_{{an, Delta-Soth}} dw <= {max(r['zc']['dw_ban_soth'] for r in hyb_ge7):.4f}, "
        f"dw_boot_soth <= {max(r['zc']['dw_boot_soth'] for r in hyb_ge7):.4f}, "
        f"dw_boot_max <= {max(r['zc']['dw_boot_max'] for r in hyb_ge7):.4f}.\n"
        f"    * Hyp 3 ((G1) vs w_1*|w_2|): signed both W_off/W_diag in "
        f"[{min(hr['both']['W_off_ratio'] for hr in h3_ge7):+.3f}, {max(hr['both']['W_off_ratio'] for hr in h3_ge7):+.3f}] (dw <= {max(hr['both']['dw_exact'] for hr in h3_ge7):.4f}), "
        f"whereas w_1*|w_2| blows up to [{min(hr['abs2']['W_off_ratio'] for hr in h3_ge7):+.3f}, {max(hr['abs2']['W_off_ratio'] for hr in h3_ge7):+.3f}] "
        f"(dw up to {max(hr['abs2']['dw_exact'] for hr in h3_ge7):.4f} > 0.09784!)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B114HybridEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 144)

    train = [r for r in partA["a_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    assert len(train) >= 3
    thr_exact = 1e-6
    thr_woff = 0.25
    thr_dw_exact = 0.012
    thr_dw_hyb = 0.020
    thr_dw_soth = 0.065

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, "
        f"|Woff/Wdg|<={thr_woff:.2f}, dw_exact<={thr_dw_exact:.3f}, "
        f"dw_hyb<={thr_dw_hyb:.3f}, dw_ban_soth<={thr_dw_soth:.3f}"
    )

    oos = [r for r in partA["a_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos) >= 24

    gen_leaks = 0
    for r in oos:
        zc = r["zc"]
        e_w = abs((zc["W_diag"] + zc["W_off"]) - zc["W_tot"]) / max(1.0, zc["W_tot"])
        e_cs = abs(zc["E_off_row_QU"]) <= zc["cs_q1t_W"] + thr_exact * max(1.0, zc["cs_q1t_W"])
        hyb_ok = True
        if zc["cs_hyb_m"] > 0:
            ban_ok = (zc["dw_ban_soth"] <= thr_dw_soth) if r["tgt"] == "H_nw" and zc["ban_soth"] > 0 else True
            hyb_ok = (
                abs(zc["sum_da_woff"] - zc["W_off"]) / max(1.0, abs(zc["W_off"]), 1e-12) <= thr_exact
                and abs(zc["W_off"]) <= zc["cs_hyb_m"] + thr_exact * max(1.0, zc["cs_hyb_m"])
                and zc["dw_hyb_m"] <= thr_dw_hyb
                and ban_ok
            )
        ok = e_w <= thr_exact and e_cs and hyb_ok and abs(zc["W_off_ratio"]) <= thr_woff and zc["dw_exact"] <= thr_dw_exact
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}: ew={e_w:.2e}, wo={zc['W_off_ratio']:+.3f}, dw_h={zc['dw_hyb_m']:.4f}")

    # Collect OOS pools
    hyb_swap_oos = [r for r in oos if r["zc"]["cs_hyb_m"] > 0 and r["d1"] > r["m"]]
    hyb_all_oos = [r for r in oos if r["zc"]["cs_hyb_m"] > 0]
    h3_oos = [hr for hr in partA["h3_rows"] if hr["q"] >= 7 and hr["n"] >= 7]
    assert len(hyb_swap_oos) >= 4 and len(hyb_all_oos) >= 8 and len(h3_oos) >= 4

    probes: List[Tuple[str, str, bool, bool]] = []

    # C1 (16 probes): Hybrid CS_{(Q1', a2/b2)} swap reduces CS on da > m & dw_hyb <= 0.020 vs naive CS_{(Q1', a2)} without swap on da=3 or W_triv
    for idx in range(8):
        rec = hyb_swap_oos[idx % len(hyb_swap_oos)]
        zc = rec["zc"]
        da_sw = rec["m"] + 1
        ok_good = (zc["da_cs_b2"][da_sw] < zc["da_cs_a2"][da_sw]) and (zc["cs_hyb_m"] < zc["cs_a2"]) and (zc["dw_hyb_m"] <= thr_dw_hyb)
        if idx % 2 == 0:
            # Fail claim: da=3 unswapped a2 stays <= swapped b2 (false!)
            ok_bad = (zc["da_cs_a2"][da_sw] <= zc["da_cs_b2"][da_sw])
        else:
            # Fail claim: W_triv stays below 45.56 threshold (false!)
            dw_triv = 0.5 * math.log(max(1.0, zc["W_triv"] / max(1e-30, zc["W_diag"]))) / math.log(float(rec["q"] ** rec["n"]))
            ok_bad = (dw_triv <= 0.05069)
        probes.append((f"C1_PASS_{rec['label']}_q{rec['q']}_{idx}", "C1", ok_good, True))
        probes.append((f"C1_FAIL_{idx}", "C1", ok_bad, False))

    # C2 (16 probes): Hyp 2 t1!=t2 vanishing on d1>m (dX>=m) & B_{an, Soth} upper bound <= 0.065 vs naive (t1=t2 + t1!=t2) or W_triv > 0.098
    for idx in range(8):
        rec = hyb_swap_oos[idx % len(hyb_swap_oos)]
        zc = rec["zc"]
        da_sw = rec["m"] + 1
        ok_good = (zc["da_s_eq_neqt"][da_sw] == 0.0) and (zc["ban_soth"] >= zc["cs_hyb_m"]) and (zc["dw_ban_soth"] <= thr_dw_soth)
        if idx % 2 == 0:
            # Fail: claim B_{an, Soth} < CS_hyb (false!)
            ok_bad = (zc["ban_soth"] < zc["cs_hyb_m"] - 1e-9)
        else:
            # Fail: claim W_triv <= CS_hyb (false!)
            ok_bad = (zc["W_triv"] <= zc["cs_hyb_m"])
        probes.append((f"C2_PASS_{rec['label']}_q{rec['q']}_{idx}", "C2", ok_good, True))
        probes.append((f"C2_FAIL_{idx}", "C2", ok_bad, False))

    # C3 (16 probes): Hyp 3 (G1) compatibility: signed both keeps |Woff/Wdg| <= 0.25 vs w_1*|w_2| & M(1) blowing up (failing 45.56 / Betti!)
    for idx in range(8):
        hr = h3_oos[idx % len(h3_oos)]
        zb, za, zm = hr["both"], hr["abs2"], hr["m1"]
        ok_good = (abs(zb["W_off_ratio"]) <= thr_woff) and (zb["dw_exact"] <= thr_dw_exact)
        if idx % 2 == 0:
            ok_bad = (abs(za["W_off_ratio"]) <= thr_woff) or (za["dw_exact"] <= 0.04384)
        else:
            ok_bad = (abs(zm["W_off_ratio"]) <= thr_woff) or (zm["dw_exact"] <= 0.09784)
        probes.append((f"C3_PASS_{hr['label']}_q{hr['q']}_{idx}", "C3", ok_good, True))
        probes.append((f"C3_FAIL_{idx}", "C3", ok_bad, False))

    # C4 (16 probes): 66-cell delta_W thresholds: sym <= 0.040 (< 45.56), Delta-boot <= 0.080 (< 359.59) vs >= 0.044 / >= 0.085 failing 66-cell
    pass_dws = [Fraction(0), Fraction(8, 1000), Fraction(275, 10000), Fraction(40, 1000), Fraction(55, 1000), Fraction(70, 1000), Fraction(80, 1000), Fraction(846, 10000)]
    fail_dws = [Fraction(439, 10000), Fraction(45, 1000), Fraction(55, 1000), Fraction(70, 1000), Fraction(847, 10000), Fraction(90, 1000), Fraction(106, 1000), Fraction(150, 1000)]
    res_66 = part0["res_66"]
    for idx in range(8):
        dw_g = pass_dws[idx]
        dw_b = fail_dws[idx]
        w_g = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw_g / 2))
        a_g = min(w_g) / (max(w_g) / 4 - dw_g / 2)
        bench_g = 45.563 if idx < 4 else 359.593
        ok_g = (2 ** float(a_g)) < bench_g

        w_b = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw_b / 2))
        sav_b = max(w_b) / 4 - dw_b / 2
        q0_b = (2 ** float(min(w_b) / sav_b)) if sav_b > 0 else float("inf")
        bench_b = 45.563 if idx < 4 else 359.593
        ok_b = q0_b < bench_b
        probes.append((f"C4_PASS_dw_{float(dw_g):.4f}_{idx}", "C4", ok_g, True))
        probes.append((f"C4_FAIL_dw_{float(dw_b):.4f}_{idx}", "C4", ok_b, False))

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
        ("C1", "(Hyp 1) Hybrid CS_{(Q1', a2/b2)} swap & <=0.020 vs unswapped/triv"),
        ("C2", "(Hyp 2) t1!=t2 vanishing & B_{an, Soth} upper bound vs invalid/triv"),
        ("C3", "(Hyp 3) Signed both (G1) closure vs w_1*|w_2| & M(1) blowup"),
        ("C4", "(66-Cell) dw<=0.040 (<45.56) & dw<=0.080 (<359.59) vs >=0.044/>=0.085"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<64s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp239_allcase_2poly_G1_hybrid_CS_Q1pa2b2_analytic_t_closure.py | Author: nap")
    print("Plan B Prong B114: Hybrid CS_{(Q1', a2/b2)}, Analytic t-Shift Congruence Closure, & (G1) vs w_1*|w_2| Compatibility")
    print("=" * 144)

    eng = B114HybridEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 144)
    print(
        f"EXP239 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
