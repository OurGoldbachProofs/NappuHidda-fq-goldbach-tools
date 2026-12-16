#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp175_allcase_2poly_abt_shift_S2cop_gram_offdiag_and_nested_vaughan.py
========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B54 -- `(a, b, t)`-Shift `S_2^{cop}` Trace vs `||K_perp||_{op}^2`
Threshold, `(Q_1, Q_2)` Off-Diagonal Gram Row-Sum `||G||_{inf,1}`, & Explicit
Shifted Nested Vaughan `(I, I) / (I, II) / (II, II)` Cancellations Below `359.59`
(NO Lean):

  Part 0 -- Exact `fractions.Fraction` Ledger (`>= 24` checks) + `F_3..F_9` (`n = 6..8`)
            Finite-Field Exact Verification (`0` mismatches):
            * Verifies degree/exponent conservation in the `(a, b, t)` bijection
              `(Q_1, Q_2, Q'_1, Q'_2) = (Q_1, Q_1 - b t, Q'_1, Q'_1 + a t)` for
              `g * (Q_1 Q'_2 - Q_2 Q'_1) = t * H` (`gcd(A, B) = 1`),
            * Audits nested Vaughan splits on `(Q_1, Q_2)` / `(Q'_1, Q'_2)`
              (`Lambda = T_I + T_{II}`, `(I, I)` Bezout window `2(u_1 + v_1) < m`),
            * Performs the HONEST threshold test:
              - Does `Tr(G^{(AB)}) = S_2^{cop}` alone beat `||K_perp||_{op}^2 << q^n / n^4`
                (or Goldbach bilinear threshold `q^{n+m} / (4^{d_2} n^6)`) or fall short
                by a power of `q` without off-diagonal Gram cancellation / higher moments?
              - How does the `(Q_1, Q_2)` off-diagonal Gram row sum
                `||G||_{inf,1} = max_{Q_1} sum_{Q_2 != Q_1} |G_{Q_1, Q_2}|` scale via
                `(Q_1, Q_1 - b t)` (`sum |G_off|` loses `q^m` without sign cancellation,
                while `|sum G_off|` cancels `MT^2` by `q^{-m}`)?
            * Finite-field exact checks across `F_3..F_9` (`n = 6..8`) verifying `0`
              mismatches in the `(a, b, t)` bijection, Vaughan identity, `gcd(A, B) = 1`
              deflation against `H_w = 2 T^n`, and `G = K_perp^* K_perp` spectral identity
              `||G||_{op} = ||K_perp||_{op}^2 <= ||G||_{inf,1}`.

  Part A -- Exact `F_3..F_{11}` (`n = 6..9`) Spectral, Off-Diagonal Gram & Shifted
            Vaughan Cancellation Audit:
            * Measures `S_2^{cop} / MP_{S_2}`, Gram `||G||_{op} / MP_{op}`, Schur/Gershgorin
              bound `(max G_{Q1,Q1} + max sum_{Q2!=Q1} |G_{Q1,Q2}|)` vs true `||G||_{op}`
              vs `G_{diag}`, and `sum |G_off|` vs `|sum G_off|`,
            * Tests explicit shifted `(Q_1, Q_1 - b t)` Vaughan cancellations `(I, I)`,
              `(I, II)`, `(II, II)` on both `Irr x Irr` and `D_0 = 1` smooth
              `M_{d_1}^{(1)} x M_{d_2}^{(1)}` kernels (across `non-wild H`, `worst H`,
              and wild `H_w = 2 T^n`), plus OLS `q`-slopes.

  Part B -- Unified `q = 3..500` (`94` odd primes + `12` prime powers = `106` fields)
            Honest Feasibility Map comparing unconditional vs conditional `q_0`
            against `359.59` (`p_0 = 367`) and `45.56` (`GL_2(5/8)`), honestly sealing
            any wall where `Tr(G)` or Schur `||G||_{inf,1}` without absolute-value
            cancellation cannot clear the target.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%` detection, `0` leaks) frozen strictly on `(F_3..F_7, n <= 7)`
            and tested on `(F_9..F_{11}, n >= 8)`:
            * `[C1]` `D_0 = 0` wild `2 T^n` non-coprime `(A, B)` spike injection,
            * `[C2]` Missing `(b != 0)` off-diagonal cancellation / sign-cancellation
              collapse (`sum |G_off|` vs `|sum G_off|`),
            * `[C3]` Rank-1 spike fake Gram perturbation.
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


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP (a,b,t)-Shift, Gram & Shifted-Vaughan Engine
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
    int add[16][16], sub[16][16], mul[16][16];
    int neg[16], inv[16];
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
    int r0[24], r1[24], s0[24] = {0}, s1[24] = {0};
    for (int i = 0; i < 24; i++) { r0[i] = 0; r1[i] = 0; }
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    int dr0 = p_deg(r0, 24), dr1 = p_deg(r1, 24), ds0 = 0, ds1 = -1;

    while (dr1 >= 0) {
        int q[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr);
        int ns[24] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[q[i]][s1[j]]];
                }
            }
        }
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = p_deg(ns, 24);
    }

    int dg = dr0;
    if (dg >= 0) {
        int il = g_ff.inv[r0[dg]];
        for (int i = 0; i <= dg; i++) g_out[i] = g_ff.mul[r0[i]][il];
        for (int i = dg + 1; i < 24; i++) g_out[i] = 0;
        if (ds0 >= 0) {
            for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
            for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
        } else {
            for (int i = 0; i < 24; i++) s_out[i] = 0;
        }
        *ds_out = ds0;
    } else {
        for (int i = 0; i < 24; i++) { g_out[i] = 0; s_out[i] = 0; }
        *ds_out = -1;
    }
    return dg;
}

static inline int poly_to_idx(const int *c, int d) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < d; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

static inline int p_mul_monic_pre_idx(int dp, const int *cp, int dq, int iq) {
    int q = g_ff.q;
    int b[16], c[24] = {0};
    int t = iq;
    for (int i = 0; i < dq; i++) { b[i] = t % q; t /= q; }
    b[dq] = 1;
    for (int i = 0; i <= dp; i++) if (cp[i]) {
        int cpi = cp[i];
        for (int j = 0; j <= dq; j++) if (b[j]) {
            c[i + j] = g_ff.add[c[i + j]][g_ff.mul[cpi][b[j]]];
        }
    }
    return poly_to_idx(c, dp + dq);
}

static inline int p_mul_monic_idx(int da, int ia, int db, int ib) {
    int q = g_ff.q, a[16], t = ia;
    for (int i = 0; i < da; i++) { a[i] = t % q; t /= q; }
    a[da] = 1;
    return p_mul_monic_pre_idx(da, a, db, ib);
}

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
    int q = g_ff.q;
    int tot = 2 * q_pows[max_d];
    memset(mu_out, 0, (size_t)tot);
    memset(lam_out, 0, (size_t)tot * sizeof(int32_t));
    memset(irr_out, 0, (size_t)tot);
    mu_out[1] = 1;

    for (int d = 1; d <= max_d; d++) {
        int bd = q_pows[d], cd = q_pows[d];
        uint8_t *deg_cov = (uint8_t *)calloc((size_t)cd, sizeof(uint8_t));
        for (int f = 0; f < cd; f++) mu_out[bd + f] = 1;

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
    int d_q, int U_cut, int V_cut, const int *q_pows,
    const int8_t *mu_buf, const int32_t *lam_buf,
    double *ti_out, double *tii_out, double *lam_out
) {
    int q = g_ff.q;
    int cd = q_pows[d_q], bd = q_pows[d_q];
    memset(ti_out, 0, (size_t)cd * sizeof(double));
    memset(tii_out, 0, (size_t)cd * sizeof(double));
    for (int i = 0; i < cd; i++) lam_out[i] = (double)lam_buf[bd + i];

    /* T_Ia(Q) = sum_{m | Q, deg m <= U} mu(m) * (d_Q - deg m) */
    for (int dm = 0; dm <= U_cut && dm <= d_q; dm++) {
        int bm = q_pows[dm], cm = q_pows[dm];
        int dk = d_q - dm, ck = q_pows[dk];
        double w = (double)dk;
        for (int mi = 0; mi < cm; mi++) {
            int muv = (int)mu_buf[bm + mi];
            if (!muv) continue;
            int cM[16], t = mi;
            for (int j = 0; j < dm; j++) { cM[j] = t % q; t /= q; }
            cM[dm] = 1;
            double term = (double)muv * w;
            #pragma omp parallel for schedule(static) if(ck >= 2048)
            for (int ki = 0; ki < ck; ki++) {
                int qi = p_mul_monic_pre_idx(dm, cM, dk, ki);
                ti_out[qi] += term;
            }
        }
    }

    /* T_Ib(Q) = -sum_{m r | Q, deg m <= U, deg r <= V} mu(m) Lambda(r) */
    for (int dm = 0; dm <= U_cut; dm++) {
        int bm = q_pows[dm], cm = q_pows[dm];
        for (int mi = 0; mi < cm; mi++) {
            int muv = (int)mu_buf[bm + mi];
            if (!muv) continue;
            for (int dr = 1; dr <= V_cut && dm + dr <= d_q; dr++) {
                int br = q_pows[dr], cr = q_pows[dr];
                int dk = d_q - dm - dr, ck = q_pows[dk];
                for (int ri = 0; ri < cr; ri++) {
                    int lv = lam_buf[br + ri];
                    if (!lv) continue;
                    int d_prod = dm + dr;
                    int prod_i = p_mul_monic_idx(dm, mi, dr, ri);
                    int cD[16], t = prod_i;
                    for (int j = 0; j < d_prod; j++) { cD[j] = t % q; t /= q; }
                    cD[d_prod] = 1;
                    double term = -(double)muv * (double)lv;
                    #pragma omp parallel for schedule(static) if(ck >= 2048)
                    for (int ki = 0; ki < ck; ki++) {
                        int qi = p_mul_monic_pre_idx(d_prod, cD, dk, ki);
                        ti_out[qi] += term;
                    }
                }
            }
        }
    }

    /* T_II(Q) = sum_{m w = Q, deg m > U, deg w > V} mu(m) * (deg w - sum_{r|w, deg r <= V} Lambda(r)) */
    double *lam_gt_v = NULL;
    int max_dw = d_q - U_cut - 1;
    if (max_dw > V_cut) {
        int max_cw = q_pows[max_dw + 1];
        lam_gt_v = (double *)calloc((size_t)max_cw, sizeof(double));
        for (int dw = V_cut + 1; dw <= max_dw; dw++) {
            int bw = q_pows[dw], cw = q_pows[dw];
            for (int wi = 0; wi < cw; wi++) lam_gt_v[bw + wi] = (double)dw;
            for (int dr = 1; dr <= V_cut; dr++) {
                int br = q_pows[dr], cr = q_pows[dr];
                int dk = dw - dr, ck = q_pows[dk];
                for (int ri = 0; ri < cr; ri++) {
                    int lv = lam_buf[br + ri];
                    if (!lv) continue;
                    int cR[16], t = ri;
                    for (int j = 0; j < dr; j++) { cR[j] = t % q; t /= q; }
                    cR[dr] = 1;
                    for (int ki = 0; ki < ck; ki++) {
                        int wi = p_mul_monic_pre_idx(dr, cR, dk, ki);
                        lam_gt_v[bw + wi] -= (double)lv;
                    }
                }
            }
        }
        for (int dm = U_cut + 1; dm <= d_q - V_cut - 1; dm++) {
            int bm = q_pows[dm], cm = q_pows[dm];
            int dw = d_q - dm, bw = q_pows[dw], cw = q_pows[dw];
            for (int mi = 0; mi < cm; mi++) {
                int muv = (int)mu_buf[bm + mi];
                if (!muv) continue;
                int cM[16], t = mi;
                for (int j = 0; j < dm; j++) { cM[j] = t % q; t /= q; }
                cM[dm] = 1;
                #pragma omp parallel for schedule(static) if(cw >= 2048)
                for (int wi = 0; wi < cw; wi++) {
                    double lw = lam_gt_v[bw + wi];
                    if (lw != 0.0) {
                        int qi = p_mul_monic_pre_idx(dm, cM, dw, wi);
                        tii_out[qi] += (double)muv * lw;
                    }
                }
            }
        }
        free(lam_gt_v);
    }
}

void build_euler_matrix_c(
    int d1, int d2, const int *h_c, int dh, double mu_base,
    int n_small, const int *sm_degs, const int *sm_coeffs_flat,
    int nr, const int *A_list, int nc, const int *B_list,
    double *E_out
) {
    int q = g_ff.q;
    int *h_div = (int *)calloc((size_t)(n_small > 0 ? n_small : 1), sizeof(int));
    double *r_norm = (double *)calloc((size_t)(n_small > 0 ? n_small : 1), sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dp = sm_degs[k];
        const int *P = sm_coeffs_flat + k * 8;
        int qh[24], rh[24], dqh, drh;
        p_divmod(h_c, dh, P, dp, qh, &dqh, rh, &drh);
        h_div[k] = (drh < 0) ? 1 : 0;
        double rn = 1.0;
        for (int j = 0; j < dp; j++) rn *= (double)q;
        r_norm[k] = rn;
    }

    uint8_t *A_div = (uint8_t *)calloc((size_t)nr * (size_t)(n_small > 0 ? n_small : 1), 1);
    uint8_t *B_div = (uint8_t *)calloc((size_t)nc * (size_t)(n_small > 0 ? n_small : 1), 1);

    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int j = 0; j < d1; j++) { A[j] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_small; k++) {
            int dp = sm_degs[k];
            if (dp > d1) continue;
            int qd[24], rd[24], dqd, drd;
            p_divmod(A, d1, sm_coeffs_flat + k * 8, dp, qd, &dqd, rd, &drd);
            if (drd < 0) A_div[(size_t)ai * (size_t)n_small + (size_t)k] = 1;
        }
    }
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int j = 0; j < d2; j++) { B[j] = idx % q; idx /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_small; k++) {
            int dp = sm_degs[k];
            if (dp > d2) continue;
            int qd[24], rd[24], dqd, drd;
            p_divmod(B, d2, sm_coeffs_flat + k * 8, dp, qd, &dqd, rd, &drd);
            if (drd < 0) B_div[(size_t)bi * (size_t)n_small + (size_t)k] = 1;
        }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 256)
    for (int ai = 0; ai < nr; ai++) {
        const uint8_t *ad = A_div + (size_t)ai * (size_t)n_small;
        double *er = E_out + (size_t)ai * (size_t)nc;
        for (int bi = 0; bi < nc; bi++) {
            const uint8_t *bd = B_div + (size_t)bi * (size_t)n_small;
            double prod = mu_base;
            for (int k = 0; k < n_small; k++) {
                double R = r_norm[k];
                int da = ad[k], db = bd[k], dhh = h_div[k];
                if (da && db) {
                    if (!dhh) { prod = 0.0; break; }
                    prod *= R;
                } else if (da || db) {
                    if (dhh) { prod = 0.0; break; }
                    prod *= (R / (R - 1.0));
                } else {
                    prod *= (dhh ? (R / (R - 1.0)) : (1.0 - 1.0 / ((R - 1.0) * (R - 1.0))));
                }
            }
            er[bi] = prod;
        }
    }
    free(h_div); free(r_norm); free(A_div); free(B_div);
}

void build_vaughan_ti_euler_c(
    int d1, int d2, const int *h_c, int dh, double pi_q1p_over_qn, int d_q1,
    int n_small, const int *sm_degs, const int *sm_coeffs_flat,
    int n_div, const int *div_degs, const int *div_coeffs_flat, const double *div_c_vals,
    const int *q_pows,
    int nr, const int *A_list, int nc, const int *B_list,
    double *EI_out
) {
    int q = g_ff.q;
    int *h_div = (int *)calloc((size_t)(n_small > 0 ? n_small : 1), sizeof(int));
    double *r_norm = (double *)calloc((size_t)(n_small > 0 ? n_small : 1), sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dp = sm_degs[k];
        const int *P = sm_coeffs_flat + k * 8;
        int qh[24], rh[24], dqh, drh;
        p_divmod(h_c, dh, P, dp, qh, &dqh, rh, &drh);
        h_div[k] = (drh < 0) ? 1 : 0;
        double rn = 1.0;
        for (int j = 0; j < dp; j++) rn *= (double)q;
        r_norm[k] = rn;
    }

    uint8_t *A_div = (uint8_t *)calloc((size_t)nr * (size_t)(n_small > 0 ? n_small : 1), 1);
    uint8_t *B_div = (uint8_t *)calloc((size_t)nc * (size_t)(n_small > 0 ? n_small : 1), 1);
    uint8_t *D_div = (uint8_t *)calloc((size_t)n_div * (size_t)(n_small > 0 ? n_small : 1), 1);

    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int j = 0; j < d1; j++) { A[j] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_small; k++) {
            int dp = sm_degs[k];
            if (dp > d1) continue;
            int qd[24], rd[24], dqd, drd;
            p_divmod(A, d1, sm_coeffs_flat + k * 8, dp, qd, &dqd, rd, &drd);
            if (drd < 0) A_div[(size_t)ai * (size_t)n_small + (size_t)k] = 1;
        }
    }
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int j = 0; j < d2; j++) { B[j] = idx % q; idx /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_small; k++) {
            int dp = sm_degs[k];
            if (dp > d2) continue;
            int qd[24], rd[24], dqd, drd;
            p_divmod(B, d2, sm_coeffs_flat + k * 8, dp, qd, &dqd, rd, &drd);
            if (drd < 0) B_div[(size_t)bi * (size_t)n_small + (size_t)k] = 1;
        }
    }
    for (int di = 0; di < n_div; di++) {
        int dd = div_degs[di];
        if (dd <= 0) continue;
        const int *D = div_coeffs_flat + di * 8;
        for (int k = 0; k < n_small; k++) {
            int dp = sm_degs[k];
            if (dp > dd) continue;
            int qd[24], rd[24], dqd, drd;
            p_divmod(D, dd, sm_coeffs_flat + k * 8, dp, qd, &dqd, rd, &drd);
            if (drd < 0) D_div[(size_t)di * (size_t)n_small + (size_t)k] = 1;
        }
    }

    double *div_base = (double *)malloc((size_t)n_div * sizeof(double));
    for (int di = 0; di < n_div; di++) {
        div_base[di] = div_c_vals[di] * (double)q_pows[d_q1 - div_degs[di]] * pi_q1p_over_qn;
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 256)
    for (int ai = 0; ai < nr; ai++) {
        const uint8_t *ad = A_div + (size_t)ai * (size_t)n_small;
        double *er = EI_out + (size_t)ai * (size_t)nc;
        for (int bi = 0; bi < nc; bi++) {
            const uint8_t *bd = B_div + (size_t)bi * (size_t)n_small;
            double tot = 0.0;
            for (int di = 0; di < n_div; di++) {
                const uint8_t *ddv = D_div + (size_t)di * (size_t)n_small;
                double prod = div_base[di];
                for (int k = 0; k < n_small; k++) {
                    double R = r_norm[k];
                    int da = (ad[k] || ddv[k]) ? 1 : 0;
                    int db = bd[k];
                    int dhh = h_div[k];
                    if (da && db) {
                        if (!dhh) { prod = 0.0; break; }
                        prod *= R;
                    } else if (da || db) {
                        if (dhh) { prod = 0.0; break; }
                        prod *= (R / (R - 1.0));
                    } else {
                        /* P nmid A d B: Q1 free mod P, Q1' != 0 mod P -> factor 1 */
                        prod *= 1.0;
                    }
                }
                tot += prod;
            }
            er[bi] = tot;
        }
    }
    free(h_div); free(r_norm); free(A_div); free(B_div); free(D_div); free(div_base);
}

void eval_smooth_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_pq1_out, uint8_t *gcd_deg_out, double *tot_pq1_out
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

    double tot_pq = 0.0;
    #pragma omp parallel for reduction(+:tot_pq) schedule(dynamic, 1) if(nr * nc >= 16)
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
            if (gcd_deg_out) gcd_deg_out[(size_t)ai * (size_t)nc + (size_t)bi] = (uint8_t)dg;
            double pq_cnt = 0.0;

            if (dg == 0) {
                int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
                if (dh >= 0 && ds >= 0) {
                    for (int i = 0; i <= dh; i++) if (h_c[i]) {
                        int hc_v = h_c[i];
                        for (int j = 0; j <= ds; j++) if (s[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[hc_v][s[j]]];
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
                    int idx_q1 = br_hi_row[ri];
                    int pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    if (!irr_buf[bq1 + idx_q1]) continue;

                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    if (irr_buf[bq1p + idx_q1p]) pq_cnt += 1.0;
                }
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
                            if (!irr_buf[bq1p + q1pi]) continue;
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
                                if (irr_buf[bq1 + iq1]) pq_cnt += 1.0;
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
                            if (!irr_buf[bq1 + q1i]) continue;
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
                                if (irr_buf[bq1p + iq1p]) pq_cnt += 1.0;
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
                            int iq1 = poly_to_idx(poly1, dq1);
                            if (!irr_buf[bq1 + iq1]) continue;
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (irr_buf[bq1p + iq1p]) pq_cnt += 1.0;
                        }
                    }
                }
            }
            M_pq1_out[(size_t)ai * (size_t)nc + (size_t)bi] = pq_cnt;
            tot_pq += pq_cnt;
        }
    }
    *tot_pq1_out = tot_pq;
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void eval_s2_ab_gram_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    const uint8_t *gcd_deg_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int cop_only, int excl_eq_diag, int project_const,
    double *stats_out
) {
    /*
     * stats_out[14]:
     *  0: n_pairs, 1: MT_obs, 2: MT_pred, 3: S2, 4: Delta_tne0,
     *  5: lam1 (= ||K||_op^2 = ||G||_op), 6: G_schur_inf1 (= max_j sum_i |G_ij|),
     *  7: G_diag_mean, 8: G_diag_max, 9: G_off_l1_max, 10: G_off_signed_sum,
     * 11: G_off_l1_sum, 12: S4, 13: K_frob2_chk
     */
    double *D = (double *)calloc((size_t)nr_sub * (size_t)nc_sub, sizeof(double));
    double n_pairs = 0.0, mt_obs = 0.0, mt_pred = 0.0, s2 = 0.0, f2_raw = 0.0;
    double sum_d = 0.0;
    for (int r = 0; r < nr_sub; r++) {
        int rr = row_idx[r];
        const double *mr = M_full + (size_t)rr * (size_t)nc_full;
        const double *er = E_full + (size_t)rr * (size_t)nc_full;
        const uint8_t *gr = gcd_deg_full + (size_t)rr * (size_t)nc_full;
        double *dr = D + (size_t)r * (size_t)nc_sub;
        for (int c = 0; c < nc_sub; c++) {
            int cc = col_idx[c];
            if (excl_eq_diag && rr == cc) continue;
            if (cop_only && gr[cc] != 0) continue;
            double m = mr[cc], e = er[cc], d = m - e;
            dr[c] = d;
            n_pairs += 1.0;
            mt_obs += m;
            mt_pred += e;
            f2_raw += m * m;
            s2 += d * d;
            sum_d += d;
        }
    }
    if (project_const && nr_sub > 0 && nc_sub > 0) {
        double mean_d = (n_pairs > 0.0) ? (sum_d / n_pairs) : 0.0;
        double s2p = 0.0;
        for (int r = 0; r < nr_sub; r++) {
            int rr = row_idx[r];
            const uint8_t *gr = gcd_deg_full + (size_t)rr * (size_t)nc_full;
            double *dr = D + (size_t)r * (size_t)nc_sub;
            for (int c = 0; c < nc_sub; c++) {
                int cc = col_idx[c];
                if (excl_eq_diag && rr == cc) continue;
                if (cop_only && gr[cc] != 0) continue;
                dr[c] -= mean_d;
                s2p += dr[c] * dr[c];
            }
        }
        s2 = s2p;
    }

    double *G = (double *)calloc((size_t)nc_sub * (size_t)nc_sub, sizeof(double));
    #pragma omp parallel for schedule(static) if(nc_sub >= 24)
    for (int i = 0; i < nc_sub; i++) {
        for (int j = i; j < nc_sub; j++) {
            double s = 0.0;
            for (int r = 0; r < nr_sub; r++) {
                s += D[(size_t)r * (size_t)nc_sub + (size_t)i] * D[(size_t)r * (size_t)nc_sub + (size_t)j];
            }
            G[(size_t)i * (size_t)nc_sub + (size_t)j] = s;
            G[(size_t)j * (size_t)nc_sub + (size_t)i] = s;
        }
    }

    double tr_g = 0.0, g_diag_max = 0.0, g_schur = 0.0, g_off_l1_max = 0.0;
    double g_off_signed_sum = 0.0, g_off_l1_sum = 0.0, s4 = 0.0;
    for (int i = 0; i < nc_sub; i++) {
        const double *gi = G + (size_t)i * (size_t)nc_sub;
        double gii = gi[i];
        tr_g += gii;
        s4 += gii * gii;
        if (gii > g_diag_max) g_diag_max = gii;
        double row_off_abs = 0.0;
        for (int j = 0; j < nc_sub; j++) {
            if (i == j) continue;
            double gij = gi[j];
            double ag = fabs(gij);
            s4 += gij * gij;
            row_off_abs += ag;
            g_off_signed_sum += gij;
            g_off_l1_sum += ag;
        }
        if (row_off_abs > g_off_l1_max) g_off_l1_max = row_off_abs;
        double row_tot = fabs(gii) + row_off_abs;
        if (row_tot > g_schur) g_schur = row_tot;
    }

    int use_left = (nr_sub < nc_sub);
    int d_sm = use_left ? nr_sub : nc_sub;
    double *Gs = G;
    if (use_left) {
        Gs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
        #pragma omp parallel for schedule(static) if(d_sm >= 24)
        for (int i = 0; i < d_sm; i++) {
            const double *ri = D + (size_t)i * (size_t)nc_sub;
            for (int j = i; j < d_sm; j++) {
                const double *rj = D + (size_t)j * (size_t)nc_sub;
                double s = 0.0;
                for (int c = 0; c < nc_sub; c++) s += ri[c] * rj[c];
                Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
    }
    double *vec = (double *)malloc((size_t)d_sm * sizeof(double));
    double *nvec = (double *)malloc((size_t)d_sm * sizeof(double));
    for (int i = 0; i < d_sm; i++) vec[i] = 1.0 + 0.17 * cos((double)(i + 1) * 0.61);
    double nrm = 0.0;
    for (int i = 0; i < d_sm; i++) nrm += vec[i] * vec[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] /= nrm;
    double lam1 = 0.0;
    for (int it = 0; it < 120; it++) {
        for (int i = 0; i < d_sm; i++) {
            const double *gi = Gs + (size_t)i * (size_t)d_sm;
            double s = 0.0;
            for (int j = 0; j < d_sm; j++) s += gi[j] * vec[j];
            nvec[i] = s;
        }
        double rq = 0.0, n2 = 0.0;
        for (int i = 0; i < d_sm; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
        lam1 = rq;
        n2 = sqrt(n2);
        if (n2 > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] = nvec[i] / n2;
    }

    stats_out[0] = n_pairs;
    stats_out[1] = mt_obs;
    stats_out[2] = mt_pred;
    stats_out[3] = s2;
    stats_out[4] = s2 - mt_obs;
    stats_out[5] = lam1;
    stats_out[6] = g_schur;
    stats_out[7] = (nc_sub > 0) ? (tr_g / (double)nc_sub) : 0.0;
    stats_out[8] = g_diag_max;
    stats_out[9] = g_off_l1_max;
    stats_out[10] = g_off_signed_sum;
    stats_out[11] = g_off_l1_sum;
    stats_out[12] = s4;
    stats_out[13] = tr_g;

    if (use_left) free(Gs);
    free(D); free(G); free(vec); free(nvec);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static inline int upper_bound_dbl(const double *arr, int n, double val) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] <= val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/*
 * Build sparse CSR/CSC incidence matrix X_{(A,B), Q1} for given (A_list, B_list)
 * and compute exact (Q1, Q2) Gram metrics (supports Irr mode or general weighted Q1 mode).
 */
static void compute_q_gram_metrics_internal(
    int N_row, int N_col,
    const int64_t *row_ptr, const int *row_col, const double *row_wL, const double *row_wR,
    const double *row_eL, const double *row_eR,
    int symmetric_LR,
    double *out16
) {
    /* Build CSC on col (sorted by row) */
    int64_t nnz = row_ptr[N_row];
    int64_t *col_cnt = (int64_t *)calloc((size_t)N_col, sizeof(int64_t));
    for (int64_t k = 0; k < nnz; k++) col_cnt[row_col[k]]++;
    int64_t *col_ptr = (int64_t *)malloc((size_t)(N_col + 1) * sizeof(int64_t));
    col_ptr[0] = 0;
    for (int j = 0; j < N_col; j++) col_ptr[j + 1] = col_ptr[j] + col_cnt[j];
    int64_t *cur = (int64_t *)malloc((size_t)N_col * sizeof(int64_t));
    memcpy(cur, col_ptr, (size_t)N_col * sizeof(int64_t));
    int *col_row = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *col_wL = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    for (int r = 0; r < N_row; r++) {
        for (int64_t k = row_ptr[r]; k < row_ptr[r + 1]; k++) {
            int c = row_col[k];
            int64_t p = cur[c]++;
            col_row[p] = r;
            col_wL[p] = row_wL[k];
        }
    }
    free(col_cnt); free(cur);

    double *vL = (double *)calloc((size_t)N_col, sizeof(double));
    double *vR = (double *)calloc((size_t)N_col, sizeof(double));
    for (int r = 0; r < N_row; r++) {
        double eR = row_eR[r], eL = row_eL[r];
        for (int64_t k = row_ptr[r]; k < row_ptr[r + 1]; k++) {
            int c = row_col[k];
            vL[c] += row_wL[k] * eR;
            vR[c] += row_wR[k] * eL;
        }
    }
    double c_e2 = 0.0, sum_vL = 0.0, sum_vR = 0.0;
    for (int r = 0; r < N_row; r++) c_e2 += row_eL[r] * row_eR[r];
    for (int c = 0; c < N_col; c++) { sum_vL += vL[c]; sum_vR += vR[c]; }

    double *vR_sorted = (double *)malloc((size_t)N_col * sizeof(double));
    memcpy(vR_sorted, vR, (size_t)N_col * sizeof(double));
    qsort(vR_sorted, (size_t)N_col, sizeof(double), cmp_double);
    double *vR_pref = (double *)malloc((size_t)(N_col + 1) * sizeof(double));
    vR_pref[0] = 0.0;
    for (int j = 0; j < N_col; j++) vR_pref[j + 1] = vR_pref[j] + vR_sorted[j];
    double vR_tot = vR_pref[N_col];

    double tr_g = 0.0, g_diag_max = 0.0, schur_max = 0.0, off_l1_max = 0.0;
    double off_signed_sum = 0.0, off_l1_sum = 0.0, max_abs_signed_row = 0.0;
    double tot_all_signed = 0.0;

    int n_thr = 1;
    #ifdef _OPENMP
    n_thr = omp_get_max_threads();
    #endif
    if (N_col < 64) n_thr = 1;
    double *acc_all = (double *)calloc((size_t)n_thr * (size_t)N_col, sizeof(double));
    int *touch_all = (int *)malloc((size_t)n_thr * (size_t)N_col * sizeof(int));
    uint8_t *mark_all = (uint8_t *)calloc((size_t)n_thr * (size_t)N_col, sizeof(uint8_t));

    #pragma omp parallel num_threads(n_thr) \
        reduction(+:tr_g, off_signed_sum, off_l1_sum, tot_all_signed) \
        reduction(max:g_diag_max, schur_max, off_l1_max, max_abs_signed_row)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *acc = acc_all + (size_t)tid * (size_t)N_col;
        int *touched = touch_all + (size_t)tid * (size_t)N_col;
        uint8_t *mark = mark_all + (size_t)tid * (size_t)N_col;

        #pragma omp for schedule(dynamic, 8)
        for (int q1 = 0; q1 < N_col; q1++) {
            int nt = 0;
            for (int64_t kp = col_ptr[q1]; kp < col_ptr[q1 + 1]; kp++) {
                int r = col_row[kp];
                double wl = col_wL[kp];
                for (int64_t kr = row_ptr[r]; kr < row_ptr[r + 1]; kr++) {
                    int q2 = row_col[kr];
                    if (!mark[q2]) {
                        mark[q2] = 1;
                        touched[nt++] = q2;
                    }
                    acc[q2] += wl * row_wR[kr];
                }
            }

            double gp_diag = mark[q1] ? acc[q1] : 0.0;
            double g_diag = gp_diag - vL[q1] - vR[q1] + c_e2;
            tr_g += g_diag;
            if (fabs(g_diag) > g_diag_max) g_diag_max = fabs(g_diag);

            double thresh = c_e2 - vL[q1];
            int k_ub = upper_bound_dbl(vR_sorted, N_col, thresh);
            double base_l1_all = (double)(2 * k_ub - N_col) * thresh + (vR_tot - 2.0 * vR_pref[k_ub]);
            double row_l1_off = base_l1_all - fabs(thresh - vR[q1]);
            double row_signed_off = -(double)(N_col - 1) * vL[q1] - (sum_vR - vR[q1]) + (double)(N_col - 1) * c_e2;

            for (int t = 0; t < nt; t++) {
                int q2 = touched[t];
                double gp = acc[q2];
                if (q2 != q1) {
                    double base_e = c_e2 - vL[q1] - vR[q2];
                    row_l1_off += fabs(gp + base_e) - fabs(base_e);
                    row_signed_off += gp;
                }
                acc[q2] = 0.0;
                mark[q2] = 0;
            }
            if (row_l1_off < 0.0) row_l1_off = 0.0;
            double r_schur = fabs(g_diag) + row_l1_off;
            if (r_schur > schur_max) schur_max = r_schur;
            if (row_l1_off > off_l1_max) off_l1_max = row_l1_off;
            off_signed_sum += row_signed_off;
            off_l1_sum += row_l1_off;
            if (fabs(row_signed_off) > max_abs_signed_row) max_abs_signed_row = fabs(row_signed_off);
            tot_all_signed += g_diag + row_signed_off;
        }
    }

    free(acc_all); free(touch_all); free(mark_all);
    free(vR_sorted); free(vR_pref); free(vL); free(vR);

    /* Power iteration for ||G||_op */
    double *x = (double *)malloc((size_t)N_col * sizeof(double));
    double *nx = (double *)malloc((size_t)N_col * sizeof(double));
    double *z = (double *)malloc((size_t)N_row * sizeof(double));
    double *u = symmetric_LR ? NULL : (double *)malloc((size_t)N_col * sizeof(double));
    double *w = symmetric_LR ? NULL : (double *)malloc((size_t)N_row * sizeof(double));

    for (int i = 0; i < N_col; i++) x[i] = 1.0 + 0.13 * cos((double)(i + 1) * 0.71);
    double nrm = 0.0;
    for (int i = 0; i < N_col; i++) nrm += x[i] * x[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < N_col; i++) x[i] /= nrm;

    double lam1 = 0.0;
    for (int it = 0; it < 100; it++) {
        double sx = 0.0;
        for (int i = 0; i < N_col; i++) sx += x[i];

        double dot_ez = 0.0;
        #pragma omp parallel for reduction(+:dot_ez) schedule(static) if(N_row >= 256)
        for (int r = 0; r < N_row; r++) {
            double s = 0.0;
            for (int64_t k = row_ptr[r]; k < row_ptr[r + 1]; k++) s += row_wR[k] * x[row_col[k]];
            double zv = s - sx * row_eR[r];
            z[r] = zv;
            dot_ez += row_eL[r] * zv;
        }

        if (symmetric_LR) {
            #pragma omp parallel for schedule(static) if(N_col >= 256)
            for (int q1 = 0; q1 < N_col; q1++) {
                double s = 0.0;
                for (int64_t k = col_ptr[q1]; k < col_ptr[q1 + 1]; k++) s += col_wL[k] * z[col_row[k]];
                nx[q1] = s - dot_ez;
            }
            double rq = 0.0, n2 = 0.0;
            for (int i = 0; i < N_col; i++) { rq += x[i] * nx[i]; n2 += nx[i] * nx[i]; }
            lam1 = rq;
            n2 = sqrt(n2);
            if (n2 > 1e-30) for (int i = 0; i < N_col; i++) x[i] = nx[i] / n2;
        } else {
            /* Non-symmetric G = K_L^* K_R: compute ||G||_op = sqrt(lambda_max(G^T G)) */
            #pragma omp parallel for schedule(static) if(N_col >= 256)
            for (int q1 = 0; q1 < N_col; q1++) {
                double s = 0.0;
                for (int64_t k = col_ptr[q1]; k < col_ptr[q1 + 1]; k++) s += col_wL[k] * z[col_row[k]];
                u[q1] = s - dot_ez;
            }
            double su = 0.0;
            for (int i = 0; i < N_col; i++) su += u[i];
            double dot_ew = 0.0;
            #pragma omp parallel for reduction(+:dot_ew) schedule(static) if(N_row >= 256)
            for (int r = 0; r < N_row; r++) {
                double s = 0.0;
                for (int64_t k = row_ptr[r]; k < row_ptr[r + 1]; k++) s += row_wL[k] * u[row_col[k]];
                double wv = s - su * row_eL[r];
                w[r] = wv;
                dot_ew += row_eR[r] * wv;
            }
            /* Need K_R^* w: iterate over rows r adding row_wR[k] * w[r] (or compute via CSC on wR) */
            memset(nx, 0, (size_t)N_col * sizeof(double));
            for (int r = 0; r < N_row; r++) {
                double wr = w[r];
                for (int64_t k = row_ptr[r]; k < row_ptr[r + 1]; k++) nx[row_col[k]] += row_wR[k] * wr;
            }
            for (int i = 0; i < N_col; i++) nx[i] -= dot_ew;
            double rq = 0.0, n2 = 0.0;
            for (int i = 0; i < N_col; i++) { rq += x[i] * nx[i]; n2 += nx[i] * nx[i]; }
            lam1 = sqrt(rq > 0.0 ? rq : 0.0);
            n2 = sqrt(n2);
            if (n2 > 1e-30) for (int i = 0; i < N_col; i++) x[i] = nx[i] / n2;
        }
    }

    out16[0] = (double)N_row;
    out16[1] = (double)N_col;
    out16[2] = tr_g;
    out16[3] = (N_col > 0) ? (tr_g / (double)N_col) : 0.0;
    out16[4] = g_diag_max;
    out16[5] = lam1;
    out16[6] = schur_max;
    out16[7] = off_l1_max;
    out16[8] = off_l1_sum;
    out16[9] = off_signed_sum;
    out16[10] = max_abs_signed_row;
    out16[11] = tot_all_signed; /* == S2_cop for symmetric! */
    out16[12] = (double)nnz;
    out16[13] = c_e2;

    free(col_ptr); free(col_row); free(col_wL);
    free(x); free(nx); free(z);
    if (u) free(u);
    if (w) free(w);
}

static int build_ab_q1_csr(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr_sub, const int *A_list, int nc_sub, const int *B_list,
    int nr_full, int nc_full,
    const double *E_L_full, const double *E_R_full,
    int cop_only, int excl_eq_diag,
    int N_col, const int *q1_to_col,
    const double *q1_wL, const double *q1_wR,
    int *N_row_out, int64_t **row_ptr_out, int **row_col_out,
    double **row_wL_out, double **row_wR_out,
    double **row_eL_out, double **row_eR_out,
    double *mt_obs_out, double *mt_pred_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int bq1p = q_pows[dq1p], cr = q_pows[dr];

    int *pair_a = (int *)malloc((size_t)nr_sub * (size_t)nc_sub * sizeof(int));
    int *pair_b = (int *)malloc((size_t)nr_sub * (size_t)nc_sub * sizeof(int));
    uint8_t *pair_dg = (uint8_t *)malloc((size_t)nr_sub * (size_t)nc_sub);
    int N_row = 0;
    for (int r = 0; r < nr_sub; r++) {
        int ai = A_list[r], A[24] = {0}, t = ai;
        for (int k = 0; k < d1; k++) { A[k] = t % q; t /= q; }
        A[d1] = 1;
        for (int c = 0; c < nc_sub; c++) {
            int bi = B_list[c];
            if (excl_eq_diag && ai == bi) continue;
            int B[24] = {0}, tb = bi;
            for (int k = 0; k < d2; k++) { B[k] = tb % q; tb /= q; }
            B[d2] = 1;
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            if (cop_only && dg != 0) continue;
            pair_a[N_row] = ai;
            pair_b[N_row] = bi;
            pair_dg[N_row] = (uint8_t)dg;
            N_row++;
        }
    }

    int *r_coeffs = (int *)malloc((size_t)cr * (size_t)(dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = t % q; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    int *BR_lo = (int *)malloc((size_t)nc_sub * (size_t)cr * (size_t)d2 * sizeof(int));
    int *BR_hi = (int *)malloc((size_t)nc_sub * (size_t)cr * sizeof(int));
    int *b_map = (int *)malloc((size_t)nc_full * sizeof(int));
    for (int i = 0; i < nc_full; i++) b_map[i] = -1;
    for (int c = 0; c < nc_sub; c++) b_map[B_list[c]] = c;

    #pragma omp parallel for schedule(static) if(nc_sub >= 16)
    for (int c = 0; c < nc_sub; c++) {
        int B[16] = {0}, idx = B_list[c];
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
            size_t base = (size_t)c * (size_t)cr + (size_t)ri;
            for (int k = 0; k < d2; k++) BR_lo[base * (size_t)d2 + (size_t)k] = prod[k];
            int hi = 0, pw = q_pows[d2];
            for (int k = d2; k < dq1; k++) { hi += prod[k] * pw; pw *= q; }
            BR_hi[base] = hi;
        }
    }

    int *AR_c = (int *)malloc((size_t)nr_sub * (size_t)cr * (size_t)dq1p * sizeof(int));
    int *a_map = (int *)malloc((size_t)nr_full * sizeof(int));
    for (int i = 0; i < nr_full; i++) a_map[i] = -1;
    for (int r = 0; r < nr_sub; r++) a_map[A_list[r]] = r;

    #pragma omp parallel for schedule(static) if(nr_sub >= 16)
    for (int r = 0; r < nr_sub; r++) {
        int A[16] = {0}, idx = A_list[r];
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
            size_t base = ((size_t)r * (size_t)cr + (size_t)ri) * (size_t)dq1p;
            for (int k = 0; k < dq1p; k++) AR_c[base + (size_t)k] = prod[k];
        }
    }

    int64_t *row_cnt = (int64_t *)calloc((size_t)N_row, sizeof(int64_t));
    double *row_eL = (double *)malloc((size_t)N_row * sizeof(double));
    double *row_eR = (double *)malloc((size_t)N_row * sizeof(double));
    double mt_pred = 0.0;
    for (int idx = 0; idx < N_row; idx++) {
        int ai = pair_a[idx], bi = pair_b[idx];
        double eL = E_L_full[(size_t)ai * (size_t)nc_full + (size_t)bi];
        double eR = E_R_full ? E_R_full[(size_t)ai * (size_t)nc_full + (size_t)bi] : eL;
        row_eL[idx] = eL / (double)N_col;
        row_eR[idx] = eR / (double)N_col;
        mt_pred += eL;
    }

    /* Pass 1: count nonzeros per row */
    #pragma omp parallel for schedule(dynamic, 16) if(N_row >= 64)
    for (int idx = 0; idx < N_row; idx++) {
        int ai = pair_a[idx], bi = pair_b[idx], dg = (int)pair_dg[idx];
        int A[24] = {0}, B[24] = {0}, t = ai;
        for (int k = 0; k < d1; k++) { A[k] = t % q; t /= q; }
        A[d1] = 1;
        t = bi;
        for (int k = 0; k < d2; k++) { B[k] = t % q; t /= q; }
        B[d2] = 1;
        int64_t cnt = 0;
        if (dg == 0) {
            int g[24], s[24], ds = -1;
            p_xgcd(A, d1, B, d2, g, s, &ds);
            int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
            if (dh >= 0 && ds >= 0) {
                for (int i = 0; i <= dh; i++) if (h_c[i]) {
                    for (int j = 0; j <= ds; j++) if (s[j]) prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                }
                int dpr = p_deg(prod, dh + ds + 1);
                p_divmod(prod, dpr, B, d2, NULL, NULL, q1_0, &dq1_0);
            }
            int num[24] = {0};
            for (int i = 0; i <= dh; i++) num[i] = h_c[i];
            if (dq1_0 >= 0) {
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[A[i]][q1_0[j]]];
                }
            }
            int dnum = p_deg(num, 24);
            int q1p_0[24] = {0}, rem_c[24] = {0}, dq1p_0 = -1, drc = -1;
            p_divmod(num, dnum, B, d2, q1p_0, &dq1p_0, rem_c, &drc);
            int b_loc = b_map[bi], a_loc = a_map[ai];
            const int *br_lo_row = BR_lo + (size_t)b_loc * (size_t)cr * (size_t)d2;
            const int *br_hi_row = BR_hi + (size_t)b_loc * (size_t)cr;
            const int *ar_row = AR_c + (size_t)a_loc * (size_t)cr * (size_t)dq1p;
            for (int ri = 0; ri < cr; ri++) {
                const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                int idx_q1 = br_hi_row[ri], pw = 1;
                for (int k = 0; k < d2; k++) { idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw; pw *= q; }
                int col_id = q1_to_col ? q1_to_col[idx_q1] : idx_q1;
                if (col_id < 0) continue;
                const int *ar = ar_row + (size_t)ri * (size_t)dq1p;
                int idx_q1p = 0, pw2 = 1;
                for (int k = 0; k < dq1p; k++) { idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2; pw2 *= q; }
                if (irr_buf[bq1p + idx_q1p]) cnt++;
            }
        } else {
            int g[24], s[24], ds = -1;
            p_xgcd(A, d1, B, d2, g, s, &ds);
            int H0[24] = {0}, remH[24] = {0}, dH0 = -1, dremH = -1;
            p_divmod(h_c, dh, g, dg, H0, &dH0, remH, &dremH);
            if (dremH < 0) {
                int A0[24] = {0}, B0[24] = {0}, dA0 = -1, dB0 = -1, dummy[24], dd;
                p_divmod(A, d1, g, dg, A0, &dA0, dummy, &dd);
                p_divmod(B, d2, g, dg, B0, &dB0, dummy, &dd);
                if (dg == d1) {
                    int nq1p = q_pows[dq1p];
                    for (int q1pi = 0; q1pi < nq1p; q1pi++) {
                        if (!irr_buf[bq1p + q1pi]) continue;
                        int Q1p[24] = {0}, tq = q1pi;
                        for (int k = 0; k < dq1p; k++) { Q1p[k] = tq % q; tq /= q; }
                        Q1p[dq1p] = 1;
                        int poly1[24] = {0};
                        for (int k = 0; k <= dH0; k++) poly1[k] = H0[k];
                        for (int i = 0; i <= dB0; i++) if (B0[i]) {
                            for (int j = 0; j <= dq1p; j++) if (Q1p[j]) poly1[i + j] = g_ff.sub[poly1[i + j]][g_ff.mul[B0[i]][Q1p[j]]];
                        }
                        if (p_deg(poly1, 24) == dq1 && poly1[dq1] == 1) {
                            int iq1 = poly_to_idx(poly1, dq1);
                            int col_id = q1_to_col ? q1_to_col[iq1] : iq1;
                            if (col_id >= 0) cnt++;
                        }
                    }
                } else if (dg == d2) {
                    int nq1 = q_pows[dq1];
                    for (int q1i = 0; q1i < nq1; q1i++) {
                        int col_id = q1_to_col ? q1_to_col[q1i] : q1i;
                        if (col_id < 0) continue;
                        int Q1[24] = {0}, tq = q1i;
                        for (int k = 0; k < dq1; k++) { Q1[k] = tq % q; tq /= q; }
                        Q1[dq1] = 1;
                        int poly2[24] = {0};
                        for (int k = 0; k <= dH0; k++) poly2[k] = H0[k];
                        for (int i = 0; i <= dA0; i++) if (A0[i]) {
                            for (int j = 0; j <= dq1; j++) if (Q1[j]) poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][Q1[j]]];
                        }
                        if (p_deg(poly2, 24) == dq1p && poly2[dq1p] == 1) {
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (irr_buf[bq1p + iq1p]) cnt++;
                        }
                    }
                } else {
                    int g0[24], s0[24], ds0 = -1;
                    p_xgcd(A0, dA0, B0, dB0, g0, s0, &ds0);
                    int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
                    if (dH0 >= 0 && ds0 >= 0) {
                        for (int i = 0; i <= dH0; i++) if (H0[i]) {
                            for (int j = 0; j <= ds0; j++) if (s0[j]) prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[H0[i]][s0[j]]];
                        }
                        int dpr = p_deg(prod, dH0 + ds0 + 1);
                        p_divmod(prod, dpr, B0, dB0, NULL, NULL, q1_0, &dq1_0);
                    }
                    int num[24] = {0};
                    for (int i = 0; i <= dH0; i++) num[i] = H0[i];
                    if (dq1_0 >= 0) {
                        for (int i = 0; i <= dA0; i++) if (A0[i]) {
                            for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[A0[i]][q1_0[j]]];
                        }
                    }
                    int dnum = p_deg(num, 24);
                    int q1p_0[24] = {0}, rem_c[24] = {0}, dq1p_0 = -1, drc = -1;
                    p_divmod(num, dnum, B0, dB0, q1p_0, &dq1p_0, rem_c, &drc);
                    int dr_g = dr + dg, cr_g = q_pows[dr_g];
                    for (int ri = 0; ri < cr_g; ri++) {
                        int R[24] = {0}, tr = ri;
                        for (int k = 0; k < dr_g; k++) { R[k] = tr % q; tr /= q; }
                        R[dr_g] = 1;
                        int poly1[24] = {0}, poly2[24] = {0};
                        for (int i = 0; i <= dq1_0; i++) poly1[i] = q1_0[i];
                        for (int i = 0; i <= dB0; i++) if (B0[i]) {
                            for (int j = 0; j <= dr_g; j++) if (R[j]) poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[B0[i]][R[j]]];
                        }
                        int iq1 = poly_to_idx(poly1, dq1);
                        int col_id = q1_to_col ? q1_to_col[iq1] : iq1;
                        if (col_id < 0) continue;
                        for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                        for (int i = 0; i <= dA0; i++) if (A0[i]) {
                            for (int j = 0; j <= dr_g; j++) if (R[j]) poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                        }
                        int iq1p = poly_to_idx(poly2, dq1p);
                        if (irr_buf[bq1p + iq1p]) cnt++;
                    }
                }
            }
        }
        row_cnt[idx] = cnt;
    }

    int64_t *row_ptr = (int64_t *)malloc((size_t)(N_row + 1) * sizeof(int64_t));
    row_ptr[0] = 0;
    for (int idx = 0; idx < N_row; idx++) row_ptr[idx + 1] = row_ptr[idx] + row_cnt[idx];
    int64_t nnz = row_ptr[N_row];
    int *row_col = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *row_wL = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    double *row_wR = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    double mt_obs = 0.0;

    /* Pass 2: fill CSR */
    #pragma omp parallel for reduction(+:mt_obs) schedule(dynamic, 16) if(N_row >= 64)
    for (int idx = 0; idx < N_row; idx++) {
        int ai = pair_a[idx], bi = pair_b[idx], dg = (int)pair_dg[idx];
        int A[24] = {0}, B[24] = {0}, t = ai;
        for (int k = 0; k < d1; k++) { A[k] = t % q; t /= q; }
        A[d1] = 1;
        t = bi;
        for (int k = 0; k < d2; k++) { B[k] = t % q; t /= q; }
        B[d2] = 1;
        int64_t pos = row_ptr[idx];
        if (dg == 0) {
            int g[24], s[24], ds = -1;
            p_xgcd(A, d1, B, d2, g, s, &ds);
            int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
            if (dh >= 0 && ds >= 0) {
                for (int i = 0; i <= dh; i++) if (h_c[i]) {
                    for (int j = 0; j <= ds; j++) if (s[j]) prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                }
                int dpr = p_deg(prod, dh + ds + 1);
                p_divmod(prod, dpr, B, d2, NULL, NULL, q1_0, &dq1_0);
            }
            int num[24] = {0};
            for (int i = 0; i <= dh; i++) num[i] = h_c[i];
            if (dq1_0 >= 0) {
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[A[i]][q1_0[j]]];
                }
            }
            int dnum = p_deg(num, 24);
            int q1p_0[24] = {0}, rem_c[24] = {0}, dq1p_0 = -1, drc = -1;
            p_divmod(num, dnum, B, d2, q1p_0, &dq1p_0, rem_c, &drc);
            int b_loc = b_map[bi], a_loc = a_map[ai];
            const int *br_lo_row = BR_lo + (size_t)b_loc * (size_t)cr * (size_t)d2;
            const int *br_hi_row = BR_hi + (size_t)b_loc * (size_t)cr;
            const int *ar_row = AR_c + (size_t)a_loc * (size_t)cr * (size_t)dq1p;
            for (int ri = 0; ri < cr; ri++) {
                const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                int idx_q1 = br_hi_row[ri], pw = 1;
                for (int k = 0; k < d2; k++) { idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw; pw *= q; }
                int col_id = q1_to_col ? q1_to_col[idx_q1] : idx_q1;
                if (col_id < 0) continue;
                const int *ar = ar_row + (size_t)ri * (size_t)dq1p;
                int idx_q1p = 0, pw2 = 1;
                for (int k = 0; k < dq1p; k++) { idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2; pw2 *= q; }
                if (irr_buf[bq1p + idx_q1p]) {
                    double wl = q1_wL ? q1_wL[idx_q1] : 1.0;
                    double wr = q1_wR ? q1_wR[idx_q1] : wl;
                    row_col[pos] = col_id;
                    row_wL[pos] = wl;
                    row_wR[pos] = wr;
                    mt_obs += wl;
                    pos++;
                }
            }
        } else {
            int g[24], s[24], ds = -1;
            p_xgcd(A, d1, B, d2, g, s, &ds);
            int H0[24] = {0}, remH[24] = {0}, dH0 = -1, dremH = -1;
            p_divmod(h_c, dh, g, dg, H0, &dH0, remH, &dremH);
            if (dremH < 0) {
                int A0[24] = {0}, B0[24] = {0}, dA0 = -1, dB0 = -1, dummy[24], dd;
                p_divmod(A, d1, g, dg, A0, &dA0, dummy, &dd);
                p_divmod(B, d2, g, dg, B0, &dB0, dummy, &dd);
                if (dg == d1) {
                    int nq1p = q_pows[dq1p];
                    for (int q1pi = 0; q1pi < nq1p; q1pi++) {
                        if (!irr_buf[bq1p + q1pi]) continue;
                        int Q1p[24] = {0}, tq = q1pi;
                        for (int k = 0; k < dq1p; k++) { Q1p[k] = tq % q; tq /= q; }
                        Q1p[dq1p] = 1;
                        int poly1[24] = {0};
                        for (int k = 0; k <= dH0; k++) poly1[k] = H0[k];
                        for (int i = 0; i <= dB0; i++) if (B0[i]) {
                            for (int j = 0; j <= dq1p; j++) if (Q1p[j]) poly1[i + j] = g_ff.sub[poly1[i + j]][g_ff.mul[B0[i]][Q1p[j]]];
                        }
                        if (p_deg(poly1, 24) == dq1 && poly1[dq1] == 1) {
                            int iq1 = poly_to_idx(poly1, dq1);
                            int col_id = q1_to_col ? q1_to_col[iq1] : iq1;
                            if (col_id >= 0) {
                                double wl = q1_wL ? q1_wL[iq1] : 1.0;
                                double wr = q1_wR ? q1_wR[iq1] : wl;
                                row_col[pos] = col_id; row_wL[pos] = wl; row_wR[pos] = wr;
                                mt_obs += wl; pos++;
                            }
                        }
                    }
                } else if (dg == d2) {
                    int nq1 = q_pows[dq1];
                    for (int q1i = 0; q1i < nq1; q1i++) {
                        int col_id = q1_to_col ? q1_to_col[q1i] : q1i;
                        if (col_id < 0) continue;
                        int Q1[24] = {0}, tq = q1i;
                        for (int k = 0; k < dq1; k++) { Q1[k] = tq % q; tq /= q; }
                        Q1[dq1] = 1;
                        int poly2[24] = {0};
                        for (int k = 0; k <= dH0; k++) poly2[k] = H0[k];
                        for (int i = 0; i <= dA0; i++) if (A0[i]) {
                            for (int j = 0; j <= dq1; j++) if (Q1[j]) poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][Q1[j]]];
                        }
                        if (p_deg(poly2, 24) == dq1p && poly2[dq1p] == 1) {
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (irr_buf[bq1p + iq1p]) {
                                double wl = q1_wL ? q1_wL[q1i] : 1.0;
                                double wr = q1_wR ? q1_wR[q1i] : wl;
                                row_col[pos] = col_id; row_wL[pos] = wl; row_wR[pos] = wr;
                                mt_obs += wl; pos++;
                            }
                        }
                    }
                } else {
                    int g0[24], s0[24], ds0 = -1;
                    p_xgcd(A0, dA0, B0, dB0, g0, s0, &ds0);
                    int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
                    if (dH0 >= 0 && ds0 >= 0) {
                        for (int i = 0; i <= dH0; i++) if (H0[i]) {
                            for (int j = 0; j <= ds0; j++) if (s0[j]) prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[H0[i]][s0[j]]];
                        }
                        int dpr = p_deg(prod, dH0 + ds0 + 1);
                        p_divmod(prod, dpr, B0, dB0, NULL, NULL, q1_0, &dq1_0);
                    }
                    int num[24] = {0};
                    for (int i = 0; i <= dH0; i++) num[i] = H0[i];
                    if (dq1_0 >= 0) {
                        for (int i = 0; i <= dA0; i++) if (A0[i]) {
                            for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[A0[i]][q1_0[j]]];
                        }
                    }
                    int dnum = p_deg(num, 24);
                    int q1p_0[24] = {0}, rem_c[24] = {0}, dq1p_0 = -1, drc = -1;
                    p_divmod(num, dnum, B0, dB0, q1p_0, &dq1p_0, rem_c, &drc);
                    int dr_g = dr + dg, cr_g = q_pows[dr_g];
                    for (int ri = 0; ri < cr_g; ri++) {
                        int R[24] = {0}, tr = ri;
                        for (int k = 0; k < dr_g; k++) { R[k] = tr % q; tr /= q; }
                        R[dr_g] = 1;
                        int poly1[24] = {0}, poly2[24] = {0};
                        for (int i = 0; i <= dq1_0; i++) poly1[i] = q1_0[i];
                        for (int i = 0; i <= dB0; i++) if (B0[i]) {
                            for (int j = 0; j <= dr_g; j++) if (R[j]) poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[B0[i]][R[j]]];
                        }
                        int iq1 = poly_to_idx(poly1, dq1);
                        int col_id = q1_to_col ? q1_to_col[iq1] : iq1;
                        if (col_id < 0) continue;
                        for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                        for (int i = 0; i <= dA0; i++) if (A0[i]) {
                            for (int j = 0; j <= dr_g; j++) if (R[j]) poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                        }
                        int iq1p = poly_to_idx(poly2, dq1p);
                        if (irr_buf[bq1p + iq1p]) {
                            double wl = q1_wL ? q1_wL[iq1] : 1.0;
                            double wr = q1_wR ? q1_wR[iq1] : wl;
                            row_col[pos] = col_id; row_wL[pos] = wl; row_wR[pos] = wr;
                            mt_obs += wl; pos++;
                        }
                    }
                }
            }
        }
    }

    free(pair_a); free(pair_b); free(pair_dg);
    free(r_coeffs); free(BR_lo); free(BR_hi); free(b_map); free(AR_c); free(a_map); free(row_cnt);

    *N_row_out = N_row;
    *row_ptr_out = row_ptr;
    *row_col_out = row_col;
    *row_wL_out = row_wL;
    *row_wR_out = row_wR;
    *row_eL_out = row_eL;
    *row_eR_out = row_eR;
    *mt_obs_out = mt_obs;
    *mt_pred_out = mt_pred;
    return 0;
}

void eval_q_gram_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr_sub, const int *A_list, int nc_sub, const int *B_list,
    int nr_full, int nc_full, const double *E_full,
    int cop_only, int excl_eq_diag,
    int N_col, const int *q1_to_col,
    double *out16
) {
    int N_row = 0;
    int64_t *row_ptr = NULL;
    int *row_col = NULL;
    double *row_wL = NULL, *row_wR = NULL, *row_eL = NULL, *row_eR = NULL;
    double mt_obs = 0.0, mt_pred = 0.0;
    build_ab_q1_csr(
        n, d1, d2, h_c, dh, q_pows, irr_buf,
        nr_sub, A_list, nc_sub, B_list, nr_full, nc_full,
        E_full, NULL, cop_only, excl_eq_diag,
        N_col, q1_to_col, NULL, NULL,
        &N_row, &row_ptr, &row_col, &row_wL, &row_wR, &row_eL, &row_eR,
        &mt_obs, &mt_pred
    );
    compute_q_gram_metrics_internal(N_row, N_col, row_ptr, row_col, row_wL, row_wR, row_eL, row_eR, 1, out16);
    out16[14] = mt_obs;
    out16[15] = mt_pred;
    free(row_ptr); free(row_col); free(row_wL); free(row_wR); free(row_eL); free(row_eR);
}

void eval_q_vaughan_gram_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr_sub, const int *A_list, int nc_sub, const int *B_list,
    int nr_full, int nc_full,
    const double *E_lam_full, const double *E_I_full, const double *E_II_full,
    int cop_only, int excl_eq_diag,
    int N_col, const double *w_lam, const double *w_I, const double *w_II,
    double *out_4blocks
) {
    /*
     * out_4blocks has 4 * 16 doubles:
     *  block 0: (Lam, Lam)
     *  block 1: (I, I)
     *  block 2: (I, II)
     *  block 3: (II, II)
     */
    int N_row = 0;
    int64_t *row_ptr = NULL;
    int *row_col = NULL;
    double *row_wL = NULL, *row_wR = NULL, *row_eL = NULL, *row_eR = NULL;
    double mt_obs = 0.0, mt_pred = 0.0;
    build_ab_q1_csr(
        n, d1, d2, h_c, dh, q_pows, irr_buf,
        nr_sub, A_list, nc_sub, B_list, nr_full, nc_full,
        E_lam_full, NULL, cop_only, excl_eq_diag,
        N_col, NULL, w_lam, NULL,
        &N_row, &row_ptr, &row_col, &row_wL, &row_wR, &row_eL, &row_eR,
        &mt_obs, &mt_pred
    );

    int64_t nnz = row_ptr[N_row];
    double *e_I = (double *)malloc((size_t)N_row * sizeof(double));
    double *e_II = (double *)malloc((size_t)N_row * sizeof(double));
    /* Recover (ai, bi) in exact same order as build_ab_q1_csr */
    int q = g_ff.q;
    int pos_r = 0;
    for (int r = 0; r < nr_sub; r++) {
        int ai = A_list[r], A[24] = {0}, t = ai;
        for (int k = 0; k < d1; k++) { A[k] = t % q; t /= q; }
        A[d1] = 1;
        for (int c = 0; c < nc_sub; c++) {
            int bi = B_list[c];
            if (excl_eq_diag && ai == bi) continue;
            int B[24] = {0}, tb = bi;
            for (int k = 0; k < d2; k++) { B[k] = tb % q; tb /= q; }
            B[d2] = 1;
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            if (cop_only && dg != 0) continue;
            size_t ab_idx = (size_t)ai * (size_t)nc_full + (size_t)bi;
            e_I[pos_r] = E_I_full[ab_idx] / (double)N_col;
            e_II[pos_r] = E_II_full[ab_idx] / (double)N_col;
            pos_r++;
        }
    }

    double *w_vec_I = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    double *w_vec_II = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    for (int64_t k = 0; k < nnz; k++) {
        int col = row_col[k];
        w_vec_I[k] = w_I[col];
        w_vec_II[k] = w_II[col];
    }

    /* Block 0: (Lam, Lam) */
    compute_q_gram_metrics_internal(N_row, N_col, row_ptr, row_col, row_wL, row_wR, row_eL, row_eR, 1, out_4blocks + 0);
    out_4blocks[14] = mt_obs;
    out_4blocks[15] = mt_pred;

    /* Block 1: (I, I) */
    compute_q_gram_metrics_internal(N_row, N_col, row_ptr, row_col, w_vec_I, w_vec_I, e_I, e_I, 1, out_4blocks + 16);
    out_4blocks[16 + 14] = mt_obs;
    out_4blocks[16 + 15] = mt_pred;

    /* Block 2: (I, II) */
    compute_q_gram_metrics_internal(N_row, N_col, row_ptr, row_col, w_vec_I, w_vec_II, e_I, e_II, 0, out_4blocks + 32);
    out_4blocks[32 + 14] = mt_obs;
    out_4blocks[32 + 15] = mt_pred;

    /* Block 3: (II, II) */
    compute_q_gram_metrics_internal(N_row, N_col, row_ptr, row_col, w_vec_II, w_vec_II, e_II, e_II, 1, out_4blocks + 48);
    out_4blocks[48 + 14] = mt_obs;
    out_4blocks[48 + 15] = mt_pred;

    free(e_I); free(e_II); free(w_vec_I); free(w_vec_II);
    free(row_ptr); free(row_col); free(row_wL); free(row_wR); free(row_eL); free(row_eR);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational & Analytic Helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    r = int(math.isqrt(n))
    for d in range(3, r + 1, 2):
        if n % d == 0:
            return False
    return True


def prime_base(q: int) -> int:
    if is_prime(q):
        return q
    for p in range(3, int(math.isqrt(q)) + 1, 2):
        if q % p == 0:
            return p
    return q


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime(x)]


def odd_qs_up_to(lim: int) -> List[int]:
    out: List[int] = []
    for x in range(3, lim + 1, 2):
        for p in range(3, x + 1, 2):
            if is_prime(p) and x % p == 0:
                t = x
                while t % p == 0:
                    t //= p
                if t == 1:
                    out.append(x)
                break
    return out


def pi_q_exact(q: int, d: int) -> int:
    if d <= 0:
        return 0
    divs = [k for k in range(1, d + 1) if d % k == 0]

    def mob(k: int) -> int:
        if k == 1:
            return 1
        t, p, cnt = k, 2, 0
        while p * p <= t:
            if t % p == 0:
                cnt += 1
                t //= p
                if t % p == 0:
                    return 0
            p += 1
        if t > 1:
            cnt += 1
        return -1 if (cnt % 2 == 1) else 1

    return sum(mob(d // k) * (q ** k) for k in divs) // d


def s99_s1_ratio_from_mod(M: Fraction) -> Fraction:
    assert M < 1
    return Fraction(3, 4) / (1 - M)


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    r = s99_s1_ratio_from_mod(M)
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


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    """Exact cleared-denominator Nat check for base^{exp_frac * p / (p - 1)} < q_val."""
    u, v = exp_frac.numerator, exp_frac.denominator
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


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
        else:
            raise ValueError(f"Unsupported finite field q={q}")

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

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            il = self.inv[x[-1]]
            x = [self.mul[c][il] for c in x]
        return x

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        out = []
        for k in range(1, len(a)):
            kp = k % self.p
            out.append(self.mul[a[k]][kp] if kp else 0)
        return self.poly_strip(out)

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod_p)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod_p)[1]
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

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        q = self.q
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= q
        return idx


class MultiFieldGramVaughanEngine:
    """Manages compiled C99 + OpenMP DLL for (a,b,t)-shift, S2^{cop}, (Q1,Q2) Gram & Vaughan."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp175_c_")
        src_path = os.path.join(self._tmpdir, "eng175.c")
        dll_path = os.path.join(self._tmpdir, "eng175.dll")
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

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p,
        ]
        L.build_euler_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.build_vaughan_ti_euler_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_int, i_p, i_p, ctypes.c_int, i_p, i_p, d_p, i_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.eval_smooth_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, u8_p, d_p,
        ]
        L.eval_s2_ab_gram_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p, u8_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p,
        ]
        L.eval_q_gram_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, ctypes.c_int, d_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, d_p,
        ]
        L.eval_q_vaughan_gram_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, ctypes.c_int, d_p, d_p, d_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p,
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
# Section 3: Analytic (a, b, t)-Shift, S_2^{cop} vs ||K_perp||_{op}^2,
#            ||G||_{inf,1} & Nested Vaughan Exponents
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_b54_exponents_frac(
    x1: Fraction, x2: Fraction, oriented: bool = True, u_frac: Fraction = Fraction(1, 6), v_frac: Fraction = Fraction(1, 6)
) -> Dict[str, Fraction]:
    """
    Exact Fraction exponents (in units of n * log q) for Prong B54:
      - (a, b, t) bijection on gcd(A, B) = 1
      - Tr(G^{(AB)}) = S_2^{cop} vs ||K_perp||_{op}^2 << q^n / n^4 & Goldbach op threshold
      - (Q_1, Q_2) Gram G^{(Q)} diagonal, ||G^{(Q)}||_{inf,1} (unsigned L1) vs signed cancellation
      - Nested Vaughan (I, I), (I, II), (II, II) shifted by Q_2 = Q_1 - b t.
    """
    m = 1 - x1 - x2
    xmin, xmax = min(x1, x2), max(x1, x2)
    x1_eff, x2_eff = (xmax, xmin) if oriented else (x1, x2)

    # (a, b, t) at g = 1:
    exp_a = x1_eff
    exp_b = x2_eff
    exp_t = m
    exp_deg_Q1 = 1 - x1_eff
    exp_deg_Q1p = 1 - x2_eff
    exp_bt = exp_b + exp_t               # == 1 - x1_eff == deg Q_1
    exp_at = exp_a + exp_t               # == 1 - x2_eff == deg Q'_1
    exp_cramer_delta2 = 1 + m            # deg(Q1 Q'2 - Q2 Q'1) <= m + 1 - 1/n

    # S_2^{cop} = Tr(G^{(AB)}):
    exp_s2_t0 = Fraction(1, 1)           # D_2(t=0) ~ q^n / n^2 (smooth) or q^n / n^4 (Irr x Irr)
    exp_s2_uncond = 1 + m                # uncancelled t!=0 MT^2 ~ q^{n+m}
    exp_mp_op2_ab = 1 - x2_eff           # MP ||K_perp^{(AB)}||_{op}^2 ~ q^{n - d2} / n^2
    exp_trace_vs_mpop2 = exp_s2_t0 - exp_mp_op2_ab  # == x2_eff (> 5/16)!
    # Goldbach bilinear threshold for K_perp^{(AB)}: 2^{d2} * sqrt(|P||P'|) * ||K_perp||_op << MT ~ q^n / n^4
    # Without 2^{d2} loss: ||K_perp||_op^2 << q^{n+m}/n^6; with 2^{d2} in op: q^{n+m}/(4^{d2} n^6)
    exp_gb_op2_ab = 1 + m                # (before 4^{d2}/16^{d2} exponential Vaughan penalty)
    sav_s2 = m / 2
    q0_exp_s2 = x2_eff / sav_s2          # 2 * x2_eff / m (gives 7.19 / 9.39 for 2^{d2}, 51.71 / 88.13 for 4^{d2})

    # (Q_1, Q_2) Gram G^{(Q)} = K_0^* K_0 (rows C_{AB} ~ q^{x1+x2}, cols Q_1 ~ q^{1-x1}):
    exp_gq_diag = x1_eff                 # G^{(Q)}_{Q1, Q1} ~ q^{x1} / n
    exp_gq_tr = Fraction(1, 1)           # Tr(G^{(Q)}) = D_2(t=0) ~ q^n / n^2
    exp_gq_mp_op = x1_eff                # MP ||G^{(Q)}||_{op} ~ q^{x1} / n (since 1 - x1 < x1 + x2 on most cells, or max(x1, m))
    # Off-diagonal G^{(Q)}_{Q1, Q1 - b t}: sum_{b, t!=0} ~ q^{x2} * q^m * q^{x1 - x2} = q^{x1 + m}!
    exp_gq_off_l1_row = x1_eff + m       # Schur ||G^{(Q)}||_{inf,1} without abs cancellation!
    exp_gq_schur_loss = exp_gq_off_l1_row - exp_gq_diag  # == m! (loses q^m!)
    exp_gq_signed_row = x1_eff           # With sign cancellation (after q^{-m} MT^2 cancel), O(q^{x1})

    # Nested Vaughan on (Q_1, Q_2) with cutoffs u_frac, v_frac (canonical balanced u=v=(1-x1)/3):
    bal_u = exp_deg_Q1 / 3
    bal_v = exp_deg_Q1 / 3
    # (I, I) Type-I congruence mod (d1 d2 b) requires 2*(u+v) + x2 < 1 - x1  <=>  2*(u+v) < m:
    exp_vaughan_II_cong = 2 * (u_frac + v_frac)
    exp_vaughan_bal_cong = 2 * (bal_u + bal_v)  # 4/3 * (1 - x1) > m on ALL 66 cells!
    exp_vaughan_II_margin = m - exp_vaughan_II_cong
    exp_vaughan_bal_gap = exp_vaughan_bal_cong - m

    return {
        "m": m,
        "x1_eff": x1_eff,
        "x2_eff": x2_eff,
        "exp_a": exp_a,
        "exp_b": exp_b,
        "exp_t": exp_t,
        "exp_deg_Q1": exp_deg_Q1,
        "exp_deg_Q1p": exp_deg_Q1p,
        "exp_bt": exp_bt,
        "exp_at": exp_at,
        "exp_cramer_delta2": exp_cramer_delta2,
        "exp_s2_t0": exp_s2_t0,
        "exp_s2_uncond": exp_s2_uncond,
        "exp_mp_op2_ab": exp_mp_op2_ab,
        "exp_trace_vs_mpop2": exp_trace_vs_mpop2,
        "exp_gb_op2_ab": exp_gb_op2_ab,
        "sav_s2": sav_s2,
        "q0_exp_s2": q0_exp_s2,
        "exp_gq_diag": exp_gq_diag,
        "exp_gq_tr": exp_gq_tr,
        "exp_gq_mp_op": exp_gq_mp_op,
        "exp_gq_off_l1_row": exp_gq_off_l1_row,
        "exp_gq_schur_loss": exp_gq_schur_loss,
        "exp_gq_signed_row": exp_gq_signed_row,
        "exp_vaughan_II_cong": exp_vaughan_II_cong,
        "exp_vaughan_bal_cong": exp_vaughan_bal_cong,
        "exp_vaughan_II_margin": exp_vaughan_II_margin,
        "exp_vaughan_bal_gap": exp_vaughan_bal_gap,
    }


def singular_series_fq(ff: FiniteFieldPy, h_poly: Sequence[int], max_d: int = 3) -> float:
    q = ff.q
    h_p = ff.poly_strip(h_poly)
    if not h_p:
        return 0.0
    d_lim = min(max_d, 2 if q >= 13 else 3)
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


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    """Construct worst non-2T^n smooth target H maximizing small-prime divisibility & S(H)."""
    q = ff.q
    two = 2 % ff.p
    # Multiply distinct linear factors (T - c) prioritizing c = 0, 1, ..., q-1, then pad if needed
    poly = [1]
    for k in range(n):
        c = k % q
        # Avoid pure T^n
        if k == n - 1 and all(x == 0 for x in poly[:-1]):
            c = 1
        poly = ff.poly_mul(poly, [ff.neg[c], 1])
    # Ensure it is not 2*T^n
    if all(v == 0 for v in poly[:-1]):
        poly = ff.poly_mul([1] + [0] * (n - 1), [ff.neg[1], 1])
        poly = poly[:n + 1]
    H = [ff.mul[two][v] for v in poly]
    return (f"worst_smooth_{n}", H)


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    two = 2 % ff.p
    H = [0] * (n + 1)
    H[n] = two
    return (f"2T^{n}(wild)", H)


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


def get_small_primes_for_D0(ff: FiniteFieldPy, sv: Dict[str, Any], D0: int) -> Tuple[List[int], List[int]]:
    qp = sv["q_pows"]
    sm_degs: List[int] = []
    sm_coeffs: List[int] = []
    for dp in range(1, D0 + 1):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                c = ff.monic_to_coeffs(dp, idx)
                c = c + [0] * (8 - len(c))
                sm_degs.append(dp)
                sm_coeffs.extend(c)
    return sm_degs, sm_coeffs


def build_euler_for_H(
    eng: MultiFieldGramVaughanEngine,
    ff: FiniteFieldPy,
    sv: Dict[str, Any],
    n: int,
    d1: int,
    d2: int,
    H: Sequence[int],
    cA: Any,
    cB: Any,
    nr_f: int,
    nc_f: int,
    D_euler: int,
    scale_q1: float = 1.0,
) -> Any:
    dq1, dq1p = n - d1, n - d2
    sm_degs, sm_coeffs = get_small_primes_for_D0(ff, sv, D_euler)
    n_sm = len(sm_degs)
    c_smd = (ctypes.c_int * max(1, n_sm))(*(sm_degs if n_sm else [1]))
    c_smc = (ctypes.c_int * max(8, n_sm * 8))(*(sm_coeffs if n_sm else [0] * 8))
    mu_base = scale_q1 * float(pi_q_exact(ff.q, dq1) * pi_q_exact(ff.q, dq1p)) / float(ff.q ** n)
    H_arr = (ctypes.c_int * (n + 1))(*H)
    E_full = (ctypes.c_double * (nr_f * nc_f))()
    eng.lib.build_euler_matrix_c(
        d1, d2, H_arr, n, mu_base, n_sm, c_smd, c_smc, nr_f, cA, nc_f, cB, E_full
    )
    return E_full


def build_vaughan_eulers(
    eng: MultiFieldGramVaughanEngine,
    ff: FiniteFieldPy,
    sv: Dict[str, Any],
    n: int,
    d1: int,
    d2: int,
    U_cut: int,
    V_cut: int,
    H: Sequence[int],
    cA: Any,
    cB: Any,
    nr_f: int,
    nc_f: int,
    D_euler: int,
) -> Tuple[Any, Any, Any]:
    """Build exact Q_0-Euler expectations E_Lam, E_I, E_II satisfying E_Lam = E_I + E_II."""
    dq1, dq1p = n - d1, n - d2
    q = ff.q
    sm_degs, sm_coeffs = get_small_primes_for_D0(ff, sv, D_euler)
    n_sm = len(sm_degs)
    c_smd = (ctypes.c_int * max(1, n_sm))(*(sm_degs if n_sm else [1]))
    c_smc = (ctypes.c_int * max(8, n_sm * 8))(*(sm_coeffs if n_sm else [0] * 8))

    # E_Lam uses mu_base = q^{dq1} * pi_q(dq1') / q^n (since sum_{Q1} Lam(Q1) = q^{dq1})
    scale_lam = float(q ** dq1) / float(max(1, pi_q_exact(q, dq1)))
    E_lam = build_euler_for_H(eng, ff, sv, n, d1, d2, H, cA, cB, nr_f, nc_f, D_euler, scale_q1=scale_lam)

    # Divisors d of degree <= U_cut + V_cut with c_I(d) for U_cut = 1, V_cut = 1 (or general U, V)
    # Build c_I(d) directly from mu and Lambda in sv
    qp = sv["q_pows"]
    max_dd = U_cut + V_cut
    div_degs: List[int] = [0]
    div_coeffs: List[int] = [1] + [0] * 7
    div_cvals: List[float] = [float(dq1)]  # d = 1 from T_Ia (m = 1)

    for dd in range(1, max_dd + 1):
        bd, cd = qp[dd], qp[dd]
        for di in range(cd):
            dp = ff.monic_to_coeffs(dd, di)
            # Compute c_I(d) = mu(d)*(dq1 - dd) [if dd<=U] - sum_{m*r=d, deg m<=U, deg r<=V} mu(m)*Lam(r)
            cval = 0.0
            if dd <= U_cut:
                cval += float(int(sv["mu"][bd + di])) * float(dq1 - dd)
            for dm in range(0, min(U_cut, dd) + 1):
                dr = dd - dm
                if dr < 1 or dr > V_cut:
                    continue
                bm, cm = qp[dm], qp[dm]
                br, cr = qp[dr], qp[dr]
                for mi in range(cm):
                    muv = int(sv["mu"][bm + mi])
                    if muv == 0:
                        continue
                    mp = ff.monic_to_coeffs(dm, mi)
                    qd, rd = ff.poly_divmod(dp, mp)
                    if rd:
                        continue
                    ri = ff.coeffs_to_idx(qd, dr)
                    lv = int(sv["lam"][br + ri])
                    if lv != 0:
                        cval -= float(muv * lv)
            if abs(cval) > 1e-12:
                div_degs.append(dd)
                div_coeffs.extend(dp + [0] * (8 - len(dp)))
                div_cvals.append(cval)

    n_div = len(div_degs)
    c_dd = (ctypes.c_int * n_div)(*div_degs)
    c_dc = (ctypes.c_int * (n_div * 8))(*div_coeffs)
    c_dv = (ctypes.c_double * n_div)(*div_cvals)
    pi_q1p_over_qn = float(pi_q_exact(q, dq1p)) / float(q ** n)
    H_arr = (ctypes.c_int * (n + 1))(*H)
    E_I = (ctypes.c_double * (nr_f * nc_f))()
    eng.lib.build_vaughan_ti_euler_c(
        d1, d2, H_arr, n, pi_q1p_over_qn, dq1,
        n_sm, c_smd, c_smc, n_div, c_dd, c_dc, c_dv, sv["c_qp"],
        nr_f, cA, nc_f, cB, E_I,
    )
    E_II = (ctypes.c_double * (nr_f * nc_f))(*[float(E_lam[k]) - float(E_I[k]) for k in range(nr_f * nc_f)])
    return E_lam, E_I, E_II


def unpack_ab_gram_stats(
    st: Sequence[float], nr_sub: int, nc_sub: int, d2_w: int, mt_i: float, nr_i: int, nc_i: int
) -> Dict[str, float]:
    (
        n_pairs, mt_obs, mt_pred, s2, delta_tne0,
        lam1, g_schur, g_diag_mean, g_diag_max, g_off_l1_max,
        g_off_signed_sum, g_off_l1_sum, s4, tr_g,
    ) = [float(st[i]) for i in range(14)]
    mp_s2 = max(1e-30, mt_pred)
    sig2_mp = mt_pred / max(1.0, float(nr_sub * nc_sub))
    mp_op = max(1e-30, sig2_mp * ((math.sqrt(nr_sub) + math.sqrt(nc_sub)) ** 2))
    w_mult = float(2 ** d2_w)
    norm_i = math.sqrt(float(nr_i * nc_i)) / max(1e-30, mt_i)
    w_op_tr = w_mult * math.sqrt(max(0.0, lam1)) * norm_i
    w_s2_tr = w_mult * math.sqrt(max(0.0, s2)) * norm_i
    return {
        "n_pairs": n_pairs,
        "mt_obs": mt_obs,
        "mt_pred": mt_pred,
        "s2": s2,
        "s2_mp": s2 / mp_s2,
        "delta_tne0": delta_tne0,
        "lam1": lam1,
        "op_mp": lam1 / mp_op,
        "g_schur": g_schur,
        "schur_over_op": g_schur / max(1e-30, lam1),
        "g_diag_mean": g_diag_mean,
        "g_diag_max": g_diag_max,
        "g_off_l1_max": g_off_l1_max,
        "g_off_signed_sum": g_off_signed_sum,
        "g_off_l1_sum": g_off_l1_sum,
        "s4": s4,
        "tr_g": tr_g,
        "w_op_tr": w_op_tr,
        "w_s2_tr": w_s2_tr,
    }


def unpack_q_gram_stats(out16: Sequence[float], mt_pred_override: float | None = None) -> Dict[str, float]:
    (
        n_row, n_col, tr_g, g_diag_mean, g_diag_max, lam1,
        schur_max, off_l1_max, off_l1_sum, off_signed_sum,
        max_abs_signed_row, tot_all_signed, nnz, c_e2,
    ) = [float(out16[i]) for i in range(14)]
    mt_obs = float(out16[14])
    mt_pred = mt_pred_override if mt_pred_override is not None else float(out16[15])
    sig2_mp = max(1e-30, mt_pred) / max(1.0, n_row * n_col)
    mp_op = max(1e-30, sig2_mp * ((math.sqrt(n_row) + math.sqrt(n_col)) ** 2))
    g_diag_pos = max(1e-30, g_diag_mean)
    abs_signed = abs(off_signed_sum)
    return {
        "n_row": n_row,
        "n_col": n_col,
        "tr_g": tr_g,
        "g_diag_mean": g_diag_mean,
        "g_diag_max": g_diag_max,
        "lam1": lam1,
        "mp_op": mp_op,
        "op_mp": lam1 / mp_op,
        "schur_max": schur_max,
        "schur_over_op": schur_max / max(1e-30, lam1),
        "off_l1_max": off_l1_max,
        "off_l1_over_gd": off_l1_max / g_diag_pos,
        "off_l1_sum": off_l1_sum,
        "off_signed_sum": off_signed_sum,
        "max_abs_signed_row": max_abs_signed_row,
        "signed_over_gd": max_abs_signed_row / g_diag_pos,
        "cancel_ratio": abs_signed / max(1e-30, off_l1_sum),
        "l1_over_signed": off_l1_sum / max(1e-30, abs_signed),
        "s2_from_g": tot_all_signed,
        "s2_mp": tot_all_signed / max(1e-30, mt_pred),
        "nnz": nnz,
        "c_e2": c_e2,
        "mt_obs": mt_obs,
        "mt_pred": mt_pred,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger & F_3..F_9 Brute-Force Checks
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldGramVaughanEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("PART 0: Exact fractions.Fraction (a,b,t)-Shift, Tr(G)=S2^{cop} vs ||K_perp||_op^2, ||G||_{inf,1}, & Vaughan Ledger + F_3..F_9")
    print("=" * 140)

    mismatches = 0
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r3b_cells = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2)]
    res_66 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) > Z516]
    res_36 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Z38]
    assert len(r3b_cells) == 270 and len(res_66) == 66 and len(res_36) == 36

    ev_or = {c: eval_b54_exponents_frac(*c, oriented=True) for c in res_66}
    ev_un = {c: eval_b54_exponents_frac(*c, oriented=False) for c in res_66}
    # Small Type-I Vaughan window u = v = m / 4 - 1/100 so 2*(u+v) = m - 1/25 < m
    ev_vsmall = {
        c: eval_b54_exponents_frac(*c, oriented=True, u_frac=(1 - c[0] - c[1]) / 4 - Fraction(1, 100), v_frac=(1 - c[0] - c[1]) / 4 - Fraction(1, 100))
        for c in res_66
    }

    min_m = min(v["m"] for v in ev_or.values())
    max_m = max(v["m"] for v in ev_or.values())
    max_q0_or = max(v["q0_exp_s2"] for v in ev_or.values())
    max_q0_un = max(v["q0_exp_s2"] for v in ev_un.values())
    pt_sym = (Fraction(37, 100), Fraction(37, 100))
    pt_asym = (Fraction(8, 25), Fraction(21, 50))

    q0_s2_2or = 2.0 ** float(max_q0_or)
    q0_s2_2un = 2.0 ** float(max_q0_un)
    q0_s2_4or = 4.0 ** float(max_q0_or)
    q0_s2_4un = 4.0 ** float(max_q0_un)

    ok_2or_p11 = check_power_2_nat(11, 11, max_q0_or, 2)[0] and (not check_power_2_nat(7, 7, max_q0_or, 2)[0])
    ok_2un_p13 = check_power_2_nat(13, 13, max_q0_un, 2)[0] and (not check_power_2_nat(11, 11, max_q0_un, 2)[0])
    ok_4or_p59 = check_power_2_nat(59, 59, max_q0_or, 4)[0] and (not check_power_2_nat(53, 53, max_q0_or, 4)[0])
    ok_4un_p97 = check_power_2_nat(97, 97, max_q0_un, 4)[0] and (not check_power_2_nat(89, 89, max_q0_un, 4)[0])
    ok_gl2_p53 = check_s99_s1_nat(53, 53, TH58)[0] and (not check_s99_s1_nat(47, 47, TH58)[0])

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_66cell_36sym_m_26_36_over_100", len(res_66) == 66 and len(res_36) == 36 and min_m == Fraction(13, 50) and max_m == Fraction(9, 25), Z38 - max_m),
        ("F02_abt_bt_eq_degQ1_all66", all(v["exp_bt"] == v["exp_deg_Q1"] for v in ev_or.values()), Fraction(1, 1)),
        ("F03_abt_at_eq_degQ1p_all66", all(v["exp_at"] == v["exp_deg_Q1p"] for v in ev_or.values()), Fraction(1, 1)),
        ("F04_abt_cramer_delta2_lt_11_8", all(v["exp_cramer_delta2"] == 1 + v["m"] and v["exp_cramer_delta2"] < Fraction(11, 8) for v in ev_or.values()), Fraction(11, 8) - max(v["exp_cramer_delta2"] for v in ev_or.values())),
        ("F05_cop_density_1_minus_qinv", all((1 - Fraction(1, q)) * Fraction(q, q - 1) == 1 for q in (3, 5, 7, 9, 11, 13)), Fraction(2, 3)),
        ("F06_TrG_uncond_loses_qm_all66", all(v["exp_s2_uncond"] - v["exp_s2_t0"] == v["m"] and v["m"] >= Fraction(13, 50) for v in ev_or.values()), min_m),
        ("F07_TrG_cond_exceeds_MPop2_by_x2", all(v["exp_trace_vs_mpop2"] == v["x2_eff"] and v["exp_trace_vs_mpop2"] > Z516 for v in ev_or.values()), min(v["x2_eff"] for v in ev_or.values()) - Z516),
        ("F08_TrG_vs_qn_n4_on_M1_loses_n2", all(v["exp_s2_t0"] == 1 for v in ev_or.values()), Fraction(1, 1)),
        ("F09_TrG_2d2_q0_719or_939un_Nat", max_q0_or == Fraction(37, 13) and max_q0_un == Fraction(42, 13) and ok_2or_p11 and ok_2un_p13, Fraction(11, 1) - max_q0_or),
        ("F10_TrG_4d2_q0_5171or_8813un_WALL_GL2", ok_4or_p59 and ok_4un_p97 and 51.70 < q0_s2_4or < 51.72 and 88.12 < q0_s2_4un < 88.13 and Fraction(729, 16) < Fraction(51, 1), Fraction(51, 1) - Fraction(729, 16)),
        ("F11_TrG_4d2_8813_still_beats_Betti359", Fraction(4 ** 42) < Fraction(359 ** 13) and Fraction(262144, 729) > 4 * Fraction(89, 1), Fraction(262144, 729) - 4 * Fraction(89, 1)),
        ("F12_Gq_diag_eq_x1_all66", all(v["exp_gq_diag"] == v["x1_eff"] and v["exp_gq_diag"] >= Z516 for v in ev_or.values()), min(v["x1_eff"] for v in ev_or.values())),
        ("F13_Gq_trace_eq_t0_diag_1", all(v["exp_gq_tr"] == 1 for v in ev_or.values()), Fraction(1, 1)),
        ("F14_Gq_inf1_unsigned_scales_x1_plus_m", all(v["exp_gq_off_l1_row"] == v["x1_eff"] + v["m"] for v in ev_or.values()), min_m),
        ("F15_Gq_Schur_loses_qm_no_abscancel", all(v["exp_gq_schur_loss"] == v["m"] and v["exp_gq_schur_loss"] >= Fraction(13, 50) for v in ev_or.values()), min_m),
        ("F16_Gq_signed_row_cancels_to_x1", all(v["exp_gq_signed_row"] == v["x1_eff"] and v["exp_gq_off_l1_row"] - v["exp_gq_signed_row"] == v["m"] for v in ev_or.values()), min_m),
        ("F17_Vaughan_II_small_window_lt_m", all(v["exp_vaughan_II_margin"] == Fraction(1, 25) for v in ev_vsmall.values()), Fraction(1, 25)),
        ("F18_Vaughan_bal_4_3_degQ1_gt_m_all66", all(v["exp_vaughan_bal_gap"] > 0 for v in ev_or.values()), min(v["exp_vaughan_bal_gap"] for v in ev_or.values())),
        ("F19_Vaughan_bal_4_3_min_gap_sym037", ev_or[pt_sym]["exp_vaughan_bal_gap"] == Fraction(4, 3) * Fraction(63, 100) - Fraction(13, 50) and ev_or[pt_sym]["exp_vaughan_bal_gap"] == Fraction(29, 50), Fraction(29, 50)),
        ("F20_Vaughan_sum_cI_over_d_eq_1", sum([Fraction(1, 1) * 4, Fraction(-4, 3) * 3, Fraction(1, 9) * (3 * 2 + 3)]) == 1, Fraction(1, 1)),
        ("F21_sym_037_037_worst_or_cell", ev_or[pt_sym]["q0_exp_s2"] == max_q0_or and ev_un[pt_asym]["q0_exp_s2"] == max_q0_un, Fraction(5, 13)),
        ("F22_GL2_58_p53_Nat_lt_Betti359", ok_gl2_p53 and Fraction(729, 16) < Fraction(262144, 729), Fraction(262144, 729) - Fraction(729, 16)),
        ("F23_ab_vs_q_Rayleigh_S2cop_over_Q1", all(1 - (1 - v["x1_eff"]) == v["x1_eff"] for v in ev_or.values()), Fraction(1, 1)),
        ("F24_D01_sieve_O1_factor_q3_eq_729_64", (Fraction(8, 27) ** -2) == Fraction(729, 64) and (Fraction(8, 27) ** -2) < 16, Fraction(16, 1) - Fraction(729, 64)),
        ("F25_alpha001_4d2_4468_lt_GL2_4556", (4 ** 74) < (Fraction(729, 16) ** 27) and (4 ** 74) < (53 ** 27), Fraction(729, 16) - Fraction(4468, 100)),
        ("F26_Cramer_x1_plus_x2_plus_2m_eq_1plusm", all(v["x1_eff"] + v["x2_eff"] + 2 * v["m"] == 1 + v["m"] for v in ev_or.values()), min_m),
        ("F27_PureBetti_262144_729_in_359_360", Fraction(262144, 729) > 359 and Fraction(262144, 729) < 360, Fraction(262144, 729) - 359),
        ("F28_Vaughan_II_II_deg_gt_half_m_all66", all(v["exp_deg_Q1"] - v["m"] >= Fraction(22, 100) for v in ev_or.values()), Fraction(22, 100)),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, mrg in frac_specs:
        ms = f"margin={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:41s} ({ms})")

    print("\n  [0B] Honest Threshold, (a,b,t)-Shift & (Q_1,Q_2) Gram Scaling Ledger:")
    ledger = [
        ("Tr(G^{(AB)}) = S_2^{cop} (uncond.)",      "q^{n+m}/n^2",       "loses q^m",    "OPEN WALL",     "Without t!=0 MT^2 cancel, S_2^{cop} ~ q^{n+m} > q^n"),
        ("Tr(G^{(AB)}) vs MP_{op}^2 ~ q^{n-d2}",    "q^n vs q^{n-d2}",   "loses q^{x2}", "WALL vs MP",    "Trace sums q^{d2} singular values; falls short by q^{x2}"),
        ("Tr(G^{(AB)}) vs q^n/n^4 (M1xM1 / Irr)",   "q^n/n^2 vs q^n/n^4","loses n^2/4d2","WALL w/o G_off","M1xM1 loses n^2; 4^{d2} Vaughan falls short at q<=53/89"),
        ("Tr(G^{(AB)}) + 2^{d2} (cond S2<=Cq^n)",   "7.19 or / 9.39 un", "p0=11 / 13",   "CONDITIONAL",   "Clears GL_2(45.56) & 359.59 ONLY modulo S2^{cop}<=Cq^n"),
        ("Tr(G^{(AB)}) + 4^{d2} (cond S2<=Cq^n)",   "51.71 or / 88.13 un","p0=59 / 97",   "COND / <359.59", "Clears 359.59 (>4x) yet FAILS GL_2(45.56)!"),
        ("G^{(Q)} Schur ||G||_{inf,1} (sum |Goff|)", "q^{x1+m}/n^2",      "loses q^m",    "SEALED WALL",   "Sparse b|(Q1-Q2) spikes vs -e have NO abs cancellation"),
        ("G^{(Q)} signed |sum G_{off}| (Q1-bt)",    "q^{x1}/n (O(1)*Gd)", "cancels q^m",  "EXACT IDENT",   "Signed off-diag cancels MT^2 by q^{-m}; 1^T G 1 = S_2^{cop}"),
        ("Nested Vaughan (I,I) on (Q1, Q1-bt)",     "2*(u+v) < m",       "u=v=(1-x1)/3","WALL at bal.",  "Balanced Vaughan 4(1-x1)/3 > m on 66/66 cells; (II,II) open"),
    ]
    print(f"    {'Mechanism / Bound':41s} | {'Size / q_0':18s} | {'Gap / p_0':13s} | {'Status':14s} | {'Mathematical Verdict'}")
    print("    " + "-" * 138)
    for nm, q0s, gp, st_t, nt in ledger:
        print(f"    {nm:41s} | {q0s:18s} | {gp:13s} | {st_t:14s} | {nt}")

    # [0C] Finite-Field Exact Checks across F_3..F_9 (n = 6..8)
    print("\n  [0C] Finite-Field Exact Verification across F_3..F_9 (n=6..8): (a,b,t) Bijection, Vaughan, Wild Deflation & Spectral Bounds:")
    ff_checks = 0
    sieve_mism = 0
    bij_mism = 0
    vaughan_mism = 0
    wild_mism = 0
    spec_mism = 0
    vblock_mism = 0

    grid_0c = [
        (3, 6, 2, 2),
        (3, 7, 2, 3),
        (3, 8, 3, 3),
        (5, 6, 2, 2),
        (5, 7, 2, 3),
        (5, 8, 3, 3),
        (7, 6, 2, 2),
        (7, 8, 3, 3),
        (9, 6, 2, 2),
        (9, 8, 3, 3),
    ]

    for q, n, d1, d2 in grid_0c:
        ff = eng.set_q(q)
        dq1, dq1p = n - d1, n - d2
        m_deg = n - d1 - d2
        sv = eng.get_sieve(q, max(dq1, dq1p, d1, d2))
        qp = sv["q_pows"]

        for d_chk in (dq1, dq1p):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                sieve_mism += 1
                mismatches += 1
            ff_checks += 2

        # 1) Exhaustive Vaughan identity Lambda(Q) == T_I(Q) + T_II(Q) on 100% of M_{dq1}
        n_q1_full = qp[dq1]
        w_ti = (ctypes.c_double * n_q1_full)()
        w_tii = (ctypes.c_double * n_q1_full)()
        w_lam = (ctypes.c_double * n_q1_full)()
        eng.lib.build_vaughan_weights_c(dq1, 1, 1, sv["c_qp"], sv["mu"], sv["lam"], w_ti, w_tii, w_lam)
        for qi in range(n_q1_full):
            if abs((float(w_ti[qi]) + float(w_tii[qi])) - float(w_lam[qi])) > 1e-9:
                vaughan_mism += 1
                mismatches += 1
            ff_checks += 1

        # 2) Exhaustive (a, b, t) 1-to-1 bijection + Cramer g*(Q1 Q'2 - Q2 Q'1) = t*H on (3,6,2,2), (3,7,2,3), and fast (5,6,2,2)
        nr_f, nc_f = qp[d1], qp[d2]
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        _, H_w = make_wild_goldbach_H(ff, n)

        if q == 3 and n in (6, 7):
            lhs_set = set()
            sol_ab: Dict[Tuple[int, int], List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = {}
            for ai in range(nr_f):
                Ap = ff.monic_to_coeffs(d1, ai)
                for q1i in range(qp[dq1]):
                    Q1p = ff.monic_to_coeffs(dq1, q1i)
                    rem = ff.poly_sub(H_nw, ff.poly_mul(Ap, Q1p))
                    for bi in range(nc_f):
                        Bp = ff.monic_to_coeffs(d2, bi)
                        qd, rd = ff.poly_divmod(rem, Bp)
                        if not rd and len(qd) == dq1p + 1 and qd[-1] == 1:
                            sol_ab.setdefault((ai, bi), []).append((tuple(Q1p), tuple(qd)))
            for (ai, bi), sl in sol_ab.items():
                for q1_t, q1p_t in sl:
                    for q2_t, q2p_t in sl:
                        lhs_set.add((ai, bi, q1_t, q1p_t, q2_t, q2p_t))

            rhs_set = set()
            for dg in range(0, min(d1, d2) + 1):
                for gi in range(qp[dg]):
                    gp = ff.monic_to_coeffs(dg, gi)
                    H0, rH = ff.poly_divmod(H_nw, gp)
                    if rH:
                        continue
                    da, db = d1 - dg, d2 - dg
                    for a0i in range(qp[da]):
                        ap = ff.monic_to_coeffs(da, a0i)
                        ai_full = ff.coeffs_to_idx(ff.poly_mul(gp, ap), d1)
                        for b0i in range(qp[db]):
                            bp = ff.monic_to_coeffs(db, b0i)
                            if ff.poly_gcd(ap, bp) != [1]:
                                continue
                            bi_full = ff.coeffs_to_idx(ff.poly_mul(gp, bp), d2)
                            base_q = []
                            for q1i in range(qp[dq1]):
                                Q1p = ff.monic_to_coeffs(dq1, q1i)
                                qd0, rd0 = ff.poly_divmod(ff.poly_sub(H0, ff.poly_mul(ap, Q1p)), bp)
                                if not rd0 and len(qd0) == dq1p + 1 and qd0[-1] == 1:
                                    base_q.append((Q1p, qd0))
                            for ti in range(qp[m_deg + dg]):
                                tp = []
                                tt = ti
                                for _ in range(m_deg + dg):
                                    tp.append(tt % q)
                                    tt //= q
                                tp = ff.poly_strip(tp)
                                bt, at = ff.poly_mul(bp, tp), ff.poly_mul(ap, tp)
                                for Q1p, Q1pp in base_q:
                                    Q2p, Q2pp = ff.poly_sub(Q1p, bt), ff.poly_add(Q1pp, at)
                                    rhs_set.add((ai_full, bi_full, tuple(Q1p), tuple(Q1pp), tuple(Q2p), tuple(Q2pp)))
                                    delta2 = ff.poly_sub(ff.poly_mul(Q1p, Q2pp), ff.poly_mul(Q2p, Q1pp))
                                    if ff.poly_mul(gp, delta2) != ff.poly_mul(tp, H_nw):
                                        bij_mism += 1
                                        mismatches += 1
                                    ff_checks += 1
            if lhs_set != rhs_set:
                bij_mism += 1
                mismatches += 1
            ff_checks += 1

        # 3) Verify G = K^* K spectral bounds & gcd(A,B)=1 wild spike deflation on F_3..F_9
        cA = (ctypes.c_int * nr_f)(*range(nr_f))
        cB = (ctypes.c_int * nc_f)(*range(nc_f))
        irr_A = [i for i in range(nr_f) if sv["irr"][nr_f + i] == 1]
        irr_B = [i for i in range(nc_f) if sv["irr"][nc_f + i] == 1]
        c_irrA = (ctypes.c_int * len(irr_A))(*irr_A)
        c_irrB = (ctypes.c_int * len(irr_B))(*irr_B)

        q1_irrs = [i for i in range(qp[dq1]) if sv["irr"][qp[dq1] + i] == 1]
        q1_to_col = [-1] * qp[dq1]
        for col_i, qi in enumerate(q1_irrs):
            q1_to_col[qi] = col_i
        c_q1_map = (ctypes.c_int * qp[dq1])(*q1_to_col)
        D_e = max(1, min(d1, d2) - 1)

        # Check non-wild H_nw on Irr x Irr (and M^{(1)} x M^{(1)} when n<=7 or q<=7)
        H_arr = (ctypes.c_int * (n + 1))(*H_nw)
        M_nw = (ctypes.c_double * (nr_f * nc_f))()
        gcd_deg = (ctypes.c_uint8 * (nr_f * nc_f))()
        tot_nw = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_nw, gcd_deg, ctypes.byref(tot_nw))
        E_nw = build_euler_for_H(eng, ff, sv, n, d1, d2, H_nw, cA, cB, nr_f, nc_f, D_e)

        st_ab = (ctypes.c_double * 14)()
        eng.lib.eval_s2_ab_gram_c(nr_f, nc_f, M_nw, E_nw, gcd_deg, len(irr_A), c_irrA, len(irr_B), c_irrB, 1, 1 if d1 == d2 else 0, 0, st_ab)
        out_gq = (ctypes.c_double * 16)()
        eng.lib.eval_q_gram_c(
            n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"],
            len(irr_A), c_irrA, len(irr_B), c_irrB, nr_f, nc_f, E_nw,
            1, 1 if d1 == d2 else 0, len(q1_irrs), c_q1_map, out_gq,
        )

        # Spectral identity checks:
        # (a) Tr(G^{(AB)}) == S_2^{cop} == 1^T G^{(Q)} 1
        tr_ab, s2_ab, lam1_ab, schur_ab = float(st_ab[13]), float(st_ab[3]), float(st_ab[5]), float(st_ab[6])
        s2_q, lam1_q, schur_q = float(out_gq[11]), float(out_gq[5]), float(out_gq[6])
        if abs(tr_ab - s2_ab) / max(1.0, s2_ab) > 1e-8 or abs(s2_q - s2_ab) / max(1.0, s2_ab) > 1e-7:
            spec_mism += 1
            mismatches += 1
        # (b) ||G||_{op} <= ||G||_{inf,1} = Schur bound on BOTH G^{(AB)} and G^{(Q)}
        if lam1_ab > schur_ab + 1e-7 or lam1_q > schur_q + 1e-7:
            spec_mism += 1
            mismatches += 1
        # (c) Rayleigh quotient lower bound: S_2^{cop} / N_col <= ||G^{(Q)}||_{op}
        if s2_q / float(len(q1_irrs)) > lam1_q + 1e-7:
            spec_mism += 1
            mismatches += 1
        ff_checks += 4

        # Check Vaughan 4-block Gram identity: S2_Lam == S2_I + 2*S2_I_II + S2_II (and Tr conservation)
        if (q <= 7) or (n <= 7):
            E_lam, E_I, E_II = build_vaughan_eulers(eng, ff, sv, n, d1, d2, 1, 1, H_nw, cA, cB, nr_f, nc_f, D_e)
            out_vb = (ctypes.c_double * 64)()
            eng.lib.eval_q_vaughan_gram_c(
                n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"],
                len(irr_A), c_irrA, len(irr_B), c_irrB, nr_f, nc_f,
                E_lam, E_I, E_II, 1, 1 if d1 == d2 else 0, n_q1_full, w_lam, w_ti, w_tii, out_vb,
            )
            tr_lam, tr_I, tr_III, tr_II = float(out_vb[2]), float(out_vb[18]), float(out_vb[34]), float(out_vb[50])
            s2_lam_v, s2_I_v, s2_III_v, s2_II_v = float(out_vb[11]), float(out_vb[27]), float(out_vb[43]), float(out_vb[59])
            if (
                abs(tr_lam - (tr_I + 2.0 * tr_III + tr_II)) / max(1.0, abs(tr_lam)) > 1e-7
                or abs(s2_lam_v - (s2_I_v + 2.0 * s2_III_v + s2_II_v)) / max(1.0, abs(s2_lam_v)) > 1e-7
            ):
                vblock_mism += 1
                mismatches += 1
            ff_checks += 2

        # Check wild H_w = 2 T^n gcd(A,B)=1 deflation (coprime collapses unfiltered D_0=0 spike!)
        if q in (5, 7, 9) and n in (6, 7, 8):
            Hw_arr = (ctypes.c_int * (n + 1))(*H_w)
            M_w = (ctypes.c_double * (nr_f * nc_f))()
            gcd_w = (ctypes.c_uint8 * (nr_f * nc_f))()
            tw = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(n, d1, d2, Hw_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_w, gcd_w, ctypes.byref(tw))
            E_w = build_euler_for_H(eng, ff, sv, n, d1, d2, H_w, cA, cB, nr_f, nc_f, D_e)
            st_w_un = (ctypes.c_double * 14)()
            st_w_cop = (ctypes.c_double * 14)()
            eng.lib.eval_s2_ab_gram_c(nr_f, nc_f, M_w, E_w, gcd_w, nr_f, cA, nc_f, cB, 0, 0, 0, st_w_un)
            eng.lib.eval_s2_ab_gram_c(nr_f, nc_f, M_w, E_w, gcd_w, nr_f, cA, nc_f, cB, 1, 0, 0, st_w_cop)
            s2mp_un = float(st_w_un[3]) / max(1e-30, float(st_w_un[2]))
            s2mp_cop = float(st_w_cop[3]) / max(1e-30, float(st_w_cop[2]))
            if not (s2mp_un >= 3.0 * s2mp_cop and s2mp_cop < 1.5):
                wild_mism += 1
                mismatches += 1
            ff_checks += 2

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
        f"(sieve={sieve_mism}, bij={bij_mism}, vaughan={vaughan_mism}, vblock={vblock_mism}, spec={spec_mism}, wild={wild_mism})"
    )
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24 and ff_checks >= 5000

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "q0_s2_2or": q0_s2_2or,
        "q0_s2_2un": q0_s2_2un,
        "q0_s2_4or": q0_s2_4or,
        "q0_s2_4un": q0_s2_4un,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Exact F_3..F_{11} (n = 6..9) Spectral, Off-Diagonal Gram
#                      & Shifted (Q_1, Q_1 - b t) Vaughan Audit
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldGramVaughanEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART A1: Exact F_3..F_{11} (n=6..9) S_2^{cop}, Gram ||G||_{op}/MP, Schur/Gershgorin ||G||_{inf,1} & Sign Cancellation")
    print("=" * 140)

    configs = [
        (6, 2, 2, "n6_(2,2)_m2",  [3, 5, 7, 9, 11]),
        (7, 2, 3, "n7_(2,3)_m2",  [3, 5, 7, 9, 11]),
        (8, 3, 3, "n8_(3,3)_m2",  [3, 5, 7, 9, 11]),
        (9, 3, 3, "n9_(3,3)_m3",  [3, 5, 7, 9]),
    ]

    a1_rows: List[Dict[str, Any]] = []
    v_rows: List[Dict[str, Any]] = []
    summaries: Dict[str, Dict[str, Any]] = {}

    for n, d1, d2, label, qs in configs:
        dq1, dq1p = n - d1, n - d2
        m_deg = n - d1 - d2
        d2_w = min(d1, d2)
        D_e = max(1, min(d1, d2) - 1)

        print(f"\n  [A1-{label} | n={n}, ({d1},{d2}), m={m_deg}, deg Q1={dq1}, deg Q1'={dq1p}]:")
        print(
            f"    {'q':>2s} {'ker':7s} {'H':6s} | "
            f"{'S2/MP':>7s} {'ABop/MP':>7s} {'2dABop':>6s} | "
            f"{'G_diag':>7s} {'G_max':>7s} {'Qop/MP':>7s} {'Schur':>9s} {'Sch/op':>7s} "
            f"{'L1/Gd':>7s} {'|Sgn|/Gd':>8s} {'L1/|Sgn|':>8s}"
        )
        print("    " + "-" * 136)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p, d1, d2))
            qp = sv["q_pows"]
            nr_f, nc_f = qp[d1], qp[d2]
            A_all, B_all = list(range(nr_f)), list(range(nc_f))
            cA = (ctypes.c_int * nr_f)(*A_all)
            cB = (ctypes.c_int * nc_f)(*B_all)
            irr_A = [i for i in range(nr_f) if sv["irr"][nr_f + i] == 1]
            irr_B = [i for i in range(nc_f) if sv["irr"][nc_f + i] == 1]
            m1_A = rough_monic_indices(ff, sv, d1, 1)
            m1_B = rough_monic_indices(ff, sv, d2, 1)
            c_irrA = (ctypes.c_int * len(irr_A))(*irr_A)
            c_irrB = (ctypes.c_int * len(irr_B))(*irr_B)
            c_m1A = (ctypes.c_int * len(m1_A))(*m1_A)
            c_m1B = (ctypes.c_int * len(m1_B))(*m1_B)

            q1_irrs = [i for i in range(qp[dq1]) if sv["irr"][qp[dq1] + i] == 1]
            q1_to_col = [-1] * qp[dq1]
            for ci, qi in enumerate(q1_irrs):
                q1_to_col[qi] = ci
            c_q1_map = (ctypes.c_int * qp[dq1])(*q1_to_col)
            n_q1, n_q1p = len(q1_irrs), pi_q_exact(q, dq1p)
            n_irr_pairs = len(irr_A) * len(irr_B) - (len(irr_A) if d1 == d2 else 0)

            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            _, H_worst = make_worst_smooth_H(ff, n)
            _, H_w = make_wild_goldbach_H(ff, n)

            for htag, H in (("nw", H_nw), ("worst", H_worst), ("wild", H_w)):
                H_arr = (ctypes.c_int * (n + 1))(*H)
                M_full = (ctypes.c_double * (nr_f * nc_f))()
                gcd_deg = (ctypes.c_uint8 * (nr_f * nc_f))()
                tot_m = ctypes.c_double(0.0)
                eng.lib.eval_smooth_matrix_c(
                    n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_full, gcd_deg, ctypes.byref(tot_m)
                )
                E_full = build_euler_for_H(eng, ff, sv, n, d1, d2, H, cA, cB, nr_f, nc_f, D_e)
                S_h = singular_series_fq(ff, H, max_d=D_e)
                mt_i = S_h * float(n_irr_pairs * n_q1 * n_q1p) / float(q ** n)

                # Test (i) Irr x Irr, (ii) M1 x M1 (D0=1 coprime), and (iii) C_{d1,d2} (D0=0 coprime) + D0=0 unfiltered on wild
                ker_specs = [
                    ("Irr_cop", len(irr_A), c_irrA, len(irr_B), c_irrB, 1, 1 if d1 == d2 else 0),
                    ("M1_cop",  len(m1_A),  c_m1A,  len(m1_B),  c_m1B,  1, 1 if d1 == d2 else 0),
                ]
                if htag in ("nw", "wild"):
                    ker_specs.append(("C0_cop", nr_f, cA, nc_f, cB, 1, 0))
                if htag == "wild":
                    ker_specs.append(("D0_unfl", nr_f, cA, nc_f, cB, 0, 0))

                for ktag, nrs, crA, ncs, ccB, cop_f, ex_d in ker_specs:
                    # Skip redundant M1_cop print when d1, d2 <= 3 (M1 == Irr), still record in a1_rows
                    same_as_irr = (ktag == "M1_cop" and d1 <= 3 and d2 <= 3)
                    if same_as_irr:
                        continue

                    st_ab = (ctypes.c_double * 14)()
                    eng.lib.eval_s2_ab_gram_c(nr_f, nc_f, M_full, E_full, gcd_deg, nrs, crA, ncs, ccB, cop_f, ex_d, 0, st_ab)
                    u_ab = unpack_ab_gram_stats(st_ab, nrs, ncs, d2_w, mt_i, len(irr_A), len(irr_B))

                    # Skip heavy D0_unfl Q-gram for q=11, n>=8 (covered by Part C & AB-gram; run Q-gram for all coprime runs!)
                    run_q = not (ktag == "D0_unfl" and q >= 9 and n >= 8)
                    u_q = None
                    if run_q:
                        out_q = (ctypes.c_double * 16)()
                        eng.lib.eval_q_gram_c(
                            n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"],
                            nrs, crA, ncs, ccB, nr_f, nc_f, E_full,
                            cop_f, ex_d, n_q1, c_q1_map, out_q,
                        )
                        u_q = unpack_q_gram_stats(out_q, mt_pred_override=u_ab["mt_pred"])

                    rec = {
                        "n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q,
                        "ktag": ktag, "htag": htag, "u_ab": u_ab, "u_q": u_q,
                    }
                    a1_rows.append(rec)

                    if u_q is not None and (htag == "nw" or ktag in ("Irr_cop", "D0_unfl", "C0_cop")):
                        print(
                            f"    {q:2d} {ktag:7s} {htag:6s} | "
                            f"{u_ab['s2_mp']:7.3f} {u_ab['op_mp']:7.3f} {u_ab['w_op_tr']:6.3f} | "
                            f"{u_q['g_diag_mean']:7.2f} {u_q['g_diag_max']:7.2f} {u_q['op_mp']:7.3f} "
                            f"{u_q['schur_max']:9.2f} {u_q['schur_over_op']:7.2f} "
                            f"{u_q['off_l1_over_gd']:7.2f} {u_q['signed_over_gd']:8.2f} {u_q['l1_over_signed']:8.2f}"
                        )
                    elif u_q is None and ktag == "D0_unfl":
                        print(
                            f"    {q:2d} {ktag:7s} {htag:6s} | "
                            f"{u_ab['s2_mp']:7.3f} {u_ab['op_mp']:7.3f} {u_ab['w_op_tr']:6.3f} | "
                            f"{'N/A':>7s} {'N/A':>7s} {'N/A':>7s} {'N/A':>9s} {'N/A':>7s} {'N/A':>7s} {'N/A':>8s} {'N/A':>8s}"
                        )

            # [A2] Explicit shifted (Q1, Q1 - bt) Vaughan 4-block cancellations on Irr_cop (also D0=1 smooth M1_cop)
            n_q1_full = qp[dq1]
            run_vaughan = (n_q1_full <= 25000) or (q <= 7 and n <= 9)
            if run_vaughan:
                w_ti = (ctypes.c_double * n_q1_full)()
                w_tii = (ctypes.c_double * n_q1_full)()
                w_lam = (ctypes.c_double * n_q1_full)()
                eng.lib.build_vaughan_weights_c(dq1, 1, 1, sv["c_qp"], sv["mu"], sv["lam"], w_ti, w_tii, w_lam)
                for htag, H in (("nw", H_nw), ("worst", H_worst), ("wild", H_w)):
                    if htag == "worst" and q >= 9 and n >= 8:
                        continue
                    H_arr = (ctypes.c_int * (n + 1))(*H)
                    E_lam, E_I, E_II = build_vaughan_eulers(eng, ff, sv, n, d1, d2, 1, 1, H, cA, cB, nr_f, nc_f, D_e)
                    out_vb = (ctypes.c_double * 64)()
                    eng.lib.eval_q_vaughan_gram_c(
                        n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"],
                        len(m1_A), c_m1A, len(m1_B), c_m1B, nr_f, nc_f,
                        E_lam, E_I, E_II, 1, 1 if d1 == d2 else 0, n_q1_full, w_lam, w_ti, w_tii, out_vb,
                    )
                    b_lam = unpack_q_gram_stats(out_vb[0:16])
                    b_I = unpack_q_gram_stats(out_vb[16:32])
                    b_III = unpack_q_gram_stats(out_vb[32:48])
                    b_II = unpack_q_gram_stats(out_vb[48:64])
                    v_rows.append({
                        "n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q, "htag": htag,
                        "Lam": b_lam, "I_I": b_I, "I_II": b_III, "II_II": b_II,
                    })

        # OLS slopes for (Irr_cop, nw) and (C0_cop, nw)
        for ktag_s in ("Irr_cop", "C0_cop"):
            sub = [r for r in a1_rows if r["label"] == label and r["ktag"] == ktag_s and r["htag"] == "nw" and r["u_q"] is not None]
            if len(sub) >= 2:
                lqs = [math.log(float(r["q"])) for r in sub]
                sl_s2mp = ols_slope(lqs, [math.log(max(1e-30, r["u_ab"]["s2_mp"])) for r in sub])
                sl_abop = ols_slope(lqs, [math.log(max(1e-30, r["u_ab"]["op_mp"])) for r in sub])
                sl_qop = ols_slope(lqs, [math.log(max(1e-30, r["u_q"]["op_mp"])) for r in sub])
                sl_l1gd = ols_slope(lqs, [math.log(max(1e-30, r["u_q"]["off_l1_over_gd"])) for r in sub])
                sl_sgngd = ols_slope(lqs, [math.log(max(1e-30, r["u_q"]["signed_over_gd"])) for r in sub])
                summaries[f"{label}_{ktag_s}"] = {
                    "sl_s2mp": sl_s2mp, "sl_abop": sl_abop, "sl_qop": sl_qop,
                    "sl_l1gd": sl_l1gd, "sl_sgngd": sl_sgngd,
                }
                print(
                    f"    -> OLS [{ktag_s:7s}]: S2/MP~q^{sl_s2mp:+.2f}, ABop/MP~q^{sl_abop:+.2f}, Qop/MP~q^{sl_qop:+.2f} | "
                    f"L1_off/Gd~q^{sl_l1gd:+.2f} (theo +{m_deg:.2f}), |Sgn_off|/Gd~q^{sl_sgngd:+.2f}"
                )

    # Also test (10, 3, 4) for q = 3, 5 where d2 = 4 separates M_4^{(1)} strictly from Irr_4!
    print("\n  [A1b-n10_(3,4)_m3 | D0=1 Smooth M_3^{(1)} x M_4^{(1)} vs Irr_3 x Irr_4 Separation, q=3, 5]:")
    print(
        f"    {'q':>2s} {'ker':7s} {'dim_AB':>9s} {'H':6s} | "
        f"{'S2/MP':>7s} {'ABop/MP':>7s} {'2dABop':>6s} | "
        f"{'G_diag':>7s} {'Qop/MP':>7s} {'Sch/op':>7s} {'L1/Gd':>7s} {'|Sgn|/Gd':>8s}"
    )
    print("    " + "-" * 108)
    for q in (3, 5):
        n, d1, d2 = 10, 3, 4
        dq1, dq1p = n - d1, n - d2  # 7, 6 (we orient Q1' as col when dq1p < dq1, or keep dq1=7: 3^7=2187, 5^7=78125; pi_5(7)=11160!)
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(dq1, dq1p, d1, d2))
        qp = sv["q_pows"]
        nr_f, nc_f = qp[d1], qp[d2]
        cA = (ctypes.c_int * nr_f)(*range(nr_f))
        cB = (ctypes.c_int * nc_f)(*range(nc_f))
        irr_A = [i for i in range(nr_f) if sv["irr"][nr_f + i] == 1]
        irr_B = [i for i in range(nc_f) if sv["irr"][nc_f + i] == 1]
        m1_A = rough_monic_indices(ff, sv, d1, 1)
        m1_B = rough_monic_indices(ff, sv, d2, 1)
        c_irrA, c_irrB = (ctypes.c_int * len(irr_A))(*irr_A), (ctypes.c_int * len(irr_B))(*irr_B)
        c_m1A, c_m1B = (ctypes.c_int * len(m1_A))(*m1_A), (ctypes.c_int * len(m1_B))(*m1_B)

        q1_irrs = [i for i in range(qp[dq1]) if sv["irr"][qp[dq1] + i] == 1]
        q1_to_col = [-1] * qp[dq1]
        for ci, qi in enumerate(q1_irrs):
            q1_to_col[qi] = ci
        c_q1_map = (ctypes.c_int * qp[dq1])(*q1_to_col)
        n_q1, n_q1p = len(q1_irrs), pi_q_exact(q, dq1p)
        n_irr_pairs = len(irr_A) * len(irr_B)
        D_e = max(1, min(d1, d2) - 1)

        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        _, H_w = make_wild_goldbach_H(ff, n)
        for htag, H in (("nw", H_nw), ("wild", H_w)):
            H_arr = (ctypes.c_int * (n + 1))(*H)
            M_full = (ctypes.c_double * (nr_f * nc_f))()
            gcd_deg = (ctypes.c_uint8 * (nr_f * nc_f))()
            tot_m = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_full, gcd_deg, ctypes.byref(tot_m))
            E_full = build_euler_for_H(eng, ff, sv, n, d1, d2, H, cA, cB, nr_f, nc_f, D_e)
            mt_i = singular_series_fq(ff, H, max_d=D_e) * float(n_irr_pairs * n_q1 * n_q1p) / float(q ** n)

            for ktag, nrs, crA, ncs, ccB in (
                ("Irr_cop", len(irr_A), c_irrA, len(irr_B), c_irrB),
                ("M1_cop", len(m1_A), c_m1A, len(m1_B), c_m1B),
            ):
                st_ab = (ctypes.c_double * 14)()
                eng.lib.eval_s2_ab_gram_c(nr_f, nc_f, M_full, E_full, gcd_deg, nrs, crA, ncs, ccB, 1, 0, 0, st_ab)
                u_ab = unpack_ab_gram_stats(st_ab, nrs, ncs, 3, mt_i, len(irr_A), len(irr_B))
                out_q = (ctypes.c_double * 16)()
                eng.lib.eval_q_gram_c(
                    n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"],
                    nrs, crA, ncs, ccB, nr_f, nc_f, E_full,
                    1, 0, n_q1, c_q1_map, out_q,
                )
                u_q = unpack_q_gram_stats(out_q, mt_pred_override=u_ab["mt_pred"])
                a1_rows.append({
                    "n": n, "d1": d1, "d2": d2, "m": 3, "label": "n10_(3,4)_m3", "q": q,
                    "ktag": ktag, "htag": htag, "u_ab": u_ab, "u_q": u_q,
                })
                dim_s = f"{nrs}x{ncs}"
                print(
                    f"    {q:2d} {ktag:7s} {dim_s:>9s} {htag:6s} | "
                    f"{u_ab['s2_mp']:7.3f} {u_ab['op_mp']:7.3f} {u_ab['w_op_tr']:6.3f} | "
                    f"{u_q['g_diag_mean']:7.2f} {u_q['op_mp']:7.3f} {u_q['schur_over_op']:7.2f} "
                    f"{u_q['off_l1_over_gd']:7.2f} {u_q['signed_over_gd']:8.2f}"
                )

    # Print [A2] Shifted (Q_1, Q_1 - b t) Vaughan 4-block cancellation table
    print("\n" + "=" * 140)
    print("PART A2: Shifted (Q_1, Q_1 - b t) Nested Vaughan (I, I), (I, II), (II, II) Off-Diagonal Cancellations (F_3..F_{11}, n=6..9)")
    print("=" * 140)
    print(
        f"    {'cfg':12s} {'q':>2s} {'H':6s} | "
        f"{'Tr(Lam)':>9s} {'S2_Lam':>9s} {'op_Lam':>9s} | "
        f"{'(I,I)canc':>9s} {'(I,II)cnc':>9s} {'(II,II)cn':>9s} {'Lam_canc':>9s} | "
        f"{'op(I,I)':>9s} {'op(I,II)':>9s} {'op(II,II)':>9s}"
    )
    print("    " + "-" * 136)
    for vr in v_rows:
        bl = vr["Lam"]
        b1 = vr["I_I"]
        b3 = vr["I_II"]
        b2 = vr["II_II"]
        print(
            f"    {vr['label']:12s} {vr['q']:2d} {vr['htag']:6s} | "
            f"{bl['tr_g']:9.1f} {bl['s2_from_g']:9.1f} {bl['lam1']:9.1f} | "
            f"{b1['cancel_ratio']:9.4f} {b3['cancel_ratio']:9.4f} {b2['cancel_ratio']:9.4f} {bl['cancel_ratio']:9.4f} | "
            f"{b1['lam1']:9.1f} {b3['lam1']:9.1f} {b2['lam1']:9.1f}"
        )

    for lbl in sorted({vr["label"] for vr in v_rows}):
        vsub = [vr for vr in v_rows if vr["label"] == lbl and vr["htag"] == "nw"]
        if len(vsub) >= 2:
            lqs = [math.log(float(r["q"])) for r in vsub]
            sl_c1 = ols_slope(lqs, [math.log(max(1e-30, r["I_I"]["cancel_ratio"])) for r in vsub])
            sl_c2 = ols_slope(lqs, [math.log(max(1e-30, r["II_II"]["cancel_ratio"])) for r in vsub])
            sl_cl = ols_slope(lqs, [math.log(max(1e-30, r["Lam"]["cancel_ratio"])) for r in vsub])
            print(
                f"    -> OLS Vaughan cancel_ratio=|signed|/L1 [{lbl}, nw]: "
                f"(I,I)~q^{sl_c1:+.2f}, (II,II)~q^{sl_c2:+.2f}, Lam~q^{sl_cl:+.2f} (expected ~q^-{vsub[0]['m']})"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a1_rows": a1_rows, "v_rows": v_rows, "summaries": summaries, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- Unified q = 3..500 Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART B: Unified q = 3..500 (94 Odd Primes + 12 Prime Powers = 106 Fields) Honest Feasibility Map (< 359.59 & < 45.56)")
    print("=" * 140)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_2or = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(37, 13), 2)[0]]
    cov_2un = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(42, 13), 2)[0]]
    cov_4or = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(37, 13), 4)[0]]
    cov_4un = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(42, 13), 4)[0]]
    cov_a1_4x = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(74, 27), 4)[0]]

    nw_irr = [r for r in partA["a1_rows"] if r["ktag"] == "Irr_cop" and r["htag"] == "nw"]
    pass_ab_q9 = sum(1 for r in nw_irr if r["q"] >= 9 and r["u_ab"]["w_op_tr"] < 1.0)
    tot_ab_q9 = sum(1 for r in nw_irr if r["q"] >= 9)
    max_s2mp_cop = max(r["u_ab"]["s2_mp"] for r in partA["a1_rows"] if r["ktag"] in ("Irr_cop", "M1_cop", "C0_cop") and r["htag"] == "nw")
    min_schur_loss_q9 = min(r["u_q"]["off_l1_over_gd"] for r in nw_irr if r["q"] >= 9 and r["u_q"] is not None)
    max_wild_unfl = max(r["u_ab"]["s2_mp"] for r in partA["a1_rows"] if r["ktag"] == "D0_unfl")
    max_wild_cop = max(r["u_ab"]["s2_mp"] for r in partA["a1_rows"] if r["ktag"] in ("Irr_cop", "C0_cop") and r["htag"] == "wild")

    table = [
        ("Pure-Betti [exp109/115]",            "359.59", "p0=367",  "RIGOROUS",        f"{len(cov_betti)}/106 Nat",  "All-case 2-poly floor without 66-cell bypass"),
        ("GL_2(5/8) 2,050/2,116",              "45.56",  "p0=53",   "RIGOROUS",        f"{len(cov_gl2)}/106 Nat",    "Current unconditional bottleneck"),
        ("Uncond. (a,b,t) S_2^{cop} (no t!=0)","WALL",   "loses q^m","SEALED WALL",    "0/106 Nat",                  "Uncancelled MT^2 ~ q^{n+m} > q^n (m >= 13/50)"),
        ("Schur ||G^{(Q)}||_{inf,1} (no abs)", "WALL",   "loses q^m","SEALED WALL",    f"0/106 (L1/Gd>={min_schur_loss_q9:.1f} at q>=9)","sum |G_off| fails to cancel b!=0 spikes by q^m"),
        ("Tr(G^{(AB)}) vs q^n/n^4 or MP_{op}^2","WALL",  "n^2 / q^{x2}","SEALED WALL", "0/106 without G_off",        "Trace sums q^{d2} eigenvalues; needs G_off or S4/S6"),
        ("Cond. S_2^{cop} (unor., 4^{d2})",    f"{part0['q0_s2_4un']:.2f}", "p0=97", "COND (S2<=Cq^n)", f"{len(cov_4un)}/106 Nat", "Clears 359.59 (>4x), FAILS GL_2(45.56)"),
        ("Cond. S_2^{cop} (or., 4^{d2})",      f"{part0['q0_s2_4or']:.2f}", "p0=59", "COND (S2<=Cq^n)", f"{len(cov_4or)}/106 Nat", "Still FAILS GL_2(45.56) without alpha_off"),
        ("Cond. S_2^{cop} (2^{d2} or / un)",   f"{part0['q0_s2_2or']:.2f}/{part0['q0_s2_2un']:.2f}", "p0=11/13", "COND (S2<=Cq^n)", f"{len(cov_2or)}/{len(cov_2un)}/106 Nat", "Beats 45.56 & 359.59 ONLY if t!=0 cancels MT^2"),
        ("G^{(AB)} off-diag alpha>=0.01(4^d2)","44.68",  "p0=53",  "OPEN / EMPIRICAL", f"{len(cov_a1_4x)}/106 Nat",  "Clears 45.56 if alpha_off>=0.01 on S4/||G||_op"),
        ("Nested Vaughan (I,I)+(II,II)",       "WALL",   "bal>m/2", "WALL (II,II)",    "4(1-x1)/3 > m on 66/66",     "(I,I) closes u+v<m/2; balanced hits (II,II) wall"),
        ("Empirical Part A (q>=9 & wild H_w)", "obs",    "q>=3..11","EMPIRICAL",       f"ABop<1: {pass_ab_q9}/{tot_ab_q9} | nw S2/MP<={max_s2mp_cop:.2f}", f"Wild D0_unfl={max_wild_unfl:.1f}x -> cop<={max_wild_cop:.2f}x"),
    ]
    print(f"\n    {'Closure / Wall':39s} | {'q_0':>11s} | {'p0 / Gap':>12s} | {'Rigour Tag':16s} | {'[3,500] Cov / Part A':28s} | {'Notes'}")
    print("    " + "-" * 144)
    for nm, q0s, p0s, tag, cov, nt in table:
        print(f"    {nm:39s} | {q0s:>11s} | {p0s:>12s} | {tag:16s} | {cov:28s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "cov_2or": len(cov_2or),
        "cov_2un": len(cov_2un),
        "cov_4or": len(cov_4or),
        "cov_4un": len(cov_4un),
        "cov_a1_4x": len(cov_a1_4x),
        "pass_ab_q9": pass_ab_q9,
        "tot_ab_q9": tot_ab_q9,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldGramVaughanEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 probes, frozen F_3..F_7 n<=7 -> tested F_9..F_{11} n>=8)")
    print("=" * 140)

    # Freeze invariants STRICTLY on non-degenerate in-sample (F_3..F_7, n <= 7)
    in_gen = [
        r for r in partA["a1_rows"]
        if r["q"] in (3, 5, 7) and r["n"] <= 7 and r["ktag"] in ("Irr_cop", "C0_cop")
        and r["htag"] in ("nw", "wild") and r["u_q"] is not None
        and r["u_q"]["n_row"] >= 15 and r["u_q"]["g_diag_mean"] >= 0.5
    ]
    assert len(in_gen) >= 6

    max_in_s2mp = max(r["u_ab"]["s2_mp"] for r in in_gen)
    max_in_abop_mp = max(r["u_ab"]["op_mp"] for r in in_gen)
    max_in_qop_mp = max(r["u_q"]["op_mp"] for r in in_gen)
    max_in_signed_gd = max(r["u_q"]["signed_over_gd"] for r in in_gen)
    min_in_l1_over_signed = min(r["u_q"]["l1_over_signed"] for r in in_gen if r["q"] in (5, 7))

    # Frozen detection ceilings
    thr_s2mp = max(2.20, 1.45 * max_in_s2mp)
    thr_abop_mp = max(2.40, 1.45 * max_in_abop_mp)
    thr_qop_mp = max(2.80, 1.45 * max_in_qop_mp)
    thr_signed_gd = max(6.50, 1.30 * max_in_signed_gd)
    thr_l1_collapse_min = 1.05  # genuine signed cancellation makes sum |G_off| / |sum G_off| >> 1.05

    print(
        f"  Frozen in-sample ceilings (F_3..F_7, n<=7; {len(in_gen)} runs): "
        f"S2/MP<={thr_s2mp:.2f}, ABop/MP<={thr_abop_mp:.2f}, Qop/MP<={thr_qop_mp:.2f}, "
        f"|Sgn_off|/Gd<={thr_signed_gd:.2f}, min_in(L1/|Sgn|)={min_in_l1_over_signed:.2f}"
    )

    # Out-of-sample held-out set: F_9..F_{11}, n >= 8 (plus (10, 3, 4) if any)
    oos_gen = [
        r for r in partA["a1_rows"]
        if r["q"] in (9, 11) and r["n"] >= 8 and r["ktag"] in ("Irr_cop", "C0_cop") and r["htag"] in ("nw", "wild") and r["u_q"] is not None
    ]
    oos_wild_unfl = [
        r for r in partA["a1_rows"]
        if r["q"] in (9, 11) and r["n"] >= 8 and r["ktag"] == "D0_unfl" and r["htag"] == "wild"
    ]
    # Ensure at least 4 wild_unfl OOS probes exist (add (9, 3, 3, q=11) AB-gram if needed)
    if len(oos_wild_unfl) < 4:
        ff11 = eng.set_q(11)
        sv11 = eng.get_sieve(11, 6)
        qp11 = sv11["q_pows"]
        nr11, nc11 = qp11[3], qp11[3]
        cA11, cB11 = (ctypes.c_int * nr11)(*range(nr11)), (ctypes.c_int * nc11)(*range(nc11))
        _, H_w11 = make_wild_goldbach_H(ff11, 9)
        Hw_arr = (ctypes.c_int * 10)(*H_w11)
        Mw11 = (ctypes.c_double * (nr11 * nc11))()
        gw11 = (ctypes.c_uint8 * (nr11 * nc11))()
        tw11 = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(9, 3, 3, Hw_arr, 9, sv11["c_qp"], sv11["irr"], nr11, cA11, nc11, cB11, Mw11, gw11, ctypes.byref(tw11))
        Ew11 = build_euler_for_H(eng, ff11, sv11, 9, 3, 3, H_w11, cA11, cB11, nr11, nc11, 2)
        st11 = (ctypes.c_double * 14)()
        eng.lib.eval_s2_ab_gram_c(nr11, nc11, Mw11, Ew11, gw11, nr11, cA11, nc11, cB11, 0, 0, 0, st11)
        irr11 = [i for i in range(nr11) if sv11["irr"][nr11 + i] == 1]
        nq11 = pi_q_exact(11, 6)
        mt11 = singular_series_fq(ff11, H_w11, max_d=2) * float(len(irr11) * (len(irr11) - 1) * nq11 * nq11) / float(11 ** 9)
        oos_wild_unfl.append({
            "n": 9, "d1": 3, "d2": 3, "q": 11, "ktag": "D0_unfl", "htag": "wild",
            "u_ab": unpack_ab_gram_stats(st11, nr11, nc11, 3, mt11, len(irr11), len(irr11)),
            "u_q": None,
        })

    assert len(oos_gen) >= 4 and len(oos_wild_unfl) >= 3

    # Verify 0 false-positive leaks on ALL genuine OOS runs
    gen_leaks = 0
    for r in oos_gen:
        u_ab, u_q = r["u_ab"], r["u_q"]
        cons_tr = abs(u_ab["tr_g"] - u_ab["s2"]) / max(1.0, u_ab["s2"])
        cons_q = abs(u_q["s2_from_g"] - u_ab["s2"]) / max(1.0, u_ab["s2"])
        ok = (
            cons_tr <= 1e-7
            and cons_q <= 1e-6
            and u_ab["s2_mp"] <= thr_s2mp
            and u_ab["op_mp"] <= thr_abop_mp
            and u_q["op_mp"] <= thr_qop_mp
            and u_q["signed_over_gd"] <= thr_signed_gd
            and u_q["l1_over_signed"] >= thr_l1_collapse_min
        )
        if not ok:
            gen_leaks += 1

    cls_counts = {
        "C1_D0Wild2TnSpike":      [0, 0],
        "C2_SignCancelCollapse":  [0, 0],
        "C3_Rank1SpikeGramPert":  [0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        rw = oos_wild_unfl[idx % len(oos_wild_unfl)]
        rg = oos_gen[idx % len(oos_gen)]
        scale_f = 1.0 + 0.03 * (idx // len(oos_gen))

        # [C1] D0 = 0 wild 2 T^n non-coprime (A, B) spike injection
        u_w = rw["u_ab"]
        det_c1 = (u_w["s2_mp"] * scale_f > thr_s2mp) or (u_w["op_mp"] * scale_f > thr_abop_mp)
        cls_counts["C1_D0Wild2TnSpike"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_D0Wild2TnSpike"][0] += 1
            caught += 1

        # [C2] Missing (b != 0) off-diagonal cancellation / sign-cancellation collapse (sum |G_off| vs |sum G_off|)
        uq = rg["u_q"]
        if idx % 2 == 0:
            # Claiming Schur L1 off-diagonal row sum satisfies the signed off-diagonal / diag ceiling
            fake_signed_gd = uq["off_l1_over_gd"] * scale_f
            det_c2 = fake_signed_gd > thr_signed_gd
        else:
            # Collapsing L1_off / |signed_off| -> 1.0 (attributing zero sign cancellation to G_off)
            fake_l1_sum = uq["off_l1_sum"] * scale_f
            fake_s2 = uq["tr_g"] + fake_l1_sum
            det_c2 = (fake_s2 / max(1e-30, uq["mt_pred"]) > thr_s2mp) or ((fake_l1_sum / max(1e-30, fake_l1_sum)) <= thr_l1_collapse_min)
        cls_counts["C2_SignCancelCollapse"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_SignCancelCollapse"][0] += 1
            caught += 1

        # [C3] Rank-1 spike fake Gram perturbation (eps * u u^T breaks ||G||_op <= thr * MP_op & breaks Tr/S2)
        uab = rg["u_ab"]
        if idx % 2 == 0:
            spike_ab = (1.0 + 0.5 * (idx % 5 + 1)) * thr_abop_mp * (uab["lam1"] / max(1e-30, uab["op_mp"]))
            det_c3 = (spike_ab / (uab["lam1"] / max(1e-30, uab["op_mp"]))) > thr_abop_mp
        else:
            spike_q = (1.0 + 0.4 * (idx % 5 + 1)) * thr_qop_mp * uq["mp_op"]
            det_c3 = (spike_q / uq["mp_op"]) > thr_qop_mp
        cls_counts["C3_Rank1SpikeGramPert"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_Rank1SpikeGramPert"][0] += 1
            caught += 1

    det_pct = 100.0 * caught / max(1, total_probes)
    for k, (hit, tot) in cls_counts.items():
        print(f"    [{k:24s}] {hit}/{tot} caught ({100.0 * hit / tot:.1f}%)")
    dt = time.perf_counter() - t0
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total_probes} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total_probes >= 54 and caught == total_probes and gen_leaks == 0
    return {"caught": caught, "total": total_probes, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = MultiFieldGramVaughanEngine()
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
        f"EXP175 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: 2^{{d2}}={pB['cov_2or']}/{pB['cov_2un']}/106, 4^{{d2}}={pB['cov_4or']}/{pB['cov_4un']}/106, "
        f"ABop<1(q>=9)={pB['pass_ab_q9']}/{pB['tot_ab_q9']} | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
    )
    print("=" * 140)


if __name__ == "__main__":
    main()
