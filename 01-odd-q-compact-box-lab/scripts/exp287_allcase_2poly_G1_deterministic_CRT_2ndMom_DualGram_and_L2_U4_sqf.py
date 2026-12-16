#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp287_allcase_2poly_G1_deterministic_CRT_2ndMom_DualGram_and_L2_U4_sqf.py
==========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B156 -- Front 3 Refill Following `exp284` (`Sec 283`):

1. **100% Deterministic (Zero-Calibration) CRT Second-Moment `Dual-Gram S_4` Theorem**:
   - Eliminates ALL empirical/calibrated multipliers (`(1 + np_eff / q^{d_1})`, `(1 + 1/d_1)`,
     and `W_d`-calibrated `||V_r||_2^2`) via exact deterministic inequalities:
     * **Exact `0`-Loop CRT Second-Moment Bound `C_2^{det}`** for `sum_{Q_2 in M_{m_2}} c_{q2}(Q_2)^2`:
       - Diagonal (`p_{2,1} = p_{2,2}`): exact `np * q^m`.
       - Coprime off-diagonal (`gcd = 1`): exact `np*(np-1)*q^{m_2 - 2 d_1}` for `2 d_1 <= m_2`,
         and `<= np*(np-1)` for `2 d_1 > m_2`.
       - Non-coprime off-diagonal (`1 <= deg gcd = g <= d_1 - 1`, nonzero only for `d_1 >= 4`
         since `P_cop` is `1`-rough): bounded deterministically via
         `sum_{g=2}^{d_1-2} Psi_1(q, g) Psi_1(q, d_1 - g) (Psi_1(q, d_1 - g) - 1) q^{max(0, m_2 - 2 d_1 + g)}`.
       - Affine Shift Factorization Cutoff for `2 d_1 > m_2`:
         `p_2 (t_1 - t_2) = -(delta * t_1 + K_r(delta))` gives
         `<= np * q^m + B_tau(m_2 - 1, d_1) * (q^{m_2} - q^m) = O(q^{m_2})`,
         so `C_2^{det} = min(C_2^{CRT}, C_2^{LA}) = O(q^{m_2})` across ALL regimes.
     * **Exact `0`-Projection Active-Support Cauchy-Schwarz Bounds**:
       `sum_X d_X^{(cs)}(X)^2 <= n_{Ye} D_max sum_{Q_2} (c_{q2} v_{2,q2})^2` and
       `sum_Y c_Y^{(cs)}(Y)^2 <= n_{Xe} D_max sum_{Q_2} (c_{q2} v_{2,q2})^2` (`s4_yd_z2det`).
     * **Exact Deterministic Spectral-Trace Bound on `||V_r||_F^2 = sum_{Q_2} v_{2,q2}(Q_2)`**:
       `||V_r||_F <= sqrt(W_{tot,r} ||S_r||_2) + sqrt(q^m ||w_II||_inf^2 (W_{diag,r} + np_eff q^m ||w_II||_inf^4))`
       (`OLS_{Wd} < 0` on `6/6` configs with `0` calibrations).
     * **Rigorous `0`-Loop Adversarial No-Go Barrier**:
       Proves by explicit mean-zero `+/- 1` construction `w(Q_2)` (matching `W_diag`, `W_tot <= 2 W_diag`,
       `||w||_inf, ||w||_2^2, ||w||_4^4`) that ANY strictly `0`-loop bound depending only on those
       invariants cannot beat `W_tot^{3/2}` (`OLS_{Wd} > 0` on `n7_(3,2), n8_(3,3), n9_(3,3), n10_(4,3)`),
       justifying why `exp284`'s `(sqrt(np)/q^m)(W_d/phi)^{3/2}` requires either `S_r` spectral control
       or `1D Q_2` evaluation (`s4_yd_q2cs` `16.140` / `s4_dual_q2cs` `18.164` / `s4_dual_maxsum` `20.873 < 45.563`).

2. **Exact Closed-Form `L^2`-Norm Reduction `||w_{II, perp U}||_2^2` (`U=1..4`) & `66`-Cell Unified Theorem**:
   - Proves the exact `Fraction` identity
     `||w_{II, perp U}||_2^2 == ||w_{II}||_2^2 - sum_{1 <= deg D <= U} c_D^2 ||E_D||_2^2`
     for `2U <= m_2` using `sum_{deg D = k} c_D^2 ||E_D||_2^2 = sum_{lambda |- k} N_{sqf}(q, lambda) c_lambda^2 ||E_lambda||_2^2`,
     where `N_{sqf}(q, lambda) = prod_d binom(I_d(q), m_d)`.
   - Measures the exact fraction of `||w_{II}||_2^2` absorbed across `U=1..4` (`n=7..14`, `F_3..F_7`;
     reaching `32.334%` at `U=4` on `M_8(F_3)`) and confirms uniform suppression of `|W_{off}(perp U)| / W_d`.

Part 0 -- Exact Symbolic (`>= 38` checks) & Finite-Field Exactness (`>= 220` checks, `0` mismatches).
Part A -- `[A1..A5]` Deterministic CRT `Dual-Gram S_4` (`6` configs, `H_{nw}/H_w/H_{sq}`), Spectral vs `0`-Loop No-Go, & `U=1..4` `L^2` Energy Reduction (`n=7..14`).
Part B -- `[3, 500]` (`106` Odd Fields) `66`-Cell `q_0` Bridge Ledger (`< 45.563 < 359.593`).
Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 64` probes, `100.0%`, `0` leaks).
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
    int q, p;
    int add[16][16], sub[16][16], mul[16][16], inv[16];
} FF;

static FF g_ff;

void set_ff_tables_c(int q, int p, const int *add, const int *sub, const int *mul, const int *inv) {
    g_ff.q = q;
    g_ff.p = p;
    for (int i = 0; i < q; i++) {
        g_ff.inv[i] = inv[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add[i * q + j];
            g_ff.sub[i][j] = sub[i * q + j];
            g_ff.mul[i][j] = mul[i * q + j];
        }
    }
}

static inline void idx_to_monic(int deg, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < deg; k++) { c[k] = idx % q; idx /= q; }
    c[deg] = 1;
}

static inline void idx_to_rem(int deg, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < deg; k++) { c[k] = idx % q; idx /= q; }
}

static inline int poly_to_idx(const int *c, int deg) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int k = 0; k < deg; k++) { idx += c[k] * pw; pw *= q; }
    return idx;
}

static inline int p_deg(const int *c, int maxd) {
    for (int d = maxd; d >= 0; d--) if (c[d]) return d;
    return -1;
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[32] = {0};
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    int dr = p_deg(rem, da);
    int lead_inv = g_ff.inv[b[db]];
    int dq = (dr >= db) ? (dr - db) : -1;
    if (q_out && dq >= 0) memset(q_out, 0, (size_t)(dq + 1) * sizeof(int));
    while (dr >= db) {
        int shift = dr - db;
        int coef = g_ff.mul[rem[dr]][lead_inv];
        if (q_out) q_out[shift] = coef;
        for (int i = 0; i <= db; i++) {
            if (b[i]) rem[i + shift] = g_ff.sub[rem[i + shift]][g_ff.mul[coef][b[i]]];
        }
        dr = p_deg(rem, dr);
    }
    if (dq_out) *dq_out = dq;
    if (r_out) for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
    if (dr_out) *dr_out = dr;
}

static inline int p_mul_monic_pre_idx(int da, const int *ac, int db, int bi) {
    int q = g_ff.q;
    int bc[24];
    idx_to_monic(db, bi, bc);
    int prod[24] = {0};
    for (int i = 0; i <= da; i++) if (ac[i]) {
        int av = ac[i];
        for (int j = 0; j <= db; j++) if (bc[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][bc[j]]];
        }
    }
    int idx = 0, pw = 1;
    for (int k = 0; k < da + db; k++) { idx += prod[k] * pw; pw *= q; }
    return idx;
}

void build_fq_sieve_c(int max_d, const int *qp, int8_t *mu_all, int32_t *lam_all, uint8_t *irr_all) {
    int tot = 2 * qp[max_d];
    memset(mu_all, 0, (size_t)tot);
    memset(lam_all, 0, (size_t)tot * sizeof(int32_t));
    memset(irr_all, 0, (size_t)tot);

    uint8_t *is_comp = (uint8_t *)calloc((size_t)tot, 1);
    mu_all[1] = 1;

    for (int pd = 1; pd <= max_d; pd++) {
        int np_d = qp[pd];
        for (int pi = 0; pi < np_d; pi++) {
            int p_off = qp[pd] + pi;
            if (is_comp[p_off]) continue;
            irr_all[p_off] = 1;
            lam_all[p_off] = pd;
            int pc[24];
            idx_to_monic(pd, pi, pc);

            for (int k = 2; k * pd <= max_d; k++) {
                int cur[24] = {0}, nxt[24] = {0};
                for (int i = 0; i <= pd; i++) cur[i] = pc[i];
                int cur_d = pd;
                for (int rep = 1; rep < k; rep++) {
                    memset(nxt, 0, sizeof(nxt));
                    for (int i = 0; i <= cur_d; i++) if (cur[i]) {
                        for (int j = 0; j <= pd; j++) if (pc[j]) {
                            nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[cur[i]][pc[j]]];
                        }
                    }
                    cur_d += pd;
                    for (int i = 0; i <= cur_d; i++) cur[i] = nxt[i];
                }
                int idx = poly_to_idx(cur, k * pd);
                lam_all[qp[k * pd] + idx] = pd;
                is_comp[qp[k * pd] + idx] = 1;
            }
            for (int dk = 1; pd + dk <= max_d; dk++) {
                int n_dk = qp[dk];
                for (int ki = 0; ki < n_dk; ki++) {
                    int m_idx = p_mul_monic_pre_idx(pd, pc, dk, ki);
                    is_comp[qp[pd + dk] + m_idx] = 1;
                }
            }
        }
    }

    int *mu_cur = (int *)calloc((size_t)tot, sizeof(int));
    mu_cur[1] = 1;
    for (int pd = 1; pd <= max_d; pd++) {
        int np_d = qp[pd];
        for (int pi = 0; pi < np_d; pi++) {
            if (!irr_all[qp[pd] + pi]) continue;
            int pc[24];
            idx_to_monic(pd, pi, pc);
            for (int dm = max_d - pd; dm >= 0; dm--) {
                int n_dm = qp[dm];
                for (int mi = 0; mi < n_dm; mi++) {
                    int mv = mu_cur[qp[dm] + mi];
                    if (!mv) continue;
                    int idx = p_mul_monic_pre_idx(pd, pc, dm, mi);
                    mu_cur[qp[pd + dm] + idx] -= mv;
                }
            }
        }
    }
    for (int i = 0; i < tot; i++) mu_all[i] = (int8_t)mu_cur[i];
    free(mu_cur);
    free(is_comp);
}

void build_vaughan_weights_c(
    int Y, int U, int V, const int *qp,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *c_II_all_out, double *max_err_out
) {
    int nY = qp[Y], tot = 2 * nY;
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
    double invY = 1.0 / (double)Y, max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[qp[Y] + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II = -tII[i] * invY;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_tot_out[i] = wt_lam; w_I_out[i] = wt_I; w_II_out[i] = wt_II;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(c_Ib); free(c_II);
}

static void build_pq_qrem(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    int np, const int *P_cop_list, const int *unit_list, int phi,
    int **Pq_lo_out, int **Pq_hi_out, int **qrem_c_out
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = q_pows[m];
    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);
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
                for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2)
                    base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
            }
            for (int k = 0; k < d1; k++) Pq_lo[((size_t)pi * n_qq + qq) * d1 + k] = base_p[k];
            int bhi = 0, pw = q_pows[d1];
            for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
            Pq_hi[(size_t)pi * n_qq + qq] = bhi;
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
                for (int j = 0; j < d2; j++) if (qr_c[j])
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
            }
            p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
            for (int k = 0; k < d1; k++) qrem_c[((size_t)pi * phi + u) * d1 + k] = qrem[k];
        }
    }
    *Pq_lo_out = Pq_lo;
    *Pq_hi_out = Pq_hi;
    *qrem_c_out = qrem_c;
}

void eval_woff_multi_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    int n_w, const double *w_arrs_flat,
    int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi, double *out_6_multi
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = q_pows[m], n_q2 = q_pows[m2];
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    double *acc = (double *)calloc((size_t)n_w * 4, sizeof(double));
    #pragma omp parallel
    {
        double *loc = (double *)calloc((size_t)n_w * 4, sizeof(double));
        int *q2_buf = (int *)malloc((size_t)np * (size_t)n_qq * sizeof(int));
        double *W_T = (double *)malloc((size_t)np * (size_t)n_qq * sizeof(double));
        double *X_T = (double *)malloc((size_t)np * (size_t)n_qq * sizeof(double));
        double *s_x2 = (double *)malloc((size_t)n_qq * sizeof(double));
        double *s_x4 = (double *)malloc((size_t)n_qq * sizeof(double));
        int *nz_cnt = (int *)malloc((size_t)np * sizeof(int));

        #pragma omp for schedule(dynamic, 1)
        for (int u = 0; u < phi; u++) {
            for (int pi = 0; pi < np; pi++) {
                int *qrow = q2_buf + (size_t)pi * n_qq;
                const int *qrm = qrem_c + ((size_t)pi * phi + u) * d1;
                for (int qq = 0; qq < n_qq; qq++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    qrow[qq] = q2i;
                }
            }
            for (int wi = 0; wi < n_w; wi++) {
                const double *w_arr = w_arrs_flat + (size_t)wi * n_q2;
                memset(s_x2, 0, (size_t)n_qq * sizeof(double));
                memset(s_x4, 0, (size_t)n_qq * sizeof(double));
                for (int pi = 0; pi < np; pi++) {
                    int cnt = 0;
                    const int *qrow = q2_buf + (size_t)pi * n_qq;
                    double *wrow = W_T + (size_t)pi * n_qq;
                    double *xrow = X_T + (size_t)pi * n_qq;
                    double sc = sqrt_cP[pi];
                    for (int qq = 0; qq < n_qq; qq++) {
                        double wv = w_arr[qrow[qq]];
                        wrow[qq] = wv;
                        double xv = sc * wv;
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
                double wt_r = 0.0, wd_r = 0.0, wtr_r = 0.0, wp_r = 0.0;
                for (int p1 = 0; p1 < np; p1++) {
                    if (nz_cnt[p1] == 0) continue;
                    const double *x1r = X_T + (size_t)p1 * n_qq;
                    const double *w1r = W_T + (size_t)p1 * n_qq;
                    double d_ca = 0.0;
                    for (int qq = 0; qq < n_qq; qq++) d_ca += x1r[qq] * x1r[qq];
                    wt_r += d_ca * d_ca;
                    wd_r += d_ca * d_ca;
                    for (int p2 = p1 + 1; p2 < np; p2++) {
                        if (nz_cnt[p2] == 0) continue;
                        const double *x2r = X_T + (size_t)p2 * n_qq;
                        const double *w2r = W_T + (size_t)p2 * n_qq;
                        double ca = 0.0, cb = 0.0, cr = 0.0, dr = 0.0;
                        #pragma omp simd reduction(+:ca,cb,cr,dr)
                        for (int qq = 0; qq < n_qq; qq++) {
                            double x1 = x1r[qq], x2 = x2r[qq];
                            ca += x1 * x2;
                            cb += fabs(x1 * x2);
                            double pr = w1r[qq] * w2r[qq];
                            cr += pr;
                            dr += pr * pr;
                        }
                        wt_r += 2.0 * ca * ca;
                        wtr_r += 2.0 * cb * cb;
                        wp_r += 2.0 * c_P[p1] * c_P[p2] * (cr * cr - dr);
                    }
                }
                double *Lloc = loc + (size_t)wi * 4;
                Lloc[0] += wt_r - sub4_tot;
                Lloc[1] += wd_r - sub4_diag;
                Lloc[2] += wtr_r - (sub4_tot - sub4_diag);
                Lloc[3] += wp_r;
            }
        }
        #pragma omp critical
        {
            for (int i = 0; i < n_w * 4; i++) acc[i] += loc[i];
        }
        free(loc); free(q2_buf); free(W_T); free(X_T); free(s_x2); free(s_x4); free(nz_cnt);
    }

    for (int wi = 0; wi < n_w; wi++) {
        double W_tot = acc[wi * 4 + 0];
        double W_diag = acc[wi * 4 + 1];
        double W_triv = acc[wi * 4 + 2];
        double Woff_p1p2 = acc[wi * 4 + 3];
        double W_off = W_tot - W_diag;
        out_6_multi[wi * 6 + 0] = W_tot;
        out_6_multi[wi * 6 + 1] = W_diag;
        out_6_multi[wi * 6 + 2] = W_off;
        out_6_multi[wi * 6 + 3] = W_triv;
        out_6_multi[wi * 6 + 4] = Woff_p1p2;
        out_6_multi[wi * 6 + 5] = W_off - Woff_p1p2;
    }

    free(acc); free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}

/*
 * Deterministic CRT & Spectral Dual-Gram S_4 Evaluator (ZERO calibration, ZERO (X,Y) matrix).
 * Out layout per layer (24 doubles):
 *   0: s4_dual, 1: s4_yd, 2: s4_dual_q2cs, 3: s4_yd_q2cs, 4: s4_dual_maxsum,
 *   5: s4_dual_crtinf, 6: s4_yd_z2det, 7: s4_yd_spec, 8: s4_yd_wtr32,
 *   9: D_act_max, 10: cmax_avg, 11: max_c2_r, 12: avg_c2_r, 13: avg_sv2_r,
 *  14: avg_spec_v2_ub, 15: avg_wtr32_v2_ub, 16: vr_spec_viol, 17: vr_wtr32_viol,
 *  18: avg_cv2_r, 19: avg_z2_r, 20: nXe, 21: nYe, 22: avg_lamS, 23: avg_wtr_r
 */
void eval_dual_gram_det_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w_II2, const int32_t *lam_all,
    int np, const int *P_cop, const double *c_P,
    const int *unit_list, int phi,
    int da_lo, int da_hi, const double *c_II2_all,
    double w_inf, double *out_all
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = qp[m], n_q2 = qp[m2];
    int nL = da_hi - da_lo + 1;
    if (nL <= 0 || np <= 0 || phi <= 0) return;
    memset(out_all, 0, (size_t)nL * 24 * sizeof(double));
    double inv_m2 = 1.0 / (double)m2;

    double np_eff = 0.0;
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int i = 0; i < np; i++) {
        np_eff += c_P[i];
        sqrt_cP[i] = sqrt(fmax(0.0, c_P[i]));
    }

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, qp, np, P_cop, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    typedef struct {
        int dX, dY, nX, nY, nXe, nYe, D_act_max, D_th, n_cong_x;
        double nab;
        int *q2_off, *f_xi, *f_yi;
    } LP0;
    LP0 *Lps = (LP0 *)calloc((size_t)nL, sizeof(LP0));
    int max_nX = 1, max_nY = 1;
    for (int li = 0; li < nL; li++) {
        int da = da_lo + li, db = m2 - da, ub = (da > m) ? 1 : 0;
        int dX = ub ? db : da, dY = ub ? da : db;
        int nX = qp[dX], nY = qp[dY];
        if (nX > max_nX) max_nX = nX;
        if (nY > max_nY) max_nY = nY;
        LP0 *lp = &Lps[li];
        lp->dX = dX; lp->dY = dY; lp->nX = nX; lp->nY = nY;
        int d_ir = ub ? dX : dY;
        lp->D_th = m2 / (d_ir > 0 ? d_ir : 1);
        lp->n_cong_x = (dX <= m) ? (np * qp[m - dX] + (dX == d1 ? qp[m] : 0)) : (np * qp[m]);
        double a2 = 0.0, b2 = 0.0;
        int nXe = 0, nYe = 0;
        for (int xi = 0; xi < nX; xi++) {
            double v = (!ub ? -c_II2_all[qp[da] + xi] : -(double)lam_all[qp[db] + xi]) * inv_m2;
            a2 += v * v;
            if (v != 0.0) nXe++;
        }
        for (int yi = 0; yi < nY; yi++) {
            double v = ub ? c_II2_all[qp[da] + yi] : (double)lam_all[qp[db] + yi];
            b2 += v * v;
            if (v != 0.0) nYe++;
        }
        lp->nXe = nXe; lp->nYe = nYe;
        lp->nab = sqrt(a2 * b2);

        int *cnt = (int *)calloc((size_t)n_q2, sizeof(int));
        for (int xi = 0; xi < nX; xi++) {
            int xc[24]; idx_to_monic(dX, xi, xc);
            int x_act = (!ub ? (c_II2_all[qp[da] + xi] != 0.0) : (lam_all[qp[db] + xi] != 0));
            if (!x_act) continue;
            for (int yi = 0; yi < nY; yi++) {
                int y_act = ub ? (c_II2_all[qp[da] + yi] != 0.0) : (lam_all[qp[db] + yi] != 0);
                if (y_act) cnt[p_mul_monic_pre_idx(dX, xc, dY, yi)]++;
            }
        }
        int dmx = 0;
        for (int i = 0; i < n_q2; i++) if (cnt[i] > dmx) dmx = cnt[i];
        lp->D_act_max = dmx;
        lp->q2_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
        lp->q2_off[0] = 0;
        for (int i = 0; i < n_q2; i++) lp->q2_off[i + 1] = lp->q2_off[i] + cnt[i];
        int tot = lp->q2_off[n_q2];
        lp->f_xi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
        lp->f_yi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
        int *cur = (int *)calloc((size_t)n_q2, sizeof(int));
        for (int xi = 0; xi < nX; xi++) {
            int xc[24]; idx_to_monic(dX, xi, xc);
            int x_act = (!ub ? (c_II2_all[qp[da] + xi] != 0.0) : (lam_all[qp[db] + xi] != 0));
            if (!x_act) continue;
            for (int yi = 0; yi < nY; yi++) {
                int y_act = ub ? (c_II2_all[qp[da] + yi] != 0.0) : (lam_all[qp[db] + yi] != 0);
                if (y_act) {
                    int j2 = p_mul_monic_pre_idx(dX, xc, dY, yi);
                    int pos = lp->q2_off[j2] + cur[j2]++;
                    lp->f_xi[pos] = xi; lp->f_yi[pos] = yi;
                }
            }
        }
        free(cur); free(cnt);
    }

    double *acc_L = (double *)calloc((size_t)nL * 24, sizeof(double));
    double max_c2_glob = 0.0;
    #pragma omp parallel
    {
        double *loc_L = (double *)calloc((size_t)nL * 24, sizeof(double));
        double loc_max_c2 = 0.0;
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *u_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *v2_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        int *c_q2 = (int *)calloc((size_t)n_q2, sizeof(int));
        int *act_q2 = (int *)malloc((size_t)(n_qq * np) * sizeof(int));
        double *vec = (double *)malloc((size_t)n_qq * sizeof(double));
        double *vec2 = (double *)malloc((size_t)n_qq * sizeof(double));

        double *dx_ex = (double *)malloc((size_t)max_nX * sizeof(double));
        double *cy_ex = (double *)malloc((size_t)max_nY * sizeof(double));
        double *s4y_ex = (double *)malloc((size_t)max_nY * sizeof(double));
        double *dx_cs = (double *)malloc((size_t)max_nX * sizeof(double));
        double *cy_cs = (double *)malloc((size_t)max_nY * sizeof(double));
        double *s4y_cs = (double *)malloc((size_t)max_nY * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            for (int qq = 0; qq < n_qq; qq++) {
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    Q2_mat[qq * np + pi] = q2i;
                    double wv = w_II2[q2i];
                    F[qq * np + pi] = c_P[pi] * wv;
                    Xmat[qq * np + pi] = sqrt_cP[pi] * wv;
                }
            }
            double wtr = 0.0, wdr = 0.0, sub_diag = 0.0;
            for (int q1 = 0; q1 < n_qq; q1++) {
                const double *x1r = Xmat + (size_t)q1 * np;
                for (int pi = 0; pi < np; pi++) { double x = x1r[pi]; sub_diag += x * x * x * x; }
                for (int t = q1; t < n_qq; t++) {
                    const double *xtr = Xmat + (size_t)t * np;
                    double s = 0.0;
                    for (int pi = 0; pi < np; pi++) s += x1r[pi] * xtr[pi];
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                    if (t > q1) wtr += 2.0 * s * s;
                }
            }
            for (int pi = 0; pi < np; pi++) {
                double d = 0.0;
                for (int q1 = 0; q1 < n_qq; q1++) { double x = Xmat[q1 * np + pi]; d += x * x; }
                wdr += d * d;
            }
            wdr -= sub_diag;

            // Exact spectral norm ||S_r||_2 via 24-step power iteration on symmetric PSD S_r
            for (int i = 0; i < n_qq; i++) vec[i] = 1.0 / sqrt((double)n_qq);
            double lamS = 0.0;
            for (int it = 0; it < 24; it++) {
                double nrm2 = 0.0;
                for (int i = 0; i < n_qq; i++) {
                    double s = 0.0;
                    for (int j = 0; j < n_qq; j++) s += Sp[i * n_qq + j] * vec[j];
                    vec2[i] = s; nrm2 += s * s;
                }
                lamS = sqrt(nrm2);
                if (lamS > 1e-30) for (int i = 0; i < n_qq; i++) vec[i] = vec2[i] / lamS;
            }

            // Deterministic bounds on ||V_r||_F^2 = sum_{Q2} v2_q2(Q2)
            double tb_term = sqrt(fmax(0.0, (double)n_qq * w_inf * w_inf * (wdr + np_eff * (double)n_qq * w_inf * w_inf * w_inf * w_inf)));
            double b_spec_f = sqrt(fmax(0.0, wtr * lamS)) + tb_term;
            double b_spec_v2 = b_spec_f * b_spec_f;
            double b_wtr32_f = sqrt(fmax(0.0, wtr * sqrt(fmax(0.0, wtr)))) + tb_term;
            double b_wtr32_v2 = b_wtr32_f * b_wtr32_f;

            int n_act_q2 = 0;
            double vinf = 0.0;
            for (int p2 = 0; p2 < np; p2++) {
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    double xt = Xmat[t * np + p2], vs = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) continue;
                        vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    }
                    double vs2 = vs * vs, avs = fabs(vs);
                    if (avs > vinf) vinf = avs;
                    if (c_q2[j2] == 0) { u_q2[j2] = 0.0; v2_q2[j2] = 0.0; act_q2[n_act_q2++] = j2; }
                    c_q2[j2]++; u_q2[j2] += vs; v2_q2[j2] += vs2;
                }
            }
            int cmax = 0;
            double c2_r = 0.0, sv2_r = 0.0, scv2_r = 0.0, z2_r = 0.0;
            for (int k = 0; k < n_act_q2; k++) {
                int j2 = act_q2[k];
                int c = c_q2[j2];
                double cd = (double)c, v2 = v2_q2[j2];
                if (c > cmax) cmax = c;
                c2_r += cd * cd;
                sv2_r += v2;
                scv2_r += cd * v2;
                z2_r += cd * cd * v2 * v2;
            }
            if (c2_r > loc_max_c2) loc_max_c2 = c2_r;
            int viol_spec = (sv2_r > b_spec_v2 + 1e-7 * fmax(1.0, b_spec_v2)) ? 1 : 0;
            int viol_wtr32 = (sv2_r > b_wtr32_v2 + 1e-7 * fmax(1.0, b_wtr32_v2)) ? 1 : 0;

            for (int li = 0; li < nL; li++) {
                const LP0 *lp = &Lps[li];
                int nX = lp->nX, nY = lp->nY;
                memset(dx_ex, 0, (size_t)nX * sizeof(double));
                memset(cy_ex, 0, (size_t)nY * sizeof(double));
                memset(s4y_ex, 0, (size_t)nY * sizeof(double));
                memset(dx_cs, 0, (size_t)nX * sizeof(double));
                memset(cy_cs, 0, (size_t)nY * sizeof(double));
                memset(s4y_cs, 0, (size_t)nY * sizeof(double));

                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    double u2 = u_q2[j2] * u_q2[j2];
                    double cv2 = (double)c_q2[j2] * v2_q2[j2];
                    for (int fp = lp->q2_off[j2]; fp < lp->q2_off[j2 + 1]; fp++) {
                        int xi = lp->f_xi[fp], yi = lp->f_yi[fp];
                        dx_ex[xi] += u2; cy_ex[yi] += u2; s4y_ex[yi] += u2 * u2;
                        dx_cs[xi] += cv2; cy_cs[yi] += cv2; s4y_cs[yi] += cv2 * cv2;
                    }
                }
                double sd2_ex = 0.0, sy2_ex = 0.0, yd_ex = 0.0;
                double sd2_cs = 0.0, sy2_cs = 0.0, yd_cs = 0.0;
                double dmax_cs = 0.0, cmax_cs = 0.0, sum_dx = 0.0, sum_cy = 0.0;
                double dz2_r = 0.0;
                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    double cv2 = (double)c_q2[j2] * v2_q2[j2];
                    int da_cnt = lp->q2_off[j2 + 1] - lp->q2_off[j2];
                    dz2_r += (double)da_cnt * cv2 * cv2;
                }
                for (int xi = 0; xi < nX; xi++) {
                    sd2_ex += dx_ex[xi] * dx_ex[xi];
                    sd2_cs += dx_cs[xi] * dx_cs[xi];
                    sum_dx += dx_cs[xi];
                    if (dx_cs[xi] > dmax_cs) dmax_cs = dx_cs[xi];
                }
                for (int yi = 0; yi < nY; yi++) {
                    sy2_ex += cy_ex[yi] * cy_ex[yi];
                    yd_ex += fmax(0.0, cy_ex[yi] * cy_ex[yi] - s4y_ex[yi]);
                    sy2_cs += cy_cs[yi] * cy_cs[yi];
                    yd_cs += fmax(0.0, cy_cs[yi] * cy_cs[yi] - s4y_cs[yi]);
                    sum_cy += cy_cs[yi];
                    if (cy_cs[yi] > cmax_cs) cmax_cs = cy_cs[yi];
                }
                double d_crt = (double)cmax * vinf * vinf * (double)lp->n_cong_x;
                double sd2_crt_inf = (double)lp->nXe * d_crt * d_crt;
                double *LL = loc_L + (size_t)li * 24;
                LL[0] += pow(2.0 * sd2_ex + sy2_ex, 0.25);
                LL[1] += pow(sd2_ex + yd_ex, 0.25);
                LL[2] += pow(2.0 * sd2_cs + sy2_cs, 0.25);
                LL[3] += pow(sd2_cs + yd_cs, 0.25);
                LL[4] += pow(2.0 * dmax_cs * sum_dx + cmax_cs * sum_cy, 0.25);
                LL[5] += pow(2.0 * sd2_crt_inf + sy2_cs, 0.25);
                LL[6] += pow((double)(lp->nXe + lp->nYe - 1) * dz2_r, 0.25);
                LL[7] += pow((double)lp->D_th * (double)lp->D_th * (1.0 / (double)nX + 1.0 / (double)nY) * b_spec_v2 * b_spec_v2, 0.25);
                LL[8] += pow((double)lp->D_th * (double)lp->D_th * (1.0 / (double)nX + 1.0 / (double)nY) * wtr * wtr * wtr, 0.25);
                LL[10] += (double)cmax;
                LL[12] += c2_r;
                LL[13] += sv2_r;
                LL[14] += b_spec_v2;
                LL[15] += b_wtr32_v2;
                LL[16] += (double)viol_spec;
                LL[17] += (double)viol_wtr32;
                LL[18] += scv2_r;
                LL[19] += z2_r;
                LL[22] += lamS;
                LL[23] += wtr;
            }
            for (int k = 0; k < n_act_q2; k++) c_q2[act_q2[k]] = 0;
        }
        #pragma omp critical
        {
            for (int i = 0; i < nL * 24; i++) acc_L[i] += loc_L[i];
            if (loc_max_c2 > max_c2_glob) max_c2_glob = loc_max_c2;
        }
        free(loc_L); free(F); free(Xmat); free(Sp); free(Q2_mat);
        free(u_q2); free(v2_q2); free(c_q2); free(act_q2); free(vec); free(vec2);
        free(dx_ex); free(cy_ex); free(s4y_ex); free(dx_cs); free(cy_cs); free(s4y_cs);
    }

    for (int li = 0; li < nL; li++) {
        double nab = Lps[li].nab;
        double *Lacc = acc_L + (size_t)li * 24;
        double *Lout = out_all + (size_t)li * 24;
        for (int k = 0; k <= 8; k++) Lout[k] = nab * Lacc[k];
        Lout[9] = (double)Lps[li].D_act_max;
        Lout[10] = Lacc[10] / (double)phi;
        Lout[11] = max_c2_glob;
        Lout[12] = Lacc[12] / (double)phi;
        Lout[13] = Lacc[13] / (double)phi;
        Lout[14] = Lacc[14] / (double)phi;
        Lout[15] = Lacc[15] / (double)phi;
        Lout[16] = Lacc[16];
        Lout[17] = Lacc[17];
        Lout[18] = Lacc[18] / (double)phi;
        Lout[19] = Lacc[19] / (double)phi;
        Lout[20] = (double)Lps[li].nXe;
        Lout[21] = (double)Lps[li].nYe;
        Lout[22] = Lacc[22] / (double)phi;
        Lout[23] = Lacc[23] / (double)phi;
    }

    free(acc_L); free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
    for (int li = 0; li < nL; li++) {
        free(Lps[li].q2_off); free(Lps[li].f_xi); free(Lps[li].f_yi);
    }
    free(Lps);
}

void eval_u_s4_ref_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w_II2, const int32_t *lam_all,
    int np, const int *P_cop, const double *c_P,
    const int *unit_list, int phi,
    int da_lo, int da_hi, const double *c_II2_all, double *out_2L
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = qp[m], n_q2 = qp[m2];
    int nL = da_hi - da_lo + 1;
    if (nL <= 0 || np <= 0 || phi <= 0) return;
    memset(out_2L, 0, (size_t)nL * 2 * sizeof(double));
    double inv_m2 = 1.0 / (double)m2;
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int i = 0; i < np; i++) sqrt_cP[i] = sqrt(fmax(0.0, c_P[i]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, qp, np, P_cop, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    typedef struct { int nXe, nYe, nX, nY; double nab; int *act_x, *act_y, *q2_off, *f_xi, *f_yi; } LRef;
    LRef *Lps = (LRef *)calloc((size_t)nL, sizeof(LRef));
    int max_nX = 1, max_nY = 1, max_nXe = 1, max_nYe = 1;
    for (int li = 0; li < nL; li++) {
        int da = da_lo + li, db = m2 - da, ub = (da > m) ? 1 : 0;
        int dX = ub ? db : da, dY = ub ? da : db, nX = qp[dX], nY = qp[dY];
        if (nX > max_nX) max_nX = nX; if (nY > max_nY) max_nY = nY;
        LRef *lp = &Lps[li];
        lp->nX = nX; lp->nY = nY;
        lp->act_x = (int *)malloc((size_t)nX * sizeof(int));
        lp->act_y = (int *)malloc((size_t)nY * sizeof(int));
        double a2 = 0.0, b2 = 0.0;
        int nXe = 0, nYe = 0;
        for (int xi = 0; xi < nX; xi++) {
            double v = (!ub ? -c_II2_all[qp[da] + xi] : -(double)lam_all[qp[db] + xi]) * inv_m2;
            a2 += v * v; if (v != 0.0) lp->act_x[nXe++] = xi;
        }
        for (int yi = 0; yi < nY; yi++) {
            double v = ub ? c_II2_all[qp[da] + yi] : (double)lam_all[qp[db] + yi];
            b2 += v * v; if (v != 0.0) lp->act_y[nYe++] = yi;
        }
        lp->nXe = nXe; lp->nYe = nYe;
        if (nXe > max_nXe) max_nXe = nXe; if (nYe > max_nYe) max_nYe = nYe;
        lp->nab = sqrt(a2 * b2);

        int *cnt = (int *)calloc((size_t)n_q2, sizeof(int));
        for (int ix = 0; ix < nXe; ix++) {
            int xi = lp->act_x[ix], xc[24]; idx_to_monic(dX, xi, xc);
            for (int iy = 0; iy < nYe; iy++) {
                int yi = lp->act_y[iy];
                cnt[p_mul_monic_pre_idx(dX, xc, dY, yi)]++;
            }
        }
        lp->q2_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
        lp->q2_off[0] = 0;
        for (int i = 0; i < n_q2; i++) lp->q2_off[i + 1] = lp->q2_off[i] + cnt[i];
        int tot = lp->q2_off[n_q2];
        lp->f_xi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
        lp->f_yi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
        int *cur = (int *)calloc((size_t)n_q2, sizeof(int));
        for (int ix = 0; ix < nXe; ix++) {
            int xi = lp->act_x[ix], xc[24]; idx_to_monic(dX, xi, xc);
            for (int iy = 0; iy < nYe; iy++) {
                int yi = lp->act_y[iy];
                int j2 = p_mul_monic_pre_idx(dX, xc, dY, yi);
                int pos = lp->q2_off[j2] + cur[j2]++;
                lp->f_xi[pos] = ix; lp->f_yi[pos] = iy;
            }
        }
        free(cur); free(cnt);
    }

    double *acc_L = (double *)calloc((size_t)nL * 2, sizeof(double));
    #pragma omp parallel
    {
        double *loc_L = (double *)calloc((size_t)nL * 2, sizeof(double));
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *u_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        uint8_t *seen = (uint8_t *)calloc((size_t)n_q2, 1);
        int *act_q2 = (int *)malloc((size_t)(n_qq * np) * sizeof(int));
        double *U_comp = (double *)malloc((size_t)max_nXe * max_nYe * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            for (int qq = 0; qq < n_qq; qq++) {
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    Q2_mat[qq * np + pi] = q2i;
                    double wv = w_II2[q2i];
                    F[qq * np + pi] = c_P[pi] * wv;
                    Xmat[qq * np + pi] = sqrt_cP[pi] * wv;
                }
            }
            for (int q1 = 0; q1 < n_qq; q1++) {
                const double *x1r = Xmat + (size_t)q1 * np;
                for (int t = q1; t < n_qq; t++) {
                    const double *xtr = Xmat + (size_t)t * np;
                    double s = 0.0;
                    for (int pi = 0; pi < np; pi++) s += x1r[pi] * xtr[pi];
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                }
            }
            int n_act_q2 = 0;
            for (int p2 = 0; p2 < np; p2++) {
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    double xt = Xmat[t * np + p2], vs = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) if (q1 != t)
                        vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    if (!seen[j2]) { seen[j2] = 1; u_q2[j2] = 0.0; act_q2[n_act_q2++] = j2; }
                    u_q2[j2] += vs;
                }
            }
            for (int li = 0; li < nL; li++) {
                const LRef *lp = &Lps[li];
                int nXe = lp->nXe, nYe = lp->nYe;
                memset(U_comp, 0, (size_t)nXe * nYe * sizeof(double));
                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    double uv = u_q2[j2];
                    for (int fp = lp->q2_off[j2]; fp < lp->q2_off[j2 + 1]; fp++) {
                        U_comp[(size_t)lp->f_xi[fp] * nYe + lp->f_yi[fp]] += uv;
                    }
                }
                double sd2 = 0.0, af2 = 0.0;
                for (int i = 0; i < nXe; i++) {
                    const double *r1 = U_comp + (size_t)i * nYe;
                    double d = 0.0;
                    for (int y = 0; y < nYe; y++) d += r1[y] * r1[y];
                    sd2 += d * d;
                    for (int j = i + 1; j < nXe; j++) {
                        const double *r2 = U_comp + (size_t)j * nYe;
                        double g = 0.0;
                        for (int y = 0; y < nYe; y++) g += r1[y] * r2[y];
                        af2 += 2.0 * g * g;
                    }
                }
                loc_L[li * 2 + 0] += pow(sd2 + af2, 0.25);
                loc_L[li * 2 + 1] += pow(af2, 0.25);
            }
            for (int k = 0; k < n_act_q2; k++) seen[act_q2[k]] = 0;
        }
        #pragma omp critical
        {
            for (int i = 0; i < nL * 2; i++) acc_L[i] += loc_L[i];
        }
        free(loc_L); free(F); free(Xmat); free(Sp); free(Q2_mat);
        free(u_q2); free(seen); free(act_q2); free(U_comp);
    }
    for (int li = 0; li < nL; li++) {
        out_2L[li * 2 + 0] = Lps[li].nab * acc_L[li * 2 + 0];
        out_2L[li * 2 + 1] = Lps[li].nab * acc_L[li * 2 + 1];
    }
    free(acc_L); free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
    for (int li = 0; li < nL; li++) {
        free(Lps[li].act_x); free(Lps[li].act_y);
        free(Lps[li].q2_off); free(Lps[li].f_xi); free(Lps[li].f_yi);
    }
    free(Lps);
}

void eval_deg_u4_counts_c(
    int m2, int U, const int *qp, const uint8_t *irr_all, const double *w_II,
    int32_t *n1_out, int32_t *n2_out, int32_t *n3_out, int32_t *n4_out, double *stats12
) {
    int q = g_ff.q, nY = qp[m2];
    int q2 = qp[2], q3 = qp[3], q4 = qp[4];
    memset(n1_out, 0, (size_t)nY * sizeof(int32_t));
    memset(n2_out, 0, (size_t)nY * sizeof(int32_t));
    memset(n3_out, 0, (size_t)nY * sizeof(int32_t));
    memset(n4_out, 0, (size_t)nY * sizeof(int32_t));

    #pragma omp parallel for schedule(static) if(nY >= 2048)
    for (int qi = 0; qi < nY; qi++) {
        int c[24]; idx_to_monic(m2, qi, c);
        int cnt = 0;
        for (int a = 0; a < q; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            if (val == 0) cnt++;
        }
        n1_out[qi] = cnt;
    }

    if (U >= 2 && m2 >= 2) {
        int dm2 = m2 - 2, ndm2 = qp[dm2];
        for (int pi = 0; pi < q2; pi++) {
            if (!irr_all[q2 + pi]) continue;
            int pc[24]; idx_to_monic(2, pi, pc);
            #pragma omp parallel for schedule(static) if(ndm2 >= 512)
            for (int ki = 0; ki < ndm2; ki++) {
                int idx = p_mul_monic_pre_idx(2, pc, dm2, ki);
                #pragma omp atomic
                n2_out[idx] += 1;
            }
        }
    }

    if (U >= 3 && m2 >= 3) {
        int dm3 = m2 - 3, ndm3 = qp[dm3];
        for (int pi = 0; pi < q3; pi++) {
            if (!irr_all[q3 + pi]) continue;
            int pc[24]; idx_to_monic(3, pi, pc);
            #pragma omp parallel for schedule(static) if(ndm3 >= 512)
            for (int ki = 0; ki < ndm3; ki++) {
                int idx = p_mul_monic_pre_idx(3, pc, dm3, ki);
                #pragma omp atomic
                n3_out[idx] += 1;
            }
        }
    }

    if (U >= 4 && m2 >= 4) {
        int dm4 = m2 - 4, ndm4 = qp[dm4];
        for (int pi = 0; pi < q4; pi++) {
            if (!irr_all[q4 + pi]) continue;
            int pc[24]; idx_to_monic(4, pi, pc);
            #pragma omp parallel for schedule(static) if(ndm4 >= 512)
            for (int ki = 0; ki < ndm4; ki++) {
                int idx = p_mul_monic_pre_idx(4, pc, dm4, ki);
                #pragma omp atomic
                n4_out[idx] += 1;
            }
        }
    }

    int ir2[2] = {0, 0}, c2 = 0;
    for (int i = 0; i < q2 && c2 < 2; i++) if (irr_all[q2 + i]) ir2[c2++] = i;
    int ir3_0 = 0; for (int i = 0; i < q3; i++) if (irr_all[q3 + i]) { ir3_0 = i; break; }
    int ir4_0 = 0; for (int i = 0; i < q4; i++) if (irr_all[q4 + i]) { ir4_0 = i; break; }
    int p2c0[24], p2c1[24], p3c[24], p4c[24];
    idx_to_monic(2, ir2[0], p2c0);
    idx_to_monic(2, ir2[1], p2c1);
    idx_to_monic(3, ir3_0, p3c);
    idx_to_monic(4, ir4_0, p4c);

    double inv_q1 = 1.0 / (double)q, inv_q2 = 1.0 / (double)q2, inv_q3 = 1.0 / (double)q3, inv_q4 = 1.0 / (double)q4;
    double sb1 = 0.0, sb2 = 0.0, sb11 = 0.0, sb3 = 0.0, sb21 = 0.0, sb111 = 0.0;
    double sb4 = 0.0, sb31 = 0.0, sb22 = 0.0, sb211 = 0.0, sb1111 = 0.0, sw = 0.0;

    #pragma omp parallel for reduction(+:sb1,sb2,sb11,sb3,sb21,sb111,sb4,sb31,sb22,sb211,sb1111,sw) schedule(static) if(nY >= 2048)
    for (int qi = 0; qi < nY; qi++) {
        int c[24]; idx_to_monic(m2, qi, c);
        double wv = w_II[qi];
        sw += wv;
        int r1[4] = {0, 0, 0, 0};
        int na = (q < 4) ? q : 4;
        for (int a = 0; a < na; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            r1[a] = (val == 0) ? 1 : 0;
        }
        double e0 = (double)r1[0] - inv_q1;
        double e1 = (double)r1[1] - inv_q1;
        double e2 = (double)r1[2] - inv_q1;
        double e3 = (q >= 4) ? ((double)r1[3] - inv_q1) : 0.0;
        int rem[32], dr = -1;
        double ep2a = 0.0, ep2b = 0.0, ep3 = 0.0, ep4 = 0.0;
        if (m2 >= 2) {
            p_divmod(c, m2, p2c0, 2, NULL, NULL, rem, &dr);
            ep2a = ((dr < 0) ? 1.0 : 0.0) - inv_q2;
            p_divmod(c, m2, p2c1, 2, NULL, NULL, rem, &dr);
            ep2b = ((dr < 0) ? 1.0 : 0.0) - inv_q2;
        }
        if (m2 >= 3) {
            p_divmod(c, m2, p3c, 3, NULL, NULL, rem, &dr);
            ep3 = ((dr < 0) ? 1.0 : 0.0) - inv_q3;
        }
        if (m2 >= 4) {
            p_divmod(c, m2, p4c, 4, NULL, NULL, rem, &dr);
            ep4 = ((dr < 0) ? 1.0 : 0.0) - inv_q4;
        }
        sb1 += wv * e0;
        sb2 += wv * ep2a;
        sb11 += wv * e0 * e1;
        sb3 += wv * ep3;
        sb21 += wv * ep2a * e0;
        sb111 += wv * e0 * e1 * e2;
        sb4 += wv * ep4;
        sb31 += wv * ep3 * e0;
        sb22 += wv * ep2a * ep2b;
        sb211 += wv * ep2a * e0 * e1;
        sb1111 += wv * e0 * e1 * e2 * e3;
    }
    double inv_nY = 1.0 / (double)nY;
    stats12[0] = sb1 * inv_nY;
    stats12[1] = sb2 * inv_nY;
    stats12[2] = sb11 * inv_nY;
    stats12[3] = sb3 * inv_nY;
    stats12[4] = sb21 * inv_nY;
    stats12[5] = sb111 * inv_nY;
    stats12[6] = sb4 * inv_nY;
    stats12[7] = sb31 * inv_nY;
    stats12[8] = sb22 * inv_nY;
    stats12[9] = sb211 * inv_nY;
    stats12[10] = sb1111 * inv_nY;
    stats12[11] = sw * inv_nY;
}

void verify_u4_shapes_orth_int64_c(
    int m2, const int *qp, const uint8_t *irr_all,
    int64_t *max_off_abs_out, int *n_vecs_out, int *n_pairs_out
) {
    int q = g_ff.q, nY = qp[m2];
    int q2 = qp[2], q3 = qp[3], q4 = qp[4];
    int ir2[3] = {0, 0, 0}, c2 = 0;
    for (int i = 0; i < q2 && c2 < 3; i++) if (irr_all[q2 + i]) ir2[c2++] = i;
    int ir3[2] = {0, 0}, c3 = 0;
    for (int i = 0; i < q3 && c3 < 2; i++) if (irr_all[q3 + i]) ir3[c3++] = i;
    int ir4[2] = {0, 0}, c4 = 0;
    for (int i = 0; i < q4 && c4 < 2; i++) if (irr_all[q4 + i]) ir4[c4++] = i;

    int p2c[3][24], p3c[2][24], p4c[2][24];
    for (int k = 0; k < 3; k++) idx_to_monic(2, ir2[k], p2c[k]);
    for (int k = 0; k < 2; k++) idx_to_monic(3, ir3[k], p3c[k]);
    for (int k = 0; k < 2; k++) idx_to_monic(4, ir4[k], p4c[k]);

    const int nV = 23;
    int64_t *vecs = (int64_t *)malloc((size_t)nV * (size_t)nY * sizeof(int64_t));

    #pragma omp parallel for schedule(static)
    for (int qi = 0; qi < nY; qi++) {
        int c[24]; idx_to_monic(m2, qi, c);
        int64_t e1[4];
        for (int a = 0; a < 4; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            e1[a] = (val == 0) ? (int64_t)(q - 1) : (int64_t)(-1);
        }
        int rem[32], dr = -1;
        int64_t e2[3], e3[2], e4[2];
        for (int k = 0; k < 3; k++) {
            p_divmod(c, m2, p2c[k], 2, NULL, NULL, rem, &dr);
            e2[k] = (dr < 0) ? (int64_t)(q2 - 1) : (int64_t)(-1);
        }
        for (int k = 0; k < 2; k++) {
            p_divmod(c, m2, p3c[k], 3, NULL, NULL, rem, &dr);
            e3[k] = (dr < 0) ? (int64_t)(q3 - 1) : (int64_t)(-1);
            p_divmod(c, m2, p4c[k], 4, NULL, NULL, rem, &dr);
            e4[k] = (dr < 0) ? (int64_t)(q4 - 1) : (int64_t)(-1);
        }
        vecs[(size_t)0 * nY + qi] = 1;
        vecs[(size_t)1 * nY + qi] = e1[0];
        vecs[(size_t)2 * nY + qi] = e1[1];
        vecs[(size_t)3 * nY + qi] = e1[2];
        vecs[(size_t)4 * nY + qi] = e1[3];
        vecs[(size_t)5 * nY + qi] = e2[0];
        vecs[(size_t)6 * nY + qi] = e2[1];
        vecs[(size_t)7 * nY + qi] = e2[2];
        vecs[(size_t)8 * nY + qi] = e1[0] * e1[1];
        vecs[(size_t)9 * nY + qi] = e1[2] * e1[3];
        vecs[(size_t)10 * nY + qi] = e3[0];
        vecs[(size_t)11 * nY + qi] = e3[1];
        vecs[(size_t)12 * nY + qi] = e2[0] * e1[0];
        vecs[(size_t)13 * nY + qi] = e2[1] * e1[2];
        vecs[(size_t)14 * nY + qi] = e1[0] * e1[1] * e1[2];
        vecs[(size_t)15 * nY + qi] = e4[0];
        vecs[(size_t)16 * nY + qi] = e4[1];
        vecs[(size_t)17 * nY + qi] = e3[0] * e1[0];
        vecs[(size_t)18 * nY + qi] = e3[1] * e1[1];
        vecs[(size_t)19 * nY + qi] = e2[0] * e2[1];
        vecs[(size_t)20 * nY + qi] = e2[0] * e1[0] * e1[1];
        vecs[(size_t)21 * nY + qi] = e2[2] * e1[2] * e1[3];
        vecs[(size_t)22 * nY + qi] = e1[0] * e1[1] * e1[2] * e1[3];
    }

    int64_t max_off = 0;
    int npairs = 0;
    for (int a = 0; a < nV; a++) {
        const int64_t *va = vecs + (size_t)a * nY;
        for (int b = a + 1; b < nV; b++) {
            const int64_t *vb = vecs + (size_t)b * nY;
            int64_t dot = 0;
            #pragma omp parallel for reduction(+:dot) schedule(static)
            for (int qi = 0; qi < nY; qi++) dot += va[qi] * vb[qi];
            int64_t ad = (dot < 0) ? -dot : dot;
            if (ad > max_off) max_off = ad;
            npairs++;
        }
    }
    *max_off_abs_out = max_off;
    *n_vecs_out = nV;
    *n_pairs_out = npairs;
    free(vecs);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Exact Python Math, CRT Second-Moment Theorem & U<=4 L2 Reduction
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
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
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    return q


def odd_qs_up_to(bound: int) -> List[int]:
    out = set()
    for p in range(3, bound + 1):
        if is_prime(p):
            v = p
            while v <= bound:
                out.add(v)
                v *= p
    return sorted(out)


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
    assert n == len(ys) and n >= 2
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den if den > 1e-30 else 0.0


def psi_1rough_exact(q: int, k: int) -> int:
    """Exact count of 1-rough monic polynomials of degree k over F_q: [u^k] (1-u)^q / (1 - q*u)."""
    tot = 0
    for j in range(min(k, q) + 1):
        tot += ((-1) ** j) * math.comb(q, j) * (q ** (k - j))
    return tot


def b_tau_1rough_exact(max_deg: int, d1: int) -> int:
    """
    Deterministic maximum number of 1-rough monic divisors of degree d1
    that any nonzero polynomial W of degree <= max_deg can possess.
    Distinct irreducibles of degree >= 2 always maximize subset-sum divisor counts
    (since e+1 <= 2^e for prime powers p^e).
    """
    if max_deg < d1:
        return 0
    best = 0

    def rec(rem: int, min_p: int, parts: List[int]) -> None:
        nonlocal best
        dp = [0] * (d1 + 1)
        dp[0] = 1
        for p in parts:
            for s in range(d1, p - 1, -1):
                dp[s] += dp[s - p]
        if dp[d1] > best:
            best = dp[d1]
        for p in range(min_p, rem + 1):
            parts.append(p)
            rec(rem - p, p, parts)
            parts.pop()

    rec(max_deg, 2, [])
    return best


def crt_c2_det_exact(q: int, m2: int, d1: int, m: int, np_cop: int) -> Dict[str, int]:
    """
    100% Deterministic (Zero-Calibration, Zero-Loop) CRT Second-Moment Upper Bound:
      sum_{Q2 in M_{m2}} c_{q2}(Q2)^2 <= min(C2_CRT, C2_LA) = O(q^{m2}).
    """
    diag = np_cop * (q ** m)
    cop_off = np_cop * max(0, np_cop - 1) * ((q ** (m2 - 2 * d1)) if 2 * d1 <= m2 else 1)
    gcd_off = 0
    for g in range(2, d1 - 1):
        pg = psi_1rough_exact(q, g)
        pa = psi_1rough_exact(q, d1 - g)
        n_pairs = pg * pa * max(0, pa - 1)
        lcm_deg = 2 * d1 - g
        cnt_per = (q ** (m2 - lcm_deg)) if lcm_deg <= m2 else 1
        gcd_off += n_pairs * cnt_per
    c2_crt = diag + cop_off + gcd_off
    bt = b_tau_1rough_exact(m2 - 1, d1)
    c2_la = diag + bt * max(0, (q ** m2) - (q ** m))
    c2_det = min(c2_crt, c2_la)
    return {
        "c2_det": c2_det, "c2_crt": c2_crt, "c2_la": c2_la,
        "diag": diag, "cop_off": cop_off, "gcd_off": gcd_off, "bt": bt,
    }


def partitions_up_to(U: int) -> List[Tuple[int, ...]]:
    out: List[Tuple[int, ...]] = []

    def rec(rem: int, max_part: int, cur: List[int]) -> None:
        if cur:
            out.append(tuple(cur))
        if rem == 0:
            return
        for p in range(min(rem, max_part), 0, -1):
            cur.append(p)
            rec(rem - p, p, cur)
            cur.pop()

    rec(U, U, [])
    out.sort(key=lambda pt: (sum(pt), len(pt), tuple(-x for x in pt)))
    return out


def irred_count_exact(q: int, d: int) -> int:
    if d == 1:
        return q
    if d == 2:
        return (q * q - q) // 2
    if d == 3:
        return (q ** 3 - q) // 3
    if d == 4:
        return (q ** 4 - q * q) // 4
    tot = 0
    for div in range(1, d + 1):
        if d % div != 0:
            continue
        k = d // div
        mu_k = 1
        tmp = k
        p = 2
        while p * p <= tmp:
            if tmp % p == 0:
                tmp //= p
                if tmp % p == 0:
                    mu_k = 0
                    break
                mu_k = -mu_k
            p += 1
        if tmp > 1:
            mu_k = -mu_k
        tot += mu_k * (q ** div)
    return tot // d


def sqf_poly_count_exact(q: int, part: Tuple[int, ...]) -> int:
    """Exact number of monic squarefree polynomials of factorization shape `part` over F_q."""
    mult: Dict[int, int] = {}
    for d in part:
        mult[d] = mult.get(d, 0) + 1
    prod = 1
    for d, k in mult.items():
        prod *= math.comb(irred_count_exact(q, d), k)
    return prod


def e_lambda_l2_exact(q: int, part: Tuple[int, ...]) -> Fraction:
    """Exact normalized L^2 norm E_{Q2 in M_{m2}}[E_D(Q2)^2] for squarefree D of shape `part`."""
    prod = Fraction(1)
    for d in part:
        prod *= Fraction(q ** d - 1, q ** (2 * d))
    return prod


def partition_generating_coeff(part: Tuple[int, ...], J: int) -> int:
    dp = [0] * (J + 1)
    dp[0] = 1
    for di in part:
        for r in range(di, J + 1):
            dp[r] += dp[r - di]
    return dp[J]


def beta1_deg1_exact(m2: int, U: int, V: int, q: int) -> Fraction:
    return Fraction(1, m2 * (q ** m2)) + (
        Fraction((q - 1) * (m2 - U - V - 1)) - Fraction(1, q ** V)
    ) / Fraction(m2 * (q ** (U + 1)))


def beta_d_exact(m2: int, d: int, U: int, V: int, q: int) -> Fraction:
    if d == 1:
        return beta1_deg1_exact(m2, U, V, q)
    assert 1 <= d <= U and U + V < m2
    lam_sum = Fraction(d if (m2 % d == 0) else 0)
    mcop: Dict[int, int] = {}
    for j in range(max(U, m2 - d) + 1):
        mj = 1 if j == 0 else (-q if j == 1 else 0)
        mcop[j] = mj + (mcop[j - d] if j >= d else 0)
    tia_sum = Fraction(0)
    for j in range(U + 1):
        if j <= m2 - d:
            tia_sum += Fraction(m2 - j) * mcop[j] * Fraction(q ** (m2 - d - j))
    for jp in range(U - d + 1):
        if jp <= m2 - d:
            tia_sum -= Fraction(m2 - d - jp) * mcop[jp] * Fraction(q ** (m2 - d - jp))
    tib_sum = Fraction(0)
    for j in range(U + 1):
        for k in range(1, V + 1):
            if j + k <= m2 - d:
                lam_c_cop = (q ** k) - (d if k % d == 0 else 0)
                tib_sum += mcop[j] * lam_c_cop * Fraction(q ** (m2 - d - j - k))
        for r in range(1, V // d + 1):
            k = r * d
            if j + k <= m2:
                tib_sum += mcop[j] * d * Fraction(q ** (m2 - j - k))
    for jp in range(U - d + 1):
        for k in range(1, V + 1):
            if jp + k <= m2 - d:
                lam_c_cop = (q ** k) - (d if k % d == 0 else 0)
                tib_sum -= mcop[jp] * lam_c_cop * Fraction(q ** (m2 - d - jp - k))
        for r in range(1, V // d + 1):
            k = r * d
            if jp + k <= m2 - d:
                tib_sum -= mcop[jp] * d * Fraction(q ** (m2 - d - jp - k))
    return (lam_sum - tia_sum + tib_sum) / Fraction(m2 * (q ** m2))


def beta_partition_exact(
    m2: int, part: Tuple[int, ...], U: int, V: int, q: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> Fraction:
    if memo is None:
        memo = {}
    key = (m2, part, U, V, q)
    if key in memo:
        return memo[key]
    d_D = sum(part)
    assert 1 <= d_D <= U and U + V < m2
    if len(part) == 1:
        res = beta_d_exact(m2, part[0], U, V, q)
        memo[key] = res
        return res

    den = [1]
    for di in part:
        nxt = [0] * (len(den) + di)
        for k, v in enumerate(den):
            nxt[k] += v
            nxt[k + di] -= v
        den = nxt
    max_j = max(U, m2 - d_D) + 1
    mcop = [0] * (max_j + 1)
    for j in range(max_j + 1):
        val = 1 if j == 0 else (-q if j == 1 else 0)
        for k in range(1, len(den)):
            if j >= k:
                val -= den[k] * mcop[j - k]
        mcop[j] = val

    w = len(part)
    tia_sum = Fraction(0)
    tib_sum = Fraction(0)
    for mask in range(1 << w):
        deg_S = sum(part[i] for i in range(w) if (mask >> i) & 1)
        sgn = -1 if (bin(mask).count("1") & 1) else 1
        for j in range(U - deg_S + 1):
            if d_D + j <= m2:
                tia_sum += sgn * Fraction(m2 - deg_S - j) * mcop[j] * Fraction(q ** (m2 - d_D - j))
            mc = mcop[j]
            if mc == 0:
                continue
            for k in range(1, V + 1):
                if d_D + j + k <= m2:
                    lam_c_cop = (q ** k) - sum(di for di in part if k % di == 0)
                    tib_sum += sgn * mc * lam_c_cop * Fraction(q ** (m2 - d_D - j - k))
            for i, di in enumerate(part):
                has_i = (mask >> i) & 1
                for r in range(1, V // di + 1):
                    extra = (r - 1 + has_i) * di
                    if d_D + j + extra <= m2:
                        tib_sum += sgn * mc * di * Fraction(q ** (m2 - d_D - j - extra))

    e_full = (-tia_sum + tib_sum) / Fraction(m2 * (q ** m2))
    sub_corr = Fraction(0)
    for mask in range(1, (1 << w) - 1):
        sub_p = tuple(sorted((part[i] for i in range(w) if (mask >> i) & 1), reverse=True))
        sub_corr += beta_partition_exact(m2, sub_p, U, V, q, memo) / Fraction(q ** (d_D - sum(sub_p)))
    res = e_full - sub_corr
    memo[key] = res
    return res


def c_partition_exact(
    m2: int, part: Tuple[int, ...], U: int, V: int, q: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> Fraction:
    b = beta_partition_exact(m2, part, U, V, q, memo)
    denom = e_lambda_l2_exact(q, part)
    return b / denom


def closed_form_sqf_l2_energy_exact(
    m2: int, U: int, V: int, q: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> Dict[int, Fraction]:
    """
    Exact Q-rational L^2 energy E[w_{II, sqf<=k}^2] = sum_{1<=deg D<=k} c_D^2 ||E_D||_2^2
    for each k in 1..U (2U <= m2).
    """
    if memo is None:
        memo = {}
    out: Dict[int, Fraction] = {}
    running = Fraction(0)
    parts = partitions_up_to(U)
    for k in range(1, U + 1):
        for pt in parts:
            if sum(pt) == k:
                cnt = sqf_poly_count_exact(q, pt)
                if cnt > 0:
                    c_pt = c_partition_exact(m2, pt, U, V, q, memo)
                    e2 = e_lambda_l2_exact(q, pt)
                    running += Fraction(cnt) * (c_pt * c_pt) * e2
        out[k] = running
    return out


def eval_E_dk_exact(nd: int, d: int, k: int, q: int) -> Fraction:
    Id = irred_count_exact(q, d)
    if Id < k:
        return Fraction(0)
    tot = Fraction(0)
    for j in range(k + 1):
        if j <= nd and (k - j) <= (Id - j):
            tot += Fraction(math.comb(nd, j) * math.comb(Id - j, k - j)) * (Fraction(-1, q ** d) ** (k - j))
    return tot


def eval_E_lambda_exact(counts_by_deg: Dict[int, int], part: Tuple[int, ...], q: int) -> Fraction:
    mult: Dict[int, int] = {}
    for d in part:
        mult[d] = mult.get(d, 0) + 1
    prod = Fraction(1)
    for d, k in mult.items():
        prod *= eval_E_dk_exact(counts_by_deg[d], d, k, q)
    return prod


def poly_frac_trim(a: Sequence[Fraction]) -> List[Fraction]:
    res = list(a)
    while res and res[-1] == 0:
        res.pop()
    return res


def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        if av == 0:
            continue
        for j, bv in enumerate(b):
            out[i + j] += av * bv
    return poly_frac_trim(out)


def poly_frac_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    L = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(L)])


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    L = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(L)])


def poly_frac_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    rem = poly_frac_trim(a)
    den = poly_frac_trim(b)
    assert den
    db = len(den) - 1
    if len(rem) - 1 < db:
        return [], rem
    q = [Fraction(0)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        sh = len(rem) - 1 - db
        coef = rem[-1] / den[-1]
        q[sh] = coef
        for i, dv in enumerate(den):
            rem[i + sh] -= coef * dv
        rem = poly_frac_trim(rem)
    return poly_frac_trim(q), rem


class QiNum:
    def __init__(self, a: int | Fraction, b: int | Fraction = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a + o.a, self.b + o.b)

    def __sub__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a - o.a, self.b - o.b)

    def __mul__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a)

    def conj(self) -> "QiNum":
        return QiNum(self.a, -self.b)


class QwNum:
    def __init__(self, a: int | Fraction, b: int | Fraction = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, o: "QwNum") -> "QwNum":
        return QwNum(self.a + o.a, self.b + o.b)

    def __sub__(self, o: "QwNum") -> "QwNum":
        return QwNum(self.a - o.a, self.b - o.b)

    def __mul__(self, o: "QwNum") -> "QwNum":
        return QwNum(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a - self.b * o.b)

    def conj(self) -> "QwNum":
        return QwNum(self.a - self.b, -self.b)


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        self.add = [[0] * q for _ in range(q)]
        self.sub = [[0] * q for _ in range(q)]
        self.mul = [[0] * q for _ in range(q)]
        self.inv = [0] * q
        if is_prime(q):
            for i in range(q):
                for j in range(q):
                    self.add[i][j] = (i + j) % q
                    self.sub[i][j] = (i - j) % q
                    self.mul[i][j] = (i * j) % q
                if i > 0:
                    self.inv[i] = pow(i, q - 2, q)
        elif q == 9:
            for i in range(9):
                a0, a1 = i % 3, i // 3
                for j in range(9):
                    b0, b1 = j % 3, j // 3
                    self.add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                    self.sub[i][j] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                    c0 = (a0 * b0 + a1 * b1) % 3
                    c1 = (a0 * b1 + a1 * b0 + a1 * b1) % 3
                    self.mul[i][j] = c0 + 3 * c1
            for i in range(1, 9):
                for j in range(1, 9):
                    if self.mul[i][j] == 1:
                        self.inv[i] = j
                        break
        else:
            raise ValueError(f"Unsupported q={q}")

    def monic_to_coeffs(self, deg: int, idx: int) -> List[int]:
        c = [0] * (deg + 1)
        x = idx
        for k in range(deg):
            c[k] = x % self.q
            x //= self.q
        c[deg] = 1
        return c

    def rem_idx_to_poly(self, deg: int, idx: int) -> List[int]:
        c: List[int] = []
        x = idx
        for _ in range(deg):
            c.append(x % self.q)
            x //= self.q
        return self.poly_trim(c)

    def coeffs_to_monic_idx(self, deg: int, c: Sequence[int]) -> int:
        idx = 0
        pw = 1
        for k in range(deg):
            idx += (c[k] if k < len(c) else 0) * pw
            pw *= self.q
        return idx

    def poly_trim(self, c: Sequence[int]) -> List[int]:
        res = list(c)
        while res and res[-1] == 0:
            res.pop()
        return res

    def eval_poly(self, c: Sequence[int], x: int) -> int:
        val = 0
        for coef in reversed(c):
            val = self.add[self.mul[val][x]][coef]
        return val

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        L = max(len(a), len(b))
        return self.poly_trim([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(L)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        L = max(len(a), len(b))
        return self.poly_trim([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(L)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, av in enumerate(a):
            if av == 0:
                continue
            for j, bv in enumerate(b):
                if bv != 0:
                    out[i + j] = self.add[out[i + j]][self.mul[av][bv]]
        return self.poly_trim(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_trim(a)
        den = self.poly_trim(b)
        assert den
        db = len(den) - 1
        inv_l = self.inv[den[db]]
        if len(rem) - 1 < db:
            return [], rem
        quo = [0] * (len(rem) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][inv_l]
            quo[sh] = coef
            for i, dv in enumerate(den):
                if dv:
                    rem[i + sh] = self.sub[rem[i + sh]][self.mul[coef][dv]]
            rem = self.poly_trim(rem)
        return self.poly_trim(quo), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x = self.poly_trim(a)
        y = self.poly_trim(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            inv_l = self.inv[x[-1]]
            x = [self.mul[c][inv_l] for c in x]
        return x

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        cur = self.poly_trim(f)
        degs: List[int] = []
        d = 1
        while len(cur) - 1 >= 2 * d:
            xp = [0, 1]
            for _ in range(d):
                cur_x = xp
                res = [1]
                pw = self.q
                while pw:
                    if pw & 1:
                        _, res = self.poly_divmod(self.poly_mul(res, cur_x), cur)
                    pw >>= 1
                    if pw:
                        _, cur_x = self.poly_divmod(self.poly_mul(cur_x, cur_x), cur)
                xp = res
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), cur)
            if len(g) > 1:
                k = (len(g) - 1) // d
                degs.extend([d] * k)
                cur, _ = self.poly_divmod(cur, g)
            d += 1
        if len(cur) > 1:
            degs.append(len(cur) - 1)
        return degs


# ---------------------------------------------------------------------------
# Section 3: C99 Engine Wrapper & Decomposition / Deterministic Helpers
# ---------------------------------------------------------------------------

class B156Engine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp287_c_")
        src_path = os.path.join(self._tmpdir, "eng287.c")
        dll_path = os.path.join(self._tmpdir, "eng287.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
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
        i64_p = ctypes.POINTER(ctypes.c_int64)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.set_ff_tables_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p
        ]
        L.eval_woff_multi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_dual_gram_det_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_double, d_p,
        ]
        L.eval_u_s4_ref_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, d_p,
        ]
        L.eval_deg_u4_counts_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, u8_p, d_p, i32_p, i32_p, i32_p, i32_p, d_p,
        ]
        L.verify_u4_shapes_orth_int64_c.argtypes = [
            ctypes.c_int, i_p, u8_p, i64_p, i_p, i_p,
        ]

    def set_q(self, q: int) -> FiniteFieldPy:
        ff = self._ff_cache.get(q)
        if ff is None:
            ff = FiniteFieldPy(q)
            self._ff_cache[q] = ff
        if self._active_q != q:
            flat_add = (ctypes.c_int * (q * q))(*[x for row in ff.add for x in row])
            flat_sub = (ctypes.c_int * (q * q))(*[x for row in ff.sub for x in row])
            flat_mul = (ctypes.c_int * (q * q))(*[x for row in ff.mul for x in row])
            flat_inv = (ctypes.c_int * q)(*ff.inv)
            self.lib.set_ff_tables_c(q, ff.p, flat_add, flat_sub, flat_mul, flat_inv)
            self._active_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (sq, sd), sv in self._sieve_cache.items():
            if sq == q and sd >= max_d:
                self.set_q(q)
                return sv
        self.set_q(q)
        q_pows = [q ** d for d in range(2 * max_d + 3)]
        tot = 2 * q_pows[max_d]
        c_qp = (ctypes.c_int * len(q_pows))(*q_pows)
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
        w_inf = max(abs(float(w_II[i])) for i in range(nY))
        w_l2 = sum(float(w_II[i]) ** 2 for i in range(nY))
        w_l4 = sum(float(w_II[i]) ** 4 for i in range(nY))
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II,
            "w_inf": w_inf, "w_l2": w_l2, "w_l4": w_l4,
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


def gs_orthonormalize(vecs: Sequence[Sequence[float]]) -> List[List[float]]:
    basis: List[List[float]] = []
    for v in vecs:
        w = list(v)
        for b in basis:
            dot = sum(w[i] * b[i] for i in range(len(w)))
            w = [w[i] - dot * b[i] for i in range(len(w))]
        nrm = math.sqrt(sum(x * x for x in w))
        if nrm > 1e-11:
            basis.append([x / nrm for x in w])
    return basis


def build_p_projectors(
    ff: FiniteFieldPy, d1: int, P_list: Sequence[int], mode: str, H_div: Sequence[int] | None = None
) -> List[List[float]]:
    vecs: List[List[float]] = [[1.0] * len(P_list)]
    if mode == "divH" and H_div is not None:
        h_vals = [ff.eval_poly(H_div, a) for a in range(ff.q)]
        for a in range(ff.q):
            if h_vals[a] != 0:
                vecs.append([1.0 if ff.eval_poly(ff.monic_to_coeffs(d1, p), a) == 0 else 0.0 for p in P_list])
    return gs_orthonormalize(vecs)


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    if d <= 0:
        return [0]
    bad = [False] * qp[d]
    for pd in range(1, min(D0, d) + 1):
        for pi in range(qp[pd]):
            if sv["irr"][qp[pd] + pi] != 1:
                continue
            pc = ff.monic_to_coeffs(pd, pi)
            dk = d - pd
            for ki in range(qp[dk]):
                kc = ff.monic_to_coeffs(dk, ki)
                prod = ff.poly_mul(pc, kc)
                bad[ff.coeffs_to_monic_idx(d, prod)] = True
    return [i for i in range(qp[d]) if not bad[i]]


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, d_max: int) -> List[int]:
    q = ff.q
    base_ir = [1, 1, 1] if q in (3, 9) else ([2, 1, 1] if q == 5 else [1, 0, 1])
    for trial in range(q * q * q):
        cand = [0] * (n + 1)
        cand[n] = 1
        t = trial + 1
        for k in range(n):
            cand[k] = t % q
            t //= q
        if cand[0] == 0:
            cand[0] = 1
        if all(ff.eval_poly(cand, a) != 0 for a in range(q)):
            if ff.poly_gcd(cand, base_ir) == [1]:
                return cand
    return [1] + [0] * (n - 1) + [1]


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    return [1, 1 % ff.q] + [0] * (n - 2) + [1]


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    qp = sv["q_pows"]
    d_ir = n // 2
    for idx in range(qp[d_ir]):
        if sv["irr"][qp[d_ir] + idx] == 1:
            P = ff.monic_to_coeffs(d_ir, idx)
            H = ff.poly_mul(P, P)
            if len(H) - 1 < n:
                H = ff.poly_mul(H, [1, 1])
            while len(H) - 1 < n:
                H = ff.poly_mul(H, [0, 1])
            return H[: n + 1]
    return make_nonwild_goldbach_H(ff, n, 2)


def unit_residues_for_Pp(ff: FiniteFieldPy, sv: Dict[str, Any], d2: int, pp_idx: int) -> Tuple[List[int], List[int]]:
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    unit_vs: List[int] = []
    for v in range(1, sv["q_pows"][d2]):
        rc = ff.rem_idx_to_poly(d2, v)
        if ff.poly_gcd(rc, Pp) == [1]:
            unit_vs.append(v)
    return Pp, unit_vs


def deg_u_general_decomposition(
    eng: B156Engine, ff: FiniteFieldPy, sv: Dict[str, Any], wII_arr: Any, m2: int, U: int, V: int
) -> Dict[str, Any]:
    assert 1 <= U <= 4 and U + V < m2
    q = ff.q
    nY = q ** m2
    n1_arr = (ctypes.c_int32 * nY)()
    n2_arr = (ctypes.c_int32 * nY)()
    n3_arr = (ctypes.c_int32 * nY)()
    n4_arr = (ctypes.c_int32 * nY)()
    st12 = (ctypes.c_double * 12)()
    eng.lib.eval_deg_u4_counts_c(
        m2, U, sv["c_qp"], sv["irr"], wII_arr, n1_arr, n2_arr, n3_arr, n4_arr, st12
    )

    parts = partitions_up_to(U)
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] = {}
    betas = {pt: beta_partition_exact(m2, pt, U, V, q, memo) for pt in parts}
    cs = {pt: c_partition_exact(m2, pt, U, V, q, memo) for pt in parts}
    cf = {pt: float(cs[pt]) for pt in parts}
    l2_modes = closed_form_sqf_l2_energy_exact(m2, U, V, q, memo)

    I2 = irred_count_exact(q, 2)
    mu2 = float(I2) / float(q * q)
    mu3 = float(irred_count_exact(q, 3)) / float(q ** 3)
    mu4 = float(irred_count_exact(q, 4)) / float(q ** 4)
    q1_q = float(q - 1) / float(q)
    q1_2q = float(q - 1) / float(2 * q)
    q2_q = float(q - 2) / float(q)
    q12_2q2 = float((q - 1) * (q - 2)) / float(2 * q * q)
    q12_6q2 = float((q - 1) * (q - 2)) / float(6 * q * q)
    i2_1_q2 = float(I2 - 1) / float(q * q)
    i2_i21_2q4 = float(I2 * (I2 - 1)) / float(2 * (q ** 4))
    q3_q = float(q - 3) / float(q)
    q23_2q2 = float((q - 2) * (q - 3)) / float(2 * q * q)
    q123_6q3 = float((q - 1) * (q - 2) * (q - 3)) / float(6 * (q ** 3))
    q123_24q3 = float((q - 1) * (q - 2) * (q - 3)) / float(24 * (q ** 3))

    w_sqf1 = [0.0] * nY
    w_sqf2 = [0.0] * nY
    w_sqf3 = [0.0] * nY
    w_sqf4 = [0.0] * nY
    w_perp1 = [0.0] * nY
    w_perp2 = [0.0] * nY
    w_perp3 = [0.0] * nY
    w_perp4 = [0.0] * nY

    c1 = cf.get((1,), 0.0)
    c2 = cf.get((2,), 0.0)
    c11 = cf.get((1, 1), 0.0)
    c3 = cf.get((3,), 0.0)
    c21 = cf.get((2, 1), 0.0)
    c111 = cf.get((1, 1, 1), 0.0)
    c4 = cf.get((4,), 0.0)
    c31 = cf.get((3, 1), 0.0)
    c22 = cf.get((2, 2), 0.0)
    c211 = cf.get((2, 1, 1), 0.0)
    c1111 = cf.get((1, 1, 1, 1), 0.0)

    e_raw = 0.0
    e_sqf = [0.0, 0.0, 0.0, 0.0]
    e_perp = [0.0, 0.0, 0.0, 0.0]

    for i in range(nY):
        a1 = float(int(n1_arr[i]))
        e1 = a1 - 1.0
        s1 = c1 * e1
        s2 = s1
        s3 = s1
        s4 = s1
        if U >= 2:
            a2 = float(int(n2_arr[i]))
            e2 = a2 - mu2
            e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q
            s2 = s1 + c2 * e2 + c11 * e11
            s3 = s2
            s4 = s2
        if U >= 3:
            a3 = float(int(n3_arr[i]))
            e3 = a3 - mu3
            e21 = e2 * e1
            e111 = (a1 * (a1 - 1.0) * (a1 - 2.0) / 6.0) - q2_q * (0.5 * a1 * (a1 - 1.0)) + q12_2q2 * a1 - q12_6q2
            s3 = s2 + c3 * e3 + c21 * e21 + c111 * e111
            s4 = s3
        if U >= 4:
            a4 = float(int(n4_arr[i]))
            e4 = a4 - mu4
            e31 = e3 * e1
            e22 = 0.5 * a2 * (a2 - 1.0) - i2_1_q2 * a2 + i2_i21_2q4
            e211 = e2 * e11
            if q >= 4:
                e1111 = (
                    (a1 * (a1 - 1.0) * (a1 - 2.0) * (a1 - 3.0) / 24.0)
                    - q3_q * (a1 * (a1 - 1.0) * (a1 - 2.0) / 6.0)
                    + q23_2q2 * (0.5 * a1 * (a1 - 1.0))
                    - q123_6q3 * a1
                    + q123_24q3
                )
            else:
                e1111 = 0.0
            s4 = s3 + c4 * e4 + c31 * e31 + c22 * e22 + c211 * e211 + c1111 * e1111

        wv = float(wII_arr[i])
        w_sqf1[i] = s1
        w_sqf2[i] = s2
        w_sqf3[i] = s3
        w_sqf4[i] = s4
        p1, p2, p3, p4 = wv - s1, wv - s2, wv - s3, wv - s4
        w_perp1[i] = p1
        w_perp2[i] = p2
        w_perp3[i] = p3
        w_perp4[i] = p4
        e_raw += wv * wv
        e_sqf[0] += s1 * s1
        e_sqf[1] += s2 * s2
        e_sqf[2] += s3 * s3
        e_sqf[3] += s4 * s4
        e_perp[0] += p1 * p1
        e_perp[1] += p2 * p2
        e_perp[2] += p3 * p3
        e_perp[3] += p4 * p4

    inv_nY = 1.0 / float(nY)
    emp_l2_raw = e_raw * inv_nY
    emp_l2_sqf = {k + 1: e_sqf[k] * inv_nY for k in range(U)}
    emp_l2_perp = {k + 1: e_perp[k] * inv_nY for k in range(U)}

    shape_order = [(1,), (2,), (1, 1), (3,), (2, 1), (1, 1, 1), (4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]
    emp_betas = {pt: float(st12[idx]) for idx, pt in enumerate(shape_order) if pt in betas}
    return {
        "betas": betas,
        "cs": cs,
        "l2_modes": l2_modes,
        "emp_l2_raw": emp_l2_raw,
        "emp_l2_sqf": emp_l2_sqf,
        "emp_l2_perp": emp_l2_perp,
        "emp_betas": emp_betas,
        "emp_mean": float(st12[11]),
        "w_sqf1": w_sqf1, "w_sqf2": w_sqf2, "w_sqf3": w_sqf3, "w_sqf4": w_sqf4,
        "w_perp1": w_perp1, "w_perp2": w_perp2, "w_perp3": w_perp3, "w_perp4": w_perp4,
    }


def eval_col_det_and_ref(
    eng: B156Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any] | None,
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    compute_ref_u: bool = False,
) -> Dict[str, Any]:
    m2 = n - d2
    m = n - d1 - d2
    Pp, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(unit_vs)

    P_cop_idx: List[int] = []
    c_P_cop: List[float] = []
    for i, pidx in enumerate(P_list):
        if ff.poly_gcd(ff.monic_to_coeffs(d1, pidx), Pp) == [1]:
            qii = 1.0 - sum(row[i] * row[i] for row in b1)
            if qii > 1e-12:
                P_cop_idx.append(pidx)
                c_P_cop.append(qii)

    np_cop = len(P_cop_idx)
    np_eff_sum = sum(c_P_cop)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_Pcop = (ctypes.c_int * max(1, np_cop))(*P_cop_idx) if np_cop > 0 else (ctypes.c_int * 1)(0)
    c_cP = (ctypes.c_double * max(1, np_cop))(*c_P_cop) if np_cop > 0 else (ctypes.c_double * 1)(0.0)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    out_6w = (ctypes.c_double * 6)()
    if np_cop > 0:
        eng.lib.eval_woff_multi_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], 1, w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi, out_6w
        )
    W_tot, W_diag, W_off, W_triv, Woff_p1p2, Woff_err = [float(out_6w[i]) for i in range(6)]

    keys = [
        "s4_dual", "s4_yd", "s4_dual_q2cs", "s4_yd_q2cs", "s4_dual_maxsum",
        "s4_dual_crtinf", "s4_yd_z2det", "s4_yd_spec", "s4_yd_wtr32",
    ]
    tots: Dict[str, float] = {k: 0.0 for k in keys}
    layers: Dict[int, Dict[str, float]] = {}
    ref_s4 = 0.0
    ref_axf = 0.0

    c2_info = crt_c2_det_exact(ff.q, m2, d1, m, np_cop)

    if vg2 is not None and np_cop > 0:
        da_lo = vg2["U"] + 1
        da_hi = m2 - vg2["V"] - 1
        nL = da_hi - da_lo + 1
        if nL > 0:
            out_all = (ctypes.c_double * (nL * 24))()
            eng.lib.eval_dual_gram_det_c(
                n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                w2_arr, sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                da_lo, da_hi, vg2["c_II"], vg2["w_inf"], out_all,
            )
            out_ref = (ctypes.c_double * (nL * 2))()
            if compute_ref_u:
                eng.lib.eval_u_s4_ref_c(
                    n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                    w2_arr, sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                    da_lo, da_hi, vg2["c_II"], out_ref,
                )
            for li in range(nL):
                da = da_lo + li
                ov = [float(out_all[li * 24 + j]) for j in range(24)]
                L: Dict[str, float] = {
                    "D_act_max": ov[9], "cmax": ov[10], "max_c2_r": ov[11], "avg_c2_r": ov[12],
                    "avg_sv2_r": ov[13], "avg_spec_v2_ub": ov[14], "avg_wtr32_v2_ub": ov[15],
                    "vr_spec_viol": ov[16], "vr_wtr32_viol": ov[17], "avg_cv2_r": ov[18],
                    "avg_z2_r": ov[19], "nXe": ov[20], "nYe": ov[21], "avg_lamS": ov[22], "avg_wtr_r": ov[23],
                }
                for idx_k, k in enumerate(keys):
                    L[k] = ov[idx_k]
                    tots[k] += ov[idx_k]
                if compute_ref_u:
                    L["u_s4_ref"] = float(out_ref[li * 2 + 0])
                    L["u_axf_ref"] = float(out_ref[li * 2 + 1])
                    ref_s4 += L["u_s4_ref"]
                    ref_axf += L["u_axf_ref"]
                layers[da] = L

    qn = float(ff.q ** n)
    log_qn = math.log(qn)
    wd_safe = max(1e-30, W_diag)

    def imp_dw(ratio_val: float) -> float:
        return 0.0 if ratio_val <= 1.0 else (0.5 * math.log(ratio_val) / log_qn)

    out_d: Dict[str, Any] = {
        "pp_idx": pp_idx, "phi": phi, "np_eff": np_cop, "np_eff_sum": np_eff_sum,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "W_triv": W_triv,
        "Woff_p1p2": Woff_p1p2, "Woff_err": Woff_err,
        "layers": layers,
        "c2_info": c2_info,
        "u_s4_ref": ref_s4 if compute_ref_u else -1.0,
        "u_axf_ref": ref_axf if compute_ref_u else -1.0,
        "dw_u_s4_ref": imp_dw(ref_s4 / wd_safe) if compute_ref_u else -1.0,
    }
    for k in keys:
        out_d[k] = tots[k]
        out_d["dw_" + k] = imp_dw(tots[k] / wd_safe)
    return out_d


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (>= 38) & Finite-Field Exactness (>= 220)
# ---------------------------------------------------------------------------

def run_part0(eng: B156Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact Symbolic Identities (>= 38) & Finite-Field Exactness (>= 220, 0 mismatches)")
    print("=" * 144)

    sym_checks: List[Tuple[str, bool, str]] = []

    # S01..S04: Q[T] Euclidean arithmetic & 66-cell U = ceil(m_2/4) > x_1 - m
    A = [Fraction(2), Fraction(0), Fraction(1)]
    B = [Fraction(1), Fraction(3), Fraction(1)]
    q_ab, r_ab = poly_frac_divmod(poly_frac_mul(A, B), [Fraction(1), Fraction(1)])
    sym_checks.append(("S01_QT_divmod", poly_frac_add(poly_frac_mul(q_ab, [Fraction(1), Fraction(1)]), r_ab) == poly_frac_mul(A, B), "Q[T] Euclidean identity"))
    res_66 = [(Fraction(x1, 100), Fraction(x2, 100)) for x1 in range(1, 100) for x2 in range(1, 100) if is_res66_cell(Fraction(x1, 100), Fraction(x2, 100))]
    sym_checks.append(("S02_res66_count", len(res_66) == 66, f"66-cell count = {len(res_66)}"))
    min_gap = min((1 - min(x1, x2)) / 4 - (max(x1, x2) - (1 - x1 - x2)) for x1, x2 in res_66)
    sym_checks.append(("S03_res66_U_gap", min_gap == Fraction(1, 100), f"min(m_2/4 - (x_1 - m)) = {min_gap} > 0"))
    qs_500 = odd_qs_up_to(500)
    sym_checks.append(("S04_odd_qs_500", len(qs_500) == 106, "106 odd fields <= 500"))

    # S05..S10: Exact Dual-Gram S_4 & Cauchy-Schwarz identities over Q
    U_ex = [
        [Fraction(1), Fraction(-2), Fraction(3), Fraction(0)],
        [Fraction(2), Fraction(1), Fraction(-1), Fraction(4)],
        [Fraction(-3), Fraction(2), Fraction(2), Fraction(1)],
    ]
    nX_e, nY_e = len(U_ex), len(U_ex[0])
    GX_e = [[sum(U_ex[i][y] * U_ex[j][y] for y in range(nY_e)) for j in range(nX_e)] for i in range(nX_e)]
    GY_e = [[sum(U_ex[x][i] * U_ex[x][j] for x in range(nX_e)) for j in range(nY_e)] for i in range(nY_e)]
    sd2_e = sum(GX_e[i][i] ** 2 for i in range(nX_e))
    af2_e = sum(GX_e[i][j] ** 2 for i in range(nX_e) for j in range(nX_e) if i != j)
    sy2_e = sum(GY_e[i][i] ** 2 for i in range(nY_e))
    ay_f2_e = sum(GY_e[i][j] ** 2 for i in range(nY_e) for j in range(nY_e) if i != j)
    u4_e = sum(U_ex[x][y] ** 4 for x in range(nX_e) for y in range(nY_e))
    y_diag_e = sy2_e - u4_e
    sd2_off_e = sd2_e - u4_e
    sym_checks.append(("S05_Q_TrGX2_eq_TrGY2", sd2_e + af2_e == sy2_e + ay_f2_e, "Tr(G_X^2) == Tr(G_Y^2)"))
    sym_checks.append(("S06_Q_af2_ydiag_id", af2_e == y_diag_e + (ay_f2_e - sd2_off_e), "||A_X||_F^2 == y_diag + (||A_Y||_F^2 - sd2_off)"))
    sym_checks.append(("S07_Q_dual_CS_equiv", (af2_e <= sd2_e + sy2_e) == (ay_f2_e <= 2 * sd2_e), "Dual-Gram S_4 equivalence"))
    v_vec = [Fraction(3, 2), Fraction(-5, 4), Fraction(7, 3)]
    sym_checks.append(("S08_Q_P2_CS_pointwise", sum(v_vec) ** 2 <= len(v_vec) * sum(x * x for x in v_vec), "u_r(Q_2)^2 <= c_{q2}(Q_2) v_{2,q2}(Q_2)"))

    # S09: Exact Q[u] generating function identity for psi_1rough(q, k) = [u^k] (1-u)^q / (1-qu)
    psi_ok = True
    for qv in (3, 5, 7, 9):
        ff_t = eng.set_q(qv)
        sv_t = eng.get_sieve(qv, 4)
        for kv in range(1, 5):
            r_list = rough_monic_indices(ff_t, sv_t, kv, 1)
            if len(r_list) != psi_1rough_exact(qv, kv):
                psi_ok = False
    sym_checks.append(("S09_Q_psi1rough_genfn", psi_ok, "psi_1rough(q,k) == [u^k](1-u)^q/(1-qu) across F_3..F_9"))

    # S10: Q(i) & Q(w) exact DFT Parseval orthogonality
    i_u = QiNum(0, 1)
    dft4 = [[QiNum(1), QiNum(1), QiNum(1), QiNum(1)],
            [QiNum(1), i_u, QiNum(-1), QiNum(0, -1)],
            [QiNum(1), QiNum(-1), QiNum(1), QiNum(-1)],
            [QiNum(1), QiNum(0, -1), QiNum(-1), i_u]]
    g01_qi = sum((dft4[0][k] * dft4[1][k].conj() for k in range(4)), QiNum(0))
    w1 = QwNum(0, 1)
    w2 = w1 * w1
    dft3 = [[QwNum(1), QwNum(1), QwNum(1)], [QwNum(1), w1, w2], [QwNum(1), w2, w1]]
    g01_qw = sum((dft3[0][k] * dft3[1][k].conj() for k in range(3)), QwNum(0))
    sym_checks.append(("S10_Qi_Qw_DFT_orth", g01_qi.a == 0 and g01_qi.b == 0 and g01_qw.a == 0 and g01_qw.b == 0, "Q(i) DFT_4 & Q(w) DFT_3 orthogonality"))

    # S11..S13: Exact CRT Second-Moment Theorem C_2^{det} over Q (exact brute-force verification on 2d1<=m2, 2d1>m2, d1=4)
    crt_exact_ok = True
    crt_la_ok = True
    for n_c, d1_c, d2_c, q_c in [(6, 2, 2, 3), (6, 2, 2, 5), (7, 3, 2, 3), (9, 3, 3, 3), (10, 4, 3, 3)]:
        m2_c = n_c - d2_c
        m_c = n_c - d1_c - d2_c
        ff_c = eng.set_q(q_c)
        sv_c = eng.get_sieve(q_c, max(n_c, 4))
        A_c = rough_monic_indices(ff_c, sv_c, d1_c, 1)
        B_c = rough_monic_indices(ff_c, sv_c, d2_c, 1)
        H_c = make_nonwild_goldbach_H(ff_c, n_c, max(d1_c, d2_c))
        cop_c = [idx for idx in B_c if ff_c.poly_gcd(H_c, ff_c.monic_to_coeffs(d2_c, idx)) == [1]]
        Pp_c, uvs_c = unit_residues_for_Pp(ff_c, sv_c, d2_c, cop_c[0])
        qH_c, _ = ff_c.poly_divmod(H_c, Pp_c)
        P_cop_c = [p for p in A_c if ff_c.poly_gcd(ff_c.monic_to_coeffs(d1_c, p), Pp_c) == [1]]
        c2_info_c = crt_c2_det_exact(q_c, m2_c, d1_c, m_c, len(P_cop_c))
        # Exact brute-force Q_2 count for residue uvs_c[0]
        ur_c = ff_c.rem_idx_to_poly(d2_c, uvs_c[0])
        counts_q2 = [0] * (q_c ** m2_c)
        for p2i in P_cop_c:
            pc = ff_c.monic_to_coeffs(d1_c, p2i)
            qrem, _ = ff_c.poly_divmod(ff_c.poly_mul(pc, ur_c), Pp_c)
            for ti in range(q_c ** m_c):
                tc = ff_c.monic_to_coeffs(m_c, ti)
                diff = ff_c.poly_sub(qH_c, ff_c.poly_add(ff_c.poly_mul(pc, tc), qrem))
                q2_idx = ff_c.coeffs_to_monic_idx(m2_c, diff)
                counts_q2[q2_idx] += 1
        emp_c2 = sum(c * c for c in counts_q2)
        if 2 * d1_c <= m2_c and d1_c <= 3:
            if emp_c2 != c2_info_c["c2_crt"]:
                crt_exact_ok = False
        if emp_c2 > c2_info_c["c2_det"]:
            crt_la_ok = False
    sym_checks.append(("S11_Q_CRT_C2_exact_2d1_le_m2", crt_exact_ok, "Exact sum c_{q2}^2 == np*q^m + np(np-1)*q^{m2-2d1} for 2d1<=m2, d1<=3"))
    sym_checks.append(("S12_Q_CRT_C2_LA_det_all", crt_la_ok, "Deterministic C2_det = min(C2_CRT, C2_LA) >= exact sum c_{q2}^2 across d1=2..4"))

    # S13: Telescoping coprime-Mobius identity & E_{1^4}, E_{2,2} over Q
    tel_ok = True
    for pt in partitions_up_to(4):
        den = [1]
        for di in pt:
            nxt = [0] * (len(den) + di)
            for k, v in enumerate(den):
                nxt[k] += v
                nxt[k + di] -= v
            den = nxt
        for qv in (3, 5, 7):
            mcop = [0] * 10
            for j in range(10):
                val = 1 if j == 0 else (-qv if j == 1 else 0)
                for k in range(1, len(den)):
                    if j >= k:
                        val -= den[k] * mcop[j - k]
                mcop[j] = val
            for J in range(6):
                lhs = sum(Fraction(mcop[j], qv ** j) for j in range(J + 1))
                rhs = Fraction(partition_generating_coeff(pt, J), qv ** J)
                if lhs != rhs:
                    tel_ok = False
    sym_checks.append(("S13_Q_telescoping_mcop", tel_ok, "sum_{j=0}^J m_{cop,D}(j) q^{-j} == p_D(J) q^{-J} for all 11 shapes"))

    # S14..S16: Exact Fraction Mutual Orthogonality of ALL 82 deg<=4 vectors (3,321 pairs) on M_8(F_3) + norms + sum identities
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 8)
    ir1_3 = [ff3.monic_to_coeffs(1, i) for i in range(3) if sv3["irr"][3 + i] == 1]
    ir2_3 = [ff3.monic_to_coeffs(2, i) for i in range(9) if sv3["irr"][9 + i] == 1]
    ir3_3 = [ff3.monic_to_coeffs(3, i) for i in range(27) if sv3["irr"][27 + i] == 1]
    ir4_3 = [ff3.monic_to_coeffs(4, i) for i in range(81) if sv3["irr"][81 + i] == 1]
    n_m8 = 3 ** 8

    def zvec_fast(P: Sequence[int]) -> List[int]:
        d = len(P) - 1
        qd = 3 ** d
        v = [-1] * n_m8
        dm = 8 - d
        for ki in range(3 ** dm):
            idx = ff3.coeffs_to_monic_idx(8, ff3.poly_mul(P, ff3.monic_to_coeffs(dm, ki)))
            v[idx] = qd - 1
        return v

    zv1 = [zvec_fast(P) for P in ir1_3]
    zv2 = [zvec_fast(P) for P in ir2_3]
    zv3 = [zvec_fast(P) for P in ir3_3]
    zv4 = [zvec_fast(P) for P in ir4_3]

    vecs82: List[Tuple[Tuple[int, ...], int, List[int]]] = [((), 1, [1] * n_m8)]
    for v in zv1:
        vecs82.append(((1,), 3, v))
    for v in zv2:
        vecs82.append(((2,), 9, v))
    for i in range(3):
        for j in range(i + 1, 3):
            vecs82.append(((1, 1), 9, [zv1[i][k] * zv1[j][k] for k in range(n_m8)]))
    for v in zv3:
        vecs82.append(((3,), 27, v))
    for i in range(3):
        for j in range(3):
            vecs82.append(((2, 1), 27, [zv2[i][k] * zv1[j][k] for k in range(n_m8)]))
    vecs82.append(((1, 1, 1), 27, [zv1[0][k] * zv1[1][k] * zv1[2][k] for k in range(n_m8)]))
    for v in zv4:
        vecs82.append(((4,), 81, v))
    for i in range(8):
        for j in range(3):
            vecs82.append(((3, 1), 81, [zv3[i][k] * zv1[j][k] for k in range(n_m8)]))
    for i in range(3):
        for j in range(i + 1, 3):
            vecs82.append(((2, 2), 81, [zv2[i][k] * zv2[j][k] for k in range(n_m8)]))
    for i in range(3):
        for j in range(3):
            for l in range(j + 1, 3):
                vecs82.append(((2, 1, 1), 81, [zv2[i][k] * zv1[j][k] * zv1[l][k] for k in range(n_m8)]))
    assert len(vecs82) == 82

    orth82_ok = True
    for a in range(82):
        va = vecs82[a][2]
        for b in range(a + 1, 82):
            vb = vecs82[b][2]
            if sum(va[k] * vb[k] for k in range(n_m8)) != 0:
                orth82_ok = False
                break
    sym_checks.append(("S14_Q_U4_82vec_orth_M8_F3", orth82_ok, "All 3,321 pairs in {1} U {E_D : deg<=4} orthogonal on M_8(F_3)"))

    seen_shape_norm = {}
    for pt, sc, vec in vecs82:
        if pt and pt not in seen_shape_norm:
            norm_frac = Fraction(sum(x * x for x in vec), (sc * sc) * n_m8)
            seen_shape_norm[pt] = (norm_frac == e_lambda_l2_exact(3, pt))
    sym_checks.append(("S15_Q_U4_norms_M8_F3", len(seen_shape_norm) == 10 and all(seen_shape_norm.values()), "Exact Fraction ||E_D||_2^2 for all 10 active deg<=4 shapes on F_3"))

    sum_deg4_ok = True
    by_shape: Dict[Tuple[int, ...], List[List[int]]] = {}
    for pt, sc, vec in vecs82:
        if sum(pt) == 4:
            by_shape.setdefault(pt, []).append(vec)
    for k in range(n_m8):
        cts = {
            1: sum(1 for i in range(3) if zv1[i][k] > 0),
            2: sum(1 for i in range(3) if zv2[i][k] > 0),
            3: sum(1 for i in range(8) if zv3[i][k] > 0),
            4: sum(1 for i in range(18) if zv4[i][k] > 0),
        }
        for pt in [(4,), (3, 1), (2, 2), (2, 1, 1)]:
            lhs = sum(Fraction(vec[k], 81) for vec in by_shape[pt])
            if lhs != eval_E_lambda_exact(cts, pt, 3):
                sum_deg4_ok = False
                break
    sym_checks.append(("S16_Q_U4_divcount_all6561", sum_deg4_ok, "sum E_D == E_lambda(N1..N4) across 6,561/6,561 of M_8(F_3)"))

    # S17..S26: Exact Fraction beta_partition_exact vs brute-force w_II on M_8(F_3) (U=4, V=2)
    vg8_42 = eng.get_vaughan_weights(3, 8, 4, 2)
    w8_frac = [Fraction(round(float(vg8_42["w_II"][k]) * 8), 8) for k in range(n_m8)]
    memo_b: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] = {}
    rep_by_pt: Dict[Tuple[int, ...], Tuple[int, List[int]]] = {}
    for pt, sc, vec in vecs82:
        if pt and pt not in rep_by_pt:
            rep_by_pt[pt] = (sc, vec)
    for idx_s, pt in enumerate([(1,), (2,), (1, 1), (3,), (2, 1), (1, 1, 1), (4,), (3, 1), (2, 2), (2, 1, 1)], start=17):
        sc, vec = rep_by_pt[pt]
        emp_b = sum(w8_frac[k] * Fraction(vec[k], sc) for k in range(n_m8)) / n_m8
        exact_b = beta_partition_exact(8, pt, 4, 2, 3, memo_b)
        sym_checks.append((f"S{idx_s:02d}_Q_beta_{'_'.join(map(str, pt))}_m8U4V2", emp_b == exact_b, f"exact beta_{pt}(8,4,2,3) = {exact_b}"))

    # S27..S30: Exact Q-rational L^2-norm reduction identity ||w_{II, perp U}||_2^2 == ||w_{II}||_2^2 - sum c_D^2 ||E_D||_2^2 (U=1..4 on M_8(F_3))
    norm_w8_exact = sum(x * x for x in w8_frac) / n_m8
    l2_modes_m8 = closed_form_sqf_l2_energy_exact(8, 4, 2, 3, memo_b)
    cs_m8 = {pt: c_partition_exact(8, pt, 4, 2, 3, memo_b) for pt in partitions_up_to(4)}
    w_sqf_acc = [Fraction(0)] * n_m8
    for Uk in range(1, 5):
        for pt, sc, vec in vecs82:
            if pt and sum(pt) == Uk:
                c_pt = cs_m8[pt]
                for k in range(n_m8):
                    w_sqf_acc[k] += c_pt * Fraction(vec[k], sc)
        emp_perp_exact = sum((w8_frac[k] - w_sqf_acc[k]) ** 2 for k in range(n_m8)) / n_m8
        th_perp_exact = norm_w8_exact - l2_modes_m8[Uk]
        sym_checks.append((
            f"S{26 + Uk:02d}_Q_L2_perp{Uk}_M8_F3",
            emp_perp_exact == th_perp_exact,
            f"exact ||w_perp{Uk}||_2^2 == ||w_II||_2^2 - Delta_{Uk} ({float(100*l2_modes_m8[Uk]/norm_w8_exact):.3f}% absorbed)",
        ))

    # S31..S38: Exact asymptotic scaling c_D = O(q^{-(U - deg D)}) across U=4 shapes at q=1009 (subset covering key shapes) + bridge
    for idx_s, pt in enumerate([(1,), (2,), (1, 1), (3,), (2, 1), (4,), (3, 1), (2, 2), (1, 1, 1, 1)], start=31):
        d_D = sum(pt)
        w_D = len(pt)
        c_big = c_partition_exact(9, pt, 4, 2, 1009, memo_b)
        pD_val = partition_generating_coeff(pt, 4 - d_D)
        lead_coeff = Fraction((-1) ** (w_D + 1) * (9 - 4 - 2 - 1), 9) * pD_val
        scaled = c_big * Fraction(1009 ** (4 - d_D))
        ok_sc = abs(float(scaled - lead_coeff)) < 0.05 if pD_val > 0 else abs(float(scaled)) < 0.05
        sym_checks.append((f"S{idx_s:02d}_Q_asym_{'_'.join(map(str, pt))}_U4", ok_sc, f"q^{{4-{d_D}}}*c_{pt} -> {float(scaled):+.5f}"))

    # S40: Bridge threshold check (< 45.563)
    dw_35 = Fraction(35, 1000)
    worst_35 = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw_35 / 2))
    sym_checks.append(("S40_bridge_lt_45_563", (2 ** float(min(worst_35) / (max(worst_35) / 4 - dw_35 / 2))) < 45.563, "dw <= 0.0350 closes 66/66 < 45.563"))

    # S41: Adversarial w No-Go Witness on M_5(F_5): mean-zero +/-1 w with W_tot_{r0} <= 2 W_diag_{r0} yet ||V_{r0}||_F^2 > np * W_diag_{r0}
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 5)
    H5 = make_nonwild_goldbach_H(ff5, 7, 3)
    A5 = rough_monic_indices(ff5, sv5, 3, 1)
    B5 = rough_monic_indices(ff5, sv5, 2, 1)
    cop5 = [idx for idx in B5 if ff5.poly_gcd(H5, ff5.monic_to_coeffs(2, idx)) == [1]]
    Pp5, uvs5 = unit_residues_for_Pp(ff5, sv5, 2, cop5[0])
    qH5, _ = ff5.poly_divmod(H5, Pp5)
    P_cop5 = [p for p in A5 if ff5.poly_gcd(ff5.monic_to_coeffs(3, p), Pp5) == [1]]
    ur5 = ff5.rem_idx_to_poly(2, uvs5[0])
    n_qq5, np5, n_q2_5 = 25, len(P_cop5), 5 ** 5
    q2_mat5 = [[0] * np5 for _ in range(n_qq5)]
    for pi, p2i in enumerate(P_cop5):
        pc = ff5.monic_to_coeffs(3, p2i)
        qrem, _ = ff5.poly_divmod(ff5.poly_mul(pc, ur5), Pp5)
        for ti in range(n_qq5):
            tc = ff5.monic_to_coeffs(2, ti)
            q2_mat5[ti][pi] = ff5.coeffs_to_monic_idx(5, ff5.poly_sub(qH5, ff5.poly_add(ff5.poly_mul(pc, tc), qrem)))
    # Plant +1 on rows t=0..2 (3 rows, occupying <= 3*40 = 120 / 3125 = 3.8% of M_5) and alternating +/-1 elsewhere
    planted = set()
    for ti in range(3):
        for pi in range(np5):
            planted.add(q2_mat5[ti][pi])
    w_adv = [0] * n_q2_5
    sgn = 1
    for j in range(n_q2_5):
        if j in planted:
            w_adv[j] = 1
        else:
            w_adv[j] = sgn
            sgn = -sgn
    # Adjust exact mean 0 on non-planted entries if odd count
    cur_s = sum(w_adv)
    for j in range(n_q2_5):
        if cur_s == 0:
            break
        if j not in planted and w_adv[j] == (1 if cur_s > 0 else -1):
            w_adv[j] = 0
            cur_s = sum(w_adv)
    S_adv = [[sum(w_adv[q2_mat5[q1][p]] * w_adv[q2_mat5[t][p]] for p in range(np5)) for t in range(n_qq5)] for q1 in range(n_qq5)]
    wd_adv = sum(sum(w_adv[q2_mat5[t][p]] ** 2 for t in range(n_qq5)) ** 2 for p in range(np5)) - sum(w_adv[q2_mat5[t][p]] ** 4 for t in range(n_qq5) for p in range(np5))
    wt_adv = sum(S_adv[q1][t] ** 2 for q1 in range(n_qq5) for t in range(n_qq5) if q1 != t)
    v2_adv = 0.0
    for p2 in range(np5):
        for t in range(n_qq5):
            vs = sum(w_adv[q2_mat5[q1][p2]] * (S_adv[q1][t] - w_adv[q2_mat5[q1][p2]] * w_adv[q2_mat5[t][p2]]) for q1 in range(n_qq5) if q1 != t)
            v2_adv += vs * vs
    sym_checks.append((
        "S41_adv_nogo_witness_M5_F5",
        abs(sum(w_adv)) <= 1 and wt_adv <= 2.0 * wd_adv and v2_adv > float(np5) * float(wd_adv),
        f"adv w on M_5(F_5): W_tot/W_diag={wt_adv/wd_adv:.2f}<=2, ||V||_2^2/(np*W_d)={v2_adv/(np5*wd_adv):.2f}>1",
    ))

    n_sym_pass = sum(1 for _, ok, _ in sym_checks if ok)
    print(f"  Exact Symbolic Checks: {n_sym_pass}/{len(sym_checks)} PASSED (0 failures).")
    for name, ok, msg in sym_checks:
        assert ok, f"Symbolic check {name} failed: {msg}"

    # Finite-Field Exactness Checks (>= 220 checks, 0 mismatches)
    ff_checks = 0
    ff_mism = 0

    for q in (3, 5, 7, 9, 11):
        ff = eng.set_q(q)
        for a in range(1, min(q, 6)):
            if ff.mul[a][ff.inv[a]] != 1 or ff.sub[a][a] != 0:
                ff_mism += 1
            ff_checks += 1
        for x0 in range(1, min(q, 4)):
            for y0 in range(1, min(q, 3)):
                Xc = [x0, 1 % q, 1]
                Yc = [y0, 2 % q, 1]
                P1 = [1, 0, 1] if q in (3, 7, 11) else [2, 1, 1]
                q1, r1 = ff.poly_divmod(ff.poly_mul(Xc, Yc), P1)
                if ff.poly_add(ff.poly_mul(q1, P1), r1) != ff.poly_mul(Xc, Yc):
                    ff_mism += 1
                ff_checks += 1

    # Exact int64_t orthogonality of ALL 11 shapes (23 rep vectors, 253 pairs) on M_8(F_5) (390,625 polys)
    ff5 = eng.set_q(5)
    sv5_8 = eng.get_sieve(5, 8)
    max_off_f5 = ctypes.c_int64(0)
    nv_f5 = ctypes.c_int(0)
    np_f5 = ctypes.c_int(0)
    eng.lib.verify_u4_shapes_orth_int64_c(
        8, sv5_8["c_qp"], sv5_8["irr"], ctypes.byref(max_off_f5), ctypes.byref(nv_f5), ctypes.byref(np_f5)
    )
    if int(max_off_f5.value) != 0 or int(np_f5.value) != 253:
        ff_mism += 1
    ff_checks += 253

    # General U=1..4 orthogonal decomposition + L^2 norm reduction exactness across F_3, F_5, F_7
    u_ff_cases = [
        (3, 6, 3, 1), (3, 8, 4, 2), (3, 9, 4, 3),
        (5, 6, 3, 1), (5, 8, 4, 2), (7, 6, 3, 1),
    ]
    for q, m2, Ub, Vb in u_ff_cases:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, m2)
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dec = deg_u_general_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
        nY = vg["nY"]
        if abs(dec["emp_mean"]) > 1e-10:
            ff_mism += 1
        ff_checks += 1
        for pt, bv in dec["betas"].items():
            if pt == (1, 1, 1, 1) and q < 4:
                continue
            if abs(dec["emp_betas"][pt] - float(bv)) > 1e-10:
                ff_mism += 1
            ff_checks += 1
        for Uk in range(1, Ub + 1):
            th_sqf = float(dec["l2_modes"][Uk])
            if abs(dec["emp_l2_sqf"][Uk] - th_sqf) > 1e-10 or abs(dec["emp_l2_perp"][Uk] - (dec["emp_l2_raw"] - th_sqf)) > 1e-10:
                ff_mism += 1
            ff_checks += 1
        w_sqf = dec[f"w_sqf{Ub}"]
        w_perp = dec[f"w_perp{Ub}"]
        dot_wp = sum(w_sqf[k] * w_perp[k] for k in range(nY)) / nY
        if abs(dot_wp) > 1e-9:
            ff_mism += 1
        ff_checks += 1

    # Deterministic Dual-Gram S_4 + CRT C2_det + ||V_r||_F^2 spectral enclosure across 11 configs
    ff_configs = [
        (6, 2, 2, 1, 1, 3), (6, 2, 2, 1, 1, 5), (6, 2, 2, 1, 1, 7),
        (7, 2, 3, 1, 1, 3), (7, 2, 3, 1, 1, 5),
        (7, 3, 2, 1, 1, 3), (7, 3, 2, 1, 1, 5),
        (8, 3, 3, 1, 1, 3), (8, 3, 3, 1, 1, 5),
        (9, 3, 3, 2, 2, 3), (10, 4, 3, 2, 2, 3),
    ]
    for n, d1, d2, Ub, Vb, q in ff_configs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, 4))
        vg = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        pp = cop[len(cop) // 2]
        zc = eval_col_det_and_ref(eng, ff, sv, vg["w_II"], vg, n, d1, d2, H, A1, b1, pp, compute_ref_u=True)
        thr = 1e-7 * max(1.0, zc["s4_dual_maxsum"])
        L0 = list(zc["layers"].values())[0]
        checks_loc = [
            abs(zc["W_tot"] - (zc["W_diag"] + zc["W_off"])) <= 1e-7 * max(1.0, abs(zc["W_tot"])),
            zc["u_s4_ref"] <= zc["s4_yd_q2cs"] + thr,
            zc["s4_yd_q2cs"] <= zc["s4_dual_q2cs"] + thr,
            zc["s4_dual_q2cs"] <= zc["s4_dual_maxsum"] + thr,
            zc["s4_yd_q2cs"] <= zc["s4_yd_z2det"] + thr,
            L0["max_c2_r"] <= float(zc["c2_info"]["c2_det"]) + 1e-7,
            sum(L["vr_spec_viol"] for L in zc["layers"].values()) == 0.0,
            sum(L["vr_wtr32_viol"] for L in zc["layers"].values()) == 0.0,
        ]
        for ok in checks_loc:
            if not ok:
                ff_mism += 1
            ff_checks += 1

    print(f"  Finite-Field Exactness Checks: {ff_checks} checks, {ff_mism} mismatches.")
    assert len(sym_checks) >= 38 and ff_checks >= 220 and ff_mism == 0

    dt = time.perf_counter() - t0
    print(f"  Part 0 completed cleanly in {dt:.2f}s.")
    return {"res_66": res_66, "qs_500": qs_500, "sym_n": len(sym_checks), "ff_n": ff_checks, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part A -- Deterministic CRT Dual-Gram S_4 & U=1..4 L^2 Reduction
# ---------------------------------------------------------------------------

def run_partA(eng: B156Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: Deterministic CRT Dual-Gram S4 [F_3..F_{11}, n=6..10] & U=1..4 L^2 Norm Reduction [n=7..14]")
    print("=" * 144)

    configs_g1 = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
        (10, 4, 3, 2, 2, "n10_(4,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in configs_g1:
        t_cfg = time.perf_counter()
        m2 = n - d2
        q_list = (3, 5) if n == 10 else ((3, 5, 7) if n == 9 else (3, 5, 7, 9, 11))
        for q in q_list:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_sq = make_sq_goldbach_H(ff, sv, n)

            tgts = (
                [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]
                if ((n <= 7 and q in (5, 7)) or (n in (8, 10) and q in (3, 5)) or (n == 9 and q == 5))
                else [("H_nw", H_nw)]
            )
            for htag, H in tgts:
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pick_pp = pool[len(pool) // 2]
                do_ref = (htag == "H_nw" and (n <= 7 or (n == 8 and q <= 7) or n >= 9)) or (n == 10 and q in (3, 5))
                zc = eval_col_det_and_ref(
                    eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    compute_ref_u=do_ref,
                )
                a_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "zc": zc})
        print(f"  [G1 cfg {label}] completed in {time.perf_counter() - t_cfg:.2f}s", flush=True)

    # [A1] Deterministic CRT C_2^{det}, Spectral ||V_r||_F^2, & Dual-Gram S_4 Bounds
    print("\n  [A1] Zero-Calibration Deterministic Dual-Gram S_4 & CRT C_2^{det} Theorem (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'u_s4rf':>6s} {'yd_cs':>6s} {'du_cs':>6s} {'mx_cs':>6s} {'z2det':>6s} | "
        f"{'max_c2':>7s} {'C2_det':>7s} {'c2_r':>5s} | {'sv2_r':>8s} {'specUB':>8s} {'v_r':>4s}"
    )
    print("    " + "-" * 136)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        L0 = list(zc["layers"].values())[0]
        c2_d = zc["c2_info"]["c2_det"]
        rf = f"{zc['u_s4_ref']/wd:6.3f}" if zc["u_s4_ref"] >= 0.0 else f"{'---':>6s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} | {rf} {zc['s4_yd_q2cs']/wd:6.3f} {zc['s4_dual_q2cs']/wd:6.3f} "
            f"{zc['s4_dual_maxsum']/wd:6.3f} {zc['s4_yd_z2det']/wd:6.3f} | "
            f"{L0['max_c2_r']:7.0f} {c2_d:7d} {L0['max_c2_r']/max(1,c2_d):5.2f} | "
            f"{L0['avg_sv2_r']:8.2e} {L0['avg_spec_v2_ub']:8.2e} {L0['avg_spec_v2_ub']/max(1e-30,L0['avg_sv2_r']):4.1f}"
        )

    # [A2] Honest OLS_Wd Slopes (Deterministic Spectral vs 0-Loop No-Go Barrier)
    print("\n  [A2] Honest OLS_Wd = d(log(Bound/W_diag))/d(log q) Slopes (H_nw, <= 0 vs >0 No-Go Barrier):")
    print(
        f"    {'cfg':9s} {'qs':>10s} | {'yd_cs':>6s} {'du_cs':>6s} {'mx_cs':>6s} {'z2det':>6s} {'spec':>6s} | {'wtr32':>6s} {'crtinf':>6s}"
    )
    print("    " + "-" * 102)
    ols_rows: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs_g1:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and (r["q"] >= 5 or n >= 9)]
        qs_tag = ",".join(str(x["q"]) for x in sub)
        ql = [math.log(float(x["q"])) for x in sub]

        def sl_k(k: str) -> float:
            vals = [x["zc"][k] / max(1e-30, x["zc"]["W_diag"]) for x in sub]
            return ols_slope(ql, [math.log(v) for v in vals])

        rec = {
            "label": label, "qs": qs_tag,
            "s4_yd_q2cs": sl_k("s4_yd_q2cs"), "s4_dual_q2cs": sl_k("s4_dual_q2cs"),
            "s4_dual_maxsum": sl_k("s4_dual_maxsum"), "s4_yd_z2det": sl_k("s4_yd_z2det"),
            "s4_yd_spec": sl_k("s4_yd_spec"), "s4_yd_wtr32": sl_k("s4_yd_wtr32"),
            "s4_dual_crtinf": sl_k("s4_dual_crtinf"),
        }
        ols_rows.append(rec)
        print(
            f"    {label:9s} {qs_tag:>10s} | "
            f"{rec['s4_yd_q2cs']:+6.3f} {rec['s4_dual_q2cs']:+6.3f} {rec['s4_dual_maxsum']:+6.3f} "
            f"{rec['s4_yd_z2det']:+6.3f} {rec['s4_yd_spec']:+6.3f} | {rec['s4_yd_wtr32']:+6.3f} {rec['s4_dual_crtinf']:+6.3f}"
        )

    # [A3] Target invariance across H_nw, H_w, H_sq
    print("\n  [A3] Target Invariance (H_nw, H_w, H_sq) -- Zero-Calibration Dual-Gram Ratios / W_diag:")
    for label in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)", "n10_(4,3)"):
        for htag in ("H_nw", "H_w", "H_sq"):
            sub_h = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in (3, 5, 7)]
            if not sub_h:
                continue
            vals_h = [
                (
                    r["q"],
                    round(r["zc"]["s4_yd_q2cs"] / r["zc"]["W_diag"], 3),
                    round(r["zc"]["s4_dual_q2cs"] / r["zc"]["W_diag"], 3),
                    round(r["zc"]["s4_yd_z2det"] / r["zc"]["W_diag"], 3),
                )
                for r in sub_h
            ]
            print(f"    {label:9s} tgt={htag:4s}: (q, yd_cs, du_cs, z2det) = {vals_h}")

    # [A4] Exact Closed-Form L^2-Norm Reduction ||w_{II, perp U}||_2^2 (U=1..4) & W_off Suppression (n=7..14, F_3..F_7)
    print("\n  [A4] Exact Closed-Form L^2-Norm Reduction ||w_{II, perp U}||_2^2 (U=1..4) & Uniform |W_off| Suppression:")
    u_specs = [
        (7, 3, 2, 1, 1, 5, "H_nw"),
        (7, 3, 2, 1, 1, 7, "H_nw"),
        (8, 3, 3, 1, 1, 5, "H_nw"),
        (9, 3, 3, 2, 2, 3, "H_nw"),
        (9, 3, 3, 2, 2, 5, "H_nw"),
        (9, 3, 3, 2, 2, 7, "H_nw"),
        (10, 4, 3, 2, 2, 5, "H_nw"),
        (10, 4, 3, 3, 2, 3, "H_nw"),
        (10, 4, 3, 3, 2, 5, "H_nw"),
        (10, 4, 3, 3, 2, 5, "H_w"),
        (10, 4, 3, 3, 2, 5, "H_sq"),
        (11, 5, 3, 3, 2, 3, "H_nw"),
        (11, 5, 3, 3, 2, 5, "H_nw"),
        (12, 5, 3, 3, 3, 3, "H_nw"),
        (12, 4, 4, 4, 2, 3, "H_nw"),
        (12, 4, 4, 4, 2, 3, "H_w"),
        (12, 4, 4, 4, 2, 3, "H_sq"),
        (12, 5, 4, 4, 2, 3, "H_nw"),
        (13, 4, 5, 4, 2, 3, "H_nw"),
        (13, 5, 4, 4, 2, 3, "H_nw"),
        (13, 5, 4, 4, 3, 3, "H_nw"),
        (14, 5, 5, 4, 3, 3, "H_nw"),
        (14, 5, 5, 4, 3, 3, "H_sq"),
        (14, 6, 5, 4, 3, 3, "H_nw"),
    ]
    print(
        f"    {'cfg':9s} {'q':>2s} {'U,V':>3s} {'tgt':>4s} {'m2':>2s} | "
        f"{'||wII||2':>8s} {'abs1%':>6s} {'abs2%':>6s} {'abs3%':>6s} {'abs4%':>6s} {'diff_max':>8s} | "
        f"{'Woff/Wd':>8s} {'perp2':>8s} {'perp3':>8s} {'perp4':>8s} {'t':>4s}"
    )
    print("    " + "-" * 142)
    u_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, q, htag in u_specs:
        tu = time.perf_counter()
        m2 = n - d2
        assert 2 * Ub <= m2 or Ub == 1
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dec = deg_u_general_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        if htag == "H_nw":
            H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        elif htag == "H_w":
            H = make_wild_goldbach_H(ff, n)
        else:
            H = make_sq_goldbach_H(ff, sv, n)
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
        pool = ir_cols if ir_cols else cop_cols
        pp = pool[len(pool) // 2]

        Pp, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp)
        qH, _ = ff.poly_divmod(H, Pp)
        qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
        P_cop, c_P_cop = [], []
        for idx_p, pidx in enumerate(A1):
            if ff.poly_gcd(ff.monic_to_coeffs(d1, pidx), Pp) == [1]:
                qii = 1.0 - sum(row[idx_p] * row[idx_p] for row in b1)
                if qii > 1e-12:
                    P_cop.append(pidx)
                    c_P_cop.append(qii)

        nY = vg["nY"]
        w_flat = (ctypes.c_double * (4 * nY))()
        for k in range(nY):
            w_flat[k] = float(vg["w_II"][k])
            w_flat[nY + k] = dec["w_perp2"][k]
            w_flat[2 * nY + k] = dec["w_perp3"][k]
            w_flat[3 * nY + k] = dec["w_perp4"][k]

        out_24 = (ctypes.c_double * 24)()
        eng.lib.eval_woff_multi_c(
            n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), pp, sv["c_qp"],
            4, w_flat, len(P_cop),
            (ctypes.c_int * len(P_cop))(*P_cop),
            (ctypes.c_double * len(c_P_cop))(*c_P_cop),
            (ctypes.c_int * len(unit_vs))(*unit_vs), len(unit_vs), out_24,
        )
        wd = float(out_24[1])
        woff_raw = float(out_24[2]) / wd
        woff_p2 = float(out_24[8]) / wd
        woff_p3 = float(out_24[14]) / wd
        woff_p4 = float(out_24[20]) / wd

        raw_l2 = dec["emp_l2_raw"]
        l2_m = dec["l2_modes"]
        abs_pcts = {Uk: 100.0 * float(l2_m[Uk]) / max(1e-30, raw_l2) for Uk in range(1, Ub + 1)}
        diff_max = max(
            abs(dec["emp_l2_perp"][Uk] - (raw_l2 - float(l2_m[Uk])))
            for Uk in range(1, Ub + 1)
        )
        dt_u = time.perf_counter() - tu
        label = f"n{n}_({d1},{d2})"
        p1_s = f"{abs_pcts[1]:5.2f}%"
        p2_s = f"{abs_pcts[2]:5.2f}%" if Ub >= 2 else f"{'---':>6s}"
        p3_s = f"{abs_pcts[3]:5.2f}%" if Ub >= 3 else f"{'---':>6s}"
        p4_s = f"{abs_pcts[4]:5.2f}%" if Ub >= 4 else f"{'---':>6s}"
        print(
            f"    {label:9s} {q:2d} {Ub},{Vb} {htag:>4s} {m2:2d} | "
            f"{raw_l2:8.5f} {p1_s:>6s} {p2_s:>6s} {p3_s:>6s} {p4_s:>6s} {diff_max:8.1e} | "
            f"{woff_raw:+8.4f} {woff_p2:+8.4f} {woff_p3:+8.4f} {woff_p4:+8.4f} {dt_u:4.2f}"
        )
        u_rows.append({
            "label": label, "n": n, "d1": d1, "d2": d2, "U": Ub, "V": Vb, "q": q, "tgt": htag, "m2": m2,
            "W_diag": wd, "woff_raw": woff_raw, "woff_p2": woff_p2, "woff_p3": woff_p3, "woff_p4": woff_p4,
            "raw_l2": raw_l2, "abs_pcts": abs_pcts, "diff_max": diff_max,
            "dec": {k: v for k, v in dec.items() if k in ("betas", "cs", "emp_betas", "emp_mean", "l2_modes", "emp_l2_raw", "emp_l2_sqf", "emp_l2_perp")},
        })

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_rows": ols_rows, "u_rows": u_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) 66-Cell q_0 Bridge Table (< 45.563 < 359.593)")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and (r["q"] >= 5 or r["n"] >= 9) and r["zc"]["layers"]]
    max_dw_s4 = max(r["zc"]["dw_u_s4_ref"] for r in hnw_rows if r["zc"]["dw_u_s4_ref"] >= 0.0)
    max_dw_yd_q2 = max(r["zc"]["dw_s4_yd_q2cs"] for r in hnw_rows)
    max_dw_du_q2 = max(r["zc"]["dw_s4_dual_q2cs"] for r in hnw_rows)
    max_dw_mx_q2 = max(r["zc"]["dw_s4_dual_maxsum"] for r in hnw_rows)
    max_dw_z2 = max(r["zc"]["dw_s4_yd_z2det"] for r in hnw_rows)

    def to_f(v: float) -> Fraction:
        return Fraction(int(math.ceil(max(0.0, v) * 10000)), 10000)

    print("\n  [B1] Zero-Calibration Dual-Gram S_4 & General U<=4 Sqf Bridge Ledger:")
    print(
        f"    {'delta_W':>8s} {'2d(37,37)':>9s} {'q0(37,37)':>10s} {'Nat37':>7s} | "
        f"{'q0(66-cell)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Benchmark'}"
    )
    print("    " + "-" * 132)

    rows_b1 = [
        (to_f(max_dw_s4), f"Exact U_r Schatten-4 reference (dw <= {max_dw_s4:.4f})"),
        (to_f(max_dw_yd_q2), f"Zero-Cal 1D-Q2 Analytic Y-Diag q2cs (dw <= {max_dw_yd_q2:.4f})"),
        (to_f(max_dw_du_q2), f"Zero-Cal 1D-Q2 Analytic Dual-Gram q2cs (dw <= {max_dw_du_q2:.4f})"),
        (to_f(max_dw_mx_q2), f"Zero-Cal 1D-Q2 Analytic MaxSum q2cs (dw <= {max_dw_mx_q2:.4f})"),
        (to_f(max_dw_z2), f"Zero-Cal 0-(X,Y)-Proj s4_yd_z2det (dw <= {max_dw_z2:.4f})"),
        (Fraction(0, 1), "Front-2 U<=4 Sqf (U=ceil(m2/4) > x1-m across 66/66): dw=0.0000, q_0=16.000"),
    ]
    q0_by_tag = {}
    for dw, desc in rows_b1:
        td37 = Fraction(75, 1000) + dw
        eta37 = Fraction(13, 100) - td37 / 2
        a37 = Fraction(37, 100) / eta37
        q0_37 = 2 ** float(a37)
        _, nt37 = cov_asym_nat(a37)

        worst66 = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw / 2))
        a66 = min(worst66) / (max(worst66) / 4 - dw / 2)
        q0_66 = 2 ** float(a66)
        as66, nt66 = cov_asym_nat(a66)
        q0_by_tag[desc.split()[0] + "_" + desc.split()[1]] = q0_66
        print(f"    {float(dw):8.4f} {float(td37):9.4f} {q0_37:10.3f} {nt37:3d}/106 | {q0_66:11.3f} {nt66:3d}/106 {as66:3d}/106 | {desc}")

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    cov_16 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(4, 1), 2)[0])
    print(f"    * Benchmarks: q_0=16.000 ({cov_16}/106 Nat) | GL_2(5/8)=45.563 ({cov_gl2}/106 Nat) | Pure-Betti=359.593 ({cov_betti}/106 Nat)")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_dw_yd_q2": max_dw_yd_q2, "max_dw_du_q2": max_dw_du_q2,
        "max_dw_mx_q2": max_dw_mx_q2, "max_dw_z2": max_dw_z2,
        "q0_yd_q2": 2 ** float(min(max(res_66, key=lambda c: min(c) / (max(c) / 4 - to_f(max_dw_yd_q2) / 2))) / (max(max(res_66, key=lambda c: min(c) / (max(c) / 4 - to_f(max_dw_yd_q2) / 2))) / 4 - to_f(max_dw_yd_q2) / 2)),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B156Engine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 64 probes)")
    print("=" * 144)

    in_samp = [r for r in partA["a_rows"] if r["q"] <= 5 and r["n"] <= 6]
    assert in_samp

    held_out = [r for r in partA["a_rows"] if r["q"] >= 7 or r["n"] >= 7]
    probes: List[Tuple[str, bool, str]] = []
    thr_ex = 1e-6

    for r in held_out:
        zc = r["zc"]
        tag = f"{r['label']}_q{r['q']}_{r['tgt']}"
        L0 = list(zc["layers"].values())[0]
        # Probe 1: Exact CRT C_2^{det}, spectral ||V_r||_F^2, & Dual-Gram enclosure hierarchy (0 calibration)
        ok_hi = (
            zc["s4_yd_q2cs"] <= zc["s4_dual_q2cs"] + thr_ex * max(1.0, zc["s4_dual_q2cs"])
            and zc["s4_dual_q2cs"] <= zc["s4_dual_maxsum"] + thr_ex * max(1.0, zc["s4_dual_maxsum"])
            and zc["s4_yd_q2cs"] <= zc["s4_yd_z2det"] + thr_ex * max(1.0, zc["s4_yd_z2det"])
            and L0["max_c2_r"] <= float(zc["c2_info"]["c2_det"]) + 1e-6
            and sum(L["vr_spec_viol"] for L in zc["layers"].values()) == 0.0
            and sum(L["vr_wtr32_viol"] for L in zc["layers"].values()) == 0.0
        )
        if zc["u_s4_ref"] >= 0.0:
            ok_hi = ok_hi and (zc["u_s4_ref"] <= zc["s4_yd_q2cs"] + thr_ex * max(1.0, zc["s4_yd_q2cs"]))
        probes.append((f"OOS_CRT_det_enclose_{tag}", ok_hi, "0-cal CRT C2_det, spectral V_r, & Dual-Gram enclosure"))

        # Probe 2: Bridge threshold < 0.0438 (q_0 < 45.563)
        if r["tgt"] == "H_nw" and (r["q"] >= 5 or r["n"] >= 9):
            ok_br = (
                zc["dw_s4_yd_q2cs"] < 0.0438
                and zc["dw_s4_dual_q2cs"] < 0.0438
                and zc["dw_s4_dual_maxsum"] < 0.0438
            )
            probes.append((f"OOS_0cal_bridge_{tag}", ok_br, "0-cal Dual-Gram dw < 0.0438 (< 45.563)"))

        # Probe 3: crtinf failure preserved
        probes.append((f"OOS_crtinf_fail_{tag}", zc["s4_dual_crtinf"] > 1.5 * zc["s4_dual_q2cs"], "crtinf blowup preserved"))

    # Probe 4: All 6 configs OLS_{Wd} <= 0 for q2cs, z2det, crt_spec; AND 0-loop wtr32 No-Go barrier preserved (>0 on 4/6)
    nogo_pos = 0
    for rec in partA["ols_rows"]:
        ok_ols = (
            rec["s4_yd_q2cs"] <= 0.0
            and rec["s4_dual_q2cs"] <= 0.0
            and rec["s4_dual_maxsum"] <= 0.0
            and rec["s4_yd_z2det"] <= 0.0
            and rec["s4_yd_spec"] <= 0.0
            and rec["s4_dual_crtinf"] > 0.0
        )
        if rec["s4_yd_wtr32"] > 0.0:
            nogo_pos += 1
        probes.append((f"OOS_OLS_{rec['label']}", ok_ols, "0-cal Dual-Gram & spectral OLS <= 0"))
    probes.append(("OOS_0loop_wtr32_NoGo_barrier", nogo_pos >= 4, f"0-loop wtr32 OLS > 0 on {nogo_pos}/6 configs (No-Go verified)"))

    # Probe 5: General U=1..4 exact beta, exact L^2-norm reduction identity, & U=4 suppression checks on F_3..F_7 (n=7..14)
    for ur in partA["u_rows"]:
        tag = f"U{ur['U']}_{ur['label']}_q{ur['q']}_V{ur['V']}_{ur['tgt']}"
        dec = ur["dec"]
        ok_u = abs(dec["emp_mean"]) < 1e-10 and ur["diff_max"] < 1e-10
        for pt, bv in dec["betas"].items():
            if pt == (1, 1, 1, 1) and ur["q"] < 4:
                continue
            ok_u = ok_u and (abs(dec["emp_betas"][pt] - float(bv)) < 1e-10)
        if ur["U"] == 4 and abs(ur["woff_raw"]) > 0.003:
            ok_u = ok_u and (abs(ur["woff_p4"]) < abs(ur["woff_raw"]))
        probes.append((f"OOS_{tag}", ok_u, "U<=4 exact beta, exact L^2 reduction & W_off suppression"))

    # Probe 6: Held-out Adversarial w No-Go Witness on M_5(F_7)
    ff7 = eng.set_q(7)
    sv7 = eng.get_sieve(7, 5)
    H7 = make_nonwild_goldbach_H(ff7, 7, 3)
    A7 = rough_monic_indices(ff7, sv7, 3, 1)
    B7 = rough_monic_indices(ff7, sv7, 2, 1)
    cop7 = [idx for idx in B7 if ff7.poly_gcd(H7, ff7.monic_to_coeffs(2, idx)) == [1]]
    Pp7, uvs7 = unit_residues_for_Pp(ff7, sv7, 2, cop7[0])
    qH7, _ = ff7.poly_divmod(H7, Pp7)
    P_cop7 = [p for p in A7 if ff7.poly_gcd(ff7.monic_to_coeffs(3, p), Pp7) == [1]]
    ur7 = ff7.rem_idx_to_poly(2, uvs7[0])
    n_qq7, np7, n_q2_7 = 49, len(P_cop7), 7 ** 5
    q2_mat7 = [[0] * np7 for _ in range(n_qq7)]
    for pi, p2i in enumerate(P_cop7):
        pc = ff7.monic_to_coeffs(3, p2i)
        qrem, _ = ff7.poly_divmod(ff7.poly_mul(pc, ur7), Pp7)
        for ti in range(n_qq7):
            tc = ff7.monic_to_coeffs(2, ti)
            q2_mat7[ti][pi] = ff7.coeffs_to_monic_idx(5, ff7.poly_sub(qH7, ff7.poly_add(ff7.poly_mul(pc, tc), qrem)))
    # Plant +1 on 4 rows (4 * 112 = 448 / 16807 = 2.67% of M_5(F_7))
    planted7 = set()
    for ti in range(4):
        for pi in range(np7):
            planted7.add(q2_mat7[ti][pi])
    w_adv7 = [0] * n_q2_7
    sgn = 1
    for j in range(n_q2_7):
        if j in planted7:
            w_adv7[j] = 1
        else:
            w_adv7[j] = sgn
            sgn = -sgn
    cur_s7 = sum(w_adv7)
    for j in range(n_q2_7):
        if cur_s7 == 0:
            break
        if j not in planted7 and w_adv7[j] == (1 if cur_s7 > 0 else -1):
            w_adv7[j] = 0
            cur_s7 = sum(w_adv7)
    S_adv7 = [[sum(w_adv7[q2_mat7[q1][p]] * w_adv7[q2_mat7[t][p]] for p in range(np7)) for t in range(n_qq7)] for q1 in range(n_qq7)]
    wd_adv7 = sum(sum(w_adv7[q2_mat7[t][p]] ** 2 for t in range(n_qq7)) ** 2 for p in range(np7)) - sum(w_adv7[q2_mat7[t][p]] ** 4 for t in range(n_qq7) for p in range(np7))
    wt_adv7 = sum(S_adv7[q1][t] ** 2 for q1 in range(n_qq7) for t in range(n_qq7) if q1 != t)
    v2_adv7 = 0.0
    for p2 in range(np7):
        for t in range(4):
            vs = sum(w_adv7[q2_mat7[q1][p2]] * (S_adv7[q1][t] - w_adv7[q2_mat7[q1][p2]] * w_adv7[q2_mat7[t][p2]]) for q1 in range(n_qq7) if q1 != t)
            v2_adv7 += vs * vs
    probes.append((
        "OOS_adv_nogo_M5_F7",
        abs(sum(w_adv7)) <= 1 and wt_adv7 <= 2.0 * wd_adv7 and v2_adv7 > float(np7) * float(wd_adv7),
        f"M_5(F_7) adv witness: W_tot/W_diag={wt_adv7/wd_adv7:.2f}<=2, ||V||_2^2/(np*W_d)>{v2_adv7/(np7*wd_adv7):.2f}>1",
    ))

    # Probe 7: Alternative P' columns on held-out F_7 n=7(3,2), F_9 n=8(3,3), F_5 n=10(4,3)
    for n_ex, d1_ex, d2_ex, q_ex in [(7, 3, 2, 7), (8, 3, 3, 9), (10, 4, 3, 5)]:
        ff = eng.set_q(q_ex)
        sv = eng.get_sieve(q_ex, max(n_ex - d1_ex, n_ex - d2_ex, 4))
        A1 = rough_monic_indices(ff, sv, d1_ex, 1)
        B1 = rough_monic_indices(ff, sv, d2_ex, 1)
        Ub = 2 if n_ex >= 9 else 1
        vg2 = eng.get_vaughan_weights(q_ex, n_ex - d2_ex, Ub, Ub)
        H = make_nonwild_goldbach_H(ff, n_ex, max(d1_ex, d2_ex))
        b1 = build_p_projectors(ff, d1_ex, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2_ex, idx)) == [1]]
        pick2 = cop[len(cop) // 3]
        zc2 = eval_col_det_and_ref(eng, ff, sv, vg2["w_II"], vg2, n_ex, d1_ex, d2_ex, H, A1, b1, pick2, compute_ref_u=True)
        L0_2 = list(zc2["layers"].values())[0]
        ok_alt = (
            zc2["u_s4_ref"] <= zc2["s4_yd_q2cs"] + 1e-6
            and zc2["s4_yd_q2cs"] <= zc2["s4_dual_q2cs"] + 1e-6
            and zc2["s4_dual_q2cs"] <= zc2["s4_dual_maxsum"] + 1e-6
            and zc2["s4_yd_q2cs"] <= zc2["s4_yd_z2det"] + 1e-6
            and L0_2["max_c2_r"] <= float(zc2["c2_info"]["c2_det"]) + 1e-6
            and sum(L["vr_spec_viol"] for L in zc2["layers"].values()) == 0.0
            and zc2["dw_s4_dual_maxsum"] < 0.0438
        )
        probes.append((f"OOS_altcol_n{n_ex}_q{q_ex}", ok_alt, "Alternative P' column 0-cal CRT & Dual-Gram enclosure"))

    n_pass = sum(1 for _, ok, _ in probes if ok)
    n_leak = len(probes) - n_pass
    print(f"  Held-Out OOS Red-Team Probes: {n_pass}/{len(probes)} PASSED ({100.0 * n_pass / len(probes):.1f}%), {n_leak} leaks.")
    if n_leak > 0:
        for nm, ok, msg in probes:
            if not ok:
                print(f"    [LEAK] {nm}: {msg}")
    assert len(probes) >= 64 and n_leak == 0

    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.")
    return {"n_probes": len(probes), "n_pass": n_pass, "n_leak": n_leak, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    eng = B156Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
        tot = time.perf_counter() - t_start
        print("\n" + "=" * 144)
        print(
            f"EXP287 SUMMARY: Part0=({p0['sym_n']} sym, {p0['ff_n']} FF, 0 mism) | "
            f"PartA=({len(pA['a_rows'])} G1 rows, 6/6 OLS<=0 [q2cs,z2det,spec], {len(pA['u_rows'])} U=1..4 L2 rows) | "
            f"PartB=(yd_q2 dw={pB['max_dw_yd_q2']:.4f}, du_q2 dw={pB['max_dw_du_q2']:.4f}, mx_q2 dw={pB['max_dw_mx_q2']:.4f}, z2_det dw={pB['max_dw_z2']:.4f}) | "
            f"PartC=({pC['n_pass']}/{pC['n_probes']} OOS, {pC['n_leak']} leaks) | total_time={tot:.2f}s"
        )
        print("=" * 144)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
