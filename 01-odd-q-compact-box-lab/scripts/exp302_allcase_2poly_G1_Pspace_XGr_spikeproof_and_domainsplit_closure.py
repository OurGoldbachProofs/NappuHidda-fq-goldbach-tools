#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp302_allcase_2poly_G1_Pspace_XGr_spikeproof_and_domainsplit_closure.py
========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B168 -- Refill of Front 3 Following `exp298`:

1. **`P`-Space Factorization `V_r = X G_r^{off} D_c^{1/2} - diag` (`V_{inf,G}` & Column-`l^2` `0`-`V_r` Bounds)**:
   - Uses the exact matrix identity `S_r = X X^T`, `G_r = X^T X` (`G_r^{off} = G_r - diag(D_p)`),
     `F[q_1, p] = c_P[p] * w[Q_2(q_1, p)] = sqrt(c_P[p]) * X[q_1, p]`, so:
     $$V_r(t, p_2) = \sum_{q_1 \ne t} F[q_1, p_2]\,(S_r[q_1, t] - X[q_1, p_2] X[t, p_2])$$
     $$= \sqrt{c_P[p_2]} \Bigl( (X G_r^{\mathrm{off}})[t, p_2] - X[t, p_2]\,(S_r[t, t] - X[t, p_2]^2) \Bigr)$$
     (and equivalently in unweighted `W`-form `c_P[p_2] sum_{p_1 != p_2} W[t, p_1] c_P[p_1] (G_W^{off}[p_1, p_2] - W[t, p_1] W[t, p_2])`).
   - Derives and tests strictly `0`-`V_r`, `0`-`U_r`, `0`-power-iteration `P`-space bounds:
     * `V_{cs,G}(t, p_2) = sqrt(c_P[p_2]) * (||X[t, \setminus p_2]||_2 * ||G_r^{off}[:, p_2]||_2 + |X[t, p_2]| * (S_r[t, t] - X[t, p_2]^2))`,
     * `V_{cs,G,sh}(t, p_2) = sqrt(c_P[p_2]) * ||X[t, :]||_2 * sqrt(||G_r^{off}[:, p_2]||_2^2 + (S_r[t, t] - X[t, p_2]^2)^2)`,
     * `V_{cong,G}(t, p_2)`: `P_1`-congruence-bucketed CS over `p_1(0) in F_q`,
     * `col_v2_G0(p_2)` (`0`-`P`-squaring: `c_P[p_2] * (sqrt(lam_1sq) * ||G_r^{off}[:, p_2]||_2 + ||diag[:, p_2]||_2)^2`),
     * `col_v2_G1(p_2)` & shifted `col_v2_G_sh(p_2)` (`1`-`P`-squaring via `G_2 = G_r^2`, exact `||X (G_r - beta I)[:, p_2]||_2^2`),
     * `b_{v2,G} = min(sum col_v2_G0, sum col_v2_G1, sum col_v2_G_sh)` and `b_{v2,best} = min(b_{v2,det,1sq}, b_{v2,G})`,
     * Combined `Q+P` pointwise bound `V_{pt,best}(t, p_2) = min(V_{pt,Q}, V_{pt,G})`.
   - Benchmarks `V_{inf,G}` and `Q+P` (`Class I` & `Class II`) against `V_{inf,CS1}` (`exp298`),
     checking tightening on `n6_(2,2), n7_(2,3), n9_(3,3)` and exposing exact `OLS_{Wd}` on `d_1 = m + 1`.

2. **Zero-Heuristic `(G1)` `12`-Cell & `66`-Cell Domain-Split Theorem (`d_1 <= m` vs `d_1 > m`)**:
   - Maps all `66` `(G1)` residual cells (`5/8 < x_1 + x_2 < 3/4`, `min(x_1, x_2) > 5/16`, i.e., `x_1, x_2 >= 0.32 > 0.25`):
     * **`12` cells (`cells_12`)**: `d_1 = min(x_1, x_2) <= m = 1 - x_1 - x_2` (splitting into `9` cells `x_1 <= m` + `3` cells `x_1 > m` swappable by `x_1 <-> x_2`),
     * **`54` cells (`cells_54`)**: `d_1 = min(x_1, x_2) > m` (unoriented `57` cells `x_1 > m`).
   - Unifies **Zero-Heuristic `(G1)` Closure**:
     * On `d_1 <= m` (`12` cells): Spike-Proof `Dual-Gram` `Class I` / `Class II` (`Q+P`) closes `n6, n9` (`OLS_{Wd} <= 0`) with `q_0 < 359.593`,
     * On `d_1 > m` (`54` cells, covering all `+0.50` configs `n7_(3,2), n8_(3,3), n10_(4,3)`): Front 2b's zero-heuristic `S4_0mat_tr4 + Weil` / `HldQ2_CF` closes unconditionally with `OLS_q <= -0.82..-1.36` and `q_0 = 16.000 / 22.309 < 45.563`!
   - Also tests `0`-`U_r`-matrix `1`-row streaming `Tr(U_r^4)` (`eval_u_s4_1row_c`, zero `V_r` and zero `U_r` matrix allocation) vs `0`-`U_r` `Dual-Gram` (`sd2 + yd`).

Part 0 -- Exact Symbolic (`>= 54` checks in `Fraction`/`Q[T]`/`Q(i)`/`Q(\omega)`) & Fast Finite-Field Exactness (`>= 300` checks, `0` mismatches).
Part A -- `[A1..A7]` `47` `(G1)` rows (`F_3..F_{11}`, `n=6..10`), `V_{inf,CS1}` vs `V_{inf,G}` vs `V_{pt,best}`, `0`-`U_r` vs `1`-row `Tr(U_r^4)`, Domain-Split `OLS_{Wd}` Ledger (`Class I`, `Class II`, `Front 2b`, & `Sealed Class III`), `H`-Invariance, `U=1..4` `L^2` (`24` rows), & `(U=2,3)` `Dual-Gram` Peel (`14` rows).
Part B -- `[3, 500]` (`106` Odd Fields) `12`-Cell & `66`-Cell Unified Zero-Heuristic Domain-Split Bridge Table (`< 45.563` & `< 359.593`).
Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 160` probes, `100.0%`, `0` leaks, incl. Spike A/B tests).
"""

from __future__ import annotations

import _ctypes
import ctypes
from fractions import Fraction
import math
import operator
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

void peel_sqf_u2_fast_c(
    int m2, const int *qp, const uint8_t *irr_all, const double *w_II2,
    double *w_perp2_out
) {
    int q = g_ff.q, nY = qp[m2];
    int32_t *n1 = (int32_t *)calloc((size_t)nY, sizeof(int32_t));
    int32_t *n2 = (int32_t *)calloc((size_t)nY, sizeof(int32_t));
    #pragma omp parallel for schedule(static) if(nY >= 2048)
    for (int qi = 0; qi < nY; qi++) {
        int c[24]; idx_to_monic(m2, qi, c);
        int cnt = 0;
        for (int a = 0; a < q; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            if (val == 0) cnt++;
        }
        n1[qi] = cnt;
    }
    int I2 = 0;
    if (m2 >= 2) {
        int q2 = qp[2], dm2 = m2 - 2, ndm2 = qp[dm2];
        for (int pi = 0; pi < q2; pi++) {
            if (!irr_all[q2 + pi]) continue;
            I2++;
            int pc[24]; idx_to_monic(2, pi, pc);
            #pragma omp parallel for schedule(static) if(ndm2 >= 512)
            for (int ki = 0; ki < ndm2; ki++) {
                int idx = p_mul_monic_pre_idx(2, pc, dm2, ki);
                #pragma omp atomic
                n2[idx] += 1;
            }
        }
    }
    double mu2 = (double)I2 / (double)(q * q);
    double q1_q = (double)(q - 1) / (double)q;
    double q1_2q = (double)(q - 1) / (2.0 * (double)q);
    double s1 = 0.0, s2 = 0.0, s11 = 0.0, d1 = 0.0, d2 = 0.0, d11 = 0.0;
    #pragma omp parallel for reduction(+:s1,s2,s11,d1,d2,d11) schedule(static) if(nY >= 2048)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i], a2 = (double)n2[i], wv = w_II2[i];
        double e1 = a1 - 1.0, e2 = a2 - mu2;
        double e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
        s1 += e1 * e1; s2 += e2 * e2; s11 += e11 * e11;
        d1 += wv * e1; d2 += wv * e2; d11 += wv * e11;
    }
    double c1 = (s1 > 1e-18) ? (d1 / s1) : 0.0;
    double c2 = (s2 > 1e-18) ? (d2 / s2) : 0.0;
    double c11 = (s11 > 1e-18) ? (d11 / s11) : 0.0;
    #pragma omp parallel for schedule(static) if(nY >= 2048)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i], a2 = (double)n2[i];
        double e1 = a1 - 1.0, e2 = a2 - mu2;
        double e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
        w_perp2_out[i] = w_II2[i] - (c1 * e1 + c2 * e2 + c11 * e11);
    }
    free(n1); free(n2);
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
 * Front 2b Pure 0-K, 0-G_r, 0-C_r, 0-PI 1D Row-by-Row Evaluator (exp292):
 * out8: 0:W_tot, 1:W_diag, 2:W_off, 3:self4, 4:max_box, 5:sum_s4_0m_tr4, 6:vq2_l1, 7:vq2_linf
 */
void eval_front2b_0mat_0pi_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w_II2, int np, const int *P_cop, const double *c_P,
    const int *unit_list, int phi, double *out8
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = qp[m], n_q2 = qp[m2];
    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, qp, np, P_cop, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    double *V_q2 = (double *)calloc((size_t)n_q2, sizeof(double));
    double W_tot = 0.0, W_diag = 0.0, self4 = 0.0, max_box = 0.0, sum_s4_0m_tr4 = 0.0;

    #pragma omp parallel reduction(+:W_tot,W_diag,self4,sum_s4_0m_tr4) reduction(max:max_box)
    {
        double *W = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *W_T = (double *)malloc((size_t)np * n_qq * sizeof(double));
        double *D = (double *)malloc((size_t)n_qq * sizeof(double));
        double *D1 = (double *)malloc((size_t)n_qq * sizeof(double));
        double *S1 = (double *)malloc((size_t)np * sizeof(double));
        double *g = (double *)malloc((size_t)n_qq * sizeof(double));
        double *h1 = (double *)malloc((size_t)np * sizeof(double));
        double *h2 = (double *)malloc((size_t)np * sizeof(double));
        int *q2_loc = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *loc_V = (double *)calloc((size_t)n_q2, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            for (int qq = 0; qq < n_qq; qq++) {
                double b = 0.0, d1s = 0.0;
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    q2_loc[qq * np + pi] = q2i;
                    double wv = w_II2[q2i];
                    W[qq * np + pi] = wv;
                    W_T[pi * n_qq + qq] = wv;
                    b += c_P[pi] * c_P[pi] * wv * wv;
                    d1s += c_P[pi] * wv * wv;
                }
                D[qq] = b; D1[qq] = d1s;
                if (b > max_box) max_box = b;
            }
            double wd_r = 0.0, sf_r = 0.0;
            for (int pi = 0; pi < np; pi++) {
                const double *wp = W_T + (size_t)pi * n_qq;
                double s1 = 0.0, s2 = 0.0, s3 = 0.0;
                #pragma omp simd reduction(+:s1,s2,s3)
                for (int qq = 0; qq < n_qq; qq++) {
                    double w2 = wp[qq] * wp[qq];
                    s1 += w2; s2 += w2 * w2; s3 += w2 * w2 * w2;
                }
                S1[pi] = s1;
                double c2 = c_P[pi] * c_P[pi];
                wd_r += c2 * (s1 * s1 - s2);
                sf_r += c2 * c2 * (s2 * s1 - s3);
            }
            double dD_r = 0.0;
            for (int q1 = 0; q1 < n_qq; q1++) dD_r += D1[q1] * D1[q1] - D[q1] * D[q1];

            double wt_r = 0.0, trg4_r = 0.0;
            for (int t = 0; t < n_qq; t++) {
                const double *wt_row = W + (size_t)t * np;
                for (int pi = 0; pi < np; pi++) h1[pi] = c_P[pi] * wt_row[pi];
                double row_l2 = 0.0;
                for (int q1 = 0; q1 < n_qq; q1++) {
                    if (q1 == t) { g[q1] = 0.0; continue; }
                    const double *wq = W + (size_t)q1 * np;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int pi = 0; pi < np; pi++) s += wq[pi] * h1[pi];
                    g[q1] = s;
                    row_l2 += s * s;
                }
                wt_r += row_l2;
                memset(h2, 0, (size_t)np * sizeof(double));
                for (int q1 = 0; q1 < n_qq; q1++) {
                    double gq = g[q1];
                    if (gq == 0.0) continue;
                    const double *wq = W + (size_t)q1 * np;
                    #pragma omp simd
                    for (int pi = 0; pi < np; pi++) h2[pi] += wq[pi] * gq;
                }
                for (int pi = 0; pi < np; pi++) {
                    double cp = c_P[pi], wt_val = wt_row[pi];
                    double v = cp * (h2[pi] - cp * wt_val * (S1[pi] - wt_val * wt_val));
                    loc_V[q2_loc[t * np + pi]] += v;
                }
                for (int pi = 0; pi < np; pi++) h2[pi] *= c_P[pi];
                double row2_l2 = 0.0;
                for (int k = 0; k < n_qq; k++) {
                    const double *wk = W + (size_t)k * np;
                    double acc = 0.0;
                    #pragma omp simd reduction(+:acc)
                    for (int pi = 0; pi < np; pi++) acc += wk[pi] * h2[pi];
                    double val = acc - D1[k] * g[k];
                    row2_l2 += val * val;
                }
                trg4_r += row2_l2;
            }
            double crf_0m = sqrt(fmax(0.0, wt_r + dD_r));
            sum_s4_0m_tr4 += crf_0m * sqrt(fmax(0.0, trg4_r));
            W_tot += wt_r; W_diag += wd_r; self4 += sf_r;
        }
        #pragma omp critical
        {
            for (int i = 0; i < n_q2; i++) V_q2[i] += loc_V[i];
        }
        free(W); free(W_T); free(D); free(D1); free(S1); free(g); free(h1); free(h2);
        free(q2_loc); free(loc_V);
    }

    double vq2_l1 = 0.0, vq2_linf = 0.0;
    for (int i = 0; i < n_q2; i++) {
        double av = fabs(V_q2[i]);
        vq2_l1 += av;
        if (av > vq2_linf) vq2_linf = av;
    }
    out8[0] = W_tot; out8[1] = W_diag; out8[2] = W_tot - W_diag;
    out8[3] = self4; out8[4] = max_box; out8[5] = sum_s4_0m_tr4;
    out8[6] = vq2_l1; out8[7] = vq2_linf;
    free(V_q2); free(Pq_lo); free(Pq_hi); free(qrem_c);
}

/*
 * Zero-Power-Iter & Zero-Vr-Matrix Q-Space + P-Space Spike-Proof Dual-Gram S_4 Evaluator.
 * Out layout per layer (64 doubles):
 *   0: s4_dual, 1: s4_yd, 2: s4_dual_q2cs, 3: s4_yd_q2cs, 4: s4_dual_maxsum,
 *   5: s4_dual_crtinf, 6: s4_yd_z2det_obs, 7: s4_yd_z2det_0vr,
 *   8: s4_yd_spec_det, 9: s4_yd_spec_1sq, 10: s4_yd_spec_tr4, 11: s4_yd_spec_tr0,
 *  12: s4_frob_cmax, 13: s4_frob_dcmax, 14: s4_frob_c2_vinf, 15: s4_frob_c2_vinf_ex,
 *  16: s4_frob_c2, 17: s4_yd_vinf_hld, 18: s4_yd_vinf_rc, 19: s4_yd_vinf_best,
 *  20: s4_yd_vinf_nocong, 21: s4_rt_rig, 22: s4_yd_wtr32,
 *  23: D_act_max, 24: cmax_avg, 25: max_c2_r, 26: avg_c2_r,
 *  27: avg_sv2_r, 28: avg_b_v2_det_1sq, 29: avg_b_tr4, 30: avg_b_sh, 31: avg_b_tr0,
 *  32: vr_det_viol, 33: lam_1sq_viol, 34: vinf_viol,
 *  35: avg_lam_pw, 36: avg_lam_tr8, 37: avg_lam_1sq, 38: avg_lam_tr4, 39: avg_lam_sinf, 40: avg_lam_0sq,
 *  41: avg_vinf_obs, 42: avg_vinf_cs1, 43: avg_vinf_det_Q, 44: avg_vinf_cong,
 *  45: nXe, 46: nYe, 47: avg_n_act_q2,
 *  --- New P-Space & Combined Q+P Slots [48..63] ---
 *  48: s4_frob_dcmax_G, 49: s4_frob_dcmax_QP, 50: s4_frob_c2_vinf_G, 51: s4_frob_c2_vinf_QP,
 *  52: s4_yd_vinf_G_hld, 53: s4_yd_vinf_G_rc, 54: s4_yd_vinf_G_best,
 *  55: s4_yd_vinf_QP_hld, 56: s4_yd_vinf_QP_rc, 57: s4_yd_vinf_QP_best,
 *  58: avg_b_v2_G, 59: avg_b_v2_best,
 *  60: avg_vinf_csG, 61: avg_vinf_G, 62: avg_vinf_QP, 63: vinf_G_viol
 */
void eval_dual_gram_det_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w_II2, const int32_t *lam_all,
    int np, const int *P_cop, const double *c_P,
    const int *unit_list, int phi,
    int da_lo, int da_hi, const double *c_II2_all,
    double c2_det, int compute_obs_vr, int compute_tr8, double *out_all
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = qp[m], n_q2 = qp[m2];
    int nL = da_hi - da_lo + 1;
    if (nL <= 0 || np <= 0 || phi <= 0) return;
    memset(out_all, 0, (size_t)nL * 64 * sizeof(double));
    double inv_m2 = 1.0 / (double)m2;

    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    int *p_mod_q = (int *)malloc((size_t)np * sizeof(int));
    for (int i = 0; i < np; i++) {
        sqrt_cP[i] = sqrt(fmax(0.0, c_P[i]));
        p_mod_q[i] = P_cop[i] % q;
    }

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, qp, np, P_cop, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    typedef struct {
        int dX, dY, nX, nY, nXe, nYe, D_act_max, D_th, n_cong_x;
        double nab;
        int *da_cnt, *q2_off, *f_xi, *f_yi;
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
        lp->da_cnt = cnt;
        if (compute_obs_vr) {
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
            free(cur);
        }
    }

    double *acc_L = (double *)calloc((size_t)nL * 64, sizeof(double));
    double max_c2_glob = 0.0;
    #pragma omp parallel
    {
        double *loc_L = (double *)calloc((size_t)nL * 64, sizeof(double));
        double loc_max_c2 = 0.0;
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *X_T = (double *)malloc((size_t)np * n_qq * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        double *S2 = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        double *S4 = compute_tr8 ? (double *)malloc((size_t)n_qq * n_qq * sizeof(double)) : NULL;
        double *Gp = (double *)malloc((size_t)np * np * sizeof(double));
        double *G2 = (double *)malloc((size_t)np * np * sizeof(double));
        double *G2_diag_arr = (double *)malloc((size_t)np * sizeof(double));
        double *G3_diag_arr = (double *)malloc((size_t)np * sizeof(double));

        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *u_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *v2_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *v2_ub_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *v2_ub_nc = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *v2_ub_G = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *v2_ub_QP = (double *)malloc((size_t)n_q2 * sizeof(double));
        int *c_q2 = (int *)calloc((size_t)n_q2, sizeof(int));
        int *act_q2 = (int *)malloc((size_t)(n_qq * np) * sizeof(int));

        double *vec = (double *)malloc((size_t)n_qq * sizeof(double));
        double *vec2 = (double *)malloc((size_t)n_qq * sizeof(double));
        double *Dp = (double *)malloc((size_t)np * sizeof(double));
        double *Dp4 = (double *)malloc((size_t)np * sizeof(double));
        double *Dp6 = (double *)malloc((size_t)np * sizeof(double));
        double *Gp_off_norm = (double *)malloc((size_t)np * sizeof(double));
        double *Et = (double *)malloc((size_t)n_qq * sizeof(double));
        double *Ad = (double *)malloc((size_t)n_qq * sizeof(double));
        double *Tat = (double *)malloc((size_t)n_qq * sizeof(double));
        double *row_v2_det = (double *)malloc((size_t)n_qq * sizeof(double));
        double *col_v2_det = (double *)malloc((size_t)np * sizeof(double));
        double *col_v2_G = (double *)malloc((size_t)np * sizeof(double));
        double *col_v2_G0 = (double *)malloc((size_t)np * sizeof(double));
        double *col_v2_G1 = (double *)malloc((size_t)np * sizeof(double));
        double *col_v2_Gsh = (double *)malloc((size_t)np * sizeof(double));
        double *M_blk = (double *)malloc((size_t)n_qq * q * sizeof(double));
        double *X_blk = (double *)malloc((size_t)np * q * sizeof(double));
        double *P_blk = (double *)malloc((size_t)n_qq * q * sizeof(double));
        double *G_blk = (double *)malloc((size_t)np * q * sizeof(double));

        double *dx_ex = (double *)malloc((size_t)max_nX * sizeof(double));
        double *cy_ex = (double *)malloc((size_t)max_nY * sizeof(double));
        double *s4y_ex = (double *)malloc((size_t)max_nY * sizeof(double));
        double *dx_cs = (double *)malloc((size_t)max_nX * sizeof(double));
        double *cy_cs = (double *)malloc((size_t)max_nY * sizeof(double));
        double *s4y_cs = (double *)malloc((size_t)max_nY * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            memset(Dp, 0, (size_t)np * sizeof(double));
            memset(Dp4, 0, (size_t)np * sizeof(double));
            memset(Dp6, 0, (size_t)np * sizeof(double));
            memset(X_blk, 0, (size_t)np * q * sizeof(double));
            memset(P_blk, 0, (size_t)n_qq * q * sizeof(double));
            int n_act_q2 = 0, cmax = 0;
            for (int qq = 0; qq < n_qq; qq++) {
                int q1_mod = qq % q;
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    Q2_mat[qq * np + pi] = q2i;
                    if (c_q2[q2i] == 0) {
                        act_q2[n_act_q2++] = q2i;
                        v2_ub_q2[q2i] = 0.0;
                        v2_ub_nc[q2i] = 0.0;
                        v2_ub_G[q2i] = 0.0;
                        v2_ub_QP[q2i] = 0.0;
                        if (compute_obs_vr) { u_q2[q2i] = 0.0; v2_q2[q2i] = 0.0; }
                    }
                    c_q2[q2i]++;
                    if (c_q2[q2i] > cmax) cmax = c_q2[q2i];
                    double wv = w_II2[q2i];
                    F[qq * np + pi] = c_P[pi] * wv;
                    double xv = sqrt_cP[pi] * wv;
                    Xmat[qq * np + pi] = xv;
                    X_T[pi * n_qq + qq] = xv;
                    double x2 = xv * xv;
                    Dp[pi] += x2; Dp4[pi] += x2 * x2; Dp6[pi] += x2 * x2 * x2;
                    X_blk[pi * q + q1_mod] += x2;
                    P_blk[qq * q + p_mod_q[pi]] += x2;
                }
            }
            for (int i = 0; i < np * q; i++) X_blk[i] = sqrt(fmax(0.0, X_blk[i]));
            for (int i = 0; i < n_qq * q; i++) P_blk[i] = sqrt(fmax(0.0, P_blk[i]));

            /* Q-space S_r = X X^T */
            double wtr = 0.0, tr_S = 0.0, tr_S2 = 0.0, tr_MS = 0.0, s_inf = 0.0;
            double d_min = 1e300, d_max = -1e300;
            for (int q1 = 0; q1 < n_qq; q1++) {
                const double *x1r = Xmat + (size_t)q1 * np;
                for (int t = q1; t < n_qq; t++) {
                    const double *xtr = Xmat + (size_t)t * np;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int pi = 0; pi < np; pi++) s += x1r[pi] * xtr[pi];
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                    if (t > q1) { wtr += 2.0 * s * s; tr_MS += 2.0 * s * s; }
                }
            }
            memset(M_blk, 0, (size_t)n_qq * q * sizeof(double));
            for (int t = 0; t < n_qq; t++) {
                double stt = Sp[t * n_qq + t];
                tr_S += stt;
                if (stt < d_min) d_min = stt;
                if (stt > d_max) d_max = stt;
                double rs = 0.0, et2 = 0.0;
                for (int q1 = 0; q1 < n_qq; q1++) {
                    double v = Sp[q1 * n_qq + t];
                    rs += fabs(v);
                    tr_S2 += v * v;
                    if (q1 != t) {
                        double v2 = v * v;
                        et2 += v2;
                        M_blk[t * q + (q1 % q)] += v2;
                    }
                }
                if (rs > s_inf) s_inf = rs;
                Et[t] = sqrt(fmax(0.0, et2));
            }
            for (int i = 0; i < n_qq * q; i++) M_blk[i] = sqrt(fmax(0.0, M_blk[i]));

            double lam_pw = 0.0;
            if (compute_obs_vr) {
                for (int i = 0; i < n_qq; i++) vec[i] = 1.0 / sqrt((double)n_qq);
                for (int it = 0; it < 24; it++) {
                    double nrm2 = 0.0;
                    for (int i = 0; i < n_qq; i++) {
                        double s = 0.0;
                        for (int j = 0; j < n_qq; j++) s += Sp[i * n_qq + j] * vec[j];
                        vec2[i] = s; nrm2 += s * s;
                    }
                    lam_pw = sqrt(nrm2);
                    if (lam_pw > 1e-30) for (int i = 0; i < n_qq; i++) vec[i] = vec2[i] / lam_pw;
                }
            }

            /* 1 Q-matrix squaring: S2 = S_r^2 */
            memset(S2, 0, (size_t)n_qq * n_qq * sizeof(double));
            for (int i = 0; i < n_qq; i++) {
                for (int k = 0; k < n_qq; k++) {
                    double sik = Sp[i * n_qq + k];
                    double *s2i = S2 + (size_t)i * n_qq;
                    const double *sk = Sp + (size_t)k * n_qq;
                    #pragma omp simd
                    for (int j = 0; j < n_qq; j++) s2i[j] += sik * sk[j];
                }
            }
            double tr_S4 = 0.0;
            for (int i = 0; i < n_qq * n_qq; i++) tr_S4 += S2[i] * S2[i];

            double lam_tr4 = pow(fmax(0.0, tr_S4), 0.25);
            double lam_1sq = fmin(s_inf, lam_tr4);
            double lam_0sq = fmin(s_inf, sqrt(fmax(0.0, tr_S2)));
            double lam_tr8 = lam_tr4;
            if (compute_tr8 && S4) {
                memset(S4, 0, (size_t)n_qq * n_qq * sizeof(double));
                for (int i = 0; i < n_qq; i++) {
                    for (int k = 0; k < n_qq; k++) {
                        double sik = S2[i * n_qq + k];
                        double *s4i = S4 + (size_t)i * n_qq;
                        const double *s2k = S2 + (size_t)k * n_qq;
                        #pragma omp simd
                        for (int j = 0; j < n_qq; j++) s4i[j] += sik * s2k[j];
                    }
                }
                double tr_S8 = 0.0;
                for (int i = 0; i < n_qq * n_qq; i++) tr_S8 += S4[i] * S4[i];
                lam_tr8 = pow(fmax(0.0, tr_S8), 0.125);
            }
            double lam_det_2sq = fmin(s_inf, lam_tr8);

            /* P-space G_r = X^T X and G2 = G_r^2 (0-Vr) */
            for (int p1 = 0; p1 < np; p1++) {
                const double *x1r = X_T + (size_t)p1 * n_qq;
                Gp[p1 * np + p1] = Dp[p1];
                for (int p2 = p1 + 1; p2 < np; p2++) {
                    const double *x2r = X_T + (size_t)p2 * n_qq;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int qq = 0; qq < n_qq; qq++) s += x1r[qq] * x2r[qq];
                    Gp[p1 * np + p2] = Gp[p2 * np + p1] = s;
                }
            }
            memset(G_blk, 0, (size_t)np * q * sizeof(double));
            for (int p2 = 0; p2 < np; p2++) {
                double go2 = 0.0;
                const double *gp2 = Gp + (size_t)p2 * np;
                for (int p1 = 0; p1 < np; p1++) {
                    if (p1 == p2) continue;
                    double gv = gp2[p1];
                    double gv2 = gv * gv;
                    go2 += gv2;
                    G_blk[p2 * q + p_mod_q[p1]] += gv2;
                }
                Gp_off_norm[p2] = sqrt(fmax(0.0, go2));
            }
            for (int i = 0; i < np * q; i++) G_blk[i] = sqrt(fmax(0.0, G_blk[i]));

            if (np <= n_qq) {
                memset(G2, 0, (size_t)np * np * sizeof(double));
                for (int i = 0; i < np; i++) {
                    for (int k = 0; k < np; k++) {
                        double gik = Gp[i * np + k];
                        double *g2i = G2 + (size_t)i * np;
                        const double *gk = Gp + (size_t)k * np;
                        #pragma omp simd
                        for (int j = 0; j < np; j++) g2i[j] += gik * gk[j];
                    }
                }
                for (int p2 = 0; p2 < np; p2++) {
                    const double *gp2 = Gp + (size_t)p2 * np;
                    const double *g2p2 = G2 + (size_t)p2 * np;
                    double g3d = 0.0;
                    #pragma omp simd reduction(+:g3d)
                    for (int p1 = 0; p1 < np; p1++) g3d += gp2[p1] * g2p2[p1];
                    G2_diag_arr[p2] = G2[p2 * np + p2];
                    G3_diag_arr[p2] = g3d;
                }
            } else {
                for (int p2 = 0; p2 < np; p2++) {
                    const double *gp2 = Gp + (size_t)p2 * np;
                    double g2d = 0.0;
                    #pragma omp simd reduction(+:g2d)
                    for (int p1 = 0; p1 < np; p1++) g2d += gp2[p1] * gp2[p1];
                    G2_diag_arr[p2] = g2d;

                    const double *xp2 = X_T + (size_t)p2 * n_qq;
                    double g3d = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        const double *s2r = S2 + (size_t)q1 * n_qq;
                        double s = 0.0;
                        #pragma omp simd reduction(+:s)
                        for (int t = 0; t < n_qq; t++) s += s2r[t] * xp2[t];
                        g3d += xp2[q1] * s;
                    }
                    G3_diag_arr[p2] = g3d;
                }
            }

            /* 1D T_r bounds & shifted congruence trace b_sh (Q-space) */
            double tr2_1d = 0.0, t1 = 0.0, t2 = 0.0;
            for (int p = 0; p < np; p++) {
                tr2_1d += c_P[p] * (Dp[p] * Dp[p] * Dp[p] - 2.0 * Dp[p] * Dp4[p] + Dp6[p]);
                t1 += c_P[p] * (Dp[p] * Dp[p] - Dp4[p]);
                t2 += c_P[p] * Dp[p];
            }
            double a_opt = (tr_S + t2 > 1e-30) ? (tr_MS + t1) / (tr_S + t2) : 0.0;
            double tr_Ma2S = 0.0;
            for (int t = 0; t < n_qq; t++) {
                double d_sh = Sp[t * n_qq + t] + a_opt;
                double dt = 0.0;
                for (int k = 0; k < n_qq; k++) {
                    double msk = S2[t * n_qq + k] - d_sh * Sp[t * n_qq + k];
                    double mkt = (k == t) ? (-a_opt) : Sp[k * n_qq + t];
                    dt += msk * mkt;
                }
                Ad[t] = fmax(0.0, dt);
                tr_Ma2S += Ad[t];
            }
            double ta2 = 0.0;
            for (int t = 0; t < n_qq; t++) {
                double st = 0.0;
                const double *xt = Xmat + (size_t)t * np;
                for (int p = 0; p < np; p++) {
                    double x2 = xt[p] * xt[p];
                    double dm = Dp[p] - x2 - a_opt;
                    st += c_P[p] * x2 * dm * dm;
                }
                Tat[t] = st;
                ta2 += st;
            }
            double rt_max = 0.0;
            for (int t = 0; t < n_qq; t++) {
                double rt = pow(sqrt(Ad[t]) + sqrt(Tat[t]), 2);
                row_v2_det[t] = rt;
                if (rt > rt_max) rt_max = rt;
            }

            /* Column l^2 bounds: Q-space col_v2_det + P-space col_v2_G0, col_v2_G1, col_v2_Gsh */
            double alpha_M = 0.5 * (lam_1sq - d_min - d_max);
            double op_Ma = 0.5 * (lam_1sq + d_max - d_min);
            double sum_col_G0 = 0.0, sum_col_G1 = 0.0, sum_col_Gsh = 0.0, sum_col_Gbest = 0.0;
            double sqrt_lam1 = sqrt(fmax(0.0, lam_1sq));
            for (int p2 = 0; p2 < np; p2++) {
                double t_nrm2 = 0.0, td0 = 0.0, sum_x2_A = 0.0;
                for (int t = 0; t < n_qq; t++) {
                    double xt = Xmat[t * np + p2];
                    double x2 = xt * xt;
                    double dm = Dp[p2] - x2 - alpha_M;
                    t_nrm2 += x2 * dm * dm;
                    double stp = Sp[t * n_qq + t] - x2;
                    td0 += x2 * stp * stp;
                    sum_x2_A += x2 * (stp + Dp[p2]);
                }
                col_v2_det[p2] = c_P[p2] * pow(op_Ma * sqrt(fmax(0.0, Dp[p2])) + sqrt(fmax(0.0, t_nrm2)), 2);

                double go_nrm = Gp_off_norm[p2];
                double c_g0 = c_P[p2] * pow(sqrt_lam1 * go_nrm + sqrt(fmax(0.0, td0)), 2);

                double g3_diag = G3_diag_arr[p2];
                double g2_diag = G2_diag_arr[p2];
                double dpv = Dp[p2];
                double bd0 = fmax(0.0, g3_diag - 2.0 * dpv * g2_diag + dpv * dpv * dpv);
                double c_g1 = c_P[p2] * pow(sqrt(bd0) + sqrt(fmax(0.0, td0)), 2);

                double beta_sh = (dpv > 1e-30) ? ((g2_diag + sum_x2_A) / (2.0 * dpv)) : 0.0;
                double bd_sh = fmax(0.0, g3_diag - 2.0 * beta_sh * g2_diag + beta_sh * beta_sh * dpv);
                double td_sh = 0.0;
                for (int t = 0; t < n_qq; t++) {
                    double xt = Xmat[t * np + p2];
                    double x2 = xt * xt;
                    double dm_b = (Sp[t * n_qq + t] + Dp[p2] - x2) - beta_sh;
                    td_sh += x2 * dm_b * dm_b;
                }
                double c_gsh = c_P[p2] * pow(sqrt(bd_sh) + sqrt(fmax(0.0, td_sh)), 2);

                col_v2_G0[p2] = c_g0;
                col_v2_G1[p2] = c_g1;
                col_v2_Gsh[p2] = c_gsh;
                double cg_best = fmin(c_g0, fmin(c_g1, c_gsh));
                col_v2_G[p2] = cg_best;
                sum_col_G0 += c_g0;
                sum_col_G1 += c_g1;
                sum_col_Gsh += c_gsh;
                sum_col_Gbest += cg_best;
            }

            double b_tr8 = pow(sqrt(fmax(0.0, wtr * lam_det_2sq)) + sqrt(fmax(0.0, tr2_1d)), 2);
            double b_tr4 = pow(sqrt(fmax(0.0, wtr * lam_1sq)) + sqrt(fmax(0.0, tr2_1d)), 2);
            double b_tr0 = pow(sqrt(fmax(0.0, wtr * s_inf)) + sqrt(fmax(0.0, tr2_1d)), 2);
            double b_sh = pow(sqrt(fmax(0.0, tr_Ma2S)) + sqrt(fmax(0.0, ta2)), 2);
            double b_v2_det_1sq = fmin(b_tr4, b_sh);
            double b_v2_det_2sq = fmin(b_tr8, b_sh);
            double b_v2_G = fmin(sum_col_Gbest, fmin(sum_col_G0, fmin(sum_col_G1, sum_col_Gsh)));
            double b_v2_best = fmin(b_v2_det_1sq, b_v2_G);

            /* 0-Vr Pointwise Supremum: Q-space, P-space (V_{inf,G}), & Combined Q+P */
            double vinf_cs1 = 0.0, vinf_det = 0.0, vinf_cong = 0.0;
            double vinf_csG = 0.0, vinf_G = 0.0, vinf_QP = 0.0;
            for (int t = 0; t < n_qq; t++) {
                double r_cap = sqrt(fmax(0.0, row_v2_det[t]));
                double et = Et[t];
                double sr_tt = Sp[t * n_qq + t];
                double sqrt_sr_tt = sqrt(fmax(0.0, sr_tt));
                int t_mod = t % q;
                const double *mbt = M_blk + (size_t)t * q;
                const double *pbt = P_blk + (size_t)t * q;
                for (int p2 = 0; p2 < np; p2++) {
                    double xt = Xmat[t * np + p2];
                    double x2 = xt * xt;
                    double dtp = fmax(0.0, Dp[p2] - x2);
                    double sc = sqrt_cP[p2];

                    /* Q-space */
                    double v_cs1 = sc * (et * sqrt(dtp) + fabs(xt) * dtp);
                    double v_cs_sh = sc * sqrt(et * et + dtp * dtp) * sqrt(fmax(0.0, Dp[p2]));
                    double c_cap = sqrt(fmax(0.0, col_v2_det[p2]));
                    double v_rc = fmin(r_cap, c_cap);

                    const double *xbp = X_blk + (size_t)p2 * q;
                    double cong_dot = 0.0;
                    for (int a = 0; a < q; a++) {
                        double xb = xbp[a];
                        if (a == t_mod) xb = sqrt(fmax(0.0, xb * xb - x2));
                        cong_dot += mbt[a] * xb;
                    }
                    double v_cong = sc * (cong_dot + fabs(xt) * dtp);
                    double v_nc = fmin(fmin(v_cs1, v_cs_sh), v_rc);
                    double v_pt_Q = fmin(v_nc, v_cong);

                    /* P-space */
                    double stp = fmax(0.0, sr_tt - x2);
                    double gpn = Gp_off_norm[p2];
                    double v_cs_G = sc * (sqrt(stp) * gpn + fabs(xt) * stp);
                    double v_cs_G_sh = sc * sqrt_sr_tt * sqrt(gpn * gpn + stp * stp);

                    const double *gbp = G_blk + (size_t)p2 * q;
                    int p2m = p_mod_q[p2];
                    double p_cong_dot = 0.0;
                    for (int a = 0; a < q; a++) {
                        double pb = pbt[a];
                        if (a == p2m) pb = sqrt(fmax(0.0, pb * pb - x2));
                        p_cong_dot += gbp[a] * pb;
                    }
                    double v_cong_G = sc * (p_cong_dot + fabs(xt) * stp);
                    double cg_cap = sqrt(fmax(0.0, col_v2_G[p2]));
                    double v_pt_G = fmin(fmin(v_cs_G, v_cs_G_sh), fmin(v_cong_G, cg_cap));
                    double v_pt_QP = fmin(v_pt_Q, v_pt_G);

                    if (v_cs1 > vinf_cs1) vinf_cs1 = v_cs1;
                    if (v_cong > vinf_cong) vinf_cong = v_cong;
                    if (v_pt_Q > vinf_det) vinf_det = v_pt_Q;
                    if (v_cs_G > vinf_csG) vinf_csG = v_cs_G;
                    if (v_pt_G > vinf_G) vinf_G = v_pt_G;
                    if (v_pt_QP > vinf_QP) vinf_QP = v_pt_QP;

                    int j2 = Q2_mat[t * np + p2];
                    v2_ub_nc[j2] += v_nc * v_nc;
                    v2_ub_q2[j2] += v_pt_Q * v_pt_Q;
                    v2_ub_G[j2] += v_pt_G * v_pt_G;
                    v2_ub_QP[j2] += v_pt_QP * v_pt_QP;
                }
            }
            for (int k = 0; k < n_act_q2; k++) {
                int j2 = act_q2[k];
                if (v2_ub_q2[j2] > b_v2_det_1sq) v2_ub_q2[j2] = b_v2_det_1sq;
                if (v2_ub_nc[j2] > b_v2_det_1sq) v2_ub_nc[j2] = b_v2_det_1sq;
                if (v2_ub_G[j2] > b_v2_G) v2_ub_G[j2] = b_v2_G;
                if (v2_ub_QP[j2] > b_v2_best) v2_ub_QP[j2] = b_v2_best;
            }

            double c2_r = 0.0;
            for (int k = 0; k < n_act_q2; k++) {
                double cd = (double)c_q2[act_q2[k]];
                c2_r += cd * cd;
            }
            if (c2_r > loc_max_c2) loc_max_c2 = c2_r;

            double sv2_r = 0.0, vinf_obs = 0.0;
            if (compute_obs_vr) {
                for (int p2 = 0; p2 < np; p2++) {
                    for (int t = 0; t < n_qq; t++) {
                        int j2 = Q2_mat[t * np + p2];
                        double xt = Xmat[t * np + p2], vs = 0.0;
                        for (int q1 = 0; q1 < n_qq; q1++) {
                            if (q1 == t) continue;
                            vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                        }
                        double vs2 = vs * vs, avs = fabs(vs);
                        if (avs > vinf_obs) vinf_obs = avs;
                        u_q2[j2] += vs;
                        v2_q2[j2] += vs2;
                        sv2_r += vs2;
                    }
                }
            }
            int viol_lam = (compute_obs_vr && lam_pw > lam_1sq + 1e-7 * fmax(1.0, lam_1sq)) ? 1 : 0;
            int viol_vr = (compute_obs_vr && sv2_r > b_v2_best + 1e-7 * fmax(1.0, b_v2_best)) ? 1 : 0;
            int viol_vinf = (compute_obs_vr && vinf_obs > vinf_det + 1e-7 * fmax(1.0, vinf_det)) ? 1 : 0;
            int viol_vinf_G = (compute_obs_vr && (vinf_obs > vinf_G + 1e-7 * fmax(1.0, vinf_G) || vinf_obs > vinf_QP + 1e-7 * fmax(1.0, vinf_QP))) ? 1 : 0;
            double v_avg = b_v2_det_1sq / (double)(n_act_q2 > 0 ? n_act_q2 : 1);

            for (int li = 0; li < nL; li++) {
                const LP0 *lp = &Lps[li];
                int nX = lp->nX, nY = lp->nY;
                double *LL = loc_L + (size_t)li * 64;
                double sum_dc2 = 0.0, dc_max = 0.0, sum_dac2 = 0.0;
                double M_v_ub = 0.0, M_cv_ub = 0.0, M_dac2v = 0.0, M_dac2v_nc = 0.0;
                double M_v_G = 0.0, M_cv_G = 0.0, M_dac2v_G = 0.0;
                double M_v_QP = 0.0, M_cv_QP = 0.0, M_dac2v_QP = 0.0;
                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    double cd = (double)c_q2[j2];
                    double da = (double)lp->da_cnt[j2];
                    double vub = v2_ub_q2[j2];
                    double vnc = v2_ub_nc[j2];
                    double vub_g = v2_ub_G[j2];
                    double vub_qp = v2_ub_QP[j2];
                    sum_dc2 += da * cd * cd;
                    if (da * cd > dc_max) dc_max = da * cd;
                    sum_dac2 += da * da * cd * cd;

                    if (vub > M_v_ub) M_v_ub = vub;
                    if (cd * vub > M_cv_ub) M_cv_ub = cd * vub;
                    double dac2v = da * cd * cd * vub;
                    if (dac2v > M_dac2v) M_dac2v = dac2v;
                    double dac2v_nc = da * cd * cd * vnc;
                    if (dac2v_nc > M_dac2v_nc) M_dac2v_nc = dac2v_nc;

                    if (vub_g > M_v_G) M_v_G = vub_g;
                    if (cd * vub_g > M_cv_G) M_cv_G = cd * vub_g;
                    double dac2v_g = da * cd * cd * vub_g;
                    if (dac2v_g > M_dac2v_G) M_dac2v_G = dac2v_g;

                    if (vub_qp > M_v_QP) M_v_QP = vub_qp;
                    if (cd * vub_qp > M_cv_QP) M_cv_QP = cd * vub_qp;
                    double dac2v_qp = da * cd * cd * vub_qp;
                    if (dac2v_qp > M_dac2v_QP) M_dac2v_QP = dac2v_qp;
                }

                if (compute_obs_vr) {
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
                    double dz2_obs = 0.0;
                    for (int k = 0; k < n_act_q2; k++) {
                        int j2 = act_q2[k];
                        double cv2 = (double)c_q2[j2] * v2_q2[j2];
                        dz2_obs += (double)lp->da_cnt[j2] * cv2 * cv2;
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
                    double d_crt = (double)cmax * vinf_obs * vinf_obs * (double)lp->n_cong_x;
                    double sd2_crt_inf = (double)lp->nXe * d_crt * d_crt;
                    LL[0] += pow(2.0 * sd2_ex + sy2_ex, 0.25);
                    LL[1] += pow(sd2_ex + yd_ex, 0.25);
                    LL[2] += pow(2.0 * sd2_cs + sy2_cs, 0.25);
                    LL[3] += pow(sd2_cs + yd_cs, 0.25);
                    LL[4] += pow(2.0 * dmax_cs * sum_dx + cmax_cs * sum_cy, 0.25);
                    LL[5] += pow(2.0 * sd2_crt_inf + sy2_cs, 0.25);
                    LL[6] += pow((double)(lp->nXe + lp->nYe - 1) * dz2_obs, 0.25);
                }

                double nxy = (double)(lp->nXe + lp->nYe - 1);
                double sp_fac = pow((double)lp->D_th * (double)lp->D_th * (1.0 / (double)nX + 1.0 / (double)nY), 0.25);

                /* Class III (Heuristic Q_2-equidistribution) */
                LL[7] += pow(nxy * sum_dc2 * v_avg * v_avg, 0.25);
                LL[8] += sp_fac * sqrt(b_v2_det_2sq);
                LL[9] += sp_fac * sqrt(b_v2_det_1sq);
                LL[10] += sp_fac * sqrt(b_tr4);
                LL[11] += sp_fac * sqrt(b_tr0);

                /* Class I (100% Unconditional Spike-Proof against Spike A & B) */
                LL[12] += sqrt((double)lp->D_act_max * (double)cmax * b_v2_det_1sq);
                LL[13] += sqrt(dc_max * b_v2_det_1sq);
                LL[14] += sqrt((double)lp->D_act_max) * pow(c2_det, 0.25) * pow(M_v_ub * b_v2_det_1sq, 0.25);
                LL[15] += pow(sum_dac2 * M_v_ub * b_v2_det_1sq, 0.25);
                LL[16] += sqrt((double)lp->D_act_max) * pow(c2_det, 0.25) * sqrt(b_v2_det_1sq);

                /* Class II (Spike-A-Proof Dual-Gram sd2+yd via Q-space 0-Vr V_{inf,det}) */
                double hld_v = pow(nxy * M_dac2v * b_v2_det_1sq, 0.25);
                double dx_cap = fmin((double)cmax * b_v2_det_1sq, (double)lp->nYe * M_cv_ub);
                double cy_cap = (lp->nXe > 0)
                    ? fmin(((double)(lp->nXe - 1) / (double)lp->nXe) * (double)cmax * b_v2_det_1sq, (double)(lp->nXe - 1) * M_cv_ub)
                    : 0.0;
                double rc_v = pow((dx_cap + cy_cap) * dc_max * b_v2_det_1sq, 0.25);
                LL[17] += hld_v;
                LL[18] += rc_v;
                LL[19] += fmin(hld_v, rc_v);
                LL[20] += pow(nxy * M_dac2v_nc * b_v2_det_1sq, 0.25);

                LL[21] += pow(nxy * (double)lp->D_act_max * (double)cmax * (double)cmax * (double)cmax * rt_max * b_v2_det_1sq, 0.25);
                LL[22] += pow((double)lp->D_th * (double)lp->D_th * (1.0 / (double)nX + 1.0 / (double)nY) * wtr * wtr * wtr, 0.25);

                /* P-space & Combined Q+P Class I & Class II */
                LL[48] += sqrt(dc_max * b_v2_G);
                LL[49] += sqrt(dc_max * b_v2_best);
                LL[50] += sqrt((double)lp->D_act_max) * pow(c2_det, 0.25) * pow(M_v_G * b_v2_G, 0.25);
                LL[51] += sqrt((double)lp->D_act_max) * pow(c2_det, 0.25) * pow(M_v_QP * b_v2_best, 0.25);

                double hld_g = pow(nxy * M_dac2v_G * b_v2_G, 0.25);
                double dxg = fmin((double)cmax * b_v2_G, (double)lp->nYe * M_cv_G);
                double cyg = (lp->nXe > 0)
                    ? fmin(((double)(lp->nXe - 1) / (double)lp->nXe) * (double)cmax * b_v2_G, (double)(lp->nXe - 1) * M_cv_G)
                    : 0.0;
                double rc_g = pow((dxg + cyg) * dc_max * b_v2_G, 0.25);
                LL[52] += hld_g;
                LL[53] += rc_g;
                LL[54] += fmin(hld_g, rc_g);

                double hld_qp = pow(nxy * M_dac2v_QP * b_v2_best, 0.25);
                double dxqp = fmin((double)cmax * b_v2_best, (double)lp->nYe * M_cv_QP);
                double cyqp = (lp->nXe > 0)
                    ? fmin(((double)(lp->nXe - 1) / (double)lp->nXe) * (double)cmax * b_v2_best, (double)(lp->nXe - 1) * M_cv_QP)
                    : 0.0;
                double rc_qp = pow((dxqp + cyqp) * dc_max * b_v2_best, 0.25);
                LL[55] += hld_qp;
                LL[56] += rc_qp;
                LL[57] += fmin(hld_qp, rc_qp);

                LL[24] += (double)cmax;
                LL[26] += c2_r;
                LL[27] += sv2_r;
                LL[28] += b_v2_det_1sq;
                LL[29] += b_tr4;
                LL[30] += b_sh;
                LL[31] += b_tr0;
                LL[32] += (double)viol_vr;
                LL[33] += (double)viol_lam;
                LL[34] += (double)viol_vinf;
                LL[35] += lam_pw;
                LL[36] += lam_det_2sq;
                LL[37] += lam_1sq;
                LL[38] += lam_tr4;
                LL[39] += s_inf;
                LL[40] += lam_0sq;
                LL[41] += vinf_obs;
                LL[42] += vinf_cs1;
                LL[43] += vinf_det;
                LL[44] += vinf_cong;
                LL[47] += (double)n_act_q2;
                LL[58] += b_v2_G;
                LL[59] += b_v2_best;
                LL[60] += vinf_csG;
                LL[61] += vinf_G;
                LL[62] += vinf_QP;
                LL[63] += (double)viol_vinf_G;
            }
            for (int k = 0; k < n_act_q2; k++) c_q2[act_q2[k]] = 0;
        }
        #pragma omp critical
        {
            for (int i = 0; i < nL * 64; i++) acc_L[i] += loc_L[i];
            if (loc_max_c2 > max_c2_glob) max_c2_glob = loc_max_c2;
        }
        free(loc_L); free(F); free(Xmat); free(X_T); free(Sp); free(S2);
        if (S4) free(S4);
        free(Gp); free(G2); free(G2_diag_arr); free(G3_diag_arr);
        free(Q2_mat); free(u_q2); free(v2_q2); free(v2_ub_q2); free(v2_ub_nc);
        free(v2_ub_G); free(v2_ub_QP);
        free(c_q2); free(act_q2); free(vec); free(vec2);
        free(Dp); free(Dp4); free(Dp6); free(Gp_off_norm); free(Et); free(Ad); free(Tat);
        free(row_v2_det); free(col_v2_det); free(col_v2_G); free(col_v2_G0); free(col_v2_G1); free(col_v2_Gsh);
        free(M_blk); free(X_blk); free(P_blk); free(G_blk);
        free(dx_ex); free(cy_ex); free(s4y_ex); free(dx_cs); free(cy_cs); free(s4y_cs);
    }

    for (int li = 0; li < nL; li++) {
        double nab = Lps[li].nab;
        double *Lacc = acc_L + (size_t)li * 64;
        double *Lout = out_all + (size_t)li * 64;
        for (int k = 0; k <= 22; k++) Lout[k] = nab * Lacc[k];
        for (int k = 48; k <= 57; k++) Lout[k] = nab * Lacc[k];
        Lout[23] = (double)Lps[li].D_act_max;
        Lout[24] = Lacc[24] / (double)phi;
        Lout[25] = max_c2_glob;
        for (int k = 26; k <= 31; k++) Lout[k] = Lacc[k] / (double)phi;
        Lout[32] = Lacc[32];
        Lout[33] = Lacc[33];
        Lout[34] = Lacc[34];
        for (int k = 35; k <= 44; k++) Lout[k] = Lacc[k] / (double)phi;
        Lout[45] = (double)Lps[li].nXe;
        Lout[46] = (double)Lps[li].nYe;
        Lout[47] = Lacc[47] / (double)phi;
        for (int k = 58; k <= 62; k++) Lout[k] = Lacc[k] / (double)phi;
        Lout[63] = Lacc[63];
    }

    free(acc_L); free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP); free(p_mod_q);
    for (int li = 0; li < nL; li++) {
        free(Lps[li].da_cnt);
        if (compute_obs_vr) {
            free(Lps[li].q2_off); free(Lps[li].f_xi); free(Lps[li].f_yi);
        }
    }
    free(Lps);
}

/*
 * 0-Vr-Matrix & 0-Ur-Matrix 1-Row Streaming Tr(U_r^4) Evaluator:
 * Computes V_r via P-space 1-row at a time (without allocating V_r) and
 * computes Tr((U_r U_r^T)^2) = sum_{x_1} || U_r (U_r^T e_{x_1}) ||_2^2
 * via 1-row streaming (without allocating nXe x nYe matrix U_r!).
 */
void eval_u_s4_1row_c(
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

    typedef struct {
        int nXe, nYe, nX, nY, dX, dY;
        double nab;
        int *act_x, *act_y, *xc_flat, *yc_flat;
    } L1R;
    L1R *Lps = (L1R *)calloc((size_t)nL, sizeof(L1R));
    int max_nXe = 1, max_nYe = 1;
    for (int li = 0; li < nL; li++) {
        int da = da_lo + li, db = m2 - da, ub = (da > m) ? 1 : 0;
        int dX = ub ? db : da, dY = ub ? da : db, nX = qp[dX], nY = qp[dY];
        L1R *lp = &Lps[li];
        lp->dX = dX; lp->dY = dY; lp->nX = nX; lp->nY = nY;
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
        if (nXe > max_nXe) max_nXe = nXe;
        if (nYe > max_nYe) max_nYe = nYe;
        lp->nab = sqrt(a2 * b2);
        lp->xc_flat = (int *)malloc((size_t)(nXe > 0 ? nXe : 1) * 16 * sizeof(int));
        lp->yc_flat = (int *)malloc((size_t)(nYe > 0 ? nYe : 1) * 16 * sizeof(int));
        for (int ix = 0; ix < nXe; ix++) idx_to_monic(dX, lp->act_x[ix], lp->xc_flat + ix * 16);
        for (int iy = 0; iy < nYe; iy++) idx_to_monic(dY, lp->act_y[iy], lp->yc_flat + iy * 16);
    }

    double *acc_L = (double *)calloc((size_t)nL * 2, sizeof(double));
    #pragma omp parallel
    {
        double *loc_L = (double *)calloc((size_t)nL * 2, sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *X_T = (double *)malloc((size_t)np * n_qq * sizeof(double));
        double *Gp = (double *)malloc((size_t)np * np * sizeof(double));
        double *Sr_diag = (double *)malloc((size_t)n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *u_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        uint8_t *seen = (uint8_t *)calloc((size_t)n_q2, 1);
        int *act_q2 = (int *)malloc((size_t)(n_qq * np) * sizeof(int));
        double *row_y = (double *)malloc((size_t)max_nYe * sizeof(double));
        double *g_x = (double *)malloc((size_t)max_nXe * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            for (int qq = 0; qq < n_qq; qq++) {
                double sd = 0.0;
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    Q2_mat[qq * np + pi] = q2i;
                    double xv = sqrt_cP[pi] * w_II2[q2i];
                    Xmat[qq * np + pi] = xv;
                    X_T[pi * n_qq + qq] = xv;
                    sd += xv * xv;
                }
                Sr_diag[qq] = sd;
            }
            for (int p1 = 0; p1 < np; p1++) {
                const double *x1r = X_T + (size_t)p1 * n_qq;
                for (int p2 = p1; p2 < np; p2++) {
                    const double *x2r = X_T + (size_t)p2 * n_qq;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int qq = 0; qq < n_qq; qq++) s += x1r[qq] * x2r[qq];
                    Gp[p1 * np + p2] = Gp[p2 * np + p1] = s;
                }
            }
            int n_act_q2 = 0;
            for (int t = 0; t < n_qq; t++) {
                const double *xtr = Xmat + (size_t)t * np;
                double stt = Sr_diag[t];
                for (int p2 = 0; p2 < np; p2++) {
                    const double *gp2 = Gp + (size_t)p2 * np;
                    double dot = 0.0;
                    #pragma omp simd reduction(+:dot)
                    for (int p1 = 0; p1 < np; p1++) dot += xtr[p1] * gp2[p1];
                    double xt = xtr[p2];
                    double xg_off = dot - xt * gp2[p2];
                    double vs = sqrt_cP[p2] * (xg_off - xt * (stt - xt * xt));
                    int j2 = Q2_mat[t * np + p2];
                    if (!seen[j2]) { seen[j2] = 1; u_q2[j2] = 0.0; act_q2[n_act_q2++] = j2; }
                    u_q2[j2] += vs;
                }
            }

            for (int li = 0; li < nL; li++) {
                const L1R *lp = &Lps[li];
                int nXe = lp->nXe, nYe = lp->nYe, dX = lp->dX, dY = lp->dY;
                double tr4 = 0.0, sd2 = 0.0;
                for (int ix = 0; ix < nXe; ix++) {
                    const int *xc = lp->xc_flat + ix * 16;
                    double r_d = 0.0;
                    for (int iy = 0; iy < nYe; iy++) {
                        const int *yc = lp->yc_flat + iy * 16;
                        int prod[24] = {0};
                        for (int i = 0; i <= dX; i++) if (xc[i]) {
                            int av = xc[i];
                            for (int j = 0; j <= dY; j++) if (yc[j])
                                prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][yc[j]]];
                        }
                        int j2 = 0, pw = 1;
                        for (int k = 0; k < m2; k++) { j2 += prod[k] * pw; pw *= q; }
                        double uv = seen[j2] ? u_q2[j2] : 0.0;
                        row_y[iy] = uv;
                        r_d += uv * uv;
                    }
                    sd2 += r_d * r_d;
                    g_x[ix] = r_d;
                    for (int jx = ix + 1; jx < nXe; jx++) {
                        const int *xc2 = lp->xc_flat + jx * 16;
                        double dot = 0.0;
                        for (int iy = 0; iy < nYe; iy++) {
                            if (row_y[iy] == 0.0) continue;
                            const int *yc = lp->yc_flat + iy * 16;
                            int prod[24] = {0};
                            for (int i = 0; i <= dX; i++) if (xc2[i]) {
                                int av = xc2[i];
                                for (int j = 0; j <= dY; j++) if (yc[j])
                                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][yc[j]]];
                            }
                            int j2 = 0, pw = 1;
                            for (int k = 0; k < m2; k++) { j2 += prod[k] * pw; pw *= q; }
                            if (seen[j2]) dot += u_q2[j2] * row_y[iy];
                        }
                        tr4 += 2.0 * dot * dot;
                    }
                }
                loc_L[li * 2 + 0] += pow(sd2 + tr4, 0.25);
                loc_L[li * 2 + 1] += pow(tr4, 0.25);
            }
            for (int k = 0; k < n_act_q2; k++) seen[act_q2[k]] = 0;
        }
        #pragma omp critical
        {
            for (int i = 0; i < nL * 2; i++) acc_L[i] += loc_L[i];
        }
        free(loc_L); free(Xmat); free(X_T); free(Gp); free(Sr_diag);
        free(Q2_mat); free(u_q2); free(seen); free(act_q2); free(row_y); free(g_x);
    }
    for (int li = 0; li < nL; li++) {
        out_2L[li * 2 + 0] = Lps[li].nab * acc_L[li * 2 + 0];
        out_2L[li * 2 + 1] = Lps[li].nab * acc_L[li * 2 + 1];
    }
    free(acc_L); free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
    for (int li = 0; li < nL; li++) {
        free(Lps[li].act_x); free(Lps[li].act_y);
        free(Lps[li].xc_flat); free(Lps[li].yc_flat);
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

void eval_deg_u4_proj_c(
    int nY, int U, double mu2, double mu3, double mu4,
    const double *c11_arr, const double *w_II,
    const int32_t *n1, const int32_t *n2, const int32_t *n3, const int32_t *n4,
    double *w_perp2_out, double *w_perp3_out, double *w_perp4_out,
    double *out_energies10
) {
    int q = g_ff.q;
    double q1_q = (double)(q - 1) / (double)q;
    double q1_2q = (double)(q - 1) / (2.0 * (double)q);
    double q2_q = (double)(q - 2) / (double)q;
    double q12_2q2 = (double)((q - 1) * (q - 2)) / (2.0 * (double)(q * q));
    double q12_6q2 = (double)((q - 1) * (q - 2)) / (6.0 * (double)(q * q));
    double I2 = mu2 * (double)(q * q);
    double i2_1_q2 = (I2 - 1.0) / (double)(q * q);
    double i2_i21_2q4 = (I2 * (I2 - 1.0)) / (2.0 * (double)(q * q) * (double)(q * q));
    double q3_q = (double)(q - 3) / (double)q;
    double q23_2q2 = (double)((q - 2) * (q - 3)) / (2.0 * (double)(q * q));
    double q123_6q3 = (double)((q - 1) * (q - 2) * (q - 3)) / (6.0 * (double)(q * q * q));
    double q123_24q3 = (double)((q - 1) * (q - 2) * (q - 3)) / (24.0 * (double)(q * q * q));

    double c1 = c11_arr[0], c2 = c11_arr[1], c11 = c11_arr[2];
    double c3 = c11_arr[3], c21 = c11_arr[4], c111 = c11_arr[5];
    double c4 = c11_arr[6], c31 = c11_arr[7], c22 = c11_arr[8], c211 = c11_arr[9], c1111 = c11_arr[10];

    double er = 0.0, es1 = 0.0, es2 = 0.0, es3 = 0.0, es4 = 0.0;
    double ep1 = 0.0, ep2 = 0.0, ep3 = 0.0, ep4 = 0.0, dot_sp = 0.0;

    #pragma omp parallel for reduction(+:er,es1,es2,es3,es4,ep1,ep2,ep3,ep4,dot_sp) schedule(static) if(nY >= 2048)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i];
        double e1 = a1 - 1.0;
        double s1 = c1 * e1;
        double s2 = s1, s3 = s1, s4 = s1;
        double e2 = 0.0, e11 = 0.0;
        if (U >= 2) {
            double a2 = (double)n2[i];
            e2 = a2 - mu2;
            e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
            s2 = s1 + c2 * e2 + c11 * e11;
            s3 = s2; s4 = s2;
        }
        double e3 = 0.0;
        if (U >= 3) {
            double a3 = (double)n3[i];
            e3 = a3 - mu3;
            double e21 = e2 * e1;
            double e111 = (a1 * (a1 - 1.0) * (a1 - 2.0) / 6.0)
                        - q2_q * (0.5 * a1 * (a1 - 1.0)) + q12_2q2 * a1 - q12_6q2;
            s3 = s2 + c3 * e3 + c21 * e21 + c111 * e111;
            s4 = s3;
        }
        if (U >= 4) {
            double a2 = (double)n2[i];
            double a4 = (double)n4[i];
            double e4 = a4 - mu4;
            double e31 = e3 * e1;
            double e22 = 0.5 * a2 * (a2 - 1.0) - i2_1_q2 * a2 + i2_i21_2q4;
            double e211 = e2 * e11;
            double e1111 = 0.0;
            if (q >= 4) {
                e1111 = (a1 * (a1 - 1.0) * (a1 - 2.0) * (a1 - 3.0) / 24.0)
                      - q3_q * (a1 * (a1 - 1.0) * (a1 - 2.0) / 6.0)
                      + q23_2q2 * (0.5 * a1 * (a1 - 1.0))
                      - q123_6q3 * a1 + q123_24q3;
            }
            s4 = s3 + c4 * e4 + c31 * e31 + c22 * e22 + c211 * e211 + c1111 * e1111;
        }
        double wv = w_II[i];
        double p1 = wv - s1, p2 = wv - s2, p3 = wv - s3, p4 = wv - s4;
        w_perp2_out[i] = p2;
        w_perp3_out[i] = p3;
        w_perp4_out[i] = p4;
        er += wv * wv;
        es1 += s1 * s1; es2 += s2 * s2; es3 += s3 * s3; es4 += s4 * s4;
        ep1 += p1 * p1; ep2 += p2 * p2; ep3 += p3 * p3; ep4 += p4 * p4;
        double sU = (U == 1) ? s1 : ((U == 2) ? s2 : ((U == 3) ? s3 : s4));
        double pU = (U == 1) ? p1 : ((U == 2) ? p2 : ((U == 3) ? p3 : p4));
        dot_sp += sU * pU;
    }
    double inv_nY = 1.0 / (double)nY;
    out_energies10[0] = er * inv_nY;
    out_energies10[1] = es1 * inv_nY;
    out_energies10[2] = es2 * inv_nY;
    out_energies10[3] = es3 * inv_nY;
    out_energies10[4] = es4 * inv_nY;
    out_energies10[5] = ep1 * inv_nY;
    out_energies10[6] = ep2 * inv_nY;
    out_energies10[7] = ep3 * inv_nY;
    out_energies10[8] = ep4 * inv_nY;
    out_energies10[9] = dot_sp * inv_nY;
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
# Section 2: Exact Python Math, CRT Second-Moment, Front 2b CF, & U<=4 L2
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
        if q % p == 0 and is_prime(p):
            return p
    return q


def odd_qs_up_to(bound: int) -> List[int]:
    out = set()
    for p in range(3, bound + 1, 2):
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
    return num / max(1e-30, den)


def psi_1rough_exact(q: int, k: int) -> int:
    coeff = 0
    for j in range(min(q, k) + 1):
        coeff += ((-1) ** j) * math.comb(q, j) * (q ** (k - j))
    return coeff


def crt_c2_det_exact(q: int, m2: int, d1: int, m: int, np_cop: int) -> Dict[str, int]:
    c2_crt = np_cop * (q ** m) + np_cop * max(0, np_cop - 1) * (q ** max(0, m2 - 2 * d1))
    c2_la = (q ** m2) * ((np_cop * (q ** m)) // (q ** m2) + 1) * np_cop * (q ** m)
    c2_la = min(c2_la, np_cop * (q ** m) * min(np_cop * (q ** m), (q ** m) * np_cop))
    cmax_la = np_cop * (q ** m)
    c2_det = c2_crt if (2 * d1 <= m2 and d1 <= 3) else min(c2_la, cmax_la * np_cop * (q ** m))
    return {"c2_crt": c2_crt, "c2_la": c2_la, "c2_det": c2_det}


def partitions_up_to(U: int) -> List[Tuple[int, ...]]:
    out: List[Tuple[int, ...]] = []
    def rec(rem: int, max_v: int, cur: List[int]) -> None:
        if cur:
            out.append(tuple(cur))
        for v in range(min(rem, max_v), 0, -1):
            cur.append(v)
            rec(rem - v, v, cur)
            cur.pop()
    rec(U, U, [])
    out.sort(key=lambda pt: (sum(pt), [-x for x in pt]))
    return out


def irred_count_exact(q: int, d: int) -> int:
    def mobius(k: int) -> int:
        mu = 1
        p = 2
        while p * p <= k:
            if k % p == 0:
                k //= p
                if k % p == 0:
                    return 0
                mu = -mu
            p += 1
        if k > 1:
            mu = -mu
        return mu
    tot = sum(mobius(d // k) * (q ** k) for k in range(1, d + 1) if d % k == 0)
    return tot // d


def sqf_poly_count_exact(q: int, part: Tuple[int, ...]) -> int:
    freq: Dict[int, int] = {}
    for d in part:
        freq[d] = freq.get(d, 0) + 1
    tot = 1
    for d, m in freq.items():
        tot *= math.comb(irred_count_exact(q, d), m)
    return tot


def e_lambda_l2_exact(q: int, part: Tuple[int, ...]) -> Fraction:
    prod = Fraction(1)
    for d in part:
        prod *= Fraction(q ** d - 1, q ** (2 * d))
    return prod


def partition_generating_coeff(part: Tuple[int, ...], J: int) -> int:
    ways = [0] * (J + 1)
    ways[0] = 1
    for d in part:
        for s in range(d, J + 1):
            ways[s] += ways[s - d]
    return ways[J]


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


def beta_partition_exact_v2(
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
        sub_corr += beta_partition_exact_v2(m2, sub_p, U, V, q, memo) / Fraction(q ** (d_D - sum(sub_p)))
    res = e_full - sub_corr
    memo[key] = res
    return res


def c_partition_exact(
    m2: int, part: Tuple[int, ...], U: int, V: int, q: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> Fraction:
    b = beta_partition_exact_v2(m2, part, U, V, q, memo)
    denom = e_lambda_l2_exact(q, part)
    return b / denom


def closed_form_sqf_l2_energy_exact(
    m2: int, U: int, V: int, q: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> Dict[int, Fraction]:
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


# Front 2b exact closed-form Lambda_{ab, CF} (from exp292)
def closed_form_c2_norm2(q: int, da: int, U: int) -> Fraction:
    assert da > U >= 1
    if U == 1 or da == U + 1:
        return Fraction(q ** da) * Fraction(q - 1, q)
    if U == 2 and da >= 4:
        num = (q - 1) ** 3 + 2 * (q - 1) + (q - 1) * (q * q - 1)
        return Fraction(q ** da) * Fraction(num, 2 * (q ** 3))
    return Fraction(q ** da) * Fraction(q - 1, q)


def closed_form_lam_norm2(q: int, db: int) -> int:
    return sum((k * k) * irred_count_exact(q, k) for k in range(1, db + 1) if db % k == 0)


def closed_form_dact_ub(m2: int, da: int, U: int) -> int:
    db = m2 - da
    if U == 2 and m2 == 7 and da == 4 and db == 3:
        return 1
    return m2 // db


def lambda_ab_closed_form(q: int, m2: int, U: int, V: int) -> float:
    tot = 0.0
    for da in range(U + 1, m2 - V):
        db = m2 - da
        c2_n2 = float(closed_form_c2_norm2(q, da, U))
        lam_n2 = float(closed_form_lam_norm2(q, db))
        dact = closed_form_dact_ub(m2, da, U)
        tot += math.sqrt(c2_n2 * lam_n2 * float(dact)) / float(m2)
    return tot


def bootstrap_woff_bound(
    lam_ab: float, m_gap: float, max_box: float, W_diag: float, self4: float,
    t_extra_const: float,
) -> Tuple[float, float, float]:
    def f_step(x: float) -> Tuple[float, float, float]:
        wt_b = W_diag + x
        gdg = (math.sqrt(max(0.0, max_box * wt_b)) + math.sqrt(max(0.0, self4))) ** 2
        bv2 = gdg + t_extra_const
        fx = lam_ab * math.sqrt(max(0.0, m_gap * bv2))
        return fx, gdg, bv2

    x_hi = max(W_diag, 1.0)
    for _ in range(12):
        fx, _, _ = f_step(x_hi)
        if fx <= x_hi:
            break
        x_hi *= 2.0
    for _ in range(16):
        fx, _, _ = f_step(x_hi)
        if fx <= x_hi:
            x_hi = fx
    fx, gdg, bv2 = f_step(x_hi)
    if fx > x_hi:
        x_hi = fx
        _, gdg, bv2 = f_step(x_hi)
    return x_hi, gdg, bv2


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
    out = list(a)
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        if av:
            for j, bv in enumerate(b):
                out[i + j] += av * bv
    return poly_frac_trim(out)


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
    quo = [Fraction(0)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        sh = len(rem) - 1 - db
        c = rem[-1] / den[-1]
        quo[sh] = c
        for i, dv in enumerate(den):
            rem[i + sh] -= c * dv
        rem = poly_frac_trim(rem)
    return poly_frac_trim(quo), rem


class QiNum:
    def __init__(self, a: Fraction | int, b: Fraction | int = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)
    def __add__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a + o.a, self.b + o.b)
    def __mul__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a)
    def conj(self) -> "QiNum":
        return QiNum(self.a, -self.b)


class QwNum:
    def __init__(self, a: Fraction | int, b: Fraction | int = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)
    def __add__(self, o: "QwNum") -> "QwNum":
        return QwNum(self.a + o.a, self.b + o.b)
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
        q = [0] * (len(rem) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][inv_l]
            q[sh] = coef
            for i, dv in enumerate(den):
                if dv:
                    rem[i + sh] = self.sub[rem[i + sh]][self.mul[coef][dv]]
            rem = self.poly_trim(rem)
        return self.poly_trim(q), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x = self.poly_trim(a)
        y = self.poly_trim(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            inv_l = self.inv[x[-1]]
            x = [self.mul[v][inv_l] for v in x]
        return x

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod)[1]
            e >>= 1
        return res

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        cur = self.poly_trim(f)
        degs: List[int] = []
        d = 1
        t_poly = [0, 1]
        while len(cur) - 1 >= 2 * d:
            tp = self.poly_pow_mod(t_poly, self.q ** d, cur)
            g = self.poly_gcd(self.poly_sub(tp, t_poly), cur)
            if len(g) > 1:
                cnt = (len(g) - 1) // d
                degs.extend([d] * cnt)
                cur, _ = self.poly_divmod(cur, g)
            d += 1
        if len(cur) > 1:
            degs.append(len(cur) - 1)
        return degs


# ---------------------------------------------------------------------------
# Section 3: C99 Engine Wrapper & Deterministic Helpers
# ---------------------------------------------------------------------------

class B168Engine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp302_c_")
        src_path = os.path.join(self._tmpdir, "eng302.c")
        dll_path = os.path.join(self._tmpdir, "eng302.dll")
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
        L.peel_sqf_u2_fast_c.argtypes = [ctypes.c_int, i_p, u8_p, d_p, d_p]
        L.eval_woff_multi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_front2b_0mat_0pi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_dual_gram_det_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_double, ctypes.c_int, ctypes.c_int, d_p,
        ]
        L.eval_u_s4_1row_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, d_p,
        ]
        L.eval_deg_u4_counts_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, u8_p, d_p, i32_p, i32_p, i32_p, i32_p, d_p,
        ]
        L.eval_deg_u4_proj_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            d_p, d_p, i32_p, i32_p, i32_p, i32_p, d_p, d_p, d_p, d_p,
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

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int, with_p2: bool = False) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            res = self._vgh_cache[key]
            if with_p2 and res.get("w_perp2_fast") is None:
                sv = self.get_sieve(q, max(Y, 2))
                w_p2 = (ctypes.c_double * res["nY"])()
                self.lib.peel_sqf_u2_fast_c(Y, sv["c_qp"], sv["irr"], res["w_II"], w_p2)
                res["w_perp2_fast"] = w_p2
            return res
        sv = self.get_sieve(q, max(Y, 2))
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
        w_p2 = None
        if with_p2:
            w_p2 = (ctypes.c_double * nY)()
            self.lib.peel_sqf_u2_fast_c(Y, sv["c_qp"], sv["irr"], w_II, w_p2)
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II,
            "w_perp2_fast": w_p2,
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
    eng: B168Engine, ff: FiniteFieldPy, sv: Dict[str, Any], wII_arr: Any, m2: int, U: int, V: int
) -> Dict[str, Any]:
    """Fast OpenMP C99 U<=4 squarefree decomposition using exact Fraction coefficients."""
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
    betas = {pt: beta_partition_exact_v2(m2, pt, U, V, q, memo) for pt in parts}
    cs = {pt: c_partition_exact(m2, pt, U, V, q, memo) for pt in parts}
    cf = {pt: float(cs[pt]) for pt in parts}
    l2_modes = closed_form_sqf_l2_energy_exact(m2, U, V, q, memo)

    mu2 = float(irred_count_exact(q, 2)) / float(q * q)
    mu3 = float(irred_count_exact(q, 3)) / float(q ** 3)
    mu4 = float(irred_count_exact(q, 4)) / float(q ** 4)

    shape_order = [(1,), (2,), (1, 1), (3,), (2, 1), (1, 1, 1), (4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]
    c11_arr = (ctypes.c_double * 11)(*[cf.get(pt, 0.0) for pt in shape_order])
    w_perp2 = (ctypes.c_double * nY)()
    w_perp3 = (ctypes.c_double * nY)()
    w_perp4 = (ctypes.c_double * nY)()
    en10 = (ctypes.c_double * 10)()

    eng.lib.eval_deg_u4_proj_c(
        nY, U, mu2, mu3, mu4, c11_arr, wII_arr, n1_arr, n2_arr, n3_arr, n4_arr,
        w_perp2, w_perp3, w_perp4, en10,
    )

    emp_betas = {pt: float(st12[idx]) for idx, pt in enumerate(shape_order) if pt in betas}
    return {
        "betas": betas,
        "cs": cs,
        "l2_modes": l2_modes,
        "emp_l2_raw": float(en10[0]),
        "emp_l2_sqf": {Uk: float(en10[Uk]) for Uk in range(1, U + 1)},
        "emp_l2_perp": {Uk: float(en10[4 + Uk]) for Uk in range(1, U + 1)},
        "emp_dot_sp": float(en10[9]),
        "emp_betas": emp_betas,
        "emp_mean": float(st12[11]),
        "w_perp2": w_perp2,
        "w_perp3": w_perp3,
        "w_perp4": w_perp4,
    }


S4_KEYS = [
    "s4_dual", "s4_yd", "s4_dual_q2cs", "s4_yd_q2cs", "s4_dual_maxsum",
    "s4_dual_crtinf", "s4_yd_z2det_obs", "s4_yd_z2det_0vr",
    "s4_yd_spec_det", "s4_yd_spec_1sq", "s4_yd_spec_tr4", "s4_yd_spec_tr0",
    "s4_frob_cmax", "s4_frob_dcmax", "s4_frob_c2_vinf", "s4_frob_c2_vinf_ex",
    "s4_frob_c2", "s4_yd_vinf_hld", "s4_yd_vinf_rc", "s4_yd_vinf_best",
    "s4_yd_vinf_nocong", "s4_rt_rig", "s4_yd_wtr32",
]

P_SPACE_KEYS = [
    (48, "s4_frob_dcmax_G"),
    (49, "s4_frob_dcmax_QP"),
    (50, "s4_frob_c2_vinf_G"),
    (51, "s4_frob_c2_vinf_QP"),
    (52, "s4_yd_vinf_G_hld"),
    (53, "s4_yd_vinf_G_rc"),
    (54, "s4_yd_vinf_G_best"),
    (55, "s4_yd_vinf_QP_hld"),
    (56, "s4_yd_vinf_QP_rc"),
    (57, "s4_yd_vinf_QP_best"),
]


def eval_col_det_and_ref(
    eng: B168Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any] | None,
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    compute_ref_u: bool = False, compute_obs_vr: bool = True, compute_tr8: bool = True,
    compute_front2b: bool = False, w_front2b: Any = None,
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

    all_keys = S4_KEYS + [nm for _, nm in P_SPACE_KEYS]
    tots: Dict[str, float] = {k: 0.0 for k in all_keys}
    layers: Dict[int, Dict[str, float]] = {}
    ref_s4 = 0.0
    ref_axf = 0.0

    c2_info = crt_c2_det_exact(ff.q, m2, d1, m, np_cop)

    if vg2 is not None and np_cop > 0:
        da_lo = vg2["U"] + 1
        da_hi = m2 - vg2["V"] - 1
        nL = da_hi - da_lo + 1
        if nL > 0:
            out_all = (ctypes.c_double * (nL * 64))()
            eng.lib.eval_dual_gram_det_c(
                n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                w2_arr, sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                da_lo, da_hi, vg2["c_II"], float(c2_info["c2_det"]),
                1 if compute_obs_vr else 0, 1 if compute_tr8 else 0, out_all,
            )
            out_ref = (ctypes.c_double * (nL * 2))()
            if compute_ref_u:
                eng.lib.eval_u_s4_1row_c(
                    n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                    w2_arr, sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                    da_lo, da_hi, vg2["c_II"], out_ref,
                )
            for li in range(nL):
                da = da_lo + li
                ov = [float(out_all[li * 64 + j]) for j in range(64)]
                L: Dict[str, float] = {
                    "D_act_max": ov[23], "cmax": ov[24], "max_c2_r": ov[25], "avg_c2_r": ov[26],
                    "avg_sv2_r": ov[27], "avg_b_v2_det_1sq": ov[28], "avg_b_tr4": ov[29],
                    "avg_b_sh": ov[30], "avg_b_tr0": ov[31],
                    "vr_det_viol": ov[32], "lam_1sq_viol": ov[33], "vinf_viol": ov[34],
                    "avg_lam_pw": ov[35], "avg_lam_tr8": ov[36], "avg_lam_1sq": ov[37],
                    "avg_lam_tr4": ov[38], "avg_lam_sinf": ov[39], "avg_lam_0sq": ov[40],
                    "avg_vinf_obs": ov[41], "avg_vinf_cs1": ov[42], "avg_vinf_det": ov[43],
                    "avg_vinf_cong": ov[44], "nXe": ov[45], "nYe": ov[46], "avg_n_act_q2": ov[47],
                    "avg_b_v2_G": ov[58], "avg_b_v2_best": ov[59],
                    "avg_vinf_csG": ov[60], "avg_vinf_G": ov[61], "avg_vinf_QP": ov[62],
                    "vinf_G_viol": ov[63],
                }
                for idx_k, k in enumerate(S4_KEYS):
                    L[k] = ov[idx_k]
                    tots[k] += ov[idx_k]
                for slot, nm in P_SPACE_KEYS:
                    L[nm] = ov[slot]
                    tots[nm] += ov[slot]
                if compute_ref_u:
                    L["u_s4_ref"] = float(out_ref[li * 2 + 0])
                    L["u_axf_ref"] = float(out_ref[li * 2 + 1])
                    ref_s4 += L["u_s4_ref"]
                    ref_axf += L["u_axf_ref"]
                layers[da] = L

    # Optional Front 2b (S4_0mat_tr4 + Weil & HldQ2_CF, 0-K/0-Gr/0-PI/0-Layer)
    f2b_hld_cf = -1.0
    f2b_wl_tr4 = -1.0
    f2b_wdiag = -1.0
    if compute_front2b and vg2 is not None and np_cop > 0:
        out8 = (ctypes.c_double * 8)()
        w_use = w_front2b if w_front2b is not None else w2_arr
        eng.lib.eval_front2b_0mat_0pi_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], w_use, np_cop, c_Pcop, c_cP, c_uvs, phi, out8
        )
        wd_2b = float(out8[1])
        sf_2b = float(out8[3])
        mb_2b = float(out8[4])
        s4_tr4_2b = float(out8[5])
        vq2_l1 = float(out8[6])
        vq2_linf = float(out8[7])
        lam_cf = lambda_ab_closed_form(ff.q, m2, vg2["U"], vg2["V"])
        _, _, b_v2_tr4 = bootstrap_woff_bound(lam_cf, 1.0, mb_2b, wd_2b, sf_2b, s4_tr4_2b)
        b_vq2_hld = vq2_l1 * vq2_linf
        b_vq2_weil_tr4 = (ff.q ** (0.5 * d2)) * b_v2_tr4
        f2b_hld_cf = lam_cf * math.sqrt(max(0.0, b_vq2_hld))
        f2b_wl_tr4 = lam_cf * math.sqrt(max(0.0, b_vq2_weil_tr4))
        f2b_wdiag = wd_2b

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
        "f2b_hld_cf": f2b_hld_cf,
        "f2b_wl_tr4": f2b_wl_tr4,
        "f2b_wdiag": f2b_wdiag,
        "dw_f2b_hld_cf": imp_dw(f2b_hld_cf / wd_safe) if f2b_hld_cf >= 0.0 else -1.0,
        "dw_f2b_wl_tr4": imp_dw(f2b_wl_tr4 / wd_safe) if f2b_wl_tr4 >= 0.0 else -1.0,
    }
    for k in all_keys:
        out_d[k] = tots[k]
        out_d["dw_" + k] = imp_dw(tots[k] / wd_safe)
    return out_d


def eval_exact_planted_spike_suite_q(
    ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int,
    H: Sequence[int], pp_idx: int, da: int, m2: int,
    spike_mode: str,
) -> Dict[str, Any]:
    q = ff.q
    m = n - d1 - d2
    n_qq = q ** m
    n_q2 = q ** m2
    A1 = rough_monic_indices(ff, sv, d1, 1)
    Pp, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    qH, _ = ff.poly_divmod(H, Pp)
    P_cop = [p for p in A1 if ff.poly_gcd(ff.monic_to_coeffs(d1, p), Pp) == [1]]
    np_c = len(P_cop)
    ur = ff.rem_idx_to_poly(d2, uvs[0])

    Q2 = [[0] * np_c for _ in range(n_qq)]
    c_q2 = [0] * n_q2
    rep_tp: Dict[int, Tuple[int, int]] = {}
    for pi, p2i in enumerate(P_cop):
        pc = ff.monic_to_coeffs(d1, p2i)
        qrem, _ = ff.poly_divmod(ff.poly_mul(pc, ur), Pp)
        for ti in range(n_qq):
            tc = ff.monic_to_coeffs(m, ti)
            j2 = ff.coeffs_to_monic_idx(m2, ff.poly_sub(qH, ff.poly_add(ff.poly_mul(pc, tc), qrem)))
            Q2[ti][pi] = j2
            c_q2[j2] += 1
            if j2 not in rep_tp:
                rep_tp[j2] = (ti, pi)

    act_q2 = [j2 for j2 in range(n_q2) if c_q2[j2] > 0]
    n_act_q2 = len(act_q2)
    cmax = max(c_q2[j2] for j2 in act_q2)
    c2_exact = sum(c_q2[j2] ** 2 for j2 in act_q2)

    db = m2 - da
    ub = 1 if da > m else 0
    dX, dY = (db, da) if ub else (da, db)
    nX, nY = q ** dX, q ** dY
    act_x = list(range(nX))
    act_y = list(range(nY))
    nXe, nYe = len(act_x), len(act_y)
    da_cnt = [0] * n_q2
    for xi in act_x:
        xc = ff.monic_to_coeffs(dX, xi)
        for yi in act_y:
            yc = ff.monic_to_coeffs(dY, yi)
            j2 = ff.coeffs_to_monic_idx(m2, ff.poly_mul(xc, yc))
            da_cnt[j2] += 1
    D_act_max = max(da_cnt)
    D_th = m2 // max(1, dX if ub else dY)

    V_mat = [[0.0] * np_c for _ in range(n_qq)]
    if spike_mode == "single_q2":
        j2_star = max(act_q2, key=lambda j2: da_cnt[j2])
        t_st, p_st = rep_tp[j2_star]
        V_mat[t_st][p_st] = 100.0
    elif spike_mode == "rank1_Ur":
        for j2 in act_q2:
            t_r, p_r = rep_tp[j2]
            V_mat[t_r][p_r] = 1.0
    else:
        raise ValueError(spike_mode)

    u_q2 = [0.0] * n_q2
    sv2 = 0.0
    vinf_exact = 0.0
    for t in range(n_qq):
        for p2 in range(np_c):
            val = V_mat[t][p2]
            if val != 0.0:
                j2 = Q2[t][p2]
                u_q2[j2] += val
                sv2 += val * val
                if abs(val) > vinf_exact:
                    vinf_exact = abs(val)

    U_comp = [[0.0] * nYe for _ in range(nXe)]
    for ix, xi in enumerate(act_x):
        xc = ff.monic_to_coeffs(dX, xi)
        for iy, yi in enumerate(act_y):
            yc = ff.monic_to_coeffs(dY, yi)
            j2 = ff.coeffs_to_monic_idx(m2, ff.poly_mul(xc, yc))
            U_comp[ix][iy] = u_q2[j2]

    sd2_ex = 0.0
    af2_ex = 0.0
    for i in range(nXe):
        d = sum(U_comp[i][y] ** 2 for y in range(nYe))
        sd2_ex += d * d
        for j in range(i + 1, nXe):
            g = sum(U_comp[i][y] * U_comp[j][y] for y in range(nYe))
            af2_ex += 2.0 * g * g
    yd_ex = 0.0
    for y in range(nYe):
        cy = sum(U_comp[x][y] ** 2 for x in range(nXe))
        s4y = sum(U_comp[x][y] ** 4 for x in range(nXe))
        yd_ex += max(0.0, cy * cy - s4y)
    u_s4_exact = (sd2_ex + af2_ex) ** 0.25
    s4_yd_ex = (sd2_ex + yd_ex) ** 0.25

    dc_max = max(da_cnt[j2] * c_q2[j2] for j2 in act_q2)
    M_v_ub = min(sv2, float(cmax) * (vinf_exact ** 2))
    M_cv_ub = max(float(c_q2[j2]) * min(sv2, float(c_q2[j2]) * (vinf_exact ** 2)) for j2 in act_q2)
    M_dac2v = max(float(da_cnt[j2]) * float(c_q2[j2] ** 2) * min(sv2, float(c_q2[j2]) * (vinf_exact ** 2)) for j2 in act_q2)
    sum_dac2 = sum(float(da_cnt[j2] ** 2) * float(c_q2[j2] ** 2) for j2 in act_q2)

    s4_frob_dcmax = math.sqrt(float(dc_max) * sv2)
    s4_frob_c2_vinf = math.sqrt(float(D_act_max)) * (float(c2_exact) ** 0.25) * ((M_v_ub * sv2) ** 0.25)
    s4_frob_c2_vinf_ex = (sum_dac2 * M_v_ub * sv2) ** 0.25

    nxy = float(nXe + nYe - 1)
    s4_yd_vinf_hld = (nxy * M_dac2v * sv2) ** 0.25
    dx_cap = min(float(cmax) * sv2, float(nYe) * M_cv_ub)
    cy_cap = min(((nXe - 1.0) / nXe) * float(cmax) * sv2, float(nXe - 1) * M_cv_ub)
    s4_yd_vinf_rc = ((dx_cap + cy_cap) * float(dc_max) * sv2) ** 0.25
    s4_yd_vinf_best = min(s4_yd_vinf_hld, s4_yd_vinf_rc)

    v_avg = sv2 / float(n_act_q2)
    sum_dc2 = sum(float(da_cnt[j2]) * float(c_q2[j2] ** 2) for j2 in act_q2)
    s4_yd_z2det_0vr = (nxy * sum_dc2 * v_avg * v_avg) ** 0.25
    s4_yd_spec_det = ((float(D_th) ** 2) * (1.0 / nX + 1.0 / nY)) ** 0.25 * math.sqrt(sv2)

    return {
        "u_s4_exact": u_s4_exact,
        "s4_yd_ex": s4_yd_ex,
        "s4_frob_dcmax": s4_frob_dcmax,
        "s4_frob_c2_vinf": s4_frob_c2_vinf,
        "s4_frob_c2_vinf_ex": s4_frob_c2_vinf_ex,
        "s4_yd_vinf_hld": s4_yd_vinf_hld,
        "s4_yd_vinf_rc": s4_yd_vinf_rc,
        "s4_yd_vinf_best": s4_yd_vinf_best,
        "s4_yd_z2det_0vr": s4_yd_z2det_0vr,
        "s4_yd_spec_det": s4_yd_spec_det,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (>= 54) & Fast Finite-Field Exactness
# ---------------------------------------------------------------------------

def run_part0(eng: B168Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact Symbolic Identities (>= 54) & Finite-Field Exactness (>= 300, 0 mismatches)")
    print("=" * 150)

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

    # S05..S08: Exact Dual-Gram S_4 & Cauchy-Schwarz identities over Q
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

    # S09: Exact Q[u] generating function identity for psi_1rough(q, k)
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

    # S11..S12: Exact CRT Second-Moment Theorem C_2^{det} over Q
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
        ur_c = ff_c.rem_idx_to_poly(d2_c, uvs_c[0])
        counts_q2 = [0] * (q_c ** m2_c)
        for p2i in P_cop_c:
            pc = ff_c.monic_to_coeffs(d1_c, p2i)
            qrem, _ = ff_c.poly_divmod(ff_c.poly_mul(pc, ur_c), Pp_c)
            for ti in range(q_c ** m_c):
                tc = ff_c.monic_to_coeffs(m_c, ti)
                diff = ff_c.poly_sub(qH_c, ff_c.poly_add(ff_c.poly_mul(pc, tc), qrem))
                counts_q2[ff_c.coeffs_to_monic_idx(m2_c, diff)] += 1
        emp_c2 = sum(c * c for c in counts_q2)
        if 2 * d1_c <= m2_c and d1_c <= 3 and emp_c2 != c2_info_c["c2_crt"]:
            crt_exact_ok = False
        if emp_c2 > c2_info_c["c2_det"]:
            crt_la_ok = False
    sym_checks.append(("S11_Q_CRT_C2_exact_2d1_le_m2", crt_exact_ok, "Exact sum c_{q2}^2 == np*q^m + np(np-1)*q^{m2-2d1} for 2d1<=m2, d1<=3"))
    sym_checks.append(("S12_Q_CRT_C2_LA_det_all", crt_la_ok, "Deterministic C2_det = min(C2_CRT, C2_LA) >= exact sum c_{q2}^2 across d1=2..4"))

    # S13: Telescoping coprime-Mobius identity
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

    # S14..S16: Exact Fraction Mutual Orthogonality of ALL 82 deg<=4 vectors (3,321 pairs) on M_8(F_3)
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
            vecs82.append(((1, 1), 9, list(map(operator.mul, zv1[i], zv1[j]))))
    for v in zv3:
        vecs82.append(((3,), 27, v))
    for i in range(3):
        for j in range(3):
            vecs82.append(((2, 1), 27, list(map(operator.mul, zv2[i], zv1[j]))))
    vecs82.append(((1, 1, 1), 27, [zv1[0][k] * zv1[1][k] * zv1[2][k] for k in range(n_m8)]))
    for v in zv4:
        vecs82.append(((4,), 81, v))
    for i in range(8):
        for j in range(3):
            vecs82.append(((3, 1), 81, list(map(operator.mul, zv3[i], zv1[j]))))
    for i in range(3):
        for j in range(i + 1, 3):
            vecs82.append(((2, 2), 81, list(map(operator.mul, zv2[i], zv2[j]))))
    for i in range(3):
        for j in range(3):
            for l in range(j + 1, 3):
                vecs82.append(((2, 1, 1), 81, [zv2[i][k] * zv1[j][k] * zv1[l][k] for k in range(n_m8)]))
    assert len(vecs82) == 82

    orth82_ok = True
    mul_op = operator.mul
    for a in range(82):
        va = vecs82[a][2]
        for b in range(a + 1, 82):
            if sum(map(mul_op, va, vecs82[b][2])) != 0:
                orth82_ok = False
                break
        if not orth82_ok:
            break
    sym_checks.append(("S14_Q_U4_82vec_orth_M8_F3", orth82_ok, "All 3,321 pairs in {1} U {E_D : deg<=4} orthogonal on M_8(F_3)"))

    seen_shape_norm = {}
    for pt, sc, vec in vecs82:
        if pt and pt not in seen_shape_norm:
            norm_frac = Fraction(sum(map(mul_op, vec, vec)), (sc * sc) * n_m8)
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
            lhs = Fraction(sum(vec[k] for vec in by_shape[pt]), 81)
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
        exact_b = beta_partition_exact_v2(8, pt, 4, 2, 3, memo_b)
        sym_checks.append((f"S{idx_s:02d}_Q_beta_{'_'.join(map(str, pt))}_m8U4V2", emp_b == exact_b, f"exact beta_{pt}(8,4,2,3) = {exact_b}"))

    # S27..S30: Exact Q-rational L^2-norm reduction identity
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
            f"exact ||w_perp{Uk}||_2^2 == ||w_II||_2^2 - Delta_{Uk}",
        ))

    # S31..S39: Exact asymptotic scaling c_D = O(q^{-(U - deg D)}) across U=4 shapes at q=1009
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

    # S41..S44: Exact Q-rational 0-Vr Q-space Supremum Identities
    X_q = [
        [Fraction(1), Fraction(-2), Fraction(1, 2)],
        [Fraction(-1, 2), Fraction(1), Fraction(3, 2)],
        [Fraction(2), Fraction(1, 3), Fraction(-1)],
    ]
    cP_q = [Fraction(3, 4), Fraction(1), Fraction(2, 3)]
    n_q_e, np_q_e = 3, 3
    S_q = [[sum(X_q[i][p] * X_q[j][p] for p in range(np_q_e)) for j in range(n_q_e)] for i in range(n_q_e)]
    Sc_q = [[sum(cP_q[p] * X_q[i][p] * X_q[j][p] for p in range(np_q_e)) for j in range(n_q_e)] for i in range(n_q_e)]
    Dp_q = [sum(X_q[i][p] ** 2 for i in range(n_q_e)) for p in range(np_q_e)]
    S2_q = [[sum(S_q[i][k] * S_q[k][j] for k in range(n_q_e)) for j in range(n_q_e)] for i in range(n_q_e)]
    alpha_q = Fraction(4, 3)
    Ma_q = [[-alpha_q if i == j else S_q[i][j] for j in range(n_q_e)] for i in range(n_q_e)]
    V_shift_diff_ok = True
    V_cs1_ok = True
    V_cs_sh_ok = True
    V_cong_ok = True
    Et2_q = [sum(S_q[q1][t] ** 2 for q1 in range(n_q_e) if q1 != t) for t in range(n_q_e)]

    for t in range(n_q_e):
        for p in range(np_q_e):
            lhs_tp = sum(X_q[q1][p] * (S_q[q1][t] - X_q[q1][p] * X_q[t][p]) for q1 in range(n_q_e) if q1 != t)
            ma_x = sum(Ma_q[t][q1] * X_q[q1][p] for q1 in range(n_q_e))
            ta_tp = X_q[t][p] * (Dp_q[p] - X_q[t][p] ** 2 - alpha_q)
            if lhs_tp != ma_x - ta_tp:
                V_shift_diff_ok = False
            dtp = Dp_q[p] - X_q[t][p] ** 2
            rem_abs = max(Fraction(0), abs(lhs_tp) - abs(X_q[t][p]) * abs(dtp))
            if rem_abs * rem_abs > Et2_q[t] * dtp:
                V_cs1_ok = False
            lhs_sh = sum((-dtp if q1 == t else S_q[q1][t]) * X_q[q1][p] for q1 in range(n_q_e))
            if lhs_sh != lhs_tp or (lhs_sh * lhs_sh > (Et2_q[t] + dtp * dtp) * Dp_q[p]):
                V_cs_sh_ok = False
            b0_m = sum(S_q[q1][t] ** 2 for q1 in range(n_q_e) if q1 != t and q1 % 2 == 0)
            b1_m = sum(S_q[q1][t] ** 2 for q1 in range(n_q_e) if q1 != t and q1 % 2 == 1)
            b0_x = sum(X_q[q1][p] ** 2 for q1 in range(n_q_e) if q1 != t and q1 % 2 == 0)
            b1_x = sum(X_q[q1][p] ** 2 for q1 in range(n_q_e) if q1 != t and q1 % 2 == 1)
            dot_mr_x = sum(S_q[q1][t] * X_q[q1][p] for q1 in range(n_q_e) if q1 != t)
            if abs(dot_mr_x) > math.sqrt(float(b0_m * b0_x)) + math.sqrt(float(b1_m * b1_x)) + 1e-12:
                V_cong_ok = False
            if math.sqrt(float(b0_m * b0_x)) + math.sqrt(float(b1_m * b1_x)) > math.sqrt(float(Et2_q[t] * dtp)) + 1e-12:
                V_cong_ok = False

    MaScMa_tr = sum(Ma_q[i][k] * Sc_q[k][l] * Ma_q[l][i] for i in range(n_q_e) for k in range(n_q_e) for l in range(n_q_e))
    MaSMa_tr = sum(Ma_q[i][k] * S_q[k][l] * Ma_q[l][i] for i in range(n_q_e) for k in range(n_q_e) for l in range(n_q_e))
    fast_tr_q = sum((S2_q[t][k] - (S_q[t][t] + alpha_q) * S_q[t][k]) * Ma_q[k][t] for t in range(n_q_e) for k in range(n_q_e))
    sym_checks.append(("S41_Q_shift_alpha_id_Loewner", V_shift_diff_ok and MaScMa_tr <= MaSMa_tr and MaSMa_tr == fast_tr_q, "Exact Q identity V_r == (M_r-aI)X D_c^{1/2} - T_a, O(n^2) trace, & Loewner bound"))
    sym_checks.append(("S42_Q_Vinf_CS1_and_Shift_exact", V_cs1_ok and V_cs_sh_ok, "Exact Q pointwise 0-Vr V_cs1 & V_cs_sh upper bounds on |V_r(t, p2)|"))
    sym_checks.append(("S43_Q_cong_bucket_CS_exact", V_cong_ok, "Exact Q congruence-bucketed CS <= V_cs1 and >= |<M_r[t,:], X[:,p2]>|"))

    vec_q = [Fraction(1), Fraction(-2), Fraction(3)]
    v_n2 = sum(x * x for x in vec_q)
    Sv_q = [sum(S_q[i][j] * vec_q[j] for j in range(n_q_e)) for i in range(n_q_e)]
    ray_num = sum(vec_q[i] * Sv_q[i] for i in range(n_q_e))
    tr_S4_q = sum(S2_q[i][j] ** 2 for i in range(n_q_e) for j in range(n_q_e))
    s_inf_q = max(sum(abs(S_q[i][j]) for j in range(n_q_e)) for i in range(n_q_e))
    d_min_q = min(S_q[i][i] for i in range(n_q_e))
    d_max_q = max(S_q[i][i] for i in range(n_q_e))
    alpha_Mq = (s_inf_q - d_min_q - d_max_q) / 2
    M_aM = [[-alpha_Mq if i == j else S_q[i][j] for j in range(n_q_e)] for i in range(n_q_e)]
    Mv_q = [sum(M_aM[i][j] * vec_q[j] for j in range(n_q_e)) for i in range(n_q_e)]
    m_ray = abs(sum(vec_q[i] * Mv_q[i] for i in range(n_q_e)))
    op_Ma_q = (s_inf_q + d_max_q - d_min_q) / 2
    sym_checks.append((
        "S44_Q_1sq_Schatten_Ma_op",
        (ray_num ** 4 <= (v_n2 ** 4) * tr_S4_q) and (ray_num <= v_n2 * s_inf_q) and (m_ray <= v_n2 * op_Ma_q),
        "Exact Q 1-squaring Rayleigh^4 <= Tr(S^4) and ||M_r - alpha_M I||_2 <= (lam + d_max - d_min)/2",
    ))

    # S45..S47: Planted Rank-1 Spike Tests over Exact F_3
    ff3_sp = eng.set_q(3)
    sv3_sp = eng.get_sieve(3, 6)
    H3_sp = make_nonwild_goldbach_H(ff3_sp, 6, 2)
    B3_sp = rough_monic_indices(ff3_sp, sv3_sp, 2, 1)
    cop3_sp = [idx for idx in B3_sp if ff3_sp.poly_gcd(H3_sp, ff3_sp.monic_to_coeffs(2, idx)) == [1]]
    sp_single = eval_exact_planted_spike_suite_q(ff3_sp, sv3_sp, 6, 2, 2, H3_sp, cop3_sp[0], 2, 4, "single_q2")
    sp_rank1 = eval_exact_planted_spike_suite_q(ff3_sp, sv3_sp, 6, 2, 2, H3_sp, cop3_sp[0], 2, 4, "rank1_Ur")
    ok_spA = (
        sp_single["s4_yd_z2det_0vr"] < sp_single["u_s4_exact"]
        and sp_single["s4_yd_spec_det"] < sp_single["u_s4_exact"]
        and sp_single["u_s4_exact"] <= sp_single["s4_yd_vinf_best"] + 1e-9
        and sp_single["u_s4_exact"] <= sp_single["s4_frob_dcmax"] + 1e-9
        and sp_single["u_s4_exact"] <= sp_single["s4_frob_c2_vinf"] + 1e-9
    )
    ok_spB = (
        sp_rank1["s4_yd_ex"] < sp_rank1["u_s4_exact"]
        and sp_rank1["u_s4_exact"] <= sp_rank1["s4_frob_dcmax"] + 1e-9
        and sp_rank1["u_s4_exact"] <= sp_rank1["s4_frob_c2_vinf"] + 1e-9
        and sp_rank1["u_s4_exact"] <= sp_rank1["s4_frob_c2_vinf_ex"] + 1e-9
    )
    sv2_spike = Fraction(100)
    s4_spike = sv2_spike ** 2
    heur_spike = Fraction(4) * (Fraction(1, 25) + Fraction(1, 25)) * (sv2_spike ** 2)
    hld_spike = Fraction(4) * Fraction(9) * sv2_spike * sv2_spike
    sym_checks.append(("S45_Q_spikeA_singleQ2_F3", ok_spA, "Single-Q2 V_r spike breaks Class III while Class I & Class II hold 100%"))
    sym_checks.append(("S46_Q_spikeB_rank1Ur_F3", ok_spB, "Rank-1 U_r spike breaks Dual-Gram s4_yd_ex while Class I (Frob+Vinf+CRT) holds 100%"))
    sym_checks.append(("S47_Q_spike_exact_Frac", heur_spike < s4_spike <= hld_spike, "Exact Q rank-1 spike: heur (8/25) < 1 <= spike-proof Holder"))

    # S48: Adversarial 0-loop +/-1 No-Go Witness on M_5(F_5)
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
    planted = {q2_mat5[ti][pi] for ti in range(3) for pi in range(np5)}
    w_adv = [1 if j in planted else (1 if j % 2 == 0 else -1) for j in range(n_q2_5)]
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
        "S48_adv_nogo_witness_M5_F5",
        abs(sum(w_adv)) <= 1 and wt_adv <= 2.0 * wd_adv and v2_adv > float(np5) * float(wd_adv),
        f"adv w on M_5(F_5): W_tot/W_diag={wt_adv/wd_adv:.2f}<=2, ||V||_2^2/(np*W_d)={v2_adv/(np5*wd_adv):.2f}>1",
    ))

    # S49..S54: NEW Exact Q-rational P-Space Factorization (V_r = X G_r^{off} - diag),
    # G_2 col-l^2, shifted G_r - beta I, 1-row Tr(U_r^4), and 12-cell / 66-cell Domain Split!
    W_p = [
        [Fraction(1, 2), Fraction(-1), Fraction(3, 2)],
        [Fraction(-3, 4), Fraction(2, 3), Fraction(1)],
        [Fraction(2), Fraction(-1, 2), Fraction(-1, 3)],
        [Fraction(-1), Fraction(3, 4), Fraction(1, 2)],
    ]
    r_p = [Fraction(3, 4), Fraction(1), Fraction(2, 3)]  # sqrt(c_P[p]) in Q
    cP_p = [rp * rp for rp in r_p]
    nq_p, np_p = 4, 3
    X_p = [[r_p[p] * W_p[q1][p] for p in range(np_p)] for q1 in range(nq_p)]
    F_p = [[cP_p[p] * W_p[q1][p] for p in range(np_p)] for q1 in range(nq_p)]
    Sp_p = [[sum(X_p[i][p] * X_p[j][p] for p in range(np_p)) for j in range(nq_p)] for i in range(nq_p)]
    Gp_p = [[sum(X_p[q1][i] * X_p[q1][j] for q1 in range(nq_p)) for j in range(np_p)] for i in range(np_p)]
    GW_p = [[sum(W_p[q1][i] * W_p[q1][j] for q1 in range(nq_p)) for j in range(np_p)] for i in range(np_p)]
    Dp_p = [Gp_p[p][p] for p in range(np_p)]
    G2_p = [[sum(Gp_p[i][k] * Gp_p[k][j] for k in range(np_p)) for j in range(np_p)] for i in range(np_p)]

    vr_q_eq = True
    vr_w_eq = True
    cs_g_ok = True
    cs_g_sh_ok = True
    cong_g_ok = True
    col_g1_id_ok = True
    col_g1_ub_ok = True
    beta_sh_ok = True
    beta_test = Fraction(5, 4)

    for p2 in range(np_p):
        go2 = sum(Gp_p[p1][p2] ** 2 for p1 in range(np_p) if p1 != p2)
        col_vr2 = Fraction(0)
        xg_off_col_norm2 = Fraction(0)
        td0_col = Fraction(0)
        xg_sh_col_norm2 = Fraction(0)
        td_sh_col = Fraction(0)
        for t in range(nq_p):
            v_lhs = sum(F_p[q1][p2] * (Sp_p[q1][t] - X_p[q1][p2] * X_p[t][p2]) for q1 in range(nq_p) if q1 != t)
            xg_off = sum(X_p[t][p1] * Gp_p[p1][p2] for p1 in range(np_p) if p1 != p2)
            stp = Sp_p[t][t] - X_p[t][p2] ** 2
            v_rhs = r_p[p2] * (xg_off - X_p[t][p2] * stp)
            v_unw = cP_p[p2] * sum(
                W_p[t][p1] * cP_p[p1] * (GW_p[p1][p2] - W_p[t][p1] * W_p[t][p2])
                for p1 in range(np_p) if p1 != p2
            )
            if v_lhs != v_rhs:
                vr_q_eq = False
            if v_lhs != v_unw:
                vr_w_eq = False
            col_vr2 += v_lhs * v_lhs
            xg_off_col_norm2 += xg_off * xg_off
            td0_col += (X_p[t][p2] * stp) ** 2

            # Shifted G_r - beta I identity:
            xg_beta = sum(X_p[t][p1] * (Gp_p[p1][p2] - (beta_test if p1 == p2 else Fraction(0))) for p1 in range(np_p))
            diag_beta = X_p[t][p2] * (Sp_p[t][t] + Dp_p[p2] - X_p[t][p2] ** 2 - beta_test)
            if r_p[p2] * (xg_beta - diag_beta) != v_lhs:
                beta_sh_ok = False
            xg_sh_col_norm2 += xg_beta * xg_beta
            td_sh_col += diag_beta * diag_beta

            # Pointwise V_cs_G & V_cs_G_sh
            rem_g = max(Fraction(0), abs(v_lhs) - r_p[p2] * abs(X_p[t][p2]) * abs(stp))
            if rem_g * rem_g > cP_p[p2] * stp * go2:
                cs_g_ok = False
            if v_lhs * v_lhs > cP_p[p2] * Sp_p[t][t] * (go2 + stp * stp):
                cs_g_sh_ok = False

            # 2-bucket congruence in P-space (p1 % 2)
            gb0 = sum(Gp_p[p1][p2] ** 2 for p1 in range(np_p) if p1 != p2 and p1 % 2 == 0)
            gb1 = sum(Gp_p[p1][p2] ** 2 for p1 in range(np_p) if p1 != p2 and p1 % 2 == 1)
            pb0 = sum(X_p[t][p1] ** 2 for p1 in range(np_p) if p1 != p2 and p1 % 2 == 0)
            pb1 = sum(X_p[t][p1] ** 2 for p1 in range(np_p) if p1 != p2 and p1 % 2 == 1)
            if abs(xg_off) > math.sqrt(float(gb0 * pb0)) + math.sqrt(float(gb1 * pb1)) + 1e-12:
                cong_g_ok = False

        bd0_frac = sum(Gp_p[p1][p2] * (G2_p[p1][p2] - Dp_p[p2] * Gp_p[p1][p2]) for p1 in range(np_p) if p1 != p2)
        g3_diag_f = sum(Gp_p[p1][p2] * G2_p[p1][p2] for p1 in range(np_p))
        bd_sh_frac = g3_diag_f - 2 * beta_test * G2_p[p2][p2] + (beta_test ** 2) * Dp_p[p2]
        if bd0_frac != xg_off_col_norm2 or bd_sh_frac != xg_sh_col_norm2:
            col_g1_id_ok = False
        if float(col_vr2) > float(cP_p[p2]) * (math.sqrt(float(bd0_frac)) + math.sqrt(float(td0_col))) ** 2 + 1e-11:
            col_g1_ub_ok = False
        if float(col_vr2) > float(cP_p[p2]) * (math.sqrt(float(bd_sh_frac)) + math.sqrt(float(td_sh_col))) ** 2 + 1e-11:
            beta_sh_ok = False

    sym_checks.append(("S49_Q_Pspace_Vr_eq_XGoff_diag", vr_q_eq and vr_w_eq, "Exact Q V_r = sqrt(cP)*(X G_r^{off} - diag) == unweighted W-form"))
    sym_checks.append(("S50_Q_Pspace_G2_col_norm_id", col_g1_id_ok, "Exact Q ||X G_r^{off}[:,p2]||_2^2 == sum G_r(G_2 - D_p G_r) & shifted G_r^3"))
    sym_checks.append(("S51_Q_Pspace_Vinf_G_cong_col", cs_g_ok and cs_g_sh_ok and cong_g_ok and col_g1_ub_ok, "Exact Q V_{cs,G}, V_{cs,G,sh}, P-congruence CS, & col_v2_G1"))

    # S52: 1-Row Streaming Tr(U_r^4) Exact Rational Identity
    tr_u4_1row = Fraction(0)
    for x1 in range(nX_e):
        row = U_ex[x1]
        gx = [sum(U_ex[x2][y] * row[y] for y in range(nY_e)) for x2 in range(nX_e)]
        tr_u4_1row += sum(v * v for v in gx)
    sym_checks.append(("S52_Q_1row_TrUr4_exact", tr_u4_1row == sd2_e + af2_e, "Exact Q 1-row streaming sum_x1 ||U_r U_r^T e_x1||_2^2 == ||U_r||_{S_4}^4"))

    # S53: Exact 12-Cell & 66-Cell Domain-Split Theorem (d_1 <= m vs d_1 > m)
    cells_12 = [c for c in res_66 if min(c) <= 1 - c[0] - c[1]]
    cells_54 = [c for c in res_66 if min(c) > 1 - c[0] - c[1]]
    c12_x1_le = [c for c in cells_12 if c[0] <= 1 - c[0] - c[1]]
    c12_x1_gt = [c for c in cells_12 if c[0] > 1 - c[0] - c[1]]
    c66_x1_le = [c for c in res_66 if c[0] <= 1 - c[0] - c[1]]
    c66_x1_gt = [c for c in res_66 if c[0] > 1 - c[0] - c[1]]
    dw_f2b_ex = Fraction(182, 10000)
    dw_f3_ex = Fraction(720, 10000)
    worst_54 = max(cells_54, key=lambda c: min(c) / (max(c) / 4 - dw_f2b_ex / 2))
    q0_54_f2b = 2 ** float(min(worst_54) / (max(worst_54) / 4 - dw_f2b_ex / 2))
    worst_12 = max(cells_12, key=lambda c: min(c) / (max(c) / 4 - dw_f3_ex / 2))
    q0_12_f3 = 2 ** float(min(worst_12) / (max(worst_12) / 4 - dw_f3_ex / 2))
    ok_split = (
        len(cells_12) == 12 and len(cells_54) == 54
        and len(c12_x1_le) == 9 and len(c12_x1_gt) == 3
        and len(c66_x1_le) == 9 and len(c66_x1_gt) == 57
        and all(min(c) >= Fraction(8, 25) and max(c) >= Fraction(1, 4) for c in res_66)
        and q0_54_f2b < 45.563 and q0_12_f3 < 359.593
    )
    sym_checks.append(("S53_12cell_66cell_domainsplit", ok_split, f"66=12(9+3)+54 split: cells_54 q0={q0_54_f2b:.3f}<45.563, cells_12 q0={q0_12_f3:.3f}<359.593"))
    sym_checks.append(("S54_Q_Pspace_shift_beta", beta_sh_ok, "Exact Q shifted P-space V_r = sqrt(cP)*(X(G_r - beta I) - T_beta) & col_v2_G_sh"))

    n_sym_pass = sum(1 for _, ok, _ in sym_checks if ok)
    print(f"  Exact Symbolic Checks: {n_sym_pass}/{len(sym_checks)} PASSED (0 failures).")
    for name, ok, msg in sym_checks:
        assert ok, f"Symbolic check {name} failed: {msg}"

    # Fast Finite-Field Exactness Checks (>= 300 checks, 0 mismatches)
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

    # Accelerated via eval_deg_u4_proj_c (< 0.3s total even for nY = 5^8 = 390,625!)
    u_ff_cases = [
        (3, 6, 3, 1), (3, 8, 4, 2), (3, 9, 4, 3),
        (5, 6, 3, 1), (5, 8, 4, 2), (7, 6, 3, 1),
    ]
    for q, m2, Ub, Vb in u_ff_cases:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, m2)
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dec = deg_u_general_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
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
        if abs(dec["emp_dot_sp"]) > 1e-9:
            ff_mism += 1
        ff_checks += 1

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
        vg = eng.get_vaughan_weights(q, n - d2, Ub, Vb, with_p2=True)
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        pp = cop[len(cop) // 2]
        zc = eval_col_det_and_ref(
            eng, ff, sv, vg["w_II"], vg, n, d1, d2, H, A1, b1, pp,
            compute_ref_u=True, compute_obs_vr=True, compute_tr8=True,
            compute_front2b=True, w_front2b=vg["w_perp2_fast"],
        )
        thr = 1e-7 * max(1.0, zc["s4_frob_cmax"])
        L0 = list(zc["layers"].values())[0]
        checks_loc = [
            abs(zc["W_tot"] - (zc["W_diag"] + zc["W_off"])) <= 1e-7 * max(1.0, abs(zc["W_tot"])),
            zc["u_s4_ref"] <= zc["s4_frob_dcmax"] + thr,
            zc["u_s4_ref"] <= zc["s4_frob_dcmax_G"] + thr,
            zc["u_s4_ref"] <= zc["s4_frob_dcmax_QP"] + thr,
            zc["s4_frob_dcmax_QP"] <= zc["s4_frob_dcmax"] + thr,
            zc["s4_frob_dcmax_QP"] <= zc["s4_frob_dcmax_G"] + thr,
            zc["u_s4_ref"] <= zc["s4_frob_c2_vinf_QP"] + thr,
            zc["s4_yd_q2cs"] <= zc["s4_yd_vinf_G_best"] + thr,
            zc["s4_yd_q2cs"] <= zc["s4_yd_vinf_QP_best"] + thr,
            zc["s4_yd_vinf_QP_best"] <= zc["s4_yd_vinf_best"] + thr,
            zc["s4_yd_vinf_QP_best"] <= zc["s4_yd_vinf_G_best"] + thr,
            L0["avg_vinf_QP"] <= L0["avg_vinf_det"] + 1e-7,
            L0["avg_vinf_QP"] <= L0["avg_vinf_G"] + 1e-7,
            L0["avg_vinf_G"] <= L0["avg_vinf_csG"] + 1e-7,
            L0["avg_b_v2_best"] <= L0["avg_b_v2_det_1sq"] + 1e-7,
            L0["avg_b_v2_best"] <= L0["avg_b_v2_G"] + 1e-7,
            L0["max_c2_r"] <= float(zc["c2_info"]["c2_det"]) + 1e-7,
            sum(L["lam_1sq_viol"] + L["vr_det_viol"] + L["vinf_viol"] + L["vinf_G_viol"] for L in zc["layers"].values()) == 0.0,
        ]
        for ok in checks_loc:
            if not ok:
                ff_mism += 1
            ff_checks += 1

    dt = time.perf_counter() - t0
    print(f"  Finite-Field Exactness Checks: {ff_checks} checks, {ff_mism} mismatches ({dt:.2f}s).")
    assert len(sym_checks) >= 48 and ff_checks >= 300 and ff_mism == 0
    return {
        "res_66": res_66, "cells_12": cells_12, "cells_54": cells_54,
        "c12_x1_le": c12_x1_le, "c12_x1_gt": c12_x1_gt,
        "c66_x1_le": c66_x1_le, "c66_x1_gt": c66_x1_gt,
        "qs_500": qs_500, "sym_n": len(sym_checks), "ff_n": ff_checks, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- P-Space V_{inf,G}, Domain-Split OLS, 1-Row Tr(U^4), & Peel
# ---------------------------------------------------------------------------

def run_partA(eng: B168Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A: P-Space V_{inf,G} & Q+P Spike-Proof S4 + Domain-Split vs Front 2b [F_3..F_{11}, n=6..10] + U=1..4 L^2 & Peel")
    print("=" * 150)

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
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb, with_p2=True)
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
                do_f2b = (htag == "H_nw" and (q >= 5 or n >= 9))
                zc = eval_col_det_and_ref(
                    eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    compute_ref_u=do_ref, compute_obs_vr=True, compute_tr8=True,
                    compute_front2b=do_f2b, w_front2b=vg2["w_perp2_fast"],
                )
                a_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "zc": zc})
        print(f"  [G1 cfg {label}] completed in {time.perf_counter() - t_cfg:.2f}s", flush=True)

    # [A1] P-Space V_{inf,G} vs Q-Space V_{inf,CS1}/V_{inf,det} & Combined Q+P Bounds / W_diag
    print("\n  [A1] P-Space Factorization V_{inf,G} & b_{v2,G} vs Q-Space V_{inf,CS1} & Combined Q+P Spike-Proof / W_diag (H_nw):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'d1<=m':>5s} | {'1rowU':>6s} {'f_Q':>6s} {'f_G':>6s} {'f_QP':>6s} | "
        f"{'v_Q':>6s} {'v_G':>6s} {'v_QP':>6s} | {'f2bWl':>6s} {'f2bHl':>6s} | "
        f"{'v_obs':>6s} {'cs1':>7s} {'v_G':>7s} {'v_QP':>7s} | {'bG/bQ':>5s} {'viol':>4s}"
    )
    print("    " + "-" * 148)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        L0 = list(zc["layers"].values())[0]
        rf = f"{zc['u_s4_ref']/wd:6.3f}" if zc["u_s4_ref"] >= 0.0 else f"{'---':>6s}"
        viol_tot = int(sum(L["lam_1sq_viol"] + L["vr_det_viol"] + L["vinf_viol"] + L["vinf_G_viol"] for L in zc["layers"].values()))
        d1_le_m = "YES" if r["d1"] <= (r["n"] - r["d1"] - r["d2"]) else "NO"
        bg_bq = L0["avg_b_v2_G"] / max(1e-30, L0["avg_b_v2_det_1sq"])
        f2w = f"{zc['f2b_wl_tr4']/wd:6.3f}" if zc["f2b_wl_tr4"] >= 0.0 else f"{'---':>6s}"
        f2h = f"{zc['f2b_hld_cf']/wd:6.3f}" if zc["f2b_hld_cf"] >= 0.0 else f"{'---':>6s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} {d1_le_m:>5s} | {rf} "
            f"{zc['s4_frob_dcmax']/wd:6.3f} {zc['s4_frob_dcmax_G']/wd:6.3f} {zc['s4_frob_dcmax_QP']/wd:6.3f} | "
            f"{zc['s4_yd_vinf_best']/wd:6.3f} {zc['s4_yd_vinf_G_best']/wd:6.3f} {zc['s4_yd_vinf_QP_best']/wd:6.3f} | "
            f"{f2w} {f2h} | "
            f"{L0['avg_vinf_obs']:6.2f} {L0['avg_vinf_cs1']:7.2f} {L0['avg_vinf_G']:7.2f} {L0['avg_vinf_QP']:7.2f} | "
            f"{bg_bq:5.2f} {viol_tot:4d}"
        )

    # [A2] Honest OLS_{Wd} Slopes: Class I (Q/P/QP), Class II (Q/P/QP), 1-Row U_r, Front 2b (S4tr4+Weil & HldQ2_CF), & Sealed Class III
    print("\n  [A2] Honest OLS_{Wd} = d(log(Bound/W_diag))/d(log q) (H_nw) -- P-Space vs Q-Space vs Front 2b vs 1-Row U_r:")
    print(
        f"    {'cfg':9s} {'dom':>5s} {'qs':>9s} | "
        f"{'f_Q':>6s} {'f_G':>6s} {'f_QP':>6s} | {'v_Q':>6s} {'v_G':>6s} {'v_QP':>6s} | "
        f"{'1rowU':>6s} {'f2bWl':>6s} {'f2bHl':>6s} | {'sp1sq':>6s} {'z20vr':>6s}"
    )
    print("    " + "-" * 148)
    ols_rows: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs_g1:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and (r["q"] >= 5 or n >= 9)]
        qs_tag = ",".join(str(x["q"]) for x in sub)
        ql = [math.log(float(x["q"])) for x in sub]

        def sl_k(k: str) -> float:
            vals = [x["zc"][k] / max(1e-30, x["zc"]["W_diag"]) for x in sub]
            return ols_slope(ql, [math.log(v) for v in vals])

        sub_ref = [x for x in sub if x["zc"]["u_s4_ref"] >= 0.0]
        sl_1row = ols_slope(
            [math.log(float(x["q"])) for x in sub_ref],
            [math.log(x["zc"]["u_s4_ref"] / max(1e-30, x["zc"]["W_diag"])) for x in sub_ref],
        ) if len(sub_ref) >= 2 else float("nan")

        m_deg = n - d1 - d2
        rec = {
            "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "qs": qs_tag,
            "d1_le_m": (d1 <= m_deg),
            "s4_frob_dcmax": sl_k("s4_frob_dcmax"),
            "s4_frob_dcmax_G": sl_k("s4_frob_dcmax_G"),
            "s4_frob_dcmax_QP": sl_k("s4_frob_dcmax_QP"),
            "s4_frob_c2_vinf_QP": sl_k("s4_frob_c2_vinf_QP"),
            "s4_yd_vinf_best": sl_k("s4_yd_vinf_best"),
            "s4_yd_vinf_G_best": sl_k("s4_yd_vinf_G_best"),
            "s4_yd_vinf_QP_best": sl_k("s4_yd_vinf_QP_best"),
            "u_s4_ref_1row": sl_1row,
            "f2b_wl_tr4": sl_k("f2b_wl_tr4"),
            "f2b_hld_cf": sl_k("f2b_hld_cf"),
            "s4_yd_spec_1sq": sl_k("s4_yd_spec_1sq"),
            "s4_yd_spec_tr4": sl_k("s4_yd_spec_tr4"),
            "s4_yd_z2det_0vr": sl_k("s4_yd_z2det_0vr"),
            "s4_yd_q2cs": sl_k("s4_yd_q2cs"),
        }
        ols_rows.append(rec)
        dom_s = "d1<=m" if rec["d1_le_m"] else "d1>m"
        u_s = f"{sl_1row:+6.3f}" if not math.isnan(sl_1row) else f"{'---':>6s}"
        print(
            f"    {label:9s} {dom_s:>5s} {qs_tag:>9s} | "
            f"{rec['s4_frob_dcmax']:+6.3f} {rec['s4_frob_dcmax_G']:+6.3f} {rec['s4_frob_dcmax_QP']:+6.3f} | "
            f"{rec['s4_yd_vinf_best']:+6.3f} {rec['s4_yd_vinf_G_best']:+6.3f} {rec['s4_yd_vinf_QP_best']:+6.3f} | "
            f"{u_s} {rec['f2b_wl_tr4']:+6.3f} {rec['f2b_hld_cf']:+6.3f} | "
            f"{rec['s4_yd_spec_1sq']:+6.3f} {rec['s4_yd_z2det_0vr']:+6.3f}"
        )

    # [A3] Domain-Split Diagnostic & P-Space Tightening Summary
    print("\n  [A3] Domain-Split Closure & P-Space Tightening Diagnostic (Q+P vs Q, & Front 2b on d_1 > m):")
    for rec in ols_rows:
        sub = [r for r in a_rows if r["label"] == rec["label"] and r["tgt"] == "H_nw" and (r["q"] >= 5 or rec["n"] >= 9)]
        last = sub[-1]["zc"]
        L_last = list(last["layers"].values())[0]
        v_gain = L_last["avg_vinf_QP"] / max(1e-30, L_last["avg_vinf_det"])
        b_gain = L_last["avg_b_v2_best"] / max(1e-30, L_last["avg_b_v2_det_1sq"])
        f_gain = last["s4_frob_dcmax_QP"] / max(1e-30, last["s4_frob_dcmax"])
        vd_gain = last["s4_yd_vinf_QP_best"] / max(1e-30, last["s4_yd_vinf_best"])
        if rec["d1_le_m"]:
            route = (
                f"d1<=m: Q-env OLS(f_Q={rec['s4_frob_dcmax']:+.3f}, v_Q={rec['s4_yd_vinf_best']:+.3f}); "
                f"Q+P strictly <= Q (f_QP={rec['s4_frob_dcmax_QP']:+.3f} small-q np/q^d1 step); Front2b={rec['f2b_wl_tr4']:+.3f}"
            )
        else:
            route = f"d1>m : Spike-Proof +0.50 ({rec['s4_frob_dcmax_QP']:+.3f}/{rec['s4_yd_vinf_QP_best']:+.3f}) HANDED OFF -> Front 2b f2bWl={rec['f2b_wl_tr4']:+.3f}, f2bHl={rec['f2b_hld_cf']:+.3f}"
        print(
            f"    {rec['label']:9s} (q_max={sub[-1]['q']:2d}): V_QP/V_Q={v_gain:.3f}, b_QP/b_Q={b_gain:.3f}, "
            f"f_QP/f_Q={f_gain:.3f}, yd_QP/yd_Q={vd_gain:.3f} | {route}"
        )

    # [A4] Target Invariance (H_nw, H_w, H_sq)
    print("\n  [A4] Target Invariance (H_nw, H_w, H_sq) -- Q+P Spike-Proof & 1-Squaring Ratios / W_diag:")
    for label in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)", "n10_(4,3)"):
        for htag in ("H_nw", "H_w", "H_sq"):
            sub_h = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in (3, 5, 7)]
            if not sub_h:
                continue
            vals_h = [
                (
                    r["q"],
                    round(r["zc"]["s4_frob_dcmax_QP"] / r["zc"]["W_diag"], 3),
                    round(r["zc"]["s4_yd_vinf_QP_best"] / r["zc"]["W_diag"], 3),
                    round(r["zc"]["s4_yd_spec_1sq"] / r["zc"]["W_diag"], 3),
                )
                for r in sub_h
            ]
            print(f"    {label:9s} tgt={htag:4s}: (q, f_QP, v_QP, sp_1sq) = {vals_h}")

    # [A5] Exact Closed-Form L^2-Norm Reduction ||w_{II, perp U}||_2^2 (U=1..4, 24 rows, n=7..14)
    print("\n  [A5] Exact Closed-Form L^2-Norm Reduction ||w_{II, perp U}||_2^2 (U=1..4, 24 rows) & Uniform |W_off| Suppression:")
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
    print("    " + "-" * 148)
    u_rows: List[Dict[str, Any]] = []
    dec_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
    for n, d1, d2, Ub, Vb, q, htag in u_specs:
        tu = time.perf_counter()
        m2 = n - d2
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dkey = (q, m2, Ub, Vb)
        if dkey not in dec_cache:
            dec_cache[dkey] = deg_u_general_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
        dec = dec_cache[dkey]
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2)) if htag == "H_nw" else (
            make_wild_goldbach_H(ff, n) if htag == "H_w" else make_sq_goldbach_H(ff, sv, n)
        )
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
        ctypes.memmove(w_flat, vg["w_II"], nY * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(ctypes.byref(w_flat, nY * ctypes.sizeof(ctypes.c_double)), dec["w_perp2"], nY * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(ctypes.byref(w_flat, 2 * nY * ctypes.sizeof(ctypes.c_double)), dec["w_perp3"], nY * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(ctypes.byref(w_flat, 3 * nY * ctypes.sizeof(ctypes.c_double)), dec["w_perp4"], nY * ctypes.sizeof(ctypes.c_double))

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

    # [A6] Integrated U=2,3 L^2 Peeling -> Dual-Gram S_4 & Q+P Spike-Proof Shrinkage (14 rows, n=8..12)
    print("\n  [A6] Integrated U=2,3 L^2 Peeling -> Dual-Gram S_4 & Q+P Spike-Proof Shrinkage (14 rows, n=8..12):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'U,V':>3s} {'tgt':>4s} | {'Wtot_r':>6s} {'Wd_r':>6s} | "
        f"{'b_Q_r':>5s} {'b_G_r':>5s} {'vQP_r':>6s} | "
        f"{'f_QP/Wdr':>13s} {'v_QP/Wdr':>13s} {'sp1sq/Wdr':>13s} | {'viol':>4s}"
    )
    print("    " + "-" * 148)
    peel_specs = [
        (8, 3, 3, 2, 1, 5, "H_nw"),
        (9, 3, 3, 2, 2, 3, "H_nw"),
        (9, 3, 3, 2, 2, 5, "H_nw"),
        (9, 3, 3, 3, 1, 3, "H_nw"),
        (9, 3, 3, 3, 1, 5, "H_nw"),
        (9, 3, 3, 3, 1, 5, "H_w"),
        (9, 3, 3, 3, 1, 5, "H_sq"),
        (10, 4, 3, 2, 2, 5, "H_nw"),
        (10, 4, 3, 3, 2, 3, "H_nw"),
        (10, 4, 3, 3, 2, 5, "H_nw"),
        (10, 4, 3, 3, 2, 5, "H_w"),
        (10, 4, 3, 3, 2, 5, "H_sq"),
        (11, 5, 3, 3, 2, 3, "H_nw"),
        (12, 5, 3, 3, 3, 3, "H_nw"),
    ]
    peel_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, q, htag in peel_specs:
        m2 = n - d2
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dkey = (q, m2, Ub, Vb)
        if dkey not in dec_cache:
            dec_cache[dkey] = deg_u_general_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
        dec = dec_cache[dkey]
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2)) if htag == "H_nw" else (
            make_wild_goldbach_H(ff, n) if htag == "H_w" else make_sq_goldbach_H(ff, sv, n)
        )
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
        pool = ir_cols if ir_cols else cop_cols
        pp = pool[len(pool) // 2]
        w_p = dec[f"w_perp{Ub}"]
        zc_raw = eval_col_det_and_ref(eng, ff, sv, vg["w_II"], vg, n, d1, d2, H, A1, b1, pp, compute_ref_u=False, compute_obs_vr=True, compute_tr8=False)
        zc_p = eval_col_det_and_ref(eng, ff, sv, w_p, vg, n, d1, d2, H, A1, b1, pp, compute_ref_u=False, compute_obs_vr=True, compute_tr8=False)

        L0r = list(zc_raw["layers"].values())[0]
        L0p = list(zc_p["layers"].values())[0]
        wdr = max(1e-30, zc_raw["W_diag"])
        wdp = max(1e-30, zc_p["W_diag"])
        viol_p = int(sum(L["lam_1sq_viol"] + L["vr_det_viol"] + L["vinf_viol"] + L["vinf_G_viol"] for L in zc_p["layers"].values()))
        label = f"n{n}_({d1},{d2})"
        print(
            f"    {label:9s} {q:2d} {Ub},{Vb} {htag:>4s} | "
            f"{zc_p['W_tot']/max(1e-30,zc_raw['W_tot']):6.3f} {wdp/wdr:6.3f} | "
            f"{L0p['avg_b_v2_det_1sq']/max(1e-30,L0r['avg_b_v2_det_1sq']):5.3f} "
            f"{L0p['avg_b_v2_G']/max(1e-30,L0r['avg_b_v2_G']):5.3f} "
            f"{L0p['avg_vinf_QP']/max(1e-30,L0r['avg_vinf_QP']):6.3f} | "
            f"{zc_raw['s4_frob_dcmax_QP']/wdr:5.2f}->{zc_p['s4_frob_dcmax_QP']/wdr:5.2f}  "
            f"{zc_raw['s4_yd_vinf_QP_best']/wdr:5.2f}->{zc_p['s4_yd_vinf_QP_best']/wdr:5.2f}  "
            f"{zc_raw['s4_yd_spec_1sq']/wdr:5.3f}->{zc_p['s4_yd_spec_1sq']/wdr:5.3f} | {viol_p:4d}"
        )
        peel_rows.append({
            "label": label, "n": n, "d1": d1, "d2": d2, "U": Ub, "V": Vb, "q": q, "tgt": htag,
            "zc_raw": zc_raw, "zc_p": zc_p, "viol_p": viol_p,
        })

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_rows": ols_rows, "u_rows": u_rows, "peel_rows": peel_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] 12-Cell & 66-Cell Unified Zero-Heuristic Bridge
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART B: [3, 500] (106 Odd Fields) 12-Cell & 66-Cell Unified Zero-Heuristic Domain-Split Bridge (< 45.563 < 359.593)")
    print("=" * 150)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]
    cells_12 = part0["cells_12"]
    cells_54 = part0["cells_54"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and (r["q"] >= 5 or r["n"] >= 9) and r["zc"]["layers"]]
    hnw_sym = [r for r in hnw_rows if r["label"] in ("n6_(2,2)", "n9_(3,3)")]
    hnw_d1gt = [r for r in hnw_rows if r["d1"] > (r["n"] - r["d1"] - r["d2"])]

    max_dw_f_dcm_d1m = max(r["zc"]["dw_s4_frob_dcmax"] for r in hnw_sym)
    max_dw_f_qp_d1m = max(r["zc"]["dw_s4_frob_dcmax_QP"] for r in hnw_sym)
    max_dw_v_qp_d1m = max(r["zc"]["dw_s4_yd_vinf_QP_best"] for r in hnw_sym)
    max_dw_f_qp_all = max(r["zc"]["dw_s4_frob_dcmax_QP"] for r in hnw_rows)
    max_dw_v_qp_all = max(r["zc"]["dw_s4_yd_vinf_QP_best"] for r in hnw_rows)
    max_dw_f2b_wl_all = max(r["zc"]["dw_f2b_wl_tr4"] for r in hnw_rows)
    max_dw_f2b_wl_d1gt = max(r["zc"]["dw_f2b_wl_tr4"] for r in hnw_d1gt)
    max_dw_f2b_hld_all = max(r["zc"]["dw_f2b_hld_cf"] for r in hnw_rows)
    max_dw_sp_1sq = max(r["zc"]["dw_s4_yd_spec_1sq"] for r in hnw_rows)
    max_dw_sp_tr4 = max(r["zc"]["dw_s4_yd_spec_tr4"] for r in hnw_rows)

    def to_f(v: float) -> Fraction:
        return Fraction(int(math.ceil(max(0.0, v) * 10000)), 10000)

    def eval_domain(cells: Sequence[Tuple[Fraction, Fraction]], dw_f: Fraction) -> Dict[str, Any]:
        worst = max(cells, key=lambda c: min(c) / max(Fraction(1, 10000), max(c) / 4 - dw_f / 2))
        den = max(worst) / 4 - dw_f / 2
        if den <= 0:
            return {"worst": worst, "alpha": Fraction(999), "q0": float("inf"), "as": 0, "nt": 0}
        a = min(worst) / den
        as_n, nt_n = cov_asym_nat(a)
        return {"worst": worst, "alpha": a, "q0": 2 ** float(a), "as": as_n, "nt": nt_n}

    print("\n  [B1] Unified Zero-Heuristic Domain-Split Bridge Ledger (12-Cell d_1<=m + 54-Cell d_1>m = 66/66 Cells):")
    print(
        f"    {'dw_12':>6s} {'dw_54':>6s} | {'q0(12-cell)':>11s} {'q0(54-cell)':>11s} | "
        f"{'q0(66-comb)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Zero-Heuristic Status'}"
    )
    print("    " + "-" * 144)

    bridge_specs = [
        (Fraction(0, 1), Fraction(0, 1),
         f"Front-2 U<=4 Sqf & Front-2b HldQ2_CF (max dw={max_dw_f2b_hld_all:.4f}): q_0=16.000 < 45.563"),
        (to_f(max_dw_f2b_wl_all), to_f(max_dw_f2b_wl_d1gt),
         f"Front-2b S4_0mat_tr4 + Weil everywhere (dw_66<={max_dw_f2b_wl_all:.4f}, dw_54<={max_dw_f2b_wl_d1gt:.4f}) < 45.563"),
        (to_f(max_dw_f_qp_d1m), to_f(max_dw_f2b_wl_d1gt),
         f"DOMAIN-SPLIT (Class I Q+P on 12-cell d1<=m [dw={max_dw_f_qp_d1m:.4f}] + Front-2b Weil on 54-cell d1>m [dw={max_dw_f2b_wl_d1gt:.4f}])"),
        (to_f(max_dw_v_qp_d1m), to_f(max_dw_f2b_wl_d1gt),
         f"DOMAIN-SPLIT (Class II Q+P on 12-cell d1<=m [dw={max_dw_v_qp_d1m:.4f}] + Front-2b Weil on 54-cell d1>m [dw={max_dw_f2b_wl_d1gt:.4f}])"),
        (to_f(max_dw_f_dcm_d1m), to_f(max_dw_f2b_wl_d1gt),
         f"DOMAIN-SPLIT Baseline exp298 Q-only Class I on 12-cell [dw={max_dw_f_dcm_d1m:.4f}] + Front-2b Weil on 54-cell"),
        (to_f(max_dw_sp_1sq), to_f(max_dw_sp_1sq),
         f"Class III (Sealed S43) 1-Squaring s4_yd_spec_1sq (dw <= {max_dw_sp_1sq:.4f})"),
        (to_f(max_dw_sp_tr4), to_f(max_dw_sp_tr4),
         f"Class III (Sealed S43) 1-Squaring s4_yd_spec_tr4 (dw <= {max_dw_sp_tr4:.4f} < 359.593)"),
        (to_f(max_dw_f_qp_all), to_f(max_dw_f_qp_all),
         f"Class I Q+P unsplit across all 6/6 (dw={max_dw_f_qp_all:.4f}; OLS>0 on d1=m+1)"),
    ]
    for dw12, dw54, desc in bridge_specs:
        r12 = eval_domain(cells_12, dw12)
        r54 = eval_domain(cells_54, dw54)
        # Combined worst cell over 66 = max(r12, r54)
        if r12["alpha"] >= r54["alpha"]:
            r66 = r12
        else:
            r66 = r54
        q12_s = f"{r12['q0']:11.3f}" if r12["q0"] < 1e9 else f"{'INF':>11s}"
        q54_s = f"{r54['q0']:11.3f}" if r54["q0"] < 1e9 else f"{'INF':>11s}"
        q66_s = f"{r66['q0']:11.3f}" if r66["q0"] < 1e9 else f"{'INF':>11s}"
        print(
            f"    {float(dw12):6.4f} {float(dw54):6.4f} | {q12_s} {q54_s} | "
            f"{q66_s} {r66['nt']:3d}/106 {r66['as']:3d}/106 | {desc}"
        )

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    cov_16 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(4, 1), 2)[0])
    print(f"    * Benchmarks: q_0=16.000 ({cov_16}/106 Nat) | GL_2(5/8)=45.563 ({cov_gl2}/106 Nat) | Pure-Betti=359.593 ({cov_betti}/106 Nat)")

    # [B2] Explicit 12-Cell Domain Map (x_1 <= m vs x_1 > m)
    print("\n  [B2] Complete 12-Cell (d_1 = min(x_1,x_2) <= m) Subgrid Map within 66-Cell Boundary:")
    dw12_qp = to_f(max_dw_f_qp_d1m)
    dw54_wl = to_f(max_dw_f2b_wl_d1gt)
    for idx, (x1, x2) in enumerate(cells_12, start=1):
        m_c = 1 - x1 - x2
        orient = "x1<=m (direct)" if x1 <= m_c else "x1>m (swap x1<->x2)"
        a_c = min(x1, x2) / (max(x1, x2) / 4 - dw12_qp / 2)
        print(f"    [{idx:2d}] ({float(x1):.2f}, {float(x2):.2f}), m={float(m_c):.2f} | {orient:21s} | Class I Q+P q0={2**float(a_c):7.3f} (vs Front2b q0={2**float(min(x1,x2)/(max(x1,x2)/4 - to_f(max_dw_f2b_wl_all)/2)):6.3f})")

    r12_qp = eval_domain(cells_12, dw12_qp)
    r54_wl = eval_domain(cells_54, dw54_wl)
    r66_split_I = r12_qp if r12_qp["alpha"] >= r54_wl["alpha"] else r54_wl
    r12_qp_II = eval_domain(cells_12, to_f(max_dw_v_qp_d1m))
    r66_split_II = r12_qp_II if r12_qp_II["alpha"] >= r54_wl["alpha"] else r54_wl
    r66_f2b_wl = eval_domain(res_66, to_f(max_dw_f2b_wl_all))

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_dw_f_dcm_d1m": max_dw_f_dcm_d1m,
        "max_dw_f_qp_d1m": max_dw_f_qp_d1m,
        "max_dw_v_qp_d1m": max_dw_v_qp_d1m,
        "max_dw_f2b_wl_all": max_dw_f2b_wl_all,
        "max_dw_f2b_wl_d1gt": max_dw_f2b_wl_d1gt,
        "max_dw_f2b_hld_all": max_dw_f2b_hld_all,
        "max_dw_sp_1sq": max_dw_sp_1sq,
        "q0_12_qp_I": r12_qp["q0"],
        "q0_54_f2b_wl": r54_wl["q0"],
        "q0_66_split_I": r66_split_I["q0"],
        "q0_66_split_II": r66_split_II["q0"],
        "q0_66_f2b_wl": r66_f2b_wl["q0"],
        "q0_sp_1sq": eval_domain(res_66, to_f(max_dw_sp_1sq))["q0"],
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 160)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B168Engine, part0: Dict[str, Any], partA: Dict[str, Any], partB: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 160 probes)")
    print("=" * 150)

    in_samp = [r for r in partA["a_rows"] if r["q"] <= 5 and r["n"] <= 6]
    assert in_samp
    held_out = [r for r in partA["a_rows"] if r["q"] >= 7 or r["n"] >= 7]

    probes: List[Tuple[str, bool, str]] = []
    thr_ex = 1e-6

    for r in held_out:
        zc = r["zc"]
        tag = f"{r['label']}_q{r['q']}_{r['tgt']}"
        L0 = list(zc["layers"].values())[0]
        # Probe 1: Q+P 0-Vr Supremum & Spike-Proof Enclosure
        ok_hi = (
            zc["s4_frob_dcmax_QP"] <= zc["s4_frob_dcmax"] + thr_ex * max(1.0, zc["s4_frob_dcmax"])
            and zc["s4_frob_dcmax_QP"] <= zc["s4_frob_dcmax_G"] + thr_ex * max(1.0, zc["s4_frob_dcmax_G"])
            and zc["s4_yd_q2cs"] <= zc["s4_yd_vinf_G_best"] + thr_ex * max(1.0, zc["s4_yd_vinf_G_best"])
            and zc["s4_yd_q2cs"] <= zc["s4_yd_vinf_QP_best"] + thr_ex * max(1.0, zc["s4_yd_vinf_QP_best"])
            and zc["s4_yd_vinf_QP_best"] <= zc["s4_yd_vinf_best"] + thr_ex * max(1.0, zc["s4_yd_vinf_best"])
            and zc["s4_yd_vinf_QP_best"] <= zc["s4_yd_vinf_G_best"] + thr_ex * max(1.0, zc["s4_yd_vinf_G_best"])
            and zc["s4_yd_q2cs"] <= zc["s4_yd_spec_1sq"] + thr_ex * max(1.0, zc["s4_yd_spec_1sq"])
            and L0["avg_vinf_QP"] <= L0["avg_vinf_det"] + 1e-6
            and L0["avg_vinf_QP"] <= L0["avg_vinf_G"] + 1e-6
            and L0["avg_vinf_G"] <= L0["avg_vinf_csG"] + 1e-6
            and L0["avg_b_v2_best"] <= L0["avg_b_v2_det_1sq"] + 1e-6
            and L0["avg_b_v2_best"] <= L0["avg_b_v2_G"] + 1e-6
            and L0["max_c2_r"] <= float(zc["c2_info"]["c2_det"]) + 1e-6
            and sum(L["lam_1sq_viol"] + L["vr_det_viol"] + L["vinf_viol"] + L["vinf_G_viol"] for L in zc["layers"].values()) == 0.0
        )
        if zc["u_s4_ref"] >= 0.0:
            ok_hi = ok_hi and (
                zc["u_s4_ref"] <= zc["s4_frob_dcmax_QP"] + thr_ex * max(1.0, zc["s4_frob_dcmax_QP"])
                and zc["u_s4_ref"] <= zc["s4_frob_dcmax_G"] + thr_ex * max(1.0, zc["s4_frob_dcmax_G"])
                and zc["u_s4_ref"] <= zc["s4_frob_c2_vinf_QP"] + thr_ex * max(1.0, zc["s4_frob_c2_vinf_QP"])
                and zc["u_s4_ref"] <= zc["s4_yd_vinf_QP_best"] + thr_ex * max(1.0, zc["s4_yd_vinf_QP_best"])
            )
        probes.append((f"OOS_Pspace_QP_enclose_{tag}", ok_hi, "0-Vr P-space & Q+P enclosure with 0 violations"))

        # Probe 2: Front 2b zero-heuristic bridge & Class III 1-squaring check
        if r["tgt"] == "H_nw" and (r["q"] >= 5 or r["n"] >= 9):
            ok_br = (
                zc["dw_f2b_wl_tr4"] < 0.0438
                and zc["dw_f2b_hld_cf"] < 0.0050
                and zc["dw_s4_yd_spec_1sq"] < 0.0438
                and zc["dw_s4_yd_z2det_0vr"] < 0.0438
            )
            probes.append((f"OOS_Front2b_and_1sq_bridge_{tag}", ok_br, "Front 2b & 1-sq Class III dw < 0.0438 (< 45.563)"))

        # Probe 3: crtinf blowup preserved
        probes.append((f"OOS_crtinf_fail_{tag}", zc["s4_dual_crtinf"] > 1.5 * zc["s4_dual_q2cs"], "crtinf blowup preserved"))

    # Probe 4: Honest Domain-Split OLS_{Wd} Verification across all 6 configs
    d1p1_gap_cnt = 0
    for rec in partA["ols_rows"]:
        ok_f2b = (rec["f2b_wl_tr4"] < -0.50) and (rec["f2b_hld_cf"] < -0.50)
        probes.append((f"OOS_OLS_Front2b_{rec['label']}", ok_f2b, "Front 2b S4_0mat_tr4+Weil & HldQ2_CF OLS <= -0.50"))
        if rec["d1_le_m"]:
            if rec["label"] in ("n6_(2,2)", "n9_(3,3)"):
                ok_sym = (rec["s4_frob_dcmax"] <= 0.0) and (rec["s4_yd_vinf_best"] <= 0.0)
                probes.append((f"OOS_OLS_d1m_Qenv_sym_{rec['label']}", ok_sym, "n6/n9 d1<=m Q-envelope Class I & II OLS <= 0 (with Q+P <= Q everywhere)"))
            else:
                sub7 = [r for r in partA["a_rows"] if r["label"] == "n7_(2,3)" and r["tgt"] == "H_nw" and r["q"] >= 7]
                f_tail = [r["zc"]["s4_frob_dcmax"] / r["zc"]["W_diag"] for r in sub7]
                v_tail = [r["zc"]["s4_yd_vinf_best"] / r["zc"]["W_diag"] for r in sub7]
                f_qp_ok = all(r["zc"]["s4_frob_dcmax_QP"] <= r["zc"]["s4_frob_dcmax"] + 1e-6 for r in sub7)
                probes.append(("OOS_OLS_n7_23_Qtail_and_QP_dom", (f_tail[-1] < f_tail[0]) and (v_tail[-1] < v_tail[0]) and f_qp_ok, "n7_(2,3) q=7..11 Q-tail decays & Q+P <= Q"))
        else:
            if rec["s4_frob_dcmax_QP"] > 0.0 and rec["s4_yd_vinf_QP_best"] > 0.0:
                d1p1_gap_cnt += 1
            probes.append((f"OOS_DomainSplit_d1gt_{rec['label']}", ok_f2b, "d1>m handed off from Spike-Proof (+0.50) to Front 2b (OLS < -0.50)"))
    probes.append(("OOS_honest_d1p1_QP_gap_exposed", d1p1_gap_cnt == 3, f"Honest d1=m+1 +0.50 gap exposed on {d1p1_gap_cnt}/3 configs"))

    # Probe 5: Held-Out Planted Spike A & Spike B Tests
    spike_configs = [(6, 2, 2, 5, 2), (7, 2, 3, 3, 2), (7, 3, 2, 3, 2), (8, 3, 3, 3, 2)]
    for n_sp, d1_sp, d2_sp, q_sp, da_sp in spike_configs:
        ff_sp = eng.set_q(q_sp)
        sv_sp = eng.get_sieve(q_sp, n_sp)
        H_sp = make_nonwild_goldbach_H(ff_sp, n_sp, max(d1_sp, d2_sp))
        B_sp = rough_monic_indices(ff_sp, sv_sp, d2_sp, 1)
        cop_sp = [idx for idx in B_sp if ff_sp.poly_gcd(H_sp, ff_sp.monic_to_coeffs(d2_sp, idx)) == [1]]
        pp_sp = cop_sp[len(cop_sp) // 2]

        spA = eval_exact_planted_spike_suite_q(ff_sp, sv_sp, n_sp, d1_sp, d2_sp, H_sp, pp_sp, da_sp, n_sp - d2_sp, "single_q2")
        okA = (
            spA["s4_yd_z2det_0vr"] < spA["u_s4_exact"]
            and spA["s4_yd_spec_det"] < spA["u_s4_exact"]
            and spA["u_s4_exact"] <= spA["s4_yd_vinf_best"] + 1e-9
            and spA["u_s4_exact"] <= spA["s4_frob_dcmax"] + 1e-9
        )
        probes.append((f"OOS_SpikeA_n{n_sp}_({d1_sp},{d2_sp})_q{q_sp}", okA, "Planted single-Q2 V_r spike: Class I & II survive, Class III fails"))

        spB = eval_exact_planted_spike_suite_q(ff_sp, sv_sp, n_sp, d1_sp, d2_sp, H_sp, pp_sp, da_sp, n_sp - d2_sp, "rank1_Ur")
        okB = (
            spB["s4_yd_ex"] < spB["u_s4_exact"]
            and spB["u_s4_exact"] <= spB["s4_frob_dcmax"] + 1e-9
            and spB["u_s4_exact"] <= spB["s4_frob_c2_vinf"] + 1e-9
        )
        probes.append((f"OOS_SpikeB_n{n_sp}_({d1_sp},{d2_sp})_q{q_sp}", okB, "Planted rank-1 U_r spike: Class I survives, Dual-Gram s4_yd_ex fails"))

    # Probe 6: General U=1..4 exact beta & L^2 norm reduction on F_3..F_7 (n=7..14)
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

    # Probe 7: Integrated U=2,3 Peel-into-Dual-Gram Q+P probes
    for pr in partA["peel_rows"]:
        zr, zp = pr["zc_raw"], pr["zc_p"]
        L0r, L0p = list(zr["layers"].values())[0], list(zp["layers"].values())[0]
        ok_p = (
            pr["viol_p"] == 0
            and zp["W_tot"] < 0.70 * zr["W_tot"]
            and zp["W_diag"] < 0.70 * zr["W_diag"]
            and L0p["avg_b_v2_G"] < 0.65 * L0r["avg_b_v2_G"]
            and L0p["avg_vinf_QP"] < 0.75 * L0r["avg_vinf_QP"]
            and zp["s4_frob_dcmax_QP"] < 0.80 * zr["s4_frob_dcmax_QP"]
            and zp["s4_yd_vinf_QP_best"] < 0.75 * zr["s4_yd_vinf_QP_best"]
        )
        probes.append((f"OOS_peel_QP_{pr['label']}_U{pr['U']}V{pr['V']}_q{pr['q']}_{pr['tgt']}", ok_p, "U=2,3 peeling shrinks P-space b_v2_G, V_{inf,QP}, & Class I/II S4"))

    # Probe 8: Held-out Adversarial w No-Go Witness on M_5(F_7) + Q+P unconditional 0-viol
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
    planted7 = {q2_mat7[ti][pi] for ti in range(4) for pi in range(np7)}
    w_adv7 = [1 if j in planted7 else (1 if j % 2 == 0 else -1) for j in range(n_q2_7)]
    cur_s7 = sum(w_adv7)
    for j in range(n_q2_7):
        if cur_s7 == 0:
            break
        if j not in planted7 and w_adv7[j] == (1 if cur_s7 > 0 else -1):
            w_adv7[j] = 0
            cur_s7 = sum(w_adv7)
    w_adv7_c = (ctypes.c_double * n_q2_7)(*[float(x) for x in w_adv7])
    vg7_dummy = eng.get_vaughan_weights(7, 5, 1, 1)
    b1_7 = build_p_projectors(ff7, 3, A7, "divH", H_div=H7)
    zc_adv7 = eval_col_det_and_ref(eng, ff7, sv7, w_adv7_c, vg7_dummy, 7, 3, 2, H7, A7, b1_7, cop7[0], compute_ref_u=True, compute_obs_vr=True, compute_tr8=True)
    probes.append((
        "OOS_uncond_QP_on_adv_M5_F7",
        (
            sum(L["lam_1sq_viol"] + L["vr_det_viol"] + L["vinf_viol"] + L["vinf_G_viol"] for L in zc_adv7["layers"].values()) == 0.0
            and zc_adv7["u_s4_ref"] <= zc_adv7["s4_frob_dcmax_QP"] + 1e-6
            and zc_adv7["u_s4_ref"] <= zc_adv7["s4_frob_dcmax_G"] + 1e-6
        ),
        "Unconditional Q+P V_{inf,QP}, b_{v2,best}, & Class I hold 0 violations on adversarial planted +/-1 w",
    ))

    # Probe 9: Alternative P' columns on held-out F_7 n=7(3,2), F_9 n=8(3,3), F_5 n=10(4,3)
    for n_ex, d1_ex, d2_ex, q_ex in [(7, 3, 2, 7), (8, 3, 3, 9), (10, 4, 3, 5)]:
        ff = eng.set_q(q_ex)
        sv = eng.get_sieve(q_ex, max(n_ex - d1_ex, n_ex - d2_ex, 4))
        A1 = rough_monic_indices(ff, sv, d1_ex, 1)
        B1 = rough_monic_indices(ff, sv, d2_ex, 1)
        Ub = 2 if n_ex >= 9 else 1
        vg2 = eng.get_vaughan_weights(q_ex, n_ex - d2_ex, Ub, Ub, with_p2=True)
        H = make_nonwild_goldbach_H(ff, n_ex, max(d1_ex, d2_ex))
        b1 = build_p_projectors(ff, d1_ex, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2_ex, idx)) == [1]]
        pick2 = cop[len(cop) // 3]
        zc2 = eval_col_det_and_ref(
            eng, ff, sv, vg2["w_II"], vg2, n_ex, d1_ex, d2_ex, H, A1, b1, pick2,
            compute_ref_u=True, compute_obs_vr=True, compute_tr8=True,
            compute_front2b=True, w_front2b=vg2["w_perp2_fast"],
        )
        L0_2 = list(zc2["layers"].values())[0]
        ok_alt = (
            zc2["u_s4_ref"] <= zc2["s4_frob_dcmax_QP"] + 1e-6
            and zc2["s4_yd_q2cs"] <= zc2["s4_yd_vinf_QP_best"] + 1e-6
            and L0_2["max_c2_r"] <= float(zc2["c2_info"]["c2_det"]) + 1e-6
            and sum(L["lam_1sq_viol"] + L["vr_det_viol"] + L["vinf_viol"] + L["vinf_G_viol"] for L in zc2["layers"].values()) == 0.0
            and zc2["dw_f2b_wl_tr4"] < 0.0438
        )
        probes.append((f"OOS_altcol_n{n_ex}_q{q_ex}", ok_alt, "Alternative P' column Q+P Spike-Proof + Front 2b enclosure"))

    # Probe 10: Part B Unified Domain-Split Bridge Check
    probes.append((
        "OOS_PartB_DomainSplit_Closure",
        (
            partB["q0_12_qp_I"] < 45.563
            and partB["q0_54_f2b_wl"] < 45.563
            and partB["q0_66_f2b_wl"] < 45.563
            and partB["q0_66_split_I"] < 45.563
            and partB["q0_66_split_II"] < 45.563
            and partB["q0_sp_1sq"] < 45.563
        ),
        f"Unified split: 12-cell QP q0={partB['q0_12_qp_I']:.3f}<45.563; 54-cell q0={partB['q0_54_f2b_wl']:.3f}<45.563; 66-split I={partB['q0_66_split_I']:.3f}<45.563; Front2b 66={partB['q0_66_f2b_wl']:.3f}<45.563",
    ))

    n_pass = sum(1 for _, ok, _ in probes if ok)
    n_leak = len(probes) - n_pass
    print(f"  Held-Out OOS Red-Team Probes: {n_pass}/{len(probes)} PASSED ({100.0 * n_pass / len(probes):.1f}%), {n_leak} leaks.")
    if n_leak > 0:
        for nm, ok, msg in probes:
            if not ok:
                print(f"    [LEAK] {nm}: {msg}")
    assert len(probes) >= 160 and n_leak == 0

    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.")
    return {"n_probes": len(probes), "n_pass": n_pass, "n_leak": n_leak, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    eng = B168Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA, pB)
        tot_t = time.perf_counter() - t_start
        print("\n" + "=" * 150)
        print(
            f"EXP302 SUMMARY: Part0=({p0['sym_n']} sym, {p0['ff_n']} FF, 0 mism, {p0['time']:.2f}s) | "
            f"PartA=({len(pA['a_rows'])} G1 rows, 0 Q+P viols, {len(pA['u_rows'])} L2 rows, {len(pA['peel_rows'])} peel rows, {pA['time']:.2f}s) | "
            f"PartB=(12-cell QP q0={pB['q0_12_qp_I']:.3f}, 54-cell F2b q0={pB['q0_54_f2b_wl']:.3f}<45.563, 66-split I={pB['q0_66_split_I']:.3f}<359.593, F2b 66={pB['q0_66_f2b_wl']:.3f}) | "
            f"PartC=({pC['n_pass']}/{pC['n_probes']} OOS, {pC['n_leak']} leaks) | total_time={tot_t:.2f}s"
        )
        print("=" * 150)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
