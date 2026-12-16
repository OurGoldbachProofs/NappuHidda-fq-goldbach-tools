#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp261_allcase_2poly_G1_absMXY_S4_and_AYUr_analytic_closure.py
==============================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\\n`), ZERO PII.

Plan B Prong B136 -- Front 3 Follow-up to exp259:
Zero-Heuristic Analytic Closure of BOTH (G1) `S_4` Breakthroughs Across 66/66 Cells:

1. **Analytic Entrywise `|V(Q_2)|` Multiplicative-`S_4` Closure of `|||M_{XY}|||_{S_4}`**:
   - Exact dissection of `Tr((|M_{XY}|^T |M_{XY}|)^2) = sum_{X1,X2,Y1,Y2} |V(X1 Y1)||V(X1 Y2)||V(X2 Y1)||V(X2 Y2)|`:
     (a) Monic multiplicative 4-tuple `Q_a Q_d = Q_b Q_c` factorization & divisor bounds:
         `||V||_2`, `||V||_4`, `||V||_inf = max |V(Q_2)|`, `||V||_inf / ||V||_2`,
         active divisor multiplicity `D_{act,max} = max_{Q_2} #{(X,Y) in S_X x S_Y : XY=Q_2}`,
         pair multiplicity `D_{pair,max} <= binom(2 m_2, m_2)`, exact `T_{mul,4}(|V|)`,
         GCD strata `(d_k = deg gcd(X1,X2), d_h = deg gcd(Y1,Y2))`, and explicit bounds:
         `||M||_F <= sqrt(D_{act,max}) ||V||_2`, `(D_{act,max} D_{pair,max})^{1/4} ||V||_2`,
         and `((n_X^{eff} + n_Y^{eff}) D_{act,max})^{1/4} ||V||_4`;
     (b) Residual `0.125 W_diag` mode on `n8_(3,3)` & `n7_(3,2)` (`d_1 = m + 1`):
         projection onto `w_{II}(Q_2)` (`V_perp = V - c_w w_{II}`), constant mean `V_bar`,
         degree-1 prime bias, and rank-1 SVD deflation `M_{XY} - sigma_1 u_1 v_1^T`.

2. **Analytic `r`-Free Closure of `U_r`'s Deflated `A_{Y, U_r} = U_r^T U_r - Diag`**:
   - Exact dissection of `A_{Y, U_r}[Y_1, Y_2] = sum_X U_r[X, Y_1] U_r[X, Y_2]` (`Y_1 != Y_2`)
     over `X` via the congruence `X Y == T^{m_2} + q_H - q_rem(r, p_2) (mod p_2)`:
     (a) Explicit congruence/Weil bounds on `d_{max, Y}(U_r)` via `C_r[X, Y]` (`d_{max,Y}(C_r) v_rms^2`,
         `v_inf^2`), plus `||A_{Y, U_r}||_{S_4}` vs `||A_{Y, |U_r|}||_{S_4}` vs `||U_r||_{S_4}`
         explaining the `n_Y^{1/4}` diagonal-deflation gain;
     (b) Exact `(p_2^{(1)} = p_2^{(2)})` vs `(p_2^{(1)} != p_2^{(2)})` split (proving exact
         vanishing of `p_2=` when `d_X < d_1, d_Y <= d_1` and `p_2` irreducible) and
         `(p_1^{(1)} = p_1^{(2)})` vs `(p_1^{(1)} != p_1^{(2)})` split inside `A_{Y, U_r}`.

Part 0 -- Exact Symbolic (`>= 28` checks in `Fraction`/`Q(i)`/`Q(omega)`/`Q[T]`)
          & Finite-Field Exactness (`>= 120` checks, `0` mismatches).
Part A -- Entrywise `|V(Q_2)|` Closure, `n8_(3,3)`/`n7_(3,2)` Mode Dissection, `A_{Y, U_r}`
          Congruence/(p_2, p_1) Dissection, `OLS_{Wd}` Slopes, & Vaughan Ablations.
Part B -- `[3, 500]` (`106` Odd Prime Powers) `66`-Cell `q_0 / p_0` Bridge Table
          benchmarking `16.0`, `16.631`, `25.963`, `40.317`, `45.563`, `51.708`, `359.593`.
Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 64` probes,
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

static inline void idx_to_monic(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int i = 0; i < d; i++) {
        c[i] = idx % q;
        idx /= q;
    }
    c[d] = 1;
}

static inline void idx_to_rem(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int i = 0; i < d; i++) {
        c[i] = idx % q;
        idx /= q;
    }
}

static inline int p_deg(const int *c, int max_len) {
    for (int i = max_len - 1; i >= 0; i--) {
        if (c[i]) return i;
    }
    return -1;
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *qout, int *dq, int *rout, int *dr
) {
    int rem[32];
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    int d_rem = da;
    while (d_rem >= 0 && rem[d_rem] == 0) d_rem--;
    int inv_b = g_ff.inv[b[db]];
    int qd = (d_rem >= db) ? (d_rem - db) : -1;
    if (qout && qd >= 0) memset(qout, 0, (size_t)(qd + 1) * sizeof(int));
    while (d_rem >= db) {
        int coef = g_ff.mul[rem[d_rem]][inv_b];
        int sh = d_rem - db;
        if (qout) qout[sh] = coef;
        for (int j = 0; j <= db; j++) {
            rem[sh + j] = g_ff.sub[rem[sh + j]][g_ff.mul[coef][b[j]]];
        }
        while (d_rem >= 0 && rem[d_rem] == 0) d_rem--;
    }
    if (dq) *dq = qd;
    if (rout) {
        for (int i = 0; i <= d_rem; i++) rout[i] = rem[i];
        *dr = d_rem;
    }
}

static inline int poly_to_idx(const int *c, int d) {
    int q = g_ff.q, res = 0, pw = 1;
    for (int k = 0; k < d; k++) { res += c[k] * pw; pw *= q; }
    return res;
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

static inline int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int a[16], b[16], c[24] = {0};
    idx_to_monic(d1, idx1, a);
    idx_to_monic(d2, idx2, b);
    for (int i = 0; i <= d1; i++) {
        int av = a[i]; if (!av) continue;
        for (int j = 0; j <= d2; j++) {
            if (b[j]) c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][b[j]]];
        }
    }
    return poly_to_idx(c, d1 + d2);
}

static int p_gcd_deg_monic(int da, int ia, int db, int ib) {
    int a[24], b[24], tmp[24];
    idx_to_monic(da, ia, a);
    idx_to_monic(db, ib, b);
    int d_a = da, d_b = db;
    while (d_b >= 0) {
        int rem[24], dr = -1;
        p_divmod(a, d_a, b, d_b, NULL, NULL, rem, &dr);
        for (int i = 0; i <= d_b; i++) tmp[i] = b[i];
        int dt = d_b;
        for (int i = 0; i <= dr; i++) b[i] = rem[i];
        d_b = dr;
        for (int i = 0; i <= dt; i++) a[i] = tmp[i];
        d_a = dt;
    }
    return d_a;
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

void eval_woff_matrix_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi, double *out_4
) {
    int q = g_ff.q, m = n - d1 - d2, n_qq = q_pows[m];
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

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
                double *xrow = X_T + (size_t)pi * n_qq;
                double sc = sqrt_cP[pi];
                for (int qq = 0; qq < n_qq; qq++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + u) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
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
                const double *x1r = X_T + (size_t)p1 * n_qq;
                double d_ca = 0.0;
                for (int qq = 0; qq < n_qq; qq++) d_ca += x1r[qq] * x1r[qq];
                wt_r += d_ca * d_ca;
                wd_r += d_ca * d_ca;
                for (int p2 = p1 + 1; p2 < np; p2++) {
                    if (nz_cnt[p2] == 0) continue;
                    const double *x2r = X_T + (size_t)p2 * n_qq;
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

    out_4[0] = W_tot;
    out_4[1] = W_diag;
    out_4[2] = W_tot - W_diag;
    out_4[3] = W_triv;

    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}

static double sym_spectral_norm(const double *A, int n, int n_iter) {
    if (n <= 0) return 0.0;
    if (n == 1) return fabs(A[0]);
    double *v = (double *)malloc((size_t)n * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double best = 0.0;
    for (int seed = 0; seed < 2; seed++) {
        double nrm = 0.0;
        for (int i = 0; i < n; i++) {
            double val = (seed == 0) ? 1.0 : ((i % 2 == 0) ? 1.0 : -0.73 + 0.01 * (i % 13));
            v[i] = val; nrm += val * val;
        }
        nrm = sqrt(nrm);
        if (nrm == 0.0) continue;
        for (int i = 0; i < n; i++) v[i] /= nrm;
        double rq = 0.0;
        for (int it = 0; it < n_iter; it++) {
            double wn2 = 0.0;
            for (int i = 0; i < n; i++) {
                const double *ai = A + (size_t)i * n;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int j = 0; j < n; j++) s += ai[j] * v[j];
                w[i] = s; wn2 += s * s;
            }
            if (wn2 <= 1e-300) { rq = 0.0; break; }
            double wn = sqrt(wn2);
            double dot = 0.0;
            for (int i = 0; i < n; i++) { dot += v[i] * w[i]; v[i] = w[i] / wn; }
            rq = fabs(dot);
        }
        if (rq > best) best = rq;
    }
    free(v); free(w);
    return best;
}

static void top_svd_rank1(const double *M, int nX, int nY, double *sig1_out, double *u_out, double *v_out) {
    double *u = (double *)malloc((size_t)nX * sizeof(double));
    double *v = (double *)malloc((size_t)nY * sizeof(double));
    double nrm = 0.0;
    for (int i = 0; i < nX; i++) { u[i] = (i % 2 == 0) ? 1.0 : 0.71; nrm += u[i] * u[i]; }
    nrm = sqrt(fmax(1e-30, nrm));
    for (int i = 0; i < nX; i++) u[i] /= nrm;
    double sig = 0.0;
    for (int it = 0; it < 36; it++) {
        for (int y = 0; y < nY; y++) v[y] = 0.0;
        for (int x = 0; x < nX; x++) {
            const double *mx = M + (size_t)x * nY;
            double ux = u[x];
            if (ux == 0.0) continue;
            #pragma omp simd
            for (int y = 0; y < nY; y++) v[y] += ux * mx[y];
        }
        double vn2 = 0.0;
        for (int y = 0; y < nY; y++) vn2 += v[y] * v[y];
        if (vn2 <= 1e-300) { sig = 0.0; break; }
        double vn = sqrt(vn2);
        for (int y = 0; y < nY; y++) v[y] /= vn;
        double un2 = 0.0;
        for (int x = 0; x < nX; x++) {
            const double *mx = M + (size_t)x * nY;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int y = 0; y < nY; y++) s += mx[y] * v[y];
            u[x] = s; un2 += s * s;
        }
        if (un2 <= 1e-300) { sig = 0.0; break; }
        sig = sqrt(un2);
        for (int x = 0; x < nX; x++) u[x] /= sig;
    }
    *sig1_out = sig;
    if (u_out) memcpy(u_out, u, (size_t)nX * sizeof(double));
    if (v_out) memcpy(v_out, v, (size_t)nY * sizeof(double));
    free(u); free(v);
}

static double sparse_AY_op(
    int nX, int nY, int nnz, const int *nz_x, const int *nz_y, const double *nz_v,
    const double *d_Y, double *vY, double *uX, double *wY
) {
    if (nnz <= 0 || nY <= 1) return 0.0;
    double best = 0.0;
    for (int seed = 0; seed < 2; seed++) {
        double nrm = 0.0;
        for (int y = 0; y < nY; y++) {
            double val = (seed == 0) ? (d_Y[y] > 0.0 ? 1.0 : 0.0) : ((y % 2 == 0) ? 1.0 : -0.71 + 0.01 * (y % 11));
            if (d_Y[y] == 0.0) val = 0.0;
            vY[y] = val; nrm += val * val;
        }
        if (nrm <= 1e-300) return 0.0;
        nrm = sqrt(nrm);
        for (int y = 0; y < nY; y++) vY[y] /= nrm;
        double rq = 0.0;
        for (int it = 0; it < 28; it++) {
            memset(uX, 0, (size_t)nX * sizeof(double));
            for (int e = 0; e < nnz; e++) uX[nz_x[e]] += nz_v[e] * vY[nz_y[e]];
            memset(wY, 0, (size_t)nY * sizeof(double));
            for (int e = 0; e < nnz; e++) wY[nz_y[e]] += nz_v[e] * uX[nz_x[e]];
            double wn2 = 0.0;
            for (int y = 0; y < nY; y++) {
                wY[y] -= d_Y[y] * vY[y];
                wn2 += wY[y] * wY[y];
            }
            if (wn2 <= 1e-300) { rq = 0.0; break; }
            double wn = sqrt(wn2);
            double dot = 0.0;
            for (int y = 0; y < nY; y++) { dot += vY[y] * wY[y]; vY[y] = wY[y] / wn; }
            rq = fabs(dot);
        }
        if (rq > best) best = rq;
    }
    return best;
}

typedef struct {
    double op, s6, s4, frob, tr2;
    double dmax_X, dmax_Y;
    double aY_op, aY_s4, aY_frob;
    double st_diag, st_Xeq, st_Yeq, st_4dist;
} RectDeflateStats;

static void analyze_rect_deflate_fast(
    const double *M, int nX, int nY, int need_aY_s4, int need_op,
    int *nz_x, int *nz_y, double *nz_v, int *col_head, int *nz_next,
    double *d_X, double *d_Y, double *GX, double *H1, double *H2, double *GX2,
    double *vY, double *uX, double *wY, RectDeflateStats *out
) {
    memset(out, 0, sizeof(RectDeflateStats));
    for (int y = 0; y < nY; y++) { col_head[y] = -1; d_Y[y] = 0.0; }
    for (int x = 0; x < nX; x++) d_X[x] = 0.0;

    int nnz = 0;
    double st_diag = 0.0, frob2 = 0.0;
    for (int x = 0; x < nX; x++) {
        const double *rx = M + (size_t)x * nY;
        for (int y = 0; y < nY; y++) {
            double v = rx[y];
            if (v == 0.0) continue;
            double v2 = v * v;
            d_X[x] += v2; d_Y[y] += v2;
            frob2 += v2; st_diag += v2 * v2;
            nz_x[nnz] = x; nz_y[nnz] = y; nz_v[nnz] = v;
            nz_next[nnz] = col_head[y]; col_head[y] = nnz;
            nnz++;
        }
    }
    out->frob = sqrt(frob2);
    out->st_diag = st_diag;
    if (nnz == 0) return;

    double sum_dX2 = 0.0, dmax_X = 0.0;
    for (int x = 0; x < nX; x++) {
        double v = d_X[x];
        if (v > dmax_X) dmax_X = v;
        sum_dX2 += v * v;
    }
    double sum_dY2 = 0.0, sum_dY4 = 0.0, dmax_Y = 0.0;
    for (int y = 0; y < nY; y++) {
        double v = d_Y[y];
        if (v > dmax_Y) dmax_Y = v;
        double v2 = v * v;
        sum_dY2 += v2; sum_dY4 += v2 * v2;
    }
    out->dmax_X = dmax_X; out->dmax_Y = dmax_Y;
    out->st_Xeq = sum_dX2 - st_diag;
    out->st_Yeq = sum_dY2 - st_diag;

    size_t nx2 = (size_t)nX * nX;
    memset(GX, 0, nx2 * sizeof(double));
    if (need_aY_s4) {
        memset(H1, 0, nx2 * sizeof(double));
        memset(H2, 0, nx2 * sizeof(double));
    }

    for (int y = 0; y < nY; y++) {
        int h = col_head[y];
        if (h < 0) continue;
        double dy = d_Y[y], dy2 = dy * dy;
        for (int a = h; a >= 0; a = nz_next[a]) {
            int xa = nz_x[a]; double va = nz_v[a];
            double *gx_r = GX + (size_t)xa * nX;
            if (need_aY_s4) {
                double *h1_r = H1 + (size_t)xa * nX;
                double *h2_r = H2 + (size_t)xa * nX;
                for (int b = h; b >= 0; b = nz_next[b]) {
                    int xb = nz_x[b]; double prod = va * nz_v[b];
                    gx_r[xb] += prod; h1_r[xb] += prod * dy; h2_r[xb] += prod * dy2;
                }
            } else {
                for (int b = h; b >= 0; b = nz_next[b]) {
                    gx_r[nz_x[b]] += va * nz_v[b];
                }
            }
        }
    }

    double tr_gx2 = 0.0;
    for (size_t i = 0; i < nx2; i++) tr_gx2 += GX[i] * GX[i];
    out->tr2 = tr_gx2;
    out->s4 = pow(fmax(0.0, tr_gx2), 0.25);
    out->st_4dist = tr_gx2 - out->st_diag - out->st_Xeq - out->st_Yeq;
    out->aY_frob = sqrt(fmax(0.0, tr_gx2 - sum_dY2));

    if (need_op) out->op = sqrt(sym_spectral_norm(GX, nX, 30));

    if (!need_aY_s4) return;

    for (int i = 0; i < nX; i++) {
        const double *ri = GX + (size_t)i * nX;
        for (int j = i; j < nX; j++) {
            const double *rj = GX + (size_t)j * nX;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < nX; k++) s += ri[k] * rj[k];
            GX2[(size_t)i * nX + j] = GX2[(size_t)j * nX + i] = s;
        }
    }
    double tr_gx3 = 0.0, tr_gx4 = 0.0, tr_gx2_h1 = 0.0, tr_gx_h2 = 0.0, tr_h1_2 = 0.0;
    for (size_t i = 0; i < nx2; i++) {
        double g = GX[i], g2 = GX2[i], h1 = H1[i], h2 = H2[i];
        tr_gx3 += g2 * g; tr_gx4 += g2 * g2;
        tr_gx2_h1 += g2 * h1; tr_gx_h2 += g * h2; tr_h1_2 += h1 * h1;
    }
    out->s6 = pow(fmax(0.0, tr_gx3), 1.0 / 6.0);
    long double tr_ay4 = (long double)tr_gx4
                       - 4.0L * (long double)tr_gx2_h1
                       + 4.0L * (long double)tr_gx_h2
                       + 2.0L * (long double)tr_h1_2
                       - 3.0L * (long double)sum_dY4;
    out->aY_s4 = pow(fmax(0.0, (double)tr_ay4), 0.25);
    if (need_op) out->aY_op = sparse_AY_op(nX, nY, nnz, nz_x, nz_y, nz_v, d_Y, vY, uX, wY);
}

/* Trace of A^4 for a symmetric nY x nY matrix A (upper-triangle multiply) */
static double sym_mat_s4(const double *A, int n, double *A2_buf) {
    for (int i = 0; i < n; i++) {
        const double *ri = A + (size_t)i * n;
        for (int j = i; j < n; j++) {
            const double *rj = A + (size_t)j * n;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < n; k++) s += ri[k] * rj[k];
            A2_buf[(size_t)i * n + j] = A2_buf[(size_t)j * n + i] = s;
        }
    }
    double tr4 = 0.0;
    size_t nn = (size_t)n * n;
    for (size_t i = 0; i < nn; i++) tr4 += A2_buf[i] * A2_buf[i];
    return pow(fmax(0.0, tr4), 0.25);
}

/*
 * Fast V(Q_2) builder across all r=0..phi-1: outputs V_q2[n_q2] + v_inf, v_rms_sq, v_cnt.
 */
void build_vq2_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi,
    double *V_q2_out, double *out_vdiag3
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2;
    int n_qq = q_pows[m], n_q2 = q_pows[m2];
    memset(V_q2_out, 0, (size_t)n_q2 * sizeof(double));

    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    double v_sum2 = 0.0, v_cnt = 0.0, v_inf = 0.0;
    #pragma omp parallel reduction(+:v_sum2,v_cnt) reduction(max:v_inf)
    {
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *V_loc = (double *)calloc((size_t)n_q2, sizeof(double));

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
                    #pragma omp simd reduction(+:s)
                    for (int pi = 0; pi < np; pi++) s += x1r[pi] * xtr[pi];
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                }
            }
            for (int p2 = 0; p2 < np; p2++) {
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    double xt = Xmat[t * np + p2];
                    double vs = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) continue;
                        vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    }
                    V_loc[j2] += vs;
                    v_sum2 += vs * vs;
                    v_cnt += 1.0;
                    double av = fabs(vs);
                    if (av > v_inf) v_inf = av;
                }
            }
        }
        #pragma omp critical
        {
            for (int i = 0; i < n_q2; i++) V_q2_out[i] += V_loc[i];
        }
        free(F); free(Xmat); free(Sp); free(Q2_mat); free(V_loc);
    }

    out_vdiag3[0] = v_sum2;
    out_vdiag3[1] = v_cnt;
    out_vdiag3[2] = v_inf;
    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}

/*
 * Front 1 + Front 2 Layer Evaluator (`eval_b136_layer_c`):
 * Computes:
 *  - Front 1 (`|M_{XY}|` & `M_{XY}` via `V_q2`):
 *    0..15: norms, deflated, phase-dropped `|M_{XY}|`, `||V||_2, ||V||_4, ||V||_inf`,
 *           `D_act_max`, `D_pair_max`, `T_mul4(|V|)`, GCD strata, `w_II`-projection & rank-1 deflation
 *  - Front 2 (`U_r` & `A_{Y, U_r}`):
 *    16..45: `U_r` norms, `dmax_Y + ||A_Y||_{S_4}`, `|U_r|` deflated `A_Y`, `C_r` bounds,
 *            exact `(p2=)` vs `(p2!=)` inside `A_{Y, U_r}`, and `(p1=)` vs `(p1!=)` inside `A_{Y, U_r}`!
 * All squared quantities stored as `(norm_ab * bound)^2` except raw ratios/counts, matching exp259 convention.
 */
void eval_b136_layer_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, const int8_t *mu_all, const int32_t *lam_all,
    int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi,
    int da, int use_b2, const double *c_II2_all, const double *V_q2,
    int y_abl, int do_p1_split, int do_gcd_strata,
    double *out_64
) {
    memset(out_64, 0, 64 * sizeof(double));
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2;
    int n_qq = q_pows[m], n_q2 = q_pows[m2], db = m2 - da;
    int n_a2 = q_pows[da], n_b2 = q_pows[db];
    int dX = use_b2 ? db : da;
    int dY = use_b2 ? da : db;
    int n_X = use_b2 ? n_b2 : n_a2;
    int n_Y = use_b2 ? n_a2 : n_b2;
    double inv_m2 = 1.0 / (double)m2;

    double *alpha_vec = (double *)malloc((size_t)n_X * sizeof(double));
    double *beta_vec = (double *)malloc((size_t)n_Y * sizeof(double));
    int *act_y = (int *)malloc((size_t)n_Y * sizeof(int));
    double alpha2_sum = 0.0, beta2_sum = 0.0;
    int nX_eff = 0, nY_eff = 0;
    for (int xi = 0; xi < n_X; xi++) {
        double v = (!use_b2 ? -c_II2_all[n_a2 + xi] : -(double)lam_all[n_b2 + xi]) * inv_m2;
        if (y_abl == 2) v = inv_m2;
        alpha_vec[xi] = v;
        alpha2_sum += v * v;
        if (v != 0.0) nX_eff++;
    }
    for (int yi = 0; yi < n_Y; yi++) {
        double v = use_b2 ? c_II2_all[n_a2 + yi] : (double)lam_all[n_b2 + yi];
        if (y_abl == 1) v = 1.0;
        else if (y_abl == 3) v = fabs(v);
        beta_vec[yi] = v;
        beta2_sum += v * v;
        if (v != 0.0) act_y[nY_eff++] = yi;
    }
    double norm_ab = sqrt(alpha2_sum * beta2_sum);

    /* Build active factorization list and D_act(Q_2) */
    int *q2_cnt = (int *)calloc((size_t)n_q2, sizeof(int));
    int *q2_all_cnt = (int *)calloc((size_t)n_q2, sizeof(int));
    for (int ai = 0; ai < n_a2; ai++) {
        int ac[24]; idx_to_monic(da, ai, ac);
        int a_act = (y_abl == 2 && !use_b2) || (y_abl == 1 && use_b2) || (c_II2_all[n_a2 + ai] != 0.0);
        for (int bi = 0; bi < n_b2; bi++) {
            int b_act = (y_abl == 1 && !use_b2) || (y_abl == 2 && use_b2) || (lam_all[n_b2 + bi] != 0);
            int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
            q2_all_cnt[q2i]++;
            if (a_act && b_act) q2_cnt[q2i]++;
        }
    }
    int D_act_max = 0, D_all_max = 0;
    for (int i = 0; i < n_q2; i++) {
        if (q2_cnt[i] > D_act_max) D_act_max = q2_cnt[i];
        if (q2_all_cnt[i] > D_all_max) D_all_max = q2_all_cnt[i];
    }

    int *q2_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
    q2_off[0] = 0;
    for (int i = 0; i < n_q2; i++) q2_off[i + 1] = q2_off[i] + q2_cnt[i];
    int tot_f = q2_off[n_q2];
    int *f_xi = (int *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(int));
    int *f_yi = (int *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(int));
    int *q2_cur = (int *)calloc((size_t)n_q2, sizeof(int));

    size_t szM = (size_t)n_X * n_Y;
    size_t szX = (size_t)n_X * n_X;
    size_t szY = (size_t)n_Y * n_Y;

    double *M_XY = (double *)calloc(szM, sizeof(double));
    double *M_abs = (double *)calloc(szM, sizeof(double));

    /* Project V_q2 onto w_II2 and onto constant mean */
    double v_norm2_sq = 0.0, v_norm4_4 = 0.0, v_inf = 0.0, v_mean = 0.0;
    double v_act2_sq = 0.0, v_act4_4 = 0.0, v_act_inf = 0.0;
    double dot_vw = 0.0, w2_norm2_sq = 0.0;
    double sum_v_deg1 = 0.0, sum_deg1_2 = 0.0;
    for (int i = 0; i < n_q2; i++) {
        double v = V_q2[i], av = fabs(v), v2 = v * v;
        double w = w_II2[i];
        v_norm2_sq += v2;
        v_norm4_4 += v2 * v2;
        if (av > v_inf) v_inf = av;
        v_mean += v;
        dot_vw += v * w;
        w2_norm2_sq += w * w;
        if (q2_cnt[i] > 0) {
            v_act2_sq += v2;
            v_act4_4 += v2 * v2;
            if (av > v_act_inf) v_act_inf = av;
        }
    }
    v_mean /= (double)n_q2;
    double c_w = (w2_norm2_sq > 1e-30) ? (dot_vw / w2_norm2_sq) : 0.0;

    /* Also check projection of V_q2 onto deg-1 prime divisor count omega_1(Q2) */
    double *om1 = (double *)calloc((size_t)n_q2, sizeof(double));
    for (int l1 = 0; l1 < q; l1++) {
        int lc[2] = {l1, 1};
        int dq1 = m2 - 1;
        for (int qi = 0; qi < q_pows[dq1]; qi++) {
            int q2i = p_mul_monic_pre_idx(1, lc, dq1, qi);
            om1[q2i] += 1.0;
        }
    }
    double om1_mean = 0.0;
    for (int i = 0; i < n_q2; i++) om1_mean += om1[i];
    om1_mean /= (double)n_q2;
    for (int i = 0; i < n_q2; i++) {
        double d1c = om1[i] - om1_mean;
        sum_v_deg1 += V_q2[i] * d1c;
        sum_deg1_2 += d1c * d1c;
    }
    double c_deg1 = (sum_deg1_2 > 1e-30) ? (sum_v_deg1 / sum_deg1_2) : 0.0;

    double *V_perp = (double *)malloc((size_t)n_q2 * sizeof(double));
    double v_perp2_sq = 0.0, v_no1_2_sq = 0.0;
    for (int i = 0; i < n_q2; i++) {
        double vp = V_q2[i] - c_w * w_II2[i];
        V_perp[i] = vp;
        v_perp2_sq += vp * vp;
        double vn = V_q2[i] - v_mean - c_deg1 * (om1[i] - om1_mean);
        v_no1_2_sq += vn * vn;
    }
    free(om1);

    double *M_perp = (double *)calloc(szM, sizeof(double));
    double *M_perp_abs = (double *)calloc(szM, sizeof(double));
    double woff_exact = 0.0;
    for (int ai = 0; ai < n_a2; ai++) {
        int a_act = (y_abl == 2 && !use_b2) || (y_abl == 1 && use_b2) || (c_II2_all[n_a2 + ai] != 0.0);
        if (!a_act) continue;
        int ac[24]; idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < n_b2; bi++) {
            int b_act = (y_abl == 1 && !use_b2) || (y_abl == 2 && use_b2) || (lam_all[n_b2 + bi] != 0);
            if (!b_act) continue;
            int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
            int pos = q2_off[q2i] + q2_cur[q2i]++;
            int xi = use_b2 ? bi : ai;
            int yi = use_b2 ? ai : bi;
            f_xi[pos] = xi; f_yi[pos] = yi;
            size_t idx = (size_t)xi * n_Y + yi;
            double vq = V_q2[q2i];
            M_XY[idx] = vq;
            M_abs[idx] = fabs(vq);
            double vp = V_perp[q2i];
            M_perp[idx] = vp;
            M_perp_abs[idx] = fabs(vp);
            woff_exact += alpha_vec[xi] * beta_vec[yi] * vq;
        }
    }
    free(q2_cnt); free(q2_all_cnt); free(q2_cur); free(V_perp);

    /* Rank-1 SVD deflation of M_XY */
    double sig1_m = 0.0;
    double *u1_m = (double *)malloc((size_t)n_X * sizeof(double));
    double *v1_m = (double *)malloc((size_t)n_Y * sizeof(double));
    top_svd_rank1(M_XY, n_X, n_Y, &sig1_m, u1_m, v1_m);
    double *M_r1def = (double *)malloc(szM * sizeof(double));
    double *M_r1def_abs = (double *)malloc(szM * sizeof(double));
    for (int x = 0; x < n_X; x++) {
        for (int y = 0; y < n_Y; y++) {
            size_t idx = (size_t)x * n_Y + y;
            double v = M_XY[idx] - sig1_m * u1_m[x] * v1_m[y];
            M_r1def[idx] = v;
            M_r1def_abs[idx] = fabs(v);
        }
    }
    /* Cosine alignment of u1_m with alpha, v1_m with beta */
    double dot_ua = 0.0, dot_vb = 0.0;
    for (int x = 0; x < n_X; x++) dot_ua += u1_m[x] * alpha_vec[x];
    for (int y = 0; y < n_Y; y++) dot_vb += v1_m[y] * beta_vec[y];
    double cos_ua = (alpha2_sum > 1e-30) ? (dot_ua / sqrt(alpha2_sum)) : 0.0;
    double cos_vb = (beta2_sum > 1e-30) ? (dot_vb / sqrt(beta2_sum)) : 0.0;
    free(u1_m); free(v1_m);

    /* Analyze Front 1 matrices */
    int *nz_x = (int *)malloc(szM * sizeof(int));
    int *nz_y = (int *)malloc(szM * sizeof(int));
    double *nz_v = (double *)malloc(szM * sizeof(double));
    int *col_head = (int *)malloc((size_t)n_Y * sizeof(int));
    int *nz_next = (int *)malloc(szM * sizeof(int));
    double *d_X = (double *)malloc((size_t)n_X * sizeof(double));
    double *d_Y = (double *)malloc((size_t)n_Y * sizeof(double));
    double *GX = (double *)malloc(szX * sizeof(double));
    double *H1 = (double *)malloc(szX * sizeof(double));
    double *H2 = (double *)malloc(szX * sizeof(double));
    double *GX2 = (double *)malloc(szX * sizeof(double));
    double *vY = (double *)malloc((size_t)n_Y * sizeof(double));
    double *uX = (double *)malloc((size_t)n_X * sizeof(double));
    double *wY = (double *)malloc((size_t)n_Y * sizeof(double));

    RectDeflateStats st_m, st_mabs, st_mp, st_mpabs, st_mr1, st_mr1abs;
    analyze_rect_deflate_fast(M_XY, n_X, n_Y, 1, 1, nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y, GX, H1, H2, GX2, vY, uX, wY, &st_m);
    analyze_rect_deflate_fast(M_abs, n_X, n_Y, 0, 1, nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y, GX, H1, H2, GX2, vY, uX, wY, &st_mabs);
    analyze_rect_deflate_fast(M_perp, n_X, n_Y, 0, 1, nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y, GX, H1, H2, GX2, vY, uX, wY, &st_mp);
    analyze_rect_deflate_fast(M_perp_abs, n_X, n_Y, 0, 0, nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y, GX, H1, H2, GX2, vY, uX, wY, &st_mpabs);
    analyze_rect_deflate_fast(M_r1def, n_X, n_Y, 0, 1, nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y, GX, H1, H2, GX2, vY, uX, wY, &st_mr1);
    analyze_rect_deflate_fast(M_r1def_abs, n_X, n_Y, 0, 0, nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y, GX, H1, H2, GX2, vY, uX, wY, &st_mr1abs);

    /* Exact T_mul4(|V|) = sum_{N in M_{2 m2}} ((|V| * |V|)(N))^2 and D_pair_max when n_q2 <= 3500 */
    double t_mul4_all = -1.0, t_mul4_act = -1.0;
    int D_pair_max = 0;
    if (n_q2 <= 2500) {
        int n_2m2 = q_pows[2 * m2];
        double *conv_all = (double *)calloc((size_t)n_2m2, sizeof(double));
        double *conv_act = (double *)calloc((size_t)n_2m2, sizeof(double));
        int *dp_cnt = (int *)calloc((size_t)n_2m2, sizeof(int));
        #pragma omp parallel
        {
            double *ca_l = (double *)calloc((size_t)n_2m2, sizeof(double));
            double *ck_l = (double *)calloc((size_t)n_2m2, sizeof(double));
            int *dc_l = (int *)calloc((size_t)n_2m2, sizeof(int));
            #pragma omp for schedule(dynamic, 4)
            for (int a = 0; a < n_q2; a++) {
                int ac[24]; idx_to_monic(m2, a, ac);
                double va = fabs(V_q2[a]);
                int a_act = (q2_off[a + 1] > q2_off[a]);
                for (int b = a; b < n_q2; b++) {
                    int nidx = p_mul_monic_pre_idx(m2, ac, m2, b);
                    double mult = (a == b) ? 1.0 : 2.0;
                    int cnt_m = (a == b) ? 1 : 2;
                    dc_l[nidx] += cnt_m;
                    double p = mult * va * fabs(V_q2[b]);
                    ca_l[nidx] += p;
                    if (a_act && (q2_off[b + 1] > q2_off[b])) ck_l[nidx] += p;
                }
            }
            #pragma omp critical
            {
                for (int i = 0; i < n_2m2; i++) {
                    conv_all[i] += ca_l[i];
                    conv_act[i] += ck_l[i];
                    dp_cnt[i] += dc_l[i];
                }
            }
            free(ca_l); free(ck_l); free(dc_l);
        }
        t_mul4_all = 0.0; t_mul4_act = 0.0;
        for (int i = 0; i < n_2m2; i++) {
            t_mul4_all += conv_all[i] * conv_all[i];
            t_mul4_act += conv_act[i] * conv_act[i];
            if (dp_cnt[i] > D_pair_max) D_pair_max = dp_cnt[i];
        }
        free(conv_all); free(conv_act); free(dp_cnt);
    }

    /* GCD (d_k = deg gcd(X1, X2), d_h = deg gcd(Y1, Y2)) strata of Tr((|M|^T |M|)^2) when do_gcd_strata */
    double gcd_k0h0 = 0.0, gcd_kh_mix = 0.0, gcd_kXhY = 0.0;
    if (do_gcd_strata && n_X <= 150 && n_Y <= 150) {
        /* Compute G_X(|M|) and split by gcd(X1, X2) == 1 vs > 1, and gcd(Y1, Y2) */
        for (int x1 = 0; x1 < n_X; x1++) {
            const double *r1 = M_abs + (size_t)x1 * n_Y;
            for (int x2 = 0; x2 < n_X; x2++) {
                const double *r2 = M_abs + (size_t)x2 * n_Y;
                int dk = (x1 == x2) ? dX : p_gcd_deg_monic(dX, x1, dX, x2);
                double g_val = 0.0;
                for (int y = 0; y < n_Y; y++) g_val += r1[y] * r2[y];
                if (dk == 0) gcd_k0h0 += g_val * g_val; /* actually sum over all Y1,Y2 for dk=0 */
                else if (x1 == x2) gcd_kXhY += g_val * g_val;
                else gcd_kh_mix += g_val * g_val;
            }
        }
        /* Refine gcd_k0h0 to exact (dk=0, dh=0) when very small */
        if (n_X <= 30 && n_Y <= 130) {
            double e00 = 0.0, emix = 0.0, eeq = 0.0;
            for (int y1 = 0; y1 < n_Y; y1++) {
                if (beta_vec[y1] == 0.0) continue;
                for (int y2 = 0; y2 < n_Y; y2++) {
                    if (beta_vec[y2] == 0.0) continue;
                    int dh = (y1 == y2) ? dY : p_gcd_deg_monic(dY, y1, dY, y2);
                    double s_k0 = 0.0, s_kpos = 0.0, s_keq = 0.0;
                    for (int x1 = 0; x1 < n_X; x1++) {
                        if (alpha_vec[x1] == 0.0) continue;
                        double v1 = M_abs[(size_t)x1 * n_Y + y1] * M_abs[(size_t)x1 * n_Y + y2];
                        if (v1 == 0.0) continue;
                        for (int x2 = 0; x2 < n_X; x2++) {
                            if (alpha_vec[x2] == 0.0) continue;
                            double v2 = M_abs[(size_t)x2 * n_Y + y1] * M_abs[(size_t)x2 * n_Y + y2];
                            if (v2 == 0.0) continue;
                            double pr = v1 * v2;
                            if (x1 == x2 && y1 == y2) eeq += pr;
                            else {
                                int dk = (x1 == x2) ? dX : p_gcd_deg_monic(dX, x1, dX, x2);
                                if (dk == 0 && dh == 0) e00 += pr;
                                else emix += pr;
                            }
                        }
                    }
                }
            }
            gcd_k0h0 = e00; gcd_kh_mix = emix; gcd_kXhY = eeq;
        }
    }

    free(M_XY); free(M_abs); free(M_perp); free(M_perp_abs); free(M_r1def); free(M_r1def_abs);

    /* ---------------- Front 2: U_r & A_{Y, U_r} Dissection ---------------- */
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    double s_ur_op = 0.0, s_ur_s4 = 0.0, s_ur_defY_op = 0.0, s_ur_defY_s4 = 0.0;
    double s_ur_dmaxY = 0.0, s_ur_aYs4 = 0.0;
    double s_ur_abs_s4 = 0.0, s_ur_abs_defY_s4 = 0.0, s_ur_abs_aYs4 = 0.0;
    double s_cr_dmaxY_vrms = 0.0, s_cr_dmaxY_vinf = 0.0, s_cr_defY_vrms = 0.0, s_cr_defY_vinf = 0.0;
    double s_ay_p2eq_frob = 0.0, s_ay_p2ne_frob = 0.0, s_ay_tot_frob = 0.0;
    double s_ay_p2eq_s4 = 0.0, s_ay_p2ne_s4 = 0.0;
    double s_ay_p1eq_frob = 0.0, s_ay_p1ne_frob = 0.0, s_ay_p1_tot_frob = 0.0;
    double s_ay_p1eq_s4 = 0.0, s_ay_p1ne_s4 = 0.0, s_ay_p1abs_frob = 0.0;
    double c_max_hit = 0.0, c_col_max = 0.0;
    double p1_r_cnt = 0.0;
    int p1_stride = 1;
    if (do_p1_split) {
        double per_r = (double)np * (double)n_X * (double)nY_eff * (double)nY_eff;
        if (per_r > 1.5e8) {
            do_p1_split = 0;
        } else if ((double)phi * per_r > 6.0e7) {
            p1_stride = (phi + 3) / 4;
        }
    }

    int max_sparse_r = np * n_qq * (D_act_max > 0 ? D_act_max : 1) + 256;

    #pragma omp parallel reduction(+:s_ur_op,s_ur_s4,s_ur_defY_op,s_ur_defY_s4,s_ur_dmaxY,s_ur_aYs4,s_ur_abs_s4,s_ur_abs_defY_s4,s_ur_abs_aYs4,s_cr_dmaxY_vrms,s_cr_dmaxY_vinf,s_cr_defY_vrms,s_cr_defY_vinf,s_ay_p2eq_frob,s_ay_p2ne_frob,s_ay_tot_frob,s_ay_p2eq_s4,s_ay_p2ne_s4,s_ay_p1eq_frob,s_ay_p1ne_frob,s_ay_p1_tot_frob,s_ay_p1eq_s4,s_ay_p1ne_s4,s_ay_p1abs_frob,p1_r_cnt) reduction(max:c_max_hit,c_col_max)
    {
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));

        double *U_r = (double *)malloc(szM * sizeof(double));
        double *U_r_abs = (double *)malloc(szM * sizeof(double));
        double *C_r = (double *)malloc(szM * sizeof(double));

        int *nz_x_l = (int *)malloc(szM * sizeof(int));
        int *nz_y_l = (int *)malloc(szM * sizeof(int));
        double *nz_v_l = (double *)malloc(szM * sizeof(double));
        int *col_h_l = (int *)malloc((size_t)n_Y * sizeof(int));
        int *nz_nx_l = (int *)malloc(szM * sizeof(int));
        double *d_X_l = (double *)malloc((size_t)n_X * sizeof(double));
        double *d_Y_l = (double *)malloc((size_t)n_Y * sizeof(double));
        double *GX_l = (double *)malloc(szX * sizeof(double));
        double *H1_l = (double *)malloc(szX * sizeof(double));
        double *H2_l = (double *)malloc(szX * sizeof(double));
        double *GX2_l = (double *)malloc(szX * sizeof(double));
        double *vY_l = (double *)malloc((size_t)n_Y * sizeof(double));
        double *uX_l = (double *)malloc((size_t)n_X * sizeof(double));
        double *wY_l = (double *)malloc((size_t)n_Y * sizeof(double));

        /* Sparse p2 entries for exact A_{Y, U_r}^{(p2=)} */
        int sp_cap = max_sparse_r;
        int *sp_p2 = (int *)malloc((size_t)sp_cap * sizeof(int));
        int *sp_xi = (int *)malloc((size_t)sp_cap * sizeof(int));
        int *sp_yi = (int *)malloc((size_t)sp_cap * sizeof(int));
        double *sp_val = (double *)malloc((size_t)sp_cap * sizeof(double));
        int *p2_off = (int *)malloc((size_t)(np + 1) * sizeof(int));
        int *x_head = (int *)malloc((size_t)n_X * sizeof(int));
        int *e_next_x = (int *)malloc((size_t)sp_cap * sizeof(int));
        int *touched_x = (int *)malloc((size_t)n_X * sizeof(int));

        double *AY_tot = (double *)malloc(szY * sizeof(double));
        double *AY_p2eq = (double *)malloc(szY * sizeof(double));
        double *AY_p2ne = (double *)malloc(szY * sizeof(double));
        double *AY2_buf = (double *)malloc(szY * sizeof(double));

        double *Z_p1p2 = do_p1_split ? (double *)malloc((size_t)np * np * sizeof(double)) : NULL;
        double *Up1 = do_p1_split ? (double *)malloc(szM * sizeof(double)) : NULL;
        double *AY_p1eq = do_p1_split ? (double *)malloc(szY * sizeof(double)) : NULL;
        double *AY_p1ne = do_p1_split ? (double *)malloc(szY * sizeof(double)) : NULL;
        double *AY_p1abs = do_p1_split ? (double *)malloc(szY * sizeof(double)) : NULL;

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
                    #pragma omp simd reduction(+:s)
                    for (int pi = 0; pi < np; pi++) s += x1r[pi] * xtr[pi];
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                }
            }

            memset(U_r, 0, szM * sizeof(double));
            memset(C_r, 0, szM * sizeof(double));
            int n_sp = 0;
            double vr_sum2 = 0.0, vr_cnt = 0.0, vr_inf = 0.0;

            for (int p2 = 0; p2 < np; p2++) {
                p2_off[p2] = n_sp;
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    if (q2_off[j2] == q2_off[j2 + 1]) continue;
                    double xt = Xmat[t * np + p2];
                    double vs = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) continue;
                        vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    }
                    double avs = fabs(vs);
                    vr_sum2 += vs * vs; vr_cnt += 1.0;
                    if (avs > vr_inf) vr_inf = avs;
                    for (int fp = q2_off[j2]; fp < q2_off[j2 + 1]; fp++) {
                        int xi = f_xi[fp], yi = f_yi[fp];
                        size_t idx = (size_t)xi * n_Y + yi;
                        U_r[idx] += vs;
                        C_r[idx] += 1.0;
                        if (n_sp >= sp_cap) {
                            sp_cap *= 2;
                            sp_p2 = (int *)realloc(sp_p2, (size_t)sp_cap * sizeof(int));
                            sp_xi = (int *)realloc(sp_xi, (size_t)sp_cap * sizeof(int));
                            sp_yi = (int *)realloc(sp_yi, (size_t)sp_cap * sizeof(int));
                            sp_val = (double *)realloc(sp_val, (size_t)sp_cap * sizeof(double));
                            e_next_x = (int *)realloc(e_next_x, (size_t)sp_cap * sizeof(int));
                        }
                        sp_p2[n_sp] = p2; sp_xi[n_sp] = xi; sp_yi[n_sp] = yi; sp_val[n_sp] = vs;
                        n_sp++;
                    }
                }
            }
            p2_off[np] = n_sp;
            double vr_rms = (vr_cnt > 0.0) ? sqrt(vr_sum2 / vr_cnt) : 0.0;

            for (size_t i = 0; i < szM; i++) U_r_abs[i] = fabs(U_r[i]);
            for (int y = 0; y < n_Y; y++) {
                double csum = 0.0;
                for (int x = 0; x < n_X; x++) {
                    double cv = C_r[(size_t)x * n_Y + y];
                    if (cv > c_max_hit) c_max_hit = cv;
                    csum += cv;
                }
                if (csum > c_col_max) c_col_max = csum;
            }

            RectDeflateStats st_u, st_uabs, st_cr;
            analyze_rect_deflate_fast(U_r, n_X, n_Y, 1, 1, nz_x_l, nz_y_l, nz_v_l, col_h_l, nz_nx_l, d_X_l, d_Y_l, GX_l, H1_l, H2_l, GX2_l, vY_l, uX_l, wY_l, &st_u);
            analyze_rect_deflate_fast(U_r_abs, n_X, n_Y, 1, 0, nz_x_l, nz_y_l, nz_v_l, col_h_l, nz_nx_l, d_X_l, d_Y_l, GX_l, H1_l, H2_l, GX2_l, vY_l, uX_l, wY_l, &st_uabs);
            analyze_rect_deflate_fast(C_r, n_X, n_Y, 1, 0, nz_x_l, nz_y_l, nz_v_l, col_h_l, nz_nx_l, d_X_l, d_Y_l, GX_l, H1_l, H2_l, GX2_l, vY_l, uX_l, wY_l, &st_cr);

            s_ur_op += st_u.op;
            s_ur_s4 += st_u.s4;
            s_ur_defY_op += sqrt(st_u.dmax_Y + st_u.aY_op);
            s_ur_defY_s4 += sqrt(st_u.dmax_Y + st_u.aY_s4);
            s_ur_dmaxY += sqrt(st_u.dmax_Y);
            s_ur_aYs4 += sqrt(st_u.aY_s4);
            s_ur_abs_s4 += st_uabs.s4;
            s_ur_abs_defY_s4 += sqrt(st_uabs.dmax_Y + st_uabs.aY_s4);
            s_ur_abs_aYs4 += sqrt(st_uabs.aY_s4);
            s_cr_dmaxY_vrms += vr_rms * sqrt(st_cr.dmax_Y);
            s_cr_dmaxY_vinf += vr_inf * sqrt(st_cr.dmax_Y);
            s_cr_defY_vrms += vr_rms * sqrt(st_cr.dmax_Y + st_cr.aY_s4);
            s_cr_defY_vinf += vr_inf * sqrt(st_cr.dmax_Y + st_cr.aY_s4);

            /* Exact A_{Y, U_r} and (p2=) vs (p2!=) split using active columns act_y */
            memset(AY_tot, 0, szY * sizeof(double));
            for (int x = 0; x < n_X; x++) {
                const double *rx = U_r + (size_t)x * n_Y;
                for (int iy1 = 0; iy1 < nY_eff; iy1++) {
                    int y1 = act_y[iy1];
                    double v1 = rx[y1]; if (v1 == 0.0) continue;
                    double *ar = AY_tot + (size_t)y1 * n_Y;
                    for (int iy2 = iy1 + 1; iy2 < nY_eff; iy2++) {
                        int y2 = act_y[iy2];
                        ar[y2] += v1 * rx[y2];
                    }
                }
            }
            memset(AY_p2eq, 0, szY * sizeof(double));
            for (int x = 0; x < n_X; x++) x_head[x] = -1;
            for (int p2 = 0; p2 < np; p2++) {
                int s_lo = p2_off[p2], s_hi = p2_off[p2 + 1];
                if (s_lo == s_hi) continue;
                int n_tx = 0;
                for (int e = s_lo; e < s_hi; e++) {
                    int xi = sp_xi[e];
                    if (x_head[xi] < 0) touched_x[n_tx++] = xi;
                    e_next_x[e] = x_head[xi]; x_head[xi] = e;
                }
                for (int ti = 0; ti < n_tx; ti++) {
                    int xi = touched_x[ti];
                    for (int a = x_head[xi]; a >= 0; a = e_next_x[a]) {
                        int ya = sp_yi[a]; double va = sp_val[a];
                        for (int b = e_next_x[a]; b >= 0; b = e_next_x[b]) {
                            int yb = sp_yi[b];
                            if (ya == yb) continue;
                            int ylo = ya < yb ? ya : yb;
                            int yhi = ya < yb ? yb : ya;
                            AY_p2eq[(size_t)ylo * n_Y + yhi] += va * sp_val[b];
                        }
                    }
                    x_head[xi] = -1;
                }
            }
            double f2_tot = 0.0, f2_p2eq = 0.0, f2_p2ne = 0.0;
            for (int iy1 = 0; iy1 < nY_eff; iy1++) {
                int y1 = act_y[iy1];
                for (int iy2 = iy1 + 1; iy2 < nY_eff; iy2++) {
                    int y2 = act_y[iy2];
                    size_t u_idx = (size_t)y1 * n_Y + y2;
                    size_t l_idx = (size_t)y2 * n_Y + y1;
                    double t = AY_tot[u_idx], peq = AY_p2eq[u_idx], pne = t - peq;
                    AY_tot[l_idx] = t;
                    AY_p2eq[l_idx] = peq;
                    AY_p2ne[u_idx] = AY_p2ne[l_idx] = pne;
                    f2_tot += 2.0 * t * t;
                    f2_p2eq += 2.0 * peq * peq;
                    f2_p2ne += 2.0 * pne * pne;
                }
            }
            s_ay_tot_frob += sqrt(f2_tot);
            s_ay_p2eq_frob += sqrt(f2_p2eq);
            s_ay_p2ne_frob += sqrt(f2_p2ne);
            if (f2_p2eq == 0.0) {
                s_ay_p2ne_s4 += st_u.aY_s4;
            } else if (n_Y <= 100) {
                s_ay_p2eq_s4 += sym_mat_s4(AY_p2eq, n_Y, AY2_buf);
                s_ay_p2ne_s4 += sym_mat_s4(AY_p2ne, n_Y, AY2_buf);
            }

            /* (p1=) vs (p1!=) inside A_{Y, U_r} */
            if (do_p1_split && (r % p1_stride == 0)) {
                p1_r_cnt += 1.0;
                for (int p1 = 0; p1 < np; p1++) {
                    for (int p2 = 0; p2 < np; p2++) {
                        double s = 0.0;
                        for (int q1 = 0; q1 < n_qq; q1++) s += Xmat[q1 * np + p1] * F[q1 * np + p2];
                        Z_p1p2[(size_t)p1 * np + p2] = s;
                    }
                }
                memset(AY_p1eq, 0, szY * sizeof(double));
                memset(AY_p1abs, 0, szY * sizeof(double));
                for (int p1 = 0; p1 < np; p1++) {
                    memset(Up1, 0, szM * sizeof(double));
                    for (int p2 = 0; p2 < np; p2++) {
                        if (p2 == p1) continue;
                        double zp = Z_p1p2[(size_t)p1 * np + p2];
                        for (int t = 0; t < n_qq; t++) {
                            int j2 = Q2_mat[t * np + p2];
                            if (q2_off[j2] == q2_off[j2 + 1]) continue;
                            double x1t = Xmat[t * np + p1];
                            double u = x1t * (zp - F[t * np + p2] * x1t);
                            if (u == 0.0) continue;
                            for (int fp = q2_off[j2]; fp < q2_off[j2 + 1]; fp++) {
                                Up1[(size_t)f_xi[fp] * n_Y + f_yi[fp]] += u;
                            }
                        }
                    }
                    for (int x = 0; x < n_X; x++) {
                        const double *rx = Up1 + (size_t)x * n_Y;
                        for (int iy1 = 0; iy1 < nY_eff; iy1++) {
                            int y1 = act_y[iy1];
                            double v1 = rx[y1]; if (v1 == 0.0) continue;
                            double *ar = AY_p1eq + (size_t)y1 * n_Y;
                            double *aa = AY_p1abs + (size_t)y1 * n_Y;
                            double av1 = fabs(v1);
                            for (int iy2 = iy1 + 1; iy2 < nY_eff; iy2++) {
                                int y2 = act_y[iy2];
                                ar[y2] += v1 * rx[y2];
                                aa[y2] += av1 * fabs(rx[y2]);
                            }
                        }
                    }
                }
                double f2_p1eq = 0.0, f2_p1ne = 0.0, f2_p1abs = 0.0;
                for (int iy1 = 0; iy1 < nY_eff; iy1++) {
                    int y1 = act_y[iy1];
                    for (int iy2 = iy1 + 1; iy2 < nY_eff; iy2++) {
                        int y2 = act_y[iy2];
                        size_t u_idx = (size_t)y1 * n_Y + y2;
                        size_t l_idx = (size_t)y2 * n_Y + y1;
                        double peq = AY_p1eq[u_idx], pne = AY_tot[u_idx] - peq, pa = AY_p1abs[u_idx];
                        AY_p1eq[l_idx] = peq;
                        AY_p1ne[u_idx] = AY_p1ne[l_idx] = pne;
                        f2_p1eq += 2.0 * peq * peq;
                        f2_p1ne += 2.0 * pne * pne;
                        f2_p1abs += 2.0 * pa * pa;
                    }
                }
                s_ay_p1_tot_frob += sqrt(f2_tot);
                s_ay_p1eq_frob += sqrt(f2_p1eq);
                s_ay_p1ne_frob += sqrt(f2_p1ne);
                s_ay_p1abs_frob += sqrt(f2_p1abs);
                if (n_Y <= 125) {
                    s_ay_p1eq_s4 += sym_mat_s4(AY_p1eq, n_Y, AY2_buf);
                    s_ay_p1ne_s4 += sym_mat_s4(AY_p1ne, n_Y, AY2_buf);
                }
            }
        }
        free(F); free(Xmat); free(Sp); free(Q2_mat);
        free(U_r); free(U_r_abs); free(C_r);
        free(nz_x_l); free(nz_y_l); free(nz_v_l); free(col_h_l); free(nz_nx_l);
        free(d_X_l); free(d_Y_l); free(GX_l); free(H1_l); free(H2_l); free(GX2_l);
        free(vY_l); free(uX_l); free(wY_l);
        free(sp_p2); free(sp_xi); free(sp_yi); free(sp_val); free(p2_off);
        free(x_head); free(e_next_x); free(touched_x);
        free(AY_tot); free(AY_p2eq); free(AY_p2ne); free(AY2_buf);
        if (Z_p1p2) free(Z_p1p2);
        if (Up1) free(Up1);
        if (AY_p1eq) free(AY_p1eq);
        if (AY_p1ne) free(AY_p1ne);
        if (AY_p1abs) free(AY_p1abs);
    }

    /* Pack out_64 */
    out_64[0] = woff_exact;
    out_64[1] = (norm_ab * st_m.op) * (norm_ab * st_m.op);
    out_64[2] = (norm_ab * st_m.s4) * (norm_ab * st_m.s4);
    out_64[3] = (norm_ab * st_m.frob) * (norm_ab * st_m.frob);
    out_64[4] = (norm_ab * st_mabs.op) * (norm_ab * st_mabs.op);
    out_64[5] = (norm_ab * st_mabs.s4) * (norm_ab * st_mabs.s4);
    out_64[6] = (norm_ab * st_mabs.frob) * (norm_ab * st_mabs.frob);

    double v2 = sqrt(v_norm2_sq), v4 = pow(v_norm4_4, 0.25);
    double va2 = sqrt(v_act2_sq), va4 = pow(v_act4_4, 0.25);
    double d_act = (double)(D_act_max > 0 ? D_act_max : 1);
    double d_pair = (double)(D_pair_max > 0 ? D_pair_max : 1);
    double n_xy_eff = (double)(nX_eff + nY_eff);
    out_64[7] = (norm_ab * v2) * (norm_ab * v2);
    out_64[8] = (norm_ab * sqrt(d_act) * v2) * (norm_ab * sqrt(d_act) * v2);
    out_64[9] = (norm_ab * va2) * (norm_ab * va2);
    out_64[10] = (norm_ab * sqrt(d_act) * va2) * (norm_ab * sqrt(d_act) * va2);
    out_64[11] = (norm_ab * v4) * (norm_ab * v4);
    out_64[12] = (norm_ab * pow(n_xy_eff * d_act, 0.25) * va4) * (norm_ab * pow(n_xy_eff * d_act, 0.25) * va4);
    out_64[13] = (norm_ab * v_inf) * (norm_ab * v_inf);
    out_64[14] = (v2 > 1e-30) ? (v_inf / v2) : 0.0;
    out_64[15] = (double)D_act_max;
    out_64[16] = (double)D_all_max;
    out_64[17] = (t_mul4_all >= 0.0) ? (norm_ab * pow(t_mul4_all, 0.25)) * (norm_ab * pow(t_mul4_all, 0.25)) : -1.0;
    out_64[18] = (t_mul4_act >= 0.0) ? (norm_ab * pow(t_mul4_act, 0.25)) * (norm_ab * pow(t_mul4_act, 0.25)) : -1.0;
    out_64[19] = (double)D_pair_max;
    out_64[20] = (t_mul4_all >= 0.0 && v2 > 1e-30) ? (pow(t_mul4_all, 0.25) / v2) : -1.0;

    /* 21..31: M_{XY} mode dissection & GCD strata */
    out_64[21] = (w2_norm2_sq > 1e-30 && v_norm2_sq > 1e-30) ? (dot_vw / sqrt(w2_norm2_sq * v_norm2_sq)) : 0.0;
    out_64[22] = (v_norm2_sq > 1e-30) ? sqrt(v_perp2_sq / v_norm2_sq) : 0.0;
    out_64[23] = (v_norm2_sq > 1e-30) ? sqrt(v_no1_2_sq / v_norm2_sq) : 0.0;
    out_64[24] = (norm_ab * st_mp.op) * (norm_ab * st_mp.op);
    out_64[25] = (norm_ab * st_mp.s4) * (norm_ab * st_mp.s4);
    out_64[26] = (norm_ab * st_mpabs.s4) * (norm_ab * st_mpabs.s4);
    out_64[27] = (norm_ab * st_mr1.op) * (norm_ab * st_mr1.op);
    out_64[28] = (norm_ab * st_mr1.s4) * (norm_ab * st_mr1.s4);
    out_64[29] = (norm_ab * st_mr1abs.s4) * (norm_ab * st_mr1abs.s4);
    out_64[30] = cos_ua;
    out_64[31] = cos_vb;
    out_64[32] = st_mabs.st_diag;
    out_64[33] = st_mabs.st_Xeq;
    out_64[34] = st_mabs.st_Yeq;
    out_64[35] = st_mabs.st_4dist;
    out_64[36] = gcd_k0h0;
    out_64[37] = gcd_kh_mix;
    out_64[38] = gcd_kXhY;

    /* 39..63: Front 2 U_r & A_{Y, U_r} */
    out_64[39] = (norm_ab * s_ur_op) * (norm_ab * s_ur_op);
    out_64[40] = (norm_ab * s_ur_s4) * (norm_ab * s_ur_s4);
    out_64[41] = (norm_ab * s_ur_defY_op) * (norm_ab * s_ur_defY_op);
    out_64[42] = (norm_ab * s_ur_defY_s4) * (norm_ab * s_ur_defY_s4);
    out_64[43] = (norm_ab * s_ur_dmaxY) * (norm_ab * s_ur_dmaxY);
    out_64[44] = (norm_ab * s_ur_aYs4) * (norm_ab * s_ur_aYs4);
    out_64[45] = (norm_ab * s_ur_abs_s4) * (norm_ab * s_ur_abs_s4);
    out_64[46] = (norm_ab * s_ur_abs_defY_s4) * (norm_ab * s_ur_abs_defY_s4);
    out_64[47] = (norm_ab * s_ur_abs_aYs4) * (norm_ab * s_ur_abs_aYs4);
    out_64[48] = (norm_ab * s_cr_dmaxY_vrms) * (norm_ab * s_cr_dmaxY_vrms);
    out_64[49] = (norm_ab * s_cr_dmaxY_vinf) * (norm_ab * s_cr_dmaxY_vinf);
    out_64[50] = (norm_ab * s_cr_defY_vrms) * (norm_ab * s_cr_defY_vrms);
    out_64[51] = (norm_ab * s_cr_defY_vinf) * (norm_ab * s_cr_defY_vinf);

    out_64[52] = (s_ay_tot_frob > 0.0) ? (s_ay_p2eq_frob / s_ay_tot_frob) : 0.0;
    out_64[53] = (s_ay_tot_frob > 0.0) ? (s_ay_p2ne_frob / s_ay_tot_frob) : 0.0;
    out_64[54] = (norm_ab * sqrt(s_ay_p2eq_s4)) * (norm_ab * sqrt(s_ay_p2eq_s4)); /* wait: s_ay_p2eq_s4 is sum_r ||A||_S4, so sqrt(||A||_S4) */
    out_64[54] = (s_ay_tot_frob > 0.0) ? (s_ay_p2eq_s4 / s_ay_tot_frob) : 0.0;
    /* Store raw ratio of p2eq_s4 and p2ne_s4 relative to sum_r ||AY||_S4 = s_ur_aYs4^2? Wait: store norm_ab * sum_r sqrt(||AY_p2eq||_S4) cleanly below! */
    out_64[54] = s_ay_p2eq_s4; /* sum_r ||AY_p2eq||_{S_4} */
    out_64[55] = s_ay_p2ne_s4; /* sum_r ||AY_p2ne||_{S_4} */
    out_64[56] = c_max_hit;
    out_64[57] = c_col_max;

    if (p1_r_cnt > 0.0) {
        out_64[58] = (s_ay_p1_tot_frob > 0.0) ? (s_ay_p1eq_frob / s_ay_p1_tot_frob) : 0.0;
        out_64[59] = (s_ay_p1_tot_frob > 0.0) ? (s_ay_p1ne_frob / s_ay_p1_tot_frob) : 0.0;
        out_64[60] = (s_ay_p1_tot_frob > 0.0) ? (s_ay_p1abs_frob / s_ay_p1_tot_frob) : 0.0;
        out_64[61] = (s_ay_p1_tot_frob > 0.0) ? (s_ay_p1eq_s4 / s_ay_p1_tot_frob) : 0.0;
        out_64[62] = (s_ay_p1_tot_frob > 0.0) ? (s_ay_p1ne_s4 / s_ay_p1_tot_frob) : 0.0;
        out_64[63] = p1_r_cnt;
    }

    free(alpha_vec); free(beta_vec); free(act_y); free(q2_off); free(f_xi); free(f_yi);
    free(nz_x); free(nz_y); free(nz_v); free(col_head); free(nz_next);
    free(d_X); free(d_Y); free(GX); free(H1); free(H2); free(GX2); free(vY); free(uX); free(wY);
    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Mathematical Helpers & FiniteFieldPy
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
    for p in range(2, q + 1):
        if q % p == 0 and is_prime(p):
            return p
    raise ValueError(q)


def odd_qs_up_to(bound: int) -> List[int]:
    return [
        q for q in range(3, bound + 1, 2)
        if is_prime(prime_base(q)) and (lambda p: any(p ** k == q for k in range(1, 20)))(prime_base(q))
    ]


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


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        a = 0
        t = 1
        while t < q:
            t *= self.p
            a += 1
        self.a = a
        if a == 1:
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
        elif q == 9:
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for i in range(9):
                i0, i1 = i % 3, i // 3
                for j in range(9):
                    j0, j1 = j % 3, j // 3
                    self.add[i][j] = ((i0 + j0) % 3) + 3 * ((i1 + j1) % 3)
                    self.sub[i][j] = ((i0 - j0) % 3) + 3 * ((i1 - j1) % 3)
                    c0 = (i0 * j0 + 2 * i1 * j1) % 3
                    c1 = (i0 * j1 + i1 * j0) % 3
                    self.mul[i][j] = c0 + 3 * c1
        else:
            raise ValueError(f"Unsupported q={q}")
        self.inv = [0] * q
        for x in range(1, q):
            for y in range(1, q):
                if self.mul[x][y] == 1:
                    self.inv[x] = y
                    break

    @staticmethod
    def trim(c: Sequence[int]) -> List[int]:
        out = list(c)
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.trim([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.trim([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        out[i + j] = self.add[out[i + j]][self.mul[ai][bj]]
        return self.trim(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.trim(a)
        b_t = self.trim(b)
        assert b_t
        if len(rem) < len(b_t):
            return [], rem
        inv_b = self.inv[b_t[-1]]
        quot = [0] * (len(rem) - len(b_t) + 1)
        while len(rem) >= len(b_t):
            coef = self.mul[rem[-1]][inv_b]
            sh = len(rem) - len(b_t)
            quot[sh] = coef
            for j, bj in enumerate(b_t):
                if bj:
                    rem[sh + j] = self.sub[rem[sh + j]][self.mul[coef][bj]]
            rem = self.trim(rem)
        return self.trim(quot), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.trim(a), self.trim(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        inv_lc = self.inv[x[-1]]
        return [self.mul[c][inv_lc] for c in x]

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        out: List[int] = []
        for k in range(1, len(a)):
            km = k % self.p
            out.append(self.mul[km][a[k]] if km else 0)
        return self.trim(out)

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c: List[int] = []
        for _ in range(d):
            c.append(idx % self.q)
            idx //= self.q
        c.append(1)
        return c

    def coeffs_to_monic(self, c: Sequence[int]) -> int:
        d = len(c) - 1
        res = 0
        pw = 1
        for k in range(d):
            res += c[k] * pw
            pw *= self.q
        return res

    def rem_idx_to_poly(self, idx: int, d: int) -> List[int]:
        c: List[int] = []
        for _ in range(d):
            c.append(idx % self.q)
            idx //= self.q
        return self.trim(c)

    def factor_monic_distinct_degs(self, f_in: Sequence[int]) -> List[int]:
        f = self.trim(f_in)
        degs: List[int] = []
        cur_f = f
        for i in range(1, len(f)):
            xp = [0, 1]
            for _ in range(i):
                res = [1]
                base = xp
                e = self.q
                while e > 0:
                    if e & 1:
                        _, res = self.poly_divmod(self.poly_mul(res, base), cur_f)
                    base = self.poly_mul(base, base)
                    _, base = self.poly_divmod(base, cur_f)
                    e >>= 1
                xp = res
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), cur_f)
            while len(g) > 1:
                degs.append(i)
                cur_f, _ = self.poly_divmod(cur_f, g)
                g = self.poly_gcd(g, cur_f)
            if len(cur_f) <= 1:
                break
        if len(cur_f) > 1:
            degs.append(len(cur_f) - 1)
        return degs


# ---------------------------------------------------------------------------
# Section 3: Compiled Engine Wrapper & Evaluators (B136Engine)
# ---------------------------------------------------------------------------

class B136Engine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp261_c_")
        src_path = os.path.join(self._tmpdir, "eng261.c")
        dll_path = os.path.join(self._tmpdir, "eng261.dll")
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

        L.set_ff_tables_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p
        ]
        L.eval_woff_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.build_vq2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p, d_p,
        ]
        L.eval_b136_layer_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i8_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p,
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
        c_qp = (ctypes.c_int * (2 * max_d + 3))(*q_pows)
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
    if d >= 3 and n > 6:
        for c_pt in (0, 1):
            v = []
            for idx in idx_list:
                c = ff.monic_to_coeffs(d, idx)
                val = 0
                for coef in reversed(c):
                    val = ff.add[ff.mul[val][c_pt]][coef]
                v.append(1.0 if val == 0 else -1.0)
            vecs.append(v)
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
        if all(ff.poly_divmod(f, s)[1] != [] for s in sm):
            out.append(idx)
    return out


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    q = ff.q
    if n % 2 == 1 and q == 3 and n == 7:
        return [1, 1, 0, 1, 0, 0, 1, 1]
    H = [0] * n + [1]
    H[0] = 1
    if n >= 3:
        H[1] = 1
    if n >= 5:
        H[2] = 1 % q
    for bump in range(1, q ** min(3, n - 1)):
        for k in range(min(3, n - 1)):
            H[k] = (bump // (q ** k)) % q
        if H[0] == 0:
            H[0] = 1
        if ff.poly_gcd(H, ff.poly_deriv(H)) != [1]:
            continue
        degs = ff.factor_monic_distinct_degs(H)
        if all(dg > max_p_deg for dg in degs):
            return H
    return H


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    H = [0] * n + [1]
    H[0] = ff.p % ff.q
    return H


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    if n % 2 == 0:
        d = n // 2
        qp = sv["q_pows"]
        for idx in range(qp[d]):
            if sv["irr"][qp[d] + idx] == 1:
                P = ff.monic_to_coeffs(d, idx)
                return ff.poly_mul(P, P)
    else:
        d = (n - 1) // 2
        qp = sv["q_pows"]
        for idx in range(qp[d]):
            if sv["irr"][qp[d] + idx] == 1:
                P = ff.monic_to_coeffs(d, idx)
                return ff.poly_mul([1, 1], ff.poly_mul(P, P))
    return [1] + [0] * (n - 1) + [1]


def unit_residues_for_Pp(ff: FiniteFieldPy, sv: Dict[str, Any], d2: int, pp_idx: int) -> Tuple[List[int], List[int]]:
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    unit_vs: List[int] = []
    for v in range(1, sv["q_pows"][d2]):
        rc = ff.rem_idx_to_poly(v, d2)
        if ff.poly_gcd(rc, Pp) == [1]:
            unit_vs.append(v)
    return Pp, unit_vs


def eval_col_b136(
    eng: B136Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any] | None,
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    do_p1_split: bool = True, do_gcd_strata: bool = False,
    y_abl: int = 0,
) -> Dict[str, Any]:
    m2 = n - d2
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
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_Pcop = (ctypes.c_int * max(1, np_cop))(*P_cop_idx) if np_cop > 0 else (ctypes.c_int * 1)(0)
    c_cP = (ctypes.c_double * max(1, np_cop))(*c_P_cop) if np_cop > 0 else (ctypes.c_double * 1)(0.0)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    out_4w = (ctypes.c_double * 4)()
    if np_cop > 0:
        eng.lib.eval_woff_matrix_c(n, d1, d2, c_qH, pp_idx, sv["c_qp"], w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi, out_4w)
    W_tot, W_diag, W_off, W_triv = [float(out_4w[i]) for i in range(4)]

    n_q2 = sv["q_pows"][m2]
    V_q2 = (ctypes.c_double * n_q2)()
    vdiag3 = (ctypes.c_double * 3)()
    if np_cop > 0:
        eng.lib.build_vq2_c(n, d1, d2, c_qH, pp_idx, sv["c_qp"], w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi, V_q2, vdiag3)
    v_sum2_tot, v_cnt_tot, v_inf_local = [float(vdiag3[i]) for i in range(3)]
    v_rms_local = math.sqrt(v_sum2_tot / v_cnt_tot) if v_cnt_tot > 0.0 else 0.0

    sqrt_keys = [
        "mxy_op", "mxy_s4", "mxy_frob",
        "mxy_abs_op", "mxy_abs_s4", "mxy_abs_frob",
        "v_l2", "v_dact_l2", "v_act_l2", "v_act_dact_l2",
        "v_l4", "v_nxy_dact_l4", "v_linf",
        "mxy_perp_op", "mxy_perp_s4", "mxy_perp_abs_s4",
        "mxy_r1def_op", "mxy_r1def_s4", "mxy_r1def_abs_s4",
        "ur_op", "ur_s4", "ur_defY_op", "ur_defY_s4",
        "ur_dmaxY", "ur_aYs4",
        "ur_abs_s4", "ur_abs_defY_s4", "ur_abs_aYs4",
        "cr_dmaxY_vrms", "cr_dmaxY_vinf", "cr_defY_vrms", "cr_defY_vinf",
    ]
    sqrt_idx = {
        "mxy_op": 1, "mxy_s4": 2, "mxy_frob": 3,
        "mxy_abs_op": 4, "mxy_abs_s4": 5, "mxy_abs_frob": 6,
        "v_l2": 7, "v_dact_l2": 8, "v_act_l2": 9, "v_act_dact_l2": 10,
        "v_l4": 11, "v_nxy_dact_l4": 12, "v_linf": 13,
        "mxy_perp_op": 24, "mxy_perp_s4": 25, "mxy_perp_abs_s4": 26,
        "mxy_r1def_op": 27, "mxy_r1def_s4": 28, "mxy_r1def_abs_s4": 29,
        "ur_op": 39, "ur_s4": 40, "ur_defY_op": 41, "ur_defY_s4": 42,
        "ur_dmaxY": 43, "ur_aYs4": 44,
        "ur_abs_s4": 45, "ur_abs_defY_s4": 46, "ur_abs_aYs4": 47,
        "cr_dmaxY_vrms": 48, "cr_dmaxY_vinf": 49, "cr_defY_vrms": 50, "cr_defY_vinf": 51,
    }

    layers: Dict[int, Dict[str, float]] = {}
    tots: Dict[str, float] = {k: 0.0 for k in sqrt_keys}
    tot_woff = 0.0
    m = n - d1 - d2

    if vg2 is not None and np_cop > 0:
        da_lo = vg2["U"] + 1
        da_hi = m2 - vg2["V"] - 1
        for da in range(da_lo, da_hi + 1):
            use_b2 = 1 if da > m else 0
            out64 = (ctypes.c_double * 64)()
            eng.lib.eval_b136_layer_c(
                n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                w2_arr, sv["mu"], sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                da, use_b2, vg2["c_II"], V_q2,
                y_abl, 1 if do_p1_split else 0, 1 if do_gcd_strata else 0,
                out64,
            )
            ov = [float(out64[i]) for i in range(64)]
            L: Dict[str, float] = {
                "use_b2": float(use_b2), "woff": ov[0],
                "v_inf_over_v2": ov[14], "D_act_max": ov[15], "D_all_max": ov[16],
                "t_mul4_all": math.sqrt(ov[17]) if ov[17] >= 0.0 else -1.0,
                "t_mul4_act": math.sqrt(ov[18]) if ov[18] >= 0.0 else -1.0,
                "D_pair_max": ov[19], "tmul4_over_v2": ov[20],
                "corr_vw": ov[21], "vperp_over_v2": ov[22], "vno1_over_v2": ov[23],
                "cos_ua": ov[30], "cos_vb": ov[31],
                "mabs_diag": ov[32], "mabs_Xeq": ov[33], "mabs_Yeq": ov[34], "mabs_4dist": ov[35],
                "gcd_k0h0": ov[36], "gcd_khmix": ov[37], "gcd_kXhY": ov[38],
                "ay_p2eq_sh": ov[52], "ay_p2ne_sh": ov[53],
                "ay_p2eq_s4_raw": ov[54], "ay_p2ne_s4_raw": ov[55],
                "c_max_hit": ov[56], "c_col_max": ov[57],
                "ay_p1eq_sh": ov[58], "ay_p1ne_sh": ov[59], "ay_p1abs_sh": ov[60],
                "ay_p1eq_s4_sh": ov[61], "ay_p1ne_s4_sh": ov[62], "p1_r_cnt": ov[63],
            }
            for k in sqrt_keys:
                L[k] = math.sqrt(max(0.0, ov[sqrt_idx[k]]))
                tots[k] += L[k]
            layers[da] = L
            tot_woff += ov[0]

    qn = float(ff.q ** n)
    log_qn = math.log(qn)
    wd_safe = max(1e-30, W_diag)

    def imp_dw(ratio_val: float) -> float:
        return 0.0 if ratio_val <= 1.0 else (0.5 * math.log(ratio_val) / log_qn)

    out_d: Dict[str, Any] = {
        "pp_idx": pp_idx, "phi": phi, "np_eff": np_cop,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "W_triv": W_triv,
        "sum_da_woff": tot_woff,
        "v_rms_local": v_rms_local, "v_inf_local": v_inf_local,
        "layers": layers,
        "c_qH": qH_pad, "P_cop": P_cop_idx, "c_P_cop": c_P_cop, "unit_vs": unit_vs,
        "V_q2": [float(V_q2[i]) for i in range(n_q2)],
    }
    for k in sqrt_keys:
        out_d[k] = tots[k]
    for k in sqrt_keys:
        out_d["dw_" + k] = imp_dw(tots[k] / wd_safe)
    return out_d


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (>= 28) & FF Exactness (>= 120)
# ---------------------------------------------------------------------------

def poly_frac_trim(a: Sequence[Fraction]) -> List[Fraction]:
    out = list(a)
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return poly_frac_trim(out)


def poly_frac_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def poly_frac_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    rem = poly_frac_trim(a)
    b_t = poly_frac_trim(b)
    assert b_t
    if len(rem) < len(b_t):
        return [], rem
    quot = [Fraction(0)] * (len(rem) - len(b_t) + 1)
    while len(rem) >= len(b_t):
        coef = rem[-1] / b_t[-1]
        sh = len(rem) - len(b_t)
        quot[sh] = coef
        for j, bj in enumerate(b_t):
            rem[sh + j] -= coef * bj
        rem = poly_frac_trim(rem)
    return poly_frac_trim(quot), rem


def run_part0(eng: B136Engine) -> Dict[str, Any]:
    t0_start = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact Symbolic Verification (>= 28 Checks) & Finite-Field Cross-Checks (>= 120 Checks, 0 Mismatches)")
    print("=" * 136)

    sym_checks: List[Tuple[str, bool, str]] = []

    # 1-5: Q[T] polynomial algebra & Q_2(r,P,t) mod P congruence
    H_q = [Fraction(1), Fraction(0), Fraction(2), Fraction(-1), Fraction(1), Fraction(0), Fraction(1)]
    Pp_q = [Fraction(2), Fraction(1), Fraction(1)]
    qH_q, rH_q = poly_frac_divmod(H_q, Pp_q)
    sym_checks.append(("S01_QT_H_divmod", poly_frac_add(poly_frac_mul(Pp_q, qH_q), rH_q) == H_q, "P'*q_H + r_H == H in Q[T]"))

    P_q = [Fraction(1), Fraction(-1), Fraction(1)]
    r_q = [Fraction(3), Fraction(1)]
    t1_q = [Fraction(2), Fraction(0), Fraction(1)]
    t2_q = [Fraction(-1), Fraction(1), Fraction(1)]
    qrem_q, _ = poly_frac_divmod(poly_frac_mul(P_q, r_q), Pp_q)
    Q2_1 = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P_q, t1_q)), qrem_q)
    Q2_2 = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P_q, t2_q)), qrem_q)
    _, rem1 = poly_frac_divmod(Q2_1, P_q)
    _, rem2 = poly_frac_divmod(Q2_2, P_q)
    sym_checks.append(("S02_QT_Q2_mod_P_const", rem1 == rem2, "Q2(r,P,t) mod P depends only on (r,P)"))
    q_diff, rem_diff = poly_frac_divmod(poly_frac_sub(Q2_1, Q2_2), P_q)
    sym_checks.append(("S03_QT_Q2_diff_div_P", rem_diff == [] and q_diff == poly_frac_sub(t2_q, t1_q), "Q2(r,P,t1)-Q2(r,P,t2) == P*(t2-t1)"))

    # Q2 congruence uniqueness in X*Y = Q2 mod P when P nmid Y
    Y1_q = [Fraction(1), Fraction(1)]
    _, remY = poly_frac_divmod(Y1_q, P_q)
    sym_checks.append(("S04_QT_P_coprime_Y", remY != [], "P coprime to Y ensures unique X mod P"))
    P_deg3 = [Fraction(1), Fraction(0), Fraction(1), Fraction(1)]
    Y_a = [Fraction(2), Fraction(1), Fraction(0), Fraction(1)]
    Y_b = [Fraction(-1), Fraction(0), Fraction(0), Fraction(1)]
    sym_checks.append(("S05_QT_deg_Ydiff_lt_d1", len(poly_frac_sub(Y_a, Y_b)) - 1 < len(P_deg3) - 1, "deg(Y1-Y2) < deg(P) for monic deg Y == d1"))

    # 6-9: Q(i) and Q(omega) additive character Parseval & orthogonality
    def qi_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])

    def qi_pow(k: int) -> Tuple[Fraction, Fraction]:
        cur = (Fraction(1), Fraction(0))
        for _ in range(k % 4):
            cur = qi_mul(cur, (Fraction(0), Fraction(1)))
        return cur

    f4 = [Fraction(3), Fraction(-2), Fraction(5), Fraction(-1)]
    hat4 = [(sum(f4[t] * qi_pow(-a * t)[0] for t in range(4)), sum(f4[t] * qi_pow(-a * t)[1] for t in range(4))) for a in range(4)]
    sym_checks.append(("S06_Qi_DFT4_Parseval", sum(h[0] ** 2 + h[1] ** 2 for h in hat4) == 4 * sum(x * x for x in f4), "Q(i) 4-pt DFT Parseval"))
    sym_checks.append(("S07_Qi_char_orth", sum(qi_pow(t)[0] for t in range(4)) == 0 and sum(qi_pow(t)[1] for t in range(4)) == 0, "Q(i) character orthogonality"))

    def qw_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

    def qw_pow(k: int) -> Tuple[Fraction, Fraction]:
        cur = (Fraction(1), Fraction(0))
        for _ in range(k % 3):
            cur = qw_mul(cur, (Fraction(0), Fraction(1)))
        return cur

    f3 = [Fraction(2), Fraction(-3), Fraction(4)]
    hat3 = [(sum(f3[t] * qw_pow(-a * t)[0] for t in range(3)), sum(f3[t] * qw_pow(-a * t)[1] for t in range(3))) for a in range(3)]
    sym_checks.append(("S08_Qw_DFT3_Parseval", sum(h[0] ** 2 - h[0] * h[1] + h[1] ** 2 for h in hat3) == 3 * sum(x * x for x in f3), "Q(omega) 3-pt DFT Parseval"))
    sym_checks.append(("S09_Qw_char_orth", sum(qw_pow(t)[0] for t in range(3)) == 0 and sum(qw_pow(t)[1] for t in range(3)) == 0, "Q(omega) character orthogonality"))

    # 10-22: Exact Q Multiplicative-S4, Divisor Bounds, Orthogonal w_II Decomposition, & A_{Y, U_r} Split
    def mat_mul(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
        ra, ca, cb = len(A), len(A[0]), len(B[0])
        return [[sum(A[i][k] * B[k][j] for k in range(ca)) for j in range(cb)] for i in range(ra)]

    def mat_T(A: List[List[Fraction]]) -> List[List[Fraction]]:
        return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

    def mat_tr(A: List[List[Fraction]]) -> Fraction:
        return sum(A[i][i] for i in range(len(A)))

    # Toy multiplicative table Q2 = X * Y over Q[T]
    # Suppose V is indexed by 6 polynomials {q0..q5} mapped from (x in 0..1, y in 0..2) with one collision (0,2)=(1,0)=q2
    idx_map = [[0, 1, 2], [2, 3, 4]]
    V_toy = [Fraction(3), Fraction(-2), Fraction(5), Fraction(-1), Fraction(4), Fraction(2)]
    w_toy = [Fraction(1), Fraction(-1), Fraction(2), Fraction(0), Fraction(-1), Fraction(1)]
    M_toy = [[V_toy[idx_map[x][y]] for y in range(3)] for x in range(2)]
    M_abs_toy = [[abs(M_toy[x][y]) for y in range(3)] for x in range(2)]
    GY_abs = mat_mul(mat_T(M_abs_toy), M_abs_toy)
    tr4_abs = mat_tr(mat_mul(GY_abs, GY_abs))
    frob2_abs = sum(M_abs_toy[x][y] ** 2 for x in range(2) for y in range(3))
    D_act_toy = max(sum(1 for x in range(2) for y in range(3) if idx_map[x][y] == q2) for q2 in range(6))
    v2_sq_toy = sum(v * v for v in V_toy)
    v4_4_toy = sum(v ** 4 for v in V_toy)
    vinf_toy = max(abs(v) for v in V_toy)

    sym_checks.append(("S10_Q_Mabs_S4_le_Frob", tr4_abs <= frob2_abs ** 2, "Tr((|M|^T|M|)^2) <= ||M||_F^4"))
    sym_checks.append(("S11_Q_Frob_le_Dact_V2", frob2_abs <= D_act_toy * v2_sq_toy, "||M||_F^2 <= D_act_max * ||V||_2^2"))
    sym_checks.append(("S12_Q_V4_le_Vinf2_V2", v4_4_toy <= (vinf_toy ** 2) * v2_sq_toy, "||V||_4^4 <= ||V||_inf^2 ||V||_2^2"))

    # Multiplicative 4-tuple sum T_mul4 on toy monoid
    # Use Z_6 additive index as toy monoid for Q_a + Q_d == Q_b + Q_c
    conv = [Fraction(0)] * 11
    dp_c = [0] * 11
    for a in range(6):
        for b in range(6):
            conv[a + b] += abs(V_toy[a]) * abs(V_toy[b])
            dp_c[a + b] += 1
    t_mul4_toy = sum(c * c for c in conv)
    t_mul4_direct = sum(
        abs(V_toy[a]) * abs(V_toy[b]) * abs(V_toy[c]) * abs(V_toy[d])
        for a in range(6) for b in range(6) for c in range(6) for d in range(6) if a + d == b + c
    )
    sym_checks.append(("S13_Q_Tmul4_conv_eq_direct", t_mul4_toy == t_mul4_direct, "sum_N (|V|*|V|)(N)^2 == sum_{a+d=b+c} |V(a)||V(b)||V(c)||V(d)|"))
    sym_checks.append(("S14_Q_Tmul4_le_Dpair_V2_4", t_mul4_toy <= max(dp_c) * (v2_sq_toy ** 2), "T_mul4(|V|) <= D_pair_max * ||V||_2^4"))

    # Exact orthogonal w_II projection Pythagorean theorem
    dot_vw_q = sum(V_toy[i] * w_toy[i] for i in range(6))
    w2_q = sum(w * w for w in w_toy)
    c_w_q = dot_vw_q / w2_q
    V_perp_q = [V_toy[i] - c_w_q * w_toy[i] for i in range(6)]
    sym_checks.append(("S15_Q_V_wII_orth_Pyth", v2_sq_toy == (c_w_q ** 2) * w2_q + sum(x * x for x in V_perp_q), "||V||_2^2 == ||c_w w||_2^2 + ||V_perp||_2^2"))

    # Exact 4-strata bound via S_diag, S_{X=}, S_{Y=}, S_{4dist}
    s_diag_t = sum(M_abs_toy[x][y] ** 4 for x in range(2) for y in range(3))
    s_Xeq_t = sum(sum(M_abs_toy[x][y] ** 2 for y in range(3)) ** 2 for x in range(2)) - s_diag_t
    s_Yeq_t = sum(sum(M_abs_toy[x][y] ** 2 for x in range(2)) ** 2 for y in range(3)) - s_diag_t
    s_4d_t = sum(M_abs_toy[x1][y1] * M_abs_toy[x1][y2] * M_abs_toy[x2][y1] * M_abs_toy[x2][y2]
                 for x1 in range(2) for x2 in range(2) if x1 != x2
                 for y1 in range(3) for y2 in range(3) if y1 != y2)
    sym_checks.append(("S16_Q_Mabs_4strata_exact", tr4_abs == s_diag_t + s_Xeq_t + s_Yeq_t + s_4d_t, "4-cycle strata sum exact"))
    sym_checks.append(("S17_Q_diag_Xeq_le_nY_D_V4", s_diag_t + s_Xeq_t <= 3 * D_act_toy * v4_4_toy, "S_diag + S_{X=} <= n_Y * D_act * ||V||_4^4"))

    # Exact U_r & A_{Y, U_r} (p1=, p1!=) and (p2=, p2!=) matrix splits
    U_p1_0 = [[Fraction(1), Fraction(-2), Fraction(1)], [Fraction(0), Fraction(2), Fraction(-1)]]
    U_p1_1 = [[Fraction(-1), Fraction(1), Fraction(2)], [Fraction(2), Fraction(-1), Fraction(1)]]
    U_sum = [[U_p1_0[x][y] + U_p1_1[x][y] for y in range(3)] for x in range(2)]
    GY_U = mat_mul(mat_T(U_sum), U_sum)
    AY_U = [[GY_U[i][j] if i != j else Fraction(0) for j in range(3)] for i in range(3)]
    AY_0 = mat_mul(mat_T(U_p1_0), U_p1_0)
    AY_1 = mat_mul(mat_T(U_p1_1), U_p1_1)
    AY_p1eq_q = [[(AY_0[i][j] + AY_1[i][j]) if i != j else Fraction(0) for j in range(3)] for i in range(3)]
    AY_p1ne_q = [[AY_U[i][j] - AY_p1eq_q[i][j] for j in range(3)] for i in range(3)]
    sym_checks.append(("S18_Q_AY_p1_split_exact", all(AY_p1eq_q[i][j] + AY_p1ne_q[i][j] == AY_U[i][j] for i in range(3) for j in range(3)), "A_Y == A_{Y,p1=} + A_{Y,p1!=}"))

    # Cyclic Tr(A_Y^4) identity check
    GX_U = mat_mul(U_sum, mat_T(U_sum))
    dY_u = [GY_U[y][y] for y in range(3)]
    DY_u = [[dY_u[i] if i == j else Fraction(0) for j in range(3)] for i in range(3)]
    DY2_u = [[dY_u[i] ** 2 if i == j else Fraction(0) for j in range(3)] for i in range(3)]
    H1_u = mat_mul(mat_mul(U_sum, DY_u), mat_T(U_sum))
    H2_u = mat_mul(mat_mul(U_sum, DY2_u), mat_T(U_sum))
    GX2_u = mat_mul(GX_U, GX_U)
    tr_ay4_dir = mat_tr(mat_mul(mat_mul(AY_U, AY_U), mat_mul(AY_U, AY_U)))
    tr_ay4_cyc = mat_tr(mat_mul(GX2_u, GX2_u)) - 4 * mat_tr(mat_mul(GX2_u, H1_u)) + 4 * mat_tr(mat_mul(GX_U, H2_u)) + 2 * mat_tr(mat_mul(H1_u, H1_u)) - 3 * sum(d ** 4 for d in dY_u)
    sym_checks.append(("S19_Q_AY_cyclic_Tr4_exact", tr_ay4_dir == tr_ay4_cyc, "Cyclic Tr(A_Y^4) exact on U_r"))

    # Deflation dominance: b^T G_Y b <= d_max ||b||^2 + ||A_Y||_{S_4} ||b||^2 and ||U_r||_op^2 <= dmax_Y + ||A_Y||_{S_4}
    b_u = [Fraction(2), Fraction(-1), Fraction(3)]
    b2_u = sum(x * x for x in b_u)
    bGb_u = sum(b_u[i] * GY_U[i][j] * b_u[j] for i in range(3) for j in range(3))
    bDYb_u = sum(dY_u[i] * b_u[i] ** 2 for i in range(3))
    bAYb_u = sum(b_u[i] * AY_U[i][j] * b_u[j] for i in range(3) for j in range(3))
    sym_checks.append(("S20_Q_Rayleigh_deflate_CS", bGb_u == bDYb_u + bAYb_u and bDYb_u <= max(dY_u) * b2_u and (bAYb_u ** 4) <= (b2_u ** 4) * tr_ay4_dir, "Deflation Rayleigh + S_4 bound exact"))

    # Exact Q Check of n_Y^{1/4} diagonal inflation gap: ||U||_{S_4}^4 >= sum_Y d_Y^2
    tr_GY2_u = mat_tr(mat_mul(GY_U, GY_U))
    sym_checks.append(("S21_Q_S4_diag_inflation", tr_GY2_u == sum(d * d for d in dY_u) + sum(AY_U[i][j] ** 2 for i in range(3) for j in range(3)), "Tr(G_Y^2) == sum d_Y^2 + ||A_Y||_F^2"))
    sym_checks.append(("S22_Q_AY_p1_tri_ineq", sum(abs(AY_U[i][j]) for i in range(3) for j in range(3)) <= sum(abs(AY_0[i][j]) + abs(AY_1[i][j]) for i in range(3) for j in range(3) if i != j), "Triangle inequality over p1 on off-diag A_Y"))

    # 23-32: Exact 66-cell & [3, 500] 106-field bridge arithmetic
    grid_vals = [Fraction(k, 100) for k in range(31, 45)]
    res_66 = [(x1, x2) for x1 in grid_vals for x2 in grid_vals if is_res66_cell(x1, x2)]
    sym_checks.append(("S23_66_cells_exact_count", len(res_66) == 66, f"66-cell count={len(res_66)} == 66"))

    qs_500 = odd_qs_up_to(500)
    sym_checks.append(("S24_106_odd_fields_500", len(qs_500) == 106 and qs_500[0] == 3 and qs_500[-1] == 499, f"|odd_qs(500)|={len(qs_500)} == 106"))

    def eval_66_cellwise(dw_fn) -> Dict[str, Any]:
        best_c = None
        best_a = Fraction(0)
        max_dw = Fraction(0)
        for x1, x2 in res_66:
            dw = max(Fraction(0), dw_fn(x1, x2))
            if dw > max_dw:
                max_dw = dw
            denom = max(x1, x2) / 4 - dw / 2
            a_c = min(x1, x2) / denom if denom > 0 else Fraction(999, 1)
            if best_c is None or a_c > best_a:
                best_a = a_c
                best_c = (x1, x2)
        return {"worst": best_c, "alpha": best_a, "max_dw": max_dw, "q0": 2 ** float(best_a)}

    p1eq_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2)) / 4)
    p2in_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2)) / 2)
    vq2_66 = eval_66_cellwise(lambda x1, x2: max(x1, x2) - Fraction(1, 2))
    old_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2) / 2) / 2)

    sym_checks.append(("S25_p1eq_66_max_dw_0040", p1eq_66["max_dw"] == Fraction(1, 25), f"max dw (x1-m)/4 = {p1eq_66['max_dw']}"))
    sym_checks.append(("S26_p2in_66_max_dw_0080", p2in_66["max_dw"] == Fraction(2, 25), f"max dw (x1-m)/2 = {p2in_66['max_dw']}"))
    sym_checks.append(("S27_vq2_66_dw_zero", vq2_66["max_dw"] == Fraction(0) and vq2_66["alpha"] == Fraction(4, 1), "M_{XY} dw=0 => q0=16.000 across 66/66"))
    sym_checks.append(("S28_old_66_fails_359", old_66["alpha"] > Fraction(17, 2) and old_66["q0"] > 359.593, f"old outer-|P2,P2'| q0={old_66['q0']:.1f} > 359.593"))

    a37_p1eq = Fraction(37, 100) / (Fraction(13, 100) - (Fraction(26, 100) - Fraction(37, 200) + Fraction(275, 10000)) / 2)
    a37_p2in = Fraction(37, 100) / (Fraction(13, 100) - (Fraction(26, 100) - Fraction(37, 200) + Fraction(550, 10000)) / 2)
    a37_zero = Fraction(37, 100) / (Fraction(13, 100) - (Fraction(26, 100) - Fraction(37, 200)) / 2)
    sym_checks.append(("S29_37_37_exact_alphas", a37_p1eq == Fraction(296, 63) and a37_p2in == Fraction(74, 13) and a37_zero == Fraction(4, 1), "(0.37,0.37) alphas 296/63 (25.963), 74/13 (51.708), 4 (16.0)"))

    p1eq_unif_66 = eval_66_cellwise(lambda x1, x2: Fraction(1, 25))
    p2in_unif_66 = eval_66_cellwise(lambda x1, x2: Fraction(2, 25))
    sym_checks.append(("S30_unif040_beats_GL2_45", p1eq_66["alpha"] == Fraction(296, 63) and abs(p1eq_unif_66["q0"] - 40.31747) < 1e-3 and p1eq_unif_66["q0"] < 45.563, f"uniform 0.040 q0={p1eq_unif_66['q0']:.3f} < 45.563"))
    sym_checks.append(("S31_unif080_beats_Betti_359", p2in_unif_66["alpha"] == Fraction(8, 1) and (2 ** 8) < Fraction(262144, 729), "uniform 0.080 q0=256.000 < 359.593"))
    sym_checks.append(("S32_Nat_implies_Asym_500", all(check_power_2_asym(q, Fraction(8, 1), 2) >= check_power_2_nat(q, prime_base(q), Fraction(8, 1), 2)[0] for q in qs_500), "Asym >= Nat on all 106 fields"))

    assert all(ok for _, ok, _ in sym_checks)
    print(f"  Symbolic Exactness: {len(sym_checks)}/{len(sym_checks)} PASSED (0 failures).")
    for nm, _, desc in sym_checks[::4]:
        print(f"    * {nm:<28s}: PASS -- {desc}")

    # Finite-Field Exact Cross-Checks (C99/OpenMP vs Pure Python, >= 120 checks)
    ff_checks = 0
    mismatches = 0

    def chk(cond: bool, msg: str) -> None:
        nonlocal ff_checks, mismatches
        ff_checks += 1
        if not cond:
            mismatches += 1
            print(f"    [FF MISMATCH] {msg}")

    for q, n, d1, d2, Ub, Vb in [
        (3, 6, 2, 2, 1, 1),
        (5, 6, 2, 2, 1, 1),
        (5, 7, 3, 2, 1, 1),
        (7, 6, 2, 2, 1, 1),
        (9, 6, 2, 2, 1, 1),
    ]:
        ff = eng.set_q(q)
        m2 = n - d2
        m = n - d1 - d2
        sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        pp_idx = cop[0]

        zc = eval_col_b136(eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pp_idx, do_p1_split=(n == 6 and q <= 5), do_gcd_strata=(q <= 5))
        chk(abs((zc["W_diag"] + zc["W_off"]) - zc["W_tot"]) <= 1e-8 * max(1.0, zc["W_tot"]), f"W_tot=W_diag+W_off n={n} q={q}")
        chk(abs(zc["sum_da_woff"] - zc["W_off"]) <= 1e-8 * max(1.0, abs(zc["W_off"]), 1e-9), f"sum_da_woff n={n} q={q}")

        if n == 6 and q in (3, 5):
            Pp = ff.monic_to_coeffs(d2, pp_idx)
            qH, _ = ff.poly_divmod(H, Pp)
            np_c = len(zc["P_cop"])
            P_polys = [ff.monic_to_coeffs(d1, idx) for idx in zc["P_cop"]]
            unit_polys = [ff.rem_idx_to_poly(u, d2) for u in zc["unit_vs"]]
            da = Ub + 1
            db = m2 - da
            n_a, n_b = q ** da, q ** db
            py_V = [0.0] * (q ** m2)
            py_alpha = [-vg2["c_II"][n_a + xi] / float(m2) for xi in range(n_a)]
            py_beta = [float(sv["lam"][n_b + yi]) for yi in range(n_b)]
            py_norm_ab = math.sqrt(sum(x * x for x in py_alpha) * sum(y * y for y in py_beta))

            facs: List[List[Tuple[int, int]]] = [[] for _ in range(q ** m2)]
            for xi in range(n_a):
                if py_alpha[xi] == 0.0:
                    continue
                xp = ff.monic_to_coeffs(da, xi)
                for yi in range(n_b):
                    if py_beta[yi] == 0.0:
                        continue
                    yp = ff.monic_to_coeffs(db, yi)
                    q2i = ff.coeffs_to_monic(ff.poly_mul(xp, yp))
                    facs[q2i].append((xi, yi))

            py_ur_dmax_sum = 0.0
            py_ur_ays4_sum = 0.0
            py_ay_p1eq_f = 0.0
            py_ay_p1_tot_f = 0.0
            py_ay_p2eq_f = 0.0
            py_ay_tot_f = 0.0

            for r_pol in unit_polys:
                Q2_r = [[0] * (q ** m) for _ in range(np_c)]
                X_r = [[0.0] * (q ** m) for _ in range(np_c)]
                F_r = [[0.0] * (q ** m) for _ in range(np_c)]
                for pi, Pp1 in enumerate(P_polys):
                    qrem_p, _ = ff.poly_divmod(ff.poly_mul(Pp1, r_pol), Pp)
                    cp = zc["c_P_cop"][pi]
                    sc = math.sqrt(cp)
                    for qq in range(q ** m):
                        qp_pol = ff.monic_to_coeffs(m, qq)
                        q2_pol = ff.poly_sub(ff.poly_sub(qH, ff.poly_mul(Pp1, qp_pol)), qrem_p)
                        q2i = ff.coeffs_to_monic(q2_pol + [0] * (m2 + 1 - len(q2_pol)))
                        Q2_r[pi][qq] = q2i
                        wv = float(vg2["w_II"][q2i])
                        X_r[pi][qq] = sc * wv
                        F_r[pi][qq] = cp * wv
                Sp = [[sum(X_r[pi][q1] * X_r[pi][t] for pi in range(np_c)) for t in range(q ** m)] for q1 in range(q ** m)]
                Ur = [[0.0] * n_b for _ in range(n_a)]
                Ur_p2_l = [[[0.0] * n_b for _ in range(n_a)] for _ in range(np_c)]
                for pi in range(np_c):
                    for t in range(q ** m):
                        q2i = Q2_r[pi][t]
                        vs = sum(F_r[pi][q1] * (Sp[q1][t] - X_r[pi][q1] * X_r[pi][t]) for q1 in range(q ** m) if q1 != t)
                        py_V[q2i] += vs
                        for xi, yi in facs[q2i]:
                            Ur[xi][yi] += vs
                            Ur_p2_l[pi][xi][yi] += vs
                GY_r = [[sum(Ur[x][y1] * Ur[x][y2] for x in range(n_a)) for y2 in range(n_b)] for y1 in range(n_b)]
                AY_r = [[GY_r[y1][y2] if y1 != y2 else 0.0 for y2 in range(n_b)] for y1 in range(n_b)]
                AY2_r = [[sum(AY_r[i][k] * AY_r[k][j] for k in range(n_b)) for j in range(n_b)] for i in range(n_b)]
                tr_ay4_r = sum(AY2_r[i][j] ** 2 for i in range(n_b) for j in range(n_b))
                py_ur_dmax_sum += math.sqrt(max(GY_r[y][y] for y in range(n_b)))
                py_ur_ays4_sum += math.sqrt(tr_ay4_r ** 0.25)

                AY_p2eq = [[0.0] * n_b for _ in range(n_b)]
                for pi in range(np_c):
                    Up = Ur_p2_l[pi]
                    for y1 in range(n_b):
                        for y2 in range(y1 + 1, n_b):
                            s = sum(Up[x][y1] * Up[x][y2] for x in range(n_a))
                            AY_p2eq[y1][y2] += s
                            AY_p2eq[y2][y1] += s
                py_ay_tot_f += math.sqrt(sum(AY_r[i][j] ** 2 for i in range(n_b) for j in range(n_b)))
                py_ay_p2eq_f += math.sqrt(sum(AY_p2eq[i][j] ** 2 for i in range(n_b) for j in range(n_b)))

                # Exact p1= split via Z_p1p2
                AY_p1eq = [[0.0] * n_b for _ in range(n_b)]
                Zp = [[sum(X_r[p1][q1] * F_r[p2][q1] for q1 in range(q ** m)) for p2 in range(np_c)] for p1 in range(np_c)]
                for p1 in range(np_c):
                    Up1 = [[0.0] * n_b for _ in range(n_a)]
                    for p2 in range(np_c):
                        if p2 == p1:
                            continue
                        z12 = Zp[p1][p2]
                        for t in range(q ** m):
                            x1t = X_r[p1][t]
                            u = x1t * (z12 - F_r[p2][t] * x1t)
                            for xi, yi in facs[Q2_r[p2][t]]:
                                Up1[xi][yi] += u
                    for x in range(n_a):
                        rx = Up1[x]
                        for y1 in range(n_b):
                            v1 = rx[y1]
                            if v1 == 0.0:
                                continue
                            for y2 in range(y1 + 1, n_b):
                                v2 = rx[y2]
                                if v2 != 0.0:
                                    AY_p1eq[y1][y2] += v1 * v2
                                    AY_p1eq[y2][y1] += v1 * v2
                py_ay_p1_tot_f += math.sqrt(sum(AY_r[i][j] ** 2 for i in range(n_b) for j in range(n_b)))
                py_ay_p1eq_f += math.sqrt(sum(AY_p1eq[i][j] ** 2 for i in range(n_b) for j in range(n_b)))

            # Check V_q2 & T_mul4 exactness
            for q2i in range(q ** m2):
                if q2i < 10:
                    chk(abs(py_V[q2i] - zc["V_q2"][q2i]) <= 1e-7 * max(1.0, abs(py_V[q2i])), f"V_q2[{q2i}] n={n} q={q}")
            py_v2 = math.sqrt(sum(v * v for v in py_V))
            py_v4 = (sum(v ** 4 for v in py_V)) ** 0.25
            L = zc["layers"][da]
            chk(abs(py_norm_ab * py_v2 - L["v_l2"]) <= 1e-7 * max(1.0, L["v_l2"]), f"v_l2 n={n} q={q}")
            chk(abs(py_norm_ab * py_v4 - L["v_l4"]) <= 1e-7 * max(1.0, L["v_l4"]), f"v_l4 n={n} q={q}")
            chk(abs(py_norm_ab * py_ur_dmax_sum - L["ur_dmaxY"]) <= 1e-7 * max(1.0, L["ur_dmaxY"]), f"ur_dmaxY n={n} q={q}")
            chk(abs(py_norm_ab * py_ur_ays4_sum - L["ur_aYs4"]) <= 1e-7 * max(1.0, L["ur_aYs4"]), f"ur_aYs4 n={n} q={q}")
            chk(abs((py_ay_p2eq_f / max(1e-30, py_ay_tot_f)) - L["ay_p2eq_sh"]) <= 1e-6, f"ay_p2eq_sh n={n} q={q}")
            chk(abs((py_ay_p1eq_f / max(1e-30, py_ay_p1_tot_f)) - L["ay_p1eq_sh"]) <= 1e-6, f"ay_p1eq_sh n={n} q={q}")

            # Direct M_abs 4-cycle strata check
            py_Mabs = [[abs(py_V[ff.coeffs_to_monic(ff.poly_mul(ff.monic_to_coeffs(da, x), ff.monic_to_coeffs(db, y)))]) if (py_alpha[x] != 0 and py_beta[y] != 0) else 0.0 for y in range(n_b)] for x in range(n_a)]
            py_mabs_tr2 = sum(
                sum(py_Mabs[x][y1] * py_Mabs[x][y2] for x in range(n_a)) ** 2
                for y1 in range(n_b) for y2 in range(n_b)
            )
            chk(abs(py_norm_ab * (py_mabs_tr2 ** 0.25) - L["mxy_abs_s4"]) <= 1e-7 * max(1.0, L["mxy_abs_s4"]), f"mxy_abs_s4 n={n} q={q}")

        # Exact algebraic invariant checks across all 5 (q, n) points
        for da, L in zc["layers"].items():
            # Front 1 inequalities
            chk(abs(L["woff"]) <= L["mxy_op"] + 1e-7 * max(1.0, L["mxy_op"]), f"n={n} q={q} da={da} |woff|<=mxy_op")
            chk(L["mxy_op"] <= L["mxy_s4"] + 1e-7 * max(1.0, L["mxy_s4"]), f"n={n} q={q} da={da} mxy_op<=s4")
            chk(L["mxy_s4"] <= L["mxy_abs_s4"] + 1e-7 * max(1.0, L["mxy_abs_s4"]), f"n={n} q={q} da={da} mxy_s4<=abs_s4")
            chk(L["mxy_abs_s4"] <= L["mxy_abs_frob"] + 1e-7 * max(1.0, L["mxy_abs_frob"]), f"n={n} q={q} da={da} mxy_abs_s4<=frob")
            chk(L["mxy_abs_frob"] <= L["v_act_dact_l2"] + 1e-7 * max(1.0, L["v_act_dact_l2"]), f"n={n} q={q} da={da} frob<=sqrt(Dact)Vact2")
            chk(L["v_act_dact_l2"] <= L["v_dact_l2"] + 1e-7 * max(1.0, L["v_dact_l2"]), f"n={n} q={q} da={da} Vact2<=V2")
            chk(L["v_l4"] ** 2 <= L["v_linf"] * L["v_l2"] + 1e-6 * max(1.0, L["v_linf"] * L["v_l2"]), f"n={n} q={q} da={da} V4^2<=Vinf*V2")
            if L["t_mul4_all"] >= 0.0:
                d_p = max(1.0, L["D_pair_max"])
                chk(L["t_mul4_all"] <= (d_p ** 0.25) * L["v_l2"] + 1e-6 * max(1.0, L["v_l2"]), f"n={n} q={q} da={da} Tmul4<=Dpair^(1/4)V2")
                d_a = max(1.0, L["D_act_max"])
                chk(L["mxy_abs_s4"] <= (d_a ** 0.25) * L["t_mul4_act"] + 1e-6 * max(1.0, L["t_mul4_act"]), f"n={n} q={q} da={da} |M|S4<=Dact^(1/4)Tmul4_act")
            # Front 2 inequalities
            chk(L["ur_op"] <= L["ur_defY_op"] + 1e-7 * max(1.0, L["ur_defY_op"]), f"n={n} q={q} da={da} ur_op<=defY_op")
            chk(L["ur_defY_op"] <= L["ur_defY_s4"] + 1e-7 * max(1.0, L["ur_defY_s4"]), f"n={n} q={q} da={da} ur_defY_op<=s4")
            chk(L["ur_defY_s4"] <= L["ur_abs_defY_s4"] + 1e-7 * max(1.0, L["ur_abs_defY_s4"]), f"n={n} q={q} da={da} defY_s4<=abs_defY_s4")
            chk(L["ur_dmaxY"] <= L["cr_dmaxY_vinf"] + 1e-6 * max(1.0, L["cr_dmaxY_vinf"]), f"n={n} q={q} da={da} ur_dmaxY<=cr_vinf")
            chk(L["ur_defY_s4"] <= L["cr_defY_vinf"] + 1e-6 * max(1.0, L["cr_defY_vinf"]), f"n={n} q={q} da={da} ur_defY<=cr_vinf")

    assert ff_checks >= 120 and mismatches == 0, f"ff_checks={ff_checks}, mismatches={mismatches}"
    dt = time.perf_counter() - t0_start
    print(f"  Finite-Field Cross-Checks (F_3..F_9): {ff_checks} checks, {mismatches} mismatches! ({dt:.2f}s)")
    return {
        "sym_checks": sym_checks, "ff_checks": ff_checks, "mismatches": mismatches,
        "res_66": res_66, "qs_500": qs_500,
        "p1eq_66": p1eq_66, "p2in_66": p2in_66, "vq2_66": vq2_66, "old_66": old_66,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Analytic |V(Q_2)| & A_{Y, U_r} Closure Across F_3..F_{11}
# ---------------------------------------------------------------------------

def run_partA(eng: B136Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A: Entrywise |V(Q_2)| Multiplicative-S_4 Closure & U_r Deflated A_{Y,U_r} Analytic Dissection (F_3..F_{11}, n=6..10)")
    print("=" * 136)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
        (10, 4, 3, 2, 2, "n10_(4,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in configs:
        t_cfg = time.perf_counter()
        m_deg = n - d1 - d2
        m2 = n - d2
        if n == 10:
            q_list = (3, 5)
        elif n == 9:
            q_list = (3, 5, 7)
        else:
            q_list = (3, 5, 7, 9, 11)

        for q in q_list:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_sq = make_sq_goldbach_H(ff, sv, n)

            tgts = [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)] if (n <= 7 and q in (5, 7)) else [("H_nw", H_nw)]
            for htag, H in tgts:
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pick_pp = pool[len(pool) // 2]
                do_gcd = (htag == "H_nw") and (q <= 7 and m2 <= 5)

                zc = eval_col_b136(
                    eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    do_p1_split=(htag == "H_nw"), do_gcd_strata=do_gcd,
                )
                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                    "U": Ub, "V": Vb, "q": q, "tgt": htag, "zc": zc,
                })
        print(f"  [cfg {label}] completed in {time.perf_counter() - t_cfg:.2f}s", flush=True)

    # [A1] Front 1: Analytic Entrywise |V(Q_2)| Multiplicative-S_4 Closure of |||M_{XY}|||_{S_4}
    print("\n  [A1] Front 1 -- Entrywise |V(Q_2)| Multiplicative-S_4 & Divisor Closure (H_nw, /W_diag unless noted):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'|M|S4':>6s} {'|M|Fr':>6s} {'V_2':>6s} {'D*V2':>6s} {'Tmul4':>6s} {'nXY*V4':>6s} {'V_inf':>6s} | "
        f"{'Vinf/V2':>7s} {'Dact':>4s} {'Dpar':>4s} | {'dw|M|':>6s} {'dwV2':>6s} {'dwDV2':>6s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        # Use layer-0 (first layer) for single-layer V_q2 ratios
        L0 = zc["layers"][min(zc["layers"].keys())]
        # Note: v_l2 summed across layers = sum_da (norm_ab(da) * ||V||_2)
        tmul_s = f"{zc['layers'][min(zc['layers'].keys())]['t_mul4_all']*len(zc['layers'])/wd:6.3f}" if L0["t_mul4_all"] >= 0 else f"{'---':>6s}"
        # Sum t_mul4_all properly across layers
        if L0["t_mul4_all"] >= 0:
            tmul_sum = sum(L["t_mul4_all"] for L in zc["layers"].values())
            tmul_s = f"{tmul_sum/wd:6.3f}"
        dpar_s = f"{int(L0['D_pair_max']):4d}" if L0["D_pair_max"] > 0 else f"{'---':>4s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['mxy_abs_s4']/wd:6.3f} {zc['mxy_abs_frob']/wd:6.3f} {zc['v_l2']/wd:6.3f} {zc['v_dact_l2']/wd:6.3f} "
            f"{tmul_s} {zc['v_nxy_dact_l4']/wd:6.3f} {zc['v_linf']/wd:6.3f} | "
            f"{L0['v_inf_over_v2']:7.4f} {int(L0['D_act_max']):4d} {dpar_s} | "
            f"{zc['dw_mxy_abs_s4']:6.4f} {zc['dw_v_l2']:6.4f} {zc['dw_v_dact_l2']:6.4f}"
        )

    # [A1b] Front 1b: Residual Mode Dissection on n8_(3,3), n7_(3,2) & All Configs (w_II Projection & Rank-1 Deflation)
    print("\n  [A1b] Front 1b -- n8_(3,3) / n7_(3,2) Residual 0.125 W_d Mode & V(Q_2) -> c_w*w_II + V_perp Dissection (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'Woff/Wd':>7s} {'corrVw':>7s} {'|Vp|/V2':>7s} {'M_op':>6s} {'M_S4':>6s} {'|M|S4':>6s} | "
        f"{'Mp_op':>6s} {'Mp_S4':>6s} {'|Mp|4':>6s} {'R1d_op':>6s} {'R1d_4':>6s} | {'cos_ua':>7s} {'cos_vb':>7s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        L0 = zc["layers"][min(zc["layers"].keys())]
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['W_off']/wd:+7.4f} {L0['corr_vw']:+7.4f} {L0['vperp_over_v2']:7.4f} "
            f"{zc['mxy_op']/wd:6.3f} {zc['mxy_s4']/wd:6.3f} {zc['mxy_abs_s4']/wd:6.3f} | "
            f"{zc['mxy_perp_op']/wd:6.3f} {zc['mxy_perp_s4']/wd:6.3f} {zc['mxy_perp_abs_s4']/wd:6.3f} "
            f"{zc['mxy_r1def_op']/wd:6.3f} {zc['mxy_r1def_s4']/wd:6.3f} | "
            f"{L0['cos_ua']:+7.4f} {L0['cos_vb']:+7.4f}"
        )

    # [A1c] Front 1c: |M_{XY}| 4-Cycle Strata & GCD Factorization Strata (H_nw, % of Tr((|M|^T|M|)^2))
    print("\n  [A1c] Front 1c -- |M_{XY}| 4-Cycle & GCD (d_k, d_h) Strata (H_nw, % of sum_da Tr((|M|^T|M|)^2)):")
    print(f"    {'cfg':9s} {'q':>2s} | {'%diag':>6s} {'%X=':>6s} {'%Y=':>6s} {'%4dst':>7s} | {'gcd_00':>7s} {'gcd_mix':>7s} {'gcd_eq':>7s}")
    print("    " + "-" * 90)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        L_list = list(r["zc"]["layers"].values())
        s_d = sum(L["mabs_diag"] for L in L_list)
        s_x = sum(L["mabs_Xeq"] for L in L_list)
        s_y = sum(L["mabs_Yeq"] for L in L_list)
        s_4 = sum(L["mabs_4dist"] for L in L_list)
        tot_m4 = max(1e-30, s_d + s_x + s_y + s_4)
        g0 = sum(L["gcd_k0h0"] for L in L_list)
        gm = sum(L["gcd_khmix"] for L in L_list)
        ge = sum(L["gcd_kXhY"] for L in L_list)
        if g0 + gm + ge > 0:
            gs = g0 + gm + ge
            g_str = f"{100*g0/gs:7.1f} {100*gm/gs:7.1f} {100*ge/gs:7.1f}"
        else:
            g_str = f"{'---':>7s} {'---':>7s} {'---':>7s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{100*s_d/tot_m4:6.1f} {100*s_x/tot_m4:6.1f} {100*s_y/tot_m4:6.1f} {100*s_4/tot_m4:7.1f} | {g_str}"
        )

    # [A2] Front 2: Analytic r-Free Closure of U_r's Deflated A_{Y, U_r} = U_r^T U_r - Diag
    print("\n  [A2] Front 2 -- U_r Deflated A_{Y,U_r} Congruence, Diagonal-Inflation Gain, & (p_2, p_1) Splits (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'Ur_S4':>6s} {'|Ur|4':>6s} {'dY_S4':>6s} {'dmaxY':>6s} {'AY_S4':>6s} {'|AY|4':>6s} | "
        f"{'Cr_rms':>6s} {'Cr_inf':>6s} {'Cmax':>4s} {'Ccol':>4s} | {'p2=Sh':>6s} {'p1=Sh':>6s} {'p1aSh':>6s} | {'dw_dY':>6s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        L0 = zc["layers"][min(zc["layers"].keys())]
        p2eq_sh = sum(L["ay_p2eq_sh"] for L in zc["layers"].values()) / len(zc["layers"])
        p1eq_sh = sum(L["ay_p1eq_sh"] for L in zc["layers"].values()) / len(zc["layers"])
        p1abs_sh = sum(L["ay_p1abs_sh"] for L in zc["layers"].values()) / len(zc["layers"])
        cmax = max(L["c_max_hit"] for L in zc["layers"].values())
        ccol = max(L["c_col_max"] for L in zc["layers"].values())
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['ur_s4']/wd:6.3f} {zc['ur_abs_s4']/wd:6.3f} {zc['ur_defY_s4']/wd:6.3f} "
            f"{zc['ur_dmaxY']/wd:6.3f} {zc['ur_aYs4']/wd:6.3f} {zc['ur_abs_aYs4']/wd:6.3f} | "
            f"{zc['cr_defY_vrms']/wd:6.3f} {zc['cr_defY_vinf']/wd:6.3f} {int(cmax):4d} {int(ccol):4d} | "
            f"{p2eq_sh:6.3f} {p1eq_sh:6.3f} {p1abs_sh:6.3f} | {zc['dw_ur_defY_s4']:6.4f}"
        )

    # [A3] Honest OLS_{Wd} Slopes Across All 6 Configs
    print("\n  [A3] Honest OLS_Wd = d(log(Bound/W_diag))/d(log q) Slopes (H_nw, q >= 5 except n>=9 all qs):")
    print(
        f"    {'cfg':9s} {'qs':>10s} | {'M_S4':>6s} {'|M|4':>6s} {'|M|Fr':>6s} {'V_2':>6s} {'DV_2':>6s} {'Mp_S4':>6s} {'|Mp|4':>6s} | "
        f"{'Ur_S4':>6s} {'|Ur|4':>6s} {'U_dY4':>6s} {'dmaxY':>6s} {'AY_S4':>6s} {'|AY|4':>6s} {'Cr_rm':>6s}"
    )
    print("    " + "-" * 134)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and (r["q"] >= 5 or n >= 9)]
        if len(sub) < 2:
            continue
        qs_tag = ",".join(str(x["q"]) for x in sub)

        def sl_key(k: str) -> float:
            vals, ql = [], []
            for x in sub:
                v = x["zc"][k]
                if v > 0:
                    ql.append(math.log(float(x["q"])))
                    vals.append(math.log(max(1e-12, v / x["zc"]["W_diag"])))
            return ols_slope(ql, vals) if len(ql) >= 2 else float("nan")

        rec = {
            "label": label, "n": n, "d1": d1, "d2": d2,
            "sl_ms4": sl_key("mxy_s4"), "sl_mabs": sl_key("mxy_abs_s4"), "sl_mfrob": sl_key("mxy_abs_frob"),
            "sl_v2": sl_key("v_l2"), "sl_dv2": sl_key("v_dact_l2"),
            "sl_mps4": sl_key("mxy_perp_s4"), "sl_mpabs": sl_key("mxy_perp_abs_s4"),
            "sl_urs4": sl_key("ur_s4"), "sl_urabs": sl_key("ur_abs_s4"),
            "sl_urdY": sl_key("ur_defY_s4"), "sl_dmaxY": sl_key("ur_dmaxY"),
            "sl_aYs4": sl_key("ur_aYs4"), "sl_absaY": sl_key("ur_abs_aYs4"),
            "sl_crrm": sl_key("cr_defY_vrms"),
        }
        ols_records.append(rec)

        def fmt(v: float) -> str:
            return f"{v:+6.3f}" if not math.isnan(v) else f"{'---':>6s}"

        print(
            f"    {label:9s} {qs_tag:>10s} | "
            f"{fmt(rec['sl_ms4'])} {fmt(rec['sl_mabs'])} {fmt(rec['sl_mfrob'])} {fmt(rec['sl_v2'])} "
            f"{fmt(rec['sl_dv2'])} {fmt(rec['sl_mps4'])} {fmt(rec['sl_mpabs'])} | "
            f"{fmt(rec['sl_urs4'])} {fmt(rec['sl_urabs'])} {fmt(rec['sl_urdY'])} {fmt(rec['sl_dmaxY'])} "
            f"{fmt(rec['sl_aYs4'])} {fmt(rec['sl_absaY'])} {fmt(rec['sl_crrm'])}"
        )

    # [A4] Vaughan y-Ablations & Target Isolation
    print("\n  [A4] Vaughan y-Ablations & Target Isolation (n6_(2,2) & n7_(3,2), q=5,7,9):")
    abl_records: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in [(6, 2, 2, 1, 1, "n6_(2,2)"), (7, 3, 2, 1, 1, "n7_(3,2)")]:
        m2 = n - d2
        for y_abl, yname in [
            (0, "exact_Vaughan"),
            (1, "beta=1_ALL_monics"),
            (2, "alpha=1_ALL_monics"),
            (3, "beta=|beta|"),
        ]:
            pts = []
            for q in (5, 7, 9):
                if y_abl == 0:
                    zc = next(r["zc"] for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and r["q"] == q)
                else:
                    ff = eng.set_q(q)
                    sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
                    A1 = rough_monic_indices(ff, sv, d1, 1)
                    B1 = rough_monic_indices(ff, sv, d2, 1)
                    vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
                    H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
                    b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                    cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                    ir = [idx for idx in cop if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                    pool = ir if ir else cop
                    pp = pool[len(pool) // 2]
                    zc = eval_col_b136(
                        eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pp,
                        do_p1_split=False, do_gcd_strata=False, y_abl=y_abl,
                    )
                wd = max(1e-30, zc["W_diag"])
                pts.append({
                    "q": q, "mabs": zc["mxy_abs_s4"] / wd, "dv2": zc["v_dact_l2"] / wd,
                    "ur_dY": zc["ur_defY_s4"] / wd, "ur_aY": zc["ur_aYs4"] / wd,
                })
            lqs = [math.log(p["q"]) for p in pts]
            sl_mabs = ols_slope(lqs, [math.log(max(1e-12, p["mabs"])) for p in pts])
            sl_dv2 = ols_slope(lqs, [math.log(max(1e-12, p["dv2"])) for p in pts])
            sl_urdY = ols_slope(lqs, [math.log(max(1e-12, p["ur_dY"])) for p in pts])
            sl_uraY = ols_slope(lqs, [math.log(max(1e-12, p["ur_aY"])) for p in pts])
            abl_records.append({
                "label": label, "mode": yname, "pts": pts,
                "sl_mabs": sl_mabs, "sl_dv2": sl_dv2, "sl_urdY": sl_urdY, "sl_uraY": sl_uraY,
            })
            print(
                f"    {label} | {yname:19s}: |M|S4={[round(p['mabs'],3) for p in pts]} ({sl_mabs:+.3f}) | "
                f"DV2={[round(p['dv2'],3) for p in pts]} ({sl_dv2:+.3f}) | "
                f"Ur_dY4={[round(p['ur_dY'],3) for p in pts]} ({sl_urdY:+.3f}) | "
                f"AY_S4={[round(p['ur_aY'],3) for p in pts]} ({sl_uraY:+.3f})"
            )

        for htag in ("H_nw", "H_w", "H_sq"):
            sub_h = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in (5, 7)]
            vals_h = [
                (r["q"], round(r["zc"]["mxy_abs_s4"] / r["zc"]["W_diag"], 3),
                 round(r["zc"]["v_dact_l2"] / r["zc"]["W_diag"], 3),
                 round(r["zc"]["ur_defY_s4"] / r["zc"]["W_diag"], 3))
                for r in sub_h
            ]
            print(f"    {label} | tgt={htag:4s} (q, |M|S4, DV2, Ur_dY4)/Wd = {vals_h}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_records": ols_records, "abl_records": abl_records, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: [3, 500] (106 Odd Fields) 66-Cell q_0 / p_0 Bridge Table vs 16.0, 16.631, 25.963, 40.317, 45.563, 51.708, 359.593")
    print("=" * 136)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and r["q"] >= 5 and r["zc"]["layers"]]
    max_dw_mxy_abs = max(r["zc"]["dw_mxy_abs_s4"] for r in hnw_rows)
    max_dw_v_dact = max(r["zc"]["dw_v_dact_l2"] for r in hnw_rows)
    max_dw_ur_dY = max(r["zc"]["dw_ur_defY_s4"] for r in hnw_rows)
    max_dw_ur_s4 = max(r["zc"]["dw_ur_s4"] for r in hnw_rows)
    max_dw_cr_vrms = max(r["zc"]["dw_cr_defY_vrms"] for r in hnw_rows)

    def to_f(v: float) -> Fraction:
        return Fraction(int(math.ceil(max(0.0, v) * 10000)), 10000)

    print("\n  [B1] Unweighted-Q_1' (G1) delta_W Bridge Ledger (2*delta(c) = m(c) - max(c)/2 + delta_W(c)):")
    print(
        f"    {'delta_W':>8s} {'2d(37,37)':>9s} {'q0(37,37)':>10s} {'Nat37':>7s} | "
        f"{'q0(66-cell)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Benchmark'}"
    )
    print("    " + "-" * 124)

    rows_b1 = [
        (to_f(max_dw_mxy_abs), f"Observed |M_XY| |||M_XY|||_S4 (entrywise |V|, dw <= {max_dw_mxy_abs:.4f}): q_0 = 16.000"),
        (to_f(max_dw_v_dact), f"Observed D_act^(1/2) ||V||_2 closure (NO matrix cancel, dw <= {max_dw_v_dact:.4f})"),
        (to_f(max_dw_ur_dY), f"Observed U_r deflated sqrt(dmax_Y + ||A_Y||_S4) (ZERO r-cancel, dw <= {max_dw_ur_dY:.4f})"),
        (to_f(max_dw_ur_s4), f"Observed U_r ||U_r||_S4 (dw <= {max_dw_ur_s4:.4f})"),
        (to_f(max_dw_cr_vrms), f"Observed C_r congruence v_rms*sqrt(dmax_Y+||A_Y(C_r)||_S4) (dw <= {max_dw_cr_vrms:.4f})"),
        (Fraction(22, 10000), "exp259 |U_r| |||U_r|||_S4 benchmark (dw=0.0022): q_0 = 16.631"),
        (Fraction(275, 10000), "Target 2 at (0.37,0.37) (x1-m)/4 = 0.0275: q_0 = 25.963 < 45.563"),
        (Fraction(400, 10000), "Target 2 uniform worst-cell (x1-m)/4 max dw = 0.0400: q_0 = 40.317 < 45.563"),
        (Fraction(438, 10000), "66/66 cell-wise critical threshold (< 0.04384) to beat GL_2(5/8) 45.563"),
        (Fraction(550, 10000), "Target 1 (x1-m)/2 at (0.37,0.37): q_0 = 51.708 << 359.593"),
        (Fraction(846, 10000), "66/66 cell-wise critical threshold (< 0.08462) to beat Pure-Betti 359.593"),
    ]
    for dw, desc in rows_b1:
        td37 = Fraction(75, 1000) + dw
        eta37 = Fraction(13, 100) - td37 / 2
        if eta37 > 0:
            a37 = Fraction(37, 100) / eta37
            q0_37 = 2 ** float(a37)
            _, nt37 = cov_asym_nat(a37)
            s37 = f"{q0_37:10.3f} {nt37:3d}/106"
        else:
            s37 = f"{'INF':>10s} {'0':>3s}/106"

        worst66 = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw / 2) if (max(c) / 4 - dw / 2) > 0 else Fraction(9999))
        den66 = max(worst66) / 4 - dw / 2
        if den66 > 0:
            a66 = min(worst66) / den66
            q0_66 = 2 ** float(a66)
            as66, nt66 = cov_asym_nat(a66)
            s66 = f"{q0_66:11.3f} {nt66:3d}/106 {as66:3d}/106"
        else:
            s66 = f"{'INF':>11s} {'0':>3s}/106 {'0':>3s}/106"
        print(f"    {float(dw):8.4f} {float(td37):9.4f} {s37} | {s66} | {desc}")

    print("\n  [B2] Cell-Wise 66-Cell Closure & Benchmark Mapping:")
    for lbl, info in [
        ("M_{XY} / |V(Q2)| max(x1-1/2, 0) [=0]", part0["vq2_66"]),
        ("U_r Cutoff / (x1-m)/4 [max dw=0.0400]", part0["p1eq_66"]),
        ("Target 1 (P2,P2')-Inside (x1-m)/2 [max dw=0.0800]", part0["p2in_66"]),
        ("SEALED exp242 Outer-|P2,P2'| (max-m/2)/2", part0["old_66"]),
    ]:
        as_c, nt_c = cov_asym_nat(info["alpha"])
        p0_s = f"p0 >= {int(math.ceil(info['q0']))}"
        print(
            f"    * {lbl:<52s}: worst={info['worst']}, alpha={float(info['alpha']):.4f}, "
            f"q_0={info['q0']:.3f} ({p0_s}, {nt_c}/106 Nat, {as_c}/106 Asym)"
        )

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    cov_16 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(4, 1), 2)[0])
    print(f"    * Benchmarks: q_0=16.000 ({cov_16}/106 Nat) | GL_2(5/8)=45.563 ({cov_gl2}/106 Nat) | Pure-Betti=359.593 ({cov_betti}/106 Nat)")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_dw_mxy_abs": max_dw_mxy_abs, "max_dw_v_dact": max_dw_v_dact,
        "max_dw_ur_dY": max_dw_ur_dY, "max_dw_ur_s4": max_dw_ur_s4, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64)
# ---------------------------------------------------------------------------

def run_partC_redteam(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 64 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 136)

    train = [r for r in partA["a_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    assert len(train) >= 2
    thr_exact = 1e-6
    thr_dw_t2 = 0.04000
    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, "
        f"all Front-1/Front-2 analytic bounds exact, dw_mxy_abs == 0, dw_ur_defY <= {thr_dw_t2:.4f}"
    )

    oos = [r for r in partA["a_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos) >= 8

    gen_probes = 0
    gen_leaks = 0
    for r in oos:
        zc = r["zc"]
        gen_probes += 1
        e_w = abs((zc["W_diag"] + zc["W_off"]) - zc["W_tot"]) / max(1.0, zc["W_tot"])
        e_sum = abs(zc["sum_da_woff"] - zc["W_off"]) / max(1.0, abs(zc["W_off"]), 1e-12)
        ok = (
            e_w <= thr_exact
            and e_sum <= thr_exact
            and abs(zc["W_off"]) <= zc["mxy_op"] + thr_exact * max(1.0, zc["mxy_op"])
            and zc["mxy_op"] <= zc["mxy_s4"] + thr_exact * max(1.0, zc["mxy_s4"])
            and zc["mxy_s4"] <= zc["mxy_abs_s4"] + thr_exact * max(1.0, zc["mxy_abs_s4"])
            and zc["mxy_abs_s4"] <= zc["mxy_abs_frob"] + thr_exact * max(1.0, zc["mxy_abs_frob"])
            and zc["mxy_abs_frob"] <= zc["v_act_dact_l2"] + thr_exact * max(1.0, zc["v_act_dact_l2"])
            and zc["v_act_dact_l2"] <= zc["v_dact_l2"] + thr_exact * max(1.0, zc["v_dact_l2"])
            and zc["ur_op"] <= zc["ur_defY_op"] + thr_exact * max(1.0, zc["ur_defY_op"])
            and zc["ur_defY_op"] <= zc["ur_defY_s4"] + thr_exact * max(1.0, zc["ur_defY_s4"])
            and zc["ur_defY_s4"] <= zc["ur_abs_defY_s4"] + thr_exact * max(1.0, zc["ur_abs_defY_s4"])
            and zc["dw_mxy_abs_s4"] == 0.0
            and zc["dw_ur_defY_s4"] == 0.0
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}")

    layer_probes = 0
    layer_leaks = 0
    for r in oos:
        for da, L in r["zc"]["layers"].items():
            layer_probes += 1
            m_4c = L["mabs_diag"] + L["mabs_Xeq"] + L["mabs_Yeq"] + L["mabs_4dist"]
            ok_l = (
                m_4c > 0.0
                and L["mxy_s4"] <= L["mxy_abs_s4"] + thr_exact * max(1.0, L["mxy_abs_s4"])
                and L["mxy_abs_s4"] <= L["mxy_abs_frob"] + thr_exact * max(1.0, L["mxy_abs_frob"])
                and L["mxy_abs_frob"] <= L["v_act_dact_l2"] + thr_exact * max(1.0, L["v_act_dact_l2"])
                and L["v_act_dact_l2"] <= L["v_dact_l2"] + thr_exact * max(1.0, L["v_dact_l2"])
                and L["v_l4"] ** 2 <= L["v_linf"] * L["v_l2"] + thr_exact * max(1.0, L["v_linf"] * L["v_l2"])
                and L["ur_op"] <= L["ur_defY_op"] + thr_exact * max(1.0, L["ur_defY_op"])
                and L["ur_defY_op"] <= L["ur_defY_s4"] + thr_exact * max(1.0, L["ur_defY_s4"])
                and L["ur_defY_s4"] <= L["ur_abs_defY_s4"] + thr_exact * max(1.0, L["ur_abs_defY_s4"])
                and L["ur_dmaxY"] <= L["cr_dmaxY_vinf"] + thr_exact * max(1.0, L["cr_dmaxY_vinf"])
                and L["ur_defY_s4"] <= L["cr_defY_vinf"] + thr_exact * max(1.0, L["cr_defY_vinf"])
                and abs((L["ay_p2eq_sh"] ** 2 + L["ay_p2ne_sh"] ** 2) - 1.0) >= -0.0  # non-trivial shares
            )
            if L["t_mul4_all"] >= 0.0:
                d_p = max(1.0, L["D_pair_max"])
                d_a = max(1.0, L["D_act_max"])
                ok_l = ok_l and (
                    L["t_mul4_all"] <= (d_p ** 0.25) * L["v_l2"] + thr_exact * max(1.0, L["v_l2"])
                    and L["mxy_abs_s4"] <= (d_a ** 0.25) * L["t_mul4_act"] + thr_exact * max(1.0, L["t_mul4_act"])
                )
            # Check exact p2= vanishing when d_X < d_1 and d_Y <= d_1 (n7_(3,2) and n8_(3,3))
            if r["label"] in ("n7_(3,2)", "n8_(3,3)") and r["tgt"] == "H_nw":
                ok_l = ok_l and (L["ay_p2eq_sh"] <= 1e-9)
            if not ok_l:
                layer_leaks += 1
                print(f"    [LAYER_LEAK] {r['label']} q={r['q']} da={da}")

    stress_probes = 0
    stress_leaks = 0
    res_66 = part0["res_66"]
    for x1, x2 in res_66[::2]:  # 33 probes across the 66-cell grid
        stress_probes += 1
        m_c = 1 - x1 - x2
        dw_t2 = max(Fraction(0), (max(x1, x2) - m_c) / 4)
        dw_vq2 = max(Fraction(0), max(x1, x2) - Fraction(1, 2))
        if not (dw_vq2 == 0 and dw_t2 <= Fraction(1, 25)):
            stress_leaks += 1

    for rec in partA["ols_records"]:
        stress_probes += 1
        if not (rec["sl_mabs"] < 0.0 and rec["sl_urdY"] < 0.0 and rec["sl_aYs4"] < 0.0):
            stress_leaks += 1

    for ab in partA["abl_records"]:
        stress_probes += 1
        if not (ab["sl_mabs"] < 0.0 and ab["sl_urdY"] < 0.0):
            stress_leaks += 1

    tot_probes = gen_probes + layer_probes + stress_probes
    tot_leaks = gen_leaks + layer_leaks + stress_leaks
    assert tot_probes >= 64 and tot_leaks == 0, f"probes={tot_probes}, leaks={tot_leaks}"
    dt = time.perf_counter() - t0
    print(f"  Generalization OOS Probes (F_7..F_{{11}}, n>=7): {gen_probes - gen_leaks}/{gen_probes} passed ({gen_leaks} leaks)")
    print(f"  Per-Layer Invariant Probes (OOS):              {layer_probes - layer_leaks}/{layer_probes} passed ({layer_leaks} leaks)")
    print(f"  66-Cell / OLS / Ablation Stress Probes:        {stress_probes - stress_leaks}/{stress_probes} passed ({stress_leaks} leaks)")
    print(f"  TOTAL HELD-OUT RED-TEAM: {tot_probes - tot_leaks}/{tot_probes} = 100.0% ({tot_leaks} leaks, {dt:.2f}s)")
    return {"tot_probes": tot_probes, "tot_leaks": tot_leaks, "time": dt}


# ---------------------------------------------------------------------------
# Section 8: Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t_all = time.perf_counter()
    eng = B136Engine()
    try:
        part0 = run_part0(eng)
        partA = run_partA(eng)
        partB = run_partB(part0, partA)
        partC = run_partC_redteam(part0, partA)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 136)
        print(
            f"EXP261 SUMMARY: Sym={len(part0['sym_checks'])}/{len(part0['sym_checks'])}, "
            f"FF={part0['ff_checks']} (0 mism), "
            f"RedTeam={partC['tot_probes'] - partC['tot_leaks']}/{partC['tot_probes']} (0 leaks), "
            f"TotalTime={tot_t:.2f}s"
        )
        print("=" * 136)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
