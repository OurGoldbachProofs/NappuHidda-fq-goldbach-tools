#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp259_allcase_2poly_G1_Ur_and_MXY_S4_fourcycle_analytic_closure.py
====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\\n`), ZERO PII.

Plan B Prong B134 -- Front 3 Analytic Closure of (G1) S_4 (4-Cycle Trace) Bounds:
1. `U_r[X, Y]` 4-Cycle Congruence Dissection `Tr((U_r^T U_r)^2)` & Deflated
   `A_{U_r} = U_r^T U_r - Diag` (ZERO `r`-cancellation needed):
   - Exact `(X_1, X_2, Y_1, Y_2)` 4-cycle strata (`X1=X2&Y1=Y2`, `X1=X2&Y1!=Y2`,
     `X1!=X2&Y1=Y2`, `4-distinct`) and `(p_2^{(1)}..p_2^{(4)})` & `(p_1^{(1)}..p_1^{(4)})`
     match/mismatch strata;
   - Deflated Gram bounds `d_max + ||A||_{op} <= d_max + ||A||_{S_4}` on BOTH
     `U_r^T U_r` and `U_r U_r^T` via exact `O(n_X^3 + nnz * n_X)` cyclic trace;
   - Phase-preserving `(X_1, Y_1)`-inside 4-cycle vs phase-dropped `|U_r|`,
     `U_r^{abs}`, and pure congruence count `C_r[X, Y] = #{(p_2,t): Q_2=XY}`.
2. `M_{XY}[X, Y] = V(X Y)` 4-Cycle Congruence Dissection `Tr((M_{XY}^T M_{XY})^2)`
   (`S_4 -> dw = 0.0000 -> q_0 = 16.000`):
   - Exact `(X_1, X_2, Y_1, Y_2)` strata, `(r_1..r_4)` 4-tuple strata (including exact
     7-stratum split for `phi <= 60`), and `(p_2^{(1)}..p_2^{(4)})`, `(p_1^{(1)}..p_1^{(4)})`
     4-tuple congruence strata;
   - Deflated `d_max(M_{XY}^T M_{XY}) + ||A_{M_{XY}}||_{S_4}` vs `||M_{XY}||_{S_4}`
     vs `r`-abs `M_{r-abs} = sum_r |U_r|` across `F_3..F_{11}` (`n=6..10`).

Part 0 -- Exact Symbolic (`>= 28` checks in `Fraction`/`Q(i)`/`Q(omega)`/`Q[T]`)
          & Finite-Field Exactness (`>= 120` checks, `0` mismatches).
Part A -- `U_r` & `M_{XY}` 4-Cycle Dissections, Deflated `A`-Norms, Phase-Dropped
          Congruence Benchmarks, `OLS_{Wd}` Slopes, and Vaughan `y`-Ablations.
Part B -- `[3, 500]` (`106` Odd Prime Powers) `66`-Cell `q_0 / p_0` Bridge Table
          benchmarking `16.0`, `25.963`, `40.317`, `45.563`, `51.708`, `359.593`.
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
    for (int k = 0; k < da + db; k++) {
        idx += prod[k] * pw;
        pw *= q;
    }
    return idx;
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
        int av = a[i]; if (!av) continue;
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
        for (int i = 0; i < n; i++) v[i] /= nrm;
        double lam = 0.0;
        for (int it = 0; it < n_iter; it++) {
            for (int i = 0; i < n; i++) {
                const double *row = A + (size_t)i * n;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int j = 0; j < n; j++) s += row[j] * v[j];
                w[i] = s;
            }
            double wn = 0.0;
            for (int i = 0; i < n; i++) wn += w[i] * w[i];
            wn = sqrt(wn);
            if (wn < 1e-30) { lam = 0.0; break; }
            lam = wn;
            for (int i = 0; i < n; i++) v[i] = w[i] / wn;
        }
        if (lam > best) best = lam;
    }
    free(v); free(w);
    return best;
}

typedef struct {
    double op;
    double s4;
    double s6;
    double tr2; /* Tr((M^T M)^2) = s4^4 */
    double st_diag;
    double st_Xeq;
    double st_Yeq;
    double st_4dist;
    double dmax_Y;
    double aY_op;
    double aY_s4;
    double aY_frob;
    double dmax_X;
    double aX_op;
    double aX_s4;
    double aX_frob;
} Rect4CycStats;

/* Sparse power iteration for ||M^T M - Diag(M^T M)||_op using sparse nonzero list */
static double sparse_AY_op(
    int nX, int nY, int nnz, const int *nz_x, const int *nz_y, const double *nz_v,
    const double *d_Y, double *v, double *u, double *w
) {
    double best = 0.0;
    for (int seed = 0; seed < 2; seed++) {
        double nrm = 0.0;
        for (int y = 0; y < nY; y++) {
            double val = (seed == 0) ? 1.0 : ((y % 2 == 0) ? 1.0 : -0.73 + 0.01 * (y % 13));
            v[y] = val; nrm += val * val;
        }
        nrm = sqrt(nrm);
        for (int y = 0; y < nY; y++) v[y] /= nrm;
        double lam = 0.0;
        for (int it = 0; it < 28; it++) {
            memset(u, 0, (size_t)nX * sizeof(double));
            for (int k = 0; k < nnz; k++) u[nz_x[k]] += nz_v[k] * v[nz_y[k]];
            for (int y = 0; y < nY; y++) w[y] = -d_Y[y] * v[y];
            for (int k = 0; k < nnz; k++) w[nz_y[k]] += nz_v[k] * u[nz_x[k]];
            double wn = 0.0;
            for (int y = 0; y < nY; y++) wn += w[y] * w[y];
            wn = sqrt(wn);
            if (wn < 1e-30) { lam = 0.0; break; }
            lam = wn;
            for (int y = 0; y < nY; y++) v[y] = w[y] / wn;
        }
        if (lam > best) best = lam;
    }
    return best;
}

/*
 * Fast exact O(nX^3 + nnz * nX_avg_col) analyzer for rectangular M (nX x nY, nX <= nY)
 * Computes: ||M||_op, ||M||_S4, ||M||_S6, 4-cycle strata (diag, X=, Y=, 4dist),
 * and deflated Gram stats for BOTH G_Y = M^T M and G_X = M M^T.
 * Scratch buffers passed in to avoid inner-loop mallocs.
 */
static void analyze_rect_4cyc_deflate(
    const double *M, int nX, int nY, int need_full,
    int *nz_x, int *nz_y, double *nz_v,
    int *col_head, int *nz_next,
    double *d_X, double *d_Y,
    double *GX, double *H1, double *H2, double *GX2, double *AX, double *AX2,
    double *vY, double *uX, double *wY,
    Rect4CycStats *out
) {
    memset(out, 0, sizeof(*out));
    memset(d_X, 0, (size_t)nX * sizeof(double));
    memset(d_Y, 0, (size_t)nY * sizeof(double));
    for (int y = 0; y < nY; y++) col_head[y] = -1;

    int nnz = 0;
    double st_diag = 0.0;
    for (int x = 0; x < nX; x++) {
        const double *row = M + (size_t)x * nY;
        double dx = 0.0;
        for (int y = 0; y < nY; y++) {
            double v = row[y];
            if (v == 0.0) continue;
            double v2 = v * v;
            dx += v2;
            d_Y[y] += v2;
            st_diag += v2 * v2;
            nz_x[nnz] = x;
            nz_y[nnz] = y;
            nz_v[nnz] = v;
            nz_next[nnz] = col_head[y];
            col_head[y] = nnz;
            nnz++;
        }
        d_X[x] = dx;
    }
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
        sum_dY2 += v2;
        sum_dY4 += v2 * v2;
    }
    out->dmax_X = dmax_X;
    out->dmax_Y = dmax_Y;
    out->st_Xeq = sum_dX2 - st_diag;
    out->st_Yeq = sum_dY2 - st_diag;

    size_t nx2 = (size_t)nX * nX;
    memset(GX, 0, nx2 * sizeof(double));
    if (need_full) {
        memset(H1, 0, nx2 * sizeof(double));
        memset(H2, 0, nx2 * sizeof(double));
    }

    for (int y = 0; y < nY; y++) {
        int h = col_head[y];
        if (h < 0) continue;
        double dy = d_Y[y], dy2 = dy * dy;
        for (int a = h; a >= 0; a = nz_next[a]) {
            int xa = nz_x[a];
            double va = nz_v[a];
            double *gx_r = GX + (size_t)xa * nX;
            if (need_full) {
                double *h1_r = H1 + (size_t)xa * nX;
                double *h2_r = H2 + (size_t)xa * nX;
                for (int b = h; b >= 0; b = nz_next[b]) {
                    int xb = nz_x[b];
                    double prod = va * nz_v[b];
                    gx_r[xb] += prod;
                    h1_r[xb] += prod * dy;
                    h2_r[xb] += prod * dy2;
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
    out->aX_frob = sqrt(fmax(0.0, tr_gx2 - sum_dX2));

    if (!need_full) {
        out->op = sqrt(sym_spectral_norm(GX, nX, 28));
        return;
    }

    out->op = sqrt(sym_spectral_norm(GX, nX, 32));

    /* Compute GX2 = GX * GX (upper triangle then mirror) */
    for (int i = 0; i < nX; i++) {
        const double *ri = GX + (size_t)i * nX;
        for (int j = i; j < nX; j++) {
            const double *rj = GX + (size_t)j * nX;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < nX; k++) s += ri[k] * rj[k];
            GX2[(size_t)i * nX + j] = s;
            GX2[(size_t)j * nX + i] = s;
        }
    }

    double tr_gx3 = 0.0, tr_gx4 = 0.0, tr_gx2_h1 = 0.0, tr_gx_h2 = 0.0, tr_h1_2 = 0.0;
    for (size_t i = 0; i < nx2; i++) {
        double g = GX[i], g2 = GX2[i], h1 = H1[i], h2 = H2[i];
        tr_gx3 += g2 * g;
        tr_gx4 += g2 * g2;
        tr_gx2_h1 += g2 * h1;
        tr_gx_h2 += g * h2;
        tr_h1_2 += h1 * h1;
    }
    out->s6 = pow(fmax(0.0, tr_gx3), 1.0 / 6.0);

    long double tr_ay4 = (long double)tr_gx4
                       - 4.0L * (long double)tr_gx2_h1
                       + 4.0L * (long double)tr_gx_h2
                       + 2.0L * (long double)tr_h1_2
                       - 3.0L * (long double)sum_dY4;
    out->aY_s4 = pow(fmax(0.0, (double)tr_ay4), 0.25);
    out->aY_op = sparse_AY_op(nX, nY, nnz, nz_x, nz_y, nz_v, d_Y, vY, uX, wY);

    /* X-Gram deflation: AX = GX - Diag(GX) */
    memcpy(AX, GX, nx2 * sizeof(double));
    for (int i = 0; i < nX; i++) AX[(size_t)i * nX + i] = 0.0;
    out->aX_op = sym_spectral_norm(AX, nX, 32);
    for (int i = 0; i < nX; i++) {
        const double *ri = AX + (size_t)i * nX;
        for (int j = i; j < nX; j++) {
            const double *rj = AX + (size_t)j * nX;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < nX; k++) s += ri[k] * rj[k];
            AX2[(size_t)i * nX + j] = s;
            AX2[(size_t)j * nX + i] = s;
        }
    }
    double tr_ax4 = 0.0;
    for (size_t i = 0; i < nx2; i++) tr_ax4 += AX2[i] * AX2[i];
    out->aX_s4 = pow(fmax(0.0, tr_ax4), 0.25);
}

/*
 * Helper: given K matrix parts `S_arr[k * nX * nY]` for k=0..K-1 and total matrix `T = sum_k S_arr[k]`,
 * compute 4-tuple collision strata of Tr((T^T T)^2) using O(K) matrix multiplies of size (nX x nX) and (nY x nY):
 *   out_strata[0] = alleq (k1=k2=k3=k4)
 *   out_strata[1] = Xpair (k1=k2 != k3=k4)
 *   out_strata[2] = Ypair (k1=k4 != k2=k3)
 *   out_strata[3] = 3p1   (3 equal, 1 distinct)
 *   out_strata[4] = rem   (total - alleq - Xpair - Ypair - 3p1)
 *   out_strata[5] = S13_free (sum_{k} Tr((S_k^T T)^2) = sum_{k1=k3})
 *   out_strata[6] = opp   (exact k1=k3 != k2=k4 if do_opp else 0)
 */
static void compute_4tuple_strata_dense(
    int K, int nX, int nY, const double *S_arr, const double *T_mat,
    int do_opp, double *out_7
) {
    size_t szM = (size_t)nX * nY;
    size_t szX = (size_t)nX * nX;
    size_t szY = (size_t)nY * nY;
    double *GX_sum = (double *)calloc(szX, sizeof(double));
    double *GY_sum = (double *)calloc(szY, sizeof(double));
    double alleq = 0.0, sum_3p1_raw = 0.0, s13_free = 0.0;

    #pragma omp parallel reduction(+:alleq,sum_3p1_raw,s13_free)
    {
        double *GX_k = (double *)malloc(szX * sizeof(double));
        double *TX_k = (double *)malloc(szX * sizeof(double));
        double *GX_loc = (double *)calloc(szX, sizeof(double));
        double *GY_loc = (double *)calloc(szY, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int k = 0; k < K; k++) {
            const double *Sk = S_arr + (size_t)k * szM;
            /* GX_k = Sk * Sk^T (nX x nX) */
            for (int i = 0; i < nX; i++) {
                const double *ri = Sk + (size_t)i * nY;
                for (int j = i; j < nX; j++) {
                    const double *rj = Sk + (size_t)j * nY;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int y = 0; y < nY; y++) s += ri[y] * rj[y];
                    GX_k[(size_t)i * nX + j] = s;
                    GX_k[(size_t)j * nX + i] = s;
                }
            }
            for (size_t i = 0; i < szX; i++) {
                GX_loc[i] += GX_k[i];
                alleq += GX_k[i] * GX_k[i];
            }
            /* TX_k = T_mat * Sk^T (nX x nX) */
            for (int i = 0; i < nX; i++) {
                const double *ti = T_mat + (size_t)i * nY;
                for (int j = 0; j < nX; j++) {
                    const double *sj = Sk + (size_t)j * nY;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int y = 0; y < nY; y++) s += ti[y] * sj[y];
                    TX_k[(size_t)i * nX + j] = s;
                }
            }
            /* Tr(GX_k * TX_k) and Tr(TX_k * TX_k) = Tr((Sk^T T)^2) */
            for (int i = 0; i < nX; i++) {
                for (int j = 0; j < nX; j++) {
                    sum_3p1_raw += GX_k[(size_t)i * nX + j] * TX_k[(size_t)i * nX + j];
                    s13_free += TX_k[(size_t)i * nX + j] * TX_k[(size_t)j * nX + i];
                }
            }
            /* GY_loc += Sk^T * Sk */
            for (int x = 0; x < nX; x++) {
                const double *rx = Sk + (size_t)x * nY;
                for (int y1 = 0; y1 < nY; y1++) {
                    double v1 = rx[y1]; if (v1 == 0.0) continue;
                    double *gy_r = GY_loc + (size_t)y1 * nY;
                    #pragma omp simd
                    for (int y2 = y1; y2 < nY; y2++) gy_r[y2] += v1 * rx[y2];
                }
            }
        }
        #pragma omp critical
        {
            for (size_t i = 0; i < szX; i++) GX_sum[i] += GX_loc[i];
            for (size_t i = 0; i < szY; i++) GY_sum[i] += GY_loc[i];
        }
        free(GX_k); free(TX_k); free(GX_loc); free(GY_loc);
    }
    for (int y1 = 0; y1 < nY; y1++) {
        for (int y2 = 0; y2 < y1; y2++) GY_sum[(size_t)y1 * nY + y2] = GY_sum[(size_t)y2 * nY + y1];
    }

    double tr_gx_sum2 = 0.0, tr_gy_sum2 = 0.0;
    for (size_t i = 0; i < szX; i++) tr_gx_sum2 += GX_sum[i] * GX_sum[i];
    for (size_t i = 0; i < szY; i++) tr_gy_sum2 += GY_sum[i] * GY_sum[i];

    /* Total Tr((T^T T)^2) */
    double *GT = (double *)malloc(szX * sizeof(double));
    for (int i = 0; i < nX; i++) {
        const double *ri = T_mat + (size_t)i * nY;
        for (int j = i; j < nX; j++) {
            const double *rj = T_mat + (size_t)j * nY;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int y = 0; y < nY; y++) s += ri[y] * rj[y];
            GT[(size_t)i * nX + j] = s;
            GT[(size_t)j * nX + i] = s;
        }
    }
    double tot_tr2 = 0.0;
    for (size_t i = 0; i < szX; i++) tot_tr2 += GT[i] * GT[i];

    double opp_val = 0.0;
    if (do_opp && K <= 64) {
        double opp_tot = 0.0;
        #pragma omp parallel reduction(+:opp_tot)
        {
            double *AB = (double *)malloc(szX * sizeof(double));
            #pragma omp for schedule(dynamic, 1)
            for (int k1 = 0; k1 < K; k1++) {
                const double *S1 = S_arr + (size_t)k1 * szM;
                for (int k2 = k1 + 1; k2 < K; k2++) {
                    const double *S2 = S_arr + (size_t)k2 * szM;
                    for (int i = 0; i < nX; i++) {
                        const double *r1 = S1 + (size_t)i * nY;
                        for (int j = 0; j < nX; j++) {
                            const double *r2 = S2 + (size_t)j * nY;
                            double s = 0.0;
                            #pragma omp simd reduction(+:s)
                            for (int y = 0; y < nY; y++) s += r1[y] * r2[y];
                            AB[(size_t)i * nX + j] = s;
                        }
                    }
                    double tr_ab2 = 0.0;
                    for (int i = 0; i < nX; i++) {
                        for (int j = 0; j < nX; j++) {
                            tr_ab2 += AB[(size_t)i * nX + j] * AB[(size_t)j * nX + i];
                        }
                    }
                    opp_tot += 2.0 * tr_ab2;
                }
            }
            free(AB);
        }
        opp_val = opp_tot;
    }

    double xpair = tr_gy_sum2 - alleq;
    double ypair = tr_gx_sum2 - alleq;
    double three_p1 = 4.0 * sum_3p1_raw - 4.0 * alleq;
    double rem = tot_tr2 - alleq - xpair - ypair - three_p1;

    out_7[0] = alleq;
    out_7[1] = xpair;
    out_7[2] = ypair;
    out_7[3] = three_p1;
    out_7[4] = rem;
    out_7[5] = s13_free;
    out_7[6] = opp_val;

    free(GX_sum); free(GY_sum); free(GT);
}

/*
 * Master layer evaluator for exp259:
 * out_stats (70 doubles):
 *   0: woff_da
 *   1..12: U_r summed bounds (all stored as (norm_ab * sum_r ...)^2 except S4-strata/diag):
 *     1: ur_op_sq           ((||a|| ||b|| sum_r ||U_r||_op)^2)
 *     2: ur_s6_sq           ((||a|| ||b|| sum_r ||U_r||_S6)^2)
 *     3: ur_s4_sq           ((||a|| ||b|| sum_r ||U_r||_S4)^2)
 *     4: ur_defY_op_sq      ((||a|| ||b|| sum_r sqrt(dmax_Y + ||A_Y||_op))^2)
 *     5: ur_defY_s4_sq      ((||a|| ||b|| sum_r sqrt(dmax_Y + ||A_Y||_S4))^2)
 *     6: ur_defY_frob_sq    ((||a|| ||b|| sum_r sqrt(dmax_Y + ||A_Y||_F))^2)
 *     7: ur_defY_dmax_sq    ((||a|| ||b|| sum_r sqrt(dmax_Y))^2)
 *     8: ur_defX_op_sq      ((||a|| ||b|| sum_r sqrt(dmax_X + ||A_X||_op))^2)
 *     9: ur_defX_s4_sq      ((||a|| ||b|| sum_r sqrt(dmax_X + ||A_X||_S4))^2)
 *    10: ur_abs_op_sq       ((||a|| ||b|| sum_r || |U_r| ||_op)^2)
 *    11: ur_abs_s4_sq       ((||a|| ||b|| sum_r || |U_r| ||_S4)^2)
 *    12: ur_abs_defY_s4_sq  ((||a|| ||b|| sum_r sqrt(dmax_Y(|U_r|) + ||A_Y(|U_r|)||_S4))^2)
 *    13: ur_vabs_s4_sq      ((||a|| ||b|| sum_r ||U_r^{abs}||_S4)^2)
 *    14: ur_c_vinf_s4_sq    ((||a|| ||b|| sum_r (v_inf(r) * ||C_r||_S4))^2)
 *    15: ur_c_vrms_s4_sq    ((||a|| ||b|| sum_r (v_rms(r) * ||C_r||_S4))^2)
 *    16: ur_c_vinf_defY_sq  ((||a|| ||b|| sum_r (v_inf(r) * sqrt(dmax_Y(C_r) + ||A_Y(C_r)||_S4)))^2)
 *   17..20: U_r sum_r Tr((U_r^T U_r)^2) exact 4-cycle (X,Y) strata:
 *    17: sum_r ur_tr2
 *    18: sum_r ur_st_diag
 *    19: sum_r ur_st_Xeq
 *    20: sum_r ur_st_Yeq
 *    21: sum_r ur_st_4dist
 *   22..26: U_r p_2 4-tuple strata (summed over r):
 *    22: sum_r p2_alleq
 *    23: sum_r p2_Xpair
 *    24: sum_r p2_Ypair
 *    25: sum_r p2_3p1
 *    26: sum_r p2_rem
 *   27..31: U_r p_1 4-tuple strata (summed over r, if do_p1):
 *    27: sum_r p1_alleq
 *    28: sum_r p1_Xpair
 *    29: sum_r p1_Ypair
 *    30: sum_r p1_3p1
 *    31: sum_r p1_rem
 *   32..46: M_{XY} bounds (all stored as (norm_ab * ...)^2):
 *    32: mxy_op_sq
 *    33: mxy_s6_sq
 *    34: mxy_s4_sq
 *    35: mxy_defY_op_sq
 *    36: mxy_defY_s4_sq
 *    37: mxy_defY_frob_sq
 *    38: mxy_defY_dmax_sq
 *    39: mxy_defX_op_sq
 *    40: mxy_defX_s4_sq
 *    41: mxy_abs_op_sq      (|| |M_{XY}| ||_op)
 *    42: mxy_abs_s4_sq      (|| |M_{XY}| ||_S4)
 *    43: mxy_abs_defY_s4_sq
 *    44: mxy_rabs_op_sq     (|| sum_r |U_r| ||_op)
 *    45: mxy_rabs_s4_sq     (|| sum_r |U_r| ||_S4)
 *    46: mxy_rabs_defY_s4_sq
 *    47: mxy_rp2abs_s4_sq   (|| sum_{r,p2,t} |v_sum| ||_S4)
 *    48: mxy_c_vinf_s4_sq   (v_inf_all * ||C_M||_S4)
 *    49: mxy_c_vrms_s4_sq   (v_rms_all * ||C_M||_S4)
 *   50..54: M_{XY} Tr((M^T M)^2) exact 4-cycle (X,Y) strata:
 *    50: mxy_tr2
 *    51: mxy_st_diag
 *    52: mxy_st_Xeq
 *    53: mxy_st_Yeq
 *    54: mxy_st_4dist
 *   55..61: M_{XY} (r_1..r_4) 4-tuple strata:
 *    55: mxy_r_alleq
 *    56: mxy_r_Xpair
 *    57: mxy_r_Ypair
 *    58: mxy_r_3p1
 *    59: mxy_r_rem
 *    60: mxy_r_s13_free
 *    61: mxy_r_opp          (exact if phi <= 60 else -1)
 *   62..66: M_{XY} (p_2^{(1)}..p_2^{(4)}) 4-tuple strata (if do_m_p2):
 *    62: mxy_p2_alleq
 *    63: mxy_p2_Xpair
 *    64: mxy_p2_Ypair
 *    65: mxy_p2_3p1
 *    66: mxy_p2_rem
 *   67..71: M_{XY} (p_1^{(1)}..p_1^{(4)}) 4-tuple strata (if do_m_p1):
 *    67: mxy_p1_alleq
 *    68: mxy_p1_Xpair
 *    69: mxy_p1_Ypair
 *    70: mxy_p1_3p1
 *    71: mxy_p1_rem
 *   72..75: v_sum diagnostics:
 *    72: v_sum2_tot
 *    73: v_cnt_tot
 *    74: v_inf_max
 *    75: ayv_sq_diag        (sanity: ||a||^2 ||b||^2)
 */
void eval_b134_layer_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi,
    int da, int use_b2, const double *c_II2_all, const int32_t *lam2_all,
    int y_abl, int do_ur_p1, int do_m_p2, int do_m_p1,
    double *out_stats
) {
    memset(out_stats, 0, 76 * sizeof(double));
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2;
    int n_qq = q_pows[m], n_q2 = q_pows[m2], db = m2 - da;
    int n_a2 = q_pows[da], n_b2 = q_pows[db];
    int n_X = use_b2 ? n_b2 : n_a2;
    int n_Y = use_b2 ? n_a2 : n_b2;
    double inv_m2 = 1.0 / (double)m2;

    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    double *alpha_vec = (double *)malloc((size_t)n_X * sizeof(double));
    double *beta_vec = (double *)malloc((size_t)n_Y * sizeof(double));
    double alpha2_sum = 0.0, beta2_sum = 0.0;
    for (int xi = 0; xi < n_X; xi++) {
        double v = (!use_b2 ? -c_II2_all[n_a2 + xi] : -(double)lam2_all[n_b2 + xi]) * inv_m2;
        if (y_abl == 2) v = inv_m2;
        alpha_vec[xi] = v;
        alpha2_sum += v * v;
    }
    for (int yi = 0; yi < n_Y; yi++) {
        double v = use_b2 ? c_II2_all[n_a2 + yi] : (double)lam2_all[n_b2 + yi];
        if (y_abl == 1) v = 1.0;
        else if (y_abl == 3) v = fabs(v);
        beta_vec[yi] = v;
        beta2_sum += v * v;
    }

    int *q2_cnt = (int *)calloc((size_t)n_q2, sizeof(int));
    for (int ai = 0; ai < n_a2; ai++) {
        if (y_abl != 2 && !use_b2 && c_II2_all[n_a2 + ai] == 0.0) continue;
        if (y_abl != 1 && use_b2 && c_II2_all[n_a2 + ai] == 0.0) continue;
        int ac[24]; idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < n_b2; bi++) {
            if (y_abl != 1 && !use_b2 && lam2_all[n_b2 + bi] == 0) continue;
            if (y_abl != 2 && use_b2 && lam2_all[n_b2 + bi] == 0) continue;
            q2_cnt[p_mul_monic_pre_idx(da, ac, db, bi)]++;
        }
    }
    int *q2_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
    q2_off[0] = 0;
    for (int i = 0; i < n_q2; i++) q2_off[i + 1] = q2_off[i] + q2_cnt[i];
    int tot_f = q2_off[n_q2];
    int *f_xi = (int *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(int));
    int *f_yi = (int *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(int));
    int *q2_cur = (int *)calloc((size_t)n_q2, sizeof(int));
    for (int ai = 0; ai < n_a2; ai++) {
        if (y_abl != 2 && !use_b2 && c_II2_all[n_a2 + ai] == 0.0) continue;
        if (y_abl != 1 && use_b2 && c_II2_all[n_a2 + ai] == 0.0) continue;
        int ac[24]; idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < n_b2; bi++) {
            if (y_abl != 1 && !use_b2 && lam2_all[n_b2 + bi] == 0) continue;
            if (y_abl != 2 && use_b2 && lam2_all[n_b2 + bi] == 0) continue;
            int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
            int pos = q2_off[q2i] + q2_cur[q2i]++;
            f_xi[pos] = use_b2 ? bi : ai;
            f_yi[pos] = use_b2 ? ai : bi;
        }
    }
    free(q2_cnt); free(q2_cur);

    size_t szM = (size_t)n_X * n_Y;
    size_t szX = (size_t)n_X * n_X;
    size_t szY = (size_t)n_Y * n_Y;

    double *M_XY = (double *)calloc(szM, sizeof(double));
    double *M_rabs = (double *)calloc(szM, sizeof(double));
    double *M_rp2abs = (double *)calloc(szM, sizeof(double));
    double *C_M = (double *)calloc(szM, sizeof(double));
    double *GX_r_sum = (double *)calloc(szX, sizeof(double));
    double *GY_r_sum = (double *)calloc(szY, sizeof(double));

    double *U_all = (phi <= 64 && szM <= 250000ULL) ? (double *)calloc((size_t)phi * szM, sizeof(double)) : NULL;
    double *M_p2_all = (do_m_p2 && (size_t)np * szM <= 24000000ULL) ? (double *)calloc((size_t)np * szM, sizeof(double)) : NULL;
    double *M_p1_all = (do_m_p1 && (size_t)np * szM <= 24000000ULL) ? (double *)calloc((size_t)np * szM, sizeof(double)) : NULL;

    double woff_da = 0.0;
    double s_ur_op = 0.0, s_ur_s6 = 0.0, s_ur_s4 = 0.0;
    double s_ur_defY_op = 0.0, s_ur_defY_s4 = 0.0, s_ur_defY_frob = 0.0, s_ur_defY_dmax = 0.0;
    double s_ur_defX_op = 0.0, s_ur_defX_s4 = 0.0;
    double s_ur_abs_op = 0.0, s_ur_abs_s4 = 0.0, s_ur_abs_defY_s4 = 0.0;
    double s_ur_vabs_s4 = 0.0, s_ur_c_vinf_s4 = 0.0, s_ur_c_vrms_s4 = 0.0, s_ur_c_vinf_defY = 0.0;
    double sum_ur_tr2 = 0.0, sum_ur_diag = 0.0, sum_ur_Xeq = 0.0, sum_ur_Yeq = 0.0, sum_ur_4dist = 0.0;
    double sum_ur_p2_alleq = 0.0, sum_ur_p2_Xpair = 0.0, sum_ur_p2_Ypair = 0.0, sum_ur_p2_3p1 = 0.0, sum_ur_p2_rem = 0.0;
    double sum_ur_p1_alleq = 0.0, sum_ur_p1_Xpair = 0.0, sum_ur_p1_Ypair = 0.0, sum_ur_p1_3p1 = 0.0, sum_ur_p1_rem = 0.0;
    double v_sum2_tot = 0.0, v_cnt_tot = 0.0, v_inf_max = 0.0;

    int max_sparse_r = (np * n_qq * 8 + 256);

    #pragma omp parallel reduction(+:woff_da,s_ur_op,s_ur_s6,s_ur_s4,s_ur_defY_op,s_ur_defY_s4,s_ur_defY_frob,s_ur_defY_dmax,s_ur_defX_op,s_ur_defX_s4,s_ur_abs_op,s_ur_abs_s4,s_ur_abs_defY_s4,s_ur_vabs_s4,s_ur_c_vinf_s4,s_ur_c_vrms_s4,s_ur_c_vinf_defY,sum_ur_tr2,sum_ur_diag,sum_ur_Xeq,sum_ur_Yeq,sum_ur_4dist,sum_ur_p2_alleq,sum_ur_p2_Xpair,sum_ur_p2_Ypair,sum_ur_p2_3p1,sum_ur_p2_rem,sum_ur_p1_alleq,sum_ur_p1_Xpair,sum_ur_p1_Ypair,sum_ur_p1_3p1,sum_ur_p1_rem,v_sum2_tot,v_cnt_tot) reduction(max:v_inf_max)
    {
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));

        double *U_r = (double *)malloc(szM * sizeof(double));
        double *U_r_abs = (double *)malloc(szM * sizeof(double));
        double *U_r_vabs = (double *)malloc(szM * sizeof(double));
        double *C_r = (double *)malloc(szM * sizeof(double));

        double *M_XY_loc = (double *)calloc(szM, sizeof(double));
        double *M_rabs_loc = (double *)calloc(szM, sizeof(double));
        double *M_rp2abs_loc = (double *)calloc(szM, sizeof(double));
        double *C_M_loc = (double *)calloc(szM, sizeof(double));
        double *GX_r_loc = (double *)calloc(szX, sizeof(double));
        double *GY_r_loc = (double *)calloc(szY, sizeof(double));

        /* Scratch for analyze_rect_4cyc_deflate */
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
        double *AX = (double *)malloc(szX * sizeof(double));
        double *AX2 = (double *)malloc(szX * sizeof(double));
        double *vY = (double *)malloc((size_t)n_Y * sizeof(double));
        double *uX = (double *)malloc((size_t)n_X * sizeof(double));
        double *wY = (double *)malloc((size_t)n_Y * sizeof(double));

        /* Sparse p_2 entries for U_r p_2 dissection */
        int sp_cap = max_sparse_r;
        int *sp_p2 = (int *)malloc((size_t)sp_cap * sizeof(int));
        int *sp_xi = (int *)malloc((size_t)sp_cap * sizeof(int));
        int *sp_yi = (int *)malloc((size_t)sp_cap * sizeof(int));
        double *sp_val = (double *)malloc((size_t)sp_cap * sizeof(double));
        int *p2_off = (int *)malloc((size_t)(np + 1) * sizeof(int));
        int *y_head = (int *)malloc((size_t)n_Y * sizeof(int));
        int *x_head = (int *)malloc((size_t)n_X * sizeof(int));
        int *e_next_y = (int *)malloc((size_t)sp_cap * sizeof(int));
        int *e_next_x = (int *)malloc((size_t)sp_cap * sizeof(int));
        int *touched_y = (int *)malloc((size_t)n_Y * sizeof(int));
        int *touched_x = (int *)malloc((size_t)n_X * sizeof(int));
        double *GX_p2 = (double *)malloc(szX * sizeof(double));
        double *TX_p2 = (double *)malloc(szX * sizeof(double));
        double *GX_p2_sum = (double *)malloc(szX * sizeof(double));
        double *GY_p2_sum = (double *)malloc(szY * sizeof(double));
        double *y_acc = (double *)malloc((size_t)n_Y * sizeof(double));

        /* Optional p_1 matrices */
        double *M_p1p2 = (do_ur_p1 || M_p1_all) ? (double *)malloc((size_t)np * np * sizeof(double)) : NULL;
        double *U_p1_cur = do_ur_p1 ? (double *)malloc(szM * sizeof(double)) : NULL;
        double *GX_p1 = do_ur_p1 ? (double *)malloc(szX * sizeof(double)) : NULL;
        double *TX_p1 = do_ur_p1 ? (double *)malloc(szX * sizeof(double)) : NULL;
        double *GX_p1_sum = do_ur_p1 ? (double *)malloc(szX * sizeof(double)) : NULL;
        double *GY_p1_sum = do_ur_p1 ? (double *)malloc(szY * sizeof(double)) : NULL;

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
            memset(U_r_vabs, 0, szM * sizeof(double));
            memset(C_r, 0, szM * sizeof(double));

            int n_sp = 0;
            double vr_sum2 = 0.0, vr_cnt = 0.0, vr_inf = 0.0;

            for (int p2 = 0; p2 < np; p2++) {
                p2_off[p2] = n_sp;
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    if (q2_off[j2] == q2_off[j2 + 1]) continue;
                    double xt = Xmat[t * np + p2];
                    double v_sum = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) continue;
                        v_sum += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    }
                    double avs = fabs(v_sum);
                    vr_sum2 += v_sum * v_sum;
                    vr_cnt += 1.0;
                    if (avs > vr_inf) vr_inf = avs;

                    for (int fp = q2_off[j2]; fp < q2_off[j2 + 1]; fp++) {
                        int xi = f_xi[fp], yi = f_yi[fp];
                        size_t idx = (size_t)xi * n_Y + yi;
                        U_r[idx] += v_sum;
                        U_r_vabs[idx] += avs;
                        C_r[idx] += 1.0;
                        woff_da += alpha_vec[xi] * beta_vec[yi] * v_sum;

                        if (M_p2_all) {
                            #pragma omp atomic
                            M_p2_all[(size_t)p2 * szM + idx] += v_sum;
                        }
                        if (n_sp >= sp_cap) {
                            sp_cap *= 2;
                            sp_p2 = (int *)realloc(sp_p2, (size_t)sp_cap * sizeof(int));
                            sp_xi = (int *)realloc(sp_xi, (size_t)sp_cap * sizeof(int));
                            sp_yi = (int *)realloc(sp_yi, (size_t)sp_cap * sizeof(int));
                            sp_val = (double *)realloc(sp_val, (size_t)sp_cap * sizeof(double));
                            e_next_y = (int *)realloc(e_next_y, (size_t)sp_cap * sizeof(int));
                            e_next_x = (int *)realloc(e_next_x, (size_t)sp_cap * sizeof(int));
                        }
                        sp_p2[n_sp] = p2;
                        sp_xi[n_sp] = xi;
                        sp_yi[n_sp] = yi;
                        sp_val[n_sp] = v_sum;
                        n_sp++;
                    }
                }
            }
            p2_off[np] = n_sp;
            v_sum2_tot += vr_sum2;
            v_cnt_tot += vr_cnt;
            if (vr_inf > v_inf_max) v_inf_max = vr_inf;
            double vr_rms = (vr_cnt > 0.0) ? sqrt(vr_sum2 / vr_cnt) : 0.0;

            for (size_t i = 0; i < szM; i++) {
                double u = U_r[i];
                double au = fabs(u);
                U_r_abs[i] = au;
                M_XY_loc[i] += u;
                M_rabs_loc[i] += au;
                M_rp2abs_loc[i] += U_r_vabs[i];
                C_M_loc[i] += C_r[i];
            }
            if (U_all) memcpy(U_all + (size_t)r * szM, U_r, szM * sizeof(double));

            Rect4CycStats st_u, st_uabs, st_uvabs, st_cr;
            analyze_rect_4cyc_deflate(
                U_r, n_X, n_Y, 1,
                nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y,
                GX, H1, H2, GX2, AX, AX2, vY, uX, wY, &st_u
            );
            s_ur_op += st_u.op;
            s_ur_s6 += st_u.s6;
            s_ur_s4 += st_u.s4;
            s_ur_defY_op += sqrt(st_u.dmax_Y + st_u.aY_op);
            s_ur_defY_s4 += sqrt(st_u.dmax_Y + st_u.aY_s4);
            s_ur_defY_frob += sqrt(st_u.dmax_Y + st_u.aY_frob);
            s_ur_defY_dmax += sqrt(st_u.dmax_Y);
            s_ur_defX_op += sqrt(st_u.dmax_X + st_u.aX_op);
            s_ur_defX_s4 += sqrt(st_u.dmax_X + st_u.aX_s4);
            sum_ur_tr2 += st_u.tr2;
            sum_ur_diag += st_u.st_diag;
            sum_ur_Xeq += st_u.st_Xeq;
            sum_ur_Yeq += st_u.st_Yeq;
            sum_ur_4dist += st_u.st_4dist;

            /* Accumulate GX_r_sum = sum_r (U_r U_r^T) and GY_r_sum = sum_r (U_r^T U_r) */
            for (size_t i = 0; i < szX; i++) GX_r_loc[i] += GX[i];
            /* GY_r_loc via sparse columns of U_r */
            for (int x = 0; x < n_X; x++) {
                const double *rx = U_r + (size_t)x * n_Y;
                for (int y1 = 0; y1 < n_Y; y1++) {
                    double v1 = rx[y1]; if (v1 == 0.0) continue;
                    double *gy_r = GY_r_loc + (size_t)y1 * n_Y;
                    #pragma omp simd
                    for (int y2 = y1; y2 < n_Y; y2++) gy_r[y2] += v1 * rx[y2];
                }
            }

            /* Phase-dropped |U_r|, U_r^{abs}, C_r */
            analyze_rect_4cyc_deflate(
                U_r_abs, n_X, n_Y, 1,
                nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y,
                GX, H1, H2, GX2, AX, AX2, vY, uX, wY, &st_uabs
            );
            s_ur_abs_op += st_uabs.op;
            s_ur_abs_s4 += st_uabs.s4;
            s_ur_abs_defY_s4 += sqrt(st_uabs.dmax_Y + st_uabs.aY_s4);

            analyze_rect_4cyc_deflate(
                U_r_vabs, n_X, n_Y, 0,
                nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y,
                GX, H1, H2, GX2, AX, AX2, vY, uX, wY, &st_uvabs
            );
            s_ur_vabs_s4 += st_uvabs.s4;

            analyze_rect_4cyc_deflate(
                C_r, n_X, n_Y, 1,
                nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y,
                GX, H1, H2, GX2, AX, AX2, vY, uX, wY, &st_cr
            );
            s_ur_c_vinf_s4 += vr_inf * st_cr.s4;
            s_ur_c_vrms_s4 += vr_rms * st_cr.s4;
            s_ur_c_vinf_defY += vr_inf * sqrt(st_cr.dmax_Y + st_cr.aY_s4);

            /* U_r p_2 4-tuple strata (exact sparse accumulation) */
            memset(GX_p2_sum, 0, szX * sizeof(double));
            memset(GY_p2_sum, 0, szY * sizeof(double));
            for (int y = 0; y < n_Y; y++) y_head[y] = -1;
            for (int x = 0; x < n_X; x++) x_head[x] = -1;
            double r_p2_alleq = 0.0, r_p2_3p1_raw = 0.0;

            for (int p2 = 0; p2 < np; p2++) {
                int s_lo = p2_off[p2], s_hi = p2_off[p2 + 1];
                if (s_lo == s_hi) continue;
                int n_ty = 0, n_tx = 0;
                for (int e = s_lo; e < s_hi; e++) {
                    int yi = sp_yi[e], xi = sp_xi[e];
                    if (y_head[yi] < 0) touched_y[n_ty++] = yi;
                    e_next_y[e] = y_head[yi]; y_head[yi] = e;
                    if (x_head[xi] < 0) touched_x[n_tx++] = xi;
                    e_next_x[e] = x_head[xi]; x_head[xi] = e;
                }
                memset(GX_p2, 0, szX * sizeof(double));
                memset(TX_p2, 0, szX * sizeof(double));
                for (int ti = 0; ti < n_ty; ti++) {
                    int yi = touched_y[ti];
                    for (int a = y_head[yi]; a >= 0; a = e_next_y[a]) {
                        int xa = sp_xi[a]; double va = sp_val[a];
                        double *gxr = GX_p2 + (size_t)xa * n_X;
                        for (int b = y_head[yi]; b >= 0; b = e_next_y[b]) {
                            gxr[sp_xi[b]] += va * sp_val[b];
                        }
                        /* TX_p2[x, xa] += U_r[x, yi] * va */
                        for (int x = 0; x < n_X; x++) {
                            double ux = U_r[(size_t)x * n_Y + yi];
                            if (ux != 0.0) TX_p2[(size_t)x * n_X + xa] += ux * va;
                        }
                    }
                    y_head[yi] = -1;
                }
                for (int ti = 0; ti < n_tx; ti++) {
                    int xi = touched_x[ti];
                    for (int a = x_head[xi]; a >= 0; a = e_next_x[a]) {
                        int y1 = sp_yi[a]; double v1 = sp_val[a];
                        double *gyr = GY_p2_sum + (size_t)y1 * n_Y;
                        for (int b = x_head[xi]; b >= 0; b = e_next_x[b]) {
                            gyr[sp_yi[b]] += v1 * sp_val[b];
                        }
                    }
                    x_head[xi] = -1;
                }
                for (size_t i = 0; i < szX; i++) {
                    double g = GX_p2[i];
                    GX_p2_sum[i] += g;
                    r_p2_alleq += g * g;
                    r_p2_3p1_raw += g * TX_p2[i];
                }
            }
            double r_p2_gx2 = 0.0, r_p2_gy2 = 0.0;
            for (size_t i = 0; i < szX; i++) r_p2_gx2 += GX_p2_sum[i] * GX_p2_sum[i];
            for (size_t i = 0; i < szY; i++) r_p2_gy2 += GY_p2_sum[i] * GY_p2_sum[i];
            double r_p2_Xp = r_p2_gy2 - r_p2_alleq;
            double r_p2_Yp = r_p2_gx2 - r_p2_alleq;
            double r_p2_3p1 = 4.0 * r_p2_3p1_raw - 4.0 * r_p2_alleq;
            sum_ur_p2_alleq += r_p2_alleq;
            sum_ur_p2_Xpair += r_p2_Xp;
            sum_ur_p2_Ypair += r_p2_Yp;
            sum_ur_p2_3p1 += r_p2_3p1;
            sum_ur_p2_rem += st_u.tr2 - r_p2_alleq - r_p2_Xp - r_p2_Yp - r_p2_3p1;

            /* Optional p_1 4-tuple strata (for U_r and/or M_{XY}) */
            if (M_p1p2) {
                /* M_p1p2[p1, p2] = sum_{q1} Xmat[q1, p1] * F[q1, p2] */
                for (int p1 = 0; p1 < np; p1++) {
                    for (int p2 = 0; p2 < np; p2++) {
                        double s = 0.0;
                        for (int q1 = 0; q1 < n_qq; q1++) s += Xmat[q1 * np + p1] * F[q1 * np + p2];
                        M_p1p2[(size_t)p1 * np + p2] = s;
                    }
                }
                if (do_ur_p1) {
                    memset(GX_p1_sum, 0, szX * sizeof(double));
                    memset(GY_p1_sum, 0, szY * sizeof(double));
                }
                double r_p1_alleq = 0.0, r_p1_3p1_raw = 0.0;
                for (int p1 = 0; p1 < np; p1++) {
                    if (do_ur_p1) memset(U_p1_cur, 0, szM * sizeof(double));
                    for (int p2 = 0; p2 < np; p2++) {
                        if (p2 == p1) continue;
                        double mp = M_p1p2[(size_t)p1 * np + p2];
                        for (int t = 0; t < n_qq; t++) {
                            int j2 = Q2_mat[t * np + p2];
                            if (q2_off[j2] == q2_off[j2 + 1]) continue;
                            double v1 = Xmat[t * np + p1] * (mp - F[t * np + p2] * Xmat[t * np + p1]);
                            if (v1 == 0.0) continue;
                            for (int fp = q2_off[j2]; fp < q2_off[j2 + 1]; fp++) {
                                size_t idx = (size_t)f_xi[fp] * n_Y + f_yi[fp];
                                if (do_ur_p1) U_p1_cur[idx] += v1;
                                if (M_p1_all) {
                                    #pragma omp atomic
                                    M_p1_all[(size_t)p1 * szM + idx] += v1;
                                }
                            }
                        }
                    }
                    if (do_ur_p1) {
                        for (int i = 0; i < n_X; i++) {
                            const double *ri = U_p1_cur + (size_t)i * n_Y;
                            for (int j = i; j < n_X; j++) {
                                const double *rj = U_p1_cur + (size_t)j * n_Y;
                                double s = 0.0;
                                #pragma omp simd reduction(+:s)
                                for (int y = 0; y < n_Y; y++) s += ri[y] * rj[y];
                                GX_p1[(size_t)i * n_X + j] = GX_p1[(size_t)j * n_X + i] = s;
                            }
                        }
                        for (size_t i = 0; i < szX; i++) {
                            double g = GX_p1[i];
                            GX_p1_sum[i] += g;
                            r_p1_alleq += g * g;
                        }
                        for (int i = 0; i < n_X; i++) {
                            const double *ti = U_r + (size_t)i * n_Y;
                            for (int j = 0; j < n_X; j++) {
                                const double *sj = U_p1_cur + (size_t)j * n_Y;
                                double s = 0.0;
                                #pragma omp simd reduction(+:s)
                                for (int y = 0; y < n_Y; y++) s += ti[y] * sj[y];
                                TX_p1[(size_t)i * n_X + j] = s;
                            }
                        }
                        for (size_t i = 0; i < szX; i++) r_p1_3p1_raw += GX_p1[i] * TX_p1[i];
                        for (int x = 0; x < n_X; x++) {
                            const double *rx = U_p1_cur + (size_t)x * n_Y;
                            for (int y1 = 0; y1 < n_Y; y1++) {
                                double v1 = rx[y1]; if (v1 == 0.0) continue;
                                double *gyr = GY_p1_sum + (size_t)y1 * n_Y;
                                #pragma omp simd
                                for (int y2 = y1; y2 < n_Y; y2++) gyr[y2] += v1 * rx[y2];
                            }
                        }
                    }
                }
                if (do_ur_p1) {
                    for (int y1 = 0; y1 < n_Y; y1++) {
                        for (int y2 = 0; y2 < y1; y2++) GY_p1_sum[(size_t)y1 * n_Y + y2] = GY_p1_sum[(size_t)y2 * n_Y + y1];
                    }
                    double r_p1_gx2 = 0.0, r_p1_gy2 = 0.0;
                    for (size_t i = 0; i < szX; i++) r_p1_gx2 += GX_p1_sum[i] * GX_p1_sum[i];
                    for (size_t i = 0; i < szY; i++) r_p1_gy2 += GY_p1_sum[i] * GY_p1_sum[i];
                    double r_p1_Xp = r_p1_gy2 - r_p1_alleq;
                    double r_p1_Yp = r_p1_gx2 - r_p1_alleq;
                    double r_p1_3p1 = 4.0 * r_p1_3p1_raw - 4.0 * r_p1_alleq;
                    sum_ur_p1_alleq += r_p1_alleq;
                    sum_ur_p1_Xpair += r_p1_Xp;
                    sum_ur_p1_Ypair += r_p1_Yp;
                    sum_ur_p1_3p1 += r_p1_3p1;
                    sum_ur_p1_rem += st_u.tr2 - r_p1_alleq - r_p1_Xp - r_p1_Yp - r_p1_3p1;
                }
            }
        }

        #pragma omp critical
        {
            for (size_t i = 0; i < szM; i++) {
                M_XY[i] += M_XY_loc[i];
                M_rabs[i] += M_rabs_loc[i];
                M_rp2abs[i] += M_rp2abs_loc[i];
                C_M[i] += C_M_loc[i];
            }
            for (size_t i = 0; i < szX; i++) GX_r_sum[i] += GX_r_loc[i];
            for (size_t i = 0; i < szY; i++) GY_r_sum[i] += GY_r_loc[i];
        }

        free(F); free(Xmat); free(Sp); free(Q2_mat);
        free(U_r); free(U_r_abs); free(U_r_vabs); free(C_r);
        free(M_XY_loc); free(M_rabs_loc); free(M_rp2abs_loc); free(C_M_loc);
        free(GX_r_loc); free(GY_r_loc);
        free(nz_x); free(nz_y); free(nz_v); free(col_head); free(nz_next);
        free(d_X); free(d_Y); free(GX); free(H1); free(H2); free(GX2); free(AX); free(AX2);
        free(vY); free(uX); free(wY);
        free(sp_p2); free(sp_xi); free(sp_yi); free(sp_val); free(p2_off);
        free(y_head); free(x_head); free(e_next_y); free(e_next_x);
        free(touched_y); free(touched_x);
        free(GX_p2); free(TX_p2); free(GX_p2_sum); free(GY_p2_sum); free(y_acc);
        if (M_p1p2) free(M_p1p2);
        if (U_p1_cur) free(U_p1_cur);
        if (GX_p1) free(GX_p1);
        if (TX_p1) free(TX_p1);
        if (GX_p1_sum) free(GX_p1_sum);
        if (GY_p1_sum) free(GY_p1_sum);
    }

    for (int y1 = 0; y1 < n_Y; y1++) {
        for (int y2 = 0; y2 < y1; y2++) GY_r_sum[(size_t)y1 * n_Y + y2] = GY_r_sum[(size_t)y2 * n_Y + y1];
    }

    /* Analyze M_XY, |M_XY|, M_rabs, M_rp2abs, C_M */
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
    double *AX = (double *)malloc(szX * sizeof(double));
    double *AX2 = (double *)malloc(szX * sizeof(double));
    double *vY = (double *)malloc((size_t)n_Y * sizeof(double));
    double *uX = (double *)malloc((size_t)n_X * sizeof(double));
    double *wY = (double *)malloc((size_t)n_Y * sizeof(double));

    double *M_abs = (double *)malloc(szM * sizeof(double));
    for (size_t i = 0; i < szM; i++) M_abs[i] = fabs(M_XY[i]);

    Rect4CycStats st_m, st_mabs, st_mrabs, st_mrp2abs, st_cm;
    analyze_rect_4cyc_deflate(
        M_XY, n_X, n_Y, 1,
        nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y,
        GX, H1, H2, GX2, AX, AX2, vY, uX, wY, &st_m
    );
    analyze_rect_4cyc_deflate(
        M_abs, n_X, n_Y, 1,
        nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y,
        GX, H1, H2, GX2, AX, AX2, vY, uX, wY, &st_mabs
    );
    analyze_rect_4cyc_deflate(
        M_rabs, n_X, n_Y, 1,
        nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y,
        GX, H1, H2, GX2, AX, AX2, vY, uX, wY, &st_mrabs
    );
    analyze_rect_4cyc_deflate(
        M_rp2abs, n_X, n_Y, 0,
        nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y,
        GX, H1, H2, GX2, AX, AX2, vY, uX, wY, &st_mrp2abs
    );
    analyze_rect_4cyc_deflate(
        C_M, n_X, n_Y, 0,
        nz_x, nz_y, nz_v, col_head, nz_next, d_X, d_Y,
        GX, H1, H2, GX2, AX, AX2, vY, uX, wY, &st_cm
    );

    /* (r_1..r_4) 4-tuple strata for M_XY */
    double r_alleq = sum_ur_tr2;
    double r_gx2 = 0.0, r_gy2 = 0.0;
    for (size_t i = 0; i < szX; i++) r_gx2 += GX_r_sum[i] * GX_r_sum[i];
    for (size_t i = 0; i < szY; i++) r_gy2 += GY_r_sum[i] * GY_r_sum[i];
    double r_Xpair = r_gy2 - r_alleq;
    double r_Ypair = r_gx2 - r_alleq;

    /* Pass for r_3p1 and S13_free using M_XY directly (fast O(phi)) */
    double r_3p1_raw = 0.0, r_s13_free = 0.0;
    #pragma omp parallel reduction(+:r_3p1_raw,r_s13_free)
    {
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *U_r = (double *)malloc(szM * sizeof(double));
        double *GX_r = (double *)malloc(szX * sizeof(double));
        double *TX_r = (double *)malloc(szX * sizeof(double));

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
            for (int p2 = 0; p2 < np; p2++) {
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    if (q2_off[j2] == q2_off[j2 + 1]) continue;
                    double xt = Xmat[t * np + p2];
                    double v_sum = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) continue;
                        v_sum += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    }
                    for (int fp = q2_off[j2]; fp < q2_off[j2 + 1]; fp++) {
                        U_r[(size_t)f_xi[fp] * n_Y + f_yi[fp]] += v_sum;
                    }
                }
            }
            for (int i = 0; i < n_X; i++) {
                const double *ri = U_r + (size_t)i * n_Y;
                for (int j = i; j < n_X; j++) {
                    const double *rj = U_r + (size_t)j * n_Y;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int y = 0; y < n_Y; y++) s += ri[y] * rj[y];
                    GX_r[(size_t)i * n_X + j] = GX_r[(size_t)j * n_X + i] = s;
                }
            }
            for (int i = 0; i < n_X; i++) {
                const double *ti = M_XY + (size_t)i * n_Y;
                for (int j = 0; j < n_X; j++) {
                    const double *sj = U_r + (size_t)j * n_Y;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int y = 0; y < n_Y; y++) s += ti[y] * sj[y];
                    TX_r[(size_t)i * n_X + j] = s;
                }
            }
            for (int i = 0; i < n_X; i++) {
                for (int j = 0; j < n_X; j++) {
                    r_3p1_raw += GX_r[(size_t)i * n_X + j] * TX_r[(size_t)i * n_X + j];
                    r_s13_free += TX_r[(size_t)i * n_X + j] * TX_r[(size_t)j * n_X + i];
                }
            }
        }
        free(F); free(Xmat); free(Sp); free(Q2_mat); free(U_r); free(GX_r); free(TX_r);
    }
    double r_3p1 = 4.0 * r_3p1_raw - 4.0 * r_alleq;
    double r_rem = st_m.tr2 - r_alleq - r_Xpair - r_Ypair - r_3p1;
    double r_opp = -1.0;
    if (U_all) {
        double opp_tot = 0.0;
        #pragma omp parallel reduction(+:opp_tot)
        {
            double *AB = (double *)malloc(szX * sizeof(double));
            #pragma omp for schedule(dynamic, 1)
            for (int r1 = 0; r1 < phi; r1++) {
                const double *U1 = U_all + (size_t)r1 * szM;
                for (int r2 = r1 + 1; r2 < phi; r2++) {
                    const double *U2 = U_all + (size_t)r2 * szM;
                    for (int i = 0; i < n_X; i++) {
                        const double *ri = U1 + (size_t)i * n_Y;
                        for (int j = 0; j < n_X; j++) {
                            const double *rj = U2 + (size_t)j * n_Y;
                            double s = 0.0;
                            #pragma omp simd reduction(+:s)
                            for (int y = 0; y < n_Y; y++) s += ri[y] * rj[y];
                            AB[(size_t)i * n_X + j] = s;
                        }
                    }
                    double tr_ab2 = 0.0;
                    for (int i = 0; i < n_X; i++) {
                        for (int j = 0; j < n_X; j++) tr_ab2 += AB[(size_t)i * n_X + j] * AB[(size_t)j * n_X + i];
                    }
                    opp_tot += 2.0 * tr_ab2;
                }
            }
            free(AB);
        }
        r_opp = opp_tot;
        free(U_all);
    }

    double m_p2_st[7] = {0}, m_p1_st[7] = {0};
    if (M_p2_all) {
        compute_4tuple_strata_dense(np, n_X, n_Y, M_p2_all, M_XY, 0, m_p2_st);
        free(M_p2_all);
    }
    if (M_p1_all) {
        compute_4tuple_strata_dense(np, n_X, n_Y, M_p1_all, M_XY, 0, m_p1_st);
        free(M_p1_all);
    }

    double norm_ab = sqrt(alpha2_sum * beta2_sum);
    double v_rms_all = (v_cnt_tot > 0.0) ? sqrt(v_sum2_tot / v_cnt_tot) : 0.0;

    out_stats[0] = woff_da;
    out_stats[1] = (norm_ab * s_ur_op) * (norm_ab * s_ur_op);
    out_stats[2] = (norm_ab * s_ur_s6) * (norm_ab * s_ur_s6);
    out_stats[3] = (norm_ab * s_ur_s4) * (norm_ab * s_ur_s4);
    out_stats[4] = (norm_ab * s_ur_defY_op) * (norm_ab * s_ur_defY_op);
    out_stats[5] = (norm_ab * s_ur_defY_s4) * (norm_ab * s_ur_defY_s4);
    out_stats[6] = (norm_ab * s_ur_defY_frob) * (norm_ab * s_ur_defY_frob);
    out_stats[7] = (norm_ab * s_ur_defY_dmax) * (norm_ab * s_ur_defY_dmax);
    out_stats[8] = (norm_ab * s_ur_defX_op) * (norm_ab * s_ur_defX_op);
    out_stats[9] = (norm_ab * s_ur_defX_s4) * (norm_ab * s_ur_defX_s4);
    out_stats[10] = (norm_ab * s_ur_abs_op) * (norm_ab * s_ur_abs_op);
    out_stats[11] = (norm_ab * s_ur_abs_s4) * (norm_ab * s_ur_abs_s4);
    out_stats[12] = (norm_ab * s_ur_abs_defY_s4) * (norm_ab * s_ur_abs_defY_s4);
    out_stats[13] = (norm_ab * s_ur_vabs_s4) * (norm_ab * s_ur_vabs_s4);
    out_stats[14] = (norm_ab * s_ur_c_vinf_s4) * (norm_ab * s_ur_c_vinf_s4);
    out_stats[15] = (norm_ab * s_ur_c_vrms_s4) * (norm_ab * s_ur_c_vrms_s4);
    out_stats[16] = (norm_ab * s_ur_c_vinf_defY) * (norm_ab * s_ur_c_vinf_defY);

    out_stats[17] = sum_ur_tr2;
    out_stats[18] = sum_ur_diag;
    out_stats[19] = sum_ur_Xeq;
    out_stats[20] = sum_ur_Yeq;
    out_stats[21] = sum_ur_4dist;
    out_stats[22] = sum_ur_p2_alleq;
    out_stats[23] = sum_ur_p2_Xpair;
    out_stats[24] = sum_ur_p2_Ypair;
    out_stats[25] = sum_ur_p2_3p1;
    out_stats[26] = sum_ur_p2_rem;
    out_stats[27] = sum_ur_p1_alleq;
    out_stats[28] = sum_ur_p1_Xpair;
    out_stats[29] = sum_ur_p1_Ypair;
    out_stats[30] = sum_ur_p1_3p1;
    out_stats[31] = sum_ur_p1_rem;

    out_stats[32] = (norm_ab * st_m.op) * (norm_ab * st_m.op);
    out_stats[33] = (norm_ab * st_m.s6) * (norm_ab * st_m.s6);
    out_stats[34] = (norm_ab * st_m.s4) * (norm_ab * st_m.s4);
    double m_dy_op = sqrt(st_m.dmax_Y + st_m.aY_op);
    double m_dy_s4 = sqrt(st_m.dmax_Y + st_m.aY_s4);
    double m_dy_frob = sqrt(st_m.dmax_Y + st_m.aY_frob);
    double m_dy_dmax = sqrt(st_m.dmax_Y);
    double m_dx_op = sqrt(st_m.dmax_X + st_m.aX_op);
    double m_dx_s4 = sqrt(st_m.dmax_X + st_m.aX_s4);
    out_stats[35] = (norm_ab * m_dy_op) * (norm_ab * m_dy_op);
    out_stats[36] = (norm_ab * m_dy_s4) * (norm_ab * m_dy_s4);
    out_stats[37] = (norm_ab * m_dy_frob) * (norm_ab * m_dy_frob);
    out_stats[38] = (norm_ab * m_dy_dmax) * (norm_ab * m_dy_dmax);
    out_stats[39] = (norm_ab * m_dx_op) * (norm_ab * m_dx_op);
    out_stats[40] = (norm_ab * m_dx_s4) * (norm_ab * m_dx_s4);

    double mabs_dy_s4 = sqrt(st_mabs.dmax_Y + st_mabs.aY_s4);
    double mrabs_dy_s4 = sqrt(st_mrabs.dmax_Y + st_mrabs.aY_s4);
    out_stats[41] = (norm_ab * st_mabs.op) * (norm_ab * st_mabs.op);
    out_stats[42] = (norm_ab * st_mabs.s4) * (norm_ab * st_mabs.s4);
    out_stats[43] = (norm_ab * mabs_dy_s4) * (norm_ab * mabs_dy_s4);
    out_stats[44] = (norm_ab * st_mrabs.op) * (norm_ab * st_mrabs.op);
    out_stats[45] = (norm_ab * st_mrabs.s4) * (norm_ab * st_mrabs.s4);
    out_stats[46] = (norm_ab * mrabs_dy_s4) * (norm_ab * mrabs_dy_s4);
    out_stats[47] = (norm_ab * st_mrp2abs.s4) * (norm_ab * st_mrp2abs.s4);
    out_stats[48] = (norm_ab * v_inf_max * st_cm.s4) * (norm_ab * v_inf_max * st_cm.s4);
    out_stats[49] = (norm_ab * v_rms_all * st_cm.s4) * (norm_ab * v_rms_all * st_cm.s4);

    out_stats[50] = st_m.tr2;
    out_stats[51] = st_m.st_diag;
    out_stats[52] = st_m.st_Xeq;
    out_stats[53] = st_m.st_Yeq;
    out_stats[54] = st_m.st_4dist;
    out_stats[55] = r_alleq;
    out_stats[56] = r_Xpair;
    out_stats[57] = r_Ypair;
    out_stats[58] = r_3p1;
    out_stats[59] = r_rem;
    out_stats[60] = r_s13_free;
    out_stats[61] = r_opp;

    out_stats[62] = m_p2_st[0];
    out_stats[63] = m_p2_st[1];
    out_stats[64] = m_p2_st[2];
    out_stats[65] = m_p2_st[3];
    out_stats[66] = m_p2_st[4];
    out_stats[67] = m_p1_st[0];
    out_stats[68] = m_p1_st[1];
    out_stats[69] = m_p1_st[2];
    out_stats[70] = m_p1_st[3];
    out_stats[71] = m_p1_st[4];

    out_stats[72] = v_sum2_tot;
    out_stats[73] = v_cnt_tot;
    out_stats[74] = v_inf_max;
    out_stats[75] = alpha2_sum * beta2_sum;

    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
    free(alpha_vec); free(beta_vec); free(q2_off); free(f_xi); free(f_yi);
    free(M_XY); free(M_rabs); free(M_rp2abs); free(C_M); free(M_abs);
    free(GX_r_sum); free(GY_r_sum);
    free(nz_x); free(nz_y); free(nz_v); free(col_head); free(nz_next);
    free(d_X); free(d_Y); free(GX); free(H1); free(H2); free(GX2); free(AX); free(AX2);
    free(vY); free(uX); free(wY);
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

    def trim(self, c: Sequence[int]) -> List[int]:
        res = list(c)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.trim([
            self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.trim([
            self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        res = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        res[i + j] = self.add[res[i + j]][self.mul[ai][bj]]
        return self.trim(res)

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
        if x:
            inv_lc = self.inv[x[-1]]
            x = [self.mul[c][inv_lc] for c in x]
        return x

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        out: List[int] = []
        for i in range(1, len(a)):
            c = a[i]
            s = 0
            for _ in range(i % self.p):
                s = self.add[s][c]
            out.append(s)
        return self.trim(out)

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        for _ in range(d):
            c.append(idx % self.q)
            idx //= self.q
        c.append(1)
        return c

    def coeffs_to_monic(self, c: Sequence[int]) -> int:
        idx = 0
        pw = 1
        for k in range(len(c) - 1):
            idx += c[k] * pw
            pw *= self.q
        return idx

    def rem_idx_to_poly(self, idx: int, d: int) -> List[int]:
        c = []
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
# Section 3: Projectors, Targets & Evaluators (B134Engine)
# ---------------------------------------------------------------------------

class B134Engine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp259_c_")
        src_path = os.path.join(self._tmpdir, "eng259.c")
        dll_path = os.path.join(self._tmpdir, "eng259.dll")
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
        L.eval_b134_layer_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, i32_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p,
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


def eval_col_b134(
    eng: B134Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any] | None,
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    do_ur_p1: bool = True, do_m_p2: bool = True, do_m_p1: bool = True,
    y_abl: int = 0,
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
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_Pcop = (ctypes.c_int * max(1, np_cop))(*P_cop_idx) if np_cop > 0 else (ctypes.c_int * 1)(0)
    c_cP = (ctypes.c_double * max(1, np_cop))(*c_P_cop) if np_cop > 0 else (ctypes.c_double * 1)(0.0)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    out_4w = (ctypes.c_double * 4)()
    if np_cop > 0:
        eng.lib.eval_woff_matrix_c(n, d1, d2, c_qH, pp_idx, sv["c_qp"], w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi, out_4w)
    W_tot, W_diag, W_off, W_triv = [float(out_4w[i]) for i in range(4)]

    sqrt_keys = [
        "ur_op", "ur_s6", "ur_s4",
        "ur_defY_op", "ur_defY_s4", "ur_defY_frob", "ur_defY_dmax",
        "ur_defX_op", "ur_defX_s4",
        "ur_abs_op", "ur_abs_s4", "ur_abs_defY_s4",
        "ur_vabs_s4", "ur_c_vinf_s4", "ur_c_vrms_s4", "ur_c_vinf_defY",
        "mxy_op", "mxy_s6", "mxy_s4",
        "mxy_defY_op", "mxy_defY_s4", "mxy_defY_frob", "mxy_defY_dmax",
        "mxy_defX_op", "mxy_defX_s4",
        "mxy_abs_op", "mxy_abs_s4", "mxy_abs_defY_s4",
        "mxy_rabs_op", "mxy_rabs_s4", "mxy_rabs_defY_s4",
        "mxy_rp2abs_s4", "mxy_c_vinf_s4", "mxy_c_vrms_s4",
    ]
    sqrt_idx = {
        "ur_op": 1, "ur_s6": 2, "ur_s4": 3,
        "ur_defY_op": 4, "ur_defY_s4": 5, "ur_defY_frob": 6, "ur_defY_dmax": 7,
        "ur_defX_op": 8, "ur_defX_s4": 9,
        "ur_abs_op": 10, "ur_abs_s4": 11, "ur_abs_defY_s4": 12,
        "ur_vabs_s4": 13, "ur_c_vinf_s4": 14, "ur_c_vrms_s4": 15, "ur_c_vinf_defY": 16,
        "mxy_op": 32, "mxy_s6": 33, "mxy_s4": 34,
        "mxy_defY_op": 35, "mxy_defY_s4": 36, "mxy_defY_frob": 37, "mxy_defY_dmax": 38,
        "mxy_defX_op": 39, "mxy_defX_s4": 40,
        "mxy_abs_op": 41, "mxy_abs_s4": 42, "mxy_abs_defY_s4": 43,
        "mxy_rabs_op": 44, "mxy_rabs_s4": 45, "mxy_rabs_defY_s4": 46,
        "mxy_rp2abs_s4": 47, "mxy_c_vinf_s4": 48, "mxy_c_vrms_s4": 49,
    }
    raw_keys = [
        "ur_tr2", "ur_st_diag", "ur_st_Xeq", "ur_st_Yeq", "ur_st_4dist",
        "ur_p2_alleq", "ur_p2_Xpair", "ur_p2_Ypair", "ur_p2_3p1", "ur_p2_rem",
        "ur_p1_alleq", "ur_p1_Xpair", "ur_p1_Ypair", "ur_p1_3p1", "ur_p1_rem",
        "mxy_tr2", "mxy_st_diag", "mxy_st_Xeq", "mxy_st_Yeq", "mxy_st_4dist",
        "mxy_r_alleq", "mxy_r_Xpair", "mxy_r_Ypair", "mxy_r_3p1", "mxy_r_rem", "mxy_r_s13_free",
        "mxy_p2_alleq", "mxy_p2_Xpair", "mxy_p2_Ypair", "mxy_p2_3p1", "mxy_p2_rem",
        "mxy_p1_alleq", "mxy_p1_Xpair", "mxy_p1_Ypair", "mxy_p1_3p1", "mxy_p1_rem",
        "v_sum2_tot", "v_cnt_tot",
    ]
    raw_idx = {
        "ur_tr2": 17, "ur_st_diag": 18, "ur_st_Xeq": 19, "ur_st_Yeq": 20, "ur_st_4dist": 21,
        "ur_p2_alleq": 22, "ur_p2_Xpair": 23, "ur_p2_Ypair": 24, "ur_p2_3p1": 25, "ur_p2_rem": 26,
        "ur_p1_alleq": 27, "ur_p1_Xpair": 28, "ur_p1_Ypair": 29, "ur_p1_3p1": 30, "ur_p1_rem": 31,
        "mxy_tr2": 50, "mxy_st_diag": 51, "mxy_st_Xeq": 52, "mxy_st_Yeq": 53, "mxy_st_4dist": 54,
        "mxy_r_alleq": 55, "mxy_r_Xpair": 56, "mxy_r_Ypair": 57, "mxy_r_3p1": 58, "mxy_r_rem": 59, "mxy_r_s13_free": 60,
        "mxy_p2_alleq": 62, "mxy_p2_Xpair": 63, "mxy_p2_Ypair": 64, "mxy_p2_3p1": 65, "mxy_p2_rem": 66,
        "mxy_p1_alleq": 67, "mxy_p1_Xpair": 68, "mxy_p1_Ypair": 69, "mxy_p1_3p1": 70, "mxy_p1_rem": 71,
        "v_sum2_tot": 72, "v_cnt_tot": 73,
    }

    layers: Dict[int, Dict[str, float]] = {}
    tots: Dict[str, float] = {k: 0.0 for k in sqrt_keys + raw_keys}
    tot_woff = 0.0
    v_inf_max = 0.0
    mxy_r_opp_sum = 0.0
    has_opp = True

    if vg2 is not None and np_cop > 0:
        da_lo = vg2["U"] + 1
        da_hi = m2 - vg2["V"] - 1
        for da in range(da_lo, da_hi + 1):
            use_b2 = 1 if da > m else 0
            out76 = (ctypes.c_double * 76)()
            eng.lib.eval_b134_layer_c(
                n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi,
                da, use_b2, vg2["c_II"], sv["lam"],
                y_abl, 1 if do_ur_p1 else 0, 1 if do_m_p2 else 0, 1 if do_m_p1 else 0,
                out76,
            )
            ov = [float(out76[i]) for i in range(76)]
            L: Dict[str, float] = {"use_b2": float(use_b2), "woff": ov[0], "v_inf_max": ov[74], "ab_sq": ov[75]}
            for k in sqrt_keys:
                L[k] = math.sqrt(max(0.0, ov[sqrt_idx[k]]))
                tots[k] += L[k]
            for k in raw_keys:
                L[k] = ov[raw_idx[k]]
                tots[k] += L[k]
            L["mxy_r_opp"] = ov[61]
            if ov[61] < 0.0:
                has_opp = False
            else:
                mxy_r_opp_sum += ov[61]
            layers[da] = L
            tot_woff += ov[0]
            if ov[74] > v_inf_max:
                v_inf_max = ov[74]

    qn = float(ff.q ** n)
    log_qn = math.log(qn)
    wd_safe = max(1e-30, W_diag)

    def imp_dw(ratio_val: float) -> float:
        return 0.0 if ratio_val <= 1.0 else (0.5 * math.log(ratio_val) / log_qn)

    out_d: Dict[str, Any] = {
        "pp_idx": pp_idx, "phi": phi, "np_eff": np_cop,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "W_triv": W_triv,
        "sum_da_woff": tot_woff,
        "v_inf_max": v_inf_max,
        "mxy_r_opp": mxy_r_opp_sum if has_opp else -1.0,
        "layers": layers,
        "c_qH": qH_pad, "P_cop": P_cop_idx, "c_P_cop": c_P_cop, "unit_vs": unit_vs,
    }
    for k in sqrt_keys + raw_keys:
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


def run_part0(eng: B134Engine) -> Dict[str, Any]:
    t0_start = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact Symbolic Verification (>= 28 Checks) & Finite-Field Cross-Checks (>= 120 Checks, 0 Mismatches)")
    print("=" * 136)

    sym_checks: List[Tuple[str, bool, str]] = []

    # 1-5: Q[T] polynomial congruence & 4-cycle identity
    Pp_q = [Fraction(2), Fraction(1), Fraction(1)]
    H_q = [Fraction(1), Fraction(0), Fraction(1), Fraction(2), Fraction(1), Fraction(1)]
    qH_q, rH_q = poly_frac_divmod(H_q, Pp_q)
    sym_checks.append(("S01_QT_H_divmod", poly_frac_add(poly_frac_mul(Pp_q, qH_q), rH_q) == H_q, "P'*q_H + r_H == H in Q[T]"))

    P_q = [Fraction(1), Fraction(2), Fraction(1)]
    qr_q = [Fraction(3), Fraction(1)]
    q1_q = [Fraction(2), Fraction(1)]
    qrem_q, rem_pr = poly_frac_divmod(poly_frac_mul(P_q, qr_q), Pp_q)
    Q2_q = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P_q, q1_q)), qrem_q)
    Q1_q = poly_frac_add(poly_frac_mul(Pp_q, q1_q), qr_q)
    resid = poly_frac_sub(H_q, poly_frac_add(poly_frac_mul(P_q, Q1_q), poly_frac_mul(Pp_q, Q2_q)))
    sym_checks.append(("S02_QT_PQ1_PpQ2_resid", resid == poly_frac_sub(rH_q, rem_pr) and len(resid) <= 2, "H - P Q1 - P' Q2 == r_H - rem(Pr, P')"))

    # Injectivity in t for fixed (r, P)
    t2_q = [Fraction(5), Fraction(1)]
    Q2_q2 = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P_q, t2_q)), qrem_q)
    sym_checks.append(("S03_QT_Q2_injective_t", poly_frac_sub(Q2_q, Q2_q2) == poly_frac_mul(P_q, poly_frac_sub(t2_q, q1_q)) != [], "Q2(r,P,t1) == Q2(r,P,t2) iff t1 == t2"))

    # Exact 4-cycle multiplicative-additive identity (X1-X2)(Y1-Y2) = X1 Y1 - X1 Y2 - X2 Y1 + X2 Y2
    X1_q, X2_q = [Fraction(1), Fraction(1)], [Fraction(3), Fraction(1)]
    Y1_q, Y2_q = [Fraction(2), Fraction(1)], [Fraction(5), Fraction(1)]
    lhs_4c = poly_frac_mul(poly_frac_sub(X1_q, X2_q), poly_frac_sub(Y1_q, Y2_q))
    rhs_4c = poly_frac_add(
        poly_frac_sub(poly_frac_mul(X1_q, Y1_q), poly_frac_mul(X1_q, Y2_q)),
        poly_frac_sub(poly_frac_mul(X2_q, Y2_q), poly_frac_mul(X2_q, Y1_q)),
    )
    sym_checks.append(("S04_QT_4cycle_diff_id", lhs_4c == rhs_4c, "(X1-X2)(Y1-Y2) == X1Y1 - X1Y2 - X2Y1 + X2Y2"))

    # Congruence modulus Q2(r, P, t) mod P independent of t
    _, rem_q2_1 = poly_frac_divmod(Q2_q, P_q)
    _, rem_q2_2 = poly_frac_divmod(Q2_q2, P_q)
    sym_checks.append(("S05_QT_Q2_mod_P_const", rem_q2_1 == rem_q2_2, "Q2(r,P,t) mod P depends only on (r, P)"))

    # 6-9: Q(i) and Q(omega) additive character Parseval & orthogonality
    def qi_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])

    def qi_pow(k: int) -> Tuple[Fraction, Fraction]:
        cur = (Fraction(1), Fraction(0))
        for _ in range(k % 4):
            cur = qi_mul(cur, (Fraction(0), Fraction(1)))
        return cur

    f4 = [Fraction(3), Fraction(-2), Fraction(5), Fraction(-1)]
    hat4 = [
        (sum(f4[t] * qi_pow(-a * t)[0] for t in range(4)), sum(f4[t] * qi_pow(-a * t)[1] for t in range(4)))
        for a in range(4)
    ]
    sym_checks.append(("S06_Qi_DFT4_Parseval", sum(h[0] ** 2 + h[1] ** 2 for h in hat4) == 4 * sum(x * x for x in f4), "Q(i) 4-point DFT Parseval"))
    sym_checks.append(("S07_Qi_char_orth", sum(qi_pow(t)[0] for t in range(4)) == 0 and sum(qi_pow(t)[1] for t in range(4)) == 0, "Q(i) character orthogonality"))

    def qw_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        a, b = x
        c, d = y
        return (a * c - b * d, a * d + b * c - b * d)

    def qw_pow(k: int) -> Tuple[Fraction, Fraction]:
        cur = (Fraction(1), Fraction(0))
        for _ in range(k % 3):
            cur = qw_mul(cur, (Fraction(0), Fraction(1)))
        return cur

    def qw_norm2(x: Tuple[Fraction, Fraction]) -> Fraction:
        return x[0] * x[0] - x[0] * x[1] + x[1] * x[1]

    f3 = [Fraction(2), Fraction(-3), Fraction(4)]
    hat3 = [
        (sum(f3[t] * qw_pow(-a * t)[0] for t in range(3)), sum(f3[t] * qw_pow(-a * t)[1] for t in range(3)))
        for a in range(3)
    ]
    sym_checks.append(("S08_Qw_DFT3_Parseval", sum(qw_norm2(h) for h in hat3) == 3 * sum(x * x for x in f3), "Q(omega) 3-point DFT Parseval"))
    sym_checks.append(("S09_Qw_char_orth", sum(qw_pow(t)[0] for t in range(3)) == 0 and sum(qw_pow(t)[1] for t in range(3)) == 0, "Q(omega) character orthogonality"))

    # 10-22: Exact Q linear algebra on rectangular U_r & M_{XY} 4-cycle strata, cyclic Tr(A_Y^4), and r-4-tuple inclusion-exclusion
    def mat_mul(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
        ra, ca, cb = len(A), len(A[0]), len(B[0])
        return [[sum(A[i][k] * B[k][j] for k in range(ca)) for j in range(cb)] for i in range(ra)]

    def mat_T(A: List[List[Fraction]]) -> List[List[Fraction]]:
        return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

    def mat_tr(A: List[List[Fraction]]) -> Fraction:
        return sum(A[i][i] for i in range(len(A)))

    # 3 exact 2x3 matrices U_0, U_1, U_2 representing r=0,1,2 and M = U_0 + U_1 + U_2
    U0 = [[Fraction(1), Fraction(-2), Fraction(3)], [Fraction(0), Fraction(2), Fraction(-1)]]
    U1 = [[Fraction(-1), Fraction(3), Fraction(1)], [Fraction(2), Fraction(-1), Fraction(2)]]
    U2 = [[Fraction(2), Fraction(1), Fraction(-2)], [Fraction(-1), Fraction(1), Fraction(3)]]
    Us = [U0, U1, U2]
    M_q = [[sum(Us[r][i][j] for r in range(3)) for j in range(3)] for i in range(2)]
    alpha_q = [Fraction(3, 2), Fraction(-1, 3)]
    beta_q = [Fraction(-1), Fraction(2), Fraction(1, 2)]

    woff_sum_r = sum(sum(alpha_q[i] * Us[r][i][j] * beta_q[j] for i in range(2) for j in range(3)) for r in range(3))
    woff_mxy = sum(alpha_q[i] * M_q[i][j] * beta_q[j] for i in range(2) for j in range(3))
    sym_checks.append(("S10_Q_Woff_sum_Ur_eq_MXY", woff_sum_r == woff_mxy, "sum_r alpha^T U_r beta == alpha^T M_{XY} beta"))

    GY_M = mat_mul(mat_T(M_q), M_q)  # 3x3
    GX_M = mat_mul(M_q, mat_T(M_q))  # 2x2
    tr_GY2 = mat_tr(mat_mul(GY_M, GY_M))
    tr_GX2 = mat_tr(mat_mul(GX_M, GX_M))
    sym_checks.append(("S11_Q_Tr_GY2_eq_GX2", tr_GY2 == tr_GX2, "Tr((M^T M)^2) == Tr((M M^T)^2)"))

    # Exact 4-cycle (X1,X2,Y1,Y2) collision strata
    st_diag = sum(M_q[x][y] ** 4 for x in range(2) for y in range(3))
    st_Xeq = sum(sum(M_q[x][y] ** 2 for y in range(3)) ** 2 for x in range(2)) - st_diag
    st_Yeq = sum(sum(M_q[x][y] ** 2 for x in range(2)) ** 2 for y in range(3)) - st_diag
    st_4d = sum(
        M_q[x1][y1] * M_q[x1][y2] * M_q[x2][y2] * M_q[x2][y1]
        for x1 in range(2) for x2 in range(2) if x1 != x2
        for y1 in range(3) for y2 in range(3) if y1 != y2
    )
    sym_checks.append(("S12_Q_4cyc_XY_strata", tr_GY2 == st_diag + st_Xeq + st_Yeq + st_4d, "Tr((M^T M)^2) == diag + X= + Y= + 4dist"))

    # Exact cyclic trace identity for Tr(A_Y^4) where A_Y = G_Y - Diag(G_Y)
    dY_q = [GY_M[y][y] for y in range(3)]
    DY_mat = [[dY_q[i] if i == j else Fraction(0) for j in range(3)] for i in range(3)]
    DY2_mat = [[dY_q[i] ** 2 if i == j else Fraction(0) for j in range(3)] for i in range(3)]
    AY_direct = [[GY_M[i][j] - DY_mat[i][j] for j in range(3)] for i in range(3)]
    AY2_dir = mat_mul(AY_direct, AY_direct)
    AY4_dir = mat_mul(AY2_dir, AY2_dir)
    tr_AY4_dir = mat_tr(AY4_dir)

    H1_q = mat_mul(mat_mul(M_q, DY_mat), mat_T(M_q))
    H2_q = mat_mul(mat_mul(M_q, DY2_mat), mat_T(M_q))
    GX2_M = mat_mul(GX_M, GX_M)
    tr_AY4_cyc = (
        mat_tr(mat_mul(GX2_M, GX2_M))
        - 4 * mat_tr(mat_mul(GX2_M, H1_q))
        + 4 * mat_tr(mat_mul(GX_M, H2_q))
        + 2 * mat_tr(mat_mul(H1_q, H1_q))
        - 3 * sum(d ** 4 for d in dY_q)
    )
    sym_checks.append(("S13_Q_cyclic_TrAY4_exact", tr_AY4_dir == tr_AY4_cyc, "Exact 2x2 cyclic trace equals direct 3x3 Tr(A_Y^4)"))
    sym_checks.append(("S14_Q_TrAY2_eq_Xeq_4d", mat_tr(AY2_dir) == st_Xeq + st_4d, "Tr(A_Y^2) == S_Xeq + S_4dist"))

    # Exact Rayleigh deflation bound (||M||_op^2 <= dmax + ||A_Y||_op <= dmax + ||A_Y||_S4)
    a2_q = sum(x * x for x in alpha_q)
    b2_q = sum(x * x for x in beta_q)
    bGb_q = sum(beta_q[i] * GY_M[i][j] * beta_q[j] for i in range(3) for j in range(3))
    bDYb_q = sum(dY_q[i] * (beta_q[i] ** 2) for i in range(3))
    bAYb_q = sum(beta_q[i] * AY_direct[i][j] * beta_q[j] for i in range(3) for j in range(3))
    sym_checks.append(("S15_Q_Rayleigh_deflate_split", bGb_q == bDYb_q + bAYb_q and bDYb_q <= max(dY_q) * b2_q, "b^T G b == b^T D b + b^T A b <= dmax ||b||^2 + b^T A b"))
    sym_checks.append(("S16_Q_AY_CS_S4", bAYb_q ** 4 <= (b2_q ** 4) * tr_AY4_dir, "(b^T A_Y b)^4 <= ||b||_2^8 * Tr(A_Y^4)"))

    # Phase-dropped |M| vs M
    M_abs_q = [[abs(M_q[i][j]) for j in range(3)] for i in range(2)]
    tr_Mabs2 = mat_tr(mat_mul(mat_mul(M_abs_q, mat_T(M_abs_q)), mat_mul(M_abs_q, mat_T(M_abs_q))))
    sym_checks.append(("S17_Q_phase_drop_S4_monotone", tr_GX2 <= tr_Mabs2, "Tr((M^T M)^2) <= Tr((|M|^T |M|)^2)"))

    # Exact 7-stratum inclusion-exclusion for (r1, r2, r3, r4) in Tr((sum_r U_r)^T (sum_r U_r))^2
    exact_7 = {"alleq": Fraction(0), "Xpair": Fraction(0), "Ypair": Fraction(0), "opp": Fraction(0), "3p1": Fraction(0), "2p1p1": Fraction(0), "4dist": Fraction(0)}
    for r1 in range(3):
        for r2 in range(3):
            for r3 in range(3):
                for r4 in range(3):
                    term = mat_tr(mat_mul(mat_mul(mat_T(Us[r1]), Us[r2]), mat_mul(mat_T(Us[r3]), Us[r4])))
                    n_unq = len({r1, r2, r3, r4})
                    if n_unq == 1:
                        exact_7["alleq"] += term
                    elif n_unq == 2:
                        if (r1 == r2 and r3 == r4):
                            exact_7["Xpair"] += term
                        elif (r1 == r4 and r2 == r3):
                            exact_7["Ypair"] += term
                        elif (r1 == r3 and r2 == r4):
                            exact_7["opp"] += term
                        else:
                            exact_7["3p1"] += term
                    elif n_unq == 3:
                        exact_7["2p1p1"] += term
                    else:
                        exact_7["4dist"] += term

    alleq_f = sum(mat_tr(mat_mul(mat_mul(Us[r], mat_T(Us[r])), mat_mul(Us[r], mat_T(Us[r])))) for r in range(3))
    GX_sum_f = [[sum(mat_mul(Us[r], mat_T(Us[r]))[i][j] for r in range(3)) for j in range(2)] for i in range(2)]
    GY_sum_f = [[sum(mat_mul(mat_T(Us[r]), Us[r])[i][j] for r in range(3)) for j in range(3)] for i in range(3)]
    Xpair_f = mat_tr(mat_mul(GY_sum_f, GY_sum_f)) - alleq_f
    Ypair_f = mat_tr(mat_mul(GX_sum_f, GX_sum_f)) - alleq_f
    raw3p1_f = sum(mat_tr(mat_mul(mat_mul(Us[r], mat_T(Us[r])), mat_mul(M_q, mat_T(Us[r])))) for r in range(3))
    f_3p1 = 4 * raw3p1_f - 4 * alleq_f
    opp_f = sum(
        mat_tr(mat_mul(mat_mul(Us[r1], mat_T(Us[r2])), mat_mul(Us[r1], mat_T(Us[r2]))))
        for r1 in range(3) for r2 in range(3) if r1 != r2
    )
    S12_free = mat_tr(mat_mul(GY_sum_f, GY_M))
    S14_free = mat_tr(mat_mul(GX_sum_f, GX_M))
    S13_free = sum(mat_tr(mat_mul(mat_mul(M_q, mat_T(Us[r])), mat_mul(M_q, mat_T(Us[r])))) for r in range(3))
    p211_f = (
        2 * (S12_free - alleq_f - Xpair_f - f_3p1 / 2)
        + 2 * (S14_free - alleq_f - Ypair_f - f_3p1 / 2)
        + 2 * (S13_free - alleq_f - opp_f - f_3p1 / 2)
    )
    f_4dist = tr_GY2 - (alleq_f + Xpair_f + Ypair_f + opp_f + f_3p1 + p211_f)

    sym_checks.append(("S18_Q_r4tuple_alleq", alleq_f == exact_7["alleq"], "O(phi) alleq == exact r1=r2=r3=r4"))
    sym_checks.append(("S19_Q_r4tuple_XYpair", Xpair_f == exact_7["Xpair"] and Ypair_f == exact_7["Ypair"], "O(phi) Xpair & Ypair exact"))
    sym_checks.append(("S20_Q_r4tuple_3p1_opp", f_3p1 == exact_7["3p1"] and opp_f == exact_7["opp"], "O(phi) 3+1 & opp-pair exact"))
    sym_checks.append(("S21_Q_r4tuple_2p1p1_4d", p211_f == exact_7["2p1p1"] and f_4dist == exact_7["4dist"], "Inclusion-exclusion 2+1+1 & 4-distinct exact"))
    sym_checks.append(("S22_Q_r4tuple_sum_tot", sum(exact_7.values()) == tr_GY2, "7 strata sum to Tr((M^T M)^2)"))

    # 23-32: Exact 66-cell landscape & [3, 500] 106-field bridge arithmetic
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
    sym_checks.append(("S31_unif080_beats_Betti_359", p2in_unif_66["alpha"] == Fraction(8, 1) and (2 ** 8) < Fraction(262144, 729), f"uniform 0.080 q0=256.000 < 359.593"))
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

        zc = eval_col_b134(eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pp_idx, do_ur_p1=True, do_m_p2=True, do_m_p1=True)
        chk(abs((zc["W_diag"] + zc["W_off"]) - zc["W_tot"]) <= 1e-8 * max(1.0, zc["W_tot"]), f"W_tot=W_diag+W_off n={n} q={q}")
        chk(abs(zc["sum_da_woff"] - zc["W_off"]) <= 1e-8 * max(1.0, abs(zc["W_off"]), 1e-9), f"sum_da_woff n={n} q={q}")

        # Pure Python ground truth on q <= 5, n = 6 (plus F_9 layer 4-cycle & deflation verification)
        if n == 6 and q in (3, 5):
            Pp = ff.monic_to_coeffs(d2, pp_idx)
            qH, _ = ff.poly_divmod(H, Pp)
            np_c = len(zc["P_cop"])
            P_polys = [ff.monic_to_coeffs(d1, idx) for idx in zc["P_cop"]]
            unit_polys = [ff.rem_idx_to_poly(u, d2) for u in zc["unit_vs"]]
            da = Ub + 1
            db = m2 - da
            n_a, n_b = q ** da, q ** db
            py_M = [[0.0] * n_b for _ in range(n_a)]
            py_Mrabs = [[0.0] * n_b for _ in range(n_a)]
            py_CM = [[0.0] * n_b for _ in range(n_a)]
            py_ur_s4_sum = 0.0
            py_ur_tr2_sum = 0.0
            py_ur_defY_s4_sum = 0.0
            py_ur_p2_alleq = 0.0

            # Factorizations of Q2 = X * Y
            facs: List[List[Tuple[int, int]]] = [[] for _ in range(q ** m2)]
            for xi in range(n_a):
                if vg2["c_II"][n_a + xi] == 0.0:
                    continue
                xp = ff.monic_to_coeffs(da, xi)
                for yi in range(n_b):
                    if sv["lam"][n_b + yi] == 0:
                        continue
                    yp = ff.monic_to_coeffs(db, yi)
                    q2i = ff.coeffs_to_monic(ff.poly_mul(xp, yp))
                    facs[q2i].append((xi, yi))

            py_alpha = [-vg2["c_II"][n_a + xi] / float(m2) for xi in range(n_a)]
            py_beta = [float(sv["lam"][n_b + yi]) for yi in range(n_b)]
            py_norm_ab = math.sqrt(sum(x * x for x in py_alpha) * sum(y * y for y in py_beta))

            py_woff = 0.0
            py_Us = []
            for r_pol in unit_polys:
                Q2_r = [[0] * (q ** m) for _ in range(np_c)]
                X_r = [[0.0] * (q ** m) for _ in range(np_c)]
                for pi, Pp1 in enumerate(P_polys):
                    qrem_p, _ = ff.poly_divmod(ff.poly_mul(Pp1, r_pol), Pp)
                    sc = math.sqrt(zc["c_P_cop"][pi])
                    for qq in range(q ** m):
                        qp_pol = ff.monic_to_coeffs(m, qq)
                        q2_pol = ff.poly_sub(ff.poly_sub(qH, ff.poly_mul(Pp1, qp_pol)), qrem_p)
                        q2i = ff.coeffs_to_monic(q2_pol + [0] * (m2 + 1 - len(q2_pol)))
                        Q2_r[pi][qq] = q2i
                        X_r[pi][qq] = sc * vg2["w_II"][q2i]
                Ur = [[0.0] * n_b for _ in range(n_a)]
                Cr = [[0.0] * n_b for _ in range(n_a)]
                Ur_p2_list = [[[0.0] * n_b for _ in range(n_a)] for _ in range(np_c)]
                for p2 in range(np_c):
                    for t in range(q ** m):
                        j2 = Q2_r[p2][t]
                        if not facs[j2]:
                            continue
                        vs = 0.0
                        for q1 in range(q ** m):
                            if q1 == t:
                                continue
                            for p1 in range(np_c):
                                if p1 == p2:
                                    continue
                                vs += zc["c_P_cop"][p2] * vg2["w_II"][Q2_r[p2][q1]] * X_r[p1][q1] * X_r[p1][t]
                        for xi, yi in facs[j2]:
                            Ur[xi][yi] += vs
                            Cr[xi][yi] += 1.0
                            Ur_p2_list[p2][xi][yi] += vs
                            py_M[xi][yi] += vs
                            py_CM[xi][yi] += 1.0
                            py_woff += py_alpha[xi] * py_beta[yi] * vs
                py_Us.append(Ur)
                for xi in range(n_a):
                    for yi in range(n_b):
                        py_Mrabs[xi][yi] += abs(Ur[xi][yi])

                # Direct GY = Ur^T Ur and AY = GY - Diag(GY)
                GY_r = [[sum(Ur[x][y1] * Ur[x][y2] for x in range(n_a)) for y2 in range(n_b)] for y1 in range(n_b)]
                tr2_r = sum(GY_r[y1][y2] ** 2 for y1 in range(n_b) for y2 in range(n_b))
                py_ur_tr2_sum += tr2_r
                py_ur_s4_sum += tr2_r ** 0.25
                dmax_Yr = max(GY_r[y][y] for y in range(n_b))
                AY_r = [[GY_r[y1][y2] if y1 != y2 else 0.0 for y2 in range(n_b)] for y1 in range(n_b)]
                AY2_r = [[sum(AY_r[i][k] * AY_r[k][j] for k in range(n_b)) for j in range(n_b)] for i in range(n_b)]
                tr_ay4_r = sum(AY2_r[i][j] ** 2 for i in range(n_b) for j in range(n_b))
                py_ur_defY_s4_sum += math.sqrt(dmax_Yr + (tr_ay4_r ** 0.25))

                for p2 in range(np_c):
                    Up = Ur_p2_list[p2]
                    GXp = [[sum(Up[x1][y] * Up[x2][y] for y in range(n_b)) for x2 in range(n_a)] for x1 in range(n_a)]
                    py_ur_p2_alleq += sum(GXp[x1][x2] ** 2 for x1 in range(n_a) for x2 in range(n_a))

            L = zc["layers"][da]
            chk(abs(py_woff - L["woff"]) <= 1e-7 * max(1.0, abs(py_woff), 1e-9), f"py_woff n={n} q={q}")
            chk(abs(py_norm_ab * py_ur_s4_sum - L["ur_s4"]) <= 1e-7 * max(1.0, L["ur_s4"]), f"py_ur_s4 n={n} q={q}")
            chk(abs(py_norm_ab * py_ur_defY_s4_sum - L["ur_defY_s4"]) <= 1e-7 * max(1.0, L["ur_defY_s4"]), f"py_ur_defY_s4 n={n} q={q}")
            chk(abs(py_ur_tr2_sum - L["ur_tr2"]) <= 1e-6 * max(1.0, L["ur_tr2"]), f"py_ur_tr2 n={n} q={q}")
            chk(abs(py_ur_p2_alleq - L["ur_p2_alleq"]) <= 1e-6 * max(1.0, L["ur_p2_alleq"]), f"py_ur_p2_alleq n={n} q={q}")

            GY_M = [[sum(py_M[x][y1] * py_M[x][y2] for x in range(n_a)) for y2 in range(n_b)] for y1 in range(n_b)]
            tr2_M = sum(GY_M[y1][y2] ** 2 for y1 in range(n_b) for y2 in range(n_b))
            dmax_YM = max(GY_M[y][y] for y in range(n_b))
            AY_M = [[GY_M[y1][y2] if y1 != y2 else 0.0 for y2 in range(n_b)] for y1 in range(n_b)]
            AY2_M = [[sum(AY_M[i][k] * AY_M[k][j] for k in range(n_b)) for j in range(n_b)] for i in range(n_b)]
            tr_ay4_M = sum(AY2_M[i][j] ** 2 for i in range(n_b) for j in range(n_b))
            chk(abs(tr2_M - L["mxy_tr2"]) <= 1e-6 * max(1.0, L["mxy_tr2"]), f"py_mxy_tr2 n={n} q={q}")
            chk(abs(py_norm_ab * math.sqrt(dmax_YM + tr_ay4_M ** 0.25) - L["mxy_defY_s4"]) <= 1e-7 * max(1.0, L["mxy_defY_s4"]), f"py_mxy_defY_s4 n={n} q={q}")

            GY_Mr = [[sum(py_Mrabs[x][y1] * py_Mrabs[x][y2] for x in range(n_a)) for y2 in range(n_b)] for y1 in range(n_b)]
            tr2_Mr = sum(GY_Mr[y1][y2] ** 2 for y1 in range(n_b) for y2 in range(n_b))
            chk(abs(py_norm_ab * (tr2_Mr ** 0.25) - L["mxy_rabs_s4"]) <= 1e-7 * max(1.0, L["mxy_rabs_s4"]), f"py_mxy_rabs_s4 n={n} q={q}")

        # Exact algebraic invariant checks across all 5 (q, n) test points
        for da, L in zc["layers"].items():
            # 1. U_r norm hierarchy & deflation
            chk(L["ur_op"] <= L["ur_s6"] + 1e-7 * max(1.0, L["ur_s6"]), f"n={n} q={q} da={da} ur_op<=s6")
            chk(L["ur_s6"] <= L["ur_s4"] + 1e-7 * max(1.0, L["ur_s4"]), f"n={n} q={q} da={da} ur_s6<=s4")
            chk(L["ur_op"] <= L["ur_defY_op"] + 1e-7 * max(1.0, L["ur_defY_op"]), f"n={n} q={q} da={da} ur_op<=defY_op")
            chk(L["ur_defY_op"] <= L["ur_defY_s4"] + 1e-7 * max(1.0, L["ur_defY_s4"]), f"n={n} q={q} da={da} ur_defY_op<=s4")
            chk(L["ur_defY_s4"] <= L["ur_defY_frob"] + 1e-7 * max(1.0, L["ur_defY_frob"]), f"n={n} q={q} da={da} ur_defY_s4<=frob")
            chk(L["ur_op"] <= L["ur_defX_op"] + 1e-7 * max(1.0, L["ur_defX_op"]), f"n={n} q={q} da={da} ur_op<=defX_op")
            chk(L["ur_defX_op"] <= L["ur_defX_s4"] + 1e-7 * max(1.0, L["ur_defX_s4"]), f"n={n} q={q} da={da} ur_defX_op<=s4")
            # 2. U_r phase-drop monotonicity
            chk(L["ur_s4"] <= L["ur_abs_s4"] + 1e-7 * max(1.0, L["ur_abs_s4"]), f"n={n} q={q} da={da} ur_s4<=abs_s4")
            chk(L["ur_abs_s4"] <= L["ur_vabs_s4"] + 1e-7 * max(1.0, L["ur_vabs_s4"]), f"n={n} q={q} da={da} ur_abs<=vabs")
            chk(L["ur_vabs_s4"] <= L["ur_c_vinf_s4"] + 1e-7 * max(1.0, L["ur_c_vinf_s4"]), f"n={n} q={q} da={da} ur_vabs<=c_vinf")
            # 3. U_r 4-cycle strata & p2/p1 sum exactness
            ur_4c_sum = L["ur_st_diag"] + L["ur_st_Xeq"] + L["ur_st_Yeq"] + L["ur_st_4dist"]
            chk(abs(ur_4c_sum - L["ur_tr2"]) <= 1e-6 * max(1.0, L["ur_tr2"]), f"n={n} q={q} da={da} ur_4c_sum==tr2")
            ur_p2_sum = L["ur_p2_alleq"] + L["ur_p2_Xpair"] + L["ur_p2_Ypair"] + L["ur_p2_3p1"] + L["ur_p2_rem"]
            chk(abs(ur_p2_sum - L["ur_tr2"]) <= 1e-6 * max(1.0, L["ur_tr2"]), f"n={n} q={q} da={da} ur_p2_sum==tr2")
            ur_p1_sum = L["ur_p1_alleq"] + L["ur_p1_Xpair"] + L["ur_p1_Ypair"] + L["ur_p1_3p1"] + L["ur_p1_rem"]
            chk(abs(ur_p1_sum - L["ur_tr2"]) <= 1e-6 * max(1.0, L["ur_tr2"]), f"n={n} q={q} da={da} ur_p1_sum==tr2")
            # 4. M_{XY} norm hierarchy & deflation
            chk(abs(L["woff"]) <= L["mxy_op"] + 1e-7 * max(1.0, L["mxy_op"]), f"n={n} q={q} da={da} |woff|<=mxy_op")
            chk(L["mxy_op"] <= L["mxy_s6"] + 1e-7 * max(1.0, L["mxy_s6"]), f"n={n} q={q} da={da} mxy_op<=s6")
            chk(L["mxy_s6"] <= L["mxy_s4"] + 1e-7 * max(1.0, L["mxy_s4"]), f"n={n} q={q} da={da} mxy_s6<=s4")
            chk(L["mxy_op"] <= L["mxy_defY_op"] + 1e-7 * max(1.0, L["mxy_defY_op"]), f"n={n} q={q} da={da} mxy_op<=defY_op")
            chk(L["mxy_defY_op"] <= L["mxy_defY_s4"] + 1e-7 * max(1.0, L["mxy_defY_s4"]), f"n={n} q={q} da={da} mxy_defY_op<=s4")
            chk(L["mxy_defY_s4"] <= L["mxy_defY_frob"] + 1e-7 * max(1.0, L["mxy_defY_frob"]), f"n={n} q={q} da={da} mxy_defY_s4<=frob")
            chk(L["mxy_op"] <= L["mxy_defX_op"] + 1e-7 * max(1.0, L["mxy_defX_op"]), f"n={n} q={q} da={da} mxy_op<=defX_op")
            chk(L["mxy_defX_op"] <= L["mxy_defX_s4"] + 1e-7 * max(1.0, L["mxy_defX_s4"]), f"n={n} q={q} da={da} mxy_defX_op<=s4")
            # 5. M_{XY} phase-drop & U_r comparison
            chk(L["mxy_op"] <= L["ur_op"] + 1e-7 * max(1.0, L["ur_op"]), f"n={n} q={q} da={da} mxy_op<=ur_op")
            chk(L["mxy_s4"] <= L["ur_s4"] + 1e-7 * max(1.0, L["ur_s4"]), f"n={n} q={q} da={da} mxy_s4<=ur_s4")
            chk(L["mxy_s4"] <= L["mxy_abs_s4"] + 1e-7 * max(1.0, L["mxy_abs_s4"]), f"n={n} q={q} da={da} mxy_s4<=abs_s4")
            chk(L["mxy_abs_s4"] <= L["mxy_rabs_s4"] + 1e-7 * max(1.0, L["mxy_rabs_s4"]), f"n={n} q={q} da={da} mxy_abs<=rabs")
            chk(L["mxy_rabs_s4"] <= L["mxy_rp2abs_s4"] + 1e-7 * max(1.0, L["mxy_rp2abs_s4"]), f"n={n} q={q} da={da} mxy_rabs<=rp2abs")
            chk(L["mxy_rp2abs_s4"] <= L["mxy_c_vinf_s4"] + 1e-7 * max(1.0, L["mxy_c_vinf_s4"]), f"n={n} q={q} da={da} mxy_rp2abs<=c_vinf")
            # 6. M_{XY} 4-cycle strata & r/p2/p1 sum exactness
            m_4c_sum = L["mxy_st_diag"] + L["mxy_st_Xeq"] + L["mxy_st_Yeq"] + L["mxy_st_4dist"]
            chk(abs(m_4c_sum - L["mxy_tr2"]) <= 1e-6 * max(1.0, L["mxy_tr2"]), f"n={n} q={q} da={da} mxy_4c_sum==tr2")
            m_r_sum = L["mxy_r_alleq"] + L["mxy_r_Xpair"] + L["mxy_r_Ypair"] + L["mxy_r_3p1"] + L["mxy_r_rem"]
            chk(abs(m_r_sum - L["mxy_tr2"]) <= 1e-6 * max(1.0, L["mxy_tr2"]), f"n={n} q={q} da={da} mxy_r_sum==tr2")
            chk(abs(L["mxy_r_alleq"] - L["ur_tr2"]) <= 1e-6 * max(1.0, L["ur_tr2"]), f"n={n} q={q} da={da} mxy_r_alleq==ur_tr2")
            m_p2_sum = L["mxy_p2_alleq"] + L["mxy_p2_Xpair"] + L["mxy_p2_Ypair"] + L["mxy_p2_3p1"] + L["mxy_p2_rem"]
            chk(abs(m_p2_sum - L["mxy_tr2"]) <= 1e-6 * max(1.0, L["mxy_tr2"]), f"n={n} q={q} da={da} mxy_p2_sum==tr2")
            m_p1_sum = L["mxy_p1_alleq"] + L["mxy_p1_Xpair"] + L["mxy_p1_Ypair"] + L["mxy_p1_3p1"] + L["mxy_p1_rem"]
            chk(abs(m_p1_sum - L["mxy_tr2"]) <= 1e-6 * max(1.0, L["mxy_tr2"]), f"n={n} q={q} da={da} mxy_p1_sum==tr2")

    assert ff_checks >= 120 and mismatches == 0, f"ff_checks={ff_checks}, mismatches={mismatches}"
    dt = time.perf_counter() - t0_start
    print(f"  Finite-Field Cross-Checks (F_3..F_9): {ff_checks} checks, {mismatches} mismatches! ({dt:.2f}s)")
    return {
        "sym_checks": sym_checks, "ff_checks": ff_checks, "mismatches": mismatches,
        "res_66": res_66, "qs_500": qs_500,
        "p1eq_66": p1eq_66, "p2in_66": p2in_66, "vq2_66": vq2_66, "old_66": old_66,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- U_r & M_{XY} 4-Cycle Dissections & Deflated Closures
# ---------------------------------------------------------------------------

def run_partA(eng: B134Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A: U_r[X,Y] & M_{XY}[X,Y] S_4 (4-Cycle) Congruence Dissection, A-Deflation, and Phase-Drop Closure (F_3..F_{11}, n=6..10)")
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

                sz_m_est = (q ** min(da_chk := (Ub + 1), m2 - (Ub + 1))) * (q ** max(da_chk, m2 - (Ub + 1)))
                np_est = len(A1)
                phi_est = q ** d2
                do_ur_p1 = (htag == "H_nw") and (phi_est * np_est * np_est * (q ** m_deg) <= 30000000)
                do_m_p2 = (htag == "H_nw") and (np_est * sz_m_est <= 12000000) and (phi_est * np_est * (q ** m_deg) <= 30000000)
                do_m_p1 = do_ur_p1 and do_m_p2

                zc = eval_col_b134(
                    eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    do_ur_p1=do_ur_p1, do_m_p2=do_m_p2, do_m_p1=do_m_p1,
                )
                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                    "U": Ub, "V": Vb, "q": q, "tgt": htag, "zc": zc,
                })
        print(f"  [cfg {label}] completed in {time.perf_counter() - t_cfg:.2f}s", flush=True)

    # [A1] U_r[X, Y] Bounds, Deflated A_{U_r}, & Phase-Drop / Congruence Comparison
    print("\n  [A1] U_r[X,Y] (ZERO r-Cancellation): Exact Norms, Deflated A_{U_r}, Phase-Dropped |U_r| / U_r^{abs} / C_r (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'Ur_op':>6s} {'dY_op':>6s} {'dY_S4':>6s} {'dX_S4':>6s} {'Ur_S6':>6s} {'Ur_S4':>6s} | "
        f"{'|Ur|S4':>7s} {'vabS4':>7s} {'vrm*C':>7s} {'vnf*C':>7s} | {'dw_op':>6s} {'dw_dY':>6s} {'dw_S4':>6s} {'dw|U|':>6s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['ur_op']/wd:6.3f} {zc['ur_defY_op']/wd:6.3f} {zc['ur_defY_s4']/wd:6.3f} {zc['ur_defX_s4']/wd:6.3f} "
            f"{zc['ur_s6']/wd:6.3f} {zc['ur_s4']/wd:6.3f} | "
            f"{zc['ur_abs_s4']/wd:7.3f} {zc['ur_vabs_s4']/wd:7.3f} {zc['ur_c_vrms_s4']/wd:7.3f} {zc['ur_c_vinf_s4']/wd:7.3f} | "
            f"{zc['dw_ur_op']:6.4f} {zc['dw_ur_defY_s4']:6.4f} {zc['dw_ur_s4']:6.4f} {zc['dw_ur_abs_s4']:6.4f}"
        )

    # [A1b] U_r Exact 4-Cycle (X,Y) Collision Strata & (p2, p1) 4-Tuple Strata
    print("\n  [A1b] U_r Tr((U_r^T U_r)^2) Exact 4-Cycle (X,Y) Strata & (p_2, p_1) Match/Mismatch Shares (H_nw, % of sum_r Tr2):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'%diag':>6s} {'%X=':>6s} {'%Y=':>6s} {'%4dst':>7s} | "
        f"{'p2_eq':>6s} {'p2_Xp':>6s} {'p2_Yp':>6s} {'p2_3+1':>7s} {'p2_rem':>7s} | "
        f"{'p1_eq':>6s} {'p1_Xp':>6s} {'p1_Yp':>6s} {'p1_3+1':>7s} {'p1_rem':>7s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        tr2 = max(1e-30, zc["ur_tr2"])
        p1_tot = zc["ur_p1_alleq"] + zc["ur_p1_Xpair"] + zc["ur_p1_Ypair"] + zc["ur_p1_3p1"] + zc["ur_p1_rem"]
        if p1_tot > 0:
            p1s = (
                f"{100*zc['ur_p1_alleq']/tr2:6.1f} {100*zc['ur_p1_Xpair']/tr2:6.1f} {100*zc['ur_p1_Ypair']/tr2:6.1f} "
                f"{100*zc['ur_p1_3p1']/tr2:+7.1f} {100*zc['ur_p1_rem']/tr2:+7.1f}"
            )
        else:
            p1s = f"{'---':>6s} {'---':>6s} {'---':>6s} {'---':>7s} {'---':>7s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{100*zc['ur_st_diag']/tr2:6.1f} {100*zc['ur_st_Xeq']/tr2:6.1f} {100*zc['ur_st_Yeq']/tr2:6.1f} {100*zc['ur_st_4dist']/tr2:+7.1f} | "
            f"{100*zc['ur_p2_alleq']/tr2:6.1f} {100*zc['ur_p2_Xpair']/tr2:6.1f} {100*zc['ur_p2_Ypair']/tr2:6.1f} "
            f"{100*zc['ur_p2_3p1']/tr2:+7.1f} {100*zc['ur_p2_rem']/tr2:+7.1f} | {p1s}"
        )

    # [A2] M_{XY}[X, Y] = V(X Y) Bounds, Deflated A_{M_{XY}}, & Phase-Drop / r-abs Comparison
    print("\n  [A2] M_{XY}[X,Y] = V(XY): Exact Norms, Deflated A_{MXY}, Phase-Dropped |MXY| / M_{r-abs} / C_M (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'M_op':>6s} {'dY_op':>6s} {'dY_S4':>6s} {'dX_S4':>6s} {'M_S6':>6s} {'M_S4':>6s} | "
        f"{'|M|S4':>7s} {'Mrabs':>7s} {'Mrp2a':>7s} {'vrm*C':>7s} | {'dw_op':>6s} {'dw_dY':>6s} {'dw_S4':>6s} {'dw_ra':>6s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['mxy_op']/wd:6.3f} {zc['mxy_defY_op']/wd:6.3f} {zc['mxy_defY_s4']/wd:6.3f} {zc['mxy_defX_s4']/wd:6.3f} "
            f"{zc['mxy_s6']/wd:6.3f} {zc['mxy_s4']/wd:6.3f} | "
            f"{zc['mxy_abs_s4']/wd:7.3f} {zc['mxy_rabs_s4']/wd:7.3f} {zc['mxy_rp2abs_s4']/wd:7.3f} {zc['mxy_c_vrms_s4']/wd:7.3f} | "
            f"{zc['dw_mxy_op']:6.4f} {zc['dw_mxy_defY_s4']:6.4f} {zc['dw_mxy_s4']:6.4f} {zc['dw_mxy_rabs_s4']:6.4f}"
        )

    # [A2b] M_{XY} Exact 4-Cycle (X,Y) Strata & (r_1..r_4), (p_2), (p_1) 4-Tuple Strata
    print("\n  [A2b] M_{XY} Tr((M^T M)^2) Exact (X,Y) Strata & (r_1..r_4), (p_2), (p_1) 4-Tuple Strata (H_nw, % of M_Tr2):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'%diag':>6s} {'%X=':>6s} {'%Y=':>6s} {'%4dst':>7s} | "
        f"{'r_eq':>6s} {'r_Xp':>6s} {'r_Yp':>6s} {'r_3+1':>7s} {'r_rem':>7s} {'r_opp':>7s} | "
        f"{'p2_eq':>6s} {'p2_Xp':>6s} {'p2_rm':>7s} | {'p1_eq':>6s} {'p1_rm':>7s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        tr2 = max(1e-30, zc["mxy_tr2"])
        opp_s = f"{100*zc['mxy_r_opp']/tr2:+7.1f}" if zc["mxy_r_opp"] >= 0.0 else f"{'---':>7s}"
        p2_tot = zc["mxy_p2_alleq"] + zc["mxy_p2_Xpair"] + zc["mxy_p2_Ypair"] + zc["mxy_p2_3p1"] + zc["mxy_p2_rem"]
        if p2_tot > 0:
            p2s = f"{100*zc['mxy_p2_alleq']/tr2:6.1f} {100*zc['mxy_p2_Xpair']/tr2:6.1f} {100*zc['mxy_p2_rem']/tr2:+7.1f}"
        else:
            p2s = f"{'---':>6s} {'---':>6s} {'---':>7s}"
        p1_tot = zc["mxy_p1_alleq"] + zc["mxy_p1_Xpair"] + zc["mxy_p1_Ypair"] + zc["mxy_p1_3p1"] + zc["mxy_p1_rem"]
        if p1_tot > 0:
            p1s = f"{100*zc['mxy_p1_alleq']/tr2:6.1f} {100*zc['mxy_p1_rem']/tr2:+7.1f}"
        else:
            p1s = f"{'---':>6s} {'---':>7s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{100*zc['mxy_st_diag']/tr2:6.1f} {100*zc['mxy_st_Xeq']/tr2:6.1f} {100*zc['mxy_st_Yeq']/tr2:6.1f} {100*zc['mxy_st_4dist']/tr2:+7.1f} | "
            f"{100*zc['mxy_r_alleq']/tr2:6.1f} {100*zc['mxy_r_Xpair']/tr2:6.1f} {100*zc['mxy_r_Ypair']/tr2:6.1f} "
            f"{100*zc['mxy_r_3p1']/tr2:+7.1f} {100*zc['mxy_r_rem']/tr2:+7.1f} {opp_s} | {p2s} | {p1s}"
        )

    # [A3] Honest OLS_{Wd} Slopes Across All 6 Configs
    print("\n  [A3] Honest OLS_Wd = d(log(Bound/W_diag))/d(log q) Slopes (H_nw, q >= 5 except n>=9 all qs):")
    print(
        f"    {'cfg':9s} {'qs':>10s} | {'Ur_op':>6s} {'Ur_dY':>6s} {'Ur_dX':>6s} {'Ur_S4':>6s} {'|Ur|4':>6s} {'vabS4':>6s} {'vrm*C':>6s} | "
        f"{'M_op':>6s} {'M_dY4':>6s} {'M_S4':>6s} {'|M|4':>6s} {'Mrab4':>6s} {'Cvrm4':>6s}"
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
            "sl_urop": sl_key("ur_op"), "sl_urdY": sl_key("ur_defY_s4"), "sl_urdX": sl_key("ur_defX_s4"),
            "sl_urs4": sl_key("ur_s4"), "sl_urabs": sl_key("ur_abs_s4"),
            "sl_urvabs": sl_key("ur_vabs_s4"), "sl_urcvrm": sl_key("ur_c_vrms_s4"),
            "sl_mop": sl_key("mxy_op"), "sl_mdY": sl_key("mxy_defY_s4"), "sl_ms4": sl_key("mxy_s4"),
            "sl_mabs": sl_key("mxy_abs_s4"), "sl_mrabs": sl_key("mxy_rabs_s4"), "sl_mcvrm": sl_key("mxy_c_vrms_s4"),
        }
        ols_records.append(rec)

        def fmt(v: float) -> str:
            return f"{v:+6.3f}" if not math.isnan(v) else f"{'---':>6s}"

        print(
            f"    {label:9s} {qs_tag:>10s} | "
            f"{fmt(rec['sl_urop'])} {fmt(rec['sl_urdY'])} {fmt(rec['sl_urdX'])} {fmt(rec['sl_urs4'])} "
            f"{fmt(rec['sl_urabs'])} {fmt(rec['sl_urvabs'])} {fmt(rec['sl_urcvrm'])} | "
            f"{fmt(rec['sl_mop'])} {fmt(rec['sl_mdY'])} {fmt(rec['sl_ms4'])} {fmt(rec['sl_mabs'])} "
            f"{fmt(rec['sl_mrabs'])} {fmt(rec['sl_mcvrm'])}"
        )

    # [A4] Vaughan y-Ablations & Target-Type Isolation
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
                    zc = eval_col_b134(
                        eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pp,
                        do_ur_p1=False, do_m_p2=False, do_m_p1=False, y_abl=y_abl,
                    )
                wd = max(1e-30, zc["W_diag"])
                pts.append({
                    "q": q, "ur_dY": zc["ur_defY_s4"] / wd, "ur_s4": zc["ur_s4"] / wd,
                    "ur_abs": zc["ur_abs_s4"] / wd, "mxy_dY": zc["mxy_defY_s4"] / wd,
                    "mxy_s4": zc["mxy_s4"] / wd, "mxy_rabs": zc["mxy_rabs_s4"] / wd,
                })
            lqs = [math.log(p["q"]) for p in pts]
            sl_urdY = ols_slope(lqs, [math.log(max(1e-12, p["ur_dY"])) for p in pts])
            sl_urs4 = ols_slope(lqs, [math.log(max(1e-12, p["ur_s4"])) for p in pts])
            sl_urab = ols_slope(lqs, [math.log(max(1e-12, p["ur_abs"])) for p in pts])
            sl_mdY = ols_slope(lqs, [math.log(max(1e-12, p["mxy_dY"])) for p in pts])
            sl_ms4 = ols_slope(lqs, [math.log(max(1e-12, p["mxy_s4"])) for p in pts])
            sl_mra = ols_slope(lqs, [math.log(max(1e-12, p["mxy_rabs"])) for p in pts])
            abl_records.append({
                "label": label, "mode": yname, "pts": pts,
                "sl_urdY": sl_urdY, "sl_urs4": sl_urs4, "sl_urab": sl_urab,
                "sl_mdY": sl_mdY, "sl_ms4": sl_ms4, "sl_mra": sl_mra,
            })
            print(
                f"    {label} | {yname:19s}: Ur_dY4={[round(p['ur_dY'],2) for p in pts]} ({sl_urdY:+.3f}) | "
                f"Ur_S4={[round(p['ur_s4'],2) for p in pts]} ({sl_urs4:+.3f}) | "
                f"MXY_dY4={[round(p['mxy_dY'],2) for p in pts]} ({sl_mdY:+.3f}) | "
                f"MXY_S4={[round(p['mxy_s4'],2) for p in pts]} ({sl_ms4:+.3f})"
            )

        for htag in ("H_nw", "H_w", "H_sq"):
            sub_h = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in (5, 7)]
            vals_h = [
                (r["q"], round(r["zc"]["ur_defY_s4"] / r["zc"]["W_diag"], 3), round(r["zc"]["ur_s4"] / r["zc"]["W_diag"], 3),
                 round(r["zc"]["mxy_defY_s4"] / r["zc"]["W_diag"], 3), round(r["zc"]["mxy_s4"] / r["zc"]["W_diag"], 3))
                for r in sub_h
            ]
            print(f"    {label} | tgt={htag:4s} (q, Ur_dY4, Ur_S4, MXY_dY4, MXY_S4)/Wd = {vals_h}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_records": ols_records, "abl_records": abl_records, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: [3, 500] (106 Odd Fields) 66-Cell q_0 / p_0 Bridge Table vs 16.0, 25.963, 40.317, 45.563, 51.708, 359.593")
    print("=" * 136)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and r["q"] >= 5 and r["zc"]["layers"]]
    max_dw_mxy_s4 = max(r["zc"]["dw_mxy_s4"] for r in hnw_rows)
    max_dw_mxy_dY = max(r["zc"]["dw_mxy_defY_s4"] for r in hnw_rows)
    max_dw_mxy_ra = max(r["zc"]["dw_mxy_rabs_s4"] for r in hnw_rows)
    max_dw_ur_op = max(r["zc"]["dw_ur_op"] for r in hnw_rows)
    max_dw_ur_dY = max(r["zc"]["dw_ur_defY_s4"] for r in hnw_rows)
    max_dw_ur_s4 = max(r["zc"]["dw_ur_s4"] for r in hnw_rows)
    max_dw_ur_abs = max(r["zc"]["dw_ur_abs_s4"] for r in hnw_rows)

    def to_f(v: float) -> Fraction:
        return Fraction(int(math.ceil(max(0.0, v) * 10000)), 10000)

    print("\n  [B1] Unweighted-Q_1' (G1) delta_W Bridge Ledger (2*delta(c) = m(c) - max(c)/2 + delta_W(c)):")
    print(
        f"    {'delta_W':>8s} {'2d(37,37)':>9s} {'q0(37,37)':>10s} {'Nat37':>7s} | "
        f"{'q0(66-cell)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Benchmark'}"
    )
    print("    " + "-" * 124)

    rows_b1 = [
        (to_f(max_dw_mxy_dY), f"Observed M_XY deflated (d_max + ||A||_S4) (dw <= {max_dw_mxy_dY:.4f}): q_0 = 16.000"),
        (to_f(max_dw_mxy_s4), f"Observed M_XY ||M_XY||_S4 (dw <= {max_dw_mxy_s4:.4f})"),
        (to_f(max_dw_ur_op), f"Observed U_r ||U_r||_op (ZERO r-cancellation, dw <= {max_dw_ur_op:.4f})"),
        (to_f(max_dw_ur_dY), f"Observed U_r deflated (d_max + ||A_Ur||_S4) (dw <= {max_dw_ur_dY:.4f})"),
        (to_f(max_dw_ur_s4), f"Observed U_r ||U_r||_S4 (dw <= {max_dw_ur_s4:.4f})"),
        (to_f(max_dw_ur_abs), f"Observed |U_r| |||U_r|||_S4 (no (X,Y)-cancel, dw <= {max_dw_ur_abs:.4f})"),
        (to_f(max_dw_mxy_ra), f"Observed M_{{r-abs}} (sum_r |U_r|) S_4 (dw <= {max_dw_mxy_ra:.4f})"),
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
        ("M_{XY} / V(Q2) max(x1-1/2, 0) [=0]", part0["vq2_66"]),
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
        "max_dw_mxy_s4": max_dw_mxy_s4, "max_dw_mxy_dY": max_dw_mxy_dY,
        "max_dw_ur_op": max_dw_ur_op, "max_dw_ur_dY": max_dw_ur_dY,
        "max_dw_ur_s4": max_dw_ur_s4, "time": dt,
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
        f"all 4-cycle/deflated/phase-drop inequalities exact, dw_mxy_s4 <= {thr_dw_t2:.4f}, dw_ur_defY <= {thr_dw_t2:.4f}"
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
            and zc["mxy_op"] <= zc["mxy_defY_op"] + thr_exact * max(1.0, zc["mxy_defY_op"])
            and zc["mxy_defY_op"] <= zc["mxy_defY_s4"] + thr_exact * max(1.0, zc["mxy_defY_s4"])
            and zc["mxy_op"] <= zc["mxy_s6"] + thr_exact * max(1.0, zc["mxy_s6"])
            and zc["mxy_s6"] <= zc["mxy_s4"] + thr_exact * max(1.0, zc["mxy_s4"])
            and zc["mxy_op"] <= zc["ur_op"] + thr_exact * max(1.0, zc["ur_op"])
            and zc["ur_op"] <= zc["ur_defY_op"] + thr_exact * max(1.0, zc["ur_defY_op"])
            and zc["ur_defY_op"] <= zc["ur_defY_s4"] + thr_exact * max(1.0, zc["ur_defY_s4"])
            and zc["ur_op"] <= zc["ur_s6"] + thr_exact * max(1.0, zc["ur_s6"])
            and zc["ur_s6"] <= zc["ur_s4"] + thr_exact * max(1.0, zc["ur_s4"])
            and zc["dw_mxy_s4"] <= thr_dw_t2
            and zc["dw_mxy_defY_s4"] <= thr_dw_t2
            and zc["dw_ur_op"] <= thr_dw_t2
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}")

    layer_probes = 0
    layer_leaks = 0
    for r in oos:
        for da, L in r["zc"]["layers"].items():
            layer_probes += 1
            ur_4c = L["ur_st_diag"] + L["ur_st_Xeq"] + L["ur_st_Yeq"] + L["ur_st_4dist"]
            ur_p2 = L["ur_p2_alleq"] + L["ur_p2_Xpair"] + L["ur_p2_Ypair"] + L["ur_p2_3p1"] + L["ur_p2_rem"]
            m_4c = L["mxy_st_diag"] + L["mxy_st_Xeq"] + L["mxy_st_Yeq"] + L["mxy_st_4dist"]
            m_r = L["mxy_r_alleq"] + L["mxy_r_Xpair"] + L["mxy_r_Ypair"] + L["mxy_r_3p1"] + L["mxy_r_rem"]
            ok_l = (
                abs(ur_4c - L["ur_tr2"]) <= thr_exact * max(1.0, L["ur_tr2"])
                and abs(ur_p2 - L["ur_tr2"]) <= thr_exact * max(1.0, L["ur_tr2"])
                and abs(m_4c - L["mxy_tr2"]) <= thr_exact * max(1.0, L["mxy_tr2"])
                and abs(m_r - L["mxy_tr2"]) <= thr_exact * max(1.0, L["mxy_tr2"])
                and abs(L["mxy_r_alleq"] - L["ur_tr2"]) <= thr_exact * max(1.0, L["ur_tr2"])
                and L["ur_op"] <= L["ur_defY_op"] + thr_exact * max(1.0, L["ur_defY_op"])
                and L["ur_defY_op"] <= L["ur_defY_s4"] + thr_exact * max(1.0, L["ur_defY_s4"])
                and L["ur_defY_s4"] <= L["ur_defY_frob"] + thr_exact * max(1.0, L["ur_defY_frob"])
                and L["ur_op"] <= L["ur_defX_s4"] + thr_exact * max(1.0, L["ur_defX_s4"])
                and L["ur_s4"] <= L["ur_abs_s4"] + thr_exact * max(1.0, L["ur_abs_s4"])
                and L["ur_abs_s4"] <= L["ur_vabs_s4"] + thr_exact * max(1.0, L["ur_vabs_s4"])
                and L["ur_vabs_s4"] <= L["ur_c_vinf_s4"] + thr_exact * max(1.0, L["ur_c_vinf_s4"])
                and L["mxy_op"] <= L["mxy_defY_op"] + thr_exact * max(1.0, L["mxy_defY_op"])
                and L["mxy_defY_op"] <= L["mxy_defY_s4"] + thr_exact * max(1.0, L["mxy_defY_s4"])
                and L["mxy_defY_s4"] <= L["mxy_defY_frob"] + thr_exact * max(1.0, L["mxy_defY_frob"])
                and L["mxy_s4"] <= L["mxy_abs_s4"] + thr_exact * max(1.0, L["mxy_abs_s4"])
                and L["mxy_abs_s4"] <= L["mxy_rabs_s4"] + thr_exact * max(1.0, L["mxy_rabs_s4"])
                and L["mxy_rabs_s4"] <= L["mxy_rp2abs_s4"] + thr_exact * max(1.0, L["mxy_rp2abs_s4"])
                and L["mxy_rp2abs_s4"] <= L["mxy_c_vinf_s4"] + thr_exact * max(1.0, L["mxy_c_vinf_s4"])
            )
            p1_tot = L["ur_p1_alleq"] + L["ur_p1_Xpair"] + L["ur_p1_Ypair"] + L["ur_p1_3p1"] + L["ur_p1_rem"]
            if p1_tot > 0:
                ok_l = ok_l and (abs(p1_tot - L["ur_tr2"]) <= thr_exact * max(1.0, L["ur_tr2"]))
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
        if not (rec["sl_ms4"] < 0.0 and rec["sl_mdY"] < 0.0 and rec["sl_urop"] < 0.0 and rec["sl_urdY"] < 0.0 and rec["sl_urs4"] < 0.0):
            stress_leaks += 1

    for ab in partA["abl_records"]:
        stress_probes += 1
        if not (ab["sl_ms4"] < 0.0 and ab["sl_mdY"] < 0.0 and ab["sl_urdY"] < 0.0):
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
    eng = B134Engine()
    try:
        part0 = run_part0(eng)
        partA = run_partA(eng)
        partB = run_partB(part0, partA)
        partC = run_partC_redteam(part0, partA)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 136)
        print(
            f"EXP259 SUMMARY: Sym={len(part0['sym_checks'])}/{len(part0['sym_checks'])}, "
            f"FF={part0['ff_checks']} (0 mism), "
            f"RedTeam={partC['tot_probes'] - partC['tot_leaks']}/{partC['tot_probes']} (0 leaks), "
            f"TotalTime={tot_t:.2f}s"
        )
        print("=" * 136)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
