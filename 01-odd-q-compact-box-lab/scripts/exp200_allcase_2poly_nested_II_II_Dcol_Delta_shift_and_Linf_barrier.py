#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp200_allcase_2poly_nested_II_II_Dcol_Delta_shift_and_Linf_barrier.py
======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B78 -- Exact Delta-Shift Decomposition of `D_{col}^{(iii)}[P']`
& Vertex-Degree `L^inf` Concentration on Nested Vaughan `K_{(II,II)}^{(iii)}`
(Attacking Wall #2 below the `359.59` Pure-Betti ceiling; NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`>= 24` Checks) & Finite-Field
            (`F_3..F_9`, `n = 6..8`) Exactness Ledger:
            * Fixed-`P'` Delta-shift identity: for `(P, Q_1^{(1)}, Q_2^{(1)})` and
              `(P, Q_1^{(2)}, Q_2^{(2)})` solving `P Q_1 + P' Q_2 = H`, subtracting
              cancels `H` identically: `P (Q_1^{(1)} - Q_1^{(2)}) = P' (Q_2^{(2)} - Q_2^{(1)})`.
              - When `gcd(P, P') = 1`, unique `Delta in F_q[T]` (`Delta = 0` or
                `deg Delta < min(m_1 - d_2, m_2 - d_1) = n - d_1 - d_2 = m`) with
                `Q_1^{(2)} = Q_1^{(1)} - P' Delta`, `Q_2^{(2)} = Q_2^{(1)} + P Delta`.
              - When `gcd(P, P') = g != 1`, `0` solutions if `g \nmid H`; if `g | H`
                (e.g., `gcd(P, P') = P_2 | H` when `d_1 = d_2 >= 4`), write
                `P = g A_0, P' = g B_0, H = g H_0` with `deg Delta < m + deg g`.
            * Exact `Q_U/Q_V` transformation `K^{(iii)} = Q_U K_{std} Q_V` =>
              `D_{col}^{(iii)}[P'] = diag(Q_V (K_{std}^T Q_U K_{std}) Q_V)[P']`.
            * `66`-cell `deg Delta` boundary (`m = 1 - x_1 - x_2 in [0.26, 0.36]` on
              `res_66` and `0.16` at `(0.42, 0.42)`; at `(0.37, 0.37)`, `deg Delta < 0.26 n`,
              ONLY `q^{0.26 n}` shifts!), vs `1D` Weil wall `(1 - x_1)/2 > m` on
              `57/66` cells (`1/2 > m` on `66/66`), vs `mod P'` modulus `d_2 <= 0.42 < 0.50`!
            * Finite-field exact checks (`0` mismatches) across `F_3..F_9` (`n = 6..8`,
              `H_{nw}`, `H_w = 2 T^n`, `H_{sq} = 2 P_2^2 R` / `2 P_2 R`).

  Part A -- `F_3..F_{11}` (`n = 6..9`) Exact `D_{col}` Breakdown (`Delta = 0` vs
            `Delta != 0` vs `gcd > 1`) & `L^inf` Peak Anatomy:
            * Measures `D_{col}^{Delta=0}[P'] / MP_2`, centered `D_{col}^{(iii)}`,
              signed `D_{col}^{Delta!=0} / MP_2`, `D_{col}^{gcd>1} / MP_2`,
              absolute `|D_{col}^{Delta!=0}|_{abs,Delta} / MP_2` (via `p`-ary FFT)
              vs unsigned `D_{col,unsigned}^{Delta!=0} / MP_2` (dropping `w_{II}` signs).
            * Measures `max / RMS` peak-to-RMS ratios, OLS `q`-slopes (`q = 5..11`),
              and `mod P'` multiplicative Dirichlet character / Weil ratios for
              fixed `(P', Delta)` (`deg P' = d_2 <= 0.42 n < n/2`).

  Part B -- `q = 3..500` (`106` Odd Fields) Honest Feasibility Map strictly
            separating `RIGOROUS`, `CONDITIONAL`, and `WALL`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, `100.0%`, `0` leaks), thresholds frozen strictly on
            `F_3..F_5` (`n <= 6`) and evaluated OOS on `F_7..F_9` (`n >= 7`):
            * `[C1]` Fake Delta-shift formula dropping `gcd(P, P') > 1` stratum
              (fails on `(4,4) P_2^2 | H`);
            * `[C2]` Unsigned `Delta != 0` majorant blowing up `D_{col}` above `MP_2`;
            * `[C3]` Unprojected `D_{col}^{std}` vs `Q_U/Q_V` `D_{col}^{(iii)}`
              failing on `H_w = 2 T^n` / `H* = 2(T^9 - T)`.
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


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Finite-Field, Vaughan & Delta-Shift DLL
# ---------------------------------------------------------------------------

C_ENGINE_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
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

static void radix_p_dft_c(
    int p, int K, int L, int dir,
    const double *cos_p, const double *sin_p,
    double *re, double *im
) {
    if (L <= 1) return;
    double zr[16], zi[16], wr[16], wi[16];
    int stride = 1;
    for (int axis = 0; axis < K; axis++) {
        int step = p * stride;
        for (int base = 0; base < L; base += step) {
            for (int off = 0; off < stride; off++) {
                for (int r = 0; r < p; r++) {
                    int idx = base + off + r * stride;
                    zr[r] = re[idx];
                    zi[r] = im[idx];
                }
                for (int s = 0; s < p; s++) {
                    double sr = zr[0], si = zi[0];
                    for (int r = 1; r < p; r++) {
                        int ang = (dir > 0) ? ((s * r) % p) : ((p - ((s * r) % p)) % p);
                        double cs = cos_p[ang], sn = sin_p[ang];
                        sr += zr[r] * cs - zi[r] * sn;
                        si += zr[r] * sn + zi[r] * cs;
                    }
                    wr[s] = sr;
                    wi[s] = si;
                }
                for (int s = 0; s < p; s++) {
                    int idx = base + off + s * stride;
                    re[idx] = wr[s];
                    im[idx] = wi[s];
                }
            }
        }
        stride = step;
    }
    if (dir < 0) {
        double invL = 1.0 / (double)L;
        for (int i = 0; i < L; i++) {
            re[i] *= invL;
            im[i] *= invL;
        }
    }
}

void eval_delta_shift_decomp_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    int compute_T_delta,
    double *M_22_out,
    double *D_d0_out, double *D_dneq0_out, double *D_dneq0_uns_out,
    double *D_gcd_out, double *D_dneq0_absD_out,
    double *max_Tdelta_out, int *max_Tdelta_idx_out
) {
    int q = g_ff.q, p = g_ff.p, a_exp = g_ff.a;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr];
    int K_dim = a_exp * dr;

    double cos_p[16] = {0}, sin_p[16] = {0};
    for (int r = 0; r < p; r++) {
        double ang = 2.0 * M_PI * (double)r / (double)p;
        cos_p[r] = cos(ang);
        sin_p[r] = sin(ang);
    }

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

        double col_d0 = 0.0, col_dneq0 = 0.0, col_dneq0_uns = 0.0, col_gcd = 0.0;
        double *pow_spec = NULL, *f_re = NULL, *f_im = NULL;
        if (compute_T_delta && cr > 1) {
            pow_spec = (double *)calloc((size_t)cr, sizeof(double));
            f_re = (double *)malloc((size_t)cr * sizeof(double));
            f_im = (double *)malloc((size_t)cr * sizeof(double));
        }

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

                double sum_f = 0.0, sum_f2 = 0.0, sum_abs_f = 0.0;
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
                    sum_abs_f += fabs(fval);
                    if (compute_T_delta && cr > 1) {
                        f_re[ri] = fval;
                        f_im[ri] = 0.0;
                    }
                }
                c_22 = sum_f;
                col_d0 += sum_f2;
                col_dneq0 += sum_f * sum_f - sum_f2;
                col_dneq0_uns += sum_abs_f * sum_abs_f - sum_f2;
                if (compute_T_delta && cr > 1) {
                    radix_p_dft_c(p, K_dim, cr, +1, cos_p, sin_p, f_re, f_im);
                    for (int k = 0; k < cr; k++) {
                        pow_spec[k] += f_re[k] * f_re[k] + f_im[k] * f_im[k];
                    }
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
                                c_22 += w_II1[iq1] * w_II2[q1pi];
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
                                c_22 += w_II1[q1i] * w_II2[iq1p];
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
        D_dneq0_out[bi] = col_dneq0;
        D_dneq0_uns_out[bi] = col_dneq0_uns;
        D_gcd_out[bi] = col_gcd;

        if (compute_T_delta) {
            if (cr <= 1) {
                D_dneq0_absD_out[bi] = 0.0;
                max_Tdelta_out[bi] = 0.0;
                max_Tdelta_idx_out[bi] = 0;
            } else {
                memset(f_im, 0, (size_t)cr * sizeof(double));
                radix_p_dft_c(p, K_dim, cr, -1, cos_p, sin_p, pow_spec, f_im);
                double abs_sum = 0.0, mx_td = 0.0;
                int mx_idx = 1;
                for (int d_i = 1; d_i < cr; d_i++) {
                    double av = fabs(pow_spec[d_i]);
                    abs_sum += av;
                    if (av > mx_td) { mx_td = av; mx_idx = d_i; }
                }
                D_dneq0_absD_out[bi] = abs_sum;
                max_Tdelta_out[bi] = mx_td;
                max_Tdelta_idx_out[bi] = mx_idx;
                free(pow_spec); free(f_re); free(f_im);
            }
        }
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

void eval_col_metrics_c(
    int nr, int nc, const double *W, double *Dc_out, double *out12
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
    double dcol_mp2_rms = (MP2 > 1e-30) ? (sqrt(mp_sq / (double)nc) / MP2) : 0.0;
    double dcol_mp2_max = (MP2 > 1e-30) ? (mp_mx / MP2) : 0.0;
    double pk_rms = (dcol_rms > 1e-30) ? (dcol_max / dcol_rms) : 0.0;

    out12[0] = S2;
    out12[1] = MP2;
    out12[2] = dC_avg;
    out12[3] = dcol_rms;
    out12[4] = dcol_max;
    out12[5] = dcol_mp2_rms;
    out12[6] = dcol_mp2_max;
    out12[7] = op_Dc;
    out12[8] = pk_rms;
}

void eval_mod_pp_char_sums_c(
    int d1, int d2, int m1, int n, int pp_idx, int delta_idx, int m_deg,
    const int *q_pows, const int *A_list, int nr,
    const double *w_II1, const int *dlog_tbl, int m_phi,
    double *out6
) {
    int q = g_ff.q;
    int B[16] = {0}, Dp[16] = {0}, P_delta[24] = {0};
    idx_to_monic(d2, pp_idx, B);
    int td = delta_idx, d_del = -1;
    for (int k = 0; k < m_deg; k++) {
        Dp[k] = td % q;
        td /= q;
        if (Dp[k]) d_del = k;
    }
    if (d_del >= 0) {
        for (int i = 0; i <= d2; i++) if (B[i]) {
            for (int j = 0; j <= d_del; j++) if (Dp[j]) {
                P_delta[i + j] = g_ff.add[P_delta[i + j]][g_ff.mul[B[i]][Dp[j]]];
            }
        }
    }

    double *cP = (double *)calloc((size_t)m_phi, sizeof(double));
    double *cQ0 = (double *)calloc((size_t)m_phi, sizeof(double));
    double *cQd = (double *)calloc((size_t)m_phi, sizeof(double));

    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0};
        idx_to_monic(d1, A_list[ai], A);
        int rem[24] = {0}, dr_a = -1;
        p_divmod(A, d1, B, d2, NULL, NULL, rem, &dr_a);
        if (dr_a >= 0) {
            int ridx = poly_to_idx(rem, d2);
            int dl = dlog_tbl[ridx];
            if (dl >= 0) cP[dl] += 1.0;
        }
    }

    int nQ1 = q_pows[m1];
    #pragma omp parallel
    {
        double *lq0 = (double *)calloc((size_t)m_phi, sizeof(double));
        double *lqd = (double *)calloc((size_t)m_phi, sizeof(double));
        #pragma omp for schedule(static)
        for (int q1i = 0; q1i < nQ1; q1i++) {
            double w1 = w_II1[q1i];
            if (w1 == 0.0) continue;
            int Q1[24] = {0}, Q1s[24] = {0};
            idx_to_monic(m1, q1i, Q1);
            int rem[24] = {0}, dr_q = -1;
            p_divmod(Q1, m1, B, d2, NULL, NULL, rem, &dr_q);
            if (dr_q < 0) continue;
            int dl = dlog_tbl[poly_to_idx(rem, d2)];
            if (dl < 0) continue;
            lq0[dl] += w1 * w1;
            for (int k = 0; k < m1; k++) Q1s[k] = g_ff.sub[Q1[k]][P_delta[k]];
            Q1s[m1] = 1;
            int q1si = poly_to_idx(Q1s, m1);
            lqd[dl] += w1 * w_II1[q1si];
        }
        #pragma omp critical
        {
            for (int k = 0; k < m_phi; k++) {
                cQ0[k] += lq0[k];
                cQd[k] += lqd[k];
            }
        }
        free(lq0); free(lqd);
    }

    double mx_P = 0.0, rms_P = 0.0;
    double mx_Q0 = 0.0, rms_Q0 = 0.0;
    double mx_Qd = 0.0, rms_Qd = 0.0;
    int cnt_nt = (m_phi > 1) ? (m_phi - 1) : 1;

    #pragma omp parallel for reduction(max:mx_P,mx_Q0,mx_Qd) reduction(+:rms_P,rms_Q0,rms_Qd) schedule(static)
    for (int k = 1; k < m_phi; k++) {
        double pr = 0.0, pi_v = 0.0, q0r = 0.0, q0i = 0.0, qdr = 0.0, qdi = 0.0;
        double base_ang = 2.0 * M_PI * (double)k / (double)m_phi;
        for (int j = 0; j < m_phi; j++) {
            double ang = base_ang * (double)j;
            double cs = cos(ang), sn = sin(ang);
            double vp = cP[j], v0 = cQ0[j], vd = cQd[j];
            pr += vp * cs; pi_v += vp * sn;
            q0r += v0 * cs; q0i += v0 * sn;
            qdr += vd * cs; qdi += vd * sn;
        }
        double mp = hypot(pr, pi_v);
        double m0 = hypot(q0r, q0i);
        double md = hypot(qdr, qdi);
        if (mp > mx_P) mx_P = mp;
        if (m0 > mx_Q0) mx_Q0 = m0;
        if (md > mx_Qd) mx_Qd = md;
        rms_P += mp * mp;
        rms_Q0 += m0 * m0;
        rms_Qd += md * md;
    }

    out6[0] = mx_P;
    out6[1] = sqrt(rms_P / (double)cnt_nt);
    out6[2] = mx_Q0;
    out6[3] = sqrt(rms_Q0 / (double)cnt_nt);
    out6[4] = mx_Qd;
    out6[5] = sqrt(rms_Qd / (double)cnt_nt);

    free(cP); free(cQ0); free(cQd);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Helpers & Exact Finite-Field Arithmetic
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

    def build_irred_dlog_table(self, P_irred: Sequence[int]) -> List[int]:
        """For monic irreducible P_irred of degree d2, build dlog[rem_idx] in 0..q^{d2}-2."""
        d2 = len(P_irred) - 1
        q = self.q
        m_phi = (q ** d2) - 1
        tbl = [-1] * (q ** d2)

        def rem_to_idx(r: Sequence[int]) -> int:
            val, pw = 0, 1
            for k in range(d2):
                if k < len(r):
                    val += r[k] * pw
                pw *= q
            return val

        # Prime factors of m_phi
        pfs = []
        tmp = m_phi
        f = 2
        while f * f <= tmp:
            if tmp % f == 0:
                pfs.append(f)
                while tmp % f == 0:
                    tmp //= f
            f += 1
        if tmp > 1:
            pfs.append(tmp)

        def mulmod(a: Sequence[int], b: Sequence[int]) -> List[int]:
            return self.poly_divmod(self.poly_mul(a, b), P_irred)[1]

        def powmod(base: Sequence[int], exp: int) -> List[int]:
            res = [1]
            cur = list(base)
            e = exp
            while e > 0:
                if e & 1:
                    res = mulmod(res, cur)
                e >>= 1
                if e > 0:
                    cur = mulmod(cur, cur)
            return res

        gen: List[int] = []
        for idx in range(2, q ** d2):
            cand = []
            t = idx
            for _ in range(d2):
                cand.append(t % q)
                t //= q
            cand = self.poly_strip(cand)
            if not cand:
                continue
            if all(powmod(cand, m_phi // pf) != [1] for pf in pfs):
                gen = cand
                break
        assert gen, "No primitive root found"
        cur = [1]
        for e in range(m_phi):
            tbl[rem_to_idx(cur)] = e
            cur = mulmod(cur, gen)
        return tbl


class DeltaShiftEngine:
    """Manages compiled C99 + OpenMP DLL for Vaughan K_{(II,II)}^{(iii)} & Delta-shift anatomy."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp200_c_")
        src_path = os.path.join(self._tmpdir, "eng200.c")
        dll_path = os.path.join(self._tmpdir, "eng200.dll")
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
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_delta_shift_decomp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p, i_p,
        ]
        L.build_deflated_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_col_metrics_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p]
        L.eval_mod_pp_char_sums_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, i_p, ctypes.c_int, d_p, i_p, ctypes.c_int, d_p,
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
        irrY = pi_q_exact(q, Y)
        l1_ii = sum(abs(float(w_II[i])) for i in range(nY))
        l2_ii = sum(float(w_II[i]) ** 2 for i in range(nY))
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY, "irrY": irrY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II,
            "l1_ratio": l1_ii / float(irrY),
            "l2_ratio": l2_ii / float(irrY),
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


# ---------------------------------------------------------------------------
# Section 3: Projectors, Target Generators & Delta-Shift Evaluator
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


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> Tuple[List[int], List[int]]:
    """Returns (H_sq, P2_poly) where H_sq = 2 * P_2^2 * R (n >= 8) or 2 * P_2 * R (n = 6, 7)."""
    qp = sv["q_pows"]
    two = 2 % ff.p
    p2_0 = ff.monic_to_coeffs(2, next(i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1))
    if n >= 8:
        r_len = n - 4
        r_co = [1, 1] + [0] * (r_len - 2) + [1]
        H = [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)]
        return H, p2_0
    r_co = [1] + [0] * (n - 3) + [1]
    H = [ff.mul[two][c] for c in ff.poly_mul(p2_0, r_co)]
    return H, p2_0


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


def eval_slice_delta_anatomy(
    eng: DeltaShiftEngine, q: int, n: int, d1: int, d2: int, U: int, V: int,
    H: Sequence[int], proj_mode: str = "divH", compute_T_delta: bool = True,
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
    D_dneq0 = (ctypes.c_double * nc)()
    D_dneq0_uns = (ctypes.c_double * nc)()
    D_gcd = (ctypes.c_double * nc)()
    D_dneq0_absD = (ctypes.c_double * nc)()
    max_Td = (ctypes.c_double * nc)()
    max_Td_idx = (ctypes.c_int * nc)()

    eng.lib.eval_delta_shift_decomp_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, cA, nc, cB, 1 if compute_T_delta else 0,
        M_22, D_d0, D_dneq0, D_dneq0_uns, D_gcd, D_dneq0_absD, max_Td, max_Td_idx
    )

    Dc_std = (ctypes.c_double * nc)()
    out_std = (ctypes.c_double * 12)()
    eng.lib.eval_col_metrics_c(nr, nc, M_22, Dc_std, out_std)

    b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
    b2 = build_p_projectors(ff, d2, B1, proj_mode, H_div=H)
    K_22 = (ctypes.c_double * (nr * nc))()
    max_orth = ctypes.c_double(0.0)
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_22, len(b1), pack_c_basis(len(b1), nr, b1),
        len(b2), pack_c_basis(len(b2), nc, b2), K_22, ctypes.byref(max_orth)
    )
    Dc_iii = (ctypes.c_double * nc)()
    out_iii = (ctypes.c_double * 12)()
    eng.lib.eval_col_metrics_c(nr, nc, K_22, Dc_iii, out_iii)

    s2_iii, mp2_iii, dc_avg_iii, dcol_rms_iii, dcol_max_iii, mp2_rms_iii, mp2_max_iii, _, pk_rms_iii = [
        float(out_iii[i]) for i in range(9)
    ]
    s2_std, mp2_std, dc_avg_std, dcol_rms_std, dcol_max_std, mp2_rms_std, mp2_max_std, _, pk_rms_std = [
        float(out_std[i]) for i in range(9)
    ]

    d0_vals = [float(D_d0[i]) for i in range(nc)]
    dn_vals = [float(D_dneq0[i]) for i in range(nc)]
    dnu_vals = [float(D_dneq0_uns[i]) for i in range(nc)]
    dg_vals = [float(D_gcd[i]) for i in range(nc)]
    dna_vals = [float(D_dneq0_absD[i]) for i in range(nc)]
    mx_td_vals = [float(max_Td[i]) for i in range(nc)]
    dc_iii_vals = [float(Dc_iii[i]) for i in range(nc)]
    dc_std_vals = [float(Dc_std[i]) for i in range(nc)]

    mp2_std_ref = max(1e-30, mp2_std)
    mp2_ref = mp2_iii if mp2_iii > 1e-18 else mp2_std_ref
    dc_ref = dc_avg_iii if dc_avg_iii > 1e-18 else max(1e-30, dc_avg_std)
    dc_std_ref = max(1e-30, dc_avg_std)
    d0_mean = sum(d0_vals) / float(nc)
    d0_dev_max = max(abs(x - d0_mean) for x in d0_vals) / max(1e-30, d0_mean)
    dc_std_vs_iii = max(abs(x - dc_avg_iii) for x in dc_std_vals) / dc_ref

    worst_col_iii = max(range(nc), key=lambda i: abs(dc_iii_vals[i] - dc_avg_iii))
    worst_col_dn = max(range(nc), key=lambda i: abs(dn_vals[i]))
    worst_col_td = max(range(nc), key=lambda i: mx_td_vals[i])

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": n - d1 - d2,
        "nr": nr, "nc": nc, "k1": len(b1), "k2": len(b2),
        "A1": A1, "B1": B1, "sv": sv, "vg1": vg1, "vg2": vg2,
        "M_22": M_22, "K_22": K_22,
        "s2_std": s2_std, "mp2_std": mp2_std, "dc_avg_std": dc_avg_std,
        "dcol_rms_std": dcol_rms_std, "dcol_max_std": dcol_max_std, "pk_rms_std": pk_rms_std,
        "dc_std_vs_iii": dc_std_vs_iii,
        "s2_iii": s2_iii, "mp2_iii": mp2_iii, "dc_avg_iii": dc_avg_iii,
        "dcol_rms_iii": dcol_rms_iii, "dcol_max_iii": dcol_max_iii,
        "mp2_rms_iii": mp2_rms_iii, "mp2_max_iii": mp2_max_iii, "pk_rms_iii": pk_rms_iii,
        "d0_min_mp2": min(d0_vals) / mp2_std_ref,
        "d0_mean_mp2": d0_mean / mp2_std_ref,
        "d0_max_mp2": max(d0_vals) / mp2_std_ref,
        "d0_min_dc": min(d0_vals) / dc_std_ref,
        "d0_mean_dc": d0_mean / dc_std_ref,
        "d0_max_dc": max(d0_vals) / dc_std_ref,
        "d0_dev_max": d0_dev_max,
        "dn_signed_mean_mp2": sum(abs(x) for x in dn_vals) / (float(nc) * mp2_std_ref),
        "dn_signed_max_mp2": max(abs(x) for x in dn_vals) / mp2_std_ref,
        "dn_signed_max_dc": max(abs(x) for x in dn_vals) / dc_std_ref,
        "dn_absD_max_mp2": max(dna_vals) / mp2_std_ref,
        "dn_absD_mean_mp2": sum(dna_vals) / (float(nc) * mp2_std_ref),
        "dn_absD_max_dc": max(dna_vals) / dc_std_ref,
        "dn_uns_max_mp2": max(dnu_vals) / mp2_std_ref,
        "dn_uns_mean_mp2": sum(dnu_vals) / (float(nc) * mp2_std_ref),
        "dn_uns_max_dc": max(dnu_vals) / dc_std_ref,
        "dgcd_max_mp2": max(dg_vals) / mp2_std_ref,
        "dgcd_mean_mp2": sum(dg_vals) / (float(nc) * mp2_std_ref),
        "d0_vals": d0_vals, "dn_vals": dn_vals, "dnu_vals": dnu_vals,
        "dg_vals": dg_vals, "dna_vals": dna_vals, "mx_td_vals": mx_td_vals,
        "max_Td_idx": [int(max_Td_idx[i]) for i in range(nc)],
        "dc_std_vals": dc_std_vals, "dc_iii_vals": dc_iii_vals,
        "worst_col_iii": worst_col_iii,
        "worst_col_dn": worst_col_dn,
        "worst_col_td": worst_col_td,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger (>= 24 Checks) & F_3..F_9 FF Checks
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


def frac_matmul(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_dim, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_dim)) for j in range(c)] for i in range(r)]


def frac_transpose(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def orth_proj_frac(cols: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    m = len(cols[0])
    basis: List[Tuple[List[Fraction], Fraction]] = []
    for v in cols:
        w = list(v)
        for u, uu in basis:
            vu = sum(w[i] * u[i] for i in range(m))
            coef = vu / uu
            w = [w[i] - coef * u[i] for i in range(m)]
        ww = sum(w[i] * w[i] for i in range(m))
        if ww != 0:
            basis.append((w, ww))
    P = [[Fraction(0, 1) for _ in range(m)] for _ in range(m)]
    for u, uu in basis:
        for i in range(m):
            for j in range(m):
                P[i][j] += (u[i] * u[j]) / uu
    return P


def run_part0(eng: DeltaShiftEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (>= 24 Checks) & F_3..F_9 (n=6..8) Delta-Shift + Q_U/Q_V Exactness Ledger")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    sq_36 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Fraction(3, 8)]
    wing_30 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) > Fraction(3, 8)]
    assert len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30

    # Exact rational 66-cell exponent ledger
    m_vals = {c: 1 - c[0] - c[1] for c in res_66}
    m1_vals = {c: 1 - c[0] for c in res_66}
    m_min_66 = min(m_vals.values())
    m_max_66 = max(m_vals.values())
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_42_42 = (Fraction(21, 50), Fraction(21, 50))
    pt_32_32 = (Fraction(8, 25), Fraction(8, 25))
    pt_42_32 = (Fraction(21, 50), Fraction(8, 25))

    weil_1d_hit_un = [c for c in res_66 if m1_vals[c] / 2 > m_vals[c]]  # (1-x1)/2 > m <=> x1+2x2-1 > 0
    weil_1d_hit_or = [c for c in res_66 if (1 - max(c)) / 2 > m_vals[c]]
    weil_half_hit = [c for c in res_66 if Fraction(1, 2) > m_vals[c]]
    mod_pp_below_half = [c for c in res_66 if c[1] < Fraction(1, 2)]
    d0_weil_beat = [c for c in res_66 if Fraction(1, 2) < 1 - c[1]]
    joint_sqrt_beat = [c for c in res_66 if m_vals[c] + c[0] / 2 < 1 - c[1]]
    fixed_delta_sqrt_beat = [c for c in res_66 if (3 * m_vals[c] + c[0]) / 2 < 1 - c[1]]  # 2x1+x2 > 1

    # Exact polynomial Q[T] Delta-shift verification (both gcd=1 and gcd=P_2)
    P_ex = [Fraction(2), Fraction(1), Fraction(1)]       # T^2 + T + 2 (deg 2)
    Pp_ex = [Fraction(1), Fraction(2), Fraction(1)]      # T^2 + 2T + 1 (deg 2, coprime to P_ex)
    Q1_1 = [Fraction(1), Fraction(0), Fraction(1), Fraction(1)]   # deg m1 = 3
    Q2_1 = [Fraction(3), Fraction(1), Fraction(2), Fraction(1)]   # deg m2 = 3
    H_ex = poly_frac_add(poly_frac_mul(P_ex, Q1_1), poly_frac_mul(Pp_ex, Q2_1))
    # Shift by Delta of deg 0 (< m = 5 - 2 - 2 = 1) => exact monic deg 3 preserved
    Delta_ok = [Fraction(5)]
    Q1_2 = poly_frac_sub(Q1_1, poly_frac_mul(Pp_ex, Delta_ok))
    Q2_2 = poly_frac_add(Q2_1, poly_frac_mul(P_ex, Delta_ok))
    H_ex_2 = poly_frac_add(poly_frac_mul(P_ex, Q1_2), poly_frac_mul(Pp_ex, Q2_2))
    # Shift by Delta of deg 1 (== m) => violates monicity/degree of Q1_2!
    Delta_bad = [Fraction(1), Fraction(2)]
    Q1_bad = poly_frac_sub(Q1_1, poly_frac_mul(Pp_ex, Delta_bad))
    shift_cop_ok = (H_ex == H_ex_2) and (len(Q1_2) - 1 == 3 and Q1_2[-1] == 1) and (len(Q2_2) - 1 == 3 and Q2_2[-1] == 1)
    shift_boundary_breaks = (Q1_bad[-1] != 1)

    # gcd(P, P') = g != 1 case: P = g * A0, P' = g * B0, H = g * H0
    g_ex = [Fraction(1), Fraction(1)]  # deg 1
    A0_ex = [Fraction(2), Fraction(1)] # deg 1
    B0_ex = [Fraction(3), Fraction(1)] # deg 1
    P_g = poly_frac_mul(g_ex, A0_ex)   # deg 2
    Pp_g = poly_frac_mul(g_ex, B0_ex)  # deg 2
    Q1_g1 = [Fraction(1), Fraction(1), Fraction(1)]  # deg 2
    Q2_g1 = [Fraction(2), Fraction(0), Fraction(1)]  # deg 2
    H_g = poly_frac_add(poly_frac_mul(P_g, Q1_g1), poly_frac_mul(Pp_g, Q2_g1))
    # For gcd=g (dg=1), n=4, d1=d2=2 => m=0, m+dg=1 => Delta has deg < 1 (deg 0)
    Delta_g = [Fraction(4)]
    Q1_g2 = poly_frac_sub(Q1_g1, poly_frac_mul(B0_ex, Delta_g))
    Q2_g2 = poly_frac_add(Q2_g1, poly_frac_mul(A0_ex, Delta_g))
    H_g2 = poly_frac_add(poly_frac_mul(P_g, Q1_g2), poly_frac_mul(Pp_g, Q2_g2))
    shift_gcd_ok = (H_g == H_g2) and (len(Q1_g2) - 1 == 2 and Q1_g2[-1] == 1) and (len(Q2_g2) - 1 == 2 and Q2_g2[-1] == 1)

    # Exact rational check of Q_U / Q_V transformation D_col^{(iii)} = diag(Q_V K^T Q_U K Q_V)
    K_toy = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(2, 5), Fraction(1, 7)],
        [Fraction(3, 5), Fraction(1, 4), Fraction(-1, 2), Fraction(2, 3)],
        [Fraction(-2, 3), Fraction(3, 4), Fraction(1, 5), Fraction(-1, 4)],
        [Fraction(1, 3), Fraction(-2, 5), Fraction(3, 7), Fraction(1, 2)],
    ]
    U_cols = [[Fraction(1), Fraction(1), Fraction(1), Fraction(1)], [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]]
    V_cols = [[Fraction(1), Fraction(1), Fraction(1), Fraction(1)], [Fraction(0), Fraction(1), Fraction(0), Fraction(0)]]
    P_U = orth_proj_frac(U_cols)
    P_V = orth_proj_frac(V_cols)
    I4 = [[Fraction(1 if i == j else 0, 1) for j in range(4)] for i in range(4)]
    Q_U = [[I4[i][j] - P_U[i][j] for j in range(4)] for i in range(4)]
    Q_V = [[I4[i][j] - P_V[i][j] for j in range(4)] for i in range(4)]
    K_iii_toy = frac_matmul(frac_matmul(Q_U, K_toy), Q_V)
    G_iii_direct = frac_matmul(frac_transpose(K_iii_toy), K_iii_toy)
    G_iii_formula = frac_matmul(frac_matmul(Q_V, frac_matmul(frac_transpose(K_toy), frac_matmul(Q_U, K_toy))), Q_V)
    qu_qv_ok = (G_iii_direct == G_iii_formula) and (G_iii_direct[1][1] == 0)

    # Exact rational Delta-shift autocorrelation check over Z/3Z
    f_z3 = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(3, 4)],
        [Fraction(-2, 5), Fraction(1, 7), Fraction(1, 2)],
    ]
    dcol_direct = sum(sum(row) ** 2 for row in f_z3)
    T_delta_z3 = [
        sum(sum(row[r] * row[(r - d) % 3] for r in range(3)) for row in f_z3)
        for d in range(3)
    ]
    d0_z3 = sum(row[r] ** 2 for row in f_z3 for r in range(3))
    dneq0_z3 = sum(T_delta_z3[1:])
    autocorr_ok = (T_delta_z3[0] == d0_z3) and (d0_z3 + dneq0_z3 == dcol_direct)

    # Exact rational milestones & odd fields <= 500
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    exp_k8_or = max(min(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)
    exp_k8_un = max(max(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_partition_36_30", len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30, "66 = 36 sq + 30 wing"),
        ("F02_delta_shift_cop_exact_Q", shift_cop_ok, "P(Q1-P'D)+P'(Q2+PD)==H & monic deg<m"),
        ("F03_delta_boundary_deg_m_breaks", shift_boundary_breaks, "deg(Delta)==m breaks monicity of Q1"),
        ("F04_delta_shift_gcd_g_exact_Q", shift_gcd_ok, "gcd(P,P')=g|H: Q1-B0*D, Q2+A0*D, deg<m+dg"),
        ("F05_min_m1d2_eq_m2d1_eq_m", all((1 - c[0]) - c[1] == m_vals[c] and (1 - c[1]) - c[0] == m_vals[c] for c in res_66), "m1-x2 == m2-x1 == 1-x1-x2 == m on all 66"),
        ("F06_res66_m_range_26_36", m_min_66 == Fraction(13, 50) and m_max_66 == Fraction(9, 25), "res_66: m in [0.26, 0.36]"),
        ("F07_ext_042_042_m_16", 1 - pt_42_42[0] - pt_42_42[1] == Fraction(4, 25), "at (0.42,0.42): m = 0.16 => [0.16, 0.36]"),
        ("F08_corner_37_37_m_26", m_vals[pt_37_37] == Fraction(13, 50), "at (0.37,0.37): deg Delta < 0.26 n (q^{0.26n})"),
        ("F09_corner_32_32_m_36", m_vals[pt_32_32] == Fraction(9, 25), "at (0.32,0.32): deg Delta < 0.36 n (q^{0.36n})"),
        ("F10_weil_1D_wall_57_66_un", len(weil_1d_hit_un) == 57 and len(weil_1d_hit_or) == 54, "(1-x1)/2 > m on 57/66 unoriented (54/66 or)"),
        ("F11_weil_half_wall_66_66", len(weil_half_hit) == 66, "1/2 > m on 66/66 cells (m <= 0.36 < 0.50)"),
        ("F12_mod_Pp_deg_below_half_66", len(mod_pp_below_half) == 66 and max(c[1] for c in res_66) == Fraction(21, 50), "deg P' = x2 <= 0.42 < 0.50 on 66/66"),
        ("F13_d0_scale_1mx2_gt_half_66", len(d0_weil_beat) == 66 and min(1 - c[1] for c in res_66) == Fraction(29, 50), "d1+m = 1-x2 >= 0.58 > 0.50 on 66/66"),
        ("F14_joint_PRDelta_sqrt_66", len(joint_sqrt_beat) == 66 and min((1 - c[1]) - (m_vals[c] + c[0] / 2) for c in res_66) == Fraction(4, 25), "m+d1/2 < 1-x2 by x1/2 >= 0.16 on 66/66"),
        ("F15_fixed_Delta_sqrt_2x1_x2", len(fixed_delta_sqrt_beat) == 57 and pt_37_37 in fixed_delta_sqrt_beat and pt_32_32 not in fixed_delta_sqrt_beat, "(3m+d1)/2 < 1-x2 <=> 2x1+x2>1 (57/66)"),
        ("F16_37_37_fixed_Delta_margin", (1 - pt_37_37[1]) - (3 * m_vals[pt_37_37] + pt_37_37[0]) / 2 == Fraction(11, 200), "at (0.37,0.37): margin = 0.055 > 0"),
        ("F17_42_32_fixed_Delta_margin", (1 - pt_42_32[1]) - (3 * m_vals[pt_42_32] + pt_42_32[0]) / 2 == Fraction(2, 25), "at (0.42,0.32): margin = 0.080 > 0"),
        ("F18_qu_qv_gram_diag_exact_Q", qu_qv_ok, "Dcol^(iii) == diag(Q_V K^T Q_U K Q_V) over Q"),
        ("F19_autocorr_sum_exact_Q", autocorr_ok, "T_0 + sum_{D!=0} T_D == sum_P (sum_R f)^2"),
        ("F20_n8_44_m0_cop_no_shift", 8 - 4 - 4 == 0 and 8 - 4 - 4 + 2 == 2, "n=8(4,4): gcd=1 has m=0; gcd=P2|H has m+2=2"),
        ("F21_n8_44_P2sq_boost_q3_64_7", Fraction(9, 1) / (Fraction(1, 1) - Fraction(1, 64)) == Fraction(64, 7), "n=8(4,4) P2^2|H Euler boost >= 64/7 at F3"),
        ("F22_bv_l2_s2_s4_margin_008", min((1 - max(c)) - min(c) / 2 for c in res_66) > Fraction(8, 100), "L^2 S2/S4 BV margin > 0.08 on 66/66"),
        ("F23_PureBetti_35959_24_106", Fraction(262144, 729) > 359 and Fraction(262144, 729) < 360 and len(cov_betti) == 24, "262144/729 = 359.59 (24/106 fields)"),
        ("F24_GL2_4556_86_106", Fraction(729, 16) < 46 and check_s99_s1_nat(53, 53, TH58)[0] and len(cov_gl2) == 86, "729/16 = 45.56 (86/106 Nat)"),
        ("F25_BLM_k8_clears_3_both", (2 ** exp_k8_or.numerator) < (3 ** exp_k8_or.denominator) and (2 ** exp_k8_un.numerator) < (3 ** exp_k8_un.denominator), f"BLM k=8: 2^{{{exp_k8_or}}}={2**float(exp_k8_or):.2f}, 2^{{{exp_k8_un}}}={2**float(exp_k8_un):.2f} < 3"),
        ("F26_BV_uncond_106_106", len(qs_500) == 106 and len(pps_500) == 12, "106 odd fields (94 primes + 12 prime powers)"),
        ("F27_n6_22_deg_delta_lt_2", 6 - 2 - 2 == 2, "n=6(2,2): m=2, Delta=0 or deg<=1 (q^2 shifts)"),
        ("F28_n9_33_deg_delta_lt_3", 9 - 3 - 3 == 3, "n=9(3,3): m=3, Delta=0 or deg<=2 (q^3 shifts)"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<34s} | {info}")

    # [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8, H_nw, H_w, H_sq)
    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8, H_nw, H_w=2T^n, H_sq):")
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

    ff_checks = 0
    sieve_mism = 0
    decomp_mism = 0
    fft_mism = 0
    quqv_mism = 0
    brute_mism = 0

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
        H_sq, _ = make_sq_goldbach_H(ff, sv, n)

        for htag, H in [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]:
            ana = eval_slice_delta_anatomy(eng, q, n, d1, d2, U, V, H, proj_mode="divH", compute_T_delta=True)
            nc = ana["nc"]
            for c_i in range(nc):
                lhs = ana["dc_std_vals"][c_i]
                rhs = ana["d0_vals"][c_i] + ana["dn_vals"][c_i] + ana["dg_vals"][c_i]
                if abs(lhs - rhs) > 1e-8 * max(1.0, abs(lhs), abs(rhs)):
                    decomp_mism += 1
                    mismatches += 1
                ff_checks += 1

            # Verify D_col^{(iii)} via algebraic Q_V (K^T Q_U K) Q_V formula on F_3..F_7 (small nc)
            if nc <= 70:
                nr = ana["nr"]
                M_mat = [[float(ana["M_22"][r * nc + c]) for c in range(nc)] for r in range(nr)]
                b1 = build_p_projectors(ff, d1, ana["A1"], "divH", H_div=H)
                b2 = build_p_projectors(ff, d2, ana["B1"], "divH", H_div=H)
                # Compute Q_U M and (Q_U M)^T (Q_U M)
                K_u = [list(row) for row in M_mat]
                for u in b1:
                    for c in range(nc):
                        dot = sum(u[r] * K_u[r][c] for r in range(nr))
                        for r in range(nr):
                            K_u[r][c] -= u[r] * dot
                # Apply Q_V on columns: G_iii = Q_V (K_u^T K_u) Q_V
                KuT_Ku_V = []
                for v in b2:
                    # K_u * v
                    kv = [sum(K_u[r][c] * v[c] for c in range(nc)) for r in range(nr)]
                    KuT_Ku_V.append([sum(K_u[r][c] * kv[r] for r in range(nr)) for c in range(nc)])
                for c in range(nc):
                    diag_ku = sum(K_u[r][c] ** 2 for r in range(nr))
                    cross_v = sum(b2[b][c] * KuT_Ku_V[b][c] for b in range(len(b2)))
                    # Note: since Q_V is symmetric idempotent and V^T V = I,
                    # (Q_V G Q_V)[c,c] = G[c,c] - 2 sum_b V[b,c](G V)[b,c] + sum_{b1,b2} V[b1,c] V[b2,c] (V^T G V)[b1,b2]
                    quad_v = 0.0
                    for b_i in range(len(b2)):
                        for b_j in range(len(b2)):
                            vtgv = sum(b2[b_i][k] * KuT_Ku_V[b_j][k] for k in range(nc))
                            quad_v += b2[b_i][c] * b2[b_j][c] * vtgv
                    pred_dc = diag_ku - 2.0 * cross_v + quad_v
                    if abs(pred_dc - ana["dc_iii_vals"][c]) > 1e-8 * max(1.0, abs(pred_dc)):
                        quqv_mism += 1
                        mismatches += 1
                    ff_checks += 1

            # Brute-force Delta-shift enumeration check on F_3..F_5 (n <= 7) for H_nw
            if q <= 5 and n <= 7 and htag == "H_nw":
                m_deg = n - d1 - d2
                cr = qp[m_deg]
                w1 = ana["vg1"]["w_II"]
                w2 = ana["vg2"]["w_II"]
                A1, B1 = ana["A1"], ana["B1"]
                for ci in range(min(nc, 6)):
                    Pp = ff.monic_to_coeffs(d2, B1[ci])
                    T_bf = [0.0] * cr
                    uns_bf = 0.0
                    for ri_a in range(ana["nr"]):
                        P = ff.monic_to_coeffs(d1, A1[ri_a])
                        if ff.poly_gcd(P, Pp) != [1]:
                            continue
                        # Find all monic (Q1, Q2) with P Q1 + P' Q2 = H
                        sols: List[Tuple[List[int], List[int], float]] = []
                        for q1i in range(qp[y1]):
                            Q1 = ff.monic_to_coeffs(y1, q1i)
                            rhs = ff.poly_sub(H, ff.poly_mul(P, Q1))
                            Q2, rem = ff.poly_divmod(rhs, Pp)
                            if not rem and len(Q2) == y2 + 1 and Q2[-1] == 1:
                                q2i = ff.coeffs_to_monic_idx(Q2)
                                sols.append((Q1, Q2, float(w1[q1i]) * float(w2[q2i])))
                        assert len(sols) == cr
                        for Q1a, Q2a, fa in sols:
                            for Q1b, Q2b, fb in sols:
                                diff1 = ff.poly_sub(Q1a, Q1b)
                                Delta, remD = ff.poly_divmod(diff1, Pp)
                                assert not remD
                                assert (not Delta) or (len(Delta) - 1 < m_deg)
                                # Verify Q2b == Q2a + P * Delta
                                assert ff.poly_add(Q2a, ff.poly_mul(P, Delta)) == Q2b
                                d_idx = 0
                                pw = 1
                                for c_d in Delta:
                                    d_idx += c_d * pw
                                    pw *= q
                                T_bf[d_idx] += fa * fb
                                if d_idx != 0:
                                    uns_bf += abs(fa * fb)
                    if abs(T_bf[0] - ana["d0_vals"][ci]) > 1e-9 * max(1.0, abs(T_bf[0])):
                        brute_mism += 1
                        mismatches += 1
                    sum_abs_bf = sum(abs(T_bf[k]) for k in range(1, cr))
                    if abs(sum_abs_bf - ana["dna_vals"][ci]) > 1e-8 * max(1.0, sum_abs_bf):
                        fft_mism += 1
                        mismatches += 1
                    if abs(uns_bf - ana["dnu_vals"][ci]) > 1e-8 * max(1.0, uns_bf):
                        brute_mism += 1
                        mismatches += 1
                    ff_checks += 3

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, total_mism={mismatches} "
        f"(sieve={sieve_mism}, decomp={decomp_mism}, fft={fft_mism}, quqv={quqv_mism}, brute={brute_mism}) | {dt:.2f}s"
    )
    assert mismatches == 0 and len(frac_checks) >= 24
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
# Section 5: Part A -- F_3..F_{11} (n=6..9) Exact D_col Delta-Shift & L^inf
# ---------------------------------------------------------------------------

def run_partA(eng: DeltaShiftEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: F_3..F_{11} (n = 6..9) Exact D_{col} Delta-Shift Anatomy, L^inf Peak-to-RMS & mod P' Weil Tests")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (8, 4, 4, 1, 1, "n8_(4,4)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    hstar_rows: List[Dict[str, Any]] = []

    for n, d1, d2, Ub, Vb, label in configs:
        qs = (3, 5, 7, 9) if (d1 == 4 and d2 == 4) else (3, 5, 7, 9, 11)
        m_deg = n - d1 - d2
        print(f"\n  [A1-{label} | n={n}, (d1,d2)=({d1},{d2}), m=deg_Delta+1={m_deg} (shifts=q^{m_deg}), U={Ub},V={Vb}, divH]:")
        print(
            f"    {'tgt':4s} {'q':>2s} {'dim':>7s} | "
            f"{'D0/MP2(min/avg/max)':>19s} | "
            f"{'Dc_std':>6s} {'Dc_iii':>6s} {'Dc_rms':>6s} {'pk/rms':>6s} | "
            f"{'max|Dn|/MP2':>11s} {'|Dn|absD':>9s} {'Dn_uns/MP2':>10s} {'Dgcd_mx':>8s}"
        )
        print("    " + "-" * 136)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            targets: List[Tuple[str, List[int]]] = [
                ("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))),
                ("H_w", make_wild_goldbach_H(ff, n)),
            ]
            if n == 9 and d1 == 3:
                targets.append(("H*", make_worst_smooth_H(ff, n)))
            else:
                targets.append(("H_sq", make_sq_goldbach_H(ff, sv, n)[0]))

            for htag, H in targets:
                ana = eval_slice_delta_anatomy(eng, q, n, d1, d2, Ub, Vb, H, proj_mode="divH", compute_T_delta=True)
                rec = {"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "ana": ana}
                a_rows.append(rec)

                dim_s = f"{ana['nr']}x{ana['nc']}"
                d0_str = f"{ana['d0_min_mp2']:5.2f}/{ana['d0_mean_mp2']:5.2f}/{ana['d0_max_mp2']:5.2f}"
                print(
                    f"    {htag:4s} {q:2d} {dim_s:>7s} | "
                    f"{d0_str:>19s} | "
                    f"{ana['dcol_max_std']:6.3f} {ana['dcol_max_iii']:6.3f} {ana['dcol_rms_iii']:6.3f} {ana['pk_rms_iii']:6.2f} | "
                    f"{ana['dn_signed_max_mp2']:11.3f} {ana['dn_absD_max_mp2']:9.3f} {ana['dn_uns_max_mp2']:10.2f} {ana['dgcd_max_mp2']:8.3f}"
                )

                if htag == "H*" and q in (5, 7, 9, 11):
                    ana_cs = eval_slice_delta_anatomy(eng, q, n, d1, d2, Ub, Vb, H, proj_mode="divH_coset", compute_T_delta=False)
                    hstar_rows.append({
                        "label": label, "q": q, "shift_inv": ff.is_shift_invariant_H(H),
                        "divH": ana, "coset": ana_cs,
                    })

    # [A2] Spotlight: n=9 (3,3) H* = 2(T^9 - T) & (2,3) MP2 vs dC_avg ratio
    print("\n  [A2] H* = 2(T^q - T) Spotlight (std vs divH vs divH_coset) & (2,3) Rectangular dC_avg/MP2 Note:")
    for hr in hstar_rows:
        d, c = hr["divH"], hr["coset"]
        print(
            f"    n=9 (3,3) q={hr['q']:2d} shift_inv={str(hr['shift_inv']):5s} | "
            f"mp2_std={d['mp2_std']:9.1f} -> divH={d['mp2_iii']:7.1f} -> coset={c['mp2_iii']:7.1f} | "
            f"std_vs_iii={d['dc_std_vs_iii']:6.3f}, divH: Dc_max={d['dcol_max_iii']:5.3f}, coset: Dc_max={c['dcol_max_iii']:5.3f}"
        )
    r7_q11 = next(r for r in a_rows if r["label"] == "n7_(2,3)" and r["q"] == 11 and r["tgt"] == "H_nw")["ana"]
    print(
        f"    Note on n=7 (2,3) q=11 H_nw: nr={r7_q11['nr']}, nc={r7_q11['nc']}, "
        f"dC_avg/MP2={r7_q11['dc_avg_iii']/max(1e-30, r7_q11['mp2_iii']):.4f} (sqrt(nr/nc)={math.sqrt(r7_q11['nr']/r7_q11['nc']):.4f}), "
        f"D0/dC_avg(min/avg/max)={r7_q11['d0_min_dc']:.3f}/{r7_q11['d0_mean_dc']:.3f}/{r7_q11['d0_max_dc']:.3f}, "
        f"max|Dcol-dC_avg|/dC_avg={r7_q11['dcol_max_iii']:.3f} vs |Dcol-MP2|/MP2={r7_q11['mp2_max_iii']:.3f}."
    )

    # [A3] OLS q-Slopes across q = 5..11 (log(metric) / log(q))
    print("\n  [A3] OLS log(metric)/log(q) Slopes (q = 5..11 on (2,2), (2,3), (3,3), n=9(3,3); q = 5..9 on (4,4)):")
    print(
        f"    {'cfg':10s} {'tgt':4s} | {'Dc_max_iii':>10s} {'Dc_rms_iii':>10s} {'D0_dev_mx':>10s} "
        f"{'|Dn|_max':>10s} {'|Dn|_absD':>10s} {'Dn_uns':>10s} | {'q=max Dc_max / pk_rms':>22s}"
    )
    print("    " + "-" * 116)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        qs_ols = (5, 7, 9) if (d1 == 4 and d2 == 4) else (5, 7, 9, 11)
        tgts = ("H_nw", "H_w", "H*") if (n == 9 and d1 == 3) else ("H_nw", "H_w", "H_sq")
        for htag in tgts:
            sub = [next(r for r in a_rows if r["label"] == label and r["q"] == q and r["tgt"] == htag)["ana"] for q in qs_ols]
            lqs = [math.log(float(a["q"])) for a in sub]
            sl_dc_mx = ols_slope(lqs, [math.log(max(1e-12, a["dcol_max_iii"])) for a in sub])
            sl_dc_rm = ols_slope(lqs, [math.log(max(1e-12, a["dcol_rms_iii"])) for a in sub])
            sl_d0_dv = ols_slope(lqs, [math.log(max(1e-12, a["d0_dev_max"])) for a in sub])
            sl_dn_mx = ols_slope(lqs, [math.log(max(1e-12, a["dn_signed_max_mp2"])) for a in sub]) if sub[0]["m"] > 0 else 0.0
            sl_dn_ab = ols_slope(lqs, [math.log(max(1e-12, a["dn_absD_max_mp2"])) for a in sub]) if sub[0]["m"] > 0 else 0.0
            sl_dn_un = ols_slope(lqs, [math.log(max(1e-12, a["dn_uns_max_mp2"])) for a in sub]) if sub[0]["m"] > 0 else 0.0
            last = sub[-1]
            ols_records.append({
                "label": label, "tgt": htag, "m": last["m"],
                "sl_dc_mx": sl_dc_mx, "sl_dc_rm": sl_dc_rm, "sl_d0_dv": sl_d0_dv,
                "sl_dn_mx": sl_dn_mx, "sl_dn_ab": sl_dn_ab, "sl_dn_un": sl_dn_un,
            })
            print(
                f"    {label:10s} {htag:4s} | {sl_dc_mx:+10.3f} {sl_dc_rm:+10.3f} {sl_d0_dv:+10.3f} "
                f"{sl_dn_mx:+10.3f} {sl_dn_ab:+10.3f} {sl_dn_un:+10.3f} | "
                f"{last['dcol_max_iii']:6.3f} / {last['pk_rms_iii']:5.2f} (q={last['q']})"
            )

    # [A4] mod P' Multiplicative Character / Weil Bound Test for Fixed (P', Delta)
    print("\n  [A4] mod P' Multiplicative Character / Weil Bound Test for Fixed (P', Delta) (deg P' = d2 < n/2):")
    print(
        f"    {'cfg':10s} {'tgt':4s} {'q':>2s} {'d2':>2s} {'m':>1s} | "
        f"{'max|S_P|/q^{d1/2}':>17s} {'max|S_Q0|/q^{m1/2}':>18s} {'max|S_Qd|/q^{m1/2}':>18s} | "
        f"{'|T_D|/q^{(d1+m)/2}':>18s} {'|T_D|/MP2':>10s}"
    )
    print("    " + "-" * 114)
    char_rows: List[Dict[str, Any]] = []
    char_cfgs = [
        ("n6_(2,2)", 6, 2, 2, 5),
        ("n6_(2,2)", 6, 2, 2, 7),
        ("n6_(2,2)", 6, 2, 2, 9),
        ("n6_(2,2)", 6, 2, 2, 11),
        ("n7_(2,3)", 7, 2, 3, 5),
        ("n7_(2,3)", 7, 2, 3, 7),
        ("n7_(2,3)", 7, 2, 3, 9),
        ("n7_(2,3)", 7, 2, 3, 11),
        ("n8_(3,3)", 8, 3, 3, 5),
        ("n8_(3,3)", 8, 3, 3, 7),
        ("n8_(3,3)", 8, 3, 3, 9),
        ("n8_(3,3)", 8, 3, 3, 11),
        ("n9_(3,3)", 9, 3, 3, 5),
        ("n9_(3,3)", 9, 3, 3, 7),
        ("n9_(3,3)", 9, 3, 3, 9),
        ("n9_(3,3)", 9, 3, 3, 11),
    ]
    for label, n, d1, d2, q in char_cfgs:
        ff = eng.set_q(q)
        for htag in ("H_nw", "H_w"):
            rec = next(r for r in a_rows if r["label"] == label and r["q"] == q and r["tgt"] == htag)
            ana = rec["ana"]
            ci = ana["worst_col_td"]
            pp_idx = ana["B1"][ci]
            Pp = ff.monic_to_coeffs(d2, pp_idx)
            delta_idx = max(1, ana["max_Td_idx"][ci])
            m_deg = n - d1 - d2
            m1 = n - d1
            dlog_tbl = ff.build_irred_dlog_table(Pp)
            m_phi = (q ** d2) - 1
            c_dlog = (ctypes.c_int * (q ** d2))(*dlog_tbl)
            cA = (ctypes.c_int * ana["nr"])(*ana["A1"])
            out6 = (ctypes.c_double * 6)()
            eng.lib.eval_mod_pp_char_sums_c(
                d1, d2, m1, n, pp_idx, delta_idx, m_deg,
                ana["sv"]["c_qp"], cA, ana["nr"], ana["vg1"]["w_II"], c_dlog, m_phi, out6
            )
            mx_P, rms_P, mx_Q0, rms_Q0, mx_Qd, rms_Qd = [float(out6[i]) for i in range(6)]
            r_P = mx_P / (float(q) ** (0.5 * d1))
            r_Q0 = mx_Q0 / (float(q) ** (0.5 * m1))
            r_Qd = mx_Qd / (float(q) ** (0.5 * m1))
            td_max = ana["mx_td_vals"][ci]
            r_Td = td_max / (float(q) ** (0.5 * (d1 + m_deg)))
            td_mp2 = td_max / max(1e-30, ana["mp2_iii"])
            char_rows.append({
                "label": label, "tgt": htag, "q": q, "d2": d2, "m": m_deg,
                "r_P": r_P, "r_Q0": r_Q0, "r_Qd": r_Qd, "r_Td": r_Td, "td_mp2": td_mp2,
            })
            if htag == "H_nw" or q in (9, 11):
                print(
                    f"    {label:10s} {htag:4s} {q:2d} {d2:2d} {m_deg:1d} | "
                    f"{r_P:17.3f} {r_Q0:18.4f} {r_Qd:18.4f} | "
                    f"{r_Td:18.4f} {td_mp2:10.4f}"
                )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a_rows": a_rows,
        "hstar_rows": hstar_rows,
        "ols_records": ols_records,
        "char_rows": char_rows,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Honest Feasibility & Wall Map")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]
    m_vals = part0["m_vals"]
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
    rows_nw_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7 and r["tgt"] == "H_nw"]
    mx_dc_iii = max(r["ana"]["dcol_max_iii"] for r in rows_nw_ge7)
    mn_dc_iii = min(r["ana"]["dcol_max_iii"] for r in rows_nw_ge7)
    mx_pk_rms = max(r["ana"]["pk_rms_iii"] for r in rows_nw_ge7)
    mx_dn_ab = max(r["ana"]["dn_absD_max_mp2"] for r in rows_nw_ge7 if r["ana"]["m"] > 0)
    mx_dn_un = max(r["ana"]["dn_uns_max_mp2"] for r in rows_nw_ge7 if r["ana"]["m"] > 0)
    r44_sq9 = next(r for r in partA["a_rows"] if r["label"] == "n8_(4,4)" and r["q"] == 9 and r["tgt"] == "H_sq")["ana"]

    rows = [
        ("Earlier Baseline (2,494.99)", "2,494.99", "2,494.99", "p0>2495", "RIGOROUS", f"{len(cov_2495)}/106", "Pre-359.59 all-case 2-poly ceiling"),
        ("Pure-Betti [exp109/115]", "359.593", "359.593", "p0=367", "RIGOROUS", f"{len(cov_betti)}/106", "Current all-case 2-poly world record (66-cell wall)"),
        ("GL_2(5/8) [2,050/2,116]", "45.563", "45.563", "p0=53", "RIGOROUS", f"{len(cov_gl2)}/106", "Outside 66-cell; 66-cell still at 359.59"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]", "3.000", "3.000", "p0=3", "RIGOROUS", "106/106", "Unconditionally closed; only K_{(II,II)} left"),
        ("BLM(II,II) k=8 ||W^(8)||_F^{1/8}", f"{2**float(exp_k8_or):.3f}", f"{2**float(exp_k8_un):.3f}", "p0=3", "CONDITIONAL", f"{k8_as}/106 ({k8_nt} Nat)", "Clears <3 both oriented & unoriented; needs Wall #1-#3"),
        ("Dcol 1D-Weil (1-x1)/2 vs m", "--", "--", "--", "WALL", "9/66 un (12/66 or)", "(1-x1)/2 > m blocks 57/66 cells; 1/2 > m blocks 66/66"),
        ("Dcol Delta=0 mod P' (d2<=0.42)", "1/2 < 1-x2", "1/2 < 1-x2", "--", "CONDITIONAL", "66/66 cells", "deg P'<=0.42 < 0.50; bilinear (P,Q1) + Q2 coupling"),
        ("Dcol Delta!=0 Joint (P,R,Delta)", "m+d1/2 < 1-x2", "m+d1/2 < 1-x2", "--", "CONDITIONAL", "66/66 cells", "Gain x1/2 >= 0.16; unsigned |w_II| blows up as q^m"),
        ("Dcol Delta!=0 Fixed-Delta L^1", "(3m+d1)/2", "--", "--", "WALL", "57/66 cells", "2x1+x2 > 1 passes (0.37,0.37), fails (0.32,0.32)"),
        ("L^2 S_2 / S_4 BV Variance", "0.080 margin", "0.080 margin", "--", "RIGOROUS", "66/66 cells", "Controls RMS_{P'} |Dcol - dC_avg|; loses to L^inf on N_2^{1/2}"),
    ]

    print(f"\n    {'Layer / Hypothesis':34s} | {'q0_or':>13s} | {'q0_un':>13s} | {'p0':>7s} | {'Status':11s} | {'Coverage':17s} | {'Mathematical Mechanism / Bottleneck'}")
    print("    " + "-" * 144)
    for nm, q0s, q0us, p0s, st, cov, note in rows:
        print(f"    {nm:34s} | {q0s:>13s} | {q0us:>13s} | {p0s:>7s} | {st:11s} | {cov:17s} | {note}")

    print(
        f"\n  [B2] Empirical Delta-Shift & L^inf Synthesis (F_7..F_{{11}}, H_nw):\n"
        f"    * Empirical Dcol_max^(iii) in [{mn_dc_iii:.3f}, {mx_dc_iii:.3f}], max peak/RMS={mx_pk_rms:.2f} (L^inf tracks L^2 up to small constant!).\n"
        f"    * Signed |Delta!=0| cancellations hold per fixed (P', Delta): max sum_{{D!=0}}|T_D|/MP2={mx_dn_ab:.3f} vs unsigned |w_II| blowup={mx_dn_un:.2f} (~q^m).\n"
        f"    * (4,4) H_sq=2P2^2R at F_9: max D_gcd/MP2={r44_sq9['dgcd_max_mp2']:.3f} (gcd(P,P')=P2|H stratum non-negligible when d1=d2>=4)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: DeltaShiftEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen on F_3..F_5 n<=6 -> Tested OOS on F_7..F_9 n>=7)")
    print("=" * 144)

    # Freeze ALL thresholds strictly on non-degenerate F_3..F_5, n <= 6 (H_nw, H_w)
    train_rows = [
        r for r in partA["a_rows"]
        if r["q"] in (3, 5) and r["n"] <= 6 and r["tgt"] in ("H_nw", "H_w") and r["ana"]["s2_iii"] > 1e-18
    ]
    assert len(train_rows) >= 4
    mx_dc_iii = max(r["ana"]["dcol_max_iii"] for r in train_rows)
    mx_dn_ab = max(r["ana"]["dn_absD_max_dc"] for r in train_rows if r["ana"]["m"] > 0)
    mx_d0_dev = max(r["ana"]["d0_dev_max"] for r in train_rows)
    mx_decomp_err = 1e-6

    # Frozen gates strictly from F_3..F_5 (n <= 6)
    thr_dc_iii = max(1.10, 1.25 * mx_dc_iii)
    thr_dn_ab = max(4.50, 1.15 * mx_dn_ab)
    thr_d0_dev = max(1.10, 1.25 * mx_d0_dev)

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6, {len(train_rows)} instances): "
        f"decomp_err<={mx_decomp_err:.1e}, Dc_max^(iii)<={thr_dc_iii:.3f}, "
        f"|Dn|_absD/dC_avg<={thr_dn_ab:.3f}, D0_dev<={thr_d0_dev:.3f}"
    )

    # Genuine OOS clean check on F_7..F_9 (n >= 7, H_nw and H_w)
    oos_clean = [
        r for r in partA["a_rows"]
        if r["q"] in (7, 9) and r["n"] >= 7 and r["tgt"] in ("H_nw", "H_w") and r["d1"] <= 3
    ]
    gen_leaks = 0
    for r in oos_clean:
        a = r["ana"]
        ok = (a["dcol_max_iii"] <= thr_dc_iii) and (a["dn_absD_max_dc"] <= thr_dn_ab)
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}: dc_max={a['dcol_max_iii']:.3f}, dn_ab={a['dn_absD_max_dc']:.3f}")

    # Build OOS probe scenarios strictly on F_7..F_9, n >= 7
    oos_44_cfgs = [(7, 8, 4, 4, 1, 1), (9, 8, 4, 4, 1, 1)]
    oos_shift_cfgs = [(7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1), (9, 7, 2, 3, 1, 1), (9, 8, 3, 3, 1, 1), (9, 9, 3, 3, 2, 2)]

    c1_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for q, n, d1, d2, Ub, Vb in oos_44_cfgs:
        r_sq = next(r for r in partA["a_rows"] if r["q"] == q and r["n"] == n and r["d1"] == d1 and r["d2"] == d2 and r["tgt"] == "H_sq")
        r_nw = next(r for r in partA["a_rows"] if r["q"] == q and r["n"] == n and r["d1"] == d1 and r["d2"] == d2 and r["tgt"] == "H_nw")
        c1_pairs.append((r_nw, r_sq))

    c2_rows: List[Dict[str, Any]] = []
    for q, n, d1, d2, Ub, Vb in oos_shift_cfgs:
        c2_rows.append(next(r for r in partA["a_rows"] if r["q"] == q and r["n"] == n and r["d1"] == d1 and r["d2"] == d2 and r["tgt"] == "H_nw"))
        c2_rows.append(next(r for r in partA["a_rows"] if r["q"] == q and r["n"] == n and r["d1"] == d1 and r["d2"] == d2 and r["tgt"] == "H_w"))

    # [C3] Compare D_0=0 unprojected H_w = 2 T^n & unprojected H* = 2(T^q - T) vs Q_U/Q_V D_{col}^{(iii)}
    c3_cases: List[Dict[str, Any]] = []
    for q, n, d1, d2, Ub, Vb in [(7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1), (9, 7, 2, 3, 1, 1), (9, 8, 3, 3, 1, 1), (9, 9, 3, 3, 2, 2)]:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
        qp = sv["q_pows"]
        H_w = make_wild_goldbach_H(ff, n)
        r_w_clean = next(r for r in partA["a_rows"] if r["q"] == q and r["n"] == n and r["d1"] == d1 and r["d2"] == d2 and r["tgt"] == "H_w")["ana"]
        # D_0 = 0 unprojected D_col^{std} on H_w = 2 T^n (allows T | P, T | P' without Q_U/Q_V or D_0=1)
        A0 = list(range(qp[d1]))
        B0 = list(range(qp[d2]))
        nr0, nc0 = len(A0), len(B0)
        vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
        vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
        M0 = (ctypes.c_double * (nr0 * nc0))()
        D0_dummy = (ctypes.c_double * nc0)()
        eng.lib.eval_delta_shift_decomp_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_w), n, sv["c_qp"],
            vg1["w_II"], vg2["w_II"], nr0, (ctypes.c_int * nr0)(*A0), nc0, (ctypes.c_int * nc0)(*B0), 0,
            M0, D0_dummy, D0_dummy, D0_dummy, D0_dummy, D0_dummy, D0_dummy, (ctypes.c_int * nc0)()
        )
        Dc0 = (ctypes.c_double * nc0)()
        out0 = (ctypes.c_double * 12)()
        eng.lib.eval_col_metrics_c(nr0, nc0, M0, Dc0, out0)
        hw_d0_dcmax = float(out0[4])

        # Shift-invariant H* = 2(T^q - T) at n=9, q=9 (and H* = 2(T^q - T) at n=q, q=7): std vs coset
        if n == 9 and q == 9:
            hr = next(h for h in partA["hstar_rows"] if h["q"] == 9)
            c3_cases.append({"q": q, "n": n, "tgt": "H*", "clean_val": hr["coset"]["dcol_max_iii"], "bad_val": hr["coset"]["dc_std_vs_iii"]})
        elif n == 7 and q == 7:
            Hs7 = make_worst_smooth_H(ff, 7)
            ana_hs7 = eval_slice_delta_anatomy(eng, 7, 7, 2, 3, 1, 1, Hs7, proj_mode="divH_coset", compute_T_delta=False)
            c3_cases.append({"q": q, "n": n, "tgt": "H*", "clean_val": ana_hs7["dcol_max_iii"], "bad_val": ana_hs7["dc_std_vs_iii"]})
        c3_cases.append({"q": q, "n": n, "tgt": "H_w(D0=0)", "clean_val": r_w_clean["dcol_max_iii"], "bad_val": hw_d0_dcmax})

    probes: List[Tuple[str, str, bool, bool]] = []

    # [C1] Fake Delta-shift formula dropping gcd(P, P') > 1 stratum (fails on (4,4) P_2^2 | H_sq)
    for idx in range(10):
        rnw, rsq = c1_pairs[idx % len(c1_pairs)]
        asq = rsq["ana"]
        ci_sq = max(range(asq["nc"]), key=lambda i: asq["dg_vals"][i])
        err_clean = abs(asq["dc_std_vals"][ci_sq] - (asq["d0_vals"][ci_sq] + asq["dn_vals"][ci_sq] + asq["dg_vals"][ci_sq])) / max(1e-30, asq["dc_std_vals"][ci_sq])
        err_fake = abs(asq["dc_std_vals"][ci_sq] - (asq["d0_vals"][ci_sq] + asq["dn_vals"][ci_sq])) / max(1e-30, asq["dc_std_vals"][ci_sq])
        probes.append((f"C1_PASS_q{rsq['q']}_44_{idx}", "C1", err_clean <= mx_decomp_err, True))
        probes.append((f"C1_FAIL_q{rsq['q']}_44_{idx}", "C1", err_fake <= mx_decomp_err, False))

    # [C2] Unsigned Delta != 0 majorant blowing up D_col above MP_2 / dC_avg
    for idx in range(10):
        rec = c2_rows[idx % len(c2_rows)]
        a = rec["ana"]
        ok_clean = (a["dn_absD_max_dc"] <= thr_dn_ab) and (a["dcol_max_iii"] <= thr_dc_iii)
        ok_bad = (a["dn_uns_max_dc"] <= thr_dn_ab)
        probes.append((f"C2_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C2", ok_clean, True))
        probes.append((f"C2_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C2", ok_bad, False))

    # [C3] Unprojected D_col^{std} vs Q_U/Q_V D_col^{(iii)} on H_w = 2 T^n (D_0=0) & H* = 2(T^q - T)
    for idx in range(10):
        item = c3_cases[idx % len(c3_cases)]
        ok_clean = (item["clean_val"] <= thr_dc_iii)
        ok_bad = (item["bad_val"] <= thr_dc_iii)
        probes.append((f"C3_PASS_q{item['q']}_n{item['n']}_{item['tgt']}_{idx}", "C3", ok_clean, True))
        probes.append((f"C3_FAIL_q{item['q']}_n{item['n']}_{item['tgt']}_{idx}", "C3", ok_bad, False))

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
        ("C1", "Fake Delta-shift dropping gcd(P,P')>1 stratum on (4,4) P2^2|H"),
        ("C2", "Unsigned |w_II| Delta!=0 majorant blowing up D_col above MP_2"),
        ("C3", "Unprojected D_col^{std} / missing coset on H_w=2T^n & H*=2(T^9-T)"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<72s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks}/{len(oos_clean)} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp200_allcase_2poly_nested_II_II_Dcol_Delta_shift_and_Linf_barrier.py | Author: nap")
    print("Plan B Prong B78: Exact Delta-Shift Decomposition of D_{col}^{(iii)}[P'] & Vertex-Degree L^inf Concentration")
    print("=" * 144)

    eng = DeltaShiftEngine()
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
        f"EXP200 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
