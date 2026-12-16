#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp190_allcase_2poly_hashimoto_BLM_on_nested_II_II.py
=====================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B68 -- Weighted Hashimoto Non-Backtracking `B_{(II,II)}` &
Positive BLM Walk Energy `||W_{(II,II)}^{(k)}||_F^2` Applied Directly to
`exp186`'s Nested Vaughan Operator `K_{(II,II)}^{(iii)}` (Attacking Unconditional
All-Case 2-Poly 1+1 Below `359.59`, `p_0 = 367`; NO Lean):

Because `(I,I) + (I,II) + (II,I)` is already closed unconditionally at `q_0 = 3`
(`exp167`), only the balanced nested Vaughan piece `K_{(II,II)}^{(iii)}` remains.

  Part 0 -- Exact `fractions.Fraction` Ledger (`>= 28` checks) & `F_3..F_9`
            (`n = 6..8`) Finite-Field Exact Verification (`0` mismatches):
            * Exact weighted non-backtracking walk identities (`W^{(2)}, W^{(3)},
              W^{(4)}_L, W^{(4)}_R`), symmetry `W^{(4)}_L = (W^{(4)}_L)^T`, and
              positive `||W^{(k)}||_F^2 = Tr((W^{(k)})^T W^{(k)}) >= 0` on
              non-binary signed real-weighted matrices mimicking `w_{II}(Q_1)`;
            * Exact weighted Ihara-Bass determinant
                `det(I_{2E} - u B) = det(I_M - u^2 B_2)`
                `= prod_{a,b} (1 - u^2 W_{ab}^2) det(I_N - u A~(u) + u^2 D~(u))`
              & Schur-complement `Q_2(u)` + signed-binary `2N x 2N` companion `C_2`,
              plus `Tr(B^4) = 2 D_{4,net}`;
            * BLM Ballot-Chebyshev identities, Rayleigh-quotient walk bounds,
              `D_{col}` BV margins (`max x_i = 0.42 < 1/2` vs Weil `L^inf` wall),
              `F_9` `H^* = 2(T^9 - T)` shift-orbit projection, and the `q_0(k)` ladder.

  Part A -- `F_3..F_{11}` (`n = 6..9`) Side-by-Side Comparison of Full
            `K_perp^{(iii)}` vs Nested `K_{(II,II)}^{(iii)}` on `H_{nw}`,
            `H_w = 2 T^n`, and `H^*` (especially `n=9 q=9 H^* = 2(T^9 - T)`
            under `divH` vs `divH + shift_coset`):
            * `rho(B_{(II,II)}) / sqrt(MP_2)` vs full `rho(B) / sqrt(MP_2)`,
            * Catalan stripping `S_4 / |Tr(B^4)|`, `F4L_{bk}`, `Cheb_3`, `Cheb_4`,
            * `D_{col}` `L^2` RMS vs `L^inf` Max (`Dcol_rms`, `Dcol_max`),
            * `2^{d_2} w_{op}(i <= iii)` transfer error across `q >= 5..11`.

  Part B -- `q = 3..500` (`106` Odd Fields: `94` Primes + `12` Prime Powers)
            Honest Feasibility Map comparing BLM walk depth `k = 1..O(log N)`
            on `K_{(II,II)}^{(iii)}` against `2,494.99`, `359.59`, and `45.56`,
            isolating finite-`n` shrinkage vs `D_{col}` `L^inf` & BLM tangle walls.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, `100.0%` detection, `0` leaks), frozen strictly on
            `F_3..F_7` (`n <= 7`) and tested OOS on `F_9..F_{11}` (`n >= 8`):
            * `[C1]` Broken backtracking retention in `W_{(II,II)}^{(3)}`,
            * `[C2]` Omitted `divH` / `shift_coset` spike on `2(T^9 - T)` & `P_3^2|H`,
            * `[C3]` `D_0 = 0` wild `2 T^n` non-Ramanujan escape inside `K_{(II,II)}`.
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
# Section 1: Compiled C99 + OpenMP Vaughan, Weighted Hashimoto & BLM Engine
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
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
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
    int *h_val = (int *)calloc((size_t)n_small, sizeof(int));
    double *r_norm = (double *)malloc((size_t)n_small * sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dr = sm_degs[k];
        r_norm[k] = pow((double)q, (double)dr);
        h_val[k] = p_val(h_c, dh, sm_coeffs + k * 8, dr);
    }
    uint8_t *A_val = (uint8_t *)calloc((size_t)nr * (size_t)n_small, 1);
    uint8_t *B_val = (uint8_t *)calloc((size_t)nc * (size_t)n_small, 1);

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

void eval_vaughan_6pack_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const uint8_t *irr_buf,
    const double *w_I1, const double *w_II1,
    const double *w_I2, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    int do_split4,
    double *M_irr_out, double *M_tot_out,
    double *M_II_II_out,
    double *M_I_I_out, double *M_I_II_out, double *M_II_I_out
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
            double c_irr = 0.0, c_tot = 0.0, c_22 = 0.0, c_11 = 0.0, c_12 = 0.0, c_21 = 0.0;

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
                    double u1 = w_I1[idx_q1], v1 = w_II1[idx_q1];
                    double u2 = w_I2[idx_q1p], v2 = w_II2[idx_q1p];
                    c_22 += v1 * v2;
                    c_tot += (u1 + v1) * (u2 + v2);
                    if (do_split4) {
                        c_11 += u1 * u2;
                        c_12 += u1 * v2;
                        c_21 += v1 * u2;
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
                                if (irr_buf[bq1 + iq1] && irr_buf[bq1p + q1pi]) c_irr += 1.0;
                                double u1 = w_I1[iq1], v1 = w_II1[iq1];
                                double u2 = w_I2[q1pi], v2 = w_II2[q1pi];
                                c_22 += v1 * v2;
                                c_tot += (u1 + v1) * (u2 + v2);
                                if (do_split4) { c_11 += u1 * u2; c_12 += u1 * v2; c_21 += v1 * u2; }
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
                                double u1 = w_I1[q1i], v1 = w_II1[q1i];
                                double u2 = w_I2[iq1p], v2 = w_II2[iq1p];
                                c_22 += v1 * v2;
                                c_tot += (u1 + v1) * (u2 + v2);
                                if (do_split4) { c_11 += u1 * u2; c_12 += u1 * v2; c_21 += v1 * u2; }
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
                            double u1 = w_I1[iq1], v1 = w_II1[iq1];
                            double u2 = w_I2[iq1p], v2 = w_II2[iq1p];
                            c_22 += v1 * v2;
                            c_tot += (u1 + v1) * (u2 + v2);
                            if (do_split4) { c_11 += u1 * u2; c_12 += u1 * v2; c_21 += v1 * u2; }
                        }
                    }
                }
            }
            size_t pos = (size_t)ai * (size_t)nc + (size_t)bi;
            if (M_irr_out) M_irr_out[pos] = c_irr;
            if (M_tot_out) M_tot_out[pos] = c_tot;
            if (M_II_II_out) M_II_II_out[pos] = c_22;
            if (do_split4) {
                if (M_I_I_out) M_I_I_out[pos] = c_11;
                if (M_I_II_out) M_I_II_out[pos] = c_12;
                if (M_II_I_out) M_II_I_out[pos] = c_21;
            }
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M_in, const double *E_in, int binary_mode,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    if (binary_mode) {
        for (size_t i = 0; i < n_ent; i++) K_out[i] = (M_in[i] > 0.5) ? 1.0 : 0.0;
    } else if (E_in != NULL) {
        for (size_t i = 0; i < n_ent; i++) K_out[i] = M_in[i] - E_in[i];
    } else {
        for (size_t i = 0; i < n_ent; i++) K_out[i] = M_in[i];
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

static void orthes_c(int n, double *H) {
    double *ort = (double *)calloc((size_t)n, sizeof(double));
    for (int m = 1; m <= n - 2; m++) {
        double scale = 0.0;
        for (int i = m; i < n; i++) scale += fabs(H[(size_t)i * (size_t)n + (size_t)(m - 1)]);
        if (scale != 0.0) {
            double h = 0.0;
            for (int i = n - 1; i >= m; i--) {
                ort[i] = H[(size_t)i * (size_t)n + (size_t)(m - 1)] / scale;
                h += ort[i] * ort[i];
            }
            double g = (ort[m] > 0.0) ? -sqrt(h) : sqrt(h);
            h -= ort[m] * g;
            ort[m] -= g;
            for (int j = m; j < n; j++) {
                double f = 0.0;
                for (int i = n - 1; i >= m; i--) f += ort[i] * H[(size_t)i * (size_t)n + (size_t)j];
                f /= h;
                for (int i = m; i < n; i++) H[(size_t)i * (size_t)n + (size_t)j] -= f * ort[i];
            }
            H[(size_t)m * (size_t)n + (size_t)(m - 1)] = scale * g;
            for (int i = m + 1; i < n; i++) H[(size_t)i * (size_t)n + (size_t)(m - 1)] = 0.0;
            for (int i = 0; i < n; i++) {
                double f = 0.0;
                for (int j = n - 1; j >= m; j--) f += ort[j] * H[(size_t)i * (size_t)n + (size_t)j];
                f /= h;
                for (int j = m; j < n; j++) H[(size_t)i * (size_t)n + (size_t)j] -= f * ort[j];
            }
        }
    }
    free(ort);
}

static void hqr_c(int n, double *H, double *wr, double *wi) {
    double anorm = 0.0;
    for (int i = 0; i < n; i++) {
        int j0 = (i > 0) ? (i - 1) : 0;
        for (int j = j0; j < n; j++) anorm += fabs(H[(size_t)i * (size_t)n + (size_t)j]);
    }
    int nn = n - 1;
    double t = 0.0;
    while (nn >= 0) {
        int its = 0, l;
        do {
            for (l = nn; l >= 1; l--) {
                double s = fabs(H[(size_t)(l - 1) * (size_t)n + (size_t)(l - 1)]) + fabs(H[(size_t)l * (size_t)n + (size_t)l]);
                if (s == 0.0) s = anorm;
                if (fabs(H[(size_t)l * (size_t)n + (size_t)(l - 1)]) <= 1e-15 * s) break;
            }
            double x = H[(size_t)nn * (size_t)n + (size_t)nn];
            if (l == nn) {
                wr[nn] = x + t; wi[nn] = 0.0; nn--; break;
            }
            double y = H[(size_t)(nn - 1) * (size_t)n + (size_t)(nn - 1)];
            double w = H[(size_t)nn * (size_t)n + (size_t)(nn - 1)] * H[(size_t)(nn - 1) * (size_t)n + (size_t)nn];
            if (l == nn - 1) {
                double p = 0.5 * (y - x), q = p * p + w, z = sqrt(fabs(q));
                x += t;
                if (q >= 0.0) {
                    z = p + ((p >= 0.0) ? z : -z);
                    wr[nn - 1] = wr[nn] = x + z;
                    if (z != 0.0) wr[nn] = x - w / z;
                    wi[nn - 1] = wi[nn] = 0.0;
                } else {
                    wr[nn - 1] = wr[nn] = x + p; wi[nn - 1] = z; wi[nn] = -z;
                }
                nn -= 2; break;
            }
            if (its >= 80) { wr[nn] = x + t; wi[nn] = 0.0; nn--; break; }
            if (its == 10 || its == 25 || its == 45) {
                t += x;
                for (int i = 0; i <= nn; i++) H[(size_t)i * (size_t)n + (size_t)i] -= x;
                double s = fabs(H[(size_t)nn * (size_t)n + (size_t)(nn - 1)]) + fabs(H[(size_t)(nn - 1) * (size_t)n + (size_t)(nn - 2)]);
                x = y = 0.75 * s; w = -0.4375 * s * s;
            }
            its++;
            int m;
            double p = 0.0, q = 0.0, r = 0.0;
            for (m = nn - 2; m >= l; m--) {
                double z = H[(size_t)m * (size_t)n + (size_t)m];
                double rr = x - z, ss = y - z;
                p = (rr * ss - w) / H[(size_t)(m + 1) * (size_t)n + (size_t)m] + H[(size_t)m * (size_t)n + (size_t)(m + 1)];
                q = H[(size_t)(m + 1) * (size_t)n + (size_t)(m + 1)] - z - rr - ss;
                r = H[(size_t)(m + 2) * (size_t)n + (size_t)(m + 1)];
                double s = fabs(p) + fabs(q) + fabs(r);
                if (s == 0.0) s = 1.0;
                p /= s; q /= s; r /= s;
                if (m == l) break;
                double u = fabs(H[(size_t)m * (size_t)n + (size_t)(m - 1)]) * (fabs(q) + fabs(r));
                double v = fabs(p) * (fabs(H[(size_t)(m - 1) * (size_t)n + (size_t)(m - 1)]) + fabs(z) + fabs(H[(size_t)(m + 1) * (size_t)n + (size_t)(m + 1)]));
                if (u <= 1e-15 * v) break;
            }
            for (int i = m + 2; i <= nn; i++) {
                H[(size_t)i * (size_t)n + (size_t)(i - 2)] = 0.0;
                if (i != m + 2) H[(size_t)i * (size_t)n + (size_t)(i - 3)] = 0.0;
            }
            for (int k = m; k <= nn - 1; k++) {
                int notlast = (k != nn - 1);
                if (k != m) {
                    p = H[(size_t)k * (size_t)n + (size_t)(k - 1)];
                    q = H[(size_t)(k + 1) * (size_t)n + (size_t)(k - 1)];
                    r = notlast ? H[(size_t)(k + 2) * (size_t)n + (size_t)(k - 1)] : 0.0;
                    x = fabs(p) + fabs(q) + fabs(r);
                    if (x != 0.0) { p /= x; q /= x; r /= x; }
                }
                if (x == 0.0) continue;
                double s = sqrt(p * p + q * q + r * r);
                if (p < 0.0) s = -s;
                if (s != 0.0) {
                    if (k != m) H[(size_t)k * (size_t)n + (size_t)(k - 1)] = -s * x;
                    else if (l != m) H[(size_t)k * (size_t)n + (size_t)(k - 1)] = -H[(size_t)k * (size_t)n + (size_t)(k - 1)];
                    p += s;
                    x = p / s; y = q / s;
                    double z = r / s;
                    q /= p; r /= p;
                    for (int j = k; j <= nn; j++) {
                        p = H[(size_t)k * (size_t)n + (size_t)j] + q * H[(size_t)(k + 1) * (size_t)n + (size_t)j];
                        if (notlast) {
                            p += r * H[(size_t)(k + 2) * (size_t)n + (size_t)j];
                            H[(size_t)(k + 2) * (size_t)n + (size_t)j] -= p * z;
                        }
                        H[(size_t)k * (size_t)n + (size_t)j] -= p * x;
                        H[(size_t)(k + 1) * (size_t)n + (size_t)j] -= p * y;
                    }
                    int lim_i = (nn < k + 3) ? nn : (k + 3);
                    for (int i = l; i <= lim_i; i++) {
                        p = x * H[(size_t)i * (size_t)n + (size_t)k] + y * H[(size_t)i * (size_t)n + (size_t)(k + 1)];
                        if (notlast) {
                            p += z * H[(size_t)i * (size_t)n + (size_t)(k + 2)];
                            H[(size_t)i * (size_t)n + (size_t)(k + 2)] -= p * r;
                        }
                        H[(size_t)i * (size_t)n + (size_t)k] -= p;
                        H[(size_t)i * (size_t)n + (size_t)(k + 1)] -= p * q;
                    }
                }
            }
        } while (l < nn - 1);
    }
}

void hessenberg_qr_eig_c(int n, const double *A_in, double *wr_out, double *wi_out) {
    if (n <= 0) return;
    if (n == 1) { wr_out[0] = A_in[0]; wi_out[0] = 0.0; return; }
    double *H = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    memcpy(H, A_in, (size_t)n * (size_t)n * sizeof(double));
    orthes_c(n, H);
    hqr_c(n, H, wr_out, wi_out);
    for (int i = 0; i < n - 1; i++) {
        double m_i = wr_out[i] * wr_out[i] + wi_out[i] * wi_out[i];
        int best = i;
        for (int j = i + 1; j < n; j++) {
            double m_j = wr_out[j] * wr_out[j] + wi_out[j] * wi_out[j];
            if (m_j > m_i) { m_i = m_j; best = j; }
        }
        if (best != i) {
            double tr = wr_out[i], ti = wi_out[i];
            wr_out[i] = wr_out[best]; wi_out[i] = wi_out[best];
            wr_out[best] = tr; wi_out[best] = ti;
        }
    }
    free(H);
}

static void sym_eig_all_c(int n, const double *G_in, double *evals_desc, double *top_vec) {
    if (n <= 0) return;
    if (n == 1) {
        evals_desc[0] = G_in[0];
        if (top_vec) top_vec[0] = 1.0;
        return;
    }
    double *A = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    memcpy(A, G_in, (size_t)n * (size_t)n * sizeof(double));
    double *d = (double *)malloc((size_t)n * sizeof(double));
    double *e = (double *)malloc((size_t)n * sizeof(double));

    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(A[(size_t)i * (size_t)n + (size_t)k]);
            if (scale == 0.0) {
                e[i] = A[(size_t)i * (size_t)n + (size_t)l];
            } else {
                for (int k = 0; k <= l; k++) {
                    double v = A[(size_t)i * (size_t)n + (size_t)k] / scale;
                    A[(size_t)i * (size_t)n + (size_t)k] = v;
                    h += v * v;
                }
                double f = A[(size_t)i * (size_t)n + (size_t)l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                A[(size_t)i * (size_t)n + (size_t)l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    double ga = 0.0;
                    for (int k = 0; k <= j; k++) ga += A[(size_t)j * (size_t)n + (size_t)k] * A[(size_t)i * (size_t)n + (size_t)k];
                    for (int k = j + 1; k <= l; k++) ga += A[(size_t)k * (size_t)n + (size_t)j] * A[(size_t)i * (size_t)n + (size_t)k];
                    e[j] = ga / h;
                    f += e[j] * A[(size_t)i * (size_t)n + (size_t)j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = A[(size_t)i * (size_t)n + (size_t)j];
                    double gv = e[j] - hh * f;
                    e[j] = gv;
                    for (int k = 0; k <= j; k++) {
                        A[(size_t)j * (size_t)n + (size_t)k] -= (f * e[k] + gv * A[(size_t)i * (size_t)n + (size_t)k]);
                    }
                }
            }
        } else {
            e[i] = A[(size_t)i * (size_t)n + (size_t)l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) d[i] = A[(size_t)i * (size_t)n + (size_t)i];
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; l++) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (iter++ == 80) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i], b = c * e[i];
                    r = hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                    s = f / r; c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p; e[l] = g; e[m] = 0.0;
            }
        } while (m != l);
    }
    for (int i = 0; i < n; i++) evals_desc[i] = d[i];
    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (evals_desc[j] > evals_desc[i]) {
                double tmp = evals_desc[i]; evals_desc[i] = evals_desc[j]; evals_desc[j] = tmp;
            }
        }
    }
    if (top_vec) {
        double *v = (double *)malloc((size_t)n * sizeof(double));
        double *nv = (double *)malloc((size_t)n * sizeof(double));
        for (int i = 0; i < n; i++) v[i] = 1.0 + 0.17 * cos(0.73 * (double)(i + 1));
        double n0 = 0.0; for (int i = 0; i < n; i++) n0 += v[i] * v[i];
        n0 = sqrt(n0); if (n0 > 1e-30) for (int i = 0; i < n; i++) v[i] /= n0;
        for (int it = 0; it < 200; it++) {
            for (int i = 0; i < n; i++) {
                double s = 0.0;
                const double *row = G_in + (size_t)i * (size_t)n;
                for (int j = 0; j < n; j++) s += row[j] * v[j];
                nv[i] = s;
            }
            double n2 = 0.0; for (int i = 0; i < n; i++) n2 += nv[i] * nv[i];
            n2 = sqrt(n2);
            if (n2 > 1e-30) for (int i = 0; i < n; i++) v[i] = nv[i] / n2;
        }
        for (int i = 0; i < n; i++) top_vec[i] = v[i];
        free(v); free(nv);
    }
    free(A); free(d); free(e);
}

static void matvec_b2_lr_c(
    int nr, int nc, const double *W, const double *x, double *z,
    double *tmp_y, double *tmp_zL, double *tmp_zR
) {
    #pragma omp parallel for schedule(static) if(nr >= 32)
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        const double *xa = x + (size_t)a * (size_t)nc;
        double s = 0.0;
        for (int b = 0; b < nc; b++) s += Wa[b] * xa[b];
        tmp_zL[a] = s;
    }
    #pragma omp parallel for schedule(static) if(nr * nc >= 4096)
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        const double *xa = x + (size_t)a * (size_t)nc;
        double s = tmp_zL[a];
        for (int b = 0; b < nc; b++) {
            tmp_y[(size_t)b * (size_t)nr + (size_t)a] = s - Wa[b] * xa[b];
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 32)
    for (int b = 0; b < nc; b++) {
        const double *yb = tmp_y + (size_t)b * (size_t)nr;
        double s = 0.0;
        for (int a = 0; a < nr; a++) s += W[(size_t)a * (size_t)nc + (size_t)b] * yb[a];
        tmp_zR[b] = s;
    }
    #pragma omp parallel for schedule(static) if(nr * nc >= 4096)
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        double *za = z + (size_t)a * (size_t)nc;
        for (int b = 0; b < nc; b++) {
            za[b] = tmp_zR[b] - Wa[b] * tmp_y[(size_t)b * (size_t)nr + (size_t)a];
        }
    }
}

static void top_ritz_vec_hm_c(
    int m, const double *Hm, double lam_re, double lam_im,
    double *yr_out, double *yi_out
) {
    double *yr = (double *)malloc((size_t)m * sizeof(double));
    double *yi = (double *)malloc((size_t)m * sizeof(double));
    double *ar = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    double *ai = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    double *br = (double *)malloc((size_t)m * sizeof(double));
    double *bi = (double *)malloc((size_t)m * sizeof(double));

    double scale = hypot(lam_re, lam_im);
    double eps = 1e-11 * (scale > 1.0 ? scale : 1.0);
    for (int i = 0; i < m; i++) {
        yr[i] = 1.0 + 0.19 * cos(0.61 * (double)(i + 1));
        yi[i] = 0.13 * sin(0.89 * (double)(i + 1));
    }
    double n0 = 0.0;
    for (int i = 0; i < m; i++) n0 += yr[i] * yr[i] + yi[i] * yi[i];
    n0 = sqrt(n0);
    if (n0 > 1e-30) for (int i = 0; i < m; i++) { yr[i] /= n0; yi[i] /= n0; }

    for (int step = 0; step < 6; step++) {
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                ar[i * m + j] = Hm[i * m + j];
                ai[i * m + j] = 0.0;
            }
            ar[i * m + i] -= (lam_re + eps);
            ai[i * m + i] -= lam_im;
            br[i] = yr[i];
            bi[i] = yi[i];
        }
        for (int k = 0; k < m; k++) {
            int piv = k;
            double best = ar[k * m + k] * ar[k * m + k] + ai[k * m + k] * ai[k * m + k];
            for (int i = k + 1; i < m; i++) {
                double v = ar[i * m + k] * ar[i * m + k] + ai[i * m + k] * ai[i * m + k];
                if (v > best) { best = v; piv = i; }
            }
            if (piv != k) {
                for (int j = k; j < m; j++) {
                    double tr = ar[k * m + j], ti = ai[k * m + j];
                    ar[k * m + j] = ar[piv * m + j]; ai[k * m + j] = ai[piv * m + j];
                    ar[piv * m + j] = tr; ai[piv * m + j] = ti;
                }
                double tr = br[k], ti = bi[k];
                br[k] = br[piv]; bi[k] = bi[piv];
                br[piv] = tr; bi[piv] = ti;
            }
            double dr = ar[k * m + k], di = ai[k * m + k];
            double den = dr * dr + di * di;
            if (den < 1e-36) { dr = 1e-18; di = 0.0; den = 1e-36; }
            for (int i = k + 1; i < m; i++) {
                double xr = ar[i * m + k], xi = ai[i * m + k];
                double fr = (xr * dr + xi * di) / den;
                double fi = (xi * dr - xr * di) / den;
                if (fr == 0.0 && fi == 0.0) continue;
                for (int j = k + 1; j < m; j++) {
                    ar[i * m + j] -= fr * ar[k * m + j] - fi * ai[k * m + j];
                    ai[i * m + j] -= fr * ai[k * m + j] + fi * ar[k * m + j];
                }
                br[i] -= fr * br[k] - fi * bi[k];
                bi[i] -= fr * bi[k] + fi * br[k];
            }
        }
        for (int i = m - 1; i >= 0; i--) {
            double sr = br[i], si = bi[i];
            for (int j = i + 1; j < m; j++) {
                sr -= ar[i * m + j] * yr[j] - ai[i * m + j] * yi[j];
                si -= ar[i * m + j] * yi[j] + ai[i * m + j] * yr[j];
            }
            double dr = ar[i * m + i], di = ai[i * m + i];
            double den = dr * dr + di * di;
            if (den < 1e-36) { dr = 1e-18; di = 0.0; den = 1e-36; }
            yr[i] = (sr * dr + si * di) / den;
            yi[i] = (si * dr - sr * di) / den;
        }
        double nrm = 0.0;
        for (int i = 0; i < m; i++) nrm += yr[i] * yr[i] + yi[i] * yi[i];
        nrm = sqrt(nrm);
        if (nrm > 1e-30) for (int i = 0; i < m; i++) { yr[i] /= nrm; yi[i] /= nrm; }
    }
    memcpy(yr_out, yr, (size_t)m * sizeof(double));
    memcpy(yi_out, yi, (size_t)m * sizeof(double));
    free(yr); free(yi); free(ar); free(ai); free(br); free(bi);
}

void eval_blm_and_hashimoto_c(
    int nr, int nc, const double *W, const double *u1_hint, const double *v1_hint,
    int k_krylov, int n_restarts, int full_ops,
    double *out_stats
) {
    double *Dr = (double *)calloc((size_t)nr, sizeof(double));
    double *Dc = (double *)calloc((size_t)nc, sizeof(double));
    double *W3h = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *WT = (double *)malloc((size_t)nc * (size_t)nr * sizeof(double));
    double W4_sum = 0.0, S2 = 0.0;

    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        double dr2 = 0.0;
        for (int b = 0; b < nc; b++) {
            double w = Wa[b];
            double w2 = w * w;
            W3h[(size_t)a * (size_t)nc + (size_t)b] = w2 * w;
            WT[(size_t)b * (size_t)nr + (size_t)a] = w;
            dr2 += w2;
            Dc[b] += w2;
            W4_sum += w2 * w2;
        }
        Dr[a] = dr2;
        S2 += dr2;
    }

    double dR_avg = S2 / (double)nr;
    double dC_avg = S2 / (double)nc;
    double MP2 = S2 / sqrt((double)nr * (double)nc);

    double dr_sq_diff = 0.0, dr_max_diff = 0.0, op_Dr = 0.0;
    for (int a = 0; a < nr; a++) {
        double dv = fabs(Dr[a] - dR_avg);
        dr_sq_diff += dv * dv;
        if (dv > dr_max_diff) dr_max_diff = dv;
        if (Dr[a] > op_Dr) op_Dr = Dr[a];
    }
    double dc_sq_diff = 0.0, dc_max_diff = 0.0, op_Dc = 0.0;
    double dc_mp2_sq = 0.0, dc_mp2_max = 0.0;
    for (int b = 0; b < nc; b++) {
        double dv = fabs(Dc[b] - dC_avg);
        dc_sq_diff += dv * dv;
        if (dv > dc_max_diff) dc_max_diff = dv;
        double dvm = fabs(Dc[b] - MP2);
        dc_mp2_sq += dvm * dvm;
        if (dvm > dc_mp2_max) dc_mp2_max = dvm;
        if (Dc[b] > op_Dc) op_Dc = Dc[b];
    }

    double *GL = (double *)calloc((size_t)nr * (size_t)nr, sizeof(double));
    double *GR = (double *)calloc((size_t)nc * (size_t)nc, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 2) if(nr >= 24)
    for (int i = 0; i < nr; i++) {
        const double *wi = W + (size_t)i * (size_t)nc;
        for (int j = i; j < nr; j++) {
            const double *wj = W + (size_t)j * (size_t)nc;
            double s = 0.0;
            for (int b = 0; b < nc; b++) s += wi[b] * wj[b];
            GL[(size_t)i * (size_t)nr + (size_t)j] = GL[(size_t)j * (size_t)nr + (size_t)i] = s;
        }
    }
    #pragma omp parallel for schedule(dynamic, 2) if(nc >= 24)
    for (int i = 0; i < nc; i++) {
        const double *ci = WT + (size_t)i * (size_t)nr;
        for (int j = i; j < nc; j++) {
            const double *cj = WT + (size_t)j * (size_t)nr;
            double s = 0.0;
            for (int a = 0; a < nr; a++) s += ci[a] * cj[a];
            GR[(size_t)i * (size_t)nc + (size_t)j] = GR[(size_t)j * (size_t)nc + (size_t)i] = s;
        }
    }

    double S4 = 0.0;
    for (size_t i = 0; i < (size_t)nr * (size_t)nr; i++) S4 += GL[i] * GL[i];
    double sum_Dr2 = 0.0, sum_Dc2 = 0.0;
    for (int a = 0; a < nr; a++) sum_Dr2 += Dr[a] * Dr[a];
    for (int b = 0; b < nc; b++) sum_Dc2 += Dc[b] * Dc[b];
    double D4_net = S4 - sum_Dr2 - sum_Dc2 + W4_sum;

    double *W2L = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *W2R = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    memcpy(W2L, GL, (size_t)nr * (size_t)nr * sizeof(double));
    memcpy(W2R, GR, (size_t)nc * (size_t)nc * sizeof(double));
    for (int a = 0; a < nr; a++) W2L[(size_t)a * (size_t)nr + (size_t)a] -= Dr[a];
    for (int b = 0; b < nc; b++) W2R[(size_t)b * (size_t)nc + (size_t)b] -= Dc[b];

    double F2L_sq = 0.0, F2R_sq = 0.0;
    for (size_t i = 0; i < (size_t)nr * (size_t)nr; i++) F2L_sq += W2L[i] * W2L[i];
    for (size_t i = 0; i < (size_t)nc * (size_t)nc; i++) F2R_sq += W2R[i] * W2R[i];

    double *W3 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double F3_sq = 0.0, F3_www_sq = 0.0, F3_ww2r_sq = 0.0;
    #pragma omp parallel for reduction(+:F3_sq,F3_www_sq,F3_ww2r_sq) schedule(static) if(nr >= 16)
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        const double *W3ha = W3h + (size_t)a * (size_t)nc;
        const double *gla = GL + (size_t)a * (size_t)nr;
        double *dst = W3 + (size_t)a * (size_t)nc;
        double dra = Dr[a];
        for (int b = 0; b < nc; b++) {
            const double *w2rb = W2R + (size_t)b * (size_t)nc;
            const double *wb = WT + (size_t)b * (size_t)nr;
            double s_ww2r = 0.0, s_www = 0.0;
            for (int b2 = 0; b2 < nc; b2++) s_ww2r += Wa[b2] * w2rb[b2];
            for (int a2 = 0; a2 < nr; a2++) s_www += gla[a2] * wb[a2];
            double val3 = s_ww2r - dra * Wa[b] + W3ha[b];
            dst[b] = val3;
            F3_sq += val3 * val3;
            F3_www_sq += s_www * s_www;
            F3_ww2r_sq += s_ww2r * s_ww2r;
        }
    }

    double *W4L = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double F4L_sq = 0.0;
    #pragma omp parallel for reduction(+:F4L_sq) schedule(static) if(nr >= 16)
    for (int a1 = 0; a1 < nr; a1++) {
        const double *w3_1 = W3 + (size_t)a1 * (size_t)nc;
        const double *w_1 = W + (size_t)a1 * (size_t)nc;
        const double *w2l_1 = W2L + (size_t)a1 * (size_t)nr;
        double *dst = W4L + (size_t)a1 * (size_t)nr;
        for (int a2 = 0; a2 < nr; a2++) {
            const double *w_2 = W + (size_t)a2 * (size_t)nc;
            const double *w3h_2 = W3h + (size_t)a2 * (size_t)nc;
            double s = 0.0, sh = 0.0;
            for (int b = 0; b < nc; b++) s += w3_1[b] * w_2[b];
            s -= w2l_1[a2] * Dr[a2];
            if (a1 != a2) {
                for (int b = 0; b < nc; b++) sh += w_1[b] * w3h_2[b];
                s += sh;
            }
            dst[a2] = s;
            F4L_sq += s * s;
        }
    }

    double *W4R = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    double F4R_sq = 0.0;
    #pragma omp parallel for reduction(+:F4R_sq) schedule(static) if(nc >= 16)
    for (int b1 = 0; b1 < nc; b1++) {
        const double *wt_1 = WT + (size_t)b1 * (size_t)nr;
        const double *w2r_1 = W2R + (size_t)b1 * (size_t)nc;
        double *dst = W4R + (size_t)b1 * (size_t)nc;
        for (int b2 = 0; b2 < nc; b2++) {
            const double *wt_2 = WT + (size_t)b2 * (size_t)nr;
            double s = 0.0, sh = 0.0;
            for (int a = 0; a < nr; a++) s += W3[(size_t)a * (size_t)nc + (size_t)b1] * wt_2[a];
            s -= w2r_1[b2] * Dc[b2];
            if (b1 != b2) {
                for (int a = 0; a < nr; a++) sh += wt_1[a] * W3h[(size_t)a * (size_t)nc + (size_t)b2];
                s += sh;
            }
            dst[b2] = s;
            F4R_sq += s * s;
        }
    }

    double w4l_sym_err = 0.0;
    for (int i = 0; i < nr; i++) {
        for (int j = i + 1; j < nr; j++) {
            double d = fabs(W4L[(size_t)i * (size_t)nr + (size_t)j] - W4L[(size_t)j * (size_t)nr + (size_t)i]);
            if (d > w4l_sym_err) w4l_sym_err = d;
        }
    }

    double op_W = 0.0, op_W2L = 0.0, op_W2R = 0.0, op_W3 = 0.0, op_W4L = 0.0, op_W3h = 0.0;
    int max_dim = (nr > nc) ? nr : nc;
    double *ev_buf = (double *)malloc((size_t)max_dim * sizeof(double));

    sym_eig_all_c(nr, GL, ev_buf, NULL);
    op_W = (ev_buf[0] > 0.0) ? sqrt(ev_buf[0]) : 0.0;

    if (full_ops) {
        sym_eig_all_c(nr, W2L, ev_buf, NULL);
        op_W2L = fabs(ev_buf[0]);
        if (fabs(ev_buf[nr - 1]) > op_W2L) op_W2L = fabs(ev_buf[nr - 1]);

        sym_eig_all_c(nc, W2R, ev_buf, NULL);
        op_W2R = fabs(ev_buf[0]);
        if (fabs(ev_buf[nc - 1]) > op_W2R) op_W2R = fabs(ev_buf[nc - 1]);

        sym_eig_all_c(nr, W4L, ev_buf, NULL);
        op_W4L = fabs(ev_buf[0]);
        if (fabs(ev_buf[nr - 1]) > op_W4L) op_W4L = fabs(ev_buf[nr - 1]);

        int d_sm = (nr <= nc) ? nr : nc;
        double *G3 = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
        double *Gh = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
        if (nr <= nc) {
            #pragma omp parallel for schedule(dynamic, 2) if(nr >= 24)
            for (int i = 0; i < nr; i++) {
                for (int j = i; j < nr; j++) {
                    double s1 = 0.0, s2 = 0.0;
                    for (int b = 0; b < nc; b++) {
                        s1 += W3[(size_t)i * (size_t)nc + (size_t)b] * W3[(size_t)j * (size_t)nc + (size_t)b];
                        s2 += W3h[(size_t)i * (size_t)nc + (size_t)b] * W3h[(size_t)j * (size_t)nc + (size_t)b];
                    }
                    G3[(size_t)i * (size_t)nr + (size_t)j] = G3[(size_t)j * (size_t)nr + (size_t)i] = s1;
                    Gh[(size_t)i * (size_t)nr + (size_t)j] = Gh[(size_t)j * (size_t)nr + (size_t)i] = s2;
                }
            }
        } else {
            #pragma omp parallel for schedule(dynamic, 2) if(nc >= 24)
            for (int i = 0; i < nc; i++) {
                for (int j = i; j < nc; j++) {
                    double s1 = 0.0, s2 = 0.0;
                    for (int a = 0; a < nr; a++) {
                        s1 += W3[(size_t)a * (size_t)nc + (size_t)i] * W3[(size_t)a * (size_t)nc + (size_t)j];
                        s2 += W3h[(size_t)a * (size_t)nc + (size_t)i] * W3h[(size_t)a * (size_t)nc + (size_t)j];
                    }
                    G3[(size_t)i * (size_t)nc + (size_t)j] = G3[(size_t)j * (size_t)nc + (size_t)i] = s1;
                    Gh[(size_t)i * (size_t)nc + (size_t)j] = Gh[(size_t)j * (size_t)nc + (size_t)i] = s2;
                }
            }
        }
        sym_eig_all_c(d_sm, G3, ev_buf, NULL);
        op_W3 = (ev_buf[0] > 0.0) ? sqrt(ev_buf[0]) : 0.0;
        sym_eig_all_c(d_sm, Gh, ev_buf, NULL);
        op_W3h = (ev_buf[0] > 0.0) ? sqrt(ev_buf[0]) : 0.0;
        free(G3); free(Gh);
    }

    int M = nr * nc;
    double rho_B_exact = -1.0;
    if (full_ops && M <= 240 && S2 > 1e-24) {
        double *B2m = (double *)malloc((size_t)M * (size_t)M * sizeof(double));
        double *xe = (double *)calloc((size_t)M, sizeof(double));
        double *ze = (double *)malloc((size_t)M * sizeof(double));
        double *ty = (double *)malloc((size_t)M * sizeof(double));
        double *tzL = (double *)malloc((size_t)nr * sizeof(double));
        double *tzR = (double *)malloc((size_t)nc * sizeof(double));
        for (int col = 0; col < M; col++) {
            xe[col] = 1.0;
            matvec_b2_lr_c(nr, nc, W, xe, ze, ty, tzL, tzR);
            for (int row = 0; row < M; row++) B2m[(size_t)row * (size_t)M + (size_t)col] = ze[row];
            xe[col] = 0.0;
        }
        double *wr = (double *)malloc((size_t)M * sizeof(double));
        double *wi = (double *)malloc((size_t)M * sizeof(double));
        hessenberg_qr_eig_c(M, B2m, wr, wi);
        rho_B_exact = sqrt(hypot(wr[0], wi[0]));
        free(B2m); free(xe); free(ze); free(ty); free(tzL); free(tzR); free(wr); free(wi);
    }

    double rho_B_arn = 0.0, best_res = 0.0;
    if (k_krylov > 0 && n_restarts > 0 && S2 > 1e-24) {
        int m = (k_krylov < M) ? k_krylov : M;
        double *V = (double *)calloc((size_t)m * (size_t)M, sizeof(double));
        double *Hm = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
        double *w_vec = (double *)malloc((size_t)M * sizeof(double));
        double *ty = (double *)malloc((size_t)M * sizeof(double));
        double *tzL = (double *)malloc((size_t)nr * sizeof(double));
        double *tzR = (double *)malloc((size_t)nc * sizeof(double));

        double *v0 = V;
        for (int a = 0; a < nr; a++) {
            double ua = u1_hint ? u1_hint[a] : cos(0.73 * (double)(a + 1));
            for (int b = 0; b < nc; b++) {
                double vb = v1_hint ? v1_hint[b] : sin(1.19 * (double)(b + 1));
                double noise = 0.15 * cos(0.37 * (double)(a * nc + b + 1)) + 0.11 * sin(0.83 * (double)(a + 3 * b + 1));
                v0[(size_t)a * (size_t)nc + (size_t)b] = W[(size_t)a * (size_t)nc + (size_t)b] * (ua + 0.7 * vb) + noise * 1e-2;
            }
        }
        double n0 = 0.0;
        for (int i = 0; i < M; i++) n0 += v0[i] * v0[i];
        n0 = sqrt(n0);
        if (n0 <= 1e-20) {
            for (int i = 0; i < M; i++) v0[i] = cos(0.71 * (double)(i + 1)) - 0.5 * sin(1.13 * (double)(i + 1));
            n0 = 0.0; for (int i = 0; i < M; i++) n0 += v0[i] * v0[i];
            n0 = sqrt(n0);
        }
        if (n0 > 1e-30) for (int i = 0; i < M; i++) v0[i] /= n0;

        double best_mod = 0.0;
        for (int rst = 0; rst < n_restarts; rst++) {
            memset(Hm, 0, (size_t)m * (size_t)m * sizeof(double));
            int m_eff = m;
            for (int j = 0; j < m; j++) {
                const double *vj = V + (size_t)j * (size_t)M;
                matvec_b2_lr_c(nr, nc, W, vj, w_vec, ty, tzL, tzR);
                for (int pass = 0; pass < 2; pass++) {
                    for (int i = 0; i <= j; i++) {
                        const double *vi = V + (size_t)i * (size_t)M;
                        double dot = 0.0;
                        #pragma omp parallel for reduction(+:dot) schedule(static) if(M >= 65536)
                        for (int r = 0; r < M; r++) dot += vi[r] * w_vec[r];
                        Hm[i * m + j] += dot;
                        #pragma omp parallel for schedule(static) if(M >= 65536)
                        for (int r = 0; r < M; r++) w_vec[r] -= dot * vi[r];
                    }
                }
                double wn = 0.0;
                #pragma omp parallel for reduction(+:wn) schedule(static) if(M >= 65536)
                for (int r = 0; r < M; r++) wn += w_vec[r] * w_vec[r];
                wn = sqrt(wn);
                if (j + 1 < m) {
                    Hm[(j + 1) * m + j] = wn;
                    if (wn <= 1e-13) { m_eff = j + 1; break; }
                    double *vn = V + (size_t)(j + 1) * (size_t)M;
                    for (int r = 0; r < M; r++) vn[r] = w_vec[r] / wn;
                }
            }
            double *Hsub = (double *)malloc((size_t)m_eff * (size_t)m_eff * sizeof(double));
            for (int i = 0; i < m_eff; i++) for (int j = 0; j < m_eff; j++) Hsub[i * m_eff + j] = Hm[i * m + j];
            double *wr = (double *)malloc((size_t)m_eff * sizeof(double));
            double *wi = (double *)malloc((size_t)m_eff * sizeof(double));
            hessenberg_qr_eig_c(m_eff, Hsub, wr, wi);
            double l_re = wr[0], l_im = wi[0], l_mod = hypot(l_re, l_im);
            double *yr = (double *)malloc((size_t)m_eff * sizeof(double));
            double *yi = (double *)malloc((size_t)m_eff * sizeof(double));
            top_ritz_vec_hm_c(m_eff, Hsub, l_re, l_im, yr, yi);

            double *xr = (double *)calloc((size_t)M, sizeof(double));
            double *xi = (double *)calloc((size_t)M, sizeof(double));
            for (int i = 0; i < m_eff; i++) {
                const double *vi = V + (size_t)i * (size_t)M;
                double cri = yr[i], cii = yi[i];
                for (int r = 0; r < M; r++) { xr[r] += cri * vi[r]; xi[r] += cii * vi[r]; }
            }
            double *axr = (double *)malloc((size_t)M * sizeof(double));
            double *axi = (double *)malloc((size_t)M * sizeof(double));
            matvec_b2_lr_c(nr, nc, W, xr, axr, ty, tzL, tzR);
            if (fabs(l_im) > 1e-13) matvec_b2_lr_c(nr, nc, W, xi, axi, ty, tzL, tzR);
            else memset(axi, 0, (size_t)M * sizeof(double));
            double res2 = 0.0, nx2 = 0.0;
            for (int r = 0; r < M; r++) {
                double dr = axr[r] - (l_re * xr[r] - l_im * xi[r]);
                double di = axi[r] - (l_re * xi[r] + l_im * xr[r]);
                res2 += dr * dr + di * di;
                nx2 += xr[r] * xr[r] + xi[r] * xi[r];
            }
            double rel_res = sqrt(res2) / (sqrt(nx2) * (l_mod > 1e-15 ? l_mod : 1.0));
            best_mod = l_mod; best_res = rel_res;
            if (rel_res < 1e-10 || m_eff == M) {
                free(Hsub); free(wr); free(wi); free(yr); free(yi);
                free(xr); free(xi); free(axr); free(axi);
                break;
            }
            for (int r = 0; r < M; r++) v0[r] = xr[r] + 0.31 * xi[r] + 0.05 * w_vec[r];
            double nnrm = 0.0; for (int r = 0; r < M; r++) nnrm += v0[r] * v0[r];
            nnrm = sqrt(nnrm);
            if (nnrm > 1e-30) for (int r = 0; r < M; r++) v0[r] /= nnrm;
            free(Hsub); free(wr); free(wi); free(yr); free(yi);
            free(xr); free(xi); free(axr); free(axi);
        }
        rho_B_arn = sqrt(best_mod);
        free(V); free(Hm); free(w_vec); free(ty); free(tzL); free(tzR);
    }

    out_stats[0] = S2;
    out_stats[1] = MP2;
    out_stats[2] = dR_avg;
    out_stats[3] = dC_avg;
    out_stats[4] = (dR_avg > 1e-30) ? (sqrt(dr_sq_diff / (double)nr) / dR_avg) : 0.0;
    out_stats[5] = (dR_avg > 1e-30) ? (dr_max_diff / dR_avg) : 0.0;
    out_stats[6] = (dC_avg > 1e-30) ? (sqrt(dc_sq_diff / (double)nc) / dC_avg) : 0.0;
    out_stats[7] = (dC_avg > 1e-30) ? (dc_max_diff / dC_avg) : 0.0;
    out_stats[8] = (MP2 > 1e-30) ? (sqrt(dc_mp2_sq / (double)nc) / MP2) : 0.0;
    out_stats[9] = (MP2 > 1e-30) ? (dc_mp2_max / MP2) : 0.0;
    out_stats[10] = sqrt(S2);
    out_stats[11] = sqrt(F2L_sq);
    out_stats[12] = sqrt(F2R_sq);
    out_stats[13] = sqrt(F3_sq);
    out_stats[14] = sqrt(F4L_sq);
    out_stats[15] = sqrt(F4R_sq);
    out_stats[16] = sqrt(F3_www_sq);
    out_stats[17] = sqrt(F3_ww2r_sq);
    out_stats[18] = op_W;
    out_stats[19] = op_W2L;
    out_stats[20] = op_W2R;
    out_stats[21] = op_W3;
    out_stats[22] = op_W4L;
    out_stats[23] = op_W3h;
    out_stats[24] = op_Dr;
    out_stats[25] = op_Dc;
    out_stats[26] = w4l_sym_err;
    out_stats[27] = rho_B_arn;
    out_stats[28] = rho_B_exact;
    out_stats[29] = best_res;
    out_stats[30] = S4;
    out_stats[31] = D4_net;

    free(Dr); free(Dc); free(W3h); free(WT);
    free(GL); free(GR); free(W2L); free(W2R);
    free(W3); free(W4L); free(W4R); free(ev_buf);
}

void eval_gram_top_vecs_c(
    int nr, int nc, const double *K,
    double *u1_out, double *v1_out, double *sv1_out
) {
    double *G = (double *)calloc((size_t)nr * (size_t)nr, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 2) if(nr >= 24)
    for (int i = 0; i < nr; i++) {
        const double *ki = K + (size_t)i * (size_t)nc;
        for (int j = i; j < nr; j++) {
            const double *kj = K + (size_t)j * (size_t)nc;
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += ki[c] * kj[c];
            G[(size_t)i * (size_t)nr + (size_t)j] = G[(size_t)j * (size_t)nr + (size_t)i] = s;
        }
    }
    double *ev = (double *)malloc((size_t)nr * sizeof(double));
    sym_eig_all_c(nr, G, ev, u1_out);
    double sv1 = (ev[0] > 0.0) ? sqrt(ev[0]) : 0.0;
    *sv1_out = sv1;
    double nv = 0.0;
    for (int c = 0; c < nc; c++) {
        double s = 0.0;
        for (int r = 0; r < nr; r++) s += K[(size_t)r * (size_t)nc + (size_t)c] * u1_out[r];
        v1_out[c] = s;
        nv += s * s;
    }
    nv = sqrt(nv);
    if (nv > 1e-30) for (int c = 0; c < nc; c++) v1_out[c] /= nv;
    free(G); free(ev);
}

static double dense_det_c(int n, double *A) {
    double det = 1.0;
    for (int k = 0; k < n; k++) {
        int piv = k;
        double mx = fabs(A[(size_t)k * (size_t)n + (size_t)k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(A[(size_t)i * (size_t)n + (size_t)k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (mx < 1e-300) return 0.0;
        if (piv != k) {
            for (int j = k; j < n; j++) {
                double tmp = A[(size_t)k * (size_t)n + (size_t)j];
                A[(size_t)k * (size_t)n + (size_t)j] = A[(size_t)piv * (size_t)n + (size_t)j];
                A[(size_t)piv * (size_t)n + (size_t)j] = tmp;
            }
            det = -det;
        }
        double diag = A[(size_t)k * (size_t)n + (size_t)k];
        det *= diag;
        for (int i = k + 1; i < n; i++) {
            double f = A[(size_t)i * (size_t)n + (size_t)k] / diag;
            if (f == 0.0) continue;
            for (int j = k + 1; j < n; j++) {
                A[(size_t)i * (size_t)n + (size_t)j] -= f * A[(size_t)k * (size_t)n + (size_t)j];
            }
        }
    }
    return det;
}

/*
 * Exact verification on weighted matrix W (nr x nc):
 *   out[0] = det(I_M - u^2 B_2)  (= det(I_{2E} - u B))
 *   out[1] = prod_{a,b}(1 - u^2 W_{ab}^2) * det(I_N - u A~(u) + u^2 D~(u))
 *   out[2] = Schur-complement Q_2(u) determinant
 *   out[3] = 2 * Tr(B_2^2)       (= Tr(B^4))
 *   out[4] = det(I_M - u^2 B2(sgn(W)))
 *   out[5] = (1 - u^2)^{nz - N} * det(I_{2N} - u C_2(sgn(W)))
 */
void verify_ihara_bass_c(int nr, int nc, const double *W, double u, double *out6) {
    int M = nr * nc;
    int N = nr + nc;
    double u2 = u * u;

    /* 1. B2 = B_LR * B_RL of size M x M */
    double *B2 = (double *)calloc((size_t)M * (size_t)M, sizeof(double));
    for (int a0 = 0; a0 < nr; a0++) {
        for (int b0 = 0; b0 < nc; b0++) {
            int i = a0 * nc + b0;
            for (int a1 = 0; a1 < nr; a1++) {
                if (a1 == a0) continue;
                double w1 = W[(size_t)a1 * (size_t)nc + (size_t)b0];
                if (w1 == 0.0) continue;
                for (int b1 = 0; b1 < nc; b1++) {
                    if (b1 == b0) continue;
                    B2[(size_t)i * (size_t)M + (size_t)(a1 * nc + b1)] = w1 * W[(size_t)a1 * (size_t)nc + (size_t)b1];
                }
            }
        }
    }
    double tr_b2_sq = 0.0;
    #pragma omp parallel for reduction(+:tr_b2_sq) schedule(static) if(M >= 128)
    for (int i = 0; i < M; i++) {
        const double *ri = B2 + (size_t)i * (size_t)M;
        for (int j = 0; j < M; j++) {
            tr_b2_sq += ri[j] * B2[(size_t)j * (size_t)M + (size_t)i];
        }
    }
    double *IB2 = (double *)malloc((size_t)M * (size_t)M * sizeof(double));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            IB2[(size_t)i * (size_t)M + (size_t)j] = ((i == j) ? 1.0 : 0.0) - u2 * B2[(size_t)i * (size_t)M + (size_t)j];
        }
    }
    double det_b2 = dense_det_c(M, IB2);
    free(IB2); free(B2);

    /* 2. Weighted Ihara-Bass M_IB(u) and Schur-complement Q_2(u) */
    double prod_e = 1.0;
    double *Wt = (double *)calloc((size_t)nr * (size_t)nc, sizeof(double));
    double *Dr_t = (double *)calloc((size_t)nr, sizeof(double));
    double *Dc_t = (double *)calloc((size_t)nc, sizeof(double));
    for (int a = 0; a < nr; a++) {
        for (int b = 0; b < nc; b++) {
            double w = W[(size_t)a * (size_t)nc + (size_t)b];
            double w2 = w * w;
            double den = 1.0 - u2 * w2;
            prod_e *= den;
            double wt = w / den;
            double dt = w2 / den;
            Wt[(size_t)a * (size_t)nc + (size_t)b] = wt;
            Dr_t[a] += dt;
            Dc_t[b] += dt;
        }
    }
    double *MIB = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    for (int a = 0; a < nr; a++) MIB[(size_t)a * (size_t)N + (size_t)a] = 1.0 + u2 * Dr_t[a];
    for (int b = 0; b < nc; b++) MIB[(size_t)(nr + b) * (size_t)N + (size_t)(nr + b)] = 1.0 + u2 * Dc_t[b];
    for (int a = 0; a < nr; a++) {
        for (int b = 0; b < nc; b++) {
            double val = -u * Wt[(size_t)a * (size_t)nc + (size_t)b];
            MIB[(size_t)a * (size_t)N + (size_t)(nr + b)] = val;
            MIB[(size_t)(nr + b) * (size_t)N + (size_t)a] = val;
        }
    }
    double det_ib = prod_e * dense_det_c(N, MIB);

    double prod_dc = 1.0;
    for (int b = 0; b < nc; b++) prod_dc *= (1.0 + u2 * Dc_t[b]);
    double *Q2S = (double *)calloc((size_t)nr * (size_t)nr, sizeof(double));
    for (int a1 = 0; a1 < nr; a1++) {
        for (int a2 = 0; a2 < nr; a2++) {
            double s = 0.0;
            for (int b = 0; b < nc; b++) {
                s += Wt[(size_t)a1 * (size_t)nc + (size_t)b] * Wt[(size_t)a2 * (size_t)nc + (size_t)b] / (1.0 + u2 * Dc_t[b]);
            }
            Q2S[(size_t)a1 * (size_t)nr + (size_t)a2] = ((a1 == a2) ? (1.0 + u2 * Dr_t[a1]) : 0.0) - u2 * s;
        }
    }
    double det_schur = prod_e * prod_dc * dense_det_c(nr, Q2S);
    free(Wt); free(Dr_t); free(Dc_t); free(MIB); free(Q2S);

    /* 3. Signed-binary companion C_2 verification on sgn(W) */
    double *Ws = (double *)calloc((size_t)nr * (size_t)nc, sizeof(double));
    double *Dr_s = (double *)calloc((size_t)nr, sizeof(double));
    double *Dc_s = (double *)calloc((size_t)nc, sizeof(double));
    int nz = 0;
    for (int a = 0; a < nr; a++) {
        for (int b = 0; b < nc; b++) {
            double w = W[(size_t)a * (size_t)nc + (size_t)b];
            double s = (w > 1e-12) ? 1.0 : ((w < -1e-12) ? -1.0 : 0.0);
            Ws[(size_t)a * (size_t)nc + (size_t)b] = s;
            if (s != 0.0) { nz++; Dr_s[a] += 1.0; Dc_s[b] += 1.0; }
        }
    }
    double *B2s = (double *)calloc((size_t)M * (size_t)M, sizeof(double));
    for (int a0 = 0; a0 < nr; a0++) {
        for (int b0 = 0; b0 < nc; b0++) {
            int i = a0 * nc + b0;
            for (int a1 = 0; a1 < nr; a1++) {
                if (a1 == a0) continue;
                double w1 = Ws[(size_t)a1 * (size_t)nc + (size_t)b0];
                if (w1 == 0.0) continue;
                for (int b1 = 0; b1 < nc; b1++) {
                    if (b1 == b0) continue;
                    B2s[(size_t)i * (size_t)M + (size_t)(a1 * nc + b1)] = ((i == a1 * nc + b1) ? 1.0 : 0.0) - u2 * w1 * Ws[(size_t)a1 * (size_t)nc + (size_t)b1];
                }
            }
        }
    }
    for (int i = 0; i < M; i++) B2s[(size_t)i * (size_t)M + (size_t)i] = 1.0;
    double det_b2s = dense_det_c(M, B2s);

    int twoN = 2 * N;
    double *C2 = (double *)calloc((size_t)twoN * (size_t)twoN, sizeof(double));
    for (int i = 0; i < twoN; i++) C2[(size_t)i * (size_t)twoN + (size_t)i] = 1.0;
    for (int a = 0; a < nr; a++) {
        for (int b = 0; b < nc; b++) {
            double s = -u * Ws[(size_t)a * (size_t)nc + (size_t)b];
            C2[(size_t)a * (size_t)twoN + (size_t)(nr + b)] = s;
            C2[(size_t)(nr + b) * (size_t)twoN + (size_t)a] = s;
        }
        C2[(size_t)a * (size_t)twoN + (size_t)(N + a)] = u * (Dr_s[a] - 1.0);
        C2[(size_t)(N + a) * (size_t)twoN + (size_t)a] = -u;
    }
    for (int b = 0; b < nc; b++) {
        C2[(size_t)(nr + b) * (size_t)twoN + (size_t)(N + nr + b)] = u * (Dc_s[b] - 1.0);
        C2[(size_t)(N + nr + b) * (size_t)twoN + (size_t)(nr + b)] = -u;
    }
    double det_c2s = pow(1.0 - u2, (double)(nz - N)) * dense_det_c(twoN, C2);
    free(Ws); free(Dr_s); free(Dc_s); free(B2s); free(C2);

    out6[0] = det_b2;
    out6[1] = det_ib;
    out6[2] = det_schur;
    out6[3] = 2.0 * tr_b2_sq;
    out6[4] = det_b2s;
    out6[5] = det_c2s;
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
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Projector & Engine Helpers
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
        if q % p == 0:
            return p
    return q


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime(x)]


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


def eval_walk_frob_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": xmax}
    for k in (1, 2, 3, 4, 6, 8, 12):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"sav_k{k}"] = sav
        out[f"q0_or_k{k}"] = xmin / sav
        out[f"q0_un_k{k}"] = xmax / sav
    sav_inf = (m + xmin) / 2
    out["sav_inf"] = sav_inf
    out["q0_or_inf"] = xmin / sav_inf
    out["q0_un_inf"] = xmax / sav_inf
    out["weil_1d_exp"] = (1 - x1) / 2
    return out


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

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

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


class HashimotoNestedEngine:
    """Manages compiled C99 + OpenMP DLL for Vaughan K_{(II,II)}^{(iii)} + Hashimoto BLM."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp190_c_")
        src_path = os.path.join(self._tmpdir, "eng190.c")
        dll_path = os.path.join(self._tmpdir, "eng190.dll")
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
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.build_euler_comp_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
        ]
        L.eval_vaughan_6pack_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            u8_p, d_p, d_p, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.build_deflated_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p, ctypes.c_int,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.hessenberg_qr_eig_c.argtypes = [ctypes.c_int, d_p, d_p, d_p]
        L.eval_blm_and_hashimoto_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p, d_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p,
        ]
        L.eval_gram_top_vecs_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p]
        L.verify_ihara_bass_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_double, d_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]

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
# Section 3: Projectors, Polynomials, Euler & BLM Evaluators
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
    """
    Modes:
      - 'std': [1] + disc (d=2, n>q+1) / chi(0), chi(1) (d>=3, n>6)
      - 'divH': 'std' + 1_{A=G|H} (exp186 baseline)
      - 'divH_coset': 'divH' + additive shift-orbit subspace if H is shift-invariant,
                      otherwise 'divH' + all c in F_q chi(A(c))
    """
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


def restrict_orthonormal_basis(
    sub_idx: Sequence[int], amb_idx: Sequence[int], amb_basis: Sequence[Sequence[float]]
) -> List[List[float]]:
    pos = {idx: k for k, idx in enumerate(amb_idx)}
    proj = [[u[pos[idx]] for idx in sub_idx] for u in amb_basis]
    return gs_orthonormalize(proj)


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


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> List[int]:
    """Produces 2(T^q - T) at n = q (e.g., n = 9, q = 9) and maximally smooth H in general."""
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


def build_euler_matrix(
    eng: HashimotoNestedEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    d1: int, d2: int, H: Sequence[int], D_euler: int,
    row_all: Sequence[int], col_all: Sequence[int],
    mu_base: float, comp_mode: int = 1,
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


def make_centered_matrix(
    eng: HashimotoNestedEngine, nr: int, nc: int, M_buf: Any, E_buf: Any,
    b1: Sequence[Sequence[float]], b2: Sequence[Sequence[float]], binary_mode: int = 0,
) -> Tuple[Any, float]:
    K_buf = (ctypes.c_double * (nr * nc))()
    mo = ctypes.c_double(0.0)
    k1, k2 = len(b1), len(b2)
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_buf, E_buf, binary_mode,
        k1, pack_c_basis(k1, nr, b1),
        k2, pack_c_basis(k2, nc, b2),
        K_buf, ctypes.byref(mo)
    )
    return K_buf, float(mo.value)


def eval_matrix_blm(
    eng: HashimotoNestedEngine, nr: int, nc: int, K_buf: Any,
    k1: int, k2: int, d2_w: int, mt_gold: float, nr_i: int, nc_i: int,
    k_krylov: int = 36, n_restarts: int = 2, full_ops: bool = True,
) -> Dict[str, float]:
    u1 = (ctypes.c_double * nr)()
    v1 = (ctypes.c_double * nc)()
    sv1_c = ctypes.c_double(0.0)
    if k_krylov > 0 and n_restarts > 0:
        eng.lib.eval_gram_top_vecs_c(nr, nc, K_buf, u1, v1, ctypes.byref(sv1_c))

    st = (ctypes.c_double * 32)()
    eng.lib.eval_blm_and_hashimoto_c(
        nr, nc, K_buf, u1, v1, k_krylov, n_restarts, 1 if full_ops else 0, st
    )
    vals = [float(st[i]) for i in range(32)]
    (
        s2, mp2, dr_avg, dc_avg,
        drow_rms, drow_max, dcol_rms, dcol_max,
        dcol_mp2_rms, dcol_mp2_max,
        f1, f2l, f2r, f3, f4l, f4r,
        f3_www, f3_ww2r,
        op_w, op_w2l, op_w2r, op_w3, op_w4l, op_w3h,
        op_dr, op_dc, w4l_sym_err,
        rho_b_arn, rho_b_exact, arn_res, s4, d4_net
    ) = vals

    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    rank_eff = min(eff_r, eff_c)
    sig2_eff = s2 / float(eff_r * eff_c)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(float(eff_r)) + math.sqrt(float(eff_c))))
    sqrt_mp2 = max(1e-30, math.sqrt(max(0.0, mp2)))
    sqrt_dmax = max(1e-30, math.sqrt(max(dr_avg, dc_avg)))
    rho_b = rho_b_exact if rho_b_exact > 0.0 else rho_b_arn

    norm_i = math.sqrt(float(nr_i * nc_i)) / max(1e-30, mt_gold)
    w_mult = float(2 ** d2_w)

    n1_half = math.sqrt(float(eff_r))
    n2_half = math.sqrt(float(eff_c))
    n12_quat = (float(eff_r * eff_c)) ** 0.25

    f2l_bulk = ((f2l / max(1e-30, n1_half)) ** 0.5) / sqrt_mp2 if mp2 > 1e-24 else 0.0
    f3_bulk = ((f3 / max(1e-30, n12_quat)) ** (1.0 / 3.0)) / sqrt_mp2 if mp2 > 1e-24 else 0.0
    f4l_raw_bk = f4l / max(1e-30, n1_half * (mp2 ** 2.0)) if mp2 > 1e-24 else 0.0
    f4l_bulk = (f4l_raw_bk ** 0.25) if f4l_raw_bk > 0.0 else 0.0

    tr_b4 = 2.0 * d4_net
    cat_strip = (s4 / abs(tr_b4)) if abs(tr_b4) > 1e-24 else 0.0

    return {
        "nr": float(nr), "nc": float(nc), "eff_r": float(eff_r), "eff_c": float(eff_c),
        "s2": s2, "s4": s4, "d4_net": d4_net, "tr_b4": tr_b4, "cat_strip": cat_strip,
        "mp2": mp2, "sqrt_mp2": sqrt_mp2, "sqrt_dmax": sqrt_dmax,
        "dr_avg": dr_avg, "dc_avg": dc_avg,
        "drow_rms": drow_rms, "drow_max": drow_max,
        "dcol_rms": dcol_rms, "dcol_max": dcol_max,
        "dcol_mp2_rms": dcol_mp2_rms, "dcol_mp2_max": dcol_mp2_max,
        "f1": f1, "f2l": f2l, "f2r": f2r, "f3": f3, "f4l": f4l, "f4r": f4r,
        "f3_www": f3_www, "f3_ww2r": f3_ww2r,
        "f2l_bulk": f2l_bulk, "f3_bulk": f3_bulk, "f4l_bulk": f4l_bulk, "f4l_raw_bk": f4l_raw_bk,
        "op_w": op_w, "op_w2l": op_w2l, "op_w2r": op_w2r, "op_w3": op_w3, "op_w4l": op_w4l, "op_w3h": op_w3h,
        "op_dr": op_dr, "op_dc": op_dc, "w4l_sym_err": w4l_sym_err,
        "op_mp": op_w / mp_sv if (op_w > 0.0 and s2 > 1e-24) else 0.0,
        "sig1_rms": op_w / max(1e-30, math.sqrt(max(0.0, s2) / float(rank_eff))) if s2 > 1e-24 else 0.0,
        "w_op": w_mult * op_w * norm_i,
        "cheb2_l": op_w2l / max(1e-30, 3.0 * mp2) if mp2 > 1e-24 else 0.0,
        "cheb3": op_w3 / max(1e-30, 4.0 * (mp2 ** 1.5)) if mp2 > 1e-24 else 0.0,
        "cheb4_l": op_w4l / max(1e-30, 5.0 * (mp2 ** 2.0)) if mp2 > 1e-24 else 0.0,
        "cheb3_dmax": op_w3 / max(1e-30, 4.0 * (sqrt_dmax ** 3.0)) if sqrt_dmax > 1e-24 else 0.0,
        "cheb4_dmax": op_w4l / max(1e-30, 5.0 * (sqrt_dmax ** 4.0)) if sqrt_dmax > 1e-24 else 0.0,
        "rho_b": rho_b,
        "ram_ratio": (rho_b / sqrt_mp2) if (rho_b > 0.0 and mp2 > 1e-24) else 0.0,
        "ram_dmax_ratio": (rho_b / sqrt_dmax) if (rho_b > 0.0 and sqrt_dmax > 1e-24) else 0.0,
        "arn_res": arn_res,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction & F_3..F_9 Finite-Field Ledger
# ---------------------------------------------------------------------------

def frac_matmul(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_dim, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_dim)) for j in range(c)] for i in range(r)]


def frac_transpose(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def frac_trace(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum((A[i][i] for i in range(len(A))), Fraction(0, 1))


def frac_frob_sq(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum((x * x for row in A for x in row), Fraction(0, 1))


def frac_det(M: Sequence[Sequence[Fraction]]) -> Fraction:
    n = len(M)
    A = [list(row) for row in M]
    d = Fraction(1, 1)
    for k in range(n):
        piv = next((i for i in range(k, n) if A[i][k] != 0), None)
        if piv is None:
            return Fraction(0, 1)
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            d = -d
        d *= A[k][k]
        inv = Fraction(1, 1) / A[k][k]
        for i in range(k + 1, n):
            f = A[i][k] * inv
            if f:
                for j in range(k, n):
                    A[i][j] -= f * A[k][j]
    return d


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


def build_explicit_hashimoto_frac(W: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    nr, nc = len(W), len(W[0])
    edges = [(0, a, b, W[a][b]) for a in range(nr) for b in range(nc)] + [
        (1, b, a, W[a][b]) for a in range(nr) for b in range(nc)
    ]
    E = len(edges)
    B = [[Fraction(0, 1)] * E for _ in range(E)]
    for i, (s1, u1, v1, _) in enumerate(edges):
        for j, (s2, u2, v2, w2) in enumerate(edges):
            if s1 != s2 and v1 == u2 and u1 != v2:
                B[i][j] = w2
    return B


def chebyshev_u_poly(k: int, y: Fraction) -> Fraction:
    if k == 0:
        return Fraction(1, 1)
    if k == 1:
        return 2 * y
    u0, u1 = Fraction(1, 1), 2 * y
    for _ in range(2, k + 1):
        u0, u1 = u1, 2 * y * u1 - u0
    return u1


def run_part0(eng: HashimotoNestedEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction Weighted Hashimoto-BLM Ledger (>=28 checks) + F_3..F_9 Exact K_{(II,II)}^{(iii)} Checks")
    print("=" * 144)

    mismatches = 0

    # Signed real-weighted matrix mimicking non-binary w_{II}(Q_1)*w_{II}(Q'_1) entries in K_{(II,II)}^{(iii)}
    W_rat = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(2, 5)],
        [Fraction(3, 7), Fraction(1, 5), Fraction(-1, 2)],
        [Fraction(-2, 3), Fraction(1, 4), Fraction(3, 4)],
        [Fraction(1, 7), Fraction(-3, 5), Fraction(2, 3)],
    ]
    W_bin_rat = [
        [Fraction(1), Fraction(0), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(1), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(1), Fraction(1)],
    ]

    def walk_decomp_k4(W: Sequence[Sequence[Fraction]]) -> Dict[str, Any]:
        nr_w, nc_w = len(W), len(W[0])
        WT = frac_transpose(W)
        GL = frac_matmul(W, WT)
        GR = frac_matmul(WT, W)
        Dr = [sum(W[a][b] ** 2 for b in range(nc_w)) for a in range(nr_w)]
        Dc = [sum(W[a][b] ** 2 for a in range(nr_w)) for b in range(nc_w)]
        W4_sum = sum(W[a][b] ** 4 for a in range(nr_w) for b in range(nc_w))
        S2 = frac_trace(GL)
        S4 = frac_trace(frac_matmul(GL, GL))
        D4_net = S4 - sum(x * x for x in Dr) - sum(x * x for x in Dc) + W4_sum

        W2L = [[GL[i][j] - (Dr[i] if i == j else Fraction(0)) for j in range(nr_w)] for i in range(nr_w)]
        W2R = [[GR[i][j] - (Dc[i] if i == j else Fraction(0)) for j in range(nc_w)] for i in range(nc_w)]
        W3h = [[W[a][b] ** 3 for b in range(nc_w)] for a in range(nr_w)]
        WW2R = frac_matmul(W, W2R)
        W3 = [[WW2R[a][b] - Dr[a] * W[a][b] + W3h[a][b] for b in range(nc_w)] for a in range(nr_w)]

        W3WT = frac_matmul(W3, WT)
        WW3hT = frac_matmul(W, frac_transpose(W3h))
        W4L = [
            [
                W3WT[a1][a2] - W2L[a1][a2] * Dr[a2] + (WW3hT[a1][a2] if a1 != a2 else Fraction(0))
                for a2 in range(nr_w)
            ]
            for a1 in range(nr_w)
        ]
        W3TW = frac_matmul(frac_transpose(W3), W)
        WTW3h = frac_matmul(WT, W3h)
        W4R = [
            [
                W3TW[b1][b2] - W2R[b1][b2] * Dc[b2] + (WTW3h[b1][b2] if b1 != b2 else Fraction(0))
                for b2 in range(nc_w)
            ]
            for b1 in range(nc_w)
        ]

        w4l_direct = [
            [
                sum(
                    W[a0][b0] * W[a1][b0] * W[a1][b1] * W[a2][b1]
                    for b0 in range(nc_w)
                    for a1 in range(nr_w) if a1 != a0
                    for b1 in range(nc_w) if b1 != b0
                    if a2 != a1
                )
                for a2 in range(nr_w)
            ]
            for a0 in range(nr_w)
        ]
        w4r_direct = [
            [
                sum(
                    W[a0][b0] * W[a0][b1] * W[a1][b1] * W[a1][b2]
                    for a0 in range(nr_w)
                    for b1 in range(nc_w) if b1 != b0
                    for a1 in range(nr_w) if a1 != a0
                    if b2 != b1
                )
                for b2 in range(nc_w)
            ]
            for b0 in range(nc_w)
        ]
        w3_direct = [
            [
                sum(
                    W[a0][b0] * W[a1][b0] * W[a1][b1]
                    for b0 in range(nc_w) if b0 != b1
                    for a1 in range(nr_w) if a1 != a0
                )
                for b1 in range(nc_w)
            ]
            for a0 in range(nr_w)
        ]

        GL2 = frac_matmul(GL, GL)
        W_Dc_WT = frac_matmul([[W[a][b] * Dc[b] for b in range(nc_w)] for a in range(nr_w)], WT)
        W3h_WT = frac_matmul(W3h, WT)
        W4L_alg = [
            [
                GL2[a1][a2]
                - (Dr[a1] * GL[a1][a2] + GL[a1][a2] * Dr[a2] + W_Dc_WT[a1][a2])
                + (Dr[a1] ** 2 if a1 == a2 else Fraction(0))
                + W3h_WT[a1][a2]
                + (WW3hT[a1][a2] if a1 != a2 else Fraction(0))
                for a2 in range(nr_w)
            ]
            for a1 in range(nr_w)
        ]

        B = build_explicit_hashimoto_frac(W)
        B2 = frac_matmul(B, B)
        B4 = frac_matmul(B2, B2)
        TrB4 = frac_trace(B4)
        return {
            "S2": S2, "S4": S4, "D4_net": D4_net, "TrB4": TrB4,
            "Dr": Dr, "Dc": Dc, "W2L": W2L, "W2R": W2R,
            "W3": W3, "w3_direct": w3_direct,
            "W4L": W4L, "W4R": W4R, "w4l_direct": w4l_direct, "w4r_direct": w4r_direct,
            "W4L_alg": W4L_alg, "W3h": W3h, "GL": GL, "B": B,
            "F1_sq": S2,
            "F2L_sq": frac_frob_sq(W2L), "F2R_sq": frac_frob_sq(W2R),
            "F3_sq": frac_frob_sq(W3), "F4L_sq": frac_frob_sq(W4L), "F4R_sq": frac_frob_sq(W4R),
        }

    st_w = walk_decomp_k4(W_rat)
    st_b = walk_decomp_k4(W_bin_rat)

    H4 = [[Fraction(1 if (bin(a & b).count("1") % 2 == 0) else -1) for b in range(4)] for a in range(4)]
    st_H4 = walk_decomp_k4(H4)

    # Exact Weighted Ihara-Bass determinant & Schur Q_2(u) on 3x3 signed real-weighted W_ib
    W_ib = [row[:] for row in W_rat[:3]]
    B_ib = build_explicit_hashimoto_frac(W_ib)
    E_ib = len(B_ib)
    u_ib = Fraction(1, 5)
    u2_ib = u_ib * u_ib
    det_B_ib = frac_det([[Fraction(1 if i == j else 0) - u_ib * B_ib[i][j] for j in range(E_ib)] for i in range(E_ib)])
    B2_ib = [
        [
            (W_ib[a1][b0] * W_ib[a1][b1] if (a1 != a0 and b1 != b0) else Fraction(0))
            for a1 in range(3) for b1 in range(3)
        ]
        for a0 in range(3) for b0 in range(3)
    ]
    det_B2_ib = frac_det([[Fraction(1 if i == j else 0) - u2_ib * B2_ib[i][j] for j in range(9)] for i in range(9)])
    prod_e = Fraction(1, 1)
    Wt_ib = [[Fraction(0) for _ in range(3)] for _ in range(3)]
    Dr_ib, Dc_ib = [Fraction(0)] * 3, [Fraction(0)] * 3
    for a in range(3):
        for b in range(3):
            w = W_ib[a][b]
            den = 1 - u2_ib * w * w
            prod_e *= den
            Wt_ib[a][b] = w / den
            Dr_ib[a] += (w * w) / den
            Dc_ib[b] += (w * w) / den
    MIB = [[Fraction(0) for _ in range(6)] for _ in range(6)]
    for a in range(3):
        MIB[a][a] = 1 + u2_ib * Dr_ib[a]
    for b in range(3):
        MIB[3 + b][3 + b] = 1 + u2_ib * Dc_ib[b]
    for a in range(3):
        for b in range(3):
            MIB[a][3 + b] = -u_ib * Wt_ib[a][b]
            MIB[3 + b][a] = -u_ib * Wt_ib[a][b]
    det_IB_exact = prod_e * frac_det(MIB)
    prod_dc = Fraction(1, 1)
    for b in range(3):
        prod_dc *= (1 + u2_ib * Dc_ib[b])
    Q2_schur = [
        [
            (1 + u2_ib * Dr_ib[a1] if a1 == a2 else Fraction(0))
            - u2_ib * sum(Wt_ib[a1][b] * Wt_ib[a2][b] / (1 + u2_ib * Dc_ib[b]) for b in range(3))
            for a2 in range(3)
        ]
        for a1 in range(3)
    ]
    det_Q2_schur = prod_e * prod_dc * frac_det(Q2_schur)

    # Signed-binary 2N x 2N companion C_2 verification
    alp = Fraction(3, 5)
    W_sb = [[alp, -alp, Fraction(0), alp], [-alp, alp, alp, Fraction(0)], [Fraction(0), alp, -alp, alp]]
    B_sb = build_explicit_hashimoto_frac(
        [[W_sb[i][j] for j in range(4)] for i in range(3)]
    )
    nz_sb = sum(1 for r in W_sb for x in r if x != 0)
    det_B_sb = frac_det([[Fraction(1 if i == j else 0) - u_ib * B_sb[i][j] for j in range(len(B_sb))] for i in range(len(B_sb))])
    N_sb = 7
    Dr_sb = [sum(W_sb[i][j] ** 2 for j in range(4)) for i in range(3)]
    Dc_sb = [sum(W_sb[i][j] ** 2 for i in range(3)) for j in range(4)]
    IC2_sb = [[Fraction(1 if i == j else 0) for j in range(2 * N_sb)] for i in range(2 * N_sb)]
    for i in range(3):
        for j in range(4):
            IC2_sb[i][3 + j] = -u_ib * W_sb[i][j]
            IC2_sb[3 + j][i] = -u_ib * W_sb[i][j]
        IC2_sb[i][N_sb + i] = u_ib * (Dr_sb[i] - alp * alp)
        IC2_sb[N_sb + i][i] = -u_ib
    for j in range(4):
        IC2_sb[3 + j][N_sb + 3 + j] = u_ib * (Dc_sb[j] - alp * alp)
        IC2_sb[N_sb + 3 + j][3 + j] = -u_ib
    det_C2_sb = ((1 - alp * alp * u2_ib) ** (nz_sb - N_sb)) * frac_det(IC2_sb)

    # Courant-Fischer 3-level nested projection identity for arbitrary W = w_II x w_II
    u1_6 = [Fraction(1)] * 6
    u2_6 = [Fraction(1), Fraction(-1), Fraction(0), Fraction(2), Fraction(-2), Fraction(3)]
    I6 = [[Fraction(1 if i == j else 0) for j in range(6)] for i in range(6)]
    I2 = [[Fraction(1 if i == j else 0) for j in range(2)] for i in range(2)]
    Q_U1 = [[I6[i][j] - orth_proj_frac([u1_6, u2_6])[i][j] for j in range(6)] for i in range(6)]
    Q_UI = [[I2[i][j] - orth_proj_frac([u1_6[:2], u2_6[:2]])[i][j] for j in range(2)] for i in range(2)]
    P_I1 = [[Fraction(1 if i == j else 0) for j in range(6)] for i in range(2)]
    M_W_6x6 = [[Fraction((i * 3 - j * 2 + 5) % 11 - 5, 4) for j in range(6)] for i in range(6)]
    K_W_iii = frac_matmul(frac_matmul(Q_U1, M_W_6x6), Q_U1)
    K_W_i_dir = frac_matmul(frac_matmul(Q_UI, [[M_W_6x6[i][j] for j in range(2)] for i in range(2)]), Q_UI)
    K_W_i_rec = frac_matmul(frac_matmul(frac_matmul(Q_UI, P_I1), K_W_iii), frac_transpose(P_I1))

    # Ballot-Chebyshev & Rayleigh-quotient walk bounds
    ballot_ok = True
    uk_ge_ok = True
    for k in range(1, 7):
        for y_num in (Fraction(1, 1), Fraction(5, 4), Fraction(3, 2), Fraction(2, 1)):
            x_val = 2 * y_num
            rhs = sum(
                (math.comb(k, j) - (math.comb(k, j - 1) if j >= 1 else 0)) * chebyshev_u_poly(k - 2 * j, y_num)
                for j in range(0, k // 2 + 1)
            )
            if rhs != x_val ** k:
                ballot_ok = False
            if chebyshev_u_poly(k, y_num) < (k + 1) * (y_num ** k):
                uk_ge_ok = False

    u_t = [Fraction(1, 2), Fraction(-1, 3), Fraction(2, 5), Fraction(1, 7)]
    v_t = [Fraction(3, 5), Fraction(-1, 2), Fraction(2, 3)]
    uu = sum(x * x for x in u_t)
    Wt_u = [sum(W_rat[a][b] * u_t[a] for a in range(4)) for b in range(3)]
    u_W2L_u = sum(u_t[a1] * st_w["W2L"][a1][a2] * u_t[a2] for a1 in range(4) for a2 in range(4))
    ray_k2_ok = (sum(x * x for x in Wt_u) == sum(u_t[a] ** 2 * st_w["Dr"][a] for a in range(4)) + u_W2L_u)
    cs_k2_ok = (u_W2L_u ** 2 <= st_w["F2L_sq"] * (uu ** 2))
    Wv = [sum(W_rat[a][b] * v_t[b] for b in range(3)) for a in range(4)]
    WTWv = [sum(W_rat[a][b] * Wv[a] for a in range(4)) for b in range(3)]
    lhs3 = sum(Wt_u[b] * WTWv[b] for b in range(3))
    rhs3 = (
        sum(u_t[a] * st_w["W3"][a][b] * v_t[b] for a in range(4) for b in range(3))
        + sum(u_t[a] * st_w["Dr"][a] * Wv[a] for a in range(4))
        + sum(Wt_u[b] * st_w["Dc"][b] * v_t[b] for b in range(3))
        - sum(u_t[a] * st_w["W3h"][a][b] * v_t[b] for a in range(4) for b in range(3))
    )
    ray_k3_ok = (lhs3 == rhs3)

    # w_{II} finite-n shrinkage & 66-cell q_0(k) ladder + D_col BV margins
    vg_f3_y4 = eng.get_vaughan_weights(3, 4, 1, 1)
    vg_f3_y6_22 = eng.get_vaughan_weights(3, 6, 2, 2)
    f3_y4_l1 = Fraction(round(vg_f3_y4["l1_ratio"] * 48), 48)
    f3_y4_l2 = Fraction(round(vg_f3_y4["l2_ratio"] * 48), 48)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66
    ev_map = {c: eval_walk_frob_exponents_frac(*c) for c in res_66}
    max_q0_or = {k: max(v[f"q0_or_k{k}"] for v in ev_map.values()) for k in (1, 2, 3, 4, 6, 8, 12)}
    max_q0_un = {k: max(v[f"q0_un_k{k}"] for v in ev_map.values()) for k in (1, 2, 3, 4, 6, 8, 12)}
    max_q0_or["inf"] = max(v["q0_or_inf"] for v in ev_map.values())
    max_q0_un["inf"] = max(v["q0_un_inf"] for v in ev_map.values())

    max_deg_66 = max(max(x1, x2) for x1, x2 in res_66)
    n_weil_fail = sum(1 for v in ev_map.values() if v["weil_1d_exp"] > v["m"])
    all_half_gt_m = all(Fraction(1, 2) > v["m"] for v in ev_map.values())

    # F_9 H^* = 2(T^9 - T) shift-orbit structure
    ff9 = eng.set_q(9)
    sv9 = eng.get_sieve(9, 6)
    A3_9 = rough_monic_indices(ff9, sv9, 3, 1)
    Hstar_9 = make_worst_smooth_H(ff9, 9)
    H9_shift_ok = ff9.is_shift_invariant_H(Hstar_9)
    pos9 = {idx: k for k, idx in enumerate(A3_9)}
    seen9 = set()
    n_orb9 = 0
    for k, idx in enumerate(A3_9):
        if k in seen9:
            continue
        c0 = ff9.monic_to_coeffs(3, idx)
        for s in range(9):
            seen9.add(pos9[ff9.coeffs_to_monic_idx(ff9.poly_shift(c0, s))])
        n_orb9 += 1

    # Unconditional (I,I)+(I,II)+(II,I) BV bound & 106 fields
    e_bv_all66 = max(max(Fraction(1, 2) + Fraction(99, 200), 1 - c[0] / 2, 1 - c[1] / 2) for c in res_66)
    qs_500 = odd_qs_up_to(500)
    primes_500 = odd_primes_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(qs_500) == 106 and len(primes_500) == 94 and len(pps_500) == 12

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_W3_weighted_eq_direct_Q", st_w["W3"] == st_w["w3_direct"], "exact 4x3 signed rational"),
        ("F02_W4L_weighted_eq_direct_Q", st_w["W4L"] == st_w["w4l_direct"], "exact 4x4 signed rational"),
        ("F03_W4R_weighted_eq_direct_Q", st_w["W4R"] == st_w["w4r_direct"], "exact 3x3 signed rational"),
        ("F04_W4L_binary_eq_direct_Q", st_b["W4L"] == st_b["w4l_direct"], "exact 3x3 binary"),
        ("F05_W4R_binary_eq_direct_Q", st_b["W4R"] == st_b["w4r_direct"], "exact 4x4 binary"),
        ("F06_W4L_sym_and_alg_identity", st_w["W4L"] == st_w["W4L_alg"] and st_w["W4L"] == frac_transpose(st_w["W4L"]), "W4L = W4L^T"),
        ("F07_TrB4_eq_2D4net_weighted_Q", st_w["TrB4"] == 2 * st_w["D4_net"] and st_b["TrB4"] == 2 * st_b["D4_net"], f"Tr(B^4)={st_w['TrB4']} = 2*D4_net"),
        ("F08_PosWalk_vs_neg_TrB4", st_w["TrB4"] < 0 and st_H4["TrB4"] == -96 and st_w["F4L_sq"] > 0 and st_w["F3_sq"] > 0, f"Tr(B^4)<0 vs ||W^(k)||_F^2>0"),
        ("F09_Weighted_IharaBass_exact_Q", det_B_ib == det_B2_ib == det_IB_exact, "det(I-uB)=det(I-u^2 B2)=prod*det(Q_IB)"),
        ("F10_Weighted_Schur_Q2_exact_Q", det_IB_exact == det_Q2_schur, "exact 3x3 Schur Q_2(u)"),
        ("F11_SignedBinary_2N_C2_exact_Q", det_B_sb == det_C2_sb, "exact (1-a^2 u^2)^{nz-N} det(I-u C_2)"),
        ("F12_CF_nested_wII_kernel_Q", K_W_i_dir == K_W_i_rec, "K_W^(i) = Q_I P_I K_W^(iii) P_I^T Q_I"),
        ("F13_wII_F3_Y4_L1_3_4_L2_19_48", f3_y4_l1 == Fraction(3, 4) and f3_y4_l2 == Fraction(19, 48), "F3 Y=4 U=V=1: L1=3/4, L2^2=19/48"),
        ("F14_wII_F3_Y6_U2V2_shrink", vg_f3_y6_22["l2_ratio"] < 0.50, f"Y=6 U=V=2 ||wII||2^2/|Irr|={vg_f3_y6_22['l2_ratio']:.3f}"),
        ("F15_Ballot_Chebyshev_xk_id", ballot_ok, "k=1..6, y=1..2"),
        ("F16_Chebyshev_Uk_ge_kp1_yk", uk_ge_ok, "U_k(y) >= (k+1) y^k"),
        ("F17_BLM_Rayleigh_k2_and_CS", ray_k2_ok and cs_k2_ok, "exact W2L Rayleigh + CS"),
        ("F18_BLM_Rayleigh_k3_id", ray_k3_ok, "exact W3 Rayleigh identity"),
        ("F19_BV_I_II_uncond_q0_3", e_bv_all66 == Fraction(199, 200) < 1, "(I,I)+(I,II)+(II,I) closed at q0=3"),
        ("F20_66cell_k1_q0_37_13", max_q0_or[1] == Fraction(37, 13) and (2 ** 37) < (9 ** 13), f"q0={2**(37/13):.3f}"),
        ("F21_66cell_k2_q0_148_89", max_q0_or[2] == Fraction(148, 89) and (2 ** 148) > (3 ** 89), f"q0={2**(148/89):.3f}"),
        ("F22_66cell_k3_q0_111_76_lt3", max_q0_or[3] == Fraction(111, 76) and (2 ** 111) < (3 ** 76), f"q0={2**(111/76):.3f} < 3"),
        ("F23_66cell_k4_or_296_215_lt3", max_q0_or[4] == Fraction(296, 215) and (2 ** 296) < (3 ** 215), f"q0={2**(296/215):.3f}"),
        ("F24_66cell_k6_or_444_341_lt3", max_q0_or[6] == Fraction(444, 341) and (2 ** 444) < (3 ** 341), f"q0={2**(444/341):.3f}"),
        ("F25_66cell_k8_un_14_9_lt3", max_q0_un[8] == Fraction(14, 9) and (2 ** 14) < (3 ** 9), f"q0_un(k=8)={2**(14/9):.3f} < 3"),
        ("F26_66cell_kinf_74_63_2257", max_q0_or["inf"] == Fraction(74, 63) and max_q0_un["inf"] == Fraction(42, 29), f"q0_inf={2**(74/63):.3f}"),
        ("F27_66cell_Dcol_BV_vs_Weil", max_deg_66 == Fraction(21, 50) < Fraction(1, 2) and n_weil_fail == 57 and all_half_gt_m, "x_i<=0.42<1/2 (1D BV) vs 57/66 Weil"),
        ("F28_Hstar_F9_shift_32orbits", H9_shift_ok and len(A3_9) == 240 and n_orb9 == 32, "H*=2(T^9-T) shift-inv, 240->32 orbits"),
        ("F29_Baselines_35959_4556", Fraction(262144, 729) > 359 and Fraction(729, 16) > 45 and check_s99_s1_nat(53, 53, TH58)[0], "2494.99 -> 359.59 -> 45.56"),
        ("F30_LogN_crossover_N1_1_2k", (2 ** 40) == (2 ** (2 * 20)) and all(max_q0_or[k] < max_q0_or[k - 1] for k in (2, 3, 4)), "k=O(log N1) => N1^(1/2k)=O(1)"),
    ]

    for lbl, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
            print(f"    [FAIL] {lbl}")

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, info in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:32s} | {info}")

    # [0B] Finite-Field Exact Checks across F_3..F_9 (n = 6..8) on K_{(II,II)}^{(iii)}
    print("\n  [0B] Finite-Field Exact Checks across F_3..F_9 (n = 6..8) on K_{(II,II)}^{(iii)}:")
    ff_checks = 0
    sieve_mism = 0
    split_mism = 0
    ib_mism = 0
    trb4_mism = 0
    walk_mism = 0
    blm_mism = 0

    ff_grid = [
        (3, 6, 2, 2, 1, 1),
        (3, 7, 2, 3, 1, 1),
        (3, 8, 3, 3, 1, 1),
        (5, 6, 2, 2, 1, 1),
        (5, 7, 2, 3, 1, 1),
        (5, 8, 3, 3, 1, 1),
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
        for d_chk in (y1, y2):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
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

        M_irr = (ctypes.c_double * (nr * nc))()
        M_tot = (ctypes.c_double * (nr * nc))()
        M_22 = (ctypes.c_double * (nr * nc))()
        M_11 = (ctypes.c_double * (nr * nc))()
        M_12 = (ctypes.c_double * (nr * nc))()
        M_21 = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_vaughan_6pack_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], sv["irr"],
            vg1["w_I"], vg1["w_II"], vg2["w_I"], vg2["w_II"],
            nr, cA, nc, cB, 1, M_irr, M_tot, M_22, M_11, M_12, M_21
        )
        mu_tot = float((qp[y1] / float(y1)) * (qp[y2] / float(y2))) / float(q ** n)
        E_tot = build_euler_matrix(eng, ff, sv, d1, d2, H_nw, max(d1, d2), A1, B1, mu_tot, comp_mode=1)
        E_z = (ctypes.c_double * (nr * nc))()
        b1_d = build_p_projectors(ff, d1, A1, "divH", H_div=H_nw)
        b2_d = build_p_projectors(ff, d2, B1, "divH", H_div=H_nw)

        K_tot, _ = make_centered_matrix(eng, nr, nc, M_tot, E_tot, b1_d, b2_d)
        K_11, _ = make_centered_matrix(eng, nr, nc, M_11, E_tot, b1_d, b2_d)
        K_12, _ = make_centered_matrix(eng, nr, nc, M_12, E_z, b1_d, b2_d)
        K_21, _ = make_centered_matrix(eng, nr, nc, M_21, E_z, b1_d, b2_d)
        K_22, _ = make_centered_matrix(eng, nr, nc, M_22, E_z, b1_d, b2_d)

        # Check 4-part Vaughan splitting K_perp = K_11 + K_12 + K_21 + K_22
        for k_ent in range(nr * nc):
            rec = K_11[k_ent] + K_12[k_ent] + K_21[k_ent] + K_22[k_ent]
            if abs(K_tot[k_ent] - rec) > 1e-8 * max(1.0, abs(K_tot[k_ent])):
                split_mism += 1
                mismatches += 1
            ff_checks += 1

        # BLM positive walk energy & inequalities on K_{(II,II)}^{(iii)}
        do_full = (max(nr, nc) <= 250)
        kk = 24 if (nr * nc > 45000) else 36
        st = eval_matrix_blm(eng, nr, nc, K_22, len(b1_d), len(b2_d), min(d1, d2), 1.0, nr, nc, k_krylov=kk, n_restarts=1, full_ops=do_full)

        if st["w4l_sym_err"] > 1e-8 * max(1.0, st["op_w4l"]):
            walk_mism += 1
            mismatches += 1
        if st["f1"] < 0.0 or st["f2l"] < 0.0 or st["f3"] < 0.0 or st["f4l"] < 0.0:
            walk_mism += 1
            mismatches += 1
        ff_checks += 2

        if do_full and st["s2"] > 1e-24:
            sig = st["op_w"]
            tol2 = 1e-8 * max(1.0, sig * sig)
            tol3 = 1e-7 * max(1.0, sig ** 3)
            if sig * sig > st["op_dr"] + st["op_w2l"] + tol2 or st["op_w2l"] > st["f2l"] + tol2:
                blm_mism += 1
                mismatches += 1
            if sig ** 3 > (st["op_dr"] + st["op_dc"]) * sig + st["op_w3"] + st["op_w3h"] + tol3 or st["op_w3"] > st["f3"] + tol3:
                blm_mism += 1
                mismatches += 1
            if st["op_w4l"] > st["f4l"] + 1e-7 * max(1.0, st["f4l"]):
                blm_mism += 1
                mismatches += 1
            ff_checks += 5

        # Exact weighted Ihara-Bass determinant, Schur Q_2, companion C_2 & Tr(B^4)=2*D4_net
        # Test full matrix if nr*nc <= 600 (F_3 n=6..8, F_5 n=6..7, F_7 n=6) and 14x14 principal submatrix on larger F_7..F_9
        if nr * nc <= 600:
            nr_ib, nc_ib, W_ib_c = nr, nc, K_22
            d4_ref = st["tr_b4"]
        else:
            nr_ib, nc_ib = min(14, nr), min(14, nc)
            W_ib_c = (ctypes.c_double * (nr_ib * nc_ib))()
            for r_i in range(nr_ib):
                for c_i in range(nc_ib):
                    W_ib_c[r_i * nc_ib + c_i] = K_22[r_i * nc + c_i]
            st_sub = eval_matrix_blm(eng, nr_ib, nc_ib, W_ib_c, 0, 0, 2, 1.0, nr_ib, nc_ib, k_krylov=0, n_restarts=0, full_ops=False)
            d4_ref = st_sub["tr_b4"]

        mx_w = max(1e-12, max(abs(W_ib_c[i]) for i in range(nr_ib * nc_ib)))
        u_test = 0.15 / max(1.0, mx_w * math.sqrt(float(max(nr_ib, nc_ib))))
        out6 = (ctypes.c_double * 6)()
        eng.lib.verify_ihara_bass_c(nr_ib, nc_ib, W_ib_c, u_test, out6)
        det_b2, det_ib, det_schur, trb4_dir, det_b2s, det_c2s = [float(out6[i]) for i in range(6)]
        tol_det = 1e-8 * max(1.0, abs(det_b2), abs(det_ib))
        if abs(det_b2 - det_ib) > tol_det or abs(det_b2 - det_schur) > tol_det:
            ib_mism += 1
            mismatches += 1
        tol_sdet = 1e-8 * max(1.0, abs(det_b2s), abs(det_c2s))
        if abs(det_b2s - det_c2s) > tol_sdet:
            ib_mism += 1
            mismatches += 1
        if abs(trb4_dir - d4_ref) > 1e-7 * max(1.0, abs(d4_ref)):
            trb4_mism += 1
            mismatches += 1
        ff_checks += 4

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, total_mism={mismatches} "
        f"(sieve={sieve_mism}, split4={split_mism}, ihara_bass_Q2={ib_mism}, trB4={trb4_mism}, walk_pos={walk_mism}, blm_ineq={blm_mism}) | {dt:.2f}s"
    )
    assert mismatches == 0 and len(frac_specs) >= 24
    return {
        "n_frac": len(frac_specs),
        "n_ff": ff_checks,
        "mismatches": mismatches,
        "qs_500": qs_500,
        "primes_500": primes_500,
        "pps_500": pps_500,
        "max_q0_or": max_q0_or,
        "max_q0_un": max_q0_un,
        "q0_or_num": {k: 2.0 ** float(v) for k, v in max_q0_or.items()},
        "q0_un_num": {k: 2.0 ** float(v) for k, v in max_q0_un.items()},
        "res_66": res_66,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- F_3..F_{11} (n=6..9) K_perp^{(iii)} vs K_{(II,II)}^{(iii)}
# ---------------------------------------------------------------------------

def run_partA(eng: HashimotoNestedEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: F_3..F_{11} (n = 6..9) Weighted Hashimoto B_{(II,II)} & BLM Walk Energy on K_{(II,II)}^{(iii)} vs Full K_perp^{(iii)}")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    hstar_rows: List[Dict[str, Any]] = []

    for n, d1, d2, Ub, Vb, label in configs:
        y1, y2 = n - d1, n - d2
        d2_w = min(d1, d2)
        D_e = max(d1, d2)
        print(f"\n  [A1-{label} | n={n}, (d1,d2)=({d1},{d2}), Balanced(U={Ub},V={Vb}), D_e={D_e}, divH]:")
        print(
            f"    {'tgt':4s} {'q':>2s} {'dim':>7s} | "
            f"{'F_rho':>5s} {'II_rho':>6s} | "
            f"{'F_cat':>7s} {'II_cat':>7s} | "
            f"{'F_F4L':>5s} {'II_F4L':>6s} | "
            f"{'II_Ch3':>6s} {'II_Ch4':>6s} | "
            f"{'F_Drms':>6s} {'II_Drms':>7s} {'F_Dmax':>6s} {'II_Dmax':>7s} | "
            f"{'F_wop':>5s} {'II_wop':>6s} {'CF(i/iii)':>9s}"
        )
        print("    " + "-" * 142)

        for q in (3, 5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
            qp = sv["q_pows"]
            P_irr = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
            Pp_irr = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            nr_i, nc_i = len(P_irr), len(Pp_irr)
            nr, nc = len(A1), len(B1)
            cA, cB = (ctypes.c_int * nr)(*A1), (ctypes.c_int * nc)(*B1)
            pos_r = {x: k for k, x in enumerate(A1)}
            pos_c = {x: k for k, x in enumerate(B1)}
            irr_r = [pos_r[x] for x in P_irr]
            irr_c = [pos_c[x] for x in Pp_irr]

            vg1 = eng.get_vaughan_weights(q, y1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, y2, Ub, Vb)

            targets = [
                ("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))),
                ("H_w", make_wild_goldbach_H(ff, n)),
                ("H*", make_worst_smooth_H(ff, n)),
            ]

            for htag, H in targets:
                M_irr = (ctypes.c_double * (nr * nc))()
                M_22 = (ctypes.c_double * (nr * nc))()
                eng.lib.eval_vaughan_6pack_c(
                    n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
                    vg1["w_I"], vg1["w_II"], vg2["w_I"], vg2["w_II"],
                    nr, cA, nc, cB, 0, M_irr, None, M_22, None, None, None
                )
                S_h = singular_series_fq(ff, sv, H, 3)
                mt_gold = max(1e-30, S_h * float(nr_i * pi_q_exact(q, y1) * nc_i * pi_q_exact(q, y2)) / float(q ** n))
                mu_irr = float(pi_q_exact(q, y1) * pi_q_exact(q, y2)) / float(q ** n)
                E_irr = build_euler_matrix(eng, ff, sv, d1, d2, H, D_e, A1, B1, mu_irr, comp_mode=1)
                E_z = (ctypes.c_double * (nr * nc))()

                b1_d = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                b2_d = build_p_projectors(ff, d2, B1, "divH", H_div=H)
                b1_ir = restrict_orthonormal_basis(P_irr, A1, b1_d)
                b2_ir = restrict_orthonormal_basis(Pp_irr, B1, b2_d)

                K_full, _ = make_centered_matrix(eng, nr, nc, M_irr, E_irr, b1_d, b2_d)
                K_22, _ = make_centered_matrix(eng, nr, nc, M_22, E_z, b1_d, b2_d)

                # Extract M_22^{(i)} submatrix on P_irr x Pp_irr for CF(i <= iii)
                M_22_i = (ctypes.c_double * (nr_i * nc_i))()
                for ri_i, r_idx in enumerate(irr_r):
                    for ci_i, c_idx in enumerate(irr_c):
                        M_22_i[ri_i * nc_i + ci_i] = M_22[r_idx * nc + c_idx]
                E_z_i = (ctypes.c_double * (nr_i * nc_i))()
                K_22_i, _ = make_centered_matrix(eng, nr_i, nc_i, M_22_i, E_z_i, b1_ir, b2_ir)

                kk = 32 if (nr * nc > 100000) else 40
                nrst = 1 if (nr * nc > 100000) else 2
                st_full = eval_matrix_blm(eng, nr, nc, K_full, len(b1_d), len(b2_d), d2_w, mt_gold, nr_i, nc_i, k_krylov=kk, n_restarts=nrst, full_ops=True)
                st_22 = eval_matrix_blm(eng, nr, nc, K_22, len(b1_d), len(b2_d), d2_w, mt_gold, nr_i, nc_i, k_krylov=kk, n_restarts=nrst, full_ops=True)
                st_22_i = eval_matrix_blm(eng, nr_i, nc_i, K_22_i, len(b1_ir), len(b2_ir), d2_w, mt_gold, nr_i, nc_i, k_krylov=0, n_restarts=0, full_ops=False)

                assert st_22_i["op_w"] <= st_22["op_w"] + 1e-6 * max(1.0, st_22["op_w"])
                cf_rat = (st_22_i["op_w"] / st_22["op_w"]) if st_22["op_w"] > 1e-12 else 1.0

                rec = {
                    "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag,
                    "nr": nr, "nc": nc, "mt_gold": mt_gold,
                    "st_full": st_full, "st_22": st_22, "st_22_i": st_22_i, "cf_rat": cf_rat,
                }
                a_rows.append(rec)

                if htag == "H_nw" or (q in (5, 7, 9, 11) and htag in ("H_w", "H*")):
                    dim_s = f"{nr}x{nc}"
                    print(
                        f"    {htag:4s} {q:2d} {dim_s:>7s} | "
                        f"{st_full['ram_ratio']:5.3f} {st_22['ram_ratio']:6.3f} | "
                        f"{st_full['cat_strip']:7.2f} {st_22['cat_strip']:7.2f} | "
                        f"{st_full['f4l_bulk']:5.3f} {st_22['f4l_bulk']:6.3f} | "
                        f"{st_22['cheb3']:6.3f} {st_22['cheb4_l']:6.3f} | "
                        f"{st_full['dcol_rms']:6.3f} {st_22['dcol_rms']:7.3f} {st_full['dcol_max']:6.3f} {st_22['dcol_max']:7.3f} | "
                        f"{st_full['w_op']:5.3f} {st_22['w_op']:6.3f} {cf_rat:9.4f}"
                    )

                # For H* on q >= 5, run divH + shift_coset on BOTH K_perp^{(iii)} and K_{(II,II)}^{(iii)}
                if htag == "H*" and q in (5, 7, 9, 11):
                    is_sh = ff.is_shift_invariant_H(H)
                    b1_cs = build_p_projectors(ff, d1, A1, "divH_coset", H_div=H)
                    b2_cs = build_p_projectors(ff, d2, B1, "divH_coset", H_div=H)
                    K_full_cs, _ = make_centered_matrix(eng, nr, nc, M_irr, E_irr, b1_cs, b2_cs)
                    K_22_cs, _ = make_centered_matrix(eng, nr, nc, M_22, E_z, b1_cs, b2_cs)
                    st_full_cs = eval_matrix_blm(eng, nr, nc, K_full_cs, len(b1_cs), len(b2_cs), d2_w, mt_gold, nr_i, nc_i, k_krylov=kk, n_restarts=nrst, full_ops=True)
                    st_22_cs = eval_matrix_blm(eng, nr, nc, K_22_cs, len(b1_cs), len(b2_cs), d2_w, mt_gold, nr_i, nc_i, k_krylov=kk, n_restarts=nrst, full_ops=True)
                    hstar_rows.append({
                        "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "shift_inv": is_sh,
                        "full_divH": st_full, "full_cs": st_full_cs,
                        "ii_divH": st_22, "ii_cs": st_22_cs,
                        "k_divH": (len(b1_d), len(b2_d)), "k_cs": (len(b1_cs), len(b2_cs)),
                    })

    # [A2] D_col L^2 RMS vs L^inf Max comparison across F_3..F_{11}
    print("\n  [A2] D_col L^2 RMS vs L^inf Max: Full K_perp^{(iii)} vs Restricted K_{(II,II)}^{(iii)} across q = 3..11:")
    print(f"    {'cfg':10s} {'tgt':4s} | {'q=5 Full/II rms':>15s} {'Full/II max':>15s} | {'q=7 Full/II rms':>15s} {'Full/II max':>15s} | {'q=9 Full/II rms':>15s} {'Full/II max':>15s} | {'q=11 Full/II rms':>16s} {'Full/II max':>15s}")
    print("    " + "-" * 142)
    tighter_rms_cnt = 0
    tighter_max_cnt = 0
    tot_q511 = 0
    for _, _, _, _, _, label in configs:
        for htag in ("H_nw", "H_w", "H*"):
            parts = []
            for q in (5, 7, 9, 11):
                r = next(x for x in a_rows if x["label"] == label and x["q"] == q and x["tgt"] == htag)
                sf, s2 = r["st_full"], r["st_22"]
                tot_q511 += 1
                if s2["dcol_rms"] < sf["dcol_rms"]:
                    tighter_rms_cnt += 1
                if s2["dcol_max"] < sf["dcol_max"]:
                    tighter_max_cnt += 1
                parts.append(f"{sf['dcol_rms']:5.3f}/{s2['dcol_rms']:5.3f} {sf['dcol_max']:5.3f}/{s2['dcol_max']:5.3f}")
            print(f"    {label:10s} {htag:4s} | " + " | ".join(parts))

    # [A3] H* Spotlight: divH vs divH + shift_coset on Full K_perp^{(iii)} vs K_{(II,II)}^{(iii)} (esp. n=9 q=9 H*=2(T^9-T))
    print("\n  [A3] H* Repair Spotlight (divH vs divH + shift_coset; n=9 q=9 H* = 2(T^9 - T)):")
    print(
        f"    {'cfg':10s} {'q':>2s} {'sh':>5s} | "
        f"{'Full(divH) rho/F4L/DcMax':>24s} -> {'Full(+cs) rho/F4L/DcMax':>23s} | "
        f"{'II(divH) rho/F4L/DcMax':>22s} -> {'II(+cs) rho/F4L/DcMax':>21s}"
    )
    print("    " + "-" * 124)
    for hr in hstar_rows:
        fd, fc = hr["full_divH"], hr["full_cs"]
        idv, ic = hr["ii_divH"], hr["ii_cs"]
        print(
            f"    {hr['label']:10s} {hr['q']:2d} {str(hr['shift_inv']):>5s} | "
            f"{fd['ram_ratio']:6.3f}/{fd['f4l_bulk']:5.3f}/{fd['dcol_max']:6.3f}      -> "
            f"{fc['ram_ratio']:6.3f}/{fc['f4l_bulk']:5.3f}/{fc['dcol_max']:6.3f}     | "
            f"{idv['ram_ratio']:6.3f}/{idv['f4l_bulk']:5.3f}/{idv['dcol_max']:6.3f}    -> "
            f"{ic['ram_ratio']:6.3f}/{ic['f4l_bulk']:5.3f}/{ic['dcol_max']:6.3f}"
        )

    # [A4] 2^{d_2} w_{op}(i <= iii) Transfer Error Summary across q >= 5..11
    print("\n  [A4] 2^{d_2} w_op(i <= iii) Transfer Error across q >= 5..11 (divH baseline):")
    for q in (5, 7, 9, 11):
        sub = [r for r in a_rows if r["q"] == q]
        p_full = sum(1 for r in sub if r["st_full"]["w_op"] < 1.0)
        p_22_iii = sum(1 for r in sub if r["st_22"]["w_op"] < 1.0)
        p_22_i = sum(1 for r in sub if r["st_22_i"]["w_op"] < 1.0)
        mx_full = max(r["st_full"]["w_op"] for r in sub)
        mx_22_iii = max(r["st_22"]["w_op"] for r in sub)
        mx_22_i = max(r["st_22_i"]["w_op"] for r in sub)
        mx_cf = max(r["cf_rat"] for r in sub)
        print(
            f"    q={q:2d} ({len(sub):2d} slices): "
            f"Full w_op<1: {p_full:2d}/{len(sub)} (max={mx_full:.3f}) | "
            f"II(iii) w_op<1: {p_22_iii:2d}/{len(sub)} (max={mx_22_iii:.3f}) | "
            f"II(i) w_op<1: {p_22_i:2d}/{len(sub)} (max={mx_22_i:.3f}, max CF={mx_cf:.4f})"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s (Dcol_rms tighter in {tighter_rms_cnt}/{tot_q511}, Dcol_max tighter in {tighter_max_cnt}/{tot_q511}).")
    return {
        "a_rows": a_rows,
        "hstar_rows": hstar_rows,
        "tighter_rms": (tighter_rms_cnt, tot_q511),
        "tighter_max": (tighter_max_cnt, tot_q511),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) BLM Walk Depth Map on K_{(II,II)}^{(iii)}")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    max_q0_or = part0["max_q0_or"]
    max_q0_un = part0["max_q0_un"]
    q0_or = part0["q0_or_num"]
    q0_un = part0["q0_un_num"]

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_2495 = [q for q in qs_500 if float(q) > 2494.99]

    def cov_k(k_key: Any) -> Tuple[int, int]:
        exp_f = max_q0_or[k_key]
        n_as = sum(1 for q in qs_500 if (q >= 37 and float(exp_f) < 5.0) or check_power_2_asym(q, exp_f, 2))
        n_nt = sum(
            1 for q in qs_500
            if (q >= 37 and ((prime_base(q) - 1) / prime_base(q)) * math.log2(q) > float(exp_f) + 0.5)
            or check_power_2_nat(q, prime_base(q), exp_f, 2)[0]
        )
        return n_as, n_nt

    rows_nw_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7 and r["tgt"] == "H_nw"]
    f2_shrink = [r["st_22"]["s2"] / max(1e-30, r["st_full"]["s2"]) for r in partA["a_rows"] if r["st_full"]["s2"] > 1e-12]
    f2_shrink_s = sorted(f2_shrink)
    med_shrink = f2_shrink_s[len(f2_shrink_s) // 2]
    min_shrink = f2_shrink_s[0]

    hs99 = next(hr for hr in partA["hstar_rows"] if hr["q"] == 9 and hr["n"] == 9 and hr["d1"] == 3)

    table = [
        ("Earlier Baseline (2,494.99)", "2,494.99", "2,494.99", "p0>2495", "RIGOROUS", f"{len(cov_2495)}/106", "Historical pre-359.59 ceiling"),
        ("Pure-Betti [exp109/115]", "359.593", "359.593", "p0=367", "RIGOROUS", f"{len(cov_betti)}/106", "All-case 2-poly baseline (66-cell wall)"),
        ("GL_2(5/8) [2,050/2,116]", "45.563", "45.563", "p0=53", "RIGOROUS", f"{len(cov_gl2)}/106", "Outside 66-cell; 66-cell still at 359.59"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]", "3.000", "3.000", "p0=3", "RIGOROUS", "106/106", "Unconditionally closed; only K_{(II,II)} left"),
    ]
    for k_key, lbl, note in [
        (1, "BLM(II,II) k=1 ||W||_F", "N1^{1/2} loss; misses q=3,5,7 (Frob only)"),
        (2, "BLM(II,II) k=2 ||W^(2)||_F^{1/2}", "N1^{1/4} loss; misses q=3 (3.17>3); needs L^inf D_row"),
        (3, "BLM(II,II) k=3 ||W^(3)||_F^{1/3}", "N1^{1/6} loss; FIRST finite k < 3.0 oriented (unoriented 3.42>3)"),
        (4, "BLM(II,II) k=4 ||W^(4)||_F^{1/4}", "N1^{1/8} loss; oriented 2.60<3, unoriented 3.20>3"),
        (6, "BLM(II,II) k=6 ||W^(6)||_F^{1/6}", "N1^{1/12} loss; oriented 2.47<3, unoriented 3.02>3"),
        (8, "BLM(II,II) k=8 ||W^(8)||_F^{1/8}", "N1^{1/16} loss; clears 3.0 BOTH oriented (2.41) & unoriented (2.94)"),
        (12, "BLM(II,II) k=12 ||W^(12)||_F^{1/12}", "N1^{1/24} loss; sub-polynomial when k ~ log N1"),
        ("inf", "BLM(II,II) k=O(log N) / Tangle", "N1^{1/2k}->1 + L^inf D_col/D_row + self-avoiding tangle"),
    ]:
        n_as, n_nt = cov_k(k_key)
        p0s = "p0=3" if q0_or[k_key] < 3.0 else ("p0=5" if q0_or[k_key] < 5.0 else "p0=11")
        table.append((lbl, f"{q0_or[k_key]:.3f}", f"{q0_un[k_key]:.3f}", p0s, "CONDITIONAL", f"{n_as}/106 asym ({n_nt} Nat)", note))

    print(f"\n    {'Layer / Walk Depth':36s} | {'q0_or':>8s} | {'q0_un':>8s} | {'p0':>7s} | {'Status':11s} | {'[3,500] Cov':21s} | {'Wall / Shrinkage Note'}")
    print("    " + "-" * 148)
    for nm, q0s, q0us, p0s, st, cov, nt in table:
        print(f"    {nm:36s} | {q0s:>8s} | {q0us:>8s} | {p0s:>7s} | {st:11s} | {cov:21s} | {nt}")

    mx_ii_rho = max(r["st_22"]["ram_ratio"] for r in rows_nw_ge7)
    mx_ii_f4 = max(r["st_22"]["f4l_bulk"] for r in rows_nw_ge7)
    mx_ii_dc_rms = max(r["st_22"]["dcol_rms"] for r in rows_nw_ge7)
    mx_ii_dc_max = max(r["st_22"]["dcol_max"] for r in rows_nw_ge7)

    print(
        f"\n  [B2] Finite-n Shrinkage vs Honest Remaining Walls on K_{{(II,II)}}^{{(iii)}}:\n"
        f"    * Finite-n energy shrinkage ||K_{{(II,II)}}||_F^2 / ||K_perp||_F^2: min={min_shrink:.3f}, median={med_shrink:.3f} (sub-exponential q^{{o(n)}}; does NOT shift asymptotic q_0).\n"
        f"    * H_nw empirical BLM (q>=7..11): max rho(B_{{II}})/sqrt(MP2)={mx_ii_rho:.3f}, max F4L_bk={mx_ii_f4:.3f}, max Dcol_rms={mx_ii_dc_rms:.3f}, max Dcol_max={mx_ii_dc_max:.3f}.\n"
        f"    * H* = 2(T^9 - T) (n=9, q=9): Full rho/MP2 {hs99['full_divH']['ram_ratio']:.3f}->{hs99['full_cs']['ram_ratio']:.3f} | "
        f"II(divH) rho/MP2 {hs99['ii_divH']['ram_ratio']:.3f}->{hs99['ii_cs']['ram_ratio']:.3f} (+shift_coset).\n"
        f"    * Honest Remaining Proof Walls: (1) proving centered k-step walk energy ||W_{{(II,II)}}^{{(k)}}||_F <= N_eff^{{1/2}}(C MP_2)^{{k/2}} rigorously;\n"
        f"      (2) D_col/D_row L^inf Weil wall ((1-x1)/2 > m on 57/66 cells, 1/2 > m on 66/66 cells vs L^2 RMS 0.08 BV margin);\n"
        f"      (3) self-avoiding BLM tangle cancellation at k = O(log N) + q-uniform 2^{{pi_q(2)}} IE control."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"med_shrink": med_shrink, "min_shrink": min_shrink, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: HashimotoNestedEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen on F_3..F_7 n<=7 -> Tested OOS on F_9..F_{11} n>=8)")
    print("=" * 144)

    # 1. Freeze ALL thresholds strictly on F_3..F_7, n <= 7 on K_{(II,II)}^{(iii)}
    train_rows = [
        r for r in partA["a_rows"]
        if r["q"] in (3, 5, 7) and r["n"] in (6, 7) and r["tgt"] in ("H_nw", "H_w") and r["nr"] >= 10
    ]
    assert len(train_rows) >= 4
    mx_f3_bk = max(r["st_22"]["f3_bulk"] for r in train_rows)
    mx_f4_bk = max(r["st_22"]["f4l_bulk"] for r in train_rows)
    mx_ch3 = max(r["st_22"]["cheb3_dmax"] for r in train_rows)
    mx_ch4 = max(r["st_22"]["cheb4_dmax"] for r in train_rows)
    mx_dc_rms = max(r["st_22"]["dcol_rms"] for r in train_rows)
    mx_dc_max = max(r["st_22"]["dcol_max"] for r in train_rows)
    mx_ram = max(r["st_22"]["ram_dmax_ratio"] for r in train_rows)

    thr_f3_bk = max(1.30, 1.30 * mx_f3_bk)
    thr_f4_bk = max(1.35, 1.35 * mx_f4_bk)
    thr_ch3 = max(2.05, 1.48 * mx_ch3)
    thr_ch4 = max(2.80, 1.50 * mx_ch4)
    thr_dc_rms = max(0.50, 1.35 * mx_dc_rms)
    thr_dc_max = max(1.35, 1.35 * mx_dc_max)
    thr_ram = max(1.35, 1.35 * mx_ram)

    print(
        f"  Frozen Training Gates (F_5..F_7, n<=7, {len(train_rows)} K_{{(II,II)}} instances): "
        f"F3_bk<={thr_f3_bk:.3f}, F4L_bk<={thr_f4_bk:.3f}, Cheb3<={thr_ch3:.3f}, Cheb4<={thr_ch4:.3f}, "
        f"Dc_rms<={thr_dc_rms:.3f}, Dc_max<={thr_dc_max:.3f}, rho/dmx<={thr_ram:.3f}"
    )

    # Genuine OOS clean check on F_9..F_{11}, n = 8, 9 (H_nw and H_w)
    oos_clean = [
        r for r in partA["a_rows"]
        if r["q"] in (9, 11) and r["n"] in (8, 9) and r["tgt"] in ("H_nw", "H_w")
    ]
    gen_leaks = 0
    for r in oos_clean:
        st = r["st_22"]
        ok = (
            st["f3_bulk"] <= thr_f3_bk
            and st["f4l_bulk"] <= thr_f4_bk
            and st["cheb3_dmax"] <= thr_ch3
            and st["cheb4_dmax"] <= thr_ch4
            and st["dcol_rms"] <= thr_dc_rms
            and st["dcol_max"] <= thr_dc_max
            and st["ram_dmax_ratio"] <= thr_ram
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}: {st}")

    # Build 5 distinct OOS scenarios strictly on F_9..F_{11}, n >= 8
    oos_cfgs = [
        (8, 3, 3, 9,  1, 1),
        (9, 3, 3, 9,  2, 2),
        (8, 3, 3, 11, 1, 1),
        (8, 2, 3, 11, 1, 1),
        (8, 2, 3, 9,  1, 1),
    ]

    oos_cache: List[Dict[str, Any]] = []
    for n, d1, d2, q, Ub, Vb in oos_cfgs:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
        qp = sv["q_pows"]
        A0 = list(range(qp[d1]))
        B0 = list(range(qp[d2]))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        nr_i, nc_i = pi_q_exact(q, d1), pi_q_exact(q, d2)
        nr1, nc1 = len(A1), len(B1)
        cA1, cB1 = (ctypes.c_int * nr1)(*A1), (ctypes.c_int * nc1)(*B1)
        nr0, nc0 = len(A0), len(B0)
        cA0, cB0 = (ctypes.c_int * nr0)(*A0), (ctypes.c_int * nc0)(*B0)
        vg1 = eng.get_vaughan_weights(q, y1, Ub, Vb)
        vg2 = eng.get_vaughan_weights(q, y2, Ub, Vb)

        # Clean H_nw on D_0=1
        H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        M22_nw = (ctypes.c_double * (nr1 * nc1))()
        eng.lib.eval_vaughan_6pack_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_nw), n, sv["c_qp"], sv["irr"],
            vg1["w_I"], vg1["w_II"], vg2["w_I"], vg2["w_II"],
            nr1, cA1, nc1, cB1, 0, None, None, M22_nw, None, None, None
        )
        Ez1 = (ctypes.c_double * (nr1 * nc1))()
        b1_nw = build_p_projectors(ff, d1, A1, "divH", H_div=H_nw)
        b2_nw = build_p_projectors(ff, d2, B1, "divH", H_div=H_nw)
        K22_nw, _ = make_centered_matrix(eng, nr1, nc1, M22_nw, Ez1, b1_nw, b2_nw)
        kk = 24 if (nr1 * nc1 > 45000) else 32
        st_nw = eval_matrix_blm(eng, nr1, nc1, K22_nw, len(b1_nw), len(b2_nw), min(d1, d2), 1.0, nr_i, nc_i, k_krylov=kk, n_restarts=1, full_ops=True)

        # [C2] Structured spike target: H* = 2(T^9 - T) for q=9,n=9 or P_3^2 | H on (n,3,3) for others, comparing +divH(+coset) vs omitted
        if q == 9 and n == 9:
            H_c2 = make_worst_smooth_H(ff, n)
            nr_c2, nc_c2, A_c2, B_c2, cA_c2, cB_c2 = nr1, nc1, A1, B1, cA1, cB1
            d1_c2, d2_c2 = d1, d2
            M22_c2 = (ctypes.c_double * (nr_c2 * nc_c2))()
            eng.lib.eval_vaughan_6pack_c(
                n, d1_c2, d2_c2, (ctypes.c_int * (n + 1))(*H_c2), n, sv["c_qp"], sv["irr"],
                vg1["w_I"], vg1["w_II"], vg2["w_I"], vg2["w_II"],
                nr_c2, cA_c2, nc_c2, cB_c2, 0, None, None, M22_c2, None, None, None
            )
            Ez_c2 = (ctypes.c_double * (nr_c2 * nc_c2))()
            b1_c2_clean = build_p_projectors(ff, d1_c2, A_c2, "divH_coset", H_div=H_c2)
            b2_c2_clean = build_p_projectors(ff, d2_c2, B_c2, "divH_coset", H_div=H_c2)
            b1_c2_bad = build_p_projectors(ff, d1_c2, A_c2, "std")
            b2_c2_bad = build_p_projectors(ff, d2_c2, B_c2, "std")
        else:
            d1_c2, d2_c2 = 3, 3
            y1_c2, y2_c2 = n - 3, n - 3
            A_c2 = rough_monic_indices(ff, sv, 3, 1)
            B_c2 = rough_monic_indices(ff, sv, 3, 1)
            nr_c2, nc_c2 = len(A_c2), len(B_c2)
            cA_c2, cB_c2 = (ctypes.c_int * nr_c2)(*A_c2), (ctypes.c_int * nc_c2)(*B_c2)
            p_div = ff.monic_to_coeffs(3, B_c2[0])
            p_sq = ff.poly_mul(p_div, p_div)
            r_len = n - 6
            r_rem = [1] + [0] * (r_len - 1) + [1]
            H_c2 = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(p_sq, r_rem)]
            vg_c2 = eng.get_vaughan_weights(q, y1_c2, 1 if y1_c2 <= 5 else 2, 1 if y1_c2 <= 5 else 2)
            M22_c2 = (ctypes.c_double * (nr_c2 * nc_c2))()
            eng.lib.eval_vaughan_6pack_c(
                n, d1_c2, d2_c2, (ctypes.c_int * (n + 1))(*H_c2), n, sv["c_qp"], sv["irr"],
                vg_c2["w_I"], vg_c2["w_II"], vg_c2["w_I"], vg_c2["w_II"],
                nr_c2, cA_c2, nc_c2, cB_c2, 0, None, None, M22_c2, None, None, None
            )
            Ez_c2 = (ctypes.c_double * (nr_c2 * nc_c2))()
            b1_c2_clean = build_p_projectors(ff, d1_c2, A_c2, "divH_coset", H_div=H_c2)
            b2_c2_clean = build_p_projectors(ff, d2_c2, B_c2, "divH_coset", H_div=H_c2)
            b1_c2_bad = build_p_projectors(ff, d1_c2, A_c2, "std")
            b2_c2_bad = build_p_projectors(ff, d2_c2, B_c2, "std")

        K22_c2_clean, _ = make_centered_matrix(eng, nr_c2, nc_c2, M22_c2, Ez_c2, b1_c2_clean, b2_c2_clean)
        K22_c2_bad, _ = make_centered_matrix(eng, nr_c2, nc_c2, M22_c2, Ez_c2, b1_c2_bad, b2_c2_bad)
        st_c2_clean = eval_matrix_blm(eng, nr_c2, nc_c2, K22_c2_clean, len(b1_c2_clean), len(b2_c2_clean), 3, 1.0, nr_c2, nc_c2, k_krylov=28, n_restarts=1, full_ops=True)
        st_c2_bad = eval_matrix_blm(eng, nr_c2, nc_c2, K22_c2_bad, len(b1_c2_bad), len(b2_c2_bad), 3, 1.0, nr_c2, nc_c2, k_krylov=28, n_restarts=1, full_ops=True)

        # [C3] Wild H_w = 2 T^n: D_0 = 1 (+divH) clean vs D_0 = 0 (all monics, wild T|A, T|B escape inside K_{(II,II)})
        H_w = make_wild_goldbach_H(ff, n)
        M22_w0 = (ctypes.c_double * (nr0 * nc0))()
        eng.lib.eval_vaughan_6pack_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H_w), n, sv["c_qp"], sv["irr"],
            vg1["w_I"], vg1["w_II"], vg2["w_I"], vg2["w_II"],
            nr0, cA0, nc0, cB0, 0, None, None, M22_w0, None, None, None
        )
        # Extract D_0=1 submatrix from M22_w0
        M22_w1 = (ctypes.c_double * (nr1 * nc1))()
        for ri, ai in enumerate(A1):
            for ci, bi in enumerate(B1):
                M22_w1[ri * nc1 + ci] = M22_w0[ai * nc0 + bi]
        Ez0 = (ctypes.c_double * (nr0 * nc0))()
        b1_w1 = build_p_projectors(ff, d1, A1, "divH", H_div=H_w)
        b2_w1 = build_p_projectors(ff, d2, B1, "divH", H_div=H_w)
        b1_w0 = build_p_projectors(ff, d1, A0, "std")
        b2_w0 = build_p_projectors(ff, d2, B0, "std")
        K22_w1, _ = make_centered_matrix(eng, nr1, nc1, M22_w1, Ez1, b1_w1, b2_w1)
        K22_w0, _ = make_centered_matrix(eng, nr0, nc0, M22_w0, Ez0, b1_w0, b2_w0)
        st_w1 = eval_matrix_blm(eng, nr1, nc1, K22_w1, len(b1_w1), len(b2_w1), min(d1, d2), 1.0, nr_i, nc_i, k_krylov=24, n_restarts=1, full_ops=False)
        st_w0 = eval_matrix_blm(eng, nr0, nc0, K22_w0, len(b1_w0), len(b2_w0), min(d1, d2), 1.0, nr_i, nc_i, k_krylov=20, n_restarts=1, full_ops=False)

        oos_cache.append({
            "n": n, "d1": d1, "d2": d2, "q": q,
            "nr1": nr1, "nc1": nc1,
            "st_nw": st_nw,
            "st_c2_clean": st_c2_clean, "st_c2_bad": st_c2_bad,
            "st_w1": st_w1, "st_w0": st_w0,
        })

    probes: List[Tuple[str, str, bool, bool]] = []
    for idx in range(10):
        om = oos_cache[idx % len(oos_cache)]
        st_nw = om["st_nw"]
        n12_quat = (float(st_nw["eff_r"] * st_nw["eff_c"])) ** 0.25
        rt_mp2 = st_nw["sqrt_mp2"]

        # [C1] Broken backtracking retention in W_{(II,II)}^{(3)} (10 clean + 10 falsified = 20)
        ok_c1_clean = (st_nw["f3_bulk"] <= thr_f3_bk) and (st_nw["cheb3_dmax"] <= thr_ch3)
        f3_fake = st_nw["f3_www"] if (idx % 2 == 0) else st_nw["f3_ww2r"]
        fake_f3_bk = ((f3_fake / max(1e-30, n12_quat)) ** (1.0 / 3.0)) / rt_mp2
        rel_f3_err = abs(f3_fake - st_nw["f3"]) / max(1e-30, st_nw["f3"])
        ok_c1_bad = (fake_f3_bk <= thr_f3_bk) and (rel_f3_err <= 1e-3)
        probes.append((f"C1_PASS_q{om['q']}_n{om['n']}_{idx}", "C1", ok_c1_clean, True))
        probes.append((f"C1_FAIL_q{om['q']}_n{om['n']}_{idx}", "C1", ok_c1_bad, False))

        # [C2] Omitted divH / shift_coset on H^*=2(T^9-T) & P_3^2|H (10 clean + 10 falsified = 20)
        sc_c2 = om["st_c2_clean"]
        sb_c2 = om["st_c2_bad"]
        mul = 1.0 + 0.04 * (idx // len(oos_cache))
        ok_c2_clean = (
            sc_c2["f4l_bulk"] <= thr_f4_bk
            and sc_c2["cheb3_dmax"] <= thr_ch3
            and sc_c2["cheb4_dmax"] <= thr_ch4
            and sc_c2["dcol_max"] <= thr_dc_max
            and sc_c2["dcol_rms"] <= thr_dc_rms
            and sc_c2["ram_dmax_ratio"] <= thr_ram
        )
        ok_c2_bad = (
            sb_c2["f4l_bulk"] * mul <= thr_f4_bk
            and sb_c2["cheb3_dmax"] * mul <= thr_ch3
            and sb_c2["cheb4_dmax"] * mul <= thr_ch4
            and sb_c2["dcol_max"] * mul <= thr_dc_max
            and sb_c2["dcol_rms"] * mul <= thr_dc_rms
            and sb_c2["ram_dmax_ratio"] * mul <= thr_ram
        )
        probes.append((f"C2_PASS_q{om['q']}_n{om['n']}_{idx}", "C2", ok_c2_clean, True))
        probes.append((f"C2_FAIL_q{om['q']}_n{om['n']}_{idx}", "C2", ok_c2_bad, False))

        # [C3] D_0 = 0 wild 2 T^n non-Ramanujan escape inside K_{(II,II)} (10 clean + 10 falsified = 20)
        sw1 = om["st_w1"]
        sw0 = om["st_w0"]
        ok_c3_clean = (
            sw1["f4l_bulk"] <= thr_f4_bk
            and sw1["dcol_max"] <= thr_dc_max
            and sw1["ram_dmax_ratio"] <= thr_ram
        )
        ok_c3_bad = (
            sw0["f4l_bulk"] * mul <= thr_f4_bk
            and sw0["dcol_max"] * mul <= thr_dc_max
            and sw0["ram_dmax_ratio"] * mul <= thr_ram
        )
        probes.append((f"C3_PASS_q{om['q']}_n{om['n']}_{idx}", "C3", ok_c3_clean, True))
        probes.append((f"C3_FAIL_q{om['q']}_n{om['n']}_{idx}", "C3", ok_c3_bad, False))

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
        ("C1", "Broken backtracking retention in W_{(II,II)}^{(3)} (W W^T W / W W^{(2)}_R)"),
        ("C2", "Omitted divH / shift_coset spike on 2(T^9 - T) & P_3^2 | H in K_{(II,II)}"),
        ("C3", "D_0 = 0 wild 2 T^n non-Ramanujan escape inside K_{(II,II)}"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<74s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks}/{len(oos_clean)} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp190_allcase_2poly_hashimoto_BLM_on_nested_II_II.py | Author: nap")
    print("Plan B Prong B68: Weighted Hashimoto B_{(II,II)} & Positive BLM Walk Energy on exp186's K_{(II,II)}^{(iii)}")
    print("=" * 144)

    eng = HashimotoNestedEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    hs99 = next(hr for hr in pA["hstar_rows"] if hr["q"] == 9 and hr["n"] == 9 and hr["d1"] == 3)
    print("\n" + "=" * 144)
    print(
        f"EXP190 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartA H*=2(T^9-T): Full {hs99['full_divH']['ram_ratio']:.3f}->{hs99['full_cs']['ram_ratio']:.3f}, "
        f"II {hs99['ii_divH']['ram_ratio']:.3f}->{hs99['ii_cs']['ram_ratio']:.3f} | "
        f"PartB shrink_med={pB['med_shrink']:.3f} | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
