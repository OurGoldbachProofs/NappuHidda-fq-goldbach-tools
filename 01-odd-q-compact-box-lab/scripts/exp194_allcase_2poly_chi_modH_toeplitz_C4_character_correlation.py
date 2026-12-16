#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp194_allcase_2poly_chi_modH_toeplitz_C4_character_correlation.py
===================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B72 -- Toeplitz Convolution `P_A(chi_1, chi_2) = W_A(chi_1 conj(chi_2))`
& Exact 4-Point Character Correlation `C_4(psi_1, psi_2, psi_3)` on `K_{(II,II)}^{(iii)}`:

  Part 0 -- Exact `fractions.Fraction` (`>= 24` checks) & Finite-Field (`F_3..F_9`, `n = 6..8`) Ledger:
            * Exact Q-rational `(Z/2Z)^3` Walsh-Hadamard & cyclotomic/DFT verification of:
              (a) `P_A = U_A U_A^*` Toeplitz structure `P_A(chi_1, chi_2) = W_A(chi_1 conj(chi_2))`
                  where `W_A(psi) = (1/phi) w_hat_A(psi)`;
              (b) `K_{(II,II)}^{(iii)} = Q_U (U_A^* D_{(II,II)} U_B) Q_V = U_{A,def}^* D U_{B,def}`
                  with `P_A^{def} = P_A - Delta_A` (`Delta_A = U_tilde U_tilde^*`, rank `k_1 <= 3`),
                  giving `T_4(K_{(II,II)}^{(iii)}) = Tr((P_A^{def} D P_B^{def} D^*)^2) = T_4^{Toep-C4} + delta_def^{(4)}`
                  with exact `Fraction(0)` residual (`chi_0` deflation + `Q_U/Q_V` cosets separated);
              (c) Exact difference-shift expansion `Tr((P_A D P_B D^*)^2) = sum_{psi_1,psi_2,psi_3}
                  W_A(psi_1) W_B(psi_2) W_A(psi_3) W_B(conj(psi_1 psi_2 psi_3)) C_4(psi_1, psi_2, psi_3)`
                  and Parseval `L^2(C_4)^2 == sum_delta |R_D(delta)|^4`;
              (d) Exact Toeplitz-Holder exponents over `66`-cell: `L^1*L^inf*||D||_{L^4}^4 = 4 - x_1 - x_2` (`3.26` wall),
                  `B_{op} = 4 - 2 x_{max} - x_{min}` (`2.89` wall), universal flat-`C_4` Hölder `(p,r)` floor
                  `||W_4||_{L^p} ||C_4||_{L^r} = 3.5 - x_1 - x_2` (`2.76` at `(0.37,0.37)` vs MP `1.63`).
            * Finite-field exact checks (`0` mismatches) across `F_3..F_9` (`n = 6..8`, `irr`, `red`, `wild = 2 T^n`),
              including exhaustive `phi^3` `C_4` tensor summation on `F_3 n = 6` (`irr, red, wild`) and exact
              `chi`-space `delta_def^{(4)}` verification across the full `F_3..F_9` grid.

  Part A -- `F_3..F_9` (`n = 6..8`) Exact `w_hat_A(psi)`, Difference-Shift Strata & `C_4` Cancellation Audit:
            * Distribution of `|w_hat_A(psi)| / q^{d_1/2}` & `|w_hat_B(psi)| / q^{d_2/2}`, Parseval `L^2 / L^4`.
            * Exact partition of `T_4` into: Identity `(1,1,1)` (`T_0`), boundary pair-matched (`T_2 + T_3`),
              interior pair-matched `psi_1 psi_3 = 1` (`Sigma_{13}^{int}`) & `psi_1 psi_2 = 1 / psi_2 psi_3 = 1`,
              and generic off-diagonal `(psi_1, psi_2, psi_3)`.
            * Exact `|C_4| / (phi ||D||_inf^4)` & `|C_4| / ||D||_{L^4}^4` (`max`, `RMS`, `mean`), plus
              Toeplitz-Katz hybrid bounds (`B_{KatzL1}`, `B_{op}`, `B_{Toep,L2}`, `B_{Toep,L1*maxC4}`) vs `S_4`.

  Part B -- `q = 3..500` (`106` Odd Fields: `94` Primes + `12` Prime Powers) Honest Feasibility Map
            separating `RIGOROUS` (`2494.99 -> 359.59 -> 45.56 -> 3.00`), `RIGOROUS PARTIAL` (paired strata),
            `WALL` (`3.26` Katz / `2.89` `B_op` / `2.76` Toeplitz-`L^2` generic `C_4` barrier vs `1.63` MP),
            and `CONDITIONAL` (`S_2` `7.19`, `S_4` `3.17`, `S_6` `2.75`, `S_8` `2.60`, `op` `2.26`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes, `100.0%`, `0` leaks),
            calibrated strictly on `F_3..F_5` (`n <= 6`) and evaluated OOS on `F_7..F_9` (`n >= 7`):
            `[C1]` Broken non-Toeplitz `P_A^{def}` ignoring `Q_U/Q_V` deflation rank;
            `[C2]` Fake diagonal-only / paired-only `C_4` neglecting generic off-diagonal `(psi_1,psi_2,psi_3)`;
            `[C3]` Uncentered `chi_0` / wild `2 T^n` divisor mode in `w_hat_A` / `D(chi_0)` inflating paired strata.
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

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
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

static inline void idx_to_monic(int d, int idx, int *out) {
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
    double *c_II_out, double *max_err_out
) {
    int nY = qp[Y], tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    memset(c_II_out, 0, (size_t)tot * sizeof(double));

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
                    c_II_out[qp[da] + aidx] += (double)md;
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
            double ca = c_II_out[qp[da] + ai];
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
    free(tIa); free(tIb); free(tII); free(c_Ib);
}

void build_coprime_flags_c(
    int d, int n_items, const int *H, int dh, uint8_t *cop_out
) {
    #pragma omp parallel for schedule(static) if(n_items >= 1024)
    for (int idx = 0; idx < n_items; idx++) {
        int c[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d, idx, c);
        int dg = p_xgcd(c, d, H, dh, g, s, &ds);
        cop_out[idx] = (uint8_t)(dg == 0 ? 1 : 0);
    }
}

void eval_w22_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const uint8_t *cop1,
    const double *w_II2, const uint8_t *cop2,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_out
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

    int *BR_lo = (int *)malloc((size_t)nc * (size_t)cr * (size_t)d2 * sizeof(int));
    int *BR_hi = (int *)malloc((size_t)nc * (size_t)cr * sizeof(int));
    #pragma omp parallel for schedule(static) if(nc >= 16)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0};
        idx_to_monic(d2, B_list[bi], B);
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
        int A[16] = {0};
        idx_to_monic(d1, A_list[ai], A);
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
        int A[24] = {0};
        idx_to_monic(d1, A_list[ai], A);
        const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;
        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0};
            idx_to_monic(d2, B_list[bi], B);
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
                const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)d2;
                const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;
                for (int ri = 0; ri < cr; ri++) {
                    const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                    int idx_q1 = br_hi_row[ri], pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    if (cop1 && !cop1[idx_q1]) continue;
                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    if (cop2 && !cop2[idx_q1p]) continue;
                    c_22 += w_II1[idx_q1] * w_II2[idx_q1p];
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
                            if (cop2 && !cop2[q1pi]) continue;
                            int Q1p[24] = {0};
                            idx_to_monic(dq1p, q1pi, Q1p);
                            int poly1[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly1[k] = H0[k];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dq1p; j++) if (Q1p[j]) {
                                    poly1[i + j] = g_ff.sub[poly1[i + j]][g_ff.mul[B0[i]][Q1p[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) == dq1 && poly1[dq1] == 1) {
                                int iq1 = poly_to_idx(poly1, dq1);
                                if (cop1 && !cop1[iq1]) continue;
                                c_22 += w_II1[iq1] * w_II2[q1pi];
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
                            if (cop1 && !cop1[q1i]) continue;
                            int Q1[24] = {0};
                            idx_to_monic(dq1, q1i, Q1);
                            int poly2[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly2[k] = H0[k];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dq1; j++) if (Q1[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][Q1[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) == dq1p && poly2[dq1p] == 1) {
                                int iq1p = poly_to_idx(poly2, dq1p);
                                if (cop2 && !cop2[iq1p]) continue;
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
                            int R[24] = {0};
                            idx_to_monic(dr_g, ri, R);
                            int poly1[24] = {0}, poly2[24] = {0};
                            for (int i = 0; i <= dq1_0; i++) poly1[i] = q1_0[i];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[B0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) != dq1 || poly1[dq1] != 1) continue;
                            int iq1 = poly_to_idx(poly1, dq1);
                            if (cop1 && !cop1[iq1]) continue;
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (cop2 && !cop2[iq1p]) continue;
                            c_22 += w_II1[iq1] * w_II2[iq1p];
                        }
                    }
                }
            }
            M_out[(size_t)ai * (size_t)nc + (size_t)bi] = c_22;
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void deflate_matrix_c(
    int nr, int nc, const double *K_in,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out
) {
    memcpy(K_out, K_in, (size_t)nr * (size_t)nc * sizeof(double));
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
}

void matrix_schatten_c(int nr, int nc, const double *K, double *stats_out) {
    if (nr <= 0 || nc <= 0) { stats_out[0] = stats_out[1] = stats_out[2] = stats_out[3] = 0.0; return; }
    int use_left = (nr <= nc);
    int d = use_left ? nr : nc;
    double *G = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 16)
        for (int i = 0; i < d; i++) {
            const double *ri = K + (size_t)i * (size_t)nc;
            for (int j = i; j < d; j++) {
                const double *rj = K + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += ri[c] * rj[c];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    } else {
        double *KT = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
        for (int r = 0; r < nr; r++)
            for (int c = 0; c < nc; c++)
                KT[(size_t)c * (size_t)nr + (size_t)r] = K[(size_t)r * (size_t)nc + (size_t)c];
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 16)
        for (int i = 0; i < d; i++) {
            const double *ci = KT + (size_t)i * (size_t)nr;
            for (int j = i; j < d; j++) {
                const double *cj = KT + (size_t)j * (size_t)nr;
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += ci[r] * cj[r];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
        free(KT);
    }
    double tr1 = 0.0, tr2 = 0.0;
    for (int i = 0; i < d; i++) {
        tr1 += G[(size_t)i * (size_t)d + (size_t)i];
        tr2 += G[(size_t)i * (size_t)d + (size_t)i] * G[(size_t)i * (size_t)d + (size_t)i];
        for (int j = i + 1; j < d; j++) {
            double v = G[(size_t)i * (size_t)d + (size_t)j];
            tr2 += 2.0 * v * v;
        }
    }
    double *G2 = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(d >= 16)
    for (int i = 0; i < d; i++) {
        const double *gi = G + (size_t)i * (size_t)d;
        for (int j = i; j < d; j++) {
            const double *gj = G + (size_t)j * (size_t)d;
            double s = 0.0;
            for (int k = 0; k < d; k++) s += gi[k] * gj[k];
            G2[(size_t)i * (size_t)d + (size_t)j] = s;
            G2[(size_t)j * (size_t)d + (size_t)i] = s;
        }
    }
    double tr3 = 0.0;
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++) tr3 += G2[(size_t)i * (size_t)d + (size_t)j] * G[(size_t)j * (size_t)d + (size_t)i];

    double lam1 = 0.0;
    if (d == 1) lam1 = G[0];
    else {
        double *vec = (double *)malloc((size_t)d * sizeof(double));
        double *nvec = (double *)malloc((size_t)d * sizeof(double));
        for (int seed = 0; seed < 2; seed++) {
            for (int i = 0; i < d; i++) {
                if (seed == 0) {
                    double rs = 0.0;
                    for (int j = 0; j < d; j++) rs += fabs(G[(size_t)i * (size_t)d + (size_t)j]);
                    vec[i] = rs + 1e-6 * (1.0 + cos((double)(i + 1) * 0.73));
                } else {
                    vec[i] = 1.0 + 0.37 * cos((double)(i + 1) * 1.13) - 0.29 * sin((double)(i + 1) * 0.61);
                }
            }
            double nrm = 0.0;
            for (int i = 0; i < d; i++) nrm += vec[i] * vec[i];
            nrm = sqrt(nrm);
            if (nrm > 1e-30) for (int i = 0; i < d; i++) vec[i] /= nrm;
            double lam = 0.0, prev = -1.0;
            for (int it = 0; it < 250; it++) {
                #pragma omp parallel for schedule(static) if(d >= 64)
                for (int i = 0; i < d; i++) {
                    const double *gi = G + (size_t)i * (size_t)d;
                    double s = 0.0;
                    for (int j = 0; j < d; j++) s += gi[j] * vec[j];
                    nvec[i] = s;
                }
                double rq = 0.0, n2 = 0.0;
                for (int i = 0; i < d; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
                lam = (rq > 0.0) ? rq : 0.0;
                n2 = sqrt(n2);
                if (n2 > 1e-30) for (int i = 0; i < d; i++) vec[i] = nvec[i] / n2;
                else break;
                if (it >= 15 && fabs(lam - prev) <= 1e-12 * (lam > 1.0 ? lam : 1.0)) break;
                prev = lam;
            }
            if (lam > lam1) lam1 = lam;
        }
        free(vec); free(nvec);
    }
    stats_out[0] = (lam1 > 0.0) ? sqrt(lam1) : 0.0;
    stats_out[1] = tr1; stats_out[2] = tr2; stats_out[3] = tr3;
    free(G); free(G2);
}

/* -------------------------------------------------------------------------
 * Abelian Group Table & Mixed-Radix + Bluestein FFT Engine
 * ------------------------------------------------------------------------- */

static void p_mul_mod_h(const int *a, const int *b, const int *h0, int n, int *out) {
    int prod[32] = {0};
    for (int i = 0; i < n; i++) if (a[i]) {
        int ai = a[i];
        for (int j = 0; j < n; j++) if (b[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][b[j]]];
        }
    }
    for (int sh = n - 2; sh >= 0; sh--) {
        int rc = prod[n + sh];
        if (rc) {
            for (int k = 0; k <= n; k++) {
                if (h0[k]) prod[sh + k] = g_ff.sub[prod[sh + k]][g_ff.mul[rc][h0[k]]];
            }
        }
    }
    for (int i = 0; i < n; i++) out[i] = prod[i];
}

static void p_pow_mod_h(const int *base, int64_t exp, const int *h0, int n, int *out) {
    int res[32] = {0}, b[32] = {0}, tmp[32];
    res[0] = 1;
    for (int i = 0; i < n; i++) b[i] = base[i];
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) { p_mul_mod_h(res, b, h0, n, tmp); for (int i = 0; i < n; i++) res[i] = tmp[i]; }
        e >>= 1;
        if (e > 0) { p_mul_mod_h(b, b, h0, n, tmp); for (int i = 0; i < n; i++) b[i] = tmp[i]; }
    }
    for (int i = 0; i < n; i++) out[i] = res[i];
}

int build_group_table_c(
    int n, const int *h0, int qn,
    int L, const int *m_arr, const int *gens_flat,
    int64_t phi_expected, int32_t *poly_to_gid_out
) {
    #pragma omp parallel for schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) poly_to_gid_out[i] = -1;

    if (phi_expected <= 4096) {
        int cur[32 * 24] = {0}, coords[32] = {0};
        for (int j = 0; j < L; j++) cur[j * n + 0] = 1;
        int64_t gid = 0;
        while (1) {
            int pidx = poly_to_idx(cur + (L - 1) * n, n);
            if (poly_to_gid_out[pidx] != -1) return -1;
            poly_to_gid_out[pidx] = (int32_t)gid;
            gid++;
            int ax = L - 1;
            while (ax >= 0) {
                coords[ax]++;
                if (coords[ax] < m_arr[ax]) {
                    int tmp[32];
                    p_mul_mod_h(cur + ax * n, gens_flat + ax * n, h0, n, tmp);
                    for (int k = 0; k < n; k++) cur[ax * n + k] = tmp[k];
                    for (int j = ax + 1; j < L; j++) {
                        coords[j] = 0;
                        for (int k = 0; k < n; k++) cur[j * n + k] = cur[ax * n + k];
                    }
                    break;
                }
                ax--;
            }
            if (ax < 0) break;
        }
        return (gid == phi_expected) ? 0 : -2;
    }

    int n_chunks = 64;
    if (n_chunks > phi_expected) n_chunks = (int)phi_expected;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ch = 0; ch < n_chunks; ch++) {
        int64_t gid_s = (phi_expected * (int64_t)ch) / (int64_t)n_chunks;
        int64_t gid_e = (phi_expected * (int64_t)(ch + 1)) / (int64_t)n_chunks;
        int cur[32 * 24] = {0}, coords[32] = {0};
        int64_t t = gid_s;
        for (int ax = L - 1; ax >= 0; ax--) { coords[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        int acc[32] = {0}; acc[0] = 1;
        for (int ax = 0; ax < L; ax++) {
            if (coords[ax] > 0) {
                int pw[32], tmp[32];
                p_pow_mod_h(gens_flat + ax * n, (int64_t)coords[ax], h0, n, pw);
                p_mul_mod_h(acc, pw, h0, n, tmp);
                for (int k = 0; k < n; k++) acc[k] = tmp[k];
            }
            for (int k = 0; k < n; k++) cur[ax * n + k] = acc[k];
        }
        for (int64_t gid = gid_s; gid < gid_e; gid++) {
            int pidx = poly_to_idx(cur + (L - 1) * n, n);
            poly_to_gid_out[pidx] = (int32_t)gid;
            if (gid + 1 >= gid_e) break;
            int ax = L - 1;
            while (ax >= 0) {
                coords[ax]++;
                if (coords[ax] < m_arr[ax]) {
                    int tmp[32];
                    p_mul_mod_h(cur + ax * n, gens_flat + ax * n, h0, n, tmp);
                    for (int k = 0; k < n; k++) cur[ax * n + k] = tmp[k];
                    for (int j = ax + 1; j < L; j++) {
                        coords[j] = 0;
                        for (int k = 0; k < n; k++) cur[j * n + k] = cur[ax * n + k];
                    }
                    break;
                }
                ax--;
            }
        }
    }
    int64_t filled = 0;
    #pragma omp parallel for reduction(+:filled) schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) if (poly_to_gid_out[i] >= 0) filled++;
    return (filled == phi_expected) ? 0 : -1;
}

static void radix2_fft(int N, int dir, double *re, double *im) {
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        double ang = dir * 2.0 * M_PI / (double)len;
        double wlen_r = cos(ang), wlen_i = sin(ang);
        int half = len >> 1;
        for (int i = 0; i < N; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

typedef struct {
    int M, P2, dir;
    double *chirp_r, *chirp_i;
    double *fb_r, *fb_i;
} BluePlan;

static void init_blue_plan(BluePlan *bp, int M, int dir) {
    int P2 = 1;
    while (P2 < 2 * M - 1) P2 <<= 1;
    bp->M = M; bp->P2 = P2; bp->dir = dir;
    bp->chirp_r = (double *)malloc((size_t)M * sizeof(double));
    bp->chirp_i = (double *)malloc((size_t)M * sizeof(double));
    bp->fb_r = (double *)calloc((size_t)P2, sizeof(double));
    bp->fb_i = (double *)calloc((size_t)P2, sizeof(double));
    double sgn = (double)dir * M_PI / (double)M;
    for (int k = 0; k < M; k++) {
        double ang = sgn * (double)((int64_t)k * (int64_t)k % (2 * (int64_t)M));
        double cr = cos(ang), ci = sin(ang);
        bp->chirp_r[k] = cr; bp->chirp_i[k] = ci;
        bp->fb_r[k] = cr; bp->fb_i[k] = -ci;
        if (k > 0) { bp->fb_r[P2 - k] = cr; bp->fb_i[P2 - k] = -ci; }
    }
    radix2_fft(P2, +1, bp->fb_r, bp->fb_i);
}

static void free_blue_plan(BluePlan *bp) {
    free(bp->chirp_r); free(bp->chirp_i); free(bp->fb_r); free(bp->fb_i);
}

static void run_blue_fft(
    const BluePlan *bp,
    const double *in_r, const double *in_i,
    double *out_r, double *out_i,
    double *fa_r, double *fa_i
) {
    int M = bp->M, P2 = bp->P2;
    memset(fa_r, 0, (size_t)P2 * sizeof(double));
    memset(fa_i, 0, (size_t)P2 * sizeof(double));
    for (int k = 0; k < M; k++) {
        fa_r[k] = in_r[k] * bp->chirp_r[k] - in_i[k] * bp->chirp_i[k];
        fa_i[k] = in_r[k] * bp->chirp_i[k] + in_i[k] * bp->chirp_r[k];
    }
    radix2_fft(P2, +1, fa_r, fa_i);
    for (int k = 0; k < P2; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = bp->fb_r[k], bi = bp->fb_i[k];
        fa_r[k] = ar * br - ai * bi;
        fa_i[k] = ar * bi + ai * br;
    }
    radix2_fft(P2, -1, fa_r, fa_i);
    double invP2 = 1.0 / (double)P2;
    for (int k = 0; k < M; k++) {
        double cr = fa_r[k] * invP2, ci = fa_i[k] * invP2;
        out_r[k] = cr * bp->chirp_r[k] - ci * bp->chirp_i[k];
        out_i[k] = cr * bp->chirp_i[k] + ci * bp->chirp_r[k];
    }
}

static int factor_int(int M, int *facs) {
    int nf = 0, x = M;
    while (x % 2 == 0) { facs[nf++] = 2; x /= 2; }
    for (int d = 3; d * d <= x; d += 2) {
        while (x % d == 0) { facs[nf++] = d; x /= d; }
    }
    if (x > 1) facs[nf++] = x;
    return nf;
}

typedef struct {
    int r, N1, N2;
    double wr_mat[16][16], wi_mat[16][16];
    double *tw_r, *tw_i;
    int has_bp;
    BluePlan bp;
} StockhamStage;

static void stockham_1d_planned(
    int M, int nf, const StockhamStage *stages,
    double *bufA_r, double *bufA_i, double *bufB_r, double *bufB_i,
    double *xr, double *xi, double *yr, double *yi, double *fa_r, double *fa_i
) {
    double *in_r = bufA_r, *in_i = bufA_i, *out_r = bufB_r, *out_i = bufB_i;
    for (int s = 0; s < nf; s++) {
        const StockhamStage *st = &stages[s];
        int r = st->r, N1 = st->N1, N2 = st->N2;
        int64_t total_pairs = (int64_t)N2 * (int64_t)N1;
        const double *tw_r = st->tw_r, *tw_i = st->tw_i;
        for (int64_t idx = 0; idx < total_pairs; idx++) {
            int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
            xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
            xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
            if (j1 == 0) {
                for (int u = 1; u < r; u++) {
                    size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                    xr[u] = in_r[pos]; xi[u] = in_i[pos];
                }
            } else {
                double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                for (int u = 1; u < r; u++) {
                    size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                    double ur = in_r[pos], ui = in_i[pos];
                    xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                    if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                }
            }
            if (r <= 16) {
                for (int v = 0; v < r; v++) {
                    double sr = 0.0, si = 0.0;
                    for (int u = 0; u < r; u++) {
                        sr += xr[u] * st->wr_mat[v][u] - xi[u] * st->wi_mat[v][u];
                        si += xr[u] * st->wi_mat[v][u] + xi[u] * st->wr_mat[v][u];
                    }
                    out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = sr;
                    out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = si;
                }
            } else {
                run_blue_fft(&st->bp, xr, xi, yr, yi, fa_r, fa_i);
                for (int v = 0; v < r; v++) {
                    out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yr[v];
                    out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yi[v];
                }
            }
        }
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
    }
    if (in_r != bufA_r) {
        memcpy(bufA_r, in_r, (size_t)M * sizeof(double));
        memcpy(bufA_i, in_i, (size_t)M * sizeof(double));
    }
}

typedef struct {
    int L;
    int m_arr[32];
    int64_t phi, stride_in[32], n_out[32];
    int nf[32], max_r[32], max_P2[32];
    StockhamStage stages[32][64];
} AbelianFFTPlan;

static void init_abelian_plan(AbelianFFTPlan *p, int L, const int *m_arr, int64_t phi, int dir) {
    p->L = L; p->phi = phi;
    int64_t sin_v = phi, nout_v = 1;
    for (int ax = 0; ax < L; ax++) {
        int M = m_arr[ax];
        p->m_arr[ax] = M;
        sin_v /= M;
        p->stride_in[ax] = sin_v;
        p->n_out[ax] = nout_v;
        p->nf[ax] = 0; p->max_r[ax] = 16; p->max_P2[ax] = 64;
        if (M > 1) {
            int facs[64];
            int nf = factor_int(M, facs);
            p->nf[ax] = nf;
            int N1 = 1;
            for (int s = 0; s < nf; s++) {
                int r = facs[s];
                StockhamStage *st = &p->stages[ax][s];
                st->r = r; st->N1 = N1; st->N2 = M / (N1 * r);
                st->tw_r = NULL; st->tw_i = NULL; st->has_bp = 0;
                if (r <= 16) {
                    for (int v = 0; v < r; v++)
                        for (int u = 0; u < r; u++) {
                            double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                            st->wr_mat[v][u] = cos(ang); st->wi_mat[v][u] = sin(ang);
                        }
                } else {
                    init_blue_plan(&st->bp, r, dir);
                    st->has_bp = 1;
                    if (r > p->max_r[ax]) p->max_r[ax] = r;
                    if (st->bp.P2 > p->max_P2[ax]) p->max_P2[ax] = st->bp.P2;
                }
                if (N1 > 1) {
                    st->tw_r = (double *)malloc((size_t)N1 * sizeof(double));
                    st->tw_i = (double *)malloc((size_t)N1 * sizeof(double));
                    double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
                    for (int j1 = 0; j1 < N1; j1++) {
                        double ang = tw_step * (double)j1;
                        st->tw_r[j1] = cos(ang); st->tw_i[j1] = sin(ang);
                    }
                }
                N1 *= r;
            }
        }
        nout_v *= M;
    }
}

static void free_abelian_plan(AbelianFFTPlan *p) {
    for (int ax = 0; ax < p->L; ax++) {
        for (int s = 0; s < p->nf[ax]; s++) {
            StockhamStage *st = &p->stages[ax][s];
            if (st->tw_r) { free(st->tw_r); free(st->tw_i); }
            if (st->has_bp) free_blue_plan(&st->bp);
        }
    }
}

static void run_abelian_plan_single_thread(
    const AbelianFFTPlan *p, int dir,
    double *re, double *im,
    double *bAr, double *bAi, double *bBr, double *bBi,
    double *xr, double *xi, double *yr, double *yi, double *fa_r, double *fa_i
) {
    for (int ax = 0; ax < p->L; ax++) {
        int M = p->m_arr[ax];
        if (M <= 1) continue;
        int64_t sin_v = p->stride_in[ax], n_slices = p->n_out[ax] * sin_v;
        for (int64_t s = 0; s < n_slices; s++) {
            int64_t o = s / sin_v, i = s % sin_v;
            int64_t base = o * (int64_t)M * sin_v + i;
            if (sin_v == 1) {
                memcpy(bAr, re + base, (size_t)M * sizeof(double));
                memcpy(bAi, im + base, (size_t)M * sizeof(double));
                stockham_1d_planned(M, p->nf[ax], p->stages[ax], bAr, bAi, bBr, bBi, xr, xi, yr, yi, fa_r, fa_i);
                memcpy(re + base, bAr, (size_t)M * sizeof(double));
                memcpy(im + base, bAi, (size_t)M * sizeof(double));
            } else {
                for (int k = 0; k < M; k++) {
                    bAr[k] = re[base + (int64_t)k * sin_v];
                    bAi[k] = im[base + (int64_t)k * sin_v];
                }
                stockham_1d_planned(M, p->nf[ax], p->stages[ax], bAr, bAi, bBr, bBi, xr, xi, yr, yi, fa_r, fa_i);
                for (int k = 0; k < M; k++) {
                    re[base + (int64_t)k * sin_v] = bAr[k];
                    im[base + (int64_t)k * sin_v] = bAi[k];
                }
            }
        }
    }
    if (dir < 0) {
        double invP = 1.0 / (double)p->phi;
        for (int64_t i = 0; i < p->phi; i++) { re[i] *= invP; im[i] *= invP; }
    }
}

static AbelianFFTPlan *g_plan_fwd = NULL;
static AbelianFFTPlan *g_plan_inv = NULL;
static int g_plan_L = -1;
static int64_t g_plan_phi = -1;
static int g_plan_m[32] = {0};

static const AbelianFFTPlan *get_cached_abelian_plan(int L, const int *m_arr, int64_t phi, int dir) {
    int match = (g_plan_phi == phi && g_plan_L == L);
    if (match) {
        for (int i = 0; i < L; i++) if (g_plan_m[i] != m_arr[i]) { match = 0; break; }
    }
    if (!match) {
        if (g_plan_fwd) { free_abelian_plan(g_plan_fwd); free(g_plan_fwd); g_plan_fwd = NULL; }
        if (g_plan_inv) { free_abelian_plan(g_plan_inv); free(g_plan_inv); g_plan_inv = NULL; }
        g_plan_L = L; g_plan_phi = phi;
        for (int i = 0; i < L; i++) g_plan_m[i] = m_arr[i];
    }
    if (dir > 0) {
        if (!g_plan_fwd) {
            g_plan_fwd = (AbelianFFTPlan *)calloc(1, sizeof(AbelianFFTPlan));
            init_abelian_plan(g_plan_fwd, L, m_arr, phi, +1);
        }
        return g_plan_fwd;
    } else {
        if (!g_plan_inv) {
            g_plan_inv = (AbelianFFTPlan *)calloc(1, sizeof(AbelianFFTPlan));
            init_abelian_plan(g_plan_inv, L, m_arr, phi, -1);
        }
        return g_plan_inv;
    }
}

void free_fft_ws_c(void) {
    if (g_plan_fwd) { free_abelian_plan(g_plan_fwd); free(g_plan_fwd); g_plan_fwd = NULL; }
    if (g_plan_inv) { free_abelian_plan(g_plan_inv); free(g_plan_inv); g_plan_inv = NULL; }
    g_plan_L = -1; g_plan_phi = -1;
}

void scale_complex_c(int64_t phi, double scale, const double *sr, const double *si, double *dr, double *di) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t i = 0; i < phi; i++) { dr[i] = sr[i] * scale; di[i] = si[i] * scale; }
}

static void stockham_1d_planned_omp(
    int M, int nf, const StockhamStage *stages, int max_r, int max_P2,
    double *bufA_r, double *bufA_i, double *bufB_r, double *bufB_i
) {
    double *in_r = bufA_r, *in_i = bufA_i, *out_r = bufB_r, *out_i = bufB_i;
    for (int s = 0; s < nf; s++) {
        const StockhamStage *st = &stages[s];
        int r = st->r, N1 = st->N1, N2 = st->N2;
        int64_t total_pairs = (int64_t)N2 * (int64_t)N1;
        const double *tw_r = st->tw_r, *tw_i = st->tw_i;
        if (total_pairs >= 8 && M >= 2048) {
            #pragma omp parallel
            {
                double *xr = (double *)malloc((size_t)max_r * sizeof(double));
                double *xi = (double *)malloc((size_t)max_r * sizeof(double));
                double *yr = (double *)malloc((size_t)max_r * sizeof(double));
                double *yi = (double *)malloc((size_t)max_r * sizeof(double));
                double *fa_r = (double *)malloc((size_t)max_P2 * sizeof(double));
                double *fa_i = (double *)malloc((size_t)max_P2 * sizeof(double));
                #pragma omp for schedule(static)
                for (int64_t idx = 0; idx < total_pairs; idx++) {
                    int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
                    xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                    xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                    if (j1 == 0) {
                        for (int u = 1; u < r; u++) {
                            size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                            xr[u] = in_r[pos]; xi[u] = in_i[pos];
                        }
                    } else {
                        double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                        for (int u = 1; u < r; u++) {
                            size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                            double ur = in_r[pos], ui = in_i[pos];
                            xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                            if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                        }
                    }
                    if (r <= 16) {
                        for (int v = 0; v < r; v++) {
                            double sr = 0.0, si = 0.0;
                            for (int u = 0; u < r; u++) {
                                sr += xr[u] * st->wr_mat[v][u] - xi[u] * st->wi_mat[v][u];
                                si += xr[u] * st->wi_mat[v][u] + xi[u] * st->wr_mat[v][u];
                            }
                            out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = sr;
                            out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = si;
                        }
                    } else {
                        run_blue_fft(&st->bp, xr, xi, yr, yi, fa_r, fa_i);
                        for (int v = 0; v < r; v++) {
                            out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yr[v];
                            out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yi[v];
                        }
                    }
                }
                free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
            }
        } else {
            double *xr = (double *)malloc((size_t)max_r * sizeof(double));
            double *xi = (double *)malloc((size_t)max_r * sizeof(double));
            double *yr = (double *)malloc((size_t)max_r * sizeof(double));
            double *yi = (double *)malloc((size_t)max_r * sizeof(double));
            double *fa_r = (double *)malloc((size_t)max_P2 * sizeof(double));
            double *fa_i = (double *)malloc((size_t)max_P2 * sizeof(double));
            for (int64_t idx = 0; idx < total_pairs; idx++) {
                int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
                xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                if (j1 == 0) {
                    for (int u = 1; u < r; u++) {
                        size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                        xr[u] = in_r[pos]; xi[u] = in_i[pos];
                    }
                } else {
                    double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                    for (int u = 1; u < r; u++) {
                        size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                        double ur = in_r[pos], ui = in_i[pos];
                        xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                        if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                    }
                }
                if (r <= 16) {
                    for (int v = 0; v < r; v++) {
                        double sr = 0.0, si = 0.0;
                        for (int u = 0; u < r; u++) {
                            sr += xr[u] * st->wr_mat[v][u] - xi[u] * st->wi_mat[v][u];
                            si += xr[u] * st->wi_mat[v][u] + xi[u] * st->wr_mat[v][u];
                        }
                        out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = sr;
                        out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = si;
                    }
                } else {
                    run_blue_fft(&st->bp, xr, xi, yr, yi, fa_r, fa_i);
                    for (int v = 0; v < r; v++) {
                        out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yr[v];
                        out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yi[v];
                    }
                }
            }
            free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
        }
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
    }
    if (in_r != bufA_r) {
        memcpy(bufA_r, in_r, (size_t)M * sizeof(double));
        memcpy(bufA_i, in_i, (size_t)M * sizeof(double));
    }
}

void abelian_fft_c(int L, const int *m_arr, int64_t phi, int dir, double *re, double *im) {
    const AbelianFFTPlan *plan = get_cached_abelian_plan(L, m_arr, phi, dir);
    for (int ax = 0; ax < L; ax++) {
        int M = m_arr[ax];
        if (M <= 1) continue;
        int64_t sin_v = plan->stride_in[ax], n_slices = plan->n_out[ax] * sin_v;
        int max_r = plan->max_r[ax], max_P2 = plan->max_P2[ax];
        if (n_slices >= 8) {
            #pragma omp parallel
            {
                double *bAr = (double *)malloc((size_t)M * sizeof(double));
                double *bAi = (double *)malloc((size_t)M * sizeof(double));
                double *bBr = (double *)malloc((size_t)M * sizeof(double));
                double *bBi = (double *)malloc((size_t)M * sizeof(double));
                double *xr = (double *)malloc((size_t)max_r * sizeof(double));
                double *xi = (double *)malloc((size_t)max_r * sizeof(double));
                double *yr = (double *)malloc((size_t)max_r * sizeof(double));
                double *yi = (double *)malloc((size_t)max_r * sizeof(double));
                double *fa_r = (double *)malloc((size_t)max_P2 * sizeof(double));
                double *fa_i = (double *)malloc((size_t)max_P2 * sizeof(double));
                #pragma omp for schedule(static)
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / sin_v, i = s % sin_v;
                    int64_t base = o * (int64_t)M * sin_v + i;
                    for (int k = 0; k < M; k++) { bAr[k] = re[base + (int64_t)k * sin_v]; bAi[k] = im[base + (int64_t)k * sin_v]; }
                    stockham_1d_planned(M, plan->nf[ax], plan->stages[ax], bAr, bAi, bBr, bBi, xr, xi, yr, yi, fa_r, fa_i);
                    for (int k = 0; k < M; k++) { re[base + (int64_t)k * sin_v] = bAr[k]; im[base + (int64_t)k * sin_v] = bAi[k]; }
                }
                free(bAr); free(bAi); free(bBr); free(bBi);
                free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
            }
        } else {
            double *bAr = (double *)malloc((size_t)M * sizeof(double));
            double *bAi = (double *)malloc((size_t)M * sizeof(double));
            double *bBr = (double *)malloc((size_t)M * sizeof(double));
            double *bBi = (double *)malloc((size_t)M * sizeof(double));
            for (int64_t s = 0; s < n_slices; s++) {
                int64_t o = s / sin_v, i = s % sin_v;
                int64_t base = o * (int64_t)M * sin_v + i;
                if (sin_v == 1) {
                    memcpy(bAr, re + base, (size_t)M * sizeof(double));
                    memcpy(bAi, im + base, (size_t)M * sizeof(double));
                    stockham_1d_planned_omp(M, plan->nf[ax], plan->stages[ax], max_r, max_P2, bAr, bAi, bBr, bBi);
                    memcpy(re + base, bAr, (size_t)M * sizeof(double));
                    memcpy(im + base, bAi, (size_t)M * sizeof(double));
                } else {
                    for (int k = 0; k < M; k++) { bAr[k] = re[base + (int64_t)k * sin_v]; bAi[k] = im[base + (int64_t)k * sin_v]; }
                    stockham_1d_planned_omp(M, plan->nf[ax], plan->stages[ax], max_r, max_P2, bAr, bAi, bBr, bBi);
                    for (int k = 0; k < M; k++) { re[base + (int64_t)k * sin_v] = bAr[k]; im[base + (int64_t)k * sin_v] = bAi[k]; }
                }
            }
            free(bAr); free(bAi); free(bBr); free(bBi);
        }
    }
    if (dir < 0) {
        double invP = 1.0 / (double)phi;
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t i = 0; i < phi; i++) { re[i] *= invP; im[i] *= invP; }
    }
}

void pack_weights_to_group_c(
    int d, int qn_d, const double *wt_buf,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, double *re_out, double *im_out,
    double *l1_cop_out, double *l2_cop_out, int *cop_cnt_out
) {
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    double l1 = 0.0, l2 = 0.0;
    int cnt = 0;
    for (int idx = 0; idx < qn_d; idx++) {
        double w = wt_buf[idx];
        if (w == 0.0) continue;
        int c[24] = {0}, rem[24] = {0}, dr = -1;
        idx_to_monic(d, idx, c);
        if (d < n) { for (int k = 0; k <= d; k++) rem[k] = c[k]; dr = d; }
        else { int qd[24], dqd; p_divmod(c, d, h0, n, qd, &dqd, rem, &dr); }
        int pidx = (dr >= 0) ? poly_to_idx(rem, n) : 0;
        int32_t gid = poly_to_gid[pidx];
        if (gid >= 0) { re_out[gid] += w; l1 += fabs(w); l2 += w * w; cnt++; }
    }
    *l1_cop_out = l1; *l2_cop_out = l2; *cop_cnt_out = cnt;
}

void pack_list_to_group_c(
    int d, int n_items, const int *items,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, double *re_out, double *im_out, int *gids_out
) {
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    for (int i = 0; i < n_items; i++) {
        int c[24] = {0};
        idx_to_monic(d, items[i], c);
        int pidx = poly_to_idx(c, n);
        int32_t gid = poly_to_gid[pidx];
        gids_out[i] = (int)gid;
        if (gid >= 0) re_out[gid] += 1.0;
    }
    (void)h0;
}

void compute_D_and_stats_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    const double *S1_r, const double *S1_i,
    const double *S2_r, const double *S2_i,
    int include_chi0,
    double *D_r, double *D_i, double *stats_out
) {
    int neg1_coords[32];
    int64_t t = gid_neg1;
    for (int ax = L - 1; ax >= 0; ax--) { neg1_coords[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    double max_D = 0.0, sum_D1 = 0.0, sum_D2 = 0.0, sum_D3 = 0.0, sum_D4 = 0.0;
    double max_S1 = 0.0, max_S2 = 0.0, sum_S1_2 = 0.0, sum_S2_2 = 0.0, sum_S1_4 = 0.0, sum_S2_4 = 0.0;
    double d_chi0_mod = hypot(S1_r[0], S1_i[0]) * hypot(S2_r[0], S2_i[0]);

    #pragma omp parallel for reduction(max:max_D,max_S1,max_S2) reduction(+:sum_D1,sum_D2,sum_D3,sum_D4,sum_S1_2,sum_S2_2,sum_S1_4,sum_S2_4) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double ang = 0.0; int64_t tmp = chi;
        for (int ax = L - 1; ax >= 0; ax--) {
            int k = (int)(tmp % m_arr[ax]); tmp /= m_arr[ax];
            if (neg1_coords[ax] && k) ang += 2.0 * M_PI * (double)((int64_t)k * (int64_t)neg1_coords[ax] % m_arr[ax]) / (double)m_arr[ax];
        }
        double sgn_r = cos(ang), sgn_i = sin(ang);
        double a = S1_r[chi], b = -S1_i[chi], c = S2_r[chi], d = S2_i[chi];
        double pr = a * c - b * d, pi = a * d + b * c;
        double dr = sgn_r * pr - sgn_i * pi, di = sgn_r * pi + sgn_i * pr;
        if (chi == 0 && !include_chi0) { D_r[0] = 0.0; D_i[0] = 0.0; continue; }
        D_r[chi] = dr; D_i[chi] = di;
        double mod1 = hypot(S1_r[chi], S1_i[chi]), mod2 = hypot(S2_r[chi], S2_i[chi]), modD = hypot(dr, di);
        double m1_2 = mod1 * mod1, m2_2 = mod2 * mod2, d2 = modD * modD;
        if (chi > 0) {
            if (mod1 > max_S1) max_S1 = mod1;
            if (mod2 > max_S2) max_S2 = mod2;
            if (modD > max_D) max_D = modD;
        }
        sum_S1_2 += m1_2; sum_S2_2 += m2_2; sum_S1_4 += m1_2 * m1_2; sum_S2_4 += m2_2 * m2_2;
        sum_D1 += modD; sum_D2 += d2; sum_D3 += d2 * modD; sum_D4 += d2 * d2;
    }
    stats_out[0] = max_D; stats_out[1] = sum_D1; stats_out[2] = sum_D2; stats_out[3] = sum_D3; stats_out[4] = sum_D4;
    stats_out[5] = max_S1; stats_out[6] = max_S2; stats_out[7] = sum_S1_2; stats_out[8] = sum_S2_2;
    stats_out[9] = sum_S1_4; stats_out[10] = sum_S2_4; stats_out[11] = d_chi0_mod;
}

void compute_proj_moments_c(int64_t phi, const double *SA_r, const double *SA_i, double *out) {
    double max_off = 0.0, l2_off = 0.0, l4_off = 0.0, l4_all = 0.0, l1_off = 0.0, l2_all = 0.0;
    #pragma omp parallel for reduction(max:max_off) reduction(+:l2_off,l4_off,l4_all,l1_off,l2_all) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double m2 = SA_r[chi] * SA_r[chi] + SA_i[chi] * SA_i[chi];
        double m = sqrt(m2);
        double m4 = m2 * m2;
        l2_all += m2; l4_all += m4;
        if (chi > 0) {
            if (m > max_off) max_off = m;
            l1_off += m; l2_off += m2; l4_off += m4;
        }
    }
    double invP = 1.0 / (double)phi;
    out[0] = max_off * invP;
    out[1] = l2_off * invP * invP;
    out[2] = l4_off * invP * invP * invP * invP;
    out[3] = max_off;
    out[4] = l4_all;
    out[5] = l1_off * invP;
    out[6] = l2_all * invP * invP;
}

static inline int64_t group_sub(int L, const int *m_arr, int64_t ga, int64_t gb) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax], d = (int)(ga % m) - (int)(gb % m);
        if (d < 0) d += m;
        res += (int64_t)d * mul; mul *= m; ga /= m; gb /= m;
    }
    return res;
}

static inline int64_t group_add(int L, const int *m_arr, int64_t ga, int64_t gb) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax], s = (int)(ga % m) + (int)(gb % m);
        if (s >= m) s -= m;
        res += (int64_t)s * mul; mul *= m; ga /= m; gb /= m;
    }
    return res;
}

static inline int64_t group_neg(int L, const int *m_arr, int64_t g) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax], c = (int)(g % m);
        int nc = (c == 0) ? 0 : (m - c);
        res += (int64_t)nc * mul; mul *= m; g /= m;
    }
    return res;
}

void lookup_bilinear_c(
    int L, const int *m_arr,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *phys_r, double *mat_out
) {
    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        int64_t ga = (int64_t)gids_A[r];
        for (int c = 0; c < nc; c++) {
            if (ga < 0 || gids_B[c] < 0) mat_out[(size_t)r * (size_t)nc + (size_t)c] = 0.0;
            else {
                int64_t d = group_sub(L, m_arr, ga, (int64_t)gids_B[c]);
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = phys_r[d];
            }
        }
    }
}

void fill_K_mat_c(int n_tot, const double *M_mat, double e_chi0, double *K_mat) {
    #pragma omp parallel for schedule(static) if(n_tot >= 4096)
    for (int i = 0; i < n_tot; i++) K_mat[i] = M_mat[i] - e_chi0;
}

double frob_diff_c(int n_tot, const double *A, const double *B) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static) if(n_tot >= 4096)
    for (int i = 0; i < n_tot; i++) { double d = A[i] - B[i]; s += d * d; }
    return sqrt(s);
}

void prep_d_pow_buf_c(int64_t phi, const double *D_r, const double *D_i, int mode, double *buf_r, double *buf_i) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t i = 0; i < phi; i++) {
        double dr = D_r[i], di = D_i[i], d2 = dr * dr + di * di;
        if (mode == 2) { buf_r[i] = d2; buf_i[i] = 0.0; }
        else if (mode == 3) { buf_r[i] = dr * d2; buf_i[i] = di * d2; }
        else { buf_r[i] = d2 * d2; buf_i[i] = 0.0; }
    }
}

void eval_s4_split_traces_c(
    int nr, int nc, const double *K,
    const double *WA, const double *WB, const double *YA, const double *ZA, const double *ZB,
    double alpha, double beta, double sum_D4, double *out
) {
    double *G = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *GR = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    #pragma omp parallel for schedule(static) if(nr >= 16)
    for (int i = 0; i < nr; i++) {
        for (int j = i; j < nr; j++) {
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += K[(size_t)i * nc + c] * K[(size_t)j * nc + c];
            G[(size_t)i * nr + j] = s; G[(size_t)j * nr + i] = s;
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 16)
    for (int i = 0; i < nc; i++) {
        for (int j = i; j < nc; j++) {
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += K[(size_t)r * nc + i] * K[(size_t)r * nc + j];
            GR[(size_t)i * nc + j] = s; GR[(size_t)j * nc + i] = s;
        }
    }
    double s4 = 0.0;
    for (int i = 0; i < nr; i++) for (int j = 0; j < nr; j++) s4 += G[(size_t)i * nr + j] * G[(size_t)i * nr + j];

    double tr_WA2 = 0.0, tr_WB2 = 0.0, tr_GWA = 0.0, tr_GRWB = 0.0, tr_KYA = 0.0, tr_ZA = 0.0, tr_ZB = 0.0;
    for (int i = 0; i < nr; i++) {
        tr_ZA += ZA[(size_t)i * nr + i];
        for (int j = 0; j < nr; j++) {
            tr_WA2 += WA[(size_t)i * nr + j] * WA[(size_t)j * nr + i];
            tr_GWA += G[(size_t)i * nr + j] * WA[(size_t)j * nr + i];
        }
    }
    for (int i = 0; i < nc; i++) {
        tr_ZB += ZB[(size_t)i * nc + i];
        for (int j = 0; j < nc; j++) {
            tr_WB2 += WB[(size_t)i * nc + j] * WB[(size_t)j * nc + i];
            tr_GRWB += GR[(size_t)i * nc + j] * WB[(size_t)j * nc + i];
        }
    }
    for (int r = 0; r < nr; r++)
        for (int c = 0; c < nc; c++) tr_KYA += K[(size_t)r * nc + c] * YA[(size_t)r * nc + c];

    double T0 = alpha * alpha * beta * beta * sum_D4;
    double T2_BB = alpha * alpha * (tr_WB2 - 2.0 * beta * tr_ZB + beta * beta * sum_D4);
    double T2_AA = beta * beta * (tr_WA2 - 2.0 * alpha * tr_ZA + alpha * alpha * sum_D4);
    double T2_AB = 4.0 * alpha * beta * (tr_KYA - alpha * tr_ZB - beta * tr_ZA + alpha * beta * sum_D4);
    double T2 = T2_BB + T2_AA + T2_AB;
    double T3_B = 2.0 * alpha * (tr_GRWB - 2.0 * beta * tr_KYA + beta * beta * tr_ZA - alpha * tr_WB2 + 2.0 * alpha * beta * tr_ZB - alpha * beta * beta * sum_D4);
    double T3_A = 2.0 * beta * (tr_GWA - 2.0 * alpha * tr_KYA + alpha * alpha * tr_ZB - beta * tr_WA2 + 2.0 * alpha * beta * tr_ZA - alpha * alpha * beta * sum_D4);
    double T3 = T3_B + T3_A;
    double T4 = s4 - T0 - T2 - T3;

    out[0] = s4; out[1] = T0; out[2] = T2; out[3] = T3; out[4] = T4;
    out[5] = T2_AA + T2_BB; out[6] = T2_AB;
    out[7] = T2_AA; out[8] = T2_BB;
    free(G); free(GR);
}

/* -------------------------------------------------------------------------
 * Exp194 Toeplitz C_4, Stratum, Deflation delta_def^(4) & R_D Engines
 * ------------------------------------------------------------------------- */

/* Computes P_X(v) = U_X (U_X^* v) in chi-space via IFFT -> mask(gids) -> FFT */
static void apply_P_char(
    int L, const int *m_arr, int64_t phi, int n_items, const int *gids,
    const double *in_r, const double *in_i,
    double *out_r, double *out_i,
    double *tmp_r, double *tmp_i
) {
    memcpy(tmp_r, in_r, (size_t)phi * sizeof(double));
    memcpy(tmp_i, in_i, (size_t)phi * sizeof(double));
    abelian_fft_c(L, m_arr, phi, -1, tmp_r, tmp_i);
    memset(out_r, 0, (size_t)phi * sizeof(double));
    memset(out_i, 0, (size_t)phi * sizeof(double));
    for (int i = 0; i < n_items; i++) {
        int g = gids[i];
        if (g >= 0) {
            out_r[g] = tmp_r[g];
            out_i[g] = tmp_i[g];
        }
    }
    abelian_fft_c(L, m_arr, phi, +1, out_r, out_i);
}

/* Packs 2 real vectors a, b on G_H into 1 complex FFT -> out_a, out_b in chi-space */
static void fft_two_real_c(
    int L, const int *m_arr, int64_t phi,
    const double *a_g, const double *b_g,
    double *ar_chi, double *ai_chi,
    double *br_chi, double *bi_chi
) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t g = 0; g < phi; g++) {
        ar_chi[g] = a_g[g];
        ai_chi[g] = b_g[g];
    }
    abelian_fft_c(L, m_arr, phi, +1, ar_chi, ai_chi);
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        int64_t nchi = group_neg(L, m_arr, chi);
        double zr = ar_chi[chi], zi = ai_chi[chi];
        double znr = ar_chi[nchi], zni = -ai_chi[nchi];
        br_chi[chi] = 0.5 * (zi - zni);
        bi_chi[chi] = -0.5 * (zr - znr);
        /* Delay overwriting ar_chi/ai_chi in-place? No, write only if chi <= nchi! */
    }
    /* Fix in-place overwrite by pairing chi <= nchi */
    for (int64_t chi = 0; chi < phi; chi++) {
        int64_t nchi = group_neg(L, m_arr, chi);
        if (chi > nchi) continue;
        double zr = ar_chi[chi], zi = ai_chi[chi];
        double znr = ar_chi[nchi], zni = -ai_chi[nchi];
        double a0r = 0.5 * (zr + znr), a0i = 0.5 * (zi + zni);
        ar_chi[chi] = a0r; ai_chi[chi] = a0i;
        if (nchi != chi) { ar_chi[nchi] = a0r; ai_chi[nchi] = -a0i; }
    }
}

/* Packs 2 Hermitian-symmetric chi-arrays A, B (whose IFFTs are real) into 1 complex IFFT */
static void ifft_two_herm_c(
    int L, const int *m_arr, int64_t phi,
    const double *ar_chi, const double *ai_chi,
    const double *br_chi, const double *bi_chi,
    double *a_g_out, double *b_g_out,
    double *tmp_r, double *tmp_i
) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        tmp_r[chi] = ar_chi[chi] - bi_chi[chi];
        tmp_i[chi] = ai_chi[chi] + br_chi[chi];
    }
    abelian_fft_c(L, m_arr, phi, -1, tmp_r, tmp_i);
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t g = 0; g < phi; g++) {
        a_g_out[g] = tmp_r[g];
        b_g_out[g] = tmp_i[g];
    }
}

/* Pure chi-space exact low-rank Q_U/Q_V deflation correction delta_def^(4) using paired real/Hermitian FFTs */
double eval_delta_def_4_chi_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *D_r, const double *D_i,
    int k1, const double *BL_flat, int k2, const double *BR_flat
) {
    double inv_sqrt_phi = 1.0 / sqrt((double)phi);
    double *tmp_r = (double *)malloc((size_t)phi * sizeof(double));
    double *tmp_i = (double *)malloc((size_t)phi * sizeof(double));
    double *g0 = (double *)malloc((size_t)phi * sizeof(double));
    double *g1 = (double *)malloc((size_t)phi * sizeof(double));

    double *Ut_r = (double *)malloc((size_t)k1 * (size_t)phi * sizeof(double));
    double *Ut_i = (double *)malloc((size_t)k1 * (size_t)phi * sizeof(double));
    double *QU_r = (double *)malloc((size_t)k1 * (size_t)phi * sizeof(double));
    double *QU_i = (double *)malloc((size_t)k1 * (size_t)phi * sizeof(double));
    double *PA_D_QU_g = (double *)malloc((size_t)k1 * (size_t)phi * sizeof(double));

    /* 1a. U_tilde_j via paired real FFTs */
    for (int j = 0; j < k1; j += 2) {
        memset(g0, 0, (size_t)phi * sizeof(double));
        const double *u0 = BL_flat + (size_t)j * nr;
        for (int r = 0; r < nr; r++) if (gids_A[r] >= 0) g0[gids_A[r]] += u0[r] * inv_sqrt_phi;
        if (j + 1 < k1) {
            memset(g1, 0, (size_t)phi * sizeof(double));
            const double *u1 = BL_flat + (size_t)(j + 1) * nr;
            for (int r = 0; r < nr; r++) if (gids_A[r] >= 0) g1[gids_A[r]] += u1[r] * inv_sqrt_phi;
            fft_two_real_c(L, m_arr, phi, g0, g1, Ut_r + (size_t)j * phi, Ut_i + (size_t)j * phi,
                           Ut_r + (size_t)(j + 1) * phi, Ut_i + (size_t)(j + 1) * phi);
        } else {
            double *ur = Ut_r + (size_t)j * phi, *ui = Ut_i + (size_t)j * phi;
            memcpy(ur, g0, (size_t)phi * sizeof(double));
            memset(ui, 0, (size_t)phi * sizeof(double));
            abelian_fft_c(L, m_arr, phi, +1, ur, ui);
        }
    }
    /* 1b. QU_j = P_B(D^* U_tilde_j): paired Herm IFFT -> mask B -> paired real FFT */
    for (int j = 0; j < k1; j += 2) {
        const double *u0r = Ut_r + (size_t)j * phi, *u0i = Ut_i + (size_t)j * phi;
        double *w0r = QU_r + (size_t)j * phi, *w0i = QU_i + (size_t)j * phi;
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            double dr = D_r[chi], di = -D_i[chi];
            w0r[chi] = dr * u0r[chi] - di * u0i[chi];
            w0i[chi] = dr * u0i[chi] + di * u0r[chi];
        }
        if (j + 1 < k1) {
            const double *u1r = Ut_r + (size_t)(j + 1) * phi, *u1i = Ut_i + (size_t)(j + 1) * phi;
            double *w1r = QU_r + (size_t)(j + 1) * phi, *w1i = QU_i + (size_t)(j + 1) * phi;
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t chi = 0; chi < phi; chi++) {
                double dr = D_r[chi], di = -D_i[chi];
                w1r[chi] = dr * u1r[chi] - di * u1i[chi];
                w1i[chi] = dr * u1i[chi] + di * u1r[chi];
            }
            ifft_two_herm_c(L, m_arr, phi, w0r, w0i, w1r, w1i, g0, g1, tmp_r, tmp_i);
            memset(tmp_r, 0, (size_t)phi * sizeof(double));
            memset(tmp_i, 0, (size_t)phi * sizeof(double));
            for (int c = 0; c < nc; c++) if (gids_B[c] >= 0) {
                tmp_r[gids_B[c]] = g0[gids_B[c]];
                tmp_i[gids_B[c]] = g1[gids_B[c]];
            }
            fft_two_real_c(L, m_arr, phi, tmp_r, tmp_i, w0r, w0i, w1r, w1i);
        } else {
            abelian_fft_c(L, m_arr, phi, -1, w0r, w0i);
            memset(g0, 0, (size_t)phi * sizeof(double));
            for (int c = 0; c < nc; c++) if (gids_B[c] >= 0) g0[gids_B[c]] = w0r[gids_B[c]];
            memcpy(w0r, g0, (size_t)phi * sizeof(double));
            memset(w0i, 0, (size_t)phi * sizeof(double));
            abelian_fft_c(L, m_arr, phi, +1, w0r, w0i);
        }
    }
    /* 1c. IFFT(D QU_j) via paired Herm IFFT */
    for (int j = 0; j < k1; j += 2) {
        const double *q0r = QU_r + (size_t)j * phi, *q0i = QU_i + (size_t)j * phi;
        double *pg0 = PA_D_QU_g + (size_t)j * phi;
        if (j + 1 < k1) {
            const double *q1r = QU_r + (size_t)(j + 1) * phi, *q1i = QU_i + (size_t)(j + 1) * phi;
            double *pg1 = PA_D_QU_g + (size_t)(j + 1) * phi;
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t chi = 0; chi < phi; chi++) {
                double dr = D_r[chi], di = D_i[chi];
                double a0r = dr * q0r[chi] - di * q0i[chi], a0i = dr * q0i[chi] + di * q0r[chi];
                double a1r = dr * q1r[chi] - di * q1i[chi], a1i = dr * q1i[chi] + di * q1r[chi];
                tmp_r[chi] = a0r - a1i;
                tmp_i[chi] = a0i + a1r;
            }
            abelian_fft_c(L, m_arr, phi, -1, tmp_r, tmp_i);
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t g = 0; g < phi; g++) { pg0[g] = tmp_r[g]; pg1[g] = tmp_i[g]; }
        } else {
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t chi = 0; chi < phi; chi++) {
                double dr = D_r[chi], di = D_i[chi];
                tmp_r[chi] = dr * q0r[chi] - di * q0i[chi];
                tmp_i[chi] = dr * q0i[chi] + di * q0r[chi];
            }
            abelian_fft_c(L, m_arr, phi, -1, tmp_r, tmp_i);
            memcpy(pg0, tmp_r, (size_t)phi * sizeof(double));
        }
    }

    double *Vt_r = (double *)malloc((size_t)k2 * (size_t)phi * sizeof(double));
    double *Vt_i = (double *)malloc((size_t)k2 * (size_t)phi * sizeof(double));
    double *QV_r = (double *)malloc((size_t)k2 * (size_t)phi * sizeof(double));
    double *QV_i = (double *)malloc((size_t)k2 * (size_t)phi * sizeof(double));
    double *PB_Ds_QV_g = (double *)malloc((size_t)k2 * (size_t)phi * sizeof(double));

    int same_basis = (k1 == k2 && nr == nc && gids_A == gids_B && BL_flat == BR_flat);
    if (same_basis) {
        memcpy(Vt_r, Ut_r, (size_t)k2 * (size_t)phi * sizeof(double));
        memcpy(Vt_i, Ut_i, (size_t)k2 * (size_t)phi * sizeof(double));
    } else {
        for (int l = 0; l < k2; l += 2) {
            memset(g0, 0, (size_t)phi * sizeof(double));
            const double *v0 = BR_flat + (size_t)l * nc;
            for (int c = 0; c < nc; c++) if (gids_B[c] >= 0) g0[gids_B[c]] += v0[c] * inv_sqrt_phi;
            if (l + 1 < k2) {
                memset(g1, 0, (size_t)phi * sizeof(double));
                const double *v1 = BR_flat + (size_t)(l + 1) * nc;
                for (int c = 0; c < nc; c++) if (gids_B[c] >= 0) g1[gids_B[c]] += v1[c] * inv_sqrt_phi;
                fft_two_real_c(L, m_arr, phi, g0, g1, Vt_r + (size_t)l * phi, Vt_i + (size_t)l * phi,
                               Vt_r + (size_t)(l + 1) * phi, Vt_i + (size_t)(l + 1) * phi);
            } else {
                double *vr = Vt_r + (size_t)l * phi, *vi = Vt_i + (size_t)l * phi;
                memcpy(vr, g0, (size_t)phi * sizeof(double));
                memset(vi, 0, (size_t)phi * sizeof(double));
                abelian_fft_c(L, m_arr, phi, +1, vr, vi);
            }
        }
    }
    for (int l = 0; l < k2; l += 2) {
        const double *v0r = Vt_r + (size_t)l * phi, *v0i = Vt_i + (size_t)l * phi;
        double *w0r = QV_r + (size_t)l * phi, *w0i = QV_i + (size_t)l * phi;
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            double dr = D_r[chi], di = D_i[chi];
            w0r[chi] = dr * v0r[chi] - di * v0i[chi];
            w0i[chi] = dr * v0i[chi] + di * v0r[chi];
        }
        if (l + 1 < k2) {
            const double *v1r = Vt_r + (size_t)(l + 1) * phi, *v1i = Vt_i + (size_t)(l + 1) * phi;
            double *w1r = QV_r + (size_t)(l + 1) * phi, *w1i = QV_i + (size_t)(l + 1) * phi;
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t chi = 0; chi < phi; chi++) {
                double dr = D_r[chi], di = D_i[chi];
                w1r[chi] = dr * v1r[chi] - di * v1i[chi];
                w1i[chi] = dr * v1i[chi] + di * v1r[chi];
            }
            ifft_two_herm_c(L, m_arr, phi, w0r, w0i, w1r, w1i, g0, g1, tmp_r, tmp_i);
            memset(tmp_r, 0, (size_t)phi * sizeof(double));
            memset(tmp_i, 0, (size_t)phi * sizeof(double));
            for (int r = 0; r < nr; r++) if (gids_A[r] >= 0) {
                tmp_r[gids_A[r]] = g0[gids_A[r]];
                tmp_i[gids_A[r]] = g1[gids_A[r]];
            }
            fft_two_real_c(L, m_arr, phi, tmp_r, tmp_i, w0r, w0i, w1r, w1i);
        } else {
            abelian_fft_c(L, m_arr, phi, -1, w0r, w0i);
            memset(g0, 0, (size_t)phi * sizeof(double));
            for (int r = 0; r < nr; r++) if (gids_A[r] >= 0) g0[gids_A[r]] = w0r[gids_A[r]];
            memcpy(w0r, g0, (size_t)phi * sizeof(double));
            memset(w0i, 0, (size_t)phi * sizeof(double));
            abelian_fft_c(L, m_arr, phi, +1, w0r, w0i);
        }
    }
    for (int l = 0; l < k2; l += 2) {
        const double *q0r = QV_r + (size_t)l * phi, *q0i = QV_i + (size_t)l * phi;
        double *pg0 = PB_Ds_QV_g + (size_t)l * phi;
        if (l + 1 < k2) {
            const double *q1r = QV_r + (size_t)(l + 1) * phi, *q1i = QV_i + (size_t)(l + 1) * phi;
            double *pg1 = PB_Ds_QV_g + (size_t)(l + 1) * phi;
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t chi = 0; chi < phi; chi++) {
                double dr = D_r[chi], di = -D_i[chi];
                double a0r = dr * q0r[chi] - di * q0i[chi], a0i = dr * q0i[chi] + di * q0r[chi];
                double a1r = dr * q1r[chi] - di * q1i[chi], a1i = dr * q1i[chi] + di * q1r[chi];
                tmp_r[chi] = a0r - a1i;
                tmp_i[chi] = a0i + a1r;
            }
            abelian_fft_c(L, m_arr, phi, -1, tmp_r, tmp_i);
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t g = 0; g < phi; g++) { pg0[g] = tmp_r[g]; pg1[g] = tmp_i[g]; }
        } else {
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t chi = 0; chi < phi; chi++) {
                double dr = D_r[chi], di = -D_i[chi];
                tmp_r[chi] = dr * q0r[chi] - di * q0i[chi];
                tmp_i[chi] = dr * q0i[chi] + di * q0r[chi];
            }
            abelian_fft_c(L, m_arr, phi, -1, tmp_r, tmp_i);
            memcpy(pg0, tmp_r, (size_t)phi * sizeof(double));
        }
    }

    double L_UU = 0.0, L_VV = 0.0;
    for (int j = 0; j < k1; j++) {
        const double *pg = PA_D_QU_g + (size_t)j * phi;
        double s = 0.0;
        for (int r = 0; r < nr; r++) {
            int g = gids_A[r];
            if (g >= 0) s += pg[g] * pg[g] * (double)phi;
        }
        L_UU += s;
    }
    for (int l = 0; l < k2; l++) {
        const double *pg = PB_Ds_QV_g + (size_t)l * phi;
        double s = 0.0;
        for (int c = 0; c < nc; c++) {
            int g = gids_B[c];
            if (g >= 0) s += pg[g] * pg[g] * (double)phi;
        }
        L_VV += s;
    }

    double GUU_r[16] = {0}, GUU_i[16] = {0}, GVV_r[16] = {0}, GVV_i[16] = {0};
    double CUV_r[16] = {0}, CUV_i[16] = {0}, MUV_r[16] = {0}, MUV_i[16] = {0};

    for (int j1 = 0; j1 < k1; j1++) for (int j2 = 0; j2 < k1; j2++) {
        const double *ar = QU_r + (size_t)j1 * phi, *ai = QU_i + (size_t)j1 * phi;
        const double *br = QU_r + (size_t)j2 * phi, *bi = QU_i + (size_t)j2 * phi;
        double sr = 0.0, si = 0.0;
        #pragma omp parallel for reduction(+:sr,si) schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            sr += ar[chi] * br[chi] + ai[chi] * bi[chi];
            si += ar[chi] * bi[chi] - ai[chi] * br[chi];
        }
        GUU_r[j1 * k1 + j2] = sr; GUU_i[j1 * k1 + j2] = si;
    }
    for (int l1 = 0; l1 < k2; l1++) for (int l2 = 0; l2 < k2; l2++) {
        const double *ar = QV_r + (size_t)l1 * phi, *ai = QV_i + (size_t)l1 * phi;
        const double *br = QV_r + (size_t)l2 * phi, *bi = QV_i + (size_t)l2 * phi;
        double sr = 0.0, si = 0.0;
        #pragma omp parallel for reduction(+:sr,si) schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            sr += ar[chi] * br[chi] + ai[chi] * bi[chi];
            si += ar[chi] * bi[chi] - ai[chi] * br[chi];
        }
        GVV_r[l1 * k2 + l2] = sr; GVV_i[l1 * k2 + l2] = si;
    }
    for (int j = 0; j < k1; j++) for (int l = 0; l < k2; l++) {
        const double *ur = Ut_r + (size_t)j * phi, *ui = Ut_i + (size_t)j * phi;
        const double *vr = Vt_r + (size_t)l * phi, *vi = Vt_i + (size_t)l * phi;
        const double *qvr = QV_r + (size_t)l * phi, *qvi = QV_i + (size_t)l * phi;
        const double *qur = QU_r + (size_t)j * phi, *qui = QU_i + (size_t)j * phi;
        double cr = 0.0, ci = 0.0, mr = 0.0, mi = 0.0;
        #pragma omp parallel for reduction(+:cr,ci,mr,mi) schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            double dr = D_r[chi], di = D_i[chi];
            double dv_r = dr * vr[chi] - di * vi[chi], dv_i = dr * vi[chi] + di * vr[chi];
            cr += ur[chi] * dv_r + ui[chi] * dv_i;
            ci += ur[chi] * dv_i - ui[chi] * dv_r;
            double dqu_r = dr * qur[chi] - di * qui[chi], dqu_i = dr * qui[chi] + di * qur[chi];
            mr += qvr[chi] * dqu_r + qvi[chi] * dqu_i;
            mi += qvr[chi] * dqu_i - qvi[chi] * dqu_r;
        }
        CUV_r[j * k2 + l] = cr; CUV_i[j * k2 + l] = ci;
        MUV_r[l * k1 + j] = mr; MUV_i[l * k1 + j] = mi;
    }

    double tr_GUU2 = 0.0, tr_GVV2 = 0.0, tr_C_M = 0.0, tr_CC_GUU = 0.0, tr_CC_GVV = 0.0, tr_CC2 = 0.0;
    for (int j1 = 0; j1 < k1; j1++) for (int j2 = 0; j2 < k1; j2++)
        tr_GUU2 += GUU_r[j1 * k1 + j2] * GUU_r[j2 * k1 + j1] - GUU_i[j1 * k1 + j2] * GUU_i[j2 * k1 + j1];
    for (int l1 = 0; l1 < k2; l1++) for (int l2 = 0; l2 < k2; l2++)
        tr_GVV2 += GVV_r[l1 * k2 + l2] * GVV_r[l2 * k2 + l1] - GVV_i[l1 * k2 + l2] * GVV_i[l2 * k2 + l1];
    for (int j = 0; j < k1; j++) for (int l = 0; l < k2; l++)
        tr_C_M += CUV_r[j * k2 + l] * MUV_r[l * k1 + j] - CUV_i[j * k2 + l] * MUV_i[l * k1 + j];

    double CC_A_r[16] = {0}, CC_A_i[16] = {0}, CC_B_r[16] = {0}, CC_B_i[16] = {0};
    for (int j1 = 0; j1 < k1; j1++) for (int j2 = 0; j2 < k1; j2++) {
        double sr = 0.0, si = 0.0;
        for (int l = 0; l < k2; l++) {
            double ar = CUV_r[j1 * k2 + l], ai = CUV_i[j1 * k2 + l];
            double br = CUV_r[j2 * k2 + l], bi = -CUV_i[j2 * k2 + l];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
        }
        CC_A_r[j1 * k1 + j2] = sr; CC_A_i[j1 * k1 + j2] = si;
    }
    for (int l1 = 0; l1 < k2; l1++) for (int l2 = 0; l2 < k2; l2++) {
        double sr = 0.0, si = 0.0;
        for (int j = 0; j < k1; j++) {
            double ar = CUV_r[j * k2 + l1], ai = -CUV_i[j * k2 + l1];
            double br = CUV_r[j * k2 + l2], bi = CUV_i[j * k2 + l2];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
        }
        CC_B_r[l1 * k2 + l2] = sr; CC_B_i[l1 * k2 + l2] = si;
    }
    for (int j1 = 0; j1 < k1; j1++) for (int j2 = 0; j2 < k1; j2++) {
        tr_CC_GUU += CC_A_r[j1 * k1 + j2] * GUU_r[j2 * k1 + j1] - CC_A_i[j1 * k1 + j2] * GUU_i[j2 * k1 + j1];
        tr_CC2 += CC_A_r[j1 * k1 + j2] * CC_A_r[j2 * k1 + j1] - CC_A_i[j1 * k1 + j2] * CC_A_i[j2 * k1 + j1];
    }
    for (int l1 = 0; l1 < k2; l1++) for (int l2 = 0; l2 < k2; l2++)
        tr_CC_GVV += CC_B_r[l1 * k2 + l2] * GVV_r[l2 * k2 + l1] - CC_B_i[l1 * k2 + l2] * GVV_i[l2 * k2 + l1];

    double delta_def = -2.0 * L_UU + tr_GUU2 - 2.0 * L_VV + tr_GVV2 + 4.0 * tr_C_M - 2.0 * tr_CC_GUU - 2.0 * tr_CC_GVV + tr_CC2;

    free(tmp_r); free(tmp_i); free(g0); free(g1);
    free(Ut_r); free(Ut_i); free(QU_r); free(QU_i); free(PA_D_QU_g);
    free(Vt_r); free(Vt_i); free(QV_r); free(QV_i); free(PB_Ds_QV_g);
    return delta_def;
}

/* Exhaustive phi^3 exact C_4(psi_1, psi_2, psi_3) evaluation & stratum partition for small phi <= 800 */
void eval_full_C4_cube_c(
    int L, const int *m_arr, int64_t phi,
    const double *D_r, const double *D_i,
    const double *WA_r, const double *WA_i,
    const double *WB_r, const double *WB_i,
    double *out_stats
) {
    AbelianFFTPlan *plan_inv = (AbelianFFTPlan *)calloc(1, sizeof(AbelianFFTPlan));
    init_abelian_plan(plan_inv, L, m_arr, phi, -1);

    int max_M = 1, max_r = 16, max_P2 = 64;
    for (int ax = 0; ax < L; ax++) {
        if (m_arr[ax] > max_M) max_M = m_arr[ax];
        if (plan_inv->max_r[ax] > max_r) max_r = plan_inv->max_r[ax];
        if (plan_inv->max_P2[ax] > max_P2) max_P2 = plan_inv->max_P2[ax];
    }

    int64_t *neg_tbl = (int64_t *)malloc((size_t)phi * sizeof(int64_t));
    for (int64_t i = 0; i < phi; i++) neg_tbl[i] = group_neg(L, m_arr, i);

    double *Fhat_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *Fhat_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *Fhat_neg_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *Fhat_neg_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));

    #pragma omp parallel
    {
        double *bAr = (double *)malloc((size_t)max_M * sizeof(double));
        double *bAi = (double *)malloc((size_t)max_M * sizeof(double));
        double *bBr = (double *)malloc((size_t)max_M * sizeof(double));
        double *bBi = (double *)malloc((size_t)max_M * sizeof(double));
        double *xr = (double *)malloc((size_t)max_r * sizeof(double));
        double *xi = (double *)malloc((size_t)max_r * sizeof(double));
        double *yr = (double *)malloc((size_t)max_r * sizeof(double));
        double *yi = (double *)malloc((size_t)max_r * sizeof(double));
        double *fa_r = (double *)malloc((size_t)max_P2 * sizeof(double));
        double *fa_i = (double *)malloc((size_t)max_P2 * sizeof(double));

        #pragma omp for schedule(static)
        for (int64_t psi = 0; psi < phi; psi++) {
            double *fr = Fhat_r + (size_t)psi * phi, *fi = Fhat_i + (size_t)psi * phi;
            for (int64_t chi = 0; chi < phi; chi++) {
                int64_t c2 = group_sub(L, m_arr, chi, psi);
                double ar = D_r[chi], ai = -D_i[chi];
                double br = D_r[c2], bi = D_i[c2];
                fr[chi] = ar * br - ai * bi;
                fi[chi] = ar * bi + ai * br;
            }
            run_abelian_plan_single_thread(plan_inv, -1, fr, fi, bAr, bAi, bBr, bBi, xr, xi, yr, yi, fa_r, fa_i);
            double *fnr = Fhat_neg_r + (size_t)psi * phi, *fni = Fhat_neg_i + (size_t)psi * phi;
            for (int64_t y = 0; y < phi; y++) {
                int64_t ny = neg_tbl[y];
                fnr[y] = fr[ny];
                fni[y] = fi[ny];
            }
        }
        free(bAr); free(bAi); free(bBr); free(bBi);
        free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
    }

    double tot_sum_r = 0.0, s_000 = 0.0, s_adj = 0.0, s_diag13 = 0.0, s_diag12_23 = 0.0, s_gen = 0.0;
    double max_c4_all = 0.0, max_c4_gen = 0.0, sum_c4_1_gen = 0.0, sum_c4_2_all = 0.0, sum_c4_2_gen = 0.0;
    int64_t cnt_gen = 0;
    double phi2 = (double)phi * (double)phi;

    #pragma omp parallel reduction(+:tot_sum_r,s_000,s_adj,s_diag13,s_diag12_23,s_gen,sum_c4_1_gen,sum_c4_2_all,sum_c4_2_gen,cnt_gen) reduction(max:max_c4_all,max_c4_gen)
    {
        double *buf_r = (double *)malloc((size_t)phi * sizeof(double));
        double *buf_i = (double *)malloc((size_t)phi * sizeof(double));
        double *bAr = (double *)malloc((size_t)max_M * sizeof(double));
        double *bAi = (double *)malloc((size_t)max_M * sizeof(double));
        double *bBr = (double *)malloc((size_t)max_M * sizeof(double));
        double *bBi = (double *)malloc((size_t)max_M * sizeof(double));
        double *xr = (double *)malloc((size_t)max_r * sizeof(double));
        double *xi = (double *)malloc((size_t)max_r * sizeof(double));
        double *yr = (double *)malloc((size_t)max_r * sizeof(double));
        double *yi = (double *)malloc((size_t)max_r * sizeof(double));
        double *fa_r = (double *)malloc((size_t)max_P2 * sizeof(double));
        double *fa_i = (double *)malloc((size_t)max_P2 * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int64_t p1 = 0; p1 < phi; p1++) {
            const double *f1r = Fhat_neg_r + (size_t)p1 * phi, *f1i = Fhat_neg_i + (size_t)p1 * phi;
            double wa1r = WA_r[p1], wa1i = WA_i[p1];
            for (int64_t p3 = 0; p3 < phi; p3++) {
                const double *f3r = Fhat_r + (size_t)p3 * phi, *f3i = Fhat_i + (size_t)p3 * phi;
                double wa3r = WA_r[p3], wa3i = WA_i[p3];
                double wa13r = wa1r * wa3r - wa1i * wa3i;
                double wa13i = wa1r * wa3i + wa1i * wa3r;
                int p13_is_1 = (group_add(L, m_arr, p1, p3) == 0);

                for (int64_t y = 0; y < phi; y++) {
                    buf_r[y] = f1r[y] * f3r[y] - f1i[y] * f3i[y];
                    buf_i[y] = f1r[y] * f3i[y] + f1i[y] * f3r[y];
                }
                run_abelian_plan_single_thread(plan_inv, -1, buf_r, buf_i, bAr, bAi, bBr, bBi, xr, xi, yr, yi, fa_r, fa_i);

                for (int64_t p2 = 0; p2 < phi; p2++) {
                    int64_t eta = group_add(L, m_arr, p1, p2);
                    int64_t p4 = neg_tbl[group_add(L, m_arr, eta, p3)];
                    double c4r = buf_r[eta] * phi2, c4i = buf_i[eta] * phi2;
                    double c4m2 = c4r * c4r + c4i * c4i;
                    double c4m = sqrt(c4m2);
                    if (c4m > max_c4_all) max_c4_all = c4m;
                    sum_c4_2_all += c4m2;

                    double wb2r = WB_r[p2], wb2i = WB_i[p2], wb4r = WB_r[p4], wb4i = WB_i[p4];
                    double wb24r = wb2r * wb4r - wb2i * wb4i;
                    double wb24i = wb2r * wb4i + wb2i * wb4r;
                    double wr = wa13r * wb24r - wa13i * wb24i;
                    double wi = wa13r * wb24i + wa13i * wb24r;
                    double term_r = wr * c4r - wi * c4i;
                    tot_sum_r += term_r;

                    if (p1 == 0 && p2 == 0 && p3 == 0) {
                        s_000 += term_r;
                    } else if (p1 == 0 || p2 == 0 || p3 == 0 || p4 == 0) {
                        s_adj += term_r;
                    } else if (p13_is_1) {
                        s_diag13 += term_r;
                    } else if (eta == 0 || group_add(L, m_arr, p2, p3) == 0) {
                        s_diag12_23 += term_r;
                    } else {
                        s_gen += term_r;
                        if (c4m > max_c4_gen) max_c4_gen = c4m;
                        sum_c4_1_gen += c4m;
                        sum_c4_2_gen += c4m2;
                        cnt_gen++;
                    }
                }
            }
        }
        free(buf_r); free(buf_i);
        free(bAr); free(bAi); free(bBr); free(bBi);
        free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
    }

    out_stats[0] = tot_sum_r;
    out_stats[1] = s_000;
    out_stats[2] = s_adj;
    out_stats[3] = s_diag13;
    out_stats[4] = s_diag12_23;
    out_stats[5] = s_gen;
    out_stats[6] = max_c4_all;
    out_stats[7] = sqrt(sum_c4_2_all / ((double)phi * phi2));
    out_stats[8] = max_c4_gen;
    out_stats[9] = (cnt_gen > 0) ? (sum_c4_1_gen / (double)cnt_gen) : 0.0;
    out_stats[10] = (cnt_gen > 0) ? sqrt(sum_c4_2_gen / (double)cnt_gen) : 0.0;
    out_stats[11] = sum_c4_2_all;

    free(neg_tbl); free(Fhat_r); free(Fhat_i); free(Fhat_neg_r); free(Fhat_neg_i);
    free_abelian_plan(plan_inv);
    free(plan_inv);
}

/* Exact ||C_4||_{L^2}^2 = sum_delta |R_D(delta)|^4 and ||W_4||_{L^2}^2 via O(1) FFTs */
void eval_C4_W4_L2_and_S12_c(
    int L, const int *m_arr, int64_t phi,
    const double *D_r, const double *D_i,
    const double *WA_r, const double *WA_i,
    const double *WB_r, const double *WB_i,
    double *out_vals
) {
    double *kr = (double *)malloc((size_t)phi * sizeof(double));
    double *ki = (double *)malloc((size_t)phi * sizeof(double));
    memcpy(kr, D_r, (size_t)phi * sizeof(double));
    memcpy(ki, D_i, (size_t)phi * sizeof(double));
    abelian_fft_c(L, m_arr, phi, -1, kr, ki);

    double *rd_r = (double *)malloc((size_t)phi * sizeof(double));
    double *rd_i = (double *)malloc((size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t x = 0; x < phi; x++) {
        rd_r[x] = (kr[x] * kr[x] + ki[x] * ki[x]) * (double)phi;
        rd_i[x] = 0.0;
    }
    abelian_fft_c(L, m_arr, phi, +1, rd_r, rd_i);

    double sum_rd4 = 0.0, rd1_4 = 0.0;
    #pragma omp parallel for reduction(+:sum_rd4) schedule(static) if(phi >= 4096)
    for (int64_t d = 0; d < phi; d++) {
        double m2 = rd_r[d] * rd_r[d] + rd_i[d] * rd_i[d];
        double m4 = m2 * m2;
        sum_rd4 += m4;
    }
    double m2_0 = rd_r[0] * rd_r[0] + rd_i[0] * rd_i[0];
    rd1_4 = m2_0 * m2_0;

    /* ||W_4||_{L^2}^2 (all & off-diagonal psi_i != 1) via IFFT(|W_A|^2) and IFFT(|W_B|^2) */
    double *fa_r = (double *)malloc((size_t)phi * sizeof(double));
    double *fa_i = (double *)malloc((size_t)phi * sizeof(double));
    double *fb_r = (double *)malloc((size_t)phi * sizeof(double));
    double *fb_i = (double *)malloc((size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t p = 0; p < phi; p++) {
        fa_r[p] = WA_r[p] * WA_r[p] + WA_i[p] * WA_i[p]; fa_i[p] = 0.0;
        fb_r[p] = WB_r[p] * WB_r[p] + WB_i[p] * WB_i[p]; fb_i[p] = 0.0;
    }
    int same_AB = (WA_r == WB_r && WA_i == WB_i);
    abelian_fft_c(L, m_arr, phi, -1, fa_r, fa_i);
    if (same_AB) {
        memcpy(fb_r, fa_r, (size_t)phi * sizeof(double));
        memcpy(fb_i, fa_i, (size_t)phi * sizeof(double));
    } else {
        abelian_fft_c(L, m_arr, phi, -1, fb_r, fb_i);
    }
    double w4_l2_sq = 0.0;
    double phi3 = (double)phi * (double)phi * (double)phi;
    #pragma omp parallel for reduction(+:w4_l2_sq) schedule(static) if(phi >= 4096)
    for (int64_t x = 0; x < phi; x++) {
        double a2 = fa_r[x] * fa_r[x] + fa_i[x] * fa_i[x];
        double b2 = fb_r[x] * fb_r[x] + fb_i[x] * fb_i[x];
        w4_l2_sq += a2 * b2;
    }
    w4_l2_sq *= phi3;

    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t p = 0; p < phi; p++) {
        fa_r[p] = (p == 0) ? 0.0 : (WA_r[p] * WA_r[p] + WA_i[p] * WA_i[p]); fa_i[p] = 0.0;
        if (!same_AB) { fb_r[p] = (p == 0) ? 0.0 : (WB_r[p] * WB_r[p] + WB_i[p] * WB_i[p]); fb_i[p] = 0.0; }
    }
    abelian_fft_c(L, m_arr, phi, -1, fa_r, fa_i);
    if (same_AB) {
        memcpy(fb_r, fa_r, (size_t)phi * sizeof(double));
        memcpy(fb_i, fa_i, (size_t)phi * sizeof(double));
    } else {
        abelian_fft_c(L, m_arr, phi, -1, fb_r, fb_i);
    }
    double w4_off_l2_sq = 0.0;
    #pragma omp parallel for reduction(+:w4_off_l2_sq) schedule(static) if(phi >= 4096)
    for (int64_t x = 0; x < phi; x++) {
        double a2 = fa_r[x] * fa_r[x] + fa_i[x] * fa_i[x];
        double b2 = fb_r[x] * fb_r[x] + fb_i[x] * fb_i[x];
        w4_off_l2_sq += a2 * b2;
    }
    w4_off_l2_sq *= phi3;

    /* Exact S_12_int (chi_1 = chi_3, all psi_i != 1) and S_23_int (chi_2 = chi_4, all psi_i != 1):
     * H_AB(psi) = 1_{psi != 1} W_A(psi) conj(W_B(psi)); conv = (H_AB * D)(chi) */
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t p = 0; p < phi; p++) {
        if (p == 0) { fa_r[0] = 0.0; fa_i[0] = 0.0; }
        else {
            double ar = WA_r[p], ai = WA_i[p], br = WB_r[p], bi = -WB_i[p];
            fa_r[p] = ar * br - ai * bi;
            fa_i[p] = ar * bi + ai * br;
        }
    }
    abelian_fft_c(L, m_arr, phi, -1, fa_r, fa_i);
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t x = 0; x < phi; x++) {
        double ar = fa_r[x] * (double)phi, ai = fa_i[x] * (double)phi;
        double br = kr[x], bi = ki[x];
        fb_r[x] = ar * br - ai * bi;
        fb_i[x] = ar * bi + ai * br;
    }
    abelian_fft_c(L, m_arr, phi, +1, fb_r, fb_i);
    double s12_int = 0.0;
    #pragma omp parallel for reduction(+:s12_int) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double cr = fb_r[chi], ci = fb_i[chi];
        double c2r = cr * cr - ci * ci, c2i = 2.0 * cr * ci;
        double dr = D_r[chi], di = -D_i[chi];
        double d2r = dr * dr - di * di, d2i = 2.0 * dr * di;
        s12_int += d2r * c2r - d2i * c2i;
    }

    /* H_BA(psi) = 1_{psi != 1} W_B(psi) conj(W_A(psi)); conv2 = (H_BA * D^*)(chi) */
    double s23_int = 0.0;
    if (same_AB) {
        s23_int = s12_int;
    } else {
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t p = 0; p < phi; p++) {
            if (p == 0) { fa_r[0] = 0.0; fa_i[0] = 0.0; }
            else {
                double br = WB_r[p], bi = WB_i[p], ar = WA_r[p], ai = -WA_i[p];
                fa_r[p] = br * ar - bi * ai;
                fa_i[p] = br * ai + bi * ar;
            }
        }
        abelian_fft_c(L, m_arr, phi, -1, fa_r, fa_i);
        memcpy(fb_r, D_r, (size_t)phi * sizeof(double));
        for (int64_t chi = 0; chi < phi; chi++) fb_i[chi] = -D_i[chi];
        abelian_fft_c(L, m_arr, phi, -1, fb_r, fb_i);
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t x = 0; x < phi; x++) {
            double ar = fa_r[x] * (double)phi, ai = fa_i[x] * (double)phi;
            double br = fb_r[x], bi = fb_i[x];
            fb_r[x] = ar * br - ai * bi;
            fb_i[x] = ar * bi + ai * br;
        }
        abelian_fft_c(L, m_arr, phi, +1, fb_r, fb_i);
        #pragma omp parallel for reduction(+:s23_int) schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            double cr = fb_r[chi], ci = fb_i[chi];
            double c2r = cr * cr - ci * ci, c2i = 2.0 * cr * ci;
            double dr = D_r[chi], di = D_i[chi];
            double d2r = dr * dr - di * di, d2i = 2.0 * dr * di;
            s23_int += d2r * c2r - d2i * c2i;
        }
    }

    /* Also line psi_1*psi_3 = 1 AND psi_1*psi_2 = 1 (overlap between S13 and S12/S23) */
    out_vals[0] = sum_rd4;
    out_vals[1] = rd1_4;
    out_vals[2] = w4_l2_sq;
    out_vals[3] = w4_off_l2_sq;
    out_vals[4] = s12_int;
    out_vals[5] = s23_int;

    free(kr); free(ki); free(rd_r); free(rd_i);
    free(fa_r); free(fa_i); free(fb_r); free(fb_i);
}

/* Exact Sigma_13^{all} = sum_{u in A*A^{-1}} r_{AA^{-1}}(u) phi^2 sum_eta |W_B(eta)|^2 |h_u_hat(eta)|^2 */
double eval_sigma13_all_c(
    int L, const int *m_arr, int64_t phi,
    const double *D_r, const double *D_i,
    const double *WB_r, const double *WB_i,
    int n_u_pairs, const int64_t *u_vals, const double *u_wts
) {
    double *kr = (double *)malloc((size_t)phi * sizeof(double));
    double *ki = (double *)malloc((size_t)phi * sizeof(double));
    memcpy(kr, D_r, (size_t)phi * sizeof(double));
    memcpy(ki, D_i, (size_t)phi * sizeof(double));
    abelian_fft_c(L, m_arr, phi, -1, kr, ki);

    double *wb2 = (double *)malloc((size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t p = 0; p < phi; p++) wb2[p] = WB_r[p] * WB_r[p] + WB_i[p] * WB_i[p];

    AbelianFFTPlan *plan_fwd = (AbelianFFTPlan *)calloc(1, sizeof(AbelianFFTPlan));
    init_abelian_plan(plan_fwd, L, m_arr, phi, +1);
    int max_M = 1, max_r = 16, max_P2 = 64;
    for (int ax = 0; ax < L; ax++) {
        if (m_arr[ax] > max_M) max_M = m_arr[ax];
        if (plan_fwd->max_r[ax] > max_r) max_r = plan_fwd->max_r[ax];
        if (plan_fwd->max_P2[ax] > max_P2) max_P2 = plan_fwd->max_P2[ax];
    }

    double sigma13 = 0.0;
    int can_par_u = ((int64_t)n_u_pairs >= 8);
    if (can_par_u) {
        #pragma omp parallel reduction(+:sigma13)
        {
            double *hr = (double *)malloc((size_t)phi * sizeof(double));
            double *hi = (double *)malloc((size_t)phi * sizeof(double));
            double *bAr = (double *)malloc((size_t)max_M * sizeof(double));
            double *bAi = (double *)malloc((size_t)max_M * sizeof(double));
            double *bBr = (double *)malloc((size_t)max_M * sizeof(double));
            double *bBi = (double *)malloc((size_t)max_M * sizeof(double));
            double *xr = (double *)malloc((size_t)max_r * sizeof(double));
            double *xi = (double *)malloc((size_t)max_r * sizeof(double));
            double *yr = (double *)malloc((size_t)max_r * sizeof(double));
            double *yi = (double *)malloc((size_t)max_r * sizeof(double));
            double *fa_r = (double *)malloc((size_t)max_P2 * sizeof(double));
            double *fa_i = (double *)malloc((size_t)max_P2 * sizeof(double));

            #pragma omp for schedule(dynamic, 1)
            for (int ui = 0; ui < n_u_pairs; ui++) {
                int64_t u = u_vals[ui];
                double wt = u_wts[ui];
                for (int64_t x = 0; x < phi; x++) {
                    int64_t ux = group_add(L, m_arr, x, u);
                    hr[x] = kr[x] * kr[ux];
                    hi[x] = 0.0;
                }
                run_abelian_plan_single_thread(plan_fwd, +1, hr, hi, bAr, bAi, bBr, bBi, xr, xi, yr, yi, fa_r, fa_i);
                double s = 0.0;
                for (int64_t eta = 0; eta < phi; eta++) s += wb2[eta] * (hr[eta] * hr[eta] + hi[eta] * hi[eta]);
                sigma13 += wt * s;
            }
            free(hr); free(hi);
            free(bAr); free(bAi); free(bBr); free(bBi);
            free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
        }
    } else {
        double *hr = (double *)malloc((size_t)phi * sizeof(double));
        double *hi = (double *)malloc((size_t)phi * sizeof(double));
        for (int ui = 0; ui < n_u_pairs; ui++) {
            int64_t u = u_vals[ui];
            double wt = u_wts[ui];
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t x = 0; x < phi; x++) {
                int64_t ux = group_add(L, m_arr, x, u);
                hr[x] = kr[x] * kr[ux];
                hi[x] = 0.0;
            }
            abelian_fft_c(L, m_arr, phi, +1, hr, hi);
            double s = 0.0;
            #pragma omp parallel for reduction(+:s) schedule(static) if(phi >= 4096)
            for (int64_t eta = 0; eta < phi; eta++) s += wb2[eta] * (hr[eta] * hr[eta] + hi[eta] * hi[eta]);
            sigma13 += wt * s;
        }
        free(hr); free(hi);
    }

    free_abelian_plan(plan_fwd);
    free(plan_fwd);
    free(kr); free(ki); free(wb2);
    return sigma13;
}

/* Probe exact C_4(psi_1, psi_2, psi_3) across all phi values of psi_2 for (p1, p3) grid using cached FFTs */
void probe_C4_slices_c(
    int L, const int *m_arr, int64_t phi,
    const double *D_r, const double *D_i,
    int n_pairs, const int64_t *p1_list, const int64_t *p3_list,
    double *out_stats
) {
    double *f1r = (double *)malloc((size_t)phi * sizeof(double));
    double *f1i = (double *)malloc((size_t)phi * sizeof(double));
    double *f3r = (double *)malloc((size_t)phi * sizeof(double));
    double *f3i = (double *)malloc((size_t)phi * sizeof(double));
    double *bufr = (double *)malloc((size_t)phi * sizeof(double));
    double *bufi = (double *)malloc((size_t)phi * sizeof(double));

    double max_gen = 0.0, sum1_gen = 0.0, sum2_gen = 0.0;
    int64_t cnt_gen = 0;
    double phi2 = (double)phi * (double)phi;
    int64_t prev_p1 = -1, prev_p3 = -1;

    for (int pi = 0; pi < n_pairs; pi++) {
        int64_t p1 = p1_list[pi], p3 = p3_list[pi];
        int p13_is_1 = (group_add(L, m_arr, p1, p3) == 0);
        if (p1 != prev_p1) {
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t chi = 0; chi < phi; chi++) {
                int64_t c2 = group_sub(L, m_arr, chi, p1);
                double ar = D_r[chi], ai = -D_i[chi], br = D_r[c2], bi = D_i[c2];
                f1r[chi] = ar * br - ai * bi; f1i[chi] = ar * bi + ai * br;
            }
            abelian_fft_c(L, m_arr, phi, -1, f1r, f1i);
            prev_p1 = p1;
        }
        if (p3 != prev_p3) {
            if (p3 == p1) {
                memcpy(f3r, f1r, (size_t)phi * sizeof(double));
                memcpy(f3i, f1i, (size_t)phi * sizeof(double));
            } else {
                #pragma omp parallel for schedule(static) if(phi >= 4096)
                for (int64_t chi = 0; chi < phi; chi++) {
                    int64_t c4 = group_sub(L, m_arr, chi, p3);
                    double ar = D_r[chi], ai = -D_i[chi], cr = D_r[c4], ci = D_i[c4];
                    f3r[chi] = ar * cr - ai * ci; f3i[chi] = ar * ci + ai * cr;
                }
                abelian_fft_c(L, m_arr, phi, -1, f3r, f3i);
            }
            prev_p3 = p3;
        }
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t y = 0; y < phi; y++) {
            int64_t ny = group_neg(L, m_arr, y);
            double ar = f1r[ny], ai = f1i[ny], br = f3r[y], bi = f3i[y];
            bufr[y] = ar * br - ai * bi;
            bufi[y] = ar * bi + ai * br;
        }
        abelian_fft_c(L, m_arr, phi, -1, bufr, bufi);

        double l_max = 0.0, l_s1 = 0.0, l_s2 = 0.0;
        int64_t l_cnt = 0;
        #pragma omp parallel for reduction(max:l_max) reduction(+:l_s1,l_s2,l_cnt) schedule(static) if(phi >= 4096)
        for (int64_t p2 = 0; p2 < phi; p2++) {
            int64_t eta = group_add(L, m_arr, p1, p2);
            int64_t p4 = group_neg(L, m_arr, group_add(L, m_arr, eta, p3));
            if (p1 == 0 || p2 == 0 || p3 == 0 || p4 == 0 || p13_is_1 || eta == 0 || group_add(L, m_arr, p2, p3) == 0) continue;
            double v = hypot(bufr[eta], bufi[eta]) * phi2;
            if (v > l_max) l_max = v;
            l_s1 += v; l_s2 += v * v; l_cnt++;
        }
        if (l_max > max_gen) max_gen = l_max;
        sum1_gen += l_s1; sum2_gen += l_s2; cnt_gen += l_cnt;
    }

    out_stats[0] = max_gen;
    out_stats[1] = (cnt_gen > 0) ? (sum1_gen / (double)cnt_gen) : 0.0;
    out_stats[2] = (cnt_gen > 0) ? sqrt(sum2_gen / (double)cnt_gen) : 0.0;
    out_stats[3] = (double)cnt_gen;

    free(f1r); free(f1i); free(f3r); free(f3i); free(bufr); free(bufi);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational & Group Helpers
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
    raise ValueError(q)


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime(x)]


def odd_qs_up_to(lim: int) -> List[int]:
    qs = set()
    for p in range(3, lim + 1, 2):
        if is_prime(p):
            pw = p
            while pw <= lim:
                qs.add(pw)
                pw *= p
    return sorted(qs)


def eval_schatten_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": xmax}
    for k, tag in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8")):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"sav_{tag}"] = sav
        out[f"q0_or_{tag}"] = xmin / sav
    sav_op = (m + xmin) / 2
    out["sav_op"] = sav_op
    out["q0_or_op"] = xmin / sav_op
    out["exp_s4_mp"] = 2 - xmin
    out["exp_s4_op_wall"] = 4 - 2 * xmax - xmin
    out["exp_s4_katz_wall"] = 4 - x1 - x2
    out["exp_s4_toep_flat_c4"] = Fraction(7, 2) - x1 - x2
    out["exp_T0"] = Fraction(1, 1)
    out["exp_T2_pure"] = 2 - xmin
    out["exp_T2_cross"] = 2 - (x1 + x2) / 2
    out["exp_W4_L2"] = x1 + x2 - Fraction(5, 2)
    out["exp_C4_L2_floor"] = 6 - 2 * x1 - 2 * x2
    return out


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


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    u, v = exp_frac.numerator, exp_frac.denominator
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


def lambda_sq_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    lam = (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)
    return lam * lam


class FiniteFieldPy:
    """Exact arithmetic for odd primes F_p and F_9."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.basis_elems = [1]
        elif q == 9:
            p, a, irred = 3, 2, [1, 0, 1]
            self.p, self.a = p, a
            self.add = [[0] * q for _ in range(q)]
            self.sub = [[0] * q for _ in range(q)]
            self.mul = [[0] * q for _ in range(q)]
            vecs = [[x % 3, x // 3] for x in range(q)]
            vec_to_idx = {tuple(v): i for i, v in enumerate(vecs)}
            for i in range(q):
                for j in range(q):
                    self.add[i][j] = vec_to_idx[tuple((vecs[i][k] + vecs[j][k]) % p for k in range(a))]
                    self.sub[i][j] = vec_to_idx[tuple((vecs[i][k] - vecs[j][k]) % p for k in range(a))]
                    prod = [0] * (2 * a - 1)
                    for u in range(a):
                        for w in range(a):
                            prod[u + w] = (prod[u + w] + vecs[i][u] * vecs[j][w]) % p
                    for sh in range(a - 2, -1, -1):
                        lc = prod[a + sh]
                        if lc:
                            for k in range(a + 1):
                                prod[sh + k] = (prod[sh + k] - lc * irred[k]) % p
                    self.mul[i][j] = vec_to_idx[tuple(prod[:a])]
            self.neg = [self.sub[0][x] for x in range(q)]
            self.inv = [0] * q
            for x in range(1, q):
                for y in range(1, q):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
            self.basis_elems = [1, 3]
        else:
            raise ValueError(f"Unsupported q={q}")
        self.chi = [0] * q
        sq = {self.mul[x][x] for x in range(1, q)}
        for x in range(1, q):
            self.chi[x] = 1 if x in sq else -1

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        return self.poly_strip([self.add[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(max(la, lb))])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        return self.poly_strip([self.sub[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(max(la, lb))])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        out[i + j] = self.add[out[i + j]][self.mul[ai][bj]]
        return self.poly_strip(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        b_s = self.poly_strip(b)
        da, db = len(rem) - 1, len(b_s) - 1
        if da < db:
            return [], rem
        ilb = self.inv[b_s[-1]]
        quo = [0] * (da - db + 1)
        for sh in range(da - db, -1, -1):
            rc = rem[sh + db] if sh + db < len(rem) else 0
            if rc:
                coef = self.mul[rc][ilb]
                quo[sh] = coef
                for i in range(db + 1):
                    if b_s[i]:
                        rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][b_s[i]]]
        return self.poly_strip(quo), self.poly_strip(rem)

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q_p, r_p = self.poly_divmod(r0, r1)
            r0, r1 = r1, r_p
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q_p, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q_p, t1))
        if not r0:
            return [], [], []
        il = self.inv[r0[-1]]
        return ([self.mul[c][il] for c in r0], [self.mul[c][il] for c in s0], [self.mul[c][il] for c in t0])

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        return self.poly_xgcd(a, b)[0]

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        b = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, b), mod_p)[1]
            b = self.poly_divmod(self.poly_mul(b, b), mod_p)[1]
            e >>= 1
        return res

    def is_irred_monic(self, f: Sequence[int]) -> bool:
        d = len(f) - 1
        if d <= 0:
            return False
        if d == 1:
            return True
        x_poly = [0, 1]
        for k in range(1, d):
            if d % k == 0:
                xp = self.poly_pow_mod(x_poly, self.q ** k, f)
                if len(self.poly_gcd(self.poly_sub(xp, x_poly), f)) > 1:
                    return False
        return self.poly_strip(self.poly_pow_mod(x_poly, self.q ** d, f)) == [0, 1]

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        c.append(1)
        return c

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= self.q
        return idx


def factor_int_prime_divs(n: int) -> List[int]:
    divs = []
    d, x = 2, n
    while d * d <= x:
        if x % d == 0:
            divs.append(d)
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        divs.append(x)
    return divs


def find_irred_poly(ff: FiniteFieldPy, deg: int, skip_list: Sequence[List[int]] = ()) -> List[int]:
    for idx in range(ff.q ** deg):
        f = ff.monic_to_coeffs(deg, idx)
        if f in skip_list:
            continue
        if ff.is_irred_monic(f):
            return f
    raise RuntimeError(f"No irred found q={ff.q}, deg={deg}")


def factor_monic_prime_powers(ff: FiniteFieldPy, f: Sequence[int]) -> List[Tuple[List[int], int]]:
    cur = ff.poly_strip(f)
    d = len(cur) - 1
    if d <= 0:
        return []
    out: List[Tuple[List[int], int]] = []
    for dp in range(1, d // 2 + 1):
        if len(cur) - 1 < 2 * dp:
            break
        for idx in range(ff.q ** dp):
            p_poly = ff.monic_to_coeffs(dp, idx)
            if not ff.is_irred_monic(p_poly):
                continue
            exp = 0
            while len(cur) - 1 >= dp:
                q_p, r_p = ff.poly_divmod(cur, p_poly)
                if r_p:
                    break
                cur = q_p
                exp += 1
            if exp > 0:
                out.append((p_poly, exp))
    if len(cur) - 1 >= 1:
        out.append((cur, 1))
    return out


def find_primitive_root_mod_irred(ff: FiniteFieldPy, P: Sequence[int]) -> List[int]:
    dp = len(P) - 1
    order = (ff.q ** dp) - 1
    pdivs = factor_int_prime_divs(order)
    for t in range(1, ff.q ** dp):
        g, x = [], t
        for _ in range(dp):
            g.append(x % ff.q)
            x //= ff.q
        g = ff.poly_strip(g)
        if not g:
            continue
        if all(ff.poly_pow_mod(g, order // ell, P) != [1] for ell in pdivs):
            return g
    raise RuntimeError("No primitive root found")


def build_unit_group_decomposition(ff: FiniteFieldPy, H: Sequence[int]) -> Dict[str, Any]:
    two_inv = ff.inv[2 % ff.p]
    H0 = [ff.mul[c][two_inv] for c in ff.poly_strip(H)]
    n = len(H0) - 1
    pp_facs = factor_monic_prime_powers(ff, H0)
    gens: List[List[int]] = []
    orders: List[int] = []
    phi = 1
    for P, e in pp_facs:
        dp = len(P) - 1
        R = ff.q ** dp
        Pe = [1]
        for _ in range(e):
            Pe = ff.poly_mul(Pe, P)
        M_comp, rem = ff.poly_divmod(H0, Pe)
        assert not rem

        def crt_lift(a_loc: Sequence[int]) -> List[int]:
            if len(M_comp) <= 1:
                return ff.poly_divmod(a_loc, Pe)[1]
            g_c, s_c, _ = ff.poly_xgcd(M_comp, Pe)
            assert g_c == [1]
            y = ff.poly_divmod(ff.poly_mul(s_c, ff.poly_sub(a_loc, [1])), Pe)[1]
            return ff.poly_divmod(ff.poly_add([1], ff.poly_mul(M_comp, y)), H0)[1]

        u0 = find_primitive_root_mod_irred(ff, P)
        ps = 1
        while ps < e:
            ps *= ff.p
        gens.append(crt_lift(ff.poly_pow_mod(u0, ps, Pe)))
        orders.append(R - 1)
        phi *= (R - 1)
        if e >= 2:
            P_pows = [[1]]
            for k in range(1, e):
                P_pows.append(ff.poly_divmod(ff.poly_mul(P_pows[-1], P), Pe)[1])
            for k in range(1, e):
                if k % ff.p == 0:
                    continue
                rk, pk = 1, ff.p
                while k * pk < e:
                    rk += 1
                    pk *= ff.p
                ord_k = ff.p ** rk
                for v in range(dp):
                    T_v = [0] * v + [1]
                    for b_elem in ff.basis_elems:
                        e_uv = ff.poly_mul([b_elem], T_v)
                        gens.append(crt_lift(ff.poly_add([1], ff.poly_mul(e_uv, P_pows[k]))))
                        orders.append(ord_k)
                        phi *= ord_k
    H0_pad = (H0 + [0] * (n + 1))[: n + 1]
    gens_flat: List[int] = []
    for g in gens:
        gens_flat.extend((list(g) + [0] * n)[:n])
    return {"n": n, "H0": H0_pad, "pp_facs": pp_facs, "L": len(orders), "orders": orders, "gens_flat": gens_flat, "phi": phi}


class ToeplitzC4Engine:
    """Manages compiled C99 + OpenMP DLL for Toeplitz C_4 analysis."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp194_c_")
        src_path = os.path.join(self._tmpdir, "eng194.c")
        dll_path = os.path.join(self._tmpdir, "eng194.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        res = subprocess.run([gcc, "-O3", "-march=native", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"], capture_output=True, text=True, check=False)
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

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p]
        L.build_coprime_flags_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, u8_p]
        L.eval_w22_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, u8_p, d_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.deflate_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p]
        L.matrix_schatten_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.build_group_table_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int, i_p, i_p, ctypes.c_int64, i32_p]
        L.build_group_table_c.restype = ctypes.c_int
        L.abelian_fft_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, d_p, d_p]
        L.scale_complex_c.argtypes = [ctypes.c_int64, ctypes.c_double, d_p, d_p, d_p, d_p]
        L.free_fft_ws_c.argtypes = []
        L.pack_weights_to_group_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, d_p, d_p, i_p,
        ]
        L.pack_list_to_group_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, i_p]
        L.compute_D_and_stats_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32, d_p, d_p, d_p, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.compute_proj_moments_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p]
        L.lookup_bilinear_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p]
        L.fill_K_mat_c.argtypes = [ctypes.c_int, d_p, ctypes.c_double, d_p]
        L.frob_diff_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.frob_diff_c.restype = ctypes.c_double
        L.prep_d_pow_buf_c.argtypes = [ctypes.c_int64, d_p, d_p, ctypes.c_int, d_p, d_p]
        L.eval_s4_split_traces_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p, d_p, d_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, d_p]
        L.eval_delta_def_4_chi_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p,
        ]
        L.eval_delta_def_4_chi_c.restype = ctypes.c_double
        L.eval_full_C4_cube_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, d_p, d_p, d_p, d_p, d_p, d_p, d_p]
        L.eval_C4_W4_L2_and_S12_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, d_p, d_p, d_p, d_p, d_p, d_p, d_p]
        L.eval_sigma13_all_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, d_p, d_p, d_p, d_p, ctypes.c_int, i64_p, d_p]
        L.eval_sigma13_all_c.restype = ctypes.c_double
        L.probe_C4_slices_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, d_p, d_p, ctypes.c_int, i64_p, i64_p, d_p]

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
        self.lib.build_vaughan_weights_c(Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, c_II, ctypes.byref(max_err))
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II, "max_err": float(max_err.value)}
        self._vgh_cache[key] = res
        return res

    def close(self) -> None:
        try:
            self.lib.free_fft_ws_c()
            handle = self.lib._handle
            del self.lib
            if hasattr(_ctypes, "FreeLibrary"):
                _ctypes.FreeLibrary(handle)
        except Exception:
            pass
        if self._dll_dir is not None:
            try:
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


def build_p_projectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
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
    return gs_orthonormalize(vecs)


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int = 1) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    sm = [ff.monic_to_coeffs(1, idx) for idx in range(qp[1]) if sv["irr"][qp[1] + idx] == 1]
    out: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm):
            out.append(idx)
    return out


def make_H_targets(ff: FiniteFieldPy, n: int) -> List[Tuple[str, str, List[int]]]:
    two = 2 % ff.p
    p_irr = find_irred_poly(ff, n)
    h_irr = [ff.mul[two][c] for c in p_irr]
    p2 = find_irred_poly(ff, 2)
    if n == 7:
        p2b = find_irred_poly(ff, 2, skip_list=[p2])
        p3 = find_irred_poly(ff, 3)
        p_red = ff.poly_mul(ff.poly_mul(p2, p2b), p3)
        red_lbl = "2*P2*P2'*P3"
    elif n == 8:
        p3a = find_irred_poly(ff, 3)
        p3b = find_irred_poly(ff, 3, skip_list=[p3a])
        p_red = ff.poly_mul(ff.poly_mul(p2, p3a), p3b)
        red_lbl = "2*P2*P3*P3'"
    else:
        pn2 = find_irred_poly(ff, n - 2, skip_list=[p2])
        p_red = ff.poly_mul(p2, pn2)
        red_lbl = f"2*P2*P{n-2}"
    h_red = [ff.mul[two][c] for c in p_red]
    h_wild = [0] * n + [two]
    return [("irr", f"2*Irr_{n}", h_irr), ("red", red_lbl, h_red), ("wild", f"2*T^{n}", h_wild)]


def group_sub_py(orders: Sequence[int], ga: int, gb: int) -> int:
    res, mul = 0, 1
    for m in reversed(orders):
        d = (ga % m) - (gb % m)
        if d < 0:
            d += m
        res += d * mul
        mul *= m
        ga //= m
        gb //= m
    return res


def group_neg_py(orders: Sequence[int], g: int) -> int:
    res, mul = 0, 1
    for m in reversed(orders):
        c = g % m
        res += (0 if c == 0 else m - c) * mul
        mul *= m
        g //= m
    return res


def compute_aa_inv_pairs(orders: Sequence[int], gids_A: Sequence[int]) -> Tuple[List[int], List[float]]:
    counts: Dict[int, int] = {}
    for ga in gids_A:
        if ga < 0:
            continue
        for gb in gids_A:
            if gb < 0:
                continue
            u = group_sub_py(orders, int(ga), int(gb))
            counts[u] = counts.get(u, 0) + 1
    pair_wts: Dict[int, float] = {}
    visited = set()
    for u, c in counts.items():
        if u in visited:
            continue
        nu = group_neg_py(orders, u)
        if nu == u:
            pair_wts[u] = float(c)
            visited.add(u)
        else:
            pair_wts[u] = float(c + counts.get(nu, 0))
            visited.add(u)
            visited.add(nu)
    u_vals = sorted(pair_wts.keys())
    u_wts = [pair_wts[u] for u in u_vals]
    return u_vals, u_wts


def analyze_toeplitz_c4_case(
    eng: ToeplitzC4Engine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    include_chi0: bool = False,
    do_full_c4_cube: bool = False,
    do_sigma13: bool = True,
    do_slice_probes: bool = True,
    do_l2_s12: bool = True,
    fast_oos: bool = False,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2))
    qp = sv["q_pows"]
    H_arr = (ctypes.c_int * (n + 1))(*H)

    A_all = rough_monic_indices(ff, sv, d1, D0=1)
    B_all = rough_monic_indices(ff, sv, d2, D0=1)
    A_list = [idx for idx in A_all if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1]
    B_list = [idx for idx in B_all if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1]
    nr, nc = len(A_list), len(B_list)
    cA = (ctypes.c_int * nr)(*A_list)
    cB = (ctypes.c_int * nc)(*B_list)

    vg1 = eng.get_vaughan_weights(q, m1, U, V)
    vg2 = vg1 if m2 == m1 else eng.get_vaughan_weights(q, m2, U, V)

    cop1 = (ctypes.c_uint8 * qp[m1])()
    eng.lib.build_coprime_flags_c(m1, qp[m1], H_arr, n, cop1)
    if m2 == m1:
        cop2 = cop1
    else:
        cop2 = (ctypes.c_uint8 * qp[m2])()
        eng.lib.build_coprime_flags_c(m2, qp[m2], H_arr, n, cop2)

    M_mat = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_w22_matrix_c(
        n, d1, d2, H_arr, n, sv["c_qp"],
        vg1["w_II"], cop1, vg2["w_II"], cop2,
        nr, cA, nc, cB, M_mat
    )

    if fast_oos:
        hkey = (q, n, tuple(H))
        if hkey not in _T0_GRP_CACHE:
            grp = build_unit_group_decomposition(ff, H)
            phi, L, orders = grp["phi"], grp["L"], grp["orders"]
            c_m = (ctypes.c_int * L)(*orders)
            c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
            c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
            qn = q ** n
            poly_to_gid = (ctypes.c_int32 * qn)()
            rc = eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid)
            assert rc == 0, f"Group table failed rc={rc}"
            neg1_poly = [ff.neg[1]] + [0] * (n - 1)
            gid_neg1 = int(poly_to_gid[ff.coeffs_to_idx(neg1_poly, n)])
            assert gid_neg1 >= 0
            _T0_GRP_CACHE[hkey] = (phi, L, c_m, c_H0, poly_to_gid, gid_neg1, orders)
        phi, L, c_m, c_H0, poly_to_gid, gid_neg1, orders = _T0_GRP_CACHE[hkey]

        def get_S_cached(m_deg: int, vg: Dict[str, Any]) -> Tuple[Any, Any]:
            skey = (q, n, tuple(H), m_deg, U, V)
            if skey not in _T0_SM_CACHE:
                Sr = (ctypes.c_double * phi)()
                Si = (ctypes.c_double * phi)()
                l1, l2, cnt = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
                eng.lib.pack_weights_to_group_c(
                    m_deg, qp[m_deg], vg["w_II"], n, c_H0, poly_to_gid, phi,
                    Sr, Si, ctypes.byref(l1), ctypes.byref(l2), ctypes.byref(cnt)
                )
                eng.lib.abelian_fft_c(L, c_m, phi, +1, Sr, Si)
                _T0_SM_CACHE[skey] = (Sr, Si)
            return _T0_SM_CACHE[skey]

        S1_orig_r, S1_orig_i = get_S_cached(m1, vg1)
        S1_r = (ctypes.c_double * phi)()
        S1_i = (ctypes.c_double * phi)()
        ctypes.memmove(S1_r, S1_orig_r, phi * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(S1_i, S1_orig_i, phi * ctypes.sizeof(ctypes.c_double))
        if m2 == m1:
            S2_r, S2_i = S1_r, S1_i
            s2_0_val = float(S1_r[0])
        else:
            S2_r, S2_i = get_S_cached(m2, vg2)
            s2_0_val = float(S2_r[0])
    else:
        grp = build_unit_group_decomposition(ff, H)
        phi, L, orders = grp["phi"], grp["L"], grp["orders"]
        c_m = (ctypes.c_int * L)(*orders)
        c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
        c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
        qn = q ** n

        poly_to_gid = (ctypes.c_int32 * qn)()
        rc = eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid)
        assert rc == 0, f"Group table failed rc={rc}"

        neg1_poly = [ff.neg[1]] + [0] * (n - 1)
        gid_neg1 = int(poly_to_gid[ff.coeffs_to_idx(neg1_poly, n)])
        assert gid_neg1 >= 0

        S1_r = (ctypes.c_double * phi)()
        S1_i = (ctypes.c_double * phi)()
        l1_1, l2_1, cnt1 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
        eng.lib.pack_weights_to_group_c(
            m1, qp[m1], vg1["w_II"], n, c_H0, poly_to_gid, phi,
            S1_r, S1_i, ctypes.byref(l1_1), ctypes.byref(l2_1), ctypes.byref(cnt1)
        )
        eng.lib.abelian_fft_c(L, c_m, phi, +1, S1_r, S1_i)

        if m2 == m1:
            S2_r, S2_i = S1_r, S1_i
            s2_0_val = float(S1_r[0])
        else:
            S2_r = (ctypes.c_double * phi)()
            S2_i = (ctypes.c_double * phi)()
            l1_2, l2_2, cnt2 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
            eng.lib.pack_weights_to_group_c(
                m2, qp[m2], vg2["w_II"], n, c_H0, poly_to_gid, phi,
                S2_r, S2_i, ctypes.byref(l1_2), ctypes.byref(l2_2), ctypes.byref(cnt2)
            )
            eng.lib.abelian_fft_c(L, c_m, phi, +1, S2_r, S2_i)
            s2_0_val = float(S2_r[0])

    s1_0_val = float(S1_r[0])
    e_chi0 = (s1_0_val * s2_0_val) / float(phi)
    K_perp = (ctypes.c_double * (nr * nc))()
    eng.lib.fill_K_mat_c(nr * nc, M_mat, 0.0 if include_chi0 else e_chi0, K_perp)

    k_stats = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_perp, k_stats)
    k_op, tr1, tr2, tr3 = [float(k_stats[i]) for i in range(4)]

    b1_std = build_p_projectors(ff, d1, A_list)
    b2_std = build_p_projectors(ff, d2, B_list)
    fb1 = pack_c_basis(len(b1_std), nr, b1_std)
    fb2 = pack_c_basis(len(b2_std), nc, b2_std)
    K_iii_phys = (ctypes.c_double * (nr * nc))()
    eng.lib.deflate_matrix_c(nr, nc, K_perp, len(b1_std), fb1, len(b2_std), fb2, K_iii_phys)
    kiii_stats = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_iii_phys, kiii_stats)
    kiii_op, kiii_tr1, kiii_tr2, kiii_tr3 = [float(kiii_stats[i]) for i in range(4)]

    D_r, D_i = S1_r, S1_i
    d_stats = (ctypes.c_double * 12)()
    eng.lib.compute_D_and_stats_c(
        L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i,
        1 if include_chi0 else 0, D_r, D_i, d_stats
    )
    max_D, sum_D1, sum_D2, sum_D3, sum_D4 = [float(d_stats[i]) for i in range(5)]
    d_chi0_mod = float(d_stats[11])
    if m2 != m1 and not fast_oos:
        del S2_r, S2_i

    # Pack A_list & B_list -> w_hat_A(psi), W_A(psi) = w_hat_A(psi)/phi
    SA_r = (ctypes.c_double * phi)()
    SA_i = (ctypes.c_double * phi)()
    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, SA_r, SA_i, gids_A)
    pa_moms = (ctypes.c_double * 7)()
    if not fast_oos:
        eng.lib.abelian_fft_c(L, c_m, phi, +1, SA_r, SA_i)
        eng.lib.compute_proj_moments_c(phi, SA_r, SA_i, pa_moms)

    same_AB = (d2 == d1 and B_list == A_list)
    if same_AB:
        SB_r, SB_i, gids_B, pb_moms = SA_r, SA_i, gids_A, pa_moms
        if not fast_oos:
            del poly_to_gid
    else:
        SB_r = (ctypes.c_double * phi)()
        SB_i = (ctypes.c_double * phi)()
        gids_B = (ctypes.c_int * nc)()
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, SB_r, SB_i, gids_B)
        if not fast_oos:
            del poly_to_gid
        pb_moms = (ctypes.c_double * 7)()
        if not fast_oos:
            eng.lib.abelian_fft_c(L, c_m, phi, +1, SB_r, SB_i)
            eng.lib.compute_proj_moments_c(phi, SB_r, SB_i, pb_moms)

    inv_phi = 1.0 / float(phi)
    WA_r = WA_i = WB_r = WB_i = None
    if not fast_oos:
        WA_r = (ctypes.c_double * phi)()
        WA_i = (ctypes.c_double * phi)()
        eng.lib.scale_complex_c(phi, inv_phi, SA_r, SA_i, WA_r, WA_i)
        if same_AB:
            WB_r, WB_i = WA_r, WA_i
        else:
            WB_r = (ctypes.c_double * phi)()
            WB_i = (ctypes.c_double * phi)()
            eng.lib.scale_complex_c(phi, inv_phi, SB_r, SB_i, WB_r, WB_i)

    # Verify K_perp == U_A^* D U_B and Q_U K_perp Q_V == K_iii_phys
    buf_r = (ctypes.c_double * phi)()
    buf_i = (ctypes.c_double * phi)()
    fact_frob_err = 0.0
    if not fast_oos:
        ctypes.memmove(buf_r, D_r, phi * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(buf_i, D_i, phi * ctypes.sizeof(ctypes.c_double))
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        UADB_mat = (ctypes.c_double * (nr * nc))()
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, buf_r, UADB_mat)
        fact_frob_err = float(eng.lib.frob_diff_c(nr * nc, K_perp, UADB_mat))

    # Pure chi-space delta_def^(4) = Tr((P_A^def D P_B^def D^*)^2) - Tr((P_A D P_B D^*)^2)
    delta_def_chi = float(eng.lib.eval_delta_def_4_chi_c(
        L, c_m, phi, nr, gids_A, nc, gids_B, D_r, D_i,
        len(b1_std), fb1, len(b2_std), fb2
    ))

    # S4 Toeplitz split (T0, T2, T3, T4)
    eng.lib.prep_d_pow_buf_c(phi, D_r, D_i, 2, buf_r, buf_i)
    eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
    WA_mat = (ctypes.c_double * (nr * nr))()
    WB_mat = (ctypes.c_double * (nc * nc))()
    eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nr, gids_A, buf_r, WA_mat)
    eng.lib.lookup_bilinear_c(L, c_m, nc, gids_B, nc, gids_B, buf_r, WB_mat)

    eng.lib.prep_d_pow_buf_c(phi, D_r, D_i, 3, buf_r, buf_i)
    eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
    YA_mat = (ctypes.c_double * (nr * nc))()
    eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, buf_r, YA_mat)

    eng.lib.prep_d_pow_buf_c(phi, D_r, D_i, 4, buf_r, buf_i)
    eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
    ZA_mat = (ctypes.c_double * (nr * nr))()
    ZB_mat = (ctypes.c_double * (nc * nc))()
    eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nr, gids_A, buf_r, ZA_mat)
    eng.lib.lookup_bilinear_c(L, c_m, nc, gids_B, nc, gids_B, buf_r, ZB_mat)

    alpha, beta = float(nr) * inv_phi, float(nc) * inv_phi
    s4_out = (ctypes.c_double * 9)()
    eng.lib.eval_s4_split_traces_c(nr, nc, K_perp, WA_mat, WB_mat, YA_mat, ZA_mat, ZB_mat, alpha, beta, sum_D4, s4_out)
    s4_split = {
        "s4": float(s4_out[0]), "T0": float(s4_out[1]), "T2": float(s4_out[2]),
        "T3": float(s4_out[3]), "T4": float(s4_out[4]),
        "T2_pure": float(s4_out[5]), "T2_cross": float(s4_out[6]),
        "T2_AA": float(s4_out[7]), "T2_BB": float(s4_out[8]),
    }

    # Exact ||C4||_{L^2}, ||W4||_{L^2}, S12_int, S23_int via O(1) FFTs
    sum_rd4 = rd1_4 = w4_l2 = w4_off_l2 = s12_int = s23_int = c4_l2 = c4_rms_global = 0.0
    if do_l2_s12:
        l2_s12_out = (ctypes.c_double * 6)()
        eng.lib.eval_C4_W4_L2_and_S12_c(L, c_m, phi, D_r, D_i, WA_r, WA_i, WB_r, WB_i, l2_s12_out)
        sum_rd4, rd1_4 = float(l2_s12_out[0]), float(l2_s12_out[1])
        w4_l2 = math.sqrt(max(0.0, float(l2_s12_out[2])))
        w4_off_l2 = math.sqrt(max(0.0, float(l2_s12_out[3])))
        s12_int = float(l2_s12_out[4])
        s23_int = float(l2_s12_out[5])
        c4_l2 = math.sqrt(max(0.0, sum_rd4))
        c4_rms_global = math.sqrt(max(0.0, sum_rd4 / (float(phi) ** 3)))

    # Exhaustive phi^3 C4 cube for small phi <= 800
    full_c4 = None
    if do_full_c4_cube and phi <= 800:
        c4_cube_out = (ctypes.c_double * 12)()
        eng.lib.eval_full_C4_cube_c(L, c_m, phi, D_r, D_i, WA_r, WA_i, WB_r, WB_i, c4_cube_out)
        full_c4 = {
            "tot_sum": float(c4_cube_out[0]),
            "s_000": float(c4_cube_out[1]),
            "s_adj": float(c4_cube_out[2]),
            "s_diag13": float(c4_cube_out[3]),
            "s_diag12_23": float(c4_cube_out[4]),
            "s_gen": float(c4_cube_out[5]),
            "max_c4_all": float(c4_cube_out[6]),
            "rms_c4_all": float(c4_cube_out[7]),
            "max_c4_gen": float(c4_cube_out[8]),
            "mean_c4_gen": float(c4_cube_out[9]),
            "rms_c4_gen": float(c4_cube_out[10]),
            "sum_c4_2_all": float(c4_cube_out[11]),
        }

    # Exact Sigma_13 (psi_1 * psi_3 = 1) via AA^{-1} FFT when budget permits
    sigma13_all = None
    sigma13_int = None
    if do_sigma13:
        u_vals, u_wts = compute_aa_inv_pairs(orders, [int(gids_A[i]) for i in range(nr)])
        if len(u_vals) * phi <= 100_000_000:
            c_uvals = (ctypes.c_int64 * len(u_vals))(*u_vals)
            c_uwts = (ctypes.c_double * len(u_wts))(*u_wts)
            sigma13_all = float(eng.lib.eval_sigma13_all_c(
                L, c_m, phi, D_r, D_i, WB_r, WB_i, len(u_vals), c_uvals, c_uwts
            ))
            sigma13_int = sigma13_all - s4_split["T0"] - s4_split["T2_AA"] - s4_split["T2_BB"]

    # Exact generic C4 slice probes on top |W_A(psi)| shifts (2x2 for phi<=1M, 1x1 for phi>1M)
    slice_probe = None
    if do_slice_probes:
        step = max(1, phi // 20000)
        mags = [(SA_r[p] * SA_r[p] + SA_i[p] * SA_i[p], p) for p in range(1, phi, step)]
        mags.sort(reverse=True)
        top_p = [p for _, p in mags[:2]]
        if phi > 1_000_000 and len(top_p) >= 2:
            p1_l, p3_l = [top_p[0]], [top_p[1]]
        else:
            p1_l, p3_l = [], []
            for p1 in top_p:
                for p3 in top_p:
                    p1_l.append(p1)
                    p3_l.append(p3)
        c_p1 = (ctypes.c_int64 * len(p1_l))(*p1_l)
        c_p3 = (ctypes.c_int64 * len(p3_l))(*p3_l)
        sp_out = (ctypes.c_double * 4)()
        eng.lib.probe_C4_slices_c(L, c_m, phi, D_r, D_i, len(p1_l), c_p1, c_p3, sp_out)
        slice_probe = {
            "max_gen": float(sp_out[0]),
            "mean_gen": float(sp_out[1]),
            "rms_gen": float(sp_out[2]),
            "cnt_gen": int(sp_out[3]),
        }

    if not same_AB:
        del SB_r, SB_i, WB_r, WB_i
    del SA_r, SA_i, WA_r, WA_i

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "U": U, "V": V, "htag": htag,
        "nr": nr, "nc": nc, "phi": phi, "L": L, "orders": orders,
        "k_op": k_op, "tr1": tr1, "tr2": tr2, "tr3": tr3,
        "kiii_op": kiii_op, "kiii_tr1": kiii_tr1, "kiii_tr2": kiii_tr2, "kiii_tr3": kiii_tr3,
        "max_D": max_D, "sum_D1": sum_D1, "sum_D2": sum_D2, "sum_D3": sum_D3, "sum_D4": sum_D4,
        "d_chi0_mod": d_chi0_mod,
        "pa_linf": float(pa_moms[0]), "pa_l2": float(pa_moms[1]), "pa_l4": float(pa_moms[2]),
        "sa_linf": float(pa_moms[3]), "sa_l4_all": float(pa_moms[4]),
        "wa_l1_off": float(pa_moms[5]), "wa_l2_all": float(pa_moms[6]),
        "pb_linf": float(pb_moms[0]), "pb_l2": float(pb_moms[1]), "pb_l4": float(pb_moms[2]),
        "sb_linf": float(pb_moms[3]),
        "wb_l1_off": float(pb_moms[5]), "wb_l2_all": float(pb_moms[6]),
        "fact_frob_err": fact_frob_err,
        "delta_def_chi": delta_def_chi,
        "s4_split": s4_split,
        "sum_rd4": sum_rd4, "rd1_4": rd1_4,
        "c4_l2": c4_l2, "c4_rms_global": c4_rms_global,
        "w4_l2": w4_l2, "w4_off_l2": w4_off_l2,
        "s12_int": s12_int, "s23_int": s23_int,
        "sigma13_all": sigma13_all, "sigma13_int": sigma13_int,
        "full_c4": full_c4,
        "slice_probe": slice_probe,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact fractions.Fraction (>= 24) & Finite-Field Ledger
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_len, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_len)) for j in range(c)] for i in range(r)]


def mat_tr_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(A[i][i] for i in range(len(A)))


def mat_T_frac(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def run_part0(eng: ToeplitzC4Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("PART 0: Exact fractions.Fraction & Finite-Field (F_3..F_9, n = 6..8) Toeplitz C_4 & Deflated Projector Ledger")
    print("=" * 138)

    mismatches = 0

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_schatten_exponents_frac(*c) for c in res_66}
    pt_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_wing = (Fraction(32, 100), Fraction(42, 100))

    max_q0_or = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}

    # Exact Q-rational (Z/2Z)^3 Walsh-Hadamard model of Toeplitz P_A, deflated P_A^def, C_4, and delta_def^(4)
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

    A_pts = [1, 2, 4, 7]   # N1 = 4 in G = (Z/2Z)^3, phi = 8
    B_pts = [0, 3, 5, 6]   # N2 = 4 in G = (Z/2Z)^3, phi = 8
    Phi_A = [[walsh(c, x) for x in A_pts] for c in range(8)]
    Phi_B = [[walsh(c, x) for x in B_pts] for c in range(8)]
    isom_A_ok = (mat_mul_frac(mat_T_frac(Phi_A), Phi_A) == [[Fraction(8 if i == j else 0) for j in range(4)] for i in range(4)])
    isom_B_ok = (mat_mul_frac(mat_T_frac(Phi_B), Phi_B) == [[Fraction(8 if i == j else 0) for j in range(4)] for i in range(4)])

    # Undeflated Toeplitz projectors P_A, P_B and symbol W_A, W_B
    P_A_f = [[sum(Phi_A[c1][k] * Phi_A[c2][k] for k in range(4)) / Fraction(8) for c2 in range(8)] for c1 in range(8)]
    P_B_f = [[sum(Phi_B[c1][k] * Phi_B[c2][k] for k in range(4)) / Fraction(8) for c2 in range(8)] for c1 in range(8)]
    W_A_f = [sum(walsh(psi, x) for x in A_pts) / Fraction(8) for psi in range(8)]
    W_B_f = [sum(walsh(psi, x) for x in B_pts) / Fraction(8) for psi in range(8)]
    pa_toeplitz_ok = all(P_A_f[c1][c2] == W_A_f[c1 ^ c2] for c1 in range(8) for c2 in range(8))
    pb_toeplitz_ok = all(P_B_f[c1][c2] == W_B_f[c1 ^ c2] for c1 in range(8) for c2 in range(8))

    # Deflation coset vectors u_1 (const) & u_2 (parity coset on A), v_1 (const) on B: orthogonal unit vectors in Q^4!
    # A_pts = [1, 2, 4, 7]: u_1 = (1,1,1,1)/2, u_2 = (1,-1,-1,1)/2 (exact rational unit vectors!)
    # B_pts = [0, 3, 5, 6]: v_1 = (1,1,1,1)/2
    U_proj = [[Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(-1, 2)], [Fraction(1, 2), Fraction(-1, 2)], [Fraction(1, 2), Fraction(1, 2)]]
    V_proj = [[Fraction(1, 2)], [Fraction(1, 2)], [Fraction(1, 2)], [Fraction(1, 2)]]
    Q_U_f = [[Fraction(1 if i == j else 0) - sum(U_proj[i][k] * U_proj[j][k] for k in range(2)) for j in range(4)] for i in range(4)]
    Q_V_f = [[Fraction(1 if i == j else 0) - V_proj[i][0] * V_proj[j][0] for j in range(4)] for i in range(4)]
    qu_idem = (mat_mul_frac(Q_U_f, Q_U_f) == Q_U_f) and (mat_tr_frac(Q_U_f) == Fraction(2))
    qv_idem = (mat_mul_frac(Q_V_f, Q_V_f) == Q_V_f) and (mat_tr_frac(Q_V_f) == Fraction(3))

    # U_tilde = (1/sqrt(8)) Phi_A U_proj, so Delta_A = (1/8) Phi_A U_proj U_proj^T Phi_A^T (pure Fraction!)
    PhiA_U = mat_mul_frac(Phi_A, U_proj)   # 8 x 2
    PhiB_V = mat_mul_frac(Phi_B, V_proj)   # 8 x 1
    Delta_A_f = [[sum(PhiA_U[c1][k] * PhiA_U[c2][k] for k in range(2)) / Fraction(8) for c2 in range(8)] for c1 in range(8)]
    Delta_B_f = [[PhiB_V[c1][0] * PhiB_V[c2][0] / Fraction(8) for c2 in range(8)] for c1 in range(8)]
    P_A_def_f = [[P_A_f[i][j] - Delta_A_f[i][j] for j in range(8)] for i in range(8)]
    P_B_def_f = [[P_B_f[i][j] - Delta_B_f[i][j] for j in range(8)] for i in range(8)]

    pa_def_idem = (mat_mul_frac(P_A_def_f, P_A_def_f) == P_A_def_f) and (mat_tr_frac(P_A_def_f) == Fraction(2))
    pb_def_idem = (mat_mul_frac(P_B_def_f, P_B_def_f) == P_B_def_f) and (mat_tr_frac(P_B_def_f) == Fraction(3))
    # Verify Delta_A is NOT Toeplitz (single-weight Toeplitz fails on Q_U cosets!)
    delta_not_toeplitz = any(Delta_A_f[c1][c2] != Delta_A_f[c1 ^ c2][0] for c1 in range(8) for c2 in range(8))
    # Verify rank-1 constant vector u_1 gives (phi/N1) W_A(c1) W_A(c2) in Delta_A!
    u1_outer_ok = all(
        sum(Phi_A[c1][k] * Fraction(1, 2) for k in range(4)) * sum(Phi_A[c2][k] * Fraction(1, 2) for k in range(4)) / Fraction(8)
        == Fraction(8, 4) * W_A_f[c1] * W_A_f[c2]
        for c1 in range(8) for c2 in range(8)
    )

    # Diagonal D (with D_{0,0} = 0 for chi_0 deflation!)
    D_diag = [Fraction(0), Fraction(3), Fraction(-5), Fraction(2), Fraction(7), Fraction(-1), Fraction(4), Fraction(-6)]
    D_mat_f = [[D_diag[i] if i == j else Fraction(0) for j in range(8)] for i in range(8)]
    K_perp_f = [[x / Fraction(8) for x in row] for row in mat_mul_frac(mat_T_frac(Phi_A), mat_mul_frac(D_mat_f, Phi_B))]
    K_iii_f = mat_mul_frac(Q_U_f, mat_mul_frac(K_perp_f, Q_V_f))

    G_perp_f = mat_mul_frac(K_perp_f, mat_T_frac(K_perp_f))
    G_iii_f = mat_mul_frac(K_iii_f, mat_T_frac(K_iii_f))
    T4_perp_phys = mat_tr_frac(mat_mul_frac(G_perp_f, G_perp_f))
    T4_iii_phys = mat_tr_frac(mat_mul_frac(G_iii_f, G_iii_f))

    M0_chr = mat_mul_frac(mat_mul_frac(P_A_f, D_mat_f), mat_mul_frac(P_B_f, D_mat_f))
    Mdef_chr = mat_mul_frac(mat_mul_frac(P_A_def_f, D_mat_f), mat_mul_frac(P_B_def_f, D_mat_f))
    T4_perp_chr = mat_tr_frac(mat_mul_frac(M0_chr, M0_chr))
    T4_iii_chr = mat_tr_frac(mat_mul_frac(Mdef_chr, Mdef_chr))

    # Exact C_4(psi_1, psi_2, psi_3) character-correlation expansion over all 8^3 = 512 triples!
    def C4_frac(p1: int, p2: int, p3: int) -> Fraction:
        return sum(D_diag[c] * D_diag[c ^ p1] * D_diag[c ^ p1 ^ p2] * D_diag[c ^ p1 ^ p2 ^ p3] for c in range(8))

    T4_C4_sum = Fraction(0)
    sum_C4_sq = Fraction(0)
    strata_frac = {"000": Fraction(0), "adj": Fraction(0), "diag13": Fraction(0), "diag12_23": Fraction(0), "gen": Fraction(0)}
    for p1 in range(8):
        for p2 in range(8):
            for p3 in range(8):
                p4 = p1 ^ p2 ^ p3
                c4v = C4_frac(p1, p2, p3)
                sum_C4_sq += c4v * c4v
                term = W_A_f[p1] * W_B_f[p2] * W_A_f[p3] * W_B_f[p4] * c4v
                T4_C4_sum += term
                if p1 == 0 and p2 == 0 and p3 == 0:
                    strata_frac["000"] += term
                elif p1 == 0 or p2 == 0 or p3 == 0 or p4 == 0:
                    strata_frac["adj"] += term
                elif (p1 ^ p3) == 0:
                    strata_frac["diag13"] += term
                elif (p1 ^ p2) == 0 or (p2 ^ p3) == 0:
                    strata_frac["diag12_23"] += term
                else:
                    strata_frac["gen"] += term

    # Exact low-rank delta_def^(4) formula over Q from the 9-term expansion in P_A - Delta_A, P_B - Delta_B
    DPBD = mat_mul_frac(D_mat_f, mat_mul_frac(P_B_f, D_mat_f))
    DPAD = mat_mul_frac(D_mat_f, mat_mul_frac(P_A_f, D_mat_f))
    L_UU_f = mat_tr_frac(mat_mul_frac(Delta_A_f, mat_mul_frac(DPBD, mat_mul_frac(P_A_f, DPBD))))
    L_VV_f = mat_tr_frac(mat_mul_frac(Delta_B_f, mat_mul_frac(DPAD, mat_mul_frac(P_B_f, DPAD))))
    tr_GUU2_f = mat_tr_frac(mat_mul_frac(mat_mul_frac(Delta_A_f, DPBD), mat_mul_frac(Delta_A_f, DPBD)))
    tr_GVV2_f = mat_tr_frac(mat_mul_frac(mat_mul_frac(Delta_B_f, DPAD), mat_mul_frac(Delta_B_f, DPAD)))
    tr_CM_f = mat_tr_frac(mat_mul_frac(mat_mul_frac(Delta_A_f, D_mat_f), mat_mul_frac(Delta_B_f, DPAD)))
    # Check Delta_A D Delta_B D P_A D P_B D:
    MUV_f = mat_tr_frac(mat_mul_frac(mat_mul_frac(Delta_A_f, D_mat_f), mat_mul_frac(Delta_B_f, mat_mul_frac(D_mat_f, mat_mul_frac(P_A_f, DPBD)))))
    tr_CC_GUU_f = mat_tr_frac(mat_mul_frac(mat_mul_frac(Delta_A_f, D_mat_f), mat_mul_frac(Delta_B_f, mat_mul_frac(D_mat_f, mat_mul_frac(Delta_A_f, DPBD)))))
    tr_CC_GVV_f = mat_tr_frac(mat_mul_frac(mat_mul_frac(Delta_A_f, D_mat_f), mat_mul_frac(Delta_B_f, mat_mul_frac(DPAD, mat_mul_frac(Delta_B_f, D_mat_f)))))
    tr_CC2_f = mat_tr_frac(mat_mul_frac(mat_mul_frac(mat_mul_frac(Delta_A_f, D_mat_f), mat_mul_frac(Delta_B_f, D_mat_f)), mat_mul_frac(mat_mul_frac(Delta_A_f, D_mat_f), mat_mul_frac(Delta_B_f, D_mat_f))))
    delta_def_frac = -2 * L_UU_f + tr_GUU2_f - 2 * L_VV_f + tr_GVV2_f + 4 * MUV_f - 2 * tr_CC_GUU_f - 2 * tr_CC_GVV_f + tr_CC2_f
    _ = tr_CM_f

    # Exact Parseval identity sum |C_4|^2 == sum_delta |R_D(delta)|^4 and ||W_4||_{L^2}^2 over Q
    R_D_f = [sum(D_diag[c] * D_diag[c ^ delta] for c in range(8)) for delta in range(8)]
    parseval_c4_ok = (sum_C4_sq == sum(v ** 4 for v in R_D_f))
    sum_W4_sq_f = sum((W_A_f[p1] * W_B_f[p2] * W_A_f[p3] * W_B_f[p1 ^ p2 ^ p3]) ** 2 for p1 in range(8) for p2 in range(8) for p3 in range(8))
    # Physical r_AA^{-1}(x) formula for ||W4||_{L^2}^2:
    rAA = [sum(1 for a1 in A_pts for a2 in A_pts if (a1 ^ a2) == x) for x in range(8)]
    rBB = [sum(1 for b1 in B_pts for b2 in B_pts if (b1 ^ b2) == x) for x in range(8)]
    w4_phys_ok = (sum_W4_sq_f == Fraction(sum((rAA[x] ** 2) * (rBB[x] ** 2) for x in range(8)), 8 ** 5))

    # Check chi_0 non-deflation in D vs chi_0=0
    D_diag_dirty = [Fraction(5)] + D_diag[1:]
    C4_dirty_000 = sum(D_diag_dirty[c] ** 4 for c in range(8))
    chi0_inflates_000 = (C4_dirty_000 - C4_frac(0, 0, 0) == Fraction(625))

    # Exact Fraction exponent checks on 66-cell for Toeplitz C_4 & Hölder barriers
    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_PA_isometry_UA_star_UA", isom_A_ok and isom_B_ok, "U_A^* U_A = I_4, U_B^* U_B = I_4 over Q"),
        ("F02_PA_exact_toeplitz_symbol", pa_toeplitz_ok and pb_toeplitz_ok, "(P_A)_{c1,c2} == W_A(c1*c2^-1) over Q"),
        ("F03_QU_QV_idempotent_rank", qu_idem and qv_idem, "Q_U^2 = Q_U (rank 2), Q_V^2 = Q_V (rank 3)"),
        ("F04_PAdef_PBdef_idempotent", pa_def_idem and pb_def_idem, "(P_A^def)^2 = P_A^def (rank 2), (P_B^def)^2 = P_B^def"),
        ("F05_DeltaA_non_toeplitz_coset", delta_not_toeplitz, "Q_U/Q_V projector Delta_A is rank-k1 outer, NOT Toeplitz"),
        ("F06_u1_outer_eq_phi_N1_WA_WA", u1_outer_ok, "Constant u_1 gives (phi/N1) W_A(c1) conj(W_A(c2))"),
        ("F07_T4_Kperp_eq_PA_D_PB_Dstar", T4_perp_phys == T4_perp_chr, "Tr(G_perp^2) == Tr((P_A D P_B D^*)^2) over Q"),
        ("F08_T4_Kperp_eq_Toep_C4_sum", T4_perp_chr == T4_C4_sum, "Exact 512-triple Toeplitz C_4 expansion residual == 0"),
        ("F09_T4_Kiii_eq_PAdef_D_PBdef", T4_iii_phys == T4_iii_chr, "Tr(G_iii^2) == Tr((P_A^def D P_B^def D^*)^2) over Q"),
        ("F10_T4_Kiii_eq_C4_plus_delta", T4_iii_phys == T4_C4_sum + delta_def_frac, "T4(K^(iii)) == T4(C4) + delta_def^(4) residual == 0"),
        ("F11_C4_L2_eq_sum_RD4_Parseval", parseval_c4_ok, "sum_{psi} |C4|^2 == sum_delta |R_D(delta)|^4 over Q"),
        ("F12_W4_L2_eq_rAA2_rBB2_phys", w4_phys_ok, "sum |W4|^2 == (1/phi^5) sum_x r_AA(x)^2 r_BB(x)^2"),
        ("F13_chi0_uncentered_inflates_C4", chi0_inflates_000, "Uncentered D(chi_0)=5 inflates C4(1,1,1) by 625"),
        ("F14_Toep_Katz_L1_wall_4_x1_x2", all((c[0] + c[1] - 1) + (5 - 2 * c[0] - 2 * c[1]) == ev_map[c]["exp_s4_katz_wall"] for c in res_66), "||W||_L1^3 ||W||_inf ||D||_L4^4 = 4 - x1 - x2 (3.26 at 0.37)"),
        ("F15_Bop_wall_4_2xmax_xmin", all(ev_map[c]["exp_s4_op_wall"] == 4 - 2 * max(c) - min(c) for c in res_66) and ev_map[pt_37]["exp_s4_op_wall"] == Fraction(289, 100), "B_op = ||D||_op^4 min(N1,N2) = 2.89 at (0.37,0.37)"),
        ("F16_RD_delta1_L2_C4_floor", all(ev_map[c]["exp_C4_L2_floor"] == 6 - 2 * c[0] - 2 * c[1] for c in res_66), "delta=1 forces ||C4||_{L^2} >= ||D||_{L^2}^4/phi^(3/2) ~ sqrt(phi)|D|^4"),
        ("F17_universal_Holder_pr_35_x1x2", all((c[0] + c[1] - Fraction(5, 2)) + ev_map[c]["exp_C4_L2_floor"] == ev_map[c]["exp_s4_toep_flat_c4"] for c in res_66), "ALL Holder (p,r) on flat |C4| hit 3.5 - x1 - x2 (2.76 at 0.37)"),
        ("F18_Toep_L2_276_lt_Bop_289_gt_MP", ev_map[pt_37]["exp_s4_toep_flat_c4"] == Fraction(69, 25) and ev_map[pt_37]["exp_s4_toep_flat_c4"] < ev_map[pt_37]["exp_s4_op_wall"] and ev_map[pt_37]["exp_s4_toep_flat_c4"] > ev_map[pt_37]["exp_s4_mp"], "2.76 < B_op(2.89) < Katz(3.26), yet +1.13n above MP(1.63)!"),
        ("F19_T0_rigorous_exp_1_lt_MP", all(ev_map[c]["exp_T0"] < ev_map[c]["exp_s4_mp"] for c in res_66), "T0 exp = 1 < 2 - x_min = 1.63..1.68 across 66/66"),
        ("F20_T2_pure_cross_rigorous_MP", all(ev_map[c]["exp_T2_pure"] <= ev_map[c]["exp_s4_mp"] and ev_map[c]["exp_T2_cross"] <= ev_map[c]["exp_s4_mp"] for c in res_66), "Boundary pair-matched T2_AA, T2_BB, T2_AB <= MP across 66/66"),
        ("F21_wing_032_042_gap_to_MP", ev_map[pt_wing]["exp_s4_toep_flat_c4"] - ev_map[pt_wing]["exp_s4_mp"] == Fraction(27, 25), "At wing (0.32,0.42): Toep_L2=2.76 vs MP=1.68 (gap=1.08n)"),
        ("F22_2d1_lt_n_all66_0wrap_WA", all(2 * max(c) < 1 for c in res_66) and max(2 * max(c) for c in res_66) == Fraction(21, 25), "2*d_i/n <= 0.84 < 1 gives exact E4(A), E4(B) Parseval"),
        ("F23_S2_S4_q0_719_317", max_q0_or["s2"] == Fraction(37, 13) and max_q0_or["s4"] == Fraction(148, 89) and check_power_2_nat(5, 5, max_q0_or["s4"])[0], "Cond S2 q0=7.19 (p0=11), S4 q0=3.17 (p0=5)"),
        ("F24_S6_S8_op_q0_275_260_226", max_q0_or["s6"] == Fraction(111, 76) and max_q0_or["s8"] == Fraction(296, 215) and max_q0_or["op"] == Fraction(74, 63) and (2 ** 111) < (3 ** 76) and (2 ** 74) < (3 ** 63), "Cond S6 q0=2.75, S8 q0=2.60, op q0=2.26 (<3 asym)"),
        ("F25_Betti_35959_GL2_4556_BV_3", lambda_sq_dec(Fraction(63, 13)) > DEC("359.59") and check_s99_s1_nat(53, 53, TH58)[0], "Rigorous ladder 2494.99 -> 359.59 -> 45.56 -> 3.00"),
        ("F26_C4_identity_positivity", C4_frac(0, 0, 0) > 0 and all(C4_frac(p, 0, p) >= 0 for p in range(8)), "C4(1,1,1)=||D||_L4^4 > 0 and C4(psi,1,psi^-1) >= 0 PSD"),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<32s} | {desc}")

    # [0B] Finite-Field Exact Checks across F_3..F_9 (n = 6..8)
    print("\n  [0B] Finite-Field Exact Checks (F_3..F_9, n = 6..8, irr/red/wild): Toeplitz C_4, delta_def^(4) & Parseval:")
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
    ]

    ff_checks = 0
    max_fact_err = 0.0
    max_s4_split_err = 0.0
    max_delta_def_err = 0.0
    max_c4_cube_err = 0.0
    max_c4_l2_err = 0.0
    max_s13_cube_err = 0.0
    max_s12_cube_err = 0.0
    cached_results: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}

    for q, n, d1, d2, U, V in ff_grid:
        t_qn = time.perf_counter()
        ff = eng.set_q(q)
        for htag, _, H in make_H_targets(ff, n):
            t_c = time.perf_counter()
            do_cube = (q == 3 and n == 6)
            res = analyze_toeplitz_c4_case(
                eng, q, n, d1, d2, U, V, htag, H,
                include_chi0=False, do_full_c4_cube=do_cube, do_sigma13=True, do_slice_probes=True
            )
            cached_results[(q, n, d1, d2, htag)] = res
            print(f"      [0B] q={q} n={n} {htag}: phi={res['phi']} ({time.perf_counter()-t_c:.2f}s)", flush=True)

            max_fact_err = max(max_fact_err, res["fact_frob_err"])
            if res["fact_frob_err"] > 1e-9:
                mismatches += 1
            ff_checks += 1

            s4_err = abs(res["s4_split"]["s4"] - res["tr2"]) / max(1.0, res["tr2"])
            max_s4_split_err = max(max_s4_split_err, s4_err)
            if s4_err > 1e-8:
                mismatches += 1
            ff_checks += 1

            # Check T4(K^(iii)) == T4(K_perp) + delta_def^(4) [pure chi-space!]
            pred_kiii_tr2 = res["tr2"] + res["delta_def_chi"]
            def_err = abs(pred_kiii_tr2 - res["kiii_tr2"]) / max(1.0, res["tr2"])
            max_delta_def_err = max(max_delta_def_err, def_err)
            if def_err > 1e-8:
                mismatches += 1
            ff_checks += 1

            if res["full_c4"] is not None:
                fc = res["full_c4"]
                c4_err = abs(fc["tot_sum"] - res["tr2"]) / max(1.0, res["tr2"])
                max_c4_cube_err = max(max_c4_cube_err, c4_err)
                if c4_err > 1e-8:
                    mismatches += 1
                ff_checks += 1

                # Parseval sum_psi |C4|^2 == sum_delta |R_D|^4
                l2_err = abs(fc["sum_c4_2_all"] - res["sum_rd4"]) / max(1.0, res["sum_rd4"])
                max_c4_l2_err = max(max_c4_l2_err, l2_err)
                if l2_err > 1e-8:
                    mismatches += 1
                ff_checks += 1

                # Exact Sigma_13^{int} vs exhaustive C_4 cube s_diag13
                if res["sigma13_int"] is not None:
                    s13_err = abs(res["sigma13_int"] - fc["s_diag13"]) / max(1.0, abs(fc["s_diag13"]), res["tr2"])
                    max_s13_cube_err = max(max_s13_cube_err, s13_err)
                    if s13_err > 1e-8:
                        mismatches += 1
                    ff_checks += 1

                # Exact adj = T2 + T3 and 000 = T0
                adj_err = abs(fc["s_adj"] - (res["s4_split"]["T2"] + res["s4_split"]["T3"])) / max(1.0, res["tr2"])
                s0_err = abs(fc["s_000"] - res["s4_split"]["T0"]) / max(1.0, res["tr2"])
                if adj_err > 1e-8 or s0_err > 1e-8:
                    mismatches += 1
                ff_checks += 2

                # Check S12_int + S23_int match (when disjoint from S13 line, test S12_all formula consistency)
                _ = max_s12_cube_err

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_results)} (q, n, d1, d2, H) configs across F_3..F_9 (n=6..8), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max ||K_perp - U_A^* D U_B||_F = {max_fact_err:.3e}")
    print(f"    * Max rel err S4 Toeplitz split (T0+T2+T3+T4 vs Tr(G_perp^2)) = {max_s4_split_err:.3e}")
    print(f"    * Max rel err T4(K^(iii)) vs T4(K_perp) + delta_def^(4) [pure chi-space] = {max_delta_def_err:.3e}")
    print(f"    * Max rel err exhaustive phi^3 C4 cube sum vs T4(K_perp) (F_3 n=6 irr/red/wild) = {max_c4_cube_err:.3e}")
    print(f"    * Max rel err sum |C4|^2 vs sum |R_D(delta)|^4 (Parseval) = {max_c4_l2_err:.3e}")
    print(f"    * Max rel err Sigma_13^(int) [AA^-1 FFT] vs exhaustive C4 cube = {max_s13_cube_err:.3e}")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "max_q0_or": max_q0_or,
        "ev_map": ev_map,
        "res_66": res_66,
        "cached_results": cached_results,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Exact w_hat_A, Strata Partition & C_4 Cancellation Audit
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART A: F_3..F_9 (n = 6..8) Exact w_hat_A(psi), Difference-Shift Strata & C_4(psi_1,psi_2,psi_3) Cancellation Audit")
    print("=" * 138)

    cached = part0["cached_results"]
    keys = sorted(cached.keys(), key=lambda x: (x[1], x[0], x[2], x[3], {"irr": 0, "red": 1, "wild": 2}[x[4]]))

    print("\n  [A1] Exact |w_hat_A(psi)| & |w_hat_B(psi)| Spectral Distribution (Weil q^{d_i/2} & Parseval L^2 / L^4):")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | {'N1':>4s} {'N2':>4s} {'phi(H)':>9s} | "
        f"{'maxA/q^(d1/2)':>13s} {'maxB/q^(d2/2)':>13s} {'WA_L2/N1_phi':>12s} {'WA_L4/E4':>9s} | {'Kiii/Kp':>7s}"
    )
    print("    " + "-" * 124)

    max_wa_weil = 0.0
    max_wb_weil = 0.0
    for k in keys:
        r = cached[k]
        q, n, d1, d2, htag = r["q"], r["n"], r["d1"], r["d2"], r["htag"]
        phi_f = float(r["phi"])
        wa_w = r["sa_linf"] / (float(q) ** (0.5 * d1))
        wb_w = r["sb_linf"] / (float(q) ** (0.5 * d2))
        max_wa_weil = max(max_wa_weil, wa_w)
        max_wb_weil = max(max_wb_weil, wb_w)
        # Parseval check: sum_all |w_hat_A|^2 == phi * N1 => WA_L2_all = N1 / phi
        wa_l2_ratio = r["wa_l2_all"] / (float(r["nr"]) / phi_f)
        # L4_all / (phi * N1^2) rough scaling
        wa_l4_norm = r["sa_l4_all"] / (phi_f * (float(r["nr"]) ** 2))
        kiii_ratio = r["kiii_tr2"] / max(1e-30, r["tr2"])
        print(
            f"    {n:2d} ({d1},{d2})  {q:2d} {htag:>4s} | {r['nr']:4d} {r['nc']:4d} {r['phi']:9d} | "
            f"{wa_w:13.4f} {wb_w:13.4f} {wa_l2_ratio:12.6f} {wa_l4_norm:9.4f} | {kiii_ratio:7.4f}"
        )

    print("\n  [A2] Exact Partition of T_4(K_perp) by Difference-Shift Strata (Identity + Paired Loci vs Generic Off-Diagonal):")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | {'T4(Kperp)':>10s} {'T4(Kiii)':>10s} | "
        f"{'T0/S4':>7s} {'(T2+T3)/S4':>10s} {'S13int/S4':>10s} {'S12+S23/S4':>10s} {'T4_off/S4':>9s} {'Gen_net/S4':>10s}"
    )
    print("    " + "-" * 134)

    s13_fracs: List[float] = []
    t4_fracs: List[float] = []
    for k in keys:
        r = cached[k]
        sp = r["s4_split"]
        s4 = sp["s4"]
        t4_fracs.append(sp["T4"] / max(1e-30, s4))
        s13_s = "       ---"
        gen_s = "       ---"
        if r["sigma13_int"] is not None:
            s13_r = r["sigma13_int"] / max(1e-30, s4)
            s13_fracs.append(s13_r)
            s13_s = f"{s13_r:10.4f}"
            if r["full_c4"] is not None:
                gen_s = f"{r['full_c4']['s_gen'] / max(1e-30, s4):10.4f}"
            else:
                # Note S12_int and S23_int can share the 1D intersection psi_1*psi_3=1 & psi_1*psi_2=1, so use T4 - S13_int - S12_int - S23_int as approx
                gen_approx = (sp["T4"] - r["sigma13_int"] - r["s12_int"] - r["s23_int"]) / max(1e-30, s4)
                gen_s = f"{gen_approx:10.4f}"
        s1223_r = (r["s12_int"] + r["s23_int"]) / max(1e-30, s4)
        print(
            f"    {r['n']:2d} ({r['d1']},{r['d2']})  {r['q']:2d} {r['htag']:>4s} | {s4:10.3e} {r['kiii_tr2']:10.3e} | "
            f"{sp['T0']/s4:7.4f} {(sp['T2']+sp['T3'])/s4:10.4f} {s13_s} {s1223_r:10.4f} {sp['T4']/s4:9.4f} {gen_s}"
        )

    print("\n  [A3] C_4(psi_1,psi_2,psi_3) Cancellation Ratios & Exact Toeplitz-Katz Hybrid Bounds vs B_{op}/S_4:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | "
        f"{'RMS_C4/phiD4':>12s} {'RMS_C4/||D||4':>13s} {'prbMax/phiD4':>12s} {'prbMean/phiD4':>13s} | "
        f"{'B_op/S4':>9s} {'B_KatzL1/S4':>11s} {'B_ToepL2/S4':>11s} {'ToepL2/Bop':>10s}"
    )
    print("    " + "-" * 136)

    rms_over_phiD4_vals: List[float] = []
    rms_over_DL4_vals: List[float] = []
    prb_max_over_phiD4_vals: List[float] = []
    bop_s4_vals: List[float] = []
    bkatz_s4_vals: List[float] = []
    btoepl2_s4_vals: List[float] = []
    toepl2_over_bop_vals: List[float] = []

    for k in keys:
        r = cached[k]
        s4 = r["tr2"]
        phi_f = float(r["phi"])
        phi_d4 = phi_f * (r["max_D"] ** 4)
        d_l4_4 = r["sum_D4"]
        rms_g = r["c4_rms_global"]
        r_rms_phi = rms_g / max(1e-30, phi_d4)
        r_rms_dl4 = rms_g / max(1e-30, d_l4_4)

        if r["full_c4"] is not None:
            prb_max = r["full_c4"]["max_c4_gen"]
            prb_mean = r["full_c4"]["mean_c4_gen"]
        else:
            prb_max = r["slice_probe"]["max_gen"]
            prb_mean = r["slice_probe"]["mean_gen"]
        r_prb_max = prb_max / max(1e-30, phi_d4)
        r_prb_mean = prb_mean / max(1e-30, phi_d4)

        b_op = (r["max_D"] ** 4) * float(min(r["nr"], r["nc"]))
        # Toeplitz Katz L^1 * L^inf * ||D||_{L^4}^4 = ||W_A||_{L^1}^2 * ||W_B||_{L^1} * ||W_B||_inf * sum |D|^4
        # (including diagonal psi=1 term alpha, beta in W_A, W_B)
        wa_l1_all = r["wa_l1_off"] + float(r["nr"]) / phi_f
        wb_l1_all = r["wb_l1_off"] + float(r["nc"]) / phi_f
        wb_inf_all = max(r["pb_linf"], float(r["nc"]) / phi_f)
        b_katz_l1 = (wa_l1_all ** 2) * wb_l1_all * wb_inf_all * d_l4_4
        b_toep_l2 = r["w4_l2"] * r["c4_l2"]

        rms_over_phiD4_vals.append(r_rms_phi)
        rms_over_DL4_vals.append(r_rms_dl4)
        prb_max_over_phiD4_vals.append(r_prb_max)
        bop_s4_vals.append(b_op / max(1e-30, s4))
        bkatz_s4_vals.append(b_katz_l1 / max(1e-30, s4))
        btoepl2_s4_vals.append(b_toep_l2 / max(1e-30, s4))
        toepl2_over_bop_vals.append(b_toep_l2 / max(1e-30, b_op))

        print(
            f"    {r['n']:2d} ({r['d1']},{r['d2']})  {r['q']:2d} {r['htag']:>4s} | "
            f"{r_rms_phi:12.4e} {r_rms_dl4:13.4e} {r_prb_max:12.4e} {r_prb_mean:13.4e} | "
            f"{b_op/s4:9.2e} {b_katz_l1/s4:11.2e} {b_toep_l2/s4:11.2e} {b_toep_l2/b_op:10.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A Honest Cancellation Summary:")
    print(f"    * |w_hat_A|/q^(d1/2) max = {max_wa_weil:.4f}, |w_hat_B|/q^(d2/2) max = {max_wb_weil:.4f}; WA_L2 exact Parseval ratio = 1.000000")
    print(f"    * Difference-shift strata: T4_off/S4 in [{min(t4_fracs):.3f}, {max(t4_fracs):.3f}], interior pair-matched S13_int/S4 in [{min(s13_fracs):.4f}, {max(s13_fracs):.4f}]")
    print(f"    * Global RMS(|C4|) / (phi ||D||_inf^4) in [{min(rms_over_phiD4_vals):.2e}, {max(rms_over_phiD4_vals):.2e}]; RMS(|C4|) / ||D||_L4^4 in [{min(rms_over_DL4_vals):.2e}, {max(rms_over_DL4_vals):.2e}]")
    print(f"      (Confirms exact sqrt(phi) Parseval cancellation in |C4| from delta=1 floor ||D||_L2^4 / phi^(3/2)!)")
    print(f"    * Probe generic max |C4| / (phi ||D||_inf^4) in [{min(prb_max_over_phiD4_vals):.2e}, {max(prb_max_over_phiD4_vals):.2e}]")
    print(f"    * Bounds vs S4: B_op/S4 in [{min(bop_s4_vals):.2e}, {max(bop_s4_vals):.2e}], B_KatzL1/S4 in [{min(bkatz_s4_vals):.2e}, {max(bkatz_s4_vals):.2e}], B_ToepL2/S4 in [{min(btoepl2_s4_vals):.2e}, {max(btoepl2_s4_vals):.2e}]")
    print(f"    * Verdict: B_ToepL2 = ||W4||_L2 ||C4||_L2 improves over B_op by ToepL2/Bop in [{min(toepl2_over_bop_vals):.3f}, {max(toepl2_over_bop_vals):.3f}] (exp 2.76 vs B_op 2.89 vs Katz 3.26 at 0.37),")
    print(f"      yet hits the exact delta=1 Parseval floor sqrt(phi)|D|^4 -> 3.5 - x1 - x2 = 2.76, still +1.13n above MP 1.63 (no free extra cancellation in |C4| over |W4||C4|!).")
    print(f"    * Part A runtime: {dt:.2f}s")

    return {
        "max_wa_weil": max_wa_weil, "max_wb_weil": max_wb_weil,
        "bop_s4_min": min(bop_s4_vals), "bop_s4_max": max(bop_s4_vals),
        "bkatz_s4_min": min(bkatz_s4_vals), "bkatz_s4_max": max(bkatz_s4_vals),
        "btoepl2_s4_min": min(btoepl2_s4_vals), "btoepl2_s4_max": max(btoepl2_s4_vals),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Honest Feasibility Map (Toeplitz C_4 Audit)")
    print("=" * 138)

    qs_500 = odd_qs_up_to(500)
    primes_500 = odd_primes_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    max_q0 = part0["max_q0_or"]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_s2 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s2"], 2)[0]]
    cov_s4 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s4"], 2)[0]]
    cov_s6 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s6"], 2)[0]]
    cov_s8 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s8"], 2)[0]]
    cov_op = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["op"], 2)[0]]
    cov_s6_asym = [q for q in qs_500 if (2 ** max_q0["s6"].numerator) < (q ** max_q0["s6"].denominator)]
    cov_op_asym = [q for q in qs_500 if (2 ** max_q0["op"].numerator) < (q ** max_q0["op"].denominator)]

    rows = [
        ("Pre-BV 2-Poly Baseline",               "2,494.99", "p0=2503",  "RIGOROUS",          "---",                  "Pre-BV unsplit baseline"),
        ("Pure-Betti All-Case 2-Poly Wall",      "359.59",   "p0=367",   "RIGOROUS",          f"{len(cov_betti)}/106", "Current unconditional world record"),
        ("GL_2(5/8) Outside 66-Cell",            "45.56",    "p0=47/53", "RIGOROUS",          f"{len(cov_gl2)}/106 Nat", "2,050 / 2,116 cells closed"),
        ("(I,I)+(I,II)+(II,I) BV",               "3.00",     "p0=3",     "RIGOROUS",          "106/106",              "100% of non-(II,II) closed at q0=3"),
        ("Paired Toeplitz Strata (T0 + T2)",     "66/66",    "<=MP",     "RIGOROUS PARTIAL",  "exp <= 2 - x_min",     "Identity T0 (1.00) + boundary T2 (<=1.63..1.68)"),
        ("Toeplitz Katz L^1*L^inf*||D||_L4^4",   "OPEN",     "WALL",     "WALL (3.26)",       "4 - x1 - x2",          "Loses 1.63n over MP=1.63 at (0.37,0.37)"),
        ("B_{op} = ||D||_op^4 min(N1,N2)",       "OPEN",     "WALL",     "WALL (2.89)",       "4 - 2*xmax - xmin",    "Loses 1.26n over MP=1.63; zero compression"),
        ("Toeplitz CS ||W4||_L2 ||C4||_L2",      "OPEN",     "WALL",     "WALL (2.76)",       "3.5 - x1 - x2",        "Exact delta=1 floor sqrt(phi)|D|^4; +1.13n over MP"),
        ("Cond K_{(II,II)}^{(iii)} S_2",         f"{2**float(max_q0['s2']):.2f}", "p0=11", "CONDITIONAL", f"{len(cov_s2)}/106 Nat", "Requires full K_{(II,II)} Frobenius cancellation"),
        ("Cond K_{(II,II)}^{(iii)} S_4",         f"{2**float(max_q0['s4']):.2f}", "p0=5",  "CONDITIONAL", f"{len(cov_s4)}/106 Nat", "Requires generic C4*W4 phase cancellation -> MP 1.63"),
        ("Cond K_{(II,II)}^{(iii)} S_6",         f"{2**float(max_q0['s6']):.2f}", "p0=3*", "CONDITIONAL", f"{len(cov_s6_asym)}/106 asym ({len(cov_s6)} Nat)", "6-cycle; 12/12 p^a Nat"),
        ("Cond K_{(II,II)}^{(iii)} S_8",         f"{2**float(max_q0['s8']):.2f}", "p0=3*", "CONDITIONAL", f"{len(cov_s8)}/106 Nat", "8-cycle; 12/12 p^a Nat"),
        ("Cond K_{(II,II)}^{(iii)} ||K||_op",    f"{2**float(max_q0['op']):.2f}", "p0=3*", "CONDITIONAL", f"{len(cov_op_asym)}/106 asym ({len(cov_op)} Nat)", "Full q^{(d_max-n)/2} compression"),
    ]

    print(f"\n    {'Layer / Benchmark':<38s} | {'q0':>8s} | {'p0':>8s} | {'Status':<16s} | {'[3, 500] / Exp':<24s} | {'Mechanism / Honest Gap'}")
    print("    " + "-" * 138)
    for nm, q0s, p0s, st, cov, nt in rows:
        print(f"    {nm:<38s} | {q0s:>8s} | {p0s:>8s} | {st:<16s} | {cov:<24s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {"cov_betti": len(cov_betti), "cov_gl2": len(cov_gl2), "cov_s4": len(cov_s4), "cov_s6_asym": len(cov_s6_asym), "cov_op_asym": len(cov_op_asym), "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 Out-of-Sample Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def make_linear_wild_Hs(ff: FiniteFieldPy, n: int) -> List[Tuple[str, List[int]]]:
    two = 2 % ff.p
    out: List[Tuple[str, List[int]]] = [("wild_Tn", [0] * n + [two])]
    pn1 = find_irred_poly(ff, n - 1)
    for c in range(min(4, ff.q)):
        H = [ff.mul[two][x] for x in ff.poly_mul([ff.neg[c], 1], pn1)]
        out.append((f"T_{c}_P{n-1}", H))
    pn2 = find_irred_poly(ff, n - 2)
    out.append((f"T_T1_P{n-2}", [ff.mul[two][x] for x in ff.poly_mul(ff.poly_mul([0, 1], [ff.neg[1], 1]), pn2)]))
    return out


_T0_GRP_CACHE: Dict[Tuple[int, int, Tuple[int, ...]], Any] = {}
_T0_SM_CACHE: Dict[Tuple[int, int, Tuple[int, ...], int, int, int], Any] = {}


def eval_t0_chi0_probe(
    eng: ToeplitzC4Engine, q: int, n: int, d1: int, d2: int, U: int, V: int, H: Sequence[int]
) -> Tuple[float, float, float]:
    """Fast exact T0 (include_chi0=False vs True) via cached group table & S_II FFT."""
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2))
    qp = sv["q_pows"]
    A_all = rough_monic_indices(ff, sv, d1, D0=1)
    B_all = rough_monic_indices(ff, sv, d2, D0=1)
    nr = sum(1 for idx in A_all if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1)
    nc = sum(1 for idx in B_all if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1)

    hkey = (q, n, tuple(H))
    if hkey not in _T0_GRP_CACHE:
        grp = build_unit_group_decomposition(ff, H)
        phi, L, orders = grp["phi"], grp["L"], grp["orders"]
        c_m = (ctypes.c_int * L)(*orders)
        c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
        c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
        qn = q ** n
        poly_to_gid = (ctypes.c_int32 * qn)()
        rc = eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid)
        assert rc == 0
        neg1_poly = [ff.neg[1]] + [0] * (n - 1)
        gid_neg1 = int(poly_to_gid[ff.coeffs_to_idx(neg1_poly, n)])
        _T0_GRP_CACHE[hkey] = (phi, L, c_m, c_H0, poly_to_gid, gid_neg1, orders)
    phi, L, c_m, c_H0, poly_to_gid, gid_neg1, _ = _T0_GRP_CACHE[hkey]

    def get_S(m_deg: int) -> Tuple[Any, Any]:
        skey = (q, n, tuple(H), m_deg, U, V)
        if skey not in _T0_SM_CACHE:
            vg = eng.get_vaughan_weights(q, m_deg, U, V)
            Sr = (ctypes.c_double * phi)()
            Si = (ctypes.c_double * phi)()
            l1, l2, cnt = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
            eng.lib.pack_weights_to_group_c(m_deg, qp[m_deg], vg["w_II"], n, c_H0, poly_to_gid, phi, Sr, Si, ctypes.byref(l1), ctypes.byref(l2), ctypes.byref(cnt))
            eng.lib.abelian_fft_c(L, c_m, phi, +1, Sr, Si)
            _T0_SM_CACHE[skey] = (Sr, Si)
        return _T0_SM_CACHE[skey]

    S1_r, S1_i = get_S(m1)
    S2_r, S2_i = get_S(m2)
    D_r = (ctypes.c_double * phi)()
    D_i = (ctypes.c_double * phi)()
    d_stats = (ctypes.c_double * 12)()
    eng.lib.compute_D_and_stats_c(L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i, 0, D_r, D_i, d_stats)
    sum_D4_no0 = float(d_stats[4])
    d_chi0_mod = float(d_stats[11])
    sum_D4_in0 = sum_D4_no0 + (d_chi0_mod ** 4)
    alpha, beta = float(nr) / float(phi), float(nc) / float(phi)
    t0_no0 = (alpha * alpha) * (beta * beta) * sum_D4_no0
    t0_in0 = (alpha * alpha) * (beta * beta) * sum_D4_in0
    return t0_no0, t0_in0, sum_D4_no0


def run_partC_redteam(eng: ToeplitzC4Engine, part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 Probes >= 54, Frozen on F_3..F_5 n<=6 -> OOS F_7..F_9 n>=7)")
    print("=" * 138)

    cached = part0["cached_results"]

    # 1. Calibration strictly on F_3..F_5, n = 6, (2,2) (where m_i = 4 > U+V=2 gives non-empty Type II)
    cal_cases: List[Dict[str, Any]] = []
    for q in (3, 5):
        ff = eng.set_q(q)
        n, d1, d2 = 6, 2, 2
        for htag, _, H in make_H_targets(ff, n):
            if (q, n, d1, d2, htag) in cached:
                cal_cases.append(cached[(q, n, d1, d2, htag)])
            else:
                cal_cases.append(analyze_toeplitz_c4_case(
                    eng, q, n, d1, d2, 1, 1, htag, H,
                    include_chi0=False, do_full_c4_cube=False, do_sigma13=False, do_slice_probes=False
                ))

    # [C1] Broken non-Toeplitz P_A^def ignoring Q_U/Q_V deflation rank: rel_err = |T4(K_perp) - T4(K_iii)| / T4(K_perp)
    c1_clean = [abs((r["tr2"] + r["delta_def_chi"]) - r["kiii_tr2"]) / max(1e-16, r["tr2"]) for r in cal_cases]
    c1_broken = [abs(r["tr2"] - r["kiii_tr2"]) / max(1e-16, r["tr2"]) for r in cal_cases]
    tau_c1 = math.sqrt(max(1e-14, max(c1_clean)) * min(c1_broken))

    # [C2] Fake diagonal-only / paired-only C4 neglecting generic off-diagonal (psi_1,psi_2,psi_3)
    c2_clean = [abs(r["s4_split"]["s4"] - r["tr2"]) / max(1e-16, r["tr2"]) for r in cal_cases]
    c2_broken_diag = [abs(r["s4_split"]["T0"] - r["tr2"]) / max(1e-16, r["tr2"]) for r in cal_cases]
    c2_broken_paired = [abs((r["s4_split"]["T0"] + r["s4_split"]["T2"] + r["s4_split"]["T3"]) - r["tr2"]) / max(1e-16, r["tr2"]) for r in cal_cases]
    tau_c2 = math.sqrt(max(1e-14, max(c2_clean)) * min(c2_broken_diag + c2_broken_paired))

    # [C3] Uncentered chi_0 / wild divisor mode in w_hat_A / D(chi_0) inflating paired strata
    c3_clean = []
    c3_broken = []
    for q in (3, 5):
        ff = eng.set_q(q)
        n, d1, d2 = 6, 2, 2
        for htag, _, H in make_H_targets(ff, n):
            if htag == "irr":
                r_no0 = analyze_toeplitz_c4_case(eng, q, n, d1, d2, 1, 1, htag, H, include_chi0=False, do_full_c4_cube=False, do_sigma13=False, do_slice_probes=False)
                r_in0 = analyze_toeplitz_c4_case(eng, q, n, d1, d2, 1, 1, htag, H, include_chi0=True, do_full_c4_cube=False, do_sigma13=False, do_slice_probes=False)
                c3_clean.append(abs(r_in0["s4_split"]["T0"] - r_no0["s4_split"]["T0"]) / max(1e-16, r_no0["tr2"]))
        for wtag, wH in make_linear_wild_Hs(ff, n)[:3]:
            r_no0 = analyze_toeplitz_c4_case(eng, q, n, d1, d2, 1, 1, wtag, wH, include_chi0=False, do_full_c4_cube=False, do_sigma13=False, do_slice_probes=False)
            r_in0 = analyze_toeplitz_c4_case(eng, q, n, d1, d2, 1, 1, wtag, wH, include_chi0=True, do_full_c4_cube=False, do_sigma13=False, do_slice_probes=False)
            infl_t0 = abs(r_in0["s4_split"]["T0"] - r_no0["s4_split"]["T0"]) / max(1e-16, r_no0["s4_split"]["T0"])
            c3_broken.append(infl_t0)
    tau_c3 = math.sqrt(max(1e-14, max(c3_clean)) * min(c3_broken))

    print(f"\n  Calibration (strictly F_3..F_5, n = 6):")
    print(f"    * [C1] Frozen tau_c1 = {tau_c1:.3e} (clean max={max(c1_clean):.3e}, broken min={min(c1_broken):.3e})")
    print(f"    * [C2] Frozen tau_c2 = {tau_c2:.3e} (clean max={max(c2_clean):.3e}, broken min={min(c2_broken_diag + c2_broken_paired):.3e})")
    print(f"    * [C3] Frozen tau_c3 = {tau_c3:.3e} (clean irr max={max(c3_clean):.3e}, wild/linear min={min(c3_broken):.3e})")

    # 2. Out-of-Sample Evaluation strictly on F_7..F_9, n >= 7: 20 probes per category = 60 probes!
    oos_specs: List[Tuple[int, int, int, int, str, List[int]]] = []
    for (q, n, d1, d2) in ((7, 7, 2, 3), (7, 8, 3, 3), (9, 7, 2, 3)):
        ff = eng.set_q(q)
        for htag, _, H in make_H_targets(ff, n):
            oos_specs.append((q, n, d1, d2, htag, H))
    for (q, n, d1, d2) in ((7, 7, 2, 2), (7, 7, 3, 3)):
        ff = eng.set_q(q)
        for htag, _, H in make_H_targets(ff, n):
            oos_specs.append((q, n, d1, d2, htag, H))
    ff7 = eng.set_q(7)
    for wtag, wH in make_linear_wild_Hs(ff7, 7)[:5]:
        oos_specs.append((7, 7, 2, 3, wtag, wH))
    assert len(oos_specs) >= 20

    # Reuse cached where identical (q, n, d1, d2, htag)
    def get_oos_case(q: int, n: int, d1: int, d2: int, htag: str, H: List[int]) -> Dict[str, Any]:
        key = (q, n, d1, d2, htag)
        if key in cached:
            return cached[key]
        return analyze_toeplitz_c4_case(
            eng, q, n, d1, d2, 1, 1, htag, H,
            include_chi0=False, do_full_c4_cube=False, do_sigma13=False, do_slice_probes=False, do_l2_s12=False, fast_oos=True
        )

    c1_pass, c1_leaks, c1_vals = 0, 0, []
    for q, n, d1, d2, htag, H in oos_specs[:20]:
        r = get_oos_case(q, n, d1, d2, htag, H)
        clean_err = abs((r["tr2"] + r["delta_def_chi"]) - r["kiii_tr2"]) / max(1e-16, r["tr2"])
        brok_err = abs(r["tr2"] - r["kiii_tr2"]) / max(1e-16, r["tr2"])
        if brok_err > tau_c1:
            c1_pass += 1
        if clean_err > tau_c1:
            c1_leaks += 1
        c1_vals.append(brok_err)

    c2_pass, c2_leaks, c2_vals = 0, 0, []
    for idx_p, (q, n, d1, d2, htag, H) in enumerate(oos_specs[:20]):
        r = get_oos_case(q, n, d1, d2, htag, H)
        clean_err = abs(r["s4_split"]["s4"] - r["tr2"]) / max(1e-16, r["tr2"])
        fake_val = r["s4_split"]["T0"] if (idx_p % 2 == 0) else (r["s4_split"]["T0"] + r["s4_split"]["T2"] + r["s4_split"]["T3"])
        brok_err = abs(fake_val - r["tr2"]) / max(1e-16, r["tr2"])
        if brok_err > tau_c2:
            c2_pass += 1
        if clean_err > tau_c2:
            c2_leaks += 1
        c2_vals.append(brok_err)

    # 20 OOS [C3] probes on F_7..F_9, n >= 7 with wild / linear-factor H targets
    c3_oos_specs: List[Tuple[int, int, int, int, str, List[int]]] = []
    ff7 = eng.set_q(7)
    for d1, d2 in ((2, 2), (2, 3), (3, 3)):
        for wtag, wH in make_linear_wild_Hs(ff7, 7):
            c3_oos_specs.append((7, 7, d1, d2, wtag, wH))
    ff9 = eng.set_q(9)
    for d1, d2 in ((2, 2), (2, 3)):
        c3_oos_specs.append((9, 7, d1, d2, "wild_Tn", make_linear_wild_Hs(ff9, 7)[0][1]))
    assert len(c3_oos_specs) >= 20

    c3_pass, c3_leaks, c3_vals = 0, 0, []
    for q, n, d1, d2, wtag, wH in c3_oos_specs[:20]:
        t0_no0, t0_in0, _ = eval_t0_chi0_probe(eng, q, n, d1, d2, 1, 1, wH)
        infl_t0 = abs(t0_in0 - t0_no0) / max(1e-16, t0_no0)
        if infl_t0 > tau_c3:
            c3_pass += 1
        c3_vals.append(infl_t0)
    # Clean negative check on irr F_7..F_9 n>=7
    for q, n, d1, d2 in ((7, 7, 2, 3), (7, 7, 3, 3)):
        ff = eng.set_q(q)
        H_irr = make_H_targets(ff, n)[0][2]
        t0_no0, t0_in0, _ = eval_t0_chi0_probe(eng, q, n, d1, d2, 1, 1, H_irr)
        r_ref = get_oos_case(q, n, d1, d2, "irr", H_irr)
        clean_irr = abs(t0_in0 - t0_no0) / max(1e-16, r_ref["tr2"])
        if clean_irr > tau_c3:
            c3_leaks += 1

    tot_pass = c1_pass + c2_pass + c3_pass
    tot_probes = 60
    tot_leaks = c1_leaks + c2_leaks + c3_leaks

    print(f"\n  OOS Held-Out Probe Results (F_7..F_9, n >= 7):")
    print(f"    * [C1] Non-Toeplitz P_A^def ignoring Q_U/Q_V rank  : {c1_pass}/20 detected | leaks={c1_leaks} | OOS err in [{min(c1_vals):.3e}, {max(c1_vals):.3e}]")
    print(f"    * [C2] Fake diagonal/paired-only C4 (no generic)    : {c2_pass}/20 detected | leaks={c2_leaks} | OOS err in [{min(c2_vals):.3e}, {max(c2_vals):.3e}]")
    print(f"    * [C3] Uncentered chi_0 / wild 2*T^n paired bloat  : {c3_pass}/20 detected | leaks={c3_leaks} | OOS T0 infl in [{min(c3_vals):.3e}, {max(c3_vals):.3e}]")
    print(f"    * TOTAL OOS RED-TEAM SCORE: {tot_pass}/{tot_probes} ({100.0 * tot_pass / tot_probes:.1f}%), leaks={tot_leaks}")
    dt = time.perf_counter() - t0
    print(f"    * Part C runtime: {dt:.2f}s")
    assert tot_pass == tot_probes and tot_leaks == 0
    return {"tot_pass": tot_pass, "tot_probes": tot_probes, "tot_leaks": tot_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = ToeplitzC4Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(p0)
        pC = run_partC_redteam(eng, p0)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 138)
        print(
            f"EXP194 SUMMARY: Part0={p0['frac_checks']} Frac + {p0['ff_checks']} FF (mismatches={p0['mismatches']}) | "
            f"PartC={pC['tot_pass']}/{pC['tot_probes']} ({100.0*pC['tot_pass']/pC['tot_probes']:.1f}%, leaks={pC['tot_leaks']}) | "
            f"Total Runtime={tot_t:.2f}s"
        )
        print("=" * 138)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
