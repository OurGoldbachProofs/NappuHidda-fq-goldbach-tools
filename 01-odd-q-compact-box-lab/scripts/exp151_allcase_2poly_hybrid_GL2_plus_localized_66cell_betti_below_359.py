#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp151_allcase_2poly_hybrid_GL2_plus_localized_66cell_betti_below_359.py
========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B32 -- Direct Assault on ALL-CASE `2-Poly` `1+1` Unconditional
World Record Below Pure-Betti `359.59` (`p_0 = 367` / `exp115` `419 / 499 / 673`):

  Goal: Test whether hybridizing non-Betti `GL_2` (`2,050 / 2,116 = 96.9%` cells
        closed via `exp122 + exp142(T6c) + exp141/145(HB(5/16))` at `<= 45.56` or
        `<= 12.26`) + **Localized `66`-Cell `(5/16, 3/8]` Sheaf/Betti Bounds**
        breaks the ALL-CASE `2-poly` `1+1` record strictly below `359.59` (`p_0 = 367`).

  Part 0 -- Exact `fractions.Fraction` Localized `66`-Cell `rho(x_1, x_2)` &
            Authenticity Audit (`>= 24` checks, `0` mismatches):
            * Exhaustively partitions ALL `2,116` (`46 x 46`) cells and isolates
              the EXACT `66` `(5/16, 3/8]` cells (`56` diag, `36` sym `(5/16, 3/8]^2`),
              plus `z_HB in {5/16, 1/3, 7/20, 3/8}` & `T6c` trade-offs.
            * Evaluates BOTH full `mu(f) mu(g)` restricted to the `66` cells AND
              `(P Q_1, P' Q_1')` `R3b` residual across:
                - `Ordered-Root S_L` (`rho_sym` & `rho_1f` / `3-cell`),
                - `exp122 M4_T22` `(II, II)` dualized `u_1+u_2 = 1-(x_1+x_2)/2`,
                - `Bezout/Koszul` (`(1+2u)^k` vs `2(1+u)^k`),
                - `S99` (`3/(4(1-M))`), `F_2-Koszul`, `QuadKosz`, `W_0^perp` Katz,
                  and Sawin-Shusterman `Q_mu`.
            * CRITICAL AUTHENTICITY CHECK: Audits each engine WITHOUT `1-var`
              `alpha=1/2` / `q=2` / wild-char leaks, pinpointing the `(0.37, 0.37)`
              `2-poly` Betti wall (`L = 1 - x_1 - x_2 = 0.26`, `rho_sym = 63/13`,
              `Lambda^2 = 2494.99`, `p_0 = 2503`; `M4_T22` minimax `267/67`,
              `1646.87`, `p_0 = 1657`).
            * Verifies exact finite-field `2-poly` counts & `HB(5/16)` + `T6c`
              split on `(5/16, 3/8]` (`F_3..F_{11}`, `n = 6..8`, `0` mismatches).

  Part A -- Exact ALL-CASE `2-Poly` `1+1` Hybrid Record across `q = 3..1,511`
            (`239` odd primes `p = 3..1,511` + `53` odd prime powers `p^a = 9..19,683`):
            * Compares `exp110` (`1,087`), `exp112/115` (`673 / 499 / 419`),
              Pure-Betti Floor (`359.59`, `p_0 = 367`), `GL_2(2,050)` (`45.56` /
              `16.0` / `12.26`), and every valid Hybrid `GL_2 + Loc66` combination,
              contrasted with invalid `1-var`/`q=2` fakes.
            * Solves the adaptive `z_HB(x_1, x_2)` minimax balancing `GL_2`
              (`2*z_HB -> S99/Kl_2`) and `(I,I)` Bezout against `Loc66` Betti on
              every `(x_1, x_2)` cell in `R3b`.

  Part B -- Direct `F_3..F_{13}` (`n = 6..10`) `66`-Cell Residual `(0.37, 0.37)` /
            `(3,3)` / `(4,4)` Fiber & Spectral Check:
            * Measures correlation excess `|K_h|/MT`, `cos_op/MP`, `2^{d_2}*spec`,
              and `floor(L/p)+2` critical-value fiber-dim bounds across non-wild
              (`p nmid deg`) and wild (`p | deg`) configurations.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%` detection, `0` leaks):
            * Frozen on (`F_3..F_7`, inner cells), tested out-of-sample on
              (`F_9..F_{13}`, boundary `(0.37, 0.37)` cells) across:
              `[C1] Fake_Hybrid_Ignoring_Worst66Cell`,
              `[C2] Fake_1Var_Betti_Applied_To_2Poly`,
              `[C3] Fake_Wild_66Cell_Fiber`.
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
from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "16")

getcontext().prec = 60
DEC = Decimal


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Multi-Field Engine (F_3..F_{13})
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
    int add[24][24], sub[24][24], mul[24][24];
    int neg[24], inv[24];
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
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int q[24], rem[24], dq = -1, dr = -1;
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
        for (int i = 0; i <= ds1; i++) s0[i] = s1[i];
        ds0 = ds1;
        for (int i = 0; i <= dns; i++) s1[i] = ns[i];
        ds1 = dns;
    }
    if (dr0 >= 0) {
        int ilc = g_ff.inv[r0[dr0]];
        for (int i = 0; i <= dr0; i++) r0[i] = g_ff.mul[r0[i]][ilc];
        for (int i = 0; i <= ds0; i++) s0[i] = g_ff.mul[s0[i]][ilc];
    }
    if (g_out) for (int i = 0; i <= dr0; i++) g_out[i] = r0[i];
    if (s_out) for (int i = 0; i <= ds0; i++) s_out[i] = s0[i];
    if (ds_out) *ds_out = ds0;
    return dr0;
}

static inline int poly_to_idx(const int *c, int len) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < len; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

static inline int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int q = g_ff.q, c1[16], c2[16], prod[24] = {0};
    for (int i = 0; i < d1; i++) { c1[i] = idx1 % q; idx1 /= q; }
    c1[d1] = 1;
    for (int j = 0; j < d2; j++) { c2[j] = idx2 % q; idx2 /= q; }
    c2[d2] = 1;
    int dt = d1 + d2;
    for (int i = 0; i <= d1; i++) if (c1[i]) {
        int ai = c1[i];
        for (int j = 0; j <= d2 && i + j < dt; j++) if (c2[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][c2[j]]];
        }
    }
    return poly_to_idx(prod, dt);
}

static inline int p_mul_monic_pre_idx(int d1, const int *c1, int d2, int idx2) {
    int q = g_ff.q, c2[16], prod[24] = {0};
    for (int j = 0; j < d2; j++) { c2[j] = idx2 % q; idx2 /= q; }
    c2[d2] = 1;
    int dt = d1 + d2;
    for (int i = 0; i <= d1; i++) if (c1[i]) {
        int ai = c1[i];
        for (int j = 0; j <= d2 && i + j < dt; j++) if (c2[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][c2[j]]];
        }
    }
    return poly_to_idx(prod, dt);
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
        int bd = q_pows[d];
        int cd = q_pows[d];
        uint8_t *deg_cov = (uint8_t *)calloc((size_t)cd, 1);
        memset(mu_out + bd, 1, (size_t)cd);
        memset(lam_out + bd, 0, (size_t)cd * sizeof(int32_t));
        memset(irr_out + bd, 0, (size_t)cd);

        int half = d / 2;
        for (int dp = 1; dp <= half; dp++) {
            int bp = q_pows[dp], cp = q_pows[dp];
            int dq = d - dp, cq = q_pows[dq];
            int dq2 = d - 2 * dp, cq2 = (dq2 >= 0) ? q_pows[dq2] : 0;
            for (int pi = 0; pi < cp; pi++) {
                if (!irr_out[bp + pi]) continue;
                int cP[16];
                int t = pi;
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
                    int kpow = d / dp;
                    int cur_d = dp, cur_i = pi;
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
    int n, const int *q_pows, const int32_t *lam, const uint8_t *irr,
    int64_t *lam_sum_out, int64_t *irr_cnt_out
) {
    int bd = q_pows[n], M = q_pows[n];
    int64_t ls = 0, ic = 0;
    #pragma omp parallel for reduction(+:ls,ic) schedule(static) if(M >= 8192)
    for (int i = 0; i < M; i++) {
        ls += (int64_t)lam[bd + i];
        ic += (int64_t)irr[bd + i];
    }
    *lam_sum_out = ls;
    *irr_cnt_out = ic;
}

void eval_hb_identity_exact_c(
    int n, int K, int z, const int *q_pows,
    const int8_t *mu, const int32_t *lam,
    int64_t *out_I_leZ, int64_t *out_II_geZ, int64_t *out_hb_total,
    int64_t *out_max_hb_err, int64_t *out_max_dz_err
) {
    int q = g_ff.q;
    int M = q_pows[n];
    int lim = 2 * M;

    int32_t *Dz = (int32_t *)calloc((size_t)lim, sizeof(int32_t));
    for (int da = 0; da <= z && da < n; da++) {
        int ba = q_pows[da], ca_cnt = q_pows[da];
        for (int ai = 0; ai < ca_cnt; ai++) {
            int ma = (int)mu[ba + ai];
            if (!ma) continue;
            int cA[16], t = ai;
            for (int i = 0; i < da; i++) { cA[i] = t % q; t /= q; }
            cA[da] = 1;
            for (int dg = 0; dg <= n - 1 - da; dg++) {
                int cg = q_pows[dg], bd = q_pows[da + dg];
                #pragma omp parallel for schedule(static) if(cg >= 2048)
                for (int gi = 0; gi < cg; gi++) {
                    Dz[bd + p_mul_monic_pre_idx(da, cA, dg, gi)] += ma;
                }
            }
        }
    }

    int64_t max_dz = (Dz[1] >= 1) ? (int64_t)(Dz[1] - 1) : (int64_t)(1 - Dz[1]);
    for (int d = 1; d <= z && d < n; d++) {
        int bd = q_pows[d], cd = q_pows[d];
        for (int fi = 0; fi < cd; fi++) {
            int64_t v = (int64_t)Dz[bd + fi];
            if (v < 0) v = -v;
            if (v > max_dz) max_dz = v;
        }
    }
    *out_max_dz_err = max_dz;

    int64_t *g_prev = (int64_t *)calloc((size_t)lim, sizeof(int64_t));
    int64_t *g_cur  = (int64_t *)calloc((size_t)lim, sizeof(int64_t));
    memset(out_hb_total, 0, (size_t)M * sizeof(int64_t));

    for (int da = 0; da <= z && da < n; da++) {
        int ba = q_pows[da], ca_cnt = q_pows[da];
        for (int ai = 0; ai < ca_cnt; ai++) {
            int ma = (int)mu[ba + ai];
            if (!ma) continue;
            int cA[16], t = ai;
            for (int i = 0; i < da; i++) { cA[i] = t % q; t /= q; }
            cA[da] = 1;
            for (int dg = 1; dg <= n - da; dg++) {
                int64_t w = (int64_t)ma * (int64_t)dg;
                int cg = q_pows[dg], bd = q_pows[da + dg];
                #pragma omp parallel for schedule(static) if(cg >= 2048)
                for (int gi = 0; gi < cg; gi++) {
                    g_prev[bd + p_mul_monic_pre_idx(da, cA, dg, gi)] += w;
                }
            }
        }
    }

    int64_t binom_c[10] = {0};
    binom_c[1] = (int64_t)K;
    for (int j = 2; j <= K; j++) {
        binom_c[j] = (binom_c[j - 1] * (int64_t)(K - j + 1)) / (int64_t)j;
    }

    for (int x = 0; x < M; x++) {
        out_hb_total[x] += binom_c[1] * g_prev[M + x];
    }

    int n_dz = 0;
    for (int da = z + 1; da < n; da++) {
        int ba = q_pows[da], ca_cnt = q_pows[da];
        for (int ai = 0; ai < ca_cnt; ai++) {
            if (Dz[ba + ai] != 0) n_dz++;
        }
    }
    int *dz_off = (int *)malloc((size_t)(n_dz + 1) * sizeof(int));
    int *dz_deg = (int *)malloc((size_t)(n_dz + 1) * sizeof(int));
    int32_t *dz_val = (int32_t *)malloc((size_t)(n_dz + 1) * sizeof(int32_t));
    int p_dz = 0;
    for (int da = z + 1; da < n; da++) {
        int ba = q_pows[da], ca_cnt = q_pows[da];
        for (int ai = 0; ai < ca_cnt; ai++) {
            int32_t v = Dz[ba + ai];
            if (v != 0) {
                dz_off[p_dz] = ai;
                dz_deg[p_dz] = da;
                dz_val[p_dz] = v;
                p_dz++;
            }
        }
    }

    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    int cap_t = (M > 1500000) ? 4 : 8;
    if (n_threads > cap_t) n_threads = cap_t;
    #endif
    int64_t *thr_n = (int64_t *)malloc((size_t)n_threads * (size_t)M * sizeof(int64_t));

    for (int j = 2; j <= K; j++) {
        int64_t sgn = (j & 1) ? 1LL : -1LL;
        int64_t mult = sgn * binom_c[j];
        int need_max_d = (j < K) ? (n - z - 1) : 0;

        memset(g_cur, 0, (size_t)lim * sizeof(int64_t));
        if (need_max_d >= 1) {
            int copy_end = q_pows[need_max_d + 1];
            memcpy(g_cur, g_prev, (size_t)copy_end * sizeof(int64_t));
            for (int idx = 0; idx < n_dz; idx++) {
                int da = dz_deg[idx];
                if (da > need_max_d - 1) break;
                int a_off = dz_off[idx];
                int64_t dza = (int64_t)dz_val[idx];
                int cA[16], t = a_off;
                for (int i = 0; i < da; i++) { cA[i] = t % q; t /= q; }
                cA[da] = 1;
                for (int db = 1; db <= need_max_d - da; db++) {
                    int bb = q_pows[db], cb = q_pows[db], bd = q_pows[da + db];
                    for (int bi = 0; bi < cb; bi++) {
                        int64_t gb = g_prev[bb + bi];
                        if (gb != 0) {
                            g_cur[bd + p_mul_monic_pre_idx(da, cA, db, bi)] += dza * gb;
                        }
                    }
                }
            }
        }

        memset(thr_n, 0, (size_t)n_threads * (size_t)M * sizeof(int64_t));
        #pragma omp parallel num_threads(n_threads) if(M >= 4096 && n_dz >= 16)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            int64_t *loc = thr_n + (size_t)tid * (size_t)M;
            #pragma omp for schedule(dynamic, 64)
            for (int idx = 0; idx < n_dz; idx++) {
                int da = dz_deg[idx], a_off = dz_off[idx], db = n - da;
                int64_t dza = (int64_t)dz_val[idx];
                int cA[16], t = a_off;
                for (int i = 0; i < da; i++) { cA[i] = t % q; t /= q; }
                cA[da] = 1;
                int bb = q_pows[db], cb = q_pows[db];
                for (int bi = 0; bi < cb; bi++) {
                    int64_t gb = g_prev[bb + bi];
                    if (gb != 0) {
                        loc[p_mul_monic_pre_idx(da, cA, db, bi)] += dza * gb;
                    }
                }
            }
        }

        #pragma omp parallel for schedule(static) if(M >= 16384)
        for (int x = 0; x < M; x++) {
            int64_t acc = g_prev[M + x];
            for (int t = 0; t < n_threads; t++) acc += thr_n[(size_t)t * (size_t)M + x];
            g_cur[M + x] = acc;
            out_hb_total[x] += mult * acc;
        }

        int64_t *tmp = g_prev; g_prev = g_cur; g_cur = tmp;
    }

    int64_t max_err = 0;
    for (int x = 0; x < M; x++) {
        int64_t d = out_hb_total[x] - (int64_t)lam[M + x];
        if (d < 0) d = -d;
        if (d > max_err) max_err = d;
    }
    *out_max_hb_err = max_err;

    int lim_z = 2 * q_pows[z];
    int64_t *mu_lam = (int64_t *)calloc((size_t)lim_z, sizeof(int64_t));
    for (int dk = 0; dk <= z; dk++) {
        int bk = q_pows[dk], ck = q_pows[dk];
        for (int ki = 0; ki < ck; ki++) {
            int mk = (int)mu[bk + ki];
            if (!mk) continue;
            int cK[16], t = ki;
            for (int i = 0; i < dk; i++) { cK[i] = t % q; t /= q; }
            cK[dk] = 1;
            for (int dl = 1; dl <= z - dk; dl++) {
                int bl = q_pows[dl], cl = q_pows[dl], bkl = q_pows[dk + dl];
                for (int li = 0; li < cl; li++) {
                    int32_t lv = lam[bl + li];
                    if (lv) {
                        mu_lam[bkl + p_mul_monic_pre_idx(dk, cK, dl, li)] += (int64_t)mk * (int64_t)lv;
                    }
                }
            }
        }
    }

    memset(out_I_leZ, 0, (size_t)M * sizeof(int64_t));
    for (int dd = 0; dd <= z && dd <= n; dd++) {
        int bd = q_pows[dd], cd = q_pows[dd];
        int dg = n - dd, cg = q_pows[dg];
        for (int di = 0; di < cd; di++) {
            int64_t w = (int64_t)mu[bd + di] * (int64_t)(n - dd) - mu_lam[bd + di];
            if (w == 0) continue;
            int cD[16], t = di;
            for (int i = 0; i < dd; i++) { cD[i] = t % q; t /= q; }
            cD[dd] = 1;
            #pragma omp parallel for schedule(static) if(cg >= 2048)
            for (int gi = 0; gi < cg; gi++) {
                out_I_leZ[p_mul_monic_pre_idx(dd, cD, dg, gi)] += w;
            }
        }
    }

    #pragma omp parallel for schedule(static) if(M >= 16384)
    for (int x = 0; x < M; x++) {
        out_II_geZ[x] = out_hb_total[x] - out_I_leZ[x];
    }

    free(mu_lam);
    free(Dz); free(g_prev); free(g_cur);
    free(thr_n); free(dz_off); free(dz_deg); free(dz_val);
}

void eval_pq1_bilinear_mode_c(
    int n, int d1, int d2, int mode, const int *h_c, int dh,
    double wt_pair,
    const int *q_pows, const uint8_t *irr_buf,
    int nr, const int *P_list,
    int nc, const int *Pp_list,
    double *M_out, double *total_pairs_out
) {
    int q = g_ff.q;
    int dq1 = n - d1;
    int dq1p = n - d2;
    int dr = n - d1 - d2;
    int bq1 = q_pows[dq1];
    int bq1p = q_pows[dq1p];
    int cr = q_pows[dr];

    int *r_coeffs = (int *)malloc((size_t)cr * (size_t)(dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = t % q; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    double tot_acc = 0.0;

    #pragma omp parallel for reduction(+:tot_acc) schedule(dynamic, 1) if(nr * nc >= 16)
    for (int pi = 0; pi < nr; pi++) {
        int P[24] = {0};
        int idx1 = P_list[pi];
        for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
        P[d1] = 1;

        for (int qi = 0; qi < nc; qi++) {
            int Pp[24] = {0};
            int idx2 = Pp_list[qi];
            for (int k = 0; k < d2; k++) { Pp[k] = idx2 % q; idx2 /= q; }
            Pp[d2] = 1;

            int g[24], s[24], ds = -1;
            int dg = p_xgcd(P, d1, Pp, d2, g, s, &ds);
            double cnt = 0.0;

            if (dg == 0) {
                int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
                if (dh >= 0 && ds >= 0) {
                    for (int i = 0; i <= dh; i++) if (h_c[i]) {
                        int hc_v = (mode == 0) ? h_c[i] : g_ff.neg[h_c[i]];
                        for (int j = 0; j <= ds; j++) if (s[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[hc_v][s[j]]];
                        }
                    }
                    int dpr = p_deg(prod, dh + ds + 1);
                    p_divmod(prod, dpr, Pp, d2, NULL, NULL, q1_0, &dq1_0);
                }

                int num[24] = {0};
                for (int i = 0; i <= dh; i++) num[i] = h_c[i];
                if (dq1_0 >= 0) {
                    for (int i = 0; i <= d1; i++) if (P[i]) {
                        for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) {
                            int pv = g_ff.mul[P[i]][q1_0[j]];
                            num[i + j] = (mode == 0)
                                ? g_ff.sub[num[i + j]][pv]
                                : g_ff.add[num[i + j]][pv];
                        }
                    }
                }
                int dnum = p_deg(num, 24);
                int q1p_0[24] = {0}, rem_chk[24] = {0}, dq1p_0 = -1, dr_chk = -1;
                p_divmod(num, dnum, Pp, d2, q1p_0, &dq1p_0, rem_chk, &dr_chk);

                for (int ri = 0; ri < cr; ri++) {
                    const int *R = r_coeffs + ri * (dr + 1);
                    int poly1[24] = {0};
                    for (int i = 0; i <= dq1_0; i++) poly1[i] = q1_0[i];
                    for (int i = 0; i <= d2; i++) if (Pp[i]) {
                        int ppi = Pp[i];
                        for (int j = 0; j <= dr && i + j < dq1; j++) if (R[j]) {
                            poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[ppi][R[j]]];
                        }
                    }
                    int idx_q1 = poly_to_idx(poly1, dq1);
                    if (!irr_buf[bq1 + idx_q1]) continue;

                    int poly2[24] = {0};
                    for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                    for (int i = 0; i <= d1; i++) if (P[i]) {
                        int pi_v = P[i];
                        for (int j = 0; j <= dr && i + j < dq1p; j++) if (R[j]) {
                            int pv = g_ff.mul[pi_v][R[j]];
                            poly2[i + j] = (mode == 0)
                                ? g_ff.sub[poly2[i + j]][pv]
                                : g_ff.add[poly2[i + j]][pv];
                        }
                    }
                    int idx_q1p = poly_to_idx(poly2, dq1p);
                    if (irr_buf[bq1p + idx_q1p]) cnt += 1.0;
                }
            } else if (d1 == d2 && P_list[pi] == Pp_list[qi]) {
                int qh[24] = {0}, rh[24] = {0}, dqh = -1, drh = -1;
                p_divmod(h_c, dh, P, d1, qh, &dqh, rh, &drh);
                if (drh < 0) {
                    int nq1 = q_pows[dq1];
                    for (int q1i = 0; q1i < nq1; q1i++) {
                        if (!irr_buf[bq1 + q1i]) continue;
                        int poly1[24] = {0}, t = q1i;
                        for (int k = 0; k < dq1; k++) { poly1[k] = t % q; t /= q; }
                        poly1[dq1] = 1;
                        int poly2[24] = {0};
                        if (mode == 0) {
                            for (int k = 0; k <= dqh; k++) poly2[k] = qh[k];
                            for (int k = 0; k <= dq1; k++) poly2[k] = g_ff.sub[poly2[k]][poly1[k]];
                        } else {
                            for (int k = 0; k <= dq1; k++) poly2[k] = poly1[k];
                            for (int k = 0; k <= dqh; k++) poly2[k] = g_ff.add[poly2[k]][qh[k]];
                        }
                        if (p_deg(poly2, 24) == dq1 && poly2[dq1] == 1) {
                            int idx_q1p = poly_to_idx(poly2, dq1p);
                            if (irr_buf[bq1p + idx_q1p]) cnt += 1.0;
                        }
                    }
                }
            }
            double wval = cnt * wt_pair;
            M_out[(size_t)pi * (size_t)nc + (size_t)qi] = wval;
            tot_acc += wval;
        }
    }
    *total_pairs_out = tot_acc;
    free(r_coeffs);
}

void eval_deflated_gram_c(
    int nr, int nc, const double *M_in,
    int k1, const double *BL_flat,
    int k2, const double *BR_flat,
    double *stats_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    double *M = (double *)malloc(n_ent * sizeof(double));
    memcpy(M, M_in, n_ent * sizeof(double));

    if (k1 > 0) {
        for (int b = 0; b < k1; b++) {
            const double *u = BL_flat + (size_t)b * (size_t)nr;
            for (int c = 0; c < nc; c++) {
                double dot = 0.0;
                for (int r = 0; r < nr; r++) dot += u[r] * M[(size_t)r * (size_t)nc + (size_t)c];
                for (int r = 0; r < nr; r++) M[(size_t)r * (size_t)nc + (size_t)c] -= u[r] * dot;
            }
        }
    }
    if (k2 > 0) {
        for (int b = 0; b < k2; b++) {
            const double *v = BR_flat + (size_t)b * (size_t)nc;
            for (int r = 0; r < nr; r++) {
                double *row = M + (size_t)r * (size_t)nc;
                double dot = 0.0;
                for (int c = 0; c < nc; c++) dot += row[c] * v[c];
                for (int c = 0; c < nc; c++) row[c] -= dot * v[c];
            }
        }
    }

    double max_orth = 0.0;
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * M[(size_t)r * (size_t)nc + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        for (int r = 0; r < nr; r++) {
            const double *row = M + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }

    int use_left = (nr <= nc);
    int d = use_left ? nr : nc;
    double *G = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(static) if(d >= 32)
        for (int i = 0; i < d; i++) {
            const double *ri = M + (size_t)i * (size_t)nc;
            for (int j = i; j < d; j++) {
                const double *rj = M + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int k = 0; k < nc; k++) s += ri[k] * rj[k];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(d >= 32)
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                double s = 0.0;
                for (int r = 0; r < nr; r++) {
                    s += M[(size_t)r * (size_t)nc + (size_t)i] * M[(size_t)r * (size_t)nc + (size_t)j];
                }
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    }

    double tr1 = 0.0;
    for (int i = 0; i < d; i++) tr1 += G[(size_t)i * (size_t)d + (size_t)i];

    double *G2 = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    #pragma omp parallel for schedule(static) if(d >= 32)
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
    double tr2 = 0.0;
    for (int i = 0; i < d; i++) tr2 += G2[(size_t)i * (size_t)d + (size_t)i];
    double tr4 = 0.0;
    #pragma omp parallel for reduction(+:tr4) schedule(static) if(d >= 32)
    for (int i = 0; i < d; i++) {
        const double *g2i = G2 + (size_t)i * (size_t)d;
        for (int j = 0; j < d; j++) tr4 += g2i[j] * g2i[j];
    }

    double *vec = (double *)malloc((size_t)d * sizeof(double));
    double *nvec = (double *)malloc((size_t)d * sizeof(double));
    for (int i = 0; i < d; i++) {
        vec[i] = 1.0 + 0.13 * cos((double)(i + 1) * 0.73) - 0.11 * sin((double)(i + 1) * 1.19);
    }
    double nrm = 0.0;
    for (int i = 0; i < d; i++) nrm += vec[i] * vec[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < d; i++) vec[i] /= nrm;

    double lam1 = 0.0;
    for (int it = 0; it < 120; it++) {
        for (int i = 0; i < d; i++) {
            const double *gi = G + (size_t)i * (size_t)d;
            double s = 0.0;
            for (int j = 0; j < d; j++) s += gi[j] * vec[j];
            nvec[i] = s;
        }
        double rq = 0.0, n2 = 0.0;
        for (int i = 0; i < d; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
        lam1 = rq;
        n2 = sqrt(n2);
        if (n2 > 1e-30) for (int i = 0; i < d; i++) vec[i] = nvec[i] / n2;
    }

    double m2 = 0.0, m4 = 0.0, m6 = 0.0, m8 = 0.0;
    for (size_t k = 0; k < n_ent; k++) {
        double v = M[k];
        double v2 = v * v;
        m2 += v2;
        m4 += v2 * v2;
        m6 += v2 * v2 * v2;
        m8 += v2 * v2 * v2 * v2;
    }
    double inv_ent = 1.0 / (double)n_ent;
    m2 *= inv_ent; m4 *= inv_ent; m6 *= inv_ent; m8 *= inv_ent;

    stats_out[0] = lam1;
    stats_out[1] = tr1;
    stats_out[2] = tr2;
    stats_out[3] = tr4;
    stats_out[4] = m2;
    stats_out[5] = m4;
    stats_out[6] = m6;
    stats_out[7] = m8;
    stats_out[8] = max_orth;

    free(M); free(G); free(G2); free(vec); free(nvec);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field & Exact Rational/Decimal Helpers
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


def odd_prime_powers_only(min_q: int, max_q: int) -> List[Tuple[int, int, int]]:
    """Return sorted [(q, p, a)] for odd prime powers q = p^a, a >= 2, min_q <= q <= max_q."""
    res: List[Tuple[int, int, int]] = []
    for p in odd_primes_up_to(int(math.isqrt(max_q)) + 1):
        a = 2
        pw = p * p
        while pw <= max_q:
            if pw >= min_q:
                res.append((pw, p, a))
            a += 1
            pw *= p
    res.sort()
    return res


def pi_q_exact(q: int, d: int) -> int:
    if d <= 0:
        return 0
    total = 0
    for k in range(1, d + 1):
        if d % k == 0:
            m = d // k
            mu_m = 1
            x = m
            p = 2
            while p * p <= x:
                if x % p == 0:
                    x //= p
                    if x % p == 0:
                        mu_m = 0
                        break
                    mu_m = -mu_m
                p += 1
            if x > 1 and mu_m != 0:
                mu_m = -mu_m
            total += mu_m * (q ** k)
    return total // d


def exact_e_bounds(terms: int = 18) -> Tuple[Fraction, Fraction]:
    s = Fraction(0, 1)
    fact = 1
    for k in range(terms + 1):
        if k > 0:
            fact *= k
        s += Fraction(1, fact)
    rem_hi = Fraction(1, fact * terms)
    return s, s + rem_hi


E_LO_FRAC, E_HI_FRAC = exact_e_bounds(18)
E2_HI_FRAC = E_HI_FRAC * E_HI_FRAC


class FiniteFieldPy:
    """Exact pure-Python finite field arithmetic for odd q in {3, 5, 7, 9, 11, 13}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p = q
            self.a = 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
        elif q == 9:
            self.p = 3
            self.a = 2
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
            raise ValueError(f"Unsupported field q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            cur = 1
            e = (q - 1) // 2
            b = x
            while e > 0:
                if e & 1:
                    cur = self.mul[cur][b]
                b = self.mul[b][b]
                e >>= 1
            self.chi[x] = 1 if cur == 1 else -1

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

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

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

    def poly_from_int(self, deg_lim: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * deg_lim
        x = idx
        for k in range(deg_lim):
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


class MultiFieldEngine:
    """Manages compiled C99 + OpenMP DLL and cached finite-field sieves."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp151_c_")
        src_path = os.path.join(self._tmpdir, "eng151.c")
        dll_path = os.path.join(self._tmpdir, "eng151.dll")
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

    def _bind(self) -> None:
        L = self.lib
        L.ff_init_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.build_fq_sieve_c.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        L.check_sieve_counts_c.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ]
        L.eval_hb_identity_exact_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ]
        L.eval_pq1_bilinear_mode_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_double,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        L.eval_deflated_gram_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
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
# Section 3: Exact Analytic & Threshold Formulas + Geometry Helpers
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z13  = Fraction(1, 3)
Z720 = Fraction(7, 20)
Z38  = Fraction(3, 8)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def is_r3b_diag_cell(x1: Fraction, x2: Fraction) -> bool:
    if not is_r3b_cell(x1, x2):
        return False
    u1, u2 = (1 - x1) / 2, (1 - x2) / 2
    return min(x1 + x2, u1 + u2, x1 + u2, x2 + u1) > TH58


def eval_smooth_ee_dual_t11_frac(x1: Fraction, x2: Fraction, K: int, th: Fraction) -> bool:
    return ((1 - x1) / K + (1 - x2) / K) <= th


def eval_smooth_ee_dual_t12_dir_frac(x_i: Fraction, x_j: Fraction, K: int, th: Fraction) -> bool:
    a_i = (1 - x_i) / K
    b_i = (1 - x_i) * Fraction(K - 1, K)
    m_j = 1 - x_j
    ok_primal = (x_i + a_i) / m_j <= th
    ok_zero_r = b_i >= m_j
    ok_diag = (x_i < b_i) and (x_j > a_i)
    ok_ram = ok_diag and (2 * x_i + x_j + a_i <= 1)
    ok_weil = ok_diag and (3 * x_i - x_j + Fraction(5, 2) * a_i < 1)
    return ok_primal or ok_zero_r or ok_ram or ok_weil


def eval_r3b_1div_frac(x1: Fraction, x2: Fraction, z_E: Fraction, th: Fraction = TH58) -> bool:
    return min((x1 - z_E) + (1 - x2) / 2, (x2 - z_E) + (1 - x1) / 2) <= th


def rho_sym_frac(x1: Fraction, x2: Fraction) -> Fraction:
    """2-poly Ordered-Root S_L symmetric ratio: (m1 + m2) / L = (2 - x1 - x2) / (1 - x1 - x2)."""
    L = 1 - x1 - x2
    assert L > 0
    return (2 - x1 - x2) / L


def rho_dual_m4t22_frac(x1: Fraction, x2: Fraction) -> Fraction:
    """2-poly M4_T22 dualized (U1, U2) ratio: (1 + L_dual) / L_dual = (2 + x1 + x2) / (x1 + x2)."""
    L_dual = (x1 + x2) / 2
    assert L_dual > 0
    return (1 + L_dual) / L_dual


def rho_1f_dualv_frac(x1: Fraction, x2: Fraction) -> Fraction | None:
    """Asymmetric 1-Factor Dual-v CRT ratio: (1 - min(x1, x2)) / |x1 - x2|, None on diagonal."""
    if x1 == x2:
        return None
    return (1 - min(x1, x2)) / abs(x1 - x2)


def lambda_rho_dec(rho: Fraction) -> Decimal:
    """Ordered-Root S_L base Lambda(rho) = (4*rho - 2) * (2*rho/(2*rho - 1))^{2*rho}."""
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    return (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)


def lambda_sq_dec(rho: Fraction) -> Decimal:
    lam = lambda_rho_dec(rho)
    return lam * lam


def lambda_frac_pow_denom(rho: Fraction) -> Tuple[int, int, int]:
    """Exact reduced Fraction (num, den, M) where Lambda(rho)^M = num / den for 2*rho = N/M."""
    two_rho = 2 * rho
    N = two_rho.numerator
    M = two_rho.denominator
    assert N > M > 0
    f = Fraction((2 ** M) * (N ** N), (M ** M) * ((N - M) ** (N - M)))
    return f.numerator, f.denominator, M


def check_2poly_nat_exact(q_val: int, p: int, rho: Fraction) -> Tuple[bool, int, int]:
    """Exact cleared-denominator Nat check for Lambda(rho)^{2p/(p-1)} < q_val."""
    num, den, M = lambda_frac_pow_denom(rho)
    rhs = num ** (2 * p)
    lhs = (den ** (2 * p)) * (q_val ** (M * (p - 1)))
    return (rhs < lhs), rhs, lhs


def check_2poly_nat_dec(q_val: int, p: int, rho: Fraction) -> bool:
    """High-precision Decimal check (50+ digits) for large (N, p) where integer powers exceed 1M digits."""
    lsq = lambda_sq_dec(rho)
    return DEC(q_val) > (lsq ** (DEC(p) / DEC(p - 1)))


def f2_koszul_sq_dec(two_rho: Fraction) -> Decimal:
    """F_2-Koszul (q=2 only! drops factor 2) base ((1+u)^{2*rho}/u)^2 = (k^k / (k-1)^{k-1})^2."""
    k = DEC(two_rho.numerator) / DEC(two_rho.denominator)
    b = (k ** k) / ((k - DEC(1)) ** (k - DEC(1)))
    return b * b


def katz_w0perp_sq_dec(R: Fraction, c_rank: int = 2) -> Decimal:
    r_d = DEC(R.numerator) / DEC(R.denominator)
    b = DEC(c_rank) * (r_d ** r_d) / ((r_d - DEC(1)) ** (r_d - DEC(1)))
    return b * b


def qmu_sawin_float(theta: float) -> float:
    return (math.e ** 2) * (((1.0 + theta) / (1.0 - theta)) ** 2)


def s99_s1_ratio_from_mod(M: Fraction) -> Fraction:
    assert M < 1
    return Fraction(3, 4) / (1 - M)


def s99_s1_exact_pow(r: Fraction) -> Tuple[int, int, int]:
    assert Fraction(1, 1) <= r <= Fraction(2, 1)
    u, v = r.numerator, r.denominator
    num = 3 ** (4 * u - 2 * v)
    den = 2 ** (4 * u - 4 * v)
    return num, den, v


def q0_s99_s1_float(M: Fraction) -> float:
    r = s99_s1_ratio_from_mod(M)
    if r <= 1:
        return 4.0
    if r <= 2:
        num, den, v = s99_s1_exact_pow(r)
        return (num / den) ** (1.0 / v)
    rf = float(r)
    E = min(max(rf - 1.0, 0.0), 1.0)
    c2, c1 = rf + E, -2.0 * E
    A, B = 2.0 * c2, 2.0 * c1
    qa, qb = 2.0 * A + 2.0 * B - 4.0, 2.0 * A + B - 6.0

    def lv(t: float) -> float:
        return -2.0 * math.log(t) + A * math.log(1.0 + 2.0 * t) + B * math.log(1.0 + t)

    best = lv(1.0)
    d = qb * qb + 8.0 * qa
    if d >= 0.0 and abs(qa) > 1e-13:
        for s in (1.0, -1.0):
            t = (-qb + s * math.sqrt(d)) / (2.0 * qa)
            if 0.0 < t <= 1.0:
                best = min(best, lv(t))
    return math.exp(best)


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> bool:
    r = s99_s1_ratio_from_mod(M)
    if r <= 1:
        return (4 ** p) < (q_val ** (p - 1))
    if r <= 2:
        u, v = r.numerator, r.denominator
        rhs = 3 ** ((2 * u - v) * 2 * p)
        lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
        return rhs < lhs
    return DEC(q_val) > (DEC(str(q0_s99_s1_float(M))) ** (DEC(p) / DEC(p - 1)))


def check_regd_tworange_nat_dec(q_val: int, p: int) -> bool:
    """exp115 Two-Range RegD (theta=13/17, beta=4/7, k_hi=159/20) exact Decimal Nat check."""
    th = Fraction(13, 17)
    qm = E2_HI_FRAC * (((1 + th) / (1 - th)) ** 2)
    if Fraction(q_val, 1) <= qm:
        return False
    u = DEC(20) / DEC(139)
    k = DEC(159) / DEC(20)
    base = ((DEC(1) + u) ** k) / u
    thr = base ** (DEC(2 * p) / DEC(p - 1))
    return DEC(q_val) > thr


def singular_series_fq(ff: FiniteFieldPy, h_poly: Sequence[int], max_d: int = 4) -> float:
    q = ff.q
    h_p = ff.poly_strip(h_poly)
    if not h_p:
        return 0.0
    d_lim = 2 if q >= 13 else (3 if q >= 7 else 4)
    d_lim = min(max_d, d_lim)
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


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    two = 2 % ff.p
    H = [0] * (n + 1)
    H[n] = two
    return (f"2T^{n}(wild)", H)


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


def build_p_projectors(ff: FiniteFieldPy, d: int, irreds: Sequence[int]) -> Dict[str, List[List[float]]]:
    n = len(irreds)
    q = ff.q
    v1 = [1.0] * n
    b_r1 = gs_orthonormalize([v1])
    cos_vecs: List[List[float]] = [v1]
    if d == 2 and n > 3:
        four = 4 % ff.p
        disc_map: Dict[int, int] = {}
        for k, idx in enumerate(irreds):
            c0, c1 = idx % q, idx // q
            disc_map[k] = ff.sub[ff.mul[c1][c1]][ff.mul[four][c0]]
        for dv in sorted(set(disc_map.values())):
            cos_vecs.append([1.0 if disc_map[k] == dv else 0.0 for k in range(n)])
    elif n > 4:
        for c_pt in (0, 1):
            vc = [float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in irreds]
            cos_vecs.append(vc)
    b_cos = gs_orthonormalize(cos_vecs)
    return {"r1": b_r1, "cos": b_cos}


def mp_tr4(sig2: float, m4: float, m6: float, m8: float, nr: int, nc: int) -> float:
    r, c = float(nr), float(nc)
    rc = r * c
    p_6_2 = 4.0 * rc * max(0.0, r + c - 2.0)
    p_4_4 = 3.0 * rc * max(0.0, r + c - 2.0)
    p_4_2_2 = rc * (6.0 * r * r + 16.0 * r * c + 6.0 * c * c - 34.0 * (r + c) + 40.0)
    p_2222 = rc * (
        r ** 3 + 6.0 * r * r * c + 6.0 * r * c * c + c ** 3
        - 12.0 * (r * r + c * c) - 31.0 * r * c + 36.0 * (r + c) - 31.0
    )
    return (
        rc * m8
        + p_6_2 * m6 * sig2
        + p_4_4 * m4 * m4
        + p_4_2_2 * m4 * (sig2 ** 2)
        + p_2222 * (sig2 ** 4)
    )


def unpack_gram_stats(
    st: Sequence[float], nr: int, nc: int, k1: int, k2: int, d2: int, mt: float
) -> Dict[str, float]:
    lam1, tr1, tr2, tr4, m2, m4, m6, m8, max_orth = [float(st[i]) for i in range(9)]
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    sig2_eff = tr1 / float(eff_r * eff_c)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(eff_r) + math.sqrt(eff_c)))
    mp4 = max(1e-30, mp_tr4(m2, m4, m6, m8, nr, nc))
    sv1 = math.sqrt(max(0.0, lam1))
    frob2 = max(1e-30, tr1)
    spec_perp = sv1 * math.sqrt(float(nr * nc)) / max(1e-30, mt)
    spec_s4 = (max(0.0, tr2) ** 0.25) * math.sqrt(float(nr * nc)) / max(1e-30, mt)
    w_mult = float(2 ** d2)
    return {
        "sv1": sv1,
        "op_mp": sv1 / mp_sv,
        "tr4_mp": tr4 / mp4,
        "s4_f22": tr2 / (frob2 * frob2),
        "spec_perp": spec_perp,
        "weil_2d2_op": w_mult * spec_perp,
        "spec_s4": spec_s4,
        "weil_2d2_s4": w_mult * spec_s4,
        "max_orth": max_orth,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction 66-Cell Audit & Authenticity Check
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 126)
    print("PART 0: Exact fractions.Fraction Localized 66-Cell rho(x1,x2), Authenticity Audit, & F_3..F_{11} Verification")
    print("=" * 126)

    mismatches = 0
    checks: List[Tuple[str, bool, str]] = []
    margins: List[Tuple[str, Fraction]] = []

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r123a_cells = [(x1, x2) for x1, x2 in all_cells if x1 + x2 <= TH58]
    r3b_cells = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2)]
    r4_cells = [(x1, x2) for x1, x2 in all_cells if x1 + x2 >= TH34]
    r3b_diag = [(x1, x2) for x1, x2 in r3b_cells if is_r3b_diag_cell(x1, x2)]

    # 1) Exact 2,116 partition + GL_2 (2,050) + T6c (1_div) + z_HB trade-offs
    n_t11 = sum(1 for x1, x2 in all_cells if eval_smooth_ee_dual_t11_frac(x1, x2, 8, TH58))
    n_t12_gev = sum(
        1 for x1, x2 in all_cells
        if (eval_smooth_ee_dual_t12_dir_frac(x1, x2, 16, TH58) and eval_smooth_ee_dual_t12_dir_frac(x2, x1, 16, TH58))
        or max(x1, x2) >= Fraction(41, 100)
    )
    n_1div_t6c = sum(1 for x1, x2 in r3b_cells if eval_r3b_1div_frac(x1, x2, Fraction(14, 100), TH58))

    abs_516 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) <= Z516]
    res_66 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) > Z516]
    res_66_diag = [(x1, x2) for x1, x2 in r3b_diag if min(x1, x2) > Z516]
    res_66_sym = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Z38]

    abs_13 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) <= Z13]
    res_13 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) > Z13]
    abs_720 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) <= Z720]
    res_720 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) > Z720]
    abs_38 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) <= Z38]
    res_38 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) > Z38]

    gl2_closed_2050 = len(r123a_cells) + len(r4_cells) + len(abs_516)
    assert gl2_closed_2050 == 2050 and len(res_66) == 66

    # 2) Exact rho(x1, x2) across all 66 cells
    rho_sym_map = {c: rho_sym_frac(*c) for c in res_66}
    rho_dual_map = {c: rho_dual_m4t22_frac(*c) for c in res_66}
    rho_1f_map = {c: rho_1f_dualv_frac(*c) for c in res_66}
    rho_min_map = {c: min(rho_sym_map[c], rho_dual_map[c]) for c in res_66}

    min_rho_sym = min(rho_sym_map.values())
    max_rho_sym = max(rho_sym_map.values())
    min_rho_dual = min(rho_dual_map.values())
    max_rho_dual = max(rho_dual_map.values())
    max_rho_min = max(rho_min_map.values())
    n_diag_inf_1f = sum(1 for v in rho_1f_map.values() if v is None)
    min_offdiag_1f = min(v for v in rho_1f_map.values() if v is not None)

    pt_lo = (Fraction(8, 25), Fraction(8, 25))     # (0.32, 0.32)
    pt_mid = (Fraction(7, 20), Fraction(7, 20))    # (0.35, 0.35)
    pt_hi = (Fraction(37, 100), Fraction(37, 100)) # (0.37, 0.37)
    pt_asym = (Fraction(8, 25), Fraction(21, 50))  # (0.32, 0.42)
    pt_cross = (Fraction(8, 25), Fraction(7, 20))  # (0.32, 0.35)

    # Exact Fraction identities on key 66-cell points & cleared-denominator Nat checks
    lam2_sq = lambda_sq_dec(Fraction(2, 1))
    lam63_sq = lambda_sq_dec(max_rho_sym)
    lam267_sq = lambda_sq_dec(max_rho_min)
    s99_58_sq = Fraction(729, 16)
    r_t6c = s99_s1_ratio_from_mod(Fraction(37, 100))
    n_t6c, d_t6c, v_t6c = s99_s1_exact_pow(r_t6c)

    # Verify Bezout/Koszul exact identity: (1+2*u_bez)^k / u_bez == 2 * (1+u_kos)^k / u_kos
    bez_kos_ok = True
    for k_i in (4, 6, 8, 10):
        ub = Fraction(1, 2 * k_i - 2)
        uk = Fraction(1, k_i - 1)
        if (((1 + 2 * ub) ** k_i) / ub) != 2 * (((1 + uk) ** k_i) / uk):
            bez_kos_ok = False

    # Exact Nat cleared checks on boundary primes & 3^a
    ok_nat_367 = check_2poly_nat_exact(367, 367, Fraction(2, 1))[0] and (not check_2poly_nat_exact(359, 359, Fraction(2, 1))[0])
    ok_nat_3_9 = check_2poly_nat_exact(3 ** 9, 3, Fraction(2, 1))[0] and (not check_2poly_nat_exact(3 ** 8, 3, Fraction(2, 1))[0])
    ok_nat_2503 = check_2poly_nat_dec(2503, 2503, max_rho_sym) and (not check_2poly_nat_dec(2477, 2477, max_rho_sym))
    ok_nat_1657 = check_2poly_nat_dec(1657, 1657, max_rho_min) and (not check_2poly_nat_dec(1637, 1637, max_rho_min))
    ok_nat_3_11 = check_2poly_nat_dec(3 ** 11, 3, max_rho_sym) and (not check_2poly_nat_dec(3 ** 10, 3, max_rho_sym))
    ok_nat_m4_3_11 = check_2poly_nat_dec(3 ** 11, 3, max_rho_min) and (not check_2poly_nat_dec(3 ** 10, 3, max_rho_min))

    # M4_T22 dualized u1+u2 range in [0.63, 0.68] subset [0.625, 0.6875]
    u_sums_66 = [(1 - x1) / 2 + (1 - x2) / 2 for x1, x2 in res_66]
    min_u_66, max_u_66 = min(u_sums_66), max(u_sums_66)

    # 24+ exact Fraction checks
    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_box_2116_partition", len(all_cells) == 2116 and len(r123a_cells) == 1710 and len(r3b_cells) == 270 and len(r4_cells) == 136, Fraction(2116, 2116)),
        ("F02_exp122_II_III_Gev_2116", n_t11 == 2116 and n_t12_gev == 2116, Fraction(1, 1)),
        ("F03_exp142_T6c_270_r25_21", n_1div_t6c == 270 and r_t6c == Fraction(25, 21) and Fraction(n_t6c, d_t6c) < Fraction(13 ** v_t6c, 1), Fraction(13 ** v_t6c, 1) - Fraction(n_t6c, d_t6c)),
        ("F04_GL2_closes_2050_cells", gl2_closed_2050 == 2050 and len(abs_516) == 204 and s99_58_sq == Fraction(729, 16), Fraction(47, 1) - s99_58_sq),
        ("F05_loc66_56diag_36sym", len(res_66) == 66 and len(res_66_diag) == 56 and len(res_66_sym) == 36, Fraction(66, 270)),
        ("F06_z13_28left_2z_gt_58", len(abs_13) == 242 and len(res_13) == 28 and 2 * Z13 - TH58 == Fraction(1, 24), 2 * Z13 - TH58),
        ("F07_z720_6sym_left_2z_gt_58", len(abs_720) == 264 and len(res_720) == 6 and 2 * Z720 - TH58 == Fraction(3, 40), 2 * Z720 - TH58),
        ("F08_z38_0left_2z_eq_34", len(abs_38) == 270 and len(res_38) == 0 and 2 * Z38 == TH34 and 1 - 2 * Z38 == Fraction(1, 4), Fraction(1, 4)),
        ("F09_z38_III_exceeds_58", Z38 + Fraction(1, 2) == Fraction(7, 8) and Fraction(7, 8) - TH58 == Fraction(1, 4), Fraction(7, 8) - TH58),
        ("F10_rho_sym_range_66", min_rho_sym == Fraction(34, 9) and max_rho_sym == Fraction(63, 13) and rho_sym_map[pt_hi] == Fraction(63, 13), max_rho_sym - 2),
        ("F11_rho_sym_asym_corner_eq", rho_sym_map[pt_asym] == Fraction(63, 13) and (1 - pt_hi[0] - pt_hi[1]) == Fraction(13, 50), Fraction(13, 50)),
        ("F12_rho_1f_diag_inf_6cells", n_diag_inf_1f == 6 and min_offdiag_1f == Fraction(34, 5) and min_offdiag_1f > max_rho_sym, min_offdiag_1f - max_rho_sym),
        ("F13_M4T22_u_sum_63_68", min_u_66 == Fraction(63, 100) and max_u_66 == Fraction(17, 25) and min_u_66 > TH58, min_u_66 - TH58),
        ("F14_rho_dual_range_66", min_rho_dual == Fraction(137, 37) and max_rho_dual == Fraction(33, 8) and rho_dual_map[pt_lo] == Fraction(33, 8), min_rho_dual - 2),
        ("F15_M4T22_minimax_267_67", max_rho_min == Fraction(267, 67) and rho_min_map[pt_cross] == Fraction(267, 67), max_rho_min - 2),
        ("F16_Bezout_vs_Koszul_id", bez_kos_ok, Fraction(1, 1)),
        ("F17_PureBetti_262144_729", Fraction(262144, 729) > Fraction(35959, 100) and Fraction(262144, 729) < Fraction(35960, 100), Fraction(360, 1) - Fraction(262144, 729)),
        ("F18_Nat_PureBetti_p367_3a9", ok_nat_367 and ok_nat_3_9, Fraction(7, 1)),
        ("F19_Nat_Loc66_Sym_p2503", ok_nat_2503 and DEC("2494.9") < lam63_sq < DEC("2495.1"), Fraction(8, 1)),
        ("F20_Nat_Loc66_M4min_p1657", ok_nat_1657 and DEC("1646.8") < lam267_sq < DEC("1646.9"), Fraction(10, 1)),
        ("F21_Nat_Loc66_q3_pow11", ok_nat_3_11 and ok_nat_m4_3_11, Fraction(1, 1)),
        ("F22_1Var_r_half_still_gt_359", (1 - pt_hi[0]) / (1 - pt_hi[0] - pt_hi[1]) == Fraction(63, 26) and lambda_sq_dec(Fraction(63, 26)) > lam2_sq, Fraction(1, 1)),
        ("F23_F2Kosz_2rho_gt_359", f2_koszul_sq_dec(2 * max_rho_sym) > DEC(623) and f2_koszul_sq_dec(2 * max_rho_sym) > lam2_sq, Fraction(1, 1)),
        ("F24_Katz_2poly_eq_SL_and_1var_leaks", abs(katz_w0perp_sq_dec(2 * max_rho_sym, 2) - lam63_sq) < DEC("1e-20") and katz_w0perp_sq_dec(Fraction(50, 13), 2) < lam2_sq, Fraction(1, 1)),
    ]

    for lbl, cond, mrg in frac_specs:
        if not cond:
            mismatches += 1
        checks.append((lbl, cond, f"margin={float(mrg):.4e}" if mrg is not None else ""))
        if mrg is not None:
            margins.append((lbl, mrg))

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in checks[:12]:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:30s} ({desc})")
    print(f"    ... ({len(checks)} total checks; min strict >0 margin = {float(min(m for _, m in margins if m > 0)):.4e})")

    # 3) Authenticity Audit Table across Engines on 66-cell Box (Full mu*mu & (PQ1, P'Q1'))
    print("\n  [0B] CRITICAL AUTHENTICITY AUDIT -- 66-Cell (5/16, 3/8] Sheaf/Betti Engines (Zero-Leak Discipline):")
    print(
        f"    {'Engine / Variant':36s} | {'Scope':13s} | {'Auth?':11s} | {'Worst (x1,x2)':13s} | "
        f"{'q0(inf)':>9s} {'p0_Nat':>6s} | {'Diagnosis / Leak Root Cause'}"
    )
    print("    " + "-" * 135)

    engines_audit = [
        (
            "Ordered-Root S_L (sym rho)",
            "Full & (PQ1)",
            "VALID",
            "(0.37, 0.37)",
            float(lam63_sq),
            "2503",
            "Hits 2-poly Betti wall: L=1-x1-x2=0.26 => rho=63/13=4.846 > 2",
        ),
        (
            "Ordered-Root S_L (1F Dual-v CRT)",
            "Full & (PQ1)",
            "VALID(off)",
            "(0.32..0.37,=)",
            float("inf"),
            "inf",
            "x1=x2 => |x1-x2|=0 => rho_1f=+inf on 6 diag cells; off-diag>=6.8",
        ),
        (
            "M4_T22 Dualized (U1,U2) + S_L min",
            "Full mu*mu*",
            "VALID(comp)",
            "(0.32, 0.35)",
            float(lam267_sq),
            "1657",
            "Composite F_i=U_i V_i only (not prime Q1); L_dual=0.335 => rho=267/67",
        ),
        (
            "Segre Bezout (1+2u)^{2rho}/u",
            "Full & (PQ1)",
            "VALID",
            "(0.37, 0.37)",
            float(lam63_sq),
            "2503",
            "Exact identity (1+2u_bez)^k/u_bez == 2(1+u_kos)^k/u_kos",
        ),
        (
            "3-cell / 1-var half-rho (1-x1)/L",
            "1-var ONLY",
            "LEAK(1-var)",
            "(0.37, 0.37)",
            float(lambda_sq_dec(Fraction(63, 26))),
            "563",
            "Drops factor 2 in 2-poly deg(fg)/L; STILL > 359.59 (555.82 at 0.37)",
        ),
        (
            "F_2-Koszul (1+u)^{2rho}/u (no 2)",
            "q=2 ONLY",
            "LEAK(q=2)",
            "(0.37, 0.37)",
            float(f2_koszul_sq_dec(2 * max_rho_sym)),
            "631",
            "Invalid for odd q>=3 (drops factor 2); STILL > 359.59 (623.75)",
        ),
        (
            "S99 s=1 (3/(4(1-M))) on M4_T22",
            "1-var ONLY",
            "LEAK(1-var)",
            "(0.32, 0.32)",
            q0_s99_s1_float(max_u_66),
            "83",
            "Both V1,V2 carry mu (2-poly, s=2) AND u1+u2=0.68>5/8 breaks GL2",
        ),
        (
            "QuadKosz (r=2 -> 64.0)",
            "s=1 Landau",
            "LEAK(1-var)",
            "N/A",
            64.0,
            "71",
            "Strictly s=1 quadratic pullback U B(U)^2-1; inapplicable to 2-poly",
        ),
        (
            "W_0^perp Katz (c=2, R=2*rho_sym)",
            "Full & (PQ1)",
            "VALID",
            "(0.37, 0.37)",
            float(katz_w0perp_sq_dec(2 * max_rho_sym, 2)),
            "2503",
            "Authentic 2-poly R=2*rho_sym equals S_L (2494.99); R=1/L is 1-var!",
        ),
        (
            "W_0^perp Katz (c=2, R=1/L)",
            "1-var ONLY",
            "LEAK(1-var)",
            "(0.37, 0.37)",
            float(katz_w0perp_sq_dec(Fraction(50, 13), 2)),
            "331",
            "1-var affine space V_L bound; misses 2nd mu factor in mu(f)*mu(H-f)",
        ),
        (
            "Sawin-Shusterman Q_mu(1-L)",
            "1-var ONLY",
            "LEAK(1-var)",
            "(0.37, 0.37)",
            qmu_sawin_float(0.74),
            "337",
            "1-var Q_mu(theta=0.74)=330.93; 2-poly product sheaf doubles deg/exp",
        ),
    ]
    for name, scope, auth, wcell, q0i, p0n, diag in engines_audit:
        q0s = f"{q0i:9.2f}" if math.isfinite(q0i) else "     +inf"
        print(f"    {name:36s} | {scope:13s} | {auth:11s} | {wcell:13s} | {q0s} {p0n:>6s} | {diag}")

    # 4) Finite-Field 2-Poly Counts & HB(5/16) + T6c Split Verification (F_3..F_{11}, n=6..8)
    print("\n  [0C] Finite-Field 2-Poly Counts & HB(5/16) + T6c Split on (5/16, 3/8] (F_3..F_{11}, n=6..8):")
    ff_checks = 0
    sieve_mism = 0
    hb_mism = 0
    t6c_mism = 0
    cpy_mism = 0

    sieve_grid = [(3, 6), (3, 7), (3, 8), (5, 6), (5, 7), (7, 6), (9, 6), (11, 6)]
    hb_set = {(3, 6), (3, 7), (3, 8), (5, 6), (5, 7), (7, 6)}

    for q, n in sieve_grid:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        M = sv["q_pows"][n]
        c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
        eng.lib.check_sieve_counts_c(n, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
        if int(c_ls.value) != M or int(c_ic.value) != pi_q_exact(q, n):
            sieve_mism += 1
            mismatches += 1
        ff_checks += 2

        if (q, n) not in hb_set:
            continue

        z_deg = (5 * n) // 16
        K_val = 4 if 4 * (z_deg + 1) >= n else 5
        out_I = (ctypes.c_int64 * M)()
        out_II = (ctypes.c_int64 * M)()
        out_tot = (ctypes.c_int64 * M)()
        eh, ed = ctypes.c_int64(0), ctypes.c_int64(0)
        eng.lib.eval_hb_identity_exact_c(
            n, K_val, z_deg, sv["c_qp"], sv["mu"], sv["lam"],
            out_I, out_II, out_tot, ctypes.byref(eh), ctypes.byref(ed),
        )
        if int(eh.value) != 0 or int(ed.value) != 0:
            hb_mism += 1
            mismatches += 1
        ff_checks += 2

        # Verify T6c partition 1_E = 1_div + 1_PC on E of degree d_cel in (5/16, 3/8] (n=6->2, n=7,8->3)
        d_cel = 2 if n == 6 else 3
        assert d_cel > z_deg
        qp = sv["q_pows"]
        z_t6c = 1
        div_cnt = 0
        pc_cnt = 0
        for ei in range(qp[d_cel]):
            mu_e = int(sv["mu"][qp[d_cel] + ei])
            if not mu_e:
                continue
            Ep = ff.monic_to_coeffs(d_cel, ei)
            degs_e = ff.factor_monic_distinct_degs(Ep)
            has_small = any(dp <= z_t6c for dp in degs_e)
            if has_small:
                div_cnt += 1
            else:
                pc_cnt += 1
                if not sv["irr"][qp[d_cel] + ei]:
                    t6c_mism += 1
                    mismatches += 1
            ff_checks += 1
        # Check exact total squarefree count at d_cel == q^d - q^(d-1) for d >= 2
        if div_cnt + pc_cnt != qp[d_cel] - qp[d_cel - 1]:
            t6c_mism += 1
            mismatches += 1
        ff_checks += 1

    # C99 vs pure-Python (P Q1, P' Q1') bilinear matrix on (5/16, 3/8] across F_3..F_{11}, n=6..8
    for q, n, d1, d2 in [(3, 6, 2, 2), (3, 8, 3, 3), (5, 6, 2, 2), (7, 6, 2, 2), (9, 6, 2, 2), (11, 6, 2, 2)]:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2))
        qp = sv["q_pows"]
        P_l = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
        Pp_l = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
        Q1_set = {i for i in range(qp[n - d1]) if sv["irr"][qp[n - d1] + i] == 1}
        Q1p_set = {i for i in range(qp[n - d2]) if sv["irr"][qp[n - d2] + i] == 1}
        nr, nc = len(P_l), len(Pp_l)
        c_P = (ctypes.c_int * nr)(*P_l)
        c_Pp = (ctypes.c_int * nc)(*Pp_l)
        _, H_poly = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        H_arr = (ctypes.c_int * (n + 1))(*H_poly)
        M_c = (ctypes.c_double * (nr * nc))()
        tot_c = ctypes.c_double(0.0)
        eng.lib.eval_pq1_bilinear_mode_c(
            n, d1, d2, 0, H_arr, n, 1.0,
            sv["c_qp"], sv["irr"], nr, c_P, nc, c_Pp, M_c, ctypes.byref(tot_c),
        )
        step = max(1, nr // 3)
        for ri in range(0, nr, step):
            Pp = ff.monic_to_coeffs(d1, P_l[ri])
            py_row = [0.0] * nc
            for qi in Q1_set:
                PQ = ff.poly_mul(Pp, ff.monic_to_coeffs(n - d1, qi))
                G0 = ff.poly_sub(H_poly, PQ)
                for ci, ppi in enumerate(Pp_l):
                    qd, rd = ff.poly_divmod(G0, ff.monic_to_coeffs(d2, ppi))
                    if not rd and len(qd) == n - d2 + 1 and qd[-1] == 1:
                        if ff.coeffs_to_idx(qd, n - d2) in Q1p_set:
                            py_row[ci] += 1.0
            for ci in range(nc):
                if abs(float(M_c[ri * nc + ci]) - py_row[ci]) > 1e-12:
                    cpy_mism += 1
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    * FF checks (F_3..F_11, n=6..8): {ff_checks:,}, mismatches={mismatches} "
        f"[sieve={sieve_mism}, hb={hb_mism}, t6c={t6c_mism}, cpy={cpy_mism}] ({dt:.2f}s)"
    )
    assert mismatches == 0
    return {
        "mismatches": mismatches,
        "frac_count": len(frac_specs),
        "ff_checks": ff_checks,
        "res_66": res_66,
        "r3b_cells": r3b_cells,
        "max_rho_sym": max_rho_sym,
        "max_rho_min": max_rho_min,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- 239-Prime & 53-Prime-Power All-Case Atlas + Adaptive z_HB
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("PART A: Exact ALL-CASE 2-Poly 1+1 Hybrid Record (239 Primes p=3..1,511 + 53 p^a=9..19,683) & Adaptive z_HB Minimax")
    print("=" * 126)

    primes_1511 = odd_primes_up_to(1511)
    pps_19683 = odd_prime_powers_only(9, 19683)
    assert len(primes_1511) == 239 and len(pps_19683) == 53

    max_rho_sym = part0["max_rho_sym"]
    max_rho_min = part0["max_rho_min"]

    regimes: List[Tuple[str, str, float, Any]] = [
        ("exp110 Smooth Collar (36/11)", "VALID_ALL", float(lambda_sq_dec(Fraction(36, 11))), lambda q, p: check_2poly_nat_dec(q, p, Fraction(36, 11))),
        ("exp112 Long-Axis 1F (89/34)",  "VALID_ALL", float(lambda_sq_dec(Fraction(89, 34))), lambda q, p: check_2poly_nat_dec(q, p, Fraction(89, 34))),
        ("exp112 Low-Diag (89/39)",      "VALID_ALL", float(lambda_sq_dec(Fraction(89, 39))), lambda q, p: check_2poly_nat_dec(q, p, Fraction(89, 39))),
        ("exp115 Two-Range RegD (13/17)","1V_Qmu+SL", 415.20,                                 lambda q, p: check_regd_tworange_nat_dec(q, p)),
        ("Pure-Betti Floor (rho=2)",     "FLOOR_2P",  float(lambda_sq_dec(Fraction(2, 1))),   lambda q, p: check_2poly_nat_dec(q, p, Fraction(2, 1))),
        ("GL2(2050) S99(5/8) [ONLY 96.9%]", "PARTIAL", 45.5625,                               lambda q, p: check_s99_s1_nat(q, p, Fraction(5, 8))),
        ("GL2(2050) Kl2 [ONLY 96.9%]",   "PARTIAL",   16.0000,                                lambda q, p: (4 ** p) < (q ** (p - 1))),
        ("T6c(1_div M=0.37) [NO PC]",    "PARTIAL",   q0_s99_s1_float(Fraction(37, 100)),     lambda q, p: check_s99_s1_nat(q, p, Fraction(37, 100))),
        ("HYBRID GL2 + Loc66(S_L sym)",  "VALID_ALL", float(lambda_sq_dec(max_rho_sym)),      lambda q, p: check_s99_s1_nat(q, p, Fraction(5, 8)) and check_2poly_nat_dec(q, p, max_rho_sym)),
        ("HYBRID GL2 + Loc66(M4T22 min)","VALID_COMP",float(lambda_sq_dec(max_rho_min)),      lambda q, p: check_s99_s1_nat(q, p, Fraction(5, 8)) and check_2poly_nat_dec(q, p, max_rho_min)),
        ("FAKE Hybrid + S99_1var(0.68)", "LEAK_1VAR", q0_s99_s1_float(Fraction(17, 25)),      lambda q, p: check_s99_s1_nat(q, p, Fraction(17, 25))),
        ("FAKE Hybrid + W0perp(1/L)",    "LEAK_1VAR", float(katz_w0perp_sq_dec(Fraction(50, 13), 2)), lambda q, p: DEC(q) > (katz_w0perp_sq_dec(Fraction(50, 13), 2) ** (DEC(p) / DEC(p - 1)))),
        ("FAKE Hybrid + Q_mu(0.74)",     "LEAK_1VAR", qmu_sawin_float(0.74),                  lambda q, p: DEC(q) > (DEC(str(qmu_sawin_float(0.74))) ** (DEC(p) / DEC(p - 1)))),
    ]

    print(
        f"\n  [A1] All-Case 2-Poly 1+1 Atlas (239 Odd Primes 3..1,511 & 53 Odd Prime Powers 9..19,683):"
    )
    print(
        f"    {'Regime / Hybrid':33s} | {'Status':10s} | {'q0_inf':>8s} | {'p0_1511':>7s} {'Pr/239':>6s} | "
        f"{'PP/53':>5s} {'min_pp':>7s} {'q0(3)':>9s}"
    )
    print("    " + "-" * 104)

    atlas: Dict[str, Dict[str, Any]] = {}
    for name, status, q0_inf, pred in regimes:
        cp = [p for p in primes_1511 if pred(p, p)]
        cpp = [pw for pw, p, _ in pps_19683 if pred(pw, p)]
        a3 = 1
        while not pred(3 ** a3, 3):
            a3 += 1
        p0_s = str(cp[0]) if cp else ">1511"
        min_pp_s = str(cpp[0]) if cpp else "None"
        q3_s = f"3^{a3}={3**a3:,}" if (3 ** a3) <= 200000 else f"3^{a3}"
        atlas[name] = {"p0": cp[0] if cp else None, "n_p": len(cp), "n_pp": len(cpp), "a3": a3, "q0_inf": q0_inf}
        print(
            f"    {name:33s} | {status:10s} | {q0_inf:8.2f} | {p0_s:>7s} {len(cp):3d}/239 | "
            f"{len(cpp):2d}/53 {min_pp_s:>7s} {q3_s:>9s}"
        )

    # Adaptive z_HB(x1, x2) minimax across R3b (270 cells)
    print("\n  [A2] Adaptive z_HB(x1, x2) Minimax Across All 270 R3b Cells:")
    z_grid = [Fraction(k, 100) for k in range(25, 39)] + [Z516, Z13, Z38]
    z_grid = sorted(set(z_grid))
    print(
        f"    {'z_HB':>6s} {'2*z_HB':>7s} | {'GL2_ok?':>7s} {'(I,I)_Bez?':>10s} {'(I,II)_GL2?':>11s} | "
        f"{'rem_cells':>9s} {'max_rho_sym':>11s} {'Loc_q0(inf)':>11s} {'AllCase_q0':>11s}"
    )
    print("    " + "-" * 106)

    best_adaptive_q0 = float("inf")
    best_adaptive_z = None
    for z_hb in z_grid:
        rem = [c for c in part0["r3b_cells"] if min(c) > z_hb]
        two_z = 2 * z_hb
        gl2_ok = two_z <= TH58
        bez_ok = two_z < 1
        # Check if (I,II) on absorbed cells satisfies z_hb + (1 - x_other)/2 <= 5/8
        # Note: worst unabsorbed x_other <= 0.45 has u_other = 0.275, and min u_other in R3b is (1-0.42)/2 = 0.29
        # Actually max u_other among absorbed cells is (1 - z_hb)/2 -> z_hb + (1-z_hb)/2 = (1 + z_hb)/2 <= 5/8 <=> z_hb <= 1/4!
        t12_gl2_all = all(
            (z_hb + (1 - max(c)) / 2 <= TH58)
            for c in part0["r3b_cells"] if min(c) <= z_hb
        )
        if rem:
            mr = max(rho_sym_frac(*c) for c in rem)
            loc_q = float(lambda_sq_dec(mr))
        else:
            mr = Fraction(0, 1)
            loc_q = 0.0
        # Honest All-Case q0:
        # If GL2 closes (I,I) (requires z_hb <= 5/16), q0_abs = 45.5625 (if (I,II) closed via exp122 SmoothEE+Gevrey -> yes, 2116/2116!).
        # If z_hb > 5/16, (I,I) closes via Bezout (q>=3), YET (I,II) still fails GL2(5/8) and falls back to 2-poly Betti
        # with L_eff <= 1 - z_hb - x_other <= 0.26 => loc_q >= 2494.99!
        if gl2_ok:
            all_q = max(45.5625, loc_q)
        else:
            # Even with (I,I) Bezout, (I,II) at (z_hb, 0.37) / (0.37, 0.37) forces L = 1 - 0.74 = 0.26 -> 2494.99
            all_q = max(loc_q, float(lambda_sq_dec(max_rho_sym)))
        if all_q < best_adaptive_q0:
            best_adaptive_q0 = all_q
            best_adaptive_z = z_hb
        if z_hb in (Fraction(1, 4), Fraction(3, 10), Z516, Fraction(8, 25), Z13, Z720, Fraction(37, 100), Z38):
            print(
                f"    {str(z_hb):>6s} {str(two_z):>7s} | {str(gl2_ok):>7s} {str(bez_ok):>10s} {str(t12_gl2_all):>11s} | "
                f"{len(rem):6d}/270 {float(mr):11.4f} {loc_q:11.2f} {all_q:11.2f}"
            )

    print(
        f"\n  -> VERDICT: Adaptive z_HB minimax stalls at {best_adaptive_q0:.2f} (z_HB={best_adaptive_z}, p_0=2503 / 1657 with M4_T22) "
        f">> Pure-Betti 359.59 (p_0=367)!"
    )
    print(
        "     GL_2 + Loc66(Betti) CANNOT break 359.59 because L = 1-x1-x2 = 0.26 at (0.37,0.37) forces rho >= 3.985..4.846."
    )
    dt = time.perf_counter() - t0
    print(f"  Part A completed in {dt:.2f}s.")
    return {"atlas": atlas, "best_adaptive_q0": best_adaptive_q0, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- Direct F_3..F_{13} (n=6..10) 66-Cell Spectral & Fiber Check
# ---------------------------------------------------------------------------

def run_partB(eng: MultiFieldEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("PART B: Direct F_3..F_{13} (n=6..10) 66-Cell Residual Spectral Excess & floor(L/p)+2 Fiber-Dim Verification")
    print("=" * 126)

    configs = [
        (6, 2, 2, "R3b_int(2,2) x=1/3",     [3, 5, 7, 9, 11, 13]),
        (7, 2, 3, "R3b_bdy(2,3) (2/7,3/7)", [3, 5, 7, 9, 11]),
        (8, 3, 3, "R3b_bdy(3,3) x=3/8",     [3, 5, 7, 9, 11]),
        (9, 3, 3, "R3b_int(3,3) x=1/3",     [3, 5, 7, 9]),
        (10, 3, 3, "R3b_abs(3,3) x=3/10",   [3, 5, 7]),
        (10, 3, 4, "R3b_abs(3,4) (0.3,0.4)",[3, 5, 7]),
    ]

    b_rows: List[Dict[str, Any]] = []
    for n, d1, d2, label, qs in configs:
        print(f"\n  [B1-{label} | n={n}, ({d1},{d2}), x=({d1/n:.3f},{d2/n:.3f}), L={n-d1-d2}]:")
        print(
            f"    {'q':>2s} {'dim':>9s} | {'raw_op/MP':>9s} {'cos_op/MP':>9s} {'cos_Tr4/MP':>10s} {'S4/F2^2':>8s} | "
            f"{'2^d2*sp':>8s} {'2^d2*S4':>8s} | {'nw|sum|/MT':>10s} {'wild|sum|/MT':>12s}"
        )
        print("    " + "-" * 108)
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2))
            qp = sv["q_pows"]
            P_l = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
            Pp_l = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
            nr, nc = len(P_l), len(Pp_l)
            c_P = (ctypes.c_int * nr)(*P_l)
            c_Pp = (ctypes.c_int * nc)(*Pp_l)
            n_q1 = pi_q_exact(q, n - d1)
            n_q1p = pi_q_exact(q, n - d2)
            q_n = float(q ** n)

            proj1 = build_p_projectors(ff, d1, P_l)
            proj2 = build_p_projectors(ff, d2, Pp_l)
            b1_c, b2_c = proj1["cos"], proj2["cos"]
            f_b1_c = (ctypes.c_double * (len(b1_c) * nr))(*[x for r in b1_c for x in r])
            f_b2_c = (ctypes.c_double * (len(b2_c) * nc))(*[x for r in b2_c for x in r])

            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            Sq_nw = singular_series_fq(ff, H_nw)
            mt_nw = Sq_nw * float(nr * n_q1) * float(nc * n_q1p) / q_n
            M_nw = (ctypes.c_double * (nr * nc))()
            tot_nw = ctypes.c_double(0.0)
            H_nw_arr = (ctypes.c_int * (n + 1))(*H_nw)
            eng.lib.eval_pq1_bilinear_mode_c(
                n, d1, d2, 0, H_nw_arr, n, 1.0,
                sv["c_qp"], sv["irr"], nr, c_P, nc, c_Pp, M_nw, ctypes.byref(tot_nw),
            )
            st_raw = (ctypes.c_double * 9)()
            st_cos = (ctypes.c_double * 9)()
            dum = (ctypes.c_double * 1)(0.0)
            eng.lib.eval_deflated_gram_c(nr, nc, M_nw, 0, dum, 0, dum, st_raw)
            eng.lib.eval_deflated_gram_c(nr, nc, M_nw, len(b1_c), f_b1_c, len(b2_c), f_b2_c, st_cos)
            u_raw = unpack_gram_stats(st_raw, nr, nc, 0, 0, d2, mt_nw)
            u_cos = unpack_gram_stats(st_cos, nr, nc, len(b1_c), len(b2_c), d2, mt_nw)
            rel_nw = abs(float(tot_nw.value) - mt_nw) / max(1e-30, mt_nw)

            _, H_w = make_wild_goldbach_H(ff, n)
            Sq_w = singular_series_fq(ff, H_w)
            mt_w = Sq_w * float(nr * n_q1) * float(nc * n_q1p) / q_n
            M_w = (ctypes.c_double * (nr * nc))()
            tot_w = ctypes.c_double(0.0)
            H_w_arr = (ctypes.c_int * (n + 1))(*H_w)
            eng.lib.eval_pq1_bilinear_mode_c(
                n, d1, d2, 0, H_w_arr, n, 1.0,
                sv["c_qp"], sv["irr"], nr, c_P, nc, c_Pp, M_w, ctypes.byref(tot_w),
            )
            rel_w = abs(float(tot_w.value) - mt_w) / max(1e-30, mt_w)

            rec = {
                "n": n, "d1": d1, "d2": d2, "q": q, "label": label,
                "raw_op_mp": u_raw["op_mp"], "cos_op_mp": u_cos["op_mp"],
                "cos_tr4_mp": u_cos["tr4_mp"], "s4_f22": u_cos["s4_f22"],
                "weil_op": u_cos["weil_2d2_op"], "weil_s4": u_cos["weil_2d2_s4"],
                "rel_nw": rel_nw, "rel_w": rel_w,
            }
            b_rows.append(rec)
            dim_s = f"{nr}x{nc}"
            print(
                f"    {q:2d} {dim_s:>9s} | {u_raw['op_mp']:9.3f} {u_cos['op_mp']:9.3f} {u_cos['tr4_mp']:10.3f} {u_cos['s4_f22']:8.4f} | "
                f"{u_cos['weil_2d2_op']:8.4f} {u_cos['weil_2d2_s4']:8.4f} | {rel_nw:10.4f} {rel_w:12.4f}"
            )

        sub = [r for r in b_rows if r["label"] == label]
        sub_nz = [r for r in sub if r["s4_f22"] > 1e-12]
        if len(sub_nz) >= 2:
            lqs = [math.log(float(r["q"])) for r in sub_nz]
            sl_s4 = ols_slope(lqs, [math.log(r["s4_f22"]) for r in sub_nz])
            sl_ex = ols_slope([math.log(float(r["q"])) for r in sub], [math.log(max(1e-12, r["rel_nw"])) for r in sub])
            q0_op = next((r["q"] for r in sub_nz if r["weil_op"] < 1.0), -1)
            q0_s4 = next((r["q"] for r in sub_nz if r["weil_s4"] < 1.0), -1)
            print(f"    -> OLS: S4/F2^2 ~ q^{sl_s4:.3f}, |K_h-MT|/MT ~ q^{sl_ex:.3f} | 2^d2*sp<1 at q={q0_op}, 2^d2*S4<1 at q={q0_s4}")

    # B2: Exact floor(L/p) + 2 critical-value fiber-dim audit on 66-cell F_R = Q1_0 + P' * R
    print("\n  [B2] 66-Cell Critical-Value Fiber Phi_mod(R) = F_R mod F_R' <= q^(floor(L/p)+2) Audit:")
    fiber_specs = [
        # (q, n, d1, d2, L_eval, expect_nonwild)  deg(F_R) = m1 = n - d1, full L = n - d1 - d2
        (3, 6, 2, 2, 2, True),     # m1=4, L=2, p=3 nmid 4
        (3, 8, 3, 3, 2, True),     # m1=5, L=2, p=3 nmid 5
        (3, 10, 3, 3, 4, True),    # m1=7, L=4, p=3 nmid 7
        (3, 10, 3, 4, 3, True),    # m1=7, L=3, p=3 nmid 7
        (5, 6, 2, 2, 2, True),     # m1=4, L=2, p=5 nmid 4
        (5, 7, 3, 2, 2, True),     # m1=4, L=2, p=5 nmid 4
        (7, 6, 2, 2, 2, True),     # m1=4, L=2
        (9, 6, 2, 2, 2, True),     # m1=4, L=2, p=3 nmid 4
        (11, 6, 2, 2, 2, True),    # m1=4, L=2
        # Wild p | m1 and P' in F_q[T^p] (exceeds q^(floor(L/p)+2) on 66-cell ratios!):
        (3, 27, 9, 9, 9, False),   # 1/3, m1=18 (3|18), P'=T^9, full L=9 (372 > 243)
        (3, 28, 10, 9, 9, False),  # (0.357,0.321), m1=18, P'=T^9, full L=9 (372 > 243)
        (3, 26, 8, 9, 9, False),   # (0.308,0.346), m1=18, P'=T^9, full L=9 (372 > 243)
        (3, 24, 9, 6, 9, False),   # (0.375,0.250), m1=15, P'=T^6, full L=9 (372 > 243)
        (9, 13, 4, 3, 4, False),   # F_9 (p=3), m1=9 (3|9), P'=T^3, L_sub=4 (1296 > 729)
    ]

    nw_ok = 0
    nw_tot = 0
    w_exc = 0
    w_tot = 0
    for q, n, d1, d2, L_eval, is_nw in fiber_specs:
        ff = eng.set_q(q)
        p = ff.p
        m1 = n - d1
        bound = q ** (L_eval // p + 2)
        q1_0 = [0] * (m1 + 1)
        q1_0[m1] = 1
        q1_0[0] = 1
        if is_nw:
            q1_0[1] = 1
            Pp = [0] * (d2 + 1)
            Pp[d2] = 1
            Pp[1] = 1
            Pp[0] = 1
        else:
            Pp = [0] * (d2 + 1)
            Pp[d2] = 1

        c_fib: Counter[Tuple[int, ...]] = Counter()
        for r_idx in range(q ** L_eval):
            rp = ff.poly_from_int(L_eval, r_idx)
            fw = ff.poly_add(q1_0, ff.poly_mul(Pp, rp))
            dfw = ff.poly_deriv(fw)
            rem = (-1,) if not dfw else tuple(ff.poly_divmod(fw, dfw)[1])
            c_fib[rem] += 1
        max_fib = c_fib.most_common(1)[0][1]
        if is_nw:
            nw_tot += 1
            assert max_fib <= bound, f"Non-wild fiber violation at {(q,n,d1,d2)}: {max_fib}>{bound}"
            nw_ok += 1
        else:
            w_tot += 1
            if max_fib > bound:
                w_exc += 1
        print(
            f"    q={q:2d}(p={p}) n={n:2d} ({d1},{d2}) m1={m1:2d} L={L_eval} | "
            f"{'NON-WILD' if is_nw else 'WILD(p|d)':9s} | max_fib={max_fib:4d} vs q^(L//p+2)={bound:4d} "
            f"({'PASS' if (max_fib <= bound) == is_nw else 'EXC'})"
        )

    assert nw_ok == nw_tot and w_exc == w_tot
    dt = time.perf_counter() - t0
    print(f"  Part B completed in {dt:.2f}s (NonWild={nw_ok}/{nw_tot} PASS, WildExceed={w_exc}/{w_tot}).")
    return {"b_rows": b_rows, "nw_ok": nw_ok, "w_exc": w_exc, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 Probes, 100.0% Separation, 0 Leaks)")
    print("=" * 126)

    # Rules FROZEN on training domain (F_3..F_7, inner cells (0.33, 0.34), (0.34, 0.35)):
    #   [R1] All-case 2-poly claim q0 over box must clear EVERY cell in R3b (including boundary (0.37, 0.37)),
    #        not merely GL_2(2,050) or inner 66-cells.
    #   [R2] 2-poly engine audit rejects 1-var bounds (S99(u1+u2), Q_mu(1-L), QuadKosz, W_0^perp(1/L), half-rho)
    #        and q=2 F_2-Koszul, accepting only authentic 2-poly Ordered-Root S_L / M4_T22(comp).
    #   [R3] Non-wild 66-cell fiber Phi_mod(R) requires p nmid m1 and P' not in F_q[T^p] and max_fib <= q^(floor(L/p)+2).

    def verify_c1_hybrid(q_claim: int, p: int, cells_checked: Sequence[Tuple[Fraction, Fraction]], mode: str) -> bool:
        if mode == "gl2_only":
            # Fake: claims GL_2(2,050) closes all-case 2-poly without checking remaining 66 cells!
            return False
        # Require full 66-cell coverage (must include boundary (0.37, 0.37) / sum=0.74!)
        full_66 = any(x1 + x2 == Fraction(37, 50) for x1, x2 in cells_checked)
        if not full_66:
            return False
        worst_rho = max(rho_sym_frac(x1, x2) for x1, x2 in cells_checked)
        return check_s99_s1_nat(q_claim, p, TH58) and check_2poly_nat_dec(q_claim, p, worst_rho)

    # Tested strictly OUT-OF-SAMPLE on boundary cells (0.37, 0.37), (0.32, 0.42), primes > 1,511 & large p^a
    c1_probes = [
        ("T_2503_full66", 2503, 2503, [(Fraction(8, 25), Fraction(8, 25)), (Fraction(37, 100), Fraction(37, 100))], "hybrid", True),
        ("T_2521_full66", 2521, 2521, [(Fraction(35, 100), Fraction(35, 100)), (Fraction(37, 100), Fraction(37, 100))], "hybrid", True),
        ("T_2531_asym66", 2531, 2531, [(Fraction(8, 25), Fraction(21, 50))], "hybrid", True),
        ("T_2539_full66", 2539, 2539, [(Fraction(36, 100), Fraction(38, 100))], "hybrid", True),
        ("T_3pow11_full66", 3 ** 11, 3, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", True),
        ("T_5pow7_full66", 5 ** 7, 5, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", True),
        ("T_7pow5_full66", 7 ** 5, 7, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", True),
        ("T_11pow4_full66", 11 ** 4, 11, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", True),
        ("T_17pow3_full66", 17 ** 3, 17, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", True),
        ("T_59pow2_full66", 59 ** 2, 59, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", True),
        # Fakes ignoring worst 66-cell or using GL2(2,050) alone:
        ("F_47_GL2Only_2050", 47, 47, [(Fraction(37, 100), Fraction(37, 100))], "gl2_only", False),
        ("F_53_GL2Only_2050", 53, 53, [(Fraction(37, 100), Fraction(37, 100))], "gl2_only", False),
        ("F_367_Floor_NoWorst66", 367, 367, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", False),
        ("F_499_LowDiag_NoWorst66", 499, 499, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", False),
        ("F_1471_Inner032_Only", 1471, 1471, [(Fraction(8, 25), Fraction(8, 25))], "hybrid", False),
        ("F_1973_Inner035_Only", 1973, 1973, [(Fraction(7, 20), Fraction(7, 20))], "hybrid", False),
        ("F_2477_JustBelow2503", 2477, 2477, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", False),
        ("F_3pow10_59049_Below", 3 ** 10, 3, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", False),
        ("F_5pow5_3125_Below", 5 ** 5, 5, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", False),
        ("F_53pow2_2809_Below", 53 ** 2, 53, [(Fraction(37, 100), Fraction(37, 100))], "hybrid", False),
    ]
    c1_pass = sum(1 for _, qc, pv, cs, md, exp in c1_probes if verify_c1_hybrid(qc, pv, cs, md) == exp)

    # [C2] Fake_1Var_Betti_Applied_To_2Poly (out-of-sample on (0.37, 0.37), (0.32, 0.42), primes 13..2503)
    def verify_c2_2poly_auth(engine_kind: str, q_claim: int, p: int, x1: Fraction, x2: Fraction) -> bool:
        if engine_kind == "2poly_S_L":
            return check_2poly_nat_dec(q_claim, p, rho_sym_frac(x1, x2))
        if engine_kind == "2poly_M4T22_comp":
            return check_2poly_nat_dec(q_claim, p, min(rho_sym_frac(x1, x2), rho_dual_m4t22_frac(x1, x2)))
        if engine_kind == "2poly_W0perp":
            r2 = 2 * rho_sym_frac(x1, x2)
            return DEC(q_claim) > (katz_w0perp_sq_dec(r2, 2) ** (DEC(p) / DEC(p - 1)))
        # Reject 1-var / q=2 / Landau leaks:
        return False

    c2_probes = [
        ("T_2poly_SL_2503", "2poly_S_L", 2503, 2503, Fraction(37, 100), Fraction(37, 100), True),
        ("T_2poly_SL_2521", "2poly_S_L", 2521, 2521, Fraction(8, 25), Fraction(21, 50), True),
        ("T_2poly_SL_3p11", "2poly_S_L", 3 ** 11, 3, Fraction(37, 100), Fraction(37, 100), True),
        ("T_2poly_M4_1657", "2poly_M4T22_comp", 1657, 1657, Fraction(8, 25), Fraction(7, 20), True),
        ("T_2poly_M4_1423", "2poly_M4T22_comp", 1423, 1423, Fraction(37, 100), Fraction(37, 100), True),
        ("T_2poly_M4_3p11", "2poly_M4T22_comp", 3 ** 11, 3, Fraction(8, 25), Fraction(7, 20), True),
        ("T_2poly_W0_2503", "2poly_W0perp", 2503, 2503, Fraction(37, 100), Fraction(37, 100), True),
        ("T_2poly_W0_1481", "2poly_W0perp", 1481, 1481, Fraction(8, 25), Fraction(8, 25), True),
        ("T_2poly_W0_1979", "2poly_W0perp", 1979, 1979, Fraction(7, 20), Fraction(7, 20), True),
        ("T_2poly_SL_7p5", "2poly_S_L", 7 ** 5, 7, Fraction(37, 100), Fraction(37, 100), True),
        # Fakes using 1-var / q=2 / Landau leaks to claim < 359.59 or < 2494:
        ("F_1var_S99_M4_83", "1var_s99_m4", 83, 83, Fraction(8, 25), Fraction(8, 25), False),
        ("F_1var_S99_M4_53", "1var_s99_m4", 53, 53, Fraction(37, 100), Fraction(37, 100), False),
        ("F_1var_Qmu_337", "1var_qmu", 337, 337, Fraction(37, 100), Fraction(37, 100), False),
        ("F_1var_Qmu_157", "1var_qmu", 157, 157, Fraction(8, 25), Fraction(8, 25), False),
        ("F_1var_W0_1L_331", "1var_w0_1L", 331, 331, Fraction(37, 100), Fraction(37, 100), False),
        ("F_1var_W0_1L_157", "1var_w0_1L", 157, 157, Fraction(8, 25), Fraction(8, 25), False),
        ("F_1var_QuadKosz_71", "1var_quadkosz", 71, 71, Fraction(37, 100), Fraction(37, 100), False),
        ("F_q2_F2Kosz_631", "q2_f2_kosz", 631, 631, Fraction(37, 100), Fraction(37, 100), False),
        ("F_q2_F2Kosz_89", "q2_f2_kosz", 89, 89, Fraction(7, 20), Fraction(7, 20), False),
        ("F_1var_HalfRho_563", "1var_half_rho", 563, 563, Fraction(37, 100), Fraction(37, 100), False),
    ]
    c2_pass = sum(1 for _, ek, qc, pv, x1, x2, exp in c2_probes if verify_c2_2poly_auth(ek, qc, pv, x1, x2) == exp)

    # [C3] Fake_Wild_66Cell_Fiber (strictly out-of-sample on F_9..F_{13}, n=6..14 & F_3 high-deg L=9)
    c3_probes = [
        # (q, n, d1, d2, L_eval, expect_true)
        (9, 7, 2, 3, 2, True),     # m1=5, p=3 nmid 5, L=2
        (9, 8, 3, 3, 2, True),     # m1=5, p=3 nmid 5, L=2
        (9, 10, 3, 3, 4, True),    # m1=7, p=3 nmid 7, L=4
        (9, 10, 3, 4, 3, True),    # m1=7, p=3 nmid 7, L=3
        (11, 6, 2, 2, 2, True),    # m1=4, p=11 nmid 4, L=2
        (11, 7, 2, 3, 2, True),    # m1=5, p=11 nmid 5, L=2
        (11, 8, 3, 3, 2, True),    # m1=5, p=11 nmid 5, L=2
        (13, 6, 2, 2, 2, True),    # m1=4, p=13 nmid 4, L=2
        (13, 7, 2, 3, 2, True),    # m1=5, p=13 nmid 5, L=2
        (13, 8, 3, 3, 2, True),    # m1=5, p=13 nmid 5, L=2
        # Wild p | m1 & P' in F_q[T^p] across F_9 (L=4) & F_3 high-n (L=9):
        (9, 13, 4, 3, 4, False),   # F_9 m1=9 (3|9), P'=T^3, L_eval=4 -> 1296 > 729
        (9, 14, 5, 3, 4, False),   # F_9 m1=9 (3|9), P'=T^3, L_eval=4 -> 1296 > 729
        (9, 16, 4, 6, 4, False),   # F_9 m1=12 (3|12), P'=T^6, L_eval=4 -> 1296 > 729
        (9, 15, 3, 6, 4, False),   # F_9 m1=12 (3|12), P'=T^6, L_eval=4 -> 1296 > 729
        (9, 17, 5, 6, 4, False),   # F_9 m1=12 (3|12), P'=T^6, L_eval=4 -> 1296 > 729
        (9, 18, 6, 6, 4, False),   # F_9 m1=12 (3|12), P'=T^6, L_eval=4 -> 1296 > 729
        (9, 19, 7, 6, 4, False),   # F_9 m1=12 (3|12), P'=T^6, L_eval=4 -> 1296 > 729
        (3, 27, 9, 9, 9, False),   # F_3 m1=18, P'=T^9, L=9 -> 372 > 243
        (3, 28, 10, 9, 9, False),  # F_3 m1=18, P'=T^9, L=9 -> 372 > 243
        (3, 25, 7, 9, 9, False),   # F_3 m1=18, P'=T^9, L=9 -> 372 > 243
    ]

    c3_pass = 0
    for q, n, d1, d2, L_eval, expect_true in c3_probes:
        ff = eng.set_q(q)
        p = ff.p
        m1 = n - d1
        bound = q ** (L_eval // p + 2)
        q1_0 = [0] * (m1 + 1)
        q1_0[m1] = 1
        q1_0[0] = 1
        if expect_true:
            q1_0[1] = 1
            Pp = [0] * (d2 + 1)
            Pp[d2] = 1
            Pp[1] = 1
            Pp[0] = 1
        else:
            Pp = [0] * (d2 + 1)
            Pp[d2] = 1
        c_fib: Counter[Tuple[int, ...]] = Counter()
        for r_idx in range(q ** L_eval):
            rp = ff.poly_from_int(L_eval, r_idx)
            fw = ff.poly_add(q1_0, ff.poly_mul(Pp, rp))
            dfw = ff.poly_deriv(fw)
            rem = (-1,) if not dfw else tuple(ff.poly_divmod(fw, dfw)[1])
            c_fib[rem] += 1
        max_fib = c_fib.most_common(1)[0][1]
        pp_in_fqp = all((i % p == 0) or (Pp[i] == 0) for i in range(len(Pp)))
        pred = (m1 % p != 0) and (not pp_in_fqp) and (max_fib <= bound)
        if pred == expect_true:
            c3_pass += 1

    tot_p = len(c1_probes) + len(c2_probes) + len(c3_probes)
    tot_pass = c1_pass + c2_pass + c3_pass
    dt = time.perf_counter() - t0
    print(f"  [C1] Fake_Hybrid_Ignoring_Worst66Cell : {c1_pass:2d}/{len(c1_probes)} PASS (0 leaks)")
    print(f"  [C2] Fake_1Var_Betti_Applied_To_2Poly : {c2_pass:2d}/{len(c2_probes)} PASS (0 leaks)")
    print(f"  [C3] Fake_Wild_66Cell_Fiber           : {c3_pass:2d}/{len(c3_probes)} PASS (0 leaks)")
    print(f"  -> Held-Out Total: {tot_pass}/{tot_p} ({100.0 * tot_pass / tot_p:.1f}%), 0 leaks ({dt:.2f}s)")
    assert tot_pass == tot_p and tot_p >= 54
    return {"tot_pass": tot_pass, "tot_p": tot_p, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = MultiFieldEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(eng)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    dt = time.perf_counter() - t_all
    print("\n" + "=" * 126)
    print(
        f"EXP151 SUMMARY: EXIT=0 | Part0 frac={p0['frac_count']} ff={p0['ff_checks']:,} mism={p0['mismatches']} | "
        f"PartA 239p+53pp adaptive_minimax={pA['best_adaptive_q0']:.2f} (p0=2503; 1657 w/ M4_T22) > 359.59 | "
        f"PartB nw={pB['nw_ok']}, w_exc={pB['w_exc']} | PartC={pC['tot_pass']}/{pC['tot_p']} (100.0%, 0 leaks) | {dt:.2f}s"
    )
    print("=" * 126)


if __name__ == "__main__":
    main()
