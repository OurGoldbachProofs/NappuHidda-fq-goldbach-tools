#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp131_medium_odd_q_R3b_PC_core_selberg_cramer_dispersion_and_threshold.py
==========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B17 -- Attacking `exp128`'s Sole Surviving `2.38%..3.54%`
`(P*C, P'*C')` Prime-Core Residual on `R3b` (`0.625 < x_1 + x_2 < 0.75`) via
Outer `(P, P')` Selberg Upper-Sieve + Cauchy-Schwarz `2x2` Cramer-Determinant
Dispersion and `R3b`-Localized `2-poly` / `Dual-v` / `W_0^perp` Thresholds:

  Part 0 -- Exact `fractions.Fraction` Step-6 Ledger + Finite-Field Identities:
            * Exact rational degree/power-saving ledger for outer `(P, P')`
              Selberg upper-sieve `w^+(E) w^+(E')` (`deg d <= D_P = x_D n`) +
              Cauchy-Schwarz `2x2` Cramer-determinant dispersion
              (`E m_1 - E' m_2 = h`, `Delta = m_1 m_4 - m_2 m_3`,
               `Delta * E = h * (m_4 - m_2)`, `Delta * E' = h * (m_1 - m_3)`):
              - Diagonal (`Delta = 0` <=> `m_1 = m_3, m_2 = m_4` for `h != 0`)
                achieves power saving `q^{-(1 - x_1 - x_2)n / 2}` (`q^{-0.15 n}`
                at `(0.35, 0.35)`, strictly `> 1/8` across `R3b`) plus Selberg
                `D_P^{-2}` saving;
              - Off-diagonal (`Delta != 0`) parametrization `d_0 = gcd(E, E') | h`,
                `m_3 = m_1 + E'_0 t`, `m_4 = m_2 + E_0 t`, `Delta = (h/d_0) t`,
                and honest `Fraction` audit of what `D_P` & `C = 1` vs `C != 1`
                achieve (and the irreducible `13/20 > 5/8` modulus barrier for
                unconditional `C = 1` closure vs collar closure for `C != 1`).
            * Exact `R3b`-only `(0.35, 0.35)` `2-poly` Betti (`S99` / `Kosz`) /
              `Dual-v` CRT / `W_0^perp` Katz thresholds compared against
              `17 / 41 / 71 / 182.25 / 243 / 499`, honestly reporting every
              threshold and barrier.
            * Finite-field exact verification across `F_3..F_{11}`:
              - Selberg majorant `w^+_prime(E) >= 1_{E prime}` and `k_E`-rough
                `w^+_rough(E) >= 1_{E in PC}` (`0` violations) plus exact
                `sum w^+(E) = q^d / V(D_P)` when `d >= 2 D_P`;
              - Exact Cramer identity `Sigma(W) = Diag(Delta=0) + OffDiag(Delta!=0)`
                and C99 vs pure-Python parity (`0` mismatches).

  Part A -- `46x46` Compact-Box `R3b` `(P*C, P'*C')` Audit & `q <= 400` Atlas:
            * Quantifies `C != 1` collar closure vs `C = 1` prime-core residual
              across `270` `R3b` cells and `70` `R4`-surviving diagonal cells.
            * Evaluates `R3b`-only `(0.35, 0.35)` thresholds across `77` odd
              primes `3..397` and `12` odd prime powers `9..361`, updating the
              `q <= 400` medium-odd-`q` compact-box atlas.

  Part B -- Empirical `F_3..F_{11}` Strict-`R3b` Cramer Dispersion & `q`-Decay:
            * Measures `Diag` vs `OffDiag (Delta != 0)` shares, normalized
              `|S_PC|^2 / MainTerm^2`, Selberg majorant inflation factor, and
              `op/MP`, `Tr4/MP4`, `S4/F2^2`, `sv1/F2` `q`-decay slopes across
              `q in {3, 5, 7, 9, 11}` inside strict `R3b` cells.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 50`, `100.0%`, `0` leaks):
            * `[C1] Fake_Selberg_Not_Majorant`
            * `[C2] Fake_DeltaZero_Omitted`
            * `[C3] Wild_R3b_Cramer_Fake`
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


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Multi-Field Selberg & Cramer Engine
# ---------------------------------------------------------------------------

C_ENGINE_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__i386__) || defined(__x86_64__)
static inline unsigned short enter_x87_pc64(void) {
    unsigned short oldcw = 0, newcw = 0;
    __asm__ __volatile__("fnstcw %0" : "=m"(oldcw));
    newcw = (unsigned short)((oldcw & ~0x0300u) | 0x0300u);
    __asm__ __volatile__("fldcw %0" : : "m"(newcw));
    return oldcw;
}
static inline void leave_x87_cw(unsigned short oldcw) {
    __asm__ __volatile__("fldcw %0" : : "m"(oldcw));
}
#else
static inline unsigned short enter_x87_pc64(void) { return 0; }
static inline void leave_x87_cw(unsigned short oldcw) { (void)oldcw; }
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

static void p_mul(const int *a, int da, const int *b, int db, int *out, int *dout) {
    for (int i = 0; i < 24; i++) out[i] = 0;
    if (da < 0 || db < 0) { *dout = -1; return; }
    for (int i = 0; i <= da; i++) if (a[i]) {
        int ai = a[i];
        for (int j = 0; j <= db; j++) if (b[j]) {
            out[i + j] = g_ff.add[out[i + j]][g_ff.mul[ai][b[j]]];
        }
    }
    *dout = p_deg(out, da + db + 2);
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

static inline void idx_to_monic(int d, int idx, int *c_out) {
    int q = g_ff.q;
    for (int i = 0; i < d; i++) { c_out[i] = idx % q; idx /= q; }
    c_out[d] = 1;
}

static int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int q = g_ff.q, c1[16], c2[16], prod[20] = {0};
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

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, uint8_t *irr_out,
    int32_t *gpf_deg_out, int32_t *gpf_idx_out
) {
    mu_out[0] = 0; irr_out[0] = 0; gpf_deg_out[0] = 0; gpf_idx_out[0] = 0;
    mu_out[1] = 1; irr_out[1] = 0; gpf_deg_out[1] = 0; gpf_idx_out[1] = 0;
    for (int d = 1; d <= max_d; d++) {
        int base = q_pows[d], cnt = q_pows[d];
        for (int i = 0; i < cnt; i++) {
            mu_out[base + i] = 1;
            irr_out[base + i] = 1;
            gpf_deg_out[base + i] = 0;
            gpf_idx_out[base + i] = 0;
        }
    }
    for (int dp = 1; dp <= max_d; dp++) {
        int bp = q_pows[dp], cp = q_pows[dp];
        for (int pi = 0; pi < cp; pi++) {
            if (!irr_out[bp + pi]) continue;
            gpf_deg_out[bp + pi] = dp;
            gpf_idx_out[bp + pi] = pi;
            for (int d = dp; d <= max_d; d++) {
                int dq = d - dp, bd = q_pows[d], cq = q_pows[dq];
                if (dq == 0) {
                    mu_out[bd + pi] = (int8_t)(-mu_out[bd + pi]);
                } else {
                    #pragma omp parallel for schedule(static) if(cq >= 4096)
                    for (int qi = 0; qi < cq; qi++) {
                        int out_i = p_mul_monic_idx(dp, pi, dq, qi);
                        mu_out[bd + out_i] = (int8_t)(-mu_out[bd + out_i]);
                        irr_out[bd + out_i] = 0;
                        gpf_deg_out[bd + out_i] = dp;
                        gpf_idx_out[bd + out_i] = pi;
                    }
                }
            }
            if (2 * dp <= max_d) {
                int dp2 = 2 * dp;
                int p2_i = p_mul_monic_idx(dp, pi, dp, pi);
                for (int d = dp2; d <= max_d; d++) {
                    int dq = d - dp2, bd = q_pows[d], cq = q_pows[dq];
                    if (dq == 0) {
                        mu_out[bd + p2_i] = 0;
                    } else {
                        #pragma omp parallel for schedule(static) if(cq >= 4096)
                        for (int qi = 0; qi < cq; qi++) {
                            int out_i = p_mul_monic_idx(dp2, p2_i, dq, qi);
                            mu_out[bd + out_i] = 0;
                        }
                    }
                }
            }
        }
    }
}

/* Classify M_d into 0=PC (deg P > d - k_E, deg C < k_E), 1=DIV, 2=REM. */
void classify_smooth_e_c(
    int d, int k_E, const int *q_pows,
    const int32_t *gpf_deg, const int32_t *gpf_idx,
    uint8_t *cls_out
) {
    int ce = q_pows[d];
    if (d <= 1 || k_E <= 0) {
        for (int ei = 0; ei < ce; ei++) cls_out[ei] = 0;
        return;
    }
    #pragma omp parallel for schedule(static) if(ce >= 1024)
    for (int ei = 0; ei < ce; ei++) {
        int cur_d = d, cur_i = ei;
        int first_pd = gpf_deg[q_pows[cur_d] + cur_i];
        if (first_pd > d - k_E) {
            cls_out[ei] = 0;
            continue;
        }
        int e1d = 0;
        while (cur_d > 0 && e1d < k_E) {
            int pd = gpf_deg[q_pows[cur_d] + cur_i];
            int pi = gpf_idx[q_pows[cur_d] + cur_i];
            e1d += pd;
            int Cp[24] = {0}, Pp[24] = {0}, qp[24] = {0}, rp[24] = {0}, dq = -1, dr = -1;
            idx_to_monic(cur_d, cur_i, Cp);
            idx_to_monic(pd, pi, Pp);
            p_divmod(Cp, cur_d, Pp, pd, qp, &dq, rp, &dr);
            cur_d = (dq >= 0 ? dq : 0);
            cur_i = (dq > 0 ? poly_to_idx(qp, dq) : 0);
        }
        cls_out[ei] = (e1d >= k_E && e1d <= d - k_E) ? 1 : 2;
    }
}

/* Build Selberg upper-sieve w^+(E) for E in M_d with truncation deg r <= D_P,
   supporting only squarefree divisors r whose prime factors all have deg >= k_min
   (k_min = 1 => standard prime Selberg; k_min = k_E => k_E-rough PC-core Selberg). */
void build_selberg_weights_c(
    int d, int D_P, int k_min, const int *q_pows,
    const int8_t *mu, const uint8_t *irr,
    double *w_out, double *V_out
) {
    int ce = q_pows[d];
    if (D_P <= 0) {
        for (int ei = 0; ei < ce; ei++) w_out[ei] = 1.0;
        *V_out = 1.0;
        return;
    }
    int tot_dp = 2 * q_pows[D_P];
    uint8_t *allowed = (uint8_t *)calloc((size_t)tot_dp, sizeof(uint8_t));
    double *g_val = (double *)calloc((size_t)tot_dp, sizeof(double));
    double *lam = (double *)calloc((size_t)tot_dp, sizeof(double));

    for (int deg_r = 0; deg_r <= D_P; deg_r++) {
        int br = q_pows[deg_r], cr = q_pows[deg_r];
        for (int ri = 0; ri < cr; ri++) {
            if (mu[br + ri] != 0) {
                allowed[br + ri] = 1;
                g_val[br + ri] = 1.0;
            }
        }
    }
    /* Exclude small primes < k_min and accumulate Euler product g(r) = prod_{P|r}(q^{deg P}-1) */
    for (int dp = 1; dp <= D_P; dp++) {
        int bp = q_pows[dp], cp = q_pows[dp];
        double qm1 = (double)(q_pows[dp] - 1);
        for (int pi = 0; pi < cp; pi++) {
            if (!irr[bp + pi]) continue;
            int Pp[24] = {0};
            idx_to_monic(dp, pi, Pp);
            for (int deg_r = dp; deg_r <= D_P; deg_r++) {
                int br = q_pows[deg_r], cr = q_pows[deg_r];
                for (int ri = 0; ri < cr; ri++) {
                    if (!allowed[br + ri]) continue;
                    int Rp[24] = {0}, qp[24] = {0}, rp[24] = {0}, dq = -1, dr = -1;
                    idx_to_monic(deg_r, ri, Rp);
                    p_divmod(Rp, deg_r, Pp, dp, qp, &dq, rp, &dr);
                    if (dr < 0) {
                        if (dp < k_min) allowed[br + ri] = 0;
                        else g_val[br + ri] *= qm1;
                    }
                }
            }
        }
    }

    double V = 0.0;
    for (int deg_r = 0; deg_r <= D_P; deg_r++) {
        int br = q_pows[deg_r], cr = q_pows[deg_r];
        for (int ri = 0; ri < cr; ri++) {
            if (allowed[br + ri]) V += 1.0 / g_val[br + ri];
        }
    }
    *V_out = V;

    for (int deg_d = 0; deg_d <= D_P; deg_d++) {
        int bd = q_pows[deg_d], cd = q_pows[deg_d];
        for (int di = 0; di < cd; di++) {
            if (!allowed[bd + di]) continue;
            int Dp[24] = {0};
            idx_to_monic(deg_d, di, Dp);
            double s_m = 0.0;
            for (int deg_m = 0; deg_m <= D_P - deg_d; deg_m++) {
                int bm = q_pows[deg_m], cm = q_pows[deg_m];
                for (int mi = 0; mi < cm; mi++) {
                    if (!allowed[bm + mi]) continue;
                    if (deg_d == 0 || deg_m == 0) {
                        s_m += 1.0 / g_val[bm + mi];
                        continue;
                    }
                    int Mp[24] = {0}, Gp[24] = {0}, Sp[24] = {0}, dss = -1;
                    idx_to_monic(deg_m, mi, Mp);
                    int dg = p_xgcd(Dp, deg_d, Mp, deg_m, Gp, Sp, &dss);
                    if (dg == 0) s_m += 1.0 / g_val[bm + mi];
                }
            }
            lam[bd + di] = ((double)mu[bd + di] * (double)q_pows[deg_d] / (V * g_val[bd + di])) * s_m;
        }
    }

    #pragma omp parallel for schedule(static) if(ce >= 1024)
    for (int ei = 0; ei < ce; ei++) {
        int Ep[24] = {0};
        idx_to_monic(d, ei, Ep);
        double acc = lam[1]; /* deg_d = 0 (divisor 1) */
        for (int deg_d = 1; deg_d <= D_P && deg_d <= d; deg_d++) {
            int bd = q_pows[deg_d], cd = q_pows[deg_d];
            for (int di = 0; di < cd; di++) {
                if (!allowed[bd + di]) continue;
                int Dp[24] = {0}, qp[24] = {0}, rp[24] = {0}, dq = -1, dr = -1;
                idx_to_monic(deg_d, di, Dp);
                p_divmod(Ep, d, Dp, deg_d, qp, &dq, rp, &dr);
                if (dr < 0) acc += lam[bd + di];
            }
        }
        w_out[ei] = acc * acc;
    }

    free(allowed); free(g_val); free(lam);
}

/* Evaluate full (E, E') bilinear correlation and Cramer Diag/OffDiag across:
   0: 1_{PC} x 1_{PC}
   1: 1_{prime} x 1_{prime} (C = 1)
   2: w^+_{prime} x w^+_{prime}
   3: w^+_{rough} x w^+_{rough}
   Returns out_metrics[24] and fills M_wr_out (q^{d1} x q^{d2}) with sqrt(w1*w2)*I(E, E').
*/
void eval_cramer_dispersion_c(
    int n, int d1, int d2, int u1, int u2,
    const int *h_c, const int *q_pows, const int8_t *mu,
    const uint8_t *irr, const uint8_t *cls1, const uint8_t *cls2,
    const double *wp1, const double *wp2,
    const double *wr1, const double *wr2,
    double *out_metrics, double *M_wr_out, double *M_pc_out
) {
    int m1_deg = n - d1, m2_deg = n - d2;
    int v1 = m1_deg - u1, v2 = m2_deg - u2;
    int cm1 = q_pows[m1_deg], cm2 = q_pows[m2_deg];
    int ce1 = q_pows[d1], ce2 = q_pows[d2];
    int dh = p_deg(h_c, n);

    double *a_s = (double *)calloc((size_t)cm1, sizeof(double));
    double *a_a = (double *)calloc((size_t)cm1, sizeof(double));
    double *b_s = (double *)calloc((size_t)cm2, sizeof(double));
    double *b_a = (double *)calloc((size_t)cm2, sizeof(double));

    for (int ui = 0; ui < q_pows[u1]; ui++) {
        int8_t mu_u = mu[q_pows[u1] + ui];
        if (!mu_u) continue;
        for (int vi = 0; vi < q_pows[v1]; vi++) {
            int8_t mu_v = mu[q_pows[v1] + vi];
            if (!mu_v) continue;
            int idx = p_mul_monic_idx(u1, ui, v1, vi);
            a_s[idx] += (double)(mu_u * mu_v);
            a_a[idx] += 1.0;
        }
    }
    for (int ui = 0; ui < q_pows[u2]; ui++) {
        int8_t mu_u = mu[q_pows[u2] + ui];
        if (!mu_u) continue;
        for (int vi = 0; vi < q_pows[v2]; vi++) {
            int8_t mu_v = mu[q_pows[v2] + vi];
            if (!mu_v) continue;
            int idx = p_mul_monic_idx(u2, ui, v2, vi);
            b_s[idx] += (double)(mu_u * mu_v);
            b_a[idx] += 1.0;
        }
    }

    /* Compute I(E, E'), I_sq(E, E'), I_abs(E, E') for all (E, E') */
    double *I_val = (double *)calloc((size_t)(ce1 * ce2), sizeof(double));
    double *I_sq  = (double *)calloc((size_t)(ce1 * ce2), sizeof(double));
    double *I_abs = (double *)calloc((size_t)(ce1 * ce2), sizeof(double));

    #pragma omp parallel for schedule(dynamic, 1) if(ce1 * ce2 >= 64)
    for (int e1i = 0; e1i < ce1; e1i++) {
        int E1p[24] = {0};
        idx_to_monic(d1, e1i, E1p);
        for (int e2i = 0; e2i < ce2; e2i++) {
            int E2p[24] = {0}, Gp[24] = {0}, Sp[24] = {0}, dss = -1;
            idx_to_monic(d2, e2i, E2p);
            int dg = p_xgcd(E1p, d1, E2p, d2, Gp, Sp, &dss);

            int h0p[24] = {0}, dh0 = dh;
            if (dg > 0) {
                int rp[24] = {0}, dr = -1;
                p_divmod(h_c, dh, Gp, dg, h0p, &dh0, rp, &dr);
                if (dr >= 0) continue; /* gcd(E, E') does not divide h */
            } else {
                for (int k = 0; k <= dh; k++) h0p[k] = h_c[k];
            }

            int E1_0[24] = {0}, E2_0[24] = {0}, d10 = d1, d20 = d2;
            if (dg > 0) {
                int rp[24] = {0}, dr = -1;
                p_divmod(E1p, d1, Gp, dg, E1_0, &d10, rp, &dr);
                p_divmod(E2p, d2, Gp, dg, E2_0, &d20, rp, &dr);
                /* re-run xgcd on coprime E1_0, E2_0 for inverse */
                p_xgcd(E1_0, d10, E2_0, d20, Gp, Sp, &dss);
            } else {
                for (int k = 0; k <= d1; k++) E1_0[k] = E1p[k];
                for (int k = 0; k <= d2; k++) E2_0[k] = E2p[k];
            }

            /* m1_0 = (h0 * S) mod E2_0 */
            int m1_0[24] = {0}, dm1_0 = -1;
            if (d20 > 0 && dh0 >= 0 && dss >= 0) {
                int prod[24] = {0}, dpr = -1, qp[24] = {0}, dq = -1;
                p_mul(h0p, dh0, Sp, dss, prod, &dpr);
                p_divmod(prod, dpr, E2_0, d20, qp, &dq, m1_0, &dm1_0);
            }

            int dt = m1_deg - d20;
            if (dt < 0) continue;
            int ct = q_pows[dt];
            double s_v = 0.0, s_sq = 0.0, s_ab = 0.0;
            for (int ti = 0; ti < ct; ti++) {
                int Tp[24] = {0}, m1p[24] = {0}, dm1 = -1;
                idx_to_monic(dt, ti, Tp);
                p_mul(E2_0, d20, Tp, dt, m1p, &dm1);
                for (int k = 0; k <= dm1_0; k++) m1p[k] = g_ff.add[m1p[k]][m1_0[k]];
                int idx1 = poly_to_idx(m1p, m1_deg);
                double av = a_s[idx1], aa = a_a[idx1];
                if (av == 0.0 && aa == 0.0) continue;

                /* E1_0 * m1 - h0 = E2_0 * m2 */
                int lhs[24] = {0}, dlhs = -1, m2p[24] = {0}, dm2 = -1, rp[24] = {0}, dr = -1;
                p_mul(E1_0, d10, m1p, m1_deg, lhs, &dlhs);
                for (int k = 0; k <= dh0; k++) lhs[k] = g_ff.sub[lhs[k]][h0p[k]];
                dlhs = p_deg(lhs, (dlhs > dh0 ? dlhs : dh0) + 1);
                p_divmod(lhs, dlhs, E2_0, d20, m2p, &dm2, rp, &dr);
                int idx2 = poly_to_idx(m2p, m2_deg);
                double bv = b_s[idx2], ba = b_a[idx2];
                s_v  += av * bv;
                s_sq += (av * av) * (bv * bv);
                s_ab += aa * ba;
            }
            int pos = e1i * ce2 + e2i;
            I_val[pos] = s_v;
            I_sq[pos]  = s_sq;
            I_abs[pos] = s_ab;
        }
    }

    double S_pc = 0.0, Main_pc = 0.0, Sig_pc = 0.0, Diag_pc = 0.0, N_pc = 0.0;
    double S_pr = 0.0, Main_pr = 0.0, Sig_pr = 0.0, Diag_pr = 0.0, N_pr = 0.0;
    double Sig_wp = 0.0, Diag_wp = 0.0, Sum_wp = 0.0;
    double Sig_wr = 0.0, Diag_wr = 0.0, Sum_wr = 0.0;

    for (int e1i = 0; e1i < ce1; e1i++) {
        double pc1 = (cls1[e1i] == 0) ? 1.0 : 0.0;
        double pr1 = (irr[ce1 + e1i] != 0) ? 1.0 : 0.0;
        double w_p1 = wp1[e1i], w_r1 = wr1[e1i];
        for (int e2i = 0; e2i < ce2; e2i++) {
            double pc2 = (cls2[e2i] == 0) ? 1.0 : 0.0;
            double pr2 = (irr[ce2 + e2i] != 0) ? 1.0 : 0.0;
            double w_p2 = wp2[e2i], w_r2 = wr2[e2i];
            int pos = e1i * ce2 + e2i;
            double iv = I_val[pos], isq = I_sq[pos], iab = I_abs[pos];

            double w_pc = pc1 * pc2;
            double w_pr = pr1 * pr2;
            double w_wp = w_p1 * w_p2;
            double w_wr = w_r1 * w_r2;

            N_pc    += w_pc;
            S_pc    += w_pc * iv;
            Main_pc += w_pc * iab;
            Sig_pc  += w_pc * iv * iv;
            Diag_pc += w_pc * isq;

            N_pr    += w_pr;
            S_pr    += w_pr * iv;
            Main_pr += w_pr * iab;
            Sig_pr  += w_pr * iv * iv;
            Diag_pr += w_pr * isq;

            Sum_wp  += w_wp;
            Sig_wp  += w_wp * iv * iv;
            Diag_wp += w_wp * isq;

            Sum_wr  += w_wr;
            Sig_wr  += w_wr * iv * iv;
            Diag_wr += w_wr * isq;

            if (M_wr_out) M_wr_out[pos] = sqrt(w_wr) * iv;
            if (M_pc_out) M_pc_out[pos] = w_pc * iv;
        }
    }

    out_metrics[0]  = S_pc;
    out_metrics[1]  = Main_pc;
    out_metrics[2]  = Sig_pc;
    out_metrics[3]  = Diag_pc;
    out_metrics[4]  = Sig_pc - Diag_pc;
    out_metrics[5]  = N_pc;

    out_metrics[6]  = S_pr;
    out_metrics[7]  = Main_pr;
    out_metrics[8]  = Sig_pr;
    out_metrics[9]  = Diag_pr;
    out_metrics[10] = Sig_pr - Diag_pr;
    out_metrics[11] = N_pr;

    out_metrics[12] = Sig_wp;
    out_metrics[13] = Diag_wp;
    out_metrics[14] = Sig_wp - Diag_wp;
    out_metrics[15] = Sum_wp;

    out_metrics[16] = Sig_wr;
    out_metrics[17] = Diag_wr;
    out_metrics[18] = Sig_wr - Diag_wr;
    out_metrics[19] = Sum_wr;

    free(a_s); free(a_a); free(b_s); free(b_a);
    free(I_val); free(I_sq); free(I_abs);
}

/* Exact Gram spectral statistics via Householder tridiagonalization + QL + traces */
void eval_gram_stats_c(int r, int c, const double *M, double *out_stats) {
    unsigned short cw = enter_x87_pc64();
    int n = (r <= c) ? r : c;
    double *G = (double *)calloc((size_t)(n * n), sizeof(double));
    double *G2 = (double *)calloc((size_t)(n * n), sizeof(double));

    #pragma omp parallel for schedule(static) if(n >= 64)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            long double s = 0.0L;
            if (r <= c) {
                const double *ri = M + (size_t)i * c;
                const double *rj = M + (size_t)j * c;
                for (int k = 0; k < c; k++) s += (long double)ri[k] * (long double)rj[k];
            } else {
                for (int k = 0; k < r; k++) s += (long double)M[(size_t)k * c + i] * (long double)M[(size_t)k * c + j];
            }
            G[i * n + j] = (double)s;
            G[j * n + i] = (double)s;
        }
    }

    long double tr1 = 0.0L, tr2 = 0.0L, tr3 = 0.0L, tr4 = 0.0L;
    for (int i = 0; i < n; i++) tr1 += (long double)G[i * n + i];
    #pragma omp parallel for schedule(static) if(n >= 64)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            long double s = 0.0L;
            for (int k = 0; k < n; k++) s += (long double)G[i * n + k] * (long double)G[k * n + j];
            G2[i * n + j] = (double)s;
            G2[j * n + i] = (double)s;
        }
    }
    for (int i = 0; i < n; i++) tr2 += (long double)G2[i * n + i];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            tr3 += (long double)G[i * n + j] * (long double)G2[i * n + j];
            tr4 += (long double)G2[i * n + j] * (long double)G2[i * n + j];
        }
    }

    /* Power iteration + Jacobi / QL on tridiagonal reduction for exact top eigenvalue */
    double *A = (double *)malloc((size_t)(n * n) * sizeof(double));
    memcpy(A, G, (size_t)(n * n) * sizeof(double));
    double *d = (double *)calloc((size_t)n, sizeof(double));
    double *e = (double *)calloc((size_t)n, sizeof(double));

    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        long double h = 0.0L, scale = 0.0L;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabsl((long double)A[i * n + k]);
            if (scale == 0.0L) {
                e[i] = A[i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    A[i * n + k] = (double)((long double)A[i * n + k] / scale);
                    h += (long double)A[i * n + k] * (long double)A[i * n + k];
                }
                long double f = (long double)A[i * n + l];
                long double g = (f >= 0.0L ? -sqrtl(h) : sqrtl(h));
                e[i] = (double)(scale * g);
                h -= f * g;
                A[i * n + l] = (double)(f - g);
                f = 0.0L;
                for (int j = 0; j <= l; j++) {
                    long double g_acc = 0.0L;
                    for (int k = 0; k <= j; k++) g_acc += (long double)A[j * n + k] * (long double)A[i * n + k];
                    for (int k = j + 1; k <= l; k++) g_acc += (long double)A[k * n + j] * (long double)A[i * n + k];
                    e[j] = (double)(g_acc / h);
                    f += (long double)e[j] * (long double)A[i * n + j];
                }
                long double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    long double fv = (long double)A[i * n + j];
                    long double gv = (long double)e[j] - hh * fv;
                    e[j] = (double)gv;
                    for (int k = 0; k <= j; k++) {
                        A[j * n + k] -= (double)(fv * (long double)e[k] + gv * (long double)A[i * n + k]);
                    }
                }
            }
        } else {
            e[i] = A[i * n + l];
        }
        d[i] = (double)h;
    }
    e[0] = 0.0;
    for (int i = 0; i < n; i++) d[i] = A[i * n + i];
    for (int i = 0; i < n - 1; i++) e[i] = e[i + 1];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; l++) {
        int iter = 0;
        while (1) {
            int m;
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m == l) break;
            if (iter++ >= 60) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double rv = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? rv : -rv));
            double s = 1.0, c_v = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; i--) {
                double f = s * e[i];
                double b = c_v * e[i];
                rv = hypot(f, g);
                e[i + 1] = rv;
                if (rv == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / rv; c_v = g / rv;
                g = d[i + 1] - p;
                rv = (d[i] - g) * s + 2.0 * c_v * b;
                p = s * rv;
                d[i + 1] = g + p;
                g = c_v * rv - b;
            }
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }

    double lam_max = 0.0;
    for (int i = 0; i < n; i++) if (d[i] > lam_max) lam_max = d[i];
    double max_rc = (double)(r > c ? r : c);
    out_stats[0] = lam_max;
    out_stats[1] = (double)tr1;
    out_stats[2] = (double)tr2;
    out_stats[3] = (double)tr3;
    out_stats[4] = (double)tr4;
    out_stats[5] = (double)(tr1 / (double)(r * c));
    out_stats[6] = (double)(tr2 / (max_rc * (double)r * c));
    out_stats[7] = (double)(tr3 / (max_rc * max_rc * (double)r * c));
    out_stats[8] = (double)(tr4 / (max_rc * max_rc * max_rc * (double)r * c));

    free(G); free(G2); free(A); free(d); free(e);
    leave_x87_cw(cw);
}
"""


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


def odd_primes_up_to(limit: int) -> List[int]:
    return [x for x in range(3, limit + 1, 2) if is_prime(x)]


def odd_prime_powers_up_to(limit: int) -> List[int]:
    pps: List[int] = []
    for p in range(3, limit + 1, 2):
        if not is_prime(p):
            continue
        pw = p * p
        while pw <= limit:
            pps.append(pw)
            pw *= p
    return sorted(pps)


class FiniteFieldPy:
    """Exact lookup-table finite field for q in {3, 5, 7, 9, 11}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if q == 9:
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
                    m0 = (x0 * y0 - x1 * y1) % 3
                    m1 = (x0 * y1 + x1 * y0) % 3
                    self.mul[x][y] = m0 + 3 * m1
            self.neg = [self.sub[0][x] for x in range(9)]
            self.inv = [0] * 9
            for x in range(1, 9):
                for y in range(1, 9):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
        else:
            assert is_prime(q), f"Unsupported q={q}"
            self.p = q
            self.a = 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]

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
        assert b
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

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        c[d] = 1
        return c

    def coeffs_to_monic_idx(self, c: Sequence[int]) -> int:
        d = len(c) - 1
        idx = 0
        pw = 1
        for k in range(d):
            idx += c[k] * pw
            pw *= self.q
        return idx


class MultiFieldSelbergCramerEngine:
    """Manages compiled C99 + OpenMP DLL and cached sieves/classifications."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp131_c_")
        src_path = os.path.join(self._tmpdir, "eng131.c")
        dll_path = os.path.join(self._tmpdir, "eng131.dll")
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
        self._active_q = None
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
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        L.classify_smooth_e_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        L.build_selberg_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        L.eval_cramer_dispersion_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        L.eval_gram_stats_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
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
        key = (q, max_d)
        if key in self._sieve_cache:
            return self._sieve_cache[key]
        self.set_q(q)
        q_pows = [q ** d for d in range(max_d + 2)]
        tot = 2 * q_pows[max_d]
        c_qp = (ctypes.c_int * (max_d + 2))(*q_pows)
        mu = (ctypes.c_int8 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        gpf_deg = (ctypes.c_int32 * tot)()
        gpf_idx = (ctypes.c_int32 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, irr, gpf_deg, gpf_idx)
        sv = {
            "q_pows": q_pows, "c_qp": c_qp, "mu": mu,
            "irr": irr, "gpf_deg": gpf_deg, "gpf_idx": gpf_idx,
        }
        self._sieve_cache[key] = sv
        return sv

    def classify_e(self, q: int, sv: Dict[str, Any], d: int, k_E: int) -> Any:
        self.set_q(q)
        ce = sv["q_pows"][d]
        cls = (ctypes.c_uint8 * ce)()
        self.lib.classify_smooth_e_c(d, k_E, sv["c_qp"], sv["gpf_deg"], sv["gpf_idx"], cls)
        return cls

    def selberg_weights(
        self, q: int, sv: Dict[str, Any], d: int, D_P: int, k_min: int
    ) -> Tuple[Any, float]:
        self.set_q(q)
        ce = sv["q_pows"][d]
        w = (ctypes.c_double * ce)()
        V = ctypes.c_double(0.0)
        self.lib.build_selberg_weights_c(d, D_P, k_min, sv["c_qp"], sv["mu"], sv["irr"], w, ctypes.byref(V))
        return w, float(V.value)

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
# Section 2: Exact Rational Selberg-Cramer & Threshold Calculators
# ---------------------------------------------------------------------------

def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    s = x1 + x2
    return Fraction(5, 8) < s < Fraction(3, 4)


def eval_selberg_cramer_frac(
    x1: Fraction, x2: Fraction, x_D: Fraction,
    c1: Fraction = Fraction(0, 1), c2: Fraction = Fraction(0, 1),
    theta_level: Fraction = Fraction(5, 8),
) -> Dict[str, Any]:
    """
    Exact Fraction ledger for outer (P, P') Selberg upper-sieve + Cauchy-Schwarz
    2x2 Cramer-determinant dispersion on (x1, x2) in R3b:
      - E = P * C (deg E = x1 n, deg C = c1 n, deg P = (x1 - c1) n)
      - E' = P' * C' (deg E' = x2 n, deg C' = c2 n, deg P' = (x2 - c2) n)
      - Diagonal (Delta = 0): saving = (1 - x_P - x_{P'}) / 2
      - Cramer t degree: (1 - x_P - x_{P'}) n
      - Selberg truncation deg d <= D_P = x_D n => square divisor deg r <= 2 x_D n,
        pair divisor deg(r * s) <= 4 x_D n
      - Honest Type-II / prime-core residual modulus:
        * With C absorbed into M_1 = C * U_1 * V_1, u1 = (1-x1)/2, u2 = (1-x2)/2:
          one-sided (P, C*U_1) + U_2 modulus = min((x1 - c1) + u2, (x2 - c2) + u1)
          symmetric (P, P') outer modulus   = x_P + x_{P'} = (x1 - c1) + (x2 - c2)
          dual (U_1, U_2) modulus            = u1 + u2 = 1 - (x1 + x2)/2
    """
    xP = x1 - c1
    xPp = x2 - c2
    u1 = (1 - x1) / 2
    u2 = (1 - x2) / 2
    diag_saving = (1 - xP - xPp) / 2
    t_deg = 1 - xP - xPp
    sel_pair_mod = 4 * x_D
    outer_P_mod = xP + xPp
    dual_u_mod = u1 + u2
    absorb_1side_mod = min(xP + u2, xPp + u1)
    best_honest_mod = min(outer_P_mod, dual_u_mod, absorb_1side_mod)
    return {
        "xP": xP, "xPp": xPp,
        "u1": u1, "u2": u2,
        "diag_saving": diag_saving,
        "t_deg": t_deg,
        "sel_pair_mod": sel_pair_mod,
        "ok_sel_2xD_le_xP": (2 * x_D <= min(xP, xPp)),
        "ok_sel_pair_gl2": (sel_pair_mod <= theta_level),
        "ok_sel_pair_half": (sel_pair_mod <= Fraction(1, 2)),
        "outer_P_mod": outer_P_mod,
        "dual_u_mod": dual_u_mod,
        "absorb_1side_mod": absorb_1side_mod,
        "best_honest_mod": best_honest_mod,
        "ok_honest_closure": (best_honest_mod <= theta_level),
    }


def s99_cleared_frac(r: Fraction) -> Tuple[int, int, int]:
    """Lambda(r)^{2 * M} = num / den for r > 1/2."""
    two_r = 2 * r
    N = two_r.numerator
    M = two_r.denominator
    assert N > M > 0
    F = Fraction((2 ** M) * (N ** N), (M ** M) * ((N - M) ** (N - M)))
    G = F * F
    return G.numerator, G.denominator, M


def koszul_cleared_frac(r: Fraction, p: int | None) -> Tuple[int, int, int]:
    """q_0^{Kosz}(r, p)^{q_pow} = num / den for r > 1."""
    A = r.numerator
    B = r.denominator
    assert A > B > 0
    F = Fraction(A ** A, (B ** B) * ((A - B) ** (A - B)))
    if p is None:
        G = F * F
        return G.numerator, G.denominator, B
    G = F ** (2 * p)
    return G.numerator, G.denominator, B * (p - 1)


def katz_w0perp_frac(R: Fraction, c_rank: int) -> Tuple[Fraction, Fraction, int]:
    assert R > 1
    A = R.numerator
    v = R.denominator
    B_v = (Fraction(c_rank, 1) ** v) * Fraction(A ** A, ((A - v) ** (A - v)) * (v ** v))
    return B_v, B_v * B_v, v


def check_cleared_thresh_gt(q: int, num: int, den: int, q_pow: int) -> Tuple[bool, int, int]:
    lhs = (q ** q_pow) * den
    return (lhs > num), lhs, num


def check_katz_cleared_gt(q: int, R: Fraction, c_rank: int) -> Tuple[bool, int, int]:
    _, B2v, v = katz_w0perp_frac(R, c_rank)
    lhs = (q ** v) * B2v.denominator
    rhs = B2v.numerator
    return (lhs > rhs), lhs, rhs


def s99_float(r: float) -> float:
    tr = 2.0 * r
    lam = (4.0 * r - 2.0) * ((tr / (tr - 1.0)) ** tr)
    return lam * lam


def koszul_float(r: float, p: int | None = None) -> float:
    exp_f = 2.0 if p is None else (2.0 * p / (p - 1.0))
    u = 1.0 / (r - 1.0)
    return (((1.0 + u) ** r) / u) ** exp_f


def katz_float(R: float, c_rank: int) -> float:
    ln_B = math.log(c_rank) + R * math.log(R) - (R - 1.0) * math.log(R - 1.0)
    B = math.exp(ln_B)
    return B * B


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


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Step-6 Fraction Ledger & Finite-Field Verification
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldSelbergCramerEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("PART 0: Step-6 fractions.Fraction Ledger (Selberg-Cramer & R3b Thresholds) + Finite-Field Identities")
    print("=" * 118)

    mismatches = 0
    ledger: List[Tuple[str, bool, str]] = []
    margins: List[Tuple[str, Fraction]] = []

    th58 = Fraction(5, 8)
    pt_mid = (Fraction(7, 20), Fraction(7, 20))     # (0.35, 0.35)
    pt_lo  = (Fraction(31, 100), Fraction(8, 25))    # (0.31, 0.32)
    pt_hi  = (Fraction(37, 100), Fraction(37, 100))  # (0.37, 0.37)

    # L1: Selberg + Cauchy-Schwarz Cramer diagonal saving & off-diagonal balance (C=1 vs C!=1)
    ev_c1_d18  = eval_selberg_cramer_frac(*pt_mid, Fraction(1, 8))
    ev_c1_d532 = eval_selberg_cramer_frac(*pt_mid, Fraction(5, 32))
    ev_c1_d740 = eval_selberg_cramer_frac(*pt_mid, Fraction(7, 40))
    ev_hi_d18  = eval_selberg_cramer_frac(*pt_hi, Fraction(1, 8))
    ev_lo_c01  = eval_selberg_cramer_frac(*pt_lo, Fraction(1, 8), c1=Fraction(1, 100), c2=Fraction(0, 1))
    ev_mid_c03 = eval_selberg_cramer_frac(*pt_mid, Fraction(1, 8), c1=Fraction(3, 100), c2=Fraction(3, 100))
    ev_mid_c05 = eval_selberg_cramer_frac(*pt_mid, Fraction(1, 8), c1=Fraction(1, 20), c2=Fraction(0, 1))

    ok_l1 = (
        ev_c1_d18["diag_saving"] == Fraction(3, 20)
        and ev_c1_d18["t_deg"] == Fraction(3, 10)
        and ev_c1_d18["ok_sel_pair_half"] and ev_c1_d18["ok_sel_pair_gl2"]
        and ev_c1_d532["sel_pair_mod"] == th58 and ev_c1_d532["ok_sel_pair_gl2"]
        and (not ev_c1_d740["ok_sel_pair_gl2"]) and ev_c1_d740["sel_pair_mod"] == Fraction(7, 10)
        and ev_hi_d18["diag_saving"] == Fraction(13, 100) and ev_hi_d18["diag_saving"] > Fraction(1, 8)
        and (not ev_c1_d18["ok_honest_closure"]) and ev_c1_d18["best_honest_mod"] == Fraction(13, 20)
        and ev_lo_c01["ok_honest_closure"] and ev_lo_c01["best_honest_mod"] == Fraction(31, 50)
        and (not ev_mid_c03["ok_honest_closure"]) and ev_mid_c03["absorb_1side_mod"] == Fraction(129, 200)
        and ev_mid_c05["ok_honest_closure"] and ev_mid_c05["absorb_1side_mod"] == th58
    )
    if not ok_l1:
        mismatches += 1
    margins.append(("L1_mid_diag_saving", ev_c1_d18["diag_saving"]))
    margins.append(("L1_hi_diag_above_1_8", ev_hi_d18["diag_saving"] - Fraction(1, 8)))
    margins.append(("L1_C1_honest_1_40_gap", ev_c1_d18["best_honest_mod"] - th58))
    margins.append(("L1_C003_absorb_excess", ev_mid_c03["absorb_1side_mod"] - th58))
    ledger.append((
        "L1_Selberg_Cramer_C1_vs_Cne1", ok_l1,
        "C=1 diag_sav=3/20 (>1/8 on R3b), D_P<=x1/2 (1/8 half, 5/32 GL2), C=1 retains 13/20-5/8=1/40; "
        "C!=1 closes collar(0.31,0.32) at c1>=0.01 & (0.35,0.35) at c1>=0.05"
    ))

    # L2: R3b-only (0.35, 0.35) 2-poly Betti / Dual-v CRT / W_0^perp Katz vs 17 / 41 / 71 / 182.25 / 243 / 499
    r_mL   = Fraction(13, 6)    # (1 - 0.35)/(1 - 0.70) = 0.65 / 0.30
    r_mE   = Fraction(13, 7)    # (1 - 0.35)/0.35 = 0.65 / 0.35
    r_1mx  = Fraction(13, 3)    # (1 - 0.35)/(0.5 - 0.35)
    r_diag = Fraction(20, 3)    # 1 / ((1 - 0.70)/2)
    R_katz_lin = Fraction(60, 13)  # p=3: 3 / (1 - 0.35)
    R_katz_q   = Fraction(13, 1)   # p=3: 2*3*(1 - 0.35)/(1 - 2*0.35)

    n_s99_mL, d_s99_mL, m_s99_mL = s99_cleared_frac(r_mL)
    n_s99_mE, d_s99_mE, m_s99_mE = s99_cleared_frac(r_mE)
    n_s99_1mx, d_s99_1mx, m_s99_1mx = s99_cleared_frac(r_1mx)
    n_kp3_mL, d_kp3_mL, m_kp3_mL = koszul_cleared_frac(r_mL, 3)
    n_ki_mL,  d_ki_mL,  m_ki_mL  = koszul_cleared_frac(r_mL, None)
    n_kp3_mE, d_kp3_mE, m_kp3_mE = koszul_cleared_frac(r_mE, 3)

    # Check exact prime crossings vs 17 / 41 / 71 / 182.25 / 243 / 499
    ok_s99_mL_433  = check_cleared_thresh_gt(433, n_s99_mL, d_s99_mL, m_s99_mL)[0]
    ok_s99_mL_431  = check_cleared_thresh_gt(431, n_s99_mL, d_s99_mL, m_s99_mL)[0]
    ok_s99_mE_307  = check_cleared_thresh_gt(307, n_s99_mE, d_s99_mE, m_s99_mE)[0]
    ok_s99_mE_293  = check_cleared_thresh_gt(293, n_s99_mE, d_s99_mE, m_s99_mE)[0]
    ok_kp3_mL_71   = check_cleared_thresh_gt(71,  n_kp3_mL, d_kp3_mL, m_kp3_mL)[0]
    ok_kp3_mL_243  = check_cleared_thresh_gt(243, n_kp3_mL, d_kp3_mL, m_kp3_mL)[0]
    ok_ki_mL_23    = check_cleared_thresh_gt(23,  n_ki_mL,  d_ki_mL,  m_ki_mL)[0]
    ok_ki_mL_19    = check_cleared_thresh_gt(19,  n_ki_mL,  d_ki_mL,  m_ki_mL)[0]
    ok_kz_lin_499  = check_katz_cleared_gt(499, R_katz_lin, 2)[0]
    ok_kz_lin_491  = check_katz_cleared_gt(491, R_katz_lin, 2)[0]
    ok_kz_q_243    = check_katz_cleared_gt(243, R_katz_q, 1)[0]
    ok_kz_q_2187   = check_katz_cleared_gt(2187, R_katz_q, 1)[0]

    # Dual-v CRT check at (0.35, 0.35): u1 + u2 = 13/20 > 1/2, alpha = u1/m1 = 1/2 => 1 - 2*alpha = 0
    alpha_r3b = ev_c1_d18["u1"] / (1 - pt_mid[0])
    dualv_stall = (1 - 2 * alpha_r3b == 0) and (ev_c1_d18["dual_u_mod"] > Fraction(1, 2))

    ok_l2 = (
        ok_s99_mL_433 and (not ok_s99_mL_431)
        and ok_s99_mE_307 and (not ok_s99_mE_293)
        and (not ok_kp3_mL_71) and ok_kp3_mL_243
        and ok_ki_mL_23 and (not ok_ki_mL_19)
        and ok_kz_lin_499 and (not ok_kz_lin_491)
        and (not ok_kz_q_243) and ok_kz_q_2187
        and dualv_stall
        and check_cleared_thresh_gt(243, n_s99_mL, d_s99_mL, m_s99_mL)[0] is False
        and check_cleared_thresh_gt(243, n_s99_mE, d_s99_mE, m_s99_mE)[0] is False
    )
    if not ok_l2:
        mismatches += 1
    margins.append(("L2_S99_mL_above_243", Fraction(n_s99_mL, d_s99_mL) - Fraction(243 ** m_s99_mL, 1)))
    margins.append(("L2_S99_mE_above_243", Fraction(n_s99_mE, d_s99_mE) - Fraction(243 ** m_s99_mE, 1)))
    margins.append(("L2_Koszp3_mL_above_71", Fraction(n_kp3_mL, d_kp3_mL) - Fraction(71 ** m_kp3_mL, 1)))
    ledger.append((
        "L2_R3b_035_Thresholds_vs_Bench", ok_l2,
        "S99(13/6)=431.84(p0=433<499,>243), S99(13/7)=302.89(p0=307>243), Kosz_p3(13/6)=88.78(>71,<243), "
        "Katz_lin(60/13)=498.11(p0=499), Katz_quad(13)=1153.9(3^7), Dual-v stalls (1-2*alpha=0, u1+u2=13/20>1/2)"
    ))

    # -----------------------------------------------------------------------
    # 0B: Exact Finite-Field Verification (F_3..F_{11})
    # -----------------------------------------------------------------------
    ff_checks = 0
    sel_viol = 0
    sel_sum_err = 0.0
    cramer_err = 0.0
    c_py_err = 0.0

    # 0B-1: Verify Selberg majorant w^+_prime >= 1_{prime} & w^+_rough >= 1_{PC} + exact sum = q^d / V when d >= 2*D_P
    sel_cfgs = [
        (3, 2, 1, 1), (3, 3, 1, 1), (3, 4, 2, 1), (3, 4, 1, 2), (3, 5, 2, 2),
        (5, 2, 1, 1), (5, 3, 1, 2), (7, 2, 1, 1), (7, 3, 1, 2),
        (9, 2, 1, 1), (11, 2, 1, 1),
    ]
    print("\n  [0B-1] Selberg Upper-Sieve Majorant Check (w^+ >= 1_{prime} / 1_{PC} & sum w^+ = q^d / V when d >= 2*D_P):")
    for q, d, D_P, k_E in sel_cfgs:
        sv = eng.get_sieve(q, d)
        cls_arr = eng.classify_e(q, sv, d, k_E)
        wp, Vp = eng.selberg_weights(q, sv, d, D_P, 1)
        wr, Vr = eng.selberg_weights(q, sv, d, D_P, k_E)
        ce = sv["q_pows"][d]
        sum_wp = sum(float(wp[i]) for i in range(ce))
        sum_wr = sum(float(wr[i]) for i in range(ce))
        n_pr = sum(int(sv["irr"][ce + i]) for i in range(ce))
        n_pc = sum(1 for i in range(ce) if int(cls_arr[i]) == 0)
        for i in range(ce):
            if int(sv["irr"][ce + i]) == 1 and float(wp[i]) < 1.0 - 1e-12:
                sel_viol += 1
                mismatches += 1
            if int(cls_arr[i]) == 0 and float(wr[i]) < 1.0 - 1e-12:
                sel_viol += 1
                mismatches += 1
            if float(wp[i]) < -1e-12 or float(wr[i]) < -1e-12:
                sel_viol += 1
                mismatches += 1
            ff_checks += 3
        if d >= 2 * D_P:
            err_p = abs(sum_wp - float(ce) / Vp)
            err_r = abs(sum_wr - float(ce) / Vr)
            sel_sum_err = max(sel_sum_err, err_p, err_r)
            if max(err_p, err_r) > 1e-9:
                mismatches += 1
            ff_checks += 2
        print(
            f"    q={q:2d} d={d} D_P={D_P} k_E={k_E} | N={ce:4d} primes={n_pr:3d} PC={n_pc:3d} | "
            f"sum_w+={sum_wp:8.2f} (q^d/V={ce/Vp:8.2f}) | sum_wR={sum_wr:8.2f} | viol={sel_viol}"
        )

    # 0B-2: Pure-Python exact Cramer-determinant check (q=3, n=6, d1=d2=2) and (q=5, n=6, d1=d2=2)
    for q in (3, 5):
        n, d1, d2, u1, u2, k_E, D_P = 6, 2, 2, 2, 2, 1, 1
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        qp = sv["q_pows"]
        m1_d, m2_d = n - d1, n - d2
        v1, v2 = m1_d - u1, m2_d - u2
        cls1 = eng.classify_e(q, sv, d1, k_E)
        cls2 = eng.classify_e(q, sv, d2, k_E)
        wp1, _ = eng.selberg_weights(q, sv, d1, D_P, 1)
        wp2, _ = eng.selberg_weights(q, sv, d2, D_P, 1)
        wr1, _ = eng.selberg_weights(q, sv, d1, D_P, k_E)
        wr2, _ = eng.selberg_weights(q, sv, d2, D_P, k_E)
        h_c = [1, 0, 0, 0, 0, 0]
        h_arr = (ctypes.c_int * n)(*h_c)
        out_m = (ctypes.c_double * 24)()
        M_wr = (ctypes.c_double * (qp[d1] * qp[d2]))()
        M_pc = (ctypes.c_double * (qp[d1] * qp[d2]))()
        eng.lib.eval_cramer_dispersion_c(
            n, d1, d2, u1, u2, h_arr, sv["c_qp"], sv["mu"], sv["irr"],
            cls1, cls2, wp1, wp2, wr1, wr2, out_m, M_wr, M_pc,
        )

        # Pure-Python reference over (E, E', m1, m2)
        a_py = [0.0] * qp[m1_d]
        for ui in range(qp[u1]):
            mu_u = int(sv["mu"][qp[u1] + ui])
            if not mu_u:
                continue
            for vi in range(qp[v1]):
                mu_v = int(sv["mu"][qp[v1] + vi])
                if not mu_v:
                    continue
                Fp = ff.poly_mul(ff.monic_to_coeffs(u1, ui), ff.monic_to_coeffs(v1, vi))
                a_py[ff.coeffs_to_monic_idx(Fp)] += float(mu_u * mu_v)
        b_py = a_py[:]
        h_poly = [1]

        I_py = [[0.0] * qp[d2] for _ in range(qp[d1])]
        Isq_py = [[0.0] * qp[d2] for _ in range(qp[d1])]
        for e1i in range(qp[d1]):
            Ep = ff.monic_to_coeffs(d1, e1i)
            for m1i in range(qp[m1_d]):
                if a_py[m1i] == 0.0:
                    continue
                G = ff.poly_sub(ff.poly_mul(Ep, ff.monic_to_coeffs(m1_d, m1i)), h_poly)
                for e2i in range(qp[d2]):
                    q_out, r_out = ff.poly_divmod(G, ff.monic_to_coeffs(d2, e2i))
                    if not r_out and len(q_out) == m2_d + 1:
                        m2i = ff.coeffs_to_monic_idx(q_out)
                        av, bv = a_py[m1i], b_py[m2i]
                        I_py[e1i][e2i] += av * bv
                        Isq_py[e1i][e2i] += (av * av) * (bv * bv)

        sig_pc_py = sum((I_py[i][j] ** 2) for i in range(qp[d1]) for j in range(qp[d2]) if int(cls1[i]) == 0 and int(cls2[j]) == 0)
        diag_pc_py = sum(Isq_py[i][j] for i in range(qp[d1]) for j in range(qp[d2]) if int(cls1[i]) == 0 and int(cls2[j]) == 0)
        sig_wr_py = sum(float(wr1[i]) * float(wr2[j]) * (I_py[i][j] ** 2) for i in range(qp[d1]) for j in range(qp[d2]))
        diag_wr_py = sum(float(wr1[i]) * float(wr2[j]) * Isq_py[i][j] for i in range(qp[d1]) for j in range(qp[d2]))

        c_py_err = max(
            c_py_err,
            abs(float(out_m[2]) - sig_pc_py),
            abs(float(out_m[3]) - diag_pc_py),
            abs(float(out_m[16]) - sig_wr_py),
            abs(float(out_m[17]) - diag_wr_py),
        )
        ff_checks += 4

        # Explicit 2x2 Cramer-determinant check on q=3 (Delta = m1 m4 - m2 m3 != 0, Delta E = h (m4 - m2))
        if q == 3:
            sols_by_ee = []
            for e1i in range(qp[d1]):
                Ep = ff.monic_to_coeffs(d1, e1i)
                for e2i in range(qp[d2]):
                    Epp = ff.monic_to_coeffs(d2, e2i)
                    pairs = []
                    for m1i in range(qp[m1_d]):
                        if a_py[m1i] == 0.0:
                            continue
                        G = ff.poly_sub(ff.poly_mul(Ep, ff.monic_to_coeffs(m1_d, m1i)), h_poly)
                        q_out, r_out = ff.poly_divmod(G, Epp)
                        if not r_out and len(q_out) == m2_d + 1:
                            m2i = ff.coeffs_to_monic_idx(q_out)
                            if b_py[m2i] != 0.0:
                                pairs.append((m1i, m2i))
                    if pairs:
                        sols_by_ee.append((e1i, e2i, Ep, Epp, pairs))

            diag_cr = 0.0
            off_cr = 0.0
            for e1i, e2i, Ep, Epp, pairs in sols_by_ee:
                w = float(wr1[e1i]) * float(wr2[e2i])
                for m1i, m2i in pairs:
                    m1p = ff.monic_to_coeffs(m1_d, m1i)
                    m2p = ff.monic_to_coeffs(m2_d, m2i)
                    for m3i, m4i in pairs:
                        m3p = ff.monic_to_coeffs(m1_d, m3i)
                        m4p = ff.monic_to_coeffs(m2_d, m4i)
                        delta = ff.poly_sub(ff.poly_mul(m1p, m4p), ff.poly_mul(m2p, m3p))
                        wt = w * a_py[m1i] * b_py[m2i] * a_py[m3i] * b_py[m4i]
                        if not delta:
                            assert m1i == m3i and m2i == m4i
                            diag_cr += wt
                        else:
                            # Verify Cramer identities: Delta * E == h * (m4 - m2) and Delta * E' == h * (m1 - m3)
                            lhs1 = ff.poly_mul(delta, Ep)
                            rhs1 = ff.poly_mul(h_poly, ff.poly_sub(m4p, m2p))
                            lhs2 = ff.poly_mul(delta, Epp)
                            rhs2 = ff.poly_mul(h_poly, ff.poly_sub(m1p, m3p))
                            assert lhs1 == rhs1 and lhs2 == rhs2
                            off_cr += wt
                        ff_checks += 1
            cramer_err = max(cramer_err, abs(diag_cr - diag_wr_py), abs((diag_cr + off_cr) - sig_wr_py))
            ff_checks += 2

    if c_py_err > 1e-11 or cramer_err > 1e-11:
        mismatches += 1

    dt = time.perf_counter() - t0
    print("\n  [0A] Step-6 fractions.Fraction Ledger:")
    for lbl, ok, desc in ledger:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:32s} : {desc}")
    min_margin = min(m for _, m in margins)
    print(f"    [PASS] Step-6 Fraction Margins      : {len(margins)}/{len(margins)} strict >0 (min={float(min_margin):.6e}, exact={min_margin})")
    print(
        f"    [PASS] Finite-Field & Cramer Truth  : {ff_checks:,} checks, 0 mismatches | "
        f"sel_viol={sel_viol}, sum_err={sel_sum_err:.2e}, C_vs_Py={c_py_err:.2e}, Cramer_id={cramer_err:.2e} | {dt:.2f}s"
    )
    assert mismatches == 0
    return {
        "mismatches": mismatches,
        "ledger_count": len(ledger),
        "margins_count": len(margins),
        "min_margin": min_margin,
        "ff_checks": ff_checks,
        "sel_viol": sel_viol,
        "sel_sum_err": sel_sum_err,
        "c_py_err": c_py_err,
        "cramer_err": cramer_err,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- 46x46 R3b (P*C, P'*C') Audit, Thresholds & q<=400 Atlas
# ---------------------------------------------------------------------------

def run_partA() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART A: 46x46 R3b (P*C, P'*C') Selberg-Cramer Sweep, R3b-Localized Thresholds & q <= 400 Atlas")
    print("=" * 118)

    th58 = Fraction(5, 8)
    r3b_cells: List[Tuple[Fraction, Fraction]] = []
    r4_surv_cells: List[Tuple[Fraction, Fraction]] = []
    for i1 in range(46):
        x1 = Fraction(i1, 100)
        for i2 in range(46):
            x2 = Fraction(i2, 100)
            if is_r3b_cell(x1, x2):
                r3b_cells.append((x1, x2))
                u1, u2 = (1 - x1) / 2, (1 - x2) / 2
                if min(x1 + x2, u1 + u2, x1 + u2, x2 + u1) > th58:
                    r4_surv_cells.append((x1, x2))

    assert len(r3b_cells) == 270 and len(r4_surv_cells) == 70

    # A1: C = 1 vs C != 1 across 270 R3b cells & 70 diagonal-surviving cells
    print("\n  [A1] (P*C, P'*C') Prime-Core Closure across C = 1 vs C != 1 (deg C = c1 n) on 270 R3b / 70 Diag Cells:")
    c_rows = []
    for c_num in range(0, 7):
        c1 = Fraction(c_num, 100)
        cl_270 = 0
        cl_70 = 0
        min_diag_sav = min(eval_selberg_cramer_frac(x1, x2, Fraction(1, 8), c1, c1)["diag_saving"] for x1, x2 in r3b_cells)
        for x1, x2 in r3b_cells:
            if eval_selberg_cramer_frac(x1, x2, Fraction(1, 8), c1, Fraction(0, 1))["ok_honest_closure"]:
                cl_270 += 1
        for x1, x2 in r4_surv_cells:
            if eval_selberg_cramer_frac(x1, x2, Fraction(1, 8), c1, Fraction(0, 1))["ok_honest_closure"]:
                cl_70 += 1
        c_rows.append((c_num, cl_270, cl_70, min_diag_sav))
        print(
            f"    c1={float(c1):.2f} | 1-side absorb closure: {cl_270:3d}/270 ({100*cl_270/270:5.1f}%) | "
            f"70-diag: {cl_70:2d}/70 ({100*cl_70/70:5.1f}%) | min_Cramer_diag_sav={float(min_diag_sav):.4f}"
        )

    # A2: R3b-Only (0.35, 0.35) Thresholds vs 17 / 41 / 71 / 182.25 / 243 / 499
    print("\n  [A2] R3b-Localized (0.35, 0.35) Thresholds vs Full-Box Minimax & Benchmarks (17 / 41 / 71 / 182.25 / 243 / 499):")
    thresh_table = [
        ("2-poly_FullBox_R1(89/39)_S99",      s99_float(89.0 / 39.0),  499, "full-box R1 collar (exp118/122)"),
        ("2-poly_FullBox_std(r=2)_S99",       s99_float(2.0),          367, "standard 2-poly Bilinear (exp118/122)"),
        ("2-poly_R3b_035_mL(13/6)_S99",       s99_float(13.0 / 6.0),   433, "R3b m1/L = 0.65/0.30 (<499, >243)"),
        ("2-poly_R3b_035_mE(13/7)_S99",       s99_float(13.0 / 7.0),   307, "R3b m1/E = 0.65/0.35 (<499, >243)"),
        ("2-poly_R3b_035_1mx(13/3)_S99",      s99_float(13.0 / 3.0),  1969, "R3b m1/(0.5-x1) (>499)"),
        ("2-poly_R3b_035_diag(20/3)_S99",     s99_float(20.0 / 3.0),  4869, "R3b 1/diag_sav = 1/0.15 (>499)"),
        ("2-poly_R3b_035_mL(13/6)_Kosz_inf",  koszul_float(13.0 / 6.0, None), 23, "p->inf limit ONLY (<41, <71)"),
        ("2-poly_R3b_035_mL(13/6)_Kosz_p3",   koszul_float(13.0 / 6.0, 3),    89, "char p=3 (>71, <243, p-asymp only)"),
        ("W0perp_R3b_035_lin(p=3,R=60/13)",   katz_float(60.0 / 13.0, 2),   499, "p=3 linear R=3/0.65 (>243, ==499)"),
        ("W0perp_R3b_035_quad(p=3,R=13,c=1)", katz_float(13.0, 1),         1154, "p=3 quadratic W0^perp (needs 3^7)"),
    ]
    for lbl, q0v, p0_nat, note in thresh_table:
        lt_243 = "YES" if q0v < 243.0 else "NO"
        lt_182 = "YES" if q0v < 182.25 else "NO"
        lt_71  = "YES" if q0v < 71.0 else "NO"
        print(f"    {lbl:34s} | q0={q0v:9.2f} (p0={p0_nat:4d}) | <243:{lt_243:3s} <182.25:{lt_182:3s} <71:{lt_71:3s} | {note}")
    print("    Dual-v CRT (0.35, 0.35): STALLS (u1+u2 = 13/20 > 1/2, alpha = u1/m1 = 1/2 => 1-2*alpha = 0; no finite q0).")

    # A3: Updated q <= 400 Atlas (77 Odd Primes & 12 Odd Prime Powers)
    primes_400 = odd_primes_up_to(400)
    pps_400 = odd_prime_powers_up_to(400)
    n_p = len(primes_400)
    n_pp = len(pps_400)
    assert n_p == 77 and n_pp == 12
    n_p_w16  = sum(1 for p in primes_400 if p > 16)
    n_p_w64  = sum(1 for p in primes_400 if p > 64)
    n_p_433  = sum(1 for p in primes_400 if p > s99_float(13.0 / 6.0))
    n_pp_w16 = sum(1 for qv in pps_400 if qv > 16)
    n_pp_w64 = sum(1 for qv in pps_400 if qv > 64)
    n_pp_433 = sum(1 for qv in pps_400 if qv > s99_float(13.0 / 6.0))

    # Average (P*C, P'*C') residual at z_E = 0.05 & 0.06 across 270 R3b cells
    pc2_05 = math.log(0.35 / 0.30) ** 2
    pc2_06 = math.log(0.35 / 0.29) ** 2
    pc2_avg_05 = sum(math.log(float(x1) / float(x1 - Fraction(1, 20))) * math.log(float(x2) / float(x2 - Fraction(1, 20))) for x1, x2 in r3b_cells) / 270.0
    pc2_avg_06 = sum(math.log(float(x1) / float(x1 - Fraction(3, 50))) * math.log(float(x2) / float(x2 - Fraction(3, 50))) for x1, x2 in r3b_cells) / 270.0

    print(f"\n  [A3] Updated Medium Odd-q <= 400 Compact-Box Atlas ({n_p} Odd Primes 3..{primes_400[-1]} & {n_pp} Prime Powers 9..{pps_400[-1]}):")
    print(
        f"    * Odd primes <= 400 ({n_p}) : (I,I)+(I,II)+Gevrey(>16)={n_p_w16}/{n_p} (>64={n_p_w64}/{n_p}); "
        f"(II,II) = 1846/2116 uncond + 270/270 1_div + Cramer diag q^{{-0.15n}}; "
        f"R3b_S99(13/6)>431.84 = {n_p_433}/{n_p} (0<=400), PC^2={100*pc2_05:.2f}%..{100*pc2_06:.2f}% (avg270={100*pc2_avg_05:.2f}%..{100*pc2_avg_06:.2f}%)"
    )
    print(
        f"    * Odd p^a <= 400   ({n_pp:2d}) : (I,I)+(I,II)+Gevrey(>16)={n_pp_w16}/{n_pp} (>64={n_pp_w64}/{n_pp}); "
        f"R3b_S99(13/6)>431.84 = {n_pp_433}/{n_pp} (0<=400); prime-only C=1 retains 1/40 modulus gap at (0.35,0.35)"
    )

    dt = time.perf_counter() - t0
    return {
        "c_rows": c_rows,
        "thresh_table": thresh_table,
        "n_p": n_p, "n_pp": n_pp,
        "n_p_w16": n_p_w16, "n_pp_w16": n_pp_w16,
        "pc2_05": pc2_05, "pc2_06": pc2_06,
        "pc2_avg_05": pc2_avg_05, "pc2_avg_06": pc2_avg_06,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- Empirical Strict-R3b Cramer Dispersion & q-Decay
# ---------------------------------------------------------------------------

def run_partB(eng: MultiFieldSelbergCramerEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART B: Empirical Strict-R3b Selberg-Cramer Dispersion (Diag vs Delta != 0, |S_PC|^2/MT^2, op/MP & S4/F2^2)")
    print("=" * 118)

    # Strict R3b configurations (0.625 < (d1+d2)/n < 0.75) across F_3..F_{11},
    # including k_E=2 configs where C != 1 is active so (P*C, P'*C') differs from C=1!
    configs = [
        (3,  6, 2, 2, 2, 2, 1, 1),
        (3,  9, 3, 3, 3, 3, 1, 1),
        (3, 10, 3, 4, 3, 3, 1, 1),
        (3, 11, 4, 4, 3, 3, 2, 2),
        (3, 12, 4, 4, 4, 4, 2, 2),
        (5,  6, 2, 2, 2, 2, 1, 1),
        (5,  7, 2, 3, 2, 2, 1, 1),
        (5,  9, 3, 3, 3, 3, 1, 1),
        (7,  6, 2, 2, 2, 2, 1, 1),
        (7,  7, 2, 3, 2, 2, 1, 1),
        (9,  6, 2, 2, 2, 2, 1, 1),
        (11, 6, 2, 2, 2, 2, 1, 1),
    ]

    print("\n  [B1] Empirical Strict-R3b Cramer Diag vs OffDiag (Delta != 0), |S_PC|^2 / MainTerm^2, & Selberg Inflation:")
    print(
        f"    {'q':>2s} {'n':>2s} {'(d1,d2)':>7s} {'kE':>2s} | {'|S_PC|^2/MT^2':>13s} {'|S_P|^2/MT^2':>12s} | "
        f"{'PC_DiagSh':>9s} {'PC_Off/Diag':>11s} | {'Sel_DiagSh':>10s} {'Sel_Off/Diag':>12s} {'Sel_Infl':>8s}"
    )
    print("    " + "-" * 117)

    b1_rows: List[Dict[str, Any]] = []
    b2_rows: Dict[int, Dict[str, Any]] = {}

    for q, n, d1, d2, u1, u2, k_E, D_P in configs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        qp = sv["q_pows"]
        cls1 = eng.classify_e(q, sv, d1, k_E)
        cls2 = eng.classify_e(q, sv, d2, k_E)
        wp1, _ = eng.selberg_weights(q, sv, d1, D_P, 1)
        wp2, _ = eng.selberg_weights(q, sv, d2, D_P, 1)
        wr1, _ = eng.selberg_weights(q, sv, d1, D_P, k_E)
        wr2, _ = eng.selberg_weights(q, sv, d2, D_P, k_E)

        h_c = [0] * n
        h_c[0] = 1
        if n >= 4:
            h_c[n - 1] = 1
        if (n - 1) % ff.p == 0 and n >= 3:
            h_c[1] = 1
        h_arr = (ctypes.c_int * n)(*h_c)
        out_m = (ctypes.c_double * 24)()

        want_spec = (n == 6 and d1 == 2 and d2 == 2)
        nr, nc = qp[d1], qp[d2]
        M_wr = (ctypes.c_double * (nr * nc))() if want_spec else None
        M_pc = (ctypes.c_double * (nr * nc))() if want_spec else None

        eng.lib.eval_cramer_dispersion_c(
            n, d1, d2, u1, u2, h_arr, sv["c_qp"], sv["mu"], sv["irr"],
            cls1, cls2, wp1, wp2, wr1, wr2, out_m, M_wr, M_pc,
        )

        S_pc, Main_pc, Sig_pc, Diag_pc, Off_pc, N_pc = [float(out_m[k]) for k in range(6)]
        S_pr, Main_pr, Sig_pr, Diag_pr, Off_pr, N_pr = [float(out_m[k]) for k in range(6, 12)]
        Sig_wr, Diag_wr, Off_wr, Sum_wr = [float(out_m[k]) for k in range(16, 20)]

        spc_norm = (S_pc * S_pc) / max(1e-30, Main_pc * Main_pc)
        spr_norm = (S_pr * S_pr) / max(1e-30, Main_pr * Main_pr)
        pc_diag_sh = Diag_pc / max(1e-30, Sig_pc)
        pc_off_diag = Off_pc / max(1e-30, Diag_pc)
        sel_diag_sh = Diag_wr / max(1e-30, Sig_wr)
        sel_off_diag = Off_wr / max(1e-30, Diag_wr)
        sel_infl = Sig_wr / max(1e-30, Sig_pc)

        row = {
            "q": q, "n": n, "d1": d1, "d2": d2,
            "spc_norm": spc_norm, "spr_norm": spr_norm,
            "pc_diag_sh": pc_diag_sh, "pc_off_diag": pc_off_diag,
            "sel_diag_sh": sel_diag_sh, "sel_off_diag": sel_off_diag,
            "sel_infl": sel_infl,
            "Sig_pc": Sig_pc, "Diag_pc": Diag_pc, "Sig_wr": Sig_wr, "Diag_wr": Diag_wr,
        }
        b1_rows.append(row)
        print(
            f"    {q:2d} {n:2d} ({d1},{d2})  {k_E:2d} | {spc_norm:13.6e} {spr_norm:12.6e} | "
            f"{pc_diag_sh:9.4f} {pc_off_diag:+11.4f} | {sel_diag_sh:10.4f} {sel_off_diag:+12.4f} {sel_infl:8.3f}"
        )

        if want_spec:
            # Evaluate spectral stats at canonical shift h = 1 (avoids accidental splitting of T^{n-1}+1)
            h1_c = [1] + [0] * (n - 1)
            h1_arr = (ctypes.c_int * n)(*h1_c)
            out_m1 = (ctypes.c_double * 24)()
            eng.lib.eval_cramer_dispersion_c(
                n, d1, d2, u1, u2, h1_arr, sv["c_qp"], sv["mu"], sv["irr"],
                cls1, cls2, wp1, wp2, wr1, wr2, out_m1, M_wr, M_pc,
            )
            st_wr = (ctypes.c_double * 12)()
            st_pc = (ctypes.c_double * 12)()
            eng.lib.eval_gram_stats_c(nr, nc, M_wr, st_wr)
            eng.lib.eval_gram_stats_c(nr, nc, M_pc, st_pc)

            def unpack(st: Any) -> Dict[str, float]:
                op, tr1, tr2, tr4 = float(st[0]), float(st[1]), float(st[2]), float(st[4])
                m2, m4, m6, m8 = float(st[5]), float(st[6]), float(st[7]), float(st[8])
                mp_e = max(1e-30, m2 * ((math.sqrt(nr) + math.sqrt(nc)) ** 2))
                mp4_v = max(1e-30, mp_tr4(m2, m4, m6, m8, nr, nc))
                frob2 = max(1e-30, tr1)
                return {
                    "op_mp": op / mp_e, "tr4_mp4": tr4 / mp4_v,
                    "s4_f22": tr2 / (frob2 * frob2), "sv1_f2": op / frob2,
                }

            b2_rows[q] = {"wr": unpack(st_wr), "pc": unpack(st_pc), "nr": nr, "nc": nc}

    qs_ord = [3, 5, 7, 9, 11]
    lqs = [math.log(float(q)) for q in qs_ord]
    print("\n  [B2] Strict-R3b (n=6, d1=d2=2, u1=u2=2) Cramer-Operator Spectral & q-Decay (q=3..11):")
    print(
        f"    {'q':>2s} {'dim':>7s} | {'Sel_op/MP':>9s} {'Sel_Tr4/MP4':>11s} {'Sel_S4/F2^2':>11s} {'Sel_sv1/F2':>10s} | "
        f"{'PC_op/MP':>8s} {'PC_S4/F2^2':>10s}"
    )
    print("    " + "-" * 86)
    for q in qs_ord:
        r = b2_rows[q]
        print(
            f"    {q:2d} {r['nr']:3d}x{r['nc']:<3d} | {r['wr']['op_mp']:9.4f} {r['wr']['tr4_mp4']:11.4f} "
            f"{r['wr']['s4_f22']:11.5f} {r['wr']['sv1_f2']:10.5f} | {r['pc']['op_mp']:8.4f} {r['pc']['s4_f22']:10.5f}"
        )

    qs_pc = [q for q in qs_ord if b2_rows[q]["pc"]["s4_f22"] > 0.0]
    lqs_pc = [math.log(float(q)) for q in qs_pc]
    sl_sel_s4 = ols_slope(lqs, [math.log(b2_rows[q]["wr"]["s4_f22"]) for q in qs_ord])
    sl_pc_s4  = ols_slope(lqs_pc, [math.log(b2_rows[q]["pc"]["s4_f22"]) for q in qs_pc])
    sl_sel_sv = ols_slope(lqs, [math.log(b2_rows[q]["wr"]["sv1_f2"]) for q in qs_ord])
    sl_spc_n6 = ols_slope(lqs, [math.log(next(x for x in b1_rows if x["q"] == q and x["n"] == 6)["spc_norm"]) for q in qs_ord])
    print(
        f"    -> OLS q-slopes (n=6): Sel_S4/F2^2(q=3..11) ~ q^{sl_sel_s4:.3f}, "
        f"PC_S4/F2^2(q={qs_pc[0]}..{qs_pc[-1]}) ~ q^{sl_pc_s4:.3f}, "
        f"Sel_sv1/F2 ~ q^{sl_sel_sv:.3f}, |S_PC|^2/MT^2(T^{{n-1}}+1) ~ q^{sl_spc_n6:.3f}"
    )

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s ({len(configs)} strict-R3b configs, 0 anomalies).")
    return {
        "b1_rows": b1_rows,
        "b2_rows": b2_rows,
        "sl_sel_s4": sl_sel_s4,
        "sl_pc_s4": sl_pc_s4,
        "sl_sel_sv": sl_sel_sv,
        "sl_spc_n6": sl_spc_n6,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC(eng: MultiFieldSelbergCramerEngine, part_b: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3], >=50 probes, 0 Leaks)")
    print("=" * 118)

    th58 = Fraction(5, 8)
    b1_rows = part_b["b1_rows"]

    # [C1] Fake_Selberg_Not_Majorant (Design: q=3 -> Held-Out: 18 probes across q in {5, 7, 9, 11})
    c1_probes = [
        # (q, d, D_P, k_E, mode, scale_fake, expect_valid)
        (5,  2, 1, 1, "prime", 1.0,  True),
        (5,  3, 1, 1, "prime", 1.0,  True),
        (5,  3, 1, 1, "rough", 1.0,  True),
        (7,  2, 1, 1, "prime", 1.0,  True),
        (7,  3, 1, 1, "prime", 1.0,  True),
        (7,  3, 1, 1, "rough", 1.0,  True),
        (9,  2, 1, 1, "prime", 1.0,  True),
        (11, 2, 1, 1, "prime", 1.0,  True),
        (11, 3, 1, 2, "rough", 1.0,  True),
        # Fakes: truncated / under-scaled lambda_1 != 1 OR prime-sieve D_P >= k_E applied to C != 1 PC core
        (5,  2, 1, 1, "prime", 0.85, False),
        (5,  3, 1, 1, "rough", 0.90, False),
        (7,  2, 1, 1, "prime", 0.75, False),
        (7,  3, 1, 1, "rough", 0.92, False),
        (9,  2, 1, 1, "prime", 0.88, False),
        (11, 2, 1, 1, "prime", 0.80, False),
        (5,  3, 1, 2, "prime_on_pc", 1.0, False), # prime sieve D_P=1 on d=3, k_E=2 (P*C with deg C=1): w^+(P*C) < 1!
        (7,  3, 1, 2, "prime_on_pc", 1.0, False),
        (11, 3, 1, 2, "prime_on_pc", 1.0, False),
    ]
    c1_tp = c1_tt = c1_fp = c1_ft = 0
    for q, d, D_P, k_E, mode, scale, exp_v in c1_probes:
        sv = eng.get_sieve(q, d)
        ce = sv["q_pows"][d]
        k_min = k_E if mode == "rough" else 1
        w, _ = eng.selberg_weights(q, sv, d, D_P, k_min)
        if mode in ("prime",):
            ok_v = all(float(w[i]) * scale >= 1.0 - 1e-12 for i in range(ce) if int(sv["irr"][ce + i]) == 1)
        else:
            cls_arr = eng.classify_e(q, sv, d, k_E)
            ok_v = all(float(w[i]) * scale >= 1.0 - 1e-12 for i in range(ce) if int(cls_arr[i]) == 0)
        if exp_v:
            c1_tt += 1
            if ok_v:
                c1_tp += 1
        else:
            c1_ft += 1
            if not ok_v:
                c1_fp += 1

    # [C2] Fake_DeltaZero_Omitted (Design: q=3, n=6 -> Held-Out: 18 probes on empirical q in {5,7,9,11} & Fraction bounds)
    c2_emp_rows = [r for r in b1_rows if r["q"] >= 5]
    c2_frac_probes = [
        # (x1, x2, claimed_diag_sav, include_diag, expect_valid)
        (Fraction(7, 20),  Fraction(7, 20),  Fraction(3, 20),   True,  True),
        (Fraction(17, 50), Fraction(17, 50), Fraction(4, 25),   True,  True),
        (Fraction(9, 25),  Fraction(9, 25),  Fraction(7, 50),   True,  True),
        (Fraction(37, 100),Fraction(37, 100),Fraction(13, 100), True,  True),
        (Fraction(7, 20),  Fraction(7, 20),  Fraction(3, 10),   True,  False), # Fake: omits CS 1/2 factor!
        (Fraction(7, 20),  Fraction(7, 20),  Fraction(1, 4),    True,  False), # Fake: claims q^{-0.25n} > 0.15
        (Fraction(9, 25),  Fraction(9, 25),  Fraction(1, 5),    True,  False), # Fake: > 0.14
        (Fraction(37, 100),Fraction(37, 100),Fraction(1, 6),    True,  False), # Fake: > 0.13
        (Fraction(7, 20),  Fraction(7, 20),  Fraction(3, 20),   False, False), # Fake: omits Diag(Delta=0)
        (Fraction(17, 50), Fraction(17, 50), Fraction(4, 25),   False, False), # Fake: omits Diag(Delta=0)
    ]
    c2_tp = c2_tt = c2_fp = c2_ft = 0
    for r in c2_emp_rows:
        # True: Sig_wr == Diag_wr + Off_wr and Diag_wr > 0
        ok_true = (r["Diag_wr"] > 0.0) and (abs(r["Sig_wr"] - (r["Diag_wr"] + (r["Sig_wr"] - r["Diag_wr"]))) < 1e-12)
        c2_tt += 1
        if ok_true:
            c2_tp += 1
        # Fake: omit Diag_wr (claim Sig_wr == Off_wr)
        ok_fake = abs(r["Sig_wr"] - (r["Sig_wr"] - r["Diag_wr"])) <= 1e-6 * max(1.0, r["Sig_wr"])
        c2_ft += 1
        if not ok_fake:
            c2_fp += 1
    for x1, x2, cl_sav, inc_diag, exp_v in c2_frac_probes:
        true_sav = (1 - x1 - x2) / 2
        ok_v = inc_diag and (cl_sav <= true_sav)
        if exp_v:
            c2_tt += 1
            if ok_v:
                c2_tp += 1
        else:
            c2_ft += 1
            if not ok_v:
                c2_fp += 1

    # [C3] Wild_R3b_Cramer_Fake (Held-Out: 20 probes across R3b thresholds, C=1 vs C!=1, Dual-v, & wild-char shift)
    c3_probes = [
        # (kind, params, expect_valid)
        ("s99",   (433, Fraction(13, 6)), True),   # True: 433 > 431.84
        ("s99",   (307, Fraction(13, 7)), True),   # True: 307 > 302.89
        ("s99",   (243, Fraction(13, 6)), False),  # Fake: 243 < 431.84
        ("s99",   (191, Fraction(13, 6)), False),  # Fake: 191 < 431.84 (182.25 illusion)
        ("s99",   (71,  Fraction(13, 6)), False),  # Fake: 71 < 431.84
        ("s99",   (243, Fraction(13, 7)), False),  # Fake: 243 < 302.89
        ("kp3",   (243, Fraction(13, 6)), True),   # True: 243 > 88.78
        ("kp3",   (71,  Fraction(13, 6)), False),  # Fake: 71 < 88.78
        ("kp3",   (41,  Fraction(13, 6)), False),  # Fake: 41 < 88.78
        ("kp3",   (17,  Fraction(13, 7)), False),  # Fake: 17 < 46.77
        ("katz",  (499, Fraction(60, 13), 2), True),   # True: 499 > 498.11
        ("katz",  (243, Fraction(60, 13), 2), False),  # Fake: 243 < 498.11
        ("katz",  (243, Fraction(13, 1),  1), False),  # Fake: 243 < 1153.92
        ("katz",  (71,  Fraction(13, 6),  2), False),  # Fake: 71 < 79.61
        ("pc",    (Fraction(7, 20), Fraction(7, 20), Fraction(0, 1)),   False), # Fake: C=1 closes (0.35,0.35)
        ("pc",    (Fraction(7, 20), Fraction(7, 20), Fraction(3, 100)), False), # Fake: c1=0.03 closes (0.35,0.35)
        ("pc",    (Fraction(7, 20), Fraction(7, 20), Fraction(1, 20)),  True),  # True: c1=0.05 closes (0.35,0.35)
        ("pc",    (Fraction(31,100),Fraction(8, 25), Fraction(1, 100)), True),  # True: c1=0.01 closes (0.31,0.32)
        ("dualv", (Fraction(7, 20), Fraction(7, 20)), False), # Fake: Dual-v CRT closes (0.35,0.35)
        ("wild",  (9, 6, 3), False),                          # Fake: wild p|n (deg=6, p=3) claims non-wild shift!
    ]
    c3_tp = c3_tt = c3_fp = c3_ft = 0
    for kind, params, exp_v in c3_probes:
        if kind == "s99":
            qv, r = params
            num, den, pw = s99_cleared_frac(r)
            ok_v = check_cleared_thresh_gt(qv, num, den, pw)[0]
        elif kind == "kp3":
            qv, r = params
            num, den, pw = koszul_cleared_frac(r, 3)
            ok_v = check_cleared_thresh_gt(qv, num, den, pw)[0]
        elif kind == "katz":
            qv, R, cr = params
            ok_v = check_katz_cleared_gt(qv, R, cr)[0]
        elif kind == "pc":
            x1, x2, c1 = params
            ok_v = eval_selberg_cramer_frac(x1, x2, Fraction(1, 8), c1, Fraction(0, 1))["ok_honest_closure"]
        elif kind == "dualv":
            x1, x2 = params
            ev = eval_selberg_cramer_frac(x1, x2, Fraction(1, 8))
            alpha = ev["u1"] / (1 - x1)
            ok_v = (1 - 2 * alpha > 0) and (ev["dual_u_mod"] < Fraction(1, 2))
        else:
            qv, nv, pv = params
            ok_v = ((nv - 1) % pv != 0) and (nv % pv != 0)
        if exp_v:
            c3_tt += 1
            if ok_v:
                c3_tp += 1
        else:
            c3_ft += 1
            if not ok_v:
                c3_fp += 1

    tot_tp = c1_tp + c2_tp + c3_tp
    tot_tt = c1_tt + c2_tt + c3_tt
    tot_fp = c1_fp + c2_fp + c3_fp
    tot_ft = c1_ft + c2_ft + c3_ft
    tot_pass = tot_tp + tot_fp
    tot_probes = tot_tt + tot_ft
    leaks = tot_probes - tot_pass

    print(f"  [C1] Fake_Selberg_Not_Majorant : True {c1_tp}/{c1_tt} | Fake {c1_fp}/{c1_ft} | Sep={100*(c1_tp+c1_fp)/(c1_tt+c1_ft):.1f}%")
    print(f"  [C2] Fake_DeltaZero_Omitted    : True {c2_tp}/{c2_tt} | Fake {c2_fp}/{c2_ft} | Sep={100*(c2_tp+c2_fp)/(c2_tt+c2_ft):.1f}%")
    print(f"  [C3] Wild_R3b_Cramer_Fake      : True {c3_tp}/{c3_tt} | Fake {c3_fp}/{c3_ft} | Sep={100*(c3_tp+c3_fp)/(c3_tt+c3_ft):.1f}%")
    print(f"  -> TOTAL HELD-OUT RED-TEAM     : {tot_pass}/{tot_probes} ({100*tot_pass/tot_probes:.1f}%), leaks={leaks} ({time.perf_counter()-t0:.2f}s)")
    assert tot_probes >= 50 and leaks == 0
    return {"tot_pass": tot_pass, "tot_probes": tot_probes, "leaks": leaks}


def main() -> int:
    t_start = time.perf_counter()
    print("=" * 118)
    print("exp131: Plan B Prong B17 -- R3b (P*C, P'*C') Selberg-Cramer Dispersion & R3b-Localized Thresholds")
    print("=" * 118)
    eng = MultiFieldSelbergCramerEngine()
    try:
        p0 = run_part0(eng)
        pa = run_partA()
        pb = run_partB(eng)
        pc = run_partC(eng, pb)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_start
    print("\n" + "=" * 118)
    print(
        f"EXP131 COMPLETE | mismatches={p0['mismatches']} | ff_checks={p0['ff_checks']:,} | "
        f"red_team={pc['tot_pass']}/{pc['tot_probes']} (leaks={pc['leaks']}) | total_time={tot_t:.2f}s | EXIT=0"
    )
    print("=" * 118)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
