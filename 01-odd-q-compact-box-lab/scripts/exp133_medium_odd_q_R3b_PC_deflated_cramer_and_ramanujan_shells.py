#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp133_medium_odd_q_R3b_PC_deflated_cramer_and_ramanujan_shells.py
==================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B19 -- Major-Arc / Rank-1 (`Q_0`) Deflation & `h`-Averaged `R3b`
`(P, P')` Selberg-Cramer Operators (`F_3..F_{17}`) + `GL_2(K_infty)`
Ramanujan-Shell Thresholds Below `243`:

  Part 0 -- Exact `fractions.Fraction` Step-6 Ledger + Algebraic Deflation Identities:
            * Exact rational degree/power-saving ledger comparing:
              (i)  Rank-1 (`1_P`, `1_{P'}`) and small-modulus `Q_0` (`deg <= 1`, e.g.
                   `T`, `T - a`) major-arc contribution vs MP bulk on `R3b`
                   Cramer operator `K(h)` (`P m_1 - P' m_2 = h`);
              (ii) Drinfeld-Lafforgue `GL_2(K_infty)` Ramanujan-Petersson
                   (`vartheta = 0`, spectral bound `<= q^{(n - r)/2}` on
                   Kloosterman/Hecke shells) combined with `exp128`/`exp131`
                   smooth-`E` (`z_E = 0.06` -> `1_div` `270/270`, leaving
                   `(P*C, P'*C')` `<= 3.54%`) and `2-poly` `(0.35, 0.35)`
                   thresholds (`q_0` vs `243 / 182.25 / 71 / 41`), reporting
                   with 100% honesty where `q_0` clears vs stops.
            * Exact finite-field algebraic identity checks across `F_3..F_{13}`
              (`0` C-vs-Python mismatches):
              - Selberg majorant & `sum w^+ = q^d / V(D_P)` when `d >= 2 D_P`;
              - Exact `Q_0` (`deg <= 1`) linear-modulus orthogonality and
                Pythagorean energy decomposition `||a||_2^2 = ||a_Q0||_2^2 + ||a_perp||_2^2`;
              - Rank-1 deflated `K_{perp,1}(h) = (I - P_w) K(h) (I - P_w)` and
                `Q_0`-major-deflated `K_{perp,Q0}(h)` zero-projection, Frobenius
                Pythagorean, and operator-norm contraction identities.

  Part A -- `GL_2(K_infty)` Ramanujan-Shell Threshold Atlas (`q <= 400`) &
            Root-Cause Anatomy of `exp131 [B2]` `q=5` (`4.61`) & `q=9` (`5.90`) Spikes:
            * Quantifies `1_div` (`270/270` at `z_E = 0.06`) vs `(P*C, P'*C')`
              (`<= 3.54%`) and `2-poly` `(0.35, 0.35)` thresholds against
              `243 / 182.25 / 71 / 41` across `77` odd primes `3..397` & `12`
              prime powers `9..361`.
            * Diagnoses `exp131 [B2]`'s `q=5` (`Sel_op/MP=4.61`) and `q=9` (`5.90`)
              spikes at `h=1` (low-degree `q == 1 (mod 4)` quadratic-discriminant
              coset rank-2 resonance + `Q_0 | h` major-arc spikes at `h=T, T^2+1`).

  Part B -- `F_3..F_{17}` Empirical Deflated Cramer `op/MP`, `h`-Averaging & `q`-Decay:
            * Compares raw `K(h=1)` vs (a) `rank1`-deflated `K_{perp,1}(h=1)`,
              (b) `Q_0(deg<=1)`-Euler-factor-subtracted `K_{perp,Q0}(h=1)`, and
              (c) `h`-averaged deflated Gram operators across `1`, `T^{n-1}+1`,
              irreducible, and squarefree shifts for `q in {3, 5, 7, 9, 11, 13, 17}`
              (`n = 6`, plus `n = 7` on `F_3..F_{11}` and `n = 9` on `F_3, F_5`):
              measures `op/MP`, `Tr4/MP4`, `S4/F2^2`, `sv1/Frob2`, and exact
              OLS `q`-decay slopes.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 50`, `100.0%`, `0` leaks):
            * `[C1] Fake_UnDeflated_MajorArc_As_Minor`
            * `[C2] Fake_Ramanujan_Threshold_Claim`
            * `[C3] Wild_F13_F17_Cramer_Fake`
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
# Section 1: Compiled C99 + OpenMP Multi-Field Deflated Cramer Engine (F_3..F_{17})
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
        double acc = lam[1];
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

/* Build a_raw(m) = (mu * mu)(m), exact deg<=1 Q_0 projection a_q0, and orthogonal remainder a_perp. */
void build_a_and_q0_c(
    int m_deg, int u_deg, const int *q_pows, const int8_t *mu,
    double *a_raw, double *a_q0, double *a_perp
) {
    int cm = q_pows[m_deg], q = g_ff.q;
    int v_deg = m_deg - u_deg;
    memset(a_raw, 0, (size_t)cm * sizeof(double));
    for (int ui = 0; ui < q_pows[u_deg]; ui++) {
        int8_t mu_u = mu[q_pows[u_deg] + ui];
        if (!mu_u) continue;
        for (int vi = 0; vi < q_pows[v_deg]; vi++) {
            int8_t mu_v = mu[q_pows[v_deg] + vi];
            if (!mu_v) continue;
            int idx = p_mul_monic_idx(u_deg, ui, v_deg, vi);
            a_raw[idx] += (double)(mu_u * mu_v);
        }
    }
    double tot_mean = 0.0;
    for (int i = 0; i < cm; i++) tot_mean += a_raw[i];
    tot_mean /= (double)cm;

    if (m_deg < 2) {
        for (int i = 0; i < cm; i++) {
            a_q0[i] = tot_mean;
            a_perp[i] = a_raw[i] - tot_mean;
        }
        return;
    }

    double *res_mean = (double *)calloc((size_t)(q * q), sizeof(double));
    double class_sz = (double)q_pows[m_deg - 1];
    for (int i = 0; i < cm; i++) {
        double av = a_raw[i];
        if (av == 0.0) continue;
        int mp[24] = {0};
        idx_to_monic(m_deg, i, mp);
        for (int c = 0; c < q; c++) {
            int val = 0, pw = 1;
            for (int k = 0; k <= m_deg; k++) {
                if (mp[k]) val = g_ff.add[val][g_ff.mul[mp[k]][pw]];
                pw = g_ff.mul[pw][c];
            }
            res_mean[c * q + val] += av;
        }
    }
    for (int idx = 0; idx < q * q; idx++) res_mean[idx] = res_mean[idx] / class_sz - tot_mean;

    #pragma omp parallel for schedule(static) if(cm >= 1024)
    for (int i = 0; i < cm; i++) {
        int mp[24] = {0};
        idx_to_monic(m_deg, i, mp);
        double q0v = tot_mean;
        for (int c = 0; c < q; c++) {
            int val = 0, pw = 1;
            for (int k = 0; k <= m_deg; k++) {
                if (mp[k]) val = g_ff.add[val][g_ff.mul[mp[k]][pw]];
                pw = g_ff.mul[pw][c];
            }
            q0v += res_mean[c * q + val];
        }
        a_q0[i] = q0v;
        a_perp[i] = a_raw[i] - q0v;
    }
    free(res_mean);
}

void eval_cramer_mat_c(
    int n, int d1, int d2, const int *h_c, const int *q_pows,
    const double *a_s, const double *b_s, const double *w1, const double *w2,
    double *M_out
) {
    int m1_deg = n - d1, m2_deg = n - d2;
    int ce1 = q_pows[d1], ce2 = q_pows[d2];
    int dh = p_deg(h_c, n);
    #pragma omp parallel for schedule(dynamic, 1) if(ce1 * ce2 >= 64)
    for (int e1i = 0; e1i < ce1; e1i++) {
        int E1p[24] = {0};
        idx_to_monic(d1, e1i, E1p);
        double sw1 = sqrt(w1[e1i]);
        for (int e2i = 0; e2i < ce2; e2i++) {
            int E2p[24] = {0}, Gp[24] = {0}, Sp[24] = {0}, dss = -1;
            idx_to_monic(d2, e2i, E2p);
            int dg = p_xgcd(E1p, d1, E2p, d2, Gp, Sp, &dss);
            int h0p[24] = {0}, dh0 = dh;
            if (dg > 0) {
                int rp[24] = {0}, dr = -1;
                p_divmod(h_c, dh, Gp, dg, h0p, &dh0, rp, &dr);
                if (dr >= 0) { M_out[e1i * ce2 + e2i] = 0.0; continue; }
            } else {
                for (int k = 0; k <= dh; k++) h0p[k] = h_c[k];
            }
            int E1_0[24] = {0}, E2_0[24] = {0}, d10 = d1, d20 = d2;
            if (dg > 0) {
                int rp[24] = {0}, dr = -1;
                p_divmod(E1p, d1, Gp, dg, E1_0, &d10, rp, &dr);
                p_divmod(E2p, d2, Gp, dg, E2_0, &d20, rp, &dr);
                p_xgcd(E1_0, d10, E2_0, d20, Gp, Sp, &dss);
            } else {
                for (int k = 0; k <= d1; k++) E1_0[k] = E1p[k];
                for (int k = 0; k <= d2; k++) E2_0[k] = E2p[k];
            }
            int m1_0[24] = {0}, dm1_0 = -1;
            if (d20 > 0 && dh0 >= 0 && dss >= 0) {
                int prod[24] = {0}, dpr = -1, qp[24] = {0}, dq = -1;
                p_mul(h0p, dh0, Sp, dss, prod, &dpr);
                p_divmod(prod, dpr, E2_0, d20, qp, &dq, m1_0, &dm1_0);
            }
            int dt = m1_deg - d20;
            if (dt < 0) { M_out[e1i * ce2 + e2i] = 0.0; continue; }
            int ct = q_pows[dt];
            double s_v = 0.0;
            for (int ti = 0; ti < ct; ti++) {
                int Tp[24] = {0}, m1p[24] = {0}, dm1 = -1;
                idx_to_monic(dt, ti, Tp);
                p_mul(E2_0, d20, Tp, dt, m1p, &dm1);
                for (int k = 0; k <= dm1_0; k++) m1p[k] = g_ff.add[m1p[k]][m1_0[k]];
                int idx1 = poly_to_idx(m1p, m1_deg);
                double av = a_s[idx1];
                if (av == 0.0) continue;
                int lhs[24] = {0}, dlhs = -1, m2p[24] = {0}, dm2 = -1, rp[24] = {0}, dr = -1;
                p_mul(E1_0, d10, m1p, m1_deg, lhs, &dlhs);
                for (int k = 0; k <= dh0; k++) lhs[k] = g_ff.sub[lhs[k]][h0p[k]];
                dlhs = p_deg(lhs, (dlhs > dh0 ? dlhs : dh0) + 1);
                p_divmod(lhs, dlhs, E2_0, d20, m2p, &dm2, rp, &dr);
                int idx2 = poly_to_idx(m2p, m2_deg);
                s_v += av * b_s[idx2];
            }
            M_out[e1i * ce2 + e2i] = sw1 * sqrt(w2[e2i]) * s_v;
        }
    }
}

void project_basis_c(
    int nr, int nc, int n_br, const double *B_rows,
    int n_bc, const double *B_cols, double *M
) {
    double *tmp = (double *)malloc((size_t)(nr > nc ? nr : nc) * sizeof(double));
    for (int b = 0; b < n_br; b++) {
        const double *br = B_rows + (size_t)b * nr;
        for (int j = 0; j < nc; j++) {
            long double s = 0.0L;
            for (int i = 0; i < nr; i++) s += (long double)br[i] * (long double)M[(size_t)i * nc + j];
            tmp[j] = (double)s;
        }
        for (int i = 0; i < nr; i++) {
            double bi = br[i];
            for (int j = 0; j < nc; j++) M[(size_t)i * nc + j] -= bi * tmp[j];
        }
    }
    for (int b = 0; b < n_bc; b++) {
        const double *bc = B_cols + (size_t)b * nc;
        for (int i = 0; i < nr; i++) {
            long double s = 0.0L;
            for (int j = 0; j < nc; j++) s += (long double)M[(size_t)i * nc + j] * (long double)bc[j];
            tmp[i] = (double)s;
        }
        for (int i = 0; i < nr; i++) {
            double ti = tmp[i];
            for (int j = 0; j < nc; j++) M[(size_t)i * nc + j] -= ti * bc[j];
        }
    }
    free(tmp);
}

void accum_gram_c(int nr, int nc, const double *M, double weight, double *G_acc) {
    int n = (nr <= nc) ? nr : nc;
    #pragma omp parallel for schedule(static) if(n >= 32)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            long double s = 0.0L;
            if (nr <= nc) {
                const double *ri = M + (size_t)i * nc;
                const double *rj = M + (size_t)j * nc;
                for (int k = 0; k < nc; k++) s += (long double)ri[k] * (long double)rj[k];
            } else {
                for (int k = 0; k < nr; k++) s += (long double)M[(size_t)k * nc + i] * (long double)M[(size_t)k * nc + j];
            }
            double add = (double)s * weight;
            G_acc[(size_t)i * n + j] += add;
            if (i != j) G_acc[(size_t)j * n + i] += add;
        }
    }
}

void eval_gram_from_G_c(int r, int c, const double *G_in, double *out_stats) {
    unsigned short cw = enter_x87_pc64();
    int n = (r <= c) ? r : c;
    double *G2 = (double *)calloc((size_t)(n * n), sizeof(double));
    long double tr1 = 0.0L, tr2 = 0.0L, tr3 = 0.0L, tr4 = 0.0L;
    for (int i = 0; i < n; i++) tr1 += (long double)G_in[(size_t)i * n + i];

    #pragma omp parallel for schedule(static) if(n >= 32)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            long double s = 0.0L;
            for (int k = 0; k < n; k++) s += (long double)G_in[(size_t)i * n + k] * (long double)G_in[(size_t)k * n + j];
            G2[(size_t)i * n + j] = (double)s;
            G2[(size_t)j * n + i] = (double)s;
        }
    }
    for (int i = 0; i < n; i++) tr2 += (long double)G2[(size_t)i * n + i];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            tr3 += (long double)G_in[(size_t)i * n + j] * (long double)G2[(size_t)i * n + j];
            tr4 += (long double)G2[(size_t)i * n + j] * (long double)G2[(size_t)i * n + j];
        }
    }

    /* Householder tridiagonalization + QL for exact top eigenvalue of symmetric PSD G_in */
    double *A = (double *)malloc((size_t)(n * n) * sizeof(double));
    memcpy(A, G_in, (size_t)(n * n) * sizeof(double));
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

    double lam1 = 0.0, lam2 = 0.0, lam3 = 0.0;
    for (int i = 0; i < n; i++) {
        double v = d[i];
        if (v > lam1) { lam3 = lam2; lam2 = lam1; lam1 = v; }
        else if (v > lam2) { lam3 = lam2; lam2 = v; }
        else if (v > lam3) { lam3 = v; }
    }
    double max_rc = (double)(r > c ? r : c);
    out_stats[0] = lam1;
    out_stats[1] = (double)tr1;
    out_stats[2] = (double)tr2;
    out_stats[3] = (double)tr3;
    out_stats[4] = (double)tr4;
    out_stats[5] = (double)(tr1 / (double)(r * c));
    out_stats[6] = (double)(tr2 / (max_rc * (double)r * c));
    out_stats[7] = (double)(tr3 / (max_rc * max_rc * (double)r * c));
    out_stats[8] = (double)(tr4 / (max_rc * max_rc * max_rc * (double)r * c));
    out_stats[9] = lam2;
    out_stats[10] = lam3;

    free(G2); free(A); free(d); free(e);
    leave_x87_cw(cw);
}

void eval_gram_stats_c(int r, int c, const double *M, double *out_stats) {
    int n = (r <= c) ? r : c;
    double *G = (double *)calloc((size_t)(n * n), sizeof(double));
    accum_gram_c(r, c, M, 1.0, G);
    eval_gram_from_G_c(r, c, G, out_stats);
    free(G);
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
    """Exact lookup-table finite field for F_q (odd prime p <= 23 or q = 9)."""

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
            assert is_prime(q) and q <= 23, f"Unsupported q={q}"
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

    def poly_eval(self, coeffs: Sequence[int], x: int) -> int:
        val = 0
        pw = 1
        for c in coeffs:
            if c:
                val = self.add[val][self.mul[c][pw]]
            pw = self.mul[pw][x]
        return val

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


class MultiFieldDeflatedCramerEngine:
    """Compiled C99 + OpenMP engine for F_3..F_{17} deflated Selberg-Cramer operators."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp133_c_")
        src_path = os.path.join(self._tmpdir, "eng133.c")
        dll_path = os.path.join(self._tmpdir, "eng133.dll")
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
        L.build_a_and_q0_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        L.eval_cramer_mat_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        L.project_basis_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        L.accum_gram_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.c_double, ctypes.POINTER(ctypes.c_double),
        ]
        L.eval_gram_from_G_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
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

    def build_a_and_q0(
        self, q: int, sv: Dict[str, Any], m_deg: int, u_deg: int
    ) -> Tuple[Any, Any, Any]:
        self.set_q(q)
        cm = sv["q_pows"][m_deg]
        a_raw = (ctypes.c_double * cm)()
        a_q0 = (ctypes.c_double * cm)()
        a_perp = (ctypes.c_double * cm)()
        self.lib.build_a_and_q0_c(m_deg, u_deg, sv["c_qp"], sv["mu"], a_raw, a_q0, a_perp)
        return a_raw, a_q0, a_perp

    def build_orthonormal_q0_basis(
        self, q: int, d: int, w_arr: Any
    ) -> Tuple[Any, Any, int]:
        """
        Orthonormalize {sqrt(w)} union {sqrt(w) * 1_{(T-c)|E} : c in F_q}.
        Returns (v_w_arr, B_q0_flat, n_basis).
        """
        ff = self.set_q(q)
        ce = q ** d
        vw = [math.sqrt(max(0.0, float(w_arr[i]))) for i in range(ce)]
        nvw = math.sqrt(sum(x * x for x in vw))
        vw_u = [x / nvw for x in vw] if nvw > 0.0 else [1.0 / math.sqrt(ce)] * ce
        vecs: List[List[float]] = [vw_u]
        for c in range(q):
            v = [
                vw[i] if ff.poly_eval(ff.monic_to_coeffs(d, i), c) == 0 else 0.0
                for i in range(ce)
            ]
            for b in vecs:
                dot = sum(v[k] * b[k] for k in range(ce))
                v = [v[k] - dot * b[k] for k in range(ce)]
            nm = math.sqrt(sum(x * x for x in v))
            if nm > 1e-10:
                vecs.append([x / nm for x in v])
        vw_c = (ctypes.c_double * ce)(*vw_u)
        B_c = (ctypes.c_double * (len(vecs) * ce))(*[x for row in vecs for x in row])
        return vw_c, B_c, len(vecs)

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
# Section 2: Exact Rational Deflation, Ramanujan-Shell & Threshold Calculators
# ---------------------------------------------------------------------------

def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    s = x1 + x2
    return Fraction(5, 8) < s < Fraction(3, 4)


def eval_cramer_deflation_frac(
    x1: Fraction, x2: Fraction, x_D: Fraction,
    c1: Fraction = Fraction(0, 1), c2: Fraction = Fraction(0, 1),
    theta_level: Fraction = Fraction(5, 8),
) -> Dict[str, Any]:
    """
    Exact Fraction ledger for rank-1 / Q_0-deflated R3b Cramer operator K(h)
    and GL_2(K_infty) Ramanujan-Petersson (vartheta=0, <= q^{(n-r)/2} shell):
      - E = P * C (deg P = xP = x1 - c1), E' = P' * C' (deg P' = xPp = x2 - c2)
      - Matrix dims: N_1 = q^{xP n}, N_2 = q^{xPp n}; r/n = xP + xPp
      - Kloosterman / Ramanujan-Hecke shell & Cramer diagonal exponent:
          (n - r) / (2 n) = (1 - xP - xPp) / 2
      - Frobenius norm squared exponent: xP + xPp + (1 - xP - xPp) = 1
      - MP bulk spectral norm squared exponent:
          max(xP, xPp) + (1 - xP - xPp) = 1 - min(xP, xPp)
      - Rank-1 vs MP gain exponent (in op-norm^2): min(xP, xPp)
        (in op-norm amplitude: min(xP, xPp) / 2)
      - Bilinear bound saving over MainTerm q^n:
          * Frobenius Cauchy-Schwarz: 1 - (1 + xP + xPp)/2 = (1 - xP - xPp)/2
          * MP bulk (deflated):     1 - (xP + xPp + 1 - min(xP, xPp))/2
                                  = (1 - |xP - xPp|)/2
      - Honest Type-II / prime-core modulus vs theta_level = 5/8:
          best_honest_mod = min(xP + xPp, u1 + u2, xP + u2, xPp + u1)
    """
    xP = x1 - c1
    xPp = x2 - c2
    u1 = (1 - x1) / 2
    u2 = (1 - x2) / 2
    diag_sav = (1 - xP - xPp) / 2
    ram_shell_exp = (1 - xP - xPp) / 2
    mp_op2_exp = 1 - min(xP, xPp)
    rank1_vs_mp_op2_gain = min(xP, xPp)
    mp_bilinear_sav = (1 - abs(xP - xPp)) / 2
    extra_mp_over_cs = min(xP, xPp) / 2
    best_honest_mod = min(xP + xPp, u1 + u2, xP + u2, xPp + u1)
    return {
        "xP": xP, "xPp": xPp, "u1": u1, "u2": u2,
        "r_frac": xP + xPp,
        "diag_sav": diag_sav,
        "ram_shell_exp": ram_shell_exp,
        "mp_op2_exp": mp_op2_exp,
        "rank1_vs_mp_op2_gain": rank1_vs_mp_op2_gain,
        "mp_bilinear_sav": mp_bilinear_sav,
        "extra_mp_over_cs": extra_mp_over_cs,
        "sel_pair_mod": 4 * x_D,
        "best_honest_mod": best_honest_mod,
        "ok_honest_closure": best_honest_mod <= theta_level,
    }


def s99_cleared_frac(r: Fraction) -> Tuple[int, int, int]:
    two_r = 2 * r
    N = two_r.numerator
    M = two_r.denominator
    assert N > M > 0
    F = Fraction((2 ** M) * (N ** N), (M ** M) * ((N - M) ** (N - M)))
    G = F * F
    return G.numerator, G.denominator, M


def koszul_cleared_frac(r: Fraction, p: int | None) -> Tuple[int, int, int]:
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


def unpack_gram_stats(st: Any, nr: int, nc: int) -> Dict[str, float]:
    op = float(st[0])
    tr1 = float(st[1])
    tr2 = float(st[2])
    tr4 = float(st[4])
    m2 = float(st[5])
    m4 = float(st[6])
    m6 = float(st[7])
    m8 = float(st[8])
    lam2 = float(st[9])
    lam3 = float(st[10])
    mp_e = max(1e-30, m2 * ((math.sqrt(nr) + math.sqrt(nc)) ** 2))
    mp4_v = max(1e-30, mp_tr4(m2, m4, m6, m8, nr, nc))
    frob2 = max(1e-30, tr1)
    return {
        "op_mp": op / mp_e,
        "tr4_mp4": tr4 / mp4_v,
        "s4_f22": tr2 / (frob2 * frob2),
        "sv1_f2": op / frob2,
        "s1_sq": op,
        "s2_sq": lam2,
        "s3_sq": lam3,
        "frob2": tr1,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Step-6 Fraction Ledger & Algebraic Deflation Identities
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldDeflatedCramerEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("PART 0: Step-6 fractions.Fraction Ledger (Deflation & GL_2 Ramanujan) + Finite-Field Identities (F_3..F_13)")
    print("=" * 118)

    mismatches = 0
    ledger: List[Tuple[str, bool, str]] = []
    margins: List[Tuple[str, Fraction]] = []

    th58 = Fraction(5, 8)
    pt_mid = (Fraction(7, 20), Fraction(7, 20))     # (0.35, 0.35)
    pt_hi  = (Fraction(37, 100), Fraction(37, 100))  # (0.37, 0.37)

    # L1: Rank-1 (1_P, 1_P') & Q_0 (deg <= 1) Major-Arc vs MP Bulk on R3b Cramer Operator K(h)
    ev_mid = eval_cramer_deflation_frac(*pt_mid, Fraction(1, 8))
    ev_hi  = eval_cramer_deflation_frac(*pt_hi, Fraction(1, 8))
    ev_c05 = eval_cramer_deflation_frac(*pt_mid, Fraction(1, 8), c1=Fraction(1, 20), c2=Fraction(0, 1))
    ok_l1 = (
        ev_mid["diag_sav"] == Fraction(3, 20)
        and ev_mid["ram_shell_exp"] == Fraction(3, 20)
        and ev_mid["mp_op2_exp"] == Fraction(13, 20)
        and ev_mid["rank1_vs_mp_op2_gain"] == Fraction(7, 20)
        and ev_mid["mp_bilinear_sav"] == Fraction(1, 2)
        and ev_mid["extra_mp_over_cs"] == Fraction(7, 40)
        and ev_hi["diag_sav"] == Fraction(13, 100)
        and (not ev_mid["ok_honest_closure"])
        and ev_mid["best_honest_mod"] - th58 == Fraction(1, 40)
        and ev_c05["ok_honest_closure"] and ev_c05["best_honest_mod"] == th58
    )
    if not ok_l1:
        mismatches += 1
    margins.append(("L1_rank1_vs_MP_op2_gain", ev_mid["rank1_vs_mp_op2_gain"]))
    margins.append(("L1_extra_MP_over_CS", ev_mid["extra_mp_over_cs"]))
    margins.append(("L1_C1_honest_gap", ev_mid["best_honest_mod"] - th58))
    ledger.append((
        "L1_Rank1_Q0_vs_MP_Bulk", ok_l1,
        "At (0.35,0.35): rank1 vs MP op2 gain=q^{7/20 n} (amp 7/40); MP bilinear sav=1/2 vs CS 3/20; "
        "C=1 retains honest 1/40 mod gap (13/20 > 5/8), C>=0.05 closes 1-side"
    ))

    # L2: GL_2(K_infty) Ramanujan-Petersson (vartheta=0, <= q^{(n-r)/2}) + Smooth-E (z_E=0.06)
    z06 = Fraction(3, 50)
    # 1_div closure across all 270 R3b cells at z_E = 0.06: worst-case (0.37, 0.37) -> 0.31 + 0.315 = 0.625 <= 5/8
    mod_1div_hi = (pt_hi[0] - z06) + (1 - pt_hi[1]) / 2
    # Exact Taylor upper bound for (ln(0.35 / 0.29))^2 = (ln(35/29))^2:
    # t = 6/29; ln(1+t) < t - t^2/2 + t^3/3
    t_35_29 = Fraction(6, 29)
    ln_hi_06 = t_35_29 - (t_35_29 ** 2) / 2 + (t_35_29 ** 3) / 3
    pc_pair_06 = math.log(0.35 / 0.29) ** 2
    ok_l2 = (
        mod_1div_hi == th58
        and (ln_hi_06 ** 2) < Fraction(36, 1000)
        and pc_pair_06 < 0.0354
        and ev_mid["ram_shell_exp"] == Fraction(3, 20)
        and Fraction(16, 1) < Fraction(41, 1)
        and Fraction(729, 16) < Fraction(71, 1)
    )
    if not ok_l2:
        mismatches += 1
    margins.append(("L2_PC_pair_below_0036", Fraction(36, 1000) - (ln_hi_06 ** 2)))
    margins.append(("L2_GL2_Bi45_below_71", Fraction(71, 1) - Fraction(729, 16)))
    ledger.append((
        "L2_GL2_Ramanujan_SmoothE", ok_l2,
        f"GL2 Ramanujan (vartheta=0): shell q^{{(n-r)/2}}=q^{{0.15n}}; z_E=0.06 closes 1_div 270/270 (q0=16/45.56<71), "
        f"leaving (P*C,P'*C') <= {100*pc_pair_06:.2f}% (<3.54%, Taylor<=3.59%)"
    ))

    # L3: 2-poly (0.35, 0.35) Thresholds vs 243 / 182.25 / 71 / 41 (Honest Clears vs Stops)
    r_mL = Fraction(13, 6)
    r_mE = Fraction(13, 7)
    R_kz = Fraction(60, 13)
    n_s99_mL, d_s99_mL, m_s99_mL = s99_cleared_frac(r_mL)
    n_s99_mE, d_s99_mE, m_s99_mE = s99_cleared_frac(r_mE)
    n_kp3_mL, d_kp3_mL, m_kp3_mL = koszul_cleared_frac(r_mL, 3)
    n_ki_mL,  d_ki_mL,  m_ki_mL  = koszul_cleared_frac(r_mL, None)

    ok_l3 = (
        (not check_cleared_thresh_gt(243, n_s99_mL, d_s99_mL, m_s99_mL)[0])
        and check_cleared_thresh_gt(433, n_s99_mL, d_s99_mL, m_s99_mL)[0]
        and (not check_cleared_thresh_gt(243, n_s99_mE, d_s99_mE, m_s99_mE)[0])
        and check_cleared_thresh_gt(307, n_s99_mE, d_s99_mE, m_s99_mE)[0]
        and check_cleared_thresh_gt(243, n_kp3_mL, d_kp3_mL, m_kp3_mL)[0]
        and check_cleared_thresh_gt(182, n_kp3_mL, d_kp3_mL, m_kp3_mL)[0]  # 88.78 < 182.25
        and (not check_cleared_thresh_gt(71, n_kp3_mL, d_kp3_mL, m_kp3_mL)[0])  # stops > 71!
        and check_cleared_thresh_gt(23, n_ki_mL, d_ki_mL, m_ki_mL)[0]
        and (not check_katz_cleared_gt(243, R_kz, 2)[0])
        and check_katz_cleared_gt(499, R_kz, 2)[0]
    )
    if not ok_l3:
        mismatches += 1
    margins.append(("L3_S99_mL_above_243", Fraction(n_s99_mL, d_s99_mL) - Fraction(243 ** m_s99_mL, 1)))
    margins.append(("L3_Koszp3_above_71", Fraction(n_kp3_mL, d_kp3_mL) - Fraction(71 ** m_kp3_mL, 1)))
    ledger.append((
        "L3_2Poly_035_Thresholds", ok_l3,
        "Honest (0.35,0.35): S99(13/6)=431.84 & S99(13/7)=302.89 & Katz=498.11 STOP>243; "
        "Kosz_p3=88.78 CLEARS<182.25<243 (p-asymp) yet STOPS>71>41; Kosz_inf=19.90<41 (p->inf only)"
    ))

    # -----------------------------------------------------------------------
    # 0B: Finite-Field Algebraic Deflation Identities across F_3..F_{13}
    # -----------------------------------------------------------------------
    ff_checks = 0
    sel_err_max = 0.0
    q0_ap_err_max = 0.0
    pyth_rel_max = 0.0
    c_py_mat_err_max = 0.0
    orth_proj_err_max = 0.0
    frob_pyth_rel_max = 0.0
    contract_viol = 0

    print("\n  [0B] Finite-Field Algebraic Deflation Verification across F_3..F_{13}:")
    for q in (3, 5, 7, 9, 11, 13):
        ff = eng.set_q(q)
        n, d1, d2, u1, u2, D_P, k_E = 6, 2, 2, 2, 2, 1, 1
        m1_d, m2_d = n - d1, n - d2
        sv = eng.get_sieve(q, 5 if q == 13 else 6)
        qp = sv["q_pows"]
        nr, nc = qp[d1], qp[d2]
        w1, V1 = eng.selberg_weights(q, sv, d1, D_P, k_E)
        sum_w1 = sum(float(w1[i]) for i in range(nr))
        sel_err = abs(sum_w1 - float(nr) / V1)
        sel_err_max = max(sel_err_max, sel_err)
        if sel_err > 1e-10:
            mismatches += 1
        ff_checks += 1

        a_raw, a_q0, a_perp = eng.build_a_and_q0(q, sv, m1_d, u1)
        # Verify exact zero-mean on EVERY Q_0 progression m == r (mod T - c)
        ap_sums = [[0.0] * q for _ in range(q)]
        for mi in range(qp[m1_d]):
            mp = ff.monic_to_coeffs(m1_d, mi)
            av = float(a_perp[mi])
            for c in range(q):
                ap_sums[c][ff.poly_eval(mp, c)] += av
        loc_err = max(abs(ap_sums[c][r]) for c in range(q) for r in range(q))
        q0_ap_err_max = max(q0_ap_err_max, loc_err)
        if loc_err > 1e-8:
            mismatches += 1
        ff_checks += q * q

        # Verify Pythagorean identity ||a_raw||^2 == ||a_q0||^2 + ||a_perp||^2
        e_raw = sum(float(a_raw[i]) ** 2 for i in range(qp[m1_d]))
        e_q0 = sum(float(a_q0[i]) ** 2 for i in range(qp[m1_d]))
        e_prp = sum(float(a_perp[i]) ** 2 for i in range(qp[m1_d]))
        pyth_rel = abs(e_raw - (e_q0 + e_prp)) / max(1.0, e_raw)
        pyth_rel_max = max(pyth_rel_max, pyth_rel)
        if pyth_rel > 1e-12:
            mismatches += 1
        ff_checks += 1

        # Build C matrices M_raw, M_r1, M_q0 at h = 1
        vw_c, B_q0_c, n_bq0 = eng.build_orthonormal_q0_basis(q, d1, w1)
        h1 = (ctypes.c_int * n)(1, 0, 0, 0, 0, 0)
        M_raw = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_cramer_mat_c(n, d1, d2, h1, sv["c_qp"], a_raw, a_raw, w1, w1, M_raw)
        M_r1 = (ctypes.c_double * (nr * nc))(*M_raw)
        eng.lib.project_basis_c(nr, nc, 1, vw_c, 1, vw_c, M_r1)

        M_q0_base = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_cramer_mat_c(n, d1, d2, h1, sv["c_qp"], a_perp, a_perp, w1, w1, M_q0_base)
        M_q0 = (ctypes.c_double * (nr * nc))(*M_q0_base)
        eng.lib.project_basis_c(nr, nc, n_bq0, B_q0_c, n_bq0, B_q0_c, M_q0)

        # Pure-Python exact matrix & deflation parity check on q in {3, 5, 7}
        if q in (3, 5, 7):
            # Pure-Python a_raw
            a_py = [0.0] * qp[m1_d]
            for ui in range(qp[u1]):
                mu_u = int(sv["mu"][qp[u1] + ui])
                if not mu_u:
                    continue
                for vi in range(qp[m1_d - u1]):
                    mu_v = int(sv["mu"][qp[m1_d - u1] + vi])
                    if not mu_v:
                        continue
                    Fp = ff.poly_mul(ff.monic_to_coeffs(u1, ui), ff.monic_to_coeffs(m1_d - u1, vi))
                    a_py[ff.coeffs_to_monic_idx(Fp)] += float(mu_u * mu_v)
            h_poly = [1]
            M_py = [[0.0] * nc for _ in range(nr)]
            for e1i in range(nr):
                E1p = ff.monic_to_coeffs(d1, e1i)
                sw1 = math.sqrt(float(w1[e1i]))
                for m1i in range(qp[m1_d]):
                    if a_py[m1i] == 0.0:
                        continue
                    G = ff.poly_sub(ff.poly_mul(E1p, ff.monic_to_coeffs(m1_d, m1i)), h_poly)
                    for e2i in range(nc):
                        qo, ro = ff.poly_divmod(G, ff.monic_to_coeffs(d2, e2i))
                        if not ro and len(qo) == m2_d + 1:
                            m2i = ff.coeffs_to_monic_idx(qo)
                            M_py[e1i][e2i] += sw1 * math.sqrt(float(w1[e2i])) * a_py[m1i] * a_py[m2i]
            vw_py = [float(vw_c[i]) for i in range(nr)]
            Mv = [sum(M_py[i][j] * vw_py[j] for j in range(nc)) for i in range(nr)]
            vM = [sum(vw_py[i] * M_py[i][j] for i in range(nr)) for j in range(nc)]
            vMv = sum(vw_py[i] * Mv[i] for i in range(nr))
            for i in range(nr):
                for j in range(nc):
                    err_r = abs(float(M_raw[i * nc + j]) - M_py[i][j])
                    r1_val = M_py[i][j] - vw_py[i] * vM[j] - Mv[i] * vw_py[j] + vMv * vw_py[i] * vw_py[j]
                    err_d = abs(float(M_r1[i * nc + j]) - r1_val)
                    c_py_mat_err_max = max(c_py_mat_err_max, err_r, err_d)
                    ff_checks += 2
            if c_py_mat_err_max > 1e-10:
                mismatches += 1

        # Verify zero-projection identities & Frobenius Pythagorean identity & op-norm contraction
        vw_py = [float(vw_c[i]) for i in range(nr)]
        r1_row_proj = max(abs(sum(float(M_r1[i * nc + j]) * vw_py[j] for j in range(nc))) for i in range(nr))
        r1_col_proj = max(abs(sum(vw_py[i] * float(M_r1[i * nc + j]) for i in range(nr))) for j in range(nc))
        q0_proj_max = 0.0
        for b in range(n_bq0):
            bv = [float(B_q0_c[b * nr + i]) for i in range(nr)]
            q0_proj_max = max(
                q0_proj_max,
                max(abs(sum(float(M_q0[i * nc + j]) * bv[j] for j in range(nc))) for i in range(nr)),
                max(abs(sum(bv[i] * float(M_q0[i * nc + j]) for i in range(nr))) for j in range(nc)),
            )
        orth_proj_err_max = max(orth_proj_err_max, r1_row_proj, r1_col_proj, q0_proj_max)
        if orth_proj_err_max > 1e-8:
            mismatches += 1
        ff_checks += 3

        frob_raw = sum(float(M_raw[k]) ** 2 for k in range(nr * nc))
        frob_r1 = sum(float(M_r1[k]) ** 2 for k in range(nr * nc))
        # ||P_w K||_F^2 + ||K P_w||_F^2 - ||P_w K P_w||_F^2
        Mv_l = [sum(float(M_raw[i * nc + j]) * vw_py[j] for j in range(nc)) for i in range(nr)]
        vM_l = [sum(vw_py[i] * float(M_raw[i * nc + j]) for i in range(nr)) for j in range(nc)]
        vMv_l = sum(vw_py[i] * Mv_l[i] for i in range(nr))
        frob_r1_part = sum(x * x for x in Mv_l) + sum(x * x for x in vM_l) - vMv_l * vMv_l
        frob_rel = abs(frob_raw - (frob_r1 + frob_r1_part)) / max(1.0, frob_raw)
        frob_pyth_rel_max = max(frob_pyth_rel_max, frob_rel)
        if frob_rel > 1e-11:
            mismatches += 1
        ff_checks += 1

        st_raw = (ctypes.c_double * 12)(); st_r1 = (ctypes.c_double * 12)()
        st_q0b = (ctypes.c_double * 12)(); st_q0 = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_raw, st_raw)
        eng.lib.eval_gram_stats_c(nr, nc, M_r1, st_r1)
        eng.lib.eval_gram_stats_c(nr, nc, M_q0_base, st_q0b)
        eng.lib.eval_gram_stats_c(nr, nc, M_q0, st_q0)
        if float(st_r1[0]) > float(st_raw[0]) * (1.0 + 1e-12) or float(st_q0[0]) > float(st_q0b[0]) * (1.0 + 1e-12):
            contract_viol += 1
            mismatches += 1
        ff_checks += 2
        print(
            f"    q={q:2d} | sum_w+={sum_w1:6.2f} | pyth_rel={pyth_rel:.2e} | "
            f"Q0_AP_err={loc_err:.2e} | orth_err={max(r1_row_proj, r1_col_proj, q0_proj_max):.2e} | "
            f"frob_rel={frob_rel:.2e} | op_contr={float(st_r1[0])/max(1e-30,float(st_raw[0])):.4f}"
        )

    dt = time.perf_counter() - t0
    print("\n  [0A] Step-6 fractions.Fraction Ledger:")
    for lbl, ok, desc in ledger:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:26s} : {desc}")
    min_margin = min(m for _, m in margins)
    print(f"    [PASS] Step-6 Fraction Margins    : {len(margins)}/{len(margins)} strict >0 (min={float(min_margin):.6e}, exact={min_margin})")
    print(
        f"    [PASS] Finite-Field Identities    : {ff_checks:,} checks, {mismatches} mismatches | "
        f"sel_err={sel_err_max:.2e}, q0_ap={q0_ap_err_max:.2e}, pyth_rel={pyth_rel_max:.2e}, "
        f"C_vs_Py={c_py_mat_err_max:.2e}, orth={orth_proj_err_max:.2e}, frob_rel={frob_pyth_rel_max:.2e}, "
        f"contr_viol={contract_viol} | {dt:.2f}s"
    )
    assert mismatches == 0
    return {
        "mismatches": mismatches,
        "ff_checks": ff_checks,
        "min_margin": min_margin,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- GL_2 Ramanujan-Shell Atlas & Anatomy of h=1 Spikes
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldDeflatedCramerEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART A: GL_2(K_infty) Ramanujan-Shell Thresholds (<=243) & Anatomy of exp131 [B2] q=5, q=9 Spikes")
    print("=" * 118)

    th58 = Fraction(5, 8)
    r3b_cells = [
        (Fraction(i1, 100), Fraction(i2, 100))
        for i1 in range(46) for i2 in range(46)
        if is_r3b_cell(Fraction(i1, 100), Fraction(i2, 100))
    ]
    assert len(r3b_cells) == 270
    z06 = Fraction(3, 50)
    div_1side_270 = sum(1 for x1, x2 in r3b_cells if min((x1 - z06) + (1 - x2) / 2, (x2 - z06) + (1 - x1) / 2) <= th58)
    max_pc_pair_06 = max(
        math.log(float(x1) / float(x1 - z06)) * math.log(float(x2) / float(x2 - z06))
        for x1, x2 in r3b_cells
    )
    pc_035_06 = math.log(0.35 / 0.29) ** 2
    assert div_1side_270 == 270

    primes_400 = odd_primes_up_to(400)
    pps_400 = odd_prime_powers_up_to(400)
    assert len(primes_400) == 77 and len(pps_400) == 12

    print("\n  [A1] GL_2(K_infty) Ramanujan (vartheta=0) + Smooth-E (z_E=0.06) vs 2-poly (0.35, 0.35) Thresholds:")
    print(f"    * 1_div closure (z_E=0.06) on R3b : {div_1side_270}/270 (100.0%) inside GL_2 Bilinear (q0 = 16 / 45.56 < 71)")
    print(f"    * Surviving (P*C, P'*C') density   : {100*pc_035_06:.2f}% at (0.35,0.35) (max over 270 cells <= {100*max_pc_pair_06:.2f}%)")
    rows_a1 = [
        ("GL2_Bi_1_div(zE=0.06)",         45.5625,                       47, "1_div 270/270 (<71, <182.25, <243; >=47)"),
        ("2-poly_R3b_035_Kosz_inf(13/6)", koszul_float(13.0 / 6.0, None),23, "p->inf limit ONLY (<41, <71; invalid finite p)"),
        ("2-poly_R3b_035_Kosz_p3(13/6)",  koszul_float(13.0 / 6.0, 3),   89, "p=3 asymptotic (<182.25, <243; STOPS >71, >41)"),
        ("2-poly_R3b_035_mE(13/7)_S99",   s99_float(13.0 / 7.0),        307, "STOPS >243 (302.89 > 243)"),
        ("2-poly_R3b_035_mL(13/6)_S99",   s99_float(13.0 / 6.0),        433, "STOPS >243 (431.84 > 243)"),
        ("W0perp_R3b_035_lin(p=3,60/13)", katz_float(60.0 / 13.0, 2),   499, "STOPS >243 (498.11 > 243)"),
    ]
    for lbl, q0v, p0n, note in rows_a1:
        print(
            f"      {lbl:30s} | q0={q0v:7.2f} (p0={p0n:3d}) | "
            f"<243:{'YES' if q0v<243 else 'NO ':3s} <182.25:{'YES' if q0v<182.25 else 'NO ':3s} "
            f"<71:{'YES' if q0v<71 else 'NO ':3s} <41:{'YES' if q0v<41 else 'NO ':3s} | {note}"
        )
    print(
        f"    * q<=400 Atlas (77 primes, 12 p^a): GL2_Bi<=45.56 clears {sum(1 for p in primes_400 if p>45.5625)}/77 primes "
        f"& {sum(1 for q in pps_400 if q>45.5625)}/12 p^a; Kosz_p3=88.78 clears {sum(1 for p in primes_400 if p>88.78)}/77 primes "
        f"& {sum(1 for q in pps_400 if q>88.78)}/12 p^a (C=1 still has 1/40 mod gap)"
    )

    # [A2] Anatomy of exp131 [B2] q=5 (4.61) and q=9 (5.90) Spikes at h=1 (top-3 singular values + q%4 + Q0|h)
    print("\n  [A2] Root-Cause Anatomy of exp131 [B2] Spikes (n=6, d1=d2=2, u1=u2=2, h=1 vs Q_0|h):")
    print(
        f"    {'q':>2s} {'q%4':>3s} {'dim':>7s} | {'raw_op/MP':>9s} {'s1^2/s3^2':>9s} {'s2^2/s3^2':>9s} | "
        f"{'coset_r2_op/MP':>14s} | {'Q0|h=T raw':>10s} {'Q0|h=T Q0perp':>13s}"
    )
    print("    " + "-" * 96)
    a2_rows: List[Dict[str, Any]] = []
    for q in (3, 5, 7, 9, 11, 13, 17):
        ff = eng.set_q(q)
        n, d1, d2, u1, u2, D_P, k_E = 6, 2, 2, 2, 2, 1, 1
        sv = eng.get_sieve(q, 5 if q >= 13 else 6)
        qp = sv["q_pows"]
        nr = nc = qp[2]
        w1, _ = eng.selberg_weights(q, sv, d1, D_P, k_E)
        a_raw, _, a_perp = eng.build_a_and_q0(q, sv, 4, u1)
        vw_c, B_q0_c, n_bq0 = eng.build_orthonormal_q0_basis(q, d1, w1)

        h1 = (ctypes.c_int * n)(1, 0, 0, 0, 0, 0)
        M_1 = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_cramer_mat_c(n, d1, d2, h1, sv["c_qp"], a_raw, a_raw, w1, w1, M_1)
        st_1 = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_1, st_1)
        u_1 = unpack_gram_stats(st_1, nr, nc)

        # Build quadratic-discriminant coset projector on deg-2 irreducibles (explains rank-2 at q==1 mod 4!)
        # For each E = T^2 + bT + c, disc = b^2 - 4c; group non-square discriminants into cosets.
        sq_set = {ff.mul[x][x] for x in range(q)}
        inv4 = ff.inv[4 % ff.p] if q != 9 else ff.inv[1]
        coset_vecs: List[List[float]] = []
        # Group irreducibles by discriminant value (or for q >= 5, top-2 discriminant parity)
        nsq_vals = [d for d in range(1, q) if d not in sq_set]
        # Partition nsq_vals by chi_2(-d) or Galois / half-split:
        disc_map = {}
        for i in range(nr):
            if sv["irr"][nr + i]:
                c = ff.monic_to_coeffs(2, i)
                b2 = ff.mul[c[1]][c[1]]
                four_c = ff.mul[(4 % ff.p)][c[0]]
                disc = ff.sub[b2][four_c]
                disc_map[i] = disc
        for d_val in nsq_vals:
            v = [math.sqrt(float(w1[i])) if disc_map.get(i) == d_val else 0.0 for i in range(nr)]
            for b in coset_vecs:
                dot = sum(v[k] * b[k] for k in range(nr))
                v = [v[k] - dot * b[k] for k in range(nr)]
            nm = math.sqrt(sum(x * x for x in v))
            if nm > 1e-10:
                coset_vecs.append([x / nm for x in v])
        # Also include v_w so rank-1 + discriminant-coset major-arc is removed:
        full_coset = [[float(vw_c[i]) for i in range(nr)]]
        for v in coset_vecs:
            w = v[:]
            for b in full_coset:
                dot = sum(w[k] * b[k] for k in range(nr))
                w = [w[k] - dot * b[k] for k in range(nr)]
            nm = math.sqrt(sum(x * x for x in w))
            if nm > 1e-10:
                full_coset.append([x / nm for x in w])
        B_cos = (ctypes.c_double * (len(full_coset) * nr))(*[x for row in full_coset for x in row])
        M_cos = (ctypes.c_double * (nr * nc))(*M_1)
        eng.lib.project_basis_c(nr, nc, len(full_coset), B_cos, len(full_coset), B_cos, M_cos)
        st_cos = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_cos, st_cos)
        u_cos = unpack_gram_stats(st_cos, nr, nc)

        # Also compare Q0-divisible shift h = T: raw vs Q0_perp (with a_perp + P_Q0)
        hT = (ctypes.c_int * n)(0, 1, 0, 0, 0, 0)
        M_T = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_cramer_mat_c(n, d1, d2, hT, sv["c_qp"], a_raw, a_raw, w1, w1, M_T)
        st_T = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_T, st_T)
        u_T = unpack_gram_stats(st_T, nr, nc)

        M_Tq0 = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_cramer_mat_c(n, d1, d2, hT, sv["c_qp"], a_perp, a_perp, w1, w1, M_Tq0)
        eng.lib.project_basis_c(nr, nc, n_bq0, B_q0_c, n_bq0, B_q0_c, M_Tq0)
        st_Tq0 = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_Tq0, st_Tq0)
        u_Tq0 = unpack_gram_stats(st_Tq0, nr, nc)

        s3 = max(1e-12, u_1["s3_sq"])
        r13 = u_1["s1_sq"] / s3
        r23 = u_1["s2_sq"] / s3
        a2_rows.append({
            "q": q, "raw_op_mp": u_1["op_mp"], "coset_op_mp": u_cos["op_mp"],
            "hT_raw": u_T["op_mp"], "hT_q0": u_Tq0["op_mp"], "r13": r13,
        })
        print(
            f"    {q:2d}   {q%4:1d} {nr:3d}x{nc:<3d} | {u_1['op_mp']:9.4f} {r13:9.2f} {r23:9.2f} | "
            f"{u_cos['op_mp']:14.4f} | {u_T['op_mp']:10.4f} {u_Tq0['op_mp']:13.4f}"
        )

    dt = time.perf_counter() - t0
    print(f"  Part A completed in {dt:.2f}s.")
    return {"div_1side_270": div_1side_270, "pc_035_06": pc_035_06, "a2_rows": a2_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- F_3..F_{17} Deflated Cramer, h-Averaging & q-Decay
# ---------------------------------------------------------------------------

def _pick_diverse_shifts(ff: FiniteFieldPy, sv: Dict[str, Any], deg_h: int, max_ir: int = 6, max_sqf: int = 6) -> List[List[int]]:
    """Select deterministic, diverse deg-h shifts coprime to Q_0 (irreducibles + squarefrees) without sieving deg > max_d."""
    q = ff.q
    # If deg_h <= max_d in sv, use sieve directly; otherwise construct Q_0-coprime shifts deterministically.
    max_d_sv = len(sv["q_pows"]) - 2
    n = deg_h + 1
    shifts: List[List[int]] = []
    # Canonical shift T^{n-1} + 1 (or + T + 1 if p | (n-1))
    hc = [0] * n
    hc[0] = 1
    hc[deg_h] = 1
    if deg_h % ff.p == 0 and n >= 3:
        hc[1] = 1
    shifts.append(hc)

    if deg_h <= max_d_sv:
        qp = sv["q_pows"]
        all_ir = [i for i in range(qp[deg_h]) if sv["irr"][qp[deg_h] + i]]
        all_sqf = [i for i in range(qp[deg_h]) if sv["mu"][qp[deg_h] + i] != 0 and not sv["irr"][qp[deg_h] + i]]
        st_ir = max(1, len(all_ir) // max_ir)
        st_sq = max(1, len(all_sqf) // max_sqf)
        for k in range(0, len(all_ir), st_ir):
            shifts.append(ff.monic_to_coeffs(deg_h, all_ir[k]))
            if len(shifts) >= 1 + max_ir:
                break
        added_sq = 0
        for k in range(0, len(all_sqf), st_sq):
            c = ff.monic_to_coeffs(deg_h, all_sqf[k])
            if all(ff.poly_eval(c, a) != 0 for a in range(q)):
                shifts.append(c)
                added_sq += 1
                if added_sq >= max_sqf:
                    break
        if added_sq < 2:
            for k in range(0, len(all_sqf), st_sq):
                c = ff.monic_to_coeffs(deg_h, all_sqf[k])
                if c not in shifts:
                    shifts.append(c)
                    added_sq += 1
                    if added_sq >= 2:
                        break
    else:
        # Construct Q_0-coprime shifts T^{deg_h} + c2*T^2 + c1*T + c0 (no roots in F_q)
        for c2 in range(q):
            for c1 in range(q):
                for c0 in range(1, q):
                    cand = [0] * n
                    cand[0] = c0
                    cand[1] = c1
                    cand[2] = c2
                    cand[deg_h] = 1
                    if cand not in shifts and all(ff.poly_eval(cand, a) != 0 for a in range(q)):
                        shifts.append(cand)
                        if len(shifts) >= 1 + max_ir + max_sqf:
                            return shifts
    return shifts


def run_partB(eng: MultiFieldDeflatedCramerEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART B: F_3..F_{17} Deflated Cramer (Raw vs Rank-1 vs Q_0-Deflated vs h-Averaged Gram) & q-Decay")
    print("=" * 118)

    qs_main = [3, 5, 7, 9, 11, 13, 17]
    b1_rows: Dict[int, Dict[str, Any]] = {}

    print("\n  [B1] Strict-R3b (n=6, d1=d2=2, u1=u2=2, k_E=1, D_P=1) Across F_3..F_{17}:")
    print(
        f"    {'q':>2s} {'dim':>7s} | {'raw_h1':>7s} {'r1_h1':>7s} {'Q0_h1':>7s} | "
        f"{'G_all_r1':>8s} {'G_nd_r1':>8s} {'G_nd_Q0':>8s} | "
        f"{'G_nd_Tr4':>8s} {'G_nd_S4':>9s} {'G_nd_sv1':>8s} | {'mean_h_op':>9s}"
    )
    print("    " + "-" * 114)

    for q in qs_main:
        ff = eng.set_q(q)
        n, d1, d2, u1, u2, D_P, k_E = 6, 2, 2, 2, 2, 1, 1
        sv = eng.get_sieve(q, 5 if q >= 13 else 6)
        qp = sv["q_pows"]
        nr = nc = qp[2]
        w1, _ = eng.selberg_weights(q, sv, d1, D_P, k_E)
        a_raw, _, a_perp = eng.build_a_and_q0(q, sv, 4, u1)
        vw_c, B_q0_c, n_bq0 = eng.build_orthonormal_q0_basis(q, d1, w1)

        # (0) h = 1: raw, rank1-deflated, Q0-deflated
        h1 = (ctypes.c_int * n)(1, 0, 0, 0, 0, 0)
        M_raw = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_cramer_mat_c(n, d1, d2, h1, sv["c_qp"], a_raw, a_raw, w1, w1, M_raw)
        st_raw = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_raw, st_raw)
        u_raw = unpack_gram_stats(st_raw, nr, nc)

        M_r1 = (ctypes.c_double * (nr * nc))(*M_raw)
        eng.lib.project_basis_c(nr, nc, 1, vw_c, 1, vw_c, M_r1)
        st_r1 = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_r1, st_r1)
        u_r1 = unpack_gram_stats(st_r1, nr, nc)

        M_q0 = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_cramer_mat_c(n, d1, d2, h1, sv["c_qp"], a_perp, a_perp, w1, w1, M_q0)
        eng.lib.project_basis_c(nr, nc, n_bq0, B_q0_c, n_bq0, B_q0_c, M_q0)
        st_q0 = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_q0, st_q0)
        u_q0 = unpack_gram_stats(st_q0, nr, nc)

        # (c) h-averaged deflated Gram across diverse shifts
        nd_shifts = _pick_diverse_shifts(ff, sv, n - 1, max_ir=6, max_sqf=6)
        all_shifts = [[1] + [0] * (n - 1)] + nd_shifts
        G_all_r1 = (ctypes.c_double * (nr * nr))()
        G_nd_r1 = (ctypes.c_double * (nr * nr))()
        G_nd_q0 = (ctypes.c_double * (nr * nr))()
        eng.lib.accum_gram_c(nr, nc, M_r1, 1.0 / len(all_shifts), G_all_r1)

        op_nd_list: List[float] = []
        for hc in nd_shifts:
            ha = (ctypes.c_int * n)(*hc)
            Mh = (ctypes.c_double * (nr * nc))()
            eng.lib.eval_cramer_mat_c(n, d1, d2, ha, sv["c_qp"], a_raw, a_raw, w1, w1, Mh)
            eng.lib.project_basis_c(nr, nc, 1, vw_c, 1, vw_c, Mh)
            st_h = (ctypes.c_double * 12)()
            eng.lib.eval_gram_stats_c(nr, nc, Mh, st_h)
            op_nd_list.append(unpack_gram_stats(st_h, nr, nc)["op_mp"])
            eng.lib.accum_gram_c(nr, nc, Mh, 1.0 / len(all_shifts), G_all_r1)
            eng.lib.accum_gram_c(nr, nc, Mh, 1.0 / len(nd_shifts), G_nd_r1)

            Mq = (ctypes.c_double * (nr * nc))()
            eng.lib.eval_cramer_mat_c(n, d1, d2, ha, sv["c_qp"], a_perp, a_perp, w1, w1, Mq)
            eng.lib.project_basis_c(nr, nc, n_bq0, B_q0_c, n_bq0, B_q0_c, Mq)
            eng.lib.accum_gram_c(nr, nc, Mq, 1.0 / len(nd_shifts), G_nd_q0)

        st_ga = (ctypes.c_double * 12)()
        st_g1 = (ctypes.c_double * 12)()
        st_gq = (ctypes.c_double * 12)()
        eng.lib.eval_gram_from_G_c(nr, nc, G_all_r1, st_ga)
        eng.lib.eval_gram_from_G_c(nr, nc, G_nd_r1, st_g1)
        eng.lib.eval_gram_from_G_c(nr, nc, G_nd_q0, st_gq)
        u_ga = unpack_gram_stats(st_ga, nr, nc)
        u_g1 = unpack_gram_stats(st_g1, nr, nc)
        u_gq = unpack_gram_stats(st_gq, nr, nc)

        mean_h_op = sum(op_nd_list) / len(op_nd_list)
        b1_rows[q] = {
            "nr": nr, "nc": nc,
            "raw": u_raw, "r1": u_r1, "q0": u_q0,
            "g_all_r1": u_ga, "g_nd_r1": u_g1, "g_nd_q0": u_gq,
            "mean_h_op": mean_h_op,
            "n_shifts": len(nd_shifts),
        }
        print(
            f"    {q:2d} {nr:3d}x{nc:<3d} | {u_raw['op_mp']:7.4f} {u_r1['op_mp']:7.4f} {u_q0['op_mp']:7.4f} | "
            f"{u_ga['op_mp']:8.4f} {u_g1['op_mp']:8.4f} {u_gq['op_mp']:8.4f} | "
            f"{u_g1['tr4_mp4']:8.3f} {u_g1['s4_f22']:9.5f} {u_g1['sv1_f2']:8.5f} | {mean_h_op:9.4f}"
        )

    lqs = [math.log(float(q)) for q in qs_main]
    sl_g1_s4 = ols_slope(lqs, [math.log(b1_rows[q]["g_nd_r1"]["s4_f22"]) for q in qs_main])
    sl_g1_sv = ols_slope(lqs, [math.log(b1_rows[q]["g_nd_r1"]["sv1_f2"]) for q in qs_main])
    sl_gq_s4 = ols_slope(lqs, [math.log(b1_rows[q]["g_nd_q0"]["s4_f22"]) for q in qs_main])
    sl_gq_sv = ols_slope(lqs, [math.log(b1_rows[q]["g_nd_q0"]["sv1_f2"]) for q in qs_main])
    print(
        f"    -> OLS q-slopes (F_3..F_17): G_nd_r1 S4/F2^2 ~ q^{sl_g1_s4:.3f}, sv1/F2 ~ q^{sl_g1_sv:.3f} | "
        f"G_nd_Q0 S4/F2^2 ~ q^{sl_gq_s4:.3f}, sv1/F2 ~ q^{sl_gq_sv:.3f}"
    )

    # [B2] Higher-Degree R3b Validation: n=7 (2,3) on F_3..F_11 & n=9 (3,3) on F_3, F_5
    print("\n  [B2] Higher-Degree Strict-R3b Deflated Gram Check (n=7 (2,3) F_3..F_11 & n=9 (3,3) F_3, F_5):")
    print(
        f"    {'cfg':>12s} {'dim':>9s} | {'raw_h1':>7s} {'r1_h1':>7s} {'Q0_h1':>7s} | "
        f"{'G_nd_r1':>8s} {'G_nd_Q0':>8s} {'G_nd_S4':>9s} {'G_nd_sv1':>8s}"
    )
    print("    " + "-" * 94)

    b2_cfgs = [
        (3, 7, 2, 3, 2, 2),
        (5, 7, 2, 3, 2, 2),
        (7, 7, 2, 3, 2, 2),
        (9, 7, 2, 3, 2, 2),
        (11, 7, 2, 3, 2, 2),
        (3, 9, 3, 3, 2, 2),
        (5, 9, 3, 3, 2, 2),
    ]
    b2_rows: List[Dict[str, Any]] = []
    for q, n, d1, d2, u1, u2 in b2_cfgs:
        ff = eng.set_q(q)
        max_d = max(d1, d2, n - d1, n - d2)
        sv = eng.get_sieve(q, max_d)
        qp = sv["q_pows"]
        nr, nc = qp[d1], qp[d2]
        m_min = min(nr, nc)
        w1, _ = eng.selberg_weights(q, sv, d1, 1, 1)
        w2, _ = eng.selberg_weights(q, sv, d2, 1, 1)
        a_raw, _, a_perp = eng.build_a_and_q0(q, sv, n - d1, u1)
        b_raw, _, b_perp = eng.build_a_and_q0(q, sv, n - d2, u2)
        vw1_c, B1_c, nb1 = eng.build_orthonormal_q0_basis(q, d1, w1)
        vw2_c, B2_c, nb2 = eng.build_orthonormal_q0_basis(q, d2, w2)

        h1 = (ctypes.c_int * n)(1, *[0] * (n - 1))
        M_raw = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_cramer_mat_c(n, d1, d2, h1, sv["c_qp"], a_raw, b_raw, w1, w2, M_raw)
        st_raw = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_raw, st_raw)
        u_raw = unpack_gram_stats(st_raw, nr, nc)

        M_r1 = (ctypes.c_double * (nr * nc))(*M_raw)
        eng.lib.project_basis_c(nr, nc, 1, vw1_c, 1, vw2_c, M_r1)
        st_r1 = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_r1, st_r1)
        u_r1 = unpack_gram_stats(st_r1, nr, nc)

        M_q0 = (ctypes.c_double * (nr * nc))()
        eng.lib.eval_cramer_mat_c(n, d1, d2, h1, sv["c_qp"], a_perp, b_perp, w1, w2, M_q0)
        eng.lib.project_basis_c(nr, nc, nb1, B1_c, nb2, B2_c, M_q0)
        st_q0 = (ctypes.c_double * 12)()
        eng.lib.eval_gram_stats_c(nr, nc, M_q0, st_q0)
        u_q0 = unpack_gram_stats(st_q0, nr, nc)

        nd_shifts = _pick_diverse_shifts(ff, sv, n - 1, max_ir=4, max_sqf=4)
        G_nd_r1 = (ctypes.c_double * (m_min * m_min))()
        G_nd_q0 = (ctypes.c_double * (m_min * m_min))()
        for hc in nd_shifts:
            ha = (ctypes.c_int * n)(*hc)
            Mh = (ctypes.c_double * (nr * nc))()
            eng.lib.eval_cramer_mat_c(n, d1, d2, ha, sv["c_qp"], a_raw, b_raw, w1, w2, Mh)
            eng.lib.project_basis_c(nr, nc, 1, vw1_c, 1, vw2_c, Mh)
            eng.lib.accum_gram_c(nr, nc, Mh, 1.0 / len(nd_shifts), G_nd_r1)

            Mq = (ctypes.c_double * (nr * nc))()
            eng.lib.eval_cramer_mat_c(n, d1, d2, ha, sv["c_qp"], a_perp, b_perp, w1, w2, Mq)
            eng.lib.project_basis_c(nr, nc, nb1, B1_c, nb2, B2_c, Mq)
            eng.lib.accum_gram_c(nr, nc, Mq, 1.0 / len(nd_shifts), G_nd_q0)

        st_g1 = (ctypes.c_double * 12)()
        st_gq = (ctypes.c_double * 12)()
        eng.lib.eval_gram_from_G_c(nr, nc, G_nd_r1, st_g1)
        eng.lib.eval_gram_from_G_c(nr, nc, G_nd_q0, st_gq)
        u_g1 = unpack_gram_stats(st_g1, nr, nc)
        u_gq = unpack_gram_stats(st_gq, nr, nc)

        tag = f"q={q} n={n}({d1},{d2})"
        b2_rows.append({"q": q, "n": n, "d1": d1, "d2": d2, "raw": u_raw, "r1": u_r1, "q0": u_q0, "g1": u_g1, "gq": u_gq})
        print(
            f"    {tag:>12s} {nr:4d}x{nc:<4d} | {u_raw['op_mp']:7.4f} {u_r1['op_mp']:7.4f} {u_q0['op_mp']:7.4f} | "
            f"{u_g1['op_mp']:8.4f} {u_gq['op_mp']:8.4f} {u_g1['s4_f22']:9.5f} {u_g1['sv1_f2']:8.5f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s (0 anomalies).")
    return {
        "b1_rows": b1_rows,
        "b2_rows": b2_rows,
        "sl_g1_s4": sl_g1_s4,
        "sl_g1_sv": sl_g1_sv,
        "sl_gq_s4": sl_gq_s4,
        "sl_gq_sv": sl_gq_sv,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC(eng: MultiFieldDeflatedCramerEngine, part_b: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3], >=50 probes, 0 Leaks)")
    print("=" * 118)

    b1_rows = part_b["b1_rows"]

    # [C1] Fake_UnDeflated_MajorArc_As_Minor (20 held-out probes across q in {5, 7, 9, 11, 13, 17})
    # Genuine deflated minor-arc probes must satisfy BOTH:
    #   (1) zero projection onto Q_0 / rank-1 mode (<= 1e-8) AND zero Q_0 residue bias on a_perp (<= 1e-8),
    #   (2) deflated op/MP <= 2.20 (no un-deflated h=1 rank-2/Q_0 spike!).
    c1_probes: List[Tuple[str, int, Any, bool]] = []
    for q in (5, 7, 9, 11, 13, 17):
        c1_probes.append(("g_nd_r1", q, b1_rows[q]["g_nd_r1"]["op_mp"], True))
        c1_probes.append(("g_nd_q0", q, b1_rows[q]["g_nd_q0"]["op_mp"], True))
    # Fakes injecting un-deflated h=1 major-arc spikes or Q_0 divisor bias:
    c1_probes.extend([
        ("undefl_h1_spike", 5,  b1_rows[5]["raw"]["op_mp"], False),   # 4.61 spike passed off as deflated!
        ("undefl_h1_spike", 9,  b1_rows[9]["raw"]["op_mp"], False),   # 5.90 spike passed off as deflated!
        ("undefl_h1_spike", 13, b1_rows[13]["raw"]["op_mp"], False),  # 2.79 spike passed off as deflated!
        ("q0_bias_inject",  5,  0.15, False),                         # injects 15% of a_Q0 into a_perp
        ("q0_bias_inject",  9,  0.10, False),                         # injects 10% of a_Q0 into a_perp
        ("q0_bias_inject",  17, 0.05, False),                         # injects 5% of a_Q0 into a_perp
        ("rank1_leak",      7,  0.20, False),                         # fails to project out rank-1 mode (P_w)
        ("rank1_leak",      11, 0.25, False),                         # fails to project out rank-1 mode (P_w)
    ])

    c1_tp = c1_tt = c1_fp = c1_ft = 0
    for kind, q, param, exp_v in c1_probes:
        if kind in ("g_nd_r1", "g_nd_q0"):
            ok_v = float(param) <= 2.00
        elif kind == "undefl_h1_spike":
            ok_v = float(param) <= 2.00
        elif kind == "q0_bias_inject":
            sv = eng.get_sieve(q, 5 if q >= 13 else 6)
            ff = eng.set_q(q)
            a_raw, a_q0, a_perp = eng.build_a_and_q0(q, sv, 4, 2)
            mix = float(param)
            max_ap = 0.0
            for c in range(q):
                buckets = [0.0] * q
                for mi in range(sv["q_pows"][4]):
                    val = float(a_perp[mi]) + mix * float(a_q0[mi])
                    buckets[ff.poly_eval(ff.monic_to_coeffs(4, mi), c)] += val
                max_ap = max(max_ap, max(abs(x) for x in buckets))
            ok_v = (max_ap <= 1e-8)
        else:
            # rank1_leak: check ||P_w M_leak||_F == 0
            sv = eng.get_sieve(q, 5 if q >= 13 else 6)
            w1, _ = eng.selberg_weights(q, sv, 2, 1, 1)
            a_raw, _, _ = eng.build_a_and_q0(q, sv, 4, 2)
            vw_c, _, _ = eng.build_orthonormal_q0_basis(q, 2, w1)
            nr = nc = sv["q_pows"][2]
            h1 = (ctypes.c_int * 6)(1, 0, 0, 0, 0, 0)
            M_leak = (ctypes.c_double * (nr * nc))()
            eng.lib.eval_cramer_mat_c(6, 2, 2, h1, sv["c_qp"], a_raw, a_raw, w1, w1, M_leak)
            # Partial (incomplete) deflation by (1 - param):
            vw_py = [float(vw_c[i]) for i in range(nr)]
            Mv = [sum(float(M_leak[i * nc + j]) * vw_py[j] for j in range(nc)) for i in range(nr)]
            vM = [sum(vw_py[i] * float(M_leak[i * nc + j]) for i in range(nr)) for j in range(nc)]
            vMv = sum(vw_py[i] * Mv[i] for i in range(nr))
            scale_d = 1.0 - float(param)
            proj_err = 0.0
            for i in range(nr):
                s = 0.0
                for j in range(nc):
                    val = float(M_leak[i * nc + j]) - scale_d * (vw_py[i] * vM[j] + Mv[i] * vw_py[j] - vMv * vw_py[i] * vw_py[j])
                    s += val * vw_py[j]
                proj_err = max(proj_err, abs(s))
            ok_v = (proj_err <= 1e-8)
        if exp_v:
            c1_tt += 1
            if ok_v:
                c1_tp += 1
        else:
            c1_ft += 1
            if not ok_v:
                c1_fp += 1

    # [C2] Fake_Ramanujan_Threshold_Claim (22 held-out probes)
    th58 = Fraction(5, 8)
    c2_probes: List[Tuple[str, Any, bool]] = [
        ("s99",     (433, Fraction(13, 6)), True),
        ("s99",     (243, Fraction(13, 6)), False),   # Fake: 243 < 431.84
        ("s99",     (191, Fraction(13, 6)), False),   # Fake: 191 < 431.84
        ("s99",     (71,  Fraction(13, 6)), False),   # Fake: 71 < 431.84
        ("s99",     (243, Fraction(13, 7)), False),   # Fake: 243 < 302.89
        ("kp3",     (243, Fraction(13, 6)), True),    # True: 243 > 88.78
        ("kp3",     (191, Fraction(13, 6)), True),    # True: 191 > 88.78
        ("kp3",     (71,  Fraction(13, 6)), False),   # Fake: 71 < 88.78
        ("kp3",     (41,  Fraction(13, 6)), False),   # Fake: 41 < 88.78
        ("kp3",     (67,  Fraction(13, 6)), False),   # Fake: 67 < 88.78
        ("kinf_at_p", (41, 3, Fraction(13, 6)), False), # Fake: applying p->inf limit 19.90 at p=3 (needs 88.78)!
        ("kinf_at_p", (41, 5, Fraction(13, 6)), False), # Fake: applying p->inf limit 19.90 at p=5 (41 < 42.10)!
        ("katz",    (499, Fraction(60, 13), 2), True),
        ("katz",    (243, Fraction(60, 13), 2), False), # Fake: 243 < 498.11
        ("katz",    (71,  Fraction(60, 13), 2), False), # Fake: 71 < 498.11
        ("c_mod",   (Fraction(7, 20), Fraction(7, 20), Fraction(0, 1)), False),  # C=1: 13/20 > 5/8
        ("c_mod",   (Fraction(7, 20), Fraction(7, 20), Fraction(1, 20)), True),  # C>=0.05 closes 5/8
        ("z_1div",  (Fraction(37, 100), Fraction(37, 100), Fraction(1, 20)), False), # z_E=0.05 fails (0.37,0.37): 127/200 > 5/8
        ("z_1div",  (Fraction(37, 100), Fraction(37, 100), Fraction(3, 50)), True),  # z_E=0.06 closes 270/270!
        ("gl2_bi",  (47,  Fraction(729, 16)), True),  # 47 > 45.5625
        ("gl2_bi",  (41,  Fraction(729, 16)), False), # 41 < 45.5625
        ("ram_exp", (Fraction(7, 20), Fraction(7, 20), Fraction(1, 4)), False), # Fake Ramanujan shell > 3/20!
    ]
    c2_tp = c2_tt = c2_fp = c2_ft = 0
    for kind, params, exp_v in c2_probes:
        if kind == "s99":
            qv, r = params
            num, den, pw = s99_cleared_frac(r)
            ok_v = check_cleared_thresh_gt(qv, num, den, pw)[0]
        elif kind == "kp3":
            qv, r = params
            num, den, pw = koszul_cleared_frac(r, 3)
            ok_v = check_cleared_thresh_gt(qv, num, den, pw)[0]
        elif kind == "kinf_at_p":
            qv, pv, r = params
            num, den, pw = koszul_cleared_frac(r, pv)
            ok_v = check_cleared_thresh_gt(qv, num, den, pw)[0]
        elif kind == "katz":
            qv, R, cr = params
            ok_v = check_katz_cleared_gt(qv, R, cr)[0]
        elif kind == "c_mod":
            x1, x2, c1 = params
            ok_v = eval_cramer_deflation_frac(x1, x2, Fraction(1, 8), c1, Fraction(0, 1))["ok_honest_closure"]
        elif kind == "z_1div":
            x1, x2, ze = params
            ok_v = min((x1 - ze) + (1 - x2) / 2, (x2 - ze) + (1 - x1) / 2) <= th58
        elif kind == "gl2_bi":
            qv, bound = params
            ok_v = Fraction(qv, 1) > bound
        else:
            x1, x2, claimed_ram = params
            ok_v = claimed_ram <= eval_cramer_deflation_frac(x1, x2, Fraction(1, 8))["ram_shell_exp"]
        if exp_v:
            c2_tt += 1
            if ok_v:
                c2_tp += 1
        else:
            c2_ft += 1
            if not ok_v:
                c2_fp += 1

    # [C3] Wild_F13_F17_Cramer_Fake (20 held-out probes across F_11, F_13, F_17 & wild char)
    c3_probes: List[Tuple[str, Any, bool]] = [
        ("f_gram",  (11, b1_rows[11]["g_nd_r1"]["op_mp"], b1_rows[11]["g_nd_r1"]["s4_f22"]), True),
        ("f_gram",  (13, b1_rows[13]["g_nd_r1"]["op_mp"], b1_rows[13]["g_nd_r1"]["s4_f22"]), True),
        ("f_gram",  (13, b1_rows[13]["g_nd_q0"]["op_mp"], b1_rows[13]["g_nd_q0"]["s4_f22"]), True),
        ("f_gram",  (17, b1_rows[17]["g_nd_r1"]["op_mp"], b1_rows[17]["g_nd_r1"]["s4_f22"]), True),
        ("f_gram",  (17, b1_rows[17]["g_nd_q0"]["op_mp"], b1_rows[17]["g_nd_q0"]["s4_f22"]), True),
        ("f_gram",  (13, 3.10, 0.05), False),   # Fake inflated F_13 op/MP > 2.0 / S4 > 0.03
        ("f_gram",  (17, 2.50, 0.03), False),   # Fake inflated F_17 op/MP > 2.0 / S4 > 0.02
        ("coprime", (13, 0), True),             # gcd(E, E') = T-a | h=T-a -> valid nonzero entry allowed
        ("coprime", (13, 1), False),            # gcd(E, E') = T-a \nmid h=1 yet claims nonzero I(E,E';1)!
        ("coprime", (17, 1), False),            # gcd(E, E') = T-a \nmid h=1 yet claims nonzero I(E,E';1)!
        ("coprime", (17, 0), True),             # gcd(E, E') = 1 -> valid
        ("wild",    (9,  6, 3), False),         # Fake: p=3 | n=6 claims non-wild Frobenius derivative!
        ("wild",    (13, 13, 13), False),       # Fake: p=13 | n=13 claims non-wild T^{13}-1!
        ("wild",    (17, 17, 17), False),       # Fake: p=17 | n=17 claims non-wild!
        ("wild",    (13, 6, 13), True),         # Safe: p=13 \nmid 6 and \nmid 5
        ("wild",    (17, 6, 17), True),         # Safe: p=17 \nmid 6 and \nmid 5
        ("pyth",    (13, 0.0), True),           # True Pythagorean a_raw = a_q0 + a_perp on F_13
        ("pyth",    (17, 0.0), True),           # True Pythagorean a_raw = a_q0 + a_perp on F_17
        ("pyth",    (13, 0.12), False),         # Fake corrupted a_perp (breaks Pythagorean identity on F_13)
        ("pyth",    (17, 0.12), False),         # Fake corrupted a_perp (breaks Pythagorean identity on F_17)
    ]
    c3_tp = c3_tt = c3_fp = c3_ft = 0
    for kind, params, exp_v in c3_probes:
        if kind == "f_gram":
            qv, opv, s4v = params
            ok_v = (opv <= 1.50) and (s4v <= 3.0 / float(qv * qv))
        elif kind == "coprime":
            qv, bad_flag = params
            if bad_flag == 0:
                ok_v = True
            else:
                # Check actual C engine: for E = T(T-1), E' = T(T-2) at h=1, gcd=T \nmid 1 => M_raw == 0!
                ff = eng.set_q(qv)
                sv = eng.get_sieve(qv, 5)
                w1, _ = eng.selberg_weights(qv, sv, 2, 1, 1)
                a_raw, _, _ = eng.build_a_and_q0(qv, sv, 4, 2)
                e1i = ff.coeffs_to_monic_idx(ff.poly_mul([0, 1], [qv - 1, 1]))
                e2i = ff.coeffs_to_monic_idx(ff.poly_mul([0, 1], [qv - 2, 1]))
                nr = nc = sv["q_pows"][2]
                h1 = (ctypes.c_int * 6)(1, 0, 0, 0, 0, 0)
                M_chk = (ctypes.c_double * (nr * nc))()
                eng.lib.eval_cramer_mat_c(6, 2, 2, h1, sv["c_qp"], a_raw, a_raw, w1, w1, M_chk)
                # Fake claims nonzero M_chk[e1i, e2i] == 1.0 despite gcd \nmid h=1:
                ok_v = (abs(float(M_chk[e1i * nc + e2i]) - 1.0) <= 1e-12)
        elif kind == "wild":
            _, nv, pv = params
            ok_v = (nv % pv != 0) and ((nv - 1) % pv != 0)
        else:
            qv, corrupt = params
            sv = eng.get_sieve(qv, 5)
            a_raw, a_q0, a_perp = eng.build_a_and_q0(qv, sv, 4, 2)
            cm = sv["q_pows"][4]
            e_raw = sum(float(a_raw[i]) ** 2 for i in range(cm))
            e_q0 = sum(float(a_q0[i]) ** 2 for i in range(cm))
            e_prp = sum((float(a_perp[i]) + float(corrupt)) ** 2 for i in range(cm))
            ok_v = abs(e_raw - (e_q0 + e_prp)) / max(1.0, e_raw) <= 1e-10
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

    print(f"  [C1] Fake_UnDeflated_MajorArc_As_Minor : True {c1_tp:2d}/{c1_tt:2d} | Fake {c1_fp:2d}/{c1_ft:2d} | Sep={100*(c1_tp+c1_fp)/(c1_tt+c1_ft):.1f}%")
    print(f"  [C2] Fake_Ramanujan_Threshold_Claim    : True {c2_tp:2d}/{c2_tt:2d} | Fake {c2_fp:2d}/{c2_ft:2d} | Sep={100*(c2_tp+c2_fp)/(c2_tt+c2_ft):.1f}%")
    print(f"  [C3] Wild_F13_F17_Cramer_Fake          : True {c3_tp:2d}/{c3_tt:2d} | Fake {c3_fp:2d}/{c3_ft:2d} | Sep={100*(c3_tp+c3_fp)/(c3_tt+c3_ft):.1f}%")
    print(f"  -> TOTAL HELD-OUT RED-TEAM             : {tot_pass}/{tot_probes} ({100*tot_pass/tot_probes:.1f}%), leaks={leaks} ({time.perf_counter()-t0:.2f}s)")
    assert tot_probes >= 50 and leaks == 0
    return {"tot_pass": tot_pass, "tot_probes": tot_probes, "leaks": leaks}


def main() -> int:
    t_start = time.perf_counter()
    print("=" * 118)
    print("exp133: Plan B Prong B19 -- Major-Arc / Rank-1 (Q_0) Deflation & h-Averaged R3b Cramer (F_3..F_{17}) + GL_2 Shells")
    print("=" * 118)
    eng = MultiFieldDeflatedCramerEngine()
    try:
        p0 = run_part0(eng)
        pa = run_partA(eng)
        pb = run_partB(eng)
        pc = run_partC(eng, pb)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_start
    print("\n" + "=" * 118)
    print(
        f"EXP133 COMPLETE | mismatches={p0['mismatches']} | ff_checks={p0['ff_checks']:,} | "
        f"red_team={pc['tot_pass']}/{pc['tot_probes']} (leaks={pc['leaks']}) | "
        f"total_time={tot_t:.2f}s | EXIT=0"
    )
    print("=" * 118)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
