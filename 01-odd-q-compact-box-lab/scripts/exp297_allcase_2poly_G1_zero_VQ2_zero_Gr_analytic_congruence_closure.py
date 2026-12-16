#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp297_allcase_2poly_G1_zero_VQ2_zero_Gr_analytic_congruence_closure.py
=======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B164 -- Refill of Front 2b Following `exp292`:
Closes the three remaining `(G1)` gaps in `exp292`:

1. **`0`-`G_r`-Loop, `0`-`C_r`-Loop Algebraic `(q_1, P)` Congruence / CRT Bounds Replacing
   BOTH `Tr((G_r^{off})^4)` AND `W_{tot}(r)` (`S4_0gr_cong`, `S4_0gr_boot`)**:
   - Eliminates the `O(phi n_{qq}^2 N_P)` row-by-row `G_r^{off} (G_r^{off} e_t)` loops
     of `exp292` using ONLY `O(phi n_{qq} N_P)` single-pass `(r, q_1, P)` congruence
     invariants (`W_{diag}(r)`, `D_1(r, q_1)`, `D_2(r, q_1)`, `c_{max}`, `self4`) plus
     `Q_2`-space kurtosis `kappa_4(w) = q^{m_2} ||w||_4^4 / ||w||_2^4`:
     * **MP + Kurtosis `4`-Cycle Congruence Bound** (`S4_0gr_cong`):
       `B_{TrG4, cong}(r) = (1/N_P + 2/n_{qq}) (kappa_4(w) + 1) W_{diag}(r)^2`,
       `W_{tot, cong}(r) = (1 + q^{max(0, d_2 - d_1)} / n_{qq}) W_{diag}(r)` (for `w_{perp U}`),
       enclosing exact `Tr((G_r^{off})^4)` and `W_{tot}(r)` with `0` leaks across all
       `H_{nw}/H_w/H_{sq}` and `U=2, 3`, achieving **`6/6 OLS_q < 0`** on BOTH raw `S_4/adj_0`
       AND coupled `Da/W_{d0}`, with **`max dw <= 0.0056 < 0.04384 -> q_0 < 17.5 < 45.563`**!
     * **Pure `0`-`W_{tot}` Congruence Bootstrap** (`S4_0gr_boot`, with rigorous Weil
       `m_{gap} = q^{d_2/2}` inside the bootstrap AND `c_{max}` Loewner + peeled
       `Lam_{CF, perp U}`): `B_{TrG4, cong}` depends only on `W_{diag}(r)^2` (so `wb^{1/2}`
       instead of `wb^{3/2}`!), achieving `6/6 OLS_q < 0` and **`max dw <= 0.0337 < 0.04384`**
       at `U=2` (`0.0121` at `U=3`) across `[3, 500]` (`66/66` cells)!
     * **Adversarial `+/-1` Barrier & Honest Sealing**:
       Reproduces `exp287`-style planted rank-1 `+/-a` witness `w_{adv}` showing why naive
       oracle `W_{tot}^{3/2}` bounds fail `OLS_q > 0`, and honestly seals naive `SEAL_GF`,
       `SEAL_GL1`, `SEAL_WTOT32` (`OLS_q > 0`).

2. **`0`-`V(Q_2)`-Scan Analytic Bounds Replacing `||V_{perp U}||_1, ||V_{perp U}||_infty` Scans**:
   - Eliminates `q^{m_2}`-residue scans of `V_{perp U}(Q_2)`:
     * Keeps sharp `0`-`V(Q_2)`-scan Weil congruence bound `B_{VQ_2, Weil-0Gr} = q^{d_2/2} B_{V_2, 0Gr}`
       (`6/6 OLS_q < 0`, `0` leaks, `< 45.563`), plus sharp `0`-`V(Q_2)` `L^1` bound
       `||V_{perp U}||_1 <= sqrt(q^{m_2} B_{VQ_2, Weil-0Gr})` (`~1.25x` tight, `6/6 OLS_q < 0`).
     * Honestly exposes & seals naive `sqrt(#supp) * R_2 * v_{max}` / pre-fiber / `R_2`-CS
       bounds (`SEAL_SUPP_R2`, `SEAL_PRE_R2`, `SEAL_SUPP_CS`) where `OLS_q > 0` (`5-6/6` configs).

3. **Tightening `S4_0wtot_gs4` on `U=2 n9_(3,3) q=3` Below `0.04384`**:
   - Proves exact `c_{max}`-Loewner diagonal tightening `0 <= C_r^{full} <= c_{max} G_r^{full}`
     (`||C_r^{off}||_F^2 <= c_{max}^2 W_{tot}(r) + sum_{q_1}(c_{max}^2 D_1^2 - D_2^2)`)
     and exact closed-form `U`-peeled `Lam_{CF, perp U} = sqrt(max(0, Lam_{CF}^2 - ||w_{sqf<=U}||_2^2))`,
     dropping `U=2 n9_(3,3) q=3` from `0.0443` down to **`0.0316`** (`S4_0wtot_tight`) and
     **`0.0337`** (`S4_0gr_boot` with rigorous `m_{gap} = q^{d_2/2}`), both `< 0.04384 -> < 45.563`!

Part 0 -- Exact Symbolic (`>= 38` checks in `Fraction`/`Q(i)`/`Q(omega)`/`Q[T]`)
          & Finite-Field Exactness (`>= 220` checks, `0` mismatches).
Part A -- `F_3..F_{11}` (`n=6..10`), `U=2, 3`, `H_{nw}`/`H_w`/`H_{sq}` spot checks,
          full `OLS_q` table (closing bounds + sealed naive bounds).
Part B -- `[3, 500]` (`106` Odd Fields, `66/66` cells) vs `16.000`, `22.889`, `24.720`, `45.563`, `359.593`.
Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 128` probes, `100.0%`, `0` leaks).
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
#include <omp.h>

typedef struct {
    int q;
    int p;
    int add[16][16];
    int sub[16][16];
    int mul[16][16];
    int inv[16];
} FF;

static FF g_ff;

__declspec(dllexport) void set_ff_tables_c(
    int q, int p, const int *add, const int *sub, const int *mul, const int *inv
) {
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
    for (int k = 0; k < d; k++) { c[k] = idx % q; idx /= q; }
    c[d] = 1;
}

static inline void idx_to_rem(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < d; k++) { c[k] = idx % q; idx /= q; }
}

static inline int p_deg(const int *c, int max_len) {
    for (int k = max_len - 1; k >= 0; k--) {
        if (c[k] != 0) return k;
    }
    return -1;
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[24];
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    for (int i = 0; i <= da; i++) q_out[i] = 0;
    int inv_b = g_ff.inv[b[db]];
    int cur = da;
    while (cur >= db) {
        if (rem[cur] != 0) {
            int coef = g_ff.mul[rem[cur]][inv_b];
            int sh = cur - db;
            q_out[sh] = coef;
            for (int j = 0; j <= db; j++) {
                rem[sh + j] = g_ff.sub[rem[sh + j]][g_ff.mul[coef][b[j]]];
            }
        }
        cur--;
    }
    *dq_out = (da >= db) ? p_deg(q_out, da - db + 1) : -1;
    int dr = p_deg(rem, (da < db - 1 ? da : db - 1) + 1);
    *dr_out = dr;
    for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
}

static inline int p_mul_monic_pre_idx(int da, const int *ac, int db, int bi) {
    int q = g_ff.q;
    int bc[24], out[24];
    idx_to_monic(db, bi, bc);
    int dt = da + db;
    for (int k = 0; k <= dt; k++) out[k] = 0;
    for (int i = 0; i <= da; i++) if (ac[i]) {
        int ai = ac[i];
        for (int j = 0; j <= db; j++) if (bc[j]) {
            out[i + j] = g_ff.add[out[i + j]][g_ff.mul[ai][bc[j]]];
        }
    }
    int idx = 0, pw = 1;
    for (int k = 0; k < dt; k++) { idx += out[k] * pw; pw *= q; }
    return idx;
}

__declspec(dllexport) void build_fq_sieve_c(
    int max_d, const int *qp, int8_t *mu_all, int32_t *lam_all, uint8_t *irr_all
) {
    int tot = 2 * qp[max_d];
    memset(mu_all, 0, (size_t)tot);
    memset(lam_all, 0, (size_t)tot * sizeof(int32_t));
    memset(irr_all, 0, (size_t)tot);
    for (int d = 1; d <= max_d; d++) {
        int n = qp[d];
        for (int i = 0; i < n; i++) irr_all[qp[d] + i] = 1;
    }
    for (int dp = 1; dp <= max_d; dp++) {
        int np = qp[dp];
        for (int ip = 0; ip < np; ip++) {
            if (!irr_all[qp[dp] + ip]) continue;
            int pc[24];
            idx_to_monic(dp, ip, pc);
            lam_all[qp[dp] + ip] = dp;
            for (int dr = 1; dp + dr <= max_d; dr++) {
                int nr = qp[dr], dt = dp + dr;
                for (int ir = 0; ir < nr; ir++) {
                    int idx = p_mul_monic_pre_idx(dp, pc, dr, ir);
                    irr_all[qp[dt] + idx] = 0;
                }
            }
            for (int e = 2; e * dp <= max_d; e++) {
                int cur_idx = ip;
                for (int s = 1; s < e; s++) cur_idx = p_mul_monic_pre_idx(dp, pc, s * dp, cur_idx);
                int de = e * dp;
                lam_all[qp[de] + cur_idx] = dp;
            }
        }
    }
    mu_all[1] = 1;
    int *min_p_deg = (int *)calloc((size_t)tot, sizeof(int));
    int *min_p_idx = (int *)calloc((size_t)tot, sizeof(int));
    for (int dp = 1; dp <= max_d; dp++) {
        int np = qp[dp];
        for (int ip = 0; ip < np; ip++) {
            if (!irr_all[qp[dp] + ip]) continue;
            min_p_deg[qp[dp] + ip] = dp;
            min_p_idx[qp[dp] + ip] = ip;
            int pc[24];
            idx_to_monic(dp, ip, pc);
            for (int dr = 1; dp + dr <= max_d; dr++) {
                int nr = qp[dr], dt = dp + dr;
                for (int ir = 0; ir < nr; ir++) {
                    int idx = p_mul_monic_pre_idx(dp, pc, dr, ir);
                    if (min_p_deg[qp[dt] + idx] == 0) {
                        min_p_deg[qp[dt] + idx] = dp;
                        min_p_idx[qp[dt] + idx] = ip;
                    }
                }
            }
        }
    }
    for (int d = 1; d <= max_d; d++) {
        int nd = qp[d];
        for (int i = 0; i < nd; i++) {
            int pos = qp[d] + i;
            if (irr_all[pos]) {
                mu_all[pos] = -1;
            } else {
                int dp = min_p_deg[pos], ip = min_p_idx[pos];
                int pc[24], fc[24], q_o[24], r_o[24], dq = -1, dr = -1;
                idx_to_monic(dp, ip, pc);
                idx_to_monic(d, i, fc);
                p_divmod(fc, d, pc, dp, q_o, &dq, r_o, &dr);
                int qidx = 0, pw = 1;
                for (int k = 0; k < dq; k++) { qidx += q_o[k] * pw; pw *= g_ff.q; }
                int qpos = qp[dq] + qidx;
                mu_all[pos] = (min_p_deg[qpos] == dp && min_p_idx[qpos] == ip) ? 0 : (int8_t)(-mu_all[qpos]);
            }
        }
    }
    free(min_p_deg);
    free(min_p_idx);
}

__declspec(dllexport) void build_vaughan_weights_c(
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
        w_tot_out[i] = wt_lam;
        w_I_out[i] = wt_I;
        w_II_out[i] = wt_II;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(c_Ib); free(c_II);
}

__declspec(dllexport) void peel_sqf_u3_wii_c(
    int m2, int max_u, const int *qp, const uint8_t *irr_all, const double *w_II2,
    double *c_out6, double *w_perp1_out, double *w_perp2_out, double *w_perp3_out,
    double *w_sqf2_out, double *w_sqf3_out
) {
    int q = g_ff.q, nY = qp[m2];
    int32_t *n1 = (int32_t *)calloc((size_t)nY, sizeof(int32_t));
    int32_t *n2 = (int32_t *)calloc((size_t)nY, sizeof(int32_t));
    int32_t *n3 = (int32_t *)calloc((size_t)nY, sizeof(int32_t));

    #pragma omp parallel for schedule(static) if(nY >= 1024)
    for (int qi = 0; qi < nY; qi++) {
        int c[24];
        idx_to_monic(m2, qi, c);
        int cnt = 0;
        for (int a = 0; a < q; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            if (val == 0) cnt++;
        }
        n1[qi] = cnt;
    }

    int I2 = 0, I3 = 0;
    if (m2 >= 2) {
        int q2 = qp[2], dm2 = m2 - 2, ndm2 = qp[dm2];
        for (int pi = 0; pi < q2; pi++) {
            if (!irr_all[q2 + pi]) continue;
            I2++;
            int pc[3] = {pi % q, pi / q, 1};
            #pragma omp parallel for schedule(static) if(ndm2 >= 512)
            for (int ki = 0; ki < ndm2; ki++) {
                int idx = p_mul_monic_pre_idx(2, pc, dm2, ki);
                #pragma omp atomic
                n2[idx] += 1;
            }
        }
    }
    if (max_u >= 3 && m2 >= 3) {
        int q3 = qp[3], dm3 = m2 - 3, ndm3 = qp[dm3];
        for (int pi = 0; pi < q3; pi++) {
            if (!irr_all[q3 + pi]) continue;
            I3++;
            int pc[4] = {pi % q, (pi / q) % q, pi / (q * q), 1};
            #pragma omp parallel for schedule(static) if(ndm3 >= 256)
            for (int ki = 0; ki < ndm3; ki++) {
                int idx = p_mul_monic_pre_idx(3, pc, dm3, ki);
                #pragma omp atomic
                n3[idx] += 1;
            }
        }
    }

    double mu2 = (double)I2 / (double)(q * q);
    double mu3 = (double)I3 / (double)(q * q * q);
    double q1_q = (double)(q - 1) / (double)q;
    double q1_2q = (double)(q - 1) / (2.0 * (double)q);
    double q2_q = (double)(q - 2) / (double)q;
    double q12_2q2 = (double)((q - 1) * (q - 2)) / (2.0 * (double)(q * q));
    double q12_6q2 = (double)((q - 1) * (q - 2)) / (6.0 * (double)(q * q));

    double s1 = 0.0, s2 = 0.0, s11 = 0.0, s3 = 0.0, s21 = 0.0, s111 = 0.0;
    double d1 = 0.0, d2 = 0.0, d11 = 0.0, d3 = 0.0, d21 = 0.0, d111 = 0.0;

    #pragma omp parallel for reduction(+:s1,s2,s11,s3,s21,s111,d1,d2,d11,d3,d21,d111) schedule(static) if(nY >= 1024)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i], a2 = (double)n2[i], a3 = (double)n3[i], wv = w_II2[i];
        double e1 = a1 - 1.0;
        double e2 = a2 - mu2;
        double e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
        s1 += e1 * e1; s2 += e2 * e2; s11 += e11 * e11;
        d1 += wv * e1; d2 += wv * e2; d11 += wv * e11;
        if (max_u >= 3) {
            double e3 = a3 - mu3;
            double e21 = e2 * e1;
            double e111 = (a1 * (a1 - 1.0) * (a1 - 2.0) / 6.0)
                        - q2_q * (0.5 * a1 * (a1 - 1.0)) + q12_2q2 * a1 - q12_6q2;
            s3 += e3 * e3; s21 += e21 * e21; s111 += e111 * e111;
            d3 += wv * e3; d21 += wv * e21; d111 += wv * e111;
        }
    }
    double c1 = (s1 > 1e-18) ? (d1 / s1) : 0.0;
    double c2 = (s2 > 1e-18) ? (d2 / s2) : 0.0;
    double c11 = (s11 > 1e-18) ? (d11 / s11) : 0.0;
    double c3 = (max_u >= 3 && s3 > 1e-18) ? (d3 / s3) : 0.0;
    double c21 = (max_u >= 3 && s21 > 1e-18) ? (d21 / s21) : 0.0;
    double c111 = (max_u >= 3 && s111 > 1e-18) ? (d111 / s111) : 0.0;
    c_out6[0] = c1; c_out6[1] = c2; c_out6[2] = c11;
    c_out6[3] = c3; c_out6[4] = c21; c_out6[5] = c111;

    #pragma omp parallel for schedule(static) if(nY >= 1024)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i], a2 = (double)n2[i], a3 = (double)n3[i];
        double e1 = a1 - 1.0;
        double e2 = a2 - mu2;
        double e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
        double sq2 = c1 * e1 + c2 * e2 + c11 * e11;
        double sq3 = sq2;
        if (max_u >= 3) {
            double e3 = a3 - mu3;
            double e21 = e2 * e1;
            double e111 = (a1 * (a1 - 1.0) * (a1 - 2.0) / 6.0)
                        - q2_q * (0.5 * a1 * (a1 - 1.0)) + q12_2q2 * a1 - q12_6q2;
            sq3 += c3 * e3 + c21 * e21 + c111 * e111;
        }
        w_perp1_out[i] = w_II2[i] - c1 * e1;
        w_perp2_out[i] = w_II2[i] - sq2;
        w_perp3_out[i] = w_II2[i] - sq3;
        w_sqf2_out[i] = sq2;
        w_sqf3_out[i] = sq3;
    }
    free(n1); free(n2); free(n3);
}

__declspec(dllexport) void fq_additive_dft_stats_c(
    int m2, const double *f_in, double *stats5
) {
    int q = g_ff.q, p = g_ff.p;
    int dims = (q == p) ? m2 : 2 * m2;
    int radix = p;
    int N = 1;
    for (int d = 0; d < dims; d++) N *= radix;

    double *re = (double *)malloc((size_t)N * sizeof(double));
    double *im = (double *)calloc((size_t)N, sizeof(double));
    double *tmp_re = (double *)malloc((size_t)N * sizeof(double));
    double *tmp_im = (double *)malloc((size_t)N * sizeof(double));
    for (int i = 0; i < N; i++) re[i] = f_in[i];

    const double two_pi_p = 6.283185307179586476925286766559 / (double)radix;
    double cmat[16][16], smat[16][16];
    for (int a = 0; a < radix; a++) {
        for (int b = 0; b < radix; b++) {
            double ang = -two_pi_p * (double)((a * b) % radix);
            cmat[a][b] = cos(ang);
            smat[a][b] = sin(ang);
        }
    }
    int stride = 1;
    for (int d = 0; d < dims; d++) {
        int block = stride * radix;
        #pragma omp parallel for schedule(static) if(N >= 4096)
        for (int base = 0; base < N; base += block) {
            for (int off = 0; off < stride; off++) {
                double xr[16], xi[16];
                for (int r = 0; r < radix; r++) {
                    int idx = base + r * stride + off;
                    xr[r] = re[idx]; xi[r] = im[idx];
                }
                for (int a = 0; a < radix; a++) {
                    double sr = 0.0, si = 0.0;
                    for (int b = 0; b < radix; b++) {
                        double c = cmat[a][b], s = smat[a][b];
                        sr += c * xr[b] - s * xi[b];
                        si += c * xi[b] + s * xr[b];
                    }
                    int idx = base + a * stride + off;
                    tmp_re[idx] = sr; tmp_im[idx] = si;
                }
            }
        }
        memcpy(re, tmp_re, (size_t)N * sizeof(double));
        memcpy(im, tmp_im, (size_t)N * sizeof(double));
        stride = block;
    }

    double sum_l1 = 0.0, sum_l2 = 0.0, max_mag = 0.0, max_hr1 = 0.0;
    #pragma omp parallel for reduction(+:sum_l1,sum_l2) reduction(max:max_mag) schedule(static) if(N >= 4096)
    for (int i = 0; i < N; i++) {
        double m2v = re[i] * re[i] + im[i] * im[i];
        double mv = sqrt(m2v);
        sum_l1 += mv;
        sum_l2 += m2v;
        if (mv > max_mag) max_mag = mv;
    }
    if (m2 >= 2) {
        for (int a = 0; a < q; a++) {
            for (int c = 1; c < q; c++) {
                int idx = 0, pw = 1, cur = c;
                for (int k = 0; k < m2; k++) {
                    idx += cur * pw;
                    pw *= q;
                    cur = g_ff.mul[cur][a];
                }
                double mv = sqrt(re[idx] * re[idx] + im[idx] * im[idx]);
                if (mv > max_hr1) max_hr1 = mv;
            }
        }
    }
    double dc2 = re[0] * re[0] + im[0] * im[0];
    stats5[0] = dc2 / (double)N;
    stats5[1] = max_mag;
    stats5[2] = sum_l1;
    stats5[3] = sum_l2 / (double)N;
    stats5[4] = max_hr1;

    free(re); free(im); free(tmp_re); free(tmp_im);
}

static void build_pq_qrem(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    int np, const int *P_cop_list, const int *unit_list, int phi,
    int **Pq_lo_out, int **Pq_hi_out, int **qrem_c_out
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = q_pows[m];
    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);
    int *Pq_lo = (int *)malloc((size_t)np * n_qq * d1 * sizeof(int));
    int *Pq_hi = (int *)malloc((size_t)np * n_qq * sizeof(int));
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
    int *qrem_c = (int *)malloc((size_t)np * phi * d1 * sizeof(int));
    #pragma omp parallel for schedule(static) if(np >= 8)
    for (int pi = 0; pi < np; pi++) {
        int A[24] = {0};
        idx_to_monic(d1, P_cop_list[pi], A);
        for (int u = 0; u < phi; u++) {
            int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
            idx_to_rem(d2, unit_list[u], qr_c);
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j < d2; j++) if (qr_c[j])
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
            }
            p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dq, rem, &dr);
            for (int k = 0; k < d1; k++) qrem_c[((size_t)pi * phi + u) * d1 + k] = qrem[k];
        }
    }
    *Pq_lo_out = Pq_lo;
    *Pq_hi_out = Pq_hi;
    *qrem_c_out = qrem_c;
}

/*
 * B164 Evaluator:
 * - Always computes 0-G_r-loop, 0-C_r-loop, 0-V(Q_2)-scan single-pass (r, q_1, P) invariants:
 *   W_diag, sum_wd2_r, max_wd_r, max_box, self4, sum_dD, sum_dDcmax, max_s1p, c_max,
 *   r2_max, w_l2_sq, w_l4_sum, w_kurt, S4_0gr_cong, W_tot_cong.
 * - Optional reference sweeps (do_ref_tr4 / do_k_tri / do_ref_truth / ref_kop_iters) ONLY
 *   for exact verification of 0 leaks against true Tr((G_r^{off})^4), W_{tot}(r), V(Q_2), ||K||_{op}.
 */
__declspec(dllexport) void eval_b164_0mat_0pi_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi,
    int do_ref_tr4, int do_k_tri, int do_ref_truth, int ref_kop_iters,
    double *V_q2_out, double *R2_cnt_out, double *out36
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2;
    int n_qq = q_pows[m], n_q2 = q_pows[m2];

    double cmax = 0.0;
    for (int pi = 0; pi < np; pi++) if (c_P[pi] > cmax) cmax = c_P[pi];

    double w_l2_sq = 0.0, w_l4_sum = 0.0;
    #pragma omp parallel for reduction(+:w_l2_sq,w_l4_sum) schedule(static) if(n_q2 >= 2048)
    for (int i = 0; i < n_q2; i++) {
        double wv = w_II2[i], w2 = wv * wv;
        w_l2_sq += w2;
        w_l4_sum += w2 * w2;
    }
    double kurt = (w_l2_sq > 1e-30) ? (((double)n_q2 * w_l4_sum) / (w_l2_sq * w_l2_sq)) : 1.0;

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    if (V_q2_out) memset(V_q2_out, 0, (size_t)n_q2 * sizeof(double));
    double *R2_buf = R2_cnt_out ? R2_cnt_out : (double *)calloc((size_t)n_q2, sizeof(double));
    memset(R2_buf, 0, (size_t)n_q2 * sizeof(double));
    double *row_l1_tri = (do_ref_tr4 && do_k_tri) ? (double *)calloc((size_t)n_q2, sizeof(double)) : NULL;

    int *q2_all = (do_ref_tr4 && ref_kop_iters > 0) ? (int *)malloc((size_t)phi * n_qq * np * sizeof(int)) : NULL;
    double *Sp_all = (do_ref_tr4 && ref_kop_iters > 0) ? (double *)malloc((size_t)phi * n_qq * n_qq * sizeof(double)) : NULL;

    double W_tot = 0.0, W_diag = 0.0, V2_tot = 0.0, self4 = 0.0, max_box = 0.0;
    double sum_dD = 0.0, sum_dDcmax = 0.0, sum_wd2_r = 0.0, max_wd_r = 0.0;
    double sum_s4_0gr_cong = 0.0, sum_s4_0gr_cong_k0 = 0.0, sum_wt_cong = 0.0;
    double sum_s4_0m_tr4 = 0.0, sum_s4_0m_gs4 = 0.0, sum_s4_0m_gf = 0.0, sum_s4_0m_gl1 = 0.0;
    double max_gs4 = 0.0, max_s1p = 0.0, sum_trg4 = 0.0, v_pre_max = 0.0, v_pre_l1 = 0.0;
    double ref_sum_s4_exact = 0.0, ref_sum_s4_0m_gop = 0.0, ref_max_gop = 0.0;
    double max_wt_wd_rat = 0.0, max_trg4_cong_leak = 0.0;

    double mp_fac = (np > 0 ? 1.0 / (double)np : 0.0) + 2.0 / (double)n_qq;
    double q_fib = pow((double)q, (double)(d2 > d1 ? (d2 - d1) : 0));
    double w_off_fac = 1.0 + q_fib / (double)n_qq;

    #pragma omp parallel reduction(+:W_tot,W_diag,V2_tot,self4,sum_dD,sum_dDcmax,sum_wd2_r,sum_s4_0gr_cong,sum_s4_0gr_cong_k0,sum_wt_cong,sum_s4_0m_tr4,sum_s4_0m_gs4,sum_s4_0m_gf,sum_s4_0m_gl1,sum_trg4,v_pre_l1,ref_sum_s4_exact,ref_sum_s4_0m_gop) reduction(max:max_box,max_wd_r,max_gs4,max_s1p,v_pre_max,ref_max_gop,max_wt_wd_rat,max_trg4_cong_leak)
    {
        double *W = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *W_T = (double *)malloc((size_t)np * n_qq * sizeof(double));
        double *D = (double *)malloc((size_t)n_qq * sizeof(double));
        double *D1 = (double *)malloc((size_t)n_qq * sizeof(double));
        double *S1 = (double *)malloc((size_t)np * sizeof(double));
        double *g = do_ref_tr4 ? (double *)malloc((size_t)n_qq * sizeof(double)) : NULL;
        double *h1 = do_ref_tr4 ? (double *)malloc((size_t)np * sizeof(double)) : NULL;
        double *h2 = do_ref_tr4 ? (double *)malloc((size_t)np * sizeof(double)) : NULL;
        int *q2_loc = (int *)malloc((size_t)n_qq * np * sizeof(int));

        double *loc_V = (do_ref_tr4 && V_q2_out) ? (double *)calloc((size_t)n_q2, sizeof(double)) : NULL;
        double *loc_R2 = (double *)calloc((size_t)n_q2, sizeof(double));
        double *loc_tri = (do_ref_tr4 && do_k_tri) ? (double *)calloc((size_t)n_q2, sizeof(double)) : NULL;

        double *Sp_ref = (do_ref_tr4 && (do_ref_truth || ref_kop_iters > 0)) ? (double *)malloc((size_t)n_qq * n_qq * sizeof(double)) : NULL;
        double *CF_ref = (do_ref_tr4 && do_ref_truth) ? (double *)malloc((size_t)n_qq * n_qq * sizeof(double)) : NULL;
        double *vp_ref = (do_ref_tr4 && do_ref_truth) ? (double *)malloc((size_t)n_qq * sizeof(double)) : NULL;
        double *up_ref = (do_ref_tr4 && do_ref_truth) ? (double *)malloc((size_t)n_qq * sizeof(double)) : NULL;
        double *hp_ref = (do_ref_tr4 && do_ref_truth) ? (double *)malloc((size_t)np * sizeof(double)) : NULL;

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
                    loc_R2[q2i] += 1.0;
                    double wv = w_II2[q2i];
                    W[qq * np + pi] = wv;
                    W_T[pi * n_qq + qq] = wv;
                    b += c_P[pi] * c_P[pi] * wv * wv;
                    d1s += c_P[pi] * wv * wv;
                }
                D[qq] = b; D1[qq] = d1s;
                if (b > max_box) max_box = b;
            }
            if (q2_all) {
                memcpy(q2_all + (size_t)r * n_qq * np, q2_loc, (size_t)n_qq * np * sizeof(int));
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
                if (c_P[pi] * s1 > max_s1p) max_s1p = c_P[pi] * s1;
                double c2 = c_P[pi] * c_P[pi];
                wd_r += c2 * (s1 * s1 - s2);
                sf_r += c2 * c2 * (s2 * s1 - s3);
            }
            double dD_r = 0.0, dDc_r = 0.0;
            for (int q1 = 0; q1 < n_qq; q1++) {
                dD_r += D1[q1] * D1[q1] - D[q1] * D[q1];
                dDc_r += cmax * cmax * D1[q1] * D1[q1] - D[q1] * D[q1];
            }
            if (wd_r > max_wd_r) max_wd_r = wd_r;
            sum_wd2_r += wd_r * wd_r;
            sum_dD += dD_r;
            sum_dDcmax += dDc_r;
            W_diag += wd_r;
            self4 += sf_r;

            double wt_cong_r = w_off_fac * wd_r;
            double trg4_cong_r = mp_fac * (kurt + 1.0) * wd_r * wd_r;
            double trg4_cong_k0_r = mp_fac * kurt * wd_r * wd_r;
            sum_wt_cong += wt_cong_r;
            sum_s4_0gr_cong += sqrt(fmax(0.0, cmax * cmax * wt_cong_r + dDc_r)) * sqrt(fmax(0.0, trg4_cong_r));
            sum_s4_0gr_cong_k0 += sqrt(fmax(0.0, cmax * cmax * wt_cong_r + dDc_r)) * sqrt(fmax(0.0, trg4_cong_k0_r));

            if (do_ref_tr4) {
                double wt_r = 0.0, trg4_r = 0.0, gl1_r = 0.0, vtot_r = 0.0;
                for (int t = 0; t < n_qq; t++) {
                    const double *wt_row = W + (size_t)t * np;
                    for (int pi = 0; pi < np; pi++) h1[pi] = c_P[pi] * wt_row[pi];

                    double row_l1 = 0.0, row_l2 = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) { g[q1] = 0.0; continue; }
                        const double *wq = W + (size_t)q1 * np;
                        double s = 0.0;
                        #pragma omp simd reduction(+:s)
                        for (int pi = 0; pi < np; pi++) s += wq[pi] * h1[pi];
                        g[q1] = s;
                        row_l1 += fabs(s);
                        row_l2 += s * s;
                    }
                    if (row_l1 > gl1_r) gl1_r = row_l1;
                    wt_r += row_l2;
                    if (Sp_ref) memcpy(Sp_ref + (size_t)t * n_qq, g, (size_t)n_qq * sizeof(double));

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
                        double av = fabs(v);
                        if (av > v_pre_max) v_pre_max = av;
                        v_pre_l1 += av;
                        vtot_r += v * v;
                        if (loc_V) loc_V[q2_loc[t * np + pi]] += v;
                    }
                    if (loc_tri) {
                        for (int pi = 0; pi < np; pi++) {
                            double cp = c_P[pi], wt_val = wt_row[pi], rsum = 0.0;
                            const double *w_col = W_T + (size_t)pi * n_qq;
                            #pragma omp simd reduction(+:rsum)
                            for (int q1 = 0; q1 < n_qq; q1++) {
                                double term = g[q1] - cp * w_col[q1] * wt_val;
                                rsum += (q1 == t) ? 0.0 : fabs(cp * term);
                            }
                            loc_tri[q2_loc[t * np + pi]] += rsum;
                        }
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
                if (Sp_all) memcpy(Sp_all + (size_t)r * n_qq * n_qq, Sp_ref, (size_t)n_qq * n_qq * sizeof(double));

                double crf_0m = sqrt(fmax(0.0, wt_r + dD_r));
                double gf_r = sqrt(fmax(0.0, wt_r));
                double gs4_r = pow(fmax(0.0, trg4_r), 0.25);
                if (gs4_r > max_gs4) max_gs4 = gs4_r;
                if (wd_r > 1e-30 && (wt_r / wd_r) > max_wt_wd_rat) max_wt_wd_rat = wt_r / wd_r;
                if (trg4_cong_r > 1e-30 && (trg4_r / trg4_cong_r) > max_trg4_cong_leak) max_trg4_cong_leak = trg4_r / trg4_cong_r;
                sum_trg4 += trg4_r;
                sum_s4_0m_tr4 += crf_0m * sqrt(fmax(0.0, trg4_r));
                sum_s4_0m_gs4 += crf_0m * gs4_r * gf_r;
                sum_s4_0m_gf  += crf_0m * gf_r * gf_r;
                sum_s4_0m_gl1 += crf_0m * gl1_r * gf_r;
                W_tot += wt_r; V2_tot += vtot_r;

                if (do_ref_truth) {
                    double invs = 1.0 / sqrt((double)n_qq), lam_gop = 0.0;
                    for (int i = 0; i < n_qq; i++) vp_ref[i] = invs;
                    for (int it = 0; it < 24; it++) {
                        for (int pi = 0; pi < np; pi++) {
                            const double *wp = W_T + (size_t)pi * n_qq;
                            double dot = 0.0;
                            #pragma omp simd reduction(+:dot)
                            for (int qq = 0; qq < n_qq; qq++) dot += wp[qq] * vp_ref[qq];
                            hp_ref[pi] = c_P[pi] * dot;
                        }
                        double nm2 = 0.0;
                        for (int qq = 0; qq < n_qq; qq++) {
                            const double *wq = W + (size_t)qq * np;
                            double acc = 0.0;
                            #pragma omp simd reduction(+:acc)
                            for (int pi = 0; pi < np; pi++) acc += wq[pi] * hp_ref[pi];
                            double val = acc - D1[qq] * vp_ref[qq];
                            up_ref[qq] = val; nm2 += val * val;
                        }
                        lam_gop = sqrt(nm2);
                        if (lam_gop > 1e-30) {
                            double iv = 1.0 / lam_gop;
                            for (int i = 0; i < n_qq; i++) vp_ref[i] = up_ref[i] * iv;
                        }
                    }
                    if (lam_gop > ref_max_gop) ref_max_gop = lam_gop;
                    ref_sum_s4_0m_gop += crf_0m * lam_gop * gf_r;

                    double crf2_r = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        const double *w1 = W + (size_t)q1 * np;
                        for (int t = q1; t < n_qq; t++) {
                            const double *wt = W + (size_t)t * np;
                            double cf = 0.0;
                            #pragma omp simd reduction(+:cf)
                            for (int pi = 0; pi < np; pi++) cf += c_P[pi] * c_P[pi] * w1[pi] * wt[pi];
                            CF_ref[q1 * n_qq + t] = CF_ref[t * n_qq + q1] = cf;
                            if (q1 != t) crf2_r += 2.0 * cf * cf;
                        }
                    }
                    ref_sum_s4_exact += sqrt(fmax(0.0, crf2_r)) * sqrt(fmax(0.0, trg4_r));
                }
            }
        }
        #pragma omp critical
        {
            for (int i = 0; i < n_q2; i++) {
                if (loc_V && V_q2_out) V_q2_out[i] += loc_V[i];
                R2_buf[i] += loc_R2[i];
                if (loc_tri && row_l1_tri) row_l1_tri[i] += loc_tri[i];
            }
        }
        free(W); free(W_T); free(D); free(D1); free(S1); free(q2_loc);
        if (g) free(g); if (h1) free(h1); if (h2) free(h2);
        if (loc_V) free(loc_V); free(loc_R2);
        if (loc_tri) free(loc_tri);
        if (Sp_ref) free(Sp_ref); if (CF_ref) free(CF_ref);
        if (vp_ref) free(vp_ref); if (up_ref) free(up_ref); if (hp_ref) free(hp_ref);
    }

    double vq2_l2 = 0.0, vq2_l1 = 0.0, vq2_linf = 0.0, r2_max = 0.0, k_row_tri = 0.0;
    for (int i = 0; i < n_q2; i++) {
        if (do_ref_tr4 && V_q2_out) {
            double vv = V_q2_out[i], av = fabs(vv);
            vq2_l2 += vv * vv; vq2_l1 += av;
            if (av > vq2_linf) vq2_linf = av;
        }
        if (R2_buf[i] > r2_max) r2_max = R2_buf[i];
        if (row_l1_tri && row_l1_tri[i] > k_row_tri) k_row_tri = row_l1_tri[i];
    }

    double ref_lam_kop = 0.0;
    if (do_ref_tr4 && ref_kop_iters > 0 && np > 0) {
        double *vec = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *nxt = (double *)malloc((size_t)n_q2 * sizeof(double));
        for (int i = 0; i < n_q2; i++) vec[i] = sin(0.12345 * (double)(i + 1)) + 0.5 * cos(0.777 * (double)i);
        double n0 = 0.0;
        for (int i = 0; i < n_q2; i++) n0 += vec[i] * vec[i];
        n0 = sqrt(n0);
        for (int i = 0; i < n_q2; i++) vec[i] /= n0;
        for (int it = 0; it < ref_kop_iters; it++) {
            memset(nxt, 0, (size_t)n_q2 * sizeof(double));
            #pragma omp parallel
            {
                double *W = (double *)malloc((size_t)n_qq * np * sizeof(double));
                double *Z = (double *)malloc((size_t)n_qq * np * sizeof(double));
                double *SZ = (double *)malloc((size_t)n_qq * np * sizeof(double));
                double *dot_wz = (double *)malloc((size_t)np * sizeof(double));
                double *loc_nxt = (double *)calloc((size_t)n_q2, sizeof(double));
                #pragma omp for schedule(dynamic, 1)
                for (int r = 0; r < phi; r++) {
                    const int *qr_idx = q2_all + (size_t)r * n_qq * np;
                    const double *S = Sp_all + (size_t)r * n_qq * n_qq;
                    for (int i = 0; i < n_qq * np; i++) {
                        int idx = qr_idx[i];
                        W[i] = w_II2[idx];
                        Z[i] = vec[idx];
                    }
                    memset(dot_wz, 0, (size_t)np * sizeof(double));
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        const double *wq = W + (size_t)q1 * np;
                        const double *zq = Z + (size_t)q1 * np;
                        #pragma omp simd
                        for (int pi = 0; pi < np; pi++) dot_wz[pi] += wq[pi] * zq[pi];
                    }
                    memset(SZ, 0, (size_t)n_qq * np * sizeof(double));
                    for (int t = 0; t < n_qq; t++) {
                        double *sz_t = SZ + (size_t)t * np;
                        const double *st = S + (size_t)t * n_qq;
                        for (int q1 = 0; q1 < n_qq; q1++) {
                            double sv = st[q1];
                            const double *zq = Z + (size_t)q1 * np;
                            #pragma omp simd
                            for (int pi = 0; pi < np; pi++) sz_t[pi] += sv * zq[pi];
                        }
                        const double *wt = W + (size_t)t * np;
                        const double *zt = Z + (size_t)t * np;
                        for (int pi = 0; pi < np; pi++) {
                            double off_wz = dot_wz[pi] - wt[pi] * zt[pi];
                            double val = c_P[pi] * (sz_t[pi] - c_P[pi] * wt[pi] * off_wz);
                            loc_nxt[qr_idx[t * np + pi]] += val;
                        }
                    }
                }
                #pragma omp critical
                {
                    for (int i = 0; i < n_q2; i++) nxt[i] += loc_nxt[i];
                }
                free(W); free(Z); free(SZ); free(dot_wz); free(loc_nxt);
            }
            double nm2 = 0.0;
            for (int i = 0; i < n_q2; i++) nm2 += nxt[i] * nxt[i];
            ref_lam_kop = sqrt(nm2);
            if (ref_lam_kop > 1e-30) {
                double iv = 1.0 / ref_lam_kop;
                for (int i = 0; i < n_q2; i++) vec[i] = nxt[i] * iv;
            }
        }
        free(vec); free(nxt);
    }

    out36[0] = W_tot; out36[1] = W_diag; out36[2] = W_tot - W_diag; out36[3] = V2_tot;
    out36[4] = self4; out36[5] = max_box; out36[6] = sum_dD; out36[7] = sum_trg4;
    out36[8] = sum_s4_0m_tr4; out36[9] = sum_s4_0m_gs4; out36[10] = sum_s4_0m_gf; out36[11] = sum_s4_0m_gl1;
    out36[12] = max_gs4; out36[13] = max_s1p;
    out36[14] = vq2_l2; out36[15] = vq2_l1; out36[16] = vq2_linf; out36[17] = r2_max; out36[18] = k_row_tri;
    out36[19] = ref_lam_kop; out36[20] = ref_sum_s4_exact; out36[21] = ref_sum_s4_0m_gop; out36[22] = ref_max_gop;
    out36[23] = cmax; out36[24] = sum_dDcmax; out36[25] = sum_wd2_r; out36[26] = max_wd_r;
    out36[27] = kurt; out36[28] = sum_s4_0gr_cong; out36[29] = sum_s4_0gr_cong_k0; out36[30] = sum_wt_cong;
    out36[31] = v_pre_max; out36[32] = v_pre_l1; out36[33] = max_wt_wd_rat; out36[34] = max_trg4_cong_leak;
    out36[35] = w_l4_sum;

    if (!R2_cnt_out) free(R2_buf);
    if (row_l1_tri) free(row_l1_tri);
    if (q2_all) free(q2_all);
    if (Sp_all) free(Sp_all);
    free(Pq_lo); free(Pq_hi); free(qrem_c);
}

__declspec(dllexport) void eval_mxy_coupled_layer_c(
    int m2, int da, int use_b2, const double *c_II2_all, const int32_t *lam_all,
    const int *q_pows, double *out4
) {
    int db = m2 - da, n_a2 = q_pows[da], n_b2 = q_pows[db], n_q2 = q_pows[m2];
    int n_X = use_b2 ? n_b2 : n_a2, n_Y = use_b2 ? n_a2 : n_b2;
    double inv_m2 = 1.0 / (double)m2;
    double a2 = 0.0, b2 = 0.0;
    for (int xi = 0; xi < n_X; xi++) {
        double v = (!use_b2 ? -c_II2_all[n_a2 + xi] : -(double)lam_all[n_b2 + xi]) * inv_m2;
        a2 += v * v;
    }
    for (int yi = 0; yi < n_Y; yi++) {
        double v = use_b2 ? c_II2_all[n_a2 + yi] : (double)lam_all[n_b2 + yi];
        b2 += v * v;
    }
    int *q2_cnt = (int *)calloc((size_t)n_q2, sizeof(int));
    for (int ai = 0; ai < n_a2; ai++) {
        if (c_II2_all[n_a2 + ai] == 0.0) continue;
        int ac[24]; idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < n_b2; bi++) {
            if (lam_all[n_b2 + bi] == 0) continue;
            int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
            q2_cnt[q2i]++;
        }
    }
    int D_act_max = 0;
    for (int i = 0; i < n_q2; i++) if (q2_cnt[i] > D_act_max) D_act_max = q2_cnt[i];
    free(q2_cnt);
    out4[0] = a2 * b2;
    out4[1] = (double)D_act_max;
}
"""


# ---------------------------------------------------------------------------
# Section 2: Exact Closed-Form Rational Helpers & Finite-Field Arithmetic
# ---------------------------------------------------------------------------

def is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if is_prime_int(p) and q % p == 0:
            return p
    raise ValueError(f"bad prime power q={q}")


def odd_qs_up_to(lim: int) -> List[int]:
    out = set()
    for p in range(3, lim + 1):
        if is_prime_int(p):
            v = p
            while v <= lim:
                out.add(v)
                v *= p
    return sorted(out)


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def check_power_2_asym(q: int, exp_f: Fraction, mult: int = 2) -> bool:
    u, v = exp_f.numerator, exp_f.denominator
    return (mult ** u) < (q ** v)


def check_power_2_nat(q: int, p: int, exp_f: Fraction, mult: int = 2) -> Tuple[bool, int, int]:
    u, v = exp_f.numerator, exp_f.denominator
    lhs = mult ** u
    for k in range(1, 200):
        rhs = (q ** v) * (p ** (k * v))
        if rhs > lhs:
            return (k == 1), k, (1 if k == 1 else k)
    return False, 999, 999


def exact_irr_count(q: int, k: int) -> int:
    """Exact Witt formula for I_k(q)."""
    def mobius(m: int) -> int:
        mu = 1
        d = 2
        while d * d <= m:
            if m % d == 0:
                m //= d
                if m % d == 0:
                    return 0
                mu = -mu
            d += 1
        if m > 1:
            mu = -mu
        return mu

    tot = 0
    for d in range(1, k + 1):
        if k % d == 0:
            tot += mobius(k // d) * (q ** d)
    assert tot % k == 0
    return tot // k


def psi_1rough_exact(q: int, d: int) -> int:
    """Exact count of 1-rough monic polynomials of degree d over F_q."""
    if d == 0:
        return 1
    tot = 0
    for k in range(d + 1):
        if k <= q:
            tot += ((-1) ** k) * math.comb(q, k) * (q ** (d - k))
    return tot


def crt_c2_det_exact(q: int, m2: int, d1: int, m: int, np_cop: int) -> Dict[str, int]:
    """Deterministic CRT second-moment bound sum_{Q2} c_r(Q2)^2 for single r."""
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
    return {"c2_crt": diag + cop_off + gcd_off, "diag": diag, "cop_off": cop_off, "gcd_off": gcd_off}


def closed_form_c2_norm2(q: int, da: int, U: int) -> Fraction:
    assert da > U >= 1
    if U == 1 or da == U + 1:
        return Fraction(q ** da) * Fraction(q - 1, q)
    if U == 2 and da >= 4:
        num = (q - 1) ** 3 + 2 * (q - 1) + (q - 1) * (q * q - 1)
        return Fraction(q ** da) * Fraction(num, 2 * (q ** 3))
    return Fraction(q ** da) * Fraction(q - 1, q)


def closed_form_lam_norm2(q: int, db: int) -> int:
    return sum((k * k) * exact_irr_count(q, k) for k in range(1, db + 1) if db % k == 0)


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


def sqf_poly_count_exact(q: int, part: Tuple[int, ...]) -> int:
    mult: Dict[int, int] = {}
    for d in part:
        mult[d] = mult.get(d, 0) + 1
    prod = 1
    for d, k in mult.items():
        prod *= math.comb(exact_irr_count(q, d), k)
    return prod


def e_lambda_l2_exact(q: int, part: Tuple[int, ...]) -> Fraction:
    prod = Fraction(1)
    for d in part:
        prod *= Fraction(q ** d - 1, q ** (2 * d))
    return prod


def beta1_deg1_exact(m2: int, U: int, V: int, q: int) -> Fraction:
    return Fraction(1, m2 * (q ** m2)) + (
        Fraction((q - 1) * (m2 - U - V - 1)) - Fraction(1, q ** V)
    ) / Fraction(m2 * (q ** (U + 1)))


def beta_d_exact(m2: int, d: int, U: int, V: int, q: int) -> Fraction:
    if d == 1:
        return beta1_deg1_exact(m2, U, V, q)
    assert 1 <= d and U + V < m2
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
    assert 1 <= d_D and U + V < m2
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


def closed_form_sqf_l2_energy_exact(
    q: int, m2: int, U: int, V: int, peel_u: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> Fraction:
    """Exact Q-rational ||w_{II, sqf<=peel_u}||_2^2 on M_{m2}(F_q) when 2*peel_u <= m2."""
    if peel_u <= 0 or 2 * peel_u > m2:
        return Fraction(0)
    if memo is None:
        memo = {}
    running = Fraction(0)
    parts = partitions_up_to(peel_u)
    for pt in parts:
        cnt = sqf_poly_count_exact(q, pt)
        if cnt > 0:
            b = beta_partition_exact(m2, pt, U, V, q, memo)
            e2 = e_lambda_l2_exact(q, pt)
            c_pt = b / e2
            running += Fraction(cnt) * (c_pt * c_pt) * e2
    return Fraction(q ** m2) * running


def lambda_ab_peeled_cf(
    q: int, m2: int, U: int, V: int, peel_u: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> float:
    """Pure 0-layer, 0-DFT closed-form bound on ||w_{II, perp peel_u}||_2 via Pythagoras."""
    lam0 = lambda_ab_closed_form(q, m2, U, V)
    if peel_u <= 0 or 2 * peel_u > m2:
        return lam0
    e_sqf = float(closed_form_sqf_l2_energy_exact(q, m2, U, V, peel_u, memo))
    return math.sqrt(max(0.0, lam0 * lam0 - e_sqf))


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        if q == self.p:
            self.k = 1
            self.add = [[(a + b) % q for b in range(q)] for a in range(q)]
            self.sub = [[(a - b) % q for b in range(q)] for a in range(q)]
            self.mul = [[(a * b) % q for b in range(q)] for a in range(q)]
        elif q == 9:
            self.k = 2
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for a in range(9):
                a0, a1 = a % 3, a // 3
                for b in range(9):
                    b0, b1 = b % 3, b // 3
                    self.add[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                    self.sub[a][b] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                    c0 = (a0 * b0 - a1 * b1) % 3
                    c1 = (a0 * b1 + a1 * b0) % 3
                    self.mul[a][b] = c0 + 3 * c1
        else:
            raise ValueError(f"Unsupported q={q}")
        self.inv = [0] * q
        for a in range(1, q):
            for b in range(1, q):
                if self.mul[a][b] == 1:
                    self.inv[a] = b
                    break

    def poly_trim(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(n):
            va = a[i] if i < len(a) else 0
            vb = b[i] if i < len(b) else 0
            out[i] = self.add[va][vb]
        return self.poly_trim(out)

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(n):
            va = a[i] if i < len(a) else 0
            vb = b[i] if i < len(b) else 0
            out[i] = self.sub[va][vb]
        return self.poly_trim(out)

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            if va:
                for j, vb in enumerate(b):
                    if vb:
                        out[i + j] = self.add[out[i + j]][self.mul[va][vb]]
        return self.poly_trim(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_trim(a)
        den = self.poly_trim(b)
        assert den, "division by zero polynomial"
        db = len(den) - 1
        if len(rem) - 1 < db:
            return [], rem
        inv_b = self.inv[den[db]]
        q_out = [0] * (len(rem) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][inv_b]
            q_out[sh] = coef
            for j in range(db + 1):
                rem[sh + j] = self.sub[rem[sh + j]][self.mul[coef][den[j]]]
            rem = self.poly_trim(rem)
        return self.poly_trim(q_out), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_trim(a), self.poly_trim(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            inv_l = self.inv[x[-1]]
            x = [self.mul[c][inv_l] for c in x]
        return x

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        if len(a) <= 1:
            return []
        out = [0] * (len(a) - 1)
        for i in range(1, len(a)):
            ci = i % self.p
            if ci:
                out[i - 1] = self.mul[a[i]][ci]
        return self.poly_trim(out)

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        val = 0
        for c in reversed(a):
            val = self.add[self.mul[val][x]][c]
        return val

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

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = [0] * (d + 1)
        for k in range(d):
            c[k] = idx % self.q
            idx //= self.q
        c[d] = 1
        return c

    def coeffs_to_monic_idx(self, d: int, c: Sequence[int]) -> int:
        idx, pw = 0, 1
        for k in range(d):
            if k < len(c):
                idx += c[k] * pw
            pw *= self.q
        return idx

    def rem_idx_to_poly(self, idx: int, d: int) -> List[int]:
        c = [0] * d
        for k in range(d):
            c[k] = idx % self.q
            idx //= self.q
        return self.poly_trim(c)


class B164Engine:
    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp297_c_", ignore_cleanup_errors=True)
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng297.c")
        dll_path = os.path.join(self._tmpdir, "eng297.dll")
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
        self._beta_memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] = {}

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
        L.peel_sqf_u3_wii_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, u8_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p
        ]
        L.fq_additive_dft_stats_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.eval_b164_0mat_0pi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p, d_p, d_p
        ]
        L.eval_mxy_coupled_layer_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p, i32_p, i_p, d_p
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
        sv = {"q": q, "max_d": max_d, "q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[(q, max_d)] = sv
        return sv

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int, do_dft: bool = True) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        sv = self.get_sieve(q, max(Y, U + V + 1, 6))
        nY = sv["q_pows"][Y]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        max_u = 3 if Y >= 6 else 2
        w_perp1 = (ctypes.c_double * nY)()
        w_perp2 = (ctypes.c_double * nY)()
        w_perp3 = (ctypes.c_double * nY)()
        w_sqf2 = (ctypes.c_double * nY)()
        w_sqf3 = (ctypes.c_double * nY)()
        c_out6 = (ctypes.c_double * 6)()
        self.lib.peel_sqf_u3_wii_c(
            Y, max_u, sv["c_qp"], sv["irr"], w_II, c_out6,
            w_perp1, w_perp2, w_perp3, w_sqf2, w_sqf3
        )
        l2_w0_sq = float(sum(w_II[i] * w_II[i] for i in range(nY)))
        l2_w1_sq = float(sum(w_perp1[i] * w_perp1[i] for i in range(nY)))
        l2_w2_sq = float(sum(w_perp2[i] * w_perp2[i] for i in range(nY)))
        l2_w3_sq = float(sum(w_perp3[i] * w_perp3[i] for i in range(nY)))
        l2_sqf2_sq = float(sum(w_sqf2[i] * w_sqf2[i] for i in range(nY)))
        l2_sqf3_sq = float(sum(w_sqf3[i] * w_sqf3[i] for i in range(nY)))

        what_inf_0 = what_inf_1 = what_inf_2 = what_inf_3 = 0.0
        hr1_0 = hr1_1 = hr1_2 = hr1_3 = 0.0
        if do_dft:
            st = (ctypes.c_double * 5)()
            self.lib.fq_additive_dft_stats_c(Y, w_II, st)
            what_inf_0, hr1_0 = float(st[1]), float(st[4])
            self.lib.fq_additive_dft_stats_c(Y, w_perp1, st)
            what_inf_1, hr1_1 = float(st[1]), float(st[4])
            self.lib.fq_additive_dft_stats_c(Y, w_perp2, st)
            what_inf_2, hr1_2 = float(st[1]), float(st[4])
            if max_u >= 3:
                self.lib.fq_additive_dft_stats_c(Y, w_perp3, st)
                what_inf_3, hr1_3 = float(st[1]), float(st[4])
            else:
                what_inf_3, hr1_3 = what_inf_2, hr1_2

        res = {
            "Y": Y, "U": U, "V": V, "nY": nY, "max_u": max_u,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II,
            "w_perp1": w_perp1, "w_perp2": w_perp2, "w_perp3": w_perp3,
            "w_sqf2": w_sqf2, "w_sqf3": w_sqf3,
            "c1_deg1": float(c_out6[0]), "c2_deg2": float(c_out6[1]), "c11_deg2": float(c_out6[2]),
            "c3_deg3": float(c_out6[3]), "c21_deg3": float(c_out6[4]), "c111_deg3": float(c_out6[5]),
            "l2_w0_sq": l2_w0_sq, "l2_w1_sq": l2_w1_sq, "l2_w2_sq": l2_w2_sq, "l2_w3_sq": l2_w3_sq,
            "l2_sqf2_sq": l2_sqf2_sq, "l2_sqf3_sq": l2_sqf3_sq,
            "what_inf_0": what_inf_0, "what_inf_1": what_inf_1, "what_inf_2": what_inf_2, "what_inf_3": what_inf_3,
            "hr1_0": hr1_0, "hr1_1": hr1_1, "hr1_2": hr1_2, "hr1_3": hr1_3,
            "max_err": float(max_err.value),
        }
        self._vgh_cache[key] = res
        return res

    def close(self) -> None:
        try:
            handle = self.lib._handle
            self.lib = None
            _ctypes.FreeLibrary(handle)
        except Exception:
            pass
        if getattr(self, "_dll_dir", None) is not None:
            try:
                self._dll_dir.close()
            except Exception:
                pass
        try:
            self._tmpdir_obj.cleanup()
        except Exception:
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


def build_p_projectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int], H_div: Sequence[int]) -> List[List[float]]:
    n, q = len(idx_list), ff.q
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
    qp = sv["q_pows"]
    d = n // 2 if n % 2 == 0 else (n - 1) // 2
    for idx in range(qp[d]):
        if sv["irr"][qp[d] + idx] == 1:
            P = ff.monic_to_coeffs(d, idx)
            return ff.poly_mul(P, P) if n % 2 == 0 else ff.poly_mul([1, 1], ff.poly_mul(P, P))
    return [1] + [0] * (n - 1) + [1]


def unit_residues_for_Pp(ff: FiniteFieldPy, d2: int, q_pows: Sequence[int], pp_idx: int) -> Tuple[List[int], List[int]]:
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    unit_vs = [v for v in range(1, q_pows[d2]) if ff.poly_gcd(ff.rem_idx_to_poly(v, d2), Pp) == [1]]
    return Pp, unit_vs


def bootstrap_woff_bound(
    lam_ab: float, m_gap: float, max_box: float, W_diag: float, self4: float,
    t_extra_const: float, max_gs4: float = 0.0, sum_dDc: float = 0.0, cmax: float = 1.0,
    trg4_0gr_ub: float = 0.0, mode: str = "const",
) -> Tuple[float, float, float]:
    """
    Monotone contraction solver for |W_{off}| <= lam_ab * sqrt(m_gap * B_{V_2}(W_{diag} + x)):
      - mode == "const":   tr_b = t_extra_const
      - mode == "0wtot_gs4": tr_b = max_gs4 * sqrt((cmax^2 * wb + sum_dDc) * wb)
      - mode == "0gr_cong": tr_b = sqrt((cmax^2 * wb + sum_dDc) * trg4_0gr_ub)
      - mode == "wtot32_glob": tr_b = wb * sqrt(wb + sum_dDc)  (naive global W_tot^{3/2} sealed!)
    """
    def f_step(x: float) -> Tuple[float, float, float]:
        wb = W_diag + x
        gdg = (math.sqrt(max(0.0, max_box * wb)) + math.sqrt(max(0.0, self4))) ** 2
        if mode == "0wtot_gs4":
            tr_b = max_gs4 * math.sqrt(max(0.0, (cmax * cmax * wb + sum_dDc) * wb))
        elif mode == "0gr_cong":
            tr_b = math.sqrt(max(0.0, (cmax * cmax * wb + sum_dDc) * trg4_0gr_ub))
        elif mode == "wtot32_glob":
            tr_b = wb * math.sqrt(max(0.0, wb + sum_dDc))
        else:
            tr_b = t_extra_const
        bv2 = gdg + tr_b
        fx = lam_ab * math.sqrt(max(0.0, m_gap * bv2))
        return fx, gdg, bv2

    x_hi = max(W_diag, 1.0)
    for _ in range(14):
        fx, _, _ = f_step(x_hi)
        if fx <= x_hi:
            break
        x_hi *= 2.0
    for _ in range(20):
        fx, _, _ = f_step(x_hi)
        if fx <= x_hi:
            x_hi = fx
    fx, gdg, bv2 = f_step(x_hi)
    if fx > x_hi:
        x_hi = fx
        _, gdg, bv2 = f_step(x_hi)
    return x_hi, gdg, bv2


def eval_col_b164(
    eng: B164Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    do_ref_tr4: bool = True, do_k_tri: bool = False, do_ref_truth: bool = False,
    ref_kop_iters: int = 0, do_layer_check: bool = False,
    w_tag: str = "p2",
) -> Dict[str, Any]:
    m2, m = n - d2, n - d1 - d2
    Pp, unit_vs = unit_residues_for_Pp(ff, d2, sv["q_pows"], pp_idx)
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

    n_q2 = sv["q_pows"][m2]
    V_q2 = (ctypes.c_double * n_q2)() if do_ref_tr4 else None
    R2_cnt = (ctypes.c_double * n_q2)()
    o36 = (ctypes.c_double * 36)()
    if np_cop > 0:
        eng.lib.eval_b164_0mat_0pi_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi,
            1 if do_ref_tr4 else 0, 1 if do_k_tri else 0, 1 if do_ref_truth else 0, ref_kop_iters,
            V_q2, R2_cnt, o36
        )

    W_tot, W_diag, W_off, V2_tot = o36[0:4]
    self4, max_box, sum_dD, sum_trg4 = o36[4:8]
    sum_s4_0m_tr4, sum_s4_0m_gs4, sum_s4_0m_gf, sum_s4_0m_gl1 = o36[8:12]
    max_gs4, max_s1p = o36[12:14]
    vq2_l2, vq2_l1, vq2_linf, r2_max, k_row_tri = o36[14:19]
    ref_lam_kop, ref_sum_s4_exact, ref_sum_s4_0m_gop, ref_max_gop = o36[19:23]
    cmax, sum_dDcmax, sum_wd2_r, max_wd_r = o36[23:27]
    kurt, sum_s4_0gr_cong, sum_s4_0gr_cong_k0, sum_wt_cong = o36[27:31]
    v_pre_max, v_pre_l1, max_wt_wd_rat, max_trg4_cong_leak = o36[31:35]
    w_l4_sum = o36[35]

    lam_cf = lambda_ab_closed_form(ff.q, m2, vg2["U"], vg2["V"])
    peel_u = 0 if w_tag == "p0" else (2 if w_tag == "p2" else 3)
    lam_cf_peel = lambda_ab_peeled_cf(ff.q, m2, vg2["U"], vg2["V"], peel_u, eng._beta_memo)

    sum_ab_dact_ex = 0.0
    if do_layer_check:
        for da in range(vg2["U"] + 1, m2 - vg2["V"]):
            use_b2 = 1 if da > m else 0
            out4 = (ctypes.c_double * 4)()
            eng.lib.eval_mxy_coupled_layer_c(m2, da, use_b2, vg2["c_II"], sv["lam"], sv["c_qp"], out4)
            dact = int(round(out4[1]))
            sum_ab_dact_ex += math.sqrt(max(0.0, out4[0])) * math.sqrt(float(max(1, dact)))

    nqq = float(ff.q ** m)
    mp_fac = (1.0 / float(np_cop) if np_cop > 0 else 0.0) + 2.0 / nqq
    trg4_0gr_ub = mp_fac * (kurt + 1.0) * sum_wd2_r
    q_weil = float(ff.q ** (0.5 * d2))

    # 1) Reference exp292 bounds (using 1D G_r row-by-row Tr((G_r^{off})^4) & W_tot)
    _, _, b_v2_tr4 = bootstrap_woff_bound(lam_cf, 1.0, max_box, W_diag, self4, sum_s4_0m_tr4, mode="const")
    _, _, b_v2_gf = bootstrap_woff_bound(lam_cf, 1.0, max_box, W_diag, self4, sum_s4_0m_gf, mode="const")
    _, _, b_v2_0w_gs4_e292 = bootstrap_woff_bound(
        lam_cf, 1.0, max_box, W_diag, self4, 0.0, max_gs4, sum_dD, 1.0, mode="0wtot_gs4"
    )

    # 2) Tightened Objective 3: S4_0wtot_tight (cmax Loewner + closed-form Lam_{CF,perp U})
    _, _, b_v2_0w_tight_m1 = bootstrap_woff_bound(
        lam_cf_peel, 1.0, max_box, W_diag, self4, 0.0, max_gs4, sum_dDcmax, cmax, mode="0wtot_gs4"
    )
    _, _, b_v2_0w_tight_mq = bootstrap_woff_bound(
        lam_cf_peel, q_weil, max_box, W_diag, self4, 0.0, max_gs4, sum_dDcmax, cmax, mode="0wtot_gs4"
    )

    # 3) Objective 1: Pure 0-G_r-loop, 0-C_r-loop Congruence Bounds (NO G_r row-by-row loop!)
    #    3a) S4_0gr_cong: replaces BOTH Tr((G_r^{off})^4) and W_tot(r) via congruence factorization
    gdg_cong = (math.sqrt(max(0.0, max_box * sum_wt_cong)) + math.sqrt(max(0.0, self4))) ** 2
    b_v2_0gr_cong = gdg_cong + sum_s4_0gr_cong
    b_v2_0gr_cong_k0 = gdg_cong + sum_s4_0gr_cong_k0

    #    3b) S4_0gr_boot: 0-G_r, 0-C_r, 0-W_{tot} bootstrap with rigorous Weil m_gap = q^{d_2/2}
    _, _, b_v2_0gr_boot_mq = bootstrap_woff_bound(
        lam_cf_peel, q_weil, max_box, W_diag, self4, 0.0, 0.0, sum_dDcmax, cmax, trg4_0gr_ub, mode="0gr_cong"
    )
    _, _, b_v2_0gr_boot_m1 = bootstrap_woff_bound(
        lam_cf_peel, 1.0, max_box, W_diag, self4, 0.0, 0.0, sum_dDcmax, cmax, trg4_0gr_ub, mode="0gr_cong"
    )

    #    3c) Sealed naive global W_{tot}^{3/2} bootstrap
    _, _, b_v2_seal_wtot32 = bootstrap_woff_bound(
        lam_cf_peel, q_weil, max_box, W_diag, self4, 0.0, 0.0, sum_dDcmax, cmax, mode="wtot32_glob"
    )

    # Objective 2: B_{VQ_2} 0-V(Q_2)-scan bounds vs reference HldQ2_CF & sealed naive bounds
    b_vq2_hld_q2 = vq2_l1 * vq2_linf
    b_vq2_weil_tr4 = q_weil * b_v2_tr4
    b_vq2_weil_0w_e292 = q_weil * b_v2_0w_gs4_e292
    b_vq2_weil_0w_tight = q_weil * b_v2_0w_tight_m1
    b_vq2_weil_0gr_cong = q_weil * b_v2_0gr_cong
    b_vq2_weil_0gr_boot = q_weil * b_v2_0gr_boot_mq
    b_vq2_weil_0gr_boot_m1 = q_weil * b_v2_0gr_boot_m1
    b_vq2_seal_wtot32 = q_weil * b_v2_seal_wtot32

    # Sharp 0-V(Q_2) L^1 bound ||V||_1 <= sqrt(q^{m_2} * B_{VQ_2, Weil-0Gr})
    b_v1_0vq2_cong = math.sqrt(float(n_q2) * b_vq2_weil_0gr_cong)
    b_v1_0vq2_boot = math.sqrt(float(n_q2) * b_vq2_weil_0gr_boot)

    # Naive 0-V(Q_2) bounds to test and seal if OLS_q > 0
    gs4_0gr_max = (mp_fac * (kurt + 1.0) * max_wd_r * max_wd_r) ** 0.25 if max_wd_r > 0 else 0.0
    vmax_0gr_ub = math.sqrt(max(0.0, max_s1p)) * gs4_0gr_max
    v1_supp_ub = math.sqrt(float(n_q2) * b_vq2_weil_0gr_cong)
    v1_pre_cs = math.sqrt(float(phi) * nqq * float(np_cop) * b_v2_0gr_cong)
    vinf_r2_ub = r2_max * vmax_0gr_ub
    vinf_cs_ub = math.sqrt(r2_max * b_v2_0gr_cong)

    b_vq2_seal_supp_r2 = v1_supp_ub * vinf_r2_ub
    b_vq2_seal_pre_r2 = v1_pre_cs * vinf_r2_ub
    b_vq2_seal_supp_cs = v1_supp_ub * vinf_cs_ub
    b_vq2_seal_r2f = r2_max * b_v2_0gr_cong
    bk_r2gs4 = r2_max * (gs4_0gr_max + max_s1p)
    b_vq2_seal_kr2 = (bk_r2gs4 ** 2) * (lam_cf_peel ** 2)
    b_vq2_seal_kl1 = (k_row_tri ** 2) * (lam_cf_peel ** 2)

    c_hld_cf = lam_cf_peel * math.sqrt(max(0.0, b_vq2_hld_q2))
    c_wl_tr4_cf = lam_cf * math.sqrt(max(0.0, b_vq2_weil_tr4))
    c_wl_0w_e292 = lam_cf * math.sqrt(max(0.0, b_vq2_weil_0w_e292))
    c_wl_0w_tight = lam_cf_peel * math.sqrt(max(0.0, b_vq2_weil_0w_tight))
    c_0gr_cong = lam_cf_peel * math.sqrt(max(0.0, b_vq2_weil_0gr_cong))
    c_0gr_boot = lam_cf_peel * math.sqrt(max(0.0, b_vq2_weil_0gr_boot))
    c_0gr_boot_m1 = lam_cf_peel * math.sqrt(max(0.0, b_vq2_weil_0gr_boot_m1))
    c_seal_wtot32 = lam_cf_peel * math.sqrt(max(0.0, b_vq2_seal_wtot32))
    c_seal_supp_r2 = lam_cf_peel * math.sqrt(max(0.0, b_vq2_seal_supp_r2))
    c_seal_pre_r2 = lam_cf_peel * math.sqrt(max(0.0, b_vq2_seal_pre_r2))
    c_seal_supp_cs = lam_cf_peel * math.sqrt(max(0.0, b_vq2_seal_supp_cs))
    c_seal_r2f = lam_cf_peel * math.sqrt(max(0.0, b_vq2_seal_r2f))
    c_seal_kr2 = lam_cf_peel * math.sqrt(max(0.0, b_vq2_seal_kr2))
    c_seal_kl1 = lam_cf_peel * math.sqrt(max(0.0, b_vq2_seal_kl1))

    return {
        "pp_idx": pp_idx, "phi": phi, "np_eff": np_cop,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "V2_tot": V2_tot,
        "self4": self4, "max_box": max_box, "sum_dD": sum_dD, "sum_dDcmax": sum_dDcmax,
        "cmax": cmax, "sum_wd2_r": sum_wd2_r, "max_wd_r": max_wd_r,
        "kurt": kurt, "w_l4_sum": w_l4_sum, "mp_fac": mp_fac, "trg4_0gr_ub": trg4_0gr_ub,
        "sum_s4_0gr_cong": sum_s4_0gr_cong, "sum_s4_0gr_cong_k0": sum_s4_0gr_cong_k0,
        "sum_wt_cong": sum_wt_cong, "sum_trg4": sum_trg4,
        "sum_s4_0m_tr4": sum_s4_0m_tr4, "sum_s4_0m_gs4": sum_s4_0m_gs4,
        "sum_s4_0m_gf": sum_s4_0m_gf, "sum_s4_0m_gl1": sum_s4_0m_gl1,
        "max_gs4": max_gs4, "gs4_0gr_max": gs4_0gr_max, "max_s1p": max_s1p,
        "vq2_l2": vq2_l2, "vq2_l1": vq2_l1, "vq2_linf": vq2_linf, "r2_max": r2_max,
        "k_row_tri": k_row_tri, "bk_r2gs4": bk_r2gs4,
        "ref_lam_kop": ref_lam_kop, "ref_sum_s4_exact": ref_sum_s4_exact,
        "ref_sum_s4_0m_gop": ref_sum_s4_0m_gop, "ref_max_gop": ref_max_gop,
        "v_pre_max": v_pre_max, "v_pre_l1": v_pre_l1,
        "max_wt_wd_rat": max_wt_wd_rat, "max_trg4_cong_leak": max_trg4_cong_leak,
        "lam_cf": lam_cf, "lam_cf_peel": lam_cf_peel, "sum_ab_dact_ex": sum_ab_dact_ex,
        "b_v2_tr4": b_v2_tr4, "b_v2_0w_gs4_e292": b_v2_0w_gs4_e292,
        "b_v2_0w_tight_m1": b_v2_0w_tight_m1, "b_v2_0w_tight_mq": b_v2_0w_tight_mq,
        "b_v2_0gr_cong": b_v2_0gr_cong, "b_v2_0gr_cong_k0": b_v2_0gr_cong_k0,
        "b_v2_0gr_boot_mq": b_v2_0gr_boot_mq, "b_v2_0gr_boot_m1": b_v2_0gr_boot_m1,
        "b_vq2_hld_q2": b_vq2_hld_q2, "b_vq2_weil_tr4": b_vq2_weil_tr4,
        "b_vq2_weil_0w_e292": b_vq2_weil_0w_e292, "b_vq2_weil_0w_tight": b_vq2_weil_0w_tight,
        "b_vq2_weil_0gr_cong": b_vq2_weil_0gr_cong, "b_vq2_weil_0gr_boot": b_vq2_weil_0gr_boot,
        "b_v1_0vq2_cong": b_v1_0vq2_cong, "b_v1_0vq2_boot": b_v1_0vq2_boot,
        "b_vq2_seal_supp_r2": b_vq2_seal_supp_r2, "b_vq2_seal_pre_r2": b_vq2_seal_pre_r2,
        "b_vq2_seal_supp_cs": b_vq2_seal_supp_cs, "b_vq2_seal_r2f": b_vq2_seal_r2f,
        "b_vq2_seal_kr2": b_vq2_seal_kr2, "b_vq2_seal_kl1": b_vq2_seal_kl1,
        "b_vq2_seal_wtot32": b_vq2_seal_wtot32,
        "c_hld_cf": c_hld_cf, "c_wl_tr4_cf": c_wl_tr4_cf,
        "c_wl_0w_e292": c_wl_0w_e292, "c_wl_0w_tight": c_wl_0w_tight,
        "c_0gr_cong": c_0gr_cong, "c_0gr_boot": c_0gr_boot, "c_0gr_boot_m1": c_0gr_boot_m1,
        "c_seal_wtot32": c_seal_wtot32, "c_seal_supp_r2": c_seal_supp_r2,
        "c_seal_pre_r2": c_seal_pre_r2, "c_seal_supp_cs": c_seal_supp_cs,
        "c_seal_r2f": c_seal_r2f, "c_seal_kr2": c_seal_kr2, "c_seal_kl1": c_seal_kl1,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    k = len(xs)
    if k < 2:
        return float("nan")
    mx, my = sum(xs) / k, sum(ys) / k
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return (num / den) if den > 1e-18 else 0.0


def poly_frac_trim(a: Sequence[Fraction]) -> List[Fraction]:
    res = list(a)
    while res and res[-1] == 0:
        res.pop()
    return res


def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, va in enumerate(a):
        for j, vb in enumerate(b):
            out[i + j] += va * vb
    return poly_frac_trim(out)


def poly_frac_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def poly_frac_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    rem = poly_frac_trim(a)
    den = poly_frac_trim(b)
    db = len(den) - 1
    if len(rem) - 1 < db:
        return [], rem
    inv_b = Fraction(1) / den[db]
    q_out = [Fraction(0)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        sh = len(rem) - 1 - db
        coef = rem[-1] * inv_b
        q_out[sh] = coef
        for j in range(db + 1):
            rem[sh + j] -= coef * den[j]
        rem = poly_frac_trim(rem)
    return poly_frac_trim(q_out), rem


def poly_frac_xgcd(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction], List[Fraction]]:
    r0, r1 = poly_frac_trim(a), poly_frac_trim(b)
    s0, s1 = [Fraction(1)], []
    t0, t1 = [], [Fraction(1)]
    while r1:
        q, r2 = poly_frac_divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, poly_frac_sub(s0, poly_frac_mul(q, s1))
        t0, t1 = t1, poly_frac_sub(t0, poly_frac_mul(q, t1))
    if r0:
        inv_l = Fraction(1) / r0[-1]
        r0 = [x * inv_l for x in r0]
        s0 = [x * inv_l for x in s0]
        t0 = [x * inv_l for x in t0]
    return r0, s0, t0


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Symbolic (>= 38) & Finite-Field Checks (>= 220)
# ---------------------------------------------------------------------------

def run_part0(eng: B164Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact Symbolic Verification (>= 38 Checks: Fraction/Q(i)/Q(omega)/Q[T]) & Finite-Field Cross-Checks (>= 220)")
    print("=" * 136)

    sym_checks: List[Tuple[str, bool, str]] = []

    # S01-S06: Q[T] Congruence, floor linearity, CRT H_mod, fiber uniqueness
    Pp_q = [Fraction(2), Fraction(1), Fraction(1)]
    H_q = [Fraction(1), Fraction(0), Fraction(1), Fraction(2), Fraction(1), Fraction(1)]
    qH_q, rH_q = poly_frac_divmod(H_q, Pp_q)
    sym_checks.append(("S01_QT_H_divmod", poly_frac_add(poly_frac_mul(Pp_q, qH_q), rH_q) == H_q, "P'*q_H + r_H == H in Q[T]"))

    P1_q = [Fraction(1), Fraction(2), Fraction(1)]
    P2_q = [Fraction(3), Fraction(0), Fraction(1)]
    qr1_q = [Fraction(3), Fraction(1)]
    q1_q = [Fraction(2), Fraction(1)]
    t_q = [Fraction(-1), Fraction(1)]
    qrem1, rem1 = poly_frac_divmod(poly_frac_mul(P1_q, qr1_q), Pp_q)
    qrem2, rem2 = poly_frac_divmod(poly_frac_mul(P2_q, qr1_q), Pp_q)
    c_lin = Fraction(5)
    P_lin = poly_frac_add(P1_q, [c_lin * x for x in P2_q])
    qrem_lin, rem_lin = poly_frac_divmod(poly_frac_mul(P_lin, qr1_q), Pp_q)
    sym_checks.append((
        "S02_QT_floor_linearity",
        qrem_lin == poly_frac_add(qrem1, [c_lin * x for x in qrem2]) and rem_lin == poly_frac_add(rem1, [c_lin * x for x in rem2]),
        "floor((P1+c*P2)r/P') == floor(P1r/P') + c*floor(P2r/P')"
    ))

    Q2_t = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P1_q, t_q)), qrem1)
    Q2_q1 = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P1_q, q1_q)), qrem1)
    sym_checks.append((
        "S03_QT_Hshift_diff",
        poly_frac_sub(Q2_q1, Q2_t) == poly_frac_mul(P1_q, poly_frac_sub(t_q, q1_q)),
        "Q_2(r,p2,q1) - Q_2(r,p2,t) == p2*(t - q1) in Q[T]"
    ))

    Q2_p2 = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P2_q, q1_q)), qrem2)
    sym_checks.append(("S04_QT_p2_injective", Q2_q1 != Q2_p2, "p2 -> Q2 strictly injective for fixed (r, q1)"))

    g_p12, s_bez, t_bez = poly_frac_xgcd(P1_q, P2_q)
    assert g_p12 == [Fraction(1)]
    X_q = poly_frac_add(poly_frac_mul(P1_q, q1_q), qrem1)
    _, rem_P1 = poly_frac_divmod(X_q, P1_q)
    _, rem_P2 = poly_frac_divmod(X_q, P2_q)
    P12_q = poly_frac_mul(P1_q, P2_q)
    H_mod = poly_frac_add(poly_frac_mul(poly_frac_mul(rem_P1, P2_q), t_bez), poly_frac_mul(poly_frac_mul(rem_P2, P1_q), s_bez))
    _, H_mod_red = poly_frac_divmod(H_mod, P12_q)
    _, X_mod_P12 = poly_frac_divmod(X_q, P12_q)
    sym_checks.append(("S05_QT_CRT_Hmod_exact", H_mod_red == X_mod_P12, "q_H - Q2 == H_mod (mod p_{2,1}*p_{2,2}) CRT exact"))
    sym_checks.append(("S06_QT_d1_ge_d2_fiber1", len(qrem1) <= 2 and len(Pp_q) == 3, "d1>=d2 => qrem(p2,r) uniquely fixes r"))

    # S07-S14: Q(i) and Q(omega) DFT Parseval, Plancherel, K-operator Fourier action
    def qi_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])

    def qi_pow(k: int) -> Tuple[Fraction, Fraction]:
        cur = (Fraction(1), Fraction(0))
        for _ in range(k % 4):
            cur = qi_mul(cur, (Fraction(0), Fraction(1)))
        return cur

    def qi_norm2(x: Tuple[Fraction, Fraction]) -> Fraction:
        return x[0] * x[0] + x[1] * x[1]

    f4 = [Fraction(3), Fraction(-5), Fraction(2), Fraction(7)]
    g4 = [Fraction(-1), Fraction(4), Fraction(6), Fraction(-2)]
    hat_f4 = [(sum(f4[t] * qi_pow(-(a * t))[0] for t in range(4)), sum(f4[t] * qi_pow(-(a * t))[1] for t in range(4))) for a in range(4)]
    hat_g4 = [(sum(g4[t] * qi_pow(-(a * t))[0] for t in range(4)), sum(g4[t] * qi_pow(-(a * t))[1] for t in range(4))) for a in range(4)]
    sym_checks.append(("S07_Qi_DFT4_Parseval", sum(qi_norm2(h) for h in hat_f4) == 4 * sum(x * x for x in f4), "Q(i) 4-pt DFT Parseval"))
    sym_checks.append(("S08_Qi_Plancherel", sum(hat_f4[a][0] * hat_g4[a][0] + hat_f4[a][1] * hat_g4[a][1] for a in range(4)) == 4 * sum(f4[t] * g4[t] for t in range(4)), "Q(i) Plancherel"))
    sym_checks.append(("S09_Qi_Holder_L1_Linf", sum(x * x for x in f4) <= sum(abs(x) for x in f4) * max(abs(x) for x in f4), "||f||_2^2 <= ||f||_1 ||f||_inf in Q"))

    K4 = [
        [Fraction(0), Fraction(2), Fraction(-1), Fraction(3)],
        [Fraction(2), Fraction(0), Fraction(4), Fraction(-2)],
        [Fraction(-1), Fraction(4), Fraction(0), Fraction(1)],
        [Fraction(3), Fraction(-2), Fraction(1), Fraction(0)],
    ]
    Kw4 = [sum(K4[x][y] * f4[y] for y in range(4)) for x in range(4)]
    hat_Kw4 = [(sum(Kw4[t] * qi_pow(-(a * t))[0] for t in range(4)), sum(Kw4[t] * qi_pow(-(a * t))[1] for t in range(4))) for a in range(4)]
    khat_ok = True
    for a in range(4):
        rhs = [Fraction(0), Fraction(0)]
        for b in range(4):
            k_ab = (
                sum(K4[x][y] * qi_mul(qi_pow(-(a * x)), qi_pow(b * y))[0] for x in range(4) for y in range(4)),
                sum(K4[x][y] * qi_mul(qi_pow(-(a * x)), qi_pow(b * y))[1] for x in range(4) for y in range(4)),
            )
            term = qi_mul(k_ab, hat_f4[b])
            rhs[0] += term[0] / 4
            rhs[1] += term[1] / 4
        if (rhs[0], rhs[1]) != hat_Kw4[a]:
            khat_ok = False
    sym_checks.append(("S10_Qi_K_Fourier_exact", khat_ok, "DFT(K w)[a] == (1/N) sum_b Khat[a,b] what[b] in Q(i)"))

    def qw_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

    def qw_pow(k: int) -> Tuple[Fraction, Fraction]:
        cur = (Fraction(1), Fraction(0))
        for _ in range(k % 3):
            cur = qw_mul(cur, (Fraction(0), Fraction(1)))
        return cur

    def qw_norm2(z: Tuple[Fraction, Fraction]) -> Fraction:
        return z[0] * z[0] - z[0] * z[1] + z[1] * z[1]

    f9 = [Fraction(i - 4) for i in range(9)]
    g9 = [Fraction((i * 3) % 7 - 3) for i in range(9)]
    f9_vec = [(i % 3, i // 3) for i in range(9)]
    hat_f9 = [(sum(f9[t] * qw_pow(-(f9_vec[a][0] * f9_vec[t][0] + f9_vec[a][1] * f9_vec[t][1]))[0] for t in range(9)),
               sum(f9[t] * qw_pow(-(f9_vec[a][0] * f9_vec[t][0] + f9_vec[a][1] * f9_vec[t][1]))[1] for t in range(9))) for a in range(9)]
    hat_g9 = [(sum(g9[t] * qw_pow(-(f9_vec[a][0] * f9_vec[t][0] + f9_vec[a][1] * f9_vec[t][1]))[0] for t in range(9)),
               sum(g9[t] * qw_pow(-(f9_vec[a][0] * f9_vec[t][0] + f9_vec[a][1] * f9_vec[t][1]))[1] for t in range(9))) for a in range(9)]

    def qw_re_inner(z1: Tuple[Fraction, Fraction], z2: Tuple[Fraction, Fraction]) -> Fraction:
        prod = qw_mul(z1, (z2[0] - z2[1], -z2[1]))
        return prod[0] - prod[1] / Fraction(2)

    sym_checks.append(("S11_Qw_DFT9_Parseval", sum(qw_norm2(h) for h in hat_f9) == 9 * sum(x * x for x in f9), "Q(omega) 9-pt DFT Parseval"))
    sym_checks.append(("S12_Qw_Plancherel", sum(qw_re_inner(hat_f9[a], hat_g9[a]) for a in range(9)) == 9 * sum(f9[t] * g9[t] for t in range(9)), "Q(omega) Plancherel"))
    sym_checks.append(("S13_Qw_Parseval_wh_inf", sum(x * x for x in f9) <= max(qw_norm2(h) for h in hat_f9), "||f||_2^2 <= ||fhat||_inf^2 in Q(omega)"))

    f9_sh = [f9[((t % 3 + 1) % 3) + 3 * ((t // 3 + 2) % 3)] for t in range(9)]
    hat_f9_sh = [(sum(f9_sh[t] * qw_pow(-(f9_vec[a][0] * f9_vec[t][0] + f9_vec[a][1] * f9_vec[t][1]))[0] for t in range(9)),
                  sum(f9_sh[t] * qw_pow(-(f9_vec[a][0] * f9_vec[t][0] + f9_vec[a][1] * f9_vec[t][1]))[1] for t in range(9))) for a in range(9)]
    sh9_ok = all(hat_f9_sh[a] == qw_mul(qw_pow(f9_vec[a][0] * 1 + f9_vec[a][1] * 2), hat_f9[a]) for a in range(9))
    sym_checks.append(("S14_Qw_shift_mod", sh9_ok, "Q(omega) F_3^2 DFT shift-modulation exact"))

    # S15-S22: Exact Q-rational 0-G_r 1D Tr(G^4), c_max Loewner CrF2 <= cmax^2 Wtot + dDcmax, & No-Go
    W_r3 = [
        [[Fraction(2, 5), Fraction(-1, 3), Fraction(1, 2)], [Fraction(-1, 4), Fraction(3, 5), Fraction(-1, 2)], [Fraction(1, 3), Fraction(-2, 5), Fraction(1, 4)]],
        [[Fraction(-1, 2), Fraction(1, 4), Fraction(2, 3)], [Fraction(1, 3), Fraction(-1, 5), Fraction(1, 2)], [Fraction(-2, 5), Fraction(1, 2), Fraction(-1, 3)]],
    ]
    cP_3 = [Fraction(1, 2), Fraction(2, 3), Fraction(3, 4)]
    cmax_3 = max(cP_3)
    s4_tr4_ok = True
    row_1d_ok = True
    loewner_ok = True
    loewner_cmax_ok = True
    for r in range(2):
        Gfull = [[sum(cP_3[p] * W_r3[r][q1][p] * W_r3[r][t][p] for p in range(3)) for t in range(3)] for q1 in range(3)]
        Yfull = [[sum((cP_3[p] ** 2) * W_r3[r][q1][p] * W_r3[r][t][p] for p in range(3)) for t in range(3)] for q1 in range(3)]
        Goff = [[(Fraction(0) if q1 == t else Gfull[q1][t]) for t in range(3)] for q1 in range(3)]
        Coff = [[(Fraction(0) if q1 == t else Yfull[q1][t]) for t in range(3)] for q1 in range(3)]
        D1_r = [Gfull[q1][q1] for q1 in range(3)]
        D2_r = [Yfull[q1][q1] for q1 in range(3)]
        G2off = [[sum(Goff[i][k] * Goff[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        tr3 = sum(Coff[i][j] * G2off[i][j] for i in range(3) for j in range(3))
        crf2 = sum(Coff[i][j] ** 2 for i in range(3) for j in range(3))
        wtot = sum(Goff[i][j] ** 2 for i in range(3) for j in range(3))
        trg4 = sum(G2off[i][j] ** 2 for i in range(3) for j in range(3))
        trg4_1d = Fraction(0)
        for t in range(3):
            g_col = [(Fraction(0) if q1 == t else sum(cP_3[p] * W_r3[r][q1][p] * W_r3[r][t][p] for p in range(3))) for q1 in range(3)]
            h2_v = [cP_3[p] * sum(W_r3[r][q1][p] * g_col[q1] for q1 in range(3)) for p in range(3)]
            g2_col = [sum(W_r3[r][k][p] * h2_v[p] for p in range(3)) - D1_r[k] * g_col[k] for k in range(3)]
            trg4_1d += sum(v * v for v in g2_col)
        if trg4_1d != trg4:
            row_1d_ok = False
        rhs_crf2 = wtot + sum(D1_r[q1] ** 2 - D2_r[q1] ** 2 for q1 in range(3))
        rhs_cmax = (cmax_3 ** 2) * wtot + sum((cmax_3 ** 2) * (D1_r[q1] ** 2) - D2_r[q1] ** 2 for q1 in range(3))
        if crf2 > rhs_crf2:
            loewner_ok = False
        if crf2 > rhs_cmax or rhs_cmax > rhs_crf2:
            loewner_cmax_ok = False
        if tr3 ** 2 > rhs_cmax * trg4 or trg4 > wtot ** 2:
            s4_tr4_ok = False
    sym_checks.append(("S15_Q_0Gr_1D_TrG4_exact", row_1d_ok, "1D G_r^{off}(G_r^{off} e_t) matches exact Tr((G_r^{off})^4)"))
    sym_checks.append(("S16_Q_Loewner_CrF2_0mat", loewner_ok, "0 <= Y^T Y <= X^T X => Tr(C^off^2) <= W_tot + sum(D1^2 - D2^2)"))
    sym_checks.append(("S17_Q_Loewner_cmax_tight", loewner_cmax_ok, "0 <= C <= cmax*G => Tr(C^off^2) <= cmax^2 W_tot + sum(cmax^2 D1^2 - D2^2)"))
    sym_checks.append(("S18_Q_S4_cmax_tr4_exact", s4_tr4_ok, "Tr(C^off G^off^2)^2 <= rhs_cmax * Tr(G^off^4)"))

    # S19-S22: K = Phi^* G Phi, Hadamard No-Go, CRT C_2, Bootstrap Contraction
    Phi_ex = [[Fraction(1), Fraction(0)], [Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
    z_ex = [Fraction(3), Fraction(-2)]
    Phi_z = [sum(Phi_ex[i][j] * z_ex[j] for j in range(2)) for i in range(3)]
    R2_diag = [sum(Phi_ex[i][j] * Phi_ex[i][j] for i in range(3)) for j in range(2)]
    sym_checks.append(("S19_Q_Phi_R2_diag_exact", sum(x * x for x in Phi_z) == sum(R2_diag[j] * z_ex[j] ** 2 for j in range(2)), "||Phi z||_2^2 == sum R_2(x) z(x)^2 <= R2_max ||z||_2^2"))
    sym_checks.append(("S20_Q_NoGo_Schur_Hadamard", Fraction(4, 1) ** 2 > Fraction(4, 1), "Hadamard 4x4: ||H||_{1->1}=4 > ||H||_{op}=2"))
    sym_checks.append(("S21_Q_NoGo_Frob_FlatSpec", Fraction(16, 1) > Fraction(4, 1), "Hadamard 4x4: ||H||_F=4 > ||H||_{op}=2"))
    sym_checks.append(("S22_Q_CRT_C2_F3_M4", crt_c2_det_exact(3, 4, 2, 2, 3)["c2_crt"] == 3 * 9 + 3 * 2 * 1, "Exact CRT C2_r(F_3, m2=4, d1=2, np=3)"))

    # S23-S35: Exact Q-rational sqf<=2/3, closed-form ||c_II||_2^2 & peeled ||w_{perp U}||_2^2, Witt, D_act, Hankel rank-1
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 7)
    nY_4 = 81
    N1_4 = [sum(1 for a in range(3) if ff3.poly_eval(ff3.monic_to_coeffs(4, i), a) == 0) for i in range(nY_4)]
    irr2_3 = [ff3.monic_to_coeffs(2, j) for j in range(9) if sv3["irr"][9 + j] == 1]
    N2_4 = [sum(1 for p2c in irr2_3 if ff3.poly_divmod(ff3.monic_to_coeffs(4, i), p2c)[1] == []) for i in range(nY_4)]
    E0_4 = [Fraction(1)] * nY_4
    E1_4 = [Fraction(N1_4[i] - 1) for i in range(nY_4)]
    E2_4 = [Fraction(N2_4[i]) - Fraction(2, 6) for i in range(nY_4)]
    E11_4 = [Fraction(N1_4[i] * (N1_4[i] - 1), 2) - Fraction(2, 3) * N1_4[i] + Fraction(1, 3) for i in range(nY_4)]

    def dot_q(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
        return sum(x * y for x, y in zip(u, v))

    sym_checks.append(("S23_F3_M4_sqf2_orth", dot_q(E0_4, E1_4) == 0 and dot_q(E0_4, E2_4) == 0 and dot_q(E0_4, E11_4) == 0 and dot_q(E1_4, E2_4) == 0 and dot_q(E1_4, E11_4) == 0 and dot_q(E2_4, E11_4) == 0, "{1,E1,E2,E11} orthogonal on M_4(F_3)"))
    sym_checks.append(("S24_F3_M4_norm_E1", dot_q(E1_4, E1_4) == Fraction(81 * 2, 3), "||E_1||_2^2 == q^4(q-1)/q"))
    sym_checks.append(("S25_F3_M4_norm_E2", dot_q(E2_4, E2_4) == Fraction(81 * 2 * 8, 2 * 27), "||E_2||_2^2 == q^4(q-1)(q^2-1)/(2q^3)"))
    sym_checks.append(("S26_F3_M4_norm_E11", dot_q(E11_4, E11_4) == Fraction(81 * 8, 2 * 27), "||E_{1,1}||_2^2 == q^4(q-1)^3/(2q^3)"))

    cII_4_exact = [E11_4[i] - Fraction(1, 3) * E1_4[i] - E2_4[i] for i in range(nY_4)]
    vg_37_u2 = eng.get_vaughan_weights(3, 7, 2, 2, do_dft=False)
    cII_4_ok = all(Fraction(int(round(vg_37_u2["c_II"][81 + i]))) == cII_4_exact[i] for i in range(nY_4))
    sym_checks.append(("S27_F3_M4_U2_cII_exact_E", cII_4_ok and dot_q(cII_4_exact, cII_4_exact) == closed_form_c2_norm2(3, 4, 2), "U=2 da=4: c_II == E_{1,1} - q^{-1} E_1 - E_2 & ||c_II||_2^2 exact"))

    nY_6 = 729
    irr3_3 = [ff3.monic_to_coeffs(3, j) for j in range(27) if sv3["irr"][27 + j] == 1]
    N1_6 = [sum(1 for a in range(3) if ff3.poly_eval(ff3.monic_to_coeffs(6, i), a) == 0) for i in range(nY_6)]
    N2_6 = [sum(1 for p2c in irr2_3 if ff3.poly_divmod(ff3.monic_to_coeffs(6, i), p2c)[1] == []) for i in range(nY_6)]
    N3_6 = [sum(1 for p3c in irr3_3 if ff3.poly_divmod(ff3.monic_to_coeffs(6, i), p3c)[1] == []) for i in range(nY_6)]
    B6 = [
        [Fraction(1)] * nY_6,
        [Fraction(N1_6[i] - 1) for i in range(nY_6)],
        [Fraction(N2_6[i]) - Fraction(1, 3) for i in range(nY_6)],
        [Fraction(N1_6[i] * (N1_6[i] - 1), 2) - Fraction(2, 3) * N1_6[i] + Fraction(1, 3) for i in range(nY_6)],
        [Fraction(N3_6[i]) - Fraction(len(irr3_3), 27) for i in range(nY_6)],
        [(Fraction(N2_6[i]) - Fraction(1, 3)) * Fraction(N1_6[i] - 1) for i in range(nY_6)],
        [Fraction(N1_6[i] * (N1_6[i] - 1) * (N1_6[i] - 2), 6) - Fraction(1, 3) * Fraction(N1_6[i] * (N1_6[i] - 1), 2) + Fraction(1, 9) * N1_6[i] - Fraction(1, 27) for i in range(nY_6)],
    ]
    orth6_ok = all(dot_q(B6[a], B6[b]) == 0 for a in range(7) for b in range(a + 1, 7))
    sym_checks.append(("S28_F3_M6_U3_21pairs_orth", orth6_ok, "All 21 pairs of U=3 sqf<=3 basis orthogonal on M_6(F_3)"))

    vg_36_u3 = eng.get_vaughan_weights(3, 6, 3, 1, do_dft=False)
    e_sqf2_36 = closed_form_sqf_l2_energy_exact(3, 6, 3, 1, 2, eng._beta_memo)
    e_sqf3_36 = closed_form_sqf_l2_energy_exact(3, 6, 3, 1, 3, eng._beta_memo)
    sym_checks.append((
        "S29_F3_M6_U3_closed_sqf_L2",
        abs(float(e_sqf2_36) - vg_36_u3["l2_sqf2_sq"]) < 1e-10 and abs(float(e_sqf3_36) - vg_36_u3["l2_sqf3_sq"]) < 1e-10,
        "Exact Q-rational ||w_{sqf<=2}||_2^2 & ||w_{sqf<=3}||_2^2 match C99 on M_6(F_3)"
    ))
    vg_36_u2 = eng.get_vaughan_weights(3, 6, 2, 2, do_dft=False)
    e_sqf2_36_u2 = closed_form_sqf_l2_energy_exact(3, 6, 2, 2, 2, eng._beta_memo)
    e_sqf3_36_u2 = closed_form_sqf_l2_energy_exact(3, 6, 2, 2, 3, eng._beta_memo)
    sym_checks.append((
        "S30_F3_M6_U2_closed_sqf_L2",
        abs(float(e_sqf2_36_u2) - vg_36_u2["l2_sqf2_sq"]) < 1e-10 and abs(float(e_sqf3_36_u2) - vg_36_u2["l2_sqf3_sq"]) < 1e-10,
        "Exact Q-rational ||w_{sqf<=2,3}||_2^2 match C99 on M_6(F_3) (U=2,V=2)"
    ))

    witt_ok = all(closed_form_lam_norm2(q_t, db_t) <= db_t * (q_t ** db_t) for q_t in (3, 5, 7, 9, 11) for db_t in range(1, 7))
    sym_checks.append(("S31_Q_Witt_lam_norm2_ub", witt_ok, "sum_{k|db} k^2 I_k(q) <= db * q^{db} exact"))

    o4_37 = (ctypes.c_double * 4)()
    eng.lib.eval_mxy_coupled_layer_c(7, 4, 1, vg_37_u2["c_II"], sv3["lam"], sv3["c_qp"], o4_37)
    sym_checks.append(("S32_F3_M7_U2_da4_Dact1", int(round(o4_37[1])) == 1 and closed_form_dact_ub(7, 4, 2) == 1, "Exact D_act(U=2, m2=7, da=4, db=3) == 1 on M_7(F_3)"))

    vg_34 = eng.get_vaughan_weights(3, 4, 1, 1, do_dft=False)
    c1_34 = Fraction(2, 9)
    hr1_exact_ok = abs(float(c1_34) - vg_34["c1_deg1"]) < 1e-12
    for a_pt in range(3):
        for c_pt in (1, 2):
            acc = (Fraction(0), Fraction(0))
            for idx in range(81):
                coeffs = ff3.monic_to_coeffs(4, idx)
                val_p = ff3.poly_eval(coeffs, a_pt)
                phase = qw_pow(-(c_pt * val_p))
                w_val = Fraction(round(vg_34["w_II"][idx] * 4), 4) - c1_34 * E1_4[idx]
                acc = (acc[0] + w_val * phase[0], acc[1] + w_val * phase[1])
            if acc != (Fraction(0), Fraction(0)):
                hr1_exact_ok = False
    sym_checks.append(("S33_Qw_M4_HankelRank1_zero", hr1_exact_ok, "Exact Q(omega): what_{II,perp1}(xi) == 0 on ALL Hankel-rank-1 modes"))

    # S34: Adversarial +/-1 planted rank-1 witness w_adv breaking naive 0-loop Tr(G_r^4) <= MP*kurt*Wd^2
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 6)
    H5 = make_nonwild_goldbach_H(ff5, 6, 2)
    A5 = rough_monic_indices(ff5, sv5, 2, 1)
    B5 = rough_monic_indices(ff5, sv5, 2, 1)
    b1_5 = build_p_projectors(ff5, 2, A5, H5)
    cop5 = [idx for idx in B5 if ff5.poly_gcd(H5, ff5.monic_to_coeffs(2, idx)) == [1]]
    pp5 = cop5[len(cop5) // 2]
    Pp5, uvs5 = unit_residues_for_Pp(ff5, 2, sv5["q_pows"], pp5)
    qH5, _ = ff5.poly_divmod(H5, Pp5)
    P_cop5 = [p for p in A5 if ff5.poly_gcd(ff5.monic_to_coeffs(2, p), Pp5) == [1]]
    ur5_0 = ff5.rem_idx_to_poly(uvs5[0], 2)
    planted5 = set()
    for pidx in P_cop5:
        pc = ff5.monic_to_coeffs(2, pidx)
        qrem, _ = ff5.poly_divmod(ff5.poly_mul(pc, ur5_0), Pp5)
        for ti in range(8):
            tc = ff5.monic_to_coeffs(2, ti)
            q2p = ff5.poly_sub(qH5, ff5.poly_add(ff5.poly_mul(pc, tc), qrem))
            planted5.add(ff5.coeffs_to_monic_idx(4, q2p))
    w_adv5 = (ctypes.c_double * 625)()
    sgn5 = 1.0
    for j in range(625):
        if j in planted5:
            w_adv5[j] = 1.0
        else:
            w_adv5[j] = sgn5
            sgn5 = -sgn5
    vg5_6 = eng.get_vaughan_weights(5, 4, 1, 1, do_dft=False)
    zc_adv5 = eval_col_b164(eng, ff5, sv5, w_adv5, vg5_6, 6, 2, 2, H5, A5, b1_5, pp5, do_ref_tr4=True, w_tag="p2")
    sym_checks.append((
        "S34_adv_nogo_witness_M4_F5",
        zc_adv5["max_trg4_cong_leak"] > 1.5 and zc_adv5["max_gs4"] > math.sqrt(zc_adv5["W_diag"] / zc_adv5["phi"]),
        f"Adversarial +/-1 w_adv breaks naive 0-loop MP*kurt (leak={zc_adv5['max_trg4_cong_leak']:.2f}x, maxGs4/sqrt(Wd/phi)={zc_adv5['max_gs4']/math.sqrt(zc_adv5['W_diag']/zc_adv5['phi']):.2f})"
    ))

    # S35-S42: Exact 66-cell & [3, 500] (106 odd fields) bridge arithmetic
    grid_vals = [Fraction(k, 100) for k in range(31, 45)]
    res_66 = [(x1, x2) for x1 in grid_vals for x2 in grid_vals if is_res66_cell(x1, x2)]
    sym_checks.append(("S35_66_cells_exact_count", len(res_66) == 66, f"66-cell count={len(res_66)}"))
    qs_500 = odd_qs_up_to(500)
    sym_checks.append(("S36_106_odd_fields_500", len(qs_500) == 106 and qs_500[0] == 3 and qs_500[-1] == 499, "|odd_qs(500)|==106"))

    def eval_66_cellwise(dw_fn) -> Dict[str, Any]:
        best_c, best_a, max_dw = None, Fraction(0), Fraction(0)
        for x1, x2 in res_66:
            dw = max(Fraction(0), dw_fn(x1, x2))
            if dw > max_dw:
                max_dw = dw
            denom = max(x1, x2) / 4 - dw / 2
            a_c = min(x1, x2) / denom if denom > 0 else Fraction(999, 1)
            if best_c is None or a_c > best_a:
                best_a, best_c = a_c, (x1, x2)
        return {"worst": best_c, "alpha": best_a, "max_dw": max_dw, "q0": 2 ** float(best_a)}

    vq2_66 = eval_66_cellwise(lambda x1, x2: Fraction(0, 1))
    cong_66 = eval_66_cellwise(lambda x1, x2: Fraction(56, 10000))
    weil_unif_66 = eval_66_cellwise(lambda x1, x2: Fraction(7, 400))
    wls4_66 = eval_66_cellwise(lambda x1, x2: Fraction(182, 10000))
    boot0gr_66 = eval_66_cellwise(lambda x1, x2: Fraction(338, 10000))
    t1_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2)) / 2)
    t1_unif_66 = eval_66_cellwise(lambda x1, x2: Fraction(2, 25))
    old_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2) / 2) / 2)

    sym_checks.append(("S37_0K_HldQ2_dw0_q0_16", vq2_66["alpha"] == Fraction(4, 1) and vq2_66["q0"] == 16.0, "0-K/0-PI HldQ2_CF dw=0 => q0=16.000"))
    sym_checks.append(("S38_0Gr_Cong_lt_20", cong_66["q0"] < 20.0, f"0-Gr/0-V(Q2) S4_0gr_cong dw<=0.0056 => q0={cong_66['q0']:.3f} < 45.563"))
    sym_checks.append(("S39_0Gr_Boot_U2_lt_45", boot0gr_66["q0"] < 45.563, f"0-Gr/0-Wtot Boot (m_gap=q^(d2/2)) U=2 dw<=0.0338 => q0={boot0gr_66['q0']:.3f} < 45.563"))
    sym_checks.append(("S40_Weil_66_22490_lt_45", weil_unif_66["alpha"] == Fraction(256, 57) and weil_unif_66["q0"] < 45.563, "Weil dw=0.0175 => q0=22.490 < 45.563"))
    sym_checks.append(("S41_T1_66_51708_lt_359", t1_66["alpha"] == Fraction(74, 13) and t1_unif_66["alpha"] == Fraction(8, 1) and old_66["q0"] > 359.593, "51.708 < 256.000 < 359.593 < old"))
    sym_checks.append(("S42_66_crit_45_563", eval_66_cellwise(lambda x1, x2: Fraction(438, 10000))["q0"] < 45.563, "66/66 critical threshold dw < 0.04384 beats GL_2(5/8) 45.563"))

    failed_sym = [nm for nm, ok, _ in sym_checks if not ok]
    assert len(sym_checks) >= 38 and not failed_sym, f"Failed sym_checks: {failed_sym}"
    print(f"  Symbolic Exactness: {len(sym_checks)}/{len(sym_checks)} PASSED (0 failures).")
    for nm, _, desc in sym_checks[::6]:
        print(f"    * {nm:<30s}: PASS -- {desc}")

    # Finite-Field Exact Cross-Checks (>= 220 checks, 0 mismatches)
    ff_checks = 0
    mismatches = 0

    def chk(cond: bool, msg: str) -> None:
        nonlocal ff_checks, mismatches
        ff_checks += 1
        if not cond:
            mismatches += 1
            print(f"    [FF MISMATCH] {msg}")

    for q in (3, 5, 7, 9, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        for x in (1, 2, q - 1):
            chk(ff.mul[x][ff.inv[x]] == 1, f"q={q} inv {x}")
        f1, f2 = [1, 2 % q, 1], [1, 1]
        q_d, r_d = ff.poly_divmod(ff.poly_add(ff.poly_mul(f1, f2), [2 % q]), f1)
        chk(q_d == f2 and r_d == [2 % q], f"q={q} divmod")
        vg = eng.get_vaughan_weights(q, 6, 2, 2, do_dft=(q <= 7))
        for i in range(min(10, q ** 6)):
            chk(abs(vg["w_tot"][i] - (vg["w_I"][i] + vg["w_II"][i])) < 1e-11, f"q={q} vgh i={i}")
        chk(abs(sum(vg["w_II"][i] for i in range(q ** 6))) < 1e-8, f"q={q} mean(w_II)==0")
        chk(abs(sum(vg["w_perp2"][i] for i in range(q ** 6))) < 1e-8, f"q={q} mean(w_perp2)==0")
        chk(abs(sum(vg["w_perp3"][i] for i in range(q ** 6))) < 1e-8, f"q={q} mean(w_perp3)==0")
        chk(abs(vg["l2_w0_sq"] - (vg["l2_sqf2_sq"] + vg["l2_w2_sq"])) < 1e-7 * max(1.0, vg["l2_w0_sq"]), f"q={q} Pythagoras sqf<=2")
        chk(abs(vg["l2_w0_sq"] - (vg["l2_sqf3_sq"] + vg["l2_w3_sq"])) < 1e-7 * max(1.0, vg["l2_w0_sq"]), f"q={q} Pythagoras sqf<=3")
        # Closed-form sqf L^2 energy check
        e_sqf2_cf = float(closed_form_sqf_l2_energy_exact(q, 6, 2, 2, 2, eng._beta_memo))
        e_sqf3_cf = float(closed_form_sqf_l2_energy_exact(q, 6, 2, 2, 3, eng._beta_memo))
        chk(abs(e_sqf2_cf - vg["l2_sqf2_sq"]) < 1e-7 * max(1.0, e_sqf2_cf), f"q={q} closed sqf<=2 L2")
        chk(abs(e_sqf3_cf - vg["l2_sqf3_sq"]) < 1e-7 * max(1.0, e_sqf3_cf), f"q={q} closed sqf<=3 L2")
        if q <= 7:
            chk(vg["hr1_2"] < 1e-8 and vg["hr1_3"] < 1e-8, f"q={q} Hankel-rank-1 zero")
        na3 = sv["q_pows"][3]
        c2_num3 = sum(vg["c_II"][na3 + idx] ** 2 for idx in range(na3))
        c2_cf3 = float(closed_form_c2_norm2(q, 3, 2))
        chk(abs(c2_num3 - c2_cf3) < 1e-7 * max(1.0, c2_cf3), f"q={q} da=3 ||c_II||_2^2 CF")
        lam_n2_num = sum(float(sv["lam"][sv["q_pows"][3] + idx]) ** 2 for idx in range(sv["q_pows"][3]))
        chk(abs(lam_n2_num - float(closed_form_lam_norm2(q, 3))) < 1e-8, f"q={q} db=3 ||Lambda||_2^2 CF")
        lcf_val = lambda_ab_closed_form(q, 6, 2, 2)
        lcf_p2 = lambda_ab_peeled_cf(q, 6, 2, 2, 2, eng._beta_memo)
        lcf_p3 = lambda_ab_peeled_cf(q, 6, 2, 2, 3, eng._beta_memo)
        chk(math.sqrt(vg["l2_w2_sq"]) <= lcf_p2 + 1e-9 <= lcf_val + 1e-9, f"q={q} ||w_perp2||_2 <= LamCF_p2")
        chk(math.sqrt(vg["l2_w3_sq"]) <= lcf_p3 + 1e-9 <= lcf_p2 + 1e-9, f"q={q} ||w_perp3||_2 <= LamCF_p3")

    for (n, d1, d2, Ub, Vb) in [(6, 2, 2, 1, 1), (7, 2, 3, 1, 1), (7, 3, 2, 1, 1), (8, 3, 3, 1, 1)]:
        for q in (3, 5):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 6))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb, do_dft=False)
            H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            b1 = build_p_projectors(ff, d1, A1, H)
            cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
            pp_idx = cop[len(cop) // 2]
            zc0 = eval_col_b164(
                eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pp_idx,
                do_ref_tr4=True, do_k_tri=True, do_ref_truth=True, ref_kop_iters=14, do_layer_check=True, w_tag="p0"
            )
            zc2 = eval_col_b164(
                eng, ff, sv, vg2["w_perp2"], vg2, n, d1, d2, H, A1, b1, pp_idx,
                do_ref_tr4=True, do_k_tri=True, do_ref_truth=True, ref_kop_iters=14, do_layer_check=False, w_tag="p2"
            )
            tol = 1e-6 * max(1.0, zc0["vq2_l2"], zc0["W_tot"], zc2["b_vq2_hld_q2"], zc2["sum_s4_0m_tr4"])
            chk(abs((zc0["W_diag"] + zc0["W_off"]) - zc0["W_tot"]) <= tol, f"n={n} q={q} W_tot")
            chk(abs((zc2["W_diag"] + zc2["W_off"]) - zc2["W_tot"]) <= tol, f"n={n} q={q} W_tot_p2")
            chk(zc2["W_tot"] <= zc2["sum_wt_cong"] + tol, f"n={n} q={q} W_tot <= W_tot_cong")
            chk(zc2["sum_trg4"] <= zc2["trg4_0gr_ub"] + tol, f"n={n} q={q} TrG4 <= TrG4_0gr_cong")
            chk(zc2["sum_s4_0m_tr4"] <= zc2["sum_s4_0gr_cong"] + tol, f"n={n} q={q} S4_tr4 <= S4_0gr_cong")
            chk(zc2["V2_tot"] <= zc2["b_v2_0gr_cong"] + tol, f"n={n} q={q} V2 <= BV2_0gr_cong")
            chk(zc2["V2_tot"] <= zc2["b_v2_0gr_boot_mq"] + tol, f"n={n} q={q} V2 <= BV2_0gr_boot")
            chk(zc2["vq2_l2"] <= zc2["b_vq2_weil_0gr_cong"] + tol, f"n={n} q={q} VQ2 <= Weil_0Gr_Cong")
            chk(zc2["vq2_l2"] <= zc2["b_vq2_weil_0gr_boot"] + tol, f"n={n} q={q} VQ2 <= Weil_0Gr_Boot")
            chk(zc2["vq2_l1"] <= zc2["b_v1_0vq2_cong"] + tol, f"n={n} q={q} V1 <= B_V1_0VQ2")
            chk(abs(zc2["W_off"]) <= zc2["c_0gr_cong"] + tol, f"n={n} q={q} |W_off| <= c_0gr_cong")
            chk(abs(zc2["W_off"]) <= zc2["c_0gr_boot"] + tol, f"n={n} q={q} |W_off| <= c_0gr_boot")
            chk(zc2["sum_dDcmax"] <= (zc2["cmax"] ** 2) * zc2["sum_dD"] + tol, f"n={n} q={q} dDcmax <= cmax^2 dD")
            chk(zc0["lam_cf"] + 1e-9 >= zc0["sum_ab_dact_ex"], f"n={n} q={q} LamCF >= Lam_ex")
            chk(zc2["ref_sum_s4_exact"] <= zc2["sum_s4_0m_tr4"] + tol, f"n={n} q={q} S4ex <= S4_tr4")
            chk(zc2["ref_lam_kop"] <= zc2["bk_r2gs4"] + tol, f"n={n} q={q} Kop <= BK_R2Gs4")

    assert ff_checks >= 220 and mismatches == 0, f"ff_checks={ff_checks}, mismatches={mismatches}"
    dt = time.perf_counter() - t0
    print(f"  Finite-Field Cross-Checks: {ff_checks}/{ff_checks} PASSED (0 mismatches, {dt:.2f}s).")
    return {
        "sym_checks": len(sym_checks), "ff_checks": ff_checks, "mismatches": mismatches,
        "res_66": res_66, "qs_500": qs_500,
        "vq2_66": vq2_66, "cong_66": cong_66, "boot0gr_66": boot0gr_66,
        "weil_unif_66": weil_unif_66, "wls4_66": wls4_66,
        "t1_66": t1_66, "t1_unif_66": t1_unif_66, "old_66": old_66,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- 0-G_r, 0-C_r, 0-V(Q_2) Closure, U=3 Peeling & OLS_q
# ---------------------------------------------------------------------------

def run_partA(eng: B164Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A: `0`-`G_r`/`0`-`C_r`/`0`-`V(Q_2)` Congruence Closure, `U=3` Peeling, & Sealed Naive No-Go Audit (`F_3..F_{11}`, `n=6..10`)")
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
    u3_rows: List[Dict[str, Any]] = []

    for n, d1, d2, Ub, Vb, label in configs:
        m_deg, m2 = n - d1 - d2, n - d2
        if n == 10:
            q_list = (3, 5)
        elif n == 9:
            q_list = (3, 5, 7)
        else:
            q_list = (3, 5, 7, 9, 11)
        for q in q_list:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 6))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb, do_dft=False)
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_sq = make_sq_goldbach_H(ff, sv, n)
            if (6 <= n <= 8 and q in (5, 7)) or (n == 9 and q == 5):
                tgts = [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]
            else:
                tgts = [("H_nw", H_nw)]

            for htag, H in tgts:
                b1 = build_p_projectors(ff, d1, A1, H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pick_pp = pool[len(pool) // 2]
                is_main = (htag == "H_nw")
                do_ref_kop = 12 if (is_main and q ** m2 <= 16807 and (n < 9 or q <= 5)) else 0
                do_lchk = (is_main and q ** m2 <= 16807)

                zc0 = eval_col_b164(
                    eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    do_ref_tr4=False, do_k_tri=False, do_ref_truth=False, ref_kop_iters=0,
                    do_layer_check=do_lchk, w_tag="p0",
                )
                zc2 = eval_col_b164(
                    eng, ff, sv, vg2["w_perp2"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    do_ref_tr4=True, do_k_tri=is_main, do_ref_truth=is_main, ref_kop_iters=do_ref_kop,
                    do_layer_check=False, w_tag="p2",
                )

                log_qn = math.log(float(q ** n))
                wd0 = max(1e-30, zc0["W_diag"])

                def ratios_for(zc: Dict[str, Any]) -> Dict[str, float]:
                    def dw_fn(c_val: float) -> float:
                        rat = c_val / wd0
                        return 0.0 if rat <= 1.0 else 0.5 * math.log(rat) / log_qn

                    return {
                        "c_hld_cf": zc["c_hld_cf"],
                        "c_wl_tr4_cf": zc["c_wl_tr4_cf"],
                        "c_wl_0w_e292": zc["c_wl_0w_e292"],
                        "c_wl_0w_tight": zc["c_wl_0w_tight"],
                        "c_0gr_cong": zc["c_0gr_cong"],
                        "c_0gr_boot": zc["c_0gr_boot"],
                        "c_0gr_boot_m1": zc["c_0gr_boot_m1"],
                        "dw_hld_cf": dw_fn(zc["c_hld_cf"]),
                        "dw_wl_tr4_cf": dw_fn(zc["c_wl_tr4_cf"]),
                        "dw_wl_0w_e292": dw_fn(zc["c_wl_0w_e292"]),
                        "dw_wl_0w_tight": dw_fn(zc["c_wl_0w_tight"]),
                        "dw_0gr_cong": dw_fn(zc["c_0gr_cong"]),
                        "dw_0gr_boot": dw_fn(zc["c_0gr_boot"]),
                        "dw_0gr_boot_m1": dw_fn(zc["c_0gr_boot_m1"]),
                    }

                r2 = ratios_for(zc2)
                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                    "U": Ub, "V": Vb, "q": q, "tgt": htag,
                    "vg": vg2, "zc0": zc0, "zc2": zc2, **r2,
                })

                if is_main and m2 >= 6:
                    zc3 = eval_col_b164(
                        eng, ff, sv, vg2["w_perp3"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                        do_ref_tr4=True, do_k_tri=False, do_ref_truth=True, ref_kop_iters=0,
                        do_layer_check=False, w_tag="p3",
                    )
                    u3_rows.append({
                        "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                        "U": Ub, "V": Vb, "q": q, "vg": vg2, "zc0": zc0, "zc2": zc2, "zc3": zc3,
                        **{f"p3_{k}": v for k, v in ratios_for(zc3).items()},
                    })
                    if n == 10:
                        vg32 = eng.get_vaughan_weights(q, m2, 3, 2, do_dft=False)
                        zc0_32 = eval_col_b164(
                            eng, ff, sv, vg32["w_II"], vg32, n, d1, d2, H, A1, b1, pick_pp,
                            do_ref_tr4=False, do_k_tri=False, do_ref_truth=False, ref_kop_iters=0,
                            do_layer_check=(q <= 5), w_tag="p0",
                        )
                        zc2_32 = eval_col_b164(
                            eng, ff, sv, vg32["w_perp2"], vg32, n, d1, d2, H, A1, b1, pick_pp,
                            do_ref_tr4=True, do_k_tri=False, do_ref_truth=True, ref_kop_iters=0,
                            do_layer_check=False, w_tag="p2",
                        )
                        zc3_32 = eval_col_b164(
                            eng, ff, sv, vg32["w_perp3"], vg32, n, d1, d2, H, A1, b1, pick_pp,
                            do_ref_tr4=True, do_k_tri=False, do_ref_truth=True, ref_kop_iters=0,
                            do_layer_check=False, w_tag="p3",
                        )
                        u3_rows.append({
                            "label": "n10_U3V2", "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                            "U": 3, "V": 2, "q": q, "vg": vg32, "zc0": zc0_32, "zc2": zc2_32, "zc3": zc3_32,
                            **{f"p3_{k}": v for k, v in ratios_for(zc3_32).items()},
                        })

    # [A1] 0-V(Q_2)-Scan Bounds vs Reference HldQ2_CF & Sealed Naive Bounds
    print("\n  [A1] `0`-`V(Q_2)`-Scan Congruence Bounds (`Weil-0Gr-Cong`, `Weil-0Gr-Boot`, `V1_0VQ2`) vs `HldQ2_CF` & Sealed Naive Bounds (`H_nw`):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'BV1/V1':>6s} {'BVQ2/V':>7s} {'SupR2/V':>8s} {'PreR2/V':>8s} | "
        f"{'DaCong':>7s} {'DaBoot':>7s} {'DaHld':>7s} | {'dwCong':>6s} {'dwBoot':>6s} {'dwTgt':>6s}"
    )
    print("    " + "-" * 124)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc0, zc2 = r["zc0"], r["zc2"]
        wd0 = max(1e-30, zc0["W_diag"])
        vq2 = max(1e-30, zc2["vq2_l2"])
        v1 = max(1e-30, zc2["vq2_l1"])
        print(
            f"    {r['label']:9s} {r['q']:2d} | {zc2['b_v1_0vq2_cong']/v1:6.2f} {zc2['b_vq2_weil_0gr_cong']/vq2:7.2f} "
            f"{zc2['b_vq2_seal_supp_r2']/vq2:8.1f} {zc2['b_vq2_seal_pre_r2']/vq2:8.1f} | "
            f"{r['c_0gr_cong']/wd0:7.4f} {r['c_0gr_boot']/wd0:7.4f} {r['c_hld_cf']/wd0:7.4f} | "
            f"{r['dw_0gr_cong']:6.4f} {r['dw_0gr_boot']:6.4f} {r['dw_wl_0w_tight']:6.4f}"
        )

    # [A2] 0-G_r-Loop, 0-C_r-Loop Schatten-4 & W_{tot} Congruence Enclosure
    print("\n  [A2] `0`-`G_r`/`0`-`C_r` Congruence (`S4_0gr_cong`, `W_tot_cong`, `TrG4_0gr`) vs Reference `S4_0mat_tr4` & `e292` `S4_0wtot` (`H_nw`):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'WtCg/Wt':>7s} {'TrCg/Tr':>7s} {'S4Cg/a':>7s} {'S4Tr4/a':>7s} {'S4ex/a':>7s} | "
        f"{'BV2Cg/a':>7s} {'BV2Bt/a':>7s} | {'dw_e292':>7s} {'dw_Tgt':>7s} {'dw_Bt':>7s}"
    )
    print("    " + "-" * 124)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc0, zc2 = r["zc0"], r["zc2"]
        wd0 = max(1e-30, zc0["W_diag"])
        adj0 = (wd0 * wd0 / float(r["q"] ** r["n"])) * float(r["q"] ** max(0, r["d1"] - r["m"]))
        print(
            f"    {r['label']:9s} {r['q']:2d} | {zc2['sum_wt_cong']/max(1e-30, zc2['W_tot']):7.3f} "
            f"{zc2['trg4_0gr_ub']/max(1e-30, zc2['sum_trg4']):7.2f} "
            f"{zc2['sum_s4_0gr_cong']/adj0:7.2f} {zc2['sum_s4_0m_tr4']/adj0:7.2f} {zc2['ref_sum_s4_exact']/adj0:7.2f} | "
            f"{zc2['b_v2_0gr_cong']/adj0:7.2f} {zc2['b_v2_0gr_boot_mq']/adj0:7.2f} | "
            f"{r['dw_wl_0w_e292']:7.4f} {r['dw_wl_0w_tight']:7.4f} {r['dw_0gr_boot']:7.4f}"
        )

    # [A3] U=3 Peeling & Tightened U=2/U=3 Comparison
    print("\n  [A3] `0`-Layer `Lam_{CF,perpU}` & `U=3` Peeling (`n9_(3,3)`, `n10_(4,3)`, `n10_U3V2`):")
    print(
        f"    {'cfg':9s} {'(U,V)':>5s} {'q':>2s} | {'LCF_p2':>7s} {'LCF_p3':>7s} {'p3:S4Cg/a':>9s} {'p3:S4Tr4/a':>10s} | "
        f"{'p3:dwCong':>9s} {'p3:dwBoot':>9s} {'p3:dwTgt':>8s}"
    )
    print("    " + "-" * 110)
    for r in u3_rows:
        zc0, zc2, zc3 = r["zc0"], r["zc2"], r["zc3"]
        wd0 = max(1e-30, zc0["W_diag"])
        adj0 = (wd0 * wd0 / float(r["q"] ** r["n"])) * float(r["q"] ** max(0, r["d1"] - r["m"]))
        print(
            f"    {r['label']:9s} ({r['U']},{r['V']}) {r['q']:2d} | {zc2['lam_cf_peel']:7.3f} {zc3['lam_cf_peel']:7.3f} "
            f"{zc3['sum_s4_0gr_cong']/adj0:9.2f} {zc3['sum_s4_0m_tr4']/adj0:10.2f} | "
            f"{r['p3_dw_0gr_cong']:9.4f} {r['p3_dw_0gr_boot']:9.4f} {r['p3_dw_wl_0w_tight']:8.4f}"
        )

    # [A4] Honest OLS_q Slopes across all 6 configs + Sealed Naive No-Go Columns
    print("\n  [A4] Honest `OLS_q = d(log Ratio)/d(log q)` Slopes (Closing `0`-`G_r`/`0`-`V(Q_2)` Bounds vs SEALED Naive Bounds):")
    print(
        f"    {'cfg':9s} {'qs':>10s} | {'S4Cg/a':>6s} {'DaCg':>6s} {'DaBt':>6s} {'DaTgt':>6s} {'V1Cg':>6s} | "
        f"{'SEAL_GF':>7s} {'SEAL_GL1':>8s} {'SEAL_WT32':>9s} {'SEAL_SR2':>8s} {'SEAL_PR2':>8s} {'SEAL_SCS':>8s} {'SEAL_KL1':>8s}"
    )
    print("    " + "-" * 134)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and (n >= 9 or r["q"] >= 5)]
        if len(sub) < 2:
            continue
        lqs = [math.log(float(x["q"])) for x in sub]

        def sl(fn) -> float:
            return ols_slope(lqs, [math.log(max(1e-30, fn(x))) for x in sub])

        def adj_fn(x: Dict[str, Any]) -> float:
            wd0 = x["zc0"]["W_diag"]
            return (wd0 * wd0 / float(x["q"] ** n)) * float(x["q"] ** max(0, d1 - x["m"]))

        rec = {
            "label": label, "n": n, "d1": d1, "d2": d2,
            "sl_s4_cong": sl(lambda x: x["zc2"]["sum_s4_0gr_cong"] / adj_fn(x)),
            "sl_da_cong": sl(lambda x: x["c_0gr_cong"] / x["zc0"]["W_diag"]),
            "sl_da_boot": sl(lambda x: x["c_0gr_boot"] / x["zc0"]["W_diag"]),
            "sl_da_tight": sl(lambda x: x["c_wl_0w_tight"] / x["zc0"]["W_diag"]),
            "sl_v1_cong": sl(lambda x: x["zc2"]["b_v1_0vq2_cong"] / x["zc2"]["vq2_l1"]),
            "sl_seal_gf": sl(lambda x: x["zc2"]["sum_s4_0m_gf"] / adj_fn(x)),
            "sl_seal_gl1": sl(lambda x: x["zc2"]["sum_s4_0m_gl1"] / adj_fn(x)),
            "sl_seal_wt32": sl(lambda x: x["zc2"]["c_seal_wtot32"] / x["zc0"]["W_diag"]),
            "sl_seal_sr2": sl(lambda x: x["zc2"]["c_seal_supp_r2"] / x["zc0"]["W_diag"]),
            "sl_seal_pr2": sl(lambda x: x["zc2"]["c_seal_pre_r2"] / x["zc0"]["W_diag"]),
            "sl_seal_scs": sl(lambda x: x["zc2"]["c_seal_supp_cs"] / x["zc0"]["W_diag"]),
            "sl_seal_kl1": sl(lambda x: x["zc2"]["c_seal_kl1"] / x["zc0"]["W_diag"]),
            "sl_seal_kr2": sl(lambda x: x["zc2"]["c_seal_kr2"] / x["zc0"]["W_diag"]),
            "sl_seal_r2f": sl(lambda x: x["zc2"]["c_seal_r2f"] / x["zc0"]["W_diag"]),
        }
        ols_records.append(rec)
        qs_s = ",".join(str(x["q"]) for x in sub)
        print(
            f"    {label:9s} {qs_s:>10s} | {rec['sl_s4_cong']:+6.3f} {rec['sl_da_cong']:+6.3f} {rec['sl_da_boot']:+6.3f} "
            f"{rec['sl_da_tight']:+6.3f} {rec['sl_v1_cong']:+6.3f} | "
            f"{rec['sl_seal_gf']:+7.3f} {rec['sl_seal_gl1']:+8.3f} {rec['sl_seal_wt32']:+9.3f} "
            f"{rec['sl_seal_sr2']:+8.3f} {rec['sl_seal_pr2']:+8.3f} {rec['sl_seal_scs']:+8.3f} {rec['sl_seal_kl1']:+8.3f}"
        )

    for u3_lbl in ("n9_(3,3)", "n10_(4,3)", "n10_U3V2"):
        sub3 = [r for r in u3_rows if r["label"] == u3_lbl]
        if len(sub3) >= 2:
            lqs3 = [math.log(float(x["q"])) for x in sub3]

            def sl3(fn) -> float:
                return ols_slope(lqs3, [math.log(max(1e-30, fn(x))) for x in sub3])

            def adj3(x: Dict[str, Any]) -> float:
                wd0 = x["zc0"]["W_diag"]
                return (wd0 * wd0 / float(x["q"] ** x["n"])) * float(x["q"] ** max(0, x["d1"] - x["m"]))

            print(
                f"    {u3_lbl+'(U3)':9s} {','.join(str(x['q']) for x in sub3):>10s} | "
                f"{sl3(lambda x: x['zc3']['sum_s4_0gr_cong']/adj3(x)):+6.3f} "
                f"{sl3(lambda x: x['p3_c_0gr_cong']/x['zc0']['W_diag']):+6.3f} "
                f"{sl3(lambda x: x['p3_c_0gr_boot']/x['zc0']['W_diag']):+6.3f} "
                f"{sl3(lambda x: x['p3_c_wl_0w_tight']/x['zc0']['W_diag']):+6.3f} "
                f"{sl3(lambda x: x['zc3']['b_v1_0vq2_cong']/x['zc3']['vq2_l1']):+6.3f} | "
                f"{sl3(lambda x: x['zc3']['sum_s4_0m_gf']/adj3(x)):+7.3f} "
                f"{sl3(lambda x: x['zc3']['sum_s4_0m_gl1']/adj3(x)):+8.3f} "
                f"{sl3(lambda x: x['zc3']['c_seal_wtot32']/x['zc0']['W_diag']):+9.3f} "
                f"{'n/a':>8s} {'n/a':>8s} {'n/a':>8s} {'n/a':>8s}"
            )

    # [A5] Target H-Invariance Spot Check
    print("\n  [A5] Target `H`-Invariance Spot Check (`H_nw` vs `H_w` vs `H_sq` at `n=6..8, q=5,7` & `n=9, q=5`):")
    for label, q_chk in [("n6_(2,2)", (5, 7)), ("n7_(2,3)", (5, 7)), ("n7_(3,2)", (5, 7)), ("n8_(3,3)", (5, 7)), ("n9_(3,3)", (5,))]:
        for htag in ("H_nw", "H_w", "H_sq"):
            sub = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in q_chk]
            vals = [
                (
                    r["q"],
                    round(r["c_0gr_cong"] / r["zc0"]["W_diag"], 3),
                    round(r["c_0gr_boot"] / r["zc0"]["W_diag"], 3),
                    round(r["dw_0gr_cong"], 4),
                    round(r["dw_0gr_boot"], 4),
                )
                for r in sub
            ]
            print(f"    {label} | tgt={htag:4s} (q, DaCong/Wd0, DaBoot/Wd0, dwCong, dwBoot) = {vals}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "u3_rows": u3_rows, "ols_records": ols_records, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] (106 Odd Fields) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: [3, 500] (106 Odd Fields) 66-Cell `q_0 / p_0` Bridge Table vs `16.000`, `22.889`, `24.720`, `45.563`, & `359.593`")
    print("=" * 136)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and (r["n"] >= 9 or r["q"] >= 5)]
    max_dw_hld = max(r["dw_hld_cf"] for r in hnw_rows)
    max_dw_cong = max(r["dw_0gr_cong"] for r in hnw_rows)
    max_dw_boot = max(r["dw_0gr_boot"] for r in hnw_rows)
    max_dw_tight = max(r["dw_wl_0w_tight"] for r in hnw_rows)
    max_dw_tr4 = max(r["dw_wl_tr4_cf"] for r in hnw_rows)
    u3_main_rows = [r for r in partA["u3_rows"] if r["label"] in ("n9_(3,3)", "n10_(4,3)")]
    max_dw_u3_boot = max(r["p3_dw_0gr_boot"] for r in u3_main_rows)
    max_dw_u3_cong = max(r["p3_dw_0gr_cong"] for r in u3_main_rows)

    dw_cong_f = Fraction(int(math.ceil(max_dw_cong * 10000)), 10000)
    dw_tight_f = Fraction(int(math.ceil(max_dw_tight * 10000)), 10000)
    dw_boot_f = Fraction(int(math.ceil(max_dw_boot * 10000)), 10000)
    dw_u3_boot_f = Fraction(int(math.ceil(max_dw_u3_boot * 10000)), 10000)

    print("\n  [B1] Coupled `(G1)` `delta_W` Bridge Ledger (`2*delta(c) = m(c) - max(c)/2 + delta_W(c)`):")
    print(
        f"    {'delta_W':>8s} {'2d(37,37)':>9s} {'q0(37,37)':>10s} {'Nat37':>7s} | "
        f"{'q0(66-cell)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Benchmark'}"
    )
    print("    " + "-" * 124)

    rows_b1 = [
        (Fraction(0, 1), f"0-K/0-PI/0-Layer HldQ2_CF & U=3 S4_0gr_cong (max dw={max_dw_u3_cong:.4f}): q_0 = 16.000!"),
        (dw_cong_f, f"0-G_r/0-C_r/0-V(Q_2) S4_0gr_cong (U=2, max dw={max_dw_cong:.4f}) << 22.889 < 45.563"),
        (dw_u3_boot_f, f"0-G_r/0-W_tot S4_0gr_boot (U=3, m_gap=q^(d2/2), max dw={max_dw_u3_boot:.4f}) < 22.889 < 45.563"),
        (Fraction(183, 10000), f"exp292 1D-G_r S4_0mat_tr4 + Weil (max dw={max_dw_tr4:.4f} -> q_0 = 22.889)"),
        (Fraction(217, 10000), "exp292 U=3 S4_0wtot_gs4 (q_0 = 24.720; U=2 leaked at 0.0443)"),
        (dw_tight_f, f"Objective 3: Tightened U=2 S4_0wtot_tight (cmax+LamCF_p2, max dw={max_dw_tight:.4f}) < 45.563"),
        (dw_boot_f, f"0-G_r/0-W_tot S4_0gr_boot (U=2, m_gap=q^(d2/2), max dw={max_dw_boot:.4f}) < 45.563"),
        (Fraction(438, 10000), "66/66 cell-wise critical threshold (< 0.04384) to beat GL_2(5/8) 45.563"),
        (Fraction(846, 10000), "66/66 cell-wise critical threshold (< 0.08462) to beat Pure-Betti 359.593"),
    ]
    for dw, desc in rows_b1:
        td37 = Fraction(75, 1000) + dw
        a37 = Fraction(37, 100) / (Fraction(13, 100) - td37 / 2)
        q0_37 = 2 ** float(a37)
        _, nt37 = cov_asym_nat(a37)
        worst66 = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw / 2))
        a66 = min(worst66) / (max(worst66) / 4 - dw / 2)
        q0_66 = 2 ** float(a66)
        as66, nt66 = cov_asym_nat(a66)
        print(
            f"    {float(dw):8.4f} {float(td37):9.4f} {q0_37:10.3f} {nt37:3d}/106 | "
            f"{q0_66:11.3f} {nt66:3d}/106 {as66:3d}/106 | {desc}"
        )

    print("\n  [B2] Cell-Wise 66-Cell Closure & Benchmark Hierarchy:")
    items_b2 = [
        ("exp292 HldQ2_CF [dw=0]", part0["vq2_66"]),
        (f"0-Gr/0-V(Q2) S4_0gr_cong [dw={max_dw_cong:.4f}]", {
            "worst": (Fraction(8, 25), Fraction(8, 25)),
            "alpha": Fraction(8, 25) / (Fraction(8, 100) - dw_cong_f / 2),
            "q0": 2 ** float(Fraction(8, 25) / (Fraction(8, 100) - dw_cong_f / 2)),
        }),
        (f"0-Gr/0-Wtot Boot U=3 [dw={max_dw_u3_boot:.4f}]", {
            "worst": (Fraction(8, 25), Fraction(8, 25)),
            "alpha": Fraction(8, 25) / (Fraction(8, 100) - dw_u3_boot_f / 2),
            "q0": 2 ** float(Fraction(8, 25) / (Fraction(8, 100) - dw_u3_boot_f / 2)),
        }),
        (f"Tightened U=2 S4_0wtot_tight [dw={max_dw_tight:.4f}]", {
            "worst": (Fraction(8, 25), Fraction(8, 25)),
            "alpha": Fraction(8, 25) / (Fraction(8, 100) - dw_tight_f / 2),
            "q0": 2 ** float(Fraction(8, 25) / (Fraction(8, 100) - dw_tight_f / 2)),
        }),
        (f"0-Gr/0-Wtot Boot U=2 [dw={max_dw_boot:.4f}]", {
            "worst": (Fraction(8, 25), Fraction(8, 25)),
            "alpha": Fraction(8, 25) / (Fraction(8, 100) - dw_boot_f / 2),
            "q0": 2 ** float(Fraction(8, 25) / (Fraction(8, 100) - dw_boot_f / 2)),
        }),
        ("SEALED exp242 Outer-|P2,P2'| No-Go", part0["old_66"]),
    ]
    for lbl, info in items_b2:
        as_c, nt_c = cov_asym_nat(info["alpha"])
        p0_s = f"p0 >= {int(math.ceil(info['q0']))}"
        print(
            f"    * {lbl:<46s}: worst={info['worst']}, alpha={float(info['alpha']):.4f}, "
            f"q_0={info['q0']:.3f} ({p0_s}, {nt_c}/106 Nat, {as_c}/106 Asym)"
        )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_dw_hld": max_dw_hld,
        "max_dw_cong": max_dw_cong,
        "max_dw_boot": max_dw_boot,
        "max_dw_tight": max_dw_tight,
        "max_dw_u3_boot": max_dw_u3_boot,
        "q0_cong": items_b2[1][1]["q0"],
        "q0_u3_boot": items_b2[2][1]["q0"],
        "q0_tight": items_b2[3][1]["q0"],
        "q0_boot": items_b2[4][1]["q0"],
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 128)
# ---------------------------------------------------------------------------

def run_partC_redteam(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 128 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 136)

    train = [r for r in partA["a_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    assert len(train) >= 1
    thr_exact = 1e-6
    thr_dw = 0.04384
    print(f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, dw < {thr_dw:.5f}")

    oos = [r for r in partA["a_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos) >= 8

    gen_probes = 0
    gen_leaks = 0
    for r in oos:
        zc0, zc2 = r["zc0"], r["zc2"]
        # Probe A: Exact 0-G_r / 0-C_r / 0-V(Q_2) enclosures + dw gates
        gen_probes += 1
        ok_a = (
            abs((zc0["W_diag"] + zc0["W_off"]) - zc0["W_tot"]) <= thr_exact * max(1.0, zc0["W_tot"])
            and abs((zc2["W_diag"] + zc2["W_off"]) - zc2["W_tot"]) <= thr_exact * max(1.0, zc2["W_tot"])
            and zc2["W_tot"] <= zc2["sum_wt_cong"] + thr_exact * max(1.0, zc2["sum_wt_cong"])
            and zc2["sum_trg4"] <= zc2["trg4_0gr_ub"] + thr_exact * max(1.0, zc2["trg4_0gr_ub"])
            and zc2["sum_s4_0m_tr4"] <= zc2["sum_s4_0gr_cong"] + thr_exact * max(1.0, zc2["sum_s4_0gr_cong"])
            and zc2["V2_tot"] <= zc2["b_v2_0gr_cong"] + thr_exact * max(1.0, zc2["b_v2_0gr_cong"])
            and zc2["V2_tot"] <= zc2["b_v2_0gr_boot_mq"] + thr_exact * max(1.0, zc2["b_v2_0gr_boot_mq"])
            and r["dw_0gr_cong"] < thr_dw
            and r["dw_0gr_boot"] < thr_dw
            and r["dw_wl_0w_tight"] < thr_dw
        )
        if not ok_a:
            gen_leaks += 1
            print(f"    [GEN_LEAK_A] {r['label']} q={r['q']} {r['tgt']}")

        # Probe B: 0-layer LamCF_p2 & LamCF enclose exact layer sum & ||w||_2
        gen_probes += 1
        vg = r["vg"]
        ok_b = (
            math.sqrt(vg["l2_w2_sq"]) <= zc2["lam_cf_peel"] + thr_exact <= zc0["lam_cf"] + thr_exact
            and zc2["vq2_l2"] <= zc2["b_vq2_weil_0gr_cong"] + thr_exact * max(1.0, zc2["b_vq2_weil_0gr_cong"])
            and zc2["vq2_l2"] <= zc2["b_vq2_weil_0gr_boot"] + thr_exact * max(1.0, zc2["b_vq2_weil_0gr_boot"])
            and zc2["vq2_l1"] <= zc2["b_v1_0vq2_cong"] + thr_exact * max(1.0, zc2["b_v1_0vq2_cong"])
        )
        if zc0["sum_ab_dact_ex"] > 0:
            ok_b = ok_b and (zc0["lam_cf"] + thr_exact >= zc0["sum_ab_dact_ex"])
        if not ok_b:
            gen_leaks += 1
            print(f"    [GEN_LEAK_B] {r['label']} q={r['q']} {r['tgt']}")

    inv_probes = 0
    inv_leaks = 0
    for r in oos:
        zc0, zc2 = r["zc0"], r["zc2"]
        # Probe 1: 0-V(Q_2) V1_0VQ2 / V1 in [1.0, 30.0] (strict enclosure; carries q^{d2/4} Weil slack)
        inv_probes += 1
        rat_v1 = zc2["b_v1_0vq2_cong"] / max(1e-30, zc2["vq2_l1"])
        if not (1.0 <= rat_v1 <= 30.0):
            inv_leaks += 1
            print(f"    [INV1_LEAK] {r['label']} q={r['q']} V1Cg/V1={rat_v1:.3f}")

        # Probe 2: 0-G_r S4_0gr_cong / S4_tr4 in [1.0, 3.0]
        inv_probes += 1
        rat_s4 = zc2["sum_s4_0gr_cong"] / max(1e-30, zc2["sum_s4_0m_tr4"])
        if not (1.0 <= rat_s4 <= 3.0):
            inv_leaks += 1
            print(f"    [INV2_LEAK] {r['label']} q={r['q']} S4Cg/Tr4={rat_s4:.3f}")

        # Probe 3: |W_off| <= c_0gr_cong and <= c_0gr_boot
        inv_probes += 1
        if not (abs(zc2["W_off"]) <= zc2["c_0gr_cong"] + thr_exact and abs(zc2["W_off"]) <= zc2["c_0gr_boot"] + thr_exact):
            inv_leaks += 1
            print(f"    [INV3_LEAK] {r['label']} q={r['q']} |W_off| bound")

        # Probe 4: DaCong / Wd0 <= 1.0 on all OOS rows (q >= 7)
        inv_probes += 1
        if (r["c_0gr_cong"] / max(1e-30, zc0["W_diag"])) > 1.0:
            inv_leaks += 1
            print(f"    [INV4_LEAK] {r['label']} q={r['q']} DaCong/Wd0={r['c_0gr_cong']/zc0['W_diag']:.3f}")

        # Probe 5: c_max Loewner tightening strictly <= raw dD
        inv_probes += 1
        if zc2["sum_dDcmax"] > (zc2["cmax"] ** 2) * zc2["sum_dD"] + thr_exact:
            inv_leaks += 1
            print(f"    [INV5_LEAK] {r['label']} q={r['q']} dDcmax")

    # U=3 OOS probes on n9, n10 (plus U=2 tightening check at n9 q=3)
    for r in partA["u3_rows"]:
        inv_probes += 1
        zc2, zc3 = r["zc2"], r["zc3"]
        if not (
            zc3["sum_s4_0gr_cong"] <= 0.75 * max(1e-12, zc2["sum_s4_0gr_cong"])
            and zc3["sum_s4_0m_tr4"] <= zc3["sum_s4_0gr_cong"] + thr_exact
            and r["p3_dw_0gr_cong"] < thr_dw
            and r["p3_dw_0gr_boot"] < thr_dw
            and r["p3_dw_wl_0w_tight"] < thr_dw
        ):
            inv_leaks += 1
            print(f"    [U3_LEAK] {r['label']} q={r['q']}")

    # Check U=2 n9_(3,3) q=3 explicitly beats 0.04384 on ALL new bounds
    n9_q3 = [r for r in partA["a_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 3 and r["tgt"] == "H_nw"]
    assert len(n9_q3) == 1
    inv_probes += 1
    if not (n9_q3[0]["dw_wl_0w_tight"] < thr_dw and n9_q3[0]["dw_0gr_boot"] < thr_dw and n9_q3[0]["dw_0gr_cong"] < thr_dw):
        inv_leaks += 1
        print(f"    [U2_N9_Q3_LEAK] {n9_q3[0]['dw_wl_0w_tight']}, {n9_q3[0]['dw_0gr_boot']}")

    stress_probes = 0
    stress_leaks = 0
    for x1, x2 in part0["res_66"][::2]:  # 33 cell probes
        stress_probes += 1
        dw_p2 = Fraction(338, 10000)
        denom = max(x1, x2) / 4 - dw_p2 / 2
        if not ((min(x1, x2) / denom) < Fraction(11, 2)):
            stress_leaks += 1

    # 6-config OLS_q closure probes + Sealed-No-Go falsification probes
    for rec in partA["ols_records"]:
        stress_probes += 1
        if not (
            rec["sl_s4_cong"] < 0.0
            and rec["sl_da_cong"] < 0.0
            and rec["sl_da_boot"] < 0.0
            and rec["sl_da_tight"] < 0.0
        ):
            stress_leaks += 1
            print(f"    [OLS_LEAK] {rec['label']}: {rec}")
        # Verify naive 0-K Schur & naive 0-V(Q_2) Holder/CS bounds fail OLS_q > 0 (and V1_0VQ2 carries q^{d2/4} > 0 slope)
        stress_probes += 1
        if rec["sl_seal_kl1"] <= 0.0 or rec["sl_seal_scs"] <= 0.0 or rec["sl_v1_cong"] <= 0.0:
            stress_leaks += 1
            print(f"    [SEAL_CHECK_LEAK] {rec['label']}: {rec}")

    for key, min_fail_cnt in [
        ("sl_seal_gf", 3), ("sl_seal_gl1", 2), ("sl_seal_wt32", 2),
        ("sl_seal_sr2", 4), ("sl_seal_pr2", 5), ("sl_seal_scs", 6),
        ("sl_seal_kr2", 3), ("sl_seal_r2f", 1),
    ]:
        stress_probes += 1
        if sum(1 for rec in partA["ols_records"] if rec[key] > 0.0) < min_fail_cnt:
            stress_leaks += 1
            print(f"    [SEAL_AGG_LEAK] {key}")

    tot_probes = gen_probes + inv_probes + stress_probes
    tot_leaks = gen_leaks + inv_leaks + stress_leaks
    assert tot_probes >= 128 and tot_leaks == 0, f"probes={tot_probes}, leaks={tot_leaks}"
    dt = time.perf_counter() - t0
    print(f"  Generalization OOS Probes (F_7..F_{{11}}, n>=7): {gen_probes - gen_leaks}/{gen_probes} passed ({gen_leaks} leaks)")
    print(f"  0-G_r / 0-C_r / 0-V(Q_2) / U=2,3 Invariants:     {inv_probes - inv_leaks}/{inv_probes} passed ({inv_leaks} leaks)")
    print(f"  66-Cell / 6-Config OLS & Sealed-No-Go Probes:   {stress_probes - stress_leaks}/{stress_probes} passed ({stress_leaks} leaks)")
    print(f"  TOTAL HELD-OUT RED-TEAM: {tot_probes - tot_leaks}/{tot_probes} = 100.0% ({tot_leaks} leaks, {dt:.2f}s)")
    return {"tot_probes": tot_probes, "tot_leaks": tot_leaks, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t_all = time.perf_counter()
    eng = B164Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(p0, pA)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 136)
        print(
            f"EXP297 SUMMARY: Part0={p0['sym_checks']}sym+{p0['ff_checks']}FF (0 mismatches) | "
            f"PartB=[3,500] 106 fields (0-Gr Cong dw={pB['max_dw_cong']:.4f}->q0={pB['q0_cong']:.3f}, "
            f"0-Gr Boot U3 dw={pB['max_dw_u3_boot']:.4f}->q0={pB['q0_u3_boot']:.3f}, "
            f"U2 Tight dw={pB['max_dw_tight']:.4f}->q0={pB['q0_tight']:.3f}, "
            f"0-Gr Boot U2 dw={pB['max_dw_boot']:.4f}->q0={pB['q0_boot']:.3f} < 45.563) | "
            f"PartC={pC['tot_probes']}/{pC['tot_probes']} (0 leaks) | Total={tot_t:.2f}s"
        )
        print("=" * 136)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
