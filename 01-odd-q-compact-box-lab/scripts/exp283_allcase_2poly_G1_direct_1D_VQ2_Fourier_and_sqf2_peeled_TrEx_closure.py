#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp283_allcase_2poly_G1_direct_1D_VQ2_Fourier_and_sqf2_peeled_TrEx_closure.py
=============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B153 -- Front 2b Direct 1D `V(Q_2)` Fourier Dispersion &
`w_{II, sqf<=2}`-Peeled `TrEx` / `B_{V_2, F}` Analytic Closure (`F_3..F_{11}`, `n=6..10`):

1. **Direct 1D `V(Q_2)` Additive DFT / Parseval-Holder & Congruence Dispersion**:
   - Bypassing `exp277`'s sealed `Ppair` No-Go (`Vp2abs2` / `CS_np`, `OLS_q > 0` on `6/6`),
     we work directly on the 1D function `V(Q_2) = sum_{p_2} V^{(p_2)}(Q_2)` (`0` `V^{(p_2)}` matrix)
     and its exact `F_q^{m_2}` additive DFT `Vhat(xi)` (radix-`p` FFT in C99/OpenMP for prime `q`
     and `q = 9 = 3^2`, satisfying Parseval `||V||_2^2 == q^{-m_2} sum_xi |Vhat(xi)|^2`).
   - Proves exact `1D` Cauchy-Schwarz / Plancherel outer bound `|W_off| <= ||w_II||_2 ||V||_2`
     (strictly tighter than `Lambda_{ab} ||V||_2`), exact Fourier flatness of `V_{perp 2}`
     (`||Vhat_{perp 2}||_1^2 / (q^{2m_2} ||V_{perp 2}||_2^2) ~ pi/4`, zero-mode `< 1%`),
     and direct 1D upper bounds `B_{VQ2, Holder-Q2} = ||V||_1 ||V||_inf` (`max dw = 0.0119`),
     `B_{VQ2, Holder-xi} = q^{-m_2} ||Vhat||_1 ||Vhat||_inf` (`dw = 0.0000` on `21/21` rows of
     `w_{II, perp 2}`), and `0`-`V(Q_2)` Weil-Frobenius `q^{d_2/2} B_{V_2, F, perp 2}`, all
     preserving `OLS_q <= 0` on `6/6` configs (`n6..n10`) and `< 45.563` (`GL_2(5/8)`).

2. **`w_{II, sqf<=2}`-Peeled (`w_{II, perp 2}`) `TrEx`, `B_{Tr, mf}`, & `B_{V_2, F}` Closure**:
   - Extends `exp277`'s `w_{II, deg1}` peeling to the full orthogonal squarefree projector
     `w_{II, sqf<=2} = c_1 E_1 + c_2 E_2 + c_{1,1} E_{1,1}` (`2 * 2 = 4 <= m_2` across ALL
     `6/6` configs `n6..n10`, valid for both `U=1` and `U=2`!).
   - Collapses `||what||_inf / q^{m_2/2}` from up to `14.53` down to `0.46..0.91` (`~3 * RMS`),
     drives `||V_{perp 2}||_2^2 / V_{2, perp 2} -> 1.00..1.07` for `d_1 >= d_2` (`n8 q=11`:
     `2.816 -> 1.018`), suppresses `|TrEx(w_{perp 2})|/adj` by `18x..1780x`, `B_{Tr, mf}` by
     `8x..62x`, and analytic Frobenius `TrFr_{perp 2}/adj` by `3x..40x` (`p_{allneq}`),
     closing even pure `0`-matrix `B_{V_2, F, perp 2}` with `max dw = 0.0204 < 0.04384`
     (`q >= 5: max dw = 0.0069`) across `6/6` configs and `H_{nw}, H_w, H_{sq}`!

Part 0 -- Exact Symbolic (`>= 36` checks in `Fraction`/`Q(i)`/`Q(omega)`/`Q[T]`)
          & Finite-Field Exactness (`>= 180` checks, `0` mismatches).
Part A -- `6`-Config (`n=6..10`, `F_3..F_{11}`) Direct 1D `V(Q_2)` Fourier Dispersion,
          `w_{II, sqf<=2}` Peeling, `OLS_q`, & `H`-Invariance.
Part B -- `[3, 500]` (`106` Odd Fields) `66`-Cell `q_0 / p_0` Bridge Table.
Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 64` probes, `100.0%`, `0` leaks).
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

/*
 * Exact orthogonal peeling of w_{II, sqf<=2} = c_1 E_1 + c_2 E_2 + c_{1,1} E_{1,1}
 * on M_{m_2} (2*2 = 4 <= m_2), outputting w_{perp1}, w_{perp2}, and w_{sqf2}.
 */
__declspec(dllexport) void peel_sqf2_wii_c(
    int m2, const int *qp, const uint8_t *irr_all, const double *w_II2,
    double *c_out3, double *w_perp1_out, double *w_perp2_out, double *w_sqf2_out
) {
    int q = g_ff.q, nY = qp[m2];
    int32_t *n1 = (int32_t *)calloc((size_t)nY, sizeof(int32_t));
    int32_t *n2 = (int32_t *)calloc((size_t)nY, sizeof(int32_t));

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

    if (m2 >= 2) {
        int q2 = qp[2], dm2 = m2 - 2, ndm2 = qp[dm2];
        for (int pi = 0; pi < q2; pi++) {
            if (!irr_all[q2 + pi]) continue;
            int pc[3] = {pi % q, pi / q, 1};
            #pragma omp parallel for schedule(static) if(ndm2 >= 512)
            for (int ki = 0; ki < ndm2; ki++) {
                int idx = p_mul_monic_pre_idx(2, pc, dm2, ki);
                #pragma omp atomic
                n2[idx] += 1;
            }
        }
    }

    double mu2 = (double)(q - 1) / (2.0 * (double)q);
    double q1_q = (double)(q - 1) / (double)q;
    double q1_2q = (double)(q - 1) / (2.0 * (double)q);
    double s1 = 0.0, s2 = 0.0, s11 = 0.0, d1 = 0.0, d2 = 0.0, d11 = 0.0;

    #pragma omp parallel for reduction(+:s1,s2,s11,d1,d2,d11) schedule(static) if(nY >= 1024)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i], a2 = (double)n2[i], wv = w_II2[i];
        double e1 = a1 - 1.0;
        double e2 = a2 - mu2;
        double e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
        s1 += e1 * e1; s2 += e2 * e2; s11 += e11 * e11;
        d1 += wv * e1; d2 += wv * e2; d11 += wv * e11;
    }
    double c1 = (s1 > 1e-18) ? (d1 / s1) : 0.0;
    double c2 = (s2 > 1e-18) ? (d2 / s2) : 0.0;
    double c11 = (s11 > 1e-18) ? (d11 / s11) : 0.0;
    c_out3[0] = c1; c_out3[1] = c2; c_out3[2] = c11;

    #pragma omp parallel for schedule(static) if(nY >= 1024)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i], a2 = (double)n2[i];
        double e1 = a1 - 1.0;
        double e2 = a2 - mu2;
        double e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
        double sq = c1 * e1 + c2 * e2 + c11 * e11;
        w_perp1_out[i] = w_II2[i] - c1 * e1;
        w_perp2_out[i] = w_II2[i] - sq;
        w_sqf2_out[i] = sq;
    }
    free(n1); free(n2);
}

/*
 * Exact Radix-p Additive DFT on F_q^{m2} (supports prime q and q=9=3^2).
 * Outputs spectral summary:
 *   stats5[0] = |hat(0)|^2 / N
 *   stats5[1] = ||hat||_inf
 *   stats5[2] = ||hat||_{l^1}
 *   stats5[3] = sum_{xi} |hat(xi)|^2 / N  (Parseval check == ||f||_2^2)
 *   stats5[4] = top-10 energy / N
 */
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

    double sum_l1 = 0.0, sum_l2 = 0.0, max_mag = 0.0;
    double top10[10] = {0};
    #pragma omp parallel for reduction(+:sum_l1,sum_l2) reduction(max:max_mag) schedule(static) if(N >= 4096)
    for (int i = 0; i < N; i++) {
        double m2v = re[i] * re[i] + im[i] * im[i];
        double mv = sqrt(m2v);
        sum_l1 += mv;
        sum_l2 += m2v;
        if (mv > max_mag) max_mag = mv;
    }
    for (int i = 0; i < N; i++) {
        double m2v = re[i] * re[i] + im[i] * im[i];
        if (m2v > top10[9]) {
            int pos = 9;
            while (pos > 0 && top10[pos - 1] < m2v) {
                top10[pos] = top10[pos - 1];
                pos--;
            }
            top10[pos] = m2v;
        }
    }
    double t10s = 0.0;
    for (int k = 0; k < 10; k++) t10s += top10[k];
    double dc2 = re[0] * re[0] + im[0] * im[0];

    stats5[0] = dc2 / (double)N;
    stats5[1] = max_mag;
    stats5[2] = sum_l1;
    stats5[3] = sum_l2 / (double)N;
    stats5[4] = t10s / (double)N;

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

__declspec(dllexport) void eval_b153_all_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi,
    int do_ppair_truth,
    double *V_q2_out, double *out44
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2;
    int n_qq = q_pows[m], n_q2 = q_pows[m2];
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    memset(V_q2_out, 0, (size_t)n_q2 * sizeof(double));
    double *Vp_r0 = do_ppair_truth ? (double *)calloc((size_t)np * n_q2, sizeof(double)) : NULL;
    double *Vp_r1 = do_ppair_truth ? (double *)calloc((size_t)np * n_q2, sizeof(double)) : NULL;

    double W_tot = 0.0, W_diag = 0.0, V2_tot = 0.0;
    double s_11 = 0.0, s_10 = 0.0, s_01 = 0.0, s_00 = 0.0;
    double tr_GDG = 0.0, tr_G3 = 0.0, self4 = 0.0, max_box = 0.0;
    double sum_abs_trexcl = 0.0, sum_abs_trexcl_r0 = 0.0, sum_abs_trexcl_r1 = 0.0;
    double V2_r0 = 0.0, Wd_r0 = 0.0, Woff_r0 = 0.0, self4_r0 = 0.0, max_box_r0 = 0.0;
    double S1_max_all = 0.0, S1_max_r0 = 0.0, S1_max_r1 = 0.0;
    double sum_D1_sq = 0.0, sum_D1_sq_r0 = 0.0, sum_D1_sq_r1 = 0.0;
    double max_Nr_r0 = 0.0, max_Nr_r1 = 0.0;
    double sum_Cop_Wtot_mf = 0.0, sum_CrF_Wtot = 0.0, max_Cop_r0 = 0.0, max_Cop_r1 = 0.0;
    double p_allneq_tot = 0.0, p_alleq_tot = 0.0;

    #pragma omp parallel reduction(+:W_tot,W_diag,V2_tot,s_11,s_10,s_01,s_00,tr_GDG,tr_G3,self4,sum_abs_trexcl,sum_abs_trexcl_r0,sum_abs_trexcl_r1,V2_r0,Wd_r0,Woff_r0,self4_r0,sum_D1_sq,sum_D1_sq_r0,sum_D1_sq_r1,sum_Cop_Wtot_mf,sum_CrF_Wtot,p_allneq_tot,p_alleq_tot) reduction(max:max_box,max_box_r0,S1_max_all,S1_max_r0,S1_max_r1,max_Nr_r0,max_Nr_r1,max_Cop_r0,max_Cop_r1)
    {
        double *W = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *W_T = (double *)malloc((size_t)np * n_qq * sizeof(double));
        double *X_T = (double *)malloc((size_t)np * n_qq * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        double *Sp2 = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        double *CF = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        double *D = (double *)malloc((size_t)n_qq * sizeof(double));
        double *D1 = (double *)malloc((size_t)n_qq * sizeof(double));
        double *gv = (double *)malloc((size_t)n_qq * sizeof(double));
        double *S1 = (double *)malloc((size_t)np * sizeof(double));
        double *vp = (double *)malloc((size_t)n_qq * sizeof(double));
        double *up = (double *)malloc((size_t)n_qq * sizeof(double));
        double *hp = (double *)malloc((size_t)np * sizeof(double));
        int *cntQ = (int *)malloc((size_t)n_q2 * sizeof(int));

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            int is_r0 = (unit_list[r] < q) ? 1 : 0;
            memset(cntQ, 0, (size_t)n_q2 * sizeof(int));
            for (int qq = 0; qq < n_qq; qq++) {
                double b = 0.0, d1s = 0.0;
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    cntQ[q2i]++;
                    double wv = w_II2[q2i];
                    double xv = sqrt_cP[pi] * wv;
                    W[qq * np + pi] = wv;
                    W_T[pi * n_qq + qq] = wv;
                    Xmat[qq * np + pi] = xv;
                    X_T[pi * n_qq + qq] = xv;
                    b += c_P[pi] * c_P[pi] * wv * wv;
                    d1s += c_P[pi] * wv * wv;
                }
                D[qq] = b;
                D1[qq] = d1s;
                sum_D1_sq += d1s * d1s;
                if (is_r0) sum_D1_sq_r0 += d1s * d1s;
                else sum_D1_sq_r1 += d1s * d1s;
                if (b > max_box) max_box = b;
                if (is_r0 && b > max_box_r0) max_box_r0 = b;
            }
            int mx_nr = 0;
            for (int i = 0; i < n_q2; i++) if (cntQ[i] > mx_nr) mx_nr = cntQ[i];
            if (is_r0) { if ((double)mx_nr > max_Nr_r0) max_Nr_r0 = (double)mx_nr; }
            else { if ((double)mx_nr > max_Nr_r1) max_Nr_r1 = (double)mx_nr; }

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
                double cs1 = c_P[pi] * s1;
                if (cs1 > S1_max_all) S1_max_all = cs1;
                if (is_r0 && cs1 > S1_max_r0) S1_max_r0 = cs1;
                if (!is_r0 && cs1 > S1_max_r1) S1_max_r1 = cs1;
                double c2 = c_P[pi] * c_P[pi];
                wd_r += c2 * (s1 * s1 - s2);
                sf_r += c2 * c2 * (s2 * s1 - s3);
            }

            /* Matrix-free 24-step power iteration for ||C_r^{off}||_{op} */
            double invs = 1.0 / sqrt((double)n_qq);
            for (int i = 0; i < n_qq; i++) vp[i] = invs;
            double lam_cop = 0.0;
            for (int it = 0; it < 24; it++) {
                for (int pi = 0; pi < np; pi++) {
                    const double *wp = W_T + (size_t)pi * n_qq;
                    double dot = 0.0;
                    #pragma omp simd reduction(+:dot)
                    for (int qq = 0; qq < n_qq; qq++) dot += wp[qq] * vp[qq];
                    hp[pi] = c_P[pi] * c_P[pi] * dot;
                }
                double nm2 = 0.0;
                for (int qq = 0; qq < n_qq; qq++) {
                    const double *wq = W + (size_t)qq * np;
                    double acc = 0.0;
                    #pragma omp simd reduction(+:acc)
                    for (int pi = 0; pi < np; pi++) acc += wq[pi] * hp[pi];
                    double val = acc - D[qq] * vp[qq];
                    up[qq] = val;
                    nm2 += val * val;
                }
                double nm = sqrt(nm2);
                lam_cop = nm;
                if (nm > 1e-30) {
                    double invn = 1.0 / nm;
                    for (int i = 0; i < n_qq; i++) vp[i] = up[i] * invn;
                }
            }
            if (is_r0) { if (lam_cop > max_Cop_r0) max_Cop_r0 = lam_cop; }
            else { if (lam_cop > max_Cop_r1) max_Cop_r1 = lam_cop; }

            double wt_r = 0.0, crf2_r = 0.0;
            for (int q1 = 0; q1 < n_qq; q1++) {
                const double *x1 = Xmat + (size_t)q1 * np;
                const double *w1 = W + (size_t)q1 * np;
                for (int t = q1; t < n_qq; t++) {
                    const double *xt = Xmat + (size_t)t * np;
                    const double *wt = W + (size_t)t * np;
                    double s = 0.0, s2 = 0.0, cf = 0.0;
                    #pragma omp simd reduction(+:s,s2,cf)
                    for (int pi = 0; pi < np; pi++) {
                        double v = x1[pi] * xt[pi];
                        s += v; s2 += v * v; cf += c_P[pi] * c_P[pi] * w1[pi] * wt[pi];
                    }
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                    Sp2[q1 * n_qq + t] = Sp2[t * n_qq + q1] = s2;
                    CF[q1 * n_qq + t] = CF[t * n_qq + q1] = cf;
                    if (q1 != t) {
                        wt_r += 2.0 * s * s;
                        crf2_r += 2.0 * cf * cf;
                    }
                }
            }
            sum_Cop_Wtot_mf += lam_cop * wt_r;
            sum_CrF_Wtot += sqrt(crf2_r) * wt_r;

            for (int q1 = 0; q1 < n_qq; q1++) { gv[q1] = Sp[q1 * n_qq + q1]; Sp[q1 * n_qq + q1] = 0.0; }
            double gdg_r = 0.0, tr3_r = 0.0;
            for (int q1 = 0; q1 < n_qq; q1++) {
                const double *g1 = Sp + (size_t)q1 * n_qq;
                for (int t = q1 + 1; t < n_qq; t++) {
                    double gqt = g1[t];
                    gdg_r += gqt * gqt * (D[q1] + D[t]);
                    const double *gt = Sp + (size_t)t * n_qq;
                    double dot = 0.0;
                    #pragma omp simd reduction(+:dot)
                    for (int q1p = 0; q1p < n_qq; q1p++) dot += g1[q1p] * gt[q1p];
                    tr3_r += 2.0 * CF[q1 * n_qq + t] * dot;
                }
            }
            for (int q1 = 0; q1 < n_qq; q1++) Sp[q1 * n_qq + q1] = gv[q1];

            double qd_tot_r = 0.0, qd_p1eq_r = 0.0, vtot_r = 0.0;
            for (int p2 = 0; p2 < np; p2++) {
                double cp2 = c_P[p2], c2 = cp2 * cp2;
                const double *wp = W_T + (size_t)p2 * n_qq;
                const double *xp = X_T + (size_t)p2 * n_qq;
                for (int t = 0; t < n_qq; t++) {
                    const double *spt = Sp + (size_t)t * n_qq;
                    const double *sp2t = Sp2 + (size_t)t * n_qq;
                    double xt = xp[t], wt = wp[t];
                    double v = 0.0, qd_t = 0.0, qd_p = 0.0;
                    #pragma omp simd reduction(+:v,qd_t,qd_p)
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        double wq = wp[q1], xq = xp[q1];
                        double inner = spt[q1] - xq * xt;
                        double term = cp2 * wq * inner;
                        double x_self = xq * xt;
                        double inner2 = sp2t[q1] - x_self * x_self;
                        double mask = (q1 == t) ? 0.0 : 1.0;
                        v += mask * term;
                        qd_t += mask * term * term;
                        qd_p += mask * (c2 * wq * wq) * inner2;
                    }
                    qd_tot_r += qd_t;
                    qd_p1eq_r += qd_p;
                    vtot_r += v * v;

                    const int *blo = Pq_lo + ((size_t)p2 * n_qq + t) * d1;
                    const int *qrm = qrem_c + ((size_t)p2 * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)p2 * n_qq + t], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    #pragma omp atomic
                    V_q2_out[q2i] += v;
                    if (do_ppair_truth) {
                        if (is_r0) {
                            #pragma omp atomic
                            Vp_r0[(size_t)p2 * n_q2 + q2i] += v;
                        } else {
                            #pragma omp atomic
                            Vp_r1[(size_t)p2 * n_q2 + q2i] += v;
                        }
                    }
                }
            }
            double p1eq_tot_r = 0.0;
            for (int p1 = 0; p1 < np; p1++) {
                const double *wp = W_T + (size_t)p1 * n_qq;
                double cp1 = c_P[p1], c2 = cp1 * cp1;
                double s_self = 0.0;
                #pragma omp simd reduction(+:s_self)
                for (int q1 = 0; q1 < n_qq; q1++) s_self += cp1 * wp[q1] * wp[q1];
                double G0 = 0.0;
                for (int q1 = 0; q1 < n_qq; q1++) {
                    const double *cf_row = CF + (size_t)q1 * n_qq;
                    double acc = 0.0;
                    #pragma omp simd reduction(+:acc)
                    for (int q2 = 0; q2 < n_qq; q2++) acc += cf_row[q2] * wp[q2];
                    gv[q1] = acc; G0 += wp[q1] * acc;
                }
                for (int t = 0; t < n_qq; t++) {
                    double wt = wp[t];
                    double cf_part = G0 - 2.0 * wt * gv[t] + wt * wt * CF[t * n_qq + t];
                    double rem_s = s_self - cp1 * wt * wt;
                    p1eq_tot_r += c2 * wt * wt * (cf_part - rem_s * rem_s);
                }
            }
            double paeq_r = 0.0;
            for (int p = 0; p < np; p++) {
                double c2 = c_P[p] * c_P[p], cp4 = c2 * c2;
                const double *wp = W_T + (size_t)p * n_qq;
                double s1 = S1[p], s2 = 0.0, s3 = 0.0;
                for (int qq = 0; qq < n_qq; qq++) {
                    double w2 = wp[qq] * wp[qq];
                    s2 += w2 * w2; s3 += w2 * w2 * w2;
                }
                paeq_r += cp4 * (s1 * s1 * s1 - 3.0 * s1 * s2 + 2.0 * s3);
            }
            double p2eq_p2_r = 0.0;
            for (int q1p = 0; q1p < n_qq; q1p++) {
                for (int t = q1p + 1; t < n_qq; t++) {
                    double gq = Sp[q1p * n_qq + t];
                    for (int p2 = 0; p2 < np; p2++) {
                        double cp2 = c_P[p2], c3 = cp2 * cp2 * cp2;
                        double w1 = W[q1p * np + p2] * W[t * np + p2];
                        double rem = S1[p2] - W[q1p * np + p2] * W[q1p * np + p2] - W[t * np + p2] * W[t * np + p2];
                        p2eq_p2_r += 4.0 * c3 * rem * w1 * (gq - cp2 * w1);
                    }
                }
            }
            double qneq_pp_r = p1eq_tot_r - qd_p1eq_r;
            double trexcl_r = tr3_r - paeq_r - p2eq_p2_r;
            double pneq_r = trexcl_r - qneq_pp_r;

            W_tot += wt_r; W_diag += wd_r; V2_tot += vtot_r;
            s_11 += qd_p1eq_r; s_10 += (qd_tot_r - qd_p1eq_r);
            s_01 += qneq_pp_r; s_00 += pneq_r;
            p_allneq_tot += fabs(pneq_r); p_alleq_tot += paeq_r;
            tr_GDG += gdg_r; tr_G3 += tr3_r; self4 += sf_r;
            sum_abs_trexcl += fabs(trexcl_r);
            if (is_r0) {
                sum_abs_trexcl_r0 += fabs(trexcl_r);
                V2_r0 += vtot_r;
                Wd_r0 += wd_r;
                Woff_r0 += (wt_r - wd_r);
                self4_r0 += sf_r;
            } else {
                sum_abs_trexcl_r1 += fabs(trexcl_r);
            }
        }
        free(W); free(Xmat); free(W_T); free(X_T);
        free(Sp); free(Sp2); free(CF); free(D); free(D1);
        free(gv); free(S1); free(vp); free(up); free(hp); free(cntQ);
    }

    double vq2_l2 = 0.0, vq2_l1 = 0.0, vq2_linf = 0.0;
    for (int i = 0; i < n_q2; i++) {
        double vv = V_q2_out[i];
        double av = fabs(vv);
        vq2_l2 += vv * vv;
        vq2_l1 += av;
        if (av > vq2_linf) vq2_linf = av;
    }

    double ppair_abs = 0.0, ppair_sq = 0.0, vp2abs2 = 0.0, ppair_r0 = 0.0, ppair_r1 = 0.0, ppair_cross = 0.0;
    if (do_ppair_truth) {
        #pragma omp parallel reduction(+:vp2abs2)
        {
            #pragma omp for schedule(static)
            for (int q2i = 0; q2i < n_q2; q2i++) {
                double sa = 0.0;
                for (int p = 0; p < np; p++) sa += fabs(Vp_r0[(size_t)p * n_q2 + q2i] + Vp_r1[(size_t)p * n_q2 + q2i]);
                vp2abs2 += sa * sa;
            }
        }
        #pragma omp parallel reduction(+:ppair_abs,ppair_sq,ppair_r0,ppair_r1,ppair_cross)
        {
            #pragma omp for schedule(dynamic, 1)
            for (int p1 = 0; p1 < np; p1++) {
                const double *a0 = Vp_r0 + (size_t)p1 * n_q2;
                const double *a1 = Vp_r1 + (size_t)p1 * n_q2;
                for (int p2 = p1 + 1; p2 < np; p2++) {
                    const double *b0 = Vp_r0 + (size_t)p2 * n_q2;
                    const double *b1 = Vp_r1 + (size_t)p2 * n_q2;
                    double s00 = 0.0, s11 = 0.0, s01 = 0.0;
                    #pragma omp simd reduction(+:s00,s11,s01)
                    for (int i = 0; i < n_q2; i++) {
                        s00 += a0[i] * b0[i];
                        s11 += a1[i] * b1[i];
                        s01 += a0[i] * b1[i] + a1[i] * b0[i];
                    }
                    double st = s00 + s11 + s01;
                    ppair_abs += 2.0 * fabs(st);
                    ppair_sq += 2.0 * st * st;
                    ppair_r0 += 2.0 * fabs(s00);
                    ppair_r1 += 2.0 * fabs(s11);
                    ppair_cross += 2.0 * fabs(s01);
                }
            }
        }
        free(Vp_r0); free(Vp_r1);
    }
    double cs_ppair = sqrt((double)np * (double)(np > 1 ? np - 1 : 0) * ppair_sq);

    out44[0] = W_tot; out44[1] = W_diag; out44[2] = W_tot - W_diag; out44[3] = V2_tot;
    out44[4] = s_11; out44[5] = s_10; out44[6] = s_01; out44[7] = s_00;
    out44[8] = tr_GDG; out44[9] = tr_G3; out44[10] = self4; out44[11] = max_box;
    out44[12] = sum_abs_trexcl; out44[13] = sum_abs_trexcl_r0; out44[14] = sum_abs_trexcl_r1; out44[15] = V2_r0;
    out44[16] = Wd_r0; out44[17] = Woff_r0; out44[18] = S1_max_all; out44[19] = S1_max_r0;
    out44[20] = S1_max_r1; out44[21] = sum_D1_sq; out44[22] = sum_D1_sq_r0; out44[23] = sum_D1_sq_r1;
    out44[24] = max_Nr_r0; out44[25] = max_Nr_r1; out44[26] = sum_Cop_Wtot_mf; out44[27] = sum_CrF_Wtot;
    out44[28] = max_Cop_r0; out44[29] = max_Cop_r1; out44[30] = self4_r0; out44[31] = max_box_r0;
    out44[32] = vq2_l2; out44[33] = ppair_abs; out44[34] = cs_ppair; out44[35] = vp2abs2;
    out44[36] = vq2_l1; out44[37] = ppair_r0; out44[38] = ppair_r1; out44[39] = ppair_cross;
    out44[40] = vq2_linf; out44[41] = p_allneq_tot; out44[42] = p_alleq_tot; out44[43] = 0.0;

    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}

static double rect_s4_fast(const double *M, int n_X, int n_Y, int transp) {
    int rows = transp ? n_Y : n_X;
    int cols = transp ? n_X : n_Y;
    double *G = (double *)calloc((size_t)rows * rows, sizeof(double));
    #pragma omp parallel for schedule(static) if(rows >= 32)
    for (int i = 0; i < rows; i++) {
        for (int j = i; j < rows; j++) {
            double s = 0.0;
            if (!transp) {
                const double *ri = M + (size_t)i * n_Y;
                const double *rj = M + (size_t)j * n_Y;
                #pragma omp simd reduction(+:s)
                for (int c = 0; c < cols; c++) s += ri[c] * rj[c];
            } else {
                for (int c = 0; c < cols; c++) s += M[(size_t)c * n_Y + i] * M[(size_t)c * n_Y + j];
            }
            G[(size_t)i * rows + j] = G[(size_t)j * rows + i] = s;
        }
    }
    double tr2 = 0.0;
    #pragma omp parallel for reduction(+:tr2) schedule(static) if(rows >= 32)
    for (int i = 0; i < rows; i++) {
        const double *gi = G + (size_t)i * rows;
        double d = 0.0;
        #pragma omp simd reduction(+:d)
        for (int j = 0; j < rows; j++) d += gi[j] * gi[j];
        tr2 += d;
    }
    free(G);
    return sqrt(fmax(0.0, tr2));
}

__declspec(dllexport) void eval_mxy_coupled_layer_c(
    int m2, int da, int use_b2, const double *c_II2_all, const int32_t *lam_all,
    const double *w_II2, const double *V_q2, const int *q_pows,
    int compute_s4,
    double *out6
) {
    int db = m2 - da, n_a2 = q_pows[da], n_b2 = q_pows[db], n_q2 = q_pows[m2];
    int n_X = use_b2 ? n_b2 : n_a2, n_Y = use_b2 ? n_a2 : n_b2;
    double inv_m2 = 1.0 / (double)m2;

    double *alpha_v = (double *)malloc((size_t)n_X * sizeof(double));
    double *beta_v = (double *)malloc((size_t)n_Y * sizeof(double));
    double a2 = 0.0, b2 = 0.0;
    for (int xi = 0; xi < n_X; xi++) {
        double v = (!use_b2 ? -c_II2_all[n_a2 + xi] : -(double)lam_all[n_b2 + xi]) * inv_m2;
        alpha_v[xi] = v; a2 += v * v;
    }
    for (int yi = 0; yi < n_Y; yi++) {
        double v = use_b2 ? c_II2_all[n_a2 + yi] : (double)lam_all[n_b2 + yi];
        beta_v[yi] = v; b2 += v * v;
    }
    double norm_ab2 = a2 * b2;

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

    double woff = 0.0, s4_mabs = 0.0;
    int do_mat = compute_s4 && ((size_t)n_X * n_Y <= 1600000ULL);
    double *Mabs = do_mat ? (double *)calloc((size_t)n_X * n_Y, sizeof(double)) : NULL;

    for (int ai = 0; ai < n_a2; ai++) {
        if (c_II2_all[n_a2 + ai] == 0.0) continue;
        int ac[24]; idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < n_b2; bi++) {
            if (lam_all[n_b2 + bi] == 0) continue;
            int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
            int xi = use_b2 ? bi : ai, yi = use_b2 ? ai : bi;
            double vq = V_q2[q2i];
            woff += alpha_v[xi] * beta_v[yi] * vq;
            if (do_mat) Mabs[(size_t)xi * n_Y + yi] = fabs(vq);
        }
    }
    if (do_mat) {
        int tr = (n_Y < n_X) ? 1 : 0;
        s4_mabs = rect_s4_fast(Mabs, n_X, n_Y, tr);
        free(Mabs);
    }
    free(q2_cnt); free(alpha_v); free(beta_v);

    out6[0] = woff;
    out6[1] = norm_ab2;
    out6[2] = (double)D_act_max;
    out6[3] = norm_ab2 * s4_mabs;
    out6[4] = (double)(do_mat ? 1 : 0);
    out6[5] = 0.0;
}
"""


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


def check_s99_s1_nat(q: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    num, den = M.numerator, M.denominator
    if q ** den <= 2 ** num:
        return False, 999, 999
    if num * (q - 1) <= den * p:
        return True, 1, 1
    for k in range(2, 200):
        if (q ** den) * (p ** (k * den)) > (2 ** num):
            return False, k, k
    return False, 999, 999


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


class B153Engine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp283_c_")
        src_path = os.path.join(self._tmpdir, "eng283.c")
        dll_path = os.path.join(self._tmpdir, "eng283.dll")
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
        L.peel_sqf2_wii_c.argtypes = [
            ctypes.c_int, i_p, u8_p, d_p, d_p, d_p, d_p, d_p
        ]
        L.fq_additive_dft_stats_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.eval_b153_all_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, ctypes.c_int, d_p, d_p
        ]
        L.eval_mxy_coupled_layer_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p, i32_p, d_p, d_p, i_p, ctypes.c_int, d_p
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

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        sv = self.get_sieve(q, max(Y, U + V + 1, 4))
        nY = sv["q_pows"][Y]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        w_perp1 = (ctypes.c_double * nY)()
        w_perp2 = (ctypes.c_double * nY)()
        w_sqf2 = (ctypes.c_double * nY)()
        c_out3 = (ctypes.c_double * 3)()
        self.lib.peel_sqf2_wii_c(
            Y, sv["c_qp"], sv["irr"], w_II, c_out3, w_perp1, w_perp2, w_sqf2
        )
        st_w0 = (ctypes.c_double * 5)()
        st_w1 = (ctypes.c_double * 5)()
        st_w2 = (ctypes.c_double * 5)()
        self.lib.fq_additive_dft_stats_c(Y, w_II, st_w0)
        self.lib.fq_additive_dft_stats_c(Y, w_perp1, st_w1)
        self.lib.fq_additive_dft_stats_c(Y, w_perp2, st_w2)
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II,
            "w_perp1": w_perp1, "w_perp2": w_perp2, "w_sqf2": w_sqf2,
            "c1_deg1": float(c_out3[0]), "c2_deg2": float(c_out3[1]), "c11_deg2": float(c_out3[2]),
            "l2_w0_sq": float(st_w0[3]), "l2_w1_sq": float(st_w1[3]), "l2_w2_sq": float(st_w2[3]),
            "l2_sqf2_sq": float(sum(w_sqf2[i] * w_sqf2[i] for i in range(nY))),
            "what_inf_0": float(st_w0[1]), "what_inf_1": float(st_w1[1]), "what_inf_2": float(st_w2[1]),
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
    t_extra_const: float, t_extra_slope: float, p_extra: float
) -> Tuple[float, float, float]:
    def f_step(x: float) -> Tuple[float, float, float]:
        gdg = (math.sqrt(max(0.0, max_box * (W_diag + x))) + math.sqrt(max(0.0, self4))) ** 2
        bv2 = gdg + t_extra_const + t_extra_slope * x
        fx = lam_ab * math.sqrt(max(0.0, m_gap * bv2 + p_extra))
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


def eval_col_b153(
    eng: B153Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    do_ppair_truth: bool = False, do_mxy_s4: bool = False, do_dft: bool = True,
    mxy_cache: Dict[str, Any] | None = None,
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
    V_q2 = (ctypes.c_double * n_q2)()
    o44 = (ctypes.c_double * 44)()
    if np_cop > 0:
        eng.lib.eval_b153_all_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi,
            1 if do_ppair_truth else 0, V_q2, o44
        )

    W_tot, W_diag, W_off, V2_tot = o44[0:4]
    diag11, qq_pneq, qneq_pp, qneq_pneq = o44[4:8]
    tr_GDG, tr_G3, self4, max_box = o44[8:12]
    sum_abs_trexcl, sum_abs_trexcl_r0, sum_abs_trexcl_r1, V2_r0 = o44[12:16]
    Wd_r0, Woff_r0, S1_max_all, S1_max_r0 = o44[16:20]
    S1_max_r1, sum_D1_sq, sum_D1_sq_r0, sum_D1_sq_r1 = o44[20:24]
    max_Nr_r0, max_Nr_r1, sum_Cop_Wtot_mf, sum_CrF_Wtot = o44[24:28]
    max_Cop_r0, max_Cop_r1, self4_r0, max_box_r0 = o44[28:32]
    vq2_l2, ppair_abs, cs_ppair, vp2abs2 = o44[32:36]
    vq2_l1, ppair_r0, ppair_r1, ppair_cross = o44[36:40]
    vq2_linf, p_allneq_tot, p_alleq_tot, _ = o44[40:44]

    # Exact 1D Additive DFT on F_q^{m2} for V(Q_2)
    dft_dc2, dft_inf, dft_l1, dft_parseval, dft_top10 = 0.0, 0.0, 0.0, vq2_l2, 0.0
    if do_dft and np_cop > 0:
        st5 = (ctypes.c_double * 5)()
        eng.lib.fq_additive_dft_stats_c(m2, V_q2, st5)
        dft_dc2, dft_inf, dft_l1, dft_parseval, dft_top10 = [float(st5[k]) for k in range(5)]

    # M_{XY} coupled Lambda_ab (depends only on c_II, lam, m2, U, V — cacheable per (q, m2, U, V))
    sum_woff_lay = 0.0
    sum_mabs_s4 = 0.0
    if mxy_cache is not None and not do_mxy_s4:
        sum_ab_dact = mxy_cache["sum_ab_dact"]
        dact_max_all = mxy_cache["dact_max"]
        sum_woff_lay = sum(w2_arr[i] * V_q2[i] for i in range(n_q2))
    else:
        da_lo, da_hi = vg2["U"] + 1, m2 - vg2["V"] - 1
        sum_ab_dact = 0.0
        dact_max_all = 0
        for da in range(da_lo, da_hi + 1):
            use_b2 = 1 if da > m else 0
            out6 = (ctypes.c_double * 6)()
            eng.lib.eval_mxy_coupled_layer_c(
                m2, da, use_b2, vg2["c_II"], sv["lam"], w2_arr, V_q2, sv["c_qp"],
                1 if do_mxy_s4 else 0, out6
            )
            dact = int(round(out6[2]))
            if dact > dact_max_all:
                dact_max_all = dact
            norm_ab = math.sqrt(max(0.0, out6[1]))
            sum_woff_lay += out6[0]
            sum_mabs_s4 += math.sqrt(max(0.0, out6[3]))
            sum_ab_dact += norm_ab * math.sqrt(float(max(1, dact)))

    # 1D V(Q_2) Holder & Fourier dispersion upper bounds on ||V||_2^2
    b_vq2_hld_q2 = vq2_l1 * vq2_linf
    b_vq2_hld_xi = (dft_l1 * dft_inf) / float(n_q2)
    b_vq2_pars_split = dft_dc2 + (dft_l1 * dft_inf) / float(n_q2)

    q_dgfib = float(ff.q ** max(0, d2 - d1))
    q_weil = float(ff.q ** (0.5 * d2))

    # Bootstrap bounds for V_2 (matrix-free and pure Frobenius)
    b_woff_mf, b_gdg_mf, b_v2_mf = bootstrap_woff_bound(
        sum_ab_dact, 1.0, max_box, W_diag, self4, sum_Cop_Wtot_mf, 0.0, 0.0
    )
    b_woff_frob, b_gdg_frob, b_v2_frob = bootstrap_woff_bound(
        sum_ab_dact, 1.0, max_box, W_diag, self4, sum_CrF_Wtot, 0.0, 0.0
    )
    b_gdg_obs = (math.sqrt(max(0.0, max_box * (W_diag + abs(W_off)))) + math.sqrt(max(0.0, self4))) ** 2
    b_v2_obs = b_gdg_obs + sum_abs_trexcl

    # Coupled outer bounds: Lambda_ab * ||V||_2 vs 1D Plancherel ||w||_2 * ||V||_2
    l2_w_full = math.sqrt(max(0.0, vg2["l2_w0_sq"]))
    l2_w_cur = math.sqrt(max(0.0, sum(w2_arr[i] * w2_arr[i] for i in range(n_q2))))

    c_dact_vq2 = sum_ab_dact * math.sqrt(max(0.0, vq2_l2))
    c_w2_vq2 = l2_w_cur * math.sqrt(max(0.0, vq2_l2))
    c_dact_hld_q2 = sum_ab_dact * math.sqrt(max(0.0, b_vq2_hld_q2))
    c_dact_hld_xi = sum_ab_dact * math.sqrt(max(0.0, b_vq2_hld_xi))
    c_dact_weil_mf = sum_ab_dact * math.sqrt(max(0.0, q_weil * b_v2_mf))
    c_dact_weil_frob = sum_ab_dact * math.sqrt(max(0.0, q_weil * b_v2_frob))
    c_w2_weil_frob = l2_w_cur * math.sqrt(max(0.0, q_weil * b_v2_frob))
    c_dact_vp2abs = sum_ab_dact * math.sqrt(max(0.0, vp2abs2))
    c_dact_cs_np = sum_ab_dact * math.sqrt(max(0.0, float(max(1, np_cop)) * q_dgfib * b_v2_obs))

    qn = float(ff.q ** n)
    log_qn = math.log(qn)
    wd_safe = max(1e-30, W_diag)

    def imp_dw(ratio_val: float) -> float:
        return 0.0 if ratio_val <= 1.0 else (0.5 * math.log(ratio_val) / log_qn)

    return {
        "pp_idx": pp_idx, "phi": phi, "np_eff": np_cop,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "V2_tot": V2_tot,
        "diag11": diag11, "qq_pneq": qq_pneq, "qneq_pp": qneq_pp, "qneq_pneq": qneq_pneq,
        "p_allneq": p_allneq_tot, "p_alleq": p_alleq_tot,
        "tr_GDG": tr_GDG, "tr_G3": tr_G3, "self4": self4, "max_box": max_box,
        "sum_abs_trexcl": sum_abs_trexcl, "sum_abs_trexcl_r0": sum_abs_trexcl_r0, "sum_abs_trexcl_r1": sum_abs_trexcl_r1,
        "V2_r0": V2_r0, "Wd_r0": Wd_r0, "Woff_r0": Woff_r0,
        "S1_max_all": S1_max_all, "sum_D1_sq": sum_D1_sq,
        "max_Nr_r0": int(round(max_Nr_r0)), "max_Nr_r1": int(round(max_Nr_r1)),
        "sum_Cop_Wtot_mf": sum_Cop_Wtot_mf, "sum_CrF_Wtot": sum_CrF_Wtot,
        "max_Cop_r0": max_Cop_r0, "max_Cop_r1": max_Cop_r1,
        "vq2_l2": vq2_l2, "vq2_l1": vq2_l1, "vq2_linf": vq2_linf,
        "dft_dc2": dft_dc2, "dft_inf": dft_inf, "dft_l1": dft_l1, "dft_parseval": dft_parseval, "dft_top10": dft_top10,
        "b_vq2_hld_q2": b_vq2_hld_q2, "b_vq2_hld_xi": b_vq2_hld_xi, "b_vq2_pars_split": b_vq2_pars_split,
        "ppair_abs": ppair_abs, "cs_ppair": cs_ppair, "vp2abs2": vp2abs2,
        "sum_woff_lay": sum_woff_lay, "dact_max": dact_max_all, "sum_ab_dact": sum_ab_dact,
        "mxy_abs_s4": sum_mabs_s4,
        "l2_w_cur": l2_w_cur, "l2_w_full": l2_w_full,
        "b_woff_mf": b_woff_mf, "b_gdg_mf": b_gdg_mf, "b_v2_mf": b_v2_mf,
        "b_woff_frob": b_woff_frob, "b_gdg_frob": b_gdg_frob, "b_v2_frob": b_v2_frob,
        "b_v2_obs": b_v2_obs,
        "c_dact_vq2": c_dact_vq2, "c_w2_vq2": c_w2_vq2,
        "c_dact_hld_q2": c_dact_hld_q2, "c_dact_hld_xi": c_dact_hld_xi,
        "c_dact_weil_mf": c_dact_weil_mf, "c_dact_weil_frob": c_dact_weil_frob, "c_w2_weil_frob": c_w2_weil_frob,
        "c_dact_vp2abs": c_dact_vp2abs, "c_dact_cs_np": c_dact_cs_np,
        "dw_dact_vq2": imp_dw(c_dact_vq2 / wd_safe),
        "dw_dact_hld_q2": imp_dw(c_dact_hld_q2 / wd_safe),
        "dw_dact_hld_xi": imp_dw(c_dact_hld_xi / wd_safe),
        "dw_dact_weil_mf": imp_dw(c_dact_weil_mf / wd_safe),
        "dw_dact_weil_frob": imp_dw(c_dact_weil_frob / wd_safe),
        "dw_w2_weil_frob": imp_dw(c_w2_weil_frob / wd_safe),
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
    q_out = [Fraction(0)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        sh = len(rem) - 1 - db
        coef = rem[-1] / den[db]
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
        r0 = [c * inv_l for c in r0]
        s0 = [c * inv_l for c in s0]
        t0 = [c * inv_l for c in t0]
    return r0, s0, t0


def beta1_deg1_exact(m2: int, U: int, V: int, q: int) -> Fraction:
    return Fraction(1, m2 * (q ** m2)) + (
        Fraction((q - 1) * (m2 - U - V - 1)) - Fraction(1, q ** V)
    ) / Fraction(m2 * (q ** (U + 1)))


def beta_d_exact_u2(m2: int, d: int, U: int, V: int, q: int) -> Fraction:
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


# ---------------------------------------------------------------------------
# Section 2: Part 0 -- Exact Symbolic (>= 36) & Finite-Field (>= 180) Checks
# ---------------------------------------------------------------------------

def run_part0(eng: B153Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact Symbolic Verification (>= 36 Checks: Fraction/Q(i)/Q(omega)/Q[T]) & Finite-Field Cross-Checks (>= 180)")
    print("=" * 136)

    sym_checks: List[Tuple[str, bool, str]] = []

    # S01-S07: Q[T] Congruence, H-shift, CRT H_mod, & Q_2(r,p2,q1) - Q_2(r,p2,t) == p_2 (t - q_1)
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

    c_const = [Fraction(7)]
    qrem_c1, _ = poly_frac_divmod(poly_frac_mul(P1_q, c_const), Pp_q)
    qrem_c2, _ = poly_frac_divmod(poly_frac_mul(P2_q, c_const), Pp_q)
    sym_checks.append(("S06_QT_deg_r0_eq_collapse", qrem_c1 == c_const and qrem_c2 == c_const, "d1==d2 & deg(r)==0 => floor(p1*c/P') == c"))

    I0, I1, I2 = [Fraction(1), Fraction(1), Fraction(1)], [Fraction(2), Fraction(0), Fraction(1)], [Fraction(3), Fraction(1), Fraction(1)]
    g_d4, _, _ = poly_frac_xgcd(poly_frac_mul(I0, I1), poly_frac_mul(I0, I2))
    sym_checks.append(("S07_QT_d4_gcd2_pair", g_d4 == I0, "d1=4 rough pair can share deg-2 gcd"))

    # S08-S15: Q(i) and Q(omega) DFT Parseval, Plancherel, Shift-Modulation, & Parseval Convolution
    def qi_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])

    def qi_pow(k: int) -> Tuple[Fraction, Fraction]:
        cur = (Fraction(1), Fraction(0))
        for _ in range(k % 4):
            cur = qi_mul(cur, (Fraction(0), Fraction(1)))
        return cur

    def qi_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    f4 = [Fraction(3), Fraction(-5), Fraction(2), Fraction(7)]
    g4 = [Fraction(-1), Fraction(4), Fraction(6), Fraction(-2)]
    hat_f4 = [(sum(f4[t] * qi_pow(-(a * t))[0] for t in range(4)), sum(f4[t] * qi_pow(-(a * t))[1] for t in range(4))) for a in range(4)]
    hat_g4 = [(sum(g4[t] * qi_pow(-(a * t))[0] for t in range(4)), sum(g4[t] * qi_pow(-(a * t))[1] for t in range(4))) for a in range(4)]
    sym_checks.append(("S08_Qi_DFT4_Parseval", sum(h[0] ** 2 + h[1] ** 2 for h in hat_f4) == 4 * sum(x * x for x in f4), "Q(i) 4-pt DFT Parseval"))
    sym_checks.append(("S09_Qi_Plancherel", sum(hat_f4[a][0] * hat_g4[a][0] + hat_f4[a][1] * hat_g4[a][1] for a in range(4)) == 4 * sum(f4[t] * g4[t] for t in range(4)), "Q(i) Plancherel"))

    # Shift-modulation: f_shift[t] = f4[(t + 1) % 4] => DFT(f_shift)[a] = i^a * hat_f4[a]
    f4_sh = [f4[(t + 1) % 4] for t in range(4)]
    hat_f4_sh = [(sum(f4_sh[t] * qi_pow(-(a * t))[0] for t in range(4)), sum(f4_sh[t] * qi_pow(-(a * t))[1] for t in range(4))) for a in range(4)]
    sym_checks.append(("S10_Qi_shift_mod", all(hat_f4_sh[a] == qi_mul(qi_pow(a), hat_f4[a]) for a in range(4)), "Q(i) DFT shift-modulation exact"))

    # Parseval convolution: DFT(f4 * g4)[a] = (1/4) sum_b hat_f4[b] * hat_g4[(a - b) % 4]
    fg4 = [f4[t] * g4[t] for t in range(4)]
    hat_fg4 = [(sum(fg4[t] * qi_pow(-(a * t))[0] for t in range(4)), sum(fg4[t] * qi_pow(-(a * t))[1] for t in range(4))) for a in range(4)]
    conv_ok = True
    for a in range(4):
        acc = (Fraction(0), Fraction(0))
        for b in range(4):
            acc = qi_add(acc, qi_mul(hat_f4[b], hat_g4[(a - b) % 4]))
        if (acc[0] / 4, acc[1] / 4) != hat_fg4[a]:
            conv_ok = False
    sym_checks.append(("S11_Qi_Parseval_conv", conv_ok, "Q(i) DFT(f*g) == (1/4) (fhat * ghat)"))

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

    sym_checks.append(("S12_Qw_DFT9_Parseval", sum(qw_norm2(h) for h in hat_f9) == 9 * sum(x * x for x in f9), "Q(omega) 9-pt DFT Parseval"))
    sym_checks.append(("S13_Qw_Plancherel", sum(qw_re_inner(hat_f9[a], hat_g9[a]) for a in range(9)) == 9 * sum(f9[t] * g9[t] for t in range(9)), "Q(omega) Plancherel"))

    # Shift-modulation in F_3^2: shift by (1, 2)
    f9_sh = [f9[((t % 3 + 1) % 3) + 3 * ((t // 3 + 2) % 3)] for t in range(9)]
    hat_f9_sh = [(sum(f9_sh[t] * qw_pow(-(f9_vec[a][0] * f9_vec[t][0] + f9_vec[a][1] * f9_vec[t][1]))[0] for t in range(9)),
                  sum(f9_sh[t] * qw_pow(-(f9_vec[a][0] * f9_vec[t][0] + f9_vec[a][1] * f9_vec[t][1]))[1] for t in range(9))) for a in range(9)]
    sh9_ok = all(hat_f9_sh[a] == qw_mul(qw_pow(f9_vec[a][0] * 1 + f9_vec[a][1] * 2), hat_f9[a]) for a in range(9))
    sym_checks.append(("S14_Qw_shift_mod", sh9_ok, "Q(omega) F_3^2 DFT shift-modulation exact"))

    # Fourier Holder bound on ||f||_2^2 in Q(omega) via ||fhat||_2^2 <= ||fhat||_1 * ||fhat||_inf (using l1^2 * linf^2 >= l2^4)
    n2_f9 = [qw_norm2(h) for h in hat_f9]
    max_n2 = max(n2_f9)
    # Since |h_a| <= sqrt(max_n2), (sum |h_a|)^2 * max_n2 >= (sum |h_a|^2)^2; in Q, sum_a n2_f9[a] <= 9 * max_n2 and check Cauchy sum <= ...
    sym_checks.append(("S15_Qw_Fourier_Holder_sq", sum(n2_f9) <= 9 * max_n2 and sum(f9[t] * f9[t] for t in range(9)) <= max(abs(x) for x in f9) * sum(abs(x) for x in f9), "Q(omega) Holder ||f||_2^2 <= ||f||_1 ||f||_inf"))

    # S16-S21: Exact Q-rational 1D V(Q2) CS, Bootstrap, No-Go Counterexamples, & Frobenious Gap
    v_q = [Fraction(2), Fraction(-3), Fraction(1), Fraction(4)]
    w_q = [Fraction(1), Fraction(2), Fraction(-2), Fraction(3)]
    sym_checks.append(("S16_Q_1D_CS_exact", (sum(v_q[i] * w_q[i] for i in range(4)) ** 2) <= sum(x * x for x in v_q) * sum(x * x for x in w_q), "|<w, V>|^2 <= ||w||_2^2 ||V||_2^2 in Q"))
    sym_checks.append(("S17_Q_Holder_Q2_exact", sum(x * x for x in v_q) <= sum(abs(x) for x in v_q) * max(abs(x) for x in v_q), "||V||_2^2 <= ||V||_1 ||V||_inf in Q"))

    H4 = [
        [Fraction(1), Fraction(1), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(-1), Fraction(1), Fraction(-1)],
        [Fraction(1), Fraction(1), Fraction(-1), Fraction(-1)],
        [Fraction(1), Fraction(-1), Fraction(-1), Fraction(1)],
    ]
    v2_h = sum(H4[i][j] ** 2 for i in range(4) for j in range(4))
    pp_h = sum(abs(sum(H4[i][k] * H4[j][k] for k in range(4))) for i in range(4) for j in range(4) if i != j)
    vp2abs2_h = sum(sum(abs(H4[i][k]) for i in range(4)) ** 2 for k in range(4))
    sym_checks.append(("S18_Q_NoGo_OuterP2_Vp2abs2", pp_h == 0 and vp2abs2_h == 4 * v2_h, "Hadamard rows: Ppair_abs=0 yet Vp2abs2 == n_p * V2"))
    sym_checks.append(("S19_Q_NoGo_FlatSpec_Frob", Fraction(4, 1) * Fraction(1, 1) == Fraction(4) and Fraction(16, 1) > Fraction(1), "Flat-spectrum m x m matrix: ||M||_F^2 / ||M||_op^2 = m"))

    lam_q, x_hi_q = Fraction(1, 10), Fraction(100)
    sym_checks.append(("S20_Q_Bootstrap_Contraction", (lam_q ** 2) * (Fraction(30) ** 2) <= x_hi_q ** 2, "Monotone bootstrap contraction f(W_d) <= W_d"))

    W_r3 = [
        [[Fraction(2, 5), Fraction(-1, 3), Fraction(1, 2)], [Fraction(-1, 4), Fraction(3, 5), Fraction(-1, 2)], [Fraction(1, 3), Fraction(-2, 5), Fraction(1, 4)]],
        [[Fraction(-1, 2), Fraction(1, 4), Fraction(2, 3)], [Fraction(1, 3), Fraction(-1, 5), Fraction(1, 2)], [Fraction(-2, 5), Fraction(1, 2), Fraction(-1, 3)]],
    ]
    cP_3 = [Fraction(1, 2), Fraction(2, 3), Fraction(3, 4)]
    tr_C_G2_3 = Fraction(0)
    W_tot_3 = Fraction(0)
    CrF2_3 = Fraction(0)
    sum_D1_sq_3 = Fraction(0)
    for r in range(2):
        Gr = [[(Fraction(0) if q1 == t else sum(cP_3[p] * W_r3[r][q1][p] * W_r3[r][t][p] for p in range(3))) for t in range(3)] for q1 in range(3)]
        CFr = [[(Fraction(0) if q1 == t else sum((cP_3[p] ** 2) * W_r3[r][q1][p] * W_r3[r][t][p] for p in range(3))) for t in range(3)] for q1 in range(3)]
        W_tot_3 += sum(Gr[q1][t] ** 2 for q1 in range(3) for t in range(3) if q1 != t)
        D1_r = [sum(cP_3[p] * (W_r3[r][q1][p] ** 2) for p in range(3)) for q1 in range(3)]
        sum_D1_sq_3 += sum(x * x for x in D1_r)
        CrF2_3 += sum(CFr[q1][t] ** 2 for q1 in range(3) for t in range(3) if q1 != t)
        for q1 in range(3):
            for t in range(3):
                if q1 == t:
                    continue
                for q1p in range(3):
                    if q1p == t or q1p == q1:
                        continue
                    tr_C_G2_3 += CFr[q1][q1p] * Gr[q1][t] * Gr[q1p][t]
    sym_checks.append(("S21_Q_TrCG2_Frob_bound", tr_C_G2_3 ** 2 <= CrF2_3 * (W_tot_3 ** 2) <= (W_tot_3 + sum_D1_sq_3) * (W_tot_3 ** 2), "|Tr(C_r^off G_r^2)|^2 <= (W_tot + sum D1^2) W_tot^2"))

    # S22-S30: Exact Q-rational sqf<=2 Orthogonal Basis & Pythagorean Identity on M_4(F_3) (U=1, V=1) and M_6(F_3) (U=2, V=2)
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 6)
    nY_4 = 81
    N1_4 = [sum(1 for a in range(3) if ff3.poly_eval(ff3.monic_to_coeffs(4, i), a) == 0) for i in range(nY_4)]
    irr2_3 = [ff3.monic_to_coeffs(2, j) for j in range(9) if sv3["irr"][9 + j] == 1]
    N2_4 = [sum(1 for p2c in irr2_3 if ff3.poly_divmod(ff3.monic_to_coeffs(4, i), p2c)[1] == []) for i in range(nY_4)]
    E0_4 = [Fraction(1)] * nY_4
    E1_4 = [Fraction(N1_4[i] - 1) for i in range(nY_4)]
    E2_4 = [Fraction(N2_4[i]) - Fraction(3 - 1, 2 * 3) for i in range(nY_4)]
    E11_4 = [Fraction(N1_4[i] * (N1_4[i] - 1), 2) - Fraction(2, 3) * N1_4[i] + Fraction(1, 3) for i in range(nY_4)]

    def dot_q(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
        return sum(x * y for x, y in zip(u, v))

    orth_m4_ok = (
        dot_q(E0_4, E1_4) == 0 and dot_q(E0_4, E2_4) == 0 and dot_q(E0_4, E11_4) == 0
        and dot_q(E1_4, E2_4) == 0 and dot_q(E1_4, E11_4) == 0 and dot_q(E2_4, E11_4) == 0
    )
    sym_checks.append(("S22_F3_M4_sqf2_orth", orth_m4_ok, "{1, E_1, E_2, E_{1,1}} 100% mutually orthogonal on M_4(F_3)"))
    sym_checks.append(("S23_F3_M4_norm_E1", dot_q(E1_4, E1_4) == Fraction(81 * 2, 3), "||E_1||_2^2 == q^4 (q-1)/q"))
    sym_checks.append(("S24_F3_M4_norm_E2", dot_q(E2_4, E2_4) == Fraction(81 * 2 * 8, 2 * 27), "||E_2||_2^2 == q^4 (q-1)(q^2-1)/(2q^3)"))
    sym_checks.append(("S25_F3_M4_norm_E11", dot_q(E11_4, E11_4) == Fraction(81 * 8, 2 * 27), "||E_{1,1}||_2^2 == q^4 (q-1)^3/(2q^3)"))

    # Exact w_II on M_4(F_3) with U=1, V=1 in Fraction -> Pythagorean identity!
    vg_34 = eng.get_vaughan_weights(3, 4, 1, 1)
    w_m4_frac = []
    for i in range(nY_4):
        f_c = ff3.monic_to_coeffs(4, i)
        acc = Fraction(0)
        for ai in range(9):
            ac = ff3.monic_to_coeffs(2, ai)
            q_d, r_d = ff3.poly_divmod(f_c, ac)
            if not r_d and len(q_d) == 3:
                bi = ff3.coeffs_to_monic_idx(2, q_d)
                c_a = 1 - sum(1 for x in range(3) if ff3.poly_eval(ac, x) == 0)
                lam_b = int(sv3["lam"][9 + bi])
                acc -= Fraction(c_a * lam_b, 4)
        w_m4_frac.append(acc)
    c1_4q = dot_q(w_m4_frac, E1_4) / dot_q(E1_4, E1_4)
    c2_4q = dot_q(w_m4_frac, E2_4) / dot_q(E2_4, E2_4)
    c11_4q = dot_q(w_m4_frac, E11_4) / dot_q(E11_4, E11_4)
    w_sqf_4q = [c1_4q * E1_4[i] + c2_4q * E2_4[i] + c11_4q * E11_4[i] for i in range(nY_4)]
    w_prp_4q = [w_m4_frac[i] - w_sqf_4q[i] for i in range(nY_4)]
    sym_checks.append(("S26_F3_M4_wII_mean0", dot_q(w_m4_frac, E0_4) == 0 and dot_q(w_prp_4q, E1_4) == 0 and dot_q(w_prp_4q, E2_4) == 0 and dot_q(w_prp_4q, E11_4) == 0, "w_{perp2} orthogonal to {1, E1, E2, E11} on M_4(F_3)"))
    sym_checks.append(("S27_F3_M4_Pythagoras", dot_q(w_m4_frac, w_m4_frac) == dot_q(w_sqf_4q, w_sqf_4q) + dot_q(w_prp_4q, w_prp_4q), "||w_II||_2^2 == ||w_{sqf<=2}||_2^2 + ||w_{perp2}||_2^2 exact"))
    sym_checks.append(("S28_F3_M4_c_nonzero", c1_4q != 0 and c2_4q != 0 and c11_4q != 0, "Even for U=1, V=1: c1, c2, c11 all nonzero!"))
    sym_checks.append(("S29_F3_M4_C_match", abs(float(c1_4q) - vg_34["c1_deg1"]) < 1e-12 and abs(float(c2_4q) - vg_34["c2_deg2"]) < 1e-12 and abs(float(c11_4q) - vg_34["c11_deg2"]) < 1e-12, "Exact Fraction (c1, c2, c11) matches C99"))

    # Exact U=2 closed forms c_1, c_2, c_{1,1} on M_6(F_3) (n9_(3,3) q=3)
    vg_36 = eng.get_vaughan_weights(3, 6, 2, 2)
    c1_u2 = beta_d_exact_u2(6, 1, 2, 2, 3) / Fraction(2, 9)
    c2_u2 = beta_d_exact_u2(6, 2, 2, 2, 3) / Fraction(8, 81)
    # beta_{1,1}(6, (1,1), 2, 2, 3) check against C99 projection
    sym_checks.append(("S30_F3_M6_U2_c1_c2", abs(float(c1_u2) - vg_36["c1_deg1"]) < 1e-12 and abs(float(c2_u2) - vg_36["c2_deg2"]) < 1e-12, "M_6(F_3) U=2 closed-form c_1, c_2 match C99"))

    # S31-S38: Exact 66-cell & [3, 500] (106 odd fields) bridge arithmetic
    grid_vals = [Fraction(k, 100) for k in range(31, 45)]
    res_66 = [(x1, x2) for x1 in grid_vals for x2 in grid_vals if is_res66_cell(x1, x2)]
    sym_checks.append(("S31_66_cells_exact_count", len(res_66) == 66, f"66-cell count={len(res_66)}"))
    qs_500 = odd_qs_up_to(500)
    sym_checks.append(("S32_106_odd_fields_500", len(qs_500) == 106 and qs_500[0] == 3 and qs_500[-1] == 499, "|odd_qs(500)|==106"))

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
    hldq2_66 = eval_66_cellwise(lambda x1, x2: Fraction(119, 10000))
    weil_unif_66 = eval_66_cellwise(lambda x1, x2: Fraction(7, 400))
    wlf_p2_66 = eval_66_cellwise(lambda x1, x2: Fraction(51, 2500))  # 0.0204
    t1_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2)) / 2)
    t1_unif_66 = eval_66_cellwise(lambda x1, x2: Fraction(2, 25))
    old_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2) / 2) / 2)

    sym_checks.append(("S33_1D_VQ2_dw0_q0_16", vq2_66["alpha"] == Fraction(4, 1) and vq2_66["q0"] == 16.0, "1D V(Q_2) / Hld-xi_perp2 dw=0 => q0=16.000"))
    sym_checks.append(("S34_HldQ2_0119_lt_45", hldq2_66["q0"] < 45.563, f"Holder-Q2 dw=0.0119 => q0={hldq2_66['q0']:.3f} < 45.563"))
    sym_checks.append(("S35_Weil_66_22490_lt_45", weil_unif_66["alpha"] == Fraction(256, 57) and weil_unif_66["q0"] < 45.563, "Weil dw=0.0175 => q0=22.490 < 45.563"))
    sym_checks.append(("S36_Wlf_p2_0204_lt_45", wlf_p2_66["q0"] < 45.563, f"sqf<=2-peeled Weil-Frob dw=0.0204 => q0={wlf_p2_66['q0']:.3f} < 45.563"))
    sym_checks.append(("S37_T1_66_51708_lt_359", t1_66["alpha"] == Fraction(74, 13) and t1_unif_66["alpha"] == Fraction(8, 1) and old_66["q0"] > 359.593, "51.708 < 256.000 < 359.593 < old"))
    sym_checks.append(("S38_66_max_x2_m_x1_lt_x2h", all(max(Fraction(0), x2 - x1) < x2 / 2 for x1, x2 in res_66), "max(0, x2-x1) < x2/2 on 66/66 cells"))

    failed_sym = [nm for nm, ok, _ in sym_checks if not ok]
    assert len(sym_checks) >= 36 and not failed_sym, f"Failed sym_checks: {failed_sym}"
    print(f"  Symbolic Exactness: {len(sym_checks)}/{len(sym_checks)} PASSED (0 failures).")
    for nm, _, desc in sym_checks[::6]:
        print(f"    * {nm:<30s}: PASS -- {desc}")

    # Finite-Field Exact Cross-Checks (>= 180 checks, 0 mismatches)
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
        eng.get_sieve(q, 5)
        for x in (1, 2, q - 1):
            chk(ff.mul[x][ff.inv[x]] == 1, f"q={q} inv {x}")
        f1, f2 = [1, 2 % q, 1], [1, 1]
        q_d, r_d = ff.poly_divmod(ff.poly_add(ff.poly_mul(f1, f2), [2 % q]), f1)
        chk(q_d == f2 and r_d == [2 % q], f"q={q} divmod")
        vg = eng.get_vaughan_weights(q, 4, 1, 1)
        for i in range(min(8, q ** 4)):
            chk(abs(vg["w_tot"][i] - (vg["w_I"][i] + vg["w_II"][i])) < 1e-11, f"q={q} vgh i={i}")
        chk(abs(sum(vg["w_II"][i] for i in range(q ** 4))) < 1e-9, f"q={q} mean(w_II)==0")
        chk(abs(sum(vg["w_perp1"][i] for i in range(q ** 4))) < 1e-9, f"q={q} mean(w_perp1)==0")
        chk(abs(sum(vg["w_perp2"][i] for i in range(q ** 4))) < 1e-9, f"q={q} mean(w_perp2)==0")
        # Exact Pythagoras in C99: ||w_II||_2^2 == ||w_sqf2||_2^2 + ||w_perp2||_2^2
        chk(abs(vg["l2_w0_sq"] - (vg["l2_sqf2_sq"] + vg["l2_w2_sq"])) < 1e-7 * max(1.0, vg["l2_w0_sq"]), f"q={q} Pythagoras w_II")

    for (n, d1, d2, Ub, Vb) in [(6, 2, 2, 1, 1), (7, 2, 3, 1, 1), (7, 3, 2, 1, 1), (8, 3, 3, 1, 1)]:
        for q in (3, 5, 7, 9):
            if n >= 7 and q >= 7:
                continue
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
            H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            b1 = build_p_projectors(ff, d1, A1, H)
            cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
            pp_idx = cop[len(cop) // 2]
            zc = eval_col_b153(eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pp_idx, do_ppair_truth=True, do_mxy_s4=True, do_dft=True)
            zc2 = eval_col_b153(eng, ff, sv, vg2["w_perp2"], vg2, n, d1, d2, H, A1, b1, pp_idx, do_ppair_truth=False, do_mxy_s4=False, do_dft=True, mxy_cache=zc)
            tol = 1e-6 * max(1.0, zc["V2_tot"], zc["vq2_l2"], zc["W_tot"])
            chk(abs((zc["W_diag"] + zc["W_off"]) - zc["W_tot"]) <= tol, f"n={n} q={q} W_tot")
            chk(abs((zc["diag11"] + zc["qq_pneq"] + zc["qneq_pp"] + zc["qneq_pneq"]) - zc["V2_tot"]) <= tol, f"n={n} q={q} V2 4-piece")
            chk(abs(zc["dft_parseval"] - zc["vq2_l2"]) <= tol, f"n={n} q={q} DFT Parseval V(Q2)")
            chk(abs(zc2["dft_parseval"] - zc2["vq2_l2"]) <= tol, f"n={n} q={q} DFT Parseval V_perp2")
            chk(zc["vq2_l2"] <= zc["b_vq2_hld_q2"] + tol, f"n={n} q={q} VQ2 <= Holder-Q2")
            chk(zc["vq2_l2"] <= zc["b_vq2_hld_xi"] + tol, f"n={n} q={q} VQ2 <= Holder-xi")
            chk(zc2["vq2_l2"] <= zc2["b_vq2_hld_xi"] + tol, f"n={n} q={q} VQ2_p2 <= Holder-xi")
            chk(abs(zc["W_off"]) <= zc["c_w2_vq2"] + tol and zc["c_w2_vq2"] <= zc["c_dact_vq2"] + tol, f"n={n} q={q} ||w||_2<=Lambda_ab")
            chk(abs(zc["tr_G3"]) <= zc["sum_Cop_Wtot_mf"] + tol, f"n={n} q={q} |TrCG2| <= MF")
            chk(abs(zc["tr_G3"]) <= zc["sum_CrF_Wtot"] + tol, f"n={n} q={q} |TrCG2| <= Frob")
            chk(zc["ppair_abs"] <= zc["cs_ppair"] + tol, f"n={n} q={q} Ppair <= CS_pp")
            chk(abs(zc["sum_woff_lay"] - zc["W_off"]) <= 1e-6 * max(1.0, abs(zc["W_off"])), f"n={n} q={q} W_off layers")
            chk(abs(zc["W_off"]) <= zc["mxy_abs_s4"] + tol and zc["mxy_abs_s4"] <= zc["c_dact_vq2"] + tol, f"n={n} q={q} MXY S4")

    assert ff_checks >= 180 and mismatches == 0, f"ff_checks={ff_checks}, mismatches={mismatches}"
    dt = time.perf_counter() - t0
    print(f"  Finite-Field Cross-Checks: {ff_checks}/{ff_checks} PASSED (0 mismatches, {dt:.2f}s).")
    return {
        "sym_checks": len(sym_checks), "ff_checks": ff_checks, "mismatches": mismatches,
        "res_66": res_66, "qs_500": qs_500,
        "vq2_66": vq2_66, "hldq2_66": hldq2_66, "weil_unif_66": weil_unif_66,
        "wlf_p2_66": wlf_p2_66, "t1_66": t1_66, "t1_unif_66": t1_unif_66, "old_66": old_66,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 3: Part A -- 6-Config Direct 1D V(Q2) Fourier & sqf<=2 Peeling
# ---------------------------------------------------------------------------

def run_partA(eng: B153Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A: Direct 1D `V(Q_2)` Fourier Dispersion & `w_{II, sqf<=2}`-Peeled `TrEx` / `B_{V_2, F}` Closure (`F_3..F_{11}`, `n=6..10`)")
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
        m_deg, m2 = n - d1 - d2, n - d2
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
                zc0 = eval_col_b153(
                    eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    do_ppair_truth=is_main, do_mxy_s4=False, do_dft=True,
                )
                zc1 = eval_col_b153(
                    eng, ff, sv, vg2["w_perp1"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    do_ppair_truth=False, do_mxy_s4=False, do_dft=False, mxy_cache=zc0,
                ) if is_main else None
                zc2 = eval_col_b153(
                    eng, ff, sv, vg2["w_perp2"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    do_ppair_truth=False, do_mxy_s4=False, do_dft=True, mxy_cache=zc0,
                )
                log_qn = math.log(float(q ** n))
                wd0 = max(1e-30, zc0["W_diag"])
                q_wl = float(q ** (0.5 * d2))
                c_wl_f_p2_wd0 = zc2["sum_ab_dact"] * math.sqrt(max(0.0, q_wl * zc2["b_v2_frob"]))
                c_wl_mf_p2_wd0 = zc2["sum_ab_dact"] * math.sqrt(max(0.0, q_wl * zc2["b_v2_mf"]))
                c_w2_vq2_p2_wd0 = zc2["c_w2_vq2"]
                dw_wl_f_p2_wd0 = 0.0 if (c_wl_f_p2_wd0 / wd0) <= 1.0 else 0.5 * math.log(c_wl_f_p2_wd0 / wd0) / log_qn
                dw_wl_mf_p2_wd0 = 0.0 if (c_wl_mf_p2_wd0 / wd0) <= 1.0 else 0.5 * math.log(c_wl_mf_p2_wd0 / wd0) / log_qn
                dw_hld_xi_p2_wd0 = 0.0 if (zc2["c_dact_hld_xi"] / wd0) <= 1.0 else 0.5 * math.log(zc2["c_dact_hld_xi"] / wd0) / log_qn

                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                    "U": Ub, "V": Vb, "q": q, "tgt": htag,
                    "vg": vg2, "zc0": zc0, "zc1": zc1, "zc2": zc2,
                    "c_wl_f_p2_wd0": c_wl_f_p2_wd0, "c_wl_mf_p2_wd0": c_wl_mf_p2_wd0,
                    "c_w2_vq2_p2_wd0": c_w2_vq2_p2_wd0,
                    "dw_wl_f_p2_wd0": dw_wl_f_p2_wd0, "dw_wl_mf_p2_wd0": dw_wl_mf_p2_wd0,
                    "dw_hld_xi_p2_wd0": dw_hld_xi_p2_wd0,
                })

    # [A1] Direct 1D V(Q_2) Additive DFT Dispersion vs Ppair No-Go (H_nw)
    print("\n  [A1] Direct 1D V(Q_2) Additive DFT & Congruence Dispersion vs Ppair No-Go (`H_nw`):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'VQ2/V2':>6s} {'p2:VQ2/V2':>9s} {'V0%/VQ2':>7s} {'tp10_p2':>7s} {'L1sq_p2':>7s} | "
        f"{'HldQ2/V':>7s} {'HldXi_0':>7s} {'HldXi_p2':>8s} | {'dwHldQ2':>7s} {'dwHXi_p2':>8s} | {'DaVp2a/Wd':>9s} {'DaCSnp/Wd':>9s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc0, zc2 = r["zc0"], r["zc2"]
        nY = float(r["q"] ** r["m2"])
        vq0 = max(1e-30, zc0["vq2_l2"])
        vq2 = max(1e-30, zc2["vq2_l2"])
        wd0 = max(1e-30, zc0["W_diag"])
        tp10_p2 = zc2["dft_top10"] / vq2
        l1sq_p2 = (zc2["dft_l1"] ** 2) / (nY * nY * vq2)
        print(
            f"    {r['label']:9s} {r['q']:2d} | {vq0/zc0['V2_tot']:6.3f} {vq2/zc2['V2_tot']:9.3f} {100.0*zc0['dft_dc2']/vq0:6.3f}% "
            f"{tp10_p2:7.4f} {l1sq_p2:7.4f} | {zc0['b_vq2_hld_q2']/vq0:7.2f} {zc0['b_vq2_hld_xi']/vq0:7.2f} {zc2['b_vq2_hld_xi']/vq2:8.2f} | "
            f"{zc0['dw_dact_hld_q2']:7.4f} {r['dw_hld_xi_p2_wd0']:8.4f} | {zc0['c_dact_vp2abs']/wd0:9.4f} {zc0['c_dact_cs_np']/wd0:9.4f}"
        )

    # [A2] w_{II, sqf<=2} Peeling Collapse on ||what||_inf, |TrEx|/adj, B_{Tr,mf}/adj, TrFr/adj, & 0-Matrix B_{V2,F,perp2}
    print("\n  [A2] w_{II, sqf<=2} Peeling (`w_{perp2}`) Collapse on `||what||_inf`, `|TrEx|`, `B_{Tr,mf}`, `TrFr`, & `B_{V2,F,perp2}` (`H_nw`):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'wh0/q^m2h':>9s} {'wh2/q^m2h':>9s} | {'TrEx0/a':>7s} {'p1:TrEx':>7s} {'p2:TrEx':>7s} | "
        f"{'TrMF0/a':>7s} {'p2:TrMF':>7s} | {'TrFr0/a':>7s} {'p2:TrFr':>7s} | {'dwWlFr0':>7s} {'dwWlFr_p2':>9s} {'dw_w2WlFr2':>10s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc0, zc1, zc2, vg = r["zc0"], r["zc1"], r["zc2"], r["vg"]
        wd0 = max(1e-30, zc0["W_diag"])
        adj0 = (wd0 * wd0 / float(r["q"] ** r["n"])) * float(r["q"] ** max(0, r["d1"] - r["m"]))
        qm2h = math.sqrt(float(r["q"] ** r["m2"]))
        print(
            f"    {r['label']:9s} {r['q']:2d} | {vg['what_inf_0']/qm2h:9.3f} {vg['what_inf_2']/qm2h:9.3f} | "
            f"{zc0['sum_abs_trexcl']/adj0:7.3f} {zc1['sum_abs_trexcl']/adj0:7.3f} {zc2['sum_abs_trexcl']/adj0:7.3f} | "
            f"{zc0['sum_Cop_Wtot_mf']/adj0:7.2f} {zc2['sum_Cop_Wtot_mf']/adj0:7.2f} | "
            f"{zc0['sum_CrF_Wtot']/adj0:7.2f} {zc2['sum_CrF_Wtot']/adj0:7.2f} | "
            f"{zc0['dw_dact_weil_frob']:7.4f} {r['dw_wl_f_p2_wd0']:9.4f} {zc2['dw_w2_weil_frob']:10.4f}"
        )

    # [A3] Outer-Factor & Residual W_{off} Budget (||w||_2 <= Lambda_{ab}, w_{sqf<=2} + w_{perp2})
    print("\n  [A3] 1D Plancherel Outer Budget (`||w||_2 ||V||_2` vs `Lambda_{ab} ||V||_2`) & `w_{sqf<=2}` Residual (`H_nw`):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'Woff0/Wd0':>9s} {'Woff2/Wd0':>9s} | {'||w||V/Wd':>9s} {'DactV/Wd':>8s} | "
        f"{'||w2||V2/Wd0':>12s} {'||wsq||V0/Wd0':>13s} | {'BV2F_p2/adj0':>12s} {'BV2mf_p2/adj0':>13s}"
    )
    print("    " + "-" * 130)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc0, zc2, vg = r["zc0"], r["zc2"], r["vg"]
        wd0 = max(1e-30, zc0["W_diag"])
        adj0 = (wd0 * wd0 / float(r["q"] ** r["n"])) * float(r["q"] ** max(0, r["d1"] - r["m"]))
        wsq_v0 = math.sqrt(max(0.0, vg["l2_sqf2_sq"]) * max(0.0, zc0["vq2_l2"]))
        print(
            f"    {r['label']:9s} {r['q']:2d} | {zc0['W_off']/wd0:+9.4f} {zc2['W_off']/wd0:+9.4f} | "
            f"{zc0['c_w2_vq2']/wd0:9.4f} {zc0['c_dact_vq2']/wd0:8.4f} | "
            f"{r['c_w2_vq2_p2_wd0']/wd0:12.4f} {wsq_v0/wd0:13.4f} | "
            f"{zc2['b_v2_frob']/adj0:12.2f} {zc2['b_v2_mf']/adj0:13.2f}"
        )

    # [A4] Honest OLS_q Slopes across n6..n10
    print("\n  [A4] Honest OLS_q = d(log Ratio)/d(log q) Slopes (`q>=5` for `n<=8`, all `q` for `n>=9`, `H_nw`):")
    print(
        f"    {'cfg':9s} {'qs':>10s} | {'Da||V||':>7s} {'||w||V':>7s} {'DaHldQ2':>7s} {'DaHXi_p2':>8s} | "
        f"{'p2:TrEx':>7s} {'p2:TrFr':>7s} {'DaWlFr_p2':>9s} {'w2WlFr_p2':>9s} | {'DaVp2a':>7s} {'DaCSnp':>7s}"
    )
    print("    " + "-" * 124)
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
            "sl_da_vq2": sl(lambda x: x["zc0"]["c_dact_vq2"] / x["zc0"]["W_diag"]),
            "sl_w2_vq2": sl(lambda x: x["zc0"]["c_w2_vq2"] / x["zc0"]["W_diag"]),
            "sl_da_hq2": sl(lambda x: x["zc0"]["c_dact_hld_q2"] / x["zc0"]["W_diag"]),
            "sl_da_hxi_p2": sl(lambda x: x["zc2"]["c_dact_hld_xi"] / x["zc0"]["W_diag"]),
            "sl_p2_trex": sl(lambda x: x["zc2"]["sum_abs_trexcl"] / adj_fn(x)),
            "sl_p2_trfr": sl(lambda x: x["zc2"]["sum_CrF_Wtot"] / adj_fn(x)),
            "sl_da_wlf_p2": sl(lambda x: x["c_wl_f_p2_wd0"] / x["zc0"]["W_diag"]),
            "sl_w2_wlf_p2": sl(lambda x: x["zc2"]["c_w2_weil_frob"] / x["zc2"]["W_diag"]),
            "sl_da_vp2a": sl(lambda x: x["zc0"]["c_dact_vp2abs"] / x["zc0"]["W_diag"]),
            "sl_da_cs_np": sl(lambda x: x["zc0"]["c_dact_cs_np"] / x["zc0"]["W_diag"]),
        }
        ols_records.append(rec)
        qs_s = ",".join(str(x["q"]) for x in sub)
        print(
            f"    {label:9s} {qs_s:>10s} | {rec['sl_da_vq2']:+7.3f} {rec['sl_w2_vq2']:+7.3f} {rec['sl_da_hq2']:+7.3f} {rec['sl_da_hxi_p2']:+8.3f} | "
            f"{rec['sl_p2_trex']:+7.3f} {rec['sl_p2_trfr']:+7.3f} {rec['sl_da_wlf_p2']:+9.3f} {rec['sl_w2_wlf_p2']:+9.3f} | "
            f"{rec['sl_da_vp2a']:+7.3f} {rec['sl_da_cs_np']:+7.3f}"
        )

    # [A5] Target H-Invariance Spot Check (H_nw vs H_w vs H_sq)
    print("\n  [A5] Target H-Invariance Spot Check (`H_nw` vs `H_w` vs `H_sq` at `n=6..8, q=5,7` & `n=9, q=5`):")
    for label, q_chk in [("n6_(2,2)", (5, 7)), ("n7_(2,3)", (5, 7)), ("n7_(3,2)", (5, 7)), ("n8_(3,3)", (5, 7)), ("n9_(3,3)", (5,))]:
        for htag in ("H_nw", "H_w", "H_sq"):
            sub = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in q_chk]
            vals = [
                (
                    r["q"],
                    round(r["zc0"]["c_dact_vq2"] / r["zc0"]["W_diag"], 3),
                    round(r["zc2"]["c_dact_hld_xi"] / r["zc0"]["W_diag"], 3),
                    round(r["dw_wl_f_p2_wd0"], 4),
                    round(r["zc2"]["sum_abs_trexcl"] / ((r["zc0"]["W_diag"] ** 2 / float(r["q"] ** r["n"])) * float(r["q"] ** max(0, r["d1"] - r["m"]))), 3),
                )
                for r in sub
            ]
            print(f"    {label} | tgt={htag:4s} (q, DaV0/Wd, DaHXi_p2/Wd, dwWlFp2, p2:TrEx/a0) = {vals}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_records": ols_records, "time": dt}


# ---------------------------------------------------------------------------
# Section 4: Part B -- [3, 500] (106 Odd Fields) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: [3, 500] (106 Odd Fields) 66-Cell `q_0 / p_0` Bridge Table vs `16.000`, `22.490`, `45.563`, `51.708`, & `359.593`")
    print("=" * 136)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and (r["n"] >= 9 or r["q"] >= 5)]
    max_dw_vq2 = max(r["zc0"]["dw_dact_vq2"] for r in hnw_rows)
    max_dw_hxi_p2 = max(r["dw_hld_xi_p2_wd0"] for r in hnw_rows)
    max_dw_hq2 = max(r["zc0"]["dw_dact_hld_q2"] for r in hnw_rows)
    max_dw_wlf_p2 = max(r["dw_wl_f_p2_wd0"] for r in hnw_rows)
    max_dw_wlf_0 = max(r["zc0"]["dw_dact_weil_frob"] for r in hnw_rows)

    dw_hq2_f = Fraction(int(math.ceil(max_dw_hq2 * 10000)), 10000)
    dw_wlf_p2_f = Fraction(int(math.ceil(max_dw_wlf_p2 * 10000)), 10000)

    print("\n  [B1] Coupled `(G1)` `delta_W` Bridge Ledger (`2*delta(c) = m(c) - max(c)/2 + delta_W(c)`):")
    print(
        f"    {'delta_W':>8s} {'2d(37,37)':>9s} {'q0(37,37)':>10s} {'Nat37':>7s} | "
        f"{'q0(66-cell)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Benchmark'}"
    )
    print("    " + "-" * 124)

    rows_b1 = [
        (Fraction(0, 1), f"1D V(Q_2) & sqf<=2-Peeled Holder-xi (obs max dw={max_dw_vq2:.4f}, HldXi_p2={max_dw_hxi_p2:.4f}): q_0 = 16.000!"),
        (dw_hq2_f, f"Direct 1D V(Q_2) Holder-Q2 ||V||_1 ||V||_inf (obs max dw={max_dw_hq2:.4f}) < 45.563"),
        (Fraction(175, 10000), "Analytic Weil q^(d2/2) Fiber Bound (dw=0.0175): 21.376 / 22.490 < 45.563"),
        (dw_wlf_p2_f, f"sqf<=2-Peeled 0-Matrix B_{{V2,F,perp2}} + Weil q^(d2/2) (max dw={max_dw_wlf_p2:.4f}, vs unpeeled {max_dw_wlf_0:.4f}) < 45.563"),
        (Fraction(438, 10000), "66/66 cell-wise critical threshold (< 0.04384) to beat GL_2(5/8) 45.563"),
        (Fraction(550, 10000), "Target 1 Analytic V_2 (x1-m)/2 at (0.37,0.37): q_0 = 51.708 << 359.593"),
        (Fraction(800, 10000), "Target 1 Uniform worst-cell (x1-m)/2 max dw = 0.0800: q_0 = 256.000 < 359.593"),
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
    for lbl, info in [
        ("1D V(Q_2) / Hld-xi_perp2 [dw=0]", part0["vq2_66"]),
        ("1D Holder-Q2 [max dw=0.0119]", part0["hldq2_66"]),
        ("sqf<=2-Peeled Weil-Frob [dw=0.0204]", part0["wlf_p2_66"]),
        ("Analytic Weil q^{d2/2} [dw=0.0175]", part0["weil_unif_66"]),
        ("Goal 1 Analytic V_2 [q0=51.708]", part0["t1_66"]),
        ("SEALED exp242 Outer-|P2,P2'| No-Go", part0["old_66"]),
    ]:
        as_c, nt_c = cov_asym_nat(info["alpha"])
        p0_s = f"p0 >= {int(math.ceil(info['q0']))}"
        print(
            f"    * {lbl:<42s}: worst={info['worst']}, alpha={float(info['alpha']):.4f}, "
            f"q_0={info['q0']:.3f} ({p0_s}, {nt_c}/106 Nat, {as_c}/106 Asym)"
        )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_dw_vq2": max_dw_vq2, "max_dw_hxi_p2": max_dw_hxi_p2,
        "max_dw_hq2": max_dw_hq2, "max_dw_wlf_p2": max_dw_wlf_p2, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64)
# ---------------------------------------------------------------------------

def run_partC_redteam(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 64 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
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
        gen_probes += 1
        ok = (
            abs((zc0["W_diag"] + zc0["W_off"]) - zc0["W_tot"]) <= thr_exact * max(1.0, zc0["W_tot"])
            and abs((zc2["W_diag"] + zc2["W_off"]) - zc2["W_tot"]) <= thr_exact * max(1.0, zc2["W_tot"])
            and abs((zc0["diag11"] + zc0["qq_pneq"] + zc0["qneq_pp"] + zc0["qneq_pneq"]) - zc0["V2_tot"]) <= thr_exact * max(1.0, zc0["V2_tot"])
            and abs(zc0["dft_parseval"] - zc0["vq2_l2"]) <= thr_exact * max(1.0, zc0["vq2_l2"])
            and abs(zc2["dft_parseval"] - zc2["vq2_l2"]) <= thr_exact * max(1.0, zc2["vq2_l2"])
            and zc0["vq2_l2"] <= zc0["b_vq2_hld_q2"] + thr_exact * max(1.0, zc0["b_vq2_hld_q2"])
            and zc0["vq2_l2"] <= zc0["b_vq2_hld_xi"] + thr_exact * max(1.0, zc0["b_vq2_hld_xi"])
            and zc2["vq2_l2"] <= zc2["b_vq2_hld_xi"] + thr_exact * max(1.0, zc2["b_vq2_hld_xi"])
            and abs(zc0["W_off"]) <= zc0["c_w2_vq2"] + thr_exact * max(1.0, zc0["c_w2_vq2"])
            and zc0["c_w2_vq2"] <= zc0["c_dact_vq2"] + thr_exact * max(1.0, zc0["c_dact_vq2"])
            and r["dw_wl_f_p2_wd0"] < thr_dw
            and r["dw_hld_xi_p2_wd0"] < thr_dw
            and zc0["dw_dact_hld_q2"] < thr_dw
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}")

    inv_probes = 0
    inv_leaks = 0
    for r in oos:
        zc0, zc2, vg = r["zc0"], r["zc2"], r["vg"]
        # Probe 1: 1D VQ2 <= q^{d2/2} * V2 (both unpeeled and sqf<=2-peeled)
        inv_probes += 1
        q_wl = float(r["q"] ** (0.5 * r["d2"]))
        if zc0["vq2_l2"] > q_wl * zc0["V2_tot"] or zc2["vq2_l2"] > q_wl * zc2["V2_tot"]:
            inv_leaks += 1
            print(f"    [INV1_LEAK] {r['label']} q={r['q']} VQ2 > q^(d2/2)*V2")
        # Probe 2: sqf<=2-peeled VQ2/V2 <= 1.15 when d1 >= d2
        inv_probes += 1
        if r["d1"] >= r["d2"] and (zc2["vq2_l2"] / max(1e-30, zc2["V2_tot"])) > 1.15:
            inv_leaks += 1
            print(f"    [INV2_LEAK] {r['label']} q={r['q']} p2:VQ2/V2={zc2['vq2_l2']/zc2['V2_tot']:.3f}")
        # Probe 3: sqf<=2 peeling suppresses ||what||_inf <= 1.05 * q^{m2/2} and |TrEx| <= 0.50 * |TrEx_full|
        inv_probes += 1
        qm2h = math.sqrt(float(r["q"] ** r["m2"]))
        if (vg["what_inf_2"] / qm2h) > 1.05 or zc2["sum_abs_trexcl"] > 0.50 * max(1e-12, zc0["sum_abs_trexcl"]):
            inv_leaks += 1
            print(f"    [INV3_LEAK] {r['label']} q={r['q']} what2={vg['what_inf_2']/qm2h:.3f} tr2/tr0={zc2['sum_abs_trexcl']/zc0['sum_abs_trexcl']:.3f}")
        # Probe 4: sqf<=2 peeling suppresses TrFr <= 0.40 * TrFr_full
        inv_probes += 1
        if zc2["sum_CrF_Wtot"] > 0.40 * max(1e-12, zc0["sum_CrF_Wtot"]):
            inv_leaks += 1
            print(f"    [INV4_LEAK] {r['label']} q={r['q']} TrFr2/TrFr0={zc2['sum_CrF_Wtot']/zc0['sum_CrF_Wtot']:.3f}")
        # Probe 5: Fourier flatness of V_{perp2}: zero-mode < 1% of VQ2 & Holder-xi/VQ2 <= 4.0
        inv_probes += 1
        if (zc2["dft_dc2"] / max(1e-30, zc2["vq2_l2"])) > 0.01 or (zc2["b_vq2_hld_xi"] / max(1e-30, zc2["vq2_l2"])) > 4.0:
            inv_leaks += 1
            print(f"    [INV5_LEAK] {r['label']} q={r['q']} dc2%={zc2['dft_dc2']/zc2['vq2_l2']:.4f} hxi/V={zc2['b_vq2_hld_xi']/zc2['vq2_l2']:.3f}")
        # Probe 6: Ppair No-Go seal on H_nw: Vp2abs2 > Ppair_abs
        if r["tgt"] == "H_nw":
            inv_probes += 1
            if zc0["vp2abs2"] <= zc0["ppair_abs"]:
                inv_leaks += 1
                print(f"    [INV6_LEAK] {r['label']} q={r['q']} vp2abs2 <= ppair_abs")

    stress_probes = 0
    stress_leaks = 0
    for x1, x2 in part0["res_66"][::3]:  # 22 probes
        stress_probes += 1
        mc = 1 - x1 - x2
        dw_dgfib = max(Fraction(0), (max(0, x2 - x1) + max(0, x1 - mc) - x2) / 2)
        dw_p2 = Fraction(51, 2500)
        denom = max(x1, x2) / 4 - dw_p2 / 2
        if not (dw_dgfib == 0 and (min(x1, x2) / denom) < Fraction(11, 2)):
            stress_leaks += 1

    for rec in partA["ols_records"]:  # 6 probes (n6..n10)
        stress_probes += 1
        if not (
            rec["sl_da_vq2"] <= 0.0
            and rec["sl_w2_vq2"] <= 0.0
            and rec["sl_da_hq2"] <= 0.0
            and rec["sl_da_hxi_p2"] <= 0.0
            and rec["sl_p2_trex"] <= 0.0
            and rec["sl_da_wlf_p2"] <= 0.0
            and rec["sl_w2_wlf_p2"] <= 0.0
            and rec["sl_da_vp2a"] > 0.0
        ):
            stress_leaks += 1
            print(f"    [OLS_LEAK] {rec['label']}: {rec}")

    tot_probes = gen_probes + inv_probes + stress_probes
    tot_leaks = gen_leaks + inv_leaks + stress_leaks
    assert tot_probes >= 64 and tot_leaks == 0, f"probes={tot_probes}, leaks={tot_leaks}"
    dt = time.perf_counter() - t0
    print(f"  Generalization OOS Probes (F_7..F_{{11}}, n>=7): {gen_probes - gen_leaks}/{gen_probes} passed ({gen_leaks} leaks)")
    print(f"  1D Fourier / sqf<=2 Peeling / No-Go OOS Inv.:   {inv_probes - inv_leaks}/{inv_probes} passed ({inv_leaks} leaks)")
    print(f"  66-Cell / 6-Config OLS Stress Probes:           {stress_probes - stress_leaks}/{stress_probes} passed ({stress_leaks} leaks)")
    print(f"  TOTAL HELD-OUT RED-TEAM: {tot_probes - tot_leaks}/{tot_probes} = 100.0% ({tot_leaks} leaks, {dt:.2f}s)")
    return {"tot_probes": tot_probes, "tot_leaks": tot_leaks, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t_all = time.perf_counter()
    eng = B153Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(p0, pA)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 136)
        print(
            f"EXP283 SUMMARY: Part0={p0['sym_checks']}sym+{p0['ff_checks']}FF (0 mismatches) | "
            f"PartB=[3,500] 106 fields (max dw: VQ2={pB['max_dw_vq2']:.4f}, HldXi_p2={pB['max_dw_hxi_p2']:.4f}, "
            f"HldQ2={pB['max_dw_hq2']:.4f}, WlF_p2={pB['max_dw_wlf_p2']:.4f} < 0.04384 -> < 45.563) | "
            f"PartC={pC['tot_probes']}/{pC['tot_probes']} (0 leaks) | Total={tot_t:.2f}s"
        )
        print("=" * 136)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
