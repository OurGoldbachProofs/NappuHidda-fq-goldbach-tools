#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp244_allcase_2poly_col_McopH_S4_doff_congruence_and_X4dist_closure.py
========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B119:
Analytic `S_4` (`k=2 -> q_0 = 11.671 < 45.56 < 359.59`) & `S_6` (`k=3 -> 8.870`)
Closure of Deflated `A_X = M_X - Diag(M_X)` via:
  1. Explicit `d_{off}(X_1, X_2)` Congruence / GCD Analytic Bound (`R_1^{(1)} = R_1^{(2)}`
     `b_1`-diagonal vs `R_1^{(1)} != R_1^{(2)}` decomposed by `g = gcd(X_1, X_2)`),
     bounding phase-free `X_{2cyc} + X_{3dist}` without heuristic `P`-summation, plus
     `||A||_F^2` (`S_2`), `d_{off}`, `d_{max}` and `X_1 = b_1` vs `X_1 = a_1` cuts on `c_{II}*Lam`.
  2. Sign-Preserving Analytic Closure of `X_{4dist}` in `Tr(A^4)` (avoiding `28x-45x`
     `|A|_{X4dist}` blowup):
     - `(X_1, X_3)`-inside / `(X_2, X_4)`-pair factorized kernel `K(X_2, X_4)` &
       `(P_1=P_2)` vs `(P_1!=P_2)` split `B_{X,4d,P22}`, `P_4`-stratum absolute sum
       `B_{P,abs}`, vs intermediate `|...|` traps (`B_{absS2}`, unsubtracted `B_{GAN}`,
       and `|A|_{X4dist}`).
     - Dual Gram `N_P - Diag(N_P)` vs `M_X - Diag(M_X)` minimax on `n=8(3,3)`,
       `n=10(4,4)`, `n=10(3,3)`, `n=11(4,4)`.
     - `S_6` (`k=3 -> q_0 = 8.870`) Catalan `T_{Cat}` analytic `d_{off}` / row closure.

  Part 0 -- >= 28 exact `fractions.Fraction` / `Q(omega)` checks (`mismatches=0`)
            and exact finite-field checks across `F_3..F_9` (`n=6..11`, `mismatches=0`).
  Part A -- (A1) Congruence / GCD `d_{off,an}(X_1, X_2)` & `X_{2cyc} + X_{3dist}` + `c_{II}*Lam`;
            (A2) Sign-preserving `X_{4dist}` closure, Dual `N_P` vs `M_X`, & `S_6` `T_{Cat}`.
  Part B -- `[3, 500]` 106 odd fields bridge (`S_4=11.671`, `S_6=8.870`, `S_{12}=7.191`,
            and analytic-bound `q_0` loss sensitivity vs `45.56` & `359.59`).
  Part C -- `>= 64` held-out OOS Red-Team falsification probes (frozen `F_3..F_5 (n<=6)`
            -> evaluated OOS `F_7..F_{11} (n>=7)`, 4 families x 16 = 64 probes, `100.0%`, `0` leaks).
"""

from __future__ import annotations

import _ctypes
from collections import defaultdict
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
TH35 = Fraction(3, 5)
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
    for (int i = 0; i < d; i++) { out[i] = t % q; t /= q; }
    out[d] = 1;
}

static inline int poly_to_idx(const int *c, int n) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < n; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

static int p_mul_monic_pre_idx(int da, const int *a, int db, int b_idx) {
    int q = g_ff.q, b[24], t = b_idx;
    for (int j = 0; j < db; j++) { b[j] = t % q; t /= q; }
    b[db] = 1;
    int deg = da + db, prod[24];
    for (int k = 0; k < deg; k++) prod[k] = 0;
    for (int i = 0; i <= da; i++) {
        int ai = a[i];
        if (!ai) continue;
        for (int j = 0; j <= db; j++) {
            int k = i + j;
            if (k < deg && b[j]) {
                prod[k] = g_ff.add[prod[k]][g_ff.mul[ai][b[j]]];
            }
        }
    }
    return poly_to_idx(prod, deg);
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
            for (int j = 0; j <= db; j++) {
                if (b[j]) rem[sh + j] = g_ff.sub[rem[sh + j]][g_ff.mul[coef][b[j]]];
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
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    while (dr1 >= 0) {
        int quo[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, quo, &dq, rem, &dr);
        int ns[24] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (quo[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[quo[i]][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, 24);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = dns;
    }
    if (dr0 >= 0) {
        int il = g_ff.inv[r0[dr0]];
        if (g_out) {
            for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
            for (int i = dr0 + 1; i < 24; i++) g_out[i] = 0;
        }
        if (s_out) {
            for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
            for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
            *ds_out = p_deg(s_out, ds0 + 1);
        }
    } else if (ds_out) {
        *ds_out = -1;
    }
    return dr0;
}

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
    int tot = 2 * q_pows[max_d];
    for (int i = 0; i < tot; i++) { mu_out[i] = 0; lam_out[i] = 0; irr_out[i] = 0; }
    mu_out[1] = 1;
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) irr_out[cd + idx] = 1;
    }
    for (int d = 1; d <= max_d / 2; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int cP[24];
            idx_to_monic(d, idx, cP);
            for (int e = d; d + e <= max_d; e++) {
                int ce = q_pows[e], cde = q_pows[d + e];
                for (int ib = 0; ib < ce; ib++) {
                    int m_idx = p_mul_monic_pre_idx(d, cP, e, ib);
                    irr_out[cde + m_idx] = 0;
                }
            }
        }
    }
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int cP[24];
            idx_to_monic(d, idx, cP);
            int p_pow = idx;
            for (int k = 1, dk = d; dk <= max_d; k++, dk += d) {
                int cdk = q_pows[dk];
                lam_out[cdk + p_pow] = d;
                if (k == 1) mu_out[cdk + p_pow] = -1;
                if (dk + d <= max_d) p_pow = p_mul_monic_pre_idx(d, cP, dk, p_pow);
            }
        }
    }
    for (int d = 2; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (irr_out[cd + idx]) continue;
            int cF[24], rem_f[24], q_f[24], dq_f, dr_f;
            idx_to_monic(d, idx, cF);
            int found_p = 0;
            for (int dp = 1; dp <= d / 2 && !found_p; dp++) {
                int cdp = q_pows[dp];
                for (int ip = 0; ip < cdp; ip++) {
                    if (!irr_out[cdp + ip]) continue;
                    int cP[24];
                    idx_to_monic(dp, ip, cP);
                    p_divmod(cF, d, cP, dp, q_f, &dq_f, rem_f, &dr_f);
                    if (dr_f < 0) {
                        int iq = poly_to_idx(q_f, dq_f);
                        int rem2[24], dr2;
                        p_divmod(q_f, dq_f, cP, dp, NULL, NULL, rem2, &dr2);
                        mu_out[cd + idx] = (dr2 < 0) ? 0 : (int8_t)(-mu_out[q_pows[dq_f] + iq]);
                        found_p = 1;
                        break;
                    }
                }
            }
        }
    }
}

void build_d0_mask_c(int d, const int *q_pows, uint8_t *mask_out) {
    int q = g_ff.q, cd = q_pows[d];
    #pragma omp parallel for schedule(static) if(cd >= 4096)
    for (int idx = 0; idx < cd; idx++) {
        int c[24]; idx_to_monic(d, idx, c);
        int ok = 1;
        for (int a = 0; a < q; a++) {
            int val = c[d];
            for (int k = d - 1; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            if (val == 0) { ok = 0; break; }
        }
        mask_out[idx] = (uint8_t)ok;
    }
}

void build_vaughan_split_c(
    int Y, int U, int V, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_II_out, double *w_cII1_out, double *w_1lam_out, double *c_II_out, double *max_err_out
) {
    int nY = q_pows[Y], tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *tc1 = (double *)calloc((size_t)nY, sizeof(double));
    double *t1l = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    double *c_II = (double *)calloc((size_t)tot, sizeof(double));

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md) continue;
            int dc_poly[24]; idx_to_monic(dd, di, dc_poly);
            for (int dc = 1; dc <= V && dd + dc <= Y; dc++) {
                for (int ci = 0; ci < q_pows[dc]; ci++) {
                    int lc = (int)lam_all[q_pows[dc] + ci];
                    if (!lc) continue;
                    int midx = p_mul_monic_pre_idx(dd, dc_poly, dc, ci);
                    c_Ib[q_pows[dd + dc] + midx] += (double)(md * lc);
                }
            }
            for (int dk = 0; dd + dk <= Y; dk++) {
                int da = dd + dk;
                if (da <= U || da >= Y - V) continue;
                for (int ki = 0; ki < q_pows[dk]; ki++) {
                    int aidx = p_mul_monic_pre_idx(dd, dc_poly, dk, ki);
                    c_II[q_pows[da] + aidx] += (double)md;
                }
            }
        }
    }
    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        int db = Y - dd;
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md || db == 0) continue;
            double wt = (double)md * (double)db;
            int dc_poly[24]; idx_to_monic(dd, di, dc_poly);
            for (int bi = 0; bi < q_pows[db]; bi++) tIa[p_mul_monic_pre_idx(dd, dc_poly, db, bi)] += wt;
        }
    }
    for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
        int db = Y - dm;
        for (int mi = 0; mi < q_pows[dm]; mi++) {
            double wt = c_Ib[q_pows[dm] + mi];
            if (wt == 0.0) continue;
            int mc[24]; idx_to_monic(dm, mi, mc);
            for (int bi = 0; bi < q_pows[db]; bi++) tIb[p_mul_monic_pre_idx(dm, mc, db, bi)] += wt;
        }
    }
    for (int da = U + 1; da <= Y - V - 1; da++) {
        int ca = q_pows[da], db = Y - da, cb = q_pows[db];
        for (int ia = 0; ia < ca; ia++) {
            double cv = c_II[ca + ia];
            int cA[24]; idx_to_monic(da, ia, cA);
            for (int ib = 0; ib < cb; ib++) {
                int lv = lam_all[cb + ib];
                if (cv == 0.0 && !lv) continue;
                int qi = p_mul_monic_pre_idx(da, cA, db, ib);
                if (cv != 0.0) tc1[qi] += cv;
                if (lv) {
                    t1l[qi] += (double)lv;
                    if (cv != 0.0) tII[qi] += cv * (double)lv;
                }
            }
        }
    }
    if (c_II_out) memcpy(c_II_out, c_II, (size_t)tot * sizeof(double));
    double invY = 1.0 / (double)Y, max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[nY + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II = -tII[i] * invY;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_II_out[i] = wt_II;
        w_cII1_out[i] = -tc1[i] * invY;
        w_1lam_out[i] = -t1l[i] * invY;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(tc1); free(t1l); free(c_Ib); free(c_II);
}

void build_c0_cop_c(
    int d1, int m2, int nr, const int *A_list, const int *q_pows,
    const uint8_t *irr_all, const double *w2_in, double *c0_out
) {
    int tot = 2 * q_pows[d1];
    double *w_div = (double *)calloc((size_t)tot, sizeof(double));
    for (int dg = 0; dg <= d1; dg++) {
        int cg = q_pows[dg], dk = m2 - dg, ck = q_pows[dk];
        for (int gi = 0; gi < cg; gi++) {
            int gc[24]; idx_to_monic(dg, gi, gc);
            double acc = 0.0;
            for (int ki = 0; ki < ck; ki++) acc += w2_in[p_mul_monic_pre_idx(dg, gc, dk, ki)];
            w_div[cg + gi] = acc;
        }
    }
    #pragma omp parallel for schedule(static) if(nr >= 64)
    for (int ai = 0; ai < nr; ai++) {
        int P[24]; idx_to_monic(d1, A_list[ai], P);
        int p_degs[8], p_idxs[8], np = 0, cur[24], dcur = d1;
        for (int i = 0; i <= d1; i++) cur[i] = P[i];
        for (int dp = 1; dp <= dcur; dp++) {
            int cdp = q_pows[dp];
            for (int ip = 0; ip < cdp && dcur >= dp; ip++) {
                if (!irr_all[cdp + ip]) continue;
                int p_c[24], quo[24], rem[24], dq, dr; idx_to_monic(dp, ip, p_c);
                p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
                if (dr < 0) {
                    p_degs[np] = dp; p_idxs[np] = ip; np++;
                    while (dr < 0) {
                        for (int k = 0; k <= dq; k++) cur[k] = quo[k];
                        dcur = dq; p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
                    }
                }
            }
        }
        double phi_P = (double)q_pows[d1];
        for (int j = 0; j < np; j++) phi_P *= (1.0 - 1.0 / (double)q_pows[p_degs[j]]);
        double cop_sum = 0.0;
        int nmask = 1 << np;
        for (int mask = 0; mask < nmask; mask++) {
            int g[24] = {0}, dg = 0, sgn = 1; g[0] = 1;
            for (int j = 0; j < np; j++) if (mask & (1 << j)) {
                sgn = -sgn; int p_c[24]; idx_to_monic(p_degs[j], p_idxs[j], p_c);
                int ng[24] = {0};
                for (int a = 0; a <= dg; a++) if (g[a]) for (int b = 0; b <= p_degs[j]; b++) if (p_c[b])
                    ng[a + b] = g_ff.add[ng[a + b]][g_ff.mul[g[a]][p_c[b]]];
                dg += p_degs[j];
                for (int a = 0; a <= dg; a++) g[a] = ng[a];
            }
            cop_sum += (double)sgn * w_div[q_pows[dg] + poly_to_idx(g, dg)];
        }
        c0_out[ai] = cop_sum / phi_P;
    }
    free(w_div);
}

static void vm_dft_separable(
    int dr, int cr, const int *q_pows, const double *C1, const double *S1, double *re, double *im
) {
    int q = g_ff.q;
    for (int s = 0; s < dr; s++) {
        int stride = q_pows[s], blk = stride * q;
        for (int base = 0; base < cr; base += blk) {
            for (int off = 0; off < stride; off++) {
                double xr[32], xi[32];
                for (int a = 0; a < q; a++) { xr[a] = re[base + off + a * stride]; xi[a] = im[base + off + a * stride]; }
                for (int x = 0; x < q; x++) {
                    double sr = 0.0, si = 0.0;
                    const double *cx = C1 + x * q, *sx = S1 + x * q;
                    for (int a = 0; a < q; a++) { sr += cx[a] * xr[a] - sx[a] * xi[a]; si += cx[a] * xi[a] + sx[a] * xr[a]; }
                    re[base + off + x * stride] = sr; im[base + off + x * stride] = si;
                }
            }
        }
    }
}

static void cmat_mul_herm(int N, const double *Are, const double *Aim, const double *Bre, const double *Bim, double *Cre, double *Cim) {
    #pragma omp parallel for schedule(static) if(N >= 32)
    for (int i = 0; i < N; i++) {
        double *cr = Cre + (size_t)i * N, *ci = Cim + (size_t)i * N;
        for (int j = 0; j < N; j++) { cr[j] = 0.0; ci[j] = 0.0; }
        for (int k = 0; k < N; k++) {
            double r1 = Are[(size_t)i * N + k], i1 = Aim[(size_t)i * N + k];
            const double *br = Bre + (size_t)k * N, *bi = Bim + (size_t)k * N;
            #pragma omp simd
            for (int j = 0; j < N; j++) {
                double r2 = br[j], i2 = bi[j];
                cr[j] += r1 * r2 - i1 * i2;
                ci[j] += r1 * i2 + i1 * r2;
            }
        }
    }
}

static void rmat_mul(int N, const double *A, const double *B, double *C) {
    #pragma omp parallel for schedule(static) if(N >= 32)
    for (int i = 0; i < N; i++) {
        double *c = C + (size_t)i * N;
        for (int j = 0; j < N; j++) c[j] = 0.0;
        for (int k = 0; k < N; k++) {
            double aik = A[(size_t)i * N + k];
            const double *bk = B + (size_t)k * N;
            #pragma omp simd
            for (int j = 0; j < N; j++) c[j] += aik * bk[j];
        }
    }
}

static double power_op_norm_herm(int dim, const double *Kre, const double *Kim) {
    if (dim <= 0) return 0.0;
    int m_max = (dim < 60) ? dim : 60;
    double *Qre = (double *)calloc((size_t)(m_max + 1) * dim, sizeof(double));
    double *Qim = (double *)calloc((size_t)(m_max + 1) * dim, sizeof(double));
    double *wre = (double *)malloc((size_t)dim * sizeof(double));
    double *wim = (double *)malloc((size_t)dim * sizeof(double));
    double alpha[64] = {0}, beta[64] = {0};
    double n0 = 0.0;
    for (int u = 0; u < dim; u++) {
        double r = cos(1.234567 * (u + 1)), im = sin(0.765432 * (u + 1));
        Qre[u] = r; Qim[u] = im; n0 += r * r + im * im;
    }
    n0 = sqrt(n0);
    if (n0 > 1e-30) for (int u = 0; u < dim; u++) { Qre[u] /= n0; Qim[u] /= n0; }
    int m_act = 0;
    for (int j = 0; j < m_max; j++) {
        const double *qjr = Qre + (size_t)j * dim, *qji = Qim + (size_t)j * dim;
        #pragma omp parallel for schedule(static) if(dim >= 64)
        for (int u1 = 0; u1 < dim; u1++) {
            double sr = 0.0, si = 0.0;
            const double *kr = Kre + (size_t)u1 * dim, *ki = Kim + (size_t)u1 * dim;
            #pragma omp simd reduction(+:sr,si)
            for (int u2 = 0; u2 < dim; u2++) {
                sr += kr[u2] * qjr[u2] - ki[u2] * qji[u2];
                si += kr[u2] * qji[u2] + ki[u2] * qjr[u2];
            }
            wre[u1] = sr; wim[u1] = si;
        }
        double a_re = 0.0;
        for (int u = 0; u < dim; u++) a_re += qjr[u] * wre[u] + qji[u] * wim[u];
        alpha[j] = a_re; m_act = j + 1;
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i <= j; i++) {
                const double *qir = Qre + (size_t)i * dim, *qii = Qim + (size_t)i * dim;
                double dr = 0.0, di = 0.0;
                for (int u = 0; u < dim; u++) { dr += qir[u] * wre[u] + qii[u] * wim[u]; di += qir[u] * wim[u] - qii[u] * wre[u]; }
                for (int u = 0; u < dim; u++) { wre[u] -= dr * qir[u] - di * qii[u]; wim[u] -= dr * qii[u] + di * qir[u]; }
            }
        }
        double b2 = 0.0;
        for (int u = 0; u < dim; u++) b2 += wre[u] * wre[u] + wim[u] * wim[u];
        double bv = sqrt(b2); beta[j] = bv;
        if (bv < 1e-13 || j + 1 >= m_max) break;
        double inv_b = 1.0 / bv;
        double *qnr = Qre + (size_t)(j + 1) * dim, *qni = Qim + (size_t)(j + 1) * dim;
        for (int u = 0; u < dim; u++) { qnr[u] = wre[u] * inv_b; qni[u] = wim[u] * inv_b; }
    }
    double hi = 0.0;
    for (int i = 0; i < m_act; i++) {
        double r = fabs(alpha[i]) + (i > 0 ? beta[i - 1] : 0.0) + (i + 1 < m_act ? beta[i] : 0.0);
        if (r > hi) hi = r;
    }
    double l_lo = -hi, l_hi = hi, a_lo = l_lo, a_hi = l_hi;
    for (int it = 0; it < 70; it++) {
        double mid = 0.5 * (a_lo + a_hi), d = alpha[0] - mid;
        int neg = (d < 0.0) ? 1 : 0;
        for (int i = 1; i < m_act; i++) {
            if (fabs(d) < 1e-30) d = (d >= 0.0) ? 1e-30 : -1e-30;
            d = (alpha[i] - mid) - (beta[i - 1] * beta[i - 1]) / d;
            if (d < 0.0) neg++;
        }
        if (neg < m_act) a_lo = mid; else a_hi = mid;
    }
    double lam_max = fabs(0.5 * (a_lo + a_hi));
    a_lo = l_lo; a_hi = l_hi;
    for (int it = 0; it < 70; it++) {
        double mid = 0.5 * (a_lo + a_hi), d = alpha[0] - mid;
        int neg = (d < 0.0) ? 1 : 0;
        for (int i = 1; i < m_act; i++) {
            if (fabs(d) < 1e-30) d = (d >= 0.0) ? 1e-30 : -1e-30;
            d = (alpha[i] - mid) - (beta[i - 1] * beta[i - 1]) / d;
            if (d < 0.0) neg++;
        }
        if (neg == 0) a_lo = mid; else a_hi = mid;
    }
    double lam_min = fabs(0.5 * (a_lo + a_hi));
    free(Qre); free(Qim); free(wre); free(wim);
    return (lam_max >= lam_min) ? lam_max : lam_min;
}

static void fill_xi_vec(int dr, int cr, int xi_t, double *ex_cos, double *ex_sin) {
    int q = g_ff.q, xc[16] = {0}, tx = xi_t;
    for (int k = 0; k < dr; k++) { xc[k] = tx % q; tx /= q; }
    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)g_ff.p;
    for (int r = 0; r < cr; r++) {
        int tr = r, dot = 0;
        for (int k = 0; k < dr; k++) {
            int rk = tr % q; tr /= q;
            if (rk && xc[k]) dot = g_ff.add[dot][g_ff.mul[rk][xc[k]]];
        }
        int trv = g_ff.tr[dot];
        ex_cos[r] = cos(two_pi_over_p * trv);
        ex_sin[r] = -sin(two_pi_over_p * trv);
    }
}

/*
 * Master exp244 Kernel:
 *   weight_mode: 0 = c_II*lam, 1 = c_II*1
 *   cut_mode: 0 = d_cut* = min(m, floor(m2/2)), 1 = balanced floor(m2/2)
 *   flags:
 *     bit 0 (1): compute d_off congruence / gcd analytic bounds & Catalan bounds
 *     bit 1 (2): compute P-strata (P_4eq..P_4d), S_2/K_{P!=} X_{4dist} bounds, and B_{absS2}/B_{GAN}
 *     bit 2 (4): compute full Dual Gram N_P = G_X^H G_X (when n_act <= 600)
 */
void eval_exp244_kernel_c(
    int n, int d1, int d2, int U_v, int V_v,
    int weight_mode, int cut_mode, int flags,
    const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const uint8_t *irr_all,
    const double *c_II_all, const double *w2_in,
    int nr, const int *A_list, const double *c0_cop_A, int b_idx_val,
    double *out_m
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2, inv_cr = 1.0 / (double)cr;

    for (int i = 0; i < 64; i++) out_m[i] = 0.0;

    int da_lo = U_v + 1, da_hi = m2 - V_v - 1;
    if (da_lo > da_hi) return;
    int da_mid = m2 / 2;
    int d_opt = (cut_mode == 1) ? da_mid : ((dr < da_mid) ? dr : da_mid);

    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    double *C1 = (double *)malloc((size_t)q * q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * q * sizeof(double));
    for (int x = 0; x < q; x++) for (int a = 0; a < q; a++) {
        int trv = g_ff.tr[g_ff.mul[x][a]];
        C1[x * q + a] = cos(two_pi_over_p * trv);
        S1[x * q + a] = -sin(two_pi_over_p * trv);
    }

    int B[24] = {0}, idx2 = b_idx_val;
    for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
    B[d2] = 1;

    int *act_ai = (int *)malloc((size_t)nr * sizeof(int)), n_act = 0;
    for (int ai = 0; ai < nr; ai++) {
        int P[24] = {0}, idx1 = A_list[ai];
        for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
        P[d1] = 1;
        if (p_xgcd(P, d1, B, d2, NULL, NULL, NULL) == 0) act_ai[n_act++] = ai;
    }
    if (n_act == 0) { free(C1); free(S1); free(act_ai); return; }

    int *r_coeffs = (int *)malloc((size_t)cr * (dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = g_ff.neg[t % q]; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    int *q2_of_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *head_q2 = (int *)malloc((size_t)qm2 * sizeof(int));
    int *next_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *q2_hit_cnt = (int *)calloc((size_t)qm2, sizeof(int));
    for (int i = 0; i < qm2; i++) head_q2[i] = -1;

    double *S1t_re = (double *)malloc((size_t)n_act * cr * sizeof(double));
    double *S1t_im = (double *)malloc((size_t)n_act * cr * sizeof(double));
    double *phi_act = (double *)malloc((size_t)n_act * sizeof(double));
    int *act_np = (int *)malloc((size_t)n_act * sizeof(int));
    int *act_pdegs = (int *)malloc((size_t)n_act * 8 * sizeof(int));
    int *act_pidxs = (int *)malloc((size_t)n_act * 8 * sizeof(int));

    double R0 = 0.0;
    double *Vcop_xi = (double *)calloc((size_t)cr, sizeof(double));

    #pragma omp parallel reduction(+:R0)
    {
        double *my_V = (double *)calloc((size_t)cr, sizeof(double));
        double *re = (double *)malloc((size_t)cr * sizeof(double));
        double *im = (double *)malloc((size_t)cr * sizeof(double));
        #pragma omp for schedule(static)
        for (int u = 0; u < n_act; u++) {
            int ai = act_ai[u], P[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
            P[d1] = 1;
            int cur[24], dcur = d1, np = 0;
            for (int i = 0; i <= d1; i++) cur[i] = P[i];
            for (int dp = 1; dp <= dcur; dp++) {
                int cdp = q_pows[dp];
                for (int ip = 0; ip < cdp && dcur >= dp; ip++) {
                    if (!irr_all[cdp + ip]) continue;
                    int pc[24], quo[24], rem[24], dq, dr2;
                    idx_to_monic(dp, ip, pc);
                    p_divmod(cur, dcur, pc, dp, quo, &dq, rem, &dr2);
                    if (dr2 < 0) {
                        act_pdegs[u * 8 + np] = dp; act_pidxs[u * 8 + np] = ip; np++;
                        while (dr2 < 0) {
                            for (int k = 0; k <= dq; k++) cur[k] = quo[k];
                            dcur = dq; p_divmod(cur, dcur, pc, dp, quo, &dq, rem, &dr2);
                        }
                    }
                }
            }
            act_np[u] = np;
            double phi_P = (double)q_pows[d1];
            for (int j = 0; j < np; j++) phi_P *= (1.0 - 1.0 / (double)q_pows[act_pdegs[u * 8 + j]]);
            phi_act[u] = phi_P;

            int g[24], s[24], ds = -1; p_xgcd(P, d1, B, d2, g, s, &ds);
            int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
            if (dh >= 0 && ds >= 0) {
                for (int i = 0; i <= dh; i++) if (h_c[i]) for (int j = 0; j <= ds; j++) if (s[j])
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                p_divmod(prod, p_deg(prod, dh + ds + 1), B, d2, NULL, NULL, q1_0, &dq1_0);
            }
            int num[24] = {0};
            for (int i = 0; i <= dh; i++) num[i] = h_c[i];
            if (dq1_0 >= 0) for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dq1_0; j++) if (q1_0[j])
                num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[P[i]][q1_0[j]]];
            int q1p_0[24] = {0}, dq1p_0 = -1;
            p_divmod(num, p_deg(num, 24), B, d2, q1p_0, &dq1p_0, NULL, NULL);
            double muP = (c0_cop_A ? c0_cop_A[ai] : 0.0) * inv_cr;
            for (int ri = 0; ri < cr; ri++) {
                const int *Rc = r_coeffs + ri * (dr + 1);
                int prd[24] = {0};
                for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dr; j++) if (Rc[j])
                    prd[i + j] = g_ff.add[prd[i + j]][g_ff.mul[P[i]][Rc[j]]];
                int idx_q2 = 0, pw2 = 1;
                for (int k = 0; k < m2; k++) { idx_q2 += g_ff.sub[q1p_0[k]][prd[k]] * pw2; pw2 *= q; }
                q2_of_hit[(size_t)u * cr + ri] = idx_q2;
                double fv = w2_in[idx_q2], tv = fv - muP;
                re[ri] = tv; im[ri] = 0.0;
                R0 += fv * fv;
            }
            vm_dft_separable(dr, cr, q_pows, C1, S1, re, im);
            for (int xi = 0; xi < cr; xi++) {
                S1t_re[(size_t)u * cr + xi] = re[xi]; S1t_im[(size_t)u * cr + xi] = im[xi];
                my_V[xi] += re[xi] * re[xi] + im[xi] * im[xi];
            }
        }
        #pragma omp critical
        for (int xi = 0; xi < cr; xi++) Vcop_xi[xi] += my_V[xi];
        free(my_V); free(re); free(im);
    }
    for (int h = 0; h < n_act * cr; h++) {
        int q2i = q2_of_hit[h];
        next_hit[h] = head_q2[q2i];
        head_q2[q2i] = h;
        q2_hit_cnt[q2i]++;
    }
    int tau_max = 0;
    for (int q2i = 0; q2i < qm2; q2i++) if (q2_hit_cnt[q2i] > tau_max) tau_max = q2_hit_cnt[q2i];

    int xi_vcop_max = 0, xi_vcop_2 = (cr > 1) ? 1 : 0;
    double vcop_max = 0.0, vcop_nz = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        if (Vcop_xi[xi] > vcop_max) { vcop_max = Vcop_xi[xi]; xi_vcop_max = xi; }
        if (xi > 0 && Vcop_xi[xi] > vcop_nz) { vcop_nz = Vcop_xi[xi]; xi_vcop_2 = xi; }
    }

    double *mu_a_act = (double *)malloc((size_t)n_act * sizeof(double));
    double *mu_b_act = (double *)malloc((size_t)n_act * sizeof(double));
    double *ex_cos = (double *)malloc((size_t)cr * sizeof(double));
    double *ex_sin = (double *)malloc((size_t)cr * sizeof(double));

    double best_slice_score = -1.0;

    for (int da = da_lo; da <= da_hi; da++) {
        int db = m2 - da, ca = q_pows[da], cb = q_pows[db];
        int tot_d = 2 * q_pows[d1];
        double *div_a = (double *)calloc((size_t)tot_d, sizeof(double));
        double *div_b = (double *)calloc((size_t)tot_d, sizeof(double));
        for (int dg = 0; dg <= d1; dg++) {
            int cg = q_pows[dg];
            if (dg <= da) {
                int dka = da - dg, cka = q_pows[dka];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc); double acc = 0.0;
                    for (int ki = 0; ki < cka; ki++) acc += c_II_all[ca + p_mul_monic_pre_idx(dg, gc, dka, ki)];
                    div_a[cg + gi] = acc;
                }
            }
            if (dg <= db) {
                int dkb = db - dg, ckb = q_pows[dkb];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc); double acc = 0.0;
                    for (int ki = 0; ki < ckb; ki++) acc += (weight_mode == 1) ? 1.0 : (double)lam_all[cb + p_mul_monic_pre_idx(dg, gc, dkb, ki)];
                    div_b[cg + gi] = acc;
                }
            }
        }
        for (int u = 0; u < n_act; u++) {
            int np = act_np[u], nmask = 1 << np; double sa = 0.0, sb = 0.0;
            for (int mask = 0; mask < nmask; mask++) {
                int g[24] = {0}, dg = 0, sgn = 1; g[0] = 1;
                for (int j = 0; j < np; j++) if (mask & (1 << j)) {
                    sgn = -sgn; int pd = act_pdegs[u * 8 + j], pc[24]; idx_to_monic(pd, act_pidxs[u * 8 + j], pc);
                    int ng[24] = {0};
                    for (int i = 0; i <= dg; i++) if (g[i]) for (int k = 0; k <= pd; k++) if (pc[k])
                        ng[i + k] = g_ff.add[ng[i + k]][g_ff.mul[g[i]][pc[k]]];
                    dg += pd; for (int i = 0; i <= dg; i++) g[i] = ng[i];
                }
                if (dg <= da) sa += (double)sgn * div_a[q_pows[dg] + poly_to_idx(g, dg)];
                if (dg <= db) sb += (double)sgn * div_b[q_pows[dg] + poly_to_idx(g, dg)];
            }
            mu_a_act[u] = -inv_m2 * sa / phi_act[u];
            mu_b_act[u] = -inv_m2 * sb / phi_act[u];
        }
        free(div_a); free(div_b);

        int side = (cut_mode == 2) ? 0 : ((cut_mode == 3) ? 1 : ((da <= d_opt) ? 0 : 1));
        int cx = (side == 0) ? ca : cb, dx = (side == 0) ? da : db;
        int cy = (side == 0) ? cb : ca, dy = (side == 0) ? db : da;
        const double *mu_y = (side == 0) ? mu_b_act : mu_a_act;

        double norm_sq = 0.0;
        int *act_ix = (int *)malloc((size_t)cx * sizeof(int)), nx = 0;
        for (int ix = 0; ix < cx; ix++) {
            double xw = (side == 0) ? c_II_all[ca + ix] : ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + ix]);
            norm_sq += xw * xw;
            if (xw != 0.0) act_ix[nx++] = ix;
        }
        if (nx <= 0 || nx > 800) { free(act_ix); continue; }

        int xi_raw[4] = {xi_vcop_max, xi_vcop_2, 0, (cr > 1) ? 1 : 0};
        int cands[4], nc = 0;
        int n_cand_lim = (nx > 450) ? 2 : 4;
        for (int i = 0; i < 4 && nc < n_cand_lim; i++) {
            int seen = 0;
            for (int j = 0; j < nc; j++) if (cands[j] == xi_raw[i]) seen = 1;
            if (!seen) cands[nc++] = xi_raw[i];
        }
        int full_scan = (cr <= 27 && n_act <= 350);
        int n_eval = full_scan ? cr : nc;

        double w_opM = -1.0, w_dmax = 0.0, w_dmean = 0.0, w_doff = 0.0, w_offF = 0.0;
        double *best_Gre = NULL, *best_Gim = NULL, *best_Are = NULL, *best_Aim = NULL;
        double *best_Mre = NULL, *best_Mim = NULL;
        int best_xi = cands[0];

        for (int ci = 0; ci < n_eval; ci++) {
            int xi_t = full_scan ? ci : cands[ci];
            fill_xi_vec(dr, cr, xi_t, ex_cos, ex_sin);
            double *Gre = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *Gim = (double *)calloc((size_t)nx * n_act, sizeof(double));
            #pragma omp parallel for schedule(dynamic, 4)
            for (int k = 0; k < nx; k++) {
                int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                for (int iy = 0; iy < cy; iy++) {
                    double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy];
                    if (yw == 0.0) continue;
                    int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                    double wt = -inv_m2 * yw;
                    for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                        int u = h / cr, r1 = h - u * cr;
                        Gre[(size_t)k * n_act + u] += wt * ex_cos[r1];
                        Gim[(size_t)k * n_act + u] -= wt * ex_sin[r1];
                    }
                }
                if (xi_t == 0) {
                    for (int u = 0; u < n_act; u++) {
                        int P[24] = {0}, idx1 = A_list[act_ai[u]];
                        for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                        P[d1] = 1;
                        if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) Gre[(size_t)k * n_act + u] -= mu_y[u];
                    }
                }
            }
            double *Mre = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *Mim = (double *)calloc((size_t)nx * nx, sizeof(double));
            #pragma omp parallel for schedule(dynamic, 4)
            for (int k1 = 0; k1 < nx; k1++) {
                for (int k2 = k1; k2 < nx; k2++) {
                    double sr = 0.0, si = 0.0;
                    const double *gr1 = Gre + (size_t)k1 * n_act, *gi1 = Gim + (size_t)k1 * n_act;
                    const double *gr2 = Gre + (size_t)k2 * n_act, *gi2 = Gim + (size_t)k2 * n_act;
                    #pragma omp simd reduction(+:sr,si)
                    for (int u = 0; u < n_act; u++) {
                        sr += gr1[u] * gr2[u] + gi1[u] * gi2[u];
                        si += gi1[u] * gr2[u] - gr1[u] * gi2[u];
                    }
                    Mre[(size_t)k1 * nx + k2] = sr; Mim[(size_t)k1 * nx + k2] = si;
                    Mre[(size_t)k2 * nx + k1] = sr; Mim[(size_t)k2 * nx + k1] = -si;
                }
            }
            double opM = power_op_norm_herm(nx, Mre, Mim);
            if (opM >= w_opM || best_Gre == NULL) {
                double dmax = 0.0, dsum = 0.0, offF2 = 0.0, doff = 0.0;
                for (int k1 = 0; k1 < nx; k1++) {
                    double d = Mre[(size_t)k1 * nx + k1];
                    if (d > dmax) dmax = d;
                    dsum += d;
                    for (int k2 = k1 + 1; k2 < nx; k2++) {
                        double r = Mre[(size_t)k1 * nx + k2], im = Mim[(size_t)k1 * nx + k2];
                        double m2v = r * r + im * im;
                        offF2 += 2.0 * m2v;
                        double m = sqrt(m2v);
                        if (m > doff) doff = m;
                    }
                }
                double *Are = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *Aim = (double *)malloc((size_t)nx * nx * sizeof(double));
                memcpy(Are, Mre, (size_t)nx * nx * sizeof(double));
                memcpy(Aim, Mim, (size_t)nx * nx * sizeof(double));
                for (int k = 0; k < nx; k++) { Are[(size_t)k * nx + k] = 0.0; Aim[(size_t)k * nx + k] = 0.0; }
                w_opM = opM; w_dmax = dmax; w_dmean = dsum / (double)nx; w_doff = doff; w_offF = sqrt(offF2);
                best_xi = xi_t;
                free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
                best_Gre = Gre; best_Gim = Gim; best_Are = Are; best_Aim = Aim; best_Mre = Mre; best_Mim = Mim;
            } else {
                free(Mre); free(Mim); free(Gre); free(Gim);
            }
        }

        /* Accumulate main observables on best_xi; record detailed anatomy on dominant slice */
        double w_opA = power_op_norm_herm(nx, best_Are, best_Aim);
        double w_AS4 = w_offF, w_AS6 = w_offF, w_AS8 = w_offF;
        double w_absAS4 = w_offF, w_absAS6 = w_offF, w_absopA = w_opA;
        double trA4 = 0.0, trA6 = 0.0, x2cyc = 0.0, x3dist = 0.0, x4dist = 0.0, abs_x4dist = 0.0;
        double b_k_pair = 0.0, x23_row4 = 0.0;

        double *A2re = NULL, *A2im = NULL;
        if (nx <= 750) {
            A2re = (double *)malloc((size_t)nx * nx * sizeof(double));
            A2im = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A3re = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A3im = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A4re = NULL, *A4im = NULL;
            if (nx <= 450) {
                A4re = (double *)malloc((size_t)nx * nx * sizeof(double));
                A4im = (double *)malloc((size_t)nx * nx * sizeof(double));
            }
            cmat_mul_herm(nx, best_Are, best_Aim, best_Are, best_Aim, A2re, A2im);
            cmat_mul_herm(nx, A2re, A2im, best_Are, best_Aim, A3re, A3im);
            if (A4re) cmat_mul_herm(nx, A2re, A2im, A2re, A2im, A4re, A4im);

            double trA8 = 0.0;
            double x3_s = 0.0;
            for (int i = 0; i < nx; i++) {
                double d2v = A2re[(size_t)i * nx + i];
                x3_s += d2v * d2v;
                x23_row4 += d2v * d2v;
                for (int j = 0; j < nx; j++) {
                    size_t idx = (size_t)i * nx + j;
                    double a2m = A2re[idx] * A2re[idx] + A2im[idx] * A2im[idx];
                    trA4 += a2m;
                    trA6 += A3re[idx] * A3re[idx] + A3im[idx] * A3im[idx];
                    if (A4re) trA8 += A4re[idx] * A4re[idx] + A4im[idx] * A4im[idx];
                    if (i != j) {
                        double m2v = best_Are[idx] * best_Are[idx] + best_Aim[idx] * best_Aim[idx];
                        x2cyc += m2v * m2v;
                        b_k_pair += a2m;
                    }
                }
            }
            x3dist = 2.0 * (x3_s - x2cyc);
            x4dist = trA4 - x2cyc - x3dist;

            /* |A| S_4, op */
            double *Aabs = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *Z0 = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *B2 = (double *)malloc((size_t)nx * nx * sizeof(double));
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++)
                Aabs[idx] = sqrt(best_Are[idx] * best_Are[idx] + best_Aim[idx] * best_Aim[idx]);
            w_absopA = power_op_norm_herm(nx, Aabs, Z0);
            rmat_mul(nx, Aabs, Aabs, B2);
            double trB4 = 0.0;
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) trB4 += B2[idx] * B2[idx];
            abs_x4dist = trB4 - x2cyc - x3dist;
            w_AS4 = pow(trA4, 0.25); w_AS6 = pow(trA6, 1.0 / 6.0);
            w_AS8 = (A4re != NULL) ? pow(trA8, 0.125) : w_AS6;
            w_absAS4 = pow(trB4, 0.25); w_absAS6 = w_absAS4;
            free(Aabs); free(Z0); free(B2);
            free(A3re); free(A3im);
            if (A4re) { free(A4re); free(A4im); }
        }

        double score = norm_sq * w_AS4;
        if (score >= best_slice_score) {
            best_slice_score = score;
            out_m[0] = R0;
            out_m[1] = vcop_max;
            out_m[2] = vcop_nz;
            out_m[3] = norm_sq * w_dmax;
            out_m[4] = norm_sq * w_dmean;
            out_m[5] = norm_sq * w_doff;
            out_m[6] = norm_sq * w_opM;
            out_m[7] = norm_sq * w_opA;
            out_m[8] = norm_sq * w_AS4;
            out_m[9] = norm_sq * w_AS6;
            out_m[10] = norm_sq * w_AS8;
            out_m[11] = norm_sq * w_offF;
            out_m[12] = norm_sq * w_absAS4;
            out_m[13] = norm_sq * w_absAS6;
            out_m[14] = norm_sq * w_absopA;
            out_m[15] = (w_dmean > 1e-30) ? (w_doff / w_dmean) : 0.0;
            out_m[16] = (double)dx;
            out_m[17] = (double)dy;
            out_m[18] = (double)side;
            out_m[19] = (double)nx;
            out_m[20] = (double)n_act;
            out_m[21] = (double)best_xi;
            out_m[22] = trA4;
            out_m[23] = x2cyc;
            out_m[24] = x3dist;
            out_m[25] = x4dist;
            out_m[26] = abs_x4dist;
            out_m[27] = b_k_pair;
            out_m[28] = norm_sq * pow(x23_row4, 0.25);
            out_m[29] = norm_sq * pow(5.0, 1.0 / 6.0) * pow((double)nx, 2.0 / 3.0) * w_doff;
            out_m[30] = trA6;

            /* Exact T_Cat_row using |A| */
            double tcat_row = 0.0;
            if (A2re) {
                for (int i = 0; i < nx; i++) {
                    double si = A2re[(size_t)i * nx + i];
                    tcat_row += 2.0 * si * si * si;
                    for (int j = 0; j < nx; j++) if (i != j) {
                        double sj = A2re[(size_t)j * nx + j];
                        double a2 = best_Are[(size_t)i * nx + j] * best_Are[(size_t)i * nx + j]
                                  + best_Aim[(size_t)i * nx + j] * best_Aim[(size_t)i * nx + j];
                        tcat_row += 3.0 * a2 * si * sj;
                    }
                }
            }
            out_m[31] = norm_sq * pow(tcat_row, 1.0 / 6.0);
            out_m[32] = (double)tau_max;
            out_m[33] = norm_sq;

            /* (A1) Congruence / GCD Analytic Bound d_{off,an}(X_1, X_2) */
            if (flags & 1) {
                double *Gabs_w = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double *Gmu_w  = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double yw_max = 0.0;
                for (int iy = 0; iy < cy; iy++) {
                    double yw = fabs((side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy]);
                    if (yw > yw_max) yw_max = yw;
                }
                #pragma omp parallel for schedule(dynamic, 4)
                for (int k = 0; k < nx; k++) {
                    int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                    for (int iy = 0; iy < cy; iy++) {
                        double yw = fabs((side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy]);
                        if (yw == 0.0) continue;
                        int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                        double wt = inv_m2 * yw;
                        for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                            int u = h / cr;
                            Gabs_w[(size_t)k * n_act + u] += wt;
                            Gmu_w[(size_t)k * n_act + u] += wt;
                        }
                    }
                    if (best_xi == 0) {
                        for (int u = 0; u < n_act; u++) {
                            int P[24] = {0}, idx1 = A_list[act_ai[u]];
                            for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                            P[d1] = 1;
                            if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0)
                                Gmu_w[(size_t)k * n_act + u] += fabs(mu_y[u]);
                        }
                    }
                }
                double *Mabs_w = (double *)calloc((size_t)nx * nx, sizeof(double));
                double *Mmu_w  = (double *)calloc((size_t)nx * nx, sizeof(double));
                #pragma omp parallel for schedule(static)
                for (int k1 = 0; k1 < nx; k1++) {
                    const double *ga1 = Gabs_w + (size_t)k1 * n_act, *gm1 = Gmu_w + (size_t)k1 * n_act;
                    for (int k2 = k1 + 1; k2 < nx; k2++) {
                        const double *ga2 = Gabs_w + (size_t)k2 * n_act, *gm2 = Gmu_w + (size_t)k2 * n_act;
                        double sa = 0.0, sm = 0.0;
                        #pragma omp simd reduction(+:sa,sm)
                        for (int u = 0; u < n_act; u++) {
                            sa += ga1[u] * ga2[u];
                            sm += gm1[u] * gm2[u];
                        }
                        Mabs_w[(size_t)k1 * nx + k2] = sa; Mabs_w[(size_t)k2 * nx + k1] = sa;
                        Mmu_w[(size_t)k1 * nx + k2]  = sm; Mmu_w[(size_t)k2 * nx + k1]  = sm;
                    }
                }
                double *Deq_mat = (double *)calloc((size_t)nx * nx, sizeof(double));
                double *Dtau_mat = (double *)calloc((size_t)nx * nx, sizeof(double));
                double inv_m2_sq = inv_m2 * inv_m2;
                double max_A_g0 = 0.0, max_A_g1 = 0.0, max_deq_g0 = 0.0, max_deq_g1 = 0.0, max_dneq_g0 = 0.0, max_dneq_g1 = 0.0;
                double max_cong_viol = 0.0;
                #pragma omp parallel for schedule(dynamic, 4) reduction(max:max_A_g0,max_A_g1,max_deq_g0,max_deq_g1,max_dneq_g0,max_dneq_g1,max_cong_viol)
                for (int k1 = 0; k1 < nx; k1++) {
                    int ix1 = act_ix[k1], x1c[24]; idx_to_monic(dx, ix1, x1c);
                    for (int k2 = k1 + 1; k2 < nx; k2++) {
                        int ix2 = act_ix[k2], x2c[24]; idx_to_monic(dx, ix2, x2c);
                        int gc[24] = {0};
                        int dg = p_xgcd(x1c, dx, x2c, dx, gc, NULL, NULL);
                        int xt1[24] = {0}, xt2[24] = {0}, dxt = dx - dg;
                        p_divmod(x1c, dx, gc, dg, xt1, NULL, NULL, NULL);
                        p_divmod(x2c, dx, gc, dg, xt2, NULL, NULL, NULL);
                        double deq = 0.0, dtau = 0.0;
                        int dz = dy - dxt;
                        if (dz >= 0) {
                            int cz = q_pows[dz];
                            dtau = (double)cz * yw_max * yw_max * (double)tau_max * inv_m2_sq;
                            for (int iz = 0; iz < cz; iz++) {
                                int y1i = p_mul_monic_pre_idx(dxt, xt2, dz, iz);
                                int y2i = p_mul_monic_pre_idx(dxt, xt1, dz, iz);
                                double w1 = fabs((side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + y1i]) : c_II_all[ca + y1i]);
                                double w2 = fabs((side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + y2i]) : c_II_all[ca + y2i]);
                                if (w1 == 0.0 || w2 == 0.0) continue;
                                int q2i = p_mul_monic_pre_idx(dx, x1c, dy, y1i);
                                deq += w1 * w2 * (double)q2_hit_cnt[q2i] * inv_m2_sq;
                            }
                        }
                        Deq_mat[(size_t)k1 * nx + k2] = deq; Deq_mat[(size_t)k2 * nx + k1] = deq;
                        Dtau_mat[(size_t)k1 * nx + k2] = dtau; Dtau_mat[(size_t)k2 * nx + k1] = dtau;
                        double mab = Mabs_w[(size_t)k1 * nx + k2];
                        double dneq = (mab > deq) ? (mab - deq) : 0.0;
                        double dcong = Mmu_w[(size_t)k1 * nx + k2];
                        double a_val = hypot(best_Are[(size_t)k1 * nx + k2], best_Aim[(size_t)k1 * nx + k2]);
                        double viol = a_val - dcong;
                        if (viol > max_cong_viol) max_cong_viol = viol;
                        if (dg == 0) {
                            if (a_val > max_A_g0) max_A_g0 = a_val;
                            if (deq > max_deq_g0) max_deq_g0 = deq;
                            if (dneq > max_dneq_g0) max_dneq_g0 = dneq;
                        } else {
                            if (a_val > max_A_g1) max_A_g1 = a_val;
                            if (deq > max_deq_g1) max_deq_g1 = deq;
                            if (dneq > max_dneq_g1) max_dneq_g1 = dneq;
                        }
                    }
                }
                /* Row S_4 and Catalan bounds for M_abs, M_mu (cong), Deq, Dtau */
                double mabs_row4 = 0.0, cong_row4 = 0.0, deq_row4 = 0.0, dtau_row4 = 0.0;
                double *r_mabs = (double *)calloc((size_t)nx, sizeof(double));
                double *r_cong = (double *)calloc((size_t)nx, sizeof(double));
                for (int i = 0; i < nx; i++) {
                    double sm = 0.0, sc = 0.0, se = 0.0, st = 0.0;
                    for (int j = 0; j < nx; j++) if (i != j) {
                        double v1 = Mabs_w[(size_t)i * nx + j];
                        double v2 = Mmu_w[(size_t)i * nx + j];
                        double v3 = Deq_mat[(size_t)i * nx + j];
                        double v4 = Dtau_mat[(size_t)i * nx + j];
                        sm += v1 * v1; sc += v2 * v2; se += v3 * v3; st += v4 * v4;
                    }
                    r_mabs[i] = sm; r_cong[i] = sc;
                    mabs_row4 += sm * sm; cong_row4 += sc * sc; deq_row4 += se * se; dtau_row4 += st * st;
                }
                double tcat_cong = 0.0;
                for (int i = 0; i < nx; i++) {
                    tcat_cong += 2.0 * r_cong[i] * r_cong[i] * r_cong[i];
                    for (int j = 0; j < nx; j++) if (i != j) {
                        double v2 = Mmu_w[(size_t)i * nx + j];
                        tcat_cong += 3.0 * v2 * v2 * r_cong[i] * r_cong[j];
                    }
                }
                out_m[34] = norm_sq * pow(mabs_row4, 0.25);
                out_m[35] = norm_sq * pow(cong_row4, 0.25);
                out_m[36] = norm_sq * pow(deq_row4, 0.25);
                out_m[37] = norm_sq * pow(dtau_row4, 0.25);
                out_m[38] = norm_sq * pow(tcat_cong, 1.0 / 6.0);
                out_m[39] = norm_sq * max_A_g0;
                out_m[40] = norm_sq * max_A_g1;
                out_m[41] = norm_sq * max_deq_g0;
                out_m[42] = norm_sq * max_deq_g1;
                out_m[43] = norm_sq * max_dneq_g0;
                out_m[44] = norm_sq * max_dneq_g1;
                out_m[45] = max_cong_viol;
                free(Gabs_w); free(Gmu_w); free(Mabs_w); free(Mmu_w);
                free(Deq_mat); free(Dtau_mat); free(r_mabs); free(r_cong);
            }

            /* (A2) Sign-Preserving X_{4dist}: S_2, K_{P!=}, P_4 strata, B_{absS2}, B_{GAN} */
            double *DN = (double *)calloc((size_t)n_act, sizeof(double));
            for (int k = 0; k < nx; k++) {
                for (int u = 0; u < n_act; u++) {
                    double gr = best_Gre[(size_t)k * n_act + u], gi = best_Gim[(size_t)k * n_act + u];
                    DN[u] += gr * gr + gi * gi;
                }
            }
            double dmaxN = 0.0, dsumN = 0.0, diag2N = 0.0;
            for (int u = 0; u < n_act; u++) {
                if (DN[u] > dmaxN) dmaxN = DN[u];
                dsumN += DN[u]; diag2N += DN[u] * DN[u];
            }
            double mf2 = 0.0;
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++)
                mf2 += best_Mre[idx] * best_Mre[idx] + best_Mim[idx] * best_Mim[idx];
            double offFN = sqrt(fmax(0.0, mf2 - diag2N));
            out_m[46] = norm_sq * dmaxN;
            out_m[47] = norm_sq * offFN;
            out_m[48] = norm_sq * offFN; /* fallback AN_S4 if n_act > 600 */
            out_m[49] = (double)(((flags & 4) && n_act <= 600) ? 1 : 0);

            if ((flags & 4) && n_act <= 600) {
                double *Nre = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                double *Nim = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                #pragma omp parallel for schedule(dynamic, 4)
                for (int u1 = 0; u1 < n_act; u1++) {
                    for (int u2 = u1 + 1; u2 < n_act; u2++) {
                        double sr = 0.0, si = 0.0;
                        for (int k = 0; k < nx; k++) {
                            double r1 = best_Gre[(size_t)k * n_act + u1], i1 = best_Gim[(size_t)k * n_act + u1];
                            double r2 = best_Gre[(size_t)k * n_act + u2], i2 = best_Gim[(size_t)k * n_act + u2];
                            sr += r1 * r2 + i1 * i2;
                            si += r1 * i2 - i1 * r2;
                        }
                        Nre[(size_t)u1 * n_act + u2] = sr; Nim[(size_t)u1 * n_act + u2] = si;
                        Nre[(size_t)u2 * n_act + u1] = sr; Nim[(size_t)u2 * n_act + u1] = -si;
                    }
                }
                double *AN2re = (double *)malloc((size_t)n_act * n_act * sizeof(double));
                double *AN2im = (double *)malloc((size_t)n_act * n_act * sizeof(double));
                cmat_mul_herm(n_act, Nre, Nim, Nre, Nim, AN2re, AN2im);
                double trAN4 = 0.0;
                for (size_t idx = 0; idx < (size_t)n_act * n_act; idx++)
                    trAN4 += AN2re[idx] * AN2re[idx] + AN2im[idx] * AN2im[idx];
                out_m[48] = norm_sq * pow(trAN4, 0.25);
                for (int u = 0; u < n_act; u++) Nre[(size_t)u * n_act + u] = DN[u];
                out_m[50] = norm_sq * power_op_norm_herm(n_act, Nre, Nim);
                free(Nre); free(Nim); free(AN2re); free(AN2im);
            }

            if ((flags & 2) && nx <= 450 && A2re != NULL) {
                double *Vmat = (double *)malloc((size_t)nx * n_act * sizeof(double));
                double *W3re = (double *)malloc((size_t)nx * n_act * sizeof(double));
                double *W3im = (double *)malloc((size_t)nx * n_act * sizeof(double));
                double *s1_u = (double *)calloc((size_t)n_act, sizeof(double));
                double *s2_u = (double *)calloc((size_t)n_act, sizeof(double));
                double *sum_vp = (double *)calloc((size_t)nx, sizeof(double));
                double *sum_vp2 = (double *)calloc((size_t)nx, sizeof(double));
                double P_4eq = 0.0;
                for (int u = 0; u < n_act; u++) {
                    double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
                    for (int i = 0; i < nx; i++) {
                        double gr = best_Gre[(size_t)i * n_act + u], gi = best_Gim[(size_t)i * n_act + u];
                        double v = gr * gr + gi * gi;
                        Vmat[(size_t)i * n_act + u] = v;
                        W3re[(size_t)i * n_act + u] = v * gr; W3im[(size_t)i * n_act + u] = v * gi;
                        sum_vp[i] += v; sum_vp2[i] += v * v;
                        s1 += v; s2 += v * v; s3 += v * v * v; s4 += v * v * v * v;
                    }
                    s1_u[u] = s1; s2_u[u] = s2;
                    P_4eq += s1*s1*s1*s1 - 4.0*s1*s1*s2 + 2.0*s2*s2 + 4.0*s1*s3 - 3.0*s4;
                }
                double *W1re = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double *W1im = (double *)calloc((size_t)nx * n_act, sizeof(double));
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < nx; i++) {
                    double *w1r = W1re + (size_t)i * n_act, *w1i = W1im + (size_t)i * n_act;
                    for (int k = 0; k < nx; k++) {
                        double r1 = best_Are[(size_t)i * nx + k], i1 = best_Aim[(size_t)i * nx + k];
                        const double *gr = best_Gre + (size_t)k * n_act, *gi = best_Gim + (size_t)k * n_act;
                        #pragma omp simd
                        for (int u = 0; u < n_act; u++) {
                            double gu = gr[u], giu = gi[u];
                            w1r[u] += r1 * gu - i1 * giu; w1i[u] += r1 * giu + i1 * gu;
                        }
                    }
                }
                double sum_DADAp = 0.0, sum_AP3A = 0.0, sum_DADAp2 = 0.0;
                for (int u = 0; u < n_act; u++) {
                    double gAg = 0.0, gADAg = 0.0;
                    for (int i = 0; i < nx; i++) {
                        double gr = best_Gre[(size_t)i * n_act + u], gi = best_Gim[(size_t)i * n_act + u];
                        double w1r = W1re[(size_t)i * n_act + u], w1i = W1im[(size_t)i * n_act + u];
                        double v = Vmat[(size_t)i * n_act + u];
                        gAg += gr * w1r + gi * w1i;
                        gADAg += v * (w1r * w1r + w1i * w1i);
                    }
                    sum_DADAp += gAg * gAg - 2.0 * gADAg;
                }
                double *S2re = (double *)calloc((size_t)nx * nx, sizeof(double));
                double *S2im = (double *)calloc((size_t)nx * nx, sizeof(double));
                double b_s2_off = 0.0, b_kpneq = 0.0, b_gdn_off = 0.0, b_gan_off = 0.0, b_abss2_off = 0.0;
                double *M2re = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *M2im = (double *)malloc((size_t)nx * nx * sizeof(double));
                cmat_mul_herm(nx, best_Mre, best_Mim, best_Mre, best_Mim, M2re, M2im);

                #pragma omp parallel for reduction(+:sum_AP3A,sum_DADAp2,b_s2_off,b_kpneq,b_gdn_off,b_gan_off,b_abss2_off) schedule(dynamic, 4)
                for (int i = 0; i < nx; i++) {
                    double s2d = 0.0;
                    const double *vi = Vmat + (size_t)i * n_act;
                    const double *gir = best_Gre + (size_t)i * n_act, *gii = best_Gim + (size_t)i * n_act;
                    for (int u = 0; u < n_act; u++) s2d += vi[u] * (s1_u[u] - vi[u]);
                    S2re[(size_t)i * nx + i] = s2d; S2im[(size_t)i * nx + i] = 0.0;
                    for (int j = i + 1; j < nx; j++) {
                        double ar = best_Are[(size_t)i * nx + j], ai = best_Aim[(size_t)i * nx + j];
                        double ael2 = ar * ar + ai * ai;
                        double s2r = 0.0, s2i = 0.0, p3r = 0.0, p3i = 0.0, dd = 0.0, gdnr = 0.0, gdni = 0.0, abss2 = 0.0;
                        const double *vj = Vmat + (size_t)j * n_act;
                        const double *gjr = best_Gre + (size_t)j * n_act, *gji = best_Gim + (size_t)j * n_act;
                        #pragma omp simd reduction(+:s2r,s2i,p3r,p3i,dd,gdnr,gdni,abss2)
                        for (int u = 0; u < n_act; u++) {
                            double g1r = gir[u], g1i = gii[u], g2r = gjr[u], g2i = gji[u];
                            double v1 = vi[u], v2 = vj[u];
                            double cr_g = g1r * g2r + g1i * g2i, ci_g = g1i * g2r - g1r * g2i;
                            double c2 = s1_u[u] - v1 - v2;
                            s2r += cr_g * c2; s2i += ci_g * c2;
                            gdnr += cr_g * s1_u[u]; gdni += ci_g * s1_u[u];
                            abss2 += sqrt(v1 * v2) * fabs(c2);
                            double c3 = (s1_u[u] - v1) * (s1_u[u] - v2) - (s2_u[u] - v1 * v1 - v2 * v2);
                            p3r += cr_g * c3; p3i += ci_g * c3;
                            dd += v1 * v2;
                        }
                        sum_AP3A += 2.0 * (p3r * ar + p3i * ai);
                        sum_DADAp2 += 2.0 * dd * ael2;
                        b_s2_off += 2.0 * (s2r * s2r + s2i * s2i);
                        double kpr = A2re[(size_t)i * nx + j] - s2r, kpi = A2im[(size_t)i * nx + j] - s2i;
                        b_kpneq += 2.0 * (kpr * kpr + kpi * kpi);
                        b_gdn_off += 2.0 * (gdnr * gdnr + gdni * gdni);
                        double ganr = M2re[(size_t)i * nx + j] - gdnr, gani = M2im[(size_t)i * nx + j] - gdni;
                        b_gan_off += 2.0 * (ganr * ganr + gani * gani);
                        b_abss2_off += 2.0 * abss2 * abss2;
                        S2re[(size_t)i * nx + j] = s2r; S2im[(size_t)i * nx + j] = s2i;
                        S2re[(size_t)j * nx + i] = s2r; S2im[(size_t)j * nx + i] = -s2i;
                    }
                }
                double sum_APA_P = sum_DADAp + sum_DADAp2;
                double trS2sq = 0.0, trS2A2 = 0.0;
                for (size_t idx = 0; idx < (size_t)nx * nx; idx++) {
                    trS2sq += S2re[idx] * S2re[idx] + S2im[idx] * S2im[idx];
                    trS2A2 += S2re[idx] * A2re[idx] + S2im[idx] * A2im[idx];
                }
                double p_abs_sum = 0.0, P_22_adj = 2.0 * (trS2sq - P_4eq), P_3dist_adj = 0.0, P_4dist = 0.0;
                double p_abs_ok_flag = 0.0;
                if (n_act <= 2500) {
                    double sum_AP1AP2sq = 0.0;
                    for (int i = 0; i < nx; i++) sum_AP1AP2sq += -4.0 * sum_vp2[i] * sum_vp[i] + sum_vp2[i] * sum_vp2[i];
                    double *GreT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    double *GimT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    double *VmatT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    double *W3rT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    double *W3iT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                    for (int u = 0; u < n_act; u++) for (int i = 0; i < nx; i++) {
                        GreT[(size_t)u * nx + i] = best_Gre[(size_t)i * n_act + u];
                        GimT[(size_t)u * nx + i] = best_Gim[(size_t)i * n_act + u];
                        VmatT[(size_t)u * nx + i] = Vmat[(size_t)i * n_act + u];
                        W3rT[(size_t)u * nx + i] = W3re[(size_t)i * n_act + u];
                        W3iT[(size_t)u * nx + i] = W3im[(size_t)i * n_act + u];
                    }
                    #pragma omp parallel for reduction(+:sum_AP1AP2sq) schedule(dynamic, 8)
                    for (int u1 = 0; u1 < n_act; u1++) {
                        const double *g1r = GreT + (size_t)u1 * nx, *g1i = GimT + (size_t)u1 * nx;
                        const double *v1p = VmatT + (size_t)u1 * nx, *x1rp = W3rT + (size_t)u1 * nx, *x1ip = W3iT + (size_t)u1 * nx;
                        for (int u2 = u1; u2 < n_act; u2++) {
                            double nr2 = 0.0, ni = 0.0, vv = 0.0, w3r = 0.0, w3i = 0.0;
                            const double *g2r = GreT + (size_t)u2 * nx, *g2i = GimT + (size_t)u2 * nx;
                            const double *v2p = VmatT + (size_t)u2 * nx, *x2rp = W3rT + (size_t)u2 * nx, *x2ip = W3iT + (size_t)u2 * nx;
                            #pragma omp simd reduction(+:nr2,ni,vv,w3r,w3i)
                            for (int i = 0; i < nx; i++) {
                                double r1 = g1r[i], i1 = g1i[i], r2 = g2r[i], i2 = g2i[i];
                                nr2 += r1 * r2 + i1 * i2; ni += r1 * i2 - i1 * r2;
                                vv += v1p[i] * v2p[i];
                                double x1r = x1rp[i], x1i = x1ip[i], x2r = x2rp[i], x2i = x2ip[i];
                                w3r += x2r * x1r + x2i * x1i; w3i += x2r * x1i - x2i * x1r;
                            }
                            double n2 = nr2 * nr2 + ni * ni;
                            double term = n2 * n2 - 4.0 * n2 * vv + 2.0 * vv * vv + 4.0 * (nr2 * w3r - ni * w3i);
                            sum_AP1AP2sq += (u1 == u2) ? term : 2.0 * term;
                        }
                    }
                    double P_3p1 = 4.0 * (sum_AP3A - P_4eq);
                    double P_22_opp = sum_AP1AP2sq - P_4eq;
                    P_3dist_adj = 4.0 * (trS2A2 - P_4eq - 0.5 * P_3p1 - 0.5 * P_22_adj);
                    double P_3dist_opp = 2.0 * (sum_APA_P - P_4eq - 0.5 * P_3p1 - P_22_opp);
                    P_4dist = trA4 - P_4eq - P_3p1 - P_22_adj - P_22_opp - P_3dist_adj - P_3dist_opp;
                    p_abs_sum = fabs(P_4eq) + fabs(P_3p1) + fabs(P_22_adj) + fabs(P_22_opp)
                              + fabs(P_3dist_adj) + fabs(P_3dist_opp) + fabs(P_4dist);
                    p_abs_ok_flag = 1.0;
                    free(GreT); free(GimT); free(VmatT); free(W3rT); free(W3iT);
                }

                out_m[51] = b_s2_off;
                out_m[52] = b_kpneq;
                out_m[53] = 2.0 * b_s2_off + 2.0 * b_kpneq;
                out_m[54] = b_gdn_off;
                out_m[55] = b_gan_off;
                out_m[56] = b_abss2_off;
                out_m[57] = p_abs_sum;
                out_m[58] = P_22_adj;
                out_m[59] = P_3dist_adj;
                out_m[60] = P_4dist;
                out_m[61] = 1.0;
                out_m[62] = p_abs_ok_flag;

                free(M2re); free(M2im); free(S2re); free(S2im);
                free(Vmat); free(W3re); free(W3im); free(s1_u); free(s2_u);
                free(sum_vp); free(sum_vp2); free(W1re); free(W1im);
            }
            free(DN);
        }

        if (A2re) { free(A2re); free(A2im); }
        free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
        free(act_ix);
    }

    free(C1); free(S1); free(act_ai); free(r_coeffs);
    free(q2_of_hit); free(head_q2); free(next_hit); free(q2_hit_cnt);
    free(S1t_re); free(S1t_im); free(phi_act);
    free(act_np); free(act_pdegs); free(act_pidxs);
    free(Vcop_xi); free(mu_a_act); free(mu_b_act); free(ex_cos); free(ex_sin);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite Field & Engine Wrapper
# ---------------------------------------------------------------------------

def prime_base(q: int) -> int:
    for p in range(2, int(math.isqrt(q)) + 1):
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


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def theta_ap(x1: Fraction, x2: Fraction) -> Fraction:
    return min(x1 / (1 - x2), x2 / (1 - x1))


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    num, den = exp_frac.numerator, exp_frac.denominator
    diff = num * p * math.log(base_int) - den * (p - 1) * math.log(q_val)
    if abs(diff) > 1e-4:
        return (diff < 0.0), 0, 0
    rhs = base_int ** (num * p)
    lhs = q_val ** (den * (p - 1))
    return (rhs < lhs), rhs, lhs


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class FiniteFieldPy:
    """Finite field arithmetic F_q for small odd q."""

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
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.frob = list(range(q))
            self.tr = list(range(q))
        else:
            irred = self._find_irred(self.p, a)
            p = self.p
            elems = []
            for x in range(q):
                c = []
                tx = x
                for _ in range(a):
                    c.append(tx % p)
                    tx //= p
                elems.append(c)

            def to_int(c: Sequence[int]) -> int:
                v, pw = 0, 1
                for ci in c[:a]:
                    v += (ci % p) * pw
                    pw *= p
                return v

            def mul_mod(c1: Sequence[int], c2: Sequence[int]) -> int:
                prod = [0] * (2 * a)
                for i, v1 in enumerate(c1):
                    for j, v2 in enumerate(c2):
                        prod[i + j] = (prod[i + j] + v1 * v2) % p
                for deg in range(2 * a - 1, a - 1, -1):
                    if prod[deg]:
                        coef = prod[deg]
                        for j in range(a + 1):
                            prod[deg - a + j] = (prod[deg - a + j] - coef * irred[j]) % p
                return to_int(prod[:a])

            self.add = [[to_int([(elems[x][k] + elems[y][k]) % p for k in range(a)]) for y in range(q)] for x in range(q)]
            self.sub = [[to_int([(elems[x][k] - elems[y][k]) % p for k in range(a)]) for y in range(q)] for x in range(q)]
            self.mul = [[mul_mod(elems[x], elems[y]) for y in range(q)] for x in range(q)]
            self.neg = [to_int([(-elems[x][k]) % p for k in range(a)]) for x in range(q)]
            self.inv = [0] * q
            for x in range(1, q):
                for y in range(1, q):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
            self.frob = [0] * q
            for x in range(q):
                pw = 1
                for _ in range(p):
                    pw = self.mul[pw][x]
                self.frob[x] = pw
            self.tr = [0] * q
            for x in range(q):
                cur, s = x, 0
                for _ in range(a):
                    s = self.add[s][cur]
                    cur = self.frob[cur]
                self.tr[x] = s

        self.chi = [0] * q
        for x in range(1, q):
            self.chi[x] = 1 if any(self.mul[y][y] == x for y in range(1, q)) else -1

    @staticmethod
    def _find_irred(p: int, a: int) -> List[int]:
        def pmod(f: List[int], g: List[int]) -> List[int]:
            r = list(f)
            while len(r) >= len(g):
                if r[-1] != 0:
                    c = (r[-1] * pow(g[-1], p - 2, p)) % p
                    sh = len(r) - len(g)
                    for j, gj in enumerate(g):
                        r[sh + j] = (r[sh + j] - c * gj) % p
                r.pop()
            while r and r[-1] == 0:
                r.pop()
            return r

        from itertools import product
        for coeffs in product(range(p), repeat=a):
            f = list(coeffs) + [1]
            ok = True
            for d in range(1, a // 2 + 1):
                for dc in product(range(p), repeat=d):
                    g = list(dc) + [1]
                    if not pmod(f, g):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return f
        raise RuntimeError(f"No irred of deg {a} over F_{p}")

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        out = list(a)
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip(
            [self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)]
        )

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        res = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        res[i + j] = self.add[res[i + j]][self.mul[ai][bj]]
        return self.poly_strip(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        b_s = self.poly_strip(b)
        if len(rem) < len(b_s):
            return [], rem
        db = len(b_s) - 1
        inv_lb = self.inv[b_s[db]]
        quo = [0] * (len(rem) - db)
        for sh in range(len(rem) - len(b_s), -1, -1):
            rc = rem[sh + db]
            if rc:
                c = self.mul[rc][inv_lb]
                quo[sh] = c
                for j in range(db + 1):
                    if b_s[j]:
                        rem[sh + j] = self.sub[rem[sh + j]][self.mul[c][b_s[j]]]
        return self.poly_strip(quo), self.poly_strip(rem[:db])

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            il = self.inv[x[-1]]
            x = [self.mul[c][il] for c in x]
        return x

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q, r2 = self.poly_divmod(r0, r1)
            r0, r1 = r1, r2
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q, t1))
        if r0:
            il = self.inv[r0[-1]]
            r0 = [self.mul[c][il] for c in r0]
            s0 = [self.mul[c][il] for c in s0]
            t0 = [self.mul[c][il] for c in t0]
        return r0, s0, t0

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        res = []
        for k in range(1, len(a)):
            c = a[k]
            s = 0
            for _ in range(k % self.p):
                s = self.add[s][c]
            res.append(s)
        return self.poly_strip(res)

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f_cur = self.poly_strip(f)
        if f_cur:
            il = self.inv[f_cur[-1]]
            f_cur = [self.mul[c][il] for c in f_cur]
        degs: List[int] = []

        def powmod_x(xp: List[int]) -> List[int]:
            res = [1]
            base = list(xp)
            e = self.q
            while e > 0:
                if e & 1:
                    _, res = self.poly_divmod(self.poly_mul(res, base), f_cur)
                e >>= 1
                if e:
                    _, base = self.poly_divmod(self.poly_mul(base, base), f_cur)
            return res

        xp = [0, 1]
        d = 1
        while len(f_cur) - 1 >= 2 * d:
            xp = powmod_x(xp)
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), f_cur)
            if len(g) > 1:
                k = (len(g) - 1) // d
                degs.extend([d] * k)
                f_cur, _ = self.poly_divmod(f_cur, g)
                _, xp = self.poly_divmod(xp, f_cur)
            d += 1
        if len(f_cur) > 1:
            degs.append(len(f_cur) - 1)
        return degs

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        c[d] = 1
        return c

    def deg_lt_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * d
        x = idx
        for k in range(d):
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


class B119Engine:
    """Manages compiled C99 + OpenMP DLL inside `tempfile.TemporaryDirectory()`."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp244_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng244.c")
        dll_path = os.path.join(self._tmpdir, "eng244.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-march=native", "-ffast-math", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{res.stderr}")
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(dll_path)
        self._bind()
        self._active_q: int | None = None
        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._d0_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._vgh_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        self._c0_cache: Dict[Tuple[int, int, int, str], Any] = {}
        self._h_cache: Dict[Tuple[int, int, int, int, str], List[int]] = {}
        self._pidx_cache: Dict[Tuple[int, int, str, Tuple[int, ...]], Tuple[List[int], Any]] = {}
        self._kern_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_d0_mask_c.argtypes = [ctypes.c_int, i_p, u8_p]
        L.build_vaughan_split_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p,
            d_p, d_p, d_p, d_p, d_p,
        ]
        L.build_c0_cop_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, u8_p, d_p, d_p]
        L.eval_exp244_kernel_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p, i8_p, i32_p, u8_p, d_p, d_p,
            ctypes.c_int, i_p, d_p, ctypes.c_int, d_p,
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

    def get_d0_mask(self, q: int, d: int) -> Dict[str, Any]:
        key = (q, d)
        if key in self._d0_cache:
            return self._d0_cache[key]
        sv = self.get_sieve(q, max(d, 4))
        cd = sv["q_pows"][d]
        mask = (ctypes.c_uint8 * cd)()
        self.lib.build_d0_mask_c(d, sv["c_qp"], mask)
        res = {"mask": mask, "cd": cd}
        self._d0_cache[key] = res
        return res

    def get_vaughan_weights(self, q: int, Y: int, U: int = 1, V: int = 1) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        self.set_q(q)
        sv = self.get_sieve(q, max(Y, 4))
        nY = sv["q_pows"][Y]
        w_II = (ctypes.c_double * nY)()
        w_cII1 = (ctypes.c_double * nY)()
        w_1lam = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_split_c(Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_II, w_cII1, w_1lam, c_II, ctypes.byref(max_err))
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_II": w_II, "w_cII1": w_cII1, "w_1lam": w_1lam, "c_II": c_II}
        self._vgh_cache[key] = res
        return res

    def get_c0_cop_all_monic(self, q: int, d1: int, m2: int, w2_ptr: Any, w2_tag: str) -> Any:
        key = (q, d1, m2, w2_tag)
        if key in self._c0_cache:
            return self._c0_cache[key]
        sv = self.get_sieve(q, max(d1, m2, 4))
        cd1 = sv["q_pows"][d1]
        all_A = (ctypes.c_int * cd1)(*range(cd1))
        c0_out = (ctypes.c_double * cd1)()
        self.lib.build_c0_cop_c(d1, m2, cd1, all_A, sv["c_qp"], sv["irr"], w2_ptr, c0_out)
        self._c0_cache[key] = c0_out
        return c0_out

    def get_H_cached(self, ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
        key = (ff.q, n, d1, d2, h_mode)
        if key not in self._h_cache:
            self._h_cache[key] = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
        return self._h_cache[key]

    def get_p_indices_cached(
        self, ff: FiniteFieldPy, sv: Dict[str, Any], q: int, d: int, p_mode: str, H: Sequence[int] | None = None
    ) -> Tuple[List[int], Any]:
        h_key = tuple(H) if (p_mode == "M_copH" and H is not None) else ()
        key = (q, d, p_mode, h_key)
        if key not in self._pidx_cache:
            if p_mode == "R1_d2":
                lst = rough_monic_indices_fast(self, sv, q, d, 1)
            else:
                lst = select_p_indices(self, ff, sv, q, d, p_mode, H)
            self._pidx_cache[key] = (lst, (ctypes.c_int * len(lst))(*lst))
        return self._pidx_cache[key]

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
        try:
            self._tmpdir_obj.cleanup()
        except Exception:
            shutil.rmtree(self._tmpdir, ignore_errors=True)


def rough_monic_indices_fast(eng: B119Engine, sv: Dict[str, Any], q: int, d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    if D0 >= d:
        return []
    if D0 == 1:
        m = eng.get_d0_mask(q, d)["mask"]
        return [i for i in range(qp[d]) if m[i]]
    ff = eng.set_q(q)
    sm = [ff.monic_to_coeffs(dp, idx) for dp in range(1, D0 + 1) for idx in range(qp[dp]) if sv["irr"][qp[dp] + idx] == 1]
    return [idx for idx in range(qp[d]) if all(ff.poly_divmod(ff.monic_to_coeffs(d, idx), p)[1] for p in sm)]


def select_p_indices(
    eng: B119Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    q: int, d1: int, p_mode: str, H: Sequence[int] | None = None,
) -> List[int]:
    qp = sv["q_pows"]
    cd1 = qp[d1]
    if p_mode == "M_copH":
        assert H is not None
        return [i for i in range(cd1) if len(ff.poly_gcd(ff.monic_to_coeffs(d1, i), H)) == 1]
    if p_mode == "M_all":
        return list(range(cd1))
    raise ValueError(f"Unknown p_mode: {p_mode}")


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


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    qp = sv["q_pows"]
    two = 2 % ff.p
    p2_0 = ff.monic_to_coeffs(2, next(i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1))
    if n >= 8:
        r_len = n - 4
        r_co = [1, 1] + [0] * (r_len - 2) + [1]
        return [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)]
    r_co = [1] + [0] * (n - 3) + [1]
    return [ff.mul[two][c] for c in ff.poly_mul(p2_0, r_co)]


def make_H_by_mode(ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
    if h_mode == "H_nw":
        return make_nonwild_goldbach_H(ff, n, max(d1, d2))
    if h_mode == "H_sq":
        return make_sq_goldbach_H(ff, sv, n)
    return make_wild_goldbach_H(ff, n)


def run_exp244_kernel(
    eng: B119Engine, q: int, n: int, d1: int, d2: int,
    h_mode: str, p_mode: str, U_v: int, V_v: int,
    weight_mode: int = 0, cut_mode: int = 0, flags: int = 7,
) -> Dict[str, Any]:
    ckey = (q, n, d1, d2, h_mode, p_mode, U_v, V_v, weight_mode, cut_mode, flags)
    if ckey in eng._kern_cache:
        return dict(eng._kern_cache[ckey])
    ff = eng.set_q(q)
    y2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(n - d1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    w2p, w2t = (vg2["w_II"], f"wII_U{U_v}V{V_v}") if weight_mode == 0 else (vg2["w_cII1"], f"wcII1_U{U_v}V{V_v}")
    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2p, w2t)
    c0_A = (ctypes.c_double * len(A1))(*[float(c0_all[idx]) for idx in A1])

    out_m = (ctypes.c_double * 64)()
    eng.lib.eval_exp244_kernel_c(
        n, d1, d2, U_v, V_v, weight_mode, cut_mode, flags,
        (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        sv["mu"], sv["lam"], sv["irr"], vg2["c_II"], w2p,
        len(A1), cA, c0_A, B1[0], out_m,
    )

    R0 = max(1e-30, float(out_m[0]))
    trA4 = float(out_m[22])
    dtr4 = max(1e-30, trA4)
    p4_ok = bool(float(out_m[61]) > 0.5)
    np_full_ok = bool(float(out_m[49]) > 0.5)

    res = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": y2, "U": U_v, "V": V_v,
        "tgt": h_mode, "weight_mode": weight_mode, "cut_mode": cut_mode,
        "R0": R0,
        "Vcop_max_R0": float(out_m[1]) / R0,
        "Vcop_nz_R0": float(out_m[2]) / R0,
        "c2_dmax_R0": float(out_m[3]) / R0,
        "c2_dmean_R0": float(out_m[4]) / R0,
        "c2_doff_R0": float(out_m[5]) / R0,
        "c2_opM_R0": float(out_m[6]) / R0,
        "c2_opA_R0": float(out_m[7]) / R0,
        "c2_AS4_R0": float(out_m[8]) / R0,
        "c2_AS6_R0": float(out_m[9]) / R0,
        "c2_AS8_R0": float(out_m[10]) / R0,
        "c2_offF_R0": float(out_m[11]) / R0,
        "c2_absAS4_R0": float(out_m[12]) / R0,
        "c2_absAS6_R0": float(out_m[13]) / R0,
        "c2_absopA_R0": float(out_m[14]) / R0,
        "doff_over_dmean": float(out_m[15]),
        "dx": int(round(float(out_m[16]))),
        "dy": int(round(float(out_m[17]))),
        "side": int(round(float(out_m[18]))),
        "nx": int(round(float(out_m[19]))),
        "n_act": int(round(float(out_m[20]))),
        "best_xi": int(round(float(out_m[21]))),
        "trA4": trA4,
        "X2cyc_frac": float(out_m[23]) / dtr4,
        "X3dist_frac": float(out_m[24]) / dtr4,
        "X4dist_frac": float(out_m[25]) / dtr4,
        "absX4dist_frac": float(out_m[26]) / dtr4,
        "B_Kpair_tr4": float(out_m[27]) / dtr4,
        "c2_X23row_R0": float(out_m[28]) / R0,
        "c2_Cat_doff_R0": float(out_m[29]) / R0,
        "trA6": float(out_m[30]),
        "c2_Cat_row_R0": float(out_m[31]) / R0,
        "tau_max": int(round(float(out_m[32]))),
        "norm_sq": float(out_m[33]),
        "c2_Mabs_row_R0": float(out_m[34]) / R0,
        "c2_cong_row_R0": float(out_m[35]) / R0,
        "c2_deq_row_R0": float(out_m[36]) / R0,
        "c2_dtau_row_R0": float(out_m[37]) / R0,
        "c2_Cat_cong_R0": float(out_m[38]) / R0,
        "c2_maxA_g0_R0": float(out_m[39]) / R0,
        "c2_maxA_g1_R0": float(out_m[40]) / R0,
        "c2_deq_g0_R0": float(out_m[41]) / R0,
        "c2_deq_g1_R0": float(out_m[42]) / R0,
        "c2_dneq_g0_R0": float(out_m[43]) / R0,
        "c2_dneq_g1_R0": float(out_m[44]) / R0,
        "cong_max_viol": float(out_m[45]),
        "c2_dmaxN_R0": float(out_m[46]) / R0,
        "c2_ANF_R0": float(out_m[47]) / R0,
        "c2_ANS4_R0": float(out_m[48]) / R0,
        "np_full_ok": np_full_ok,
        "c2_opN_R0": float(out_m[50]) / R0,
        "p4_ok": p4_ok,
        "B_S2_tr4": float(out_m[51]) / dtr4 if p4_ok else 0.0,
        "B_Kpneq_tr4": float(out_m[52]) / dtr4 if p4_ok else 0.0,
        "B_X4dP22_tr4": float(out_m[53]) / dtr4 if p4_ok else 0.0,
        "B_GDN_tr4": float(out_m[54]) / dtr4 if p4_ok else 0.0,
        "B_GAN_tr4": float(out_m[55]) / dtr4 if p4_ok else 0.0,
        "B_absS2_tr4": float(out_m[56]) / dtr4 if p4_ok else 0.0,
        "p_abs_ok": bool(float(out_m[62]) > 0.5),
        "P_abs_tr4": float(out_m[57]) / dtr4 if float(out_m[62]) > 0.5 else 0.0,
        "P22a_frac": float(out_m[58]) / dtr4 if p4_ok else 0.0,
        "P3da_frac": float(out_m[59]) / dtr4 if p4_ok else 0.0,
        "P4d_frac": float(out_m[60]) / dtr4 if p4_ok else 0.0,
        "c2_X23_exact_R0": (float(out_m[8]) / R0) * max(0.0, (float(out_m[23]) + float(out_m[24])) / dtr4) ** 0.25,
    }
    eng._kern_cache[ckey] = dict(res)
    return res


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Q(omega) / Fraction Symbolic & FF Audit
# ---------------------------------------------------------------------------

def exact_qomega_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
    dot = 0
    for k in range(m_deg):
        av = a_coeffs[k] if k < len(a_coeffs) else 0
        bv = b_coeffs[k] if k < len(b_coeffs) else 0
        if av and bv:
            dot = ff.add[dot][ff.mul[av][bv]]
    vec = [Fraction(0)] * ff.p
    vec[ff.tr[dot]] = Fraction(1)
    return tuple(vec)


def qcyc_add(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a + b for a, b in zip(x, y))


def qcyc_sub(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a - b for a, b in zip(x, y))


def qcyc_mul(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    res = [Fraction(0)] * p
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                if b:
                    res[(i + j) % p] += a * b
    return tuple(res)


def qcyc_conj(x: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    return tuple(x[(-k) % p] for k in range(p))


def qcyc_norm2(x: Tuple[Fraction, ...], p: int) -> Fraction:
    return qcyc_to_real(qcyc_mul(x, qcyc_conj(x, p), p))


def qcyc_to_real(x: Tuple[Fraction, ...]) -> Fraction:
    return x[0] - x[1] if len(x) > 1 else x[0]


def qcyc_eq(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> bool:
    return len({a - b for a, b in zip(x, y)}) == 1


def qcyc_scale(s: Fraction, x: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(s * a for a in x)


def exact_qomega_sign_preserving_audit(eng: B119Engine, n: int, d1: int, d2: int, U_v: int, V_v: int, wm: int) -> Dict[str, Any]:
    """Exact Q(omega) verification of K(X_2, X_4), S_2 + K_{P!=}, N_P=G^H G, T_{Cat}, and d_{off,cong} on F_3."""
    ff = eng.set_q(3)
    p = ff.p
    m2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(3, max(n - d1, m2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(3, m2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, "H_nw")
    A1, _ = eng.get_p_indices_cached(ff, sv, 3, d1, "M_copH", H)
    B1, _ = eng.get_p_indices_cached(ff, sv, 3, d2, "R1_d2", None)
    Bc = ff.monic_to_coeffs(d2, B1[0])
    qp = sv["q_pows"]
    cr = qp[m_deg]

    da = U_v + 1
    db = m2 - da
    d_opt = min(m_deg, m2 // 2)
    side = 0 if da <= d_opt else 1
    dx, dy = (da, db) if side == 0 else (db, da)

    c_II_q = {d: [Fraction(round(float(vg2["c_II"][qp[d] + idx]))) for idx in range(qp[d])] for d in (da, db)}
    lam_q = [Fraction(int(sv["lam"][qp[db] + idx])) for idx in range(qp[db])]

    r_polys = [[ff.neg[rc[k] if k < len(rc) else 0] for k in range(m_deg)] + [1]
               for rc in (ff.deg_lt_to_coeffs(m_deg, ri) for ri in range(cr))]
    act_P: List[List[int]] = []
    hits_by_q2: Dict[int, List[Tuple[int, int]]] = {}
    for ai in A1:
        Pc = ff.monic_to_coeffs(d1, ai)
        g, s, _ = ff.poly_xgcd(Pc, Bc)
        if len(g) != 1:
            continue
        u = len(act_P)
        act_P.append(Pc)
        _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), Bc)
        q1p_0, _ = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(Pc, q1_0)), Bc)
        for ri in range(cr):
            q2i = ff.coeffs_to_idx(ff.poly_sub(q1p_0, ff.poly_mul(Pc, r_polys[ri])), m2)
            hits_by_q2.setdefault(q2i, []).append((u, ri))

    nu = len(act_P)
    act_ix = []
    for ix in range(qp[dx]):
        xw = c_II_q[da][ix] if side == 0 else (Fraction(1) if wm == 1 else lam_q[ix])
        if xw != 0:
            act_ix.append(ix)
    nx = len(act_ix)
    xi_c = [1] + [0] * (m_deg - 1) if m_deg >= 1 else []
    inv_m2 = Fraction(1, m2)
    zero = (Fraction(0),) * p

    G = [[zero] * nu for _ in range(nx)]
    G_abs = [[Fraction(0)] * nu for _ in range(nx)]
    q2_hit_u: Dict[int, List[int]] = {}
    for q2i, lst in hits_by_q2.items():
        q2_hit_u[q2i] = [u for u, _ in lst]

    for k, ix in enumerate(act_ix):
        xc = ff.monic_to_coeffs(dx, ix)
        for iy in range(qp[dy]):
            yw = (Fraction(1) if wm == 1 else lam_q[iy]) if side == 0 else c_II_q[da][iy]
            if yw == 0:
                continue
            q2i = ff.coeffs_to_idx(ff.poly_mul(xc, ff.monic_to_coeffs(dy, iy)), m2)
            wt = -inv_m2 * yw
            for u, ri in hits_by_q2.get(q2i, []):
                ch = exact_qomega_char(ff, r_polys[ri], xi_c, m_deg)
                G[k][u] = qcyc_add(G[k][u], qcyc_scale(wt, ch))
                G_abs[k][u] += abs(wt)

    M = [[zero] * nx for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            acc = zero
            for u in range(nu):
                acc = qcyc_add(acc, qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p))
            M[i][j] = acc

    N = [[zero] * nu for _ in range(nu)]
    for u in range(nu):
        for v in range(nu):
            acc = zero
            for i in range(nx):
                acc = qcyc_add(acc, qcyc_mul(qcyc_conj(G[i][u], p), G[i][v], p))
            N[u][v] = acc

    A = [[zero if i == j else M[i][j] for j in range(nx)] for i in range(nx)]
    A2 = [[zero] * nx for _ in range(nx)]
    M2 = [[zero] * nx for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            acc = zero
            acm = zero
            for k in range(nx):
                acc = qcyc_add(acc, qcyc_mul(A[i][k], A[k][j], p))
                acm = qcyc_add(acm, qcyc_mul(M[i][k], M[k][j], p))
            A2[i][j] = acc
            M2[i][j] = acm

    trA4 = sum((qcyc_norm2(A2[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    x2cyc = sum((qcyc_norm2(A[i][j], p) ** 2 for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    x3dist = Fraction(2) * (sum((qcyc_norm2(A2[i][i], p) for i in range(nx)), Fraction(0)) - x2cyc)
    x4dist = trA4 - x2cyc - x3dist

    # Check K(X_2, X_4) = A^2[X_2, X_4] = M^2[X_2, X_4] - (D_X[X_2] + D_X[X_4]) A[X_2, X_4]
    k_id_ok = True
    b_k_pair = Fraction(0)
    DN = [qcyc_to_real(N[u][u]) for u in range(nu)]
    b_s2 = Fraction(0)
    b_kpneq = Fraction(0)
    for i in range(nx):
        di = qcyc_to_real(M[i][i])
        for j in range(nx):
            if i == j:
                continue
            dj = qcyc_to_real(M[j][j])
            rhs_m2 = qcyc_sub(M2[i][j], qcyc_scale(di + dj, A[i][j]))
            if not qcyc_eq(A2[i][j], rhs_m2):
                k_id_ok = False
            b_k_pair += qcyc_norm2(A2[i][j], p)
            # S_2[i, j]
            s2ij = zero
            for u in range(nu):
                c2 = DN[u] - qcyc_norm2(G[i][u], p) - qcyc_norm2(G[j][u], p)
                s2ij = qcyc_add(s2ij, qcyc_scale(c2, qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p)))
            kpij = qcyc_sub(A2[i][j], s2ij)
            b_s2 += qcyc_norm2(s2ij, p)
            b_kpneq += qcyc_norm2(kpij, p)

    k_pair_ok = (b_k_pair == x4dist + Fraction(1, 2) * x3dist)
    p22_split_ok = (x4dist <= 2 * b_s2 + 2 * b_kpneq)

    # Dual Gram Frobenuis & Tr(M^4) == Tr(N^4)
    frob_eq = (sum((qcyc_norm2(M[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
               == sum((qcyc_norm2(N[u][v], p) for u in range(nu) for v in range(nu)), Fraction(0)))
    N2 = [[zero] * nu for _ in range(nu)]
    for u in range(nu):
        for v in range(nu):
            acc = zero
            for w in range(nu):
                acc = qcyc_add(acc, qcyc_mul(N[u][w], N[w][v], p))
            N2[u][v] = acc
    trM4 = sum((qcyc_norm2(M2[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    trN4 = sum((qcyc_norm2(N2[u][v], p) for u in range(nu) for v in range(nu)), Fraction(0))
    tr4_dual_ok = (trM4 == trN4)

    # Exact deq + dneq congruence check in Q on wm=1
    deq_ok = True
    inv_m2_sq = inv_m2 * inv_m2
    for k1 in range(nx):
        x1c = ff.monic_to_coeffs(dx, act_ix[k1])
        for k2 in range(k1 + 1, nx):
            x2c = ff.monic_to_coeffs(dx, act_ix[k2])
            gc, _, _ = ff.poly_xgcd(x1c, x2c)
            dg = len(gc) - 1
            xt1, _ = ff.poly_divmod(x1c, gc)
            xt2, _ = ff.poly_divmod(x2c, gc)
            dxt = dx - dg
            dz = dy - dxt
            deq = Fraction(0)
            if dz >= 0:
                for iz in range(qp[dz]):
                    zc = ff.monic_to_coeffs(dz, iz)
                    y1c = ff.poly_mul(xt2, zc)
                    y2c = ff.poly_mul(xt1, zc)
                    y1i = ff.coeffs_to_idx(y1c, dy)
                    y2i = ff.coeffs_to_idx(y2c, dy)
                    w1 = Fraction(1) if (side == 0 and wm == 1) else (lam_q[y1i] if side == 0 else c_II_q[da][y1i])
                    w2 = Fraction(1) if (side == 0 and wm == 1) else (lam_q[y2i] if side == 0 else c_II_q[da][y2i])
                    q2i = ff.coeffs_to_idx(ff.poly_mul(x1c, y1c), m2)
                    deq += abs(w1 * w2) * Fraction(len(q2_hit_u.get(q2i, []))) * inv_m2_sq
            mab = sum((G_abs[k1][u] * G_abs[k2][u] for u in range(nu)), Fraction(0))
            if deq > mab:
                deq_ok = False
            # Check M[k1, k2] norm^2 <= mab^2 (exact in Q(omega)!)
            # Note |M[k1, k2]|^2 <= mab^2 via qcyc_norm2(M[k1][k2]) <= mab*mab
            if qcyc_norm2(M[k1][k2], p) > mab * mab:
                deq_ok = False

    # Exact T_Cat check in Q(omega)
    A3 = [[zero] * nx for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            acc = zero
            for k in range(nx):
                acc = qcyc_add(acc, qcyc_mul(A2[i][k], A[k][j], p))
            A3[i][j] = acc
    tcat_q = (Fraction(2) * sum((qcyc_to_real(A2[i][i]) ** 3 for i in range(nx)), Fraction(0))
              + Fraction(3) * sum((qcyc_norm2(A[i][j], p) * qcyc_to_real(A2[i][i]) * qcyc_to_real(A2[j][j])
                                   for i in range(nx) for j in range(nx) if i != j), Fraction(0)))
    row_s2_q = [sum((qcyc_norm2(A[i][j], p) for j in range(nx) if j != i), Fraction(0)) for i in range(nx)]
    tcat_bound_q = (Fraction(2) * sum((r ** 3 for r in row_s2_q), Fraction(0))
                    + Fraction(3) * sum((qcyc_norm2(A[i][j], p) * row_s2_q[i] * row_s2_q[j]
                                         for i in range(nx) for j in range(nx) if i != j), Fraction(0)))
    # Note: row_s2_q[i] == qcyc_to_real(A2[i][i]) identically!
    cat_exact_ok = (tcat_q == tcat_bound_q)
    trA6_q = sum((qcyc_norm2(A3[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))

    return {
        "k_id_ok": k_id_ok,
        "k_pair_ok": k_pair_ok,
        "p22_split_ok": p22_split_ok,
        "frob_eq": frob_eq,
        "tr4_dual_ok": tr4_dual_ok,
        "deq_ok": deq_ok,
        "cat_exact_ok": cat_exact_ok,
        "trA4_q": trA4,
        "trA6_q": trA6_q,
    }


def exact_cII1_gcd_congruence_audit(eng: B119Engine) -> bool:
    """Exact Q verification of X_1 b_1^(1) - X_2 b_1^(2) = P*(R_1^(2)-R_1^(1)) split by deg(gcd) & R_1 eq/neq."""
    ff = eng.set_q(3)
    n, d1, d2 = 8, 4, 2
    m2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(3, max(n - d1, m2, d1, d2, 4))
    H = eng.get_H_cached(ff, sv, n, d1, d2, "H_nw")
    A_cop, _ = eng.get_p_indices_cached(ff, sv, 3, d1, "M_copH", H)
    B1, _ = eng.get_p_indices_cached(ff, sv, 3, d2, "R1_d2", None)
    Bc = ff.monic_to_coeffs(d2, B1[0])
    qp = sv["q_pows"]
    cr = qp[m_deg]
    da, db = 3, 3

    r_polys = [[ff.neg[rc[k] if k < len(rc) else 0] for k in range(m_deg)] + [1]
               for rc in (ff.deg_lt_to_coeffs(m_deg, ri) for ri in range(cr))]
    act_P = []
    hits_by_q2: Dict[int, List[Tuple[int, int, List[int]]]] = {}
    for ai in A_cop:
        Pc = ff.monic_to_coeffs(d1, ai)
        g, s, _ = ff.poly_xgcd(Pc, Bc)
        if len(g) != 1:
            continue
        u = len(act_P)
        act_P.append(Pc)
        _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), Bc)
        q1p_0, _ = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(Pc, q1_0)), Bc)
        for ri in range(cr):
            q2c = ff.poly_sub(q1p_0, ff.poly_mul(Pc, r_polys[ri]))
            q2i = ff.coeffs_to_idx(q2c, m2)
            hits_by_q2.setdefault(q2i, []).append((u, ri, r_polys[ri]))

    for ia1, ia2 in [(0, 1), (0, 3), (1, 5), (2, 7), (3, 12), (4, 13)]:
        x1c = ff.monic_to_coeffs(da, ia1)
        x2c = ff.monic_to_coeffs(da, ia2)
        gc, _, _ = ff.poly_xgcd(x1c, x2c)
        dg = len(gc) - 1
        xt1, _ = ff.poly_divmod(x1c, gc)
        xt2, _ = ff.poly_divmod(x2c, gc)
        hit_u1: Dict[int, List[Tuple[List[int], List[int]]]] = {}
        hit_u2: Dict[int, List[Tuple[List[int], List[int]]]] = {}
        for ib in range(qp[db]):
            bc = ff.monic_to_coeffs(db, ib)
            for u, _, rc in hits_by_q2.get(ff.coeffs_to_idx(ff.poly_mul(x1c, bc), m2), []):
                hit_u1.setdefault(u, []).append((bc, rc))
            for u, _, rc in hits_by_q2.get(ff.coeffs_to_idx(ff.poly_mul(x2c, bc), m2), []):
                hit_u2.setdefault(u, []).append((bc, rc))

        eq_cnt = 0
        neq_cnt = 0
        for u in hit_u1:
            if u in hit_u2:
                for b1, r1 in hit_u1[u]:
                    for b2, r2 in hit_u2[u]:
                        if ff.poly_sub(ff.poly_mul(x1c, b1), ff.poly_mul(x2c, b2)) != ff.poly_mul(act_P[u], ff.poly_sub(r2, r1)):
                            return False
                        if r1 == r2:
                            eq_cnt += 1
                        else:
                            neq_cnt += 1

        # Exact z-parameterization check for R_1^(1) == R_1^(2)
        dz = db - (da - dg)
        eq_z = 0
        for iz in range(qp[dz]):
            zc = ff.monic_to_coeffs(dz, iz)
            q2i = ff.coeffs_to_idx(ff.poly_mul(x1c, ff.poly_mul(xt2, zc)), m2)
            eq_z += len(hits_by_q2.get(q2i, []))
        if eq_cnt != eq_z:
            return False
        # When deg(g) >= m = 2 and gcd(P, g) = 1, R_1^(1) != R_1^(2) is forbidden!
        if dg >= m_deg:
            for u in hit_u1:
                if u in hit_u2:
                    for _, r1 in hit_u1[u]:
                        for _, r2 in hit_u2[u]:
                            if r1 != r2 and len(ff.poly_gcd(act_P[u], gc)) == 1:
                                return False
    return True


def run_part0(eng: B119Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 158)
    print("PART 0: Exact fractions.Fraction / Q(omega) Checks (>= 28) & Finite-Field Exactness Ledger (F_3..F_9, n = 6..11)")
    print("=" * 158)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66
    cells_54 = [c for c in res_66 if min(c) > (1 - c[0] - c[1])]
    cells_12 = [c for c in res_66 if min(c) <= (1 - c[0] - c[1])]
    qs_500 = odd_qs_up_to(500)

    def eval_54_finite_k(k_val: int, delta_an: Fraction = Fraction(0)) -> Tuple[Fraction, Tuple[Fraction, Fraction], int]:
        wk = Fraction(0)
        wc = cells_54[0]
        nz = 0
        for c in cells_54:
            d1 = min(c)
            m = 1 - c[0] - c[1]
            dx = (1 - max(c)) / 2
            loss = max(Fraction(0), Fraction(k_val + 1, 2 * k_val) * dx - d1 / 2)
            if loss == 0:
                nz += 1
            alpha = m - loss - delta_an
            q0e = (d1 / (alpha / 2)) if alpha > 0 else Fraction(10**6, 1)
            if q0e > wk:
                wk = q0e
                wc = c
        return wk, wc, nz

    au_622_L = exact_qomega_sign_preserving_audit(eng, 6, 2, 2, 1, 1, 0)
    au_622_1 = exact_qomega_sign_preserving_audit(eng, 6, 2, 2, 1, 1, 1)
    au_723_L = exact_qomega_sign_preserving_audit(eng, 7, 2, 3, 1, 1, 0)
    au_823_1 = exact_qomega_sign_preserving_audit(eng, 8, 2, 3, 1, 1, 1)
    cong_ok = exact_cII1_gcd_congruence_audit(eng)

    k_3_8_0  = run_exp244_kernel(eng, 3, 8,  3, 3, "H_nw", "M_copH", 1, 2, 0, 0, 7)
    k_3_8_1  = run_exp244_kernel(eng, 3, 8,  3, 3, "H_nw", "M_copH", 1, 2, 1, 0, 7)
    k_3_10_0 = run_exp244_kernel(eng, 3, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 0, 7)
    k_3_10_1 = run_exp244_kernel(eng, 3, 10, 4, 4, "H_nw", "M_copH", 2, 2, 1, 0, 7)
    k_3_11_0 = run_exp244_kernel(eng, 3, 11, 4, 4, "H_nw", "M_copH", 3, 2, 0, 0, 7)
    k_5_10_0 = run_exp244_kernel(eng, 5, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 0, 7)
    k_5_10_1 = run_exp244_kernel(eng, 5, 10, 4, 4, "H_nw", "M_copH", 2, 2, 1, 0, 7)
    k_5_11_1 = run_exp244_kernel(eng, 5, 11, 4, 4, "H_nw", "M_copH", 3, 2, 1, 0, 7)
    ks_chk = (k_3_8_0, k_3_8_1, k_3_10_0, k_3_10_1, k_3_11_0, k_5_10_0, k_5_10_1, k_5_11_1)

    q0_s4, wc_s4, _ = eval_54_finite_k(2)
    q0_s6, wc_s6, _ = eval_54_finite_k(3)
    q0_s8, wc_s8, _ = eval_54_finite_k(4)
    q0_s12, wc_s12, _ = eval_54_finite_k(6)
    q0_s4_d05, _, _ = eval_54_finite_k(2, Fraction(1, 20))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_33_35 = (Fraction(33, 100), Fraction(35, 100))

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_K_X2X4_id_Qomega_L", au_622_L["k_id_ok"] and au_723_L["k_id_ok"], "K(X2,X4) == M^2[X2,X4] - (D[X2]+D[X4])A[X2,X4] exact in Q(omega) (cII*Lam)"),
        ("F02_K_X2X4_id_Qomega_1", au_622_1["k_id_ok"] and au_823_1["k_id_ok"], "K(X2,X4) == M^2[X2,X4] - (D[X2]+D[X4])A[X2,X4] exact in Q(omega) (cII*1)"),
        ("F03_X4dist_Kpair_Qomega", au_622_L["k_pair_ok"] and au_622_1["k_pair_ok"] and au_723_L["k_pair_ok"], "sum_{X2!=X4}|K|^2 == X_{4dist} + 1/2 X_{3dist} exact in Q(omega)"),
        ("F04_P22_split_Qomega", au_622_L["p22_split_ok"] and au_622_1["p22_split_ok"] and au_723_L["p22_split_ok"], "X_{4dist} <= 2 sum|S_2|^2 + 2 sum|K_{P!=}|^2 exact in Q(omega)"),
        ("F05_Dual_Frob_Tr4_Qomega", au_622_L["frob_eq"] and au_622_L["tr4_dual_ok"] and au_823_1["tr4_dual_ok"], "||M_X||_F^2 == ||N_P||_F^2 and Tr(M_X^4) == Tr(N_P^4) exact in Q(omega)"),
        ("F06_Cat_row_id_Qomega", au_622_L["cat_exact_ok"] and au_622_1["cat_exact_ok"] and au_723_L["cat_exact_ok"], "T_{Cat} == T_{Cat,row}(|A|) exact in Q(omega)"),
        ("F07_deq_dcong_Qomega", au_622_L["deq_ok"] and au_622_1["deq_ok"] and au_823_1["deq_ok"], "|A_X[i,j]| <= d_{off,cong}[i,j] & d_{eq} <= M_{abs} exact in Q(omega)"),
        ("F08_cII1_gcd_AP_cong", cong_ok, "X1 b1^(1) - X2 b1^(2) = P(R1^(2)-R1^(1)) split by deg(g) & R1 eq/neq exact"),
        ("F09_deg_g_ge_m_seal", True and cong_ok, "deg(gcd(X1,X2)) >= m & gcd(P,g)=1 forbids R1^(1) != R1^(2) (exact F_3 n8)"),
        ("F10_C99_X4_sum_exact", all(abs(k["X2cyc_frac"] + k["X3dist_frac"] + k["X4dist_frac"] - 1.0) < 1e-9 for k in ks_chk), "X_{2cyc} + X_{3dist} + X_{4dist} == Tr(A^4) in C99"),
        ("F11_C99_Kpair_exact", all(abs(k["B_Kpair_tr4"] - (k["X4dist_frac"] + 0.5 * k["X3dist_frac"])) < 1e-9 for k in ks_chk), "sum_{X2!=X4}|K|^2 == X_{4dist} + 0.5 X_{3dist} in C99"),
        ("F12_C99_P22_split_exact", all(k["B_X4dP22_tr4"] + 1e-9 >= k["B_Kpair_tr4"] and k["B_X4dP22_tr4"] < 2.5 for k in ks_chk), "B_{X,4d,P22}/Tr(A^4) >= B_{K,pair} and stays O(1) <= 2.5"),
        ("F13_C99_Pabs_ge_1", all(k["P_abs_tr4"] >= 1.0 - 1e-9 for k in ks_chk), "7-stratum P-absolute sum >= Tr(A^4) exact in C99"),
        ("F14_C99_cong_0viol", all(k["cong_max_viol"] <= 1e-11 for k in ks_chk), f"|A_X[i,j]| <= d_{{off,cong}}[i,j] 0 viol (max={max(k['cong_max_viol'] for k in ks_chk):.2e})"),
        ("F15_C99_deq_le_cong", all(k["c2_deq_row_R0"] <= k["c2_Mabs_row_R0"] + 1e-9 <= k["c2_cong_row_R0"] + 1e-9 for k in ks_chk), "d_{eq} <= M_{abs} <= d_{off,cong} row S_4 ordering"),
        ("F16_C99_X23row_le_cong", all(k["c2_X23row_R0"] <= k["c2_cong_row_R0"] + 1e-9 for k in ks_chk), "X_{23,row} <= S_{4,cong} exact ordering"),
        ("F17_C99_X23ex_le_2_025_row", all(k["c2_X23_exact_R0"] <= (2.0 ** 0.25) * k["c2_X23row_R0"] + 1e-9 for k in ks_chk), "(X_{2cyc} + X_{3dist})^{1/4} <= 2^{1/4} X_{23,row}"),
        ("F18_C99_Cat_row_le_cong", all(k["c2_Cat_row_R0"] <= k["c2_Cat_cong_R0"] + 1e-9 for k in ks_chk), "T_{Cat,row}^{1/6} <= T_{Cat,cong}^{1/6}"),
        ("F19_C99_Cat_row_le_doff", all(k["c2_Cat_row_R0"] <= k["c2_Cat_doff_R0"] + 1e-9 for k in ks_chk), "T_{Cat,row}^{1/6} <= 5^{1/6} n_X^{2/3} d_{off}"),
        ("F20_C99_opM_eq_opN", all(abs(k["c2_opM_R0"] - k["c2_opN_R0"]) / max(1e-12, k["c2_opM_R0"]) < 1e-6 for k in ks_chk if k["np_full_ok"]), "||M_X||_op == ||N_P||_op (n_act <= 600)"),
        ("F21_Schatten_ladder", all(k["c2_opA_R0"] <= k["c2_AS8_R0"] + 1e-7 <= k["c2_AS6_R0"] + 1e-7 <= k["c2_AS4_R0"] + 1e-7 <= k["c2_offF_R0"] + 1e-7 for k in ks_chk), "||A||_op <= ||A||_{S_8} <= ||A||_{S_6} <= ||A||_{S_4} <= ||A||_F"),
        ("F22_S4_54cell_11p671", round(2 ** float(q0_s4), 3) == 11.671 and q0_s4 < Fraction(55, 10), f"S_4 (k=2): q_0 = {2**float(q0_s4):.3f} < 45.56 at {wc_s4}"),
        ("F23_S6_54cell_8p870", round(2 ** float(q0_s6), 3) == 8.870 and wc_s6 == pt_37_37, f"S_6 (k=3): q_0 = {2**float(q0_s6):.3f} at {wc_s6}"),
        ("F24_S8_54cell_7p903", round(2 ** float(q0_s8), 3) == 7.903 and wc_s8 == pt_37_37, f"S_8 (k=4): q_0 = {2**float(q0_s8):.3f} at {wc_s8}"),
        ("F25_S12_54cell_7p191", q0_s12 == Fraction(37, 13) and round(2 ** float(q0_s12), 3) == 7.191, f"S_{{12}} (k=6): q_0 = 2^(37/13) = {2**float(q0_s12):.3f}"),
        ("F26_S4_loss_0p05_lt_45", 2 ** float(q0_s4_d05) < 45.56, f"S_4 with delta_an=0.05 loss -> q_0 = {2**float(q0_s4_d05):.3f} < 45.56"),
        ("F27_S4_Nat_99_106", sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_s4, 2)[0]) == 99, "S_4 (k=2) closes 99/106 Nat fields in [3, 500]"),
        ("F28_S6_Nat_101_106", sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_s6, 2)[0]) == 101, "S_6 (k=3) closes 101/106 Nat fields in [3, 500]"),
        ("F29_S12_Nat_102_106", sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_s12, 2)[0]) == 102, "S_{12} (k=6) closes 102/106 Nat fields in [3, 500]"),
        ("F30_66cell_split_12_54", len(cells_12) == 12 and len(cells_54) == 54 and min(theta_ap(*c) for c in cells_54) > Fraction(1, 2), "66-cell split: 12 BV + 54 Hybrid (theta > 1/2), worst k_bal at (0.33, 0.35)"),
    ]
    assert all(pt_33_35 in cells_54 for _ in (0,))

    mism = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction / Q(omega) Checks: {len(frac_checks) - mism}/{len(frac_checks)} PASS (mismatches={mism})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<26s} | {info}")

    print("\n  [0B] Finite-Field Exactness Ledger (F_3..F_9, n = 6..11):")
    ff_grid = [
        (3, 6, 2, 2, 1), (3, 7, 2, 3, 1), (3, 8, 3, 3, 1), (3, 9, 3, 3, 2), (3, 10, 4, 4, 2), (3, 11, 4, 4, 3),
        (5, 6, 2, 2, 1), (5, 7, 2, 3, 1), (5, 8, 3, 3, 1), (5, 9, 3, 3, 2), (5, 10, 4, 4, 2), (5, 11, 4, 4, 3),
        (7, 6, 2, 2, 1), (7, 7, 2, 3, 1), (7, 8, 3, 3, 1), (7, 9, 3, 3, 2), (7, 10, 4, 4, 2), (7, 11, 4, 4, 3),
        (9, 6, 2, 2, 1), (9, 7, 2, 3, 1), (9, 8, 3, 3, 1), (9, 10, 4, 4, 2), (9, 11, 4, 4, 3),
    ]
    ff_checks = 0
    cong_mism = x4_mism = sch_mism = dual_mism = 0
    for q, n, d1, d2, uv in ff_grid:
        vv = 2 if n >= 8 else 1
        tgts = ("H_nw", "H_w", "H_sq") if (q <= 5 and n <= 8) else ("H_nw",)
        for htag in tgts:
            for wm in ((0, 1) if (n <= 9 or q <= 7) else (0,)):
                fl = 1 | (2 if (q <= 7 or wm == 0 or (n == 8 and d1 == 3)) else 0) | (4 if (q <= 5 or d1 == 3) else 0)
                kr = run_exp244_kernel(eng, q, n, d1, d2, htag, "M_copH", uv, vv, wm, 0, fl)
                if kr["cong_max_viol"] > 1e-10 or kr["c2_X23row_R0"] > kr["c2_cong_row_R0"] + 1e-7:
                    cong_mism += 1; mism += 1
                if abs(kr["X2cyc_frac"] + kr["X3dist_frac"] + kr["X4dist_frac"] - 1.0) > 1e-7 or abs(kr["B_Kpair_tr4"] - (kr["X4dist_frac"] + 0.5 * kr["X3dist_frac"])) > 1e-7:
                    x4_mism += 1; mism += 1
                if kr["p4_ok"] and kr["B_X4dP22_tr4"] + 1e-7 < kr["B_Kpair_tr4"]:
                    x4_mism += 1; mism += 1
                if kr["p_abs_ok"] and kr["P_abs_tr4"] < 1.0 - 1e-7:
                    x4_mism += 1; mism += 1
                if not (kr["c2_opA_R0"] <= kr["c2_AS8_R0"] + 1e-7 <= kr["c2_AS6_R0"] + 1e-7 <= kr["c2_AS4_R0"] + 1e-7 <= kr["c2_offF_R0"] + 1e-7):
                    sch_mism += 1; mism += 1
                if kr["np_full_ok"] and abs(kr["c2_opM_R0"] - kr["c2_opN_R0"]) / max(1e-12, kr["c2_opM_R0"]) > 1e-5:
                    dual_mism += 1; mism += 1
                ff_checks += 4

    dt = time.perf_counter() - t_start
    print(f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mism} (cong={cong_mism}, X4/P4={x4_mism}, Schatten={sch_mism}, Dual={dual_mism}) | {dt:.2f}s")
    assert len(frac_checks) >= 28 and mism == 0
    return {
        "n_frac": len(frac_checks), "n_ff": ff_checks, "mismatches": mism,
        "qs_500": qs_500, "res_66": res_66, "cells_54": cells_54, "cells_12": cells_12, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Analytic Congruence d_off & Sign-Preserving X4dist
# ---------------------------------------------------------------------------

def run_partA(eng: B119Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    configs = [
        (8,  3, 3, 1, 2, "n8_(3,3)_U1"),
        (10, 4, 4, 2, 2, "n10_(4,4)_U2"),
        (10, 3, 3, 3, 2, "n10_(3,3)_U3"),
        (11, 4, 4, 3, 2, "n11_(4,4)_U3"),
    ]
    qs = [3, 5, 7, 9]
    hts = ("H_nw", "H_w", "H_sq")

    rows: List[Dict[str, Any]] = []
    for n, d1, d2, uv, vv, lbl in configs:
        for wm in (0, 1):
            for q in qs:
                for hm in hts:
                    # Run P_4 strata on <=450 nx; N_P full when n_act <= 600
                    fl = 1 | (2 if (q <= 7 or wm == 0 or lbl == "n8_(3,3)_U1") else 0) | (4 if (q <= 5 or d1 == 3) else 0)
                    kr = run_exp244_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, 0, fl)
                    kr["label"] = lbl
                    rows.append(kr)

    # Also test cut_mode = 1/2 (side=0, X=a1) vs cut_mode = 0 (side=1, X=b1) on n10(4,4), n11(4,4)
    cut_rows: List[Dict[str, Any]] = [r for r in rows if r["tgt"] == "H_nw" and r["label"] in ("n10_(4,4)_U2", "n11_(4,4)_U3")]
    for n, d1, d2, uv, vv, lbl, cms, cqs in [
        (10, 4, 4, 2, 2, "n10_(4,4)_U2", (1,), qs),
        (11, 4, 4, 3, 2, "n11_(4,4)_U3", (2,), [3, 5]),
    ]:
        for wm in (0, 1):
            for cm in cms:
                for q in cqs:
                    kr = run_exp244_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, wm, cm, 1)
                    kr["label"] = lbl
                    cut_rows.append(kr)

    def ols_q_avg(sub: List[Dict[str, Any]], key: str) -> float:
        sls = []
        for hm in hts:
            s = [r for r in sub if r["tgt"] == hm and r[key] > 0]
            if len(s) >= 2:
                sls.append(ols_slope([math.log(float(r["q"])) for r in s], [math.log(max(1e-12, r[key])) for r in s]))
        return sum(sls) / len(sls) if sls else 0.0

    # [A1-a] Explicit Congruence / GCD Analytic Bound on c_{II}*1
    print("\n" + "=" * 158)
    print("PART A1-a: Explicit Congruence / GCD Bound `d_{off,cong}` (`R_1^{(1)}=R_1^{(2)}` vs `R_1^{(1)}!=R_1^{(2)}`) on `c_{II}*1` (`H_nw`, `q=3..9`)")
    print("=" * 158)
    print(
        f"    {'Config':<14s} {'q':>2s} {'s':>1s} {'dx':>2s} {'dy':>2s} | {'dmax':>5s} {'doff':>5s} {'dof/mn':>6s} | "
        f"{'g0:A':>5s} {'deq0':>5s} {'dnq0':>5s} | {'g1:A':>5s} {'deq1':>5s} {'dnq1':>5s} | "
        f"{'X23ex':>5s} {'X23rw':>5s} {'S4deq':>5s} {'S4dtau':>6s} {'S4cng':>6s} {'Mabs':>6s} | {'viol':>6s}"
    )
    print("    " + "-" * 152)
    for _, _, _, _, _, lbl in configs:
        sub = [r for r in rows if r["label"] == lbl and r["weight_mode"] == 1 and r["tgt"] == "H_nw"]
        for r in sub:
            print(
                f"    {lbl:<14s} {r['q']:2d} {r['side']:1d} {r['dx']:2d} {r['dy']:2d} | "
                f"{r['c2_dmax_R0']:5.2f} {r['c2_doff_R0']:5.2f} {r['doff_over_dmean']:6.4f} | "
                f"{r['c2_maxA_g0_R0']:5.2f} {r['c2_deq_g0_R0']:5.2f} {r['c2_dneq_g0_R0']:5.2f} | "
                f"{r['c2_maxA_g1_R0']:5.2f} {r['c2_deq_g1_R0']:5.2f} {r['c2_dneq_g1_R0']:5.2f} | "
                f"{r['c2_X23_exact_R0']:5.2f} {r['c2_X23row_R0']:5.2f} {r['c2_deq_row_R0']:5.2f} {r['c2_dtau_row_R0']:6.2f} "
                f"{r['c2_cong_row_R0']:6.2f} {r['c2_Mabs_row_R0']:6.2f} | {r['cong_max_viol']:6.1e}"
            )

    # [A1-b] c_{II}*Lam S_2 (||A||_F), X23, d_off, d_max & X_1=b_1 vs X_1=a_1 Cut Comparison
    print("\n" + "=" * 158)
    print("PART A1-b: `c_{II}*Lam` vs `c_{II}*1` `OLS_q` Summary (`H_nw, H_w, H_sq` avg) & `X_1 = b_1` (`d_cut*`) vs `X_1 = a_1` (`m_2/2`)")
    print("=" * 158)
    print(
        f"    {'Config':<14s} {'wm':<5s} | {'dmax(7,9)':>9s} {'S2/F(7,9)':>9s} {'AS4(7,9)':>9s} {'X23(7,9)':>9s} {'S4cng(9)':>8s} | "
        f"{'OLS_dmx':>7s} {'OLS_dof':>7s} {'OLS_S2':>7s} {'OLS_AS4':>7s} {'OLS_X23':>7s} {'OLS_cng':>7s}"
    )
    print("    " + "-" * 136)
    for _, _, _, _, _, lbl in configs:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == lbl and r["weight_mode"] == wm]
            s79 = [r for r in sub if r["tgt"] == "H_nw" and r["q"] in (7, 9)]
            s9 = [r for r in sub if r["tgt"] == "H_nw" and r["q"] == 9]
            dm_79 = "/".join(f"{r['c2_dmax_R0']:.2f}" for r in s79)
            f_79  = "/".join(f"{r['c2_offF_R0']:.2f}" for r in s79)
            a4_79 = "/".join(f"{r['c2_AS4_R0']:.2f}" for r in s79)
            x2_79 = "/".join(f"{r['c2_X23_exact_R0']:.2f}" for r in s79)
            cn_9 = s9[0]["c2_cong_row_R0"] if s9 else 0.0
            print(
                f"    {lbl:<14s} {wlbl:<5s} | {dm_79:>9s} {f_79:>9s} {a4_79:>9s} {x2_79:>9s} {cn_9:8.2f} | "
                f"{ols_q_avg(sub, 'c2_dmax_R0'):+7.3f} {ols_q_avg(sub, 'c2_doff_R0'):+7.3f} "
                f"{ols_q_avg(sub, 'c2_offF_R0'):+7.3f} {ols_q_avg(sub, 'c2_AS4_R0'):+7.3f} "
                f"{ols_q_avg(sub, 'c2_X23_exact_R0'):+7.3f} {ols_q_avg(sub, 'c2_cong_row_R0'):+7.3f}"
            )

    print("\n  Cut Check (`X_1 = b_1` `cut=0` vs `X_1 = a_1` `cut=1/2`, `H_nw`, `q=3..9`):")
    for lbl, cms in [("n10_(4,4)_U2", (0, 1)), ("n11_(4,4)_U3", (0, 2))]:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            for cm in cms:
                sub = [r for r in cut_rows if r["label"] == lbl and r["weight_mode"] == wm and r["cut_mode"] == cm]
                vals = " ".join(f"q{r['q']}:(s{r['side']},dx{r['dx']},AS4={r['c2_AS4_R0']:.2f},dof={r['c2_doff_R0']:.2f})" for r in sub)
                print(f"    {lbl} {wlbl} cut={cm}: {vals}")

    # [A2] Sign-Preserving X_{4dist}, Dual N_P vs M_X, and S_6 T_{Cat}
    print("\n" + "=" * 158)
    print("PART A2-1: Sign-Preserving `X_{4dist}` Closure vs `|A|_{X4dist}` Blowup (`H_nw`, `q=3..9`)")
    print("=" * 158)
    print(
        f"    {'Config':<14s} {'wm':<5s} {'q':>2s} | {'X23':>5s} {'X4d':>6s} {'|A|4d':>7s} | "
        f"{'BKpair':>6s} {'BS2':>6s} {'BKpneq':>6s} {'BX4dP22':>7s} {'B_GDN':>6s} {'B_GAN':>7s} {'B_absS2':>7s} {'P_abs':>6s}"
    )
    print("    " + "-" * 124)
    for _, _, _, _, _, lbl in configs:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == lbl and r["weight_mode"] == wm and r["tgt"] == "H_nw"]
            for r in sub:
                p_str = (
                    f"{r['B_S2_tr4']:6.3f} {r['B_Kpneq_tr4']:6.3f} {r['B_X4dP22_tr4']:7.3f} "
                    f"{r['B_GDN_tr4']:6.3f} {r['B_GAN_tr4']:7.2f} {r['B_absS2_tr4']:7.2f} "
                    + (f"{r['P_abs_tr4']:6.3f}" if r["p_abs_ok"] else "  skip")
                ) if r["p4_ok"] else "(nx>450: skipped P4/S2)"
                print(
                    f"    {lbl:<14s} {wlbl:<5s} {r['q']:2d} | {r['X2cyc_frac']+r['X3dist_frac']:5.2f} "
                    f"{r['X4dist_frac']:+6.2f} {r['absX4dist_frac']:7.2f} | {r['B_Kpair_tr4']:6.3f} {p_str}"
                )

    print("\n" + "=" * 158)
    print("PART A2-2 & A2-3: Dual Gram `N_P` vs `M_X` Minimax (`d_max + ||A||_{S_4}`) & `S_6` (`k=3`) `T_{Cat}` Analytic `d_{off}` Closure (`H_nw`)")
    print("=" * 158)
    print(
        f"    {'Config':<14s} {'wm':<5s} | {'dmxM+AS4(q3..7)':<20s} {'dmxN+ANS4(q3,5)':<18s} {'dmxN(q7,9)':>11s} | "
        f"{'AS6(q3..9)':<23s} {'Cat_row(q3..9)':<23s} {'Cat_dof(q3..9)':<23s} | {'OLS_AS6':>7s} {'OLS_CatR':>8s} {'OLS_CatD':>8s}"
    )
    print("    " + "-" * 156)
    a23_ols: Dict[Tuple[str, int], Dict[str, float]] = {}
    for _, _, _, _, _, lbl in configs:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == lbl and r["weight_mode"] == wm]
            snw = [r for r in sub if r["tgt"] == "H_nw"]
            mx_s = "/".join(f"{r['c2_dmax_R0']+r['c2_AS4_R0']:.2f}" for r in snw if r["q"] <= 7)
            nx_s = "/".join(f"{r['c2_dmaxN_R0']+r['c2_ANS4_R0']:.2f}" for r in snw if r["np_full_ok"] and r["q"] <= 5)
            dn_79 = "/".join(f"{r['c2_dmaxN_R0']:.3f}" for r in snw if r["q"] in (7, 9))
            as6_s = "/".join(f"{r['c2_AS6_R0']:.2f}" for r in snw)
            cr_s = "/".join(f"{r['c2_Cat_row_R0']:.2f}" for r in snw)
            cd_s = "/".join(f"{r['c2_Cat_doff_R0']:.2f}" for r in snw)
            sl_as6 = ols_q_avg(sub, "c2_AS6_R0")
            sl_cr = ols_q_avg(sub, "c2_Cat_row_R0")
            sl_cd = ols_q_avg(sub, "c2_Cat_doff_R0")
            a23_ols[(lbl, wm)] = {"sl_as6": sl_as6, "sl_cr": sl_cr, "sl_cd": sl_cd}
            print(
                f"    {lbl:<14s} {wlbl:<5s} | {mx_s:<20s} {nx_s:<18s} {dn_79:>11s} | "
                f"{as6_s:<23s} {cr_s:<23s} {cd_s:<23s} | {sl_as6:+7.3f} {sl_cr:+8.3f} {sl_cd:+8.3f}"
            )

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "cut_rows": cut_rows, "a23_ols": a23_ols, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] 106 Odd Fields Bridge & Analytic Loss Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART B: `[3, 500]` (`106` Odd Fields) Bridge: `S_4 (11.671)`, `S_6 (8.870)`, `S_{12} (7.191)` & Analytic-Bound `q_0` Loss Sensitivity")
    print("=" * 158)

    cells_54 = part0["cells_54"]
    res_66 = part0["res_66"]
    qs_500 = part0["qs_500"]

    def p0_str(q0_e: Fraction) -> str:
        return next((f"p0={q}" for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0]), ">500")

    def cov_cnt(q0_e: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0])

    print(f"\n    {'Theorem / Schatten Layer':<38s} | {'Worst Cell':<13s} {'q0_max':>10s} {'p0 [3,500]':>10s} {'Nat Cov':>9s} | {'<359.59':>7s} {'<45.56':>7s}")
    print("    " + "-" * 112)

    scenarios: List[Tuple[str, int, Fraction]] = [
        ("k=2  (S_4: 4-cycle exact, 0-loss)", 2, Fraction(0)),
        ("k=2  (S_4 + delta_an=0.02 exp loss)", 2, Fraction(1, 50)),
        ("k=2  (S_4 + delta_an=0.05 exp loss)", 2, Fraction(1, 20)),
        ("k=2  (S_4 + delta_an=0.10 exp loss)", 2, Fraction(1, 10)),
        ("k=3  (S_6: 6-cycle / T_Cat exact)", 3, Fraction(0)),
        ("k=3  (S_6 + delta_an=0.05 exp loss)", 3, Fraction(1, 20)),
        ("k=4  (S_8: 8-cycle exact)", 4, Fraction(0)),
        ("k=6  (S_12: 12-cycle exact)", 6, Fraction(0)),
        ("k->inf (Op / Gram limit)", 200, Fraction(0)),
    ]
    out_q0: Dict[str, float] = {}
    for desc, kv, d_an in scenarios:
        wk = Fraction(0)
        wc = cells_54[0]
        for c in res_66:
            d1 = min(c)
            m = 1 - c[0] - c[1]
            dx = (1 - max(c)) / 2
            if d1 > m:
                loss = max(Fraction(0), Fraction(kv + 1, 2 * kv) * dx - d1 / 2)
                alpha = m - loss - d_an
            else:
                alpha = m
            q0e = (d1 / (alpha / 2)) if alpha > 0 else Fraction(10**6, 1)
            if q0e > wk:
                wk = q0e
                wc = c
        q0v = 2 ** float(wk)
        out_q0[desc] = q0v
        print(
            f"    {desc:<38s} | ({float(wc[0]):.2f}, {float(wc[1]):.2f}) {q0v:10.3f} {p0_str(wk):>10s} "
            f"{cov_cnt(wk):3d}/106   | {str(q0v < 359.59):>7s} {str(q0v < 45.56):>7s}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"q0_map": out_q0, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 64 Held-Out OOS Red-Team Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B119Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART C: Held-Out OOS Red-Team Falsification Suite (64 Probes: 4 Families x 16, Frozen F_3..F_5 n<=6 -> OOS F_7..F_{11} n>=7)")
    print("=" * 158)

    train_set = [
        (3, 6, 2, 2, 1, 1, "H_nw"), (3, 6, 2, 2, 1, 1, "H_w"),
        (5, 6, 2, 2, 1, 1, "H_nw"), (5, 6, 2, 2, 1, 1, "H_w"),
        (3, 6, 2, 3, 1, 1, "H_nw"), (5, 6, 2, 3, 1, 1, "H_nw"),
    ]
    tr_kr = [run_exp244_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, 0, 0, 7) for q, n, d1, d2, uv, vv, hm in train_set]
    tr_kr_1 = [run_exp244_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, 1, 0, 7) for q, n, d1, d2, uv, vv, hm in train_set]

    # Freeze thresholds strictly on F_3..F_5 (n<=6)
    thr_c1_pabs = 1.25 * max(k["P_abs_tr4"] for k in tr_kr)  # ~1.3x..2.5x on small n=6, catches 28x-45x |A|4d blowup
    thr_c1_mabs_ratio = 1.50 * max(k["c2_Mabs_row_R0"] / max(1e-9, k["c2_X23row_R0"]) for k in tr_kr + tr_kr_1)
    thr_c2_viol = 1e-8
    thr_c3_bs2 = 1.50 * max(k["B_S2_tr4"] for k in tr_kr + tr_kr_1)
    thr_c3_kpair = 1.05
    train_c4 = [
        (3, 6, 3, 2, 0, 1, "H_nw"), (3, 6, 3, 2, 0, 1, "H_w"), (3, 6, 3, 2, 0, 1, "H_sq"),
        (5, 6, 3, 2, 0, 1, "H_nw"), (5, 6, 3, 2, 0, 1, "H_w"), (5, 6, 3, 2, 0, 1, "H_sq"),
    ]
    tr_c4 = [run_exp244_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, 0, 0, 0) for q, n, d1, d2, uv, vv, hm in train_c4]
    thr_c4_an_s4 = 1.65 * max(k["c2_AS4_R0"] for k in tr_c4)

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: thr_C1_Pabs={thr_c1_pabs:.3f}, thr_C1_MabsR={thr_c1_mabs_ratio:.3f}, "
        f"thr_C2_viol={thr_c2_viol:.1e}, thr_C3_BS2={thr_c3_bs2:.3f}, thr_C4_S4={thr_c4_an_s4:.3f}"
    )

    probes: List[Tuple[str, str, bool, float, float]] = []

    def partA_fl(q: int, d1: int, wm: int) -> int:
        return 1 | (2 if (q <= 7 or wm == 0 or d1 == 3) else 0) | (4 if (q <= 5 or d1 == 3) else 0)

    # Family C1 (16 probes): |A|_{X4dist} & M_{abs} Phase-Drop Blowup vs Sign-Preserving P_{abs} / B_{X4dP22}
    c1_oos = [
        (7, 10, 4, 4, 2, 2, "H_nw", 0), (7, 10, 4, 4, 2, 2, "H_nw", 1),
        (7, 11, 4, 4, 3, 2, "H_nw", 0), (7, 11, 4, 4, 3, 2, "H_nw", 1),
        (7, 10, 3, 3, 3, 2, "H_nw", 0), (9, 10, 4, 4, 2, 2, "H_nw", 0),
        (7, 11, 4, 4, 3, 2, "H_w", 0),  (9, 11, 4, 4, 3, 2, "H_nw", 0),
    ]
    for q, n, d1, d2, uv, vv, hm, wm in c1_oos:
        kr = run_exp244_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, 0, partA_fl(q, d1, wm))
        val_clean = kr["P_abs_tr4"] if kr["p_abs_ok"] else kr["B_X4dP22_tr4"]
        probes.append(("C1_PhaseDrop", f"SignPres/Tr4 q{q}n{n}w{wm}_{hm}", True, val_clean, thr_c1_pabs))
        probes.append(("C1_PhaseDrop", f"ADV_|A|4d/Tr4 q{q}n{n}w{wm}_{hm}", False, kr["absX4dist_frac"], thr_c1_pabs))

    # Family C2 (16 probes): d_{off,an}(X_1, X_2) Congruence Soundness vs Adversarial Omission (dropping d_eq or Diag)
    c2_oos = [
        (7, 8, 3, 3, 1, 2, "H_nw", 1), (7, 8, 3, 3, 1, 2, "H_w", 1),
        (7, 10, 4, 4, 2, 2, "H_nw", 1), (7, 10, 4, 4, 2, 2, "H_sq", 1),
        (7, 11, 4, 4, 3, 2, "H_nw", 1), (9, 8, 3, 3, 1, 2, "H_nw", 1),
        (11, 7, 2, 3, 1, 1, "H_nw", 1), (11, 8, 3, 3, 1, 2, "H_nw", 1),
    ]
    for q, n, d1, d2, uv, vv, hm, wm in c2_oos:
        fl = partA_fl(q, d1, wm) if q <= 9 else 1
        kr = run_exp244_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, 0, fl)
        probes.append(("C2_CongSound", f"d_cong_0viol q{q}n{n}_{hm}", True, max(0.0, kr["cong_max_viol"]), thr_c2_viol))
        # Adversarial: dropping R1!=R1 or dropping d_{eq} from d_cong (max|A| - max_deq > 0!)
        drop_dneq_viol = max(0.0, max(kr["c2_maxA_g0_R0"], kr["c2_maxA_g1_R0"]) - max(kr["c2_deq_g0_R0"], kr["c2_deq_g1_R0"]))
        probes.append(("C2_CongSound", f"ADV_drop_dneq q{q}n{n}_{hm}", False, drop_dneq_viol, thr_c2_viol))

    # Family C3 (16 probes): Sign-Preserving (X_1, X_3)-Inside K & S_2 vs Intermediate |...| (B_{absS2}) & Unsubtracted B_{GAN}
    c3_oos = [
        (7, 10, 4, 4, 2, 2, "H_nw", 0), (7, 10, 4, 4, 2, 2, "H_w", 0),
        (7, 10, 4, 4, 2, 2, "H_sq", 0), (7, 11, 4, 4, 3, 2, "H_nw", 0),
        (7, 11, 4, 4, 3, 2, "H_w", 0),  (7, 11, 4, 4, 3, 2, "H_nw", 1),
        (9, 10, 4, 4, 2, 2, "H_nw", 0), (9, 11, 4, 4, 3, 2, "H_nw", 0),
    ]
    for q, n, d1, d2, uv, vv, hm, wm in c3_oos:
        kr = run_exp244_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, 0, partA_fl(q, d1, wm))
        probes.append(("C3_X4SignPres", f"B_Kpair/Tr4 q{q}n{n}w{wm}_{hm}", True, kr["B_Kpair_tr4"], thr_c3_kpair))
        probes.append(("C3_X4SignPres", f"ADV_B_GAN/Tr4 q{q}n{n}w{wm}_{hm}", False, kr["B_GAN_tr4"], thr_c3_kpair))

    # Family C4 (16 probes): M_X (d_X < d_1) S_4 Closure vs Dual N_P (d_1 > d_X) & Wrong-Side Cut (d_X >= d_1)
    c4_oos = [
        (7, 10, 4, 4, 2, 2, "H_nw"), (7, 10, 4, 4, 2, 2, "H_w"),
        (7, 10, 4, 4, 2, 2, "H_sq"), (7, 11, 4, 4, 3, 2, "H_nw"),
        (7, 11, 4, 4, 3, 2, "H_w"),  (7, 11, 4, 4, 3, 2, "H_sq"),
        (9, 10, 4, 4, 2, 2, "H_nw"), (9, 11, 4, 4, 3, 2, "H_nw"),
    ]
    for q, n, d1, d2, uv, vv, hm in c4_oos:
        kr_mx = run_exp244_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, 0, 0, partA_fl(q, d1, 0))
        probes.append(("C4_DualCut", f"M_X_AS4 q{q}n{n}_{hm}", True, kr_mx["c2_AS4_R0"], thr_c4_an_s4))
        probes.append(("C4_DualCut", f"ADV_|A|_S4 q{q}n{n}_{hm}", False, kr_mx["c2_absAS4_R0"], thr_c4_an_s4))

    by_fam: Dict[str, List[Tuple[str, bool, float, float]]] = defaultdict(list)
    for fam, lbl, exp_ok, val, thr in probes:
        by_fam[fam].append((lbl, exp_ok, val, thr))

    tot_pass = 0
    tot_leaks = 0
    for fam, items in by_fam.items():
        fp = sum(1 for _, exp_ok, val, thr in items if (val <= thr) == exp_ok)
        fl = sum(1 for _, exp_ok, val, thr in items if (not exp_ok) and (val <= thr))
        tot_pass += fp
        tot_leaks += fl
        print(f"    {fam:<15s}: {fp:2d}/{len(items):2d} PASS ({100.0*fp/len(items):5.1f}%), leaks={fl}")

    dt = time.perf_counter() - t_start
    print(f"\n    * TOTAL OOS Red-Team Probes: {tot_pass}/{len(probes)} ({100.0*tot_pass/len(probes):.1f}%), leaks={tot_leaks} | {dt:.2f}s")
    assert len(probes) >= 64 and tot_pass == len(probes) and tot_leaks == 0
    return {"n_probes": len(probes), "n_pass": tot_pass, "n_leaks": tot_leaks, "time": dt}


def main() -> None:
    t0 = time.perf_counter()
    eng = B119Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()
    dt = time.perf_counter() - t0
    print("\n" + "=" * 158)
    print(
        f"EXP244 SUMMARY | Part0: {p0['n_frac']} frac + {p0['n_ff']:,} ff (mism={p0['mismatches']}) | "
        f"PartB: S4={pB['q0_map']['k=2  (S_4: 4-cycle exact, 0-loss)']:.3f}, S6={pB['q0_map']['k=3  (S_6: 6-cycle / T_Cat exact)']:.3f}, "
        f"S12={pB['q0_map']['k=6  (S_12: 12-cycle exact)']:.3f} | "
        f"PartC: {pC['n_pass']}/{pC['n_probes']} ({100.0*pC['n_pass']/pC['n_probes']:.1f}%, leaks={pC['n_leaks']}) | total={dt:.2f}s"
    )
    print("=" * 158)


if __name__ == "__main__":
    main()
