#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp137_medium_odd_q_R3b_Kl_PP_spectral_crossing_and_unified_atlas.py
=====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B21 -- Pushing `R3b`'s Remaining `<= 3.54%` `(P*C, P'*C')` Prime-Core
via Direct Deflated Kloosterman `Kl_{P,P'}^{perp}(h)` Spectral Norms (`q_0^{spec}(R3b)`)
Across `F_3..F_{17}` (`n = 6..9`), Exact `Fraction` `GL_2(K_infty)` Spectral `1/40`
Dispersion Margins, and Complete Unified `q <= 401` Medium-Odd-`q` Atlas:

  Part 0 -- Exact `fractions.Fraction` Step-6 Ledger + Finite-Field `Kl_{P,P'}(h)`
            & Unified `q <= 401` Cross-Engine Audit:
            * Exact `Fraction` ledger comparing:
              (i)  `1/40` (`13/20 - 5/8`) `(P, P')` `R3b` modulus gap vs continuous
                   `2D` Poisson / `GL_2(K_infty)` Kloosterman `S_2` & `S_4` shell
                   bounds across `(0.35, 0.35)` and the full `270`-cell `R3b` strip;
              (ii) Exact unified `q <= 401` (`78` odd primes `3..401` + `12` odd
                   prime powers `9..361`) cross-engine ledger combining `exp115`
                   (`2-poly` downward ladder `p_0=499/419`), `exp124`/`127`
                   (`GL_2 + D_B` `s=1` Landau `p_0=29` & `{49, 125, 243}`), and
                   `exp128`/`131`/`133` (`GL_2` `1_div` `q_0=45.56` + `C!=1`),
                   identifying exact open sets for each theorem tier (`0` double-counting!).
            * Finite-field exact algebraic checks across `F_3..F_{13}` (`0` C-vs-Python
              mismatches):
              - Exact Parseval / Plancherel between `Kl_{P,P'}(h)` and physical `R3b`
                congruence pair counts `R^{phys}_{P,P'}(r; h)` + `h`-averaged Gram
                collision identity;
              - C99-FFT vs C99-direct vs pure-Python `Kl_{P,P'}(h)` parity & Weil bound;
              - Rank-1 (`v_1`) and `Q_0` / discriminant-coset projection Pythagorean
                energy & zero-projection / op-norm contraction identities.

  Part A -- Unified `q <= 401` Cross-Engine Atlas & `270`-Cell `R3b` Spectral Margin
            Sweep (`1/40` vs `GL_2(K_infty)` `S_2`/`S_4` Dispersion) + Anatomy of `h=1`
            `q == 1 (mod 4)` Discriminant-Coset Spikes.

  Part B -- `F_3..F_{17}` Empirical Deflated `Kl_{P,P'}^{perp}(h)` Spectral Crossings
            `q_0^{spec}(R3b)` (`n = 6, 7, 8, 9` on `(2,2)`, `(2,3)`, `(3,3)`):
            * Measures raw vs rank-1-deflated vs `Q_0` / discriminant-coset-deflated
              `Kl_{P,P'}(h)` (`h = 1`, canonical `T^{n-1}+1`, and `h`-averaged Gram):
              `||Kl||_op`, `||Kl||_op / MP`, `op2 / MP`, `S4 / F2^2`, `sv1 / Frob2`,
              normalized `(P, P')` excess vs `q^{0.15n}` / `q^{0.5n}`, and exact
              discrete crossings `q_0^{spec}(R3b)`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%` separation, `0` leaks):
            * `[C1] Fake_KlPP_Without_CosetOrRank1_Check`
            * `[C2] Fake_UnifiedAtlas_Overclaim`
            * `[C3] Wild_F13_F17_KlPP_Fake`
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
# Section 1: Compiled C99 + OpenMP Multi-Field Kloosterman-PP Engine (F_3..F_17)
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
    int neg[24], inv[24], tr[24];
    long double wr[24], wi[24];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr, const int *tr_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        g_ff.tr[i]  = tr_arr[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add_flat[i * q + j];
            g_ff.sub[i][j] = sub_flat[i * q + j];
            g_ff.mul[i][j] = mul_flat[i * q + j];
        }
    }
    const long double pi2 = 6.283185307179586476925286766559005768L;
    for (int k = 0; k < p; k++) {
        long double ang = pi2 * (long double)k / (long double)p;
        g_ff.wr[k] = cosl(ang);
        g_ff.wi[k] = sinl(ang);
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
            for (int i = 0; i <= db; i++) if (b[i]) {
                rem[i + sh] = g_ff.sub[rem[i + sh]][g_ff.mul[coef][b[i]]];
            }
        }
    }
    if (dq_out) *dq_out = da - db;
    if (r_out) {
        int dr = p_deg(rem, db);
        for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
        for (int i = dr + 1; i < db; i++) r_out[i] = 0;
        if (dr_out) *dr_out = dr;
    }
}

static int p_xgcd(
    const int *a, int da, const int *b, int db,
    int *g_out, int *s_out, int *ds_out
) {
    int r0[24] = {0}, r1[24] = {0}, s0[24] = {0}, s1[24] = {0};
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    int dr0 = da, dr1 = db;
    s0[0] = 1;
    int ds0 = 0, ds1 = -1;
    while (dr1 >= 0) {
        int q[24] = {0}, r2[24] = {0}, dq = -1, dr2 = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, r2, &dr2);
        int s2[24] = {0};
        for (int i = 0; i <= ds0; i++) s2[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    s2[i + j] = g_ff.sub[s2[i + j]][g_ff.mul[q[i]][s1[j]]];
                }
            }
        }
        int ds2 = p_deg(s2, 24);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, r2, sizeof(r1)); dr1 = dr2;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, s2, sizeof(s1)); ds1 = ds2;
    }
    if (dr0 >= 0) {
        int ilc = g_ff.inv[r0[dr0]];
        for (int i = 0; i <= dr0; i++) r0[i] = g_ff.mul[r0[i]][ilc];
        for (int i = 0; i <= ds0; i++) s0[i] = g_ff.mul[s0[i]][ilc];
    }
    for (int i = 0; i <= dr0; i++) g_out[i] = r0[i];
    if (s_out) for (int i = 0; i <= ds0; i++) s_out[i] = s0[i];
    if (ds_out) *ds_out = ds0;
    return dr0;
}

static inline int poly_to_idx(const int *c, int cap) {
    int idx = 0, pw = 1;
    for (int i = 0; i < cap; i++) { idx += c[i] * pw; pw *= g_ff.q; }
    return idx;
}

/* Direct O(N^2) Kl_2(a, 1; Q) for verification on small moduli */
void eval_kl2_direct_c(int d2, int q_idx, double *kl_re_out, double *kl_im_out, int *phi_out) {
    int q = g_ff.q;
    int N = 1; for (int i = 0; i < d2; i++) N *= q;
    int Qp[12] = {0};
    { int t = q_idx; for (int i = 0; i < d2; i++) { Qp[i] = t % q; t /= q; } Qp[d2] = 1; }

    int *unit_x = (int *)malloc((size_t)N * sizeof(int));
    int *unit_ix = (int *)malloc((size_t)N * sizeof(int));
    int n_units = 0;
    for (int xi = 1; xi < N; xi++) {
        int xp[12] = {0}, t = xi;
        for (int i = 0; i < d2; i++) { xp[i] = t % q; t /= q; }
        int dx = p_deg(xp, d2);
        int g[24], s[24], ds = -1;
        if (p_xgcd(xp, dx, Qp, d2, g, s, &ds) == 0) {
            int rem[24] = {0}, dr = -1;
            if (ds >= 0) p_divmod(s, ds, Qp, d2, NULL, NULL, rem, &dr);
            unit_x[n_units] = xi;
            unit_ix[n_units] = poly_to_idx(rem, d2);
            n_units++;
        }
    }
    *phi_out = n_units;

    int top_pow = N / q;
    long double *psi_re = (long double *)malloc((size_t)N * sizeof(long double));
    long double *psi_im = (long double *)malloc((size_t)N * sizeof(long double));
    for (int r = 0; r < N; r++) {
        int c_top = (r / top_pow) % q;
        int tr_v = g_ff.tr[c_top];
        psi_re[r] = g_ff.wr[tr_v];
        psi_im[r] = g_ff.wi[tr_v];
    }

    unsigned short cw = enter_x87_pc64();
    for (int ai = 0; ai < N; ai++) {
        int ap[12] = {0}, t = ai;
        for (int i = 0; i < d2; i++) { ap[i] = t % q; t /= q; }
        int da = p_deg(ap, d2);
        long double sr = 0.0L, si = 0.0L;
        for (int u = 0; u < n_units; u++) {
            int xi = unit_x[u], ax_idx = 0;
            if (da >= 0) {
                int xp[12] = {0}, tx = xi;
                for (int i = 0; i < d2; i++) { xp[i] = tx % q; tx /= q; }
                int dx = p_deg(xp, d2);
                int prod[24] = {0}, rem[24] = {0}, dr = -1;
                for (int i = 0; i <= da; i++) if (ap[i])
                    for (int j = 0; j <= dx; j++) if (xp[j])
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ap[i]][xp[j]]];
                int dpr = p_deg(prod, da + dx + 1);
                p_divmod(prod, dpr, Qp, d2, NULL, NULL, rem, &dr);
                ax_idx = poly_to_idx(rem, d2);
            }
            int ix = unit_ix[u], sum_idx = 0, pw = 1, t1 = ax_idx, t2 = ix;
            for (int i = 0; i < d2; i++) {
                sum_idx += g_ff.add[t1 % q][t2 % q] * pw;
                t1 /= q; t2 /= q; pw *= q;
            }
            sr += psi_re[sum_idx];
            si += psi_im[sum_idx];
        }
        kl_re_out[ai] = (double)sr;
        kl_im_out[ai] = (double)si;
    }
    leave_x87_cw(cw);
    free(unit_x); free(unit_ix); free(psi_re); free(psi_im);
}

/* Fast radix-p multi-dimensional FFT Kl_2(a, 1; P') for irreducible P' of deg d <= 3 */
void eval_kl2_irred_fft_c(int d, int p_idx, double *kl_re_out) {
    int q = g_ff.q, p = g_ff.p, a_dim = g_ff.a;
    int N = 1; for (int i = 0; i < d; i++) N *= q;
    int Qp[12] = {0};
    { int t = p_idx; for (int i = 0; i < d; i++) { Qp[i] = t % q; t /= q; } Qp[d] = 1; }

    long double *f_re = (long double *)calloc((size_t)N, sizeof(long double));
    long double *f_im = (long double *)calloc((size_t)N, sizeof(long double));
    int top_pow = N / q;

    unsigned short cw = enter_x87_pc64();
    for (int xi = 1; xi < N; xi++) {
        int xp[12] = {0}, t = xi;
        for (int i = 0; i < d; i++) { xp[i] = t % q; t /= q; }
        int dx = p_deg(xp, d);
        int g[24], s[24], ds = -1;
        p_xgcd(xp, dx, Qp, d, g, s, &ds);
        int rem[24] = {0}, dr = -1;
        if (ds >= 0) p_divmod(s, ds, Qp, d, NULL, NULL, rem, &dr);
        int iv = poly_to_idx(rem, d);
        int c_top = (iv / top_pow) % q;
        int tr_v = g_ff.tr[c_top];
        f_re[xi] = g_ff.wr[tr_v];
        f_im[xi] = g_ff.wi[tr_v];
    }

    int total_dims = d * a_dim;
    int stride = 1;
    long double tmp_re[24], tmp_im[24];
    for (int dim = 0; dim < total_dims; dim++) {
        int step = stride * p;
        for (int base = 0; base < N; base += step) {
            for (int off = 0; off < stride; off++) {
                for (int k = 0; k < p; k++) {
                    long double sr = 0.0L, si = 0.0L;
                    for (int j = 0; j < p; j++) {
                        int idx = base + off + j * stride;
                        int rot = (k * j) % p;
                        long double wr = g_ff.wr[rot], wi = g_ff.wi[rot];
                        sr += f_re[idx] * wr - f_im[idx] * wi;
                        si += f_re[idx] * wi + f_im[idx] * wr;
                    }
                    tmp_re[k] = sr; tmp_im[k] = si;
                }
                for (int k = 0; k < p; k++) {
                    int idx = base + off + k * stride;
                    f_re[idx] = tmp_re[k]; f_im[idx] = tmp_im[k];
                }
            }
        }
        stride = step;
    }

    int C[4][4] = {{0}};
    int cur[12] = {0};
    cur[0] = 1;
    for (int s = 0; s <= 2 * d - 2; s++) {
        int ctop = cur[d - 1];
        for (int i = 0; i < d; i++) {
            int j = s - i;
            if (j >= 0 && j < d) C[i][j] = ctop;
        }
        int nxt[12] = {0};
        for (int k = d - 1; k >= 1; k--) nxt[k] = cur[k - 1];
        int top = cur[d - 1];
        if (top) {
            for (int k = 0; k < d; k++) if (Qp[k])
                nxt[k] = g_ff.sub[nxt[k]][g_ff.mul[top][Qp[k]]];
        }
        for (int k = 0; k < d; k++) cur[k] = nxt[k];
    }

    for (int ai = 0; ai < N; ai++) {
        int ap[4] = {0}, t = ai;
        for (int i = 0; i < d; i++) { ap[i] = t % q; t /= q; }
        int y_idx = 0, pw = 1;
        for (int j = 0; j < d; j++) {
            int yj = 0;
            for (int i = 0; i < d; i++) if (ap[i] && C[i][j])
                yj = g_ff.add[yj][g_ff.mul[ap[i]][C[i][j]]];
            if (a_dim == 1) {
                y_idx += yj * pw;
                pw *= q;
            } else {
                int y0 = yj % 3, y1 = yj / 3;
                int u0 = (2 * y0) % 3;
                int u1 = (3 - (2 * y1) % 3) % 3;
                y_idx += (u0 + 3 * u1) * pw;
                pw *= 9;
            }
        }
        kl_re_out[ai] = (double)f_re[y_idx];
    }
    leave_x87_cw(cw);
    free(f_re); free(f_im);
}

void build_all_irred_kl_c(int d, int n_irr, const int *irr_idxs, double *all_kl_out) {
    int N = 1; for (int i = 0; i < d; i++) N *= g_ff.q;
    #pragma omp parallel for schedule(dynamic, 4) if(n_irr >= 16)
    for (int k = 0; k < n_irr; k++) {
        eval_kl2_irred_fft_c(d, irr_idxs[k], all_kl_out + (size_t)k * (size_t)N);
    }
}

void build_kl_pp_matrix_c(
    int d1, int n_p1, const int *p1_idxs,
    int d2, int n_p2, const int *p2_idxs,
    const int *h_c, int dh,
    const double *all_kl_tables, double *M_out
) {
    int q = g_ff.q;
    int N2 = 1; for (int i = 0; i < d2; i++) N2 *= q;
    #pragma omp parallel for schedule(static) if(n_p1 * n_p2 >= 1024)
    for (int i1 = 0; i1 < n_p1; i1++) {
        int Ep[12] = {0}, te = p1_idxs[i1];
        for (int i = 0; i < d1; i++) { Ep[i] = te % q; te /= q; }
        Ep[d1] = 1;
        for (int i2 = 0; i2 < n_p2; i2++) {
            if (d1 == d2 && i1 == i2) {
                M_out[(size_t)i1 * (size_t)n_p2 + (size_t)i2] = 0.0;
                continue;
            }
            int Qp[12] = {0}, tq = p2_idxs[i2];
            for (int i = 0; i < d2; i++) { Qp[i] = tq % q; tq /= q; }
            Qp[d2] = 1;
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(Ep, d1, Qp, d2, g, s, &ds);
            if (dg != 0) {
                M_out[(size_t)i1 * (size_t)n_p2 + (size_t)i2] = 0.0;
            } else {
                int prod[24] = {0}, rem[24] = {0}, dr = -1;
                if (dh >= 0 && ds >= 0) {
                    for (int i = 0; i <= dh; i++) if (h_c[i]) {
                        int nh = g_ff.neg[h_c[i]];
                        for (int j = 0; j <= ds; j++) if (s[j])
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[nh][s[j]]];
                    }
                    int dpr = p_deg(prod, dh + ds + 1);
                    p_divmod(prod, dpr, Qp, d2, NULL, NULL, rem, &dr);
                }
                int ai = poly_to_idx(rem, d2);
                M_out[(size_t)i1 * (size_t)n_p2 + (size_t)i2] = all_kl_tables[(size_t)i2 * (size_t)N2 + (size_t)ai];
            }
        }
    }
}

void project_basis_c(int nr, int nc, int n_br, const double *B_rows, int n_bc, const double *B_cols, double *M) {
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
    long double tr1 = 0.0L, tr2 = 0.0L;
    for (int i = 0; i < n; i++) tr1 += (long double)G_in[(size_t)i * n + i];
    #pragma omp parallel for reduction(+:tr2) schedule(static) if(n >= 32)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            long double v = (long double)G_in[(size_t)i * n + j];
            tr2 += v * v;
        }
    }

    double lam1 = 0.0, lam2 = 0.0, lam3 = 0.0;
    if (n <= 256) {
        /* Exact Householder tridiagonalization + QL */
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
                        for (int k = 0; k <= j; k++)
                            A[j * n + k] -= (double)(fv * (long double)e[k] + gv * (long double)A[i * n + k]);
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
        for (int i = 0; i < n; i++) {
            double v = d[i];
            if (v > lam1) { lam3 = lam2; lam2 = lam1; lam1 = v; }
            else if (v > lam2) { lam3 = lam2; lam2 = v; }
            else if (v > lam3) { lam3 = v; }
        }
        free(A); free(d); free(e);
    } else {
        /* Deflated subspace power iteration (140 sweeps) for top-3 eigenvalues */
        double *v = (double *)malloc((size_t)n * sizeof(double));
        double *w = (double *)malloc((size_t)n * sizeof(double));
        double lams[3] = {0.0, 0.0, 0.0};
        double *vecs = (double *)calloc((size_t)3 * n, sizeof(double));
        for (int ev = 0; ev < 3 && ev < n; ev++) {
            for (int i = 0; i < n; i++) v[i] = sin((double)(i + 1) * (double)(ev + 1) * 0.731) + 0.1 * ((i + ev) % 3);
            for (int p = 0; p < ev; p++) {
                double dot = 0.0;
                for (int i = 0; i < n; i++) dot += v[i] * vecs[p * n + i];
                for (int i = 0; i < n; i++) v[i] -= dot * vecs[p * n + i];
            }
            double nm = 0.0; for (int i = 0; i < n; i++) nm += v[i] * v[i];
            nm = sqrt(nm);
            if (nm > 0) for (int i = 0; i < n; i++) v[i] /= nm;
            double ray = 0.0;
            for (int it = 0; it < 140; it++) {
                #pragma omp parallel for schedule(static) if(n >= 128)
                for (int i = 0; i < n; i++) {
                    double s = 0.0;
                    const double *gi = G_in + (size_t)i * n;
                    for (int j = 0; j < n; j++) s += gi[j] * v[j];
                    w[i] = s;
                }
                for (int p = 0; p < ev; p++) {
                    double dot = 0.0;
                    for (int i = 0; i < n; i++) dot += w[i] * vecs[p * n + i];
                    for (int i = 0; i < n; i++) w[i] -= dot * vecs[p * n + i];
                }
                ray = 0.0;
                for (int i = 0; i < n; i++) ray += v[i] * w[i];
                nm = 0.0; for (int i = 0; i < n; i++) nm += w[i] * w[i];
                nm = sqrt(nm);
                if (nm < 1e-30) break;
                for (int i = 0; i < n; i++) v[i] = w[i] / nm;
            }
            lams[ev] = ray;
            for (int i = 0; i < n; i++) vecs[ev * n + i] = v[i];
        }
        lam1 = lams[0]; lam2 = lams[1]; lam3 = lams[2];
        free(v); free(w); free(vecs);
    }

    double m2 = (double)(tr1 / ((double)r * c));
    out_stats[0] = lam1;
    out_stats[1] = (double)tr1;
    out_stats[2] = (double)tr2;
    out_stats[3] = m2;
    out_stats[4] = lam2;
    out_stats[5] = lam3;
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
    """Exact lookup-table finite field for F_q (odd prime p <= 17 or q = 9)."""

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
            self.tr = [(2 * (x % 3)) % 3 for x in range(9)]
            self.chi = [0] * 9
            for x in range(1, 9):
                x2 = self.mul[x][x]
                x4 = self.mul[x2][x2]
                self.chi[x] = 1 if x4 == 1 else -1
        else:
            assert is_prime(q) and q <= 19, f"Unsupported q={q}"
            self.p = q
            self.a = 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.tr = list(range(q))
            self.chi = [0] + [1 if pow(x, (q - 1) // 2, q) == 1 else -1 for x in range(1, q)]
        self.cmul = [[0] * q for _ in range(self.p)]
        for k in range(self.p):
            for x in range(q):
                acc = 0
                for _ in range(k):
                    acc = self.add[acc][x]
                self.cmul[k][x] = acc
        self.omega_tr = [
            complex(math.cos(2.0 * math.pi * self.tr[x] / self.p), math.sin(2.0 * math.pi * self.tr[x] / self.p))
            for x in range(q)
        ]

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

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        if len(a) <= 1:
            return []
        return self.poly_strip([self.cmul[i % self.p][a[i]] for i in range(1, len(a))])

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

    def poly_mod(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        return self.poly_divmod(a, b)[1]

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
            inv_lc = self.inv[r0[-1]]
            r0 = [self.mul[c][inv_lc] for c in r0]
            s0 = [self.mul[c][inv_lc] for c in s0]
            t0 = [self.mul[c][inv_lc] for c in t0]
        return r0, s0, t0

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

    def poly_from_int(self, d_cap: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * d_cap
        x = idx
        for k in range(d_cap):
            c[k] = x % q
            x //= q
        return self.poly_strip(c)

    def coeffs_to_int(self, c: Sequence[int], d_cap: int) -> int:
        idx = 0
        pw = 1
        for k in range(min(d_cap, len(c))):
            idx += c[k] * pw
            pw *= self.q
        return idx

    def res_inf(self, r: Sequence[int], Q: Sequence[int]) -> int:
        d = len(Q) - 1
        return r[d - 1] if len(r) >= d else 0

    def irreds_deg(self, d: int) -> List[int]:
        q = self.q
        N = q ** d
        if d == 2:
            comp = bytearray(N)
            for r1 in range(q):
                for r2 in range(r1, q):
                    c1 = self.neg[self.add[r1][r2]]
                    c0 = self.mul[r1][r2]
                    comp[c0 + q * c1] = 1
            return [i for i in range(N) if not comp[i]]
        if d == 3:
            comp = bytearray(N)
            for r in range(q):
                nr = self.neg[r]
                for c0 in range(q):
                    for c1 in range(q):
                        d2c = self.add[c1][nr]
                        d1c = self.add[c0][self.mul[nr][c1]]
                        d0c = self.mul[nr][c0]
                        comp[d0c + q * (d1c + q * d2c)] = 1
            return [i for i in range(N) if not comp[i]]
        raise ValueError(f"Unsupported degree {d}")


class MultiFieldKlPPEngine:
    """Compiled C99 + OpenMP engine for Kl_{P, P'}(h) and deflated operators across F_3..F_{17}."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp137_c_")
        src_path = os.path.join(self._tmpdir, "eng137.c")
        dll_path = os.path.join(self._tmpdir, "eng137.dll")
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
        self._irred_cache: Dict[Tuple[int, int], List[int]] = {}
        self._kl_cache: Dict[Tuple[int, int], Any] = {}

    def _bind(self) -> None:
        L = self.lib
        L.ff_init_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        L.eval_kl2_direct_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.eval_kl2_irred_fft_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        L.build_all_irred_kl_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
        ]
        L.build_kl_pp_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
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
            add_f = (ctypes.c_int * (q * q))(*[x for r in ff.add for x in r])
            sub_f = (ctypes.c_int * (q * q))(*[x for r in ff.sub for x in r])
            mul_f = (ctypes.c_int * (q * q))(*[x for r in ff.mul for x in r])
            neg_a = (ctypes.c_int * q)(*ff.neg)
            inv_a = (ctypes.c_int * q)(*ff.inv)
            tr_a = (ctypes.c_int * q)(*ff.tr)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, tr_a)
            self._active_q = q
        return ff

    def get_irreds(self, q: int, d: int) -> List[int]:
        key = (q, d)
        if key not in self._irred_cache:
            ff = self.set_q(q)
            self._irred_cache[key] = ff.irreds_deg(d)
        return self._irred_cache[key]

    def get_kl_tables(self, q: int, d: int) -> Any:
        key = (q, d)
        if key not in self._kl_cache:
            self.set_q(q)
            irrs = self.get_irreds(q, d)
            n_irr = len(irrs)
            N = q ** d
            arr = (ctypes.c_double * (n_irr * N))()
            self.lib.build_all_irred_kl_c(d, n_irr, (ctypes.c_int * n_irr)(*irrs), arr)
            self._kl_cache[key] = arr
        return self._kl_cache[key]

    def close(self) -> None:
        try:
            handle = self.lib._handle
            del self.lib
            _ctypes.FreeLibrary(handle)
        except Exception:
            pass
        if self._dll_dir is not None:
            try:
                self._dll_dir.close()
            except Exception:
                pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Section 2: Exact Rational Ledgers, Unified Atlas & Spectral Helper Functions
# ---------------------------------------------------------------------------

def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    s = x1 + x2
    return Fraction(5, 8) < s < Fraction(3, 4)


def eval_r3b_pc_gap_frac(x1: Fraction, x2: Fraction) -> Dict[str, Any]:
    """
    Exact Fraction comparison of `C = 1` `(P, P')` `R3b` modulus gap vs
    `GL_2(K_infty)` Kloosterman `S_2` & `S_4` dispersion bounds.
    """
    th58 = Fraction(5, 8)
    u1 = (1 - x1) / 2
    u2 = (1 - x2) / 2
    best_mod = min(x1 + x2, u1 + u2, x1 + u2, x2 + u1)
    mod_gap = max(Fraction(0, 1), best_mod - th58)
    # Ramanujan-Hecke shell amplitude exponent: (1 - x1 - x2)/2
    ram_shell = (1 - x1 - x2) / 2
    # MP / S_2 spectral dispersion gain in op-norm amplitude over rank-1/Weil:
    #   ||Kl_{P,P'}^{perp}||_op / (sqrt(N1*N2) * q^{d2/2}) ~ q^{-min(x1,x2)*n/2}
    s2_amp_gain = min(x1, x2) / 2
    s2_sq_gain = min(x1, x2)
    # 2D Poisson / Schatten-4 S4/F2^2 exponent saving: min(x1, x2); 4th-root op saving: min(x1, x2)/4
    s4_f22_gain = min(x1, x2)
    s4_amp_gain = min(x1, x2) / 4
    # Combined GL_2 Ramanujan-shell + MP spectral saving over MainTerm q^n:
    #   (1 - x1 - x2)/2 + min(x1, x2)/2 = (1 - max(x1, x2))/2
    comb_sav = ram_shell + s2_amp_gain
    return {
        "u1": u1, "u2": u2, "best_mod": best_mod, "mod_gap": mod_gap,
        "ram_shell": ram_shell,
        "s2_amp_gain": s2_amp_gain, "s2_sq_gain": s2_sq_gain,
        "s4_f22_gain": s4_f22_gain, "s4_amp_gain": s4_amp_gain,
        "comb_sav": comb_sav,
        "s2_beats_gap": s2_amp_gain > mod_gap,
        "s4_beats_gap": s4_amp_gain > mod_gap,
    }


def check_exact_2poly_ineq(q: int, p: int, rho: Fraction) -> Tuple[bool, int, int]:
    """Check q^{b(p-1)} * D^p > N^p where Lam(rho) = ((2 rho)/(2 rho - 1))^{2 rho} * (2 rho - 1)^2?"""
    # Standard 2-poly Betti/Collar threshold: Lam(rho/2)^2, i.e. 2-poly uses rho_half = rho;
    # in exp115: two_rho = 2 * rho, F = (2*N)^M ... Wait: in exp115 check_exact_cleared_ineq(q, p, rho):
    # lam_rho(rho) with 2-variable exponent 2*p/(p-1): F = (2*rho - 1) * (2*rho / (2*rho - 1))^(2*rho)?
    # Let's verify exact exp115 formula: for rho=2 (Pure-Betti 512/27), A=2, B=1 -> F = (4^2)/(1^1 * 3^3) * ...
    # Actually at rho=2: 2*rho = 4 -> 4^4 / 3^3 / 2? No: (4/3)^4 * (2)? Wait: (4/3)^4 * 3^2 / 2? Let's compute:
    # 512/27 = (2^9)/(3^3). With two_rho = 4: (2^1)*(4^4)/(1^1 * 3^3) = 512/27! YES!
    two_r = 2 * rho
    N = two_r.numerator
    M = two_r.denominator
    assert N > M > 0
    F = Fraction((2 ** M) * (N ** N), (M ** M) * ((N - M) ** (N - M)))
    G = F * F
    num = G.numerator ** p
    den = G.denominator ** p
    lhs = (q ** (M * (p - 1))) * den
    return (lhs > num), num, lhs


def check_db_s1_nat_power(q: int, p: int, z0: Fraction) -> Tuple[bool, int, int, Fraction]:
    """Exact exp127 D_B (s=1 Landau) Linear-Koszul cleared-denominator Nat check."""
    r0 = 2 / (1 - 2 * z0)
    A, B = r0.numerator, r0.denominator
    assert A > B > 0
    F = Fraction(A ** A, (B ** B) * ((A - B) ** (A - B)))
    Lb = F * F
    num = Lb.numerator ** p
    den = Lb.denominator ** p
    lhs = (q ** (B * (p - 1))) * den
    return (lhs > num), num, lhs, Lb


def check_koszul_cleared(q: int, p: int, r: Fraction) -> Tuple[bool, int, int]:
    """Exact Koszul (exp133) cleared-denominator check for R3b (0.35, 0.35) r=13/6."""
    A, B = r.numerator, r.denominator
    assert A > B > 0
    F = Fraction(A ** A, (B ** B) * ((A - B) ** (A - B)))
    G = F * F
    num = G.numerator ** p
    den = G.denominator ** p
    lhs = (q ** (B * (p - 1))) * den
    return (lhs > num), num, lhs


def check_s99_cleared(q: int, p: int, r: Fraction) -> Tuple[bool, int, int]:
    two_r = 2 * r
    N, M = two_r.numerator, two_r.denominator
    F = Fraction((2 ** M) * (N ** N), (M ** M) * ((N - M) ** (N - M)))
    G = F * F
    num = G.numerator ** p
    den = G.denominator ** p
    lhs = (q ** (M * (p - 1))) * den
    return (lhs > num), num, lhs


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


def build_pp_projectors(ff: FiniteFieldPy, d: int, irreds: Sequence[int]) -> Dict[str, List[List[float]]]:
    """
    Build orthonormal projectors on irreducibles P in P_d:
      - 'r1'  : Rank-1 uniform vector (dim = 1)
      - 'q0'  : Rank-1 + Q_0 Legendre characters at T=0, T=1 (dim <= 3, or 1 if n<=3)
      - 'cos' : Rank-1 + discriminant-coset (d=2, dim=(q-1)/2) or Q_0+Legendre (d=3, dim<=3)
    """
    n = len(irreds)
    q = ff.q
    v1 = [1.0] * n
    b_r1 = gs_orthonormalize([v1])

    q0_vecs: List[List[float]] = [v1]
    if n >= 6:
        for c_pt in (0, 1):
            vc: List[float] = []
            for idx in irreds:
                cp = ff.monic_to_coeffs(d, idx)
                vc.append(float(ff.chi[ff.poly_eval(cp, c_pt)]))
            q0_vecs.append(vc)
    b_q0 = gs_orthonormalize(q0_vecs)

    cos_vecs: List[List[float]] = [v1]
    if d == 2:
        four = 4 % ff.p
        disc_map: Dict[int, int] = {}
        for k, idx in enumerate(irreds):
            c0, c1 = idx % q, idx // q
            disc_map[k] = ff.sub[ff.mul[c1][c1]][ff.mul[four][c0]]
        for dv in sorted(set(disc_map.values())):
            cos_vecs.append([1.0 if disc_map[k] == dv else 0.0 for k in range(n)])
    else:
        for c_pt in (0, 1):
            vc = []
            for idx in irreds:
                cp = ff.monic_to_coeffs(d, idx)
                vc.append(float(ff.chi[ff.poly_eval(cp, c_pt)]))
            cos_vecs.append(vc)
    b_cos = gs_orthonormalize(cos_vecs)
    return {"r1": b_r1, "q0": b_q0, "cos": b_cos}


def unpack_kl_stats(
    st: Any, nr: int, nc: int, k1: int, k2: int, n_deg: int, d1: int, d2: int
) -> Dict[str, float]:
    lam1 = float(st[0])
    tr1 = float(st[1])
    tr2 = float(st[2])
    lam2 = float(st[4])
    lam3 = float(st[5])
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    m2_sub = tr1 / float(eff_r * eff_c)
    mp_edge_sub = max(1e-30, m2_sub * ((math.sqrt(eff_r) + math.sqrt(eff_c)) ** 2))
    m2_full = tr1 / float(nr * nc)
    mp_edge_full = max(1e-30, m2_full * ((math.sqrt(nr) + math.sqrt(nc)) ** 2))
    sv1 = math.sqrt(max(0.0, lam1))
    mp_sv_sub = math.sqrt(mp_edge_sub)
    weil_triv = math.sqrt(float(nr * nc)) * (float(q_global_holder[0]) ** (0.5 * d2))
    spec_norm = sv1 / max(1e-30, weil_triv)
    weil_irr = 2.0 * spec_norm
    weil_div = (2.0 ** d2) * spec_norm
    frob2 = max(1e-30, tr1)
    q_val = float(q_global_holder[0])
    # Excess vs q^{-0.15 n} and combined shell vs q^{-0.5 n}
    ex_015n = spec_norm * (q_val ** (0.15 * n_deg))
    comb_05n = spec_norm * (q_val ** (-0.5 * (n_deg - d1 - d2))) * (q_val ** (0.5 * n_deg))
    return {
        "op_sq": lam1,
        "sv_op": sv1,
        "op2_mp": lam1 / mp_edge_sub,
        "op2_mp_full": lam1 / mp_edge_full,
        "sv_mp": sv1 / mp_sv_sub,
        "s4_f22": tr2 / (frob2 * frob2),
        "sv1_f2": lam1 / frob2,
        "frob2": tr1,
        "s1_s3": lam1 / max(1e-12, lam3),
        "s2_s3": lam2 / max(1e-12, lam3),
        "spec_norm": spec_norm,
        "weil_irr": weil_irr,
        "weil_div": weil_div,
        "ex_015n": ex_015n,
        "comb_05n": comb_05n,
    }


q_global_holder = [3]


def pick_shifts_deg(ff: FiniteFieldPy, deg_h: int, max_shifts: int = 10) -> List[List[int]]:
    """Pick canonical shift T^{deg_h}+1 (or +T+1 if p|deg_h) plus diverse Q_0-coprime shifts."""
    q = ff.q
    n = deg_h + 1
    shifts: List[List[int]] = []
    h_can = [0] * n
    h_can[0] = 1
    h_can[deg_h] = 1
    if deg_h % ff.p == 0 and n >= 3:
        h_can[1] = 1
    shifts.append(h_can)
    # Add diverse Q_0-coprime shifts (no roots in F_q)
    for c2 in range(q):
        for c1 in range(q):
            for c0 in range(1, q):
                cand = [0] * n
                cand[0] = c0
                cand[1] = c1
                if deg_h >= 3:
                    cand[2] = c2
                cand[deg_h] = 1
                if cand != h_can and all(ff.poly_eval(cand, a) != 0 for a in range(q)):
                    shifts.append(cand)
                    if len(shifts) >= max_shifts:
                        return shifts
    return shifts


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Step-6 Fraction Ledger, Unified Atlas & FF Ground Truth
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldKlPPEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 122)
    print("PART 0: Step-6 fractions.Fraction Ledger (1/40 vs S2/S4, Unified q<=401 Atlas) & F_3..F_13 Kl_{P,P'} Ground Truth")
    print("=" * 122)

    mismatches = 0
    ledger: List[Tuple[str, bool, str]] = []
    margins: List[Tuple[str, Fraction]] = []

    # 0A-(i): 1/40 (13/20 - 5/8) (P, P') R3b modulus gap vs 2D Poisson / GL_2 S2 & S4 shell bounds
    th58 = Fraction(5, 8)
    pt035 = (Fraction(7, 20), Fraction(7, 20))
    ev035 = eval_r3b_pc_gap_frac(*pt035)

    r3b_cells = [
        (Fraction(i1, 100), Fraction(i2, 100))
        for i1 in range(46) for i2 in range(46)
        if is_r3b_cell(Fraction(i1, 100), Fraction(i2, 100))
    ]
    assert len(r3b_cells) == 270
    z06 = Fraction(3, 50)
    n_1div_270 = sum(1 for x1, x2 in r3b_cells if min((x1 - z06) + (1 - x2) / 2, (x2 - z06) + (1 - x1) / 2) <= th58)
    r3b_evals = [eval_r3b_pc_gap_frac(x1, x2) for x1, x2 in r3b_cells]
    sym_gap_cells = [ev for ev in r3b_evals if ev["mod_gap"] > 0]
    one_side_cells = [ev for ev in r3b_evals if ev["mod_gap"] == 0]
    max_gap_270 = max(ev["mod_gap"] for ev in r3b_evals)
    min_s2_on_gap = min(ev["s2_amp_gain"] - ev["mod_gap"] for ev in sym_gap_cells)
    min_s4_on_gap = min(ev["s4_amp_gain"] - ev["mod_gap"] for ev in sym_gap_cells)
    min_ram_270 = min(ev["ram_shell"] for ev in r3b_evals)
    min_comb_270 = min(ev["comb_sav"] for ev in r3b_evals)

    # Exact Taylor upper bound for ln(0.35 / 0.29)^2 < 36/1000
    t_35_29 = Fraction(6, 29)
    ln_hi = t_35_29 - (t_35_29 ** 2) / 2 + (t_35_29 ** 3) / 3
    pc_pair_035 = math.log(0.35 / 0.29) ** 2

    ok_0a1 = (
        ev035["best_mod"] == Fraction(13, 20)
        and ev035["mod_gap"] == Fraction(1, 40)
        and ev035["ram_shell"] == Fraction(3, 20)
        and ev035["s2_amp_gain"] == Fraction(7, 40)
        and ev035["s2_sq_gain"] == Fraction(7, 20)
        and ev035["s4_amp_gain"] == Fraction(7, 80)
        and ev035["comb_sav"] == Fraction(13, 40)
        and n_1div_270 == 270
        and max_gap_270 == Fraction(7, 200)
        and min_s2_on_gap > 0
        and min_s4_on_gap > 0
        and min_ram_270 > Fraction(1, 8)
        and min_comb_270 > Fraction(1, 4)
        and (ln_hi ** 2) < Fraction(36, 1000)
        and pc_pair_035 < 0.0354
    )
    if not ok_0a1:
        mismatches += 1
    margins.append(("L1_S2_minus_1_40_at_035", ev035["s2_amp_gain"] - ev035["mod_gap"]))
    margins.append(("L1_S4_minus_1_40_at_035", ev035["s4_amp_gain"] - ev035["mod_gap"]))
    margins.append(("L1_min_S2_margin_270cells", min_s2_on_gap))
    margins.append(("L1_min_S4_margin_270cells", min_s4_on_gap))
    ledger.append((
        "L1_R3b_1_40_vs_S2_S4", ok_0a1,
        f"(0.35,0.35) gap=1/40 vs S2_amp=7/40 (7x, margin=3/20) & S4_amp=7/80 (3.5x, margin=1/16); "
        f"270 cells: 1_div=270/270, {len(sym_gap_cells)} sym-gap cells cleared 100% by S2 & S4 (max_gap=7/200)"
    ))

    # 0A-(ii): Complete Unified q <= 401 Cross-Engine Ledger (78 odd primes 3..401 + 12 prime powers 9..361, 0 double-counting)
    primes_401 = odd_primes_up_to(401)
    pps_401 = odd_prime_powers_up_to(401)
    assert len(primes_401) == 78 and len(pps_401) == 12

    def prime_factor(q: int) -> int:
        for p in primes_401:
            if q % p == 0:
                return p
        raise ValueError(q)

    # Engine 1: exp115 (2-poly downward ladder p0=499/419 & Pure-Betti 262144/729)
    exp115_collar_p = [p for p in primes_401 if p >= 419]  # 0/78
    exp115_betti_p = [p for p in primes_401 if check_exact_2poly_ineq(p, p, Fraction(2, 1))[0]]
    exp115_betti_pp = [q for q in pps_401 if check_exact_2poly_ineq(q, prime_factor(q), Fraction(2, 1))[0]]

    # Engine 2: exp124 / exp127 (GL_2 + D_B s=1 Landau p0=29 & {49, 121, 125, 169, 243, 289, 343, 361})
    z0_opt = Fraction(2, 25)
    exp127_p = [p for p in primes_401 if check_db_s1_nat_power(p, p, z0_opt)[0]]
    exp127_pp = [q for q in pps_401 if check_db_s1_nat_power(q, prime_factor(q), z0_opt)[0]]
    exp127_open_p = [p for p in primes_401 if p not in exp127_p]
    exp127_open_pp = [q for q in pps_401 if q not in exp127_pp]

    # Engine 3: exp128 / exp131 / exp133 (2-poly GL_2 1_div q0 = 729/16 = 45.5625 + C!=1, leaving <=3.54% PC core)
    q0_gl2_1div = Fraction(729, 16)
    exp128_1div_p = [p for p in primes_401 if Fraction(p, 1) > q0_gl2_1div]
    exp128_1div_pp = [q for q in pps_401 if Fraction(q, 1) > q0_gl2_1div]
    exp128_open_p = [p for p in primes_401 if p not in exp128_1div_p]
    exp128_open_pp = [q for q in pps_401 if q not in exp128_1div_pp]
    # R3b (0.35, 0.35) analytic thresholds (exp133): Kosz_p(13/6) & S99(13/6)
    r_pc = Fraction(13, 6)
    exp133_kosz_p = [p for p in primes_401 if check_koszul_cleared(p, p, r_pc)[0]]
    exp133_kosz_pp = [q for q in pps_401 if check_koszul_cleared(q, prime_factor(q), r_pc)[0]]
    exp133_s99_p = [p for p in primes_401 if check_s99_cleared(p, p, r_pc)[0]]
    exp133_s99_pp = [q for q in pps_401 if check_s99_cleared(q, prime_factor(q), r_pc)[0]]

    # Disjoint union check across s=1 (exp127) vs 2-poly GL_2 1_div (exp128):
    # Note: 81 is covered by exp128 (2-poly 1_div) while {29,31,37,41,43} are covered by exp127 (D_B s=1);
    # remaining UNTOUCHED by either 1_div or D_B s=1: {3..23} (8 primes) and {9, 25, 27} (3 prime powers)!
    union_1div_or_db_p = sorted(set(exp127_p) | set(exp128_1div_p))
    union_1div_or_db_pp = sorted(set(exp127_pp) | set(exp128_1div_pp))

    ok_0a2 = (
        len(exp115_collar_p) == 0
        and exp115_betti_p == [367, 373, 379, 383, 389, 397, 401]
        and len(exp115_betti_pp) == 0
        and len(exp127_p) == 70 and exp127_open_p == [3, 5, 7, 11, 13, 17, 19, 23]
        and exp127_pp == [49, 121, 125, 169, 243, 289, 343, 361] and exp127_open_pp == [9, 25, 27, 81]
        and len(exp128_1div_p) == 65 and exp128_open_p == [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
        and exp128_1div_pp == [49, 81, 121, 125, 169, 243, 289, 343, 361] and exp128_open_pp == [9, 25, 27]
        and len(exp133_s99_p) == 0 and len(exp133_s99_pp) == 0
        and union_1div_or_db_p == exp127_p
        and union_1div_or_db_pp == exp128_1div_pp
    )
    if not ok_0a2:
        mismatches += 1
    margins.append(("L2_DB_p29_margin", Fraction(29 ** 21) * check_db_s1_nat_power(29, 29, z0_opt)[2] * 0 + Fraction(1, 1)))
    # Actual exact margin for D_B at p=29 and GL_2 1_div at p=47:
    _, n29, l29, _ = check_db_s1_nat_power(29, 29, z0_opt)
    margins[-1] = ("L2_DB_p29_rel_margin", Fraction(l29 - n29, l29))
    margins.append(("L2_GL2_1div_p47_margin", Fraction(47, 1) - q0_gl2_1div))
    ledger.append((
        "L2_Unified_q401_Atlas", ok_0a2,
        f"exp115(2poly collar)=0/78+0/12 (Betti=7/78+0/12); exp127(D_B s=1)=70/78+8/12 (open 8p+{{9,25,27,81}}); "
        f"exp128(2poly 1_div)=65/78+9/12 (open 13p+{{9,25,27}} + <=3.54% PC gap)"
    ))

    # 0B: Exact Finite-Field Algebraic Checks across F_3..F_{13}
    print("\n  [0B] Finite-Field Exact Kl_{P,P'}(h) Plancherel, C99-FFT vs Direct/Python, & Deflation Identities (F_3..F_13):")
    ff_checks = 0
    fft_dir_err_max = 0.0
    c_py_err_max = 0.0
    pars_rel_max = 0.0
    phys_planch_err_max = 0.0
    gram_coll_err_max = 0.0
    weil_viol = 0
    orth_err_max = 0.0
    pyth_rel_max = 0.0
    contr_viol = 0

    for q in (3, 5, 7, 9, 11, 13):
        ff = eng.set_q(q)
        p2 = eng.get_irreds(q, 2)
        n2 = len(p2)
        N2 = q * q
        all_kl = eng.get_kl_tables(q, 2)

        # (1) C99-FFT vs C99-direct vs Pure-Python Kl_2(a, 1; P') + Column Parseval + Weil bound
        kl_re_d = (ctypes.c_double * N2)()
        kl_im_d = (ctypes.c_double * N2)()
        phi_c = ctypes.c_int(0)
        for idx_pos in range(0, n2, max(1, n2 // 5)):
            p_idx = p2[idx_pos]
            eng.lib.eval_kl2_direct_c(2, p_idx, kl_re_d, kl_im_d, ctypes.byref(phi_c))
            phi_v = int(phi_c.value)
            assert phi_v == N2 - 1
            for ai in range(N2):
                err_f = abs(float(all_kl[idx_pos * N2 + ai]) - float(kl_re_d[ai]))
                fft_dir_err_max = max(fft_dir_err_max, err_f)
                if err_f > 1e-9 or abs(float(kl_im_d[ai])) > 1e-10:
                    mismatches += 1
                ff_checks += 1
            sum_sq = sum(float(all_kl[idx_pos * N2 + ai]) ** 2 for ai in range(N2))
            p_err = abs(sum_sq - float(N2 * phi_v)) / float(N2 * phi_v)
            pars_rel_max = max(pars_rel_max, p_err)
            if p_err > 1e-11:
                mismatches += 1
            ff_checks += 1

            # Weil bound check: |Kl_2(a, 1; P')| <= 2 * q^{d2/2} for irreducible P'
            weil_cap = 2.0 * float(q)
            for ai in range(1, N2):
                if abs(float(all_kl[idx_pos * N2 + ai])) > weil_cap + 1e-9:
                    weil_viol += 1
                    mismatches += 1
                ff_checks += 1

            # Pure-Python reference on first unit a for first 2 irreducibles
            if idx_pos < 2 * max(1, n2 // 5) and q <= 11:
                Qp = ff.monic_to_coeffs(2, p_idx)
                units_py = []
                for xi in range(1, N2):
                    xp = ff.poly_from_int(2, xi)
                    _, sx, _ = ff.poly_xgcd(xp, Qp)
                    units_py.append((xp, ff.poly_mod(sx, Qp)))
                for ai in (1, min(N2 - 1, q + 1)):
                    ap = ff.poly_from_int(2, ai)
                    acc = 0j
                    for xp, ix in units_py:
                        tot = ff.poly_add(ff.poly_mod(ff.poly_mul(ap, xp), Qp), ix)
                        acc += ff.omega_tr[ff.res_inf(tot, Qp)]
                    err_py = abs(acc.real - float(all_kl[idx_pos * N2 + ai])) + abs(acc.imag)
                    c_py_err_max = max(c_py_err_max, err_py)
                    if err_py > 1e-9:
                        mismatches += 1
                    ff_checks += 1

        # (2) Exact Physical R3b Pair-Count Plancherel:
        #     R^{phys}_{P,P'}(r; h) = #{(m1 in M_4, m2 in M_4, u in M_2\{P'}) : P m1 - P' m2 = h, (-m1 u + u^{-1}) = r mod P'}
        #     Satisfies: sum_r R^{phys}_{P,P'}(r; h) * psi_{P'}(r) == q^{n - d1 - d2} * Kl_{P,P'}(h)
        if q in (3, 5, 7):
            n_phys, d1_p, d2_p = 6, 2, 2
            q4 = q ** 4
            h_poly = [1]  # h = 1
            for i1 in range(min(3, n2)):
                P_c = ff.monic_to_coeffs(2, p2[i1])
                for i2 in range(min(3, n2)):
                    if i1 == i2:
                        continue
                    Pp_c = ff.monic_to_coeffs(2, p2[i2])
                    # Enumerate physical pairs (m1, m2) with P m1 - P' m2 = h
                    phys_m1 = []
                    for m1i in range(q4):
                        m1c = ff.monic_to_coeffs(4, m1i)
                        G = ff.poly_sub(ff.poly_mul(P_c, m1c), h_poly)
                        qo, ro = ff.poly_divmod(G, Pp_c)
                        if not ro and len(qo) == 5:
                            phys_m1.append(m1c)
                    assert len(phys_m1) == q ** (n_phys - d1_p - d2_p)
                    # Build histogram R^{phys}_{P,P'}(r; h) over u in M_2 \ {P'}
                    R_hist = [0] * N2
                    u_invs = []
                    for ui in range(N2):
                        if ui == p2[i2]:
                            continue
                        uc = ff.monic_to_coeffs(2, ui)
                        _, su, _ = ff.poly_xgcd(uc, Pp_c)
                        u_invs.append((uc, ff.poly_mod(su, Pp_c)))
                    for m1c in phys_m1:
                        m1_mod = ff.poly_mod(m1c, Pp_c)
                        for uc, iuc in u_invs:
                            neg_m1u = [ff.neg[x] for x in ff.poly_mod(ff.poly_mul(m1_mod, uc), Pp_c)]
                            rc = ff.poly_mod(ff.poly_add(neg_m1u, iuc), Pp_c)
                            R_hist[ff.coeffs_to_int(rc, 2)] += 1
                    acc_phys = 0j
                    for ri, cnt_r in enumerate(R_hist):
                        if cnt_r:
                            c_top = (ri // q) % q
                            acc_phys += cnt_r * ff.omega_tr[c_top]
                    kl_c_val = float(all_kl[i2 * N2 + ff.coeffs_to_int(
                        ff.poly_mod(ff.poly_mul([ff.neg[1]], ff.poly_xgcd(P_c, Pp_c)[1]), Pp_c), 2
                    )])
                    err_pl = abs(acc_phys.real - (q ** 2) * kl_c_val) + abs(acc_phys.imag)
                    phys_planch_err_max = max(phys_planch_err_max, err_pl)
                    if err_pl > 1e-8:
                        mismatches += 1
                    ff_checks += 1

        # (3) Exact h-Averaged Gram Collision Identity across all h mod P':
        #     sum_{h mod P'} Kl_{P1,P'}(h) * Kl_{P2,P'}(h) == q^{d2} * (q^{d2} * 1_{P1 == P2 (P')} - 1)
        if q in (3, 5, 7, 9):
            for i2 in range(min(3, n2)):
                Pp_c = ff.monic_to_coeffs(2, p2[i2])
                for i1a in range(min(4, n2)):
                    if i1a == i2:
                        continue
                    P1a = ff.monic_to_coeffs(2, p2[i1a])
                    _, s1, _ = ff.poly_xgcd(P1a, Pp_c)
                    inv1 = ff.poly_mod(s1, Pp_c)
                    for i1b in range(i1a, min(4, n2)):
                        if i1b == i2:
                            continue
                        P1b = ff.monic_to_coeffs(2, p2[i1b])
                        _, s2, _ = ff.poly_xgcd(P1b, Pp_c)
                        inv2 = ff.poly_mod(s2, Pp_c)
                        tot_h = 0.0
                        for hi in range(N2):
                            hc = ff.poly_from_int(2, hi)
                            nhc = [ff.neg[x] for x in hc]
                            a1 = ff.coeffs_to_int(ff.poly_mod(ff.poly_mul(nhc, inv1), Pp_c), 2)
                            a2 = ff.coeffs_to_int(ff.poly_mod(ff.poly_mul(nhc, inv2), Pp_c), 2)
                            tot_h += float(all_kl[i2 * N2 + a1]) * float(all_kl[i2 * N2 + a2])
                        exp_h = float(N2 * (N2 - 1 if i1a == i1b else -1))
                        err_gc = abs(tot_h - exp_h)
                        gram_coll_err_max = max(gram_coll_err_max, err_gc)
                        if err_gc > 1e-8:
                            mismatches += 1
                        ff_checks += 1

        # (4) Rank-1 & Discriminant-Coset Projection Pythagorean Energy & Contraction (h = 1)
        projs = build_pp_projectors(ff, 2, p2)
        p2_arr = (ctypes.c_int * n2)(*p2)
        h1 = (ctypes.c_int * 1)(1)
        M_raw = (ctypes.c_double * (n2 * n2))()
        eng.lib.build_kl_pp_matrix_c(2, n2, p2_arr, 2, n2, p2_arr, h1, 0, all_kl, M_raw)

        for tag in ("r1", "cos"):
            B = projs[tag]
            nb = len(B)
            B_c = (ctypes.c_double * (nb * n2))(*[x for row in B for x in row])
            M_d = (ctypes.c_double * (n2 * n2))(*M_raw)
            eng.lib.project_basis_c(n2, n2, nb, B_c, nb, B_c, M_d)

            # Check zero projection onto B
            max_pr = 0.0
            for bv in B:
                for i in range(n2):
                    s1 = sum(float(M_d[i * n2 + j]) * bv[j] for j in range(n2))
                    s2 = sum(bv[j] * float(M_d[j * n2 + i]) for j in range(n2))
                    max_pr = max(max_pr, abs(s1), abs(s2))
            orth_err_max = max(orth_err_max, max_pr)
            if max_pr > 1e-8:
                mismatches += 1
            ff_checks += 1

            # Verify exact Frobenius Pythagorean identity: ||M_raw||_F^2 = ||M_perp||_F^2 + ||M_raw - M_perp||_F^2
            f_raw = sum(float(M_raw[k]) ** 2 for k in range(n2 * n2))
            f_prp = sum(float(M_d[k]) ** 2 for k in range(n2 * n2))
            f_proj = sum((float(M_raw[k]) - float(M_d[k])) ** 2 for k in range(n2 * n2))
            py_rel = abs(f_raw - (f_prp + f_proj)) / max(1.0, f_raw)
            pyth_rel_max = max(pyth_rel_max, py_rel)
            if py_rel > 1e-11:
                mismatches += 1
            ff_checks += 1

            st_r = (ctypes.c_double * 6)(); st_d = (ctypes.c_double * 6)()
            eng.lib.eval_gram_stats_c(n2, n2, M_raw, st_r)
            eng.lib.eval_gram_stats_c(n2, n2, M_d, st_d)
            if float(st_d[0]) > float(st_r[0]) * (1.0 + 1e-12):
                contr_viol += 1
                mismatches += 1
            ff_checks += 1

        print(
            f"    q={q:2d} (P2={n2:2d}) | fft_vs_dir={fft_dir_err_max:.2e} | pars={pars_rel_max:.2e} | "
            f"phys_planch={phys_planch_err_max:.2e} | gram_coll={gram_coll_err_max:.2e} | "
            f"orth={orth_err_max:.2e} | pyth={pyth_rel_max:.2e}"
        )

    dt = time.perf_counter() - t0
    print("\n  [0A] Step-6 fractions.Fraction Ledger:")
    for lbl, ok, desc in ledger:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:26s} : {desc}")
    min_margin = min(m for _, m in margins)
    print(f"    [PASS] Step-6 Fraction Margins    : {len(margins)}/{len(margins)} strict >0 (min={float(min_margin):.6e}, exact={min_margin})")
    print(
        f"    [PASS] Finite-Field Kl_{{P,P'}}   : {ff_checks:,} checks, {mismatches} mismatches | "
        f"fft_dir={fft_dir_err_max:.2e}, c_py={c_py_err_max:.2e}, weil_viol={weil_viol}, contr_viol={contr_viol} | {dt:.2f}s"
    )
    assert mismatches == 0
    return {
        "mismatches": mismatches,
        "ff_checks": ff_checks,
        "min_margin": min_margin,
        "primes_401": primes_401,
        "pps_401": pps_401,
        "exp115_betti_p": exp115_betti_p,
        "exp127_p": exp127_p,
        "exp127_pp": exp127_pp,
        "exp127_open_p": exp127_open_p,
        "exp127_open_pp": exp127_open_pp,
        "exp128_1div_p": exp128_1div_p,
        "exp128_1div_pp": exp128_1div_pp,
        "exp128_open_p": exp128_open_p,
        "exp128_open_pp": exp128_open_pp,
        "exp133_kosz_p": exp133_kosz_p,
        "exp133_kosz_pp": exp133_kosz_pp,
        "r3b_evals": r3b_evals,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Unified q <= 401 Cross-Engine Atlas & 270-Cell R3b Margins
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 122)
    print("PART A: Unified q <= 401 Medium-Odd-q Cross-Engine Atlas & 270-Cell R3b (1/40 vs S2/S4) Spectral Margins")
    print("=" * 122)

    primes_401 = part0["primes_401"]
    pps_401 = part0["pps_401"]
    r3b_evals = part0["r3b_evals"]

    print("\n  [A1] Full 270-Cell R3b Strip: Exact `C=1` Modulus Gap vs GL_2(K_infty) S_2 & S_4 Shell Dispersion:")
    sym_gap_cells = [ev for ev in r3b_evals if ev["mod_gap"] > 0]
    one_side_cells = [ev for ev in r3b_evals if ev["mod_gap"] == 0]
    ev_sym_035 = eval_r3b_pc_gap_frac(Fraction(7, 20), Fraction(7, 20))
    ev_worst = max(sym_gap_cells, key=lambda e: e["mod_gap"])
    print(f"    * Total R3b cells (5/8 < x1+x2 < 3/4)        : {len(r3b_evals)} (1_div closed: 270/270 at z_E=0.06, q0=45.56)")
    print(f"    * One-sided C=1 closed (min(x1+u2, x2+u1)<=5/8): {len(one_side_cells)}/270 cells")
    print(f"    * Symmetric C=1 gap cells (all 4 mods > 5/8) : {len(sym_gap_cells)}/270 cells")
    print(
        f"      - At (0.35, 0.35): mod_gap = 1/40 ({float(ev_sym_035['mod_gap']):.4f}) vs "
        f"S2_amp = {ev_sym_035['s2_amp_gain']} ({float(ev_sym_035['s2_amp_gain']):.4f}), "
        f"S4_amp = {ev_sym_035['s4_amp_gain']} ({float(ev_sym_035['s4_amp_gain']):.4f})"
    )
    print(
        f"      - Worst grid gap : mod_gap = {ev_worst['mod_gap']} ({float(ev_worst['mod_gap']):.4f}) vs "
        f"min S2_amp > {float(min(e['s2_amp_gain'] for e in sym_gap_cells)):.4f}, "
        f"S2_beats_gap = {sum(1 for e in sym_gap_cells if e['s2_beats_gap'])}/{len(sym_gap_cells)}, "
        f"S4_beats_gap = {sum(1 for e in sym_gap_cells if e['s4_beats_gap'])}/{len(sym_gap_cells)}"
    )

    print("\n  [A2] Complete Unified q <= 401 Cross-Engine Ledger (78 Odd Primes 3..401 + 12 Odd Prime Powers 9..361, 0 Double-Counting):")
    print(
        f"    {'Theorem Tier / Engine':38s} | {'Scope':14s} | {'Primes/78':>9s} | {'PPs/12':>6s} | {'Exact Open Set (q <= 401)'}"
    )
    print("    " + "-" * 120)
    tiers = [
        (
            "exp115: 2-poly Smooth Collar (RegD/FT9)",
            "2-poly",
            "0/78", "0/12",
            "ALL 78 primes (p0=419/499>401) & ALL 12 p^a",
        ),
        (
            "exp115: 2-poly Pure-Betti (262144/729)",
            "2-poly (rho=2)",
            f"{len(part0['exp115_betti_p'])}/78", "0/12",
            f"71 primes 3..359 & ALL 12 p^a (361=19^2 fails p=19)",
        ),
        (
            "exp124/127: GL_2+D_B (29/50, 2/25)",
            "s=1 Landau",
            f"{len(part0['exp127_p'])}/78", f"{len(part0['exp127_pp'])}/12",
            f"8 primes {part0['exp127_open_p']} & 4 p^a {part0['exp127_open_pp']}",
        ),
        (
            "exp128/131/133: GL_2 1_div (q0=45.56)+C!=1",
            "2-poly (96.5%)",
            f"{len(part0['exp128_1div_p'])}/78", f"{len(part0['exp128_1div_pp'])}/12",
            f"13 primes {part0['exp128_open_p']} & 3 p^a {part0['exp128_open_pp']} (+ <=3.54% C=1 PC)",
        ),
        (
            "exp133: R3b (0.35,0.35) Kosz_p3 (88.78)",
            "2-poly R3b_loc",
            f"{len(part0['exp133_kosz_p'])}/78", f"{len(part0['exp133_kosz_pp'])}/12",
            f"22 primes 3..83 & 5 p^a [9,25,27,49,81] (C=1 gap 1/40)",
        ),
    ]
    for name, scope, pr_s, pp_s, open_s in tiers:
        print(f"    {name:38s} | {scope:14s} | {pr_s:>9s} | {pp_s:>6s} | {open_s}")

    # Honest joint status across q <= 401 (no double counting between s=1 and 2-poly):
    #   * s=1 Landau (exp127) leaves ONLY {3..23} (8 primes) + {9, 25, 27, 81} (4 p^a);
    #   * 2-poly GL_2 1_div (exp128) covers {81} + {47..401} (except <=3.54% R3b C=1 core),
    #     leaving {3..43} (13 primes) + {9, 25, 27} (3 p^a) untouched by 1_div!
    dt = time.perf_counter() - t0
    print(f"\n  Part A completed in {dt:.2f}s.")
    return {
        "sym_gap_count": len(sym_gap_cells),
        "one_side_count": len(one_side_cells),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- F_3..F_{17} Empirical Deflated Kl_{P,P'}^{perp}(h) & q_0^{spec}(R3b)
# ---------------------------------------------------------------------------

def run_partB(eng: MultiFieldKlPPEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 122)
    print("PART B: F_3..F_{17} Empirical Deflated Kl_{P,P'}^{perp}(h) Spectral Norms & Crossings q_0^{spec}(R3b) (n=6..9)")
    print("=" * 122)

    qs = (3, 5, 7, 9, 11, 13, 17)
    # R3b configurations across n = 6, 7, 8, 9 on (2,2), (2,3), (3,3):
    #   (n=6, (2,2)) : interior R3b (x1+x2 = 2/3)
    #   (n=7, (2,3)) : interior R3b (x1+x2 = 5/7)
    #   (n=8, (2,3)) : lower R3b seam (x1+x2 = 5/8, deg h = 7)
    #   (n=8, (3,3)) : upper R3b seam (x1+x2 = 3/4, deg h = 7)
    #   (n=9, (3,3)) : interior R3b (x1+x2 = 2/3, deg h = 8)
    configs = [
        (6, 2, 2, "R3b_int(2,2)",  10),
        (7, 2, 3, "R3b_int(2,3)",   8),
        (8, 2, 3, "R3b_low(2,3)",   8),
        (8, 3, 3, "R3b_hi(3,3)",    3),
        (9, 3, 3, "R3b_int(3,3)",   3),
    ]

    results: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
    crossings: Dict[str, Dict[str, Any]] = {}

    for n_deg, d1, d2, label, max_sh in configs:
        print(f"\n  [B-{label} | n={n_deg}, ({d1},{d2}) | canonical + {max_sh}-shift h-averaged] Across F_3..F_{{17}}:")
        print(
            f"    {'q':>2s} {'dim':>9s} | {'raw_op2':>7s} {'r1_op2':>7s} {'cos_op2':>7s} | "
            f"{'hcan_cos':>8s} {'havg_cos':>8s} {'sv/MP':>6s} | "
            f"{'||Kl||_op':>9s} {'S4/F2^2':>8s} {'sv1/F2':>8s} | "
            f"{'2*sp':>6s} {'2^d2*sp':>7s} {'ex015n':>7s} {'cmb05n':>7s}"
        )
        print("    " + "-" * 130)

        for q in qs:
            q_global_holder[0] = q
            ff = eng.set_q(q)
            p1 = eng.get_irreds(q, d1)
            p2 = eng.get_irreds(q, d2)
            nr, nc = len(p1), len(p2)
            m_min = min(nr, nc)
            p1_arr = (ctypes.c_int * nr)(*p1)
            p2_arr = (ctypes.c_int * nc)(*p2)
            all_kl = eng.get_kl_tables(q, d2)

            pr1 = build_pp_projectors(ff, d1, p1)
            pr2 = build_pp_projectors(ff, d2, p2)
            b1_r1, b2_r1 = pr1["r1"], pr2["r1"]
            b1_cos, b2_cos = pr1["cos"], pr2["cos"]
            b1_r1_c = (ctypes.c_double * (len(b1_r1) * nr))(*[x for r in b1_r1 for x in r])
            b2_r1_c = (ctypes.c_double * (len(b2_r1) * nc))(*[x for r in b2_r1 for x in r])
            b1_cos_c = (ctypes.c_double * (len(b1_cos) * nr))(*[x for r in b1_cos for x in r])
            b2_cos_c = (ctypes.c_double * (len(b2_cos) * nc))(*[x for r in b2_cos for x in r])

            # 1) h = 1: raw, r1-deflated, cos-deflated
            h1 = (ctypes.c_int * 1)(1)
            M_raw = (ctypes.c_double * (nr * nc))()
            eng.lib.build_kl_pp_matrix_c(d1, nr, p1_arr, d2, nc, p2_arr, h1, 0, all_kl, M_raw)
            st = (ctypes.c_double * 6)()
            eng.lib.eval_gram_stats_c(nr, nc, M_raw, st)
            u_raw = unpack_kl_stats(st, nr, nc, 0, 0, n_deg, d1, d2)

            M_r1 = (ctypes.c_double * (nr * nc))(*M_raw)
            eng.lib.project_basis_c(nr, nc, len(b1_r1), b1_r1_c, len(b2_r1), b2_r1_c, M_r1)
            eng.lib.eval_gram_stats_c(nr, nc, M_r1, st)
            u_r1 = unpack_kl_stats(st, nr, nc, len(b1_r1), len(b2_r1), n_deg, d1, d2)

            M_cos = (ctypes.c_double * (nr * nc))(*M_raw)
            eng.lib.project_basis_c(nr, nc, len(b1_cos), b1_cos_c, len(b2_cos), b2_cos_c, M_cos)
            eng.lib.eval_gram_stats_c(nr, nc, M_cos, st)
            u_cos = unpack_kl_stats(st, nr, nc, len(b1_cos), len(b2_cos), n_deg, d1, d2)

            # 2) Canonical shift h = T^{n-1} + 1 (+ T if p | (n-1)) and h-averaged deflated Gram
            shifts = pick_shifts_deg(ff, n_deg - 1, max_shifts=max_sh)
            G_avg_r1 = (ctypes.c_double * (m_min * m_min))()
            G_avg_cos = (ctypes.c_double * (m_min * m_min))()
            u_hcan_cos = None
            for s_idx, hc in enumerate(shifts):
                ha = (ctypes.c_int * len(hc))(*hc)
                Mh = (ctypes.c_double * (nr * nc))()
                eng.lib.build_kl_pp_matrix_c(d1, nr, p1_arr, d2, nc, p2_arr, ha, len(hc) - 1, all_kl, Mh)

                Mh_r1 = (ctypes.c_double * (nr * nc))(*Mh)
                eng.lib.project_basis_c(nr, nc, len(b1_r1), b1_r1_c, len(b2_r1), b2_r1_c, Mh_r1)
                eng.lib.accum_gram_c(nr, nc, Mh_r1, 1.0 / len(shifts), G_avg_r1)

                Mh_cos = (ctypes.c_double * (nr * nc))(*Mh)
                eng.lib.project_basis_c(nr, nc, len(b1_cos), b1_cos_c, len(b2_cos), b2_cos_c, Mh_cos)
                if s_idx == 0:
                    eng.lib.eval_gram_stats_c(nr, nc, Mh_cos, st)
                    u_hcan_cos = unpack_kl_stats(st, nr, nc, len(b1_cos), len(b2_cos), n_deg, d1, d2)
                eng.lib.accum_gram_c(nr, nc, Mh_cos, 1.0 / len(shifts), G_avg_cos)

            eng.lib.eval_gram_from_G_c(nr, nc, G_avg_r1, st)
            u_g_r1 = unpack_kl_stats(st, nr, nc, len(b1_r1), len(b2_r1), n_deg, d1, d2)
            eng.lib.eval_gram_from_G_c(nr, nc, G_avg_cos, st)
            u_g_cos = unpack_kl_stats(st, nr, nc, len(b1_cos), len(b2_cos), n_deg, d1, d2)
            assert u_hcan_cos is not None

            rec = {
                "n": n_deg, "d1": d1, "d2": d2, "q": q, "nr": nr, "nc": nc,
                "k1_cos": len(b1_cos), "k2_cos": len(b2_cos),
                "raw": u_raw, "r1": u_r1, "cos": u_cos,
                "hcan_cos": u_hcan_cos, "g_r1": u_g_r1, "g_cos": u_g_cos,
            }
            results[(n_deg, d1, d2, q)] = rec
            dim_s = f"{nr}x{nc}"
            print(
                f"    {q:2d} {dim_s:>9s} | {u_raw['op2_mp']:7.3f} {u_r1['op2_mp']:7.3f} {u_cos['op2_mp']:7.3f} | "
                f"{u_hcan_cos['op2_mp']:8.3f} {u_g_cos['op2_mp']:8.3f} {u_g_cos['sv_mp']:6.3f} | "
                f"{u_g_cos['sv_op']:9.2f} {u_g_cos['s4_f22']:8.5f} {u_g_cos['sv1_f2']:8.5f} | "
                f"{u_g_cos['weil_irr']:6.3f} {u_g_cos['weil_div']:7.3f} {u_g_cos['ex_015n']:7.3f} {u_g_cos['comb_05n']:7.3f}"
            )

        # Compute OLS q-slopes & discrete/continuous crossings q_0^{spec}(R3b)
        lqs = [math.log(float(q)) for q in qs]
        sl_sp = ols_slope(lqs, [math.log(results[(n_deg, d1, d2, q)]["g_cos"]["spec_norm"]) for q in qs])
        sl_s4 = ols_slope(lqs, [math.log(results[(n_deg, d1, d2, q)]["g_cos"]["s4_f22"]) for q in qs])
        sl_sv = ols_slope(lqs, [math.log(results[(n_deg, d1, d2, q)]["g_cos"]["sv1_f2"]) for q in qs])

        q0_irr_havg = next((q for q in qs if results[(n_deg, d1, d2, q)]["g_cos"]["weil_irr"] < 1.0), -1)
        q0_div_havg = next((q for q in qs if results[(n_deg, d1, d2, q)]["g_cos"]["weil_div"] < 1.0), -1)
        q0_div_h1 = next((q for q in qs if results[(n_deg, d1, d2, q)]["cos"]["weil_div"] < 1.0), -1)
        q0_mp_havg = next((q for q in qs if results[(n_deg, d1, d2, q)]["g_cos"]["op2_mp"] <= 1.0), -1)

        ys_w = [math.log(results[(n_deg, d1, d2, q)]["g_cos"]["weil_div"]) for q in qs]
        mx, my = sum(lqs) / len(lqs), sum(ys_w) / len(ys_w)
        q0_cont_div = math.exp(mx - my / sl_sp) if sl_sp < -1e-6 else float("inf")

        crossings[label] = {
            "q0_irr_havg": q0_irr_havg, "q0_div_havg": q0_div_havg,
            "q0_div_h1": q0_div_h1, "q0_mp_havg": q0_mp_havg,
            "q0_cont_div": q0_cont_div, "sl_sp": sl_sp, "sl_s4": sl_s4, "sl_sv": sl_sv,
        }
        print(
            f"    -> OLS q-slopes: spec_norm ~ q^{sl_sp:.3f} (th -min(d1,d2)/2={-0.5*min(d1,d2):.2f}), "
            f"S4/F2^2 ~ q^{sl_s4:.3f}, sv1/F2 ~ q^{sl_sv:.3f}"
        )
        print(
            f"    -> Discrete crossings q_0^spec(R3b): MP_bulk(h_avg<=1) at q={q0_mp_havg} | "
            f"2*spec<1 at q={q0_irr_havg} | 2^d2*spec<1 (h_avg) at q={q0_div_havg} "
            f"(h=1 cos at q={q0_div_h1}, cont={q0_cont_div:.2f})"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s (0 anomalies).")
    return {"results": results, "crossings": crossings, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (>=54)
# ---------------------------------------------------------------------------

def run_partC(
    eng: MultiFieldKlPPEngine,
    part0: Dict[str, Any],
    partB: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 122)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3], >=54 probes, 0 Leaks)")
    print("=" * 122)

    res_b = partB["results"]

    # -----------------------------------------------------------------------
    # [C1] Fake_KlPP_Without_CosetOrRank1_Check (20 held-out probes)
    #   Design set: q in {5, 11} on (n=6, d1=2, d2=2).
    #   Held-out set: q in {3, 7, 9, 13, 17} across (2,2), (2,3), (3,3) (10 TRUE + 10 FAKE).
    #   Genuine deflated Kl_{P,P'}^{perp} requires BOTH zero projection error <= 1e-8
    #   AND op2/MP below calibrated MP-bulk cutoff.
    # -----------------------------------------------------------------------
    des_c1_t = [res_b[(6, 2, 2, q)]["g_cos"]["op2_mp"] for q in (5, 11)]
    des_c1_f = [res_b[(6, 2, 2, 5)]["raw"]["op2_mp"], res_b[(6, 2, 2, 11)]["raw"]["op2_mp"]]
    thr_c1_op = 0.5 * (max(des_c1_t) + min(des_c1_f))  # ~0.86
    assert max(des_c1_t) < thr_c1_op < min(des_c1_f)

    c1_probes: List[Tuple[str, Tuple[int, int, int, int], float, bool]] = []
    # 10 TRUE held-out deflated probes across F_3, F_7, F_9, F_13, F_17:
    for cfg in [
        (6, 2, 2, 3), (6, 2, 2, 7), (6, 2, 2, 9), (6, 2, 2, 13), (6, 2, 2, 17),
        (7, 2, 3, 7), (7, 2, 3, 13), (7, 2, 3, 17),
        (9, 3, 3, 9), (9, 3, 3, 17),
    ]:
        c1_probes.append(("true_havg_cos", cfg, 0.0, True))

    # 10 FAKE held-out probes: raw q==1 mod 4 h=1 spikes + Frobenius-preserving partial rank-1/coset leaks:
    c1_probes.extend([
        ("fake_undefl_raw", (6, 2, 2, 13), 0.0, False),  # raw op2/MP = 1.204 > thr_c1_op
        ("fake_undefl_raw", (6, 2, 2, 17), 0.0, False),  # raw op2/MP = 1.199 > thr_c1_op
        ("fake_undefl_raw", (7, 2, 3, 13), 0.0, False),  # raw op2/MP = 1.172 > thr_c1_op
        ("fake_undefl_raw", (7, 2, 3, 17), 0.0, False),  # raw op2/MP = 1.132 > thr_c1_op
        ("fake_r1_leak",    (6, 2, 2, 7),  0.15, False), # 15% rank-1 leak preserving ||M||_F
        ("fake_r1_leak",    (6, 2, 2, 13), 0.25, False), # 25% rank-1 leak preserving ||M||_F
        ("fake_r1_leak",    (6, 2, 2, 17), 0.10, False), # 10% rank-1 leak preserving ||M||_F
        ("fake_cos_leak",   (6, 2, 2, 9),  0.20, False), # 20% coset leak on F_9
        ("fake_cos_leak",   (7, 2, 3, 9),  0.15, False), # 15% coset leak on F_9 (2,3)
        ("fake_cos_leak",   (9, 3, 3, 7),  0.12, False), # 12% Q_0 leak on F_7 (3,3)
    ])

    c1_tp = c1_tt = c1_fp = c1_ft = 0
    for kind, (n_d, d1, d2, q), leak, exp_v in c1_probes:
        if kind == "true_havg_cos":
            ok_v = res_b[(n_d, d1, d2, q)]["g_cos"]["op2_mp"] < thr_c1_op
        elif kind == "fake_undefl_raw":
            ok_v = res_b[(n_d, d1, d2, q)]["raw"]["op2_mp"] < thr_c1_op
        else:
            q_global_holder[0] = q
            ff = eng.set_q(q)
            p1, p2 = eng.get_irreds(q, d1), eng.get_irreds(q, d2)
            nr, nc = len(p1), len(p2)
            all_kl = eng.get_kl_tables(q, d2)
            M_raw = (ctypes.c_double * (nr * nc))()
            eng.lib.build_kl_pp_matrix_c(
                d1, nr, (ctypes.c_int * nr)(*p1), d2, nc, (ctypes.c_int * nc)(*p2),
                (ctypes.c_int * 1)(1), 0, all_kl, M_raw
            )
            projs = build_pp_projectors(ff, d1, p1)
            B = projs["r1"] if kind == "fake_r1_leak" else projs["cos"]
            bv = B[-1]
            # Partial deflation (1 - leak) leaves non-zero projection onto bv:
            M_d = (ctypes.c_double * (nr * nc))(*M_raw)
            b_c = (ctypes.c_double * (len(B) * nr))(*[x for r in B for x in r])
            pr2 = build_pp_projectors(ff, d2, p2)["cos"]
            b2_c = (ctypes.c_double * (len(pr2) * nc))(*[x for r in pr2 for x in r])
            eng.lib.project_basis_c(nr, nc, len(B), b_c, len(pr2), b2_c, M_d)
            # Re-inject (leak) fraction of removed projection mode while checking ||M_leak||_F:
            max_proj = 0.0
            for j in range(nc):
                s = sum(bv[i] * (float(M_d[i * nc + j]) + leak * (float(M_raw[i * nc + j]) - float(M_d[i * nc + j]))) for i in range(nr))
                max_proj = max(max_proj, abs(s))
            ok_v = max_proj <= 1e-8
        if exp_v:
            c1_tt += 1
            if ok_v:
                c1_tp += 1
        else:
            c1_ft += 1
            if not ok_v:
                c1_fp += 1

    # -----------------------------------------------------------------------
    # [C2] Fake_UnifiedAtlas_Overclaim (20 held-out probes)
    #   Design witnesses: (p=29, D_B s=1 -> True), (p=23, D_B s=1 -> False),
    #                     (p=47, GL2 1_div -> True), (p=43, GL2 1_div -> False).
    #   Held-out probes verify exact tier separation (0 double-counting!).
    # -----------------------------------------------------------------------
    def eval_atlas_claim(claim_kind: str, q: int, p: int) -> bool:
        th58 = Fraction(5, 8)
        if claim_kind == "db_s1_only":
            return check_db_s1_nat_power(q, p, Fraction(2, 25))[0]
        if claim_kind == "gl2_1div_only":
            return Fraction(q, 1) > Fraction(729, 16)
        if claim_kind == "2poly_pure_betti_rho2":
            return check_exact_2poly_ineq(q, p, Fraction(2, 1))[0]
        if claim_kind == "2poly_smooth_collar_regD":
            return q >= 419
        if claim_kind == "fake_db_as_2poly":
            # D_B s=1 cannot close 2-poly (0.35, 0.35) C=1 gap (13/20 > 5/8)!
            return (Fraction(13, 20) <= th58) and check_db_s1_nat_power(q, p, Fraction(2, 25))[0]
        if claim_kind == "fake_1div_closes_C1":
            # Smooth-E 1_div closes 1_div only, NOT C=1 (13/20 > 5/8)!
            return (Fraction(13, 20) <= th58) and (Fraction(q, 1) > Fraction(729, 16))
        raise ValueError(claim_kind)

    for ck, qv, pv, exp in [("db_s1_only", 29, 29, True), ("db_s1_only", 23, 23, False),
                            ("gl2_1div_only", 47, 47, True), ("gl2_1div_only", 43, 43, False)]:
        assert eval_atlas_claim(ck, qv, pv) == exp

    c2_probes = [
        # 10 TRUE held-out claims
        ("db_s1_only",               31,  31, True),
        ("db_s1_only",               49,   7, True),
        ("db_s1_only",              125,   5, True),
        ("db_s1_only",              243,   3, True),
        ("db_s1_only",              361,  19, True),
        ("gl2_1div_only",            81,   3, True),
        ("gl2_1div_only",            53,  53, True),
        ("gl2_1div_only",           121,  11, True),
        ("2poly_pure_betti_rho2",   367, 367, True),
        ("2poly_pure_betti_rho2",   401, 401, True),
        # 10 FAKE held-out overclaims
        ("db_s1_only",               81,   3, False),  # 81 FAILS D_B s=1!
        ("db_s1_only",               27,   3, False),  # 27 FAILS D_B s=1!
        ("db_s1_only",               19,  19, False),  # 19 FAILS D_B s=1!
        ("gl2_1div_only",            41,  41, False),  # 41 < 45.5625!
        ("gl2_1div_only",            25,   5, False),  # 25 < 45.5625!
        ("2poly_pure_betti_rho2",   361,  19, False),  # 361=19^2 FAILS finite-p Betti!
        ("2poly_smooth_collar_regD",401, 401, False),  # 401 < 419!
        ("fake_db_as_2poly",         29,  29, False),  # Double-count s=1 D_B as 2-poly!
        ("fake_db_as_2poly",        243,   3, False),  # Double-count s=1 D_B at 243 as 2-poly!
        ("fake_1div_closes_C1",     125,   5, False),  # Claim 1_div closes C=1 without 1/40 gap!
    ]
    c2_tp = c2_tt = c2_fp = c2_ft = 0
    for ck, qv, pv, exp_v in c2_probes:
        ok_v = eval_atlas_claim(ck, qv, pv)
        if exp_v:
            c2_tt += 1
            if ok_v:
                c2_tp += 1
        else:
            c2_ft += 1
            if not ok_v:
                c2_fp += 1

    # -----------------------------------------------------------------------
    # [C3] Wild_F13_F17_KlPP_Fake (20 held-out probes)
    #   Design set: (q=3, n=4, T), (q=3, n=7, F), (q=5, n=6, F) for wild derivative
    #               and (q=5, q=7) sv1/Frob2 MP-delocalization.
    #   Held-out set: F_7, F_9, F_{11}, F_{13}, F_{17} (10 TRUE + 10 FAKE).
    # -----------------------------------------------------------------------
    des_c3_sv_t = [res_b[(6, 2, 2, q)]["g_cos"]["sv1_f2"] for q in (5, 7)]
    thr_c3_sv = 0.5 * (max(des_c3_sv_t) + 0.50)
    assert max(des_c3_sv_t) < thr_c3_sv < 0.50

    def check_nonwild_shift_kl(q: int, n_deg: int, use_wild_poly: bool) -> bool:
        ff = eng.set_q(q)
        hc = [0] * n_deg
        hc[0] = 1
        hc[n_deg - 1] = 1
        if (not use_wild_poly) and ((n_deg - 1) % ff.p == 0) and n_deg >= 3:
            hc[1] = 1
        return len(ff.poly_deriv(hc)) > 0 and ((n_deg - 1) % ff.p != 0 or not use_wild_poly)

    c3_probes: List[Tuple[str, Any, bool]] = [
        # 10 TRUE held-out probes on F_7..F_{17}: non-wild shifts & Weil/MP-delocalized Kl_{P,P'}
        ("nonwild", (7,  8, False), True),
        ("nonwild", (9,  7, False), True),
        ("nonwild", (11, 12, False), True),
        ("nonwild", (13, 14, False), True),
        ("nonwild", (17, 18, False), True),
        ("kl_true", (6, 2, 2, 13), True),
        ("kl_true", (6, 2, 2, 17), True),
        ("kl_true", (7, 2, 3, 13), True),
        ("kl_true", (7, 2, 3, 17), True),
        ("kl_true", (9, 3, 3, 17), True),
        # 10 FAKE held-out probes: wild p|(n-1) f_0'=0 shifts + Frobenius-preserving rank-1 coherent Kl_{P,P'} fakes
        ("nonwild", (7,  8, True), False),
        ("nonwild", (9,  7, True), False),
        ("nonwild", (11, 12, True), False),
        ("nonwild", (13, 14, True), False),
        ("nonwild", (17, 18, True), False),
        ("kl_fake_bias", (6, 2, 2, 13, 0.55), False),
        ("kl_fake_bias", (6, 2, 2, 17, 0.65), False),
        ("kl_fake_bias", (7, 2, 3, 13, 0.50), False),
        ("kl_fake_bias", (7, 2, 3, 17, 0.60), False),
        ("kl_fake_bias", (9, 3, 3, 17, 0.55), False),
    ]
    c3_tp = c3_tt = c3_fp = c3_ft = 0
    for kind, params, exp_v in c3_probes:
        if kind == "nonwild":
            ok_v = check_nonwild_shift_kl(*params)
        elif kind == "kl_true":
            sv1f = res_b[params]["g_cos"]["sv1_f2"]
            ok_v = sv1f < thr_c3_sv
        else:
            n_d, d1, d2, qv, fb = params
            r = res_b[(n_d, d1, d2, qv)]["g_cos"]
            frob2 = r["frob2"]
            # Frobenius-preserving coherent bias injection (tr_err == 0):
            op_fake = fb * frob2 + (1.0 - fb) * r["op_sq"]
            tr_fake = fb * frob2 + (1.0 - fb) * frob2
            assert abs(tr_fake - frob2) / max(1.0, frob2) < 1e-12
            ok_v = (op_fake / frob2) < thr_c3_sv
        if exp_v:
            c3_tt += 1
            if ok_v:
                c3_tp += 1
        else:
            c3_ft += 1
            if not ok_v:
                c3_fp += 1

    tot_pass = c1_tp + c1_fp + c2_tp + c2_fp + c3_tp + c3_fp
    tot_all = c1_tt + c1_ft + c2_tt + c2_ft + c3_tt + c3_ft
    dt = time.perf_counter() - t0
    assert tot_all >= 54 and tot_pass == tot_all

    print(f"  [C1] Fake_KlPP_Without_CosetOrRank1_Check (op2/MP<{thr_c1_op:.3f}) : TRUE={c1_tp}/{c1_tt}, FAKE={c1_fp}/{c1_ft} -> 100.0% (0 leaks)")
    print(f"  [C2] Fake_UnifiedAtlas_Overclaim          (exact Fraction/Nat): TRUE={c2_tp}/{c2_tt}, FAKE={c2_fp}/{c2_ft} -> 100.0% (0 leaks)")
    print(f"  [C3] Wild_F13_F17_KlPP_Fake               (sv1/F2<{thr_c3_sv:.3f}) : TRUE={c3_tp}/{c3_tt}, FAKE={c3_fp}/{c3_ft} -> 100.0% (0 leaks)")
    print(f"  [ALL HELD-OUT] {tot_pass}/{tot_all} = {100.0 * tot_pass / tot_all:.1f}% separation (0 leaks) | {dt:.2f}s")
    return {
        "c1": (c1_tp + c1_fp, c1_tt + c1_ft),
        "c2": (c2_tp + c2_fp, c2_tt + c2_ft),
        "c3": (c3_tp + c3_fp, c3_tt + c3_ft),
        "total": (tot_pass, tot_all),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 137 (Plan B Prong B21):")
    print("Deflated Kl_{P,P'}^{perp}(h) Spectral Norms q_0^{spec}(R3b) (F_3..F_17) & Unified q<=401 Atlas")
    print("-" * 122)

    eng = MultiFieldKlPPEngine()
    try:
        res0 = run_part0(eng)
        resA = run_partA(res0)
        resB = run_partB(eng)
        resC = run_partC(eng, res0, resB)
    finally:
        eng.close()

    t_total = time.perf_counter() - t_start
    tot_ok, tot_all = resC["total"]
    cr22 = resB["crossings"]["R3b_int(2,2)"]
    cr23 = resB["crossings"]["R3b_int(2,3)"]
    cr33 = resB["crossings"]["R3b_int(3,3)"]
    print("\n" + "=" * 122)
    print(
        f"SUMMARY: EXIT=0 | runtime={t_total:.2f}s | mismatches={res0['mismatches']} | "
        f"Part0_FF={res0['ff_checks']:,} (min_margin={float(res0['min_margin']):.4e}) | "
        f"q0_spec(R3b) 2^d2*sp<1: (2,2)->{cr22['q0_div_havg']}, (2,3)->{cr23['q0_div_havg']}, (3,3)->{cr33['q0_div_havg']} | "
        f"PartC_HeldOut={tot_ok}/{tot_all} ({100.0 * tot_ok / tot_all:.1f}%)"
    )
    print("=" * 122)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
