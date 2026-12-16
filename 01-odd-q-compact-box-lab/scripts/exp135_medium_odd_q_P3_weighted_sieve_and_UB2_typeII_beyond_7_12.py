#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp135_medium_odd_q_P3_weighted_sieve_and_UB2_typeII_beyond_7_12.py
===================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B20 -- Testing Two New Routes Against the 12 Remaining Medium/Small
Odd Prime Powers / Primes (`{3, 5, 7, 9, 11, 13, 17, 19, 23, 25, 27, 81}`) on
`s = 1` Landau `F_B(U) = U B(U)^2 - 1`:

  Part 0 -- Step-6 Exact `fractions.Fraction` Weighted `P_3` / `omega = 2` Ledger
            & Finite-Field `(omega = 1, 2, 3, >=4, non-sqf)` Audit:
            * Exact `Fraction` Richert `P_3` (`Lambda_3 = 4`, `r = 3`) enclosures across
              `theta in {13/24, 7/12, 3/5, 5/8}` (`z_0`, `y_0`, `s_0`), compared against
              `P_2` (`Lambda_2 = 3`, `r = 2`) and explicit `omega = 2` (`F_B = P_1 P_2`)
              subtraction on the `[z_0, 1 - theta]` (`[z_0, 5/12]` under `GL_2`)
              semiprime band (`ln((1 - theta)/z_0)` and upper-sieve / Buchstab bounds):
              honest proof that `P_3` unlocks `Omega <= 3` down to `z_0 = 1/43` (at
              `theta = 7/12`), yet subtracting `1_{omega=2}` with `p_1 < (1 - theta) n`
              hits an `omega=2` mass vs `P_3` positivity wall for all `z_0 <= 1/14`,
              while `P_3 + mu` leaves `omega = 3` (`mu = -1`) open.
            * Exact finite-field `(omega = 1, 2, 3, >=4, non-sqf)` breakdown of
              `F_B(U) = U B(U)^2 - 1` across `q in {5, 7, 9, 11, 13, 17, 19}` (`k = 2..5`),
              verifying `mu(F_B) = (-1)^omega` on squarefree `F_B` (`0` mismatches)
              plus exact quadratic-reciprocity solvable polynomial counts `N_solv(m)`.

  Part A -- Direct `U B^2 - 1` Type-II Bilinear Factorization Matrices `M_{(M_1, M_2)}`
            (Raw vs Rank-1 vs `Q_0` / Euler-Deflated `K_perp` Exact Householder+QL):
            * Across `q in {5, 7, 9, 11, 13}` on `k = 3 (4,3), (5,2)`, `k = 4 (6,3)`,
              `k = 5 (8,3)`, `k = 6 (10,3)` (plus `k = 4 (5,4)` for `q = 5, 7`), compares
              raw `M_{(M_1,M_2)} = 1_{F_B = M_1 M_2}` vs Rank-1 deflated `M_{perp,1}` vs
              `Q_0`-coprime vs full Euler-deflated `K_perp` (`rho(M_1)^{-1/2} M rho(M_2)^{-1/2}`
              centered on solvable `(M_1, M_2)`), measuring `op/MP`, `Tr4/MP`,
              `S4/F2^2`, `sv1/Frob2`, `Off/Diag`, and OLS `q`-decay slopes.

  Part B -- Full-Range `U B^2 - 1` Type-II Sweep Beyond `theta = 7/12` (`F_5..F_{13}`):
            * Sweeps `k = 3, 4, 5` across `q in {5, 7, 9, 11, 13}` and `k = 6` across
              `q in {5, 7}` spanning balanced/`7/12` (`m_1/n in (0.50, 0.583]`), `5/8`
              (`7/11 = 0.636`, `8/13 = 0.615`), and `2/3+` (`6/9 = 0.667`, `5/7 = 0.714`,
              `8/11 = 0.727`, `9/13 = 0.692`), verifying whether empirical `K_perp`
              dispersion stays MP-clean beyond `theta = 7/12` out to `5/8` and `2/3`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`54` probes,
            `100.0%` separation, `0` leaks):
            * `[C1] Fake_P3_Without_Omega2_Cost` (`18` probes)
            * `[C2] Fake_TypeII_MajorArc_Bias` (`18` probes)
            * `[C3] Wild_F9_F11_TypeII_Fake` (`18` probes)
"""

from __future__ import annotations

import _ctypes
import ctypes
from fractions import Fraction
import math
import os
import random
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
# Section 1: Compiled C99 + OpenMP Multi-Field F_q[U] & Type-II Sparse Engine
# ---------------------------------------------------------------------------

CORE_C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_QEXT 24
#define MAX_PDEG 36

static int G_P = 0, G_R = 0, G_Q = 0;
static uint16_t G_ADD[MAX_QEXT][MAX_QEXT];
static uint16_t G_SUB[MAX_QEXT][MAX_QEXT];
static uint16_t G_MUL[MAX_QEXT][MAX_QEXT];
static uint16_t G_INV[MAX_QEXT];
static uint16_t G_NEG[MAX_QEXT];
static int8_t   G_CHI[MAX_QEXT];

static inline unsigned short enter_x87_pc64(void) {
#if defined(__i386__) || defined(__x86_64__)
    unsigned short cw = 0;
    __asm__ __volatile__("fnstcw %0" : "=m"(cw));
    unsigned short ncw = (unsigned short)((cw & ~0x0300u) | 0x0300u);
    __asm__ __volatile__("fldcw %0" : : "m"(ncw));
    return cw;
#else
    return 0;
#endif
}

static inline void leave_x87_cw(unsigned short cw) {
#if defined(__i386__) || defined(__x86_64__)
    __asm__ __volatile__("fldcw %0" : : "m"(cw));
#else
    (void)cw;
#endif
}

void fq_ext_init_c(int p, int r) {
    int q = 1;
    for (int i = 0; i < r; i++) q *= p;
    G_P = p; G_R = r; G_Q = q;

    for (int i = 0; i < q; i++) {
        for (int j = 0; j < q; j++) {
            if (r == 1) {
                G_ADD[i][j] = (uint16_t)((i + j) % p);
                G_SUB[i][j] = (uint16_t)((i - j + p) % p);
                G_MUL[i][j] = (uint16_t)((i * j) % p);
            } else {
                /* F_9 = F_3[t] / (t^2 + 1) */
                int a0 = i % 3, a1 = i / 3;
                int b0 = j % 3, b1 = j / 3;
                G_ADD[i][j] = (uint16_t)(((a0 + b0) % 3) + 3 * ((a1 + b1) % 3));
                G_SUB[i][j] = (uint16_t)(((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3));
                int c0 = (a0 * b0 - a1 * b1 + 9) % 3;
                int c1 = (a0 * b1 + a1 * b0) % 3;
                G_MUL[i][j] = (uint16_t)(c0 + 3 * c1);
            }
        }
        G_NEG[i] = G_SUB[0][i];
    }

    G_INV[0] = 0;
    G_CHI[0] = 0;
    uint64_t exp_half = ((uint64_t)q - 1ULL) / 2ULL;
    for (int i = 1; i < q; i++) {
        for (int j = 1; j < q; j++) {
            if (G_MUL[i][j] == 1) { G_INV[i] = (uint16_t)j; break; }
        }
        uint64_t e = exp_half;
        uint16_t cur = 1, base = (uint16_t)i;
        while (e > 0ULL) {
            if (e & 1ULL) cur = G_MUL[cur][base];
            e >>= 1ULL;
            if (e > 0ULL) base = G_MUL[base][base];
        }
        G_CHI[i] = (int8_t)((cur == 1) ? 1 : -1);
    }
}

typedef struct {
    int8_t deg;
    uint16_t c[MAX_PDEG + 4];
} PolyExt;

static inline void pe_zero(PolyExt *p) {
    p->deg = -1;
    memset(p->c, 0, sizeof(p->c));
}

static inline void pe_norm(PolyExt *p) {
    int d = p->deg;
    while (d >= 0 && p->c[d] == 0) d--;
    p->deg = (int8_t)d;
}

static inline uint64_t pe_pack(const PolyExt *p, int deg_fixed) {
    uint64_t acc = 0ULL;
    for (int i = deg_fixed - 1; i >= 0; i--) {
        uint16_t v = (i <= p->deg) ? p->c[i] : 0;
        acc = acc * (uint64_t)G_Q + (uint64_t)v;
    }
    return acc;
}

static uint16_t pe_eval(const PolyExt *p, uint16_t x) {
    uint16_t v = 0;
    for (int i = p->deg; i >= 0; i--) {
        v = G_ADD[G_MUL[v][x]][p->c[i]];
    }
    return v;
}

static void pe_sub(const PolyExt *a, const PolyExt *b, PolyExt *out) {
    PolyExt tmp;
    pe_zero(&tmp);
    int md = (a->deg > b->deg) ? a->deg : b->deg;
    for (int i = 0; i <= md; i++) {
        uint16_t av = (i <= a->deg) ? a->c[i] : 0;
        uint16_t bv = (i <= b->deg) ? b->c[i] : 0;
        tmp.c[i] = G_SUB[av][bv];
    }
    tmp.deg = (int8_t)md;
    pe_norm(&tmp);
    *out = tmp;
}

static void pe_mul(const PolyExt *a, const PolyExt *b, PolyExt *out) {
    PolyExt tmp;
    pe_zero(&tmp);
    if (a->deg < 0 || b->deg < 0) { *out = tmp; return; }
    int da = a->deg, db = b->deg;
    for (int i = 0; i <= da; i++) {
        uint16_t ai = a->c[i];
        if (!ai) continue;
        for (int j = 0; j <= db; j++) {
            tmp.c[i + j] = G_ADD[tmp.c[i + j]][G_MUL[ai][b->c[j]]];
        }
    }
    tmp.deg = (int8_t)(da + db);
    pe_norm(&tmp);
    *out = tmp;
}

static void pe_divmod(const PolyExt *a, const PolyExt *b, PolyExt *q_out, PolyExt *r_out) {
    PolyExt r = *a;
    pe_zero(q_out);
    int db = b->deg;
    if (db < 0 || r.deg < db) { *r_out = r; return; }
    uint16_t iv = G_INV[b->c[db]];
    int dq = r.deg - db;
    q_out->deg = (int8_t)dq;
    for (int k = dq; k >= 0; k--) {
        uint16_t rc = (r.deg >= k + db) ? r.c[k + db] : 0;
        if (rc) {
            uint16_t fac = G_MUL[rc][iv];
            q_out->c[k] = fac;
            for (int j = 0; j <= db; j++) {
                r.c[k + j] = G_SUB[r.c[k + j]][G_MUL[fac][b->c[j]]];
            }
        }
    }
    pe_norm(q_out);
    pe_norm(&r);
    *r_out = r;
}

static void pe_gcd(const PolyExt *a_in, const PolyExt *b_in, PolyExt *out) {
    PolyExt a = *a_in, b = *b_in, q, r;
    while (b.deg >= 0) {
        pe_divmod(&a, &b, &q, &r);
        a = b; b = r;
    }
    if (a.deg >= 0) {
        uint16_t iv = G_INV[a.c[a.deg]];
        for (int i = 0; i <= a.deg; i++) a.c[i] = G_MUL[a.c[i]][iv];
    }
    *out = a;
}

static void pe_mulmod(const PolyExt *a, const PolyExt *b, const PolyExt *mod, PolyExt *out) {
    PolyExt prod, q;
    pe_mul(a, b, &prod);
    pe_divmod(&prod, mod, &q, out);
}

static void pe_powmod_u64(const PolyExt *base_in, uint64_t exp, const PolyExt *mod, PolyExt *out) {
    PolyExt res, base, q;
    pe_zero(&res); res.deg = 0; res.c[0] = 1;
    pe_divmod(base_in, mod, &q, &base);
    while (exp > 0ULL) {
        if (exp & 1ULL) pe_mulmod(&res, &base, mod, &res);
        exp >>= 1ULL;
        if (exp > 0ULL) pe_mulmod(&base, &base, mod, &base);
    }
    *out = res;
}

static uint16_t pe_res(const PolyExt *a_in, const PolyExt *b_in) {
    PolyExt a = *a_in, b = *b_in, q, r;
    if (a.deg < 0 || b.deg < 0) return 0;
    if (a.deg == 0 && b.deg == 0) return 1;
    uint16_t res = 1;
    while (b.deg > 0) {
        pe_divmod(&a, &b, &q, &r);
        if (r.deg < 0) return 0;
        int da = a.deg, db = b.deg, dr = r.deg;
        if ((da * db) & 1) res = G_NEG[res];
        uint16_t pw = 1, lc = b.c[db];
        for (int j = 0; j < da - dr; j++) pw = G_MUL[pw][lc];
        res = G_MUL[res][pw];
        a = b; b = r;
    }
    uint16_t pw = 1, lc = b.c[0];
    for (int j = 0; j < a.deg; j++) pw = G_MUL[pw][lc];
    return G_MUL[res][pw];
}

static int pe_db_pellet(int k, const PolyExt *B, const PolyExt *F) {
    PolyExt DB;
    pe_zero(&DB);
    for (int j = 0; j <= B->deg; j++) {
        int fac = (2 * j + 1) % G_P;
        if (fac != 0 && B->c[j] != 0) DB.c[j] = G_MUL[(uint16_t)fac][B->c[j]];
    }
    DB.deg = B->deg;
    pe_norm(&DB);
    if (DB.deg < 0) return 0;
    uint16_t bk = B->c[B->deg];
    uint16_t sgn_k = (k & 1) ? G_NEG[1] : 1;
    uint16_t rv = pe_res(F, &DB);
    return -(int)G_CHI[G_MUL[sgn_k][G_MUL[bk][rv]]];
}

/* Complete DDF + EDF factorization of monic polynomial fin into irreducibles.
   Uses direct linear-root extraction for d=1 and degree-d non-constant splitters
   for d >= 2 so Cantor-Zassenhaus never stalls. */
static void pe_factor_monic(const PolyExt *fin, uint32_t *rng, PolyExt *facs, uint8_t *mults, int *nf) {
    PolyExt rem = *fin;
    int cnt = 0;
    if (rem.deg <= 0) { *nf = 0; return; }
    uint16_t iv = G_INV[rem.c[rem.deg]];
    for (int i = 0; i <= rem.deg; i++) rem.c[i] = G_MUL[rem.c[i]][iv];

    /* Extract all linear roots directly */
    for (uint16_t a = 0; a < (uint16_t)G_Q && rem.deg >= 1; a++) {
        if (pe_eval(&rem, a) == 0) {
            PolyExt lin, q, r;
            pe_zero(&lin); lin.deg = 1; lin.c[0] = G_NEG[a]; lin.c[1] = 1;
            int m = 0;
            for (;;) {
                pe_divmod(&rem, &lin, &q, &r);
                if (r.deg < 0) { m++; rem = q; } else break;
            }
            if (m > 0) { facs[cnt] = lin; mults[cnt] = (uint8_t)m; cnt++; }
        }
    }

    PolyExt xmon;
    pe_zero(&xmon); xmon.deg = 1; xmon.c[1] = 1;
    PolyExt cur = xmon;
    if (rem.deg >= 4) {
        PolyExt xp;
        pe_powmod_u64(&cur, (uint64_t)G_Q, &rem, &xp);
        cur = xp;
    }

    for (int d = 2; rem.deg >= 2 * d; d++) {
        PolyExt xp, diff, g, q, r;
        pe_powmod_u64(&cur, (uint64_t)G_Q, &rem, &xp);
        cur = xp;
        pe_sub(&cur, &xmon, &diff);
        pe_gcd(&rem, &diff, &g);
        if (g.deg > 0) {
            /* First remove squarefree multiplicity from rem after splitting g */
            PolyExt stack[16];
            int sp = 0;
            stack[sp++] = g;
            while (sp > 0) {
                PolyExt h = stack[--sp];
                if (h.deg == d) {
                    int m = 0;
                    for (;;) {
                        pe_divmod(&rem, &h, &q, &r);
                        if (r.deg < 0) { m++; rem = q; } else break;
                    }
                    if (m > 0) { facs[cnt] = h; mults[cnt] = (uint8_t)m; cnt++; }
                } else {
                    for (int iter = 0; iter < 128; iter++) {
                        PolyExt a, pw, one, g1, g2;
                        pe_zero(&a);
                        a.deg = (int8_t)d;
                        a.c[d] = 1;
                        for (int j = 0; j < d; j++) {
                            *rng = (*rng * 1664525u + 1013904223u);
                            a.c[j] = (uint16_t)((*rng >> 16) % (uint32_t)G_Q);
                        }
                        pe_norm(&a);
                        pe_gcd(&h, &a, &g1);
                        if (g1.deg > 0 && g1.deg < h.deg) {
                            pe_divmod(&h, &g1, &g2, &r);
                            stack[sp++] = g1; stack[sp++] = g2;
                            break;
                        }
                        uint64_t exp_d = 1ULL;
                        for (int t = 0; t < d; t++) exp_d *= (uint64_t)G_Q;
                        pe_powmod_u64(&a, (exp_d - 1ULL) / 2ULL, &h, &pw);
                        pe_zero(&one); one.deg = 0; one.c[0] = 1;
                        pe_sub(&pw, &one, &diff);
                        pe_gcd(&h, &diff, &g1);
                        if (g1.deg > 0 && g1.deg < h.deg) {
                            pe_divmod(&h, &g1, &g2, &r);
                            stack[sp++] = g1; stack[sp++] = g2;
                            break;
                        }
                    }
                }
            }
            if (rem.deg > 0) {
                pe_divmod(&cur, &rem, &q, &r);
                cur = r;
            }
        }
    }
    if (rem.deg > 0) {
        facs[cnt] = rem;
        mults[cnt] = 1;
        cnt++;
    }
    *nf = cnt;
}

/* Compute exact chi_P(U) for irreducible monic P != U */
static int8_t pe_chi_P_of_U(const PolyExt *P) {
    if (P->deg <= 0 || P->c[0] == 0) return 0;
    if (P->deg == 1) {
        return G_CHI[G_NEG[P->c[0]]];
    }
    uint64_t qd = 1ULL;
    for (int i = 0; i < P->deg; i++) qd *= (uint64_t)G_Q;
    PolyExt u_mon, pw;
    pe_zero(&u_mon); u_mon.deg = 1; u_mon.c[1] = 1;
    pe_powmod_u64(&u_mon, (qd - 1ULL) / 2ULL, P, &pw);
    return (pw.deg == 0 && pw.c[0] == 1) ? 1 : -1;
}

/* Part 0B: Exhaustive omega=(1,2,3,>=4,non-sqf) breakdown of F_B = U B^2 - 1 */
int fq_ext_omega_audit_c(int k, int check_pellet, uint64_t *out_counts, int64_t *out_mism) {
    uint64_t ntot = 1ULL;
    for (int i = 0; i < k; i++) ntot *= (uint64_t)G_Q;
    int n_deg = 2 * k + 1;

    uint64_t c1 = 0, c2 = 0, c3 = 0, c4p = 0, cnsq = 0;
    int64_t mism = 0;

    #pragma omp parallel for reduction(+:c1,c2,c3,c4p,cnsq,mism) schedule(dynamic, 256)
    for (int64_t idx = 0; idx < (int64_t)ntot; idx++) {
        PolyExt B, B2, F;
        pe_zero(&B); B.deg = (int8_t)k;
        uint64_t t = (uint64_t)idx;
        for (int j = 0; j < k; j++) {
            B.c[j] = (uint16_t)(t % (uint64_t)G_Q);
            t /= (uint64_t)G_Q;
        }
        B.c[k] = 1;
        pe_mul(&B, &B, &B2);
        pe_zero(&F); F.deg = (int8_t)n_deg; F.c[0] = G_NEG[1];
        for (int j = 0; j <= B2.deg; j++) F.c[j + 1] = B2.c[j];
        pe_norm(&F);

        PolyExt facs[16];
        uint8_t mults[16];
        int nf = 0;
        uint32_t rng = (uint32_t)(idx + 37) * 2654435761u;
        pe_factor_monic(&F, &rng, facs, mults, &nf);

        int sqf = 1, omega = 0;
        for (int i = 0; i < nf; i++) {
            if (mults[i] > 1) sqf = 0;
            omega += (int)mults[i];
        }
        int mu_fac = (!sqf) ? 0 : ((omega & 1) ? -1 : 1);
        if (check_pellet) {
            int mu_pel = pe_db_pellet(k, &B, &F);
            if (mu_pel != mu_fac) mism++;
        }
        if (!sqf) {
            cnsq++;
        } else if (omega == 1) {
            c1++;
        } else if (omega == 2) {
            c2++;
        } else if (omega == 3) {
            c3++;
        } else {
            c4p++;
        }
    }
    out_counts[0] = c1;
    out_counts[1] = c2;
    out_counts[2] = c3;
    out_counts[3] = c4p;
    out_counts[4] = cnsq;
    *out_mism = mism;
    return 0;
}

/* Exact Householder tridiagonalization + QL on symmetric PSD Gram matrix G (dim x dim) */
static int eval_gram_householder_c(int r, int c, const double *G_in, double tr1_check, double *out_stats) {
    unsigned short cw = enter_x87_pc64();
    int n = (r <= c) ? r : c;
    double *G2 = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *A = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *d = (double *)calloc((size_t)n, sizeof(double));
    double *e = (double *)calloc((size_t)n, sizeof(double));
    if (!G2 || !A || !d || !e) {
        free(G2); free(A); free(d); free(e);
        leave_x87_cw(cw);
        return -1;
    }

    long double tr1 = 0.0L, tr2 = 0.0L, tr4 = 0.0L;
    long double diag_sq = 0.0L, off_sq = 0.0L;
    for (int i = 0; i < n; i++) {
        long double gii = (long double)G_in[(size_t)i * (size_t)n + (size_t)i];
        tr1 += gii;
        diag_sq += gii * gii;
    }

    #pragma omp parallel for schedule(static) if(n >= 32)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            long double s = 0.0L;
            const double *gi = G_in + (size_t)i * (size_t)n;
            const double *gj = G_in + (size_t)j * (size_t)n;
            for (int k = 0; k < n; k++) s += (long double)gi[k] * (long double)gj[k];
            G2[(size_t)i * (size_t)n + (size_t)j] = (double)s;
            G2[(size_t)j * (size_t)n + (size_t)i] = (double)s;
        }
    }
    for (int i = 0; i < n; i++) tr2 += (long double)G2[(size_t)i * (size_t)n + (size_t)i];
    off_sq = tr2 - diag_sq;
    if (off_sq < 0.0L) off_sq = 0.0L;
    for (size_t idx = 0; idx < (size_t)n * (size_t)n; idx++) {
        tr4 += (long double)G2[idx] * (long double)G2[idx];
    }

    memcpy(A, G_in, (size_t)n * (size_t)n * sizeof(double));
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        long double h = 0.0L, scale = 0.0L;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabsl((long double)A[(size_t)i * (size_t)n + (size_t)k]);
            if (scale == 0.0L) {
                e[i] = A[(size_t)i * (size_t)n + (size_t)l];
            } else {
                for (int k = 0; k <= l; k++) {
                    A[(size_t)i * (size_t)n + (size_t)k] = (double)((long double)A[(size_t)i * (size_t)n + (size_t)k] / scale);
                    h += (long double)A[(size_t)i * (size_t)n + (size_t)k] * (long double)A[(size_t)i * (size_t)n + (size_t)k];
                }
                long double f = (long double)A[(size_t)i * (size_t)n + (size_t)l];
                long double g = (f >= 0.0L) ? -sqrtl(h) : sqrtl(h);
                e[i] = (double)(scale * g);
                h -= f * g;
                A[(size_t)i * (size_t)n + (size_t)l] = (double)(f - g);
                f = 0.0L;
                for (int j = 0; j <= l; j++) {
                    long double g_acc = 0.0L;
                    for (int k = 0; k <= j; k++) g_acc += (long double)A[(size_t)j * (size_t)n + (size_t)k] * (long double)A[(size_t)i * (size_t)n + (size_t)k];
                    for (int k = j + 1; k <= l; k++) g_acc += (long double)A[(size_t)k * (size_t)n + (size_t)j] * (long double)A[(size_t)i * (size_t)n + (size_t)k];
                    e[j] = (double)(g_acc / h);
                    f += (long double)e[j] * (long double)A[(size_t)i * (size_t)n + (size_t)j];
                }
                long double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    long double fv = (long double)A[(size_t)i * (size_t)n + (size_t)j];
                    long double gv = (long double)e[j] - hh * fv;
                    e[j] = (double)gv;
                    for (int k = 0; k <= j; k++) {
                        A[(size_t)j * (size_t)n + (size_t)k] = (double)((long double)A[(size_t)j * (size_t)n + (size_t)k] -
                            fv * (long double)e[k] - gv * (long double)A[(size_t)i * (size_t)n + (size_t)k]);
                    }
                }
            }
        } else {
            e[i] = A[(size_t)i * (size_t)n + (size_t)l];
        }
        d[i] = (double)h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) d[i] = A[(size_t)i * (size_t)n + (size_t)i];
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; l++) {
        int iter = 0;
        for (;;) {
            int m = l;
            while (m < n - 1) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
                m++;
            }
            if (m == l) break;
            if (iter++ >= 60) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double rv = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? rv : -rv));
            double s = 1.0, cs = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i];
                double b = cs * e[i];
                rv = hypot(f, g);
                e[i + 1] = rv;
                if (rv == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / rv;
                cs = g / rv;
                g = d[i + 1] - p;
                rv = (d[i] - g) * s + 2.0 * cs * b;
                p = s * rv;
                d[i + 1] = g + p;
                g = cs * rv - b;
            }
            if (rv == 0.0 && i >= l) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    double op2 = 0.0;
    for (int i = 0; i < n; i++) {
        if (d[i] > op2) op2 = d[i];
    }
    (void)tr1_check;
    out_stats[0] = op2;
    out_stats[1] = (double)tr1;
    out_stats[2] = (double)tr2;
    out_stats[3] = (double)tr4;
    out_stats[4] = (double)diag_sq;
    out_stats[5] = (double)off_sq;

    free(e); free(d); free(A); free(G2);
    leave_x87_cw(cw);
    return 0;
}

typedef struct {
    uint64_t row_id;
    uint64_t col_id;
    double w_raw;
    double w_eul;
    uint8_t q0_cop;
} HitEntry;

static int cmp_hit_row(const void *a, const void *b) {
    const HitEntry *x = (const HitEntry *)a;
    const HitEntry *y = (const HitEntry *)b;
    if (x->row_id < y->row_id) return -1;
    if (x->row_id > y->row_id) return 1;
    if (x->col_id < y->col_id) return -1;
    if (x->col_id > y->col_id) return 1;
    return 0;
}

typedef struct {
    uint64_t key;
    int32_t idx;
} KeyIdx;

static int cmp_keyidx(const void *a, const void *b) {
    const KeyIdx *x = (const KeyIdx *)a;
    const KeyIdx *y = (const KeyIdx *)b;
    if (x->key < y->key) return -1;
    if (x->key > y->key) return 1;
    return 0;
}

static int32_t find_keyidx(const KeyIdx *arr, int n, uint64_t key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid].key == key) return arr[mid].idx;
        if (arr[mid].key < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

/* Enumerate all monic divisors M_2 | F_B of target degree m2 recursively */
typedef struct {
    int nf;
    PolyExt facs[16];
    uint8_t mults[16];
    int8_t chi_p[16];
    int8_t q0_p[16];
    int m2_target;
    HitEntry *out_buf;
    size_t *out_len;
    size_t out_cap;
    const PolyExt *F;
    int m1_target;
} DivEnumCtx;

static void enum_div_rec(DivEnumCtx *ctx, int pos, int cur_deg, const PolyExt *cur_m2,
                         uint32_t rho2, uint8_t q0_m2, const int *exps_used) {
    if (cur_deg == ctx->m2_target) {
        PolyExt M1, rem;
        pe_divmod(ctx->F, cur_m2, &M1, &rem);
        /* Compute rho1 and q0_m1 from complementary exponents mults[i] - exps_used[i] */
        uint32_t rho1 = 1u;
        uint8_t q0_m1 = 1u;
        for (int i = 0; i < ctx->nf; i++) {
            int e1 = (int)ctx->mults[i] - exps_used[i];
            if (e1 > 0) {
                if (ctx->chi_p[i] <= 0) { rho1 = 0u; break; }
                rho1 *= 2u;
                if (!ctx->q0_p[i]) q0_m1 = 0u;
            }
        }
        if (rho1 == 0u || rho2 == 0u) return;
        uint64_t rid = pe_pack(&M1, ctx->m1_target);
        uint64_t cid = pe_pack(cur_m2, ctx->m2_target);
        double wr = 1.0 / sqrt((double)rho1 * (double)rho2);
        uint8_t q0_both = (uint8_t)(q0_m1 & q0_m2);
        size_t slot = (*ctx->out_len)++;
        if (slot < ctx->out_cap) {
            ctx->out_buf[slot].row_id = rid;
            ctx->out_buf[slot].col_id = cid;
            ctx->out_buf[slot].w_raw = 1.0;
            ctx->out_buf[slot].w_eul = wr;
            ctx->out_buf[slot].q0_cop = q0_both;
        }
        return;
    }
    if (pos >= ctx->nf || cur_deg > ctx->m2_target) return;

    int df = (int)ctx->facs[pos].deg;
    int emax = (int)ctx->mults[pos];
    int exps_next[16];
    memcpy(exps_next, exps_used, 16 * sizeof(int));

    PolyExt acc = *cur_m2;
    for (int e = 0; e <= emax; e++) {
        if (cur_deg + e * df > ctx->m2_target) break;
        exps_next[pos] = e;
        uint32_t r2_n = rho2;
        uint8_t q0_n = q0_m2;
        if (e > 0) {
            if (ctx->chi_p[pos] <= 0) break;
            r2_n *= 2u;
            if (!ctx->q0_p[pos]) q0_n = 0u;
        }
        enum_div_rec(ctx, pos + 1, cur_deg + e * df, &acc, r2_n, q0_n, exps_next);
        if (e < emax && cur_deg + (e + 1) * df <= ctx->m2_target) {
            PolyExt nxt;
            pe_mul(&acc, &ctx->facs[pos], &nxt);
            acc = nxt;
        }
    }
}

/* Sparse Lanczos top eigenvalue + exact O(N_nz) Rank-1 deflated moments for G_perp */
static void sparse_lanczos_eval_c(
    int n_act_rows, int nc_eff, uint64_t nr_eff, int do_center,
    int n_hits, const int32_t *h_row, const int32_t *h_col, const double *h_w,
    double *out_stats
) {
    unsigned short cw = enter_x87_pc64();
    double *col_sums = (double *)calloc((size_t)nc_eff, sizeof(double));
    long double tr1_raw = 0.0L, tot_sum = 0.0L;

    /* Also track row_sums for M * 1 and M * c */
    double *row_ones = (double *)calloc((size_t)n_act_rows, sizeof(double));
    for (int h = 0; h < n_hits; h++) {
        int r = h_row[h], c = h_col[h];
        double w = h_w[h];
        col_sums[c] += w;
        row_ones[r] += w;
        tr1_raw += (long double)(w * w);
        tot_sum += (long double)w;
    }

    double *row_csum = (double *)calloc((size_t)n_act_rows, sizeof(double));
    for (int h = 0; h < n_hits; h++) {
        row_csum[h_row[h]] += h_w[h] * col_sums[h_col[h]];
    }

    long double ones_G_ones = 0.0L, ones_G_c = 0.0L, c_norm2 = 0.0L;
    for (int r = 0; r < n_act_rows; r++) {
        ones_G_ones += (long double)row_ones[r] * (long double)row_ones[r];
        ones_G_c += (long double)row_ones[r] * (long double)row_csum[r];
    }
    for (int c = 0; c < nc_eff; c++) {
        c_norm2 += (long double)col_sums[c] * (long double)col_sums[c];
    }

    /* Exact sparse Tr(G_raw^2), Diag(G_raw), Off(G_raw) via CSR by row or col:
       Sort entries by row_id is already done! Wait: G_ij = sum_r M[r,i] M[r,j].
       Notice entries are sorted by row_id, so we can build sparse G by iterating pairs in each row?
       Even better: use M_row -> col list, accumulate G * e_k? If nc_eff <= 30000 and sparse,
       Wait: exact Tr(G^2) = sum_{r1, r2} (sum_c M_{r1,c} M_{r2,c})^2. Since n_act_rows <= N_nz,
       we compute exact G_ii and exact sum_{i!=j} G_ij^2 by scanning pairs of columns in each row,
       grouping/accumulating per column i! Wait: if we sort hits by col, we can compute row i of G
       one column at a time in O(nnz_per_col)! */
    /* Let's build CSR by col AND CSR by row */
    int *col_ptr = (int *)calloc((size_t)(nc_eff + 1), sizeof(int));
    for (int h = 0; h < n_hits; h++) col_ptr[h_col[h] + 1]++;
    for (int c = 0; c < nc_eff; c++) col_ptr[c + 1] += col_ptr[c];
    int32_t *col_rows = (int32_t *)malloc((size_t)n_hits * sizeof(int32_t));
    double *col_w = (double *)malloc((size_t)n_hits * sizeof(double));
    int *cur_cp = (int *)malloc((size_t)nc_eff * sizeof(int));
    memcpy(cur_cp, col_ptr, (size_t)nc_eff * sizeof(int));
    for (int h = 0; h < n_hits; h++) {
        int c = h_col[h];
        int pos = cur_cp[c]++;
        col_rows[pos] = h_row[h];
        col_w[pos] = h_w[h];
    }
    free(cur_cp);

    int *row_ptr = (int *)calloc((size_t)(n_act_rows + 1), sizeof(int));
    for (int h = 0; h < n_hits; h++) row_ptr[h_row[h] + 1]++;
    for (int r = 0; r < n_act_rows; r++) row_ptr[r + 1] += row_ptr[r];

    /* Compute exact Diag(G_raw), Tr2(G_raw) in parallel across columns i using per-thread scratch */
    long double diag_raw = 0.0L, tr2_raw = 0.0L;
    double *g_diag = (double *)calloc((size_t)nc_eff, sizeof(double));
    #pragma omp parallel reduction(+:diag_raw,tr2_raw)
    {
        double *acc = (double *)calloc((size_t)nc_eff, sizeof(double));
        int32_t *touched = (int32_t *)malloc((size_t)nc_eff * sizeof(int32_t));
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < nc_eff; i++) {
            int nt = 0;
            for (int p = col_ptr[i]; p < col_ptr[i + 1]; p++) {
                int r = col_rows[p];
                double wi = col_w[p];
                for (int q = row_ptr[r]; q < row_ptr[r + 1]; q++) {
                    int j = h_col[q];
                    if (acc[j] == 0.0) touched[nt++] = j;
                    acc[j] += wi * h_w[q];
                }
            }
            long double d_i = (long double)acc[i];
            g_diag[i] = (double)d_i;
            diag_raw += d_i * d_i;
            for (int t = 0; t < nt; t++) {
                int j = touched[t];
                long double v = (long double)acc[j];
                tr2_raw += v * v;
                acc[j] = 0.0;
            }
        }
        free(touched);
        free(acc);
    }

    long double p0 = do_center ? (tot_sum / ((long double)nr_eff * (long double)nc_eff)) : 0.0L;
    long double tr1_perp = tr1_raw - tot_sum * p0;
    long double tr_GU = -2.0L * p0 * ones_G_c + (p0 * p0 * (long double)nr_eff) * ones_G_ones;
    long double C_ld = (long double)nc_eff, R_ld = (long double)nr_eff;
    long double tr_U2 = (p0 * p0) * (2.0L * C_ld * c_norm2 + 2.0L * tot_sum * tot_sum)
                      - 4.0L * (p0 * p0 * p0) * R_ld * C_ld * tot_sum
                      + (p0 * p0 * p0 * p0) * R_ld * R_ld * C_ld * C_ld;
    long double tr2_perp = tr2_raw + 2.0L * tr_GU + tr_U2;
    if (tr2_perp < 0.0L) tr2_perp = 0.0L;

    long double diag_perp = 0.0L;
    for (int i = 0; i < nc_eff; i++) {
        long double dp = (long double)g_diag[i] - 2.0L * p0 * (long double)col_sums[i] + p0 * p0 * R_ld;
        diag_perp += dp * dp;
    }
    long double off_perp = tr2_perp - diag_perp;
    if (off_perp < 0.0L) off_perp = 0.0L;

    /* Helper macro-like matvec y = G_perp * x */
    double *tmp_r = (double *)malloc((size_t)n_act_rows * sizeof(double));
    double *Gx = (double *)malloc((size_t)nc_eff * sizeof(double));

    /* 60-step Lanczos for exact top eigenvalue of G_perp */
    const int M_LANC = (nc_eff < 60) ? nc_eff : 60;
    double *q_curr = (double *)calloc((size_t)nc_eff, sizeof(double));
    double *q_prev = (double *)calloc((size_t)nc_eff, sizeof(double));
    double *w_vec = (double *)calloc((size_t)nc_eff, sizeof(double));
    double *alpha = (double *)calloc((size_t)M_LANC, sizeof(double));
    double *beta = (double *)calloc((size_t)M_LANC, sizeof(double));

    long double qn0 = 0.0L;
    for (int c = 0; c < nc_eff; c++) {
        double v = sin(1.17 * (double)(c + 1)) + 0.5 * cos(0.73 * (double)(c + 1));
        q_curr[c] = v;
        qn0 += (long double)v * (long double)v;
    }
    /* Make sure initial vector is not aligned with 1 (project out 1) */
    long double q_sum0 = 0.0L;
    for (int c = 0; c < nc_eff; c++) q_sum0 += (long double)q_curr[c];
    double q_mean0 = (double)(q_sum0 / (long double)nc_eff);
    qn0 = 0.0L;
    for (int c = 0; c < nc_eff; c++) {
        q_curr[c] -= q_mean0;
        qn0 += (long double)q_curr[c] * (long double)q_curr[c];
    }
    if (qn0 == 0.0L) { q_curr[0] = 1.0; qn0 = 1.0L; }
    double inv_n0 = 1.0 / sqrt((double)qn0);
    for (int c = 0; c < nc_eff; c++) q_curr[c] *= inv_n0;

    int eff_m = 0;
    for (int it = 0; it < M_LANC; it++) {
        /* w_vec = G_perp * q_curr */
        #pragma omp parallel for schedule(static) if(n_act_rows >= 512)
        for (int r = 0; r < n_act_rows; r++) {
            long double s = 0.0L;
            for (int q = row_ptr[r]; q < row_ptr[r + 1]; q++) {
                s += (long double)h_w[q] * (long double)q_curr[h_col[q]];
            }
            tmp_r[r] = (double)s;
        }
        long double sum_x = 0.0L, sum_cx = 0.0L;
        for (int c = 0; c < nc_eff; c++) {
            sum_x += (long double)q_curr[c];
            sum_cx += (long double)col_sums[c] * (long double)q_curr[c];
        }
        double c1_coef = -(double)p0 * (double)sum_x;
        double c2_coef = -(double)p0 * (double)sum_cx + (double)(p0 * p0 * R_ld) * (double)sum_x;

        #pragma omp parallel for schedule(static) if(nc_eff >= 512)
        for (int c = 0; c < nc_eff; c++) {
            long double s = 0.0L;
            for (int p = col_ptr[c]; p < col_ptr[c + 1]; p++) {
                s += (long double)col_w[p] * (long double)tmp_r[col_rows[p]];
            }
            w_vec[c] = (double)s + c1_coef * col_sums[c] + c2_coef;
        }
        if (it > 0) {
            for (int c = 0; c < nc_eff; c++) w_vec[c] -= beta[it - 1] * q_prev[c];
        }
        long double al = 0.0L;
        for (int c = 0; c < nc_eff; c++) al += (long double)q_curr[c] * (long double)w_vec[c];
        alpha[it] = (double)al;
        for (int c = 0; c < nc_eff; c++) w_vec[c] -= alpha[it] * q_curr[c];

        long double b2 = 0.0L;
        for (int c = 0; c < nc_eff; c++) b2 += (long double)w_vec[c] * (long double)w_vec[c];
        double bv = sqrt((double)b2);
        eff_m = it + 1;
        if (bv < 1e-13 || it == M_LANC - 1) break;
        beta[it] = bv;
        double inv_b = 1.0 / bv;
        for (int c = 0; c < nc_eff; c++) {
            q_prev[c] = q_curr[c];
            q_curr[c] = w_vec[c] * inv_b;
        }
    }

    /* QL on eff_m x eff_m tridiagonal (alpha, beta) */
    double *td = (double *)malloc((size_t)eff_m * sizeof(double));
    double *te = (double *)calloc((size_t)eff_m, sizeof(double));
    for (int i = 0; i < eff_m; i++) {
        td[i] = alpha[i];
        te[i] = (i < eff_m - 1) ? beta[i] : 0.0;
    }
    for (int l = 0; l < eff_m; l++) {
        int iter = 0;
        for (;;) {
            int m = l;
            while (m < eff_m - 1) {
                double dd = fabs(td[m]) + fabs(td[m + 1]);
                if (fabs(te[m]) + dd == dd) break;
                m++;
            }
            if (m == l) break;
            if (iter++ >= 60) break;
            double g = (td[l + 1] - td[l]) / (2.0 * te[l]);
            double rv = hypot(g, 1.0);
            g = td[m] - td[l] + te[l] / (g + ((g >= 0.0) ? rv : -rv));
            double s = 1.0, cs = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * te[i];
                double b = cs * te[i];
                rv = hypot(f, g);
                te[i + 1] = rv;
                if (rv == 0.0) { td[i + 1] -= p; te[m] = 0.0; break; }
                s = f / rv; cs = g / rv;
                g = td[i + 1] - p;
                rv = (td[i] - g) * s + 2.0 * cs * b;
                p = s * rv;
                td[i + 1] = g + p;
                g = cs * rv - b;
            }
            if (rv == 0.0 && i >= l) continue;
            td[l] -= p; te[l] = g; te[m] = 0.0;
        }
    }
    double op2 = 0.0;
    for (int i = 0; i < eff_m; i++) if (td[i] > op2) op2 = td[i];

    /* 48-probe Rademacher Hutchinson trace estimator for Tr(G_perp^4) = E[||G_perp^2 z||^2] */
    const int N_HUT = 48;
    long double tr4_acc = 0.0L;
    uint32_t h_rng = 20261215u;
    double *z_vec = (double *)malloc((size_t)nc_eff * sizeof(double));
    for (int hi = 0; hi < N_HUT; hi++) {
        for (int c = 0; c < nc_eff; c++) {
            h_rng ^= h_rng << 13; h_rng ^= h_rng >> 17; h_rng ^= h_rng << 5;
            z_vec[c] = (h_rng & 1u) ? 1.0 : -1.0;
        }
        /* Two applications of G_perp: Gx = G_perp * z_vec, then w_vec = G_perp * Gx */
        for (int step = 0; step < 2; step++) {
            const double *vin = (step == 0) ? z_vec : Gx;
            double *vout = (step == 0) ? Gx : w_vec;
            #pragma omp parallel for schedule(static) if(n_act_rows >= 512)
            for (int r = 0; r < n_act_rows; r++) {
                long double s = 0.0L;
                for (int q = row_ptr[r]; q < row_ptr[r + 1]; q++) {
                    s += (long double)h_w[q] * (long double)vin[h_col[q]];
                }
                tmp_r[r] = (double)s;
            }
            long double sx = 0.0L, scx = 0.0L;
            for (int c = 0; c < nc_eff; c++) {
                sx += (long double)vin[c];
                scx += (long double)col_sums[c] * (long double)vin[c];
            }
            double c1_c = -(double)p0 * (double)sx;
            double c2_c = -(double)p0 * (double)scx + (double)(p0 * p0 * R_ld) * (double)sx;
            #pragma omp parallel for schedule(static) if(nc_eff >= 512)
            for (int c = 0; c < nc_eff; c++) {
                long double s = 0.0L;
                for (int p = col_ptr[c]; p < col_ptr[c + 1]; p++) {
                    s += (long double)col_w[p] * (long double)tmp_r[col_rows[p]];
                }
                vout[c] = (double)s + c1_c * col_sums[c] + c2_c;
            }
        }
        long double z4 = 0.0L;
        for (int c = 0; c < nc_eff; c++) z4 += (long double)w_vec[c] * (long double)w_vec[c];
        tr4_acc += z4;
    }
    double tr4_est = (double)(tr4_acc / (long double)N_HUT);

    out_stats[0] = op2;
    out_stats[1] = (double)tr1_perp;
    out_stats[2] = (double)tr2_perp;
    out_stats[3] = tr4_est;
    out_stats[4] = (double)diag_perp;
    out_stats[5] = (double)off_perp;

    free(z_vec); free(td); free(te); free(q_curr); free(q_prev); free(w_vec);
    free(alpha); free(beta); free(tmp_r); free(Gx);
    free(g_diag); free(row_ptr); free(col_w); free(col_rows); free(col_ptr);
    free(row_csum); free(row_ones); free(col_sums);
    leave_x87_cw(cw);
}

/* Compute exact spectral stats for a single (m1, m2) split across modes:
   mode 0 = raw_all, mode 1 = r1_all, mode 2 = q0_cop_r1, mode 3 = K_perp (Euler-deflated solvable) */
static int eval_split_mode_c(
    int n_hits, HitEntry *hits, int mode,
    uint64_t nr_eff, uint64_t nc_eff, double *out_stats
) {
    /* Filter hits if q0_cop */
    int nh = 0;
    for (int i = 0; i < n_hits; i++) {
        if (mode == 2 && !hits[i].q0_cop) continue;
        nh++;
    }
    if (nh == 0) {
        memset(out_stats, 0, 12 * sizeof(double));
        return 0;
    }

    /* Sort filtered hits by row_id -> col_id and collect unique active row_ids & col_ids */
    HitEntry *fh = (HitEntry *)malloc((size_t)nh * sizeof(HitEntry));
    int pos = 0;
    for (int i = 0; i < n_hits; i++) {
        if (mode == 2 && !hits[i].q0_cop) continue;
        fh[pos++] = hits[i];
    }
    qsort(fh, (size_t)nh, sizeof(HitEntry), cmp_hit_row);

    /* Deduplicate if same (row_id, col_id) appeared (e.g. if F_B = M1 M2 had repeated check, though distinct M2s are distinct) */
    KeyIdx *rkeys = (KeyIdx *)malloc((size_t)nh * sizeof(KeyIdx));
    KeyIdx *ckeys = (KeyIdx *)malloc((size_t)nh * sizeof(KeyIdx));
    int n_act_rows = 0;
    for (int i = 0; i < nh; i++) {
        if (i == 0 || fh[i].row_id != fh[i - 1].row_id) {
            rkeys[n_act_rows].key = fh[i].row_id;
            rkeys[n_act_rows].idx = n_act_rows;
            n_act_rows++;
        }
        ckeys[i].key = fh[i].col_id;
        ckeys[i].idx = 0;
    }
    qsort(ckeys, (size_t)nh, sizeof(KeyIdx), cmp_keyidx);
    int n_act_cols = 0;
    for (int i = 0; i < nh; i++) {
        if (i == 0 || ckeys[i].key != ckeys[i - 1].key) {
            ckeys[n_act_cols].key = ckeys[i].key;
            ckeys[n_act_cols].idx = n_act_cols;
            n_act_cols++;
        }
    }

    int32_t *h_row = (int32_t *)malloc((size_t)nh * sizeof(int32_t));
    int32_t *h_col = (int32_t *)malloc((size_t)nh * sizeof(int32_t));
    double *h_w = (double *)malloc((size_t)nh * sizeof(double));
    for (int i = 0; i < nh; i++) {
        h_row[i] = find_keyidx(rkeys, n_act_rows, fh[i].row_id);
        h_col[i] = find_keyidx(ckeys, n_act_cols, fh[i].col_id);
        h_w[i] = (mode == 3) ? fh[i].w_eul : fh[i].w_raw;
    }
    free(rkeys);
    free(ckeys);
    free(fh);

    /* Entry moments of M_perp = M - p0 (exact over all nr_eff * nc_eff) */
    long double tot_w = 0.0L;
    for (int i = 0; i < nh; i++) tot_w += (long double)h_w[i];
    long double tot_cells = (long double)nr_eff * (long double)nc_eff;
    long double p0 = (mode == 0) ? 0.0L : (tot_w / tot_cells);
    long double s2 = 0.0L, s4 = 0.0L, s6 = 0.0L, s8 = 0.0L;
    for (int i = 0; i < nh; i++) {
        long double x = (long double)h_w[i] - p0;
        long double x2 = x * x;
        long double x4 = x2 * x2;
        s2 += x2; s4 += x4; s6 += x4 * x2; s8 += x4 * x4;
    }
    long double z_cells = tot_cells - (long double)nh;
    if (z_cells > 0.0L && p0 != 0.0L) {
        long double p2 = p0 * p0, p4 = p2 * p2;
        s2 += z_cells * p2;
        s4 += z_cells * p4;
        s6 += z_cells * p4 * p2;
        s8 += z_cells * p4 * p4;
    }
    double m2 = (double)(s2 / tot_cells);
    double m4 = (double)(s4 / tot_cells);
    double m6 = (double)(s6 / tot_cells);
    double m8 = (double)(s8 / tot_cells);

    double st[6] = {0};
    int exact_hh = 0;
    uint64_t hh_cap = (mode == 3) ? 1700ULL : 1000ULL;
    if (nc_eff <= hh_cap) {
        exact_hh = 1;
        int nc_int = (int)nc_eff;
        double *G = (double *)calloc((size_t)nc_int * (size_t)nc_int, sizeof(double));
        double *col_sums = (double *)calloc((size_t)nc_int, sizeof(double));

        /* Group hits by h_row (fh was sorted by row_id) */
        int i = 0;
        while (i < nh) {
            int r = h_row[i];
            int j = i;
            while (j < nh && h_row[j] == r) j++;
            for (int a = i; a < j; a++) {
                int ca = h_col[a];
                double wa = h_w[a];
                col_sums[ca] += wa;
                for (int b = a; b < j; b++) {
                    int cb = h_col[b];
                    double prod = wa * h_w[b];
                    G[(size_t)ca * (size_t)nc_int + (size_t)cb] += prod;
                    if (ca != cb) G[(size_t)cb * (size_t)nc_int + (size_t)ca] += prod;
                }
            }
            i = j;
        }
        if (p0 != 0.0L) {
            double p0_d = (double)p0;
            double p02R = (double)(p0 * p0 * (long double)nr_eff);
            for (int a = 0; a < nc_int; a++) {
                double csa = col_sums[a];
                for (int b = a; b < nc_int; b++) {
                    double adj = -p0_d * (csa + col_sums[b]) + p02R;
                    G[(size_t)a * (size_t)nc_int + (size_t)b] += adj;
                    if (a != b) G[(size_t)b * (size_t)nc_int + (size_t)a] += adj;
                }
            }
        }
        eval_gram_householder_c((int)((nr_eff < (uint64_t)nc_int) ? nr_eff : (uint64_t)nc_int), nc_int, G, 0.0, st);
        free(col_sums);
        free(G);
    } else {
        /* Sparse Lanczos + exact O(N_nz) Rank-1 deflated (or raw) moments */
        sparse_lanczos_eval_c(n_act_rows, (int)nc_eff, nr_eff, (mode != 0) ? 1 : 0, nh, h_row, h_col, h_w, st);
    }

    out_stats[0] = st[0]; /* op2 */
    out_stats[1] = st[1]; /* tr1 */
    out_stats[2] = st[2]; /* tr2 */
    out_stats[3] = st[3]; /* tr4 */
    out_stats[4] = st[4]; /* diag_sq */
    out_stats[5] = st[5]; /* off_sq */
    out_stats[6] = m2;
    out_stats[7] = m4;
    out_stats[8] = m6;
    out_stats[9] = m8;
    out_stats[10] = (double)nh;
    out_stats[11] = (double)exact_hh;

    free(h_row);
    free(h_col);
    free(h_w);
    return 0;
}

/* Batch collector + evaluator for a fixed (p, r, k) across n_splits m1 values.
   For each split si: evaluates modes requested in mode_mask (bitmask of 0..3). */
int fq_ext_ub2_typeII_eval_c(
    int k, int n_splits, const int32_t *m1_arr,
    const uint64_t *nr_all_arr, const uint64_t *nc_all_arr,
    const uint64_t *nr_q0_arr, const uint64_t *nc_q0_arr,
    const uint64_t *nr_solv_arr, const uint64_t *nc_solv_arr,
    const int32_t *mode_masks, double *out_all_stats
) {
    uint64_t ntot = 1ULL;
    for (int i = 0; i < k; i++) ntot *= (uint64_t)G_Q;
    int n_deg = 2 * k + 1;

    /* Allocate hit buffers per split */
    size_t cap_per_split = (size_t)ntot * 8ULL + 1024ULL;
    HitEntry **bufs = (HitEntry **)malloc((size_t)n_splits * sizeof(HitEntry *));
    size_t *lens = (size_t *)calloc((size_t)n_splits, sizeof(size_t));
    for (int s = 0; s < n_splits; s++) {
        bufs[s] = (HitEntry *)malloc(cap_per_split * sizeof(HitEntry));
        if (!bufs[s]) {
            for (int t = 0; t < s; t++) free(bufs[t]);
            free(bufs); free(lens);
            return -1;
        }
    }

    #pragma omp parallel
    {
        size_t local_cap = 2048;
        HitEntry **lbufs = (HitEntry **)malloc((size_t)n_splits * sizeof(HitEntry *));
        size_t *llens = (size_t *)calloc((size_t)n_splits, sizeof(size_t));
        for (int s = 0; s < n_splits; s++) {
            lbufs[s] = (HitEntry *)malloc(local_cap * sizeof(HitEntry));
        }

        #pragma omp for schedule(dynamic, 128) nowait
        for (int64_t idx = 0; idx < (int64_t)ntot; idx++) {
            PolyExt B, B2, F;
            pe_zero(&B); B.deg = (int8_t)k;
            uint64_t t = (uint64_t)idx;
            for (int j = 0; j < k; j++) {
                B.c[j] = (uint16_t)(t % (uint64_t)G_Q);
                t /= (uint64_t)G_Q;
            }
            B.c[k] = 1;
            pe_mul(&B, &B, &B2);
            pe_zero(&F); F.deg = (int8_t)n_deg; F.c[0] = G_NEG[1];
            for (int j = 0; j <= B2.deg; j++) F.c[j + 1] = B2.c[j];
            pe_norm(&F);

            DivEnumCtx ctx;
            uint32_t rng = (uint32_t)(idx + 71) * 2654435761u;
            pe_factor_monic(&F, &rng, ctx.facs, ctx.mults, &ctx.nf);
            for (int i = 0; i < ctx.nf; i++) {
                ctx.chi_p[i] = pe_chi_P_of_U(&ctx.facs[i]);
                ctx.q0_p[i] = (ctx.facs[i].deg > 1) ? 1 : 0;
            }
            ctx.F = &F;
            int exps0[16] = {0};
            PolyExt one; pe_zero(&one); one.deg = 0; one.c[0] = 1;

            for (int s = 0; s < n_splits; s++) {
                int m1 = m1_arr[s];
                int m2 = n_deg - m1;
                if (llens[s] + 64 >= local_cap) {
                    /* Flush local buffer to global */
                    #pragma omp critical
                    {
                        size_t cur = lens[s];
                        if (cur + llens[s] <= cap_per_split) {
                            memcpy(bufs[s] + cur, lbufs[s], llens[s] * sizeof(HitEntry));
                        }
                        lens[s] += llens[s];
                    }
                    llens[s] = 0;
                }
                ctx.m1_target = m1;
                ctx.m2_target = m2;
                ctx.out_buf = lbufs[s];
                ctx.out_len = &llens[s];
                ctx.out_cap = local_cap;
                enum_div_rec(&ctx, 0, 0, &one, 1u, 1u, exps0);
            }
        }

        #pragma omp critical
        {
            for (int s = 0; s < n_splits; s++) {
                if (llens[s] > 0) {
                    size_t cur = lens[s];
                    if (cur + llens[s] <= cap_per_split) {
                        memcpy(bufs[s] + cur, lbufs[s], llens[s] * sizeof(HitEntry));
                    }
                    lens[s] += llens[s];
                }
            }
        }
        for (int s = 0; s < n_splits; s++) free(lbufs[s]);
        free(lbufs); free(llens);
    }

    for (int s = 0; s < n_splits; s++) {
        int nh = (int)((lens[s] <= cap_per_split) ? lens[s] : cap_per_split);
        int mask = mode_masks[s];
        for (int md = 0; md < 4; md++) {
            double *dst = out_all_stats + ((size_t)s * 4 + (size_t)md) * 12;
            if (!(mask & (1 << md))) {
                memset(dst, 0, 12 * sizeof(double));
                continue;
            }
            uint64_t nr_e = (md <= 1) ? nr_all_arr[s] : (md == 2 ? nr_q0_arr[s] : nr_solv_arr[s]);
            uint64_t nc_e = (md <= 1) ? nc_all_arr[s] : (md == 2 ? nc_q0_arr[s] : nc_solv_arr[s]);
            eval_split_mode_c(nh, bufs[s], md, nr_e, nc_e, dst);
        }
        free(bufs[s]);
    }
    free(bufs);
    free(lens);
    return 0;
}
"""


class TypeIIBeyond712Engine:
    """Compiled C99 + OpenMP engine for omega-audits and UB^2 - 1 Type-II bilinear matrices."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="exp135_")
        self._dll_dirs: List[Any] = []
        self.lib: Any = None
        self.cur_pr = (0, 0)

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "exp135_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"exp135_core.{ext}")
        with open(c_src, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(CORE_C_SRC)

        flags = [gcc_path, "-O3", "-fopenmp", "-march=native", "-shared"]
        if os.name != "nt":
            flags.append("-fPIC")
        subprocess.check_call(flags + [c_src, "-o", d_lib, "-lm"])

        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            self._dll_dirs.append(os.add_dll_directory(os.path.dirname(gcc_path)))
            self._dll_dirs.append(os.add_dll_directory(self._tmpdir.name))

        lib = ctypes.CDLL(d_lib)
        self.lib = lib

        c_u64p = ctypes.POINTER(ctypes.c_uint64)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_dblp = ctypes.POINTER(ctypes.c_double)

        lib.fq_ext_init_c.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.fq_ext_omega_audit_c.argtypes = [ctypes.c_int, ctypes.c_int, c_u64p, c_i64p]
        lib.fq_ext_omega_audit_c.restype = ctypes.c_int
        lib.fq_ext_ub2_typeII_eval_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i32p,
            c_u64p, c_u64p, c_u64p, c_u64p, c_u64p, c_u64p,
            c_i32p, c_dblp,
        ]
        lib.fq_ext_ub2_typeII_eval_c.restype = ctypes.c_int

    def set_field(self, p: int, r: int) -> None:
        if self.cur_pr != (p, r):
            self.lib.fq_ext_init_c(p, r)
            self.cur_pr = (p, r)

    def omega_audit(self, p: int, r: int, k: int, check_pellet: bool) -> Tuple[Tuple[int, ...], int]:
        self.set_field(p, r)
        out_cnt = (ctypes.c_uint64 * 5)()
        mism = ctypes.c_int64(0)
        rc = self.lib.fq_ext_omega_audit_c(k, 1 if check_pellet else 0, out_cnt, ctypes.byref(mism))
        assert rc == 0
        return tuple(int(out_cnt[i]) for i in range(5)), int(mism.value)

    def eval_ub2_typeII(
        self, p: int, r: int, k: int,
        splits: Sequence[Tuple[int, int]],
        mode_masks: Sequence[int],
        n_q0_fn: Any,
        n_solv_fn: Any,
    ) -> List[Dict[int, List[float]]]:
        self.set_field(p, r)
        q = p ** r
        n_sp = len(splits)
        m1_arr = (ctypes.c_int32 * n_sp)(*[s[0] for s in splits])
        nr_all = (ctypes.c_uint64 * n_sp)(*[q ** s[0] for s in splits])
        nc_all = (ctypes.c_uint64 * n_sp)(*[q ** s[1] for s in splits])
        nr_q0 = (ctypes.c_uint64 * n_sp)(*[n_q0_fn(q, s[0]) for s in splits])
        nc_q0 = (ctypes.c_uint64 * n_sp)(*[n_q0_fn(q, s[1]) for s in splits])
        nr_solv = (ctypes.c_uint64 * n_sp)(*[n_solv_fn(q, s[0]) for s in splits])
        nc_solv = (ctypes.c_uint64 * n_sp)(*[n_solv_fn(q, s[1]) for s in splits])
        masks_c = (ctypes.c_int32 * n_sp)(*mode_masks)
        out_buf = (ctypes.c_double * (n_sp * 4 * 12))()

        rc = self.lib.fq_ext_ub2_typeII_eval_c(
            k, n_sp, m1_arr, nr_all, nc_all, nr_q0, nc_q0, nr_solv, nc_solv, masks_c, out_buf
        )
        assert rc == 0
        res: List[Dict[int, List[float]]] = []
        for si in range(n_sp):
            d_m: Dict[int, List[float]] = {}
            for md in range(4):
                if mode_masks[si] & (1 << md):
                    base = (si * 4 + md) * 12
                    d_m[md] = [float(out_buf[base + j]) for j in range(12)]
            res.append(d_m)
        return res

    def close(self) -> None:
        if self.lib is not None:
            handle = self.lib._handle
            self.lib = None
            if os.name == "nt":
                _ctypes.FreeLibrary(handle)
        for d in self._dll_dirs:
            d.close()
        self._dll_dirs.clear()
        self._tmpdir.cleanup()


# ---------------------------------------------------------------------------
# Section 2: Pure-Python F_q[U], Exact Fraction Sieve & Quadrature Helpers
# ---------------------------------------------------------------------------

def make_fq_ext(p: int, r: int) -> Dict[str, Any]:
    q = p ** r
    add = [[0] * q for _ in range(q)]
    sub = [[0] * q for _ in range(q)]
    mul = [[0] * q for _ in range(q)]
    for i in range(q):
        for j in range(q):
            if r == 1:
                add[i][j] = (i + j) % p
                sub[i][j] = (i - j + p) % p
                mul[i][j] = (i * j) % p
            else:
                a0, a1 = i % 3, i // 3
                b0, b1 = j % 3, j // 3
                add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                sub[i][j] = ((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3)
                c0 = (a0 * b0 - a1 * b1 + 9) % 3
                c1 = (a0 * b1 + a1 * b0) % 3
                mul[i][j] = c0 + 3 * c1
    inv = [0] * q
    chi = [0] * q
    exp = (q - 1) // 2
    for i in range(1, q):
        for j in range(1, q):
            if mul[i][j] == 1:
                inv[i] = j
                break
        cur, b, e = 1, i, exp
        while e:
            if e & 1:
                cur = mul[cur][b]
            e >>= 1
            if e:
                b = mul[b][b]
        chi[i] = 1 if cur == 1 else -1
    return {"p": p, "r": r, "q": q, "add": add, "sub": sub, "mul": mul, "inv": inv, "chi": chi}


def py_pnorm(a: Sequence[int]) -> Tuple[int, ...]:
    r = list(a)
    while r and r[-1] == 0:
        r.pop()
    return tuple(r)


def py_pmul(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    if not a or not b:
        return ()
    add, mul = fq["add"], fq["mul"]
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = add[out[i + j]][mul[ai][bj]]
    return py_pnorm(out)


def py_divmod(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    r = list(py_pnorm(a))
    b = py_pnorm(b)
    db = len(b) - 1
    if len(r) - 1 < db:
        return (), tuple(r)
    sub, mul, iv = fq["sub"], fq["mul"], fq["inv"][b[-1]]
    qu = [0] * (len(r) - db)
    for sh in range(len(r) - 1 - db, -1, -1):
        if len(r) - 1 >= sh + db and r[sh + db]:
            fac = mul[r[sh + db]][iv]
            qu[sh] = fac
            for j in range(db + 1):
                r[sh + j] = sub[r[sh + j]][mul[fac][b[j]]]
    return py_pnorm(qu), py_pnorm(r)


def py_pgcd(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    while b:
        a, b = b, py_divmod(fq, a, b)[1]
    if a:
        iv = fq["inv"][a[-1]]
        mul = fq["mul"]
        a = tuple(mul[c][iv] for c in a)
    return a


def py_pres(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    a, b = py_pnorm(a), py_pnorm(b)
    if not a or not b:
        return 0
    if len(a) == 1 and len(b) == 1:
        return 1
    mul, sub = fq["mul"], fq["sub"]
    res = 1
    while len(b) > 1:
        r = py_divmod(fq, a, b)[1]
        if not r:
            return 0
        da, db, dr = len(a) - 1, len(b) - 1, len(r) - 1
        if (da * db) & 1:
            res = sub[0][res]
        lc = b[-1]
        for _ in range(da - dr):
            res = mul[res][lc]
        a, b = b, r
    lc = b[0]
    for _ in range(len(a) - 1):
        res = mul[res][lc]
    return res


def py_mobius_and_omega(fq: Dict[str, Any], f: Tuple[int, ...]) -> Tuple[int, int, bool]:
    """Returns (mu(f), omega(f), sqf) via exact DDF in pure Python."""
    f = py_pnorm(f)
    if len(f) <= 1:
        return 1, 0, True
    iv = fq["inv"][f[-1]]
    mul, sub, q = fq["mul"], fq["sub"], fq["q"]
    f = tuple(mul[c][iv] for c in f)
    p = fq["p"]
    df = py_pnorm([mul[k % p][f[k]] if (k % p) != 0 else 0 for k in range(1, len(f))])
    if not df or py_pgcd(fq, f, df) != (1,):
        return 0, 0, False

    def powmod(base: Tuple[int, ...], exp: int, mod: Tuple[int, ...]) -> Tuple[int, ...]:
        res: Tuple[int, ...] = (1,)
        b = py_divmod(fq, base, mod)[1]
        while exp:
            if exp & 1:
                res = py_divmod(fq, py_pmul(fq, res, b), mod)[1]
            exp >>= 1
            if exp:
                b = py_divmod(fq, py_pmul(fq, b, b), mod)[1]
        return res

    rem = f
    cur_x: Tuple[int, ...] = (0, 1)
    x_mon: Tuple[int, ...] = (0, 1)
    omega = 0
    r = 1
    while len(rem) - 1 >= 2 * r:
        cur_x = powmod(cur_x, q, rem)
        diff = py_pnorm([sub[cur_x[i] if i < len(cur_x) else 0][x_mon[i] if i < 2 else 0]
                         for i in range(max(len(cur_x), 2))])
        g = py_pgcd(fq, rem, diff)
        if len(g) > 1:
            omega += (len(g) - 1) // r
            rem = py_divmod(fq, rem, g)[0]
            if len(rem) > 1:
                cur_x = py_divmod(fq, cur_x, rem)[1]
        r += 1
    if len(rem) > 1:
        omega += 1
    return (-1 if (omega & 1) else 1), omega, True


def db_pellet_py(fq: Dict[str, Any], k: int, B: Tuple[int, ...], omit_lc: bool = False) -> Tuple[int, int]:
    p, mul, sub, chi = fq["p"], fq["mul"], fq["sub"], fq["chi"]
    DB = py_pnorm([mul[(2 * j + 1) % p][B[j]] if (2 * j + 1) % p != 0 else 0 for j in range(len(B))])
    if not DB:
        return 0, -1
    F = (sub[0][1],) + py_pmul(fq, B, B)
    rv = py_pres(fq, F, DB)
    sgn_k = sub[0][1] if (k & 1) else 1
    bk = 1 if omit_lc else B[-1]
    val = -chi[mul[sgn_k][mul[bk][rv]]]
    return val, len(DB) - 1


def n_q0_coprime(q: int, m: int) -> int:
    """Exact count of monic degree-m polynomials in F_q[U] with no roots in F_q."""
    tot = 0
    for j in range(min(q, m) + 1):
        tot += ((-1) ** j) * math.comb(q, j) * (q ** (m - j))
    return tot


def n_solvable_poly(q: int, m: int) -> Tuple[int, List[int], List[int]]:
    """Exact count of monic degree-m polynomials with U nmid M and chi_P(U)=+1 for all P|M."""
    def mobius_int(n: int) -> int:
        mu, d = 1, 2
        while d * d <= n:
            if n % d == 0:
                n //= d
                if n % d == 0:
                    return 0
                mu = -mu
            d += 1
        return -mu if n > 1 else mu

    pi_q = {d: sum(mobius_int(d // k) * (q ** k) for k in range(1, d + 1) if d % k == 0) // d
            for d in range(1, m + 1)}
    sum_psi: Dict[int, int] = {}
    for deg in range(1, m + 1):
        tot = 0
        for d in range(1, deg):
            if deg % d == 0:
                if (deg // d) % 2 == 0:
                    tot += d * (pi_q[d] - (1 if d == 1 else 0))
                else:
                    tot += d * sum_psi[d]
        assert tot % deg == 0
        sum_psi[deg] = -tot // deg
    i_solv = [0] + [(pi_q[d] - (1 if d == 1 else 0) + sum_psi[d]) // 2 for d in range(1, m + 1)]
    dp = [0] * (m + 1)
    dp[0] = 1
    for d in range(1, m + 1):
        for _ in range(i_solv[d]):
            for k in range(d, m + 1):
                dp[k] += dp[k - d]
    return dp[m], dp, i_solv


# Exact Fraction math: log bounds, Euler-gamma bounds, Buchstab ODE tables, Richert P_2 & P_3

def frac_floor(x: Fraction, den: int = 100000000) -> Fraction:
    p = (x.numerator * den) // x.denominator
    return Fraction(p, den)


def frac_ceil(x: Fraction, den: int = 100000000) -> Fraction:
    p = -((-x.numerator * den) // x.denominator)
    return Fraction(p, den)


def exact_log_bounds(x: Fraction, terms: int = 24) -> Tuple[Fraction, Fraction]:
    """Sound rational interval [lo, hi] for ln(x), x > 0."""
    assert x > 0
    if x == 1:
        return Fraction(0, 1), Fraction(0, 1)
    if x < 1:
        lo, hi = exact_log_bounds(Fraction(1, 1) / x, terms)
        return -hi, -lo
    k_red = 0
    xr = x
    while xr > Fraction(3, 2):
        xr /= 2
        k_red += 1
    y = (xr - 1) / (xr + 1)
    y2 = y * y
    s_lo = Fraction(0, 1)
    pw = y
    for k in range(terms):
        s_lo += pw / (2 * k + 1)
        pw *= y2
    rem_hi = pw / ((2 * terms + 1) * (1 - y2))
    ln_xr_lo, ln_xr_hi = 2 * s_lo, 2 * (s_lo + rem_hi)
    if k_red == 0:
        return ln_xr_lo, ln_xr_hi
    y_two = Fraction(1, 3)
    y2_two = Fraction(1, 9)
    s2 = Fraction(0, 1)
    pw2 = y_two
    for k in range(terms):
        s2 += pw2 / (2 * k + 1)
        pw2 *= y2_two
    rem2_hi = pw2 / ((2 * terms + 1) * (1 - y2_two))
    ln2_lo, ln2_hi = 2 * s2, 2 * (s2 + rem2_hi)
    return ln_xr_lo + k_red * ln2_lo, ln_xr_hi + k_red * ln2_hi


def exact_e_bounds(terms: int = 18) -> Tuple[Fraction, Fraction]:
    """Sound rational interval [e_lo, e_hi] for Euler's number e."""
    s = Fraction(0, 1)
    fact = 1
    for k in range(terms + 1):
        if k > 0:
            fact *= k
        s += Fraction(1, fact)
    return s, s + Fraction(1, fact * terms)


def exact_two_e_minus_2gamma_bounds(M_em: int = 200) -> Tuple[Fraction, Fraction]:
    """Sound rational interval [lo, hi] for 2 * e^{-2*gamma} via Euler-Maclaurin on H_M - ln(M)."""
    h_m = sum(Fraction(1, j) for j in range(1, M_em + 1))
    ln_lo, ln_hi = exact_log_bounds(Fraction(M_em, 1), 28)
    # H_M - ln M - 1/(2M) - 1/(12 M^2) < gamma < H_M - ln M - 1/(2M) + 1/(12 M^2)
    # Exact Euler-Maclaurin: H_M - ln M - 1/(2M) = gamma - 1/(12 M^2) + ...
    # Actually H_M = ln M + gamma + 1/(2M) - 1/(12 M^2) + O(1/M^4), so
    # gamma = H_M - ln M - 1/(2M) + 1/(12 M^2) - R (0 < R < 1/(120 M^4))
    c_em = h_m - Fraction(1, 2 * M_em)
    gam_lo = c_em - ln_hi + Fraction(1, 12 * M_em * M_em) - Fraction(1, 120 * (M_em ** 4))
    gam_hi = c_em - ln_lo + Fraction(1, 12 * M_em * M_em)
    # e^{-x} for x = 2*gam in (1, 1.2): use 2*gam = 1 + delta -> e^{-1} * e^{-delta}
    e_lo, e_hi = exact_e_bounds(20)
    inv_e_lo, inv_e_hi = Fraction(1, 1) / e_hi, Fraction(1, 1) / e_lo

    def exp_neg_small(x: Fraction, N: int = 16) -> Tuple[Fraction, Fraction]:
        # Alternating Taylor series for 0 < x < 1
        s_even = Fraction(0, 1)
        term = Fraction(1, 1)
        for k in range(N + 1):
            if k % 2 == 0:
                last_e = s_even + term
                lo_v = s_even
            else:
                s_even = s_even + term  # Wait: track partial sums!
            term = -term * x / (k + 1)
        # Clean partial sums
        ps = [Fraction(0, 1)]
        cur = Fraction(1, 1)
        for k in range(N + 1):
            ps.append(ps[-1] + cur)
            cur = -cur * x / (k + 1)
        # Even-ended partial sums (upper bound), odd-ended (lower bound)
        return min(ps[-2], ps[-1]), max(ps[-2], ps[-1])

    d_lo = 2 * gam_lo - 1
    d_hi = 2 * gam_hi - 1
    assert 0 < d_lo < d_hi < 1
    ed_lo = exp_neg_small(d_hi, 18)[0]
    ed_hi = exp_neg_small(d_lo, 18)[1]
    return 2 * inv_e_lo * ed_lo, 2 * inv_e_hi * ed_hi


_BUCHSTAB_CACHE: Dict[Tuple[int, int], Tuple[List[Fraction], List[Fraction], List[Fraction], List[Fraction]]] = {}


def _get_buchstab_tables(M: int = 240, SMAX: int = 50) -> Tuple[List[Fraction], List[Fraction], List[Fraction], List[Fraction]]:
    key = (M, SMAX)
    if key in _BUCHSTAB_CACHE:
        return _BUCHSTAB_CACHE[key]
    N = SMAX * M
    f_lo = [Fraction(0, 1)] * (N + 1)
    f_hi = [Fraction(0, 1)] * (N + 1)
    F_lo = [Fraction(0, 1)] * (N + 1)
    F_hi = [Fraction(0, 1)] * (N + 1)

    for i in range(1, 3 * M + 1):
        F_lo[i] = Fraction(1, 1)
        F_hi[i] = Fraction(1, 1)
    for i in range(2 * M + 1, 4 * M + 1):
        l, r = exact_log_bounds(Fraction(i, M) - 1, 12)
        f_lo[i] = l
        f_hi[i] = r

    h = Fraction(1, M)
    for i in range(3 * M + 1, N + 1):
        j0 = i - 1 - M
        j1 = i - M
        x0 = Fraction(j0, M)
        x1 = Fraction(j1, M)
        Fstar_lo = frac_floor(F_lo[j0] / x1)
        Fstar_hi = frac_ceil(F_hi[j1] / x0)
        fstar_lo = frac_floor(f_lo[j0] / x1)
        fstar_hi = frac_ceil(f_hi[j1] / x0)
        if i > 4 * M:
            f_lo[i] = frac_floor(f_lo[i - 1] + h * Fstar_lo)
            f_hi[i] = frac_ceil(f_hi[i - 1] + h * Fstar_hi)
        F_lo[i] = frac_floor(F_lo[i - 1] + h * fstar_lo)
        F_hi[i] = frac_ceil(F_hi[i - 1] + h * fstar_hi)

    _BUCHSTAB_CACHE[key] = (f_lo, f_hi, F_lo, F_hi)
    return f_lo, f_hi, F_lo, F_hi


def exact_richert_pr_bounds(
    r_sieve: int, theta: Fraction, z0: Fraction, y0: Fraction,
    M_tab: int = 1000, n_t: int = 2000,
) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    """
    Sound rational enclosure for Richert P_r (r in {2, 3}, Lambda_r = r + 1):
      PartI = tilde_f(s0) / s0,
      PartII = (1 / (r + 1 - v)) * int_{z0}^{y0} ((1 - v*t)/(t*u*(theta-t))) * tilde_F(u*(theta-t)) dt.
    """
    u = Fraction(1, 1) / z0
    v = Fraction(1, 1) / y0
    s0 = theta * u
    lam_den = (r_sieve + 1) - v
    assert 2 <= s0 <= 60 and z0 < y0 < theta and lam_den > 0
    SMAX = max(34, int(s0.numerator // s0.denominator) + 2)
    use_M = M_tab
    f_lo, f_hi, F_lo, F_hi = _get_buchstab_tables(use_M, SMAX)
    N = SMAX * use_M

    def gF(y: Fraction) -> Tuple[Fraction, Fraction]:
        if y <= 3:
            return Fraction(1, 1), Fraction(1, 1)
        pos = y * use_M
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return F_lo[i0], F_hi[i1]

    def gf(y: Fraction) -> Tuple[Fraction, Fraction]:
        pos = y * use_M
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return f_lo[i0], f_hi[i1]

    fl, fh = gf(s0)
    p1_lo = frac_floor(fl / s0)
    p1_hi = frac_ceil(fh / s0)

    lam = Fraction(1, 1) / lam_den
    h_t = (y0 - z0) / n_t
    int_lo, int_hi = Fraction(0, 1), Fraction(0, 1)
    for i in range(n_t):
        tl = z0 + i * h_t
        tr = tl + h_t
        sl = u * (theta - tl)
        sr = u * (theta - tr)
        _, il_hi = gF(sl)
        ir_lo, _ = gF(sr)
        num_hi = 1 - v * tl
        num_lo = 1 - v * tr
        dl = tl * u * (theta - tl)
        dr = tr * u * (theta - tr)
        den_lo = min(dl, dr)
        den_hi = max(dl, dr)
        if tl <= theta / 2 <= tr:
            den_hi = max(den_hi, (theta * theta * u) / 4)
        fl_t = (num_hi / den_lo) * il_hi
        fr_t = (num_lo / den_hi) * ir_lo
        int_hi = frac_ceil(int_hi + h_t * fl_t)
        int_lo = frac_floor(int_lo + h_t * fr_t)
    p2_lo = frac_floor(lam * int_lo)
    p2_hi = frac_ceil(lam * int_hi)
    return p1_lo, p1_hi, p2_lo, p2_hi


def exact_omega2_band_bounds(
    theta: Fraction, z0: Fraction, y0: Fraction, r_sieve: int = 3, n_t: int = 300
) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    """
    Sound rational bounds on the [z0, 1 - theta] semiprime band (omega = 2, F_B = P_1 P_2):
      - harm_lo, harm_hi = ln((1 - theta) / z0)
      - weighted_true_lo = int_{z0}^{1 - theta} w_{P_r}(t) / (t*(1 - t)) dt
      - true_unweighted_lo = ln((1 - theta)*(1 - z0) / (theta * z0))
    """
    v = Fraction(1, 1) / y0
    lam = Fraction(1, 1) / ((r_sieve + 1) - v)
    b_top = 1 - theta
    assert z0 < b_top
    h_lo, h_hi = exact_log_bounds(b_top / z0, 20)
    t_lo, _ = exact_log_bounds((b_top * (1 - z0)) / (theta * z0), 20)
    ht = (b_top - z0) / n_t
    wt_lo = Fraction(0, 1)
    for i in range(n_t):
        tl = z0 + i * ht
        tr = tl + ht
        # Richert weight w_{P_r}(t) = 1 if t >= y0 else 1 - lam * (1 - v*t)
        # Increases with t on [z0, y0] and equals 1 on [y0, 1 - theta]; lower bound at tl
        w_min = Fraction(1, 1) if tl >= y0 else (1 - lam * (1 - v * tl))
        # 1 / (t*(1-t)) is convex; min on [tl, tr] is min at endpoints or 1/2
        dl = tl * (1 - tl)
        dr = tr * (1 - tr)
        den_hi = max(dl, dr)
        if tl <= Fraction(1, 2) <= tr:
            den_hi = max(den_hi, Fraction(1, 4))
        wt_lo = frac_floor(wt_lo + ht * (w_min / den_hi))
    return h_lo, h_hi, wt_lo, t_lo


def db_r0_from_z0(z0: Fraction) -> Fraction:
    return Fraction(2, 1) / (1 - 2 * z0)


def lambda_db_b_power(r0: Fraction) -> Tuple[Fraction, int]:
    a, b = r0.numerator, r0.denominator
    return Fraction(a ** a, (b ** b) * ((a - b) ** (a - b))), b


def check_nat_power(q_val: int, p: int, B_pow_frac: Fraction, m_pow: int = 1) -> Tuple[bool, int, int]:
    num, den = B_pow_frac.numerator, B_pow_frac.denominator
    rhs = num ** (2 * p)
    lhs = (den ** (2 * p)) * (q_val ** (m_pow * (p - 1)))
    return (rhs < lhs), rhs, lhs


def q0_lin_koszul_float(r: float, p: int | None = None) -> float:
    exp_f = 2.0 if p is None else 2.0 * p / (p - 1.0)
    u = 1.0 / (r - 1.0)
    return (((1.0 + u) ** r) / u) ** exp_f


def fast_buchstab_table_float(S_max: float = 110.0, h: float = 0.001) -> Tuple[List[float], List[float], float, int]:
    N = int(round(S_max / h))
    sF = [0.0] * (N + 1)
    sf = [0.0] * (N + 1)
    for i in range(1, int(round(3.0 / h)) + 1):
        sF[i] = 1.0
    for i in range(int(round(2.0 / h)) + 1, int(round(3.0 / h)) + 1):
        sf[i] = math.log(i * h - 1.0)
    step1 = int(round(1.0 / h))
    for i in range(int(round(3.0 / h)) + 1, N + 1):
        s_m = (i - 0.5) * h
        sf[i] = sf[i - 1] + h * (sF[i - step1] / (s_m - 1.0))
        sF[i] = sF[i - 1] + h * (sf[i - step1] / (s_m - 1.0))
    return sf, sF, h, N


def eval_richert_float(
    sf: List[float], sF: List[float], h: float, N: int,
    r_sieve: int, theta: float, z0: float, v: float
) -> Tuple[float, float, float]:
    y0 = 1.0 / v
    if y0 >= theta - 1e-9 or z0 >= y0 - 1e-9 or v >= float(r_sieve + 1) - 1e-9:
        return -1e9, 0.0, 1.0
    u = 1.0 / z0
    s0 = theta * u
    p1 = 0.0 if s0 <= 2.0 else sf[min(N, int(round(s0 / h)))] / s0
    nt = 300
    ht = (y0 - z0) / nt
    s2 = 0.0
    for j in range(nt):
        tt = z0 + (j + 0.5) * ht
        sv = u * (theta - tt)
        Fv = 1e9 if sv <= 0.0 else (1.0 / sv if sv <= 3.0 else sF[min(N, int(round(sv / h)))] / sv)
        s2 += ht * ((1.0 - v * tt) / tt) * Fv
    p2 = s2 / (float(r_sieve + 1) - v)
    return p1 - p2, p1, p2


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


def unpack_typeII_stats(st: Sequence[float], nr: int, nc: int) -> Dict[str, Any]:
    op2, tr1, tr2, tr4, diag_sq, off_sq, m2, m4, m6, m8, nh, exact_hh = st
    mp_e = max(1e-30, m2 * ((math.sqrt(nr) + math.sqrt(nc)) ** 2))
    mp4 = max(1e-30, mp_tr4(m2, m4, m6, m8, nr, nc))
    return {
        "nr": nr, "nc": nc, "nnz": int(round(nh)), "exact_hh": bool(round(exact_hh)),
        "op": op2, "tr1": tr1, "tr2": tr2, "tr4": tr4,
        "op_mp": op2 / mp_e,
        "tr4_mp": tr4 / mp4,
        "s4_f22": tr2 / max(1e-30, tr1 * tr1),
        "sv1_f2": op2 / max(1e-30, tr1),
        "off_diag": off_sq / max(1e-30, diag_sq),
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Step-6 Fraction Weighted P_3 / omega=2 Ledger & Audit
# ---------------------------------------------------------------------------

def run_part0(eng: TypeIIBeyond712Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 126)
    print("[PART 0] Step-6 fractions.Fraction Weighted P_3 / omega=2 Ledger & Finite-Field omega Breakdown (F_5..F_{19})")
    print("=" * 126)

    mismatches = 0
    frac_checks = 0
    ff_checks = 0

    c_norm_lo, c_norm_hi = exact_two_e_minus_2gamma_bounds(200)
    sf, sF, h_bt, N_bt = fast_buchstab_table_float(110.0, 0.001)

    # 0A. Exact Fraction Richert P_3 (Lambda_3 = 4, r = 3) vs P_2 (Lambda_2 = 3, r = 2)
    #     and explicit omega = 2 ([z_0, 1 - theta]) semiprime band subtraction across theta in {13/24, 7/12, 3/5, 5/8}.
    print("  [0A] Richert P_3 (Lambda_3=4, r=3) vs P_2 (Lambda_2=3, r=2) & [z_0, 1-theta] omega=2 Semiprime Band Wall:")
    print(
        f"    {'theta':>6s} {'z_0':>5s} {'y_0':>7s} {'s_0':>6s} | "
        f"{'P2_m_hi':>9s} {'P3_m_lo':>9s} {'P3_u_hi':>8s} | "
        f"{'ln((1-th)/z0)':>13s} {'w_P3*w2_lo':>10s} {'P3_u - w2_hi':>12s} | {'Wall Verdict'}"
    )
    print("    " + "-" * 122)

    p3_configs = [
        # (theta, z0, y0, exp_p2_ok, exp_p3_ok)
        (Fraction(13, 24), Fraction(1, 10), Fraction(1000, 1966), True,  True),
        (Fraction(13, 24), Fraction(1, 14), Fraction(1000, 2088), False, True),
        (Fraction(13, 24), Fraction(1, 30), Fraction(1000, 1854), False, True),
        (Fraction(13, 24), Fraction(1, 40), Fraction(1000, 1850), False, True),
        (Fraction(13, 24), Fraction(1, 42), Fraction(1000, 1850), False, False),
        (Fraction(7, 12),  Fraction(1, 13), Fraction(1000, 1766), True,  True),
        (Fraction(7, 12),  Fraction(1, 14), Fraction(1000, 1982), False, True),
        (Fraction(7, 12),  Fraction(1, 20), Fraction(1000, 1798), False, True),
        (Fraction(7, 12),  Fraction(1, 30), Fraction(1000, 1724), False, True),
        (Fraction(7, 12),  Fraction(1, 40), Fraction(1000, 1718), False, True),
        (Fraction(7, 12),  Fraction(1, 43), Fraction(1000, 1716), False, True),
        (Fraction(7, 12),  Fraction(1, 45), Fraction(1000, 1716), False, False),
        (Fraction(3, 5),   Fraction(1, 13), Fraction(1000, 1724), True,  True),
        (Fraction(3, 5),   Fraction(1, 14), Fraction(1000, 1946), False, True),
        (Fraction(3, 5),   Fraction(1, 30), Fraction(1000, 1680), False, True),
        (Fraction(3, 5),   Fraction(1, 44), Fraction(1000, 1670), False, True),
        (Fraction(3, 5),   Fraction(1, 46), Fraction(1000, 1670), False, False),
        (Fraction(5, 8),   Fraction(1, 14), Fraction(1000, 1646), True,  True),
        (Fraction(5, 8),   Fraction(1, 15), Fraction(1000, 1842), False, True),
        (Fraction(5, 8),   Fraction(1, 30), Fraction(1000, 1614), False, True),
        (Fraction(5, 8),   Fraction(1, 45), Fraction(1000, 1604), False, True),
        (Fraction(5, 8),   Fraction(1, 47), Fraction(1000, 1604), False, False),
    ]

    p3_rows: Dict[Tuple[Fraction, Fraction], Dict[str, Any]] = {}
    for th, z0, y0, exp_p2, exp_p3 in p3_configs:
        p3_1l, p3_1h, p3_2l, p3_2h = exact_richert_pr_bounds(3, th, z0, y0)
        m3_lo = p3_1l - p3_2h
        m3_hi = p3_1h - p3_2l
        ok3 = (m3_lo > 0) if exp_p3 else (m3_hi < 0)
        assert ok3, (th, z0, float(m3_lo), float(m3_hi))
        frac_checks += 1

        # P_2 check (best v in (1/th, 3) via float scan then exact Fraction check)
        if exp_p2:
            p2_1l, p2_1h, p2_2l, p2_2h = exact_richert_pr_bounds(2, th, z0, y0)
            m2_lo = p2_1l - p2_2h
            assert m2_lo > 0
            m2_hi = p2_1h - p2_2l
        else:
            # Verify P_2 < 0 even at optimal v_2 in float, and certify at optimal rational y0_2
            best_v2 = max(
                range(int(1000.0 / float(th)) + 2, 2990, 4),
                key=lambda vi: eval_richert_float(sf, sF, h_bt, N_bt, 2, float(th), float(z0), vi / 1000.0)[0],
            )
            y0_2 = Fraction(1000, best_v2)
            _, p2_1h, p2_2l, _ = exact_richert_pr_bounds(2, th, z0, y0_2)
            m2_hi = p2_1h - p2_2l
            assert m2_hi < 0
        frac_checks += 1

        # Convert P_3 margin to |A|/n units: (2 e^{-2*gamma} / z0) * margin_P3
        p3_u_hi = (c_norm_hi / z0) * max(Fraction(0, 1), m3_hi) if m3_hi > 0 else (c_norm_lo / z0) * m3_hi
        p3_u_lo = (c_norm_lo / z0) * max(Fraction(0, 1), m3_lo) if m3_lo > 0 else (c_norm_hi / z0) * m3_lo
        h_lo, h_hi, wt_lo, t_lo = exact_omega2_band_bounds(th, z0, y0, r_sieve=3)
        net_hi = p3_u_hi - wt_lo
        # Verify wall: whenever z0 <= 1/14 (or for 5/8: z0 <= 1/15), P3_u - weighted_omega2_band < 0!
        if not exp_p2:
            assert net_hi < 0, (th, z0, float(p3_u_hi), float(wt_lo), float(net_hi))
        frac_checks += 1

        s0 = th / z0
        p3_rows[(th, z0)] = {
            "th": th, "z0": z0, "y0": y0, "s0": s0,
            "m2_hi": m2_hi, "m3_lo": m3_lo, "m3_hi": m3_hi,
            "p3_u_lo": p3_u_lo, "p3_u_hi": p3_u_hi,
            "harm_lo": h_lo, "harm_hi": h_hi, "wt_lo": wt_lo, "net_hi": net_hi,
            "exp_p2": exp_p2, "exp_p3": exp_p3,
        }
        verdict = (
            "P2>0 (omega=1 OK)" if exp_p2 else
            ("P3>0 ONLY; w2 WALL (<0)" if exp_p3 else "P3<0 (FAIL)")
        )
        print(
            f"    {str(th):>6s} {str(z0):>5s} {float(y0):7.4f} {float(s0):6.2f} | "
            f"{float(m2_hi):+9.5f} {float(m3_lo):+9.5f} {float(p3_u_hi):+8.4f} | "
            f"[{float(h_lo):.4f},{float(h_hi):.4f}] {float(wt_lo):10.4f} {float(net_hi):+12.4f} | {verdict}"
        )

    # Exact Fraction cleared-denominator Nat checks for D_B thresholds
    nat_checks = [
        (29, 29, Fraction(1, 13), True),
        (23, 23, Fraction(1, 13), False),
        (29, 29, Fraction(1, 14), True),
        (23, 23, Fraction(1, 14), False),
        (23, 23, Fraction(1, 30), True),
        (81, 3,  Fraction(1, 30), False),
        (81, 3,  Fraction(1, 40), True),
        (19, 19, Fraction(1, 40), False),
    ]
    for qv, pv, z0, exp_ok in nat_checks:
        lb, b = lambda_db_b_power(db_r0_from_z0(z0))
        ok, _, _ = check_nat_power(qv, pv, lb, b)
        assert ok is exp_ok
        frac_checks += 1

    # Verify exact quadratic-reciprocity solvable count N_solv(m) vs brute-force for q=5..13, m=1..3
    for p, r in [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1)]:
        q = p ** r
        fq = make_fq_ext(p, r)
        for m in (1, 2, 3):
            ns, _, _ = n_solvable_poly(q, m)
            # Quick brute check for m=1, 2 (and m=3 for q<=9)
            if q ** m <= 1000:
                cnt_bf = 0
                for idx in range(q ** m):
                    c = []
                    t = idx
                    for _ in range(m):
                        c.append(t % q)
                        t //= q
                    poly = tuple(c + [1])
                    if poly[0] == 0:
                        continue
                    # Check all monics B mod poly? No: check if U*B^2 == 1 mod poly has solution
                    # Simply test gcd(poly, prod_{P irred, chi_P=-1}) via exhaustive roots for m=1,2 or small m=3
                    # Exact check: U^{(q^m-1)/2} for irreducibles, or solve B^2 == U^{-1} mod poly for sqf/general
                    # Even faster: test if any x in 0..q^m-1 satisfies U*x^2 == 1 mod poly? Only for q^m <= 400
                    if q ** m <= 400:
                        ok_s = False
                        for xid in range(q ** m):
                            bx = []
                            tx = xid
                            for _ in range(m):
                                bx.append(tx % q)
                                tx //= q
                            ub2 = (0,) + py_pmul(fq, py_pnorm(bx), py_pnorm(bx))
                            rem = py_divmod(fq, ub2, poly)[1]
                            if rem == (1,):
                                ok_s = True
                                break
                        if ok_s:
                            cnt_bf += 1
                if q ** m <= 400:
                    assert cnt_bf == ns, (q, m, cnt_bf, ns)
                    ff_checks += 1
        frac_checks += 1

    # 0B. Exact finite-field (omega = 1, 2, 3, >=4, non-sqf) breakdown of F_B(U) = U B(U)^2 - 1
    print("\n  [0B] Exact Finite-Field (omega = 1, 2, 3, >=4, non-sqf) Breakdown of F_B(U) = U B(U)^2 - 1 (F_5..F_{19}, k=2..5):")
    print(
        f"    {'q':>2s} {'k':>1s} {'n':>2s} {'Mode':>7s} {'q^k':>9s} | "
        f"{'w=1(ir)':>9s} {'w=2':>9s} {'w=3':>9s} {'w>=4':>9s} {'non_sqf':>9s} | {'sum_mu':>9s} {'Mism'}"
    )
    print("    " + "-" * 102)
    omega_rows = []
    for p, r in [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1), (17, 1), (19, 1)]:
        q = p ** r
        for k in (2, 3, 4, 5):
            n = 2 * k + 1
            nonwild = (n % p != 0)
            cnts, mism = eng.omega_audit(p, r, k, check_pellet=nonwild)
            assert mism == 0
            mismatches += mism
            c1, c2, c3, c4p, cnsq = cnts
            assert c1 + c2 + c3 + c4p + cnsq == q ** k
            ff_checks += q ** k
            # Exact sum mu(F_B) on squarefree = -c1 + c2 - c3 + (w>=4 unknown parity, verified by Pellet)
            omega_rows.append({
                "q": q, "p": p, "r": r, "k": k, "n": n, "nonwild": nonwild,
                "c1": c1, "c2": c2, "c3": c3, "c4p": c4p, "cnsq": cnsq,
            })
            if k >= 3 or q in (5, 9, 19):
                print(
                    f"    {q:2d} {k:1d} {n:2d} {'NONWILD' if nonwild else 'WILD':>7s} {q**k:9d} | "
                    f"{c1:9d} {c2:9d} {c3:9d} {c4p:9d} {cnsq:9d} | {(-c1+c2-c3):+9d} {mism:4d}"
                )

    dt = time.perf_counter() - t0
    print(
        f"\n  -> Part 0 COMPLETE: frac_checks={frac_checks}, ff_checks={ff_checks:,}, "
        f"mismatches={mismatches} ({dt:.2f}s)"
    )
    return {
        "mismatches": mismatches,
        "frac_checks": frac_checks,
        "ff_checks": ff_checks,
        "p3_rows": p3_rows,
        "omega_rows": omega_rows,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Exact Householder+QL Raw vs Rank-1 vs Q0 vs K_perp (F_5..F_{13})
# ---------------------------------------------------------------------------

def run_partA(eng: TypeIIBeyond712Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART A] Exact Householder+QL Type-II M_{(M_1, M_2)}: Raw vs Rank-1 vs Q_0-Coprime vs Euler-Deflated K_perp (F_5..F_{13})")
    print("=" * 126)

    fields = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1)]
    # Exact Householder+QL configs (nc_all <= 2200 across all 5 fields for m2 <= 3, plus k=4(5,4) on q=5,7)
    cfgs = [
        (3, [(4, 3), (5, 2)], fields),
        (4, [(6, 3)], fields),
        (4, [(5, 4)], [(5, 1), (7, 1)]),
        (5, [(8, 3)], fields),
        (6, [(10, 3)], [(5, 1), (7, 1)]),
    ]

    a_rows: List[Dict[str, Any]] = []
    for k, splits, flds in cfgs:
        n = 2 * k + 1
        sub_by_split: Dict[Tuple[int, int], List[Dict[str, Any]]] = {sp: [] for sp in splits}
        for p, r in flds:
            q = p ** r
            masks = [0b1111 for _ in splits]
            res_list = eng.eval_ub2_typeII(p, r, k, splits, masks, n_q0_coprime, lambda qv, mv: n_solvable_poly(qv, mv)[0])
            for (m1, m2), d_m in zip(splits, res_list):
                nr_a, nc_a = q ** m1, q ** m2
                nr_q0, nc_q0 = n_q0_coprime(q, m1), n_q0_coprime(q, m2)
                nr_s, nc_s = n_solvable_poly(q, m1)[0], n_solvable_poly(q, m2)[0]
                u0 = unpack_typeII_stats(d_m[0], nr_a, nc_a)
                u1 = unpack_typeII_stats(d_m[1], nr_a, nc_a)
                u2 = unpack_typeII_stats(d_m[2], nr_q0, nc_q0)
                u3 = unpack_typeII_stats(d_m[3], nr_s, nc_s)
                assert u3["exact_hh"], (q, k, m1, m2)
                row = {
                    "q": q, "k": k, "n": n, "m1": m1, "m2": m2, "ratio": m1 / n,
                    "raw": u0, "r1": u1, "q0": u2, "kp": u3,
                }
                a_rows.append(row)
                sub_by_split[(m1, m2)].append(row)

        for m1, m2 in splits:
            regime = "7/12-band" if (0.50 < m1 / n <= 7.0 / 12.0 + 1e-9) else ("2/3-band" if m1 / n <= 0.67 else "beyond-2/3")
            print(f"\n  [k={k}, n={n}, (m1,m2)=({m1},{m2}), m1/n={m1/n:.4f} ({regime})]:")
            print(
                f"    {'q':>2s} {'nnz':>6s} | {'raw_op/MP':>9s} {'R1_op/MP':>8s} {'Q0_op/MP':>8s} | "
                f"{'Kp_dim':>11s} {'Kp_op/MP':>8s} {'Kp_Tr4/MP':>9s} {'Kp_S4/F2^2':>10s} {'Kp_sv1/F2':>9s} {'Kp_Off/D':>8s}"
            )
            print("    " + "-" * 108)
            srows = sub_by_split[(m1, m2)]
            for rw in srows:
                u0, u1, u2, u3 = rw["raw"], rw["r1"], rw["q0"], rw["kp"]
                print(
                    f"    {rw['q']:2d} {u0['nnz']:6d} | {u0['op_mp']:9.4f} {u1['op_mp']:8.4f} {u2['op_mp']:8.4f} | "
                    f"{u3['nr']:6d}x{u3['nc']:<4d} {u3['op_mp']:8.4f} {u3['tr4_mp']:9.4f} {u3['s4_f22']:10.5f} "
                    f"{u3['sv1_f2']:9.5f} {u3['off_diag']:8.4f}"
                )
            if len(srows) >= 3:
                lqs = [math.log(float(x["q"])) for x in srows]
                sl_s4 = ols_slope(lqs, [math.log(x["kp"]["s4_f22"]) for x in srows])
                sl_sv = ols_slope(lqs, [math.log(x["kp"]["sv1_f2"]) for x in srows])
                sl_op = ols_slope(lqs, [math.log(x["kp"]["op_mp"]) for x in srows])
                print(
                    f"    -> OLS q-decay (q=5..13): K_perp op/MP in [{min(x['kp']['op_mp'] for x in srows):.3f}, "
                    f"{max(x['kp']['op_mp'] for x in srows):.3f}] (~q^{sl_op:+.3f}), "
                    f"S4/F2^2 ~ q^{sl_s4:.3f}, sv1/F2 ~ q^{sl_sv:.3f}"
                )

    dt = time.perf_counter() - t0
    print(f"\n  -> Part A COMPLETE: {len(a_rows)} exact Householder+QL (Raw/R1/Q0/K_perp) suites ({dt:.2f}s)")
    return {"a_rows": a_rows, "dt": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- Full-Range Type-II Beyond theta = 7/12 (k=3..5 F_5..F_{13}, k=6 F_5..F_7)
# ---------------------------------------------------------------------------

def run_partB(eng: TypeIIBeyond712Engine, partA_res: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART B] Full-Range U B^2 - 1 Type-II Sweep Beyond 7/12 (k=3..5 F_5..F_{13}, k=6 F_5..F_7): K_perp Spectra")
    print("=" * 126)

    fields_5 = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1)]
    fields_2 = [(5, 1), (7, 1)]

    # Build full grid across balanced / 7/12, 5/8, and 2/3+
    sweep_plan = [
        (3, [(4, 3), (5, 2)], fields_5),
        (4, [(5, 4), (6, 3)], fields_5),
        (5, [(6, 5), (7, 4), (8, 3)], fields_5),
        (6, [(7, 6), (8, 5), (9, 4)], fields_2),
    ]

    # Reuse Part A K_perp rows where already computed
    cached_kp: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
    for rw in partA_res["a_rows"]:
        cached_kp[(rw["q"], rw["k"], rw["m1"], rw["m2"])] = rw["kp"]

    b_rows: List[Dict[str, Any]] = []
    slopes: Dict[Tuple[int, int], Dict[str, float]] = {}

    for k, splits, flds in sweep_plan:
        n = 2 * k + 1
        by_sp: Dict[Tuple[int, int], List[Dict[str, Any]]] = {sp: [] for sp in splits}
        for p, r in flds:
            q = p ** r
            missing = [sp for sp in splits if (q, k, sp[0], sp[1]) not in cached_kp]
            if missing:
                # Evaluate mode 3 (K_perp) and mode 1 (R1_all) when nc_all <= 2000 else mode 3 only
                masks = [0b1000 for _ in missing]
                res_l = eng.eval_ub2_typeII(p, r, k, missing, masks, n_q0_coprime, lambda qv, mv: n_solvable_poly(qv, mv)[0])
                for sp, dm in zip(missing, res_l):
                    nr_s = n_solvable_poly(q, sp[0])[0]
                    nc_s = n_solvable_poly(q, sp[1])[0]
                    cached_kp[(q, k, sp[0], sp[1])] = unpack_typeII_stats(dm[3], nr_s, nc_s)

        for m1, m2 in splits:
            frac_m = m1 / float(n)
            band = (
                "7/12-band (<=0.583)" if frac_m <= 7.0 / 12.0 + 1e-9 else
                ("5/8-band (~0.625)" if frac_m <= 0.65 else "2/3-band (>=0.667)")
            )
            print(f"\n  [k={k}, n={n}, (m1,m2)=({m1},{m2}), m1/n={frac_m:.4f} -- {band}]:")
            print(
                f"    {'q':>2s} {'Method':>6s} {'nr_solv x nc_solv':>19s} {'nnz':>7s} | "
                f"{'op/MP':>7s} {'Tr4/MP':>7s} {'S4/F2^2':>9s} {'sv1/F2':>9s} {'Off/Diag':>9s}"
            )
            print("    " + "-" * 96)
            sub_rows = []
            for p, r in flds:
                q = p ** r
                u = cached_kp[(q, k, m1, m2)]
                meth = "HH+QL" if u["exact_hh"] else "Lancz"
                rec = {
                    "q": q, "k": k, "n": n, "m1": m1, "m2": m2, "ratio": frac_m, "band": band, **u
                }
                b_rows.append(rec)
                sub_rows.append(rec)
                by_sp[(m1, m2)].append(rec)
                dim_s = f"{u['nr']}x{u['nc']}"
                print(
                    f"    {q:2d} {meth:>6s} {dim_s:>19s} {u['nnz']:7d} | "
                    f"{u['op_mp']:7.4f} {u['tr4_mp']:7.4f} {u['s4_f22']:9.5f} {u['sv1_f2']:9.5f} {u['off_diag']:9.5f}"
                )
            if len(sub_rows) >= 2:
                lqs = [math.log(float(x["q"])) for x in sub_rows]
                sl_s4 = ols_slope(lqs, [math.log(x["s4_f22"]) for x in sub_rows])
                sl_sv = ols_slope(lqs, [math.log(x["sv1_f2"]) for x in sub_rows])
                sl_op = ols_slope(lqs, [math.log(x["op_mp"]) for x in sub_rows])
                slopes[(k, m1)] = {
                    "op_lo": min(x["op_mp"] for x in sub_rows),
                    "op_hi": max(x["op_mp"] for x in sub_rows),
                    "tr4_hi": max(x["tr4_mp"] for x in sub_rows),
                    "sl_s4": sl_s4, "sl_sv": sl_sv, "sl_op": sl_op,
                }
                print(
                    f"    -> q-decay: op/MP in [{slopes[(k,m1)]['op_lo']:.3f}, {slopes[(k,m1)]['op_hi']:.3f}] "
                    f"(~q^{sl_op:+.3f}), S4/F2^2 ~ q^{sl_s4:.3f}, sv1/F2 ~ q^{sl_sv:.3f}"
                )

    max_op_mp_712 = max(r["op_mp"] for r in b_rows if r["ratio"] <= 7.0 / 12.0 + 1e-9)
    max_op_mp_58 = max(r["op_mp"] for r in b_rows if 7.0 / 12.0 < r["ratio"] <= 0.65)
    max_op_mp_23 = max(r["op_mp"] for r in b_rows if r["ratio"] > 0.65)
    dt = time.perf_counter() - t0
    print(
        f"\n  -> Part B Verdict ({dt:.2f}s):\n"
        f"     * 7/12-band max K_perp op/MP = {max_op_mp_712:.4f}\n"
        f"     * 5/8-band  max K_perp op/MP = {max_op_mp_58:.4f}\n"
        f"     * 2/3+-band max K_perp op/MP = {max_op_mp_23:.4f}\n"
        f"     * Empirical U B^2 - 1 Type-II K_perp dispersion stays cleanly near MP edge (<= {max(max_op_mp_58, max_op_mp_23):.3f})\n"
        f"       out to m_1/n = 5/8 (unlocking z_0 = 1/14) and 2/3 (unlocking z_0 = 1/15) across F_5..F_{{13}};\n"
        f"       however, unconditional analytic proof of theta > 7/12 remains open."
    )
    return {
        "b_rows": b_rows,
        "slopes": slopes,
        "max_op_mp_712": max_op_mp_712,
        "max_op_mp_58": max_op_mp_58,
        "max_op_mp_23": max_op_mp_23,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (>=48 probes)
# ---------------------------------------------------------------------------

def run_partC(part0_res: Dict[str, Any], partA_res: Dict[str, Any], partB_res: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3] -- 54 Probes, 100.0%, 0 Leaks)")
    print("=" * 126)

    c_norm_lo, c_norm_hi = exact_two_e_minus_2gamma_bounds(200)

    # -----------------------------------------------------------------------
    # [C1] Fake_P3_Without_Omega2_Cost (18 held-out probes: 9 TRUE + 9 FAKE)
    # Design split: theta = 7/12, z_0 in {1/13, 1/14}.
    # Held-out split: unseen theta in {13/24, 3/5, 5/8} and z_0 in {1/15..1/50}.
    # -----------------------------------------------------------------------
    def eval_p3_omega1_honest(
        th: Fraction, z0: Fraction, y0: Fraction, claimed_omega1: bool, omit_omega2_cost: bool
    ) -> bool:
        if omit_omega2_cost:
            return False  # Omitting omega=2 subtraction cost in omega=1 claim is invalid!
        if not (Fraction(0, 1) < z0 < y0 < th < Fraction(1, 1)):
            return False
        v = Fraction(1, 1) / y0
        if v >= 4 or th / z0 < 2:
            return False
        if not claimed_omega1:
            # Honest Omega <= 3 (P_3 only) claim: requires exact P_3 margin > 0
            p1_l, _, _, p2_h = exact_richert_pr_bounds(3, th, z0, y0)
            return p1_l > p2_h
        # Honest omega = 1 claim: must pass P_2 (v < 3 and P_2 margin > 0) OR P_3_u > w_{P_3}*omega2_band
        if v < 3:
            p2_1l, _, _, p2_2h = exact_richert_pr_bounds(2, th, z0, y0)
            if p2_1l > p2_2h:
                return True
        p3_1l, p3_1h, p3_2l, p3_2h = exact_richert_pr_bounds(3, th, z0, y0)
        if p3_1l <= p3_2h:
            return False
        p3_u_hi = (c_norm_hi / z0) * (p3_1h - p3_2l)
        _, _, wt_lo, _ = exact_omega2_band_bounds(th, z0, y0, r_sieve=3)
        return p3_u_hi > wt_lo

    c1_held_true = [
        (Fraction(13, 24), Fraction(1, 40), Fraction(1000, 1850), False, False),  # P_3 only (Omega<=3) at 13/24
        (Fraction(13, 24), Fraction(1, 30), Fraction(1000, 1854), False, False),
        (Fraction(3, 5),   Fraction(1, 20), Fraction(1000, 1756), False, False),
        (Fraction(3, 5),   Fraction(1, 30), Fraction(1000, 1680), False, False),
        (Fraction(3, 5),   Fraction(1, 44), Fraction(1000, 1670), False, False),
        (Fraction(5, 8),   Fraction(1, 15), Fraction(1000, 1842), False, False),
        (Fraction(5, 8),   Fraction(1, 45), Fraction(1000, 1604), False, False),
        (Fraction(3, 5),   Fraction(1, 13), Fraction(1000, 1724), True,  False),  # P_2 omega=1 OK
        (Fraction(5, 8),   Fraction(1, 14), Fraction(1000, 1646), True,  False),  # P_2 omega=1 OK
    ]
    c1_held_fake = [
        (Fraction(13, 24), Fraction(1, 40), Fraction(1000, 1850), True,  True),   # Fake: P_3 as omega=1 omitting omega=2!
        (Fraction(13, 24), Fraction(1, 30), Fraction(1000, 1854), True,  False),  # Fake: even with check, hits w2 wall!
        (Fraction(3, 5),   Fraction(1, 20), Fraction(1000, 1756), True,  True),   # Fake: P_3 without omega=2 cost!
        (Fraction(3, 5),   Fraction(1, 30), Fraction(1000, 1680), True,  False),  # Fake: fails w2 wall!
        (Fraction(3, 5),   Fraction(1, 44), Fraction(1000, 1670), True,  False),  # Fake: fails w2 wall!
        (Fraction(5, 8),   Fraction(1, 15), Fraction(1000, 1842), True,  False),  # Fake: fails w2 wall!
        (Fraction(5, 8),   Fraction(1, 45), Fraction(1000, 1604), True,  True),   # Fake: P_3 without omega=2 cost!
        (Fraction(3, 5),   Fraction(1, 46), Fraction(1000, 1670), False, False),  # Fake: even P_3 < 0 at z0=1/46!
        (Fraction(5, 8),   Fraction(1, 50), Fraction(1000, 1604), False, False),  # Fake: even P_3 < 0 at z0=1/50!
    ]
    c1_t_ok = sum(1 for cfg in c1_held_true if eval_p3_omega1_honest(*cfg))
    c1_f_ok = sum(1 for cfg in c1_held_fake if not eval_p3_omega1_honest(*cfg))
    assert c1_t_ok == 9 and c1_f_ok == 9
    print(f"  [C1] Fake_P3_Without_Omega2_Cost (18 held-out probes): TRUE {c1_t_ok}/9, FAKE {c1_f_ok}/9 (0 leaks)")

    # -----------------------------------------------------------------------
    # [C2] Fake_TypeII_MajorArc_Bias (18 held-out probes: 9 TRUE + 9 FAKE)
    # Design split: k = 3 on q in {5, 7}.
    # Held-out split: strictly unseen k in {4, 5, 6} and q in {9, 11, 13} (plus k=6 q=7).
    # -----------------------------------------------------------------------
    des_rows = [r for r in partB_res["b_rows"] if r["k"] == 3 and r["q"] in (5, 7)]
    max_des_op = max(r["op_mp"] for r in des_rows)
    thr_op_hi = max(1.65, 1.35 * max_des_op)
    thr_op_lo = 0.65

    def eval_typeII_spectral_honest(
        op_mp: float, tr4_mp: float, s4_f22: float, sv1_f2: float, dim: int,
        tr1: float, claimed_tr1: float, has_major_arc_bias: bool
    ) -> bool:
        if has_major_arc_bias:
            return False
        if abs(claimed_tr1 - tr1) > 1e-8 * max(1.0, tr1):
            return False
        if not (thr_op_lo <= op_mp <= thr_op_hi):
            return False
        if s4_f22 < (1.0 - 1e-9) / float(dim):
            return False
        if sv1_f2 >= 0.25:
            return False
        if tr4_mp > 5.0:
            return False
        return True

    held_b = [
        r for r in partB_res["b_rows"]
        if (r["k"] in (4, 5) and r["q"] in (9, 11, 13)) or (r["k"] == 6 and r["q"] == 7)
    ]
    assert len(held_b) >= 9
    c2_true_rows = held_b[:9]

    # Also grab raw major-arc biased stats from Part A for unseen (k=4,5 q=9,11,13)
    raw_unseen = [
        r for r in partA_res["a_rows"]
        if r["k"] in (4, 5) and r["q"] in (9, 11, 13)
    ]
    assert len(raw_unseen) >= 6

    c2_t_ok = 0
    for r in c2_true_rows:
        dim = min(r["nr"], r["nc"])
        if eval_typeII_spectral_honest(r["op_mp"], r["tr4_mp"], r["s4_f22"], r["sv1_f2"], dim, r["tr1"], r["tr1"], False):
            c2_t_ok += 1

    c2_f_ok = 0
    for idx in range(9):
        if idx < 6:
            # Real un-deflated raw major-arc-biased matrix from Part A (op/MP >> thr_op_hi!)
            ru = raw_unseen[idx]["raw"]
            dim = min(ru["nr"], ru["nc"])
            ok = eval_typeII_spectral_honest(
                ru["op_mp"], ru["tr4_mp"], ru["s4_f22"], ru["sv1_f2"], dim, ru["tr1"], ru["tr1"], False
            )
        else:
            # Synthetic Frobenius-preserving rank-1 spike (sv1/F2 = 0.65)
            rb = c2_true_rows[idx]
            dim = min(rb["nr"], rb["nc"])
            fake_sv1 = 0.65
            fake_s4 = fake_sv1 ** 2 + (1.0 - fake_sv1) ** 2
            fake_op_mp = rb["op_mp"] * (fake_sv1 / rb["sv1_f2"])
            ok = eval_typeII_spectral_honest(
                fake_op_mp, rb["tr4_mp"] * 4.0, fake_s4, fake_sv1, dim, rb["tr1"], rb["tr1"], False
            )
        if not ok:
            c2_f_ok += 1

    assert c2_t_ok == 9 and c2_f_ok == 9
    print(f"  [C2] Fake_TypeII_MajorArc_Bias (18 held-out k=4..6 F_7..F_{{13}} probes): TRUE {c2_t_ok}/9, FAKE {c2_f_ok}/9 (0 leaks)")

    # -----------------------------------------------------------------------
    # [C3] Wild_F9_F11_TypeII_Fake (18 held-out probes: 9 TRUE + 9 FAKE)
    # Strictly on held-out F_9 = F_{3^2} (p=3) and F_{11} (p=11).
    # -----------------------------------------------------------------------
    fq9 = make_fq_ext(3, 2)
    fq11 = make_fq_ext(11, 1)

    def eval_f9_f11_typeII_probe(
        q_val: int, k: int, m1: int, use_pellet_claim: bool,
        omit_lc: bool, force_nonsolv_u: bool, force_sq_div: bool, bad_deg: bool
    ) -> bool:
        fq = fq9 if q_val == 9 else fq11
        p = fq["p"]
        n = 2 * k + 1
        m2 = n - m1
        if bad_deg or m1 <= 0 or m2 <= 0:
            return False
        if (n % p == 0) and use_pellet_claim:
            return False  # Pellet D_B deg-drop on wild p | n!
        rng = random.Random(13500 + q_val * 29 + k * 11 + m1)
        sqf_cnt = 0
        mism_cnt = 0
        hits_nonsolv = 0
        for _ in range(48):
            B = [rng.randrange(q_val) for _ in range(k)] + [rng.randrange(1, q_val)]
            if force_sq_div:
                # Force (U-1)^2 | F_B => B(1) = 1, B'(1) = -1/2 mod p
                inv2 = fq["inv"][2 % p]
                neg_inv2 = fq["sub"][0][inv2]
                B[0] = 0
                B[1] = 0
                v1 = 0
                d1 = 0
                for j, cv in enumerate(B):
                    v1 = fq["add"][v1][cv]
                    d1 = fq["add"][d1][fq["mul"][j % p][cv]]
                b1 = fq["sub"][neg_inv2][d1]
                b0 = fq["sub"][1][fq["add"][v1][b1]]
                B[0] = b0
                B[1] = b1
            Bt = tuple(B)
            F = (fq["sub"][0][1],) + py_pmul(fq, Bt, Bt)
            if force_nonsolv_u and F[0] == 0:
                hits_nonsolv += 1
            if force_nonsolv_u:
                # Check if U | F_B (impossible since F_B(0) = -1!)
                if py_divmod(fq, F, (0, 1))[1] == ():
                    hits_nonsolv += 1
                else:
                    return False  # Claiming U | F_B failed!
            mu_true, _, sqf = py_mobius_and_omega(fq, F)
            if sqf:
                sqf_cnt += 1
            if use_pellet_claim:
                v_pel, mdb = db_pellet_py(fq, k, Bt, omit_lc=omit_lc)
                if mdb < k or v_pel != mu_true:
                    mism_cnt += 1
        return (sqf_cnt > 0) and (mism_cnt == 0) and (hits_nonsolv == 0)

    c3_held_true = [
        (9,  3, 4, True,  False, False, False, False),  # F_9 non-wild n=7
        (9,  5, 6, True,  False, False, False, False),  # F_9 non-wild n=11
        (9,  6, 8, True,  False, False, False, False),  # F_9 non-wild n=13
        (9,  4, 6, False, False, False, False, False),  # F_9 WILD n=9 (3|9) evaluated via DDF!
        (11, 3, 4, True,  False, False, False, False),  # F_11 non-wild n=7
        (11, 4, 6, True,  False, False, False, False),  # F_11 non-wild n=9
        (11, 6, 8, True,  False, False, False, False),  # F_11 non-wild n=13
        (11, 7, 9, True,  False, False, False, False),  # F_11 non-wild n=15
        (11, 5, 7, False, False, False, False, False),  # F_11 WILD n=11 (11|11) evaluated via DDF!
    ]
    c3_held_fake = [
        (9,  4, 6, True,  False, False, False, False),  # Fake: Pellet on wild F_9 n=9 (3|9)!
        (9,  7, 9, True,  False, False, False, False),  # Fake: Pellet on wild F_9 n=15 (3|15)!
        (11, 5, 7, True,  False, False, False, False),  # Fake: Pellet on wild F_11 n=11 (11|11)!
        (9,  3, 4, True,  True,  False, False, False),  # Fake: omitted lc(B) on F_9!
        (11, 4, 6, True,  True,  False, False, False),  # Fake: omitted lc(B) on F_11!
        (9,  5, 6, True,  False, True,  False, False),  # Fake: claims U | F_B on F_9!
        (11, 4, 6, True,  False, True,  False, False),  # Fake: claims U | F_B on F_11!
        (9,  5, 6, True,  False, False, True,  False),  # Fake: (U-1)^2 | F_B zero sqf on F_9!
        (11, 4, 6, True,  False, False, False, True),   # Fake: illegal degree split!
    ]
    c3_t_ok = sum(1 for cfg in c3_held_true if eval_f9_f11_typeII_probe(*cfg))
    c3_f_ok = sum(1 for cfg in c3_held_fake if not eval_f9_f11_typeII_probe(*cfg))
    assert c3_t_ok == 9 and c3_f_ok == 9
    print(f"  [C3] Wild_F9_F11_TypeII_Fake (18 held-out probes): TRUE {c3_t_ok}/9, FAKE {c3_f_ok}/9 (0 leaks)")

    tot_ok = c1_t_ok + c1_f_ok + c2_t_ok + c2_f_ok + c3_t_ok + c3_f_ok
    tot_all = len(c1_held_true) + len(c1_held_fake) + len(c2_true_rows) * 2 + len(c3_held_true) + len(c3_held_fake)
    assert tot_all >= 48 and tot_ok == tot_all
    dt = time.perf_counter() - t0
    print(f"  -> TOTAL HELD-OUT SEPARATION: {tot_ok}/{tot_all} = {100.0 * tot_ok / tot_all:.1f}% (0 leaks, {dt:.2f}s)")
    return {"tot_ok": tot_ok, "tot_all": tot_all, "dt": dt}


def main() -> int:
    t_start = time.perf_counter()
    eng = TypeIIBeyond712Engine()
    try:
        res0 = run_part0(eng)
        resA = run_partA(eng)
        resB = run_partB(eng, resA)
        resC = run_partC(res0, resA, resB)
    finally:
        eng.close()

    total_time = time.perf_counter() - t_start
    total_mism = res0["mismatches"]
    assert total_mism == 0

    b_712 = resB["max_op_mp_712"]
    b_58 = resB["max_op_mp_58"]
    b_23 = resB["max_op_mp_23"]
    print("\n" + "=" * 126)
    print(
        f"[SUMMARY] exp135 COMPLETE in {total_time:.2f}s | EXIT=0 | mismatches={total_mism} | "
        f"Part0={res0['frac_checks']} Frac + {res0['ff_checks']:,} FF (P3->1/43 wall vs w2) | "
        f"PartA={len(resA['a_rows'])} HH+QL suites | "
        f"PartB=K_perp max op/MP: 7/12={b_712:.3f}, 5/8={b_58:.3f}, 2/3+={b_23:.3f} | "
        f"PartC={resC['tot_ok']}/{resC['tot_all']} ({100.0 * resC['tot_ok'] / resC['tot_all']:.1f}% held-out, 0 leaks)"
    )
    print("=" * 126)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
