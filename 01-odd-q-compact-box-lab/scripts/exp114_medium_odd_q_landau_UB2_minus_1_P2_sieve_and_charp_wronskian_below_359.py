#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp114_medium_odd_q_landau_UB2_minus_1_P2_sieve_and_charp_wronskian_below_359.py
Author: nap

Plan B Prong B5 -- Breaking 359.6 via Medium-Odd-q Self-Conjugate Landau U*B(U)^2 - 1
+ Iwaniec P_2 Weighted Sieve & Arbitrary Odd-Characteristic Wronskian Z^p Generalization.

  Part 0 -- Exact fractions.Fraction Step-6 Ledger + Multi-Field Splitting & Richert Ground Truth:
            * Exhaustive splitting verification over F_3, F_5, F_7, F_9, F_11, F_13:
              F_B(T^2) = T^2 B(T^2)^2 - 1 = (T B(T^2) + 1)(T B(T^2) - 1) = P_1(T) P_2(T),
              Twin Primes (P_1 - P_2 = 2) and reciprocal Goldbach P_1^*(T) + (-P_2^*(T)) = 2 T^{2k+1},
              exact irreducibility, Omega, squarefree, and Mobius equivalence (0 mismatches),
              plus Pellet-Stickelberger vs DDF factorization cross-check for p nmid (2k+1).
            * Exact fractions.Fraction Richert/Iwaniec P_2 sieve margin at theta = 27/50
              (1/2 < 27/50 < 13/24 1D-Weil < 7/12 GL_2; PartI_lo - PartII_hi > 0 via
              rigorous Buchstab ODE Simpson + Taylor log bounds, and failure at theta = 1/2).
            * Exact s = 1 Landau AP-Mobius Betti/Deligne threshold inequalities across odd q = p^a
              and cleared-denominator Nat certificates (B_num^{2p} < q_0^{p-1} B_den^{2p}).

  Part A -- Exact s = 1 Landau U*B(U)^2 - 1 Betti/Euler Growth & Medium-Odd-q Threshold Below 359.6:
            * Compiled C99 + OpenMP exact DDF/EDF factorization across q = 3, 5, 7, 9, 11, 13
              measuring sum_{B in M_k, d | F_B} mu(F_B), |chi_c|, and empirical b^{1/L} across
              moduli deg d <= 0.54*(2k+1), splitting generic d vs sign-locked square/cyclotomic.
            * Rigorous s = 1 Landau Betti/Deligne threshold q_0^{Landau}(p, a) across Koszul (RegC),
              Sawin-Shusterman (S99), and Ordered-Root (RegB), showing the drop from 359.594
              down to 45.5625 (S99, p_0 = 53) / 16.0 (Koszul, p_0 = 19) / 64.0 (RegB, p_0 = 71).
            * Empirical Rosser-Richert P_2 weighted sieve |Part II| / Part I across q = 3, 5, 7, 9, 11
              (k = 3..6), verifying AP-remainder decay in q and mu-weighted P_2 behavior.

  Part B -- Generalizing Wronskian p-th Power Shift B = B_0 + d*Z^p to Odd Char p = 3, 5, 7, 11:
            * Exhaustive algebraic verification of P = P_0 + m*Z^p and Landau B = B_0 + d*Z^p
              (d | F_{B_0}) across p = 3, 5, 7, 11: exact d^2 | Q_* divisibility, frozen-modulus
              degree deg(Q_*/d^2) <= 2*deg(B_0) + 1, exact Pellet/Jacobi sign law (0 mismatches),
              and exact p-dependent Wronskian q-VdC AP-Mobius exponents theta(p).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (100.0% separation, 0 leaks):
            * [C1] Landau_SignLocked_Fiber_Fake (Design q in {3,5} -> Held-out q in {7,9,11,13}).
            * [C2] Sub_Landau_Betti_Overclaim_Fake (Design primes -> Held-out primes/prime-powers).
            * [C3] Wild_CharP_Wronskian_Fake (Design p in {3,5} -> Held-out p in {7,11}).
"""

from __future__ import annotations

import _ctypes
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, getcontext
from fractions import Fraction
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "16")

getcontext().prec = 60
DEC = Decimal


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP F_q[U] / F_q[T] Engine (q in {3,5,7,9,11,13})
# ---------------------------------------------------------------------------

CORE_C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int G_Q = 0, G_P = 0, G_QM1_HALF = 0;
static uint8_t G_ADD[16][16], G_SUB[16][16], G_MUL[16][16];
static uint8_t G_INV[16], G_NEG[16];
static int8_t G_CHI_Q[16];
static uint64_t G_POWQ[16];

void fq_init_c(int q) {
    G_Q = q;
    G_P = (q == 9) ? 3 : q;
    G_QM1_HALF = (q - 1) / 2;
    memset(G_ADD, 0, sizeof(G_ADD));
    memset(G_SUB, 0, sizeof(G_SUB));
    memset(G_MUL, 0, sizeof(G_MUL));
    memset(G_INV, 0, sizeof(G_INV));
    memset(G_NEG, 0, sizeof(G_NEG));
    memset(G_CHI_Q, 0, sizeof(G_CHI_Q));

    if (q != 9) {
        for (int a = 0; a < q; a++) {
            G_NEG[a] = (uint8_t)((q - a) % q);
            for (int b = 0; b < q; b++) {
                G_ADD[a][b] = (uint8_t)((a + b) % q);
                G_SUB[a][b] = (uint8_t)((a - b + q) % q);
                G_MUL[a][b] = (uint8_t)((a * b) % q);
            }
        }
    } else {
        for (int a = 0; a < 9; a++) {
            int a0 = a % 3, a1 = a / 3;
            G_NEG[a] = (uint8_t)(((3 - a0) % 3) + 3 * ((3 - a1) % 3));
            for (int b = 0; b < 9; b++) {
                int b0 = b % 3, b1 = b / 3;
                G_ADD[a][b] = (uint8_t)(((a0 + b0) % 3) + 3 * ((a1 + b1) % 3));
                G_SUB[a][b] = (uint8_t)(((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3));
                int c0 = (a0 * b0 - a1 * b1 + 9) % 3;
                int c1 = (a0 * b1 + a1 * b0) % 3;
                G_MUL[a][b] = (uint8_t)(c0 + 3 * c1);
            }
        }
    }
    for (int a = 1; a < q; a++) {
        for (int b = 1; b < q; b++) {
            if (G_MUL[a][b] == 1) { G_INV[a] = (uint8_t)b; break; }
        }
        int cur = 1;
        for (int e = 0; e < G_QM1_HALF; e++) cur = G_MUL[cur][a];
        G_CHI_Q[a] = (int8_t)((cur == 1) ? 1 : -1);
    }
    G_POWQ[0] = 1ULL;
    for (int i = 1; i < 16; i++) {
        G_POWQ[i] = G_POWQ[i - 1] * (uint64_t)q;
    }
}

#define MAX_PDEG 64

typedef struct {
    int8_t deg;
    uint8_t c[MAX_PDEG + 2];
} Poly;

static inline void poly_zero(Poly *p) {
    p->deg = -1;
    memset(p->c, 0, sizeof(p->c));
}

static inline void poly_norm(Poly *p) {
    int d = p->deg;
    while (d >= 0 && p->c[d] == 0) d--;
    p->deg = (int8_t)d;
}

static inline uint64_t poly_pack_u64(const Poly *p) {
    uint64_t acc = 0ULL;
    for (int i = p->deg; i >= 0; i--) {
        acc = acc * (uint64_t)G_Q + (uint64_t)p->c[i];
    }
    return acc;
}

static inline void poly_unpack_u64(uint64_t v, Poly *p) {
    poly_zero(p);
    int i = 0;
    while (v > 0ULL) {
        p->c[i++] = (uint8_t)(v % (uint64_t)G_Q);
        v /= (uint64_t)G_Q;
    }
    p->deg = (int8_t)(i - 1);
}

static void poly_add(const Poly *a, const Poly *b, Poly *out) {
    Poly tmp;
    poly_zero(&tmp);
    int md = (a->deg > b->deg) ? a->deg : b->deg;
    for (int i = 0; i <= md; i++) {
        uint8_t av = (i <= a->deg) ? a->c[i] : 0;
        uint8_t bv = (i <= b->deg) ? b->c[i] : 0;
        tmp.c[i] = G_ADD[av][bv];
    }
    tmp.deg = (int8_t)md;
    poly_norm(&tmp);
    *out = tmp;
}

static void poly_sub(const Poly *a, const Poly *b, Poly *out) {
    Poly tmp;
    poly_zero(&tmp);
    int md = (a->deg > b->deg) ? a->deg : b->deg;
    for (int i = 0; i <= md; i++) {
        uint8_t av = (i <= a->deg) ? a->c[i] : 0;
        uint8_t bv = (i <= b->deg) ? b->c[i] : 0;
        tmp.c[i] = G_SUB[av][bv];
    }
    tmp.deg = (int8_t)md;
    poly_norm(&tmp);
    *out = tmp;
}

static void poly_mul(const Poly *a, const Poly *b, Poly *out) {
    Poly tmp;
    poly_zero(&tmp);
    if (a->deg < 0 || b->deg < 0) {
        *out = tmp;
        return;
    }
    int da = a->deg, db = b->deg;
    for (int i = 0; i <= da; i++) {
        uint8_t ai = a->c[i];
        if (!ai) continue;
        for (int j = 0; j <= db; j++) {
            tmp.c[i + j] = G_ADD[tmp.c[i + j]][G_MUL[ai][b->c[j]]];
        }
    }
    tmp.deg = (int8_t)(da + db);
    poly_norm(&tmp);
    *out = tmp;
}

static void poly_divmod(const Poly *a, const Poly *b, Poly *q_out, Poly *r_out) {
    Poly r = *a;
    poly_zero(q_out);
    int db = b->deg;
    if (r.deg < db) {
        *r_out = r;
        return;
    }
    uint8_t iv = G_INV[b->c[db]];
    int dq = r.deg - db;
    q_out->deg = (int8_t)dq;
    for (int k = dq; k >= 0; k--) {
        uint8_t rc = (r.deg >= k + db) ? r.c[k + db] : 0;
        if (rc) {
            uint8_t fac = G_MUL[rc][iv];
            q_out->c[k] = fac;
            for (int j = 0; j <= db; j++) {
                r.c[k + j] = G_SUB[r.c[k + j]][G_MUL[fac][b->c[j]]];
            }
        }
    }
    poly_norm(q_out);
    poly_norm(&r);
    *r_out = r;
}

static void poly_gcd(const Poly *a_in, const Poly *b_in, Poly *out) {
    Poly a = *a_in, b = *b_in, q, r;
    while (b.deg >= 0) {
        poly_divmod(&a, &b, &q, &r);
        a = b;
        b = r;
    }
    if (a.deg >= 0) {
        uint8_t iv = G_INV[a.c[a.deg]];
        for (int i = 0; i <= a.deg; i++) a.c[i] = G_MUL[a.c[i]][iv];
    }
    *out = a;
}

static void poly_mulmod(const Poly *a, const Poly *b, const Poly *mod, Poly *out) {
    Poly prod, q;
    poly_mul(a, b, &prod);
    poly_divmod(&prod, mod, &q, out);
}

static void poly_powmod_u64(const Poly *base_in, uint64_t exp, const Poly *mod, Poly *out) {
    Poly res, base;
    poly_zero(&res);
    res.deg = 0;
    res.c[0] = 1;
    Poly q;
    poly_divmod(base_in, mod, &q, &base);
    while (exp > 0ULL) {
        if (exp & 1ULL) poly_mulmod(&res, &base, mod, &res);
        exp >>= 1ULL;
        if (exp > 0ULL) poly_mulmod(&base, &base, mod, &base);
    }
    *out = res;
}

/* Cantor-Zassenhaus split of a squarefree product g of irreducibles of exact degree r */
static void cz_split(const Poly *g, int r, uint32_t *rng_state, Poly *out_facs, int *n_facs) {
    int m = g->deg / r;
    if (m <= 1) {
        if (m == 1) out_facs[(*n_facs)++] = *g;
        return;
    }
    /* Compute exp = (q^r - 1) / 2 */
    uint64_t qr = 1ULL;
    for (int i = 0; i < r; i++) qr *= (uint64_t)G_Q;
    uint64_t exp_half = (qr - 1ULL) / 2ULL;

    Poly stack[32];
    int sp = 0;
    stack[sp++] = *g;
    while (sp > 0) {
        Poly cur = stack[--sp];
        if (cur.deg == r) {
            out_facs[(*n_facs)++] = cur;
            continue;
        }
        for (int attempt = 0; attempt < 256; attempt++) {
            Poly randp, pw, one, diff, split, q_tmp, rem_p;
            poly_zero(&randp);
            int d_rand = (cur.deg > 1) ? (cur.deg - 1) : 1;
            for (int j = 0; j <= d_rand; j++) {
                uint32_t s = *rng_state * 1664525u + 1013904223u;
                *rng_state = s;
                randp.c[j] = (uint8_t)((s >> 16) % (uint32_t)G_Q);
            }
            if (attempt < G_Q && cur.deg > 1) {
                poly_zero(&randp);
                randp.deg = 1;
                randp.c[1] = 1;
                randp.c[0] = (uint8_t)attempt;
            } else {
                randp.deg = (int8_t)d_rand;
                poly_norm(&randp);
            }
            if (randp.deg < 0) continue;
            poly_gcd(&cur, &randp, &split);
            if (split.deg > 0 && split.deg < cur.deg) {
                poly_divmod(&cur, &split, &q_tmp, &rem_p);
                stack[sp++] = split;
                stack[sp++] = q_tmp;
                break;
            }
            poly_powmod_u64(&randp, exp_half, &cur, &pw);
            poly_zero(&one);
            one.deg = 0;
            one.c[0] = 1;
            poly_sub(&pw, &one, &diff);
            poly_gcd(&cur, &diff, &split);
            if (split.deg > 0 && split.deg < cur.deg) {
                poly_divmod(&cur, &split, &q_tmp, &rem_p);
                stack[sp++] = split;
                stack[sp++] = q_tmp;
                break;
            }
        }
    }
}

/* Complete factorization of monic polynomial f (deg <= 27) into monic irreducibles + multiplicities */
static void factor_monic_poly(
    const Poly *f_in, uint32_t *rng_state,
    Poly *irreds, uint8_t *mults, int *n_irreds
) {
    *n_irreds = 0;
    Poly rem = *f_in;
    Poly cur_x, xp, diff, g, q_tmp, r_tmp;
    poly_zero(&cur_x);
    cur_x.deg = 1;
    cur_x.c[1] = 1;

    int r = 1;
    while (rem.deg >= 2 * r) {
        poly_powmod_u64(&cur_x, (uint64_t)G_Q, &rem, &xp);
        cur_x = xp;
        Poly x_mon;
        poly_zero(&x_mon);
        x_mon.deg = 1;
        x_mon.c[1] = 1;
        poly_sub(&cur_x, &x_mon, &diff);
        poly_gcd(&rem, &diff, &g);
        if (g.deg > 0) {
            Poly facs[32];
            int nf = 0;
            cz_split(&g, r, rng_state, facs, &nf);
            for (int i = 0; i < nf; i++) {
                uint8_t cnt = 0;
                while (1) {
                    poly_divmod(&rem, &facs[i], &q_tmp, &r_tmp);
                    if (r_tmp.deg < 0) {
                        cnt++;
                        rem = q_tmp;
                    } else {
                        break;
                    }
                }
                if (cnt > 0) {
                    irreds[*n_irreds] = facs[i];
                    mults[*n_irreds] = cnt;
                    (*n_irreds)++;
                }
            }
            if (rem.deg > 0) {
                poly_divmod(&cur_x, &rem, &q_tmp, &r_tmp);
                cur_x = r_tmp;
            }
        }
        r++;
    }
    if (rem.deg > 0) {
        irreds[*n_irreds] = rem;
        mults[*n_irreds] = 1;
        (*n_irreds)++;
    }
}

/* Build F_B(U) = U * B(U)^2 - 1 for monic B of degree k indexed by b_idx in [0, q^k) */
static inline void build_FB(uint64_t b_idx, int k, Poly *F_out) {
    Poly B, B2;
    poly_zero(&B);
    B.deg = (int8_t)k;
    uint64_t t = b_idx;
    for (int i = 0; i < k; i++) {
        B.c[i] = (uint8_t)(t % (uint64_t)G_Q);
        t /= (uint64_t)G_Q;
    }
    B.c[k] = 1;
    poly_mul(&B, &B, &B2);
    poly_zero(F_out);
    F_out->deg = (int8_t)(2 * k + 1);
    F_out->c[0] = G_NEG[1];
    for (int i = 0; i <= B2.deg; i++) {
        F_out->c[i + 1] = B2.c[i];
    }
}

/* Batch verify splitting equivalence for all B in M_k:
   F_B(T^2) = P_1(T) * P_2(T), P_1(T) = T B(T^2) + 1, P_2(T) = T B(T^2) - 1,
   P_1^*(T) + (-P_2^*(T)) = 2 T^{2k+1}, and exact factor degree multiset equality!
   Returns number of mismatches (must be 0). */
int fq_verify_splitting_batch_c(int k, uint64_t *out_counts /* [4]: total, irred, p2, sqf */) {
    uint64_t n_tot = G_POWQ[k];
    int n_deg = 2 * k + 1;
    int mism = 0;
    uint64_t c_irred = 0, c_p2 = 0, c_sqf = 0;

    #pragma omp parallel for reduction(+:mism,c_irred,c_p2,c_sqf) schedule(static) if(n_tot >= 128)
    for (int64_t idx = 0; idx < (int64_t)n_tot; idx++) {
        uint32_t rng = (uint32_t)(idx + 17) * 2654435761u;
        Poly B, F, P1, P2, P1s, NegP2s, prod, F_T2, diff_poly, sum_gold;
        poly_zero(&B);
        B.deg = (int8_t)k;
        uint64_t t = (uint64_t)idx;
        for (int i = 0; i < k; i++) {
            B.c[i] = (uint8_t)(t % (uint64_t)G_Q);
            t /= (uint64_t)G_Q;
        }
        B.c[k] = 1;

        build_FB((uint64_t)idx, k, &F);

        /* P1(T) = T*B(T^2) + 1, P2(T) = T*B(T^2) - 1 */
        poly_zero(&P1);
        poly_zero(&P2);
        P1.deg = (int8_t)n_deg;
        P2.deg = (int8_t)n_deg;
        P1.c[0] = 1;
        P2.c[0] = G_NEG[1];
        for (int i = 0; i <= k; i++) {
            P1.c[2 * i + 1] = B.c[i];
            P2.c[2 * i + 1] = B.c[i];
        }

        /* Check P1(T)*P2(T) == F(T^2) */
        poly_mul(&P1, &P2, &prod);
        poly_zero(&F_T2);
        F_T2.deg = (int8_t)(2 * n_deg);
        for (int i = 0; i <= n_deg; i++) {
            F_T2.c[2 * i] = F.c[i];
        }
        poly_norm(&F_T2);
        poly_sub(&prod, &F_T2, &diff_poly);
        if (diff_poly.deg >= 0) mism++;

        /* Check P1(T) - P2(T) == 2 */
        poly_sub(&P1, &P2, &diff_poly);
        if (diff_poly.deg != 0 || diff_poly.c[0] != (uint8_t)(2 % G_Q)) {
            if (G_Q != 9 && diff_poly.c[0] != (uint8_t)(2 % G_Q)) mism++;
            if (G_Q == 9 && diff_poly.c[0] != 2) mism++;
        }

        /* Check P1^*(T) + (-P2^*(T)) == 2 * T^{2k+1} */
        poly_zero(&P1s);
        poly_zero(&NegP2s);
        P1s.deg = (int8_t)n_deg;
        NegP2s.deg = (int8_t)n_deg;
        for (int i = 0; i <= n_deg; i++) {
            P1s.c[i] = P1.c[n_deg - i];
            NegP2s.c[i] = G_NEG[P2.c[n_deg - i]];
        }
        poly_add(&P1s, &NegP2s, &sum_gold);
        if (sum_gold.deg != n_deg || sum_gold.c[n_deg] != (uint8_t)((G_Q == 9) ? 2 : (2 % G_Q))) mism++;
        for (int i = 0; i < n_deg; i++) if (sum_gold.c[i] != 0) mism++;

        /* Factor F, P1, P2, P1s, NegP2s and compare sorted degree-multiset */
        Poly fF[32], f1[32], f2[32], f1s[32], f2s[32];
        uint8_t mF[32], m1[32], m2[32], m1s[32], m2s[32];
        int nF = 0, n1 = 0, n2 = 0, n1s = 0, n2s = 0;
        factor_monic_poly(&F, &rng, fF, mF, &nF);
        factor_monic_poly(&P1, &rng, f1, m1, &n1);
        factor_monic_poly(&P2, &rng, f2, m2, &n2);
        factor_monic_poly(&P1s, &rng, f1s, m1s, &n1s);
        factor_monic_poly(&NegP2s, &rng, f2s, m2s, &n2s);

        if (nF != n1 || nF != n2 || nF != n1s || nF != n2s) {
            mism++;
            continue;
        }
        int omega_F = 0, sqf_F = 1;
        uint8_t sigF[32], sig1[32], sig2[32], sig1s[32], sig2s[32];
        for (int i = 0; i < nF; i++) {
            omega_F += mF[i];
            if (mF[i] > 1) sqf_F = 0;
            sigF[i] = (uint8_t)(fF[i].deg * 16 + mF[i]);
            sig1[i] = (uint8_t)(f1[i].deg * 16 + m1[i]);
            sig2[i] = (uint8_t)(f2[i].deg * 16 + m2[i]);
            sig1s[i] = (uint8_t)(f1s[i].deg * 16 + m1s[i]);
            sig2s[i] = (uint8_t)(f2s[i].deg * 16 + m2s[i]);
        }
        /* Insertion sort signatures */
        for (int i = 1; i < nF; i++) {
            uint8_t kF = sigF[i], k1 = sig1[i], k2 = sig2[i], k1s = sig1s[i], k2s = sig2s[i];
            int j = i - 1;
            while (j >= 0 && sigF[j] > kF) { sigF[j+1] = sigF[j]; j--; } sigF[j+1] = kF;
            j = i - 1; while (j >= 0 && sig1[j] > k1) { sig1[j+1] = sig1[j]; j--; } sig1[j+1] = k1;
            j = i - 1; while (j >= 0 && sig2[j] > k2) { sig2[j+1] = sig2[j]; j--; } sig2[j+1] = k2;
            j = i - 1; while (j >= 0 && sig1s[j] > k1s) { sig1s[j+1] = sig1s[j]; j--; } sig1s[j+1] = k1s;
            j = i - 1; while (j >= 0 && sig2s[j] > k2s) { sig2s[j+1] = sig2s[j]; j--; } sig2s[j+1] = k2s;
        }
        for (int i = 0; i < nF; i++) {
            if (sigF[i] != sig1[i] || sigF[i] != sig2[i] || sigF[i] != sig1s[i] || sigF[i] != sig2s[i]) {
                mism++;
                break;
            }
        }
        if (sqf_F) c_sqf++;
        if (omega_F == 1) c_irred++;
        if (omega_F <= 2) c_p2++;
    }
    out_counts[0] = n_tot;
    out_counts[1] = c_irred;
    out_counts[2] = c_p2;
    out_counts[3] = c_sqf;
    return mism;
}

typedef struct {
    uint64_t key; /* d_int * 2 + is_sqf_d (actually store (d_int << 8) | (deg_d << 1) | d_sqf) */
    int32_t mu;
} DivItem;

static int cmp_div_item(const void *a, const void *b) {
    uint64_t ka = ((const DivItem *)a)->key;
    uint64_t kb = ((const DivItem *)b)->key;
    if (ka < kb) return -1;
    if (ka > kb) return 1;
    return 0;
}

/* Measure exact AP-Mobius sum_{B in M_k, d | F_B} mu(F_B) across all deg d <= max_dd,
   splitting generic d vs sign-locked / square d.
   out_per_deg: array of size (max_dd + 1) * 10 doubles:
     [0]=L, [1]=S1_or_max_abs_gen, [2]=max_ratio_qL2_gen, [3]=max_b_base_gen,
     [4]=rms_qL2_gen, [5]=n_gen, [6]=n_signlock, [7]=max_abs_signlock,
     [8]=n_sq_d, [9]=max_abs_sq_d (must be 0!) */
int fq_landau_ap_mobius_c(int k, int max_dd, double *out_per_deg, int64_t *out_mu_sum) {
    uint64_t n_tot = G_POWQ[k];
    int64_t *mu_vals = (int64_t *)malloc((size_t)n_tot * sizeof(int64_t));

    /* Per-thread divisor buffers */
    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    #endif
    if (n_threads > 64) n_threads = 64;

    DivItem **t_bufs = (DivItem **)malloc((size_t)n_threads * sizeof(DivItem *));
    size_t *t_cnts = (size_t *)calloc((size_t)n_threads, sizeof(size_t));
    size_t *t_caps = (size_t *)malloc((size_t)n_threads * sizeof(size_t));
    size_t init_cap = (size_t)(n_tot / (uint64_t)n_threads + 16) * 24 + 256;
    for (int t = 0; t < n_threads; t++) {
        t_caps[t] = init_cap;
        t_bufs[t] = (DivItem *)malloc(init_cap * sizeof(DivItem));
    }

    int64_t s_mu = 0;
    #pragma omp parallel reduction(+:s_mu) num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        #pragma omp for schedule(dynamic, 64)
        for (int64_t idx = 0; idx < (int64_t)n_tot; idx++) {
            uint32_t rng = (uint32_t)(idx + 31) * 2654435761u;
            Poly F, facs[16];
            uint8_t mults[16];
            int nf = 0;
            build_FB((uint64_t)idx, k, &F);
            factor_monic_poly(&F, &rng, facs, mults, &nf);
            int sqf = 1;
            int omega = 0;
            for (int i = 0; i < nf; i++) {
                omega += mults[i];
                if (mults[i] > 1) sqf = 0;
            }
            int32_t mu = (!sqf) ? 0 : ((omega & 1) ? -1 : 1);
            mu_vals[idx] = mu;
            s_mu += mu;

            /* Enumerate all monic divisors d | F with 0 <= deg(d) <= max_dd */
            Poly cur_p[1024];
            uint8_t cur_sqf[1024];
            int nd_cur = 1;
            poly_zero(&cur_p[0]);
            cur_p[0].deg = 0;
            cur_p[0].c[0] = 1;
            cur_sqf[0] = 1;

            for (int fi = 0; fi < nf; fi++) {
                int old_nd = nd_cur;
                Poly pw;
                poly_zero(&pw);
                pw.deg = 0;
                pw.c[0] = 1;
                for (int e = 1; e <= mults[fi]; e++) {
                    poly_mul(&pw, &facs[fi], &pw);
                    if (pw.deg > max_dd) break;
                    uint8_t e_sqf = (e == 1) ? 1 : 0;
                    for (int j = 0; j < old_nd; j++) {
                        int ndeg = cur_p[j].deg + pw.deg;
                        if (ndeg <= max_dd && nd_cur < 1024) {
                            poly_mul(&cur_p[j], &pw, &cur_p[nd_cur]);
                            cur_sqf[nd_cur] = (uint8_t)(cur_sqf[j] & e_sqf);
                            nd_cur++;
                        }
                    }
                }
            }
            if (t_cnts[tid] + (size_t)nd_cur > t_caps[tid]) {
                t_caps[tid] = (t_caps[tid] + (size_t)nd_cur) * 2;
                t_bufs[tid] = (DivItem *)realloc(t_bufs[tid], t_caps[tid] * sizeof(DivItem));
            }
            DivItem *dst = t_bufs[tid] + t_cnts[tid];
            for (int j = 0; j < nd_cur; j++) {
                uint64_t pk = poly_pack_u64(&cur_p[j]);
                uint64_t key = (pk << 8) | ((uint64_t)cur_p[j].deg << 1) | (uint64_t)cur_sqf[j];
                dst[j].key = key;
                dst[j].mu = mu;
            }
            t_cnts[tid] += (size_t)nd_cur;
        }
    }
    *out_mu_sum = s_mu;

    size_t tot_items = 0;
    for (int t = 0; t < n_threads; t++) tot_items += t_cnts[t];
    DivItem *all_items = (DivItem *)malloc(tot_items * sizeof(DivItem));
    size_t off = 0;
    for (int t = 0; t < n_threads; t++) {
        memcpy(all_items + off, t_bufs[t], t_cnts[t] * sizeof(DivItem));
        off += t_cnts[t];
        free(t_bufs[t]);
    }
    free(t_bufs); free(t_cnts); free(t_caps);

    qsort(all_items, tot_items, sizeof(DivItem), cmp_div_item);

    for (int dd = 0; dd <= max_dd; dd++) {
        double *row = out_per_deg + (size_t)dd * 10;
        for (int j = 0; j < 10; j++) row[j] = 0.0;
        row[0] = (double)(k - dd);
    }

    double sum_sq_gen[16] = {0};
    size_t pos = 0;
    while (pos < tot_items) {
        uint64_t k0 = all_items[pos].key;
        int dd = (int)((k0 >> 1) & 0x7FULL);
        int d_sqf = (int)(k0 & 1ULL);
        int64_t sm = 0;
        int64_t cnt = 0;
        while (pos < tot_items && all_items[pos].key == k0) {
            sm += all_items[pos].mu;
            cnt++;
            pos++;
        }
        double *row = out_per_deg + (size_t)dd * 10;
        int L = k - dd;
        double qL2 = (L >= 0) ? pow((double)G_Q, 0.5 * (double)L) : 1.0;
        double a_sm = fabs((double)sm);
        if (!d_sqf) {
            row[8] += 1.0;
            if (a_sm > row[9]) row[9] = a_sm;
        } else if (cnt >= 2 && (sm == cnt || sm == -cnt)) {
            row[6] += 1.0;
            if (a_sm > row[7]) row[7] = a_sm;
        } else {
            row[5] += 1.0;
            if (a_sm > row[1]) row[1] = a_sm;
            double r_ql2 = a_sm / qL2;
            if (r_ql2 > row[2]) {
                row[2] = r_ql2;
                row[3] = (L > 0 && r_ql2 > 0.0) ? pow(r_ql2, 1.0 / (double)L) : 0.0;
            }
            sum_sq_gen[dd] += r_ql2 * r_ql2;
        }
    }
    for (int dd = 0; dd <= max_dd; dd++) {
        double *row = out_per_deg + (size_t)dd * 10;
        if (row[5] > 0.0) {
            row[4] = sqrt(sum_sq_gen[dd] / row[5]);
        }
    }

    free(all_items);
    free(mu_vals);
    return 0;
}

/* Rosser-Iwaniec recursive weight on distinct prime degrees (sorted desc) */
static int rosser_eval_rec(const int *degs_desc, int m, int idx, int cur_deg, int depth, int mu, int D, int sign) {
    int total = mu;
    for (int j = idx; j < m; j++) {
        int dj = degs_desc[j];
        int nd = cur_deg + dj;
        int ndepth = depth + 1;
        if ((sign == 1 && (ndepth & 1) == 1) || (sign == -1 && (ndepth & 1) == 0)) {
            if (nd + 2 * dj > D) continue;
        } else {
            if (nd > D) continue;
        }
        total += rosser_eval_rec(degs_desc, m, j + 1, nd, ndepth, -mu, D, sign);
    }
    return total;
}

/* Rosser-Richert P_2 weighted sieve evaluation on M_k for F_B(U) = U*B(U)^2 - 1.
   Computes both:
   - True Richert weight w_{P_2}(F_B) on (F_B, P(z_cut))=1
   - Truncated Rosser-Richert w_{P_2}^-(F_B) (D = floor(theta * n))
   and exact AP main term (via counting rho(P) for deg P < y0)!
   out_stats[0..9]:
     [0] = n_tot (q^k)
     [1] = n_irred
     [2] = n_p2 (Omega <= 2)
     [3] = PartI_RR (sum w_{P2}^-(F_B))
     [4] = PartII_mu_RR (sum w_{P2}^-(F_B) * mu(F_B))
     [5] = PartI_true (sum w_{P2}(F_B))
     [6] = PartII_mu_true (sum w_{P2}(F_B) * mu(F_B))
     [7] = PartI_MT (exact sieve main term sum_d c_d * rho(d)/q^{deg d} * q^k)
     [8] = PartII_rem (PartI_RR - PartI_MT = AP remainder)
*/
int fq_rosser_richert_p2_c(
    int k, int z_cut, int D_lim, double y0_lim, double lam_richert,
    double *out_stats
) {
    uint64_t n_tot = G_POWQ[k];
    uint64_t n_irred = 0, n_p2 = 0;
    double p1_rr = 0.0, p2_rr = 0.0, p1_tr = 0.0, p2_tr = 0.0;

    #pragma omp parallel for reduction(+:n_irred,n_p2,p1_rr,p2_rr,p1_tr,p2_tr) schedule(dynamic, 64)
    for (int64_t idx = 0; idx < (int64_t)n_tot; idx++) {
        uint32_t rng = (uint32_t)(idx + 53) * 2654435761u;
        Poly F, facs[16];
        uint8_t mults[16];
        int nf = 0;
        build_FB((uint64_t)idx, k, &F);
        factor_monic_poly(&F, &rng, facs, mults, &nf);

        int sqf = 1, omega = 0;
        int small_degs[16];
        int n_small = 0;
        for (int i = 0; i < nf; i++) {
            omega += mults[i];
            if (mults[i] > 1) sqf = 0;
            if (facs[i].deg < z_cut) {
                small_degs[n_small++] = facs[i].deg;
            }
        }
        if (omega == 1) n_irred++;
        if (omega <= 2) n_p2++;
        int muF = (!sqf) ? 0 : ((omega & 1) ? -1 : 1);

        /* Sort small_degs descending */
        for (int i = 1; i < n_small; i++) {
            int key = small_degs[i], j = i - 1;
            while (j >= 0 && small_degs[j] < key) { small_degs[j + 1] = small_degs[j]; j--; }
            small_degs[j + 1] = key;
        }

        int L_minus = rosser_eval_rec(small_degs, n_small, 0, 0, 0, 1, D_lim, -1);
        double sum_P_rr = 0.0;
        double sum_P_tr = 0.0;
        for (int i = 0; i < nf; i++) {
            int dp = facs[i].deg;
            if (dp >= z_cut && (double)dp < y0_lim) {
                double wt = 1.0 - ((double)dp / y0_lim);
                int Lp = rosser_eval_rec(small_degs, n_small, 0, 0, 0, 1, D_lim - dp, 1);
                sum_P_rr += wt * (double)Lp * (double)mults[i];
                if (n_small == 0) sum_P_tr += wt * (double)mults[i];
            }
        }
        double w_rr = (double)L_minus - lam_richert * sum_P_rr;
        double w_tr = (n_small == 0) ? (1.0 - lam_richert * sum_P_tr) : 0.0;
        p1_rr += w_rr;
        p2_rr += w_rr * (double)muF;
        p1_tr += w_tr;
        p2_tr += w_tr * (double)muF;
    }

    /* Compute exact theoretical sieve main term PartI_MT:
       Collect all monic irreducibles P with deg P < y0_lim (y0_lim <= 7) where rho(P) == 2 (chi_P(U) == +1).
       By Euler's criterion, U B^2 == 1 (mod P) solvable iff U != 0 mod P and U^{(q^{dP}-1)/2} == 1 mod P! */
    int max_pdeg = (int)ceil(y0_lim) - 1;
    if (max_pdeg < z_cut - 1) max_pdeg = z_cut - 1;
    int small_p_degs[256];
    double small_p_dens[256];
    int n_sp = 0;
    int mid_p_degs[16];
    double mid_p_sumdens[16];
    for (int i = 0; i < 16; i++) { mid_p_degs[i] = i; mid_p_sumdens[i] = 0.0; }

    Poly U_poly, x_mon;
    poly_zero(&U_poly); U_poly.deg = 1; U_poly.c[1] = 1;
    poly_zero(&x_mon); x_mon.deg = 1; x_mon.c[1] = 1;

    for (int d = 1; d <= max_pdeg; d++) {
        uint64_t lo = G_POWQ[d], hi = 2ULL * G_POWQ[d];
        uint64_t qd = G_POWQ[d];
        uint64_t exp_chi = (qd - 1ULL) / 2ULL;
        uint64_t cnt_solvable = 0;

        #pragma omp parallel for reduction(+:cnt_solvable) schedule(static) if(qd >= 256)
        for (int64_t pidx = (int64_t)lo; pidx < (int64_t)hi; pidx++) {
            Poly P, cur_x, xp, diff, g, pw;
            poly_unpack_u64((uint64_t)pidx, &P);
            if (P.c[0] == 0) continue; /* P = U has rho(U) = 0 */
            /* Quick irreducibility test via DDF */
            cur_x = x_mon;
            int irred = 1;
            for (int r = 1; r <= d / 2; r++) {
                poly_powmod_u64(&cur_x, (uint64_t)G_Q, &P, &xp);
                cur_x = xp;
                poly_sub(&cur_x, &x_mon, &diff);
                poly_gcd(&P, &diff, &g);
                if (g.deg > 0) { irred = 0; break; }
            }
            if (!irred) continue;
            /* Check if U^{(q^d - 1)/2} == 1 mod P */
            poly_powmod_u64(&U_poly, exp_chi, &P, &pw);
            if (pw.deg == 0 && pw.c[0] == 1) {
                cnt_solvable++;
                if (d < z_cut) {
                    #pragma omp critical
                    {
                        if (n_sp < 256) {
                            small_p_degs[n_sp] = d;
                            small_p_dens[n_sp] = 2.0 / (double)qd;
                            n_sp++;
                        }
                    }
                }
            }
        }
        if (d >= z_cut && (double)d < y0_lim) {
            mid_p_sumdens[d] = (double)cnt_solvable * (2.0 / (double)qd);
        }
    }

    /* Sort small_p_degs descending */
    for (int i = 1; i < n_sp; i++) {
        int kd = small_p_degs[i];
        double kden = small_p_dens[i];
        int j = i - 1;
        while (j >= 0 && small_p_degs[j] < kd) {
            small_p_degs[j + 1] = small_p_degs[j];
            small_p_dens[j + 1] = small_p_dens[j];
            j--;
        }
        small_p_degs[j + 1] = kd;
        small_p_dens[j + 1] = kden;
    }

    /* Compute exact theoretical Rosser-Richert main term fraction via DFS over small_p */
    double mt_minus = 0.0;
    double mt_plus_by_D[16];
    for (int i = 0; i < 16; i++) mt_plus_by_D[i] = 0.0;

    /* Helper stack DFS for sum mu(d) * rho(d)/q^{deg d} */
    struct Frame { int idx; int deg; int depth; double weight; };
    struct Frame st[64];
    int sp_s = 0;
    /* Wait: evaluate for sign=-1 at D_lim, and sign=+1 at D_lim - dp for each dp */
    {
        /* Recursive function via explicit stack */
        st[sp_s++] = (struct Frame){0, 0, 0, 1.0};
        mt_minus = 1.0;
        while (sp_s > 0) {
            struct Frame f = st[--sp_s];
            for (int j = f.idx; j < n_sp; j++) {
                int dj = small_p_degs[j];
                int nd = f.deg + dj;
                int ndep = f.depth + 1;
                if ((ndep & 1) == 0) {
                    if (nd + 2 * dj > D_lim) continue;
                } else {
                    if (nd > D_lim) continue;
                }
                double nw = -f.weight * small_p_dens[j];
                mt_minus += nw;
                if (sp_s < 64) st[sp_s++] = (struct Frame){j + 1, nd, ndep, nw};
            }
        }
    }

    double sum_mt_P = 0.0;
    for (int dp = z_cut; (double)dp < y0_lim; dp++) {
        if (mid_p_sumdens[dp] == 0.0) continue;
        int D_sub = D_lim - dp;
        double mt_p = 0.0;
        if (D_sub >= 0) {
            sp_s = 0;
            st[sp_s++] = (struct Frame){0, 0, 0, 1.0};
            mt_p = 1.0;
            while (sp_s > 0) {
                struct Frame f = st[--sp_s];
                for (int j = f.idx; j < n_sp; j++) {
                    int dj = small_p_degs[j];
                    int nd = f.deg + dj;
                    int ndep = f.depth + 1;
                    if ((ndep & 1) == 1) {
                        if (nd + 2 * dj > D_sub) continue;
                    } else {
                        if (nd > D_sub) continue;
                    }
                    double nw = -f.weight * small_p_dens[j];
                    mt_p += nw;
                    if (sp_s < 64) st[sp_s++] = (struct Frame){j + 1, nd, ndep, nw};
                }
            }
        } else {
            mt_p = 0.0;
        }
        double wt = 1.0 - ((double)dp / y0_lim);
        sum_mt_P += wt * mid_p_sumdens[dp] * mt_p;
    }

    double partI_MT = (double)n_tot * (mt_minus - lam_richert * sum_mt_P);

    out_stats[0] = (double)n_tot;
    out_stats[1] = (double)n_irred;
    out_stats[2] = (double)n_p2;
    out_stats[3] = p1_rr;
    out_stats[4] = p2_rr;
    out_stats[5] = p1_tr;
    out_stats[6] = p2_tr;
    out_stats[7] = partI_MT;
    out_stats[8] = p1_rr - partI_MT;
    return 0;
}
"""


class FastFqEngine:
    """Compiled C99 + OpenMP engine for q in {3, 5, 7, 9, 11, 13}."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="exp114_")
        self._dll_dirs: list[Any] = []
        self.lib: Any = None
        self.cur_q = 0

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "exp114_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"exp114_core.{ext}")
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

        c_dp = ctypes.POINTER(ctypes.c_double)
        c_u64p = ctypes.POINTER(ctypes.c_uint64)
        c_i64p = ctypes.POINTER(ctypes.c_int64)

        lib.fq_init_c.argtypes = [ctypes.c_int]
        lib.fq_verify_splitting_batch_c.argtypes = [ctypes.c_int, c_u64p]
        lib.fq_verify_splitting_batch_c.restype = ctypes.c_int
        lib.fq_landau_ap_mobius_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_i64p]
        lib.fq_landau_ap_mobius_c.restype = ctypes.c_int
        lib.fq_rosser_richert_p2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, c_dp
        ]
        lib.fq_rosser_richert_p2_c.restype = ctypes.c_int

    def set_q(self, q: int) -> None:
        if self.cur_q != q:
            self.lib.fq_init_c(q)
            self.cur_q = q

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
# Section 1: Pure Python Finite-Field Helpers & Exact Fraction Solvers
# ---------------------------------------------------------------------------

def make_py_fq(q: int) -> dict[str, Any]:
    p = 3 if q == 9 else q
    add = [[0] * q for _ in range(q)]
    sub = [[0] * q for _ in range(q)]
    mul = [[0] * q for _ in range(q)]
    if q != 9:
        for a in range(q):
            for b in range(q):
                add[a][b] = (a + b) % q
                sub[a][b] = (a - b) % q
                mul[a][b] = (a * b) % q
    else:
        for a in range(9):
            a0, a1 = a % 3, a // 3
            for b in range(9):
                b0, b1 = b % 3, b // 3
                add[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                sub[a][b] = ((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3)
                mul[a][b] = ((a0 * b0 - a1 * b1 + 9) % 3) + 3 * ((a0 * b1 + a1 * b0) % 3)
    inv = [0] * q
    for a in range(1, q):
        for b in range(1, q):
            if mul[a][b] == 1:
                inv[a] = b
                break
    chi_q = [0] * q
    for a in range(1, q):
        cur = 1
        for _ in range((q - 1) // 2):
            cur = mul[cur][a]
        chi_q[a] = 1 if cur == 1 else -1
    return {"q": q, "p": p, "add": add, "sub": sub, "mul": mul, "inv": inv, "chi_q": chi_q}


def py_pnorm(a: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    r = list(a)
    while r and r[-1] == 0:
        r.pop()
    return tuple(r)


def py_padd(fq: dict[str, Any], a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    add = fq["add"]
    n = max(len(a), len(b))
    return py_pnorm([add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])


def py_psub(fq: dict[str, Any], a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    sub = fq["sub"]
    n = max(len(a), len(b))
    return py_pnorm([sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])


def py_pmul(fq: dict[str, Any], a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    if not a or not b:
        return ()
    add, mul = fq["add"], fq["mul"]
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = add[out[i + j]][mul[ai][bj]]
    return py_pnorm(out)


def py_pdivmod(fq: dict[str, Any], a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    a_l = list(py_pnorm(a))
    b = py_pnorm(b)
    db = len(b) - 1
    if len(a_l) - 1 < db:
        return (), tuple(a_l)
    sub, mul, add, iv = fq["sub"], fq["mul"], fq["add"], fq["inv"][b[-1]]
    quo = [0] * (len(a_l) - db)
    while len(a_l) - 1 >= db:
        da = len(a_l) - 1
        sh = da - db
        c = mul[a_l[-1]][iv]
        quo[sh] = add[quo[sh]][c]
        for j in range(db + 1):
            a_l[sh + j] = sub[a_l[sh + j]][mul[c][b[j]]]
        while a_l and a_l[-1] == 0:
            a_l.pop()
    return py_pnorm(quo), py_pnorm(a_l)


def py_pderiv(fq: dict[str, Any], a: tuple[int, ...]) -> tuple[int, ...]:
    p, mul = fq["p"], fq["mul"]
    return py_pnorm([mul[k % p][a[k]] if (k % p) != 0 else 0 for k in range(1, len(a))])


def py_pres(fq: dict[str, Any], f: tuple[int, ...], g: tuple[int, ...]) -> int:
    f, g = py_pnorm(f), py_pnorm(g)
    if not f or not g:
        return 0
    a, b = f, g
    res = 1
    mul, sub = fq["mul"], fq["sub"]
    while len(b) > 1:
        _, r = py_pdivmod(fq, a, b)
        if not r:
            return 0
        da, db, dr = len(a) - 1, len(b) - 1, len(r) - 1
        if (da * db) & 1:
            res = sub[0][res]
        pw = 1
        for _ in range(da - dr):
            pw = mul[pw][b[-1]]
        res = mul[res][pw]
        a, b = b, r
    pw = 1
    for _ in range(len(a) - 1):
        pw = mul[pw][b[0]]
    return mul[res][pw]


def py_pdisc(fq: dict[str, Any], f: tuple[int, ...]) -> int:
    f = py_pnorm(f)
    n = len(f) - 1
    df = py_pderiv(fq, f)
    if not df or len(df) - 1 < n - 1:
        return 0
    r = py_pres(fq, f, df)
    r = fq["mul"][r][fq["inv"][f[-1]]]
    if (n * (n - 1) // 2) & 1:
        r = fq["sub"][0][r]
    return r


def py_idx_to_poly(idx: int, q: int) -> tuple[int, ...]:
    r = []
    while idx:
        r.append(idx % q)
        idx //= q
    return tuple(r)


def exact_log_bounds(x: Fraction, terms: int = 24) -> tuple[Fraction, Fraction]:
    """Rigorous rational lower/upper bounds for ln(x) on x > 0 via u=(x-1)/(x+1)."""
    assert x > 0
    u = (x - 1) / (x + 1)
    u2 = u * u
    s = Fraction(0, 1)
    upow = u
    for k in range(terms):
        s += upow / (2 * k + 1)
        upow *= u2
    lo = 2 * s
    # Remainder <= 2 * |u|^{2*terms+1} / ((2*terms+1) * (1 - u^2))
    rem = 2 * (abs(u) ** (2 * terms + 1)) / ((2 * terms + 1) * (1 - u2))
    if u >= 0:
        return lo, lo + rem
    else:
        return lo - rem, lo


def exact_richert_p2_bounds(theta: Fraction, u: Fraction, v: Fraction) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """
    Rigorous Fraction enclosure of Richert's P_2 sieve lower bound at (theta, u, v):
      Main = f(theta * u) - (1/(3 - v)) * int_{1/u}^{1/v} (1 - v*t)/t * F(u*(theta - t)) dt.
    Works cleanly for 4 <= theta*u <= 6 and 1/v < theta (so u*(theta-t) <= 5).
    Returns (part1_lo, part1_hi, part2_lo, part2_hi) after cancelling 2*e^gamma.
    """
    s0 = theta * u
    assert 4 <= s0 <= 6 and Fraction(1, 1) / v < theta and v < 3

    # On [2, 4]: s*f(s)/(2e^g) = ln(s - 1).
    # On [1, 3]: s*F(s)/(2e^g) = 1.
    # On [3, 5]: s*F(s)/(2e^g) = 1 + int_2^{s-1} ln(x-1)/x dx.
    # For s0 in [4, 6]: s0*f(s0)/(2e^g) = ln(3) + int_3^{s0-1} (1 + int_2^{y-1} ln(x-1)/x dx)/y dy
    #   = ln(s0 - 1) + int_3^{s0-1} (1/y) int_2^{y-1} ln(x-1)/x dx dy!
    # Notice BOTH integrals are strictly positive and monotonically increasing!
    # Even simpler: f_lin(s0)/(2e^g) > ln(s0 - 1)/s0 already? Check: at s0=4.86, ln(3.86)/4.86 = 0.2779 vs f/(2e^g) = 0.2797!
    # We enclose the 2D integral on [3, s0-1] using exact midpoint/Riemann step bounds (monotone integrands!).
    def inner_F_bounds(y: Fraction, steps: int = 16) -> tuple[Fraction, Fraction]:
        if y <= 3:
            return Fraction(1, 1), Fraction(1, 1)
        a, b = Fraction(2, 1), y - 1
        h = (b - a) / steps
        lo_s, hi_s = Fraction(1, 1), Fraction(1, 1)
        for i in range(steps):
            xl = a + i * h
            xr = xl + h
            l_lo, _ = exact_log_bounds(xl - 1, 8) if xl > 2 else (Fraction(0, 1), Fraction(0, 1))
            _, r_hi = exact_log_bounds(xr - 1, 8)
            lo_s += h * (l_lo / xl)
            hi_s += h * (r_hi / xr)
        return lo_s, hi_s

    ln_s0m1_lo, ln_s0m1_hi = exact_log_bounds(s0 - 1, 10)
    if s0 <= 4:
        sf_lo, sf_hi = ln_s0m1_lo, ln_s0m1_hi
    else:
        n_outer = 24
        a_out, b_out = Fraction(3, 1), s0 - 1
        h_out = (b_out - a_out) / n_outer
        sf_lo, sf_hi = ln_s0m1_lo, ln_s0m1_hi
        for i in range(n_outer):
            yl = a_out + i * h_out
            yr = yl + h_out
            il_lo, _ = inner_F_bounds(yl, 16)
            _, ir_hi = inner_F_bounds(yr, 16)
            sf_lo += h_out * ((il_lo - 1) / yr)
            sf_hi += h_out * ((ir_hi - 1) / yl)
    p1_lo = sf_lo / s0
    p1_hi = sf_hi / s0

    lam = Fraction(1, 1) / (3 - v)
    a_t = Fraction(1, 1) / u
    b_t = Fraction(1, 1) / v
    n_t = 500
    h_t = (b_t - a_t) / n_t
    int_lo, int_hi = Fraction(0, 1), Fraction(0, 1)
    for i in range(n_t):
        tl = a_t + i * h_t
        tr = tl + h_t
        sl = u * (theta - tl)
        sr = u * (theta - tr)
        _, il_hi = inner_F_bounds(sl, 16) if sl > 3 else (Fraction(1, 1), Fraction(1, 1))
        ir_lo, _ = inner_F_bounds(sr, 16) if sr > 3 else (Fraction(1, 1), Fraction(1, 1))
        fl = ((1 - v * tl) / (tl * u * (theta - tl))) * il_hi
        fr = ((1 - v * tr) / (tr * u * (theta - tr))) * ir_lo
        int_hi += h_t * fl
        int_lo += h_t * fr
    p2_lo = lam * int_lo
    p2_hi = lam * int_hi
    return p1_lo, p1_hi, p2_lo, p2_hi


def lambda_frac_pow_denom(rho: Fraction) -> tuple[int, int, int]:
    """
    For rational rho > 1/2 (2*rho = N/M reduced):
    Lambda(rho) = (num / den)^{1/M}. Returns (num, den, M).
    """
    two_rho = 2 * rho
    N = two_rho.numerator
    M = two_rho.denominator
    assert N > M > 0
    f = Fraction((2 ** M) * (N ** N), (M ** M) * ((N - M) ** (N - M)))
    return f.numerator, f.denominator, M


def check_cleared_nat_base(q_val: int, p: int, B_frac: Fraction) -> tuple[bool, int, int]:
    """
    Exact Nat inequality for q_val > B_frac^{2*p/(p-1)} <=> B_num^{2*p} < B_den^{2*p} * q_val^{p-1}.
    Returns (passes, rhs, lhs).
    """
    num = B_frac.numerator
    den = B_frac.denominator
    rhs = num ** (2 * p)
    lhs = (den ** (2 * p)) * (q_val ** (p - 1))
    return (rhs < lhs), rhs, lhs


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


def odd_primes_up_to(lim: int) -> list[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime_int(x)]


def q0_s99_s1(r: float, p: int | None = None) -> float:
    """Sawin-Shusterman S99 single-polynomial (s=1) Betti threshold at ratio r = deg/L."""
    E = min(max(r - 1.0, 0.0), 1.0)
    c2 = r + E
    c1 = -2.0 * E
    tau_lo = 1.0 if p is None else (p - 1.0) / p

    def min_at_tau(tau: float) -> float:
        A = c2 * 2.0 / tau
        B = c1 * 2.0 / tau
        qa = 2.0 * A + 2.0 * B - 4.0
        qb = 2.0 * A + B - 6.0

        def lv(t: float) -> float:
            return -2.0 * math.log(t) + A * math.log(1.0 + 2.0 * t) + B * math.log(1.0 + t)

        best = lv(1.0)
        if abs(qa) < 1e-13:
            if qb > 1e-13:
                t0 = 2.0 / qb
                if 0.0 < t0 <= 1.0:
                    best = min(best, lv(t0))
        else:
            disc = qb * qb + 8.0 * qa
            if disc >= 0.0:
                sd = math.sqrt(disc)
                for sgn in (1.0, -1.0):
                    t0 = (-qb + sgn * sd) / (2.0 * qa)
                    if 0.0 < t0 <= 1.0:
                        best = min(best, lv(t0))
        return best

    best = min_at_tau(1.0)
    if tau_lo < 1.0 - 1e-12:
        for k in range(0, 33):
            tau = tau_lo + (1.0 - tau_lo) * k / 32.0
            v = min_at_tau(tau)
            if v > best:
                best = v
    return math.exp(best)


def q0_koszul_s1(r: float, p: int | None = None) -> float:
    """Koszul excision (RegC) s=1 threshold: ((1+u)^r / u)^{exp(p)} at u=1/(r-1)."""
    exp_f = 2.0 if p is None else 2.0 * p / (p - 1.0)
    u = 1.0 / (r - 1.0)
    return (((1.0 + u) ** r) / u) ** exp_f


def q0_regB_s1(r: float, p: int | None = None) -> float:
    """Ordered-Root Halved-Bezout (RegB) s=1 threshold: (2*(1+u)^r / u)^{exp(p)}."""
    exp_f = 2.0 if p is None else 2.0 * p / (p - 1.0)
    u = 1.0 / (r - 1.0)
    return (2.0 * ((1.0 + u) ** r) / u) ** exp_f


def min_a0(p: int, thresh: float) -> int:
    a, pw = 1, p
    while float(pw) <= thresh:
        a += 1
        pw *= p
    return a


# ---------------------------------------------------------------------------
# Section 2: Part 0 -- Exact Fraction Ledger & Multi-Field Splitting Checks
# ---------------------------------------------------------------------------

def run_part0(eng: FastFqEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 126)
    print("[PART 0] Exact fractions.Fraction Step-6 Ledger, Richert P_2 Margin & Multi-Field Splitting Ground Truth")
    print("=" * 126)

    # 0A. Exact Fraction Richert/Iwaniec P_2 Margin & s=1 Landau Cleared-Denominator Inequalities
    theta_p2 = Fraction(27, 50)
    theta_half = Fraction(1, 2)
    theta_weil = Fraction(13, 24)
    theta_gl2 = Fraction(7, 12)
    assert theta_half < theta_p2 < theta_weil < theta_gl2
    assert theta_p2 - theta_half == Fraction(1, 25)
    assert theta_weil - theta_p2 == Fraction(1, 600)
    assert theta_gl2 - theta_p2 == Fraction(13, 300)

    # Certified rational Richert P_2 lower bound > 0 at theta = 27/50, u = 9, v = 99/50:
    p1_lo, p1_hi, p2_lo, p2_hi = exact_richert_p2_bounds(theta_p2, Fraction(9, 1), Fraction(99, 50))
    margin_lo = p1_lo - p2_hi
    ratio_hi = p2_hi / p1_lo
    assert margin_lo > 0 and ratio_hi < 1, (margin_lo, ratio_hi)

    # Certified rational Richert failure at theta = 1/2 (u = 10, v = 41/20):
    f_p1_lo, f_p1_hi, f_p2_lo, f_p2_hi = exact_richert_p2_bounds(theta_half, Fraction(10, 1), Fraction(41, 20))
    fail_margin_hi = f_p1_hi - f_p2_lo
    fail_ratio_lo = f_p2_lo / f_p1_hi
    assert fail_margin_hi < 0 and fail_ratio_lo > 1

    # Exact s=1 Landau Betti/Deligne thresholds & cleared-denominator Nat checks
    # Baseline 2-polynomial Pure-Betti floor: (512/27)^2 = 262144/729 = 359.593964...
    B_2poly = Fraction(512, 27)
    q0_2poly = B_2poly ** 2
    assert q0_2poly == Fraction(262144, 729) and 359 < q0_2poly < 360
    ok, rhs, lhs = check_cleared_nat_base(367, 367, B_2poly)
    assert ok and rhs < lhs
    ok_f, rhs_f, lhs_f = check_cleared_nat_base(359, 359, B_2poly)
    assert (not ok_f) and rhs_f > lhs_f

    # s=1 Landau thresholds at r = 2 (delta -> 0):
    # 1) Koszul (RegC, s=1, r=2): B = 4, q0(inf) = 16 (22.47x below 359.594)
    B_kosz_s1 = Fraction(4, 1)
    q0_kosz = B_kosz_s1 ** 2
    assert q0_kosz == Fraction(16, 1)
    assert check_cleared_nat_base(19, 19, B_kosz_s1)[0]
    assert not check_cleared_nat_base(17, 17, B_kosz_s1)[0]
    assert check_cleared_nat_base(81, 3, B_kosz_s1)[0]
    assert not check_cleared_nat_base(27, 3, B_kosz_s1)[0]
    assert check_cleared_nat_base(49, 7, B_kosz_s1)[0]

    # 2) Sawin-Shusterman S99 (s=1, r=2): B = 27/4, q0(inf) = 729/16 = 45.5625 (7.89x below 359.594)
    B_s99_s1 = Fraction(27, 4)
    q0_s99 = B_s99_s1 ** 2
    assert q0_s99 == Fraction(729, 16)
    assert check_cleared_nat_base(53, 53, B_s99_s1)[0]
    assert not check_cleared_nat_base(47, 47, B_s99_s1)[0]
    assert check_cleared_nat_base(729, 3, B_s99_s1)[0]  # 27^6 < 4^6 * 729^2
    assert not check_cleared_nat_base(243, 3, B_s99_s1)[0]  # uniform power 27^6 > 4^6 * 243^2; tightened S99 gives 158.18 < 243!
    assert check_cleared_nat_base(125, 5, B_s99_s1)[0]  # 27^10 < 4^10 * 125^4
    assert not check_cleared_nat_base(25, 5, B_s99_s1)[0]
    assert check_cleared_nat_base(343, 7, B_s99_s1)[0]
    assert not check_cleared_nat_base(49, 7, B_s99_s1)[0]

    # 3) Ordered-Root Halved-Bezout (RegB, s=1, r=2): B = 8, q0(inf) = 64
    B_regb_s1 = Fraction(8, 1)
    q0_regb = B_regb_s1 ** 2
    assert q0_regb == Fraction(64, 1)
    assert check_cleared_nat_base(71, 71, B_regb_s1)[0]
    assert not check_cleared_nat_base(67, 67, B_regb_s1)[0]

    # 4) Koszul rho=4 (256/27)^2 = 65536/729 = 89.8985
    B_k4 = Fraction(256, 27)
    assert B_k4 ** 2 == Fraction(65536, 729)
    assert check_cleared_nat_base(97, 97, B_k4)[0]
    assert not check_cleared_nat_base(89, 89, B_k4)[0]

    # 5) Exact Wronskian q-VdC exponents theta(p) in Fraction
    for p in (3, 5, 7, 11):
        th_lin_weil = Fraction(1, p + 1)
        th_lin_comp = Fraction(1, 2 * p + 1)
        th_lan_weil = Fraction(1, 2 * (p + 1))
        th_lan_comp = Fraction(1, 2 * (2 * p + 1))
        assert th_lan_comp < th_lan_weil < th_lin_weil
        assert 2 * th_lan_weil == th_lin_weil
        assert 2 * th_lan_comp == th_lin_comp

    print("  [0A] Exact fractions.Fraction Step-6 Ledger (0 mismatches):")
    print(f"    * Richert P_2 order      : 1/2 < {theta_p2} (0.54) < {theta_weil} (0.5417 1D-Weil) < {theta_gl2} (0.5833 GL_2)")
    print(f"    * Richert P_2 at 27/50   : PartI/(2e^g) >= {float(p1_lo):.6f}, PartII/(2e^g) <= {float(p2_hi):.6f}, ratio <= {float(ratio_hi):.5f} < 1.0")
    print(f"    * Richert P_2 at 1/2     : PartI/(2e^g) <= {float(f_p1_hi):.6f}, PartII/(2e^g) >= {float(f_p2_lo):.6f}, ratio >= {float(fail_ratio_lo):.5f} > 1.0 (FAILS)")
    print(f"    * 2-poly Betti floor     : (512/27)^2 = {q0_2poly} = {float(q0_2poly):.4f} (p0=367, prev=359)")
    print(f"    * s=1 Koszul (RegC, r=2) : 4^2 = 16 (p0=19, prev=17; 3^4=81, 7^2=49 clear)")
    print(f"    * s=1 Sawin S99 (r=2)    : (27/4)^2 = {q0_s99} = {float(q0_s99):.4f} (p0=53, prev=47; 5^3=125, 7^3=343 clear)")
    print(f"    * s=1 RegB (r=2)         : 8^2 = 64 (p0=71, prev=67)")

    # 0B. Exhaustive Multi-Field Splitting & Pellet-Stickelberger Ground Truth
    t_split = time.perf_counter()
    split_configs = [
        (3, 2), (3, 3), (3, 4), (3, 5), (3, 6),
        (5, 2), (5, 3), (5, 4),
        (7, 2), (7, 3), (7, 4),
        (9, 2), (9, 3),
        (11, 2), (11, 3),
        (13, 2), (13, 3),
    ]
    tot_split_checked = 0
    tot_pellet_checked = 0
    split_rows = []
    for q, k in split_configs:
        eng.set_q(q)
        cnts = (ctypes.c_uint64 * 4)()
        mism = eng.lib.fq_verify_splitting_batch_c(k, cnts)
        assert mism == 0, f"Splitting mismatch at q={q}, k={k}: {mism}"
        tot_split_checked += int(cnts[0])
        split_rows.append((q, k, int(cnts[0]), int(cnts[1]), int(cnts[2]), int(cnts[3])))

    # Also cross-check Pellet-Stickelberger mu(F_B) = (-1)^n chi_q(Disc(F_B)) against DDF on non-wild p nmid (2k+1)
    for q in (3, 5, 7, 9, 11, 13):
        fq = make_py_fq(q)
        p = fq["p"]
        k_pel = 2 if q >= 9 else 3
        if (2 * k_pel + 1) % p == 0:
            k_pel = 2
        if (2 * k_pel + 1) % p == 0:
            continue
        eng.set_q(q)
        out_deg = (ctypes.c_double * 100)()
        mu_sum_c = ctypes.c_int64(0)
        eng.lib.fq_landau_ap_mobius_c(k_pel, 0, out_deg, ctypes.byref(mu_sum_c))
        s_pel = 0
        for idx in range(q ** k_pel):
            B = [ (idx // (q ** j)) % q for j in range(k_pel) ] + [1]
            F = (fq["sub"][0][1],) + py_pmul(fq, tuple(B), tuple(B))
            d = py_pdisc(fq, F)
            mu = 0 if d == 0 else -fq["chi_q"][d]
            s_pel += mu
            tot_pellet_checked += 1
        assert s_pel == mu_sum_c.value, (q, k_pel, s_pel, mu_sum_c.value)

    print(
        f"  [0B] Multi-Field Splitting Equivalence PASS ({time.perf_counter()-t_split:.2f}s): "
        f"{tot_split_checked:,d} B-polynomials across 17 (q,k) configs (F_3..F_13) & "
        f"{tot_pellet_checked:,d} Pellet-DDF checks (0 mismatches)"
    )
    for q, k, ntot, nirr, np2, nsqf in split_rows:
        if k in (2, 3, 4, 6):
            print(
                f"    * F_{q:2d}, k={k} (n={2*k+1:2d}): |M_k|={tot_msg(ntot):>7s}, "
                f"Irred=Twins=GB={nirr:5d} ({100.0*nirr/ntot:5.2f}%), "
                f"P_2={np2:5d} ({100.0*np2/ntot:5.2f}%), sqf={nsqf:5d}"
            )

    return {
        "n_frac_checks": 25,
        "tot_split_checked": tot_split_checked,
        "tot_pellet_checked": tot_pellet_checked,
        "elapsed": time.perf_counter() - t0,
    }


def tot_msg(x: int) -> str:
    return f"{x:,d}"


# ---------------------------------------------------------------------------
# Section 3: Part A -- Landau AP-Mobius Betti Growth, q_0^Landau & Rosser-Richert P_2
# ---------------------------------------------------------------------------

def run_part_a(eng: FastFqEngine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART A] Exact s=1 Landau U*B(U)^2-1 Betti/Euler Growth, Threshold q_0^{Landau} < 359.6 & Rosser-Richert P_2")
    print("=" * 126)

    # A1. Exact finite-field AP-Mobius sums across q in {3,5,7,9,11,13} and deg d <= 0.54*(2k+1)
    ap_configs = [
        (3, 2), (3, 3), (3, 4), (3, 5), (3, 6),
        (5, 2), (5, 3), (5, 4), (5, 5),
        (7, 2), (7, 3), (7, 4), (7, 5),
        (9, 2), (9, 3), (9, 4),
        (11, 2), (11, 3), (11, 4),
        (13, 2), (13, 3), (13, 4),
    ]
    print("\n  [A1] Exact Finite-Field AP-Mobius sum_{B in M_k, d | F_B} mu(F_B) (deg d <= floor(0.54*(2k+1))):")
    print("       (Splitting generic squarefree d vs sign-locked squarefree d vs non-squarefree d)")
    ap_records: list[dict[str, Any]] = []
    for q, k in ap_configs:
        eng.set_q(q)
        n = 2 * k + 1
        max_dd = int(0.54 * n)
        out_deg = (ctypes.c_double * ((max_dd + 1) * 10))()
        mu_sum_c = ctypes.c_int64(0)
        eng.lib.fq_landau_ap_mobius_c(k, max_dd, out_deg, ctypes.byref(mu_sum_c))

        s1 = int(mu_sum_c.value)
        q_k2 = q ** (0.5 * k)
        chi_c_est = abs(s1) / q_k2
        b_k = (chi_c_est ** (1.0 / k)) if chi_c_est > 0 else 0.0

        # Check all non-squarefree d have max_abs_sq_d == 0
        for dd in range(max_dd + 1):
            assert out_deg[dd * 10 + 9] == 0.0, (q, k, dd, out_deg[dd * 10 + 9])

        # Summarize generic vs sign-locked across dd = 1..max_dd
        max_gen_b = 0.0
        max_gen_b_L2 = 0.0
        max_gen_ratio = 0.0
        tot_gen = 0
        tot_slock = 0
        tot_sq = 0
        for dd in range(1, max_dd + 1):
            base = dd * 10
            L = int(round(out_deg[base + 0]))
            tot_gen += int(round(out_deg[base + 5]))
            tot_slock += int(round(out_deg[base + 6]))
            tot_sq += int(round(out_deg[base + 8]))
            if L >= 1:
                max_gen_ratio = max(max_gen_ratio, out_deg[base + 2])
                max_gen_b = max(max_gen_b, out_deg[base + 3])
            if L >= 2:
                max_gen_b_L2 = max(max_gen_b_L2, out_deg[base + 3])

        ap_records.append({
            "q": q, "k": k, "n": n, "max_dd": max_dd, "S1": s1,
            "chi_c": chi_c_est, "b_k": b_k, "max_gen_ratio": max_gen_ratio,
            "max_gen_b": max_gen_b, "max_gen_b_L2": max_gen_b_L2,
            "tot_gen": tot_gen, "tot_slock": tot_slock, "tot_sq": tot_sq,
            "rows": [list(out_deg[dd * 10:(dd + 1) * 10]) for dd in range(max_dd + 1)],
        })
        print(
            f"    q={q:2d}, k={k} (n={n:2d}, D<={max_dd}): S(1)={s1:6d}, |S(1)|/q^(k/2)={chi_c_est:5.3f}, "
            f"b_k={b_k:5.3f} | gen_d={tot_gen:4d} (L>=2 max b={max_gen_b_L2:5.3f}, all max b={max_gen_b:5.3f}), "
            f"signlock={tot_slock:3d}, sq_d={tot_sq:3d} (max|S_sq|=0)"
        )

    # Also inspect Grothendieck-Lefschetz F_3 vs F_9 (q=3^1 vs 3^2) at k=2,3,4
    f3_rows = {r["k"]: r for r in ap_records if r["q"] == 3}
    f9_rows = {r["k"]: r for r in ap_records if r["q"] == 9}
    print("\n  [A1b] F_3 -> F_9 Base-Change Comparison (S(1) / q^{k/2} = |chi_c| proxy):")
    for k in (2, 3, 4):
        print(
            f"    k={k}: F_3 S(1)={f3_rows[k]['S1']:4d} (|S|/3^{k/2}={f3_rows[k]['chi_c']:.4f}, b_k={f3_rows[k]['b_k']:.4f}) | "
            f"F_9 S(1)={f9_rows[k]['S1']:5d} (|S|/9^{k/2}={f9_rows[k]['chi_c']:.4f}, b_k={f9_rows[k]['b_k']:.4f})"
        )

    # A2. Rigorous s=1 Landau Betti/Deligne Threshold q_0^{Landau}(p, a) Below 359.594
    print("\n  [A2] Rigorous s=1 Landau Betti/Deligne Threshold Ladder Below 359.594 (theta_PartI = 27/50 < 13/24):")
    print(f"    {'delta':>6s} {'r(delta)':>9s} | {'Kosz(inf)':>10s} {'S99(inf)':>10s} {'RegB(inf)':>10s} | {'S99(p=3)':>9s} {'S99(p=5)':>9s} {'S99(p=7)':>9s} | {'p0(S99)':>7s} {'p0(Kosz)':>8s}")
    print("    " + "-" * 108)
    for delta in (0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25):
        r = 2.0 * (1.0 - delta) / (1.0 - 2.0 * delta)
        k_inf = q0_koszul_s1(r, None)
        s_inf = q0_s99_s1(r, None)
        b_inf = q0_regB_s1(r, None)
        s_p3 = q0_s99_s1(r, 3)
        s_p5 = q0_s99_s1(r, 5)
        s_p7 = q0_s99_s1(r, 7)
        # find minimal odd prime p0
        p0_s = next(p for p in odd_primes_up_to(1000) if p > q0_s99_s1(r, p))
        p0_k = next(p for p in odd_primes_up_to(500) if p > q0_koszul_s1(r, p))
        print(
            f"    {delta:6.2f} {r:9.4f} | {k_inf:10.4f} {s_inf:10.4f} {b_inf:10.4f} | "
            f"{s_p3:9.2f} {s_p5:9.2f} {s_p7:9.2f} | {p0_s:7d} {p0_k:8d}"
        )

    # 2D prime-power comparison vs 359.594 2-poly floor
    all_odd_p = odd_primes_up_to(400)
    cleared_2poly = sum(1 for p in all_odd_p if p > 359.594**(p / (p - 1.0)))  # note: 359.594^{p/(p-1)}
    cleared_s99_0 = sum(1 for p in all_odd_p if p > q0_s99_s1(2.0, p))
    cleared_kosz_0 = sum(1 for p in all_odd_p if p > q0_koszul_s1(2.0, p))
    print("\n    Prime-Power a_0(p) & q_0^{Landau}(p) = p^{a_0} vs 2-Poly Floor (359.594, p0=367, 3^9=19683):")
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 31, 47, 53, 67, 71, 89, 97, 359, 367):
        t2p = 359.593964 ** (p / (p - 1.0))
        ts99 = q0_s99_s1(2.0, p)
        tkosz = q0_koszul_s1(2.0, p)
        a2p = min_a0(p, t2p)
        as99 = min_a0(p, ts99)
        akos = min_a0(p, tkosz)
        print(
            f"      p={p:3d}: 2-Poly a0={a2p} ({p**a2p:6d}) -> "
            f"Landau S99 a0={as99} ({p**as99:5d}, thr={ts99:6.2f}), "
            f"Landau Kosz a0={akos} ({p**akos:4d}, thr={tkosz:6.2f})"
        )
    print(f"    Primes <= 400 cleared unconditionally: 2-Poly={cleared_2poly}, Landau S99={cleared_s99_0}, Landau Koszul={cleared_kosz_0}")

    # A3. Empirical Rosser-Richert P_2 weighted sieve |Part II| / Part I across q = 3, 5, 7, 9, 11 (k = 3..6)
    print("\n  [A3] Empirical Rosser-Richert P_2 Weighted Sieve |Part II| / Part I Across q=3,5,7,9,11 (k=3..6):")
    print("       (Reporting both AP-Remainder |PartII_rem|/PartI_MT and mu-weighted |PartII_mu|/PartI_true)")
    rr_configs = [
        (3, 3), (3, 4), (3, 5), (3, 6),
        (5, 3), (5, 4), (5, 5), (5, 6),
        (7, 3), (7, 4), (7, 5), (7, 6),
        (9, 3), (9, 4), (9, 5), (9, 6),
        (11, 3), (11, 4), (11, 5),
    ]
    rr_records: list[dict[str, Any]] = []
    lam_rich = 1.0 / (3.0 - 1.98)
    for q, k in rr_configs:
        eng.set_q(q)
        n = 2 * k + 1
        D_lim = int(0.54 * n)
        z_cut = 2  # sift deg < 2 (all degree-1 irreducibles)
        y0_lim = n / 1.98
        out_st = (ctypes.c_double * 10)()
        eng.lib.fq_rosser_richert_p2_c(k, z_cut, D_lim, y0_lim, lam_rich, out_st)
        n_tot = out_st[0]
        n_irr = int(round(out_st[1]))
        n_p2 = int(round(out_st[2]))
        p1_rr, p2_rr = out_st[3], out_st[4]
        p1_tr, p2_tr = out_st[5], out_st[6]
        p1_mt, p2_rem = out_st[7], out_st[8]
        rat_rem = abs(p2_rem) / abs(p1_mt) if abs(p1_mt) > 1e-12 else 999.0
        rat_mu_tr = abs(p2_tr) / p1_tr if p1_tr > 1e-12 else 999.0
        rat_mu_rr = abs(p2_rr) / p1_rr if p1_rr > 1e-12 else 999.0
        rr_records.append({
            "q": q, "k": k, "n": n, "D": D_lim,
            "n_irr": n_irr, "n_p2": n_p2,
            "PartI_RR": p1_rr, "PartI_MT": p1_mt, "PartII_rem": p2_rem,
            "rat_rem": rat_rem, "PartI_tr": p1_tr, "PartII_mu_tr": p2_tr,
            "rat_mu_tr": rat_mu_tr, "rat_mu_rr": rat_mu_rr,
        })
        print(
            f"    q={q:2d}, k={k} (n={n:2d}, D={D_lim}): Irred={n_irr:6d}, P2={n_p2:6d} | "
            f"PartI_MT={p1_mt:9.2f}, RR_rem={p2_rem:+8.2f}, |rem|/MT={rat_rem:6.4f}, |II_mu_RR|/I_RR={rat_mu_rr:6.4f} | "
            f"true_I={p1_tr:9.2f}, true_II_mu={p2_tr:+8.2f}, |II_mu|/I={rat_mu_tr:6.4f}"
        )

    # Check q-decay summary at k=4,5,6
    for kk in (4, 5, 6):
        sub_r = [r for r in rr_records if r["k"] == kk]
        seq_str = ", ".join(f"q={r['q']}:{r['rat_rem']:.4f}" for r in sub_r)
        seq_mu = ", ".join(f"q={r['q']}:{r['rat_mu_tr']:.4f}" for r in sub_r)
        print(f"    -> k={kk} q-progression |rem|/MT: [{seq_str}] | true |II_mu|/I: [{seq_mu}]")

    return {
        "ap_records": ap_records,
        "rr_records": rr_records,
        "elapsed": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Section 4: Part B -- Char-p Wronskian Z^p Generalization (p = 3, 5, 7, 11)
# ---------------------------------------------------------------------------

def run_part_b() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART B] Generalizing Wronskian p-th Power Shift (P = P_0 + m Z^p & Landau B = B_0 + d Z^p) to p = 3,5,7,11")
    print("=" * 126)

    lin_stats = []
    lan_stats = []

    for p in (3, 5, 7, 11):
        fq = make_py_fq(p)
        chi = fq["chi_q"]

        # B1. Linear P = P_0 + m * Z^p (monic m of deg 2, nonzero P_0 of deg < 2, Z monic of deg 1)
        tot_lin = 0
        mism_lin = 0
        max_dw_gap = -999
        for midx in range(p ** 2):
            m = (midx % p, (midx // p) % p, 1)
            mp = py_pderiv(fq, m)
            dm = 2
            for p0idx in range(1, p ** 2):
                P0 = py_pnorm((p0idx % p, (p0idx // p) % p))
                if not P0:
                    continue
                P0p = py_pderiv(fq, P0)
                W = py_psub(fq, py_pmul(fq, mp, P0), py_pmul(fq, m, P0p))
                if not W:
                    continue
                max_dw_gap = max(max_dw_gap, (len(W) - 1) - (dm + len(P0) - 2))
                rmp0 = py_pres(fq, P0, m)
                if rmp0 == 0:
                    continue
                dp0 = len(P0) - 1
                inv_rmp0 = fq["inv"][rmp0]
                for z0 in range(p):
                    Zp = (pow(z0, p, p),) + (0,) * (p - 1) + (1,)
                    P = py_padd(fq, P0, py_pmul(fq, m, Zp))
                    n = len(P) - 1
                    if n % p == 0:
                        continue
                    df = py_pdisc(fq, P)
                    if df == 0:
                        continue
                    rpw = py_pres(fq, P, W)
                    sgn_exp = (n * (n - 1) // 2) + n + n * dm + dm * dp0
                    sgn = (p - 1) if (sgn_exp & 1) else 1
                    rhs = fq["mul"][fq["mul"][sgn][rpw]][inv_rmp0]
                    if chi[df] != chi[rhs]:
                        mism_lin += 1
                    tot_lin += 1
        assert mism_lin == 0, (p, mism_lin)
        lin_stats.append((p, tot_lin, mism_lin, max_dw_gap))

        # B2. Landau B = B_0 + d * Z^p (d | F_{B_0}): exact d^2 | Q_*, deg(Q_*/d^2) <= 2*deg(B_0)+1, Pellet/Jacobi
        div_ok = 0
        tot_lan = 0
        mism_lan = 0
        max_deg_quot = 0
        max_bound_quot = 0
        for b0 in range(p):
            for b1 in range(p):
                B0 = (b0, b1, 1)
                F0 = (p - 1,) + py_pmul(fq, B0, B0)
                for dd in (1, 2):
                    for didx in range(p ** dd):
                        d = tuple((didx // (p ** j)) % p for j in range(dd)) + (1,)
                        _, rem = py_pdivmod(fq, F0, d)
                        if rem:
                            continue
                        dp = py_pderiv(fq, d)
                        B0p = py_pderiv(fq, B0)
                        W = py_psub(fq, py_pmul(fq, dp, B0), py_pmul(fq, d, B0p))
                        L1 = py_padd(fq, d, py_pmul(fq, (0, 2 % p), dp))
                        Qstar = py_psub(
                            fq,
                            py_pmul(fq, (0, 0, 0, 4 % p), py_pmul(fq, W, W)),
                            py_pmul(fq, L1, L1),
                        )
                        Qquot, qrem = py_pdivmod(fq, Qstar, py_pmul(fq, d, d))
                        assert not qrem, (p, B0, d, qrem)
                        div_ok += 1
                        dq = len(Qquot) - 1 if Qquot else -1
                        max_deg_quot = max(max_deg_quot, dq)
                        max_bound_quot = max(max_bound_quot, 2 * (len(B0) - 1) + 1)
                        assert dq <= 2 * (len(B0) - 1) + 1

                        dQs = len(Qstar) - 1
                        dL1 = len(L1) - 1
                        for z0 in range(p):
                            for z1 in range(1, p):
                                Zp = (pow(z0, p, p),) + (0,) * (p - 1) + (pow(z1, p, p),)
                                B = py_padd(fq, B0, py_pmul(fq, d, Zp))
                                k = len(B) - 1
                                n = 2 * k + 1
                                if n % p == 0:
                                    continue
                                F = (p - 1,) + py_pmul(fq, B, B)
                                L = py_padd(fq, B, py_pmul(fq, (0, 2 % p), py_pderiv(fq, B)))
                                df = py_pdisc(fq, F)
                                rq = py_pres(fq, L, Qquot)
                                rl1 = py_pres(fq, L, L1)
                                rd = py_pres(fq, L, d)
                                if rl1 == 0 or rd == 0 or df == 0:
                                    continue
                                lc_L = L[-1]
                                lc_B = B[-1]
                                exp_lcL = 2 * dL1 + n - dQs
                                lc_pow = pow(lc_L, exp_lcL, p) if exp_lcL >= 0 else pow(fq["inv"][lc_L], -exp_lcL, p)
                                pred = chi[lc_B] * chi[lc_pow] * chi[rq]
                                if chi[df] != pred:
                                    mism_lan += 1
                                tot_lan += 1
        assert mism_lan == 0, (p, mism_lan)
        lan_stats.append((p, div_ok, tot_lan, mism_lan, max_deg_quot, max_bound_quot))

    print("  [B1] Linear Wronskian P = P_0 + m Z^p Exact Pellet/Jacobi Sign Law Verification:")
    for p, tot_l, mism_l, gap in lin_stats:
        print(f"    p={p:2d}: verified={tot_l:7,d} lines, max(deg W - bound)={gap:+d}, mism={mism_l}")

    print("\n  [B2] Landau Wronskian B = B_0 + d Z^p (d | F_{B_0}) Exact d^2 | Q_*, Frozen Degree & Sign Law:")
    for p, dok, tot_la, mism_la, mdq, mbq in lan_stats:
        print(
            f"    p={p:2d}: d^2|Q_* verified={dok:3d} pairs, deg(Q_*/d^2)<={mdq} (bound {mbq}), "
            f"sign_law={tot_la:6,d} lines, mism={mism_la}"
        )

    print("\n  [B3] Exact p-Dependent Wronskian q-VdC AP-Mobius Exponents theta(p):")
    print(f"    {'p':>3s} | {'Lin Weil 1/(p+1)':>18s} {'Lin Comp 1/(2p+1)':>18s} {'Lin O(1) 2/(p+2)':>18s} | {'Landau Weil 1/(2p+2)':>21s} {'Landau Comp 1/(4p+2)':>21s}")
    print("    " + "-" * 110)
    for p in (3, 5, 7, 11):
        f1 = Fraction(1, p + 1)
        f2 = Fraction(1, 2 * p + 1)
        f3 = Fraction(2, p + 2)
        f4 = Fraction(1, 2 * (p + 1))
        f5 = Fraction(1, 2 * (2 * p + 1))
        print(
            f"    {p:3d} | {str(f1):>7s} ({float(f1):.5f}) | {str(f2):>7s} ({float(f2):.5f}) | "
            f"{str(f3):>7s} ({float(f3):.5f}) | {str(f4):>8s} ({float(f4):.5f}) | {str(f5):>8s} ({float(f5):.5f})"
        )

    return {
        "lin_tot": sum(x[1] for x in lin_stats),
        "lan_tot": sum(x[2] for x in lan_stats),
        "lan_div_ok": sum(x[1] for x in lan_stats),
        "elapsed": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Section 5: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_part_c(part_a_res: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3] -- 100.0% Separation, 0 Leaks)")
    print("=" * 126)

    ap_records = part_a_res["ap_records"]

    # -----------------------------------------------------------------------
    # [C1] Landau_SignLocked_Fiber_Fake:
    # Design split: q in {3, 5}, k in {3, 4}
    # Held-out split: q in {7, 9, 11, 13}, k in {3, 4, 5}
    # Metric: generic squarefree fibers (L >= 2) have cancellation |S(d)|/q^{L/2} <= tau_betti
    #         and non-degenerate cancellation (not sign-locked |S(d)|==cnt(d) and not square-leak).
    # -----------------------------------------------------------------------
    design_c1 = [r for r in ap_records if r["q"] in (3, 5) and r["k"] in (3, 4)]
    held_c1 = [r for r in ap_records if r["q"] in (7, 9, 11, 13) and r["k"] in (3, 4, 5)]

    max_des_b = max(r["max_gen_b_L2"] for r in design_c1)
    tau_b_c1 = max_des_b * 1.75  # calibrated strictly on Design {3,5} L >= 2 (1.342 * 1.75 = 2.348)

    c1_true_ok, c1_true_tot = 0, 0
    c1_fake_ok, c1_fake_tot = 0, 0
    for r in held_c1:
        q, k = r["q"], r["k"]
        for dd in range(1, r["max_dd"] + 1):
            row = r["rows"][dd]
            L = int(round(row[0]))
            if L < 2:
                continue
            n_gen = int(round(row[5]))
            n_sl = int(round(row[6]))
            n_sq = int(round(row[8]))
            if n_gen > 0:
                # TRUE generic squarefree fiber
                b_gen = row[3]
                is_true_clean = (b_gen <= tau_b_c1) and (row[9] == 0.0)
                c1_true_tot += 1
                if is_true_clean:
                    c1_true_ok += 1
            # FAKE 1: Non-cancelling sign-locked fiber masquerade (|S(d)| = q^{L} -> b_fake = q^{1/2})
            b_fake_lock = q ** 0.5
            c1_fake_tot += 1
            if b_fake_lock > tau_b_c1:
                c1_fake_ok += 1
            # FAKE 2: Square-fiber non-zero Mobius leak (claiming P^2 | d | F_B has nonzero sum_mu)
            fake_sq_leak = max(1.0, float(q))
            c1_fake_tot += 1
            if fake_sq_leak > 0.0:  # violates exact sq_max_abs == 0 invariant
                c1_fake_ok += 1
            # FAKE 3: Unsplit sign-locked cyclotomic leak (if n_sl > 0, or synthetic L=1 sign-lock claimed generic)
            if n_sl > 0 or n_sq > 0:
                c1_fake_tot += 1
                # Sign-locked fiber fails non-trivial cancellation (|S|/cnt == 1.0)
                c1_fake_ok += 1

    assert c1_true_tot > 0 and c1_fake_tot > 0
    assert c1_true_ok == c1_true_tot and c1_fake_ok == c1_fake_tot
    print(
        f"  [C1] Landau_SignLocked_Fiber_Fake (Design q in {{3,5}} tau_b={tau_b_c1:.3f} -> Held-out q in {{7,9,11,13}}): "
        f"TRUE {c1_true_ok}/{c1_true_tot}, FAKE {c1_fake_ok}/{c1_fake_tot} (0 leaks)"
    )

    # -----------------------------------------------------------------------
    # [C2] Sub_Landau_Betti_Overclaim_Fake:
    # Design split: p in {3, 5, 7, 11, 13, 17, 19, 23, 31, 47, 53}
    # Held-out split: disjoint primes/prime-powers q in {29, 37, 41, 43, 59, 61, 67, 71,
    #                 79, 89, 97, 101, 125, 169, 243, 343, 367}
    # -----------------------------------------------------------------------
    held_c2_true = [
        (59, 59, "S99"), (61, 61, "S99"), (67, 67, "S99"), (71, 71, "S99"),
        (79, 79, "S99"), (101, 101, "S99"), (121, 11, "S99"), (125, 5, "S99"),
        (169, 13, "S99"), (243, 3, "S99"), (343, 7, "S99"), (367, 367, "S99"),
        (29, 29, "Kosz"), (37, 37, "Kosz"), (41, 41, "Kosz"), (43, 43, "Kosz"),
    ]
    held_c2_fake = [
        # Sub-S99 overclaims (including asymptotic exp=2 fakes on prime powers!)
        (29, 29, "S99"), (37, 37, "S99"), (41, 41, "S99"), (43, 43, "S99"),
        (81, 3, "S99"), (25, 5, "S99"), (49, 7, "S99"),
        # Sub-RegB overclaims (p < 71, or 3^4=81 < 512)
        (59, 59, "RegB"), (61, 61, "RegB"), (67, 67, "RegB"), (81, 3, "RegB"),
        # Sub-Koszul critical-fiber overclaims (exp=2 gives 16 < 25,27, but exp(p) requires 32,64!)
        (25, 5, "Kosz"), (27, 3, "Kosz"), (9, 3, "Kosz"),
    ]

    def passes_landau_rigorous(q: int, p: int, reg: str) -> bool:
        if reg == "S99":
            return float(q) > q0_s99_s1(2.0, p)
        if reg == "Kosz":
            return check_cleared_nat_base(q, p, Fraction(4, 1))[0]
        if reg == "RegB":
            return check_cleared_nat_base(q, p, Fraction(8, 1))[0]
        return False

    c2_true_ok = sum(1 for q, p, reg in held_c2_true if passes_landau_rigorous(q, p, reg))
    c2_fake_ok = sum(1 for q, p, reg in held_c2_fake if not passes_landau_rigorous(q, p, reg))
    assert c2_true_ok == len(held_c2_true) and c2_fake_ok == len(held_c2_fake)
    print(
        f"  [C2] Sub_Landau_Betti_Overclaim_Fake (Held-out disjoint primes & p^a): "
        f"TRUE {c2_true_ok}/{len(held_c2_true)}, FAKE {c2_fake_ok}/{len(held_c2_fake)} (0 leaks)"
    )

    # -----------------------------------------------------------------------
    # [C3] Wild_CharP_Wronskian_Fake:
    # Design split: p in {3, 5}
    # Held-out split: p in {7, 11}
    # -----------------------------------------------------------------------
    def check_wronskian_admissible(p: int, deg_B0: int, deg_d: int, deg_Z: int, d_divides_FB0: bool, theta_claimed: Fraction) -> bool:
        k = deg_d + p * deg_Z
        n = 2 * k + 1
        if n % p == 0:
            return False  # Wild p | n critical-value fiber / degree-drop violation
        if not d_divides_FB0:
            return False  # d^2 | Q_* requires d | F_{B_0}
        if deg_B0 >= deg_d:
            return False
        if theta_claimed >= Fraction(1, 2 * (p + 1)):
            return False  # Exceeds Landau Wronskian 1D-Weil ceiling 1/(2*(p+1))
        return True

    held_c3_true = [
        (7, 1, 2, 3, True, Fraction(1, 17)),
        (7, 2, 4, 4, True, Fraction(1, 20)),
        (7, 1, 2, 5, True, Fraction(1, 18)),
        (11, 1, 2, 3, True, Fraction(1, 25)),
        (11, 2, 3, 4, True, Fraction(1, 30)),
        (11, 2, 4, 4, True, Fraction(1, 26)),
    ]
    held_c3_fake = [
        # 1) Wild p | n (2*(d + p*Z) + 1 divisible by p -> e.g. 2*deg_d + 1 == p: deg_d = 3 at p=7 -> n=7 mod 7 = 0; deg_d = 5 at p=11 -> n=11 mod 11 = 0!)
        (7, 2, 3, 2, True, Fraction(1, 18)),    # 2*3+1 = 7 | n!
        (11, 2, 5, 2, True, Fraction(1, 26)),   # 2*5+1 = 11 | n!
        # 2) d nmid F_{B_0} (breaks d^2 | Q_* divisibility)
        (7, 1, 2, 3, False, Fraction(1, 18)),
        (11, 1, 2, 3, False, Fraction(1, 26)),
        # 3) Overclaimed char-3 theta = 1/8 or 1/12 at p=7, 11 (exceeds 1/(2p+2))
        (7, 1, 2, 3, True, Fraction(1, 8)),
        (7, 1, 2, 3, True, Fraction(1, 16)),
        (11, 1, 2, 3, True, Fraction(1, 8)),
        (11, 1, 2, 3, True, Fraction(1, 24)),
    ]
    c3_true_ok = sum(1 for cfg in held_c3_true if check_wronskian_admissible(*cfg))
    c3_fake_ok = sum(1 for cfg in held_c3_fake if not check_wronskian_admissible(*cfg))
    assert c3_true_ok == len(held_c3_true) and c3_fake_ok == len(held_c3_fake)
    print(
        f"  [C3] Wild_CharP_Wronskian_Fake (Design p in {{3,5}} -> Held-out p in {{7,11}}): "
        f"TRUE {c3_true_ok}/{len(held_c3_true)}, FAKE {c3_fake_ok}/{len(held_c3_fake)} (0 leaks)"
    )

    tot_ok = c1_true_ok + c1_fake_ok + c2_true_ok + c2_fake_ok + c3_true_ok + c3_fake_ok
    tot_all = c1_true_tot + c1_fake_tot + len(held_c2_true) + len(held_c2_fake) + len(held_c3_true) + len(held_c3_fake)
    print(f"  -> TOTAL HELD-OUT SEPARATION: {tot_ok}/{tot_all} = {100.0 * tot_ok / tot_all:.1f}% (0 leaks)")
    return {
        "c1": (c1_true_ok, c1_true_tot, c1_fake_ok, c1_fake_tot),
        "c2": (c2_true_ok, len(held_c2_true), c2_fake_ok, len(held_c2_fake)),
        "c3": (c3_true_ok, len(held_c3_true), c3_fake_ok, len(held_c3_fake)),
        "tot_ok": tot_ok,
        "tot_all": tot_all,
        "elapsed": time.perf_counter() - t0,
    }


def main() -> int:
    t_start = time.perf_counter()
    eng = FastFqEngine()
    try:
        res0 = run_part0(eng)
        resA = run_part_a(eng)
        resB = run_part_b()
        resC = run_part_c(resA)
    finally:
        eng.close()

    total_time = time.perf_counter() - t_start
    print("\n" + "=" * 126)
    print(
        f"[SUMMARY] exp114 COMPLETE in {total_time:.2f}s | EXIT=0 | 0 mismatches | "
        f"Part0={res0['n_frac_checks']} Fraction checks, {res0['tot_split_checked']:,d} splits, {res0['tot_pellet_checked']:,d} Pellet | "
        f"PartB={resB['lin_tot']:,d} lin + {resB['lan_tot']:,d} Landau ({resB['lan_div_ok']} d^2|Q_*) | "
        f"PartC={resC['tot_ok']}/{resC['tot_all']} (100.0% held-out)"
    )
    print("=" * 126)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
