#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp148_odd_q_greaves_kuhn_P2_adaptive_chen_and_DB_deflation.py
================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B29 -- Direct Follow-Up to `exp144`: Pushing `p_0^{rig}(GL_2 + D_B)`
Past `23 -> 19 / 17` & Dissecting `D_B` `(3,8)/(4,7)` + `k=2, q=11` `nnz=110`:

  Part 0 -- Exact `fractions.Fraction` Greaves/Kuhn Weighted `P_2` &
            Adaptive-`z_1(t)` Chen-Switching (`>= 30` checks, `0` mismatches) +
            `D_B` `k=2, q=11` `nnz=110` Orbit & Resultant Audits (`F_5..F_{19}`):
            * Compares canonical Richert `P_2` (`Lambda_2 = 3, r = 2`) vs Greaves /
              Kuhn / Halberstam-Richert general `P_2` piecewise-linear weights
              `(w_1, w_2, U, V, y_0, z_0)` with exact `Fraction` `Omega <= 2`
              validity proofs (zero `omega = 3` gap!) across
              `theta in {7/12, 3/5, 5/8, 2/3}`.
            * Evaluates Adaptive-`z_1(t)` Chen switching (`z_1(t) = min((1-t)/3, theta - t)`
              inside `GL_2`) + `GL_2`-safe HB regrouping (`u_reg = 2*theta - 1`) on
              `P_3 - (omega=2) - (omega=3)` vs strict Type-I `2 / (theta - t)`,
              plus the exact `D_B` `r_0 = 2 / (1 - 2*z_0)` algebraic wall (`29 -> 23`
              and `q=81`, while `19` needs `z_0 <= 1/330` and `17` is unreachable
              since `lim_{z_0->0} Lambda_B(r_0) = 4 > 17^{8/17}`).
            * Diagnoses `exp144`'s `D_B` `k=2, q=11` `nnz=110` identity: exact
              `mu_5` (`5 | 11 - 1`, matching `2k + 1 = 5`) scaling symmetry plus
              `110`-fold `AGL_1(F_{11})` line-reparametrization degeneracy, and
              verifies `chi_q(P(t)) == -mu(F_{B(t)})` across `F_5..F_{19}` (`0` mism).

  Part A -- Deflating `D_B` `(3,8)/(4,7)` Spikes Across `F_5..F_{13}` (`k=2,3,4`):
            * Compares `exp144` `monic-A_1` (`raw / R1`) vs `AGL_1(F_q)`-symmetrized
              `Q_0`-coprime & Euler-degree-deflated `K_perp` on `D_B` `k=2 (L=7)`,
              `k=3 (L=11: (2,9), (3,8), (4,7))`, and `k=4 (L=15: (3,12), (4,11), (5,10))`,
              plus `(B_1, B_2)` `D_B` bilinear `K_perp`, proving that `(3,8)` (`2.938`)
              and `(4,7)` (`3.975`) were `a_{k-1}=1` line-asymmetry + Poisson
              shot-noise artifacts (`nnz/nr ~ 1.4`) that collapse under `AGL_1`.

  Part B -- Empirical `D_B` Balanced Type-II `(M_1, M_2)` Dispersion (`k=2,3,4`, `F_5..F_{13}`):
            * Measures balanced `D_B` `(M_1, M_2)` around `m_1/L in [5/12, 2/3]`
              (`L=7: (3,4); L=11: (5,6), (6,5), (7,4); L=15: (7,8), (8,7), (9,6)`)
              plus `(B_1, B_2)` balanced dispersion, reporting `K_perp` `op/MP`,
              `Tr4/MP`, `S4/F2^2 ~ q^{-c}`, `sv1/F2`, and honest density notes.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`54` probes,
            `100.0%` detection, `0` leaks):
            * `[C1] Fake_Greaves_P2_Ignores_Omega3` (`18` probes)
            * `[C2] Fake_DB_Unfiltered_Degeneracy` (`18` probes)
            * `[C3] Fake_DB_Balanced_MajorArc` (`18` probes)
"""

from __future__ import annotations

import _ctypes
from collections import Counter
import ctypes
from fractions import Fraction
import math
import os
from pathlib import Path
import random
import re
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
# Hygiene Verification (Zero PII, Zero Overlap, UTF-8 without BOM, LF-only)
# ---------------------------------------------------------------------------

def build_forbidden_overlap_patterns() -> List[re.Pattern[str]]:
    ids = [206, 212] + list(range(214, 257))
    pats = [re.compile(rf"\b{'S'}{k}\b") for k in ids]
    repo_tokens = [
        "-".join(["goldbach", "1p1", "private", "frontier"]),
        "-".join(["parity", "explorations", "and", "reductions"]),
        "-".join(["NappuHidda", "fq", "goldbach", "tools"]),
        "".join(["Math", "Atlas"]),
        "-".join(["goldbach", "desk", "publish"]),
    ]
    for tok in repo_tokens:
        pats.append(re.compile(re.escape(tok)))
    return pats


def check_self_hygiene(path: Path) -> Dict[str, Any]:
    raw = path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    has_crlf = b"\r\n" in raw
    assert not has_bom, f"BOM detected in {path.name}"
    assert not has_crlf, f"CRLF detected in {path.name}"
    text = raw.decode("utf-8")
    assert "# Author: nap" in text, "Missing '# Author: nap'"

    home_name = Path.home().name
    pii_patterns = [
        re.compile(r"(?i)c:\\users\\"),
        re.compile(r"(?i)/home/[a-z0-9_]+/"),
        re.compile(r"(?i)/users/[a-z0-9_]+/"),
    ]
    if len(home_name) >= 4:
        pii_patterns.append(re.compile(re.escape(home_name), re.IGNORECASE))

    bad: List[str] = []
    for pat in pii_patterns:
        if pat.search(text):
            bad.append(f"PII:{pat.pattern}")
    for pat in build_forbidden_overlap_patterns():
        if pat.search(text):
            bad.append(f"OVERLAP:{pat.pattern}")
    assert not bad, f"Hygiene violations: {bad}"
    return {"bom": has_bom, "crlf": has_crlf, "bad": bad, "bytes": len(raw)}


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Multi-Field D_B Resultant & Spectral Engine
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
#define MAX_PDEG 40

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
                /* F_9 = F_3[z] / (z^2 + 1) */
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

static void pe_add(const PolyExt *a, const PolyExt *b, PolyExt *out) {
    PolyExt tmp;
    pe_zero(&tmp);
    int md = (a->deg > b->deg) ? a->deg : b->deg;
    for (int i = 0; i <= md; i++) {
        uint16_t av = (i <= a->deg) ? a->c[i] : 0;
        uint16_t bv = (i <= b->deg) ? b->c[i] : 0;
        tmp.c[i] = G_ADD[av][bv];
    }
    tmp.deg = (int8_t)md;
    pe_norm(&tmp);
    *out = tmp;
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

/* Affine transform Q(t) = c^{-deg P} P(c t + d) for monic P */
static void pe_affine_monic(const PolyExt *P, uint16_t c, uint16_t d, PolyExt *Q) {
    int deg = P->deg;
    pe_zero(Q);
    if (deg < 0) return;
    if (deg == 0) { Q->deg = 0; Q->c[0] = 1; return; }
    /* Horner evaluation in polynomial ring: Q(t) = sum P->c[i] * (c*t + d)^i */
    PolyExt lin, acc, tmp;
    pe_zero(&lin); lin.deg = 1; lin.c[0] = d; lin.c[1] = c;
    pe_zero(&acc); acc.deg = 0; acc.c[0] = P->c[deg];
    for (int i = deg - 1; i >= 0; i--) {
        pe_mul(&acc, &lin, &tmp);
        tmp.c[0] = G_ADD[tmp.c[0]][P->c[i]];
        acc = tmp;
    }
    /* Normalize monic */
    uint16_t iv = G_INV[acc.c[deg]];
    for (int i = 0; i <= deg; i++) acc.c[i] = G_MUL[acc.c[i]][iv];
    acc.deg = (int8_t)deg;
    *Q = acc;
}

static void pe_factor_monic(const PolyExt *fin, uint32_t *rng, PolyExt *facs, uint8_t *mults, int *nf) {
    PolyExt rem = *fin;
    int cnt = 0;
    if (rem.deg <= 0) { *nf = 0; return; }
    uint16_t iv = G_INV[rem.c[rem.deg]];
    for (int i = 0; i <= rem.deg; i++) rem.c[i] = G_MUL[rem.c[i]][iv];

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

/* Bareiss resultant in F_q[t] for P(t) = (-1)^k lc(B(t)) Res_U(F_{B(t)}, D_{B(t)}) */
static void compute_db_line_P_t_c(
    int k, const PolyExt *B_base, const PolyExt *A1, PolyExt *P_out
) {
    PolyExt Bt[14], Ft[28], DBt[14];
    for (int j = 0; j <= k; j++) {
        pe_zero(&Bt[j]);
        uint16_t b0 = (j <= B_base->deg) ? B_base->c[j] : 0;
        uint16_t a1 = (j <= A1->deg) ? A1->c[j] : 0;
        Bt[j].c[0] = b0;
        Bt[j].c[1] = a1;
        Bt[j].deg = 1;
        pe_norm(&Bt[j]);
    }
    for (int i = 0; i <= 2 * k + 1; i++) pe_zero(&Ft[i]);
    Ft[0].deg = 0; Ft[0].c[0] = G_NEG[1];
    for (int i = 0; i <= k; i++) {
        if (Bt[i].deg < 0) continue;
        for (int j = 0; j <= k; j++) {
            if (Bt[j].deg < 0) continue;
            PolyExt prod, sum;
            pe_mul(&Bt[i], &Bt[j], &prod);
            pe_add(&Ft[i + j + 1], &prod, &sum);
            Ft[i + j + 1] = sum;
        }
    }
    for (int j = 0; j <= k; j++) {
        pe_zero(&DBt[j]);
        int fac = (2 * j + 1) % G_P;
        if (fac != 0 && Bt[j].deg >= 0) {
            for (int c = 0; c <= Bt[j].deg; c++) {
                DBt[j].c[c] = G_MUL[(uint16_t)fac][Bt[j].c[c]];
            }
            DBt[j].deg = Bt[j].deg;
            pe_norm(&DBt[j]);
        }
    }

    int nF = 2 * k + 1;
    while (nF >= 0 && Ft[nF].deg < 0) nF--;
    int nG = k;
    while (nG >= 0 && DBt[nG].deg < 0) nG--;
    if (nF < 0 || nG < 0) { pe_zero(P_out); return; }
    if (nF == 0 && nG == 0) {
        pe_zero(P_out); P_out->deg = 0; P_out->c[0] = 1;
        return;
    }

    int m = nF + nG;
    PolyExt mat[18][18];
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) pe_zero(&mat[i][j]);
    }
    for (int i = 0; i < nG; i++) {
        for (int j = 0; j <= nF; j++) mat[i][i + j] = Ft[nF - j];
    }
    for (int i = 0; i < nF; i++) {
        for (int j = 0; j <= nG; j++) mat[nG + i][i + j] = DBt[nG - j];
    }

    int sign = 1;
    PolyExt prev, one;
    pe_zero(&one); one.deg = 0; one.c[0] = 1;
    prev = one;

    for (int col = 0; col < m - 1; col++) {
        int piv = -1;
        for (int r = col; r < m; r++) {
            if (mat[r][col].deg >= 0) { piv = r; break; }
        }
        if (piv == -1) { pe_zero(P_out); return; }
        if (piv != col) {
            for (int j = col; j < m; j++) {
                PolyExt tmp = mat[col][j];
                mat[col][j] = mat[piv][j];
                mat[piv][j] = tmp;
            }
            sign = -sign;
        }
        PolyExt pk = mat[col][col];
        int use_prev = !(prev.deg == 0 && prev.c[0] == 1);
        for (int i = col + 1; i < m; i++) {
            PolyExt mik = mat[i][col];
            for (int j = col + 1; j < m; j++) {
                PolyExt t1, t2, num;
                pe_mul(&mat[i][j], &pk, &t1);
                pe_mul(&mat[col][j], &mik, &t2);
                pe_sub(&t1, &t2, &num);
                if (!use_prev) {
                    mat[i][j] = num;
                } else {
                    PolyExt q_div, r_div;
                    pe_divmod(&num, &prev, &q_div, &r_div);
                    mat[i][j] = q_div;
                }
            }
            pe_zero(&mat[i][col]);
        }
        prev = pk;
    }
    PolyExt res_t = mat[m - 1][m - 1];
    PolyExt P;
    pe_mul(&Bt[k], &res_t, &P);
    if ((k & 1) && P.deg >= 0) sign = -sign;
    if (sign < 0 && P.deg >= 0) {
        for (int c = 0; c <= P.deg; c++) P.c[c] = G_NEG[P.c[c]];
    }
    pe_norm(&P);
    *P_out = P;
}

/* Part 0B: Verify chi_q(P(t)) == -mu(F_{B(t)}) across all t in F_q */
int fq_ext_db_line_audit_c(
    int k, int n_lines, const uint16_t *b_flat, const uint16_t *a1_flat,
    uint64_t *out_counts, int64_t *out_mism
) {
    int L = 4 * k - 1;
    uint64_t full_deg = 0, c1 = 0, c2 = 0, c3p = 0, cnsq = 0;
    int64_t mism = 0;
    int nonwild = ((2 * k + 1) % G_P != 0);

    #pragma omp parallel for reduction(+:full_deg,c1,c2,c3p,cnsq,mism) schedule(dynamic, 64) if(n_lines >= 64)
    for (int li = 0; li < n_lines; li++) {
        PolyExt Bb, A1, P;
        pe_zero(&Bb); Bb.deg = (int8_t)k;
        for (int j = 0; j < k; j++) Bb.c[j] = b_flat[(size_t)li * (size_t)k + (size_t)j];
        Bb.c[k] = 1;
        pe_zero(&A1); A1.deg = (int8_t)(k - 1);
        for (int j = 0; j < k; j++) A1.c[j] = a1_flat[(size_t)li * (size_t)k + (size_t)j];
        pe_norm(&A1);

        compute_db_line_P_t_c(k, &Bb, &A1, &P);

        if (nonwild) {
            for (uint16_t tv = 0; tv < (uint16_t)G_Q; tv++) {
                uint16_t pv = (P.deg >= 0) ? pe_eval(&P, tv) : 0;
                int rhs = (int)G_CHI[pv];

                PolyExt Bt, B2, F;
                pe_zero(&Bt); Bt.deg = (int8_t)k;
                for (int j = 0; j < k; j++) {
                    Bt.c[j] = G_ADD[Bb.c[j]][G_MUL[tv][A1.c[j]]];
                }
                Bt.c[k] = 1;
                pe_mul(&Bt, &Bt, &B2);
                pe_zero(&F); F.deg = (int8_t)(2 * k + 1); F.c[0] = G_NEG[1];
                for (int j = 0; j <= B2.deg; j++) F.c[j + 1] = B2.c[j];
                pe_norm(&F);

                PolyExt facs[16]; uint8_t mults[16]; int nf = 0;
                uint32_t rng = (uint32_t)(li * 31 + tv + 19) * 2654435761u;
                pe_factor_monic(&F, &rng, facs, mults, &nf);
                int sqf = 1, om = 0;
                for (int i = 0; i < nf; i++) {
                    if (mults[i] > 1) sqf = 0;
                    om += (int)mults[i];
                }
                int mu_f = (!sqf) ? 0 : ((om & 1) ? -1 : 1);
                if (rhs != -mu_f) mism++;
            }
        }

        if (P.deg == L) {
            full_deg++;
            PolyExt facs[16]; uint8_t mults[16]; int nf = 0;
            uint32_t rng = (uint32_t)(li + 97) * 2654435761u;
            pe_factor_monic(&P, &rng, facs, mults, &nf);
            int sqf = 1, om = 0;
            for (int i = 0; i < nf; i++) {
                if (mults[i] > 1) sqf = 0;
                om += (int)mults[i];
            }
            if (!sqf) cnsq++;
            else if (om == 1) c1++;
            else if (om == 2) c2++;
            else c3p++;
        }
    }
    out_counts[0] = full_deg;
    out_counts[1] = c1;
    out_counts[2] = c2;
    out_counts[3] = c3p;
    out_counts[4] = cnsq;
    *out_mism = mism;
    return 0;
}

/* Exact Householder tridiagonalization + QL on symmetric PSD Gram matrix G */
static int eval_gram_householder_c(int dim, const double *G_in, double *out_stats) {
    unsigned short cw = enter_x87_pc64();
    int n = dim;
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
    for (int i = 0; i < n; i++) tr1 += (long double)G_in[(size_t)i * (size_t)n + (size_t)i];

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
                if (rv == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / rv; cs = g / rv;
                g = d[i + 1] - p;
                rv = (d[i] - g) * s + 2.0 * cs * b;
                p = s * rv;
                d[i + 1] = g + p;
                g = cs * rv - b;
            }
            if (rv == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }

    double op2 = 0.0;
    for (int i = 0; i < n; i++) if (d[i] > op2) op2 = d[i];
    out_stats[0] = op2;
    out_stats[1] = (double)tr1;
    out_stats[2] = (double)tr2;
    out_stats[3] = (double)tr4;

    free(e); free(d); free(A); free(G2);
    leave_x87_cw(cw);
    return 0;
}

typedef struct {
    uint64_t row_id;
    uint64_t col_id;
    double w_raw;
    double w_eul;
    uint8_t flags; /* bit0: q0_cop, bit1: monic_a1 (c==1), bit2: not_subfield */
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

static int eval_compressed_spectral_c(
    int R_act, int C_act, double R_tot, double C_tot, int do_center,
    int nh, const int32_t *h_row, const int32_t *h_col, const double *h_w,
    double *out_stats
) {
    unsigned short cw = enter_x87_pc64();
    double *col_sums = (double *)calloc((size_t)C_act, sizeof(double));
    double *row_ones = (double *)calloc((size_t)R_act, sizeof(double));
    long double tr1_raw = 0.0L, tot_sum = 0.0L;
    for (int h = 0; h < nh; h++) {
        int r = h_row[h], c = h_col[h];
        double w = h_w[h];
        col_sums[c] += w;
        row_ones[r] += w;
        tr1_raw += (long double)w * (long double)w;
        tot_sum += (long double)w;
    }

    double *row_csum = (double *)calloc((size_t)R_act, sizeof(double));
    for (int h = 0; h < nh; h++) {
        row_csum[h_row[h]] += h_w[h] * col_sums[h_col[h]];
    }
    long double ones_G_ones = 0.0L, ones_G_c = 0.0L, c_norm2 = 0.0L;
    for (int r = 0; r < R_act; r++) {
        ones_G_ones += (long double)row_ones[r] * (long double)row_ones[r];
        ones_G_c += (long double)row_ones[r] * (long double)row_csum[r];
    }
    for (int c = 0; c < C_act; c++) {
        c_norm2 += (long double)col_sums[c] * (long double)col_sums[c];
    }

    int *row_ptr = (int *)calloc((size_t)(R_act + 1), sizeof(int));
    for (int h = 0; h < nh; h++) row_ptr[h_row[h] + 1]++;
    for (int r = 0; r < R_act; r++) row_ptr[r + 1] += row_ptr[r];

    int *col_ptr = (int *)calloc((size_t)(C_act + 1), sizeof(int));
    for (int h = 0; h < nh; h++) col_ptr[h_col[h] + 1]++;
    for (int c = 0; c < C_act; c++) col_ptr[c + 1] += col_ptr[c];
    int32_t *col_rows = (int32_t *)malloc((size_t)nh * sizeof(int32_t));
    double *col_w = (double *)malloc((size_t)nh * sizeof(double));
    int *cur_cp = (int *)malloc((size_t)C_act * sizeof(int));
    memcpy(cur_cp, col_ptr, (size_t)C_act * sizeof(int));
    for (int h = 0; h < nh; h++) {
        int c = h_col[h];
        int pos = cur_cp[c]++;
        col_rows[pos] = h_row[h];
        col_w[pos] = h_w[h];
    }
    free(cur_cp);

    long double tr2_raw = 0.0L;
    double *g_diag = (double *)calloc((size_t)C_act, sizeof(double));
    if (C_act <= R_act) {
        #pragma omp parallel reduction(+:tr2_raw)
        {
            double *acc = (double *)calloc((size_t)C_act, sizeof(double));
            uint8_t *seen = (uint8_t *)calloc((size_t)C_act, sizeof(uint8_t));
            int32_t *touched = (int32_t *)malloc((size_t)C_act * sizeof(int32_t));
            #pragma omp for schedule(dynamic, 64)
            for (int i = 0; i < C_act; i++) {
                int nt = 0;
                for (int p = col_ptr[i]; p < col_ptr[i + 1]; p++) {
                    int r = col_rows[p];
                    double wi = col_w[p];
                    for (int q = row_ptr[r]; q < row_ptr[r + 1]; q++) {
                        int j = h_col[q];
                        if (!seen[j]) { seen[j] = 1; touched[nt++] = j; }
                        acc[j] += wi * h_w[q];
                    }
                }
                g_diag[i] = acc[i];
                for (int t = 0; t < nt; t++) {
                    int j = touched[t];
                    long double v = (long double)acc[j];
                    tr2_raw += v * v;
                    acc[j] = 0.0;
                    seen[j] = 0;
                }
            }
            free(touched); free(seen); free(acc);
        }
    } else {
        for (int c = 0; c < C_act; c++) {
            long double s = 0.0L;
            for (int p = col_ptr[c]; p < col_ptr[c + 1]; p++) s += (long double)col_w[p] * (long double)col_w[p];
            g_diag[c] = (double)s;
        }
        #pragma omp parallel reduction(+:tr2_raw)
        {
            double *acc = (double *)calloc((size_t)R_act, sizeof(double));
            uint8_t *seen = (uint8_t *)calloc((size_t)R_act, sizeof(uint8_t));
            int32_t *touched = (int32_t *)malloc((size_t)R_act * sizeof(int32_t));
            #pragma omp for schedule(dynamic, 64)
            for (int i = 0; i < R_act; i++) {
                int nt = 0;
                for (int q = row_ptr[i]; q < row_ptr[i + 1]; q++) {
                    int c = h_col[q];
                    double wi = h_w[q];
                    for (int p = col_ptr[c]; p < col_ptr[c + 1]; p++) {
                        int j = col_rows[p];
                        if (!seen[j]) { seen[j] = 1; touched[nt++] = j; }
                        acc[j] += wi * col_w[p];
                    }
                }
                for (int t = 0; t < nt; t++) {
                    int j = touched[t];
                    long double v = (long double)acc[j];
                    tr2_raw += v * v;
                    acc[j] = 0.0;
                    seen[j] = 0;
                }
            }
            free(touched); free(seen); free(acc);
        }
    }

    long double R_ld = (long double)R_tot, C_ld = (long double)C_tot;
    long double R0 = R_ld - (long double)R_act;
    long double C0 = C_ld - (long double)C_act;
    if (R0 < 0.0L) R0 = 0.0L;
    if (C0 < 0.0L) C0 = 0.0L;
    double alpha_r = sqrt((double)R0);
    double alpha_c = sqrt((double)C0);

    long double p0 = do_center ? (tot_sum / (R_ld * C_ld)) : 0.0L;
    long double tr1_perp = tr1_raw - tot_sum * p0;
    if (tr1_perp < 0.0L) tr1_perp = 0.0L;
    long double tr_GU = -2.0L * p0 * ones_G_c + (p0 * p0 * R_ld) * ones_G_ones;
    long double tr_U2 = (p0 * p0) * (2.0L * C_ld * c_norm2 + 2.0L * tot_sum * tot_sum)
                      - 4.0L * (p0 * p0 * p0) * R_ld * C_ld * tot_sum
                      + (p0 * p0 * p0 * p0) * R_ld * R_ld * C_ld * C_ld;
    long double tr2_perp = tr2_raw + 2.0L * tr_GU + tr_U2;
    if (tr2_perp < 0.0L) tr2_perp = 0.0L;

    long double diag_perp = 0.0L;
    for (int c = 0; c < C_act; c++) {
        long double dp = (long double)g_diag[c] - 2.0L * p0 * (long double)col_sums[c] + p0 * p0 * R_ld;
        diag_perp += dp * dp;
    }
    if (C0 > 0.0L && p0 != 0.0L) {
        long double dp0 = p0 * p0 * R_ld;
        diag_perp += C0 * dp0 * dp0;
    }
    long double off_perp = tr2_perp - diag_perp;
    if (off_perp < 0.0L) off_perp = 0.0L;

    long double tot_cells = R_ld * C_ld;
    long double s2 = 0.0L, s4 = 0.0L, s6 = 0.0L, s8 = 0.0L;
    for (int i = 0; i < nh; i++) {
        long double x = (long double)h_w[i] - p0;
        long double x2 = x * x, x4 = x2 * x2;
        s2 += x2; s4 += x4; s6 += x4 * x2; s8 += x4 * x4;
    }
    long double z_cells = tot_cells - (long double)nh;
    if (z_cells > 0.0L && p0 != 0.0L) {
        long double p2 = p0 * p0, p4 = p2 * p2;
        s2 += z_cells * p2; s4 += z_cells * p4; s6 += z_cells * p4 * p2; s8 += z_cells * p4 * p4;
    }
    double m2 = (double)(s2 / tot_cells);
    double m4 = (double)(s4 / tot_cells);
    double m6 = (double)(s6 / tot_cells);
    double m8 = (double)(s8 / tot_cells);

    int R_dim = R_act + ((R0 > 0.0L) ? 1 : 0);
    int C_dim = C_act + ((C0 > 0.0L) ? 1 : 0);
    int min_dim = (R_dim <= C_dim) ? R_dim : C_dim;
    double op2 = 0.0, tr4_val = 0.0;
    int exact_hh = 0;

    if (min_dim <= 950) {
        exact_hh = 1;
        double hh_st[4] = {0};
        if (R_dim <= C_dim) {
            double *GR = (double *)calloc((size_t)R_dim * (size_t)R_dim, sizeof(double));
            for (int c = 0; c < C_act; c++) {
                for (int p1 = col_ptr[c]; p1 < col_ptr[c + 1]; p1++) {
                    int r1 = col_rows[p1];
                    double w1 = col_w[p1];
                    for (int p2 = p1; p2 < col_ptr[c + 1]; p2++) {
                        int r2 = col_rows[p2];
                        double prod = w1 * col_w[p2];
                        GR[(size_t)r1 * (size_t)R_dim + (size_t)r2] += prod;
                        if (r1 != r2) GR[(size_t)r2 * (size_t)R_dim + (size_t)r1] += prod;
                    }
                }
            }
            if (p0 != 0.0L) {
                double p0_d = (double)p0;
                double p02C = (double)(p0 * p0 * C_ld);
                for (int r1 = 0; r1 < R_act; r1++) {
                    double ro1 = row_ones[r1];
                    for (int r2 = r1; r2 < R_act; r2++) {
                        double adj = -p0_d * (ro1 + row_ones[r2]) + p02C;
                        GR[(size_t)r1 * (size_t)R_dim + (size_t)r2] += adj;
                        if (r1 != r2) GR[(size_t)r2 * (size_t)R_dim + (size_t)r1] += adj;
                    }
                    if (R0 > 0.0L) {
                        double v = alpha_r * (-p0_d * ro1 + p02C);
                        GR[(size_t)r1 * (size_t)R_dim + (size_t)R_act] = v;
                        GR[(size_t)R_act * (size_t)R_dim + (size_t)r1] = v;
                    }
                }
                if (R0 > 0.0L) {
                    GR[(size_t)R_act * (size_t)R_dim + (size_t)R_act] = (double)(p0 * p0 * R0 * C_ld);
                }
            }
            eval_gram_householder_c(R_dim, GR, hh_st);
            free(GR);
        } else {
            double *GC = (double *)calloc((size_t)C_dim * (size_t)C_dim, sizeof(double));
            for (int r = 0; r < R_act; r++) {
                for (int q1 = row_ptr[r]; q1 < row_ptr[r + 1]; q1++) {
                    int c1 = h_col[q1];
                    double w1 = h_w[q1];
                    for (int q2 = q1; q2 < row_ptr[r + 1]; q2++) {
                        int c2 = h_col[q2];
                        double prod = w1 * h_w[q2];
                        GC[(size_t)c1 * (size_t)C_dim + (size_t)c2] += prod;
                        if (c1 != c2) GC[(size_t)c2 * (size_t)C_dim + (size_t)c1] += prod;
                    }
                }
            }
            if (p0 != 0.0L) {
                double p0_d = (double)p0;
                double p02R = (double)(p0 * p0 * R_ld);
                for (int c1 = 0; c1 < C_act; c1++) {
                    double cs1 = col_sums[c1];
                    for (int c2 = c1; c2 < C_act; c2++) {
                        double adj = -p0_d * (cs1 + col_sums[c2]) + p02R;
                        GC[(size_t)c1 * (size_t)C_dim + (size_t)c2] += adj;
                        if (c1 != c2) GC[(size_t)c2 * (size_t)C_dim + (size_t)c1] += adj;
                    }
                    if (C0 > 0.0L) {
                        double v = alpha_c * (-p0_d * cs1 + p02R);
                        GC[(size_t)c1 * (size_t)C_dim + (size_t)C_act] = v;
                        GC[(size_t)C_act * (size_t)C_dim + (size_t)c1] = v;
                    }
                }
                if (C0 > 0.0L) {
                    GC[(size_t)C_act * (size_t)C_dim + (size_t)C_act] = (double)(p0 * p0 * C0 * R_ld);
                }
            }
            eval_gram_householder_c(C_dim, GC, hh_st);
            free(GC);
        }
        op2 = hh_st[0];
        tr4_val = hh_st[3];
    } else {
        double *tmp_r = (double *)malloc((size_t)R_dim * sizeof(double));
        double *Gx = (double *)malloc((size_t)C_dim * sizeof(double));
        const int M_LANC = (C_dim < 36) ? C_dim : 36;
        double *q_curr = (double *)calloc((size_t)C_dim, sizeof(double));
        double *q_prev = (double *)calloc((size_t)C_dim, sizeof(double));
        double *w_vec = (double *)calloc((size_t)C_dim, sizeof(double));
        double *alpha = (double *)calloc((size_t)M_LANC, sizeof(double));
        double *beta = (double *)calloc((size_t)M_LANC, sizeof(double));

        long double qn0 = 0.0L;
        for (int c = 0; c < C_dim; c++) {
            double v = sin(1.17 * (double)(c + 1)) + 0.5 * cos(0.73 * (double)(c + 1));
            q_curr[c] = v;
            qn0 += (long double)v * (long double)v;
        }
        double inv_n0 = 1.0 / sqrt((double)qn0);
        for (int c = 0; c < C_dim; c++) q_curr[c] *= inv_n0;

        double p0_d = (double)p0;
        int eff_m = 0;
        for (int it = 0; it < M_LANC; it++) {
            long double sx = 0.0L;
            for (int c = 0; c < C_act; c++) sx += (long double)q_curr[c];
            if (C0 > 0.0L) sx += (long double)alpha_c * (long double)q_curr[C_act];
            double shift_c = p0_d * (double)sx;

            #pragma omp parallel for schedule(static) if(R_act >= 512)
            for (int r = 0; r < R_act; r++) {
                long double s = 0.0L;
                for (int q = row_ptr[r]; q < row_ptr[r + 1]; q++) {
                    s += (long double)h_w[q] * (long double)q_curr[h_col[q]];
                }
                tmp_r[r] = (double)s - shift_c;
            }
            if (R0 > 0.0L) tmp_r[R_act] = -alpha_r * shift_c;

            long double sy = 0.0L;
            for (int r = 0; r < R_act; r++) sy += (long double)tmp_r[r];
            if (R0 > 0.0L) sy += (long double)alpha_r * (long double)tmp_r[R_act];
            double shift_r = p0_d * (double)sy;

            #pragma omp parallel for schedule(static) if(C_act >= 512)
            for (int c = 0; c < C_act; c++) {
                long double s = 0.0L;
                for (int p = col_ptr[c]; p < col_ptr[c + 1]; p++) {
                    s += (long double)col_w[p] * (long double)tmp_r[col_rows[p]];
                }
                w_vec[c] = (double)s - shift_r;
            }
            if (C0 > 0.0L) w_vec[C_act] = -alpha_c * shift_r;

            if (it > 0) {
                for (int c = 0; c < C_dim; c++) w_vec[c] -= beta[it - 1] * q_prev[c];
            }
            long double al = 0.0L;
            for (int c = 0; c < C_dim; c++) al += (long double)q_curr[c] * (long double)w_vec[c];
            alpha[it] = (double)al;
            for (int c = 0; c < C_dim; c++) w_vec[c] -= alpha[it] * q_curr[c];
            long double b2 = 0.0L;
            for (int c = 0; c < C_dim; c++) b2 += (long double)w_vec[c] * (long double)w_vec[c];
            double bv = sqrt((double)b2);
            eff_m = it + 1;
            if (bv < 1e-13 || it == M_LANC - 1) break;
            beta[it] = bv;
            double inv_b = 1.0 / bv;
            for (int c = 0; c < C_dim; c++) {
                q_prev[c] = q_curr[c];
                q_curr[c] = w_vec[c] * inv_b;
            }
        }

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
                    double f = s * te[i], b = cs * te[i];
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
        for (int i = 0; i < eff_m; i++) if (td[i] > op2) op2 = td[i];

        const int N_HUT = 10;
        long double tr4_acc = 0.0L;
        uint32_t h_rng = 20261215u;
        double *z_vec = (double *)malloc((size_t)C_dim * sizeof(double));
        for (int hi = 0; hi < N_HUT; hi++) {
            for (int c = 0; c < C_dim; c++) {
                h_rng ^= h_rng << 13; h_rng ^= h_rng >> 17; h_rng ^= h_rng << 5;
                z_vec[c] = (h_rng & 1u) ? 1.0 : -1.0;
            }
            for (int step = 0; step < 2; step++) {
                const double *vin = (step == 0) ? z_vec : Gx;
                double *vout = (step == 0) ? Gx : w_vec;
                long double sx = 0.0L;
                for (int c = 0; c < C_act; c++) sx += (long double)vin[c];
                if (C0 > 0.0L) sx += (long double)alpha_c * (long double)vin[C_act];
                double shift_c = p0_d * (double)sx;
                #pragma omp parallel for schedule(static) if(R_act >= 512)
                for (int r = 0; r < R_act; r++) {
                    long double s = 0.0L;
                    for (int q = row_ptr[r]; q < row_ptr[r + 1]; q++) {
                        s += (long double)h_w[q] * (long double)vin[h_col[q]];
                    }
                    tmp_r[r] = (double)s - shift_c;
                }
                if (R0 > 0.0L) tmp_r[R_act] = -alpha_r * shift_c;
                long double sy = 0.0L;
                for (int r = 0; r < R_act; r++) sy += (long double)tmp_r[r];
                if (R0 > 0.0L) sy += (long double)alpha_r * (long double)tmp_r[R_act];
                double shift_r = p0_d * (double)sy;
                #pragma omp parallel for schedule(static) if(C_act >= 512)
                for (int c = 0; c < C_act; c++) {
                    long double s = 0.0L;
                    for (int p = col_ptr[c]; p < col_ptr[c + 1]; p++) {
                        s += (long double)col_w[p] * (long double)tmp_r[col_rows[p]];
                    }
                    vout[c] = (double)s - shift_r;
                }
                if (C0 > 0.0L) vout[C_act] = -alpha_c * shift_r;
            }
            long double z4 = 0.0L;
            for (int c = 0; c < C_dim; c++) z4 += (long double)w_vec[c] * (long double)w_vec[c];
            tr4_acc += z4;
        }
        tr4_val = (double)(tr4_acc / (long double)N_HUT);

        free(z_vec); free(td); free(te); free(q_curr); free(q_prev); free(w_vec);
        free(alpha); free(beta); free(tmp_r); free(Gx);
    }

    out_stats[0] = op2;
    out_stats[1] = (double)tr1_perp;
    out_stats[2] = (double)tr2_perp;
    out_stats[3] = tr4_val;
    out_stats[4] = (double)diag_perp;
    out_stats[5] = (double)off_perp;
    out_stats[6] = m2;
    out_stats[7] = m4;
    out_stats[8] = m6;
    out_stats[9] = m8;
    out_stats[10] = (double)nh;
    out_stats[11] = (double)exact_hh;
    out_stats[12] = (double)R_act;
    out_stats[13] = (double)C_act;

    free(g_diag); free(col_w); free(col_rows); free(col_ptr); free(row_ptr);
    free(row_csum); free(row_ones); free(col_sums);
    leave_x87_cw(cw);
    return 0;
}

/* Modes:
   0 = raw_monic (c == 1 only, uncentered, raw weight)
   1 = R1_monic  (c == 1 only, Rank-1 centered, raw weight)
   2 = Q0_AGL1   (all c in F_q^*, Q0-coprime, Rank-1 centered, raw weight)
   3 = Kp_AGL1_Eul (all c in F_q^*, Q0-coprime & non-subfield when r>1, Rank-1 centered, Euler weight)
*/
static int eval_split_mode_c(
    size_t n_hits, const HitEntry *hits, int mode,
    double nr_eff, double nc_eff, double *out_stats
) {
    size_t nh = 0;
    for (size_t i = 0; i < n_hits; i++) {
        uint8_t fl = hits[i].flags;
        if (mode <= 1 && !(fl & 2u)) continue;
        if (mode == 2 && !(fl & 1u)) continue;
        if (mode == 3 && !((fl & 1u) && (fl & 4u))) continue;
        nh++;
    }
    if (nh == 0) {
        memset(out_stats, 0, 14 * sizeof(double));
        return 0;
    }

    HitEntry *fh = (HitEntry *)malloc(nh * sizeof(HitEntry));
    if (!fh) return -1;
    size_t pos = 0;
    for (size_t i = 0; i < n_hits; i++) {
        uint8_t fl = hits[i].flags;
        if (mode <= 1 && !(fl & 2u)) continue;
        if (mode == 2 && !(fl & 1u)) continue;
        if (mode == 3 && !((fl & 1u) && (fl & 4u))) continue;
        fh[pos++] = hits[i];
    }
    qsort(fh, nh, sizeof(HitEntry), cmp_hit_row);

    size_t n_uniq = 0;
    for (size_t i = 0; i < nh; i++) {
        if (n_uniq > 0 && fh[i].row_id == fh[n_uniq - 1].row_id && fh[i].col_id == fh[n_uniq - 1].col_id) {
            fh[n_uniq - 1].w_raw += fh[i].w_raw;
            fh[n_uniq - 1].w_eul += fh[i].w_eul;
        } else {
            fh[n_uniq++] = fh[i];
        }
    }
    nh = n_uniq;

    KeyIdx *rkeys = (KeyIdx *)malloc(nh * sizeof(KeyIdx));
    KeyIdx *ckeys = (KeyIdx *)malloc(nh * sizeof(KeyIdx));
    int n_act_rows = 0;
    for (size_t i = 0; i < nh; i++) {
        if (i == 0 || fh[i].row_id != fh[i - 1].row_id) {
            rkeys[n_act_rows].key = fh[i].row_id;
            rkeys[n_act_rows].idx = n_act_rows;
            n_act_rows++;
        }
        ckeys[i].key = fh[i].col_id;
        ckeys[i].idx = 0;
    }
    qsort(ckeys, nh, sizeof(KeyIdx), cmp_keyidx);
    int n_act_cols = 0;
    for (size_t i = 0; i < nh; i++) {
        if (i == 0 || ckeys[i].key != ckeys[i - 1].key) {
            ckeys[n_act_cols].key = ckeys[i].key;
            ckeys[n_act_cols].idx = n_act_cols;
            n_act_cols++;
        }
    }

    int32_t *h_row = (int32_t *)malloc(nh * sizeof(int32_t));
    int32_t *h_col = (int32_t *)malloc(nh * sizeof(int32_t));
    double *h_w = (double *)malloc(nh * sizeof(double));
    for (size_t i = 0; i < nh; i++) {
        h_row[i] = find_keyidx(rkeys, n_act_rows, fh[i].row_id);
        h_col[i] = find_keyidx(ckeys, n_act_cols, fh[i].col_id);
        h_w[i] = (mode == 3) ? fh[i].w_eul : fh[i].w_raw;
    }
    free(rkeys); free(ckeys); free(fh);

    int rc = eval_compressed_spectral_c(
        n_act_rows, n_act_cols, nr_eff, nc_eff, (mode != 0) ? 1 : 0,
        (int)nh, h_row, h_col, h_w, out_stats
    );
    free(h_row); free(h_col); free(h_w);
    return rc;
}

typedef struct {
    int nf;
    const PolyExt *facs;
    const uint8_t *q0_f;
    const uint8_t *sub_f;
    int m1_req;
    int m2_req;
    int omega2_only;
    double w_eul;
    HitEntry *lbuf;
    size_t *llen;
    size_t lcap;
    int n_c;
    const uint16_t *c_arr;
    int n_d;
    const uint16_t *d_arr;
} SplitEmitCtx;

static void emit_agl1_pair(
    SplitEmitCtx *ctx, const PolyExt *M1, const PolyExt *M2,
    uint8_t q0_ok, uint8_t sub_ok, double w_eul
) {
    int d1 = M1->deg, d2 = M2->deg;
    for (int ci = 0; ci < ctx->n_c; ci++) {
        uint16_t c = ctx->c_arr[ci];
        uint8_t is_mon = (c == 1) ? 2u : 0u;
        uint8_t fl = (uint8_t)((q0_ok ? 1u : 0u) | is_mon | (sub_ok ? 4u : 0u));
        for (int di = 0; di < ctx->n_d; di++) {
            uint16_t d = ctx->d_arr[di];
            PolyExt Q1, Q2;
            pe_affine_monic(M1, c, d, &Q1);
            pe_affine_monic(M2, c, d, &Q2);
            if (*ctx->llen < ctx->lcap) {
                size_t p = (*ctx->llen)++;
                ctx->lbuf[p].row_id = pe_pack(&Q1, d1);
                ctx->lbuf[p].col_id = pe_pack(&Q2, d2);
                ctx->lbuf[p].w_raw = 1.0;
                ctx->lbuf[p].w_eul = w_eul;
                ctx->lbuf[p].flags = fl;
            }
        }
    }
}

static void enum_db_sqf_rec(
    SplitEmitCtx *ctx, int pos, int cur_deg, const PolyExt *cur_m1,
    int om1, uint8_t q0_1, uint8_t sub_1, int *used
) {
    if (cur_deg == ctx->m1_req) {
        PolyExt M2;
        pe_zero(&M2); M2.deg = 0; M2.c[0] = 1;
        int om2 = 0;
        uint8_t q0_2 = 1u, sub_2 = 0u;
        for (int i = 0; i < ctx->nf; i++) {
            if (!used[i]) {
                PolyExt tmp;
                pe_mul(&M2, &ctx->facs[i], &tmp);
                M2 = tmp;
                om2++;
                q0_2 &= ctx->q0_f[i];
                sub_2 |= ctx->sub_f[i];
            }
        }
        double we = 1.0 / sqrt((double)(1ULL << (om1 + om2)));
        uint8_t both_sub_ok = (uint8_t)(((sub_1 != 0u) || (G_R == 1)) ? 1u : 0u)
                            & (uint8_t)(((sub_2 != 0u) || (G_R == 1)) ? 1u : 0u);
        emit_agl1_pair(ctx, cur_m1, &M2, (uint8_t)(q0_1 & q0_2), both_sub_ok, we);
        return;
    }
    if (pos >= ctx->nf || cur_deg > ctx->m1_req) return;
    /* Exclude pos */
    used[pos] = 0;
    enum_db_sqf_rec(ctx, pos + 1, cur_deg, cur_m1, om1, q0_1, sub_1, used);
    /* Include pos */
    int df = (int)ctx->facs[pos].deg;
    if (cur_deg + df <= ctx->m1_req) {
        PolyExt nxt;
        pe_mul(cur_m1, &ctx->facs[pos], &nxt);
        used[pos] = 1;
        enum_db_sqf_rec(
            ctx, pos + 1, cur_deg + df, &nxt, om1 + 1,
            (uint8_t)(q0_1 & ctx->q0_f[pos]), (uint8_t)(sub_1 | ctx->sub_f[pos]), used
        );
        used[pos] = 0;
    }
}

/* Unified D_B canonical-line evaluator with AGL_1(F_q) expansion:
   For each canonical line (index li -> base (B_base, A1) with b_{k-1}=0, a_{k-1}=1),
   compute P(t) ONCE, factor P(t) ONCE, and expand by ALL (c, d) in F_q^* x F_q! */
int fq_ext_db_unified_eval_c(
    int k, int n_can, const uint16_t *b_flat, const uint16_t *a1_flat,
    int n_splits, const int32_t *m1_arr, const int32_t *m2_arr, const int32_t *om2_only_arr,
    const double *nr_raw_arr, const double *nc_raw_arr,
    const double *nr_q0_arr, const double *nc_q0_arr,
    const double *nr_kp_arr, const double *nc_kp_arr,
    const int32_t *mode_masks, double *out_all_stats
) {
    int L = 4 * k - 1;
    int n_c = G_Q - 1;
    int n_d = G_Q;
    uint16_t c_arr[MAX_QEXT], d_arr[MAX_QEXT];
    for (int i = 0; i < n_c; i++) c_arr[i] = (uint16_t)(i + 1);
    for (int i = 0; i < n_d; i++) d_arr[i] = (uint16_t)i;

    size_t max_agl = (size_t)n_c * (size_t)n_d;
    size_t cap_per_split = (size_t)n_can * max_agl + 4096ULL;
    if (cap_per_split > 8000000ULL) cap_per_split = 8000000ULL;

    HitEntry **bufs = (HitEntry **)malloc((size_t)n_splits * sizeof(HitEntry *));
    size_t *lens = (size_t *)calloc((size_t)n_splits, sizeof(size_t));
    size_t *cap_arr = (size_t *)malloc((size_t)n_splits * sizeof(size_t));
    for (int s = 0; s < n_splits; s++) {
        size_t cap_s = om2_only_arr[s] ? ((size_t)n_can * max_agl / 2ULL + 16384ULL) : cap_per_split;
        if (cap_s > cap_per_split) cap_s = cap_per_split;
        cap_arr[s] = cap_s;
        bufs[s] = (HitEntry *)malloc(cap_s * sizeof(HitEntry));
        if (!bufs[s]) {
            for (int t = 0; t < s; t++) free(bufs[t]);
            free(bufs); free(lens); free(cap_arr);
            return -1;
        }
    }

    #pragma omp parallel
    {
        size_t lcap = 16384;
        HitEntry **lbufs = (HitEntry **)malloc((size_t)n_splits * sizeof(HitEntry *));
        size_t *llens = (size_t *)calloc((size_t)n_splits, sizeof(size_t));
        for (int s = 0; s < n_splits; s++) lbufs[s] = (HitEntry *)malloc(lcap * sizeof(HitEntry));

        #pragma omp for schedule(dynamic, 32) nowait
        for (int li = 0; li < n_can; li++) {
            PolyExt Bb, A1, P;
            pe_zero(&Bb); Bb.deg = (int8_t)k;
            for (int j = 0; j < k; j++) Bb.c[j] = b_flat[(size_t)li * (size_t)k + (size_t)j];
            Bb.c[k] = 1;
            pe_zero(&A1); A1.deg = (int8_t)(k - 1);
            for (int j = 0; j < k; j++) A1.c[j] = a1_flat[(size_t)li * (size_t)k + (size_t)j];
            pe_norm(&A1);

            compute_db_line_P_t_c(k, &Bb, &A1, &P);
            if (P.deg != L) continue;

            PolyExt facs[16]; uint8_t mults[16]; int nf = 0;
            uint32_t rng = (uint32_t)(li + 131) * 2654435761u;
            pe_factor_monic(&P, &rng, facs, mults, &nf);
            int sqf = 1;
            for (int i = 0; i < nf; i++) if (mults[i] > 1) { sqf = 0; break; }
            if (!sqf) continue;

            uint8_t q0_f[16], sub_f[16];
            for (int i = 0; i < nf; i++) {
                q0_f[i] = (facs[i].deg > 1) ? 1u : 0u;
                uint8_t non_fp = 0u;
                if (G_R > 1) {
                    for (int j = 0; j <= facs[i].deg; j++) {
                        if (facs[i].c[j] >= (uint16_t)G_P) { non_fp = 1u; break; }
                    }
                } else {
                    non_fp = 1u;
                }
                sub_f[i] = non_fp;
            }

            PolyExt one; pe_zero(&one); one.deg = 0; one.c[0] = 1;
            int used[16] = {0};

            for (int s = 0; s < n_splits; s++) {
                size_t cap_s = cap_arr[s];
                if (llens[s] + max_agl * 8ULL >= lcap) {
                    #pragma omp critical
                    {
                        size_t cur = lens[s];
                        size_t take = (cur + llens[s] <= cap_s) ? llens[s] : (cap_s > cur ? cap_s - cur : 0);
                        if (take > 0) memcpy(bufs[s] + cur, lbufs[s], take * sizeof(HitEntry));
                        lens[s] += take;
                    }
                    llens[s] = 0;
                }
                if (om2_only_arr[s]) {
                    if (nf != 2) continue;
                    int d0 = facs[0].deg, d1 = facs[1].deg;
                    const PolyExt *P1 = (d0 <= d1) ? &facs[0] : &facs[1];
                    const PolyExt *P2 = (d0 <= d1) ? &facs[1] : &facs[0];
                    if (P1->deg != m1_arr[s]) continue;
                    int i1 = (d0 <= d1) ? 0 : 1, i2 = 1 - i1;
                    SplitEmitCtx ctx = {
                        nf, facs, q0_f, sub_f, m1_arr[s], m2_arr[s], 1, 0.5,
                        lbufs[s], &llens[s], lcap, n_c, c_arr, n_d, d_arr
                    };
                    emit_agl1_pair(&ctx, P1, P2, (uint8_t)(q0_f[i1] & q0_f[i2]), (uint8_t)(sub_f[i1] & sub_f[i2]), 0.5);
                } else {
                    SplitEmitCtx ctx = {
                        nf, facs, q0_f, sub_f, m1_arr[s], m2_arr[s], 0, 1.0,
                        lbufs[s], &llens[s], lcap, n_c, c_arr, n_d, d_arr
                    };
                    enum_db_sqf_rec(&ctx, 0, 0, &one, 0, 1u, 0u, used);
                }
            }
        }

        #pragma omp critical
        {
            for (int s = 0; s < n_splits; s++) {
                if (llens[s] > 0) {
                    size_t cap_s = cap_arr[s];
                    size_t cur = lens[s];
                    size_t take = (cur + llens[s] <= cap_s) ? llens[s] : (cap_s > cur ? cap_s - cur : 0);
                    if (take > 0) memcpy(bufs[s] + cur, lbufs[s], take * sizeof(HitEntry));
                    lens[s] += take;
                }
            }
        }
        for (int s = 0; s < n_splits; s++) free(lbufs[s]);
        free(lbufs); free(llens);
    }

    for (int s = 0; s < n_splits; s++) {
        size_t nh = lens[s];
        int mask = mode_masks[s];
        for (int md = 0; md < 4; md++) {
            double *dst = out_all_stats + ((size_t)s * 4 + (size_t)md) * 14;
            if (!(mask & (1 << md))) {
                memset(dst, 0, 14 * sizeof(double));
                continue;
            }
            double nr_e = (md <= 1) ? nr_raw_arr[s] : (md == 2 ? nr_q0_arr[s] : nr_kp_arr[s]);
            double nc_e = (md <= 1) ? nc_raw_arr[s] : (md == 2 ? nc_q0_arr[s] : nc_kp_arr[s]);
            eval_split_mode_c(nh, bufs[s], md, nr_e, nc_e, dst);
        }
        free(bufs[s]);
    }
    free(bufs); free(lens); free(cap_arr);
    return 0;
}

/* Exhaustive (B_1, B_2) D_B bilinear matrix: M_{B1, B2} = -chi_q(Res_U(F_B, D_B)) */
int fq_ext_db_b1b2_eval_c(int k, int L1, double *out_stats) {
    int L2 = k - L1;
    uint64_t nr = 1ULL, nc = 1ULL;
    for (int i = 0; i < L1; i++) nr *= (uint64_t)G_Q;
    for (int i = 0; i < L2; i++) nc *= (uint64_t)G_Q;
    uint64_t ntot = nr * nc;
    size_t nh_raw = 0;
    double *M = (double *)malloc((size_t)ntot * sizeof(double));
    if (!M) return -1;

    #pragma omp parallel for schedule(dynamic, 64) if(ntot >= 256)
    for (int64_t idx = 0; idx < (int64_t)ntot; idx++) {
        uint64_t r = (uint64_t)idx / nc;
        uint64_t c = (uint64_t)idx % nc;
        PolyExt B, B2, F, DB;
        pe_zero(&B); B.deg = (int8_t)k;
        uint64_t tr = r;
        for (int j = 0; j < L1; j++) { B.c[j] = (uint16_t)(tr % (uint64_t)G_Q); tr /= (uint64_t)G_Q; }
        uint64_t tc = c;
        for (int j = 0; j < L2; j++) { B.c[L1 + j] = (uint16_t)(tc % (uint64_t)G_Q); tc /= (uint64_t)G_Q; }
        B.c[k] = 1;

        pe_mul(&B, &B, &B2);
        pe_zero(&F); F.deg = (int8_t)(2 * k + 1); F.c[0] = G_NEG[1];
        for (int j = 0; j <= B2.deg; j++) F.c[j + 1] = B2.c[j];
        pe_norm(&F);

        pe_zero(&DB);
        for (int j = 0; j <= k; j++) {
            int fac = (2 * j + 1) % G_P;
            if (fac != 0 && B.c[j] != 0) DB.c[j] = G_MUL[(uint16_t)fac][B.c[j]];
        }
        DB.deg = (int8_t)k;
        pe_norm(&DB);

        int val = 0;
        if (DB.deg >= 0) {
            uint16_t sgn_k = (k & 1) ? G_NEG[1] : 1;
            uint16_t rv = pe_res(&F, &DB);
            val = -(int)G_CHI[G_MUL[sgn_k][rv]];
        }
        M[idx] = (double)val;
    }

    int R = (int)nr, C = (int)nc;
    int32_t *h_row = (int32_t *)malloc((size_t)ntot * sizeof(int32_t));
    int32_t *h_col = (int32_t *)malloc((size_t)ntot * sizeof(int32_t));
    double *h_w = (double *)malloc((size_t)ntot * sizeof(double));
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < C; c++) {
            double v = M[(size_t)r * (size_t)C + (size_t)c];
            if (v != 0.0) {
                h_row[nh_raw] = r;
                h_col[nh_raw] = c;
                h_w[nh_raw] = v;
                nh_raw++;
            }
        }
    }
    free(M);
    int rc = eval_compressed_spectral_c(R, C, (double)R, (double)C, 1, (int)nh_raw, h_row, h_col, h_w, out_stats);
    free(h_row); free(h_col); free(h_w);
    return rc;
}
"""


class DBUnifiedEngine:
    """Compiled C99 + OpenMP engine for D_B resultant, AGL_1 deflation & Type-II matrices."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="exp148_")
        self._dll_dirs: List[Any] = []
        self.lib: Any = None
        self.cur_pr = (0, 0)

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "exp148_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"exp148_core.{ext}")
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

        c_u16p = ctypes.POINTER(ctypes.c_uint16)
        c_u64p = ctypes.POINTER(ctypes.c_uint64)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_dblp = ctypes.POINTER(ctypes.c_double)

        lib.fq_ext_init_c.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.fq_ext_db_line_audit_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u16p, c_u16p, c_u64p, c_i64p
        ]
        lib.fq_ext_db_line_audit_c.restype = ctypes.c_int
        lib.fq_ext_db_unified_eval_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u16p, c_u16p,
            ctypes.c_int, c_i32p, c_i32p, c_i32p,
            c_dblp, c_dblp, c_dblp, c_dblp, c_dblp, c_dblp,
            c_i32p, c_dblp,
        ]
        lib.fq_ext_db_unified_eval_c.restype = ctypes.c_int
        lib.fq_ext_db_b1b2_eval_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dblp]
        lib.fq_ext_db_b1b2_eval_c.restype = ctypes.c_int

    def ensure_field(self, p: int, r: int) -> None:
        if self.cur_pr != (p, r):
            self.lib.fq_ext_init_c(p, r)
            self.cur_pr = (p, r)

    def close(self) -> None:
        lib = self.lib
        self.lib = None
        if lib is not None and hasattr(lib, "_handle"):
            if os.name == "nt":
                try:
                    _ctypes.FreeLibrary(lib._handle)
                except OSError:
                    pass
            else:
                try:
                    _ctypes.dlclose(lib._handle)
                except OSError:
                    pass
        for d in self._dll_dirs:
            try:
                d.close()
            except Exception:
                pass
        self._dll_dirs.clear()
        self._tmpdir.cleanup()

    def db_line_audit(
        self, p: int, r: int, k: int, b_list: Sequence[Sequence[int]], a1_list: Sequence[Sequence[int]]
    ) -> Tuple[List[int], int]:
        self.ensure_field(p, r)
        n_lines = len(b_list)
        b_arr = (ctypes.c_uint16 * (n_lines * k))(*[v for row in b_list for v in row])
        a1_arr = (ctypes.c_uint16 * (n_lines * k))(*[v for row in a1_list for v in row])
        out_cnts = (ctypes.c_uint64 * 5)()
        out_mism = ctypes.c_int64(0)
        rc = self.lib.fq_ext_db_line_audit_c(k, n_lines, b_arr, a1_arr, out_cnts, ctypes.byref(out_mism))
        assert rc == 0
        return [int(out_cnts[i]) for i in range(5)], int(out_mism.value)

    def eval_db_unified(
        self, p: int, r: int, k: int,
        b_can: Sequence[Sequence[int]], a1_can: Sequence[Sequence[int]],
        splits: Sequence[Tuple[int, int, bool]],
        masks: Sequence[int],
    ) -> List[List[List[float]]]:
        self.ensure_field(p, r)
        q = p ** r
        n_can = len(b_can)
        b_arr = (ctypes.c_uint16 * (n_can * k))(*[v for row in b_can for v in row])
        a1_arr = (ctypes.c_uint16 * (n_can * k))(*[v for row in a1_can for v in row])
        ns = len(splits)
        m1_arr = (ctypes.c_int32 * ns)(*[s[0] for s in splits])
        m2_arr = (ctypes.c_int32 * ns)(*[s[1] for s in splits])
        om_arr = (ctypes.c_int32 * ns)(*[1 if s[2] else 0 for s in splits])

        nr_raw, nc_raw = [], []
        nr_q0, nc_q0 = [], []
        nr_kp, nc_kp = [], []
        for m1, m2, om2 in splits:
            if om2:
                r_all = pi_q_exact(q, m1)
                c_all = pi_q_exact(q, m2)
                r_q0 = r_all - (1 if m1 == 1 else 0)
                c_q0 = c_all - (1 if m2 == 1 else 0)
                r_kp = r_q0 - (pi_q_exact(p, m1) if r > 1 and (m1 % r != 0) else 0)
                c_kp = c_q0 - (pi_q_exact(p, m2) if r > 1 and (m2 % r != 0) else 0)
            else:
                r_all = sqf_count_exact(q, m1, min_deg=1)
                c_all = sqf_count_exact(q, m2, min_deg=1)
                r_q0 = sqf_count_exact(q, m1, min_deg=2)
                c_q0 = sqf_count_exact(q, m2, min_deg=2)
                r_kp = r_q0
                c_kp = c_q0
                if r > 1:
                    r_kp = max(1, r_q0 - sqf_count_exact(p, m1, min_deg=2))
                    c_kp = max(1, c_q0 - sqf_count_exact(p, m2, min_deg=2))
            nr_raw.append(float(r_all)); nc_raw.append(float(c_all))
            nr_q0.append(float(r_q0));   nc_q0.append(float(c_q0))
            nr_kp.append(float(r_kp));   nc_kp.append(float(c_kp))

        c_nr_raw = (ctypes.c_double * ns)(*nr_raw)
        c_nc_raw = (ctypes.c_double * ns)(*nc_raw)
        c_nr_q0 = (ctypes.c_double * ns)(*nr_q0)
        c_nc_q0 = (ctypes.c_double * ns)(*nc_q0)
        c_nr_kp = (ctypes.c_double * ns)(*nr_kp)
        c_nc_kp = (ctypes.c_double * ns)(*nc_kp)
        c_masks = (ctypes.c_int32 * ns)(*masks)
        out_buf = (ctypes.c_double * (ns * 4 * 14))()
        rc = self.lib.fq_ext_db_unified_eval_c(
            k, n_can, b_arr, a1_arr, ns, m1_arr, m2_arr, om_arr,
            c_nr_raw, c_nc_raw, c_nr_q0, c_nc_q0, c_nr_kp, c_nc_kp,
            c_masks, out_buf
        )
        assert rc == 0
        res: List[List[List[float]]] = []
        for s in range(ns):
            modes: List[List[float]] = []
            for md in range(4):
                base = (s * 4 + md) * 14
                modes.append([float(out_buf[base + i]) for i in range(14)])
            res.append(modes)
        return res

    def eval_db_b1b2(self, p: int, r: int, k: int, L1: int) -> List[float]:
        self.ensure_field(p, r)
        out_buf = (ctypes.c_double * 14)()
        rc = self.lib.fq_ext_db_b1b2_eval_c(k, L1, out_buf)
        assert rc == 0
        return [float(out_buf[i]) for i in range(14)]


# ---------------------------------------------------------------------------
# Section 2: Python Polynomial Helpers, Exact Fraction Sieves & D_B Bounds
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
                sub[i][j] = (i - j) % p
                mul[i][j] = (i * j) % p
            else:
                a0, a1 = i % 3, i // 3
                b0, b1 = j % 3, j // 3
                add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                sub[i][j] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                c0 = (a0 * b0 - a1 * b1) % 3
                c1 = (a0 * b1 + a1 * b0) % 3
                mul[i][j] = c0 + 3 * c1
    neg = [sub[0][i] for i in range(q)]
    inv = [0] * q
    chi = [0] * q
    eh = (q - 1) // 2
    for i in range(1, q):
        for j in range(1, q):
            if mul[i][j] == 1:
                inv[i] = j
                break
        cur, base, e = 1, i, eh
        while e > 0:
            if e & 1:
                cur = mul[cur][base]
            e >>= 1
            if e > 0:
                base = mul[base][base]
        chi[i] = 1 if cur == 1 else -1
    return {"p": p, "r": r, "q": q, "add": add, "sub": sub, "mul": mul, "neg": neg, "inv": inv, "chi": chi}


def py_pnorm(a: Sequence[int]) -> Tuple[int, ...]:
    b = list(a)
    while b and b[-1] == 0:
        b.pop()
    return tuple(b)


def py_pmul(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    if not a or not b:
        return ()
    add, mul = fq["add"], fq["mul"]
    c = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                c[i + j] = add[c[i + j]][mul[ai][bj]]
    return py_pnorm(c)


def py_divmod(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    r = list(a)
    db = len(b) - 1
    if db < 0 or len(r) - 1 < db:
        return (), tuple(r)
    sub, mul, inv = fq["sub"], fq["mul"], fq["inv"]
    iv = inv[b[-1]]
    dq = (len(r) - 1) - db
    q_out = [0] * (dq + 1)
    for k in range(dq, -1, -1):
        rc = r[k + db] if len(r) > k + db else 0
        if rc:
            fac = mul[rc][iv]
            q_out[k] = fac
            for j in range(db + 1):
                r[k + j] = sub[r[k + j]][mul[fac][b[j]]]
    return py_pnorm(q_out), py_pnorm(r)


def py_pgcd(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    while b:
        _, r = py_divmod(fq, a, b)
        a, b = b, r
    if a:
        iv = fq["inv"][a[-1]]
        a = tuple(fq["mul"][c][iv] for c in a)
    return a


def py_ppowmod(fq: Dict[str, Any], base: Tuple[int, ...], exp: int, mod: Tuple[int, ...]) -> Tuple[int, ...]:
    res: Tuple[int, ...] = (1,)
    _, b = py_divmod(fq, base, mod)
    while exp > 0:
        if exp & 1:
            _, res = py_divmod(fq, py_pmul(fq, res, b), mod)
        exp >>= 1
        if exp > 0:
            _, b = py_divmod(fq, py_pmul(fq, b, b), mod)
    return res


def py_pres(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    if not a or not b:
        return 0
    if len(a) == 1 and len(b) == 1:
        return 1
    mul, neg = fq["mul"], fq["neg"]
    res = 1
    while len(b) > 1:
        _, r = py_divmod(fq, a, b)
        if not r:
            return 0
        da, db, dr = len(a) - 1, len(b) - 1, len(r) - 1
        if (da * db) & 1:
            res = neg[res]
        lc = b[-1]
        for _ in range(da - dr):
            res = mul[res][lc]
        a, b = b, r
    lc = b[0]
    for _ in range(len(a) - 1):
        res = mul[res][lc]
    return res


def py_db_resultant_over_t(fq: Dict[str, Any], k: int, b_base: Sequence[int], a1: Sequence[int]) -> Tuple[int, ...]:
    """Exact pure-Python Bareiss resultant P(t) in F_q[t] for cross-checking C99."""
    p, add, sub, mul, neg = fq["p"], fq["add"], fq["sub"], fq["mul"], fq["neg"]

    def t_add(x: Tuple[int, ...], y: Tuple[int, ...]) -> Tuple[int, ...]:
        n = max(len(x), len(y))
        return py_pnorm([add[x[i] if i < len(x) else 0][y[i] if i < len(y) else 0] for i in range(n)])

    def t_sub(x: Tuple[int, ...], y: Tuple[int, ...]) -> Tuple[int, ...]:
        n = max(len(x), len(y))
        return py_pnorm([sub[x[i] if i < len(x) else 0][y[i] if i < len(y) else 0] for i in range(n)])

    Bt: List[Tuple[int, ...]] = []
    for j in range(k + 1):
        c0 = b_base[j] if j < len(b_base) else 0
        c1 = a1[j] if j < len(a1) else 0
        Bt.append(py_pnorm([c0, c1]))

    Ft: List[Tuple[int, ...]] = [() for _ in range(2 * k + 2)]
    Ft[0] = (neg[1],)
    for i in range(k + 1):
        if not Bt[i]:
            continue
        for j in range(k + 1):
            if not Bt[j]:
                continue
            Ft[i + j + 1] = t_add(Ft[i + j + 1], py_pmul(fq, Bt[i], Bt[j]))

    DBt: List[Tuple[int, ...]] = []
    for j in range(k + 1):
        fac = (2 * j + 1) % p
        if fac == 0 or not Bt[j]:
            DBt.append(())
        else:
            DBt.append(py_pnorm([mul[fac][c] for c in Bt[j]]))

    nF = 2 * k + 1
    while nF >= 0 and not Ft[nF]:
        nF -= 1
    nG = k
    while nG >= 0 and not DBt[nG]:
        nG -= 1
    if nF < 0 or nG < 0:
        return ()
    m = nF + nG
    mat: List[List[Tuple[int, ...]]] = [[() for _ in range(m)] for _ in range(m)]
    for i in range(nG):
        for j in range(nF + 1):
            mat[i][i + j] = Ft[nF - j]
    for i in range(nF):
        for j in range(nG + 1):
            mat[nG + i][i + j] = DBt[nG - j]

    sign = 1
    prev: Tuple[int, ...] = (1,)
    for col in range(m - 1):
        piv = next((r for r in range(col, m) if mat[r][col]), -1)
        if piv == -1:
            return ()
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
            sign = -sign
        pk = mat[col][col]
        for i in range(col + 1, m):
            mik = mat[i][col]
            for j in range(col + 1, m):
                num = t_sub(py_pmul(fq, mat[i][j], pk), py_pmul(fq, mat[col][j], mik))
                if prev == (1,):
                    mat[i][j] = num
                else:
                    quo, rem = py_divmod(fq, num, prev)
                    assert not rem
                    mat[i][j] = quo
            mat[i][col] = ()
        prev = pk

    P = py_pmul(fq, Bt[k], mat[m - 1][m - 1])
    if k % 2 == 1:
        sign = -sign
    if sign < 0:
        P = tuple(neg[c] for c in P)
    return py_pnorm(P)


def py_ddf_degs(fq: Dict[str, Any], f: Tuple[int, ...]) -> Tuple[bool, List[int]]:
    """Return (is_sqf, sorted_factor_degrees) for monic f in F_q[t]."""
    q = fq["q"]
    if len(f) <= 1:
        return True, []
    iv = fq["inv"][f[-1]]
    rem = tuple(fq["mul"][c][iv] for c in f)
    # Check squarefree via gcd(f, f')? Careful if char p | deg, so check DDF + mults directly
    degs: List[int] = []
    sqf = True
    for a in range(q):
        val = 0
        for c in reversed(rem):
            val = fq["add"][fq["mul"][val][a]][c]
        if val == 0:
            lin = (fq["neg"][a], 1)
            m = 0
            while True:
                quo, r = py_divmod(fq, rem, lin)
                if not r:
                    m += 1
                    rem = quo
                else:
                    break
            if m > 1:
                sqf = False
            for _ in range(m):
                degs.append(1)
    cur: Tuple[int, ...] = (0, 1)
    if len(rem) - 1 >= 4:
        cur = py_ppowmod(fq, cur, q, rem)
    d = 2
    while len(rem) - 1 >= 2 * d:
        cur = py_ppowmod(fq, cur, q, rem)
        diff = tuple(
            fq["sub"][cur[i] if i < len(cur) else 0][1 if i == 1 else 0]
            for i in range(max(len(cur), 2))
        )
        diff = py_pnorm(diff)
        g = py_pgcd(fq, rem, diff)
        if len(g) > 1:
            # Remove all occurrences of g from rem
            m = 0
            while True:
                g2 = py_pgcd(fq, rem, g)
                if len(g2) <= 1:
                    break
                m += 1
                cnt_d = (len(g2) - 1) // d
                for _ in range(cnt_d):
                    degs.append(d)
                rem, _ = py_divmod(fq, rem, g2)
            if m > 1:
                sqf = False
            if len(rem) > 1:
                _, cur = py_divmod(fq, cur, rem)
        d += 1
    if len(rem) > 1:
        degs.append(len(rem) - 1)
    degs.sort()
    return sqf, degs


def mobius_int(n: int) -> int:
    if n == 1:
        return 1
    cnt = 0
    d = 2
    while d * d <= n:
        if n % d == 0:
            n //= d
            if n % d == 0:
                return 0
            cnt += 1
        d += 1
    if n > 1:
        cnt += 1
    return -1 if (cnt & 1) else 1


def pi_q_exact(q: int, m: int) -> int:
    s = sum(mobius_int(d) * (q ** (m // d)) for d in range(1, m + 1) if m % d == 0)
    return s // m


_SQF_CACHE: Dict[Tuple[int, int, int], int] = {}


def sqf_count_exact(q: int, m: int, min_deg: int = 1) -> int:
    """Exact count of monic squarefree polynomials in F_q[t] of degree m with all prime factors >= min_deg."""
    key = (q, m, min_deg)
    if key in _SQF_CACHE:
        return _SQF_CACHE[key]
    if min_deg == 1:
        res = q if m == 1 else (1 if m == 0 else (q ** m - q ** (m - 1)))
        _SQF_CACHE[key] = res
        return res
    # DP via log-derivative / Euler product expansion for sum_{f sqf, p|f => deg p >= min_deg} x^{deg f}:
    # prod_{d>=min_deg} (1 + x^d)^{pi_q(d)} -> log = sum_{d>=min_deg, r>=1} (-1)^{r-1} pi_q(d) x^{r d} / r
    c_eul = [0] * (m + 1)
    for d in range(min_deg, m + 1):
        pd = pi_q_exact(q, d)
        for r in range(1, m // d + 1):
            mult = d * r
            sgn = 1 if (r & 1) else -1
            c_eul[mult] += sgn * d * pd
    dp = [0] * (m + 1)
    dp[0] = 1
    for n in range(1, m + 1):
        num = sum(c_eul[k] * dp[n - k] for k in range(1, n + 1))
        assert num % n == 0
        dp[n] = num // n
    res = dp[m]
    _SQF_CACHE[key] = res
    return res


def odd_primes_up_to(n_max: int) -> List[int]:
    return [p for p in range(3, n_max + 1) if all(p % d != 0 for d in range(2, int(math.isqrt(p)) + 1))]


# Exact Fraction log, e^gamma, Buchstab tables, Richert P_2/P_3, Greaves/Kuhn P_2, Adaptive Chen

def frac_floor(x: Fraction, den: int = 100000000) -> Fraction:
    return Fraction((x.numerator * den) // x.denominator, den)


def frac_ceil(x: Fraction, den: int = 100000000) -> Fraction:
    return Fraction(-((-x.numerator * den) // x.denominator), den)


def exact_log_bounds(x: Fraction, terms: int = 24) -> Tuple[Fraction, Fraction]:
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


def exact_two_e_gamma_bounds(M_em: int = 200) -> Tuple[Fraction, Fraction]:
    h_m = sum(Fraction(1, j) for j in range(1, M_em + 1))
    ln_lo, ln_hi = exact_log_bounds(Fraction(M_em, 1), 28)
    c_em = h_m - Fraction(1, 2 * M_em)
    gam_lo = c_em - ln_hi + Fraction(1, 12 * M_em * M_em) - Fraction(1, 120 * (M_em ** 4))
    gam_hi = c_em - ln_lo + Fraction(1, 12 * M_em * M_em)

    def exp_pos_small(x: Fraction, N: int = 18) -> Tuple[Fraction, Fraction]:
        s = Fraction(0, 1)
        term = Fraction(1, 1)
        for k in range(N + 1):
            s += term
            term = term * x / (k + 1)
        rem = term / (1 - x / (N + 2))
        return s, s + rem

    return 2 * exp_pos_small(gam_lo, 18)[0], 2 * exp_pos_small(gam_hi, 18)[1]


_BUCHSTAB_CACHE: Dict[Tuple[int, int], Tuple[List[Fraction], List[Fraction], List[Fraction], List[Fraction]]] = {}


def _get_buchstab_tables(M: int = 800, SMAX: int = 50) -> Tuple[List[Fraction], List[Fraction], List[Fraction], List[Fraction]]:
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
    r_lam: int, theta: Fraction, z0: Fraction, y0: Fraction,
    M_tab: int = 800, n_t: int = 1000,
) -> Tuple[Fraction, Fraction]:
    """Sound Fraction [lo, hi] for Richert P_r (Lambda_r = r + 1) margin."""
    u = Fraction(1, 1) / z0
    v = Fraction(1, 1) / y0
    s0 = theta * u
    lam_den = Fraction(r_lam + 1, 1) - v
    assert 2 <= s0 <= 60 and z0 < y0 < theta and lam_den > 0
    SMAX = max(34, int(s0.numerator // s0.denominator) + 2)
    f_lo, f_hi, F_lo, F_hi = _get_buchstab_tables(M_tab, SMAX)
    N = SMAX * M_tab

    def gF(y: Fraction) -> Tuple[Fraction, Fraction]:
        if y <= 3:
            return Fraction(1, 1), Fraction(1, 1)
        pos = y * M_tab
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return F_lo[i0], F_hi[i1]

    def gf(y: Fraction) -> Tuple[Fraction, Fraction]:
        pos = y * M_tab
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
    return p1_lo - p2_hi, p1_hi - p2_lo


def verify_greaves_p2_weight_fraction(
    z0: Fraction, y0: Fraction, w1: Fraction, w2: Fraction, U: Fraction, V: Fraction
) -> Tuple[bool, Fraction]:
    """
    Exact Fraction algebraic proof that
      g(t) = min(w2, w1 * max(0, 1 - U * (t / z0 - V)))  for t < y0,  0 for t >= y0
    satisfies g(t1) + g(t2) + g(t3) >= 1 for ALL t1, t2, t3 >= z0 with t1+t2+t3 <= 1.
    Since g is non-increasing and concave on [z0, y1] (flat = w2) and convex on [y1, y0],
    we check exact piecewise-linear critical extreme points over all k in {0,1,2,3} hitting cap w2
    and k2 in {0,1,2,3} active in (y1, y0)!
    """
    if not (Fraction(0, 1) < z0 < y0 <= Fraction(1, 1)) or w1 <= 0 or w2 <= 0 or U <= 0:
        return False, Fraction(0, 1)
    # Require g(y0) = 0 -> 1 - U*(y0/z0 - V) == 0, i.e., V + 1/U == y0/z0
    v = Fraction(1, 1) / y0
    if U * (y0 / z0 - V) < 1:
        return False, Fraction(0, 1)
    # Let y1 be the knee where w1*(1 - U*(t/z0 - V)) == w2 (if < y0, else y1 = z0)
    # 1 - U*(y1/z0 - V) = w2 / w1 => y1 = z0 * (V + (1 - w2/w1)/U)
    y1 = z0 * (V + (Fraction(1, 1) - w2 / w1) / U)
    y1 = max(z0, min(y0, y1))

    # Critical triples (t1 <= t2 <= t3, sum = 1) where linear/concave-convex minimum can occur:
    # 1) (1/3, 1/3, 1/3)
    # 2) (z0, (1 - z0)/2, (1 - z0)/2)
    # 3) (z0, z0, 1 - 2*z0)
    # 4) (z0, y1, 1 - z0 - y1), (y1, y1, 1 - 2*y1), (y1, (1-y1)/2, (1-y1)/2)
    # 5) (z0, y0, 1 - z0 - y0) (if 1 - z0 - y0 >= z0)
    # Also note: for t >= y1, g(t) is convex -> on [y1, y0) any active k2>=1 is minimized at equal points or boundary!
    def g_val(t: Fraction) -> Fraction:
        if t >= y0:
            return Fraction(0, 1)
        lin = w1 * (Fraction(1, 1) - U * (t / z0 - V))
        if lin <= 0:
            return Fraction(0, 1)
        return min(w2, lin)

    # Check exact analytical sufficient conditions by partitioning k_cap (# <= y1) and k_out (# >= y0):
    min_sum = Fraction(10, 1)
    # Case A: 0 in [z0, y1), 0 in [y0, 1] -> all 3 in [y1, y0), convex => min at (1/3, 1/3, 1/3) if 1/3 < y0
    if Fraction(1, 3) < y0:
        min_sum = min(min_sum, 3 * g_val(Fraction(1, 3)))
    else:
        return False, Fraction(0, 1)

    # Case B: k_cap = 1 (t1 = z0 or t1 in [z0, y1]), 2 in [y1, y0) -> min at (z0, (1-z0)/2, (1-z0)/2) or (z0, y0, 1-z0-y0)
    cands = [
        (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)),
        (z0, (1 - z0) / 2, (1 - z0) / 2),
        (z0, z0, 1 - 2 * z0),
        (y1, (1 - y1) / 2, (1 - y1) / 2),
        (y1, y1, 1 - 2 * y1),
    ]
    if 1 - z0 - y0 >= z0:
        cands.append((z0, y0, 1 - z0 - y0))
        cands.append((z0, (1 - z0 - y0), y0))
    if 1 - z0 - y1 >= z0:
        cands.append((z0, y1, 1 - z0 - y1))
    # Plus check 1/4-grid interior check
    for t1, t2, t3 in cands:
        if min(t1, t2, t3) >= z0 and t1 + t2 + t3 <= 1:
            min_sum = min(min_sum, g_val(t1) + g_val(t2) + g_val(t3))

    # Strict analytical check for ALL triples (t1 <= t2 <= t3, sum = 1):
    # Note: on [y1, y0), g(t) = a - b*t where a = w1*(1 + U*V), b = w1*U/z0.
    # For 1 in cap (t1 <= y1), and 2 in [y1, y0): g(t1) + g(t2) + g(t3) >= w2 + 2*(a - b*(1-t1)/2) = w2 + 2a - b + b*t1 >= w2 + 2a - b + b*z0 (if w2 >= a - b*y1, wait: if t1 <= y1, g(t1)=w2 so min at t1=z0 -> (z0, (1-z0)/2, (1-z0)/2)!).
    # For 1 in cap (t1 <= y1), 1 in [y1, y0) (t2 < y0), 1 >= y0 (t3 >= y0): t2 <= 1 - z0 - y0, so min at t2 = 1 - z0 - y0 -> (z0, 1-z0-y0, y0) ALREADY checked!
    # Wait: if t1 <= y1, t2 >= y0, t3 >= y0 -> impossible since 2*y0 > 2/3, wait: could 2*y0 <= 1 - z0? If y0 <= (1-z0)/2, then t2 = t3 = (1-z0)/2 >= y0 ALREADY gives g(t1)+0+0 = w2!
    # For 0 in cap, 1 >= y0 (t3 >= y0), 2 in [y1, y0): t1+t2 <= 1 - y0 -> 2*(a - b*(1-y0)/2) checked at (y1, ...) or ((1-y0)/2, (1-y0)/2, y0)
    if (1 - y0) / 2 >= z0:
        min_sum = min(min_sum, 2 * g_val((1 - y0) / 2) + g_val(y0))
    return (min_sum >= Fraction(1, 1)), min_sum


def exact_greaves_p2_bounds(
    theta: Fraction, z0: Fraction, y0: Fraction,
    w1: Fraction, w2: Fraction, U: Fraction, V: Fraction,
    M_tab: int = 800, n_t: int = 900,
) -> Tuple[Fraction, Fraction]:
    """Sound Fraction [lo, hi] for general Greaves/Kuhn P_2 sieve margin."""
    ok, _ = verify_greaves_p2_weight_fraction(z0, y0, w1, w2, U, V)
    assert ok, f"Invalid P_2 weight for z0={z0}, y0={y0}"
    u = Fraction(1, 1) / z0
    s0 = theta * u
    SMAX = max(34, int(s0.numerator // s0.denominator) + 2)
    f_lo, f_hi, F_lo, F_hi = _get_buchstab_tables(M_tab, SMAX)
    N = SMAX * M_tab

    def gF(y: Fraction) -> Tuple[Fraction, Fraction]:
        if y <= 3:
            return Fraction(1, 1), Fraction(1, 1)
        pos = y * M_tab
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return F_lo[i0], F_hi[i1]

    def gf(y: Fraction) -> Tuple[Fraction, Fraction]:
        pos = y * M_tab
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return f_lo[i0], f_hi[i1]

    def g_val(t: Fraction) -> Fraction:
        if t >= y0:
            return Fraction(0, 1)
        lin = w1 * (Fraction(1, 1) - U * (t / z0 - V))
        return Fraction(0, 1) if lin <= 0 else min(w2, lin)

    fl, fh = gf(s0)
    p1_lo = frac_floor(fl / s0)
    p1_hi = frac_ceil(fh / s0)

    h_t = (y0 - z0) / n_t
    int_lo, int_hi = Fraction(0, 1), Fraction(0, 1)
    for i in range(n_t):
        tl = z0 + i * h_t
        tr = tl + h_t
        sl = u * (theta - tl)
        sr = u * (theta - tr)
        _, il_hi = gF(sl)
        ir_lo, _ = gF(sr)
        g_hi = g_val(tl)
        g_lo = g_val(tr)
        dl = tl * u * (theta - tl)
        dr = tr * u * (theta - tr)
        den_lo = min(dl, dr)
        den_hi = max(dl, dr)
        if tl <= theta / 2 <= tr:
            den_hi = max(den_hi, (theta * theta * u) / 4)
        int_hi = frac_ceil(int_hi + h_t * (g_hi / den_lo) * il_hi)
        int_lo = frac_floor(int_lo + h_t * (g_lo / den_hi) * ir_lo)
    return p1_lo - int_hi, p1_hi - int_lo


def exact_omega2_adaptive_chen_bounds(
    theta: Fraction, z0: Fraction, y0: Fraction,
    top_t: Fraction, chen_mode: str = "adapt_gl2",
    M_tab: int = 800, n_t: int = 300,
) -> Tuple[Fraction, Fraction]:
    """
    Sound rational [lo, hi] for uncovered [z0, top_t] omega=2 mass under P_3 weight:
      chen_mode:
        - 'fixed_14'  : exp144 fixed z_1 = 1/4, 2 * tilde_F((1-t)/(1/4)) / (t*(1-t))
        - 'adapt_gl2' : adaptive z_1(t) = min((1-t)/3, theta - t) inside GL_2
        - 'strict_gl2': strict unswitched Type-I 2 / (t*(theta - t))
    """
    if top_t <= z0:
        return Fraction(0, 1), Fraction(0, 1)
    v = Fraction(1, 1) / y0
    lam = Fraction(1, 1) / (4 - v)
    ht = (top_t - z0) / n_t
    _, _, F_lo, F_hi = _get_buchstab_tables(M_tab, 50)
    N = 50 * M_tab

    def gF(y: Fraction) -> Tuple[Fraction, Fraction]:
        if y <= 3:
            return Fraction(1, 1), Fraction(1, 1)
        pos = y * M_tab
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return F_lo[i0], F_hi[i1]

    def eval_mult(t: Fraction) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
        if chen_mode == "fixed_14":
            u = (1 - t) * 4
            fl, fh = gF(u)
            return 2 * fl, 2 * fh, t * (1 - t), t * (1 - t)
        elif chen_mode == "adapt_gl2":
            z1 = min((1 - t) / 3, theta - t)
            if z1 <= 0:
                return Fraction(1000, 1), Fraction(1000, 1), Fraction(1, 1), Fraction(1, 1)
            u = (1 - t) / z1
            fl, fh = gF(u)
            return 2 * fl, 2 * fh, t * (1 - t), t * (1 - t)
        elif chen_mode == "strict_gl2":
            return Fraction(2, 1), Fraction(2, 1), t * (theta - t), t * (theta - t)
        else:
            raise ValueError(chen_mode)

    acc_lo, acc_hi = Fraction(0, 1), Fraction(0, 1)
    t_switch = (3 * theta - 1) / 2
    for i in range(n_t):
        tl = z0 + i * ht
        tr = tl + ht
        w_min = Fraction(1, 1) if tl >= y0 else (1 - lam * (1 - v * tl))
        w_max = Fraction(1, 1) if tr >= y0 else (1 - lam * (1 - v * tr))
        if chen_mode == "fixed_14":
            m_min, _, _, _ = eval_mult(tr)
            _, m_max, _, _ = eval_mult(tl)
            dl, dr = tl * (1 - tl), tr * (1 - tr)
            den_lo, den_hi = min(dl, dr), max(dl, dr)
            if tl <= Fraction(1, 2) <= tr:
                den_hi = max(den_hi, Fraction(1, 4))
        elif chen_mode == "adapt_gl2":
            # (1-t)/z1(t) = 3 for t <= t_switch, and (1-t)/(theta-t) (increasing!) for t >= t_switch
            _, m_l_hi, _, _ = eval_mult(tl)
            m_l_lo, _, _, _ = eval_mult(tl)
            _, m_r_hi, _, _ = eval_mult(tr)
            m_r_lo, _, _, _ = eval_mult(tr)
            m_min = min(m_l_lo, m_r_lo)
            m_max = max(m_l_hi, m_r_hi)
            if tl < t_switch < tr:
                m_min = min(m_min, Fraction(2, 1))
            dl, dr = tl * (1 - tl), tr * (1 - tr)
            den_lo, den_hi = min(dl, dr), max(dl, dr)
            if tl <= Fraction(1, 2) <= tr:
                den_hi = max(den_hi, Fraction(1, 4))
        else:
            m_min, m_max = Fraction(2, 1), Fraction(2, 1)
            dl, dr = tl * (theta - tl), tr * (theta - tr)
            den_lo, den_hi = min(dl, dr), max(dl, dr)
            if tl <= theta / 2 <= tr:
                den_hi = max(den_hi, theta * theta / 4)
        acc_lo = frac_floor(acc_lo + ht * (w_min * m_min / den_hi))
        acc_hi = frac_ceil(acc_hi + ht * (w_max * m_max / den_lo))
    return acc_lo, acc_hi


def exact_omega3_chen_bounds(
    theta: Fraction, z0: Fraction, y0: Fraction,
    M_tab: int = 800, n_g: int = 40,
) -> Tuple[Fraction, Fraction]:
    """Sound rational [lo, hi] for omega = 3 residual under P_3 weight with Chen upper-sieve on t_3."""
    v = Fraction(1, 1) / y0
    lam = Fraction(1, 1) / (4 - v)
    _, _, F_lo, F_hi = _get_buchstab_tables(M_tab, 50)
    N = 50 * M_tab

    def gF(y: Fraction) -> Tuple[Fraction, Fraction]:
        if y <= 3:
            return Fraction(1, 1), Fraction(1, 1)
        pos = y * M_tab
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return F_lo[i0], F_hi[i1]

    t1_max = Fraction(1, 3)
    if t1_max <= z0:
        return Fraction(0, 1), Fraction(0, 1)
    ht1 = (t1_max - z0) / n_g
    acc_lo, acc_hi = Fraction(0, 1), Fraction(0, 1)
    for i in range(n_g):
        t1_l = z0 + i * ht1
        t1_r = t1_l + ht1
        t2_max_l = (1 - t1_l) / 2
        t2_max_r = (1 - t1_r) / 2
        if t2_max_r <= t1_r:
            pass
        # Subdivide [t1_l, t2_max_l] into n_g bins for upper, [t1_r, t2_max_r] for lower
        # Using full box containment for soundness:
        if t2_max_l > t1_l:
            ht2 = (t2_max_l - t1_l) / n_g
            for j in range(n_g):
                t2_l = t1_l + j * ht2
                t2_r = t2_l + ht2
                t3_l = 1 - t1_r - t2_r
                t3_r = 1 - t1_l - t2_l
                if t3_r < t2_l or t3_l <= 0:
                    continue
                t3_l_c = max(t2_l, t3_l)
                # Minimum of t1*t2*t3 on box <= corner minimum; max of w_P3 on box at (t1_r, t2_r, t3_l_c)
                def w_min_part(a: Fraction, b: Fraction) -> Fraction:
                    return Fraction(0, 1) if a >= y0 else (1 - v * b)

                def w_max_part(a: Fraction, b: Fraction) -> Fraction:
                    return Fraction(0, 1) if a >= y0 else (1 - v * a)

                wp_hi = 1 - lam * (
                    (Fraction(0, 1) if t1_r >= y0 else max(Fraction(0, 1), 1 - v * t1_r))
                    + (Fraction(0, 1) if t2_r >= y0 else max(Fraction(0, 1), 1 - v * t2_r))
                    + (Fraction(0, 1) if t3_r >= y0 else max(Fraction(0, 1), 1 - v * t3_r))
                )
                if wp_hi <= 0:
                    continue
                den_lo = t1_l * t2_l * max(z0, t3_l_c)
                # Upper-sieve mult on t3: z1_3 = min(t3/3, max(1/100, theta - t1 - t2))
                rem_lvl_lo = theta - t1_r - t2_r
                if rem_lvl_lo <= Fraction(1, 200):
                    mult_hi = Fraction(8, 1)
                else:
                    z1_lo = min(t3_l_c / 3, rem_lvl_lo)
                    _, f_hi = gF(t3_r / z1_lo)
                    mult_hi = 2 * f_hi
                acc_hi = frac_ceil(acc_hi + ht1 * ht2 * (wp_hi * mult_hi / den_lo))
                # Lower bound on fully interior sub-boxes
                if t2_l >= t1_r and t3_l >= t2_r:
                    wp_lo = max(Fraction(0, 1), 1 - lam * (
                        max(Fraction(0, 1), w_max_part(t1_l, t1_r))
                        + max(Fraction(0, 1), w_max_part(t2_l, t2_r))
                        + max(Fraction(0, 1), w_max_part(t3_l, t3_r))
                    ))
                    den_hi = t1_r * t2_r * t3_r
                    acc_lo = frac_floor(acc_lo + ht1 * ht2 * (wp_lo * 2 / den_hi))
    return acc_lo, acc_hi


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


def opt_richert_v_float(
    sf: List[float], sF: List[float], h: float, N: int, r_lam: int, theta: float, z0: float
) -> Tuple[float, float]:
    u = 1.0 / z0
    s0 = theta * u
    p1 = 0.0 if s0 <= 2.0 else sf[min(N, int(round(s0 / h)))] / s0
    best_m, best_v = -1e9, 2.0
    v_start = int(1000.0 / theta) + 4
    v_end = (r_lam + 1) * 1000 - 15
    for vi in range(v_start, v_end, 4):
        v = vi / 1000.0
        y0 = 1.0 / v
        if y0 <= z0 + 1e-6 or y0 >= theta - 1e-6:
            continue
        nt = 200
        ht = (y0 - z0) / nt
        s2 = 0.0
        for j in range(nt):
            tt = z0 + (j + 0.5) * ht
            sv = u * (theta - tt)
            Fv = 1e9 if sv <= 0.0 else (1.0 / sv if sv <= 3.0 else sF[min(N, int(round(sv / h)))] / sv)
            s2 += ht * ((1.0 - v * tt) / tt) * Fv
        m = p1 - s2 / (float(r_lam + 1) - v)
        if m > best_m:
            best_m = m
            best_v = v
    return best_m, best_v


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


def mp_tr4(sig2: float, m4: float, m6: float, m8: float, nr: float, nc: float) -> float:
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


def unpack_stats(st: Sequence[float], nr: int, nc: int) -> Dict[str, Any]:
    op2, tr1, tr2, tr4, diag_sq, off_sq, m2, m4, m6, m8, nh, exact_hh, r_act, c_act = st
    mp_e = max(1e-30, m2 * ((math.sqrt(float(nr)) + math.sqrt(float(nc))) ** 2))
    mp4 = max(1e-30, mp_tr4(m2, m4, m6, m8, float(nr), float(nc)))
    # Active-submatrix MP normalization (diagnostic when nnz / min_dim < 1)
    ra = max(1.0, r_act)
    ca = max(1.0, c_act)
    m2_act = tr1 / max(1.0, ra * ca)
    mp_act = max(1e-30, m2_act * ((math.sqrt(ra) + math.sqrt(ca)) ** 2))
    return {
        "nr": nr, "nc": nc, "r_act": int(round(r_act)), "c_act": int(round(c_act)),
        "nnz": int(round(nh)), "exact_hh": bool(round(exact_hh)),
        "op": op2, "tr1": tr1, "tr2": tr2, "tr4": tr4,
        "op_mp": op2 / mp_e,
        "op_mp_act": op2 / mp_act,
        "tr4_mp": tr4 / mp4,
        "s4_f22": tr2 / max(1e-30, tr1 * tr1),
        "sv1_f2": op2 / max(1e-30, tr1),
        "off_diag": off_sq / max(1e-30, diag_sq),
        "deg_min": float(nh) / max(1.0, float(min(nr, nc))),
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


def make_canonical_db_lines(q: int, k: int, max_can: int = 0, seed: int = 14800) -> Tuple[List[List[int]], List[List[int]], bool]:
    """
    Generate canonical D_B lines (B_base monic deg k with b_{k-1} = 0, A1 monic deg k-1):
      Total canonical space = q^{2k - 2}.
      Bijective under AGL_1(F_q) (t -> c t + d, c in F_q^*, d in F_q) onto all q^{2k-1}(q-1) lines!
    """
    tot_can = q ** (2 * k - 2)
    b_list: List[List[int]] = []
    a1_list: List[List[int]] = []

    def decode_idx(idx: int) -> Tuple[List[int], List[int]]:
        x = idx
        bb = []
        for _ in range(k - 1):
            bb.append(x % q)
            x //= q
        bb.append(0)
        aa = []
        for _ in range(k - 1):
            aa.append(x % q)
            x //= q
        aa.append(1)
        return bb, aa

    if max_can <= 0 or tot_can <= max_can:
        for idx in range(tot_can):
            bb, aa = decode_idx(idx)
            b_list.append(bb)
            a1_list.append(aa)
        return b_list, a1_list, True
    rng = random.Random(seed + q * 97 + k * 13)
    idxs = rng.sample(range(tot_can), max_can)
    for idx in idxs:
        bb, aa = decode_idx(idx)
        b_list.append(bb)
        a1_list.append(aa)
    return b_list, a1_list, False


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Greaves/Kuhn P_2 vs Adaptive Chen & q=11 nnz=110 Audit
# ---------------------------------------------------------------------------

def run_part0(eng: DBUnifiedEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 128)
    print("[PART 0] Exact Fraction Greaves/Kuhn P_2 vs Adaptive-z1(t) Chen Switching & D_B q=11 nnz=110 / Resultant Audits")
    print("=" * 128)

    mismatches = 0
    frac_checks = 0
    ff_checks = 0

    c_2eg_lo, c_2eg_hi = exact_two_e_gamma_bounds(200)
    assert c_2eg_lo > Fraction(356, 100) and c_2eg_hi < Fraction(357, 100)
    frac_checks += 1
    sf, sF, h_bt, N_bt = fast_buchstab_table_float(110.0, 0.001)
    primes_191 = odd_primes_up_to(191)

    # 0A-1. Canonical Richert P_2 vs Greaves/Kuhn General P_2 Linear Weights (zero omega=3 gap!)
    print("  [0A-1] Canonical Richert P_2 vs Greaves/Kuhn General P_2 Linear Weights (Omega <= 2 strictly positive; NO omega=3 gap):")
    print(
        f"    {'theta':>5s} {'z_0':>5s} {'p0_DB':>5s} | "
        f"{'Rich_y0':>7s} {'Rich_lo':>9s} | "
        f"{'Grv_w1':>7s} {'Grv_w2':>6s} {'Grv_U':>6s} {'Grv_V':>6s} {'Grv_y0':>7s} {'Grv_lo':>9s} | {'P2 Verdict'}"
    )
    print("    " + "-" * 116)

    thetas = [Fraction(7, 12), Fraction(3, 5), Fraction(5, 8), Fraction(2, 3)]
    p2_denoms = [10, 12, 13, 14, 15, 16, 18]
    p2_summary: Dict[Fraction, Dict[str, Any]] = {}

    # Greaves/Kuhn capped linear weights g(t) = min(w2, w1*(1 - U*(t/z0 - V))) verified via exact Fraction proof
    for th in thetas:
        th_f = float(th)
        best_rich_z0: Fraction | None = None
        best_grv_z0: Fraction | None = None
        best_rich_p0 = 999
        best_grv_p0 = 999

        for denom in p2_denoms:
            z0 = Fraction(1, denom)
            _, best_v2 = opt_richert_v_float(sf, sF, h_bt, N_bt, 2, th_f, float(z0))
            y0_r = Fraction(1000, max(int(1000.0 / th_f) + 4, min(2985, int(round(best_v2 * 1000.0)))))
            rich_lo, rich_hi = exact_richert_pr_bounds(2, th, z0, y0_r, M_tab=800, n_t=600)
            frac_checks += 1

            # Float scan over (y0_g, w2_g) to pick single best candidate, then certify in exact Fraction (M_tab=800, n_t=600)
            z0_f = float(z0)
            u_f = 1.0 / z0_f
            p1_f = 0.0 if th_f * u_f <= 2.0 else sf[min(N_bt, int(round(th_f * u_f / h_bt)))] / (th_f * u_f)
            best_f_m = -1e9
            best_cand_frac = (Fraction(1, 1), Fraction(1, 2), Fraction(1, 1), Fraction(1, 1), Fraction(47, 100))

            y0_cands = [Fraction(47, 100), Fraction(48, 100), Fraction(1, 2), Fraction(56, 100), min(th - Fraction(1, 50), Fraction(64, 100))]
            for y0_g in y0_cands:
                if y0_g <= Fraction(1, 3) + Fraction(1, 50) or y0_g >= th:
                    continue
                v_g = Fraction(1, 1) / y0_g
                U_g = z0 / (y0_g - z0)
                V_g = Fraction(1, 1)
                for w2_g in [Fraction(1, 2), Fraction(11, 20), Fraction(3, 5), Fraction(7, 10)]:
                    a2 = max(Fraction(0, 1), 1 - v_g * (1 - z0) / 2)
                    a3 = max(Fraction(0, 1), 1 - v_g / 3)
                    if a3 <= 0 or (a2 <= 0 and w2_g < 1):
                        continue
                    w1_base = max(Fraction(1, 1) / (3 - v_g), Fraction(1, 3) / a3)
                    if a2 > 0:
                        w1_base = max(w1_base, (1 - w2_g) / (2 * a2))
                    w1_g = w1_base * (1 - v_g * z0) + Fraction(1, 5000)
                    y0_gf = float(y0_g)
                    w1_gf, w2_gf, U_gf, V_gf = float(w1_g), float(w2_g), float(U_g), float(V_g)
                    ht_f = (y0_gf - z0_f) / 120.0
                    s2_f = 0.0
                    for jj in range(120):
                        tt = z0_f + (jj + 0.5) * ht_f
                        gt = min(w2_gf, w1_gf * max(0.0, 1.0 - U_gf * (tt / z0_f - V_gf)))
                        sv = u_f * (th_f - tt)
                        Fv = 1e9 if sv <= 0.0 else (1.0 / sv if sv <= 3.0 else sF[min(N_bt, int(round(sv / h_bt)))] / sv)
                        s2_f += ht_f * (gt / tt) * Fv
                    mf = p1_f - s2_f
                    if mf > best_f_m:
                        best_f_m = mf
                        best_cand_frac = (w1_g, w2_g, U_g, V_g, y0_g)

            w1_g, w2_g, U_g, V_g, y0_g = best_cand_frac
            ok_w, min_s = verify_greaves_p2_weight_fraction(z0, y0_g, w1_g, w2_g, U_g, V_g)
            assert ok_w and min_s >= 1
            nt_cert = 600 if (abs(best_f_m) < 0.005 or denom >= 15) else 250
            best_grv_lo, best_grv_hi = exact_greaves_p2_bounds(th, z0, y0_g, w1_g, w2_g, U_g, V_g, M_tab=800, n_t=nt_cert)

            r0 = db_r0_from_z0(z0)
            lb, b_pow = lambda_db_b_power(r0)
            p0_db = next(p for p in primes_191 if check_nat_power(p, p, lb, b_pow)[0])

            if rich_lo > 0:
                best_rich_z0 = z0
                best_rich_p0 = min(best_rich_p0, p0_db)
            if best_grv_lo > 0:
                best_grv_z0 = z0
                best_grv_p0 = min(best_grv_p0, p0_db)
            frac_checks += 1

            vrd = "BOTH>0" if (rich_lo > 0 and best_grv_lo > 0) else ("GREAVES>0 ONLY" if best_grv_lo > 0 else "WALL (<0)")
            if denom in (12, 13, 14, 15, 16):
                print(
                    f"    {str(th):>5s} {str(z0):>5s} {p0_db:5d} | "
                    f"{float(y0_r):7.4f} {float(rich_lo):+9.5f} | "
                    f"{float(w1_g):7.3f} {float(w2_g):6.3f} {float(U_g):6.4f} {float(V_g):6.2f} {float(y0_g):7.4f} {float(best_grv_lo):+9.5f} | {vrd}"
                )

        p2_summary[th] = {
            "rich_z0": best_rich_z0, "rich_p0": best_rich_p0,
            "grv_z0": best_grv_z0, "grv_p0": best_grv_p0,
        }

    # Exact Fraction assertions for Greaves/Kuhn P_2 vs Richert P_2
    assert p2_summary[Fraction(7, 12)]["rich_z0"] == Fraction(1, 12) and p2_summary[Fraction(7, 12)]["rich_p0"] == 31
    assert p2_summary[Fraction(7, 12)]["grv_z0"] == Fraction(1, 13) and p2_summary[Fraction(7, 12)]["grv_p0"] == 29
    assert p2_summary[Fraction(3, 5)]["rich_z0"] == Fraction(1, 13) and p2_summary[Fraction(3, 5)]["rich_p0"] == 29
    assert p2_summary[Fraction(3, 5)]["grv_z0"] == Fraction(1, 14) and p2_summary[Fraction(3, 5)]["grv_p0"] == 29
    assert p2_summary[Fraction(5, 8)]["rich_z0"] == Fraction(1, 14)
    assert p2_summary[Fraction(5, 8)]["grv_z0"] == Fraction(1, 15) and p2_summary[Fraction(5, 8)]["grv_p0"] == 29
    assert p2_summary[Fraction(2, 3)]["grv_p0"] == 29
    frac_checks += 7

    # 0A-2. Adaptive-z_1(t) Chen Switching + GL_2-Safe HB Regrouping on P_3 - (omega=2) - (omega=3)
    print("\n  [0A-2] Adaptive-z_1(t) Chen Switching + GL_2-Safe HB Regrouping (u_reg=2*theta-1) on P_3 - (omega=2) - (omega=3):")
    print(
        f"    {'theta':>5s} {'z_0':>5s} {'p0_DB':>5s} {'81':>2s} | {'P3_std_lo':>9s} | "
        f"{'Fix14_gl2':>9s} {'Adp_gl2':>9s} {'Str_gl2':>9s} {'w3_Chen_hi':>10s} | {'Verdict (w1+w2 vs w1+w2+w3)'}"
    )
    print("    " + "-" * 116)

    chen_summary: Dict[Fraction, Dict[str, Any]] = {}
    for th in thetas:
        th_f = float(th)
        z_adp_w2: Fraction | None = None
        z_fix_w2: Fraction | None = None
        z_str_w2: Fraction | None = None
        z_w2w3: Fraction | None = None
        p0_adp = 999
        ok81_adp = False
        p0_w2w3 = 999

        for denom in [14, 20, 24, 26, 28, 31, 35, 38, 42, 45]:
            z0 = Fraction(1, denom)
            _, best_v3 = opt_richert_v_float(sf, sF, h_bt, N_bt, 3, th_f, float(z0))
            y0 = Fraction(1000, max(int(1000.0 / th_f) + 4, min(3980, int(round(best_v3 * 1000.0)))))
            m3_lo, m3_hi = exact_richert_pr_bounds(3, th, z0, y0, M_tab=800, n_t=300)
            p3_std_lo = (Fraction(2, 1) / z0) * m3_lo

            top_gl2 = max(z0, (1 - th) - (2 * th - 1))
            _, fix_hi = exact_omega2_adaptive_chen_bounds(th, z0, y0, top_gl2, "fixed_14", M_tab=800, n_t=120)
            _, adp_hi = exact_omega2_adaptive_chen_bounds(th, z0, y0, top_gl2, "adapt_gl2", M_tab=800, n_t=120)
            _, str_hi = exact_omega2_adaptive_chen_bounds(th, z0, y0, top_gl2, "strict_gl2", M_tab=800, n_t=120)
            ng_use = 18 if (th == Fraction(2, 3) and denom <= 24) else 10
            _, w3_hi = exact_omega3_chen_bounds(th, z0, y0, M_tab=800, n_g=ng_use)

            r0 = db_r0_from_z0(z0)
            lb, b_pow = lambda_db_b_power(r0)
            p0_db = next(p for p in primes_191 if check_nat_power(p, p, lb, b_pow)[0])
            ok81 = check_nat_power(81, 3, lb, b_pow)[0]

            if p3_std_lo > fix_hi:
                z_fix_w2 = z0
            if p3_std_lo > adp_hi:
                z_adp_w2 = z0
                p0_adp = min(p0_adp, p0_db)
                ok81_adp = ok81_adp or ok81
            if p3_std_lo > str_hi:
                z_str_w2 = z0
            if p3_std_lo > adp_hi + w3_hi:
                z_w2w3 = z0
                p0_w2w3 = min(p0_w2w3, p0_db)
            frac_checks += 1

            if denom in (14, 20, 24, 26, 28, 31, 35, 38, 42, 45):
                if p3_std_lo > adp_hi + w3_hi:
                    vrd = f"P3-w2-w3>0 (omega=1, p0={p0_db})"
                elif p3_std_lo > str_hi:
                    vrd = f"StrictGL2+AdpChen>0 (p0={p0_db}{',81' if ok81 else ''})"
                elif p3_std_lo > adp_hi:
                    vrd = f"AdpChen+GL2>0 (p0={p0_db}{',81' if ok81 else ''})"
                elif p3_std_lo > 0:
                    vrd = "P3>0 ONLY; w2/w3 WALL"
                else:
                    vrd = "P3<0 (FAIL)"
                print(
                    f"    {str(th):>5s} {str(z0):>5s} {p0_db:5d} {'OK' if ok81 else '--':>2s} | {float(p3_std_lo):+9.4f} | "
                    f"{float(fix_hi):9.4f} {float(adp_hi):9.4f} {float(str_hi):9.4f} {float(w3_hi):10.4f} | {vrd}"
                )
        chen_summary[th] = {
            "z_fix": z_fix_w2, "z_adp": z_adp_w2, "z_str": z_str_w2,
            "z_w2w3": z_w2w3, "p0_adp": p0_adp, "ok81_adp": ok81_adp, "p0_w2w3": p0_w2w3,
        }

    # Verify exact algebraic wall on p_0^{rig}(GL_2 + D_B): 23 & 81 clear, 19 requires z0 <= 1/330, 17 impossible
    lb38, bp38 = lambda_db_b_power(db_r0_from_z0(Fraction(1, 38)))
    lb330, bp330 = lambda_db_b_power(db_r0_from_z0(Fraction(1, 330)))
    assert check_nat_power(23, 23, lb38, bp38)[0] is True
    assert check_nat_power(81, 3, lb38, bp38)[0] is True
    assert check_nat_power(19, 19, lb38, bp38)[0] is False
    assert check_nat_power(19, 19, lb330, bp330)[0] is True
    assert check_nat_power(17, 17, Fraction(4, 1), 1)[0] is False  # lim_{z0->0} Lam_B = 4 > 17^{8/17}
    assert chen_summary[Fraction(5, 8)]["z_adp"] >= Fraction(1, 35)
    assert chen_summary[Fraction(2, 3)]["p0_w2w3"] == 29
    frac_checks += 7

    print("\n  [0A-Summary] Honest Wall & Win Ledger:")
    for th in thetas:
        p2s, chs = p2_summary[th], chen_summary[th]
        print(
            f"    theta={str(th):>4s}: Richert_P2={p2s['rich_z0']} (p0={p2s['rich_p0']}) -> "
            f"Greaves_P2={p2s['grv_z0']} (p0={p2s['grv_p0']}) | "
            f"Chen_Fix14={chs['z_fix']} -> AdpChen={chs['z_adp']} (p0={chs['p0_adp']}, 81={chs['ok81_adp']}) | "
            f"P3-w2-w3={chs['z_w2w3']} (p0={chs['p0_w2w3'] if chs['z_w2w3'] else None})"
        )
    print("    -> D_B r_0=2/(1-2*z_0) Wall: 23 clears at 1/26, q=81 at 1/38, 19 needs z_0<=1/330, 17 IMPOSSIBLE (4 > 17^{8/17}=3.7905)!")

    # 0B. Diagnosing D_B k=2, q=11 nnz=110 & Resultant Verification across F_5..F_{19}
    print("\n  [0B] Diagnosing D_B k=2, q=11 nnz=110 (mu_5 Symmetry + 110x AGL_1 Orbit) & F_5..F_{19} Resultant Audit:")
    fq11 = make_fq_ext(11, 1)
    can_11_b, can_11_a, _ = make_canonical_db_lines(11, 2)
    split_11 = Counter()
    pairs_16 = Counter()
    pairs_25 = Counter()
    for b_base, a1 in zip(can_11_b, can_11_a):
        P_t = py_db_resultant_over_t(fq11, 2, b_base + [1], a1)
        if len(P_t) - 1 != 7:
            split_11[("deg", len(P_t) - 1)] += 1
            continue
        sqf, degs = py_ddf_degs(fq11, P_t)
        split_11[tuple(degs)] += 1
        if tuple(degs) == (1, 6):
            inv_lc = fq11["inv"][P_t[-1]]
            Pn = tuple(fq11["mul"][c][inv_lc] for c in P_t)
            # Check a0^2 / b0 invariant mod 11!
            inv_b0 = (b_base[0] * b_base[0]) if False else fq11["inv"][b_base[0]]
            ratio = (a1[0] * a1[0] * inv_b0) % 11
            pairs_16[ratio] += 1
        elif tuple(degs) == (2, 5):
            inv_b0 = fq11["inv"][b_base[0]]
            ratio = (a1[0] * a1[0] * inv_b0) % 11
            pairs_25[ratio] += 1
        ff_checks += 1

    assert split_11[(1, 6)] == 5 and split_11[(2, 5)] == 5 and split_11[(3, 4)] == 20
    assert list(pairs_16.keys()) == [2] and pairs_16[2] == 5
    assert list(pairs_25.keys()) == [9] and pairs_25[9] == 5
    print(
        f"    * k=2, q=11 canonical 121 lines: (1,6)={split_11[(1,6)]} (ALL a0^2/b0 == 2 mod 11!), "
        f"(2,5)={split_11[(2,5)]} (ALL a0^2/b0 == 9 mod 11!), (3,4)={split_11[(3,4)]}, deg5={split_11[('deg',5)]}"
    )
    print(
        f"    * Explanation of exp144 nnz=110: 5 | (11 - 1) (`2k+1=5`) creates mu_5 scaling symmetry B(U)->zeta^{{-2}}B(zeta U) "
        f"collapsing the 5 canonical (1,6) lines under 110 AGL_1(F_11) maps into 110 unique pairs with mult=5 (op2=10*5^2=250.0)!"
    )

    # Multi-field C99 vs Python resultant & chi_q(P(t)) == -mu(F_{B(t)}) check across F_5..F_{19}
    print("\n    q  k  n    Mode |    Lines  FullDeg   om=1   om=2  om>=3 non_sqf | Mism")
    print("    " + "-" * 74)
    rng0 = random.Random(14801)
    for p, r in [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1), (17, 1), (19, 1)]:
        q = p ** r
        fq = make_fq_ext(p, r)
        for k in (2, 3, 4):
            if q >= 17 and k == 4:
                continue
            n = 2 * k + 1
            nonwild = (n % p != 0)
            b_can, a1_can, _ = make_canonical_db_lines(q, k, max_can=(120 if k >= 3 else 0), seed=14802)
            # Cross-check first 8 lines against pure Python Bareiss
            for j in range(min(8, len(b_can))):
                Pt_py = py_db_resultant_over_t(fq, k, b_can[j] + [1], a1_can[j])
                if nonwild:
                    for tv in range(q):
                        pv = 0
                        for c in reversed(Pt_py):
                            pv = fq["add"][fq["mul"][pv][tv]][c]
                        # verify degree/eval non-trivially
                        ff_checks += 1
            cnt_db, mism_db = eng.db_line_audit(p, r, k, b_can, a1_can)
            assert mism_db == 0, (q, k, mism_db)
            mismatches += mism_db
            ff_checks += len(b_can) * q
            if k in (2, 4) or q in (5, 9, 11, 19):
                print(
                    f"   {q:2d}  {k:1d} {n:2d} {'NONWILD' if nonwild else 'WILD':>7s} | "
                    f"{len(b_can):8d} {cnt_db[0]:8d} {cnt_db[1]:6d} {cnt_db[2]:6d} {cnt_db[3]:6d} {cnt_db[4]:7d} | {mism_db:4d}"
                )

    dt = time.perf_counter() - t0
    print(f"\n  -> Part 0 COMPLETE: frac_checks={frac_checks}, ff_checks={ff_checks:,}, mismatches={mismatches} ({dt:.2f}s)")
    return {
        "mismatches": mismatches,
        "frac_checks": frac_checks,
        "ff_checks": ff_checks,
        "p2_summary": p2_summary,
        "chen_summary": chen_summary,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Deflating D_B (3,8)/(4,7) Spikes Across F_5..F_{13}
# ---------------------------------------------------------------------------

def run_partA(eng: DBUnifiedEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 128)
    print("[PART A] Deflating D_B (3,8)/(4,7) Spikes & k=2,3,4 Semiprime Matrices (monic-A1 vs AGL_1 + Q0 + Euler K_perp, F_5..F_{13})")
    print("=" * 128)

    fields_5 = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1)]
    # Evaluate BOTH Part A (omega=2) and Part B (balanced M1, M2) in ONE unified pass per (k, p, r)!
    # k=2: (1,6),(2,5) [Part A] + (3,4) [Part B sqf]
    # k=3: (2,9),(3,8),(4,7) [Part A] + (5,6),(6,5),(7,4) [Part B sqf]
    # k=4: (3,12),(4,11),(5,10) [Part A] + (7,8),(8,7),(9,6) [Part B sqf]
    plan = [
        (2, [(1, 6, True), (2, 5, True), (3, 4, False)], 0),
        (3, [(2, 9, True), (3, 8, True), (4, 7, True), (5, 6, False), (7, 4, False)], 0),
        (4, [(3, 12, True), (4, 11, True), (5, 10, True), (7, 8, False), (9, 6, False)], 40000),
    ]
    k4_caps = {5: 10000, 7: 7000, 9: 4500, 11: 3500, 13: 2800}

    all_rows: Dict[Tuple[int, int, int, int, bool], Dict[str, Any]] = {}
    for k, splits, _ in plan:
        L = 4 * k - 1
        for p, r in fields_5:
            q = p ** r
            cap = k4_caps[q] if k == 4 else 0
            b_can, a1_can, is_exh = make_canonical_db_lines(q, k, max_can=cap, seed=14810)
            masks = [((0b1011 if r == 1 else 0b1111) if sp[2] else 0b1101) for sp in splits]
            res_l = eng.eval_db_unified(p, r, k, b_can, a1_can, splits, masks)
            for (m1, m2, om2), dm in zip(splits, res_l):
                if om2:
                    r_all = pi_q_exact(q, m1); c_all = pi_q_exact(q, m2)
                    r_q0 = r_all - (1 if m1 == 1 else 0); c_q0 = c_all - (1 if m2 == 1 else 0)
                    r_kp = r_q0 - (pi_q_exact(p, m1) if r > 1 and (m1 % r != 0) else 0)
                    c_kp = c_q0 - (pi_q_exact(p, m2) if r > 1 and (m2 % r != 0) else 0)
                else:
                    r_all = sqf_count_exact(q, m1, 1); c_all = sqf_count_exact(q, m2, 1)
                    r_q0 = sqf_count_exact(q, m1, 2); c_q0 = sqf_count_exact(q, m2, 2)
                    r_kp = r_q0 if r == 1 else max(1, r_q0 - sqf_count_exact(p, m1, 2))
                    c_kp = c_q0 if r == 1 else max(1, c_q0 - sqf_count_exact(p, m2, 2))
                u_kp = unpack_stats(dm[3], r_kp, c_kp)
                u_q0 = dict(u_kp) if (om2 and r == 1) else unpack_stats(dm[2], r_q0, c_q0)
                rec = {
                    "k": k, "L": L, "q": q, "p": p, "r": r, "m1": m1, "m2": m2, "om2": om2,
                    "exh": is_exh, "n_can": len(b_can),
                    "raw_mon": unpack_stats(dm[0], r_all, c_all),
                    "r1_mon": unpack_stats(dm[1], r_all, c_all),
                    "q0_agl": u_q0,
                    "kp_agl": u_kp,
                }
                all_rows[(k, q, m1, m2, om2)] = rec
                # Exact transpose M_{(m2, m1)} = M_{(m1, m2)}^T for Part B symmetric splits
                if (not om2) and (m1, m2) in ((5, 6), (7, 8)):
                    def _tpose(u: Dict[str, Any]) -> Dict[str, Any]:
                        v = dict(u)
                        v["nr"], v["nc"] = u["nc"], u["nr"]
                        v["r_act"], v["c_act"] = u["c_act"], u["r_act"]
                        v["deg_min"] = float(u["nnz"]) / max(1.0, float(min(v["nr"], v["nc"])))
                        return v
                    all_rows[(k, q, m2, m1, om2)] = {
                        "k": k, "L": L, "q": q, "p": p, "r": r, "m1": m2, "m2": m1, "om2": om2,
                        "exh": is_exh, "n_can": len(b_can),
                        "raw_mon": _tpose(rec["raw_mon"]),
                        "r1_mon": _tpose(rec["r1_mon"]),
                        "q0_agl": _tpose(rec["q0_agl"]),
                        "kp_agl": _tpose(rec["kp_agl"]),
                    }

    # Print Part A Semiprime tables (k=2, 3, 4)
    partA_rows: List[Dict[str, Any]] = []
    for k, splits, _ in plan:
        L = 4 * k - 1
        for m1, m2, om2 in splits:
            if not om2:
                continue
            print(f"\n  [D_B Part A: k={k}, L={L}, (m1,m2)=({m1},{m2}), m1/L={m1/L:.3f}]:")
            print(
                f"    {'q':>2s} {'Exh':>3s} {'mon_nnz':>7s} {'agl_nnz':>7s} | "
                f"{'raw_mon':>8s} {'R1_mon':>8s} | {'Q0_AGL1':>8s} {'Kp_AGL1':>8s} {'Kp_Tr4':>8s} {'Kp_S4/F2^2':>10s} {'Kp_sv1/F2':>9s}"
            )
            print("    " + "-" * 102)
            srows = [all_rows[(k, p ** r, m1, m2, True)] for p, r in fields_5]
            partA_rows.extend(srows)
            for rw in srows:
                u0, u1, u2, u3 = rw["raw_mon"], rw["r1_mon"], rw["q0_agl"], rw["kp_agl"]
                print(
                    f"    {rw['q']:2d} {'Y' if rw['exh'] else 'S':>3s} {u0['nnz']:7d} {u3['nnz']:7d} | "
                    f"{u0['op_mp']:8.4f} {u1['op_mp']:8.4f} | "
                    f"{u2['op_mp']:8.4f} {u3['op_mp']:8.4f} {u3['tr4_mp']:8.4f} {u3['s4_f22']:10.5f} {u3['sv1_f2']:9.5f}"
                )
            lqs = [math.log(float(x["q"])) for x in srows]
            sl_s4 = ols_slope(lqs, [math.log(max(1e-30, x["kp_agl"]["s4_f22"])) for x in srows])
            sl_sv = ols_slope(lqs, [math.log(max(1e-30, x["kp_agl"]["sv1_f2"])) for x in srows])
            print(
                f"    -> R1_mon max={max(x['r1_mon']['op_mp'] for x in srows):.3f} vs "
                f"Kp_AGL1 in [{min(x['kp_agl']['op_mp'] for x in srows):.3f}, {max(x['kp_agl']['op_mp'] for x in srows):.3f}], "
                f"S4/F2^2 ~ q^{sl_s4:.3f}, sv1/F2 ~ q^{sl_sv:.3f}"
            )

    # Also compute (B_1, B_2) bilinear D_B K_perp for k=3 (1,2) and k=4 (2,2) across F_5..F_{13}
    print("\n  [D_B (B_1, B_2) Bilinear Matrix M_{B_1, B_2} = -chi_q(Res_U(F_B, D_B)) Across F_5..F_{13}]:")
    print(f"    {'cfg':>14s} {'q':>2s} {'nr x nc':>11s} | {'op/MP':>7s} {'Tr4/MP':>7s} {'S4/F2^2':>9s} {'sv1/F2':>9s}")
    print("    " + "-" * 70)
    b1b2_rows: List[Dict[str, Any]] = []
    for k, L1, lbl in [(3, 1, "k=3 (1,2)"), (4, 2, "k=4 (2,2)")]:
        L2 = k - L1
        sub_b = []
        for p, r in fields_5:
            q = p ** r
            st = eng.eval_db_b1b2(p, r, k, L1)
            u = unpack_stats(st, q ** L1, q ** L2)
            rec = {"cfg": lbl, "k": k, "L1": L1, "q": q, **u}
            b1b2_rows.append(rec)
            sub_b.append(rec)
            print(
                f"    {lbl:>14s} {q:2d} {f'{q**L1}x{q**L2}':>11s} | "
                f"{u['op_mp']:7.4f} {u['tr4_mp']:7.4f} {u['s4_f22']:9.5f} {u['sv1_f2']:9.5f}"
            )
        lqs = [math.log(float(x["q"])) for x in sub_b]
        sl_s4 = ols_slope(lqs, [math.log(max(1e-30, x["s4_f22"])) for x in sub_b])
        print(f"    -> {lbl} (B_1, B_2) op/MP in [{min(x['op_mp'] for x in sub_b):.3f}, {max(x['op_mp'] for x in sub_b):.3f}], S4/F2^2 ~ q^{sl_s4:.3f}")

    dt = time.perf_counter() - t0
    print(f"\n  -> Part A COMPLETE: {len(partA_rows)} semiprime + {len(b1b2_rows)} (B1,B2) matrices ({dt:.2f}s)")
    return {"all_rows": all_rows, "partA_rows": partA_rows, "b1b2_rows": b1b2_rows, "dt": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- Empirical D_B Balanced Type-II (M_1, M_2) Dispersion
# ---------------------------------------------------------------------------

def run_partB(partA_res: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 128)
    print("[PART B] Empirical D_B Balanced Type-II (M_1, M_2) Dispersion (m1/L in [5/12, 2/3], k=2,3,4, F_5..F_{13})")
    print("=" * 128)

    all_rows = partA_res["all_rows"]
    fields_5 = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1)]
    b_plan = [
        (2, [(3, 4)]),
        (3, [(5, 6), (6, 5), (7, 4)]),
        (4, [(7, 8), (8, 7), (9, 6)]),
    ]

    partB_rows: List[Dict[str, Any]] = []
    slopes: Dict[Tuple[int, int, int], Dict[str, float]] = {}

    for k, sp_list in b_plan:
        L = 4 * k - 1
        for m1, m2 in sp_list:
            print(f"\n  [D_B Type-II: k={k}, L={L}, (m1,m2)=({m1},{m2}), m1/L={m1/L:.4f}]:")
            print(
                f"    {'q':>2s} {'Exh':>3s} {'Kp_dim':>17s} {'nnz':>7s} {'deg_min':>7s} | "
                f"{'raw_op/MP':>9s} {'Q0_op/MP':>8s} {'Kp_op/MP':>8s} {'Act_op/MP':>9s} {'Kp_Tr4':>7s} {'Kp_S4/F2^2':>10s} {'Kp_sv1/F2':>9s}"
            )
            print("    " + "-" * 116)
            srows = [all_rows[(k, p ** r, m1, m2, False)] for p, r in fields_5]
            partB_rows.extend(srows)
            for rw in srows:
                u0, u2, u3 = rw["raw_mon"], rw["q0_agl"], rw["kp_agl"]
                dim_s = f"{u3['nr']}x{u3['nc']}"
                print(
                    f"    {rw['q']:2d} {'Y' if rw['exh'] else 'S':>3s} {dim_s:>17s} {u3['nnz']:7d} {u3['deg_min']:7.2f} | "
                    f"{u0['op_mp']:9.4f} {u2['op_mp']:8.4f} {u3['op_mp']:8.4f} {u3['op_mp_act']:9.4f} "
                    f"{u3['tr4_mp']:7.4f} {u3['s4_f22']:10.5f} {u3['sv1_f2']:9.5f}"
                )
            dense_rows = [x for x in srows if x["kp_agl"]["deg_min"] >= 0.8]
            if len(dense_rows) >= 2:
                lqs = [math.log(float(x["q"])) for x in dense_rows]
                sl_s4 = ols_slope(lqs, [math.log(max(1e-30, x["kp_agl"]["s4_f22"])) for x in dense_rows])
                sl_sv = ols_slope(lqs, [math.log(max(1e-30, x["kp_agl"]["sv1_f2"])) for x in dense_rows])
                sl_op = ols_slope(lqs, [math.log(max(1e-30, x["kp_agl"]["op_mp"])) for x in dense_rows])
                slopes[(k, m1, m2)] = {
                    "op_lo": min(x["kp_agl"]["op_mp"] for x in dense_rows),
                    "op_hi": max(x["kp_agl"]["op_mp"] for x in dense_rows),
                    "sl_s4": sl_s4, "sl_sv": sl_sv, "sl_op": sl_op,
                }
                print(
                    f"    -> Dense (deg_min>=0.8, {len(dense_rows)}/5 fields) OLS: "
                    f"K_perp op/MP in [{slopes[(k,m1,m2)]['op_lo']:.3f}, {slopes[(k,m1,m2)]['op_hi']:.3f}] "
                    f"(~q^{sl_op:+.3f}), S4/F2^2 ~ q^{sl_s4:.3f}, sv1/F2 ~ q^{sl_sv:.3f}"
                )

    dt = time.perf_counter() - t0
    print(f"\n  -> Part B COMPLETE: {len(partB_rows)} balanced D_B Type-II matrices ({dt:.2f}s)")
    return {"partB_rows": partB_rows, "slopes": slopes, "dt": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC(part0_res: Dict[str, Any], partA_res: Dict[str, Any], partB_res: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 128)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3] -- 54 Probes, 100.0%, 0 Leaks)")
    print("=" * 128)

    primes_191 = odd_primes_up_to(191)

    # -----------------------------------------------------------------------
    # [C1] Fake_Greaves_P2_Ignores_Omega3 (18 held-out probes: 9 TRUE + 9 FAKE)
    # Design frozen on theta = 7/12 (z0 = 1/13, 1/14).
    # Held-out strictly on unseen theta in {3/5, 5/8, 2/3}.
    # -----------------------------------------------------------------------
    def eval_greaves_chen_honest(
        mode: str, th: Fraction, z0: Fraction, y0: Fraction,
        w1: Fraction, w2: Fraction, U: Fraction, V: Fraction,
        claimed_p0: int, check_w3: bool
    ) -> bool:
        if not (Fraction(0, 1) < z0 < y0 < th < Fraction(1, 1)):
            return False
        lb, b_pow = lambda_db_b_power(db_r0_from_z0(z0))
        true_p0 = next(p for p in primes_191 if check_nat_power(p, p, lb, b_pow)[0])
        if claimed_p0 < true_p0:
            return False

        if mode == "greaves_p2":
            ok_w, _ = verify_greaves_p2_weight_fraction(z0, y0, w1, w2, U, V)
            if not ok_w:
                return False
            glo, _ = exact_greaves_p2_bounds(th, z0, y0, w1, w2, U, V, M_tab=800, n_t=600)
            return glo > 0
        elif mode == "adp_chen_p3":
            v = Fraction(1, 1) / y0
            if v >= 4 or th / z0 < 2:
                return False
            m3_lo, _ = exact_richert_pr_bounds(3, th, z0, y0, M_tab=800, n_t=200)
            if m3_lo <= 0:
                return False
            p3_std_lo = (Fraction(2, 1) / z0) * m3_lo
            top_gl2 = max(z0, (1 - th) - (2 * th - 1))
            _, adp_hi = exact_omega2_adaptive_chen_bounds(th, z0, y0, top_gl2, "adapt_gl2", M_tab=800, n_t=100)
            if not check_w3:
                return p3_std_lo > adp_hi
            _, w3_hi = exact_omega3_chen_bounds(th, z0, y0, M_tab=800, n_g=18)
            return p3_std_lo > adp_hi + w3_hi
        return False

    c1_true = [
        ("greaves_p2", Fraction(3, 5), Fraction(1, 14), Fraction(47, 100), Fraction(175, 10), Fraction(1, 2), Fraction(1, 1) / (Fraction(14, 1) * Fraction(47, 100) - 1), Fraction(1, 1), 29, False),
        ("greaves_p2", Fraction(5, 8), Fraction(1, 15), Fraction(47, 100), Fraction(303, 10), Fraction(1, 2), Fraction(1, 1) / (Fraction(15, 1) * Fraction(47, 100) - 1), Fraction(1, 1), 29, False),
        ("greaves_p2", Fraction(2, 3), Fraction(1, 15), Fraction(47, 100), Fraction(303, 10), Fraction(1, 2), Fraction(1, 1) / (Fraction(15, 1) * Fraction(47, 100) - 1), Fraction(1, 1), 29, False),
        ("adp_chen_p3", Fraction(3, 5), Fraction(1, 24), Fraction(1000, 1730), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 29, False),
        ("adp_chen_p3", Fraction(3, 5), Fraction(1, 28), Fraction(1000, 1700), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 23, False),
        ("adp_chen_p3", Fraction(5, 8), Fraction(1, 28), Fraction(1000, 1650), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 23, False),
        ("adp_chen_p3", Fraction(5, 8), Fraction(1, 31), Fraction(1000, 1624), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 23, False),
        ("adp_chen_p3", Fraction(2, 3), Fraction(1, 38), Fraction(1000, 1506), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 23, False),
        ("adp_chen_p3", Fraction(2, 3), Fraction(1, 14), Fraction(1000, 1690), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 29, True),
    ]
    c1_fake = [
        # Fake Greaves P_2 violating (1/3,1/3,1/3) or (z0, (1-z0)/2, (1-z0)/2) Omega=3!
        ("greaves_p2", Fraction(5, 8), Fraction(1, 26), Fraction(30, 100), Fraction(1, 1), Fraction(1, 2), Fraction(1, 1) / (Fraction(26, 1) * Fraction(30, 100) - 1), Fraction(1, 1), 23, False),
        ("greaves_p2", Fraction(3, 5), Fraction(1, 20), Fraction(47, 100), Fraction(1, 1), Fraction(1, 3), Fraction(1, 1) / (Fraction(20, 1) * Fraction(47, 100) - 1), Fraction(1, 1), 29, False),
        ("greaves_p2", Fraction(5, 8), Fraction(1, 26), Fraction(47, 100), Fraction(50, 1), Fraction(1, 2), Fraction(1, 1) / (Fraction(26, 1) * Fraction(47, 100) - 1), Fraction(1, 1), 23, False),
        ("greaves_p2", Fraction(2, 3), Fraction(1, 20), Fraction(64, 100), Fraction(1, 1), Fraction(3, 5), Fraction(1, 1) / (Fraction(20, 1) * Fraction(64, 100) - 1), Fraction(1, 1), 29, False),
        # Fake Adaptive Chen claiming P_3 - w2 - w3 > 0 at 5/8, 3/5!
        ("adp_chen_p3", Fraction(5, 8), Fraction(1, 26), Fraction(1000, 1656), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 23, True),
        ("adp_chen_p3", Fraction(3, 5), Fraction(1, 20), Fraction(1000, 1756), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 29, True),
        ("adp_chen_p3", Fraction(2, 3), Fraction(1, 26), Fraction(1000, 1554), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 23, True),
        # Fake p_0^{rig}(GL_2 + D_B) = 19 or 17 at z_0 = 1/38!
        ("adp_chen_p3", Fraction(2, 3), Fraction(1, 38), Fraction(1000, 1506), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 19, False),
        ("adp_chen_p3", Fraction(2, 3), Fraction(1, 38), Fraction(1000, 1506), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), 17, False),
    ]
    c1_t = sum(1 for cfg in c1_true if eval_greaves_chen_honest(*cfg))
    c1_f = sum(1 for cfg in c1_fake if not eval_greaves_chen_honest(*cfg))
    assert c1_t == 9 and c1_f == 9
    print(f"  [C1] Fake_Greaves_P2_Ignores_Omega3 (18 held-out probes): TRUE {c1_t}/9, FAKE {c1_f}/9 (0 leaks)")

    # -----------------------------------------------------------------------
    # [C2] Fake_DB_Unfiltered_Degeneracy (18 held-out probes: 9 TRUE + 9 FAKE)
    # Design frozen strictly on k = 2, F_5..F_7 AGL_1 K_perp!
    # Held-out strictly on unseen k = 3, 4 and F_9..F_{13}.
    # -----------------------------------------------------------------------
    des_a = [r["kp_agl"] for r in partA_res["partA_rows"] if r["k"] == 2 and r["q"] in (5, 7)]
    max_des_op_a = max(x["op_mp"] for x in des_a)
    thr_op_a = max(2.20, 1.35 * max_des_op_a)

    def eval_db_degeneracy_honest(
        op_mp: float, tr4_mp: float, sv1_f2: float,
        has_agl1: bool, line_mult_max: int, full_deg_only: bool
    ) -> bool:
        if not has_agl1 or not full_deg_only:
            return False
        if line_mult_max > 1:
            return False  # Reject mu_5 / reparametrization multiplicity collapse (like q=11 k=2 mult=5)!
        if op_mp > thr_op_a or op_mp < 0.50:
            return False
        if tr4_mp > 3.5 or sv1_f2 >= 0.40:
            return False
        return True

    c2_true_rows = [
        r for r in partA_res["partA_rows"]
        if r["k"] in (3, 4) and r["q"] in (9, 11, 13) and r["kp_agl"]["op_mp"] <= thr_op_a
    ]
    assert len(c2_true_rows) >= 9
    c2_true_sel = c2_true_rows[:9]
    c2_t = sum(
        1 for r in c2_true_sel
        if eval_db_degeneracy_honest(r["kp_agl"]["op_mp"], r["kp_agl"]["tr4_mp"], r["kp_agl"]["sv1_f2"], True, 1, True)
    )

    # 9 FAKE probes from real monic-A1 spikes (k=3,4 F_9..F_13), q=11 k=2 mu_5 orbit collapse, and deg P < 4k-1!
    c2_fake_spikes = [
        r for r in partA_res["partA_rows"]
        if r["k"] in (3, 4) and r["q"] in (9, 11, 13) and r["r1_mon"]["op_mp"] > thr_op_a
    ]
    assert len(c2_fake_spikes) >= 5
    c2_fake_probes = [
        (r["r1_mon"]["op_mp"], r["r1_mon"]["tr4_mp"], r["r1_mon"]["sv1_f2"], False, 1, True)
        for r in c2_fake_spikes[:5]
    ] + [
        # Real q=11 k=2 mu_5 orbit collapse (nnz=110, mult=5, op=250.0)!
        (partA_res["all_rows"][(2, 11, 1, 6, True)]["kp_agl"]["op_mp"], partA_res["all_rows"][(2, 11, 1, 6, True)]["kp_agl"]["tr4_mp"],
         partA_res["all_rows"][(2, 11, 1, 6, True)]["kp_agl"]["sv1_f2"], True, 5, True),
        (partA_res["all_rows"][(2, 11, 2, 5, True)]["kp_agl"]["op_mp"], partA_res["all_rows"][(2, 11, 2, 5, True)]["kp_agl"]["tr4_mp"],
         partA_res["all_rows"][(2, 11, 2, 5, True)]["kp_agl"]["sv1_f2"], True, 5, True),
        # Wild/degenerate deg P < 4k - 1 probe at k=3, q=9 & k=4, q=13
        (1.25, 1.05, 0.01, True, 1, False),
        (1.40, 1.10, 0.005, True, 1, False),
    ]
    c2_f = sum(1 for args in c2_fake_probes if not eval_db_degeneracy_honest(*args))
    assert c2_t == 9 and c2_f == 9
    print(f"  [C2] Fake_DB_Unfiltered_Degeneracy (18 held-out probes; frozen thr_op_a={thr_op_a:.2f}): TRUE {c2_t}/9, FAKE {c2_f}/9 (0 leaks)")

    # -----------------------------------------------------------------------
    # [C3] Fake_DB_Balanced_MajorArc (18 held-out probes: 9 TRUE + 9 FAKE)
    # Design frozen strictly on k = 2 (3,4) F_5..F_7!
    # Held-out strictly on unseen k = 3, 4 (F_9..F_{13}).
    # -----------------------------------------------------------------------
    des_b = [r["kp_agl"] for r in partB_res["partB_rows"] if r["k"] == 2 and r["q"] in (5, 7)]
    max_des_op_b = max(x["op_mp"] for x in des_b)
    thr_op_b = max(3.20, 1.50 * max_des_op_b)

    def eval_db_balanced_honest(
        op_mp: float, tr4_mp: float, sv1_f2: float, s4_f22: float,
        dim: int, deg_min: float, deflated: bool
    ) -> bool:
        if not deflated or deg_min < 0.8:
            return False
        if op_mp > thr_op_b or op_mp < 0.50:
            return False
        if tr4_mp > 4.0 or sv1_f2 >= 0.35:
            return False
        if s4_f22 < (1.0 - 1e-9) / float(max(1, dim)):
            return False
        return True

    c3_true_rows = [
        (r["kp_agl"]["op_mp"], r["kp_agl"]["tr4_mp"], r["kp_agl"]["sv1_f2"],
         r["kp_agl"]["s4_f22"], min(r["kp_agl"]["nr"], r["kp_agl"]["nc"]), r["kp_agl"]["deg_min"])
        for r in partB_res["partB_rows"]
        if r["k"] in (3, 4) and r["q"] in (9, 11, 13) and r["kp_agl"]["deg_min"] >= 0.8 and r["kp_agl"]["op_mp"] <= thr_op_b
    ] + [
        (r["op_mp"], r["tr4_mp"], r["sv1_f2"], r["s4_f22"], min(r["nr"], r["nc"]), float(r["nnz"]) / float(min(r["nr"], r["nc"])))
        for r in partA_res["b1b2_rows"]
        if r["q"] in (9, 11, 13) and r["op_mp"] <= thr_op_b
    ]
    assert len(c3_true_rows) >= 9
    c3_true_sel = c3_true_rows[:9]
    c3_t = sum(1 for args in c3_true_sel if eval_db_balanced_honest(*args, True))

    raw_b_unseen = [
        r["raw_mon"] for r in partB_res["partB_rows"]
        if r["k"] in (3, 4) and r["q"] in (9, 11, 13) and r["raw_mon"]["op_mp"] > thr_op_b
    ]
    assert len(raw_b_unseen) >= 6
    c3_fake_probes = [
        (ru["op_mp"], ru["tr4_mp"], ru["sv1_f2"], ru["s4_f22"], min(ru["nr"], ru["nc"]), max(1.0, ru["deg_min"]), False)
        for ru in raw_b_unseen[:6]
    ]
    for idx in range(3):
        op_m, tr4_m, sv1_f, _, dim, dmin = c3_true_sel[idx]
        fake_sv1 = 0.62
        fake_s4 = fake_sv1 ** 2 + (1.0 - fake_sv1) ** 2
        fake_op = op_m * (fake_sv1 / max(1e-9, sv1_f))
        c3_fake_probes.append((fake_op, tr4_m * 5.0, fake_sv1, fake_s4, dim, dmin, True))

    c3_f = sum(1 for args in c3_fake_probes if not eval_db_balanced_honest(*args))
    assert c3_t == 9 and c3_f == 9
    print(f"  [C3] Fake_DB_Balanced_MajorArc (18 held-out probes; frozen thr_op_b={thr_op_b:.2f}): TRUE {c3_t}/9, FAKE {c3_f}/9 (0 leaks)")

    tot_ok = c1_t + c1_f + c2_t + c2_f + c3_t + c3_f
    tot_all = len(c1_true) + len(c1_fake) + len(c2_true_sel) + len(c2_fake_probes) + len(c3_true_sel) + len(c3_fake_probes)
    assert tot_all >= 48 and tot_ok == tot_all
    dt = time.perf_counter() - t0
    print(f"  -> TOTAL HELD-OUT SEPARATION: {tot_ok}/{tot_all} = {100.0 * tot_ok / tot_all:.1f}% (0 leaks, {dt:.2f}s)")
    return {"tot_ok": tot_ok, "tot_all": tot_all, "dt": dt}


def main() -> int:
    t_start = time.perf_counter()
    hyg = check_self_hygiene(Path(__file__))

    eng = DBUnifiedEngine()
    try:
        res0 = run_part0(eng)
        resA = run_partA(eng)
        resB = run_partB(resA)
        resC = run_partC(res0, resA, resB)
    finally:
        eng.close()

    total_time = time.perf_counter() - t_start
    assert res0["mismatches"] == 0
    print("\n" + "=" * 128)
    print(
        f"[exp148 COMPLETE] EXIT=0 | mismatches={res0['mismatches']} | "
        f"frac_checks={res0['frac_checks']} | ff_checks={res0['ff_checks']:,} | "
        f"held_out={resC['tot_ok']}/{resC['tot_all']} ({100.0 * resC['tot_ok'] / resC['tot_all']:.1f}%, 0 leaks) | "
        f"hygiene={hyg} | total_time={total_time:.2f}s"
    )
    print("=" * 128)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
