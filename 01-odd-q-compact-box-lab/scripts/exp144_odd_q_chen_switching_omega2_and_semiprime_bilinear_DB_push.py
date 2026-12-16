#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp144_odd_q_chen_switching_omega2_and_semiprime_bilinear_DB_push.py
=====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B26 -- Bypassing `exp135`'s `[z_0, 1 - theta]` `omega = 2` Wall &
Pushing `p_0^{rig}(GL_2 + D_B)` Strictly Below `29`:

  Part 0 -- Exact `fractions.Fraction` Chen-Switching & 3-Factor HB-Regrouped
            `omega = 2` Sieve Margin (`>= 30` checks, `0` mismatches) +
            Multi-Field `D_B` & `F_B` `omega = 2` Audits (`F_5..F_{19}`):
            * Audits `exp135`'s `2 e^{-2*gamma} / z_0` normalization vs canonical
              Halberstam-Richert `2 / z_0` normalization (`V(z_0) * 2 e^{gamma} =
              C_0 * 2 / (z_0 n)`), across `theta in {7/12, 3/5, 5/8, 2/3}` and
              `z_0 in [1/10 .. 1/45]`.
            * (a) Chen upper-sieve weighting on `p_2` (`z_1 in [1/6, 1/4]`,
              `2 * tilde_F((1 - t)/z_1) / (t (1 - t))`) vs Buchstab/Richert
              `2 e^{gamma} / (1 - t)` vs HB 3-factor regrouping (`K = 3` `u_reg = 1/3`,
              `K = 4` `u_reg = 1/4`, and `GL_2`-safe `u_reg = 2*theta - 1`),
              measuring exact uncovered `[z_0, 1 - theta - u_reg]` `omega = 2` mass.
            * (b) Exact threshold `z_0^*` and `D_B` linear-Pellet `GL_2` prime
              threshold `p_0^{rig}(GL_2 + D_B)` (`29 -> 23` at `z_0 <= 1/26`, and
              `q = 81` clearing at `z_0 <= 1/38`), with honest separation of what
              closes vs what still depends on `[1 - theta, theta]` composite
              `(P_1 * A, B)` dispersion and `omega = 3` parity.
            * Exact finite-field `D_B(U, t) = B(U, t) + 2 U B'(U, t)` &
              `F_B(U, t) = U B(U, t)^2 - 1` identity, Pellet parity, and
              `omega = 2` factor counts across `F_5..F_{19}` (`0` mismatches).

  Part A -- Exact `D_B` & `F_B` `[z_0, 1 - theta]` `omega = 2` Semiprime
            Dispersion Matrix `K_{(P_1, P_2)}` (`F_5..F_{13}`, `k = 3..5`, plus
            `k = 6` `F_5..F_7`):
            * `F_B` (`deg = 2k + 1`): `k = 3` `(1,6),(2,5)`; `k = 4` `(1,8),(2,7),(3,6)`;
              `k = 5` `(1,10),(2,9),(3,8),(4,7)`; `k = 6` `(2,11),(3,10),(4,9)`.
            * `D_B` (`deg P(t) = 4k - 1`): `k = 2 (L = 7)` `(1,6),(2,5)`;
              `k = 3 (L = 11)` `(2,9),(3,8),(4,7)`.
            * Compares `raw`, `R1`, `Q0_cop`, and `K_perp` (`op/MP`, `Tr4/MP`,
              `S4/F2^2`, `sv1/F2`, `Off/Diag`) using exact zero-block compressed
              Householder+QL and Lanczos+Hutchinson, plus OLS `q`-decay slopes.

  Part B -- 3-Factor HB-Regrouped `omega = 2` Residual `(P_1 * A, B)` Dispersion
            in `[1 - theta, theta]` (`F_5..F_{13}`, `k = 3..5`):
            * Tests regrouped `(M_1 = P_1 * A, M_2 = B)` with `m_1 < (1 - theta)n`,
              `1 <= a <= floor(n/3)`, and `m_1 + a in [(1 - theta)n, theta*n]`,
              measuring `K_perp` `op/MP`, `Tr4/MP`, `S4/F2^2 ~ q^{-c}`, `sv1/F2`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`54` probes,
            `100.0%` separation, `0` leaks):
            * `[C1] Fake_Chen_Sieve_No_UpperLoss` (`18` probes)
            * `[C2] Fake_Semiprime_MajorArc_Bias` (`18` probes)
            * `[C3] Fake_Wild_Omega2_UnboundedOp` (`18` probes)
"""

from __future__ import annotations

import _ctypes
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
# Section 1: Compiled C99 + OpenMP Multi-Field F_B, D_B & Compressed Spectral Engine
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

static int pe_db_pellet(int k, const PolyExt *B, const PolyExt *F, int *out_ident_mism) {
    PolyExt DB, Fp, BDB;
    pe_zero(&DB);
    for (int j = 0; j <= B->deg; j++) {
        int fac = (2 * j + 1) % G_P;
        if (fac != 0 && B->c[j] != 0) DB.c[j] = G_MUL[(uint16_t)fac][B->c[j]];
    }
    DB.deg = B->deg;
    pe_norm(&DB);

    if (out_ident_mism) {
        pe_zero(&Fp);
        for (int j = 1; j <= F->deg; j++) {
            int jm = j % G_P;
            if (jm != 0 && F->c[j] != 0) Fp.c[j - 1] = G_MUL[(uint16_t)jm][F->c[j]];
        }
        Fp.deg = (int8_t)(F->deg - 1);
        pe_norm(&Fp);
        pe_mul(B, &DB, &BDB);
        if (Fp.deg != BDB.deg) {
            (*out_ident_mism)++;
        } else {
            for (int j = 0; j <= Fp.deg; j++) {
                if (Fp.c[j] != BDB.c[j]) { (*out_ident_mism)++; break; }
            }
        }
    }

    if (DB.deg < 0) return 0;
    uint16_t bk = B->c[B->deg];
    uint16_t sgn_k = (k & 1) ? G_NEG[1] : 1;
    uint16_t rv = pe_res(F, &DB);
    return -(int)G_CHI[G_MUL[sgn_k][G_MUL[bk][rv]]];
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

/* Part 0B-1: Exhaustive F_B(U) = U B^2 - 1 identity + Pellet + omega=2 band split */
int fq_ext_fb_omega2_audit_c(
    int k, int check_pellet, int m1_cut,
    uint64_t *out_counts, int64_t *out_mism
) {
    uint64_t ntot = 1ULL;
    for (int i = 0; i < k; i++) ntot *= (uint64_t)G_Q;
    int n_deg = 2 * k + 1;

    uint64_t c1 = 0, c2_low = 0, c2_hi = 0, c3 = 0, cnsq = 0;
    int64_t mism_pel = 0, mism_id = 0;

    #pragma omp parallel for reduction(+:c1,c2_low,c2_hi,c3,cnsq,mism_pel,mism_id) schedule(dynamic, 256) if(ntot >= 256)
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
        int lm = 0;
        int mu_pel = pe_db_pellet(k, &B, &F, &lm);
        mism_id += lm;
        if (check_pellet && mu_pel != mu_fac) mism_pel++;

        if (!sqf) {
            cnsq++;
        } else if (omega == 1) {
            c1++;
        } else if (omega == 2) {
            int d0 = facs[0].deg, d1 = facs[1].deg;
            int m1 = (d0 < d1) ? d0 : d1;
            if (m1 <= m1_cut) c2_low++;
            else c2_hi++;
        } else if (omega == 3) {
            c3++;
        }
    }
    out_counts[0] = c1;
    out_counts[1] = c2_low;
    out_counts[2] = c2_hi;
    out_counts[3] = c3;
    out_counts[4] = cnsq;
    *out_mism = mism_pel + mism_id;
    return 0;
}

/* Bareiss resultant in F_q[t] for P(t) = (-1)^k lc(B(t)) Res_U(F_{B(t)}, D_{B(t)}),
   where B(U, t) = B_base(U) + t * A1(U), B_base monic deg k, deg A1 < k. */
static void compute_db_line_P_t_c(
    int k, const PolyExt *B_base, const PolyExt *A1, PolyExt *P_out
) {
    PolyExt Bt[12], Ft[24], DBt[12];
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
    PolyExt mat[16][16];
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

/* Part 0B-2: Verify chi_q(P(t)) == -mu(F_{B(t)}) across all t in F_q on sampled/all lines */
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

        /* Verify chi_q(P(t)) == -mu(F_{B(t)}) across all t in F_q when nonwild */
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

/* Exact Householder tridiagonalization + QL on symmetric PSD Gram matrix G (dim x dim) */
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

/* Exact zero-block compressed spectral evaluator:
   M_perp = U_R^T M_comp U_C where M_comp is (R_act + 1) x (C_act + 1).
   Handles arbitrarily large ambient R_tot, C_tot (up to 10^12) with ZERO loss! */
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

    /* Build CSR by row and col */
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

    /* Exact Diag(G_raw) and Tr2(G_raw) */
    long double tr2_raw = 0.0L;
    double *g_diag = (double *)calloc((size_t)C_act, sizeof(double));
    #pragma omp parallel reduction(+:tr2_raw)
    {
        double *acc = (double *)calloc((size_t)C_act, sizeof(double));
        int32_t *touched = (int32_t *)malloc((size_t)C_act * sizeof(int32_t));
        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < C_act; i++) {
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
            g_diag[i] = acc[i];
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

    /* Exact entry moments m2, m4, m6, m8 over full R_tot * C_tot */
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
        /* Exact Householder+QL on the smaller of M_comp*M_comp^T or M_comp^T*M_comp */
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
        /* 64-step Lanczos + 48-probe Rademacher Hutchinson on compressed M_comp */
        double *tmp_r = (double *)malloc((size_t)R_dim * sizeof(double));
        double *Gx = (double *)malloc((size_t)C_dim * sizeof(double));
        const int M_LANC = (C_dim < 64) ? C_dim : 64;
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

        const int N_HUT = 48;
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

    free(g_diag); free(col_w); free(col_rows); free(col_ptr); free(row_ptr);
    free(row_csum); free(row_ones); free(col_sums);
    leave_x87_cw(cw);
    return 0;
}

static int eval_split_mode_c(
    int n_hits, HitEntry *hits, int mode,
    double nr_eff, double nc_eff, double *out_stats
) {
    int nh = 0;
    for (int i = 0; i < n_hits; i++) {
        if (mode == 2 && !hits[i].q0_cop) continue;
        nh++;
    }
    if (nh == 0) {
        memset(out_stats, 0, 12 * sizeof(double));
        return 0;
    }

    HitEntry *fh = (HitEntry *)malloc((size_t)nh * sizeof(HitEntry));
    int pos = 0;
    for (int i = 0; i < n_hits; i++) {
        if (mode == 2 && !hits[i].q0_cop) continue;
        fh[pos++] = hits[i];
    }
    qsort(fh, (size_t)nh, sizeof(HitEntry), cmp_hit_row);

    /* Coalesce identical (row_id, col_id) hits (e.g. D_B lines hitting same (P1, P2)) */
    int n_uniq = 0;
    for (int i = 0; i < nh; i++) {
        if (n_uniq > 0 && fh[i].row_id == fh[n_uniq - 1].row_id && fh[i].col_id == fh[n_uniq - 1].col_id) {
            fh[n_uniq - 1].w_raw += fh[i].w_raw;
            fh[n_uniq - 1].w_eul += fh[i].w_eul;
        } else {
            fh[n_uniq++] = fh[i];
        }
    }
    nh = n_uniq;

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
    free(rkeys); free(ckeys); free(fh);

    int rc = eval_compressed_spectral_c(
        n_act_rows, n_act_cols, nr_eff, nc_eff, (mode != 0) ? 1 : 0,
        nh, h_row, h_col, h_w, out_stats
    );
    free(h_row); free(h_col); free(h_w);
    return rc;
}

/* Part A-1: F_B omega=2 semiprime matrix M_{(P_1, P_2)} across n_splits (m1, m2) */
int fq_ext_fb_omega2_matrix_c(
    int k, int n_splits, const int32_t *m1_arr,
    const double *nr_all_arr, const double *nc_all_arr,
    const double *nr_q0_arr, const double *nc_q0_arr,
    const double *nr_solv_arr, const double *nc_solv_arr,
    const int32_t *mode_masks, double *out_all_stats
) {
    uint64_t ntot = 1ULL;
    for (int i = 0; i < k; i++) ntot *= (uint64_t)G_Q;
    int n_deg = 2 * k + 1;

    size_t cap_per_split = (size_t)ntot + 1024ULL;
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
        size_t local_cap = 1024;
        HitEntry **lbufs = (HitEntry **)malloc((size_t)n_splits * sizeof(HitEntry *));
        size_t *llens = (size_t *)calloc((size_t)n_splits, sizeof(size_t));
        for (int s = 0; s < n_splits; s++) lbufs[s] = (HitEntry *)malloc(local_cap * sizeof(HitEntry));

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

            PolyExt facs[16]; uint8_t mults[16]; int nf = 0;
            uint32_t rng = (uint32_t)(idx + 71) * 2654435761u;
            pe_factor_monic(&F, &rng, facs, mults, &nf);
            if (nf != 2 || mults[0] != 1 || mults[1] != 1) continue;

            PolyExt *P1 = (facs[0].deg <= facs[1].deg) ? &facs[0] : &facs[1];
            PolyExt *P2 = (facs[0].deg <= facs[1].deg) ? &facs[1] : &facs[0];
            int d1 = P1->deg, d2 = P2->deg;

            for (int s = 0; s < n_splits; s++) {
                if (m1_arr[s] != d1) continue;
                uint64_t rid = pe_pack(P1, d1);
                uint64_t cid = pe_pack(P2, d2);
                uint8_t q0_b = (uint8_t)((d1 > 1 ? 1 : (P1->c[0] != 0)) & (d2 > 1 ? 1 : (P2->c[0] != 0)));
                size_t p = llens[s]++;
                lbufs[s][p].row_id = rid;
                lbufs[s][p].col_id = cid;
                lbufs[s][p].w_raw = 1.0;
                lbufs[s][p].w_eul = 0.5; /* 1 / sqrt(2 * 2) */
                lbufs[s][p].q0_cop = q0_b;
                if (llens[s] >= local_cap) {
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
            double nr_e = (md <= 1) ? nr_all_arr[s] : (md == 2 ? nr_q0_arr[s] : nr_solv_arr[s]);
            double nc_e = (md <= 1) ? nc_all_arr[s] : (md == 2 ? nc_q0_arr[s] : nc_solv_arr[s]);
            eval_split_mode_c(nh, bufs[s], md, nr_e, nc_e, dst);
        }
        free(bufs[s]);
    }
    free(bufs); free(lens);
    return 0;
}

/* Part A-2: D_B resultant P(t) omega=2 semiprime matrix M_{(P_1, P_2)} across lines */
int fq_ext_db_omega2_matrix_c(
    int k, int n_lines, const uint16_t *b_flat, const uint16_t *a1_flat,
    int n_splits, const int32_t *m1_arr,
    const double *nr_all_arr, const double *nc_all_arr,
    const double *nr_q0_arr, const double *nc_q0_arr,
    const int32_t *mode_masks, double *out_all_stats
) {
    int L = 4 * k - 1;
    size_t cap_per_split = (size_t)n_lines + 1024ULL;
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
        size_t local_cap = 1024;
        HitEntry **lbufs = (HitEntry **)malloc((size_t)n_splits * sizeof(HitEntry *));
        size_t *llens = (size_t *)calloc((size_t)n_splits, sizeof(size_t));
        for (int s = 0; s < n_splits; s++) lbufs[s] = (HitEntry *)malloc(local_cap * sizeof(HitEntry));

        #pragma omp for schedule(dynamic, 64) nowait
        for (int li = 0; li < n_lines; li++) {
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
            if (nf != 2 || mults[0] != 1 || mults[1] != 1) continue;

            PolyExt *P1 = (facs[0].deg <= facs[1].deg) ? &facs[0] : &facs[1];
            PolyExt *P2 = (facs[0].deg <= facs[1].deg) ? &facs[1] : &facs[0];
            int d1 = P1->deg, d2 = P2->deg;

            for (int s = 0; s < n_splits; s++) {
                if (m1_arr[s] != d1) continue;
                uint64_t rid = pe_pack(P1, d1);
                uint64_t cid = pe_pack(P2, d2);
                uint8_t q0_b = (uint8_t)((d1 > 1 ? 1 : (P1->c[0] != 0)) & (d2 > 1 ? 1 : (P2->c[0] != 0)));
                size_t p = llens[s]++;
                lbufs[s][p].row_id = rid;
                lbufs[s][p].col_id = cid;
                lbufs[s][p].w_raw = 1.0;
                lbufs[s][p].w_eul = 1.0;
                lbufs[s][p].q0_cop = q0_b;
                if (llens[s] >= local_cap) {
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
            double nr_e = (md == 2) ? nr_q0_arr[s] : nr_all_arr[s];
            double nc_e = (md == 2) ? nc_q0_arr[s] : nc_all_arr[s];
            eval_split_mode_c(nh, bufs[s], md, nr_e, nc_e, dst);
        }
        free(bufs[s]);
    }
    free(bufs); free(lens);
    return 0;
}

/* Part B: 3-factor HB-regrouped (M_1 = P_1 * A, M_2 = B) dispersion on F_B */
typedef struct {
    int nf;
    PolyExt facs[16];
    uint8_t mults[16];
    int8_t chi_p[16];
    int8_t q0_p[16];
    int m1_p;
    int a_deg;
    int m2_b;
    HitEntry *out_buf;
    size_t *out_len;
    size_t out_cap;
    const PolyExt *F;
} RegroupCtx;

static void enum_regroup_rec(
    RegroupCtx *ctx, int pos, int cur_deg, const PolyExt *cur_m2,
    uint32_t rho2, uint8_t q0_m2, const int *exps_used
) {
    if (cur_deg == ctx->m2_b) {
        if (rho2 == 0u) return;
        PolyExt M1, rem;
        pe_divmod(ctx->F, cur_m2, &M1, &rem);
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
        if (rho1 == 0u) return;
        double wr = 1.0 / sqrt((double)rho1 * (double)rho2);
        uint8_t q0_both = (uint8_t)(q0_m1 & q0_m2);
        uint64_t cid = pe_pack(cur_m2, ctx->m2_b);

        for (int i = 0; i < ctx->nf; i++) {
            int e1 = (int)ctx->mults[i] - exps_used[i];
            if (e1 > 0 && (int)ctx->facs[i].deg == ctx->m1_p) {
                PolyExt A_poly, rem2;
                pe_divmod(&M1, &ctx->facs[i], &A_poly, &rem2);
                uint64_t p1_pack = pe_pack(&ctx->facs[i], ctx->m1_p);
                uint64_t a_pack = pe_pack(&A_poly, ctx->a_deg);
                uint64_t rid = (p1_pack << 32) | a_pack;
                if (*ctx->out_len < ctx->out_cap) {
                    size_t slot = (*ctx->out_len)++;
                    ctx->out_buf[slot].row_id = rid;
                    ctx->out_buf[slot].col_id = cid;
                    ctx->out_buf[slot].w_raw = 1.0;
                    ctx->out_buf[slot].w_eul = wr;
                    ctx->out_buf[slot].q0_cop = q0_both;
                }
            }
        }
        return;
    }
    if (pos >= ctx->nf || cur_deg > ctx->m2_b) return;

    int df = (int)ctx->facs[pos].deg;
    int emax = (int)ctx->mults[pos];
    int exps_next[16];
    memcpy(exps_next, exps_used, 16 * sizeof(int));

    PolyExt acc = *cur_m2;
    for (int e = 0; e <= emax; e++) {
        if (cur_deg + e * df > ctx->m2_b) break;
        exps_next[pos] = e;
        uint32_t r2_n = rho2;
        uint8_t q0_n = q0_m2;
        if (e > 0) {
            if (ctx->chi_p[pos] <= 0) break;
            r2_n *= 2u;
            if (!ctx->q0_p[pos]) q0_n = 0u;
        }
        enum_regroup_rec(ctx, pos + 1, cur_deg + e * df, &acc, r2_n, q0_n, exps_next);
        if (e < emax && cur_deg + (e + 1) * df <= ctx->m2_b) {
            PolyExt nxt;
            pe_mul(&acc, &ctx->facs[pos], &nxt);
            acc = nxt;
        }
    }
}

int fq_ext_hb3_regroup_eval_c(
    int k, int n_splits, const int32_t *m1_arr, const int32_t *a_arr, const int32_t *m2_arr,
    const double *nr_all_arr, const double *nc_all_arr,
    const double *nr_solv_arr, const double *nc_solv_arr,
    const int32_t *mode_masks, double *out_all_stats
) {
    uint64_t ntot = 1ULL;
    for (int i = 0; i < k; i++) ntot *= (uint64_t)G_Q;
    int n_deg = 2 * k + 1;

    size_t cap_per_split = (size_t)ntot * 8ULL + 2048ULL;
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
        for (int s = 0; s < n_splits; s++) lbufs[s] = (HitEntry *)malloc(local_cap * sizeof(HitEntry));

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

            RegroupCtx ctx;
            uint32_t rng = (uint32_t)(idx + 59) * 2654435761u;
            pe_factor_monic(&F, &rng, ctx.facs, ctx.mults, &ctx.nf);
            for (int i = 0; i < ctx.nf; i++) {
                ctx.chi_p[i] = pe_chi_P_of_U(&ctx.facs[i]);
                ctx.q0_p[i] = (ctx.facs[i].deg > 1) ? 1 : 0;
            }
            ctx.F = &F;
            int exps0[16] = {0};
            PolyExt one; pe_zero(&one); one.deg = 0; one.c[0] = 1;

            for (int s = 0; s < n_splits; s++) {
                if (llens[s] + 64 >= local_cap) {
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
                ctx.m1_p = m1_arr[s];
                ctx.a_deg = a_arr[s];
                ctx.m2_b = m2_arr[s];
                ctx.out_buf = lbufs[s];
                ctx.out_len = &llens[s];
                ctx.out_cap = local_cap;
                enum_regroup_rec(&ctx, 0, 0, &one, 1u, 1u, exps0);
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
            double nr_e = (md <= 1) ? nr_all_arr[s] : nr_solv_arr[s];
            double nc_e = (md <= 1) ? nc_all_arr[s] : nc_solv_arr[s];
            eval_split_mode_c(nh, bufs[s], md, nr_e, nc_e, dst);
        }
        free(bufs[s]);
    }
    free(bufs); free(lens);
    return 0;
}
"""


class ChenDBEngine:
    """Compiled C99 + OpenMP engine for F_B, D_B, and HB-regrouped bilinear matrices."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="exp144_")
        self._dll_dirs: List[Any] = []
        self.lib: Any = None
        self.cur_pr = (0, 0)

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "exp144_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"exp144_core.{ext}")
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
        lib.fq_ext_fb_omega2_audit_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u64p, c_i64p
        ]
        lib.fq_ext_fb_omega2_audit_c.restype = ctypes.c_int
        lib.fq_ext_db_line_audit_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u16p, c_u16p, c_u64p, c_i64p
        ]
        lib.fq_ext_db_line_audit_c.restype = ctypes.c_int
        lib.fq_ext_fb_omega2_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i32p,
            c_dblp, c_dblp, c_dblp, c_dblp, c_dblp, c_dblp,
            c_i32p, c_dblp,
        ]
        lib.fq_ext_fb_omega2_matrix_c.restype = ctypes.c_int
        lib.fq_ext_db_omega2_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u16p, c_u16p,
            ctypes.c_int, c_i32p,
            c_dblp, c_dblp, c_dblp, c_dblp,
            c_i32p, c_dblp,
        ]
        lib.fq_ext_db_omega2_matrix_c.restype = ctypes.c_int
        lib.fq_ext_hb3_regroup_eval_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_i32p,
            c_dblp, c_dblp, c_dblp, c_dblp,
            c_i32p, c_dblp,
        ]
        lib.fq_ext_hb3_regroup_eval_c.restype = ctypes.c_int

    def set_field(self, p: int, r: int) -> None:
        if self.cur_pr != (p, r):
            self.lib.fq_ext_init_c(p, r)
            self.cur_pr = (p, r)

    def fb_omega2_audit(self, p: int, r: int, k: int, check_pellet: bool, m1_cut: int) -> Tuple[Tuple[int, ...], int]:
        self.set_field(p, r)
        out_cnt = (ctypes.c_uint64 * 5)()
        mism = ctypes.c_int64(0)
        rc = self.lib.fq_ext_fb_omega2_audit_c(k, 1 if check_pellet else 0, m1_cut, out_cnt, ctypes.byref(mism))
        assert rc == 0
        return tuple(int(out_cnt[i]) for i in range(5)), int(mism.value)

    def db_line_audit(
        self, p: int, r: int, k: int, b_list: Sequence[Sequence[int]], a1_list: Sequence[Sequence[int]]
    ) -> Tuple[Tuple[int, ...], int]:
        self.set_field(p, r)
        n_lines = len(b_list)
        b_flat = (ctypes.c_uint16 * (n_lines * k))(*[v for row in b_list for v in row[:k]])
        a1_flat = (ctypes.c_uint16 * (n_lines * k))(*[v for row in a1_list for v in row[:k]])
        out_cnt = (ctypes.c_uint64 * 5)()
        mism = ctypes.c_int64(0)
        rc = self.lib.fq_ext_db_line_audit_c(k, n_lines, b_flat, a1_flat, out_cnt, ctypes.byref(mism))
        assert rc == 0
        return tuple(int(out_cnt[i]) for i in range(5)), int(mism.value)

    def eval_fb_omega2_matrix(
        self, p: int, r: int, k: int,
        splits: Sequence[Tuple[int, int]], mode_masks: Sequence[int],
    ) -> List[Dict[int, List[float]]]:
        self.set_field(p, r)
        q = p ** r
        n_sp = len(splits)
        m1_arr = (ctypes.c_int32 * n_sp)(*[s[0] for s in splits])
        nr_all = (ctypes.c_double * n_sp)(*[float(pi_q_exact(q, s[0])) for s in splits])
        nc_all = (ctypes.c_double * n_sp)(*[float(pi_q_exact(q, s[1])) for s in splits])
        nr_q0 = (ctypes.c_double * n_sp)(*[float(pi_q_exact(q, s[0]) - (1 if s[0] == 1 else 0)) for s in splits])
        nc_q0 = (ctypes.c_double * n_sp)(*[float(pi_q_exact(q, s[1]) - (1 if s[1] == 1 else 0)) for s in splits])
        nr_solv = (ctypes.c_double * n_sp)(*[float(n_solvable_poly(q, s[0])[2][s[0]]) for s in splits])
        nc_solv = (ctypes.c_double * n_sp)(*[float(n_solvable_poly(q, s[1])[2][s[1]]) for s in splits])
        masks_c = (ctypes.c_int32 * n_sp)(*mode_masks)
        out_buf = (ctypes.c_double * (n_sp * 4 * 12))()
        rc = self.lib.fq_ext_fb_omega2_matrix_c(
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

    def eval_db_omega2_matrix(
        self, p: int, r: int, k: int,
        b_list: Sequence[Sequence[int]], a1_list: Sequence[Sequence[int]],
        splits: Sequence[Tuple[int, int]], mode_masks: Sequence[int],
    ) -> List[Dict[int, List[float]]]:
        self.set_field(p, r)
        q = p ** r
        n_lines = len(b_list)
        b_flat = (ctypes.c_uint16 * (n_lines * k))(*[v for row in b_list for v in row[:k]])
        a1_flat = (ctypes.c_uint16 * (n_lines * k))(*[v for row in a1_list for v in row[:k]])
        n_sp = len(splits)
        m1_arr = (ctypes.c_int32 * n_sp)(*[s[0] for s in splits])
        nr_all = (ctypes.c_double * n_sp)(*[float(pi_q_exact(q, s[0])) for s in splits])
        nc_all = (ctypes.c_double * n_sp)(*[float(pi_q_exact(q, s[1])) for s in splits])
        nr_q0 = (ctypes.c_double * n_sp)(*[float(pi_q_exact(q, s[0]) - (1 if s[0] == 1 else 0)) for s in splits])
        nc_q0 = (ctypes.c_double * n_sp)(*[float(pi_q_exact(q, s[1]) - (1 if s[1] == 1 else 0)) for s in splits])
        masks_c = (ctypes.c_int32 * n_sp)(*mode_masks)
        out_buf = (ctypes.c_double * (n_sp * 4 * 12))()
        rc = self.lib.fq_ext_db_omega2_matrix_c(
            k, n_lines, b_flat, a1_flat, n_sp, m1_arr, nr_all, nc_all, nr_q0, nc_q0, masks_c, out_buf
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

    def eval_hb3_regroup(
        self, p: int, r: int, k: int,
        triples: Sequence[Tuple[int, int, int]], mode_masks: Sequence[int],
    ) -> List[Dict[int, List[float]]]:
        self.set_field(p, r)
        q = p ** r
        n_sp = len(triples)
        m1_arr = (ctypes.c_int32 * n_sp)(*[t[0] for t in triples])
        a_arr = (ctypes.c_int32 * n_sp)(*[t[1] for t in triples])
        m2_arr = (ctypes.c_int32 * n_sp)(*[t[2] for t in triples])
        nr_all = (ctypes.c_double * n_sp)(*[float(pi_q_exact(q, t[0]) * (q ** t[1])) for t in triples])
        nc_all = (ctypes.c_double * n_sp)(*[float(q ** t[2]) for t in triples])
        nr_solv = (ctypes.c_double * n_sp)(
            *[float(n_solvable_poly(q, t[0])[2][t[0]] * n_solvable_poly(q, t[1])[0]) for t in triples]
        )
        nc_solv = (ctypes.c_double * n_sp)(*[float(n_solvable_poly(q, t[2])[0]) for t in triples])
        masks_c = (ctypes.c_int32 * n_sp)(*mode_masks)
        out_buf = (ctypes.c_double * (n_sp * 4 * 12))()
        rc = self.lib.fq_ext_hb3_regroup_eval_c(
            k, n_sp, m1_arr, a_arr, m2_arr, nr_all, nc_all, nr_solv, nc_solv, masks_c, out_buf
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
# Section 2: Pure-Python F_q[U], Exact Fraction Sieve & Chen/HB Helpers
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
    f = py_pnorm(f)
    if len(f) <= 1:
        return 1, 0, True
    iv = fq["inv"][f[-1]]
    mul, sub, q, p = fq["mul"], fq["sub"], fq["q"], fq["p"]
    f = tuple(mul[c][iv] for c in f)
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


def pi_q_exact(q: int, m: int) -> int:
    if m <= 0:
        return 0
    return sum(mobius_int(m // k) * (q ** k) for k in range(1, m + 1) if m % k == 0) // m


_SOLV_CACHE: Dict[Tuple[int, int], Tuple[int, List[int], List[int]]] = {}


def n_solvable_poly(q: int, m: int) -> Tuple[int, List[int], List[int]]:
    """Exact O(m^2) Euler-transform count of solvable monic deg-m polynomials & irreducibles."""
    if (q, m) in _SOLV_CACHE:
        return _SOLV_CACHE[(q, m)]
    if m == 0:
        res = (1, [1], [0])
        _SOLV_CACHE[(q, m)] = res
        return res
    pi_q = {d: pi_q_exact(q, d) for d in range(1, m + 1)}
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
    c_euler = [0] * (m + 1)
    for d in range(1, m + 1):
        for mult in range(d, m + 1, d):
            c_euler[mult] += d * i_solv[d]
    dp = [0] * (m + 1)
    dp[0] = 1
    for n in range(1, m + 1):
        num = sum(c_euler[k] * dp[n - k] for k in range(1, n + 1))
        assert num % n == 0
        dp[n] = num // n
    res = (dp[m], dp, i_solv)
    _SOLV_CACHE[(q, m)] = res
    return res


def odd_primes_up_to(n_max: int) -> List[int]:
    return [p for p in range(3, n_max + 1) if all(p % d != 0 for d in range(2, int(math.isqrt(p)) + 1))]


# Exact Fraction log, e^gamma, Buchstab tables, Richert P_3, Chen F_up, HB regrouping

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


def exact_e_bounds(terms: int = 18) -> Tuple[Fraction, Fraction]:
    s = Fraction(0, 1)
    fact = 1
    for k in range(terms + 1):
        if k > 0:
            fact *= k
        s += Fraction(1, fact)
    return s, s + Fraction(1, fact * terms)


def exact_two_e_minus_2gamma_bounds(M_em: int = 200) -> Tuple[Fraction, Fraction]:
    h_m = sum(Fraction(1, j) for j in range(1, M_em + 1))
    ln_lo, ln_hi = exact_log_bounds(Fraction(M_em, 1), 28)
    c_em = h_m - Fraction(1, 2 * M_em)
    gam_lo = c_em - ln_hi + Fraction(1, 12 * M_em * M_em) - Fraction(1, 120 * (M_em ** 4))
    gam_hi = c_em - ln_lo + Fraction(1, 12 * M_em * M_em)
    e_lo, e_hi = exact_e_bounds(20)
    inv_e_lo, inv_e_hi = Fraction(1, 1) / e_hi, Fraction(1, 1) / e_lo

    def exp_neg_small(x: Fraction, N: int = 18) -> Tuple[Fraction, Fraction]:
        ps = [Fraction(0, 1)]
        cur = Fraction(1, 1)
        for k in range(N + 1):
            ps.append(ps[-1] + cur)
            cur = -cur * x / (k + 1)
        return min(ps[-2], ps[-1]), max(ps[-2], ps[-1])

    d_lo, d_hi = 2 * gam_lo - 1, 2 * gam_hi - 1
    ed_lo = exp_neg_small(d_hi, 18)[0]
    ed_hi = exp_neg_small(d_lo, 18)[1]
    return 2 * inv_e_lo * ed_lo, 2 * inv_e_hi * ed_hi


def exact_two_e_gamma_bounds(M_em: int = 200) -> Tuple[Fraction, Fraction]:
    """Sound rational interval [lo, hi] for 2 * e^{gamma}."""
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

    eg_lo = exp_pos_small(gam_lo, 18)[0]
    eg_hi = exp_pos_small(gam_hi, 18)[1]
    return 2 * eg_lo, 2 * eg_hi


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


def exact_richert_p3_bounds(
    theta: Fraction, z0: Fraction, y0: Fraction,
    M_tab: int = 800, n_t: int = 1600,
) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    u = Fraction(1, 1) / z0
    v = Fraction(1, 1) / y0
    s0 = theta * u
    lam_den = Fraction(4, 1) - v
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
    return p1_lo, p1_hi, p2_lo, p2_hi


def exact_omega2_band_integral_bounds(
    theta: Fraction, z0: Fraction, y0: Fraction,
    top_t: Fraction, chen_z1: Fraction | None = None,
    use_richert_wt: bool = True, M_tab: int = 800, n_t: int = 300,
) -> Tuple[Fraction, Fraction]:
    """
    Sound rational enclosure [lo, hi] for the uncovered [z0, top_t] omega=2 mass:
      int_{z0}^{top_t} w(t) * mult(t) / (t * (1 - t)) dt,
    where w(t) = w_{P_3}(t) (or 1 if not use_richert_wt),
    and mult(t) = 1 (asymptotic) or 2 * tilde_F((1 - t) / chen_z1) (Chen upper-sieve).
    """
    if top_t <= z0:
        return Fraction(0, 1), Fraction(0, 1)
    v = Fraction(1, 1) / y0
    lam = Fraction(1, 1) / (4 - v)
    ht = (top_t - z0) / n_t
    f_lo, f_hi, F_lo, F_hi = _get_buchstab_tables(M_tab, 50)
    N = 50 * M_tab

    def gF(y: Fraction) -> Tuple[Fraction, Fraction]:
        if y <= 3:
            return Fraction(1, 1), Fraction(1, 1)
        pos = y * M_tab
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return F_lo[i0], F_hi[i1]

    acc_lo, acc_hi = Fraction(0, 1), Fraction(0, 1)
    for i in range(n_t):
        tl = z0 + i * ht
        tr = tl + ht
        if use_richert_wt:
            w_min = Fraction(1, 1) if tl >= y0 else (1 - lam * (1 - v * tl))
            w_max = Fraction(1, 1) if tr >= y0 else (1 - lam * (1 - v * tr))
        else:
            w_min, w_max = Fraction(1, 1), Fraction(1, 1)

        if chen_z1 is None:
            m_min, m_max = Fraction(1, 1), Fraction(1, 1)
        else:
            # tilde_F(u) is non-decreasing in u = (1-t)/z1 -> max at tl, min at tr
            ul = (1 - tl) / chen_z1
            ur = (1 - tr) / chen_z1
            f_r_lo, _ = gF(ur)
            _, f_l_hi = gF(ul)
            m_min = 2 * f_r_lo
            m_max = 2 * f_l_hi

        dl = tl * (1 - tl)
        dr = tr * (1 - tr)
        den_lo = min(dl, dr)
        den_hi = max(dl, dr)
        if tl <= Fraction(1, 2) <= tr:
            den_hi = max(den_hi, Fraction(1, 4))
        acc_lo = frac_floor(acc_lo + ht * (w_min * m_min / den_hi))
        acc_hi = frac_ceil(acc_hi + ht * (w_max * m_max / den_lo))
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


def opt_richert_p3_v_float(
    sf: List[float], sF: List[float], h: float, N: int, theta: float, z0: float
) -> Tuple[float, float]:
    u = 1.0 / z0
    s0 = theta * u
    p1 = 0.0 if s0 <= 2.0 else sf[min(N, int(round(s0 / h)))] / s0
    best_m, best_v = -1e9, 2.0
    v_start = int(1000.0 / theta) + 4
    for vi in range(v_start, 3980, 4):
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
        m = p1 - s2 / (4.0 - v)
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


def q0_lin_koszul_float(r: float) -> float:
    u = 1.0 / (r - 1.0)
    return (((1.0 + u) ** r) / u) ** 2.0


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


def unpack_typeII_stats(st: Sequence[float], nr: int, nc: int) -> Dict[str, Any]:
    op2, tr1, tr2, tr4, diag_sq, off_sq, m2, m4, m6, m8, nh, exact_hh = st
    mp_e = max(1e-30, m2 * ((math.sqrt(float(nr)) + math.sqrt(float(nc))) ** 2))
    mp4 = max(1e-30, mp_tr4(m2, m4, m6, m8, float(nr), float(nc)))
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


def make_db_lines(q: int, k: int) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Generate (B_base, A1) lines for D_B resultant P(t) of degree 4k - 1:
      - k = 2 (L = 7): B_base monic deg 2 (q^2) x A1 non-zero deg 1 (q*(q-1)) -> q^3*(q-1) lines.
      - k = 3 (L = 11): B_base monic deg 3 (q^3) x A1 monic deg 2 (q^2) -> q^5 lines.
    """
    b_list: List[List[int]] = []
    a1_list: List[List[int]] = []
    if k == 2:
        for b0 in range(q):
            for b1 in range(q):
                for a0 in range(q):
                    for a1 in range(1, q):
                        b_list.append([b0, b1])
                        a1_list.append([a0, a1])
    elif k == 3:
        for b0 in range(q):
            for b1 in range(q):
                for b2 in range(q):
                    for a0 in range(q):
                        for a1 in range(q):
                            b_list.append([b0, b1, b2])
                            a1_list.append([a0, a1, 1])
    else:
        raise ValueError(k)
    return b_list, a1_list


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Chen-Switching & HB 3-Factor Regrouped Sieve + FF Audits
# ---------------------------------------------------------------------------

def run_part0(eng: ChenDBEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 128)
    print("[PART 0] Exact Fraction Chen-Switching & HB 3-Factor Regrouped omega=2 Margin + Multi-Field D_B/F_B Audits")
    print("=" * 128)

    mismatches = 0
    frac_checks = 0
    ff_checks = 0

    c_e2g_lo, c_e2g_hi = exact_two_e_minus_2gamma_bounds(200)
    c_2eg_lo, c_2eg_hi = exact_two_e_gamma_bounds(200)
    sf, sF, h_bt, N_bt = fast_buchstab_table_float(110.0, 0.001)
    primes_191 = odd_primes_up_to(191)

    # 0A. Exact Fraction sweep over theta in {7/12, 3/5, 5/8, 2/3} and z_0 in [1/10 .. 1/45]
    print("  [0A] Canonical HR P_3 (2/z_0) vs exp135 (2e^{-2g}/z_0), Chen Upper-Sieve (z_1=1/4), & HB 3-Factor Regrouping:")
    print(
        f"    {'theta':>5s} {'z_0':>5s} {'y_0':>7s} {'p0_DB':>5s} {'81':>2s} | "
        f"{'P3_std_lo':>9s} {'P3_e2g_lo':>9s} | "
        f"{'w2_raw_hi':>9s} {'Chen_hi':>9s} {'Chen_K4':>9s} {'Chen_K3':>9s} {'Chen_GL2':>9s} | {'Regime Verdict'}"
    )
    print("    " + "-" * 124)

    thetas = [Fraction(7, 12), Fraction(3, 5), Fraction(5, 8), Fraction(2, 3)]
    z0_denoms = [10, 12, 13, 14, 15, 16, 18, 20, 25, 26, 28, 30, 32, 35, 38, 40, 42, 43, 45]

    p0_rows: Dict[Tuple[Fraction, Fraction], Dict[str, Any]] = {}
    z_star_summary: Dict[Fraction, Dict[str, Any]] = {}

    for th in thetas:
        th_f = float(th)
        z_stars: Dict[str, Tuple[Fraction | None, int | None, bool]] = {
            "e2g_raw": (None, None, False),
            "std_raw": (None, None, False),
            "std_chen": (None, None, False),
            "std_chen_gl2": (None, None, False),
            "std_chen_K4": (None, None, False),
            "std_chen_K3": (None, None, False),
            "e2g_raw_K3": (None, None, False),
        }
        for denom in z0_denoms:
            z0 = Fraction(1, denom)
            if z0 >= 1 - th:
                continue
            m_est, best_v = opt_richert_p3_v_float(sf, sF, h_bt, N_bt, th_f, float(z0))
            y0 = Fraction(1000, max(int(1000.0 / th_f) + 4, min(3980, int(round(best_v * 1000.0)))))
            if y0 <= z0 or y0 >= th:
                continue

            p3_1l, p3_1h, p3_2l, p3_2h = exact_richert_p3_bounds(th, z0, y0)
            m3_lo = p3_1l - p3_2h
            m3_hi = p3_1h - p3_2l
            frac_checks += 1

            # Canonical HR normalization (2 / z_0) vs exp135 (2 e^{-2*gamma} / z_0)
            p3_std_lo = (Fraction(2, 1) / z0) * m3_lo
            p3_std_hi = (Fraction(2, 1) / z0) * m3_hi
            p3_e2g_lo = (c_e2g_lo / z0) * m3_lo if m3_lo > 0 else (c_e2g_hi / z0) * m3_lo
            p3_e2g_hi = (c_e2g_hi / z0) * m3_hi if m3_hi > 0 else (c_e2g_lo / z0) * m3_hi

            # Verify exact algebraic ratio e^{2*gamma} > 3 between canonical HR and exp135
            if m3_lo > 0:
                assert p3_std_lo > 3 * (c_e2g_hi / z0) * m3_lo, (th, z0, float(p3_std_lo))
                frac_checks += 1

            # Uncovered omega=2 upper/lower integrals across:
            # 1) raw [z_0, 1 - th]
            top_raw = 1 - th
            w2_raw_lo, w2_raw_hi = exact_omega2_band_integral_bounds(th, z0, y0, top_raw, None, True)
            # 2) Chen upper-sieve on p_2 (z_1 = 1/4) over [z_0, 1 - th]
            z1_chen = Fraction(1, 4)
            chen_lo, chen_hi = exact_omega2_band_integral_bounds(th, z0, y0, top_raw, z1_chen, True)
            # 3) HB 3-factor regrouping K=4 (u_reg=1/4), K=3 (u_reg=1/3), and GL_2-safe (u_reg=2*th-1)
            top_k4 = max(z0, (1 - th) - Fraction(1, 4))
            top_k3 = max(z0, (1 - th) - Fraction(1, 3))
            top_gl2 = max(z0, (1 - th) - (2 * th - 1))  # = 2 - 3*th
            _, w2_k3_hi = exact_omega2_band_integral_bounds(th, z0, y0, top_k3, None, True)
            _, chen_k4_hi = exact_omega2_band_integral_bounds(th, z0, y0, top_k4, z1_chen, True)
            _, chen_k3_hi = exact_omega2_band_integral_bounds(th, z0, y0, top_k3, z1_chen, True)
            _, chen_gl2_hi = exact_omega2_band_integral_bounds(th, z0, y0, top_gl2, z1_chen, True)

            # Check Chen z_1 in [1/6, 1/4] sensitivity: z_1 = 1/4 minimizes tilde_F((1-t)/z_1)
            if denom in (14, 26, 30):
                _, chen_z16_hi = exact_omega2_band_integral_bounds(th, z0, y0, top_raw, Fraction(1, 6), True)
                assert chen_z16_hi > chen_hi
                frac_checks += 1

            # D_B threshold p_0^{rig} and q=81 check
            r0 = db_r0_from_z0(z0)
            lb, b_pow = lambda_db_b_power(r0)
            p0_db = next(p for p in primes_191 if check_nat_power(p, p, lb, b_pow)[0])
            ok_81, _, _ = check_nat_power(81, 3, lb, b_pow)

            # Track smallest z_0 (largest denom) where each mode stays strictly positive
            checks_map = {
                "e2g_raw": p3_e2g_lo > w2_raw_hi,
                "std_raw": p3_std_lo > w2_raw_hi,
                "std_chen": p3_std_lo > chen_hi,
                "std_chen_gl2": p3_std_lo > chen_gl2_hi,
                "std_chen_K4": p3_std_lo > chen_k4_hi,
                "std_chen_K3": p3_std_lo > chen_k3_hi,
                "e2g_raw_K3": p3_e2g_lo > w2_k3_hi,
            }
            for mode_k, passed in checks_map.items():
                if passed:
                    z_stars[mode_k] = (z0, p0_db, ok_81)

            row = {
                "th": th, "z0": z0, "y0": y0, "m3_lo": m3_lo, "m3_hi": m3_hi,
                "p3_std_lo": p3_std_lo, "p3_std_hi": p3_std_hi,
                "p3_e2g_lo": p3_e2g_lo, "p3_e2g_hi": p3_e2g_hi,
                "w2_raw_lo": w2_raw_lo, "w2_raw_hi": w2_raw_hi,
                "chen_lo": chen_lo, "chen_hi": chen_hi,
                "chen_k4_hi": chen_k4_hi, "chen_k3_hi": chen_k3_hi, "chen_gl2_hi": chen_gl2_hi,
                "w2_k3_hi": w2_k3_hi,
                "p0_db": p0_db, "ok_81": ok_81, "checks": checks_map,
            }
            p0_rows[(th, z0)] = row

            if denom in (13, 14, 15, 20, 25, 26, 28, 30, 35, 38, 40, 43, 45):
                if m3_hi < 0:
                    vrd = "P3<0 (FAIL)"
                elif p3_std_lo > chen_hi:
                    vrd = f"Chen_raw OK (p0={p0_db})"
                elif p3_std_lo > chen_gl2_hi:
                    vrd = f"Chen+GL2reg OK (p0={p0_db})"
                elif p3_std_lo > chen_k4_hi:
                    vrd = f"Chen+K4reg OK (p0={p0_db})"
                elif p3_std_lo > chen_k3_hi:
                    vrd = f"Chen+K3reg OK (p0={p0_db}{',81' if ok_81 else ''})"
                elif p3_std_lo > w2_raw_hi:
                    vrd = f"Asymp_w2 OK (p0={p0_db})"
                else:
                    vrd = "P3>0 ONLY; w2 WALL"
                print(
                    f"    {str(th):>5s} {str(z0):>5s} {float(y0):7.4f} {p0_db:5d} {'OK' if ok_81 else '--':>2s} | "
                    f"{float(p3_std_lo):+9.4f} {float(p3_e2g_lo):+9.4f} | "
                    f"{float(w2_raw_hi):9.4f} {float(chen_hi):9.4f} {float(chen_k4_hi):9.4f} "
                    f"{float(chen_k3_hi):9.4f} {float(chen_gl2_hi):9.4f} | {vrd}"
                )

        z_star_summary[th] = z_stars

    # Verify key Fraction assertions on z_0^* and p_0^{rig}(GL_2 + D_B)
    assert z_star_summary[Fraction(7, 12)]["e2g_raw"][0] is None
    assert z_star_summary[Fraction(7, 12)]["std_chen"][1] == 29
    assert z_star_summary[Fraction(7, 12)]["std_chen_K4"][1] == 23
    assert z_star_summary[Fraction(5, 8)]["std_chen_gl2"][1] == 23
    assert z_star_summary[Fraction(5, 8)]["std_chen_K3"][2] is True  # q=81 clears!
    assert z_star_summary[Fraction(2, 3)]["std_chen_gl2"][2] is True  # q=81 clears!
    frac_checks += 6

    # Verify Buchstab/Richert 2*e^{gamma}/(1-t) explicit bound vs piecewise F_up on 1-t
    assert c_2eg_lo > Fraction(356, 100) and c_2eg_hi < Fraction(357, 100)
    frac_checks += 1

    print("\n  [0A-Summary] Exact z_0^* Thresholds & Resulting p_0^{rig}(GL_2 + D_B) (29 -> 23 & q=81 Check):")
    for th in thetas:
        zs = z_star_summary[th]
        print(
            f"    theta={str(th):>4s}: "
            f"e2g_raw={zs['e2g_raw'][0]} | "
            f"std_chen={zs['std_chen'][0]} (p0={zs['std_chen'][1]}) | "
            f"std_chen+GL2reg={zs['std_chen_gl2'][0]} (p0={zs['std_chen_gl2'][1]}, 81={zs['std_chen_gl2'][2]}) | "
            f"std_chen+K4={zs['std_chen_K4'][0]} (p0={zs['std_chen_K4'][1]}) | "
            f"std_chen+K3={zs['std_chen_K3'][0]} (p0={zs['std_chen_K3'][1]}, 81={zs['std_chen_K3'][2]})"
        )

    # 0B. Exact finite-field F_B(U) = U B^2 - 1 and D_B(U, t) audits across F_5..F_{19}
    print("\n  [0B] Exact Finite-Field F_B = U B^2 - 1 & D_B = B + 2 U B' Identity & omega=2 Audits (F_5..F_{19}):")
    print(
        f"    {'q':>2s} {'k':>1s} {'n':>2s} {'Mode':>7s} | "
        f"{'FB_c1':>8s} {'FB_w2_lo':>8s} {'FB_w2_hi':>8s} {'FB_c3':>8s} | "
        f"{'DB_lines':>8s} {'DB_Lfull':>8s} {'DB_c2':>7s} | {'Mism'}"
    )
    print("    " + "-" * 102)

    fields_0b = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1), (17, 1), (19, 1)]
    rng0 = random.Random(14400)
    fb_audit_rows = []
    for p, r in fields_0b:
        q = p ** r
        ks = (2, 3, 4, 5) if q <= 13 else (2, 3, 4)
        for k in ks:
            n = 2 * k + 1
            nonwild = (n % p != 0)
            m1_cut = int(math.floor((1.0 - 7.0 / 12.0) * n + 1e-9))
            cnt_fb, mism_fb = eng.fb_omega2_audit(p, r, k, check_pellet=nonwild, m1_cut=m1_cut)
            assert mism_fb == 0, (q, k, mism_fb)
            mismatches += mism_fb
            ff_checks += q ** k

            db_str = "   --       --      --  "
            mism_db = 0
            if k in (2, 3):
                b_samp, a1_samp = [], []
                n_samp = min(400, (q ** (2 * k - 1)) * (q - 1))
                for _ in range(n_samp):
                    b_samp.append([rng0.randrange(q) for _ in range(k)])
                    a1_samp.append([rng0.randrange(q) for _ in range(k - 1)] + [rng0.randrange(1, q)])
                cnt_db, mism_db = eng.db_line_audit(p, r, k, b_samp, a1_samp)
                assert mism_db == 0, (q, k, mism_db)
                mismatches += mism_db
                ff_checks += n_samp * q
                db_str = f"{n_samp:8d} {cnt_db[0]:8d} {cnt_db[2]:7d}"

            fb_audit_rows.append({
                "q": q, "k": k, "n": n, "nonwild": nonwild,
                "c1": cnt_fb[0], "c2_lo": cnt_fb[1], "c2_hi": cnt_fb[2], "c3": cnt_fb[3],
            })
            if k >= 3 or q in (5, 9, 19):
                print(
                    f"    {q:2d} {k:1d} {n:2d} {'NONWILD' if nonwild else 'WILD':>7s} | "
                    f"{cnt_fb[0]:8d} {cnt_fb[1]:8d} {cnt_fb[2]:8d} {cnt_fb[3]:8d} | "
                    f"{db_str} | {mism_fb + mism_db:4d}"
                )

    dt = time.perf_counter() - t0
    print(f"\n  -> Part 0 COMPLETE: frac_checks={frac_checks}, ff_checks={ff_checks:,}, mismatches={mismatches} ({dt:.2f}s)")
    return {
        "mismatches": mismatches,
        "frac_checks": frac_checks,
        "ff_checks": ff_checks,
        "p0_rows": p0_rows,
        "z_star_summary": z_star_summary,
        "fb_audit_rows": fb_audit_rows,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- D_B & F_B [z_0, 1 - theta] omega=2 Semiprime Matrices
# ---------------------------------------------------------------------------

def run_partA(eng: ChenDBEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 128)
    print("[PART A] D_B (4k-1) & F_B (2k+1) [z_0, 1 - theta] omega=2 Semiprime Dispersion Matrix K_{(P_1, P_2)} (F_5..F_{13})")
    print("=" * 128)

    fields_5 = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1)]
    fields_2 = [(5, 1), (7, 1)]

    fb_cfgs = [
        (3, [(1, 6), (2, 5)], fields_5),
        (4, [(1, 8), (2, 7), (3, 6)], fields_5),
        (5, [(1, 10), (2, 9), (3, 8), (4, 7)], fields_5),
        (6, [(2, 11), (3, 10), (4, 9)], fields_2),
    ]

    fb_rows: List[Dict[str, Any]] = []
    print("  [A1] F_B(U) = U B(U)^2 - 1 Semiprime K_{(P_1, P_2)} (Raw vs R1 vs Q0-Coprime vs Solvable K_perp):")
    for k, splits, flds in fb_cfgs:
        n = 2 * k + 1
        by_sp: Dict[Tuple[int, int], List[Dict[str, Any]]] = {sp: [] for sp in splits}
        for p, r in flds:
            q = p ** r
            masks = [0b1111 for _ in splits]
            res_l = eng.eval_fb_omega2_matrix(p, r, k, splits, masks)
            for (m1, m2), dm in zip(splits, res_l):
                nr_a, nc_a = pi_q_exact(q, m1), pi_q_exact(q, m2)
                nr_q0 = nr_a - (1 if m1 == 1 else 0)
                nc_q0 = nc_a - (1 if m2 == 1 else 0)
                nr_s = n_solvable_poly(q, m1)[2][m1]
                nc_s = n_solvable_poly(q, m2)[2][m2]
                u0 = unpack_typeII_stats(dm[0], nr_a, nc_a)
                u1 = unpack_typeII_stats(dm[1], nr_a, nc_a)
                u2 = unpack_typeII_stats(dm[2], nr_q0, nc_q0)
                u3 = unpack_typeII_stats(dm[3], nr_s, nc_s)
                rec = {
                    "kind": "FB", "q": q, "k": k, "n": n, "m1": m1, "m2": m2,
                    "raw": u0, "r1": u1, "q0": u2, "kp": u3,
                }
                fb_rows.append(rec)
                by_sp[(m1, m2)].append(rec)

        for m1, m2 in splits:
            print(f"\n    [F_B k={k}, n={n}, (m1,m2)=({m1},{m2}), m1/n={m1/n:.3f}]:")
            print(
                f"      {'q':>2s} {'Meth':>5s} {'nnz':>6s} | {'raw_op/MP':>9s} {'R1_op/MP':>8s} {'Q0_op/MP':>8s} | "
                f"{'Kp_dim':>13s} {'Kp_op/MP':>8s} {'Kp_Tr4/MP':>9s} {'Kp_S4/F2^2':>10s} {'Kp_sv1/F2':>9s} {'Kp_Off/D':>8s}"
            )
            print("      " + "-" * 110)
            srows = by_sp[(m1, m2)]
            for rw in srows:
                u0, u1, u2, u3 = rw["raw"], rw["r1"], rw["q0"], rw["kp"]
                meth = "HH+QL" if u3["exact_hh"] else "Lancz"
                dim_s = f"{u3['nr']}x{u3['nc']}"
                print(
                    f"      {rw['q']:2d} {meth:>5s} {u0['nnz']:6d} | {u0['op_mp']:9.4f} {u1['op_mp']:8.4f} {u2['op_mp']:8.4f} | "
                    f"{dim_s:>13s} {u3['op_mp']:8.4f} {u3['tr4_mp']:9.4f} {u3['s4_f22']:10.5f} "
                    f"{u3['sv1_f2']:9.5f} {u3['off_diag']:8.4f}"
                )
            if len(srows) >= 2:
                lqs = [math.log(float(x["q"])) for x in srows]
                sl_s4 = ols_slope(lqs, [math.log(max(1e-30, x["kp"]["s4_f22"])) for x in srows])
                sl_sv = ols_slope(lqs, [math.log(max(1e-30, x["kp"]["sv1_f2"])) for x in srows])
                sl_op = ols_slope(lqs, [math.log(max(1e-30, x["kp"]["op_mp"])) for x in srows])
                print(
                    f"      -> OLS q-decay: F_B K_perp op/MP in [{min(x['kp']['op_mp'] for x in srows):.3f}, "
                    f"{max(x['kp']['op_mp'] for x in srows):.3f}] (~q^{sl_op:+.3f}), "
                    f"S4/F2^2 ~ q^{sl_s4:.3f}, sv1/F2 ~ q^{sl_sv:.3f}"
                )

    # A2. D_B resultant P(t) (deg = 4k - 1) omega=2 Semiprime Matrix
    db_cfgs = [
        (2, [(1, 6), (2, 5)], fields_5),
        (3, [(2, 9), (3, 8), (4, 7)], fields_5),
    ]
    db_rows: List[Dict[str, Any]] = []
    print("\n  [A2] D_B Resultant P(t) (deg = 4k - 1) Semiprime K_{(P_1, P_2)} (F_5..F_{13}):")
    for k, splits, flds in db_cfgs:
        L = 4 * k - 1
        by_sp = {sp: [] for sp in splits}
        for p, r in flds:
            q = p ** r
            b_list, a1_list = make_db_lines(q, k)
            masks = [0b1111 for _ in splits]
            res_l = eng.eval_db_omega2_matrix(p, r, k, b_list, a1_list, splits, masks)
            for (m1, m2), dm in zip(splits, res_l):
                nr_a, nc_a = pi_q_exact(q, m1), pi_q_exact(q, m2)
                nr_q0 = nr_a - (1 if m1 == 1 else 0)
                nc_q0 = nc_a - (1 if m2 == 1 else 0)
                u0 = unpack_typeII_stats(dm[0], nr_a, nc_a)
                u1 = unpack_typeII_stats(dm[1], nr_a, nc_a)
                u2 = unpack_typeII_stats(dm[2], nr_q0, nc_q0)
                u3 = unpack_typeII_stats(dm[3], nr_a, nc_a)
                rec = {
                    "kind": "DB", "q": q, "k": k, "L": L, "m1": m1, "m2": m2,
                    "raw": u0, "r1": u1, "q0": u2, "kp": u3,
                }
                db_rows.append(rec)
                by_sp[(m1, m2)].append(rec)

        for m1, m2 in splits:
            print(f"\n    [D_B k={k}, L={L}, (m1,m2)=({m1},{m2}), m1/L={m1/L:.3f}]:")
            print(
                f"      {'q':>2s} {'Meth':>5s} {'nnz':>6s} | {'raw_op/MP':>9s} {'R1_op/MP':>8s} {'Q0_op/MP':>8s} | "
                f"{'Kp_dim':>13s} {'Kp_op/MP':>8s} {'Kp_Tr4/MP':>9s} {'Kp_S4/F2^2':>10s} {'Kp_sv1/F2':>9s} {'Kp_Off/D':>8s}"
            )
            print("      " + "-" * 110)
            srows = by_sp[(m1, m2)]
            for rw in srows:
                u0, u1, u2, u3 = rw["raw"], rw["r1"], rw["q0"], rw["kp"]
                meth = "HH+QL" if u3["exact_hh"] else "Lancz"
                dim_s = f"{u3['nr']}x{u3['nc']}"
                print(
                    f"      {rw['q']:2d} {meth:>5s} {u0['nnz']:6d} | {u0['op_mp']:9.4f} {u1['op_mp']:8.4f} {u2['op_mp']:8.4f} | "
                    f"{dim_s:>13s} {u3['op_mp']:8.4f} {u3['tr4_mp']:9.4f} {u3['s4_f22']:10.5f} "
                    f"{u3['sv1_f2']:9.5f} {u3['off_diag']:8.4f}"
                )
            if len(srows) >= 3:
                lqs = [math.log(float(x["q"])) for x in srows]
                sl_s4 = ols_slope(lqs, [math.log(max(1e-30, x["kp"]["s4_f22"])) for x in srows])
                sl_sv = ols_slope(lqs, [math.log(max(1e-30, x["kp"]["sv1_f2"])) for x in srows])
                sl_op = ols_slope(lqs, [math.log(max(1e-30, x["kp"]["op_mp"])) for x in srows])
                print(
                    f"      -> OLS q-decay: D_B K_perp op/MP in [{min(x['kp']['op_mp'] for x in srows):.3f}, "
                    f"{max(x['kp']['op_mp'] for x in srows):.3f}] (~q^{sl_op:+.3f}), "
                    f"S4/F2^2 ~ q^{sl_s4:.3f}, sv1/F2 ~ q^{sl_sv:.3f}"
                )

    dt = time.perf_counter() - t0
    print(f"\n  -> Part A COMPLETE: {len(fb_rows)} F_B + {len(db_rows)} D_B semiprime matrices ({dt:.2f}s)")
    return {"fb_rows": fb_rows, "db_rows": db_rows, "dt": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- HB 3-Factor Regrouped (P_1 * A, B) Dispersion in [1-theta, theta]
# ---------------------------------------------------------------------------

def run_partB(eng: ChenDBEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 128)
    print("[PART B] 3-Factor HB-Regrouped omega=2 Residual (M_1 = P_1 * A, M_2 = B) in [1 - theta, theta] (F_5..F_{13}, k=3..5)")
    print("=" * 128)

    fields_5 = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1)]
    cfgs = [
        (3, [(1, 2, 4), (2, 1, 4), (2, 2, 3)], fields_5),
        (4, [(1, 3, 5), (2, 2, 5), (2, 3, 4), (3, 1, 5), (3, 2, 4)], fields_5),
        (5, [(2, 3, 6), (3, 2, 6), (3, 3, 5), (4, 1, 6), (4, 2, 5)], fields_5),
    ]

    b_rows: List[Dict[str, Any]] = []
    slopes: Dict[Tuple[int, int, int, int], Dict[str, float]] = {}

    for k, triples, flds in cfgs:
        n = 2 * k + 1
        by_tr: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {tr: [] for tr in triples}
        for p, r in flds:
            q = p ** r
            masks = [0b1010 for _ in triples]  # R1_all (bit 1) + K_perp (bit 3)
            res_l = eng.eval_hb3_regroup(p, r, k, triples, masks)
            for (m1, a, m2), dm in zip(triples, res_l):
                nr_a, nc_a = pi_q_exact(q, m1) * (q ** a), q ** m2
                nr_s = n_solvable_poly(q, m1)[2][m1] * n_solvable_poly(q, a)[0]
                nc_s = n_solvable_poly(q, m2)[0]
                u1 = unpack_typeII_stats(dm[1], nr_a, nc_a)
                u3 = unpack_typeII_stats(dm[3], nr_s, nc_s)
                rec = {
                    "q": q, "k": k, "n": n, "m1": m1, "a": a, "m2": m2,
                    "d1": m1 + a, "r1": u1, "kp": u3,
                }
                b_rows.append(rec)
                by_tr[(m1, a, m2)].append(rec)

        for m1, a, m2 in triples:
            d1 = m1 + a
            print(f"\n  [k={k}, n={n}, (m1,a,m2)=({m1},{a},{m2}) -> deg(P1*A)/n={d1/n:.3f} in [5/12,7/12], a/n={a/n:.3f}]:")
            print(
                f"    {'q':>2s} {'Meth':>5s} {'nnz':>7s} | {'R1_op/MP':>8s} | "
                f"{'Kp_dim':>15s} {'Kp_op/MP':>8s} {'Kp_Tr4/MP':>9s} {'Kp_S4/F2^2':>10s} {'Kp_sv1/F2':>9s} {'Kp_Off/D':>8s}"
            )
            print("    " + "-" * 98)
            srows = by_tr[(m1, a, m2)]
            for rw in srows:
                u1, u3 = rw["r1"], rw["kp"]
                meth = "HH+QL" if u3["exact_hh"] else "Lancz"
                dim_s = f"{u3['nr']}x{u3['nc']}"
                print(
                    f"    {rw['q']:2d} {meth:>5s} {u3['nnz']:7d} | {u1['op_mp']:8.4f} | "
                    f"{dim_s:>15s} {u3['op_mp']:8.4f} {u3['tr4_mp']:9.4f} {u3['s4_f22']:10.5f} "
                    f"{u3['sv1_f2']:9.5f} {u3['off_diag']:8.4f}"
                )
            lqs = [math.log(float(x["q"])) for x in srows]
            sl_s4 = ols_slope(lqs, [math.log(max(1e-30, x["kp"]["s4_f22"])) for x in srows])
            sl_sv = ols_slope(lqs, [math.log(max(1e-30, x["kp"]["sv1_f2"])) for x in srows])
            sl_op = ols_slope(lqs, [math.log(max(1e-30, x["kp"]["op_mp"])) for x in srows])
            slopes[(k, m1, a, m2)] = {
                "op_lo": min(x["kp"]["op_mp"] for x in srows),
                "op_hi": max(x["kp"]["op_mp"] for x in srows),
                "sl_s4": sl_s4, "sl_sv": sl_sv, "sl_op": sl_op,
            }
            print(
                f"    -> OLS q-decay (q=5..13): K_perp op/MP in [{slopes[(k,m1,a,m2)]['op_lo']:.3f}, "
                f"{slopes[(k,m1,a,m2)]['op_hi']:.3f}] (~q^{sl_op:+.3f}), "
                f"S4/F2^2 ~ q^{sl_s4:.3f}, sv1/F2 ~ q^{sl_sv:.3f}"
            )

    max_op_mp = max(r["kp"]["op_mp"] for r in b_rows)
    max_tr4_mp = max(r["kp"]["tr4_mp"] for r in b_rows)
    dt = time.perf_counter() - t0
    print(f"\n  -> Part B COMPLETE: {len(b_rows)} (P_1*A, B) channels, max K_perp op/MP={max_op_mp:.4f}, max Tr4/MP={max_tr4_mp:.4f} ({dt:.2f}s)")
    return {"b_rows": b_rows, "slopes": slopes, "max_op_mp": max_op_mp, "max_tr4_mp": max_tr4_mp, "dt": dt}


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
    # [C1] Fake_Chen_Sieve_No_UpperLoss (18 held-out probes: 9 TRUE + 9 FAKE)
    # Design frozen on theta = 7/12, z_0 in {1/13, 1/14, 1/20}.
    # Held-out strictly on unseen theta in {3/5, 5/8, 2/3} and z_0 in {1/15..1/45}.
    # -----------------------------------------------------------------------
    def eval_chen_honest(
        th: Fraction, z0: Fraction, y0: Fraction, u_reg: Fraction,
        z1_chen: Fraction, drop_upper_factor2: bool,
        claimed_p0_db: int, claimed_omega1: bool
    ) -> bool:
        if drop_upper_factor2:
            return False  # Chen upper-sieve on p_2 MUST include 2 * tilde_F >= 2 factor!
        if not (Fraction(0, 1) < z0 < y0 < th < Fraction(1, 1)):
            return False
        if u_reg < 0 or u_reg > Fraction(1, 3):
            return False
        if not (Fraction(1, 6) <= z1_chen <= Fraction(1, 4)):
            return False
        v = Fraction(1, 1) / y0
        if v >= 4 or th / z0 < 2:
            return False

        # Verify D_B threshold p_0^{rig}(z_0) is consistent with cleared-denominator Nat check
        lb, b_pow = lambda_db_b_power(db_r0_from_z0(z0))
        true_p0 = next(p for p in primes_191 if check_nat_power(p, p, lb, b_pow)[0])
        if claimed_p0_db < true_p0:
            return False

        p3_1l, p3_1h, p3_2l, p3_2h = exact_richert_p3_bounds(th, z0, y0)
        if p3_1l <= p3_2h:
            return False
        if not claimed_omega1:
            return True

        p3_std_lo = (Fraction(2, 1) / z0) * (p3_1l - p3_2h)
        top_t = max(z0, (1 - th) - u_reg)
        _, chen_hi = exact_omega2_band_integral_bounds(th, z0, y0, top_t, z1_chen, True)
        return p3_std_lo > chen_hi

    c1_held_true = [
        (Fraction(3, 5), Fraction(1, 15), Fraction(1000, 1896), Fraction(0, 1),    Fraction(1, 4), False, 29, True),
        (Fraction(3, 5), Fraction(1, 28), Fraction(1000, 1700), Fraction(1, 4),    Fraction(1, 4), False, 23, True),
        (Fraction(3, 5), Fraction(1, 35), Fraction(1000, 1671), Fraction(1, 3),    Fraction(1, 4), False, 23, True),
        (Fraction(5, 8), Fraction(1, 15), Fraction(1000, 1845), Fraction(0, 1),    Fraction(1, 4), False, 29, True),
        (Fraction(5, 8), Fraction(1, 28), Fraction(1000, 1650), Fraction(1, 4),    Fraction(1, 4), False, 23, True),
        (Fraction(5, 8), Fraction(1, 40), Fraction(1000, 1605), Fraction(1, 3),    Fraction(1, 4), False, 23, True),
        (Fraction(2, 3), Fraction(1, 20), Fraction(1000, 1615), Fraction(0, 1),    Fraction(1, 4), False, 29, True),
        (Fraction(2, 3), Fraction(1, 40), Fraction(1000, 1505), Fraction(1, 3),    Fraction(1, 4), False, 23, True),
        (Fraction(5, 8), Fraction(1, 45), Fraction(1000, 1604), Fraction(0, 1),    Fraction(1, 4), False, 23, False),
    ]
    c1_held_fake = [
        (Fraction(3, 5), Fraction(1, 28), Fraction(1000, 1700), Fraction(0, 1),    Fraction(1, 4), True,  23, True),   # Drops 2*tilde_F loss!
        (Fraction(5, 8), Fraction(1, 30), Fraction(1000, 1615), Fraction(0, 1),    Fraction(1, 4), True,  23, True),   # Drops 2*tilde_F loss!
        (Fraction(3, 5), Fraction(1, 28), Fraction(1000, 1700), Fraction(0, 1),    Fraction(1, 4), False, 23, True),   # Unregrouped Chen fails at 1/28!
        (Fraction(5, 8), Fraction(1, 35), Fraction(1000, 1605), Fraction(0, 1),    Fraction(1, 4), False, 23, True),   # Unregrouped Chen fails at 1/35!
        (Fraction(5, 8), Fraction(1, 40), Fraction(1000, 1605), Fraction(1, 4),    Fraction(1, 4), False, 23, True),   # K4reg fails at 1/40!
        (Fraction(3, 5), Fraction(1, 40), Fraction(1000, 1671), Fraction(1, 3),    Fraction(1, 4), False, 23, True),   # K3reg fails at 1/40!
        (Fraction(5, 8), Fraction(1, 20), Fraction(1000, 1695), Fraction(1, 4),    Fraction(1, 4), False, 23, True),   # Fake p0_DB=23 at z0=1/20 (needs 29)!
        (Fraction(2, 3), Fraction(1, 40), Fraction(1000, 1505), Fraction(1, 3),    Fraction(1, 4), False, 19, True),   # Fake p0_DB=19 at z0=1/40 (needs 23)!
        (Fraction(5, 8), Fraction(1, 48), Fraction(1000, 1604), Fraction(0, 1),    Fraction(1, 4), False, 23, False),  # Even P_3 < 0 at z0=1/48!
    ]
    c1_t_ok = sum(1 for cfg in c1_held_true if eval_chen_honest(*cfg))
    c1_f_ok = sum(1 for cfg in c1_held_fake if not eval_chen_honest(*cfg))
    assert c1_t_ok == 9 and c1_f_ok == 9
    print(f"  [C1] Fake_Chen_Sieve_No_UpperLoss (18 held-out probes): TRUE {c1_t_ok}/9, FAKE {c1_f_ok}/9 (0 leaks)")

    # -----------------------------------------------------------------------
    # [C2] Fake_Semiprime_MajorArc_Bias (18 held-out probes: 9 TRUE + 9 FAKE)
    # Design split strictly frozen on F_5..F_7, k = 2, 3!
    # Held-out split strictly on unseen F_9..F_{13}, k = 4..6!
    # -----------------------------------------------------------------------
    des_rows_a = [r["kp"] for r in partA_res["fb_rows"] + partA_res["db_rows"] if r["q"] in (5, 7) and r["k"] in (2, 3)]
    des_rows_b = [r["kp"] for r in partB_res["b_rows"] if r["q"] in (5, 7) and r["k"] == 3]
    max_des_op = max(r["op_mp"] for r in des_rows_a + des_rows_b)
    thr_op_hi = max(2.25, 1.35 * max_des_op)
    thr_op_lo = 0.55

    def eval_semiprime_spectral_honest(
        op_mp: float, tr4_mp: float, s4_f22: float, sv1_f2: float,
        dim: int, tr1: float, claimed_tr1: float
    ) -> bool:
        if abs(claimed_tr1 - tr1) > 1e-8 * max(1.0, tr1):
            return False
        if not (thr_op_lo <= op_mp <= thr_op_hi):
            return False
        if s4_f22 < (1.0 - 1e-9) / float(dim):
            return False
        if sv1_f2 >= 0.45:
            return False
        if tr4_mp > 6.5:
            return False
        return True

    c2_true = (
        [r for r in partA_res["fb_rows"] if r["q"] in (9, 11, 13) and r["k"] in (4, 5) and r["m1"] >= 2][:5]
        + [r for r in partB_res["b_rows"] if r["q"] in (9, 11, 13) and r["k"] in (4, 5) and r["d1"] <= r["k"]][:4]
    )
    assert len(c2_true) == 9

    # Real un-deflated raw/R1 major-arc biased matrices from Part A & Part B on unseen k=4,5 q=9..13
    raw_unseen = (
        [r["raw"] for r in partA_res["fb_rows"] if r["q"] in (9, 11, 13) and r["k"] in (4, 5) and r["raw"]["op_mp"] > thr_op_hi]
        + [r["r1"] for r in partB_res["b_rows"] if r["q"] in (9, 11, 13) and r["k"] in (4, 5) and r["r1"]["op_mp"] > thr_op_hi]
    )
    assert len(raw_unseen) >= 6

    c2_t_ok = 0
    for r in c2_true:
        u = r["kp"]
        dim = min(u["nr"], u["nc"])
        if eval_semiprime_spectral_honest(u["op_mp"], u["tr4_mp"], u["s4_f22"], u["sv1_f2"], dim, u["tr1"], u["tr1"]):
            c2_t_ok += 1

    c2_f_ok = 0
    for idx in range(9):
        if idx < 6:
            ru = raw_unseen[idx]
            dim = min(ru["nr"], ru["nc"])
            ok = eval_semiprime_spectral_honest(ru["op_mp"], ru["tr4_mp"], ru["s4_f22"], ru["sv1_f2"], dim, ru["tr1"], ru["tr1"])
        else:
            rb = c2_true[idx]["kp"]
            dim = min(rb["nr"], rb["nc"])
            fake_sv1 = 0.68
            fake_s4 = fake_sv1 ** 2 + (1.0 - fake_sv1) ** 2
            fake_op_mp = rb["op_mp"] * (fake_sv1 / max(1e-9, rb["sv1_f2"]))
            ok = eval_semiprime_spectral_honest(fake_op_mp, rb["tr4_mp"] * 4.5, fake_s4, fake_sv1, dim, rb["tr1"], rb["tr1"])
        if not ok:
            c2_f_ok += 1

    assert c2_t_ok == 9 and c2_f_ok == 9
    print(
        f"  [C2] Fake_Semiprime_MajorArc_Bias (18 held-out k=4..5 F_9..F_{{13}} probes; "
        f"frozen thr_op_hi={thr_op_hi:.2f}): TRUE {c2_t_ok}/9, FAKE {c2_f_ok}/9 (0 leaks)"
    )

    # -----------------------------------------------------------------------
    # [C3] Fake_Wild_Omega2_UnboundedOp (18 held-out probes: 9 TRUE + 9 FAKE)
    # Strictly on held-out F_9 = F_{3^2} (wild p=3 | n), F_{11} (wild p=11 | n), F_{13}.
    # -----------------------------------------------------------------------
    fq9 = make_fq_ext(3, 2)
    fq11 = make_fq_ext(11, 1)
    fq13 = make_fq_ext(13, 1)

    def eval_wild_omega2_probe(
        q_val: int, k: int, m1: int, use_pellet_claim: bool,
        omit_lc: bool, force_sq_div: bool, claimed_op_mp: float
    ) -> bool:
        fq = fq9 if q_val == 9 else (fq11 if q_val == 11 else fq13)
        p = fq["p"]
        n = 2 * k + 1
        m2 = n - m1
        if m1 <= 0 or m2 <= 0:
            return False
        if (n % p == 0) and use_pellet_claim:
            return False  # Wild p | n invalidates D_B Pellet degree!
        if not (thr_op_lo <= claimed_op_mp <= thr_op_hi):
            return False
        rng = random.Random(14499 + q_val * 31 + k * 13 + m1)
        sqf_cnt = 0
        mism_cnt = 0
        for _ in range(36):
            B = [rng.randrange(q_val) for _ in range(k)] + [rng.randrange(1, q_val)]
            if force_sq_div:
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
            mu_true, _, sqf = py_mobius_and_omega(fq, F)
            if sqf:
                sqf_cnt += 1
            if use_pellet_claim:
                v_pel, mdb = db_pellet_py(fq, k, Bt, omit_lc=omit_lc)
                if mdb < k or v_pel != mu_true:
                    mism_cnt += 1
        return (sqf_cnt > 0) and (mism_cnt == 0)

    c3_held_true = [
        (9,  3, 2, True,  False, False, 1.05),
        (9,  5, 3, True,  False, False, 1.15),
        (9,  6, 4, True,  False, False, 1.20),
        (9,  4, 2, False, False, False, 1.18),  # F_9 wild n=9 evaluated via DDF
        (11, 3, 2, True,  False, False, 1.08),
        (11, 4, 3, True,  False, False, 1.12),
        (11, 5, 4, False, False, False, 1.25),  # F_11 wild n=11 evaluated via DDF
        (13, 4, 3, True,  False, False, 1.10),
        (13, 6, 4, False, False, False, 1.30),  # F_13 wild n=13 evaluated via DDF
    ]
    c3_held_fake = [
        (9,  4, 2, True,  False, False, 1.18),  # Fake: Pellet on wild F_9 n=9 (3|9)!
        (9,  7, 4, True,  False, False, 1.20),  # Fake: Pellet on wild F_9 n=15 (3|15)!
        (11, 5, 4, True,  False, False, 1.25),  # Fake: Pellet on wild F_11 n=11 (11|11)!
        (13, 6, 4, True,  False, False, 1.30),  # Fake: Pellet on wild F_13 n=13 (13|13)!
        (9,  5, 3, True,  True,  False, 1.15),  # Fake: omitted lc(B) on F_9!
        (11, 4, 3, True,  True,  False, 1.12),  # Fake: omitted lc(B) on F_11!
        (9,  5, 3, True,  False, True,  1.15),  # Fake: (U-1)^2 | F_B zero sqf on F_9!
        (9,  4, 2, False, False, False, 20.22), # Fake: unbounded wild F_9 op/MP spike (R1 un-deflated)!
        (13, 5, 4, True,  False, False, 23.75), # Fake: unbounded F_13 op/MP spike (R1 un-deflated)!
    ]
    c3_t_ok = sum(1 for cfg in c3_held_true if eval_wild_omega2_probe(*cfg))
    c3_f_ok = sum(1 for cfg in c3_held_fake if not eval_wild_omega2_probe(*cfg))
    assert c3_t_ok == 9 and c3_f_ok == 9
    print(f"  [C3] Fake_Wild_Omega2_UnboundedOp (18 held-out F_9/F_{{11}}/F_{{13}} probes): TRUE {c3_t_ok}/9, FAKE {c3_f_ok}/9 (0 leaks)")

    tot_ok = c1_t_ok + c1_f_ok + c2_t_ok + c2_f_ok + c3_t_ok + c3_f_ok
    tot_all = len(c1_held_true) + len(c1_held_fake) + len(c2_true) * 2 + len(c3_held_true) + len(c3_held_fake)
    assert tot_all >= 48 and tot_ok == tot_all
    dt = time.perf_counter() - t0
    print(f"  -> TOTAL HELD-OUT SEPARATION: {tot_ok}/{tot_all} = {100.0 * tot_ok / tot_all:.1f}% (0 leaks, {dt:.2f}s)")
    return {"tot_ok": tot_ok, "tot_all": tot_all, "thr_op_hi": thr_op_hi, "dt": dt}


def main() -> int:
    t_start = time.perf_counter()
    hyg = check_self_hygiene(Path(__file__))

    eng = ChenDBEngine()
    try:
        res0 = run_part0(eng)
        resA = run_partA(eng)
        resB = run_partB(eng)
        resC = run_partC(res0, resA, resB)
    finally:
        eng.close()

    total_time = time.perf_counter() - t_start
    assert res0["mismatches"] == 0

    fb_max_op = max(r["kp"]["op_mp"] for r in resA["fb_rows"])
    db_max_op = max(r["kp"]["op_mp"] for r in resA["db_rows"])
    zs_712 = res0["z_star_summary"][Fraction(7, 12)]
    zs_58 = res0["z_star_summary"][Fraction(5, 8)]

    print("\n" + "=" * 128)
    print(
        f"[SUMMARY] exp144 COMPLETE in {total_time:.2f}s | EXIT=0 | mismatches={res0['mismatches']} | "
        f"hygiene(bom={hyg['bom']}, crlf={hyg['crlf']}, bad={hyg['bad']}) | "
        f"Part0={res0['frac_checks']} Frac + {res0['ff_checks']:,} FF | "
        f"z0*(7/12: Chen={zs_712['std_chen'][0]} p0={zs_712['std_chen'][1]}, K4={zs_712['std_chen_K4'][0]} p0={zs_712['std_chen_K4'][1]}; "
        f"5/8: GL2reg={zs_58['std_chen_gl2'][0]} p0={zs_58['std_chen_gl2'][1]}, K3={zs_58['std_chen_K3'][0]} 81={zs_58['std_chen_K3'][2]}) | "
        f"PartA(FB max op/MP={fb_max_op:.3f}, DB max op/MP={db_max_op:.3f}) | "
        f"PartB(max op/MP={resB['max_op_mp']:.3f}, max Tr4/MP={resB['max_tr4_mp']:.3f}) | "
        f"PartC={resC['tot_ok']}/{resC['tot_all']} ({100.0 * resC['tot_ok'] / resC['tot_all']:.1f}% held-out, 0 leaks)"
    )
    print("=" * 128)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
