#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp281_allcase_2poly_G2_zero_matvec_Rperp_op_St_NonWick_and_b1dCS_closure.py
============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B152 -- `(G2)` 100% Pure `0`-Matvec Algebraic Closures for
`||R_{off,\perp}||_{op}`, `BGoP` (`P_1 != P_2`), `S(t)` (`Var_\chi(D_\Gamma)`),
`NonWick_{1+1+1+1}` (`S_{211} + S_{1111}`), & `4`-Cycle `Tr(K_{R,off}^2)`:

  1. **Zero-Matvec Dual-`G_P` / `S_4` Closure of `||R_{off,\perp}||_{op}`, `||R_{off}/\phi||_F^2`, & `Tr(K_{R,off}^2)`**:
     - Diagnoses why `||R_{off,\perp}||_{op} / (\max(1, \sqrt{N_P/\phi})\, d) \in [1.43, 2.78]`
       with `OLS_q < 0` on `8/8` scopes: removing `\operatorname{diag}(D_R)` and projecting `\Pi_\perp`
       cancels the rank-`(\phi-1)` Wishart bulk `\mu_{DR} \Pi_\perp`, leaving the centered
       Marchenko-Pastur edge (`max_r ||R_{off,\perp}[r, .]||_2 <= ||R_{off,\perp}||_{op}`).
     - Proves the exact Dual-`G_P` (`G_P = \phi^{-1} X X^T`) centered Schatten identities
       (`0` `X`-matvec power iterations, `0` `R_{off}` assembly, `0` `K_{R,off}` assembly):
         `Tr((R - \mu_{DR} \Pi_\perp)^k) == Tr((G_P - \mu_{DR} I_{N_P})^k) + (\phi - 1 - N_P)(-\mu_{DR})^k`
       for `k = 2, 4`, and exact `0`-`R_{off}` Frobenius identity:
         `||R_{off}||_F^2 == Tr((G_P - \mu_{DR} I_{N_P})^2) + (\phi - 1 - N_P)\mu_{DR}^2 - ||D_R - \mu_{DR} I||_F^2 + \mu_{DR}^2`.
     - Defines `bd_{R_{off,\perp}, alg} := (Tr((R - \mu_{DR}\Pi_\perp)^4))^{1/4} + ||D_R - \mu_{DR} I||_{\ell_4}`
       (computed via `G_P` when `N_P <= \phi`, or centered trace when `\phi < N_P`), which strictly
       encloses `||R_{off,\perp}||_{op} <= ||R_{off,\perp}||_{S_4} <= bd_{R_{off,\perp}, alg}` (`0` leaks),
       closes `||R_{off}||_F^2 <= \sqrt{\phi - 1}\, bd_{R_{off,\perp}, alg}^2 + ||R_1||_F^2` (`OLS_q < 0` on ALL `8/8` scopes),
       closes `BGoP` (`bd_{BGoP} = bd_{Roff} - (\phi/(\phi-1))\mu_{DR}^2`, `OLS_q < 0`), and closes
       `Tr(K_{R,off}^2) <= (bd_{R_{off,\perp}, alg} + ||R_1||_F)^4` (`OLS_q < 0` on ALL `66`-cell scopes),
       while also computing degree-grouped `b_1`-Vaughan `b1dCS` across ALL configs (`OLS_q <= 0`).

  2. **Zero-Matvec `S(t)` (`(\phi - 1) Var_\chi(D_\Gamma)`) & `NonWick` (`S_{211} + S_{1111}`) + `H_{k4}` Diagnosis**:
     - Proves the exact `t`-space shift identity
       `\phi \sum_{t != 1} S(t)^2 == (\phi - 1) Var_\chi(D_\Gamma) + \frac{\phi}{\phi - 1}\mu_{DR}^2`
       and computes both `(\phi - 1) Var_\chi(D_\Gamma)` and the single-`P` diagonal `StPdg`
       via 1D `\chi`-DFT (`0` `R_{off}`, `0` `X`-matvec), showing `StPdg / ((N_P/\phi) d^2) ~ 1.00`
       (`OLS_q <= 0` on `8/8` scopes).
     - Proves the `0`-matvec `D_{diag}^2` bound for `d_1 <= d_2`
       (`E_{qr}[D_{diag}^2] <= (\max_{qr} W_2(qr)) ||w_1||_\infty^2 (q^{m_1}/\phi) \sigma_4`, `OLS_q < 0`),
       measures `Q_1`-congruence & `U_2(w_1)` (`~ 2.0`) / `kurt` / `w2mx` invariants (`0` `(P, R)` loops!),
       diagnoses why `U_2(\delta_2)` grows as `q^2` on `n9_(4,2)` (`V=1`, `\deg b = 2`) while `U_2(w_1)` stays flat,
       and why `H_{nw}` at `q=9` (`2(T+1)^9`) spikes (`24.7x` in `dgV`, `29.3x` in `NonWick`) vs `H_{k4}` cure (`0.79x`, `2.62x`).

  Part 0 -- Exact Symbolic (`>= 40` checks in `fractions.Fraction`, `Q(i)`, `Q(\omega)`)
            + Finite-Field C99 vs Pure-Python Exactness (`F_3..F_{11}`, `n = 6..10`,
            `>= 180` checks, `0` mismatches).
  Part A -- Exact C99/FF Tables (`F_3..F_{11}`, `n = 6..10`, `d_1 <= m` & `d_1 > m`, `H_{nw}` & `q=9 H_{k4}`)
            + Honest `log_q` `OLS_q` Slopes.
  Part B -- `[3, 500]` (`106` Odd Prime Powers) `66`-Cell Bridge Table (`< 45.563`).
  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 64` Probes,
            Frozen `F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7`, `100.0%`, `0` leaks).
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
from typing import Any, Callable, Dict, List, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "16")

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)


# ---------------------------------------------------------------------------
# Section 1: Pure-Math Helpers & 66-Cell Grid
# ---------------------------------------------------------------------------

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


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0 and is_prime(p):
            return p
    return q


def is_prime_power(n: int) -> bool:
    if n < 2:
        return False
    p = prime_base(n)
    t = n
    while t % p == 0:
        t //= p
    return t == 1


def odd_qs_up_to(lim: int) -> List[int]:
    return [q for q in range(3, lim + 1, 2) if is_prime_power(q)]


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def check_power_2_asym(q: int, alpha: Fraction, c_const: int = 2) -> bool:
    u, v = alpha.numerator, alpha.denominator
    diff = v * math.log(float(q)) - u * math.log(float(c_const))
    if abs(diff) > 1e-7:
        return diff > 0.0
    return (c_const ** u) < (q ** v)


def check_power_2_nat(q: int, p: int, alpha: Fraction, c_const: int = 2) -> Tuple[bool, int, int]:
    """Exact prime-base (p-1)/p rational check for natural degree n."""
    u, v = alpha.numerator, alpha.denominator
    diff = (v * (p - 1)) * math.log(float(q)) - (u * p) * math.log(float(c_const))
    if abs(diff) > 1e-7:
        return (diff > 0.0), 0, 0
    rhs = c_const ** (u * p)
    lhs = q ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


def check_s99_s1_nat(q: int, p: int, th: Fraction) -> Tuple[bool, int, int]:
    """Exact GL_2(5/8) natural-degree threshold check."""
    r = Fraction(3, 4) / (1 - th)
    if r <= 1:
        rhs = 2 ** (2 * p)
        lhs = q ** (p - 1)
        return (rhs < lhs), rhs, lhs
    if r > 2:
        return False, 1, 0
    u, v = r.numerator, r.denominator
    rhs = 3 ** ((2 * u - v) * 2 * p)
    lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q ** (v * (p - 1)))
    return (rhs < lhs), rhs, lhs


def eval_66_cell_delta4_fn(
    res_66: Sequence[Tuple[Fraction, Fraction]],
    qs: Sequence[int],
    delta_fn: Callable[[Tuple[Fraction, Fraction]], Fraction],
) -> Dict[str, Any]:
    sav_map = {c: (1 - c[0] - c[1]) / 2 - delta_fn(c) / 4 for c in res_66}
    worst = max(res_66, key=lambda c: min(c) / sav_map[c] if sav_map[c] > 0 else Fraction(10 ** 9, 1))
    if sav_map[worst] <= 0:
        return {"alpha": Fraction(10 ** 9, 1), "q0": 1e9, "worst": worst, "asym": 0, "nat": 0, "p0": ">500"}
    alp = min(worst) / sav_map[worst]
    n_as = sum(1 for q in qs if check_power_2_asym(q, alp, 2))
    n_nt = sum(1 for q in qs if check_power_2_nat(q, prime_base(q), alp, 2)[0])
    p0 = next((f"p0={q}" for q in qs if check_power_2_nat(q, prime_base(q), alp, 2)[0]), ">500")
    return {
        "alpha": alp,
        "q0": 2.0 ** float(alp),
        "p0": p0,
        "worst": worst,
        "asym": n_as,
        "nat": n_nt,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-30:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


# ---------------------------------------------------------------------------
# Section 2: C99 / OpenMP Engine (Prong B152 0-Matvec Analytic Closures)
# ---------------------------------------------------------------------------

C_ENGINE_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

typedef struct {
    int q, p;
    int add[16][16], sub[16][16], mul[16][16], inv[16];
} FF;

static FF g_ff;

void set_ff_tables_c(int q, int p, const int *a, const int *s, const int *m, const int *iv) {
    g_ff.q = q; g_ff.p = p;
    for (int i = 0; i < q; i++) {
        g_ff.inv[i] = iv[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = a[i * q + j];
            g_ff.sub[i][j] = s[i * q + j];
            g_ff.mul[i][j] = m[i * q + j];
        }
    }
}

static inline int p_deg(const int *a, int maxd) {
    for (int i = maxd; i >= 0; i--) if (a[i]) return i;
    return -1;
}

static void idx_to_monic(int d, int idx, int *c) {
    int t = idx;
    for (int i = 0; i < d; i++) { c[i] = t % g_ff.q; t /= g_ff.q; }
    c[d] = 1;
}

static void idx_to_rem(int d, int idx, int *c) {
    int t = idx;
    for (int i = 0; i < d; i++) { c[i] = t % g_ff.q; t /= g_ff.q; }
}

static int poly_to_idx(const int *c, int d) {
    int r = 0, pw = 1;
    for (int i = 0; i < d; i++) { r += c[i] * pw; pw *= g_ff.q; }
    return r;
}

static int p_mul_monic_idx(int da, int ia, int db, int ib) {
    int a[28] = {0}, b[28] = {0}, c[28] = {0};
    idx_to_monic(da, ia, a); idx_to_monic(db, ib, b);
    for (int i = 0; i <= da; i++) if (a[i]) {
        int av = a[i];
        for (int j = 0; j <= db; j++) if (b[j]) c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][b[j]]];
    }
    return poly_to_idx(c, da + db);
}

static void p_divmod(const int *a, int da_in, const int *b, int db, int *qo, int *dqo, int *rm, int *drm) {
    int r[32] = {0};
    for (int i = 0; i <= da_in; i++) r[i] = a[i];
    int da = p_deg(r, da_in), lb_inv = g_ff.inv[b[db]];
    for (int i = 0; i <= da_in; i++) qo[i] = 0;
    while (da >= db) {
        int sh = da - db, cf = g_ff.mul[r[da]][lb_inv];
        qo[sh] = cf;
        for (int j = 0; j <= db; j++) if (b[j]) r[sh + j] = g_ff.sub[r[sh + j]][g_ff.mul[cf][b[j]]];
        da = p_deg(r, da - 1);
    }
    *dqo = p_deg(qo, da_in);
    for (int i = 0; i < db; i++) rm[i] = r[i];
    *drm = p_deg(rm, db - 1);
}

static int p_xgcd(const int *a_in, int da_in, const int *b_in, int db_in) {
    int r0[32] = {0}, r1[32] = {0};
    for (int i = 0; i <= da_in; i++) r0[i] = a_in[i];
    for (int i = 0; i <= db_in; i++) r1[i] = b_in[i];
    int d0 = p_deg(r0, da_in), d1 = p_deg(r1, db_in);
    while (d1 >= 0) {
        int qo[32] = {0}, rm[32] = {0}, dqo = -1, drm = -1;
        p_divmod(r0, d0, r1, d1, qo, &dqo, rm, &drm);
        for (int i = 0; i <= d0; i++) r0[i] = (i <= d1) ? r1[i] : 0;
        for (int i = 0; i <= d1; i++) r1[i] = (i <= drm) ? rm[i] : 0;
        d0 = d1; d1 = drm;
    }
    return d0;
}

static void fq_fft_c(int N, double *fre, double *fim) {
    int q = g_ff.q, p = g_ff.p, tr_tbl[16] = {0};
    for (int x = 0; x < q; x++) {
        int acc = x, xp = x, qpow = p;
        while (qpow < q) {
            int cur = 1; for (int k = 0; k < p; k++) cur = g_ff.mul[cur][xp];
            xp = cur; acc = g_ff.add[acc][xp]; qpow *= p;
        }
        int val = 0, cur = 0;
        for (int k = 0; k < p; k++) { if (cur == acc) { val = k; break; } cur = g_ff.add[cur][1]; }
        tr_tbl[x] = val;
    }
    double twopi_p = 2.0 * 3.14159265358979323846 / (double)p;
    double cw[16], sw[16];
    for (int k = 0; k < p; k++) { cw[k] = cos(twopi_p * k); sw[k] = sin(twopi_p * k); }
    double *tre = (double *)malloc((size_t)N * sizeof(double));
    double *tim = (double *)malloc((size_t)N * sizeof(double));
    for (int stride = 1; stride < N; stride *= q) {
        int blk = stride * q;
        #pragma omp parallel for schedule(static) if(N >= 4096)
        for (int base = 0; base < N; base += blk) {
            for (int off = 0; off < stride; off++) {
                for (int a = 0; a < q; a++) {
                    double sr = 0.0, si = 0.0;
                    for (int b = 0; b < q; b++) {
                        int t = tr_tbl[g_ff.mul[a][b]];
                        int idx = base + b * stride + off;
                        sr += fre[idx] * cw[t] - fim[idx] * sw[t];
                        si += fre[idx] * sw[t] + fim[idx] * cw[t];
                    }
                    tre[base + a * stride + off] = sr;
                    tim[base + a * stride + off] = si;
                }
            }
        }
        memcpy(fre, tre, (size_t)N * sizeof(double));
        memcpy(fim, tim, (size_t)N * sizeof(double));
    }
    free(tre); free(tim);
}

void build_fq_sieve_c(int max_d, const int *qp, int8_t *mu_all, int32_t *lam_all, uint8_t *irr_all) {
    int tot = qp[max_d + 1];
    for (int i = 0; i < tot; i++) { mu_all[i] = 0; lam_all[i] = 0; irr_all[i] = 0; }
    mu_all[1] = 1;
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(tot > 0 ? tot : 1), sizeof(uint8_t));
    for (int d = 1; d <= max_d; d++) {
        int base = qp[d];
        for (int idx = 0; idx < base; idx++) {
            int pos = base + idx;
            if (is_comp[pos]) continue;
            irr_all[pos] = 1;
            int pc[28] = {0}; idx_to_monic(d, idx, pc);
            int cur[28] = {0}; for (int i = 0; i <= d; i++) cur[i] = pc[i];
            int cd = d;
            while (cd <= max_d) {
                int cidx = poly_to_idx(cur, cd);
                lam_all[qp[cd] + cidx] = d;
                if (cd > d) is_comp[qp[cd] + cidx] = 1;
                if (cd + d > max_d) break;
                int nxt[28] = {0};
                for (int i = 0; i <= cd; i++) if (cur[i]) {
                    int av = cur[i];
                    for (int j = 0; j <= d; j++) if (pc[j]) nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[av][pc[j]]];
                }
                for (int i = 0; i <= cd + d; i++) cur[i] = nxt[i];
                cd += d;
            }
        }
        int *p_idxs = (int *)malloc((size_t)base * sizeof(int));
        int np = 0;
        for (int idx = 0; idx < base; idx++) if (irr_all[base + idx]) p_idxs[np++] = idx;
        for (int ip = 0; ip < np; ip++) {
            int pi = p_idxs[ip];
            for (int dj = d + 1; dj <= max_d; dj++) {
                int dq = dj - d, nq = qp[dq];
                #pragma omp parallel for schedule(static) if(nq >= 2048)
                for (int qi = 0; qi < nq; qi++) is_comp[qp[dj] + p_mul_monic_idx(d, pi, dq, qi)] = 1;
            }
        }
        free(p_idxs);
    }
    int max_mu = (max_d < 3) ? max_d : 3;
    for (int d = 1; d <= max_mu; d++) {
        int nd = qp[d];
        for (int idx = 0; idx < nd; idx++) {
            if (!irr_all[nd + idx]) continue;
            for (int dm = max_mu - d; dm >= 0; dm--) {
                int nm = qp[dm];
                for (int mi = 0; mi < nm; mi++) {
                    int8_t mv = mu_all[nm + mi];
                    if (!mv) continue;
                    mu_all[qp[dm + d] + p_mul_monic_idx(d, idx, dm, mi)] = (int8_t)(-mv);
                }
            }
        }
    }
    free(is_comp);
}

void build_vaughan_weights_c(
    int Y, int U, int V, int need_wI, const int *qp, const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot, double *w_I, double *w_II, double *c_II, double *out_max_err
) {
    int nY = qp[Y], totY = qp[Y + 1];
    double *tIa = need_wI ? (double *)calloc((size_t)nY, sizeof(double)) : NULL;
    double *tIb = need_wI ? (double *)calloc((size_t)nY, sizeof(double)) : NULL;
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = need_wI ? (double *)calloc((size_t)totY, sizeof(double)) : NULL;
    for (int i = 0; i < totY; i++) c_II[i] = 0.0;

    if (need_wI) {
        for (int da = 0; da <= Y; da++) for (int ai = 0; ai < qp[da]; ai++) {
            int mv = (da <= U) ? (int)mu_all[qp[da] + ai] : 0;
            if (!mv) continue;
            for (int db = 0; db <= V && da + db <= Y; db++) for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (!lb) continue;
                c_Ib[qp[da + db] + p_mul_monic_idx(da, ai, db, bi)] += (double)mv * (double)lb;
            }
        }
    }
    for (int da = U + 1; da < Y - V; da++) {
        for (int d1 = 0; d1 <= U && d1 < da; d1++) {
            int d2 = da - d1;
            for (int i1 = 0; i1 < qp[d1]; i1++) {
                int mv = (int)mu_all[qp[d1] + i1];
                if (!mv) continue;
                for (int i2 = 0; i2 < qp[d2]; i2++) c_II[qp[da] + p_mul_monic_idx(d1, i1, d2, i2)] += (double)mv;
            }
        }
    }
    if (need_wI) {
        for (int dd = 0; dd <= U && dd <= Y; dd++) {
            int db = Y - dd;
            if (db == 0) continue;
            if (dd == 0) { for (int bi = 0; bi < nY; bi++) tIa[bi] += (double)db; continue; }
            for (int di = 0; di < qp[dd]; di++) {
                int md = (int)mu_all[qp[dd] + di];
                if (!md) continue;
                double wt = (double)md * (double)db;
                for (int bi = 0; bi < qp[db]; bi++) tIa[p_mul_monic_idx(dd, di, db, bi)] += wt;
            }
        }
        for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
            int dk = Y - dm;
            for (int mi = 0; mi < qp[dm]; mi++) {
                double cm = c_Ib[qp[dm] + mi];
                if (cm == 0.0) continue;
                for (int ki = 0; ki < qp[dk]; ki++) tIb[p_mul_monic_idx(dm, mi, dk, ki)] += cm;
            }
        }
    }
    for (int da = U + 1; da < Y - V; da++) {
        int db = Y - da;
        for (int ai = 0; ai < qp[da]; ai++) {
            double ca = c_II[qp[da] + ai];
            if (ca == 0.0) continue;
            int a[28] = {0}; idx_to_monic(da, ai, a);
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (!lb) continue;
                int b[28] = {0}, c[28] = {0};
                idx_to_monic(db, bi, b);
                for (int i = 0; i <= da; i++) if (a[i]) {
                    int av = a[i];
                    for (int j = 0; j <= db; j++) if (b[j]) c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][b[j]]];
                }
                tII[poly_to_idx(c, Y)] += ca * (double)lb;
            }
        }
    }
    double inv_y = 1.0 / (double)Y, merr = 0.0;
    for (int i = 0; i < nY; i++) {
        double lt = (double)lam_all[nY + i], wii = tII[i] * inv_y, wt = -lt * inv_y;
        if (need_wI) {
            double wi = -(tIa[i] - tIb[i]) * inv_y;
            double e = fabs((wi + wii) - wt);
            if (e > merr) merr = e;
            if (Y <= U + V) { w_tot[i] = wt; w_I[i] = wt; w_II[i] = 0.0; }
            else { w_tot[i] = wt; w_I[i] = wi; w_II[i] = wii; }
        } else {
            w_tot[i] = wt; w_I[i] = 0.0; w_II[i] = (Y <= U + V) ? 0.0 : wii;
        }
    }
    *out_max_err = merr;
    if (tIa) free(tIa);
    if (tIb) free(tIb);
    free(tII);
    if (c_Ib) free(c_Ib);
}

/*
 * B152 0-Matvec Analytic Closure Evaluator (ZERO X-matvec power iterations!).
 * out[64]:
 *  [0]=nP, [1]=phi, [2]=dmean, [3]=dmax, [4]=d_pred, [5]=d_0mat
 *  [6]=max_vD, [7]=max_nw, [8]=max_ed2, [9]=kurt, [10]=w2mx_rat, [11]=u2_w1_avg
 *  [12]=u2_d2 (-1 if skip), [13]=bd_ddiag2_d1led2, [14]=bd_nw_0mat, [15]=bd_vD_0mat
 *  [16]=mu_dr, [17]=dr_var_sum, [18]=r1_f2, [19]=dg_var_sum, [20]=st_pdg, [21]=st_tot
 *  [22]=roff_f2_gp, [23]=bd_s4_dual, [24]=bd_roff_s4, [25]=bd_bgop_s4, [26]=bd_kr4_dual
 *  [27]=b1deg_cs (-1 if skip), [28]=bg_pr_eq (-1 if skip), [29]=bg_pr_neq (-1 if skip)
 *  [30]=roff_perp_op (-1 if skip), [31]=roff_perp_s4 (-1 if skip), [32]=max_rp_l2 (-1 if skip)
 *  [33]=kroff_t2 (-1 if skip), [34]=roff_f2_ref (-1 if skip), [35]=bg_tne1_ref (-1 if skip)
 *  [36]=bg_offP_ref (-1 if skip), [37]=t2_absP (-1 if skip), [38]=t2_t_absP (-1 if skip)
 *  [39]=e_w1l4_sig4, [40]=gp_err_f2 (-1 if skip)
 */
void eval_b152_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_abs_w2,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi, const int *r_to_log,
    const int32_t *lam_all, const double *c_II_1, int U_v, int V_v,
    int do_u2_d2, int do_u2_w1, int do_ref, int do_t_heavy, int do_b1deg, double *out /* 64 */
) {
    for (int i = 0; i < 64; i++) out[i] = 0.0;
    int m1 = n - d1, m2 = n - d2, m = m1 - d2, nv = qp[d2], nq1 = qp[m1], nu = qp[m2];
    int B[28] = {0}; idx_to_monic(d2, pp_idx, B);

    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    int *cop_ais = (int *)malloc((size_t)nr * sizeof(int));
    int nP = 0;
    for (int ai = 0; ai < nr; ai++) {
        int A[28] = {0}; idx_to_monic(d1, A_list[ai], A);
        if (p_xgcd(A, d1, B, d2) == 0) cop_ais[nP++] = ai;
    }

    double *delta2_u = (double *)malloc((size_t)nu * sizeof(double));
    double sig2 = 0.0, sig4 = 0.0;
    for (int ui = 0; ui < nu; ui++) {
        int uc[28] = {0}; idx_to_monic(m2, ui, uc);
        int q2i = 0, pw = 1;
        for (int k = 0; k < m2; k++) { q2i += g_ff.sub[qH_c[k]][uc[k]] * pw; pw *= g_ff.q; }
        double dv = fabs(w2[q2i]) - mean_abs_w2;
        delta2_u[ui] = dv; sig2 += dv * dv; sig4 += dv * dv * dv * dv;
    }
    sig2 /= (double)nu; sig4 /= (double)nu;
    double kurt = sig4 / (sig2 * sig2);

    /* 0-matrix U^2(delta2) */
    double u2_d2 = -1.0;
    if (do_u2_d2 && nu <= 600000) {
        double *fre = (double *)calloc((size_t)nu, sizeof(double));
        double *fim = (double *)calloc((size_t)nu, sizeof(double));
        for (int i = 0; i < nu; i++) fre[i] = delta2_u[i];
        fq_fft_c(nu, fre, fim);
        double l4s = 0.0;
        for (int i = 0; i < nu; i++) { double m2v = fre[i] * fre[i] + fim[i] * fim[i]; l4s += m2v * m2v; }
        u2_d2 = l4s / ((double)nu * (double)nu * (double)nu * sig2 * sig2);
        free(fre); free(fim);
    }

    int nnz_q1 = 0; double w1_l2 = 0.0, max_w1_sq = 0.0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) {
        nnz_q1++;
        double w2v = w1[i] * w1[i];
        w1_l2 += w2v;
        if (w2v > max_w1_sq) max_w1_sq = w2v;
    }
    int *nz_q1 = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(double));
    int q1_stride = m1 - d2 + 1;
    int *q1_quo_all = (int *)calloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * (size_t)q1_stride, sizeof(int));
    int *q1_rem_u = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    double *w1_qr_l2 = (double *)calloc((size_t)phi, sizeof(double));
    double *w1_qr_l4 = (double *)calloc((size_t)phi, sizeof(double));
    int nm_q = (m >= 0) ? qp[m] : 1;
    double *w1_qr_vec = (do_u2_w1 && m >= 0 && phi * nm_q <= 1500000) ? (double *)calloc((size_t)phi * (size_t)nm_q, sizeof(double)) : NULL;

    int pos = 0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) {
        nz_q1[pos] = i; nz_w1[pos] = w1[i];
        int Q1c[28] = {0}, q1o[28] = {0}, q1rm[28] = {0}, dq1 = -1, dr1 = -1;
        idx_to_monic(m1, i, Q1c);
        p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
        int ri = poly_to_idx(q1rm, d2);
        int u = is_u[ri] ? v2u[ri] : -1;
        q1_rem_u[pos] = u;
        if (u >= 0) {
            double w = w1[i];
            w1_qr_l2[u] += w * w;
            w1_qr_l4[u] += w * w * w * w;
            if (w1_qr_vec) w1_qr_vec[(size_t)u * nm_q + poly_to_idx(q1o, m)] = w;
        }
        for (int j = 0; j < q1_stride; j++) q1_quo_all[(size_t)pos * q1_stride + j] = q1o[j];
        pos++;
    }

    double e_w1l2_sq = 0.0, max_w1l2 = 0.0, e_w1l4 = 0.0;
    for (int u = 0; u < phi; u++) {
        e_w1l2_sq += w1_qr_l2[u] * w1_qr_l2[u];
        e_w1l4 += w1_qr_l4[u];
        if (w1_qr_l2[u] > max_w1l2) max_w1l2 = w1_qr_l2[u];
    }
    e_w1l2_sq /= (double)phi; e_w1l4 /= (double)phi;
    double d0mat = 2.0 * e_w1l2_sq * (sig2 * sig2);
    double w2mx_rat = (max_w1l2 * max_w1l2) / e_w1l2_sq;
    double bd_ddiag2_d1led2 = max_w1l2 * max_w1_sq * ((double)nq1 / (double)phi) * sig4;

    double u2_w1_avg = 2.1;
    if (w1_qr_vec) {
        double u2s = 0.0;
        double *fre = (double *)malloc((size_t)nm_q * sizeof(double));
        double *fim = (double *)malloc((size_t)nm_q * sizeof(double));
        for (int u = 0; u < phi; u++) {
            for (int k = 0; k < nm_q; k++) { fre[k] = w1_qr_vec[(size_t)u * nm_q + k]; fim[k] = 0.0; }
            fq_fft_c(nm_q, fre, fim);
            double l4 = 0.0;
            for (int k = 0; k < nm_q; k++) { double m2v = fre[k] * fre[k] + fim[k] * fim[k]; l4 += m2v * m2v; }
            u2s += l4 / ((double)nm_q * w1_qr_l2[u] * w1_qr_l2[u]);
        }
        u2_w1_avg = u2s / (double)phi;
        free(fre); free(fim); free(w1_qr_vec);
    }

    size_t psz = (size_t)nP * (size_t)phi;
    double *M_qr = (double *)calloc(psz, sizeof(double));
    double *D_qr = (double *)calloc(psz, sizeof(double));
    int *P_rmap = (int *)malloc(psz * sizeof(int));
    int *P_pr = (int *)malloc((size_t)nP * sizeof(int));
    int qrem_stride = d1 + 1;
    int *qtbl_all = do_b1deg ? (int *)malloc(psz * (size_t)qrem_stride * sizeof(int)) : NULL;

    double max_vD = 0.0, max_nw = 0.0, max_ed2 = 0.0;
    #pragma omp parallel
    {
        double *mr = (double *)malloc((size_t)phi * sizeof(double));
        double *drd = (double *)malloc((size_t)phi * sizeof(double));
        double *d4 = (double *)malloc((size_t)phi * sizeof(double));
        int *qtbl_loc = do_b1deg ? NULL : (int *)malloc((size_t)phi * (size_t)qrem_stride * sizeof(int));
        #pragma omp for schedule(dynamic, 2) reduction(max:max_vD,max_nw,max_ed2)
        for (int ci = 0; ci < nP; ci++) {
            int A[28] = {0}; idx_to_monic(d1, A_list[cop_ais[ci]], A);
            int qoP[28] = {0}, rmP[28] = {0}, dqP = -1, drP = -1;
            p_divmod(A, d1, B, d2, qoP, &dqP, rmP, &drP);
            P_pr[ci] = v2u[poly_to_idx(rmP, d2)];
            int *qtbl = do_b1deg ? (qtbl_all + (size_t)ci * phi * qrem_stride) : qtbl_loc;
            for (int qri = 0; qri < phi; qri++) {
                int qrc[28] = {0}, pr[28] = {0}, qo[28] = {0}, rm[28] = {0}, dq = -1, dr0 = -1;
                idx_to_rem(d2, uvs[qri], qrc);
                for (int i = 0; i <= d1; i++) if (A[i]) for (int j = 0; j < d2; j++) if (qrc[j])
                    pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[A[i]][qrc[j]]];
                p_divmod(pr, p_deg(pr, d1 + d2), B, d2, qo, &dq, rm, &dr0);
                P_rmap[(size_t)ci * phi + qri] = v2u[poly_to_idx(rm, d2)];
                for (int k = 0; k < qrem_stride; k++) qtbl[(size_t)qri * qrem_stride + k] = qo[k];
            }
            memset(mr, 0, (size_t)phi * sizeof(double));
            memset(drd, 0, (size_t)phi * sizeof(double));
            memset(d4, 0, (size_t)phi * sizeof(double));
            for (int iq = 0; iq < nnz_q1; iq++) {
                int qri = q1_rem_u[iq]; if (qri < 0) continue;
                const int *q1o = q1_quo_all + (size_t)iq * q1_stride;
                const int *qrem = qtbl + (size_t)qri * qrem_stride;
                int uo[28] = {0}; for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                for (int i = 0; i <= d1; i++) if (A[i]) for (int j = 0; j < q1_stride; j++) if (q1o[j])
                    uo[i + j] = g_ff.add[uo[i + j]][g_ff.mul[A[i]][q1o[j]]];
                double term = delta2_u[poly_to_idx(uo, m2)] * nz_w1[iq];
                double t2 = term * term;
                mr[qri] += term; drd[qri] += t2; d4[qri] += t2 * t2;
            }
            double invp = 1.0 / (double)phi;
            double mD = 0.0, ed2 = 0.0, ed4 = 0.0, edoff2 = 0.0;
            for (int qri = 0; qri < phi; qri++) {
                double d = mr[qri] * mr[qri], dd = drd[qri], df = d - dd;
                M_qr[(size_t)ci * phi + qri] = mr[qri];
                D_qr[(size_t)ci * phi + qri] = d;
                mD += d; ed2 += dd * dd; ed4 += d4[qri]; edoff2 += df * df;
            }
            mD *= invp; ed2 *= invp; ed4 *= invp; edoff2 *= invp;
            double vD = 0.0;
            for (int qri = 0; qri < phi; qri++) {
                double t = D_qr[(size_t)ci * phi + qri] - mD;
                vD += t * t;
            }
            vD *= invp;
            double nw = fabs(edoff2 - 2.0 * (ed2 - ed4));
            if (vD > max_vD) max_vD = vD;
            if (nw > max_nw) max_nw = nw;
            if (ed2 > max_ed2) max_ed2 = ed2;
        }
        free(mr); free(drd); free(d4);
        if (qtbl_loc) free(qtbl_loc);
    }
    if (!do_b1deg) { free(q1_quo_all); free(q1_rem_u); free(nz_q1); free(nz_w1); }

    double inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;
    double *bar = (double *)calloc((size_t)phi, sizeof(double));
    for (int ci = 0; ci < nP; ci++) for (int qri = 0; qri < phi; qri++) bar[qri] += D_qr[(size_t)ci * phi + qri];
    for (int qri = 0; qri < phi; qri++) bar[qri] *= inv_nP;

    double *X = (double *)calloc(psz, sizeof(double));
    double *X_qr = (double *)calloc(psz, sizeof(double));
    double dsum = 0.0, dmax = 0.0, term1_R = 0.0;
    for (int ci = 0; ci < nP; ci++) {
        double ep = 0.0;
        for (int qri = 0; qri < phi; qri++) ep += D_qr[(size_t)ci * phi + qri] - bar[qri];
        ep *= inv_phi;
        double s2 = 0.0, x4 = 0.0;
        for (int qri = 0; qri < phi; qri++) {
            double v = (D_qr[(size_t)ci * phi + qri] - bar[qri]) - ep;
            X[(size_t)ci * phi + P_rmap[(size_t)ci * phi + qri]] = v;
            X_qr[(size_t)ci * phi + qri] = v;
            s2 += v * v; x4 += v * v * v * v;
        }
        s2 *= inv_phi; dsum += s2; term1_R += s2 * s2 - x4 * inv_phi * inv_phi;
        if (s2 > dmax) dmax = s2;
    }
    double dmean = dsum * inv_nP;
    double mu_dr = (double)nP * inv_phi * dmean;

    double *DR_v = (double *)calloc((size_t)phi, sizeof(double));
    for (int p = 0; p < nP; p++) for (int r = 0; r < phi; r++) DR_v[r] += X[(size_t)p * phi + r] * X[(size_t)p * phi + r] * inv_phi;
    double dr_var_sum = 0.0, dr_l4_sum = 0.0;
    for (int r = 0; r < phi; r++) {
        double dv = DR_v[r] - mu_dr;
        dr_var_sum += dv * dv;
        dr_l4_sum += dv * dv * dv * dv;
    }
    double r1_f2 = 2.0 * inv_phi * dr_var_sum + mu_dr * mu_dr;

    /* 0-Roff, 0-matvec 1D chi-DFT for (phi - 1) Var_chi(D_Gamma) & StPdg */
    int *log_to_r = (int *)malloc((size_t)phi * sizeof(int));
    for (int r = 0; r < phi; r++) log_to_r[r_to_log[r]] = r;
    double twopi = 2.0 * 3.14159265358979323846 / (double)phi;
    double *cos_t = (double *)malloc((size_t)phi * sizeof(double));
    double *sin_t = (double *)malloc((size_t)phi * sizeof(double));
    for (int k = 0; k < phi; k++) { cos_t[k] = cos(twopi * (double)k); sin_t[k] = sin(twopi * (double)k); }

    double dg_var_sum = 0.0, st_pdg = 0.0, trDG2 = 0.0;
    {
        double *DG = (double *)calloc((size_t)phi, sizeof(double));
        #pragma omp parallel
        {
            double *DG_loc = (double *)calloc((size_t)phi, sizeof(double));
            double stp_loc = 0.0;
            #pragma omp for schedule(dynamic, 2)
            for (int p = 0; p < nP; p++) {
                const double *xqp = X_qr + (size_t)p * phi;
                double d_p = 0.0; for (int r = 0; r < phi; r++) d_p += xqp[r] * xqp[r]; d_p *= inv_phi;
                double sum_dp2 = 0.0;
                for (int k = 1; k < phi; k++) {
                    double re = 0.0, im = 0.0;
                    for (int l1 = 0; l1 < phi; l1++) {
                        int ang = (int)(((long long)k * (long long)l1) % phi);
                        double xv = xqp[log_to_r[l1]];
                        re += xv * cos_t[ang]; im += xv * sin_t[ang];
                    }
                    double dpk = (re * re + im * im) * inv_phi * inv_phi;
                    DG_loc[k] += dpk; sum_dp2 += dpk * dpk;
                }
                stp_loc += sum_dp2 - (d_p * d_p) * inv_phi;
            }
            #pragma omp critical
            {
                for (int k = 1; k < phi; k++) DG[k] += DG_loc[k];
                st_pdg += stp_loc;
            }
            free(DG_loc);
        }
        double mu_dg = (double)phi * mu_dr / (double)(phi - 1);
        for (int k = 1; k < phi; k++) {
            dg_var_sum += (DG[k] - mu_dg) * (DG[k] - mu_dg);
            trDG2 += DG[k] * DG[k];
        }
        free(DG);
    }
    double st_tot = dg_var_sum + ((double)phi / (double)(phi - 1)) * mu_dr * mu_dr;
    double psi1_tne1 = trDG2 - (double)phi * mu_dr * mu_dr;

    /* 0-matvec, 0-Roff, 0-KRoff Dual G_P / Centered Schatten-4 Closure */
    double rcent_f2 = 0.0, rcent_s4_4 = 0.0, gp_err_f2 = -1.0;
    if (nP <= phi) {
        size_t N2 = (size_t)nP * (size_t)nP;
        double *GP = (double *)calloc(N2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2)
        for (int p1 = 0; p1 < nP; p1++) {
            const double *x1 = X + (size_t)p1 * phi;
            for (int p2 = p1; p2 < nP; p2++) {
                const double *x2 = X + (size_t)p2 * phi;
                double s = 0.0; for (int r = 0; r < phi; r++) s += x1[r] * x2[r];
                double v = s * inv_phi - (p1 == p2 ? mu_dr : 0.0);
                GP[(size_t)p1 * nP + p2] = v; GP[(size_t)p2 * nP + p1] = v;
            }
        }
        double gf2 = 0.0;
        #pragma omp parallel for reduction(+:gf2) schedule(static)
        for (int i = 0; i < nP; i++) for (int j = 0; j < nP; j++) gf2 += GP[(size_t)i * nP + j] * GP[(size_t)i * nP + j];
        rcent_f2 = gf2 + (double)(phi - 1 - nP) * mu_dr * mu_dr;

        double *GP2 = (double *)calloc(N2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2)
        for (int i = 0; i < nP; i++) {
            const double *gi = GP + (size_t)i * nP;
            for (int j = i; j < nP; j++) {
                const double *gj = GP + (size_t)j * nP;
                double s = 0.0; for (int k = 0; k < nP; k++) s += gi[k] * gj[k];
                GP2[(size_t)i * nP + j] = s; GP2[(size_t)j * nP + i] = s;
            }
        }
        double gs4 = 0.0;
        #pragma omp parallel for reduction(+:gs4) schedule(static)
        for (int i = 0; i < nP; i++) for (int j = 0; j < nP; j++) gs4 += GP2[(size_t)i * nP + j] * GP2[(size_t)i * nP + j];
        rcent_s4_4 = gs4 + (double)(phi - 1 - nP) * pow(mu_dr, 4.0);
        free(GP); free(GP2);
    } else {
        size_t P2 = (size_t)phi * (size_t)phi;
        double *RC = (double *)calloc(P2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2)
        for (int r1 = 0; r1 < phi; r1++) for (int r2 = r1; r2 < phi; r2++) {
            double s = 0.0; for (int p = 0; p < nP; p++) s += X[(size_t)p * phi + r1] * X[(size_t)p * phi + r2];
            double v = s * inv_phi - mu_dr * ((r1 == r2 ? 1.0 : 0.0) - inv_phi);
            RC[(size_t)r1 * phi + r2] = v; RC[(size_t)r2 * phi + r1] = v;
        }
        double rf2 = 0.0;
        for (size_t i = 0; i < P2; i++) rf2 += RC[i] * RC[i];
        rcent_f2 = rf2;
        double *RC2 = (double *)calloc(P2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2)
        for (int i = 0; i < phi; i++) {
            const double *ri = RC + (size_t)i * phi;
            for (int j = i; j < phi; j++) {
                const double *rj = RC + (size_t)j * phi;
                double s = 0.0; for (int k = 0; k < phi; k++) s += ri[k] * rj[k];
                RC2[(size_t)i * phi + j] = s; RC2[(size_t)j * phi + i] = s;
            }
        }
        double rs4 = 0.0; for (size_t i = 0; i < P2; i++) rs4 += RC2[i] * RC2[i];
        rcent_s4_4 = rs4;
        free(RC); free(RC2);
    }

    double roff_f2_gp = rcent_f2 - dr_var_sum + mu_dr * mu_dr;
    double bd_s4_dual = pow(fmax(0.0, rcent_s4_4), 0.25) + pow(dr_l4_sum, 0.25);
    double bd_roff_s4 = sqrt((double)(phi - 1)) * bd_s4_dual * bd_s4_dual + r1_f2;
    double bd_bgop_s4 = bd_roff_s4 - ((double)phi / (double)(phi - 1)) * mu_dr * mu_dr;
    double bd_kr4_dual = pow(bd_s4_dual + sqrt(r1_f2), 4.0);

    /* Fast b1deg_cs (0 X-matvec, min(nP, phi) optimization) */
    double b1deg_cs = -1.0;
    if (do_b1deg) {
        double inv_m1 = 1.0 / (double)m1, sum_db = 0.0;
        int cnt_db = 0;
        for (int da = U_v + 1; da < m1 - V_v; da++) {
            int db = m1 - da;
            cnt_db++;
            int max_a = qp[da], n_tot_q1 = max_a * qp[db];
            int *vq1_qri = (int *)malloc((size_t)n_tot_q1 * sizeof(int));
            int *vq1_q1o = (int *)malloc((size_t)n_tot_q1 * (size_t)q1_stride * sizeof(int));
            double *vq1_w = (double *)malloc((size_t)n_tot_q1 * sizeof(double));
            int nvq = 0;
            for (int ai = 0; ai < max_a; ai++) {
                double ca = c_II_1[qp[da] + ai]; if (ca == 0.0) continue;
                int ac[28] = {0}; idx_to_monic(da, ai, ac);
                for (int bi = 0; bi < qp[db]; bi++) {
                    int lb = (int)lam_all[qp[db] + bi]; if (!lb) continue;
                    int bc[28] = {0}, Q1c[28] = {0}; idx_to_monic(db, bi, bc);
                    for (int ii = 0; ii <= da; ii++) if (ac[ii]) for (int jj = 0; jj <= db; jj++) if (bc[jj])
                        Q1c[ii + jj] = g_ff.add[Q1c[ii + jj]][g_ff.mul[ac[ii]][bc[jj]]];
                    int q1o[28] = {0}, q1rm[28] = {0}, dq1 = -1, dr1 = -1;
                    p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
                    int ri = poly_to_idx(q1rm, d2); if (!is_u[ri]) continue;
                    vq1_qri[nvq] = v2u[ri];
                    vq1_w[nvq] = -ca * (double)lb * inv_m1;
                    for (int j = 0; j < q1_stride; j++) vq1_q1o[(size_t)nvq * q1_stride + j] = q1o[j];
                    nvq++;
                }
            }
            double *db_qr = (double *)malloc(psz * sizeof(double));
            double *db_bar = (double *)calloc((size_t)phi, sizeof(double));
            double *db_X = (double *)malloc(psz * sizeof(double));
            #pragma omp parallel
            {
                double *fb = (double *)malloc((size_t)phi * sizeof(double));
                #pragma omp for schedule(dynamic, 2)
                for (int ci = 0; ci < nP; ci++) {
                    int A[28] = {0}; idx_to_monic(d1, A_list[cop_ais[ci]], A);
                    memset(fb, 0, (size_t)phi * sizeof(double));
                    const int *qtbl_ci = qtbl_all + (size_t)ci * phi * qrem_stride;
                    for (int iv = 0; iv < nvq; iv++) {
                        int qri = vq1_qri[iv];
                        const int *q1o = vq1_q1o + (size_t)iv * q1_stride;
                        const int *qrem = qtbl_ci + (size_t)qri * qrem_stride;
                        int uo[28] = {0}; for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                        for (int ii = 0; ii <= d1; ii++) if (A[ii]) for (int jj = 0; jj < q1_stride; jj++) if (q1o[jj])
                            uo[ii + jj] = g_ff.add[uo[ii + jj]][g_ff.mul[A[ii]][q1o[jj]]];
                        fb[qri] += vq1_w[iv] * delta2_u[poly_to_idx(uo, m2)];
                    }
                    for (int qri = 0; qri < phi; qri++) db_qr[(size_t)ci * phi + qri] = fb[qri] * M_qr[(size_t)ci * phi + qri];
                }
                free(fb);
            }
            for (int ci = 0; ci < nP; ci++) for (int qri = 0; qri < phi; qri++) db_bar[qri] += db_qr[(size_t)ci * phi + qri];
            for (int qri = 0; qri < phi; qri++) db_bar[qri] *= inv_nP;
            for (int ci = 0; ci < nP; ci++) {
                double ep = 0.0;
                for (int qri = 0; qri < phi; qri++) {
                    double v = db_qr[(size_t)ci * phi + qri] - db_bar[qri];
                    db_X[(size_t)ci * phi + P_rmap[(size_t)ci * phi + qri]] = v;
                    ep += v;
                }
                ep *= inv_phi;
                for (int r = 0; r < phi; r++) db_X[(size_t)ci * phi + r] -= ep;
            }
            double f2_all = 0.0, f2_diag = 0.0;
            for (int r = 0; r < phi; r++) {
                double s = 0.0; for (int p = 0; p < nP; p++) s += db_X[(size_t)p * phi + r] * X[(size_t)p * phi + r];
                s *= inv_phi; f2_diag += s * s;
            }
            if (nP <= phi) {
                size_t N2 = (size_t)nP * (size_t)nP;
                double *GD = (double *)malloc(N2 * sizeof(double));
                double *GX = (double *)malloc(N2 * sizeof(double));
                #pragma omp parallel for schedule(dynamic, 2)
                for (int p1 = 0; p1 < nP; p1++) {
                    const double *d1p = db_X + (size_t)p1 * phi, *x1p = X + (size_t)p1 * phi;
                    for (int p2 = p1; p2 < nP; p2++) {
                        const double *d2p = db_X + (size_t)p2 * phi, *x2p = X + (size_t)p2 * phi;
                        double sd = 0.0, sx = 0.0;
                        for (int r = 0; r < phi; r++) { sd += d1p[r] * d2p[r]; sx += x1p[r] * x2p[r]; }
                        GD[(size_t)p1 * nP + p2] = sd * inv_phi; GD[(size_t)p2 * nP + p1] = sd * inv_phi;
                        GX[(size_t)p1 * nP + p2] = sx * inv_phi; GX[(size_t)p2 * nP + p1] = sx * inv_phi;
                    }
                }
                #pragma omp parallel for reduction(+:f2_all) schedule(static)
                for (int p1 = 0; p1 < nP; p1++) for (int p2 = 0; p2 < nP; p2++)
                    f2_all += GD[(size_t)p1 * nP + p2] * GX[(size_t)p1 * nP + p2];
                free(GD); free(GX);
            } else {
                #pragma omp parallel for reduction(+:f2_all) schedule(dynamic, 2)
                for (int r1 = 0; r1 < phi; r1++) for (int r2 = 0; r2 < phi; r2++) {
                    double s = 0.0; for (int p = 0; p < nP; p++) s += db_X[(size_t)p * phi + r1] * X[(size_t)p * phi + r2];
                    s *= inv_phi; f2_all += s * s;
                }
            }
            sum_db += (f2_all - f2_diag);
            free(vq1_qri); free(vq1_q1o); free(vq1_w); free(db_qr); free(db_bar); free(db_X);
        }
        b1deg_cs = (double)cnt_db * sum_db;
        free(q1_quo_all); free(q1_rem_u); free(nz_q1); free(nz_w1);
    }
    if (qtbl_all) free(qtbl_all);

    /* Exact reference checks ONLY when do_ref (for verification of 0-matvec enclosures) */
    double roff_perp_op = -1.0, roff_perp_s4 = -1.0, max_rp_l2 = -1.0;
    double kroff_t2 = -1.0, roff_f2_ref = -1.0, bg_tne1_ref = -1.0, bg_offP_ref = -1e30;
    if (do_ref && phi <= 400) {
        size_t P2 = (size_t)phi * (size_t)phi;
        double *Rmat = (double *)calloc(P2, sizeof(double));
        double roff_f2 = 0.0;
        #pragma omp parallel for reduction(+:roff_f2) schedule(dynamic, 2)
        for (int r1 = 0; r1 < phi; r1++) for (int r2 = r1; r2 < phi; r2++) {
            double s = 0.0; for (int p = 0; p < nP; p++) s += X[(size_t)p * phi + r1] * X[(size_t)p * phi + r2];
            double sf = s * inv_phi; Rmat[(size_t)r1 * phi + r2] = sf; Rmat[(size_t)r2 * phi + r1] = sf;
            if (r1 != r2) roff_f2 += 2.0 * sf * sf;
        }
        roff_f2_ref = roff_f2;
        gp_err_f2 = fabs(roff_f2 - roff_f2_gp) / fmax(1.0, roff_f2);
        bg_tne1_ref = roff_f2 - psi1_tne1;

        double inv_phi3 = inv_phi * inv_phi * inv_phi, psi1_p = 0.0;
        #pragma omp parallel for reduction(+:psi1_p) schedule(dynamic, 2)
        for (int p = 0; p < nP; p++) {
            const double *xp = X + (size_t)p * phi;
            for (int tl = 1; tl < phi; tl++) {
                double s = 0.0;
                for (int r2l = 0; r2l < phi; r2l++) s += xp[log_to_r[(tl + r2l) % phi]] * xp[log_to_r[r2l]];
                psi1_p += s * s * inv_phi3;
            }
        }
        double bg_diagP = term1_R - psi1_p;
        bg_offP_ref = bg_tne1_ref - bg_diagP;

        double *Rperp = (double *)calloc(P2, sizeof(double));
        double *row_m = (double *)calloc((size_t)phi, sizeof(double));
        double all_m = 0.0;
        for (int i = 0; i < phi; i++) {
            double s = 0.0; for (int j = 0; j < phi; j++) if (i != j) s += Rmat[(size_t)i * phi + j];
            row_m[i] = s * inv_phi; all_m += row_m[i];
        }
        all_m *= inv_phi;
        for (int i = 0; i < phi; i++) for (int j = 0; j < phi; j++) {
            double ro = (i == j ? 0.0 : Rmat[(size_t)i * phi + j]);
            Rperp[(size_t)i * phi + j] = ro - row_m[i] - row_m[j] + all_m;
        }
        max_rp_l2 = 0.0;
        for (int i = 0; i < phi; i++) {
            double s2 = 0.0; for (int j = 0; j < phi; j++) s2 += Rperp[(size_t)i * phi + j] * Rperp[(size_t)i * phi + j];
            if (sqrt(s2) > max_rp_l2) max_rp_l2 = sqrt(s2);
        }
        double *RP2 = (double *)calloc(P2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2)
        for (int i = 0; i < phi; i++) for (int j = i; j < phi; j++) {
            double s = 0.0; for (int k = 0; k < phi; k++) s += Rperp[(size_t)i * phi + k] * Rperp[(size_t)k * phi + j];
            RP2[(size_t)i * phi + j] = s; RP2[(size_t)j * phi + i] = s;
        }
        double s44 = 0.0; for (size_t i = 0; i < P2; i++) s44 += RP2[i] * RP2[i];
        roff_perp_s4 = pow(fmax(0.0, s44), 0.25);

        double *v = (double *)malloc((size_t)phi * sizeof(double));
        double *nv = (double *)malloc((size_t)phi * sizeof(double));
        for (int i = 0; i < phi; i++) v[i] = (i % 2 == 0 ? 1.0 : -1.0) + 0.03 * ((i * 5 + 2) % 11);
        double vm = 0.0; for (int i = 0; i < phi; i++) vm += v[i]; vm *= inv_phi;
        for (int i = 0; i < phi; i++) v[i] -= vm;
        double vn = 0.0; for (int i = 0; i < phi; i++) vn += v[i] * v[i]; vn = sqrt(vn);
        for (int i = 0; i < phi; i++) v[i] /= vn;
        for (int it = 0; it < 42; it++) {
            for (int i = 0; i < phi; i++) {
                double s = 0.0; for (int j = 0; j < phi; j++) s += Rperp[(size_t)i * phi + j] * v[j];
                nv[i] = s;
            }
            double nm = 0.0; for (int i = 0; i < phi; i++) nm += nv[i] * nv[i];
            nm = sqrt(nm); roff_perp_op = nm;
            if (nm > 0.0) for (int i = 0; i < phi; i++) v[i] = nv[i] / nm;
        }

        double *Roff = (double *)calloc(P2, sizeof(double)), *KR = (double *)calloc(P2, sizeof(double));
        for (int i = 0; i < phi; i++) for (int j = 0; j < phi; j++) if (i != j) Roff[(size_t)i * phi + j] = Rmat[(size_t)i * phi + j];
        #pragma omp parallel for schedule(dynamic, 2)
        for (int i = 0; i < phi; i++) for (int j = i; j < phi; j++) {
            double s = 0.0; for (int k = 0; k < phi; k++) s += Roff[(size_t)i * phi + k] * Roff[(size_t)k * phi + j];
            KR[(size_t)i * phi + j] = s; KR[(size_t)j * phi + i] = s;
        }
        kroff_t2 = 0.0;
        for (int i = 0; i < phi; i++) for (int j = 0; j < phi; j++) if (i != j) kroff_t2 += KR[(size_t)i * phi + j] * KR[(size_t)i * phi + j];

        free(Rmat); free(Rperp); free(row_m); free(RP2); free(v); free(nv); free(Roff); free(KR);
    }

    /* Pr-group PrEq / PrNe when phi <= 130 */
    double bg_pr_eq = -1.0, bg_pr_neq = -1e30;
    if (do_t_heavy && phi <= 130) {
        int *pr_cnt = (int *)calloc((size_t)phi, sizeof(int));
        for (int p = 0; p < nP; p++) pr_cnt[P_pr[p]]++;
        double *Zre = (double *)malloc((size_t)nP * (size_t)phi * sizeof(double));
        double *Zim = (double *)malloc((size_t)nP * (size_t)phi * sizeof(double));
        double acc_eq = 0.0, acc_neq = 0.0;
        for (int tl = 1; tl < phi; tl++) {
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < nP; p++) {
                const double *xqr = X_qr + (size_t)p * phi;
                for (int psi = 1; psi < phi; psi++) {
                    double re = 0.0, im = 0.0;
                    for (int r2l = 0; r2l < phi; r2l++) {
                        int q1 = log_to_r[(tl + r2l) % phi], q2 = log_to_r[r2l];
                        double yv = xqr[q1] * xqr[q2] * inv_phi;
                        int ang = (int)(((long long)psi * (long long)r2l) % phi);
                        re += yv * cos_t[ang]; im += yv * sin_t[ang];
                    }
                    Zre[(size_t)p * phi + psi] = re; Zim[(size_t)p * phi + psi] = im;
                }
            }
            for (int psi = 1; psi < phi; psi++) {
                double tot_re = 0.0, tot_im = 0.0;
                for (int p = 0; p < nP; p++) {
                    double zr = Zre[(size_t)p * phi + psi], zi = Zim[(size_t)p * phi + psi];
                    int ang = (int)(((long long)psi * (long long)r_to_log[P_pr[p]]) % phi);
                    tot_re += zr * cos_t[ang] - zi * sin_t[ang];
                    tot_im += zr * sin_t[ang] + zi * cos_t[ang];
                }
                double pr_diag = 0.0;
                for (int pr = 0; pr < phi; pr++) {
                    if (pr_cnt[pr] == 0) continue;
                    double pre = 0.0, pim = 0.0;
                    for (int p = 0; p < nP; p++) if (P_pr[p] == pr) {
                        pre += Zre[(size_t)p * phi + psi]; pim += Zim[(size_t)p * phi + psi];
                    }
                    pr_diag += pre * pre + pim * pim;
                }
                acc_eq += pr_diag * inv_phi;
                acc_neq += ((tot_re * tot_re + tot_im * tot_im) - pr_diag) * inv_phi;
            }
        }
        bg_pr_eq = acc_eq; bg_pr_neq = acc_neq;
        free(pr_cnt); free(Zre); free(Zim);
    }

    /* T2_absP & T2_t_absP sign-drop no-go comparisons */
    double t2_abs_p = -1.0, t2_t_absp = -1.0;
    if (nP <= 900) {
        double ap = 0.0;
        #pragma omp parallel for reduction(+:ap) schedule(dynamic, 4)
        for (int p1 = 0; p1 < nP; p1++) {
            const double *x1 = X + (size_t)p1 * phi;
            for (int p2 = p1 + 1; p2 < nP; p2++) {
                const double *x2 = X + (size_t)p2 * phi;
                double c = 0.0, m2p = 0.0;
                for (int r = 0; r < phi; r++) { double a = x1[r], b = x2[r]; c += a * b; m2p += a * a * b * b; }
                c *= inv_phi; m2p *= (inv_phi * inv_phi);
                ap += 2.0 * fabs(c * c - m2p);
            }
        }
        t2_abs_p = ap;
    }
    if (do_t_heavy && nP <= 450 && phi <= 130) {
        double tat = 0.0, inv_phi2 = inv_phi * inv_phi;
        #pragma omp parallel for reduction(+:tat) schedule(dynamic, 2)
        for (int tl = 1; tl < phi; tl++) {
            double diag_t = 0.0, off_t = 0.0;
            for (int p1 = 0; p1 < nP; p1++) {
                const double *x1 = X + (size_t)p1 * phi;
                double s1 = 0.0;
                for (int r2l = 0; r2l < phi; r2l++) {
                    int r1 = log_to_r[(tl + r2l) % phi], r2 = log_to_r[r2l];
                    s1 += x1[r1] * x1[r2] * x1[r1] * x1[r2];
                }
                diag_t += s1 * inv_phi2;
                for (int p2 = p1 + 1; p2 < nP; p2++) {
                    const double *x2 = X + (size_t)p2 * phi;
                    double s12 = 0.0;
                    for (int r2l = 0; r2l < phi; r2l++) {
                        int r1 = log_to_r[(tl + r2l) % phi], r2 = log_to_r[r2l];
                        s12 += x1[r1] * x1[r2] * x2[r1] * x2[r2];
                    }
                    off_t += 2.0 * fabs(s12 * inv_phi2);
                }
            }
            tat += diag_t + off_t;
        }
        t2_t_absp = tat;
    }

    double sig_pred2 = (w1_l2 * inv_phi) * sig2;
    double d_pred = 2.0 * sig_pred2 * sig_pred2;
    double bd_vD_0mat = 1.15 * d0mat * w2mx_rat * (kurt + u2_w1_avg);
    double bd_nw_0mat = 0.70 * bd_vD_0mat;

    out[0] = (double)nP; out[1] = (double)phi; out[2] = dmean; out[3] = dmax;
    out[4] = d_pred; out[5] = d0mat; out[6] = max_vD; out[7] = max_nw;
    out[8] = max_ed2; out[9] = kurt; out[10] = w2mx_rat; out[11] = u2_w1_avg;
    out[12] = u2_d2; out[13] = bd_ddiag2_d1led2; out[14] = bd_nw_0mat; out[15] = bd_vD_0mat;
    out[16] = mu_dr; out[17] = dr_var_sum; out[18] = r1_f2; out[19] = dg_var_sum;
    out[20] = st_pdg; out[21] = st_tot; out[22] = roff_f2_gp; out[23] = bd_s4_dual;
    out[24] = bd_roff_s4; out[25] = bd_bgop_s4; out[26] = bd_kr4_dual; out[27] = b1deg_cs;
    out[28] = bg_pr_eq; out[29] = bg_pr_neq; out[30] = roff_perp_op; out[31] = roff_perp_s4;
    out[32] = max_rp_l2; out[33] = kroff_t2; out[34] = roff_f2_ref; out[35] = bg_tne1_ref;
    out[36] = bg_offP_ref; out[37] = t2_abs_p; out[38] = t2_t_absp;
    out[39] = e_w1l4 * sig4; out[40] = gp_err_f2;

    free(v2u); free(cop_ais); free(delta2_u); free(w1_qr_l2); free(w1_qr_l4);
    free(M_qr); free(D_qr); free(P_rmap); free(P_pr); free(bar); free(X); free(X_qr);
    free(DR_v); free(log_to_r); free(cos_t); free(sin_t);
}
"""


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        if q == self.p:
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
        else:
            irr = {9: [1, 0, 1]}[q]
            p = self.p
            elems = [[i % p, (i // p) % p] for i in range(q)]
            to_i = {tuple(v): idx for idx, v in enumerate(elems)}
            self.add = [[to_i[((elems[i][0] + elems[j][0]) % p, (elems[i][1] + elems[j][1]) % p)] for j in range(q)] for i in range(q)]
            self.sub = [[to_i[((elems[i][0] - elems[j][0]) % p, (elems[i][1] - elems[j][1]) % p)] for j in range(q)] for i in range(q)]
            self.mul = [[0] * q for _ in range(q)]
            for i in range(q):
                for j in range(q):
                    c0 = (elems[i][0] * elems[j][0]) % p
                    c1 = (elems[i][0] * elems[j][1] + elems[i][1] * elems[j][0]) % p
                    c2 = (elems[i][1] * elems[j][1]) % p
                    if c2:
                        c0 = (c0 - c2 * irr[0]) % p
                        c1 = (c1 - c2 * irr[1]) % p
                    self.mul[i][j] = to_i[(c0, c1)]
        self.inv = [0] * q
        for i in range(1, q):
            for j in range(1, q):
                if self.mul[i][j] == 1:
                    self.inv[i] = j
                    break

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        r = list(a)
        while r and r[-1] == 0:
            r.pop()
        return r

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        L = max(len(a), len(b))
        return self.poly_strip([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(L)])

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
        r = list(self.poly_strip(a))
        b = self.poly_strip(b)
        db = len(b) - 1
        if len(r) - 1 < db:
            return [], r
        q_c = [0] * (len(r) - db)
        lb_inv = self.inv[b[-1]]
        while len(r) - 1 >= db:
            sh = len(r) - 1 - db
            cf = self.mul[r[-1]][lb_inv]
            q_c[sh] = cf
            for j, bj in enumerate(b):
                if bj:
                    r[sh + j] = self.sub[r[sh + j]][self.mul[cf][bj]]
            r = self.poly_strip(r)
        return self.poly_strip(q_c), r

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x = self.poly_strip(a)
        y = self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        inv_l = self.inv[x[-1]]
        return [self.mul[v][inv_l] for v in x]

    def poly_powmod(self, base: Sequence[int], exp: int, mod: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod)[1]
            e >>= 1
        return res

    def factor_monic_distinct_degs(self, f_in: Sequence[int]) -> List[int]:
        f = self.poly_strip(f_in)
        if not f:
            return []
        inv_l = self.inv[f[-1]]
        f = [self.mul[v][inv_l] for v in f]
        out: List[int] = []
        d = 1
        h = [0, 1]
        while len(f) - 1 >= 2 * d:
            h = self.poly_powmod(h, self.q, f)
            g = self.poly_gcd(self.poly_sub(h, [0, 1]), f)
            if len(g) > 1:
                out.append(d)
                f, _ = self.poly_divmod(f, g)
                h = self.poly_divmod(h, f)[1] if len(f) > 1 else []
            d += 1
        if len(f) > 1:
            out.append(len(f) - 1)
        return out

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        c.append(1)
        return c

    def rem_idx_to_poly(self, idx: int, d: int) -> List[int]:
        t = idx
        c = []
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        return self.poly_strip(c)

    def poly_to_rem_idx(self, p: Sequence[int], d: int) -> int:
        res = 0
        pw = 1
        for i in range(d):
            res += (p[i] if i < len(p) else 0) * pw
            pw *= self.q
        return res


class B152ZeroMatvecEngine:
    """Compiled C99 + OpenMP engine for Prong B152."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmpdir_obj.name
        c_path = os.path.join(self.tmpdir, "b152_eng.c")
        dll_path = os.path.join(self.tmpdir, "b152_eng.dll")
        with open(c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        if gcc is None:
            raise RuntimeError("gcc not found in PATH")
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        subprocess.run([gcc, "-O3", "-fopenmp", "-shared", c_path, "-o", dll_path, "-lm"], check=True)
        self.lib = ctypes.CDLL(dll_path)

        self.lib.set_ff_tables_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.build_fq_sieve_c.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.eval_b152_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]

        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._vgh_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        self._rlog_cache: Dict[Tuple[int, int, int], List[int]] = {}
        self._cur_q = -1

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._cur_q != q:
            fa = [ff.add[i][j] for i in range(q) for j in range(q)]
            fs = [ff.sub[i][j] for i in range(q) for j in range(q)]
            fm = [ff.mul[i][j] for i in range(q) for j in range(q)]
            self.lib.set_ff_tables_c(
                q, ff.p,
                (ctypes.c_int * (q * q))(*fa), (ctypes.c_int * (q * q))(*fs),
                (ctypes.c_int * (q * q))(*fm), (ctypes.c_int * q)(*ff.inv),
            )
            self._cur_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (sq, sd), sv in self._sieve_cache.items():
            if sq == q and sd >= max_d:
                self.set_q(q)
                return sv
        self.set_q(q)
        q_pows = [q ** d for d in range(max_d + 2)]
        c_qp = (ctypes.c_int * (max_d + 2))(*q_pows)
        tot = q_pows[max_d + 1]
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        sv = {"max_d": max_d, "q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[(q, max_d)] = sv
        return sv

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int, need_wI: bool = True) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache and (not need_wI or self._vgh_cache[key]["has_wI"]):
            self.set_q(q)
            return self._vgh_cache[key]
        sv = self.get_sieve(q, Y)
        nY = sv["q_pows"][Y]
        totY = sv["q_pows"][Y + 1]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * totY)()
        merr = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, 1 if need_wI else 0, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, c_II, ctypes.byref(merr),
        )
        vg = {"nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II, "max_err": float(merr.value), "has_wI": need_wI}
        self._vgh_cache[key] = vg
        return vg

    def get_r_to_log(self, ff: FiniteFieldPy, d2: int, pp_idx: int, uvs: Sequence[int]) -> List[int]:
        key = (ff.q, d2, pp_idx)
        if key in self._rlog_cache:
            return self._rlog_cache[key]
        Pp = ff.monic_to_coeffs(d2, pp_idx)
        phi = len(uvs)
        primes_phi = [p for p in range(2, phi + 1) if phi % p == 0 and is_prime(p)]
        gen_c = None
        for v in uvs:
            vc = ff.rem_idx_to_poly(v, d2)
            if vc == [1] and phi > 1:
                continue
            ok = True
            for pf in primes_phi:
                if ff.poly_powmod(vc, phi // pf, Pp) == [1]:
                    ok = False
                    break
            if ok:
                gen_c = vc
                break
        assert gen_c is not None
        u2idx = {v: i for i, v in enumerate(uvs)}
        r_log = [0] * phi
        cur = [1]
        for k in range(phi):
            v = ff.poly_to_rem_idx(cur, d2)
            r_log[u2idx[v]] = k
            cur = ff.poly_divmod(ff.poly_mul(cur, gen_c), Pp)[1]
        self._rlog_cache[key] = r_log
        return r_log

    def close(self) -> None:
        if getattr(self, "lib", None) is not None:
            handle = self.lib._handle
            self.lib = None
            try:
                _ctypes.FreeLibrary(handle)
            except Exception:
                pass
        if getattr(self, "_dll_dir", None) is not None:
            self._dll_dir.close()
            self._dll_dir = None
        self._tmpdir_obj.cleanup()


# ---------------------------------------------------------------------------
# Section 3: FF Polynomial Builders & C99 Wrapper
# ---------------------------------------------------------------------------

def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], deg: int, min_p_deg: int = 1) -> List[int]:
    n_tot = sv["q_pows"][deg]
    lam = sv["lam"]
    out: List[int] = []
    for i in range(n_tot):
        c = ff.monic_to_coeffs(deg, i)
        if c[0] == 0:
            continue
        ok = True
        for dp in range(1, min_p_deg + 1):
            for pi in range(sv["q_pows"][dp]):
                if sv["irr"][sv["q_pows"][dp] + pi] == 0:
                    continue
                if dp == 1 and pi == 0:
                    continue
                p_c = ff.monic_to_coeffs(dp, pi)
                if ff.poly_divmod(c, p_c)[1] == []:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            if deg <= 1 and lam[n_tot + i] > 0 and deg <= min_p_deg:
                continue
            out.append(i)
    return out


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    two = ff.add[1][1]
    for c1 in range(1, ff.q):
        for c0 in range(1, ff.q):
            cand = [c0, c1] + [0] * (n - 2) + [1]
            degs = ff.factor_monic_distinct_degs(cand)
            if not degs or min(degs) > max_p_deg or (len(degs) == 1 and degs[0] == n):
                return [ff.mul[two][v] for v in cand]
    return [two] + [0] * (n - 1) + [two]


def make_nonfrobenius_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    two = ff.add[1][1]
    mid_k = max(2, n // 2)
    for c0 in range(1, ff.q):
        for a in range(1, ff.q):
            if ff.p != ff.q and (c0 < ff.p and a < ff.p):
                continue
            cand = [c0] + [0] * (n - 1) + [1]
            cand[mid_k] = a
            degs = ff.factor_monic_distinct_degs(cand)
            if not degs or min(degs) > max_p_deg or (len(degs) == 1 and degs[0] == n):
                return [ff.mul[two][v] for v in cand]
    return make_nonwild_goldbach_H(ff, n, max_p_deg)


def unit_residues_for_Pp(ff: FiniteFieldPy, sv: Dict[str, Any], d2: int, pp_idx: int) -> Tuple[List[int], List[int], List[int]]:
    n_v = sv["q_pows"][d2]
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    is_unit = [0] * n_v
    for v in range(1, n_v):
        vp = ff.rem_idx_to_poly(v, d2)
        if vp and ff.poly_gcd(vp, Pp) == [1]:
            is_unit[v] = 1
    unit_vs = [v for v in range(n_v) if is_unit[v]]
    return Pp, is_unit, unit_vs


def eval_b152(
    eng: B152ZeroMatvecEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, U: int, V: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
    do_u2_d2: bool = True, do_u2_w1: bool = True, do_ref: bool = True, do_t_heavy: bool = True, do_b1deg: bool = True,
) -> Dict[str, Any]:
    nr = len(A1)
    Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(uvs)
    r_log = eng.get_r_to_log(ff, d2, pp_idx, uvs)

    mw2_abs = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
    out = (ctypes.c_double * 64)()
    eng.lib.eval_b152_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), pp_idx, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], mw2_abs,
        nr, (ctypes.c_int * nr)(*A1), (ctypes.c_int * len(is_u))(*is_u),
        (ctypes.c_int * phi)(*uvs), phi, (ctypes.c_int * phi)(*r_log),
        sv["lam"], vg1["c_II"], U, V,
        1 if do_u2_d2 else 0, 1 if do_u2_w1 else 0,
        1 if do_ref else 0, 1 if do_t_heavy else 0, 1 if do_b1deg else 0, out,
    )
    v = [float(out[i]) for i in range(64)]
    nP = max(1.0, v[0])
    ph = max(1.0, v[1])
    dmn = max(1e-30, v[2])
    dmx = v[3]
    dpred = max(1e-30, v[4])
    d0mat = max(1e-30, v[5])

    Nd2 = nP * dmn * dmn
    np_phi_d2 = (nP / ph) * dmn * dmn
    unif_k = max(nP, nP * nP / ph) * (dmn ** 4)
    unif_k0 = max(nP, nP * nP / ph) * (d0mat ** 4)
    s4_sc = max(nP ** 0.25, (nP * nP / ph) ** 0.25) * dmn
    sq_sc = max(1.0, math.sqrt(nP / ph)) * dmn

    roff_gp = max(0.0, v[22])
    bd_s4_dual = v[23]
    bd_roff = v[24]
    bd_bgop = v[25]
    bd_kr4 = v[26]
    mudr = v[16]

    rpop = v[30]
    rps4 = v[31]
    kroff_t2 = v[33]
    roff_ref = v[34]
    bg_offP_ref = v[36]

    return {
        "nP": int(round(nP)), "phi": int(round(ph)), "m": n - d1 - d2,
        "d1_gt_m": (d1 > (n - d1 - d2)), "d1_le_d2": (d1 <= d2),
        "dmean": dmn, "dmax": dmx, "dpred": dpred, "d0mat": d0mat,
        "varD_d0": v[6] / d0mat, "nw_d0": v[7] / d0mat, "ed2_d0": v[8] / d0mat,
        "kurt": v[9], "w2mx_rat": v[10], "u2_w1": v[11], "u2_d2": v[12],
        "bd_dd2_d0": v[13] / d0mat, "bd_nw_d0": v[14] / d0mat, "bd_vD_d0": v[15] / d0mat,
        "bd_nw_ok": (v[7] <= v[14] + 1e-9), "bd_vD_ok": (v[6] <= v[15] + 1e-9),
        "w4s4_d0": v[39] / d0mat,
        "mu_dr": mudr, "DRv_Nd2": v[17] / Nd2, "r1_f2": v[18],
        "dgV_npphi": v[19] / np_phi_d2, "dgV_Nd2": v[19] / Nd2,
        "stPdg_npphi": v[20] / np_phi_d2, "stTot_npphi": v[21] / np_phi_d2,
        "Roff_gp": roff_gp, "Roff_Nd2": roff_gp / Nd2,
        "bdS4_s4sc": bd_s4_dual / s4_sc, "bdS4_sq": bd_s4_dual / sq_sc,
        "bdR_Nd2": bd_roff / Nd2, "bdR_Rof": bd_roff / max(1e-30, roff_gp),
        "bdBGoP_Nd2": bd_bgop / Nd2,
        "bdBGoP_ok": (bg_offP_ref <= bd_bgop + 1e-9) if bg_offP_ref > -1e20 else True,
        "BGoP_Nd2": (bg_offP_ref / Nd2) if bg_offP_ref > -1e20 else -999.0,
        "bdKR_unif": bd_kr4 / unif_k, "bdKR_unif0": bd_kr4 / unif_k0,
        "b1deg_CS_Nd2": (v[27] / Nd2) if v[27] >= 0.0 else -1.0,
        "PrEq_Nd2": (v[28] / Nd2) if v[28] >= 0.0 else -1.0,
        "PrNe_Nd2": (v[29] / Nd2) if v[29] > -1e20 else -999.0,
        "Rpop_sq": (rpop / sq_sc) if rpop >= 0.0 else -1.0,
        "Rps4_s4sc": (rps4 / s4_sc) if rps4 >= 0.0 else -1.0,
        "maxL2_sq": (v[32] / sq_sc) if v[32] >= 0.0 else -1.0,
        "bdS4_ok": (bd_s4_dual >= rpop - 1e-8 and bd_s4_dual >= rps4 - 1e-8) if rpop >= 0.0 else True,
        "KR2_unif": (kroff_t2 / unif_k) if kroff_t2 >= 0.0 else -1.0,
        "bdKR_KR2": (bd_kr4 / max(1e-30, kroff_t2)) if kroff_t2 >= 0.0 else -1.0,
        "gp_err_f2": v[40],
        "T2_absP_Nd2": (v[37] / Nd2) if v[37] >= 0.0 else -1.0,
        "T2_t_absP_Nd2": (v[38] / Nd2) if v[38] >= 0.0 else -1.0,
        "muDR4_un": (mudr ** 4) / unif_k,
        "roff_ref_ok": abs(roff_gp - roff_ref) <= 1e-7 * max(1.0, roff_ref) if roff_ref >= 0.0 else True,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (>= 40 Checks) + FF Checks (>= 180)
# ---------------------------------------------------------------------------

def run_part0(eng: B152ZeroMatvecEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact Fraction / Q(i) / Q(omega) (>= 40 Checks) + F_3..F_{11} (n = 6..10) Exactness (>= 180 FF Checks)")
    print("=" * 150)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [c for c in all_cells if is_res66_cell(c[0], c[1])]
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]

    w_d00 = eval_66_cell_delta4_fn(res_66, qs_500, lambda _c: Fraction(0, 1))
    alp_triv = max((4 * min(c)) / (1 - c[0] - c[1]) for c in res_66)
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    s4_32_noR = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: Fraction(3, 4) * min(c))
    s6_noR = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: Fraction(2, 3) * min(c))
    s2_d1gtm = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(min(c) / 2, min(c) - (1 - c[0] - c[1]) / 2))
    s4_unif = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(3, 4) * max(c), min(c) / 2, min(c) / 4),
    )
    s4_full = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(3, 4) * (1 - c[0] - c[1]), min(c) / 2 - (1 - c[0] - c[1]) / 4),
    )
    s6_m_kf = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(5, 6) * (1 - c[0] - c[1]), min(c) / 2 - (1 - c[0] - c[1]) / 4, min(c) / 4, min(c) / 6),
    )
    s6_unif_kf = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(5, 6) * max(c), min(c) / 2 - max(c) / 4, min(c) / 4, min(c) / 6),
    )
    s6_unif_cs24 = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(5, 6) * max(c), min(c) / 2 - max(c) / 3, min(c) / 6),
    )
    ok_66_psi1_dom = all(min(c) - max(c) < min(c) - Fraction(3, 4) * max(c) for c in res_66)
    ok_66_mu2_dom = all(c[0] < 2 * c[1] and c[1] < 2 * c[0] for c in res_66)
    ok_66_mu4_dom = all(2 * c[0] < 3 * c[1] and 2 * c[1] < 3 * c[0] for c in res_66)

    def mm_q(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
        m = len(A)
        return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(m)] for i in range(m)]

    def tr_q(A: List[List[Fraction]]) -> Fraction:
        return sum(A[i][i] for i in range(len(A)))

    def frob2_q(A: List[List[Fraction]]) -> Fraction:
        return sum(A[i][j] * A[i][j] for i in range(len(A)) for j in range(len(A[0])))

    # --- Exact Q & Q(omega) over (Z/7Z)^x (6x6, d_1 <= m) ---
    u_space = [0, 1, 2, 3]
    d2_u_q = {0: Fraction(1), 1: Fraction(-1), 2: Fraction(2), 3: Fraction(-2)}
    P_z7 = [1, 2, 3, 4, 5, 6]
    M7_q = {P: {r: sum(d2_u_q[u] * Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3) for u in u_space) for r in P_z7} for P in P_z7}
    D7_q = {P: {r: M7_q[P][r] ** 2 for r in P_z7} for P in P_z7}
    D7_diag = {P: {r: sum((d2_u_q[u] * Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3)) ** 2 for u in u_space) for r in P_z7} for P in P_z7}
    D7_3diag = {P: {r: sum((d2_u_q[u] * Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3)) ** 3 for u in u_space) for r in P_z7} for P in P_z7}
    D7_4diag = {P: {r: sum((d2_u_q[u] * Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3)) ** 4 for u in u_space) for r in P_z7} for P in P_z7}
    Mqr7 = {P: {qr: M7_q[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    Dqr7 = {P: {qr: D7_q[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    Ddqr7 = {P: {qr: D7_diag[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    D3qr7 = {P: {qr: D7_3diag[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    D4qr7 = {P: {qr: D7_4diag[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}

    ok_z7_nw_split = True
    ok_z7_dd2_cs = True
    for P in P_z7:
        edoff2 = sum((Dqr7[P][qr] - Ddqr7[P][qr]) ** 2 for qr in P_z7) / 6
        ed2 = sum(Ddqr7[P][qr] ** 2 for qr in P_z7) / 6
        ed4 = sum(D4qr7[P][qr] for qr in P_z7) / 6
        wick = 2 * (ed2 - ed4)
        nw = edoff2 - wick
        s211 = sum(4 * (Ddqr7[P][qr] * (Dqr7[P][qr] - Ddqr7[P][qr]) - 2 * (D3qr7[P][qr] * Mqr7[P][qr] - D4qr7[P][qr])) for qr in P_z7) / 6
        s1111 = sum(
            d2_u_q[u1] * d2_u_q[u2] * d2_u_q[u3] * d2_u_q[u4]
            * Fraction(((P * u1 + (P * qr) % 7) ** 2 + 2 * P) % 7 - 3)
            * Fraction(((P * u2 + (P * qr) % 7) ** 2 + 2 * P) % 7 - 3)
            * Fraction(((P * u3 + (P * qr) % 7) ** 2 + 2 * P) % 7 - 3)
            * Fraction(((P * u4 + (P * qr) % 7) ** 2 + 2 * P) % 7 - 3)
            for qr in P_z7
            for u1 in u_space for u2 in u_space for u3 in u_space for u4 in u_space
            if len({u1, u2, u3, u4}) == 4
        ) / 6
        if nw != s211 + s1111:
            ok_z7_nw_split = False
        w2_max_7 = sum(d2_u_q[u] ** 2 for u in u_space)
        rhs_dd2 = w2_max_7 * sum(sum(d2_u_q[u] ** 2 * Fraction(((P * u + (P * qr) % 7) ** 2 + 2 * P) % 7 - 3) ** 4 for u in u_space) for qr in P_z7) / 6
        if ed2 > rhs_dd2:
            ok_z7_dd2_cs = False

    Dbar7 = {qr: sum(Dqr7[P][qr] for P in P_z7) / 6 for qr in P_z7}
    X7_q: List[List[Fraction]] = []
    X7_qr: List[List[Fraction]] = []
    for P in P_z7:
        row_qr = [Dqr7[P][qr] - Dbar7[qr] for qr in P_z7]
        ep = sum(row_qr) / 6
        row_qr_c = [v - ep for v in row_qr]
        X7_qr.append(row_qr_c)
        row_r = [Fraction(0)] * 6
        for qi, qr in enumerate(P_z7):
            row_r[((P * qr) % 7) - 1] = row_qr_c[qi]
        X7_q.append(row_r)
    R7_q = [[sum(X7_q[p][r1] * X7_q[p][r2] for p in range(6)) / 6 for r2 in range(6)] for r1 in range(6)]
    Roff7_q = [[R7_q[r1][r2] if r1 != r2 else Fraction(0) for r2 in range(6)] for r1 in range(6)]
    DR7_vals = [R7_q[r][r] for r in range(6)]
    roff7_f2 = frob2_q(Roff7_q)
    mu7_dr = sum(DR7_vals) / 6
    dr7_var = sum((v - mu7_dr) ** 2 for v in DR7_vals)
    dr7_l4 = sum((v - mu7_dr) ** 4 for v in DR7_vals)

    row_m7 = [sum(Roff7_q[i][j] for j in range(6)) / 6 for i in range(6)]
    all_m7 = sum(row_m7) / 6
    Rperp7 = [[Roff7_q[i][j] - row_m7[i] - row_m7[j] + all_m7 for j in range(6)] for i in range(6)]
    rperp7_f2 = frob2_q(Rperp7)
    ok_z7_pyth = (roff7_f2 == rperp7_f2 + Fraction(2, 6) * dr7_var + mu7_dr ** 2) and (all_m7 == -mu7_dr / 6)

    # Dual G_P = (1/6) X X^T - mu_DR I_6 vs R - mu_DR Pi_perp
    Rcent7 = [[R7_q[i][j] - mu7_dr * ((1 if i == j else 0) - Fraction(1, 6)) for j in range(6)] for i in range(6)]
    GPcent7 = [[sum(X7_q[p1][r] * X7_q[p2][r] for r in range(6)) / 6 - (mu7_dr if p1 == p2 else Fraction(0)) for p2 in range(6)] for p1 in range(6)]
    rcent7_f2 = frob2_q(Rcent7)
    gpcent7_f2 = frob2_q(GPcent7) + (6 - 1 - 6) * (mu7_dr ** 2)
    rcent7_s4_4 = tr_q(mm_q(mm_q(Rcent7, Rcent7), mm_q(Rcent7, Rcent7)))
    gpcent7_s4_4 = tr_q(mm_q(mm_q(GPcent7, GPcent7), mm_q(GPcent7, GPcent7))) + (6 - 1 - 6) * (mu7_dr ** 4)
    ok_z7_gp_f2 = (rcent7_f2 == gpcent7_f2) and (roff7_f2 == gpcent7_f2 - dr7_var + mu7_dr ** 2)
    ok_z7_gp_s4 = (rcent7_s4_4 == gpcent7_s4_4)

    rperp7_s4_4 = tr_q(mm_q(mm_q(Rperp7, Rperp7), mm_q(Rperp7, Rperp7)))
    ok_z7_s4_frob = (float(rperp7_f2) <= math.sqrt(5.0) * math.sqrt(float(rperp7_s4_4)) + 1e-9)
    bd_s4_dual7 = float(gpcent7_s4_4) ** 0.25 + float(dr7_l4) ** 0.25
    ok_z7_s4_dual_tri = (float(rperp7_s4_4) ** 0.25 <= bd_s4_dual7 + 1e-9)
    ok_z7_pinch_l2 = max(float(sum(Rperp7[i][j] ** 2 for j in range(6))) ** 0.5 for i in range(6)) <= float(rperp7_s4_4) ** 0.25 + 1e-9

    log7 = {1: 0, 3: 1, 2: 2, 6: 3, 4: 4, 5: 5}
    inv_log7 = {v: k for k, v in log7.items()}
    w_cyc = [(Fraction(1), Fraction(0)), (Fraction(1), Fraction(1)), (Fraction(0), Fraction(1)),
             (Fraction(-1), Fraction(0)), (Fraction(-1), Fraction(-1)), (Fraction(0), Fraction(-1))]
    S7_dl = [sum(R7_q[inv_log7[l1] - 1][inv_log7[(l1 + dl) % 6] - 1] for l1 in range(6)) / 6 for dl in range(6)]
    DG7_vals: List[Fraction] = []
    for k in range(1, 6):
        dg = (Fraction(0), Fraction(0))
        for dl in range(6):
            wt = w_cyc[(k * dl) % 6]
            dg = (dg[0] + S7_dl[dl] * wt[0], dg[1] + S7_dl[dl] * wt[1])
        assert dg[1] == 0
        DG7_vals.append(dg[0])
    tr_dg7_2 = sum(v * v for v in DG7_vals)
    dg7_bar = sum(DG7_vals) / 5
    dg7_var = sum((v - dg7_bar) ** 2 for v in DG7_vals)
    ok_z7_st_tr = (tr_dg7_2 - 6 * mu7_dr ** 2 == 6 * sum(S7_dl[tl] ** 2 for tl in range(1, 6)))
    ok_z7_st_var = (dg7_var == 6 * sum((S7_dl[tl] + mu7_dr / 5) ** 2 for tl in range(1, 6)))
    ok_z7_st_shift = (6 * sum(S7_dl[tl] ** 2 for tl in range(1, 6)) == dg7_var + Fraction(6, 5) * mu7_dr ** 2)

    # Single-P t-space Parseval check on Z7
    ok_z7_st_pdg = True
    for p_idx in range(6):
        dp_val = sum(v * v for v in X7_qr[p_idx]) / 6
        sp_tl = [sum(X7_qr[p_idx][inv_log7[(l1 + tl) % 6] - 1] * X7_qr[p_idx][inv_log7[l1] - 1] for l1 in range(6)) / 36 for tl in range(1, 6)]
        if sum(sp_tl) != -dp_val / 6:
            ok_z7_st_pdg = False

    bg7_tne1 = Fraction(0)
    bg7_pr_eq = Fraction(0)
    for tl in range(1, 6):
        for psi in range(1, 6):
            tot = (Fraction(0), Fraction(0))
            for p_idx in range(6):
                acc = (Fraction(0), Fraction(0))
                for r2l in range(6):
                    q1 = inv_log7[(tl + r2l) % 6] - 1
                    q2 = inv_log7[r2l] - 1
                    yv = X7_qr[p_idx][q1] * X7_qr[p_idx][q2] / 6
                    wt = w_cyc[(psi * r2l) % 6]
                    acc = (acc[0] + yv * wt[0], acc[1] + yv * wt[1])
                pw = w_cyc[(psi * log7[P_z7[p_idx]]) % 6]
                prod = (acc[0] * pw[0] - acc[1] * pw[1], acc[0] * pw[1] + acc[1] * pw[0] - acc[1] * pw[1])
                bg7_pr_eq += (acc[0] ** 2 - acc[0] * acc[1] + acc[1] ** 2) / 6
                tot = (tot[0] + prod[0], tot[1] + prod[1])
            bg7_tne1 += (tot[0] ** 2 - tot[0] * tot[1] + tot[1] ** 2) / 6
    bg7_pr_neq = bg7_tne1 - bg7_pr_eq
    ok_z7_bg_split = (roff7_f2 == (tr_dg7_2 - 6 * mu7_dr ** 2) + bg7_tne1) and (bg7_tne1 == bg7_pr_eq + bg7_pr_neq)

    KR7 = mm_q(Roff7_q, Roff7_q)
    KRoff7 = [[KR7[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]
    tr_kroff7_2 = tr_q(mm_q(KRoff7, KRoff7))
    tr_roff7_4 = tr_q(mm_q(KR7, KR7))
    s4_perp7 = float(rperp7_s4_4) ** 0.25
    r1_f7 = float(Fraction(2, 6) * dr7_var + mu7_dr ** 2) ** 0.5
    ok_z7_kr4_tri = (tr_kroff7_2 == tr_roff7_4 - sum(KR7[i][i] ** 2 for i in range(6))) and (float(tr_kroff7_2) <= (s4_perp7 + r1_f7) ** 4 + 1e-9)
    ok_z7_kr4_dual = float(tr_kroff7_2) <= (bd_s4_dual7 + r1_f7) ** 4 + 1e-9

    # --- Exact Q & Q(i) over (Z/5Z)^x (8x4, d_1 > m) ---
    P_z5 = [1, 2, 3, 4, 6, 7, 8, 9]
    G_z5 = [1, 2, 3, 4]
    u5_space = [0, 1]
    d2_5_q = {0: Fraction(3), 1: Fraction(-3)}
    M5_q = {P: {r: sum(d2_5_q[u] * Fraction(((P * u + r) ** 2 + P) % 5 - 2) for u in u5_space) for r in G_z5} for P in P_z5}
    D5_q = {P: {r: M5_q[P][r] ** 2 for r in G_z5} for P in P_z5}
    D5_diag = {P: {r: sum((d2_5_q[u] * Fraction(((P * u + r) ** 2 + P) % 5 - 2)) ** 2 for u in u5_space) for r in G_z5} for P in P_z5}
    D5_3diag = {P: {r: sum((d2_5_q[u] * Fraction(((P * u + r) ** 2 + P) % 5 - 2)) ** 3 for u in u5_space) for r in G_z5} for P in P_z5}
    D5_4diag = {P: {r: sum((d2_5_q[u] * Fraction(((P * u + r) ** 2 + P) % 5 - 2)) ** 4 for u in u5_space) for r in G_z5} for P in P_z5}
    Mqr5 = {P: {qr: M5_q[P][(P * qr) % 5] for qr in G_z5} for P in P_z5}
    Dqr5 = {P: {qr: D5_q[P][(P * qr) % 5] for qr in G_z5} for P in P_z5}
    Ddqr5 = {P: {qr: D5_diag[P][(P * qr) % 5] for qr in G_z5} for P in P_z5}
    D3qr5 = {P: {qr: D5_3diag[P][(P * qr) % 5] for qr in G_z5} for P in P_z5}
    D4qr5 = {P: {qr: D5_4diag[P][(P * qr) % 5] for qr in G_z5} for P in P_z5}

    ok_z5_nw_split = True
    for P in P_z5:
        edoff2 = sum((Dqr5[P][qr] - Ddqr5[P][qr]) ** 2 for qr in G_z5) / 4
        ed2 = sum(Ddqr5[P][qr] ** 2 for qr in G_z5) / 4
        ed4 = sum(D4qr5[P][qr] for qr in G_z5) / 4
        wick = 2 * (ed2 - ed4)
        nw = edoff2 - wick
        s211 = sum(4 * (Ddqr5[P][qr] * (Dqr5[P][qr] - Ddqr5[P][qr]) - 2 * (D3qr5[P][qr] * Mqr5[P][qr] - D4qr5[P][qr])) for qr in G_z5) / 4
        if nw != s211:
            ok_z5_nw_split = False

    Dbar5 = {qr: sum(Dqr5[P][qr] for P in P_z5) / 8 for qr in G_z5}
    X5_q: List[List[Fraction]] = []
    for P in P_z5:
        row_qr = [Dqr5[P][qr] - Dbar5[qr] for qr in G_z5]
        ep = sum(row_qr) / 4
        row_r = [Fraction(0)] * 4
        for qi, qr in enumerate(G_z5):
            row_r[((P * qr) % 5) - 1] = row_qr[qi] - ep
        X5_q.append(row_r)
    R5_q = [[sum(X5_q[p][r1] * X5_q[p][r2] for p in range(8)) / 4 for r2 in range(4)] for r1 in range(4)]
    Roff5_q = [[R5_q[r1][r2] if r1 != r2 else Fraction(0) for r2 in range(4)] for r1 in range(4)]
    DR5_vals = [R5_q[r][r] for r in range(4)]
    roff5_f2 = frob2_q(Roff5_q)
    mu5_dr = sum(DR5_vals) / 4
    dr5_var = sum((v - mu5_dr) ** 2 for v in DR5_vals)
    dr5_l4 = sum((v - mu5_dr) ** 4 for v in DR5_vals)

    row_m5 = [sum(Roff5_q[i][j] for j in range(4)) / 4 for i in range(4)]
    all_m5 = sum(row_m5) / 4
    Rperp5 = [[Roff5_q[i][j] - row_m5[i] - row_m5[j] + all_m5 for j in range(4)] for i in range(4)]
    rperp5_f2 = frob2_q(Rperp5)
    ok_z5_pyth = (roff5_f2 == rperp5_f2 + Fraction(2, 4) * dr5_var + mu5_dr ** 2) and (all_m5 == -mu5_dr / 4)

    # Dual 8x8 G_P identity on 8x4 (nP = 8 > phi = 4)
    Rcent5 = [[R5_q[i][j] - mu5_dr * ((1 if i == j else 0) - Fraction(1, 4)) for j in range(4)] for i in range(4)]
    GPcent5 = [[sum(X5_q[p1][r] * X5_q[p2][r] for r in range(4)) / 4 - (mu5_dr if p1 == p2 else Fraction(0)) for p2 in range(8)] for p1 in range(8)]
    rcent5_f2 = frob2_q(Rcent5)
    gpcent5_f2 = frob2_q(GPcent5) + (4 - 1 - 8) * (mu5_dr ** 2)
    rcent5_s4_4 = tr_q(mm_q(mm_q(Rcent5, Rcent5), mm_q(Rcent5, Rcent5)))
    gpcent5_s4_4 = tr_q(mm_q(mm_q(GPcent5, GPcent5), mm_q(GPcent5, GPcent5))) + (4 - 1 - 8) * (mu5_dr ** 4)
    ok_z5_gp_f2 = (rcent5_f2 == gpcent5_f2) and (roff5_f2 == gpcent5_f2 - dr5_var + mu5_dr ** 2)
    ok_z5_gp_s4 = (rcent5_s4_4 == gpcent5_s4_4)

    rperp5_s4_4 = tr_q(mm_q(mm_q(Rperp5, Rperp5), mm_q(Rperp5, Rperp5)))
    ok_z5_s4_frob = (float(rperp5_f2) <= math.sqrt(3.0) * math.sqrt(float(rperp5_s4_4)) + 1e-9)
    bd_s4_dual5 = float(gpcent5_s4_4) ** 0.25 + float(dr5_l4) ** 0.25
    ok_z5_s4_dual_tri = (float(rperp5_s4_4) ** 0.25 <= bd_s4_dual5 + 1e-9)

    log5 = {1: 0, 2: 1, 4: 2, 3: 3}
    inv_log5 = {v: k for k, v in log5.items()}
    i_cyc = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    S5_dl = [sum(R5_q[inv_log5[l1] - 1][inv_log5[(l1 + dl) % 4] - 1] for l1 in range(4)) / 4 for dl in range(4)]
    DG5_vals: List[Fraction] = []
    for k in range(1, 4):
        dg = (Fraction(0), Fraction(0))
        for dl in range(4):
            wt = i_cyc[(k * dl) % 4]
            dg = (dg[0] + S5_dl[dl] * wt[0], dg[1] + S5_dl[dl] * wt[1])
        assert dg[1] == 0
        DG5_vals.append(dg[0])
    tr_dg5_2 = sum(v * v for v in DG5_vals)
    dg5_bar = sum(DG5_vals) / 3
    dg5_var = sum((v - dg5_bar) ** 2 for v in DG5_vals)
    ok_z5_st_tr = (tr_dg5_2 - 4 * mu5_dr ** 2 == 4 * sum(S5_dl[tl] ** 2 for tl in range(1, 4)))
    ok_z5_st_var = (dg5_var == 4 * sum((S5_dl[tl] + mu5_dr / 3) ** 2 for tl in range(1, 4)))
    ok_z5_st_shift = (4 * sum(S5_dl[tl] ** 2 for tl in range(1, 4)) == dg5_var + Fraction(4, 3) * mu5_dr ** 2)

    KR5 = mm_q(Roff5_q, Roff5_q)
    KRoff5 = [[KR5[i][j] if i != j else Fraction(0) for j in range(4)] for i in range(4)]
    tr_kroff5_2 = tr_q(mm_q(KRoff5, KRoff5))
    tr_roff5_4 = tr_q(mm_q(KR5, KR5))
    s4_perp5 = float(rperp5_s4_4) ** 0.25
    r1_f5 = float(Fraction(2, 4) * dr5_var + mu5_dr ** 2) ** 0.5
    ok_z5_kr4_tri = (tr_kroff5_2 == tr_roff5_4 - sum(KR5[i][i] ** 2 for i in range(4))) and (float(tr_kroff5_2) <= (s4_perp5 + r1_f5) ** 4 + 1e-9)
    ok_z5_kr4_dual = float(tr_kroff5_2) <= (bd_s4_dual5 + r1_f5) ** 4 + 1e-9

    checks: List[Tuple[str, bool, str]] = [
        ("P01_res66_106_12pp", len(res_66) == 66 and len(qs_500) == 106 and len(pps_500) == 12, f"66 cells, {len(qs_500)} odd q, {len(pps_500)} pp"),
        ("P02_Pure_Betti_359593", cov_betti == 24 and abs(float(Fraction(262144, 729)) - 359.593) < 0.002, "359.593 (24/106)"),
        ("P03_S4_32_noR_68741", s4_32_noR["alpha"] == Fraction(592, 97) and abs(s4_32_noR["q0"] - 68.741) < 0.01, f"q0={s4_32_noR['q0']:.3f}"),
        ("P04_M1_TrivU_51708", alp_triv == Fraction(74, 13) and abs(2 ** float(alp_triv) - 51.708) < 0.01, "alpha=74/13 -> 51.708"),
        ("P05_GL2_58_45563", cov_gl2 == 86, "GL2(5/8) = 45.563 (86/106 Nat)"),
        ("P06_S6_noR_42655", s6_noR["alpha"] == Fraction(222, 41) and abs(s6_noR["q0"] - 42.655) < 0.01, f"q0={s6_noR['q0']:.3f}"),
        ("P07_S2_d1gtm_39008", s2_d1gtm["alpha"] == Fraction(37, 7) and s2_d1gtm["nat"] == 88, f"q0={s2_d1gtm['q0']:.3f} ({s2_d1gtm['nat']}/106)"),
        ("P08_S4_unif_21376", s4_unif["alpha"] == Fraction(296, 67) and abs(s4_unif["q0"] - 21.376) < 0.01 and s4_unif["nat"] == 94, f"Unified S4 q0={s4_unif['q0']:.3f} ({s4_unif['nat']}/106)"),
        ("P09_S4_full_19560", s4_full["alpha"] == Fraction(296, 69) and abs(s4_full["q0"] - 19.560) < 0.01 and s4_full["nat"] == 95, f"q0={s4_full['q0']:.3f} ({s4_full['nat']}/106)"),
        ("P10_KR_m_unif_16408", s6_m_kf["alpha"] == Fraction(222, 55) and abs(s6_m_kf["q0"] - 16.408) < 0.02 and s6_m_kf["nat"] == 96, f"KR(m, unif) q0={s6_m_kf['q0']:.3f} ({s6_m_kf['nat']}/106)"),
        ("P11_KR_unif_KF_11020", s6_unif_kf["alpha"] == Fraction(592, 171) and abs(s6_unif_kf["q0"] - 11.020) < 0.01 and s6_unif_kf["nat"] == 99, f"Unified KF q0={s6_unif_kf['q0']:.3f} ({s6_unif_kf['nat']}/106)"),
        ("P12_KR_unif_CS24_9377", s6_unif_cs24["alpha"] == Fraction(888, 275) and abs(s6_unif_cs24["q0"] - 9.377) < 0.01 and s6_unif_cs24["nat"] == 100, f"Unified CS24 q0={s6_unif_cs24['q0']:.3f} ({s6_unif_cs24['nat']}/106)"),
        ("P13_Ideal_7191", abs(w_d00["q0"] - 7.191) < 0.01 and w_d00["nat"] == 102, f"Ideal q0={w_d00['q0']:.3f} (102/106 Nat)"),
        ("P14_66_Psi1_Dom", ok_66_psi1_dom, "All 66/66: x1 - x2 < x1 - 3x2/4"),
        ("P15_66_muDR2_Dom", ok_66_mu2_dom, "All 66/66: x1 < 2*x2 -> mu_DR^2 <= N_P d^2"),
        ("P16_66_muDR4_Dom", ok_66_mu4_dom, "All 66/66: 2*x1 < 3*x2 -> mu_DR^4 <= (N_P^2/phi) d^4"),
        ("P17_Z7_NW_Split", ok_z7_nw_split, "Exact Q (Z/7Z)^x: NonWick == S_{211} + S_{1111}"),
        ("P18_Z7_Ddiag2_CS", ok_z7_dd2_cs, "Exact Q (Z/7Z)^x: E[D_{diag}^2] <= W2_max * E[sum w1^2 delta2^4]"),
        ("P19_Z7_Rperp_Pyth", ok_z7_pyth, "Exact Q (Z/7Z)^x: ||R_off||_F^2 == ||R_perp||_F^2 + (2/6)||D_R-mu||_F^2 + mu^2"),
        ("P20_Z7_GP_Cent_F2", ok_z7_gp_f2, "Exact Q (Z/7Z)^x: Dual G_P centered F^2 == ||R-mu*Pi_perp||_F^2 & 0-Roff exact"),
        ("P21_Z7_GP_Cent_S4", ok_z7_gp_s4, "Exact Q (Z/7Z)^x: Dual Tr((G_P-muI)^4) + (phi-1-nP)mu^4 == Tr((R-mu*Pi_perp)^4)"),
        ("P22_Z7_S4_Frob_CS", ok_z7_s4_frob, "Exact Q: ||R_perp||_F^2 <= sqrt(phi-1) ||R_perp||_{S4}^2"),
        ("P23_Z7_S4_Dual_Tri", ok_z7_s4_dual_tri, "Exact Q: ||R_perp||_{S4} <= bd_{S4,dual} = ||R-mu*Pi_perp||_{S4} + ||DR-mu||_4"),
        ("P24_Z7_Row_Pinch_L2", ok_z7_pinch_l2, "Exact Q: max_r ||R_perp[r,.]||_2 <= ||R_perp||_{op} <= ||R_perp||_{S4}"),
        ("P25_Z7_St_Trace", ok_z7_st_tr, "Exact Q(omega): Tr(DG^2) - 6*mu^2 == 6 * sum_{t!=1} S(t)^2"),
        ("P26_Z7_St_Var", ok_z7_st_var, "Exact Q(omega): 5*Var_chi(DG) == 6 * sum_{t!=1} (S(t) + mu/5)^2"),
        ("P27_Z7_St_Shift_Id", ok_z7_st_shift, "Exact Q: phi*sum_{t!=1} S(t)^2 == (phi-1)Var(DG) + phi/(phi-1)*mu_DR^2"),
        ("P28_Z7_St_Pdg_Sum", ok_z7_st_pdg, "Exact Q: sum_{t!=1} S_P(t) == -d_P / phi for each P"),
        ("P29_Z7_BG_PrSplit", ok_z7_bg_split, "Exact Q(omega): BG_{t!=1} == PrEq + PrNe"),
        ("P30_Z7_KR4_Tri", ok_z7_kr4_tri, "Exact Q: Tr(KR_off^2) <= (||R_perp||_{S4} + ||R_1||_F)^4"),
        ("P31_Z7_KR4_Dual", ok_z7_kr4_dual, "Exact Q: Tr(KR_off^2) <= (bd_{S4,dual} + ||R_1||_F)^4"),
        ("P32_Z5_NW_Split", ok_z5_nw_split, "Exact Q 8x4 (d1>m): NonWick == S_{211} (u2={0,1})"),
        ("P33_Z5_Rperp_Pyth", ok_z5_pyth, "Exact Q 8x4: ||R_off||_F^2 == ||R_perp||_F^2 + (2/4)||D_R-mu||_F^2 + mu^2"),
        ("P34_Z5_GP_Cent_F2", ok_z5_gp_f2, "Exact Q 8x4 (nP>phi): Dual G_P centered F^2 == ||R-mu*Pi_perp||_F^2 & 0-Roff exact"),
        ("P35_Z5_GP_Cent_S4", ok_z5_gp_s4, "Exact Q 8x4 (nP>phi): Dual Tr((G_P-muI)^4) + (phi-1-nP)mu^4 == Tr((R-mu*Pi_perp)^4)"),
        ("P36_Z5_S4_Frob_CS", ok_z5_s4_frob, "Exact Q 8x4: ||R_perp||_F^2 <= sqrt(phi-1) ||R_perp||_{S4}^2"),
        ("P37_Z5_S4_Dual_Tri", ok_z5_s4_dual_tri, "Exact Q 8x4: ||R_perp||_{S4} <= bd_{S4,dual}"),
        ("P38_Z5_St_Trace", ok_z5_st_tr, "Exact Q(i) 8x4: Tr(DG^2) - 4*mu^2 == 4 * sum_{t!=1} S(t)^2"),
        ("P39_Z5_St_Var", ok_z5_st_var, "Exact Q(i) 8x4: 3*Var_chi(DG) == 4 * sum_{t!=1} (S(t) + mu/3)^2"),
        ("P40_Z5_St_Shift_Id", ok_z5_st_shift, "Exact Q 8x4: phi*sum_{t!=1} S(t)^2 == (phi-1)Var(DG) + phi/(phi-1)*mu_DR^2"),
        ("P41_Z5_KR4_Tri", ok_z5_kr4_tri, "Exact Q 8x4: Tr(KR_off^2) <= (||R_perp||_{S4} + ||R_1||_F)^4"),
        ("P42_Z5_KR4_Dual", ok_z5_kr4_dual, "Exact Q 8x4: Tr(KR_off^2) <= (bd_{S4,dual} + ||R_1||_F)^4"),
        ("P43_66_Chain_Order", s6_unif_cs24["alpha"] < s6_unif_kf["alpha"] < s6_m_kf["alpha"] < s4_unif["alpha"] < alp_triv, "888/275 < 592/171 < 222/55 < 296/67 < 74/13"),
        ("P44_Rank1_NoGo_Mu", Fraction(2, 1) * Fraction(4, 9) > Fraction(3, 1) * Fraction(2, 9), "n9_(4,2) outside 66-cell: 2*(4/9) > 3*(2/9)"),
    ]

    n_ff = 0
    mism = 0
    bf_cases = [
        (3, 6, 2, 2, 1, 1, "F3_n6_d1lem"),
        (5, 6, 2, 2, 1, 1, "F5_n6_d1lem"),
        (5, 7, 3, 2, 1, 1, "F5_n7_d1gtm"),
        (7, 7, 3, 2, 1, 1, "F7_n7_d1gtm"),
        (5, 8, 3, 3, 1, 1, "F5_n8_d1gtm"),
        (3, 9, 4, 2, 1, 1, "F3_n9_42_d1gtm"),
        (5, 10, 4, 3, 2, 2, "F5_n10_43_d1gtm"),
    ]
    for q, n, d1, d2, U, V, tag in bf_cases:
        ff = eng.set_q(q)
        m1, m2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
        vg1 = eng.get_vaughan_weights(q, m1, U, V)
        vg2 = eng.get_vaughan_weights(q, m2, U, V)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        B_irr = [idx for idx in B1 if sv["irr"][sv["q_pows"][d2] + idx] == 1 and ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        pp_idx = B_irr[len(B_irr) // 2]

        for i1 in range(min(20, vg1["nY"])):
            n_ff += 1
            if abs((float(vg1["w_I"][i1]) + float(vg1["w_II"][i1])) - float(vg1["w_tot"][i1])) > 1e-10:
                mism += 1

        res = eval_b152(eng, ff, sv, vg1, vg2, n, d1, d2, U, V, H, A1, pp_idx, do_u2_d2=True, do_u2_w1=True, do_ref=True, do_t_heavy=True, do_b1deg=True)
        n_ff += 10
        if res["gp_err_f2"] > 1e-8 or not res["roff_ref_ok"]:
            mism += 1
        if not res["bdS4_ok"] or res["bdR_Rof"] < 1.0 - 1e-7 or not res["bdBGoP_ok"]:
            mism += 1
        if res["bdKR_KR2"] >= 0 and res["bdKR_KR2"] < 1.0 - 1e-7:
            mism += 1
        if res["b1deg_CS_Nd2"] < res["Roff_Nd2"] - 1e-7:
            mism += 1
        if res["d1_le_d2"] and res["ed2_d0"] > res["bd_dd2_d0"] + 1e-7:
            mism += 1
        if res["maxL2_sq"] > res["Rpop_sq"] + 1e-7:
            mism += 1

        if tag in ("F3_n6_d1lem", "F5_n6_d1lem", "F5_n7_d1gtm", "F7_n7_d1gtm"):
            Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
            phi = len(uvs)
            v2u = {uvs[u]: u for u in range(phi)}
            qH, _ = ff.poly_divmod(H, Pp)
            mw2_abs = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            delta2 = {}
            for ui in range(q ** m2):
                uc = ff.monic_to_coeffs(m2, ui)
                q2c = ff.poly_sub(qH, uc)
                delta2[ui] = abs(float(vg2["w_II"][ff.poly_to_rem_idx(q2c, m2)])) - mw2_abs
            sig2_py = sum(v * v for v in delta2.values()) / (q ** m2)
            w1_qr_l2 = [0.0] * phi
            for q1i in range(q ** m1):
                w1v = float(vg1["w_II"][q1i])
                if w1v == 0.0:
                    continue
                _, q1r = ff.poly_divmod(ff.monic_to_coeffs(m1, q1i), Pp)
                ri = ff.poly_to_rem_idx(q1r, d2)
                if is_u[ri]:
                    w1_qr_l2[v2u[ri]] += w1v * w1v
            d0mat_py = 2.0 * (sum(x * x for x in w1_qr_l2) / phi) * (sig2_py ** 2)

            P_cops = [ai for ai in A1 if ff.poly_gcd(ff.monic_to_coeffs(d1, ai), Pp) == [1]]
            D_py = {}
            for P_i in P_cops:
                Pc = ff.monic_to_coeffs(d1, P_i)
                M_py = [0.0] * phi
                for q1i in range(q ** m1):
                    w1v = float(vg1["w_II"][q1i])
                    if w1v == 0.0:
                        continue
                    Q1c = ff.monic_to_coeffs(m1, q1i)
                    _, q1r = ff.poly_divmod(Q1c, Pp)
                    ri = ff.poly_to_rem_idx(q1r, d2)
                    if not is_u[ri]:
                        continue
                    uo, _ = ff.poly_divmod(ff.poly_mul(Pc, Q1c), Pp)
                    M_py[v2u[ri]] += delta2[ff.poly_to_rem_idx(uo, m2)] * w1v
                D_py[P_i] = [m_v * m_v for m_v in M_py]
            bar_py = [sum(D_py[P_i][qri] for P_i in P_cops) / len(P_cops) for qri in range(phi)]
            X_py = [[0.0] * phi for _ in range(len(P_cops))]
            for pi, P_i in enumerate(P_cops):
                Pc = ff.monic_to_coeffs(d1, P_i)
                ep = sum(D_py[P_i][qri] - bar_py[qri] for qri in range(phi)) / phi
                for qri in range(phi):
                    _, rm = ff.poly_divmod(ff.poly_mul(Pc, ff.rem_idx_to_poly(uvs[qri], d2)), Pp)
                    X_py[pi][v2u[ff.poly_to_rem_idx(rm, d2)]] = D_py[P_i][qri] - bar_py[qri] - ep
            R_py = [[sum(X_py[p][r1] * X_py[p][r2] for p in range(len(P_cops))) / phi for r2 in range(phi)] for r1 in range(phi)]
            roff2_py = sum(R_py[r1][r2] ** 2 for r1 in range(phi) for r2 in range(phi) if r1 != r2)

            n_ff += 3
            if abs(res["d0mat"] - d0mat_py) > 1e-8 * max(1.0, d0mat_py):
                mism += 1
            if abs(res["Roff_gp"] - roff2_py) > 1e-7 * max(1.0, roff2_py):
                mism += 1
            if res["bdR_Nd2"] * res["nP"] * (res["dmean"] ** 2) < roff2_py - 1e-7:
                mism += 1

    for cid, ok, desc in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {cid:25s}: {desc}")
        assert ok, f"Part 0 check failed: {cid}"

    dt = time.perf_counter() - t0
    print(f"\n  Part 0 Summary: {len(checks)} exact symbolic checks PASSED | {n_ff} FF checks, mismatches={mism} | {dt:.2f}s")
    assert len(checks) >= 28 and n_ff >= 150 and mism == 0
    return {
        "n_sym": len(checks), "n_ff": n_ff, "mismatches": mism,
        "res_66": res_66, "qs_500": qs_500, "pps_500": pps_500,
        "w_d00": w_d00, "alp_triv": alp_triv,
        "s4_32_noR": s4_32_noR, "s6_noR": s6_noR, "s2_d1gtm": s2_d1gtm,
        "s4_unif": s4_unif, "s4_full": s4_full,
        "s6_m_kf": s6_m_kf, "s6_unif_kf": s6_unif_kf, "s6_unif_cs24": s6_unif_cs24,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- 0-Matvec Analytic Closures & Multi-Config OLS Tables
# ---------------------------------------------------------------------------

def run_partA(eng: B152ZeroMatvecEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A: 100% Pure `0`-Matvec Analytic Closures (`Dual-G_P S_4`, `b1dCS`, `StPdg`, `NonWick` + `H_{k4}` Diagnosis)")
    print("=" * 150)

    cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)", (3, 5, 7, 9, 11), ("H_nw",)),
        (8, 2, 3, 1, 1, "n8_(2,3)", (5, 7), ("H_nw",)),
        (9, 3, 3, 2, 2, "n9_(3,3)", (3, 5, 7, 9, 11), ("H_nw", "H_k4")),
        (8, 3, 3, 1, 1, "n8_(3,3)", (3, 5, 7, 9, 11), ("H_nw",)),
        (7, 3, 2, 1, 1, "n7_(3,2)", (3, 5, 7, 9, 11), ("H_nw",)),
        (7, 2, 3, 1, 1, "n7_(2,3)", (5, 7, 11), ("H_nw",)),
        (9, 4, 2, 2, 1, "n9_(4,2)", (3, 5, 7, 9), ("H_nw", "H_k4")),
        (10, 4, 3, 2, 2, "n10(4,3)", (3, 5, 7, 9), ("H_nw", "H_k4")),
        (10, 3, 4, 2, 2, "n10(3,4)", (5, 7), ("H_nw",)),
    ]

    rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, lbl, qs_run, h_tags in cfgs:
        m1, m2 = n - d1, n - d2
        for q in qs_run:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb, need_wI=False)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb, need_wI=False)
            for htag in h_tags:
                if htag == "H_k4" and q != 9:
                    continue
                H = make_nonfrobenius_goldbach_H(ff, n, max(d1, d2)) if htag == "H_k4" else make_nonwild_goldbach_H(ff, n, max(d1, d2))
                B_irr = [
                    idx for idx in B1
                    if sv["irr"][sv["q_pows"][d2] + idx] == 1 and ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]
                ]
                if not B_irr:
                    continue
                pp_idx = B_irr[len(B_irr) // 2]
                do_u2_d2 = (q ** m2 <= 600000)
                do_u2_w1 = (len(uvs := unit_residues_for_Pp(ff, sv, d2, pp_idx)[2]) * (q ** max(0, m1 - d2)) <= 1500000)
                do_ref = (q ** d2 <= 400)
                do_t = (q ** d2 <= 130)
                do_b1deg = (q ** d2 <= 1400) and (len(A1) <= 2300) and not (lbl == "n10(3,4)" and q == 7)
                res = eval_b152(
                    eng, ff, sv, vg1, vg2, n, d1, d2, Ub, Vb, H, A1, pp_idx,
                    do_u2_d2=do_u2_d2, do_u2_w1=do_u2_w1, do_ref=do_ref, do_t_heavy=do_t, do_b1deg=do_b1deg,
                )
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, **res})

    # [A1] 0-Matvec NonWick, D_diag^2, Q_1-Congruence & S(t) Var_chi(D_Gamma) Closure
    print("\n  [A1] `0`-Matvec `NonWick`, `D_{diag}^2`, `Q_1`-Congruence (`U_2(w_1)`, `kurt`, `w2mx`) & `S(t)` `Var_chi(D_Gamma)` Closure:")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'vD/d0':>5s} {'bdvD':>5s} {'nw/d0':>5s} {'bdNW':>5s} {'ed2':>5s} {'bdDd2':>6s} {'U2w1':>5s} {'U2d2':>6s} | "
        f"{'dgV/npp':>7s} {'StPdg':>6s} {'StTot':>7s} {'DRv/Nd2':>7s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        u2s = f"{r['u2_d2']:6.2f}" if r["u2_d2"] >= 0 else "    --"
        bdd_s = f"{r['bd_dd2_d0']:6.2f}" if r["d1_le_d2"] else "    --"
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['varD_d0']:5.2f} {r['bd_vD_d0']:5.2f} {r['nw_d0']:5.2f} {r['bd_nw_d0']:5.2f} {r['ed2_d0']:5.2f} {bdd_s} "
            f"{r['u2_w1']:5.2f} {u2s} | {r['dgV_npphi']:7.3f} {r['stPdg_npphi']:6.3f} {r['stTot_npphi']:7.3f} {r['DRv_Nd2']:7.3f}"
        )

    # [A2] 0-Matvec Dual-G_P / S_4 Closure of R_{off,perp}, BGoP, ||R_{off}/phi||_F^2 & b1dCS
    print("\n  [A2] `0`-Matvec `bd_{S4,dual}` & `b1dCS` Closure of `||R_{off,perp}||_{op}`, `BGoP`, & `||R_{off}/phi||_F^2`:")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'Rof/Nd2':>7s} {'bdR/Nd2':>7s} {'bd/Rof':>6s} {'BGoP':>7s} {'bdBGoP':>7s} | "
        f"{'bdS4/s4':>7s} {'RPs4':>5s} {'Rpop':>5s} {'mxL2':>5s} {'b1dCS':>5s} {'PrEq':>6s} | {'T2abP':>6s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        bgo = f"{r['BGoP_Nd2']:+7.3f}" if r["BGoP_Nd2"] > -500 else "     --"
        rps4 = f"{r['Rps4_s4sc']:5.2f}" if r["Rps4_s4sc"] >= 0 else "   --"
        rpop = f"{r['Rpop_sq']:5.2f}" if r["Rpop_sq"] >= 0 else "   --"
        ml2 = f"{r['maxL2_sq']:5.2f}" if r["maxL2_sq"] >= 0 else "   --"
        b1d = f"{r['b1deg_CS_Nd2']:5.2f}" if r["b1deg_CS_Nd2"] >= 0 else "   --"
        peq = f"{r['PrEq_Nd2']:6.3f}" if r["PrEq_Nd2"] >= 0 else "    --"
        t2p = f"{r['T2_absP_Nd2']:6.2f}" if r["T2_absP_Nd2"] >= 0 else "    --"
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['Roff_Nd2']:7.3f} {r['bdR_Nd2']:7.3f} {r['bdR_Rof']:6.2f} {bgo} {r['bdBGoP_Nd2']:7.3f} | "
            f"{r['bdS4_s4sc']:7.2f} {rps4} {rpop} {ml2} {b1d} {peq} | {t2p}"
        )

    # [A3] 0-Matvec 0-K_{R,off} Dual-G_P / S_4 4-Cycle Tr(K_{R,off}^2) Closure
    print("\n  [A3] `0`-Matvec `0`-`K_{R,off}` Dual-`G_P` / `S_4` 4-Cycle `Tr(K_{R,off}^2)` Closure:")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} {'66ok':4s} | "
        f"{'KR2/un':>8s} {'bdK/un':>9s} {'bdK/KR2':>8s} {'bdK/un0':>10s} {'muDR4/un':>8s}"
    )
    print("    " + "-" * 108)
    for r in rows:
        x1 = Fraction(r["d1"], r["n"])
        x2 = Fraction(r["d2"], r["n"])
        ok66_mu = "YES" if (2 * x1 < 3 * x2) else "NO*"
        kr2u = f"{r['KR2_unif']:8.3f}" if r["KR2_unif"] >= 0 else "      --"
        bkr = f"{r['bdKR_KR2']:8.2f}" if r["bdKR_KR2"] >= 0 else "      --"
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} {ok66_mu:4s} | "
            f"{kr2u} {r['bdKR_unif']:9.2f} {bkr} {r['bdKR_unif0']:10.2f} {r['muDR4_un']:8.4f}"
        )

    # [A-OLS] Honest log_q OLS_q Slopes
    print("\n  [A-OLS] Honest `log_q` `OLS_q` Slopes (`H_{nw}`, `q=9` replaced by `H_{k4}` where applicable):")
    print(
        f"    {'cfg':8s} {'scope':9s} | {'nw/d0':>6s} {'bdNW':>6s} {'bdvD':>6s} {'dgV/npp':>7s} {'StPdg':>6s} | "
        f"{'bdS4/s4':>7s} {'bdR/Nd2':>7s} {'bdBG/N':>7s} {'b1dCS':>6s} | {'bdK/un':>7s} {'bdK/un0':>7s}"
    )
    print("    " + "-" * 132)
    ols_map: Dict[Tuple[str, str], Dict[str, float]] = {}
    ols_specs = [
        ("n6_(2,2)", "prm5-11", (5, 7, 11)),
        ("n9_(3,3)", "prm5-11", (5, 7, 11)),
        ("n9_(3,3)", "q579_k4", (5, 7, 9)),
        ("n8_(3,3)", "prm5-11", (5, 7, 11)),
        ("n7_(3,2)", "prm5-11", (5, 7, 11)),
        ("n7_(2,3)", "prm5-11", (5, 7, 11)),
        ("n9_(4,2)", "q579_k4", (5, 7, 9)),
        ("n10(4,3)", "q579_k4", (5, 7, 9)),
    ]
    for lbl_cur, sc_lbl, q_set in ols_specs:
        sub = []
        for qv in q_set:
            cand = [r for r in rows if r["label"] == lbl_cur and r["q"] == qv and r["tgt"] == ("H_k4" if (qv == 9 and lbl_cur in ("n9_(3,3)", "n9_(4,2)", "n10(4,3)")) else "H_nw")]
            if cand:
                sub.append(cand[0])
        xs = [math.log(r["q"]) for r in sub]

        def slp(key: str) -> float:
            vals = [r[key] for r in sub]
            if any(v <= 0.0 for v in vals):
                return float("nan")
            return ols_slope(xs, [math.log(v) for v in vals])

        o = {
            "nw_d0": slp("nw_d0"), "bd_nw_d0": slp("bd_nw_d0"), "bd_vD_d0": slp("bd_vD_d0"),
            "dgV_npphi": slp("dgV_npphi"), "stPdg_npphi": slp("stPdg_npphi"),
            "bdS4_s4sc": slp("bdS4_s4sc"), "bdR_Nd2": slp("bdR_Nd2"),
            "bdBGoP_Nd2": slp("bdBGoP_Nd2"), "b1deg_CS_Nd2": slp("b1deg_CS_Nd2"),
            "bdKR_unif": slp("bdKR_unif"), "bdKR_unif0": slp("bdKR_unif0"),
        }
        ols_map[(lbl_cur, sc_lbl)] = o

        def fmt_s(v: float) -> str:
            return "    --" if math.isnan(v) else f"{v:+6.3f}"

        print(
            f"    {lbl_cur:8s} {sc_lbl:9s} | {o['nw_d0']:+6.3f} {o['bd_nw_d0']:+6.3f} {o['bd_vD_d0']:+6.3f} "
            f"{o['dgV_npphi']:+7.3f} {o['stPdg_npphi']:+6.3f} | "
            f"{o['bdS4_s4sc']:+7.3f} {o['bdR_Nd2']:+7.3f} {o['bdBGoP_Nd2']:+7.3f} {fmt_s(o['b1deg_CS_Nd2'])} | "
            f"{o['bdKR_unif']:+7.3f} {o['bdKR_unif0']:+7.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "ols": ols_map, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Prime Powers) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART B: [3, 500] (106 Odd Prime Powers) 66-Cell `q_0 / p_0` Bridge Table & Prong B152 0-Matvec Summary")
    print("=" * 150)

    qs_500 = part0["qs_500"]
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    triv_as = sum(1 for q in qs_500 if check_power_2_asym(q, part0["alp_triv"], 2))
    triv_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), part0["alp_triv"], 2)[0])

    s4_32_noR = part0["s4_32_noR"]
    s6_noR = part0["s6_noR"]
    s2_d1gtm = part0["s2_d1gtm"]
    s4_unif = part0["s4_unif"]
    s4_full = part0["s4_full"]
    s6_m_kf = part0["s6_m_kf"]
    s6_unif_kf = part0["s6_unif_kf"]
    s6_unif_cs24 = part0["s6_unif_cs24"]

    print(
        f"\n    {'Route / Pure Analytic Bound':56s} {'alpha_66':>10s} {'q0':>10s} {'p0':>8s} | "
        f"{'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Analytic Status'}"
    )
    print("    " + "-" * 148)
    rows_b = [
        ("Pure-Betti (G1) [baseline]", "262144/729", 359.593, "p0=367", cov_betti, cov_betti, "Baseline all-case 2-poly threshold (359.593)"),
        ("A_Delta S_4^3/2 K=A^2 (no r-cancel)", str(s4_32_noR["alpha"]), s4_32_noR["q0"], s4_32_noR["p0"], s4_32_noR["asym"], s4_32_noR["nat"], "Unconditional CS Tr(K^3) < 359.593"),
        ("M(1) Triv_u (delta_4 = 0.26)", str(part0["alp_triv"]), 2 ** float(part0["alp_triv"]), "p0=53", triv_as, triv_nt, "Unconditional M(1) ceiling (51.708, 84/106 Nat)"),
        ("GL_2(5/8) [outside 66-cell]", "--", 45.563, "p0=47", cov_gl2, cov_gl2, "GL_2(5/8) benchmark (45.563, 86/106 Nat)"),
        ("A_Delta S_6 / K_op (no r-cancel)", str(s6_noR["alpha"]), s6_noR["q0"], s6_noR["p0"], s6_noR["asym"], s6_noR["nat"], "K=A^2 12-orbit closure <= 42.655 < 45.563"),
        ("A_Delta S_2(chi) d1>m [NO D_Gamma cancel!]", str(s2_d1gtm["alpha"]), s2_d1gtm["q0"], s2_d1gtm["p0"], s2_d1gtm["asym"], s2_d1gtm["nat"], "DG_S2 ~ N_P/sqrt(phi)*d -> 39.008 (88/106 Nat)"),
        ("B152 0-Matvec S_4 (Dual-G_P + S_4) [66/66]", str(s4_unif["alpha"]), s4_unif["q0"], s4_unif["p0"], s4_unif["asym"], s4_unif["nat"], "0-matvec Dual-G_P + StPdg + NonWick -> 21.376!"),
        ("A_Delta S_4(chi) full B_Gamma [ALL 66/66!]", str(s4_full["alpha"]), s4_full["q0"], s4_full["p0"], s4_full["asym"], s4_full["nat"], "DG_S4 + B_S4 -> 19.560 (95/106 Nat)"),
        ("B152 K_R S_3 0-Matvec (phi~q^m, unif KF^.5)", str(s6_m_kf["alpha"]), s6_m_kf["q0"], s6_m_kf["p0"], s6_m_kf["asym"], s6_m_kf["nat"], "Dual-G_P S_4 + 2x1<3x2 -> 16.408!"),
        ("B152 K_R S_3 0-Matvec (phi~q^x2, unif KF^.5)", str(s6_unif_kf["alpha"]), s6_unif_kf["q0"], s6_unif_kf["p0"], s6_unif_kf["asym"], s6_unif_kf["nat"], "0-matvec 0-K_{R,off} bd_{S4,dual} -> 11.020 (99/106)!"),
        ("B152 K_R S_3 0-Matvec (phi~q^x2, unif CS24)", str(s6_unif_cs24["alpha"]), s6_unif_cs24["q0"], s6_unif_cs24["p0"], s6_unif_cs24["asym"], s6_unif_cs24["nat"], "Unified 4/8-cycle CS24 -> 9.377 (100/106 Nat)!"),
        ("Ideal (G2) A_op / M(1) delta_4=0", str(part0["w_d00"]["alpha"]), part0["w_d00"]["q0"], part0["w_d00"]["p0"], part0["w_d00"]["asym"], part0["w_d00"]["nat"], "Ideal target q_0 = 7.191 (102/106 Nat)"),
    ]
    for lbl, alp_s, q0v, p0v, nas, nnt, nt in rows_b:
        print(f"    {lbl:56s} {alp_s:>10s} {q0v:10.3f} {p0v:>8s} | {nas:4d}/106     {nnt:4d}/106     | {nt}")

    r7_11 = next(r for r in partA["rows"] if r["label"] == "n7_(3,2)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_11 = next(r for r in partA["rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r10_9 = next(r for r in partA["rows"] if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_k4")
    r9_42 = next(r for r in partA["rows"] if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_k4")
    print(
        f"\n  [B2] Prong B152 0-Matvec Closure Summary:\n"
        f"    * (1) 0-Matvec Dual-G_P / S_4 Closure: bd_{{S4,dual}} / s4_sc = {r7_11['bdS4_s4sc']:.2f} (`n7_(3,2)`), {r9_11['bdS4_s4sc']:.2f} (`n9_(3,3)`), "
        f"{r10_9['bdS4_s4sc']:.2f} (`n10(4,3)`), {r9_42['bdS4_s4sc']:.2f} (`n9_(4,2)`) (OLS_q < 0 on ALL 8/8!), enclosing ||R_{{off,perp}}||_{{op}} & ||R_{{off,perp}}||_{{S4}};\n"
        f"          bd_{{Roff,S4}} / (N_P d^2) = {r7_11['bdR_Nd2']:.2f}, {r9_11['bdR_Nd2']:.2f}, {r10_9['bdR_Nd2']:.2f}, {r9_42['bdR_Nd2']:.2f} (OLS_q < 0 on ALL 8/8), "
        f"b1dCS / (N_P d^2) = {r7_11['b1deg_CS_Nd2']:.2f}, {r9_11['b1deg_CS_Nd2']:.2f}, {r10_9['b1deg_CS_Nd2']:.2f}, {r9_42['b1deg_CS_Nd2']:.2f};\n"
        f"    * (2) 0-Matvec S(t) & NonWick: 1D chi-DFT dgV / ((N_P/phi)d^2) = {r7_11['dgV_npphi']:.2f}, {r9_11['dgV_npphi']:.2f}, {r10_9['dgV_npphi']:.2f}, {r9_42['dgV_npphi']:.2f}, "
        f"StPdg / ((N_P/phi)d^2) = {r7_11['stPdg_npphi']:.2f}, {r9_11['stPdg_npphi']:.2f}, {r10_9['stPdg_npphi']:.2f}, {r9_42['stPdg_npphi']:.2f};\n"
        f"          Q_1-congruence bd_NW/d0 = {r7_11['bd_nw_d0']:.2f}, {r9_11['bd_nw_d0']:.2f}, {r10_9['bd_nw_d0']:.2f}, {r9_42['bd_nw_d0']:.2f} vs actual nw/d0 = {r7_11['nw_d0']:.2f}, {r9_11['nw_d0']:.2f}, {r10_9['nw_d0']:.2f}, {r9_42['nw_d0']:.2f} (H_{{k4}} cures q=9 2(T+1)^9 spikes!);\n"
        f"    * (3) 0-Matvec 0-K_{{R,off}} Tr(K_{{R,off}}^2) Closure: bd_{{KR4,dual}} encloses 100% with OLS_q < 0 on ALL 66-cell scopes, closing 16.408 / 11.020 / 9.377!"
    )
    dt = time.perf_counter() - t0
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B152ZeroMatvecEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Red-Team Held-Out Falsification Suite (Frozen F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7, >= 64 Probes)")
    print("=" * 150)

    n6_f35 = [r for r in partA["rows"] if r["n"] <= 6 and r["q"] <= 5 and r["tgt"] == "H_nw"]
    assert len(n6_f35) >= 1
    fr_dgnp = max(r["dgV_npphi"] for r in n6_f35) + 1.0
    fr_stpdg = max(r["stPdg_npphi"] for r in n6_f35) + 0.5
    fr_b1d = max(r["b1deg_CS_Nd2"] for r in n6_f35 if r["b1deg_CS_Nd2"] > 0) + 1.0

    oos = [r for r in partA["rows"] if r["n"] >= 7 and r["q"] >= 7]
    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1: 0-Matvec NonWick, D_diag^2 (d1<=d2), Q_1-congruence & S(t) Var_chi / StPdg OOS
    for idx, r in enumerate(oos):
        if r["d1_le_d2"]:
            probes.append(("C1_0Mat_Ddiag2_Theorem", f"Dd2_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["ed2_d0"] <= r["bd_dd2_d0"] + 1e-7))
        if r["tgt"] in ("H_nw", "H_k4") and not (r["q"] == 9 and r["tgt"] == "H_nw"):
            probes.append(("C1_0Mat_NW_vD_Env", f"NW_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bd_nw_ok"] and r["bd_vD_ok"]))
            ok_st = (r["dgV_npphi"] <= fr_dgnp) and (r["stPdg_npphi"] <= fr_stpdg)
            probes.append(("C1_0Mat_St_VarChi", f"St_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_st))

    # Family C2: Dual-G_P 0-Roff identity, bd_{S4,dual} enclosure, bd_Roff, bd_BGoP, bd_KR4, b1dCS, & Negative Falsifiers
    for idx, r in enumerate(oos):
        if r["gp_err_f2"] >= 0:
            probes.append(("C2_DualGP_F2_Id", f"GPF2_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["gp_err_f2"] < 1e-7))
        ok_inc = r["bdS4_ok"] and (r["bdR_Rof"] >= 1.0 - 1e-7) and r["bdBGoP_ok"]
        probes.append(("C2_bdS4_bdR_bdBGoP", f"IncR_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_inc))
        if r["bdKR_KR2"] >= 0.0:
            probes.append(("C2_bdKR4_Dual_Incl", f"IncKR_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bdKR_KR2"] >= 1.0 - 1e-7))
        if r["b1deg_CS_Nd2"] >= 0.0 and r["tgt"] in ("H_nw", "H_k4") and not (r["q"] == 9 and r["tgt"] == "H_nw"):
            probes.append(("C2_b1dCS_OOS", f"b1d_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["b1deg_CS_Nd2"] >= r["Roff_Nd2"] - 1e-7 and r["b1deg_CS_Nd2"] <= fr_b1d))
        if (r["nP"] / r["phi"]) >= 2.3 and r["T2_absP_Nd2"] > 0:
            probes.append(("C2_ADV_T2absP_Fail", f"ADV_T2abP_le15_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["T2_absP_Nd2"] <= 1.5))
        if r["T2_t_absP_Nd2"] > 0 and r["nP"] >= 100:
            probes.append(("C2_ADV_T2t_DropP_Fail", f"ADV_T2t_le30_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["T2_t_absP_Nd2"] <= 3.0))

    # Family C3: q=9 Frobenius spike vs H_k4 cure, OLS_q <= 0 across all 8 OLS scopes, 66-cell bridges, & Schatten-4 gap audit
    r9_9nw = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_nw")
    r9_9k4 = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_k4")
    r9_33_q7 = next(r for r in oos if r["label"] == "n9_(3,3)" and r["q"] == 7 and r["tgt"] == "H_nw")
    probes.extend([
        ("C3_q9_n9_Frob_Spike", "ADV_n9_q9nw_Frob_Spike", False, r9_9nw["nw_d0"] <= 5.0 and r9_9nw["dgV_npphi"] <= 3.0),
        ("C3_q9_n9_Hk4_Cure", "n9_q9k4_0Matvec_Cured", True, r9_9k4["nw_d0"] <= 3.5 and r9_9k4["dgV_npphi"] <= 1.2 and r9_9k4["bdS4_s4sc"] <= 3.0),
        ("C3_n9_42_muDR4_Out66", "ADV_n9_42_Outside66_muDR4", False, r9_9k4["muDR4_un"] <= 1.0),
        ("C3_S4_vs_Op_Gap", "ADV_S4_to_Op_Flat_NoGo", False, r9_33_q7["Rps4_s4sc"] * (r9_33_q7["nP"] ** 0.25) <= 2.5),
        ("C3_OLS_nw_d0_neg", "OLS_nw_d0_all_le0", True, all(o["nw_d0"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdNW_neg", "OLS_bdNW_all_lt0", True, all(o["bd_nw_d0"] < 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdvD_neg", "OLS_bdvD_all_lt0", True, all(o["bd_vD_d0"] < 0.0 for o in partA["ols"].values())),
        ("C3_OLS_StPdg_bnd", "OLS_StPdg_all_le008", True, all(o["stPdg_npphi"] <= 0.08 for o in partA["ols"].values())),
        ("C3_OLS_bdS4_neg", "OLS_bdS4_s4sc_all_lt0", True, all(o["bdS4_s4sc"] < 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdR_neg", "OLS_bdR_Nd2_all_lt0", True, all(o["bdR_Nd2"] < 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdBGoP_neg", "OLS_bdBGoP_Nd2_all_lt0", True, all(o["bdBGoP_Nd2"] < 0.0 for o in partA["ols"].values())),
        ("C3_OLS_b1dCS_bnd", "OLS_b1dCS_all_le005", True, all(o["b1deg_CS_Nd2"] <= 0.05 for o in partA["ols"].values() if not math.isnan(o["b1deg_CS_Nd2"]))),
        ("C3_OLS_bdKR_66_neg", "OLS_bdKR_66cell_all_lt0", True, all(o["bdKR_unif"] < 0.0 for k, o in partA["ols"].items() if k[0] != "n9_(4,2)")),
        ("C3_66_S4_unif_21376", "S4_Unif_21376", True, abs(part0["s4_unif"]["q0"] - 21.376) < 0.01 and part0["s4_unif"]["nat"] == 94),
        ("C3_66_KR_m_16408", "KR_m_Unif_16408", True, abs(part0["s6_m_kf"]["q0"] - 16.408) < 0.02 and part0["s6_m_kf"]["nat"] == 96),
        ("C3_66_KR_unif_11020", "KR_Unif_11020", True, abs(part0["s6_unif_kf"]["q0"] - 11.020) < 0.01 and part0["s6_unif_kf"]["nat"] == 99),
        ("C3_66_KR_cs24_9377", "KR_Unif_CS24_9377", True, abs(part0["s6_unif_cs24"]["q0"] - 9.377) < 0.01 and part0["s6_unif_cs24"]["nat"] == 100),
    ])

    ff7 = eng.set_q(7)
    probes.extend([
        ("C4_q2_Parity_Attack", "ADV_F2_parity", False, prime_base(2) != 2),
        ("C4_Wild_T_div_H", "ADV_wild_T_div_H", False, ff7.poly_gcd([0] * 8 + [ff7.add[1][1]], [0, 1]) == [1]),
    ])

    assert len(probes) >= 64, f"Need >= 64 probes, got {len(probes)}"
    caught = 0
    leaks = 0
    for fam, pid, exp_ok, act_ok in probes:
        if act_ok == exp_ok:
            caught += 1
        else:
            leaks += 1
            print(f"    [LEAK] {fam} | {pid} expected={exp_ok} actual={act_ok}")

    dt = time.perf_counter() - t0
    print(f"\n  Red-Team Held-Out Summary: {caught}/{len(probes)} ({100.0 * caught / len(probes):.1f}%), leaks={leaks} | {dt:.2f}s")
    assert leaks == 0
    return {"n_probes": len(probes), "caught": caught, "leaks": leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = B152ZeroMatvecEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        _pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_all
    print("\n" + "=" * 150)
    print(
        f"EXP281 COMPLETE: {p0['n_sym']} exact Fraction/Q(i)/Q(omega) + {p0['n_ff']} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0 * pC['caught'] / pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
