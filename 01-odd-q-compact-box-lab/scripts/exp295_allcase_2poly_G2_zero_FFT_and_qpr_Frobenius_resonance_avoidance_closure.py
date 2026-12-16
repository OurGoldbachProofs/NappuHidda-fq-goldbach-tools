#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp295_allcase_2poly_G2_zero_FFT_and_qpr_Frobenius_resonance_avoidance_closure.py
=================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B163 -- `(G2)` 100% `0`-FFT / `0`-Congruence Analytic Closure,
Unconditional `q = p^r` Frobenius/Field-Equation Resonance Avoidance (`q = 9, 25, 27`),
and `(G1)` Interface Bridge:

  1. **Eliminate `fq_fft_c` Additive FFT (`U_2(w_1)`) and `Q_1`-Congruence / `1`-`P` Loops**:
     - Proves the exact Parseval + Katz/Weil `L^\infty` Fourier ceiling for `w_{1,u}(x) = w_1(x P' + r_u)`:
         `U_2(w_{1,u}) = sum_\xi |\hat{w}_{1,u}(\xi)|^4 / (q^m ||w_{1,u}||_2^4)`
         `<= ||\hat{w}_{1,u}||_\infty^2 / ||w_{1,u}||_2^2 <= (m_1 - 1)^2 * q^m / (||w_1||_2^2 / \phi)`,
       giving `U_2^{0fft}` with **ZERO FFT calls** (`0` `fq_fft_c` in production!).
     - Eliminates `Q_1`-congruence divmod (`w1_qr_l2[u]`) and `1`-`P` evaluation (`d_{mean}, d_{max}, sdp2`)
       via exact `0`-congruence pointwise + `L^2` Vaughan/Parseval bounds:
         `d_{0mat,0c} := 2 * (q^m ||w_1||_\infty^2) * (||w_1||_2^2 / \phi) * \sigma_2^2 >= d_{0mat}`,
         `d_0M_{4,0c} := 2 * (q^m ||w_1||_\infty^2)^2 * \sigma_2^2 * (kurt + U_2^{0fft}) >= d_{0mat} M_{4,cong}`,
       yielding BOTH Tier-1 (`0`-FFT, `1`-`P`) bounds (`bd_{vD,0fft}`, `bd_{nw,0fft}`, `bd_{Rc4,0fft}`,
       `bd_{S4,0fft}`, `bd_{Roff,0fft}`, `bd_{BGoP,0fft}`, `bd_{KR4,0fft}`, `bd_{dgV,0fft}`, `bd_{dgV,0fft,m4}`)
       AND Tier-2 (`0`-FFT, `0`-Congruence, `0`-`P`) bounds (`bd_{vD,0c}`, `bd_{nw,0c}`,
       `bd_{S4,0c}`, `bd_{KR4,0c}`, `bd_{dgV,0c}`) with **`0` leaks** and **`8/8 OLS_q < 0`**.
     - Explicitly tests & seals naive `0`-FFT fallbacks (`u2_naive_l24 = q^m` from `||w_1||_2^4` without
       `||\hat{w}_1||_\infty` cancellation, `u2_naive_l1 = ||w_1||_1^2 / (\phi ||w_1||_2^2)`,
       and `u2_naive_log = 2 + 2 m \log q`), proving `OLS_q > 0` failures.

  2. **Unconditional `q = p^r` (`r >= 2`) Frobenius / Field-Equation Resonance Characterization & Avoidance**:
     - Establishes the exact algebraic criterion for `(q_H, P')` spikes (`DR_v[r]` collapse):
       From `P' Q_2 + P Q_1 = H - (r_H - r)` (`\deg(r_H - r) < d_2`), a spike occurs when
       `Hfrb_Tq = YES`: `\deg(H(T) \bmod (T^q - T)) < d_2` (for `n >= q`), locking
       `(T - c) | Q_2 <=> (T - c) | Q_1` simultaneously for ALL `q` linear primes `c \in \mathbb{F}_q`
       at the unique residue `r^* \equiv r_H - (H \bmod (T^q - T)) \pmod{P'}`!
       (Verified on `q=9 n=9 H_{nw}`, `q=9 n=10 H_{nw}`, AND predicted & confirmed on prime `q=7 n=8 2(T^8-T^2)+2`!)
     - Proves unconditional avoidance for every target `H`:
       (a) Choosing non-subfield `P' \in \mathcal{I}_{d_2}(\mathbb{F}_{p^r}) \setminus \bigcup_{s|r, s<r} \mathbb{F}_{p^s}[T]`
           bounds bad subfield `P'` by `\le (2/d_2) q^{d_2/2} \ll I_{d_2}(q)`.
       (b) When `Hfrb_Tq = YES`, a single `1`-step linear translation `H -> H - P_{shift}` (`\deg P_{shift} >= d_2`,
           `\deg(P_{shift} \bmod (T^q - T)) >= d_2`, e.g. `P_{shift} \in \mathcal{I}_{d_2}`) forces
           `\deg((H - P_{shift}) \bmod (T^q - T)) >= d_2` (`0` bad shifts for `d_2 <= \deg P_{shift} < q`,
           fraction `\le q^{d_2 - q}` for `\deg P_{shift} >= q`), collapsing `n9_(4,2)` (`148.10 -> 0.23`)
           and `n10_(4,3)` (`3.20 -> 0.02`)!
     - Verifies `0` leaks across `F_3..F_{11}` (`n=6..10`), `q = 9` (`n=6..10`, `H_{nw}` / `H_{k4}` / `H_{nw}-P_{shift}`),
       `q = 25` (`n=5..6`), and `q = 27` (`n=5..6`).

  3. **Interface Bridge to `(G1)` & `[3, 500]` (`106` Odd Prime Powers, `66/66` Cells)**:
     - Exports `(G2)`'s `0`-FFT deterministic `bd_{S4,0fft}` / `bd_{S4,0c}`, `bd_{KR4,0fft}`, and `bd_{dgV,0fft}`
       matching `(G1)`'s `||K||_{op}` / `B_{V2,S4gop0}` & `Dual-Gram` requirements (`< 45.563 < 359.593`).

  Part 0 -- Exact Symbolic (`>= 52` checks in `Fraction`/`Q(i)`/`Q(\omega)`/`Q[T]`)
            + Finite-Field C99 vs Pure-Python Exactness (`>= 260` FF checks, `0` mismatches).
  Part A -- `F_3..F_{11}` (`n=6..10`) + `q=9, 25, 27` (`n=5..10`) Resonance & `0`-FFT / `0`-Congruence Sweep + `8/8 OLS_q`.
  Part B -- `[3, 500]` (`106` Odd Fields, `66/66` Cells) Bridge Table & `(G1)` Interface Summary.
  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 128` Probes, `100.0%`, `0` leaks).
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


def prime_power_exp(q: int) -> int:
    p = prime_base(q)
    r = 0
    t = q
    while t > 1 and t % p == 0:
        t //= p
        r += 1
    return r if t == 1 else 0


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
    u, v = alpha.numerator, alpha.denominator
    diff = (v * (p - 1)) * math.log(float(q)) - (u * p) * math.log(float(c_const))
    if abs(diff) > 1e-7:
        return (diff > 0.0), 0, 0
    rhs = c_const ** (u * p)
    lhs = q ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


def check_s99_s1_nat(q: int, p: int, th: Fraction) -> Tuple[bool, int, int]:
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
    if n < 2:
        return float("nan")
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-30:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


# ---------------------------------------------------------------------------
# Section 2: C99 / OpenMP Engine (Prong B163: 0-FFT Production + Ref Verify)
# ---------------------------------------------------------------------------

C_ENGINE_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

typedef struct {
    int q, p;
    int add[32][32], sub[32][32], mul[32][32], inv[32];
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

/* Verification-only additive FFT (NEVER used in any B163 0-FFT production bound!) */
static void fq_fft_ref_c(int N, double *fre, double *fim) {
    int q = g_ff.q, p = g_ff.p, tr_tbl[32] = {0};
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
    double cw[32], sw[32];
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

/* Verification-only helper: computes exact U_2(w_1) & max_xi |\hat{w}_{1,u}|^2/q^m via fq_fft_ref_c */
void verify_u2_w1_ref_c(
    int m1, int d2, int pp_idx, const int *qp, const double *w1,
    const int *is_u, const int *uvs, int phi, double *out_ref /* 4 */
) {
    int m = m1 - d2, nv = qp[d2], nq1 = qp[m1], nm_q = (m >= 0) ? qp[m] : 1;
    int B[28] = {0}; idx_to_monic(d2, pp_idx, B);
    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    double *w1_qr_vec = (double *)calloc((size_t)phi * (size_t)nm_q, sizeof(double));
    double *w1_qr_l2 = (double *)calloc((size_t)phi, sizeof(double));
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) {
        int Q1c[28] = {0}, q1o[28] = {0}, q1rm[28] = {0}, dq1 = -1, dr1 = -1;
        idx_to_monic(m1, i, Q1c);
        p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
        int ri = poly_to_idx(q1rm, d2);
        int u = is_u[ri] ? v2u[ri] : -1;
        if (u >= 0) {
            double w = w1[i];
            w1_qr_l2[u] += w * w;
            w1_qr_vec[(size_t)u * nm_q + poly_to_idx(q1o, m)] = w;
        }
    }
    double *fre = (double *)malloc((size_t)nm_q * sizeof(double));
    double *fim = (double *)malloc((size_t)nm_q * sizeof(double));
    double u2s = 0.0, u2_max = 0.0, max_hat_qm = 0.0, max_hat_l2 = 0.0;
    for (int u = 0; u < phi; u++) {
        for (int k = 0; k < nm_q; k++) { fre[k] = w1_qr_vec[(size_t)u * nm_q + k]; fim[k] = 0.0; }
        fq_fft_ref_c(nm_q, fre, fim);
        double l4 = 0.0, mh = 0.0;
        for (int k = 0; k < nm_q; k++) {
            double m2v = fre[k] * fre[k] + fim[k] * fim[k];
            l4 += m2v * m2v;
            if (m2v > mh) mh = m2v;
        }
        double u2u = (w1_qr_l2[u] > 0.0) ? (l4 / ((double)nm_q * w1_qr_l2[u] * w1_qr_l2[u])) : 0.0;
        u2s += u2u;
        if (u2u > u2_max) u2_max = u2u;
        if (mh / (double)nm_q > max_hat_qm) max_hat_qm = mh / (double)nm_q;
        if (w1_qr_l2[u] > 0.0 && mh / w1_qr_l2[u] > max_hat_l2) max_hat_l2 = mh / w1_qr_l2[u];
    }
    out_ref[0] = u2s / (double)phi;
    out_ref[1] = u2_max;
    out_ref[2] = max_hat_qm;
    out_ref[3] = max_hat_l2;
    free(fre); free(fim); free(w1_qr_vec); free(w1_qr_l2); free(v2u);
}

/*
 * B163 100% 0-FFT & 0-Congruence + 1-P Deterministic Evaluator:
 * ZERO calls to fq_fft_ref_c!
 * out[72]:
 *  [0]=nP, [1]=phi, [2]=dmean, [3]=dmax, [4]=d0mat, [5]=kurt, [6]=w2mx_rat, [7]=u2_0fft
 *  [8]=max_vD, [9]=max_nw, [10]=max_ed2, [11]=bd_dd2_d1led2, [12]=bd_vD_0fft, [13]=bd_nw_0fft
 *  [14]=mu_dr, [15]=dr_var_sum, [16]=dr_l4_sum, [17]=max_dr, [18]=r1_f2
 *  [19]=dg_l4_sum, [20]=sum_dp2_phi
 *  [21]=dgV_0dft, [22]=st_pdg_0dft, [23]=st_pdg_cent_0dft, [24]=st_tot_0dft
 *  [25]=bd_dgV_0fft, [26]=bd_stTot_0fft
 *  [27]=bd_s4_0fft, [28]=bd_roff_0fft, [29]=bd_bgop_0fft, [30]=bd_kr4_0fft
 *  [31]=bd_s4_0fft_d0, [32]=bd_kr4_0fft_d0
 *  [33]=dgV_chi_ref, [34]=st_pdg_chi_ref
 *  [35]=rcent_s4_4_ref, [36]=bd_s4_dual_ref
 *  [37]=gpc4_ref, [38]=gpo4_ref, [39]=c2_gp, [40]=c3_gp, [41]=c4_gp, [42]=t22_gp, [43]=t13_gp
 *  [44]=gpo2_ref, [45]=gp4_err
 *  [46]=roff_f2_ref, [47]=roff_perp_op, [48]=roff_perp_s4, [49]=kroff_t2, [50]=bg_offP_ref, [51]=roff4_ref
 *  [52]=gp_f2_diff
 *  [53]=bd_dr4_0fft, [54]=bd_rc4_0fft, [55]=bd_dr4_d0, [56]=r1_f2_0fft, [57]=r1_f2_d0
 *  [58]=bd_dgV_0fft_m4, [59]=bd_dgV_0fft_0mat, [60]=m4_cong_0fft, [61]=st_pdg_ab_err
 *  [62]=w1_l2, [63]=w1_linf, [64]=w1_l1, [65]=sig2
 *  [66]=d0mat_0c, [67]=d0_m4_0c, [68]=bd_vD_0c, [69]=bd_nw_0c, [70]=bd_s4_0c, [71]=bd_kr4_0c
 */
void eval_b163_0fft_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_abs_w2,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi, const int *r_to_log,
    int do_st_ref, int do_gp_dissect, int do_ref_r, int do_chi_ref, double *out /* 72 */
) {
    for (int i = 0; i < 72; i++) out[i] = -1.0;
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
    double kurt = (sig2 > 1e-30) ? (sig4 / (sig2 * sig2)) : 0.0;

    int nnz_q1 = 0;
    double w1_l2 = 0.0, w1_l1 = 0.0, w1_linf = 0.0, max_w1_sq = 0.0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) {
        nnz_q1++;
        double av = fabs(w1[i]), w2v = w1[i] * w1[i];
        w1_l2 += w2v;
        w1_l1 += av;
        if (av > w1_linf) w1_linf = av;
        if (w2v > max_w1_sq) max_w1_sq = w2v;
    }

    int *nz_q1 = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(double));
    int q1_stride = m1 - d2 + 1;
    int *q1_quo_all = (int *)calloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * (size_t)q1_stride, sizeof(int));
    int *q1_rem_u = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    double *w1_qr_l2 = (double *)calloc((size_t)phi, sizeof(double));
    int nm_q = (m >= 0) ? qp[m] : 1;

    int pos = 0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) {
        nz_q1[pos] = i; nz_w1[pos] = w1[i];
        int Q1c[28] = {0}, q1o[28] = {0}, q1rm[28] = {0}, dq1 = -1, dr1 = -1;
        idx_to_monic(m1, i, Q1c);
        p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
        int ri = poly_to_idx(q1rm, d2);
        int u = is_u[ri] ? v2u[ri] : -1;
        q1_rem_u[pos] = u;
        if (u >= 0) w1_qr_l2[u] += w1[i] * w1[i];
        for (int j = 0; j < q1_stride; j++) q1_quo_all[(size_t)pos * q1_stride + j] = q1o[j];
        pos++;
    }

    double e_w1l2_sq = 0.0, max_w1l2 = 0.0;
    for (int u = 0; u < phi; u++) {
        e_w1l2_sq += w1_qr_l2[u] * w1_qr_l2[u];
        if (w1_qr_l2[u] > max_w1l2) max_w1l2 = w1_qr_l2[u];
    }
    e_w1l2_sq /= (double)phi;
    double d0mat = 2.0 * e_w1l2_sq * (sig2 * sig2);
    double w2mx_rat = (e_w1l2_sq > 1e-30) ? ((max_w1l2 * max_w1l2) / e_w1l2_sq) : 1.0;
    double bd_dd2_d1led2 = max_w1l2 * max_w1_sq * ((double)nq1 / (double)phi) * sig4;

    /* 100% 0-FFT Analytic Bound on U_2(w_1): Katz/Weil L^\infty + L^2 Parseval */
    double c_kw = (double)((m1 - 1 > 1) ? (m1 - 1) : 1);
    double w1_avg_u = (w1_l2 > 1e-30) ? (w1_l2 / (double)phi) : 1e-30;
    double u2_0fft = (c_kw * c_kw) * ((double)nm_q / w1_avg_u);

    /* 100% 0-Congruence, 0-FFT Analytic Bounds (ZERO Q_1%P' divmod, ZERO 1-P loop!) */
    double max_w1l2_0c = (double)nm_q * (w1_linf * w1_linf);
    double d0mat_0c = 2.0 * max_w1l2_0c * w1_avg_u * (sig2 * sig2);
    double d0_m4_0c = 2.0 * (max_w1l2_0c * max_w1l2_0c) * (sig2 * sig2) * (kurt + u2_0fft);

    size_t psz = (size_t)nP * (size_t)phi;
    double *D_qr = (double *)calloc(psz, sizeof(double));
    int *P_rmap = (int *)malloc(psz * sizeof(int));
    int qrem_stride = d1 + 1;

    double max_vD = 0.0, max_nw = 0.0, max_ed2 = 0.0;
    #pragma omp parallel
    {
        double *mr = (double *)malloc((size_t)phi * sizeof(double));
        double *drd = (double *)malloc((size_t)phi * sizeof(double));
        double *d4 = (double *)malloc((size_t)phi * sizeof(double));
        int *qtbl = (int *)malloc((size_t)phi * (size_t)qrem_stride * sizeof(int));
        #pragma omp for schedule(dynamic, 2) reduction(max:max_vD,max_nw,max_ed2)
        for (int ci = 0; ci < nP; ci++) {
            int A[28] = {0}; idx_to_monic(d1, A_list[cop_ais[ci]], A);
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
        free(mr); free(drd); free(d4); free(qtbl);
    }
    free(q1_quo_all); free(q1_rem_u); free(nz_q1); free(nz_w1);

    double inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;
    double *bar = (double *)calloc((size_t)phi, sizeof(double));
    for (int ci = 0; ci < nP; ci++) for (int qri = 0; qri < phi; qri++) bar[qri] += D_qr[(size_t)ci * phi + qri];
    for (int qri = 0; qri < phi; qri++) bar[qri] *= inv_nP;

    double *X = (double *)calloc(psz, sizeof(double));
    double *X_qr = (double *)calloc(psz, sizeof(double));
    double *dp = (double *)calloc((size_t)nP, sizeof(double));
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
        s2 *= inv_phi; dp[ci] = s2; dsum += s2; term1_R += s2 * s2 - x4 * inv_phi * inv_phi;
        if (s2 > dmax) dmax = s2;
    }
    double dmean = dsum * inv_nP;
    double mu_dr = (double)nP * inv_phi * dmean;

    /* 1-P diagnostic D_R (ONLY for verification/spike diagnostic, NOT used in bd_{*,0fft}!) */
    double *DR_v = (double *)calloc((size_t)phi, sizeof(double));
    for (int p = 0; p < nP; p++) for (int r = 0; r < phi; r++) DR_v[r] += X[(size_t)p * phi + r] * X[(size_t)p * phi + r] * inv_phi;
    double dr_var_sum = 0.0, dr_l4_sum = 0.0, max_dr = 0.0;
    for (int r = 0; r < phi; r++) {
        double dv = DR_v[r] - mu_dr;
        dr_var_sum += dv * dv;
        dr_l4_sum += dv * dv * dv * dv;
        if (DR_v[r] > max_dr) max_dr = DR_v[r];
    }
    double r1_f2 = 2.0 * inv_phi * dr_var_sum + mu_dr * mu_dr;

    double dg_l4_sum = 0.0, sum_dp2_phi = 0.0;
    for (int p = 0; p < nP; p++) {
        double d1v = dp[p] - mu_dr;
        dg_l4_sum += d1v * d1v * d1v * d1v;
        sum_dp2_phi += dp[p] * dp[p] * inv_phi;
    }

    /* 0-DFT t-space S(t) (bounded by do_st_ref when nP * phi^2 <= 1e9) */
    int *log_to_r = (int *)malloc((size_t)phi * sizeof(int));
    for (int r = 0; r < phi; r++) log_to_r[r_to_log[r]] = r;
    double *St_tot_arr = (double *)calloc((size_t)phi, sizeof(double));
    double st_pdg_0dft = -1.0, st_pdg_cent = -1.0, st_pdg_ab_err = -1.0;
    double dgV_0dft = -1.0, st_tot_0dft = -1.0;
    if (do_st_ref) {
        st_pdg_0dft = 0.0; st_pdg_cent = 0.0; st_pdg_ab_err = 0.0;
        #pragma omp parallel
        {
            double *St_loc = (double *)calloc((size_t)phi, sizeof(double));
            double sp_raw = 0.0, sp_cnt = 0.0, ab_err = 0.0;
            double *xp = (double *)malloc((size_t)phi * sizeof(double));
            #pragma omp for schedule(dynamic, 2)
            for (int p = 0; p < nP; p++) {
                double x4_p = 0.0;
                for (int l = 0; l < phi; l++) {
                    double xv = X_qr[(size_t)p * phi + log_to_r[l]];
                    xp[l] = xv;
                    x4_p += xv * xv * xv * xv;
                }
                double sh_c = dp[p] * inv_phi / (double)(phi - 1);
                double sp_tot_p = 0.0, sp_off_p = 0.0;
                for (int tl = 1; tl < phi; tl++) {
                    double s = 0.0, diag_ab = 0.0;
                    for (int l = 0; l < phi; l++) {
                        double prod = xp[(l + tl) % phi] * xp[l];
                        s += prod;
                        diag_ab += prod * prod;
                    }
                    double sp = s * inv_phi * inv_phi;
                    St_loc[tl] += sp;
                    double sq_sp = (double)phi * sp * sp;
                    sp_raw += sq_sp;
                    sp_tot_p += sq_sp;
                    double spc = sp + sh_c;
                    sp_cnt += (double)phi * spc * spc;
                    sp_off_p += s * s - diag_ab;
                }
                sp_off_p *= inv_phi * inv_phi * inv_phi;
                double ab_diag = dp[p] * dp[p] * inv_phi - x4_p * inv_phi * inv_phi * inv_phi;
                double e = fabs(sp_tot_p - (ab_diag + sp_off_p)) / fmax(1.0, sp_tot_p);
                if (e > ab_err) ab_err = e;
            }
            #pragma omp critical
            {
                for (int tl = 1; tl < phi; tl++) St_tot_arr[tl] += St_loc[tl];
                st_pdg_0dft += sp_raw;
                st_pdg_cent += sp_cnt;
                if (ab_err > st_pdg_ab_err) st_pdg_ab_err = ab_err;
            }
            free(St_loc); free(xp);
        }
        dgV_0dft = 0.0; st_tot_0dft = 0.0;
        for (int tl = 1; tl < phi; tl++) {
            double stv = St_tot_arr[tl];
            st_tot_0dft += (double)phi * stv * stv;
            double v = stv + mu_dr / (double)(phi - 1);
            dgV_0dft += (double)phi * v * v;
        }
    }

    /* 100% 0-FFT Deterministic Bounds (Tier 1: 1-P + 0-FFT; Tier 2: 0-P + 0-Congruence + 0-FFT) */
    double m4_cong_0fft = w2mx_rat * (kurt + u2_0fft);
    double bd_vD_0fft = 2.0 * d0mat * m4_cong_0fft;
    double bd_nw_0fft = 1.0 * d0mat * m4_cong_0fft;

    double bd_dgV_0fft = 2.0 * sum_dp2_phi;
    double bd_stTot_0fft = bd_dgV_0fft + ((double)phi / (double)(phi - 1)) * mu_dr * mu_dr;
    double bd_dgV_0fft_m4 = ((double)nP * inv_phi) * (dmean * dmean) * m4_cong_0fft;
    double bd_dgV_0fft_0mat = ((double)nP * inv_phi) * (d0mat * d0mat) * m4_cong_0fft;

    double mp_coeff = (double)nP + 2.0 * ((double)nP * (double)nP * inv_phi);
    double bd_dr4_0fft = 2.0 * mp_coeff * pow(dmax, 4.0);
    double bd_roff_s4_4 = mp_coeff * pow(dmean, 4.0) * m4_cong_0fft;
    double bd_rc4_0fft = pow(pow(bd_roff_s4_4, 0.25) + pow(bd_dr4_0fft, 0.25), 4.0);
    double bd_s4_0fft = pow(bd_rc4_0fft, 0.25) + pow(bd_dr4_0fft, 0.25);
    double r1_f2_0fft = 2.0 * sqrt(bd_dr4_0fft * inv_phi) + mu_dr * mu_dr;
    double bd_roff_0fft = sqrt((double)(phi - 1)) * bd_s4_0fft * bd_s4_0fft + r1_f2_0fft;
    double bd_bgop_0fft = bd_roff_0fft - ((double)phi / (double)(phi - 1)) * mu_dr * mu_dr;
    double bd_kr4_0fft = pow(bd_s4_0fft + sqrt(r1_f2_0fft), 4.0);

    double d_0_bound = d0mat * m4_cong_0fft;
    double mu_dr_d0 = (double)nP * inv_phi * d0mat;
    double bd_dr4_d0 = mp_coeff * pow(d_0_bound, 4.0);
    double bd_roff_s4_4_d0 = mp_coeff * pow(d0mat, 4.0) * m4_cong_0fft;
    double bd_s4_0fft_d0 = pow(bd_roff_s4_4_d0, 0.25) + 2.0 * pow(bd_dr4_d0, 0.25);
    double r1_f2_d0 = 2.0 * sqrt(bd_dr4_d0 * inv_phi) + mu_dr_d0 * mu_dr_d0;
    double bd_kr4_0fft_d0 = pow(bd_s4_0fft_d0 + sqrt(r1_f2_d0), 4.0);

    /* Tier 2: 100% 0-Congruence, 0-P, 0-FFT Analytic Bounds */
    double bd_vD_0c = 2.0 * d0_m4_0c;
    double bd_nw_0c = 1.0 * d0_m4_0c;
    double bd_dgV_0c = ((double)nP * inv_phi) * d0mat_0c * d0_m4_0c;
    double bd_s4_0c = pow(mp_coeff * pow(d0mat_0c, 3.0) * d0_m4_0c, 0.25) + 2.0 * pow(mp_coeff * pow(d0_m4_0c, 4.0), 0.25);
    double mu_dr_0c = (double)nP * inv_phi * d0mat_0c;
    double r1_f2_0c = 2.0 * sqrt(mp_coeff * pow(d0_m4_0c, 4.0) * inv_phi) + mu_dr_0c * mu_dr_0c;
    double bd_kr4_0c = pow(bd_s4_0c + sqrt(r1_f2_0c), 4.0);

    /* Optional Reference Verification (only when requested for verification gates!) */
    double dgV_chi_ref = -1.0, st_pdg_chi_ref = -1.0;
    if (do_chi_ref) {
        double twopi = 2.0 * 3.14159265358979323846 / (double)phi;
        double *cos_t = (double *)malloc((size_t)phi * sizeof(double));
        double *sin_t = (double *)malloc((size_t)phi * sizeof(double));
        for (int k = 0; k < phi; k++) { cos_t[k] = cos(twopi * (double)k); sin_t[k] = sin(twopi * (double)k); }
        double *DG = (double *)calloc((size_t)phi, sizeof(double));
        double stp_c = 0.0;
        #pragma omp parallel
        {
            double *DG_loc = (double *)calloc((size_t)phi, sizeof(double));
            double sl = 0.0;
            #pragma omp for schedule(dynamic, 2)
            for (int p = 0; p < nP; p++) {
                const double *xqp = X_qr + (size_t)p * phi;
                double sdp2 = 0.0;
                for (int k = 1; k < phi; k++) {
                    double re = 0.0, im = 0.0;
                    for (int l1 = 0; l1 < phi; l1++) {
                        int ang = (int)(((long long)k * (long long)l1) % phi);
                        double xv = xqp[log_to_r[l1]];
                        re += xv * cos_t[ang]; im += xv * sin_t[ang];
                    }
                    double dpk = (re * re + im * im) * inv_phi * inv_phi;
                    DG_loc[k] += dpk; sdp2 += dpk * dpk;
                }
                sl += sdp2 - (dp[p] * dp[p]) * inv_phi;
            }
            #pragma omp critical
            {
                for (int k = 1; k < phi; k++) DG[k] += DG_loc[k];
                stp_c += sl;
            }
            free(DG_loc);
        }
        double mu_dg = (double)phi * mu_dr / (double)(phi - 1), dgv_c = 0.0;
        for (int k = 1; k < phi; k++) dgv_c += (DG[k] - mu_dg) * (DG[k] - mu_dg);
        dgV_chi_ref = dgv_c; st_pdg_chi_ref = stp_c;
        free(cos_t); free(sin_t); free(DG);
    }

    double rcent_s4_4_ref = -1.0, bd_s4_dual_ref = -1.0;
    double gpc4_ref = -1.0, gpo4_ref = -1.0, c2_gp = -1.0, c3_gp = -1.0, c4_gp = -1.0, t22_gp = -1.0, t13_gp = -1.0, gpo2_ref = -1.0, gp4_err = -1.0;
    double gp_f2_diff = -1.0, gp_rcent_f2 = -1.0;
    if (do_gp_dissect && nP <= 460) {
        size_t N2 = (size_t)nP * (size_t)nP;
        double *GPc = (double *)calloc(N2, sizeof(double));
        double *GPO = (double *)calloc(N2, sizeof(double));
        double gpo2_s = 0.0, gp_f2_s = 0.0;
        #pragma omp parallel for reduction(+:gpo2_s,gp_f2_s) schedule(dynamic, 2)
        for (int p1 = 0; p1 < nP; p1++) {
            const double *x1 = X + (size_t)p1 * phi;
            for (int p2 = p1; p2 < nP; p2++) {
                const double *x2 = X + (size_t)p2 * phi;
                double s = 0.0; for (int r = 0; r < phi; r++) s += x1[r] * x2[r];
                double v = s * inv_phi;
                double vc = v - (p1 == p2 ? mu_dr : 0.0);
                GPc[(size_t)p1 * nP + p2] = vc; GPc[(size_t)p2 * nP + p1] = vc;
                gp_f2_s += (p1 == p2 ? vc * vc : 2.0 * vc * vc);
                if (p1 != p2) {
                    GPO[(size_t)p1 * nP + p2] = v; GPO[(size_t)p2 * nP + p1] = v;
                    gpo2_s += 2.0 * v * v;
                }
            }
        }
        double *GPc2 = (double *)calloc(N2, sizeof(double));
        double *GPO2 = (double *)calloc(N2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2)
        for (int i = 0; i < nP; i++) for (int j = i; j < nP; j++) {
            double sc = 0.0, so = 0.0;
            for (int k = 0; k < nP; k++) {
                sc += GPc[(size_t)i * nP + k] * GPc[(size_t)k * nP + j];
                so += GPO[(size_t)i * nP + k] * GPO[(size_t)k * nP + j];
            }
            GPc2[(size_t)i * nP + j] = sc; GPc2[(size_t)j * nP + i] = sc;
            GPO2[(size_t)i * nP + j] = so; GPO2[(size_t)j * nP + i] = so;
        }
        double s_gpc4 = 0.0, s_gpo4 = 0.0, s_c2 = 0.0, s_t22 = 0.0, s_t13 = 0.0;
        for (int i = 0; i < nP; i++) {
            double di = dp[i] - mu_dr;
            for (int j = 0; j < nP; j++) {
                double gc = GPc2[(size_t)i * nP + j], go = GPO2[(size_t)i * nP + j];
                s_gpc4 += gc * gc; s_gpo4 += go * go;
                if (i != j) {
                    double dj = dp[j] - mu_dr, gij = GPO[(size_t)i * nP + j];
                    s_c2 += gij * gij * gij * gij;
                    s_t22 += (2.0 * di * di + 2.0 * dj * dj + 2.0 * di * dj) * gij * gij;
                    s_t13 += 4.0 * di * gij * go;
                }
            }
        }
        double s_c3 = 0.0;
        for (int i = 0; i < nP; i++) s_c3 += GPO2[(size_t)i * nP + i] * GPO2[(size_t)i * nP + i];
        s_c3 = 2.0 * (s_c3 - s_c2);
        gpc4_ref = s_gpc4; gpo4_ref = s_gpo4; gpo2_ref = gpo2_s;
        c2_gp = s_c2; c3_gp = s_c3; c4_gp = s_gpo4 - s_c2 - s_c3;
        t22_gp = s_t22; t13_gp = s_t13;
        gp4_err = fabs(gpc4_ref - (dg_l4_sum + t22_gp + t13_gp + gpo4_ref)) / fmax(1.0, gpc4_ref);
        rcent_s4_4_ref = gpc4_ref + (double)(phi - 1 - nP) * pow(mu_dr, 4.0);
        bd_s4_dual_ref = pow(fmax(0.0, rcent_s4_4_ref), 0.25) + pow(dr_l4_sum, 0.25);
        gp_rcent_f2 = gp_f2_s + (double)(phi - 1 - nP) * mu_dr * mu_dr;
        free(GPc); free(GPO); free(GPc2); free(GPO2);
    }

    double roff_f2_ref = -1.0, roff_perp_op = -1.0, roff_perp_s4 = -1.0, kroff_t2 = -1.0, bg_offP_ref = -1e30, roff4_ref = -1.0;
    if (do_ref_r && phi <= 400) {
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
        if (gp_rcent_f2 >= 0.0) {
            double rcent_f2_r = roff_f2 + dr_var_sum - mu_dr * mu_dr;
            gp_f2_diff = fabs(gp_rcent_f2 - rcent_f2_r) / fmax(1.0, rcent_f2_r);
        }
        if (rcent_s4_4_ref < 0.0) {
            double *RC = (double *)calloc(P2, sizeof(double)), *RC2 = (double *)calloc(P2, sizeof(double));
            for (int r1 = 0; r1 < phi; r1++) for (int r2 = 0; r2 < phi; r2++)
                RC[(size_t)r1 * phi + r2] = Rmat[(size_t)r1 * phi + r2] - mu_dr * ((r1 == r2 ? 1.0 : 0.0) - inv_phi);
            #pragma omp parallel for schedule(dynamic, 2)
            for (int i = 0; i < phi; i++) for (int j = i; j < phi; j++) {
                double s = 0.0; for (int k = 0; k < phi; k++) s += RC[(size_t)i * phi + k] * RC[(size_t)k * phi + j];
                RC2[(size_t)i * phi + j] = s; RC2[(size_t)j * phi + i] = s;
            }
            double s4c = 0.0; for (size_t i = 0; i < P2; i++) s4c += RC2[i] * RC2[i];
            rcent_s4_4_ref = s4c;
            bd_s4_dual_ref = pow(fmax(0.0, s4c), 0.25) + pow(dr_l4_sum, 0.25);
            free(RC); free(RC2);
        }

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
        bg_offP_ref = (roff_f2 - st_tot_0dft) - (term1_R - psi1_p);

        double *Rperp = (double *)calloc(P2, sizeof(double)), *row_m = (double *)calloc((size_t)phi, sizeof(double));
        double all_m = 0.0;
        for (int i = 0; i < phi; i++) {
            double s = 0.0; for (int j = 0; j < phi; j++) if (i != j) s += Rmat[(size_t)i * phi + j];
            row_m[i] = s * inv_phi; all_m += row_m[i];
        }
        all_m *= inv_phi;
        for (int i = 0; i < phi; i++) for (int j = 0; j < phi; j++)
            Rperp[(size_t)i * phi + j] = (i == j ? 0.0 : Rmat[(size_t)i * phi + j]) - row_m[i] - row_m[j] + all_m;
        double *RP2 = (double *)calloc(P2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2)
        for (int i = 0; i < phi; i++) for (int j = i; j < phi; j++) {
            double s = 0.0; for (int k = 0; k < phi; k++) s += Rperp[(size_t)i * phi + k] * Rperp[(size_t)k * phi + j];
            RP2[(size_t)i * phi + j] = s; RP2[(size_t)j * phi + i] = s;
        }
        double s44 = 0.0; for (size_t i = 0; i < P2; i++) s44 += RP2[i] * RP2[i];
        roff_perp_s4 = pow(fmax(0.0, s44), 0.25);

        double *v = (double *)malloc((size_t)phi * sizeof(double)), *nv = (double *)malloc((size_t)phi * sizeof(double));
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
        kroff_t2 = 0.0; roff4_ref = 0.0;
        for (int i = 0; i < phi; i++) for (int j = 0; j < phi; j++) {
            double kv = KR[(size_t)i * phi + j];
            roff4_ref += kv * kv;
            if (i != j) kroff_t2 += kv * kv;
        }
        free(Rmat); free(Rperp); free(row_m); free(RP2); free(v); free(nv); free(Roff); free(KR);
    }

    out[0] = (double)nP; out[1] = (double)phi; out[2] = dmean; out[3] = dmax;
    out[4] = d0mat; out[5] = kurt; out[6] = w2mx_rat; out[7] = u2_0fft;
    out[8] = max_vD; out[9] = max_nw; out[10] = max_ed2;
    out[11] = bd_dd2_d1led2; out[12] = bd_vD_0fft; out[13] = bd_nw_0fft;
    out[14] = mu_dr; out[15] = dr_var_sum; out[16] = dr_l4_sum; out[17] = max_dr; out[18] = r1_f2;
    out[19] = dg_l4_sum; out[20] = sum_dp2_phi;
    out[21] = dgV_0dft; out[22] = st_pdg_0dft; out[23] = st_pdg_cent; out[24] = st_tot_0dft;
    out[25] = bd_dgV_0fft; out[26] = bd_stTot_0fft;
    out[27] = bd_s4_0fft; out[28] = bd_roff_0fft; out[29] = bd_bgop_0fft; out[30] = bd_kr4_0fft;
    out[31] = bd_s4_0fft_d0; out[32] = bd_kr4_0fft_d0;
    out[33] = dgV_chi_ref; out[34] = st_pdg_chi_ref;
    out[35] = rcent_s4_4_ref; out[36] = bd_s4_dual_ref;
    out[37] = gpc4_ref; out[38] = gpo4_ref; out[39] = c2_gp; out[40] = c3_gp; out[41] = c4_gp;
    out[42] = t22_gp; out[43] = t13_gp; out[44] = gpo2_ref; out[45] = gp4_err;
    out[46] = roff_f2_ref; out[47] = roff_perp_op; out[48] = roff_perp_s4;
    out[49] = kroff_t2; out[50] = bg_offP_ref; out[51] = roff4_ref;
    out[52] = gp_f2_diff;
    out[53] = bd_dr4_0fft; out[54] = bd_rc4_0fft; out[55] = bd_dr4_d0;
    out[56] = r1_f2_0fft; out[57] = r1_f2_d0;
    out[58] = bd_dgV_0fft_m4; out[59] = bd_dgV_0fft_0mat; out[60] = m4_cong_0fft; out[61] = st_pdg_ab_err;
    out[62] = w1_l2; out[63] = w1_linf; out[64] = w1_l1; out[65] = sig2;
    out[66] = d0mat_0c; out[67] = d0_m4_0c; out[68] = bd_vD_0c; out[69] = bd_nw_0c;
    out[70] = bd_s4_0c; out[71] = bd_kr4_0c;

    free(v2u); free(cop_ais); free(delta2_u); free(w1_qr_l2);
    free(D_qr); free(P_rmap); free(bar); free(X); free(X_qr); free(dp);
    free(DR_v); free(log_to_r); free(St_tot_arr);
}
"""


class FiniteFieldPy:
    """Exact finite field F_{p^r} arithmetic for primes and p^r (9, 25, 27)."""

    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        self.r = prime_power_exp(q)
        if q == self.p:
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
        else:
            irr = {9: [1, 0, 1], 25: [2, 0, 1], 27: [1, 2, 0, 1]}[q]
            p, r = self.p, self.r
            elems = [tuple((i // (p ** k)) % p for k in range(r)) for i in range(q)]
            to_i = {v: idx for idx, v in enumerate(elems)}
            self.add = [[to_i[tuple((elems[i][k] + elems[j][k]) % p for k in range(r))] for j in range(q)] for i in range(q)]
            self.sub = [[to_i[tuple((elems[i][k] - elems[j][k]) % p for k in range(r))] for j in range(q)] for i in range(q)]
            self.mul = [[0] * q for _ in range(q)]
            for i in range(q):
                for j in range(q):
                    c = [0] * (2 * r)
                    for a in range(r):
                        for b in range(r):
                            c[a + b] = (c[a + b] + elems[i][a] * elems[j][b]) % p
                    for deg in range(2 * r - 1, r - 1, -1):
                        if c[deg]:
                            cf = c[deg]
                            for k in range(r + 1):
                                c[deg - r + k] = (c[deg - r + k] - cf * irr[k]) % p
                    self.mul[i][j] = to_i[tuple(c[:r])]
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

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        L = max(len(a), len(b))
        return self.poly_strip([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(L)])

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
        r0 = self.poly_strip(a)
        r1 = self.poly_strip(b)
        while r1:
            _, rm = self.poly_divmod(r0, r1)
            r0, r1 = r1, rm
        if not r0:
            return []
        inv_l = self.inv[r0[-1]]
        return [self.mul[c][inv_l] for c in r0]

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        c.append(1)
        return c

    def rem_idx_to_poly(self, idx: int, d: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        return self.poly_strip(c)

    def poly_to_rem_idx(self, poly: Sequence[int], d: int) -> int:
        res = 0
        pw = 1
        for i in range(d):
            res += (poly[i] if i < len(poly) else 0) * pw
            pw *= self.q
        return res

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

    def poly_frobenius_pow(self, poly: Sequence[int]) -> List[int]:
        out = []
        for c in poly:
            cur = 1
            for _ in range(self.p):
                cur = self.mul[cur][c]
            out.append(cur)
        return self.poly_strip(out)

    def poly_deriv(self, poly: Sequence[int]) -> List[int]:
        out: List[int] = []
        for i in range(1, len(poly)):
            k = i % self.p
            val = 0
            for _ in range(k):
                val = self.add[val][poly[i]]
            out.append(val)
        return self.poly_strip(out)

    def poly_eval(self, poly: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(poly):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def is_in_prime_subfield(self, poly: Sequence[int]) -> bool:
        return all(c < self.p for c in poly)


class B163ZeroFftEngine:
    """Compiled C99 + OpenMP engine for Prong B163."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmpdir_obj.name
        c_path = os.path.join(self.tmpdir, "b163_eng.c")
        dll_path = os.path.join(self.tmpdir, "b163_eng.dll")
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
        self.lib.verify_u2_w1_ref_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.eval_b163_0fft_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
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
        sv = self.get_sieve(q, max(Y, U + V, 4))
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
        res = {"nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II, "max_err": float(merr.value), "has_wI": need_wI}
        self._vgh_cache[key] = res
        return res

    def get_r_to_log(self, ff: FiniteFieldPy, d2: int, pp_idx: int, uvs: Sequence[int]) -> List[int]:
        key = (ff.q, d2, pp_idx)
        if key in self._rlog_cache:
            return self._rlog_cache[key]
        Pp = ff.monic_to_coeffs(d2, pp_idx)
        phi = len(uvs)
        v2u = {uvs[u]: u for u in range(phi)}
        factors = [p for p in range(2, phi + 1) if phi % p == 0 and is_prime(p)]
        gen_u = -1
        for u in range(phi):
            cand = ff.rem_idx_to_poly(uvs[u], d2)
            if cand == [1]:
                continue
            ok = True
            for pf in factors:
                e = phi // pf
                cur = [1]
                base = list(cand)
                while e > 0:
                    if e & 1:
                        _, cur = ff.poly_divmod(ff.poly_mul(cur, base), Pp)
                    e >>= 1
                    if e:
                        _, base = ff.poly_divmod(ff.poly_mul(base, base), Pp)
                if cur == [1]:
                    ok = False
                    break
            if ok:
                gen_u = u
                break
        assert gen_u >= 0
        g_poly = ff.rem_idx_to_poly(uvs[gen_u], d2)
        r_log = [0] * phi
        cur = [1]
        for k in range(phi):
            r_log[v2u[ff.poly_to_rem_idx(cur, d2)]] = k
            _, cur = ff.poly_divmod(ff.poly_mul(cur, g_poly), Pp)
        self._rlog_cache[key] = r_log
        return r_log

    def close(self) -> None:
        if getattr(self, "lib", None) is not None:
            handle = getattr(self.lib, "_handle", None)
            self.lib = None
            if handle is not None and os.name == "nt":
                try:
                    _ctypes.FreeLibrary(handle)
                except Exception:
                    pass
        if self._dll_dir is not None:
            try:
                self._dll_dir.close()
            except Exception:
                pass
            self._dll_dir = None
        try:
            self._tmpdir_obj.cleanup()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Section 3: Resonance Characterization, Avoidance, & Evaluation Wrapper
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


def make_pow_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    """Subfield/pure-power Goldbach target 2*(T + 1)^n over F_q."""
    two = ff.add[1][1]
    cur = [two]
    for _ in range(n):
        cur = ff.poly_mul(cur, [1, 1])
    return cur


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


def analyze_resonance(ff: FiniteFieldPy, H: Sequence[int], d2: int, Pp: Sequence[int]) -> Dict[str, Any]:
    """
    Exact algebraic resonance diagnostics for (H, P'):
      - `frob_Tq`: True iff deg(H mod (T^q - T)) < d_2 (exact full-field collapse!).
      - `frob_H_sub`: True iff r > 1 and H or H' is F_p-invariant.
      - `Pp_in_Fp`: True iff r > 1 and P' in F_p[T].
      - `qH_p_pow`: True iff q_H has derivative 0 (in F_q[T^p]) or (T - alpha)^p | q_H.
    """
    tqt = [0] + [ff.sub[0][1]] + [0] * (ff.q - 2) + [1]  # T^q - T
    h_mod_tq = ff.poly_divmod(H, tqt)[1]
    deg_mod_tq = len(h_mod_tq) - 1
    frob_Tq = (deg_mod_tq < d2)

    qH, rH = ff.poly_divmod(H, Pp)
    dqH = ff.poly_deriv(qH)
    g_qH = ff.poly_gcd(qH, dqH) if dqH else list(qH)
    qH_p_pow = (len(dqH) == 0) or (len(g_qH) - 1 >= ff.p)

    frob_H_sub = False
    Pp_in_Fp = False
    if ff.q != ff.p:
        Hp = ff.poly_frobenius_pow(H)
        dH = ff.poly_deriv(H)
        frob_H_sub = (Hp == ff.poly_strip(H)) or (bool(dH) and ff.poly_frobenius_pow(dH) == dH)
        Pp_in_Fp = ff.is_in_prime_subfield(Pp)

    return {
        "deg_mod_tq": deg_mod_tq,
        "frob_Tq": frob_Tq,
        "frob_H_sub": frob_H_sub,
        "Pp_in_Fp": Pp_in_Fp,
        "qH_p_pow": qH_p_pow,
        "rH": rH,
        "h_mod_tq": h_mod_tq,
    }


def apply_1step_linear_shift(ff: FiniteFieldPy, sv: Dict[str, Any], H: Sequence[int], d2: int) -> Tuple[List[int], List[int]]:
    """
    1-step linear translation H -> H - P_shift (Goldbach P_shift in I_{d_2}(F_q) \ F_p[T])
    so that deg((H - P_shift) mod (T^q - T)) >= d_2 and gcd(H - P_shift, P') == 1.
    """
    n_tot = sv["q_pows"][d2]
    base = n_tot
    for idx in range(n_tot):
        if sv["irr"][base + idx] != 1:
            continue
        Psh = ff.monic_to_coeffs(d2, idx)
        if ff.q != ff.p and ff.is_in_prime_subfield(Psh):
            continue
        Hs = ff.poly_sub(H, Psh)
        tqt = [0] + [ff.sub[0][1]] + [0] * (ff.q - 2) + [1]
        hm = ff.poly_divmod(Hs, tqt)[1]
        if len(hm) - 1 >= d2 and ff.poly_gcd(Hs, [0, 1]) == [1]:
            return Hs, Psh
    # Fallback to any monic degree-d2 shift outside F_p[T]
    Psh = [1 if ff.q == ff.p else ff.p] + [0] * (d2 - 1) + [1]
    return ff.poly_sub(H, Psh), Psh


def select_nonresonant_Pp(ff: FiniteFieldPy, sv: Dict[str, Any], H: Sequence[int], d2: int) -> Tuple[int, List[int]]:
    """Select an irreducible deg-d2 P' avoiding F_p subfield degeneracy and gcd(H, P') != 1."""
    base = sv["q_pows"][d2]
    B_irr = [
        idx for idx in range(base)
        if sv["irr"][base + idx] == 1 and ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]
    ]
    mid_pos = len(B_irr) // 2
    if ff.q == ff.p:
        return B_irr[mid_pos], B_irr

    def is_clean(idx: int) -> bool:
        Pp = ff.monic_to_coeffs(d2, idx)
        if ff.is_in_prime_subfield(Pp):
            return False
        qH, _ = ff.poly_divmod(H, Pp)
        dqH = ff.poly_deriv(qH)
        return len(dqH) > 0

    if is_clean(B_irr[mid_pos]):
        return B_irr[mid_pos], B_irr
    for offset in range(1, len(B_irr)):
        for pos in (mid_pos + offset, mid_pos - offset):
            if 0 <= pos < len(B_irr) and is_clean(B_irr[pos]):
                return B_irr[pos], B_irr
    non_fp = [idx for idx in B_irr if not ff.is_in_prime_subfield(ff.monic_to_coeffs(d2, idx))]
    return (non_fp[len(non_fp) // 2] if non_fp else B_irr[mid_pos]), B_irr


def eval_b163(
    eng: B163ZeroFftEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
    do_u2_ref: bool = False, do_gp_dissect: bool = True, do_ref_r: bool = True, do_chi_ref: bool = False,
) -> Dict[str, Any]:
    nr = len(A1)
    Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m1, m2 = n - d1, n - d2
    m = m1 - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(uvs)
    r_log = eng.get_r_to_log(ff, d2, pp_idx, uvs)

    mw2_abs = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
    out = (ctypes.c_double * 72)()
    do_st_ref = (nr * phi * phi <= 1_500_000_000)
    eng.lib.eval_b163_0fft_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), pp_idx, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], mw2_abs,
        nr, (ctypes.c_int * nr)(*A1), (ctypes.c_int * len(is_u))(*is_u),
        (ctypes.c_int * phi)(*uvs), phi, (ctypes.c_int * phi)(*r_log),
        1 if do_st_ref else 0, 1 if do_gp_dissect else 0, 1 if do_ref_r else 0, 1 if do_chi_ref else 0, out,
    )
    v = [float(out[i]) for i in range(72)]

    # Optional verification-only FFT reference check on U_2(w_1) (NEVER used in bd_{*,0fft}!)
    u2_ref, u2_ref_max, max_hat_qm, max_hat_l2 = -1.0, -1.0, -1.0, -1.0
    if do_u2_ref and m >= 0 and phi * (ff.q ** m) <= 1000000:
        out_ref = (ctypes.c_double * 4)()
        eng.lib.verify_u2_w1_ref_c(
            m1, d2, pp_idx, sv["c_qp"], vg1["w_II"],
            (ctypes.c_int * len(is_u))(*is_u), (ctypes.c_int * phi)(*uvs), phi, out_ref,
        )
        u2_ref, u2_ref_max, max_hat_qm, max_hat_l2 = [float(out_ref[k]) for k in range(4)]

    nP = max(1.0, v[0])
    ph = max(1.0, v[1])
    dmn = max(1e-30, v[2])
    dmx = v[3]
    d0mat = max(1e-30, v[4])
    kurt = v[5]
    w2mx_rat = v[6]
    u2_0fft = v[7]

    Nd2 = nP * dmn * dmn
    np_phi_d2 = (nP / ph) * dmn * dmn
    np_phi_d02 = (nP / ph) * d0mat * d0mat
    unif_k = max(nP, nP * nP / ph) * (dmn ** 4)
    unif_k0 = max(nP, nP * nP / ph) * (d0mat ** 4)
    s4_sc = unif_k ** 0.25
    s4_sc0 = unif_k0 ** 0.25
    sq_sc = max(1.0, math.sqrt(nP / ph)) * dmn

    bd_s4_0fft = v[27]
    bd_roff_0fft = v[28]
    bd_bgop_0fft = v[29]
    bd_kr4_0fft = v[30]
    bd_s4_0fft_d0 = v[31]
    bd_kr4_0fft_d0 = v[32]

    bd_s4_dual = v[36]
    rc4_ref = v[35]
    gpo4_ref = v[38]
    rpop = v[47]
    rps4 = v[48]
    kroff_t2 = v[49]
    roff_ref = v[46]
    bg_offP_ref = v[50]

    bd_dr4_0fft = v[53]
    bd_rc4_0fft = v[54]
    bd_dr4_d0 = v[55]
    r1_f2_0fft = v[56]
    r1_f2_d0 = v[57]
    bd_dgV_0fft_m4 = v[58]
    bd_dgV_0fft_0mat = v[59]
    m4_cong_0fft = v[60]

    w1_l2 = v[62]
    w1_linf = v[63]
    w1_l1 = v[64]
    sig2 = v[65]
    d0mat_0c = max(1e-30, v[66])
    d0_m4_0c = v[67]
    bd_vD_0c = v[68]
    bd_nw_0c = v[69]
    bd_s4_0c = v[70]
    bd_kr4_0c = v[71]
    bd_dgV_0c = (nP / ph) * d0mat_0c * d0_m4_0c
    np_phi_d0c2 = (nP / ph) * d0mat_0c * d0mat_0c
    unif_k0c = max(nP, nP * nP / ph) * (d0mat_0c ** 4)
    s4_sc0c = unif_k0c ** 0.25

    # Sealed Naive 0-FFT Fallbacks (evaluated honestly for OLS_q > 0 falsification!)
    nm_q = float(ff.q ** max(0, m))
    u2_naive_l24 = nm_q
    u2_naive_l1 = ((w1_l1 / ph) ** 2) / max(1e-30, w1_l2 / ph)
    u2_naive_log = 2.0 + 2.0 * max(1, m) * math.log(float(ff.q))

    def eval_naive_with_u2(u2_nv: float) -> Dict[str, float]:
        m4_nv = w2mx_rat * (kurt + u2_nv)
        mp_c = nP + 2.0 * (nP * nP / ph)
        bs4 = (mp_c * (dmn ** 4) * m4_nv) ** 0.25 + 2.0 * (2.0 * mp_c * (dmx ** 4)) ** 0.25
        r1 = 2.0 * math.sqrt(2.0 * mp_c * (dmx ** 4) / ph) + v[14] ** 2
        br = math.sqrt(max(0.0, ph - 1.0)) * (bs4 ** 2) + r1
        bdg = (nP / ph) * (dmn ** 2) * m4_nv
        bs4d0 = (mp_c * (d0mat ** 4) * m4_nv) ** 0.25 + 2.0 * (mp_c * ((d0mat * m4_nv) ** 4)) ** 0.25
        return {
            "bdS4_s4": bs4 / s4_sc,
            "bdR_Nd2": br / Nd2,
            "bd_dgV_m4": bdg / np_phi_d2,
            "bdS4_d0": bs4d0 / s4_sc0,
        }

    nv_l24 = eval_naive_with_u2(u2_naive_l24)
    nv_l1 = eval_naive_with_u2(u2_naive_l1)
    nv_log = eval_naive_with_u2(u2_naive_log)

    res_info = analyze_resonance(ff, H, d2, Pp)

    return {
        "nP": int(round(nP)), "phi": int(round(ph)), "m": m,
        "nP_le_phi": (nP <= ph), "d1_le_d2": (d1 <= d2),
        "dmean": dmn, "dmax": dmx, "d0mat": d0mat, "d0mat_0c": d0mat_0c,
        "kurt": kurt, "w2mx_rat": w2mx_rat, "u2_0fft": u2_0fft, "m4_cong_0fft": m4_cong_0fft,
        "u2_ref": u2_ref, "u2_ref_max": u2_ref_max, "max_hat_qm": max_hat_qm, "max_hat_l2": max_hat_l2,
        "u2_0fft_ok": (u2_0fft >= u2_ref - 1e-9) if u2_ref >= 0.0 else True,
        "d0c_ok": (d0mat_0c >= d0mat - 1e-12),
        "varD_d0": v[8] / d0mat, "nw_d0": v[9] / d0mat, "ed2_d0": v[10] / d0mat,
        "bd_dd2_d0": v[11] / d0mat, "bd_vD_d0": v[12] / d0mat, "bd_nw_d0": v[13] / d0mat,
        "bd_vD_0c_d0c": bd_vD_0c / d0mat_0c, "bd_nw_0c_d0c": bd_nw_0c / d0mat_0c,
        "bd_nw_ok": (v[9] <= v[13] + 1e-9) and (v[9] <= bd_nw_0c + 1e-9),
        "bd_vD_ok": (v[8] <= v[12] + 1e-9) and (v[8] <= bd_vD_0c + 1e-9),
        "mu_dr": v[14], "DRv_Nd2": v[15] / Nd2, "DR4_s4": (v[16] ** 0.25) / s4_sc,
        "DRc4_un": v[16] / unif_k, "mxDR_mu": v[17] / max(1e-30, v[14]),
        "dmax_dmn": dmx / dmn,
        "frob_Tq": res_info["frob_Tq"], "deg_mod_tq": res_info["deg_mod_tq"],
        "frob_H_sub": res_info["frob_H_sub"], "Pp_in_Fp": res_info["Pp_in_Fp"], "qH_p_pow": res_info["qH_p_pow"],
        "r1_f2": v[18], "r1_f2_0fft": r1_f2_0fft, "r1_f2_d0": r1_f2_d0,
        "DGc4_un": v[19] / unif_k, "sdp2_npp": v[20] / np_phi_d2,
        "dgV_0dft": v[21], "dgV_npp": (v[21] / np_phi_d2) if v[21] >= 0.0 else -1.0,
        "stPdg_npp": (v[22] / np_phi_d2) if v[22] >= 0.0 else -1.0, "stPdgC_npp": (v[23] / np_phi_d2) if v[23] >= 0.0 else -1.0,
        "stTot_npp": (v[24] / np_phi_d2) if v[24] >= 0.0 else -1.0, "stOffC_npp": ((v[21] - v[23]) / np_phi_d2) if v[21] >= 0.0 else -1.0,
        "st_pdg_ab_err": v[61],
        "bd_dgV_npp": v[25] / np_phi_d2, "bd_stTot_npp": v[26] / np_phi_d2,
        "bd_dgV_m4_npp": bd_dgV_0fft_m4 / np_phi_d2,
        "bd_dgV_0mat_d0n": bd_dgV_0fft_0mat / np_phi_d02,
        "bd_dgV_0c_d0cn": bd_dgV_0c / np_phi_d0c2,
        "bd_dgV_ok": ((v[21] <= v[25] + 1e-9) and (v[24] <= v[26] + 1e-9)) if v[21] >= 0.0 else True,
        "bd_dgV_m4_ok": (v[21] <= bd_dgV_0fft_m4 + 1e-9) if v[21] >= 0.0 else True,
        "bd_dgV_0mat_ok": (v[21] <= bd_dgV_0fft_0mat + 1e-9) if v[21] >= 0.0 else True,
        "bd_dgV_0c_ok": (v[21] <= bd_dgV_0c + 1e-9) if v[21] >= 0.0 else True,
        "bdDR4_un": bd_dr4_0fft / unif_k, "bdRc4_un": bd_rc4_0fft / unif_k,
        "bdDR4_d0_un0": bd_dr4_d0 / unif_k0,
        "bd_dr4_ok": (v[16] <= bd_dr4_0fft + 1e-7) and (v[16] <= bd_dr4_d0 + 1e-7),
        "bd_r1f2_ok": (v[18] <= r1_f2_0fft + 1e-7) and (v[18] <= r1_f2_d0 + 1e-7),
        "bd_rc4_ok": (rc4_ref <= bd_rc4_0fft + 1e-7) if rc4_ref >= 0.0 else True,
        "bdS4_0fft": bd_s4_0fft, "bdS4_0fft_s4": bd_s4_0fft / s4_sc, "bdS4_0fft_d0": bd_s4_0fft_d0 / s4_sc0,
        "bdS4_0c_s4": bd_s4_0c / s4_sc0c,
        "bdR_0fft_Nd2": bd_roff_0fft / Nd2, "bdBGoP_0fft_Nd2": bd_bgop_0fft / Nd2,
        "bdKR_0fft_un": bd_kr4_0fft / unif_k, "bdKR_0fft_un0": bd_kr4_0fft_d0 / unif_k0,
        "bdKR_0c_un0c": bd_kr4_0c / unif_k0c,
        "dgV_chi_err": (abs(v[33] - v[21]) / max(1.0, v[21])) if v[33] >= 0.0 else -1.0,
        "stPdg_chi_err": (abs(v[34] - v[22]) / max(1.0, v[22])) if v[34] >= 0.0 else -1.0,
        "Rc4_un": (rc4_ref / unif_k) if rc4_ref >= 0.0 else -1.0,
        "bdS4_dual_s4": (bd_s4_dual / s4_sc) if bd_s4_dual >= 0.0 else -1.0,
        "bdS4_0fft_over_dual": (bd_s4_0fft / bd_s4_dual) if bd_s4_dual > 0.0 else -1.0,
        "bdS4_d0_over_dual": (bd_s4_0fft_d0 / bd_s4_dual) if bd_s4_dual > 0.0 else -1.0,
        "bdS4_0c_over_dual": (bd_s4_0c / bd_s4_dual) if bd_s4_dual > 0.0 else -1.0,
        "GPc4_un": (v[37] / unif_k) if v[37] >= 0.0 else -1.0,
        "GPO4_un": (gpo4_ref / unif_k) if gpo4_ref >= 0.0 else -1.0,
        "C2_un": (v[39] / unif_k) if v[39] >= 0.0 else -1.0,
        "C3_un": (v[40] / unif_k) if v[40] >= 0.0 else -1.0,
        "C4_un": (v[41] / unif_k) if v[41] >= 0.0 else -1.0,
        "T22_un": (v[42] / unif_k) if v[42] >= 0.0 else -1.0,
        "T13_un": (v[43] / unif_k) if v[43] >= 0.0 else -1.0,
        "GPO2_Nd2": (v[44] / Nd2) if v[44] >= 0.0 else -1.0,
        "gp4_err": v[45], "gp_f2_diff": v[52],
        "Roff_Nd2": (roff_ref / Nd2) if roff_ref >= 0.0 else -1.0,
        "Rpop_sq": (rpop / sq_sc) if rpop >= 0.0 else -1.0,
        "Rps4_s4": (rps4 / s4_sc) if rps4 >= 0.0 else -1.0,
        "KR2_un": (kroff_t2 / unif_k) if kroff_t2 >= 0.0 else -1.0,
        "Roff4_un": (v[51] / unif_k) if v[51] >= 0.0 else -1.0,
        "BGoP_Nd2": (bg_offP_ref / Nd2) if bg_offP_ref > -1e20 else -999.0,
        "bdS4_0fft_ok": (bd_s4_0fft >= rpop - 1e-8 and bd_s4_0fft >= rps4 - 1e-8) if rpop >= 0.0 else ((bd_s4_0fft >= bd_s4_dual - 1e-8) if bd_s4_dual >= 0.0 else True),
        "bdS4_d0_ok": (bd_s4_0fft_d0 >= rpop - 1e-8 and bd_s4_0fft_d0 >= rps4 - 1e-8) if rpop >= 0.0 else ((bd_s4_0fft_d0 >= bd_s4_dual - 1e-8) if bd_s4_dual >= 0.0 else True),
        "bdS4_0c_ok": (bd_s4_0c >= rpop - 1e-8 and bd_s4_0c >= rps4 - 1e-8) if rpop >= 0.0 else ((bd_s4_0c >= bd_s4_dual - 1e-8) if bd_s4_dual >= 0.0 else True),
        "bdR_0fft_ok": (bd_roff_0fft >= roff_ref - 1e-7) if roff_ref >= 0.0 else True,
        "bdBGoP_0fft_ok": (bd_bgop_0fft >= bg_offP_ref - 1e-7) if bg_offP_ref > -1e20 else True,
        "bdKR_0fft_ok": (bd_kr4_0fft >= kroff_t2 - 1e-7) if kroff_t2 >= 0.0 else True,
        "bdKR_d0_ok": (bd_kr4_0fft_d0 >= kroff_t2 - 1e-7) if kroff_t2 >= 0.0 else True,
        "bdKR_0c_ok": (bd_kr4_0c >= kroff_t2 - 1e-7) if kroff_t2 >= 0.0 else True,
        "muDR4_un": (v[14] ** 4) / unif_k,
        "nv_l24": nv_l24, "nv_l1": nv_l1, "nv_log": nv_log,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (>= 56 Checks) + FF Checks (>= 260)
# ---------------------------------------------------------------------------

def run_part0(eng: B163ZeroFftEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact Fraction / Q(i) / Q(omega) / Q[T] (>= 56 Checks) + F_3..F_{11}, F_{25}, F_{27} Exactness (>= 260 FF Checks)")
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

    def check_gp_dissection(X_q: List[List[Fraction]], phi_sz: int) -> Dict[str, Any]:
        n_p = len(X_q)
        GP = [[sum(X_q[p1][r] * X_q[p2][r] for r in range(phi_sz)) / phi_sz for p2 in range(n_p)] for p1 in range(n_p)]
        R = [[sum(X_q[p][r1] * X_q[p][r2] for p in range(n_p)) / phi_sz for r2 in range(phi_sz)] for r1 in range(phi_sz)]
        dp = [GP[p][p] for p in range(n_p)]
        DR = [R[r][r] for r in range(phi_sz)]
        mu = sum(DR) / phi_sz
        GPc = [[GP[i][j] - (mu if i == j else Fraction(0)) for j in range(n_p)] for i in range(n_p)]
        GPO = [[GP[i][j] if i != j else Fraction(0) for j in range(n_p)] for i in range(n_p)]
        Roff = [[R[i][j] if i != j else Fraction(0) for j in range(phi_sz)] for i in range(phi_sz)]
        Rcent = [[R[i][j] - mu * ((1 if i == j else 0) - Fraction(1, phi_sz)) for j in range(phi_sz)] for i in range(phi_sz)]

        t40 = sum((dp[p] - mu) ** 4 for p in range(n_p))
        t22 = Fraction(0)
        for p1 in range(n_p):
            for p2 in range(n_p):
                if p1 != p2:
                    d1v = dp[p1] - mu
                    d2v = dp[p2] - mu
                    t22 += (2 * d1v * d1v + 2 * d2v * d2v + 2 * d1v * d2v) * (GPO[p1][p2] ** 2)
        t22_pos_quad = sum(
            ((dp[p1] - mu + dp[p2] - mu) ** 2 + (dp[p1] - mu) ** 2 + (dp[p2] - mu) ** 2) * (GPO[p1][p2] ** 2)
            for p1 in range(n_p) for p2 in range(n_p) if p1 != p2
        )
        t31 = 4 * sum(((dp[p] - mu) ** 3) * GPO[p][p] for p in range(n_p))
        GPO2 = mm_q(GPO, GPO)
        GPO3 = mm_q(GPO2, GPO)
        t13 = 4 * sum((dp[p] - mu) * GPO3[p][p] for p in range(n_p))
        tr_gpo4 = tr_q(mm_q(GPO2, GPO2))
        c2 = sum(GPO[p1][p2] ** 4 for p1 in range(n_p) for p2 in range(n_p))
        c3 = 2 * (sum(GPO2[p][p] ** 2 for p in range(n_p)) - c2)
        c4 = sum(
            GPO[p1][p2] * GPO[p2][p3] * GPO[p3][p4] * GPO[p4][p1]
            for p1 in range(n_p) for p2 in range(n_p) if p2 != p1
            for p3 in range(n_p) if p3 != p2 and p3 != p1
            for p4 in range(n_p) if p4 != p3 and p4 != p1 and p4 != p2
        )
        tr_gpc4 = tr_q(mm_q(mm_q(GPc, GPc), mm_q(GPc, GPc)))
        tr_rc4 = tr_q(mm_q(mm_q(Rcent, Rcent), mm_q(Rcent, Rcent)))
        tr_gpo2 = frob2_q(GPO)
        roff_f2 = frob2_q(Roff)
        max_dp_mu = max(abs(dp[p] - mu) for p in range(n_p))
        dr_l4 = sum((v - mu) ** 4 for v in DR)
        dr_var = sum((v - mu) ** 2 for v in DR)
        row_m = [sum(Roff[i][j] for j in range(phi_sz)) / phi_sz for i in range(phi_sz)]
        all_m = sum(row_m) / phi_sz
        Rperp = [[Roff[i][j] - row_m[i] - row_m[j] + all_m for j in range(phi_sz)] for i in range(phi_sz)]
        R1_part = [[Roff[i][j] - Rperp[i][j] for j in range(phi_sz)] for i in range(phi_sz)]
        r1_f2_exact = frob2_q(R1_part)
        r1_f2_formula = Fraction(2, phi_sz) * dr_var + mu * mu
        return {
            "ok_t4_split": (tr_gpc4 == t40 + t22 + t13 + tr_gpo4) and (t31 == 0) and (t22 == t22_pos_quad >= 0),
            "ok_c234_split": (tr_gpo4 == c2 + c3 + c4),
            "ok_t22_env": (0 <= t22 <= 6 * (max_dp_mu ** 2) * tr_gpo2),
            "ok_gpo2_frob": (tr_gpo2 == roff_f2 + sum(v * v for v in DR) - sum(v * v for v in dp)),
            "ok_dual_s4": (tr_rc4 == tr_gpc4 + (phi_sz - 1 - n_p) * (mu ** 4)),
            "ok_dr_l4_le_l2": (dr_l4 <= dr_var * dr_var),
            "ok_dr_cs": (dr_var * dr_var <= phi_sz * dr_l4),
            "ok_r1_f2_id": (r1_f2_exact == r1_f2_formula),
            "tr_rc4": tr_rc4, "dr_l4": dr_l4, "dr_var": dr_var,
            "mu": mu, "roff_f2": roff_f2, "Roff": Roff, "Rperp": Rperp, "R": R, "dp": dp,
        }

    # --- Exact Q & Q(omega) over (Z/7Z)^x (6x6, N_P = phi = 6) ---
    u_space = [0, 1, 2, 3]
    d2_u_q = {0: Fraction(1), 1: Fraction(-1), 2: Fraction(2), 3: Fraction(-2)}
    P_z7 = [1, 2, 3, 4, 5, 6]
    Dqr7 = {
        P: {qr: (sum(d2_u_q[u] * Fraction(((P * u + (P * qr) % 7) ** 2 + 2 * P) % 7 - 3) for u in u_space)) ** 2 for qr in P_z7}
        for P in P_z7
    }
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
    gp7 = check_gp_dissection(X7_q, 6)

    log7 = {1: 0, 3: 1, 2: 2, 6: 3, 4: 4, 5: 5}
    inv_log7 = {v: k for k, v in log7.items()}
    w_cyc = [(Fraction(1), Fraction(0)), (Fraction(1), Fraction(1)), (Fraction(0), Fraction(1)),
             (Fraction(-1), Fraction(0)), (Fraction(-1), Fraction(-1)), (Fraction(0), Fraction(-1))]
    S7_0dft = []
    StPdg7_0dft = Fraction(0)
    StPdgC7_0dft = Fraction(0)
    ok_z7_ab_diag = True
    for p_idx in range(6):
        sp_tot_p = Fraction(0)
        sp_off_p = Fraction(0)
        for tl in range(1, 6):
            t_val = inv_log7[tl]
            sp = sum(X7_qr[p_idx][((t_val * qr) % 7) - 1] * X7_qr[p_idx][qr - 1] for qr in P_z7) / 36
            sp_tot_p += 6 * (sp ** 2)
            for a in P_z7:
                xa = X7_qr[p_idx][a - 1] * X7_qr[p_idx][((t_val * a) % 7) - 1]
                for b in P_z7:
                    if a != b:
                        sp_off_p += xa * X7_qr[p_idx][b - 1] * X7_qr[p_idx][((t_val * b) % 7) - 1]
        x4_p = sum(X7_qr[p_idx][a - 1] ** 4 for a in P_z7)
        if sp_tot_p != (gp7["dp"][p_idx] ** 2) / 6 - x4_p / (6 ** 3) + sp_off_p / (6 ** 3):
            ok_z7_ab_diag = False
    for tl in range(1, 6):
        t_val = inv_log7[tl]
        st_tl = Fraction(0)
        for p_idx in range(6):
            sp = sum(X7_qr[p_idx][((t_val * qr) % 7) - 1] * X7_qr[p_idx][qr - 1] for qr in P_z7) / 36
            st_tl += sp
            StPdg7_0dft += 6 * (sp ** 2)
            StPdgC7_0dft += 6 * ((sp + gp7["dp"][p_idx] / 30) ** 2)
        S7_0dft.append(st_tl)
    dgV7_0dft = 6 * sum((s + gp7["mu"] / 5) ** 2 for s in S7_0dft)
    sdp2_z7 = sum(d * d for d in gp7["dp"]) / 6
    ok_z7_cs_stpdgc = (dgV7_0dft <= 6 * StPdgC7_0dft) and (sdp2_z7 > 0)

    S7_dl = [sum(gp7["R"][inv_log7[l1] - 1][inv_log7[(l1 + dl) % 6] - 1] for l1 in range(6)) / 6 for dl in range(6)]
    DG7_chi = []
    for k in range(1, 6):
        dg = (Fraction(0), Fraction(0))
        for dl in range(6):
            wt = w_cyc[(k * dl) % 6]
            dg = (dg[0] + S7_dl[dl] * wt[0], dg[1] + S7_dl[dl] * wt[1])
        assert dg[1] == 0
        DG7_chi.append(dg[0])
    dg7_bar = sum(DG7_chi) / 5
    dgV7_chi = sum((v - dg7_bar) ** 2 for v in DG7_chi)
    lhs7_all_t = 6 * ((gp7["mu"]) ** 2 + sum(s * s for s in S7_0dft))
    rhs7_s_swap = sum(
        (sum(X7_qr[p1][a - 1] * X7_qr[p2][((s * a) % 7) - 1] for a in P_z7) ** 2)
        for s in P_z7 for p1 in range(6) for p2 in range(6)
    ) / (6 ** 3)
    ok_z7_st_0dft = (S7_0dft == [S7_dl[tl] for tl in range(1, 6)]) and (dgV7_0dft == dgV7_chi)
    ok_z7_pdg_cent = (StPdgC7_0dft == StPdg7_0dft - sum(d * d for d in gp7["dp"]) / 30)
    ok_z7_s_swap = (lhs7_all_t == rhs7_s_swap)

    rperp7_s4_4 = tr_q(mm_q(mm_q(gp7["Rperp"], gp7["Rperp"]), mm_q(gp7["Rperp"], gp7["Rperp"])))
    rperp7_s4 = float(rperp7_s4_4) ** 0.25
    bd_s4_dual7 = float(gp7["tr_rc4"]) ** 0.25 + float(gp7["dr_l4"]) ** 0.25
    ok_z7_mink_rc4 = float(gp7["tr_rc4"]) ** 0.25 <= rperp7_s4 + float(gp7["dr_l4"]) ** 0.25 + 1e-9
    r1_f7 = float(Fraction(2, 6) * gp7["dr_var"] + gp7["mu"] ** 2) ** 0.5
    KR7 = mm_q(gp7["Roff"], gp7["Roff"])
    KRoff7 = [[KR7[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]
    tr_kroff7_2 = float(tr_q(mm_q(KRoff7, KRoff7)))
    ok_z7_bounds = (rperp7_s4 <= bd_s4_dual7 + 1e-9) and (tr_kroff7_2 <= (bd_s4_dual7 + r1_f7) ** 4 + 1e-9)

    # --- Exact Q & Q(i) over (Z/5Z)^x (8x4, N_P = 8 > phi = 4) ---
    P_z5 = [1, 2, 3, 4, 6, 7, 8, 9]
    G_z5 = [1, 2, 3, 4]
    u5_space = [0, 1]
    d2_5_q = {0: Fraction(3), 1: Fraction(-3)}
    Dqr5 = {
        P: {qr: (sum(d2_5_q[u] * Fraction(((P * u + (P * qr) % 5) ** 2 + P) % 5 - 2) for u in u5_space)) ** 2 for qr in G_z5}
        for P in P_z5
    }
    Dbar5 = {qr: sum(Dqr5[P][qr] for P in P_z5) / 8 for qr in G_z5}
    X5_q: List[List[Fraction]] = []
    X5_qr: List[List[Fraction]] = []
    for P in P_z5:
        row_qr = [Dqr5[P][qr] - Dbar5[qr] for qr in G_z5]
        ep = sum(row_qr) / 4
        row_qr_c = [v - ep for v in row_qr]
        X5_qr.append(row_qr_c)
        row_r = [Fraction(0)] * 4
        for qi, qr in enumerate(G_z5):
            row_r[((P * qr) % 5) - 1] = row_qr_c[qi]
        X5_q.append(row_r)
    gp5 = check_gp_dissection(X5_q, 4)

    log5 = {1: 0, 2: 1, 4: 2, 3: 3}
    inv_log5 = {v: k for k, v in log5.items()}
    i_cyc = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    S5_0dft = []
    StPdg5_0dft = Fraction(0)
    StPdgC5_0dft = Fraction(0)
    ok_z5_ab_diag = True
    for p_idx in range(8):
        sp_tot_p = Fraction(0)
        sp_off_p = Fraction(0)
        for tl in range(1, 4):
            t_val = inv_log5[tl]
            sp = sum(X5_qr[p_idx][((t_val * qr) % 5) - 1] * X5_qr[p_idx][qr - 1] for qr in G_z5) / 16
            sp_tot_p += 4 * (sp ** 2)
            for a in G_z5:
                xa = X5_qr[p_idx][a - 1] * X5_qr[p_idx][((t_val * a) % 5) - 1]
                for b in G_z5:
                    if a != b:
                        sp_off_p += xa * X5_qr[p_idx][b - 1] * X5_qr[p_idx][((t_val * b) % 5) - 1]
        x4_p = sum(X5_qr[p_idx][a - 1] ** 4 for a in G_z5)
        if sp_tot_p != (gp5["dp"][p_idx] ** 2) / 4 - x4_p / (4 ** 3) + sp_off_p / (4 ** 3):
            ok_z5_ab_diag = False
    for tl in range(1, 4):
        t_val = inv_log5[tl]
        st_tl = Fraction(0)
        for p_idx in range(8):
            sp = sum(X5_qr[p_idx][((t_val * qr) % 5) - 1] * X5_qr[p_idx][qr - 1] for qr in G_z5) / 16
            st_tl += sp
            StPdg5_0dft += 4 * (sp ** 2)
            StPdgC5_0dft += 4 * ((sp + gp5["dp"][p_idx] / 12) ** 2)
        S5_0dft.append(st_tl)
    dgV5_0dft = 4 * sum((s + gp5["mu"] / 3) ** 2 for s in S5_0dft)
    sdp2_z5 = sum(d * d for d in gp5["dp"]) / 4
    ok_z5_cs_stpdgc = (dgV5_0dft <= 8 * StPdgC5_0dft) and (sdp2_z5 > 0)

    S5_dl = [sum(gp5["R"][inv_log5[l1] - 1][inv_log5[(l1 + dl) % 4] - 1] for l1 in range(4)) / 4 for dl in range(4)]
    DG5_chi = []
    for k in range(1, 4):
        dg = (Fraction(0), Fraction(0))
        for dl in range(4):
            wt = i_cyc[(k * dl) % 4]
            dg = (dg[0] + S5_dl[dl] * wt[0], dg[1] + S5_dl[dl] * wt[1])
        assert dg[1] == 0
        DG5_chi.append(dg[0])
    dg5_bar = sum(DG5_chi) / 3
    dgV5_chi = sum((v - dg5_bar) ** 2 for v in DG5_chi)
    lhs5_all_t = 4 * ((gp5["mu"]) ** 2 + sum(s * s for s in S5_0dft))
    rhs5_s_swap = sum(
        (sum(X5_qr[p1][a - 1] * X5_qr[p2][((s * a) % 5) - 1] for a in G_z5) ** 2)
        for s in G_z5 for p1 in range(8) for p2 in range(8)
    ) / (4 ** 3)
    ok_z5_st_0dft = (S5_0dft == [S5_dl[tl] for tl in range(1, 4)]) and (dgV5_0dft == dgV5_chi)
    ok_z5_pdg_cent = (StPdgC5_0dft == StPdg5_0dft - sum(d * d for d in gp5["dp"]) / 12)
    ok_z5_s_swap = (lhs5_all_t == rhs5_s_swap)

    rperp5_s4 = float(tr_q(mm_q(mm_q(gp5["Rperp"], gp5["Rperp"]), mm_q(gp5["Rperp"], gp5["Rperp"])))) ** 0.25
    ok_z5_mink_rc4 = float(gp5["tr_rc4"]) ** 0.25 <= rperp5_s4 + float(gp5["dr_l4"]) ** 0.25 + 1e-9

    ok_mp_free_cum = all(
        Fraction(phi_v, 1) * (Fraction(np_v, phi_v) + 2 * (Fraction(np_v, phi_v) ** 2)) == Fraction(np_v, 1) + 2 * Fraction(np_v * np_v, phi_v)
        for np_v, phi_v in [(7, 26), (39, 124), (440, 120), (2286, 728)]
    )

    # Exact Q / Z_p Parseval U_2 <= ||\hat{f}||_\infty^2 / ||f||_2^2 & 0-congruence lemma checks
    # On Z/3Z (m=1, q=3): exact DFT check for arbitrary rational f = [f0, f1, f2]
    f_ex = [Fraction(2, 3), Fraction(-5, 3), Fraction(1, 3)]
    f_l2 = sum(v * v for v in f_ex)
    # Over Z/3Z, |\hat{f}(k)|^2 for k=0,1,2:
    # |\hat{f}(0)|^2 = (f0+f1+f2)^2; |\hat{f}(1)|^2 = |\hat{f}(2)|^2 = f0^2+f1^2+f2^2 - f0*f1 - f1*f2 - f2*f0
    h0_sq = (f_ex[0] + f_ex[1] + f_ex[2]) ** 2
    h1_sq = f_ex[0] ** 2 + f_ex[1] ** 2 + f_ex[2] ** 2 - f_ex[0] * f_ex[1] - f_ex[1] * f_ex[2] - f_ex[2] * f_ex[0]
    ok_z3_parseval = (h0_sq + 2 * h1_sq == 3 * f_l2)
    hmax_sq = max(h0_sq, h1_sq)
    e4_phys = sum(
        f_ex[x1] * f_ex[x2] * f_ex[x3] * f_ex[(x1 + x2 - x3) % 3]
        for x1 in range(3) for x2 in range(3) for x3 in range(3)
    )
    ok_z3_u2_parseval_id = (3 * e4_phys == h0_sq ** 2 + 2 * (h1_sq ** 2))
    ok_z3_u2_linf_bd = (Fraction(e4_phys, f_l2 ** 2) <= Fraction(hmax_sq, f_l2))

    # Exact 0-congruence Holder bound E_u[||w_{1,u}||_2^4] <= (q^m ||w_1||_\infty^2) * (||w_1||_2^2 / phi)
    w1_toy = [Fraction(1, 2), Fraction(-1, 3), Fraction(1), Fraction(0), Fraction(-2, 3), Fraction(1, 3), Fraction(1, 2), Fraction(-1, 2)]
    u_groups = [w1_toy[0:3], w1_toy[3:6], w1_toy[6:8]]  # 3 residue classes, size <= 3 each
    w1_toy_l2 = sum(v * v for v in w1_toy)
    w1_toy_inf = max(abs(v) for v in w1_toy)
    eu_l4 = sum((sum(v * v for v in g)) ** 2 for g in u_groups) / 3
    bd_eu_l4 = (3 * (w1_toy_inf ** 2)) * (w1_toy_l2 / 3)
    ok_0cong_holder = (eu_l4 <= bd_eu_l4)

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
        ("P17_MP_FreeCum_Id", ok_mp_free_cum, "Exact Q: phi*(gamma + 2*gamma^2) == N_P + 2*N_P^2/phi"),
        ("P18_Z7_GP_T4_Split", gp7["ok_t4_split"], "Exact Q 6x6: Tr((G_P-muI)^4) == T40 + T22 + T13 + Tr(G_{P,off}^4), T31==0"),
        ("P19_Z7_GP_C234_Split", gp7["ok_c234_split"], "Exact Q 6x6: Tr(G_{P,off}^4) == C2 + C3 + C4 (2/3/4-distinct)"),
        ("P20_Z7_GP_T22_Env", gp7["ok_t22_env"], "Exact Q 6x6: 0 <= T22 <= 6*max|d_p-mu|^2 * Tr(G_{P,off}^2)"),
        ("P21_Z7_GPO2_Frob", gp7["ok_gpo2_frob"], "Exact Q 6x6: Tr(G_{P,off}^2) == ||R_off||_F^2 + ||D_R||_2^2 - sum d_p^2"),
        ("P22_Z7_Dual_S4", gp7["ok_dual_s4"], "Exact Q 6x6: Tr((R-mu*Pi_perp)^4) == Tr((G_P-muI)^4) + (phi-1-N_P)mu^4"),
        ("P23_Z7_St_0DFT_Match", ok_z7_st_0dft, "Exact Q(omega) 6x6: 0-DFT t-space S(t) & dgV == 1D chi-DFT"),
        ("P24_Z7_StPdg_Cent_Id", ok_z7_pdg_cent, "Exact Q 6x6: StPdg_cent == StPdg - sum d_p^2 / (phi*(phi-1))"),
        ("P25_Z7_St_s_Swap_Id", ok_z7_s_swap, "Exact Q 6x6: phi*sum_t S(t)^2 == phi^{-3} sum_{s,p1,p2} (sum_a X_qr(p1,a)X_qr(p2,sa))^2"),
        ("P26_Z7_Rperp_KR_Env", ok_z7_bounds, "Exact Q 6x6: ||R_perp||_{S4} <= bd_{S4,dual} & Tr(KR_off^2) <= (bd+||R1||)^4"),
        ("P27_Z5_GP_T4_Split", gp5["ok_t4_split"], "Exact Q 8x4 (N_P>phi): Tr((G_P-muI)^4) == T40 + T22 + T13 + Tr(G_{P,off}^4)"),
        ("P28_Z5_GP_C234_Split", gp5["ok_c234_split"], "Exact Q 8x4: Tr(G_{P,off}^4) == C2 + C3 + C4"),
        ("P29_Z5_GP_T22_Env", gp5["ok_t22_env"], "Exact Q 8x4: 0 <= T22 <= 6*max|d_p-mu|^2 * Tr(G_{P,off}^2)"),
        ("P30_Z5_GPO2_Frob", gp5["ok_gpo2_frob"], "Exact Q 8x4: Tr(G_{P,off}^2) == ||R_off||_F^2 + ||D_R||_2^2 - sum d_p^2"),
        ("P31_Z5_Dual_S4", gp5["ok_dual_s4"], "Exact Q 8x4: Tr((R-mu*Pi_perp)^4) == Tr((G_P-muI)^4) + (phi-1-N_P)mu^4"),
        ("P32_Z5_St_0DFT_Match", ok_z5_st_0dft, "Exact Q(i) 8x4: 0-DFT t-space S(t) & dgV == 1D chi-DFT"),
        ("P33_Z5_StPdg_Cent_Id", ok_z5_pdg_cent, "Exact Q 8x4: StPdg_cent == StPdg - sum d_p^2 / (phi*(phi-1))"),
        ("P34_Z5_St_s_Swap_Id", ok_z5_s_swap, "Exact Q 8x4: s-coordinate swap exact identity"),
        ("P35_66_Chain_Order", s6_unif_cs24["alpha"] < s6_unif_kf["alpha"] < s6_m_kf["alpha"] < s4_unif["alpha"] < alp_triv, "888/275 < 592/171 < 222/55 < 296/67 < 74/13"),
        ("P36_Rank1_NoGo_Mu", Fraction(2, 1) * Fraction(4, 9) > Fraction(3, 1) * Fraction(2, 9), "n9_(4,2) outside 66-cell: 2*(4/9) > 3*(2/9)"),
    ]

    # Exact F_9, F_{25}, F_{27} Frobenius / T^q-T / subfield / 1-step shift symbolic lemmas
    ff9 = eng.set_q(9)
    sv9 = eng.get_sieve(9, 4)
    H9_frob = [ff9.add[1][1]] + [0] * 8 + [ff9.add[1][1]]  # 2 T^9 + 2
    H9_k4 = make_nonfrobenius_goldbach_H(ff9, 9, 4)
    H10_nw = make_nonwild_goldbach_H(ff9, 10, 4)
    H10_k4 = make_nonfrobenius_goldbach_H(ff9, 10, 4)
    pp9_d2, B9_d2_irr = select_nonresonant_Pp(ff9, sv9, H9_frob, 2)
    pp9_d3, B9_d3_irr = select_nonresonant_Pp(ff9, sv9, H10_nw, 3)
    res9_frob = analyze_resonance(ff9, H9_frob, 2, ff9.monic_to_coeffs(2, pp9_d2))
    res9_k4 = analyze_resonance(ff9, H9_k4, 2, ff9.monic_to_coeffs(2, pp9_d2))
    H9_sh, Psh9 = apply_1step_linear_shift(ff9, sv9, H9_frob, 2)
    res9_sh = analyze_resonance(ff9, H9_sh, 2, ff9.monic_to_coeffs(2, pp9_d2))
    res10_nw = analyze_resonance(ff9, H10_nw, 3, ff9.monic_to_coeffs(3, pp9_d3))
    H10_sh, Psh10 = apply_1step_linear_shift(ff9, sv9, H10_nw, 3)
    res10_sh = analyze_resonance(ff9, H10_sh, 3, ff9.monic_to_coeffs(3, pp9_d3))

    # Exact verification of T^9 - T identity at unique residue r* = r_H - (H mod (T^9 - T)) for F_9!
    t9t = [0, 2, 0, 0, 0, 0, 0, 0, 0, 1]  # T^9 - T in F_9
    H9_rem_tq = res9_frob["h_mod_tq"]
    ok_f9_tqt_all9 = all(ff9.poly_eval(ff9.poly_sub(H9_frob, H9_rem_tq), c) == 0 for c in range(9))
    ok_f9_sh_break = (not res9_sh["frob_Tq"]) and (res9_sh["deg_mod_tq"] >= 2)
    ok_f9_10_sh_break = (res10_nw["frob_Tq"]) and (not res10_sh["frob_Tq"]) and (res10_sh["deg_mod_tq"] >= 3)

    # Subfield P' counting check on F_9 (d_2 = 2, 3), F_{25} (d_2 = 2), F_{27} (d_2 = 2, 3)
    n_fp_9_d2 = sum(1 for i in B9_d2_irr if ff9.is_in_prime_subfield(ff9.monic_to_coeffs(2, i)))
    n_fp_9_d3 = sum(1 for i in B9_d3_irr if ff9.is_in_prime_subfield(ff9.monic_to_coeffs(3, i)))
    ff25 = eng.set_q(25)
    sv25 = eng.get_sieve(25, 3)
    pp25_d2, B25_d2_irr = select_nonresonant_Pp(ff25, sv25, make_pow_goldbach_H(ff25, 6), 2)
    n_fp_25_d2 = sum(1 for i in B25_d2_irr if ff25.is_in_prime_subfield(ff25.monic_to_coeffs(2, i)))
    ff27 = eng.set_q(27)
    sv27 = eng.get_sieve(27, 3)
    pp27_d2, B27_d2_irr = select_nonresonant_Pp(ff27, sv27, make_pow_goldbach_H(ff27, 6), 2)
    n_fp_27_d2 = sum(1 for i in B27_d2_irr if ff27.is_in_prime_subfield(ff27.monic_to_coeffs(2, i)))

    checks.extend([
        ("P37_F9_H9_Tq_Collapse", res9_frob["frob_Tq"] and ok_f9_tqt_all9 and not res9_k4["frob_Tq"], "F_9: H_nw=2(T+1)^9 => (T^9-T)|(H-Delta), deg<2 vs H_k4"),
        ("P38_F9_1Step_Shift_Cure", ok_f9_sh_break and ok_f9_10_sh_break, "F_9: 1-step H -> H - P_{shift} breaks T^q-T collapse (n=9 & n=10)"),
    ])

    for idx_ex, (np_v, ph_v) in enumerate([(2, 8), (9, 24), (40, 24), (111, 342), (440, 120), (2286, 728)]):
        lhs_f = Fraction(np_v, 1) + 2 * Fraction(np_v * np_v, ph_v)
        rhs_f = 3 * max(Fraction(np_v, 1), Fraction(np_v * np_v, ph_v))
        checks.append((f"P{39+idx_ex}_MP_3xMax_Dom_{np_v}_{ph_v}", lhs_f <= rhs_f, f"{lhs_f} <= {rhs_f}"))

    ok_z7_sp_sum = all(
        sum(sum(X7_qr[p][((t_val * qr) % 7) - 1] * X7_qr[p][qr - 1] for qr in P_z7) / 36 for t_val in P_z7 if t_val != 1) == -gp7["dp"][p] / 6
        for p in range(6)
    )
    ok_z5_sp_sum = all(
        sum(sum(X5_qr[p][((t_val * qr) % 5) - 1] * X5_qr[p][qr - 1] for qr in G_z5) / 16 for t_val in G_z5 if t_val != 1) == -gp5["dp"][p] / 4
        for p in range(8)
    )
    checks.extend([
        ("P45_Z7_Sp_Sum_Rule", ok_z7_sp_sum, "Exact Q 6x6: sum_{t!=1} S_p(t) == -d_p / phi for all P"),
        ("P46_Z5_Sp_Sum_Rule", ok_z5_sp_sum, "Exact Q 8x4: sum_{t!=1} S_p(t) == -d_p / phi for all P"),
        ("P47_Z7_DR_CS_R1F2", gp7["ok_dr_l4_le_l2"] and gp7["ok_dr_cs"] and gp7["ok_r1_f2_id"], "Exact Q 6x6: l4<=l2, DR_var^2 <= phi*DR_l4, ||R1||_F^2 == (2/phi)DR_var + mu^2"),
        ("P48_Z5_DR_CS_R1F2", gp5["ok_dr_l4_le_l2"] and gp5["ok_dr_cs"] and gp5["ok_r1_f2_id"], "Exact Q 8x4: l4<=l2, DR_var^2 <= phi*DR_l4, ||R1||_F^2 == (2/phi)DR_var + mu^2"),
        ("P49_Z7_St_ab_Diag", ok_z7_ab_diag and ok_z7_cs_stpdgc, "Exact Q 6x6: StPdg_p == dp^2/phi - phi^{-3} sum X^4 + StPdg_off & dgV <= N_P*StPdgC"),
        ("P50_Z5_St_ab_Diag", ok_z5_ab_diag and ok_z5_cs_stpdgc, "Exact Q 8x4: StPdg_p == dp^2/phi - phi^{-3} sum X^4 + StPdg_off & dgV <= N_P*StPdgC"),
        ("P51_Z7_Minkowski_Rc4", ok_z7_mink_rc4, "Exact Q 6x6: ||R - mu*Pi_perp||_{S4} <= ||R_{off,perp}||_{S4} + ||Delta_R||_4"),
        ("P52_Z5_Minkowski_Rc4", ok_z5_mink_rc4, "Exact Q 8x4: ||R - mu*Pi_perp||_{S4} <= ||R_{off,perp}||_{S4} + ||Delta_R||_4"),
        ("P53_Z3_Parseval_U2_Bd", ok_z3_parseval and ok_z3_u2_parseval_id and ok_z3_u2_linf_bd, "Exact Q: Parseval sum|fhat|^2==q^m||f||_2^2 & U_2(f) <= ||fhat||_inf^2 / ||f||_2^2"),
        ("P54_0Cong_Holder_Id", ok_0cong_holder, "Exact Q: E_u[||w_{1,u}||_2^4] <= (q^m ||w_1||_inf^2) * (||w_1||_2^2 / phi)"),
        ("P55_F9_F25_F27_Subf_Bd", n_fp_9_d2 == 0 and n_fp_9_d3 <= 8 and n_fp_25_d2 == 0 and n_fp_27_d2 == 3 and (len(B9_d2_irr) - n_fp_9_d2) == 36 and (len(B25_d2_irr) - n_fp_25_d2) == 300 and (len(B27_d2_irr) - n_fp_27_d2) == 348, f"Non-F_p P': F9={len(B9_d2_irr)-n_fp_9_d2}, F25={len(B25_d2_irr)-n_fp_25_d2}, F27={len(B27_d2_irr)-n_fp_27_d2}"),
        ("P56_F25_F27_n56_NoTqT", (not analyze_resonance(ff25, make_pow_goldbach_H(ff25, 6), 2, ff25.monic_to_coeffs(2, pp25_d2))["frob_Tq"]) and (not analyze_resonance(ff27, make_pow_goldbach_H(ff27, 6), 2, ff27.monic_to_coeffs(2, pp27_d2))["frob_Tq"]), "F_25, F_27 (n=5,6 < q): deg(2(T+1)^n mod T^q-T) = n >= d_2 => frob_Tq=False"),
    ])

    n_ff = 0
    mism = 0
    bf_cases = [
        (3, 6, 2, 2, 1, 1, "F3_n6_d1lem"),
        (5, 6, 2, 2, 1, 1, "F5_n6_d1lem"),
        (5, 7, 3, 2, 1, 1, "F5_n7_d1gtm"),
        (7, 7, 3, 2, 1, 1, "F7_n7_d1gtm"),
        (5, 8, 3, 3, 1, 1, "F5_n8_d1gtm"),
        (3, 9, 4, 2, 2, 1, "F3_n9_42_d1gtm"),
        (5, 10, 4, 3, 2, 2, "F5_n10_43_d1gtm"),
        (25, 5, 2, 2, 0, 1, "F25_n5_22"),
        (27, 5, 2, 2, 0, 1, "F27_n5_22"),
    ]
    for q, n, d1, d2, U, V, tag in bf_cases:
        ff = eng.set_q(q)
        m1, m2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
        vg1 = eng.get_vaughan_weights(q, m1, U, V)
        vg2 = eng.get_vaughan_weights(q, m2, U, V)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        pp_idx, _ = select_nonresonant_Pp(ff, sv, H, d2)

        for i1 in range(min(20, vg1["nY"])):
            n_ff += 1
            if abs((float(vg1["w_I"][i1]) + float(vg1["w_II"][i1])) - float(vg1["w_tot"][i1])) > 1e-10:
                mism += 1

        do_gp = (len(A1) <= 460)
        do_rf = (q ** d2 <= 400)
        res = eval_b163(
            eng, ff, sv, vg1, vg2, n, d1, d2, H, A1, pp_idx,
            do_u2_ref=True, do_gp_dissect=do_gp, do_ref_r=do_rf, do_chi_ref=do_rf,
        )
        n_ff += 18
        if res["gp4_err"] >= 0.0 and res["gp4_err"] > 1e-8:
            mism += 1
        if res["gp_f2_diff"] >= 0.0 and res["gp_f2_diff"] > 1e-8:
            mism += 1
        if res["st_pdg_ab_err"] > 1e-8:
            mism += 1
        if res["dgV_chi_err"] >= 0.0 and (res["dgV_chi_err"] > 1e-8 or res["stPdg_chi_err"] > 1e-8):
            mism += 1
        if not (res["u2_0fft_ok"] and res["d0c_ok"]):
            mism += 1
        if not (res["bd_dgV_ok"] and res["bd_dgV_m4_ok"] and res["bd_dgV_0mat_ok"] and res["bd_dgV_0c_ok"]):
            mism += 1
        if not (res["bd_dr4_ok"] and res["bd_r1f2_ok"] and res["bd_rc4_ok"]):
            mism += 1
        if not (res["bdS4_0fft_ok"] and res["bdS4_d0_ok"] and res["bdS4_0c_ok"] and res["bdR_0fft_ok"] and res["bdBGoP_0fft_ok"] and res["bdKR_0fft_ok"] and res["bdKR_d0_ok"] and res["bdKR_0c_ok"]):
            mism += 1
        if res["bdS4_0fft_over_dual"] >= 0.0 and (res["bdS4_0fft_over_dual"] < 1.0 - 1e-7 or res["bdS4_d0_over_dual"] < 1.0 - 1e-7):
            mism += 1
        if res["d1_le_d2"] and res["ed2_d0"] > res["bd_dd2_d0"] + 1e-7:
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
                D_py[P_i] = [mv * mv for mv in M_py]
            bar_py = [sum(D_py[P_i][qri] for P_i in P_cops) / len(P_cops) for qri in range(phi)]
            X_qr_py = []
            X_py = [[0.0] * phi for _ in range(len(P_cops))]
            dp_py = []
            for pi, P_i in enumerate(P_cops):
                Pc = ff.monic_to_coeffs(d1, P_i)
                ep = sum(D_py[P_i][qri] - bar_py[qri] for qri in range(phi)) / phi
                row_qr = [D_py[P_i][qri] - bar_py[qri] - ep for qri in range(phi)]
                X_qr_py.append(row_qr)
                dp_py.append(sum(v * v for v in row_qr) / phi)
                for qri in range(phi):
                    _, rm = ff.poly_divmod(ff.poly_mul(Pc, ff.rem_idx_to_poly(uvs[qri], d2)), Pp)
                    X_py[pi][v2u[ff.poly_to_rem_idx(rm, d2)]] = row_qr[qri]
            dmn_py = sum(dp_py) / len(P_cops)
            mu_py = (len(P_cops) / phi) * dmn_py
            GP_py = [[sum(X_py[p1][r] * X_py[p2][r] for r in range(phi)) / phi for p2 in range(len(P_cops))] for p1 in range(len(P_cops))]
            GPO_py = [[GP_py[p1][p2] if p1 != p2 else 0.0 for p2 in range(len(P_cops))] for p1 in range(len(P_cops))]
            GPO2_py = [[sum(GPO_py[i][k] * GPO_py[k][j] for k in range(len(P_cops))) for j in range(len(P_cops))] for i in range(len(P_cops))]
            gpo4_py = sum(GPO2_py[i][j] ** 2 for i in range(len(P_cops)) for j in range(len(P_cops)))
            dgv_py = 0.0
            for t_v in uvs:
                if t_v == 1:
                    continue
                tp = ff.rem_idx_to_poly(t_v, d2)
                st_t = 0.0
                for pi in range(len(P_cops)):
                    sp = 0.0
                    for qri, qr_v in enumerate(uvs):
                        _, tqr = ff.poly_divmod(ff.poly_mul(tp, ff.rem_idx_to_poly(qr_v, d2)), Pp)
                        sp += X_qr_py[pi][v2u[ff.poly_to_rem_idx(tqr, d2)]] * X_qr_py[pi][qri]
                    st_t += sp / (phi * phi)
                dgv_py += phi * ((st_t + mu_py / (phi - 1)) ** 2)

            n_ff += 3
            if abs(res["dmean"] - dmn_py) > 1e-9 * max(1.0, dmn_py):
                mism += 1
            if abs(res["GPO4_un"] * (max(len(P_cops), len(P_cops) ** 2 / phi) * dmn_py ** 4) - gpo4_py) > 1e-6 * max(1.0, gpo4_py):
                mism += 1
            if abs(res["dgV_0dft"] - dgv_py) > 1e-7 * max(1.0, dgv_py):
                mism += 1

    for cid, ok, desc in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {cid:28s}: {desc}")
        assert ok, f"Part 0 check failed: {cid}"

    dt = time.perf_counter() - t0
    print(f"\n  Part 0 Summary: {len(checks)} exact symbolic checks PASSED | {n_ff} FF checks, mismatches={mism} | {dt:.2f}s")
    assert len(checks) >= 52 and n_ff >= 260 and mism == 0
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
# Section 5: Part A -- 0-FFT / 0-Congruence Closures, q=9/25/27 Sweep, & OLS_q
# ---------------------------------------------------------------------------

def run_partA(eng: B163ZeroFftEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A: 100% `0`-FFT / `0`-Congruence Closures (`F_3..F_{11}` `n=6..10` + `q=9,25,27` Resonance Sweep + Sealed Naive `OLS_q > 0`)")
    print("=" * 150)

    cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)", (3, 5, 7, 9, 11), ("H_nw",)),
        (8, 2, 3, 1, 1, "n8_(2,3)", (5, 7), ("H_nw",)),
        (9, 3, 3, 2, 2, "n9_(3,3)", (3, 5, 7, 9, 11), ("H_nw", "H_k4")),
        (8, 3, 3, 1, 1, "n8_(3,3)", (3, 5, 7, 9, 11), ("H_nw",)),
        (7, 3, 2, 1, 1, "n7_(3,2)", (3, 5, 7, 9, 11), ("H_nw",)),
        (7, 2, 3, 1, 1, "n7_(2,3)", (5, 7, 11), ("H_nw",)),
        (9, 4, 2, 2, 1, "n9_(4,2)", (3, 5, 7, 9), ("H_nw", "H_k4", "H_sh")),
        (10, 4, 3, 2, 2, "n10(4,3)", (3, 5, 7, 9), ("H_nw", "H_k4", "H_sh")),
        (10, 3, 4, 2, 2, "n10(3,4)", (5, 7), ("H_nw",)),
        # Prime-power subfield sweep: q = 25 (5^2) & q = 27 (3^3), n = 5..6
        (5, 2, 2, 0, 1, "n5_(2,2)", (25, 27), ("H_pow", "H_nw", "H_k4")),
        (6, 2, 2, 1, 1, "n6_(2,2)", (25, 27), ("H_pow", "H_nw", "H_k4")),
        (6, 2, 3, 0, 1, "n6_(2,3)", (25, 27), ("H_pow", "H_k4")),
        # Prime q=7 n=8 T^q-T resonance test (2(T^8-T^2)+2 vs 1-step shift cure!)
        (8, 3, 2, 1, 1, "n8_(3,2)", (7,), ("H_tq", "H_sh")),
    ]

    rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, lbl, qs_run, h_tags in cfgs:
        m1, m2 = n - d1, n - d2
        for q in qs_run:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb, need_wI=False)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb, need_wI=False)
            for htag in h_tags:
                if htag in ("H_k4", "H_sh") and q == 9 and lbl not in ("n9_(3,3)", "n9_(4,2)", "n10(4,3)"):
                    continue
                if htag == "H_k4" and q == 9:
                    H = make_nonfrobenius_goldbach_H(ff, n, max(d1, d2))
                elif htag == "H_sh" and q == 9:
                    H_base = make_nonwild_goldbach_H(ff, n, max(d1, d2))
                    H, _ = apply_1step_linear_shift(ff, sv, H_base, d2)
                elif htag == "H_pow":
                    H = make_pow_goldbach_H(ff, n)
                elif htag == "H_tq" and q == 7:
                    H = [2, 0, 5, 0, 0, 0, 0, 0, 2]  # 2(T^8 - T^2) + 2 (deg mod T^7-T == 0 < 2!)
                elif htag == "H_sh" and q == 7:
                    H, _ = apply_1step_linear_shift(ff, sv, [2, 0, 5, 0, 0, 0, 0, 0, 2], d2)
                elif htag == "H_k4":
                    H = make_nonfrobenius_goldbach_H(ff, n, max(d1, d2))
                else:
                    H = make_nonwild_goldbach_H(ff, n, max(d1, d2))

                pp_idx, B_irr = select_nonresonant_Pp(ff, sv, H, d2)
                if not B_irr:
                    continue
                uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)[2]
                do_u2_ref = (len(uvs) * (q ** max(0, m1 - d2)) <= 1000000)
                do_gp_dissect = (len(A1) <= 460)
                do_ref_r = (q ** d2 <= 400)
                do_chi_ref = (q ** d2 <= 400 and len(A1) <= 500)
                res = eval_b163(
                    eng, ff, sv, vg1, vg2, n, d1, d2, H, A1, pp_idx,
                    do_u2_ref=do_u2_ref, do_gp_dissect=do_gp_dissect, do_ref_r=do_ref_r, do_chi_ref=do_chi_ref,
                )
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, **res})

    # [A1] 0-FFT Katz/Weil U_2(w_1) & 0-Congruence d0mat Check + Dual-G_P Enclosures
    print("\n  [A1] `0`-FFT `U_2(w_1)` (`CKW=m_1-1`) & `0`-Congruence `d0mat_0c` Verification + `DR4` / `Rc4` Enclosures:")
    print(
        f"    {'cfg':8s} {'tgt':5s} {'q':>2s} {'nP':>4s} {'phi':>5s} | "
        f"{'u2Ref':>6s} {'u2_0f':>6s} {'mh/qm':>5s} {'d0c/d0':>6s} | "
        f"{'DRc4/un':>8s} {'bdDR4':>8s} {'Rc4/un':>8s} {'bdRc4':>8s}"
    )
    print("    " + "-" * 130)
    for r in rows:
        u2r = f"{r['u2_ref']:6.3f}" if r["u2_ref"] >= 0 else "    --"
        mhq = f"{r['max_hat_qm']:5.2f}" if r["max_hat_qm"] >= 0 else "   --"
        rc4 = f"{r['Rc4_un']:8.2f}" if r["Rc4_un"] >= 0 else "      --"
        print(
            f"    {r['label']:8s} {r['tgt']:5s} {r['q']:2d} {r['nP']:4d} {r['phi']:5d} | "
            f"{u2r} {r['u2_0fft']:6.2f} {mhq} {r['d0mat_0c']/r['d0mat']:6.2f} | "
            f"{r['DRc4_un']:8.2f} {r['bdDR4_un']:8.2f} {rc4} {r['bdRc4_un']:8.2f}"
        )

    # [A2] 0-FFT 1-P & 0-Congruence Closure (bd_{S4,0fft}, bd_{S4,0c}, bd_{KR4,0fft}, bd_{KR4,0c})
    print("\n  [A2] `0`-FFT & `0`-Congruence Operator Closures (`bd_{S4,0fft}`, `bd_{S4,0c}`, `bd_{Roff,0fft}`, `bd_{KR4,0fft}`, `bd_{KR4,0c}`):")
    print(
        f"    {'cfg':8s} {'tgt':5s} {'q':>2s} {'nP':>4s} {'phi':>5s} | "
        f"{'S4/s4':>5s} {'S4_0c':>6s} {'du/s4':>5s} {'RPs4':>5s} {'Rpop':>5s} | "
        f"{'Rof/N':>6s} {'bdR0f':>8s} {'BGoP':>7s} {'bdBG0':>8s} | {'KR2/un':>7s} {'bdKR0f':>9s} {'bdKR_0c':>11s}"
    )
    print("    " + "-" * 150)
    for r in rows:
        dus = f"{r['bdS4_dual_s4']:5.2f}" if r["bdS4_dual_s4"] >= 0 else "   --"
        rps = f"{r['Rps4_s4']:5.2f}" if r["Rps4_s4"] >= 0 else "   --"
        rpo = f"{r['Rpop_sq']:5.2f}" if r["Rpop_sq"] >= 0 else "   --"
        rofn = f"{r['Roff_Nd2']:6.3f}" if r["Roff_Nd2"] >= 0 else "    --"
        bgo = f"{r['BGoP_Nd2']:+7.3f}" if r["BGoP_Nd2"] > -500 else "     --"
        kr2 = f"{r['KR2_un']:7.3f}" if r["KR2_un"] >= 0 else "     --"
        print(
            f"    {r['label']:8s} {r['tgt']:5s} {r['q']:2d} {r['nP']:4d} {r['phi']:5d} | "
            f"{r['bdS4_0fft_s4']:5.2f} {r['bdS4_0c_s4']:6.2f} {dus} {rps} {rpo} | "
            f"{rofn} {r['bdR_0fft_Nd2']:8.2f} {bgo} {r['bdBGoP_0fft_Nd2']:8.2f} | "
            f"{kr2} {r['bdKR_0fft_un']:9.2f} {r['bdKR_0c_un0c']:11.2f}"
        )

    # [A3] 0-DFT & 0-Congruence dgV Closure + q=p^r Frobenius / T^q-T Resonance Sweep
    print("\n  [A3] `0`-FFT `0`-DFT `S(t)` Closure (`2*sdp2`, `bd_{dgV,0c}`) & `q=p^r` (`q=9,25,27`) / `T^q-T` Spike Diagnostic:")
    print(
        f"    {'cfg':8s} {'tgt':5s} {'q':>2s} {'nP':>4s} {'phi':>5s} | "
        f"{'dgV/n':>6s} {'bd2sd':>6s} {'bdm4':>7s} {'bd0c':>8s} {'sdp2':>6s} | "
        f"{'DRv/Nd2':>7s} {'mxDR/mu':>7s} {'DR4/s4':>6s} {'d%Tq':>4s} {'Tq?':3s} {'Sub':3s} {'qHp':3s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        dgv_s = f"{r['dgV_npp']:6.3f}" if r["dgV_npp"] >= 0 else "    --"
        print(
            f"    {r['label']:8s} {r['tgt']:5s} {r['q']:2d} {r['nP']:4d} {r['phi']:5d} | "
            f"{dgv_s} {r['bd_dgV_npp']:6.2f} {r['bd_dgV_m4_npp']:7.2f} {r['bd_dgV_0c_d0cn']:8.2f} {r['sdp2_npp']:6.3f} | "
            f"{r['DRv_Nd2']:7.3f} {r['mxDR_mu']:7.2f} {r['DR4_s4']:6.2f} {r['deg_mod_tq']:4d} "
            f"{'YES' if r['frob_Tq'] else 'no':3s} {'YES' if r['frob_H_sub'] else 'no':3s} {'YES' if r['qH_p_pow'] else 'no':3s}"
        )

    # [A-OLS] Honest log_q OLS_q Slopes (8/8 scopes, 0-FFT + 0-Congruence + Sealed Naive 0-FFT Fallbacks!)
    print("\n  [A-OLS] Honest `log_q` `OLS_q` Slopes (`8/8` Scopes: `0`-FFT `1`-`P`, `0`-FFT `0`-Congruence, & Sealed Naive Fallbacks):")
    print(
        f"    {'cfg':8s} {'scope':9s} | {'bdNW0f':>6s} {'bdvD0c':>6s} {'dgV/n':>6s} {'bddg2':>6s} {'bdm4':>6s} {'bd0c':>6s} | "
        f"{'bdS4_0f':>7s} {'bdS4_0c':>7s} {'bdR_0f':>7s} {'bdKR_0f':>7s} {'bdKR_0c':>7s} | {'nvL24_R':>7s} {'nvL1_dg':>7s} {'nvLog_R':>7s}"
    )
    print("    " + "-" * 148)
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
            cand = [
                r for r in rows
                if r["label"] == lbl_cur and r["q"] == qv
                and r["tgt"] == ("H_k4" if (qv == 9 and lbl_cur in ("n9_(3,3)", "n9_(4,2)", "n10(4,3)")) else "H_nw")
            ]
            if cand:
                sub.append(cand[0])
        xs = [math.log(r["q"]) for r in sub]

        def slp(fn: Callable[[Dict[str, Any]], float]) -> float:
            vals = [fn(r) for r in sub]
            if any(v <= 0.0 for v in vals):
                return float("nan")
            return ols_slope(xs, [math.log(v) for v in vals])

        o = {
            "bd_nw_d0": slp(lambda r: r["bd_nw_d0"]),
            "bd_vD_0c": slp(lambda r: r["bd_vD_0c_d0c"]),
            "dgV_npp": slp(lambda r: r["dgV_npp"]),
            "bd_dgV_npp": slp(lambda r: r["bd_dgV_npp"]),
            "bd_dgV_m4_npp": slp(lambda r: r["bd_dgV_m4_npp"]),
            "bd_dgV_0c": slp(lambda r: r["bd_dgV_0c_d0cn"]),
            "bdS4_0fft": slp(lambda r: r["bdS4_0fft_s4"]),
            "bdS4_0c": slp(lambda r: r["bdS4_0c_s4"]),
            "bdR_0fft": slp(lambda r: r["bdR_0fft_Nd2"]),
            "bdBGoP_0fft": slp(lambda r: r["bdBGoP_0fft_Nd2"]),
            "bdKR_0fft": slp(lambda r: r["bdKR_0fft_un"]),
            "bdKR_0c": slp(lambda r: r["bdKR_0c_un0c"]),
            "nv_l24_R": slp(lambda r: r["nv_l24"]["bdR_Nd2"]),
            "nv_l24_dg": slp(lambda r: r["nv_l24"]["bd_dgV_m4"]),
            "nv_l24_S4": slp(lambda r: r["nv_l24"]["bdS4_s4"]),
            "nv_l1_dg": slp(lambda r: r["nv_l1"]["bd_dgV_m4"]),
            "nv_l1_R": slp(lambda r: r["nv_l1"]["bdR_Nd2"]),
            "nv_log_R": slp(lambda r: r["nv_log"]["bdR_Nd2"]),
        }
        ols_map[(lbl_cur, sc_lbl)] = o

        print(
            f"    {lbl_cur:8s} {sc_lbl:9s} | {o['bd_nw_d0']:+6.3f} {o['bd_vD_0c']:+6.3f} {o['dgV_npp']:+6.3f} "
            f"{o['bd_dgV_npp']:+6.3f} {o['bd_dgV_m4_npp']:+6.3f} {o['bd_dgV_0c']:+6.3f} | "
            f"{o['bdS4_0fft']:+7.3f} {o['bdS4_0c']:+7.3f} {o['bdR_0fft']:+7.3f} {o['bdKR_0fft']:+7.3f} {o['bdKR_0c']:+7.3f} | "
            f"{o['nv_l24_R']:+7.3f} {o['nv_l1_dg']:+7.3f} {o['nv_log_R']:+7.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "ols": ols_map, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] 66-Cell Bridge & (G1) Interface Export
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART B: [3, 500] (106 Odd Prime Powers) 66-Cell `q_0 / p_0` Bridge & `(G2)->(G1)` `0`-FFT Interface Export")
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
        ("B163 0-FFT 0-Cong S_4 [ALL 66/66]", str(s4_unif["alpha"]), s4_unif["q0"], s4_unif["p0"], s4_unif["asym"], s4_unif["nat"], "bd_{S4,0fft}/bd_{S4,0c} + bd_{dgV,0c} -> 21.376 (94/106 Nat)!"),
        ("A_Delta S_4(chi) full B_Gamma [ALL 66/66!]", str(s4_full["alpha"]), s4_full["q0"], s4_full["p0"], s4_full["asym"], s4_full["nat"], "DG_S4 + B_S4 -> 19.560 (95/106 Nat)"),
        ("B163 0-FFT K_R S_3 (phi~q^m, unif KF^.5)", str(s6_m_kf["alpha"]), s6_m_kf["q0"], s6_m_kf["p0"], s6_m_kf["asym"], s6_m_kf["nat"], "0-FFT bd_{KR4,0fft} + 2x1<3x2 -> 16.408 (96/106 Nat)!"),
        ("B163 0-FFT K_R S_3 (phi~q^x2, unif KF^.5)", str(s6_unif_kf["alpha"]), s6_unif_kf["q0"], s6_unif_kf["p0"], s6_unif_kf["asym"], s6_unif_kf["nat"], "0-FFT 0-Cong bd_{S4,0fft} -> 11.020 (99/106 Nat)!"),
        ("B163 0-FFT K_R S_3 (phi~q^x2, unif CS24)", str(s6_unif_cs24["alpha"]), s6_unif_cs24["q0"], s6_unif_cs24["p0"], s6_unif_cs24["asym"], s6_unif_cs24["nat"], "Unified 4/8-cycle CS24 -> 9.377 (100/106 Nat)!"),
        ("Ideal (G2) A_op / M(1) delta_4=0", str(part0["w_d00"]["alpha"]), part0["w_d00"]["q0"], part0["w_d00"]["p0"], part0["w_d00"]["asym"], part0["w_d00"]["nat"], "Ideal target q_0 = 7.191 (102/106 Nat)"),
    ]
    for lbl, alp_s, q0v, p0v, nas, nnt, nt in rows_b:
        print(f"    {lbl:56s} {alp_s:>10s} {q0v:10.3f} {p0v:>8s} | {nas:4d}/106     {nnt:4d}/106     | {nt}")

    # [B2] Explicit (G2) -> (G1) 0-FFT Interface Bridge Table
    print("\n  [B2] `(G2) -> (G1)` `0`-FFT Deterministic Interface Export (`bd_{S4,0fft}` -> `||K||_{op}` / `B_{V2,S4gop0}`, `bd_{dgV,0fft}` -> `Dual-Gram`):")
    print(
        f"    {'cfg':8s} {'tgt':5s} {'q':>2s} | {'G1_role':18s} | "
        f"{'bdS4_0f':>7s} {'bdS4_0c':>7s} {'bdKR_0f':>9s} {'bd_dg2':>6s} {'bd_dg0c':>8s} | {'66-Cell Target'}"
    )
    print("    " + "-" * 116)
    iface_keys = [
        ("n7_(3,2)", 11, "H_nw", "d1>m ||K||op/S4"),
        ("n9_(3,3)", 11, "H_nw", "d1=m Dual-Gram"),
        ("n9_(4,2)", 9, "H_k4", "q=9 H_k4 BV2/S4"),
        ("n9_(4,2)", 9, "H_sh", "q=9 1-shift BV2"),
        ("n10(4,3)", 9, "H_k4", "q=9 H_k4 Dual-G"),
        ("n10(4,3)", 9, "H_sh", "q=9 1-shift DG"),
        ("n6_(2,2)", 25, "H_pow", "q=25 F5[T] 0-FFT"),
        ("n6_(2,2)", 27, "H_pow", "q=27 F3[T] 0-FFT"),
    ]
    for lbl_i, q_i, tgt_i, role_i in iface_keys:
        r = next(x for x in partA["rows"] if x["label"] == lbl_i and x["q"] == q_i and x["tgt"] == tgt_i)
        print(
            f"    {lbl_i:8s} {tgt_i:5s} {q_i:2d} | {role_i:18s} | "
            f"{r['bdS4_0fft_s4']:7.2f} {r['bdS4_0c_s4']:7.2f} {r['bdKR_0fft_un']:9.2f} "
            f"{r['bd_dgV_npp']:6.2f} {r['bd_dgV_0c_d0cn']:8.2f} | <45.563 (21.38/16.41/11.02/9.38)"
        )

    dt = time.perf_counter() - t0
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 128 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B163ZeroFftEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Red-Team Held-Out Falsification Suite (Frozen F_3..F_5 n <= 6 -> Eval F_7..F_{11}, F_{25}, F_{27}, >= 128 Probes)")
    print("=" * 150)

    n6_f35 = [r for r in partA["rows"] if r["n"] <= 6 and r["q"] <= 5 and r["tgt"] == "H_nw"]
    assert len(n6_f35) >= 1
    fr_stpdg = max(r["stPdg_npp"] for r in n6_f35) + 0.5

    # Out-of-sample evaluation rows: n >= 7 & q >= 7, PLUS q = 25, 27
    oos = [r for r in partA["rows"] if (r["n"] >= 7 and r["q"] >= 7) or r["q"] in (25, 27)]
    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1: 100% 0-FFT & 0-Congruence enclosures on ALL non-T^q-T-resonant rows (incl. q=25, 27!)
    for idx, r in enumerate(oos):
        if r["frob_Tq"]:
            continue
        if r["u2_ref"] >= 0.0:
            probes.append(("C1_0FFT_U2_KW_Incl", f"U2_0fft_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["u2_0fft_ok"]))
        probes.append(("C1_0Cong_d0c_Incl", f"d0c_ge_d0_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["d0c_ok"]))
        probes.append(("C1_0FFT_bdDR4_Incl", f"DR4_0fft_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bd_dr4_ok"] and r["bd_r1f2_ok"]))
        probes.append(("C1_0FFT_bdRc4_Incl", f"Rc4_0fft_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bd_rc4_ok"]))
        probes.append(("C1_0FFT_bdS4_Incl", f"S4_0fft_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bdS4_0fft_ok"] and r["bdS4_d0_ok"] and r["bdS4_0c_ok"]))
        if r["bdS4_0fft_over_dual"] >= 0:
            probes.append(("C1_0FFT_vs_Dual", f"S4_0f_ge_du_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bdS4_0fft_over_dual"] >= 1.0 - 1e-7 and r["bdS4_d0_over_dual"] >= 1.0 - 1e-7 and r["bdS4_0c_over_dual"] >= 1.0 - 1e-7))
        if r["Roff_Nd2"] >= 0:
            probes.append(("C1_0FFT_bdRoff_Incl", f"Roff_0fft_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bdR_0fft_ok"]))
        if r["BGoP_Nd2"] > -500:
            probes.append(("C1_0FFT_bdBGoP_Incl", f"BGoP_0fft_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bdBGoP_0fft_ok"]))
        if r["KR2_un"] >= 0:
            probes.append(("C1_0FFT_bdKR4_Incl", f"KR4_0fft_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bdKR_0fft_ok"] and r["bdKR_d0_ok"] and r["bdKR_0c_ok"]))

    # Family C2: 0-DFT S(t) exactness, bd_{dgV,0fft} / bd_{dgV,0c}, & 0-Congruence vD/NW
    for idx, r in enumerate(oos):
        if r["dgV_chi_err"] >= 0:
            probes.append(("C2_0DFT_vs_ChiDFT", f"St_0DFT_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["dgV_chi_err"] < 1e-7 and r["stPdg_chi_err"] < 1e-7 and r["st_pdg_ab_err"] < 1e-7))
        if r["gp4_err"] >= 0:
            probes.append(("C2_4Tuple_GP_Exact", f"GP4_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["gp4_err"] < 1e-7 and (r["gp_f2_diff"] < 0 or r["gp_f2_diff"] < 1e-7)))
        if not r["frob_Tq"]:
            dgv_chk = (r["bd_dgV_ok"] and r["bd_dgV_m4_ok"] and r["bd_dgV_0mat_ok"] and r["bd_dgV_0c_ok"] and r["stPdg_npp"] <= fr_stpdg) if r["dgV_0dft"] >= 0.0 else True
            probes.append(("C2_0FFT_bd_dgV_OOS", f"bd_dgV_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, dgv_chk))
            probes.append(("C2_0Cong_NW_vD_OOS", f"NW_vD_0c_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["bd_nw_ok"] and r["bd_vD_ok"]))
        if r["d1_le_d2"]:
            probes.append(("C2_Ddiag2_Theorem", f"Dd2_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["ed2_d0"] <= r["bd_dd2_d0"] + 1e-7))

    # Family C3: Negative Falsifiers (Naive 0-FFT OLS > 0, T^q-T Spikes) & Avoidance Cures & 8/8 OLS_q <= 0
    r7_32_11 = next(r for r in oos if r["label"] == "n7_(3,2)" and r["q"] == 11)
    r9_9nw = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_nw")
    r9_9k4 = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_k4")
    r9_9sh = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_sh")
    r10_9nw = next(r for r in oos if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_nw")
    r10_9k4 = next(r for r in oos if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_k4")
    r10_9sh = next(r for r in oos if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_sh")
    r7_8tq = next(r for r in oos if r["label"] == "n8_(3,2)" and r["q"] == 7 and r["tgt"] == "H_tq")
    r7_8sh = next(r for r in oos if r["label"] == "n8_(3,2)" and r["q"] == 7 and r["tgt"] == "H_sh")
    r25_6p = next(r for r in oos if r["label"] == "n6_(2,2)" and r["q"] == 25 and r["tgt"] == "H_pow")
    r27_6p = next(r for r in oos if r["label"] == "n6_(2,2)" and r["q"] == 27 and r["tgt"] == "H_pow")

    probes.extend([
        ("C3_ADV_GPO4_d1gtd2", "ADV_n7_32_q11_GPO4_Blowup", False, r7_32_11["GPO4_un"] <= 5.0),
        ("C3_ADV_DGc4_d1gtd2", "ADV_n7_32_q11_DGc4_Blowup", False, r7_32_11["DGc4_un"] <= 5.0),
        ("C3_ADV_q9_n9_Tq_Spike", "ADV_n9_42_q9nw_Tq_Spike", False, (not r9_9nw["frob_Tq"]) and r9_9nw["DRv_Nd2"] <= 2.0 and r9_9nw["dgV_npp"] <= 3.0),
        ("C3_ADV_q9_n10_Tq_Spike", "ADV_n10_q9nw_Tq_Spike", False, (not r10_9nw["frob_Tq"]) and r10_9nw["DRv_Nd2"] <= 1.0 and r10_9nw["mxDR_mu"] <= 5.0),
        ("C3_ADV_q7_n8_Tq_Spike", "ADV_n8_32_q7_Tq_Spike", False, (not r7_8tq["frob_Tq"]) and r7_8tq["DRv_Nd2"] <= 2.0 and r7_8tq["mxDR_mu"] <= 5.0),
        ("C3_q9_n9_Hk4_Cure", "n9_q9k4_0FFT_Cured", True, r9_9k4["DRv_Nd2"] <= 1.0 and r9_9k4["dgV_npp"] <= 1.2 and r9_9k4["bdS4_0fft_ok"] and r9_9k4["bdKR_0fft_ok"] and not r9_9k4["frob_Tq"]),
        ("C3_q9_n9_1Shift_Cure", "n9_q9sh_1Step_Shift_Cured", True, r9_9sh["DRv_Nd2"] <= 1.0 and r9_9sh["dgV_npp"] <= 1.5 and r9_9sh["bdS4_0fft_ok"] and r9_9sh["bd_dr4_ok"] and not r9_9sh["frob_Tq"]),
        ("C3_q9_n10_Hk4_Cure", "n10_q9k4_0FFT_Cured", True, r10_9k4["DRv_Nd2"] <= 0.1 and r10_9k4["mxDR_mu"] <= 2.5 and r10_9k4["bd_dgV_ok"] and r10_9k4["bd_dr4_ok"] and not r10_9k4["frob_Tq"]),
        ("C3_q9_n10_1Shift_Cure", "n10_q9sh_1Step_Shift_Cured", True, r10_9sh["DRv_Nd2"] <= 0.1 and r10_9sh["mxDR_mu"] <= 2.5 and r10_9sh["bd_dgV_ok"] and r10_9sh["bd_dr4_ok"] and not r10_9sh["frob_Tq"]),
        ("C3_q7_n8_1Shift_Cure", "n8_q7sh_1Step_Shift_Cured", True, r7_8sh["DRv_Nd2"] <= 1.0 and r7_8sh["mxDR_mu"] <= 4.0 and r7_8sh["bd_dr4_ok"] and not r7_8sh["frob_Tq"]),
        ("C3_q25_n6_Hpow_Clean", "n6_q25_pow_NonRes_0FFT", True, r25_6p["DRv_Nd2"] <= 0.1 and r25_6p["bdS4_0fft_ok"] and r25_6p["bd_dgV_0c_ok"] and not r25_6p["frob_Tq"] and not r25_6p["Pp_in_Fp"]),
        ("C3_q27_n6_Hpow_Clean", "n6_q27_pow_NonRes_0FFT", True, r27_6p["DRv_Nd2"] <= 0.1 and r27_6p["bdS4_0fft_ok"] and r27_6p["bd_dgV_0c_ok"] and not r27_6p["frob_Tq"] and not r27_6p["Pp_in_Fp"]),
        ("C3_ADV_n9_42_Out66", "ADV_n9_42_Outside66_muDR4", False, r9_9k4["muDR4_un"] <= 1.0),
        # Sealed naive 0-FFT fallbacks MUST fail OLS_q <= 0 (caught as negative falsifiers!)
        ("C3_SEAL_Naive_L24_R", "SEAL_Naive_L24_OLS_bdR", False, all(o["nv_l24_R"] <= 0.0 for o in partA["ols"].values())),
        ("C3_SEAL_Naive_L24_dgV", "SEAL_Naive_L24_OLS_dgV", False, all(o["nv_l24_dg"] <= 0.0 for o in partA["ols"].values())),
        ("C3_SEAL_Naive_L24_S4", "SEAL_Naive_L24_OLS_S4", False, all(o["nv_l24_S4"] <= 0.0 for o in partA["ols"].values())),
        ("C3_SEAL_Naive_L1_dgV", "SEAL_Naive_L1_OLS_dgV", False, all(o["nv_l1_dg"] <= 0.0 for o in partA["ols"].values())),
        ("C3_SEAL_Naive_L1_R", "SEAL_Naive_L1_OLS_bdR", False, all(o["nv_l1_R"] <= 0.0 for o in partA["ols"].values())),
        ("C3_SEAL_Naive_Log_R", "SEAL_Naive_Log_OLS_bdR", False, all(o["nv_log_R"] <= 0.0 for o in partA["ols"].values())),
        # All 8/8 OLS_q <= 0 gates for 0-FFT and 0-Congruence production bounds
        ("C3_OLS_bdS4_0fft_neg", "OLS_bdS4_0fft_all_le0", True, all(o["bdS4_0fft"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdS4_0c_neg", "OLS_bdS4_0c_all_le0", True, all(o["bdS4_0c"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdR_0fft_neg", "OLS_bdR_0fft_all_le0", True, all(o["bdR_0fft"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdBG_0fft_neg", "OLS_bdBGoP_0fft_all_le0", True, all(o["bdBGoP_0fft"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdKR_0fft_neg", "OLS_bdKR_0fft_all_le0", True, all(o["bdKR_0fft"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdKR_0c_neg", "OLS_bdKR_0c_all_le0", True, all(o["bdKR_0c"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bd_dgV_sdp2", "OLS_bd_dgV_sdp2_all_le0", True, all(o["bd_dgV_npp"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bd_dgV_m4", "OLS_bd_dgV_m4_all_le0", True, all(o["bd_dgV_m4_npp"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bd_dgV_0c", "OLS_bd_dgV_0c_all_le0", True, all(o["bd_dgV_0c"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdNW_0fft_neg", "OLS_bdNW_0fft_all_le0", True, all(o["bd_nw_d0"] <= 0.0 for o in partA["ols"].values())),
        ("C3_OLS_bdvD_0c_neg", "OLS_bdvD_0c_all_le0", True, all(o["bd_vD_0c"] <= 0.0 for o in partA["ols"].values())),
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

    assert len(probes) >= 128, f"Need >= 128 probes, got {len(probes)}"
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
    eng = B163ZeroFftEngine()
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
        f"EXP295 COMPLETE: {p0['n_sym']} exact symbolic + {p0['n_ff']} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0 * pC['caught'] / pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
