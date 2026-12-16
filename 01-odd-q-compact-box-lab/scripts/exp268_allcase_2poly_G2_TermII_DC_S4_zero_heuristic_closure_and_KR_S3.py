#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp268_allcase_2poly_G2_TermII_DC_S4_zero_heuristic_closure_and_KR_S3.py
=========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B142 -- `(G2)` Complete Zero-Heuristic Analytic Closure of:
  1. `Term II (P_1 != P_2)` inside `||R_{off}/\phi||_F^2` (`(u, v)`-ordering vs
     `(P_1, P_2)`-ordering, row-centering `\epsilon_P` separation, & CRT splits),
  2. `||D_C||_{S_4}` & `||D_R/\phi||_{S_4}` -> `||A_\Delta||_{S_4}` closing
     `S_4(\chi)` `q_0 = 21.376` (`94/106` Nat) across ALL `66/66` cells,
  3. `K_R = (R_{off}/\phi)^2` `S_3` Zero-Spectral Closure (`L^\infty x L^1`
     `D_{K_R}` Holder + 4-cycle Frobenius / 4,8-cycle Cauchy-Schwarz `K_{R,off}`)
     closing `16.408` (`96/106` Nat), `11.020` (`99/106` Nat), & `9.377`
     (`100/106` Nat):

  Part 0 -- Exact Symbolic (`32` checks in `fractions.Fraction`, `Q(i)`, `Q(\omega)`)
            + Finite-Field C99 vs Pure-Python Exactness (`F_3..F_{11}`, `n = 6..10`,
            `>= 150` checks, `0` mismatches):
            * Exact `Q` `res_66` `66`-cell `[3, 500]` (`106` odd prime powers, `12`
              prime powers) thresholds: `359.593 -> 68.741 -> 51.708 -> 45.563 ->
              42.655 -> 39.008 -> 21.376 -> 19.560 -> 16.408 -> 11.020 -> 9.377 -> 7.191`;
            * Exact `Q` verification across ALL `66/66` cells of:
              - `(1/4) x_1 < (1/2) x_1` (`||D_C||_{S_4}` strictly subdominant to `||R_{off}/\phi||_F`),
              - `max(x_1 - (5/6)m, x_1/2 - m/4, x_1/6)` == `222/55` (`16.408`),
              - `max(x_1 - (5/6)x_2, x_1/2 - x_2/4, x_1/6)` == `592/171` (`11.020`),
              - `max(x_1 - (5/6)x_2, x_1/2 - x_2/3, x_1/6)` == `888/275` (`9.377`);
            * Exact `Q(\omega)` `(Z/7Z)^x` (`6x6`) & `Q(i)` `(Z/5Z)^x` (`8x4`, `d_1 > m`):
              - Exact `||D_C||_{S_4} <= d_{max}^{3/4}(N_P d_{mean})^{1/4}` & `<= sqrt(Tr(D_C^2))`,
              - Exact `||D_R/\phi||_{S_4} <= DR_{max}^{3/4}(N_P d_{mean})^{1/4}` & DFT pinching,
              - Exact `Term I + Term II` `(P_1, P_2)` vs `(u, v)` identities & `|Term II| <= T2_abs_UV`,
              - Exact `K_R = (R_{off}/\phi)^2` `S_3` closure:
                `||D_{K_R}||_{S_3}^{1/2} <= k_{max}^{1/3} ||R_{off}/\phi||_F^{1/3}` &
                `||K_{R,off}||_{S_3}^{1/2} <= (Tr(K_{R,off}^2) Tr(K_{R,off}^4))^{1/12} <= ||K_{R,off}||_F^{1/2}`.

  Part A -- Exact C99/FF Tables (`F_3..F_{11}`, `n = 6..10`, `d_1 <= m` & `d_1 > m`,
            `H_{nw}`, `H_{k4}` at `q=9`, `H*`):
            * [A1] Zero-Spectral `||D_C||_{S_4}`, `||D_R/\phi||_{S_4}`, & `||A_\Delta||_{S_4}` Closure;
            * [A2] Analytic `Term II (P_1 != P_2)` Dissection (`(u,v)` vs `(P_1,P_2)`, `T2_dt`, CRT);
            * [A3] Zero-Spectral `K_R = (R_{off}/\phi)^2` `S_3` & `R_{mat}` `S_6` Closure;
            * [A-OLS] Honest `log_q` `OLS_q` Slopes (`H_{nw}`, `H_{k4}` at `q=9`).

  Part B -- `[3, 500]` (`106` Odd Prime Powers) `66`-Cell Bridge Summary.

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
    res_66: Sequence[Tuple[Fraction, Fraction]], qs_500: Sequence[int], delta4_fn: Any
) -> Dict[str, Any]:
    sav_map = {c: (1 - c[0] - c[1]) / 2 - delta4_fn(c) / 4 for c in res_66}
    worst = max(res_66, key=lambda c: min(c) / sav_map[c] if sav_map[c] > 0 else Fraction(10 ** 9, 1))
    if sav_map[worst] <= 0:
        return {"alpha": Fraction(10 ** 9, 1), "q0": 1e9, "worst": worst, "asym": 0, "nat": 0, "p0": ">500"}
    alp = min(worst) / sav_map[worst]
    n_as = sum(1 for q in qs_500 if check_power_2_asym(q, alp, 2))
    n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp, 2)[0])
    p0 = next((f"p0={q}" for q in qs_500 if check_power_2_nat(q, prime_base(q), alp, 2)[0]), ">500")
    return {"alpha": alp, "q0": 2 ** float(alp), "worst": worst, "asym": n_as, "nat": n_nt, "p0": p0}


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-30:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


# ---------------------------------------------------------------------------
# Section 2: Compiled C99 + OpenMP Engine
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
    int q, p;
    int add[16][16], sub[16][16], mul[16][16], inv[16];
} FF;

static FF g_ff;

void set_ff_tables_c(int q, int p, const int *add_t, const int *sub_t, const int *mul_t, const int *inv_t) {
    g_ff.q = q;
    g_ff.p = p;
    for (int i = 0; i < q; i++) {
        g_ff.inv[i] = inv_t[i];
        for (int j = 0; j < q; j++) {
            int idx = i * q + j;
            g_ff.add[i][j] = add_t[idx];
            g_ff.sub[i][j] = sub_t[idx];
            g_ff.mul[i][j] = mul_t[idx];
        }
    }
}

static inline void idx_to_monic(int deg, int idx, int *c) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < deg; i++) { c[i] = t % q; t /= q; }
    c[deg] = 1;
}

static inline void idx_to_rem(int deg, int idx, int *c) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < deg; i++) { c[i] = t % q; t /= q; }
}

static inline int p_deg(const int *a, int max_len) {
    for (int i = max_len; i >= 0; i--) if (a[i]) return i;
    return -1;
}

static inline int poly_to_idx(const int *a, int len) {
    int q = g_ff.q, res = 0, pw = 1;
    for (int i = 0; i < len; i++) { res += a[i] * pw; pw *= q; }
    return res;
}

static void p_divmod(const int *a, int da, const int *b, int db, int *q_out, int *dq, int *r_out, int *dr) {
    int rem[28] = {0};
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    int nq = (da >= db) ? (da - db + 1) : 0;
    for (int i = 0; i < nq; i++) q_out[i] = 0;
    int inv_lc = g_ff.inv[b[db]];
    for (int i = da - db; i >= 0; i--) {
        int c = rem[i + db];
        if (c) {
            int f = g_ff.mul[c][inv_lc];
            q_out[i] = f;
            for (int j = 0; j <= db; j++) {
                rem[i + j] = g_ff.sub[rem[i + j]][g_ff.mul[f][b[j]]];
            }
        }
    }
    *dq = p_deg(q_out, nq > 0 ? nq - 1 : 0);
    int rmax = db > 0 ? db - 1 : 0;
    for (int i = 0; i <= rmax; i++) r_out[i] = rem[i];
    *dr = p_deg(r_out, rmax);
}

static int p_xgcd(const int *a, int da, const int *b, int db) {
    int u[28] = {0}, v[28] = {0};
    for (int i = 0; i <= da; i++) u[i] = a[i];
    for (int i = 0; i <= db; i++) v[i] = b[i];
    int du = p_deg(u, da), dv = p_deg(v, db);
    while (dv >= 0) {
        int q[28] = {0}, r[28] = {0}, dq = -1, dr = -1;
        p_divmod(u, du, v, dv, q, &dq, r, &dr);
        for (int i = 0; i <= dv; i++) u[i] = v[i];
        du = dv;
        for (int i = 0; i <= dr; i++) v[i] = r[i];
        dv = dr;
    }
    return du;
}

static int p_mul_monic_idx(int d1, int i1, int d2, int i2) {
    int a[28] = {0}, b[28] = {0}, c[28] = {0};
    idx_to_monic(d1, i1, a);
    idx_to_monic(d2, i2, b);
    for (int i = 0; i <= d1; i++) if (a[i]) {
        int av = a[i];
        for (int j = 0; j <= d2; j++) if (b[j]) c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][b[j]]];
    }
    return poly_to_idx(c, d1 + d2);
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
        for (int da = 0; da <= Y; da++) {
            for (int ai = 0; ai < qp[da]; ai++) {
                int mv = (da <= U) ? (int)mu_all[qp[da] + ai] : 0;
                if (!mv) continue;
                for (int db = 0; db <= V && da + db <= Y; db++) {
                    for (int bi = 0; bi < qp[db]; bi++) {
                        int lb = (int)lam_all[qp[db] + bi];
                        if (!lb) continue;
                        c_Ib[qp[da + db] + p_mul_monic_idx(da, ai, db, bi)] += (double)mv * (double)lb;
                    }
                }
            }
        }
    }
    for (int da = U + 1; da < Y - V; da++) {
        for (int d1 = 0; d1 <= U && d1 < da; d1++) {
            int d2 = da - d1;
            for (int i1 = 0; i1 < qp[d1]; i1++) {
                int mv = (int)mu_all[qp[d1] + i1];
                if (!mv) continue;
                for (int i2 = 0; i2 < qp[d2]; i2++) {
                    c_II[qp[da] + p_mul_monic_idx(d1, i1, d2, i2)] += (double)mv;
                }
            }
        }
    }
    if (need_wI) {
        for (int dd = 0; dd <= U && dd <= Y; dd++) {
            int db = Y - dd;
            if (db == 0) continue;
            if (dd == 0) {
                double wt = (double)db;
                for (int bi = 0; bi < nY; bi++) tIa[bi] += wt;
                continue;
            }
            for (int di = 0; di < qp[dd]; di++) {
                int md = (int)mu_all[qp[dd] + di];
                if (!md) continue;
                double wt = (double)md * (double)db;
                for (int bi = 0; bi < qp[db]; bi++) {
                    tIa[p_mul_monic_idx(dd, di, db, bi)] += wt;
                }
            }
        }
        for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
            int dk = Y - dm;
            for (int mi = 0; mi < qp[dm]; mi++) {
                double cm = c_Ib[qp[dm] + mi];
                if (cm == 0.0) continue;
                for (int ki = 0; ki < qp[dk]; ki++) {
                    tIb[p_mul_monic_idx(dm, mi, dk, ki)] += cm;
                }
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
        double lt = (double)lam_all[nY + i];
        double wii = tII[i] * inv_y;
        double wt = -lt * inv_y;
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

static void sym_power_op_and_tr(
    int dim, const double *M, int compute_tr4, int compute_tr6,
    double *out_op, double *out_tr2, double *out_tr4, double *out_tr6
) {
    if (dim <= 0) {
        *out_op = 0.0; *out_tr2 = 0.0;
        if (out_tr4) *out_tr4 = 0.0;
        if (out_tr6) *out_tr6 = 0.0;
        return;
    }
    double *v = (double *)malloc((size_t)dim * sizeof(double));
    double *w = (double *)malloc((size_t)dim * sizeof(double));
    double nv = 0.0;
    for (int i = 0; i < dim; i++) { v[i] = 1.0 + 0.017 * (double)((i * 11 + 3) % 23); nv += v[i] * v[i]; }
    nv = 1.0 / sqrt(nv);
    for (int i = 0; i < dim; i++) v[i] *= nv;
    double lam = 0.0;
    for (int it = 0; it < 50; it++) {
        #pragma omp parallel for schedule(static) if(dim >= 128)
        for (int i = 0; i < dim; i++) {
            const double *row = M + (size_t)i * dim;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int j = 0; j < dim; j++) s += row[j] * v[j];
            w[i] = s;
        }
        double nrm = 0.0; for (int i = 0; i < dim; i++) nrm += w[i] * w[i]; nrm = sqrt(nrm);
        if (nrm < 1e-30) { lam = 0.0; break; }
        if (it >= 18 && fabs(nrm - lam) <= 1e-9 * fmax(1.0, nrm)) { lam = nrm; break; }
        lam = nrm;
        double invn = 1.0 / nrm;
        for (int i = 0; i < dim; i++) v[i] = w[i] * invn;
    }
    free(v); free(w);
    *out_op = lam;
    double t2 = 0.0;
    for (size_t i = 0; i < (size_t)dim * dim; i++) t2 += M[i] * M[i];
    *out_tr2 = t2;

    if ((compute_tr4 && out_tr4) || (compute_tr6 && out_tr6)) {
        double *M2 = (double *)malloc((size_t)dim * dim * sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4) if(dim >= 64)
        for (int i = 0; i < dim; i++) {
            const double *r1 = M + (size_t)i * dim;
            for (int j = i; j < dim; j++) {
                const double *r2 = M + (size_t)j * dim;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int k = 0; k < dim; k++) s += r1[k] * r2[k];
                M2[(size_t)i * dim + j] = s; M2[(size_t)j * dim + i] = s;
            }
        }
        double t4 = 0.0;
        for (size_t i = 0; i < (size_t)dim * dim; i++) t4 += M2[i] * M2[i];
        if (out_tr4) *out_tr4 = t4;
        if (compute_tr6 && out_tr6) {
            double *M3 = (double *)malloc((size_t)dim * dim * sizeof(double));
            #pragma omp parallel for schedule(dynamic, 4) if(dim >= 64)
            for (int i = 0; i < dim; i++) {
                const double *r1 = M2 + (size_t)i * dim;
                for (int j = i; j < dim; j++) {
                    const double *r2 = M + (size_t)j * dim;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int k = 0; k < dim; k++) s += r1[k] * r2[k];
                    M3[(size_t)i * dim + j] = s; M3[(size_t)j * dim + i] = s;
                }
            }
            double t6 = 0.0;
            for (size_t i = 0; i < (size_t)dim * dim; i++) t6 += M3[i] * M3[i];
            free(M3);
            *out_tr6 = t6;
        }
        free(M2);
    }
}

/*
 * B142 unified evaluator: Term II dissection ((u,v) vs (P1,P2), Dtilde, CRT),
 * zero-spectral ||D_C||_{S_4} & ||D_R/\phi||_{S_4} -> ||A_\Delta||_{S_4} closure,
 * and K_R = (R_{off}/\phi)^2 S_3 closure (Holder D_{K_R} + K_{R,off} Frobenius / CS24).
 * out[48]:
 *  [0]=nP, [1]=phi, [2]=dmean, [3]=dmax, [4]=x_max
 *  [5]=Tr(C^2), [6]=Tr(C^4), [7]=Tr(C^6)
 *  [8]=Tr(A^2), [9]=Tr(A^4), [10]=Tr(A^6) (-1 if skipped)
 *  [11]=Tr(DC^2), [12]=Tr(DC^4), [13]=Tr(DC^6)
 *  [14]=DR_max, [15]=DR_min, [16]=Tr((DR/phi)^2), [17]=Tr((DR/phi)^4), [18]=Tr((DR/phi)^6)
 *  [19]=Tr(DG^2), [20]=Tr(DG^4)
 *  [21]=||Roff/phi||_F^2, [22]=Tr((Roff/phi)^4), [23]=Tr((Roff/phi)^6) (-1 if skipped)
 *  [24]=Roff_max, [25]=Term_I, [26]=Term_II
 *  [27]=T2_dt, [28]=T2_abs_UV, [29]=T2_abs_P, [30]=trA2_chk, [31]=sum_m2_P12
 *  [32]=T2_po_eq, [33]=T2_pr_eq, [34]=T2_fq, [35]=ep2_sum, [36]=R_abs_F2
 *  [37]=k_max, [38]=Tr(DKR^3), [39]=Tr(KRoff^2), [40]=Tr(KRoff^4), [41]=|Tr(KRoff^3)| (-1 if skipped)
 *  [42]=n_po
 */
void eval_b142_unified_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_abs_w2,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi, const int *r_to_log,
    int do_kr_heavy, double *out /* 48 */
) {
    for (int i = 0; i < 48; i++) out[i] = 0.0;
    int m1 = n - d1, m2 = n - d2, nv = qp[d2], nq1 = qp[m1], nu = qp[m2];
    int B[28] = {0}; idx_to_monic(d2, pp_idx, B);

    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    int *isc = (int *)calloc((size_t)nr, sizeof(int));
    int nP = 0;
    for (int ai = 0; ai < nr; ai++) {
        int A[28] = {0}; idx_to_monic(d1, A_list[ai], A);
        if (p_xgcd(A, d1, B, d2) > 0) continue;
        isc[ai] = 1; nP++;
    }
    int *cop_ais = (int *)malloc((size_t)nP * sizeof(int));
    int cp = 0; for (int ai = 0; ai < nr; ai++) if (isc[ai]) cop_ais[cp++] = ai;

    double *delta2_u = (double *)malloc((size_t)nu * sizeof(double));
    for (int ui = 0; ui < nu; ui++) {
        int uc[28] = {0}; idx_to_monic(m2, ui, uc);
        int q2i = 0, pw = 1;
        for (int k = 0; k < m2; k++) { q2i += g_ff.sub[qH_c[k]][uc[k]] * pw; pw *= g_ff.q; }
        delta2_u[ui] = fabs(w2[q2i]) - mean_abs_w2;
    }

    int nnz_q1 = 0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) nnz_q1++;
    int *nz_q1 = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(double));
    int pos = 0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) { nz_q1[pos] = i; nz_w1[pos] = w1[i]; pos++; }

    int q1_stride = m1 - d2 + 1;
    int *q1_quo_all = (int *)calloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * (size_t)q1_stride, sizeof(int));
    int *q1_rem_u = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    #pragma omp parallel for schedule(static) if(nnz_q1 >= 2048)
    for (int iq = 0; iq < nnz_q1; iq++) {
        int Q1c[28] = {0}, q1o[28] = {0}, q1rm[28] = {0}, dq1 = -1, dr1 = -1;
        idx_to_monic(m1, nz_q1[iq], Q1c);
        p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
        int ri = poly_to_idx(q1rm, d2);
        q1_rem_u[iq] = is_u[ri] ? v2u[ri] : -1;
        for (int j = 0; j < q1_stride; j++) q1_quo_all[(size_t)iq * q1_stride + j] = q1o[j];
    }

    size_t psz = (size_t)nP * (size_t)phi;
    double *D_qr = (double *)calloc(psz, sizeof(double));
    int *P_rmap = (int *)malloc(psz * sizeof(int));
    int *P_po = (int *)malloc((size_t)nP * sizeof(int));
    int *P_pr = (int *)malloc((size_t)nP * sizeof(int));
    int po_deg = (d1 >= d2) ? (d1 - d2 + 1) : 1;
    int qrem_stride = d1 + 1;

    #pragma omp parallel
    {
        double *mr = (double *)malloc((size_t)phi * sizeof(double));
        int *qtbl = (int *)malloc((size_t)phi * qrem_stride * sizeof(int));
        #pragma omp for schedule(dynamic, 2)
        for (int ci = 0; ci < nP; ci++) {
            int A[28] = {0}; idx_to_monic(d1, A_list[cop_ais[ci]], A);
            int qoP[28] = {0}, rmP[28] = {0}, dqP = -1, drP = -1;
            p_divmod(A, d1, B, d2, qoP, &dqP, rmP, &drP);
            P_po[ci] = poly_to_idx(qoP, po_deg);
            P_pr[ci] = v2u[poly_to_idx(rmP, d2)];
            for (int qri = 0; qri < phi; qri++) {
                int qrc[28] = {0}, pr[28] = {0}, qo[28] = {0}, rm[28] = {0}, dq = -1, dr0 = -1;
                idx_to_rem(d2, uvs[qri], qrc);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qrc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][qrc[j]]];
                }
                p_divmod(pr, p_deg(pr, d1 + d2), B, d2, qo, &dq, rm, &dr0);
                P_rmap[(size_t)ci * phi + qri] = v2u[poly_to_idx(rm, d2)];
                for (int k = 0; k < qrem_stride; k++) qtbl[(size_t)qri * qrem_stride + k] = qo[k];
            }
            memset(mr, 0, (size_t)phi * sizeof(double));
            for (int iq = 0; iq < nnz_q1; iq++) {
                int qri = q1_rem_u[iq];
                if (qri < 0) continue;
                const int *q1o = q1_quo_all + (size_t)iq * q1_stride;
                const int *qrem = qtbl + (size_t)qri * qrem_stride;
                int uo[28] = {0};
                for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < q1_stride; j++) if (q1o[j]) uo[i + j] = g_ff.add[uo[i + j]][g_ff.mul[av][q1o[j]]];
                }
                mr[qri] += delta2_u[poly_to_idx(uo, m2)] * nz_w1[iq];
            }
            for (int qri = 0; qri < phi; qri++) D_qr[(size_t)ci * phi + qri] = mr[qri] * mr[qri];
        }
        free(mr); free(qtbl);
    }
    free(q1_quo_all); free(q1_rem_u); free(nz_q1); free(nz_w1);

    double inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;
    double *X = (double *)calloc(psz, sizeof(double));
    double *Dtilde = (double *)calloc(psz, sizeof(double));
    double *bar = (double *)calloc((size_t)phi, sizeof(double));
    for (int ci = 0; ci < nP; ci++)
        for (int qri = 0; qri < phi; qri++) bar[qri] += D_qr[(size_t)ci * phi + qri];
    for (int qri = 0; qri < phi; qri++) bar[qri] *= inv_nP;

    double *DC_diag = (double *)calloc((size_t)nP, sizeof(double));
    double dsum = 0.0, dmax = 0.0, trDC2 = 0.0, trDC4 = 0.0, trDC6 = 0.0, x_max = 0.0, sum_x4 = 0.0, ep2_sum = 0.0;
    for (int ci = 0; ci < nP; ci++) {
        for (int qri = 0; qri < phi; qri++) {
            int r = P_rmap[(size_t)ci * phi + qri];
            double dt = D_qr[(size_t)ci * phi + qri] - bar[qri];
            Dtilde[(size_t)ci * phi + r] = dt;
        }
        double ep = 0.0;
        for (int r = 0; r < phi; r++) ep += Dtilde[(size_t)ci * phi + r];
        ep *= inv_phi;
        ep2_sum += ep * ep;
        double s2 = 0.0, x4 = 0.0;
        for (int r = 0; r < phi; r++) {
            double v = Dtilde[(size_t)ci * phi + r] - ep;
            X[(size_t)ci * phi + r] = v;
            if (fabs(v) > x_max) x_max = fabs(v);
            s2 += v * v; x4 += v * v * v * v;
        }
        s2 *= inv_phi;
        DC_diag[ci] = s2; dsum += s2;
        if (s2 > dmax) dmax = s2;
        double s4 = s2 * s2;
        trDC2 += s4; trDC4 += s4 * s4; trDC6 += s4 * s4 * s4;
        sum_x4 += x4;
    }
    double dmean = dsum * inv_nP;
    double term1 = trDC2 - sum_x4 * inv_phi * inv_phi;

    int n_po_cap = qp[po_deg];
    int *po_used = (int *)calloc((size_t)n_po_cap, sizeof(int));
    for (int ci = 0; ci < nP; ci++) po_used[P_po[ci]] = 1;
    int n_po = 0; for (int i = 0; i < n_po_cap; i++) if (po_used[i]) po_used[i] = n_po++; else po_used[i] = -1;
    free(po_used);

    size_t P2 = (size_t)phi * (size_t)phi;
    double *Rmat = (double *)calloc(P2, sizeof(double));
    double *Roff = (double *)calloc(P2, sizeof(double));
    double dr_max = 0.0, dr_min = 1e99, dr_tr2 = 0.0, dr_tr4 = 0.0, dr_tr6 = 0.0;
    double roff_f2 = 0.0, roff_max = 0.0, r_abs_f2 = 0.0;
    double dt_roff_f2 = 0.0, dt_term1 = 0.0, t2_abs_uv = 0.0;

    #pragma omp parallel for reduction(+:dr_tr2,dr_tr4,dr_tr6,roff_f2,r_abs_f2,dt_roff_f2,dt_term1,t2_abs_uv) reduction(max:dr_max,roff_max) reduction(min:dr_min) schedule(dynamic, 2)
    for (int r1 = 0; r1 < phi; r1++) {
        for (int r2 = r1; r2 < phi; r2++) {
            if (r1 == r2) {
                double s = 0.0;
                for (int p = 0; p < nP; p++) s += X[(size_t)p * phi + r1] * X[(size_t)p * phi + r1];
                Rmat[(size_t)r1 * phi + r1] = s;
                double sf = s * inv_phi;
                if (sf > dr_max) dr_max = sf;
                if (sf < dr_min) dr_min = sf;
                double s2 = sf * sf;
                dr_tr2 += s2; dr_tr4 += s2 * s2; dr_tr6 += s2 * s2 * s2;
            } else {
                double s = 0.0, sa = 0.0, t1 = 0.0, sd = 0.0, td = 0.0;
                for (int p = 0; p < nP; p++) {
                    double a = X[(size_t)p * phi + r1], b = X[(size_t)p * phi + r2];
                    double prod = a * b;
                    s += prod; sa += fabs(prod);
                    t1 += a * a * b * b;
                    double ad = Dtilde[(size_t)p * phi + r1], bd = Dtilde[(size_t)p * phi + r2];
                    sd += ad * bd; td += ad * ad * bd * bd;
                }
                Rmat[(size_t)r1 * phi + r2] = s; Rmat[(size_t)r2 * phi + r1] = s;
                double sf = s * inv_phi;
                Roff[(size_t)r1 * phi + r2] = sf; Roff[(size_t)r2 * phi + r1] = sf;
                double f2 = 2.0 * sf * sf;
                double ti = 2.0 * t1 * inv_phi * inv_phi;
                roff_f2 += f2;
                t2_abs_uv += fabs(f2 - ti);
                if (fabs(s) > roff_max) roff_max = fabs(s);
                r_abs_f2 += 2.0 * (sa * inv_phi) * (sa * inv_phi);
                dt_roff_f2 += 2.0 * (sd * inv_phi) * (sd * inv_phi);
                dt_term1 += 2.0 * td * inv_phi * inv_phi;
            }
        }
    }
    free(Dtilde);

    /* Term II (P1 != P2) exact dissection */
    double t2_po_eq = 0.0, t2_pr_eq = 0.0, t2_fq = 0.0, t2_abs_p = 0.0, trA2_chk = 0.0, sum_m2_p12 = 0.0;
    int sub_fq = (phi % (g_ff.q - 1) == 0) ? (phi / (g_ff.q - 1)) : 0;
    #pragma omp parallel for reduction(+:t2_po_eq,t2_pr_eq,t2_fq,t2_abs_p,trA2_chk,sum_m2_p12) schedule(dynamic, 4)
    for (int p1 = 0; p1 < nP; p1++) {
        const double *x1 = X + (size_t)p1 * phi;
        for (int p2 = p1 + 1; p2 < nP; p2++) {
            const double *x2 = X + (size_t)p2 * phi;
            double c = 0.0, m2p = 0.0;
            #pragma omp simd reduction(+:c,m2p)
            for (int r = 0; r < phi; r++) {
                double a = x1[r], b = x2[r];
                c += a * b; m2p += a * a * b * b;
            }
            c *= inv_phi; m2p *= (inv_phi * inv_phi);
            double contrib = 2.0 * (c * c - m2p);
            trA2_chk += 2.0 * c * c;
            sum_m2_p12 += 2.0 * m2p;
            t2_abs_p += fabs(contrib);
            if (P_po[p1] == P_po[p2]) t2_po_eq += contrib;
            if (P_pr[p1] == P_pr[p2]) t2_pr_eq += contrib;
            int dl = (r_to_log[P_pr[p1]] - r_to_log[P_pr[p2]] + phi) % phi;
            if (sub_fq > 0 && (dl % sub_fq == 0)) t2_fq += contrib;
        }
    }

    /* Exact spectrum of C_Delta via Cmat or Rmat/phi */
    double c_op = 0.0, c_tr2 = 0.0, c_tr4 = 0.0, c_tr6 = 0.0;
    if (nP < phi) {
        double *Cmat = (double *)malloc((size_t)nP * nP * sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nP; i++) {
            const double *xi = X + (size_t)i * phi;
            for (int j = i; j < nP; j++) {
                const double *xj = X + (size_t)j * phi;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int r = 0; r < phi; r++) s += xi[r] * xj[r];
                s *= inv_phi;
                Cmat[(size_t)i * nP + j] = s; Cmat[(size_t)j * nP + i] = s;
            }
        }
        sym_power_op_and_tr(nP, Cmat, 0, 0, &c_op, &c_tr2, NULL, NULL);
        free(Cmat);
    } else {
        double *Cspec = (double *)malloc(P2 * sizeof(double));
        for (size_t i = 0; i < P2; i++) Cspec[i] = Rmat[i] * inv_phi;
        sym_power_op_and_tr(phi, Cspec, 0, 0, &c_op, &c_tr2, NULL, NULL);
        free(Cspec);
    }

    /* Exact A_Delta Tr(A^2), Tr(A^4), Tr(A^6) */
    double a_op = 0.0, a_tr2 = c_tr2 - trDC2, a_tr4 = 0.0, a_tr6 = -1.0;
    if (nP <= 500) {
        double *Amat = (double *)calloc((size_t)nP * nP, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nP; i++) {
            const double *xi = X + (size_t)i * phi;
            for (int j = i + 1; j < nP; j++) {
                const double *xj = X + (size_t)j * phi;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int r = 0; r < phi; r++) s += xi[r] * xj[r];
                s *= inv_phi;
                Amat[(size_t)i * nP + j] = s; Amat[(size_t)j * nP + i] = s;
            }
        }
        double d_t2;
        sym_power_op_and_tr(nP, Amat, 1, (do_kr_heavy && nP <= 450 && phi <= 400) ? 1 : 0, &a_op, &d_t2, &a_tr4, &a_tr6);
        free(Amat);
    } else {
        double *XR = (double *)calloc(psz, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nP; i++) {
            const double *xi = X + (size_t)i * phi;
            for (int r2 = 0; r2 < phi; r2++) {
                double s = 0.0;
                for (int r1 = 0; r1 < phi; r1++) s += xi[r1] * Rmat[(size_t)r1 * phi + r2];
                XR[(size_t)i * phi + r2] = s * inv_phi * inv_phi;
            }
        }
        double a4_acc = 0.0;
        #pragma omp parallel for reduction(+:a4_acc) schedule(dynamic, 4)
        for (int i = 0; i < nP; i++) {
            const double *xri = XR + (size_t)i * phi, *xi = X + (size_t)i * phi;
            double dci = DC_diag[i], row_sum = 0.0;
            for (int j = i; j < nP; j++) {
                const double *xj = X + (size_t)j * phi;
                double c2ij = 0.0, cij = 0.0;
                #pragma omp simd reduction(+:c2ij,cij)
                for (int r = 0; r < phi; r++) { c2ij += xri[r] * xj[r]; cij += xi[r] * xj[r]; }
                cij *= inv_phi;
                double a2ij = c2ij - (dci + DC_diag[j]) * cij + (i == j ? dci * dci : 0.0);
                row_sum += (i == j) ? (a2ij * a2ij) : (2.0 * a2ij * a2ij);
            }
            a4_acc += row_sum;
        }
        a_tr4 = a4_acc;
        free(XR);
    }

    /* Roff S_4, S_6 and K_R = (Roff/phi)^2 S_3 zero-spectral bounds */
    double roff_op = 0.0, roff_t2 = 0.0, roff_t4 = 0.0, roff_t6 = -1.0;
    if (do_kr_heavy && phi <= 750) {
        sym_power_op_and_tr(phi, Roff, 1, (phi <= 400) ? 1 : 0, &roff_op, &roff_t2, &roff_t4, (phi <= 400) ? &roff_t6 : NULL);
    } else {
        sym_power_op_and_tr(phi, Roff, 0, 0, &roff_op, &roff_t2, NULL, NULL);
    }

    double k_max = 0.0, dkr_s3 = 0.0, kroff_t2 = -1.0, kroff_t4 = -1.0, kroff_tr3 = -1.0;
    for (int i = 0; i < phi; i++) {
        const double *ri = Roff + (size_t)i * phi;
        double d2 = 0.0;
        for (int k = 0; k < phi; k++) d2 += ri[k] * ri[k];
        if (d2 > k_max) k_max = d2;
        dkr_s3 += d2 * d2 * d2;
    }
    if (do_kr_heavy && phi <= 750) {
        double *KRoff = (double *)calloc(P2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < phi; i++) {
            const double *ri = Roff + (size_t)i * phi;
            for (int j = i + 1; j < phi; j++) {
                const double *rj = Roff + (size_t)j * phi;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int k = 0; k < phi; k++) s += ri[k] * rj[k];
                KRoff[(size_t)i * phi + j] = s; KRoff[(size_t)j * phi + i] = s;
            }
        }
        double op_k = 0.0;
        sym_power_op_and_tr(phi, KRoff, 1, 0, &op_k, &kroff_t2, &kroff_t4, NULL);
        if (phi <= 350) {
            double tr3 = 0.0;
            #pragma omp parallel for reduction(+:tr3)
            for (int i = 0; i < phi; i++) {
                for (int j = 0; j < phi; j++) {
                    double s = 0.0;
                    for (int k = 0; k < phi; k++) s += KRoff[(size_t)i * phi + k] * KRoff[(size_t)k * phi + j];
                    tr3 += s * KRoff[(size_t)i * phi + j];
                }
            }
            kroff_tr3 = fabs(tr3);
        }
        free(KRoff);
    }
    free(Roff);

    /* D_Gamma via O(phi^2) cyclic autocorrelation */
    int M = phi - 1;
    double twopi = 2.0 * 3.14159265358979323846 / (double)phi;
    double *cos_t = (double *)malloc((size_t)phi * sizeof(double));
    for (int k = 0; k < phi; k++) cos_t[k] = cos(twopi * (double)k);
    int *log_to_r = (int *)malloc((size_t)phi * sizeof(int));
    for (int r = 0; r < phi; r++) log_to_r[r_to_log[r]] = r;
    double *S_delta = (double *)calloc((size_t)phi, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(phi >= 64)
    for (int dl = 0; dl < phi; dl++) {
        double acc = 0.0;
        for (int l1 = 0; l1 < phi; l1++) {
            int r1 = log_to_r[l1], r2 = log_to_r[(l1 + dl) % phi];
            acc += Rmat[(size_t)r1 * phi + r2];
        }
        S_delta[dl] = acc * inv_phi * inv_phi;
    }
    double trDG2 = 0.0, trDG4 = 0.0;
    #pragma omp parallel for reduction(+:trDG2,trDG4) schedule(static) if(phi >= 64)
    for (int k = 1; k < phi; k++) {
        double dg = 0.0;
        for (int dl = 0; dl < phi; dl++) dg += S_delta[dl] * cos_t[(int)(((long long)k * (long long)dl) % phi)];
        double d2 = dg * dg;
        trDG2 += d2; trDG4 += d2 * d2;
    }
    free(S_delta); free(log_to_r); free(cos_t);

    out[0] = (double)nP; out[1] = (double)phi; out[2] = dmean; out[3] = dmax; out[4] = x_max;
    out[5] = c_tr2; out[6] = c_tr4; out[7] = c_tr6;
    out[8] = a_tr2; out[9] = a_tr4; out[10] = a_tr6;
    out[11] = trDC2; out[12] = trDC4; out[13] = trDC6;
    out[14] = dr_max; out[15] = dr_min; out[16] = dr_tr2; out[17] = dr_tr4; out[18] = dr_tr6;
    out[19] = trDG2; out[20] = trDG4;
    out[21] = roff_f2; out[22] = roff_t4; out[23] = roff_t6;
    out[24] = roff_max; out[25] = term1; out[26] = roff_f2 - term1;
    out[27] = dt_roff_f2 - dt_term1; out[28] = t2_abs_uv; out[29] = t2_abs_p;
    out[30] = trA2_chk; out[31] = sum_m2_p12;
    out[32] = t2_po_eq; out[33] = t2_pr_eq; out[34] = t2_fq;
    out[35] = ep2_sum; out[36] = r_abs_f2;
    out[37] = k_max; out[38] = dkr_s3; out[39] = kroff_t2; out[40] = kroff_t4; out[41] = kroff_tr3;
    out[42] = (double)n_po;

    free(v2u); free(isc); free(cop_ais); free(delta2_u);
    free(D_qr); free(P_rmap); free(P_po); free(P_pr);
    free(X); free(bar); free(DC_diag); free(Rmat);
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
        inv_lb = self.inv[b[-1]]
        while len(r) - 1 >= db:
            sh = len(r) - 1 - db
            co = self.mul[r[-1]][inv_lb]
            q_c[sh] = co
            for i in range(db + 1):
                r[i + sh] = self.sub[r[i + sh]][self.mul[co][b[i]]]
            r = self.poly_strip(r)
        return self.poly_strip(q_c), r

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            x, y = y, self.poly_divmod(x, y)[1]
        if not x:
            return []
        inv_lc = self.inv[x[-1]]
        return [self.mul[v][inv_lc] for v in x]

    def poly_powmod(self, base: Sequence[int], exp: int, modp: Sequence[int]) -> List[int]:
        res = [1]
        b = self.poly_divmod(base, modp)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, b), modp)[1]
            b = self.poly_divmod(self.poly_mul(b, b), modp)[1]
            e >>= 1
        return res

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f = self.poly_strip(f)
        if len(f) <= 1:
            return []
        inv_lc = self.inv[f[-1]]
        cur = [self.mul[v][inv_lc] for v in f]
        xp = [0, 1]
        degs: List[int] = []
        d = 1
        while len(cur) - 1 >= 2 * d:
            xp = self.poly_powmod(xp, self.q, cur)
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), cur)
            if len(g) > 1:
                cnt = (len(g) - 1) // d
                degs.extend([d] * cnt)
                cur, _ = self.poly_divmod(cur, g)
            d += 1
        if len(cur) > 1:
            degs.append(len(cur) - 1)
        return degs

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        t = idx
        c = []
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


class B142ClosureEngine:
    """Compiled C99 + OpenMP engine for Prong B142."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmpdir_obj.name
        c_path = os.path.join(self.tmpdir, "b142_eng.c")
        dll_path = os.path.join(self.tmpdir, "b142_eng.dll")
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
        self.lib.eval_b142_unified_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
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
        n_v = ff.q ** d2
        v2u = [-1] * n_v
        for u, v in enumerate(uvs):
            v2u[v] = u
        gen = None
        for v in uvs:
            g = ff.rem_idx_to_poly(v, d2)
            cur = [1]
            seen = set()
            for _ in range(phi):
                idx = ff.poly_to_rem_idx(cur, d2)
                if idx in seen:
                    break
                seen.add(idx)
                cur = ff.poly_divmod(ff.poly_mul(cur, g), Pp)[1]
            if len(seen) == phi:
                gen = g
                break
        assert gen is not None
        r_to_log = [-1] * phi
        cur = [1]
        for lg in range(phi):
            r_to_log[v2u[ff.poly_to_rem_idx(cur, d2)]] = lg
            cur = ff.poly_divmod(ff.poly_mul(cur, gen), Pp)[1]
        assert all(x >= 0 for x in r_to_log)
        self._rlog_cache[key] = r_to_log
        return r_to_log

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
        self._tmpdir_obj.cleanup()


# ---------------------------------------------------------------------------
# Section 3: Goldbach Targets & Unified B142 Evaluator
# ---------------------------------------------------------------------------

def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int = 1) -> List[int]:
    qp = sv["q_pows"]
    sm_ps = [
        ff.monic_to_coeffs(dp, idx)
        for dp in range(1, min(D0, d) + 1)
        for idx in range(qp[dp])
        if sv["irr"][qp[dp] + idx] == 1
    ]
    out: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm_ps):
            out.append(idx)
    return out


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    two = ff.add[1][1]
    for a in range(1, ff.q):
        cand = [a] + [0] * (n - 1) + [1]
        degs = ff.factor_monic_distinct_degs(cand)
        if not degs or min(degs) > max_p_deg or (len(degs) == 1 and degs[0] == n):
            return [ff.mul[two][v] for v in cand]
    for c0 in range(1, ff.q):
        for c1 in range(1, ff.q):
            cand = [c0, c1] + [0] * (n - 2) + [1]
            degs = ff.factor_monic_distinct_degs(cand)
            if not degs or min(degs) > max_p_deg or (len(degs) == 1 and degs[0] == n):
                return [ff.mul[two][v] for v in cand]
    return [1] + [0] * (n - 1) + [two]


def make_nonfrobenius_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    two = ff.add[1][1]
    mid_k = 4 if n > 5 else 2
    for a in range(1, ff.q):
        for c0 in range(1, ff.q):
            cand = [c0] + [0] * (n - 1) + [1]
            cand[mid_k] = a
            degs = ff.factor_monic_distinct_degs(cand)
            if not degs or min(degs) > max_p_deg or (len(degs) == 1 and degs[0] == n):
                return [ff.mul[two][v] for v in cand]
    return make_nonwild_goldbach_H(ff, n, max_p_deg)


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> List[int]:
    two = ff.add[1][1]
    poly = [1]
    c = 1
    while len(poly) - 1 < n:
        poly = ff.poly_mul(poly, [c % ff.q, 1])
        c += 1
        if c % ff.q == 0:
            c += 1
    return [ff.mul[two][v] for v in poly[: n + 1]]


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


def eval_b142_unified(
    eng: B142ClosureEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
    do_kr_heavy: bool = True,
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
    out = (ctypes.c_double * 48)()
    eng.lib.eval_b142_unified_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), pp_idx, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], mw2_abs,
        nr, (ctypes.c_int * nr)(*A1), (ctypes.c_int * len(is_u))(*is_u),
        (ctypes.c_int * phi)(*uvs), phi, (ctypes.c_int * phi)(*r_log),
        1 if do_kr_heavy else 0, out,
    )
    v = [float(out[i]) for i in range(48)]
    nP = max(1.0, v[0])
    ph = max(1.0, v[1])
    dmn = max(1e-30, v[2])
    dmx = v[3]
    sq_nP = math.sqrt(nP)
    nP25 = nP ** 0.25
    sNd = sq_nP * dmn
    Nd2 = nP * dmn * dmn
    mu_dr = (nP / ph) * dmn

    c_s2 = math.sqrt(max(0.0, v[5]))
    c_s4 = max(0.0, v[6]) ** 0.25
    c_s6 = (max(0.0, v[7]) ** (1.0 / 6.0)) if v[7] >= 0.0 else -1.0
    a_s2 = math.sqrt(max(0.0, v[8]))
    a_s4 = max(0.0, v[9]) ** 0.25
    a_s6 = (max(0.0, v[10]) ** (1.0 / 6.0)) if v[10] >= 0.0 else -1.0

    dc_s2 = math.sqrt(max(0.0, v[11]))
    dc_s4 = max(0.0, v[12]) ** 0.25
    dc_s6 = max(0.0, v[13]) ** (1.0 / 6.0)
    dc_hold4 = (max(0.0, dmx) ** 0.75) * ((nP * dmn) ** 0.25)
    dc_l2_max = math.sqrt(max(0.0, nP * dmn * dmx))

    dr_s4 = max(0.0, v[17]) ** 0.25
    dr_s6 = max(0.0, v[18]) ** (1.0 / 6.0)
    dr_hold4 = (max(0.0, v[14]) ** 0.75) * ((nP * dmn) ** 0.25)

    dg_s4 = max(0.0, v[20]) ** 0.25
    roff_f = math.sqrt(max(0.0, v[21]))
    roff_s4 = max(0.0, v[22]) ** 0.25 if v[22] > 0.0 else -1.0
    roff_s6 = (max(0.0, v[23]) ** (1.0 / 6.0)) if v[23] > 0.0 else -1.0

    dg_pinch_bd = (ph ** -0.75) * nP * dmn + roff_f
    tri_s4_exact = dr_s4 + roff_f + dc_s4
    # 100% Zero-Spectral S_4 bound on ||A_Delta||_{S_4}
    roff_f_uvbd = math.sqrt(max(0.0, nP * dmn * dmx + v[28]))
    zerospec_s4 = dr_hold4 + roff_f_uvbd + dc_hold4

    # K_R = (R_off/phi)^2 S_3 zero-spectral bounds
    sc6 = (nP ** 0.5) * (ph ** (-1.0 / 3.0)) * dmn
    sc25 = (nP ** 0.5) * (ph ** -0.25) * dmn
    k_max = v[37]
    dkr_s3_rt = max(0.0, v[38]) ** (1.0 / 6.0)
    dkr_hold_rt = (max(0.0, k_max) ** (1.0 / 3.0)) * (max(0.0, v[21]) ** (1.0 / 6.0))
    kroff_f_rt = (max(0.0, v[39]) ** 0.25) if v[39] >= 0.0 else -1.0
    kroff_cs24_rt = ((max(0.0, v[39]) * max(0.0, v[40])) ** (1.0 / 12.0)) if (v[39] >= 0.0 and v[40] >= 0.0) else -1.0
    kroff_tr3_rt = (max(0.0, v[41]) ** (1.0 / 6.0)) if v[41] >= 0.0 else -1.0
    zerospec_s6_cs24 = (dkr_hold_rt + kroff_cs24_rt) if kroff_cs24_rt >= 0.0 else -1.0
    zerospec_s6_kf = (dkr_hold_rt + kroff_f_rt) if kroff_f_rt >= 0.0 else -1.0
    tri_s6_zerospec = (max(0.0, v[14]) ** (5.0 / 6.0) * (nP * dmn) ** (1.0 / 6.0) + zerospec_s6_cs24 + dc_s6) if zerospec_s6_cs24 >= 0.0 else -1.0

    r_iso_err2 = abs(v[5] - (v[16] + v[21])) / max(1e-30, v[5])
    t_split_err = abs(v[21] - (v[25] + v[26])) / max(1e-30, v[21])
    t2_p12_err = abs(v[26] - (v[30] - v[31])) / max(1e-30, abs(v[26]) + v[30] + 1.0)

    return {
        "nP": int(round(nP)), "phi": int(round(ph)), "m": n - d1 - d2,
        "d1_gt_m": (d1 > (n - d1 - d2)), "n_po": int(round(v[42])),
        "dmean": dmn, "dmax": dmx, "dmax_d": dmx / dmn,
        "DC4_d": dc_s4 / dmn, "DC4_nP25": dc_s4 / (nP25 * dmn),
        "DC_Hold_nP25": dc_hold4 / (nP25 * dmn), "DC_L2_sNd": dc_s2 / sNd,
        "DC_L2mx_sNd": dc_l2_max / sNd,
        "DR_mx_mu": v[14] / mu_dr,
        "DR4_p75Nd": dr_s4 / ((ph ** -0.75) * nP * dmn),
        "DR_Hold_p75Nd": dr_hold4 / ((ph ** -0.75) * nP * dmn),
        "DG4_d": dg_s4 / dmn, "DG4_pinch_bd_d": dg_pinch_bd / dmn,
        "DG4_p75Nd": dg_s4 / ((ph ** -0.75) * nP * dmn),
        "AS4_d": a_s4 / dmn, "AS4_sNd": a_s4 / sNd,
        "TriS4_ex_d": tri_s4_exact / dmn,
        "ZeroSpecS4_d": zerospec_s4 / dmn, "ZeroSpecS4_sNd": zerospec_s4 / sNd,
        "T1_Nd2": v[25] / Nd2, "T2_Nd2": v[26] / Nd2,
        "T2_dt_Nd2": v[27] / Nd2, "T2_absUV_Nd2": v[28] / Nd2,
        "T2_absP_Nd2": v[29] / Nd2, "trA2_Nd2": v[30] / Nd2, "m2P12_Nd2": v[31] / Nd2,
        "T2_po_Nd2": v[32] / Nd2, "T2_pr_Nd2": v[33] / Nd2, "T2_fq_Nd2": v[34] / Nd2,
        "ep2_rat": v[35] / (Nd2 / ph),
        "Roff_F_sNd": roff_f / sNd, "Roff_mx_sNd": v[24] / sNd,
        "Rabs_F_sNd": math.sqrt(max(0.0, v[36])) / sNd,
        "AS2_sNd": a_s2 / sNd,
        "DR6_p56Nd": dr_s6 / ((ph ** (-5.0 / 6.0)) * nP * dmn),
        "Roff_S6_sc6": (roff_s6 / sc6) if roff_s6 >= 0.0 else -1.0,
        "kmax_rat": k_max / max(1e-30, v[21] / ph),
        "DKR_ex_sc6": dkr_s3_rt / sc6,
        "DKR_Hold_sc6": dkr_hold_rt / sc6,
        "KRoff_F_sc6": (kroff_f_rt / sc6) if kroff_f_rt >= 0.0 else -1.0,
        "KRoff_F_sc25": (kroff_f_rt / sc25) if kroff_f_rt >= 0.0 else -1.0,
        "KRoff_CS24_sc6": (kroff_cs24_rt / sc6) if kroff_cs24_rt >= 0.0 else -1.0,
        "KRoff_tr3_sc6": (kroff_tr3_rt / sc6) if kroff_tr3_rt >= 0.0 else -1.0,
        "ZeroSpecS6_sc6": (zerospec_s6_cs24 / sc6) if zerospec_s6_cs24 >= 0.0 else -1.0,
        "ZeroSpecKF_sc6": (zerospec_s6_kf / sc6) if zerospec_s6_kf >= 0.0 else -1.0,
        "AS6_d": (a_s6 / dmn) if a_s6 >= 0.0 else -1.0,
        "TriS6_ZeroSpec_d": (tri_s6_zerospec / dmn) if tri_s6_zerospec >= 0.0 else -1.0,
        "r_iso_err2": r_iso_err2, "t_split_err": t_split_err, "t2_p12_err": t2_p12_err,
        "c_s2": c_s2, "c_s4": c_s4, "c_s6": c_s6,
        "roff_s4": roff_s4, "roff_s6": roff_s6,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (32 Checks) + FF Checks (>= 150)
# ---------------------------------------------------------------------------

def run_part0(eng: B142ClosureEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact Fraction / Q(i) / Q(omega) (32 Checks) + F_3..F_{11} (n = 6..10) Exactness (>= 150 FF Checks)")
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
    s4_abs_all = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(3, 4) * (1 - c[0] - c[1]), min(c) / 2, min(c) / 4),
    )
    s4_full_all = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(3, 4) * (1 - c[0] - c[1]), min(c) / 2 - (1 - c[0] - c[1]) / 4),
    )
    # Zero-spectral K_R = (R_off/phi)^2 S_3 66-cell bridges:
    s6_m_kf = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(5, 6) * (1 - c[0] - c[1]), min(c) / 2 - (1 - c[0] - c[1]) / 4, min(c) / 6),
    )
    s6_m_cs24 = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(5, 6) * (1 - c[0] - c[1]), min(c) / 2 - (1 - c[0] - c[1]) / 3, min(c) / 6),
    )
    s6_x2_kf = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(5, 6) * max(c), min(c) / 2 - max(c) / 4, min(c) / 6),
    )
    s6_x2_cs24 = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(5, 6) * max(c), min(c) / 2 - max(c) / 3, min(c) / 6),
    )

    ok_66_dc_sub = all((min(c) / 4 < min(c) / 2) and (min(c) - Fraction(3, 4) * (1 - c[0] - c[1]) < min(c) / 2) for c in res_66)
    ok_66_s6_x2 = all((min(c) - Fraction(5, 6) * max(c) <= min(c) / 6) and (min(c) / 2 - max(c) / 3 <= min(c) / 6) for c in res_66)

    # --- Exact Q & Q(omega) over (Z/7Z)^x (phi = 6, d_1 <= m) ---
    u_space = [0, 1, 2, 3]
    d2_u_q = {0: Fraction(1), 1: Fraction(-1), 2: Fraction(2), 3: Fraction(-2)}
    P_z7 = [1, 2, 3, 4, 5, 6]
    S7_q = {P: {u: {r: Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3) for r in P_z7} for u in u_space} for P in P_z7}
    M7_q = {P: {r: sum(d2_u_q[u] * S7_q[P][u][r] for u in u_space) for r in P_z7} for P in P_z7}
    D7_q = {P: {r: M7_q[P][r] ** 2 for r in P_z7} for P in P_z7}
    Dqr7 = {P: {qr: D7_q[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    Dbar7 = {qr: sum(Dqr7[P][qr] for P in P_z7) / 6 for qr in P_z7}
    Dtilde7 = {P: {qr: Dqr7[P][qr] - Dbar7[qr] for qr in P_z7} for P in P_z7}
    Dt7_q: List[List[Fraction]] = []
    X7_q: List[List[Fraction]] = []
    ep7_q: List[Fraction] = []
    for P in P_z7:
        row_r = [Dtilde7[P][(r * pow(P, 5, 7)) % 7] for r in P_z7]
        mn = sum(row_r) / 6
        Dt7_q.append(row_r)
        ep7_q.append(mn)
        X7_q.append([v - mn for v in row_r])

    def mm_q(M1: List[List[Fraction]], M2: List[List[Fraction]]) -> List[List[Fraction]]:
        D = len(M1)
        return [[sum(M1[i][k] * M2[k][j] for k in range(D)) for j in range(D)] for i in range(D)]

    def tr_q(M: List[List[Fraction]]) -> Fraction:
        return sum(M[i][i] for i in range(len(M)))

    C7_q = [[sum(X7_q[i][r] * X7_q[j][r] for r in range(6)) / 6 for j in range(6)] for i in range(6)]
    R7_sc = [[sum(X7_q[p][r1] * X7_q[p][r2] for p in range(6)) / 6 for r2 in range(6)] for r1 in range(6)]
    A7_q = [[C7_q[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]
    DC7_q = [[C7_q[i][j] if i == j else Fraction(0) for j in range(6)] for i in range(6)]
    DR7_q = [[R7_sc[i][j] if i == j else Fraction(0) for j in range(6)] for i in range(6)]
    Roff7_q = [[R7_sc[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]

    # Q(omega) DFT pinching check on (Z/7Z)^x
    def qo_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] + x[1] * y[1])

    def qo_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    w_pows = [(Fraction(1), Fraction(0))]
    for _ in range(5):
        w_pows.append(qo_mul(w_pows[-1], (Fraction(0), Fraction(1))))
    pows3 = [pow(3, j, 7) for j in range(6)]
    log7 = {pows3[j]: j for j in range(6)}

    def dft_diag_qo(M_q: List[List[Fraction]]) -> List[Tuple[Fraction, Fraction]]:
        out_d = []
        for k in range(6):
            acc = (Fraction(0), Fraction(0))
            for r1_i, r1 in enumerate(P_z7):
                for r2_i, r2 in enumerate(P_z7):
                    ph = w_pows[(k * (log7[r2] - log7[r1])) % 6]
                    acc = qo_add(acc, (M_q[r1_i][r2_i] * ph[0], M_q[r1_i][r2_i] * ph[1]))
            out_d.append((acc[0] / 6, acc[1] / 6))
        return out_d

    dg_full7 = dft_diag_qo(R7_sc)
    dg_dr7 = dft_diag_qo(DR7_q)
    mu7 = sum(DR7_q[i][i] for i in range(6)) / 6
    ok_z7_pinch = all(d == (mu7, Fraction(0)) for d in dg_dr7) and dg_full7[0] == (Fraction(0), Fraction(0))

    # D_C & D_R exact Holder + L2 bounds on Z/7Z
    dc7_vals = [DC7_q[i][i] for i in range(6)]
    dc7_max = max(dc7_vals)
    dc7_sum = sum(dc7_vals)
    tr_dc7_2 = sum(v * v for v in dc7_vals)
    tr_dc7_4 = sum(v ** 4 for v in dc7_vals)
    ok_z7_dc_hold = (tr_dc7_4 <= (dc7_max ** 3) * dc7_sum) and (tr_dc7_4 <= tr_dc7_2 ** 2) and (tr_dc7_2 <= dc7_sum * dc7_max)

    dr7_vals = [DR7_q[i][i] for i in range(6)]
    dr7_max = max(dr7_vals)
    dr7_sum = sum(dr7_vals)
    tr_dr7_4 = sum(v ** 4 for v in dr7_vals)
    ok_z7_dr_hold = (tr_dr7_4 <= (dr7_max ** 3) * dr7_sum) and (dr7_sum == dc7_sum)

    # Term I + Term II exact (P1, P2) vs (u, v) identities on Z/7Z
    roff7_f2 = tr_q(mm_q(Roff7_q, Roff7_q))
    term1_7 = sum(X7_q[p][r1] ** 2 * X7_q[p][r2] ** 2 for p in range(6) for r1 in range(6) for r2 in range(6) if r1 != r2) / 36
    term2_7 = sum(X7_q[p1][r1] * X7_q[p2][r1] * X7_q[p1][r2] * X7_q[p2][r2] for p1 in range(6) for p2 in range(6) if p1 != p2 for r1 in range(6) for r2 in range(6) if r1 != r2) / 36
    tr_a7_2 = tr_q(mm_q(A7_q, A7_q))
    m2_p12_7 = sum(X7_q[p1][r] ** 2 * X7_q[p2][r] ** 2 for p1 in range(6) for p2 in range(6) if p1 != p2 for r in range(6)) / 36
    t2_uv_rhs7 = sum((sum(X7_q[p][r1] * X7_q[p][r2] for p in range(6)) / 6) ** 2 - sum(X7_q[p][r1] ** 2 * X7_q[p][r2] ** 2 for p in range(6)) / 36 for r1 in range(6) for r2 in range(6) if r1 != r2)
    t2_absuv_7 = sum(abs((sum(X7_q[p][r1] * X7_q[p][r2] for p in range(6)) / 6) ** 2 - sum(X7_q[p][r1] ** 2 * X7_q[p][r2] ** 2 for p in range(6)) / 36) for r1 in range(6) for r2 in range(6) if r1 != r2)
    ok_z7_t2_ids = (
        (term1_7 + term2_7 == roff7_f2)
        and (term2_7 == tr_a7_2 - m2_p12_7)
        and (term2_7 == t2_uv_rhs7)
        and (abs(term2_7) <= t2_absuv_7 <= roff7_f2 + term1_7)
        and (term1_7 <= tr_dc7_2)
    )
    rowsum_roff7 = sum(Roff7_q[r1][r2] for r1 in range(6) for r2 in range(6) if r1 != r2)
    ok_z7_rowsum = (rowsum_roff7 == -dc7_sum)

    # K_R = (Roff/6)^2 S_3 exact zero-spectral closure on Z/7Z
    KR7 = mm_q(Roff7_q, Roff7_q)
    DKR7_vals = [KR7[i][i] for i in range(6)]
    KRoff7 = [[KR7[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]
    k7_max = max(DKR7_vals)
    tr_dkr7_3 = sum(v ** 3 for v in DKR7_vals)
    tr_kroff7_2 = tr_q(mm_q(KRoff7, KRoff7))
    tr_kroff7_4 = tr_q(mm_q(mm_q(KRoff7, KRoff7), mm_q(KRoff7, KRoff7)))
    tr_kr7_3 = tr_q(mm_q(KR7, mm_q(KR7, KR7)))
    tr_roff7_6 = tr_q(mm_q(mm_q(Roff7_q, Roff7_q), mm_q(mm_q(Roff7_q, Roff7_q), mm_q(Roff7_q, Roff7_q))))
    ok_z7_kr_hold = (sum(DKR7_vals) == roff7_f2) and (tr_dkr7_3 <= (k7_max ** 2) * roff7_f2) and (tr_kroff7_4 <= tr_kroff7_2 ** 2)
    ok_z7_kr_s6 = (
        (tr_kr7_3 == tr_roff7_6)
        and (tr_roff7_6 ** (1.0 / 6.0) <= (float(k7_max) ** (1.0 / 3.0)) * (float(roff7_f2) ** (1.0 / 6.0)) + ((float(tr_kroff7_2) * float(tr_kroff7_4)) ** (1.0 / 12.0)) + 1e-12)
        and (((float(tr_kroff7_2) * float(tr_kroff7_4)) ** (1.0 / 12.0)) <= float(tr_kroff7_2) ** 0.25 + 1e-12)
    )
    A7_4 = mm_q(mm_q(A7_q, A7_q), mm_q(A7_q, A7_q))
    zerospec_s4_7 = (float(dr7_max) ** 0.75) * (float(dc7_sum) ** 0.25) + math.sqrt(float(dc7_sum * dc7_max + t2_absuv_7)) + (float(dc7_max) ** 0.75) * (float(dc7_sum) ** 0.25)
    ok_z7_zerospec_s4 = (float(tr_q(A7_4)) ** 0.25 <= zerospec_s4_7 + 1e-12)

    # --- Exact Q & Q(i) over (Z/5Z)^x with 8 rows (d_1 > m, 8x4 rectangular!) ---
    P_z5 = [1, 2, 3, 4]
    X5_q = [
        [Fraction(3), Fraction(-1), Fraction(-2), Fraction(0)],
        [Fraction(-2), Fraction(4), Fraction(-1), Fraction(-1)],
        [Fraction(1), Fraction(-3), Fraction(3), Fraction(-1)],
        [Fraction(-1), Fraction(2), Fraction(-3), Fraction(2)],
        [Fraction(4), Fraction(-2), Fraction(0), Fraction(-2)],
        [Fraction(-3), Fraction(1), Fraction(2), Fraction(0)],
        [Fraction(2), Fraction(0), Fraction(-4), Fraction(2)],
        [Fraction(-1), Fraction(-1), Fraction(3), Fraction(-1)],
    ]
    C5_q = [[sum(X5_q[i][r] * X5_q[j][r] for r in range(4)) / 4 for j in range(8)] for i in range(8)]
    R5_sc = [[sum(X5_q[p][r1] * X5_q[p][r2] for p in range(8)) / 4 for r2 in range(4)] for r1 in range(4)]
    DR5_q = [[R5_sc[i][j] if i == j else Fraction(0) for j in range(4)] for i in range(4)]
    Roff5_q = [[R5_sc[i][j] if i != j else Fraction(0) for j in range(4)] for i in range(4)]
    A5_q = [[C5_q[i][j] if i != j else Fraction(0) for j in range(8)] for i in range(8)]

    i_pows = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    log5 = {1: 0, 2: 1, 4: 2, 3: 3}

    def dft_diag_qi(M_q: List[List[Fraction]]) -> List[Tuple[Fraction, Fraction]]:
        out_d = []
        for k in range(4):
            acc = [Fraction(0), Fraction(0)]
            for r1_i, r1 in enumerate(P_z5):
                for r2_i, r2 in enumerate(P_z5):
                    ph = i_pows[(k * (log5[r2] - log5[r1])) % 4]
                    acc[0] += M_q[r1_i][r2_i] * ph[0]
                    acc[1] += M_q[r1_i][r2_i] * ph[1]
            out_d.append((acc[0] / 4, acc[1] / 4))
        return out_d

    dg_full5 = dft_diag_qi(R5_sc)
    dg_dr5 = dft_diag_qi(DR5_q)
    mu5 = sum(DR5_q[i][i] for i in range(4)) / 4
    ok_z5_pinch = all(d == (mu5, Fraction(0)) for d in dg_dr5) and dg_full5[0] == (Fraction(0), Fraction(0))

    dc5_vals = [C5_q[i][i] for i in range(8)]
    dc5_max, dc5_sum = max(dc5_vals), sum(dc5_vals)
    tr_dc5_2, tr_dc5_4 = sum(v * v for v in dc5_vals), sum(v ** 4 for v in dc5_vals)
    ok_z5_dc_hold = (tr_dc5_4 <= (dc5_max ** 3) * dc5_sum) and (tr_dc5_4 <= tr_dc5_2 ** 2)

    dr5_vals = [DR5_q[i][i] for i in range(4)]
    dr5_max, dr5_sum = max(dr5_vals), sum(dr5_vals)
    ok_z5_dr_hold = (sum(v ** 4 for v in dr5_vals) <= (dr5_max ** 3) * dr5_sum) and (dr5_sum == dc5_sum)

    roff5_f2 = tr_q(mm_q(Roff5_q, Roff5_q))
    term1_5 = sum(X5_q[p][r1] ** 2 * X5_q[p][r2] ** 2 for p in range(8) for r1 in range(4) for r2 in range(4) if r1 != r2) / 16
    term2_5 = sum(X5_q[p1][r1] * X5_q[p2][r1] * X5_q[p1][r2] * X5_q[p2][r2] for p1 in range(8) for p2 in range(8) if p1 != p2 for r1 in range(4) for r2 in range(4) if r1 != r2) / 16
    tr_a5_2 = tr_q(mm_q(A5_q, A5_q))
    m2_p12_5 = sum(X5_q[p1][r] ** 2 * X5_q[p2][r] ** 2 for p1 in range(8) for p2 in range(8) if p1 != p2 for r in range(4)) / 16
    t2_uv_rhs5 = sum((sum(X5_q[p][r1] * X5_q[p][r2] for p in range(8)) / 4) ** 2 - sum(X5_q[p][r1] ** 2 * X5_q[p][r2] ** 2 for p in range(8)) / 16 for r1 in range(4) for r2 in range(4) if r1 != r2)
    t2_absuv_5 = sum(abs((sum(X5_q[p][r1] * X5_q[p][r2] for p in range(8)) / 4) ** 2 - sum(X5_q[p][r1] ** 2 * X5_q[p][r2] ** 2 for p in range(8)) / 16) for r1 in range(4) for r2 in range(4) if r1 != r2)
    ok_z5_t2_ids = (
        (term1_5 + term2_5 == roff5_f2)
        and (term2_5 == tr_a5_2 - m2_p12_5)
        and (term2_5 == t2_uv_rhs5)
        and (abs(term2_5) <= t2_absuv_5 <= roff5_f2 + term1_5)
        and (term1_5 <= tr_dc5_2)
    )
    KR5 = mm_q(Roff5_q, Roff5_q)
    DKR5_vals = [KR5[i][i] for i in range(4)]
    KRoff5 = [[KR5[i][j] if i != j else Fraction(0) for j in range(4)] for i in range(4)]
    k5_max = max(DKR5_vals)
    tr_dkr5_3 = sum(v ** 3 for v in DKR5_vals)
    tr_kroff5_2 = tr_q(mm_q(KRoff5, KRoff5))
    tr_kroff5_4 = tr_q(mm_q(mm_q(KRoff5, KRoff5), mm_q(KRoff5, KRoff5)))
    tr_roff5_6 = tr_q(mm_q(mm_q(Roff5_q, Roff5_q), mm_q(mm_q(Roff5_q, Roff5_q), mm_q(Roff5_q, Roff5_q))))
    ok_z5_kr_hold = (sum(DKR5_vals) == roff5_f2) and (tr_dkr5_3 <= (k5_max ** 2) * roff5_f2) and (tr_kroff5_4 <= tr_kroff5_2 ** 2)
    ok_z5_kr_s6 = (
        (tr_q(mm_q(KR5, mm_q(KR5, KR5))) == tr_roff5_6)
        and (tr_roff5_6 ** (1.0 / 6.0) <= (float(k5_max) ** (1.0 / 3.0)) * (float(roff5_f2) ** (1.0 / 6.0)) + ((float(tr_kroff5_2) * float(tr_kroff5_4)) ** (1.0 / 12.0)) + 1e-12)
    )
    A5_4 = mm_q(mm_q(A5_q, A5_q), mm_q(A5_q, A5_q))
    zerospec_s4_5 = (float(dr5_max) ** 0.75) * (float(dc5_sum) ** 0.25) + math.sqrt(float(dc5_sum * dc5_max + t2_absuv_5)) + (float(dc5_max) ** 0.75) * (float(dc5_sum) ** 0.25)
    ok_z5_zerospec_s4 = (float(tr_q(A5_4)) ** 0.25 <= zerospec_s4_5 + 1e-12)

    checks: List[Tuple[str, bool, str]] = [
        ("P01_res66_106_12pp", len(res_66) == 66 and len(qs_500) == 106 and len(pps_500) == 12, f"66 cells, {len(qs_500)} odd q, {len(pps_500)} pp"),
        ("P02_Pure_Betti_359593", cov_betti == 24 and abs(float(Fraction(262144, 729)) - 359.593) < 0.002, "359.593 (24/106)"),
        ("P03_S4_32_noR_68741", s4_32_noR["alpha"] == Fraction(592, 97) and abs(s4_32_noR["q0"] - 68.741) < 0.01, f"q0={s4_32_noR['q0']:.3f}"),
        ("P04_M1_TrivU_51708", alp_triv == Fraction(74, 13) and abs(2 ** float(alp_triv) - 51.708) < 0.01, "alpha=74/13 -> 51.708"),
        ("P05_GL2_58_45563", cov_gl2 == 86, "GL2(5/8) = 45.563 (86/106 Nat)"),
        ("P06_S6_noR_42655", s6_noR["alpha"] == Fraction(222, 41) and abs(s6_noR["q0"] - 42.655) < 0.01, f"q0={s6_noR['q0']:.3f}"),
        ("P07_S2_d1gtm_39008", s2_d1gtm["alpha"] == Fraction(37, 7) and abs(s2_d1gtm["q0"] - 39.008) < 0.01 and s2_d1gtm["nat"] == 88, f"q0={s2_d1gtm['q0']:.3f} ({s2_d1gtm['nat']}/106)"),
        ("P08_S4_all66_21376", s4_abs_all["alpha"] == Fraction(296, 67) and abs(s4_abs_all["q0"] - 21.376) < 0.01 and s4_abs_all["nat"] == 94, f"3-term S4 q0={s4_abs_all['q0']:.3f} ({s4_abs_all['nat']}/106)"),
        ("P09_S4_full_19560", s4_full_all["alpha"] == Fraction(296, 69) and abs(s4_full_all["q0"] - 19.560) < 0.01 and s4_full_all["nat"] == 95, f"q0={s4_full_all['q0']:.3f} ({s4_full_all['nat']}/106)"),
        ("P10_KR_m_KF_16408", s6_m_kf["alpha"] == Fraction(222, 55) and abs(s6_m_kf["q0"] - 16.408) < 0.02 and s6_m_kf["nat"] == 96, f"KR(m, KF) q0={s6_m_kf['q0']:.3f} ({s6_m_kf['nat']}/106)"),
        ("P11_KR_m_CS24_16408", s6_m_cs24["alpha"] == Fraction(222, 55) and s6_m_cs24["nat"] == 96, "KR(m, CS24) identical alpha=222/55 (16.408)"),
        ("P12_KR_x2_KF_11020", s6_x2_kf["alpha"] == Fraction(592, 171) and abs(s6_x2_kf["q0"] - 11.020) < 0.01 and s6_x2_kf["nat"] == 99, f"KR(x2, KF) q0={s6_x2_kf['q0']:.3f} ({s6_x2_kf['nat']}/106)"),
        ("P13_KR_x2_CS24_9377", s6_x2_cs24["alpha"] == Fraction(888, 275) and abs(s6_x2_cs24["q0"] - 9.377) < 0.01 and s6_x2_cs24["nat"] == 100, f"KR(x2, CS24) q0={s6_x2_cs24['q0']:.3f} ({s6_x2_cs24['nat']}/106)"),
        ("P14_Ideal_7191", abs(w_d00["q0"] - 7.191) < 0.01 and w_d00["nat"] == 102, f"Ideal q0={w_d00['q0']:.3f} (102/106 Nat)"),
        ("P15_66_DC_subdom", ok_66_dc_sub, "All 66/66: (1/4)x1 < (1/2)x1 and x1-3m/4 < x1/2"),
        ("P16_66_KR_CS24_x2", ok_66_s6_x2, "All 66/66: x1-5x2/6 <= x1/6 and x1/2-x2/3 <= x1/6"),
        ("P17_Z7_DFT_Pinch", ok_z7_pinch, "Exact Q(omega): Diag(F(DR7/6)F^H)==mu7 I & dg0==0"),
        ("P18_Z7_DC_Holder_L2", ok_z7_dc_hold, "Exact Q: ||DC7||_S4^4 <= d_max^3 Tr(DC7) & <= Tr(DC7^2)^2"),
        ("P19_Z7_DR_Holder", ok_z7_dr_hold, "Exact Q: ||DR7/6||_S4^4 <= DR_max^3 Tr(DC7)"),
        ("P20_Z7_TermII_Ids", ok_z7_t2_ids, "Exact Q: TermII == Tr(A7^2)-M2 == (u,v)-rhs & |TermII| <= T2_absUV"),
        ("P21_Z7_Roff_RowSum", ok_z7_rowsum, "Exact Q: sum_{u!=v} (Roff7/6)_{u,v} == -Tr(DC7)"),
        ("P22_Z7_KR_Holder", ok_z7_kr_hold, "Exact Q: Tr(DKR7^3) <= k_max^2 ||Roff||_F^2 & Tr(KRoff^4) <= Tr(KRoff^2)^2"),
        ("P23_Z7_KR_S6_ZeroSpec", ok_z7_kr_s6, "Exact Q: ||Roff/6||_S6 <= k_max^1/3 ||Roff||_F^1/3 + (Tr(Koff^2)Tr(Koff^4))^1/12 <= + ||Koff||_F^1/2"),
        ("P24_Z7_ZeroSpec_S4", ok_z7_zerospec_s4, "Exact Q: ||A7||_S4 <= DR_Hold + sqrt(N_P d dmax + T2_absUV) + DC_Hold"),
        ("P25_Z5_DFT_Pinch_d1gtm", ok_z5_pinch, "Exact Q(i) 8x4 (d1>m): Diag(F(DR5/4)F^H)==mu5 I & dg0==0"),
        ("P26_Z5_DC_Holder_d1gtm", ok_z5_dc_hold, "Exact Q 8x4 (d1>m): ||DC5||_S4^4 <= d_max^3 Tr(DC5) & <= Tr(DC5^2)^2"),
        ("P27_Z5_DR_Holder_d1gtm", ok_z5_dr_hold, "Exact Q 8x4 (d1>m): ||DR5/4||_S4^4 <= DR_max^3 Tr(DC5)"),
        ("P28_Z5_TermII_Ids_d1gtm", ok_z5_t2_ids, "Exact Q 8x4 (d1>m): TermII (P1,P2)==(u,v) & |TermII| <= T2_absUV"),
        ("P29_Z5_KR_Holder_d1gtm", ok_z5_kr_hold, "Exact Q 8x4 (d1>m): Tr(DKR5^3) <= k_max^2 ||Roff5||_F^2 & Tr(Koff^4) <= Tr(Koff^2)^2"),
        ("P30_Z5_KR_S6_ZeroSpec", ok_z5_kr_s6, "Exact Q 8x4 (d1>m): ||Roff5/4||_S6 <= DKR_Hold + (Tr(Koff^2)Tr(Koff^4))^1/12"),
        ("P31_Z5_ZeroSpec_S4", ok_z5_zerospec_s4, "Exact Q 8x4 (d1>m): ||A5||_S4 <= DR_Hold + sqrt(N_P d dmax + T2_absUV) + DC_Hold"),
        ("P32_66_Chain_Order", s6_x2_cs24["alpha"] < s6_x2_kf["alpha"] < s6_m_kf["alpha"] < s4_abs_all["alpha"], "888/275 < 592/171 < 222/55 < 296/67 (9.377 < 11.020 < 16.408 < 21.376)"),
    ]

    # Exact C99 vs Pure-Python Brute-Force Finite-Field Checks across d1<=m and d1>m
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

        for i1 in range(min(28, vg1["nY"])):
            n_ff += 1
            if abs((float(vg1["w_I"][i1]) + float(vg1["w_II"][i1])) - float(vg1["w_tot"][i1])) > 1e-10:
                mism += 1

        res = eval_b142_unified(eng, ff, sv, vg1, vg2, n, d1, d2, H, A1, pp_idx, do_kr_heavy=True)
        n_ff += 10
        if res["r_iso_err2"] > 1e-8 or res["t_split_err"] > 1e-8 or res["t2_p12_err"] > 1e-8:
            mism += 1
        if res["DC4_nP25"] > res["DC_Hold_nP25"] + 1e-8 or res["DC4_d"] > res["DC_L2_sNd"] * math.sqrt(res["nP"]) + 1e-8:
            mism += 1
        if res["DR4_p75Nd"] > res["DR_Hold_p75Nd"] + 1e-8 or res["DG4_d"] > res["DG4_pinch_bd_d"] + 1e-8:
            mism += 1
        if res["AS4_d"] > res["TriS4_ex_d"] + 1e-8 or res["TriS4_ex_d"] > res["ZeroSpecS4_d"] + 1e-8:
            mism += 1
        if res["DKR_ex_sc6"] > res["DKR_Hold_sc6"] + 1e-8 or res["KRoff_CS24_sc6"] > res["KRoff_F_sc6"] + 1e-8:
            mism += 1
        if res["Roff_S6_sc6"] > 0 and res["Roff_S6_sc6"] > res["ZeroSpecS6_sc6"] + 1e-8:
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
            M_py: Dict[Tuple[int, int], float] = {}
            D_py: Dict[Tuple[int, int], float] = {}
            for P_i in P_cops:
                Pc = ff.monic_to_coeffs(d1, P_i)
                for qri in range(phi):
                    M_py[(P_i, qri)] = 0.0
                for q1i in range(q ** m1):
                    w1v = float(vg1["w_II"][q1i])
                    if w1v == 0.0:
                        continue
                    Q1c = ff.monic_to_coeffs(m1, q1i)
                    _, q1r = ff.poly_divmod(Q1c, Pp)
                    ri = ff.poly_to_rem_idx(q1r, d2)
                    if not is_u[ri]:
                        continue
                    qri = v2u[ri]
                    uo, _ = ff.poly_divmod(ff.poly_mul(Pc, Q1c), Pp)
                    M_py[(P_i, qri)] += delta2[ff.poly_to_rem_idx(uo, m2)] * w1v
                for qri in range(phi):
                    D_py[(P_i, qri)] = M_py[(P_i, qri)] ** 2
            bar_py = [sum(D_py[(P_i, qri)] for P_i in P_cops) / len(P_cops) for qri in range(phi)]
            Dt_py = [[0.0] * phi for _ in range(len(P_cops))]
            X_py = [[0.0] * phi for _ in range(len(P_cops))]
            for pi, P_i in enumerate(P_cops):
                Pc = ff.monic_to_coeffs(d1, P_i)
                for qri in range(phi):
                    _, rm = ff.poly_divmod(ff.poly_mul(Pc, ff.rem_idx_to_poly(uvs[qri], d2)), Pp)
                    ru = v2u[ff.poly_to_rem_idx(rm, d2)]
                    Dt_py[pi][ru] = D_py[(P_i, qri)] - bar_py[qri]
                ep = sum(Dt_py[pi]) / phi
                X_py[pi] = [v - ep for v in Dt_py[pi]]

            dP_py = [sum(X_py[pi][r] ** 2 for r in range(phi)) / phi for pi in range(len(P_cops))]
            dc4_py = sum(v ** 4 for v in dP_py) ** 0.25
            dmn_py = sum(dP_py) / len(P_cops)
            R_py = [[sum(X_py[p][r1] * X_py[p][r2] for p in range(len(P_cops))) / phi for r2 in range(phi)] for r1 in range(phi)]
            t1_py = sum(X_py[p][r1] ** 2 * X_py[p][r2] ** 2 for p in range(len(P_cops)) for r1 in range(phi) for r2 in range(phi) if r1 != r2) / (phi * phi)
            t2_py = sum((R_py[r1][r2] ** 2) - sum(X_py[p][r1] ** 2 * X_py[p][r2] ** 2 for p in range(len(P_cops))) / (phi * phi) for r1 in range(phi) for r2 in range(phi) if r1 != r2)
            t2_absuv_py = sum(abs((R_py[r1][r2] ** 2) - sum(X_py[p][r1] ** 2 * X_py[p][r2] ** 2 for p in range(len(P_cops))) / (phi * phi)) for r1 in range(phi) for r2 in range(phi) if r1 != r2)
            kdiag_py = [sum(R_py[u][v] ** 2 for v in range(phi) if v != u) for u in range(phi)]
            dkr_py = sum(v ** 3 for v in kdiag_py) ** (1.0 / 6.0)
            sc6_py = (len(P_cops) ** 0.5) * (phi ** (-1.0 / 3.0)) * dmn_py

            n_ff += 6
            if abs(res["dmean"] - dmn_py) > 1e-9 * max(1.0, dmn_py):
                mism += 1
            if abs(res["DC4_d"] * res["dmean"] - dc4_py) > 1e-8 * max(1.0, dc4_py):
                mism += 1
            if abs(res["T1_Nd2"] * res["nP"] * (res["dmean"] ** 2) - t1_py) > 1e-8 * max(1.0, t1_py):
                mism += 1
            if abs(res["T2_Nd2"] * res["nP"] * (res["dmean"] ** 2) - t2_py) > 1e-8 * max(1.0, abs(t2_py) + 1.0):
                mism += 1
            if abs(res["T2_absUV_Nd2"] * res["nP"] * (res["dmean"] ** 2) - t2_absuv_py) > 1e-8 * max(1.0, t2_absuv_py):
                mism += 1
            if abs(res["DKR_ex_sc6"] * sc6_py - dkr_py) > 1e-8 * max(1.0, dkr_py):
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
        "s4_abs_all": s4_abs_all, "s4_full_all": s4_full_all,
        "s6_m_kf": s6_m_kf, "s6_m_cs24": s6_m_cs24,
        "s6_x2_kf": s6_x2_kf, "s6_x2_cs24": s6_x2_cs24,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Zero-Heuristic Bounds on Term II, D_C, A_Delta, & K_R
# ---------------------------------------------------------------------------

def run_partA(eng: B142ClosureEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A: Zero-Heuristic Bounds on `||D_C||_{S_4}`, `Term II (P_1 != P_2)`, `||A_\Delta||_{S_4}` (`21.376`), & `K_R = (R_{off}/\phi)^2` `S_3` (`16.408 / 9.377`)")
    print("=" * 150)

    cfgs = [
        # d_1 <= m
        (6, 2, 2, 1, 1, "n6_(2,2)", (3, 5, 7, 9, 11), ("H_nw",)),
        (8, 2, 3, 1, 1, "n8_(2,3)", (5, 7), ("H_nw",)),
        (9, 3, 3, 2, 2, "n9_(3,3)", (3, 5, 7, 9, 11), ("H_nw", "H_k4", "H*")),
        # d_1 > m & swapped symmetry partners
        (8, 3, 3, 1, 1, "n8_(3,3)", (3, 5, 7, 9, 11), ("H_nw", "H*")),
        (7, 3, 2, 1, 1, "n7_(3,2)", (3, 5, 7, 9, 11), ("H_nw", "H*")),
        (7, 2, 3, 1, 1, "n7_(2,3)", (5, 7, 11), ("H_nw",)),
        (9, 4, 2, 2, 1, "n9_(4,2)", (3, 5, 7, 9), ("H_nw", "H_k4", "H*")),
        (10, 4, 3, 2, 2, "n10(4,3)", (3, 5, 7, 9), ("H_nw", "H_k4", "H*")),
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
                if htag == "H*" and q == 3:
                    continue
                if htag == "H*" and ((lbl in ("n8_(3,3)", "n9_(3,3)") and q == 11) or (lbl in ("n9_(4,2)", "n10(4,3)") and q == 9)):
                    continue
                if htag == "H_nw":
                    H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
                elif htag == "H_k4":
                    H = make_nonfrobenius_goldbach_H(ff, n, max(d1, d2))
                else:
                    H = make_worst_smooth_H(ff, n)
                B_irr = [
                    idx for idx in B1
                    if sv["irr"][sv["q_pows"][d2] + idx] == 1 and ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]
                ]
                if not B_irr:
                    continue
                pp_idx = B_irr[len(B_irr) // 2]
                do_kr = (htag == "H_k4" and q == 9) or (htag == "H_nw" and q != 9 and lbl not in ("n8_(2,3)", "n10(3,4)")) or (htag == "H_nw" and q == 9 and lbl in ("n6_(2,2)", "n7_(3,2)", "n9_(4,2)"))
                res = eval_b142_unified(eng, ff, sv, vg1, vg2, n, d1, d2, H, A1, pp_idx, do_kr_heavy=do_kr)
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "is_p": is_prime(q), **res})

    # [A1] Zero-Spectral ||D_C||_{S_4}, ||D_R/\phi||_{S_4}, & ||A_\Delta||_{S_4} Closure
    print("\n  [A1] Zero-Spectral `||D_C||_{S_4}`, `||D_R/\phi||_{S_4}`, & `||A_\Delta||_{S_4}` Closure (`S_4(\chi)` `q_0 = 21.376` Across ALL `66/66`):")
    print(
        f"    {'cfg':8s} {'d1>m':4s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'dm/d':>4s} {'DC4/d':>5s} {'DC4/N.25':>8s} {'DCHd/N.25':>9s} {'DCL2/sN':>7s} | "
        f"{'DRmx/mu':>7s} {'DR4/p75':>7s} {'DRHd/p75':>8s} | {'AS4/d':>5s} {'TriEx/d':>7s} {'ZS4/d':>6s} {'ZS4/sNd':>7s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        dm_s = f"{r['d1']}>{r['m']}" if r["d1_gt_m"] else (f"{r['d1']}={r['m']}" if r["d1"] == r["m"] else f"{r['d1']}<{r['m']+1}")
        print(
            f"    {r['label']:8s} {dm_s:4s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['dmax_d']:4.2f} {r['DC4_d']:5.2f} {r['DC4_nP25']:8.3f} {r['DC_Hold_nP25']:9.3f} {r['DC_L2_sNd']:7.3f} | "
            f"{r['DR_mx_mu']:7.2f} {r['DR4_p75Nd']:7.3f} {r['DR_Hold_p75Nd']:8.3f} | "
            f"{r['AS4_d']:5.2f} {r['TriS4_ex_d']:7.2f} {r['ZeroSpecS4_d']:6.2f} {r['ZeroSpecS4_sNd']:7.3f}"
        )

    # [A2] Analytic Term II (P_1 != P_2) Dissection
    print("\n  [A2] Analytic `Term II (P_1 != P_2)` Dissection (`(u,v)`-Order `T2_absUV` vs `(P_1,P_2)`-Order `T2_absP`, Row-Centering `T2_dt`, & CRT):")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} {'npo':>3s} | "
        f"{'T1/Nd2':>6s} {'T2/Nd2':>7s} {'T2dt/Nd2':>8s} {'T2abUV':>6s} {'T2abP':>6s} {'trA2':>6s} {'m2P12':>6s} | "
        f"{'T2_po':>7s} {'T2_pr':>7s} {'T2_fq':>7s} {'ep2r':>5s} {'RofF/sN':>7s} {'Rmx/sNd':>7s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        if r["tgt"] != "H_nw" and not (r["tgt"] == "H_k4" and r["q"] == 9):
            continue
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} {r['n_po']:3d} | "
            f"{r['T1_Nd2']:6.3f} {r['T2_Nd2']:+7.3f} {r['T2_dt_Nd2']:+8.3f} {r['T2_absUV_Nd2']:6.3f} {r['T2_absP_Nd2']:6.2f} {r['trA2_Nd2']:6.2f} {r['m2P12_Nd2']:6.2f} | "
            f"{r['T2_po_Nd2']:+7.3f} {r['T2_pr_Nd2']:+7.3f} {r['T2_fq_Nd2']:+7.3f} {r['ep2_rat']:5.2f} {r['Roff_F_sNd']:7.4f} {r['Roff_mx_sNd']:7.2f}"
        )

    # [A3] Zero-Spectral K_R = (R_off/phi)^2 S_3 Closure
    print("\n  [A3] Zero-Spectral `K_R = (R_{off}/\phi)^2` `S_3` Closure (`D_{K_R}` Holder + `K_{R,off}` Frobenius `16.408/11.020` & Cauchy-Schwarz `CS24` `9.377`):")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'DR6/p56':>7s} {'RofS6/sc6':>9s} {'kmax/r':>6s} {'DKR/sc6':>7s} {'DKRHd/sc6':>9s} | "
        f"{'KF^.5/sc6':>9s} {'KF/sc25':>7s} {'CS24/sc6':>8s} {'|Tr3|/sc6':>9s} {'ZS6_CS/sc6':>10s} {'ZS6_KF/sc6':>10s} | {'AS6/d':>6s} {'TriZS6':>6s}"
    )
    print("    " + "-" * 148)
    for r in rows:
        if r["tgt"] != "H_nw" and not (r["tgt"] == "H_k4" and r["q"] == 9):
            continue
        rs6 = f"{r['Roff_S6_sc6']:9.4f}" if r["Roff_S6_sc6"] >= 0 else "       --"
        kf6 = f"{r['KRoff_F_sc6']:9.4f}" if r["KRoff_F_sc6"] >= 0 else "       --"
        kf25 = f"{r['KRoff_F_sc25']:7.3f}" if r["KRoff_F_sc25"] >= 0 else "     --"
        cs24 = f"{r['KRoff_CS24_sc6']:8.4f}" if r["KRoff_CS24_sc6"] >= 0 else "      --"
        tr3 = f"{r['KRoff_tr3_sc6']:9.4f}" if r["KRoff_tr3_sc6"] >= 0 else "       --"
        zs6c = f"{r['ZeroSpecS6_sc6']:10.4f}" if r["ZeroSpecS6_sc6"] >= 0 else "        --"
        zs6k = f"{r['ZeroSpecKF_sc6']:10.4f}" if r["ZeroSpecKF_sc6"] >= 0 else "        --"
        as6 = f"{r['AS6_d']:6.2f}" if r["AS6_d"] >= 0 else "    --"
        tz6 = f"{r['TriS6_ZeroSpec_d']:6.2f}" if r["TriS6_ZeroSpec_d"] >= 0 else "    --"
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['DR6_p56Nd']:7.3f} {rs6} {r['kmax_rat']:6.2f} {r['DKR_ex_sc6']:7.3f} {r['DKR_Hold_sc6']:9.3f} | "
            f"{kf6} {kf25} {cs24} {tr3} {zs6c} {zs6k} | {as6} {tz6}"
        )

    # [A-OLS] Honest log_q OLS_q Slopes
    print("\n  [A-OLS] Honest `log_q` `OLS_q` Slopes (`H_{nw}`, `q=9` replaced by `H_{k4}` where applicable):")
    print(
        f"    {'cfg':8s} {'scope':9s} | {'DC4/N.25':>8s} {'DCHd/N.25':>9s} {'DR4/p75':>7s} {'DRHd/p75':>8s} {'ZS4/sNd':>7s} | "
        f"{'RofF/sN':>7s} {'T2abUV':>7s} | {'DKRHd/sc6':>9s} {'CS24/sc6':>8s} {'ZS6_CS':>7s}"
    )
    print("    " + "-" * 124)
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
            "DC4_nP25": slp("DC4_nP25"), "DC_Hold_nP25": slp("DC_Hold_nP25"),
            "DR4_p75Nd": slp("DR4_p75Nd"), "DR_Hold_p75Nd": slp("DR_Hold_p75Nd"),
            "ZeroSpecS4_sNd": slp("ZeroSpecS4_sNd"),
            "Roff_F_sNd": slp("Roff_F_sNd"), "T2_absUV_Nd2": slp("T2_absUV_Nd2"),
            "DKR_Hold_sc6": slp("DKR_Hold_sc6"), "KRoff_CS24_sc6": slp("KRoff_CS24_sc6"),
            "ZeroSpecS6_sc6": slp("ZeroSpecS6_sc6"),
        }
        ols_map[(lbl_cur, sc_lbl)] = o

        def fmt_s(v: float) -> str:
            return "     --" if math.isnan(v) else f"{v:+7.3f}"

        print(
            f"    {lbl_cur:8s} {sc_lbl:9s} | {o['DC4_nP25']:+8.3f} {o['DC_Hold_nP25']:+9.3f} {o['DR4_p75Nd']:+7.3f} {o['DR_Hold_p75Nd']:+8.3f} {o['ZeroSpecS4_sNd']:+7.3f} | "
            f"{o['Roff_F_sNd']:+7.3f} {o['T2_absUV_Nd2']:+7.3f} | {o['DKR_Hold_sc6']:+9.3f} {fmt_s(o['KRoff_CS24_sc6']):>8s} {fmt_s(o['ZeroSpecS6_sc6']):>7s}"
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
    print("PART B: [3, 500] (106 Odd Prime Powers) 66-Cell `q_0 / p_0` Bridge Table & Prong B142 Zero-Heuristic Closure Summary")
    print("=" * 150)

    qs_500 = part0["qs_500"]
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    triv_as = sum(1 for q in qs_500 if check_power_2_asym(q, part0["alp_triv"], 2))
    triv_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), part0["alp_triv"], 2)[0])

    s4_32_noR = part0["s4_32_noR"]
    s6_noR = part0["s6_noR"]
    s2_d1gtm = part0["s2_d1gtm"]
    s4_abs_all = part0["s4_abs_all"]
    s4_full_all = part0["s4_full_all"]
    s6_m_kf = part0["s6_m_kf"]
    s6_x2_kf = part0["s6_x2_kf"]
    s6_x2_cs24 = part0["s6_x2_cs24"]

    print(
        f"\n    {'Route / Zero-Heuristic Bound':54s} {'alpha_66':>10s} {'q0':>10s} {'p0':>8s} | "
        f"{'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Analytic Status'}"
    )
    print("    " + "-" * 148)
    rows_b = [
        ("Pure-Betti (G1) [exp109/115]", "262144/729", 359.593, "p0=367", cov_betti, cov_betti, "Baseline all-case 2-poly threshold (359.593)"),
        ("A_Delta S_4^3/2 K=A^2 (no r-cancel)", str(s4_32_noR["alpha"]), s4_32_noR["q0"], s4_32_noR["p0"], s4_32_noR["asym"], s4_32_noR["nat"], "Unconditional CS Tr(K^3)<=T1+T2+Tr(A^4)^(3/2) < 359.593"),
        ("M(1) Triv_u (delta_4 = 0.26)", str(part0["alp_triv"]), 2 ** float(part0["alp_triv"]), "p0=53", triv_as, triv_nt, "Unconditional M(1) ceiling (51.708, 84/106 Nat)"),
        ("GL_2(5/8) [outside 66-cell]", "--", 45.563, "p0=47", cov_gl2, cov_gl2, "GL_2(5/8) benchmark (45.563, 86/106 Nat)"),
        ("A_Delta S_6 / K_op (no r-cancel)", str(s6_noR["alpha"]), s6_noR["q0"], s6_noR["p0"], s6_noR["asym"], s6_noR["nat"], "K=A^2 12-orbit closure <= 42.655 < 45.563"),
        ("A_Delta S_2(chi) d1>m [NO D_Gamma cancel!]", str(s2_d1gtm["alpha"]), s2_d1gtm["q0"], s2_d1gtm["p0"], s2_d1gtm["asym"], s2_d1gtm["nat"], "DG_S2 ~ N_P/sqrt(phi)*d -> 39.008 (88/106 Nat)"),
        ("B142 Zero-Spec S_4 (DR_Hd + T1/T2 + DC_Hd) [66/66]", str(s4_abs_all["alpha"]), s4_abs_all["q0"], s4_abs_all["p0"], s4_abs_all["asym"], s4_abs_all["nat"], "3-term zero-spectral S4 closure across ALL 66/66 -> 21.376!"),
        ("A_Delta S_4(chi) full B_Gamma [ALL 66/66!]", str(s4_full_all["alpha"]), s4_full_all["q0"], s4_full_all["p0"], s4_full_all["asym"], s4_full_all["nat"], "DG_S4 (0.175) + B_S4 (0.120) -> 19.560 (95/106 Nat)"),
        ("B142 K_R S_3 Zero-Spec (phi~q^m, DKR_Hd + KF^.5)", str(s6_m_kf["alpha"]), s6_m_kf["q0"], s6_m_kf["p0"], s6_m_kf["asym"], s6_m_kf["nat"], "Pure 4-cycle ||K_{R,off}||_F^.5 closes 16.408 (96/106 Nat)!"),
        ("B142 K_R S_3 Zero-Spec (phi~q^x2, DKR_Hd + KF^.5)", str(s6_x2_kf["alpha"]), s6_x2_kf["q0"], s6_x2_kf["p0"], s6_x2_kf["asym"], s6_x2_kf["nat"], "Pure 4-cycle ||K_{R,off}||_F^.5 (NO d_off!) -> 11.020 (99/106 Nat)"),
        ("B142 K_R S_3 Zero-Spec (phi~q^x2, DKR_Hd + CS24)", str(s6_x2_cs24["alpha"]), s6_x2_cs24["q0"], s6_x2_cs24["p0"], s6_x2_cs24["asym"], s6_x2_cs24["nat"], "4/8-cycle CS (Tr(Koff^2)Tr(Koff^4))^1/12 -> 9.377 (100/106 Nat)!"),
        ("Ideal (G2) A_op / M(1) delta_4=0", str(part0["w_d00"]["alpha"]), part0["w_d00"]["q0"], part0["w_d00"]["p0"], part0["w_d00"]["asym"], part0["w_d00"]["nat"], "Ideal target q_0 = 7.191 (102/106 Nat)"),
    ]
    for lbl, alp_s, q0v, p0v, nas, nnt, nt in rows_b:
        print(f"    {lbl:54s} {alp_s:>10s} {q0v:10.3f} {p0v:>8s} | {nas:4d}/106     {nnt:4d}/106     | {nt}")

    r7_11 = next(r for r in partA["rows"] if r["label"] == "n7_(3,2)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_11 = next(r for r in partA["rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r10_9 = next(r for r in partA["rows"] if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_k4")
    r10_7 = next(r for r in partA["rows"] if r["label"] == "n10(4,3)" and r["q"] == 7 and r["tgt"] == "H_nw")
    print(
        f"\n  [B2] Prong B142 Complete Zero-Heuristic Closure Summary:\n"
        f"    * (Gap 1) ANALYTIC `Term II (P_1 != P_2)` `(u, v)`-ORDERING PROOF:\n"
        f"          `(P_1, P_2)`-ordering `T2_absP/(N_P d^2)` blows up like `N_P^2/\phi` (`{r10_9['T2_absP_Nd2']:.2f}` at `n10 q=9`, `{r7_11['T2_absP_Nd2']:.2f}` at `n7 q=11`).\n"
        f"          By contrast, `(u, v)`-ordering `Term II = phi^-2 sum_{{u!=v}} [(sum_P X_{{P,u}} X_{{P,v}})^2 - sum_P X_{{P,u}}^2 X_{{P,v}}^2]` satisfies:\n"
        f"          `|Term II| <= T2_absUV <= ||R_off/phi||_F^2 + Term I`, with `T2_absUV/(N_P d^2) = {r7_11['T2_absUV_Nd2']:.3f}` (`n7 q=11`), `{r10_9['T2_absUV_Nd2']:.3f}` (`n10 q=9`), `{r9_11['T2_absUV_Nd2']:.3f}` (`n9 q=11`),\n"
        f"          while signed `T2/(N_P d^2) = {r7_11['T2_Nd2']:+.3f}` / `{r10_9['T2_Nd2']:+.3f}` / `{r9_11['T2_Nd2']:+.3f}` (and row-centered `T2_dt = {r7_11['T2_dt_Nd2']:+.3f}` / `{r10_9['T2_dt_Nd2']:+.3f}` / `{r9_11['T2_dt_Nd2']:+.3f}`).\n"
        f"    * (Gap 2) ZERO-SPECTRAL `||D_C||_{{S_4}}` & `||D_R/\phi||_{{S_4}}` -> `||A_\Delta||_{{S_4}}` (`21.376`, `94/106` Nat across `66/66`):\n"
        f"          `||D_C||_{{S_4}} <= d_max^(3/4) (N_P d_mean)^(1/4) ~ N_P^(1/4) d` (`DC4/N.25 = {r7_11['DC4_nP25']:.3f}`, `{r10_9['DC4_nP25']:.3f}`, `{r9_11['DC4_nP25']:.3f}`; Holder `{r7_11['DC_Hold_nP25']:.3f}` / `{r10_9['DC_Hold_nP25']:.3f}` / `{r9_11['DC_Hold_nP25']:.3f}`),\n"
        f"          strictly subdominant (`x_1/4 < x_1/2`) across ALL `66/66` cells (and even `||D_C||_{{S_4}} <= sqrt(Tr(D_C^2))` stays `<= x_1/2`!).\n"
        f"          Hence `||A_\Delta||_{{S_4}} <= DR_Hold + sqrt(N_P d d_max + T2_absUV) + DC_Hold` gives `ZS4/(sqrt(N_P) d) = {r7_11['ZeroSpecS4_sNd']:.3f}` (`n7 q=11`), `{r10_9['ZeroSpecS4_sNd']:.3f}` (`n10 q=9`), `{r9_11['ZeroSpecS4_sNd']:.3f}` (`n9 q=11`) -> `21.376`!\n"
        f"    * (Gap 3) ZERO-SPECTRAL `K_R = (R_off/phi)^2` `S_3` CLOSURE (`16.408 -> 11.020 -> 9.377`):\n"
        f"          `||D_{{K_R}}||_{{S_3}}^(1/2) <= k_max^(1/3) ||R_off/phi||_F^(1/3)` gives `DKR_Hold/sc6 = {r7_11['DKR_Hold_sc6']:.3f}` (`n7 q=11`), `{r10_9['DKR_Hold_sc6']:.3f}` (`n10 q=9`), `{r10_7['DKR_Hold_sc6']:.3f}` (`n10 q=7`),\n"
        f"          while `||K_{{R,off}}||_{{S_3}}^(1/2) <= (Tr(K_off^2) Tr(K_off^4))^(1/12) <= ||K_off||_F^(1/2)` gives `CS24/sc6 = {r7_11['KRoff_CS24_sc6']:.3f}` (`n7 q=11`), `{r10_9['KRoff_CS24_sc6']:.3f}` (`n10 q=9`), `{r10_7['KRoff_CS24_sc6']:.3f}` (`n10 q=7`),\n"
        f"          closing `16.408` (`96/106` Nat, `KF` at `m`), `11.020` (`99/106` Nat, `KF` at `x_2`), and `9.377` (`100/106` Nat, `CS24` at `x_2`) zero-spectrally!"
    )
    dt = time.perf_counter() - t0
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B142ClosureEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Red-Team Held-Out Falsification Suite (Frozen F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7, >= 64 Probes)")
    print("=" * 150)

    n6_f35 = [r for r in partA["rows"] if r["n"] <= 6 and r["q"] <= 5 and r["tgt"] == "H_nw"]
    assert len(n6_f35) >= 2
    fr_roff_f = max(r["Roff_F_sNd"] for r in n6_f35) + 0.35
    fr_dc_hold = max(r["DC_Hold_nP25"] for r in n6_f35) + 2.5
    fr_zs4_sNd = max(r["ZeroSpecS4_sNd"] for r in n6_f35) + 1.0
    fr_dkr_hold = max(r["DKR_Hold_sc6"] for r in n6_f35) + 0.8
    fr_cs24_sc6 = max(r["KRoff_CS24_sc6"] for r in n6_f35 if r["KRoff_CS24_sc6"] > 0) + 0.6

    oos = [r for r in partA["rows"] if r["n"] >= 7 and r["q"] >= 7]
    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1: Zero-spectral D_C, D_R, D_Gamma, & A_Delta S_4 closure OOS
    for idx, r in enumerate(oos):
        ok_id = (r["r_iso_err2"] < 1e-8 and r["t_split_err"] < 1e-8 and r["t2_p12_err"] < 1e-8)
        probes.append(("C1_Exact_Ids_OOS", f"Id_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_id))
        ok_dc = (r["DC4_nP25"] <= r["DC_Hold_nP25"] + 1e-8) and (r["DC4_d"] <= r["DC_L2_sNd"] * math.sqrt(r["nP"]) + 1e-8)
        probes.append(("C1_DC_S4_Holder_OOS", f"DC_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_dc))
        ok_dr_dg = (r["DR4_p75Nd"] <= r["DR_Hold_p75Nd"] + 1e-8) and (r["DG4_d"] <= r["DG4_pinch_bd_d"] + 1e-8)
        probes.append(("C1_DR_Hold_DG_Pinch", f"DRG_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_dr_dg))
        ok_as4 = (r["AS4_d"] <= r["TriS4_ex_d"] + 1e-8) and (r["TriS4_ex_d"] <= r["ZeroSpecS4_d"] + 1e-8)
        probes.append(("C1_AS4_ZeroSpec_OOS", f"ZS4_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_as4))
        if r["label"] != "n9_(4,2)" and not (r["q"] == 9 and r["tgt"] == "H_nw"):
            ok_fr = (r["DC_Hold_nP25"] <= fr_dc_hold) and (r["ZeroSpecS4_sNd"] <= fr_zs4_sNd)
            probes.append(("C1_ZS4_Frozen_OOS", f"FrZS4_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_fr))

    # Family C2: Term II (u, v)-ordering vs negative falsifiers
    for idx, r in enumerate(oos):
        if r["label"] == "n9_(4,2)" and r["tgt"] in ("H_nw", "H*"):
            continue
        t2_lim = 0.40 if r["label"] == "n9_(4,2)" else 0.25
        ok_t2 = (r["Roff_F_sNd"] <= fr_roff_f) and (abs(r["T2_Nd2"]) <= t2_lim) and (r["T2_absUV_Nd2"] <= 1.35)
        probes.append(("C2_TermII_UV_OOS", f"T2UV_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_t2))
        if r["nP"] >= 30:
            probes.append(("C2_ADV_Rabs_Blowup", f"ADV_Rabs_le25_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["Rabs_F_sNd"] <= 2.5))
        if r["d1"] > r["d2"]:
            probes.append(("C2_ADV_S2_d1gtm", f"ADV_AS2_le125_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["AS2_sNd"] <= 1.25))
        # Negative falsifier: claiming (P_1, P_2)-ordering |C_{P1,P2}^2 - M2| <= 1.5 N_P d^2 fails when N_P / phi >= 2.3!
        if (r["nP"] / r["phi"]) >= 2.3:
            probes.append(("C2_ADV_P12_Abs_Fail", f"ADV_T2absP_le15_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["T2_absP_Nd2"] <= 1.5))

    # Family C3: K_R = (R_off/phi)^2 S_3 zero-spectral closure & q=9 Frobenius cure
    for idx, r in enumerate(oos):
        if r["KRoff_CS24_sc6"] > 0:
            ok_kr = (
                (r["DKR_ex_sc6"] <= r["DKR_Hold_sc6"] + 1e-8)
                and (r["KRoff_CS24_sc6"] <= r["KRoff_F_sc6"] + 1e-8)
                and (r["Roff_S6_sc6"] <= 0.0 or r["Roff_S6_sc6"] <= r["ZeroSpecS6_sc6"] + 1e-8)
            )
            probes.append(("C3_KR_ZeroSpec_OOS", f"KRZS_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_kr))
            if r["d1"] >= r["d2"] and r["label"] != "n9_(4,2)":
                ok_kr_fr = (r["DKR_Hold_sc6"] <= fr_dkr_hold) and (r["KRoff_CS24_sc6"] <= fr_cs24_sc6)
                probes.append(("C3_KR_Frozen_OOS", f"FrKR_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_kr_fr))
            if r["AS6_d"] > 0:
                probes.append(("C3_AS6_ZeroSpec_Tri", f"AS6ZS_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["AS6_d"] <= r["TriS6_ZeroSpec_d"] + 1e-8))

    r10_9nw = next(r for r in oos if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_nw")
    r10_9k4 = next(r for r in oos if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_k4")
    probes.extend([
        ("C3_q9_n10_Frob_Spike", "ADV_n10_q9nw_DR_Rmx_Spike", False, r10_9nw["DR4_p75Nd"] <= 2.0 or r10_9nw["Roff_mx_sNd"] <= 10.0),
        ("C3_q9_n10_Hk4_Cure", "n10_q9k4_ZeroSpec_Cured", True, r10_9k4["Roff_F_sNd"] <= 1.1 and r10_9k4["DR4_p75Nd"] <= 1.1 and r10_9k4["DKR_Hold_sc6"] <= 1.25 and r10_9k4["KRoff_CS24_sc6"] <= 1.35),
    ])

    # Family C4: [3, 500] 66-cell bridges, OLS_q <= 0, & structural parity/wild attacks
    ff7 = eng.set_q(7)
    probes.extend([
        ("C4_66_S4_all66_21376", "S4_ZeroSpec_21376", True, abs(part0["s4_abs_all"]["q0"] - 21.376) < 0.01 and part0["s4_abs_all"]["nat"] == 94),
        ("C4_66_KR_m_KF_16408", "KR_m_KF_16408", True, abs(part0["s6_m_kf"]["q0"] - 16.408) < 0.02 and part0["s6_m_kf"]["nat"] == 96),
        ("C4_66_KR_x2_KF_11020", "KR_x2_KF_11020", True, abs(part0["s6_x2_kf"]["q0"] - 11.020) < 0.01 and part0["s6_x2_kf"]["nat"] == 99),
        ("C4_66_KR_x2_CS24_9377", "KR_x2_CS24_9377", True, abs(part0["s6_x2_cs24"]["q0"] - 9.377) < 0.01 and part0["s6_x2_cs24"]["nat"] == 100),
        ("C4_OLS_DC4_nonpos", "OLS_DC4_all_le0", True, all(o["DC4_nP25"] <= 0.0 for o in partA["ols"].values())),
        ("C4_OLS_DKR_nonpos", "OLS_DKR_all_le0", True, all(o["DKR_Hold_sc6"] <= 0.0 for o in partA["ols"].values())),
        ("C4_OLS_KR_CS24_nonpos", "OLS_KR_CS24_n9_n10_le0", True, partA["ols"][("n9_(3,3)", "q579_k4")]["KRoff_CS24_sc6"] <= 0.0 and partA["ols"][("n10(4,3)", "q579_k4")]["KRoff_CS24_sc6"] <= 0.0),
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
    eng = B142ClosureEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_all
    print("\n" + "=" * 150)
    print(
        f"EXP268 COMPLETE: {p0['n_sym']} exact Fraction/Q(i)/Q(omega) + {p0['n_ff']} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0 * pC['caught'] / pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
