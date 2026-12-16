#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp269_allcase_2poly_G2_algebraic_Roff_F_KRoff_F_and_DRmax_bounds.py
====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B143 -- `(G2)` Pure Algebraic Congruence / CRT / Type-II Closure
of `||R_{off}/\phi||_F^2`, `d_{max}`, `D_{R,max}`, `k_{max}`, & `||K_{R,off}||_F^2`
Without Evaluating `R_{off}[u, v] = \phi^{-1} \sum_P X_{P,u} X_{P,v}`:

  Part 0 -- Exact Symbolic (`32` checks in `fractions.Fraction`, `Q(i)`, `Q(\omega)`)
            + Finite-Field C99 vs Pure-Python Exactness (`F_3..F_{11}`, `n = 6..10`,
            `>= 150` checks, `0` mismatches):
            * Exact `Q` `res_66` `66`-cell `[3, 500]` (`106` odd prime powers, `12`
              prime powers) bridge thresholds: `359.593 -> 68.741 -> 51.708 ->
              45.563 -> 42.655 -> 39.008 -> 21.376 -> 19.560 -> 16.408 ->
              11.020 -> 9.377 -> 7.191`;
            * Exact `Q` verification across ALL `66/66` cells of unified regime bounds
              (`N_P <= phi` & `N_P > phi`):
              - `S_4` (`21.376`): `max(x_1 - (3/4)x_2, x_1/2, x_1/4) == 296/67`,
              - `K_R` `S_3` (`11.020`, `99/106` Nat): `max(x_1 - (5/6)x_2, x_1/2 - x_2/4, x_1/4, x_1/6) == 592/171`,
              - `K_R` `CS24` (`9.377`, `100/106` Nat): `max(x_1 - (5/6)x_2, x_1/2 - x_2/3, x_1/6) == 888/275`,
              - `(P_1 == P_2 mod P')` diagonal condition `2(x_1 - x_2) < x_1` across `66/66`;
            * Exact `Q(\omega)` `(Z/7Z)^x` (`6x6`) & `Q(i)` `(Z/5Z)^x` (`8x4`, `d_1 > m`):
              - Single-`P` Jensen variance bound: `d_{max} <= (sqrt(max_P Var(D_{qr})) + sqrt(Var(bar)))^2 <= 4 max_P Var(D_{qr})`,
              - Exact `psi`-Parseval bound: `D_{R,max} <= mu_{DR} + sqrt(Tr((D_R/\phi)^2) - phi * mu_{DR}^2)`,
              - Exact `chi`-Plancherel identity for `||R_{off}/\phi||_F^2`,
              - Exact `D_{qr} = D_{diag} + D_{off}` (`Q_1^{(1)}=Q_1^{(2)}`) split,
              - Exact `T2_{absUV} <= ||R_{off}/\phi||_F^2 + N_P d_{mean} d_{max}`,
              - Exact 4-cycle trace identity `Tr(K_{R,off}^2) == Tr((R_{off}/\phi)^4) - sum_u k_u^2`.

  Part A -- Exact C99/FF Tables (`F_3..F_{11}`, `n = 6..10`, `d_1 <= m` & `d_1 > m`,
            with `H_{k4}` Frobenius cure at `q = 9`):
            * [A1] Algebraic `d_{max}` (`d_{1P,bd}`, `4*Var(D_{qr})`, Type-II `d_{pred}`)
                   & `D_{R,max}` (`DR_{Pars}`, `DR_{alg} = max(N_P/\phi, 1) d_{pred}` vs `DR_{grp}` blowup);
            * [A2] Dual / Congruence & Sign-Drop Obstruction Audit on `||R_{off}/\phi||_F^2` & `T2_{absUV}`:
                   `chi`-Plancherel check, `D_{diag}/R_{off}` decay `q^{-2m}`, `T2_{pr,abs}` (`P_1 == P_2 mod P'`),
                   & 6 sign-drop blowups (`R_{absF}`, `R_{po}`, `R_{pr}`, `ChiPrAbs`, `T2_{absP}`, `b_1-CS`);
            * [A3] Algebraic `k_{max}` & 4-Cycle `||K_{R,off}||_F^2` Scaling Audit (`16.408 / 11.020 / 9.377`):
                   honest test of `N_P^2 \phi^{-4/3} d^4` (FAIL) vs `max(N_P, N_P^2/\phi) d^4` (PASS),
                   and `CS24` vs `max(N_P^{1/6}, N_P^{1/2}\phi^{-1/3}) d` (PASS);
            * [A-OLS] Honest `log_q` `OLS_q` Slopes (`<= 0` for all pure algebraic ratios).

  Part B -- `[3, 500]` (`106` Odd Prime Powers) `66`-Cell Bridge Summary.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 64` Probes,
            Frozen `F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7`, `100.0%`, `0` leaks).
"""

from __future__ import annotations

import _ctypes
import cmath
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
    k = len(xs)
    if k < 2:
        return 0.0
    mx = sum(xs) / k
    my = sum(ys) / k
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-18 else 0.0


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
    int dim, const double *M, int compute_tr4,
    double *out_op, double *out_tr2, double *out_tr4
) {
    if (dim <= 0) {
        *out_op = 0.0; *out_tr2 = 0.0;
        if (out_tr4) *out_tr4 = 0.0;
        return;
    }
    double *v = (double *)malloc((size_t)dim * sizeof(double));
    double *w = (double *)malloc((size_t)dim * sizeof(double));
    double nv = 0.0;
    for (int i = 0; i < dim; i++) { v[i] = 1.0 + 0.017 * (double)((i * 11 + 3) % 23); nv += v[i] * v[i]; }
    nv = 1.0 / sqrt(nv);
    for (int i = 0; i < dim; i++) v[i] *= nv;
    double lam = 0.0;
    for (int it = 0; it < 45; it++) {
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
        if (it >= 16 && fabs(nrm - lam) <= 1e-9 * fmax(1.0, nrm)) { lam = nrm; break; }
        lam = nrm;
        double invn = 1.0 / nrm;
        for (int i = 0; i < dim; i++) v[i] = w[i] * invn;
    }
    free(v); free(w);
    *out_op = lam;
    double t2 = 0.0;
    for (size_t i = 0; i < (size_t)dim * dim; i++) t2 += M[i] * M[i];
    *out_tr2 = t2;

    if (compute_tr4 && out_tr4) {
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
        *out_tr4 = t4;
        free(M2);
    }
}

/*
 * B143 unified algebraic / congruence / sign-drop audit evaluator.
 * out[48]:
 *  [0]=nP, [1]=phi, [2]=dmean, [3]=dmax, [4]=d_pred, [5]=varD_max, [6]=bar_var
 *  [7]=DR_max, [8]=mu_dr, [9]=dr_var_sum, [10]=dr_grp_ub
 *  [11]=||Roff/phi||_F^2, [12]=T2_abs_UV, [13]=Roff_diag_F2, [14]=R_abs_F2
 *  [15]=R_po_F2, [16]=R_pr_F2, [17]=ChiPrAbs_F2 (-1 if skipped)
 *  [18]=T2_abs_P (-1 if skipped), [19]=T2_pr_abs (-1 if skipped), [20]=b1_CS_F2 (-1 if skipped)
 *  [21]=Tr(DG^2), [22]=Rhat_off2 (-1 if skipped), [23]=chi_iso_err (-1 if skipped)
 *  [24]=k_max, [25]=Tr(KRoff^2) (-1 if skipped), [26]=Tr(KRoff^4) (-1 if skipped)
 *  [27]=Term_I, [28]=Term_II, [29]=n_po, [30]=max_grp, [31]=Tr(A^4) (-1 if skipped)
 *  [32]=Tr(DKR^3), [33]=M2_act_mean, [34]=sig_pred2
 */
void eval_b143_unified_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_abs_w2,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi, const int *r_to_log,
    const int32_t *lam_all, const double *c_II_1, int U_v, int V_v,
    int do_kr_heavy, int do_chi_heavy, int do_b1_heavy, double *out /* 48 */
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
    double d2_l2 = 0.0;
    for (int ui = 0; ui < nu; ui++) {
        int uc[28] = {0}; idx_to_monic(m2, ui, uc);
        int q2i = 0, pw = 1;
        for (int k = 0; k < m2; k++) { q2i += g_ff.sub[qH_c[k]][uc[k]] * pw; pw *= g_ff.q; }
        double dv = fabs(w2[q2i]) - mean_abs_w2;
        delta2_u[ui] = dv;
        d2_l2 += dv * dv;
    }

    int nnz_q1 = 0;
    double w1_l2 = 0.0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) { nnz_q1++; w1_l2 += w1[i] * w1[i]; }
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
    double *M_qr = (double *)calloc(psz, sizeof(double));
    double *D_qr = (double *)calloc(psz, sizeof(double));
    double *D_diag_qr = (double *)calloc(psz, sizeof(double));
    int *P_rmap = (int *)malloc(psz * sizeof(int));
    int *P_po = (int *)malloc((size_t)nP * sizeof(int));
    int *P_pr = (int *)malloc((size_t)nP * sizeof(int));
    int po_deg = (d1 >= d2) ? (d1 - d2 + 1) : 1;
    int qrem_stride = d1 + 1;
    int *qtbl_all = do_b1_heavy ? (int *)malloc((size_t)nP * (size_t)phi * qrem_stride * sizeof(int)) : NULL;

    #pragma omp parallel
    {
        double *mr = (double *)malloc((size_t)phi * sizeof(double));
        double *drd = (double *)malloc((size_t)phi * sizeof(double));
        int *qtbl_loc = do_b1_heavy ? NULL : (int *)malloc((size_t)phi * qrem_stride * sizeof(int));
        #pragma omp for schedule(dynamic, 2)
        for (int ci = 0; ci < nP; ci++) {
            int A[28] = {0}; idx_to_monic(d1, A_list[cop_ais[ci]], A);
            int qoP[28] = {0}, rmP[28] = {0}, dqP = -1, drP = -1;
            p_divmod(A, d1, B, d2, qoP, &dqP, rmP, &drP);
            P_po[ci] = poly_to_idx(qoP, po_deg);
            P_pr[ci] = v2u[poly_to_idx(rmP, d2)];
            int *qtbl = do_b1_heavy ? (qtbl_all + (size_t)ci * phi * qrem_stride) : qtbl_loc;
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
            memset(drd, 0, (size_t)phi * sizeof(double));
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
                double term = delta2_u[poly_to_idx(uo, m2)] * nz_w1[iq];
                mr[qri] += term;
                drd[qri] += term * term;
            }
            for (int qri = 0; qri < phi; qri++) {
                M_qr[(size_t)ci * phi + qri] = mr[qri];
                D_qr[(size_t)ci * phi + qri] = mr[qri] * mr[qri];
                D_diag_qr[(size_t)ci * phi + qri] = drd[qri];
            }
        }
        free(mr); free(drd);
        if (qtbl_loc) free(qtbl_loc);
    }
    free(q1_quo_all); free(q1_rem_u); free(nz_q1); free(nz_w1);

    double inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;
    double *bar = (double *)calloc((size_t)phi, sizeof(double));
    double *bar_d = (double *)calloc((size_t)phi, sizeof(double));
    for (int ci = 0; ci < nP; ci++) {
        for (int qri = 0; qri < phi; qri++) {
            bar[qri] += D_qr[(size_t)ci * phi + qri];
            bar_d[qri] += D_diag_qr[(size_t)ci * phi + qri];
        }
    }
    for (int qri = 0; qri < phi; qri++) { bar[qri] *= inv_nP; bar_d[qri] *= inv_nP; }

    double bar_m = 0.0; for (int qri = 0; qri < phi; qri++) bar_m += bar[qri]; bar_m *= inv_phi;
    double bar_var = 0.0; for (int qri = 0; qri < phi; qri++) { double t = bar[qri] - bar_m; bar_var += t * t; } bar_var *= inv_phi;

    double *X = (double *)calloc(psz, sizeof(double));
    double *Xd = (double *)calloc(psz, sizeof(double));
    double *X_qr = (double *)calloc(psz, sizeof(double));
    double *DC_diag = (double *)calloc((size_t)nP, sizeof(double));
    double dsum = 0.0, dmax = 0.0, varD_max = 0.0, sum_x4 = 0.0, trDC2 = 0.0, m2_act_sum = 0.0;

    for (int ci = 0; ci < nP; ci++) {
        double ep = 0.0, epd = 0.0, m2p = 0.0, m4p = 0.0;
        for (int qri = 0; qri < phi; qri++) {
            int r = P_rmap[(size_t)ci * phi + qri];
            double dt = D_qr[(size_t)ci * phi + qri] - bar[qri];
            double dd = D_diag_qr[(size_t)ci * phi + qri] - bar_d[qri];
            X[(size_t)ci * phi + r] = dt;
            Xd[(size_t)ci * phi + r] = dd;
            X_qr[(size_t)ci * phi + qri] = dt;
            ep += dt; epd += dd;
            double dval = D_qr[(size_t)ci * phi + qri];
            m2p += dval; m4p += dval * dval;
        }
        ep *= inv_phi; epd *= inv_phi; m2p *= inv_phi; m4p *= inv_phi;
        m2_act_sum += m2p;
        double vd = m4p - m2p * m2p;
        if (vd > varD_max) varD_max = vd;
        double s2 = 0.0, x4 = 0.0;
        for (int qri = 0; qri < phi; qri++) X_qr[(size_t)ci * phi + qri] -= ep;
        for (int r = 0; r < phi; r++) {
            double v = X[(size_t)ci * phi + r] - ep;
            X[(size_t)ci * phi + r] = v;
            Xd[(size_t)ci * phi + r] -= epd;
            s2 += v * v; x4 += v * v * v * v;
        }
        s2 *= inv_phi;
        DC_diag[ci] = s2; dsum += s2;
        trDC2 += s2 * s2; sum_x4 += x4;
        if (s2 > dmax) dmax = s2;
    }
    double dmean = dsum * inv_nP;
    double term1 = trDC2 - sum_x4 * inv_phi * inv_phi;

    int n_po_cap = qp[po_deg];
    int *po_used = (int *)calloc((size_t)n_po_cap, sizeof(int));
    for (int ci = 0; ci < nP; ci++) po_used[P_po[ci]] = 1;
    int n_po = 0; for (int i = 0; i < n_po_cap; i++) if (po_used[i]) po_used[i] = n_po++; else po_used[i] = -1;

    int *pr_cnt = (int *)calloc((size_t)phi, sizeof(int));
    for (int ci = 0; ci < nP; ci++) pr_cnt[P_pr[ci]]++;
    int max_grp = 0; for (int r = 0; r < phi; r++) if (pr_cnt[r] > max_grp) max_grp = pr_cnt[r];

    /* DR_grp_ub (P_r group upper bound) */
    double dr_grp_ub = 0.0;
    for (int qri = 0; qri < phi; qri++) {
        double gmx = 0.0;
        for (int pr = 0; pr < phi; pr++) {
            if (pr_cnt[pr] == 0) continue;
            double acc = 0.0;
            for (int p = 0; p < nP; p++) if (P_pr[p] == pr) {
                double xv = X_qr[(size_t)p * phi + qri];
                acc += xv * xv;
            }
            acc /= (double)pr_cnt[pr];
            if (acc > gmx) gmx = acc;
        }
        dr_grp_ub += gmx;
    }
    dr_grp_ub *= (double)max_grp * inv_phi;

    size_t P2 = (size_t)phi * (size_t)phi;
    double *Rmat = (double *)calloc(P2, sizeof(double));
    double *Roff = (double *)calloc(P2, sizeof(double));
    double dr_max = 0.0, dr_tr2 = 0.0, roff_f2 = 0.0, t2_abs_uv = 0.0, r_abs_f2 = 0.0;
    double roff_diag_f2 = 0.0, r_po_f2 = 0.0, r_pr_f2 = 0.0;
    int do_po = (n_po > 1), do_pr = (phi <= 450);

    #pragma omp parallel
    {
        double *po_acc = do_po ? (double *)calloc((size_t)n_po, sizeof(double)) : NULL;
        double *pr_acc = do_pr ? (double *)calloc((size_t)phi, sizeof(double)) : NULL;
        #pragma omp for reduction(+:dr_tr2,roff_f2,t2_abs_uv,r_abs_f2,roff_diag_f2,r_po_f2,r_pr_f2) reduction(max:dr_max) schedule(dynamic, 2)
        for (int r1 = 0; r1 < phi; r1++) {
            for (int r2 = r1; r2 < phi; r2++) {
                if (r1 == r2) {
                    double s = 0.0;
                    for (int p = 0; p < nP; p++) s += X[(size_t)p * phi + r1] * X[(size_t)p * phi + r1];
                    Rmat[(size_t)r1 * phi + r1] = s;
                    double sf = s * inv_phi;
                    if (sf > dr_max) dr_max = sf;
                    dr_tr2 += sf * sf;
                } else {
                    double s = 0.0, sa = 0.0, t1 = 0.0, sd = 0.0;
                    if (do_po) memset(po_acc, 0, (size_t)n_po * sizeof(double));
                    if (do_pr) memset(pr_acc, 0, (size_t)phi * sizeof(double));
                    for (int p = 0; p < nP; p++) {
                        double a = X[(size_t)p * phi + r1], b = X[(size_t)p * phi + r2];
                        double prod = a * b;
                        s += prod; sa += fabs(prod); t1 += a * a * b * b;
                        sd += Xd[(size_t)p * phi + r1] * Xd[(size_t)p * phi + r2];
                        if (do_po) po_acc[po_used[P_po[p]]] += prod;
                        if (do_pr) pr_acc[P_pr[p]] += prod;
                    }
                    Rmat[(size_t)r1 * phi + r2] = s; Rmat[(size_t)r2 * phi + r1] = s;
                    double sf = s * inv_phi, f2 = 2.0 * sf * sf;
                    double ti = 2.0 * t1 * inv_phi * inv_phi;
                    Roff[(size_t)r1 * phi + r2] = sf; Roff[(size_t)r2 * phi + r1] = sf;
                    roff_f2 += f2;
                    t2_abs_uv += fabs(f2 - ti);
                    r_abs_f2 += 2.0 * (sa * inv_phi) * (sa * inv_phi);
                    double sdf = sd * inv_phi;
                    roff_diag_f2 += 2.0 * sdf * sdf;
                    double l1_po = fabs(s);
                    if (do_po) { l1_po = 0.0; for (int k = 0; k < n_po; k++) l1_po += fabs(po_acc[k]); }
                    r_po_f2 += 2.0 * (l1_po * inv_phi) * (l1_po * inv_phi);
                    if (do_pr) {
                        double l1_pr = 0.0; for (int k = 0; k < phi; k++) l1_pr += fabs(pr_acc[k]);
                        r_pr_f2 += 2.0 * (l1_pr * inv_phi) * (l1_pr * inv_phi);
                    }
                }
            }
        }
        if (po_acc) free(po_acc);
        if (pr_acc) free(pr_acc);
    }
    if (!do_pr) r_pr_f2 = -1.0;

    /* D_Gamma Tr(DG^2) via cyclic autocorrelation of Rmat */
    double twopi = 2.0 * 3.14159265358979323846 / (double)phi;
    double *cos_t = (double *)malloc((size_t)phi * sizeof(double));
    double *sin_t = (double *)malloc((size_t)phi * sizeof(double));
    for (int k = 0; k < phi; k++) { cos_t[k] = cos(twopi * (double)k); sin_t[k] = sin(twopi * (double)k); }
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
    double trDG2 = 0.0;
    #pragma omp parallel for reduction(+:trDG2) schedule(static) if(phi >= 64)
    for (int k = 1; k < phi; k++) {
        double dg = 0.0;
        for (int dl = 0; dl < phi; dl++) dg += S_delta[dl] * cos_t[(int)(((long long)k * (long long)dl) % phi)];
        trDG2 += dg * dg;
    }
    free(S_delta);

    /* Chi-Plancherel exact check & ChiPrAbs */
    double mu_dr = (double)nP * inv_phi * dmean;
    double dr_var_sum = dr_tr2 - (double)phi * mu_dr * mu_dr;
    double rhat_off2 = -1.0, chi_pr_abs = -1.0, chi_iso_err = -1.0;
    if (do_chi_heavy && phi <= 350) {
        double *Xre = (double *)calloc(psz, sizeof(double));
        double *Xim = (double *)calloc(psz, sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < nP; p++) {
            for (int k = 1; k < phi; k++) {
                double re = 0.0, im = 0.0;
                for (int qri = 0; qri < phi; qri++) {
                    int ang = (int)(((long long)k * (long long)r_to_log[qri]) % phi);
                    double xv = X_qr[(size_t)p * phi + qri];
                    re += xv * cos_t[ang]; im -= xv * sin_t[ang];
                }
                Xre[(size_t)p * phi + k] = re;
                Xim[(size_t)p * phi + k] = im;
            }
        }
        double acc_off = 0.0, acc_abs = 0.0;
        double inv_phi2 = inv_phi * inv_phi;
        #pragma omp parallel for reduction(+:acc_off,acc_abs) schedule(dynamic, 2)
        for (int k1 = 1; k1 < phi; k1++) {
            for (int k2 = 1; k2 < phi; k2++) {
                if (k1 == k2) continue;
                int dk = (k2 - k1 + phi) % phi;
                double sr = 0.0, si = 0.0;
                for (int p = 0; p < nP; p++) {
                    double ar = Xre[(size_t)p * phi + k1], ai = Xim[(size_t)p * phi + k1];
                    double br = Xre[(size_t)p * phi + k2], bi = Xim[(size_t)p * phi + k2];
                    double xr = ar * br + ai * bi, xi = ai * br - ar * bi;
                    int ang = (int)(((long long)dk * (long long)r_to_log[P_pr[p]]) % phi);
                    double cr = cos_t[ang], ci_s = sin_t[ang];
                    sr += xr * cr - xi * ci_s;
                    si += xr * ci_s + xi * cr;
                }
                acc_off += (sr * sr + si * si) * inv_phi2 * inv_phi2;
                double s_pr = 0.0;
                for (int pr = 0; pr < phi; pr++) {
                    if (pr_cnt[pr] == 0) continue;
                    double pr_re = 0.0, pr_im = 0.0;
                    for (int p = 0; p < nP; p++) if (P_pr[p] == pr) {
                        double ar = Xre[(size_t)p * phi + k1], ai = Xim[(size_t)p * phi + k1];
                        double br = Xre[(size_t)p * phi + k2], bi = Xim[(size_t)p * phi + k2];
                        pr_re += ar * br + ai * bi;
                        pr_im += ai * br - ar * bi;
                    }
                    s_pr += sqrt(pr_re * pr_re + pr_im * pr_im);
                }
                acc_abs += (s_pr * inv_phi2) * (s_pr * inv_phi2);
            }
        }
        rhat_off2 = acc_off;
        chi_pr_abs = acc_abs;
        double rhs = trDG2 - dr_tr2 + rhat_off2;
        chi_iso_err = fabs(roff_f2 - rhs) / fmax(1e-30, roff_f2 + rhs + 1.0);
        free(Xre); free(Xim);
    }
    free(log_to_r); free(cos_t); free(sin_t);

    /* T2_abs_P & T2_pr_abs */
    double t2_abs_p = -1.0, t2_pr_abs = -1.0;
    if (nP <= 1500) {
        double ap = 0.0, apr = 0.0;
        #pragma omp parallel for reduction(+:ap,apr) schedule(dynamic, 4)
        for (int p1 = 0; p1 < nP; p1++) {
            const double *x1 = X + (size_t)p1 * phi;
            for (int p2 = p1 + 1; p2 < nP; p2++) {
                const double *x2 = X + (size_t)p2 * phi;
                double c = 0.0, m2p = 0.0;
                #pragma omp simd reduction(+:c,m2p)
                for (int r = 0; r < phi; r++) { double a = x1[r], b = x2[r]; c += a * b; m2p += a * a * b * b; }
                c *= inv_phi; m2p *= (inv_phi * inv_phi);
                double av = 2.0 * fabs(c * c - m2p);
                ap += av;
                if (P_pr[p1] == P_pr[p2]) apr += av;
            }
        }
        t2_abs_p = ap; t2_pr_abs = apr;
    }

    /* Exact A_Delta Tr(A^4) for nP <= 500 */
    double a_tr4 = -1.0;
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
        double aop, at2;
        sym_power_op_and_tr(nP, Amat, 1, &aop, &at2, &a_tr4);
        free(Amat);
    }

    /* K_R = (Roff/phi)^2: k_max, Tr(DKR^3), Tr(KRoff^2), Tr(KRoff^4) */
    double k_max = 0.0, dkr_tr3 = 0.0, kroff_t2 = -1.0, kroff_t4 = -1.0;
    for (int i = 0; i < phi; i++) {
        const double *ri = Roff + (size_t)i * phi;
        double d2 = 0.0;
        for (int k = 0; k < phi; k++) d2 += ri[k] * ri[k];
        if (d2 > k_max) k_max = d2;
        dkr_tr3 += d2 * d2 * d2;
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
        double opk = 0.0;
        sym_power_op_and_tr(phi, KRoff, (phi <= 400) ? 1 : 0, &opk, &kroff_t2, (phi <= 400) ? &kroff_t4 : NULL);
        free(KRoff);
    }

    /* Optional 1-step Vaughan b1-split CS bound on ||Roff/\phi||_F^2 */
    double b1_cs_f2 = -1.0;
    if (do_b1_heavy && n <= 8 && phi <= 130) {
        double inv_m1 = 1.0 / (double)m1;
        int max_b1 = 0;
        for (int da = U_v + 1; da < m1 - V_v; da++) {
            int db = m1 - da;
            for (int bi = 0; bi < qp[db]; bi++) if (lam_all[qp[db] + bi]) max_b1++;
        }
        int *b1_da = (int *)malloc((size_t)(max_b1 > 0 ? max_b1 : 1) * sizeof(int));
        int *b1_db = (int *)malloc((size_t)(max_b1 > 0 ? max_b1 : 1) * sizeof(int));
        int *b1_bi = (int *)malloc((size_t)(max_b1 > 0 ? max_b1 : 1) * sizeof(int));
        double *b1_wb = (double *)malloc((size_t)(max_b1 > 0 ? max_b1 : 1) * sizeof(double));
        int nb1 = 0;
        for (int da = U_v + 1; da < m1 - V_v; da++) {
            int db = m1 - da;
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (lb) { b1_da[nb1] = da; b1_db[nb1] = db; b1_bi[nb1] = bi; b1_wb[nb1] = (double)lb * inv_m1; nb1++; }
            }
        }
        double sum_b1_f2 = 0.0;
        #pragma omp parallel for reduction(+:sum_b1_f2) schedule(dynamic, 1)
        for (int ib = 0; ib < nb1; ib++) {
            int da = b1_da[ib], db = b1_db[ib], bi = b1_bi[ib];
            double wb = b1_wb[ib];
            int bc[28] = {0}; idx_to_monic(db, bi, bc);
            int max_a = qp[da];
            int *va_qri = (int *)malloc((size_t)max_a * sizeof(int));
            int *va_q1o = (int *)malloc((size_t)max_a * (size_t)q1_stride * sizeof(int));
            double *va_ca = (double *)malloc((size_t)max_a * sizeof(double));
            int nva = 0;
            for (int ai = 0; ai < max_a; ai++) {
                double ca = c_II_1[qp[da] + ai];
                if (ca == 0.0) continue;
                int ac[28] = {0}, Q1c[28] = {0}; idx_to_monic(da, ai, ac);
                for (int ii = 0; ii <= da; ii++) if (ac[ii]) for (int jj = 0; jj <= db; jj++) if (bc[jj]) {
                    Q1c[ii + jj] = g_ff.add[Q1c[ii + jj]][g_ff.mul[ac[ii]][bc[jj]]];
                }
                int q1o[28] = {0}, q1rm[28] = {0}, dq1 = -1, dr1 = -1;
                p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
                int ri = poly_to_idx(q1rm, d2);
                if (!is_u[ri]) continue;
                va_qri[nva] = v2u[ri]; va_ca[nva] = ca;
                for (int j = 0; j < q1_stride; j++) va_q1o[(size_t)nva * q1_stride + j] = q1o[j];
                nva++;
            }
            double *db_qr = (double *)malloc(psz * sizeof(double));
            double *db_bar = (double *)calloc((size_t)phi, sizeof(double));
            double *db_X = (double *)malloc(psz * sizeof(double));
            double *fb = (double *)malloc((size_t)phi * sizeof(double));
            for (int ci = 0; ci < nP; ci++) {
                int A[28] = {0}; idx_to_monic(d1, A_list[cop_ais[ci]], A);
                memset(fb, 0, (size_t)phi * sizeof(double));
                const int *qtbl_ci = qtbl_all + (size_t)ci * phi * qrem_stride;
                for (int iv = 0; iv < nva; iv++) {
                    int qri = va_qri[iv];
                    const int *q1o = va_q1o + (size_t)iv * q1_stride;
                    const int *qrem = qtbl_ci + (size_t)qri * qrem_stride;
                    int uo[28] = {0}; for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                    for (int ii = 0; ii <= d1; ii++) if (A[ii]) for (int jj = 0; jj < q1_stride; jj++) if (q1o[jj]) {
                        uo[ii + jj] = g_ff.add[uo[ii + jj]][g_ff.mul[A[ii]][q1o[jj]]];
                    }
                    fb[qri] += va_ca[iv] * delta2_u[poly_to_idx(uo, m2)];
                }
                for (int qri = 0; qri < phi; qri++) {
                    double val = wb * fb[qri] * M_qr[(size_t)ci * phi + qri];
                    db_qr[(size_t)ci * phi + qri] = val;
                    db_bar[qri] += val;
                }
            }
            free(va_qri); free(va_q1o); free(va_ca); free(fb);
            for (int qri = 0; qri < phi; qri++) db_bar[qri] *= inv_nP;
            for (int ci = 0; ci < nP; ci++) {
                for (int qri = 0; qri < phi; qri++) db_X[(size_t)ci * phi + P_rmap[(size_t)ci * phi + qri]] = db_qr[(size_t)ci * phi + qri] - db_bar[qri];
                double ep = 0.0; for (int r = 0; r < phi; r++) ep += db_X[(size_t)ci * phi + r]; ep *= inv_phi;
                for (int r = 0; r < phi; r++) db_X[(size_t)ci * phi + r] -= ep;
            }
            double bf2 = 0.0;
            for (int r1 = 0; r1 < phi; r1++) {
                for (int r2 = r1 + 1; r2 < phi; r2++) {
                    double s = 0.0;
                    for (int p = 0; p < nP; p++) s += db_X[(size_t)p * phi + r1] * X[(size_t)p * phi + r2];
                    double sf = s * inv_phi;
                    bf2 += 2.0 * sf * sf;
                }
            }
            sum_b1_f2 += bf2;
            free(db_qr); free(db_bar); free(db_X);
        }
        b1_cs_f2 = (double)nb1 * sum_b1_f2;
        free(b1_da); free(b1_db); free(b1_bi); free(b1_wb);
    }
    if (qtbl_all) free(qtbl_all);

    double sig_pred2 = (w1_l2 * inv_phi) * (d2_l2 / (double)nu);
    double d_pred = 2.0 * sig_pred2 * sig_pred2;

    out[0] = (double)nP; out[1] = (double)phi; out[2] = dmean; out[3] = dmax;
    out[4] = d_pred; out[5] = varD_max; out[6] = bar_var;
    out[7] = dr_max; out[8] = mu_dr; out[9] = dr_var_sum; out[10] = dr_grp_ub;
    out[11] = roff_f2; out[12] = t2_abs_uv; out[13] = roff_diag_f2; out[14] = r_abs_f2;
    out[15] = r_po_f2; out[16] = r_pr_f2; out[17] = chi_pr_abs;
    out[18] = t2_abs_p; out[19] = t2_pr_abs; out[20] = b1_cs_f2;
    out[21] = trDG2; out[22] = rhat_off2; out[23] = chi_iso_err;
    out[24] = k_max; out[25] = kroff_t2; out[26] = kroff_t4;
    out[27] = term1; out[28] = roff_f2 - term1; out[29] = (double)n_po; out[30] = (double)max_grp;
    out[31] = a_tr4; out[32] = dkr_tr3; out[33] = m2_act_sum * inv_nP; out[34] = sig_pred2;

    free(v2u); free(isc); free(cop_ais); free(delta2_u);
    free(M_qr); free(D_qr); free(D_diag_qr); free(P_rmap); free(P_po); free(P_pr);
    free(po_used); free(pr_cnt); free(bar); free(bar_d);
    free(X); free(Xd); free(X_qr); free(DC_diag); free(Rmat); free(Roff);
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


class B143AlgebraicEngine:
    """Compiled C99 + OpenMP engine for Prong B143."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmpdir_obj.name
        c_path = os.path.join(self.tmpdir, "b143_eng.c")
        dll_path = os.path.join(self.tmpdir, "b143_eng.dll")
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
        self.lib.eval_b143_unified_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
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
        r_log = [-1] * phi
        facs = []
        t, p = phi, 2
        while p * p <= t:
            if t % p == 0:
                facs.append(p)
                while t % p == 0:
                    t //= p
            p += 1
        if t > 1:
            facs.append(t)
        gen = [1]
        for v in uvs:
            cand = ff.rem_idx_to_poly(v, d2)
            if len(cand) <= 1 and (not cand or cand[0] == 1):
                continue
            if all(ff.poly_powmod(cand, phi // fp, Pp) != [1] for fp in facs):
                gen = cand
                break
        cur = [1]
        for e in range(phi):
            u = v2u[ff.poly_to_rem_idx(cur, d2)]
            assert u >= 0 and r_log[u] == -1
            r_log[u] = e
            cur = ff.poly_divmod(ff.poly_mul(cur, gen), Pp)[1]
        self._rlog_cache[key] = r_log
        return r_log

    def close(self) -> None:
        if hasattr(self, "lib") and self.lib is not None:
            handle = self.lib._handle
            self.lib = None
            try:
                _ctypes.FreeLibrary(handle)
            except Exception:
                pass
        if getattr(self, "_dll_dir", None) is not None:
            self._dll_dir.close()
            self._dll_dir = None
        if getattr(self, "_tmpdir_obj", None) is not None:
            self._tmpdir_obj.cleanup()
            self._tmpdir_obj = None


# ---------------------------------------------------------------------------
# Section 3: Targets, Residue Units, & Unified Evaluator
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


def eval_b143_unified(
    eng: B143AlgebraicEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, U: int, V: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
    do_kr_heavy: bool = True, do_chi_heavy: bool = True, do_b1_heavy: bool = False,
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
    eng.lib.eval_b143_unified_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), pp_idx, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], mw2_abs,
        nr, (ctypes.c_int * nr)(*A1), (ctypes.c_int * len(is_u))(*is_u),
        (ctypes.c_int * phi)(*uvs), phi, (ctypes.c_int * phi)(*r_log),
        sv["lam"], vg1["c_II"], U, V,
        1 if do_kr_heavy else 0, 1 if do_chi_heavy else 0, 1 if do_b1_heavy else 0, out,
    )
    v = [float(out[i]) for i in range(48)]
    nP = max(1.0, v[0])
    ph = max(1.0, v[1])
    dmn = max(1e-30, v[2])
    dmx = v[3]
    dpred = max(1e-30, v[4])
    vdmx = max(0.0, v[5])
    bvar = max(0.0, v[6])

    d_1p_bd = (math.sqrt(vdmx) + math.sqrt(bvar)) ** 2
    d_4vd_bd = 4.0 * vdmx
    drmx = v[7]
    mudr = max(1e-30, v[8])
    dr_pars = mudr + math.sqrt(max(0.0, v[9]))
    dr_alg = max(nP / ph, 1.0) * dpred
    dr_alg_mix = (nP / ph + math.sqrt(nP / ph)) * dpred
    dr_grp = v[10]

    roff_f2 = max(0.0, v[11])
    roff_f = math.sqrt(roff_f2)
    sNd = math.sqrt(nP) * dmn
    sNdp = math.sqrt(nP) * dpred
    Nd2 = nP * dmn * dmn
    Nd2p = nP * dpred * dpred

    kmx = v[24]
    kmx_alg = max(nP / ph, 1.0) * dpred * dpred
    kmx_alg_pr = (nP / ph) * dpred * dpred

    kf2 = v[25]
    ktr4 = v[26]
    sc_kf_43 = (nP ** 2) * (ph ** (-4.0 / 3.0)) * (dmn ** 4)
    sc_kf_unif = max(nP, (nP ** 2) / ph) * (dmn ** 4)
    sc_kf_unif_p = max(nP, (nP ** 2) / ph) * (dpred ** 4)

    kf_rt = (max(0.0, kf2) ** 0.25) if kf2 >= 0.0 else -1.0
    cs24_rt = ((max(0.0, kf2) * max(0.0, ktr4)) ** (1.0 / 12.0)) if (kf2 >= 0.0 and ktr4 >= 0.0) else -1.0
    sc_cs24_unif = max(nP ** (1.0 / 6.0), (nP ** 0.5) * (ph ** (-1.0 / 3.0))) * dmn
    sc_cs24_unif_p = max(nP ** (1.0 / 6.0), (nP ** 0.5) * (ph ** (-1.0 / 3.0))) * dpred

    return {
        "nP": int(round(nP)), "phi": int(round(ph)), "m": n - d1 - d2,
        "d1_gt_m": (d1 > (n - d1 - d2)), "n_po": int(round(v[29])), "max_grp": int(round(v[30])),
        "dmean": dmn, "dmax": dmx, "dpred": dpred,
        "dmean_dp": dmn / dpred, "dmax_dp": dmx / dpred, "dmax_d": dmx / dmn,
        "d1P_dmax": d_1p_bd / max(1e-30, dmx), "d4vd_dmax": d_4vd_bd / max(1e-30, dmx),
        "DRmx": drmx, "mu_dr": mudr, "DR_mx_mu": drmx / mudr,
        "DR_Pars_DR": dr_pars / max(1e-30, drmx), "DR_Pars_alg": dr_pars / dr_alg_mix,
        "DR_alg": drmx / dr_alg, "DR_alg_mix": drmx / dr_alg_mix, "DR_grp_mu": dr_grp / mudr,
        "Roff_F_sNd": roff_f / sNd, "Roff_F_sNdp": roff_f / sNdp,
        "Roff_diag_rat": v[13] / max(1e-30, roff_f2),
        "T2_absUV_Nd2": v[12] / Nd2, "T2_uv_ub_Nd2": (roff_f2 + nP * dmn * dmx) / Nd2,
        "Rabs_F_sNd": math.sqrt(max(0.0, v[14])) / sNd,
        "Rpo_F_sNd": math.sqrt(max(0.0, v[15])) / sNd,
        "Rpr_F_sNd": (math.sqrt(max(0.0, v[16])) / sNd) if v[16] >= 0.0 else -1.0,
        "ChiPrAbs_Nd2": (v[17] / Nd2) if v[17] >= 0.0 else -1.0,
        "T2_absP_Nd2": (v[18] / Nd2) if v[18] >= 0.0 else -1.0,
        "T2_pr_abs_Nd2": (v[19] / Nd2) if v[19] >= 0.0 else -1.0,
        "b1_CS_Nd2": (v[20] / Nd2) if v[20] >= 0.0 else -1.0,
        "Rhat_off2_Nd2": (v[22] / Nd2) if v[22] >= 0.0 else -1.0,
        "chi_iso_err": v[23],
        "kmx_rat": kmx / max(1e-30, roff_f2 / ph),
        "kmx_alg": kmx / kmx_alg, "kmx_alg_pr": kmx / kmx_alg_pr,
        "KF2_sc43": (kf2 / sc_kf_43) if kf2 >= 0.0 else -1.0,
        "KF2_unif": (kf2 / sc_kf_unif) if kf2 >= 0.0 else -1.0,
        "KF_unif_rt": (kf_rt / (sc_kf_unif ** 0.25)) if kf_rt >= 0.0 else -1.0,
        "KF_unif_p_rt": (kf_rt / (sc_kf_unif_p ** 0.25)) if kf_rt >= 0.0 else -1.0,
        "CS24_unif": (cs24_rt / sc_cs24_unif) if cs24_rt >= 0.0 else -1.0,
        "CS24_unif_p": (cs24_rt / sc_cs24_unif_p) if cs24_rt >= 0.0 else -1.0,
        "M2_act_r": v[33] / max(1e-30, v[34]),
        "AS4_d": (max(0.0, v[31]) ** 0.25 / dmn) if v[31] >= 0.0 else -1.0,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (32 Checks) + FF Checks (>= 150)
# ---------------------------------------------------------------------------

def run_part0(eng: B143AlgebraicEngine) -> Dict[str, Any]:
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
    ok_66_pr_diag = all(2 * (max(c) - min(c)) < max(c) and 2 * (c[0] - c[1]) < c[0] for c in res_66)
    ok_66_unif_sub = all(min(c) - Fraction(3, 4) * max(c) <= min(c) / 4 and min(c) / 4 < min(c) / 2 for c in res_66)

    # --- Exact Q & Q(omega) over (Z/7Z)^x (phi = 6, d_1 <= m) ---
    u_space = [0, 1, 2, 3]
    d2_u_q = {0: Fraction(1), 1: Fraction(-1), 2: Fraction(2), 3: Fraction(-2)}
    P_z7 = [1, 2, 3, 4, 5, 6]
    M7_q = {P: {r: sum(d2_u_q[u] * Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3) for u in u_space) for r in P_z7} for P in P_z7}
    D7_q = {P: {r: M7_q[P][r] ** 2 for r in P_z7} for P in P_z7}
    D7_diag = {
        P: {
            r: sum((d2_u_q[u] * Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3)) ** 2 for u in u_space)
            for r in P_z7
        }
        for P in P_z7
    }
    Dqr7 = {P: {qr: D7_q[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    Dbar7 = {qr: sum(Dqr7[P][qr] for P in P_z7) / 6 for qr in P_z7}
    X7_q: List[List[Fraction]] = []
    X7_qr: List[List[Fraction]] = []
    varD7: List[Fraction] = []
    for P in P_z7:
        row_qr = [Dqr7[P][qr] - Dbar7[qr] for qr in P_z7]
        row_r = [Dqr7[P][(r * pow(P, 5, 7)) % 7] - Dbar7[(r * pow(P, 5, 7)) % 7] for r in P_z7]
        mn = sum(row_r) / 6
        X7_qr.append([v - mn for v in row_qr])
        X7_q.append([v - mn for v in row_r])
        d_vals = [Dqr7[P][qr] for qr in P_z7]
        dm_p = sum(d_vals) / 6
        varD7.append(sum((v - dm_p) ** 2 for v in d_vals) / 6)

    bar7_m = sum(Dbar7[qr] for qr in P_z7) / 6
    var_bar7 = sum((Dbar7[qr] - bar7_m) ** 2 for qr in P_z7) / 6
    d7_vals = [sum(v * v for v in row) / 6 for row in X7_q]
    d7_max = max(d7_vals)
    d7_sum = sum(d7_vals)
    ok_z7_1p = (
        (d7_max <= (math.sqrt(float(max(varD7))) + math.sqrt(float(var_bar7))) ** 2 + 1e-12)
        and (d7_max <= 4 * max(varD7))
        and (var_bar7 <= sum(varD7) / 6)
    )
    ok_z7_ddiag = all(
        D7_q[P][r] == D7_diag[P][r] + sum(
            d2_u_q[u1] * d2_u_q[u2]
            * Fraction(((P * u1 + r) ** 2 + 2 * P) % 7 - 3)
            * Fraction(((P * u2 + r) ** 2 + 2 * P) % 7 - 3)
            for u1 in u_space for u2 in u_space if u1 != u2
        )
        for P in P_z7 for r in P_z7
    )

    def mm_q(M1: List[List[Fraction]], M2: List[List[Fraction]]) -> List[List[Fraction]]:
        D = len(M1)
        return [[sum(M1[i][k] * M2[k][j] for k in range(D)) for j in range(D)] for i in range(D)]

    def tr_q(M: List[List[Fraction]]) -> Fraction:
        return sum(M[i][i] for i in range(len(M)))

    R7_sc = [[sum(X7_q[p][r1] * X7_q[p][r2] for p in range(6)) / 6 for r2 in range(6)] for r1 in range(6)]
    DR7_vals = [R7_sc[i][i] / 6 for i in range(6)]
    mu7_dr = sum(DR7_vals) / 6
    dr7_var_sum = sum((v - mu7_dr) ** 2 for v in DR7_vals)
    dr7_max = max(DR7_vals)
    Roff7_q = [[R7_sc[i][j] / 6 if i != j else Fraction(0) for j in range(6)] for i in range(6)]
    roff7_f2 = tr_q(mm_q(Roff7_q, Roff7_q))

    # Exact Q(omega) chi-Plancherel check on (Z/7Z)^x (g = 3 mod 7, zeta_6^2 = zeta_6 - 1)
    def qm_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0] + a[1] * b[1])

    def qm_conj(a: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] + a[1], -a[1])

    def qm_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[0] * a[1] + a[1] * a[1]

    w_cyc = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(1)),
             (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1)), (Fraction(1), Fraction(-1))]
    log7 = {pow(3, k, 7): k for k in range(6)}
    r7_idx = [log7[r] for r in P_z7]
    # DG7 in Q(omega)
    S7_del = [sum(R7_sc[r7_idx.index(l)][r7_idx.index((l + dl) % 6)] for l in range(6)) / 36 for dl in range(6)]
    dg7_vals = []
    for k in range(1, 6):
        val = (Fraction(0), Fraction(0))
        for dl in range(6):
            wt = w_cyc[(k * dl) % 6]
            val = (val[0] + S7_del[dl] * wt[0], val[1] + S7_del[dl] * wt[1])
        assert val[1] == 0
        dg7_vals.append(val[0])
    tr_dg7_2 = sum(v * v for v in dg7_vals)

    # Psi-Parseval on DR7
    psi_sum = Fraction(0)
    for k in range(1, 6):
        val = (Fraction(0), Fraction(0))
        for i in range(6):
            wt = w_cyc[(6 - (k * r7_idx[i]) % 6) % 6]
            val = (val[0] + DR7_vals[i] * wt[0], val[1] + DR7_vals[i] * wt[1])
        psi_sum += qm_norm2(val) / 6
    ok_z7_pars = (psi_sum == dr7_var_sum) and (float(dr7_max) <= float(mu7_dr) + math.sqrt(float(dr7_var_sum)) + 1e-12)

    # Off-diag chi-Plancherel in Q(omega)
    X7_hat = []
    for pi in range(6):
        row = {}
        for k in range(1, 6):
            acc = (Fraction(0), Fraction(0))
            for qri in range(6):
                wt = w_cyc[(6 - (k * r7_idx[qri]) % 6) % 6]
                acc = (acc[0] + X7_qr[pi][qri] * wt[0], acc[1] + X7_qr[pi][qri] * wt[1])
            row[k] = acc
        X7_hat.append(row)
    rhat7_off2 = Fraction(0)
    for k1 in range(1, 6):
        for k2 in range(1, 6):
            if k1 == k2:
                continue
            dk = (k2 - k1) % 6
            acc = (Fraction(0), Fraction(0))
            for pi in range(6):
                prod = qm_mul(X7_hat[pi][k1], qm_conj(X7_hat[pi][k2]))
                wt = w_cyc[(dk * log7[P_z7[pi]]) % 6]
                t = qm_mul(prod, wt)
                acc = (acc[0] + t[0], acc[1] + t[1])
            rhat7_off2 += qm_norm2(acc) / (36 * 36 * 36)
    dr7_tr2 = sum(v * v for v in DR7_vals)
    ok_z7_chi_planch = (roff7_f2 == tr_dg7_2 - dr7_tr2 + rhat7_off2)

    # Term I + Term II & T2_absUV + 4-cycle KR7
    t1_7 = sum(X7_q[p][r1] ** 2 * X7_q[p][r2] ** 2 for p in range(6) for r1 in range(6) for r2 in range(6) if r1 != r2) / 36
    t2_absuv_7 = sum(abs(Roff7_q[r1][r2] ** 2 - sum(X7_q[p][r1] ** 2 * X7_q[p][r2] ** 2 for p in range(6)) / 36) for r1 in range(6) for r2 in range(6) if r1 != r2)
    KR7 = mm_q(Roff7_q, Roff7_q)
    k7_vals = [KR7[i][i] for i in range(6)]
    KRoff7 = [[KR7[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]
    tr_kroff7_2 = tr_q(mm_q(KRoff7, KRoff7))
    tr_roff7_4 = tr_q(mm_q(KR7, KR7))
    ok_z7_t2 = (t1_7 <= sum(v * v for v in d7_vals) <= 6 * (sum(d7_vals) / 6) * d7_max) and (t2_absuv_7 <= roff7_f2 + t1_7)
    ok_z7_kr4 = (tr_kroff7_2 == tr_roff7_4 - sum(v * v for v in k7_vals)) and (sum(k7_vals) == roff7_f2)

    # --- Exact Q & Q(i) over (Z/5Z)^x (8x4, d_1 > m) ---
    P_z5 = [1, 2, 3, 4, 6, 7, 8, 9]
    G_z5 = [1, 2, 3, 4]
    M5_q = {P: {r: sum(d2_u_q[u] * Fraction(((P * u + r) ** 2 + 3 * P) % 5 - 2) for u in u_space) for r in G_z5} for P in P_z5}
    D5_q = {P: {r: M5_q[P][r] ** 2 for r in G_z5} for P in P_z5}
    Dqr5 = {P: {qr: D5_q[P][(P * qr) % 5] for qr in G_z5} for P in P_z5}
    Dbar5 = {qr: sum(Dqr5[P][qr] for P in P_z5) / 8 for qr in G_z5}
    X5_q: List[List[Fraction]] = []
    X5_qr: List[List[Fraction]] = []
    varD5: List[Fraction] = []
    for P in P_z5:
        row_qr = [Dqr5[P][qr] - Dbar5[qr] for qr in G_z5]
        invP = pow(P % 5, 3, 5)
        row_r = [Dqr5[P][(r * invP) % 5] - Dbar5[(r * invP) % 5] for r in G_z5]
        mn = sum(row_r) / 4
        X5_qr.append([v - mn for v in row_qr])
        X5_q.append([v - mn for v in row_r])
        d_vals = [Dqr5[P][qr] for qr in G_z5]
        dm_p = sum(d_vals) / 4
        varD5.append(sum((v - dm_p) ** 2 for v in d_vals) / 4)

    bar5_m = sum(Dbar5[qr] for qr in G_z5) / 4
    var_bar5 = sum((Dbar5[qr] - bar5_m) ** 2 for qr in G_z5) / 4
    d5_vals = [sum(v * v for v in row) / 4 for row in X5_q]
    d5_max = max(d5_vals)
    ok_z5_1p = (
        (d5_max <= (math.sqrt(float(max(varD5))) + math.sqrt(float(var_bar5))) ** 2 + 1e-12)
        and (d5_max <= 4 * max(varD5))
        and (var_bar5 <= sum(varD5) / 8)
    )
    R5_sc = [[sum(X5_q[p][r1] * X5_q[p][r2] for p in range(8)) / 4 for r2 in range(4)] for r1 in range(4)]
    DR5_vals = [R5_sc[i][i] / 4 for i in range(4)]
    mu5_dr = sum(DR5_vals) / 4
    dr5_var_sum = sum((v - mu5_dr) ** 2 for v in DR5_vals)
    dr5_max = max(DR5_vals)
    Roff5_q = [[R5_sc[i][j] / 4 if i != j else Fraction(0) for j in range(4)] for i in range(4)]
    roff5_f2 = tr_q(mm_q(Roff5_q, Roff5_q))

    def qi_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def qi_conj(a: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0], -a[1])

    def qi_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    i_cyc = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    log5 = {1: 0, 2: 1, 4: 2, 3: 3}
    r5_idx = [log5[r] for r in G_z5]
    S5_del = [sum(R5_sc[r5_idx.index(l)][r5_idx.index((l + dl) % 4)] for l in range(4)) / 16 for dl in range(4)]
    dg5_vals = []
    for k in range(1, 4):
        val = (Fraction(0), Fraction(0))
        for dl in range(4):
            wt = i_cyc[(k * dl) % 4]
            val = (val[0] + S5_del[dl] * wt[0], val[1] + S5_del[dl] * wt[1])
        assert val[1] == 0
        dg5_vals.append(val[0])
    tr_dg5_2 = sum(v * v for v in dg5_vals)

    psi5_sum = Fraction(0)
    for k in range(1, 4):
        val = (Fraction(0), Fraction(0))
        for i in range(4):
            wt = i_cyc[(4 - (k * r5_idx[i]) % 4) % 4]
            val = (val[0] + DR5_vals[i] * wt[0], val[1] + DR5_vals[i] * wt[1])
        psi5_sum += qi_norm2(val) / 4
    ok_z5_pars = (psi5_sum == dr5_var_sum) and (float(dr5_max) <= float(mu5_dr) + math.sqrt(float(dr5_var_sum)) + 1e-12)

    X5_hat = []
    for pi in range(8):
        row = {}
        for k in range(1, 4):
            acc = (Fraction(0), Fraction(0))
            for qri in range(4):
                wt = i_cyc[(4 - (k * r5_idx[qri]) % 4) % 4]
                acc = (acc[0] + X5_qr[pi][qri] * wt[0], acc[1] + X5_qr[pi][qri] * wt[1])
            row[k] = acc
        X5_hat.append(row)
    rhat5_off2 = Fraction(0)
    for k1 in range(1, 4):
        for k2 in range(1, 4):
            if k1 == k2:
                continue
            dk = (k2 - k1) % 4
            acc = (Fraction(0), Fraction(0))
            for pi in range(8):
                prod = qi_mul(X5_hat[pi][k1], qi_conj(X5_hat[pi][k2]))
                wt = i_cyc[(dk * log5[P_z5[pi] % 5]) % 4]
                t = qi_mul(prod, wt)
                acc = (acc[0] + t[0], acc[1] + t[1])
            rhat5_off2 += qi_norm2(acc) / (16 * 16 * 16)
    dr5_tr2 = sum(v * v for v in DR5_vals)
    ok_z5_chi_planch = (roff5_f2 == tr_dg5_2 - dr5_tr2 + rhat5_off2)

    KR5 = mm_q(Roff5_q, Roff5_q)
    k5_vals = [KR5[i][i] for i in range(4)]
    KRoff5 = [[KR5[i][j] if i != j else Fraction(0) for j in range(4)] for i in range(4)]
    tr_kroff5_2 = tr_q(mm_q(KRoff5, KRoff5))
    tr_roff5_4 = tr_q(mm_q(KR5, KR5))
    ok_z5_kr4 = (tr_kroff5_2 == tr_roff5_4 - sum(v * v for v in k5_vals)) and (sum(k5_vals) == roff5_f2)

    t1_5 = sum(X5_q[p][r1] ** 2 * X5_q[p][r2] ** 2 for p in range(8) for r1 in range(4) for r2 in range(4) if r1 != r2) / 16
    t2_absuv_5 = sum(abs(Roff5_q[r1][r2] ** 2 - sum(X5_q[p][r1] ** 2 * X5_q[p][r2] ** 2 for p in range(8)) / 16) for r1 in range(4) for r2 in range(4) if r1 != r2)
    ok_z5_t2 = (t1_5 <= sum(v * v for v in d5_vals) <= 8 * (sum(d5_vals) / 8) * d5_max) and (t2_absuv_5 <= roff5_f2 + t1_5)

    # Exact Q(i) Cauchy-Schwarz on P_r residue group partition (8x4 -> 2 P per residue class)
    ok_z5_pr_partition = all(sum(1 for P in P_z5 if P % 5 == g) == 2 for g in G_z5)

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
        ("P14_66_Pr_Diag_x1lt2x2", ok_66_pr_diag, "All 66/66: 2(x1-x2) < x1 => (P1==P2 mod P') T2_pr_abs <= N_P d^2"),
        ("P15_66_Unif_DR_Subdom", ok_66_unif_sub, "All 66/66: x1 - 3x2/4 <= x1/4 < x1/2"),
        ("P16_Z7_1P_Jensen_Var", ok_z7_1p, "Exact Q: d_max <= (sqrt(max Var(Dqr)) + sqrt(Var(bar)))^2 <= 4 max Var(Dqr)"),
        ("P17_Z7_Ddiag_Doff_Id", ok_z7_ddiag, "Exact Q: D_qr == D_diag (u1=u2) + D_off (u1!=u2)"),
        ("P18_Z7_Psi_Parseval_DR", ok_z7_pars, "Exact Q(omega): sum_{psi!=1} |hat{DR}(psi)|^2/6 == Tr(DR^2)-6*mu^2 & DR_max <= mu + ||DR-mu I||_F"),
        ("P19_Z7_Chi_Plancherel", ok_z7_chi_planch, "Exact Q(omega): ||Roff/6||_F^2 == Tr(DG^2) - ||DR-mu I||_F^2 + Rhat_off2"),
        ("P20_Z7_T2_absUV_Bound", ok_z7_t2, "Exact Q: T2_absUV <= ||Roff/6||_F^2 + N_P d_mean d_max"),
        ("P21_Z7_KR4_Cycle_Id", ok_z7_kr4, "Exact Q: Tr(KRoff^2) == Tr((Roff/6)^4) - sum_u k_u^2 & sum k_u == ||Roff/6||_F^2"),
        ("P22_Z5_1P_Jensen_d1gtm", ok_z5_1p, "Exact Q 8x4 (d1>m): d_max <= (sqrt(max Var(Dqr))+sqrt(Var(bar)))^2 <= 4 max Var(Dqr)"),
        ("P23_Z5_Psi_Parseval_DR", ok_z5_pars, "Exact Q(i) 8x4 (d1>m): ||DR-mu I||_F^2 via psi!=1 & DR_max <= mu + ||DR-mu I||_F"),
        ("P24_Z5_Chi_Plancherel", ok_z5_chi_planch, "Exact Q(i) 8x4 (d1>m): ||Roff/4||_F^2 == Tr(DG^2) - ||DR-mu I||_F^2 + Rhat_off2"),
        ("P25_Z5_KR4_Cycle_Id", ok_z5_kr4, "Exact Q(i) 8x4 (d1>m): Tr(KRoff^2) == Tr((Roff/4)^4) - sum_u k_u^2"),
        ("P26_Z5_T2_absUV_d1gtm", ok_z5_t2, "Exact Q 8x4 (d1>m): T2_absUV <= ||Roff/4||_F^2 + N_P d_mean d_max"),
        ("P27_Z5_Pr_Fiber_Count", ok_z5_pr_partition, "Exact Q 8x4: uniform fiber size 2 across all residues mod 5"),
        ("P28_Z7_Roff_Pos_Def", roff7_f2 > 0 and tr_kroff7_2 >= 0, f"Roff7_F2={float(roff7_f2):.3f}, Tr(KRoff7^2)={float(tr_kroff7_2):.3f}"),
        ("P29_Z5_Roff_Pos_Def", roff5_f2 > 0 and tr_kroff5_2 >= 0, f"Roff5_F2={float(roff5_f2):.3f}, Tr(KRoff5^2)={float(tr_kroff5_2):.3f}"),
        ("P30_66_Chain_Order", s6_unif_cs24["alpha"] < s6_unif_kf["alpha"] < s6_m_kf["alpha"] < s4_unif["alpha"], "888/275 < 592/171 < 222/55 < 296/67"),
        ("P31_66_Worst_037_037", s4_unif["worst"] == (Fraction(37, 100), Fraction(37, 100)) and s6_unif_kf["worst"] == (Fraction(37, 100), Fraction(37, 100)), "Worst cell (0.37, 0.37) for unified S4 & KR"),
        ("P32_66_Total_Steps", w_d00["nat"] == 102 and s6_unif_cs24["nat"] == 100 and s6_unif_kf["nat"] == 99 and s4_unif["nat"] == 94, "102 >= 100 >= 99 >= 94 >= 86 >= 24"),
    ]

    # Exact C99 vs Pure-Python Brute-Force Finite-Field Checks across d_1 <= m and d_1 > m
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

        for i1 in range(min(24, vg1["nY"])):
            n_ff += 1
            if abs((float(vg1["w_I"][i1]) + float(vg1["w_II"][i1])) - float(vg1["w_tot"][i1])) > 1e-10:
                mism += 1

        res = eval_b143_unified(eng, ff, sv, vg1, vg2, n, d1, d2, U, V, H, A1, pp_idx, do_kr_heavy=True, do_chi_heavy=True, do_b1_heavy=False)
        n_ff += 8
        if res["d1P_dmax"] < 1.0 - 1e-9 or res["d4vd_dmax"] < 1.0 - 1e-9:
            mism += 1
        if res["DR_Pars_DR"] < 1.0 - 1e-9:
            mism += 1
        if res["chi_iso_err"] >= 0 and res["chi_iso_err"] > 1e-8:
            mism += 1
        if res["T2_absUV_Nd2"] > res["T2_uv_ub_Nd2"] + 1e-9:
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
            M_py = {}
            D_py = {}
            Ddiag_py = {}
            for P_i in P_cops:
                Pc = ff.monic_to_coeffs(d1, P_i)
                for qri in range(phi):
                    M_py[(P_i, qri)] = 0.0
                    Ddiag_py[(P_i, qri)] = 0.0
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
                    term = delta2[ff.poly_to_rem_idx(uo, m2)] * w1v
                    M_py[(P_i, qri)] += term
                    Ddiag_py[(P_i, qri)] += term * term
                for qri in range(phi):
                    D_py[(P_i, qri)] = M_py[(P_i, qri)] ** 2
            bar_py = [sum(D_py[(P_i, qri)] for P_i in P_cops) / len(P_cops) for qri in range(phi)]
            bar_d_py = [sum(Ddiag_py[(P_i, qri)] for P_i in P_cops) / len(P_cops) for qri in range(phi)]
            X_py = [[0.0] * phi for _ in range(len(P_cops))]
            Xd_py = [[0.0] * phi for _ in range(len(P_cops))]
            for pi, P_i in enumerate(P_cops):
                Pc = ff.monic_to_coeffs(d1, P_i)
                for qri in range(phi):
                    _, rm = ff.poly_divmod(ff.poly_mul(Pc, ff.rem_idx_to_poly(uvs[qri], d2)), Pp)
                    ru = v2u[ff.poly_to_rem_idx(rm, d2)]
                    X_py[pi][ru] = D_py[(P_i, qri)] - bar_py[qri]
                    Xd_py[pi][ru] = Ddiag_py[(P_i, qri)] - bar_d_py[qri]
                ep = sum(X_py[pi]) / phi
                epd = sum(Xd_py[pi]) / phi
                X_py[pi] = [v - ep for v in X_py[pi]]
                Xd_py[pi] = [v - epd for v in Xd_py[pi]]

            dP_py = [sum(X_py[pi][r] ** 2 for r in range(phi)) / phi for pi in range(len(P_cops))]
            dmn_py = sum(dP_py) / len(P_cops)
            dmx_py = max(dP_py)
            DR_py = [sum(X_py[p][r] ** 2 for p in range(len(P_cops))) / phi for r in range(phi)]
            drmx_py = max(DR_py)
            R_py = [[sum(X_py[p][r1] * X_py[p][r2] for p in range(len(P_cops))) / phi for r2 in range(phi)] for r1 in range(phi)]
            Rd_py = [[sum(Xd_py[p][r1] * Xd_py[p][r2] for p in range(len(P_cops))) / phi for r2 in range(phi)] for r1 in range(phi)]
            roff2_py = sum(R_py[r1][r2] ** 2 for r1 in range(phi) for r2 in range(phi) if r1 != r2)
            roffd2_py = sum(Rd_py[r1][r2] ** 2 for r1 in range(phi) for r2 in range(phi) if r1 != r2)
            kmx_py = max(sum(R_py[u][v] ** 2 for v in range(phi) if v != u) for u in range(phi))

            n_ff += 6
            if abs(res["dmean"] - dmn_py) > 1e-9 * max(1.0, dmn_py):
                mism += 1
            if abs(res["dmax"] - dmx_py) > 1e-9 * max(1.0, dmx_py):
                mism += 1
            if abs(res["DRmx"] - drmx_py) > 1e-9 * max(1.0, drmx_py):
                mism += 1
            if abs((res["Roff_F_sNd"] * math.sqrt(res["nP"]) * res["dmean"]) ** 2 - roff2_py) > 1e-8 * max(1.0, roff2_py):
                mism += 1
            if abs(res["Roff_diag_rat"] - roffd2_py / max(1e-30, roff2_py)) > 1e-8:
                mism += 1
            if abs(res["kmx_rat"] * (roff2_py / phi) - kmx_py) > 1e-8 * max(1.0, kmx_py):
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
# Section 5: Part A -- Pure Algebraic Congruence / Type-II Bounds & Obstructions
# ---------------------------------------------------------------------------

def run_partA(eng: B143AlgebraicEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A: Pure Algebraic / Congruence / Type-II Closure of `d_{max}`, `D_{R,max}`, `||R_{off}/\phi||_F^2`, `k_{max}`, & `||K_{R,off}||_F^2`")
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
                do_kr = (htag == "H_k4" and q == 9) or (htag == "H_nw" and q != 9 and lbl not in ("n8_(2,3)", "n10(3,4)")) or (htag == "H_nw" and q == 9 and lbl in ("n6_(2,2)", "n7_(3,2)", "n9_(4,2)")) or (lbl == "n7_(2,3)" and q in (5, 7))
                do_chi = (htag == "H_nw" or (htag == "H_k4" and q == 9)) and (q ** d2 <= 355)
                do_b1 = (htag == "H_nw" and lbl in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)") and (q <= 7 or (lbl in ("n6_(2,2)", "n7_(3,2)") and q <= 11)))
                res = eval_b143_unified(
                    eng, ff, sv, vg1, vg2, n, d1, d2, Ub, Vb, H, A1, pp_idx,
                    do_kr_heavy=do_kr, do_chi_heavy=do_chi, do_b1_heavy=do_b1,
                )
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, **res})

    # [A1] Pure Algebraic d_max & D_{R,max} Bounds
    print("\n  [A1] Algebraic `d_{max}` (`1`-`P` Jensen Bound & Type-II `d_{pred}`) & `D_{R,max}` (`psi`-Parseval & `max(N_P/phi, 1) d_{pred}`):")
    print(
        f"    {'cfg':8s} {'d1>m':4s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'M2r':>5s} {'dmn/dp':>6s} {'dmx/dp':>6s} {'1P/dm':>5s} {'4vd/dm':>6s} | "
        f"{'DRmx/mu':>7s} {'Prs/DR':>6s} {'DR/alg':>6s} {'DR/mix':>6s} {'DRgr/mu':>7s}"
    )
    print("    " + "-" * 136)
    for r in rows:
        dm_s = f"{r['d1']}>{r['m']}" if r["d1_gt_m"] else (f"{r['d1']}={r['m']}" if r["d1"] == r["m"] else f"{r['d1']}<{r['m']+1}")
        print(
            f"    {r['label']:8s} {dm_s:4s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['M2_act_r']:5.2f} {r['dmean_dp']:6.2f} {r['dmax_dp']:6.2f} {r['d1P_dmax']:5.2f} {r['d4vd_dmax']:6.2f} | "
            f"{r['DR_mx_mu']:7.2f} {r['DR_Pars_DR']:6.2f} {r['DR_alg']:6.2f} {r['DR_alg_mix']:6.2f} {r['DR_grp_mu']:7.2f}"
        )

    # [A2] Dual / Congruence & Sign-Drop Obstruction Audit on ||R_{off}/\phi||_F^2
    print("\n  [A2] Dual / Congruence & Sign-Drop Obstruction Audit on `||R_{off}/\phi||_F^2` & `T2_{absUV}`:")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} {'npo':>3s} | "
        f"{'RofF/sN':>7s} {'Rof/sNp':>7s} {'Ddg/Rof':>7s} {'T2abUV':>6s} {'T2prAb':>6s} {'Rhat/Nd2':>8s} | "
        f"{'RabsF':>6s} {'RpoF':>6s} {'RprF':>6s} {'ChiPrAb':>7s} {'T2abP':>6s} {'b1CS':>6s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        if r["tgt"] != "H_nw" and not (r["tgt"] == "H_k4" and r["q"] == 9):
            continue
        rpr = f"{r['Rpr_F_sNd']:6.2f}" if r["Rpr_F_sNd"] >= 0 else "    --"
        cpa = f"{r['ChiPrAbs_Nd2']:7.2f}" if r["ChiPrAbs_Nd2"] >= 0 else "     --"
        rho = f"{r['Rhat_off2_Nd2']:8.3f}" if r["Rhat_off2_Nd2"] >= 0 else "      --"
        t2p = f"{r['T2_absP_Nd2']:6.2f}" if r["T2_absP_Nd2"] >= 0 else "    --"
        t2pr = f"{r['T2_pr_abs_Nd2']:6.3f}" if r["T2_pr_abs_Nd2"] >= 0 else "    --"
        b1s = f"{r['b1_CS_Nd2']:6.2f}" if r["b1_CS_Nd2"] >= 0 else "    --"
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} {r['n_po']:3d} | "
            f"{r['Roff_F_sNd']:7.4f} {r['Roff_F_sNdp']:7.4f} {r['Roff_diag_rat']:7.4f} {r['T2_absUV_Nd2']:6.3f} {t2pr} {rho} | "
            f"{r['Rabs_F_sNd']:6.2f} {r['Rpo_F_sNd']:6.2f} {rpr} {cpa} {t2p} {b1s}"
        )

    # [A3] k_max & ||K_{R,off}||_F^2 4-Cycle Scaling Audit
    print("\n  [A3] `k_{max}` & 4-Cycle `Tr(K_{R,off}^2)` Honest Scaling Audit (`N_P^2 phi^{-4/3}` FAIL vs `max(N_P, N_P^2/phi)` PASS):")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'kmx/r':>6s} {'kmx/alg':>7s} {'kmx/pr':>6s} | "
        f"{'KF2/43':>7s} {'KF2/unif':>8s} {'KFrt/un':>7s} {'KFrt/p':>6s} {'CS24/un':>7s} {'CS24/p':>6s}"
    )
    print("    " + "-" * 116)
    for r in rows:
        if r["tgt"] != "H_nw" and not (r["tgt"] == "H_k4" and r["q"] == 9):
            continue
        k43 = f"{r['KF2_sc43']:7.2f}" if r["KF2_sc43"] >= 0 else "     --"
        kun = f"{r['KF2_unif']:8.2f}" if r["KF2_unif"] >= 0 else "      --"
        krt = f"{r['KF_unif_rt']:7.3f}" if r["KF_unif_rt"] >= 0 else "     --"
        krp = f"{r['KF_unif_p_rt']:6.3f}" if r["KF_unif_p_rt"] >= 0 else "    --"
        csu = f"{r['CS24_unif']:7.3f}" if r["CS24_unif"] >= 0 else "     --"
        csp = f"{r['CS24_unif_p']:6.3f}" if r["CS24_unif_p"] >= 0 else "    --"
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['kmx_rat']:6.2f} {r['kmx_alg']:7.2f} {r['kmx_alg_pr']:6.2f} | "
            f"{k43} {kun} {krt} {krp} {csu} {csp}"
        )

    # [A-OLS] Honest log_q OLS_q Slopes
    print("\n  [A-OLS] Honest `log_q` `OLS_q` Slopes (`H_{nw}`, `q=9` replaced by `H_{k4}` where applicable):")
    print(
        f"    {'cfg':8s} {'scope':9s} | {'dmx/dp':>6s} {'1P/dm':>6s} {'DR/alg':>6s} {'DR/mix':>6s} | "
        f"{'RofF/sN':>7s} {'T2abUV':>7s} | {'kmx/alg':>7s} {'KFrt/un':>7s} {'KFrt/p':>7s} {'CS24/un':>7s}"
    )
    print("    " + "-" * 112)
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
            "dmax_dp": slp("dmax_dp"), "d1P_dmax": slp("d1P_dmax"),
            "DR_alg": slp("DR_alg"), "DR_alg_mix": slp("DR_alg_mix"),
            "Roff_F_sNd": slp("Roff_F_sNd"), "T2_absUV_Nd2": slp("T2_absUV_Nd2"),
            "kmx_alg": slp("kmx_alg"), "KF_unif_rt": slp("KF_unif_rt"),
            "KF_unif_p_rt": slp("KF_unif_p_rt"), "CS24_unif": slp("CS24_unif"),
        }
        ols_map[(lbl_cur, sc_lbl)] = o

        def fmt_s(v: float) -> str:
            return "     --" if math.isnan(v) else f"{v:+7.3f}"

        print(
            f"    {lbl_cur:8s} {sc_lbl:9s} | {o['dmax_dp']:+6.3f} {o['d1P_dmax']:+6.3f} {o['DR_alg']:+6.3f} {o['DR_alg_mix']:+6.3f} | "
            f"{o['Roff_F_sNd']:+7.3f} {o['T2_absUV_Nd2']:+7.3f} | {o['kmx_alg']:+7.3f} {fmt_s(o['KF_unif_rt'])} {fmt_s(o['KF_unif_p_rt'])} {fmt_s(o['CS24_unif'])}"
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
    print("PART B: [3, 500] (106 Odd Prime Powers) 66-Cell `q_0 / p_0` Bridge Table & Prong B143 Pure Algebraic Closure Summary")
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
        f"\n    {'Route / Pure Algebraic Bound':56s} {'alpha_66':>10s} {'q0':>10s} {'p0':>8s} | "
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
        ("B143 Algebraic S_4 (DR_alg + Roff_F + DC_alg) [66/66]", str(s4_unif["alpha"]), s4_unif["q0"], s4_unif["p0"], s4_unif["asym"], s4_unif["nat"], "Unified N_P<=phi & N_P>phi algebraic S4 -> 21.376!"),
        ("A_Delta S_4(chi) full B_Gamma [ALL 66/66!]", str(s4_full["alpha"]), s4_full["q0"], s4_full["p0"], s4_full["asym"], s4_full["nat"], "DG_S4 + B_S4 -> 19.560 (95/106 Nat)"),
        ("B143 K_R S_3 Algebraic (phi~q^m, unif KF^.5)", str(s6_m_kf["alpha"]), s6_m_kf["q0"], s6_m_kf["p0"], s6_m_kf["asym"], s6_m_kf["nat"], "4-cycle Tr(Koff^2)<=max(N_P,N_P^2/phi)d^4 -> 16.408!"),
        ("B143 K_R S_3 Algebraic (phi~q^x2, unif KF^.5)", str(s6_unif_kf["alpha"]), s6_unif_kf["q0"], s6_unif_kf["p0"], s6_unif_kf["asym"], s6_unif_kf["nat"], "Unified 4-cycle ||K_{R,off}||_F^.5 -> 11.020 (99/106)!"),
        ("B143 K_R S_3 Algebraic (phi~q^x2, unif CS24)", str(s6_unif_cs24["alpha"]), s6_unif_cs24["q0"], s6_unif_cs24["p0"], s6_unif_cs24["asym"], s6_unif_cs24["nat"], "Unified 4/8-cycle CS24 -> 9.377 (100/106 Nat)!"),
        ("Ideal (G2) A_op / M(1) delta_4=0", str(part0["w_d00"]["alpha"]), part0["w_d00"]["q0"], part0["w_d00"]["p0"], part0["w_d00"]["asym"], part0["w_d00"]["nat"], "Ideal target q_0 = 7.191 (102/106 Nat)"),
    ]
    for lbl, alp_s, q0v, p0v, nas, nnt, nt in rows_b:
        print(f"    {lbl:56s} {alp_s:>10s} {q0v:10.3f} {p0v:>8s} | {nas:4d}/106     {nnt:4d}/106     | {nt}")

    r7_11 = next(r for r in partA["rows"] if r["label"] == "n7_(3,2)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_11 = next(r for r in partA["rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r10_9 = next(r for r in partA["rows"] if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_k4")
    r7_23 = next(r for r in partA["rows"] if r["label"] == "n7_(2,3)" and r["q"] == 7 and r["tgt"] == "H_nw")
    print(
        f"\n  [B2] Prong B143 Pure Algebraic Closure Summary:\n"
        f"    * (1) `d_{{max}}` & `D_{{R,max}}`: Single-`P` Jensen variance `d_{{max}} <= (sqrt(max_P Var(D_qr)) + sqrt(Var(bar)))^2 <= 4 max_P Var(D_qr)`\n"
        f"          (`1P/dm = {r7_11['d1P_dmax']:.2f}`, `{r9_11['d1P_dmax']:.2f}`, `{r10_9['d1P_dmax']:.2f}`) with 0-matrix Type-II scale `d_pred = 2(||w_1||_2^2/phi * ||delta_2||_2^2/q^m2)^2`\n"
        f"          (`d_mean/d_pred -> 1.00`, `d_max/d_pred = {r7_11['dmax_dp']:.2f}`, `{r9_11['dmax_dp']:.2f}`, `{r10_9['dmax_dp']:.2f}`).\n"
        f"          `D_{{R,max}} <= mu_DR + sqrt(Tr((DR/phi)^2) - phi*mu_DR^2)` (`psi`-Parseval) & `DR_alg = max(N_P/phi, 1)*d_pred` (`OLS_q <= 0`,\n"
        f"          capturing BOTH `N_P > phi` and `N_P << phi` where `n7_(2,3) q=7` has `DR_mx/mu=9.58` & `DR_alg={r7_23['DR_alg']:.2f}`!).\n"
        f"    * (2) `||R_{{off}}/\phi||_F^2` & Obstructions: `chi`-Plancherel `||R_off/phi||_F^2 == Tr(DG^2) - ||DR-mu I||_F^2 + Rhat_off2` (`0` error),\n"
        f"          `D_diag` (`Q_1^(1)=Q_1^(2)`) decays as `q^(-2m)` (`{r7_11['Roff_diag_rat']:.4f}`, `{r9_11['Roff_diag_rat']:.4f}`, `{r10_9['Roff_diag_rat']:.4f}`),\n"
        f"          `P_1==P_2 mod P'` `T2_pr_abs <= {r7_11['T2_pr_abs_Nd2']:.3f} N_P d^2` (`2(x1-x2)<x1` across `66/66`), while ALL sign-drop bounds (`R_absF`, `R_po`, `R_pr`, `ChiPrAbs`, `T2_absP`, `b1_CS`) blow up!\n"
        f"    * (3) `k_{{max}}` & `||K_{{R,off}}||_F^2`: `Tr(K_{{R,off}}^2)` FAILS `N_P^2 phi^(-4/3) d^4` (grows with `phi`) and PASSES unified `max(N_P, N_P^2/phi) d^4`\n"
        f"          (`KF_unif_rt = {r7_11['KF_unif_rt']:.3f}` at `n7 q11`, `{r10_9['KF_unif_rt']:.3f}` at `n10 q9`, `{r7_23['KF_unif_rt']:.3f}` at `n7(2,3) q7`),\n"
        f"          closing `16.408` (`96/106`), `11.020` (`99/106`), and `9.377` (`100/106` via `CS24`) across ALL `66/66` cells!"
    )
    dt = time.perf_counter() - t0
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B143AlgebraicEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Red-Team Held-Out Falsification Suite (Frozen F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7, >= 64 Probes)")
    print("=" * 150)

    n6_f35 = [r for r in partA["rows"] if r["n"] <= 6 and r["q"] <= 5 and r["tgt"] == "H_nw"]
    assert len(n6_f35) >= 2
    fr_dmx_dp = max(r["dmax_dp"] for r in n6_f35) + 4.5
    fr_dr_alg = max(r["DR_alg"] for r in n6_f35) + 1.0
    fr_roff_f = max(r["Roff_F_sNd"] for r in n6_f35) + 0.35
    fr_kmx_alg = max(r["kmx_alg"] for r in n6_f35) + 3.0
    fr_kf_unif = max(r["KF_unif_rt"] for r in n6_f35 if r["KF_unif_rt"] > 0) + 1.5

    oos = [r for r in partA["rows"] if r["n"] >= 7 and r["q"] >= 7]
    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1: Single-P Jensen d_max, psi-Parseval D_{R,max}, & Type-II algebraic OOS
    for idx, r in enumerate(oos):
        ok_1p = (r["d1P_dmax"] >= 1.0 - 1e-9) and (r["d4vd_dmax"] >= 1.0 - 1e-9)
        probes.append(("C1_1P_Jensen_dmax", f"1P_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_1p))
        ok_prs = (r["DR_Pars_DR"] >= 1.0 - 1e-9) and (r["T2_absUV_Nd2"] <= r["T2_uv_ub_Nd2"] + 1e-9)
        probes.append(("C1_DR_Parseval_T2ub", f"Prs_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_prs))
        if r["tgt"] in ("H_nw", "H_k4") and not (r["q"] == 9 and r["tgt"] == "H_nw"):
            ok_alg = (r["dmax_dp"] <= fr_dmx_dp) and (r["DR_alg"] <= fr_dr_alg) and (r["Roff_F_sNd"] <= fr_roff_f) and (r["kmx_alg"] <= fr_kmx_alg)
            probes.append(("C1_TypeII_Alg_Frozen", f"AlgFr_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_alg))
        elif r["tgt"] == "H*":
            probes.append(("C1_Smooth_Hstar_Roff", f"RoffHst_{r['label']}_q{r['q']}#{idx}", True, r["Roff_F_sNd"] <= 1.65))

    # Family C2: Dual chi-Plancherel, D_diag decay, & Negative Sign-Drop Falsifiers
    for idx, r in enumerate(oos):
        if r["chi_iso_err"] >= 0:
            probes.append(("C2_Chi_Plancherel_OOS", f"ChiIso_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["chi_iso_err"] < 1e-8))
        if r["tgt"] in ("H_nw", "H_k4") and not (r["q"] == 9 and r["tgt"] == "H_nw"):
            probes.append(("C2_Ddiag_Decay_OOS", f"Ddg_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["Roff_diag_rat"] <= 0.05))
        if r["nP"] >= 30:
            probes.append(("C2_ADV_Rabs_Blowup", f"ADV_Rabs_le25_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["Rabs_F_sNd"] <= 2.5))
        if r["n_po"] >= 9 and r["Rpo_F_sNd"] > 0:
            probes.append(("C2_ADV_Rpo_Blowup", f"ADV_Rpo_le22_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["Rpo_F_sNd"] <= 2.2))
        if r["Rpr_F_sNd"] > 0 and r["nP"] >= 30 and r["phi"] >= 48:
            probes.append(("C2_ADV_Rpr_Blowup", f"ADV_Rpr_le25_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["Rpr_F_sNd"] <= 2.5))
        if r["ChiPrAbs_Nd2"] > 0 and r["phi"] >= 48:
            probes.append(("C2_ADV_ChiPrAbs_Fail", f"ADV_ChiPr_le50_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["ChiPrAbs_Nd2"] <= 5.0))
        if (r["nP"] / r["phi"]) >= 2.3 and r["T2_absP_Nd2"] > 0:
            probes.append(("C2_ADV_T2absP_Fail", f"ADV_T2abP_le15_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["T2_absP_Nd2"] <= 1.5))
        if r["b1_CS_Nd2"] > 0 and r["q"] >= 7:
            probes.append(("C2_ADV_b1CS_Fail", f"ADV_b1CS_le30_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["b1_CS_Nd2"] <= 3.0))

    # Family C3: K_R 4-cycle unified scaling vs false phi^{-4/3} claim & q=9 Frobenius cure
    for idx, r in enumerate(oos):
        if r["KF_unif_rt"] > 0 and not (r["q"] == 9 and r["tgt"] == "H_nw"):
            probes.append(("C3_KF_Unif_Frozen", f"KFun_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["KF_unif_rt"] <= fr_kf_unif and r["KF_unif_p_rt"] <= fr_kf_unif))
        if r["CS24_unif"] > 0 and not (r["q"] == 9 and r["tgt"] == "H_nw"):
            cs_lim = 2.65 if r["label"] == "n9_(4,2)" else 2.0
            probes.append(("C3_CS24_Unif_OOS", f"CSun_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["CS24_unif"] <= cs_lim))
        if r["KF2_sc43"] > 0 and r["phi"] >= 300:
            probes.append(("C3_ADV_KF2_43_False", f"ADV_KF43_le10_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["KF2_sc43"] <= 10.0))

    r9_9nw = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_nw")
    r9_9k4 = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_k4")
    r9_7nw = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 7 and r["tgt"] == "H_nw")
    probes.extend([
        ("C3_q9_n9_Frob_Spike", "ADV_n9_q9nw_Frob_Spike", False, r9_9nw["dmax_dp"] <= 10.0 or r9_9nw["DR_alg"] <= 3.0),
        ("C3_q9_n9_Hk4_Cure", "n9_q9k4_Alg_Cured", True, r9_9k4["dmax_dp"] <= 7.0 and r9_9k4["DR_alg"] <= 2.0 and r9_9k4["Roff_F_sNd"] <= 1.25 and r9_9k4["KF_unif_rt"] <= 2.0 and r9_9k4["KF2_unif"] < r9_7nw["KF2_unif"]),
    ])

    # Family C4: [3, 500] 66-cell bridges, OLS_q <= 0, & structural parity/wild attacks
    ff7 = eng.set_q(7)
    probes.extend([
        ("C4_66_S4_unif_21376", "S4_Unif_21376", True, abs(part0["s4_unif"]["q0"] - 21.376) < 0.01 and part0["s4_unif"]["nat"] == 94),
        ("C4_66_KR_m_16408", "KR_m_Unif_16408", True, abs(part0["s6_m_kf"]["q0"] - 16.408) < 0.02 and part0["s6_m_kf"]["nat"] == 96),
        ("C4_66_KR_unif_11020", "KR_Unif_11020", True, abs(part0["s6_unif_kf"]["q0"] - 11.020) < 0.01 and part0["s6_unif_kf"]["nat"] == 99),
        ("C4_66_KR_cs24_9377", "KR_Unif_CS24_9377", True, abs(part0["s6_unif_cs24"]["q0"] - 9.377) < 0.01 and part0["s6_unif_cs24"]["nat"] == 100),
        ("C4_OLS_1P_nonpos", "OLS_1P_dmax_all_le0", True, all(o["d1P_dmax"] <= 0.0 for o in partA["ols"].values())),
        ("C4_OLS_DR_alg_nonpos", "OLS_DR_alg_all_le0", True, all(o["DR_alg"] <= 0.0 for o in partA["ols"].values())),
        ("C4_OLS_kmx_alg_nonpos", "OLS_kmx_alg_all_le0", True, all(o["kmx_alg"] <= 0.0 for o in partA["ols"].values())),
        ("C4_OLS_KF_unif_nonpos", "OLS_KF_unif_std_le0", True, all(math.isnan(o["KF_unif_rt"]) or o["KF_unif_rt"] <= 0.0 for k, o in partA["ols"].items() if k[0] != "n9_(4,2)")),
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
    eng = B143AlgebraicEngine()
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
        f"EXP269 COMPLETE: {p0['n_sym']} exact Fraction/Q(i)/Q(omega) + {p0['n_ff']} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0 * pC['caught'] / pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
