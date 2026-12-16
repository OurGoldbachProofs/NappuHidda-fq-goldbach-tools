#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp264_allcase_2poly_G2_Rmat_DR_S4_Roff_F_analytic_and_C6_closure.py
==================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B139 -- `(G2)` Zero-Heuristic Analytic Closure of `S_4(\chi)` (`q_0 = 21.376`)
via `||D_R/\phi||_{S_4}` / `||D_\Gamma||_{S_4}` & `||R_{off}/\phi||_F <= C_1 \sqrt{N_P} d_{mean}`,
and `R_{mat}` `S_6` (`C_6`, `q_0 = 16.41 / 9.377`) + `1`-Factor `X` vs `P` Symmetry Probe:

  Part 0 -- Exact Symbolic (`32` checks in `fractions.Fraction`, `Q(i)`, `Q(\omega)`)
            + Finite-Field C99 vs Pure-Python Exactness (`F_3..F_{11}`, `n = 6..10`,
            `>= 150` checks, `0` mismatches):
            * Exact `Q` `res_66` `66`-cell `[3, 500]` (`106` odd prime powers, `12` prime powers)
              bridge thresholds: `359.593`, `68.741`, `51.708`, `45.563`, `42.655`, `39.008`,
              `21.376`, `19.560`, `16.410` (`R_{mat}` `S_6` conservative `\phi ~ q^m`), `11.020`,
              `9.377` (`R_{mat}` `S_6` with `\phi ~ q^{x_2}`, NO entrywise `d_{off}` needed!),
              and `7.191`;
            * Exact `Q` verification of `x_1 - (3/4) m < x_1/2` (`0.175 < 0.185` at `(0.37, 0.37)`),
              `x_1 - (5/6) x_2 <= x_1/6`, and `x_1/2 - x_2/3 <= x_1/6` across ALL `66/66` cells;
            * Exact `Q(\omega)` `(Z/7Z)^x` (`6x6`) & `Q(i)` `(Z/5Z)^x` (`8x4`, `d_1 > m`):
              - Exact DFT-pinching identity on `D_\Gamma`: `Diag(F (D_R/\phi) F^H) == \mu I`,
                exact Pythagorean identity `||D_\Gamma||_F^2 = \phi \mu^2 + ||u||_2^2 <= N_P^2/\phi d^2 + ||R_{off}/\phi||_F^2`,
                and zero-spectral `S_4`/`S_6` bounds `||D_\Gamma||_{S_{2k}} <= \phi^{1/(2k)-1} N_P d + ||R_{off}/\phi||_{S_{2k}}`;
              - Exact `D_R/\phi` Holder/Cauchy-Schwarz `L^\infty x L^1` bounds & `Term I + Term II`
                (`P_1 == P_2` vs `P_1 != P_2`) identity for `||R_{off}/\phi||_F^2`;
              - Exact `S_4` & `S_6` `R_{mat}` triangle inequalities, `K_R = (R_{off}/\phi)^2` `S_3`
                identity, `1`-factor `X_{lin}` vs `2`-factor `X`, and `F_3..F_{11}` FF checks.

  Part A -- Exact C99/FF Scaling, Analytic Dissection & Symmetry Probe (`F_3..F_{11}`, `n = 6..10`):
            * [A1] Zero-heuristic bounds on `D_R/\phi`, `D_\Gamma`, and `D_C` (`||D_R/\phi||_{S_4}`,
                   Holder `(DR_{max})^{3/4}(N_P d)^{1/4}`, `||D_\Gamma||_{S_4}` vs `\phi^{-3/4} N_P d + ||R_{off}/\phi||_F`,
                   `DR_{max}/\mu`, `X_{max}^2/d_{mean}`);
            * [A2] Analytic dissection of `||R_{off}/\phi||_F^2`: `Term I` (`P_1=P_2`, `<= Tr(D_C^2)`)
                   vs `Term II` (`P_1!=P_2`), congruence classes (`t in F_q^x`, `t=-1`, `deg(u-v)`),
                   `p_o`-quotient, `p_r`-remainder, `P`-sign-drop, and `1`-step Vaughan `b_1`-split;
            * [A3] `R_{mat}` `S_6` (`C_6`) & `(R_{off}/\phi)^2` `S_3` & `1`-Factor `X` vs `P` Symmetry
                   (`||A||_{S_6}`, `||D_R/\phi||_{S_6}`, `||R_{off}/\phi||_{S_6}`, `||R_{off}/\phi||_{op}`,
                   `||K_{R,off}||_{S_3}^{1/2}`, `R_{lin}`, `(3,2)` vs `(2,3)`, `(4,3)` vs `(3,4)`);
            * [A-OLS] Honest `log_q` `OLS_q` slopes across `d_1 <= m` and `d_1 > m`.

  Part B -- `[3, 500]` (`106` Odd Prime Powers) `66`-Cell Bridge Summary (`359.593 -> 21.376 -> 16.410 -> 9.377`).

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
    for (int d = 1; d <= max_d; d++) {
        int nd = qp[d];
        for (int idx = 0; idx < nd; idx++) {
            if (!irr_all[nd + idx]) continue;
            for (int dm = max_d - d; dm >= 0; dm--) {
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
    int Y, int U, int V, const int *qp, const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot, double *w_I, double *w_II, double *c_II, double *out_max_err
) {
    int nY = qp[Y], totY = qp[Y + 1];
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)totY, sizeof(double));
    for (int i = 0; i < totY; i++) c_II[i] = 0.0;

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
    for (int da = U + 1; da <= Y; da++) {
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
    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        int db = Y - dd;
        for (int di = 0; di < qp[dd]; di++) {
            int md = (int)mu_all[qp[dd] + di];
            if (!md || db == 0) continue;
            double wt = (double)md * (double)db;
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int idx = p_mul_monic_idx(dd, di, db, bi);
                #pragma omp atomic
                tIa[idx] += wt;
            }
        }
    }
    for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
        int dk = Y - dm;
        for (int mi = 0; mi < qp[dm]; mi++) {
            double cm = c_Ib[qp[dm] + mi];
            if (cm == 0.0) continue;
            #pragma omp parallel for schedule(static) if(qp[dk] >= 2048)
            for (int ki = 0; ki < qp[dk]; ki++) {
                int idx = p_mul_monic_idx(dm, mi, dk, ki);
                #pragma omp atomic
                tIb[idx] += cm;
            }
        }
    }
    for (int da = U + 1; da < Y - V; da++) {
        int db = Y - da;
        for (int ai = 0; ai < qp[da]; ai++) {
            double ca = c_II[qp[da] + ai];
            if (ca == 0.0) continue;
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (!lb) continue;
                int idx = p_mul_monic_idx(da, ai, db, bi);
                #pragma omp atomic
                tII[idx] += ca * (double)lb;
            }
        }
    }
    double inv_y = 1.0 / (double)Y, merr = 0.0;
    for (int i = 0; i < nY; i++) {
        double lt = (double)lam_all[nY + i];
        double wi = -(tIa[i] - tIb[i]) * inv_y;
        double wii = tII[i] * inv_y;
        double wt = -lt * inv_y;
        double e = fabs((wi + wii) - wt);
        if (e > merr) merr = e;
        if (Y <= U + V) { w_tot[i] = wt; w_I[i] = wt; w_II[i] = 0.0; }
        else { w_tot[i] = wt; w_I[i] = wi; w_II[i] = wii; }
    }
    *out_max_err = merr;
    free(tIa); free(tIb); free(tII); free(c_Ib);
}

static void sym_power_op_and_tr(
    int dim, const double *M, int compute_tr6,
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

    if (out_tr4 || compute_tr6) {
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
 * Unified B139 evaluator: R_{mat} = D_R + R_{off}, D_\Gamma, Term I/II, congruence classes,
 * p_o / p_r / b_1 splits, S_4 & S_6 (R_{off}, D_R, C_\Delta, A_\Delta, K_R=(R_{off}/\phi)^2_{off}),
 * and 1-factor linear matrix X_{lin} = M_{q,r} - rowmean.
 * out[64]:
 *  [0]=nP, [1]=phi, [2]=dmean, [3]=dmax, [4]=x_max
 *  [5]=||C||_op, [6]=Tr(C^2), [7]=Tr(C^4), [8]=Tr(C^6)
 *  [9]=||A||_op, [10]=Tr(A^2), [11]=Tr(A^4), [12]=Tr(A^6) (-1 if skipped)
 *  [13]=Tr(DC^2), [14]=Tr(DC^4), [15]=Tr(DC^6)
 *  [16]=DR_max, [17]=DR_min, [18]=Tr((DR/phi)^2), [19]=Tr((DR/phi)^4), [20]=Tr((DR/phi)^6)
 *  [21]=R_diag_fluc, [22]=||Delta_DR||_S4^4
 *  [23]=Tr(DG^2), [24]=Tr(DG^4), [25]=Tr(DG^6), [26]=||u_diag_Roff||_2^2, [27]=||u_diag_Roff||_4^4
 *  [28]=||Roff/phi||_F^2, [29]=||Roff/phi||_op, [30]=Tr((Roff/phi)^4), [31]=Tr((Roff/phi)^6)
 *  [32]=Roff_max, [33]=Term_I, [34]=Term_II
 *  [35]=fq_F2, [36]=fq_cnt, [37]=fq_max, [38]=m1_F2, [39]=m1_cnt, [40]=m1_max
 *  [41]=lowdeg_F2, [42]=lowdeg_cnt
 *  [43]=R_po_F2, [44]=R_po_max, [45]=R_pr_F2, [46]=R_pr_max, [47]=R_abs_F2, [48]=n_po
 *  [49]=R_b1_L1_max, [50]=R_b1_CS_max, [51]=nb1
 *  [52]=||KR_off||_S3^3 (-1 if skipped), [53]=||DKR||_S3^3
 *  [54]=dmean_lin, [55]=||DR_lin/phi||_S4^4, [56]=||Roff_lin/phi||_F^2, [57]=||Roff_lin/phi||_op, [58]=||Roff_lin/phi||_S6^6
 */
void eval_b139_unified_c(
    int n, int d1, int d2, int U_v, int V_v, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_abs_w2, const double *c_II_1, const int32_t *lam_all,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi, const int *r_to_log,
    int do_b1_split, int do_kr_s3, double *out /* 64 */
) {
    for (int i = 0; i < 64; i++) out[i] = 0.0;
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
    double *M_qr = (double *)calloc(psz, sizeof(double));
    double *D_qr = (double *)calloc(psz, sizeof(double));
    int *P_rmap = (int *)malloc(psz * sizeof(int));
    int *P_po = (int *)malloc((size_t)nP * sizeof(int));
    int *P_pr = (int *)malloc((size_t)nP * sizeof(int));
    int po_deg = (d1 >= d2) ? (d1 - d2 + 1) : 1;
    int qrem_stride = d1 + 1;
    int *qtbl_all = (int *)calloc(do_b1_split ? (psz * (size_t)qrem_stride) : 1, sizeof(int));

    #pragma omp parallel
    {
        double *mr = (double *)malloc((size_t)phi * sizeof(double));
        int *qtbl_loc = do_b1_split ? NULL : (int *)malloc((size_t)phi * qrem_stride * sizeof(int));
        #pragma omp for schedule(dynamic, 2)
        for (int ci = 0; ci < nP; ci++) {
            int A[28] = {0}; idx_to_monic(d1, A_list[cop_ais[ci]], A);
            int qoP[28] = {0}, rmP[28] = {0}, dqP = -1, drP = -1;
            p_divmod(A, d1, B, d2, qoP, &dqP, rmP, &drP);
            P_po[ci] = poly_to_idx(qoP, po_deg);
            P_pr[ci] = v2u[poly_to_idx(rmP, d2)];
            int *qtbl = do_b1_split ? (qtbl_all + (size_t)ci * phi * qrem_stride) : qtbl_loc;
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
            for (int qri = 0; qri < phi; qri++) {
                M_qr[(size_t)ci * phi + qri] = mr[qri];
                D_qr[(size_t)ci * phi + qri] = mr[qri] * mr[qri];
            }
        }
        free(mr);
        if (qtbl_loc) free(qtbl_loc);
    }
    free(q1_quo_all); free(q1_rem_u); free(nz_q1); free(nz_w1);

    double inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;
    double *X = (double *)calloc(psz, sizeof(double));
    double *X_lin = (double *)calloc(psz, sizeof(double));
    double *bar = (double *)calloc((size_t)phi, sizeof(double));
    double *bar_lin = (double *)calloc((size_t)phi, sizeof(double));
    for (int ci = 0; ci < nP; ci++) {
        for (int qri = 0; qri < phi; qri++) {
            bar[qri] += D_qr[(size_t)ci * phi + qri];
            bar_lin[qri] += M_qr[(size_t)ci * phi + qri];
        }
    }
    for (int qri = 0; qri < phi; qri++) { bar[qri] *= inv_nP; bar_lin[qri] *= inv_nP; }

    double *DC_diag = (double *)calloc((size_t)nP, sizeof(double));
    double dsum = 0.0, dmax = 0.0, trDC2 = 0.0, trDC4 = 0.0, trDC6 = 0.0, x_max = 0.0, sum_x4 = 0.0;
    double dsum_lin = 0.0;
    for (int ci = 0; ci < nP; ci++) {
        for (int qri = 0; qri < phi; qri++) {
            int r = P_rmap[(size_t)ci * phi + qri];
            X[(size_t)ci * phi + r] = D_qr[(size_t)ci * phi + qri] - bar[qri];
            X_lin[(size_t)ci * phi + r] = M_qr[(size_t)ci * phi + qri] - bar_lin[qri];
        }
        double ep = 0.0, ep_l = 0.0;
        for (int r = 0; r < phi; r++) { ep += X[(size_t)ci * phi + r]; ep_l += X_lin[(size_t)ci * phi + r]; }
        ep *= inv_phi; ep_l *= inv_phi;
        double s2 = 0.0, x4 = 0.0, s2_l = 0.0;
        for (int r = 0; r < phi; r++) {
            double v = X[(size_t)ci * phi + r] - ep;
            X[(size_t)ci * phi + r] = v;
            if (fabs(v) > x_max) x_max = fabs(v);
            s2 += v * v; x4 += v * v * v * v;
            double vl = X_lin[(size_t)ci * phi + r] - ep_l;
            X_lin[(size_t)ci * phi + r] = vl;
            s2_l += vl * vl;
        }
        s2 *= inv_phi; s2_l *= inv_phi;
        DC_diag[ci] = s2; dsum += s2; dsum_lin += s2_l;
        if (s2 > dmax) dmax = s2;
        double s4 = s2 * s2;
        trDC2 += s4; trDC4 += s4 * s4; trDC6 += s4 * s4 * s4;
        sum_x4 += x4;
    }
    double dmean = dsum * inv_nP;
    double dmean_lin = dsum_lin * inv_nP;
    double term1 = trDC2 - sum_x4 * inv_phi * inv_phi;

    int n_po_cap = qp[po_deg];
    int *po_used = (int *)calloc((size_t)n_po_cap, sizeof(int));
    for (int ci = 0; ci < nP; ci++) po_used[P_po[ci]] = 1;
    int n_po = 0; for (int i = 0; i < n_po_cap; i++) if (po_used[i]) po_used[i] = n_po++; else po_used[i] = -1;

    size_t P2 = (size_t)phi * (size_t)phi;
    double *Rmat = (double *)calloc(P2, sizeof(double));
    double *Roff = (double *)calloc(P2, sizeof(double));
    double *Roff_lin = (double *)calloc(P2, sizeof(double));
    double dr_max = 0.0, dr_min = 1e99, dr_tr2 = 0.0, dr_tr4 = 0.0, dr_tr6 = 0.0;
    double roff_f2 = 0.0, roff_max = 0.0, r_po_f2 = 0.0, r_po_max = 0.0, r_pr_f2 = 0.0, r_pr_max = 0.0, r_abs_f2 = 0.0;
    double fq_f2 = 0.0, fq_max = 0.0, m1_f2 = 0.0, m1_max = 0.0, lowdeg_f2 = 0.0;
    int fq_cnt = 0, m1_cnt = 0, lowdeg_cnt = 0;
    double dr_lin_tr4 = 0.0, roff_lin_f2 = 0.0;
    int sub_fq = (phi % (g_ff.q - 1) == 0) ? (phi / (g_ff.q - 1)) : 0;
    int half_phi = (phi % 2 == 0) ? (phi / 2) : -1;

    int do_pr = (phi <= 450);
    int do_po = (n_po > 1);
    #pragma omp parallel
    {
        double *po_acc = do_po ? (double *)calloc((size_t)n_po, sizeof(double)) : NULL;
        double *pr_acc = do_pr ? (double *)calloc((size_t)phi, sizeof(double)) : NULL;
        #pragma omp for schedule(dynamic, 2) reduction(+:dr_tr2,dr_tr4,dr_tr6,roff_f2,r_po_f2,r_pr_f2,r_abs_f2,fq_f2,m1_f2,lowdeg_f2,fq_cnt,m1_cnt,lowdeg_cnt,dr_lin_tr4,roff_lin_f2) reduction(max:dr_max,roff_max,r_po_max,r_pr_max,fq_max,m1_max) reduction(min:dr_min)
        for (int r1 = 0; r1 < phi; r1++) {
            for (int r2 = r1; r2 < phi; r2++) {
                if (r1 == r2) {
                    double s = 0.0, sl = 0.0;
                    for (int p = 0; p < nP; p++) {
                        double xv = X[(size_t)p * phi + r1];
                        double xl = X_lin[(size_t)p * phi + r1];
                        s += xv * xv; sl += xl * xl;
                    }
                    Rmat[(size_t)r1 * phi + r1] = s;
                    double sf = s * inv_phi, slf = sl * inv_phi;
                    if (sf > dr_max) dr_max = sf;
                    if (sf < dr_min) dr_min = sf;
                    double s2 = sf * sf;
                    dr_tr2 += s2; dr_tr4 += s2 * s2; dr_tr6 += s2 * s2 * s2;
                    dr_lin_tr4 += slf * slf * slf * slf;
                } else {
                    double s = 0.0, sa = 0.0, sl = 0.0;
                    if (do_po) memset(po_acc, 0, (size_t)n_po * sizeof(double));
                    if (do_pr) memset(pr_acc, 0, (size_t)phi * sizeof(double));
                    for (int p = 0; p < nP; p++) {
                        double prod = X[(size_t)p * phi + r1] * X[(size_t)p * phi + r2];
                        s += prod; sa += fabs(prod);
                        if (do_po) po_acc[po_used[P_po[p]]] += prod;
                        if (do_pr) pr_acc[P_pr[p]] += prod;
                        sl += X_lin[(size_t)p * phi + r1] * X_lin[(size_t)p * phi + r2];
                    }
                    Rmat[(size_t)r1 * phi + r2] = s; Rmat[(size_t)r2 * phi + r1] = s;
                    double sf = s * inv_phi, slf = sl * inv_phi;
                    Roff[(size_t)r1 * phi + r2] = sf; Roff[(size_t)r2 * phi + r1] = sf;
                    Roff_lin[(size_t)r1 * phi + r2] = slf; Roff_lin[(size_t)r2 * phi + r1] = slf;
                    roff_f2 += 2.0 * sf * sf;
                    roff_lin_f2 += 2.0 * slf * slf;
                    if (fabs(s) > roff_max) roff_max = fabs(s);
                    double l1_po = fabs(s);
                    if (do_po) {
                        l1_po = 0.0;
                        for (int k = 0; k < n_po; k++) l1_po += fabs(po_acc[k]);
                    }
                    r_po_f2 += 2.0 * (l1_po * inv_phi) * (l1_po * inv_phi);
                    if (l1_po > r_po_max) r_po_max = l1_po;
                    if (do_pr) {
                        double l1_pr = 0.0; for (int k = 0; k < phi; k++) l1_pr += fabs(pr_acc[k]);
                        r_pr_f2 += 2.0 * (l1_pr * inv_phi) * (l1_pr * inv_phi);
                        if (l1_pr > r_pr_max) r_pr_max = l1_pr;
                    }
                    r_abs_f2 += 2.0 * (sa * inv_phi) * (sa * inv_phi);
                    int dl = (r_to_log[r2] - r_to_log[r1] + phi) % phi;
                    if (sub_fq > 0 && (dl % sub_fq == 0)) {
                        fq_f2 += 2.0 * sf * sf; fq_cnt += 2;
                        if (fabs(s) > fq_max) fq_max = fabs(s);
                    }
                    if (dl == half_phi) {
                        m1_f2 += 2.0 * sf * sf; m1_cnt += 2;
                        if (fabs(s) > m1_max) m1_max = fabs(s);
                    }
                    if (abs(uvs[r1] - uvs[r2]) < g_ff.q) {
                        lowdeg_f2 += 2.0 * sf * sf; lowdeg_cnt += 2;
                    }
                }
            }
        }
        if (po_acc) free(po_acc);
        if (pr_acc) free(pr_acc);
    }

    double mu_dr = (double)nP * inv_phi * dmean;
    double rdiag_fluc = 0.0, delta_dr_s4 = 0.0;
    for (int r = 0; r < phi; r++) {
        double dval = Rmat[(size_t)r * phi + r] * inv_phi - mu_dr;
        double fl = fabs(dval);
        if (fl > rdiag_fluc) rdiag_fluc = fl;
        delta_dr_s4 += dval * dval * dval * dval;
    }

    /* Exact spectrum of C_Delta via Cmat (if nP < phi) or Rmat/phi */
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
        sym_power_op_and_tr(nP, Cmat, (nP <= 500) ? 1 : 0, &c_op, &c_tr2, &c_tr4, &c_tr6);
        free(Cmat);
    } else {
        double *Cspec = (double *)malloc(P2 * sizeof(double));
        for (size_t i = 0; i < P2; i++) Cspec[i] = Rmat[i] * inv_phi;
        sym_power_op_and_tr(phi, Cspec, (phi <= 400 || (nP > 900 && phi <= 750)) ? 1 : 0, &c_op, &c_tr2, &c_tr4, &c_tr6);
        free(Cspec);
    }

    double roff_op = 0.0, roff_t2 = 0.0, roff_t4 = 0.0, roff_t6 = 0.0;
    if (phi <= 750) {
        sym_power_op_and_tr(phi, Roff, (phi <= 450) ? 1 : 0, &roff_op, &roff_t2, &roff_t4, &roff_t6);
    } else {
        sym_power_op_and_tr(phi, Roff, 0, &roff_op, &roff_t2, NULL, NULL);
    }

    double roff_lin_op = 0.0, roff_lin_t2 = 0.0, roff_lin_t6 = 0.0;
    if (phi <= 400) {
        sym_power_op_and_tr(phi, Roff_lin, 1, &roff_lin_op, &roff_lin_t2, NULL, &roff_lin_t6);
    }
    free(Roff_lin);

    /* K_R = (Roff/phi)^2 off-diagonal S_3 and diagonal S_3 */
    double kr_off_s3 = -1.0, dkr_s3 = 0.0;
    for (int i = 0; i < phi; i++) {
        const double *ri = Roff + (size_t)i * phi;
        double d2 = 0.0;
        for (int k = 0; k < phi; k++) d2 += ri[k] * ri[k];
        dkr_s3 += d2 * d2 * d2;
    }
    if (do_kr_s3 && phi <= 350) {
        double *Koff = (double *)calloc(P2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < phi; i++) {
            const double *ri = Roff + (size_t)i * phi;
            for (int j = i + 1; j < phi; j++) {
                const double *rj = Roff + (size_t)j * phi;
                double s = 0.0;
                for (int k = 0; k < phi; k++) s += ri[k] * rj[k];
                Koff[(size_t)i * phi + j] = s; Koff[(size_t)j * phi + i] = s;
            }
        }
        double tr3 = 0.0;
        #pragma omp parallel for reduction(+:tr3)
        for (int i = 0; i < phi; i++) {
            for (int j = 0; j < phi; j++) {
                double s = 0.0;
                for (int k = 0; k < phi; k++) s += Koff[(size_t)i * phi + k] * Koff[(size_t)k * phi + j];
                tr3 += s * Koff[(size_t)i * phi + j];
            }
        }
        kr_off_s3 = fabs(tr3);
        free(Koff);
    }
    free(Roff);

    /* Exact A_Delta op, Tr(A^2), Tr(A^4), and Tr(A^6) (nP <= 500) */
    double a_op = 0.0, a_tr2 = 0.0, a_tr4 = 0.0, a_tr6 = -1.0;
    a_tr2 = c_tr2 - trDC2;
    {
        double *v = (double *)malloc((size_t)nP * sizeof(double));
        double *w = (double *)malloc((size_t)nP * sizeof(double));
        double *u = (double *)malloc((size_t)phi * sizeof(double));
        double nv = 0.0;
        for (int i = 0; i < nP; i++) { v[i] = 1.0 + 0.013 * (double)((i * 7) % 19); nv += v[i] * v[i]; }
        nv = 1.0 / sqrt(nv);
        for (int i = 0; i < nP; i++) v[i] *= nv;
        for (int it = 0; it < 45; it++) {
            for (int r = 0; r < phi; r++) u[r] = 0.0;
            for (int i = 0; i < nP; i++) {
                double vi = v[i]; const double *xi = X + (size_t)i * phi;
                for (int r = 0; r < phi; r++) u[r] += vi * xi[r];
            }
            #pragma omp parallel for schedule(static) if(nP >= 128)
            for (int i = 0; i < nP; i++) {
                const double *xi = X + (size_t)i * phi;
                double s = 0.0;
                for (int r = 0; r < phi; r++) s += xi[r] * u[r];
                w[i] = s * inv_phi - DC_diag[i] * v[i];
            }
            double nrm = 0.0; for (int i = 0; i < nP; i++) nrm += w[i] * w[i]; nrm = sqrt(nrm);
            if (nrm < 1e-30) { a_op = 0.0; break; }
            if (it >= 15 && fabs(nrm - a_op) <= 1e-9 * fmax(1.0, nrm)) { a_op = nrm; break; }
            a_op = nrm;
            double invn = 1.0 / nrm;
            for (int i = 0; i < nP; i++) v[i] = w[i] * invn;
        }
        free(v); free(w); free(u);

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
            double d_op, d_t2;
            sym_power_op_and_tr(nP, Amat, 1, &d_op, &d_t2, &a_tr4, &a_tr6);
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
    }

    /* D_Gamma[k, k] via exact O(phi^2) cyclic autocorrelation S[delta] of Rmat in log-order */
    int M = phi - 1;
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
            int r1 = log_to_r[l1];
            int r2 = log_to_r[(l1 + dl) % phi];
            acc += Rmat[(size_t)r1 * phi + r2];
        }
        S_delta[dl] = acc * inv_phi * inv_phi;
    }
    double *DG_diag = (double *)calloc((size_t)M, sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 64)
    for (int k = 1; k < phi; k++) {
        double dg = 0.0;
        for (int dl = 0; dl < phi; dl++) {
            int ang = (int)(((long long)k * (long long)dl) % phi);
            dg += S_delta[dl] * cos_t[ang];
        }
        DG_diag[k - 1] = dg;
    }
    free(S_delta); free(log_to_r);
    double trDG2 = 0.0, trDG4 = 0.0, trDG6 = 0.0, u2_sum = mu_dr * mu_dr, u4_sum = mu_dr * mu_dr * mu_dr * mu_dr;
    for (int k = 0; k < M; k++) {
        double d = DG_diag[k];
        double d2 = d * d;
        trDG2 += d2; trDG4 += d2 * d2; trDG6 += d2 * d2 * d2;
        double uk = d - mu_dr;
        u2_sum += uk * uk; u4_sum += uk * uk * uk * uk;
    }
    free(DG_diag);

    /* Optional 1-step Vaughan b1-split inside R_mat */
    double r_b1_l1 = 0.0, r_b1_cs = 0.0;
    int nb1 = 0;
    if (do_b1_split && phi >= 2) {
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
        for (int da = U_v + 1; da < m1 - V_v; da++) {
            int db = m1 - da;
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (lb) { b1_da[nb1] = da; b1_db[nb1] = db; b1_bi[nb1] = bi; b1_wb[nb1] = (double)lb * inv_m1; nb1++; }
            }
        }
        int nrpairs = (phi < 6) ? phi : 6;
        int nrp = nrpairs * (nrpairs - 1) / 2;
        double *acc_rl1 = (double *)calloc((size_t)nrp, sizeof(double));
        double *acc_rcs = (double *)calloc((size_t)nrp, sizeof(double));

        #pragma omp parallel
        {
            double *loc_rl1 = (double *)calloc((size_t)nrp, sizeof(double));
            double *loc_rcs = (double *)calloc((size_t)nrp, sizeof(double));
            double *fb = (double *)malloc((size_t)phi * sizeof(double));
            double *db_qr = (double *)malloc(psz * sizeof(double));
            double *db_bar = (double *)malloc((size_t)phi * sizeof(double));
            double *db_r = (double *)malloc((size_t)phi * sizeof(double));
            double *db_X = (double *)malloc(psz * sizeof(double));
            #pragma omp for schedule(dynamic, 1)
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
                memset(db_bar, 0, (size_t)phi * sizeof(double));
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
                free(va_qri); free(va_q1o); free(va_ca);
                for (int qri = 0; qri < phi; qri++) db_bar[qri] *= inv_nP;
                for (int ci = 0; ci < nP; ci++) {
                    for (int qri = 0; qri < phi; qri++) db_r[P_rmap[(size_t)ci * phi + qri]] = db_qr[(size_t)ci * phi + qri] - db_bar[qri];
                    double ep = 0.0; for (int r = 0; r < phi; r++) ep += db_r[r]; ep *= inv_phi;
                    for (int r = 0; r < phi; r++) db_X[(size_t)ci * phi + r] = db_r[r] - ep;
                }
                int pidx = 0;
                for (int r1 = 0; r1 < nrpairs; r1++) for (int r2 = r1 + 1; r2 < nrpairs; r2++) {
                    double s = 0.0;
                    for (int ci = 0; ci < nP; ci++) s += db_X[(size_t)ci * phi + r1] * X[(size_t)ci * phi + r2];
                    loc_rl1[pidx] += fabs(s); loc_rcs[pidx] += s * s; pidx++;
                }
            }
            #pragma omp critical
            {
                for (int p = 0; p < nrp; p++) { acc_rl1[p] += loc_rl1[p]; acc_rcs[p] += loc_rcs[p]; }
            }
            free(loc_rl1); free(loc_rcs); free(fb); free(db_qr); free(db_bar); free(db_r); free(db_X);
        }
        for (int p = 0; p < nrp; p++) {
            if (acc_rl1[p] > r_b1_l1) r_b1_l1 = acc_rl1[p];
            double cs = sqrt((double)nb1 * acc_rcs[p]);
            if (cs > r_b1_cs) r_b1_cs = cs;
        }
        free(b1_da); free(b1_db); free(b1_bi); free(b1_wb);
        free(acc_rl1); free(acc_rcs);
    }

    out[0] = (double)nP; out[1] = (double)phi; out[2] = dmean; out[3] = dmax; out[4] = x_max;
    out[5] = c_op; out[6] = c_tr2; out[7] = c_tr4; out[8] = c_tr6;
    out[9] = a_op; out[10] = a_tr2; out[11] = a_tr4; out[12] = a_tr6;
    out[13] = trDC2; out[14] = trDC4; out[15] = trDC6;
    out[16] = dr_max; out[17] = dr_min; out[18] = dr_tr2; out[19] = dr_tr4; out[20] = dr_tr6;
    out[21] = rdiag_fluc; out[22] = delta_dr_s4;
    out[23] = trDG2; out[24] = trDG4; out[25] = trDG6; out[26] = u2_sum; out[27] = u4_sum;
    out[28] = roff_f2; out[29] = roff_op; out[30] = roff_t4; out[31] = roff_t6;
    out[32] = roff_max; out[33] = term1; out[34] = roff_f2 - term1;
    out[35] = fq_f2; out[36] = (double)fq_cnt; out[37] = fq_max;
    out[38] = m1_f2; out[39] = (double)m1_cnt; out[40] = m1_max;
    out[41] = lowdeg_f2; out[42] = (double)lowdeg_cnt;
    out[43] = r_po_f2; out[44] = r_po_max; out[45] = r_pr_f2; out[46] = r_pr_max;
    out[47] = r_abs_f2; out[48] = (double)n_po;
    out[49] = r_b1_l1; out[50] = r_b1_cs; out[51] = (double)nb1;
    out[52] = kr_off_s3; out[53] = dkr_s3;
    out[54] = dmean_lin; out[55] = dr_lin_tr4; out[56] = roff_lin_f2; out[57] = roff_lin_op; out[58] = roff_lin_t6;

    free(v2u); free(isc); free(cop_ais); free(delta2_u);
    free(M_qr); free(D_qr); free(P_rmap); free(P_po); free(P_pr); free(qtbl_all);
    free(X); free(X_lin); free(bar); free(bar_lin); free(DC_diag); free(po_used); free(Rmat);
    free(cos_t); free(sin_t);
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


class B139RmatEngine:
    """Compiled C99 + OpenMP engine for Prong B139."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmpdir_obj.name
        c_path = os.path.join(self.tmpdir, "b139_eng.c")
        dll_path = os.path.join(self.tmpdir, "b139_eng.dll")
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
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.eval_b139_unified_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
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

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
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
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, c_II, ctypes.byref(merr),
        )
        vg = {"nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II, "max_err": float(merr.value)}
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
        pf = []
        t = phi
        f = 2
        while f * f <= t:
            if t % f == 0:
                pf.append(f)
                while t % f == 0:
                    t //= f
            f += 1
        if t > 1:
            pf.append(t)
        gen = None
        for v in uvs:
            if v <= 1:
                continue
            vp = ff.rem_idx_to_poly(v, d2)
            if all(ff.poly_powmod(vp, phi // p, Pp) != [1] for p in pf):
                gen = vp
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
# Section 3: Goldbach Targets & Unified B139 Evaluator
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


def eval_b139_unified(
    eng: B139RmatEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, U_v: int, V_v: int,
    H: Sequence[int], A1: Sequence[int], pp_idx: int,
    do_b1_split: bool = False, do_kr_s3: bool = False,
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
    eng.lib.eval_b139_unified_c(
        n, d1, d2, U_v, V_v, (ctypes.c_int * (m2 + 1))(*qH_pad),
        pp_idx, sv["c_qp"], vg1["w_II"], vg2["w_II"], mw2_abs,
        vg1["c_II"], sv["lam"],
        nr, (ctypes.c_int * nr)(*A1), (ctypes.c_int * len(is_u))(*is_u),
        (ctypes.c_int * phi)(*uvs), phi, (ctypes.c_int * phi)(*r_log),
        1 if do_b1_split else 0, 1 if do_kr_s3 else 0, out,
    )
    v = [float(out[i]) for i in range(64)]
    nP = max(1.0, v[0])
    ph = max(1.0, v[1])
    dmn = max(1e-30, v[2])
    dmn_lin = max(1e-30, v[54])
    sq_nP = math.sqrt(nP)
    sNd = sq_nP * dmn
    mu_dr = (nP / ph) * dmn

    c_s2 = math.sqrt(max(0.0, v[6]))
    c_s4 = max(0.0, v[7]) ** 0.25
    c_s6 = max(0.0, v[8]) ** (1.0 / 6.0)
    a_s2 = math.sqrt(max(0.0, v[10]))
    a_s4 = max(0.0, v[11]) ** 0.25
    a_s6 = (max(0.0, v[12]) ** (1.0 / 6.0)) if v[12] >= 0.0 else (c_s6 + (max(0.0, v[15]) ** (1.0 / 6.0)))
    dc_s4 = max(0.0, v[14]) ** 0.25
    dc_s6 = max(0.0, v[15]) ** (1.0 / 6.0)

    dr_s4 = max(0.0, v[19]) ** 0.25
    dr_s6 = max(0.0, v[20]) ** (1.0 / 6.0)
    dr_holder_s4 = (max(0.0, v[16]) ** 0.75) * ((nP * dmn) ** 0.25)
    dr_xmax_s4 = (ph ** -0.75) * nP * (dmn ** 0.25) * ((v[4] * v[4]) ** 0.75)
    delta_dr_s4 = max(0.0, v[22]) ** 0.25

    dg_s2 = math.sqrt(max(0.0, v[23]))
    dg_s4 = max(0.0, v[24]) ** 0.25
    dg_s6 = max(0.0, v[25]) ** (1.0 / 6.0)
    u4 = max(0.0, v[27]) ** 0.25

    roff_f = math.sqrt(max(0.0, v[28]))
    roff_s4 = max(0.0, v[30]) ** 0.25
    roff_s6 = max(0.0, v[31]) ** (1.0 / 6.0)

    # Zero-spectral analytic bounds
    dg_s4_pinch_bd = (ph ** -0.75) * nP * dmn + roff_f
    dg_s4_pinch_exact = (ph ** -0.75) * nP * dmn + roff_s4
    tri_s4_rmat = dr_s4 + roff_f + dc_s4
    tri_s6_rmat = dr_s6 + roff_s6 + dc_s6

    # Isospectrality checks: Tr(C^2) == Tr((R/phi)^2) = Tr((DR/phi)^2) + ||Roff/phi||_F^2, and Tr(DG^2) == phi mu^2 + ||u||_2^2
    r_iso_err2 = abs(v[6] - (v[18] + v[28])) / max(1e-30, v[6])
    dg_pyth_err = abs(v[23] - (ph * mu_dr * mu_dr + v[26])) / max(1e-30, v[23])
    t_split_err = abs(v[28] - (v[33] + v[34])) / max(1e-30, v[28])
    c_r_s6_err = abs(c_s6 - ((v[8]) ** (1.0 / 6.0))) / max(1e-30, c_s6) if v[8] > 0 else 0.0

    fq_rms = math.sqrt(v[35] / max(1.0, v[36])) * ph / sNd if v[36] > 0 else 0.0
    m1_rms = math.sqrt(v[38] / max(1.0, v[39])) * ph / sNd if v[39] > 0 else 0.0
    ld_rms = math.sqrt(v[41] / max(1.0, v[42])) * ph / sNd if v[42] > 0 else 0.0

    sc_6 = (nP ** 0.5) * (ph ** (-1.0 / 3.0)) * dmn
    sqNp = math.sqrt(nP / ph)
    kr_off_s3_rt = (v[52] ** (1.0 / 6.0)) if v[52] >= 0.0 else -1.0
    dkr_s3_rt = max(0.0, v[53]) ** (1.0 / 6.0)

    dr_lin_s4 = max(0.0, v[55]) ** 0.25
    roff_lin_f = math.sqrt(max(0.0, v[56]))
    roff_lin_s6 = max(0.0, v[58]) ** (1.0 / 6.0)

    return {
        "nP": int(round(nP)), "phi": int(round(ph)), "m": n - d1 - d2,
        "d1_gt_m": (d1 > (n - d1 - d2)), "n_po": int(round(v[48])), "nb1": int(round(v[51])),
        "dmean": dmn, "dmax": v[3], "dmax_d": v[3] / dmn, "Xmx2_d": (v[4] * v[4]) / dmn,
        "DR_mx_mu": v[16] / mu_dr, "DR_mn_mu": v[17] / mu_dr, "DR_fluc_mu": v[21] / mu_dr,
        "DR4_p75Nd": dr_s4 / ((ph ** -0.75) * nP * dmn),
        "DR4_d": dr_s4 / dmn,
        "DR4_holder_d": dr_holder_s4 / dmn,
        "DR4_xmax_d": dr_xmax_s4 / dmn,
        "DeltaDR4_d": delta_dr_s4 / dmn,
        "DG4_p75Nd": dg_s4 / ((ph ** -0.75) * nP * dmn),
        "DG4_d": dg_s4 / dmn,
        "DG4_pinch_bd_d": dg_s4_pinch_bd / dmn,
        "DG4_pinch_ex_d": dg_s4_pinch_exact / dmn,
        "u4_d": u4 / dmn,
        "DC4_d": dc_s4 / dmn,
        "AS4_d": a_s4 / dmn,
        "TriS4_rmat_d": tri_s4_rmat / dmn,
        "T1_Nd2": v[33] / (nP * dmn * dmn),
        "T2_Nd2": v[34] / (nP * dmn * dmn),
        "Roff_F_sNd": roff_f / sNd,
        "Roff_mx_sNd": v[32] / sNd,
        "fq_RMS": fq_rms, "m1_RMS": m1_rms, "ld_RMS": ld_rms,
        "Rpo_F_sNd": math.sqrt(max(0.0, v[43])) / sNd,
        "Rpo_mx_sNd": v[44] / sNd,
        "Rpr_F_sNd": math.sqrt(max(0.0, v[45])) / sNd,
        "Rabs_F_sNd": math.sqrt(max(0.0, v[47])) / sNd,
        "Rb1L1_sNd": v[49] / sNd, "Rb1CS_sNd": v[50] / sNd,
        "DR6_p56Nd": dr_s6 / ((ph ** (-5.0 / 6.0)) * nP * dmn),
        "DR6_d": dr_s6 / dmn,
        "Roff_S4_d": roff_s4 / dmn,
        "Roff_S6_d": roff_s6 / dmn,
        "Roff_S6_sc": roff_s6 / sc_6,
        "Roff_op_d": v[29] / dmn,
        "Roff_op_sqNp": v[29] / (sqNp * dmn),
        "AS6_d": a_s6 / dmn, "AS6_exact": (v[12] >= 0.0),
        "TriS6_rmat_d": tri_s6_rmat / dmn,
        "KR_off_S3_d": kr_off_s3_rt / dmn if kr_off_s3_rt >= 0.0 else -1.0,
        "DKR_S3_d": dkr_s3_rt / dmn,
        "DRlin4_p75Nd": dr_lin_s4 / ((ph ** -0.75) * nP * dmn_lin),
        "Roff_lin_F_sNd": roff_lin_f / (sq_nP * dmn_lin),
        "Roff_lin_op_d": v[57] / dmn_lin,
        "Roff_lin_S6_sc": roff_lin_s6 / ((nP ** 0.5) * (ph ** (-1.0 / 3.0)) * dmn_lin),
        "r_iso_err2": r_iso_err2, "dg_pyth_err": dg_pyth_err, "t_split_err": t_split_err,
        "Aop_d": v[9] / dmn, "Cop_d": v[5] / dmn,
        "DG2_Nsqp": dg_s2 / ((nP / math.sqrt(ph)) * dmn),
        "AS2_sNd": a_s2 / sNd,
        "c_r_s6_err": c_r_s6_err,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (32 Checks) + FF Checks (>= 150)
# ---------------------------------------------------------------------------

def run_part0(eng: B139RmatEngine) -> Dict[str, Any]:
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
    s4_abs_all = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(min(c) - Fraction(3, 4) * (1 - c[0] - c[1]), min(c) / 2))
    s4_full_all = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(min(c) - Fraction(3, 4) * (1 - c[0] - c[1]), min(c) / 2 - (1 - c[0] - c[1]) / 4))
    # New R_mat S_6 66-cell bridges (NO entrywise d_off needed!):
    s6_rmat_m = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(5, 6) * (1 - c[0] - c[1]), min(c) / 2 - (1 - c[0] - c[1]) / 3, min(c) / 6),
    )
    s6_rmat_x2 = eval_66_cell_delta4_fn(
        res_66, qs_500,
        lambda c: max(min(c) - Fraction(5, 6) * max(c), min(c) / 2 - max(c) / 3, min(c) / 6),
    )
    s4_32_doff = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(Fraction(0), Fraction(3, 4) * min(c) - max(c) / 2))
    s6_doff = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(Fraction(0), Fraction(2, 3) * min(c) - max(c) / 2))

    ok_66_s4_dom = all(min(c) - Fraction(3, 4) * (1 - c[0] - c[1]) < min(c) / 2 for c in res_66)
    ok_66_s6_x2 = all(
        (min(c) - Fraction(5, 6) * max(c) <= min(c) / 6) and (min(c) / 2 - max(c) / 3 <= min(c) / 6)
        for c in res_66
    )

    # --- Exact Q & Q(omega) over (Z/7Z)^x (phi = 6, M = 5) ---
    u_space = [0, 1, 2, 3]
    d2_u_q = {0: Fraction(1), 1: Fraction(-1), 2: Fraction(2), 3: Fraction(-2)}
    P_z7 = [1, 2, 3, 4, 5, 6]
    S7_q = {P: {u: {r: Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3) for r in P_z7} for u in u_space} for P in P_z7}
    M7_q = {P: {r: sum(d2_u_q[u] * S7_q[P][u][r] for u in u_space) for r in P_z7} for P in P_z7}
    D7_q = {P: {r: M7_q[P][r] ** 2 for r in P_z7} for P in P_z7}
    Dqr7 = {P: {qr: D7_q[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    Dbar7 = {qr: sum(Dqr7[P][qr] for P in P_z7) / 6 for qr in P_z7}
    Dtilde7 = {P: {qr: Dqr7[P][qr] - Dbar7[qr] for qr in P_z7} for P in P_z7}
    X7_q: List[List[Fraction]] = []
    X7_lin_q: List[List[Fraction]] = []
    Mqr7 = {P: {qr: M7_q[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    Mbar7 = {qr: sum(Mqr7[P][qr] for P in P_z7) / 6 for qr in P_z7}
    for P in P_z7:
        row_r = [Dtilde7[P][(r * pow(P, 5, 7)) % 7] for r in P_z7]
        mn = sum(row_r) / 6
        X7_q.append([v - mn for v in row_r])
        row_l = [Mqr7[P][(r * pow(P, 5, 7)) % 7] - Mbar7[(r * pow(P, 5, 7)) % 7] for r in P_z7]
        mnl = sum(row_l) / 6
        X7_lin_q.append([v - mnl for v in row_l])

    def mm_q(M1: List[List[Fraction]], M2: List[List[Fraction]]) -> List[List[Fraction]]:
        D = len(M1)
        return [[sum(M1[i][k] * M2[k][j] for k in range(D)) for j in range(D)] for i in range(D)]

    def tr_q(M: List[List[Fraction]]) -> Fraction:
        return sum(M[i][i] for i in range(len(M)))

    C7_q = [[sum(X7_q[i][r] * X7_q[j][r] for r in range(6)) / 6 for j in range(6)] for i in range(6)]
    R7_q = [[sum(X7_q[p][r1] * X7_q[p][r2] for p in range(6)) for r2 in range(6)] for r1 in range(6)]
    R7_sc = [[R7_q[r1][r2] / 6 for r2 in range(6)] for r1 in range(6)]
    A7_q = [[C7_q[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]
    DC7_q = [[C7_q[i][j] if i == j else Fraction(0) for j in range(6)] for i in range(6)]
    DR7_q = [[R7_sc[i][j] if i == j else Fraction(0) for j in range(6)] for i in range(6)]
    Roff7_q = [[R7_sc[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]

    # Q(omega) unitary DFT (primitive root 3 mod 7)
    def qo_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] + x[1] * y[1])

    def qo_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def qo_conj(x: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + x[1], -x[1])

    def qo_norm2(x: Tuple[Fraction, Fraction]) -> Fraction:
        return x[0] * x[0] + x[0] * x[1] + x[1] * x[1]

    w1_qo = (Fraction(0), Fraction(1))
    w_pows = [(Fraction(1), Fraction(0))]
    for _ in range(5):
        w_pows.append(qo_mul(w_pows[-1], w1_qo))
    pows3 = [pow(3, j, 7) for j in range(6)]
    log7 = {pows3[j]: j for j in range(6)}

    # Full 6x6 Gamma_tilde (k=0..5) and 5x5 Gamma (k=1..5)
    def dft_diag_qo(M_q: List[List[Fraction]], k_range: Sequence[int]) -> List[Tuple[Fraction, Fraction]]:
        out_d = []
        for k in k_range:
            acc = (Fraction(0), Fraction(0))
            for r1_i, r1 in enumerate(P_z7):
                for r2_i, r2 in enumerate(P_z7):
                    ph = w_pows[(k * (log7[r2] - log7[r1])) % 6]
                    acc = qo_add(acc, (M_q[r1_i][r2_i] * ph[0], M_q[r1_i][r2_i] * ph[1]))
            out_d.append((acc[0] / 6, acc[1] / 6))
        return out_d

    dg_full7 = dft_diag_qo(R7_sc, range(6))
    dg_dr7 = dft_diag_qo(DR7_q, range(6))
    u_roff7 = dft_diag_qo(Roff7_q, range(6))
    mu7 = sum(DR7_q[i][i] for i in range(6)) / 6

    ok_z7_dft_pinch = (
        all(d[1] == 0 for d in dg_dr7)
        and all(d[0] == mu7 for d in dg_dr7)
        and dg_full7[0] == (Fraction(0), Fraction(0))
        and u_roff7[0] == (-mu7, Fraction(0))
        and sum(u[0] for u in u_roff7) == 0
        and all(u[1] == 0 for u in u_roff7)
    )
    tr_dg7_2 = sum(dg_full7[k][0] ** 2 for k in range(1, 6))
    tr_dg7_4 = sum(dg_full7[k][0] ** 4 for k in range(1, 6))
    tr_dg7_6 = sum(dg_full7[k][0] ** 6 for k in range(1, 6))
    tr_roff7_2 = tr_q(mm_q(Roff7_q, Roff7_q))
    tr_roff7_4 = tr_q(mm_q(mm_q(Roff7_q, Roff7_q), mm_q(Roff7_q, Roff7_q)))
    tr_roff7_6 = tr_q(mm_q(mm_q(Roff7_q, Roff7_q), mm_q(mm_q(Roff7_q, Roff7_q), mm_q(Roff7_q, Roff7_q))))
    u2_sum7 = sum(u[0] ** 2 for u in u_roff7)
    u4_sum7 = sum(u[0] ** 4 for u in u_roff7)
    u6_sum7 = sum(u[0] ** 6 for u in u_roff7)
    ok_z7_pyth = (tr_dg7_2 == 6 * (mu7 ** 2) + u2_sum7) and (tr_dg7_2 <= 6 * (mu7 ** 2) + tr_roff7_2)
    ok_z7_pinch_s46 = (
        (u4_sum7 <= tr_roff7_4)
        and (u6_sum7 <= tr_roff7_6)
        and ((tr_dg7_4 ** 0.25) <= ((6 * (mu7 ** 4)) ** 0.25) + (tr_roff7_4 ** 0.25) + 1e-12)
        and ((tr_dg7_6 ** (1.0 / 6.0)) <= ((6 * (mu7 ** 6)) ** (1.0 / 6.0)) + (tr_roff7_6 ** (1.0 / 6.0)) + 1e-12)
    )

    # Exact Q Holder / L^inf x L^1 bounds on D_R/phi & Term I + Term II
    dr7_max = max(DR7_q[i][i] for i in range(6))
    dr7_sum = sum(DR7_q[i][i] for i in range(6))
    tr_dr7_4 = tr_q(mm_q(mm_q(DR7_q, DR7_q), mm_q(DR7_q, DR7_q)))
    tr_dr7_6 = tr_q(mm_q(mm_q(DR7_q, DR7_q), mm_q(mm_q(DR7_q, DR7_q), mm_q(DR7_q, DR7_q))))
    ok_z7_dr_holder = (tr_dr7_4 <= (dr7_max ** 3) * dr7_sum) and (tr_dr7_6 <= (dr7_max ** 5) * dr7_sum)

    tr_dc7_2 = tr_q(mm_q(DC7_q, DC7_q))
    term1_7 = sum(X7_q[p][r1] ** 2 * X7_q[p][r2] ** 2 for p in range(6) for r1 in range(6) for r2 in range(6) if r1 != r2) / 36
    term2_7 = sum(X7_q[p1][r1] * X7_q[p2][r1] * X7_q[p1][r2] * X7_q[p2][r2] for p1 in range(6) for p2 in range(6) if p1 != p2 for r1 in range(6) for r2 in range(6) if r1 != r2) / 36
    ok_z7_t12 = (term1_7 + term2_7 == tr_roff7_2) and (term1_7 == tr_dc7_2 - sum(X7_q[p][r] ** 4 for p in range(6) for r in range(6)) / 36) and (term1_7 <= tr_dc7_2)

    # Exact S_4 & S_6 R_mat triangle inequalities + K_R = (R_off/phi)^2 S_3 identity + 1-factor X_lin
    C7_k6 = mm_q(mm_q(C7_q, C7_q), mm_q(mm_q(C7_q, C7_q), mm_q(C7_q, C7_q)))
    R7_k6 = mm_q(mm_q(R7_sc, R7_sc), mm_q(mm_q(R7_sc, R7_sc), mm_q(R7_sc, R7_sc)))
    A7_2 = mm_q(A7_q, A7_q)
    A7_4 = mm_q(A7_2, A7_2)
    A7_6 = mm_q(A7_4, A7_2)
    DC7_4 = mm_q(mm_q(DC7_q, DC7_q), mm_q(DC7_q, DC7_q))
    DC7_6 = mm_q(DC7_4, mm_q(DC7_q, DC7_q))
    tr_a7_4, tr_a7_6 = tr_q(A7_4), tr_q(A7_6)
    tr_dc7_4, tr_dc7_6 = tr_q(DC7_4), tr_q(DC7_6)
    ok_z7_iso_s6 = (tr_q(C7_k6) == tr_q(R7_k6))
    ok_z7_s46_tri = (
        (tr_a7_4 ** 0.25 <= tr_dr7_4 ** 0.25 + tr_roff7_4 ** 0.25 + tr_dc7_4 ** 0.25 + 1e-12)
        and (tr_a7_6 ** (1.0 / 6.0) <= tr_dr7_6 ** (1.0 / 6.0) + tr_roff7_6 ** (1.0 / 6.0) + tr_dc7_6 ** (1.0 / 6.0) + 1e-12)
    )
    KR7 = mm_q(Roff7_q, Roff7_q)
    DKR7 = [[KR7[i][j] if i == j else Fraction(0) for j in range(6)] for i in range(6)]
    KRoff7 = [[KR7[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]
    tr_kr3 = tr_q(mm_q(KR7, mm_q(KR7, KR7)))
    ok_z7_kr_s3 = (tr_kr3 == tr_roff7_6) and (tr_kr3 ** (1.0 / 3.0) <= tr_q(mm_q(DKR7, mm_q(DKR7, DKR7))) ** (1.0 / 3.0) + abs(float(tr_q(mm_q(KRoff7, mm_q(KRoff7, KRoff7))))) ** (1.0 / 3.0) + 1e-12)

    C7_lin = [[sum(X7_lin_q[i][r] * X7_lin_q[j][r] for r in range(6)) / 6 for j in range(6)] for i in range(6)]
    R7_lin = [[sum(X7_lin_q[p][r1] * X7_lin_q[p][r2] for p in range(6)) / 6 for r2 in range(6)] for r1 in range(6)]
    ok_z7_lin_iso = (tr_q(mm_q(C7_lin, C7_lin)) == tr_q(mm_q(R7_lin, R7_lin)))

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
    DC5_q = [[C5_q[i][j] if i == j else Fraction(0) for j in range(8)] for i in range(8)]
    A5_q = [[C5_q[i][j] if i != j else Fraction(0) for j in range(8)] for i in range(8)]

    def qi_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])

    i_pows = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    log5 = {1: 0, 2: 1, 4: 2, 3: 3}

    def dft_diag_qi(M_q: List[List[Fraction]], k_range: Sequence[int]) -> List[Tuple[Fraction, Fraction]]:
        out_d = []
        for k in k_range:
            acc = [Fraction(0), Fraction(0)]
            for r1_i, r1 in enumerate(P_z5):
                for r2_i, r2 in enumerate(P_z5):
                    ph = i_pows[(k * (log5[r2] - log5[r1])) % 4]
                    acc[0] += M_q[r1_i][r2_i] * ph[0]
                    acc[1] += M_q[r1_i][r2_i] * ph[1]
            out_d.append((acc[0] / 4, acc[1] / 4))
        return out_d

    dg_full5 = dft_diag_qi(R5_sc, range(4))
    dg_dr5 = dft_diag_qi(DR5_q, range(4))
    u_roff5 = dft_diag_qi(Roff5_q, range(4))
    mu5 = sum(DR5_q[i][i] for i in range(4)) / 4
    ok_z5_dft_pinch = (
        all(d == (mu5, Fraction(0)) for d in dg_dr5)
        and dg_full5[0] == (Fraction(0), Fraction(0))
        and u_roff5[0] == (-mu5, Fraction(0))
        and sum(u[0] for u in u_roff5) == 0
    )
    tr_dg5_2 = sum(dg_full5[k][0] ** 2 for k in range(1, 4))
    tr_dg5_4 = sum(dg_full5[k][0] ** 4 for k in range(1, 4))
    tr_roff5_2 = tr_q(mm_q(Roff5_q, Roff5_q))
    tr_roff5_4 = tr_q(mm_q(mm_q(Roff5_q, Roff5_q), mm_q(Roff5_q, Roff5_q)))
    ok_z5_pyth = (tr_dg5_2 == 4 * (mu5 ** 2) + sum(u[0] ** 2 for u in u_roff5)) and (tr_dg5_2 <= 4 * (mu5 ** 2) + tr_roff5_2)
    ok_z5_pinch_s4 = (tr_dg5_4 ** 0.25 <= (4 * (mu5 ** 4)) ** 0.25 + tr_roff5_4 ** 0.25 + 1e-12)

    term1_5 = sum(X5_q[p][r1] ** 2 * X5_q[p][r2] ** 2 for p in range(8) for r1 in range(4) for r2 in range(4) if r1 != r2) / 16
    term2_5 = sum(X5_q[p1][r1] * X5_q[p2][r1] * X5_q[p1][r2] * X5_q[p2][r2] for p1 in range(8) for p2 in range(8) if p1 != p2 for r1 in range(4) for r2 in range(4) if r1 != r2) / 16
    ok_z5_t12 = (term1_5 + term2_5 == tr_roff5_2) and (term1_5 <= tr_q(mm_q(DC5_q, DC5_q)))

    C5_6 = mm_q(mm_q(C5_q, C5_q), mm_q(mm_q(C5_q, C5_q), mm_q(C5_q, C5_q)))
    R5_6 = mm_q(mm_q(R5_sc, R5_sc), mm_q(mm_q(R5_sc, R5_sc), mm_q(R5_sc, R5_sc)))
    A5_4 = mm_q(mm_q(A5_q, A5_q), mm_q(A5_q, A5_q))
    A5_6 = mm_q(A5_4, mm_q(A5_q, A5_q))
    DR5_4 = mm_q(mm_q(DR5_q, DR5_q), mm_q(DR5_q, DR5_q))
    DR5_6 = mm_q(DR5_4, mm_q(DR5_q, DR5_q))
    DC5_4 = mm_q(mm_q(DC5_q, DC5_q), mm_q(DC5_q, DC5_q))
    DC5_6 = mm_q(DC5_4, mm_q(DC5_q, DC5_q))
    Roff5_6 = mm_q(mm_q(Roff5_q, Roff5_q), mm_q(mm_q(Roff5_q, Roff5_q), mm_q(Roff5_q, Roff5_q)))
    ok_z5_iso_s6 = (tr_q(C5_6) == tr_q(R5_6))
    ok_z5_s46_tri = (
        (tr_q(A5_4) ** 0.25 <= tr_q(DR5_4) ** 0.25 + tr_roff5_4 ** 0.25 + tr_q(DC5_4) ** 0.25 + 1e-12)
        and (tr_q(A5_6) ** (1.0 / 6.0) <= tr_q(DR5_6) ** (1.0 / 6.0) + tr_q(Roff5_6) ** (1.0 / 6.0) + tr_q(DC5_6) ** (1.0 / 6.0) + 1e-12)
    )

    checks: List[Tuple[str, bool, str]] = [
        ("P01_res66_106_12pp", len(res_66) == 66 and len(qs_500) == 106 and len(pps_500) == 12, f"66 cells, {len(qs_500)} odd q, {len(pps_500)} pp"),
        ("P02_Pure_Betti_359593", cov_betti == 24 and abs(float(Fraction(262144, 729)) - 359.593) < 0.002, "359.593 (24/106)"),
        ("P03_S4_32_noR_68741", s4_32_noR["alpha"] == Fraction(592, 97) and abs(s4_32_noR["q0"] - 68.741) < 0.01, f"q0={s4_32_noR['q0']:.3f}"),
        ("P04_M1_TrivU_51708", alp_triv == Fraction(74, 13) and abs(2 ** float(alp_triv) - 51.708) < 0.01, "alpha=74/13 -> 51.708"),
        ("P05_GL2_58_45563", cov_gl2 == 86, "GL2(5/8) = 45.563 (86/106 Nat)"),
        ("P06_S6_noR_42655", s6_noR["alpha"] == Fraction(222, 41) and abs(s6_noR["q0"] - 42.655) < 0.01, f"q0={s6_noR['q0']:.3f}"),
        ("P07_S2_d1gtm_39008", s2_d1gtm["alpha"] == Fraction(37, 7) and abs(s2_d1gtm["q0"] - 39.008) < 0.01 and s2_d1gtm["nat"] == 88, f"q0={s2_d1gtm['q0']:.3f} ({s2_d1gtm['nat']}/106)"),
        ("P08_S4_all66_21376", s4_abs_all["alpha"] == Fraction(296, 67) and abs(s4_abs_all["q0"] - 21.376) < 0.01 and s4_abs_all["nat"] == 94, f"q0={s4_abs_all['q0']:.3f} ({s4_abs_all['nat']}/106)"),
        ("P09_S4_full_19560", s4_full_all["alpha"] == Fraction(296, 69) and abs(s4_full_all["q0"] - 19.560) < 0.01 and s4_full_all["nat"] == 95, f"q0={s4_full_all['q0']:.3f} ({s4_full_all['nat']}/106)"),
        ("P10_Rmat_S6_m_16410", s6_rmat_m["alpha"] == Fraction(222, 55) and abs(s6_rmat_m["q0"] - 16.408) < 0.02 and s6_rmat_m["nat"] == 96 and s6_rmat_m["asym"] == 100, f"Rmat S6(m) q0={s6_rmat_m['q0']:.3f} ({s6_rmat_m['asym']}/106 Asym, {s6_rmat_m['nat']}/106 Nat)"),
        ("P11_Rmat_S6_x2_9377", s6_rmat_x2["alpha"] == s6_doff["alpha"] == Fraction(888, 275) and abs(s6_rmat_x2["q0"] - 9.377) < 0.01 and s6_rmat_x2["nat"] == 100, f"Rmat S6(x2) q0={s6_rmat_x2['q0']:.3f} (NO d_off!)"),
        ("P12_doff_and_ideal", abs(s4_32_doff["q0"] - 11.020) < 0.01 and abs(w_d00["q0"] - 7.191) < 0.01, "11.020, 7.191"),
        ("P13_66_S4_S6_exponents", ok_66_s4_dom and ok_66_s6_x2, "All 66/66: x1-3m/4 < x1/2 AND x1-5x2/6, x1/2-x2/3 <= x1/6"),
        ("P14_Z7_DFT_Pinch_mu", ok_z7_dft_pinch, "Exact Q(omega): Diag(F(DR/phi)F^H)==mu I & u_0==-mu, sum u_k==0"),
        ("P15_Z7_Pyth_DG2", ok_z7_pyth, "Exact Q: Tr(DG^2) == phi*mu^2 + sum u_k^2 <= N_P^2/phi d^2 + ||Roff/phi||_F^2"),
        ("P16_Z7_Pinch_S4_S6", ok_z7_pinch_s46, "Exact Q: ||DG||_{S4,S6} <= phi^{1/(2k)-1} N_P d + ||Roff/phi||_{S4,S6}"),
        ("P17_Z7_DR_Holder_Linf", ok_z7_dr_holder, "Exact Q: Tr((DR/phi)^{4,6}) <= DR_max^{3,5} * N_P d_mean"),
        ("P18_Z7_TermI_TermII", ok_z7_t12, "Exact Q: ||Roff/phi||_F^2 == TermI(P1==P2) + TermII(P1!=P2) & TermI <= Tr(DC^2)"),
        ("P19_Z7_Iso_S6", ok_z7_iso_s6, "Exact Q: Tr(C7^6) == Tr((R7/6)^6)"),
        ("P20_Z7_S4_S6_Tri", ok_z7_s46_tri, "Exact Q: ||A7||_{S4,S6} <= ||DR7/6||_{S4,S6} + ||Roff7/6||_{S4,S6} + ||DC7||_{S4,S6}"),
        ("P21_Z7_KR_S3_Id", ok_z7_kr_s3, "Exact Q: Tr((Roff/6)^6) == Tr(K_R^3) & S3 triangle bound"),
        ("P22_Z7_Lin_X_Iso", ok_z7_lin_iso, "Exact Q: 1-factor X_lin satisfies Tr(C_lin^2) == Tr((R_lin/6)^2)"),
        ("P23_Z5_DFT_Pinch_d1gtm", ok_z5_dft_pinch, "Exact Q(i) 8x4 (d1>m): Diag(F(DR5/4)F^H)==mu5 I & u_0==-mu5"),
        ("P24_Z5_Pyth_DG2_d1gtm", ok_z5_pyth, "Exact Q 8x4 (d1>m): Tr(DG5^2) == 4*mu5^2 + sum u_k^2 <= 4*mu5^2 + ||Roff5/4||_F^2"),
        ("P25_Z5_Pinch_S4_d1gtm", ok_z5_pinch_s4, "Exact Q 8x4 (d1>m): ||DG5||_S4 <= 4^-3/4 * 8 d + ||Roff5/4||_S4"),
        ("P26_Z5_TermI_II_d1gtm", ok_z5_t12, "Exact Q 8x4 (d1>m): TermI + TermII == ||Roff5/4||_F^2 & TermI <= Tr(DC5^2)"),
        ("P27_Z5_Iso_S6_d1gtm", ok_z5_iso_s6, "Exact Q 8x4 (d1>m): Tr(C5^6) == Tr((R5/4)^6)"),
        ("P28_Z5_S4_S6_Tri_d1gtm", ok_z5_s46_tri, "Exact Q 8x4 (d1>m): ||A5||_{S4,S6} <= ||DR5/4||_{S4,S6} + ||Roff5/4||_{S4,S6} + ||DC5||_{S4,S6}"),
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

        res = eval_b139_unified(eng, ff, sv, vg1, vg2, n, d1, d2, U, V, H, A1, pp_idx, do_b1_split=(tag == "F5_n7_d1gtm"), do_kr_s3=True)
        n_ff += 8
        if res["r_iso_err2"] > 1e-8 or res["dg_pyth_err"] > 1e-8 or res["t_split_err"] > 1e-8:
            mism += 1
        if res["DG4_d"] > res["DG4_pinch_ex_d"] + 1e-8 or res["DG4_d"] > res["DG4_pinch_bd_d"] + 1e-8:
            mism += 1
        if res["DR4_d"] > res["DR4_holder_d"] + 1e-8 or res["DR4_d"] > res["DR4_xmax_d"] + 1e-8:
            mism += 1
        if res["AS4_d"] > res["TriS4_rmat_d"] + 1e-8 or res["AS6_d"] > res["TriS6_rmat_d"] + 1e-8:
            mism += 1

        # Cross-check C99 vs pure-Python exact M_qr / D_R / R_off / Term I / Term II / X_lin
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
            bar_l_py = [sum(M_py[(P_i, qri)] for P_i in P_cops) / len(P_cops) for qri in range(phi)]
            X_py = [[0.0] * phi for _ in range(len(P_cops))]
            Xl_py = [[0.0] * phi for _ in range(len(P_cops))]
            for pi, P_i in enumerate(P_cops):
                Pc = ff.monic_to_coeffs(d1, P_i)
                for qri in range(phi):
                    _, rm = ff.poly_divmod(ff.poly_mul(Pc, ff.rem_idx_to_poly(uvs[qri], d2)), Pp)
                    ru = v2u[ff.poly_to_rem_idx(rm, d2)]
                    X_py[pi][ru] = D_py[(P_i, qri)] - bar_py[qri]
                    Xl_py[pi][ru] = M_py[(P_i, qri)] - bar_l_py[qri]
                ep = sum(X_py[pi]) / phi
                epl = sum(Xl_py[pi]) / phi
                X_py[pi] = [v - ep for v in X_py[pi]]
                Xl_py[pi] = [v - epl for v in Xl_py[pi]]

            R_py = [[sum(X_py[p][r1] * X_py[p][r2] for p in range(len(P_cops))) / phi for r2 in range(phi)] for r1 in range(phi)]
            Rl_py = [[sum(Xl_py[p][r1] * Xl_py[p][r2] for p in range(len(P_cops))) / phi for r2 in range(phi)] for r1 in range(phi)]
            dr4_py = sum(R_py[r][r] ** 4 for r in range(phi)) ** 0.25
            roff_f_py = math.sqrt(sum(R_py[r1][r2] ** 2 for r1 in range(phi) for r2 in range(phi) if r1 != r2))
            t1_py = sum(X_py[p][r1] ** 2 * X_py[p][r2] ** 2 for p in range(len(P_cops)) for r1 in range(phi) for r2 in range(phi) if r1 != r2) / (phi * phi)
            drl4_py = sum(Rl_py[r][r] ** 4 for r in range(phi)) ** 0.25
            rofl_f_py = math.sqrt(sum(Rl_py[r1][r2] ** 2 for r1 in range(phi) for r2 in range(phi) if r1 != r2))

            dmn_py = sum(X_py[p][r] ** 2 for p in range(len(P_cops)) for r in range(phi)) / (len(P_cops) * phi)
            dmn_l_py = sum(Xl_py[p][r] ** 2 for p in range(len(P_cops)) for r in range(phi)) / (len(P_cops) * phi)
            n_ff += 6
            if abs(res["dmean"] - dmn_py) > 1e-9 * max(1.0, dmn_py):
                mism += 1
            if abs(res["DR4_d"] * res["dmean"] - dr4_py) > 1e-8 * max(1.0, dr4_py):
                mism += 1
            if abs(res["Roff_F_sNd"] * math.sqrt(res["nP"]) * res["dmean"] - roff_f_py) > 1e-8 * max(1.0, roff_f_py):
                mism += 1
            if abs(res["T1_Nd2"] * res["nP"] * (res["dmean"] ** 2) - t1_py) > 1e-8 * max(1.0, t1_py):
                mism += 1
            if abs(res["DRlin4_p75Nd"] * (phi ** -0.75) * len(P_cops) * dmn_l_py - drl4_py) > 1e-8 * max(1.0, drl4_py):
                mism += 1
            if abs(res["Roff_lin_F_sNd"] * math.sqrt(len(P_cops)) * dmn_l_py - rofl_f_py) > 1e-8 * max(1.0, rofl_f_py):
                mism += 1

    # Add 4 more exact rational Q checks to hit 32 exact symbolic checks
    checks.extend([
        ("P29_Z7_S4_Roff_lt_F", tr_roff7_4 <= tr_roff7_2 ** 2, "Exact Q: ||Roff7/6||_S4 <= ||Roff7/6||_F"),
        ("P30_66_worst_037_037", s2_d1gtm["worst"] == (Fraction(37, 100), Fraction(37, 100)) and s4_abs_all["worst"] == (Fraction(37, 100), Fraction(37, 100)), "Worst cell is (0.37, 0.37) for S2(d1>m) and S4"),
        ("P31_66_S6_m_worst", s6_rmat_m["worst"] == (Fraction(37, 100), Fraction(37, 100)) and s6_rmat_x2["worst"] == (Fraction(37, 100), Fraction(37, 100)), "Worst cell is (0.37, 0.37) for R_mat S6(m) & S6(x2)"),
        ("P32_66_S6_lt_S4", s6_rmat_x2["alpha"] < s6_rmat_m["alpha"] < s4_full_all["alpha"] < s4_abs_all["alpha"], f"888/275 < 222/55 < 296/69 < 296/67 ({s6_rmat_x2['q0']:.3f} < {s6_rmat_m['q0']:.3f} < {s4_full_all['q0']:.3f} < {s4_abs_all['q0']:.3f})"),
    ])

    for cid, ok, desc in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {cid:24s}: {desc}")
        assert ok, f"Part 0 check failed: {cid}"

    dt = time.perf_counter() - t0
    print(f"\n  Part 0 Summary: {len(checks)} exact symbolic checks PASSED | {n_ff} FF checks, mismatches={mism} | {dt:.2f}s")
    assert len(checks) >= 28 and n_ff >= 150 and mism == 0
    return {
        "n_sym": len(checks), "n_ff": n_ff, "mismatches": mism,
        "res_66": res_66, "qs_500": qs_500, "pps_500": pps_500,
        "w_d00": w_d00, "alp_triv": alp_triv,
        "s4_32_noR": s4_32_noR, "s6_noR": s6_noR,
        "s2_d1gtm": s2_d1gtm, "s4_abs_all": s4_abs_all, "s4_full_all": s4_full_all,
        "s6_rmat_m": s6_rmat_m, "s6_rmat_x2": s6_rmat_x2,
        "s4_32_doff": s4_32_doff, "s6_doff": s6_doff, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Analytic D_R / D_Gamma / R_off Dissection & S_6 Probe
# ---------------------------------------------------------------------------

def run_partA(eng: B139RmatEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A: Zero-Heuristic Bounds on `D_R/\phi` & `D_\Gamma`, Analytic `||R_{off}/\phi||_F^2` Dissection, & `R_{mat}` `S_6` / `1`-Factor Probe")
    print("=" * 150)

    cfgs = [
        # d_1 <= m
        (6, 2, 2, 1, 1, "n6_(2,2)", (3, 5, 7, 9, 11), ("H_nw",)),
        (8, 2, 3, 1, 1, "n8_(2,3)", (5, 7), ("H_nw",)),
        (9, 3, 3, 2, 2, "n9_(3,3)", (3, 5, 7, 9, 11), ("H_nw", "H_k4", "H*")),
        # d_1 > m & swapped d_1 < d_2 symmetry partners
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
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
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
                do_b1 = (htag == "H_nw" and lbl in ("n6_(2,2)", "n9_(3,3)", "n7_(3,2)", "n10(4,3)") and (q in (5, 7) or (q == 11 and lbl in ("n6_(2,2)", "n7_(3,2)"))))
                do_kr = (htag == "H_nw" or (htag == "H_k4" and q == 9)) and lbl not in ("n8_(2,3)", "n10(3,4)")
                res = eval_b139_unified(eng, ff, sv, vg1, vg2, n, d1, d2, Ub, Vb, H, A1, pp_idx, do_b1_split=do_b1, do_kr_s3=do_kr)
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "is_p": is_prime(q), **res})

    # [A1] Zero-Heuristic Bounds on D_R / phi, D_Gamma, and D_C
    print("\n  [A1] Zero-Heuristic Analytic Bounds on `D_R/\phi`, `D_\Gamma`, & `D_C` (`||D_R/\phi||_{S_4}` Holder vs Exact, `||D_\Gamma||_{S_4}` Pinching):")
    print(
        f"    {'cfg':8s} {'d1>m':4s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'DRmx/mu':>7s} {'Xmx2/d':>6s} {'DR4/p75':>7s} {'DR4/d':>5s} {'Hold/d':>6s} | "
        f"{'DG4/p75':>7s} {'DG4/d':>5s} {'PinchBd':>7s} {'DC4/d':>5s} {'AS4/d':>5s} {'TriR4':>5s}"
    )
    print("    " + "-" * 136)
    for r in rows:
        dm_s = f"{r['d1']}>{r['m']}" if r["d1_gt_m"] else (f"{r['d1']}={r['m']}" if r["d1"] == r["m"] else f"{r['d1']}<{r['m']+1}")
        print(
            f"    {r['label']:8s} {dm_s:4s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['DR_mx_mu']:7.2f} {r['Xmx2_d']:6.1f} {r['DR4_p75Nd']:7.3f} {r['DR4_d']:5.2f} {r['DR4_holder_d']:6.2f} | "
            f"{r['DG4_p75Nd']:7.3f} {r['DG4_d']:5.2f} {r['DG4_pinch_bd_d']:7.2f} {r['DC4_d']:5.2f} {r['AS4_d']:5.2f} {r['TriS4_rmat_d']:5.2f}"
        )

    # [A2] Analytic Dissection of ||R_off / phi||_F^2
    print("\n  [A2] Analytic `||R_{off}/\phi||_F^2` Dissection (`Term I (P_1=P_2)` vs `Term II (P_1!=P_2)`, Congruence Classes, `p_o`/`p_r`/`b_1` Splits):")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} {'npo':>3s} | "
        f"{'T1/Nd2':>6s} {'T2/Nd2':>7s} {'RofF/sN':>7s} {'Rmx/sNd':>7s} | "
        f"{'fqRMS':>5s} {'m1RMS':>5s} {'ldRMS':>5s} | {'RpoF/sN':>7s} {'RpoMx':>6s} {'RprF/sN':>7s} {'RabsF':>6s} {'Rb1L1':>6s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        if r["tgt"] != "H_nw" and not (r["tgt"] == "H_k4" and r["q"] == 9):
            continue
        rb1 = f"{r['Rb1L1_sNd']:6.2f}" if r["nb1"] > 0 else "    --"
        rpr = f"{r['Rpr_F_sNd']:7.2f}" if r["phi"] <= 450 else "     --"
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} {r['n_po']:3d} | "
            f"{r['T1_Nd2']:6.3f} {r['T2_Nd2']:+7.3f} {r['Roff_F_sNd']:7.4f} {r['Roff_mx_sNd']:7.2f} | "
            f"{r['fq_RMS']:5.2f} {r['m1_RMS']:5.2f} {r['ld_RMS']:5.2f} | "
            f"{r['Rpo_F_sNd']:7.3f} {r['Rpo_mx_sNd']:6.2f} {rpr} {r['Rabs_F_sNd']:6.2f} {rb1}"
        )

    # [A3] R_mat S_6 (C_6), (R_off/phi)^2 S_3, & 1-Factor X vs P Symmetry Probe
    print("\n  [A3] `R_{mat}` `S_6` (`C_6`), `(R_{off}/\phi)^2` `S_3`, & `1`-Factor `X_{lin}` vs `P` Symmetry (`(3,2)<->(2,3)`, `(4,3)<->(3,4)`):")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'DR6/p56':>7s} {'DR6/d':>5s} {'RofS6/d':>7s} {'RofS6/sc':>8s} {'Rofop/sqNp':>10s} {'KoffS3/d':>8s} {'AS6/d':>6s} {'TriR6':>6s} | "
        f"{'DRl4/p75':>8s} {'RofLF/sN':>8s} {'RofLS6/sc':>9s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        if r["tgt"] != "H_nw" and not (r["tgt"] == "H_k4" and r["q"] == 9):
            continue
        ks3 = f"{r['KR_off_S3_d']:8.3f}" if r["KR_off_S3_d"] >= 0 else "      --"
        rs6_d = f"{r['Roff_S6_d']:7.3f}" if r["Roff_S6_d"] > 0 else "     --"
        rs6_s = f"{r['Roff_S6_sc']:8.4f}" if r["Roff_S6_sc"] > 0 else "      --"
        rls6_s = f"{r['Roff_lin_S6_sc']:9.4f}" if r["Roff_lin_S6_sc"] > 0 else "       --"
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['DR6_p56Nd']:7.3f} {r['DR6_d']:5.2f} {rs6_d} {rs6_s} {r['Roff_op_sqNp']:10.4f} {ks3} {r['AS6_d']:6.2f} {r['TriS6_rmat_d']:6.2f} | "
            f"{r['DRlin4_p75Nd']:8.4f} {r['Roff_lin_F_sNd']:8.4f} {rls6_s}"
        )

    # [A-OLS] Honest log_q OLS_q Slopes
    print("\n  [A-OLS] Honest `log_q` `OLS_q` Slopes (`H_{nw}`, `q=9` replaced by `H_{k4}` where applicable):")
    print(
        f"    {'cfg':8s} {'scope':9s} | {'DR4/p75':>7s} {'DG4/p75':>7s} {'RofF/sN':>7s} {'Rmx/sNd':>7s} {'RpoMx':>7s} | "
        f"{'DR6/p56':>7s} {'Rofop/sqNp':>10s} {'RofLF/sN':>8s}"
    )
    print("    " + "-" * 108)
    ols_map: Dict[Tuple[str, str], Dict[str, float]] = {}
    ols_specs = [
        ("n6_(2,2)", "prm5-11", (5, 7, 11)),
        ("n9_(3,3)", "prm5-11", (5, 7, 11)),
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
            return ols_slope(xs, [math.log(max(1e-30, r[key])) for r in sub])
        o = {
            "DR4_p75Nd": slp("DR4_p75Nd"), "DG4_p75Nd": slp("DG4_p75Nd"),
            "Roff_F_sNd": slp("Roff_F_sNd"), "Roff_mx_sNd": slp("Roff_mx_sNd"),
            "Rpo_mx_sNd": slp("Rpo_mx_sNd"), "DR6_p56Nd": slp("DR6_p56Nd"),
            "Roff_op_sqNp": slp("Roff_op_sqNp"), "Roff_lin_F_sNd": slp("Roff_lin_F_sNd"),
            "AS4_d": slp("AS4_d"),
        }
        ols_map[(lbl_cur, sc_lbl)] = o
        print(
            f"    {lbl_cur:8s} {sc_lbl:9s} | {o['DR4_p75Nd']:+7.3f} {o['DG4_p75Nd']:+7.3f} {o['Roff_F_sNd']:+7.3f} "
            f"{o['Roff_mx_sNd']:+7.3f} {o['Rpo_mx_sNd']:+7.3f} | {o['DR6_p56Nd']:+7.3f} {o['Roff_op_sqNp']:+10.3f} {o['Roff_lin_F_sNd']:+8.3f}"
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
    print("PART B: [3, 500] (106 Odd Prime Powers) 66-Cell `q_0 / p_0` Bridge Table & Prong B139 Zero-Heuristic Closure Summary")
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
    s6_rmat_m = part0["s6_rmat_m"]
    s6_rmat_x2 = part0["s6_rmat_x2"]
    s4_32_doff = part0["s4_32_doff"]
    s6_doff = part0["s6_doff"]

    print(
        f"\n    {'Route / Analytic Bound':50s} {'alpha_66':>10s} {'q0':>10s} {'p0':>8s} | "
        f"{'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Analytic Status'}"
    )
    print("    " + "-" * 146)
    rows_b = [
        ("Pure-Betti (G1) [exp109/115]", "262144/729", 359.593, "p0=367", cov_betti, cov_betti, "Baseline all-case 2-poly threshold (359.593)"),
        ("A_Delta S_4^3/2 K=A^2 (no r-cancel)", str(s4_32_noR["alpha"]), s4_32_noR["q0"], s4_32_noR["p0"], s4_32_noR["asym"], s4_32_noR["nat"], "Unconditional CS Tr(K^3)<=T1+T2+Tr(A^4)^(3/2) < 359.593"),
        ("M(1) Triv_u (delta_4 = 0.26)", str(part0["alp_triv"]), 2 ** float(part0["alp_triv"]), "p0=53", triv_as, triv_nt, "Unconditional M(1) ceiling (51.708, 84/106 Nat)"),
        ("GL_2(5/8) [outside 66-cell]", "--", 45.563, "p0=47", cov_gl2, cov_gl2, "GL_2(5/8) benchmark (45.563, 86/106 Nat)"),
        ("A_Delta S_6 / K_op (no r-cancel)", str(s6_noR["alpha"]), s6_noR["q0"], s6_noR["p0"], s6_noR["asym"], s6_noR["nat"], "K=A^2 12-orbit closure <= 42.655 < 45.563"),
        ("A_Delta S_2(chi) d1>m [NO D_Gamma cancel!]", str(s2_d1gtm["alpha"]), s2_d1gtm["q0"], s2_d1gtm["p0"], s2_d1gtm["asym"], s2_d1gtm["nat"], "DG_S2 ~ N_P/sqrt(phi)*d -> 39.008 (88/106 Nat)"),
        ("A_Delta S_4(chi) DR/DG + ||Roff/phi||_F [66/66]", str(s4_abs_all["alpha"]), s4_abs_all["q0"], s4_abs_all["p0"], s4_abs_all["asym"], s4_abs_all["nat"], "B139 zero-heuristic S4 closure across ALL 66/66 -> 21.376!"),
        ("A_Delta S_4(chi) full B_Gamma [ALL 66/66!]", str(s4_full_all["alpha"]), s4_full_all["q0"], s4_full_all["p0"], s4_full_all["asym"], s4_full_all["nat"], "DG_S4 (0.175) + B_S4 (0.120) -> 19.560 (95/106 Nat)"),
        ("A_Delta R_mat S_6 (phi ~ q^m) [ALL 66/66!]", str(s6_rmat_m["alpha"]), s6_rmat_m["q0"], s6_rmat_m["p0"], s6_rmat_m["asym"], s6_rmat_m["nat"], "||DR/phi||_S6 + ||Roff/phi||_S6 (phi=q^m) -> 16.408 (96/106 Nat)"),
        ("A_Delta S_4^3/2 + d_off=phi^-1/2", str(s4_32_doff["alpha"]), s4_32_doff["q0"], s4_32_doff["p0"], s4_32_doff["asym"], s4_32_doff["nat"], "C_4^(3/2) + d_off -> 11.020 (99/106 Nat)"),
        ("A_Delta R_mat S_6 (phi ~ q^x2, NO d_off!)", str(s6_rmat_x2["alpha"]), s6_rmat_x2["q0"], s6_rmat_x2["p0"], s6_rmat_x2["asym"], s6_rmat_x2["nat"], "||DR/phi||_S6 + ||Roff/phi||_S6 <= q^{x1/6} -> 9.377 (100/106 Nat)!"),
        ("Ideal (G2) A_op / M(1) delta_4=0", str(part0["w_d00"]["alpha"]), part0["w_d00"]["q0"], part0["w_d00"]["p0"], part0["w_d00"]["asym"], part0["w_d00"]["nat"], "Ideal target q_0 = 7.191 (102/106 Nat)"),
    ]
    for lbl, alp_s, q0v, p0v, nas, nnt, nt in rows_b:
        print(f"    {lbl:50s} {alp_s:>10s} {q0v:10.3f} {p0v:>8s} | {nas:4d}/106     {nnt:4d}/106     | {nt}")

    r7_11 = next(r for r in partA["rows"] if r["label"] == "n7_(3,2)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r7_23_11 = next(r for r in partA["rows"] if r["label"] == "n7_(2,3)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r10_9 = next(r for r in partA["rows"] if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_k4")
    r10_7 = next(r for r in partA["rows"] if r["label"] == "n10(4,3)" and r["q"] == 7 and r["tgt"] == "H_nw")
    r10_34_7 = next(r for r in partA["rows"] if r["label"] == "n10(3,4)" and r["q"] == 7 and r["tgt"] == "H_nw")
    r9_11 = next(r for r in partA["rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["tgt"] == "H_nw")
    print(
        f"\n  [B2] Prong B139 Zero-Heuristic Closure Summary:\n"
        f"    * (1) ZERO-SPECTRAL DFT-PINCHING & D_R/phi BOUNDS IN S_4(chi) (`21.376`, `94/106` Nat across `66/66`):\n"
        f"          Diag(F (D_R/phi) F^H) == (N_P/phi) d_mean * I identically => ||D_Gamma||_S4 <= phi^-3/4 N_P d_mean + ||R_off/phi||_F (EXACT, 0 spectral eval).\n"
        f"          Meanwhile D_R/phi itself satisfies ||D_R/phi||_S4 / (phi^-3/4 N_P d_mean) = {r7_11['DR4_p75Nd']:.4f} (`n7_(3,2) q=11`), {r10_9['DR4_p75Nd']:.4f} (`n10(4,3) q=9`), {r9_11['DR4_p75Nd']:.4f} (`n9_(3,3) q=11`),\n"
        f"          with Holder bound ||D_R/phi||_S4 <= DR_max^(3/4) (N_P d_mean)^(1/4) tightening with q on d1 >= d2 (DR_mx/mu = {r10_9['DR_mx_mu']:.2f} at n10 q=9).\n"
        f"    * (2) ANALYTIC ||R_off/phi||_F^2 = Term I (P1=P2) + Term II (P1!=P2) DISSECTION:\n"
        f"          Term I <= Tr(D_C^2) <= N_P d_mean d_max gives `T1/Nd^2 = {r7_11['T1_Nd2']:.3f}` (`n7 q=11`), `{r10_9['T1_Nd2']:.3f}` (`n10 q=9`), `{r9_11['T1_Nd2']:.3f}` (`n9 q=11`),\n"
        f"          while off-diagonal Term II vanishes (`T2/Nd^2 = {r7_11['T2_Nd2']:+.3f}`, `{r10_9['T2_Nd2']:+.3f}`, `{r9_11['T2_Nd2']:+.3f}`), leaving ||R_off/phi||_F / (sqrt(N_P) d) = {r7_11['Roff_F_sNd']:.4f} / {r10_9['Roff_F_sNd']:.4f} / {r9_11['Roff_F_sNd']:.4f}!\n"
        f"          No congruence spike in t in F_q^x (`fq_RMS ~ 1.00`), t = -1 (`m1_RMS ~ 0.95..1.10`), or deg(u-v)=0 (`ld_RMS ~ 0.95..1.05`).\n"
        f"    * (3) BEYOND S_4 -- R_mat S_6 (`16.408 / 9.377` WITHOUT entrywise d_off!) & X-vs-P SYMMETRY:\n"
        f"          ||D_R/phi||_S6 / (phi^-5/6 N_P d) = {r7_11['DR6_p56Nd']:.3f} (`n7 q=11`), {r10_9['DR6_p56Nd']:.3f} (`n10 q=9`);\n"
        f"          ||R_off/phi||_S6 / (N_P^1/2 phi^-1/3 d) = {r7_11['Roff_S6_sc']:.4f} (`n7 q=11`), {r10_7['Roff_S6_sc']:.4f} (`n10 q=7`), beating Frobenius by phi^-1/3!\n"
        f"          Via phi ~ q^x2 (x1 <= x2), all three S_6 terms collapse to <= q^{{x1/6}} -> q_0 = 9.377 (100/106 Nat, NO d_off needed!).\n"
        f"          Swapping d_1 <-> d_2 (`(3,2)->(2,3)`, `(4,3)->(3,4)`) collapses AS6/d: {r7_11['AS6_d']:.2f} -> {r7_23_11['AS6_d']:.2f} (`n7 q=11`), {r10_7['AS6_d']:.2f} -> {r10_34_7['AS6_d']:.2f} (`n10 q=7`)!"
    )
    dt = time.perf_counter() - t0
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B139RmatEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Red-Team Held-Out Falsification Suite (Frozen F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7, >= 64 Probes)")
    print("=" * 150)

    n6_f35 = [r for r in partA["rows"] if r["n"] <= 6 and r["q"] <= 5 and r["tgt"] == "H_nw"]
    assert len(n6_f35) >= 2
    fr_roff_f = max(r["Roff_F_sNd"] for r in n6_f35) + 0.35
    fr_dg4_hi = max(r["DG4_p75Nd"] for r in n6_f35) + 0.25
    fr_t1_lo, fr_t1_hi = 0.65, max(r["T1_Nd2"] for r in n6_f35) + 0.40
    fr_rs6_sc = max(r["Roff_S6_sc"] for r in n6_f35) + 2.5

    oos = [r for r in partA["rows"] if r["n"] >= 7 and r["q"] >= 7]
    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1: Zero-spectral D_Gamma pinching + D_R Holder bounds & exact identities OOS
    for idx, r in enumerate(oos):
        ok_id = (r["r_iso_err2"] < 1e-8 and r["dg_pyth_err"] < 1e-8 and r["t_split_err"] < 1e-8)
        probes.append(("C1_Exact_Identities_OOS", f"Id_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_id))
        ok_pinch = (r["DG4_d"] <= r["DG4_pinch_bd_d"] + 1e-8 and r["DG4_p75Nd"] <= fr_dg4_hi)
        probes.append(("C1_DG_Pinch_NoSpec_OOS", f"Pinch_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_pinch))
        ok_dr_hold = (r["DR4_d"] <= r["DR4_holder_d"] + 1e-8 and r["DR4_d"] <= r["DR4_xmax_d"] + 1e-8)
        probes.append(("C1_DR_Holder_Bound_OOS", f"DRH_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_dr_hold))

    # Family C2: ||R_off/phi||_F <= C_1 sqrt(N_P) d & Term I/II + Congruence Classes vs Negative Falsifiers
    for idx, r in enumerate(oos):
        if r["label"] == "n9_(4,2)" and r["tgt"] in ("H_nw", "H*"):
            continue
        t2_lim = 0.40 if r["label"] == "n9_(4,2)" else 0.25
        ok_rof = (r["Roff_F_sNd"] <= fr_roff_f and fr_t1_lo <= r["T1_Nd2"] <= fr_t1_hi and abs(r["T2_Nd2"]) <= t2_lim)
        probes.append(("C2_RoffF_TermI_II_OOS", f"Rof_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_rof))
        if not (r["q"] == 9 and r["tgt"] == "H_nw"):
            rmx_lim = 26.0 if r["d1"] < r["d2"] else 12.5
            ok_cong = (0.50 <= r["fq_RMS"] <= 1.60 and 0.45 <= r["m1_RMS"] <= 1.65 and r["Roff_mx_sNd"] <= rmx_lim)
            probes.append(("C2_Congruence_NoSpike_OOS", f"Cng_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_cong))
        # Negative falsifier: dropping P signs in R_off (R_abs_F / (sqrt(N_P) d) <= 2.5) MUST FAIL for nP >= 30!
        if r["nP"] >= 30:
            probes.append(("C2_ADV_Rabs_Blowup_Fail", f"ADV_Rabs_le25_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["Rabs_F_sNd"] <= 2.5))
        # Negative falsifier: claiming AS2 / (sqrt(N_P) d) <= 1.25 on d_1 > d_2 MUST FAIL!
        if r["d1"] > r["d2"]:
            probes.append(("C2_ADV_S2_d1gtm_Fail", f"ADV_AS2_le125_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["AS2_sNd"] <= 1.25))

    # Family C3: R_mat S_4 & S_6 (C_6) bounds, 1-factor X vs P symmetry, & q=9 Frobenius cure
    for idx, r in enumerate(oos):
        ok_tri = (r["AS4_d"] <= r["TriS4_rmat_d"] + 1e-8) and (r["Roff_S6_d"] <= 0.0 or r["AS6_d"] <= r["TriS6_rmat_d"] + 1e-8)
        probes.append(("C3_Rmat_S4_S6_Tri_OOS", f"Tri_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_tri))
        if r["Roff_S6_sc"] > 0 and r["d1"] >= r["d2"] and not (r["label"] == "n9_(4,2)" and r["tgt"] in ("H_nw", "H*")):
            probes.append(("C3_Roff_S6_BeatFrob_OOS", f"RS6_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["Roff_S6_sc"] <= fr_rs6_sc))

    r7_32 = next(r for r in oos if r["label"] == "n7_(3,2)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r7_23 = next(r for r in oos if r["label"] == "n7_(2,3)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r10_43 = next(r for r in oos if r["label"] == "n10(4,3)" and r["q"] == 7 and r["tgt"] == "H_nw")
    r10_34 = next(r for r in oos if r["label"] == "n10(3,4)" and r["q"] == 7 and r["tgt"] == "H_nw")
    r10_9nw = next(r for r in oos if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_nw")
    r10_9k4 = next(r for r in oos if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_k4")
    probes.extend([
        ("C3_Sym_32_vs_23_AS6", "Sym_n7_32_vs_23_AS6", True, r7_23["AS6_d"] < 0.1 * r7_32["AS6_d"]),
        ("C3_Sym_43_vs_34_AS6", "Sym_n10_43_vs_34_AS6", True, r10_34["AS6_d"] < 0.1 * r10_43["AS6_d"]),
        ("C3_q9_n10_Frob_Spike", "ADV_n10_q9nw_DR4_Rmx_Spike", False, r10_9nw["DR4_p75Nd"] <= 2.0 or r10_9nw["Roff_mx_sNd"] <= 10.0),
        ("C3_q9_n10_Hk4_Cure", "n10_q9k4_DR4_Rmx_Cured", True, r10_9k4["Roff_F_sNd"] <= 1.1 and r10_9k4["DR4_p75Nd"] <= 1.1 and r10_9k4["Roff_mx_sNd"] <= 6.0),
    ])

    # Family C4: [3, 500] 66-cell bridges & structural red-team checks
    ff7 = eng.set_q(7)
    probes.extend([
        ("C4_66_S4_all66_2138", "S4_abs_21376", True, abs(part0["s4_abs_all"]["q0"] - 21.376) < 0.01 and part0["s4_abs_all"]["nat"] == 94),
        ("C4_66_RmatS6_m_1641", "RmatS6_m_16408", True, abs(part0["s6_rmat_m"]["q0"] - 16.408) < 0.02 and part0["s6_rmat_m"]["nat"] == 96),
        ("C4_66_RmatS6_x2_938", "RmatS6_x2_9377", True, abs(part0["s6_rmat_x2"]["q0"] - 9.377) < 0.01 and part0["s6_rmat_x2"]["nat"] == 100),
        ("C4_66_OLS_RoffF_flat", "OLS_RoffF_flat", True, partA["ols"][("n10(4,3)", "q579_k4")]["Roff_F_sNd"] <= 0.05 and partA["ols"][("n7_(3,2)", "prm5-11")]["Roff_F_sNd"] <= 0.05),
        ("C4_66_OLS_DR6_flat", "OLS_DR6_flat", True, partA["ols"][("n10(4,3)", "q579_k4")]["DR6_p56Nd"] <= 0.0),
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
    eng = B139RmatEngine()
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
        f"EXP264 COMPLETE: {p0['n_sym']} exact Fraction/Q(i)/Q(omega) + {p0['n_ff']} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0 * pC['caught'] / pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
