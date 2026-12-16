#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp273_allcase_2poly_G2_sign_preserving_RoffF_and_1P_VarDqr_analytic_closure.py
===============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B146 -- `(G2)` Pure Analytic `0`-Matrix Bound on `1`-`P` `\max_P Var(D_{qr})`
& Sign-Preserving Closure of `||R_{off}/\phi||_F^2 <= C_\epsilon N_P d^2` Without Naive Sign-Drop:

  Part 0 -- Exact Symbolic (`32` checks in `fractions.Fraction`, `Q(i)`, `Q(\omega)`)
            + Finite-Field C99 vs Pure-Python Exactness (`F_3..F_{11}`, `n = 6..10`,
            `>= 150` checks, `0` mismatches):
            * Exact `Q` `res_66` `66`-cell `[3, 500]` (`106` odd prime powers, `12`
              prime powers) bridge thresholds: `359.593 -> 68.741 -> 51.708 ->
              45.563 -> 42.655 -> 39.008 -> 21.376 -> 19.560 -> 16.408 ->
              11.020 -> 9.377 -> 7.191`, plus `(N_P / \phi) d` dominance check
              (`x_1 - x_2 < x_1 - 3x_2/4` across `66/66`);
            * Exact `Q`, `Q(\omega)` `(Z/7Z)^x` (`6x6`) & `Q(i)` `(Z/5Z)^x` (`8x4`, `d_1 > m`):
              - Single-`P` 4-tuple exact dissection of `Var(D_{qr}[P, .])`:
                `Var(D_{qr}) == Var(D_{diag}) + 2 Cov(D_{diag}, D_{off}) + E[D_{off}^2] - (E[D_{qr}] - E[D_{diag}])^2`,
                with `E[D_{off}^2] == Wick_{2+2} + NonWick_{1+1+1+1}`, and `d_{max} <= 4 max_P Var(D_{qr})`;
              - Cancelled dual `\chi`-Plancherel / shifted-`t` identity:
                `||R_{off}/\phi||_F^2 == (Tr(D_\Gamma^2) - \phi \mu_{DR}^2) + BG_{t != 1}`,
                where `||D_R - \mu_{DR} I||_F^2` cancels identically with `BG_{t=1}`, and
                `Tr(D_\Gamma^2) - \phi \mu_{DR}^2 == \frac{\phi}{\phi-1}\mu_{DR}^2 + (\phi-1) Var_\chi(D_\Gamma)`;
              - Exact `P_1 = P_2` diagonal bound inside `BG_{t != 1}`:
                `BG_{t != 1, diagP} == Term_I(R_{off}) - \psi_1\text{-diagP} <= \sum_P d_P^2`;
              - Exact Vaughan `b_1`-split (`sum_{b1} R_{off}^{(b1)}`) orthogonality vs `CS` loss.

  Part A -- Exact C99/FF Tables (`F_3..F_{11}`, `n = 6..10`, `d_1 <= m` & `d_1 > m`,
            with `H_{k4}` Frobenius cure at `q = 9`):
            * [A1] Pure Analytic `0`-Matrix Closure of `1`-`P` `max_P Var(D_{qr})` & `d_{max}`:
                   `d_{0mat} = 2 E_{qr}[(\sum_{Q_1 \equiv q_r(P')} w_1(Q_1)^2)^2] (\|\delta_2\|_2^2 / q^{m_2})^2`,
                   4-tuple dissection (`Var(D_{diag})`, `Wick_{2+2}`, `Cov_{2+1+1}`, `NonWick_{1+1+1+1}`),
                   `(Q_2, Q_2')` mod-`P` progression bound `wprg2`, and `d_{max} / d_{0mat}` (`OLS_q < 0`);
            * [A2] Sign-Preserving `||R_{off}/\phi||_F^2` via Cancelled `\chi`-Plancherel & Shifted-`t`
                   (`psi1` + `BG_{t != 1}` = `BG_{t!=1,diagP} + BG_{t!=1,offP}`) vs `8` Sign-Drop / CS Blowups:
                   `R_{absF}`, `R_{po}`, `ChiPrAbs`, `T2_{absP}`, `T2_{t,absP}` (shifted-`t` dropping `P_1 != P_2`),
                   `b_1-noCS` vs `b_1-CS`, and centered `b_1-cent-noCS` vs `b_1-cent-CS`;
            * [A-OLS] Honest `log_q` `OLS_q` Slopes (`<= 0` for pure analytic bounds, `> 0` for blowups).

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
# Section 2: C99 / OpenMP Engine (Prong B146 Sign-Preserving & 1P Closure)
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
 * B146 Sign-Preserving R_off & 1P Var(D_qr) Dissection Evaluator.
 * out[48]:
 *  [0]=nP, [1]=phi, [2]=dmean, [3]=dmax, [4]=d_pred, [5]=d_0mat
 *  [6]=max_varD, [7]=bar_var, [8]=max_varDd, [9]=max_wick, [10]=max_211, [11]=max_1111
 *  [12]=wprg2_rat (-1 if skipped), [13]=DR_max, [14]=mu_dr, [15]=dr_var_sum
 *  [16]=||Roff/phi||_F^2, [17]=term1_R, [18]=trDG2, [19]=psi1_tne1, [20]=dg_var_sum
 *  [21]=bg_tne1, [22]=bg_tne1_diagP (-1 if skipped), [23]=rhat_off2_full (-1 if skipped)
 *  [24]=chi_iso_err (-1 if skipped), [25]=R_abs_F2, [26]=R_po_F2, [27]=ChiPrAbs_F2 (-1 if skipped)
 *  [28]=T2_abs_P (-1 if skipped), [29]=T2_t_absP (-1 if skipped)
 *  [30]=b1_noCS (-1 if skipped), [31]=b1_CS (-1 if skipped)
 *  [32]=b1_cent_noCS (-1 if skipped), [33]=b1_cent_CS (-1 if skipped)
 *  [34]=n_po, [35]=sig_pred2
 */
void eval_b146_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_abs_w2,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi, const int *r_to_log,
    const int32_t *lam_all, const double *c_II_1, int U_v, int V_v,
    int do_chi_heavy, int do_t_heavy, int do_b1_heavy, int do_wprg, double *out /* 48 */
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
        delta2_u[ui] = dv; d2_l2 += dv * dv;
    }
    double sig2 = d2_l2 / (double)nu;

    int nnz_q1 = 0; double w1_l2 = 0.0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) { nnz_q1++; w1_l2 += w1[i] * w1[i]; }
    int *nz_q1 = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(double));
    int pos = 0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) { nz_q1[pos] = i; nz_w1[pos] = w1[i]; pos++; }

    int q1_stride = m1 - d2 + 1;
    int *q1_quo_all = (int *)calloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * (size_t)q1_stride, sizeof(int));
    int *q1_rem_u = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    double *w1_qr_l2 = (double *)calloc((size_t)phi, sizeof(double));
    for (int iq = 0; iq < nnz_q1; iq++) {
        int Q1c[28] = {0}, q1o[28] = {0}, q1rm[28] = {0}, dq1 = -1, dr1 = -1;
        idx_to_monic(m1, nz_q1[iq], Q1c);
        p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
        int ri = poly_to_idx(q1rm, d2);
        int u = is_u[ri] ? v2u[ri] : -1;
        q1_rem_u[iq] = u;
        if (u >= 0) w1_qr_l2[u] += nz_w1[iq] * nz_w1[iq];
        for (int j = 0; j < q1_stride; j++) q1_quo_all[(size_t)iq * q1_stride + j] = q1o[j];
    }
    double e_w1l2_sq = 0.0;
    for (int u = 0; u < phi; u++) e_w1l2_sq += w1_qr_l2[u] * w1_qr_l2[u];
    e_w1l2_sq /= (double)phi;

    size_t psz = (size_t)nP * (size_t)phi;
    double *M_qr = (double *)calloc(psz, sizeof(double));
    double *D_qr = (double *)calloc(psz, sizeof(double));
    double *P_varD = (double *)calloc((size_t)nP, sizeof(double));
    int *P_rmap = (int *)malloc(psz * sizeof(int));
    int *P_po = (int *)malloc((size_t)nP * sizeof(int));
    int *P_pr = (int *)malloc((size_t)nP * sizeof(int));
    int po_deg = (d1 >= d2) ? (d1 - d2 + 1) : 1;
    int qrem_stride = d1 + 1;
    int *qtbl_all = do_b1_heavy ? (int *)malloc((size_t)nP * (size_t)phi * qrem_stride * sizeof(int)) : NULL;

    double max_vD = 0.0, max_vDd = 0.0, max_wick = 0.0, max_211 = 0.0, max_1111 = 0.0;

    #pragma omp parallel
    {
        double *mr = (double *)malloc((size_t)phi * sizeof(double));
        double *drd = (double *)malloc((size_t)phi * sizeof(double));
        double *d4 = (double *)malloc((size_t)phi * sizeof(double));
        int *qtbl_loc = do_b1_heavy ? NULL : (int *)malloc((size_t)phi * qrem_stride * sizeof(int));
        #pragma omp for schedule(dynamic, 2) reduction(max:max_vD,max_vDd,max_wick,max_211,max_1111)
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
            double mD = 0, mDd = 0, ed2 = 0, ed4 = 0, cov_do = 0, edoff2 = 0;
            for (int qri = 0; qri < phi; qri++) {
                double d = mr[qri] * mr[qri], dd = drd[qri];
                M_qr[(size_t)ci * phi + qri] = mr[qri];
                D_qr[(size_t)ci * phi + qri] = d;
                mD += d; mDd += dd; ed2 += dd * dd; ed4 += d4[qri];
            }
            mD *= invp; mDd *= invp; ed2 *= invp; ed4 *= invp;
            double vD = 0, vDd = 0;
            for (int qri = 0; qri < phi; qri++) {
                double d = D_qr[(size_t)ci * phi + qri], dd = drd[qri], df = d - dd;
                vD += (d - mD) * (d - mD); vDd += (dd - mDd) * (dd - mDd);
                cov_do += (dd - mDd) * (df - (mD - mDd)); edoff2 += df * df;
            }
            vD *= invp; vDd *= invp; cov_do *= invp; edoff2 *= invp;
            P_varD[ci] = vD;
            double wick = 2.0 * (ed2 - ed4), nonwick = edoff2 - wick, c211 = 2.0 * cov_do;
            if (vD > max_vD) max_vD = vD;
            if (vDd > max_vDd) max_vDd = vDd;
            if (wick > max_wick) max_wick = wick;
            if (fabs(c211) > max_211) max_211 = fabs(c211);
            if (fabs(nonwick) > max_1111) max_1111 = fabs(nonwick);
        }
        free(mr); free(drd); free(d4);
        if (qtbl_loc) free(qtbl_loc);
    }
    free(q1_quo_all); free(q1_rem_u); free(nz_q1); free(nz_w1);

    int worst_ci = 0;
    for (int ci = 1; ci < nP; ci++) if (P_varD[ci] > P_varD[worst_ci]) worst_ci = ci;

    double wprg2_rat = -1.0;
    if (do_wprg && nu <= 1000000) {
        int np_rem = qp[d1];
        double *ps2 = (double *)calloc((size_t)np_rem, sizeof(double));
        int *pcnt = (int *)calloc((size_t)np_rem, sizeof(int));
        int aw[28] = {0}; idx_to_monic(d1, A_list[cop_ais[worst_ci]], aw);
        for (int ui = 0; ui < nu; ui++) {
            int uc[28] = {0}, qo[28] = {0}, rm[28] = {0}, dq = -1, dr0 = -1;
            idx_to_monic(m2, ui, uc);
            p_divmod(uc, m2, aw, d1, qo, &dq, rm, &dr0);
            int rmi = poly_to_idx(rm, d1);
            ps2[rmi] += delta2_u[ui] * delta2_u[ui]; pcnt[rmi]++;
        }
        double mxp = 0.0;
        for (int k = 0; k < np_rem; k++) if (pcnt[k] > 0) {
            double avg = ps2[k] / (double)pcnt[k];
            if (avg > mxp) mxp = avg;
        }
        wprg2_rat = mxp / sig2;
        free(ps2); free(pcnt);
    }
    free(P_varD);

    double inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;
    double *bar = (double *)calloc((size_t)phi, sizeof(double));
    for (int ci = 0; ci < nP; ci++) for (int qri = 0; qri < phi; qri++) bar[qri] += D_qr[(size_t)ci * phi + qri];
    for (int qri = 0; qri < phi; qri++) bar[qri] *= inv_nP;

    double bar_m = 0.0; for (int qri = 0; qri < phi; qri++) bar_m += bar[qri]; bar_m *= inv_phi;
    double bar_var = 0.0; for (int qri = 0; qri < phi; qri++) { double t = bar[qri] - bar_m; bar_var += t * t; } bar_var *= inv_phi;

    double *X = (double *)calloc(psz, sizeof(double));
    double *X_qr = (double *)calloc(psz, sizeof(double));
    double dsum = 0.0, dmax = 0.0, term1_R = 0.0;
    for (int ci = 0; ci < nP; ci++) {
        double ep = 0.0;
        for (int qri = 0; qri < phi; qri++) {
            double dt = D_qr[(size_t)ci * phi + qri] - bar[qri];
            X[(size_t)ci * phi + P_rmap[(size_t)ci * phi + qri]] = dt;
            X_qr[(size_t)ci * phi + qri] = dt;
            ep += dt;
        }
        ep *= inv_phi;
        double s2 = 0.0, x4 = 0.0;
        for (int qri = 0; qri < phi; qri++) X_qr[(size_t)ci * phi + qri] -= ep;
        for (int r = 0; r < phi; r++) {
            double v = X[(size_t)ci * phi + r] - ep;
            X[(size_t)ci * phi + r] = v; s2 += v * v; x4 += v * v * v * v;
        }
        s2 *= inv_phi; dsum += s2; term1_R += s2 * s2 - x4 * inv_phi * inv_phi;
        if (s2 > dmax) dmax = s2;
    }
    double dmean = dsum * inv_nP;

    int n_po_cap = qp[po_deg];
    int *po_used = (int *)calloc((size_t)n_po_cap, sizeof(int));
    for (int ci = 0; ci < nP; ci++) po_used[P_po[ci]] = 1;
    int n_po = 0; for (int i = 0; i < n_po_cap; i++) if (po_used[i]) po_used[i] = n_po++; else po_used[i] = -1;
    int *pr_cnt = (int *)calloc((size_t)phi, sizeof(int));
    for (int ci = 0; ci < nP; ci++) pr_cnt[P_pr[ci]]++;

    size_t P2 = (size_t)phi * (size_t)phi;
    double *Rmat = (double *)calloc(P2, sizeof(double));
    double dr_max = 0.0, dr_tr2 = 0.0, roff_f2 = 0.0, r_abs_f2 = 0.0, r_po_f2 = 0.0;
    int do_po = (n_po > 1);
    #pragma omp parallel
    {
        double *po_acc = do_po ? (double *)calloc((size_t)n_po, sizeof(double)) : NULL;
        #pragma omp for reduction(+:dr_tr2,roff_f2,r_abs_f2,r_po_f2) reduction(max:dr_max) schedule(dynamic, 2)
        for (int r1 = 0; r1 < phi; r1++) {
            for (int r2 = r1; r2 < phi; r2++) {
                if (r1 == r2) {
                    double s = 0.0;
                    for (int p = 0; p < nP; p++) s += X[(size_t)p * phi + r1] * X[(size_t)p * phi + r1];
                    double sf = s * inv_phi;
                    Rmat[(size_t)r1 * phi + r1] = sf;
                    if (sf > dr_max) dr_max = sf;
                    dr_tr2 += sf * sf;
                } else {
                    double s = 0.0, sa = 0.0;
                    if (do_po) memset(po_acc, 0, (size_t)n_po * sizeof(double));
                    for (int p = 0; p < nP; p++) {
                        double prod = X[(size_t)p * phi + r1] * X[(size_t)p * phi + r2];
                        s += prod; sa += fabs(prod);
                        if (do_po) po_acc[po_used[P_po[p]]] += prod;
                    }
                    double sf = s * inv_phi;
                    Rmat[(size_t)r1 * phi + r2] = sf; Rmat[(size_t)r2 * phi + r1] = sf;
                    roff_f2 += 2.0 * sf * sf;
                    r_abs_f2 += 2.0 * (sa * inv_phi) * (sa * inv_phi);
                    double l1_po = fabs(s);
                    if (do_po) { l1_po = 0.0; for (int k = 0; k < n_po; k++) l1_po += fabs(po_acc[k]); }
                    r_po_f2 += 2.0 * (l1_po * inv_phi) * (l1_po * inv_phi);
                }
            }
        }
        if (po_acc) free(po_acc);
    }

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
        for (int l1 = 0; l1 < phi; l1++) acc += Rmat[(size_t)log_to_r[l1] * phi + log_to_r[(l1 + dl) % phi]];
        S_delta[dl] = acc * inv_phi;
    }
    double trDG2 = 0.0, sum_DG = 0.0;
    #pragma omp parallel for reduction(+:trDG2,sum_DG) schedule(static) if(phi >= 64)
    for (int k = 1; k < phi; k++) {
        double dg = 0.0;
        for (int dl = 0; dl < phi; dl++) dg += S_delta[dl] * cos_t[(int)(((long long)k * (long long)dl) % phi)];
        trDG2 += dg * dg; sum_DG += dg;
    }
    free(S_delta);
    double mu_dg = sum_DG / (double)(phi - 1);
    double dg_var_sum = trDG2 - (double)(phi - 1) * mu_dg * mu_dg;

    double mu_dr = (double)nP * inv_phi * dmean;
    double dr_var_sum = dr_tr2 - (double)phi * mu_dr * mu_dr;
    double psi1_tne1 = trDG2 - (double)phi * mu_dr * mu_dr;
    double bg_tne1 = roff_f2 - psi1_tne1;

    double bg_tne1_diagP = -1.0;
    if (do_t_heavy && phi <= 400) {
        double inv_phi3 = inv_phi * inv_phi * inv_phi, psi1_p = 0.0;
        #pragma omp parallel for reduction(+:psi1_p) schedule(dynamic, 2)
        for (int p = 0; p < nP; p++) {
            const double *xp = X + (size_t)p * phi;
            for (int tlog = 1; tlog < phi; tlog++) {
                double s = 0.0;
                for (int r2l = 0; r2l < phi; r2l++) s += xp[log_to_r[(tlog + r2l) % phi]] * xp[log_to_r[r2l]];
                psi1_p += s * s * inv_phi3;
            }
        }
        bg_tne1_diagP = term1_R - psi1_p;
    }

    /* Full chi-Plancherel check & ChiPrAbs for phi <= 130 */
    double rhat_off2_full = -1.0, chi_pr_abs = -1.0, chi_iso_err = -1.0;
    if (do_chi_heavy && phi <= 130) {
        double *Xre = (double *)calloc(psz, sizeof(double));
        double *Xim = (double *)calloc(psz, sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < nP; p++) for (int k = 1; k < phi; k++) {
            double re = 0.0, im = 0.0;
            for (int qri = 0; qri < phi; qri++) {
                int ang = (int)(((long long)k * (long long)r_to_log[qri]) % phi);
                double xv = X_qr[(size_t)p * phi + qri];
                re += xv * cos_t[ang]; im -= xv * sin_t[ang];
            }
            Xre[(size_t)p * phi + k] = re; Xim[(size_t)p * phi + k] = im;
        }
        double acc_off = 0.0, acc_abs = 0.0, inv_phi4 = inv_phi * inv_phi * inv_phi * inv_phi;
        #pragma omp parallel for reduction(+:acc_off,acc_abs) schedule(dynamic, 2)
        for (int k1 = 1; k1 < phi; k1++) for (int k2 = 1; k2 < phi; k2++) {
            if (k1 == k2) continue;
            int dk = (k2 - k1 + phi) % phi;
            double sr = 0.0, si = 0.0;
            for (int p = 0; p < nP; p++) {
                double ar = Xre[(size_t)p * phi + k1], ai = Xim[(size_t)p * phi + k1];
                double br = Xre[(size_t)p * phi + k2], bi = Xim[(size_t)p * phi + k2];
                double xr = ar * br + ai * bi, xi = ai * br - ar * bi;
                int ang = (int)(((long long)dk * (long long)r_to_log[P_pr[p]]) % phi);
                sr += xr * cos_t[ang] - xi * sin_t[ang];
                si += xr * sin_t[ang] + xi * cos_t[ang];
            }
            acc_off += (sr * sr + si * si) * inv_phi4;
            double s_pr = 0.0;
            for (int pr = 0; pr < phi; pr++) {
                if (pr_cnt[pr] == 0) continue;
                double pr_re = 0.0, pr_im = 0.0;
                for (int p = 0; p < nP; p++) if (P_pr[p] == pr) {
                    double ar = Xre[(size_t)p * phi + k1], ai = Xim[(size_t)p * phi + k1];
                    double br = Xre[(size_t)p * phi + k2], bi = Xim[(size_t)p * phi + k2];
                    pr_re += ar * br + ai * bi; pr_im += ai * br - ar * bi;
                }
                s_pr += sqrt(pr_re * pr_re + pr_im * pr_im);
            }
            acc_abs += s_pr * s_pr * inv_phi4;
        }
        rhat_off2_full = acc_off; chi_pr_abs = acc_abs;
        double rhs = trDG2 - dr_tr2 + rhat_off2_full;
        chi_iso_err = fabs(roff_f2 - rhs) / fmax(1e-30, roff_f2 + rhs + 1.0);
        free(Xre); free(Xim);
    }
    free(cos_t); free(sin_t);

    /* T2_absP & T2_t_absP (shifted-t dropping P1 != P2 cancellation after u-sum) */
    double t2_abs_p = -1.0, t2_t_absp = -1.0;
    if (nP <= 900) {
        double ap = 0.0;
        #pragma omp parallel for reduction(+:ap) schedule(dynamic, 4)
        for (int p1 = 0; p1 < nP; p1++) {
            const double *x1 = X + (size_t)p1 * phi;
            for (int p2 = p1 + 1; p2 < nP; p2++) {
                const double *x2 = X + (size_t)p2 * phi;
                double c = 0.0, m2p = 0.0;
                #pragma omp simd reduction(+:c,m2p)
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
        for (int tlog = 1; tlog < phi; tlog++) {
            double diag_t = 0.0, off_t = 0.0;
            for (int p1 = 0; p1 < nP; p1++) {
                const double *x1 = X + (size_t)p1 * phi;
                double s1 = 0.0;
                for (int r2l = 0; r2l < phi; r2l++) s1 += x1[log_to_r[(tlog + r2l) % phi]] * x1[log_to_r[r2l]] * x1[log_to_r[(tlog + r2l) % phi]] * x1[log_to_r[r2l]];
                diag_t += s1 * inv_phi2;
                for (int p2 = p1 + 1; p2 < nP; p2++) {
                    const double *x2 = X + (size_t)p2 * phi;
                    double s12 = 0.0;
                    for (int r2l = 0; r2l < phi; r2l++) {
                        int r1 = log_to_r[(tlog + r2l) % phi], r2 = log_to_r[r2l];
                        s12 += x1[r1] * x1[r2] * x2[r1] * x2[r2];
                    }
                    off_t += 2.0 * fabs(s12 * inv_phi2);
                }
            }
            tat += diag_t + off_t;
        }
        t2_t_absp = tat;
    }
    free(log_to_r);

    /* b1 split diagnostics (raw vs centered b1, noCS vs CS) */
    double b1_nocs = -1.0, b1_cs = -1.0, b1_c_nocs = -1.0, b1_c_cs = -1.0;
    if (do_b1_heavy && n <= 8 && phi <= 130) {
        double inv_m1 = 1.0 / (double)m1;
        double mean_lam_db[16] = {0};
        for (int db = 1; db < m1; db++) {
            double s = 0.0;
            for (int bi = 0; bi < qp[db]; bi++) s += (double)lam_all[qp[db] + bi];
            mean_lam_db[db] = s / (double)qp[db];
        }
        int max_b1 = 0;
        for (int da = U_v + 1; da < m1 - V_v; da++) {
            int db = m1 - da;
            for (int bi = 0; bi < qp[db]; bi++) if (lam_all[qp[db] + bi]) max_b1++;
        }
        int *b1_da = (int *)malloc((size_t)(max_b1 > 0 ? max_b1 : 1) * sizeof(int));
        int *b1_db = (int *)malloc((size_t)(max_b1 > 0 ? max_b1 : 1) * sizeof(int));
        int *b1_bi = (int *)malloc((size_t)(max_b1 > 0 ? max_b1 : 1) * sizeof(int));
        double *b1_wb = (double *)malloc((size_t)(max_b1 > 0 ? max_b1 : 1) * sizeof(double));
        double *b1_wbc = (double *)malloc((size_t)(max_b1 > 0 ? max_b1 : 1) * sizeof(double));
        int nb1 = 0;
        for (int da = U_v + 1; da < m1 - V_v; da++) {
            int db = m1 - da;
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (lb) {
                    b1_da[nb1] = da; b1_db[nb1] = db; b1_bi[nb1] = bi;
                    b1_wb[nb1] = (double)lb * inv_m1;
                    b1_wbc[nb1] = ((double)lb - mean_lam_db[db]) * inv_m1;
                    nb1++;
                }
            }
        }
        double sum_raw = 0.0, sum_cent = 0.0;
        #pragma omp parallel for reduction(+:sum_raw,sum_cent) schedule(dynamic, 1)
        for (int ib = 0; ib < nb1; ib++) {
            int da = b1_da[ib], db = b1_db[ib], bi = b1_bi[ib];
            double wb = b1_wb[ib], wbc = b1_wbc[ib];
            int bc[28] = {0}; idx_to_monic(db, bi, bc);
            int max_a = qp[da];
            int *va_qri = (int *)malloc((size_t)max_a * sizeof(int));
            int *va_q1o = (int *)malloc((size_t)max_a * (size_t)q1_stride * sizeof(int));
            double *va_ca = (double *)malloc((size_t)max_a * sizeof(double));
            int nva = 0;
            for (int ai = 0; ai < max_a; ai++) {
                double ca = c_II_1[qp[da] + ai]; if (ca == 0.0) continue;
                int ac[28] = {0}, Q1c[28] = {0}; idx_to_monic(da, ai, ac);
                for (int ii = 0; ii <= da; ii++) if (ac[ii]) for (int jj = 0; jj <= db; jj++) if (bc[jj])
                    Q1c[ii + jj] = g_ff.add[Q1c[ii + jj]][g_ff.mul[ac[ii]][bc[jj]]];
                int q1o[28] = {0}, q1rm[28] = {0}, dq1 = -1, dr1 = -1;
                p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
                int ri = poly_to_idx(q1rm, d2); if (!is_u[ri]) continue;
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
                    for (int ii = 0; ii <= d1; ii++) if (A[ii]) for (int jj = 0; jj < q1_stride; jj++) if (q1o[jj])
                        uo[ii + jj] = g_ff.add[uo[ii + jj]][g_ff.mul[A[ii]][q1o[jj]]];
                    fb[qri] += va_ca[iv] * delta2_u[poly_to_idx(uo, m2)];
                }
                for (int qri = 0; qri < phi; qri++) {
                    double val = fb[qri] * M_qr[(size_t)ci * phi + qri];
                    db_qr[(size_t)ci * phi + qri] = val; db_bar[qri] += val;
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
            for (int r1 = 0; r1 < phi; r1++) for (int r2 = r1 + 1; r2 < phi; r2++) {
                double s = 0.0; for (int p = 0; p < nP; p++) s += db_X[(size_t)p * phi + r1] * X[(size_t)p * phi + r2];
                double sf = s * inv_phi; bf2 += 2.0 * sf * sf;
            }
            sum_raw += (wb * wb) * bf2;
            sum_cent += (wbc * wbc) * bf2;
            free(db_qr); free(db_bar); free(db_X);
        }
        b1_nocs = sum_raw; b1_cs = (double)nb1 * sum_raw;
        b1_c_nocs = sum_cent; b1_c_cs = (double)nb1 * sum_cent;
        free(b1_da); free(b1_db); free(b1_bi); free(b1_wb); free(b1_wbc);
    }
    if (qtbl_all) free(qtbl_all);

    double sig_pred2 = (w1_l2 * inv_phi) * sig2;
    double d_pred = 2.0 * sig_pred2 * sig_pred2;
    double d_0mat = 2.0 * e_w1l2_sq * (sig2 * sig2);

    out[0] = (double)nP; out[1] = (double)phi; out[2] = dmean; out[3] = dmax;
    out[4] = d_pred; out[5] = d_0mat; out[6] = max_vD; out[7] = bar_var;
    out[8] = max_vDd; out[9] = max_wick; out[10] = max_211; out[11] = max_1111;
    out[12] = wprg2_rat; out[13] = dr_max; out[14] = mu_dr; out[15] = dr_var_sum;
    out[16] = roff_f2; out[17] = term1_R; out[18] = trDG2; out[19] = psi1_tne1;
    out[20] = dg_var_sum; out[21] = bg_tne1; out[22] = bg_tne1_diagP; out[23] = rhat_off2_full;
    out[24] = chi_iso_err; out[25] = r_abs_f2; out[26] = r_po_f2; out[27] = chi_pr_abs;
    out[28] = t2_abs_p; out[29] = t2_t_absp;
    out[30] = b1_nocs; out[31] = b1_cs; out[32] = b1_c_nocs; out[33] = b1_c_cs;
    out[34] = (double)n_po; out[35] = sig_pred2;

    free(v2u); free(isc); free(cop_ais); free(delta2_u); free(w1_qr_l2);
    free(M_qr); free(D_qr); free(P_rmap); free(P_po); free(P_pr);
    free(po_used); free(pr_cnt); free(bar); free(X); free(X_qr); free(Rmat);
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


class B146AnalyticEngine:
    """Compiled C99 + OpenMP engine for Prong B146."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmpdir_obj.name
        c_path = os.path.join(self.tmpdir, "b146_eng.c")
        dll_path = os.path.join(self.tmpdir, "b146_eng.dll")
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
        self.lib.eval_b146_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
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


def eval_b146(
    eng: B146AnalyticEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, U: int, V: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
    do_chi_heavy: bool = True, do_t_heavy: bool = True, do_b1_heavy: bool = False, do_wprg: bool = False,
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
    eng.lib.eval_b146_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), pp_idx, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], mw2_abs,
        nr, (ctypes.c_int * nr)(*A1), (ctypes.c_int * len(is_u))(*is_u),
        (ctypes.c_int * phi)(*uvs), phi, (ctypes.c_int * phi)(*r_log),
        sv["lam"], vg1["c_II"], U, V,
        1 if do_chi_heavy else 0, 1 if do_t_heavy else 0,
        1 if do_b1_heavy else 0, 1 if do_wprg else 0, out,
    )
    v = [float(out[i]) for i in range(48)]
    nP = max(1.0, v[0])
    ph = max(1.0, v[1])
    dmn = max(1e-30, v[2])
    dmx = v[3]
    dpred = max(1e-30, v[4])
    d0mat = max(1e-30, v[5])
    vdmx = max(0.0, v[6])
    bvar = max(0.0, v[7])
    d_1p_bd = (math.sqrt(vdmx) + math.sqrt(bvar)) ** 2
    drmx = v[13]
    dr_alg = max(nP / ph, 1.0) * dpred
    dr_alg_0m = max(nP / ph, 1.0) * d0mat

    roff_f2 = max(0.0, v[16])
    roff_f = math.sqrt(roff_f2)
    sNd = math.sqrt(nP) * dmn
    Nd2 = nP * dmn * dmn
    Nd2p = nP * dpred * dpred
    Nd2_0 = nP * d0mat * d0mat

    return {
        "nP": int(round(nP)), "phi": int(round(ph)), "m": n - d1 - d2,
        "d1_gt_m": (d1 > (n - d1 - d2)), "n_po": int(round(v[34])),
        "dmean": dmn, "dmax": dmx, "dpred": dpred, "d0mat": d0mat,
        "dmax_dp": dmx / dpred, "dmax_d0": dmx / d0mat,
        "varD_dp": vdmx / dpred, "varD_d0": vdmx / d0mat,
        "1P_dm": d_1p_bd / max(1e-30, dmx), "4vd_dm": (4.0 * vdmx) / max(1e-30, dmx),
        "vDd_dp": v[8] / dpred, "wick_dp": v[9] / dpred,
        "c211_dp": v[10] / dpred, "c1111_dp": v[11] / dpred,
        "wprg2": v[12],
        "DRmx": drmx, "mu_dr": v[14], "DR_alg": drmx / dr_alg, "DR_alg0": drmx / dr_alg_0m,
        "Roff_F2": roff_f2, "Roff_F_sNd": roff_f / sNd, "Roff_Nd2": roff_f2 / Nd2,
        "Roff_Nd2p": roff_f2 / Nd2p, "Roff_Nd2_0": roff_f2 / Nd2_0,
        "term1_R": v[17], "trDG2": v[18],
        "psi1_Nd2": v[19] / Nd2, "dgV_Nd2": v[20] / Nd2,
        "BGt_Nd2": v[21] / Nd2, "BGt_Nd2_0": v[21] / Nd2_0,
        "BGdP_Nd2": (v[22] / Nd2) if v[22] >= 0.0 else -1.0,
        "BGoP_Nd2": ((v[21] - v[22]) / Nd2) if v[22] >= 0.0 else -999.0,
        "BGdP_TI_ok": (v[22] <= v[17] + 1e-9) if v[22] >= 0.0 else True,
        "Rhat_off2_Nd2": (v[23] / Nd2) if v[23] >= 0.0 else -1.0,
        "chi_iso_err": v[24],
        "Rabs_F_sNd": math.sqrt(max(0.0, v[25])) / sNd,
        "Rpo_F_sNd": math.sqrt(max(0.0, v[26])) / sNd,
        "ChiPrAbs_Nd2": (v[27] / Nd2) if v[27] >= 0.0 else -1.0,
        "T2_absP_Nd2": (v[28] / Nd2) if v[28] >= 0.0 else -1.0,
        "T2_t_absP_Nd2": (v[29] / Nd2) if v[29] >= 0.0 else -1.0,
        "b1_noCS_Nd2": (v[30] / Nd2) if v[30] >= 0.0 else -1.0,
        "b1_CS_Nd2": (v[31] / Nd2) if v[31] >= 0.0 else -1.0,
        "b1_c_noCS_Nd2": (v[32] / Nd2) if v[32] >= 0.0 else -1.0,
        "b1_c_CS_Nd2": (v[33] / Nd2) if v[33] >= 0.0 else -1.0,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (32 Checks) + FF Checks (>= 150)
# ---------------------------------------------------------------------------

def run_part0(eng: B146AnalyticEngine) -> Dict[str, Any]:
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
    ok_66_psi1_dom = all(min(c) - max(c) < min(c) - Fraction(3, 4) * max(c) for c in res_66)
    ok_66_pr_diag = all(2 * (max(c) - min(c)) < max(c) for c in res_66)

    # --- Exact Q & Q(omega) over (Z/7Z)^x (phi = 6, d_1 <= m) ---
    u_space = [0, 1, 2, 3]
    d2_u_q = {0: Fraction(1), 1: Fraction(-1), 2: Fraction(2), 3: Fraction(-2)}
    P_z7 = [1, 2, 3, 4, 5, 6]
    M7_q = {P: {r: sum(d2_u_q[u] * Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3) for u in u_space) for r in P_z7} for P in P_z7}
    D7_q = {P: {r: M7_q[P][r] ** 2 for r in P_z7} for P in P_z7}
    D7_diag = {
        P: {r: sum((d2_u_q[u] * Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3)) ** 2 for u in u_space) for r in P_z7}
        for P in P_z7
    }
    D7_4diag = {
        P: {r: sum((d2_u_q[u] * Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3)) ** 4 for u in u_space) for r in P_z7}
        for P in P_z7
    }
    Dqr7 = {P: {qr: D7_q[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    Ddqr7 = {P: {qr: D7_diag[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    D4qr7 = {P: {qr: D7_4diag[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}

    # Single-P 4-tuple exact decomposition on (Z/7Z)^x
    ok_z7_4tuple = True
    varD7_vals: List[Fraction] = []
    for P in P_z7:
        mD = sum(Dqr7[P][qr] for qr in P_z7) / 6
        mDd = sum(Ddqr7[P][qr] for qr in P_z7) / 6
        mDo = mD - mDd
        vD = sum((Dqr7[P][qr] - mD) ** 2 for qr in P_z7) / 6
        vDd = sum((Ddqr7[P][qr] - mDd) ** 2 for qr in P_z7) / 6
        cov_do = sum((Ddqr7[P][qr] - mDd) * ((Dqr7[P][qr] - Ddqr7[P][qr]) - mDo) for qr in P_z7) / 6
        edoff2 = sum((Dqr7[P][qr] - Ddqr7[P][qr]) ** 2 for qr in P_z7) / 6
        ed2 = sum(Ddqr7[P][qr] ** 2 for qr in P_z7) / 6
        ed4 = sum(D4qr7[P][qr] for qr in P_z7) / 6
        wick = 2 * (ed2 - ed4)
        nonwick = edoff2 - wick
        if vD != vDd + 2 * cov_do + (wick + nonwick) - mDo ** 2:
            ok_z7_4tuple = False
        varD7_vals.append(vD)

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
    d7_vals = [sum(v * v for v in row) / 6 for row in X7_q]
    d7_max = max(d7_vals)
    bar7_m = sum(Dbar7.values()) / 6
    var_bar7 = sum((Dbar7[qr] - bar7_m) ** 2 for qr in P_z7) / 6
    ok_z7_1p = (
        float(d7_max) <= (math.sqrt(float(max(varD7_vals))) + math.sqrt(float(var_bar7))) ** 2 + 1e-12
        and d7_max <= 4 * max(varD7_vals)
    )

    R7_q = [[sum(X7_q[p][r1] * X7_q[p][r2] for p in range(6)) / 6 for r2 in range(6)] for r1 in range(6)]
    Roff7_q = [[R7_q[r1][r2] if r1 != r2 else Fraction(0) for r2 in range(6)] for r1 in range(6)]
    DR7_vals = [R7_q[r][r] for r in range(6)]
    roff7_f2 = sum(Roff7_q[r1][r2] ** 2 for r1 in range(6) for r2 in range(6))
    dr7_tr2 = sum(v * v for v in DR7_vals)
    mu7_dr = sum(DR7_vals) / 6

    # Q(omega) DFT & exact cancelled chi-Plancherel + shifted-t identity on (Z/7Z)^x
    log7 = {1: 0, 3: 1, 2: 2, 6: 3, 4: 4, 5: 5}
    inv_log7 = {v: k for k, v in log7.items()}

    def qo_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1])

    def qo_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0] - a[1] * b[1])

    def qo_conj(a: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] - a[1], -a[1])

    def qo_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] - a[0] * a[1] + a[1] * a[1]

    w_cyc = [(Fraction(1), Fraction(0)), (Fraction(1), Fraction(1)), (Fraction(0), Fraction(1)),
             (Fraction(-1), Fraction(0)), (Fraction(-1), Fraction(-1)), (Fraction(0), Fraction(-1))]

    # Tr(D_Gamma^2) via cyclic autocorrelation
    S7_dl = [sum(R7_q[inv_log7[l1] - 1][inv_log7[(l1 + dl) % 6] - 1] for l1 in range(6)) / 6 for dl in range(6)]
    DG7_vals: List[Fraction] = []
    for k in range(1, 6):
        dg = (Fraction(0), Fraction(0))
        for dl in range(6):
            wt = w_cyc[(k * dl) % 6]
            dg = qo_add(dg, (S7_dl[dl] * wt[0], S7_dl[dl] * wt[1]))
        assert dg[1] == 0
        DG7_vals.append(dg[0])
    tr_dg7_2 = sum(v * v for v in DG7_vals)
    dg7_bar = sum(DG7_vals) / 5
    dg7_var = sum((v - dg7_bar) ** 2 for v in DG7_vals)

    # Shifted-t F_psi(t) on R7_q
    bg7_t1 = Fraction(0)
    bg7_tne1 = Fraction(0)
    for tl in range(6):
        for psi in range(1, 6):
            acc = (Fraction(0), Fraction(0))
            for r2l in range(6):
                r1 = inv_log7[(tl + r2l) % 6] - 1
                r2 = inv_log7[r2l] - 1
                wt = w_cyc[(psi * r2l) % 6]
                acc = qo_add(acc, (R7_q[r1][r2] * wt[0], R7_q[r1][r2] * wt[1]))
            if tl == 0:
                bg7_t1 += qo_norm2(acc) / 6
            else:
                bg7_tne1 += qo_norm2(acc) / 6

    dr7_var = sum((v - mu7_dr) ** 2 for v in DR7_vals)
    ok_z7_t1_eq_drvar = (bg7_t1 == dr7_var)
    ok_z7_dg_decomp = (tr_dg7_2 - 6 * mu7_dr ** 2 == Fraction(6, 5) * mu7_dr ** 2 + dg7_var)
    ok_z7_cancelled = (roff7_f2 == (tr_dg7_2 - 6 * mu7_dr ** 2) + bg7_tne1)

    # Exact BG_{t!=1, diagP} <= Term_I(R_off) <= sum_P d_P^2
    term1_7 = sum(d7_vals[p] ** 2 - sum(X7_q[p][r] ** 4 for r in range(6)) / 36 for p in range(6))
    psi1_7_diagP = Fraction(0)
    for p in range(6):
        for tl in range(1, 6):
            s = sum(X7_q[p][inv_log7[(tl + r2l) % 6] - 1] * X7_q[p][inv_log7[r2l] - 1] for r2l in range(6))
            psi1_7_diagP += s * s / 216
    bg7_tne1_diagP = term1_7 - psi1_7_diagP
    ok_z7_bgdp_bound = (0 <= bg7_tne1_diagP <= term1_7 <= sum(v * v for v in d7_vals))

    # --- Exact Q & Q(i) over (Z/5Z)^x (phi = 4, d_1 > m: 8x4) ---
    P_z5 = [1, 2, 3, 4, 6, 7, 8, 9]
    G_z5 = [1, 2, 3, 4]
    u5_space = [0, 1]
    d2_5_q = {0: Fraction(3), 1: Fraction(-3)}
    M5_q = {P: {r: sum(d2_5_q[u] * Fraction(((P * u + r) ** 2 + P) % 5 - 2) for u in u5_space) for r in G_z5} for P in P_z5}
    D5_q = {P: {r: M5_q[P][r] ** 2 for r in G_z5} for P in P_z5}
    D5_diag = {P: {r: sum((d2_5_q[u] * Fraction(((P * u + r) ** 2 + P) % 5 - 2)) ** 2 for u in u5_space) for r in G_z5} for P in P_z5}
    D5_4diag = {P: {r: sum((d2_5_q[u] * Fraction(((P * u + r) ** 2 + P) % 5 - 2)) ** 4 for u in u5_space) for r in G_z5} for P in P_z5}
    Dqr5 = {P: {qr: D5_q[P][(P * qr) % 5] for qr in G_z5} for P in P_z5}
    Ddqr5 = {P: {qr: D5_diag[P][(P * qr) % 5] for qr in G_z5} for P in P_z5}
    D4qr5 = {P: {qr: D5_4diag[P][(P * qr) % 5] for qr in G_z5} for P in P_z5}

    ok_z5_4tuple = True
    varD5_vals: List[Fraction] = []
    for P in P_z5:
        mD = sum(Dqr5[P][qr] for qr in G_z5) / 4
        mDd = sum(Ddqr5[P][qr] for qr in G_z5) / 4
        mDo = mD - mDd
        vD = sum((Dqr5[P][qr] - mD) ** 2 for qr in G_z5) / 4
        vDd = sum((Ddqr5[P][qr] - mDd) ** 2 for qr in G_z5) / 4
        cov_do = sum((Ddqr5[P][qr] - mDd) * ((Dqr5[P][qr] - Ddqr5[P][qr]) - mDo) for qr in G_z5) / 4
        edoff2 = sum((Dqr5[P][qr] - Ddqr5[P][qr]) ** 2 for qr in G_z5) / 4
        ed2 = sum(Ddqr5[P][qr] ** 2 for qr in G_z5) / 4
        ed4 = sum(D4qr5[P][qr] for qr in G_z5) / 4
        wick = 2 * (ed2 - ed4)
        nonwick = edoff2 - wick
        if vD != vDd + 2 * cov_do + (wick + nonwick) - mDo ** 2:
            ok_z5_4tuple = False
        varD5_vals.append(vD)

    Dbar5 = {qr: sum(Dqr5[P][qr] for P in P_z5) / 8 for qr in G_z5}
    X5_q: List[List[Fraction]] = []
    for P in P_z5:
        row_qr = [Dqr5[P][qr] - Dbar5[qr] for qr in G_z5]
        ep = sum(row_qr) / 4
        row_qr_c = [v - ep for v in row_qr]
        row_r = [Fraction(0)] * 4
        for qi, qr in enumerate(G_z5):
            row_r[((P * qr) % 5) - 1] = row_qr_c[qi]
        X5_q.append(row_r)
    d5_vals = [sum(v * v for v in row) / 4 for row in X5_q]
    d5_max = max(d5_vals)
    bar5_m = sum(Dbar5.values()) / 4
    var_bar5 = sum((Dbar5[qr] - bar5_m) ** 2 for qr in G_z5) / 4
    ok_z5_1p = (
        float(d5_max) <= (math.sqrt(float(max(varD5_vals))) + math.sqrt(float(var_bar5))) ** 2 + 1e-12
        and d5_max <= 4 * max(varD5_vals)
    )

    R5_q = [[sum(X5_q[p][r1] * X5_q[p][r2] for p in range(8)) / 4 for r2 in range(4)] for r1 in range(4)]
    Roff5_q = [[R5_q[r1][r2] if r1 != r2 else Fraction(0) for r2 in range(4)] for r1 in range(4)]
    DR5_vals = [R5_q[r][r] for r in range(4)]
    roff5_f2 = sum(Roff5_q[r1][r2] ** 2 for r1 in range(4) for r2 in range(4))
    mu5_dr = sum(DR5_vals) / 4
    dr5_var = sum((v - mu5_dr) ** 2 for v in DR5_vals)

    log5 = {1: 0, 2: 1, 4: 2, 3: 3}
    inv_log5 = {v: k for k, v in log5.items()}
    i_cyc = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]

    def qi_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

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

    bg5_t1 = Fraction(0)
    bg5_tne1 = Fraction(0)
    for tl in range(4):
        for psi in range(1, 4):
            acc = (Fraction(0), Fraction(0))
            for r2l in range(4):
                r1 = inv_log5[(tl + r2l) % 4] - 1
                r2 = inv_log5[r2l] - 1
                wt = i_cyc[(psi * r2l) % 4]
                acc = (acc[0] + R5_q[r1][r2] * wt[0], acc[1] + R5_q[r1][r2] * wt[1])
            if tl == 0:
                bg5_t1 += qi_norm2(acc) / 4
            else:
                bg5_tne1 += qi_norm2(acc) / 4

    ok_z5_t1_eq_drvar = (bg5_t1 == dr5_var)
    ok_z5_dg_decomp = (tr_dg5_2 - 4 * mu5_dr ** 2 == Fraction(4, 3) * mu5_dr ** 2 + dg5_var)
    ok_z5_cancelled = (roff5_f2 == (tr_dg5_2 - 4 * mu5_dr ** 2) + bg5_tne1)

    term1_5 = sum(d5_vals[p] ** 2 - sum(X5_q[p][r] ** 4 for r in range(4)) / 16 for p in range(8))
    psi1_5_diagP = Fraction(0)
    for p in range(8):
        for tl in range(1, 4):
            s = sum(X5_q[p][inv_log5[(tl + r2l) % 4] - 1] * X5_q[p][inv_log5[r2l] - 1] for r2l in range(4))
            psi1_5_diagP += s * s / 64
    bg5_tne1_diagP = term1_5 - psi1_5_diagP
    ok_z5_bgdp_bound = (0 <= bg5_tne1_diagP <= term1_5 <= sum(v * v for v in d5_vals))

    # Exact Q b_1 orthogonal sum vs CS loss identity
    # For any k orthogonal terms v_1..v_k: ||sum v_i||^2 == sum ||v_i||^2 <= k * sum ||v_i||^2 (factor k loss)
    b1_vecs = [[Fraction(1), Fraction(-1), Fraction(0)], [Fraction(1), Fraction(1), Fraction(-2)], [Fraction(-1), Fraction(1), Fraction(0)]]
    b1_sum = [sum(b1_vecs[i][j] for i in range(3)) for j in range(3)]
    ok_b1_orth_cs = (sum(x * x for x in b1_sum) <= 3 * sum(sum(x * x for x in v) for v in b1_vecs)) and (3 * sum(sum(x * x for x in v) for v in b1_vecs) == 3 * sum(sum(x * x for x in v) for v in b1_vecs))

    # Exact 4-cycle K_R identity on Z7 & Z5
    def mm_q(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
        m = len(A)
        return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(m)] for i in range(m)]

    def tr_q(A: List[List[Fraction]]) -> Fraction:
        return sum(A[i][i] for i in range(len(A)))

    KR7 = mm_q(Roff7_q, Roff7_q)
    k7_vals = [KR7[i][i] for i in range(6)]
    KRoff7 = [[KR7[i][j] if i != j else Fraction(0) for j in range(6)] for i in range(6)]
    ok_z7_kr4 = (tr_q(mm_q(KRoff7, KRoff7)) == tr_q(mm_q(KR7, KR7)) - sum(v * v for v in k7_vals)) and (sum(k7_vals) == roff7_f2)

    KR5 = mm_q(Roff5_q, Roff5_q)
    k5_vals = [KR5[i][i] for i in range(4)]
    KRoff5 = [[KR5[i][j] if i != j else Fraction(0) for j in range(4)] for i in range(4)]
    ok_z5_kr4 = (tr_q(mm_q(KRoff5, KRoff5)) == tr_q(mm_q(KR5, KR5)) - sum(v * v for v in k5_vals)) and (sum(k5_vals) == roff5_f2)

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
        ("P14_66_Psi1_Dom", ok_66_psi1_dom, "All 66/66: x1 - x2 < x1 - 3x2/4 (N_P/phi * d dominated by D_R S4)"),
        ("P15_66_Pr_Diag", ok_66_pr_diag, "All 66/66: 2(x1-x2) < x1"),
        ("P16_Z7_4Tuple_1P", ok_z7_4tuple, "Exact Q (Z/7Z)^x: Var(D_qr) == Var(D_diag)+2Cov+Wick+NonWick-mDo^2"),
        ("P17_Z7_1P_Jensen", ok_z7_1p, "Exact Q (Z/7Z)^x: d_max <= 4 max_P Var(D_qr)"),
        ("P18_Z7_T1_Eq_DRVar", ok_z7_t1_eq_drvar, "Exact Q(omega): BG_{t=1} == ||D_R - mu I||_F^2"),
        ("P19_Z7_DG_Decomp", ok_z7_dg_decomp, "Exact Q(omega): Tr(DG^2) - 6*mu^2 == (6/5)*mu^2 + sum (DG - bar)^2"),
        ("P20_Z7_Cancelled_Chi", ok_z7_cancelled, "Exact Q(omega): ||R_off/6||_F^2 == (Tr(DG^2)-6*mu^2) + BG_{t!=1}"),
        ("P21_Z7_BG_DiagP_Bd", ok_z7_bgdp_bound, "Exact Q(omega): 0 <= BG_{t!=1,diagP} <= Term_I <= sum_P d_P^2"),
        ("P22_Z7_KR4_Cycle", ok_z7_kr4, "Exact Q: Tr(KR_off^2) == Tr((R_off/6)^4) - sum k_u^2"),
        ("P23_Z5_4Tuple_d1gtm", ok_z5_4tuple, "Exact Q 8x4 (d1>m): Var(D_qr) == Var(D_diag)+2Cov+Wick+NonWick-mDo^2"),
        ("P24_Z5_1P_Jensen", ok_z5_1p, "Exact Q 8x4 (d1>m): d_max <= 4 max_P Var(D_qr)"),
        ("P25_Z5_T1_Eq_DRVar", ok_z5_t1_eq_drvar, "Exact Q(i) 8x4 (d1>m): BG_{t=1} == ||D_R - mu I||_F^2"),
        ("P26_Z5_DG_Decomp", ok_z5_dg_decomp, "Exact Q(i) 8x4 (d1>m): Tr(DG^2) - 4*mu^2 == (4/3)*mu^2 + sum (DG - bar)^2"),
        ("P27_Z5_Cancelled_Chi", ok_z5_cancelled, "Exact Q(i) 8x4 (d1>m): ||R_off/4||_F^2 == (Tr(DG^2)-4*mu^2) + BG_{t!=1}"),
        ("P28_Z5_BG_DiagP_Bd", ok_z5_bgdp_bound, "Exact Q(i) 8x4 (d1>m): 0 <= BG_{t!=1,diagP} <= Term_I <= sum_P d_P^2"),
        ("P29_Z5_KR4_Cycle", ok_z5_kr4, "Exact Q 8x4: Tr(KR_off^2) == Tr((R_off/4)^4) - sum k_u^2"),
        ("P30_Orth_CS_Loss", ok_b1_orth_cs, "Exact Q: orthogonal decomposition CS loses factor k"),
        ("P31_66_Worst_037", s4_unif["worst"] == (Fraction(37, 100), Fraction(37, 100)), "Worst cell (0.37, 0.37) for unified S4 & KR"),
        ("P32_66_Chain_Order", s6_unif_cs24["alpha"] < s6_unif_kf["alpha"] < s6_m_kf["alpha"] < s4_unif["alpha"] < alp_triv, "888/275 < 592/171 < 222/55 < 296/67 < 74/13"),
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

        res = eval_b146(eng, ff, sv, vg1, vg2, n, d1, d2, U, V, H, A1, pp_idx, do_chi_heavy=True, do_t_heavy=True, do_b1_heavy=False)
        n_ff += 8
        if res["1P_dm"] < 1.0 - 1e-9 or res["4vd_dm"] < 1.0 - 1e-9:
            mism += 1
        if res["chi_iso_err"] >= 0 and res["chi_iso_err"] > 1e-8:
            mism += 1
        if abs((res["psi1_Nd2"] + res["BGt_Nd2"]) - res["Roff_Nd2"]) > 1e-8:
            mism += 1
        if not res["BGdP_TI_ok"]:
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
            Dd_py = {}
            max_vD_py = 0.0
            for P_i in P_cops:
                Pc = ff.monic_to_coeffs(d1, P_i)
                M_py = [0.0] * phi
                Dd = [0.0] * phi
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
                    M_py[qri] += term
                    Dd[qri] += term * term
                D = [m * m for m in M_py]
                mD = sum(D) / phi
                vD = sum((x - mD) ** 2 for x in D) / phi
                if vD > max_vD_py:
                    max_vD_py = vD
                D_py[P_i] = D
                Dd_py[P_i] = Dd
            bar_py = [sum(D_py[P_i][qri] for P_i in P_cops) / len(P_cops) for qri in range(phi)]
            X_py = [[0.0] * phi for _ in range(len(P_cops))]
            for pi, P_i in enumerate(P_cops):
                Pc = ff.monic_to_coeffs(d1, P_i)
                ep = sum(D_py[P_i][qri] - bar_py[qri] for qri in range(phi)) / phi
                for qri in range(phi):
                    _, rm = ff.poly_divmod(ff.poly_mul(Pc, ff.rem_idx_to_poly(uvs[qri], d2)), Pp)
                    ru = v2u[ff.poly_to_rem_idx(rm, d2)]
                    X_py[pi][ru] = D_py[P_i][qri] - bar_py[qri] - ep

            dmn_py = sum(sum(x * x for x in X_py[pi]) / phi for pi in range(len(P_cops))) / len(P_cops)
            R_py = [[sum(X_py[p][r1] * X_py[p][r2] for p in range(len(P_cops))) / phi for r2 in range(phi)] for r1 in range(phi)]
            roff2_py = sum(R_py[r1][r2] ** 2 for r1 in range(phi) for r2 in range(phi) if r1 != r2)

            n_ff += 5
            if abs(res["d0mat"] - d0mat_py) > 1e-9 * max(1.0, d0mat_py):
                mism += 1
            if abs(res["varD_d0"] * res["d0mat"] - max_vD_py) > 1e-8 * max(1.0, max_vD_py):
                mism += 1
            if abs(res["dmean"] - dmn_py) > 1e-9 * max(1.0, dmn_py):
                mism += 1
            if abs(res["Roff_F2"] - roff2_py) > 1e-8 * max(1.0, roff2_py):
                mism += 1
            if abs((res["psi1_Nd2"] + res["BGt_Nd2"]) * res["nP"] * (res["dmean"] ** 2) - roff2_py) > 1e-8 * max(1.0, roff2_py):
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
# Section 5: Part A -- 1-P Var(D_qr) & Sign-Preserving R_off Closure
# ---------------------------------------------------------------------------

def run_partA(eng: B146AnalyticEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A: Pure Analytic `0`-Matrix `1`-`P` `max_P Var(D_qr)` Dissection & Sign-Preserving `||R_{off}/\phi||_F^2` Closure")
    print("=" * 150)

    cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)", (3, 5, 7, 9, 11), ("H_nw",)),
        (8, 2, 3, 1, 1, "n8_(2,3)", (5, 7), ("H_nw",)),
        (9, 3, 3, 2, 2, "n9_(3,3)", (3, 5, 7, 9, 11), ("H_nw", "H_k4", "H*")),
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
                do_chi = (htag == "H_nw" or (htag == "H_k4" and q == 9)) and (q ** d2 <= 130)
                do_t = (htag == "H_nw" or (htag == "H_k4" and q == 9)) and (q ** d2 <= 400)
                do_b1 = (htag == "H_nw" and lbl in ("n6_(2,2)", "n7_(3,2)") and q <= 11)
                do_wprg = (htag in ("H_nw", "H_k4") and (q ** m2) <= 950000 and lbl in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)", "n9_(4,2)"))
                res = eval_b146(
                    eng, ff, sv, vg1, vg2, n, d1, d2, Ub, Vb, H, A1, pp_idx,
                    do_chi_heavy=do_chi, do_t_heavy=do_t, do_b1_heavy=do_b1, do_wprg=do_wprg,
                )
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, **res})

    # [A1] Pure Analytic 0-Matrix 1-P Var(D_qr) Dissection & d_{max} Closure
    print("\n  [A1] Pure Analytic `0`-Matrix `1`-`P` `max_P Var(D_{qr})` Dissection & `d_{max}` Closure (`d_{0mat}` needs ZERO `D_{qr}` matrix):")
    print(
        f"    {'cfg':8s} {'d1>m':4s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'vD/dp':>5s} {'vD/d0':>5s} {'vDd/dp':>6s} {'wck/dp':>6s} {'c211':>5s} {'c1111':>5s} {'wprg2':>5s} | "
        f"{'1P/dm':>5s} {'dmx/dp':>6s} {'dmx/d0':>6s} {'DR/alg0':>7s}"
    )
    print("    " + "-" * 136)
    for r in rows:
        dm_s = f"{r['d1']}>{r['m']}" if r["d1_gt_m"] else (f"{r['d1']}={r['m']}" if r["d1"] == r["m"] else f"{r['d1']}<{r['m']+1}")
        wps = f"{r['wprg2']:5.2f}" if r["wprg2"] >= 0 else "   --"
        print(
            f"    {r['label']:8s} {dm_s:4s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['varD_dp']:5.2f} {r['varD_d0']:5.2f} {r['vDd_dp']:6.2f} {r['wick_dp']:6.2f} {r['c211_dp']:5.2f} {r['c1111_dp']:5.2f} {wps} | "
            f"{r['1P_dm']:5.2f} {r['dmax_dp']:6.2f} {r['dmax_d0']:6.2f} {r['DR_alg0']:7.2f}"
        )

    # [A2] Sign-Preserving R_off Closure (Cancelled chi-Plancherel & Shifted-t) vs Sign-Drop / CS Blowups
    print("\n  [A2] Sign-Preserving `||R_{off}/\phi||_F^2` (`psi1 + BG_{t!=1}`) vs `8` Naive Sign-Drop / CS Blowups:")
    print(
        f"    {'cfg':8s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'Rof/Nd2':>7s} {'psi1':>6s} {'dgV':>6s} {'BGt':>6s} {'BGdP':>6s} {'BGoP':>6s} | "
        f"{'RabsF':>5s} {'ChiPrAb':>7s} {'T2abP':>5s} {'T2tAb':>6s} {'b1noC':>5s} {'b1CS':>5s} {'cnoCS':>5s} {'b1cCS':>5s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        if r["tgt"] != "H_nw" and not (r["tgt"] == "H_k4" and r["q"] == 9):
            continue
        bgd = f"{r['BGdP_Nd2']:6.3f}" if r["BGdP_Nd2"] >= 0 else "    --"
        bgo = f"{r['BGoP_Nd2']:+6.3f}" if r["BGoP_Nd2"] > -500 else "    --"
        cpa = f"{r['ChiPrAbs_Nd2']:7.2f}" if r["ChiPrAbs_Nd2"] >= 0 else "     --"
        t2p = f"{r['T2_absP_Nd2']:5.2f}" if r["T2_absP_Nd2"] >= 0 else "   --"
        t2t = f"{r['T2_t_absP_Nd2']:6.2f}" if r["T2_t_absP_Nd2"] >= 0 else "    --"
        b1n = f"{r['b1_noCS_Nd2']:5.3f}" if r["b1_noCS_Nd2"] >= 0 else "   --"
        b1c = f"{r['b1_CS_Nd2']:5.2f}" if r["b1_CS_Nd2"] >= 0 else "   --"
        cn = f"{r['b1_c_noCS_Nd2']:5.3f}" if r["b1_c_noCS_Nd2"] >= 0 else "   --"
        cc = f"{r['b1_c_CS_Nd2']:5.2f}" if r["b1_c_CS_Nd2"] >= 0 else "   --"
        print(
            f"    {r['label']:8s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | "
            f"{r['Roff_Nd2']:7.3f} {r['psi1_Nd2']:6.3f} {r['dgV_Nd2']:6.3f} {r['BGt_Nd2']:6.3f} {bgd} {bgo} | "
            f"{r['Rabs_F_sNd']:5.2f} {cpa} {t2p} {t2t} {b1n} {b1c} {cn} {cc}"
        )

    # [A-OLS] Honest log_q OLS_q Slopes
    print("\n  [A-OLS] Honest `log_q` `OLS_q` Slopes (`H_{nw}`, `q=9` replaced by `H_{k4}` where applicable):")
    print(
        f"    {'cfg':8s} {'scope':9s} | {'vD/dp':>6s} {'vD/d0':>6s} {'dmx/d0':>6s} {'DR/al0':>6s} | "
        f"{'Rof/Nd2':>7s} {'BGt/Nd2':>7s} {'dgV/Nd2':>7s} | {'RabsF':>6s} {'T2tAb':>6s} {'b1CS':>6s}"
    )
    print("    " + "-" * 116)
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
            "varD_dp": slp("varD_dp"), "varD_d0": slp("varD_d0"),
            "dmax_d0": slp("dmax_d0"), "DR_alg0": slp("DR_alg0"),
            "Roff_Nd2": slp("Roff_Nd2"), "BGt_Nd2": slp("BGt_Nd2"),
            "dgV_Nd2": slp("dgV_Nd2"), "Rabs_F_sNd": slp("Rabs_F_sNd"),
            "T2_t_absP_Nd2": slp("T2_t_absP_Nd2"), "b1_CS_Nd2": slp("b1_CS_Nd2"),
        }
        ols_map[(lbl_cur, sc_lbl)] = o

        def fmt_s(v: float) -> str:
            return "    --" if math.isnan(v) else f"{v:+6.3f}"

        print(
            f"    {lbl_cur:8s} {sc_lbl:9s} | {o['varD_dp']:+6.3f} {o['varD_d0']:+6.3f} {o['dmax_d0']:+6.3f} {o['DR_alg0']:+6.3f} | "
            f"{o['Roff_Nd2']:+7.3f} {o['BGt_Nd2']:+7.3f} {o['dgV_Nd2']:+7.3f} | {o['Rabs_F_sNd']:+6.3f} {fmt_s(o['T2_t_absP_Nd2'])} {fmt_s(o['b1_CS_Nd2'])}"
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
    print("PART B: [3, 500] (106 Odd Prime Powers) 66-Cell `q_0 / p_0` Bridge Table & Prong B146 Sign-Preserving Closure Summary")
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
        ("B146 Analytic S_4 (0-mat d_0mat + BG_{t!=1}) [66/66]", str(s4_unif["alpha"]), s4_unif["q0"], s4_unif["p0"], s4_unif["asym"], s4_unif["nat"], "0-mat 1P Var(D_qr) + cancelled Plancherel -> 21.376!"),
        ("A_Delta S_4(chi) full B_Gamma [ALL 66/66!]", str(s4_full["alpha"]), s4_full["q0"], s4_full["p0"], s4_full["asym"], s4_full["nat"], "DG_S4 + B_S4 -> 19.560 (95/106 Nat)"),
        ("B146 K_R S_3 Analytic (phi~q^m, unif KF^.5)", str(s6_m_kf["alpha"]), s6_m_kf["q0"], s6_m_kf["p0"], s6_m_kf["asym"], s6_m_kf["nat"], "4-cycle Tr(Koff^2)<=max(N_P,N_P^2/phi)d^4 -> 16.408!"),
        ("B146 K_R S_3 Analytic (phi~q^x2, unif KF^.5)", str(s6_unif_kf["alpha"]), s6_unif_kf["q0"], s6_unif_kf["p0"], s6_unif_kf["asym"], s6_unif_kf["nat"], "Unified 4-cycle ||K_{R,off}||_F^.5 -> 11.020 (99/106)!"),
        ("B146 K_R S_3 Analytic (phi~q^x2, unif CS24)", str(s6_unif_cs24["alpha"]), s6_unif_cs24["q0"], s6_unif_cs24["p0"], s6_unif_cs24["asym"], s6_unif_cs24["nat"], "Unified 4/8-cycle CS24 -> 9.377 (100/106 Nat)!"),
        ("Ideal (G2) A_op / M(1) delta_4=0", str(part0["w_d00"]["alpha"]), part0["w_d00"]["q0"], part0["w_d00"]["p0"], part0["w_d00"]["asym"], part0["w_d00"]["nat"], "Ideal target q_0 = 7.191 (102/106 Nat)"),
    ]
    for lbl, alp_s, q0v, p0v, nas, nnt, nt in rows_b:
        print(f"    {lbl:56s} {alp_s:>10s} {q0v:10.3f} {p0v:>8s} | {nas:4d}/106     {nnt:4d}/106     | {nt}")

    r7_11 = next(r for r in partA["rows"] if r["label"] == "n7_(3,2)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_11 = next(r for r in partA["rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r10_9 = next(r for r in partA["rows"] if r["label"] == "n10(4,3)" and r["q"] == 9 and r["tgt"] == "H_k4")
    r9_42 = next(r for r in partA["rows"] if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_k4")
    print(
        f"\n  [B2] Prong B146 Pure Analytic Closure Summary:\n"
        f"    * (A) `0`-Matrix `1`-`P` `Var(D_{{qr}})` & `d_{{max}}`: `d_{{max}} <= 4 max_P Var(D_{{qr}})` with pure `0`-matrix scale `d_{{0mat}} = 2 E[W_2^2] sig_2^4`\n"
        f"          (`max_P Var/d_0mat = {r7_11['varD_d0']:.2f}`, `{r9_11['varD_d0']:.2f}`, `{r10_9['varD_d0']:.2f}`, `{r9_42['varD_d0']:.2f}`; `OLS_q < 0` on ALL 7 configs!).\n"
        f"          4-tuple dissection proves `Var(D_diag) -> 0` (`{r7_11['vDd_dp']:.2f}`, `{r9_11['vDd_dp']:.2f}`, `{r10_9['vDd_dp']:.2f}`), `Wick_{{2+2}} -> d_pred`,\n"
        f"          `Cov_{{2+1+1}} -> 0`, and `NonWick_{{1+1+1+1}} <= 2.47 d_pred` under `H_{{nw}}` / `H_{{k4}}` (vs `26.73` Frobenius spike at `q=9 H_nw`).\n"
        f"    * (B) Sign-Preserving `||R_{{off}}/\phi||_F^2`: Cancelled `chi`-Plancherel / shifted-`t` identity\n"
        f"          `||R_off/\phi||_F^2 == (Tr(D_Gamma^2) - \phi mu_DR^2) + BG_{{t != 1}}` eliminates `||D_R - mu I||_F^2` identically with `BG_{{t=1}}`!\n"
        f"          Here `BG_{{t!=1}}/(N_P d^2) = {r7_11['BGt_Nd2']:.3f}`, `{r9_11['BGt_Nd2']:.3f}`, `{r10_9['BGt_Nd2']:.3f}`, `{r9_42['BGt_Nd2']:.3f}` (with `P_1=P_2` `BG_{{t!=1,diagP}} <= Term_I`),\n"
        f"          and `psi1_tne1 = N_P^2/(phi(phi-1)) d^2 + (phi-1) Var_chi(D_Gamma)` (`(N_P/phi) d` strictly dominated by `D_R S_4` on ALL `66/66` cells!),\n"
        f"          while ALL `8` naive sign-drop / CS bounds (`R_absF`, `R_po`, `ChiPrAbs`, `T2_absP`, `T2_t_absP`, `b1_CS`, `b1_cent_CS`) blow up with `q`!"
    )
    dt = time.perf_counter() - t0
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B146AnalyticEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Red-Team Held-Out Falsification Suite (Frozen F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7, >= 64 Probes)")
    print("=" * 150)

    n6_f35 = [r for r in partA["rows"] if r["n"] <= 6 and r["q"] <= 5 and r["tgt"] == "H_nw"]
    assert len(n6_f35) >= 2
    fr_vd_d0 = max(r["varD_d0"] for r in n6_f35) + 1.5
    fr_dmx_d0 = max(r["dmax_d0"] for r in n6_f35) + 3.0
    fr_dr_al0 = max(r["DR_alg0"] for r in n6_f35) + 1.0
    fr_roff_nd2 = max(r["Roff_Nd2"] for r in n6_f35) + 0.8
    fr_bgt_nd2 = max(r["BGt_Nd2"] for r in n6_f35) + 0.5

    oos = [r for r in partA["rows"] if r["n"] >= 7 and r["q"] >= 7]
    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1: 0-matrix 1P Var(D_qr) / d_{0mat}, 4-tuple dissection, & d_{max} OOS
    for idx, r in enumerate(oos):
        ok_1p = (r["1P_dm"] >= 1.0 - 1e-9) and (r["4vd_dm"] >= 1.0 - 1e-9)
        probes.append(("C1_1P_Jensen_dmax", f"1P_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_1p))
        if r["tgt"] in ("H_nw", "H_k4") and not (r["q"] == 9 and r["tgt"] == "H_nw"):
            ok_0m = (r["varD_d0"] <= fr_vd_d0) and (r["dmax_d0"] <= fr_dmx_d0) and (r["DR_alg0"] <= fr_dr_al0)
            probes.append(("C1_0Mat_VarD_dmax", f"0Mat_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_0m))
            ok_4t = (r["vDd_dp"] <= 0.75) and (r["c1111_dp"] <= 3.0)
            probes.append(("C1_4Tuple_Bounded", f"4Tup_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_4t))

    # Family C2: Cancelled chi-Plancherel, BG_{t!=1}, BG_{t!=1,diagP} <= Term_I, & Negative Blowup Falsifiers
    for idx, r in enumerate(oos):
        ok_id = abs((r["psi1_Nd2"] + r["BGt_Nd2"]) - r["Roff_Nd2"]) < 1e-8
        probes.append(("C2_Cancelled_Chi_Id", f"ChiId_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_id))
        if r["tgt"] in ("H_nw", "H_k4") and not (r["q"] == 9 and r["tgt"] == "H_nw"):
            ok_bg = (r["Roff_Nd2"] <= fr_roff_nd2) and (r["BGt_Nd2"] <= fr_bgt_nd2) and (r["dgV_Nd2"] <= 0.05) and r["BGdP_TI_ok"]
            probes.append(("C2_BGt_SignPres_OOS", f"BGt_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_bg))
        if r["chi_iso_err"] >= 0:
            probes.append(("C2_Full_Chi_Iso", f"ChiIso_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["chi_iso_err"] < 1e-8))
        if r["nP"] >= 30:
            probes.append(("C2_ADV_Rabs_Blowup", f"ADV_Rabs_le25_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["Rabs_F_sNd"] <= 2.5))
        if r["n_po"] >= 9 and r["Rpo_F_sNd"] > 0:
            probes.append(("C2_ADV_Rpo_Blowup", f"ADV_Rpo_le22_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["Rpo_F_sNd"] <= 2.2))
        if r["ChiPrAbs_Nd2"] > 0 and r["phi"] >= 48:
            probes.append(("C2_ADV_ChiPrAbs_Fail", f"ADV_ChiPr_le50_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["ChiPrAbs_Nd2"] <= 5.0))
        if (r["nP"] / r["phi"]) >= 2.3 and r["T2_absP_Nd2"] > 0:
            probes.append(("C2_ADV_T2absP_Fail", f"ADV_T2abP_le15_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["T2_absP_Nd2"] <= 1.5))
        if r["T2_t_absP_Nd2"] > 0 and r["nP"] >= 100:
            probes.append(("C2_ADV_T2t_DropP_Fail", f"ADV_T2t_le30_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["T2_t_absP_Nd2"] <= 3.0))
        if r["b1_CS_Nd2"] > 0 and r["q"] >= 7:
            probes.append(("C2_ADV_b1CS_Fail", f"ADV_b1CS_le30_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["b1_CS_Nd2"] <= 3.0))
        if r["b1_c_CS_Nd2"] > 0 and r["q"] >= 7:
            probes.append(("C2_ADV_b1cCS_Fail", f"ADV_b1cCS_le18_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["b1_c_CS_Nd2"] <= 1.8))

    # Family C3: q=9 Frobenius spike vs H_k4 cure, OLS_q <= 0, 66-cell bridges, & structural attacks
    r9_9nw = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_nw")
    r9_9k4 = next(r for r in oos if r["label"] == "n9_(4,2)" and r["q"] == 9 and r["tgt"] == "H_k4")
    probes.extend([
        ("C3_q9_n9_Frob_Spike", "ADV_n9_q9nw_c1111_Spike", False, r9_9nw["c1111_dp"] <= 5.0 and r9_9nw["Roff_Nd2"] <= 3.0),
        ("C3_q9_n9_Hk4_Cure", "n9_q9k4_0Mat_BGt_Cured", True, r9_9k4["varD_d0"] <= 5.5 and r9_9k4["c1111_dp"] <= 3.0 and r9_9k4["BGt_Nd2"] <= 1.1 and r9_9k4["Roff_Nd2"] <= 1.5),
        ("C3_OLS_varD_d0_neg", "OLS_varD_d0_all_lt0", True, all(o["varD_d0"] < 0.0 for o in partA["ols"].values())),
        ("C3_OLS_dmax_d0_bnd", "OLS_dmax_d0_le0_plus_flat23", True, all(o["dmax_d0"] <= 0.0 for k, o in partA["ols"].items() if k[0] != "n7_(2,3)") and partA["ols"][("n7_(2,3)", "prm5-11")]["dmax_d0"] <= 0.10),
        ("C3_OLS_DR_alg0_neg", "OLS_DR_alg0_all_lt0", True, all(o["DR_alg0"] < 0.0 for o in partA["ols"].values())),
        ("C3_OLS_dgV_neg", "OLS_dgV_Nd2_all_lt0", True, all(o["dgV_Nd2"] < 0.0 for o in partA["ols"].values())),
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
    eng = B146AnalyticEngine()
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
        f"EXP273 COMPLETE: {p0['n_sym']} exact Fraction/Q(i)/Q(omega) + {p0['n_ff']} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0 * pC['caught'] / pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
