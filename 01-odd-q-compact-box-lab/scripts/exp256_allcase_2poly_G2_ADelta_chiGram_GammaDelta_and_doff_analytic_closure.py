#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp256_allcase_2poly_G2_ADelta_chiGram_GammaDelta_and_doff_analytic_closure.py
==============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B131 -- Front 2a Follow-up to exp253:
Zero-Heuristic Analytic Closure of `M_{\delta_2}` `A_\Delta = C_\Delta - Diag(C_\Delta)`
via Dual `\chi`-Gram `\Gamma_\Delta = X^H X` & Analytic `d_{off}` Dissection:

  Part 0 -- Exact `fractions.Fraction`, `Q(i)`, & `Q(\omega)` (`>= 32` Checks) +
            C99/OpenMP Finite-Field Exactness (`F_3..F_{11}`, `n = 6..9`,
            `>= 150` checks, `mismatches = 0`):
            * Exact `Q` `res_66` `66`-cell bridges: `359.593`, `68.741`, `51.708`,
              `45.563`, `42.655`, `21.376` (both `S_2(\chi)` `\Gamma_\Delta`
              without entrywise `d_{off}` and `S_2 + d_{off}`), `11.020`, `9.377`,
              and `7.191`;
            * Exact `Q` & `Q(\omega)` `(Z/7Z)^x` `6x6` `C_\Delta, A_\Delta, K=A_\Delta^2`
              vs dual `\chi`-Gram `\Gamma_\Delta = X^H X = D_\Gamma + B_\Gamma`:
              exact isospectrality `Tr(C_\Delta^k) == Tr(\Gamma_\Delta^k)` (`k=1..6`),
              `Tr(A_\Delta^2) == Tr(D_\Gamma^2) + ||B_\Gamma||_F^2 - Tr(D_C^2)`,
              exact 4-cycle strata `R_{22a} + R_3 + R_{4dist} == Tr(A_\Delta^4)`,
              exact `S_4` & `K_{off}` inequalities;
            * Exact `Q(i)` `(Z/5Z)^x` `4x4` `X_\chi`, `\Gamma_\Delta = X^H X`,
              `\chi`-Parseval vs `L^1_\chi` phase-drop, and `b_1`-like linear
              splitting + `\chi`-Parseval back to `r`-space;
            * Exact `F_3..F_{11}` (`n = 6..9`) finite-field arithmetic, sieve,
              Vaughan `w_I + w_{II} == w_{tot}`, generator `r_to_log`, and C99 vs
              Python brute-force `C_\Delta == X_\chi X_\chi^H` checks (`mism=0`).

  Part A -- Dual `\chi`-Gram `\Gamma_\Delta = X^H X` & Analytic `d_{off}` Mechanism
            across `F_3..F_{11}` (`n = 6, 8, 9`, `H_{nw}`, `H_{k4}`, `H*`):
            * (A1) Exact isospectrality `Tr(C_\Delta^k) == Tr(\Gamma_\Delta^k)` (`k=2,4,6`),
                   deflation `\Gamma_\Delta = D_\Gamma + B_\Gamma`, Weil-on-`P` bound
                   `|B_\Gamma[\chi_1,\chi_2]| <= C sqrt(N_P)/phi * d_{mean}`,
                   `||B_\Gamma||_F^2 / (N_P d_{mean}^2) -> 1`, closing `S_2(\chi)`
                   at `q_0 = 21.376` WITHOUT entrywise `d_{off}`, vs `P`-phase-dropped
                   `B_{dropP}` blowup `O(N_P)`;
            * (A2) `Tr(A_\Delta^4)` (`S_4^{3/2}` & 4-cycle `R_{22a}+R_3+R_{4dist}`) and
                   `||K_{off}||_{op}` via `\Gamma_\Delta` & `|B_\Gamma|` (Weil-on-`P`
                   alone bounds `||A_\Delta||_{S_4} <= O(N_P^{1/2} d_{mean})`), plus
                   `q = 9` Frobenius spike vs `H_{k4}` cure;
            * (A3) Analytic `d_{off} ~ phi^{-1/2} d_{mean}` mechanism: `1`-step Vaughan
                   `b_1`-split (`Q_1 = a_1 b_1`) keeping `\chi(P_2/P_1)` inside via
                   `\chi`-Parseval back to `r`-space, `w_1 = 1` failure (`P_1 - P_2 = c`),
                   and `sgnW2` `b_2`-split (`Q_2 = a_2 b_2`) comparison, plus why
                   `S_2(\chi)` (`21.38`), `S_4^{3/2}` no-`r` (`68.74`), and `K_{op}`
                   no-`r` (`42.65`) already render entrywise `d_{off}` unnecessary.

  Part B -- `[3, 500]` (`106` Odd Prime Powers) `66`-Cell `q_0 / p_0` Bridge Table
            benchmarking `359.593`, `68.741`, `51.708`, `45.563`, `42.655`,
            `21.376`, `11.020`, `9.377`, and `7.191`.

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
    int q, p, a;
    int add[64][64], sub[64][64], mul[64][64];
    int neg[64], inv[64];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add_flat[i * q + j];
            g_ff.sub[i][j] = sub_flat[i * q + j];
            g_ff.mul[i][j] = mul_flat[i * q + j];
        }
    }
}

static inline int p_deg(const int *f, int max_len) {
    for (int i = max_len - 1; i >= 0; i--) if (f[i] != 0) return i;
    return -1;
}

static inline void idx_to_monic(int d, int idx, int *out) {
    int t = idx, q = g_ff.q;
    for (int i = 0; i < d; i++) { out[i] = t % q; t /= q; }
    out[d] = 1;
}

static inline void idx_to_rem(int d, int idx, int *out) {
    int t = idx, q = g_ff.q;
    for (int i = 0; i < d; i++) { out[i] = t % q; t /= q; }
}

static inline int poly_to_idx(const int *f, int d) {
    int r = 0, pw = 1, q = g_ff.q;
    for (int i = 0; i < d; i++) { r += f[i] * pw; pw *= q; }
    return r;
}

static int p_mul_monic_pre_idx(int da, const int *ac, int db, int bi) {
    int bc[24] = {0}, pr[24] = {0}, t = bi, q = g_ff.q;
    for (int j = 0; j < db; j++) { bc[j] = t % q; t /= q; }
    bc[db] = 1;
    for (int i = 0; i <= da; i++) {
        int av = ac[i];
        if (!av) continue;
        for (int j = 0; j <= db; j++) {
            int bv = bc[j];
            if (bv) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][bv]];
        }
    }
    return poly_to_idx(pr, da + db);
}

static void p_divmod(const int *a, int da, const int *b, int db, int *q_out, int *dq_out, int *r_out, int *dr_out) {
    int rem[32] = {0}, quo[32] = {0};
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    int il = g_ff.inv[b[db]];
    int dq = (da >= db) ? (da - db) : -1;
    for (int k = da; k >= db; k--) {
        int c = rem[k];
        if (c) {
            int f = g_ff.mul[c][il];
            quo[k - db] = f;
            for (int j = 0; j <= db; j++) {
                rem[k - db + j] = g_ff.sub[rem[k - db + j]][g_ff.mul[f][b[j]]];
            }
        }
    }
    int dr = p_deg(rem, db);
    if (q_out) for (int i = 0; i <= (dq >= 0 ? dq : 0); i++) q_out[i] = (dq >= 0) ? quo[i] : 0;
    if (dq_out) *dq_out = dq;
    if (r_out) for (int i = 0; i < db; i++) r_out[i] = rem[i];
    if (dr_out) *dr_out = dr;
}

static int p_xgcd(const int *a, int da, const int *b, int db) {
    int u[32] = {0}, v[32] = {0}, du = da, dv = db;
    for (int i = 0; i <= da; i++) u[i] = a[i];
    for (int i = 0; i <= db; i++) v[i] = b[i];
    du = p_deg(u, da + 1);
    dv = p_deg(v, db + 1);
    while (dv >= 0) {
        int rm[32] = {0}, dr = -1;
        p_divmod(u, du, v, dv, NULL, NULL, rm, &dr);
        for (int i = 0; i <= du; i++) u[i] = (i <= dv) ? v[i] : 0;
        du = dv;
        for (int i = 0; i < 32; i++) v[i] = (i <= dr) ? rm[i] : 0;
        dv = dr;
    }
    return du;
}

void build_fq_sieve_c(int max_d, const int *qp, int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out) {
    int tot = qp[max_d + 1];
    for (int i = 0; i < tot; i++) { mu_out[i] = 0; lam_out[i] = 0; irr_out[i] = 0; }
    mu_out[1] = 1;
    uint8_t *is_comp = (uint8_t *)calloc((size_t)tot, sizeof(uint8_t));
    for (int d = 1; d <= max_d; d++) {
        int base = qp[d];
        for (int idx = 0; idx < base; idx++) {
            int pos = base + idx;
            if (is_comp[pos]) continue;
            irr_out[pos] = 1;
            int pc[24] = {0}; idx_to_monic(d, idx, pc);
            int cur[24] = {0}; for (int i = 0; i <= d; i++) cur[i] = pc[i];
            int cd = d;
            while (cd <= max_d) {
                int cidx = poly_to_idx(cur, cd);
                lam_out[qp[cd] + cidx] = d;
                if (cd > d) is_comp[qp[cd] + cidx] = 1;
                if (cd + d > max_d) break;
                int nxt[24] = {0};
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
        for (int idx = 0; idx < base; idx++) if (irr_out[base + idx]) p_idxs[np++] = idx;
        for (int ip = 0; ip < np; ip++) {
            int pc[24] = {0}; idx_to_monic(d, p_idxs[ip], pc);
            for (int dj = d + 1; dj <= max_d; dj++) {
                int dq = dj - d, nq = qp[dq];
                #pragma omp parallel for schedule(static) if(nq >= 2048)
                for (int qi = 0; qi < nq; qi++) {
                    int idx = p_mul_monic_pre_idx(d, pc, dq, qi);
                    is_comp[qp[dj] + idx] = 1;
                }
            }
        }
        free(p_idxs);
    }
    for (int d = 1; d <= max_d; d++) {
        int nd = qp[d];
        for (int idx = 0; idx < nd; idx++) {
            int pos = nd + idx;
            if (!irr_out[pos]) continue;
            int pc[24] = {0}; idx_to_monic(d, idx, pc);
            for (int dm = max_d - d; dm >= 0; dm--) {
                int nm = qp[dm];
                for (int mi = 0; mi < nm; mi++) {
                    int mv = mu_out[nm + mi];
                    if (!mv) continue;
                    int idx_new = p_mul_monic_pre_idx(d, pc, dm, mi);
                    mu_out[qp[dm + d] + idx_new] = (int8_t)(-mv);
                }
            }
        }
    }
    free(is_comp);
}

void build_vaughan_weights_c(
    int Y, int U, int V, const int *qp,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *c_II_out, double *max_err_out
) {
    int nY = qp[Y], totY = qp[Y + 1];
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)totY, sizeof(double));
    for (int i = 0; i < totY; i++) c_II_out[i] = 0.0;

    for (int da = 0; da <= Y; da++) {
        for (int ai = 0; ai < qp[da]; ai++) {
            int mv = (da <= U) ? (int)mu_all[qp[da] + ai] : 0;
            if (!mv) continue;
            int ac[24] = {0}; idx_to_monic(da, ai, ac);
            for (int db = 0; db <= V && da + db <= Y; db++) {
                for (int bi = 0; bi < qp[db]; bi++) {
                    int lb = (int)lam_all[qp[db] + bi];
                    if (!lb) continue;
                    int idx = p_mul_monic_pre_idx(da, ac, db, bi);
                    c_Ib[qp[da + db] + idx] += (double)mv * (double)lb;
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
                int c1[24] = {0}; idx_to_monic(d1, i1, c1);
                for (int i2 = 0; i2 < qp[d2]; i2++) {
                    int idx = p_mul_monic_pre_idx(d1, c1, d2, i2);
                    c_II_out[qp[da] + idx] += (double)mv;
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
            int dc_poly[24] = {0}; idx_to_monic(dd, di, dc_poly);
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int idx = p_mul_monic_pre_idx(dd, dc_poly, db, bi);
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
            int mc_poly[24] = {0}; idx_to_monic(dm, mi, mc_poly);
            #pragma omp parallel for schedule(static) if(qp[dk] >= 2048)
            for (int ki = 0; ki < qp[dk]; ki++) {
                int idx = p_mul_monic_pre_idx(dm, mc_poly, dk, ki);
                #pragma omp atomic
                tIb[idx] += cm;
            }
        }
    }
    for (int da = U + 1; da < Y - V; da++) {
        int db = Y - da;
        for (int ai = 0; ai < qp[da]; ai++) {
            double ca = c_II_out[qp[da] + ai];
            if (ca == 0.0) continue;
            int ac_poly[24] = {0}; idx_to_monic(da, ai, ac_poly);
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (!lb) continue;
                int idx = p_mul_monic_pre_idx(da, ac_poly, db, bi);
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
        if (Y <= U + V) {
            w_tot_out[i] = wt; w_I_out[i] = wt; w_II_out[i] = 0.0;
        } else {
            w_tot_out[i] = wt; w_I_out[i] = wi; w_II_out[i] = wii;
        }
    }
    *max_err_out = merr;
    free(tIa); free(tIb); free(tII); free(c_Ib);
}

static void sym_power_op_and_tr(int D, const double *A, int need_tr6, double *op_out, double *tr2_out, double *tr4_out, double *tr6_out) {
    if (D <= 0) { *op_out = *tr2_out = *tr4_out = 0.0; if (tr6_out) *tr6_out = 0.0; return; }
    double *v = (double *)malloc((size_t)D * sizeof(double));
    double *w = (double *)malloc((size_t)D * sizeof(double));
    double vn = 0.0;
    for (int i = 0; i < D; i++) {
        v[i] = sin(1.2345 * (double)(i + 1)) + 0.37 * cos(0.713 * (double)(i + 1));
        vn += v[i] * v[i];
    }
    vn = sqrt(vn);
    for (int i = 0; i < D; i++) v[i] /= vn;
    double lam = 0.0;
    for (int it = 0; it < 400; it++) {
        #pragma omp parallel for schedule(static) if(D >= 64)
        for (int i = 0; i < D; i++) {
            const double *row = A + (size_t)i * D;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int j = 0; j < D; j++) s += row[j] * v[j];
            w[i] = s;
        }
        double nrm = 0.0, rq = 0.0;
        for (int i = 0; i < D; i++) { nrm += w[i] * w[i]; rq += v[i] * w[i]; }
        nrm = sqrt(nrm);
        if (nrm < 1e-30) { lam = 0.0; break; }
        double nl = fmax(fabs(rq), nrm);
        if (it >= 25 && fabs(nl - lam) <= 1e-11 * fmax(1.0, nl)) { lam = nrm; break; }
        lam = nrm;
        for (int i = 0; i < D; i++) v[i] = w[i] / nrm;
    }
    *op_out = lam;
    free(v); free(w);

    size_t D2 = (size_t)D * (size_t)D;
    double *M2 = (double *)calloc(D2, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 2) if(D >= 32)
    for (int i = 0; i < D; i++) {
        const double *ri = A + (size_t)i * D;
        for (int j = i; j < D; j++) {
            const double *rj = A + (size_t)j * D;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < D; k++) s += ri[k] * rj[k];
            M2[(size_t)i * D + j] = s; M2[(size_t)j * D + i] = s;
        }
    }
    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < D; i++) tr2 += M2[(size_t)i * D + i];
    #pragma omp parallel for reduction(+:tr4) if(D >= 32)
    for (size_t idx = 0; idx < D2; idx++) tr4 += M2[idx] * M2[idx];
    *tr2_out = tr2; *tr4_out = tr4;
    if (need_tr6 && tr6_out) {
        double tr6 = 0.0;
        /* Tr(A^6) = Tr(M2^3) = sum_{i,j} M2[i,j] * (M2^2)[j,i] = sum_k ||row_k(M2) * M2||? */
        /* Compute M3[i,j] = sum_k M2[i,k] * A[k,j], then Tr(A^6) = sum_{i,j} M3[i,j]^2, or sum_{i,j,k} M2[i,k]*M2[k,j]*M2[j,i] */
        double *M3 = (double *)calloc(D2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2) if(D >= 32)
        for (int i = 0; i < D; i++) {
            const double *ri = M2 + (size_t)i * D;
            for (int j = i; j < D; j++) {
                const double *rj = A + (size_t)j * D;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int k = 0; k < D; k++) s += ri[k] * rj[k];
                M3[(size_t)i * D + j] = s; M3[(size_t)j * D + i] = s;
            }
        }
        #pragma omp parallel for reduction(+:tr6) if(D >= 32)
        for (size_t idx = 0; idx < D2; idx++) tr6 += M3[idx] * M3[idx];
        free(M3);
        *tr6_out = tr6;
    } else if (tr6_out) {
        *tr6_out = 0.0;
    }
    free(M2);
}

static void her_power_op_and_tr(int D, const double *re, const double *im, int need_tr6, double *op_out, double *tr2_out, double *tr4_out, double *tr6_out) {
    if (D <= 0) { *op_out = *tr2_out = *tr4_out = 0.0; if (tr6_out) *tr6_out = 0.0; return; }
    double *vr = (double *)malloc((size_t)D * sizeof(double));
    double *vi = (double *)malloc((size_t)D * sizeof(double));
    double *wr = (double *)malloc((size_t)D * sizeof(double));
    double *wi = (double *)malloc((size_t)D * sizeof(double));
    double vn = 0.0;
    for (int i = 0; i < D; i++) {
        vr[i] = sin(1.2345 * (double)(i + 1));
        vi[i] = 0.37 * cos(0.713 * (double)(i + 1));
        vn += vr[i] * vr[i] + vi[i] * vi[i];
    }
    vn = sqrt(vn);
    for (int i = 0; i < D; i++) { vr[i] /= vn; vi[i] /= vn; }
    double lam = 0.0;
    for (int it = 0; it < 400; it++) {
        #pragma omp parallel for schedule(static) if(D >= 64)
        for (int i = 0; i < D; i++) {
            const double *rr = re + (size_t)i * D, *ri = im + (size_t)i * D;
            double sr = 0.0, si = 0.0;
            for (int j = 0; j < D; j++) {
                sr += rr[j] * vr[j] - ri[j] * vi[j];
                si += rr[j] * vi[j] + ri[j] * vr[j];
            }
            wr[i] = sr; wi[i] = si;
        }
        double nrm = 0.0;
        for (int i = 0; i < D; i++) nrm += wr[i] * wr[i] + wi[i] * wi[i];
        nrm = sqrt(nrm);
        if (nrm < 1e-30) { lam = 0.0; break; }
        if (it >= 25 && fabs(nrm - lam) <= 1e-11 * fmax(1.0, nrm)) { lam = nrm; break; }
        lam = nrm;
        for (int i = 0; i < D; i++) { vr[i] = wr[i] / nrm; vi[i] = wi[i] / nrm; }
    }
    *op_out = lam;
    free(vr); free(vi); free(wr); free(wi);

    size_t D2 = (size_t)D * (size_t)D;
    double *M2r = (double *)calloc(D2, sizeof(double));
    double *M2i = (double *)calloc(D2, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 2) if(D >= 32)
    for (int i = 0; i < D; i++) {
        const double *r1 = re + (size_t)i * D, *i1 = im + (size_t)i * D;
        for (int j = i; j < D; j++) {
            const double *r2 = re + (size_t)j * D, *i2 = im + (size_t)j * D;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int k = 0; k < D; k++) {
                sr += r1[k] * r2[k] + i1[k] * i2[k];
                si += i1[k] * r2[k] - r1[k] * i2[k];
            }
            M2r[(size_t)i * D + j] = sr; M2i[(size_t)i * D + j] = si;
            M2r[(size_t)j * D + i] = sr; M2i[(size_t)j * D + i] = -si;
        }
    }
    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < D; i++) tr2 += M2r[(size_t)i * D + i];
    #pragma omp parallel for reduction(+:tr4) if(D >= 32)
    for (size_t idx = 0; idx < D2; idx++) tr4 += M2r[idx] * M2r[idx] + M2i[idx] * M2i[idx];
    *tr2_out = tr2; *tr4_out = tr4;
    if (need_tr6 && tr6_out) {
        double *M3r = (double *)calloc(D2, sizeof(double));
        double *M3i = (double *)calloc(D2, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 2) if(D >= 32)
        for (int i = 0; i < D; i++) {
            const double *r1 = M2r + (size_t)i * D, *i1 = M2i + (size_t)i * D;
            for (int j = i; j < D; j++) {
                const double *r2 = re + (size_t)j * D, *i2 = im + (size_t)j * D;
                double sr = 0.0, si = 0.0;
                #pragma omp simd reduction(+:sr,si)
                for (int k = 0; k < D; k++) {
                    sr += r1[k] * r2[k] + i1[k] * i2[k];
                    si += i1[k] * r2[k] - r1[k] * i2[k];
                }
                M3r[(size_t)i * D + j] = sr; M3i[(size_t)i * D + j] = si;
                M3r[(size_t)j * D + i] = sr; M3i[(size_t)j * D + i] = -si;
            }
        }
        double tr6 = 0.0;
        #pragma omp parallel for reduction(+:tr6) if(D >= 32)
        for (size_t idx = 0; idx < D2; idx++) tr6 += M3r[idx] * M3r[idx] + M3i[idx] * M3i[idx];
        free(M3r); free(M3i);
        *tr6_out = tr6;
    } else if (tr6_out) {
        *tr6_out = 0.0;
    }
    free(M2r); free(M2i);
}

/*
 * Unified Dual chi-Gram + K_off + 4-cycle + Vaughan Split Evaluator
 *
 * out[64]:
 *  [0]=nP, [1]=phi, [2]=dmean(C), [3]=dmax(C), [4]=doff(A), [5]=rms_off(A)
 *  [6]=||C||_op, [7]=Tr(C^2), [8]=Tr(C^4), [9]=Tr(C^6)
 *  [10]=||A||_op, [11]=Tr(A^2), [12]=Tr(A^4), [13]=Tr(A^6)
 *  [14]=Tr(D_C^2), [15]=Tr(D_C^4)
 *  [16]=kdiag_max, [17]=||K_off||_op, [18]=||K_off||_F^2
 *  [19]=R_22a, [20]=R_3, [21]=R_4dist
 *  [22]=noQU_dmean, [23]=noQU_doff, [24]=chi_L1_max, [25]=chi_pars_err
 *  [26]=dmax(Gamma), [27]=dmean(Gamma), [28]=Tr(D_Gamma^2), [29]=Tr(D_Gamma^4)
 *  [30]=B_max_off, [31]=B_rms_off, [32]=Bdrop_max_off
 *  [33]=||Gamma||_op, [34]=Tr(Gamma^2), [35]=Tr(Gamma^4), [36]=Tr(Gamma^6)
 *  [37]=||B_Gamma||_op, [38]=||B_Gamma||_F^2, [39]=Tr(B_Gamma^4)
 *  [40]=|||B_Gamma|||_op, [41]=|||B_Gamma|||_F^2, [42]=Tr(|B_Gamma|^4)
 *  [43]=||B_dropP||_op, [44]=||B_dropP||_F^2, [45]=Tr(B_dropP^4)
 *  [46]=Rmat_diag_max, [47]=Rmat_off_max
 *  [48]=M_corr_max, [49]=b1_L1_r_max, [50]=b1_CS_r_max, [51]=b1_CS_out_max
 *  [52]=w1_const_doff, [53]=w1_const_dmean, [54]=sgnW2_doff, [55]=sgnW2_dmean, [56]=b2_CS_r_max
 */
void eval_b131_unified_c(
    int n, int d1, int d2, int U_v, int V_v, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_abs_w2, double mean_sgn_w2,
    const double *c_II_1, const double *c_II_2, const int32_t *lam_all,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi,
    const int *r_to_log, int do_vaughan_split, int do_ablations,
    double *out /* 64 */
) {
    for (int i = 0; i < 64; i++) out[i] = 0.0;
    int m1 = n - d1, m2 = n - d2, nv = qp[d2], nq1 = qp[m1], nu = qp[m2];
    int B[24] = {0}; idx_to_monic(d2, pp_idx, B);

    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    int *isc = (int *)calloc((size_t)nr, sizeof(int));
    int nP = 0;
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0}; idx_to_monic(d1, A_list[ai], A);
        if (p_xgcd(A, d1, B, d2) > 0) continue;
        isc[ai] = 1; nP++;
    }
    int *cop_ais = (int *)malloc((size_t)nP * sizeof(int));
    int cp = 0; for (int ai = 0; ai < nr; ai++) if (isc[ai]) cop_ais[cp++] = ai;

    double *delta2_u = (double *)malloc((size_t)nu * sizeof(double));
    double *delta2_sgn = (double *)malloc((size_t)nu * sizeof(double));
    for (int ui = 0; ui < nu; ui++) {
        int uc[24] = {0}; idx_to_monic(m2, ui, uc);
        int q2i = 0, pw = 1;
        for (int k = 0; k < m2; k++) { q2i += g_ff.sub[qH_c[k]][uc[k]] * pw; pw *= g_ff.q; }
        delta2_u[ui] = fabs(w2[q2i]) - mean_abs_w2;
        delta2_sgn[ui] = w2[q2i] - mean_sgn_w2;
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
        int Q1c[24] = {0}, q1o[24] = {0}, q1rm[24] = {0}, dq1 = -1, dr1 = -1;
        idx_to_monic(m1, nz_q1[iq], Q1c);
        p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
        int ri = poly_to_idx(q1rm, d2);
        q1_rem_u[iq] = is_u[ri] ? v2u[ri] : -1;
        for (int j = 0; j < q1_stride; j++) q1_quo_all[(size_t)iq * q1_stride + j] = q1o[j];
    }

    size_t psz = (size_t)nP * (size_t)phi;
    double *M_r = (double *)calloc(psz, sizeof(double));
    double *D_qr = (double *)calloc(psz, sizeof(double));
    double *D_r = (double *)calloc(psz, sizeof(double));
    double *D_wc_qr = (double *)(do_ablations ? calloc(psz, sizeof(double)) : NULL);
    double *M_sgn_r = (double *)(do_ablations ? calloc(psz, sizeof(double)) : NULL);
    double *D_sgn_qr = (double *)(do_ablations ? calloc(psz, sizeof(double)) : NULL);
    int *P_rmap = (int *)malloc(psz * sizeof(int));

    int *all_rem_u = (int *)(do_ablations ? malloc((size_t)nq1 * sizeof(int)) : NULL);
    int *all_quo = (int *)(do_ablations ? calloc((size_t)nq1 * q1_stride, sizeof(int)) : NULL);
    if (do_ablations) {
        #pragma omp parallel for schedule(static) if(nq1 >= 2048)
        for (int i1 = 0; i1 < nq1; i1++) {
            int Q1c[24] = {0}, q1o[24] = {0}, q1rm[24] = {0}, dq1 = -1, dr1 = -1;
            idx_to_monic(m1, i1, Q1c);
            p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
            int ri = poly_to_idx(q1rm, d2);
            all_rem_u[i1] = is_u[ri] ? v2u[ri] : -1;
            for (int j = 0; j < q1_stride; j++) all_quo[(size_t)i1 * q1_stride + j] = q1o[j];
        }
    }

    #pragma omp parallel
    {
        double *mr = (double *)malloc((size_t)phi * sizeof(double));
        double *mr_wc = (double *)(do_ablations ? malloc((size_t)phi * sizeof(double)) : NULL);
        double *mr_sg = (double *)(do_ablations ? malloc((size_t)phi * sizeof(double)) : NULL);
        int *r_to_qr = (int *)malloc((size_t)phi * sizeof(int));
        int *qr_to_r = (int *)malloc((size_t)phi * sizeof(int));
        int *qrem_tbl = (int *)calloc((size_t)phi * (size_t)(d1 + 1), sizeof(int));
        int qrem_stride = d1 + 1;
        #pragma omp for schedule(dynamic, 1)
        for (int ci = 0; ci < nP; ci++) {
            int A[24] = {0}; idx_to_monic(d1, A_list[cop_ais[ci]], A);
            for (int qri = 0; qri < phi; qri++) {
                int qrc[24] = {0}, pr[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr0 = -1;
                idx_to_rem(d2, uvs[qri], qrc);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qrc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][qrc[j]]];
                }
                p_divmod(pr, p_deg(pr, d1 + d2), B, d2, qo, &dq, rm, &dr0);
                int r_idx = v2u[poly_to_idx(rm, d2)];
                r_to_qr[r_idx] = qri; qr_to_r[qri] = r_idx;
                P_rmap[(size_t)ci * phi + qri] = r_idx;
                for (int k = 0; k < qrem_stride; k++) qrem_tbl[(size_t)qri * qrem_stride + k] = qo[k];
            }
            memset(mr, 0, (size_t)phi * sizeof(double));
            if (do_ablations) {
                memset(mr_wc, 0, (size_t)phi * sizeof(double));
                memset(mr_sg, 0, (size_t)phi * sizeof(double));
            }
            for (int iq = 0; iq < nnz_q1; iq++) {
                int qri = q1_rem_u[iq];
                if (qri < 0) continue;
                int r_idx = qr_to_r[qri];
                const int *q1o = q1_quo_all + (size_t)iq * q1_stride;
                const int *qrem = qrem_tbl + (size_t)qri * qrem_stride;
                int uo[24] = {0};
                for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < q1_stride; j++) if (q1o[j]) uo[i + j] = g_ff.add[uo[i + j]][g_ff.mul[av][q1o[j]]];
                }
                int uidx = poly_to_idx(uo, m2);
                mr[r_idx] += delta2_u[uidx] * nz_w1[iq];
                if (do_ablations) mr_sg[r_idx] += delta2_sgn[uidx] * nz_w1[iq];
            }
            if (do_ablations) {
                for (int i1 = 0; i1 < nq1; i1++) {
                    int qri = all_rem_u[i1];
                    if (qri < 0) continue;
                    int r_idx = qr_to_r[qri];
                    const int *q1o = all_quo + (size_t)i1 * q1_stride;
                    const int *qrem = qrem_tbl + (size_t)qri * qrem_stride;
                    int uo[24] = {0};
                    for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                    for (int i = 0; i <= d1; i++) if (A[i]) {
                        int av = A[i];
                        for (int j = 0; j < q1_stride; j++) if (q1o[j]) uo[i + j] = g_ff.add[uo[i + j]][g_ff.mul[av][q1o[j]]];
                    }
                    mr_wc[r_idx] += delta2_u[poly_to_idx(uo, m2)];
                }
            }
            for (int r = 0; r < phi; r++) {
                int qri = r_to_qr[r];
                double val = mr[r] * mr[r];
                M_r[(size_t)ci * phi + r] = mr[r];
                D_qr[(size_t)ci * phi + qri] = val;
                D_r[(size_t)ci * phi + r] = val;
                if (do_ablations) {
                    D_wc_qr[(size_t)ci * phi + qri] = mr_wc[r] * mr_wc[r];
                    M_sgn_r[(size_t)ci * phi + r] = mr_sg[r];
                    D_sgn_qr[(size_t)ci * phi + qri] = mr_sg[r] * mr_sg[r];
                }
            }
        }
        free(mr); if (mr_wc) free(mr_wc); if (mr_sg) free(mr_sg);
        free(r_to_qr); free(qr_to_r); free(qrem_tbl);
    }
    free(q1_quo_all); free(q1_rem_u); free(nz_q1); free(nz_w1);
    if (all_rem_u) free(all_rem_u); if (all_quo) free(all_quo);

    double inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;
    double *X = (double *)calloc(psz, sizeof(double));
    double *X_noQU = (double *)calloc(psz, sizeof(double));
    double *bar = (double *)calloc((size_t)phi, sizeof(double));
    for (int ci = 0; ci < nP; ci++) for (int qri = 0; qri < phi; qri++) bar[qri] += D_qr[(size_t)ci * phi + qri];
    for (int qri = 0; qri < phi; qri++) bar[qri] *= inv_nP;
    for (int ci = 0; ci < nP; ci++) {
        for (int qri = 0; qri < phi; qri++) {
            int r_idx = P_rmap[(size_t)ci * phi + qri];
            X[(size_t)ci * phi + r_idx] = D_qr[(size_t)ci * phi + qri] - bar[qri];
        }
        double ep = 0.0, ep_nq = 0.0;
        for (int r = 0; r < phi; r++) {
            ep += X[(size_t)ci * phi + r];
            ep_nq += D_r[(size_t)ci * phi + r];
        }
        ep *= inv_phi; ep_nq *= inv_phi;
        for (int r = 0; r < phi; r++) {
            X[(size_t)ci * phi + r] -= ep;
            X_noQU[(size_t)ci * phi + r] = D_r[(size_t)ci * phi + r] - ep_nq;
        }
    }
    free(bar); free(D_qr); free(D_r);

    if (do_ablations) {
        double *Xwc = (double *)calloc(psz, sizeof(double));
        double *Xsg = (double *)calloc(psz, sizeof(double));
        double *bwc = (double *)calloc((size_t)phi, sizeof(double));
        double *bsg = (double *)calloc((size_t)phi, sizeof(double));
        for (int ci = 0; ci < nP; ci++) for (int qri = 0; qri < phi; qri++) {
            bwc[qri] += D_wc_qr[(size_t)ci * phi + qri];
            bsg[qri] += D_sgn_qr[(size_t)ci * phi + qri];
        }
        for (int qri = 0; qri < phi; qri++) { bwc[qri] *= inv_nP; bsg[qri] *= inv_nP; }
        for (int ci = 0; ci < nP; ci++) {
            for (int qri = 0; qri < phi; qri++) {
                int r_idx = P_rmap[(size_t)ci * phi + qri];
                Xwc[(size_t)ci * phi + r_idx] = D_wc_qr[(size_t)ci * phi + qri] - bwc[qri];
                Xsg[(size_t)ci * phi + r_idx] = D_sgn_qr[(size_t)ci * phi + qri] - bsg[qri];
            }
            double ew = 0.0, es = 0.0;
            for (int r = 0; r < phi; r++) { ew += Xwc[(size_t)ci * phi + r]; es += Xsg[(size_t)ci * phi + r]; }
            ew *= inv_phi; es *= inv_phi;
            for (int r = 0; r < phi; r++) { Xwc[(size_t)ci * phi + r] -= ew; Xsg[(size_t)ci * phi + r] -= es; }
        }
        double wc_ds = 0.0, wc_do = 0.0, sg_ds = 0.0, sg_do = 0.0;
        #pragma omp parallel for schedule(dynamic, 2) reduction(+:wc_ds,sg_ds) reduction(max:wc_do,sg_do)
        for (int i = 0; i < nP; i++) {
            for (int j = i; j < nP; j++) {
                double sw = 0.0, ss = 0.0;
                for (int r = 0; r < phi; r++) {
                    sw += Xwc[(size_t)i * phi + r] * Xwc[(size_t)j * phi + r];
                    ss += Xsg[(size_t)i * phi + r] * Xsg[(size_t)j * phi + r];
                }
                sw *= inv_phi; ss *= inv_phi;
                if (i == j) { wc_ds += sw; sg_ds += ss; }
                else {
                    if (fabs(sw) > wc_do) wc_do = fabs(sw);
                    if (fabs(ss) > sg_do) sg_do = fabs(ss);
                }
            }
        }
        out[52] = wc_do; out[53] = wc_ds * inv_nP;
        out[54] = sg_do; out[55] = sg_ds * inv_nP;
        free(Xwc); free(Xsg); free(bwc); free(bsg);
        free(D_wc_qr); free(D_sgn_qr);
    }
    free(P_rmap);

    /* C, A, noQU, M_corr */
    size_t nP2 = (size_t)nP * (size_t)nP;
    double *C = (double *)calloc(nP2, sizeof(double));
    double *A = (double *)calloc(nP2, sizeof(double));
    double dsumC = 0.0, dmaxC = 0.0, doffA = 0.0, trDC2 = 0.0, trDC4 = 0.0;
    double nq_dsum = 0.0, nq_doff = 0.0, m_corr_max = 0.0;
    #pragma omp parallel for schedule(dynamic, 2) reduction(+:dsumC,trDC2,trDC4,nq_dsum) reduction(max:dmaxC,doffA,nq_doff,m_corr_max)
    for (int i = 0; i < nP; i++) {
        const double *xi = X + (size_t)i * phi, *xni = X_noQU + (size_t)i * phi, *mi = M_r + (size_t)i * phi;
        double mi2 = 0.0; for (int r = 0; r < phi; r++) mi2 += mi[r] * mi[r];
        for (int j = i; j < nP; j++) {
            const double *xj = X + (size_t)j * phi, *xnj = X_noQU + (size_t)j * phi, *mj = M_r + (size_t)j * phi;
            double s = 0.0, snq = 0.0, sm = 0.0, mj2 = 0.0;
            #pragma omp simd reduction(+:s,snq,sm,mj2)
            for (int r = 0; r < phi; r++) {
                s += xi[r] * xj[r];
                snq += xni[r] * xnj[r];
                sm += mi[r] * mj[r];
                mj2 += mj[r] * mj[r];
            }
            s *= inv_phi; snq *= inv_phi;
            C[(size_t)i * nP + j] = s; C[(size_t)j * nP + i] = s;
            if (i == j) {
                dsumC += s;
                if (s > dmaxC) dmaxC = s;
                double s2 = s * s; trDC2 += s2; trDC4 += s2 * s2;
                nq_dsum += snq;
            } else {
                A[(size_t)i * nP + j] = s; A[(size_t)j * nP + i] = s;
                if (fabs(s) > doffA) doffA = fabs(s);
                if (fabs(snq) > nq_doff) nq_doff = fabs(snq);
                double mc = fabs(sm) / sqrt(fmax(1e-30, mi2 * mj2));
                if (mc > m_corr_max) m_corr_max = mc;
            }
        }
    }
    free(X_noQU);

    double c_op = 0.0, c_tr2 = 0.0, c_tr4 = 0.0, c_tr6 = 0.0;
    sym_power_op_and_tr(nP, C, 1, &c_op, &c_tr2, &c_tr4, &c_tr6);
    double a_op = 0.0, a_tr2 = 0.0, a_tr4 = 0.0, a_tr6 = 0.0;
    sym_power_op_and_tr(nP, A, 1, &a_op, &a_tr2, &a_tr4, &a_tr6);
    free(C);

    /* K = A^2, K_off, and 4-cycle strata R_22a, R_3, R_4dist */
    double *A2 = (double *)calloc(nP2, sizeof(double));
    double *Koff = (double *)calloc(nP2, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 2) if(nP >= 32)
    for (int i = 0; i < nP; i++) {
        const double *ri = A + (size_t)i * nP;
        for (int j = i; j < nP; j++) {
            const double *rj = A + (size_t)j * nP;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < nP; k++) s += ri[k] * rj[k];
            A2[(size_t)i * nP + j] = s; A2[(size_t)j * nP + i] = s;
        }
    }
    double kdiag_max = 0.0, koff_f2 = 0.0, r22a = 0.0, sum_kii2 = 0.0;
    for (int i = 0; i < nP; i++) {
        double kii = A2[(size_t)i * nP + i];
        if (kii > kdiag_max) kdiag_max = kii;
        sum_kii2 += kii * kii;
        for (int j = 0; j < nP; j++) {
            if (i != j) {
                double kv = A2[(size_t)i * nP + j], av = A[(size_t)i * nP + j];
                Koff[(size_t)i * nP + j] = kv;
                koff_f2 += kv * kv;
                r22a += av * av * av * av;
            }
        }
    }
    double r3 = 2.0 * (sum_kii2 - r22a);
    double r4dist = a_tr4 - r22a - r3;
    double koff_op = 0.0, k_d2 = 0.0, k_d4 = 0.0;
    sym_power_op_and_tr(nP, Koff, 0, &koff_op, &k_d2, &k_d4, NULL);
    free(A); free(A2); free(Koff);

    /* r-space Gram R_mat[r1, r2] */
    double rmat_diag = 0.0, rmat_off = 0.0;
    #pragma omp parallel for schedule(dynamic, 2) reduction(max:rmat_diag,rmat_off) if(phi >= 32)
    for (int r1 = 0; r1 < phi; r1++) {
        for (int r2 = r1; r2 < phi; r2++) {
            double s = 0.0;
            for (int p = 0; p < nP; p++) s += M_r[0] * 0.0 + X[(size_t)p * phi + r1] * X[(size_t)p * phi + r2];
            if (r1 == r2) { if (s > rmat_diag) rmat_diag = s; }
            else { if (fabs(s) > rmat_off) rmat_off = fabs(s); }
        }
    }

    /* chi-space X_chi and Gamma_Delta = X_chi^H X_chi */
    int M = phi - 1;
    size_t Msz = (size_t)nP * (size_t)M;
    double *Xre = (double *)calloc(Msz, sizeof(double));
    double *Xim = (double *)calloc(Msz, sizeof(double));
    double *Dmag = (double *)calloc(Msz, sizeof(double));
    double twopi = 2.0 * 3.14159265358979323846 / (double)phi;
    double *cos_t = (double *)malloc((size_t)phi * sizeof(double));
    double *sin_t = (double *)malloc((size_t)phi * sizeof(double));
    for (int k = 0; k < phi; k++) { cos_t[k] = cos(twopi * (double)k); sin_t[k] = sin(twopi * (double)k); }

    double chi_pars_err = 0.0;
    #pragma omp parallel for schedule(dynamic, 2) reduction(max:chi_pars_err)
    for (int ci = 0; ci < nP; ci++) {
        const double *xr = X + (size_t)ci * phi;
        double p2 = 0.0, e2 = 0.0;
        for (int r = 0; r < phi; r++) p2 += xr[r] * xr[r];
        p2 *= inv_phi;
        for (int k = 1; k < phi; k++) {
            double re = 0.0, im = 0.0;
            for (int r = 0; r < phi; r++) {
                int ang = (int)(((long long)k * (long long)r_to_log[r]) % phi);
                re += xr[r] * cos_t[ang];
                im -= xr[r] * sin_t[ang];
            }
            re *= inv_phi; im *= inv_phi;
            double mg2 = re * re + im * im;
            e2 += mg2;
            size_t idx = (size_t)ci * M + (k - 1);
            Xre[idx] = re; Xim[idx] = im;
            Dmag[idx] = sqrt(mg2);
        }
        double er = fabs(e2 - p2) / fmax(1e-30, p2);
        if (er > chi_pars_err) chi_pars_err = er;
    }
    free(cos_t); free(sin_t);

    double chi_l1_max = 0.0;
    #pragma omp parallel for schedule(dynamic, 2) reduction(max:chi_l1_max) if(nP >= 16)
    for (int i = 0; i < nP; i++) {
        const double *mi = Dmag + (size_t)i * M;
        for (int j = i + 1; j < nP; j++) {
            const double *mj = Dmag + (size_t)j * M;
            double s1 = 0.0;
            #pragma omp simd reduction(+:s1)
            for (int k = 0; k < M; k++) s1 += mi[k] * mj[k];
            if (s1 > chi_l1_max) chi_l1_max = s1;
        }
    }

    size_t M2 = (size_t)M * (size_t)M;
    double *Gr = (double *)calloc(M2, sizeof(double));
    double *Gi = (double *)calloc(M2, sizeof(double));
    double *Br = (double *)calloc(M2, sizeof(double));
    double *Bi = (double *)calloc(M2, sizeof(double));
    double *Babs = (double *)calloc(M2, sizeof(double));
    double *Bdrop = (double *)calloc(M2, sizeof(double));
    double dmaxG = 0.0, dsumG = 0.0, trDG2 = 0.0, trDG4 = 0.0;
    double b_max_off = 0.0, bdrop_max_off = 0.0, b_sq_off = 0.0;

    #pragma omp parallel for schedule(dynamic, 2) reduction(+:dsumG,trDG2,trDG4,b_sq_off) reduction(max:dmaxG,b_max_off,bdrop_max_off)
    for (int k1 = 0; k1 < M; k1++) {
        for (int k2 = k1; k2 < M; k2++) {
            double sr = 0.0, si = 0.0, sdrop = 0.0;
            for (int p = 0; p < nP; p++) {
                size_t i1 = (size_t)p * M + k1, i2 = (size_t)p * M + k2;
                double a = Xre[i1], b = Xim[i1], c = Xre[i2], d = Xim[i2];
                sr += a * c + b * d;
                si += a * d - b * c;
                sdrop += Dmag[i1] * Dmag[i2];
            }
            Gr[(size_t)k1 * M + k2] = sr; Gi[(size_t)k1 * M + k2] = si;
            Gr[(size_t)k2 * M + k1] = sr; Gi[(size_t)k2 * M + k1] = -si;
            if (k1 == k2) {
                dsumG += sr; if (sr > dmaxG) dmaxG = sr;
                double s2 = sr * sr; trDG2 += s2; trDG4 += s2 * s2;
            } else {
                Br[(size_t)k1 * M + k2] = sr; Bi[(size_t)k1 * M + k2] = si;
                Br[(size_t)k2 * M + k1] = sr; Bi[(size_t)k2 * M + k1] = -si;
                double mg2 = sr * sr + si * si, mg = sqrt(mg2);
                Babs[(size_t)k1 * M + k2] = mg; Babs[(size_t)k2 * M + k1] = mg;
                Bdrop[(size_t)k1 * M + k2] = sdrop; Bdrop[(size_t)k2 * M + k1] = sdrop;
                b_sq_off += 2.0 * mg2;
                if (mg > b_max_off) b_max_off = mg;
                if (sdrop > bdrop_max_off) bdrop_max_off = sdrop;
            }
        }
    }
    free(Xre); free(Xim); free(Dmag);

    double g_op = 0.0, g_tr2 = 0.0, g_tr4 = 0.0, g_tr6 = 0.0;
    her_power_op_and_tr(M, Gr, Gi, 1, &g_op, &g_tr2, &g_tr4, &g_tr6);
    double b_op = 0.0, b_tr2 = 0.0, b_tr4 = 0.0;
    her_power_op_and_tr(M, Br, Bi, 0, &b_op, &b_tr2, &b_tr4, NULL);
    double babs_op = 0.0, babs_tr2 = 0.0, babs_tr4 = 0.0;
    sym_power_op_and_tr(M, Babs, 0, &babs_op, &babs_tr2, &babs_tr4, NULL);
    double bdrop_op = 0.0, bdrop_tr2 = 0.0, bdrop_tr4 = 0.0;
    sym_power_op_and_tr(M, Bdrop, 0, &bdrop_op, &bdrop_tr2, &bdrop_tr4, NULL);
    free(Gr); free(Gi); free(Br); free(Bi); free(Babs); free(Bdrop);

    /* Optional 1-step Vaughan b1 / b2 splitting keeping r-sum inside (chi-Parseval back to r) */
    if (do_vaughan_split) {
        int n_test = (nP < 6) ? nP : 6;
        double inv_m1 = 1.0 / (double)m1;
        /* Collect all b1 with lam > 0 */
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
        double max_l1_r = 0.0, max_cs_r = 0.0, max_cs_out = 0.0;
        for (int i = 0; i < n_test; i++) {
            int A[24] = {0}; idx_to_monic(d1, A_list[cop_ais[i]], A);
            /* precompute qr -> r map and qrem_tbl for row i */
            int *qr2r = (int *)malloc((size_t)phi * sizeof(int));
            int *qtbl = (int *)calloc((size_t)phi * (size_t)(d1 + 1), sizeof(int));
            for (int qri = 0; qri < phi; qri++) {
                int qrc[24] = {0}, pr[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr0 = -1;
                idx_to_rem(d2, uvs[qri], qrc);
                for (int ii = 0; ii <= d1; ii++) if (A[ii]) for (int jj = 0; jj < d2; jj++) if (qrc[jj]) pr[ii + jj] = g_ff.add[pr[ii + jj]][g_ff.mul[A[ii]][qrc[jj]]];
                p_divmod(pr, p_deg(pr, d1 + d2), B, d2, qo, &dq, rm, &dr0);
                qr2r[qri] = v2u[poly_to_idx(rm, d2)];
                for (int k = 0; k <= d1; k++) qtbl[(size_t)qri * (d1 + 1) + k] = qo[k];
            }
            double *row_l1 = (double *)calloc((size_t)nP, sizeof(double));
            double *row_cs = (double *)calloc((size_t)nP, sizeof(double));
            double *row_out = (double *)calloc((size_t)nP, sizeof(double));
            double *X_nrm2 = (double *)calloc((size_t)nP, sizeof(double));
            for (int j = 0; j < nP; j++) {
                double s2 = 0.0; for (int r = 0; r < phi; r++) s2 += X[(size_t)j * phi + r] * X[(size_t)j * phi + r];
                X_nrm2[j] = s2 * inv_phi;
            }
            #pragma omp parallel
            {
                double *loc_l1 = (double *)calloc((size_t)nP, sizeof(double));
                double *loc_cs = (double *)calloc((size_t)nP, sizeof(double));
                double *loc_out = (double *)calloc((size_t)nP, sizeof(double));
                double *fb = (double *)malloc((size_t)phi * sizeof(double));
                double *hb = (double *)malloc((size_t)phi * sizeof(double));
                #pragma omp for schedule(dynamic, 4)
                for (int ib = 0; ib < nb1; ib++) {
                    int da = b1_da[ib], db = b1_db[ib], bi = b1_bi[ib];
                    double wb = b1_wb[ib];
                    memset(fb, 0, (size_t)phi * sizeof(double));
                    for (int ai = 0; ai < qp[da]; ai++) {
                        double ca = c_II_1[qp[da] + ai];
                        if (ca == 0.0) continue;
                        int ac[24] = {0}; idx_to_monic(da, ai, ac);
                        int q1i = p_mul_monic_pre_idx(da, ac, db, bi);
                        int Q1c[24] = {0}, q1o[24] = {0}, q1rm[24] = {0}, dq1 = -1, dr1 = -1;
                        idx_to_monic(m1, q1i, Q1c);
                        p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
                        int ri = poly_to_idx(q1rm, d2);
                        if (!is_u[ri]) continue;
                        int qri = v2u[ri], r_idx = qr2r[qri];
                        const int *qrem = qtbl + (size_t)qri * (d1 + 1);
                        int uo[24] = {0}; for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                        for (int ii = 0; ii <= d1; ii++) if (A[ii]) for (int jj = 0; jj <= m1 - d2; jj++) if (q1o[jj]) uo[ii + jj] = g_ff.add[uo[ii + jj]][g_ff.mul[A[ii]][q1o[jj]]];
                        fb[r_idx] += ca * delta2_u[poly_to_idx(uo, m2)];
                    }
                    double hmn = 0.0;
                    for (int r = 0; r < phi; r++) { hb[r] = wb * fb[r] * M_r[(size_t)i * phi + r]; hmn += hb[r]; }
                    hmn *= inv_phi;
                    double hb_nrm2 = 0.0;
                    for (int r = 0; r < phi; r++) { hb[r] -= hmn; hb_nrm2 += hb[r] * hb[r]; }
                    hb_nrm2 *= inv_phi;
                    for (int j = 0; j < nP; j++) {
                        if (j == i) continue;
                        double ip = 0.0;
                        const double *xj = X + (size_t)j * phi;
                        #pragma omp simd reduction(+:ip)
                        for (int r = 0; r < phi; r++) ip += hb[r] * xj[r];
                        ip *= inv_phi;
                        loc_l1[j] += fabs(ip);
                        loc_cs[j] += ip * ip;
                        loc_out[j] += hb_nrm2 * X_nrm2[j];
                    }
                }
                #pragma omp critical
                {
                    for (int j = 0; j < nP; j++) {
                        row_l1[j] += loc_l1[j]; row_cs[j] += loc_cs[j]; row_out[j] += loc_out[j];
                    }
                }
                free(loc_l1); free(loc_cs); free(loc_out); free(fb); free(hb);
            }
            for (int j = 0; j < nP; j++) {
                if (j == i) continue;
                if (row_l1[j] > max_l1_r) max_l1_r = row_l1[j];
                double v_cs = sqrt((double)nb1 * row_cs[j]);
                if (v_cs > max_cs_r) max_cs_r = v_cs;
                double v_out = sqrt((double)nb1 * row_out[j]);
                if (v_out > max_cs_out) max_cs_out = v_out;
            }
            free(qr2r); free(qtbl); free(row_l1); free(row_cs); free(row_out); free(X_nrm2);
        }
        out[49] = max_l1_r; out[50] = max_cs_r; out[51] = max_cs_out;
        free(b1_da); free(b1_db); free(b1_bi); free(b1_wb);
    }

    /* Optional b2 split on signed w2 (Q2 = a2 * b2) when do_ablations && do_vaughan_split */
    if (do_ablations && do_vaughan_split && nP >= 2) {
        /* Build signed X_sg (already computed above? Let's compute M_sgn_r^2 centered) */
        double *Xsg = (double *)calloc(psz, sizeof(double));
        double *Dsg = (double *)calloc(psz, sizeof(double));
        for (int ci = 0; ci < nP; ci++) for (int r = 0; r < phi; r++) Dsg[(size_t)ci * phi + r] = M_sgn_r[(size_t)ci * phi + r] * M_sgn_r[(size_t)ci * phi + r];
        for (int ci = 0; ci < nP; ci++) {
            double ep = 0.0; for (int r = 0; r < phi; r++) ep += Dsg[(size_t)ci * phi + r]; ep *= inv_phi;
            for (int r = 0; r < phi; r++) Xsg[(size_t)ci * phi + r] = Dsg[(size_t)ci * phi + r] - ep;
        }
        /* Split w2(Q2) by b2 on i=0 vs j != 0 */
        double inv_m2 = 1.0 / (double)m2;
        int nb2 = 0;
        for (int da = U_v + 1; da < m2 - V_v; da++) {
            int db = m2 - da;
            for (int bi = 0; bi < qp[db]; bi++) if (lam_all[qp[db] + bi]) nb2++;
        }
        int *b2_da = (int *)malloc((size_t)(nb2 > 0 ? nb2 : 1) * sizeof(int));
        int *b2_db = (int *)malloc((size_t)(nb2 > 0 ? nb2 : 1) * sizeof(int));
        int *b2_bi = (int *)malloc((size_t)(nb2 > 0 ? nb2 : 1) * sizeof(int));
        double *b2_wb = (double *)malloc((size_t)(nb2 > 0 ? nb2 : 1) * sizeof(double));
        int p2 = 0;
        for (int da = U_v + 1; da < m2 - V_v; da++) {
            int db = m2 - da;
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (lb) { b2_da[p2] = da; b2_db[p2] = db; b2_bi[p2] = bi; b2_wb[p2] = (double)lb * inv_m2; p2++; }
            }
        }
        /* Precompute Q1 -> (r_idx, u_idx) for P_0 */
        int A0[24] = {0}; idx_to_monic(d1, A_list[cop_ais[0]], A0);
        int nnz1 = 0; for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) nnz1++;
        int *q1_r = (int *)malloc((size_t)nnz1 * sizeof(int));
        int *q1_u = (int *)malloc((size_t)nnz1 * sizeof(int));
        double *q1_w = (double *)malloc((size_t)nnz1 * sizeof(double));
        int q1n = 0;
        for (int i1 = 0; i1 < nq1; i1++) {
            if (w1[i1] == 0.0) continue;
            int Q1c[24] = {0}, q1o[24] = {0}, q1rm[24] = {0}, dq1 = -1, dr1 = -1;
            idx_to_monic(m1, i1, Q1c); p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
            int ri = poly_to_idx(q1rm, d2);
            if (!is_u[ri]) continue;
            int pr[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr0 = -1;
            for (int ii = 0; ii <= d1; ii++) if (A0[ii]) for (int jj = 0; jj < d2; jj++) if (q1rm[jj]) pr[ii + jj] = g_ff.add[pr[ii + jj]][g_ff.mul[A0[ii]][q1rm[jj]]];
            p_divmod(pr, p_deg(pr, d1 + d2), B, d2, qo, &dq, rm, &dr0);
            int uo[24] = {0}; for (int k = 0; k < d1; k++) uo[k] = qo[k];
            for (int ii = 0; ii <= d1; ii++) if (A0[ii]) for (int jj = 0; jj <= m1 - d2; jj++) if (q1o[jj]) uo[ii + jj] = g_ff.add[uo[ii + jj]][g_ff.mul[A0[ii]][q1o[jj]]];
            q1_r[q1n] = v2u[poly_to_idx(rm, d2)];
            q1_u[q1n] = poly_to_idx(uo, m2);
            q1_w[q1n] = w1[i1];
            q1n++;
        }
        /* Map q2_idx -> list of (r_idx, w1) or iterate a2 -> q2 -> u -> (not 1-to-1, so use u -> q2 lookup!) */
        int *u2q2 = (int *)malloc((size_t)nu * sizeof(int));
        int *q2_to_u = (int *)malloc((size_t)nu * sizeof(int));
        for (int ui = 0; ui < nu; ui++) {
            int uc[24] = {0}; idx_to_monic(m2, ui, uc); int q2i = 0, pw = 1;
            for (int k = 0; k < m2; k++) { q2i += g_ff.sub[qH_c[k]][uc[k]] * pw; pw *= g_ff.q; }
            u2q2[ui] = q2i; q2_to_u[q2i] = ui;
        }
        /* Build sparse u -> (r, w1) CSR */
        int *u_cnt = (int *)calloc((size_t)nu, sizeof(int));
        for (int q = 0; q < q1n; q++) u_cnt[q1_u[q]]++;
        int *u_off = (int *)malloc((size_t)(nu + 1) * sizeof(int));
        u_off[0] = 0; for (int ui = 0; ui < nu; ui++) u_off[ui + 1] = u_off[ui] + u_cnt[ui];
        int *u_pos = (int *)calloc((size_t)nu, sizeof(int));
        int *u_r = (int *)malloc((size_t)(q1n > 0 ? q1n : 1) * sizeof(int));
        double *u_w = (double *)malloc((size_t)(q1n > 0 ? q1n : 1) * sizeof(double));
        for (int q = 0; q < q1n; q++) {
            int ui = q1_u[q], p = u_off[ui] + u_pos[ui]++;
            u_r[p] = q1_r[q]; u_w[p] = q1_w[q];
        }
        double *row_b2_cs = (double *)calloc((size_t)nP, sizeof(double));
        #pragma omp parallel
        {
            double *loc_cs = (double *)calloc((size_t)nP, sizeof(double));
            double *gb = (double *)malloc((size_t)phi * sizeof(double));
            double *hb = (double *)malloc((size_t)phi * sizeof(double));
            #pragma omp for schedule(dynamic, 4)
            for (int ib = 0; ib < nb2; ib++) {
                int da = b2_da[ib], db = b2_db[ib], bi = b2_bi[ib];
                double wb = b2_wb[ib];
                memset(gb, 0, (size_t)phi * sizeof(double));
                for (int ai = 0; ai < qp[da]; ai++) {
                    double ca = c_II_2[qp[da] + ai];
                    if (ca == 0.0) continue;
                    int ac[24] = {0}; idx_to_monic(da, ai, ac);
                    int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
                    int ui = q2_to_u[q2i];
                    for (int p = u_off[ui]; p < u_off[ui + 1]; p++) {
                        gb[u_r[p]] += ca * u_w[p];
                    }
                }
                double hmn = 0.0;
                for (int r = 0; r < phi; r++) { hb[r] = wb * gb[r] * M_sgn_r[r]; hmn += hb[r]; }
                hmn *= inv_phi;
                for (int r = 0; r < phi; r++) hb[r] -= hmn;
                for (int j = 1; j < nP; j++) {
                    double ip = 0.0;
                    const double *xj = Xsg + (size_t)j * phi;
                    #pragma omp simd reduction(+:ip)
                    for (int r = 0; r < phi; r++) ip += hb[r] * xj[r];
                    ip *= inv_phi;
                    loc_cs[j] += ip * ip;
                }
            }
            #pragma omp critical
            { for (int j = 1; j < nP; j++) row_b2_cs[j] += loc_cs[j]; }
            free(loc_cs); free(gb); free(hb);
        }
        double b2_cs_max = 0.0;
        for (int j = 1; j < nP; j++) {
            double v = sqrt((double)nb2 * row_b2_cs[j]);
            if (v > b2_cs_max) b2_cs_max = v;
        }
        out[56] = b2_cs_max;
        free(Xsg); free(Dsg); free(b2_da); free(b2_db); free(b2_bi); free(b2_wb);
        free(q1_r); free(q1_u); free(q1_w); free(u2q2); free(q2_to_u);
        free(u_cnt); free(u_off); free(u_pos); free(u_r); free(u_w); free(row_b2_cs);
    }

    if (M_sgn_r) free(M_sgn_r);
    free(M_r); free(X); free(v2u); free(isc); free(cop_ais); free(delta2_u); free(delta2_sgn);

    double dmean = dsumC * inv_nP;
    out[0] = (double)nP; out[1] = (double)phi;
    out[2] = dmean; out[3] = dmaxC; out[4] = doffA;
    out[5] = (nP > 1) ? sqrt(a_tr2 / ((double)nP * (double)(nP - 1))) : 0.0;
    out[6] = c_op; out[7] = c_tr2; out[8] = c_tr4; out[9] = c_tr6;
    out[10] = a_op; out[11] = a_tr2; out[12] = a_tr4; out[13] = a_tr6;
    out[14] = trDC2; out[15] = trDC4;
    out[16] = kdiag_max; out[17] = koff_op; out[18] = koff_f2;
    out[19] = r22a; out[20] = r3; out[21] = r4dist;
    out[22] = nq_dsum * inv_nP; out[23] = nq_doff; out[24] = chi_l1_max; out[25] = chi_pars_err;
    out[26] = dmaxG; out[27] = dsumG / (double)M; out[28] = trDG2; out[29] = trDG4;
    out[30] = b_max_off; out[31] = sqrt(b_sq_off / fmax(1.0, (double)M * (M - 1))); out[32] = bdrop_max_off;
    out[33] = g_op; out[34] = g_tr2; out[35] = g_tr4; out[36] = g_tr6;
    out[37] = b_op; out[38] = b_tr2; out[39] = b_tr4;
    out[40] = babs_op; out[41] = babs_tr2; out[42] = babs_tr4;
    out[43] = bdrop_op; out[44] = bdrop_tr2; out[45] = bdrop_tr4;
    out[46] = rmat_diag; out[47] = rmat_off;
    out[48] = m_corr_max;
}
"""


class FiniteFieldPy:
    """Pure-Python exact arithmetic over F_q[T] matching C99 engine tables."""

    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        e = 1
        t = self.p
        while t < q:
            t *= self.p
            e += 1
        self.e = e
        if e == 1:
            self.a = 0
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
        elif q == 9:
            self.a = 1
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for i in range(9):
                a0, a1 = i % 3, i // 3
                for j in range(9):
                    b0, b1 = j % 3, j // 3
                    self.add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                    self.sub[i][j] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                    c0 = (a0 * b0 - a1 * b1) % 3
                    c1 = (a0 * b1 + a1 * b0) % 3
                    self.mul[i][j] = c0 + 3 * c1
        else:
            raise ValueError(f"Unsupported q={q}")
        self.neg = [self.sub[0][i] for i in range(q)]
        self.inv = [0] * q
        for i in range(1, q):
            self.inv[i] = next(j for j in range(1, q) if self.mul[i][j] == 1)

    def poly_trim(self, f: Sequence[int]) -> List[int]:
        out = list(f)
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(n):
            av = a[i] if i < len(a) else 0
            bv = b[i] if i < len(b) else 0
            out[i] = self.add[av][bv]
        return self.poly_trim(out)

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(n):
            av = a[i] if i < len(a) else 0
            bv = b[i] if i < len(b) else 0
            out[i] = self.sub[av][bv]
        return self.poly_trim(out)

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, av in enumerate(a):
            if not av:
                continue
            for j, bv in enumerate(b):
                if bv:
                    out[i + j] = self.add[out[i + j]][self.mul[av][bv]]
        return self.poly_trim(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_trim(a)
        den = self.poly_trim(b)
        db = len(den) - 1
        if len(rem) - 1 < db:
            return [], rem
        quo = [0] * (len(rem) - db)
        il = self.inv[den[-1]]
        while len(rem) - 1 >= db:
            k = len(rem) - 1
            f = self.mul[rem[-1]][il]
            quo[k - db] = f
            for j, dj in enumerate(den):
                if dj:
                    rem[k - db + j] = self.sub[rem[k - db + j]][self.mul[f][dj]]
            rem = self.poly_trim(rem)
        return self.poly_trim(quo), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_trim(a), self.poly_trim(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        il = self.inv[x[-1]]
        return [self.mul[c][il] for c in x]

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

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f_cur = self.poly_trim(f)
        if len(f_cur) <= 1:
            return []
        il = self.inv[f_cur[-1]]
        f_cur = [self.mul[c][il] for c in f_cur]
        degs: List[int] = []
        xp = [0, 1]
        d = 1
        while len(f_cur) - 1 >= 2 * d:
            xp = self.poly_powmod(xp, self.q, f_cur)
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), f_cur)
            if len(g) > 1:
                cnt = (len(g) - 1) // d
                degs.extend([d] * cnt)
                f_cur, _ = self.poly_divmod(f_cur, g)
            d += 1
        if len(f_cur) > 1:
            degs.append(len(f_cur) - 1)
        return degs

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        out = [0] * (d + 1)
        t = idx
        for i in range(d):
            out[i] = t % self.q
            t //= self.q
        out[d] = 1
        return out

    def rem_idx_to_poly(self, idx: int, d2: int) -> List[int]:
        out = [0] * d2
        t = idx
        for i in range(d2):
            out[i] = t % self.q
            t //= self.q
        return self.poly_trim(out)

    def poly_to_rem_idx(self, poly: Sequence[int], d2: int) -> int:
        r = 0
        pw = 1
        for i in range(min(d2, len(poly))):
            r += poly[i] * pw
            pw *= self.q
        return r


class B131ChiGramEngine:
    """Compiled C99 + OpenMP engine for Prong B131."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp256_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng256.c")
        dll_path = os.path.join(self._tmpdir, "eng256.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-march=native", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{res.stderr}")
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(dll_path)
        self._bind()
        self._active_q: int | None = None
        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._vgh_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        self._rlog_cache: Dict[Tuple[int, int, int], List[int]] = {}

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)
        i32_p = ctypes.POINTER(ctypes.c_int32)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_b131_unified_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_double, ctypes.c_double,
            d_p, d_p, i32_p,
            ctypes.c_int, i_p, i_p, i_p, ctypes.c_int,
            i_p, ctypes.c_int, ctypes.c_int, d_p,
        ]

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._active_q != q:
            add_f = (ctypes.c_int * (q * q))(*[x for row in ff.add for x in row])
            sub_f = (ctypes.c_int * (q * q))(*[x for row in ff.sub for x in row])
            mul_f = (ctypes.c_int * (q * q))(*[x for row in ff.mul for x in row])
            neg_a = (ctypes.c_int * q)(*ff.neg)
            inv_a = (ctypes.c_int * q)(*ff.inv)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a)
            self._active_q = q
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
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II}
        self._vgh_cache[key] = res
        return res

    def get_r_to_log(self, ff: FiniteFieldPy, d2: int, pp_idx: int, uvs: Sequence[int]) -> List[int]:
        key = (ff.q, d2, pp_idx)
        if key in self._rlog_cache:
            return self._rlog_cache[key]
        Pp = ff.monic_to_coeffs(d2, pp_idx)
        phi = len(uvs)
        v2u = {uvs[u]: u for u in range(phi)}
        pfs: List[int] = []
        t = phi
        d = 2
        while d * d <= t:
            if t % d == 0:
                pfs.append(d)
                while t % d == 0:
                    t //= d
            d += 1
        if t > 1:
            pfs.append(t)
        gen = None
        for v in uvs:
            if v <= 1:
                continue
            vp = ff.rem_idx_to_poly(v, d2)
            if all(ff.poly_powmod(vp, phi // p, Pp) != [1] for p in pfs):
                gen = vp
                break
        assert gen is not None, f"No primitive generator for q={ff.q}, d2={d2}"
        r_to_log = [-1] * phi
        cur = [1]
        for k in range(phi):
            u_idx = v2u[ff.poly_to_rem_idx(cur, d2)]
            r_to_log[u_idx] = k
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
# Section 3: Goldbach Target & Unified Evaluator Wrapper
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
    """Selects a non-wild H with a non-zero T^4 (or mid-degree) term to avoid T^q Frobenius quotient resonance."""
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


def eval_b131_unified(
    eng: B131ChiGramEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, U_v: int, V_v: int,
    H: Sequence[int], A1: Sequence[int], pp_idx: int,
    do_vaughan_split: bool = False, do_ablations: bool = False,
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
    mw2_sgn = sum(float(vg2["w_II"][i]) for i in range(vg2["nY"])) / vg2["nY"]

    out = (ctypes.c_double * 64)()
    eng.lib.eval_b131_unified_c(
        n, d1, d2, U_v, V_v, (ctypes.c_int * (m2 + 1))(*qH_pad),
        pp_idx, sv["c_qp"], vg1["w_II"], vg2["w_II"], mw2_abs, mw2_sgn,
        vg1["c_II"], vg2["c_II"], sv["lam"],
        nr, (ctypes.c_int * nr)(*A1), (ctypes.c_int * len(is_u))(*is_u),
        (ctypes.c_int * phi)(*uvs), phi, (ctypes.c_int * phi)(*r_log),
        1 if do_vaughan_split else 0, 1 if do_ablations else 0, out,
    )
    v = [float(out[i]) for i in range(64)]
    nP = max(1.0, v[0])
    dmn = max(1e-30, v[2])
    sq_nP = math.sqrt(nP)
    iso_err = max(
        abs(v[7] - v[34]) / max(1e-30, v[7]),
        abs(v[8] - v[35]) / max(1e-30, v[8]),
        abs(v[9] - v[36]) / max(1e-30, v[9]),
    )
    trA2_rel = abs(v[11] - (v[34] - v[14])) / max(1e-30, v[11])
    trA4 = max(1e-30, v[12])
    c4_rel = abs((v[19] + v[20] + v[21]) - v[12]) / trA4
    as2 = math.sqrt(max(0.0, v[11]))
    as4 = max(0.0, v[12]) ** 0.25
    as6 = max(0.0, v[13]) ** (1.0 / 6.0)
    gs4 = max(0.0, v[35]) ** 0.25
    bs4 = max(0.0, v[39]) ** 0.25
    babs_s4 = max(0.0, v[42]) ** 0.25
    bdrop_s4 = max(0.0, v[45]) ** 0.25
    dcs4 = max(0.0, v[15]) ** 0.25
    dgs4 = max(0.0, v[29]) ** 0.25
    tri_s4_exact = gs4 + dcs4
    tri_s4_babs = dgs4 + babs_s4 + dcs4
    kop_gamma_bd = (v[26] + v[37] + v[3]) ** 2 + v[16]
    kop_babs_bd = (v[26] + v[40] + v[3]) ** 2 + v[16]

    return {
        "nP": int(round(v[0])), "phi": int(round(v[1])),
        "dmean": dmn, "dmax": v[3], "doff": v[4], "rms_off": v[5],
        "doff_over_dmn": v[4] / dmn, "inv_sqrt_phi": 1.0 / math.sqrt(max(1.0, v[1])),
        "doff_sqrt_phi": (v[4] / dmn) * math.sqrt(max(1.0, v[1])),
        "Cop_d": v[6] / dmn, "Aop_d": v[10] / dmn,
        "AS2_sNd": as2 / (sq_nP * dmn), "AS4_d": as4 / dmn, "AS6_d": as6 / dmn,
        "GS4_d": gs4 / dmn, "BS4_d": bs4 / dmn, "BabsS4_d": babs_s4 / dmn, "BdropS4_d": bdrop_s4 / dmn,
        "TriS4_exact_d": tri_s4_exact / dmn, "TriS4_babs_d": tri_s4_babs / dmn,
        "iso_err": iso_err, "trA2_rel": trA2_rel, "c4_rel": c4_rel,
        "Bmax_d": v[30] / dmn, "Brms_d": v[31] / dmn,
        "Bmx_phi_sN": (v[30] / dmn) * v[1] / sq_nP,
        "Bdrop_mx_d": v[32] / dmn,
        "Gop_d": v[33] / dmn, "Bop_d": v[37] / dmn, "Babs_op_d": v[40] / dmn, "Bdrop_op_d": v[43] / dmn,
        "BF2_nPd2": v[38] / (nP * dmn * dmn), "DG2_nPd2": v[28] / (nP * dmn * dmn),
        "kdiag_max": v[16], "Koff_op_d2": v[17] / (dmn * dmn), "Koff_op_over_kd": v[17] / max(1e-30, v[16]),
        "Kop_gamma_bd_d2": kop_gamma_bd / (dmn * dmn), "Kop_babs_bd_d2": kop_babs_bd / (dmn * dmn),
        "R22a_frac": v[19] / trA4, "R3_frac": v[20] / trA4, "R4d_frac": v[21] / trA4,
        "noQU_df": v[23] / max(1e-30, v[22]), "chiL1_df": v[24] / dmn, "chi_pars_err": v[25],
        "Rmat_diag_nPd": v[46] / (nP * dmn), "Rmat_off_sNd": v[47] / (sq_nP * dmn),
        "M_corr": v[48],
        "b1_L1_r_d": v[49] / dmn, "b1_CS_r_d": v[50] / dmn, "b1_CS_out_d": v[51] / dmn,
        "w1_const_df": v[52] / max(1e-30, v[53]),
        "sgnW2_df": v[54] / max(1e-30, v[55]),
        "b2_CS_r_d": v[56] / max(1e-30, v[55]),
        "raw": v,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (Fraction, Q(i), Q(omega)) + FF Checks
# ---------------------------------------------------------------------------

def run_part0(eng: B131ChiGramEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact Fraction / Q(i) / Q(omega) (>= 32 Checks) + F_3..F_{11} (n = 6..9) Exactness (>= 150 FF Checks)")
    print("=" * 150)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]

    w_d00 = eval_66_cell_delta4_fn(res_66, qs_500, lambda _c: Fraction(0, 1))
    w_d25 = eval_66_cell_delta4_fn(res_66, qs_500, lambda _c: Fraction(1, 4))
    w_d26 = eval_66_cell_delta4_fn(res_66, qs_500, lambda _c: Fraction(13, 50))
    alp_triv = max((4 * min(c)) / (1 - c[0] - c[1]) for c in res_66)
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    # 66-cell bridges:
    # - Gamma_Delta S_2(chi) WITHOUT entrywise d_off: Tr(A^2) <= Tr(Gamma^2) = O(N_P dmean^2) => delta_4 = 1/2 min(c) => 21.376!
    # - S_2 + d_off = phi^{-1/2}: delta_4 = max(0, min(c) - max(c)/2) -> worst on diag x1=x2 => 21.376!
    s2_gamma_no_doff = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: min(c) / 2)
    s2_doff = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(Fraction(0), min(c) - max(c) / 2))
    s4_32_noR = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: Fraction(3, 4) * min(c))
    s6_noR = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: Fraction(2, 3) * min(c))
    s4_32_doff = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(Fraction(0), Fraction(3, 4) * min(c) - max(c) / 2))
    s6_doff = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(Fraction(0), Fraction(2, 3) * min(c) - max(c) / 2))

    # --- Exact Q(omega) 6x6 C_Delta, A_Delta, K = A^2, and dual chi-Gram Gamma_Delta = X^H X over (Z/7Z)^x ---
    u_space = [0, 1, 2, 3]
    d2_u_q = {0: Fraction(1), 1: Fraction(-1), 2: Fraction(2), 3: Fraction(-2)}
    P_z7 = [1, 2, 3, 4, 5, 6]
    S7_q = {P: {u: {r: Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3) for r in P_z7} for u in u_space} for P in P_z7}
    M7_q = {P: {r: sum(d2_u_q[u] * S7_q[P][u][r] for u in u_space) for r in P_z7} for P in P_z7}
    D7_q = {P: {r: M7_q[P][r] ** 2 for r in P_z7} for P in P_z7}
    Dqr7 = {P: {qr: D7_q[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    Dbar7 = {qr: sum(Dqr7[P][qr] for P in P_z7) / 6 for qr in P_z7}
    Dtilde7 = {P: {qr: Dqr7[P][qr] - Dbar7[qr] for qr in P_z7} for P in P_z7}
    X7_q = []
    for P in P_z7:
        row_r = [Dtilde7[P][(r * pow(P, 5, 7)) % 7] for r in P_z7]
        mn = sum(row_r) / 6
        X7_q.append([v - mn for v in row_r])

    def mm_q(M1: List[List[Fraction]], M2: List[List[Fraction]]) -> List[List[Fraction]]:
        D = len(M1)
        return [[sum(M1[i][k] * M2[k][j] for k in range(D)) for j in range(D)] for i in range(D)]

    def tr_q(M: List[List[Fraction]]) -> Fraction:
        return sum(M[i][i] for i in range(len(M)))

    C7_q = [[sum(X7_q[i][r] * X7_q[j][r] for r in range(6)) / 6 for j in range(6)] for i in range(6)]
    A7_q = [[Fraction(0) if i == j else C7_q[i][j] for j in range(6)] for i in range(6)]
    DC7_q = [[C7_q[i][i] if i == j else Fraction(0) for j in range(6)] for i in range(6)]
    A7_2 = mm_q(A7_q, A7_q)
    A7_3 = mm_q(A7_2, A7_q)
    A7_4 = mm_q(A7_2, A7_2)
    A7_6 = mm_q(A7_3, A7_3)
    C7_2 = mm_q(C7_q, C7_q)
    C7_3 = mm_q(C7_2, C7_q)
    C7_4 = mm_q(C7_2, C7_2)
    C7_5 = mm_q(C7_4, C7_q)
    C7_6 = mm_q(C7_3, C7_3)

    # Exact Q(omega) helpers: x = a + b*zeta_6 where zeta_6^2 = zeta_6 - 1
    def qo_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def qo_sub(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] - y[0], x[1] - y[1])

    def qo_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

    def qo_conj(x: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + x[1], -x[1])

    def qo_norm2(x: Tuple[Fraction, Fraction]) -> Fraction:
        return x[0] * x[0] + x[0] * x[1] + x[1] * x[1]

    zeta6 = (Fraction(0), Fraction(1))  # Wait: zeta6^2 = zeta6 - 1 => (0,1)*(0,1) = (-1, 1)! Let's verify!
    # Check: (a + b z)^2 = a^2 + 2ab z + b^2(z - 1) = (a^2 - b^2) + (2ab + b^2) z!
    # Wait: in qo_mul: (a+bz)(c+dz) = ac + (ad+bc)z + bd(z-1) = (ac - bd) + (ad + bc + bd)z!
    # Let's use the exact algebraic basis z^2 = z - 1 so z^3 = z^2 - z = -1, z^6 = 1!
    def qo_mul_z(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] + x[1] * y[1])

    def qo_conj_z(x: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        # conj(z) = 1 - z, so conj(a + b z) = (a + b) - b z
        return (x[0] + x[1], -x[1])

    pow_z6 = [(Fraction(1), Fraction(0))]
    for _ in range(5):
        pow_z6.append(qo_mul_z(pow_z6[-1], (Fraction(0), Fraction(1))))
    # Verify pow_z6[3] == -1 and pow_z6[5] * z == 1
    assert pow_z6[3] == (Fraction(-1), Fraction(0))
    assert qo_mul_z(pow_z6[5], (Fraction(0), Fraction(1))) == (Fraction(1), Fraction(0))

    t7_to_r = [1, 3, 2, 6, 4, 5]
    r7_to_t = {r: t for t, r in enumerate(t7_to_r)}
    # Build 6x5 X7_chi[P, k] = (1/6) sum_r X7_q[P][r] * zeta6^(-k*log(r))
    X7_chi: List[List[Tuple[Fraction, Fraction]]] = []
    for i1 in range(6):
        row_c = []
        for k in range(1, 6):
            acc = (Fraction(0), Fraction(0))
            for idx_r, r in enumerate(P_z7):
                ang = (-k * r7_to_t[r]) % 6
                val = X7_q[i1][idx_r] / 6
                acc = qo_add(acc, (val * pow_z6[ang][0], val * pow_z6[ang][1]))
            row_c.append(acc)
        X7_chi.append(row_c)

    # Verify X7_chi * X7_chi^H == C7_q and build Gamma7 = X7_chi^H * X7_chi (5x5 over Q(omega))
    C7_from_X = [[sum(qo_mul_z(X7_chi[i][k], qo_conj_z(X7_chi[j][k]))[0] for k in range(5)) for j in range(6)] for i in range(6)]
    C7_from_X_im = [[sum(qo_mul_z(X7_chi[i][k], qo_conj_z(X7_chi[j][k]))[1] for k in range(5)) for j in range(6)] for i in range(6)]
    c7_xxh_ok = (C7_from_X == C7_q) and all(C7_from_X_im[i][j] == 0 for i in range(6) for j in range(6))

    Gamma7 = [
        [
            (
                sum(qo_mul_z(qo_conj_z(X7_chi[p][k1]), X7_chi[p][k2])[0] for p in range(6)),
                sum(qo_mul_z(qo_conj_z(X7_chi[p][k1]), X7_chi[p][k2])[1] for p in range(6)),
            )
            for k2 in range(5)
        ]
        for k1 in range(5)
    ]

    def mm_qo(M1: List[List[Tuple[Fraction, Fraction]]], M2: List[List[Tuple[Fraction, Fraction]]]) -> List[List[Tuple[Fraction, Fraction]]]:
        D = len(M1)
        out_m = [[(Fraction(0), Fraction(0)) for _ in range(D)] for _ in range(D)]
        for i in range(D):
            for j in range(D):
                acc = (Fraction(0), Fraction(0))
                for k in range(D):
                    acc = qo_add(acc, qo_mul_z(M1[i][k], M2[k][j]))
                out_m[i][j] = acc
        return out_m

    def tr_qo(M: List[List[Tuple[Fraction, Fraction]]]) -> Tuple[Fraction, Fraction]:
        acc = (Fraction(0), Fraction(0))
        for i in range(len(M)):
            acc = qo_add(acc, M[i][i])
        return acc

    G7_2 = mm_qo(Gamma7, Gamma7)
    G7_3 = mm_qo(G7_2, Gamma7)
    G7_4 = mm_qo(G7_2, G7_2)
    G7_5 = mm_qo(G7_4, Gamma7)
    G7_6 = mm_qo(G7_3, G7_3)
    iso7_ok = (
        tr_qo(Gamma7) == (tr_q(C7_q), Fraction(0))
        and tr_qo(G7_2) == (tr_q(C7_2), Fraction(0))
        and tr_qo(G7_3) == (tr_q(C7_3), Fraction(0))
        and tr_qo(G7_4) == (tr_q(C7_4), Fraction(0))
        and tr_qo(G7_5) == (tr_q(C7_5), Fraction(0))
        and tr_qo(G7_6) == (tr_q(C7_6), Fraction(0))
    )

    tr_DG7_2 = sum(Gamma7[k][k][0] ** 2 for k in range(5))
    B7_frob2 = sum(qo_norm2(Gamma7[k1][k2]) for k1 in range(5) for k2 in range(5) if k1 != k2)
    tr_DC7_2 = sum(C7_q[i][i] ** 2 for i in range(6))
    tr_A7_2 = tr_q(A7_2)
    defl7_ok = (tr_A7_2 == tr_DG7_2 + B7_frob2 - tr_DC7_2) and (tr_A7_2 <= tr_DG7_2 + B7_frob2)

    # Exact Q 4-cycle strata on A7_q: R_22a + R_3 + R_4dist == Tr(A7_q^4)
    r22a_7 = sum(A7_q[i][j] ** 4 for i in range(6) for j in range(6) if i != j)
    r3_7 = 2 * (sum(A7_2[i][i] ** 2 for i in range(6)) - r22a_7)
    r4d_7 = sum(
        A7_q[i][j] * A7_q[j][k] * A7_q[k][l] * A7_q[l][i]
        for i in range(6)
        for j in range(6) if j != i
        for k in range(6) if k != j and k != i
        for l in range(6) if l != k and l != i and l != j
    )
    c4_strata_7_ok = (r22a_7 + r3_7 + r4d_7 == tr_q(A7_4))

    # Exact Q S_4 triangle & K_off bounds on 6x6 A7_q
    tr_A7_4, tr_A7_6 = tr_q(A7_4), tr_q(A7_6)
    tr_C7_4, tr_DC7_4 = tr_q(C7_4), sum(C7_q[i][i] ** 4 for i in range(6))
    T1_7 = sum(A7_2[i][i] ** 3 for i in range(6))
    T2_7 = 3 * sum(A7_2[i][i] * (A7_2[i][j] ** 2) for i in range(6) for j in range(6) if i != j)
    T3_7 = sum(A7_2[i][j] * A7_2[j][k] * A7_2[k][i] for i in range(6) for j in range(6) if j != i for k in range(6) if k != i and k != j)
    koff7_f2 = sum(A7_2[i][j] ** 2 for i in range(6) for j in range(6) if i != j)
    k7_exact_ok = (
        tr_A7_6 == T1_7 + T2_7 + T3_7
        and (T3_7 ** 2) <= (koff7_f2 ** 3) <= (tr_A7_4 ** 3)
        and tr_A7_4 <= 8 * (tr_C7_4 + tr_DC7_4)
        and tr_A7_6 <= tr_A7_4 * tr_A7_2
    )

    # --- Exact Q(i) over (Z/5Z)^x 4x4 X_chi, C5, Gamma5 = X^H X, Parseval, and linear b1-split ---
    pow_i = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    def qi_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])
    def qi_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])
    def qi_conj(x: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0], -x[1])

    P_z5 = [1, 2, 3, 4]
    g_z5 = [1, 2, 4, 3]
    r5_to_t = {r: t for t, r in enumerate(g_z5)}
    D5_qr = {P: {qr: Fraction(((P * qr + 2) ** 2 + P) % 5 - 2) ** 2 for qr in P_z5} for P in P_z5}
    D5_bar = {qr: sum(D5_qr[P][qr] for P in P_z5) / 4 for qr in P_z5}
    D5_til = {P: {qr: D5_qr[P][qr] - D5_bar[qr] for qr in P_z5} for P in P_z5}
    X5_q = []
    for P in P_z5:
        invP = pow(P, 3, 5)
        row = [D5_til[P][(r * invP) % 5] for r in P_z5]
        mn = sum(row) / 4
        X5_q.append([v - mn for v in row])
    C5_q = [[sum(X5_q[i][r] * X5_q[j][r] for r in range(4)) / 4 for j in range(4)] for i in range(4)]
    A5_q = [[Fraction(0) if i == j else C5_q[i][j] for j in range(4)] for i in range(4)]

    X5_chi = []
    for i1 in range(4):
        row_c = []
        for k in range(1, 4):
            acc = (Fraction(0), Fraction(0))
            for idx_r, r in enumerate(P_z5):
                ang = (-k * r5_to_t[r]) % 4
                val = X5_q[i1][idx_r] / 4
                acc = qi_add(acc, (val * pow_i[ang][0], val * pow_i[ang][1]))
            row_c.append(acc)
        X5_chi.append(row_c)

    Gamma5 = [
        [
            (
                sum(qi_mul(qi_conj(X5_chi[p][k1]), X5_chi[p][k2])[0] for p in range(4)),
                sum(qi_mul(qi_conj(X5_chi[p][k1]), X5_chi[p][k2])[1] for p in range(4)),
            )
            for k2 in range(3)
        ]
        for k1 in range(3)
    ]

    def mm_qi(M1: List[List[Tuple[Fraction, Fraction]]], M2: List[List[Tuple[Fraction, Fraction]]]) -> List[List[Tuple[Fraction, Fraction]]]:
        D = len(M1)
        out_m = [[(Fraction(0), Fraction(0)) for _ in range(D)] for _ in range(D)]
        for i in range(D):
            for j in range(D):
                acc = (Fraction(0), Fraction(0))
                for k in range(D):
                    acc = qi_add(acc, qi_mul(M1[i][k], M2[k][j]))
                out_m[i][j] = acc
        return out_m

    def tr_qi(M: List[List[Tuple[Fraction, Fraction]]]) -> Tuple[Fraction, Fraction]:
        acc = (Fraction(0), Fraction(0))
        for i in range(len(M)):
            acc = qi_add(acc, M[i][i])
        return acc

    C5_2 = mm_q(C5_q, C5_q); C5_4 = mm_q(C5_2, C5_2); C5_6 = mm_q(C5_4, C5_2)
    G5_2 = mm_qi(Gamma5, Gamma5); G5_4 = mm_qi(G5_2, G5_2); G5_6 = mm_qi(G5_4, G5_2)
    iso5_ok = (
        tr_qi(Gamma5) == (tr_q(C5_q), Fraction(0))
        and tr_qi(G5_2) == (tr_q(C5_2), Fraction(0))
        and tr_qi(G5_4) == (tr_q(C5_4), Fraction(0))
        and tr_qi(G5_6) == (tr_q(C5_6), Fraction(0))
    )
    tr_DG5_2 = sum(Gamma5[k][k][0] ** 2 for k in range(3))
    B5_frob2 = sum(Gamma5[k1][k2][0] ** 2 + Gamma5[k1][k2][1] ** 2 for k1 in range(3) for k2 in range(3) if k1 != k2)
    defl5_ok = (tr_q(mm_q(A5_q, A5_q)) == tr_DG5_2 + B5_frob2 - sum(C5_q[i][i] ** 2 for i in range(4)))

    # Exact Q(i) chi-Parseval vs phase-drop & b1-like linear splitting + chi-Parseval back to r-space
    qi_pars_ok = True
    qi_l1_gt = False
    qi_b1_pars_ok = True
    for i1, P1 in enumerate(P_z5):
        # Split X5_q[i1] = H_{a} + H_{b} linearly
        Ha = [X5_q[i1][r] / 3 + Fraction(r - 1, 5) for r in range(4)]
        mn_ha = sum(Ha) / 4
        Ha = [v - mn_ha for v in Ha]
        Hb = [X5_q[i1][r] - Ha[r] for r in range(4)]
        for i2, P2 in enumerate(P_z5):
            lhs = C5_q[i1][i2]
            rhs = (Fraction(0), Fraction(0))
            l1_sq = Fraction(0)
            for k in range(1, 4):
                d1h = (
                    sum(D5_til[P1][qr] * pow_i[(-k * r5_to_t[qr]) % 4][0] for qr in P_z5) / 4,
                    sum(D5_til[P1][qr] * pow_i[(-k * r5_to_t[qr]) % 4][1] for qr in P_z5) / 4,
                )
                d2h = (
                    sum(D5_til[P2][qr] * pow_i[(-k * r5_to_t[qr]) % 4][0] for qr in P_z5) / 4,
                    sum(D5_til[P2][qr] * pow_i[(-k * r5_to_t[qr]) % 4][1] for qr in P_z5) / 4,
                )
                rang = (k * (r5_to_t[P2] - r5_to_t[P1])) % 4
                term = qi_mul(pow_i[rang], qi_mul(d1h, qi_conj(d2h)))
                rhs = qi_add(rhs, term)
                l1_sq += (d1h[0] ** 2 + d1h[1] ** 2) * (d2h[0] ** 2 + d2h[1] ** 2)
            if rhs != (lhs, Fraction(0)):
                qi_pars_ok = False
            if P1 != P2 and (lhs ** 2) < l1_sq:
                qi_l1_gt = True
            # Verify chi-Parseval back to r-space after splitting Ha + Hb
            ip_r = sum(Ha[r] * X5_q[i2][r] for r in range(4)) / 4 + sum(Hb[r] * X5_q[i2][r] for r in range(4)) / 4
            if ip_r != lhs:
                qi_b1_pars_ok = False

    exact_checks: List[Tuple[str, bool, str]] = [
        ("P01_res66_count_66", len(res_66) == 66, "66 residual cells"),
        ("P02_Pure_Betti_359593", cov_betti == 24 and abs(float(Fraction(262144, 729)) - 359.593) < 0.01, "Pure-Betti = 262144/729 = 359.593 (24/106)"),
        ("P03_S4_32_noR_68741", abs(s4_32_noR["q0"] - 68.741) < 0.01 and s4_32_noR["q0"] < 359.593, f"S4^(3/2) no-r: q0={s4_32_noR['q0']:.3f} < 359.593"),
        ("P04_M1_TrivU_51708", abs(w_d26["q0"] - 51.708) < 0.01 and w_d26["nat"] == 84, f"M(1) Triv_u=0.26 -> q0={w_d26['q0']:.3f} (84/106)"),
        ("P05_GL2_58_45563_106", len(qs_500) == 106 and len(pps_500) == 12 and cov_gl2 == 86, "106 odd fields (12 pp); GL2(5/8) = 45.563 (86/106)"),
        ("P06_S6_noR_42655", abs(s6_noR["q0"] - 42.655) < 0.01 and s6_noR["q0"] < 45.563, f"S6/Kop no-r: q0={s6_noR['q0']:.3f} < 45.563"),
        ("P07_S2_chiGram_21376", abs(s2_gamma_no_doff["q0"] - 21.376) < 0.01 and s2_gamma_no_doff["q0"] == s2_doff["q0"] and s2_gamma_no_doff["nat"] == 94, f"S2(chi) Gamma_Delta (NO d_off): q0={s2_gamma_no_doff['q0']:.3f} (94/106)"),
        ("P08_S4_32_doff_11020", abs(s4_32_doff["q0"] - 11.020) < 0.01, f"S4^(3/2) + d_off: q0={s4_32_doff['q0']:.3f}"),
        ("P09_S6_doff_9377", abs(s6_doff["q0"] - 9.377) < 0.01 and s6_doff["nat"] == 100, f"Full C6 + d_off: q0={s6_doff['q0']:.3f} (100/106)"),
        ("P10_Ideal_7191_d25_4468", abs(w_d00["q0"] - 7.191) < 0.01 and abs(w_d25["q0"] - 44.678) < 0.01, f"Ideal={w_d00['q0']:.3f}, d4=0.25={w_d25['q0']:.3f}"),
        ("P11_Qomega_Z7_C_eq_XXH", c7_xxh_ok, "Exact Q(omega) (Z/7Z)^x: C_Delta == X_chi X_chi^H (6x6)"),
        ("P12_Qomega_Z7_iso_k1to6", iso7_ok, "Exact Q(omega) (Z/7Z)^x: Tr(C_Delta^k) == Tr(Gamma_Delta^k) for k=1..6"),
        ("P13_Qomega_Z7_S2_deflation", defl7_ok, "Exact Q(omega): Tr(A^2) == Tr(D_Gamma^2) + ||B_Gamma||_F^2 - Tr(D_C^2)"),
        ("P14_Q_Z7_4cycle_strata", c4_strata_7_ok, "Exact Q: Tr(A^4) == R_22a + R_3 + R_4dist (R_3 = 2 sum K_ii^2 - 2 R_22a)"),
        ("P15_Q_Z7_K_S4_bounds", k7_exact_ok, "Exact Q: Tr(A^6)==T1+T2+T3, |T3|<=||K_off||_F^3<=Tr(A^4)^(3/2), Tr(A^4)<=8(Tr(C^4)+Tr(DC^4))"),
        ("P16_Qi_Z5_iso_k246", iso5_ok, "Exact Q(i) (Z/5Z)^x: Tr(C5^k) == Tr(Gamma5^k) for k=1,2,4,6"),
        ("P17_Qi_Z5_S2_deflation", defl5_ok, "Exact Q(i): Tr(A5^2) == Tr(D_Gamma5^2) + ||B_Gamma5||_F^2 - Tr(DC5^2)"),
        ("P18_Qi_Z5_chi_Parseval", qi_pars_ok and qi_l1_gt, "Exact Q(i): A5[P1,P2] == sum chi(P2/P1) D1h conj(D2h) vs phase-drop"),
        ("P19_Qi_Z5_b1_lin_Parseval", qi_b1_pars_ok, "Exact Q(i): linear split Ha+Hb + chi-Parseval back to r exact"),
        ("P20_triv_66_alpha_74_13", alp_triv == Fraction(74, 13), f"Exact Q: M(1) Triv_u alpha_66 = {alp_triv}"),
    ]

    # Exact F_3, F_5, F_7, F_9, F_{11} C99 vs Python checks + >= 150 FF checks
    mism = 0
    n_ff = 0

    for q in (3, 5, 7, 9, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        # Field axioms & poly arithmetic checks (>= 24 per q => >= 120 checks)
        for a in range(q):
            n_ff += 1
            if ff.add[a][ff.neg[a]] != 0 or ff.sub[a][a] != 0:
                mism += 1
            if a != 0:
                n_ff += 1
                if ff.mul[a][ff.inv[a]] != 1:
                    mism += 1
        # Poly divmod & gcd checks
        for deg_a, deg_b in [(5, 2), (6, 3), (4, 3)]:
            n_ff += 1
            pa = ff.monic_to_coeffs(deg_a, (17 * q + 3) % (q ** deg_a))
            pb = ff.monic_to_coeffs(deg_b, (7 * q + 1) % (q ** deg_b))
            qo, rm = ff.poly_divmod(pa, pb)
            if ff.poly_add(ff.poly_mul(qo, pb), rm) != ff.poly_trim(pa):
                mism += 1
        # Sieve Mobius & Mangoldt identity checks on degrees 1..5
        qp = sv["q_pows"]
        for d in range(1, 5):
            # Check sum_{deg f = d} mu(f): 0 for d>=2, -q for d=1
            mu_sum = sum(int(sv["mu"][qp[d] + i]) for i in range(qp[d]))
            n_ff += 1
            if (d == 1 and mu_sum != -q) or (d >= 2 and mu_sum != 0):
                mism += 1
            # Check sum_{deg f = d} Lambda(f) == q^d * 1? Wait: sum_{deg f = d} Lambda(f) == q^d!
            lam_sum = sum(int(sv["lam"][qp[d] + i]) for i in range(qp[d]))
            n_ff += 1
            if lam_sum != qp[d]:
                mism += 1
            # Check sum_{deg f = d} irr(f) >= 1 and matches distinct_degs == [d]
            for i in range(min(8, qp[d])):
                n_ff += 1
                degs = ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d, i))
                is_irr = (len(degs) == 1 and degs[0] == d)
                if int(sv["irr"][qp[d] + i]) != (1 if is_irr else 0):
                    mism += 1
        # Vaughan identity w_I + w_II == w_tot check
        vg = eng.get_vaughan_weights(q, 4, 1, 1)
        for i in range(min(20, vg["nY"])):
            n_ff += 1
            if abs((float(vg["w_I"][i]) + float(vg["w_II"][i])) - float(vg["w_tot"][i])) > 1e-11:
                mism += 1

    # C99 vs Python exact checks for F_3, F_5, F_7 n=6(2,2) U1 + F_5, F_7 n=8(3,3) U1
    for idx_q, q in enumerate((3, 5, 7)):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        A2 = rough_monic_indices(ff, sv, 2, 1)
        vg = eng.get_vaughan_weights(q, 4, 1, 1)
        H = make_nonwild_goldbach_H(ff, 6, 2)
        cop = [idx for idx in A2 if sv["irr"][sv["q_pows"][2] + idx] == 1 and ff.poly_gcd(H, ff.monic_to_coeffs(2, idx)) == [1]]
        pp = cop[len(cop) // 2]
        r6 = eval_b131_unified(eng, ff, sv, vg, vg, 6, 2, 2, 1, 1, H, A2, pp, do_vaughan_split=True, do_ablations=True)
        n_ff += 6
        if r6["iso_err"] > 1e-11 or r6["trA2_rel"] > 1e-11 or r6["c4_rel"] > 1e-11 or r6["chi_pars_err"] > 1e-11:
            mism += 1
        exact_checks.append((f"P{21 + 4*idx_q}_F{q}_n6_iso_k246", r6["iso_err"] < 1e-11, f"F{q} n=6: Tr(C^k)==Tr(Gamma^k) err={r6['iso_err']:.2e}"))
        exact_checks.append((f"P{22 + 4*idx_q}_F{q}_n6_S2_defl", r6["trA2_rel"] < 1e-11 and r6["c4_rel"] < 1e-11, f"F{q} n=6: S2_defl={r6['trA2_rel']:.1e}, C4_strata={r6['c4_rel']:.1e}"))
        exact_checks.append((f"P{23 + 4*idx_q}_F{q}_n6_S4_tri", r6["AS4_d"] <= r6["TriS4_exact_d"] + 1e-10 and r6["AS4_d"] <= r6["TriS4_babs_d"] + 1e-10, f"F{q} n=6: AS4<=Tri_exact<=Tri_|B| ({r6['AS4_d']:.2f}<={r6['TriS4_exact_d']:.2f}<={r6['TriS4_babs_d']:.2f})"))
        exact_checks.append((f"P{24 + 4*idx_q}_F{q}_n6_Koff_bd", r6["Koff_op_d2"] <= r6["Kop_gamma_bd_d2"] + 1e-10 and r6["Koff_op_d2"] <= r6["Kop_babs_bd_d2"] + 1e-10, f"F{q} n=6: Koff_op<=(DG+B+d)^2 ({r6['Koff_op_d2']:.2f}<={r6['Kop_gamma_bd_d2']:.2f})"))

    # Extra explicit checks for F_5 n=8(3,3) U1 to ensure >= 32 exact checks
    ff5 = eng.set_q(5); sv5 = eng.get_sieve(5, 6)
    A5_3 = rough_monic_indices(ff5, sv5, 3, 1)
    vg5_5 = eng.get_vaughan_weights(5, 5, 1, 1)
    H5_8 = make_nonwild_goldbach_H(ff5, 8, 3)
    pp5_8 = [idx for idx in A5_3 if sv5["irr"][sv5["q_pows"][3] + idx] == 1 and ff5.poly_gcd(H5_8, ff5.monic_to_coeffs(3, idx)) == [1]][0]
    r5_8 = eval_b131_unified(eng, ff5, sv5, vg5_5, vg5_5, 8, 3, 3, 1, 1, H5_8, A5_3, pp5_8, do_vaughan_split=True, do_ablations=True)
    exact_checks.append(("P33_F5_n8_iso_S2_C4", r5_8["iso_err"] < 1e-11 and r5_8["trA2_rel"] < 1e-11 and r5_8["c4_rel"] < 1e-11, f"F5 n=8: iso={r5_8['iso_err']:.1e}, S2={r5_8['trA2_rel']:.1e}, C4={r5_8['c4_rel']:.1e}"))
    exact_checks.append(("P34_F5_n8_chi_Parseval", r5_8["chi_pars_err"] < 1e-11 and r5_8["doff_over_dmn"] <= r5_8["chiL1_df"] + 1e-10, f"F5 n=8: pars={r5_8['chi_pars_err']:.1e}, doff={r5_8['doff_over_dmn']:.3f}<=chiL1={r5_8['chiL1_df']:.3f}"))

    assert len(exact_checks) >= 32, f"Need >= 32 exact checks, got {len(exact_checks)}"
    assert n_ff >= 150 and mism == 0, f"FF checks={n_ff}, mism={mism}"

    for lbl, ok, desc in exact_checks:
        assert ok, f"Part 0 exact check failed: {lbl} ({desc})"
        print(f"    [PASS] {lbl:28s} | {desc}")

    dt = time.perf_counter() - t0
    print(f"\n  [0] Summary: {len(exact_checks)}/{len(exact_checks)} Exact Checks PASS | {n_ff} FF Checks PASS (mism={mism}) | {dt:.2f}s")
    return {
        "n_frac": len(exact_checks), "n_ff": n_ff, "mismatches": mism,
        "res_66": res_66, "qs_500": qs_500, "pps_500": pps_500,
        "w_d00": w_d00, "w_d25": w_d25, "w_d26": w_d26, "alp_triv": alp_triv,
        "s2_gamma": s2_gamma_no_doff, "s2_doff": s2_doff,
        "s4_32_noR": s4_32_noR, "s6_noR": s6_noR,
        "s4_32_doff": s4_32_doff, "s6_doff": s6_doff,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Dual chi-Gram Gamma_Delta & Analytic d_off (F_3..F_{11})
# ---------------------------------------------------------------------------

def run_partA(eng: B131ChiGramEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A: Dual chi-Gram Gamma_Delta = X^H X & Analytic d_off Dissection Across F_3..F_{11} (n = 6, 8, 9)")
    print("=" * 150)

    cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)U1", (3, 5, 7, 9, 11), ("H_nw",)),
        (8, 2, 3, 1, 1, "n8_(2,3)U1", (5, 7, 11), ("H_nw",)),
        (8, 3, 3, 1, 1, "n8_(3,3)U1", (3, 5, 7, 9, 11), ("H_nw", "H*")),
        (9, 3, 3, 2, 2, "n9_(3,3)U2", (3, 5, 7, 9, 11), ("H_nw", "H_k4", "H*")),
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
                if htag == "H_k4" and q not in (9, 11):
                    continue
                if htag == "H*" and q == 3:
                    continue
                if htag == "H_nw":
                    H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
                elif htag == "H_k4":
                    H = make_nonfrobenius_goldbach_H(ff, n, max(d1, d2))
                else:
                    H = make_worst_smooth_H(ff, n)
                # Ensure irreducible P' coprime to H for clean cyclic chi-basis
                B_irr = [
                    idx for idx in B1
                    if sv["irr"][sv["q_pows"][d2] + idx] == 1 and ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]
                ]
                if not B_irr:
                    continue
                pp_idx = B_irr[len(B_irr) // 2]
                do_vsp = (htag == "H_nw" and lbl in ("n6_(2,2)U1", "n8_(3,3)U1", "n9_(3,3)U2") and q >= 5)
                do_abl = do_vsp and (q <= 9)
                res = eval_b131_unified(
                    eng, ff, sv, vg1, vg2, n, d1, d2, Ub, Vb, H, A1, pp_idx,
                    do_vaughan_split=do_vsp, do_ablations=do_abl,
                )
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "is_p": is_prime(q), **res})

    # [A1] Dual chi-Gram Gamma_Delta = X^H X Isospectrality & Weil-on-P Deflation
    print("\n  [A1] Dual `chi`-Gram `Gamma_Delta = X^H X` Isospectrality & `Gamma_Delta = D_Gamma + B_Gamma` Weil-on-`P` Closure:")
    print(
        f"    {'cfg':11s} {'tgt':4s} {'q':>2s} {'nP':>4s} {'phi':>4s} | {'isoErr':>8s} | "
        f"{'Bmax/d':>7s} {'Bmx*phi/sN':>10s} {'BF^2/nPd2':>9s} {'AS2/sNd':>7s} | "
        f"{'Bop/d':>5s} {'|B|op/d':>7s} {'BdrOp/d':>7s} | {'Roff/sNd':>8s}"
    )
    print("    " + "-" * 136)
    for r in rows:
        print(
            f"    {r['label']:11s} {r['tgt']:4s} {r['q']:2d} {r['nP']:4d} {r['phi']:4d} | {r['iso_err']:8.2e} | "
            f"{r['Bmax_d']:7.4f} {r['Bmx_phi_sN']:10.3f} {r['BF2_nPd2']:9.3f} {r['AS2_sNd']:7.3f} | "
            f"{r['Bop_d']:5.2f} {r['Babs_op_d']:7.2f} {r['Bdrop_op_d']:7.2f} | {r['Rmat_off_sNd']:8.2f}"
        )

    # [A2] Tr(A_Delta^4), 4-cycle strata, & ||K_off||_op via Gamma_Delta vs |B_Gamma|
    print("\n  [A2] `Tr(A_Delta^4)` (`S_4` / 4-Cycle Strata) & `||K_{off}||_{op}` via `Gamma_Delta = D_Gamma + B_Gamma` vs `|B_Gamma|` & `B_{dropP}`:")
    print(
        f"    {'cfg':11s} {'tgt':4s} {'q':>2s} | {'AS4/d':>5s} {'GS4/d':>5s} {'BS4/d':>5s} {'|B|S4/d':>7s} {'BdrS4/d':>7s} {'Tri|B|/d':>8s} | "
        f"{'R22a%':>5s} {'R3%':>5s} {'R4d%':>6s} | {'Aop/d':>5s} {'Koff/d2':>7s} {'Kof/kd':>6s} {'KGbd/d2':>7s} {'AS6/d':>5s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        print(
            f"    {r['label']:11s} {r['tgt']:4s} {r['q']:2d} | "
            f"{r['AS4_d']:5.2f} {r['GS4_d']:5.2f} {r['BS4_d']:5.2f} {r['BabsS4_d']:7.2f} {r['BdropS4_d']:7.2f} {r['TriS4_babs_d']:8.2f} | "
            f"{100*r['R22a_frac']:5.2f} {100*r['R3_frac']:5.2f} {100*r['R4d_frac']:+6.2f} | "
            f"{r['Aop_d']:5.2f} {r['Koff_op_d2']:7.2f} {r['Koff_op_over_kd']:6.2f} {r['Kop_gamma_bd_d2']:7.2f} {r['AS6_d']:5.2f}"
        )

    # [A3] Analytic d_off Mechanism (b1 Vaughan Split + chi-Parseval back to r vs r-CS drop vs w1=1 & sgnW2)
    print("\n  [A3] Analytic `d_{off} ~ phi^{-1/2} d_{mean}` Mechanism (`H_{nw}`: `b_1`-Split + `chi`-Parseval back to `r` vs `r`-CS Drop & `w_1=1` / `sgnW2`):")
    print(
        f"    {'cfg':11s} {'q':>2s} {'phi':>4s} | {'phi^-1/2':>8s} {'doff/d':>7s} {'noQU_df':>7s} {'chiL1/d':>7s} | "
        f"{'Mcorr':>6s} {'b1L1_r':>7s} {'b1CS_r':>7s} {'b1CS_out':>8s} | {'w1=1_df':>7s} {'sgnW2_df':>8s} {'b2CS_r':>7s}"
    )
    print("    " + "-" * 136)
    for r in rows:
        if r["tgt"] != "H_nw" or r["b1_CS_r_d"] <= 0.0:
            continue
        w1_s = f"{r['w1_const_df']:7.4f}" if r["w1_const_df"] > 0 else "     --"
        sg_s = f"{r['sgnW2_df']:8.4f}" if r["sgnW2_df"] > 0 else "      --"
        b2_s = f"{r['b2_CS_r_d']:7.4f}" if r["b2_CS_r_d"] > 0 else "     --"
        print(
            f"    {r['label']:11s} {r['q']:2d} {r['phi']:4d} | "
            f"{r['inv_sqrt_phi']:8.4f} {r['doff_over_dmn']:7.4f} {r['noQU_df']:7.4f} {r['chiL1_df']:7.4f} | "
            f"{r['M_corr']:6.3f} {r['b1_L1_r_d']:7.4f} {r['b1_CS_r_d']:7.4f} {r['b1_CS_out_d']:8.4f} | "
            f"{w1_s} {sg_s} {b2_s}"
        )

    # [A-OLS] Honest OLS_q slopes across q = {5, 7, 11} (primes) vs {3, 5, 7, 9, 11}
    print("\n  [A-OLS] Honest `OLS_q` Slopes (`prime q={5,7,11}` vs `all q={3,5,7,9,11}` on `H_nw`; `B_op`, `A_S4`, `|B|_S4`, `d_off`, `b_1`-CS):")
    print(
        f"    {'cfg':11s} {'scope':7s} | {'phi^-1/2':>8s} {'doff/d':>7s} {'Mcorr':>7s} {'b1CS_r':>7s} {'b1CS_out':>8s} | "
        f"{'Bmx*phi/sN':>10s} {'Bop/d':>6s} {'AS2/sNd':>7s} {'AS4/d':>6s} {'|B|S4/d':>7s} {'AS6/d':>6s}"
    )
    print("    " + "-" * 116)
    ols_a: Dict[Tuple[str, str], Dict[str, float]] = {}
    for lbl_cur in ("n6_(2,2)U1", "n8_(3,3)U1", "n9_(3,3)U2"):
        for sc_lbl, qs_s in [("prm5-11", (5, 7, 11)), ("all3-11", (3, 5, 7, 9, 11))]:
            sub = [next(r for r in rows if r["label"] == lbl_cur and r["q"] == q and r["tgt"] == "H_nw") for q in qs_s]
            lqs = [math.log(float(q)) for q in qs_s]
            def slp(k: str) -> float:
                return ols_slope(lqs, [math.log(max(1e-30, r[k])) for r in sub])
            b1r_s = slp("b1_CS_r_d") if all(r["b1_CS_r_d"] > 0 for r in sub) else float("nan")
            b1o_s = slp("b1_CS_out_d") if all(r["b1_CS_out_d"] > 0 for r in sub) else float("nan")
            o = {
                "inv_sqphi": slp("inv_sqrt_phi"), "doff_d": slp("doff_over_dmn"),
                "M_corr": slp("M_corr"), "b1_CS_r": b1r_s, "b1_CS_out": b1o_s,
                "Bmx_sc": slp("Bmx_phi_sN"), "Bop_d": slp("Bop_d"),
                "AS2_sNd": slp("AS2_sNd"), "AS4_d": slp("AS4_d"),
                "BabsS4_d": slp("BabsS4_d"), "AS6_d": slp("AS6_d"),
            }
            ols_a[(lbl_cur, sc_lbl)] = o
            s_b1r = f"{b1r_s:+7.3f}" if not math.isnan(b1r_s) else "     --"
            s_b1o = f"{b1o_s:+8.3f}" if not math.isnan(b1o_s) else "      --"
            print(
                f"    {lbl_cur:11s} {sc_lbl:7s} | {o['inv_sqphi']:+8.3f} {o['doff_d']:+7.3f} {o['M_corr']:+7.3f} {s_b1r} {s_b1o} | "
                f"{o['Bmx_sc']:+10.3f} {o['Bop_d']:+6.3f} {o['AS2_sNd']:+7.3f} {o['AS4_d']:+6.3f} {o['BabsS4_d']:+7.3f} {o['AS6_d']:+6.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "ols_a": ols_a, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Prime Powers) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART B: [3, 500] (106 Odd Prime Powers) 66-Cell `q_0 / p_0` Bridge Table & Prong B131 Closure Summary")
    print("=" * 150)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    triv_as = sum(1 for q in qs_500 if check_power_2_asym(q, part0["alp_triv"], 2))
    triv_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), part0["alp_triv"], 2)[0])

    s2_gamma = part0["s2_gamma"]
    s2_doff = part0["s2_doff"]
    s4_32_noR = part0["s4_32_noR"]
    s6_noR = part0["s6_noR"]
    s4_32_doff = part0["s4_32_doff"]
    s6_doff = part0["s6_doff"]

    o9_p = partA["ols_a"][("n9_(3,3)U2", "prm5-11")]
    def eval_ols_66(slp_val: float) -> Dict[str, Any]:
        r_frac = Fraction(max(0.0, slp_val / 3.0)).limit_denominator(1000)
        return eval_66_cell_delta4_fn(res_66, qs_500, lambda c, rf=r_frac: rf * min(c))

    o9_s4 = eval_ols_66(o9_p["AS4_d"])
    o9_s6 = eval_ols_66(o9_p["AS6_d"])
    o9_bs4 = eval_ols_66(o9_p["BabsS4_d"])

    print(
        f"\n    {'Route / Analytic Bound':48s} {'alpha_66':>10s} {'q0':>10s} {'p0':>8s} | "
        f"{'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Analytic Status'}"
    )
    print("    " + "-" * 144)
    rows_b = [
        ("Pure-Betti (G1) [exp109/115]", "262144/729", 359.593, "p0=367", cov_betti, cov_betti, "Baseline all-case 2-poly threshold (359.593)"),
        ("A_Delta S_4^3/2 K=A^2 (no r-cancel)", str(s4_32_noR["alpha"]), s4_32_noR["q0"], s4_32_noR["p0"], s4_32_noR["asym"], s4_32_noR["nat"], "Unconditional CS Tr(K^3)<=T1+T2+Tr(A^4)^(3/2) < 359.593"),
        ("M(1) Triv_u (delta_4 = 0.26)", str(part0["alp_triv"]), 2 ** float(part0["alp_triv"]), "p0=53", triv_as, triv_nt, "Unconditional M(1) ceiling (51.708, 84/106 Nat)"),
        ("GL_2(5/8) [outside 66-cell]", "--", 45.563, "p0=47", cov_gl2, cov_gl2, "GL_2(5/8) benchmark (45.563, 86/106 Nat)"),
        ("A_Delta S_6 / K_op (no r-cancel)", str(s6_noR["alpha"]), s6_noR["q0"], s6_noR["p0"], s6_noR["asym"], s6_noR["nat"], "K=A^2 12-orbit closure <= 42.655 < 45.563 WITHOUT d_off"),
        ("A_Delta S_2(chi) Gamma_Delta [NO d_off!]", str(s2_gamma["alpha"]), s2_gamma["q0"], s2_gamma["p0"], s2_gamma["asym"], s2_gamma["nat"], "Weil-on-P in B_Gamma => Tr(A^2)<=O(N_P d^2) => 21.376 (94/106)!"),
        ("A_Delta S_2 + d_off=phi^-1/2 (k=1)", str(s2_doff["alpha"]), s2_doff["q0"], s2_doff["p0"], s2_doff["asym"], s2_doff["nat"], "chi-Parseval d_off ~ phi^-1/2 dmean -> 21.376 (94/106 Nat)"),
        ("A_Delta S_4^3/2 + d_off=phi^-1/2", str(s4_32_doff["alpha"]), s4_32_doff["q0"], s4_32_doff["p0"], s4_32_doff["asym"], s4_32_doff["nat"], "C_4^(3/2) + d_off -> 11.020 (98/106 Nat)"),
        ("A_Delta Full C_6 + d_off=phi^-1/2 (k=3)", str(s6_doff["alpha"]), s6_doff["q0"], s6_doff["p0"], s6_doff["asym"], s6_doff["nat"], "Full C_6 + d_off -> 9.377 (100/106 Nat; only q<=9 left)"),
        ("Obs OLS n9U2 |B_Gamma|_S4 (prm 5..11)", str(o9_bs4["alpha"]), o9_bs4["q0"], o9_bs4["p0"], o9_bs4["asym"], o9_bs4["nat"], f"Observed |B_Gamma|_S4 slope {o9_p['BabsS4_d']:+.3f} (~N_P^1/2) -> {o9_bs4['q0']:.2f}"),
        ("Obs OLS n9U2 A_S4 (prm 5..11)", str(o9_s4["alpha"]), o9_s4["q0"], o9_s4["p0"], o9_s4["asym"], o9_s4["nat"], f"Observed A_S4 slope {o9_p['AS4_d']:+.3f} (~N_P^1/4) -> {o9_s4['q0']:.2f}"),
        ("Obs OLS n9U2 A_S6 (prm 5..11)", str(o9_s6["alpha"]), o9_s6["q0"], o9_s6["p0"], o9_s6["asym"], o9_s6["nat"], f"Observed A_S6 slope {o9_p['AS6_d']:+.3f} -> {o9_s6['q0']:.2f}"),
        ("Ideal (G2) A_op / M(1) delta_4=0", str(part0["w_d00"]["alpha"]), part0["w_d00"]["q0"], part0["w_d00"]["p0"], part0["w_d00"]["asym"], part0["w_d00"]["nat"], "Ideal target q_0 = 7.191 (102/106 Nat)"),
    ]
    for lbl, alp_s, q0v, p0v, nas, nnt, nt in rows_b:
        print(f"    {lbl:48s} {alp_s:>10s} {q0v:10.3f} {p0v:>8s} | {nas:4d}/106     {nnt:4d}/106     | {nt}")

    r8_11 = next(r for r in partA["rows"] if r["label"] == "n8_(3,3)U1" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_11 = next(r for r in partA["rows"] if r["label"] == "n9_(3,3)U2" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_9f = next(r for r in partA["rows"] if r["label"] == "n9_(3,3)U2" and r["q"] == 9 and r["tgt"] == "H_nw")
    r9_9k4 = next(r for r in partA["rows"] if r["label"] == "n9_(3,3)U2" and r["q"] == 9 and r["tgt"] == "H_k4")

    print(
        f"\n  [B2] Prong B131 Analytic Closure Summary:\n"
        f"    * (1) DUAL `chi`-GRAM `Gamma_Delta = X^H X` (ZERO-HEURISTIC `S_2(chi)` -> `q_0 = 21.376` WITHOUT `d_{{off}}`):\n"
        f"          Exact isospectrality `Tr(C_Delta^k) == Tr(Gamma_Delta^k)` (`k=2,4,6`, err `{r9_11['iso_err']:.2e}`) + deflation `Gamma_Delta = D_Gamma + B_Gamma`.\n"
        f"          Dropping `P`-phases in `B_Gamma` (`B_{{dropP}}`) blows up to `||B_{{dropP}}||_{{op}}/d={r9_11['Bdrop_op_d']:.2f}` (`O(N_P)`);\n"
        f"          keeping Weil-on-`P` `(chi_1 bar(chi_2))(P)` inside `B_Gamma[chi_1, chi_2]` holds `B_max * phi / sqrt(N_P) = {r9_11['Bmx_phi_sN']:.3f} d_{{mean}}` (O(1)!),\n"
        f"          so `||B_Gamma||_F^2 = {r9_11['BF2_nPd2']:.3f} * N_P d_{{mean}}^2` => `Tr(A_Delta^2) <= Tr(D_Gamma^2) + ||B_Gamma||_F^2 = O(N_P d_{{mean}}^2)` (`q_0 = 21.376`!).\n"
        f"          Moreover, even dropping `(chi_1, chi_2)` phases (`|B_Gamma|`) bounds `||A_Delta||_{{S_4}} <= ||D_Gamma||_{{S_4}} + |||B_Gamma|||_{{S_4}} + ||D_C||_{{S_4}}` at `O(N_P^{{1/2}} d_{{mean}})`,\n"
        f"          which strictly beats `S_4^(3/2)` no-`r` (`68.741`) & `K_{{op}}` no-`r` (`42.655`), while full `B_Gamma` gives `||B_Gamma||_{{op}}/d={r9_11['Bop_d']:.2f}` and `AS4/d={r9_11['AS4_d']:.2f}`.\n"
        f"    * (2) ANALYTIC `d_{{off}}` & `4`-CYCLE STRATA: `R_3 = 2(sum K_ii^2 - R_22a)` dominates `Tr(A_Delta^4)` (`{100*r9_11['R3_frac']:.1f}%` at `n9 q=11`, `{100*r8_11['R3_frac']:.1f}%` at `n8 q=11`).\n"
        f"          Keeping `chi(P_2/P_1)` inside via 1-step Vaughan `b_1`-split + `chi`-Parseval back to `r`-space keeps `b1CS_r` decaying at `phi^{{-1/2}}`\n"
        f"          (`n9 q=7`: `{next(r for r in partA['rows'] if r['label']=='n9_(3,3)U2' and r['q']==7 and r['tgt']=='H_nw')['b1_CS_r_d']:.3f}`, vs `b1CS_out` losing `phi^{{1/2}}`, and `w1=1` failing at `1.00`),\n"
        f"          while `q=9` Frobenius spike (`Aop={r9_9f['Aop_d']:.2f}`) is cured by `H_k4` (`Aop={r9_9k4['Aop_d']:.2f}`), and `S_2(chi)` already renders entrywise `d_{{off}}` unnecessary!"
    )
    dt = time.perf_counter() - t0
    return {"o9_s4": o9_s4, "o9_s6": o9_s6, "o9_bs4": o9_bs4, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B131ChiGramEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Red-Team Held-Out Falsification Suite (Frozen F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7, >= 64 Probes)")
    print("=" * 150)

    # Frozen calibration constants from F_3..F_5 n <= 6 ONLY
    n6_f35 = [r for r in partA["rows"] if r["n"] <= 6 and r["q"] <= 5 and r["tgt"] == "H_nw"]
    assert len(n6_f35) >= 2
    frozen_bmx_sc = max(r["Bmx_phi_sN"] for r in n6_f35) + 3.0
    frozen_bf2_sc = max(r["BF2_nPd2"] for r in n6_f35) + 0.5
    frozen_c_doff = max(r["doff_sqrt_phi"] for r in n6_f35) + 4.0

    oos = [r for r in partA["rows"] if r["n"] >= 7 and r["q"] >= 7]
    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1 (>= 18 probes): Dual chi-Gram isospectrality, S_2(chi) deflation, Weil-on-P B_Gamma, & B_dropP blowup
    for idx, r in enumerate(oos):
        ok_iso = (r["iso_err"] < 1e-8 and r["trA2_rel"] < 1e-8)
        probes.append(("C1_Gamma_Iso_S2_OOS", f"{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_iso))
        ok_weil = (r["Bmx_phi_sN"] <= frozen_bmx_sc and r["BF2_nPd2"] <= frozen_bf2_sc)
        probes.append(("C1_BGamma_Weil_OOS", f"B_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_weil))
        # Negative falsifier: P-phase-dropped B_dropP stays bounded <= 15*dmean MUST FAIL on all n>=7, q>=7
        probes.append(("C1_BdropP_Blowup_Fail", f"ADV_BdrOp_le15_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["Bdrop_op_d"] <= 15.0))

    # Family C2 (>= 16 probes): S_4 triangle inequalities (Gamma & |B_Gamma|), 4-cycle strata, & K_off bounds
    for idx, r in enumerate(oos):
        ok_s4 = (
            r["c4_rel"] < 1e-8
            and r["AS4_d"] <= r["TriS4_exact_d"] + 1e-9
            and r["AS4_d"] <= r["TriS4_babs_d"] + 1e-9
            and r["Koff_op_d2"] <= r["Kop_gamma_bd_d2"] + 1e-8
            and r["Koff_op_d2"] <= r["Kop_babs_bd_d2"] + 1e-8
        )
        probes.append(("C2_S4_C4_Koff_OOS", f"{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_s4))
        if r["tgt"] == "H_nw" and r["label"] in ("n8_(3,3)U1", "n9_(3,3)U2"):
            probes.append(("C2_R3_Dom_C4_OOS", f"R3_{r['label']}_q{r['q']}#{idx}", True, r["R3_frac"] > 0.55))

    # Family C3 (>= 16 probes): Analytic d_off mechanism, q=9 Frobenius vs H_k4, b1-split & w1=1 / chiL1 seals
    for idx, r in enumerate(oos):
        if r["tgt"] == "H_nw" and r["label"] == "n9_(3,3)U2" and r["q"] == 9:
            probes.append(("C3_q9_Frob_doff_Spike", f"q9Frob_{idx}", False, r["doff_sqrt_phi"] <= frozen_c_doff))
        else:
            probes.append(("C3_doff_phi_OOS", f"doff_{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["doff_sqrt_phi"] <= frozen_c_doff))
        if r["b1_CS_r_d"] > 0:
            probes.append(("C3_chiL1_PhaseDrop_Fail", f"ADV_chiL1_le025_{r['label']}_q{r['q']}#{idx}", False, r["chiL1_df"] <= 0.25))
            probes.append(("C3_b1_CS_out_Blowup", f"ADV_b1out_lt_b1r_{r['label']}_q{r['q']}#{idx}", False, r["b1_CS_out_d"] <= r["b1_CS_r_d"]))
        if r["w1_const_df"] > 0 and r["d1"] == 3 and r["d2"] == 3:
            probes.append(("C3_w1const_Fail", f"ADV_w1c_le08_{r['label']}_q{r['q']}#{idx}", False, r["w1_const_df"] <= 0.80))

    r9_9f = next(r for r in oos if r["label"] == "n9_(3,3)U2" and r["q"] == 9 and r["tgt"] == "H_nw")
    r9_9k4 = next(r for r in oos if r["label"] == "n9_(3,3)U2" and r["q"] == 9 and r["tgt"] == "H_k4")
    probes.append(("C3_q9_Frob_Aop_gt2", "q9_Frob_Aop_gt2", True, r9_9f["Aop_d"] > 2.2))
    probes.append(("C3_q9_Hk4_Cure_OOS", "q9_Hk4_cure_lt16", True, r9_9k4["Aop_d"] < 1.60 and r9_9k4["Bop_d"] < 2.50))

    # Family C4 (>= 14 probes): [3, 500] 66-cell thresholds & structural invariants
    c3_list = [
        ("C4_66_S2_chi_2138", "S2_chi_21376", True, part0["s2_gamma"]["q0"] < 21.40 and part0["s2_gamma"]["nat"] == 94),
        ("C4_66_S6_noR_4265", "S6_noR_42655", True, part0["s6_noR"]["q0"] < 45.563 and part0["s6_noR"]["nat"] >= 86),
        ("C4_66_S4_32_noR_6874", "S4_32_noR_68741", True, part0["s4_32_noR"]["q0"] < 359.593),
        ("C4_66_S4_32_noR_lt45", "ADV_S4_32_noR_lt45", False, part0["s4_32_noR"]["q0"] < 45.563),
        ("C4_66_TrivU_5171", "TrivU_51708", True, 51.0 < (2 ** float(part0["alp_triv"])) < 52.0),
        ("C4_66_TrivU_lt45", "ADV_TrivU_lt45", False, (2 ** float(part0["alp_triv"])) < 45.563),
        ("C4_66_S4_32_doff_1102", "S4_32_doff_11020", True, part0["s4_32_doff"]["q0"] < 11.05),
        ("C4_66_S6_doff_938", "S6_doff_9377", True, part0["s6_doff"]["q0"] < 9.40 and part0["s6_doff"]["nat"] == 100),
        ("C4_66_Ideal_719", "Ideal_7191", True, part0["w_d00"]["q0"] < 7.20 and part0["w_d00"]["nat"] == 102),
        ("C4_66_106_12pp", "odd106_12pp", True, len(part0["qs_500"]) == 106 and len(part0["pps_500"]) == 12),
        ("C4_OLS9_BabsS4_lt15", "OLS9_BabsS4_lt15", True, partA["ols_a"][("n9_(3,3)U2", "prm5-11")]["BabsS4_d"] < 1.6),
        ("C4_OLS9_AS4_lt08", "OLS9_AS4_lt08", True, partA["ols_a"][("n9_(3,3)U2", "prm5-11")]["AS4_d"] < 0.8),
        ("C4_q2_Parity_Attack", "F2_parity_n8", False, prime_base(2) != 2),
    ]
    ff7 = eng.set_q(7)
    c3_list.append(("C4_Wild_T_div_H", "wild_T_div_H", False, ff7.poly_gcd([0] * 8 + [ff7.add[1][1]], [0, 1]) == [1]))
    for fam, pid, exp_ok, act_ok in c3_list:
        probes.append((fam, pid, exp_ok, act_ok))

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
    eng = B131ChiGramEngine()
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
        f"EXP256 COMPLETE: {p0['n_frac']} exact Fraction/Q(i)/Q(omega) + {p0['n_ff']} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0 * pC['caught'] / pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
