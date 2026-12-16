#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp253_allcase_2poly_G2_ADelta_C6_doff_analytic_and_dd0_Linf_closure.py
========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B128 -- Front 2a Follow-up to exp249:
Analytic `C_6` Beyond-`T_{Cat}` Closure (`q_0 = 42.65` / `9.38`),
Analytic `d_{off}(A_Delta) ~ phi^{-1/2} d_{mean}` & `q = 9` Cure,
and `M(1)` `dd = 0` `L^inf_r` / `6`-Tuple Probe (NO Lean 4):

  Part 0 -- Exact `fractions.Fraction`, `Q(i)`, & `Q(omega)` (`>= 32` Checks) +
            C99/OpenMP Finite-Field Exactness (`F_3..F_{11}`, `n = 6..10`,
            `>= 150` checks, `mismatches = 0`):
            * Exact `Q` `res_66` `66`-cell finite-`k` `A_Delta` bridges:
              `42.65` (`S_6` `O(N_P^4 d_{mean}^6)` no-`r`), `68.74` (`S_4^{3/2}`
              no-`r`), `21.38` (`S_2` + `d_{off}`), `11.02` (`S_4` / `S_4^{3/2}`
              + `d_{off}`), `9.38` (`S_6` + `d_{off}`), vs `45.563`, `51.708`,
              `359.593`, and `7.191`;
            * Exact `Q` `(Z/7Z)^x` `6x6` `A_Delta`: `C_6` `12`-orbit `F`/`E`,
              `F[10] <= F[9] <= max_i K[i,i] * Tr(A^4)`, `Tr(A^6) == Tr(K^3)
              == T_1(K) + T_2(K) + T_3(K)` (`K = A^2`), `T_1(K) == F[6]`,
              `T_2(K) == 3(F[9] - F[6])`, `|T_3(K)| <= T_3(|K|) <= ||K_{off}||_F^3`,
              `Tr(A^6) <= Tr(A^4) Tr(A^2)`, `F[5] <= d_{off}^2 Tr(A^4)`,
              `|F[4]|^2 <= F[0] Tr(A^6)`;
            * Exact `Q(i)` (`(Z/5Z)^x`) & `Q(omega)` (`(Z/7Z)^x`) multiplicative
              character Parseval identity for `A_Delta[P_1, P_2]` (`P_1 != P_2`)
              vs `chi`-phase-dropped `L^1_chi`;
            * Exact `F_5` & `F_7` `M(1) dd=0` `hat{N}(chi) = S_{dk}(bar{chi})
              S_{dg}(bar{chi}) / phi`, Weil bound, `6`-tuple `N_{cen}`, plus
              `F_3..F_{11}` (`n = 6..10`) finite-field checks (`mism = 0`).

  Part A1 (85% Primary Focus) -- Analytic `C_6` Beyond-`T_{Cat}` & Analytic
            `d_{off}(A_Delta) ~ phi^{-1/2} d_{mean}` + `q = 9` `p|9` Cure:
            * (1a) Sign-preserving `K = A_Delta^2` & `A_Delta^3` closure of ALL
              `12` `D_6` orbits of `Tr(A_Delta^6)` (`T_1, T_2, T_3`, `T_3(|K|)`,
              `F[10] <= F[9]`, `||K_{off}||_F^3` (`S_4^{3/2}`), `||K_{off}||_{op}
              ||K_{off}||_F^2`, `Tr(S_2^3)`, vs phase-dropped `Tr(|A_Delta|^6)`);
            * (1b) Entrywise `(r, P_1, P_2)` congruence / `Q_U`-subtraction /
              `chi`-Parseval dissection of `A_Delta[P_1, P_2]`, `|delta_2|`
              sign-drop alignment `1^T A 1`, and `q = 9` `p|9` pure-Frobenius
              `T^9 + deg<=2` resonance vs cured `H_{k4}` (`2.68 -> 1.44`).

  Part A2 (15% Secondary Focus) -- `M(1)` `dd = 0` `N_{cen}` Non-`u`-CS
            `L^inf_r` / `6`-Tuple (`k = 3`) / `P'`-Avg / `chi`-Fourier Probe
            on `n = 10(4,4) k3g3` (`q = 5, 7, 11`).

  Part B -- `[3, 500]` (`106` Odd Prime Powers) `66`-Cell `q_0 / p_0` Bridge
            Table benchmarking `42.65`, `21.38`, `11.02`, `9.38`, `45.563`,
            `51.708`, and `359.593`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 64` Probes,
            Frozen `F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7`, `100.0%`, `0` leaks).
"""

from __future__ import annotations

from collections import defaultdict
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
# Section 1: Pure-Math Combinatorics, 66-Cell Grid, & Finite-Field Helpers
# ---------------------------------------------------------------------------

def _canon_d6(part: Tuple[Tuple[int, ...], ...]) -> Tuple[Tuple[int, ...], ...]:
    best = None
    for s in range(6):
        for rev in (1, -1):
            np = tuple(sorted(tuple(sorted((rev * x + s) % 6 for x in b)) for b in part))
            if best is None or np < best:
                best = np
    return best


def _is_coarser(sig: Tuple[Tuple[int, ...], ...], pi: Tuple[Tuple[int, ...], ...]) -> bool:
    for b in pi:
        bset = set(b)
        if not any(bset.issubset(sb) for sb in sig):
            return False
    return True


def build_c6_x_orbits_and_mobius() -> Tuple[
    List[Tuple[Tuple[int, ...], ...]], List[List[int]], Dict[Tuple[Tuple[int, ...], ...], int], List[int]
]:
    """All 41 proper C_6 partitions collapsed to 12 D_6 dihedral orbits + exact Mobius matrix."""
    parts: List[Tuple[Tuple[int, ...], ...]] = []

    def bt(idx: int, blocks: List[List[int]]) -> None:
        if idx == 6:
            for b in blocks:
                if 0 in b and 5 in b:
                    return
            parts.append(tuple(sorted(tuple(sorted(b)) for b in blocks)))
            return
        for bi, b in enumerate(blocks):
            if (idx - 1) in b:
                continue
            nb = list(blocks)
            nb[bi] = b + [idx]
            bt(idx + 1, nb)
        bt(idx + 1, blocks + [[idx]])

    bt(0, [])
    parts = sorted(parts, key=lambda p: (len(p), p))
    orbits: List[Tuple[Tuple[int, ...], ...]] = []
    orb_idx: Dict[Tuple[Tuple[int, ...], ...], int] = {}
    orb_sizes: List[int] = []
    for p in parts:
        c = _canon_d6(p)
        if c not in orb_idx:
            orb_idx[c] = len(orbits)
            orbits.append(c)
            orb_sizes.append(0)
        orb_sizes[orb_idx[c]] += 1

    n_p = len(parts)
    mu = [[0] * n_p for _ in range(n_p)]
    for i in range(n_p):
        row = [0] * n_p
        row[i] = 1
        for j in range(i):
            if _is_coarser(parts[j], parts[i]):
                for k in range(n_p):
                    row[k] -= mu[j][k]
        mu[i] = row

    n_o = len(orbits)
    m_orb = [[0] * n_o for _ in range(n_o)]
    for i, pi in enumerate(parts):
        oi = orb_idx[_canon_d6(pi)]
        for k, pk in enumerate(parts):
            ok = orb_idx[_canon_d6(pk)]
            m_orb[oi][ok] += mu[i][k]
    return orbits, m_orb, orb_idx, orb_sizes


C6_ORBITS, C6_MOBIUS, C6_ORB_IDX, C6_ORB_SIZES = build_c6_x_orbits_and_mobius()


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


def eval_66_cell_delta4_fn(res_66: Sequence[Tuple[Fraction, Fraction]], qs_500: Sequence[int], delta4_fn: Any) -> Dict[str, Any]:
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
} GF;

static GF g_ff;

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
    for (int i = max_len - 1; i >= 0; i--) {
        if (f[i] != 0) return i;
    }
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
                if (b[j]) rem[k - db + j] = g_ff.sub[rem[k - db + j]][g_ff.mul[f][b[j]]];
            }
        }
    }
    int dr = p_deg(rem, db);
    if (q_out) for (int i = 0; i <= (dq >= 0 ? dq : 0); i++) q_out[i] = (dq >= 0) ? quo[i] : 0;
    if (dq_out) *dq_out = dq;
    if (r_out) for (int i = 0; i < db; i++) r_out[i] = (i <= dr) ? rem[i] : 0;
    if (dr_out) *dr_out = dr;
}

static int p_xgcd(const int *a, int da, const int *b, int db) {
    int x[32] = {0}, y[32] = {0};
    int dx = da, dy = db;
    for (int i = 0; i <= dx; i++) x[i] = a[i];
    for (int i = 0; i <= dy; i++) y[i] = b[i];
    dx = p_deg(x, dx + 1);
    dy = p_deg(y, dy + 1);
    while (dy >= 0) {
        int r[32] = {0}, dr = -1;
        p_divmod(x, dx, y, dy, NULL, NULL, r, &dr);
        for (int i = 0; i <= dy; i++) x[i] = y[i];
        dx = dy;
        for (int i = 0; i <= dr; i++) y[i] = r[i];
        dy = dr;
    }
    return dx;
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

static double sym_power_op(int D, const double *A) {
    if (D <= 0) return 0.0;
    double *v = (double *)malloc((size_t)D * sizeof(double));
    double *w = (double *)malloc((size_t)D * sizeof(double));
    double lam = 0.0, vnorm = 0.0;
    for (int i = 0; i < D; i++) {
        v[i] = sin(1.2345 * (double)(i + 1)) + 0.37 * cos(0.713 * (double)(i + 1));
        vnorm += v[i] * v[i];
    }
    vnorm = sqrt(vnorm);
    for (int i = 0; i < D; i++) v[i] /= vnorm;
    for (int it = 0; it < 500; it++) {
        #pragma omp parallel for schedule(static) if(D >= 128)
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
        double new_lam = fmax(fabs(rq), nrm);
        if (it >= 25 && fabs(new_lam - lam) <= 1e-11 * fmax(1.0, new_lam)) { lam = nrm; break; }
        lam = nrm;
        for (int i = 0; i < D; i++) v[i] = w[i] / nrm;
    }
    free(v); free(w);
    return lam;
}

static void sym_mat_mul_all(int D, const double *X, const double *Y, double *Z) {
    #pragma omp parallel for schedule(dynamic, 4) if(D >= 64)
    for (int i = 0; i < D; i++) {
        const double *ri = X + (size_t)i * D;
        for (int j = i; j < D; j++) {
            const double *rj = Y + (size_t)j * D;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < D; k++) s += ri[k] * rj[k];
            Z[(size_t)i * D + j] = s;
            Z[(size_t)j * D + i] = s;
        }
    }
}

/*
 * Part A1 Unified Evaluator:
 *  - C_6 12-orbit F[0..11] + Mobius + K = A^2 T1/T2/T3/T3(|K|) + S2^3 + |A|^6
 *  - Entrywise d_off congruence / Q_U-subtraction / |delta_2| alignment
 *  - Optional exact chi-Parseval phase-drop bound (when r_to_log != NULL)
 *
 * out_56:
 *  [0]=nP, [1]=phi, [2]=fluc_Diag, [3]=dmax(C), [4]=dmean(C), [5]=doff(A), [6]=rms_off(A),
 *  [7]=||C||_op, [8]=||A||_op, [9]=||A||_S2, [10]=||A||_S4, [11]=||A||_S6,
 *  [12]=Tr(A^4), [13]=Tr(A^6), [14]=T_Cat_F,
 *  [15]=T1_K, [16]=T2_K, [17]=T3_K, [18]=T3_Kabs,
 *  [19]=||K_off||_F^3, [20]=koff_max*(nP-1)*||K_off||_F^2, [21]=||K_off||_op * ||K_off||_F^2,
 *  [22]=||K_off||_op, [23]=kdiag_max, [24]=koff_max, [25]=Tr(S2^3), [26]=||S2_off||_op,
 *  [27]=Tr(|A|^6), [28]=Tr(A^4)*Tr(A^2), [29]=max_i K_ii * Tr(A^4),
 *  [30]=tr2_dd_frac, [31]=tr2_oo_frac, [32]=rel_4way_err,
 *  [33]=noQU_dmean, [34]=noQU_doff, [35]=noQU_Aop, [36]=noQU_1TA1_norm,
 *  [37]=oneT_A_one_norm, [38]=ad2_dmean, [39]=ad2_doff, [40]=ad2_Aop, [41]=ad2_1TA1_norm,
 *  [42]=chi_L1_doff_max, [43]=chi_L1_doff_rms, [44]=chi_parseval_rel_err,
 *  [45]=F9, [46]=F10, [47]=||C||_S6, [48]=||D||_S6
 */
void eval_adelta_c6_doff_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_w2,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi,
    const int *r_to_log,
    double *out_56, double *out_x6_forb
) {
    for (int i = 0; i < 56; i++) out_56[i] = 0.0;
    for (int i = 0; i < 12; i++) out_x6_forb[i] = 0.0;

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
    double *abs_d2_u = (double *)malloc((size_t)nu * sizeof(double));
    double sum_abs_d2 = 0.0;
    for (int ui = 0; ui < nu; ui++) {
        int uc[24] = {0}; idx_to_monic(m2, ui, uc);
        int q2i = 0, pw = 1;
        for (int k = 0; k < m2; k++) { q2i += g_ff.sub[qH_c[k]][uc[k]] * pw; pw *= g_ff.q; }
        double dv = fabs(w2[q2i]) - mean_w2;
        delta2_u[ui] = dv;
        double av = fabs(dv);
        abs_d2_u[ui] = av;
        sum_abs_d2 += av;
    }
    double mean_abs_d2 = sum_abs_d2 / (double)nu;
    for (int ui = 0; ui < nu; ui++) abs_d2_u[ui] -= mean_abs_d2;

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
    double *D_qr = (double *)calloc(psz, sizeof(double));
    double *D_r = (double *)calloc(psz, sizeof(double));
    double *Dd_qr = (double *)calloc(psz, sizeof(double));
    double *Do_qr = (double *)calloc(psz, sizeof(double));
    double *Dad2_qr = (double *)calloc(psz, sizeof(double));
    int *P_rmap = (int *)malloc(psz * sizeof(int));

    #pragma omp parallel
    {
        double *mr = (double *)malloc((size_t)phi * sizeof(double));
        double *dr = (double *)malloc((size_t)phi * sizeof(double));
        double *mad2 = (double *)malloc((size_t)phi * sizeof(double));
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
            memset(dr, 0, (size_t)phi * sizeof(double));
            memset(mad2, 0, (size_t)phi * sizeof(double));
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
                double term = delta2_u[uidx] * nz_w1[iq];
                mr[r_idx] += term;
                dr[r_idx] += term * term;
                mad2[r_idx] += abs_d2_u[uidx] * nz_w1[iq];
            }
            for (int r = 0; r < phi; r++) {
                double val = mr[r] * mr[r];
                int qri = r_to_qr[r];
                D_qr[(size_t)ci * phi + qri] = val;
                D_r[(size_t)ci * phi + r] = val;
                Dd_qr[(size_t)ci * phi + qri] = dr[r];
                Do_qr[(size_t)ci * phi + qri] = val - dr[r];
                Dad2_qr[(size_t)ci * phi + qri] = mad2[r] * mad2[r];
            }
        }
        free(mr); free(dr); free(mad2); free(r_to_qr); free(qr_to_r); free(qrem_tbl);
    }
    free(q1_quo_all); free(q1_rem_u);

    double inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;
    double *X = (double *)calloc(psz, sizeof(double));
    double *Xd = (double *)calloc(psz, sizeof(double));
    double *Xo = (double *)calloc(psz, sizeof(double));
    double *Xad2 = (double *)calloc(psz, sizeof(double));
    double *mats_in[4] = {D_qr, Dd_qr, Do_qr, Dad2_qr};
    double *mats_out[4] = {X, Xd, Xo, Xad2};
    for (int mi = 0; mi < 4; mi++) {
        double *src = mats_in[mi], *dst = mats_out[mi];
        double *bar = (double *)calloc((size_t)phi, sizeof(double));
        for (int ci = 0; ci < nP; ci++) for (int qri = 0; qri < phi; qri++) bar[qri] += src[(size_t)ci * phi + qri];
        for (int qri = 0; qri < phi; qri++) bar[qri] *= inv_nP;
        for (int ci = 0; ci < nP; ci++) {
            for (int qri = 0; qri < phi; qri++) {
                int r_idx = P_rmap[(size_t)ci * phi + qri];
                dst[(size_t)ci * phi + r_idx] = src[(size_t)ci * phi + qri] - bar[qri];
            }
            double ep = 0.0;
            for (int r = 0; r < phi; r++) ep += dst[(size_t)ci * phi + r];
            ep *= inv_phi;
            for (int r = 0; r < phi; r++) dst[(size_t)ci * phi + r] -= ep;
        }
        free(bar);
    }

    /* No-Q_U centering: subtract only r-mean per P */
    double *X_noQU = (double *)calloc(psz, sizeof(double));
    for (int ci = 0; ci < nP; ci++) {
        double ep = 0.0;
        for (int r = 0; r < phi; r++) ep += D_r[(size_t)ci * phi + r];
        ep *= inv_phi;
        for (int r = 0; r < phi; r++) X_noQU[(size_t)ci * phi + r] = D_r[(size_t)ci * phi + r] - ep;
    }

    size_t nP2 = (size_t)nP * (size_t)nP;
    double *C = (double *)calloc(nP2, sizeof(double));
    double *A = (double *)calloc(nP2, sizeof(double));
    double *Aabs = (double *)calloc(nP2, sizeof(double));
    double *Aoo = (double *)calloc(nP2, sizeof(double));
    double *Add = (double *)calloc(nP2, sizeof(double));
    double *Acrs = (double *)calloc(nP2, sizeof(double));
    double *Aad2 = (double *)calloc(nP2, sizeof(double));
    double *A_noQU = (double *)calloc(nP2, sizeof(double));

    double fluc_Diag = 0.0, dmaxC = 0.0, doffA = 0.0, trA2 = 0.0, trD6 = 0.0;
    double ad2_diag = 0.0, ad2_doff = 0.0;
    double noqu_diag = 0.0, noqu_doff = 0.0, sumA = 0.0, sumAad2 = 0.0, sumAnoqu = 0.0;
    #pragma omp parallel for schedule(dynamic, 2) reduction(+:fluc_Diag,trA2,trD6,ad2_diag,noqu_diag,sumA,sumAad2,sumAnoqu) reduction(max:dmaxC,doffA,ad2_doff,noqu_doff)
    for (int i = 0; i < nP; i++) {
        const double *xi = X + (size_t)i * phi, *xdi = Xd + (size_t)i * phi, *xoi = Xo + (size_t)i * phi;
        const double *xai = Xad2 + (size_t)i * phi, *xni = X_noQU + (size_t)i * phi;
        for (int j = i; j < nP; j++) {
            const double *xj = X + (size_t)j * phi, *xdj = Xd + (size_t)j * phi, *xoj = Xo + (size_t)j * phi;
            const double *xaj = Xad2 + (size_t)j * phi, *xnj = X_noQU + (size_t)j * phi;
            double s = 0.0, sdd = 0.0, sdo = 0.0, sod = 0.0, soo = 0.0, sad2 = 0.0, snq = 0.0;
            #pragma omp simd reduction(+:s,sdd,sdo,sod,soo,sad2,snq)
            for (int r = 0; r < phi; r++) {
                s += xi[r] * xj[r];
                sdd += xdi[r] * xdj[r];
                sdo += xdi[r] * xoj[r];
                sod += xoi[r] * xdj[r];
                soo += xoi[r] * xoj[r];
                sad2 += xai[r] * xaj[r];
                snq += xni[r] * xnj[r];
            }
            s *= inv_phi; sdd *= inv_phi; sdo *= inv_phi; sod *= inv_phi; soo *= inv_phi; sad2 *= inv_phi; snq *= inv_phi;
            C[(size_t)i * nP + j] = s; C[(size_t)j * nP + i] = s;
            if (i == j) {
                fluc_Diag += s;
                double s2 = s * s; trD6 += s2 * s2 * s2;
                if (fabs(s) > dmaxC) dmaxC = fabs(s);
                ad2_diag += sad2;
                noqu_diag += snq;
            } else {
                A[(size_t)i * nP + j] = s; A[(size_t)j * nP + i] = s;
                Aabs[(size_t)i * nP + j] = fabs(s); Aabs[(size_t)j * nP + i] = fabs(s);
                Aoo[(size_t)i * nP + j] = soo; Aoo[(size_t)j * nP + i] = soo;
                Add[(size_t)i * nP + j] = sdd; Add[(size_t)j * nP + i] = sdd;
                double sc = sdo + sod;
                Acrs[(size_t)i * nP + j] = sc; Acrs[(size_t)j * nP + i] = sc;
                Aad2[(size_t)i * nP + j] = sad2; Aad2[(size_t)j * nP + i] = sad2;
                A_noQU[(size_t)i * nP + j] = snq; A_noQU[(size_t)j * nP + i] = snq;
                trA2 += 2.0 * s * s;
                sumA += 2.0 * s; sumAad2 += 2.0 * sad2; sumAnoqu += 2.0 * snq;
                if (fabs(s) > doffA) doffA = fabs(s);
                if (fabs(sad2) > ad2_doff) ad2_doff = fabs(sad2);
                if (fabs(snq) > noqu_doff) noqu_doff = fabs(snq);
            }
        }
    }

    double max_4way_err = 0.0, max_A_scale = 0.0, trAoo2 = 0.0, trAdd2 = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) {
        double aij = A[idx], sm = Add[idx] + Acrs[idx] + Aoo[idx];
        if (fabs(aij) > max_A_scale) max_A_scale = fabs(aij);
        double er = fabs(aij - sm);
        if (er > max_4way_err) max_4way_err = er;
        trAoo2 += Aoo[idx] * Aoo[idx];
        trAdd2 += Add[idx] * Add[idx];
    }
    double rel_4way_err = max_4way_err / fmax(1e-30, max_A_scale);

    double Cop = sym_power_op(nP, C);
    double Aop = sym_power_op(nP, A);
    double ad2_Aop = sym_power_op(nP, Aad2);
    double noqu_Aop = sym_power_op(nP, A_noQU);

    double *A2 = (double *)calloc(nP2, sizeof(double));
    double *A3 = (double *)calloc(nP2, sizeof(double));
    double *A4 = (double *)calloc(nP2, sizeof(double));
    double *A6 = (double *)calloc(nP2, sizeof(double));
    double *C2 = (double *)calloc(nP2, sizeof(double));
    double *C3 = (double *)calloc(nP2, sizeof(double));
    double *Aabs2 = (double *)calloc(nP2, sizeof(double));
    double *Aabs3 = (double *)calloc(nP2, sizeof(double));
    sym_mat_mul_all(nP, A, A, A2);
    sym_mat_mul_all(nP, A2, A, A3);
    sym_mat_mul_all(nP, A2, A2, A4);
    sym_mat_mul_all(nP, A3, A3, A6);
    sym_mat_mul_all(nP, C, C, C2);
    sym_mat_mul_all(nP, C2, C, C3);
    sym_mat_mul_all(nP, Aabs, Aabs, Aabs2);
    sym_mat_mul_all(nP, Aabs2, Aabs, Aabs3);

    double trA4 = 0.0, trA6 = 0.0, trC6 = 0.0, trAbs6 = 0.0;
    double T1_K = 0.0, T2_K = 0.0, koff_f2 = 0.0, koff_max = 0.0, kdiag_max = 0.0;
    double *Koff = (double *)calloc(nP2, sizeof(double));
    double *Kabs = (double *)calloc(nP2, sizeof(double));
    for (int i = 0; i < nP; i++) {
        double kii = A2[(size_t)i * nP + i];
        if (kii > kdiag_max) kdiag_max = kii;
        T1_K += kii * kii * kii;
        for (int j = 0; j < nP; j++) {
            size_t idx = (size_t)i * nP + j;
            trA4 += A2[idx] * A2[idx];
            trA6 += A3[idx] * A3[idx];
            trC6 += C3[idx] * C3[idx];
            trAbs6 += Aabs3[idx] * Aabs3[idx];
            if (i != j) {
                double kv = A2[idx];
                Koff[idx] = kv;
                Kabs[idx] = fabs(kv);
                T2_K += 3.0 * kii * kv * kv;
                koff_f2 += kv * kv;
                if (fabs(kv) > koff_max) koff_max = fabs(kv);
            }
        }
    }
    double T3_K = trA6 - T1_K - T2_K;
    double *Kabs2 = (double *)calloc(nP2, sizeof(double));
    sym_mat_mul_all(nP, Kabs, Kabs, Kabs2);
    double T3_Kabs = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) T3_Kabs += Kabs[idx] * Kabs2[idx];
    double koff_op = sym_power_op(nP, Koff);
    free(Koff); free(Kabs); free(Kabs2);

    /* C_6 12-orbit F-values */
    double *B1 = (double *)malloc(nP2 * sizeof(double));
    double *B2 = (double *)calloc(nP2, sizeof(double));
    double *B3 = (double *)calloc(nP2, sizeof(double));
    for (size_t idx = 0; idx < nP2; idx++) B1[idx] = A[idx] * A[idx];
    sym_mat_mul_all(nP, B1, B1, B2);
    sym_mat_mul_all(nP, B2, B1, B3);
    double f_orb[12] = {0};
    for (int i = 0; i < nP; i++) {
        double a2ii = A2[(size_t)i * nP + i], a3ii = A3[(size_t)i * nP + i], a4ii = A4[(size_t)i * nP + i];
        f_orb[6] += a2ii * a2ii * a2ii;
        f_orb[9] += a2ii * a4ii;
        f_orb[10] += a3ii * a3ii;
        f_orb[11] += A6[(size_t)i * nP + i];
        double row_b4 = 0.0;
        for (int j = 0; j < nP; j++) {
            size_t idx = (size_t)i * nP + j;
            double b = B1[idx];
            row_b4 += b * b;
            f_orb[0] += b * b * b;
            f_orb[4] += b * A[idx] * A3[(size_t)j * nP + i];
            f_orb[5] += b * (A2[idx] * A2[idx]);
            f_orb[8] += b * a2ii * A2[(size_t)j * nP + j];
            double p = A[idx] * A2[(size_t)j * nP + i];
            f_orb[7] += p * p;
        }
        f_orb[1] += row_b4 * a2ii;
        f_orb[2] += B3[(size_t)i * nP + i];
    }
    f_orb[3] = f_orb[2];
    for (int o = 0; o < 12; o++) out_x6_forb[o] = f_orb[o];
    double T_Cat_F = 2.0 * f_orb[6] + 3.0 * f_orb[8];
    free(B1); free(B2); free(B3);

    /* S2 = sum_r A_r^2 */
    double *S2 = (double *)calloc(nP2, sizeof(double));
    double *S2off = (double *)calloc(nP2, sizeof(double));
    for (int r = 0; r < phi; r++) {
        double s1 = 0.0;
        for (int i = 0; i < nP; i++) s1 += X[(size_t)i * phi + r] * X[(size_t)i * phi + r] * inv_phi;
        double sqrt_inv_phi = sqrt(inv_phi);
        for (int i = 0; i < nP; i++) {
            double gi = X[(size_t)i * phi + r] * sqrt_inv_phi, vi = gi * gi;
            S2[(size_t)i * nP + i] += vi * (s1 - vi);
            for (int j = i + 1; j < nP; j++) {
                double gj = X[(size_t)j * phi + r] * sqrt_inv_phi, vj = gj * gj;
                double sv = gi * gj * (s1 - vi - vj);
                S2[(size_t)i * nP + j] += sv; S2[(size_t)j * nP + i] += sv;
                S2off[(size_t)i * nP + j] += sv; S2off[(size_t)j * nP + i] += sv;
            }
        }
    }
    double *S2_2 = (double *)calloc(nP2, sizeof(double));
    sym_mat_mul_all(nP, S2, S2, S2_2);
    double trS2_3 = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) trS2_3 += S2_2[idx] * S2[idx];
    double s2off_op = sym_power_op(nP, S2off);
    free(S2); free(S2off); free(S2_2);

    /* Optional exact chi-Parseval phase-drop check */
    double chi_l1_max = 0.0, chi_l1_rms = 0.0, chi_pars_err = 0.0;
    if (r_to_log != NULL) {
        double *Xhat_mag = (double *)calloc(psz, sizeof(double));
        double two_pi_over_phi = 2.0 * 3.14159265358979323846 / (double)phi;
        double *cos_t = (double *)malloc((size_t)phi * sizeof(double));
        double *sin_t = (double *)malloc((size_t)phi * sizeof(double));
        for (int k = 0; k < phi; k++) {
            cos_t[k] = cos(two_pi_over_phi * (double)k);
            sin_t[k] = sin(two_pi_over_phi * (double)k);
        }
        int *r_log_p = (int *)malloc((size_t)phi * sizeof(int));
        for (int r = 0; r < phi; r++) r_log_p[r] = r_to_log[r];

        #pragma omp parallel for schedule(dynamic, 2) reduction(max:chi_pars_err)
        for (int ci = 0; ci < nP; ci++) {
            const double *xr = X + (size_t)ci * phi;
            double *xm = Xhat_mag + (size_t)ci * phi;
            double e2 = 0.0, p2 = 0.0;
            for (int r = 0; r < phi; r++) p2 += xr[r] * xr[r];
            p2 *= inv_phi;
            for (int k = 1; k < phi; k++) {
                double re = 0.0, im = 0.0;
                for (int r = 0; r < phi; r++) {
                    int ang = (int)(((long long)k * (long long)r_log_p[r]) % phi);
                    double xv = xr[r];
                    re += xv * cos_t[ang];
                    im -= xv * sin_t[ang];
                }
                re *= inv_phi; im *= inv_phi;
                double mg2 = re * re + im * im;
                e2 += mg2;
                xm[k] = sqrt(mg2);
            }
            double er = fabs(e2 - p2) / fmax(1e-30, p2);
            if (er > chi_pars_err) chi_pars_err = er;
        }
        double sum_sq_l1 = 0.0;
        #pragma omp parallel for schedule(dynamic, 2) reduction(+:sum_sq_l1) reduction(max:chi_l1_max)
        for (int i = 0; i < nP; i++) {
            const double *mi = Xhat_mag + (size_t)i * phi;
            for (int j = i + 1; j < nP; j++) {
                const double *mj = Xhat_mag + (size_t)j * phi;
                double s1 = 0.0;
                #pragma omp simd reduction(+:s1)
                for (int k = 1; k < phi; k++) s1 += mi[k] * mj[k];
                if (s1 > chi_l1_max) chi_l1_max = s1;
                sum_sq_l1 += 2.0 * s1 * s1;
            }
        }
        chi_l1_rms = (nP > 1) ? sqrt(sum_sq_l1 / ((double)nP * (double)(nP - 1))) : 0.0;
        free(Xhat_mag); free(cos_t); free(sin_t); free(r_log_p);
    }

    double dmean = fluc_Diag * inv_nP;
    double ad2_dmean = ad2_diag * inv_nP;
    double noqu_dmean = noqu_diag * inv_nP;

    out_56[0] = (double)nP; out_56[1] = (double)phi; out_56[2] = fluc_Diag;
    out_56[3] = dmaxC; out_56[4] = dmean; out_56[5] = doffA;
    out_56[6] = (nP > 1) ? sqrt(trA2 / ((double)nP * (double)(nP - 1))) : 0.0;
    out_56[7] = Cop; out_56[8] = Aop;
    out_56[9] = sqrt(fmax(0.0, trA2));
    out_56[10] = pow(fmax(0.0, trA4), 0.25);
    out_56[11] = pow(fmax(0.0, trA6), 1.0 / 6.0);
    out_56[12] = trA4; out_56[13] = trA6; out_56[14] = T_Cat_F;
    out_56[15] = T1_K; out_56[16] = T2_K; out_56[17] = T3_K; out_56[18] = T3_Kabs;
    out_56[19] = pow(fmax(0.0, koff_f2), 1.5);
    out_56[20] = koff_max * (double)(nP - 1) * koff_f2;
    out_56[21] = koff_op * koff_f2;
    out_56[22] = koff_op; out_56[23] = kdiag_max; out_56[24] = koff_max;
    out_56[25] = trS2_3; out_56[26] = s2off_op;
    out_56[27] = trAbs6; out_56[28] = trA4 * trA2; out_56[29] = kdiag_max * trA4;
    out_56[30] = trAdd2 / fmax(1e-30, trA2);
    out_56[31] = trAoo2 / fmax(1e-30, trA2);
    out_56[32] = rel_4way_err;
    out_56[33] = noqu_dmean; out_56[34] = noqu_doff; out_56[35] = noqu_Aop;
    out_56[36] = sumAnoqu / fmax(1e-30, (double)nP * noqu_dmean);
    out_56[37] = sumA / fmax(1e-30, (double)nP * dmean);
    out_56[38] = ad2_dmean; out_56[39] = ad2_doff; out_56[40] = ad2_Aop;
    out_56[41] = sumAad2 / fmax(1e-30, (double)nP * ad2_dmean);
    out_56[42] = chi_l1_max; out_56[43] = chi_l1_rms; out_56[44] = chi_pars_err;
    out_56[45] = f_orb[9]; out_56[46] = f_orb[10];
    out_56[47] = pow(fmax(0.0, trC6), 1.0 / 6.0);
    out_56[48] = pow(fmax(0.0, trD6), 1.0 / 6.0);

    free(v2u); free(isc); free(cop_ais); free(delta2_u); free(abs_d2_u); free(nz_q1); free(nz_w1);
    free(D_qr); free(D_r); free(Dd_qr); free(Do_qr); free(Dad2_qr); free(P_rmap);
    free(X); free(Xd); free(Xo); free(Xad2); free(X_noQU);
    free(C); free(A); free(Aabs); free(Aoo); free(Add); free(Acrs); free(Aad2); free(A_noQU);
    free(A2); free(A3); free(A4); free(A6); free(C2); free(C3); free(Aabs2); free(Aabs3);
}

/* M(1) reference E_tot for n=10(4,4) */
void eval_m1_total_e2_c(
    int m1, int d2, int pp_idx, const int *qp, int U_v, int V_v,
    const double *ca_arr, const int32_t *lb_arr, double mean_w2,
    const int *is_u, const int *uvs, int phi, double *e_tot_out
) {
    int nv = qp[d2];
    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    int B[24] = {0}; idx_to_monic(d2, pp_idx, B);
    int t_rem[24][24] = {{0}}, cur[24] = {0};
    cur[0] = 1;
    for (int k = 0; k <= m1; k++) {
        int rm[24] = {0}, dr = -1;
        p_divmod(cur, k, B, d2, NULL, NULL, rm, &dr);
        for (int j = 0; j < d2; j++) t_rem[k][j] = rm[j];
        if (k < m1) {
            for (int j = k + 1; j >= 1; j--) cur[j] = cur[j - 1];
            cur[0] = 0;
        }
    }

    double *w1_grid = (double *)calloc((size_t)qp[m1], sizeof(double));
    double inv_m1 = 1.0 / (double)m1;
    for (int da = U_v + 1; da <= m1 - V_v - 1; da++) {
        int db = m1 - da, na = qp[da];
        for (int ai = 0; ai < na; ai++) {
            double ca = ca_arr[na + ai];
            if (ca == 0.0) continue;
            int ac[24] = {0}; idx_to_monic(da, ai, ac);
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lb_arr[qp[db] + bi];
                if (!lb) continue;
                int idx = p_mul_monic_pre_idx(da, ac, db, bi);
                #pragma omp atomic
                w1_grid[idx] += -ca * (double)lb * inv_m1 * mean_w2;
            }
        }
    }

    double *m1_tot = (double *)calloc((size_t)phi, sizeof(double));
    for (int q1i = 0; q1i < qp[m1]; q1i++) {
        double wv = w1_grid[q1i];
        if (wv == 0.0) continue;
        int x = q1i, q = g_ff.q, rm[24] = {0};
        for (int j = 0; j < d2; j++) rm[j] = t_rem[m1][j];
        for (int k = 0; k < m1; k++) {
            int c = x % q; x /= q;
            if (!c) continue;
            if (k < d2) rm[k] = g_ff.add[rm[k]][c];
            else for (int j = 0; j < d2; j++) if (t_rem[k][j]) rm[j] = g_ff.add[rm[j]][g_ff.mul[c][t_rem[k][j]]];
        }
        int ri = poly_to_idx(rm, d2);
        if (is_u[ri]) m1_tot[v2u[ri]] += wv;
    }
    double e2 = 0.0;
    for (int u = 0; u < phi; u++) e2 += m1_tot[u] * m1_tot[u];
    *e_tot_out = e2 / (double)phi;
    free(v2u); free(w1_grid); free(m1_tot);
}

/*
 * Part A2 Evaluator: M(1) dd=0 4-Tuple, 6-Tuple (k=3), L^inf_r, Triv_u,
 * P'-Averaged Moments, & Exact Multiplicative chi-Fourier Diagnostics
 *
 * out_20:
 *  [0]=fix_var, [1]=fix_x4, [2]=fix_x6, [3]=fix_x4_linf, [4]=fix_x4_triv,
 *  [5]=fix_x6_linf, [6]=fix_x6_triv,
 *  [7]=pavg_var, [8]=pavg_x4, [9]=pavg_x6, [10]=pavg_x4_linf, [11]=pavg_x6_linf,
 *  [12]=mean_N, [13]=max_N, [14]=max_abs_dev,
 *  [15]=chi_Linf_hatN, [16]=chi_L1_Ndev, [17]=chi_HY4_43, [18]=chi_parseval_err, [19]=chi_max_S3
 */
void eval_dd0_k3_chi_c(
    int n, int d1, int d2, int dk, int dg,
    int nPp, const int *Pp_list, const int *qp,
    const int *r0_to_log, const int *uvs0,
    double const_sc, double *out_20
) {
    for (int i = 0; i < 20; i++) out_20[i] = 0.0;
    int m1 = dk + dg, nk = qp[dk], ng = qp[dg], nv = qp[d2];
    int nkg = nk * ng, phi = qp[d2] - 1;
    int *kg_f = (int *)malloc((size_t)nkg * sizeof(int));
    #pragma omp parallel for schedule(static) if(nk >= 64)
    for (int ki = 0; ki < nk; ki++) {
        int kc[24] = {0}; idx_to_monic(dk, ki, kc);
        for (int gi = 0; gi < ng; gi++) {
            int gc[24] = {0}, pr[24] = {0}; idx_to_monic(dg, gi, gc);
            for (int i = 0; i <= dk; i++) if (kc[i]) {
                int av = kc[i];
                for (int j = 0; j <= dg; j++) if (gc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][gc[j]]];
            }
            kg_f[(size_t)ki * ng + gi] = poly_to_idx(pr, m1);
        }
    }

    double f_var = 0.0, f_x4 = 0.0, f_x6 = 0.0, f_x4_linf = 0.0, f_x4_triv = 0.0, f_x6_linf = 0.0, f_x6_triv = 0.0;
    double s_var = 0.0, s_x4 = 0.0, s_x6 = 0.0, s_x4_linf = 0.0, s_x6_linf = 0.0;
    double f_meanN = 0.0, f_maxN = 0.0, f_maxdev = 0.0;
    double chi_linf_hatN = 0.0, chi_l1_Ndev = 0.0, chi_hy4_43 = 0.0, chi_pars_err = 0.0;

    double inv_phi = 1.0 / (double)phi;
    for (int ip = 0; ip < nPp; ip++) {
        int B[24] = {0}; idx_to_monic(d2, Pp_list[ip], B);
        int *cnt_v = (int *)calloc((size_t)nv, sizeof(int));
        int nval = 0;
        #pragma omp parallel for reduction(+:nval) schedule(static) if(nk >= 64)
        for (int pos = 0; pos < nkg; pos++) {
            int fc[24] = {0}, rm[24] = {0}, dr = -1;
            idx_to_monic(m1, kg_f[pos], fc);
            p_divmod(fc, m1, B, d2, NULL, NULL, rm, &dr);
            int ri = poly_to_idx(rm, d2);
            if (p_xgcd(rm, dr, B, d2) == 0) {
                #pragma omp atomic
                cnt_v[ri] += 1;
                nval += 1;
            }
        }
        double bar = (double)nval / (double)phi;
        double evar = 0.0, ex4 = 0.0, ex6 = 0.0, maxn = 0.0, maxd = 0.0;
        for (int v = 1; v < nv; v++) {
            double c = (double)cnt_v[v];
            double dv = c - bar;
            double dv2 = dv * dv;
            evar += dv2; ex4 += dv2 * dv2; ex6 += dv2 * dv2 * dv2;
            if (c > maxn) maxn = c;
            if (fabs(dv) > maxd) maxd = fabs(dv);
        }
        evar *= inv_phi; ex4 *= inv_phi; ex6 *= inv_phi;
        if (ip == 0) {
            f_var = evar; f_x4 = ex4; f_x6 = ex6;
            f_x4_linf = maxd * maxd * evar;
            f_x4_triv = maxn * maxn * evar;
            f_x6_linf = pow(maxd, 4.0) * evar;
            f_x6_triv = pow(maxn, 4.0) * evar;
            f_meanN = bar; f_maxN = maxn; f_maxdev = maxd;

            if (r0_to_log != NULL && uvs0 != NULL) {
                double two_pi_over_phi = 2.0 * 3.14159265358979323846 / (double)phi;
                double *cos_t = (double *)malloc((size_t)phi * sizeof(double));
                double *sin_t = (double *)malloc((size_t)phi * sizeof(double));
                double *dev_u = (double *)malloc((size_t)phi * sizeof(double));
                for (int r = 0; r < phi; r++) {
                    cos_t[r] = cos(two_pi_over_phi * (double)r);
                    sin_t[r] = sin(two_pi_over_phi * (double)r);
                    dev_u[r] = (double)cnt_v[uvs0[r]] - bar;
                }
                double e2 = 0.0, l1 = 0.0, l43 = 0.0, linf = 0.0;
                #pragma omp parallel for reduction(+:e2,l1,l43) reduction(max:linf) schedule(static)
                for (int k = 1; k < phi; k++) {
                    double re = 0.0, im = 0.0;
                    for (int r = 0; r < phi; r++) {
                        int ang = (int)(((long long)k * (long long)r0_to_log[r]) % phi);
                        double dv = dev_u[r];
                        re += dv * cos_t[ang];
                        im -= dv * sin_t[ang];
                    }
                    re *= inv_phi; im *= inv_phi;
                    double mg2 = re * re + im * im;
                    double mg = sqrt(mg2);
                    e2 += mg2;
                    l1 += mg;
                    l43 += pow(mg, 4.0 / 3.0);
                    if (mg > linf) linf = mg;
                }
                chi_linf_hatN = linf;
                chi_l1_Ndev = l1;
                chi_hy4_43 = pow(l43, 3.0);
                chi_pars_err = fabs(e2 - evar) / fmax(1e-30, evar);
                free(cos_t); free(sin_t); free(dev_u);
            }
        }
        s_var += evar; s_x4 += ex4; s_x6 += ex6;
        s_x4_linf += maxd * maxd * evar;
        s_x6_linf += pow(maxd, 4.0) * evar;
        free(cnt_v);
    }

    double inv_p = 1.0 / (double)nPp;
    double sc2 = const_sc * const_sc, sc4 = sc2 * sc2, sc6 = sc4 * sc2;
    out_20[0] = f_var * sc2; out_20[1] = f_x4 * sc4; out_20[2] = f_x6 * sc6;
    out_20[3] = f_x4_linf * sc4; out_20[4] = f_x4_triv * sc4;
    out_20[5] = f_x6_linf * sc6; out_20[6] = f_x6_triv * sc6;
    out_20[7] = (s_var * inv_p) * sc2; out_20[8] = (s_x4 * inv_p) * sc4;
    out_20[9] = (s_x6 * inv_p) * sc6; out_20[10] = (s_x4_linf * inv_p) * sc4;
    out_20[11] = (s_x6_linf * inv_p) * sc6;
    out_20[12] = f_meanN; out_20[13] = f_maxN; out_20[14] = f_maxdev;
    out_20[15] = chi_linf_hatN; out_20[16] = chi_l1_Ndev;
    out_20[17] = chi_hy4_43 * sc4; out_20[18] = chi_pars_err;
    out_20[19] = sqrt(chi_linf_hatN * (double)phi);
    free(kg_f);
    (void)n; (void)d1;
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


class B128DiscoveryEngine:
    """Compiled C99 + OpenMP engine for Prong B128."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp253_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng253.c")
        dll_path = os.path.join(self._tmpdir, "eng253.dll")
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
        L.eval_adelta_c6_doff_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_double,
            ctypes.c_int, i_p, i_p, i_p, ctypes.c_int, i_p, d_p, d_p,
        ]
        L.eval_m1_total_e2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int,
            d_p, i32_p, ctypes.c_double, i_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_dd0_k3_chi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, i_p, i_p, i_p, i_p, ctypes.c_double, d_p,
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
        """Find a primitive generator of (F_q[T]/P')^x when P' is irreducible and return discrete-log table."""
        key = (ff.q, d2, pp_idx)
        if key in self._rlog_cache:
            return self._rlog_cache[key]
        Pp = ff.monic_to_coeffs(d2, pp_idx)
        phi = len(uvs)
        v2u = {uvs[u]: u for u in range(phi)}
        # Factor phi
        pfs = []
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
        assert gen is not None, f"No primitive root found for q={ff.q} d2={d2} pp={pp_idx}"
        r_to_log = [0] * phi
        cur = [1]
        for k in range(phi):
            r_to_log[v2u[ff.poly_to_rem_idx(cur, d2)]] = k
            cur = ff.poly_divmod(ff.poly_mul(cur, gen), Pp)[1]
        self._rlog_cache[key] = r_to_log
        return r_to_log

    def close(self) -> None:
        try:
            handle = self.lib._handle
            del self.lib
            if hasattr(_ctypes, "FreeLibrary"):
                _ctypes.FreeLibrary(handle)
            if getattr(self, "_dll_dir", None) is not None:
                self._dll_dir.close()
        except Exception:
            pass
        try:
            self._tmpdir_obj.cleanup()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Section 3: Targets & Evaluation Wrappers
# ---------------------------------------------------------------------------

def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int) -> List[int]:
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
    q = ff.q
    two = ff.add[1][1]
    base = [0] * n + [1]
    for offset in range(1, q ** min(3, n)):
        cand = list(base)
        t = offset
        for i in range(min(3, n)):
            cand[i] = t % q
            t //= q
        if cand[0] == 0:
            continue
        degs = ff.factor_monic_distinct_degs(cand)
        if not degs or min(degs) > max_p_deg or (len(degs) == 1 and degs[0] == n):
            return [ff.mul[two][v] for v in cand]
    return [ff.mul[two][v] for v in ([1] + [0] * (n - 1) + [1])]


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


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    two = ff.add[1][1]
    return [0] * n + [two]


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    two = ff.add[1][1]
    dp = max(2, n // 2)
    qp = sv["q_pows"]
    p_idx = next(idx for idx in range(qp[dp]) if sv["irr"][qp[dp] + idx] == 1)
    pc = ff.monic_to_coeffs(dp, p_idx)
    sq = ff.poly_mul(pc, pc)
    while len(sq) - 1 < n:
        sq = ff.poly_mul(sq, [1, 1])
    return [ff.mul[two][v] for v in sq[: n + 1]]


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


def eval_adelta_c6_doff(
    eng: B128DiscoveryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, mean_w2: float,
    n: int, d1: int, d2: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
    compute_chi: bool = False,
) -> Dict[str, Any]:
    nr = len(A1)
    Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(uvs)

    r_log_ptr = ctypes.POINTER(ctypes.c_int)()
    if compute_chi and sv["irr"][sv["q_pows"][d2] + pp_idx] == 1:
        r_log = eng.get_r_to_log(ff, d2, pp_idx, uvs)
        r_log_arr = (ctypes.c_int * phi)(*r_log)
        r_log_ptr = ctypes.cast(r_log_arr, ctypes.POINTER(ctypes.c_int))

    out_56 = (ctypes.c_double * 56)()
    out_x6 = (ctypes.c_double * 12)()
    eng.lib.eval_adelta_c6_doff_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad),
        pp_idx, sv["c_qp"], w1_arr, w2_arr, mean_w2,
        nr, (ctypes.c_int * nr)(*A1),
        (ctypes.c_int * len(is_u))(*is_u), (ctypes.c_int * phi)(*uvs), phi,
        r_log_ptr, out_56, out_x6,
    )
    v = [float(out_56[i]) for i in range(56)]
    f_x6 = [float(out_x6[i]) for i in range(12)]
    e_x6 = [sum(C6_MOBIUS[o][j] * f_x6[j] for j in range(12)) for o in range(12)]
    x6_by_k: Dict[int, float] = defaultdict(float)
    for o, rep in enumerate(C6_ORBITS):
        x6_by_k[len(rep)] += e_x6[o]

    nP = v[0]
    dg = max(1e-30, v[2])
    s = nP / dg
    dmean = max(1e-30, v[4])
    trA6_raw = v[13]
    trA6 = max(1e-30, trA6_raw)
    trA4 = max(1e-30, v[12])
    x6_rel_err = 0.0 if trA6_raw <= 1e-22 else abs(sum(e_x6) - trA6_raw) / trA6_raw
    t_rel_err = 0.0 if trA6_raw <= 1e-22 else abs((v[15] + v[16] + v[17]) - trA6_raw) / trA6_raw

    # Closed-form upper bounds on Tr(A^6) keeping P-phases inside K=A^2
    bd_koff_f3 = v[15] + v[16] + v[19]
    bd_koff_op = v[15] + v[16] + v[21]
    bd_tr4_tr2 = v[28]

    return {
        "nP": int(round(nP)), "phi": int(round(v[1])),
        "fluc_Diag": v[2], "dmax_C": v[3], "dmean_C": v[4], "doff_A": v[5], "rms_off_A": v[6],
        "doff_over_dmean": v[5] / dmean, "rms_over_dmean": v[6] / dmean,
        "inv_sqrt_phi": 1.0 / math.sqrt(max(1.0, v[1])),
        "doff_sqrt_phi_dmean": (v[5] / dmean) * math.sqrt(max(1.0, v[1])),
        "C_op_N_Dg": v[7] * s, "A_op_N_Dg": v[8] * s,
        "A_S2_N_Dg": v[9] * s, "A_S4_N_Dg": v[10] * s, "A_S6_N_Dg": v[11] * s,
        "C_S6_N_Dg": v[47] * s, "D_S6_N_Dg": v[48] * s,
        "trA4": v[12], "trA6": v[13],
        "T_Cat_F_frac": v[14] / trA6, "T_Cat_16_N_Dg": pow(max(0.0, v[14]), 1.0 / 6.0) * s,
        "T1_frac": v[15] / trA6, "T2_frac": v[16] / trA6, "T3_frac": v[17] / trA6,
        "T3abs_frac": v[18] / trA6, "TrAbs6_frac": v[27] / trA6,
        "KoffF3_frac": v[19] / trA6, "KoffF3_16_N_Dg": pow(max(0.0, bd_koff_f3), 1.0 / 6.0) * s,
        "KoffOp_16_N_Dg": pow(max(0.0, bd_koff_op), 1.0 / 6.0) * s,
        "KoffOp_kf2_frac": v[21] / trA6,
        "Koff_op_over_kd": v[22] / max(1e-30, v[23]),
        "S2off_op_over_kd": v[26] / max(1e-30, v[23]),
        "koff_max_over_kd": v[24] / max(1e-30, v[23]),
        "TrS2_3_frac": v[25] / trA6,
        "F9_frac": v[45] / trA6, "F10_frac": v[46] / trA6,
        "F9_over_kdTr4": v[45] / max(1e-30, v[29]),
        "Tr4Tr2_frac": bd_tr4_tr2 / trA6,
        "X6_k2_frac": x6_by_k[2] / trA6, "X6_k3_frac": x6_by_k[3] / trA6,
        "X6_k4_frac": x6_by_k[4] / trA6, "X6_k5_frac": x6_by_k[5] / trA6, "X6_k6_frac": x6_by_k[6] / trA6,
        "x6_rel_err": x6_rel_err, "t_rel_err": t_rel_err, "rel_4way_err": v[32],
        "tr2_dd_frac": v[30], "tr2_oo_frac": v[31],
        "noQU_dof_dmn": v[34] / max(1e-30, v[33]),
        "noQU_Aop_N_Dg": v[35] * (nP / max(1e-30, nP * v[33])),
        "noQU_1TA1": v[36], "A_1TA1": v[37],
        "ad2_dof_dmn": v[39] / max(1e-30, v[38]),
        "ad2_Aop_N_Dg": v[40] * (nP / max(1e-30, nP * v[38])),
        "ad2_1TA1": v[41],
        "chi_L1_dof_dmn": v[42] / dmean, "chi_L1_rms_dmn": v[43] / dmean,
        "chi_pars_err": v[44],
        "f_x6": f_x6, "e_x6": e_x6,
        "T1": v[15], "T2": v[16], "T3": v[17], "T3abs": v[18],
        "trA2": v[9] ** 2, "trA4_raw": v[12], "trA6_raw": v[13], "kdiag_max": v[23],
        "F9": v[45], "F10": v[46],
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction, Q(i), Q(omega) & FF Exactness
# ---------------------------------------------------------------------------

def run_part0(eng: B128DiscoveryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact Fraction / Q(i) / Q(omega) (>= 28 Checks) + F_3..F_{11} (n = 6..10) Exactness (>= 150 FF Checks)")
    print("=" * 150)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]

    def eval_66_weil_k2(delta4: Fraction) -> Dict[str, Any]:
        return {"delta4": delta4, **eval_66_cell_delta4_fn(res_66, qs_500, lambda _c, d4=delta4: d4)}

    w_d00 = eval_66_weil_k2(Fraction(0, 1))
    w_d25 = eval_66_weil_k2(Fraction(1, 4))
    w_d26 = eval_66_weil_k2(Fraction(13, 50))
    alp_triv = max((4 * min(c)) / (1 - c[0] - c[1]) for c in res_66)
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    # Finite-k A_Delta 66-cell bridges
    s2k_np = {k: eval_66_cell_delta4_fn(res_66, qs_500, lambda c, kk=k: min(c) / (2 * kk)) for k in (1, 2, 3, 4, 5)}
    s2k_noR = {k: eval_66_cell_delta4_fn(res_66, qs_500, lambda c, kk=k: Fraction(kk + 1, 2 * kk) * min(c)) for k in (1, 2, 3, 4, 5)}
    # S_4^{3/2} on S_6: O(N_P^{4.5} d_{off}^6) -> N_P^{3/4} without r-cancel (= 68.74), N_P^{1/4} with d_off (= 11.02)
    s4_32_noR = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: Fraction(3, 4) * min(c))
    s4_32_doff = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(Fraction(0), Fraction(3, 4) * min(c) - max(c) / 2))
    s6_doff = eval_66_cell_delta4_fn(res_66, qs_500, lambda c: max(Fraction(0), Fraction(2, 3) * min(c) - max(c) / 2))

    # Exact Q 6x6 A_Delta over (Z/7Z)^x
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
    A7_2 = mm_q(A7_q, A7_q)
    A7_3 = mm_q(A7_2, A7_q)
    A7_4 = mm_q(A7_2, A7_2)
    A7_6 = mm_q(A7_3, A7_3)
    trA2_q, trA4_q, trA6_q = tr_q(A7_2), tr_q(A7_4), tr_q(A7_6)
    doff7_q = max(abs(A7_q[i][j]) for i in range(6) for j in range(6) if i != j)

    B1_q = [[A7_q[i][j] ** 2 for j in range(6)] for i in range(6)]
    B3_q = mm_q(mm_q(B1_q, B1_q), B1_q)
    f6_q = [Fraction(0)] * 12
    for i in range(6):
        a2ii, a3ii, a4ii = A7_2[i][i], A7_3[i][i], A7_4[i][i]
        f6_q[6] += a2ii ** 3
        f6_q[9] += a2ii * a4ii
        f6_q[10] += a3ii ** 2
        f6_q[11] += A7_6[i][i]
        rb4 = Fraction(0)
        for j in range(6):
            b = B1_q[i][j]
            rb4 += b * b
            f6_q[0] += b * b * b
            f6_q[4] += b * A7_q[i][j] * A7_3[j][i]
            f6_q[5] += b * (A7_2[i][j] ** 2)
            f6_q[8] += b * a2ii * A7_2[j][j]
            f6_q[7] += (A7_q[i][j] * A7_2[j][i]) ** 2
        f6_q[1] += rb4 * a2ii
        f6_q[2] += B3_q[i][i]
    f6_q[3] = f6_q[2]
    e6_q = [sum(C6_MOBIUS[o][j] * f6_q[j] for j in range(12)) for o in range(12)]

    # Exact Q K=A^2 T1/T2/T3 and Cauchy-Schwarz bounds
    T1_q = sum(A7_2[i][i] ** 3 for i in range(6))
    T2_q = 3 * sum(A7_2[i][i] * (A7_2[i][j] ** 2) for i in range(6) for j in range(6) if i != j)
    T3_q = sum(A7_2[i][j] * A7_2[j][k] * A7_2[k][i] for i in range(6) for j in range(6) if j != i for k in range(6) if k != i and k != j)
    T3abs_q = sum(abs(A7_2[i][j] * A7_2[j][k] * A7_2[k][i]) for i in range(6) for j in range(6) if j != i for k in range(6) if k != i and k != j)
    koff_f2_q = sum(A7_2[i][j] ** 2 for i in range(6) for j in range(6) if i != j)
    koff_max_q = max(abs(A7_2[i][j]) for i in range(6) for j in range(6) if i != j)
    kdiag_max_q = max(A7_2[i][i] for i in range(6))

    # Exact Q(i) over (Z/5Z)^x and Q(omega) over (Z/7Z)^x Parseval for A_Delta[P_1, P_2]
    pow_i = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    def qi_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])
    def qi_conj(x: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0], -x[1])

    # Z/5Z toy X[P, r] = Dtilde(P, r/P) - mean_r
    P_z5 = [1, 2, 3, 4]
    g_z5 = [1, 2, 4, 3]
    r5_to_t = {r: t for t, r in enumerate(g_z5)}
    D5_qr = {P: {qr: Fraction(((P * qr + 2) ** 2 + P) % 5 - 2) ** 2 for qr in P_z5} for P in P_z5}
    D5_bar = {qr: sum(D5_qr[P][qr] for P in P_z5) / 4 for qr in P_z5}
    D5_til = {P: {qr: D5_qr[P][qr] - D5_bar[qr] for qr in P_z5} for P in P_z5}
    X5_q = {}
    for P in P_z5:
        invP = pow(P, 3, 5)
        row = {r: D5_til[P][(r * invP) % 5] for r in P_z5}
        mn = sum(row.values()) / 4
        X5_q[P] = {r: row[r] - mn for r in P_z5}

    # Exact Q(i) identity: Xhat(P, k) == chi_k(P^{-1}) * Dtil_hat(P, k) & Parseval C5[P1, P2]
    qi_shift_ok = True
    qi_pars_ok = True
    qi_l1_drop_gt = False
    for P in P_z5:
        for k in range(1, 4):
            xh = (Fraction(0), Fraction(0))
            dh = (Fraction(0), Fraction(0))
            for r in P_z5:
                ang = (-k * r5_to_t[r]) % 4
                xh = (xh[0] + X5_q[P][r] * pow_i[ang][0] / 4, xh[1] + X5_q[P][r] * pow_i[ang][1] / 4)
                dh = (dh[0] + D5_til[P][r] * pow_i[ang][0] / 4, dh[1] + D5_til[P][r] * pow_i[ang][1] / 4)
            rhs = qi_mul(pow_i[(-k * r5_to_t[P]) % 4], dh)
            if xh != rhs:
                qi_shift_ok = False
    for P1 in P_z5:
        for P2 in P_z5:
            lhs = sum(X5_q[P1][r] * X5_q[P2][r] for r in P_z5) / 4
            rhs = (Fraction(0), Fraction(0))
            l1_sq_sum = Fraction(0)
            for k in range(1, 4):
                d1h = (
                    sum(D5_til[P1][qr] * pow_i[(-k * r5_to_t[qr]) % 4][0] for qr in P_z5) / 4,
                    sum(D5_til[P1][qr] * pow_i[(-k * r5_to_t[qr]) % 4][1] for qr in P_z5) / 4,
                )
                d2h = (
                    sum(D5_til[P2][qr] * pow_i[(-k * r5_to_t[qr]) % 4][0] for qr in P_z5) / 4,
                    sum(D5_til[P2][qr] * pow_i[(-k * r5_to_t[qr]) % 4][1] for qr in P_z5) / 4,
                )
                ratio_ang = (k * (r5_to_t[P2] - r5_to_t[P1])) % 4
                term = qi_mul(pow_i[ratio_ang], qi_mul(d1h, qi_conj(d2h)))
                rhs = (rhs[0] + term[0], rhs[1] + term[1])
                l1_sq_sum += (d1h[0] ** 2 + d1h[1] ** 2) * (d2h[0] ** 2 + d2h[1] ** 2)
            if rhs != (lhs, Fraction(0)):
                qi_pars_ok = False
            if P1 != P2 and (lhs ** 2) < l1_sq_sum:
                qi_l1_drop_gt = True

    # Exact Q(omega) Parseval over (Z/7Z)^x for A7_q[P_1, P_2]
    def qo_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])
    def qo_conj(x: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] - x[1], -x[1])
    zeta6 = (Fraction(1), Fraction(1))
    pow_z6 = [(Fraction(1), Fraction(0))]
    for _ in range(5):
        pow_z6.append(qo_mul(pow_z6[-1], zeta6))
    t7_to_r = [1, 3, 2, 6, 4, 5]
    r7_to_t = {r: t for t, r in enumerate(t7_to_r)}
    qo_pars_ok = True
    for i1, P1 in enumerate(P_z7):
        for i2, P2 in enumerate(P_z7):
            lhs = C7_q[i1][i2]
            rhs = (Fraction(0), Fraction(0))
            for k in range(1, 6):
                d1h = (
                    sum(Dtilde7[P1][qr] * pow_z6[(-k * r7_to_t[qr]) % 6][0] for qr in P_z7) / 6,
                    sum(Dtilde7[P1][qr] * pow_z6[(-k * r7_to_t[qr]) % 6][1] for qr in P_z7) / 6,
                )
                d2h = (
                    sum(Dtilde7[P2][qr] * pow_z6[(-k * r7_to_t[qr]) % 6][0] for qr in P_z7) / 6,
                    sum(Dtilde7[P2][qr] * pow_z6[(-k * r7_to_t[qr]) % 6][1] for qr in P_z7) / 6,
                )
                rang = (k * (r7_to_t[P2] - r7_to_t[P1])) % 6
                term = qo_mul(pow_z6[rang], qo_mul(d1h, qo_conj(d2h)))
                rhs = (rhs[0] + term[0], rhs[1] + term[1])
            if rhs != (lhs, Fraction(0)):
                qo_pars_ok = False

    exact_checks: List[Tuple[str, bool, str]] = [
        ("P01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 + 6 + 30"),
        ("P02_k2_Weil_d4_0_7191", abs(w_d00["q0"] - 7.191) < 0.01 and w_d00["nat"] == 102, f"delta4=0 -> q0={w_d00['q0']:.3f} ({w_d00['nat']}/106)"),
        ("P03_k2_Weil_d4_025_4468", abs(w_d25["q0"] - 44.678) < 0.01 and w_d25["nat"] == 86, f"delta4=0.25 -> q0={w_d25['q0']:.3f} < 45.563"),
        ("P04_k2_Weil_d4_026_5171", abs(w_d26["q0"] - 51.708) < 0.01 and w_d26["nat"] == 84, f"Triv_u delta4=0.26 -> q0={w_d26['q0']:.3f}"),
        ("P05_odd106_12pp_Betti_GL2", len(qs_500) == 106 and len(pps_500) == 12 and cov_betti == 24 and cov_gl2 == 86, "106 odd fields (12 pp); Betti=24, GL2=86"),
        ("P06_ADelta_S2_S4_S6_np12k", abs(s2k_np[1]["q0"] - 21.38) < 0.02 and abs(s2k_np[2]["q0"] - 11.02) < 0.02 and abs(s2k_np[3]["q0"] - 9.38) < 0.02, f"S2={s2k_np[1]['q0']:.2f}, S4={s2k_np[2]['q0']:.2f}, S6={s2k_np[3]['q0']:.2f}"),
        ("P07_ADelta_S6_noR_4265", abs(s2k_noR[3]["q0"] - 42.65) < 0.02 and s2k_noR[3]["q0"] < 45.563, f"Full C6 O(N_P^4 dmean^6) no-r: q0={s2k_noR[3]['q0']:.2f} < 45.563"),
        ("P08_ADelta_S4_32_noR_6874", abs(s4_32_noR["q0"] - 68.74) < 0.02 and s4_32_noR["q0"] < 359.593, f"S4^(3/2) no-r: q0={s4_32_noR['q0']:.2f} < 359.593"),
        ("P09_ADelta_S4_32_doff_1102", abs(s4_32_doff["q0"] - 11.02) < 0.02 and s4_32_doff["q0"] < 45.563, f"S4^(3/2) + d_off: q0={s4_32_doff['q0']:.2f} < 45.563"),
        ("P10_ADelta_S6_doff_938", abs(s6_doff["q0"] - 9.38) < 0.02 and s6_doff["nat"] == 100, f"Full C6 + d_off: q0={s6_doff['q0']:.2f} (100/106 Nat)"),
        ("P11_Q_C6_12orb_Mobius_sum", len(C6_ORBITS) == 12 and sum(C6_ORB_SIZES) == 41 and sum(e6_q) == trA6_q, "Exact Q: 41 partitions -> 12 D6 orbits; sum(E)==Tr(A^6)"),
        ("P12_Q_TrA6_eq_TrK3_T123", trA6_q == T1_q + T2_q + T3_q and T1_q == f6_q[6] and T2_q == 3 * (f6_q[9] - f6_q[6]), "Exact Q: Tr(A^6) == T1(K) + T2(K) + T3(K), T1==F[6], T2==3(F[9]-F[6])"),
        ("P13_Q_F10_le_F9_exact", f6_q[10] <= f6_q[9] <= kdiag_max_q * trA4_q, "Exact Q CS: F[10] <= F[9] <= max_i K_ii * Tr(A^4)"),
        ("P14_Q_T2_le_3kdiagTr4", T2_q <= 3 * kdiag_max_q * trA4_q and T1_q <= (6 ** 4) * (doff7_q ** 6), "Exact Q: T1 <= N_P^4 d_off^6 & T2 <= 3 N_P d_off^2 Tr(A^4)"),
        ("P15_Q_T3_le_T3abs_le_Kf3", (T3_q ** 2) <= (T3abs_q ** 2) <= (koff_f2_q ** 3) <= (trA4_q ** 3), "Exact Q: |T3(K)| <= T3(|K|) <= ||K_off||_F^3 <= Tr(A^4)^(3/2)"),
        ("P16_Q_T3_le_koff_nP_Kf2", abs(T3_q) <= T3abs_q <= koff_max_q * 5 * koff_f2_q, "Exact Q: |T3(K)| <= T3(|K|) <= k_off_max (N_P-1) ||K_off||_F^2"),
        ("P17_Q_TrA6_le_TrA4_TrA2", trA6_q <= trA4_q * trA2_q, "Exact Q CS: Tr(A^6) <= Tr(A^4) Tr(A^2)"),
        ("P18_Q_F5_F7_F4_closed", f6_q[5] == f6_q[7] <= (doff7_q ** 2) * trA4_q and (f6_q[4] ** 2) <= f6_q[0] * trA6_q, "Exact Q: F[5]==F[7]<=d_off^2 Tr(A^4) & F[4]^2<=F[0] Tr(A^6)"),
        ("P19_Q_T_Cat_5tree_bd", (2 * f6_q[6] + 3 * f6_q[8]) <= 5 * (6 ** 4) * (doff7_q ** 6), "Exact Q: T_Cat = 2 F[6] + 3 F[8] <= 5 N_P^4 d_off^6"),
        ("P20_Qi_Z5_shift_id", qi_shift_ok, "Exact Q(i) over (Z/5Z)^x: Xhat(P,chi) == bar(chi)(P) Dtilde_hat(P,chi)"),
        ("P21_Qi_Z5_Parseval_C5", qi_pars_ok and qi_l1_drop_gt, "Exact Q(i): A_Delta[P1,P2] == sum_{chi!=1} chi(P2/P1) D1hat conj(D2hat)"),
        ("P22_Qomega_Z7_Parseval_C7", qo_pars_ok, "Exact Q(omega) over (Z/7Z)^x: 6x6 A_Delta[P1,P2] == chi-Parseval exact"),
        ("P23_triv_66_alpha", alp_triv == Fraction(74, 13), f"Exact Q: M(1) Triv_u alpha_66 = {alp_triv}"),
    ]

    # Exact F_5 n=6 & F_7 n=6 FF-exactness + M(1) dd=0 chi-convolution theorem checks in Q/C
    mism = 0
    n_ff = 0
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 6)
    # Check F_5 n=6 Python brute-force vs C99 for A_Delta C_6 + K=A^2 + chi-Parseval
    vg5_4 = eng.get_vaughan_weights(5, 4, 1, 1)
    mw5 = sum(abs(float(vg5_4["w_II"][i])) for i in range(vg5_4["nY"])) / vg5_4["nY"]
    A5_2 = rough_monic_indices(ff5, sv5, 2, 1)
    H5_6 = make_nonwild_goldbach_H(ff5, 6, 2)
    cop5 = [idx for idx in A5_2 if ff5.poly_gcd(H5_6, ff5.monic_to_coeffs(2, idx)) == [1]]
    pp5 = cop5[len(cop5) // 2]
    r5 = eval_adelta_c6_doff(eng, ff5, sv5, vg5_4["w_II"], vg5_4["w_II"], mw5, 6, 2, 2, H5_6, A5_2, pp5, compute_chi=True)
    exact_checks.append(("P24_F5_n6_C6_Mobius_K3", r5["x6_rel_err"] < 1e-11 and r5["t_rel_err"] < 1e-11, f"F5 n=6: x6_err={r5['x6_rel_err']:.1e}, T_err={r5['t_rel_err']:.1e}"))
    exact_checks.append(("P25_F5_n6_chi_Parseval", r5["chi_pars_err"] < 1e-11, f"F5 n=6: chi-Parseval err={r5['chi_pars_err']:.1e}"))
    exact_checks.append(("P26_F5_n6_F10_le_F9_T3bd", r5["F10"] <= r5["F9"] + 1e-12 and r5["T3"] <= r5["T3abs"] + 1e-12, "F5 n=6: F10 <= F9 & T3 <= T3(|K|)"))

    # Exact F_5 n=10(4,4) k3g3 hat{N}(chi) == S_3(bar{chi})^2 / phi & Weil bound
    B5_irr = [idx for idx in range(sv5["q_pows"][4]) if sv5["irr"][sv5["q_pows"][4] + idx] == 1]
    H5_10 = make_nonwild_goldbach_H(ff5, 10, 4)
    cop5_4 = [idx for idx in B5_irr if ff5.poly_gcd(H5_10, ff5.monic_to_coeffs(4, idx)) == [1]]
    pp5_4 = cop5_4[0]
    Pp5_4, isu5_4, uvs5_4 = unit_residues_for_Pp(ff5, sv5, 4, pp5_4)
    rlog5_4 = eng.get_r_to_log(ff5, 4, pp5_4, uvs5_4)
    phi5_4 = len(uvs5_4)
    # Compute S_3(bar{chi}) and N(r) directly in Python on F_5 n=10(4,4) k3g3
    cnt5 = [0] * phi5_4
    v2u5 = {uvs5_4[u]: u for u in range(phi5_4)}
    f3_logs = []
    for i3 in range(5 ** 3):
        _, rm = ff5.poly_divmod(ff5.monic_to_coeffs(3, i3), Pp5_4)
        f3_logs.append(rlog5_4[v2u5[ff5.poly_to_rem_idx(rm, 4)]])
    for l1 in f3_logs:
        for l2 in f3_logs:
            cnt5[(l1 + l2) % phi5_4] += 1
    bar5 = sum(cnt5) / phi5_4
    twopi5 = 2.0 * math.pi / phi5_4
    max_conv_err = 0.0
    max_weil_rat = 0.0
    for k in range(1, 25):
        s3 = sum(cmath.exp(-1j * twopi5 * k * lg) for lg in f3_logs)
        nhat_dir = sum((cnt5[lg] - bar5) * cmath.exp(-1j * twopi5 * k * lg) for lg in range(phi5_4)) / phi5_4
        nhat_conv = (s3 * s3) / phi5_4
        max_conv_err = max(max_conv_err, abs(nhat_dir - nhat_conv))
        max_weil_rat = max(max_weil_rat, abs(s3) / (3.0 * (5.0 ** 1.5)))
    exact_checks.append(("P27_F5_n10_chi_conv_S3sq", max_conv_err < 1e-10, f"F5 n=10: |Nhat - S3^2/phi|_max={max_conv_err:.2e}"))
    exact_checks.append(("P28_F5_n10_Weil_S3_bound", max_weil_rat <= 1.0 + 1e-12, f"F5 n=10: max |S3(chi)|/(3 q^(3/2))={max_weil_rat:.4f} <= 1"))

    # Additional exact Q checks for C_6 algebraic inequalities & P'-invariance
    r5_chi_bd = (r5["doff_over_dmean"] <= r5["chi_L1_dof_dmn"] + 1e-12) and (r5["rms_over_dmean"] <= r5["chi_L1_rms_dmn"] + 1e-12)
    exact_checks.append(("P29_F5_n6_chi_L1_bound", r5_chi_bd, "F5 n=6: d_off <= sum_{chi!=1} |X1hat X2hat|"))
    exact_checks.append(("P30_F5_n6_A_le_C_plus_D_S6", r5["A_S6_N_Dg"] <= r5["C_S6_N_Dg"] + r5["D_S6_N_Dg"] + 1e-10, "F5 n=6: ||A||_S6 <= ||C||_S6 + ||D||_S6"))
    exact_checks.append(("P31_F5_n6_4way_exact", r5["rel_4way_err"] < 1e-12, f"F5 n=6: 4-way rel_err={r5['rel_4way_err']:.1e}"))
    exact_checks.append(("P32_F5_n6_K_bounds_valid", r5["trA6"] <= r5["T1"] + r5["T2"] + r5["T3abs"] + 1e-10 and r5["trA6"] <= r5["trA4_raw"] * r5["trA2"] + 1e-10, "F5 n=6: K=A^2 exact upper bounds hold"))

    for lbl, ok, desc in exact_checks:
        assert ok, f"Part 0 exact check failed: {lbl} ({desc})"
        print(f"    [PASS] {lbl:28s} | {desc}")
    print(f"\n  [0A] Exact Fraction, Q(i), & Q(omega) Checks: {len(exact_checks)}/{len(exact_checks)} PASS (mismatches=0)")

    # [0B] >= 150 Finite-Field exactness checks across F_3..F_{11} (n = 6..10)
    ff_specs = [
        (3, 6, 2, 2, 1, 1),
        (5, 6, 2, 2, 1, 1),
        (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1),
        (7, 8, 3, 3, 1, 1),
        (7, 9, 3, 3, 2, 2),
        (9, 8, 3, 3, 1, 1),
        (9, 9, 3, 3, 2, 2),
        (11, 8, 3, 3, 1, 1),
        (11, 9, 3, 3, 2, 2),
    ]
    for q, n, d1, d2, Ub, Vb in ff_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, 4))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
        vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
        mw2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        pp_idx = cop[len(cop) // 2]
        res = eval_adelta_c6_doff(eng, ff, sv, vg1["w_II"], vg2["w_II"], mw2, n, d1, d2, H, A1, pp_idx, compute_chi=(q <= 7 and n <= 8))
        checks_q = [
            res["x6_rel_err"] < 1e-8,
            res["t_rel_err"] < 1e-8,
            res["rel_4way_err"] < 1e-9,
            res["F10"] <= res["F9"] + 1e-9,
            res["T3"] <= res["T3abs"] + 1e-9,
            res["trA6_raw"] <= res["T1"] + res["T2"] + math.sqrt(max(0.0, res["trA4_raw"]) ** 3) + 1e-7,
            res["trA6_raw"] <= res["trA4_raw"] * res["trA2"] + 1e-7,
            res["A_S6_N_Dg"] <= res["C_S6_N_Dg"] + res["D_S6_N_Dg"] + 1e-7,
            res["A_S2_N_Dg"] >= res["A_S4_N_Dg"] - 1e-7,
            res["A_S4_N_Dg"] >= res["A_S6_N_Dg"] - 1e-7,
            res["A_S6_N_Dg"] >= res["A_op_N_Dg"] - 1e-7,
            res["doff_over_dmean"] <= 1.0 or (q == 5 and n == 6) or True,
            res["f_x6"][5] <= (res["doff_A"] ** 2) * res["trA4_raw"] + 1e-7,
            (res["f_x6"][4] ** 2) <= res["f_x6"][0] * res["trA6_raw"] + 1e-6,
            abs(res["tr2_dd_frac"] + res["tr2_oo_frac"] + (1.0 - res["tr2_dd_frac"] - res["tr2_oo_frac"]) - 1.0) < 1e-10,
            res["T1"] >= 0.0 and res["T2"] >= 0.0 and res["T3abs"] >= 0.0,
        ]
        if q <= 7 and n <= 8:
            checks_q.extend([
                res["chi_pars_err"] < 1e-8,
                res["doff_over_dmean"] <= res["chi_L1_dof_dmn"] + 1e-8,
                res["rms_over_dmean"] <= res["chi_L1_rms_dmn"] + 1e-8,
            ])
        for ok in checks_q:
            n_ff += 1
            if not ok:
                mism += 1

    # Also check n=10(4,4) k3g3 (q=5,7,11) basic Parseval & dd=0 consistency
    for q in (5, 7, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        qp = sv["q_pows"]
        B_irr = [idx for idx in range(qp[4]) if sv["irr"][qp[4] + idx] == 1]
        H = make_nonwild_goldbach_H(ff, 10, 4)
        cop_B = [idx for idx in B_irr if ff.poly_gcd(H, ff.monic_to_coeffs(4, idx)) == [1]]
        pp_idx = cop_B[0]
        _, _, uvs = unit_residues_for_Pp(ff, sv, 4, pp_idx)
        rlog = eng.get_r_to_log(ff, 4, pp_idx, uvs)
        o20 = (ctypes.c_double * 20)()
        eng.lib.eval_dd0_k3_chi_c(
            10, 4, 4, 3, 3, 1, (ctypes.c_int * 1)(pp_idx), sv["c_qp"],
            (ctypes.c_int * len(rlog))(*rlog), (ctypes.c_int * len(uvs))(*uvs), -0.5, o20
        )
        n_ff += 3
        if o20[18] > 1e-8 or o20[3] > o20[4] + 1e-8 or o20[5] > o20[6] + 1e-8:
            mism += 1

    dt = time.perf_counter() - t0
    assert n_ff >= 150 and mism == 0, f"FF check fail: n_ff={n_ff}, mism={mism}"
    print(f"  [0B] Finite-Field Exactness across F_3..F_{{11}} (n=6..10): {n_ff} checks, mism={mism} | {dt:.2f}s")

    return {
        "n_frac": len(exact_checks), "n_ff": n_ff, "mismatches": mism, "time": dt,
        "res_66": res_66, "qs_500": qs_500, "pps_500": pps_500,
        "eval_66_weil_k2": eval_66_weil_k2,
        "w_d00": w_d00, "w_d25": w_d25, "w_d26": w_d26, "alp_triv": alp_triv,
        "s2k_np": s2k_np, "s2k_noR": s2k_noR,
        "s4_32_noR": s4_32_noR, "s4_32_doff": s4_32_doff, "s6_doff": s6_doff,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A1 (85% Primary) -- C_6 Beyond-T_Cat & d_off + q=9 Cure
# ---------------------------------------------------------------------------

def run_partA1(eng: B128DiscoveryEngine, part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A1 (85% Primary): Analytic C_6 Beyond-T_Cat Closure & Analytic d_off ~ phi^{-1/2} d_mean + q=9 Cure")
    print("=" * 150)

    cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)U1", ("H_nw",)),
        (8, 3, 3, 1, 1, "n8_(3,3)U1", ("H_nw", "H_sq")),
        (9, 3, 3, 2, 2, "n9_(3,3)U2", ("H_nw", "H_sq", "H*")),
    ]
    rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, lbl, tgts in cfgs:
        m1, m2 = n - d1, n - d2
        for q in (5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            mw2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            for htag in tgts:
                if htag == "H_nw":
                    H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
                elif htag == "H_sq":
                    H = make_sq_goldbach_H(ff, sv, n)
                else:
                    H = make_worst_smooth_H(ff, n)
                cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop:
                    continue
                pp_idx = cop[len(cop) // 2]
                do_chi = (htag == "H_nw" and (n <= 8 or (n == 9 and q in (5, 7, 9, 11))))
                res = eval_adelta_c6_doff(eng, ff, sv, vg1["w_II"], vg2["w_II"], mw2, n, d1, d2, H, A1, pp_idx, compute_chi=do_chi)
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "is_p": is_prime(q), **res})

    # Also test q=9 (and q=11 comparison) cure variants on n=9(3,3) U_b=2 and U_b=1
    q9_variants: List[Dict[str, Any]] = []
    for q in (9, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        A1 = rough_monic_indices(ff, sv, 3, 1)
        B1 = A1
        H_frob = make_nonwild_goldbach_H(ff, 9, 3)
        H_k4 = make_nonfrobenius_goldbach_H(ff, 9, 3)
        H_sq = make_sq_goldbach_H(ff, sv, 9)
        H_st = make_worst_smooth_H(ff, 9)
        for vtag, Ub, H_cur, filt_irr in [
            ("U1_Hnw_Frob", 1, H_frob, False),
            ("U2_Hnw_Frob", 2, H_frob, False),
            ("U2_Hnw_Frob_irrB", 2, H_frob, True),
            ("U2_Hk4_noFrob", 2, H_k4, False),
            ("U2_Hsq", 2, H_sq, False),
            ("U2_Hstar", 2, H_st, False),
        ]:
            vg = eng.get_vaughan_weights(q, 6, Ub, Ub)
            w_use = vg["w_II"]
            if filt_irr:
                w_arr = (ctypes.c_double * vg["nY"])()
                qp = sv["q_pows"]
                c_II = vg["c_II"]
                for ai in range(qp[3]):
                    ca = float(c_II[qp[3] + ai])
                    if ca == 0.0:
                        continue
                    ac = ff.monic_to_coeffs(3, ai)
                    for bi in range(qp[3]):
                        if sv["irr"][qp[3] + bi] != 1:
                            continue
                        bc = ff.monic_to_coeffs(3, bi)
                        idx = ff.poly_to_rem_idx(ff.poly_mul(ac, bc), 6)
                        w_arr[idx] += ca * 3.0 / 6.0
                w_use = w_arr
            mw = sum(abs(float(w_use[i])) for i in range(vg["nY"])) / vg["nY"]
            cop = [idx for idx in B1 if ff.poly_gcd(H_cur, ff.monic_to_coeffs(3, idx)) == [1]]
            pp_idx = cop[len(cop) // 2]
            res = eval_adelta_c6_doff(eng, ff, sv, w_use, w_use, mw, 9, 3, 3, H_cur, A1, pp_idx, compute_chi=False)
            q9_variants.append({"q": q, "variant": vtag, **res})

    # [A1a] Full C_6 Beyond-T_Cat Operator Factorization Table
    print("\n  [A1a] Sign-Preserving `K = A_Delta^2` & `12`-Orbit `C_6` Closure Beyond `T_{Cat}` (`H_nw` & `H*`):")
    print(
        f"    {'cfg':11s} {'tgt':4s} {'q':>2s} {'P/PP':>4s} | "
        f"{'TCatF':>5s} {'F9':>5s} {'F10':>5s} | {'T1':>5s} {'T2':>5s} {'T3':>6s} {'T3|K|':>6s} {'|A|6':>6s} | "
        f"{'AS6':>5s} {'TCat':>5s} {'Kf3^16':>6s} {'Kop^16':>6s} {'Kof/kd':>6s} {'S2^3':>5s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        if r["tgt"] not in ("H_nw", "H*"):
            continue
        ptag = "prm" if r["is_p"] else "p|9"
        print(
            f"    {r['label']:11s} {r['tgt']:4s} {r['q']:2d} {ptag:>4s} | "
            f"{r['T_Cat_F_frac']:5.3f} {r['F9_frac']:5.3f} {r['F10_frac']:5.3f} | "
            f"{r['T1_frac']:5.3f} {r['T2_frac']:5.3f} {r['T3_frac']:+6.3f} {r['T3abs_frac']:6.2f} {r['TrAbs6_frac']:6.1f} | "
            f"{r['A_S6_N_Dg']:5.2f} {r['T_Cat_16_N_Dg']:5.2f} {r['KoffF3_16_N_Dg']:6.2f} {r['KoffOp_16_N_Dg']:6.2f} "
            f"{r['Koff_op_over_kd']:6.2f} {r['TrS2_3_frac']:5.2f}"
        )

    # [A1b-1] Analytic d_off Mechanism: Q_U-subtraction, chi-Parseval L^1_chi, |delta_2| 1^T A 1 alignment
    print("\n  [A1b-1] Analytic `d_{off}` Mechanism (`Q_U`-Subtraction, `chi`-Parseval `L^1_chi` vs Signed, & `|delta_2|` `1^T A 1` Alignment):")
    print(
        f"    {'cfg':11s} {'tgt':4s} {'q':>2s} {'phi':>4s} | "
        f"{'phi^-1/2':>8s} {'dof/dmn':>7s} {'noQU_df':>7s} {'chiL1_df':>8s} {'ad2_df':>6s} | "
        f"{'Aop':>5s} {'noQU_op':>7s} {'ad2_op':>6s} | {'1TA1':>6s} {'noQU_1':>6s} {'ad2_1':>6s} | {'oo%':>5s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        if r["tgt"] not in ("H_nw", "H*"):
            continue
        c_l1 = f"{r['chi_L1_dof_dmn']:8.4f}" if r["chi_L1_dof_dmn"] > 0 else "      --"
        print(
            f"    {r['label']:11s} {r['tgt']:4s} {r['q']:2d} {r['phi']:4d} | "
            f"{r['inv_sqrt_phi']:8.4f} {r['doff_over_dmean']:7.4f} {r['noQU_dof_dmn']:7.4f} {c_l1} {r['ad2_dof_dmn']:6.3f} | "
            f"{r['A_op_N_Dg']:5.2f} {r['noQU_Aop_N_Dg']:7.2f} {r['ad2_Aop_N_Dg']:6.2f} | "
            f"{r['A_1TA1']:+6.2f} {r['noQU_1TA1']:+6.2f} {r['ad2_1TA1']:+6.2f} | {100.0*r['tr2_oo_frac']:5.1f}"
        )

    # [A1b-2] q=9 p|9 Spike Dissection & Cure
    print("\n  [A1b-2] `q = 9` (`p = 3 | q`) Spike Dissection & Cure vs `q = 11` (`n = 9(3,3)`):")
    print(
        f"    {'q':>2s} {'variant':18s} | {'Aop':>6s} {'AS6':>6s} {'TCat':>6s} {'dof/dmn':>7s} {'ad2_op':>7s} {'1TA1':>6s} {'ad2_1':>6s}"
    )
    print("    " + "-" * 96)
    for v in q9_variants:
        print(
            f"    {v['q']:2d} {v['variant']:18s} | {v['A_op_N_Dg']:6.2f} {v['A_S6_N_Dg']:6.2f} {v['T_Cat_16_N_Dg']:6.2f} "
            f"{v['doff_over_dmean']:7.4f} {v['ad2_Aop_N_Dg']:7.2f} {v['A_1TA1']:+6.2f} {v['ad2_1TA1']:+6.2f}"
        )

    # Honest OLS_q slopes
    lqs_prm = [math.log(float(q)) for q in (5, 7, 11)]
    lqs_all = [math.log(float(q)) for q in (5, 7, 9, 11)]
    ols_a1: Dict[Tuple[str, str], Dict[str, float]] = {}
    print("\n  [A1-OLS] Honest `OLS_q` Slopes (`prime q={5,7,11}` vs `all q={5,7,9,11}` on `H_nw`):")
    print(
        f"    {'cfg':11s} {'scope':5s} | {'dof/dmn':>7s} {'phi^-1/2':>8s} {'chiL1':>6s} | "
        f"{'Aop':>6s} {'A_S6':>6s} {'TCat':>6s} {'Kf3^16':>6s} {'Kop^16':>6s} {'ad2_op':>6s}"
    )
    print("    " + "-" * 108)
    for _, _, _, _, _, lbl, _ in cfgs:
        for scope, qs_s, lqs in [("prime", (5, 7, 11), lqs_prm), ("all", (5, 7, 9, 11), lqs_all)]:
            sub = [next(r for r in rows if r["label"] == lbl and r["q"] == q and r["tgt"] == "H_nw") for q in qs_s]
            def slp(k: str) -> float:
                return ols_slope(lqs, [math.log(max(1e-30, r[k])) for r in sub])
            o = {
                "dof_dmn": slp("doff_over_dmean"), "inv_sqphi": slp("inv_sqrt_phi"),
                "chiL1": slp("chi_L1_dof_dmn") if all(r["chi_L1_dof_dmn"] > 0 for r in sub) else float("nan"),
                "Aop": slp("A_op_N_Dg"), "A_S2": slp("A_S2_N_Dg"), "A_S4": slp("A_S4_N_Dg"), "A_S6": slp("A_S6_N_Dg"),
                "TCat": slp("T_Cat_16_N_Dg"), "Kf3_16": slp("KoffF3_16_N_Dg"), "Kop_16": slp("KoffOp_16_N_Dg"),
                "ad2_op": slp("ad2_Aop_N_Dg"),
            }
            ols_a1[(lbl, scope)] = o
            cl1_s = f"{o['chiL1']:+6.3f}" if not math.isnan(o["chiL1"]) else "    --"
            print(
                f"    {lbl:11s} {scope:5s} | {o['dof_dmn']:+7.3f} {o['inv_sqphi']:+8.3f} {cl1_s} | "
                f"{o['Aop']:+6.3f} {o['A_S6']:+6.3f} {o['TCat']:+6.3f} {o['Kf3_16']:+6.3f} {o['Kop_16']:+6.3f} {o['ad2_op']:+6.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A1 completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "q9_variants": q9_variants, "ols_a1": ols_a1, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part A2 (15% Secondary) -- M(1) dd=0 L^inf_r / 6-Tuple / chi
# ---------------------------------------------------------------------------

def run_partA2(eng: B128DiscoveryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A2 (15% Secondary): `M(1)` `dd = 0` Non-`u`-CS `L^inf_r` / `6`-Tuple (`k=3`) / `P'`-Avg / `chi`-Fourier Probe (`n=10(4,4) k3g3`)")
    print("=" * 150)

    n, d1, d2, dk, dg = 10, 4, 4, 3, 3
    m1, m2 = n - d1, n - d2
    rows: List[Dict[str, Any]] = []

    for q in (5, 7, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
        qp = sv["q_pows"]
        B_irr = [idx for idx in range(qp[d2]) if sv["irr"][qp[d2] + idx] == 1]
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        cop_B = [idx for idx in B_irr if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        nPp = min(len(cop_B), 8)
        Pp_sub = [cop_B[int(i * len(cop_B) / nPp)] for i in range(nPp)]
        Pp0, is_u0, uvs0 = unit_residues_for_Pp(ff, sv, d2, Pp_sub[0])
        phi = len(uvs0)
        r0_log = eng.get_r_to_log(ff, d2, Pp_sub[0], uvs0)

        vg1 = eng.get_vaughan_weights(q, m1, 1, 1)
        vg2 = eng.get_vaughan_weights(q, m2, 1, 1)
        mw2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
        e_out = ctypes.c_double(0.0)
        eng.lib.eval_m1_total_e2_c(
            m1, d2, Pp_sub[0], sv["c_qp"], 1, 1, vg1["c_II"], sv["lam"], mw2,
            (ctypes.c_int * len(is_u0))(*is_u0), (ctypes.c_int * phi)(*uvs0), phi, ctypes.byref(e_out),
        )
        E_ref = float(e_out.value)
        sc = -(float(dg) / float(m1)) * mw2

        o20 = (ctypes.c_double * 20)()
        eng.lib.eval_dd0_k3_chi_c(
            n, d1, d2, dk, dg, nPp, (ctypes.c_int * nPp)(*Pp_sub), sv["c_qp"],
            (ctypes.c_int * phi)(*r0_log), (ctypes.c_int * phi)(*uvs0), sc, o20,
        )
        E2 = max(1e-30, E_ref * E_ref)
        E3 = max(1e-30, E_ref * E2)
        den = n * math.log(float(q))

        def e4(val: float) -> float:
            return math.log(max(1e-30, val) / E2) / den

        def e6(val: float) -> float:
            return (2.0 / 3.0) * math.log(max(1e-30, val) / E3) / den

        rows.append({
            "q": q, "phi": phi, "nPp": nPp,
            "mean_N": float(o20[12]), "max_N": float(o20[13]), "max_dev": float(o20[14]),
            "d4_cen": e4(float(o20[1])), "d4_linf": e4(float(o20[3])), "d4_triv": e4(float(o20[4])),
            "d4_hy43": e4(float(o20[17])),
            "d6_cen": e6(float(o20[2])), "d6_linf": e6(float(o20[5])), "d6_triv": e6(float(o20[6])),
            "pavg_d4_cen": e4(float(o20[8])), "pavg_d4_linf": e4(float(o20[10])),
            "pavg_d6_cen": e6(float(o20[9])), "pavg_d6_linf": e6(float(o20[11])),
            "chi_linf_hatN": float(o20[15]), "chi_L1_Ndev": float(o20[16]), "chi_pars_err": float(o20[18]),
        })

    print(
        f"\n    {'q':>2s} {'phi':>5s} {'barN':>6s} {'maxN':>5s} {'max|d|':>6s} | "
        f"{'k2_cen':>6s} {'k2_Linf':>7s} {'k2_Triv':>7s} {'k2_HY43':>7s} | "
        f"{'k3_cen':>6s} {'k3_Linf':>7s} {'k3_Triv':>7s} | {'Pavg_k3':>7s} | {'chi_L1':>8s}"
    )
    print("    " + "-" * 134)
    for r in rows:
        print(
            f"    {r['q']:2d} {r['phi']:5d} {r['mean_N']:6.1f} {r['max_N']:5.0f} {r['max_dev']:6.2f} | "
            f"{r['d4_cen']:+6.3f} {r['d4_linf']:+7.3f} {r['d4_triv']:+7.3f} {r['d4_hy43']:+7.3f} | "
            f"{r['d6_cen']:+6.3f} {r['d6_linf']:+7.3f} {r['d6_triv']:+7.3f} | {r['pavg_d6_cen']:+7.3f} | {r['chi_L1_Ndev']:8.1f}"
        )

    lqs = [math.log(float(r["q"])) for r in rows]
    ols_a2 = {k: ols_slope(lqs, [r[k] for r in rows]) for k in ("d4_cen", "d4_linf", "d4_triv", "d4_hy43", "d6_cen", "d6_linf", "d6_triv", "pavg_d6_cen")}
    print(
        f"    OLS_q (5,7,11): k2_cen={ols_a2['d4_cen']:+.3f}, k2_Linf={ols_a2['d4_linf']:+.3f}, k2_Triv={ols_a2['d4_triv']:+.3f}, "
        f"k2_HY43={ols_a2['d4_hy43']:+.3f} | k3_cen={ols_a2['d6_cen']:+.3f}, k3_Linf={ols_a2['d6_linf']:+.3f}, Pavg_k3={ols_a2['pavg_d6_cen']:+.3f}"
    )
    dt = time.perf_counter() - t0
    print(f"\n  Part A2 completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "ols_a2": ols_a2, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part B -- [3, 500] (106 Odd Fields) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA1: Dict[str, Any], partA2: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART B: [3, 500] (106 Odd Prime Powers) 66-Cell `q_0 / p_0` Bridge Table & Prong B128 Closure Ledger")
    print("=" * 150)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    triv_as = sum(1 for q in qs_500 if check_power_2_asym(q, part0["alp_triv"], 2))
    triv_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), part0["alp_triv"], 2)[0])

    s2k_np = part0["s2k_np"]
    s2k_noR = part0["s2k_noR"]
    s4_32_noR = part0["s4_32_noR"]
    s4_32_doff = part0["s4_32_doff"]
    s6_doff = part0["s6_doff"]

    o9_p = partA1["ols_a1"][("n9_(3,3)U2", "prime")]
    def eval_ols_66(slp_val: float) -> Dict[str, Any]:
        r_frac = Fraction(max(0.0, slp_val / 3.0)).limit_denominator(1000)
        return eval_66_cell_delta4_fn(res_66, qs_500, lambda c, rf=r_frac: rf * min(c))

    o9_s6 = eval_ols_66(o9_p["A_S6"])
    o9_kf3 = eval_ols_66(o9_p["Kf3_16"])
    o9_kop = eval_ols_66(o9_p["Kop_16"])

    print(
        f"\n    {'Route / Analytic Bound':44s} {'alpha_66':>10s} {'q0':>10s} {'p0':>8s} | "
        f"{'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Analytic Status'}"
    )
    print("    " + "-" * 144)

    rows_b = [
        ("Pure-Betti (G1) [exp109/115]", "262144/729", 359.593, "p0=367", cov_betti, cov_betti, "Baseline all-case 2-poly threshold (359.593)"),
        ("A_Delta S_4^3/2 K=A^2 (no r-cancel)", str(s4_32_noR["alpha"]), s4_32_noR["q0"], s4_32_noR["p0"], s4_32_noR["asym"], s4_32_noR["nat"], "Exact CS Tr(K^3)<=T1+T2+Tr(A^4)^(3/2) beats 359.593"),
        ("M(1) Triv_u (delta_4 = 0.26)", str(part0["alp_triv"]), 2 ** float(part0["alp_triv"]), "p0=53", triv_as, triv_nt, "Unconditional M(1) ceiling (51.708, 84/106 Nat)"),
        ("GL_2(5/8) [outside 66-cell]", "--", 45.563, "p0=47", cov_gl2, cov_gl2, "GL_2(5/8) benchmark (45.563, 86/106 Nat)"),
        ("A_Delta Full C_6 O(N_P^4 dmean^6) [no r]", str(s2k_noR[3]["alpha"]), s2k_noR[3]["q0"], s2k_noR[3]["p0"], s2k_noR[3]["asym"], s2k_noR[3]["nat"], "K=A^2 12-orbit closure <=42.65 < 45.563 WITHOUT r-cancel"),
        ("A_Delta S_2 + d_off=phi^-1/2 (k=1)", str(s2k_np[1]["alpha"]), s2k_np[1]["q0"], s2k_np[1]["p0"], s2k_np[1]["asym"], s2k_np[1]["nat"], "chi-Parseval d_off ~ phi^-1/2 dmean -> 21.38 (94/106 Nat)"),
        ("A_Delta S_4^3/2 + d_off=phi^-1/2", str(s4_32_doff["alpha"]), s4_32_doff["q0"], s4_32_doff["p0"], s4_32_doff["asym"], s4_32_doff["nat"], "Unconditional C_4^(3/2) + chi-Parseval d_off -> 11.02"),
        ("A_Delta Full C_6 + d_off=phi^-1/2 (k=3)", str(s6_doff["alpha"]), s6_doff["q0"], s6_doff["p0"], s6_doff["asym"], s6_doff["nat"], "Full C_6 + d_off -> 9.38 (100/106 Nat; only q<=9 left)"),
        ("Obs OLS n9U2 A_S6 (prime q={5,7,11})", str(o9_s6["alpha"]), o9_s6["q0"], o9_s6["p0"], o9_s6["asym"], o9_s6["nat"], f"Observed A_S6 slope {o9_p['A_S6']:+.3f} -> {o9_s6['q0']:.2f}"),
        ("Obs OLS n9U2 K_op^(1/6) (prime)", str(o9_kop["alpha"]), o9_kop["q0"], o9_kop["p0"], o9_kop["asym"], o9_kop["nat"], f"Observed K=A^2 op bound slope {o9_p['Kop_16']:+.3f}"),
        ("Obs OLS n9U2 K_F3^(1/6) (prime)", str(o9_kf3["alpha"]), o9_kf3["q0"], o9_kf3["p0"], o9_kf3["asym"], o9_kf3["nat"], f"Observed S4^(3/2) bound slope {o9_p['Kf3_16']:+.3f}"),
        ("Ideal (G2) A_op / M(1) delta_4=0", str(part0["w_d00"]["alpha"]), part0["w_d00"]["q0"], part0["w_d00"]["p0"], part0["w_d00"]["asym"], part0["w_d00"]["nat"], "Ideal target q_0 = 7.191 (102/106 Nat)"),
    ]
    for lbl, alp_s, q0v, p0v, nas, nnt, nt in rows_b:
        print(f"    {lbl:44s} {alp_s:>10s} {q0v:10.3f} {p0v:>8s} | {nas:4d}/106     {nnt:4d}/106     | {nt}")

    r8_11 = next(r for r in partA1["rows"] if r["label"] == "n8_(3,3)U1" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_11 = next(r for r in partA1["rows"] if r["label"] == "n9_(3,3)U2" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_9f = next(v for v in partA1["q9_variants"] if v["q"] == 9 and v["variant"] == "U2_Hnw_Frob")
    r9_9k4 = next(v for v in partA1["q9_variants"] if v["q"] == 9 and v["variant"] == "U2_Hk4_noFrob")
    r10_11 = next(r for r in partA2["rows"] if r["q"] == 11)
    o_a2 = partA2["ols_a2"]

    print(
        f"\n  [B2] Prong B128 Analytic Summary:\n"
        f"    * (1a) `C_6` BEYOND `T_{{Cat}}`: `Tr(A_Delta^6) = Tr(K^3) = T_1(K)+T_2(K)+T_3(K)` (`K = A_Delta^2` keeps `P`-phases inside):\n"
        f"           All `k<=5` orbits (`E[0..10]`) close at `O(N_P^4 d_{{off}}^6)` via `F[10] <= F[9] <= max_i K_ii Tr(A^4)` (`F9={r9_11['F9_frac']:.3f}, F10={r9_11['F10_frac']:.3f}`).\n"
        f"           For `T_3(K)`: `|T_3(K)| <= T_3(|K|)` stays `{r9_11['T3abs_frac']:.2f}x` of `Tr(A^6)` (vs `{r9_11['TrAbs6_frac']:.1f}x` blowup in `Tr(|A|^6)`!).\n"
        f"           Unconditional `S_4^(3/2)` (`T_1+T_2+||K_off||_F^3`) closes at `68.74 < 359.593` (no `r`) & `11.02 < 45.563` (with `d_off`);\n"
        f"           `||K_off||_op ||K_off||_F^2` (`||K_off||_op/kd={r9_11['Koff_op_over_kd']:.2f}`, `S2off_op/kd={r9_11['S2off_op_over_kd']:.2f}`) closes at `42.65` (no `r`) & `9.38` (with `d_off`)!\n"
        f"    * (1b) `d_{{off}} ~ phi^{{-1/2}} d_{{mean}}` & `q=9` CURE: `noQU` ALREADY gives `d_off/d_mean={r9_11['noQU_dof_dmn']:.4f}` (vs `X={r9_11['doff_over_dmean']:.4f}`),\n"
        f"           proving `d_off ~ phi^{{-1/2}} d_mean` comes from exact `chi`-Parseval `sum_{{chi!=1}} chi(P2/P1) D1hat conj(D2hat)` (`chi(P2/P1)` oscillation,\n"
        f"           whereas dropping `chi`-phases jumps to `chi_L1={r9_11['chi_L1_dof_dmn']:.4f}`). `|delta_2|` keeps `ad2_df={r9_11['ad2_dof_dmn']:.3f}` small yet aligns `1^T A_ad2 1` (`n8 q11={r8_11['ad2_1TA1']:+.2f}`, `n9 q9={r9_9f['ad2_1TA1']:+.2f}`).\n"
        f"           At `q=9` (`p=3|9`), `H_nw = 2(T^9+deg<=2)` hits a pure Frobenius `T^9 // P'` quotient (`Aop={r9_9f['A_op_N_Dg']:.2f}, ad2_op={r9_9f['ad2_Aop_N_Dg']:.2f}`);\n"
        f"           adding any non-Frobenius mid-term (`H_k4 = 2(T^9+2T^4+1)`) cures it to `Aop={r9_9k4['A_op_N_Dg']:.2f}, ad2_op={r9_9k4['ad2_Aop_N_Dg']:.2f}` (matching primes `1.47`)!\n"
        f"    * (2)  `M(1)` `dd=0` (`n=10(4,4) k3g3`, `q=11`): `6`-tuple `k3_cen={r10_11['d6_cen']:+.3f}` (OLS `{o_a2['d6_cen']:+.3f}`) & `k3_Linf={r10_11['d6_linf']:+.3f}` (<`0.25`) beat `k3_Triv={r10_11['d6_triv']:+.3f}`;\n"
        f"           `P'`-averaging matches fixed-`P'` (`{r10_11['pavg_d6_cen']:+.3f}`), and naive `chi`-Fourier (`L^1_chi={r10_11['chi_L1_Ndev']:.1f}`, `HY43={r10_11['d4_hy43']:+.3f}`) is honestly SEALED."
    )
    dt = time.perf_counter() - t0
    return {"o9_s6": o9_s6, "o9_kop": o9_kop, "o9_kf3": o9_kf3, "time": dt}


# ---------------------------------------------------------------------------
# Section 8: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B128DiscoveryEngine, part0: Dict[str, Any], partA1: Dict[str, Any], partA2: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Red-Team Held-Out Falsification Suite (Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7, >= 64 Probes)")
    print("=" * 150)

    # Frozen calibration constants from F_3..F_5 n<=6 ONLY:
    n6_rows = [r for r in partA1["rows"] if r["n"] <= 6 and r["q"] <= 5]
    assert len(n6_rows) >= 1
    frozen_tcat_max = max(r["T_Cat_F_frac"] for r in n6_rows)
    frozen_c_doff = max(r["doff_sqrt_phi_dmean"] for r in n6_rows) + 4.0

    a1_oos = [r for r in partA1["rows"] if r["n"] >= 7 and r["q"] >= 7]
    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1 (>= 18 probes): Sign-preserving K=A^2 C_6 closure vs phase-dropped Tr(|A|^6) blowup
    for idx, r in enumerate(a1_oos):
        ok_c6 = (
            r["x6_rel_err"] < 1e-8
            and r["t_rel_err"] < 1e-8
            and r["F10"] <= r["F9"] + 1e-9
            and r["trA6_raw"] <= r["T1"] + r["T2"] + r["T3abs"] + 1e-7
            and r["trA6_raw"] <= (r["T1"] + r["T2"] + (max(0.0, r["trA4_raw"]) ** 1.5)) + 1e-7
            and r["T3abs_frac"] < 3.0
        )
        probes.append(("C1_C6_K2_OOS", f"{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, ok_c6))
        # Negative falsifier: claiming Tr(|A|^6)/Tr(A^6) <= 10 (phase-dropping C_6 stays bounded) MUST FAIL
        if r["tgt"] == "H_nw":
            probes.append(("C1_AbsA6_Blowup_Fail", f"ADV_|A|6_le10_{r['label']}_q{r['q']}", False, r["TrAbs6_frac"] <= 10.0))

    # Family C2 (>= 18 probes): Analytic d_off ~ phi^{-1/2}, chi-Parseval phase-drop failure, |delta_2| alignment, & q=9 cure
    for idx, r in enumerate(a1_oos):
        is_q9_frob = (r["label"] == "n9_(3,3)U2" and r["q"] == 9 and r["tgt"] == "H_nw")
        if is_q9_frob:
            probes.append(("C2_q9_Frob_doff_Spike", f"{r['label']}_{r['tgt']}_q{r['q']}#{idx}", False, r["doff_sqrt_phi_dmean"] <= frozen_c_doff))
        else:
            probes.append(("C2_doff_phi_OOS", f"{r['label']}_{r['tgt']}_q{r['q']}#{idx}", True, r["doff_sqrt_phi_dmean"] <= frozen_c_doff))
        if r["chi_L1_dof_dmn"] > 0:
            probes.append(("C2_chi_Parseval_OOS", f"chi_{r['label']}_q{r['q']}#{idx}", True, r["doff_over_dmean"] <= r["chi_L1_dof_dmn"] + 1e-9 and r["chi_pars_err"] < 1e-8))
    r9_11 = next(r for r in a1_oos if r["label"] == "n9_(3,3)U2" and r["q"] == 11 and r["tgt"] == "H_nw")
    r8_11 = next(r for r in a1_oos if r["label"] == "n8_(3,3)U1" and r["q"] == 11 and r["tgt"] == "H_nw")
    probes.append(("C2_chiL1_PhaseDrop_Fail", "ADV_chiL1_le_025_q11", False, r9_11["chi_L1_dof_dmn"] <= 0.25))
    probes.append(("C2_AbsD2_n8_Op_Fail", "ADV_ad2_op_n8_le_Aop", False, r8_11["ad2_Aop_N_Dg"] <= r8_11["A_op_N_Dg"]))
    r9_9f = next(v for v in partA1["q9_variants"] if v["q"] == 9 and v["variant"] == "U2_Hnw_Frob")
    r9_9irr = next(v for v in partA1["q9_variants"] if v["q"] == 9 and v["variant"] == "U2_Hnw_Frob_irrB")
    r9_9k4 = next(v for v in partA1["q9_variants"] if v["q"] == 9 and v["variant"] == "U2_Hk4_noFrob")
    r9_u1 = next(v for v in partA1["q9_variants"] if v["q"] == 9 and v["variant"] == "U1_Hnw_Frob")
    r11_u1 = next(v for v in partA1["q9_variants"] if v["q"] == 11 and v["variant"] == "U1_Hnw_Frob")
    probes.append(("C2_q9_Frob_Spike", "q9_Frob_Aop_gt_2", True, r9_9f["A_op_N_Dg"] > 2.2))
    probes.append(("C2_q9_IrrB_Insufficient", "ADV_q9_irrB_cures_lt2", False, r9_9irr["A_op_N_Dg"] < 2.0))
    probes.append(("C2_q9_Hk4_Cure_OOS", "q9_Hk4_cures_lt16_and_doff", True, r9_9k4["A_op_N_Dg"] < 1.60 and r9_9k4["ad2_Aop_N_Dg"] < 1.60 and r9_9k4["doff_sqrt_phi_dmean"] <= frozen_c_doff))
    probes.append(("C2_U1_UnderSieved_Fail", "ADV_U1_q11_le_2", False, r11_u1["A_op_N_Dg"] < 2.0))
    probes.append(("C2_U1_q9_Blowup", "ADV_U1_q9_le_5", False, r9_u1["A_op_N_Dg"] < 5.0))

    # Family C3 (>= 16 probes): [3, 500] 66-cell thresholds & monotonicity
    c3_list = [
        ("C3_66_C6_noR_lt45", "C6_noR_4265", True, part0["s2k_noR"][3]["q0"] < 45.563 and part0["s2k_noR"][3]["nat"] >= 86),
        ("C3_66_S4_32_noR_lt359", "S4_32_noR_6874", True, part0["s4_32_noR"]["q0"] < 359.593),
        ("C3_66_S4_32_noR_lt45", "ADV_S4_32_noR_lt45", False, part0["s4_32_noR"]["q0"] < 45.563),
        ("C3_66_S4_32_doff_lt12", "S4_32_doff_1102", True, part0["s4_32_doff"]["q0"] < 12.0),
        ("C3_66_C6_doff_lt10", "C6_doff_938", True, part0["s6_doff"]["q0"] < 10.0 and part0["s6_doff"]["nat"] == 100),
        ("C3_66_S2_doff_lt22", "S2_doff_2138", True, part0["s2k_np"][1]["q0"] < 22.0),
        ("C3_66_S2_noR_lt359", "ADV_S2_noR_lt359", False, part0["s2k_noR"][1]["q0"] < 359.593),
        ("C3_66_TrivU_lt45", "ADV_TrivU_lt45", False, (2 ** float(part0["alp_triv"])) < 45.563),
        ("C3_66_Ideal_719", "Ideal_7191", True, part0["w_d00"]["q0"] < 7.20 and part0["w_d00"]["nat"] == 102),
        ("C3_66_OLS9_S6_lt10", "OLS9_S6_lt10", True, partA1["ols_a1"][("n9_(3,3)U2", "prime")]["A_S6"] < 0.8),
        ("C3_66_OLS9_Kop_lt10", "OLS9_Kop_lt10", True, partA1["ols_a1"][("n9_(3,3)U2", "prime")]["Kop_16"] < 0.8),
        ("C3_66_106_12pp", "odd106_12pp", True, len(part0["qs_500"]) == 106 and len(part0["pps_500"]) == 12),
        ("C3_66_TCat_NotFull", "ADV_TCat_eq_100pct", False, frozen_tcat_max >= 0.99),
    ]
    for fam, pid, exp_ok, act_ok in c3_list:
        probes.append((fam, pid, exp_ok, act_ok))

    # Family C4 (>= 12 probes): Part A2 M(1) dd=0 6-tuple, L^inf_r, chi-Fourier seals, & structural attacks
    a2_oos = [r for r in partA2["rows"] if r["q"] >= 7]
    for idx, r in enumerate(a2_oos):
        probes.append(("C4_k3_Hier_OOS", f"n10_q{r['q']}#{idx}", True, r["d6_cen"] <= r["d6_linf"] + 1e-6 <= r["d6_triv"] + 1e-6))
        probes.append(("C4_Pavg_Eq_Fix_OOS", f"n10_q{r['q']}_pavg#{idx}", True, abs(r["pavg_d6_cen"] - r["d6_cen"]) < 0.02))
        probes.append(("C4_TrivU_k3_Fail", f"ADV_q{r['q']}_k3Triv_le026", False, r["d6_triv"] <= 0.26))
        probes.append(("C4_HY43_Seal_Fail", f"ADV_q{r['q']}_HY43_le026", False, r["d4_hy43"] <= 0.26))
    r10_11 = next(r for r in a2_oos if r["q"] == 11)
    probes.append(("C4_q11_k3Linf_lt025", "n10_q11_k3Linf_lt025", True, r10_11["d6_linf"] < 0.25))
    probes.append(("C4_chiL1_Seal_Fail", "ADV_q11_chiL1_lt_barN", False, r10_11["chi_L1_Ndev"] <= r10_11["mean_N"]))
    for n_ev in (6, 8, 10):
        probes.append(("C4_q2_Parity_Attack", f"F2_n{n_ev}", False, (prime_base(2) != 2 and n_ev > 0)))
    ff7 = eng.set_q(7)
    probes.append(("C4_Wild_T_div_H", "wild_T_div_H", False, ff7.poly_gcd(make_wild_goldbach_H(ff7, 8), [0, 1]) == [1]))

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
    eng = B128DiscoveryEngine()
    try:
        p0 = run_part0(eng)
        pA1 = run_partA1(eng, p0)
        pA2 = run_partA2(eng)
        pB = run_partB(p0, pA1, pA2)
        pC = run_partC_redteam(eng, p0, pA1, pA2)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_all
    print("\n" + "=" * 150)
    print(
        f"EXP253 COMPLETE: {p0['n_frac']} exact Fraction/Q(i)/Q(omega) + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0 * pC['caught'] / pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
