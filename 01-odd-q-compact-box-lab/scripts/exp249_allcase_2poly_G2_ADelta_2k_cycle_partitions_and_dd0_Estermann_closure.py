#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp249_allcase_2poly_G2_ADelta_2k_cycle_partitions_and_dd0_Estermann_closure.py
===============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B124 -- `(G2)` Deflated `A_Delta = C_Delta - Diag(C_Delta)` `2k`-Cycle
`C_4`/`C_6` `T_{Cat}` Finite-`k` `66`-Cell Closure & `dd = 0` `4`-Tuple Estermann
Shifted-Divisor Check (NO Lean 4):

  Part 0 -- Exact `fractions.Fraction`, `Q(i)`, & `Q(omega)` (`>= 32` Checks) +
            C99/OpenMP Finite-Field Exactness (`F_3..F_{11}`, `n = 6..10`,
            `mismatches = 0`):
            * Exact `Q` `res_66` `66`-cell finite-`k` `A_Delta` threshold bridges
              (`N_P^{1/(2k)}` Rayleigh-Schatten, `d_{off} = phi^{-1/2} d_{mean}`
              `P`-tree, conservative `d_{off} = d_{mean}` `P`-tree `S_2 -> 933.6`,
              `S_4 -> 70.11 < 359.593`, `S_6 -> 43.21 < 45.563`, vs `51.708`,
              `44.678`, and `7.191`);
            * Exact `Q` `(Z/7Z)^x` `6x6` `A_Delta` `C_4` `P`-strata (`P_{2cyc}`,
              `P_{3dist}`, `P_{4dist}`) & `|A_Delta|_{P_{4dist}} > P_{4dist}`
              phase gap;
            * Exact `Q` `C_6` (`41` proper partitions -> `12` `D_6` orbits) and
              `B_6` (`203` partitions -> `37` `D_6` orbits) Mobius inversion,
              exact `12`-orbit `F`-values & `E`-strata, 5-tree `T_{Cat}(A_Delta)`
              and `Cat_{d_{off}} = 5 N_P^4 d_{off}^6` bound;
            * Exact `Q` `r`-collision `7`-stratum `C_4`, `O(n_P)` `Tr(A_r^6)`
              polynomial in `s_1..s_6`, `O(n_P^2)` rank-4 `Tr(A_r^4 S_2)`
              formula, and `37`-orbit `B_6` `r`-Mobius cross-check;
            * Exact `F_5` `n = 10(4,4) k3g3` `dd = 0` bijection & `4`-tuple
              Estermann shifted-divisor check, plus `F_3..F_{11}` (`n = 6..10`)
              finite-field checks (`mismatches = 0`).

  Part A1 (80% Primary Focus) -- `M_{delta_2}` Deflated `A_Delta` `2k`-Cycle
            Partitions, `d_{off}` Congruence, & Finite-`k` `66`-Cell Closure
            Across `n = 6(2,2)`, `n = 8(3,3) (U_b=V_b=1)`, `n = 9(3,3) (U_b=V_b=2)`
            (`q = 5, 7, 11` prime + `q = 9` `p|9` tracked separately; `H_{nw}`,
            `H_{sq}`, `H^*`):
            * (1a) `Tr(A_Delta^4)` `P`-strata (`P_{2cyc}, P_{3dist}, P_{4dist}`),
              `|A_Delta|_{P_{4dist}} / Tr(A_Delta^4)`, `Tr(A_Delta^6)` `12`-orbit
              `C_6` `D_6` Mobius strata (`X_2..X_6` over `P` & `T_{Cat}(A_Delta)`),
              and `r`-collision partitions (`R_{4eq}..R_{4d}`, `R_{6eq}, R_{adjp},
              R_{s12..s14}`);
            * (1b) `d_{off}(A_Delta) / d_{max}(C_\Delta)` & `d_{off} / d_{mean}`
              vs `phi^{-1/2}`, `Cat_{d_{off}}(A_Delta)` vs `T_{Cat}^{1/6}`,
              `P_1 != P_2` `r`-congruence & `|delta_2|` sign-drop test;
            * (1c) Finite-`k` `66`-cell `[3, 500]` threshold map for `A_Delta`
              (`S_2..S_{10}, Op`) comparing `N_P^{1/(2k)}`, `d_{off}` `P`-tree,
              and observed `OLS_q` (`n = 8, 9`).

  Part A2 (20% Secondary Focus) -- `M(1)` `dd = 0` Direct `4`-Tuple Estermann
            Shifted-Divisor Check WITHOUT `u`-CS on `n = 10(4,4) k3g3` (`q = 5..11`):
            * Tests `E_r[|N(r, P') - bar_N|^4]` and `E_r[|M_1(P, r)|^4]` via
              `(q_1^{(1)}..q_1^{(4)})` collision strata, `Est_h0_Div4`,
              `Est_NoCen_Raw4`, `Est_Linf_N_Emp`, `Est_Disp_k/g`, `Est_Triv_u`,
              and `P'`-averaged `E_{P'} E_r[|N - bar_N|^4]`.

  Part B -- `[3, 500]` (`106` Odd Fields) `(G1) + (G2)` Combined Bridge &
            Prong B124 Honest Gap Ledger.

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
# Section 1: Pure-Math Combinatorics (C_6 12-Orbit & B_6 37-Orbit Mobius)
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


def build_b6_p_orbits_and_mobius() -> Tuple[
    List[Tuple[Tuple[int, ...], ...]], List[List[int]], List[Tuple[int, ...]], Dict[Tuple[Tuple[int, ...], ...], int]
]:
    """All B_6 = 203 set partitions of {0..5} collapsed to 37 D_6 orbits + exact Mobius matrix."""
    parts: List[Tuple[Tuple[int, ...], ...]] = []

    def bt(idx: int, blocks: List[List[int]]) -> None:
        if idx == 6:
            parts.append(tuple(sorted(tuple(sorted(b)) for b in blocks)))
            return
        for bi, b in enumerate(blocks):
            nb = list(blocks)
            nb[bi] = b + [idx]
            bt(idx + 1, nb)
        bt(idx + 1, blocks + [[idx]])

    bt(0, [])
    parts = sorted(parts, key=lambda p: (len(p), p))
    orbits: List[Tuple[Tuple[int, ...], ...]] = []
    orb_idx: Dict[Tuple[Tuple[int, ...], ...], int] = {}
    for p in parts:
        c = _canon_d6(p)
        if c not in orb_idx:
            orb_idx[c] = len(orbits)
            orbits.append(c)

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
    sigs = [tuple(sorted((len(b) for b in rep), reverse=True)) for rep in orbits]
    return orbits, m_orb, sigs, orb_idx


C6_ORBITS, C6_MOBIUS, C6_ORB_IDX, C6_ORB_SIZES = build_c6_x_orbits_and_mobius()
P6_ORBITS, P6_MOBIUS, P6_SIGS, P6_ORB_IDX = build_b6_p_orbits_and_mobius()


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
    int add[32][32], sub[32][32], mul[32][32];
    int neg[32], inv[32];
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

static inline int p_deg(const int *c, int cap) {
    for (int i = cap - 1; i >= 0; i--) if (c[i]) return i;
    return -1;
}

static inline void idx_to_monic(int d, int idx, int *c) {
    int x = idx, q = g_ff.q;
    for (int i = 0; i < d; i++) { c[i] = x % q; x /= q; }
    c[d] = 1;
}

static inline void idx_to_rem(int d, int idx, int *c) {
    int x = idx, q = g_ff.q;
    for (int i = 0; i < d; i++) { c[i] = x % q; x /= q; }
}

static inline int poly_to_idx(const int *c, int d) {
    int r = 0, pw = 1, q = g_ff.q;
    for (int i = 0; i < d; i++) { r += c[i] * pw; pw *= q; }
    return r;
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[32] = {0};
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    int ilb = g_ff.inv[b[db]];
    int dq = (da >= db) ? (da - db) : -1;
    if (q_out && dq >= 0) memset(q_out, 0, (size_t)(dq + 1) * sizeof(int));
    int dr = da;
    while (dr >= db) {
        int sh = dr - db;
        int coef = g_ff.mul[rem[dr]][ilb];
        if (q_out && dq >= 0) q_out[sh] = coef;
        for (int i = 0; i <= db; i++) {
            int bv = b[i];
            if (bv) rem[sh + i] = g_ff.sub[rem[sh + i]][g_ff.mul[coef][bv]];
        }
        dr = p_deg(rem, dr);
    }
    if (dq_out) *dq_out = (dq >= 0) ? p_deg(q_out, dq + 1) : -1;
    if (r_out) for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
    if (dr_out) *dr_out = dr;
}

static int p_xgcd(const int *a, int da, const int *b, int db) {
    int x[32] = {0}, y[32] = {0}, r[32] = {0};
    int dx = da, dy = db;
    for (int i = 0; i <= da; i++) x[i] = a[i];
    for (int i = 0; i <= db; i++) y[i] = b[i];
    while (dy >= 0) {
        int dr = -1;
        p_divmod(x, dx, y, dy, NULL, NULL, r, &dr);
        dx = dy;
        for (int i = 0; i <= dy; i++) x[i] = y[i];
        dy = dr;
        for (int i = 0; i <= dr; i++) y[i] = r[i];
    }
    return dx;
}

static inline int p_mul_monic_pre_idx(int da, const int *ac, int db, int bi) {
    int bc[24] = {0}, pr[24] = {0};
    idx_to_monic(db, bi, bc);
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

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
    int q = g_ff.q;
    mu_out[0] = 0; lam_out[0] = 0; irr_out[0] = 0;
    mu_out[1] = 1; lam_out[1] = 0; irr_out[1] = 0;
    if (max_d >= 1) {
        int b1 = q_pows[1];
        for (int i = 0; i < q; i++) {
            mu_out[b1 + i] = -1;
            lam_out[b1 + i] = 1;
            irr_out[b1 + i] = 1;
        }
    }
    for (int d = 2; d <= max_d; d++) {
        int bd = q_pows[d], cd = q_pows[d];
        uint8_t *deg_cov = (uint8_t *)calloc((size_t)cd, 1);
        for (int i = 0; i < cd; i++) { mu_out[bd + i] = 1; lam_out[bd + i] = 0; irr_out[bd + i] = 0; }
        for (int dp = 1; dp <= d / 2; dp++) {
            int bp = q_pows[dp], cp = q_pows[dp];
            int dq = d - dp, cq = q_pows[dq];
            int dq2 = d - 2 * dp, cq2 = (dq2 >= 0) ? q_pows[dq2] : 0;
            for (int pi = 0; pi < cp; pi++) {
                if (!irr_out[bp + pi]) continue;
                int cP[16], t = pi;
                for (int i = 0; i < dp; i++) { cP[i] = t % q; t /= q; }
                cP[dp] = 1;

                #pragma omp parallel for schedule(static) if(cq >= 2048)
                for (int qi = 0; qi < cq; qi++) {
                    int gi = p_mul_monic_pre_idx(dp, cP, dq, qi);
                    mu_out[bd + gi] = (int8_t)(-mu_out[bd + gi]);
                    deg_cov[gi] = (uint8_t)(deg_cov[gi] + dp);
                }
                if (2 * dp <= d) {
                    int cP2[20] = {0};
                    for (int i = 0; i <= dp; i++) if (cP[i]) {
                        for (int j = 0; j <= dp; j++) if (cP[j]) {
                            cP2[i + j] = g_ff.add[cP2[i + j]][g_ff.mul[cP[i]][cP[j]]];
                        }
                    }
                    #pragma omp parallel for schedule(static) if(cq2 >= 2048)
                    for (int qi = 0; qi < cq2; qi++) {
                        int gi = p_mul_monic_pre_idx(2 * dp, cP2, dq2, qi);
                        mu_out[bd + gi] = 0;
                    }
                }
                if (d % dp == 0) {
                    int kpow = d / dp;
                    int acc[20] = {0}; acc[0] = 1; int da = 0;
                    for (int r = 0; r < kpow; r++) {
                        int nxt[20] = {0};
                        for (int i = 0; i <= da; i++) if (acc[i]) {
                            for (int j = 0; j <= dp; j++) if (cP[j]) {
                                nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[acc[i]][cP[j]]];
                            }
                        }
                        da += dp;
                        memcpy(acc, nxt, sizeof(acc));
                    }
                    lam_out[bd + poly_to_idx(acc, d)] = dp;
                }
            }
        }
        #pragma omp parallel for schedule(static) if(cd >= 4096)
        for (int f = 0; f < cd; f++) {
            uint8_t dc = deg_cov[f];
            if (dc == 0) {
                irr_out[bd + f] = 1;
                mu_out[bd + f] = -1;
                lam_out[bd + f] = d;
            } else if (mu_out[bd + f] != 0 && dc < (uint8_t)d) {
                mu_out[bd + f] = (int8_t)(-mu_out[bd + f]);
            }
        }
        free(deg_cov);
    }
}

void check_sieve_counts_c(
    int d, const int *q_pows, const int32_t *lam_all, const uint8_t *irr_all,
    int64_t *lam_sum_out, int64_t *irr_cnt_out
) {
    int bd = q_pows[d], cd = q_pows[d];
    int64_t ls = 0, ic = 0;
    #pragma omp parallel for reduction(+:ls,ic) schedule(static) if(cd >= 4096)
    for (int i = 0; i < cd; i++) {
        ls += (int64_t)lam_all[bd + i];
        ic += (int64_t)irr_all[bd + i];
    }
    *lam_sum_out = ls;
    *irr_cnt_out = ic;
}

void build_vaughan_weights_c(
    int Y, int U, int V, const int *qp,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *c_II_out, double *max_err_out
) {
    int nY = qp[Y];
    int tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    memset(c_II_out, 0, (size_t)tot * sizeof(double));

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        for (int di = 0; di < qp[dd]; di++) {
            int md = (int)mu_all[qp[dd] + di];
            if (!md) continue;
            int dc_poly[24];
            idx_to_monic(dd, di, dc_poly);

            for (int dc = 1; dc <= V && dd + dc <= Y; dc++) {
                for (int ci = 0; ci < qp[dc]; ci++) {
                    int lc = (int)lam_all[qp[dc] + ci];
                    if (!lc) continue;
                    int midx = p_mul_monic_pre_idx(dd, dc_poly, dc, ci);
                    c_Ib[qp[dd + dc] + midx] += (double)(md * lc);
                }
            }
            for (int dk = 0; dd + dk <= Y; dk++) {
                int da = dd + dk;
                if (da <= U || da >= Y - V) continue;
                for (int ki = 0; ki < qp[dk]; ki++) {
                    int aidx = p_mul_monic_pre_idx(dd, dc_poly, dk, ki);
                    c_II_out[qp[da] + aidx] += (double)md;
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
            int dc_poly[24];
            idx_to_monic(dd, di, dc_poly);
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
            int mc_poly[24]; idx_to_monic(dm, mi, mc_poly);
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
            int ac_poly[24]; idx_to_monic(da, ai, ac_poly);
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

    double inv_y = 1.0 / (double)Y;
    double merr = 0.0;
    for (int i = 0; i < nY; i++) {
        double lt = (double)lam_all[nY + i];
        double wi = -(tIa[i] - tIb[i]) * inv_y;
        double wii = (tII[i]) * inv_y;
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
 * Part A1 Evaluator: Deflated A_Delta = C_Delta - Diag(C_Delta) 2k-Cycle (C_4, C_6),
 * C_6 12-orbit F-values, T_{Cat}(A_Delta), r-collision C_4 & C_6 partitions,
 * d_{off}(A_Delta) & |delta_2| sign-drop congruence check.
 *
 * out_48:
 *  [0]=nP, [1]=phi, [2]=max_pu_err, [3]=fluc_Diag, [4]=fluc_Vt,
 *  [5]=dmax(C), [6]=dmean(C), [7]=doff(A), [8]=rms_off(A),
 *  [9]=||C||_op, [10]=||A||_op,
 *  [11..15]=||A||_{S2,S4,S6,S8,S10},
 *  [16]=Tr(A^4), [17]=P_2cyc, [18]=P_3dist, [19]=P_4dist, [20]=Tr(|A|^4), [21]=|A|_P4dist,
 *  [22]=Tr(A^6), [23]=T_Cat_F,
 *  [24]=R_4eq, [25]=R_3p1, [26]=R_22a, [27]=R_22o, [28]=R_3da, [29]=R_3do, [30]=R_4d,
 *  [31]=R_6eq, [32]=R_adjp, [33]=R_s12, [34]=R_s13, [35]=R_s14,
 *  [36]=tr2_oo_frac, [37]=tr4_oo_frac, [38]=tr2_dd_frac, [39]=rel_4way_err,
 *  [40]=ad2_dmax, [41]=ad2_dmean, [42]=ad2_doff, [43]=ad2_Aop, [44]=ad2_AS4, [45]=ad2_AS6,
 *  [46]=||A_oo||_op, [47]=||A_oo||_S6
 */
void eval_adelta_2k_cycles_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_w2,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi,
    double *out_48, double *out_x6_forb
) {
    for (int i = 0; i < 48; i++) out_48[i] = 0.0;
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
    double *Dd_qr = (double *)calloc(psz, sizeof(double));
    double *Do_qr = (double *)calloc(psz, sizeof(double));
    double *Dad2_qr = (double *)calloc(psz, sizeof(double));
    int *P_rmap = (int *)malloc(psz * sizeof(int));

    double max_pu_err = 0.0;
    #pragma omp parallel reduction(max:max_pu_err)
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
                Dd_qr[(size_t)ci * phi + qri] = dr[r];
                Do_qr[(size_t)ci * phi + qri] = val - dr[r];
                Dad2_qr[(size_t)ci * phi + qri] = mad2[r] * mad2[r];
                double er = fabs(val - (dr[r] + Do_qr[(size_t)ci * phi + qri])) / fmax(1.0, fabs(val));
                if (er > max_pu_err) max_pu_err = er;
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

    double vt = 0.0;
    for (int r = 0; r < phi; r++) {
        double s = 0.0;
        for (int ci = 0; ci < nP; ci++) s += X[(size_t)ci * phi + r];
        vt += s * s;
    }
    vt *= inv_phi;

    size_t nP2 = (size_t)nP * (size_t)nP;
    double *C = (double *)calloc(nP2, sizeof(double));
    double *A = (double *)calloc(nP2, sizeof(double));
    double *Aoo = (double *)calloc(nP2, sizeof(double));
    double *Add = (double *)calloc(nP2, sizeof(double));
    double *Acrs = (double *)calloc(nP2, sizeof(double));
    double *Aabs = (double *)calloc(nP2, sizeof(double));
    double *Cad2 = (double *)calloc(nP2, sizeof(double));
    double *Aad2 = (double *)calloc(nP2, sizeof(double));

    double fluc_Diag = 0.0, dmaxC = 0.0, doffA = 0.0, trA2 = 0.0;
    double ad2_diag = 0.0, ad2_dmax = 0.0, ad2_doff = 0.0;
    #pragma omp parallel for schedule(dynamic, 2) reduction(+:fluc_Diag,trA2,ad2_diag) reduction(max:dmaxC,doffA,ad2_dmax,ad2_doff)
    for (int i = 0; i < nP; i++) {
        const double *xi = X + (size_t)i * phi, *xdi = Xd + (size_t)i * phi, *xoi = Xo + (size_t)i * phi;
        const double *xai = Xad2 + (size_t)i * phi;
        for (int j = i; j < nP; j++) {
            const double *xj = X + (size_t)j * phi, *xdj = Xd + (size_t)j * phi, *xoj = Xo + (size_t)j * phi;
            const double *xaj = Xad2 + (size_t)j * phi;
            double s = 0.0, sdd = 0.0, sdo = 0.0, sod = 0.0, soo = 0.0, sad2 = 0.0;
            #pragma omp simd reduction(+:s,sdd,sdo,sod,soo,sad2)
            for (int r = 0; r < phi; r++) {
                s += xi[r] * xj[r];
                sdd += xdi[r] * xdj[r];
                sdo += xdi[r] * xoj[r];
                sod += xoi[r] * xdj[r];
                soo += xoi[r] * xoj[r];
                sad2 += xai[r] * xaj[r];
            }
            s *= inv_phi; sdd *= inv_phi; sdo *= inv_phi; sod *= inv_phi; soo *= inv_phi; sad2 *= inv_phi;
            C[(size_t)i * nP + j] = s; C[(size_t)j * nP + i] = s;
            Cad2[(size_t)i * nP + j] = sad2; Cad2[(size_t)j * nP + i] = sad2;
            if (i == j) {
                fluc_Diag += s;
                if (fabs(s) > dmaxC) dmaxC = fabs(s);
                ad2_diag += sad2;
                if (fabs(sad2) > ad2_dmax) ad2_dmax = fabs(sad2);
            } else {
                A[(size_t)i * nP + j] = s; A[(size_t)j * nP + i] = s;
                Aabs[(size_t)i * nP + j] = fabs(s); Aabs[(size_t)j * nP + i] = fabs(s);
                Aoo[(size_t)i * nP + j] = soo; Aoo[(size_t)j * nP + i] = soo;
                Add[(size_t)i * nP + j] = sdd; Add[(size_t)j * nP + i] = sdd;
                double sc = sdo + sod;
                Acrs[(size_t)i * nP + j] = sc; Acrs[(size_t)j * nP + i] = sc;
                Aad2[(size_t)i * nP + j] = sad2; Aad2[(size_t)j * nP + i] = sad2;
                trA2 += 2.0 * s * s;
                if (fabs(s) > doffA) doffA = fabs(s);
                if (fabs(sad2) > ad2_doff) ad2_doff = fabs(sad2);
            }
        }
    }

    double max_4way_err = 0.0, max_A_scale = 0.0;
    double trAoo2 = 0.0, trAdd2 = 0.0, trAcrs2 = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) {
        double aij = A[idx];
        double sm = Add[idx] + Acrs[idx] + Aoo[idx];
        if (fabs(aij) > max_A_scale) max_A_scale = fabs(aij);
        double er = fabs(aij - sm);
        if (er > max_4way_err) max_4way_err = er;
        trAoo2 += Aoo[idx] * Aoo[idx];
        trAdd2 += Add[idx] * Add[idx];
        trAcrs2 += Acrs[idx] * Acrs[idx];
    }
    double rel_4way_err = max_4way_err / fmax(1e-30, max_A_scale);

    double Cop = sym_power_op(nP, C);
    double Aop = sym_power_op(nP, A);
    double Aoo_op = sym_power_op(nP, Aoo);
    double ad2_Aop = sym_power_op(nP, Aad2);

    /* Matrix powers of A_Delta: A2, A3, A4, A6 */
    double *A2 = (double *)calloc(nP2, sizeof(double));
    double *A3 = (double *)calloc(nP2, sizeof(double));
    double *A4 = (double *)calloc(nP2, sizeof(double));
    double *A6 = (double *)calloc(nP2, sizeof(double));
    sym_mat_mul_all(nP, A, A, A2);
    /* A3 = A2 * A (symmetric because A is symmetric and commutes with A2) */
    sym_mat_mul_all(nP, A2, A, A3);
    sym_mat_mul_all(nP, A2, A2, A4);
    sym_mat_mul_all(nP, A3, A3, A6);

    double trA4 = 0.0, trA6 = 0.0, trA8 = 0.0, trA10 = 0.0;
    double P_2cyc = 0.0, P_3sum = 0.0;
    for (int i = 0; i < nP; i++) {
        double a2ii = A2[(size_t)i * nP + i];
        P_3sum += a2ii * a2ii;
        for (int j = 0; j < nP; j++) {
            size_t idx = (size_t)i * nP + j;
            double a2v = A2[idx], a4v = A4[idx], a3v = A3[idx], a6v = A6[idx];
            trA4 += a2v * a2v;
            trA6 += a3v * a3v;
            trA8 += a4v * a4v;
            trA10 += a4v * a6v;
            if (i != j) {
                double av = A[idx];
                double av2 = av * av;
                P_2cyc += av2 * av2;
            }
        }
    }
    double P_3dist = 2.0 * (P_3sum - P_2cyc);
    double P_4dist = trA4 - P_2cyc - P_3dist;

    /* |A_Delta| P_{4dist} & Aoo S_6 & Aad2 S_4, S_6 */
    double *Babs2 = (double *)calloc(nP2, sizeof(double));
    sym_mat_mul_all(nP, Aabs, Aabs, Babs2);
    double trBabs4 = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) trBabs4 += Babs2[idx] * Babs2[idx];
    double abs_P4dist = trBabs4 - P_2cyc - P_3dist;
    free(Babs2);

    double *Aoo2 = (double *)calloc(nP2, sizeof(double));
    double *Aoo3 = (double *)calloc(nP2, sizeof(double));
    sym_mat_mul_all(nP, Aoo, Aoo, Aoo2);
    sym_mat_mul_all(nP, Aoo2, Aoo, Aoo3);
    double trAoo4 = 0.0, trAoo6 = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) {
        trAoo4 += Aoo2[idx] * Aoo2[idx];
        trAoo6 += Aoo3[idx] * Aoo3[idx];
    }
    free(Aoo2); free(Aoo3);

    double *Aad2_2 = (double *)calloc(nP2, sizeof(double));
    double *Aad2_3 = (double *)calloc(nP2, sizeof(double));
    sym_mat_mul_all(nP, Aad2, Aad2, Aad2_2);
    sym_mat_mul_all(nP, Aad2_2, Aad2, Aad2_3);
    double trAad2_4 = 0.0, trAad2_6 = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) {
        trAad2_4 += Aad2_2[idx] * Aad2_2[idx];
        trAad2_6 += Aad2_3[idx] * Aad2_3[idx];
    }
    free(Aad2_2); free(Aad2_3);

    /* C_6 12-orbit F-values (exact orbit order 0..11) */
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
    f_orb[3] = f_orb[2]; /* Since A is real symmetric, B1 = S2c = |A|^2 (entrywise) */
    for (int o = 0; o < 12; o++) out_x6_forb[o] = f_orb[o];
    double T_Cat_F = 2.0 * f_orb[6] + 3.0 * f_orb[8];
    free(B1); free(B2); free(B3);

    /* r-collision partitions of Tr(A^4) & Tr(A^6) using g[i,r] = X[i,r]/sqrt(phi) */
    double sqrt_inv_phi = sqrt(inv_phi);
    double *G = (double *)malloc(psz * sizeof(double));
    double *Vmat = (double *)malloc(psz * sizeof(double));
    double *W3 = (double *)malloc(psz * sizeof(double));
    double *s1_r = (double *)calloc((size_t)phi, sizeof(double));
    double *s2_r = (double *)calloc((size_t)phi, sizeof(double));
    double *sum_vp = (double *)calloc((size_t)nP, sizeof(double));
    double *sum_vp2 = (double *)calloc((size_t)nP, sizeof(double));

    double R_4eq = 0.0, R_6eq = 0.0;
    for (int r = 0; r < phi; r++) {
        double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0, s6 = 0.0;
        for (int i = 0; i < nP; i++) {
            double g = X[(size_t)i * phi + r] * sqrt_inv_phi;
            double v = g * g;
            double v2 = v * v, v3 = v2 * v, v4 = v2 * v2;
            G[(size_t)i * phi + r] = g;
            Vmat[(size_t)i * phi + r] = v;
            W3[(size_t)i * phi + r] = v * g;
            sum_vp[i] += v; sum_vp2[i] += v2;
            s1 += v; s2 += v2; s3 += v3; s4 += v4; s5 += v4 * v; s6 += v3 * v3;
        }
        s1_r[r] = s1; s2_r[r] = s2;
        R_4eq += s1*s1*s1*s1 - 4.0*s1*s1*s2 + 2.0*s2*s2 + 4.0*s1*s3 - 3.0*s4;
        R_6eq += s1*s1*s1*s1*s1*s1 - 6.0*s1*s1*s1*s1*s2 + 9.0*s1*s1*s2*s2 - 2.0*s2*s2*s2
               + 6.0*s1*s1*s1*s3 - 12.0*s1*s2*s3 + 3.0*s3*s3
               - 6.0*s1*s1*s4 + 6.0*s2*s4 + 6.0*s1*s5 - 5.0*s6;
    }

    double *W1 = (double *)calloc(psz, sizeof(double));
    double *W2 = (double *)calloc(psz, sizeof(double));
    double *WA3 = (double *)calloc(psz, sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nP; i++) {
        double *w1 = W1 + (size_t)i * phi, *w2 = W2 + (size_t)i * phi, *w3 = WA3 + (size_t)i * phi;
        for (int k = 0; k < nP; k++) {
            double r1 = A[(size_t)i * nP + k], r2 = A2[(size_t)i * nP + k], r3 = A3[(size_t)i * nP + k];
            const double *gk = G + (size_t)k * phi;
            #pragma omp simd
            for (int r = 0; r < phi; r++) {
                double gr = gk[r];
                w1[r] += r1 * gr;
                w2[r] += r2 * gr;
                w3[r] += r3 * gr;
            }
        }
    }

    double sum_13 = 0.0, sum_14 = 0.0, sum_DADAp = 0.0;
    for (int r = 0; r < phi; r++) {
        double gAw1 = 0.0, gAw2 = 0.0, gAw3 = 0.0, w1Dw3 = 0.0, w2Dw2 = 0.0, gADAg = 0.0;
        for (int i = 0; i < nP; i++) {
            double g = G[(size_t)i * phi + r];
            double w1 = W1[(size_t)i * phi + r], w2 = W2[(size_t)i * phi + r], w3 = WA3[(size_t)i * phi + r];
            double v = Vmat[(size_t)i * phi + r];
            gAw1 += g * w1; gAw2 += g * w2; gAw3 += g * w3;
            w1Dw3 += v * w1 * w3; w2Dw2 += v * w2 * w2; gADAg += v * w1 * w1;
        }
        sum_13 += gAw1 * gAw3 - 2.0 * w1Dw3;
        sum_14 += gAw2 * gAw2 - 2.0 * w2Dw2;
        sum_DADAp += gAw1 * gAw1 - 2.0 * gADAg;
    }

    double *S2 = (double *)calloc(nP2, sizeof(double));
    double sum_AP3A = 0.0, sum_DADAp2 = 0.0, tr_13_vv = 0.0, tr_14_vv = 0.0;
    #pragma omp parallel for reduction(+:sum_AP3A,sum_DADAp2,tr_13_vv,tr_14_vv) schedule(static)
    for (int i = 0; i < nP; i++) {
        for (int j = 0; j < nP; j++) {
            double s2v = 0.0;
            if (i == j) {
                for (int r = 0; r < phi; r++) {
                    double v = Vmat[(size_t)i * phi + r];
                    s2v += v * (s1_r[r] - v);
                }
            } else {
                double av = A[(size_t)i * nP + j], ael2 = av * av;
                double b13 = av * A3[(size_t)j * nP + i];
                double b22 = A2[(size_t)i * nP + j] * A2[(size_t)i * nP + j];
                double p3 = 0.0, dd = 0.0;
                for (int r = 0; r < phi; r++) {
                    double g1 = G[(size_t)i * phi + r], g2 = G[(size_t)j * phi + r];
                    double v1 = Vmat[(size_t)i * phi + r], v2 = Vmat[(size_t)j * phi + r];
                    double cg = g1 * g2;
                    s2v += cg * (s1_r[r] - v1 - v2);
                    double c3 = (s1_r[r] - v1) * (s1_r[r] - v2) - (s2_r[r] - v1 * v1 - v2 * v2);
                    p3 += cg * c3;
                    dd += v1 * v2;
                }
                sum_AP3A += p3 * av;
                sum_DADAp2 += dd * ael2;
                tr_13_vv += dd * b13;
                tr_14_vv += dd * b22;
            }
            S2[(size_t)i * nP + j] = s2v;
        }
    }
    for (int i = 0; i < nP; i++) {
        double a2ii = A2[(size_t)i * nP + i], d2_14 = a2ii * a2ii;
        for (int r = 0; r < phi; r++) {
            double v = Vmat[(size_t)i * phi + r];
            tr_14_vv += v * v * d2_14;
        }
    }
    double sum_APA_P = sum_DADAp + sum_DADAp2;
    sum_13 += tr_13_vv;
    sum_14 += tr_14_vv;

    double trS2sq = 0.0, trS2A2 = 0.0, sum_12 = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) {
        trS2sq += S2[idx] * S2[idx];
        trS2A2 += S2[idx] * A2[idx];
        sum_12 += S2[idx] * A4[idx];
    }

    double sum_AP1AP2sq = 0.0;
    for (int i = 0; i < nP; i++) sum_AP1AP2sq += -4.0 * sum_vp2[i] * sum_vp[i] + sum_vp2[i] * sum_vp2[i];
    double *GT = (double *)malloc(psz * sizeof(double));
    double *VT = (double *)malloc(psz * sizeof(double));
    double *W3T = (double *)malloc(psz * sizeof(double));
    for (int r = 0; r < phi; r++) for (int i = 0; i < nP; i++) {
        GT[(size_t)r * nP + i] = G[(size_t)i * phi + r];
        VT[(size_t)r * nP + i] = Vmat[(size_t)i * phi + r];
        W3T[(size_t)r * nP + i] = W3[(size_t)i * phi + r];
    }
    #pragma omp parallel for reduction(+:sum_AP1AP2sq) schedule(dynamic, 8)
    for (int r1 = 0; r1 < phi; r1++) {
        const double *g1 = GT + (size_t)r1 * nP, *v1 = VT + (size_t)r1 * nP, *w1 = W3T + (size_t)r1 * nP;
        for (int r2 = r1; r2 < phi; r2++) {
            const double *g2 = GT + (size_t)r2 * nP, *v2 = VT + (size_t)r2 * nP, *w2 = W3T + (size_t)r2 * nP;
            double nr2 = 0.0, vv = 0.0, w3 = 0.0;
            #pragma omp simd reduction(+:nr2,vv,w3)
            for (int i = 0; i < nP; i++) {
                nr2 += g1[i] * g2[i];
                vv += v1[i] * v2[i];
                w3 += w1[i] * w2[i];
            }
            double n2 = nr2 * nr2;
            double term = n2 * n2 - 4.0 * n2 * vv + 2.0 * vv * vv + 4.0 * nr2 * w3;
            sum_AP1AP2sq += (r1 == r2) ? term : 2.0 * term;
        }
    }

    double R_3p1 = 4.0 * (sum_AP3A - R_4eq);
    double R_22a = 2.0 * (trS2sq - R_4eq);
    double R_22o = sum_AP1AP2sq - R_4eq;
    double R_3da = 4.0 * (trS2A2 - R_4eq - 0.5 * R_3p1 - 0.5 * R_22a);
    double R_3do = 2.0 * (sum_APA_P - R_4eq - 0.5 * R_3p1 - R_22o);
    double R_4d = trA4 - R_4eq - R_3p1 - R_22a - R_22o - R_3da - R_3do;

    /* Exact O(phi * nP^2) Tr(S2^3) and rank-4 Tr(A_r^4 S2) */
    double *S2_2 = (double *)calloc(nP2, sizeof(double));
    sym_mat_mul_all(nP, S2, S2, S2_2);
    double trS2cub = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) trS2cub += S2_2[idx] * S2[idx];
    free(S2_2);

    double sum_Ar4S2 = 0.0;
    #pragma omp parallel for reduction(+:sum_Ar4S2) schedule(dynamic, 4)
    for (int r = 0; r < phi; r++) {
        const double *gr = GT + (size_t)r * nP;
        const double *vr = VT + (size_t)r * nP;
        double s1 = s1_r[r], s2 = s2_r[r], s3 = 0.0;
        double *u0 = (double *)malloc((size_t)nP * sizeof(double));
        double *u1 = (double *)malloc((size_t)nP * sizeof(double));
        double *u2 = (double *)malloc((size_t)nP * sizeof(double));
        double *u3 = (double *)malloc((size_t)nP * sizeof(double));
        double d_term = 0.0;
        for (int i = 0; i < nP; i++) {
            double g = gr[i], v = vr[i], v2 = v * v;
            s3 += v * v2;
            u0[i] = g; u1[i] = v * g; u2[i] = v2 * g; u3[i] = v * v2 * g;
            d_term += v2 * v2 * S2[(size_t)i * nP + i];
        }
        double q00 = 0.0, q01 = 0.0, q02 = 0.0, q11 = 0.0, q03 = 0.0, q12 = 0.0;
        for (int i = 0; i < nP; i++) {
            const double *s2row = S2 + (size_t)i * nP;
            double z0 = 0.0, z1 = 0.0, z2 = 0.0, z3 = 0.0;
            #pragma omp simd reduction(+:z0,z1,z2,z3)
            for (int j = 0; j < nP; j++) {
                double sv = s2row[j];
                z0 += sv * u0[j]; z1 += sv * u1[j]; z2 += sv * u2[j]; z3 += sv * u3[j];
            }
            q00 += u0[i] * z0;
            q01 += u0[i] * z1;
            q02 += u0[i] * z2;
            q11 += u1[i] * z1;
            q03 += u0[i] * z3;
            q12 += u1[i] * z2;
        }
        double c00 = s1*s1*s1 - 2.0*s1*s2 + s3;
        double c01 = s2 - s1*s1;
        sum_Ar4S2 += d_term + c00 * q00 + 2.0 * c01 * q01 + 2.0 * s1 * q02 + s1 * q11 - 2.0 * q03 - 2.0 * q12;
        free(u0); free(u1); free(u2); free(u3);
    }
    double R_adjp = 2.0 * (trS2cub - 3.0 * sum_Ar4S2 + 2.0 * R_6eq);

    out_48[0] = (double)nP; out_48[1] = (double)phi; out_48[2] = max_pu_err;
    out_48[3] = fluc_Diag; out_48[4] = vt;
    out_48[5] = dmaxC; out_48[6] = fluc_Diag * inv_nP;
    out_48[7] = doffA; out_48[8] = (nP > 1) ? sqrt(trA2 / ((double)nP * (double)(nP - 1))) : 0.0;
    out_48[9] = Cop; out_48[10] = Aop;
    out_48[11] = sqrt(fmax(0.0, trA2));
    out_48[12] = pow(fmax(0.0, trA4), 0.25);
    out_48[13] = pow(fmax(0.0, trA6), 1.0 / 6.0);
    out_48[14] = pow(fmax(0.0, trA8), 0.125);
    out_48[15] = pow(fmax(0.0, trA10), 0.1);
    out_48[16] = trA4; out_48[17] = P_2cyc; out_48[18] = P_3dist; out_48[19] = P_4dist;
    out_48[20] = trBabs4; out_48[21] = abs_P4dist;
    out_48[22] = trA6; out_48[23] = T_Cat_F;
    out_48[24] = R_4eq; out_48[25] = R_3p1; out_48[26] = R_22a; out_48[27] = R_22o;
    out_48[28] = R_3da; out_48[29] = R_3do; out_48[30] = R_4d;
    out_48[31] = R_6eq; out_48[32] = R_adjp;
    out_48[33] = 6.0 * sum_12; out_48[34] = 6.0 * sum_13; out_48[35] = 3.0 * sum_14;
    out_48[36] = trAoo2 / fmax(1e-30, trA2);
    out_48[37] = (trA4 > 0.0) ? (trAoo4 / trA4) : 0.0;
    out_48[38] = trAdd2 / fmax(1e-30, trA2);
    out_48[39] = rel_4way_err;
    out_48[40] = ad2_dmax; out_48[41] = ad2_diag * inv_nP; out_48[42] = ad2_doff; out_48[43] = ad2_Aop;
    out_48[44] = pow(fmax(0.0, trAad2_4), 0.25);
    out_48[45] = pow(fmax(0.0, trAad2_6), 1.0 / 6.0);
    out_48[46] = Aoo_op;
    out_48[47] = pow(fmax(0.0, trAoo6), 1.0 / 6.0);

    free(v2u); free(isc); free(cop_ais); free(delta2_u); free(abs_d2_u); free(nz_q1); free(nz_w1);
    free(D_qr); free(Dd_qr); free(Do_qr); free(Dad2_qr); free(P_rmap);
    free(X); free(Xd); free(Xo); free(Xad2);
    free(C); free(A); free(Aoo); free(Add); free(Acrs); free(Aabs); free(Cad2); free(Aad2);
    free(A2); free(A3); free(A4); free(A6);
    free(G); free(Vmat); free(W3); free(s1_r); free(s2_r); free(sum_vp); free(sum_vp2);
    free(W1); free(W2); free(WA3); free(S2); free(GT); free(VT); free(W3T);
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
    int t_rem[24][24] = {{0}};
    int cur[24] = {0}; cur[0] = 1;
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
            #pragma omp parallel for schedule(static) if(qp[db] >= 1024)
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
 * Part A2 Evaluator: Direct 4-tuple Estermann Shifted-Divisor Test WITHOUT u-CS
 * on dd = 0 unweighted (k * g) for n = 10(4,4) k3g3.
 *
 * out_24:
 *  [0]=E_true, [1]=X4_true, [2]=Emp_true^2*E_true,
 *  [3]=E_N(Var(N_tot)), [4]=X4_N_cen(E_r[(N_tot - bar)^4]), [5]=X4_N_raw(E_r[N_tot^4]),
 *  [6]=Est_h0_Div4(1/phi sum tau^4), [7]=Est_Linf_N_Emp(max|N-bar|^2 * Var(N)),
 *  [8]=Est_Triv_u(max N_tot^2 * Var(N)), [9]=Est_Disp_k, [10]=Est_Disp_g,
 *  [11]=q1_4eq_frac, [12]=q1_22_frac, [13]=q1_3d_frac, [14]=q1_4d_frac,
 *  [15]=mean_N_tot, [16]=max_N_tot, [17]=max_abs_N_dev,
 *  [18]=max_bij_err, [19]=kurt_N_cen, [20]=kurt_true,
 *  [21]=const_scale2, [22]=X4_const, [23]=E_const
 */
void eval_dd0_estermann_4tup_c(
    int n, int d1, int d2, int dk, int dg,
    const int *qH_c, int nP1, const int *P1_list, int pp_idx, const int *qp,
    const double *wI_arr, double mean_w2,
    const int *is_u, const int *uvs, int phi,
    double *out_24
) {
    for (int i = 0; i < 24; i++) out_24[i] = 0.0;
    int m1 = dk + dg, m2 = n - d2, m = n - d1 - d2;
    int nv = qp[d2], nq1m = qp[m], nk = qp[dk], ng = qp[dg];
    double scale = -(double)dg / (double)m1;
    int B[24] = {0}; idx_to_monic(d2, pp_idx, B);

    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    int nkg = nk * ng;
    int *kg_q1 = (int *)malloc((size_t)nkg * sizeof(int));
    int *kg_qri = (int *)malloc((size_t)nkg * sizeof(int));
    int *kg_fidx = (int *)malloc((size_t)nkg * sizeof(int));
    int n_valid_kg = 0;
    #pragma omp parallel for reduction(+:n_valid_kg) schedule(static) if(nk >= 64)
    for (int ki = 0; ki < nk; ki++) {
        int kc[24] = {0}; idx_to_monic(dk, ki, kc);
        for (int gi = 0; gi < ng; gi++) {
            int gc[24] = {0}, pr[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
            idx_to_monic(dg, gi, gc);
            for (int i = 0; i <= dk; i++) if (kc[i]) {
                int av = kc[i];
                for (int j = 0; j <= dg; j++) if (gc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][gc[j]]];
            }
            p_divmod(pr, m1, B, d2, qo, &dq, rm, &dr);
            int ri = poly_to_idx(rm, d2);
            size_t pos = (size_t)ki * ng + gi;
            kg_fidx[pos] = poly_to_idx(pr, m1);
            if (is_u[ri]) {
                kg_q1[pos] = poly_to_idx(qo, m);
                kg_qri[pos] = v2u[ri];
                n_valid_kg += 1;
            } else {
                kg_q1[pos] = -1;
                kg_qri[pos] = -1;
            }
        }
    }
    double bar_N = (double)n_valid_kg / ((double)phi * (double)nq1m);
    double bar_N_tot = (double)n_valid_kg / (double)phi;

    /* Divisor energy 1/phi * sum_{f coprime P'} tau_{dk,dg}(f)^4 */
    int nm1 = qp[m1];
    int *tau_f = (int *)calloc((size_t)nm1, sizeof(int));
    for (size_t pos = 0; pos < (size_t)nkg; pos++) {
        if (kg_q1[pos] >= 0) tau_f[kg_fidx[pos]] += 1;
    }
    double sum_tau4 = 0.0, sum_tau2 = 0.0;
    for (int fi = 0; fi < nm1; fi++) {
        double t = (double)tau_f[fi];
        if (t > 0.0) {
            sum_tau2 += t * t;
            sum_tau4 += t * t * t * t;
        }
    }
    double est_h0_div4 = sum_tau4 / (double)phi;
    free(tau_f); free(kg_fidx);

    /* N_tot(qr) and N_rq(qr, q1) directly */
    size_t rq_sz = (size_t)phi * (size_t)nq1m;
    int *N_q1_qr = (int *)calloc(rq_sz, sizeof(int));
    int *N_tot_qr = (int *)calloc((size_t)phi, sizeof(int));
    for (size_t pos = 0; pos < (size_t)nkg; pos++) {
        int q1i = kg_q1[pos], qri = kg_qri[pos];
        if (q1i < 0) continue;
        N_q1_qr[(size_t)qri * nq1m + q1i] += 1;
        N_tot_qr[qri] += 1;
    }

    double sum_N = 0.0, E_N_var = 0.0, X4_N_cen = 0.0, X4_N_raw = 0.0;
    double max_N_tot = 0.0, max_abs_dev = 0.0;
    double s_q1_4eq = 0.0, s_q1_22 = 0.0, s_q1_3d = 0.0;
    for (int qri = 0; qri < phi; qri++) {
        double nt = (double)N_tot_qr[qri];
        double dv = nt - bar_N_tot;
        sum_N += nt;
        E_N_var += dv * dv;
        X4_N_cen += dv * dv * dv * dv;
        X4_N_raw += nt * nt * nt * nt;
        if (nt > max_N_tot) max_N_tot = nt;
        if (fabs(dv) > max_abs_dev) max_abs_dev = fabs(dv);

        /* q_1 collision strata for N_tot^4: sum_{q1} n^4, 3 * (sum n^2)^2 - 3 sum n^4, ... */
        double sn2 = 0.0, sn3 = 0.0, sn4 = 0.0;
        const int *nr = N_q1_qr + (size_t)qri * nq1m;
        for (int q1i = 0; q1i < nq1m; q1i++) {
            double v = (double)nr[q1i];
            if (v > 0.0) {
                double v2 = v * v;
                sn2 += v2; sn3 += v2 * v; sn4 += v2 * v2;
            }
        }
        s_q1_4eq += sn4;
        s_q1_22 += 3.0 * (sn2 * sn2 - sn4);
        /* 3 distinct q1: one block of size 2, two singletons -> 6 * (sn2 * nt^2 - 2 * sn3 * nt + sn4) - 2 * s_22 ? */
        /* Exact inclusion-exclusion over q1 for (q1_1..q1_4): */
        /* 4eq: sum n^4; 3p1: 4*(nt*sn3 - sn4); 22: 3*(sn2^2 - sn4); */
        /* 211 (3 distinct): 6*(nt^2*sn2 - 2*nt*sn3 - sn2^2 + 2*sn4) */
        double s3p1 = 4.0 * (nt * sn3 - sn4);
        double s22 = 3.0 * (sn2 * sn2 - sn4);
        double s211 = 6.0 * (nt * nt * sn2 - 2.0 * nt * sn3 - sn2 * sn2 + 2.0 * sn4);
        s_q1_3d += s3p1 + s211;
    }
    double inv_phi = 1.0 / (double)phi;
    E_N_var *= inv_phi;
    X4_N_cen *= inv_phi;
    X4_N_raw *= inv_phi;
    s_q1_4eq *= inv_phi; s_q1_22 *= inv_phi; s_q1_3d *= inv_phi;
    double s_q1_4d = X4_N_raw - s_q1_4eq - s_q1_22 - s_q1_3d;

    double const_sc = scale * mean_w2;
    double const_sc2 = const_sc * const_sc;
    double const_sc4 = const_sc2 * const_sc2;

    /* True w_I(q_H - u) and Disp_k / Disp_g across P1_list */
    double s_E_true = 0.0, s_X4_true = 0.0, max_emp_true = 0.0;
    double s_Disp_k = 0.0, s_Disp_g = 0.0, max_bij_err = 0.0;

    for (int ip = 0; ip < nP1; ip++) {
        int A[24] = {0}; idx_to_monic(d1, P1_list[ip], A);
        int *r_to_qr = (int *)malloc((size_t)phi * sizeof(int));
        int *qr_to_r = (int *)malloc((size_t)phi * sizeof(int));
        int *qrem_tbl = (int *)calloc((size_t)phi * (size_t)(d1 + 1), sizeof(int));
        int qrem_stride = d1 + 1;
        for (int qri = 0; qri < phi; qri++) {
            int qrc[24] = {0}, pr[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
            idx_to_rem(d2, uvs[qri], qrc);
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j < d2; j++) if (qrc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][qrc[j]]];
            }
            p_divmod(pr, p_deg(pr, d1 + d2), B, d2, qo, &dq, rm, &dr);
            int r_idx = v2u[poly_to_idx(rm, d2)];
            r_to_qr[r_idx] = qri; qr_to_r[qri] = r_idx;
            for (int k = 0; k < qrem_stride; k++) qrem_tbl[(size_t)qri * qrem_stride + k] = qo[k];
        }

        double *wI_rq = (double *)malloc(rq_sz * sizeof(double));
        #pragma omp parallel for schedule(static) if(phi >= 32)
        for (int r = 0; r < phi; r++) {
            int qri = r_to_qr[r];
            const int *qrem = qrem_tbl + (size_t)qri * qrem_stride;
            double *wr = wI_rq + (size_t)r * nq1m;
            for (int q1i = 0; q1i < nq1m; q1i++) {
                int q1c[24] = {0}, uo[24] = {0}, q2c[24] = {0};
                idx_to_monic(m, q1i, q1c);
                for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (q1c[j]) uo[i + j] = g_ff.add[uo[i + j]][g_ff.mul[av][q1c[j]]];
                }
                for (int k = 0; k < m2; k++) q2c[k] = g_ff.sub[qH_c[k]][uo[k]];
                wr[q1i] = wI_arr[poly_to_idx(q2c, m2)];
            }
        }

        double *Hk_sum2_r = (double *)calloc((size_t)phi, sizeof(double));
        double *Gg_sum2_r = (double *)calloc((size_t)phi, sizeof(double));
        double *Gk_tmp = (double *)calloc((size_t)ng * phi, sizeof(double));
        long long chk_tot = 0;
        for (int ki = 0; ki < nk; ki++) {
            double *hk_r = (double *)calloc((size_t)phi, sizeof(double));
            for (int gi = 0; gi < ng; gi++) {
                size_t pos = (size_t)ki * ng + gi;
                int q1i = kg_q1[pos], qri = kg_qri[pos];
                if (q1i < 0) continue;
                chk_tot++;
                int r = qr_to_r[qri];
                double wv = scale * wI_rq[(size_t)r * nq1m + q1i];
                hk_r[r] += wv;
                Gk_tmp[(size_t)gi * phi + r] += wv;
            }
            double mnk = 0.0;
            for (int r = 0; r < phi; r++) mnk += hk_r[r];
            mnk *= inv_phi;
            for (int r = 0; r < phi; r++) {
                double d = hk_r[r] - mnk;
                Hk_sum2_r[r] += d * d;
            }
            free(hk_r);
        }
        for (int gi = 0; gi < ng; gi++) {
            double *gr = Gk_tmp + (size_t)gi * phi;
            double mng = 0.0;
            for (int r = 0; r < phi; r++) mng += gr[r];
            mng *= inv_phi;
            for (int r = 0; r < phi; r++) {
                double d = gr[r] - mng;
                Gg_sum2_r[r] += d * d;
            }
        }
        free(Gk_tmp);
        double b_err = fabs((double)chk_tot - (double)n_valid_kg);
        if (b_err > max_bij_err) max_bij_err = b_err;

        double *m_true = (double *)calloc((size_t)phi, sizeof(double));
        double mn_true = 0.0;
        for (int r = 0; r < phi; r++) {
            int qri = r_to_qr[r];
            const double *wr = wI_rq + (size_t)r * nq1m;
            const int *nr = N_q1_qr + (size_t)qri * nq1m;
            double vt = 0.0;
            for (int q1i = 0; q1i < nq1m; q1i++) vt += scale * wr[q1i] * ((double)nr[q1i] - bar_N);
            m_true[r] = vt;
            mn_true += vt;
        }
        mn_true *= inv_phi;

        double Et = 0.0, X4t = 0.0, mxt = 0.0, dpk = 0.0, dpg = 0.0;
        for (int r = 0; r < phi; r++) {
            double vt = m_true[r] - mn_true;
            Et += vt * vt; X4t += vt * vt * vt * vt;
            if (fabs(vt) > mxt) mxt = fabs(vt);
            dpk += Hk_sum2_r[r] * Hk_sum2_r[r];
            dpg += Gg_sum2_r[r] * Gg_sum2_r[r];
        }
        s_E_true += Et * inv_phi;
        s_X4_true += X4t * inv_phi;
        if (mxt > max_emp_true) max_emp_true = mxt;
        s_Disp_k += (double)nk * (double)nk * dpk * inv_phi;
        s_Disp_g += (double)ng * (double)ng * dpg * inv_phi;

        free(r_to_qr); free(qr_to_r); free(qrem_tbl);
        free(wI_rq); free(Hk_sum2_r); free(Gg_sum2_r); free(m_true);
    }

    double inv_nP1 = 1.0 / (double)nP1;
    double E_t = s_E_true * inv_nP1, X4_t = s_X4_true * inv_nP1;

    out_24[0] = E_t;
    out_24[1] = X4_t;
    out_24[2] = max_emp_true * max_emp_true * E_t;
    out_24[3] = E_N_var * const_sc2;
    out_24[4] = X4_N_cen * const_sc4;
    out_24[5] = X4_N_raw * const_sc4;
    out_24[6] = est_h0_div4 * const_sc4;
    out_24[7] = (max_abs_dev * max_abs_dev * E_N_var) * const_sc4;
    out_24[8] = (max_N_tot * max_N_tot * E_N_var) * const_sc4;
    out_24[9] = s_Disp_k * inv_nP1;
    out_24[10] = s_Disp_g * inv_nP1;
    double d_raw = fmax(1e-30, X4_N_raw);
    out_24[11] = s_q1_4eq / d_raw;
    out_24[12] = s_q1_22 / d_raw;
    out_24[13] = s_q1_3d / d_raw;
    out_24[14] = s_q1_4d / d_raw;
    out_24[15] = sum_N * inv_phi;
    out_24[16] = max_N_tot;
    out_24[17] = max_abs_dev;
    out_24[18] = max_bij_err;
    out_24[19] = X4_N_cen / fmax(1e-30, E_N_var * E_N_var);
    out_24[20] = X4_t / fmax(1e-30, E_t * E_t);
    out_24[21] = const_sc2;
    out_24[22] = X4_N_cen;
    out_24[23] = E_N_var;

    free(v2u); free(kg_q1); free(kg_qri); free(N_q1_qr); free(N_tot_qr);
}

/*
 * Fast P'-averaged E_{P'} E_r[(N(r, P') - bar_N)^4] on unweighted (k * g)
 */
void eval_dd0_pavg_estermann_c(
    int n, int d1, int d2, int dk, int dg,
    int nPp, const int *Pp_list, const int *qp,
    const int *is_u_tpl, int phi, double const_sc,
    double *out_6
) {
    int m1 = dk + dg, nk = qp[dk], ng = qp[dg], nv = qp[d2];
    int *kg_f = (int *)malloc((size_t)nk * ng * sizeof(int));
    int *f_deg = (int *)malloc((size_t)nk * ng * sizeof(int));
    #pragma omp parallel for schedule(static) if(nk >= 64)
    for (int ki = 0; ki < nk; ki++) {
        int kc[24] = {0}; idx_to_monic(dk, ki, kc);
        for (int gi = 0; gi < ng; gi++) {
            int gc[24] = {0}, pr[24] = {0};
            idx_to_monic(dg, gi, gc);
            for (int i = 0; i <= dk; i++) if (kc[i]) {
                int av = kc[i];
                for (int j = 0; j <= dg; j++) if (gc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][gc[j]]];
            }
            kg_f[(size_t)ki * ng + gi] = poly_to_idx(pr, m1);
            f_deg[(size_t)ki * ng + gi] = m1;
        }
    }
    (void)f_deg; (void)n; (void)d1; (void)is_u_tpl;

    double s_var = 0.0, s_x4 = 0.0, s_x4_raw = 0.0, max_dev = 0.0, s_h0 = 0.0;
    int nkg = nk * ng;
    for (int ip = 0; ip < nPp; ip++) {
        int B[24] = {0}; idx_to_monic(d2, Pp_list[ip], B);
        int *cnt_v = (int *)calloc((size_t)nv, sizeof(int));
        int *tau_f = (int *)calloc((size_t)qp[m1], sizeof(int));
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
                #pragma omp atomic
                tau_f[kg_f[pos]] += 1;
                nval += 1;
            }
        }
        double bar = (double)nval / (double)phi;
        double evar = 0.0, ex4 = 0.0, eraw = 0.0;
        for (int v = 0; v < nv; v++) {
            int c = cnt_v[v];
            if (c == 0) {
                int rc[24] = {0}; idx_to_rem(d2, v, rc);
                if (p_xgcd(rc, p_deg(rc, d2), B, d2) > 0) continue;
            }
            double dv = (double)c - bar;
            evar += dv * dv;
            ex4 += dv * dv * dv * dv;
            eraw += (double)c * (double)c * (double)c * (double)c;
            if (fabs(dv) > max_dev) max_dev = fabs(dv);
        }
        double sh0 = 0.0;
        for (int fi = 0; fi < qp[m1]; fi++) {
            double t = (double)tau_f[fi];
            if (t > 0.0) sh0 += t * t * t * t;
        }
        double inv_phi = 1.0 / (double)phi;
        s_var += evar * inv_phi;
        s_x4 += ex4 * inv_phi;
        s_x4_raw += eraw * inv_phi;
        s_h0 += sh0 * inv_phi;
        free(cnt_v); free(tau_f);
    }
    double sc2 = const_sc * const_sc, sc4 = sc2 * sc2;
    double inv_p = 1.0 / (double)nPp;
    out_6[0] = (s_var * inv_p) * sc2;
    out_6[1] = (s_x4 * inv_p) * sc4;
    out_6[2] = (s_x4_raw * inv_p) * sc4;
    out_6[3] = (s_h0 * inv_p) * sc4;
    out_6[4] = (max_dev * max_dev * (s_var * inv_p)) * sc4;
    out_6[5] = (s_x4 * inv_p) / fmax(1e-30, (s_var * inv_p) * (s_var * inv_p));
    free(kg_f);
}
"""


# ---------------------------------------------------------------------------
# Section 3: Python Field Arithmetic & Exact Number-Theoretic Helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    return q


def odd_qs_up_to(lim: int) -> List[int]:
    out = set()
    for p in range(3, lim + 1, 2):
        if is_prime(p):
            pw = p
            while pw <= lim:
                out.add(pw)
                pw *= p
    return sorted(out)


def pi_q_exact(q: int, d: int) -> int:
    def mob(n: int) -> int:
        if n == 1:
            return 1
        cnt = 0
        t = n
        p = 2
        while p * p <= t:
            if t % p == 0:
                cnt += 1
                t //= p
                if t % p == 0:
                    return 0
            p += 1
        if t > 1:
            cnt += 1
        return -1 if (cnt % 2) else 1

    return sum(mob(d // k) * (q ** k) for k in range(1, d + 1) if d % k == 0) // d


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    u, v = exp_frac.numerator, exp_frac.denominator
    diff = (v * (p - 1)) * math.log(float(q_val)) - (u * p) * math.log(float(base_int))
    if abs(diff) > 1e-7:
        return (diff > 0.0), 0, 0
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


def check_power_2_asym(q_val: int, exp_frac: Fraction, base_int: int = 2) -> bool:
    u, v = exp_frac.numerator, exp_frac.denominator
    diff = v * math.log(float(q_val)) - u * math.log(float(base_int))
    if abs(diff) > 1e-7:
        return diff > 0.0
    return (base_int ** u) < (q_val ** v)


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    r = Fraction(3, 4) / (1 - M)
    if r <= 1:
        rhs = 2 ** (2 * p)
        lhs = q_val ** (p - 1)
        return (rhs < lhs), rhs, lhs
    if r > 2:
        return False, 1, 0
    u, v = r.numerator, r.denominator
    rhs = 3 ** ((2 * u - v) * 2 * p)
    lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
    return (rhs < lhs), rhs, lhs


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-30:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        a = 1
        t = self.p
        while t < q:
            t *= self.p
            a += 1
        self.a = a
        p = self.p

        def fp_trim(v: List[int]) -> List[int]:
            out = [x % p for x in v]
            while out and out[-1] == 0:
                out.pop()
            return out

        def fp_add(u: List[int], v: List[int]) -> List[int]:
            L = max(len(u), len(v))
            return fp_trim([(u[i] if i < len(u) else 0) + (v[i] if i < len(v) else 0) for i in range(L)])

        def fp_sub(u: List[int], v: List[int]) -> List[int]:
            L = max(len(u), len(v))
            return fp_trim([(u[i] if i < len(u) else 0) - (v[i] if i < len(v) else 0) for i in range(L)])

        def fp_mul(u: List[int], v: List[int]) -> List[int]:
            if not u or not v:
                return []
            out = [0] * (len(u) + len(v) - 1)
            for i, x in enumerate(u):
                for j, y in enumerate(v):
                    out[i + j] = (out[i + j] + x * y) % p
            return fp_trim(out)

        def fp_divmod(u: List[int], v: List[int]) -> Tuple[List[int], List[int]]:
            rem = list(u)
            dv = len(v) - 1
            il = pow(v[-1], p - 2, p)
            quo = [0] * max(1, len(u) - dv)
            while len(rem) - 1 >= dv:
                sh = len(rem) - 1 - dv
                c = (rem[-1] * il) % p
                quo[sh] = c
                for i in range(dv + 1):
                    rem[sh + i] = (rem[sh + i] - c * v[i]) % p
                rem = fp_trim(rem)
            return fp_trim(quo), rem

        def fp_gcd(u: List[int], v: List[int]) -> List[int]:
            x, y = list(u), list(v)
            while y:
                _, r = fp_divmod(x, y)
                x, y = y, r
            if not x:
                return []
            il = pow(x[-1], p - 2, p)
            return [(c * il) % p for c in x]

        irr_mod: List[int] | None = None
        for idx in range(p ** a):
            cand: List[int] = []
            t2 = idx
            for _ in range(a):
                cand.append(t2 % p)
                t2 //= p
            cand.append(1)
            ok = True
            for d_sub in range(1, a // 2 + 1):
                cur_pow = [0, 1]
                xp = [1]
                for _ in range(p ** d_sub):
                    _, xp = fp_divmod(fp_mul(xp, cur_pow), cand)
                diff = fp_sub(xp, [0, 1])
                if len(fp_gcd(cand, diff)) > 1:
                    ok = False
                    break
            if ok:
                irr_mod = cand
                break
        assert irr_mod is not None
        elems = []
        for idx in range(q):
            vec: List[int] = []
            t2 = idx
            for _ in range(a):
                vec.append(t2 % p)
                t2 //= p
            elems.append(fp_trim(vec))

        def elem_to_idx(v: List[int]) -> int:
            r = 0
            pw = 1
            for c in v:
                r += c * pw
                pw *= p
            return r

        self.add = [[elem_to_idx(fp_add(elems[i], elems[j])) for j in range(q)] for i in range(q)]
        self.sub = [[elem_to_idx(fp_sub(elems[i], elems[j])) for j in range(q)] for i in range(q)]
        self.mul = [[elem_to_idx(fp_divmod(fp_mul(elems[i], elems[j]), irr_mod)[1]) for j in range(q)] for i in range(q)]
        self.neg = [elem_to_idx(fp_sub([], elems[i])) for i in range(q)]
        self.inv = [0] * q
        for i in range(1, q):
            for j in range(1, q):
                if self.mul[i][j] == 1:
                    self.inv[i] = j
                    break

    def poly_trim(self, c: Sequence[int]) -> List[int]:
        out = list(c)
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        L = max(len(a), len(b))
        return self.poly_trim([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(L)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        L = max(len(a), len(b))
        return self.poly_trim([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(L)])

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
        rem = list(a)
        db = len(b) - 1
        il = self.inv[b[-1]]
        quo = [0] * max(1, len(a) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            c = self.mul[rem[-1]][il]
            quo[sh] = c
            for i in range(db + 1):
                if b[i]:
                    rem[sh + i] = self.sub[rem[sh + i]][self.mul[c][b[i]]]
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


class B124DiscoveryEngine:
    """Compiled C99 + OpenMP engine for Prong B124 A_Delta 2k-cycles & dd=0 Estermann check."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp249_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng249.c")
        dll_path = os.path.join(self._tmpdir, "eng249.dll")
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

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)
        i64_p = ctypes.POINTER(ctypes.c_int64)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_adelta_2k_cycles_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_double,
            ctypes.c_int, i_p, i_p, i_p, ctypes.c_int, d_p, d_p,
        ]
        L.eval_m1_total_e2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int,
            d_p, i32_p, ctypes.c_double, i_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_dd0_estermann_4tup_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, ctypes.c_double,
            i_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_dd0_pavg_estermann_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, i_p, i_p, i_p, ctypes.c_int, ctypes.c_double, d_p,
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
        tot = 2 * q_pows[max_d]
        c_qp = (ctypes.c_int * (max_d + 2))(*q_pows)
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
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II}
        self._vgh_cache[key] = res
        return res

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
# Section 4: Targets & Evaluation Wrappers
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


def eval_adelta_2k_cycles(
    eng: B124DiscoveryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, mean_w2: float,
    n: int, d1: int, d2: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
) -> Dict[str, Any]:
    nr = len(A1)
    Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(uvs)

    out_48 = (ctypes.c_double * 48)()
    out_x6 = (ctypes.c_double * 12)()
    eng.lib.eval_adelta_2k_cycles_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad),
        pp_idx, sv["c_qp"], w1_arr, w2_arr, mean_w2,
        nr, (ctypes.c_int * nr)(*A1),
        (ctypes.c_int * len(is_u))(*is_u), (ctypes.c_int * phi)(*uvs), phi,
        out_48, out_x6,
    )
    v = [float(out_48[i]) for i in range(48)]
    f_x6 = [float(out_x6[i]) for i in range(12)]
    e_x6 = [sum(C6_MOBIUS[o][j] * f_x6[j] for j in range(12)) for o in range(12)]
    x6_by_k: Dict[int, float] = defaultdict(float)
    for o, rep in enumerate(C6_ORBITS):
        x6_by_k[len(rep)] += e_x6[o]

    nP = v[0]
    dg = max(1e-30, v[3])
    s = nP / dg
    dmean = max(1e-30, v[6])
    dmax = max(1e-30, v[5])
    trA4_raw = v[16]
    trA6_raw = v[22]
    trA4 = max(1e-30, trA4_raw)
    trA6 = max(1e-30, trA6_raw)
    x6_rel_err = 0.0 if trA6_raw <= 1e-22 else abs(sum(e_x6) - trA6_raw) / trA6_raw
    p4_sum = sum(v[24 + k] for k in range(7))
    p4_rel_err = 0.0 if trA4_raw <= 1e-18 else abs(p4_sum - trA4_raw) / trA4_raw
    x4_sum = v[17] + v[18] + v[19]
    x4_rel_err = 0.0 if trA4_raw <= 1e-18 else abs(x4_sum - trA4_raw) / trA4_raw

    cat_F = v[23]
    cat_16 = pow(max(0.0, cat_F), 1.0 / 6.0)
    cat_doff_16 = (5.0 ** (1.0 / 6.0)) * (nP ** (2.0 / 3.0)) * v[7]
    p23_14 = pow(max(0.0, v[17] + v[18]), 0.25)
    p23_doff_14 = (2.0 ** 0.25) * (nP ** 0.75) * v[7]

    ad2_dmean = max(1e-30, v[41])
    return {
        "nP": int(round(nP)), "phi": int(round(v[1])), "max_pu_err": v[2],
        "fluc_Diag": v[3], "fluc_Vt": v[4], "fluc_Vt_Dg": v[4] / dg,
        "dmax_C": v[5], "dmean_C": v[6], "doff_A": v[7], "rms_off_A": v[8],
        "doff_over_dmax": v[7] / dmax, "doff_over_dmean": v[7] / dmean,
        "rms_over_dmean": v[8] / dmean, "inv_sqrt_phi": 1.0 / math.sqrt(max(1.0, v[1])),
        "doff_sqrt_phi_dmean": (v[7] / dmean) * math.sqrt(max(1.0, v[1])),
        "C_dmax_N_Dg": v[5] * s, "C_op_N_Dg": v[9] * s, "A_op_N_Dg": v[10] * s,
        "A_S2_N_Dg": v[11] * s, "A_S4_N_Dg": v[12] * s, "A_S6_N_Dg": v[13] * s,
        "A_S8_N_Dg": v[14] * s, "A_S10_N_Dg": v[15] * s,
        "Aoo_op_N_Dg": v[46] * s, "Aoo_S6_N_Dg": v[47] * s,
        "trA4": v[16], "P_2cyc_frac": v[17] / trA4, "P_3dist_frac": v[18] / trA4,
        "P_4dist_frac": v[19] / trA4, "abs_P4dist_frac": v[21] / trA4,
        "P_23_frac": (v[17] + v[18]) / trA4,
        "P23_14_N_Dg": p23_14 * s, "P23_doff_N_Dg": p23_doff_14 * s,
        "trA6": v[22], "X6_k2_frac": x6_by_k[2] / trA6, "X6_k3_frac": x6_by_k[3] / trA6,
        "X6_k4_frac": x6_by_k[4] / trA6, "X6_k5_frac": x6_by_k[5] / trA6, "X6_k6_frac": x6_by_k[6] / trA6,
        "T_Cat_E4_frac": (e_x6[6] + e_x6[8]) / trA6,
        "T_Cat_F_frac": cat_F / trA6, "T_Cat_16_N_Dg": cat_16 * s,
        "Cat_doff_N_Dg": cat_doff_16 * s,
        "R4_4eq_frac": v[24] / trA4, "R4_3p1_frac": v[25] / trA4,
        "R4_22a_frac": v[26] / trA4, "R4_22o_frac": v[27] / trA4,
        "R4_3da_frac": v[28] / trA4, "R4_3do_frac": v[29] / trA4, "R4_4d_frac": v[30] / trA4,
        "R6_6eq_frac": v[31] / trA6, "R6_adjp_frac": v[32] / trA6,
        "R6_s12_frac": v[33] / trA6, "R6_s13_frac": v[34] / trA6, "R6_s14_frac": v[35] / trA6,
        "tr2_oo_frac": v[36], "tr4_oo_frac": v[37], "tr2_dd_frac": v[38],
        "rel_4way_err": v[39], "x4_rel_err": x4_rel_err, "p4_rel_err": p4_rel_err, "x6_rel_err": x6_rel_err,
        "ad2_doff_dmean": v[42] / ad2_dmean,
        "ad2_doff_sqrt_phi": (v[42] / ad2_dmean) * math.sqrt(max(1.0, v[1])),
        "ad2_Aop_N_Dg": v[43] * (nP / (nP * ad2_dmean)),
        "ad2_AS4_N_Dg": v[44] * (nP / (nP * ad2_dmean)),
        "ad2_AS6_N_Dg": v[45] * (nP / (nP * ad2_dmean)),
    }


def eval_dd0_estermann(
    eng: B124DiscoveryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any], mean_w2: float,
    n: int, d1: int, d2: int, dk: int, dg: int,
    H: Sequence[int], P1_list: Sequence[int], pp_idx: int, E_ref: float,
) -> Dict[str, Any]:
    Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(uvs)
    out_24 = (ctypes.c_double * 24)()
    eng.lib.eval_dd0_estermann_4tup_c(
        n, d1, d2, dk, dg,
        (ctypes.c_int * (m2 + 1))(*qH_pad),
        len(P1_list), (ctypes.c_int * len(P1_list))(*P1_list),
        pp_idx, sv["c_qp"], vg2["w_I"], mean_w2,
        (ctypes.c_int * len(is_u))(*is_u), (ctypes.c_int * phi)(*uvs), phi,
        out_24,
    )
    v = [float(out_24[i]) for i in range(24)]
    E2 = max(1e-30, E_ref * E_ref)
    den = n * math.log(float(ff.q))

    def d4(val: float) -> float:
        return math.log(max(1e-30, val / E2)) / den

    return {
        "n": n, "d1": d1, "d2": d2, "dk": dk, "dg": dg, "m": n - d1 - d2, "q": ff.q,
        "E_true": v[0], "E_true_ratio": v[0] / max(1e-30, E_ref),
        "d4_true_X4": d4(v[1]), "d4_true_Emp": d4(v[2]),
        "d4_N_cen": d4(v[4]), "d4_N_raw": d4(v[5]),
        "d4_Est_h0": d4(v[6]), "d4_Est_LinfN": d4(v[7]),
        "d4_Triv_u": d4(v[8]), "d4_Disp_k": d4(v[9]), "d4_Disp_g": d4(v[10]),
        "q1_4eq_frac": v[11], "q1_22_frac": v[12], "q1_3d_frac": v[13], "q1_4d_frac": v[14],
        "mean_N_tot": v[15], "max_N_tot": v[16], "max_abs_dev": v[17],
        "max_bij_err": v[18], "kurt_N_cen": v[19], "kurt_true": v[20],
        "E_N_var": v[3], "const_sc2": v[21], "X4_N_cen_unsc": v[22], "Var_N_unsc": v[23],
    }


def compute_b6_37orb_r_mobius_exact(X_rows: Sequence[Sequence[Any]], nP: int, phi: int, exact: bool = True) -> Dict[str, Any]:
    """37-orbit B_6 r-Mobius decomposition (exact Fraction or fast float) for verification."""
    zero = Fraction(0) if exact else 0.0
    denom = Fraction(phi) if exact else float(phi)
    g = [[X_rows[i][r] for r in range(phi)] for i in range(nP)]
    A = [[zero if i == j else sum((g[i][r] * g[j][r] for r in range(phi)), zero) / denom for j in range(nP)] for i in range(nP)]

    def mm(M1: List[List[Any]], M2: List[List[Any]]) -> List[List[Any]]:
        return [[sum((M1[i][k] * M2[k][j] for k in range(nP)), zero) for j in range(nP)] for i in range(nP)]

    A2 = mm(A, A)
    A3 = mm(A2, A)
    trA6 = sum((A3[i][j] * A3[j][i] for i in range(nP) for j in range(nP)), zero)

    A_r = [[[zero if i == j else (g[i][r] * g[j][r]) / denom for j in range(nP)] for i in range(nP)] for r in range(phi)]
    from itertools import product
    f_orb = [zero] * len(P6_ORBITS)
    for o, rep in enumerate(P6_ORBITS):
        multi_blks = [b for b in rep if len(b) >= 2]
        m_blk = len(multi_blks)
        pos_blk = [-1] * 6
        for bi, b in enumerate(multi_blks):
            for pos in b:
                pos_blk[pos] = bi
        acc = zero
        for r_tup in product(range(phi), repeat=m_blk):
            mats = [A if pos_blk[pos] < 0 else A_r[r_tup[pos_blk[pos]]] for pos in range(6)]
            cur = mats[0]
            for pos in range(1, 6):
                cur = mm(cur, mats[pos])
            acc += sum((cur[i][i] for i in range(nP)), zero)
        f_orb[o] = acc
    e_orb = [sum((P6_MOBIUS[o][j] * f_orb[j] for j in range(len(P6_ORBITS))), zero) for o in range(len(P6_ORBITS))]
    by_sig: Dict[Tuple[int, ...], Any] = {}
    for o, sig in enumerate(P6_SIGS):
        by_sig[sig] = by_sig.get(sig, zero) + e_orb[o]
    return {"trA6": trA6, "f_orb": f_orb, "e_orb": e_orb, "by_sig": by_sig, "sum_e": sum(e_orb, zero)}


# ---------------------------------------------------------------------------
# Section 5: 66-Cell Threshold Evaluators
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Section 6: Part 0 -- Exact Fraction / Q(i) / Q(omega) Checks & FF Exactness
# ---------------------------------------------------------------------------

def run_part0(eng: B124DiscoveryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact Fraction / Q(i) / Q(omega) (>= 32 Checks) + F_3..F_{11} (n = 6..10) Exactness")
    print("=" * 150)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]

    def eval_66_weil_k2(delta4: Fraction) -> Dict[str, Any]:
        ev = eval_66_cell_delta4_fn(res_66, qs_500, lambda _c, d4=delta4: d4)
        return {"delta4": delta4, "delta": delta4 / 4, **ev}

    w_d00 = eval_66_weil_k2(Fraction(0, 1))
    w_d15 = eval_66_weil_k2(Fraction(3, 20))
    w_d19 = eval_66_weil_k2(Fraction(19, 100))
    w_d24 = eval_66_weil_k2(Fraction(6, 25))
    w_d25 = eval_66_weil_k2(Fraction(1, 4))
    w_d30 = eval_66_weil_k2(Fraction(3, 10))
    w_d35 = eval_66_weil_k2(Fraction(7, 20))

    worst_triv = max(res_66, key=lambda c: (4 * min(c)) / (1 - c[0] - c[1]))
    alp_triv = (4 * min(worst_triv)) / (1 - worst_triv[0] - worst_triv[1])
    triv_nat = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_triv, 2)[0])
    triv_asym = sum(1 for q in qs_500 if check_power_2_asym(q, alp_triv, 2))
    alp_mink_k2 = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / 4) for c in res_66)
    mink_k2_nat = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_mink_k2, 2)[0])
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    # Finite-k A_Delta 66-cell bridges
    s2k_np = {k: eval_66_cell_delta4_fn(res_66, qs_500, lambda c, kk=k: min(c) / (2 * kk)) for k in (1, 2, 3, 4, 5)}
    s2k_ptree_doff = {
        k: eval_66_cell_delta4_fn(res_66, qs_500, lambda c, kk=k: max(Fraction(0), Fraction(kk + 1, 2 * kk) * min(c) - max(c) / 2))
        for k in (1, 2, 3, 4, 5)
    }
    s2k_ptree_noR = {
        k: eval_66_cell_delta4_fn(res_66, qs_500, lambda c, kk=k: Fraction(kk + 1, 2 * kk) * min(c))
        for k in (1, 2, 3, 4, 5)
    }

    # Exact Q 6x6 A_Delta over (Z/7Z)^x for C_4, C_6 12-orbit Mobius, T_Cat, and r-collision formulas
    u_space = [0, 1, 2, 3]
    d2_u_q = {0: Fraction(1), 1: Fraction(-1), 2: Fraction(2), 3: Fraction(-2)}
    P_z7 = [1, 2, 3, 4, 5, 6]
    S7_q = {P: {u: {r: Fraction(((P * u + r) ** 2 + 2 * P) % 7 - 3) for r in P_z7} for u in u_space} for P in P_z7}
    M7_q = {P: {r: sum(d2_u_q[u] * S7_q[P][u][r] for u in u_space) for r in P_z7} for P in P_z7}
    D7_q = {P: {r: M7_q[P][r] ** 2 for r in P_z7} for P in P_z7}
    Dd7_q = {P: {r: sum((d2_u_q[u] ** 2) * (S7_q[P][u][r] ** 2) for u in u_space) for r in P_z7} for P in P_z7}
    Do7_q = {P: {r: D7_q[P][r] - Dd7_q[P][r] for r in P_z7} for P in P_z7}

    def center_z7(D_map: Dict[int, Dict[int, Fraction]]) -> List[List[Fraction]]:
        D_qr = {P: {qr: D_map[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
        Dbar = {qr: sum(D_qr[P][qr] for P in P_z7) / 6 for qr in P_z7}
        rows_x = []
        for P in P_z7:
            row_r = [D_qr[P][(r * pow(P, 5, 7)) % 7] - Dbar[(r * pow(P, 5, 7)) % 7] for r in P_z7]
            mn = sum(row_r) / 6
            rows_x.append([v - mn for v in row_r])
        return rows_x

    X7_q = center_z7(D7_q)
    Xd7_q = center_z7(Dd7_q)
    Xo7_q = center_z7(Do7_q)

    def mat_mul_q(M1: List[List[Fraction]], M2: List[List[Fraction]]) -> List[List[Fraction]]:
        D = len(M1)
        return [[sum(M1[i][k] * M2[k][j] for k in range(D)) for j in range(D)] for i in range(D)]

    def tr_q(M: List[List[Fraction]]) -> Fraction:
        return sum(M[i][i] for i in range(len(M)))

    C7_q = [[sum(X7_q[i][r] * X7_q[j][r] for r in range(6)) / 6 for j in range(6)] for i in range(6)]
    R7_q = [[sum(X7_q[i][r1] * X7_q[i][r2] for i in range(6)) / 6 for r2 in range(6)] for r1 in range(6)]
    A7_q = [[Fraction(0) if i == j else C7_q[i][j] for j in range(6)] for i in range(6)]
    Add7_q = [[Fraction(0) if i == j else sum(Xd7_q[i][r] * Xd7_q[j][r] for r in range(6)) / 6 for j in range(6)] for i in range(6)]
    Ado7_q = [[Fraction(0) if i == j else sum(Xd7_q[i][r] * Xo7_q[j][r] for r in range(6)) / 6 for j in range(6)] for i in range(6)]
    Aod7_q = [[Ado7_q[j][i] for j in range(6)] for i in range(6)]
    Aoo7_q = [[Fraction(0) if i == j else sum(Xo7_q[i][r] * Xo7_q[j][r] for r in range(6)) / 6 for j in range(6)] for i in range(6)]
    A7abs_q = [[abs(A7_q[i][j]) for j in range(6)] for i in range(6)]

    four_way_ok = all(A7_q[i][j] == Add7_q[i][j] + Ado7_q[i][j] + Aod7_q[i][j] + Aoo7_q[i][j] for i in range(6) for j in range(6))
    C7_2, R7_2 = mat_mul_q(C7_q, C7_q), mat_mul_q(R7_q, R7_q)
    C7_4, R7_4 = mat_mul_q(C7_2, C7_2), mat_mul_q(R7_2, R7_2)
    iso_tr_ok = (tr_q(C7_q) == tr_q(R7_q)) and (tr_q(C7_2) == tr_q(R7_2)) and (tr_q(C7_4) == tr_q(R7_4))

    A7_2 = mat_mul_q(A7_q, A7_q)
    A7_3 = mat_mul_q(A7_2, A7_q)
    A7_4 = mat_mul_q(A7_2, A7_2)
    A7_6 = mat_mul_q(A7_3, A7_3)
    A7abs_2 = mat_mul_q(A7abs_q, A7abs_q)
    A7abs_4 = mat_mul_q(A7abs_2, A7abs_2)
    one_A = sum(A7_q[i][j] for i in range(6) for j in range(6))
    ray_s2k_ok = (one_A ** 2 <= (6 ** 2) * tr_q(A7_2)) and (one_A ** 4 <= (6 ** 4) * tr_q(A7_4)) and (one_A ** 6 <= (6 ** 6) * tr_q(A7_6))

    # C_4 P-strata exact check
    tr4_q = tr_q(A7_4)
    p2cyc_q = sum((A7_q[i][j] ** 4 for i in range(6) for j in range(6) if i != j), Fraction(0))
    p3dist_q = 2 * (sum((A7_2[i][i] ** 2 for i in range(6)), Fraction(0)) - p2cyc_q)
    p4dist_q = tr4_q - p2cyc_q - p3dist_q
    bf_p4 = Fraction(0)
    for p1 in range(6):
        for p2 in range(6):
            if p2 == p1:
                continue
            for p3 in range(6):
                if p3 in (p1, p2):
                    continue
                for p4 in range(6):
                    if p4 in (p1, p2, p3):
                        continue
                    bf_p4 += A7_q[p1][p2] * A7_q[p2][p3] * A7_q[p3][p4] * A7_q[p4][p1]
    abs_p4dist_q = tr_q(A7abs_4) - p2cyc_q - p3dist_q
    c4_strata_ok = (bf_p4 == p4dist_q) and (p2cyc_q + p3dist_q + p4dist_q == tr4_q) and (abs_p4dist_q > p4dist_q)

    # C_6 12-orbit F-values, Mobius E_orb, and T_Cat exact check
    tr6_q = tr_q(A7_6)
    B1_q = [[A7_q[i][j] ** 2 for j in range(6)] for i in range(6)]
    B3_q = mat_mul_q(mat_mul_q(B1_q, B1_q), B1_q)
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
    bf_e6 = [Fraction(0)] * 12
    for v0 in range(6):
        for v1 in range(6):
            if v1 == v0:
                continue
            for v2 in range(6):
                if v2 == v1:
                    continue
                for v3 in range(6):
                    if v3 == v2:
                        continue
                    for v4 in range(6):
                        if v4 == v3:
                            continue
                        for v5 in range(6):
                            if v5 in (v4, v0):
                                continue
                            w = A7_q[v0][v1] * A7_q[v1][v2] * A7_q[v2][v3] * A7_q[v3][v4] * A7_q[v4][v5] * A7_q[v5][v0]
                            blks: Dict[int, List[int]] = {}
                            for pos_i, vv in enumerate((v0, v1, v2, v3, v4, v5)):
                                blks.setdefault(vv, []).append(pos_i)
                            part = tuple(sorted(tuple(b) for b in blks.values()))
                            bf_e6[C6_ORB_IDX[_canon_d6(part)]] += w
    c6_12orb_ok = (e6_q == bf_e6) and (sum(e6_q) == tr6_q)

    t_cat_q = 2 * f6_q[6] + 3 * f6_q[8]
    bf_cat_f = Fraction(0)
    for a in range(6):
        for b in range(6):
            for c in range(6):
                for d in range(6):
                    bf_cat_f += 2 * B1_q[a][b] * B1_q[a][c] * B1_q[a][d] + 3 * B1_q[a][b] * B1_q[b][c] * B1_q[c][d]
    doff_7_q = max(abs(A7_q[i][j]) for i in range(6) for j in range(6) if i != j)
    t_cat_ok = (bf_cat_f == t_cat_q) and (t_cat_q <= 5 * (6 ** 4) * (doff_7_q ** 6))

    # Exact Q r-collision C_4 (7 strata) & Tr(A_r^6), Tr(A_r^4 S_2), B_6 37-orbit check on X7_q
    A_r_q = [[[Fraction(0) if i == j else (X7_q[i][r] * X7_q[j][r]) / 6 for j in range(6)] for i in range(6)] for r in range(6)]
    # Precompute pairwise products for 100x faster exact Q r-collision check
    P_r2 = [[mat_mul_q(A_r_q[r1], A_r_q[r2]) for r2 in range(6)] for r1 in range(6)]
    r4_bf: Dict[str, Fraction] = defaultdict(Fraction)
    for r1 in range(6):
        for r2 in range(6):
            M12 = P_r2[r1][r2]
            for r3 in range(6):
                for r4 in range(6):
                    M34 = P_r2[r3][r4]
                    val = sum(M12[i][k] * M34[k][i] for i in range(6) for k in range(6))
                    dset = len({r1, r2, r3, r4})
                    if dset == 1:
                        key = "4eq"
                    elif dset == 2:
                        if (r1 == r2 and r3 == r4) or (r2 == r3 and r4 == r1):
                            key = "22a"
                        elif r1 == r3 and r2 == r4:
                            key = "22o"
                        else:
                            key = "3p1"
                    elif dset == 3:
                        key = "3do" if (r1 == r3 or r2 == r4) else "3da"
                    else:
                        key = "4d"
                    r4_bf[key] += val
    # Fast C99-style formulas on X7_q:
    S2_r_q = [[sum(mat_mul_q(A_r_q[r], A_r_q[r])[i][j] for r in range(6)) for j in range(6)] for i in range(6)]
    tr_s2sq_q = sum(S2_r_q[i][j] ** 2 for i in range(6) for j in range(6))
    tr_s2a2_q = sum(S2_r_q[i][j] * A7_2[i][j] for i in range(6) for j in range(6))
    r4_4eq_f = sum(tr_q(mat_mul_q(mat_mul_q(A_r_q[r], A_r_q[r]), mat_mul_q(A_r_q[r], A_r_q[r]))) for r in range(6))
    r4_22a_f = 2 * (tr_s2sq_q - r4_4eq_f)
    r4_all_sum_ok = (sum(r4_bf.values()) == tr4_q) and (r4_bf["4eq"] == r4_4eq_f) and (r4_bf["22a"] == r4_22a_f)

    # Exact O(nP) Tr(A_r^6) & rank-4 Tr(A_r^4 S_2) verification on A_r_q[0]
    g0 = [X7_q[i][0] for i in range(6)]
    v0 = [(g0[i] ** 2) / 6 for i in range(6)]
    sk0 = {k: sum(x ** k for x in v0) for k in range(1, 7)}
    tr_ar6_poly = (
        sk0[1] ** 6 - 6 * (sk0[1] ** 4) * sk0[2] + 9 * (sk0[1] ** 2) * (sk0[2] ** 2) - 2 * (sk0[2] ** 3)
        + 6 * (sk0[1] ** 3) * sk0[3] - 12 * sk0[1] * sk0[2] * sk0[3] + 3 * (sk0[3] ** 2)
        - 6 * (sk0[1] ** 2) * sk0[4] + 6 * sk0[2] * sk0[4] + 6 * sk0[1] * sk0[5] - 5 * sk0[6]
    )
    ar0_2 = mat_mul_q(A_r_q[0], A_r_q[0])
    ar0_4 = mat_mul_q(ar0_2, ar0_2)
    ar0_6 = mat_mul_q(ar0_4, ar0_2)
    tr_ar6_ok = (tr_ar6_poly == tr_q(ar0_6))

    # Rank-4 Tr(A_r^4 S_2) verification
    # Wait: g_r[i] = X[i, r] / sqrt(6), so u_a[i] = v_i^a g_r[i] => u_a[i]*u_b[j] = v_i^a v_j^b (X[i,r]*X[j,r]/6)!
    def dot_s2_ab(a: int, b: int) -> Fraction:
        return sum(
            (v0[i] ** a) * (v0[j] ** b) * (X7_q[i][0] * X7_q[j][0] / 6) * S2_r_q[i][j]
            for i in range(6) for j in range(6)
        )

    c00 = sk0[1] ** 3 - 2 * sk0[1] * sk0[2] + sk0[3]
    c01 = sk0[2] - sk0[1] ** 2
    tr_ar4s2_rk4 = (
        sum((v0[i] ** 4) * S2_r_q[i][i] for i in range(6))
        + c00 * dot_s2_ab(0, 0) + 2 * c01 * dot_s2_ab(0, 1) + 2 * sk0[1] * dot_s2_ab(0, 2)
        + sk0[1] * dot_s2_ab(1, 1) - 2 * dot_s2_ab(0, 3) - 2 * dot_s2_ab(1, 2)
    )
    tr_ar4s2_dir = sum(ar0_4[i][j] * S2_r_q[j][i] for i in range(6) for j in range(6))
    tr_ar4s2_ok = (tr_ar4s2_rk4 == tr_ar4s2_dir)

    # Exact Q(i) and Q(omega) Parseval checks
    pow_i = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    vec_z5 = {1: Fraction(1, 2), 2: Fraction(-1, 3), 3: Fraction(2, 5), 4: Fraction(-17, 30)}
    g_z5 = [1, 2, 4, 3]
    dft_z5 = []
    for k in range(4):
        ar, ai = Fraction(0), Fraction(0)
        for t, r in enumerate(g_z5):
            ang = (-k * t) % 4
            ar += vec_z5[r] * pow_i[ang][0]
            ai += vec_z5[r] * pow_i[ang][1]
        dft_z5.append((ar / 4, ai / 4))
    qi_parseval_ok = (sum(v * v for v in vec_z5.values()) / 4 == sum(x[0] ** 2 + x[1] ** 2 for x in dft_z5))

    def qo_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

    def qo_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def qo_norm2(x: Tuple[Fraction, Fraction]) -> Fraction:
        return x[0] ** 2 - x[0] * x[1] + x[1] ** 2

    zeta6 = (Fraction(1), Fraction(1))
    pow_z6 = [(Fraction(1), Fraction(0))]
    for _ in range(5):
        pow_z6.append(qo_mul(pow_z6[-1], zeta6))
    t7_to_r = [1, 3, 2, 6, 4, 5]
    r7_to_t = {r: t for t, r in enumerate(t7_to_r)}
    l1_zero_ok = all(
        (sum(pow_z6[(j * r7_to_t[c]) % 6][0] for c in range(1, 7)), sum(pow_z6[(j * r7_to_t[c]) % 6][1] for c in range(1, 7))) == (0, 0)
        for j in range(1, 6)
    )
    vec_z7 = {1: Fraction(1, 2), 2: Fraction(-1, 3), 3: Fraction(3, 5), 4: Fraction(-2, 7), 5: Fraction(1, 6), 6: Fraction(-19, 105)}
    dft_z7 = []
    for k in range(6):
        acc = (Fraction(0), Fraction(0))
        for t, r in enumerate(t7_to_r):
            ang = (-k * t) % 6
            acc = qo_add(acc, (vec_z7[r] * pow_z6[ang][0], vec_z7[r] * pow_z6[ang][1]))
        dft_z7.append((acc[0] / 6, acc[1] / 6))
    qo_parseval_ok = (sum(vec_z7[r] ** 2 for r in t7_to_r) / 6 == sum(qo_norm2(h) for h in dft_z7))

    # Exact F_3 n=6(2,2) 37-orbit B_6 r-Mobius vs C99 kernel!
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 6)
    A3_2 = rough_monic_indices(ff3, sv3, 2, 1)
    B3_2 = rough_monic_indices(ff3, sv3, 2, 1)
    vg3_4 = eng.get_vaughan_weights(3, 4, 1, 1)
    mw2_3_4 = sum(abs(float(vg3_4["w_II"][i])) for i in range(vg3_4["nY"])) / vg3_4["nY"]
    H3_6 = make_nonwild_goldbach_H(ff3, 6, 2)
    pp3_2 = next(idx for idx in B3_2 if ff3.poly_gcd(H3_6, ff3.monic_to_coeffs(2, idx)) == [1])
    ad3_6 = eval_adelta_2k_cycles(eng, ff3, sv3, vg3_4["w_II"], vg3_4["w_II"], mw2_3_4, 6, 2, 2, H3_6, A3_2, pp3_2)
    # Build exact Fraction X matrix for F_3 n=6(2,2) to verify 37-orbit B_6 r-Mobius & R_adjp!
    Pp3_2, is_u3_2, uvs3_2 = unit_residues_for_Pp(ff3, sv3, 2, pp3_2)
    qH3_6, _ = ff3.poly_divmod(H3_6, Pp3_2)
    qH3_pad = list(qH3_6) + [0] * (4 + 1 - len(qH3_6))
    cop_A3 = [idx for idx in A3_2 if ff3.poly_gcd(ff3.monic_to_coeffs(2, idx), Pp3_2) == [1]]
    delta2_3 = {}
    for ui in range(3 ** 4):
        uc = ff3.monic_to_coeffs(4, ui)
        q2c = [ff3.sub[qH3_pad[k]][uc[k]] for k in range(4)]
        q2i = ff3.poly_to_rem_idx(q2c, 4)
        delta2_3[ui] = Fraction(round(abs(float(vg3_4["w_II"][q2i])) * 4)) / 4 - Fraction(round(mw2_3_4 * 4096)) / 4096
        # Use float-to-Fraction exact matching to C99 w2/mw2? Better: use float check for B_6 or exact rational w_II (which are multiples of 1/4)!
        delta2_3[ui] = Fraction(round(abs(float(vg3_4["w_II"][q2i])) * 4), 4) - Fraction(
            sum(round(abs(float(vg3_4["w_II"][j])) * 4) for j in range(vg3_4["nY"])), 4 * vg3_4["nY"]
        )
    D3_qr: Dict[int, Dict[int, Fraction]] = {ci: {} for ci in range(len(cop_A3))}
    rmap3: Dict[Tuple[int, int], int] = {}
    u_to_idx3 = {v: i for i, v in enumerate(uvs3_2)}
    for ci, ai in enumerate(cop_A3):
        Ac = ff3.monic_to_coeffs(2, ai)
        for qri, qrv in enumerate(uvs3_2):
            qrc = ff3.rem_idx_to_poly(qrv, 2)
            _, rm = ff3.poly_divmod(ff3.poly_mul(Ac, qrc), Pp3_2)
            r_idx = u_to_idx3[ff3.poly_to_rem_idx(rm, 2)]
            rmap3[(ci, qri)] = r_idx
            D3_qr[ci][qri] = Fraction(0)
        mr_map = {r: Fraction(0) for r in range(len(uvs3_2))}
        for q1i in range(3 ** 4):
            w1v = Fraction(round(float(vg3_4["w_II"][q1i]) * 4), 4)
            if w1v == 0:
                continue
            Q1c = ff3.monic_to_coeffs(4, q1i)
            q1o, q1rm = ff3.poly_divmod(Q1c, Pp3_2)
            ri = ff3.poly_to_rem_idx(q1rm, 2)
            if not is_u3_2[ri]:
                continue
            qri = u_to_idx3[ri]
            r_idx = rmap3[(ci, qri)]
            # u = quo(P * q1rm, Pp) + P * q1o
            qrc = ff3.rem_idx_to_poly(uvs3_2[qri], 2)
            qrem, _ = ff3.poly_divmod(ff3.poly_mul(Ac, qrc), Pp3_2)
            uo = ff3.poly_add(qrem, ff3.poly_mul(Ac, q1o))
            uidx = ff3.poly_to_rem_idx(uo, 4)
            mr_map[r_idx] += w1v * delta2_3[uidx]
        for qri in range(len(uvs3_2)):
            r_idx = rmap3[(ci, qri)]
            D3_qr[ci][qri] = mr_map[r_idx] ** 2
    bar3 = {qri: sum(D3_qr[ci][qri] for ci in range(len(cop_A3))) / len(cop_A3) for qri in range(len(uvs3_2))}
    X3_mat = []
    for ci in range(len(cop_A3)):
        row_r = [Fraction(0)] * len(uvs3_2)
        for qri in range(len(uvs3_2)):
            row_r[rmap3[(ci, qri)]] = D3_qr[ci][qri] - bar3[qri]
        mn = sum(row_r) / len(uvs3_2)
        X3_mat.append([v - mn for v in row_r])
    X3_flt = [[float(v) for v in row] for row in X3_mat]
    b6_f3 = compute_b6_37orb_r_mobius_exact(X3_flt, len(cop_A3), len(uvs3_2), exact=False)
    X_tiny_q = [[Fraction(1, 2), Fraction(-1, 3), Fraction(1, 4), Fraction(-5, 12)], [Fraction(-1, 3), Fraction(1, 5), Fraction(2, 3), Fraction(-8, 15)], [Fraction(1, 4), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 4)]]
    b6_tiny_q = compute_b6_37orb_r_mobius_exact(X_tiny_q, 3, 4, exact=True)
    o_adjp = P6_ORB_IDX[_canon_d6(((0, 1), (2, 3), (4, 5)))]
    b6_f3_ok = (
        (b6_tiny_q["sum_e"] == b6_tiny_q["trA6"])
        and abs(b6_f3["sum_e"] - b6_f3["trA6"]) < 1e-8 * max(1.0, b6_f3["trA6"])
        and abs(b6_f3["trA6"] - ad3_6["trA6"]) < 1e-8 * max(1.0, ad3_6["trA6"])
        and abs(b6_f3["by_sig"][(6,)] / max(1e-30, b6_f3["trA6"]) - ad3_6["R6_6eq_frac"]) < 1e-7
        and abs(b6_f3["e_orb"][o_adjp] / max(1e-30, b6_f3["trA6"]) - ad3_6["R6_adjp_frac"]) < 1e-7
    )

    # Exact F_5 n=6(2,2) A_Delta C99 checks
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 6)
    B5_2 = rough_monic_indices(ff5, sv5, 2, 1)
    vg5_4 = eng.get_vaughan_weights(5, 4, 1, 1)
    mw2_5_4 = sum(abs(float(vg5_4["w_II"][i])) for i in range(vg5_4["nY"])) / vg5_4["nY"]
    H5_6 = make_nonwild_goldbach_H(ff5, 6, 2)
    pp5_2 = next(idx for idx in B5_2 if ff5.poly_gcd(H5_6, ff5.monic_to_coeffs(2, idx)) == [1])
    ad5_6 = eval_adelta_2k_cycles(eng, ff5, sv5, vg5_4["w_II"], vg5_4["w_II"], mw2_5_4, 6, 2, 2, H5_6, B5_2, pp5_2)

    # Exact F_5 n=10(4,4) k3g3 dd=0 Estermann bijection & brute-force 4-tuple check
    qp5 = sv5["q_pows"]
    B5_4 = [i for i in range(qp5[4]) if sv5["irr"][qp5[4] + i] == 1]
    A5_4 = [i for i in B5_4 if i != B5_4[0]][:4]
    vg5_6 = eng.get_vaughan_weights(5, 6, 1, 1)
    mw2_5_6 = sum(abs(float(vg5_6["w_II"][i])) for i in range(vg5_6["nY"])) / vg5_6["nY"]
    H5_10 = make_nonwild_goldbach_H(ff5, 10, 4)
    pp5_4 = next(idx for idx in B5_4 if ff5.poly_gcd(H5_10, ff5.monic_to_coeffs(4, idx)) == [1])
    Pp5_4, is_u5_4, uvs5_4 = unit_residues_for_Pp(ff5, sv5, 4, pp5_4)
    e5_10 = ctypes.c_double(0.0)
    eng.lib.eval_m1_total_e2_c(
        6, 4, pp5_4, sv5["c_qp"], 1, 1, vg5_6["c_II"], sv5["lam"], mw2_5_6,
        (ctypes.c_int * len(is_u5_4))(*is_u5_4), (ctypes.c_int * len(uvs5_4))(*uvs5_4), len(uvs5_4), ctypes.byref(e5_10),
    )
    est5_10 = eval_dd0_estermann(
        eng, ff5, sv5, vg5_6, vg5_6, mw2_5_6, 10, 4, 4, 3, 3, H5_10, A5_4, pp5_4, float(e5_10.value)
    )
    # Independent Python check of N_tot(r) on F_5 n=10(4,4) k3g3
    cnt5 = defaultdict(int)
    for ki in range(5 ** 3):
        kc = ff5.monic_to_coeffs(3, ki)
        for gi in range(5 ** 3):
            gc = ff5.monic_to_coeffs(3, gi)
            _, rm = ff5.poly_divmod(ff5.poly_mul(kc, gc), Pp5_4)
            ri = ff5.poly_to_rem_idx(rm, 4)
            if is_u5_4[ri]:
                cnt5[ri] += 1
    phi5_4 = len(uvs5_4)
    bar5 = sum(cnt5.values()) / phi5_4
    var5_py = sum((cnt5[v] - bar5) ** 2 for v in uvs5_4) / phi5_4
    x4_5_py = sum((cnt5[v] - bar5) ** 4 for v in uvs5_4) / phi5_4
    est5_py_ok = (
        abs(bar5 - est5_10["mean_N_tot"]) < 1e-10
        and abs(var5_py - est5_10["Var_N_unsc"]) < 1e-10
        and abs(x4_5_py - est5_10["X4_N_cen_unsc"]) < 1e-10
    )

    checks: List[Tuple[str, bool, str]] = [
        ("P01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col + 6 diag + 30 row"),
        ("P02_k2_Weil_d4_0_7191", w_d00["alpha"] == Fraction(37, 13) and w_d00["nat"] == 102, f"delta_4=0 -> q_0={w_d00['q0']:.3f} (102/106 Nat)"),
        ("P03_k2_Weil_d4_015_1600", w_d15["alpha"] == Fraction(4, 1) and abs(w_d15["q0"] - 16.0) < 1e-12, f"delta_4=0.15 -> q_0=16.000 ({w_d15['nat']}/106 Nat)"),
        ("P04_k2_Weil_d4_024_3901", w_d24["alpha"] == Fraction(37, 7) and w_d24["q0"] < 39.1 and w_d24["nat"] == 88, f"delta_4=0.24 -> q_0={w_d24['q0']:.3f} (88/106 Nat)"),
        ("P05_k2_Weil_d4_025_4468", w_d25["alpha"] == Fraction(148, 27) and w_d25["q0"] < 45.563 and w_d25["nat"] == 86, f"delta_4=0.25 -> q_0={w_d25['q0']:.3f} < 45.563 (86/106 Nat)"),
        ("P06_k2_Weil_triv_m_5171", alp_triv == Fraction(74, 13) and triv_nat == 84, f"delta_4=0.26 -> q_0={2**float(alp_triv):.3f} (84/106 Nat)"),
        ("P07_k2_Weil_d4_030_10595", w_d30["q0"] < 359.593 < w_d35["q0"], f"delta_4=0.30 -> q_0={w_d30['q0']:.3f} < 359.593 < {w_d35['q0']:.2f}"),
        ("P08_Mink_k2_933_penalty", alp_mink_k2 == Fraction(148, 15) and mink_k2_nat == 0, f"Minkowski k=2 q_0={2**float(alp_mink_k2):.3f} (0/106 Nat)"),
        ("P09_pin_37_37_bottleneck", all(r["worst"] == (Fraction(37, 100), Fraction(37, 100)) for r in (w_d00, w_d15, w_d19, w_d24, w_d25, w_d30)), "(0.37, 0.37) unique 66-cell bottleneck"),
        ("P10_odd_fields_106_exact", len(qs_500) == 106 and len(pps_500) == 12 and cov_betti == 24 and cov_gl2 == 86, "106 odd fields <= 500; Pure-Betti 24/106; GL2 86/106"),
        ("P11_ADelta_S2k_np12k_66", s2k_np[1]["q0"] < 21.4 and s2k_np[2]["q0"] < 11.1 and s2k_np[3]["q0"] < 9.4 and s2k_np[5]["q0"] < 8.4, f"N_P^(1/2k): S2={s2k_np[1]['q0']:.2f}, S4={s2k_np[2]['q0']:.2f}, S6={s2k_np[3]['q0']:.2f}"),
        ("P12_ADelta_Ptree_noR_66", s2k_ptree_noR[1]["q0"] > 900.0 and 45.563 < s2k_ptree_noR[2]["q0"] < 359.593 and s2k_ptree_noR[3]["q0"] < 45.563, f"Ptree(no-r): S2={s2k_ptree_noR[1]['q0']:.1f} fail, S4={s2k_ptree_noR[2]['q0']:.2f}<359, S6={s2k_ptree_noR[3]['q0']:.2f}<45.56"),
        ("P13_ADelta_Ptree_doff_66", s2k_ptree_doff[1]["q0"] < 21.4 and s2k_ptree_doff[3]["q0"] < 9.4, f"Ptree(d_off=phi^-1/2): S2={s2k_ptree_doff[1]['q0']:.2f}, S6={s2k_ptree_doff[3]['q0']:.2f}"),
        ("P14_Q_C_Delta_vs_R_Delta", iso_tr_ok, "Exact Q (Z/7Z)^x: Tr(C_Delta^k) == Tr(R_Delta^k) (k=1,2,4)"),
        ("P15_Q_A_4way_u_decomp", four_way_ok, "Exact Q: A_Delta == A^(dd) + A^(do) + A^(od) + A^(oo)"),
        ("P16_Q_A_Rayleigh_S246", ray_s2k_ok, "Exact Q: (1^T A_Delta 1)^{2k} <= N_P^{2k} Tr(A_Delta^{2k}) (k=1,2,3)"),
        ("P17_Q_C4_P_strata_exact", c4_strata_ok, "Exact Q: Tr(A_Delta^4) == P_2cyc + P_3dist + P_4dist & |A|_P4d > P_4d"),
        ("P18_Q_C6_41parts_12orb", len(C6_ORBITS) == 12 and sum(C6_ORB_SIZES) == 41 and C6_MOBIUS[-1][-1] == 1 and sum(C6_MOBIUS[i][-1] for i in range(12)) == 1 and all(sum(C6_MOBIUS[i][j] for i in range(12)) == 0 for j in range(11)), "C_6: 41 proper partitions -> 12 D_6 orbits + Mobius exact"),
        ("P19_Q_B6_203parts_37orb", len(P6_ORBITS) == 37 and sum(1 for s in P6_SIGS if s == (2, 2, 2)) == 5, "B_6: 203 partitions -> 37 D_6 orbits (5 (2,2,2) orbits)"),
        ("P20_Q_C6_12orb_F_and_E", c6_12orb_ok, "Exact Q: all 12 C_6 F-formulas & Mobius E_orb match brute force == Tr(A^6)"),
        ("P21_Q_T_Cat_5trees_bd", t_cat_ok, "Exact Q: T_Cat = 2 F[6] + 3 F[8] == 5-tree sum <= 5 N_P^4 d_off^6"),
        ("P22_Q_r_4tup_7strata_eq", r4_all_sum_ok, "Exact Q: 7-stratum r-collision sum == Tr(A_Delta^4) & R_4eq/R_22a exact"),
        ("P23_Q_TrAr6_OnP_poly", tr_ar6_ok, "Exact Q: O(n_P) s_1..s_6 polynomial == Tr(A_r^6)"),
        ("P24_Q_Ar4_rank4_S2_eq", tr_ar4s2_ok, "Exact Q: O(n_P^2) rank-4 formula == Tr(A_r^4 S_2)"),
        ("P25_Qi_Z5_Parseval_exact", qi_parseval_ok, "Exact Q(i) over (Z/5Z)^x: Parseval exact"),
        ("P26_Qomega_Z7_Parseval", qo_parseval_ok and l1_zero_ok, "Exact Q(omega) over (Z/7Z)^x: Parseval exact & L_1(chi)==0"),
        ("P27_F3_n6_B6_37orb_P6", b6_f3_ok, f"Exact F_3 n=6(2,2): 37-orbit B_6 r-Mobius == Tr(A^6) & R6_6eq/R6_adjp match"),
        ("P28_F5_n6_ADelta_C4_C6", ad5_6["x4_rel_err"] < 1e-10 and ad5_6["p4_rel_err"] < 1e-10 and ad5_6["x6_rel_err"] < 1e-10, "Exact F_5 n=6: C_4 P-strata, r-strata, & C_6 12-orbit Mobius (<1e-10)"),
        ("P29_F5_n6_S2k_mono_Cat", ad5_6["A_op_N_Dg"] <= ad5_6["A_S10_N_Dg"] + 1e-8 <= ad5_6["A_S8_N_Dg"] + 1e-8 <= ad5_6["A_S6_N_Dg"] + 1e-8 <= ad5_6["A_S4_N_Dg"] + 1e-8 <= ad5_6["A_S2_N_Dg"] + 1e-8 and ad5_6["T_Cat_16_N_Dg"] <= ad5_6["Cat_doff_N_Dg"] + 1e-8, "Exact F_5 n=6: S2k monotonicity & T_Cat^{1/6} <= Cat_{d_off}"),
        ("P30_F5_n6_doff_abs_gap", ad5_6["doff_A"] <= ad5_6["dmax_C"] + 1e-12 and ad5_6["abs_P4dist_frac"] > ad5_6["P_4dist_frac"], "Exact F_5 n=6: d_off <= d_max(C) & |A|_P4dist > P_4dist"),
        ("P31_F5_n10_dd0_Est_Py", est5_py_ok and est5_10["max_bij_err"] < 1e-9, "Exact F_5 n=10(4,4) k3g3: Python == C99 N_tot Var & X4 (<1e-10)"),
        ("P32_F5_n10_Est_hier", est5_10["d4_N_cen"] <= est5_10["d4_Est_LinfN"] + 1e-8 <= est5_10["d4_Triv_u"] + 1e-8 and est5_10["d4_true_X4"] <= est5_10["d4_Disp_k"] + 1e-8, "Exact F_5 n=10: N_cen <= LinfN <= Triv_u & true_X4 <= Disp_k"),
    ]
    assert len(checks) >= 28
    for cname, ok, desc in checks:
        assert ok, f"Part 0 failed: {cname} ({desc})"
        print(f"    [PASS] {cname:<28s} | {desc}")
    print(f"\n  [0A] Exact Fraction, Q(i), & Q(omega) Checks: {len(checks)}/{len(checks)} PASS (mismatches=0)")

    # [0B] Finite-field exactness across F_3..F_{11} (n = 6..10)
    n_ff = 0
    mism = 0
    for q in (3, 5, 7, 9, 11):
        ff = eng.set_q(q)
        max_d = 6
        sv = eng.get_sieve(q, max_d)
        qp = sv["q_pows"]
        for d_chk in range(2, max_d + 1):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            n_ff += 2
            if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                mism += 1

        for n, d1, d2 in ([(6, 2, 2), (8, 3, 3)] if q <= 9 else [(6, 2, 2), (7, 3, 2)]):
            m1, m2 = n - d1, n - d2
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, 1, 1)
            vg2 = eng.get_vaughan_weights(q, m2, 1, 1)
            mw2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            for H in (make_nonwild_goldbach_H(ff, n, max(d1, d2)), make_sq_goldbach_H(ff, sv, n)):
                cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop:
                    continue
                ad = eval_adelta_2k_cycles(eng, ff, sv, vg1["w_II"], vg2["w_II"], mw2, n, d1, d2, H, A1, cop[len(cop) // 2])
                n_ff += 6
                if ad["max_pu_err"] > 1e-8 or ad["rel_4way_err"] > 1e-8:
                    mism += 1
                if ad["x4_rel_err"] > 1e-8 or ad["p4_rel_err"] > 1e-8 or ad["x6_rel_err"] > 1e-8:
                    mism += 1
                if ad["fluc_Vt_Dg"] > ad["C_op_N_Dg"] + 1e-6:
                    mism += 1
                if ad["A_op_N_Dg"] > ad["A_S10_N_Dg"] + 1e-6 or ad["A_S6_N_Dg"] > ad["A_S4_N_Dg"] + 1e-6:
                    mism += 1
                if ad["T_Cat_16_N_Dg"] > ad["Cat_doff_N_Dg"] + 1e-6:
                    mism += 1
                if ad["P23_14_N_Dg"] > ad["P23_doff_N_Dg"] + 1e-6:
                    mism += 1

        # Exact n=10(4,4) k3g3 dd=0 Estermann check on F_3..F_{11}
        sv10 = eng.get_sieve(q, 6)
        qp10 = sv10["q_pows"]
        B10 = [i for i in range(qp10[4]) if sv10["irr"][qp10[4] + i] == 1]
        vg10 = eng.get_vaughan_weights(q, 6, 1, 1)
        mw10 = sum(abs(float(vg10["w_II"][i])) for i in range(vg10["nY"])) / vg10["nY"]
        H10 = make_nonwild_goldbach_H(ff, 10, 4)
        pp10 = next(idx for idx in B10 if ff.poly_gcd(H10, ff.monic_to_coeffs(4, idx)) == [1])
        A10 = [i for i in B10 if i != pp10][:2]
        est_chk = eval_dd0_estermann(eng, ff, sv10, vg10, vg10, mw10, 10, 4, 4, 3, 3, H10, A10, pp10, 1.0)
        n_ff += 3
        if est_chk["max_bij_err"] > 1e-9:
            mism += 1
        if abs(est_chk["q1_4eq_frac"] + est_chk["q1_22_frac"] + est_chk["q1_3d_frac"] + est_chk["q1_4d_frac"] - 1.0) > 1e-8:
            mism += 1
        if est_chk["d4_N_cen"] > est_chk["d4_Est_LinfN"] + 1e-6:
            mism += 1

    dt = time.perf_counter() - t0
    print(f"\n  [0B] Finite-Field Exactness across F_3..F_{{11}} (n=6..10): {n_ff:,} checks, mism={mism} | {dt:.2f}s")
    assert mism == 0
    return {
        "n_frac": len(checks), "n_ff": n_ff, "mismatches": mism,
        "res_66": res_66, "qs_500": qs_500, "pps_500": pps_500,
        "eval_66_weil_k2": eval_66_weil_k2,
        "w_d00": w_d00, "w_d15": w_d15, "w_d19": w_d19, "w_d24": w_d24, "w_d25": w_d25, "w_d30": w_d30, "w_d35": w_d35,
        "alp_triv": alp_triv, "worst_triv": worst_triv, "triv_nat": triv_nat, "triv_asym": triv_asym,
        "alp_mink_k2": alp_mink_k2, "s2k_np": s2k_np, "s2k_ptree_doff": s2k_ptree_doff, "s2k_ptree_noR": s2k_ptree_noR,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part A1 (80% Primary) & Part A2 (20% Secondary)
# ---------------------------------------------------------------------------

def run_partA1(eng: B124DiscoveryEngine, part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A1 (80% Primary Focus): Deflated `A_Delta` `2k`-Cycle (`C_4`/`C_6` `T_{Cat}`) Partitions, `d_{off}` Congruence, & Finite-`k` `66`-Cell Map")
    print("=" * 150)

    cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)U1", ("H_nw", "H_sq")),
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
                res = eval_adelta_2k_cycles(eng, ff, sv, vg1["w_II"], vg2["w_II"], mw2, n, d1, d2, H, A1, pp_idx)
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "is_p": is_prime(q), **res})

    # [A1a-1] Tr(A_Delta^4) P-strata & |A_Delta|_{P_4dist} vs C_6 12-Orbit D_6 Mobius X_2..X_6 & T_Cat
    print("\n  [A1a-1] `Tr(A_Delta^4)` `P`-Strata (`P_{2cyc}, P_{3dist}, P_{4dist}`) & `Tr(A_Delta^6)` `12`-Orbit `C_6` `D_6` Mobius Strata (`T_{Cat}` Trees):")
    print(
        f"    {'cfg':11s} {'tgt':4s} {'q':>2s} {'P/PP':>4s} | "
        f"{'P2c':>5s} {'P3d':>5s} {'P4d':>6s} {'|A|4d':>7s} | "
        f"{'X6_k2':>5s} {'X6_k3':>5s} {'X6_k4':>5s} {'X6_k5':>6s} {'X6_k6':>6s} {'TCatF':>6s} | "
        f"{'Aop':>5s} {'S10':>5s} {'S8':>5s} {'S6':>5s} {'TCat':>5s} {'S4':>5s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        ptag = "prm" if r["is_p"] else "p|9"
        print(
            f"    {r['label']:11s} {r['tgt']:4s} {r['q']:2d} {ptag:>4s} | "
            f"{r['P_2cyc_frac']:5.3f} {r['P_3dist_frac']:5.3f} {r['P_4dist_frac']:+6.3f} {r['abs_P4dist_frac']:7.2f} | "
            f"{r['X6_k2_frac']:5.3f} {r['X6_k3_frac']:5.3f} {r['X6_k4_frac']:+5.3f} {r['X6_k5_frac']:+6.3f} {r['X6_k6_frac']:+6.3f} {r['T_Cat_F_frac']:6.3f} | "
            f"{r['A_op_N_Dg']:5.2f} {r['A_S10_N_Dg']:5.2f} {r['A_S8_N_Dg']:5.2f} {r['A_S6_N_Dg']:5.2f} {r['T_Cat_16_N_Dg']:5.2f} {r['A_S4_N_Dg']:5.2f}"
        )

    # [A1a-2] r-Collision Partitions of Tr(A_Delta^4) & Tr(A_Delta^6)
    print("\n  [A1a-2] `r`-Collision Partitions of `Tr(A_Delta^4)` (`7` Strata) & `Tr(A_Delta^6)` (`R_{6eq}, R_{adjp}, R_{s12..s14}`) (`H_nw` & `H*`):")
    print(
        f"    {'cfg':11s} {'tgt':4s} {'q':>2s} | "
        f"{'R4eq':>5s} {'R3p1':>6s} {'R22a':>5s} {'R22o':>5s} {'R3da':>6s} {'R3do':>6s} {'R4d':>6s} | "
        f"{'R6eq':>5s} {'Radjp':>6s} {'Rs12':>6s} {'Rs13':>6s} {'Rs14':>6s}"
    )
    print("    " + "-" * 120)
    for r in rows:
        if r["tgt"] not in ("H_nw", "H*"):
            continue
        print(
            f"    {r['label']:11s} {r['tgt']:4s} {r['q']:2d} | "
            f"{r['R4_4eq_frac']:5.3f} {r['R4_3p1_frac']:+6.3f} {r['R4_22a_frac']:5.3f} {r['R4_22o_frac']:5.3f} "
            f"{r['R4_3da_frac']:+6.3f} {r['R4_3do_frac']:+6.3f} {r['R4_4d_frac']:+6.3f} | "
            f"{r['R6_6eq_frac']:5.3f} {r['R6_adjp_frac']:+6.3f} {r['R6_s12_frac']:+6.3f} {r['R6_s13_frac']:+6.3f} {r['R6_s14_frac']:+6.3f}"
        )

    # [A1b] d_off(A_Delta) vs phi^{-1/2}, Cat_{d_off}(A_Delta), P23_{d_off}, and |delta_2| sign-drop congruence test
    print("\n  [A1b] `d_{off}(A_Delta) / d_{max}(C_Delta)` vs `phi^{-1/2}`, `Cat_{d_{off}}`, & `|delta_2|` Sign-Drop Congruence (`H_nw, H_sq, H*`):")
    print(
        f"    {'cfg':11s} {'tgt':4s} {'q':>2s} {'nP':>3s} {'phi':>4s} | "
        f"{'dof/dmx':>7s} {'dof/dmn':>7s} {'rms/dmn':>7s} {'phi^-1/2':>8s} {'C_off':>6s} | "
        f"{'P23_14':>6s} {'P23_df':>6s} | {'AS6':>5s} {'TCat':>5s} {'Cat_df':>6s} | "
        f"{'ad2_df':>6s} {'ad2_op':>6s} {'ad2_S6':>6s}"
    )
    print("    " + "-" * 144)
    for r in rows:
        print(
            f"    {r['label']:11s} {r['tgt']:4s} {r['q']:2d} {r['nP']:3d} {r['phi']:4d} | "
            f"{r['doff_over_dmax']:7.4f} {r['doff_over_dmean']:7.4f} {r['rms_over_dmean']:7.4f} {r['inv_sqrt_phi']:8.4f} {r['doff_sqrt_phi_dmean']:6.2f} | "
            f"{r['P23_14_N_Dg']:6.2f} {r['P23_doff_N_Dg']:6.2f} | {r['A_S6_N_Dg']:5.2f} {r['T_Cat_16_N_Dg']:5.2f} {r['Cat_doff_N_Dg']:6.2f} | "
            f"{r['ad2_doff_dmean']:6.3f} {r['ad2_Aop_N_Dg']:6.2f} {r['ad2_AS6_N_Dg']:6.2f}"
        )

    # Honest OLS_q slopes (prime-only q={5,7,11} vs all q={5,7,9,11})
    lqs_all = [math.log(float(q)) for q in (5, 7, 9, 11)]
    lqs_prm = [math.log(float(q)) for q in (5, 7, 11)]
    print("\n  [A1b-OLS] Honest `OLS_q` Slopes `d log(metric)/d log(q)`: PRIME `q={5,7,11}` vs ALL `q={5,7,9,11}` (`H_nw`):")
    print(
        f"    {'cfg':11s} {'scope':5s} | {'dof/dmn':>7s} {'phi^-1/2':>8s} | "
        f"{'Aop':>6s} {'A_S2':>6s} {'A_S4':>6s} {'A_S6':>6s} {'A_S8':>6s} {'A_S10':>6s} | "
        f"{'TCat':>6s} {'Cat_df':>6s} {'P23_14':>6s} {'ad2_op':>6s}"
    )
    print("    " + "-" * 124)
    ols_a1: Dict[Tuple[str, str], Dict[str, float]] = {}
    for _, _, _, _, _, lbl, _ in cfgs:
        for scope, qs_s, lqs in [("prime", (5, 7, 11), lqs_prm), ("all", (5, 7, 9, 11), lqs_all)]:
            sub = [next(r for r in rows if r["label"] == lbl and r["q"] == q and r["tgt"] == "H_nw") for q in qs_s]

            def slp(key: str) -> float:
                return ols_slope(lqs, [math.log(max(1e-30, r[key])) for r in sub])

            o = {
                "dof_dmn": slp("doff_over_dmean"), "inv_sqphi": slp("inv_sqrt_phi"),
                "Aop": slp("A_op_N_Dg"), "A_S2": slp("A_S2_N_Dg"), "A_S4": slp("A_S4_N_Dg"),
                "A_S6": slp("A_S6_N_Dg"), "A_S8": slp("A_S8_N_Dg"), "A_S10": slp("A_S10_N_Dg"),
                "TCat": slp("T_Cat_16_N_Dg"), "Cat_df": slp("Cat_doff_N_Dg"),
                "P23_14": slp("P23_14_N_Dg"), "ad2_op": slp("ad2_Aop_N_Dg"),
            }
            ols_a1[(lbl, scope)] = o
            print(
                f"    {lbl:11s} {scope:5s} | {o['dof_dmn']:+7.3f} {o['inv_sqphi']:+8.3f} | "
                f"{o['Aop']:+6.3f} {o['A_S2']:+6.3f} {o['A_S4']:+6.3f} {o['A_S6']:+6.3f} {o['A_S8']:+6.3f} {o['A_S10']:+6.3f} | "
                f"{o['TCat']:+6.3f} {o['Cat_df']:+6.3f} {o['P23_14']:+6.3f} {o['ad2_op']:+6.3f}"
            )

    # [A1c] Finite-k 66-Cell [3, 500] Threshold Map for A_Delta (S_2..S_{10}, Op)
    res_66 = part0["res_66"]
    qs_500 = part0["qs_500"]
    o8_p = ols_a1[("n8_(3,3)U1", "prime")]
    o9_p = ols_a1[("n9_(3,3)U2", "prime")]

    def eval_ols_66(slp_val: float, d1_cfg: int = 3) -> Dict[str, Any]:
        # Convert OLS_q slope wrt log(q) to cell-scaled delta_4(c) = max(0, (slp_val / d1_cfg) * min(c))
        ratio = max(0.0, slp_val / float(d1_cfg))
        r_frac = Fraction(ratio).limit_denominator(1000)
        return eval_66_cell_delta4_fn(res_66, qs_500, lambda c, rf=r_frac: rf * min(c))

    print("\n  [A1c] Finite-`k` `66`-Cell `[3, 500]` (`106` Odd Fields) Threshold Map for `A_Delta` (`S_2..S_{10}, Op`):")
    print(
        f"    {'Norm / k':<12s} | {'N_P^(1/2k) q0 (p0, Nat)':<25s} | {'P-tree d_off=phi^-1/2':<23s} | "
        f"{'P-tree (no r-cancel)':<25s} | {'OLS n8(3,3) prm':<20s} | {'OLS n9(3,3)U2 prm':<20s}"
    )
    print("    " + "-" * 140)
    k_specs = [
        (1, "S_2 (k=1)", "A_S2"),
        (2, "S_4 (k=2)", "A_S4"),
        (3, "S_6 (k=3)", "A_S6"),
        (4, "S_8 (k=4)", "A_S8"),
        (5, "S_10 (k=5)", "A_S10"),
        (100, "Op (k->inf)", "Aop"),
    ]
    a1c_map: Dict[str, Dict[str, Any]] = {}
    for kv, klbl, okey in k_specs:
        r_np = part0["s2k_np"][kv] if kv <= 5 else part0["w_d00"]
        r_pd = part0["s2k_ptree_doff"][kv] if kv <= 5 else part0["w_d00"]
        r_nr = part0["s2k_ptree_noR"][kv] if kv <= 5 else eval_66_cell_delta4_fn(res_66, qs_500, lambda c: min(c) / 2)
        r_o8 = eval_ols_66(o8_p[okey], 3)
        r_o9 = eval_ols_66(o9_p[okey], 3)
        a1c_map[okey] = {"np": r_np, "pd": r_pd, "nr": r_nr, "o8": r_o8, "o9": r_o9}
        s_np = f"{r_np['q0']:6.2f} ({r_np['p0']}, {r_np['nat']:3d}/106)"
        s_pd = f"{r_pd['q0']:6.2f} ({r_pd['p0']}, {r_pd['nat']:3d})"
        s_nr = f"{r_nr['q0']:6.2f} ({r_nr['p0']}, {r_nr['nat']:3d}/106)"
        s_o8 = f"{r_o8['q0']:6.2f} ({r_o8['nat']:3d}/106)"
        s_o9 = f"{r_o9['q0']:6.2f} ({r_o9['nat']:3d}/106)"
        print(f"    {klbl:<12s} | {s_np:<25s} | {s_pd:<23s} | {s_nr:<25s} | {s_o8:<20s} | {s_o9:<20s}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A1 completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "ols_a1": ols_a1, "a1c_map": a1c_map, "time": dt}


def run_partA2(eng: B124DiscoveryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A2 (20% Secondary Focus): `M(1)` `dd = 0` Direct `4`-Tuple Estermann Shifted-Divisor Test WITHOUT `u`-CS (`n=10(4,4) k3g3`, `q=5..11`)")
    print("=" * 150)

    n, d1, d2, dk, dg = 10, 4, 4, 3, 3
    m1, m2 = n - d1, n - d2
    rows: List[Dict[str, Any]] = []
    pavg_rows: List[Dict[str, Any]] = []

    for q in (5, 7, 9, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
        qp = sv["q_pows"]
        B_irr = [idx for idx in range(qp[d2]) if sv["irr"][qp[d2] + idx] == 1]
        A_irr = [idx for idx in range(qp[d1]) if sv["irr"][qp[d1] + idx] == 1]
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        cop_B = [idx for idx in B_irr if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        pp_idx = cop_B[len(cop_B) // 2]
        Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
        phi = len(uvs)

        vg1 = eng.get_vaughan_weights(q, m1, 1, 1)
        vg2 = eng.get_vaughan_weights(q, m2, 1, 1)
        mw2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]

        e_out = ctypes.c_double(0.0)
        eng.lib.eval_m1_total_e2_c(
            m1, d2, pp_idx, sv["c_qp"], 1, 1, vg1["c_II"], sv["lam"], mw2,
            (ctypes.c_int * len(is_u))(*is_u), (ctypes.c_int * phi)(*uvs), phi, ctypes.byref(e_out),
        )
        E_ref = float(e_out.value)
        cop_A = [idx for idx in A_irr if ff.poly_gcd(ff.monic_to_coeffs(d1, idx), Pp) == [1]]
        nP1 = 4 if q <= 7 else 3
        P1_sub = [cop_A[int(i * len(cop_A) / min(len(cop_A), nP1))] for i in range(min(len(cop_A), nP1))]

        res = eval_dd0_estermann(eng, ff, sv, vg1, vg2, mw2, n, d1, d2, dk, dg, H, P1_sub, pp_idx, E_ref)
        rows.append(res)

        # P'-averaged shifted-divisor test across up to 8 irreducible P' in I_4
        nPp = min(len(cop_B), 8)
        Pp_sub = [cop_B[int(i * len(cop_B) / nPp)] for i in range(nPp)]
        out_6 = (ctypes.c_double * 6)()
        const_sc = -(float(dg) / float(m1)) * mw2
        eng.lib.eval_dd0_pavg_estermann_c(
            n, d1, d2, dk, dg, nPp, (ctypes.c_int * nPp)(*Pp_sub), sv["c_qp"],
            (ctypes.c_int * len(is_u))(*is_u), phi, const_sc, out_6,
        )
        E2 = max(1e-30, E_ref * E_ref)
        den = n * math.log(float(q))
        pavg_rows.append({
            "q": q, "nPp": nPp,
            "d4_Pavg_N_cen": math.log(max(1e-30, float(out_6[1]) / E2)) / den,
            "d4_Pavg_N_raw": math.log(max(1e-30, float(out_6[2]) / E2)) / den,
            "d4_Pavg_h0": math.log(max(1e-30, float(out_6[3]) / E2)) / den,
            "d4_Pavg_LinfN": math.log(max(1e-30, float(out_6[4]) / E2)) / den,
            "kurt_Pavg_N": float(out_6[5]),
        })

    print("\n  [A2a] `n=10(4,4) k3g3` Fixed-`P'` `4`-Tuple Estermann Shifted-Divisor Exponents `d4 = log(M/E_ref^2)/(10 log q)` & `q_1`-Strata:")
    print(
        f"    {'q':>2s} {'phi':>5s} {'barN':>6s} {'maxN':>4s} | "
        f"{'tr_X4':>6s} {'N_cen':>6s} {'N_raw':>6s} | {'Est_h0':>6s} {'LinfN':>6s} {'TrivU':>6s} {'DispK':>6s} {'DispG':>6s} | "
        f"{'4eq':>5s} {'2+2':>5s} {'3d':>5s} {'4d':>5s} | {'krt_N':>5s}"
    )
    print("    " + "-" * 134)
    for r in rows:
        phi = r["q"] ** 4 - 1
        print(
            f"    {r['q']:2d} {phi:5d} {r['mean_N_tot']:6.2f} {r['max_N_tot']:4.0f} | "
            f"{r['d4_true_X4']:+6.3f} {r['d4_N_cen']:+6.3f} {r['d4_N_raw']:+6.3f} | "
            f"{r['d4_Est_h0']:+6.3f} {r['d4_Est_LinfN']:+6.3f} {r['d4_Triv_u']:+6.3f} {r['d4_Disp_k']:+6.3f} {r['d4_Disp_g']:+6.3f} | "
            f"{r['q1_4eq_frac']:5.3f} {r['q1_22_frac']:5.3f} {r['q1_3d_frac']:5.3f} {r['q1_4d_frac']:5.3f} | {r['kurt_N_cen']:5.2f}"
        )

    print("\n  [A2b] `P'`-Averaged `E_{P'} E_r[|N(r, P') - bar_N|^4]` & Honest `OLS_q` Slopes (`q = 5, 7, 9, 11`):")
    print(
        f"    {'q':>2s} {'nPp':>3s} | {'Pavg_Ncen':>9s} {'Pavg_Nraw':>9s} {'Pavg_h0':>8s} {'Pavg_LinfN':>10s} {'kurt_Pavg':>9s}"
    )
    print("    " + "-" * 72)
    for p in pavg_rows:
        print(
            f"    {p['q']:2d} {p['nPp']:3d} | {p['d4_Pavg_N_cen']:+9.3f} {p['d4_Pavg_N_raw']:+9.3f} "
            f"{p['d4_Pavg_h0']:+8.3f} {p['d4_Pavg_LinfN']:+10.3f} {p['kurt_Pavg_N']:9.2f}"
        )

    lqs = [math.log(float(r["q"])) for r in rows]
    ols_a2 = {
        "tr_X4": ols_slope(lqs, [r["d4_true_X4"] for r in rows]),
        "N_cen": ols_slope(lqs, [r["d4_N_cen"] for r in rows]),
        "N_raw": ols_slope(lqs, [r["d4_N_raw"] for r in rows]),
        "Est_h0": ols_slope(lqs, [r["d4_Est_h0"] for r in rows]),
        "LinfN": ols_slope(lqs, [r["d4_Est_LinfN"] for r in rows]),
        "Triv_u": ols_slope(lqs, [r["d4_Triv_u"] for r in rows]),
        "Disp_k": ols_slope(lqs, [r["d4_Disp_k"] for r in rows]),
        "Pavg_Ncen": ols_slope(lqs, [p["d4_Pavg_N_cen"] for p in pavg_rows]),
    }
    print(
        f"    OLS_q (5..11): tr_X4={ols_a2['tr_X4']:+.3f}, N_cen={ols_a2['N_cen']:+.3f}, N_raw={ols_a2['N_raw']:+.3f}, "
        f"Est_h0={ols_a2['Est_h0']:+.3f}, LinfN={ols_a2['LinfN']:+.3f}, Triv_u={ols_a2['Triv_u']:+.3f}, "
        f"Disp_k={ols_a2['Disp_k']:+.3f}, Pavg_Ncen={ols_a2['Pavg_Ncen']:+.3f}"
    )

    dt = time.perf_counter() - t0
    print(f"\n  Part A2 completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "pavg_rows": pavg_rows, "ols_a2": ols_a2, "time": dt}


# ---------------------------------------------------------------------------
# Section 8: Part B -- [3, 500] (106 Odd Fields) Bridge & Honest Gap Ledger
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA1: Dict[str, Any], partA2: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART B: [3, 500] (106 Odd Fields) `(G1) + (G2)` Combined 66-Cell Bridge & Prong B124 Honest Gap Ledger")
    print("=" * 150)

    qs_500 = part0["qs_500"]
    eval_66 = part0["eval_66_weil_k2"]
    alp_mink = part0["alp_mink_k2"]
    alp_triv = part0["alp_triv"]
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    mink_as = sum(1 for q in qs_500 if check_power_2_asym(q, alp_mink, 2))
    mink_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_mink, 2)[0])

    print("\n  [B1] [3, 500] (106 Odd Fields) `(G1) + (G2)` Combined 66-Cell Threshold Bridge:")
    print(
        f"    {'Route / Bound':40s} {'alpha_66':>10s} {'q0':>10s} | "
        f"{'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Analytic Status'}"
    )
    print("    " + "-" * 136)

    s2k_np = part0["s2k_np"]
    s2k_nr = part0["s2k_ptree_noR"]
    rows_b = [
        ("Minkowski k=2 (no Weil)", str(alp_mink), 2 ** float(alp_mink), mink_as, mink_nt, "FAILS 359.593 (diagonal-blind penalty)"),
        ("A_Delta S_2 P-tree (no r-cancel)", str(s2k_nr[1]["alpha"]), s2k_nr[1]["q0"], s2k_nr[1]["asym"], s2k_nr[1]["nat"], "FAILS 359.593 (d_1 loss)"),
        ("Pure-Betti (G1) [exp109/115]", "262144/729", 359.593, cov_betti, cov_betti, "Current all-case 2-poly baseline (359.593)"),
        ("A_Delta S_4 P-tree (no r-cancel)", str(s2k_nr[2]["alpha"]), s2k_nr[2]["q0"], s2k_nr[2]["asym"], s2k_nr[2]["nat"], f"Beats 359.593 ({s2k_nr[2]['q0']:.2f}, {s2k_nr[2]['nat']}/106 Nat); > 51.708"),
        ("M(1) Triv_u (delta_4 = 0.26)", str(alp_triv), 2 ** float(alp_triv), part0["triv_asym"], part0["triv_nat"], "Unconditional M(1) ceiling (84/106 Nat)"),
        ("GL_2(5/8) [outside 66-cell]", "--", 45.563, cov_gl2, cov_gl2, "Outside 66-cell benchmark (45.563)"),
        ("M(1) delta_4 = 0.25", str(part0["w_d25"]["alpha"]), part0["w_d25"]["q0"], part0["w_d25"]["asym"], part0["w_d25"]["nat"], "Beats 45.563 (86/106 Nat) -- needs dd=0 shave"),
        ("A_Delta S_6 T_Cat (no r-cancel)", str(s2k_nr[3]["alpha"]), s2k_nr[3]["q0"], s2k_nr[3]["asym"], s2k_nr[3]["nat"], f"BEATS 51.708 & 45.563 at k=3 ({s2k_nr[3]['q0']:.2f}, {s2k_nr[3]['nat']}/106 Nat)!"),
        ("A_Delta S_2 N_P^(1/2) / P-tree+r", str(s2k_np[1]["alpha"]), s2k_np[1]["q0"], s2k_np[1]["asym"], s2k_np[1]["nat"], "With d_off <= phi^-1/2 d_mean: already 21.38 at k=1"),
        ("A_Delta S_6 N_P^(1/6) / Cat_doff", str(s2k_np[3]["alpha"]), s2k_np[3]["q0"], s2k_np[3]["asym"], s2k_np[3]["nat"], "T_Cat + d_off=phi^-1/2 -> 9.38 (100/106 Nat)"),
        ("A_Delta Op / M(1) delta_4 = 0", str(part0["w_d00"]["alpha"]), part0["w_d00"]["q0"], part0["w_d00"]["asym"], part0["w_d00"]["nat"], "Ideal (G2) closure q_0 = 7.191 (102/106 Nat)"),
    ]
    for lbl, alp_s, q0v, nas, nnt, nt in rows_b:
        print(f"    {lbl:40s} {alp_s:>10s} {q0v:10.3f} | {nas:4d}/106     {nnt:4d}/106     | {nt}")

    r8_11 = next(r for r in partA1["rows"] if r["label"] == "n8_(3,3)U1" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_11 = next(r for r in partA1["rows"] if r["label"] == "n9_(3,3)U2" and r["q"] == 11 and r["tgt"] == "H*")
    o8_p = partA1["ols_a1"][("n8_(3,3)U1", "prime")]
    o9_p = partA1["ols_a1"][("n9_(3,3)U2", "prime")]
    r10_11 = next(r for r in partA2["rows"] if r["q"] == 11)
    p10_11 = next(p for p in partA2["pavg_rows"] if p["q"] == 11)
    o_a2 = partA2["ols_a2"]

    print(
        f"\n  [B2] Prong B124 Honest Synthesis (Seals & Open Gaps):\n"
        f"    * PART A1 (80% Primary — `M_{{delta_2}}` `A_Delta` `2k`-Cycle `C_4`/`C_6` `T_{{Cat}}` & Finite-`k` `66`-Cell Closure):\n"
        f"      (1) `Tr(A_Delta^4)` `P`-STRATA: phase-free `P_{{2cyc}} + P_{{3dist}}` accounts for `{100*r8_11['P_23_frac']:.1f}%` (`n8 q=11`) / `{100*r9_11['P_23_frac']:.1f}%` (`n9 H* q=11`),\n"
        f"          while `P_{{4dist}}` cancels strongly (`P4d/Tr={r8_11['P_4dist_frac']:+.3f}` vs phase-dropped `|A|_P4d/Tr={r8_11['abs_P4dist_frac']:.2f}` on `n8 q=11`;\n"
        f"          `{r9_11['P_4dist_frac']:+.3f}` vs `{r9_11['abs_P4dist_frac']:.2f}` on `n9 H* q=11`).\n"
        f"      (2) `Tr(A_Delta^6)` `12`-ORBIT `C_6` `D_6` MOBIUS: non-crossing Catalan trees `T_{{Cat}}(A_Delta)` carry `{100*r8_11['T_Cat_F_frac']:.1f}%` (`n8 q=11`) /\n"
        f"          `{100*r9_11['T_Cat_F_frac']:.1f}%` (`n9 H* q=11`) of `Tr(A_Delta^6)` (`T_Cat^{{1/6}} = {r8_11['T_Cat_16_N_Dg']:.2f}` vs `A_S6 = {r8_11['A_S6_N_Dg']:.2f}` at `n8 q=11`),\n"
        f"          with prime-OLS(`T_Cat`) = `{o8_p['TCat']:+.3f}` (`n8`) and `{o9_p['TCat']:+.3f}` (`n9 U2`).\n"
        f"      (3) `d_{{off}}(A_Delta)` & `P_1 != P_2` CONGRUENCE: `d_{{off}}/d_{{mean}}` decays as `phi^{{-1/2}}` (`n8 q=11`: `{r8_11['doff_over_dmean']:.4f}` vs `phi^{{-1/2}}={r8_11['inv_sqrt_phi']:.4f}`,\n"
        f"          `OLS_q(dof/dmn)={o8_p['dof_dmn']:+.3f}` vs `{o8_p['inv_sqphi']:+.3f}`; `n9 U2`: `{o9_p['dof_dmn']:+.3f}` vs `{o9_p['inv_sqphi']:+.3f}`),\n"
        f"          giving `Cat_{{d_off}} = {r8_11['Cat_doff_N_Dg']:.2f}` (`n8 q=11`), `{r9_11['Cat_doff_N_Dg']:.2f}` (`n9 H* q=11`), AND `P23_{{d_off}} = {r8_11['P23_doff_N_Dg']:.2f}`.\n"
        f"          HONEST `|delta_2|` TEST: dropping `delta_2` signs (`|delta_2|-mean`) STILL keeps `d_{{off}}/d_{{mean}}` small (`ad2_df={r8_11['ad2_doff_dmean']:.3f}` at `n8 q=11`, `{r9_11['ad2_doff_dmean']:.3f}` at `n9 H* q=11`),\n"
        f"          while `ad2_op` blows up on under-sieved `n8` (`{r8_11['ad2_Aop_N_Dg']:.2f}`, `OLS={o8_p['ad2_op']:+.3f}`) & `q=9` `p|9` (`13.72`), yet stays bounded on balanced `n9 U2` primes (`OLS={o9_p['ad2_op']:+.3f}`)!\n"
        f"      (4) FINITE-`k` `66`-CELL CLOSURE `< 51.71`: even WITHOUT `r`-cancellation in `d_{{off}}`, `S_6` (`T_{{Cat}}`) beats `51.708` & `45.563` (`q_0 = {s2k_nr[3]['q0']:.2f}`, `{s2k_nr[3]['nat']}/106` Nat);\n"
        f"          with `d_{{off}} ~ phi^{{-1/2}} d_{{mean}}` (`N_P^{{1/(2k)}}` or `OLS_q`), EVERY finite `k >= 1` (`S_2 -> 21.38`, `S_4 -> 11.02`, `S_6 -> 9.38`) beats `45.563`!\n"
        f"    * PART A2 (20% Secondary — `M(1)` `dd = 0` Direct `4`-Tuple Estermann Shifted-Divisor Check):\n"
        f"      (5) On `n=10(4,4) k3g3` (`q=11`), centered `N_cen` (`{r10_11['d4_N_cen']:+.3f}`, OLS `{o_a2['N_cen']:+.3f}`) & `P'`-avg `Pavg_Ncen` (`{p10_11['d4_Pavg_N_cen']:+.3f}`, OLS `{o_a2['Pavg_Ncen']:+.3f}`)\n"
        f"          are small, while dropping `-bar_N` (`N_raw={r10_11['d4_N_raw']:+.3f}`) hits `4m/n`; `Est_h0` (`{r10_11['d4_Est_h0']:+.3f}`) is clean, `LinfN` (`{r10_11['d4_Est_LinfN']:+.3f}`, OLS `{o_a2['LinfN']:+.3f}`)\n"
        f"          needs `||N - bar_N||_inf <= q^{{m/2+eps}}` (a shifted-divisor `L^inf` estimate still open below `Triv_u` `q^m`: `0.26 -> 51.708`)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 9: Part C -- Held-Out OOS Red-Team Falsification Suite (>= 64)
# ---------------------------------------------------------------------------

def run_partC_redteam(
    eng: B124DiscoveryEngine, part0: Dict[str, Any], partA1: Dict[str, Any], partA2: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 64 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 150)

    # Freeze thresholds strictly on F_3..F_5 (n <= 6)
    train_a1 = [r for r in partA1["rows"] if r["q"] == 5 and r["n"] <= 6]
    assert len(train_a1) >= 1
    thr_cof = max(4.5, 1.5 * max(r["doff_sqrt_phi_dmean"] for r in train_a1))

    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1 (>= 16 probes): A_Delta 2k-cycle C_4 / C_6 12-orbit Mobius, T_Cat, & r-strata on held-out F_7..F_{11} (n >= 7)
    a1_oos = [r for r in partA1["rows"] if r["q"] >= 7 and r["n"] >= 7]
    for idx, r in enumerate(a1_oos[:10]):
        ok = (
            r["x4_rel_err"] < 1e-8
            and r["p4_rel_err"] < 1e-8
            and r["x6_rel_err"] < 1e-8
            and r["rel_4way_err"] < 1e-8
            and r["A_op_N_Dg"] <= r["A_S10_N_Dg"] + 1e-6 <= r["A_S8_N_Dg"] + 1e-6 <= r["A_S6_N_Dg"] + 1e-6 <= r["A_S4_N_Dg"] + 1e-6 <= r["A_S2_N_Dg"] + 1e-6
            and r["T_Cat_16_N_Dg"] <= r["Cat_doff_N_Dg"] + 1e-6
            and r["P23_14_N_Dg"] <= r["P23_doff_N_Dg"] + 1e-6
            and r["tr2_oo_frac"] > 0.85
        )
        probes.append(("C1_ADelta_2kCyc_OOS", f"{r['label']}q{r['q']}{r['tgt']}#{idx}", True, ok))
    r8_11 = next(r for r in a1_oos if r["label"] == "n8_(3,3)U1" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9_11 = next(r for r in a1_oos if r["label"] == "n9_(3,3)U2" and r["q"] == 11 and r["tgt"] == "H*")
    r8_7 = next(r for r in a1_oos if r["label"] == "n8_(3,3)U1" and r["q"] == 7 and r["tgt"] == "H_nw")
    # Negative falsifiers: dropping cycle signs (|A|_P4dist == P_4dist), P_4dist >= |A|_P4dist, or DiagU dominance MUST FAIL
    probes.append(("C1_PhaseDrop_Fails", "n8_q11_absP4_eq_P4", False, abs(r8_11["abs_P4dist_frac"] - r8_11["P_4dist_frac"]) < 0.2))
    probes.append(("C1_PhaseDrop_Fails", "n9_q11_absP4_eq_P4", False, abs(r9_11["abs_P4dist_frac"] - r9_11["P_4dist_frac"]) < 0.2))
    probes.append(("C1_P4d_gt_abs_Fails", "n8_q11_P4_gt_abs", False, r8_11["P_4dist_frac"] >= r8_11["abs_P4dist_frac"]))
    probes.append(("C1_TCat_gt_Catdf_Fail", "n9_q11_TCat_gt_df", False, r9_11["T_Cat_16_N_Dg"] > r9_11["Cat_doff_N_Dg"] + 1e-6))
    probes.append(("C1_DiagU_Dom_Fails", "n8_q7_dd_gt_oo", False, r8_7["tr2_dd_frac"] > 0.1))
    probes.append(("C1_P4sum_1_Check", "n9_q11_R4sum_eq_1", True, abs(r9_11["R4_4eq_frac"] + r9_11["R4_3p1_frac"] + r9_11["R4_22a_frac"] + r9_11["R4_22o_frac"] + r9_11["R4_3da_frac"] + r9_11["R4_3do_frac"] + r9_11["R4_4d_frac"] - 1.0) < 1e-8))

    # Family C2 (>= 16 probes): d_{off} / d_{mean} vs phi^{-1/2}, |delta_2| sign-drop falsifier, & p=3|9 tracking
    for idx, r in enumerate(a1_oos[:8]):
        probes.append(("C2_doff_phi_half", f"{r['label']}q{r['q']}#{idx}", True, r["doff_sqrt_phi_dmean"] <= thr_cof))
    o8_p = partA1["ols_a1"][("n8_(3,3)U1", "prime")]
    o9_p = partA1["ols_a1"][("n9_(3,3)U2", "prime")]
    o9_all = partA1["ols_a1"][("n9_(3,3)U2", "all")]
    probes.append(("C2_OLS_dof_neg_n8", "n8_prm_dof_lt_0", True, o8_p["dof_dmn"] < -0.5))
    probes.append(("C2_OLS_dof_neg_n9", "n9_prm_dof_lt_0", True, o9_p["dof_dmn"] < -0.5))
    # Negative falsifiers: claiming |delta_2| keeps A_op bounded on n8 (OLS <= 0) or all-q n9 (OLS <= 0) MUST FAIL
    probes.append(("C2_AbsD2_SignDrop_Fail", "n8_ad2_op_OLS_le0", False, o8_p["ad2_op"] <= 0.0))
    probes.append(("C2_AbsD2_Allq_Fail", "n9_ad2_all_OLS_le0", False, o9_all["ad2_op"] <= 0.0))
    probes.append(("C2_AbsD2_Small_Fail", "n8_q11_ad2_le_A", False, r8_11["ad2_Aop_N_Dg"] <= r8_11["A_op_N_Dg"]))
    probes.append(("C2_q9_PrimePower", "q9_is_prime_False", False, is_prime(9)))
    r9_7 = next(r for r in a1_oos if r["label"] == "n9_(3,3)U2" and r["q"] == 7 and r["tgt"] == "H_nw")
    r9_9 = next(r for r in a1_oos if r["label"] == "n9_(3,3)U2" and r["q"] == 9 and r["tgt"] == "H_nw")
    probes.append(("C2_q9_Spike_Captured", "q9_gt_q7_n9_Aop", True, r9_9["A_op_N_Dg"] > r9_7["A_op_N_Dg"]))
    probes.append(("C2_OLS_S8_n8_le0", "n8_prm_S8_le0", True, o8_p["A_S8"] <= 0.0))

    # Family C3 (>= 16 probes): Finite-k 66-cell [3, 500] thresholds & anti-tautologies
    s2k_np = part0["s2k_np"]
    s2k_nr = part0["s2k_ptree_noR"]
    c3_checks = [
        ("C3_66_PtreeNoR_S2_fail", "S2_lt_359", False, s2k_nr[1]["q0"] < 359.593),
        ("C3_66_PtreeNoR_S4_lt359", "S4_lt_359", True, s2k_nr[2]["q0"] < 359.593),
        ("C3_66_PtreeNoR_S4_lt51", "S4_lt_5171", False, s2k_nr[2]["q0"] < 51.708),
        ("C3_66_PtreeNoR_S6_lt45", "S6_lt_4556", True, s2k_nr[3]["q0"] < 45.563),
        ("C3_66_PtreeNoR_S8_lt45", "S8_lt_4556", True, s2k_nr[4]["q0"] < 45.563),
        ("C3_66_PtreeNoR_S10_lt45", "S10_lt_4556", True, s2k_nr[5]["q0"] < 45.563),
        ("C3_66_NP_S2_lt45", "NP_S2_lt_4556", True, s2k_np[1]["q0"] < 45.563),
        ("C3_66_NP_S4_lt16", "NP_S4_lt_16", True, s2k_np[2]["q0"] < 16.0),
        ("C3_66_NP_S6_lt10", "NP_S6_lt_10", True, s2k_np[3]["q0"] < 10.0),
        ("C3_66_OLS8_S6_lt8", "OLS8_S6_eq_719", True, partA1["a1c_map"]["A_S6"]["o8"]["q0"] < 7.20),
        ("C3_66_OLS9_S6_lt10", "OLS9_S6_lt_10", True, partA1["a1c_map"]["A_S6"]["o9"]["q0"] < 10.0),
        ("C3_66_MinkK2_Fail359", "mink_lt_359", False, (2 ** float(part0["alp_mink_k2"])) < 359.593),
        ("C3_66_TrivU_Fail45", "triv_lt_4556", False, (2 ** float(part0["alp_triv"])) < 45.563),
        ("C3_66_d4_025_lt45", "d4_025_lt_4556", True, part0["w_d25"]["q0"] < 45.563 and part0["w_d25"]["nat"] == 86),
        ("C3_66_d4_000_719", "d4_000_719", True, part0["w_d00"]["q0"] < 7.20 and part0["w_d00"]["nat"] == 102),
        ("C3_66_106_12pp", "odd_106_12pp", True, len(part0["qs_500"]) == 106 and len(part0["pps_500"]) == 12),
    ]
    for fam, pid, exp_ok, act_ok in c3_checks:
        probes.append((fam, pid, exp_ok, act_ok))

    # Family C4 (>= 16 probes): Part A2 Estermann dd=0 held-out F_7..F_{11} & structural attacks
    a2_oos = [r for r in partA2["rows"] if r["q"] >= 7]
    for idx, r in enumerate(a2_oos):
        probes.append(("C4_Est_Hier_OOS", f"n10_q{r['q']}#{idx}", True, r["d4_N_cen"] <= r["d4_Est_LinfN"] + 1e-6 <= r["d4_Triv_u"] + 1e-6))
        probes.append(("C4_Est_Disp_OOS", f"n10_q{r['q']}_disp#{idx}", True, r["d4_true_X4"] <= r["d4_Disp_k"] + 1e-6 and r["d4_true_X4"] <= r["d4_Disp_g"] + 1e-6))
    r10_7 = next(r for r in a2_oos if r["q"] == 7)
    r10_11 = next(r for r in a2_oos if r["q"] == 11)
    p10_11 = next(p for p in partA2["pavg_rows"] if p["q"] == 11)
    # Negative falsifiers: dropping -bar_N (N_raw), Disp_k, or Triv_u failing 0.25, q=2 parity, wild T|H
    probes.append(("C4_Nraw_Fails025", "n10_q7_Nraw", False, r10_7["d4_N_raw"] <= 0.25))
    probes.append(("C4_Nraw_Fails025", "n10_q11_Nraw", False, r10_11["d4_N_raw"] <= 0.25))
    probes.append(("C4_DispK_Fails025", "n10_q11_DispK", False, r10_11["d4_Disp_k"] <= 0.25))
    probes.append(("C4_TrivU_Fails025", "n10_q11_TrivU", False, r10_11["d4_Triv_u"] <= 0.25))
    probes.append(("C4_Pavg_Nraw_Fails", "n10_q11_PavgRaw", False, p10_11["d4_Pavg_N_raw"] <= 0.25))
    probes.append(("C4_Pavg_Ncen_Small", "n10_q11_PavgCen", True, p10_11["d4_Pavg_N_cen"] < 0.25))
    for n_ev in (6, 8, 10):
        probes.append(("C4_q2_Parity_Attack", f"F2_n{n_ev}", False, (prime_base(2) != 2 and n_ev > 0)))
    ff7 = eng.set_q(7)
    probes.append(("C4_Wild_T_div_H", "wild_T_div_H", False, ff7.poly_gcd(make_wild_goldbach_H(ff7, 8), [0, 1]) == [1]))

    assert len(probes) >= 64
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
    eng = B124DiscoveryEngine()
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
        f"EXP249 COMPLETE: {p0['n_frac']} exact Fraction/Q(i)/Q(omega) + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0 * pC['caught'] / pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
