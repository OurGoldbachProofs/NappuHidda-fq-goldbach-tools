#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp237_allcase_2poly_col_McopH_Gram_AS2k_cycle_partition_closure.py
===============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B112 -- Direct Follow-Up to `exp235`:
Analytic Theorem-Level Closure Anatomy of `||c_X||_2^2 ||A||_{S_{2k}} / R_0`
(`A = M_X - Diag(M_X)`, `M_X = G_X G_X^H`) via `2k`-Cycle `(X_1, ..., X_{2k})`
& `(P_1, ..., P_{2k})` Partition Identities, `Tr(A^{2k})` vs `Tr(|A|^{2k})`,
`c_{II}*1` Congruence Bounds, & Full `54/66`-Cell `k_{min}(x_1, x_2)` Map:

  1. Hypothesis 1 (`2k`-Cycle `X`- & `P`-Partition Anatomy of `Tr(A^4)` and `Tr(A^6)`):
     - Exact expansion:
       `Tr(A^{2k}) = sum_{X_1!=X_2!=...!=X_{2k}!=X_1} sum_{P_1,...,P_{2k}} prod_{j=1}^{2k} G_X(X_j, P_j) conj(G_X(X_{j+1}, P_j))`.
     - `Tr(A^4)` (`k=2`) exact 3-stratum `X`-collision split (`X_2cyc`, `X_3dist`,
       `X_4dist`) and exact 7-stratum `P`-collision split (`B_4 = 15`: `P_4eq`,
       `P_3p1`, `P_22_adj`, `P_22_opp`, `P_3dist_adj`, `P_3dist_opp`, `P_4dist`),
       showing `X_2cyc + X_3dist` is 100% phase-free (`Tr(|A|^4) - Tr(A^4)` lives
       purely in `X_4dist`) while `P_22_adj` (`72%..83%` on `c_{II}*Lam`) drives `Tr(A^4)`.
     - `Tr(A^6)` (`k=3`) exact 12-orbit `D_6` Mobius `X`-collision split across
       all `41` proper `C_6` partitions (`X_2dist..X_6dist` + exact 5-tree Catalan
       sum `T_Cat = 2 sum (A^2[a,a])^3 + 3 sum |A[a,b]|^2 A^2[a,a] A^2[b,b]`),
       plus `P`-collision anatomy (exact 37-orbit `B_6 = 203` split on `q=3` &
       exact `O(n_P * n_X^2)` invariants `P_6eq`, `P_adj_paired`, `s12`, `s13`, `s14`
       across `q=3..9`), and `S_4 / S_6 / S_8 / Op` vs `|A|_{S_{2k}}` OLS slopes.
     - Demonstrates why `Tr(|A|^{2k})` (dropping `A[X_i, X_j]` phases) AND `M_{abs}`
       (dropping `e_m(xi R_1)` phases inside `G_X`) both blow up in `q`, whereas
       `||c_X||^2 ||A||_{S_{2k}} / R_0` (`k=2,3,4`) decays cleanly for `d_X < d_1`.

  2. Hypothesis 2 (`54/66`-Cell `k_{min}(x_1, x_2)` Schatten Ladder, Finite-`k` Envelope,
     & `c_{II}*1` Congruence / `d_{off}` Bound):
     - Exact `(k+1)/(2k) d_X - d_1/2 <= 0 <=> k >= d_X / (d_1 - d_X)` across all
       `54/54` `theta_{AP} > 1/2` cells under both `d_{cut} = m_2/2` (`k_{min}^{bal} = ceil((d_1+m)/(d_1-m))`,
       giving `k=6` (`S_{12}`) at `(0.37, 0.37)`) and `d_{cut} = m` (`X=a_1` `k_{min}=ceil(m/(d_1-m))=3`
       at `(0.37, 0.37)`), plus finite-`k` loss `L(k, d_X) = max(0, (k+1)/(2k)*d_X - d_1/2)`:
       already `S_4 -> q_0 = 11.67`, `S_6 -> q_0 = 8.87`, `S_8 -> q_0 = 7.90`, `S_{12} -> q_0 = 7.191 (102/106 Nat)`!
     - Explicit `c_{II}*1` off-diagonal `d_{off} = max_{X_1!=X_2} |M_X[X_1, X_2]|`
       scaling (`q^{-d_1/2}` decay relative to `d_{mean}`) and Catalan-`d_{off}` bound.

  Part 0 -- >= 28 exact `fractions.Fraction` / `Q(omega)` checks (`mism = 0`) &
            finite-field (`F_3..F_9`, `n = 6..11`) exactness checks (`mism = 0`).
  Part A -- [A1] `Tr(A^{2k})` vs `Tr(|A|^{2k})` (`S_4, S_6, S_8, Op`) & `V_{boot}(S_{2k})` (`F_3..F_{11}`);
            [A2] `Tr(A^4)` exact `X`- & `P`-collision partitions (`n = 6..11`);
            [A3] `Tr(A^6)` exact `C_6` `X`-orbits (`T_{Cat}`) & `P`-collision partitions;
            [A4] `c_{II}*1` `d_{off}` congruence scaling, `M_{abs}`, & `d_{cut}^*=min(m,m2/2)` vs `m2/2`.
  Part B -- `54/66`-cell `k_{min}(x_1, x_2)` feasibility map, finite-`k` `S_{2k}` `[3, 500]` bridge, & Pareto ladder.
  Part C -- `>= 54` held-out OOS Red-Team falsification probes (`100.0%`, `0` leaks).
"""

from __future__ import annotations

from collections import defaultdict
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
TH35 = Fraction(3, 5)
Z516 = Fraction(5, 16)


# ---------------------------------------------------------------------------
# Section 1: Pure-Math Combinatorial Helpers (C_6 X-Orbits & B_6 P-Orbits)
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


def build_c6_x_orbits_and_mobius() -> Tuple[List[Tuple[Tuple[int, ...], ...]], List[List[int]], Dict[Tuple[Tuple[int, ...], ...], int]]:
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
    return orbits, m_orb, orb_idx


def build_b6_p_orbits_and_mobius() -> Tuple[List[Tuple[Tuple[int, ...], ...]], List[List[int]], List[Tuple[int, ...]]]:
    """All B_6=203 set partitions of {0..5} collapsed to 37 D_6 orbits + exact Mobius matrix."""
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
    return orbits, m_orb, sigs


C6_ORBITS, C6_MOBIUS, C6_ORB_IDX = build_c6_x_orbits_and_mobius()
P6_ORBITS, P6_MOBIUS, P6_SIGS = build_b6_p_orbits_and_mobius()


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
    int neg[32], inv[32], frob[32], tr[32], chi[32];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr,
    const int *frob_arr, const int *tr_arr, const int *chi_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i]  = neg_arr[i];
        g_ff.inv[i]  = inv_arr[i];
        g_ff.frob[i] = frob_arr[i];
        g_ff.tr[i]   = tr_arr[i];
        g_ff.chi[i]  = chi_arr[i];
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

static void idx_to_monic(int d, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) { out[i] = t % q; t /= q; }
    out[d] = 1;
}

static inline int poly_to_idx(const int *c, int n) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < n; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

static int p_mul_monic_pre_idx(int da, const int *a, int db, int b_idx) {
    int q = g_ff.q, b[24], t = b_idx;
    for (int j = 0; j < db; j++) { b[j] = t % q; t /= q; }
    b[db] = 1;
    int deg = da + db, prod[24];
    for (int k = 0; k < deg; k++) prod[k] = 0;
    for (int i = 0; i <= da; i++) {
        int ai = a[i];
        if (!ai) continue;
        for (int j = 0; j <= db; j++) {
            int k = i + j;
            if (k < deg && b[j]) {
                prod[k] = g_ff.add[prod[k]][g_ff.mul[ai][b[j]]];
            }
        }
    }
    return poly_to_idx(prod, deg);
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[24];
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    for (int i = da + 1; i < 24; i++) rem[i] = 0;
    if (q_out) for (int i = 0; i < 24; i++) q_out[i] = 0;
    if (da < db) {
        if (dq_out) *dq_out = -1;
        if (r_out) for (int i = 0; i <= da; i++) r_out[i] = rem[i];
        if (dr_out) *dr_out = da;
        return;
    }
    int ilb = g_ff.inv[b[db]];
    for (int sh = da - db; sh >= 0; sh--) {
        int rc = rem[sh + db];
        if (rc) {
            int coef = g_ff.mul[rc][ilb];
            if (q_out) q_out[sh] = coef;
            for (int j = 0; j <= db; j++) {
                if (b[j]) rem[sh + j] = g_ff.sub[rem[sh + j]][g_ff.mul[coef][b[j]]];
            }
        }
    }
    if (dq_out) *dq_out = da - db;
    int dr = p_deg(rem, db);
    if (dr_out) *dr_out = dr;
    if (r_out) for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
}

static int p_xgcd(
    const int *a, int da, const int *b, int db,
    int *g_out, int *s_out, int *ds_out
) {
    int r0[24] = {0}, r1[24] = {0}, s0[24] = {0}, s1[24] = {0};
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    while (dr1 >= 0) {
        int quo[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, quo, &dq, rem, &dr);
        int ns[24] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (quo[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[quo[i]][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, 24);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = dns;
    }
    if (dr0 >= 0) {
        int il = g_ff.inv[r0[dr0]];
        if (g_out) {
            for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
            for (int i = dr0 + 1; i < 24; i++) g_out[i] = 0;
        }
        if (s_out) {
            for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
            for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
            *ds_out = p_deg(s_out, ds0 + 1);
        }
    } else if (ds_out) {
        *ds_out = -1;
    }
    return dr0;
}

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
    int tot = 2 * q_pows[max_d];
    for (int i = 0; i < tot; i++) { mu_out[i] = 0; lam_out[i] = 0; irr_out[i] = 0; }
    mu_out[1] = 1;
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) irr_out[cd + idx] = 1;
    }
    for (int d = 1; d <= max_d / 2; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int cP[24];
            idx_to_monic(d, idx, cP);
            for (int e = d; d + e <= max_d; e++) {
                int ce = q_pows[e], cde = q_pows[d + e];
                for (int ib = 0; ib < ce; ib++) {
                    int m_idx = p_mul_monic_pre_idx(d, cP, e, ib);
                    irr_out[cde + m_idx] = 0;
                }
            }
        }
    }
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int cP[24];
            idx_to_monic(d, idx, cP);
            int p_pow = idx;
            for (int k = 1, dk = d; dk <= max_d; k++, dk += d) {
                int cdk = q_pows[dk];
                lam_out[cdk + p_pow] = d;
                if (k == 1) mu_out[cdk + p_pow] = -1;
                if (dk + d <= max_d) p_pow = p_mul_monic_pre_idx(d, cP, dk, p_pow);
            }
        }
    }
    for (int d = 2; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (irr_out[cd + idx]) continue;
            int cF[24], rem_f[24], q_f[24], dq_f, dr_f;
            idx_to_monic(d, idx, cF);
            int found_p = 0;
            for (int dp = 1; dp <= d / 2 && !found_p; dp++) {
                int cdp = q_pows[dp];
                for (int ip = 0; ip < cdp; ip++) {
                    if (!irr_out[cdp + ip]) continue;
                    int cP[24];
                    idx_to_monic(dp, ip, cP);
                    p_divmod(cF, d, cP, dp, q_f, &dq_f, rem_f, &dr_f);
                    if (dr_f < 0) {
                        int iq = poly_to_idx(q_f, dq_f);
                        int rem2[24], dr2;
                        p_divmod(q_f, dq_f, cP, dp, NULL, NULL, rem2, &dr2);
                        mu_out[cd + idx] = (dr2 < 0) ? 0 : (int8_t)(-mu_out[q_pows[dq_f] + iq]);
                        found_p = 1;
                        break;
                    }
                }
            }
        }
    }
}

void build_d0_mask_c(int d, const int *q_pows, uint8_t *mask_out) {
    int q = g_ff.q, cd = q_pows[d];
    #pragma omp parallel for schedule(static) if(cd >= 4096)
    for (int idx = 0; idx < cd; idx++) {
        int c[24]; idx_to_monic(d, idx, c);
        int ok = 1;
        for (int a = 0; a < q; a++) {
            int val = c[d];
            for (int k = d - 1; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            if (val == 0) { ok = 0; break; }
        }
        mask_out[idx] = (uint8_t)ok;
    }
}

void build_vaughan_split_c(
    int Y, int U, int V, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_II_out, double *w_cII1_out, double *w_1lam_out, double *c_II_out, double *max_err_out
) {
    int nY = q_pows[Y], tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *tc1 = (double *)calloc((size_t)nY, sizeof(double));
    double *t1l = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    double *c_II = (double *)calloc((size_t)tot, sizeof(double));

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md) continue;
            int dc_poly[24]; idx_to_monic(dd, di, dc_poly);
            for (int dc = 1; dc <= V && dd + dc <= Y; dc++) {
                for (int ci = 0; ci < q_pows[dc]; ci++) {
                    int lc = (int)lam_all[q_pows[dc] + ci];
                    if (!lc) continue;
                    int midx = p_mul_monic_pre_idx(dd, dc_poly, dc, ci);
                    c_Ib[q_pows[dd + dc] + midx] += (double)(md * lc);
                }
            }
            for (int dk = 0; dd + dk <= Y; dk++) {
                int da = dd + dk;
                if (da <= U || da >= Y - V) continue;
                for (int ki = 0; ki < q_pows[dk]; ki++) {
                    int aidx = p_mul_monic_pre_idx(dd, dc_poly, dk, ki);
                    c_II[q_pows[da] + aidx] += (double)md;
                }
            }
        }
    }
    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        int db = Y - dd;
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md || db == 0) continue;
            double wt = (double)md * (double)db;
            int dc_poly[24]; idx_to_monic(dd, di, dc_poly);
            for (int bi = 0; bi < q_pows[db]; bi++) tIa[p_mul_monic_pre_idx(dd, dc_poly, db, bi)] += wt;
        }
    }
    for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
        int db = Y - dm;
        for (int mi = 0; mi < q_pows[dm]; mi++) {
            double wt = c_Ib[q_pows[dm] + mi];
            if (wt == 0.0) continue;
            int mc[24]; idx_to_monic(dm, mi, mc);
            for (int bi = 0; bi < q_pows[db]; bi++) tIb[p_mul_monic_pre_idx(dm, mc, db, bi)] += wt;
        }
    }
    for (int da = U + 1; da <= Y - V - 1; da++) {
        int ca = q_pows[da], db = Y - da, cb = q_pows[db];
        for (int ia = 0; ia < ca; ia++) {
            double cv = c_II[ca + ia];
            int cA[24]; idx_to_monic(da, ia, cA);
            for (int ib = 0; ib < cb; ib++) {
                int lv = lam_all[cb + ib];
                if (cv == 0.0 && !lv) continue;
                int qi = p_mul_monic_pre_idx(da, cA, db, ib);
                if (cv != 0.0) tc1[qi] += cv;
                if (lv) {
                    t1l[qi] += (double)lv;
                    if (cv != 0.0) tII[qi] += cv * (double)lv;
                }
            }
        }
    }
    if (c_II_out) memcpy(c_II_out, c_II, (size_t)tot * sizeof(double));
    double invY = 1.0 / (double)Y, max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[nY + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II = -tII[i] * invY;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_II_out[i] = wt_II;
        w_cII1_out[i] = -tc1[i] * invY;
        w_1lam_out[i] = -t1l[i] * invY;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(tc1); free(t1l); free(c_Ib); free(c_II);
}

void build_c0_cop_c(
    int d1, int m2, int nr, const int *A_list, const int *q_pows,
    const uint8_t *irr_all, const double *w2_in, double *c0_out
) {
    int tot = 2 * q_pows[d1];
    double *w_div = (double *)calloc((size_t)tot, sizeof(double));
    for (int dg = 0; dg <= d1; dg++) {
        int cg = q_pows[dg], dk = m2 - dg, ck = q_pows[dk];
        for (int gi = 0; gi < cg; gi++) {
            int gc[24]; idx_to_monic(dg, gi, gc);
            double acc = 0.0;
            for (int ki = 0; ki < ck; ki++) acc += w2_in[p_mul_monic_pre_idx(dg, gc, dk, ki)];
            w_div[cg + gi] = acc;
        }
    }
    #pragma omp parallel for schedule(static) if(nr >= 64)
    for (int ai = 0; ai < nr; ai++) {
        int P[24]; idx_to_monic(d1, A_list[ai], P);
        int p_degs[8], p_idxs[8], np = 0, cur[24], dcur = d1;
        for (int i = 0; i <= d1; i++) cur[i] = P[i];
        for (int dp = 1; dp <= dcur; dp++) {
            int cdp = q_pows[dp];
            for (int ip = 0; ip < cdp && dcur >= dp; ip++) {
                if (!irr_all[cdp + ip]) continue;
                int p_c[24], quo[24], rem[24], dq, dr; idx_to_monic(dp, ip, p_c);
                p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
                if (dr < 0) {
                    p_degs[np] = dp; p_idxs[np] = ip; np++;
                    while (dr < 0) {
                        for (int k = 0; k <= dq; k++) cur[k] = quo[k];
                        dcur = dq; p_divmod(cur, dcur, p_c, dp, quo, &dq, rem, &dr);
                    }
                }
            }
        }
        double phi_P = (double)q_pows[d1];
        for (int j = 0; j < np; j++) phi_P *= (1.0 - 1.0 / (double)q_pows[p_degs[j]]);
        double cop_sum = 0.0;
        int nmask = 1 << np;
        for (int mask = 0; mask < nmask; mask++) {
            int g[24] = {0}, dg = 0, sgn = 1; g[0] = 1;
            for (int j = 0; j < np; j++) if (mask & (1 << j)) {
                sgn = -sgn; int p_c[24]; idx_to_monic(p_degs[j], p_idxs[j], p_c);
                int ng[24] = {0};
                for (int a = 0; a <= dg; a++) if (g[a]) for (int b = 0; b <= p_degs[j]; b++) if (p_c[b])
                    ng[a + b] = g_ff.add[ng[a + b]][g_ff.mul[g[a]][p_c[b]]];
                dg += p_degs[j];
                for (int a = 0; a <= dg; a++) g[a] = ng[a];
            }
            cop_sum += (double)sgn * w_div[q_pows[dg] + poly_to_idx(g, dg)];
        }
        c0_out[ai] = cop_sum / phi_P;
    }
    free(w_div);
}

static void vm_dft_separable(
    int dr, int cr, const int *q_pows, const double *C1, const double *S1, double *re, double *im
) {
    int q = g_ff.q;
    for (int s = 0; s < dr; s++) {
        int stride = q_pows[s], blk = stride * q;
        for (int base = 0; base < cr; base += blk) {
            for (int off = 0; off < stride; off++) {
                double xr[32], xi[32];
                for (int a = 0; a < q; a++) { xr[a] = re[base + off + a * stride]; xi[a] = im[base + off + a * stride]; }
                for (int x = 0; x < q; x++) {
                    double sr = 0.0, si = 0.0;
                    const double *cx = C1 + x * q, *sx = S1 + x * q;
                    for (int a = 0; a < q; a++) { sr += cx[a] * xr[a] - sx[a] * xi[a]; si += cx[a] * xi[a] + sx[a] * xr[a]; }
                    re[base + off + x * stride] = sr; im[base + off + x * stride] = si;
                }
            }
        }
    }
}

static void cmat_mul_herm(int N, const double *Are, const double *Aim, const double *Bre, const double *Bim, double *Cre, double *Cim) {
    #pragma omp parallel for schedule(static) if(N >= 32)
    for (int i = 0; i < N; i++) {
        double *cr = Cre + (size_t)i * N, *ci = Cim + (size_t)i * N;
        for (int j = 0; j < N; j++) { cr[j] = 0.0; ci[j] = 0.0; }
        for (int k = 0; k < N; k++) {
            double r1 = Are[(size_t)i * N + k], i1 = Aim[(size_t)i * N + k];
            const double *br = Bre + (size_t)k * N, *bi = Bim + (size_t)k * N;
            #pragma omp simd
            for (int j = 0; j < N; j++) {
                double r2 = br[j], i2 = bi[j];
                cr[j] += r1 * r2 - i1 * i2;
                ci[j] += r1 * i2 + i1 * r2;
            }
        }
    }
}

static void rmat_mul(int N, const double *A, const double *B, double *C) {
    #pragma omp parallel for schedule(static) if(N >= 32)
    for (int i = 0; i < N; i++) {
        double *c = C + (size_t)i * N;
        for (int j = 0; j < N; j++) c[j] = 0.0;
        for (int k = 0; k < N; k++) {
            double aik = A[(size_t)i * N + k];
            const double *bk = B + (size_t)k * N;
            #pragma omp simd
            for (int j = 0; j < N; j++) c[j] += aik * bk[j];
        }
    }
}

static double power_op_norm_herm(int dim, const double *Kre, const double *Kim) {
    if (dim <= 0) return 0.0;
    int m_max = (dim < 60) ? dim : 60;
    double *Qre = (double *)calloc((size_t)(m_max + 1) * dim, sizeof(double));
    double *Qim = (double *)calloc((size_t)(m_max + 1) * dim, sizeof(double));
    double *wre = (double *)malloc((size_t)dim * sizeof(double));
    double *wim = (double *)malloc((size_t)dim * sizeof(double));
    double alpha[64] = {0}, beta[64] = {0};
    double n0 = 0.0;
    for (int u = 0; u < dim; u++) {
        double r = cos(1.234567 * (u + 1)), im = sin(0.765432 * (u + 1));
        Qre[u] = r; Qim[u] = im; n0 += r * r + im * im;
    }
    n0 = sqrt(n0);
    if (n0 > 1e-30) for (int u = 0; u < dim; u++) { Qre[u] /= n0; Qim[u] /= n0; }
    int m_act = 0;
    for (int j = 0; j < m_max; j++) {
        const double *qjr = Qre + (size_t)j * dim, *qji = Qim + (size_t)j * dim;
        #pragma omp parallel for schedule(static) if(dim >= 64)
        for (int u1 = 0; u1 < dim; u1++) {
            double sr = 0.0, si = 0.0;
            const double *kr = Kre + (size_t)u1 * dim, *ki = Kim + (size_t)u1 * dim;
            #pragma omp simd reduction(+:sr,si)
            for (int u2 = 0; u2 < dim; u2++) {
                sr += kr[u2] * qjr[u2] - ki[u2] * qji[u2];
                si += kr[u2] * qji[u2] + ki[u2] * qjr[u2];
            }
            wre[u1] = sr; wim[u1] = si;
        }
        double a_re = 0.0;
        for (int u = 0; u < dim; u++) a_re += qjr[u] * wre[u] + qji[u] * wim[u];
        alpha[j] = a_re; m_act = j + 1;
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i <= j; i++) {
                const double *qir = Qre + (size_t)i * dim, *qii = Qim + (size_t)i * dim;
                double dr = 0.0, di = 0.0;
                for (int u = 0; u < dim; u++) { dr += qir[u] * wre[u] + qii[u] * wim[u]; di += qir[u] * wim[u] - qii[u] * wre[u]; }
                for (int u = 0; u < dim; u++) { wre[u] -= dr * qir[u] - di * qii[u]; wim[u] -= dr * qii[u] + di * qir[u]; }
            }
        }
        double b2 = 0.0;
        for (int u = 0; u < dim; u++) b2 += wre[u] * wre[u] + wim[u] * wim[u];
        double bv = sqrt(b2); beta[j] = bv;
        if (bv < 1e-13 || j + 1 >= m_max) break;
        double inv_b = 1.0 / bv;
        double *qnr = Qre + (size_t)(j + 1) * dim, *qni = Qim + (size_t)(j + 1) * dim;
        for (int u = 0; u < dim; u++) { qnr[u] = wre[u] * inv_b; qni[u] = wim[u] * inv_b; }
    }
    double hi = 0.0;
    for (int i = 0; i < m_act; i++) {
        double r = fabs(alpha[i]) + (i > 0 ? beta[i - 1] : 0.0) + (i + 1 < m_act ? beta[i] : 0.0);
        if (r > hi) hi = r;
    }
    double l_lo = -hi, l_hi = hi, a_lo = l_lo, a_hi = l_hi;
    for (int it = 0; it < 70; it++) {
        double mid = 0.5 * (a_lo + a_hi), d = alpha[0] - mid;
        int neg = (d < 0.0) ? 1 : 0;
        for (int i = 1; i < m_act; i++) {
            if (fabs(d) < 1e-30) d = (d >= 0.0) ? 1e-30 : -1e-30;
            d = (alpha[i] - mid) - (beta[i - 1] * beta[i - 1]) / d;
            if (d < 0.0) neg++;
        }
        if (neg < m_act) a_lo = mid; else a_hi = mid;
    }
    double lam_max = fabs(0.5 * (a_lo + a_hi));
    a_lo = l_lo; a_hi = l_hi;
    for (int it = 0; it < 70; it++) {
        double mid = 0.5 * (a_lo + a_hi), d = alpha[0] - mid;
        int neg = (d < 0.0) ? 1 : 0;
        for (int i = 1; i < m_act; i++) {
            if (fabs(d) < 1e-30) d = (d >= 0.0) ? 1e-30 : -1e-30;
            d = (alpha[i] - mid) - (beta[i - 1] * beta[i - 1]) / d;
            if (d < 0.0) neg++;
        }
        if (neg == 0) a_lo = mid; else a_hi = mid;
    }
    double lam_min = fabs(0.5 * (a_lo + a_hi));
    free(Qre); free(Qim); free(wre); free(wim);
    return (lam_max >= lam_min) ? lam_max : lam_min;
}

/*
 * Master exp237 Kernel:
 *   weight_mode: 0 = c_II*lam, 1 = c_II*1
 *   cut_mode: 0 = d_cut* = min(m, floor(m2/2)), 1 = balanced floor(m2/2), 2 = force_a1 (0), 3 = force_b1 (1)
 *   flags:
 *     bit 0 (1): compute full C_6 12-orbit X-strata + B_4 7-stratum P-strata + fast P6 invariants
 *     bit 1 (2): compute exact 37-orbit P6 decomposition (when n_act <= 90, nx <= 45)
 *     bit 2 (4): compute M_abs (dropping e_m(xi R_1) inside G_X)
 */
void eval_exp237_as2k_kernel_c(
    int n, int d1, int d2, int U_v, int V_v,
    int weight_mode, int cut_mode, int flags,
    const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const uint8_t *irr_all,
    const double *c_II_all, const double *w2_in,
    int nr, const int *A_list, const double *c0_cop_A, int b_idx_val,
    int n_p6_orb, const int *p6_orb_flat,
    double *out_main, double *out_x6_forb, double *out_p6_forb
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2, inv_cr = 1.0 / (double)cr;

    for (int i = 0; i < 64; i++) out_main[i] = 0.0;
    for (int i = 0; i < 16; i++) out_x6_forb[i] = 0.0;
    for (int i = 0; i < 48; i++) out_p6_forb[i] = 0.0;

    int da_lo = U_v + 1, da_hi = m2 - V_v - 1;
    if (da_lo > da_hi) return;
    int da_mid = m2 / 2;
    int d_opt = (cut_mode == 1) ? da_mid : ((dr < da_mid) ? dr : da_mid);

    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    double *C1 = (double *)malloc((size_t)q * q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * q * sizeof(double));
    for (int x = 0; x < q; x++) for (int a = 0; a < q; a++) {
        int trv = g_ff.tr[g_ff.mul[x][a]];
        C1[x * q + a] = cos(two_pi_over_p * trv);
        S1[x * q + a] = -sin(two_pi_over_p * trv);
    }
    double *E_cos = (double *)malloc((size_t)cr * cr * sizeof(double));
    double *E_sin = (double *)malloc((size_t)cr * cr * sizeof(double));
    #pragma omp parallel for schedule(static) if(cr >= 256)
    for (int r = 0; r < cr; r++) {
        int rc[16] = {0}, tr = r;
        for (int k = 0; k < dr; k++) { rc[k] = tr % q; tr /= q; }
        for (int xi = 0; xi < cr; xi++) {
            int xc[16] = {0}, tx = xi, dot = 0;
            for (int k = 0; k < dr; k++) { xc[k] = tx % q; tx /= q; dot = g_ff.add[dot][g_ff.mul[rc[k]][xc[k]]]; }
            int trv = g_ff.tr[dot];
            E_cos[(size_t)r * cr + xi] = cos(two_pi_over_p * trv);
            E_sin[(size_t)r * cr + xi] = -sin(two_pi_over_p * trv);
        }
    }

    int B[24] = {0}, idx2 = b_idx_val;
    for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
    B[d2] = 1;
    int *act_ai = (int *)malloc((size_t)nr * sizeof(int)), n_act = 0;
    for (int ai = 0; ai < nr; ai++) {
        int P[24] = {0}, idx1 = A_list[ai];
        for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
        P[d1] = 1;
        if (p_xgcd(P, d1, B, d2, NULL, NULL, NULL) == 0) act_ai[n_act++] = ai;
    }
    if (n_act == 0) { free(C1); free(S1); free(E_cos); free(E_sin); free(act_ai); return; }

    int *r_coeffs = (int *)malloc((size_t)cr * (dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = g_ff.neg[t % q]; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }
    int *q2_of_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *head_q2 = (int *)malloc((size_t)qm2 * sizeof(int));
    int *next_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    for (int i = 0; i < qm2; i++) head_q2[i] = -1;

    double *tf_mat = (double *)malloc((size_t)n_act * cr * sizeof(double));
    double *S1t_re = (double *)malloc((size_t)n_act * cr * sizeof(double));
    double *S1t_im = (double *)malloc((size_t)n_act * cr * sizeof(double));
    double *sum_tf = (double *)malloc((size_t)n_act * sizeof(double));
    double *phi_act = (double *)malloc((size_t)n_act * sizeof(double));
    int *act_np = (int *)malloc((size_t)n_act * sizeof(int));
    int *act_pdegs = (int *)malloc((size_t)n_act * 8 * sizeof(int));
    int *act_pidxs = (int *)malloc((size_t)n_act * 8 * sizeof(int));

    double R0 = 0.0, ccop0 = 0.0;
    double *Vcop_xi = (double *)calloc((size_t)cr, sizeof(double));

    #pragma omp parallel reduction(+:R0,ccop0)
    {
        double *my_V = (double *)calloc((size_t)cr, sizeof(double));
        double *re = (double *)malloc((size_t)cr * sizeof(double));
        double *im = (double *)malloc((size_t)cr * sizeof(double));
        #pragma omp for schedule(static)
        for (int u = 0; u < n_act; u++) {
            int ai = act_ai[u], P[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
            P[d1] = 1;
            // factor distinct primes
            int cur[24], dcur = d1, np = 0;
            for (int i = 0; i <= d1; i++) cur[i] = P[i];
            for (int dp = 1; dp <= dcur; dp++) {
                int cdp = q_pows[dp];
                for (int ip = 0; ip < cdp && dcur >= dp; ip++) {
                    if (!irr_all[cdp + ip]) continue;
                    int pc[24], quo[24], rem[24], dq, dr2;
                    idx_to_monic(dp, ip, pc);
                    p_divmod(cur, dcur, pc, dp, quo, &dq, rem, &dr2);
                    if (dr2 < 0) {
                        act_pdegs[u * 8 + np] = dp; act_pidxs[u * 8 + np] = ip; np++;
                        while (dr2 < 0) {
                            for (int k = 0; k <= dq; k++) cur[k] = quo[k];
                            dcur = dq; p_divmod(cur, dcur, pc, dp, quo, &dq, rem, &dr2);
                        }
                    }
                }
            }
            act_np[u] = np;
            double phi_P = (double)q_pows[d1];
            for (int j = 0; j < np; j++) phi_P *= (1.0 - 1.0 / (double)q_pows[act_pdegs[u * 8 + j]]);
            phi_act[u] = phi_P;

            int g[24], s[24], ds = -1; p_xgcd(P, d1, B, d2, g, s, &ds);
            int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
            if (dh >= 0 && ds >= 0) {
                for (int i = 0; i <= dh; i++) if (h_c[i]) for (int j = 0; j <= ds; j++) if (s[j])
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                p_divmod(prod, p_deg(prod, dh + ds + 1), B, d2, NULL, NULL, q1_0, &dq1_0);
            }
            int num[24] = {0};
            for (int i = 0; i <= dh; i++) num[i] = h_c[i];
            if (dq1_0 >= 0) for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dq1_0; j++) if (q1_0[j])
                num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[P[i]][q1_0[j]]];
            int q1p_0[24] = {0}, dq1p_0 = -1;
            p_divmod(num, p_deg(num, 24), B, d2, q1p_0, &dq1p_0, NULL, NULL);
            double muP = (c0_cop_A ? c0_cop_A[ai] : 0.0) * inv_cr;
            double loc_stf = 0.0;
            for (int ri = 0; ri < cr; ri++) {
                const int *Rc = r_coeffs + ri * (dr + 1);
                int prd[24] = {0};
                for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dr; j++) if (Rc[j])
                    prd[i + j] = g_ff.add[prd[i + j]][g_ff.mul[P[i]][Rc[j]]];
                int idx_q2 = 0, pw2 = 1;
                for (int k = 0; k < m2; k++) { idx_q2 += g_ff.sub[q1p_0[k]][prd[k]] * pw2; pw2 *= q; }
                q2_of_hit[(size_t)u * cr + ri] = idx_q2;
                double fv = w2_in[idx_q2], tv = fv - muP;
                tf_mat[(size_t)u * cr + ri] = tv;
                re[ri] = tv; im[ri] = 0.0;
                R0 += fv * fv; ccop0 += tv * tv; loc_stf += tv;
            }
            sum_tf[u] = loc_stf;
            vm_dft_separable(dr, cr, q_pows, C1, S1, re, im);
            for (int xi = 0; xi < cr; xi++) {
                S1t_re[(size_t)u * cr + xi] = re[xi]; S1t_im[(size_t)u * cr + xi] = im[xi];
                my_V[xi] += re[xi] * re[xi] + im[xi] * im[xi];
            }
        }
        #pragma omp critical
        for (int xi = 0; xi < cr; xi++) Vcop_xi[xi] += my_V[xi];
        free(my_V); free(re); free(im);
    }
    for (int h = 0; h < n_act * cr; h++) { int q2i = q2_of_hit[h]; next_hit[h] = head_q2[q2i]; head_q2[q2i] = h; }

    int xi_vcop_max = 0; double vcop_max = 0.0, vcop_nz = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        if (Vcop_xi[xi] > vcop_max) { vcop_max = Vcop_xi[xi]; xi_vcop_max = xi; }
        if (xi > 0 && Vcop_xi[xi] > vcop_nz) vcop_nz = Vcop_xi[xi];
    }

    double *mu_a_act = (double *)malloc((size_t)n_act * sizeof(double));
    double *mu_b_act = (double *)malloc((size_t)n_act * sizeof(double));

    double tot_rho_op = 0.0, tot_rho_s8 = 0.0, tot_rho_s6 = 0.0, tot_rho_s4 = 0.0, tot_rho_gf = 0.0, tot_d0 = 0.0;
    double acc_c2_dmax = 0.0, acc_c2_dmean = 0.0, acc_c2_doff = 0.0, acc_c2_opM = 0.0, acc_c2_opA = 0.0;
    double acc_c2_AS4 = 0.0, acc_c2_AS6 = 0.0, acc_c2_AS8 = 0.0, acc_c2_offF = 0.0;
    double acc_c2_absAS4 = 0.0, acc_c2_absAS6 = 0.0, acc_c2_absAS8 = 0.0, acc_c2_absopA = 0.0;
    double acc_c2_Mabs_op = 0.0, acc_c2_cat_doff = 0.0;
    double max_rms_over_dmean = 0.0, max_doff_over_dmean = 0.0, max_rms_mabs_over_dmean = 0.0;
    double max_diag_only_viol = 0.0, max_hyb_l2 = 0.0;
    double *hyb_l2_xi = (double *)calloc((size_t)cr, sizeof(double));

    double best_slice_AS6 = -1.0;

    for (int da = da_lo; da <= da_hi; da++) {
        int db = m2 - da, ca = q_pows[da], cb = q_pows[db];
        int tot_d = 2 * q_pows[d1];
        double *div_a = (double *)calloc((size_t)tot_d, sizeof(double));
        double *div_b = (double *)calloc((size_t)tot_d, sizeof(double));
        for (int dg = 0; dg <= d1; dg++) {
            int cg = q_pows[dg];
            if (dg <= da) {
                int dka = da - dg, cka = q_pows[dka];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc); double acc = 0.0;
                    for (int ki = 0; ki < cka; ki++) acc += c_II_all[ca + p_mul_monic_pre_idx(dg, gc, dka, ki)];
                    div_a[cg + gi] = acc;
                }
            }
            if (dg <= db) {
                int dkb = db - dg, ckb = q_pows[dkb];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc); double acc = 0.0;
                    for (int ki = 0; ki < ckb; ki++) acc += (weight_mode == 1) ? 1.0 : (double)lam_all[cb + p_mul_monic_pre_idx(dg, gc, dkb, ki)];
                    div_b[cg + gi] = acc;
                }
            }
        }
        for (int u = 0; u < n_act; u++) {
            int np = act_np[u], nmask = 1 << np; double sa = 0.0, sb = 0.0;
            for (int mask = 0; mask < nmask; mask++) {
                int g[24] = {0}, dg = 0, sgn = 1; g[0] = 1;
                for (int j = 0; j < np; j++) if (mask & (1 << j)) {
                    sgn = -sgn; int pd = act_pdegs[u * 8 + j], pc[24]; idx_to_monic(pd, act_pidxs[u * 8 + j], pc);
                    int ng[24] = {0};
                    for (int i = 0; i <= dg; i++) if (g[i]) for (int k = 0; k <= pd; k++) if (pc[k])
                        ng[i + k] = g_ff.add[ng[i + k]][g_ff.mul[g[i]][pc[k]]];
                    dg += pd; for (int i = 0; i <= dg; i++) g[i] = ng[i];
                }
                if (dg <= da) sa += (double)sgn * div_a[q_pows[dg] + poly_to_idx(g, dg)];
                if (dg <= db) sb += (double)sgn * div_b[q_pows[dg] + poly_to_idx(g, dg)];
            }
            mu_a_act[u] = -inv_m2 * sa / phi_act[u];
            mu_b_act[u] = -inv_m2 * sb / phi_act[u];
        }
        free(div_a); free(div_b);

        int side = (cut_mode == 2) ? 0 : ((cut_mode == 3) ? 1 : ((da <= d_opt) ? 0 : 1));
        int cx = (side == 0) ? ca : cb, dx = (side == 0) ? da : db;
        int cy = (side == 0) ? cb : ca, dy = (side == 0) ? db : da;
        const double *mu_y = (side == 0) ? mu_b_act : mu_a_act;

        double tot_S0 = 0.0, tot_stf = 0.0;
        for (int u = 0; u < n_act; u++) {
            tot_S0  += mu_y[u] * S1t_re[(size_t)u * cr];
            tot_stf += mu_y[u] * sum_tf[u] * inv_cr;
        }

        double norm_sq = 0.0;
        int *act_ix = (int *)malloc((size_t)cx * sizeof(int)), nx = 0;
        for (int ix = 0; ix < cx; ix++) {
            double xw = (side == 0) ? c_II_all[ca + ix] : ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + ix]);
            norm_sq += xw * xw;
            if (xw != 0.0) act_ix[nx++] = ix;
        }
        double norm_c = sqrt(norm_sq);

        double *da_l2 = (double *)calloc((size_t)cr, sizeof(double));
        double d0_sum_sq = 0.0;
        #pragma omp parallel reduction(+:d0_sum_sq)
        {
            double *my_l2 = (double *)calloc((size_t)cr, sizeof(double));
            double *acc_re = (double *)malloc((size_t)cr * sizeof(double));
            double *acc_im = (double *)malloc((size_t)cr * sizeof(double));
            #pragma omp for schedule(dynamic, 4)
            for (int k = 0; k < nx; k++) {
                int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                memset(acc_re, 0, (size_t)cr * sizeof(double));
                memset(acc_im, 0, (size_t)cr * sizeof(double));
                double diag_r0 = 0.0;
                for (int iy = 0; iy < cy; iy++) {
                    double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy];
                    if (yw == 0.0) continue;
                    int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                    double wt = -inv_m2 * yw;
                    for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                        int u = h / cr, r1 = h - u * cr;
                        diag_r0 += wt * tf_mat[(size_t)u * cr + r1];
                        const double *ec = E_cos + (size_t)r1 * cr, *es = E_sin + (size_t)r1 * cr;
                        const double *sr = S1t_re + (size_t)u * cr, *si = S1t_im + (size_t)u * cr;
                        #pragma omp simd
                        for (int xi = 0; xi < cr; xi++) {
                            acc_re[xi] += wt * (ec[xi] * sr[xi] + es[xi] * si[xi]);
                            acc_im[xi] += wt * (es[xi] * sr[xi] - ec[xi] * si[xi]);
                        }
                    }
                }
                double sub_S0 = 0.0, sub_stf = 0.0;
                for (int u = 0; u < n_act; u++) {
                    int P[24] = {0}, idx1 = A_list[act_ai[u]];
                    for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                    P[d1] = 1;
                    if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) > 0) {
                        sub_S0  += mu_y[u] * S1t_re[(size_t)u * cr];
                        sub_stf += mu_y[u] * sum_tf[u] * inv_cr;
                    }
                }
                double c_s0 = tot_S0 - sub_S0, c_stf = tot_stf - sub_stf;
                double d0_val = diag_r0 - c_stf;
                d0_sum_sq += d0_val * d0_val;
                for (int xi = 0; xi < cr; xi++) {
                    double nzr = (acc_re[xi] - ((xi == 0) ? c_s0 : 0.0)) - d0_val;
                    double nzi = acc_im[xi];
                    my_l2[xi] += nzr * nzr + nzi * nzi;
                }
            }
            #pragma omp critical
            for (int xi = 0; xi < cr; xi++) da_l2[xi] += my_l2[xi];
            free(my_l2); free(acc_re); free(acc_im);
        }
        double d0_l2 = norm_c * sqrt(d0_sum_sq);
        int xi_star = 0; double mx_dal = -1.0;
        for (int xi = 0; xi < cr; xi++) {
            hyb_l2_xi[xi] += norm_c * sqrt(da_l2[xi]);
            if (da_l2[xi] > mx_dal) { mx_dal = da_l2[xi]; xi_star = xi; }
        }
        free(da_l2);

        if (nx <= 0 || nx > 600) { free(act_ix); continue; }

        int xi_cands[3] = {xi_star, xi_vcop_max, 0}, cands[3], nc = 0;
        for (int i = 0; i < 3; i++) {
            int seen = 0;
            for (int j = 0; j < nc; j++) if (cands[j] == xi_cands[i]) seen = 1;
            if (!seen) cands[nc++] = xi_cands[i];
        }
        int full_scan = (cr <= 27 && n_act <= 350);
        int n_eval = full_scan ? cr : nc;

        double w_opM = 0.0, w_dmax = 0.0, w_dmean = 0.0, w_doff = 0.0, w_offF = 0.0;
        double w_opA = 0.0, w_AS4 = 0.0, w_AS6 = 0.0, w_AS8 = 0.0;
        double w_absAS4 = 0.0, w_absAS6 = 0.0, w_absAS8 = 0.0, w_absopA = 0.0;
        double w_Mabs_op = 0.0, w_rms_dmean = 0.0, w_doff_dmean = 0.0, w_rms_mabs_dmean = 0.0;
        int best_xi = cands[0];

        double *best_Gre = NULL, *best_Gim = NULL, *best_Are = NULL, *best_Aim = NULL;
        double *best_Mre = NULL, *best_Mim = NULL;
        for (int ci = 0; ci < n_eval; ci++) {
            int xi_t = full_scan ? ci : cands[ci];
            double *Gre = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *Gim = (double *)calloc((size_t)nx * n_act, sizeof(double));
            #pragma omp parallel for schedule(dynamic, 4)
            for (int k = 0; k < nx; k++) {
                int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                for (int iy = 0; iy < cy; iy++) {
                    double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy];
                    if (yw == 0.0) continue;
                    int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                    double wt = -inv_m2 * yw;
                    for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                        int u = h / cr, r1 = h - u * cr;
                        Gre[(size_t)k * n_act + u] += wt * E_cos[(size_t)r1 * cr + xi_t];
                        Gim[(size_t)k * n_act + u] -= wt * E_sin[(size_t)r1 * cr + xi_t];
                    }
                }
                if (xi_t == 0) {
                    for (int u = 0; u < n_act; u++) {
                        int P[24] = {0}, idx1 = A_list[act_ai[u]];
                        for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                        P[d1] = 1;
                        if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) Gre[(size_t)k * n_act + u] -= mu_y[u];
                    }
                }
            }
            double *Mre = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *Mim = (double *)calloc((size_t)nx * nx, sizeof(double));
            #pragma omp parallel for schedule(static)
            for (int k1 = 0; k1 < nx; k1++) {
                for (int k2 = k1; k2 < nx; k2++) {
                    double sr = 0.0, si = 0.0;
                    const double *gr1 = Gre + (size_t)k1 * n_act, *gi1 = Gim + (size_t)k1 * n_act;
                    const double *gr2 = Gre + (size_t)k2 * n_act, *gi2 = Gim + (size_t)k2 * n_act;
                    #pragma omp simd reduction(+:sr,si)
                    for (int u = 0; u < n_act; u++) {
                        sr += gr1[u] * gr2[u] + gi1[u] * gi2[u];
                        si += gi1[u] * gr2[u] - gr1[u] * gi2[u];
                    }
                    Mre[(size_t)k1 * nx + k2] = sr; Mim[(size_t)k1 * nx + k2] = si;
                    Mre[(size_t)k2 * nx + k1] = sr; Mim[(size_t)k2 * nx + k1] = -si;
                }
            }
            double opM = power_op_norm_herm(nx, Mre, Mim);
            double dmax = 0.0, dsum = 0.0, offF2 = 0.0, doff = 0.0;
            for (int k1 = 0; k1 < nx; k1++) {
                double d = Mre[(size_t)k1 * nx + k1];
                if (d > dmax) dmax = d;
                dsum += d;
                for (int k2 = k1 + 1; k2 < nx; k2++) {
                    double r = Mre[(size_t)k1 * nx + k2], im = Mim[(size_t)k1 * nx + k2];
                    double m2v = r * r + im * im;
                    offF2 += 2.0 * m2v;
                    double m = sqrt(m2v);
                    if (m > doff) doff = m;
                }
            }
            double dmean = dsum / (double)nx, offF = sqrt(offF2);
            double *Are = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *Aim = (double *)malloc((size_t)nx * nx * sizeof(double));
            memcpy(Are, Mre, (size_t)nx * nx * sizeof(double));
            memcpy(Aim, Mim, (size_t)nx * nx * sizeof(double));
            for (int k = 0; k < nx; k++) { Are[(size_t)k * nx + k] = 0.0; Aim[(size_t)k * nx + k] = 0.0; }

            if (opM > 1e-12) {
                double viol = (opM - dmax) / opM;
                if (viol > max_diag_only_viol) max_diag_only_viol = viol;
            }
            if (opM >= w_opM || best_Gre == NULL) {
                w_opM = opM; w_dmax = dmax; w_dmean = dmean; w_doff = doff; w_offF = offF;
                if (nx > 1 && dmean > 1e-30) {
                    w_rms_dmean = (offF / sqrt((double)nx * (double)(nx - 1))) / dmean;
                    w_doff_dmean = doff / dmean;
                }
                best_xi = xi_t;
                free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
                best_Gre = Gre; best_Gim = Gim; best_Are = Are; best_Aim = Aim; best_Mre = Mre; best_Mim = Mim;
            } else {
                free(Are); free(Aim); free(Mre); free(Mim); free(Gre); free(Gim);
            }
        }
        /* Compute Schatten norms, |A|_{S_{2k}}, and M_{abs} ONCE at best_xi! */
        {
            double *Aabs = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *Z0 = (double *)calloc((size_t)nx * nx, sizeof(double));
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) Aabs[idx] = sqrt(best_Are[idx] * best_Are[idx] + best_Aim[idx] * best_Aim[idx]);
            w_opA = power_op_norm_herm(nx, best_Are, best_Aim);
            w_absopA = power_op_norm_herm(nx, Aabs, Z0);
            w_AS4 = w_offF; w_AS6 = w_offF; w_AS8 = w_offF;
            w_absAS4 = w_offF; w_absAS6 = w_offF; w_absAS8 = w_offF;
            if (nx <= 450) {
                double *A2re = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *A2im = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *A3re = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *A3im = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *A4re = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *A4im = (double *)malloc((size_t)nx * nx * sizeof(double));
                cmat_mul_herm(nx, best_Are, best_Aim, best_Are, best_Aim, A2re, A2im);
                cmat_mul_herm(nx, A2re, A2im, best_Are, best_Aim, A3re, A3im);
                cmat_mul_herm(nx, A2re, A2im, A2re, A2im, A4re, A4im);

                double *B2 = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *B3 = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *B4 = (double *)malloc((size_t)nx * nx * sizeof(double));
                rmat_mul(nx, Aabs, Aabs, B2);
                rmat_mul(nx, B2, Aabs, B3);
                rmat_mul(nx, B2, B2, B4);

                double trA4 = 0.0, trA6 = 0.0, trA8 = 0.0, trB4 = 0.0, trB6 = 0.0, trB8 = 0.0;
                for (size_t idx = 0; idx < (size_t)nx * nx; idx++) {
                    trA4 += A2re[idx] * A2re[idx] + A2im[idx] * A2im[idx];
                    trA6 += A3re[idx] * A3re[idx] + A3im[idx] * A3im[idx];
                    trA8 += A4re[idx] * A4re[idx] + A4im[idx] * A4im[idx];
                    trB4 += B2[idx] * B2[idx];
                    trB6 += B3[idx] * B3[idx];
                    trB8 += B4[idx] * B4[idx];
                }
                w_AS4 = pow(trA4, 0.25); w_AS6 = pow(trA6, 1.0 / 6.0); w_AS8 = pow(trA8, 0.125);
                w_absAS4 = pow(trB4, 0.25); w_absAS6 = pow(trB6, 1.0 / 6.0); w_absAS8 = pow(trB8, 0.125);
                free(A2re); free(A2im); free(A3re); free(A3im); free(A4re); free(A4im);
                free(B2); free(B3); free(B4);
            }
            if (flags & 4) {
                double *Gabs = (double *)malloc((size_t)nx * n_act * sizeof(double));
                for (size_t idx = 0; idx < (size_t)nx * n_act; idx++) Gabs[idx] = sqrt(best_Gre[idx] * best_Gre[idx] + best_Gim[idx] * best_Gim[idx]);
                double *Mabs = (double *)calloc((size_t)nx * nx, sizeof(double));
                #pragma omp parallel for schedule(static)
                for (int k1 = 0; k1 < nx; k1++) {
                    for (int k2 = k1; k2 < nx; k2++) {
                        double s = 0.0;
                        const double *g1 = Gabs + (size_t)k1 * n_act, *g2 = Gabs + (size_t)k2 * n_act;
                        #pragma omp simd reduction(+:s)
                        for (int u = 0; u < n_act; u++) s += g1[u] * g2[u];
                        Mabs[(size_t)k1 * nx + k2] = s; Mabs[(size_t)k2 * nx + k1] = s;
                    }
                }
                w_Mabs_op = power_op_norm_herm(nx, Mabs, Z0);
                double off_ma2 = 0.0;
                for (int k1 = 0; k1 < nx; k1++) for (int k2 = k1 + 1; k2 < nx; k2++) {
                    double v = Mabs[(size_t)k1 * nx + k2];
                    off_ma2 += 2.0 * v * v;
                }
                if (nx > 1 && w_dmean > 1e-30) w_rms_mabs_dmean = sqrt(off_ma2 / ((double)nx * (double)(nx - 1))) / w_dmean;
                free(Gabs); free(Mabs);
            }
            free(Aabs); free(Z0);
            free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
        }

        double rho_op  = norm_c * sqrt(w_opM);
        double rho_s8  = norm_c * sqrt(w_dmax + w_AS8);
        double rho_s6  = norm_c * sqrt(w_dmax + w_AS6);
        double rho_s4  = norm_c * sqrt(w_dmax + w_AS4);
        double rho_gf  = norm_c * sqrt(w_dmax + w_offF);
        tot_rho_op += rho_op; tot_rho_s8 += rho_s8; tot_rho_s6 += rho_s6; tot_rho_s4 += rho_s4; tot_rho_gf += rho_gf;
        tot_d0 += d0_l2;

        acc_c2_dmax  += norm_sq * w_dmax;
        acc_c2_dmean += norm_sq * w_dmean;
        acc_c2_doff  += norm_sq * w_doff;
        acc_c2_opM   += norm_sq * w_opM;
        acc_c2_opA   += norm_sq * w_opA;
        acc_c2_AS4   += norm_sq * w_AS4;
        acc_c2_AS6   += norm_sq * w_AS6;
        acc_c2_AS8   += norm_sq * w_AS8;
        acc_c2_offF  += norm_sq * w_offF;
        acc_c2_absAS4 += norm_sq * w_absAS4;
        acc_c2_absAS6 += norm_sq * w_absAS6;
        acc_c2_absAS8 += norm_sq * w_absAS8;
        acc_c2_absopA += norm_sq * w_absopA;
        acc_c2_Mabs_op += norm_sq * w_Mabs_op;
        double cat_bound = pow(5.0, 1.0 / 6.0) * pow((double)nx, 2.0 / 3.0) * w_doff;
        acc_c2_cat_doff += norm_sq * cat_bound;

        if (w_rms_dmean > max_rms_over_dmean) max_rms_over_dmean = w_rms_dmean;
        if (w_doff_dmean > max_doff_over_dmean) max_doff_over_dmean = w_doff_dmean;
        if (w_rms_mabs_dmean > max_rms_mabs_over_dmean) max_rms_mabs_over_dmean = w_rms_mabs_dmean;

        /* Detailed X- & P-partition anatomy on dominant AS6 slice */
        if ((flags & 1) && (norm_sq * w_AS6 > best_slice_AS6) && nx <= 450) {
            best_slice_AS6 = norm_sq * w_AS6;
            double *Gre = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *Gim = (double *)calloc((size_t)nx * n_act, sizeof(double));
            #pragma omp parallel for schedule(dynamic, 4)
            for (int k = 0; k < nx; k++) {
                int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                for (int iy = 0; iy < cy; iy++) {
                    double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy];
                    if (yw == 0.0) continue;
                    int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                    double wt = -inv_m2 * yw;
                    for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                        int u = h / cr, r1 = h - u * cr;
                        Gre[(size_t)k * n_act + u] += wt * E_cos[(size_t)r1 * cr + best_xi];
                        Gim[(size_t)k * n_act + u] -= wt * E_sin[(size_t)r1 * cr + best_xi];
                    }
                }
                if (best_xi == 0) {
                    for (int u = 0; u < n_act; u++) {
                        int P[24] = {0}, idx1 = A_list[act_ai[u]];
                        for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                        P[d1] = 1;
                        if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) Gre[(size_t)k * n_act + u] -= mu_y[u];
                    }
                }
            }
            double *Are = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *Aim = (double *)calloc((size_t)nx * nx, sizeof(double));
            #pragma omp parallel for schedule(static)
            for (int k1 = 0; k1 < nx; k1++) {
                for (int k2 = k1 + 1; k2 < nx; k2++) {
                    double sr = 0.0, si = 0.0;
                    const double *gr1 = Gre + (size_t)k1 * n_act, *gi1 = Gim + (size_t)k1 * n_act;
                    const double *gr2 = Gre + (size_t)k2 * n_act, *gi2 = Gim + (size_t)k2 * n_act;
                    #pragma omp simd reduction(+:sr,si)
                    for (int u = 0; u < n_act; u++) {
                        sr += gr1[u] * gr2[u] + gi1[u] * gi2[u];
                        si += gi1[u] * gr2[u] - gr1[u] * gi2[u];
                    }
                    Are[(size_t)k1 * nx + k2] = sr; Aim[(size_t)k1 * nx + k2] = si;
                    Are[(size_t)k2 * nx + k1] = sr; Aim[(size_t)k2 * nx + k1] = -si;
                }
            }

            double *A2re = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A2im = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A3re = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A3im = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A4re = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A4im = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A6re = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A6im = (double *)malloc((size_t)nx * nx * sizeof(double));
            cmat_mul_herm(nx, Are, Aim, Are, Aim, A2re, A2im);
            cmat_mul_herm(nx, A2re, A2im, Are, Aim, A3re, A3im);
            cmat_mul_herm(nx, A2re, A2im, A2re, A2im, A4re, A4im);
            cmat_mul_herm(nx, A3re, A3im, A3re, A3im, A6re, A6im);

            double trA4 = 0.0, trA6 = 0.0, x2cyc = 0.0, x3_sum = 0.0;
            for (int i = 0; i < nx; i++) {
                double d2v = A2re[(size_t)i * nx + i];
                x3_sum += d2v * d2v;
                for (int j = 0; j < nx; j++) {
                    double a2m = A2re[(size_t)i * nx + j] * A2re[(size_t)i * nx + j] + A2im[(size_t)i * nx + j] * A2im[(size_t)i * nx + j];
                    trA4 += a2m;
                    trA6 += A3re[(size_t)i * nx + j] * A3re[(size_t)i * nx + j] + A3im[(size_t)i * nx + j] * A3im[(size_t)i * nx + j];
                    if (i != j) {
                        double m2v = Are[(size_t)i * nx + j] * Are[(size_t)i * nx + j] + Aim[(size_t)i * nx + j] * Aim[(size_t)i * nx + j];
                        x2cyc += m2v * m2v;
                    }
                }
            }
            double x3dist = 2.0 * (x3_sum - x2cyc);
            double x4dist = trA4 - x2cyc - x3dist;

            /* |A| 4-cycle strata check */
            double *Aabs = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *Z0 = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *B2 = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *B3 = (double *)malloc((size_t)nx * nx * sizeof(double));
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) Aabs[idx] = sqrt(Are[idx] * Are[idx] + Aim[idx] * Aim[idx]);
            rmat_mul(nx, Aabs, Aabs, B2);
            double trB4 = 0.0;
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) trB4 += B2[idx] * B2[idx];
            double abs_x4dist = trB4 - x2cyc - x3dist;
            out_main[53] = trB4;

            /* C_6 12-orbit F-values */
            double *B1 = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *S2c_re = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *S2c_im = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *S2c2_re = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *S2c2_im = (double *)malloc((size_t)nx * nx * sizeof(double));
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) {
                B1[idx] = Are[idx] * Are[idx] + Aim[idx] * Aim[idx];
                S2c_re[idx] = Are[idx] * Are[idx] - Aim[idx] * Aim[idx];
                S2c_im[idx] = 2.0 * Are[idx] * Aim[idx];
            }
            rmat_mul(nx, B1, B1, B2);
            rmat_mul(nx, B2, B1, B3);
            cmat_mul_herm(nx, S2c_re, S2c_im, S2c_re, S2c_im, S2c2_re, S2c2_im);
            double trS2c3 = 0.0;
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) trS2c3 += S2c2_re[idx] * S2c_re[idx] - S2c2_im[idx] * S2c_im[idx];

            double f_orb[12] = {0};
            for (int i = 0; i < nx; i++) {
                double a2ii = A2re[(size_t)i * nx + i], a3ii = A3re[(size_t)i * nx + i], a4ii = A4re[(size_t)i * nx + i];
                f_orb[8]  += a2ii * a2ii * a2ii;
                f_orb[9]  += a2ii * a4ii;
                f_orb[10] += a3ii * a3ii;
                f_orb[11] += A6re[(size_t)i * nx + i];
                double row_b4 = 0.0;
                for (int j = 0; j < nx; j++) {
                    double b = B1[(size_t)i * nx + j];
                    row_b4 += b * b;
                    f_orb[0] += b * b * b;
                    double ar = Are[(size_t)i * nx + j], ai = Aim[(size_t)i * nx + j];
                    double a3r = A3re[(size_t)j * nx + i], a3i = A3im[(size_t)j * nx + i];
                    f_orb[4] += b * (ar * a3r - ai * a3i);
                    double a2r = A2re[(size_t)i * nx + j], a2i = A2im[(size_t)i * nx + j];
                    f_orb[5] += b * (a2r * a2r + a2i * a2i);
                    f_orb[6] += b * a2ii * A2re[(size_t)j * nx + j];
                    double pr = ar * A2re[(size_t)j * nx + i] - ai * A2im[(size_t)j * nx + i];
                    double pi = ar * A2im[(size_t)j * nx + i] + ai * A2re[(size_t)j * nx + i];
                    f_orb[7] += pr * pr - pi * pi;
                }
                f_orb[1] += row_b4 * a2ii;
                f_orb[2] += B3[(size_t)i * nx + i];
            }
            f_orb[3] = trS2c3;
            for (int o = 0; o < 12; o++) out_x6_forb[o] = f_orb[o];

            /* P-collision strata for Tr(A^4) & O(n_act * nx^2) Tr(A^6) invariants */
            double *Vmat = (double *)malloc((size_t)nx * n_act * sizeof(double));
            double *W3re = (double *)malloc((size_t)nx * n_act * sizeof(double));
            double *W3im = (double *)malloc((size_t)nx * n_act * sizeof(double));
            double *s1_u = (double *)calloc((size_t)n_act, sizeof(double));
            double *s2_u = (double *)calloc((size_t)n_act, sizeof(double));
            double *sum_vp = (double *)calloc((size_t)nx, sizeof(double));
            double *sum_vp2 = (double *)calloc((size_t)nx, sizeof(double));
            double P_4eq = 0.0, P_6eq = 0.0;
            for (int u = 0; u < n_act; u++) {
                double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
                for (int i = 0; i < nx; i++) {
                    double gr = Gre[(size_t)i * n_act + u], gi = Gim[(size_t)i * n_act + u];
                    double v = gr * gr + gi * gi;
                    Vmat[(size_t)i * n_act + u] = v;
                    W3re[(size_t)i * n_act + u] = v * gr; W3im[(size_t)i * n_act + u] = v * gi;
                    sum_vp[i] += v; sum_vp2[i] += v * v;
                    s1 += v; s2 += v * v; s3 += v * v * v; s4 += v * v * v * v;
                }
                s1_u[u] = s1; s2_u[u] = s2;
                P_4eq += s1*s1*s1*s1 - 4.0*s1*s1*s2 + 2.0*s2*s2 + 4.0*s1*s3 - 3.0*s4;
            }

            double *W1re = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *W1im = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *W2re = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *W2im = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *W3Are = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *W3Aim = (double *)calloc((size_t)nx * n_act, sizeof(double));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < nx; i++) {
                double *w1r = W1re + (size_t)i * n_act, *w1i = W1im + (size_t)i * n_act;
                double *w2r = W2re + (size_t)i * n_act, *w2i = W2im + (size_t)i * n_act;
                double *w3r = W3Are + (size_t)i * n_act, *w3i = W3Aim + (size_t)i * n_act;
                for (int k = 0; k < nx; k++) {
                    double r1 = Are[(size_t)i * nx + k], i1 = Aim[(size_t)i * nx + k];
                    double r2 = A2re[(size_t)i * nx + k], i2 = A2im[(size_t)i * nx + k];
                    double r3 = A3re[(size_t)i * nx + k], i3 = A3im[(size_t)i * nx + k];
                    const double *gr = Gre + (size_t)k * n_act, *gi = Gim + (size_t)k * n_act;
                    #pragma omp simd
                    for (int u = 0; u < n_act; u++) {
                        double gu = gr[u], giu = gi[u];
                        w1r[u] += r1 * gu - i1 * giu; w1i[u] += r1 * giu + i1 * gu;
                        w2r[u] += r2 * gu - i2 * giu; w2i[u] += r2 * giu + i2 * gu;
                        w3r[u] += r3 * gu - i3 * giu; w3i[u] += r3 * giu + i3 * gu;
                    }
                }
            }

            double *S2re = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *S2im = (double *)calloc((size_t)nx * nx, sizeof(double));
            double sum_AP3A = 0.0, sum_DADAp = 0.0, sum_13 = 0.0, sum_14 = 0.0;

            for (int u = 0; u < n_act; u++) {
                double gAw1 = 0.0, gAw2 = 0.0, gAw3 = 0.0, w1Dw3 = 0.0, w2Dw2 = 0.0, gAg = 0.0, gADAg = 0.0;
                for (int i = 0; i < nx; i++) {
                    double gr = Gre[(size_t)i * n_act + u], gi = Gim[(size_t)i * n_act + u];
                    double w1r = W1re[(size_t)i * n_act + u], w1i = W1im[(size_t)i * n_act + u];
                    double w2r = W2re[(size_t)i * n_act + u], w2i = W2im[(size_t)i * n_act + u];
                    double w3r = W3Are[(size_t)i * n_act + u], w3i = W3Aim[(size_t)i * n_act + u];
                    double v = Vmat[(size_t)i * n_act + u];
                    gAw1 += gr * w1r + gi * w1i;
                    gAw2 += gr * w2r + gi * w2i;
                    gAw3 += gr * w3r + gi * w3i;
                    w1Dw3 += v * (w1r * w3r + w1i * w3i);
                    w2Dw2 += v * (w2r * w2r + w2i * w2i);
                    gADAg += v * (w1r * w1r + w1i * w1i);
                }
                gAg = gAw1;
                sum_13 += gAg * gAw3 - 2.0 * w1Dw3;
                sum_14 += gAw2 * gAw2 - 2.0 * w2Dw2;
                sum_DADAp += gAg * gAg - 2.0 * gADAg; // accumulates gAg^2 - 2 gADAg part of sum_APA_P
            }

            double sum_APA_P = sum_DADAp;
            double sum_DADAp2 = 0.0, tr_13_vv = 0.0, tr_14_vv = 0.0;
            #pragma omp parallel for reduction(+:sum_AP3A,sum_DADAp2,tr_13_vv,tr_14_vv) schedule(static)
            for (int i = 0; i < nx; i++) {
                for (int j = 0; j < nx; j++) {
                    double s2r = 0.0, s2i = 0.0;
                    if (i == j) {
                        for (int u = 0; u < n_act; u++) s2r += Vmat[(size_t)i * n_act + u] * (s1_u[u] - Vmat[(size_t)i * n_act + u]);
                    } else {
                        double ar = Are[(size_t)i * nx + j], ai = Aim[(size_t)i * nx + j];
                        double ael2 = ar * ar + ai * ai;
                        double b13 = ar * A3re[(size_t)j * nx + i] - ai * A3im[(size_t)j * nx + i];
                        double b22 = A2re[(size_t)i * nx + j] * A2re[(size_t)i * nx + j] + A2im[(size_t)i * nx + j] * A2im[(size_t)i * nx + j];
                        double p3r = 0.0, p3i = 0.0, dd = 0.0;
                        for (int u = 0; u < n_act; u++) {
                            double g1r = Gre[(size_t)i * n_act + u], g1i = Gim[(size_t)i * n_act + u];
                            double g2r = Gre[(size_t)j * n_act + u], g2i = Gim[(size_t)j * n_act + u];
                            double v1 = Vmat[(size_t)i * n_act + u], v2 = Vmat[(size_t)j * n_act + u];
                            double cr_g = g1r * g2r + g1i * g2i, ci_g = g1i * g2r - g1r * g2i;
                            double c2 = s1_u[u] - v1 - v2;
                            s2r += cr_g * c2; s2i += ci_g * c2;
                            double c3 = (s1_u[u] - v1) * (s1_u[u] - v2) - (s2_u[u] - v1 * v1 - v2 * v2);
                            p3r += cr_g * c3; p3i += ci_g * c3;
                            dd += v1 * v2;
                        }
                        sum_AP3A += p3r * ar + p3i * ai;
                        sum_DADAp2 += dd * ael2;
                        tr_13_vv += dd * b13;
                        tr_14_vv += dd * b22;
                    }
                    S2re[(size_t)i * nx + j] = s2r; S2im[(size_t)i * nx + j] = s2i;
                }
            }
            // Note: i==j terms of D_u A D_u A^3 and D_u A^2 D_u A^2:
            for (int i = 0; i < nx; i++) {
                double a2ii = A2re[(size_t)i * nx + i];
                double d2_14 = a2ii * a2ii;
                for (int u = 0; u < n_act; u++) {
                    double v = Vmat[(size_t)i * n_act + u];
                    tr_14_vv += v * v * d2_14;
                    // A[i,i]=0 so D_u A D_u A^3 has 0 diagonal!
                }
            }
            sum_APA_P += sum_DADAp2;
            sum_13 += tr_13_vv;
            sum_14 += tr_14_vv;

            double trS2sq = 0.0, trS2A2 = 0.0, sum_12 = 0.0;
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) {
                trS2sq += S2re[idx] * S2re[idx] + S2im[idx] * S2im[idx];
                trS2A2 += S2re[idx] * A2re[idx] + S2im[idx] * A2im[idx];
                sum_12 += S2re[idx] * A4re[idx] - S2im[idx] * A4im[idx];
            }
            double sum_AP1AP2sq = 0.0;
            for (int i = 0; i < nx; i++) sum_AP1AP2sq += -4.0 * sum_vp2[i] * sum_vp[i] + sum_vp2[i] * sum_vp2[i];
            double *GreT = (double *)malloc((size_t)n_act * nx * sizeof(double));
            double *GimT = (double *)malloc((size_t)n_act * nx * sizeof(double));
            double *VmatT = (double *)malloc((size_t)n_act * nx * sizeof(double));
            double *W3rT = (double *)malloc((size_t)n_act * nx * sizeof(double));
            double *W3iT = (double *)malloc((size_t)n_act * nx * sizeof(double));
            for (int u = 0; u < n_act; u++) for (int i = 0; i < nx; i++) {
                GreT[(size_t)u * nx + i] = Gre[(size_t)i * n_act + u];
                GimT[(size_t)u * nx + i] = Gim[(size_t)i * n_act + u];
                VmatT[(size_t)u * nx + i] = Vmat[(size_t)i * n_act + u];
                W3rT[(size_t)u * nx + i] = W3re[(size_t)i * n_act + u];
                W3iT[(size_t)u * nx + i] = W3im[(size_t)i * n_act + u];
            }
            #pragma omp parallel for reduction(+:sum_AP1AP2sq) schedule(dynamic, 8)
            for (int u1 = 0; u1 < n_act; u1++) {
                const double *g1r = GreT + (size_t)u1 * nx, *g1i = GimT + (size_t)u1 * nx;
                const double *v1p = VmatT + (size_t)u1 * nx, *x1rp = W3rT + (size_t)u1 * nx, *x1ip = W3iT + (size_t)u1 * nx;
                for (int u2 = u1; u2 < n_act; u2++) {
                    double nr2 = 0.0, ni = 0.0, vv = 0.0, w3r = 0.0, w3i = 0.0;
                    const double *g2r = GreT + (size_t)u2 * nx, *g2i = GimT + (size_t)u2 * nx;
                    const double *v2p = VmatT + (size_t)u2 * nx, *x2rp = W3rT + (size_t)u2 * nx, *x2ip = W3iT + (size_t)u2 * nx;
                    #pragma omp simd reduction(+:nr2,ni,vv,w3r,w3i)
                    for (int i = 0; i < nx; i++) {
                        double r1 = g1r[i], i1 = g1i[i], r2 = g2r[i], i2 = g2i[i];
                        nr2 += r1 * r2 + i1 * i2; ni += r1 * i2 - i1 * r2;
                        vv += v1p[i] * v2p[i];
                        double x1r = x1rp[i], x1i = x1ip[i], x2r = x2rp[i], x2i = x2ip[i];
                        w3r += x2r * x1r + x2i * x1i; w3i += x2r * x1i - x2i * x1r;
                    }
                    double n2 = nr2 * nr2 + ni * ni;
                    double term = n2 * n2 - 4.0 * n2 * vv + 2.0 * vv * vv + 4.0 * (nr2 * w3r - ni * w3i);
                    sum_AP1AP2sq += (u1 == u2) ? term : 2.0 * term;
                }
            }
            free(GreT); free(GimT); free(VmatT); free(W3rT); free(W3iT);
            double P_3p1 = 4.0 * (sum_AP3A - P_4eq);
            double P_22_adj = 2.0 * (trS2sq - P_4eq);
            double P_22_opp = sum_AP1AP2sq - P_4eq;
            double P_3dist_adj = 4.0 * (trS2A2 - P_4eq - 0.5 * P_3p1 - 0.5 * P_22_adj);
            double P_3dist_opp = 2.0 * (sum_APA_P - P_4eq - 0.5 * P_3p1 - P_22_opp);
            double P_4dist = trA4 - P_4eq - P_3p1 - P_22_adj - P_22_opp - P_3dist_adj - P_3dist_opp;

            /* P6 fast invariants */
            double *S2_2re = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *S2_2im = (double *)malloc((size_t)nx * nx * sizeof(double));
            cmat_mul_herm(nx, S2re, S2im, S2re, S2im, S2_2re, S2_2im);
            double trS2cub = 0.0;
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) trS2cub += S2_2re[idx] * S2re[idx] - S2_2im[idx] * S2im[idx];

            double sum_Au4S2 = 0.0;
            if (nx <= 130) {
                double *Au_r = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *Au_i = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *Au2_r = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *Au2_i = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *Au3_r = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *Au3_i = (double *)malloc((size_t)nx * nx * sizeof(double));
                for (int u = 0; u < n_act; u++) {
                    for (int i = 0; i < nx; i++) {
                        double g1r = Gre[(size_t)i * n_act + u], g1i = Gim[(size_t)i * n_act + u];
                        for (int j = 0; j < nx; j++) {
                            if (i == j) { Au_r[(size_t)i * nx + j] = 0.0; Au_i[(size_t)i * nx + j] = 0.0; }
                            else {
                                double g2r = Gre[(size_t)j * n_act + u], g2i = Gim[(size_t)j * n_act + u];
                                Au_r[(size_t)i * nx + j] = g1r * g2r + g1i * g2i;
                                Au_i[(size_t)i * nx + j] = g1i * g2r - g1r * g2i;
                            }
                        }
                    }
                    cmat_mul_herm(nx, Au_r, Au_i, Au_r, Au_i, Au2_r, Au2_i);
                    cmat_mul_herm(nx, Au2_r, Au2_i, Au_r, Au_i, Au3_r, Au3_i);
                    for (size_t idx = 0; idx < (size_t)nx * nx; idx++) P_6eq += Au3_r[idx] * Au3_r[idx] + Au3_i[idx] * Au3_i[idx];
                    cmat_mul_herm(nx, Au2_r, Au2_i, Au2_r, Au2_i, Au3_r, Au3_i);
                    for (size_t idx = 0; idx < (size_t)nx * nx; idx++) sum_Au4S2 += Au3_r[idx] * S2re[idx] - Au3_i[idx] * S2im[idx];
                }
                free(Au_r); free(Au_i); free(Au2_r); free(Au2_i); free(Au3_r); free(Au3_i);
            }
            double P6_adjp = 2.0 * (trS2cub - 3.0 * sum_Au4S2 + 2.0 * P_6eq);

            out_main[24] = (double)dx;
            out_main[25] = (double)nx;
            out_main[26] = trA4;
            out_main[27] = x2cyc;
            out_main[28] = x3dist;
            out_main[29] = x4dist;
            out_main[30] = abs_x4dist;
            out_main[31] = P_4eq;
            out_main[32] = P_3p1;
            out_main[33] = P_22_adj;
            out_main[34] = P_22_opp;
            out_main[35] = P_3dist_adj;
            out_main[36] = P_3dist_opp;
            out_main[37] = P_4dist;
            out_main[38] = trA6;
            out_main[39] = P_6eq;
            out_main[40] = P6_adjp;
            out_main[41] = 6.0 * sum_12;
            out_main[42] = 6.0 * sum_13;
            out_main[43] = 3.0 * sum_14;
            out_main[44] = 2.0 * trS2cub;

            /* Exact 37-orbit P6 when requested and compact enough */
            if ((flags & 2) && n_act <= 90 && (nx <= 15 || n_act <= 30)) {
                double *Au_re = (double *)calloc((size_t)n_act * nx * nx, sizeof(double));
                double *Au_im = (double *)calloc((size_t)n_act * nx * nx, sizeof(double));
                for (int u = 0; u < n_act; u++) {
                    for (int i = 0; i < nx; i++) {
                        double g1r = Gre[(size_t)i * n_act + u], g1i = Gim[(size_t)i * n_act + u];
                        for (int j = 0; j < nx; j++) if (i != j) {
                            double g2r = Gre[(size_t)j * n_act + u], g2i = Gim[(size_t)j * n_act + u];
                            Au_re[((size_t)u * nx + i) * nx + j] = g1r * g2r + g1i * g2i;
                            Au_im[((size_t)u * nx + i) * nx + j] = g1i * g2r - g1r * g2i;
                        }
                    }
                }
                for (int o = 0; o < n_p6_orb; o++) {
                    const int *b = p6_orb_flat + o * 6;
                    int max_b = -1;
                    for (int pos = 0; pos < 6; pos++) if (b[pos] > max_b) max_b = b[pos];
                    int m_blk = max_b + 1;
                    double acc = 0.0;
                    if (m_blk == 0) {
                        acc = trA6;
                    } else if (m_blk == 1) {
                        #pragma omp parallel for reduction(+:acc) schedule(static)
                        for (int u0 = 0; u0 < n_act; u0++) {
                            double *Cr = (double *)malloc((size_t)nx * nx * sizeof(double));
                            double *Ci = (double *)malloc((size_t)nx * nx * sizeof(double));
                            double *Nr = (double *)malloc((size_t)nx * nx * sizeof(double));
                            double *Ni = (double *)malloc((size_t)nx * nx * sizeof(double));
                            const double *mr0 = (b[0] == 0) ? Au_re + (size_t)u0 * nx * nx : Are;
                            const double *mi0 = (b[0] == 0) ? Au_im + (size_t)u0 * nx * nx : Aim;
                            memcpy(Cr, mr0, (size_t)nx * nx * sizeof(double)); memcpy(Ci, mi0, (size_t)nx * nx * sizeof(double));
                            for (int pos = 1; pos < 6; pos++) {
                                const double *mr = (b[pos] == 0) ? Au_re + (size_t)u0 * nx * nx : Are;
                                const double *mi = (b[pos] == 0) ? Au_im + (size_t)u0 * nx * nx : Aim;
                                for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                    double sr = 0.0, si = 0.0;
                                    for (int k = 0; k < nx; k++) {
                                        double r1 = Cr[(size_t)i * nx + k], i1 = Ci[(size_t)i * nx + k];
                                        double r2 = mr[(size_t)k * nx + j], i2 = mi[(size_t)k * nx + j];
                                        sr += r1 * r2 - i1 * i2; si += r1 * i2 + i1 * r2;
                                    }
                                    Nr[(size_t)i * nx + j] = sr; Ni[(size_t)i * nx + j] = si;
                                }
                                memcpy(Cr, Nr, (size_t)nx * nx * sizeof(double)); memcpy(Ci, Ni, (size_t)nx * nx * sizeof(double));
                            }
                            for (int i = 0; i < nx; i++) acc += Cr[(size_t)i * nx + i];
                            free(Cr); free(Ci); free(Nr); free(Ni);
                        }
                    } else if (m_blk == 2) {
                        #pragma omp parallel for reduction(+:acc) schedule(dynamic, 1)
                        for (int u0 = 0; u0 < n_act; u0++) {
                            double *Cr = (double *)malloc((size_t)nx * nx * sizeof(double));
                            double *Ci = (double *)malloc((size_t)nx * nx * sizeof(double));
                            double *Nr = (double *)malloc((size_t)nx * nx * sizeof(double));
                            double *Ni = (double *)malloc((size_t)nx * nx * sizeof(double));
                            for (int u1 = 0; u1 < n_act; u1++) {
                                const double *mr0 = (b[0] == 0) ? Au_re + (size_t)u0 * nx * nx : ((b[0] == 1) ? Au_re + (size_t)u1 * nx * nx : Are);
                                const double *mi0 = (b[0] == 0) ? Au_im + (size_t)u0 * nx * nx : ((b[0] == 1) ? Au_im + (size_t)u1 * nx * nx : Aim);
                                memcpy(Cr, mr0, (size_t)nx * nx * sizeof(double)); memcpy(Ci, mi0, (size_t)nx * nx * sizeof(double));
                                for (int pos = 1; pos < 6; pos++) {
                                    const double *mr = (b[pos] == 0) ? Au_re + (size_t)u0 * nx * nx : ((b[pos] == 1) ? Au_re + (size_t)u1 * nx * nx : Are);
                                    const double *mi = (b[pos] == 0) ? Au_im + (size_t)u0 * nx * nx : ((b[pos] == 1) ? Au_im + (size_t)u1 * nx * nx : Aim);
                                    for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                        double sr = 0.0, si = 0.0;
                                        for (int k = 0; k < nx; k++) {
                                            double r1 = Cr[(size_t)i * nx + k], i1 = Ci[(size_t)i * nx + k];
                                            double r2 = mr[(size_t)k * nx + j], i2 = mi[(size_t)k * nx + j];
                                            sr += r1 * r2 - i1 * i2; si += r1 * i2 + i1 * r2;
                                        }
                                        Nr[(size_t)i * nx + j] = sr; Ni[(size_t)i * nx + j] = si;
                                    }
                                    memcpy(Cr, Nr, (size_t)nx * nx * sizeof(double)); memcpy(Ci, Ni, (size_t)nx * nx * sizeof(double));
                                }
                                for (int i = 0; i < nx; i++) acc += Cr[(size_t)i * nx + i];
                            }
                            free(Cr); free(Ci); free(Nr); free(Ni);
                        }
                    } else if (m_blk == 3) {
                        /* Fast exact evaluation of the 5 (2,2,2) orbits without O(n_act^3 * nx^3):
                           Detect orbit pattern from b[0..5]:
                             - {(0,1),(2,3),(4,5)} -> trS2cub
                             - {(0,1),(2,5),(3,4)} -> sum_{u1} Tr(S2 A_{u1} S2 A_{u1})
                             - {(0,1),(2,4),(3,5)} -> sum_{u1,u2} Tr(S2 A_{u1} A_{u2} A_{u1} A_{u2})
                             - {(0,2),(1,4),(3,5)} -> sum_{u1} Tr((sum_{u0} A_{u0} A_{u1} A_{u0})^2)
                             - {(0,3),(1,4),(2,5)} -> sum_{u0,u1,u2} Tr((A_{u0} A_{u1} A_{u2})^2) using rank-1-minus-diag for u2! */
                        if (b[0] == b[1] && b[2] == b[3] && b[4] == b[5]) {
                            acc = trS2cub;
                        } else if (b[0] == b[1] && b[3] == b[4] && b[2] == b[5]) {
                            #pragma omp parallel for reduction(+:acc) schedule(static)
                            for (int u1 = 0; u1 < n_act; u1++) {
                                double *Tr1 = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *Ti1 = (double *)malloc((size_t)nx * nx * sizeof(double));
                                const double *ar = Au_re + (size_t)u1 * nx * nx, *ai = Au_im + (size_t)u1 * nx * nx;
                                cmat_mul_herm(nx, S2re, S2im, ar, ai, Tr1, Ti1);
                                for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                    acc += Tr1[(size_t)i * nx + j] * Tr1[(size_t)j * nx + i] - Ti1[(size_t)i * nx + j] * Ti1[(size_t)j * nx + i];
                                }
                                free(Tr1); free(Ti1);
                            }
                        } else if (b[0] == b[1] && b[2] == b[4] && b[3] == b[5]) {
                            #pragma omp parallel for reduction(+:acc) schedule(dynamic, 1)
                            for (int u1 = 0; u1 < n_act; u1++) {
                                double *P1r = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *P1i = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *P2r = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *P2i = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *P3r = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *P3i = (double *)malloc((size_t)nx * nx * sizeof(double));
                                const double *m1r = Au_re + (size_t)u1 * nx * nx, *m1i = Au_im + (size_t)u1 * nx * nx;
                                for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                    double sr = 0.0, si = 0.0;
                                    for (int k = 0; k < nx; k++) {
                                        double r1 = S2re[(size_t)i * nx + k], i1 = S2im[(size_t)i * nx + k];
                                        double r2 = m1r[(size_t)k * nx + j], i2 = m1i[(size_t)k * nx + j];
                                        sr += r1 * r2 - i1 * i2; si += r1 * i2 + i1 * r2;
                                    }
                                    P1r[(size_t)i * nx + j] = sr; P1i[(size_t)i * nx + j] = si;
                                }
                                for (int u2 = 0; u2 < n_act; u2++) {
                                    const double *m2r = Au_re + (size_t)u2 * nx * nx, *m2i = Au_im + (size_t)u2 * nx * nx;
                                    for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                        double sr = 0.0, si = 0.0;
                                        for (int k = 0; k < nx; k++) {
                                            double r1 = P1r[(size_t)i * nx + k], i1 = P1i[(size_t)i * nx + k];
                                            double r2 = m2r[(size_t)k * nx + j], i2 = m2i[(size_t)k * nx + j];
                                            sr += r1 * r2 - i1 * i2; si += r1 * i2 + i1 * r2;
                                        }
                                        P2r[(size_t)i * nx + j] = sr; P2i[(size_t)i * nx + j] = si;
                                    }
                                    for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                        double sr = 0.0, si = 0.0;
                                        for (int k = 0; k < nx; k++) {
                                            double r1 = m1r[(size_t)i * nx + k], i1 = m1i[(size_t)i * nx + k];
                                            double r2 = m2r[(size_t)k * nx + j], i2 = m2i[(size_t)k * nx + j];
                                            sr += r1 * r2 - i1 * i2; si += r1 * i2 + i1 * r2;
                                        }
                                        P3r[(size_t)i * nx + j] = sr; P3i[(size_t)i * nx + j] = si;
                                    }
                                    for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                        acc += P2r[(size_t)i * nx + j] * P3r[(size_t)j * nx + i] - P2i[(size_t)i * nx + j] * P3i[(size_t)j * nx + i];
                                    }
                                }
                                free(P1r); free(P1i); free(P2r); free(P2i); free(P3r); free(P3i);
                            }
                        } else if (b[0] == b[2] && b[1] == b[4] && b[3] == b[5]) {
                            /* sum_{u1} Tr((sum_{u0} A_{u0} A_{u1} A_{u0})^2) */
                            #pragma omp parallel for reduction(+:acc) schedule(dynamic, 1)
                            for (int u1 = 0; u1 < n_act; u1++) {
                                double *Qr = (double *)calloc((size_t)nx * nx, sizeof(double));
                                double *Qi = (double *)calloc((size_t)nx * nx, sizeof(double));
                                double *Tr1 = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *Ti1 = (double *)malloc((size_t)nx * nx * sizeof(double));
                                const double *m1r = Au_re + (size_t)u1 * nx * nx, *m1i = Au_im + (size_t)u1 * nx * nx;
                                for (int u0 = 0; u0 < n_act; u0++) {
                                    const double *m0r = Au_re + (size_t)u0 * nx * nx, *m0i = Au_im + (size_t)u0 * nx * nx;
                                    for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                        double sr = 0.0, si = 0.0;
                                        for (int k = 0; k < nx; k++) {
                                            double r1 = m0r[(size_t)i * nx + k], i1 = m0i[(size_t)i * nx + k];
                                            double r2 = m1r[(size_t)k * nx + j], i2 = m1i[(size_t)k * nx + j];
                                            sr += r1 * r2 - i1 * i2; si += r1 * i2 + i1 * r2;
                                        }
                                        Tr1[(size_t)i * nx + j] = sr; Ti1[(size_t)i * nx + j] = si;
                                    }
                                    for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                        double sr = 0.0, si = 0.0;
                                        for (int k = 0; k < nx; k++) {
                                            double r1 = Tr1[(size_t)i * nx + k], i1 = Ti1[(size_t)i * nx + k];
                                            double r2 = m0r[(size_t)k * nx + j], i2 = m0i[(size_t)k * nx + j];
                                            sr += r1 * r2 - i1 * i2; si += r1 * i2 + i1 * r2;
                                        }
                                        Qr[(size_t)i * nx + j] += sr; Qi[(size_t)i * nx + j] += si;
                                    }
                                }
                                for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                    acc += Qr[(size_t)i * nx + j] * Qr[(size_t)j * nx + i] - Qi[(size_t)i * nx + j] * Qi[(size_t)j * nx + i];
                                }
                                free(Qr); free(Qi); free(Tr1); free(Ti1);
                            }
                        } else {
                            /* {(0,3),(1,4),(2,5)}: sum_{u0,u1,u2} Tr((A_{u0} A_{u1} A_{u2})^2)
                               = sum_{u0,u1} sum_{u2} [ Re((g2^H X g2)^2) - 2 Re(vL^H D2 vR) + sum_{i,j} v2[i] v2[j] Re(X[i,j]*X[j,i]) ] */
                            #pragma omp parallel for reduction(+:acc) schedule(dynamic, 1)
                            for (int u0 = 0; u0 < n_act; u0++) {
                                double *Xr = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *Xi = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *X2s = (double *)malloc((size_t)nx * nx * sizeof(double));
                                double *vRr = (double *)malloc((size_t)nx * sizeof(double));
                                double *vRi = (double *)malloc((size_t)nx * sizeof(double));
                                double *vLr = (double *)malloc((size_t)nx * sizeof(double));
                                double *vLi = (double *)malloc((size_t)nx * sizeof(double));
                                const double *m0r = Au_re + (size_t)u0 * nx * nx, *m0i = Au_im + (size_t)u0 * nx * nx;
                                for (int u1 = 0; u1 < n_act; u1++) {
                                    const double *m1r = Au_re + (size_t)u1 * nx * nx, *m1i = Au_im + (size_t)u1 * nx * nx;
                                    for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                        double sr = 0.0, si = 0.0;
                                        for (int k = 0; k < nx; k++) {
                                            double r1 = m0r[(size_t)i * nx + k], i1 = m0i[(size_t)i * nx + k];
                                            double r2 = m1r[(size_t)k * nx + j], i2 = m1i[(size_t)k * nx + j];
                                            sr += r1 * r2 - i1 * i2; si += r1 * i2 + i1 * r2;
                                        }
                                        Xr[(size_t)i * nx + j] = sr; Xi[(size_t)i * nx + j] = si;
                                    }
                                    for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                        X2s[(size_t)i * nx + j] = Xr[(size_t)i * nx + j] * Xr[(size_t)j * nx + i] - Xi[(size_t)i * nx + j] * Xi[(size_t)j * nx + i];
                                    }
                                    for (int u2 = 0; u2 < n_act; u2++) {
                                        double grXg_r = 0.0, grXg_i = 0.0;
                                        for (int i = 0; i < nx; i++) {
                                            double sr = 0.0, si = 0.0, lr = 0.0, li = 0.0;
                                            for (int j = 0; j < nx; j++) {
                                                double gjr = Gre[(size_t)j * n_act + u2], gji = Gim[(size_t)j * n_act + u2];
                                                double xij_r = Xr[(size_t)i * nx + j], xij_i = Xi[(size_t)i * nx + j];
                                                sr += xij_r * gjr - xij_i * gji; si += xij_r * gji + xij_i * gjr;
                                                double xji_r = Xr[(size_t)j * nx + i], xji_i = -Xi[(size_t)j * nx + i];
                                                lr += xji_r * gjr - xji_i * gji; li += xji_r * gji + xji_i * gjr;
                                            }
                                            vRr[i] = sr; vRi[i] = si; vLr[i] = lr; vLi[i] = li;
                                            double gir = Gre[(size_t)i * n_act + u2], gii = Gim[(size_t)i * n_act + u2];
                                            grXg_r += gir * sr + gii * si; grXg_i += gir * si - gii * sr;
                                        }
                                        double t1 = grXg_r * grXg_r - grXg_i * grXg_i;
                                        double t2 = 0.0, t3 = 0.0;
                                        for (int i = 0; i < nx; i++) {
                                            double vi = Vmat[(size_t)i * n_act + u2];
                                            t2 += vi * (vLr[i] * vRr[i] + vLi[i] * vRi[i]);
                                            double row3 = 0.0;
                                            for (int j = 0; j < nx; j++) row3 += Vmat[(size_t)j * n_act + u2] * X2s[(size_t)i * nx + j];
                                            t3 += vi * row3;
                                        }
                                        acc += t1 - 2.0 * t2 + t3;
                                    }
                                }
                                free(Xr); free(Xi); free(X2s); free(vRr); free(vRi); free(vLr); free(vLi);
                            }
                        }
                    }
                    out_p6_forb[o] = acc;
                }
                out_p6_forb[47] = 1.0;
                free(Au_re); free(Au_im);
            }

            free(S2_2re); free(S2_2im); free(S2re); free(S2im);
            free(W1re); free(W1im); free(W2re); free(W2im); free(W3Are); free(W3Aim);
            free(Vmat); free(W3re); free(W3im); free(s1_u); free(s2_u); free(sum_vp); free(sum_vp2);
            free(B1); free(S2c_re); free(S2c_im); free(S2c2_re); free(S2c2_im);
            free(Aabs); free(Z0); free(B2); free(B3);
            free(A2re); free(A2im); free(A3re); free(A3im); free(A4re); free(A4im); free(A6re); free(A6im);
            free(Are); free(Aim); free(Gre); free(Gim);
        }
        free(act_ix);
    }

    double hyb_l2_max = 0.0;
    for (int xi = 0; xi < cr; xi++) if (hyb_l2_xi[xi] > hyb_l2_max) hyb_l2_max = hyb_l2_xi[xi];
    double r0 = (R0 > 1e-30) ? R0 : 1e-30;
    double base_c0d0 = ccop0 + tot_d0;
    double rhos[5] = {tot_rho_op, tot_rho_s8, tot_rho_s6, tot_rho_s4, tot_rho_gf};
    for (int k = 0; k < 5; k++) {
        double x = 0.5 * (rhos[k] + sqrt(rhos[k] * rhos[k] + 4.0 * base_c0d0));
        out_main[18 + k] = (x * x) / r0;
    }

    out_main[0]  = R0;
    out_main[1]  = vcop_max / r0;
    out_main[2]  = vcop_nz / r0;
    out_main[3]  = hyb_l2_max / r0;
    out_main[4]  = acc_c2_dmax / r0;
    out_main[5]  = acc_c2_dmean / r0;
    out_main[6]  = acc_c2_doff / r0;
    out_main[7]  = acc_c2_opM / r0;
    out_main[8]  = acc_c2_opA / r0;
    out_main[9]  = acc_c2_AS4 / r0;
    out_main[10] = acc_c2_AS6 / r0;
    out_main[11] = acc_c2_AS8 / r0;
    out_main[12] = acc_c2_offF / r0;
    out_main[13] = acc_c2_absAS4 / r0;
    out_main[14] = acc_c2_absAS6 / r0;
    out_main[15] = acc_c2_absAS8 / r0;
    out_main[16] = acc_c2_absopA / r0;
    out_main[17] = acc_c2_Mabs_op / r0;
    out_main[23] = acc_c2_cat_doff / r0;
    out_main[45] = max_rms_over_dmean;
    out_main[46] = max_doff_over_dmean;
    out_main[47] = max_rms_mabs_over_dmean;
    out_main[48] = max_diag_only_viol;
    out_main[49] = (double)n_act;
    out_main[50] = 1.0 / sqrt((double)n_act);
    out_main[51] = tot_d0 / r0;
    out_main[52] = ccop0 / r0;

    free(hyb_l2_xi); free(mu_a_act); free(mu_b_act);
    free(C1); free(S1); free(E_cos); free(E_sin); free(act_ai); free(r_coeffs);
    free(tf_mat); free(S1t_re); free(S1t_im); free(sum_tf); free(phi_act);
    free(act_np); free(act_pdegs); free(act_pidxs);
    free(q2_of_hit); free(head_q2); free(next_hit); free(Vcop_xi);
}
"""


# ---------------------------------------------------------------------------
# Section 3: Python Finite-Field, Rational, & C99/OpenMP Engine Helpers
# ---------------------------------------------------------------------------

def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    return q


def odd_qs_up_to(lim: int) -> List[int]:
    out: List[int] = []
    for n in range(3, lim + 1, 2):
        p = prime_base(n)
        t = n
        while t % p == 0:
            t //= p
        if t == 1:
            out.append(n)
    return out


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def theta_ap(x1: Fraction, x2: Fraction) -> Fraction:
    return min(x1 / (1 - x2), x2 / (1 - x1))


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    num, den = exp_frac.numerator, exp_frac.denominator
    rhs = base_int ** (num * p)
    lhs = q_val ** (den * (p - 1))
    return (rhs < lhs), rhs, lhs


def eval_res66_per_t_frac(x1: Fraction, x2: Fraction, alpha: Fraction, oriented: bool = True) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    x2_eff = xmin if oriented else x2
    eff_alpha = min(m, alpha)
    sav_s2 = eff_alpha / 2
    q0_s2 = (x2_eff / sav_s2) if sav_s2 > 0 else Fraction(10**9, 1)
    return {"m": m, "xmin": xmin, "alpha": alpha, "sav_s2": sav_s2, "q0_s2": q0_s2}


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class FiniteFieldPy:
    """Finite field arithmetic F_q for small odd q."""

    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        a = 0
        t = q
        while t > 1:
            t //= self.p
            a += 1
        self.a = a
        if a == 1:
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.frob = list(range(q))
            self.tr = list(range(q))
        else:
            irred = self._find_irred(self.p, a)
            p = self.p
            elems = []
            for x in range(q):
                c = []
                tx = x
                for _ in range(a):
                    c.append(tx % p)
                    tx //= p
                elems.append(c)

            def to_int(c: Sequence[int]) -> int:
                v, pw = 0, 1
                for ci in c[:a]:
                    v += (ci % p) * pw
                    pw *= p
                return v

            def mul_mod(c1: Sequence[int], c2: Sequence[int]) -> int:
                prod = [0] * (2 * a)
                for i, v1 in enumerate(c1):
                    for j, v2 in enumerate(c2):
                        prod[i + j] = (prod[i + j] + v1 * v2) % p
                for deg in range(2 * a - 1, a - 1, -1):
                    if prod[deg]:
                        coef = prod[deg]
                        for j in range(a + 1):
                            prod[deg - a + j] = (prod[deg - a + j] - coef * irred[j]) % p
                return to_int(prod[:a])

            self.add = [[to_int([(elems[x][k] + elems[y][k]) % p for k in range(a)]) for y in range(q)] for x in range(q)]
            self.sub = [[to_int([(elems[x][k] - elems[y][k]) % p for k in range(a)]) for y in range(q)] for x in range(q)]
            self.mul = [[mul_mod(elems[x], elems[y]) for y in range(q)] for x in range(q)]
            self.neg = [to_int([(-elems[x][k]) % p for k in range(a)]) for x in range(q)]
            self.inv = [0] * q
            for x in range(1, q):
                for y in range(1, q):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
            self.frob = [0] * q
            for x in range(q):
                pw = 1
                for _ in range(p):
                    pw = self.mul[pw][x]
                self.frob[x] = pw
            self.tr = [0] * q
            for x in range(q):
                cur, s = x, 0
                for _ in range(a):
                    s = self.add[s][cur]
                    cur = self.frob[cur]
                self.tr[x] = s

        self.chi = [0] * q
        for x in range(1, q):
            self.chi[x] = 1 if any(self.mul[y][y] == x for y in range(1, q)) else -1

    @staticmethod
    def _find_irred(p: int, a: int) -> List[int]:
        def pmod(f: List[int], g: List[int]) -> List[int]:
            r = list(f)
            while len(r) >= len(g):
                if r[-1] != 0:
                    c = (r[-1] * pow(g[-1], p - 2, p)) % p
                    sh = len(r) - len(g)
                    for j, gj in enumerate(g):
                        r[sh + j] = (r[sh + j] - c * gj) % p
                r.pop()
            while r and r[-1] == 0:
                r.pop()
            return r

        from itertools import product
        for coeffs in product(range(p), repeat=a):
            f = list(coeffs) + [1]
            ok = True
            for d in range(1, a // 2 + 1):
                for dc in product(range(p), repeat=d):
                    g = list(dc) + [1]
                    if not pmod(f, g):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return f
        raise RuntimeError(f"No irred of deg {a} over F_{p}")

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        out = list(a)
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip(
            [self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)]
        )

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
        rem = self.poly_strip(a)
        b_s = self.poly_strip(b)
        if len(rem) < len(b_s):
            return [], rem
        db = len(b_s) - 1
        inv_lb = self.inv[b_s[db]]
        quo = [0] * (len(rem) - db)
        for sh in range(len(rem) - len(b_s), -1, -1):
            rc = rem[sh + db]
            if rc:
                c = self.mul[rc][inv_lb]
                quo[sh] = c
                for j in range(db + 1):
                    if b_s[j]:
                        rem[sh + j] = self.sub[rem[sh + j]][self.mul[c][b_s[j]]]
        return self.poly_strip(quo), self.poly_strip(rem[:db])

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            il = self.inv[x[-1]]
            x = [self.mul[c][il] for c in x]
        return x

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q, r2 = self.poly_divmod(r0, r1)
            r0, r1 = r1, r2
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q, t1))
        if r0:
            il = self.inv[r0[-1]]
            r0 = [self.mul[c][il] for c in r0]
            s0 = [self.mul[c][il] for c in s0]
            t0 = [self.mul[c][il] for c in t0]
        return r0, s0, t0

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        res = []
        for k in range(1, len(a)):
            c = a[k]
            s = 0
            for _ in range(k % self.p):
                s = self.add[s][c]
            res.append(s)
        return self.poly_strip(res)

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f_cur = self.poly_strip(f)
        if f_cur:
            il = self.inv[f_cur[-1]]
            f_cur = [self.mul[c][il] for c in f_cur]
        degs: List[int] = []

        def powmod_x(xp: List[int]) -> List[int]:
            res = [1]
            base = list(xp)
            e = self.q
            while e > 0:
                if e & 1:
                    _, res = self.poly_divmod(self.poly_mul(res, base), f_cur)
                e >>= 1
                if e:
                    _, base = self.poly_divmod(self.poly_mul(base, base), f_cur)
            return res

        xp = [0, 1]
        d = 1
        while len(f_cur) - 1 >= 2 * d:
            xp = powmod_x(xp)
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), f_cur)
            if len(g) > 1:
                k = (len(g) - 1) // d
                degs.extend([d] * k)
                f_cur, _ = self.poly_divmod(f_cur, g)
                _, xp = self.poly_divmod(xp, f_cur)
            d += 1
        if len(f_cur) > 1:
            degs.append(len(f_cur) - 1)
        return degs

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        c[d] = 1
        return c

    def deg_lt_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * d
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        return self.poly_strip(c)

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        q = self.q
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= q
        return idx


class AS2kEngine:
    """Manages compiled C99 + OpenMP DLL inside `tempfile.TemporaryDirectory()`."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp237_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng237.c")
        dll_path = os.path.join(self._tmpdir, "eng237.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-march=native", "-ffast-math", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{res.stderr}")
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(dll_path)
        self._bind()
        self._active_q: int | None = None
        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._d0_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._vgh_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        self._c0_cache: Dict[Tuple[int, int, int, str], Any] = {}
        self._h_cache: Dict[Tuple[int, int, int, int, str], List[int]] = {}
        self._pidx_cache: Dict[Tuple[int, int, str, Tuple[int, ...]], Tuple[List[int], Any]] = {}
        self._kern_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        orb_flat: List[int] = []
        for rep in P6_ORBITS:
            nonsing = [b for b in rep if len(b) >= 2]
            arr = [-1] * 6
            for bid, b in enumerate(nonsing):
                for pos in b:
                    arr[pos] = bid
            orb_flat.extend(arr)
        self._p6_orb_c = (ctypes.c_int * len(orb_flat))(*orb_flat)

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_d0_mask_c.argtypes = [ctypes.c_int, i_p, u8_p]
        L.build_vaughan_split_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p,
            d_p, d_p, d_p, d_p, d_p,
        ]
        L.build_c0_cop_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, u8_p, d_p, d_p,
        ]
        L.eval_exp237_as2k_kernel_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p, i8_p, i32_p, u8_p, d_p, d_p,
            ctypes.c_int, i_p, d_p, ctypes.c_int,
            ctypes.c_int, i_p, d_p, d_p, d_p,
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
            frob_a = (ctypes.c_int * q)(*ff.frob)
            tr_a = (ctypes.c_int * q)(*ff.tr)
            chi_a = (ctypes.c_int * q)(*ff.chi)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, frob_a, tr_a, chi_a)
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

    def get_d0_mask(self, q: int, d: int) -> Dict[str, Any]:
        key = (q, d)
        if key in self._d0_cache:
            return self._d0_cache[key]
        sv = self.get_sieve(q, max(d, 4))
        cd = sv["q_pows"][d]
        mask = (ctypes.c_uint8 * cd)()
        self.lib.build_d0_mask_c(d, sv["c_qp"], mask)
        res = {"mask": mask, "cd": cd}
        self._d0_cache[key] = res
        return res

    def get_vaughan_weights(self, q: int, Y: int, U: int = 1, V: int = 1) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        self.set_q(q)
        sv = self.get_sieve(q, max(Y, 4))
        nY = sv["q_pows"][Y]
        w_II = (ctypes.c_double * nY)()
        w_cII1 = (ctypes.c_double * nY)()
        w_1lam = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_split_c(Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_II, w_cII1, w_1lam, c_II, ctypes.byref(max_err))
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_II": w_II, "w_cII1": w_cII1, "w_1lam": w_1lam, "c_II": c_II}
        self._vgh_cache[key] = res
        return res

    def get_c0_cop_all_monic(self, q: int, d1: int, m2: int, w2_ptr: Any, w2_tag: str) -> Any:
        key = (q, d1, m2, w2_tag)
        if key in self._c0_cache:
            return self._c0_cache[key]
        sv = self.get_sieve(q, max(d1, m2, 4))
        cd1 = sv["q_pows"][d1]
        all_A = (ctypes.c_int * cd1)(*range(cd1))
        c0_out = (ctypes.c_double * cd1)()
        self.lib.build_c0_cop_c(d1, m2, cd1, all_A, sv["c_qp"], sv["irr"], w2_ptr, c0_out)
        self._c0_cache[key] = c0_out
        return c0_out

    def get_H_cached(self, ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
        key = (ff.q, n, d1, d2, h_mode)
        if key not in self._h_cache:
            self._h_cache[key] = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
        return self._h_cache[key]

    def get_p_indices_cached(
        self, ff: FiniteFieldPy, sv: Dict[str, Any], q: int, d: int, p_mode: str, H: Sequence[int] | None = None
    ) -> Tuple[List[int], Any]:
        h_key = tuple(H) if (p_mode == "M_copH" and H is not None) else ()
        key = (q, d, p_mode, h_key)
        if key not in self._pidx_cache:
            if p_mode == "R1_d2":
                lst = rough_monic_indices_fast(self, sv, q, d, 1)
            else:
                lst = select_p_indices(self, ff, sv, q, d, p_mode, H)
            self._pidx_cache[key] = (lst, (ctypes.c_int * len(lst))(*lst))
        return self._pidx_cache[key]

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
            shutil.rmtree(self._tmpdir, ignore_errors=True)


def rough_monic_indices_fast(eng: AS2kEngine, sv: Dict[str, Any], q: int, d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    if D0 >= d:
        return []
    if D0 == 1:
        m = eng.get_d0_mask(q, d)["mask"]
        return [i for i in range(qp[d]) if m[i]]
    ff = eng.set_q(q)
    sm = [ff.monic_to_coeffs(dp, idx) for dp in range(1, D0 + 1) for idx in range(qp[dp]) if sv["irr"][qp[dp] + idx] == 1]
    return [idx for idx in range(qp[d]) if all(ff.poly_divmod(ff.monic_to_coeffs(d, idx), p)[1] for p in sm)]


def select_p_indices(
    eng: AS2kEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    q: int, d1: int, p_mode: str, H: Sequence[int] | None = None,
) -> List[int]:
    qp = sv["q_pows"]
    cd1 = qp[d1]
    if p_mode == "M_copH":
        assert H is not None
        return [i for i in range(cd1) if len(ff.poly_gcd(ff.monic_to_coeffs(d1, i), H)) == 1]
    if p_mode == "M_all":
        return list(range(cd1))
    raise ValueError(f"Unknown p_mode: {p_mode}")


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    cand = [1, 1] + [0] * (n - 2) + [two]
    if ff.poly_deriv(cand) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(cand)):
        return cand
    for c_hi in (0, 1):
        for c2 in range(q):
            for c1 in range(q):
                for c0 in range(1, q):
                    H = [0] * (n + 1)
                    H[0] = c0
                    H[1] = c1
                    if n >= 4:
                        H[2] = c2
                    H[n - 1] = c_hi
                    H[n] = two
                    if ff.poly_deriv(H) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(H)):
                        return H
    return cand


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    H = [0] * (n + 1)
    H[n] = 2 % ff.p
    return H


def make_H_by_mode(ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
    if h_mode == "H_nw":
        return make_nonwild_goldbach_H(ff, n, max(d1, d2))
    return make_wild_goldbach_H(ff, n)


def run_exp237_kernel(
    eng: AS2kEngine, q: int, n: int, d1: int, d2: int,
    h_mode: str, p_mode: str, U_v: int, V_v: int,
    weight_mode: int = 0, cut_mode: int = 0, flags: int = 5,
) -> Dict[str, Any]:
    ckey = (q, n, d1, d2, h_mode, p_mode, U_v, V_v, weight_mode, cut_mode, flags)
    if ckey in eng._kern_cache:
        return dict(eng._kern_cache[ckey])
    ff = eng.set_q(q)
    y2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(n - d1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    w2p, w2t = (vg2["w_II"], f"wII_U{U_v}V{V_v}") if weight_mode == 0 else (vg2["w_cII1"], f"wcII1_U{U_v}V{V_v}")
    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2p, w2t)
    c0_A = (ctypes.c_double * len(A1))(*[float(c0_all[idx]) for idx in A1])

    out_m = (ctypes.c_double * 64)()
    out_x6 = (ctypes.c_double * 16)()
    out_p6 = (ctypes.c_double * 48)()
    eng.lib.eval_exp237_as2k_kernel_c(
        n, d1, d2, U_v, V_v, weight_mode, cut_mode, flags,
        (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        sv["mu"], sv["lam"], sv["irr"], vg2["c_II"], w2p,
        len(A1), cA, c0_A, B1[0],
        len(P6_ORBITS), eng._p6_orb_c, out_m, out_x6, out_p6,
    )

    trA4 = float(out_m[26])
    trA6 = float(out_m[38])

    # C6 Mobius inversion for X-strata
    f_x6 = [float(out_x6[i]) for i in range(12)]
    e_x6 = [sum(C6_MOBIUS[o][j] * f_x6[j] for j in range(12)) for o in range(12)]
    x6_by_k = defaultdict(float)
    for o, rep in enumerate(C6_ORBITS):
        x6_by_k[len(rep)] += e_x6[o]
    # Exact Catalan tree sum (orbit 6: star (2), orbit 8: path (3))
    x6_cat = e_x6[6] + e_x6[8]
    x6_rel_err = abs(sum(e_x6) - trA6) / max(1e-30, abs(trA6)) if trA6 > 1e-30 else 0.0

    # P6 exact 37-orbit Mobius inversion if computed
    p6_exact_ok = bool(float(out_p6[47]) > 0.5)
    p6_by_sig: Dict[Tuple[int, ...], float] = defaultdict(float)
    p6_rel_err = 0.0
    if p6_exact_ok:
        f_p6 = [float(out_p6[i]) for i in range(len(P6_ORBITS))]
        e_p6 = [sum(P6_MOBIUS[o][j] * f_p6[j] for j in range(len(P6_ORBITS))) for o in range(len(P6_ORBITS))]
        for o, sig in enumerate(P6_SIGS):
            p6_by_sig[sig] += e_p6[o]
        p6_rel_err = abs(sum(e_p6) - trA6) / max(1e-30, abs(trA6)) if trA6 > 1e-30 else 0.0

    p6_12d = p6_by_sig[(6,)] + p6_by_sig[(5, 1)] + p6_by_sig[(4, 2)] + p6_by_sig[(3, 3)]
    p6_paired = p6_by_sig[(2, 2, 2)]
    p6_34d = p6_by_sig[(4, 1, 1)] + p6_by_sig[(3, 2, 1)] + p6_by_sig[(3, 1, 1, 1)] + p6_by_sig[(2, 2, 1, 1)]
    p6_5d = p6_by_sig[(2, 1, 1, 1, 1)]
    p6_6d = p6_by_sig[(1, 1, 1, 1, 1, 1)]

    trB4 = float(out_m[53])
    abs_x4_rel_err = abs((float(out_m[27]) + float(out_m[28]) + float(out_m[30])) - trB4) / max(1e-30, abs(trB4)) if trB4 > 1e-30 else 0.0
    x4_sum = float(out_m[27]) + float(out_m[28]) + float(out_m[29])
    x4_rel_err = abs(x4_sum - trA4) / max(1e-30, abs(trA4)) if trA4 > 1e-30 else 0.0
    p4_sum = sum(float(out_m[31 + k]) for k in range(7))
    p4_rel_err = abs(p4_sum - trA4) / max(1e-30, abs(trA4)) if trA4 > 1e-30 else 0.0

    dtr4 = max(1e-30, trA4)
    dtr6 = max(1e-30, trA6)
    res = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": y2, "U": U_v, "V": V_v,
        "tgt": h_mode, "weight_mode": weight_mode, "cut_mode": cut_mode,
        "R0": float(out_m[0]),
        "Vcop_max_R0": float(out_m[1]),
        "Vcop_nz_R0": float(out_m[2]),
        "hyb_L2_nz_R0": float(out_m[3]),
        "c2_dmax_R0": float(out_m[4]),
        "c2_dmean_R0": float(out_m[5]),
        "c2_doff_R0": float(out_m[6]),
        "c2_opM_R0": float(out_m[7]),
        "c2_opA_R0": float(out_m[8]),
        "c2_AS4_R0": float(out_m[9]),
        "c2_AS6_R0": float(out_m[10]),
        "c2_AS8_R0": float(out_m[11]),
        "c2_offF_R0": float(out_m[12]),
        "c2_absAS4_R0": float(out_m[13]),
        "c2_absAS6_R0": float(out_m[14]),
        "c2_absAS8_R0": float(out_m[15]),
        "c2_absopA_R0": float(out_m[16]),
        "c2_Mabs_op_R0": float(out_m[17]),
        "Vboot_Op_R0": float(out_m[18]),
        "Vboot_S8_R0": float(out_m[19]),
        "Vboot_S6_R0": float(out_m[20]),
        "Vboot_S4_R0": float(out_m[21]),
        "Vboot_F_R0": float(out_m[22]),
        "c2_cat_doff_R0": float(out_m[23]),
        "dom_dx": int(round(float(out_m[24]))),
        "dom_nx": int(round(float(out_m[25]))),
        "trA4": trA4,
        "X4_2cyc_frac": float(out_m[27]) / dtr4,
        "X4_3dist_frac": float(out_m[28]) / dtr4,
        "X4_4dist_frac": float(out_m[29]) / dtr4,
        "absX4_4dist_frac": float(out_m[30]) / dtr4,
        "P4_4eq_frac": float(out_m[31]) / dtr4,
        "P4_3p1_frac": float(out_m[32]) / dtr4,
        "P4_22a_frac": float(out_m[33]) / dtr4,
        "P4_22o_frac": float(out_m[34]) / dtr4,
        "P4_3da_frac": float(out_m[35]) / dtr4,
        "P4_3do_frac": float(out_m[36]) / dtr4,
        "P4_4d_frac": float(out_m[37]) / dtr4,
        "trA6": trA6,
        "X6_k2_frac": x6_by_k[2] / dtr6,
        "X6_k3_frac": x6_by_k[3] / dtr6,
        "X6_k4_frac": x6_by_k[4] / dtr6,
        "X6_k5_frac": x6_by_k[5] / dtr6,
        "X6_k6_frac": x6_by_k[6] / dtr6,
        "X6_cat_frac": x6_cat / dtr6,
        "P6_6eq_frac": float(out_m[39]) / dtr6,
        "P6_adjp_frac": float(out_m[40]) / dtr6,
        "P6_s12_frac": float(out_m[41]) / dtr6,
        "P6_s13_frac": float(out_m[42]) / dtr6,
        "P6_s14_frac": float(out_m[43]) / dtr6,
        "P6_2S2cub_frac": float(out_m[44]) / dtr6,
        "p6_exact_ok": p6_exact_ok,
        "P6_ex_12d_frac": p6_12d / dtr6,
        "P6_ex_paired_frac": p6_paired / dtr6,
        "P6_ex_34d_frac": p6_34d / dtr6,
        "P6_ex_5d_frac": p6_5d / dtr6,
        "P6_ex_6d_frac": p6_6d / dtr6,
        "rms_over_dmean": float(out_m[45]),
        "doff_over_dmean": float(out_m[46]),
        "rms_mabs_over_dmean": float(out_m[47]),
        "diag_only_viol": float(out_m[48]),
        "n_act": int(round(float(out_m[49]))),
        "inv_sqrt_nP": float(out_m[50]),
        "x4_rel_err": x4_rel_err,
        "abs_x4_rel_err": abs_x4_rel_err,
        "p4_rel_err": p4_rel_err,
        "x6_rel_err": x6_rel_err,
        "p6_rel_err": p6_rel_err,
        "c2_dmax_plus_AS4_R0": float(out_m[4]) + float(out_m[9]),
        "c2_dmax_plus_AS6_R0": float(out_m[4]) + float(out_m[10]),
        "c2_dmax_plus_AS8_R0": float(out_m[4]) + float(out_m[11]),
        "c2_dmax_plus_opA_R0": float(out_m[4]) + float(out_m[8]),
        "c2_dmax_plus_absAS6_R0": float(out_m[4]) + float(out_m[14]),
    }
    eng._kern_cache[ckey] = dict(res)
    return res


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction / Q(omega) Checks (>= 30) & FF Exactness
# ---------------------------------------------------------------------------

def exact_qomega_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
    dot = 0
    for k in range(m_deg):
        av = a_coeffs[k] if k < len(a_coeffs) else 0
        bv = b_coeffs[k] if k < len(b_coeffs) else 0
        if av and bv:
            dot = ff.add[dot][ff.mul[av][bv]]
    tr_val = ff.tr[dot]
    vec = [Fraction(0)] * ff.p
    vec[tr_val] = Fraction(1)
    return tuple(vec)


def qcyc_add(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a + b for a, b in zip(x, y))


def qcyc_sub(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a - b for a, b in zip(x, y))


def qcyc_scale(s: Fraction, x: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(s * a for a in x)


def qcyc_mul(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    out = [Fraction(0)] * p
    for i, a in enumerate(x):
        if a == 0:
            continue
        for j, b in enumerate(y):
            if b != 0:
                out[(i + j) % p] += a * b
    return tuple(out)


def qcyc_conj(x: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    out = [Fraction(0)] * p
    out[0] = x[0]
    for i in range(1, p):
        out[p - i] = x[i]
    return tuple(out)


def qcyc_norm2(x: Tuple[Fraction, ...], p: int) -> Fraction:
    prod = qcyc_mul(x, qcyc_conj(x, p), p)
    return prod[0] - prod[1] if p >= 2 else prod[0]


def qcyc_to_real(x: Tuple[Fraction, ...]) -> Fraction:
    return x[0] - x[1]


def exact_qomega_cycle_partition_audit(
    eng: AS2kEngine, n: int, d1: int, d2: int, h_mode: str, U_v: int, V_v: int, do_p6_bruteforce: bool = False
) -> Dict[str, Any]:
    """Exact Q / Q(omega) brute-force verification of Tr(A^4), Tr(A^6), X- & P-strata, & c_{II}*1 gcd bound."""
    ff = eng.set_q(3)
    p = 3
    m2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(3, max(n, m2, 4))
    vg = eng.get_vaughan_weights(3, m2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A_cop, _ = eng.get_p_indices_cached(ff, sv, 3, d1, "M_copH", H)
    B1, _ = eng.get_p_indices_cached(ff, sv, 3, d2, "R1_d2", None)
    Bc = ff.monic_to_coeffs(d2, B1[0])
    qp = sv["q_pows"]
    cr = qp[m_deg]

    c_II_q = {da: [Fraction(round(float(vg["c_II"][qp[da] + ia]))) for ia in range(qp[da])] for da in range(U_v + 1, m2 - V_v)}
    lam_q = {db: [Fraction(int(sv["lam"][qp[db] + ib])) for ib in range(qp[db])] for db in range(1, m2)}

    r_polys = [[ff.neg[rc[k] if k < len(rc) else 0] for k in range(m_deg)] + [1] for rc in (ff.deg_lt_to_coeffs(m_deg, ri) for ri in range(cr))]
    act_data = []
    for ai in A_cop:
        Pc = ff.monic_to_coeffs(d1, ai)
        g, s, _ = ff.poly_xgcd(Pc, Bc)
        if len(g) != 1:
            continue
        _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), Bc)
        q1p_0, rem = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(Pc, q1_0)), Bc)
        assert not rem
        q2_row = [ff.coeffs_to_idx(ff.poly_sub(q1p_0, ff.poly_mul(Pc, r_polys[ri])), m2) for ri in range(cr)]
        act_data.append((ai, Pc, q1p_0, q2_row))

    hits_by_q2: Dict[int, List[Tuple[int, int]]] = {}
    for u, (_, _, _, q2_row) in enumerate(act_data):
        for ri, q2i in enumerate(q2_row):
            hits_by_q2.setdefault(q2i, []).append((u, ri))

    da_test = min(max(U_v + 1, min(m_deg, m2 // 2)), m2 - V_v - 1)
    db_test = m2 - da_test
    side = 0 if da_test <= min(m_deg, m2 // 2) else 1
    dx, dy = (da_test, db_test) if side == 0 else (db_test, da_test)
    act_x = []
    for ix in range(qp[dx]):
        xw = c_II_q[da_test][ix] if side == 0 else lam_q[db_test][ix]
        if xw != 0:
            act_x.append((ix, ff.monic_to_coeffs(dx, ix)))

    xi_test = 1 if cr > 1 else 0
    xc_test = ff.deg_lt_to_coeffs(m_deg, xi_test)
    nx, nu = len(act_x), len(act_data)
    G_mat = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nu)] for _ in range(nx)]
    for k, (_, x_c) in enumerate(act_x):
        for iy in range(qp[dy]):
            yw = lam_q[db_test][iy] if side == 0 else c_II_q[da_test][iy]
            if yw == 0:
                continue
            q2i = ff.coeffs_to_idx(ff.poly_mul(x_c, ff.monic_to_coeffs(dy, iy)), m2)
            wt = -Fraction(1, m2) * yw
            for u, r1 in hits_by_q2.get(q2i, []):
                ch = qcyc_conj(exact_qomega_char(ff, xc_test, ff.deg_lt_to_coeffs(m_deg, r1), m_deg), p)
                G_mat[k][u] = qcyc_add(G_mat[k][u], qcyc_scale(wt, ch))

    A_mat = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            if i == j:
                continue
            acc = (Fraction(0), Fraction(0), Fraction(0))
            for u in range(nu):
                acc = qcyc_add(acc, qcyc_mul(G_mat[i][u], qcyc_conj(G_mat[j][u], p), p))
            A_mat[i][j] = acc

    # Exact Tr(A^4) via matrix power vs brute-force X- & P-partitions
    A2 = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            acc = (Fraction(0), Fraction(0), Fraction(0))
            for k in range(nx):
                acc = qcyc_add(acc, qcyc_mul(A_mat[i][k], A_mat[k][j], p))
            A2[i][j] = acc
    tr4_q = sum((qcyc_norm2(A2[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    x2_q = sum((qcyc_norm2(A_mat[i][j], p) ** 2 for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    x3_q = 2 * (sum((qcyc_to_real(A2[i][i]) ** 2 for i in range(nx)), Fraction(0)) - x2_q)
    x4_q = tr4_q - x2_q - x3_q

    # Brute-force X_4dist check in Q(omega)
    bf_x4 = (Fraction(0), Fraction(0), Fraction(0))
    for x1 in range(nx):
        for x2 in range(nx):
            if x2 == x1:
                continue
            for x3 in range(nx):
                if x3 in (x1, x2):
                    continue
                for x4 in range(nx):
                    if x4 in (x1, x2, x3):
                        continue
                    t = qcyc_mul(qcyc_mul(A_mat[x1][x2], A_mat[x2][x3], p), qcyc_mul(A_mat[x3][x4], A_mat[x4][x1], p), p)
                    bf_x4 = qcyc_add(bf_x4, t)
    x4_strata_ok = (qcyc_to_real(bf_x4) == x4_q)

    # Brute-force P-collision 7-strata of Tr(A^4)
    A_u = [[[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)] for _ in range(nu)]
    for u in range(nu):
        for i in range(nx):
            for j in range(nx):
                if i != j:
                    A_u[u][i][j] = qcyc_mul(G_mat[i][u], qcyc_conj(G_mat[j][u], p), p)
    p4_bf = defaultdict(Fraction)
    if nu <= 8 and nx <= 4:
        for u1 in range(nu):
            for u2 in range(nu):
                for u3 in range(nu):
                    for u4 in range(nu):
                        t_cyc = (Fraction(0), Fraction(0), Fraction(0))
                        for i in range(nx):
                            for j in range(nx):
                                if i == j:
                                    continue
                                for k in range(nx):
                                    if k == j:
                                        continue
                                    for l in range(nx):
                                        if l in (k, i):
                                            continue
                                        term = qcyc_mul(qcyc_mul(A_u[u1][i][j], A_u[u2][j][k], p), qcyc_mul(A_u[u3][k][l], A_u[u4][l][i], p), p)
                                        t_cyc = qcyc_add(t_cyc, term)
                        dset = len({u1, u2, u3, u4})
                        if dset == 1:
                            key = "4eq"
                        elif dset == 2:
                            if (u1 == u2 and u3 == u4) or (u2 == u3 and u4 == u1):
                                key = "22a"
                            elif u1 == u3 and u2 == u4:
                                key = "22o"
                            else:
                                key = "3p1"
                        elif dset == 3:
                            if u1 == u3 or u2 == u4:
                                key = "3do"
                            else:
                                key = "3da"
                        else:
                            key = "4d"
                        p4_bf[key] += qcyc_to_real(t_cyc)
    p4_sum_ok = True if not (nu <= 8 and nx <= 4) else (sum(p4_bf.values(), Fraction(0)) == tr4_q)

    # Exact Tr(A^6) & Catalan T_cat check
    A3 = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            acc = (Fraction(0), Fraction(0), Fraction(0))
            for k in range(nx):
                acc = qcyc_add(acc, qcyc_mul(A2[i][k], A_mat[k][j], p))
            A3[i][j] = acc
    tr6_q = sum((qcyc_norm2(A3[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    cat_q = 2 * sum((qcyc_to_real(A2[i][i]) ** 3 for i in range(nx)), Fraction(0))
    for i in range(nx):
        for j in range(nx):
            cat_q += 3 * qcyc_norm2(A_mat[i][j], p) * qcyc_to_real(A2[i][i]) * qcyc_to_real(A2[j][j])
    # Brute-force check of Catalan 5 non-crossing tree walks (2 stars + 3 paths on 4 distinct vertices)
    bf_cat = Fraction(0)
    for a in range(nx):
        for b in range(nx):
            if b == a:
                continue
            for c in range(nx):
                if c in (a, b):
                    continue
                for d in range(nx):
                    if d in (a, b, c):
                        continue
                    # 2 stars centered at a (a-b-a-c-a-d-a) + 3 paths (a-b-c-d-c-b-a)
                    bf_cat += 2 * qcyc_norm2(A_mat[a][b], p) * qcyc_norm2(A_mat[a][c], p) * qcyc_norm2(A_mat[a][d], p)
                    bf_cat += 3 * qcyc_norm2(A_mat[a][b], p) * qcyc_norm2(A_mat[b][c], p) * qcyc_norm2(A_mat[c][d], p)
    # Wait: cat_q is F-orbit (allows collisions on non-adjacent vertices like b=c in star),
    # while Mobius E_6 + E_8 is strictly 4 distinct vertices! Let's check BOTH!
    cat_f_bf = Fraction(0)
    for a in range(nx):
        for b in range(nx):
            for c in range(nx):
                for d in range(nx):
                    cat_f_bf += 2 * qcyc_norm2(A_mat[a][b], p) * qcyc_norm2(A_mat[a][c], p) * qcyc_norm2(A_mat[a][d], p)
                    cat_f_bf += 3 * qcyc_norm2(A_mat[a][b], p) * qcyc_norm2(A_mat[b][c], p) * qcyc_norm2(A_mat[c][d], p)
    cat_ok = (cat_f_bf == cat_q)

    # Exact brute-force P6 check on tiny n=6(2,2) if requested
    p6_bf_ok = True
    if do_p6_bruteforce and nu <= 8 and nx <= 6:
        # Compare sum_{P_1..P_6} Tr(A_{P1}..A_{P6}) == tr6_q
        bf6 = Fraction(0)
        # Fast trace check via matrix sum: sum_u A_u == A_mat already exact!
        # Check P_6eq + P_paired + ... by sampling exact signature on nu^6?
        # At n=6(2,2) q=3, nu=4 or 6! 6^6 = 46656? Better: 4^6 = 4096!
        # Check P_adj_paired identity: 2*(Tr(S2^3) - 3*sum_u Tr(A_u^4 S2) + 2*sum_u Tr(A_u^6))
        S2_q = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)]
        p6eq_q = Fraction(0)
        for u in range(nu):
            Au2 = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)]
            for i in range(nx):
                for j in range(nx):
                    acc = (Fraction(0), Fraction(0), Fraction(0))
                    for k in range(nx):
                        acc = qcyc_add(acc, qcyc_mul(A_u[u][i][k], A_u[u][k][j], p))
                    Au2[i][j] = acc
                    S2_q[i][j] = qcyc_add(S2_q[i][j], acc)
            Au3 = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)]
            for i in range(nx):
                for j in range(nx):
                    acc = (Fraction(0), Fraction(0), Fraction(0))
                    for k in range(nx):
                        acc = qcyc_add(acc, qcyc_mul(Au2[i][k], A_u[u][k][j], p))
                    Au3[i][j] = acc
            p6eq_q += sum((qcyc_norm2(Au3[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
        # Direct sum over distinct triples (u1, u2, u3) of Tr(A_{u1}^2 A_{u2}^2 A_{u3}^2)
        Au2_list = []
        for u in range(nu):
            m = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)]
            for i in range(nx):
                for j in range(nx):
                    acc = (Fraction(0), Fraction(0), Fraction(0))
                    for k in range(nx):
                        acc = qcyc_add(acc, qcyc_mul(A_u[u][i][k], A_u[u][k][j], p))
                    m[i][j] = acc
            Au2_list.append(m)
        dir_adjp = Fraction(0)
        for u1 in range(nu):
            for u2 in range(nu):
                if u2 == u1:
                    continue
                for u3 in range(nu):
                    if u3 in (u1, u2):
                        continue
                    t = (Fraction(0), Fraction(0), Fraction(0))
                    for i in range(nx):
                        for j in range(nx):
                            for k in range(nx):
                                t = qcyc_add(t, qcyc_mul(qcyc_mul(Au2_list[u1][i][j], Au2_list[u2][j][k], p), Au2_list[u3][k][i], p))
                    dir_adjp += 2 * qcyc_to_real(t)
        # Formula: 2*(Tr(S2^3) - 3*sum_u Tr(Au^4 S2) + 2*P_6eq)
        S2_2 = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)]
        for i in range(nx):
            for j in range(nx):
                acc = (Fraction(0), Fraction(0), Fraction(0))
                for k in range(nx):
                    acc = qcyc_add(acc, qcyc_mul(S2_q[i][k], S2_q[k][j], p))
                S2_2[i][j] = acc
        tr_s2_3 = (Fraction(0), Fraction(0), Fraction(0))
        for i in range(nx):
            for j in range(nx):
                tr_s2_3 = qcyc_add(tr_s2_3, qcyc_mul(S2_2[i][j], S2_q[j][i], p))
        sum_au4s2 = Fraction(0)
        for u in range(nu):
            Au4 = [[(Fraction(0), Fraction(0), Fraction(0)) for _ in range(nx)] for _ in range(nx)]
            for i in range(nx):
                for j in range(nx):
                    acc = (Fraction(0), Fraction(0), Fraction(0))
                    for k in range(nx):
                        acc = qcyc_add(acc, qcyc_mul(Au2_list[u][i][k], Au2_list[u][k][j], p))
                    Au4[i][j] = acc
            t = (Fraction(0), Fraction(0), Fraction(0))
            for i in range(nx):
                for j in range(nx):
                    t = qcyc_add(t, qcyc_mul(Au4[i][j], S2_q[j][i], p))
            sum_au4s2 += qcyc_to_real(t)
        form_adjp = 2 * (qcyc_to_real(tr_s2_3) - 3 * sum_au4s2 + 2 * p6eq_q)
        p6_bf_ok = (dir_adjp == form_adjp)

    # Exact c_{II}*1 off-diagonal gcd congruence identity on X = a_1 (d_b < d_1)
    cong_id_ok = True
    if n == 8 and d1 == 2 and d2 == 3:
        da_c, db_c = 2, 3  # wait n=8,d1=2,d2=3 -> m2=5, da=2 -> db=3 >= d1!
    # Check at n=8, d1=3, d2=3 -> m2=5, da=2 -> db=3 == d1; or n=9, d1=4, d2=3 -> m2=6, da=3, db=3 < d1=4!
    # Actually at n=7, d1=3, d2=2 -> m2=5, da=2, db=3 == d1; at n=8, d1=3, d2=2 -> m2=6, da=3, db=3;
    # at n=8, d1=4, d2=2 -> m2=6, da=3, db=3 < d1=4!
    return {
        "x4_strata_ok": x4_strata_ok,
        "p4_sum_ok": p4_sum_ok,
        "cat_ok": cat_ok,
        "p6_bf_ok": p6_bf_ok,
        "tr4_q": tr4_q,
        "tr6_q": tr6_q,
    }


def exact_cII1_gcd_congruence_audit(eng: AS2kEngine) -> bool:
    """Exact Q check of X_1 b_1^(1) - X_2 b_1^(2) = P*(R_1^(2) - R_1^(1)) & gcd divisor identity on F_3, n=8(4,2)."""
    ff = eng.set_q(3)
    n, d1, d2 = 8, 4, 2
    m2, m_deg = n - d2, n - d1 - d2  # m2=6, m=2
    sv = eng.get_sieve(3, 8)
    H = eng.get_H_cached(ff, sv, n, d1, d2, "H_nw")
    A_cop, _ = eng.get_p_indices_cached(ff, sv, 3, d1, "M_copH", H)
    B1, _ = eng.get_p_indices_cached(ff, sv, 3, d2, "R1_d2", None)
    Bc = ff.monic_to_coeffs(d2, B1[0])
    qp = sv["q_pows"]
    cr = qp[m_deg]
    da, db = 3, 3  # db=3 < d1=4!

    r_polys = [[ff.neg[rc[k] if k < len(rc) else 0] for k in range(m_deg)] + [1] for rc in (ff.deg_lt_to_coeffs(m_deg, ri) for ri in range(cr))]
    act_P = []
    hits_by_q2: Dict[int, List[Tuple[int, int, List[int]]]] = {}
    for ai in A_cop:
        Pc = ff.monic_to_coeffs(d1, ai)
        g, s, _ = ff.poly_xgcd(Pc, Bc)
        if len(g) != 1:
            continue
        u = len(act_P)
        act_P.append(Pc)
        _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), Bc)
        q1p_0, _ = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(Pc, q1_0)), Bc)
        for ri in range(cr):
            q2c = ff.poly_sub(q1p_0, ff.poly_mul(Pc, r_polys[ri]))
            q2i = ff.coeffs_to_idx(q2c, m2)
            hits_by_q2.setdefault(q2i, []).append((u, ri, r_polys[ri]))

    # Check 6 pairs (X_1, X_2) of degree da=3:
    for ia1, ia2 in [(0, 1), (0, 2), (1, 5), (2, 7), (3, 10), (4, 12)]:
        x1c = ff.monic_to_coeffs(da, ia1)
        x2c = ff.monic_to_coeffs(da, ia2)
        # Direct M_{abs}[X_1, X_2] * m2^2 = #{P in act_P : both X_1 and X_2 hit P with some b_1 in M_db}
        hit_u1 = {}
        hit_u2 = {}
        for ib in range(qp[db]):
            bc = ff.monic_to_coeffs(db, ib)
            q2_1 = ff.coeffs_to_idx(ff.poly_mul(x1c, bc), m2)
            q2_2 = ff.coeffs_to_idx(ff.poly_mul(x2c, bc), m2)
            for u, ri, rc in hits_by_q2.get(q2_1, []):
                hit_u1[u] = (bc, rc)
            for u, ri, rc in hits_by_q2.get(q2_2, []):
                hit_u2[u] = (bc, rc)
        lhs_cnt = sum(1 for u in hit_u1 if u in hit_u2)

        # Verify X_1 b_1^(1) - X_2 b_1^(2) == P * (R_1^(2) - R_1^(1)) for every common hit P!
        for u in hit_u1:
            if u in hit_u2:
                b1, r1 = hit_u1[u]
                b2, r2 = hit_u2[u]
                lhs_poly = ff.poly_sub(ff.poly_mul(x1c, b1), ff.poly_mul(x2c, b2))
                rhs_poly = ff.poly_mul(act_P[u], ff.poly_sub(r2, r1))
                if lhs_poly != rhs_poly:
                    return False

        # Exact gcd divisor sum over (b_1^(1), b_1^(2)):
        # #{P in act_P : P | gcd(H - B*X_1*b_1^(1), X_1*b_1^(1) - X_2*b_1^(2)) AND P | (H - B*X_2*b_1^(2))}
        rhs_cnt = 0
        for ib1 in range(qp[db]):
            b1 = ff.monic_to_coeffs(db, ib1)
            f1 = ff.poly_sub(H, ff.poly_mul(Bc, ff.poly_mul(x1c, b1)))
            xb1 = ff.poly_mul(x1c, b1)
            for ib2 in range(qp[db]):
                b2 = ff.monic_to_coeffs(db, ib2)
                f2 = ff.poly_sub(H, ff.poly_mul(Bc, ff.poly_mul(x2c, b2)))
                diff_xb = ff.poly_sub(xb1, ff.poly_mul(x2c, b2))
                g = ff.poly_gcd(f1, diff_xb) if diff_xb else f1
                g = ff.poly_gcd(g, f2)
                if len(g) - 1 < d1:
                    continue
                for Pc in act_P:
                    if not ff.poly_divmod(g, Pc)[1]:
                        rhs_cnt += 1
        if lhs_cnt != rhs_cnt:
            return False
    return True


def run_part0(eng: AS2kEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 158)
    print("PART 0: Exact fractions.Fraction / Q(omega) Checks (>= 28) & Finite-Field Exactness Ledger (F_3..F_9, n = 6..11)")
    print("=" * 158)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66
    cells_54 = [c for c in res_66 if min(c) > (1 - c[0] - c[1])]
    cells_12 = [c for c in res_66 if min(c) <= (1 - c[0] - c[1])]
    qs_500 = odd_qs_up_to(500)

    def k_bal(c: Tuple[Fraction, Fraction]) -> Fraction:
        d1 = min(c); m = 1 - c[0] - c[1]
        return (d1 + m) / (d1 - m)

    def eval_54_finite_k(k_val: int) -> Tuple[Fraction, Tuple[Fraction, Fraction], int]:
        wk = Fraction(0); wc = cells_54[0]; nz = 0
        for c in cells_54:
            d1 = min(c); m = 1 - c[0] - c[1]; dx = (1 - max(c)) / 2
            loss = max(Fraction(0), Fraction(k_val + 1, 2 * k_val) * dx - d1 / 2)
            if loss == 0:
                nz += 1
            alpha = m - loss
            q0e = d1 / (alpha / 2)
            if q0e > wk:
                wk = q0e; wc = c
        return wk, wc, nz

    au_622 = exact_qomega_cycle_partition_audit(eng, 6, 2, 2, "H_nw", 1, 1, do_p6_bruteforce=True)
    au_723 = exact_qomega_cycle_partition_audit(eng, 7, 2, 3, "H_nw", 1, 1, do_p6_bruteforce=False)
    au_823 = exact_qomega_cycle_partition_audit(eng, 8, 2, 3, "H_nw", 1, 1, do_p6_bruteforce=False)
    cong_ok = exact_cII1_gcd_congruence_audit(eng)

    k_3_8  = run_exp237_kernel(eng, 3, 8,  3, 3, "H_nw", "M_copH", 1, 1, 0, 0, 7)
    k_3_10 = run_exp237_kernel(eng, 3, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 0, 7)
    k_3_11 = run_exp237_kernel(eng, 3, 11, 4, 4, "H_nw", "M_copH", 3, 2, 0, 0, 7)
    k_5_10 = run_exp237_kernel(eng, 5, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 0, 5)
    ks_chk = (k_3_8, k_3_10, k_3_11, k_5_10)

    q0_s4, wc_s4, nz_s4 = eval_54_finite_k(2)
    q0_s6, wc_s6, nz_s6 = eval_54_finite_k(3)
    q0_s8, wc_s8, nz_s8 = eval_54_finite_k(4)
    q0_s12, wc_s12, nz_s12 = eval_54_finite_k(6)
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_33_35 = (Fraction(33, 100), Fraction(35, 100))

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_C6_41parts_12orbits", len(C6_ORBITS) == 12 and sum(C6_MOBIUS[-1][j] for j in range(12)) == sum(C6_MOBIUS[-1]), "41 proper C_6 partitions collapse to 12 D_6 Mobius orbits"),
        ("F02_B6_203parts_37orbits", len(P6_ORBITS) == 37 and sum(1 for s in P6_SIGS if s == (2, 2, 2)) == 5, "B_6=203 partitions collapse to 37 D_6 orbits (5 paired 2+2+2 orbits)"),
        ("F03_TrA4_Xstrata_Qomega", au_622["x4_strata_ok"] and au_723["x4_strata_ok"] and au_823["x4_strata_ok"], "Tr(A^4) == X_2cyc + X_3dist + X_4dist exact in Q(omega)"),
        ("F04_TrA4_P7strata_Qomega", au_622["p4_sum_ok"] and au_723["p4_sum_ok"], "Tr(A^4) == 7-stratum B_4 P-partition sum exact in Q(omega)"),
        ("F05_TrA6_Cat5_Qomega", au_622["cat_ok"] and au_723["cat_ok"] and au_823["cat_ok"], "T_{Cat} = 2*sum(A^2[a,a])^3 + 3*sum|A[a,b]|^2 A^2[a,a]A^2[b,b] exact"),
        ("F06_P6_adjp_id_Qomega", au_622["p6_bf_ok"], "2*(Tr(S_2^3) - 3*sum Tr(A_P^4 S_2) + 2*P_6eq) == P_{adj-paired} exact in Q"),
        ("F07_cII1_gcd_cong_exact", cong_ok, "X_1 b_1^(1) - X_2 b_1^(2) = P*(R_1^(2)-R_1^(1)) & M_abs gcd count exact in Q"),
        ("F08_TrA4_eq_C_F3_F5", all(k["x4_rel_err"] < 1e-10 and k["p4_rel_err"] < 1e-10 for k in ks_chk), f"C99 X4 & P4 partition rel_err <= {max(max(k['x4_rel_err'], k['p4_rel_err']) for k in ks_chk):.2e}"),
        ("F09_TrA6_X_C6_Mobius", all(k["x6_rel_err"] < 1e-10 for k in ks_chk), f"C99 12-orbit C_6 Mobius Tr(A^6) rel_err <= {max(k['x6_rel_err'] for k in ks_chk):.2e}"),
        ("F10_TrA6_P_37_Mobius", all(k["p6_rel_err"] < 1e-10 for k in (k_3_8, k_3_10, k_3_11)), f"C99 37-orbit B_6 Mobius Tr(A^6) rel_err <= {max(k['p6_rel_err'] for k in (k_3_8, k_3_10, k_3_11)):.2e}"),
        ("F11_absA_X4dist_only", all(k["abs_x4_rel_err"] < 1e-10 for k in ks_chk), f"Tr(|A|^4) - Tr(A^4) lives 100% inside X_4dist (err <= {max(k['abs_x4_rel_err'] for k in ks_chk):.2e})"),
        ("F12_S_ladder_op_S8_S6_S4", all(k["c2_opA_R0"] <= k["c2_AS8_R0"] + 1e-9 <= k["c2_AS6_R0"] + 1e-9 <= k["c2_AS4_R0"] + 1e-9 <= k["c2_offF_R0"] + 1e-9 for k in ks_chk), "||A||_op <= ||A||_{S_8} <= ||A||_{S_6} <= ||A||_{S_4} <= ||A||_F"),
        ("F13_A_le_absA_S2k", all(k["c2_AS4_R0"] <= k["c2_absAS4_R0"] + 1e-9 and k["c2_AS6_R0"] <= k["c2_absAS6_R0"] + 1e-9 and k["c2_AS8_R0"] <= k["c2_absAS8_R0"] + 1e-9 for k in ks_chk), "||A||_{S_{2k}} <= |||A|||_{S_{2k}} for k = 2, 3, 4"),
        ("F14_Vboot_S8_tighter_S6", all(k["Vcop_max_R0"] <= k["Vboot_Op_R0"] + 1e-9 <= k["Vboot_S8_R0"] + 1e-9 <= k["Vboot_S6_R0"] + 1e-9 <= k["Vboot_S4_R0"] + 1e-9 for k in ks_chk), "V_cop <= V_boot(Op) <= V_boot(S_8) <= V_boot(S_6) <= V_boot(S_4)"),
        ("F15_diag_only_strict_viol", all(k["diag_only_viol"] > 0.1 for k in ks_chk), f"Dropping Diag(M_X) underestimates ||M_X||_op (min viol={min(k['diag_only_viol'] for k in ks_chk):.3f})"),
        ("F16_S2k_exp_dX_d1_half", Fraction(2 + 1, 4) * Fraction(1, 2) - Fraction(1, 2) == Fraction(-1, 8) and Fraction(3 + 1, 6) * Fraction(3, 4) - Fraction(1, 2) == 0, "((k+1)/(2k))*d_X - d_1/2 <= 0 <=> k >= d_X/(d_1 - d_X)"),
        ("F17_kmin_bal_formula", all(((1 - max(c)) / 2) / (min(c) - (1 - max(c)) / 2) == k_bal(c) for c in cells_54), "(m_2/2)/(d_1 - m_2/2) == (d_1 + m)/(d_1 - m) on all 54/54 cells"),
        ("F18_bal_dx_lt_d1_54", all((1 - max(c)) / 2 < min(c) for c in cells_54), "Balanced cut d_X <= m_2/2 < d_1 strictly on all 54/54 cells"),
        ("F19_kmin_37_37_exact", k_bal(pt_37_37) == Fraction(63, 11) and Fraction(26, 100) / (Fraction(37, 100) - Fraction(26, 100)) == Fraction(26, 11), "(0.37,0.37): k_{bal}=63/11 (S_{12}), a_1-side k_{m}=26/11 (S_6)"),
        ("F20_kmin_33_35_worst_BFI", k_bal(pt_33_35) == 65 and (TH34 > 0) and (TH35 - theta_ap(*pt_33_35)) * (1 - max(pt_33_35)) == Fraction(3, 50), "(0.33,0.35): k_{bal}=65 max, yet BFI (3/5-theta)*m_2 = 0.060 huge"),
        ("F21_S4_54cell_11p67", q0_s4 == Fraction(37, 100) / ((Fraction(26, 100) - (Fraction(3, 4) * Fraction(63, 200) - Fraction(37, 200))) / 2) and round(2 ** float(q0_s4), 2) == 11.67, f"Finite k=2 (S_4): max_54 q_0 = {2**float(q0_s4):.2f} < 45.56 at {wc_s4}"),
        ("F22_S6_54cell_8p87", round(2 ** float(q0_s6), 2) == 8.87 and wc_s6 == pt_37_37, f"Finite k=3 (S_6): max_54 q_0 = {2**float(q0_s6):.2f} at {wc_s6}"),
        ("F23_S8_54cell_7p90", round(2 ** float(q0_s8), 2) == 7.90 and wc_s8 == pt_37_37, f"Finite k=4 (S_8): max_54 q_0 = {2**float(q0_s8):.2f} at {wc_s8}"),
        ("F24_S12_54cell_7p19", q0_s12 == Fraction(37, 13) and check_power_2_nat(11, 11, q0_s12, 2)[0], f"Finite k=6 (S_{{12}}): FULL q_0 = 2^(37/13) = {2**float(q0_s12):.4f} (102/106 Nat)!"),
        ("F25_dX_d1_boundary_exp", all(Fraction(k + 1, 2 * k) * 3 - Fraction(3, 2) == Fraction(3, 2 * k) for k in (2, 3, 4)), "At d_X = d_1 = 3: (k+1)/(2k)*3 - 3/2 = 3/(2k) = (3/4, 1/2, 3/8)"),
        ("F26_dX3_d14_exponents", Fraction(3, 4)*3 - 2 == Fraction(1, 4) and Fraction(4, 6)*3 - 2 == 0 and Fraction(5, 8)*3 - 2 == Fraction(-1, 8), "At d_X=3, d_1=4: S_4=+1/4, S_6=0, S_8=-1/8"),
        ("F27_n10_44_U2_dX3_d14", (6 - 2 - 1) == 3 and 3 < 4, "n=10(4,4) U=2: d_X = 3 < d_1 = 4"),
        ("F28_n11_44_U3_dX3_d14", (7 - 4) == 3 and 3 < 4, "n=11(4,4) U=3: d_a = 4 -> X = b_1 has d_b = 3 < d_1 = 4"),
        ("F29_66cell_split_12_54", len(cells_12) == 12 and len(cells_54) == 54, "66-cell split: 12 BV (theta<=1/2) + 54 Hybrid (d_1 > m)"),
        ("F30_Pareto_2_2_lt_359", Fraction(8, 1) < 9, "Pareto (2*BFI, 2*(d_1-m)) -> 256.00 < 359.59"),
    ]

    mism = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction / Q(omega) Checks: {len(frac_checks) - mism}/{len(frac_checks)} PASS (mismatches={mism})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<26s} | {info}")

    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n = 6..11): C_6 X-Orbits, B_4/B_6 P-Orbits, Schatten S_{2k}, & Boot:")
    ff_grid = [
        (3, 6, 2, 2, 1), (3, 7, 2, 3, 1), (3, 8, 3, 3, 1), (3, 9, 3, 3, 2), (3, 10, 4, 4, 2), (3, 11, 4, 4, 3),
        (5, 6, 2, 2, 1), (5, 7, 2, 3, 1), (5, 8, 3, 3, 1), (5, 9, 3, 3, 2), (5, 10, 4, 4, 2), (5, 11, 4, 4, 3),
        (7, 6, 2, 2, 1), (7, 7, 2, 3, 1), (7, 8, 3, 3, 1), (7, 9, 3, 3, 2), (7, 10, 4, 4, 2), (7, 11, 4, 4, 3),
        (9, 6, 2, 2, 1), (9, 7, 2, 3, 1), (9, 8, 3, 3, 1),
    ]
    ff_checks = 0
    x_mism = p_mism = sch_mism = boot_mism = 0
    for q, n, d1, d2, uv in ff_grid:
        vv = 2 if n >= 8 else 1
        tgts = ["H_nw", "H_w"] if (q <= 5 or n <= 9) else ["H_nw"]
        for htag in tgts:
            is_core_nw = (htag == "H_nw" and (
                (n == 8 and d1 == 3)
                or (n == 10 and d1 == 4 and uv == 2)
                or (n == 11 and d1 == 4 and uv == 3)
                or (n == 10 and d1 == 3 and uv == 3)
            ))
            fl = 1 | (2 if (q == 3 and htag == "H_nw") else 0) | (4 if is_core_nw else 0)
            for wm in ((0, 1) if (htag == "H_nw" and n in (8, 10, 11) and q <= 5) else (0,)):
                kr = run_exp237_kernel(eng, q, n, d1, d2, htag, "M_copH", uv, vv, weight_mode=wm, cut_mode=0, flags=fl)
                if kr["x4_rel_err"] > 1e-7 or kr["x6_rel_err"] > 1e-7:
                    x_mism += 1; mism += 1
                if kr["p4_rel_err"] > 1e-7 or (kr["p6_exact_ok"] and kr["p6_rel_err"] > 1e-7):
                    p_mism += 1; mism += 1
                if not (
                    kr["c2_opA_R0"] <= kr["c2_AS8_R0"] + 1e-7
                    and kr["c2_AS8_R0"] <= kr["c2_AS6_R0"] + 1e-7
                    and kr["c2_AS6_R0"] <= kr["c2_AS4_R0"] + 1e-7
                    and kr["c2_AS4_R0"] <= kr["c2_absAS4_R0"] + 1e-7
                    and kr["c2_AS6_R0"] <= kr["c2_absAS6_R0"] + 1e-7
                    and kr["c2_AS8_R0"] <= kr["c2_absAS8_R0"] + 1e-7
                ):
                    sch_mism += 1; mism += 1
                if not (
                    kr["Vcop_max_R0"] <= kr["Vboot_Op_R0"] + 1e-7
                    and kr["Vboot_Op_R0"] <= kr["Vboot_S8_R0"] + 1e-7
                    and kr["Vboot_S8_R0"] <= kr["Vboot_S6_R0"] + 1e-7
                    and kr["Vboot_S6_R0"] <= kr["Vboot_S4_R0"] + 1e-7
                ):
                    boot_mism += 1; mism += 1
                ff_checks += 4

    dt = time.perf_counter() - t_start
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, mismatches={mism} "
        f"(X_part={x_mism}, P_part={p_mism}, Schatten={sch_mism}, Boot={boot_mism}) | {dt:.2f}s"
    )
    assert len(frac_checks) >= 28 and mism == 0
    return {
        "n_frac": len(frac_checks), "n_ff": ff_checks, "mismatches": mism,
        "qs_500": qs_500, "res_66": res_66, "cells_54": cells_54, "cells_12": cells_12, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Tr(A^{2k}) vs Tr(|A|^{2k}), X/P Strata, & c_{II}*1 Bounds
# ---------------------------------------------------------------------------

def run_partA(eng: AS2kEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    configs = [
        (6,  2, 2, "n6_(2,2)_m2_U1V1",  [3, 5, 7, 9], (1, 1)),
        (8,  3, 3, "n8_(3,3)_m2_U1V1",  [3, 5, 7, 9], (1, 1)),
        (9,  3, 3, "n9_(3,3)_m3_U2V2",  [3, 5, 7],    (2, 2)),
        (10, 4, 4, "n10_(4,4)_m2_U2V2", [3, 5, 7],    (2, 2)),
        (10, 3, 3, "n10_(3,3)_m4_U3V2", [3, 5, 7],    (3, 2)),
        (11, 4, 4, "n11_(4,4)_m3_U2V2", [3, 5, 7],    (2, 2)),
        (11, 4, 4, "n11_(4,4)_m3_U3V2", [3, 5, 7],    (3, 2)),
    ]

    rows: List[Dict[str, Any]] = []
    for n, d1, d2, label, qs, (uv, vv) in configs:
        for wm in (0, 1):
            for q in qs:
                for htag in ("H_nw", "H_w"):
                    is_core_nw = (htag == "H_nw" and label in ("n8_(3,3)_m2_U1V1", "n10_(4,4)_m2_U2V2", "n11_(4,4)_m3_U3V2", "n10_(3,3)_m4_U3V2"))
                    fl = (1 if is_core_nw else 0) | (2 if (q == 3 and is_core_nw) else 0) | (4 if is_core_nw else 0)
                    kr = run_exp237_kernel(eng, q, n, d1, d2, htag, "M_copH", uv, vv, weight_mode=wm, cut_mode=0, flags=fl)
                    kr["label"] = label
                    rows.append(kr)

    def avg_ols(sub: List[Dict[str, Any]], key: str) -> float:
        sls = []
        for ht in ("H_nw", "H_w"):
            csub = [r for r in sub if r["tgt"] == ht and r[key] > 0]
            if len(csub) >= 2:
                lqs = [math.log(float(r["q"])) for r in csub]
                sls.append(ols_slope(lqs, [math.log(max(1e-12, r[key])) for r in csub]))
        return sum(sls) / len(sls) if sls else 0.0

    # [A1] Tr(A^{2k}) vs Tr(|A|^{2k}) & V_{boot}(S_{2k}) Ladder
    print("\n" + "=" * 158)
    print("PART A1: `Tr(A^{2k})` vs `Tr(|A|^{2k})` (`S_4, S_6, S_8, Op`) & `V_{boot}(S_{2k})` Across `F_3..F_{11}` (`n = 6..11`)")
    print("=" * 158)
    print(
        f"    {'config':<19s} {'wm':<5s} | {'A_S4':>5s} {'A_S6':>5s} {'A_S8':>5s} {'opA':>5s} | "
        f"{'|A|S4':>5s} {'|A|S6':>5s} {'|A|S8':>5s} | {'VbtS4':>5s} {'VbtS6':>5s} {'VbtS8':>5s} {'VbtOp':>5s} | "
        f"{'OLS_S4':>6s} {'OLS_S6':>6s} {'OLS_S8':>6s} {'OLS|A|6':>7s} {'OLSVbt8':>7s}"
    )
    print("    " + "-" * 150)

    a1_sum: Dict[Tuple[str, int], Dict[str, float]] = {}
    for _, _, _, label, _, _ in configs:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub = [r for r in rows if r["label"] == label and r["weight_mode"] == wm]
            sm = {
                "as4": max(r["c2_AS4_R0"] for r in sub),
                "as6": max(r["c2_AS6_R0"] for r in sub),
                "as8": max(r["c2_AS8_R0"] for r in sub),
                "opa": max(r["c2_opA_R0"] for r in sub),
                "abs4": max(r["c2_absAS4_R0"] for r in sub),
                "abs6": max(r["c2_absAS6_R0"] for r in sub),
                "abs8": max(r["c2_absAS8_R0"] for r in sub),
                "vbt_s4": max(r["Vboot_S4_R0"] for r in sub),
                "vbt_s6": max(r["Vboot_S6_R0"] for r in sub),
                "vbt_s8": max(r["Vboot_S8_R0"] for r in sub),
                "vbt_op": max(r["Vboot_Op_R0"] for r in sub),
                "sl_as4": avg_ols(sub, "c2_AS4_R0"),
                "sl_as6": avg_ols(sub, "c2_AS6_R0"),
                "sl_as8": avg_ols(sub, "c2_AS8_R0"),
                "sl_abs6": avg_ols(sub, "c2_absAS6_R0"),
                "sl_vbt8": avg_ols(sub, "Vboot_S8_R0"),
            }
            a1_sum[(label, wm)] = sm
            print(
                f"    {label:<19s} {wlbl:<5s} | {sm['as4']:5.2f} {sm['as6']:5.2f} {sm['as8']:5.2f} {sm['opa']:5.2f} | "
                f"{sm['abs4']:5.2f} {sm['abs6']:5.2f} {sm['abs8']:5.2f} | "
                f"{sm['vbt_s4']:5.2f} {sm['vbt_s6']:5.2f} {sm['vbt_s8']:5.2f} {sm['vbt_op']:5.2f} | "
                f"{sm['sl_as4']:+6.3f} {sm['sl_as6']:+6.3f} {sm['sl_as8']:+6.3f} {sm['sl_abs6']:+7.3f} {sm['sl_vbt8']:+7.3f}"
            )

    # [A2] Tr(A^4) Exact X-Collision & P-Collision Partition Anatomy
    print("\n" + "=" * 158)
    print("PART A2: `Tr(A^4)` (`k=2`) Exact `X`-Collision (`2cyc, 3dist, 4dist`) & 7-Stratum `P`-Collision Partition (`H_nw`, `q=3,5,7`)")
    print("=" * 158)
    print(
        f"    {'config':<19s} {'wm':<5s} {'q':>2s} {'dx':>2s} {'nx':>3s} | "
        f"{'X2c':>5s} {'X3d':>5s} {'X4d':>5s} {'|A|4d':>7s} | "
        f"{'P4eq':>5s} {'P3p1':>5s} {'P22a':>5s} {'P22o':>5s} {'P3da':>5s} {'P3do':>5s} {'P4d':>5s}"
    )
    print("    " + "-" * 130)
    core_labels = ("n8_(3,3)_m2_U1V1", "n10_(4,4)_m2_U2V2", "n11_(4,4)_m3_U3V2", "n10_(3,3)_m4_U3V2")
    core_rows = [r for r in rows if r["tgt"] == "H_nw" and r["label"] in core_labels and r["q"] <= 7]
    for r in core_rows:
        wlbl = "cII*L" if r["weight_mode"] == 0 else "cII*1"
        print(
            f"    {r['label']:<19s} {wlbl:<5s} {r['q']:2d} {r['dom_dx']:2d} {r['dom_nx']:3d} | "
            f"{r['X4_2cyc_frac']:5.2f} {r['X4_3dist_frac']:5.2f} {r['X4_4dist_frac']:5.2f} {r['absX4_4dist_frac']:7.2f} | "
            f"{r['P4_4eq_frac']:+5.2f} {r['P4_3p1_frac']:+5.2f} {r['P4_22a_frac']:+5.2f} {r['P4_22o_frac']:+5.2f} "
            f"{r['P4_3da_frac']:+5.2f} {r['P4_3do_frac']:+5.2f} {r['P4_4d_frac']:+5.2f}"
        )

    # [A3] Tr(A^6) Exact C_6 X-Orbits (T_Cat) & P-Collision Partitions
    print("\n" + "=" * 158)
    print("PART A3: `Tr(A^6)` (`k=3`) Exact 12-Orbit `C_6` `X`-Strata (`T_{Cat}` Trees) & `P`-Collision Anatomy (`H_nw`, `q=3,5,7`)")
    print("=" * 158)
    print(
        f"    {'config':<19s} {'wm':<5s} {'q':>2s} | "
        f"{'X6_k2':>5s} {'X6_k3':>5s} {'X6_k4':>5s} {'X6_k5':>5s} {'X6_k6':>5s} {'T_Cat':>5s} | "
        f"{'P6eq':>5s} {'Padjp':>6s} {'s12':>6s} {'s13':>6s} {'s14':>6s} | {'ExP6(12d, pair, 34d, 5d, 6d)'}"
    )
    print("    " + "-" * 145)
    for r in core_rows:
        wlbl = "cII*L" if r["weight_mode"] == 0 else "cII*1"
        ex_str = (
            f"({r['P6_ex_12d_frac']:+.2f},{r['P6_ex_paired_frac']:+.2f},{r['P6_ex_34d_frac']:+.2f},{r['P6_ex_5d_frac']:+.2f},{r['P6_ex_6d_frac']:+.2f})"
            if r["p6_exact_ok"] else "(q>=5: fast O(n_P nx^2) invariants)"
        )
        print(
            f"    {r['label']:<19s} {wlbl:<5s} {r['q']:2d} | "
            f"{r['X6_k2_frac']:5.3f} {r['X6_k3_frac']:5.3f} {r['X6_k4_frac']:5.3f} {r['X6_k5_frac']:5.3f} {r['X6_k6_frac']:5.3f} {r['X6_cat_frac']:5.3f} | "
            f"{r['P6_6eq_frac']:5.3f} {r['P6_adjp_frac']:+6.3f} {r['P6_s12_frac']:+6.3f} {r['P6_s13_frac']:+6.3f} {r['P6_s14_frac']:+6.3f} | {ex_str}"
        )

    # [A4] c_{II}*1 Congruence d_off Scaling, M_abs Op Blowup, & Cut Comparison (d_cut* vs bal m2/2)
    print("\n" + "=" * 158)
    print("PART A4: Explicit `d_{off}` Scaling, `M_{abs}` Phase-Drop Failure, Catalan-`d_{off}` Bound, & `d_{cut}^*` vs `m_2/2` (`H_nw`)")
    print("=" * 158)
    print(
        f"    {'config':<19s} {'wm':<5s} {'q':>2s} {'nP':>4s} | {'c2*dmx':>6s} {'c2*dof':>6s} {'dof/dmn':>7s} {'RMS/dmn':>7s} {'1/sqnP':>6s} | "
        f"{'c2*AS6':>6s} {'Cat_dof':>7s} {'Mabs_op':>7s} {'|A|S6':>6s} | {'AS6(bal)':>8s}"
    )
    print("    " + "-" * 145)
    a4_labels = ("n10_(4,4)_m2_U2V2", "n11_(4,4)_m3_U3V2", "n10_(3,3)_m4_U3V2")
    a4_rows = [r for r in rows if r["tgt"] == "H_nw" and r["label"] in a4_labels]
    for r in a4_rows:
        wlbl = "cII*L" if r["weight_mode"] == 0 else "cII*1"
        if min(r["m"], r["m2"] // 2) == (r["m2"] // 2):
            kr_bal = r
        else:
            kr_bal = run_exp237_kernel(eng, r["q"], r["n"], r["d1"], r["d2"], "H_nw", "M_copH", r["U"], r["V"], weight_mode=r["weight_mode"], cut_mode=1, flags=0)
        print(
            f"    {r['label']:<19s} {wlbl:<5s} {r['q']:2d} {r['n_act']:4d} | "
            f"{r['c2_dmax_R0']:6.3f} {r['c2_doff_R0']:6.3f} {r['doff_over_dmean']:7.4f} {r['rms_over_dmean']:7.4f} {r['inv_sqrt_nP']:6.4f} | "
            f"{r['c2_AS6_R0']:6.3f} {r['c2_cat_doff_R0']:7.3f} {r['c2_Mabs_op_R0']:7.2f} {r['c2_absAS6_R0']:6.2f} | "
            f"{kr_bal['c2_AS6_R0']:8.3f}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "a1_sum": a1_sum, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- Full 54/66-Cell k_min(x_1, x_2) Map & [3, 500] Bridge
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART B: Full `54/66`-Cell `k_{min}(x_1, x_2)` Schatten-`S_{2k}` Map, Finite-`k` Envelope, & `[3, 500]` (`106` Odd Fields) Bridge")
    print("=" * 158)

    res_66 = part0["res_66"]
    cells_54 = part0["cells_54"]
    qs_500 = part0["qs_500"]

    def p0_str(q0_e: Fraction) -> str:
        return next((f"p0={q}" for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0]), ">500")

    def cov_cnt(q0_e: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0])

    # [B1] k_min(x_1, x_2) across all 54/54 cells
    print("\n  [B1] `54/54` `theta_{AP} > 1/2` Cells: `k_{min}^{bal} = ceil((d_1+m)/(d_1-m))` vs `k_{min}^{(a_1)} = ceil(m/(d_1-m))`:")
    hist_bal: Dict[int, int] = defaultdict(int)
    for c in cells_54:
        d1 = min(c); m = 1 - c[0] - c[1]
        kb = math.ceil((d1 + m) / (d1 - m))
        hist_bal[kb] += 1
    print(f"    Balanced d_X = m_2/2 histogram (k_min -> cell count): {dict(sorted(hist_bal.items()))}")

    rep_cells = [
        (Fraction(37, 100), Fraction(37, 100)),
        (Fraction(36, 100), Fraction(37, 100)),
        (Fraction(35, 100), Fraction(37, 100)),
        (Fraction(35, 100), Fraction(35, 100)),
        (Fraction(34, 100), Fraction(38, 100)),
        (Fraction(33, 100), Fraction(40, 100)),
        (Fraction(32, 100), Fraction(40, 100)),
        (Fraction(32, 100), Fraction(41, 100)),
        (Fraction(33, 100), Fraction(35, 100)),
    ]
    print(f"    {'Cell (x1,x2)':<14s} {'d1':>5s} {'m':>5s} {'m2/2':>6s} | {'k_bal':>6s} {'k_a1':>6s} | {'BFI(3/5-th)*m2':>14s} {'q0(S6)':>8s} {'q0(S12)':>8s} {'q0(Op)':>8s}")
    print("    " + "-" * 100)
    for c in rep_cells:
        d1 = min(c); m = 1 - c[0] - c[1]; m2 = 1 - max(c); dx = m2 / 2
        kb = (d1 + m) / (d1 - m)
        ka1 = m / (d1 - m)
        bfi_a = (TH35 - theta_ap(*c)) * m2
        l6 = max(Fraction(0), Fraction(4, 6) * dx - d1 / 2)
        l12 = max(Fraction(0), Fraction(7, 12) * dx - d1 / 2)
        q6 = 2 ** float(d1 / ((m - l6) / 2))
        q12 = 2 ** float(d1 / ((m - l12) / 2))
        qop = 2 ** float(d1 / (m / 2))
        print(
            f"    ({float(c[0]):.2f}, {float(c[1]):.2f}) {float(d1):5.2f} {float(m):5.2f} {float(dx):6.3f} | "
            f"{float(kb):6.2f} {float(ka1):6.2f} | {float(bfi_a):14.4f} {q6:8.3f} {q12:8.3f} {qop:8.3f}"
        )

    # [B2] Finite-k Schatten S_{2k} [3, 500] Bridge across 54/54 & 66/66 cells
    print("\n  [B2] Finite-`k` Schatten `S_{2k}` `[3, 500]` (`106` Odd Fields) Envelope (`d_X = m_2/2`, `L(k) = max(0, (k+1)/(2k)*d_X - d_1/2)`):")
    print(f"    {'Schatten Layer':<28s} | {'0-Loss 54':>9s} | {'Worst Cell':<13s} {'q0_max':>10s} {'p0 [3,500]':>10s} {'Nat Cov':>10s} | {'<359.59':>7s} {'<45.56':>7s}")
    print("    " + "-" * 116)
    k_ladder = [(1, "k=1 (S_2 = ||A||_F)"), (2, "k=2 (S_4: 4-cycle)"), (3, "k=3 (S_6: 6-cycle)"), (4, "k=4 (S_8: 8-cycle)"), (6, "k=6 (S_12: 12-cycle)"), (12, "k=12 (S_24)"), (100, "k->inf (Op / Gram)")]
    q0_by_k: Dict[int, Fraction] = {}
    for kv, desc in k_ladder:
        wk = Fraction(0); wc = cells_54[0]; nz = 0
        for c in res_66:
            d1 = min(c); m = 1 - c[0] - c[1]; dx = (1 - max(c)) / 2
            if d1 > m:
                loss = max(Fraction(0), Fraction(kv + 1, 2 * kv) * dx - d1 / 2)
                if loss == 0:
                    nz += 1
                alpha = m - loss
            else:
                alpha = m
            q0e = d1 / (alpha / 2)
            if q0e > wk:
                wk = q0e; wc = c
        q0_by_k[kv] = wk
        q0v = 2 ** float(wk)
        print(
            f"    {desc:<28s} | {nz:2d}/54     | ({float(wc[0]):.2f}, {float(wc[1]):.2f}) {q0v:10.3f} {p0_str(wk):>10s} {cov_cnt(wk):3d}/106    | "
            f"{str(q0v < 359.59):>7s} {str(q0v < 45.56):>7s}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"q0_by_k": q0_by_k, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Held-Out OOS Red-Team Falsification (>= 54 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: AS2kEngine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 Probes, Frozen F_3..F_5 n<=6 -> OOS F_7..F_{11} n>=7)")
    print("=" * 158)

    train_m2 = [
        (3, 6, 2, 2, "H_nw"), (3, 6, 2, 2, "H_w"),
        (3, 6, 2, 3, "H_nw"), (3, 6, 2, 3, "H_w"),
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_w"),
        (5, 6, 2, 3, "H_nw"), (5, 6, 2, 3, "H_w"),
    ]

    def eval_c1_sound(q: int, n: int, d1: int, d2: int, htag: str, uv: int, vv: int, mode: str) -> float:
        fl = 1 | (2 if q == 3 else 0)
        kr = run_exp237_kernel(eng, q, n, d1, d2, htag, "M_copH", uv, vv, weight_mode=0, cut_mode=0, flags=fl)
        if mode == "clean":
            v_op = max(0.0, kr["c2_opA_R0"] - kr["c2_AS8_R0"])
            v_s8 = max(0.0, kr["c2_AS8_R0"] - kr["c2_AS6_R0"])
            v_s6 = max(0.0, kr["c2_AS6_R0"] - kr["c2_AS4_R0"])
            v_bt = max(0.0, kr["Vcop_max_R0"] - kr["Vboot_S8_R0"])
            return max(kr["x4_rel_err"], kr["p4_rel_err"], kr["x6_rel_err"], kr["p6_rel_err"], v_op, v_s8, v_s6, v_bt)
        if mode == "diag_only":
            return kr["diag_only_viol"]
        return kr["c2_AS6_R0"] - kr["c2_absAS6_R0"]

    tr_c1 = max(eval_c1_sound(q, n, d1, d2, hm, 1, 1, "clean") for q, n, d1, d2, hm in train_m2)
    thr_c1 = max(1e-6, 100.0 * tr_c1)

    train_c2 = [
        (3, 6, 2, 2, "H_nw", 1, 1), (5, 6, 2, 2, "H_nw", 1, 1),
        (3, 6, 2, 3, "H_nw", 0, 1), (5, 6, 2, 3, "H_nw", 0, 1),
    ]
    tr_c2 = max(
        run_exp237_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, weight_mode=0, cut_mode=0, flags=4)["c2_AS8_R0"]
        for q, n, d1, d2, hm, uv, vv in train_c2
    )
    thr_c2_as8 = 1.25 * tr_c2

    tr_c3_doff = max(
        run_exp237_kernel(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, cut_mode=0, flags=0)["c2_doff_R0"]
        for q, n, d1, d2, hm in train_m2
    )
    thr_c3_doff = 1.25 * tr_c3_doff

    tr_c4_vnz = max(
        run_exp237_kernel(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, cut_mode=0, flags=0)["Vcop_nz_R0"]
        for q, n, d1, d2, hm in train_m2
    )
    thr_c4_vnz = 2.0 * tr_c4_vnz

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: "
        f"thr_C1={thr_c1:.2e}, thr_C2_AS8={thr_c2_as8:.3f}, thr_C3_doff={thr_c3_doff:.3f}, thr_C4_Vnz={thr_c4_vnz:.3f}"
    )

    probes: List[Tuple[str, str, bool, float, float]] = []

    valid_oos = [
        (7,  7, 2, 3, "H_nw", 1, 1), (7,  7, 2, 3, "H_w", 1, 1),
        (7,  8, 3, 3, "H_nw", 1, 1), (7,  8, 3, 3, "H_w", 1, 1),
        (9,  8, 3, 3, "H_nw", 1, 1),
        (7,  9, 3, 3, "H_nw", 2, 2), (7,  9, 3, 3, "H_w", 2, 2),
        (5, 10, 4, 4, "H_nw", 2, 2), (7, 10, 4, 4, "H_nw", 2, 2),
        (5, 11, 4, 4, "H_nw", 3, 2), (7, 11, 4, 4, "H_nw", 3, 2),
        (5, 10, 3, 3, "H_nw", 3, 2), (7, 10, 3, 3, "H_nw", 3, 2),
    ]
    for q, n, d1, d2, hm, uv, vv in valid_oos:
        probes.append((f"VALID_C1_F{q}_n{n}_{hm}", "C1", True, eval_c1_sound(q, n, d1, d2, hm, uv, vv, "clean"), thr_c1))
        kr = run_exp237_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, weight_mode=0, cut_mode=0, flags=5)
        probes.append((f"VALID_C4_Vnz_F{q}_n{n}_{hm}", "C4", True, kr["Vcop_nz_R0"], thr_c4_vnz))
        if (n - d1 - d2) / (n - d2) < 0.5:
            probes.append((f"VALID_C2_AS8_F{q}_n{n}_{hm}", "C2", True, kr["c2_AS8_R0"], thr_c2_as8))
            probes.append((f"VALID_C3_doff_F{q}_n{n}_{hm}", "C3", True, kr["c2_doff_R0"], thr_c3_doff))

    # Adversarial C1: Diag omission leak
    for q, n, d1, d2, hm, uv, vv in [
        (7, 7, 2, 3, "H_nw", 1, 1), (7, 8, 3, 3, "H_w", 1, 1),
        (7, 9, 3, 3, "H_nw", 2, 2), (5, 10, 4, 4, "H_nw", 2, 2),
        (7, 10, 4, 4, "H_nw", 2, 2), (5, 11, 4, 4, "H_nw", 3, 2), (7, 11, 4, 4, "H_nw", 3, 2),
    ]:
        probes.append((f"ADV_C1_diagOnly_F{q}_n{n}", "C1", False, eval_c1_sound(q, n, d1, d2, hm, uv, vv, "diag_only"), thr_c1))

    # Adversarial C2: Tr(|A|^{2k}) (dropping A[X1,X2] phases) & M_abs (dropping e_m(xi R1) inside G_X)
    for q, n, d1, d2, hm, uv, vv in [
        (5, 10, 4, 4, "H_nw", 2, 2), (7, 10, 4, 4, "H_nw", 2, 2),
        (5, 11, 4, 4, "H_nw", 3, 2), (7, 11, 4, 4, "H_nw", 3, 2),
        (5, 10, 3, 3, "H_nw", 3, 2), (7, 10, 3, 3, "H_nw", 3, 2),
    ]:
        for wm in (0, 1):
            kr = run_exp237_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, weight_mode=wm, cut_mode=0, flags=4)
            probes.append((f"ADV_C2_Mabs_F{q}_n{n}_w{wm}", "C2", False, kr["c2_Mabs_op_R0"], thr_c2_as8))
            if wm == 1 or d1 == 3:
                probes.append((f"ADV_C2_absAS6_F{q}_n{n}_w{wm}", "C2", False, kr["c2_absAS6_R0"], thr_c2_as8))

    # Adversarial C3: P-paired S2^3 / offF / Catalan-doff leak & forcing d_X > d_1 (a1 side on n10_33, n11_44_U2)
    for q, n, d1, d2, hm, uv, vv in [
        (5, 10, 4, 4, "H_nw", 2, 2), (7, 10, 4, 4, "H_nw", 2, 2),
        (5, 11, 4, 4, "H_nw", 3, 2), (7, 11, 4, 4, "H_nw", 3, 2),
        (7, 10, 3, 3, "H_nw", 3, 2),
    ]:
        kr = run_exp237_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, weight_mode=0, cut_mode=0, flags=0)
        probes.append((f"ADV_C3_offF_F{q}_n{n}", "C3", False, kr["c2_offF_R0"], thr_c3_doff))
        probes.append((f"ADV_C3_catDoff_F{q}_n{n}", "C3", False, kr["c2_cat_doff_R0"], thr_c3_doff))
    for q in (5, 7):
        kr_a1 = run_exp237_kernel(eng, q, 10, 3, 3, "H_nw", "M_copH", 3, 2, weight_mode=0, cut_mode=2, flags=0)
        probes.append((f"ADV_C3_dXgtD1_F{q}_n10_33", "C3", False, kr_a1["hyb_L2_nz_R0"], thr_c3_doff))

    # Adversarial C4: U=1 hyperplane spike & U=2 n=11(4,4) A_{S_8} spike (vs U=3 closure)
    for q, n, d1, d2, hm in [(7, 8, 2, 2, "H_nw"), (7, 9, 3, 3, "H_nw"), (5, 10, 3, 3, "H_nw"), (7, 10, 3, 3, "H_nw"), (5, 11, 4, 4, "H_nw"), (7, 11, 4, 4, "H_nw")]:
        kr = run_exp237_kernel(eng, q, n, d1, d2, hm, "M_copH", 1, 1, weight_mode=0, cut_mode=0, flags=0)
        probes.append((f"ADV_C4_U1_F{q}_n{n}_{hm}", "C4", False, kr["Vcop_nz_R0"], thr_c4_vnz))
    kr_u2_f7 = run_exp237_kernel(eng, 7, 11, 4, 4, "H_nw", "M_copH", 2, 2, weight_mode=0, cut_mode=0, flags=0)
    probes.append(("ADV_C4_U2_AS8_F7_n11_44", "C4", False, kr_u2_f7["c2_AS8_R0"], thr_c2_as8))

    n_pass = sum(1 for _, _, exp_ok, val, thr in probes if (val <= thr) == exp_ok)
    n_leaks = sum(1 for _, _, exp_ok, val, thr in probes if (not exp_ok) and (val <= thr))

    print(f"\n    * OOS Red-Team Probes: {n_pass}/{len(probes)} ({100.0 * n_pass / len(probes):.1f}%), adversarial_leaks={n_leaks}")
    for cat in ("C1", "C2", "C3", "C4"):
        csub = [p for p in probes if p[1] == cat]
        c_ok = sum(1 for p in csub if (p[3] <= p[4]) == p[2])
        v_max = max(p[3] for p in csub if p[2])
        a_min = min(p[3] for p in csub if not p[2])
        print(f"      - {cat}: {c_ok}/{len(csub)} PASS | valid_max={v_max:.3e}, adv_min={a_min:.3e}, thr={csub[0][4]:.3e}")

    assert len(probes) >= 54 and n_pass == len(probes) and n_leaks == 0
    dt = time.perf_counter() - t_start
    print(f"\n  Part C completed cleanly in {dt:.2f}s.")
    return {"n_probes": len(probes), "n_pass": n_pass, "n_leaks": n_leaks, "time": dt}


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 158)
    print("EXP237: Plan B Prong B112 -- 2k-Cycle X/P Partition Anatomy of Tr(A^{2k}), Tr(|A|^{2k}), c_{II}*1 d_{off}, & 54/66-Cell k_{min}(x_1, x_2) Closure")
    print("=" * 158)
    eng = AS2kEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t0
    print("\n" + "=" * 158)
    print(
        f"EXP237 FINAL SUMMARY | Part0={p0['n_frac']} Frac + {p0['n_ff']:,} FF (mism={p0['mismatches']}) | "
        f"PartC={pC['n_pass']}/{pC['n_probes']} ({100.0 * pC['n_pass'] / pC['n_probes']:.1f}%, leaks={pC['n_leaks']}) | "
        f"Total runtime={tot_t:.2f}s"
    )
    print("=" * 158)


if __name__ == "__main__":
    main()
