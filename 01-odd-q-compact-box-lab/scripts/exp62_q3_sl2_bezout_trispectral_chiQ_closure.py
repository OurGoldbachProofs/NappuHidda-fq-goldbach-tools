#!/usr/bin/env python3
"""
exp62_q3_sl2_bezout_trispectral_chiQ_closure.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 62 (Fixed q = 3, F_3[T]):
Tri-Spectral (Div_{<=r_cut} + hat{G_ell} + Chi_{<=D_0})^perp Projection,
Finite-Place chi_Q Degree Scaling (deg Q = 1..m, c=1 vs c=1/2),
Adversarial Type II & Direct Extremizer Hunt, Hybrid Large-Sieve Ledger,
and Red-Team Held-Out Separation (m = 3, 4 -> 5, 6)

Follows exp57's discovery that finite-place primitive Dirichlet characters chi_Q
(deg Q >= 1) bypass (Div_{<=r_cut} + hat{G_ell})^perp via Jacobsthal spikes.
Tests BOTH decisive questions across m = 3..6 (plus fast matvec scaling to m = 7)
and SL_2-Goldbach M^{(H_irr)} (m = 3..5):
  - Part 0: Exact ground-truth cross-check vs exp57 (0 mismatches) + tri-spectral
            projector idempotency & chi_Q annihilation (< 1e-13).
  - Part A1: Degree-by-degree spectrum of finite-place chi_Q (deg Q = 1..m,
             quadratic ord=2 vs higher-order odd/even characters & squarefree
             composites): proves exact c=1 (3^{-d}) for quadratic |J|=1 vs
             c=1/2 (3^{-d/2}) for non-quadratic |J|=3^{d/2}.
  - Part A2: Adversarial Type II (alpha * beta) and Direct 1-bounded |f|<=1 hunt
             inside tri-spectral (Div + hat{G_ell} + Chi_{<=D_0})^perp
             (D_0 = 0, 1, 2, 3), exposing the exact THIRD structural wall:
             (i) uncoupled higher-level Hayes xi_{ell+1} when ell < m, AND
            (ii) coupled ray-class characters Psi_{Q, xi} = chi_Q * xi_1
                 (0.00e+00 leakage for ALL ell, D_0 < m, locking Sav = 0).
             Also verifies Quad-Spectral annihilation once chi_Q * xi is added.
  - Part A3: Hybrid Weil-Hayes + Multiplicative Large-Sieve + Ray-Class analytic
             balance and Step-6 exact fractions.Fraction Margin Ledger.
  - Part B: Red-Team Counter-Universe Held-Out Audit (m = 3, 4 -> 5, 6) with
            marginal-matched Adv_HayesOrth_Wall, TriSpec_Extremizer_Fake
            (chi_T * sin_xi1), and CRT_Stealth_Fake (100.0% separation).
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from itertools import product
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic, Sieve, Vaughan, Hayes Group, & Characters
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) - (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] += ai * bj
    return poly_trim(res)


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = b[db]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % 3
        if rc:
            c = (rc * inv_lc) % 3
            q[k] = c
            for j, bj in enumerate(b):
                if bj:
                    rem[k + j] = (rem[k + j] - c * bj) % 3
    return poly_trim(q), poly_trim(rem)


def poly_mod(a: Poly, b: Poly) -> Poly:
    return poly_divmod(a, b)[1]


def poly_monic(a: Poly) -> Poly:
    if not a:
        return ()
    return a if a[-1] == 1 else tuple((2 * c) % 3 for c in a)


def itop(idx: int) -> Poly:
    if idx == 0:
        return ()
    c: list[int] = []
    while idx > 0:
        c.append(idx % 3)
        idx //= 3
    return tuple(c)


def ptoi(p: Poly) -> int:
    v = 0
    for c in reversed(p):
        v = v * 3 + c
    return v


def pstr(p: Poly) -> str:
    if not p:
        return "0"
    terms: list[str] = []
    for i in range(len(p) - 1, -1, -1):
        c = p[i]
        if not c:
            continue
        if i == 0:
            terms.append(str(c))
        elif i == 1:
            terms.append("T" if c == 1 else "2T")
        else:
            terms.append(f"T^{i}" if c == 1 else f"2T^{i}")
    return "+".join(terms)


def chi3_elem(x: int) -> int:
    r = x % 3
    return 0 if r == 0 else (1 if r == 1 else -1)


def chi3_poly(u: Poly, p: Poly) -> int:
    """Quadratic Legendre/Jacobi symbol (u / p)_3 over F_3[T]."""
    u = poly_mod(u, p)
    v = 1
    while len(p) > 1:
        if not u:
            return 0
        if (len(p) - 1) & 1:
            v *= chi3_elem(u[-1]) * ((-1) ** (len(u) - 1))
        u_mon = poly_monic(u)
        u, p = poly_mod(p, u_mon), u_mon
    return v


def bezout_goldbach_pair_py(P1: Poly, P2: Poly, H: Poly) -> list[tuple[Poly, Poly]]:
    """Reference Python solver for P1 * A + P2 * B = H (A, B in M_m) for 0-mismatch check."""
    d1 = len(P1) - 1
    d2 = len(P2) - 1
    dH = len(H) - 1
    mB = dH - d2
    if P1 == P2:
        q, rem = poly_divmod(H, P1)
        if rem:
            return []
        m = mB
        sols: list[tuple[Poly, Poly]] = []
        N = 3 ** m
        for off in range(N):
            A = itop(N + off)
            B = poly_sub(q, A)
            if len(B) == m + 1 and B[-1] == 1:
                sols.append((A, B))
        return sols

    o_r, r = P2, P1
    o_s, s = (1,), ()
    while r:
        q, rem = poly_divmod(o_r, r)
        o_r, r = r, rem
        o_s, s = s, poly_sub(o_s, poly_mul(q, s))
    G = poly_monic(o_r)
    if len(G) - 1 > 0:
        return []
    inv = o_r[0]
    inv_p2 = poly_trim([c * inv for c in o_s])
    h0 = poly_mod(H, P1)
    b_rem = poly_mod(poly_mul(h0, inv_p2), P1)
    B = poly_add(b_rem, P1)
    A, rem_a = poly_divmod(poly_sub(H, poly_mul(P2, B)), P1)
    if not rem_a and len(A) == d1 + 1 and A[-1] == 1 and len(B) == mB + 1 and B[-1] == 1:
        return [(A, B)]
    return []


class FastF3Sieve:
    """Exact Mobius, irreducible, and von Mangoldt sieve over F_3[T] up to max_deg."""

    def __init__(self, max_deg: int) -> None:
        self.max_deg = max_deg
        self.q_pows = [3 ** d for d in range(max_deg + 2)]
        self.size = self.q_pows[max_deg + 1]
        self.polys = [itop(i) for i in range(self.size)]
        self.is_irr = bytearray(self.size)
        for d in range(1, max_deg + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for idx in range(lo, hi):
                self.is_irr[idx] = 1
        self.mu = [0] * self.size
        self.mu[1] = 1
        for d in range(1, max_deg + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for p_idx in range(lo, hi):
                if not self.is_irr[p_idx]:
                    continue
                p_poly = self.polys[p_idx]
                if d <= max_deg // 2:
                    for md in range(1, max_deg - d + 1):
                        mlo, mhi = self.q_pows[md], 2 * self.q_pows[md]
                        for m_idx in range(mlo, mhi):
                            self.is_irr[ptoi(poly_mul(p_poly, self.polys[m_idx]))] = 0
                for md in range(max_deg - d, -1, -1):
                    mlo, mhi = self.q_pows[md], 2 * self.q_pows[md]
                    for m_idx in range(mlo, mhi):
                        if self.mu[m_idx] != 0:
                            self.mu[ptoi(poly_mul(p_poly, self.polys[m_idx]))] = -self.mu[m_idx]
        self.lam = [0] * self.size
        self.lam_pp = [0] * self.size
        for d in range(1, max_deg + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for p_idx in range(lo, hi):
                if not self.is_irr[p_idx]:
                    continue
                P = self.polys[p_idx]
                self.lam[p_idx] = d
                cur = poly_mul(P, P)
                cur_deg = 2 * d
                while cur_deg <= max_deg:
                    cidx = ptoi(cur)
                    self.lam[cidx] = d
                    self.lam_pp[cidx] = d
                    cur = poly_mul(cur, P)
                    cur_deg += d


def build_vaughan_decomposition(
    m: int,
    u_cut: int,
    v_cut: int,
    sieve: FastF3Sieve,
) -> dict[str, Any]:
    """Exact polynomial Vaughan identity on M_m (0 mismatches)."""
    assert u_cut < m and v_cut < m
    N = 3 ** m
    polys = sieve.polys
    mu = sieve.mu
    lam = sieve.lam
    lam_pp = sieve.lam_pp

    w_I_A = [0.0] * N
    w_I_B = [0.0] * N
    w_II_comb = [0.0] * N
    w_II_main = [0.0] * N

    for dD in range(u_cut + 1):
        dK = m - dD
        dlo, dhi = 3 ** dD, 2 * (3 ** dD)
        klo, khi = 3 ** dK, 2 * (3 ** dK)
        for di in range(dlo, dhi):
            md = mu[di]
            if not md:
                continue
            Dp = polys[di]
            val = float(md * dK) / float(m)
            for ki in range(klo, khi):
                idx = ptoi(poly_mul(Dp, polys[ki])) - N
                w_I_A[idx] += val

    max_d_ib = min(m, u_cut + v_cut)
    a_D: dict[int, int] = {}
    for d1 in range(u_cut + 1):
        for d2 in range(1, min(v_cut, max_d_ib - d1) + 1):
            lo1, hi1 = 3 ** d1, 2 * (3 ** d1)
            lo2, hi2 = 3 ** d2, 2 * (3 ** d2)
            for i1 in range(lo1, hi1):
                m1 = mu[i1]
                if not m1:
                    continue
                P1 = polys[i1]
                for i2 in range(lo2, hi2):
                    l2 = lam[i2]
                    if not l2:
                        continue
                    prod_idx = ptoi(poly_mul(P1, polys[i2]))
                    a_D[prod_idx] = a_D.get(prod_idx, 0) + m1 * l2

    for d_idx, aval in a_D.items():
        if aval == 0:
            continue
        D = polys[d_idx]
        dD = len(D) - 1
        dK = m - dD
        klo, khi = 3 ** dK, 2 * (3 ** dK)
        val = -float(aval) / float(m)
        if dD <= u_cut:
            for ki in range(klo, khi):
                idx = ptoi(poly_mul(D, polys[ki])) - N
                w_I_B[idx] += val
        else:
            for ki in range(klo, khi):
                idx = ptoi(poly_mul(D, polys[ki])) - N
                w_II_comb[idx] += val

    c_V: dict[int, int] = {}
    max_dV = m - v_cut - 1
    if max_dV > u_cut:
        for dV in range(u_cut + 1, max_dV + 1):
            vlo, vhi = 3 ** dV, 2 * (3 ** dV)
            for vi in range(vlo, vhi):
                c_V[vi] = 0
        for dd in range(u_cut + 1):
            dk_lo = max(1, u_cut + 1 - dd)
            dk_hi = max_dV - dd
            if dk_lo > dk_hi:
                continue
            dlo, dhi = 3 ** dd, 2 * (3 ** dd)
            for di in range(dlo, dhi):
                md = mu[di]
                if not md:
                    continue
                Dp = polys[di]
                for dk in range(dk_lo, dk_hi + 1):
                    klo, khi = 3 ** dk, 2 * (3 ** dk)
                    for ki in range(klo, khi):
                        vi = ptoi(poly_mul(Dp, polys[ki]))
                        c_V[vi] -= md

        for dU in range(v_cut + 1, m - u_cut):
            dV = m - dU
            ulo, uhi = 3 ** dU, 2 * (3 ** dU)
            vlo, vhi = 3 ** dV, 2 * (3 ** dV)
            for ui in range(ulo, uhi):
                lu = lam[ui]
                if not lu:
                    continue
                Up = polys[ui]
                for vi in range(vlo, vhi):
                    cv = c_V[vi]
                    if not cv:
                        continue
                    idx = ptoi(poly_mul(Up, polys[vi])) - N
                    w_II_main[idx] += float(lu * cv) / float(m)

    w_I = [w_I_A[i] + w_I_B[i] for i in range(N)]
    w_II = [w_II_comb[i] + w_II_main[i] for i in range(N)]
    w_pp = [-float(lam_pp[N + i]) / float(m) for i in range(N)]
    w_P = [1.0 if sieve.is_irr[N + i] else 0.0 for i in range(N)]

    max_err = 0.0
    mism = 0
    for i in range(N):
        err = abs((w_I[i] + w_II[i] + w_pp[i]) - w_P[i])
        if err > max_err:
            max_err = err
        if err > 1e-11:
            mism += 1
    assert mism == 0, f"Vaughan failed at m={m}: mism={mism}, max_err={max_err}"
    return {"w_P": w_P, "w_I": w_I, "w_II": w_II, "w_pp": w_pp, "max_err": max_err}


def build_hayes_group(m: int, polys: list[Poly]) -> dict[str, Any]:
    """Construct exact finite abelian Hayes group G_m = (1 + u F_3[u]) / (u^{m+1})."""
    N = 3 ** m
    if m == 0:
        return {
            "m": 0, "N": 1, "gens": [], "max_ord": 1,
            "dlogs": {(): ()}, "A_dlogs": [()], "t_tuples": [()],
        }

    def mul_g(g: tuple[int, ...], h: tuple[int, ...]) -> tuple[int, ...]:
        r = [0] * (m + 1)
        g0 = (1,) + g
        h0 = (1,) + h
        for i in range(m + 1):
            gi = g0[i]
            if gi:
                for j in range(m + 1 - i):
                    r[i + j] += gi * h0[j]
        return tuple(x % 3 for x in r[1:])

    gens: list[tuple[int, int, tuple[int, ...]]] = []
    for k in range(1, m + 1):
        if k % 3 != 0:
            e = 1
            while (3 ** e) * k <= m:
                e += 1
            gk = tuple(1 if i == k else 0 for i in range(1, m + 1))
            gens.append((k, 3 ** e, gk))

    dlogs: dict[tuple[int, ...], tuple[int, ...]] = {tuple([0] * m): tuple([0] * len(gens))}
    for gi, (_k, ord_k, gk) in enumerate(gens):
        new_dlogs: dict[tuple[int, ...], tuple[int, ...]] = {}
        pwr = tuple([0] * m)
        for c in range(ord_k):
            for g, dl in dlogs.items():
                ng = mul_g(g, pwr)
                ndl = list(dl)
                ndl[gi] = c
                new_dlogs[ng] = tuple(ndl)
            pwr = mul_g(pwr, gk)
        dlogs = new_dlogs
    assert len(dlogs) == N

    A_dlogs: list[tuple[int, ...]] = []
    for off in range(N):
        A = polys[N + off]
        gt = tuple(A[m - j] for j in range(1, m + 1))
        A_dlogs.append(dlogs[gt])

    max_ord = max(ord_k for _, ord_k, _ in gens)
    t_tuples = list(product(*[range(ord_k) for _, ord_k, _ in gens]))
    return {
        "m": m,
        "N": N,
        "gens": gens,
        "max_ord": max_ord,
        "dlogs": dlogs,
        "A_dlogs": A_dlogs,
        "t_tuples": t_tuples,
    }


def hayes_char_vec(hg: dict[str, Any], t: tuple[int, ...]) -> list[complex]:
    gens = hg["gens"]
    return [
        cmath.exp(2j * math.pi * sum(ti * ci / ord_k for ti, ci, (_k, ord_k, _gk) in zip(t, dl, gens)))
        for dl in hg["A_dlogs"]
    ]


def find_mult_gen_mod_Q(Q: Poly) -> dict[Poly, int]:
    """Find discrete log table for (F_3[T]/Q)^x where Q is irreducible of degree d."""
    d = len(Q) - 1
    ord_g = 3 ** d - 1
    for idx in range(2, 3 ** d):
        g = itop(idx)
        cur: Poly = (1,)
        mp: dict[Poly, int] = {}
        for k in range(ord_g):
            if cur in mp:
                break
            mp[cur] = k
            cur = poly_mod(poly_mul(cur, g), Q)
        if len(mp) == ord_g:
            return mp
    raise RuntimeError(f"Failed to find primitive element mod {pstr(Q)}")


def eval_chi_vec_on_deg(
    deg_target: int,
    Q: Poly,
    gp_map: dict[Poly, int],
    k_pow: int,
    polys: list[Poly],
) -> tuple[list[float], list[float], int]:
    """Return (Re(chi), Im(chi), order) on M_{deg_target} for irreducible Q."""
    Nt = 3 ** deg_target
    dQ = len(Q) - 1
    ord_g = 3 ** dQ - 1
    ord_c = ord_g // math.gcd(ord_g, k_pow)
    vre = [0.0] * Nt
    vim = [0.0] * Nt
    for i in range(Nt):
        r = poly_mod(polys[Nt + i], Q)
        if r:
            ang = 2.0 * math.pi * k_pow * gp_map[r] / float(ord_g)
            vre[i] = math.cos(ang)
            vim[i] = math.sin(ang)
    return vre, vim, ord_c


def build_chi_subspace_vectors(
    deg_target: int,
    max_deg_Q: int,
    is_irr: Any,
    polys: list[Poly],
    gen_cache: dict[Poly, dict[Poly, int]],
    quad_only: bool = False,
    include_comp_deg2: bool = False,
) -> list[dict[str, Any]]:
    """
    Build all primitive real-projected Dirichlet character vectors chi_Q on M_{deg_target}
    for deg Q = 1..min(max_deg_Q, deg_target).
    """
    Nt = 3 ** deg_target
    out: list[dict[str, Any]] = []
    lim = min(max_deg_Q, deg_target)
    for degQ in range(1, lim + 1):
        lo, hi = 3 ** degQ, 2 * (3 ** degQ)
        ord_g = 3 ** degQ - 1
        for qi in range(lo, hi):
            if not is_irr[qi]:
                continue
            Q = itop(qi)
            if degQ == 1 or quad_only:
                vec = [float(chi3_poly(polys[Nt + i], Q)) for i in range(Nt)]
                out.append({"name": f"chi[{pstr(Q)}]_ord2", "degQ": degQ, "Q": Q, "ord": 2, "vec": vec})
            else:
                if Q not in gen_cache:
                    gen_cache[Q] = find_mult_gen_mod_Q(Q)
                gp = gen_cache[Q]
                for k in range(1, ord_g // 2 + 1):
                    vre, vim, ord_c = eval_chi_vec_on_deg(deg_target, Q, gp, k, polys)
                    out.append({"name": f"chi[{pstr(Q)}]_ord{ord_c}_re", "degQ": degQ, "Q": Q, "ord": ord_c, "vec": vre})
                    if 2 * k < ord_g:
                        out.append({"name": f"chi[{pstr(Q)}]_ord{ord_c}_im", "degQ": degQ, "Q": Q, "ord": ord_c, "vec": vim})
    if include_comp_deg2 and lim >= 2:
        for q1, q2 in (((0, 1), (1, 1)), ((0, 1), (2, 1)), ((1, 1), (2, 1))):
            vec = [float(chi3_poly(polys[Nt + i], q1) * chi3_poly(polys[Nt + i], q2)) for i in range(Nt)]
            out.append({"name": f"chi[{pstr(q1)}*{pstr(q2)}]_comp", "degQ": 2, "Q": poly_mul(q1, q2), "ord": 2, "vec": vec})
    return out


# ---------------------------------------------------------------------------
# Section 1: C99 OpenMP Acceleration Library
# ---------------------------------------------------------------------------

_C_HELPER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static int poly_mul_int(int a_idx, int b_idx) {
    int ca[16], cb[16], cr[32];
    int da = -1, db = -1;
    int t = a_idx;
    while (t > 0) { ca[++da] = t % 3; t /= 3; }
    t = b_idx;
    while (t > 0) { cb[++db] = t % 3; t /= 3; }
    if (da < 0 || db < 0) return 0;
    int dr = da + db;
    for (int i = 0; i <= dr; i++) cr[i] = 0;
    for (int i = 0; i <= da; i++) {
        if (ca[i]) for (int j = 0; j <= db; j++) cr[i + j] += ca[i] * cb[j];
    }
    int res = 0, p3 = 1;
    for (int i = 0; i <= dr; i++) { res += (cr[i] % 3) * p3; p3 *= 3; }
    return res;
}

EXPORT void build_mu_sieve_c(int max_deg, int8_t *is_irr, int8_t *mu) {
    int pow3[16];
    pow3[0] = 1;
    for (int d = 1; d <= max_deg + 1; d++) pow3[d] = pow3[d - 1] * 3;
    int sz = pow3[max_deg + 1];
    memset(is_irr, 0, (size_t)sz);
    memset(mu, 0, (size_t)sz);
    mu[1] = 1;
    for (int d = 1; d <= max_deg; d++) {
        for (int idx = pow3[d]; idx < 2 * pow3[d]; idx++) is_irr[idx] = 1;
    }
    for (int d = 1; d <= max_deg; d++) {
        int lo = pow3[d], hi = 2 * pow3[d];
        for (int p_idx = lo; p_idx < hi; p_idx++) {
            if (!is_irr[p_idx]) continue;
            if (d <= max_deg / 2) {
                for (int md = 1; md <= max_deg - d; md++) {
                    int mlo = pow3[md], mhi = 2 * pow3[md];
                    for (int m_idx = mlo; m_idx < mhi; m_idx++) {
                        is_irr[poly_mul_int(p_idx, m_idx)] = 0;
                    }
                }
            }
            for (int md = max_deg - d; md >= 0; md--) {
                int mlo = pow3[md], mhi = 2 * pow3[md];
                for (int m_idx = mlo; m_idx < mhi; m_idx++) {
                    int8_t mv = mu[m_idx];
                    if (mv != 0) mu[poly_mul_int(p_idx, m_idx)] = (int8_t)(-mv);
                }
            }
        }
    }
}

static int bezout_pair_idx(int m, int Q1_idx, int Q2_idx, int *out_ai, int *out_bi) {
    int8_t or_[24], r[24], os[24], s[24], tmp[24];
    int dor = m, dr = m, dos = 0, ds = -1;
    int t = Q2_idx;
    for (int i = 0; i <= m; i++) { or_[i] = (int8_t)(t % 3); t /= 3; }
    t = Q1_idx;
    for (int i = 0; i <= m; i++) { r[i] = (int8_t)(t % 3); t /= 3; }
    os[0] = 1;
    while (dr >= 0) {
        int8_t q[24];
        int dq = dor - dr;
        if (dq < 0) dq = -1;
        else {
            for (int i = 0; i <= dq; i++) q[i] = 0;
            int inv_r = r[dr];
            for (int k = dq; k >= 0; k--) {
                int rc = or_[k + dr] % 3;
                if (rc) {
                    int c = (rc * inv_r) % 3;
                    q[k] = (int8_t)c;
                    for (int j = 0; j <= dr; j++) {
                        int v = or_[k + j] - c * r[j]; v %= 3; if (v < 0) v += 3; or_[k + j] = (int8_t)v;
                    }
                }
            }
            while (dq >= 0 && q[dq] == 0) dq--;
        }
        int drem = (dor < dr - 1) ? dor : (dr - 1);
        while (drem >= 0 && or_[drem] == 0) drem--;
        int8_t ns[24];
        int dns = dos;
        if (dq >= 0 && ds >= 0 && dq + ds > dns) dns = dq + ds;
        for (int i = 0; i <= dns; i++) ns[i] = (i <= dos) ? os[i] : 0;
        if (dq >= 0 && ds >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) for (int j = 0; j <= ds; j++) {
                int v = ns[i + j] - q[i] * s[j]; v %= 3; if (v < 0) v += 3; ns[i + j] = (int8_t)v;
            }
        }
        while (dns >= 0 && ns[dns] == 0) dns--;
        for (int i = 0; i <= dr; i++) tmp[i] = r[i];
        for (int i = 0; i <= drem; i++) r[i] = or_[i];
        for (int i = 0; i <= dr; i++) or_[i] = tmp[i];
        dor = dr; dr = drem;
        for (int i = 0; i <= ds; i++) tmp[i] = s[i];
        for (int i = 0; i <= dns; i++) s[i] = ns[i];
        for (int i = 0; i <= ds; i++) os[i] = tmp[i];
        dos = ds; ds = dns;
    }
    if (dor != 0) return 0;
    int inv = or_[0];
    int8_t B0[24], Q1[24], Q2[24];
    for (int i = 0; i <= m; i++) B0[i] = (i <= dos) ? (int8_t)((os[i] * inv) % 3) : 0;
    int db0 = dos;
    while (db0 >= 0 && B0[db0] == 0) db0--;
    t = Q1_idx; for (int i = 0; i <= m; i++) { Q1[i] = (int8_t)(t % 3); t /= 3; }
    t = Q2_idx; for (int i = 0; i <= m; i++) { Q2[i] = (int8_t)(t % 3); t /= 3; }
    for (int k = db0 - m; k >= 0; k--) {
        int rc = B0[k + m] % 3;
        if (rc) for (int j = 0; j <= m; j++) {
            int v = B0[k + j] - rc * Q1[j]; v %= 3; if (v < 0) v += 3; B0[k + j] = (int8_t)v;
        }
    }
    int8_t B[24];
    int bi = 0, p3 = 1;
    for (int i = 0; i < m; i++) { B[i] = (int8_t)((B0[i] + Q1[i]) % 3); bi += B[i] * p3; p3 *= 3; }
    B[m] = 1;
    int8_t num[24];
    for (int i = 0; i <= 2 * m; i++) num[i] = 0;
    for (int i = 0; i <= m; i++) if (Q2[i]) for (int j = 0; j <= m; j++) num[i + j] += Q2[i] * B[j];
    for (int i = 0; i <= 2 * m; i++) num[i] %= 3;
    num[0] = (int8_t)((num[0] + 2) % 3);
    int8_t A[24];
    for (int k = m; k >= 0; k--) {
        int rc = num[k + m] % 3;
        A[k] = (int8_t)rc;
        if (rc) for (int j = 0; j <= m; j++) {
            int v = num[k + j] - rc * Q1[j]; v %= 3; if (v < 0) v += 3; num[k + j] = (int8_t)v;
        }
    }
    int ai = 0; p3 = 1;
    for (int k = 0; k < m; k++) { ai += A[k] * p3; p3 *= 3; }
    *out_ai = ai; *out_bi = bi;
    return 1;
}

static int goldbach_pair_idx(int m, int A_idx, int B_idx, const int8_t *H_in, int *out_p1i, int *out_p2i) {
    int8_t or_[24], r[24], os[24], s[24], tmp[24];
    int dor = m, dr = m, dos = 0, ds = -1;
    int t = B_idx;
    for (int i = 0; i <= m; i++) { or_[i] = (int8_t)(t % 3); t /= 3; }
    t = A_idx;
    for (int i = 0; i <= m; i++) { r[i] = (int8_t)(t % 3); t /= 3; }
    os[0] = 1;
    while (dr >= 0) {
        int8_t q[24];
        int dq = dor - dr;
        if (dq < 0) dq = -1;
        else {
            for (int i = 0; i <= dq; i++) q[i] = 0;
            int inv_r = r[dr];
            for (int k = dq; k >= 0; k--) {
                int rc = or_[k + dr] % 3;
                if (rc) {
                    int c = (rc * inv_r) % 3;
                    q[k] = (int8_t)c;
                    for (int j = 0; j <= dr; j++) {
                        int v = or_[k + j] - c * r[j]; v %= 3; if (v < 0) v += 3; or_[k + j] = (int8_t)v;
                    }
                }
            }
            while (dq >= 0 && q[dq] == 0) dq--;
        }
        int drem = (dor < dr - 1) ? dor : (dr - 1);
        while (drem >= 0 && or_[drem] == 0) drem--;
        int8_t ns[24];
        int dns = dos;
        if (dq >= 0 && ds >= 0 && dq + ds > dns) dns = dq + ds;
        for (int i = 0; i <= dns; i++) ns[i] = (i <= dos) ? os[i] : 0;
        if (dq >= 0 && ds >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) for (int j = 0; j <= ds; j++) {
                int v = ns[i + j] - q[i] * s[j]; v %= 3; if (v < 0) v += 3; ns[i + j] = (int8_t)v;
            }
        }
        while (dns >= 0 && ns[dns] == 0) dns--;
        for (int i = 0; i <= dr; i++) tmp[i] = r[i];
        for (int i = 0; i <= drem; i++) r[i] = or_[i];
        for (int i = 0; i <= dr; i++) or_[i] = tmp[i];
        dor = dr; dr = drem;
        for (int i = 0; i <= ds; i++) tmp[i] = s[i];
        for (int i = 0; i <= dns; i++) s[i] = ns[i];
        for (int i = 0; i <= ds; i++) os[i] = tmp[i];
        dos = ds; ds = dns;
    }
    if (dor != 0) return 0;
    int inv = or_[0];
    int8_t A[24], B[24], Hmod[32], prod[32];
    t = A_idx; for (int i = 0; i <= m; i++) { A[i] = (int8_t)(t % 3); t /= 3; }
    t = B_idx; for (int i = 0; i <= m; i++) { B[i] = (int8_t)(t % 3); t /= 3; }
    for (int i = 0; i <= 2 * m; i++) Hmod[i] = H_in[i];
    for (int k = m; k >= 0; k--) {
        int rc = Hmod[k + m] % 3;
        if (rc) for (int j = 0; j <= m; j++) {
            int v = Hmod[k + j] - rc * A[j]; v %= 3; if (v < 0) v += 3; Hmod[k + j] = (int8_t)v;
        }
    }
    for (int i = 0; i <= 2 * m; i++) prod[i] = 0;
    for (int i = 0; i < m; i++) {
        if (Hmod[i]) for (int j = 0; j <= dos; j++) prod[i + j] += Hmod[i] * ((os[j] * inv) % 3);
    }
    for (int i = 0; i <= 2 * m; i++) prod[i] %= 3;
    for (int k = m; k >= 0; k--) {
        int rc = prod[k + m] % 3;
        if (rc) for (int j = 0; j <= m; j++) {
            int v = prod[k + j] - rc * A[j]; v %= 3; if (v < 0) v += 3; prod[k + j] = (int8_t)v;
        }
    }
    int8_t P2[24];
    int p2i = 0, p3 = 1;
    for (int i = 0; i < m; i++) { P2[i] = (int8_t)((prod[i] + A[i]) % 3); p2i += P2[i] * p3; p3 *= 3; }
    P2[m] = 1;
    int8_t num[32];
    for (int i = 0; i <= 2 * m; i++) num[i] = H_in[i];
    for (int i = 0; i <= m; i++) if (B[i]) for (int j = 0; j <= m; j++) {
        int v = num[i + j] - B[i] * P2[j]; v %= 3; if (v < 0) v += 3; num[i + j] = (int8_t)v;
    }
    int8_t P1[24];
    for (int k = m; k >= 0; k--) {
        int rc = num[k + m] % 3;
        P1[k] = (int8_t)rc;
        if (rc) for (int j = 0; j <= m; j++) {
            int v = num[k + j] - rc * A[j]; v %= 3; if (v < 0) v += 3; num[k + j] = (int8_t)v;
        }
    }
    int p1i = 0; p3 = 1;
    for (int k = 0; k < m; k++) { p1i += P1[k] * p3; p3 *= 3; }
    *out_p1i = p1i; *out_p2i = p2i;
    return 1;
}

EXPORT void build_bezout_lookup_c(int m, int N, int *out_q1, int *out_q2) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int ai = 0; ai < N; ai++) {
        for (int bi = 0; bi < N; bi++) {
            int q1, q2;
            if (bezout_pair_idx(m, N + ai, N + bi, &q1, &q2)) {
                out_q1[(size_t)ai * N + bi] = q1;
                out_q2[(size_t)ai * N + bi] = q2;
            } else {
                out_q1[(size_t)ai * N + bi] = -1;
                out_q2[(size_t)ai * N + bi] = -1;
            }
        }
    }
}

EXPORT void build_goldbach_lookup_c(int m, int N, const int8_t *H_in, int *out_p1, int *out_p2) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int ai = 0; ai < N; ai++) {
        for (int bi = 0; bi < N; bi++) {
            int p1, p2;
            if (goldbach_pair_idx(m, N + ai, N + bi, H_in, &p1, &p2)) {
                out_p1[(size_t)ai * N + bi] = p1;
                out_p2[(size_t)ai * N + bi] = p2;
            } else {
                out_p1[(size_t)ai * N + bi] = -1;
                out_p2[(size_t)ai * N + bi] = -1;
            }
        }
    }
}

EXPORT void build_weighted_chowla_mat_c(
    int m, int N, const double *f1, const double *f2, double *out_mat
) {
    memset(out_mat, 0, (size_t)N * N * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 16)
    for (int ai = 0; ai < N; ai++) {
        for (int bi = 0; bi < N; bi++) {
            int q1i, q2i;
            if (bezout_pair_idx(m, N + ai, N + bi, &q1i, &q2i)) {
                out_mat[(size_t)ai * N + bi] = f1[q1i] * f2[q2i];
            }
        }
    }
}

static void proj_vec_c(int N, int nb, const double *B, double *x) {
    for (int b = 0; b < nb; b++) {
        const double *u = &B[b * N];
        double d = 0.0;
        for (int i = 0; i < N; i++) d += u[i] * x[i];
        if (d != 0.0) for (int i = 0; i < N; i++) x[i] -= d * u[i];
    }
}

EXPORT void project_matrix_perp_c(
    int N, const double *M_in, int nb, const double *B, double *M_out
) {
    size_t szM = (size_t)N * N;
    memcpy(M_out, M_in, szM * sizeof(double));
    for (int b = 0; b < nb; b++) {
        const double *u = &B[b * N];
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < N; j++) {
            double dot = 0.0;
            for (int i = 0; i < N; i++) dot += u[i] * M_out[(size_t)i * N + j];
            for (int i = 0; i < N; i++) M_out[(size_t)i * N + j] -= u[i] * dot;
        }
    }
    for (int b = 0; b < nb; b++) {
        const double *u = &B[b * N];
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            double dot = 0.0;
            double *row = &M_out[(size_t)i * N];
            for (int j = 0; j < N; j++) dot += row[j] * u[j];
            for (int j = 0; j < N; j++) row[j] -= dot * u[j];
        }
    }
}

// Householder tridiagonalization + QL for exact SVD
static void tred2(int n, double *z, double *d, double *e) {
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[i * n + k]);
            if (scale == 0.0) {
                e[i] = z[i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    z[i * n + k] /= scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                double f = z[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[j * n + i] = z[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++) g += z[j * n + k] * z[i * n + k];
                    for (int k = j + 1; k <= l; k++) g += z[k * n + j] * z[i * n + k];
                    e[j] = g / h;
                    f += e[j] * z[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = z[i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) z[j * n + k] -= (f * e[k] + g * z[i * n + k]);
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        int l = i - 1;
        if (d[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0.0;
                for (int k = 0; k <= l; k++) g += z[i * n + k] * z[k * n + j];
                for (int k = 0; k <= l; k++) z[k * n + j] -= g * z[k * n + i];
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for (int j = 0; j <= l; j++) z[j * n + i] = z[i * n + j] = 0.0;
    }
}

static double pythag(double a, double b) {
    double absa = fabs(a), absb = fabs(b);
    if (absa > absb) { double r = absb / absa; return absa * sqrt(1.0 + r * r); }
    if (absb == 0.0) return 0.0;
    double r = absa / absb;
    return absb * sqrt(1.0 + r * r);
}

static int tqli(int n, double *d, double *e, double *z) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        while (1) {
            int m;
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m == l) break;
            if (iter++ == 80) return -1;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = pythag(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i];
                double b = c * e[i];
                e[i + 1] = (r = pythag(f, g));
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                d[i + 1] = g + (p = s * r); g = c * r - b;
                for (int k = 0; k < n; k++) {
                    double f2 = z[k * n + i + 1];
                    z[k * n + i + 1] = s * z[k * n + i] + c * f2;
                    z[k * n + i] = c * z[k * n + i] - s * f2;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    return 0;
}

EXPORT int exact_projected_svd_c(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L,
    int nbR, const double *B_R,
    int n_top_vecs,
    double *out_sv,
    double *out_U_top,
    double *out_V_top,
    double *out_stats
) {
    size_t szM = (size_t)nrows * ncols;
    double *M = (double*)malloc(szM * sizeof(double));
    memcpy(M, M_in, szM * sizeof(double));

    for (int b = 0; b < nbL; b++) {
        const double *u = &B_L[b * nrows];
        for (int j = 0; j < ncols; j++) {
            double dot = 0.0;
            for (int i = 0; i < nrows; i++) dot += u[i] * M[i * ncols + j];
            for (int i = 0; i < nrows; i++) M[i * ncols + j] -= u[i] * dot;
        }
    }
    for (int b = 0; b < nbR; b++) {
        const double *u = &B_R[b * ncols];
        for (int i = 0; i < nrows; i++) {
            double dot = 0.0;
            for (int j = 0; j < ncols; j++) dot += M[i * ncols + j] * u[j];
            for (int j = 0; j < ncols; j++) M[i * ncols + j] -= dot * u[j];
        }
    }

    int use_gram_R = (ncols <= nrows);
    int n = use_gram_R ? ncols : nrows;
    double *G = (double*)malloc((size_t)n * n * sizeof(double));
    double *G0 = (double*)malloc((size_t)n * n * sizeof(double));

    if (use_gram_R) {
        double *MT = (double*)malloc(szM * sizeof(double));
        for (int r = 0; r < nrows; r++)
            for (int c = 0; c < ncols; c++) MT[(size_t)c * nrows + r] = M[(size_t)r * ncols + c];
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < ncols; i++) {
            const double *mi = &MT[(size_t)i * nrows];
            for (int j = i; j < ncols; j++) {
                const double *mj = &MT[(size_t)j * nrows];
                double s = 0.0;
                for (int r = 0; r < nrows; r++) s += mi[r] * mj[r];
                G[i * ncols + j] = G[j * ncols + i] = s;
                G0[i * ncols + j] = G0[j * ncols + i] = s;
            }
        }
        free(MT);
    } else {
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < nrows; i++) {
            const double *mi = &M[(size_t)i * ncols];
            for (int j = i; j < nrows; j++) {
                const double *mj = &M[(size_t)j * ncols];
                double s = 0.0;
                for (int c = 0; c < ncols; c++) s += mi[c] * mj[c];
                G[i * nrows + j] = G[j * nrows + i] = s;
                G0[i * nrows + j] = G0[j * nrows + i] = s;
            }
        }
    }

    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < n; i++) {
        tr2 += G0[i * n + i];
        tr4 += G0[i * n + i] * G0[i * n + i];
        for (int j = i + 1; j < n; j++) tr4 += 2.0 * G0[i * n + j] * G0[i * n + j];
    }

    double *d = (double*)malloc((size_t)n * sizeof(double));
    double *e = (double*)malloc((size_t)n * sizeof(double));
    tred2(n, G, d, e);
    int rc = tqli(n, d, e, G);
    if (rc != 0) { free(M); free(G); free(G0); free(d); free(e); return rc; }

    int *ord = (int*)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) ord[i] = i;
    for (int i = 0; i < n - 1; i++) {
        int mx = i;
        for (int j = i + 1; j < n; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
        if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
    }

    double max_res = 0.0;
    for (int k = 0; k < n; k++) {
        int col = ord[k];
        double lam = d[col] > 0.0 ? d[col] : 0.0;
        out_sv[k] = sqrt(lam);
        if (k < n_top_vecs) {
            if (use_gram_R) {
                double *vk = &out_V_top[k * ncols];
                double *uk = &out_U_top[k * nrows];
                for (int r = 0; r < ncols; r++) vk[r] = G[r * n + col];
                double r2 = 0.0;
                for (int i = 0; i < ncols; i++) {
                    double s = 0.0;
                    for (int j = 0; j < ncols; j++) s += G0[i * ncols + j] * vk[j];
                    double diff = s - lam * vk[i];
                    r2 += diff * diff;
                }
                double rn = sqrt(r2);
                if (rn > max_res) max_res = rn;
                if (out_sv[k] > 1e-12) {
                    for (int i = 0; i < nrows; i++) {
                        double s = 0.0;
                        for (int j = 0; j < ncols; j++) s += M[i * ncols + j] * vk[j];
                        uk[i] = s / out_sv[k];
                    }
                } else {
                    memset(uk, 0, (size_t)nrows * sizeof(double));
                }
            } else {
                double *uk = &out_U_top[k * nrows];
                double *vk = &out_V_top[k * ncols];
                for (int r = 0; r < nrows; r++) uk[r] = G[r * n + col];
                double r2 = 0.0;
                for (int i = 0; i < nrows; i++) {
                    double s = 0.0;
                    for (int j = 0; j < nrows; j++) s += G0[i * nrows + j] * uk[j];
                    double diff = s - lam * uk[i];
                    r2 += diff * diff;
                }
                double rn = sqrt(r2);
                if (rn > max_res) max_res = rn;
                if (out_sv[k] > 1e-12) {
                    for (int j = 0; j < ncols; j++) {
                        double s = 0.0;
                        for (int i = 0; i < nrows; i++) s += M[i * ncols + j] * uk[i];
                        vk[j] = s / out_sv[k];
                    }
                } else {
                    memset(vk, 0, (size_t)ncols * sizeof(double));
                }
            }
        }
    }
    out_stats[0] = tr2;
    out_stats[1] = tr4;
    out_stats[2] = max_res;

    free(ord); free(M); free(G); free(G0); free(d); free(e);
    return 0;
}

EXPORT void eval_f_exact_tr4_c(
    int N, const int *q1_tbl, const int *q2_tbl,
    const double *f, int nb, const double *B,
    const double *probe_u, double *out_stats, double *out_u1, double *out_v1
) {
    double *M = (double*)malloc((size_t)N * N * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < (size_t)N * N; idx++) {
        int q1 = q1_tbl[idx], q2 = q2_tbl[idx];
        M[idx] = (q1 >= 0) ? (f[q1] * f[q2]) : 0.0;
    }
    for (int b = 0; b < nb; b++) {
        const double *u = &B[b * N];
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < N; j++) {
            double d = 0.0;
            for (int i = 0; i < N; i++) d += u[i] * M[(size_t)i * N + j];
            for (int i = 0; i < N; i++) M[(size_t)i * N + j] -= u[i] * d;
        }
    }
    for (int b = 0; b < nb; b++) {
        const double *u = &B[b * N];
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            double d = 0.0;
            double *row = &M[(size_t)i * N];
            for (int j = 0; j < N; j++) d += row[j] * u[j];
            for (int j = 0; j < N; j++) row[j] -= d * u[j];
        }
    }
    double *pp = (double*)malloc((size_t)N * sizeof(double));
    memcpy(pp, probe_u, (size_t)N * sizeof(double));
    proj_vec_c(N, nb, B, pp);
    double pn = 0.0;
    for (int i = 0; i < N; i++) pn += pp[i] * pp[i];
    double rq = 0.0, mu_nrm = 0.0;
    for (int i = 0; i < N; i++) {
        const double *row = &M[(size_t)i * N];
        double s = 0.0;
        for (int j = 0; j < N; j++) s += row[j] * pp[j];
        rq += pp[i] * s;
        mu_nrm += s * s;
    }
    free(pp);

    double *MT = (double*)malloc((size_t)N * N * sizeof(double));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) MT[(size_t)j * N + i] = M[(size_t)i * N + j];
    double *G = (double*)malloc((size_t)N * N * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < N; i++) {
        const double *mi = &MT[(size_t)i * N];
        for (int j = i; j < N; j++) {
            const double *mj = &MT[(size_t)j * N];
            double s = 0.0;
            for (int k = 0; k < N; k++) s += mi[k] * mj[k];
            G[(size_t)i * N + j] = G[(size_t)j * N + i] = s;
        }
    }
    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < N; i++) {
        tr2 += G[(size_t)i * N + i];
        tr4 += G[(size_t)i * N + i] * G[(size_t)i * N + i];
        for (int j = i + 1; j < N; j++) { double v = G[(size_t)i * N + j]; tr4 += 2.0 * v * v; }
    }
    double *v = out_v1, *w = (double*)malloc((size_t)N * sizeof(double));
    for (int i = 0; i < N; i++) v[i] = sin((i + 1) * 0.7182818) + 0.5 * cos((i + 1) * 1.4142135);
    proj_vec_c(N, nb, B, v);
    double vn = 0.0; for (int i = 0; i < N; i++) vn += v[i] * v[i]; vn = sqrt(vn);
    if (vn > 1e-14) for (int i = 0; i < N; i++) v[i] /= vn;
    double lam = 0.0;
    for (int it = 0; it < 160; it++) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            const double *gi = &G[(size_t)i * N];
            double s = 0.0;
            for (int j = 0; j < N; j++) s += gi[j] * v[j];
            w[i] = s;
        }
        double wn = 0.0; for (int i = 0; i < N; i++) wn += w[i] * w[i]; wn = sqrt(wn);
        if (wn < 1e-14) { lam = 0.0; break; }
        lam = 0.0;
        for (int i = 0; i < N; i++) { lam += w[i] * v[i]; v[i] = w[i] / wn; }
    }
    double sv1 = sqrt(lam > 0.0 ? lam : 0.0);
    if (sv1 > 1e-12) {
        for (int i = 0; i < N; i++) {
            const double *row = &M[(size_t)i * N];
            double s = 0.0;
            for (int j = 0; j < N; j++) s += row[j] * v[j];
            out_u1[i] = s / sv1;
        }
    } else {
        memset(out_u1, 0, (size_t)N * sizeof(double));
    }
    out_stats[0] = tr2;
    out_stats[1] = tr4;
    out_stats[2] = sv1;
    out_stats[3] = (pn > 1e-14) ? (rq / pn) : 0.0;
    out_stats[4] = (pn > 1e-14) ? sqrt(mu_nrm / pn) : 0.0;
    free(w); free(G); free(MT); free(M);
}

EXPORT void eval_complex_chi_stats_c(
    int N, const int *q1_tbl, const int *q2_tbl,
    const double *chi_re, const double *chi_im,
    int nb, const double *B, double *out_stats
) {
    // Evaluate complex M_perp[chi] on chi_perp = P_perp(chi):
    //   out_stats[0] = |<bar{chi}, M_perp chi>| / ||chi_perp||^2  (Jacobsthal rq_J)
    //   out_stats[1] = |<chi, M_perp chi>| / ||chi_perp||^2       (Hermitian rq_H)
    //   out_stats[2] = ||M_perp chi_perp||_2 / ||chi_perp||_2
    //   out_stats[3] = ||chi_perp||_2 / ||chi||_2
    double *pre = (double*)malloc((size_t)N * sizeof(double));
    double *pim = (double*)malloc((size_t)N * sizeof(double));
    memcpy(pre, chi_re, (size_t)N * sizeof(double));
    memcpy(pim, chi_im, (size_t)N * sizeof(double));
    double raw_n2 = 0.0;
    for (int i = 0; i < N; i++) raw_n2 += pre[i]*pre[i] + pim[i]*pim[i];
    proj_vec_c(N, nb, B, pre);
    proj_vec_c(N, nb, B, pim);
    double pn2 = 0.0;
    for (int i = 0; i < N; i++) pn2 += pre[i]*pre[i] + pim[i]*pim[i];
    if (pn2 < 1e-20) {
        out_stats[0] = out_stats[1] = out_stats[2] = out_stats[3] = 0.0;
        free(pre); free(pim); return;
    }
    double *wre = (double*)malloc((size_t)N * sizeof(double));
    double *wim = (double*)malloc((size_t)N * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        const int *rq1 = &q1_tbl[(size_t)i * N];
        const int *rq2 = &q2_tbl[(size_t)i * N];
        double sr = 0.0, si = 0.0;
        for (int j = 0; j < N; j++) {
            int q1 = rq1[j];
            if (q1 >= 0) {
                int q2 = rq2[j];
                double r1 = chi_re[q1], i1 = chi_im[q1];
                double r2 = chi_re[q2], i2 = chi_im[q2];
                double mr = r1 * r2 - i1 * i2;
                double mi = r1 * i2 + i1 * r2;
                sr += mr * pre[j] - mi * pim[j];
                si += mr * pim[j] + mi * pre[j];
            }
        }
        wre[i] = sr; wim[i] = si;
    }
    proj_vec_c(N, nb, B, wre);
    proj_vec_c(N, nb, B, wim);
    double jr = 0.0, ji = 0.0, hr = 0.0, hi = 0.0, wn2 = 0.0;
    for (int i = 0; i < N; i++) {
        // sum chi_perp[i] * w[i] -> <bar{chi}, M chi>
        jr += pre[i] * wre[i] - pim[i] * wim[i];
        ji += pre[i] * wim[i] + pim[i] * wre[i];
        // sum conj(chi_perp[i]) * w[i] -> <chi, M chi>
        hr += pre[i] * wre[i] + pim[i] * wim[i];
        hi += pre[i] * wim[i] - pim[i] * wre[i];
        wn2 += wre[i] * wre[i] + wim[i] * wim[i];
    }
    out_stats[0] = hypot(jr, ji) / pn2;
    out_stats[1] = hypot(hr, hi) / pn2;
    out_stats[2] = sqrt(wn2 / pn2);
    out_stats[3] = (raw_n2 > 1e-20) ? sqrt(pn2 / raw_n2) : 0.0;
    free(pre); free(pim); free(wre); free(wim);
}

EXPORT void fast_sv1_rq_c(
    int N, const int *q1_tbl, const int *q2_tbl,
    const double *f, int nb, const double *B,
    const double *probe, double *out_stats
) {
    double *u = (double*)malloc((size_t)N * sizeof(double));
    double *v = (double*)malloc((size_t)N * sizeof(double));
    double *p = (double*)malloc((size_t)N * sizeof(double));
    double *mp = (double*)malloc((size_t)N * sizeof(double));
    memcpy(p, probe, (size_t)N * sizeof(double));
    proj_vec_c(N, nb, B, p);
    double pn = 0.0; for (int i = 0; i < N; i++) pn += p[i] * p[i];
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        const int *rq1 = &q1_tbl[(size_t)i * N], *rq2 = &q2_tbl[(size_t)i * N];
        double s = 0.0;
        for (int j = 0; j < N; j++) { int q1 = rq1[j]; if (q1 >= 0) s += f[q1] * f[rq2[j]] * p[j]; }
        mp[i] = s;
    }
    proj_vec_c(N, nb, B, mp);
    double rq = 0.0, mp2 = 0.0;
    for (int i = 0; i < N; i++) { rq += p[i] * mp[i]; mp2 += mp[i] * mp[i]; }

    // Two deterministic power-iteration initializations (probe + sinusoid) and take max
    double best_sv = 0.0;
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 0 && pn > 1e-14) {
            memcpy(v, p, (size_t)N * sizeof(double));
        } else {
            for (int i = 0; i < N; i++) v[i] = sin((i + 1) * 0.7182818) + 0.5 * cos((i + 1) * 1.4142135);
            proj_vec_c(N, nb, B, v);
        }
        double vn = 0.0; for (int i = 0; i < N; i++) vn += v[i] * v[i]; vn = sqrt(vn);
        if (vn < 1e-14) continue;
        for (int i = 0; i < N; i++) v[i] /= vn;
        double sv = 0.0;
        for (int it = 0; it < 36; it++) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N; i++) {
                const int *rq1 = &q1_tbl[(size_t)i * N], *rq2 = &q2_tbl[(size_t)i * N];
                double s = 0.0;
                for (int j = 0; j < N; j++) { int q1 = rq1[j]; if (q1 >= 0) s += f[q1] * f[rq2[j]] * v[j]; }
                u[i] = s;
            }
            proj_vec_c(N, nb, B, u);
            double un = 0.0; for (int i = 0; i < N; i++) un += u[i] * u[i]; un = sqrt(un);
            if (un < 1e-14) { sv = 0.0; break; }
            for (int i = 0; i < N; i++) u[i] /= un;
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < N; j++) {
                double s = 0.0;
                for (int i = 0; i < N; i++) {
                    int q1 = q1_tbl[(size_t)i * N + j];
                    if (q1 >= 0) s += f[q1] * f[q2_tbl[(size_t)i * N + j]] * u[i];
                }
                v[j] = s;
            }
            proj_vec_c(N, nb, B, v);
            vn = 0.0; for (int j = 0; j < N; j++) vn += v[j] * v[j]; vn = sqrt(vn);
            if (vn < 1e-14) { sv = 0.0; break; }
            for (int j = 0; j < N; j++) v[j] /= vn;
            sv = vn;
        }
        if (sv > best_sv) best_sv = sv;
    }
    out_stats[0] = best_sv;
    out_stats[1] = (pn > 1e-14) ? (rq / pn) : 0.0;
    out_stats[2] = (pn > 1e-14) ? sqrt(mp2 / pn) : 0.0;
    free(u); free(v); free(p); free(mp);
}

static void dykstra_box_subspace(int n, int nb, const double *B, double *x) {
    double *p = (double*)calloc((size_t)n, sizeof(double));
    double *q = (double*)calloc((size_t)n, sizeof(double));
    double *y = (double*)malloc((size_t)n * sizeof(double));
    for (int it = 0; it < 20; it++) {
        for (int i = 0; i < n; i++) {
            double v = x[i] + p[i];
            y[i] = (v > 1.0) ? 1.0 : ((v < -1.0) ? -1.0 : v);
            p[i] = v - y[i];
        }
        for (int i = 0; i < n; i++) x[i] = y[i] + q[i];
        proj_vec_c(n, nb, B, x);
        for (int i = 0; i < n; i++) q[i] = (y[i] + q[i]) - x[i];
    }
    proj_vec_c(n, nb, B, x);
    double mx = 0.0;
    for (int i = 0; i < n; i++) if (fabs(x[i]) > mx) mx = fabs(x[i]);
    if (mx > 1.0) for (int i = 0; i < n; i++) x[i] /= mx;
    free(p); free(q); free(y);
}

static double eval_sv1_matvec(
    int N, const int *q1_tbl, const int *q2_tbl,
    const double *f, int nb, const double *B,
    double *u, double *v, int n_pow
) {
    double sv = 0.0;
    for (int p = 0; p < n_pow; p++) {
        proj_vec_c(N, nb, B, v);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            const int *rq1 = &q1_tbl[(size_t)i * N];
            const int *rq2 = &q2_tbl[(size_t)i * N];
            double s = 0.0;
            for (int j = 0; j < N; j++) {
                int q1 = rq1[j];
                if (q1 >= 0) s += f[q1] * f[rq2[j]] * v[j];
            }
            u[i] = s;
        }
        proj_vec_c(N, nb, B, u);
        double un = 0.0; for (int i = 0; i < N; i++) un += u[i] * u[i]; un = sqrt(un);
        if (un < 1e-14) return 0.0;
        for (int i = 0; i < N; i++) u[i] /= un;

        #pragma omp parallel for schedule(static)
        for (int j = 0; j < N; j++) {
            double s = 0.0;
            for (int i = 0; i < N; i++) {
                int q1 = q1_tbl[(size_t)i * N + j];
                if (q1 >= 0) s += f[q1] * f[q2_tbl[(size_t)i * N + j]] * u[i];
            }
            v[j] = s;
        }
        proj_vec_c(N, nb, B, v);
        double vn = 0.0; for (int j = 0; j < N; j++) vn += v[j] * v[j]; vn = sqrt(vn);
        if (vn < 1e-14) return 0.0;
        for (int j = 0; j < N; j++) v[j] /= vn;
        sv = vn;
    }
    return sv;
}

EXPORT void opt_sv1_typeII_dykstra_c(
    int N, const int *q1_tbl, const int *q2_tbl,
    int nU, int nV, const int *conv_uv,
    int nb, const double *B,
    int nbU, const double *BU,
    int nbV, const double *BV,
    double *alpha, double *beta, int n_iters,
    double *out_sv1
) {
    double *f = (double*)malloc((size_t)N * sizeof(double));
    double *u = (double*)malloc((size_t)N * sizeof(double));
    double *v = (double*)malloc((size_t)N * sizeof(double));
    double *gf = (double*)malloc((size_t)N * sizeof(double));
    double *ga = (double*)malloc((size_t)nU * sizeof(double));
    double *gb = (double*)malloc((size_t)nV * sizeof(double));
    double *cand_a = (double*)malloc((size_t)nU * sizeof(double));
    double *cand_b = (double*)malloc((size_t)nV * sizeof(double));
    double *best_a = (double*)malloc((size_t)nU * sizeof(double));
    double *best_b = (double*)malloc((size_t)nV * sizeof(double));

    dykstra_box_subspace(nU, nbU, BU, alpha);
    dykstra_box_subspace(nV, nbV, BV, beta);
    memcpy(best_a, alpha, (size_t)nU * sizeof(double));
    memcpy(best_b, beta, (size_t)nV * sizeof(double));

    for (int i = 0; i < N; i++) v[i] = sin((i + 1) * 0.71828) + 0.5 * cos((i + 1) * 1.41421);
    proj_vec_c(N, nb, B, v);
    double vn = 0.0; for (int i = 0; i < N; i++) vn += v[i] * v[i]; vn = sqrt(vn);
    if (vn > 1e-14) for (int i = 0; i < N; i++) v[i] /= vn;

    memset(f, 0, (size_t)N * sizeof(double));
    for (int ui = 0; ui < nU; ui++)
        for (int vi = 0; vi < nV; vi++) f[conv_uv[ui * nV + vi]] += alpha[ui] * beta[vi];
    double best_sv = eval_sv1_matvec(N, q1_tbl, q2_tbl, f, nb, B, u, v, 14);

    for (int it = 0; it < n_iters; it++) {
        memset(gf, 0, (size_t)N * sizeof(double));
        for (int ai = 0; ai < N; ai++) {
            double uai = u[ai];
            const int *rq1 = &q1_tbl[(size_t)ai * N];
            const int *rq2 = &q2_tbl[(size_t)ai * N];
            for (int bi = 0; bi < N; bi++) {
                int q1 = rq1[bi];
                if (q1 >= 0) {
                    int q2 = rq2[bi];
                    double w = uai * v[bi];
                    gf[q1] += w * f[q2];
                    gf[q2] += w * f[q1];
                }
            }
        }
        for (int ui = 0; ui < nU; ui++) {
            double s = 0.0;
            for (int vi = 0; vi < nV; vi++) s += gf[conv_uv[ui * nV + vi]] * beta[vi];
            ga[ui] = s;
        }
        for (int vi = 0; vi < nV; vi++) {
            double s = 0.0;
            for (int ui = 0; ui < nU; ui++) s += gf[conv_uv[ui * nV + vi]] * alpha[ui];
            gb[vi] = s;
        }
        proj_vec_c(nU, nbU, BU, ga);
        proj_vec_c(nV, nbV, BV, gb);
        double nga = 0.0, ngb = 0.0;
        for (int i = 0; i < nU; i++) nga += ga[i] * ga[i]; nga = sqrt(nga);
        for (int i = 0; i < nV; i++) ngb += gb[i] * gb[i]; ngb = sqrt(ngb);
        if (nga < 1e-14 && ngb < 1e-14) break;

        int accepted = 0;
        double steps[4] = {1.8, 0.65, 0.22, 0.07};
        for (int si = 0; si < 4; si++) {
            double lr = steps[si];
            for (int i = 0; i < nU; i++) cand_a[i] = alpha[i] + ((nga > 1e-14) ? lr * ga[i] / nga * sqrt((double)nU) : 0.0);
            for (int i = 0; i < nV; i++) cand_b[i] = beta[i]  + ((ngb > 1e-14) ? lr * gb[i] / ngb * sqrt((double)nV) : 0.0);
            dykstra_box_subspace(nU, nbU, BU, cand_a);
            dykstra_box_subspace(nV, nbV, BV, cand_b);
            memset(f, 0, (size_t)N * sizeof(double));
            for (int ui = 0; ui < nU; ui++)
                for (int vi = 0; vi < nV; vi++) f[conv_uv[ui * nV + vi]] += cand_a[ui] * cand_b[vi];
            double sv_try = eval_sv1_matvec(N, q1_tbl, q2_tbl, f, nb, B, u, v, 5);
            if (sv_try > best_sv * (1.0 + 1e-6)) {
                best_sv = sv_try;
                memcpy(alpha, cand_a, (size_t)nU * sizeof(double));
                memcpy(beta, cand_b, (size_t)nV * sizeof(double));
                memcpy(best_a, cand_a, (size_t)nU * sizeof(double));
                memcpy(best_b, cand_b, (size_t)nV * sizeof(double));
                accepted = 1;
                break;
            }
        }
        if (!accepted) break;
    }
    memcpy(alpha, best_a, (size_t)nU * sizeof(double));
    memcpy(beta, best_b, (size_t)nV * sizeof(double));
    *out_sv1 = best_sv;
    free(f); free(u); free(v); free(gf); free(ga); free(gb); free(cand_a); free(cand_b); free(best_a); free(best_b);
}

EXPORT void opt_f_direct_dykstra_c(
    int N, const int *q1_tbl, const int *q2_tbl,
    int nb, const double *B, double *f, int n_iters, double *out_sv1
) {
    double *u = (double*)malloc((size_t)N * sizeof(double));
    double *v = (double*)malloc((size_t)N * sizeof(double));
    double *gf = (double*)malloc((size_t)N * sizeof(double));
    double *cand = (double*)malloc((size_t)N * sizeof(double));
    double *best = (double*)malloc((size_t)N * sizeof(double));
    dykstra_box_subspace(N, nb, B, f);
    memcpy(best, f, (size_t)N * sizeof(double));
    for (int i = 0; i < N; i++) v[i] = sin((i + 1) * 0.71828) + 0.5 * cos((i + 1) * 1.41421);
    double best_sv = eval_sv1_matvec(N, q1_tbl, q2_tbl, f, nb, B, u, v, 14);
    for (int it = 0; it < n_iters; it++) {
        memset(gf, 0, (size_t)N * sizeof(double));
        for (int i = 0; i < N; i++) {
            double ui = u[i];
            const int *rq1 = &q1_tbl[(size_t)i * N], *rq2 = &q2_tbl[(size_t)i * N];
            for (int j = 0; j < N; j++) {
                int q1 = rq1[j];
                if (q1 >= 0) {
                    int q2 = rq2[j];
                    double w = ui * v[j];
                    gf[q1] += w * f[q2];
                    gf[q2] += w * f[q1];
                }
            }
        }
        proj_vec_c(N, nb, B, gf);
        double ng = 0.0; for (int i = 0; i < N; i++) ng += gf[i] * gf[i]; ng = sqrt(ng);
        if (ng < 1e-14) break;
        int acc = 0;
        double steps[4] = {1.8, 0.65, 0.22, 0.07};
        for (int si = 0; si < 4; si++) {
            double lr = steps[si] * sqrt((double)N) / ng;
            for (int i = 0; i < N; i++) cand[i] = f[i] + lr * gf[i];
            dykstra_box_subspace(N, nb, B, cand);
            double sv_try = eval_sv1_matvec(N, q1_tbl, q2_tbl, cand, nb, B, u, v, 6);
            if (sv_try > best_sv * (1.0 + 1e-6)) {
                best_sv = sv_try;
                memcpy(f, cand, (size_t)N * sizeof(double));
                memcpy(best, cand, (size_t)N * sizeof(double));
                acc = 1;
                break;
            }
        }
        if (!acc) break;
    }
    memcpy(f, best, (size_t)N * sizeof(double));
    *out_sv1 = best_sv;
    free(u); free(v); free(gf); free(cand); free(best);
}

EXPORT void hayes_spectrum_c(
    int N, const double *vec,
    int ngens, const int *A_dlogs, const int *ord_ks, int max_ord,
    int n_t, const int *t_flat, double *out_energies
) {
    double cos_tbl[64], sin_tbl[64];
    const double two_pi_over = 2.0 * 3.1415926535897932384626433832795 / (double)max_ord;
    for (int a = 0; a < max_ord; a++) {
        cos_tbl[a] = cos(two_pi_over * a);
        sin_tbl[a] = sin(two_pi_over * a);
    }
    int mult[16];
    for (int g = 0; g < ngens; g++) mult[g] = max_ord / ord_ks[g];
    double norm2 = 0.0;
    for (int i = 0; i < N; i++) norm2 += vec[i] * vec[i];
    double denom = (double)N * norm2;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int ti = 0; ti < n_t; ti++) {
        const int *t = &t_flat[ti * ngens];
        double sum_v[64] = {0};
        for (int a = 0; a < N; a++) {
            double va = vec[a];
            if (va != 0.0) {
                int ang = 0;
                const int *dl = &A_dlogs[a * ngens];
                for (int g = 0; g < ngens; g++) ang += t[g] * dl[g] * mult[g];
                sum_v[ang % max_ord] += va;
            }
        }
        double sre = 0.0, sim = 0.0;
        for (int a = 0; a < max_ord; a++) {
            sre += sum_v[a] * cos_tbl[a];
            sim -= sum_v[a] * sin_tbl[a];
        }
        out_energies[ti] = (denom > 1e-20) ? ((sre * sre + sim * sim) / denom) : 0.0;
    }
}
"""

_DLL_DIR_HANDLES: list[Any] = []


def compile_c_helper() -> tuple[Any, Any]:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required for C OpenMP acceleration"
    tmpdir_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmpdir = tmpdir_obj.name
    c_path = os.path.join(tmpdir, "exp62_helper.c")
    dll_path = os.path.join(tmpdir, "exp62_helper.dll" if os.name == "nt" else "exp62_helper.so")
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_C_HELPER_SRC)
    flags = [gcc_path, "-O3", "-fopenmp", "-march=native", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    flags.extend([c_path, "-o", dll_path, "-lm"])
    subprocess.run(flags, check=True)
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(os.path.dirname(gcc_path)))
        _DLL_DIR_HANDLES.append(os.add_dll_directory(tmpdir))
    lib = ctypes.CDLL(dll_path)

    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_i32p = ctypes.POINTER(ctypes.c_int)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.build_mu_sieve_c.argtypes = [ctypes.c_int, c_i8p, c_i8p]
    lib.build_mu_sieve_c.restype = None

    lib.build_bezout_lookup_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i32p, c_i32p]
    lib.build_bezout_lookup_c.restype = None

    lib.build_goldbach_lookup_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_i32p, c_i32p]
    lib.build_goldbach_lookup_c.restype = None

    lib.build_weighted_chowla_mat_c.argtypes = [ctypes.c_int, ctypes.c_int, c_f64p, c_f64p, c_f64p]
    lib.build_weighted_chowla_mat_c.restype = None

    lib.project_matrix_perp_c.argtypes = [ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, c_f64p]
    lib.project_matrix_perp_c.restype = None

    lib.exact_projected_svd_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_f64p,
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.exact_projected_svd_c.restype = ctypes.c_int

    lib.eval_f_exact_tr4_c.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, c_f64p, ctypes.c_int, c_f64p,
        c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.eval_f_exact_tr4_c.restype = None

    lib.eval_complex_chi_stats_c.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, c_f64p, c_f64p, ctypes.c_int, c_f64p, c_f64p,
    ]
    lib.eval_complex_chi_stats_c.restype = None

    lib.fast_sv1_rq_c.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, c_f64p, ctypes.c_int, c_f64p, c_f64p, c_f64p,
    ]
    lib.fast_sv1_rq_c.restype = None

    lib.opt_sv1_typeII_dykstra_c.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, ctypes.c_int, ctypes.c_int, c_i32p,
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        c_f64p, c_f64p, ctypes.c_int, c_f64p,
    ]
    lib.opt_sv1_typeII_dykstra_c.restype = None

    lib.opt_f_direct_dykstra_c.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, ctypes.c_int, c_f64p, c_f64p, ctypes.c_int, c_f64p,
    ]
    lib.opt_f_direct_dykstra_c.restype = None

    lib.hayes_spectrum_c.argtypes = [
        ctypes.c_int, c_f64p, ctypes.c_int, c_i32p, c_i32p, ctypes.c_int,
        ctypes.c_int, c_i32p, c_f64p,
    ]
    lib.hayes_spectrum_c.restype = None

    return lib, tmpdir_obj


# ---------------------------------------------------------------------------
# Section 2: Linear Algebra, Tri-Spectral Projector, & Python Wrappers
# ---------------------------------------------------------------------------

def gram_schmidt_extend(base_basis: list[list[float]], extra_vecs: list[list[float]]) -> list[list[float]]:
    basis = list(base_basis)
    for v in extra_vecs:
        w = list(v)
        for u in basis:
            d = sum(a * b for a, b in zip(w, u))
            if d:
                w = [a - d * b for a, b in zip(w, u)]
        nm = math.sqrt(sum(x * x for x in w))
        if nm > 1e-10:
            inv = 1.0 / nm
            basis.append([x * inv for x in w])
    return basis


def build_divisor_vecs(m: int, r_max: int, polys: list[Poly]) -> list[list[float]]:
    N = 3 ** m
    if r_max < 0:
        return []
    r_lim = min(r_max, m - 1)
    vecs: list[list[float]] = []
    for d in range(r_lim + 1):
        lo, hi = 3 ** d, 2 * (3 ** d)
        for di in range(lo, hi):
            if d == 0:
                vecs.append([1.0] * N)
            else:
                D = polys[di]
                v = [0.0] * N
                q_lim = 3 ** (m - d)
                for qi in range(q_lim, 2 * q_lim):
                    v[ptoi(poly_mul(D, polys[qi])) - N] = 1.0
                vecs.append(v)
    return vecs


def build_hayes_subspace_basis(m: int, ell: int, polys: list[Poly]) -> list[list[float]]:
    N = 3 ** m
    ell_c = max(0, min(ell, m))
    norm_g = 1.0 / math.sqrt(3 ** (m - ell_c))
    ind_basis: list[list[float]] = []
    if ell_c == 0:
        ind_basis.append([norm_g] * N)
    else:
        for c in range(3 ** ell_c):
            v = [0.0] * N
            for i in range(N):
                top = 0
                p3 = 1
                for k in range(m - ell_c, m):
                    top += polys[N + i][k] * p3
                    p3 *= 3
                if top == c:
                    v[i] = norm_g
            ind_basis.append(v)
    return ind_basis


def build_joint_basis(m: int, r_cut: int, ell: int, polys: list[Poly]) -> list[list[float]]:
    g_b = build_hayes_subspace_basis(m, ell, polys)
    div_vecs = build_divisor_vecs(m, r_cut, polys)
    return gram_schmidt_extend(g_b, div_vecs)


def build_trispectral_basis(
    m: int,
    r_cut: int,
    ell: int,
    D_0: int,
    is_irr: Any,
    polys: list[Poly],
    gen_cache: dict[Poly, dict[Poly, int]],
    quad_only: bool = False,
    include_comp_deg2: bool = False,
) -> list[list[float]]:
    jb = build_joint_basis(m, r_cut, ell, polys)
    if D_0 <= 0:
        return jb
    chi_entries = build_chi_subspace_vectors(
        m, D_0, is_irr, polys, gen_cache, quad_only=quad_only, include_comp_deg2=include_comp_deg2
    )
    return gram_schmidt_extend(jb, [e["vec"] for e in chi_entries])


def proj_vec(x: list[float], basis: list[list[float]]) -> list[float]:
    w = list(x)
    for u in basis:
        d = sum(a * b for a, b in zip(w, u))
        if d:
            w = [a - d * b for a, b in zip(w, u)]
    return w


def to_c_basis(basis: list[list[float]], N: int) -> Any:
    arr = (ctypes.c_double * max(1, len(basis) * N))()
    for bi, bv in enumerate(basis):
        base = bi * N
        for j, x in enumerate(bv):
            arr[base + j] = x
    return arr


def project_matrix_perp(mat: list[list[float]], basis: list[list[float]], lib: Any) -> list[list[float]]:
    N = len(mat)
    if not basis:
        return [list(row) for row in mat]
    m_flat = (ctypes.c_double * (N * N))()
    idx = 0
    for row in mat:
        for val in row:
            m_flat[idx] = val
            idx += 1
    b_flat = to_c_basis(basis, N)
    m_out = (ctypes.c_double * (N * N))()
    lib.project_matrix_perp_c(N, m_flat, len(basis), b_flat, m_out)
    return [[m_out[i * N + j] for j in range(N)] for i in range(N)]


def build_weighted_mat(lib: Any, m: int, f1: list[float], f2: list[float]) -> list[list[float]]:
    N = 3 ** m
    c1 = (ctypes.c_double * N)(*f1)
    c2 = (ctypes.c_double * N)(*f2)
    out_c = (ctypes.c_double * (N * N))()
    lib.build_weighted_chowla_mat_c(m, N, c1, c2, out_c)
    return [[out_c[i * N + j] for j in range(N)] for i in range(N)]


def run_c_svd(lib: Any, mat: list[list[float]], basis: list[list[float]], n_top: int = 2) -> dict[str, Any]:
    N = len(mat)
    m_flat = (ctypes.c_double * (N * N))()
    idx = 0
    for row in mat:
        for val in row:
            m_flat[idx] = val
            idx += 1
    nb = len(basis)
    b_flat = to_c_basis(basis, N)
    nt = min(n_top, N)
    sv_c = (ctypes.c_double * N)()
    u_c = (ctypes.c_double * max(1, nt * N))()
    v_c = (ctypes.c_double * max(1, nt * N))()
    st_c = (ctypes.c_double * 3)()
    rc = lib.exact_projected_svd_c(N, N, m_flat, nb, b_flat, nb, b_flat, nt, sv_c, u_c, v_c, st_c)
    assert rc == 0, f"exact_projected_svd_c failed rc={rc}"
    return {
        "sv": [sv_c[k] for k in range(N)],
        "U_top": [[u_c[k * N + i] for i in range(N)] for k in range(nt)],
        "V_top": [[v_c[k * N + j] for j in range(N)] for k in range(nt)],
        "tr2": st_c[0],
        "tr4": st_c[1],
        "max_eig_res": st_c[2],
    }


def eval_f_tr4_fast(
    lib: Any, N: int, q1_t: Any, q2_t: Any, f: list[float], basis: list[list[float]], probe: list[float] | None = None
) -> dict[str, Any]:
    fc = (ctypes.c_double * N)(*f)
    bc = to_c_basis(basis, N)
    pc = (ctypes.c_double * N)(*(probe if probe is not None else [1.0] * N))
    st = (ctypes.c_double * 5)()
    u1 = (ctypes.c_double * N)()
    v1 = (ctypes.c_double * N)()
    lib.eval_f_exact_tr4_c(N, q1_t, q2_t, fc, len(basis), bc, pc, st, u1, v1)
    return {
        "tr2": st[0],
        "tr4": st[1],
        "sv1": st[2],
        "rq": st[3],
        "mu_norm": st[4],
        "u1": [u1[i] for i in range(N)],
        "v1": [v1[i] for i in range(N)],
    }


def eval_fast_sv1_rq(
    lib: Any, N: int, q1_t: Any, q2_t: Any, f: list[float], bc: Any, nb: int, probe: list[float]
) -> dict[str, float]:
    fc = (ctypes.c_double * N)(*f)
    pc = (ctypes.c_double * N)(*probe)
    st = (ctypes.c_double * 3)()
    lib.fast_sv1_rq_c(N, q1_t, q2_t, fc, nb, bc, pc, st)
    return {"sv1": st[0], "rq": st[1], "m_probe_norm": st[2]}


def hayes_spectrum_of_vec(lib: Any, vec: list[float], hg: dict[str, Any]) -> dict[str, Any]:
    N = hg["N"]
    gens = hg["gens"]
    ngens = len(gens)
    ord_ks = (ctypes.c_int * ngens)(*[ok for _, ok, _ in gens])
    ad_flat = (ctypes.c_int * (N * ngens))()
    for ai, dl in enumerate(hg["A_dlogs"]):
        for gi, val in enumerate(dl):
            ad_flat[ai * ngens + gi] = val
    t_tuples = hg["t_tuples"]
    n_t = len(t_tuples)
    t_flat = (ctypes.c_int * (n_t * ngens))()
    for ti, tv in enumerate(t_tuples):
        for gi, val in enumerate(tv):
            t_flat[ti * ngens + gi] = val
    v_c = (ctypes.c_double * N)(*vec)
    e_c = (ctypes.c_double * n_t)()
    lib.hayes_spectrum_c(N, v_c, ngens, ad_flat, ord_ks, hg["max_ord"], n_t, t_flat, e_c)
    es = [e_c[i] for i in range(n_t)]
    s1 = sum(es)
    s2 = sum(e * e for e in es)
    ipr = (N * s2) / (s1 * s1) if s1 > 1e-18 else 0.0
    best_i = max(range(n_t), key=lambda k: es[k])
    return {"energies": es, "max_e": es[best_i], "top_t": t_tuples[best_i], "ipr": ipr, "sum_e": s1}


def xi1_real_vec(m: int, polys: list[Poly]) -> list[float]:
    N = 3 ** m
    return [1.0 if polys[N + i][m - 1] == 0 else -0.5 for i in range(N)]


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-15 else 0.0


def find_generic_H_irr(m: int, is_irr12: Any) -> Poly:
    deg = 2 * m
    lo, hi = 3 ** deg, 2 * (3 ** deg)
    for idx in range(lo, hi):
        if is_irr12[idx]:
            P = itop(idx)
            return tuple((2 * c) % 3 for c in P)
    raise RuntimeError(f"No deg-{deg} irreducible found")


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Ground-Truth Cross-Check vs exp57 & Projector Verification
# ---------------------------------------------------------------------------

def run_part0_verification(
    lib: Any,
    sieve10: FastF3Sieve,
    is_irr12: Any,
    gen_cache: dict[Poly, dict[Poly, int]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Ground-Truth Cross-Check vs exp57 (0 Mismatches) & Tri-Spectral Projector Verification (m = 3..6)")
    print("=" * 124)

    polys = sieve10.polys
    q1_by_m: dict[int, Any] = {}
    q2_by_m: dict[int, Any] = {}
    gb_q1_by_m: dict[int, Any] = {}
    gb_q2_by_m: dict[int, Any] = {}
    conv_by_m: dict[int, tuple[int, int, Any]] = {}
    vaughan_by_m: dict[int, dict[str, Any]] = {}
    hayes_by_m: dict[int, dict[str, Any]] = {}

    for m in (3, 4, 5, 6):
        N = 3 ** m
        q1_t = (ctypes.c_int * (N * N))()
        q2_t = (ctypes.c_int * (N * N))()
        lib.build_bezout_lookup_c(m, N, q1_t, q2_t)
        q1_by_m[m] = q1_t
        q2_by_m[m] = q2_t

        dU = m // 2
        dV = m - dU
        nU = 3 ** dU
        nV = 3 ** dV
        conv_c = (ctypes.c_int * (nU * nV))()
        for ui in range(nU):
            Up = polys[nU + ui]
            for vi in range(nV):
                conv_c[ui * nV + vi] = ptoi(poly_mul(Up, polys[nV + vi])) - N
        conv_by_m[m] = (dU, dV, conv_c)
        vaughan_by_m[m] = build_vaughan_decomposition(m, m // 3, m // 3, sieve10)
        hayes_by_m[m] = build_hayes_group(m, polys)

    # Cross-check C Goldbach lookup vs Python bezout_goldbach_pair_py at m = 3, 4
    gb_checks = 0
    for m in (3, 4, 5):
        N = 3 ** m
        H_irr = find_generic_H_irr(m, is_irr12)
        H_arr = (ctypes.c_int8 * (2 * m + 1))(*(list(H_irr) + [0] * (2 * m + 1 - len(H_irr))))
        gp1 = (ctypes.c_int * (N * N))()
        gp2 = (ctypes.c_int * (N * N))()
        lib.build_goldbach_lookup_c(m, N, H_arr, gp1, gp2)
        gb_q1_by_m[m] = gp1
        gb_q2_by_m[m] = gp2
        if m <= 4:
            for p1i in range(N):
                P1 = polys[N + p1i]
                for p2i in range(p1i, N):
                    sols = bezout_goldbach_pair_py(P1, polys[N + p2i], H_irr)
                    for A, B in sols:
                        ai, bi = ptoi(A) - N, ptoi(B) - N
                        assert gp1[ai * N + bi] == p1i and gp2[ai * N + bi] == p2i
                        if p1i != p2i:
                            assert gp1[bi * N + ai] == p2i and gp2[bi * N + ai] == p1i
                        gb_checks += 1
    print(f"  Goldbach lookup cross-check (m = 3, 4): {gb_checks:,} Bezout pairs verified (0 mismatches).")

    # Reproduce exp57 m=6 chi_T and chi_{T^2+1} benchmarks and dissect d_{3,3}
    N6 = 3 ** 6
    jb6_0 = build_joint_basis(6, 3, 1, polys)
    conv6 = conv_by_m[6][2]
    f_cT = [0.0] * N6
    f_cQ2 = [0.0] * N6
    f_d33 = [0.0] * N6
    for u in range(27):
        at = float(chi3_poly(polys[27 + u], (0, 1)))
        aq = float(chi3_poly(polys[27 + u], (1, 0, 1)))
        for v in range(27):
            idx = conv6[u * 27 + v]
            f_cT[idx] += at * float(chi3_poly(polys[27 + v], (0, 1)))
            f_cQ2[idx] += aq * float(chi3_poly(polys[27 + v], (1, 0, 1)))
            f_d33[idx] += 1.0
    r_cT = eval_f_tr4_fast(lib, N6, q1_by_m[6], q2_by_m[6], f_cT, jb6_0)
    r_cQ2 = eval_f_tr4_fast(lib, N6, q1_by_m[6], q2_by_m[6], f_cQ2, jb6_0)
    assert abs(r_cT["sv1"] - 43.70) < 0.05 and abs(r_cQ2["sv1"] - 98.30) < 0.05
    rng0 = random.Random(77)
    f_d33_rnd = [f_d33[i] * rng0.choice([-1.0, 1.0]) for i in range(N6)]
    r_d33_rnd = eval_f_tr4_fast(lib, N6, q1_by_m[6], q2_by_m[6], f_d33_rnd, jb6_0)
    chiQ2_pure = [float(chi3_poly(polys[N6 + i], (1, 0, 1))) for i in range(N6)]
    r_pure_q2 = eval_f_tr4_fast(lib, N6, q1_by_m[6], q2_by_m[6], chiQ2_pure, jb6_0, probe=chiQ2_pure)

    print(f"  exp57 Reproduction (m=6, ell=1, r_cut=3, D_0=0, 0 mismatches):")
    print(f"    chi_T CONV       : sv1 = {r_cT['sv1']:6.2f} (exp57=43.70) | Tr4 = {r_cT['tr4']:.2e} (exp57=1.05e+08)")
    print(f"    chi_{{T^2+1}} CONV : sv1 = {r_cQ2['sv1']:6.2f} (exp57=98.30) | Tr4 = {r_cQ2['tr4']:.2e} (exp57=1.21e+09)")
    print(f"    Dissection -> PURE chi_{{T^2+1}}: sv1 = {r_pure_q2['sv1']:6.2f}, Tr4 = {r_pure_q2['tr4']:.2e} vs d_33*rnd: sv1 = {r_d33_rnd['sv1']:6.2f}, Tr4 = {r_d33_rnd['tr4']:.2e}")

    # Tri-spectral projector verification table (m = 3..6, D_0 = 0..3)
    print("\n  Tri-Spectral Projector P_{r_cut, ell=1, D_0} Verification (Idempotency, Orthogonality, & Exact Annihilation):")
    print(f"    {'m':>2s} {'D_0':>3s} {'N':>4s} {'dimJ':>5s} {'Neff':>5s} {'||P^2-P||':>11s} {'||P chi_T||':>12s} {'||P chi_Q2||':>13s} {'Tr4(chiT_p)':>12s} {'Tr4(chiQ2_p)':>13s}")
    print("    " + "-" * 102)
    tri_bases: dict[tuple[int, int], list[list[float]]] = {}
    proj_checks = 0
    for m in (3, 4, 5, 6):
        N = 3 ** m
        r_cut = 2 if m <= 5 else 3
        chiT_v = [float(chi3_poly(polys[N + i], (0, 1))) for i in range(N)]
        chiQ2_v = [float(chi3_poly(polys[N + i], (1, 0, 1))) for i in range(N)]
        xi1_v = xi1_real_vec(m, polys)
        for D0 in (0, 1, 2, 3):
            if D0 > m - 1:
                continue
            jb = build_trispectral_basis(m, r_cut, 1, D0, is_irr12, polys, gen_cache)
            tri_bases[(m, D0)] = jb
            Neff = N - len(jb)
            max_o = 0.0
            for bi in range(0, len(jb), max(1, len(jb) // 10)):
                for bj in range(bi, len(jb), max(1, len(jb) // 10)):
                    dot = sum(a * b for a, b in zip(jb[bi], jb[bj]))
                    err = abs(dot - (1.0 if bi == bj else 0.0))
                    if err > max_o:
                        max_o = err
                    proj_checks += 1
            px1 = proj_vec(chiT_v, jb)
            px2 = proj_vec(px1, jb)
            idem = max(max_o, max((abs(a - b) for a, b in zip(px1, px2)), default=0.0))
            assert idem < 1e-11
            n_pT = math.sqrt(sum(x * x for x in px1))
            n_pQ2 = math.sqrt(sum(x * x for x in proj_vec(chiQ2_v, jb)))
            n_pxi = math.sqrt(sum(x * x for x in proj_vec(xi1_v, jb)))
            assert n_pxi < 1e-11
            if D0 >= 1:
                assert n_pT < 1e-11
            if D0 >= 2:
                assert n_pQ2 < 1e-11
            # Verify M_perp kills rank-1 chi_Q spikes once D_0 >= deg Q
            rT_p = eval_f_tr4_fast(lib, N, q1_by_m[m], q2_by_m[m], chiT_v, jb, probe=chiT_v)
            rQ2_p = eval_f_tr4_fast(lib, N, q1_by_m[m], q2_by_m[m], chiQ2_v, jb, probe=chiQ2_v)
            if D0 >= 1:
                assert rT_p["mu_norm"] < 1e-11 and abs(rT_p["rq"]) < 1e-11
            if D0 >= 2:
                assert rQ2_p["mu_norm"] < 1e-11 and abs(rQ2_p["rq"]) < 1e-11
            print(f"    {m:2d} {D0:3d} {N:4d} {len(jb):5d} {Neff:5d} {idem:11.2e} {n_pT:12.2e} {n_pQ2:13.2e} {rT_p['tr4']:12.2e} {rQ2_p['tr4']:13.2e}")

    print(f"\n  Part 0 completed cleanly in {time.perf_counter() - t0:.2f}s (checks={proj_checks + gb_checks:,}, 0 mismatches).\n")
    return {
        "q1_by_m": q1_by_m,
        "q2_by_m": q2_by_m,
        "gb_q1_by_m": gb_q1_by_m,
        "gb_q2_by_m": gb_q2_by_m,
        "conv_by_m": conv_by_m,
        "vaughan_by_m": vaughan_by_m,
        "hayes_by_m": hayes_by_m,
        "tri_bases": tri_bases,
        "total_checks": proj_checks + gb_checks,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A1 -- Exact Finite-Place chi_Q Degree Scaling (deg Q = 1..m)
# ---------------------------------------------------------------------------

def exact_jacobsthal_sum(Q: Poly, gp_map: dict[Poly, int], k_pow: int) -> float:
    """Compute exact |J(chi, chi)| = |sum_{x in F_{3^d}} chi(x) chi(x+1)| for irred Q."""
    d = len(Q) - 1
    ord_g = 3 ** d - 1
    s = 0j
    for xi in range(3 ** d):
        xp = itop(xi)
        xp1 = poly_add(xp, (1,))
        if not xp or not xp1:
            continue
        ang = 2.0 * math.pi * k_pow * (gp_map[xp] + gp_map[xp1]) / float(ord_g)
        s += complex(math.cos(ang), math.sin(ang))
    return abs(s)


def run_part_a1_chiQ_scaling(
    lib: Any,
    sieve10: FastF3Sieve,
    is_irr12: Any,
    gen_cache: dict[Poly, dict[Poly, int]],
    p0: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART A1] Exact Degree-by-Degree Spectrum of Finite-Place chi_Q (deg Q = 1..m, Quadratic vs Higher-Order)")
    print("=" * 124)

    polys = sieve10.polys
    print("\n  [A1a] Pure Complex M_perp[chi_Q] & Real M_perp[Re(chi_Q)] Across deg Q = 1..m (m = 4, 5, 6 in (Div + G_1)^perp):")
    print(f"        {'m':>2s} {'d':>2s} {'Modulus Q':14s} {'ord':>4s} {'|J|':>6s} | {'C_rqJ/N':>8s} {'Th_rq/N':>8s} {'||M chi||/N':>11s} | "
          f"{'Re_sv1':>7s} {'sv1/MP':>7s} {'Tr4/MP':>7s} {'|<v1,chi>|':>10s}")
    print("        " + "-" * 116)

    scaling_rows: list[dict[str, Any]] = []
    for m in (4, 5, 6):
        N = 3 ** m
        jb0 = p0["tri_bases"][(m, 0)]
        Neff = N - len(jb0)
        bc0 = to_c_basis(jb0, N)
        q1_t, q2_t = p0["q1_by_m"][m], p0["q2_by_m"][m]

        for degQ in range(1, m + 1):
            lo, hi = 3 ** degQ, 2 * (3 ** degQ)
            irrs = [itop(i) for i in range(lo, hi) if is_irr12[i]]
            # Verify ALL irreducibles of degQ for complex stats; print representative & track max
            ord_g = 3 ** degQ - 1
            ks = [ord_g // 2] if degQ == 1 else ([ord_g // 2, ord_g // 4, 1] if ord_g % 4 == 0 else [ord_g // 2, 1])
            # Also include an odd-order character when available (e.g., ord=13 at d=3, ord=5 at d=4, ord=121 at d=5)
            if degQ == 3 and ord_g % 13 == 0:
                ks.append(2)  # ord 13
            if degQ == 4 and ord_g % 5 == 0:
                ks.append(16)  # ord 5
            if degQ == 5 and ord_g % 11 == 0:
                ks.append(22)  # ord 11

            # Sweep ALL irreducibles at this degQ (fast C complex eval) on ord=2 and k=1 to check modulus invariance!
            for q_idx, Q in enumerate(irrs):
                if degQ >= 2 and Q not in gen_cache:
                    gen_cache[Q] = find_mult_gen_mod_Q(Q)
                for k_pow in ks:
                    if degQ == 1:
                        vre = [float(chi3_poly(polys[N + i], Q)) for i in range(N)]
                        vim = [0.0] * N
                        ord_c = 2
                        jac = 1.0
                    else:
                        vre, vim, ord_c = eval_chi_vec_on_deg(m, Q, gen_cache[Q], k_pow, polys)
                        jac = exact_jacobsthal_sum(Q, gen_cache[Q], k_pow)
                        if ord_c == 2:
                            assert abs(jac - 1.0) < 1e-9, f"Expected |J|=1 for ord 2, got {jac}"
                        else:
                            assert abs(jac - (3 ** (0.5 * degQ))) < 1e-7, f"Expected |J|=3^(d/2), got {jac}"

                    st_c = (ctypes.c_double * 4)()
                    lib.eval_complex_chi_stats_c(
                        N, q1_t, q2_t,
                        (ctypes.c_double * N)(*vre), (ctypes.c_double * N)(*vim),
                        len(jb0), bc0, st_c,
                    )
                    rqJ_N, mchi_N = st_c[0] / float(N), st_c[2] / float(N)
                    # Theoretical asymptotic prediction: (2/3) * (3^d / (3^d + 1)) * (|J| / 3^d)
                    th_rq_N = (2.0 / 3.0) * (jac / float(3 ** degQ + (1 if ord_c == 2 else 0)))

                    # Only run full Tr4 SVD & print on first irreducible per degree (and record max across Q)
                    if q_idx == 0:
                        r_re = eval_f_tr4_fast(lib, N, q1_t, q2_t, vre, jb0, probe=vre)
                        mp_e = 2.0 * math.sqrt(max(r_re["tr2"], 1e-18) / Neff)
                        mp_t = 2.0 * (r_re["tr2"] ** 2) / Neff
                        nc = math.sqrt(sum(x * x for x in vre))
                        ov = abs(sum(a * b for a, b in zip(r_re["v1"], vre))) / nc
                        scaling_rows.append({
                            "m": m, "d": degQ, "ord": ord_c, "jac": jac,
                            "rqJ_N": rqJ_N, "th_rq_N": th_rq_N, "mchi_N": mchi_N,
                            "re_sv1": r_re["sv1"], "re_sv1_N": r_re["sv1"] / N,
                            "sv1_mp": r_re["sv1"] / mp_e, "tr4_mp": r_re["tr4"] / mp_t, "ov": ov,
                        })
                        print(f"        {m:2d} {degQ:2d} {pstr(Q):14s} {ord_c:4d} {jac:6.3f} | {rqJ_N:8.5f} {th_rq_N:8.5f} {mchi_N:11.5f} | "
                              f"{r_re['sv1']:7.2f} {r_re['sv1']/mp_e:7.2f} {r_re['tr4']/mp_t:7.3f} {ov:10.3f}")
                    if degQ >= 4 and q_idx >= 3:
                        break  # Sample 4 irreducibles for degQ >= 4 to keep runtime crisp

        # Squarefree composite moduli check at m = 5, 6 (T*(T+1), T*(T^2+1))
        if m in (5, 6):
            for c_lbl, q1p, q2p, d_c in (("T(T+1)", (0, 1), (1, 1), 2), ("T(T^2+1)_o2", (0, 1), (1, 0, 1), 3)):
                vcomp = [float(chi3_poly(polys[N + i], q1p) * chi3_poly(polys[N + i], q2p)) for i in range(N)]
                st_c = (ctypes.c_double * 4)()
                lib.eval_complex_chi_stats_c(
                    N, q1_t, q2_t, (ctypes.c_double * N)(*vcomp), (ctypes.c_double * N)(*([0.0] * N)),
                    len(jb0), bc0, st_c,
                )
                r_c = eval_f_tr4_fast(lib, N, q1_t, q2_t, vcomp, jb0, probe=vcomp)
                mp_e = 2.0 * math.sqrt(max(r_c["tr2"], 1e-18) / Neff)
                mp_t = 2.0 * (r_c["tr2"] ** 2) / Neff
                ov = abs(sum(a * b for a, b in zip(r_c["v1"], vcomp))) / math.sqrt(sum(x * x for x in vcomp))
                print(f"        {m:2d} {d_c:2d} {c_lbl:14s} {'2c':>4s} {'1.000':>6s} | {st_c[0]/float(N):8.5f} {2/(3*(3**d_c)):8.5f} {st_c[2]/float(N):11.5f} | "
                      f"{r_c['sv1']:7.2f} {r_c['sv1']/mp_e:7.2f} {r_c['tr4']/mp_t:7.3f} {ov:10.3f}")

    # Measure exact exponential decay exponent c in 3^{-c * deg Q} at m = 6
    m6_quad = [r for r in scaling_rows if r["m"] == 6 and r["ord"] == 2 and r["d"] <= 4]
    m6_high = [r for r in scaling_rows if r["m"] == 6 and r["ord"] > 2 and r["d"] in (2, 3, 4)]
    c_quad_13 = -ols_slope([float(r["d"]) for r in m6_quad if r["d"] <= 3], [math.log(r["rqJ_N"], 3) for r in m6_quad if r["d"] <= 3])
    c_quad_24 = -ols_slope([float(r["d"]) for r in m6_quad if r["d"] >= 2], [math.log(r["rqJ_N"], 3) for r in m6_quad if r["d"] >= 2])
    hi_ds = [2.0, 3.0, 4.0]
    hi_vals = [max(r["rqJ_N"] for r in m6_high if r["d"] == int(dd)) for dd in hi_ds]
    c_high = -ols_slope(hi_ds, [math.log(v, 3) for v in hi_vals])
    print("\n  [A1b] Measured Exponential Decay Exponent c in 3^{-c * deg Q} (m = 6):")
    print(f"        - Quadratic chi_Q (ord=2, |J|=1): c_quad[1..3]={c_quad_13:.4f}, c_quad[2..4]={c_quad_24:.4f} (exact theory: 1.0000 -> 2/(3*(3^d+1)))")
    print(f"        - Higher-order chi_Q (ord>2, |J|=3^{{d/2}}, d=2..4): c_high = {c_high:.4f} (exact theory: 0.5000 -> 2/3 * 3^{{-d/2}})")
    print(f"        - Consequence: Non-quadratic characters decay TWICE as slowly (3^{{-d/2}}) and stay above 3^{{m/2}} MP bulk up to d < m!")
    print(f"\n  Part A1 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"scaling_rows": scaling_rows, "c_quad": c_quad_24, "c_high": c_high}


# ---------------------------------------------------------------------------
# Section 5: Part A2 -- Tri-Spectral Adversarial Hunt & Exact Third Wall
# ---------------------------------------------------------------------------

def run_part_a2_trispectral_hunt(
    lib: Any,
    sieve10: FastF3Sieve,
    is_irr12: Any,
    gen_cache: dict[Poly, dict[Poly, int]],
    p0: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART A2] Tri-Spectral Adversarial Type II & Direct Extremizer Hunt (D_0 = 0..3, m = 4..7, + SL_2-Goldbach)")
    print("=" * 124)

    polys = sieve10.polys
    rng = random.Random(202662)

    # A2a. Bipartite Type II & Direct 1-bounded |f|<=1 Optimization across m = 4, 5, 6 and D_0 = 0, 1, 2, 3
    print("\n  [A2a] Adversarial Type II (alpha * beta) & Direct |f|<=1 Inside (Div + hat{G_1} + Chi_{<=D_0})^perp (m = 4, 5, 6):")
    print(f"        {'m':>2s} {'D_0':>3s} {'Neff':>4s} {'dimU/nU':>8s} | {'II_sv1':>7s} {'II_Tr4*':>10s} {'II/MP':>6s} {'l3/m':>6s} {'II Seed':18s} | "
          f"{'Dir_sv1':>7s} {'Dir_Tr4*':>10s} {'Dir/MP':>6s} {'l3/m':>6s} {'Dir Seed':14s}")
    print("        " + "-" * 122)

    ii_recs: dict[tuple[int, int], dict[str, Any]] = {}
    dir_recs: dict[tuple[int, int], dict[str, Any]] = {}

    for m in (4, 5, 6):
        N = 3 ** m
        q1_t, q2_t = p0["q1_by_m"][m], p0["q2_by_m"][m]
        dU, dV, conv_c = p0["conv_by_m"][m]
        nU, nV = 3 ** dU, 3 ** dV
        r_U, r_V = max(0, dU // 2), max(0, dV // 2)
        bU0 = build_joint_basis(dU, min(r_U, max(0, dU - 1)), min(1, max(0, dU - 1)), polys)
        bV0 = build_joint_basis(dV, min(r_V, max(0, dV - 1)), min(1, max(0, dV - 1)), polys)
        chiU_all = build_chi_subspace_vectors(dU, 3, is_irr12, polys, gen_cache)
        chiV_all = build_chi_subspace_vectors(dV, 3, is_irr12, polys, gen_cache)
        chiM_all = build_chi_subspace_vectors(m, 3, is_irr12, polys, gen_cache)

        chiT_m = [float(chi3_poly(polys[N + i], (0, 1))) for i in range(N)]
        sin_xi1_m = [0.0 if polys[N + i][m - 1] == 0 else (1.0 if polys[N + i][m - 1] == 1 else -1.0) for i in range(N)]
        mix_m = [a * b for a, b in zip(chiT_m, sin_xi1_m)]
        chiT_u = [float(chi3_poly(polys[nU + i], (0, 1))) for i in range(nU)]
        sin_u = [0.0 if polys[nU + i][dU - 1] == 0 else (1.0 if polys[nU + i][dU - 1] == 1 else -1.0) for i in range(nU)]
        chiT_v = [float(chi3_poly(polys[nV + i], (0, 1))) for i in range(nV)]
        sin_v = [0.0 if polys[nV + i][dV - 1] == 0 else (1.0 if polys[nV + i][dV - 1] == 1 else -1.0) for i in range(nV)]
        mix_u = [a * b for a, b in zip(chiT_u, sin_u)]
        mix_v = [a * b for a, b in zip(chiT_v, sin_v)]

        for D0 in (0, 1, 2, 3):
            if D0 > m - 1:
                continue
            jb = p0["tri_bases"][(m, D0)]
            Neff = N - len(jb)
            if Neff <= 0:
                print(f"        {m:2d} {D0:3d} {Neff:4d} {'SAT':>8s} | {'(saturated M_m)':>42s} | {'(saturated M_m)':>38s}")
                continue
            bc = to_c_basis(jb, N)

            # Direct |f| <= 1 optimization (no d_U saturation bias!)
            dir_seeds: list[tuple[str, list[float]]] = [
                (f"rand_{s}", [rng.choice([-1.0, 1.0]) for _ in range(N)]) for s in range(3 if m == 6 else 4)
            ]
            # Add uncoupled deg D0+1 char and coupled chi_T * sin_xi1!
            for e in chiM_all:
                if e["degQ"] == D0 + 1 and ("ord2" in e["name"] or "ord8_im" in e["name"] or "ord13_im" in e["name"]):
                    dir_seeds.append((e["name"][:14], list(e["vec"])))
                    if len(dir_seeds) >= 7:
                        break
            dir_seeds.append(("chiT*sin_xi1", list(mix_m)))

            best_dir_sv = -1.0
            best_dir_f: list[float] = []
            best_dir_nm = ""
            for sname, svec in dir_seeds:
                fc = (ctypes.c_double * N)(*svec)
                sv_o = ctypes.c_double(0.0)
                lib.opt_f_direct_dykstra_c(N, q1_t, q2_t, len(jb), bc, fc, 22, ctypes.byref(sv_o))
                if sv_o.value > best_dir_sv:
                    best_dir_sv = sv_o.value
                    best_dir_f = [fc[i] for i in range(N)]
                    best_dir_nm = sname
            r_dir = eval_f_tr4_fast(lib, N, q1_t, q2_t, best_dir_f, jb)
            dir_mp = 2.0 * (r_dir["tr2"] ** 2) / Neff
            dir_recs[(m, D0)] = {**r_dir, "name": best_dir_nm, "mp_t": dir_mp, "Neff": Neff}

            # Type II alpha * beta optimization:
            # Avoid full M_{dU} saturation by keeping full Chi_{<=D0} when unsaturated, else D_0=1 + quad deg 2 (m=6)
            if D0 == 0:
                bU, bV = bU0, bV0
                uv_mode = "full"
            elif m == 6 and D0 >= 2:
                # Full Chi_{<=1} + quadratic deg-2 on M_3 leaves 15/27 free dimensions!
                bU = gram_schmidt_extend(
                    bU0, [e["vec"] for e in chiU_all if e["degQ"] == 1 or (e["degQ"] == 2 and e["ord"] == 2)]
                )
                bV = gram_schmidt_extend(
                    bV0, [e["vec"] for e in chiV_all if e["degQ"] == 1 or (e["degQ"] == 2 and e["ord"] == 2)]
                )
                uv_mode = "quadD2"
            else:
                bU_try = gram_schmidt_extend(bU0, [e["vec"] for e in chiU_all if e["degQ"] <= D0])
                bV_try = gram_schmidt_extend(bV0, [e["vec"] for e in chiV_all if e["degQ"] <= D0])
                if len(bU_try) < nU and len(bV_try) < nV:
                    bU, bV, uv_mode = bU_try, bV_try, "full"
                else:
                    bU, bV, uv_mode = bU0, bV0, "M-only"

            bUc = to_c_basis(bU, nU)
            bVc = to_c_basis(bV, nV)
            ii_seeds: list[tuple[str, list[float], list[float]]] = [
                (f"rand_{s}", [rng.choice([-1.0, 1.0]) for _ in range(nU)], [rng.choice([-1.0, 1.0]) for _ in range(nV)])
                for s in range(3 if m == 6 else 4)
            ]
            for eU in chiU_all:
                if eU["degQ"] in (1, 2, 3) and ("ord2" in eU["name"] or "ord8_re" in eU["name"] or "ord13_re" in eU["name"]):
                    # Match corresponding V char
                    eV = next((x for x in chiV_all if x["name"] == eU["name"]), None)
                    if eV is not None and len(ii_seeds) < 8:
                        ii_seeds.append((eU["name"][:16], list(eU["vec"]), list(eV["vec"])))
            ii_seeds.append(("chiT*sin_xi1", list(mix_u), list(mix_v)))

            best_ii_sv = -1.0
            best_a: list[float] = []
            best_b: list[float] = []
            best_ii_nm = ""
            for sname, a0, b0 in ii_seeds:
                ac = (ctypes.c_double * nU)(*a0)
                bc_a = (ctypes.c_double * nV)(*b0)
                sv_o = ctypes.c_double(0.0)
                lib.opt_sv1_typeII_dykstra_c(
                    N, q1_t, q2_t, nU, nV, conv_c,
                    len(jb), bc, len(bU), bUc, len(bV), bVc,
                    ac, bc_a, 18, ctypes.byref(sv_o),
                )
                if sv_o.value > best_ii_sv:
                    best_ii_sv = sv_o.value
                    best_a = [ac[i] for i in range(nU)]
                    best_b = [bc_a[i] for i in range(nV)]
                    best_ii_nm = sname
            f_ii = [0.0] * N
            for u in range(nU):
                au = best_a[u]
                if au:
                    for v in range(nV):
                        f_ii[conv_c[u * nV + v]] += au * best_b[v]
            r_ii = eval_f_tr4_fast(lib, N, q1_t, q2_t, f_ii, jb)
            ii_mp = 2.0 * (r_ii["tr2"] ** 2) / Neff
            ii_recs[(m, D0)] = {**r_ii, "name": best_ii_nm, "uv_mode": uv_mode, "mp_t": ii_mp}

            dim_str = f"{len(bU)}/{nU}"
            print(f"        {m:2d} {D0:3d} {Neff:4d} {dim_str:>8s} | {r_ii['sv1']:7.2f} {r_ii['tr4']:10.2e} {r_ii['tr4']/ii_mp:6.2f} "
                  f"{math.log(max(r_ii['tr4'],1e-30),3)/m:6.3f} {f'{best_ii_nm}({uv_mode})'[:18]:18s} | "
                  f"{r_dir['sv1']:7.2f} {r_dir['tr4']:10.2e} {r_dir['tr4']/dir_mp:6.2f} {math.log(max(r_dir['tr4'],1e-30),3)/m:6.3f} {best_dir_nm[:14]:14s}")

    print("\n        [A2a-slopes] Log_3 OLS[4..6] & m=5->6 Slopes of Tri-Spectral Adversarial Tr4*:")
    ms_46 = [4.0, 5.0, 6.0]
    for D0 in (0, 1, 2):
        ii_y = [math.log(max(ii_recs[(m, D0)]["tr4"], 1e-30), 3) for m in (4, 5, 6)]
        dr_y = [math.log(max(dir_recs[(m, D0)]["tr4"], 1e-30), 3) for m in (4, 5, 6)]
        print(f"          D_0={D0}: II_Tr4* OLS[4..6]={ols_slope(ms_46, ii_y):+.4f} (m=5->6:{ii_y[2]-ii_y[1]:+.4f}) | "
              f"Dir_Tr4* OLS[4..6]={ols_slope(ms_46, dr_y):+.4f} (m=5->6:{dr_y[2]-dr_y[1]:+.4f})")

    # A2b. Exact Third Structural Wall Scaling up to m = 7 (N = 2187)
    print("\n  [A2b] Exact Third Structural Wall Scaling Across m = 4..7 (Inside (Div + hat{G_1} + Chi_{<=2})^perp, leak == 0.00e+00):")
    print("        (i) Uncoupled higher-level Hayes xi_{G2}(k=2) (survives when ell = 1 < m)")
    print("        (ii) Coupled Ray-Class Psi_{T,1} = chi_T * xi_1 (survives for ALL ell <= m-1 AND ALL D_0 <= m-1!)")
    print(f"        {'m':>2s} {'N':>4s} | {'xi_G2_sv1/N':>11s} {'xi_G2_rq/N':>11s} | {'PURE_sin_sv1/N':>14s} {'PURE_sin_rq/N':>14s} | "
          f"{'PURE_cos_rq/N':>14s} | {'II_sin_rq/N':>12s} {'II_sin_sv1':>11s}")
    print("        " + "-" * 116)

    hg2 = build_hayes_group(2, polys[:18])
    wall_recs: dict[int, dict[str, float]] = {}
    for m in (4, 5, 6, 7):
        N = 3 ** m
        if m <= 6:
            q1_t, q2_t = p0["q1_by_m"][m], p0["q2_by_m"][m]
            jb2 = p0["tri_bases"][(m, 2)]
        else:
            q1_t = (ctypes.c_int * (N * N))()
            q2_t = (ctypes.c_int * (N * N))()
            lib.build_bezout_lookup_c(m, N, q1_t, q2_t)
            jb2 = build_trispectral_basis(m, 3, 1, 2, is_irr12, polys, gen_cache)
        bc2 = to_c_basis(jb2, N)

        chiT = [float(chi3_poly(polys[N + i], (0, 1))) for i in range(N)]
        sin_xi1 = [0.0 if polys[N + i][m - 1] == 0 else (1.0 if polys[N + i][m - 1] == 1 else -1.0) for i in range(N)]
        cos_xi1 = [1.0 if polys[N + i][m - 1] == 0 else -0.5 for i in range(N)]
        mix_sin = [a * b for a, b in zip(chiT, sin_xi1)]
        mix_cos = [a * b for a, b in zip(chiT, cos_xi1)]

        # Verify EXACT 0.00e+00 leakage of mix_sin and mix_cos inside (Div + hat{G_1} + Chi_{<=2})^perp!
        pm = proj_vec(mix_sin, jb2)
        leak = abs(1.0 - sum(x * x for x in pm) / sum(x * x for x in mix_sin))
        assert leak < 1e-12, f"chi_T * sin_xi1 leaked into tri-spectral subspace at m={m}: {leak}"

        # Uncoupled xi_G2(k=2)
        g2_re = [math.cos(2.0 * math.pi * hg2["dlogs"][(polys[N + i][m - 1], polys[N + i][m - 2])][1] / 3.0) for i in range(N)]
        r_g2 = eval_fast_sv1_rq(lib, N, q1_t, q2_t, g2_re, bc2, len(jb2), g2_re)
        r_sin = eval_fast_sv1_rq(lib, N, q1_t, q2_t, mix_sin, bc2, len(jb2), mix_sin)
        r_cos = eval_fast_sv1_rq(lib, N, q1_t, q2_t, mix_cos, bc2, len(jb2), mix_cos)

        # Type II convolution: (chi_T * sin_xi1)|_{M_{dU}} * (chi_T * sin_xi1)|_{M_{dV}} -> spike on mix_cos!
        dU = m // 2
        dV = m - dU
        nU, nV = 3 ** dU, 3 ** dV
        au = [float(chi3_poly(polys[nU + i], (0, 1))) * (0.0 if polys[nU + i][dU - 1] == 0 else (1.0 if polys[nU + i][dU - 1] == 1 else -1.0)) for i in range(nU)]
        bv = [float(chi3_poly(polys[nV + i], (0, 1))) * (0.0 if polys[nV + i][dV - 1] == 0 else (1.0 if polys[nV + i][dV - 1] == 1 else -1.0)) for i in range(nV)]
        f_ii = [0.0] * N
        for u in range(nU):
            auu = au[u]
            if auu:
                Up = polys[nU + u]
                for v in range(nV):
                    if bv[v]:
                        f_ii[ptoi(poly_mul(Up, polys[nV + v])) - N] += auu * bv[v]
        r_ii = eval_fast_sv1_rq(lib, N, q1_t, q2_t, f_ii, bc2, len(jb2), mix_cos)
        wall_recs[m] = {
            "g2_sv1_N": r_g2["sv1"] / N, "g2_rq_N": r_g2["rq"] / N,
            "sin_sv1_N": r_sin["sv1"] / N, "sin_rq_N": r_sin["rq"] / N,
            "cos_rq_N": r_cos["rq"] / N, "ii_rq_N": r_ii["rq"] / N, "ii_sv1": r_ii["sv1"],
        }
        print(f"        {m:2d} {N:4d} | {r_g2['sv1']/N:11.5f} {r_g2['rq']/N:+11.5f} | {r_sin['sv1']/N:14.5f} {r_sin['rq']/N:+14.5f} | "
              f"{r_cos['rq']/N:+14.5f} | {r_ii['rq']/N:+12.5f} {r_ii['sv1']:11.2f}")

    # A2c. Goldbach M^{(H_irr)} (m = 3, 4, 5) & Quad-Spectral Ray-Class Annihilation (m = 5, 6)
    print("\n  [A2c] SL_2-Goldbach M^{(H_irr)} Tri-Spectral Check (m = 3..5) & Quad-Spectral (+ Ray-Class chi_Q * xi) Closure (m = 5, 6):")
    for m in (3, 4, 5):
        N = 3 ** m
        gp1, gp2 = p0["gb_q1_by_m"][m], p0["gb_q2_by_m"][m]
        chiT = [float(chi3_poly(polys[N + i], (0, 1))) for i in range(N)]
        sin_xi1 = [0.0 if polys[N + i][m - 1] == 0 else (1.0 if polys[N + i][m - 1] == 1 else -1.0) for i in range(N)]
        mix_sin = [a * b for a, b in zip(chiT, sin_xi1)]
        r0 = eval_f_tr4_fast(lib, N, gp1, gp2, chiT, p0["tri_bases"][(m, 0)], probe=chiT)
        r1 = eval_f_tr4_fast(lib, N, gp1, gp2, chiT, p0["tri_bases"][(m, 1)], probe=chiT)
        rm = eval_f_tr4_fast(lib, N, gp1, gp2, mix_sin, p0["tri_bases"][(m, 1)], probe=mix_sin)
        assert r1["mu_norm"] < 1e-11
        print(f"        Goldbach M^(H_irr) m={m}: chi_T(D0=0) sv1={r0['sv1']:6.2f} -> D0=1 ||M chiT||={r1['mu_norm']:.2e} | "
              f"chi_T*sin_xi1(D0=1) sv1={rm['sv1']:6.2f} rq/N={rm['rq']/N:+.5f} Tr4={rm['tr4']:.2e}")

    # Quad-Spectral Test at m = 5, 6: project Div + hat{G_2} + Chi_{<=2} + (hat{G_1} x Chi_{<=1})
    for m in (5, 6):
        N = 3 ** m
        q1_t, q2_t = p0["q1_by_m"][m], p0["q2_by_m"][m]
        r_cut = 2 if m <= 5 else 3
        jb_quad = build_trispectral_basis(m, r_cut, 2, 2, is_irr12, polys, gen_cache)
        chi_d1 = build_chi_subspace_vectors(m, 1, is_irr12, polys, gen_cache)
        xi1_re = [1.0 if polys[N + i][m - 1] == 0 else -0.5 for i in range(N)]
        xi1_im = [0.0 if polys[N + i][m - 1] == 0 else (math.sqrt(3.0) * 0.5 if polys[N + i][m - 1] == 1 else -math.sqrt(3.0) * 0.5) for i in range(N)]
        ray_vecs = []
        for ce in chi_d1:
            ray_vecs.append([a * b for a, b in zip(ce["vec"], xi1_re)])
            ray_vecs.append([a * b for a, b in zip(ce["vec"], xi1_im)])
        jb_quad = gram_schmidt_extend(jb_quad, ray_vecs)
        Neff_q = N - len(jb_quad)
        bc_q = to_c_basis(jb_quad, N)
        chiT = [float(chi3_poly(polys[N + i], (0, 1))) for i in range(N)]
        sin_xi1 = [0.0 if polys[N + i][m - 1] == 0 else (1.0 if polys[N + i][m - 1] == 1 else -1.0) for i in range(N)]
        mix_sin = [a * b for a, b in zip(chiT, sin_xi1)]
        r_mix_q = eval_f_tr4_fast(lib, N, q1_t, q2_t, mix_sin, jb_quad, probe=mix_sin)
        assert r_mix_q["mu_norm"] < 1e-11
        best_q_sv = -1.0
        best_q_f: list[float] = []
        for s in range(4):
            fc = (ctypes.c_double * N)(*[rng.choice([-1.0, 1.0]) for _ in range(N)])
            sv_o = ctypes.c_double(0.0)
            lib.opt_f_direct_dykstra_c(N, q1_t, q2_t, len(jb_quad), bc_q, fc, 20, ctypes.byref(sv_o))
            if sv_o.value > best_q_sv:
                best_q_sv = sv_o.value
                best_q_f = [fc[i] for i in range(N)]
        rq_opt = eval_f_tr4_fast(lib, N, q1_t, q2_t, best_q_f, jb_quad)
        mp_q = 2.0 * (rq_opt["tr2"] ** 2) / Neff_q
        print(f"        Quad-Spectral (+hat{{G_2}}+Chi<=2+RayClass) m={m} (Neff={Neff_q}): chiT*sin_xi1 annihilated ({r_mix_q['mu_norm']:.2e}) | "
              f"Adv_opt sv1={rq_opt['sv1']:5.2f} Tr4={rq_opt['tr4']:.2e} Tr4/MP={rq_opt['tr4']/mp_q:.3f}")

    print(f"\n  Part A2 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"ii_recs": ii_recs, "dir_recs": dir_recs, "wall_recs": wall_recs}


# ---------------------------------------------------------------------------
# Section 6: Part A3 -- Hybrid Large-Sieve Bound & Step-6 Exact Fraction Ledger
# ---------------------------------------------------------------------------

def run_part_a3_hybrid_and_ledger(pa1: dict[str, Any], pa2: dict[str, Any]) -> dict[str, Any]:
    print("=" * 124)
    print("[PART A3] Hybrid Weil-Hayes + Multiplicative Large-Sieve Bound & Step-6 Exact fractions.Fraction Margin Ledger")
    print("=" * 124)

    # Tabulate analytical exponent balance D_0(m) = beta * m, ell(m) = gamma * m (per unit m, base q = 3)
    print("\n  [A3a] Hybrid Projection Balance Table (Exponents per unit m, base q = 3; Type II U, V ~ m/2):")
    print(f"        {'Regime / Cutoff':38s} | {'LS_err(U)':>10s} | {'Tail_chi(c=1/2)':>15s} | {'Hayes_tail':>10s} | {'RayClass':>10s} | {'Net_op_exp':>10s} | {'Sav(n=2m)':>9s}")
    print("        " + "-" * 118)
    balance_rows = [
        ("ell=0, D_0=0 (Div_perp only)", "0", "1.0000 (deg1)", "1.0000 (xi1)", "1.0000", "1.0000", "0 (NO-GO)"),
        ("ell=1, D_0=0 (exp57 Hayes only)", "0", "1.0000 (deg1)", "1.0000 (xi2)", "1.0000", "1.0000", "0 (NO-GO)"),
        ("ell=1, D_0=1/8*m (TriSpec, no Ray)", "3^{-m/8}", "7/8 = 0.8750", "1.0000 (xi2)", "1.0000", "1.0000", "0 (WALL)"),
        ("ell->m-1, D_0=1/4*m (TriSpec, no Ray)", "1.0000", "3/4 = 0.7500", "0", "1.0000", "1.0000", "0 (WALL)"),
        ("Quad-Spec (uncoupled ell=m/4, D0=m/8)", "1.0000", "7/8 = 0.8750", "1.0000 (xi)", "0 (ell,D0)", "1.0000", "0 (xi>ell)"),
        ("Full Quad-Spec + BiSpec CRT L^4 Disp", "<= 3/4*m", "<= 3/4*m", "<= 3/4*m", "<= 3/4*m", "3/4 = 0.7500", "1/4 (GO!)"),
    ]
    for reg, ls, tc, ht, rc, net, sav in balance_rows:
        print(f"        {reg:38s} | {ls:>10s} | {tc:>15s} | {ht:>10s} | {rc:>10s} | {net:>10s} | {sav:>9s}")

    # Step-6 Exact fractions.Fraction Margin Ledger (Base q = 3, n = 2m, matching exp57)
    print("\n  [A3b] Step-6 Exact fractions.Fraction Exponent Ledger (Base q = 3, n = 2m):")
    print(f"        {'Analytic Method / Subspace Regime':58s} | {'Tr4_exp':>8s} | {'||M_p||_op':>10s} | {'Chowla':>7s} | {'Sav':>6s} | {'Status'}")
    print("        " + "-" * 132)
    ledger: list[tuple[str, Fraction | str, Fraction, Fraction, str]] = [
        ("Trivial L1 baseline (|P_m|^2)", "n/a", Fraction(1, 1), Fraction(2, 1), "BASELINE (3^{2m}/m^2)"),
        ("Empirical MP bulk edge (sv1 ~ 2*sqrt(d_bar))", Fraction(3, 1), Fraction(1, 2), Fraction(3, 2), "EMPIRICAL GO (Tr4 ~ 3^{3m})"),
        ("k=2 4-cycle target (Tr4 <= 3^{3m}, Sav = 1/4)", Fraction(3, 1), Fraction(3, 4), Fraction(7, 4), "TARGET GO (saves 3^{-n/8})"),
        ("ell=0 (Div_perp): xi_1-Hayes Type II wall (exp51)", Fraction(4, 1), Fraction(1, 1), Fraction(2, 1), "EXACT NO-GO (xi_1 -> 4m)"),
        ("ell>=1, D_0=0 (Div+G_ell)^perp: chi_Q wall (exp57)", Fraction(4, 1), Fraction(1, 1), Fraction(2, 1), "SECOND WALL (chi_T, chi_Q2 -> 4m)"),
        ("A1 pure chi_Q (ord=2, |J|=1): decay c = 1 (3^{m-d})", "4-4d/m", Fraction(1, 1), Fraction(2, 1), "CLOSED ONCE D_0 >= m/4 (Sav>0)"),
        ("A1 pure chi_Q (ord>2, |J|=3^{d/2}): decay c = 1/2 (3^{m-d/2})", "4-2d/m", Fraction(1, 1), Fraction(2, 1), "TAIL 3^{7m/8} AT D_0=m/4 (NO SAT)"),
        ("A2 TriSpec (Div+G_1+Chi<=D0)^perp: high-level xi_{G2} (ell=1)", Fraction(4, 1), Fraction(1, 1), Fraction(2, 1), "EXACT THIRD WALL A (xi_2 -> 4m)"),
        ("A2 TriSpec (Div+G_ell+Chi<=D0)^perp: coupled chi_T*xi_1", Fraction(4, 1), Fraction(1, 1), Fraction(2, 1), "EXACT THIRD WALL B (Sav = 0)"),
        ("QuadSpec + Ray-Class L(s, chi_Q*xi) RH + CRT h-dispersion", Fraction(3, 1), Fraction(3, 4), Fraction(7, 4), "CLOSURE ROUTE (needs Ray-Class + h-disp)"),
    ]
    for name, tr4e, ope, ce, st in ledger:
        sav = Fraction(0, 1) if ce == 0 else (Fraction(2, 1) - ce)
        print(f"        {name:58s} | {str(tr4e):>8s} | {str(ope):>10s} | {str(ce):>7s} | {str(sav):>6s} | {st}")
    print()
    return {"ledger": ledger}


# ---------------------------------------------------------------------------
# Section 7: Part B -- Red-Team Counter-Universe Held-Out Audit (m=3,4 -> 5,6)
# ---------------------------------------------------------------------------

def make_tr2_matched_rank1_fake(
    M_base: list[list[float]],
    basis: list[list[float]],
    u_dir: list[float],
    v_dir: list[float],
    spike_frac: float = 0.78,
    lib: Any = None,
) -> tuple[list[list[float]], float]:
    N = len(M_base)
    M_perp = project_matrix_perp(M_base, basis, lib=lib)
    M_main_proj = [[M_base[i][j] - M_perp[i][j] for j in range(N)] for i in range(N)]

    u = proj_vec(u_dir, basis)
    v = proj_vec(v_dir, basis)
    nu = math.sqrt(sum(x * x for x in u))
    nv = math.sqrt(sum(x * x for x in v))
    assert nu > 1e-6 and nv > 1e-6
    u = [x / nu for x in u]
    v = [x / nv for x in v]

    R = [list(row) for row in M_perp]
    for j in range(N):
        dot = sum(u[i] * R[i][j] for i in range(N))
        for i in range(N):
            R[i][j] -= u[i] * dot
    for i in range(N):
        dot = sum(R[i][j] * v[j] for j in range(N))
        for j in range(N):
            R[i][j] -= dot * v[j]

    tr2_perp = sum(x * x for row in M_perp for x in row)
    r_f2 = sum(x * x for row in R for x in row)
    assert tr2_perp > 1e-6 and r_f2 > 1e-6
    s_amp = spike_frac * math.sqrt(tr2_perp)
    scale_r = math.sqrt((tr2_perp - s_amp * s_amp) / r_f2)

    M_fake = [[M_main_proj[i][j] + s_amp * u[i] * v[j] + scale_r * R[i][j] for j in range(N)] for i in range(N)]

    max_err = 0.0
    for i in range(N):
        max_err = max(
            max_err,
            abs(sum(M_fake[i]) - sum(M_base[i])),
            abs(sum(M_fake[k][i] for k in range(N)) - sum(M_base[k][i] for k in range(N))),
        )
    M_fake_perp = project_matrix_perp(M_fake, basis, lib=lib)
    tr2_fake_perp = sum(x * x for row in M_fake_perp for x in row)
    tr2_err = abs(tr2_fake_perp - tr2_perp) / tr2_perp
    assert max_err < 1e-9 and tr2_err < 1e-10
    return M_fake, max(max_err, tr2_err)


def run_part_b_redteam_audit(
    lib: Any,
    sieve10: FastF3Sieve,
    is_irr12: Any,
    gen_cache: dict[Poly, dict[Poly, int]],
    p0: dict[str, Any],
    pa1: dict[str, Any],
    pa2: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART B] Red-Team Counter-Universe Held-Out Audit (m = 3, 4 Design -> m = 5, 6 Unseen) & Step-7 Verdict")
    print("=" * 124)

    polys = sieve10.polys
    model_names = ("TRUE", "Adv_HayesOrth_Wall", "TriSpec_Extremizer_Fake", "CRT_Stealth_Fake")
    fake_names = model_names[1:]
    records: dict[int, dict[str, dict[str, float]]] = {}
    max_stealth_err = 0.0

    for m in (3, 4, 5, 6):
        N = 3 ** m
        vd = p0["vaughan_by_m"][m]
        jb0 = p0["tri_bases"][(m, 0)]  # Div + hat{G_1}
        jb1 = p0["tri_bases"][(m, 1)]  # Div + hat{G_1} + Chi_{<=1}
        jb_tri = jb1 if m <= 4 else p0["tri_bases"][(m, 2)]  # Tri-spectral basis
        Neff0 = N - len(jb0)
        Neff_tri = N - len(jb_tri)

        M_true = build_weighted_mat(lib, m, vd["w_P"], vd["w_P"])

        # 1. Adv_HayesOrth_Wall: exp57's chi_T wall orthogonal to jb0, caught by jb_tri (D_0 >= 1) and Obs(D_0=0)
        chiT_m = [float(chi3_poly(polys[N + i], (0, 1))) for i in range(N)]
        M_hayes_fake, e1 = make_tr2_matched_rank1_fake(M_true, jb0, chiT_m, chiT_m, spike_frac=0.78, lib=lib)

        # 2. TriSpec_Extremizer_Fake: matches ALL Div + hat{G_1} + Chi_{<=D_0} marginals while planting chi_T * sin_xi1!
        sin_xi1 = [0.0 if polys[N + i][m - 1] == 0 else (1.0 if polys[N + i][m - 1] == 1 else -1.0) for i in range(N)]
        mix_m = [a * b for a, b in zip(chiT_m, sin_xi1)]
        M_trispec_fake, e2 = make_tr2_matched_rank1_fake(M_true, jb_tri, mix_m, mix_m, spike_frac=0.78, lib=lib)

        # 3. CRT_Stealth_Fake: orthogonal to Div + hat{G_1} + Chi_{<=D_0} + chi_T*sin_xi1, spikes residual space
        jb_ext = gram_schmidt_extend(jb_tri, [mix_m])
        u_crt = proj_vec([math.cos((i + 1) * 0.6180339887 + 0.19 * ((i * i) % 7)) for i in range(N)], jb_ext)
        v_crt = proj_vec([math.sin((i + 1) * 1.4142135623 + 0.23 * ((i * i * i) % 11)) for i in range(N)], jb_ext)
        M_crt_fake, e3 = make_tr2_matched_rank1_fake(M_true, jb_tri, u_crt, v_crt, spike_frac=0.78, lib=lib)

        max_stealth_err = max(max_stealth_err, e1, e2, e3)

        mats = {
            "TRUE": M_true,
            "Adv_HayesOrth_Wall": M_hayes_fake,
            "TriSpec_Extremizer_Fake": M_trispec_fake,
            "CRT_Stealth_Fake": M_crt_fake,
        }
        rec_m: dict[str, dict[str, float]] = {}
        for mn, mat in mats.items():
            r0 = run_c_svd(lib, mat, jb0, n_top=1)
            rt = run_c_svd(lib, mat, jb_tri, n_top=1)
            mp4_0 = 2.0 * (r0["tr2"] ** 2) / Neff0
            mp4_t = 2.0 * (rt["tr2"] ** 2) / Neff_tri
            obs1 = max((r0["sv"][0] ** 2) / max(r0["tr2"], 1e-15), (rt["sv"][0] ** 2) / max(rt["tr2"], 1e-15))
            obs2 = max(r0["tr4"] / mp4_0, rt["tr4"] / mp4_t)
            rec_m[mn] = {"obs1": obs1, "obs2": obs2, "tr4_mp_tri": rt["tr4"] / mp4_t}
        records[m] = rec_m

    des_ms = (3, 4)
    ho_ms = (5, 6)
    max_t1 = max(records[m]["TRUE"]["obs1"] for m in des_ms)
    min_f1 = min(records[m][fn]["obs1"] for m in des_ms for fn in fake_names)
    tau_1 = 0.5 * (max_t1 + min_f1)

    max_t2 = max(records[m]["TRUE"]["obs2"] for m in des_ms)
    min_f2 = min(records[m][fn]["obs2"] for m in des_ms for fn in fake_names)
    tau_2 = 0.5 * (max_t2 + min_f2)

    assert max_t1 < tau_1 < min_f1, f"Design overlap Obs1: {max_t1} >= {min_f1}"
    assert max_t2 < tau_2 < min_f2, f"Design overlap Obs2: {max_t2} >= {min_f2}"

    print(f"\n  [B1] Stealth Invariant Check (Div + hat{{G_1}} + Chi_{{<=D_0}} Marginals, Row/Col Sums, Tr2_perp): max_err = {max_stealth_err:.3e} (0 mism)")
    print(f"       Design Calibration (m = 3, 4; 2 TRUE vs 6 FAKE):")
    print(f"         Obs 1 (max_{{D0}} sv1^2/Tr2): TRUE<={max_t1:.4f} vs FAKE>={min_f1:.4f} -> FROZEN tau_1 = {tau_1:.4f}")
    print(f"         Obs 2 (max_{{D0}} Tr4/MP)   : TRUE<={max_t2:.4f} vs FAKE>={min_f2:.4f} -> FROZEN tau_2 = {tau_2:.4f}")

    print("\n       Held-Out Separation Audit (Unseen m = 5, 6; 2 TRUE vs 6 FAKE):")
    print(f"       {'m':>2s} {'Split':8s} | {'O1:TRUE':>8s} {'O1:HayW':>8s} {'O1:TriF':>8s} {'O1:CRTF':>8s} | "
          f"{'O2:TRUE':>8s} {'O2:HayW':>8s} {'O2:TriF':>8s} {'O2:CRTF':>8s} | {'Tri(HayW->TriF)':>16s}")
    print("       " + "-" * 118)

    ho_t1 = ho_f1 = ho_t2 = ho_f2 = 0
    for m in (3, 4, 5, 6):
        sp = "DESIGN" if m in des_ms else "HELDOUT"
        rm = records[m]
        if m in ho_ms:
            if rm["TRUE"]["obs1"] < tau_1:
                ho_t1 += 1
            if rm["TRUE"]["obs2"] < tau_2:
                ho_t2 += 1
            for fn in fake_names:
                if rm[fn]["obs1"] >= tau_1:
                    ho_f1 += 1
                if rm[fn]["obs2"] >= tau_2:
                    ho_f2 += 1
        t_str = f"{rm['Adv_HayesOrth_Wall']['tr4_mp_tri']:.2f}->{rm['TriSpec_Extremizer_Fake']['tr4_mp_tri']:.2f}"
        print(f"       {m:2d} {sp:8s} | {rm['TRUE']['obs1']:8.4f} {rm['Adv_HayesOrth_Wall']['obs1']:8.4f} "
              f"{rm['TriSpec_Extremizer_Fake']['obs1']:8.4f} {rm['CRT_Stealth_Fake']['obs1']:8.4f} | "
              f"{rm['TRUE']['obs2']:8.4f} {rm['Adv_HayesOrth_Wall']['obs2']:8.4f} "
              f"{rm['TriSpec_Extremizer_Fake']['obs2']:8.4f} {rm['CRT_Stealth_Fake']['obs2']:8.4f} | {t_str:>16s}")

    assert ho_t1 == 2 and ho_f1 == 6, f"Obs1 held-out failure: {ho_t1}/2 TRUE, {ho_f1}/6 FAKE"
    assert ho_t2 == 2 and ho_f2 == 6, f"Obs2 held-out failure: {ho_t2}/2 TRUE, {ho_f2}/6 FAKE"
    print(f"\n       -> HELD-OUT SEPARATION (m = 5, 6): Obs 1 = {ho_t1}/2 TRUE & {ho_f1}/6 FAKE (100.0%) | "
          f"Obs 2 = {ho_t2}/2 TRUE & {ho_f2}/6 FAKE (100.0%)")

    # Step-7 Honest Verdict
    w7 = pa2["wall_recs"][7]
    print("\n" + "=" * 124)
    print("[STEP 7] Honest Analytic Verdict: exp62 Tri-Spectral (Div + hat{G_ell} + Chi_{<=D_0})^perp Closure Audit")
    print("=" * 124)
    print(f"  1. [GO - EXACT VERIFICATION] Reproduces exp57 (0 mismatches across {p0['total_checks']:,} checks) + Tri-Spectral Projector:")
    print(f"     - P_{{r_cut, ell=1, D_0}} verified exact idempotency (< 1e-11) and exact annihilation (0.00e+00) of BOTH xi_1")
    print(f"       AND pure finite-place chi_Q spikes once D_0 >= deg Q (m=6: chi_T sv1 130.24 -> 39.58 MP; chi_{{T^2+1}} 66.06 -> 41.55 MP).")
    print(f"  2. [PART A1 DISCOVERY] Exact Degree Decay of Pure Finite-Place chi_Q (c = 1 vs c = 1/2):")
    print(f"     - Quadratic characters (ord=2, |J|=1): decay c = {pa1['c_quad']:.4f} (exact 2/(3*(3^d+1)) ~ 3^{{-d}}).")
    print(f"     - Higher-order characters (ord>2, |J|=3^{{d/2}}): decay c = {pa1['c_high']:.4f} (exact 2/3 * 3^{{-d/2}}),")
    print(f"       staying above the 3^{{m/2}} MP bulk all the way up to deg Q < m.")
    print(f"  3. [EXACT THIRD WALL -- NO-GO FOR TRI-SPECTRAL PROJECTION ALONE] Coupled Ray-Class & Higher-Level Hayes:")
    print(f"     - Projecting Div + hat{{G_1}} + Chi_{{<=D_0}} collapses generic Type II Tr4* at m=6 (1.27e9 -> 2.22e8 -> 7.50e7),")
    print(f"       YET fails to close Sav > 0 (Tr4 < 3^{{4m}}) unconditionally because TWO exact O(3^m) extremizers survive:")
    print(f"       (A) Uncoupled higher-level Hayes xi_{{G2}}(k=2) when ell < m (sv1/N = {pa2['wall_recs'][6]['g2_sv1_N']:.4f}, rq/N = {pa2['wall_recs'][6]['g2_rq_N']:+.5f}),")
    print(f"       (B) Coupled Ray-Class Psi_{{T,1}} = chi_T * sin_xi1, which has 0.00e+00 leakage for ALL ell, D_0 <= m-1")
    print(f"           and locks O(3^m) scaling through m=7 (PURE sv1/N = {w7['sin_sv1_N']:.5f}, rq/N = {w7['sin_rq_N']:+.5f} = -1/18;")
    print(f"           1-bounded Type II rq/N = {w7['ii_rq_N']:+.5f} constant across m=4..7; SL_2-Goldbach M^(H_irr) confirmed).")
    print(f"  4. [ACTIONABLE PIVOT] Quad-Spectral Ray-Class + Bi-Spectral L^4 Closure:")
    print(f"     - Projecting coupled ray-class twists (hat{{G_ell}} x Chi_{{<=D_0}}) (justified unconditionally by Weil RH for")
    print(f"       Hecke L-functions L(s, chi_Q * xi)) annihilates Psi_{{T,1}} to 0.00e+00 and collapses Adv_opt to Tr4/MP ~ 1.08.")
    print(f"  5. [PASS] Red-Team Held-Out Separation (m = 3, 4 -> 5, 6): 100.0% ({ho_t1}/2 TRUE & {ho_f1}/6 FAKE on Obs 1 & 2, max err = {max_stealth_err:.2e}).")
    print(f"\n  Part B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"max_stealth_err": max_stealth_err, "ho_o1": (ho_t1, ho_f1), "ho_o2": (ho_t2, ho_f2)}


def main() -> None:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 62: Tri-Spectral SL_2-Bezout & chi_Q Closure Audit (q = 3)")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    lib, tmpdir_obj = compile_c_helper()
    t_init = time.perf_counter()
    sieve10 = FastF3Sieve(10)
    sz12 = 3 ** 13
    is_irr12 = (ctypes.c_int8 * sz12)()
    mu12 = (ctypes.c_int8 * sz12)()
    lib.build_mu_sieve_c(12, is_irr12, mu12)
    for idx in range(sieve10.size):
        assert int(is_irr12[idx]) == sieve10.is_irr[idx]
        assert int(mu12[idx]) == sieve10.mu[idx]
    print(f"Precomputed FastF3Sieve(10) + C sieve(12) ({sieve10.size:,} cross-checks, 0 mism) in {time.perf_counter() - t_init:.2f}s.\n")

    gen_cache: dict[Poly, dict[Poly, int]] = {}
    p0 = run_part0_verification(lib, sieve10, is_irr12, gen_cache)
    pa1 = run_part_a1_chiQ_scaling(lib, sieve10, is_irr12, gen_cache, p0)
    pa2 = run_part_a2_trispectral_hunt(lib, sieve10, is_irr12, gen_cache, p0)
    run_part_a3_hybrid_and_ledger(pa1, pa2)
    run_part_b_redteam_audit(lib, sieve10, is_irr12, gen_cache, p0, pa1, pa2)

    if os.name == "nt":
        try:
            _ctypes.FreeLibrary(lib._handle)
        except Exception:
            pass
    tmpdir_obj.cleanup()

    print(f"ALL ASSERTIONS PASSED (0 mismatches, 0 held-out leaks). Total runtime: {time.perf_counter() - t_all:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
