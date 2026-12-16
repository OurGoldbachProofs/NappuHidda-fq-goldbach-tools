#!/usr/bin/env python3
"""
exp42_q3_xi_parseval_amplification_D4.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 42:
Q3 A_2-Fourier (xi) Parseval Amplification of Unconditional D4 Theorem
(m = 1..4 Exhaustive + Exact C(G,A2,v) Averaging + Symmetry/Amplifier Audit + Red-Team)

Focus:
  1. Part 0 -- Exact xi-Parseval Identity & Full xi-Spectrum (m = 1, 2, 3, 4, 0 mismatches):
     - Define A_2-Fourier transforms over monic A_2 = T^m + b in M_m (deg xi < m):
         T_hat(xi; S', A1) := sum_{A2 in M_m} psi(xi, A2) T_{A2}(S', A1),  T_hat(0) = T_avg,
         W_hat(xi; y0, A1) := sum_{A2 in M_m} psi(xi, A2) W_{A2}(y0, A1),  W_hat(0) = W_avg,
       where psi(xi, A2) := w_3^{res_inf(xi * A2, T^m)}.
     - Verify exact Parseval: 3^{-m} sum_{deg xi < m} ||T_hat(xi)||_F^2 == Diag_T and
       3^{-m} sum_{deg xi < m} ||W_hat(xi)||_F^2 == Diag_W == 3^m Diag_T across m=1..4
       (plus Piece A, Piece B, Smooth, S'=0, and T_L strata, 0 mismatches).
     - Inspect ALL 3^m frequencies (m=1:3, m=2:9, m=3:27, m=4:81): max, min, p95, xi=0 rank/pct,
       L^4 spectral flatness kappa_xi, conjugate symmetry, and top/bottom xi modes.

  2. Part 1 -- Hunting Rigorous Amplification / Symmetry Coupling on T_hat(xi) (Step 6 Audit):
     - (a) Scaling, T -> T + a0 Translation, and PGL_2 Action on xi:
           Exact 0-mismatch verification of T -> T + a0 and T -> -T covariance identities,
           joint (xi, eta) coupling under T -> T + a0, and xi-orbit sizes under AGL_1(F3) / PGL_2(F3).
     - (b) Cube-Shift Coupling (F -> F + h0^3) & Conductor Multiplication (A2 -> M*A2 + r / A2 == r mod M):
           Measure exact xi-coupling matrices under F -> F + h0^3, asymmetric mu(F)mu(F+1+h0^3),
           and congruence subspaces A2 == r (mod M) (exact Poisson/Parseval over V_M^perp).
     - (c) Additive Polynomial Amplifier sum_xi |L(xi)|^2 ||T_hat(xi)||_F^2:
           Verify exact Parseval shift-correlation identity for C_shift(Delta) = sum_{A2} <T_{A2}, T_{A2+Delta}>_F,
           test U_{A2}^* U_{A2+Delta} = I_{3^m} for constant shifts deg(Delta) = 0,
           measure full C_shift(Delta) spectrum (m=1..4), and quantify exact Fraction amplification gains
           K_amp = |L(0)|^2 / ||beta||_2^2 across 6 explicit amplifier families + oracle bound.
     - (d) Tightening Unconditional D4 (3^{4.5m} -> 3^{4.0m + o(m)}?):
           Exhaustive m=1..4 C(G, A2, v) computation across all 6 averaging orders (raw L1, A1-inside,
           A2-inside, (A1,A2)-inside, v-inside, full signed) + exact Fraction Weil/Burgess exponent ledger.

  3. Part 2 -- Brutal Red-Team Anti-Circularity Audit (m=2 -> m=3, 4 Held-Out) & Honest Verdict:
     - Adversarial Fakes: Off_InPhase_Fake (exact D4 Diag + S'=0, locked into xi=0),
       Xi_Spike_Fake (exact D4 Diag + S'=0 + flat xi=0, spiked at +-xi_* != 0),
       and Diag_Uncollapsed_Fake (flat xi + S'=0, boosted Diag ~ 3^{4.76m}).
     - Two frozen observables calibrated strictly on m=2 slices, tested on unseen m=3 (incl. unseen AGL1
       orbits) & m=4 slices, plus unvarnished Go / Conditional-Go / No-Go verdict.
"""

from __future__ import annotations

import cmath
import ctypes
import math
import operator
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from fractions import Fraction
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic, Sieve, Kloosterman, C Helper & Builders
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)
W_KERN = [[W3 ** ((g * x) % 3) for x in range(3)] for g in range(3)]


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


def poly_cube(a: Poly) -> Poly:
    if not a:
        return ()
    res = [0] * (3 * len(a) - 2)
    for i, c in enumerate(a):
        res[3 * i] = c
    return tuple(res)


def poly_eval_shift(p: Poly, a0: int) -> Poly:
    """Compute p(T + a0) over F_3[T]."""
    if not p:
        return ()
    a0 %= 3
    if a0 == 0:
        return p
    acc: Poly = ()
    lin: Poly = (a0, 1)
    pwr: Poly = (1,)
    for c in p:
        if c:
            acc = poly_add(acc, tuple((c * x) % 3 for x in pwr))
        pwr = poly_mul(pwr, lin)
    return acc


def poly_eval_scale_T(p: Poly, c_scale: int) -> Poly:
    """Compute p(c_scale * T) over F_3[T]."""
    c_scale %= 3
    if not p:
        return ()
    if c_scale == 1:
        return p
    if c_scale == 0:
        return (p[0],) if p[0] else ()
    return poly_trim([(c if (i & 1) == 0 else (-c) % 3) for i, c in enumerate(p)])


def poly_reverse(a: Poly, deg_D: int) -> Poly:
    res = [0] * (deg_D + 1)
    for i, c in enumerate(a):
        if c:
            res[deg_D - i] = c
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


def poly_gcd(a: Poly, b: Poly) -> Poly:
    while b:
        _, r = poly_divmod(a, b)
        a, b = b, r
    return poly_monic(a)


def poly_inv_mod(a: Poly, m: Poly) -> Poly | None:
    or_, r = poly_mod(a, m), m
    os_, s = (1,), ()
    while r:
        q, rem = poly_divmod(or_, r)
        or_, r = r, rem
        os_, s = s, poly_sub(os_, poly_mul(q, s))
    if len(or_) != 1:
        return None
    inv_c = or_[0]
    return poly_mod(tuple((c * inv_c) % 3 for c in os_), m)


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


def res_inf_coeff(r: Poly, G: Poly) -> int:
    dG = len(G) - 1
    if dG <= 0:
        return 0
    rm = poly_mod(r, G)
    return rm[dG - 1] if len(rm) == dG else 0


def chi3_elem(x: int) -> int:
    r = x % 3
    return 0 if r == 0 else (1 if r == 1 else -1)


def chi3_poly(u: Poly, p: Poly) -> int:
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


def factor_sqf_table(f: Poly, primes_flat: list[Poly]) -> list[Poly]:
    g = poly_monic(f)
    facs: list[Poly] = []
    for P in primes_flat:
        if 2 * (len(P) - 1) > len(g) - 1:
            break
        q, r = poly_divmod(g, P)
        if not r:
            facs.append(P)
            g = q
    if len(g) > 1:
        facs.append(g)
    return facs


def agl1_orbit(p: Poly) -> tuple[Poly, ...]:
    d = len(p) - 1
    orb = set()
    for a in (1, 2):
        for b in (0, 1, 2):
            acc: Poly = ()
            lin: Poly = (b, a)
            pwr: Poly = (1,)
            for c in p:
                if c:
                    acc = poly_add(acc, tuple((c * x) % 3 for x in pwr))
                pwr = poly_mul(pwr, lin)
            orb.add(poly_monic(acc))
    assert all(len(x) - 1 == d for x in orb)
    return tuple(sorted(orb))


class FastF3Sieve:
    """Exact Mobius and irreducible polynomial sieve over F_3[T] up to max_deg."""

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


ADD5 = [[0] * 243 for _ in range(243)]
SUB5 = [[0] * 243 for _ in range(243)]
NEG5 = [0] * 243
for _a in range(243):
    _a0, _a1, _a2, _a3, _a4 = _a % 3, (_a // 3) % 3, (_a // 9) % 3, (_a // 27) % 3, (_a // 81) % 3
    NEG5[_a] = ((-_a0) % 3) + 3 * ((-_a1) % 3) + 9 * ((-_a2) % 3) + 27 * ((-_a3) % 3) + 81 * ((-_a4) % 3)
    _ra, _rs = ADD5[_a], SUB5[_a]
    for _b in range(243):
        _b0, _b1, _b2, _b3, _b4 = _b % 3, (_b // 3) % 3, (_b // 9) % 3, (_b // 27) % 3, (_b // 81) % 3
        _ra[_b] = ((_a0 + _b0) % 3) + 3 * ((_a1 + _b1) % 3) + 9 * ((_a2 + _b2) % 3) + 27 * ((_a3 + _b3) % 3) + 81 * ((_a4 + _b4) % 3)
        _rs[_b] = ((_a0 - _b0) % 3) + 3 * ((_a1 - _b1) % 3) + 9 * ((_a2 - _b2) % 3) + 27 * ((_a3 - _b3) % 3) + 81 * ((_a4 - _b4) % 3)

ADD4 = [[0] * 81 for _ in range(81)]
SUB4 = [[0] * 81 for _ in range(81)]
for _a in range(81):
    _a0, _a1, _a2, _a3 = _a % 3, (_a // 3) % 3, (_a // 9) % 3, (_a // 27) % 3
    for _b in range(81):
        _b0, _b1, _b2, _b3 = _b % 3, (_b // 3) % 3, (_b // 9) % 3, (_b // 27) % 3
        ADD4[_a][_b] = ((_a0 + _b0) % 3) + 3 * ((_a1 + _b1) % 3) + 9 * ((_a2 + _b2) % 3) + 27 * ((_a3 + _b3) % 3)
        SUB4[_a][_b] = ((_a0 - _b0) % 3) + 3 * ((_a1 - _b1) % 3) + 9 * ((_a2 - _b2) % 3) + 27 * ((_a3 - _b3) % 3)

ADD3 = [[0] * 27 for _ in range(27)]
for _a in range(27):
    _a0, _a1, _a2 = _a % 3, (_a // 3) % 3, (_a // 9) % 3
    for _b in range(27):
        _b0, _b1, _b2 = _b % 3, (_b // 3) % 3, (_b // 9) % 3
        ADD3[_a][_b] = ((_a0 + _b0) % 3) + 3 * ((_a1 + _b1) % 3) + 9 * ((_a2 + _b2) % 3)


def fft3_cpx(arr: list[complex], d: int) -> list[complex]:
    a = list(arr)
    step = 1
    w1, w2 = W3, W3 * W3
    for _ in range(d):
        stride = step * 3
        for base in range(0, len(a), stride):
            for i in range(step):
                x0, x1, x2 = a[base + i], a[base + i + step], a[base + i + 2 * step]
                a[base + i] = x0 + x1 + x2
                a[base + i + step] = x0 + x1 * w1 + x2 * w2
                a[base + i + 2 * step] = x0 + x1 * w2 + x2 * w1
        step = stride
    return a


def build_kl_cache(primes_le6: list[Poly]) -> dict[Poly, list[int]]:
    cache: dict[Poly, list[int]] = {}
    for P in primes_le6:
        d = len(P) - 1
        N = 3 ** d
        arr = [complex(chi3_poly(poly_sub(poly_mul(itop(z_idx), itop(z_idx)), (1,)), P)) for z_idx in range(N)]
        spec = fft3_cpx(arr, d)
        M = [[res_inf_coeff((0,) * (i + j) + (1,), P) for j in range(d)] for i in range(d)]
        tbl = [0] * N
        for a_idx in range(N):
            ac = [(a_idx // (3 ** i)) % 3 for i in range(d)]
            k_idx = 0
            p3 = 1
            for j in range(d):
                kj = sum(ac[i] * M[i][j] for i in range(d)) % 3
                k_idx += kj * p3
                p3 *= 3
            val = spec[k_idx]
            assert abs(val.imag) < 1e-6
            tbl[a_idx] = round(val.real)
        cache[P] = tbl
    return cache


def kl_y_vec_fast(P_coeffs: Poly, R_bar_coeffs: Poly, m: int) -> list[int]:
    d = len(P_coeffs) - 1
    assert 1 <= d <= 10 and 1 <= m <= 3
    N = 3 ** d
    pow3 = [3 ** i for i in range(d + 1)]
    p_lo = sum(P_coeffs[i] * pow3[i] for i in range(min(5, d)))
    p_hi = sum(P_coeffs[i] * pow3[i - 5] for i in range(5, d))
    p2_lo, p2_hi = NEG5[p_lo], NEG5[p_hi]
    mulT = [0] * N
    N3 = N // 3
    p_shifts = [(0, 0), (p2_lo, p2_hi), (p_lo, p_hi)]
    for c_top in range(3):
        s_lo, s_hi = p_shifts[c_top]
        base = c_top * N3
        if c_top == 0:
            for r in range(N3):
                mulT[r] = 3 * r
        else:
            for r in range(N3):
                v = 3 * r
                mulT[base + r] = ADD5[v % 243][s_lo] + 243 * ADD5[v // 243][s_hi]

    sq = [0] * N
    cur_mulT_level = [0]
    for k in range(d):
        pk = pow3[k]
        Tk = 1
        for _ in range(k):
            Tk = mulT[Tk]
        T2k = Tk
        for _ in range(k):
            T2k = mulT[T2k]
        T2k_lo, T2k_hi = T2k % 243, T2k // 243
        for r in range(pk):
            sr = sq[r]
            tr = cur_mulT_level[r]
            sq[r + pk] = ADD5[SUB5[sr % 243][tr % 243]][T2k_lo] + 243 * ADD5[SUB5[sr // 243][tr // 243]][T2k_hi]
            sq[r + 2 * pk] = ADD5[ADD5[sr % 243][tr % 243]][T2k_lo] + 243 * ADD5[ADD5[sr // 243][tr // 243]][T2k_hi]
        if k + 1 < d:
            T2kp1 = mulT[T2k]
            t1_lo, t1_hi = T2kp1 % 243, T2kp1 // 243
            t2_lo, t2_hi = NEG5[t1_lo], NEG5[t1_hi]
            nxt_lvl = [0] * (3 * pk)
            for r in range(pk):
                base_val = mulT[cur_mulT_level[r]]
                bl, bh = base_val % 243, base_val // 243
                nxt_lvl[r] = base_val
                nxt_lvl[r + pk] = ADD5[bl][t1_lo] + 243 * ADD5[bh][t1_hi]
                nxt_lvl[r + 2 * pk] = ADD5[bl][t2_lo] + 243 * ADD5[bh][t2_hi]
            cur_mulT_level = nxt_lvl

    chi = [-1] * N
    chi[0] = 0
    for s in range(1, N):
        chi[sq[s]] = 1

    n_y = 3 ** (2 * m)
    rb = sum(c * pow3[i] for i, c in enumerate(R_bar_coeffs))
    basis_w = []
    cur = rb
    for _ in range(d):
        z = cur
        w_idx = 0
        p3 = 1
        for _i in range(2 * m):
            top = (z // N3) % 3
            w_idx += ((3 - top) % 3) * p3
            p3 *= 3
            z = mulT[z]
        basis_w.append(w_idx)
        cur = mulT[cur]

    proj = [0] * N
    for k in range(d):
        pk = pow3[k]
        w1 = basis_w[k]
        w1l, w1h = w1 % 27, w1 // 27
        w2l, w2h = ADD3[w1l][w1l], ADD3[w1h][w1h]
        for r in range(pk):
            pr = proj[r]
            prl, prh = pr % 27, pr // 27
            proj[r + pk] = ADD3[prl][w1l] + 27 * ADD3[prh][w1h]
            proj[r + 2 * pk] = ADD3[prl][w2l] + 27 * ADD3[prh][w2h]

    bins = [0] * n_y
    for t in range(N):
        s = sq[t]
        c0 = s % 3
        bins[proj[t]] += chi[s - c0 + ((c0 - 1) % 3)]

    arr = [complex(v, 0.0) for v in bins]
    stride = 1
    for _ in range(2 * m):
        step = stride * 3
        nxt = [0j] * n_y
        for base in range(0, n_y, step):
            for off in range(stride):
                v0, v1, v2 = arr[base + off], arr[base + off + stride], arr[base + off + 2 * stride]
                nxt[base + off] = v0 + v1 + v2
                nxt[base + off + stride] = v0 + v1 * W_KERN[1][1] + v2 * W_KERN[1][2]
                nxt[base + off + 2 * stride] = v0 + v1 * W_KERN[2][1] + v2 * W_KERN[2][2]
        arr = nxt
        stride = step

    assert max(abs(v.imag) for v in arr) < 1e-6
    return [round(v.real) for v in arr]


def build_chi_table(P: Poly) -> list[int]:
    """Exact table of chi_P(r) for all r mod P (1 <= deg P <= 8)."""
    d = len(P) - 1
    N = 3 ** d
    pow3 = [3 ** i for i in range(d + 1)]
    p_lo = sum(P[i] * pow3[i] for i in range(min(5, d)))
    p_hi = sum(P[i] * pow3[i - 5] for i in range(5, d))
    p2_lo, p2_hi = NEG5[p_lo], NEG5[p_hi]
    mulT = [0] * N
    N3 = N // 3
    p_shifts = [(0, 0), (p2_lo, p2_hi), (p_lo, p_hi)]
    for c_top in range(3):
        s_lo, s_hi = p_shifts[c_top]
        base = c_top * N3
        if c_top == 0:
            for r in range(N3):
                mulT[r] = 3 * r
        else:
            for r in range(N3):
                v = 3 * r
                mulT[base + r] = ADD5[v % 243][s_lo] + 243 * ADD5[v // 243][s_hi]
    sq = [0] * N
    cur_lvl = [0]
    for k in range(d):
        pk = pow3[k]
        Tk = 1
        for _ in range(k):
            Tk = mulT[Tk]
        T2k = Tk
        for _ in range(k):
            T2k = mulT[T2k]
        T2kl, T2kh = T2k % 243, T2k // 243
        for r in range(pk):
            sr = sq[r]
            tr = cur_lvl[r]
            sq[r + pk] = ADD5[SUB5[sr % 243][tr % 243]][T2kl] + 243 * ADD5[SUB5[sr // 243][tr // 243]][T2kh]
            sq[r + 2 * pk] = ADD5[ADD5[sr % 243][tr % 243]][T2kl] + 243 * ADD5[ADD5[sr // 243][tr // 243]][T2kh]
        if k + 1 < d:
            T2kp1 = mulT[T2k]
            t1l, t1h = T2kp1 % 243, T2kp1 // 243
            t2l, t2h = NEG5[t1l], NEG5[t1h]
            nxt = [0] * (3 * pk)
            for r in range(pk):
                bv = mulT[cur_lvl[r]]
                bl, bh = bv % 243, bv // 243
                nxt[r] = bv
                nxt[r + pk] = ADD5[bl][t1l] + 243 * ADD5[bh][t1h]
                nxt[r + 2 * pk] = ADD5[bl][t2l] + 243 * ADD5[bh][t2h]
            cur_lvl = nxt
    chi = [-1] * N
    chi[0] = 0
    for s in range(1, N):
        chi[sq[s]] = 1
    return chi


def build_V_laurent_perm(m: int, A2s: list[Poly]) -> tuple[list[list[complex]], list[int], dict[Poly, list[int]]]:
    ny0 = 3 ** m
    polys = [itop(i) for i in range(ny0)]
    Tm = (0,) * m + (1,)
    inv_sm2 = 3.0 ** (-m / 2.0)

    rev_idx = [0] * ny0
    for li in range(ny0):
        r = 0
        x = li
        for _ in range(m):
            r = r * 3 + (x % 3)
            x //= 3
        rev_idx[li] = r

    V = [[0j] * ny0 for _ in range(ny0)]
    for y0i in range(ny0):
        y0c = [(y0i // (3 ** j)) % 3 for j in range(m)]
        for li in range(ny0):
            lc = [(li // (3 ** (m - 1 - j))) % 3 for j in range(m)]
            dp = sum(y0c[j] * lc[j] for j in range(m)) % 3
            V[y0i][li] = inv_sm2 * (W3 ** dp)

    perm_L_to_Sp: dict[Poly, list[int]] = {}
    for A2 in A2s:
        perm = [0] * ny0
        for li in range(ny0):
            Sp, _ = poly_divmod(poly_mul(A2, polys[li]), Tm)
            perm[li] = ptoi(Sp)
        perm_L_to_Sp[A2] = perm
    return V, rev_idx, perm_L_to_Sp


def apply_V_to_real_mat(m: int, T_L: list[list[int]] | list[list[float]], rev_idx: list[int]) -> list[list[complex]]:
    ny0 = 3 ** m
    C = len(T_L[0])
    W_out = [[0j] * C for _ in range(ny0)]
    for c in range(C):
        arr = [complex(float(T_L[rev_idx[k]][c]), 0.0) for k in range(ny0)]
        res = fft3_cpx(arr, m)
        for y0i in range(ny0):
            W_out[y0i][c] = res[y0i]
    return W_out


_C_HELPER_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static void fft3_243(double *re, double *im) {
    const double c3 = -0.5;
    const double s3 = 0.86602540378443864676372317075294;
    int step = 1;
    for (int stage = 0; stage < 5; stage++) {
        int stride = step * 3;
        for (int base = 0; base < 243; base += stride) {
            for (int i = 0; i < step; i++) {
                int i0 = base + i;
                int i1 = i0 + step;
                int i2 = i1 + step;
                double r0 = re[i0], m0 = im[i0];
                double r1 = re[i1], m1 = im[i1];
                double r2 = re[i2], m2 = im[i2];
                double sr = r1 + r2, sm = m1 + m2;
                double dr = r1 - r2, dm = m1 - m2;
                re[i0] = r0 + sr;
                im[i0] = m0 + sm;
                re[i1] = r0 + c3 * sr - s3 * dm;
                im[i1] = m0 + c3 * sm + s3 * dr;
                re[i2] = r0 + c3 * sr + s3 * dm;
                im[i2] = m0 + c3 * sm - s3 * dr;
            }
        }
        step = stride;
    }
}

EXPORT void eval_m4_a2_cols_and_cg(
    int n_cop,
    const int32_t *cop_cols,
    int n_le5,
    const int32_t *le5_pidx,
    const int32_t *le5_tv,
    const int32_t *le5_tbl_off,
    const int32_t *le5_a13,
    const int8_t  *le5_tbl_flat,
    int n_gt5,
    const int32_t *gt5_pidx,
    const int32_t *gt5_tvl,
    const int32_t *gt5_tvh,
    const int32_t *gt5_tbl_off,
    const int32_t *gt5_a13l,
    const int32_t *gt5_a13h,
    const int8_t  *gt5_tbl_flat,
    const int32_t *sub5_flat,
    const int32_t *sub4_flat,
    int n_fac_steps,
    const int32_t *fac_idx,
    const int32_t *fac_pidx,
    const int32_t *fac_qidx,
    int n_non_monic,
    const int32_t *nm_idx2,
    const int32_t *nm_idx1,
    const int32_t *y_plus_a2,
    const int32_t *x_by_s,
    const int32_t *r1_by_c,
    const int32_t *sp_perm,
    int32_t *out_T_flat,
    int32_t *out_diag_v0,
    int64_t *out_cg_stats,
    int64_t *io_cg_by_a1_v,
    int32_t *out_sample_cg
) {
    int8_t chi_Y[19683];
    int8_t pair_Y[19683];
    int32_t raw[81];
    int32_t col_S[81];
    double re[243], im[243];
    int64_t acc_v[243];
    int64_t sum_a1_v[243];
    memset(sum_a1_v, 0, sizeof(sum_a1_v));
    int64_t abs_all_vnz = 0;
    int64_t abs_v_in = 0;
    double max_rnd_err = 0.0;
    const double inv243 = 1.0 / 243.0;

    for (int ci = 0; ci < n_cop; ci++) {
        int c = cop_cols[ci];
        memset(chi_Y, 0, sizeof(chi_Y));
        chi_Y[1] = 1;
        chi_Y[2] = -1;

        for (int i = 0; i < n_le5; i++) {
            int tv = le5_tv[i];
            int a13 = le5_a13[i * 243 + c];
            int diff = sub5_flat[tv * 243 + a13];
            chi_Y[le5_pidx[i]] = le5_tbl_flat[le5_tbl_off[i] + diff];
        }
        for (int i = 0; i < n_gt5; i++) {
            int tvl = gt5_tvl[i];
            int tvh = gt5_tvh[i];
            int al = gt5_a13l[i * 243 + c];
            int ah = gt5_a13h[i * 243 + c];
            int idx = sub5_flat[tvl * 243 + al] + 243 * sub4_flat[tvh * 81 + ah];
            chi_Y[gt5_pidx[i]] = gt5_tbl_flat[gt5_tbl_off[i] + idx];
        }
        for (int i = 0; i < n_fac_steps; i++) {
            chi_Y[fac_idx[i]] = (int8_t)(chi_Y[fac_pidx[i]] * chi_Y[fac_qidx[i]]);
        }
        for (int i = 0; i < n_non_monic; i++) {
            chi_Y[nm_idx2[i]] = (int8_t)(-chi_Y[nm_idx1[i]]);
        }
        int dv0 = 0;
        for (int y = 0; y < 19683; y++) {
            int8_t py = (int8_t)(chi_Y[y] * chi_Y[y_plus_a2[y]]);
            pair_Y[y] = py;
            dv0 += py * py;
        }
        out_diag_v0[c] = dv0;

        for (int s = 0; s < 81; s++) {
            const int32_t *xs = &x_by_s[s * 243];
            int32_t acc = 0;
            for (int k = 0; k < 243; k++) {
                acc += pair_Y[xs[k]];
            }
            raw[s] = acc;
        }
        int r1 = r1_by_c[c];
        for (int si = 0; si < 81; si++) {
            col_S[si] = raw[sub4_flat[si * 81 + r1]];
        }
        const int32_t *perm_c = &sp_perm[c * 81];
        int64_t col_n2 = 0;
        for (int spi = 0; spi < 81; spi++) {
            int32_t tv = col_S[perm_c[spi]];
            out_T_flat[spi * 243 + c] = tv;
            col_n2 += (int64_t)tv * (int64_t)tv;
        }

        /* Exact C(G, A2, v) across all 243 v via 81 x (243-pt radix-3 autocorrelation) */
        memset(acc_v, 0, sizeof(acc_v));
        for (int r = 0; r < 81; r++) {
            const int32_t *xr = &x_by_s[r * 243];
            for (int q = 0; q < 243; q++) {
                re[q] = (double)pair_Y[y_plus_a2[xr[q]]];
                im[q] = 0.0;
            }
            fft3_243(re, im);
            for (int k = 0; k < 243; k++) {
                re[k] = re[k] * re[k] + im[k] * im[k];
                im[k] = 0.0;
            }
            fft3_243(re, im);
            for (int v = 0; v < 243; v++) {
                double val = re[v] * inv243;
                int64_t iv = llround(val);
                double err = fabs(val - (double)iv);
                if (err > max_rnd_err) max_rnd_err = err;
                acc_v[v] += iv;
            }
        }
        int64_t sum_v_tot = 0;
        int64_t sum_v_nz = 0;
        for (int v = 0; v < 243; v++) {
            int64_t cv = acc_v[v];
            sum_v_tot += cv;
            if (v > 0) {
                sum_v_nz += cv;
                abs_all_vnz += (cv < 0 ? -cv : cv);
                sum_a1_v[v] += cv;
                io_cg_by_a1_v[c * 243 + v] += cv;
            }
        }
        if (acc_v[0] != dv0 || sum_v_tot != col_n2 || max_rnd_err > 1e-4) {
            out_cg_stats[3] = 1;
        }
        abs_v_in += (sum_v_nz < 0 ? -sum_v_nz : sum_v_nz);
        if (ci == 0) {
            for (int v = 0; v < 243; v++) out_sample_cg[v] = (int32_t)acc_v[v];
        }
    }
    int64_t abs_a1_in = 0;
    for (int v = 1; v < 243; v++) {
        int64_t sv = sum_a1_v[v];
        abs_a1_in += (sv < 0 ? -sv : sv);
    }
    out_cg_stats[0] += abs_all_vnz;
    out_cg_stats[1] += abs_a1_in;
    out_cg_stats[2] += abs_v_in;
}
static int poly_mod_monic_c(int8_t *a, int da, const int8_t *m, int dm) {
    if (dm == 0) return -1;
    for (int k = da - dm; k >= 0; k--) {
        int rc = a[k + dm];
        if (rc) {
            for (int j = 0; j < dm; j++) {
                int mj = m[j];
                if (mj) {
                    int v = a[k + j] - rc * mj;
                    v %= 3;
                    if (v < 0) v += 3;
                    a[k + j] = (int8_t)v;
                }
            }
            a[k + dm] = 0;
        }
    }
    int d = (da < dm - 1) ? da : (dm - 1);
    while (d >= 0 && a[d] == 0) d--;
    return d;
}

static int chi3_poly_c(const int8_t *u_in, int du_in, const int8_t *p_in, int dp_in) {
    int8_t u[24], p[24], tmp[24];
    if (du_in < 0) return 0;
    memcpy(u, u_in, (size_t)(du_in + 1));
    memcpy(p, p_in, (size_t)(dp_in + 1));
    int du = du_in, dp = dp_in;
    du = poly_mod_monic_c(u, du, p, dp);
    int v = 1;
    while (dp > 0) {
        if (du < 0) return 0;
        if (dp & 1) {
            int ce = (u[du] == 1) ? 1 : -1;
            int sgn = (du & 1) ? -1 : 1;
            v *= ce * sgn;
        }
        if (u[du] == 2) {
            for (int i = 0; i <= du; i++) {
                if (u[i]) u[i] = (int8_t)(3 - u[i]);
            }
        }
        dp = poly_mod_monic_c(p, dp, u, du);
        if (dp >= 0) memcpy(tmp, p, (size_t)(dp + 1));
        memcpy(p, u, (size_t)(du + 1));
        if (dp >= 0) memcpy(u, tmp, (size_t)(dp + 1));
        int t = dp;
        dp = du;
        du = t;
    }
    return v;
}

EXPORT void eval_cg_from_a2_c(
    int m,
    int ny0,
    int nq,
    const int8_t *A2_arr,
    const int8_t *G_arr,
    int dG,
    const int32_t *add_q_flat,
    int32_t *out_c
) {
    int8_t g[19683];
    int8_t a22[18];
    memset(a22, 0, sizeof(a22));
    for (int i = 0; i <= m; i++) {
        if (A2_arr[i]) {
            for (int j = 0; j <= m; j++) {
                a22[i + j] = (int8_t)((a22[i + j] + A2_arr[i] * A2_arr[j]) % 3);
            }
        }
    }
    int max_d = 4 * m;
    for (int r = 0; r < ny0; r++) {
        int rc[6];
        int xr = r;
        for (int k = 0; k < m; k++) { rc[k] = xr % 3; xr /= 3; }
        int8_t *gr = &g[r * nq];
        for (int q = 0; q < nq; q++) {
            int qc[6];
            int xq = q;
            for (int k = 0; k <= m; k++) { qc[k] = xq % 3; xq /= 3; }
            int8_t uc[12];
            memset(uc, 0, sizeof(uc));
            for (int k = 0; k < m; k++) uc[k] = (int8_t)rc[k];
            for (int i = 0; i <= m; i++) {
                if (qc[i]) {
                    for (int j = 0; j <= m; j++) {
                        uc[i + j] = (int8_t)((uc[i + j] + qc[i] * A2_arr[j]) % 3);
                    }
                }
            }
            int8_t val[20];
            memset(val, 0, sizeof(val));
            for (int i = 0; i <= 2 * m; i++) {
                if (uc[i]) {
                    for (int j = 0; j <= 2 * m; j++) {
                        val[i + j] = (int8_t)((val[i + j] + uc[i] * uc[j]) % 3);
                    }
                }
            }
            int dv = -1;
            for (int k = max_d; k >= 0; k--) {
                int v = (val[k] - a22[k]) % 3;
                if (v < 0) v += 3;
                val[k] = (int8_t)v;
                if (v != 0 && dv < 0) dv = k;
            }
            gr[q] = (int8_t)chi3_poly_c(val, dv, G_arr, dG);
        }
    }
    for (int v = 0; v < nq; v++) {
        int32_t acc = 0;
        for (int r = 0; r < ny0; r++) {
            const int8_t *gr = &g[r * nq];
            for (int q = 0; q < nq; q++) {
                acc += gr[q] * gr[add_q_flat[q * nq + v]];
            }
        }
        out_c[v] = acc;
    }
}

EXPORT void eval_slice_fft3_c(
    int n_cells,
    int m,
    int ny0,
    const double *in_re,
    const double *in_im,
    double *out_e
) {
    const double c3 = -0.5;
    const double s3 = 0.86602540378443864676372317075294;
    double re[243], im[243];
    for (int k = 0; k < ny0; k++) out_e[k] = 0.0;
    for (int cell = 0; cell < n_cells; cell++) {
        const double *cr = &in_re[cell * ny0];
        const double *ci = &in_im[cell * ny0];
        for (int k = 0; k < ny0; k++) {
            re[k] = cr[k];
            im[k] = ci[k];
        }
        int step = 1;
        for (int stage = 0; stage < m; stage++) {
            int stride = step * 3;
            for (int base = 0; base < ny0; base += stride) {
                for (int i = 0; i < step; i++) {
                    int i0 = base + i;
                    int i1 = i0 + step;
                    int i2 = i1 + step;
                    double r0 = re[i0], m0 = im[i0];
                    double r1 = re[i1], m1 = im[i1];
                    double r2 = re[i2], m2 = im[i2];
                    double sr = r1 + r2, sm = m1 + m2;
                    double dr = r1 - r2, dm = m1 - m2;
                    re[i0] = r0 + sr;
                    im[i0] = m0 + sm;
                    re[i1] = r0 + c3 * sr - s3 * dm;
                    im[i1] = m0 + c3 * sm + s3 * dr;
                    re[i2] = r0 + c3 * sr + s3 * dm;
                    im[i2] = m0 + c3 * sm - s3 * dr;
                }
            }
            step = stride;
        }
        for (int k = 0; k < ny0; k++) {
            out_e[k] += re[k] * re[k] + im[k] * im[k];
        }
    }
}
"""


def compile_c_helper_lib() -> tuple[Any, Any] | tuple[None, None]:
    gcc_path = shutil.which("gcc")
    if gcc_path is None:
        return None, None
    tmpdir_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmpdir = tmpdir_obj.name
    c_path = os.path.join(tmpdir, "m4_cg_helper.c")
    dll_path = os.path.join(tmpdir, "m4_cg_helper.dll" if os.name == "nt" else "m4_cg_helper.so")
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_C_HELPER_SRC)
    subprocess.run([gcc_path, "-O3", "-shared", "-fPIC", c_path, "-o", dll_path], check=True)
    lib = ctypes.CDLL(dll_path)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    lib.eval_m4_a2_cols_and_cg.argtypes = [
        ctypes.c_int, c_i32p,
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_i8p,
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p, c_i8p,
        c_i32p, c_i32p,
        ctypes.c_int, c_i32p, c_i32p, c_i32p,
        ctypes.c_int, c_i32p, c_i32p,
        c_i32p, c_i32p, c_i32p, c_i32p,
        c_i32p, c_i32p,
        c_i64p, c_i64p, c_i32p,
    ]
    lib.eval_m4_a2_cols_and_cg.restype = None
    lib.eval_cg_from_a2_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i8p, c_i8p, ctypes.c_int, c_i32p, c_i32p,
    ]
    lib.eval_cg_from_a2_c.restype = None
    lib.eval_slice_fft3_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f64p, c_f64p, c_f64p,
    ]
    lib.eval_slice_fft3_c.restype = None
    return lib, tmpdir_obj


def build_m_le3_data(
    m: int, sieve: FastF3Sieve, primes_le6: list[Poly], kl_cache: dict[Poly, list[int]], ym_cache: dict[tuple[int, Poly], list[int]]
) -> dict[str, Any]:
    ny = 3 ** (2 * m)
    ny0 = 3 ** m
    A2s = [sieve.polys[i] for i in range(sieve.q_pows[m], 2 * sieve.q_pows[m])]
    all_A1s = [sieve.polys[i] for i in range(sieve.q_pows[m + 1])]
    nA1 = len(all_A1s)
    y_polys = [sieve.polys[i] for i in range(ny)]
    y0_polys = [sieve.polys[i] for i in range(ny0)]
    V, rev_idx, perm_L_to_Sp = build_V_laurent_perm(m, A2s)

    T_by_A2: dict[Poly, list[list[int]]] = {}
    W_by_A2: dict[Poly, list[list[complex]]] = {}
    U_by_A2: dict[Poly, list[list[complex]]] = {}
    Khat_by_A2: dict[Poly, list[list[int]]] = {}
    cls_by_A2: dict[Poly, list[str]] = {}
    cop_cols_by_A2: dict[Poly, list[int]] = {}
    facs_by_pair: dict[tuple[Poly, int], list[Poly]] = {}
    diag_v0_by_pair: dict[tuple[Poly, int], int] = {}

    for A2 in A2s:
        A2_3 = poly_cube(A2)
        tA23 = (0,) + A2_3
        y1_buckets = [[ptoi(poly_add(y0, poly_mul(A2, y1))) for y1 in y0_polys] for y0 in y0_polys]
        U_mat = [[(3.0 ** (-m / 2.0)) * (W3 ** res_inf_coeff(poly_mul(Sp, y0), A2)) for Sp in y0_polys] for y0 in y0_polys]
        U_star = [[U_mat[y0i][si].conjugate() for y0i in range(ny0)] for si in range(ny0)]

        T_mat = [[0] * nA1 for _ in range(ny0)]
        W_mat = [[0j] * nA1 for _ in range(ny0)]
        Khat_mat = [[0] * nA1 for _ in range(ny0)]
        cls_row = ["0"] * nA1
        cop_cols: list[int] = []

        for c, A1 in enumerate(all_A1s):
            if poly_gcd(A1, A2) != (1,):
                continue
            cop_cols.append(c)
            G = poly_sub(tA23, poly_cube(A1))
            Q = poly_inv_mod(A1, A2)
            assert Q is not None
            facs = factor_sqf_table(G, primes_le6)
            facs_by_pair[(A2, c)] = facs
            degs = [len(P) - 1 for P in facs]
            dmax = max(degs)
            if dmax > 2 * m:
                cls_row[c] = "A"
            elif dmax > m:
                cls_row[c] = "B2" if sum(1 for d in degs if d > m) >= 2 else "B1"
            else:
                cls_row[c] = "S"

            nu_v0 = 3 ** (2 * m + 1)
            bad_u = bytearray(nu_v0)
            neg_A2 = poly_sub((), A2)
            for P in facs:
                dP = len(P) - 1
                r1 = poly_mod(A2, P)
                r2 = poly_mod(neg_A2, P)
                if dP > 2 * m:
                    if len(r1) - 1 <= 2 * m:
                        bad_u[ptoi(r1)] = 1
                    if len(r2) - 1 <= 2 * m:
                        bad_u[ptoi(r2)] = 1
                else:
                    q_lim = 3 ** (2 * m + 1 - dP)
                    for qi in range(q_lim):
                        qP = poly_mul(sieve.polys[qi], P)
                        bad_u[ptoi(poly_add(qP, r1))] = 1
                        bad_u[ptoi(poly_add(qP, r2))] = 1
            diag_v0_by_pair[(A2, c)] = nu_v0 - sum(bad_u)

            if dmax > 6:
                P = max(facs, key=len)
                R, _ = poly_divmod(G, P)
                rb = poly_inv_mod(R, P)
                assert rb is not None
                kl_vec = kl_y_vec_fast(P, rb, m)
                if len(R) > 1:
                    for fp in factor_sqf_table(R, primes_le6):
                        oth, _ = poly_divmod(G, fp)
                        ob = poly_inv_mod(oth, fp)
                        assert ob is not None
                        kt = kl_cache[fp]
                        key_ym = (m, fp)
                        if key_ym not in ym_cache:
                            ym_cache[key_ym] = [ptoi(poly_mod(y_polys[yi], fp)) for yi in range(ny)]
                        ym = ym_cache[key_ym]
                        nf = 3 ** (len(fp) - 1)
                        mt = [kt[ptoi(poly_mod(poly_mul(sieve.polys[ri], ob), fp))] for ri in range(nf)]
                        for yi in range(ny):
                            kl_vec[yi] *= mt[ym[yi]]
            else:
                kl_vec = [1] * ny
                for fp in facs:
                    oth, _ = poly_divmod(G, fp)
                    ob = poly_inv_mod(oth, fp)
                    assert ob is not None
                    kt = kl_cache[fp]
                    key_ym = (m, fp)
                    if key_ym not in ym_cache:
                        ym_cache[key_ym] = [ptoi(poly_mod(y_polys[yi], fp)) for yi in range(ny)]
                    ym = ym_cache[key_ym]
                    nf = 3 ** (len(fp) - 1)
                    mt = [kt[ptoi(poly_mod(poly_mul(sieve.polys[ri], ob), fp))] for ri in range(nf)]
                    for yi in range(ny):
                        kl_vec[yi] *= mt[ym[yi]]

            ph_tbl = [W3 ** res_inf_coeff(poly_mul(y0_polys[ri], Q), A2) for ri in range(ny0)]
            scale = 3.0 ** (-m)
            inv_sm2 = 3.0 ** (-m / 2.0)
            for y0i in range(ny0):
                s_kl = sum(kl_vec[yi] for yi in y1_buckets[y0i])
                assert s_kl % ny0 == 0
                kh = s_kl // ny0
                Khat_mat[y0i][c] = kh
                W_mat[y0i][c] = ph_tbl[y0i] * (s_kl * scale)
            for si in range(ny0):
                t_val = sum(U_star[si][y0i] * W_mat[y0i][c] for y0i in range(ny0)) * inv_sm2
                assert abs(t_val.imag) < 1e-8
                T_mat[si][c] = int(round(t_val.real))

        T_by_A2[A2] = T_mat
        W_by_A2[A2] = W_mat
        U_by_A2[A2] = U_mat
        Khat_by_A2[A2] = Khat_mat
        cls_by_A2[A2] = cls_row
        cop_cols_by_A2[A2] = cop_cols

    return {
        "m": m, "ny": ny, "ny0": ny0, "A2s": A2s, "all_A1s": all_A1s,
        "V": V, "rev_idx": rev_idx, "perm_L_to_Sp": perm_L_to_Sp,
        "T_by_A2": T_by_A2, "W_by_A2": W_by_A2, "U_by_A2": U_by_A2,
        "Khat_by_A2": Khat_by_A2, "cls_by_A2": cls_by_A2,
        "cop_cols_by_A2": cop_cols_by_A2, "facs_by_pair": facs_by_pair,
        "diag_v0_by_pair": diag_v0_by_pair,
    }


def build_m4_exhaustive_data(sieve8: FastF3Sieve, c_lib: Any) -> dict[str, Any]:
    """Build exact exhaustive m = 4 (81 A2 x 243 A1 x 81 S') + W_by_A2 + exact ALL-pairs C(G,A2,v) stats."""
    assert c_lib is not None, "gcc C helper is required for fast exhaustive m=4 + all-pair C(G,A2,v)"
    ny0 = 81
    nA1 = 243
    A2s = [sieve8.polys[i] for i in range(81, 162)]
    all_A1s = [sieve8.polys[i] for i in range(243)]
    A0s = all_A1s
    Ss = [sieve8.polys[i] for i in range(81)]
    V, rev_idx, perm_L_to_Sp = build_V_laurent_perm(4, A2s)

    primes_le8 = [idx for d in range(1, 9) for idx in range(sieve8.q_pows[d], 2 * sieve8.q_pows[d]) if sieve8.is_irr[idx]]
    is_p = [0] * 19683
    for pidx in primes_le8:
        is_p[pidx] = 1
    fac_steps: list[tuple[int, int, int]] = []
    for d in range(2, 9):
        for idx in range(sieve8.q_pows[d], 2 * sieve8.q_pows[d]):
            if is_p[idx]:
                continue
            p_poly = sieve8.polys[idx]
            for pidx in primes_le8:
                if len(sieve8.polys[pidx]) - 1 > d // 2:
                    break
                q, r = poly_divmod(p_poly, sieve8.polys[pidx])
                if not r:
                    fac_steps.append((idx, pidx, ptoi(q)))
                    break
    non_monic_pairs = [
        (ptoi(tuple((2 * c) % 3 for c in sieve8.polys[idx])), idx)
        for d in range(1, 9)
        for idx in range(sieve8.q_pows[d], 2 * sieve8.q_pows[d])
    ]

    p_le5: list[tuple[int, int, list[int], list[int]]] = []
    p_gt5: list[tuple[int, int, list[int], list[tuple[int, int]]]] = []
    A13_all = [poly_cube(a1) for a1 in all_A1s]
    A12_all = [poly_mul(a1, a1) for a1 in all_A1s]
    for pidx in primes_le8:
        P = sieve8.polys[pidx]
        dP = len(P) - 1
        tbl = build_chi_table(P)
        if dP & 1:
            tbl = [-x for x in tbl]
        vals = [ptoi(poly_mod(a13, P)) for a13 in A13_all]
        if dP <= 5:
            p_le5.append((pidx, dP, tbl, vals))
        else:
            p_gt5.append((pidx, dP, tbl, [(v % 243, v // 243) for v in vals]))

    n_le5, n_gt5 = len(p_le5), len(p_gt5)
    le5_pidx_arr = (ctypes.c_int32 * n_le5)(*[x[0] for x in p_le5])
    le5_tbl_off, le5_tbl_list, le5_a13_list = [], [], []
    off = 0
    for _, _, tbl, vals in p_le5:
        le5_tbl_off.append(off)
        le5_tbl_list.extend(tbl)
        off += len(tbl)
        le5_a13_list.extend(vals)
    le5_tbl_off_arr = (ctypes.c_int32 * n_le5)(*le5_tbl_off)
    le5_tbl_flat = (ctypes.c_int8 * len(le5_tbl_list))(*le5_tbl_list)
    le5_a13_arr = (ctypes.c_int32 * len(le5_a13_list))(*le5_a13_list)

    gt5_pidx_arr = (ctypes.c_int32 * n_gt5)(*[x[0] for x in p_gt5])
    gt5_tbl_off, gt5_tbl_list, gt5_a13l_list, gt5_a13h_list = [], [], [], []
    off = 0
    for _, _, tbl, lh in p_gt5:
        gt5_tbl_off.append(off)
        gt5_tbl_list.extend(tbl)
        off += len(tbl)
        gt5_a13l_list.extend(v[0] for v in lh)
        gt5_a13h_list.extend(v[1] for v in lh)
    gt5_tbl_off_arr = (ctypes.c_int32 * n_gt5)(*gt5_tbl_off)
    gt5_tbl_flat = (ctypes.c_int8 * len(gt5_tbl_list))(*gt5_tbl_list)
    gt5_a13l_arr = (ctypes.c_int32 * len(gt5_a13l_list))(*gt5_a13l_list)
    gt5_a13h_arr = (ctypes.c_int32 * len(gt5_a13h_list))(*gt5_a13h_list)

    sub5_flat = (ctypes.c_int32 * (243 * 243))(*[v for row in SUB5 for v in row])
    sub4_flat = (ctypes.c_int32 * (81 * 81))(*[v for row in SUB4 for v in row])
    n_fs = len(fac_steps)
    fac_idx_arr = (ctypes.c_int32 * n_fs)(*[x[0] for x in fac_steps])
    fac_pidx_arr = (ctypes.c_int32 * n_fs)(*[x[1] for x in fac_steps])
    fac_qidx_arr = (ctypes.c_int32 * n_fs)(*[x[2] for x in fac_steps])
    n_nm = len(non_monic_pairs)
    nm_idx2_arr = (ctypes.c_int32 * n_nm)(*[x[0] for x in non_monic_pairs])
    nm_idx1_arr = (ctypes.c_int32 * n_nm)(*[x[1] for x in non_monic_pairs])

    T_by_A2: dict[Poly, list[list[int]]] = {}
    W_by_A2: dict[Poly, list[list[complex]]] = {}
    cls_by_A2: dict[Poly, list[str]] = {}
    cop_cols_by_A2: dict[Poly, list[int]] = {}
    facs_by_pair: dict[tuple[Poly, int], list[Poly]] = {}
    diag_v0_by_pair: dict[tuple[Poly, int], int] = {}
    cg_stats_arr = (ctypes.c_int64 * 4)()
    cg_by_a1_v_arr = (ctypes.c_int64 * (243 * 243))()
    sample_cg_arr = (ctypes.c_int32 * 243)()
    sample_c0_vecs: list[tuple[Poly, int, list[int]]] = []

    y_plus_a2_base = None
    for a2_i, A2 in enumerate(A2s):
        A2_3 = poly_cube(A2)
        tA23 = (0,) + A2_3
        cop_cols = [c for c in range(nA1) if poly_gcd(all_A1s[c], A2) == (1,)]
        cls_row = ["0"] * nA1

        le5_tv_list = [ptoi(poly_mod(tA23, sieve8.polys[x[0]])) for x in p_le5]
        gt5_tvl_list = []
        gt5_tvh_list = []
        for x in p_gt5:
            tv = ptoi(poly_mod(tA23, sieve8.polys[x[0]]))
            gt5_tvl_list.append(tv % 243)
            gt5_tvh_list.append(tv // 243)

        for c in cop_cols:
            zp_list: list[Poly] = []
            sum_zp = 0
            for i, (pidx, dP, ctbl, _) in enumerate(p_le5):
                if ctbl[SUB5[le5_tv_list[i]][p_le5[i][3][c]]] == 0:
                    zp_list.append(sieve8.polys[pidx])
                    sum_zp += dP
            for i, (pidx, dP, ctbl, a13lh) in enumerate(p_gt5):
                al, ah = a13lh[c]
                if ctbl[SUB5[gt5_tvl_list[i]][al] + 243 * SUB4[gt5_tvh_list[i]][ah]] == 0:
                    zp_list.append(sieve8.polys[pidx])
                    sum_zp += dP
            rem_deg = 13 - sum_zp
            if rem_deg > 0:
                cls_row[c] = "A"
                G = poly_sub(tA23, A13_all[c])
                Q = G
                for fp in zp_list:
                    Q, rem_q = poly_divmod(Q, fp)
                    assert not rem_q
                assert len(Q) - 1 == rem_deg
                facs_by_pair[(A2, c)] = zp_list + [Q]
            else:
                facs_by_pair[(A2, c)] = zp_list
                degs = [len(P) - 1 for P in zp_list]
                dmax = max(degs)
                if dmax > 4:
                    cls_row[c] = "B2" if sum(1 for d in degs if d > 4) >= 2 else "B1"
                else:
                    cls_row[c] = "S"

        cop_arr = (ctypes.c_int32 * len(cop_cols))(*cop_cols)
        le5_tv_arr = (ctypes.c_int32 * n_le5)(*le5_tv_list)
        gt5_tvl_arr = (ctypes.c_int32 * n_gt5)(*gt5_tvl_list)
        gt5_tvh_arr = (ctypes.c_int32 * n_gt5)(*gt5_tvh_list)
        y_plus_a2_arr = (ctypes.c_int32 * 19683)(*[ptoi(poly_add(sieve8.polys[y], A2)) for y in range(19683)])
        a0a2_idxs = [ptoi(poly_mul(A0, A2)) for A0 in A0s]
        x_by_s_arr = (ctypes.c_int32 * (81 * 243))(
            *[ADD4[base % 81][si] + 81 * (base // 81) for si in range(81) for base in a0a2_idxs]
        )
        r1_by_c_arr = (ctypes.c_int32 * nA1)(*[ptoi(poly_mod(A12_all[c], A2)) for c in range(nA1)])
        sp_perm_flat = [0] * (nA1 * ny0)
        for c in cop_cols:
            a13_a2 = poly_mod(A13_all[c], A2)
            b0 = ptoi(a13_a2)
            b1 = ptoi(poly_mod((0,) + a13_a2, A2))
            b2 = ptoi(poly_mod((0, 0) + a13_a2, A2))
            b3 = ptoi(poly_mod((0, 0, 0) + a13_a2, A2))
            off_c = c * ny0
            for spi in range(ny0):
                c0, c1, c2, c3 = spi % 3, (spi // 3) % 3, (spi // 9) % 3, (spi // 27) % 3
                v = 0
                if c0:
                    v = b0 if c0 == 1 else ADD4[b0][b0]
                if c1:
                    t1 = b1 if c1 == 1 else ADD4[b1][b1]
                    v = ADD4[v][t1]
                if c2:
                    t2 = b2 if c2 == 1 else ADD4[b2][b2]
                    v = ADD4[v][t2]
                if c3:
                    t3 = b3 if c3 == 1 else ADD4[b3][b3]
                    v = ADD4[v][t3]
                sp_perm_flat[off_c + spi] = v
        sp_perm_arr = (ctypes.c_int32 * (nA1 * ny0))(*sp_perm_flat)
        out_T_arr = (ctypes.c_int32 * (ny0 * nA1))()
        out_dv0_arr = (ctypes.c_int32 * nA1)()

        c_lib.eval_m4_a2_cols_and_cg(
            len(cop_cols), cop_arr,
            n_le5, le5_pidx_arr, le5_tv_arr, le5_tbl_off_arr, le5_a13_arr, le5_tbl_flat,
            n_gt5, gt5_pidx_arr, gt5_tvl_arr, gt5_tvh_arr, gt5_tbl_off_arr, gt5_a13l_arr, gt5_a13h_arr, gt5_tbl_flat,
            sub5_flat, sub4_flat,
            n_fs, fac_idx_arr, fac_pidx_arr, fac_qidx_arr,
            n_nm, nm_idx2_arr, nm_idx1_arr,
            y_plus_a2_arr, x_by_s_arr, r1_by_c_arr, sp_perm_arr,
            out_T_arr, out_dv0_arr,
            cg_stats_arr, cg_by_a1_v_arr, sample_cg_arr,
        )
        assert cg_stats_arr[3] == 0

        T_mat = [[out_T_arr[spi * nA1 + c] for c in range(nA1)] for spi in range(ny0)]
        perm = perm_L_to_Sp[A2]
        T_L_mat = [[T_mat[perm[li]][c] for c in range(nA1)] for li in range(ny0)]
        W_mat = apply_V_to_real_mat(4, T_L_mat, rev_idx)
        for c in cop_cols:
            diag_v0_by_pair[(A2, c)] = int(out_dv0_arr[c])
        T_by_A2[A2] = T_mat
        W_by_A2[A2] = W_mat
        cls_by_A2[A2] = cls_row
        cop_cols_by_A2[A2] = cop_cols
        if a2_i in (0, 40):
            sample_c0_vecs.append((A2, cop_cols[0], list(sample_cg_arr)))

    # Cross-check C helper m=4 T_mat and C(G, A2, v) against pure Python chi3_poly
    for A2, c_chk, cvec_chk in sample_c0_vecs:
        A1 = all_A1s[c_chk]
        A1_2 = poly_mul(A1, A1)
        A1_3 = poly_cube(A1)
        tA23 = (0,) + poly_cube(A2)
        G = poly_sub(tA23, A1_3)
        for si in (0, 17, 80):
            S = poly_mod(poly_mul(A1_3, Ss[si]), A2)
            base_s = poly_sub(S, A1_2)
            dir_v = sum(
                chi3_poly(poly_mul(poly_add(poly_mul(A0, A2), base_s), poly_add(poly_add(poly_mul(A0, A2), base_s), A2)), G)
                for A0 in A0s
            )
            assert T_by_A2[A2][si][c_chk] == dir_v
        A2_2 = poly_mul(A2, A2)
        u_vals = [chi3_poly(poly_sub(poly_mul(sieve8.polys[ui], sieve8.polys[ui]), A2_2), G) for ui in range(19683)]
        for vi in (0, 1, 13, 81, 200):
            v = itop(vi)
            A2v = poly_mul(A2, v)
            dir_c = sum(u_vals[ui] * u_vals[ptoi(poly_add(sieve8.polys[ui], A2v))] for ui in range(19683))
            assert dir_c == cvec_chk[vi]

    abs_a2_in = 0
    abs_a1a2_in = 0
    signed_vnz = 0
    for v in range(1, 243):
        sv = 0
        for c in range(243):
            x = int(cg_by_a1_v_arr[c * 243 + v])
            abs_a2_in += abs(x)
            sv += x
        abs_a1a2_in += abs(sv)
        signed_vnz += sv

    cg_summary_m4 = {
        "l1_all": int(cg_stats_arr[0]),
        "a1_in": int(cg_stats_arr[1]),
        "a2_in": int(abs_a2_in),
        "a1a2_in": int(abs_a1a2_in),
        "v_in": int(cg_stats_arr[2]),
        "signed_all": abs(signed_vnz),
        "signed_raw": int(signed_vnz),
    }

    return {
        "m": 4, "ny": 3 ** 8, "ny0": ny0, "A2s": A2s, "all_A1s": all_A1s,
        "V": V, "rev_idx": rev_idx, "perm_L_to_Sp": perm_L_to_Sp,
        "T_by_A2": T_by_A2, "W_by_A2": W_by_A2,
        "cls_by_A2": cls_by_A2, "cop_cols_by_A2": cop_cols_by_A2,
        "facs_by_pair": facs_by_pair, "diag_v0_by_pair": diag_v0_by_pair,
        "cg_summary_m4": cg_summary_m4,
    }


# ---------------------------------------------------------------------------
# Section 1: Part 0 -- Exact xi-Parseval Identity & Full xi-Spectrum (m=1..4)
# ---------------------------------------------------------------------------

def compute_xi_transform_matrices(
    kd: dict[str, Any],
    A2_subset: list[Poly] | None = None,
    allowed_cls: set[str] | None = None,
    row0_only: bool = False,
    compute_W: bool = True,
) -> tuple[list[list[list[complex]]], list[list[list[complex]]] | None, float, float]:
    """
    Compute exact T_hat(xi; S', A1) and W_hat(xi; y0, A1) across ALL deg xi < m.
    Index order: T_hat[xi_idx][si][c], where psi(xi, A2) = W3^{res_inf(xi*(A2-T^m), T^m)}.
    Using fft3_cpx on b-indexed array gives (fft(arr))[rev_idx[xi_idx]] == direct sum!
    """
    m = kd["m"]
    ny0 = kd["ny0"]
    nA1 = len(kd["all_A1s"])
    rev_idx = kd["rev_idx"]
    A2s = kd["A2s"] if A2_subset is None else A2_subset
    T_by_A2 = kd["T_by_A2"]
    W_by_A2 = kd["W_by_A2"]
    cls_by_A2 = kd["cls_by_A2"]

    a2_to_bi = {A2: ptoi(A2) - ny0 for A2 in A2s}
    rows_range = range(1) if row0_only else range(ny0)
    n_rows = 1 if row0_only else ny0

    T_hat = [[[0j] * nA1 for _ in range(n_rows)] for _ in range(ny0)]
    diag_T = 0.0
    for si_out, si in enumerate(rows_range):
        for c in range(nA1):
            arr = [0j] * ny0
            any_nz = False
            for A2 in A2s:
                if allowed_cls is not None and cls_by_A2[A2][c] not in allowed_cls:
                    continue
                val = float(T_by_A2[A2][si][c])
                if val != 0.0:
                    arr[a2_to_bi[A2]] = complex(val, 0.0)
                    diag_T += val * val
                    any_nz = True
            if any_nz:
                spec = fft3_cpx(arr, m)
                for xi in range(ny0):
                    T_hat[xi][si_out][c] = spec[rev_idx[xi]]

    W_hat = None
    diag_W = 0.0
    if compute_W:
        W_hat = [[[0j] * nA1 for _ in range(n_rows)] for _ in range(ny0)]
        for si_out, y0i in enumerate(rows_range):
            for c in range(nA1):
                arr = [0j] * ny0
                any_nz = False
                for A2 in A2s:
                    if allowed_cls is not None and cls_by_A2[A2][c] not in allowed_cls:
                        continue
                    val = W_by_A2[A2][y0i][c]
                    if val != 0j:
                        arr[a2_to_bi[A2]] = val
                        diag_W += val.real * val.real + val.imag * val.imag
                        any_nz = True
                if any_nz:
                    spec = fft3_cpx(arr, m)
                    for xi in range(ny0):
                        W_hat[xi][si_out][c] = spec[rev_idx[xi]]

    return T_hat, W_hat, diag_T, diag_W


def spectrum_energies(hat_mats: list[list[list[complex]]]) -> list[float]:
    return [
        sum(z.real * z.real + z.imag * z.imag for row in mat for z in row)
        for mat in hat_mats
    ]


def spectrum_stats(energies: list[float], diag: float) -> dict[str, Any]:
    ny0 = len(energies)
    ratios = [e / max(1e-18, diag) for e in energies]
    srt = sorted(ratios)
    r0 = ratios[0]
    rank_desc = 1 + sum(1 for r in ratios if r > r0 + 1e-12)
    pct_0 = 100.0 * sum(1 for r in ratios if r <= r0 + 1e-12) / ny0
    p95_idx = min(ny0 - 1, int(math.floor(0.95 * (ny0 - 1))))
    kappa = sum(r * r for r in ratios) / ny0
    return {
        "ratios": ratios,
        "max_r": srt[-1],
        "second_r": srt[-2] if ny0 >= 2 else srt[-1],
        "min_r": srt[0],
        "p95_r": srt[p95_idx],
        "r0": r0,
        "rank_0": rank_desc,
        "pct_0": pct_0,
        "kappa": kappa,
    }


def run_part0_xi_parseval_and_spectrum(kdata: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    print("=" * 120)
    print("[PART 0] Exact xi-Parseval Identity & Full xi-Spectrum across ALL 3^m Frequencies (m = 1..4)")
    print("=" * 120)
    t0 = time.perf_counter()

    part0_out: dict[int, dict[str, Any]] = {}
    direct_chks = 0
    parseval_chks = 0
    conj_chks = 0

    for m in (1, 2, 3, 4):
        kd = kdata[m]
        ny0 = kd["ny0"]
        nA1 = len(kd["all_A1s"])
        A2s = kd["A2s"]
        Tm = (0,) * m + (1,)

        T_hat, W_hat, diag_T, diag_W = compute_xi_transform_matrices(kd, compute_W=True)
        assert W_hat is not None
        assert abs(diag_W - (3.0 ** m) * diag_T) < 1e-5 * max(1.0, diag_W)

        # Verify naive direct sum == fft3_cpx(rev_idx) and xi=0 == T_avg / W_avg
        xi_polys = [itop(xi) for xi in range(ny0)]
        neg_xi_idx = [ptoi(poly_sub((), p)) for p in xi_polys]
        si_check = range(ny0) if m <= 2 else (0, ny0 // 2, ny0 - 1)
        c_check = range(nA1) if m <= 2 else range(0, nA1, 29)
        for xi in (range(ny0) if m <= 2 else (0, 1, 2, ny0 // 3, ny0 - 1)):
            xp = xi_polys[xi]
            for si in si_check:
                for c in c_check:
                    dir_T = 0j
                    dir_W = 0j
                    for A2 in A2s:
                        ph = W3 ** res_inf_coeff(poly_mul(xp, A2), Tm)
                        dir_T += ph * kd["T_by_A2"][A2][si][c]
                        dir_W += ph * kd["W_by_A2"][A2][si][c]
                    assert abs(dir_T - T_hat[xi][si][c]) < 1e-7
                    assert abs(dir_W - W_hat[xi][si][c]) < 1e-6
                    direct_chks += 1
        # Exact T_hat(0) == T_avg (integers!) and W_hat(0) == W_avg
        for si in range(ny0):
            for c in range(nA1):
                sT = sum(kd["T_by_A2"][A2][si][c] for A2 in A2s)
                assert abs(T_hat[0][si][c].real - sT) < 1e-7 and abs(T_hat[0][si][c].imag) < 1e-7
                sW = sum(kd["W_by_A2"][A2][si][c] for A2 in A2s)
                assert abs(W_hat[0][si][c] - sW) < 1e-6
                direct_chks += 1

        # Exact Parseval verification on ALL + Piece A + Piece B + Smooth + S'=0
        eT = spectrum_energies(T_hat)
        eW = spectrum_energies(W_hat)
        assert abs(sum(eT) / ny0 - diag_T) < 1e-6 * max(1.0, diag_T)
        assert abs(sum(eW) / ny0 - diag_W) < 1e-5 * max(1.0, diag_W)
        parseval_chks += 2

        # Exact conjugate symmetry ||T_hat(-xi)||_F^2 == ||T_hat(xi)||_F^2 (real T_{A2})
        for xi in range(ny0):
            assert abs(eT[xi] - eT[neg_xi_idx[xi]]) < 1e-6 * max(1.0, eT[xi])
            conj_chks += 1

        st_T = spectrum_stats(eT, diag_T)
        st_W = spectrum_stats(eW, diag_W)

        strata_res: dict[str, dict[str, Any]] = {}
        for s_lbl, cls_set, r0_only in [
            ("Piece_A", {"A"}, False),
            ("Piece_B", {"B1", "B2"}, False),
            ("Smooth", {"S"}, False),
            ("S_eq_0", None, True),
        ]:
            Ts, _, dTs, _ = compute_xi_transform_matrices(kd, allowed_cls=cls_set, row0_only=r0_only, compute_W=False)
            es = spectrum_energies(Ts)
            assert abs(sum(es) / ny0 - dTs) < 1e-6 * max(1.0, dTs)
            parseval_chks += 1
            strata_res[s_lbl] = {"diag": dTs, "energies": es, "stats": spectrum_stats(es, dTs)}

        part0_out[m] = {
            "diag_T": diag_T, "diag_W": diag_W,
            "T_hat": T_hat, "W_hat": W_hat,
            "eT": eT, "eW": eW,
            "st_T": st_T, "st_W": st_W,
            "strata": strata_res,
            "xi_polys": xi_polys,
        }

    print(f"  [0A] PASS Direct-DFT vs FFT ({direct_chks} checks), Exact xi-Parseval ({parseval_chks} checks), "
          f"and Conjugate Symmetry ||T_hat(-xi)||^2 == ||T_hat(xi)||^2 ({conj_chks} checks) -- 0 mismatches!")

    print("\n  [0B] Full xi-Spectrum Ratios ||M_hat(xi)||_F^2 / Diag over ALL 3^m Frequencies (m = 1..4):")
    print(f"  {'m':>1s} | {'Stratum':>8s} | {'Diag':>12s} | {'xi=0_val':>8s} | {'rk(xi=0)':>8s} | {'pct_0':>6s} | "
          f"{'min_xi':>7s} | {'p95_xi':>7s} | {'max_xi':>7s} | {'kappa_xi':>8s}")
    print("  " + "-" * 108)
    for m in (1, 2, 3, 4):
        p0 = part0_out[m]
        ny0 = 3 ** m
        rows_print = [
            ("ALL_T", p0["diag_T"], p0["st_T"]),
            ("ALL_W", p0["diag_W"], p0["st_W"]),
            ("Piece_A", p0["strata"]["Piece_A"]["diag"], p0["strata"]["Piece_A"]["stats"]),
            ("Piece_B", p0["strata"]["Piece_B"]["diag"], p0["strata"]["Piece_B"]["stats"]),
            ("Smooth", p0["strata"]["Smooth"]["diag"], p0["strata"]["Smooth"]["stats"]),
            ("S_eq_0", p0["strata"]["S_eq_0"]["diag"], p0["strata"]["S_eq_0"]["stats"]),
        ]
        for s_lbl, dv, st in rows_print:
            rk_str = f"{st['rank_0']:2d}/{ny0:<2d}"
            print(f"  {m:1d} | {s_lbl:>8s} | {dv:12.1f} | {st['r0']:8.4f} | {rk_str:>8s} | {st['pct_0']:5.1f}% | "
                  f"{st['min_r']:7.4f} | {st['p95_r']:7.4f} | {st['max_r']:7.4f} | {st['kappa']:8.4f}")
        if m < 4:
            print("  " + "-" * 108)

    print("\n  [0C] Top-5 & Bottom-3 Frequencies in T_hat(xi) and W_hat(xi) at m = 3, 4 (Check for Anomalous Spikes):")
    for m in (2, 3, 4):
        p0 = part0_out[m]
        stT, stW = p0["st_T"], p0["st_W"]
        xps = p0["xi_polys"]
        ord_T = sorted(range(len(xps)), key=lambda i: stT["ratios"][i], reverse=True)
        ord_W = sorted(range(len(xps)), key=lambda i: stW["ratios"][i], reverse=True)
        top_T_str = ", ".join(f"{pstr(xps[i])}:{stT['ratios'][i]:.4f}" for i in ord_T[:5])
        bot_T_str = ", ".join(f"{pstr(xps[i])}:{stT['ratios'][i]:.4f}" for i in ord_T[-3:])
        top_W_str = ", ".join(f"{pstr(xps[i])}:{stW['ratios'][i]:.4f}" for i in ord_W[:5])
        print(f"    m={m}: T_hat top5=[{top_T_str}] | bot3=[{bot_T_str}]")
        print(f"         W_hat top5=[{top_W_str}]")
        # Also check T|A2 frequency xi = T^{m-1}, 2*T^{m-1} specifically!
        tm1_idx = 3 ** (m - 1)
        print(f"         xi=T^{{m-1}} (T|A2 coprimality mode): r_T={stT['ratios'][tm1_idx]:.4f}, r_W={stW['ratios'][tm1_idx]:.4f} (vs max_T={stT['max_r']:.4f})")

    print(f"  Part 0 completed cleanly in {time.perf_counter() - t0:.2f}s (0 mismatches).\n")
    return part0_out


# ---------------------------------------------------------------------------
# Section 2: Part 1 -- Hunting Amplification / Symmetry Coupling & D4 Tightening
# ---------------------------------------------------------------------------

def run_part1_amplification_and_d4(
    kdata: dict[int, dict[str, Any]], part0: dict[int, dict[str, Any]], sieve8: FastF3Sieve, c_lib: Any = None
) -> dict[str, Any]:
    print("=" * 120)
    print("[PART 1] Hunting Rigorous Amplification / Symmetry Coupling on T_hat(xi) & D4 Tightening Audit")
    print("=" * 120)
    t0 = time.perf_counter()

    # -----------------------------------------------------------------------
    # (1A) Scaling, T -> T + a0 Translation, and PGL_2 Action on xi
    # -----------------------------------------------------------------------
    trans_chks = 0
    neg_chks = 0
    t_scale_chks = 0
    orbit_stats_by_m: dict[int, dict[str, Any]] = {}
    joint_eta_coupling_m2 = 0

    for m in (1, 2, 3, 4):
        kd = kdata[m]
        ny0 = kd["ny0"]
        all_A1s = kd["all_A1s"]
        nA1 = len(all_A1s)
        A2s = kd["A2s"]
        T_by_A2 = kd["T_by_A2"]
        a1_to_idx = {a1: i for i, a1 in enumerate(all_A1s)}
        sp_polys = [itop(si) for si in range(ny0)]

        # Verify exact T -> T + a0 identity:
        # T_{A2(T+a0)}(S'(T+a0), A1(T+a0) - a0*A2(T+a0)) == T_{A2(T)}(S'(T), A1(T))
        a2_chk_list = A2s if m <= 2 else A2s[:6]
        si_chk_list = range(ny0) if m <= 2 else (0, 1, ny0 // 2, ny0 - 1)
        c_chk_list = range(nA1) if m <= 2 else range(0, nA1, 13)
        for a0 in (1, 2):
            for A2 in a2_chk_list:
                A2_sh = poly_eval_shift(A2, a0)
                a0_A2sh = poly_mul((a0,), A2_sh)
                for si in si_chk_list:
                    si_sh = ptoi(poly_eval_shift(sp_polys[si], a0))
                    for c in c_chk_list:
                        A1_sh = poly_sub(poly_eval_shift(all_A1s[c], a0), a0_A2sh)
                        c_sh = a1_to_idx[A1_sh]
                        assert T_by_A2[A2_sh][si_sh][c_sh] == T_by_A2[A2][si][c]
                        trans_chks += 1

        # Verify exact T -> -T identity:
        # T_{(-1)^m A2(-T)}((-1)^{m+1} S'(-T), (-1)^{m+1} A1(-T)) == T_{A2(T)}(S'(T), A1(T))
        sgn_m = 1 if (m % 2 == 0) else 2
        sgn_mp1 = 2 if (m % 2 == 0) else 1
        for A2 in a2_chk_list:
            A2_neg = poly_mul((sgn_m,), poly_eval_scale_T(A2, 2))
            for si in si_chk_list:
                si_neg = ptoi(poly_mul((sgn_mp1,), poly_eval_scale_T(sp_polys[si], 2)))
                for c in c_chk_list:
                    A1_neg = poly_mul((sgn_mp1,), poly_eval_scale_T(all_A1s[c], 2))
                    assert T_by_A2[A2_neg][si_neg][a1_to_idx[A1_neg]] == T_by_A2[A2][si][c]
                    t_scale_chks += 1

        # Verify scaling (A0, A1, A2, S') -> (-A0, -A1, -A2, -S') preserves chi_G (at S'=0: F -> -F, F+1 -> -(F-1))
        if m <= 3:
            for A2 in A2s[:3]:
                for c in range(nA1):
                    A1 = all_A1s[c]
                    if poly_gcd(A1, A2) != (1,):
                        continue
                    A1_neg = poly_sub((), A1)
                    # Note T_{-A2} has non-monic -A2; check chi_G directly for (A0, -A1, -A2, -S') vs (A0, A1, A2, S')
                    G1 = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
                    G2 = poly_sub((0,) + poly_cube(poly_sub((), A2)), poly_cube(A1_neg))
                    assert G2 == poly_sub((), G1)
                    neg_chks += 1

        # Compute exact AGL_1(F3) linear dual action L^* on deg xi < m!
        # Map b(T) -> c_scale * b(a_mul*T + b_sh) mod T^m (ignoring affine shift s_ab which only scales phase!)
        Tm = (0,) * m + (1,)
        seen_xi = set()
        orbits_agl: list[set[int]] = []
        basis_b = [((0,) * j + (1,)) for j in range(m)]
        # Build 6 group matrices on b-basis -> dual action on xi via <xi', b> = <xi, L_g(b)>
        dual_maps: list[list[int]] = []
        for a_mul in (1, 2):
            sgn_a = 1 if (a_mul == 1 or (m % 2 == 0)) else 2
            for b_sh in (0, 1, 2):
                # L_g(b) = sgn_a * b(a_mul*T + b_sh)
                # Compute L_g*(xi) by checking res_inf(xi * L_g(e_j), T^m) for basis e_j = T^j
                cols_img = [
                    poly_mul((sgn_a,), poly_eval_shift(poly_eval_scale_T(e_j, a_mul), b_sh))
                    for e_j in basis_b
                ]
                mp = [0] * ny0
                for xi in range(ny0):
                    xp = itop(xi)
                    # Want xi' such that coeff_{T^{m-1-j}}(xi') == res_inf(xp * cols_img[j], T^m)
                    coeffs_xip = [0] * m
                    for j in range(m):
                        coeffs_xip[m - 1 - j] = res_inf_coeff(poly_mul(xp, cols_img[j]), Tm)
                    mp[xi] = ptoi(poly_trim(coeffs_xip))
                dual_maps.append(mp)

        for xi in range(ny0):
            if xi in seen_xi:
                continue
            orb = {mp[xi] for mp in dual_maps}
            assert 0 not in orb or xi == 0
            seen_xi |= orb
            orbits_agl.append(orb)

        # Also check how T_hat(xi) transforms under T -> T + a0 via joint (xi, eta) coupling at m=2!
        if m == 2:
            # Verify: sum_{A2, A1} psi(xi, A2) psi_1(eta, A1) T_{A2}(S', A1) under T -> T + 1
            # maps (xi, eta) -> (L_1^*(xi) + 1*eta mod T^m, L1_eta^*(eta)) up to phase!
            T_plus1 = (1, 1)
            eta_N = 3 ** (m + 1)
            Tm1 = (0,) * (m + 1) + (1,)
            # Build joint FT: F_hat(xi, eta, S')
            F_hat = {}
            for xi in range(ny0):
                xp = itop(xi)
                for eta in range(eta_N):
                    ep = itop(eta)
                    acc = [0j] * ny0
                    for A2 in A2s:
                        ph2 = W3 ** res_inf_coeff(poly_mul(xp, A2), Tm)
                        for c, A1 in enumerate(all_A1s):
                            ph = ph2 * (W3 ** res_inf_coeff(poly_mul(ep, A1), Tm1))
                            for si in range(ny0):
                                acc[si] += ph * T_by_A2[A2][si][c]
                    F_hat[(xi, eta)] = acc
            # Verify exact identity at xi=0, eta!=0:
            # Since T_{A2(T+1)}(S'(T+1), A1(T+1) - A2(T+1)) == T_{A2(T)}(S'(T), A1(T)),
            # substituting A2' = A2(T+1), A1' = A1(T+1) - A2' => A1(T) = A1'(T-1) + A2'(T-1):
            # psi_1(eta, A1(T)) = const * psi_1(eta', A1') * psi(Pi_m(eta'), A2')
            # where eta' = L_{-1}^*(eta) and Pi_m(eta') = eta' div T!
            for eta in (1, 3, 4, 9, 13):
                ep = itop(eta)
                basis_1 = [((0,) * j + (1,)) for j in range(m + 1)]
                c_ep = [res_inf_coeff(poly_mul(ep, poly_eval_shift(ej, 2)), Tm1) for ej in basis_1]
                ep_new = poly_trim([c_ep[m - j] for j in range(m + 1)])
                xi_new = ptoi(poly_trim([c_ep[m - 1 - j] for j in range(m)]))
                n_lhs = sum(abs(z) ** 2 for z in F_hat[(0, eta)])
                n_rhs = sum(abs(z) ** 2 for z in F_hat[(xi_new, ptoi(ep_new))])
                assert abs(n_lhs - n_rhs) < 1e-8
                joint_eta_coupling_m2 += 1

        max_orb = max(len(o) for o in orbits_agl)
        non_zero_orbs = [len(o) for o in orbits_agl if 0 not in o]
        orbit_stats_by_m[m] = {
            "n_orbits": len(orbits_agl),
            "max_orb": max_orb,
            "mean_nz_orb": sum(non_zero_orbs) / max(1, len(non_zero_orbs)),
            "xi0_orb_size": 1,
        }

    print(f"  [1A] Scaling, T -> T+a0, & AGL_1 / PGL_2 Action on xi:")
    print(f"       * Exact covariance checks (0 mismatches): T->T+a0 ({trans_chks}), T->-T ({t_scale_chks}), "
          f"G->-G ({neg_chks}), joint (xi=0,eta)->(Pi(eta),L*eta) ({joint_eta_coupling_m2}).")
    for m in (1, 2, 3, 4):
        os_m = orbit_stats_by_m[m]
        print(f"       * m={m} (3^m={3**m:2d}): AGL_1(F3) orbits={os_m['n_orbits']:2d}, xi=0 orbit size={os_m['xi0_orb_size']}, "
              f"max_orbit={os_m['max_orb']} (<=6), mean_nz_orbit={os_m['mean_nz_orb']:.2f} (vs 3^{{0.5m}}={3**(0.5*m):.2f}).")
    print("       * Note: Over fixed F_3, |AGL_1(F3)|=6 & |PGL_2(F3)|=24 are O(1), AND xi=0 is ALWAYS fixed (orbit=1)!")

    # -----------------------------------------------------------------------
    # (1B) Cube-Shift Coupling (F -> F + h0^3) & Conductor Multiplication (A2 == r mod M)
    # -----------------------------------------------------------------------
    # Test cube-shift coupling at m=2, 3:
    # 1) F -> F + h0^3 (deg h0 <= m) shifts A0 -> A0 + h0 => exact invariance (0 coupling to xi != 0).
    # 2) Asymmetric 2nd-factor cube shift mu(F) mu(F + 1 + h0^3) = chi_G((A0 A2 + S - A1^2)(A0 A2 + S - A1^2 + (1+h0) A2))
    #    => measure coupling matrix C_cube(xi) = E_{H in P_{<=m}} |<T_hat^{[H]}(xi), T_hat(0)>_F| / ||T_hat(0)||_F^2.
    cube_inv_chks = 0
    cube_coup_stats: dict[int, dict[str, float]] = {}
    for m_c in (2, 3):
        kd = kdata[m_c]
        ny0 = kd["ny0"]
        A2s = kd["A2s"]
        all_A1s = kd["all_A1s"]
        nA1 = len(all_A1s)
        Tm = (0,) * m_c + (1,)
        A0s = [sieve8.polys[i] for i in range(3 ** (m_c + 1))]
        # 1) Verify box shift A0 -> A0 + h0 invariance on m_c=2
        if m_c == 2:
            for h0 in A0s[:9]:
                for A2 in A2s[:3]:
                    for c in kd["cop_cols_by_A2"][A2][:4]:
                        A1 = all_A1s[c]
                        G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
                        A1_2 = poly_mul(A1, A1)
                        v_orig = sum(chi3_poly(poly_mul(poly_sub(poly_mul(A0, A2), A1_2), poly_add(poly_sub(poly_mul(A0, A2), A1_2), A2)), G) for A0 in A0s)
                        v_sh = sum(chi3_poly(poly_mul(poly_sub(poly_mul(poly_add(A0, h0), A2), A1_2), poly_add(poly_sub(poly_mul(poly_add(A0, h0), A2), A1_2), A2)), G) for A0 in A0s)
                        assert v_orig == v_sh == kd["T_by_A2"][A2][0][c]
                        cube_inv_chks += 1

        # 2) Compute coupling between T_hat(0) and T_hat^{[H]}(xi) across H = 1 + h0 for deg h0 <= 1 (9 shifts at m=2,3)
        T_hat0 = part0[m_c]["T_hat"][0]
        norm0_2 = sum(z.real * z.real + z.imag * z.imag for row in T_hat0 for z in row)
        h_list = [sieve8.polys[i] for i in range(9)]  # h = 0, 1, 2, T, ...
        if m_c == 2:
            # Exhaustive over ALL 27 H in P_{<=2} at m=2!
            h_list = [sieve8.polys[i] for i in range(27)]
        mean_diag_coup = [0.0] * ny0
        # Note T_{A2}^{[H]}(S', A1) at S'=0 vs full: chi_G((A0 A2 + S - A1^2)(A0 A2 + S - A1^2 + H*A2))
        # Fast computation via precomputed chi_G(u^2 - A2^2) on deg u <= 2m? Wait: factor 2 has H*A2, NOT A2!
        # Since H in P_{<=1} (or m=2), deg(u + H*A2) <= m + deg H <= 2m only for deg H <= m!
        # Wait: A0*A2 + S - A1^2 + H*A2 = (A0 + H)*A2 + S - A1^2, so deg <= 2m+1!
        if m_c == 2:
            # Precompute g(A2, c, A0_val) = chi_G(A0_val*A2 - A1^2 + S)? Wait: S = A1^3 S' mod A2 shifts A0*A2 + S!
            # Direct on m=2: 9 A2 * 27 A1 * 9 S' * 27 A0 = ~59k chi3_poly per H, or precompute chi_G(u) for deg u <= 4?
            # Note deg(A0 A2 + S - A1^2) <= 4 (only 243 polynomials!)
            chi_by_pair: dict[tuple[Poly, int], list[int]] = {}
            for A2 in A2s:
                tA23 = (0,) + poly_cube(A2)
                for c in kd["cop_cols_by_A2"][A2]:
                    G = poly_sub(tA23, poly_cube(all_A1s[c]))
                    chi_by_pair[(A2, c)] = [chi3_poly(sieve8.polys[u], G) for u in range(729)]
            sp_polys = [itop(si) for si in range(ny0)]
            for H in h_list:
                HA2_by_A2 = {A2: poly_mul(H, A2) for A2 in A2s}
                T_H_hat = [[[0j] * nA1 for _ in range(ny0)] for _ in range(ny0)]
                # Build T_{A2}^{[H]} then FFT over A2
                T_H_A2: dict[Poly, list[list[float]]] = {}
                for A2 in A2s:
                    Tm = [[0.0] * nA1 for _ in range(ny0)]
                    HA2 = HA2_by_A2[A2]
                    for c in kd["cop_cols_by_A2"][A2]:
                        ct = chi_by_pair[(A2, c)]
                        A1 = all_A1s[c]
                        A1_2 = poly_mul(A1, A1)
                        A1_3 = poly_cube(A1)
                        for si in range(ny0):
                            S = poly_mod(poly_mul(A1_3, sp_polys[si]), A2)
                            bs = poly_sub(S, A1_2)
                            tot = 0
                            for A0 in A0s:
                                f1 = poly_add(poly_mul(A0, A2), bs)
                                f2 = poly_add(f1, HA2)
                                tot += ct[ptoi(f1)] * ct[ptoi(f2)]
                            Tm[si][c] = float(tot)
                    T_H_A2[A2] = Tm
                for si in range(ny0):
                    for c in range(nA1):
                        arr = [complex(T_H_A2[A2][si][c], 0.0) for A2 in A2s]
                        spec = fft3_cpx(arr, m_c)
                        for xi in range(ny0):
                            T_H_hat[xi][si][c] = spec[kd["rev_idx"][xi]]
                # Verify H=(1,) recovers T_hat!
                if H == (1,):
                    for xi in range(ny0):
                        for si in range(ny0):
                            for c in range(nA1):
                                assert abs(T_H_hat[xi][si][c] - part0[m_c]["T_hat"][xi][si][c]) < 1e-7
                    cube_inv_chks += 1
                for xi in range(ny0):
                    ov = sum(
                        T_H_hat[xi][si][c].real * T_hat0[si][c].real + T_H_hat[xi][si][c].imag * T_hat0[si][c].imag
                        for si in range(ny0) for c in range(nA1)
                    )
                    ov_im = sum(
                        T_H_hat[xi][si][c].imag * T_hat0[si][c].real - T_H_hat[xi][si][c].real * T_hat0[si][c].imag
                        for si in range(ny0) for c in range(nA1)
                    )
                    mean_diag_coup[xi] += math.hypot(ov, ov_im) / (norm0_2 * len(h_list))
            # Check correlation at xi=0 vs max xi!=0
            cube_coup_stats[m_c] = {
                "xi0_coup": mean_diag_coup[0],
                "max_xinz_coup": max(mean_diag_coup[1:]),
                "mean_xinz_coup": sum(mean_diag_coup[1:]) / (ny0 - 1),
            }

    # 2) Conductor Multiplication / Congruence Projection A2 == r (mod M) across m = 2, 3, 4!
    cond_chks = 0
    cond_stats_by_m: dict[int, dict[str, Any]] = {}
    for m in (2, 3, 4):
        kd = kdata[m]
        ny0 = kd["ny0"]
        nA1 = len(kd["all_A1s"])
        A2s = kd["A2s"]
        Tm = (0,) * m + (1,)
        eT = part0[m]["eT"]
        diag_T = part0[m]["diag_T"]
        d_M_list = [1] if m == 2 else [1, 2]
        per_dM: dict[int, dict[str, Any]] = {}
        for dM in d_M_list:
            Ms = [sieve8.polys[i] for i in range(3 ** dM, 2 * (3 ** dM))]
            hit_cnt = [0] * ny0
            vm_sizes = []
            max_coset_ratio = 0.0
            for M in Ms:
                # Find V_M^perp = {xi < T^m : res_inf(xi * M * h, T^m) = 0 for all deg h < m - dM}
                vm_perp = []
                hs = [itop(hi) for hi in range(3 ** (m - dM))]
                Mhs = [poly_mul(M, h) for h in hs]
                for xi in range(ny0):
                    xp = itop(xi)
                    if all(res_inf_coeff(poly_mul(xp, mh), Tm) == 0 for mh in Mhs):
                        vm_perp.append(xi)
                        hit_cnt[xi] += 1
                assert len(vm_perp) == 3 ** dM
                vm_sizes.append(len(vm_perp))

                # Verify exact Poisson/Parseval identity:
                # sum_{deg r < dM} ||sum_{A2 == r mod M} T_{A2}||_F^2 == 3^{-dM} sum_{xi in V_M^perp} ||T_hat(xi)||_F^2
                lhs_coset = 0.0
                for ri in range(3 ** dM):
                    rp = itop(ri)
                    sub_A2 = [A2 for A2 in A2s if poly_mod(A2, M) == rp]
                    assert len(sub_A2) == 3 ** (m - dM)
                    T_sub = [[0.0] * nA1 for _ in range(ny0)]
                    for A2 in sub_A2:
                        Tm_a = kd["T_by_A2"][A2]
                        for si in range(ny0):
                            row = Tm_a[si]
                            ts = T_sub[si]
                            for c in range(nA1):
                                ts[c] += row[c]
                    lhs_coset += sum(x * x for row in T_sub for x in row)
                rhs_vm = (3.0 ** (-dM)) * sum(eT[xi] for xi in vm_perp)
                assert abs(lhs_coset - rhs_vm) < 1e-6 * max(1.0, lhs_coset)
                cond_chks += 1
                max_coset_ratio = max(max_coset_ratio, lhs_coset / diag_T)

            nz_hits = [hit_cnt[xi] for xi in range(1, ny0) if hit_cnt[xi] > 0]
            per_dM[dM] = {
                "n_M": len(Ms),
                "vm_size": 3 ** dM,
                "n_xi_reached": len(nz_hits),
                "mean_hit_frac": (sum(hit_cnt[1:]) / ((ny0 - 1) * len(Ms))),
                "max_coset_over_diag": max_coset_ratio,
            }
        cond_stats_by_m[m] = per_dM

    print(f"\n  [1B] Cube-Shift Coupling (F -> F + h0^3) & Conductor Multiplication (A2 == r mod M):")
    print(f"       * Box cube-shift F -> F + h0^3 (deg h0 <= m) invariance checks: {cube_inv_chks} (0 mismatches; 0 xi-coupling).")
    print(f"       * Asymmetric 2nd-factor cube-shift mu(F)mu(F+1+h0^3) coupling at m=2 (27 shifts):")
    print(f"         mean |<T_hat^[H](xi), T_hat(0)>|/||T_hat(0)||^2: xi=0 -> {cube_coup_stats[2]['xi0_coup']:.4f} | "
          f"max(xi!=0) -> {cube_coup_stats[2]['max_xinz_coup']:.4f} | mean(xi!=0) -> {cube_coup_stats[2]['mean_xinz_coup']:.4f}.")
    print(f"       * Conductor congruence A2 == r (mod M) Poisson/Parseval checks: {cond_chks} (0 mismatches):")
    for m in (2, 3, 4):
        parts = []
        for dM, st in cond_stats_by_m[m].items():
            parts.append(
                f"dM={dM} (|V_M^perp|={st['vm_size']}, reached {st['n_xi_reached']}/{3**m-1} xi!=0, coset/Diag={st['max_coset_over_diag']:.3f})"
            )
        print(f"         m={m}: " + " | ".join(parts))

    # -----------------------------------------------------------------------
    # (1C) Additive Polynomial Amplifier L(xi) = sum_B beta_B psi(xi, B)
    # -----------------------------------------------------------------------
    shift_chks = 0
    u_orth_chks = 0
    cshift_by_m: dict[int, dict[int, int]] = {}
    amp_results_by_m: dict[int, list[dict[str, Any]]] = {}

    for m in (1, 2, 3, 4):
        kd = kdata[m]
        ny0 = kd["ny0"]
        nA1 = len(kd["all_A1s"])
        A2s = kd["A2s"]
        T_by_A2 = kd["T_by_A2"]
        Tm = (0,) * m + (1,)
        a2_by_bi = [poly_add(Tm, itop(bi)) for bi in range(ny0)]

        # Verify constant shift deg(Delta)=0 => U_{A2}^* U_{A2+Delta} == I_{3^m} at m=1,2,3!
        if m <= 3:
            for c_const in (1, 2):
                A2 = A2s[0]
                A2p = poly_add(A2, (c_const,))
                U1 = kd["U_by_A2"][A2]
                U2 = kd["U_by_A2"][A2p]
                for i in range(ny0):
                    for j in range(ny0):
                        ov = sum(U1[y0][i].conjugate() * U2[y0][j] for y0 in range(ny0))
                        tgt = 1.0 if i == j else 0.0
                        assert abs(ov - tgt) < 1e-11
                        u_orth_chks += 1

        # Compute EXACT integer C_shift(Delta) = sum_{A2 in M_m} <T_{A2}, T_{A2 + Delta}>_F for ALL Delta < T^m!
        # Notice via xi-Parseval: C_shift(Delta) == 3^{-m} sum_xi conj(psi(xi, Delta)) ||T_hat(xi)||_F^2!
        # AND we compute it directly in exact integer arithmetic for ALL Delta (fast via flattened columns/matrices?
        # Wait: at m=4, 81*81*243 = 1.59M ints; 81*81 pairs * 19,683 = 129M ops in Python -> better compute via IFFT of eT
        # AND verify exact integer dot product on sampled Deltas + ALL Deltas at m<=3!)
        flat_T = [[T_by_A2[a2_by_bi[bi]][si][c] for si in range(ny0) for c in range(nA1)] for bi in range(ny0)]
        diag_int = sum(x * x for row in flat_T for x in row)
        assert abs(diag_int - part0[m]["diag_T"]) < 1e-4

        eT = part0[m]["eT"]
        # Exact IFFT over xi to get C_shift(Delta):
        # eT[xi] = ||T_hat(xi)||_F^2 = sum_{bi, bj} conj(psi(xi, bi)) psi(xi, bj) <T_bi, T_bj>
        # Since psi(xi, bi) = W3^{<rev(xi), bi>}, arrange arr_k[rev_idx[xi]] = eT[xi]:
        # sum_k arr_k[k] W3^{<k, Delta>} / ny0 == sum_{xi} eT[xi] psi(xi, Delta) / ny0 == C_shift(Delta)!
        rev_idx = kd["rev_idx"]
        arr_k = [0j] * ny0
        for xi in range(ny0):
            arr_k[rev_idx[xi]] = complex(eT[xi], 0.0)
        cs_cpx = fft3_cpx(arr_k, m)
        cshift: dict[int, int] = {}
        for di in range(ny0):
            val_r = cs_cpx[di].real / ny0
            iv = int(round(val_r))
            assert abs(val_r - iv) < 1e-4 and abs(cs_cpx[di].imag / ny0) < 1e-4
            cshift[di] = iv
        assert cshift[0] == diag_int

        # Verify exact integer dot product against IFFT on ALL Deltas for m<=2 and sampled Deltas for m=3,4!
        omul = operator.mul
        check_dis = range(ny0) if m <= 2 else (0, 1, 2, 3, 4, ny0 // 3, ny0 - 1)
        for di in check_dis:
            acc = 0
            for bi in range(ny0):
                bj = ptoi(poly_add(itop(bi), itop(di)))
                acc += sum(map(omul, flat_T[bi], flat_T[bj]))
            assert acc == cshift[di]
            shift_chks += 1
        # Verify sum_{Delta} C_shift(Delta) == ||T_avg||_F^2 (exact integer!)
        tavg_f2_int = int(round(eT[0]))
        assert sum(cshift.values()) == tavg_f2_int
        cshift_by_m[m] = cshift

        # Evaluate 6 explicit amplifier families + Oracle in EXACT Fraction arithmetic!
        # L(xi) = sum_{B < T^m} beta_B psi(xi, B)
        # Bound: ||T_hat(0)||_F^2 <= (3^m * ||beta||_2^2 / |L(0)|^2) * Diag
        #                          + (3^m / |L(0)|^2) * sum_{Delta != 0} (beta * beta_tilde)(Delta) * C_shift(Delta)
        # Also compute exact Fraction RHS = (3^m / |L(0)|^2) * sum_{Delta} (beta * beta_tilde)(Delta) * C_shift(Delta)
        # and exact L1 shift bound = (3^m / |L(0)|^2) * sum_{Delta != 0} |(beta * beta_tilde)(Delta)| * |C_shift(Delta)|.
        def eval_amplifier(name: str, beta: list[Fraction]) -> dict[str, Any]:
            l0 = sum(beta)
            b2 = sum(x * x for x in beta)
            assert l0 != 0
            k_amp = (l0 * l0) / b2  # effective coupled frequency count
            diag_mult = Fraction(ny0) / k_amp
            # Compute exact autocorrelation conv(Delta) = sum_{B1 - B2 = Delta} beta_{B1} * beta_{B2}
            conv: dict[int, Fraction] = defaultdict(Fraction)
            nz_b = [(bi, beta[bi]) for bi in range(ny0) if beta[bi] != 0]
            for b1, v1 in nz_b:
                p1 = itop(b1)
                for b2i, v2 in nz_b:
                    di = ptoi(poly_sub(p1, itop(b2i)))
                    conv[di] += v1 * v2
            assert conv[0] == b2
            rhs_exact = Fraction(ny0) * sum(conv[di] * cshift[di] for di in conv) / (l0 * l0)
            diag_part = diag_mult * diag_int
            shift_signed = rhs_exact - diag_part
            shift_l1 = Fraction(ny0) * sum(abs(conv[di]) * abs(cshift[di]) for di in conv if di != 0) / (l0 * l0)
            return {
                "name": name,
                "supp": len(nz_b),
                "k_amp": k_amp,
                "diag_mult": diag_mult,
                "rhs_over_diag": float(rhs_exact / diag_int),
                "diag_part_over_diag": float(diag_part / diag_int),
                "shift_signed_over_diag": float(shift_signed / diag_int),
                "shift_l1_over_diag": float(shift_l1 / diag_int),
                "d4_exp_asymp": 4.5 + 1.0 - (math.log(float(k_amp), 3) / m),
            }

        amps: list[dict[str, Any]] = []
        # 1) Full trivial (beta = 1 everywhere => L(xi) = 3^m 1_{xi=0})
        amps.append(eval_amplifier("Full_1 (xi=0)", [Fraction(1)] * ny0))
        # 2) Low-deg box deg B < d_B for d_B = floor(m/2)+1 (beats 3^{0.5m}) and d_B = m-1 (when m>=2)
        dB_half = (m // 2) + 1
        if dB_half <= m:
            amps.append(eval_amplifier(f"LowDeg(<{dB_half})", [Fraction(1 if i < 3 ** dB_half else 0) for i in range(ny0)]))
        if m >= 2 and m - 1 != dB_half:
            amps.append(eval_amplifier(f"LowDeg(<{m-1})", [Fraction(1 if i < 3 ** (m - 1) else 0) for i in range(ny0)]))
        # 3) Conductor congruence B in (T+1)*P_{<m-1} (when m>=2)
        if m >= 2:
            M1 = (1, 1)
            m_mults = {ptoi(poly_mul(M1, itop(hi))) for hi in range(3 ** (m - 1))}
            amps.append(eval_amplifier("Cond_(T+1)", [Fraction(1 if i in m_mults else 0) for i in range(ny0)]))
        # 4) Cube subspace {h^3 : 3 deg h < m}
        cube_set = {ptoi(poly_cube(itop(hi))) for hi in range(3 ** max(1, (m + 2) // 3)) if len(poly_cube(itop(hi))) - 1 < m}
        amps.append(eval_amplifier("Cube_Set", [Fraction(1 if i in cube_set else 0) for i in range(ny0)]))
        # 5) Char-weighted (2 + chi_P(T^m + B)) using irreducible P = T^2 + 1 (or T+1 for m=1)
        P_ch = (1, 0, 1) if m >= 2 else (1, 1)
        amps.append(eval_amplifier("Char_2+chi", [Fraction(2 + chi3_poly(a2_by_bi[i], P_ch)) for i in range(ny0)]))

        # Idealized subspace-oracle in xi-space matching K_amp = 3^{m-1} (i.e. K_xi = 3 active frequencies incl. xi=0):
        k_xi = min(ny0, 3 if m >= 2 else 1)
        k_amp_ora = Fraction(ny0, k_xi)
        nz_sorted = sorted(range(1, ny0), key=lambda xi: eT[xi])
        oracle_xis = [0] + nz_sorted[: k_xi - 1]
        oracle_rhs_over_diag = sum(eT[xi] for xi in oracle_xis) / diag_int
        amps.append({
            "name": f"Oracle_MinXi(K={k_amp_ora})",
            "supp": ny0,
            "k_amp": k_amp_ora,
            "diag_mult": Fraction(k_xi),
            "rhs_over_diag": oracle_rhs_over_diag,
            "diag_part_over_diag": float(k_xi),
            "shift_signed_over_diag": oracle_rhs_over_diag - float(k_xi),
            "shift_l1_over_diag": float("nan"),
            "d4_exp_asymp": 4.5 + 1.0 - (math.log(float(k_amp_ora), 3) / m),
        })
        amp_results_by_m[m] = amps

    print(f"\n  [1C] Additive Polynomial Amplifier L(xi) & Shift-Correlation C_shift(Delta) (0 mismatches):")
    print(f"       * Exact U_{{A2}}^* U_{{A2+c}} == I_{{3^m}} (deg(Delta)=0) checks: {u_orth_chks} | "
          f"C_shift(Delta) Parseval vs exact int checks: {shift_chks}.")
    print(f"       * C_shift(Delta != 0) Scaling across m = 1..4 (Target to beat 3^{{5m}} with 3^m mult: |C_shift| << 3^{{4m - del*m}}):")
    print(f"         {'m':>1s} | {'Diag=C(0)':>12s} | {'max|C(d!=0)|':>12s} | {'mean|C(d!=0)|':>13s} | "
          f"{'max|C|/Diag':>11s} | {'deg0 |C|/Diag':>13s} | {'log3(max|C|)/m':>14s}")
    print("         " + "-" * 96)
    max_c_list = []
    mean_c_list = []
    for m in (1, 2, 3, 4):
        cs = cshift_by_m[m]
        d0 = cs[0]
        nz = [abs(cs[di]) for di in range(1, 3 ** m)]
        mx = max(nz)
        mn = sum(nz) / len(nz)
        deg0_mx = max(abs(cs[1]), abs(cs[2]))
        max_c_list.append(float(mx))
        mean_c_list.append(mn)
        print(f"         {m:1d} | {d0:12d} | {mx:12d} | {mn:13.1f} | {mx/d0:11.4f} | {deg0_mx/d0:13.4f} | {math.log(mx, 3)/m:14.4f}")
    print("         (Note: Empirically max|C_shift(Delta!=0)| drops to <= 0.0026*Diag ~ 3^{2.91m} at m=4, YET analytically proving |C_shift| << 3^{4m} faces G1 != G2!)")

    print("\n       * Exact Fraction Amplifier Ledger at m = 3 & m = 4 (D4 exponent = 9/2 = 4.5; Target < 5.0 needs K_amp > 3^{0.5m}):")
    for m in (3, 4):
        print(f"         --- m = {m} (3^m = {3**m}, 3^{{0.5m}} = {3**(0.5*m):.2f}) ---")
        print(f"         {'Amplifier':>18s} | {'K_amp (Frac)':>14s} | {'3^m/K (Mult)':>12s} | {'D4_exp':>6s} | "
              f"{'RHS/Diag':>8s} | {'Shift_sgn/D':>11s} | {'Shift_L1/D':>10s}")
        for a in amp_results_by_m[m]:
            l1s = f"{a['shift_l1_over_diag']:10.4f}" if not math.isnan(a["shift_l1_over_diag"]) else "       N/A"
            ka_s = str(a["k_amp"]) if len(str(a["k_amp"])) <= 14 else f"{float(a['k_amp']):.2f}"
            dm_s = str(a["diag_mult"]) if len(str(a["diag_mult"])) <= 12 else f"{float(a['diag_mult']):.3f}"
            print(f"         {a['name']:>18s} | {ka_s:>14s} | {dm_s:>12s} | {a['d4_exp_asymp']:6.3f} | "
                  f"{a['rhs_over_diag']:8.4f} | {a['shift_signed_over_diag']:+11.4f} | {l1s}")

    # -----------------------------------------------------------------------
    # (1D) Can D4's Proof (3^{4.5m}) Be Tightened Unconditionally to 3^{4.0m + o(m)}?
    # -----------------------------------------------------------------------
    cg_m14: dict[int, dict[str, int]] = {}
    cg_chks = 0
    for m in (1, 2, 3):
        kd = kdata[m]
        ny0 = kd["ny0"]
        nq = 3 ** (m + 1)
        nA1 = len(kd["all_A1s"])
        A2s = kd["A2s"]
        r_polys = [itop(ri) for ri in range(ny0)]
        q_polys = [itop(qi) for qi in range(nq)]
        add_q_arr = None
        if c_lib is not None:
            add_q_arr = (ctypes.c_int32 * (nq * nq))(
                *[ptoi(poly_add(q_polys[qi], q_polys[vi])) for qi in range(nq) for vi in range(nq)]
            )

        l1_all = 0
        v_in = 0
        sum_by_a2_v: dict[tuple[Poly, int], int] = defaultdict(int)
        sum_by_a1_v: dict[tuple[int, int], int] = defaultdict(int)

        for a2_i, A2 in enumerate(A2s):
            A2_2 = poly_mul(A2, A2)
            tA23 = (0,) + poly_cube(A2)
            A2_c_arr = (ctypes.c_int8 * (m + 1))(*A2) if c_lib is not None else None
            u_diffs = None
            if c_lib is None or m <= 2:
                u_diffs = [
                    [poly_sub(poly_mul(poly_add(poly_mul(q, A2), r), poly_add(poly_mul(q, A2), r)), A2_2) for q in q_polys]
                    for r in r_polys
                ]
            for c in kd["cop_cols_by_A2"][A2]:
                A1 = kd["all_A1s"][c]
                G = poly_sub(tA23, poly_cube(A1))
                col_n2 = sum(kd["T_by_A2"][A2][si][c] ** 2 for si in range(ny0))
                dv0 = kd["diag_v0_by_pair"][(A2, c)]
                if c_lib is not None:
                    G_arr = (ctypes.c_int8 * len(G))(*G)
                    out_c_arr = (ctypes.c_int32 * nq)()
                    c_lib.eval_cg_from_a2_c(m, ny0, nq, A2_c_arr, G_arr, len(G) - 1, add_q_arr, out_c_arr)
                    c_vec = list(out_c_arr)
                if c_lib is None or (m <= 2 and c == kd["cop_cols_by_A2"][A2][0]):
                    assert u_diffs is not None
                    accum = [0.0] * nq
                    for r_vals in u_diffs:
                        h = [complex(float(chi3_poly(val, G)), 0.0) for val in r_vals]
                        fh = fft3_cpx(h, m + 1)
                        pwr = [complex(z.real * z.real + z.imag * z.imag, 0.0) for z in fh]
                        corr = fft3_cpx(pwr, m + 1)
                        for vi in range(nq):
                            accum[vi] += corr[vi].real / nq
                    c_vec_py = [int(round(accum[vi])) for vi in range(nq)]
                    assert max(abs(accum[vi] - c_vec_py[vi]) for vi in range(nq)) < 1e-5
                    if c_lib is not None:
                        assert c_vec == c_vec_py
                    else:
                        c_vec = c_vec_py
                assert c_vec[0] == dv0 and sum(c_vec) == col_n2
                cg_chks += 1
                s_vnz = 0
                for vi in range(1, nq):
                    cv = c_vec[vi]
                    l1_all += abs(cv)
                    s_vnz += cv
                    sum_by_a2_v[(A2, vi)] += cv
                    sum_by_a1_v[(c, vi)] += cv
                v_in += abs(s_vnz)

        a1_in = sum(abs(v) for v in sum_by_a2_v.values())
        a2_in = sum(abs(v) for v in sum_by_a1_v.values())
        sum_v = [sum(sum_by_a1_v.get((c, vi), 0) for c in range(nA1)) for vi in range(1, nq)]
        a1a2_in = sum(abs(x) for x in sum_v)
        signed_all = abs(sum(sum_v))
        cg_m14[m] = {
            "l1_all": l1_all, "a1_in": a1_in, "a2_in": a2_in,
            "a1a2_in": a1a2_in, "v_in": v_in, "signed_all": signed_all,
        }
    cg_m14[4] = kdata[4]["cg_summary_m4"]
    # Verify m=4 signed_all matches exact Diag_T - sum diag_v0!
    diag_t4 = int(round(part0[4]["diag_T"]))
    diag_v0_4 = sum(kdata[4]["diag_v0_by_pair"].values())
    assert cg_m14[4]["signed_raw"] == diag_t4 - diag_v0_4

    print(f"\n  [1D] Can D4 (3^{{4.5m}}) Be Tightened Unconditionally to 3^{{4.0m + o(m)}}? "
          f"(Exhaustive C(G,A2,v) for ALL m=1..4; m<=3 checks={cg_chks}, m=4 exact C-FFT over all 13,122 pairs, 0 mismatches):")
    print(f"  {'Averaging Order':>26s} | {'m=1':>9s} | {'m=2':>10s} | {'m=3':>11s} | {'m=4':>12s} | {'log3/m (1..4)':>23s} | {'slopes (1->2->3->4)':>21s}")
    print("  " + "-" * 120)
    orders = [
        ("0. Raw L1 sum|C(G,A2,v)|", "l1_all"),
        ("1. A1 inside: sum|sum_A1|", "a1_in"),
        ("2. A2 inside: sum|sum_A2|", "a2_in"),
        ("3. (A1,A2) inside: sum_v|.|", "a1a2_in"),
        ("4. v inside: sum|sum_v C|", "v_in"),
        ("5. Signed |Diag_{v!=0}|", "signed_all"),
    ]
    d4_slopes: dict[str, tuple[float, ...]] = {}
    for lbl, key in orders:
        vals = [max(1, cg_m14[m][key]) for m in (1, 2, 3, 4)]
        l3m = [math.log(vals[i], 3) / (i + 1) for i in range(4)]
        slps = [math.log(vals[i + 1] / vals[i], 3) for i in range(3)]
        d4_slopes[key] = tuple(slps)
        print(f"  {lbl:>26s} | {vals[0]:9d} | {vals[1]:10d} | {vals[2]:11d} | {vals[3]:12d} | "
              f"({l3m[0]:.2f},{l3m[1]:.2f},{l3m[2]:.2f},{l3m[3]:.2f}) | {slps[0]:.3f}->{slps[1]:.3f}->{slps[2]:.3f}")

    # Exact Fraction Analytic Threshold Ledger for D4 tightening (variables vs modulus degree)
    print("\n       * Exact Fraction Analytic Wall Ledger for Closing 4.5m -> 4.0m:")
    ledger = [
        ("D4 (u inner, v,A1,A2 out)", Fraction(2, 1), Fraction(3, 1), Fraction(9, 2), "PROVED (u-completion + GOS/Weil => 4.5m)"),
        ("v-inner (q mod G)", Fraction(1, 1), Fraction(3, 1), Fraction(6, 1), "NO-GO: dim(q)=m vs deg(G)=3m => Weil gives 6m"),
        ("A1-inner at fixed (u,v,A2)", Fraction(1, 1), Fraction(4, 1), Fraction(5, 1), "WALL: dim(A1)=m vs deg(W)=4m (1/4 Burgess wall, cubic)"),
        ("A1-CS (u inner, G1*G2)", Fraction(2, 1), Fraction(6, 1), Fraction(5, 1), "WALL: dim(u)=2m < deg(G1*G2)/2=3m (Weil fails)"),
        ("A2-inner at fixed (u,v,A1)", Fraction(1, 1), Fraction(7, 1), Fraction(5, 1), "WALL: A2 in both G(3m) & W(4m) => deg 7m"),
        ("(A1,A2)-inner (3m+3m mod)", Fraction(2, 1), Fraction(6, 1), Fraction(4, 1), "OPEN: needs bilinear dispersion in T A2^3 - A1^3"),
    ]
    for name, dim_v, deg_mod, exp_res, status in ledger:
        print(f"         - {name:28s}: var_dim={str(dim_v):>3s}m, mod_deg={str(deg_mod):>3s}m, bound=3^{{{str(exp_res)}m}} | {status}")

    print(f"  Part 1 completed cleanly in {time.perf_counter() - t0:.2f}s (0 mismatches).\n")
    return {
        "orbit_stats": orbit_stats_by_m,
        "cube_coup": cube_coup_stats,
        "cond_stats": cond_stats_by_m,
        "cshift": cshift_by_m,
        "amp_results": amp_results_by_m,
        "cg_m14": cg_m14,
        "d4_slopes": d4_slopes,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 2 -- Red-Team Anti-Circularity Audit & Honest Verdict
# ---------------------------------------------------------------------------

def build_slices_for_m(kd: dict[str, Any], include_unseen_orbits: bool = False) -> list[tuple[str, list[Poly]]]:
    A2s = kd["A2s"]
    m = kd["m"]
    slices: list[tuple[str, list[Poly]]] = []
    if m == 2:
        slices.append(("m2_FULL(9)", list(A2s)))
        for c in (0, 1, 2):
            slices.append((f"m2_a1!={c}(6)", [a for a in A2s if a[1] != c]))
            slices.append((f"m2_A2(0)!={c}(6)", [a for a in A2s if a[0] != c]))
    else:
        for c in (0, 1, 2):
            slices.append((f"m{m}_a{m-1}={c}({3**(m-1)})", [a for a in A2s if a[m - 1] == c]))
            slices.append((f"m{m}_A2(0)={c}({3**(m-1)})", [a for a in A2s if a[0] == c]))
        if include_unseen_orbits and m == 3:
            orbs = sorted({agl1_orbit(a) for a in A2s}, key=lambda o: (len(o), o))
            unseen = sorted(a for o in (orbs[0], orbs[5], orbs[6]) for a in o)
            slices.append((f"m3_unseen_orbs({len(unseen)})", unseen))
        slices.append((f"m{m}_FULL({len(A2s)})", list(A2s)))
    return slices


def precompute_redteam_contribs(kd: dict[str, Any]) -> dict[Poly, dict[str, Any]]:
    """
    Build TRUE and 3 adversarial Red-Team Fake Universes per A2:
      1) Off_InPhase_Fake:
           - Satisfies EXACT D4 (identical |T_{A2}(S', A1)| entrywise => 100% IDENTICAL Diag <= 3^{4.5m}!),
           - Keeps S'=0 (|Sigma_2|) 100% IDENTICAL to TRUE,
           - Phase-locks S'!=0 across A2 by deterministic Walsh pattern so ||T_hat(0)||_F^2 ~ c * 3^m * Diag >> 3^{5m}.
      2) Xi_Spike_Fake:
           - Satisfies EXACT D4 (scaled zero-mean pattern {sqrt(2), -1/sqrt(2), -1/sqrt(2)} in res_inf(xi_* A2, T^m)
             has mean square 1 => Diag ~ 100% IDENTICAL to TRUE!),
           - Keeps S'=0 (|Sigma_2|) 100% IDENTICAL to TRUE,
           - Keeps xi=0 FLAT (||T_hat(0)||_F^2 ~ Diag, fooling xi=0-only checks!),
           - Concentrates ~50% of entire Diag * 3^m energy into +-xi_* != 0 (xi_* = T^{m-1} + 1)!
      3) Diag_Uncollapsed_Fake:
           - Keeps S'=0 identical and xi-spectrum FLAT, while boosting S'!=0 by 3^{0.38m} so Diag fails < 3^{4.5m}.
    """
    m = kd["m"]
    ny0 = kd["ny0"]
    nA1 = len(kd["all_A1s"])
    T_by_A2 = kd["T_by_A2"]
    W_by_A2 = kd["W_by_A2"]
    perm_map = kd["perm_L_to_Sp"]
    rev_idx = kd["rev_idx"]
    A2s = kd["A2s"]

    walsh_ref = [[1.0 if ((si & c).bit_count() & 1) == 0 else -1.0 for c in range(nA1)] for si in range(ny0)]
    diag_boost = 3.0 ** (0.38 * m)
    # Choose xi_* != 0 that varies nontrivially across ALL slices a_{m-1}=c AND A2(0)=c:
    # xi_* = T^{m-1} + 1 (at m>=2) has res_inf(xi_* * b, T^m) = b_0 + b_{m-1} mod 3!
    Tm = (0,) * m + (1,)
    xi_star = (1,) + (0,) * (m - 2) + (1,) if m >= 2 else (1,)
    spike_gains = [math.sqrt(2.0), -1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)]

    # For Xi_Spike_Fake, keep S'=0 untouched and modulate S'!=0 by spike_gains[r] * T_true_ref?
    # Wait: if we multiply T_true[si][c] by spike_gains[r], and T_true varies with A2, it would stay flat!
    # An adversary builds Xi_Spike_Fake by locking S'!=0 amplitude onto an A2-independent template * spike_gains[r],
    # preserving exact per-slice / total Diag (scaling by rms_A2)!
    rms_T = [[0.0] * nA1 for _ in range(ny0)]
    for si in range(1, ny0):
        for c in range(nA1):
            s2 = sum(float(T_by_A2[A2][si][c]) ** 2 for A2 in A2s) / len(A2s)
            rms_T[si][c] = math.sqrt(s2)

    universe_names = ("TRUE", "Off_InPhase_Fake", "Xi_Spike_Fake", "Diag_Uncollapsed_Fake")
    contribs: dict[Poly, dict[str, Any]] = {}

    for A2 in A2s:
        Tm_int = T_by_A2[A2]
        Wm_true = W_by_A2[A2]
        perm = perm_map[A2]
        T_true = [[float(Tm_int[si][c]) for c in range(nA1)] for si in range(ny0)]

        # 1) Off_InPhase_Fake (identical Diag, identical S'=0, locked to xi=0)
        T_off = [row[:] for row in T_true]
        for si in range(1, ny0):
            for c in range(nA1):
                T_off[si][c] = walsh_ref[si][c] * abs(T_true[si][c])
        T_off_L = [[T_off[perm[li]][c] for c in range(nA1)] for li in range(ny0)]
        W_off = apply_V_to_real_mat(m, T_off_L, rev_idx)

        # 2) Xi_Spike_Fake (matching Diag, identical S'=0, flat xi=0, spiked at +-xi_star)
        r_star = res_inf_coeff(poly_mul(xi_star, A2), Tm)
        g_star = spike_gains[r_star]
        T_sp = [row[:] for row in T_true]
        for si in range(1, ny0):
            for c in range(nA1):
                T_sp[si][c] = g_star * walsh_ref[si][c] * rms_T[si][c]
        T_sp_L = [[T_sp[perm[li]][c] for c in range(nA1)] for li in range(ny0)]
        W_sp = apply_V_to_real_mat(m, T_sp_L, rev_idx)

        # 3) Diag_Uncollapsed_Fake (flat xi, identical S'=0, boosted Diag)
        T_diag = [row[:] for row in T_true]
        for si in range(1, ny0):
            T_diag[si] = [diag_boost * x for x in T_true[si]]
        T_diag_L = [[T_diag[perm[li]][c] for c in range(nA1)] for li in range(ny0)]
        W_diag = apply_V_to_real_mat(m, T_diag_L, rev_idx)

        contribs[A2] = {
            "TRUE": {"T": T_true, "W": Wm_true},
            "Off_InPhase_Fake": {"T": T_off, "W": W_off},
            "Xi_Spike_Fake": {"T": T_sp, "W": W_sp},
            "Diag_Uncollapsed_Fake": {"T": T_diag, "W": W_diag},
        }
    return contribs


def eval_slice_xi_obs(
    kd: dict[str, Any], A2_slice: list[Poly], contribs: dict[Poly, dict[str, Any]], c_lib: Any = None
) -> dict[str, dict[str, float]]:
    m = kd["m"]
    ny0 = kd["ny0"]
    nA1 = len(kd["all_A1s"])
    rev_idx = kd["rev_idx"]
    n_sl = len(A2_slice)
    norm_denom = float(n_sl * (3 ** (3 * m + 1)))
    a2_to_bi = {A2: ptoi(A2) - ny0 for A2 in A2_slice}
    bis = [a2_to_bi[A2] for A2 in A2_slice]
    universe_names = ("TRUE", "Off_InPhase_Fake", "Xi_Spike_Fake", "Diag_Uncollapsed_Fake")
    out: dict[str, dict[str, float]] = {}

    n_cells = ny0 * nA1
    tot_len = n_cells * ny0
    in_re_c = (ctypes.c_double * tot_len)() if c_lib is not None else None
    in_im_c = (ctypes.c_double * tot_len)() if c_lib is not None else None
    out_raw_c = (ctypes.c_double * ny0)() if c_lib is not None else None

    for uname in universe_names:
        if c_lib is not None and in_re_c is not None and in_im_c is not None and out_raw_c is not None:
            T_list = [contribs[A2][uname]["T"] for A2 in A2_slice]
            W_list = [contribs[A2][uname]["W"] for A2 in A2_slice]
            # 1) T-domain FFT via C helper
            ctypes.memset(in_re_c, 0, tot_len * 8)
            ctypes.memset(in_im_c, 0, tot_len * 8)
            diag_T = 0.0
            for idx_a, bi in enumerate(bis):
                Tm = T_list[idx_a]
                for si in range(ny0):
                    row = Tm[si]
                    base = si * nA1
                    for c in range(nA1):
                        vt = row[c]
                        if vt != 0.0:
                            in_re_c[(base + c) * ny0 + bi] = vt
                            diag_T += vt * vt
            c_lib.eval_slice_fft3_c(n_cells, m, ny0, in_re_c, in_im_c, out_raw_c)
            eT = [out_raw_c[rev_idx[xi]] for xi in range(ny0)]

            # 2) W-domain FFT via C helper
            ctypes.memset(in_re_c, 0, tot_len * 8)
            ctypes.memset(in_im_c, 0, tot_len * 8)
            diag_W = 0.0
            for idx_a, bi in enumerate(bis):
                Wm = W_list[idx_a]
                for si in range(ny0):
                    row = Wm[si]
                    base = si * nA1
                    for c in range(nA1):
                        vw = row[c]
                        if vw != 0j:
                            pos = (base + c) * ny0 + bi
                            in_re_c[pos] = vw.real
                            in_im_c[pos] = vw.imag
                            diag_W += vw.real * vw.real + vw.imag * vw.imag
            c_lib.eval_slice_fft3_c(n_cells, m, ny0, in_re_c, in_im_c, out_raw_c)
            eW = [out_raw_c[rev_idx[xi]] for xi in range(ny0)]
            assert abs(sum(eT) / ny0 - diag_T) < 1e-6 * max(1.0, diag_T)
            assert abs(sum(eW) / ny0 - diag_W) < 1e-5 * max(1.0, diag_W)
        else:
            eT = [0.0] * ny0
            eW = [0.0] * ny0
            diag_T = 0.0
            diag_W = 0.0
            for si in range(ny0):
                for c in range(nA1):
                    arrT = [0j] * ny0
                    arrW = [0j] * ny0
                    anyT = False
                    anyW = False
                    for A2 in A2_slice:
                        bi = a2_to_bi[A2]
                        vt = contribs[A2][uname]["T"][si][c]
                        if vt != 0.0:
                            arrT[bi] = complex(vt, 0.0)
                            diag_T += vt * vt
                            anyT = True
                        vw = contribs[A2][uname]["W"][si][c]
                        if vw != 0j:
                            arrW[bi] = vw
                            diag_W += vw.real * vw.real + vw.imag * vw.imag
                            anyW = True
                    if anyT:
                        sT = fft3_cpx(arrT, m)
                        for xi in range(ny0):
                            z = sT[rev_idx[xi]]
                            eT[xi] += z.real * z.real + z.imag * z.imag
                    if anyW:
                        sW = fft3_cpx(arrW, m)
                        for xi in range(ny0):
                            z = sW[rev_idx[xi]]
                            eW[xi] += z.real * z.real + z.imag * z.imag

        rho_diag = diag_T / norm_denom
        rho_tot = eT[0] / norm_denom
        rT_max = max(eT) / max(1e-12, diag_T)
        rT_0 = eT[0] / max(1e-12, diag_T)
        rW_max = max(eW) / max(1e-12, diag_W)
        kappa_T = sum((x / max(1e-12, diag_T)) ** 2 for x in eT) / ny0
        kappa_W = sum((x / max(1e-12, diag_W)) ** 2 for x in eW) / ny0

        # Obs 1 (Pure T-domain L^inf xi-max + rho_diag): catches Diag blowup, Off_InPhase (xi=0), and Xi_Spike (xi!=0)!
        obs1 = rho_diag + rT_max
        # Obs 2 (Dual-domain L^4 spectral flatness excess + xi=0 share + rho_diag):
        # catches Off_InPhase (rT_0 & kappa_T), Xi_Spike (kappa_T & kappa_W), and Diag_Uncollapsed (rho_diag)!
        obs2 = rho_diag + rT_0 + 3.0 * (max(0.0, kappa_T - 1.0) + max(0.0, kappa_W - 1.0))

        out[uname] = {
            "rho_diag": rho_diag,
            "rho_tot": rho_tot,
            "rT_0": rT_0,
            "rT_max": rT_max,
            "rW_max": rW_max,
            "kappa_T": kappa_T,
            "kappa_W": kappa_W,
            "obs1": obs1,
            "obs2": obs2,
        }
    return out


def run_part2_redteam_and_verdict(
    kdata: dict[int, dict[str, Any]], p0: dict[int, dict[str, Any]], p1: dict[str, Any], c_lib: Any = None
) -> None:
    print("=" * 120)
    print("[PART 2] Brutal Red-Team Anti-Circularity Audit (m=2 -> m=3, 4 Held-Out) & Honest Step-6/7 Verdict")
    print("=" * 120)
    t0 = time.perf_counter()

    c2 = precompute_redteam_contribs(kdata[2])
    c3 = precompute_redteam_contribs(kdata[3])
    c4 = precompute_redteam_contribs(kdata[4])

    des_slices = build_slices_for_m(kdata[2], include_unseen_orbits=False)
    ho3_slices = build_slices_for_m(kdata[3], include_unseen_orbits=True)
    ho4_slices = build_slices_for_m(kdata[4], include_unseen_orbits=False)

    des_res = [(name, eval_slice_xi_obs(kdata[2], slc, c2, c_lib)) for name, slc in des_slices]
    # Cross-check C helper vs pure Python on m=2 full slice (0 mismatches)
    if c_lib is not None:
        chk_py = eval_slice_xi_obs(kdata[2], des_slices[0][1], c2, None)
        for uname, vals in chk_py.items():
            assert abs(vals["obs1"] - des_res[0][1][uname]["obs1"]) < 1e-9
            assert abs(vals["obs2"] - des_res[0][1][uname]["obs2"]) < 1e-9
    ho3_res = [(name, eval_slice_xi_obs(kdata[3], slc, c3, c_lib)) for name, slc in ho3_slices]
    ho4_res = [(name, eval_slice_xi_obs(kdata[4], slc, c4, c_lib)) for name, slc in ho4_slices]

    fakes = ("Off_InPhase_Fake", "Xi_Spike_Fake", "Diag_Uncollapsed_Fake")
    tau_1 = 0.5 * (max(r["TRUE"]["obs1"] for _, r in des_res) + min(r[fn]["obs1"] for _, r in des_res for fn in fakes))
    tau_2 = 0.5 * (max(r["TRUE"]["obs2"] for _, r in des_res) + min(r[fn]["obs2"] for _, r in des_res for fn in fakes))

    print(f"  [2A] Frozen Observables (calibrated strictly on m=2 7 slices):")
    print(f"    * Obs 1 (T-domain: rho_diag + max_xi ||T_hat(xi)||_F^2/Diag < {tau_1:.4f}):")
    print(f"        m=2 Design: TRUE=[{min(r['TRUE']['obs1'] for _,r in des_res):.4f}..{max(r['TRUE']['obs1'] for _,r in des_res):.4f}] | "
          f"ALL-3-Fakes min={min(r[fn]['obs1'] for _,r in des_res for fn in fakes):.4f}")
    print(f"    * Obs 2 (Dual-domain: rho_diag + rT_0 + 3*(kap_T-1 + kap_W-1) < {tau_2:.4f}):")
    print(f"        m=2 Design: TRUE=[{min(r['TRUE']['obs2'] for _,r in des_res):.4f}..{max(r['TRUE']['obs2'] for _,r in des_res):.4f}] | "
          f"ALL-3-Fakes min={min(r[fn]['obs2'] for _,r in des_res for fn in fakes):.4f}")
    for fn in fakes:
        print(f"        m=2 {fn:22s}: Obs1 min={min(r[fn]['obs1'] for _,r in des_res):.4f}, Obs2 min={min(r[fn]['obs2'] for _,r in des_res):.4f}")

    for ho_lbl, ho_list in [("HELD-OUT m=3 (8 slices, incl. unseen AGL1 orbits)", ho3_res), ("HELD-OUT m=4 (7 slices)", ho4_res)]:
        n_sl = len(ho_list)
        p1_t = sum(1 for _, r in ho_list if r["TRUE"]["obs1"] < tau_1)
        p1_f = sum(1 for _, r in ho_list for fn in fakes if r[fn]["obs1"] >= tau_1)
        p2_t = sum(1 for _, r in ho_list if r["TRUE"]["obs2"] < tau_2)
        p2_f = sum(1 for _, r in ho_list for fn in fakes if r[fn]["obs2"] >= tau_2)
        print(f"\n    {ho_lbl}:")
        print(f"      Obs 1: TRUE={p1_t}/{n_sl} [{min(r['TRUE']['obs1'] for _,r in ho_list):.4f}..{max(r['TRUE']['obs1'] for _,r in ho_list):.4f}] | "
              f"ALL-3-Fakes rej={p1_f}/{3*n_sl} (min={min(r[fn]['obs1'] for _,r in ho_list for fn in fakes):.4f})")
        print(f"      Obs 2: TRUE={p2_t}/{n_sl} [{min(r['TRUE']['obs2'] for _,r in ho_list):.4f}..{max(r['TRUE']['obs2'] for _,r in ho_list):.4f}] | "
              f"ALL-3-Fakes rej={p2_f}/{3*n_sl} (min={min(r[fn]['obs2'] for _,r in ho_list for fn in fakes):.4f})")
        for fn in fakes:
            print(f"        {fn:22s}: Obs1 min={min(r[fn]['obs1'] for _,r in ho_list):.4f}, Obs2 min={min(r[fn]['obs2'] for _,r in ho_list):.4f}")
        assert p1_t == n_sl and p1_f == 3 * n_sl
        assert p2_t == n_sl and p2_f == 3 * n_sl
        _, full_r = ho_list[-1]
        for uname in ("TRUE", "Off_InPhase_Fake", "Xi_Spike_Fake", "Diag_Uncollapsed_Fake"):
            ru = full_r[uname]
            print(f"        {uname:22s}: rho_diag={ru['rho_diag']:5.3f}, rho_tot={ru['rho_tot']:6.3f}, rT_0={ru['rT_0']:6.3f}, "
                  f"rT_max={ru['rT_max']:6.3f}, kapT={ru['kappa_T']:6.3f}, kapW={ru['kappa_W']:6.3f} | Obs1={ru['obs1']:6.3f}, Obs2={ru['obs2']:6.3f}")

    # Honest Verdict
    s_m4 = p1["cg_m14"][4]
    st4 = p0[4]["st_T"]
    l1_slp = p1["d4_slopes"]["l1_all"][2]
    print("\n  [2B] UNVARNISHED STEP-6 VERDICT ON xi-PARSEVAL AMPLIFICATION OF UNCONDITIONAL D4:")
    print("       1) EMPIRICAL xi-SPECTRUM (GO): Across ALL m=1..4 & ALL strata (ALL_T, ALL_W, PieceA, PieceB, Smooth, S'=0),")
    print(f"          the xi-spectrum is FLAT near 1.0 (at m=4 ALL_T: xi=0 is {st4['r0']:.4f} [rank {st4['rank_0']}/81], "
          f"max_xi is {st4['max_r']:.4f}, kappa_xi={st4['kappa']:.4f}).")
    print("          NO xi mode (neither xi=0 nor T^{m-1}) spikes! 100% of frequencies beat 3^{5m} by ~3^m empirically.")
    print("       2) UNCONDITIONAL AMPLIFICATION / SYMMETRY COUPLING (NO-GO WITHOUT SHIFT BOUND):")
    print("          - (a) Scaling / AGL_1(F3) / PGL_2(F3): O(1) orbits (max <= 6 or <= 24) and xi=0 is a fixed point.")
    print("          - (b) Box cube-shift F -> F + h0^3 leaves T_hat(xi) invariant (0 coupling); conductor congruence A2 == r mod M")
    print("                couples xi=0 into V_M^perp (size 3^{dM}), which is strictly equivalent to an indicator amplifier.")
    print("          - (c) Additive polynomial amplifier L(xi) with |S| > 3^{0.5m} (e.g. LowDeg(<m-1)) easily defeats the")
    print("                diagonal term (3^{5.5m}/|S| < 3^{5m-del*m}) AND empirically gives RHS ~ 1.0*Diag,")
    print("                HOWEVER Parseval converts off-diagonal xi into sum_{Delta!=0} w(Delta) * C_shift(Delta).")
    print("                Even for constant shift Delta in F3^* (where U_{A2}^* U_{A2+Delta} == I), bounding")
    print("                |C_shift(Delta)| << 3^{4m-del*m} analytically STILL hits G1(A2) != G2(A2+Delta).")
    print(f"          - (d) D4 Tightening (4.5m -> 4.0m): Empirically, C(G,A2,v) raw L1 has m=3->4 slope {l1_slp:.4f}")
    print(f"                (m=4 L1={s_m4['l1_all']:,} vs Diag_v!=0={s_m4['signed_all']:,}), and putting A1/A2 inside")
    print("                cancels even deeper. YET analytically, every inside-averaging order hits a tight")
    print("                Weil/Burgess wall (m vs 3m, m vs 4m, or 2m vs 6m G1*G2).")
    print("       3) OVERALL VERDICT: CONDITIONAL-GO / ANALYTIC NO-GO FOR PURE PARSEVAL AMPLIFICATION:")
    print("          - Pure xi-Parseval + D4 ALONE cannot unconditionally prevent xi=0 from hoarding > 3^{0.5m}x Diag,")
    print("            because Off_InPhase_Fake proves a legal D4 matrix can concentrate at xi=0, and ANY constructive")
    print("            amplifier shifts the burden onto cross-A2 shift correlations C_shift(Delta!=0) with G1 != G2.")
    print("          - Closing the remaining gap reduces cleanly to bounding EITHER a single C_shift(Delta != 0) << 3^{4m-del*m}")
    print("            (e.g. for deg(Delta)=0 where U_{A2}^* U_{A2+Delta}=I) OR bilinear (A1,A2) dispersion.")
    print(f"  Part 2 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")


def main() -> None:
    t_start = time.perf_counter()
    print("exp42_q3_xi_parseval_amplification_D4.py -- Starting Q3 xi-Parseval Amplification of D4 Audit...")

    t_init = time.perf_counter()
    sieve11 = FastF3Sieve(11)
    primes_le6 = [
        sieve11.polys[i]
        for d in range(1, 7)
        for i in range(sieve11.q_pows[d], 2 * sieve11.q_pows[d])
        if sieve11.is_irr[i]
    ]
    kl_cache = build_kl_cache(primes_le6)
    ym_cache: dict[tuple[int, Poly], list[int]] = {}
    print(f"Built FastF3Sieve(11) & Kl_2 cache ({len(primes_le6)} primes deg<=6) in {time.perf_counter() - t_init:.2f}s.")

    kdata: dict[int, dict[str, Any]] = {}
    for m in (1, 2, 3):
        tm = time.perf_counter()
        kdata[m] = build_m_le3_data(m, sieve11, primes_le6, kl_cache, ym_cache)
        print(f"Built exhaustive m={m} data ({len(kdata[m]['A2s'])} A2 x {len(kdata[m]['all_A1s'])} A1) in {time.perf_counter() - tm:.2f}s.")

    c_lib, tmp_c_dir = compile_c_helper_lib()
    t_m4 = time.perf_counter()
    sieve8 = FastF3Sieve(8)
    kdata[4] = build_m4_exhaustive_data(sieve8, c_lib)
    print(f"Built exhaustive m=4 data (81 A2 x 243 A1 x 81 S' + W_by_A2 + ALL-pairs C(G,A2,v)) in {time.perf_counter() - t_m4:.2f}s.\n")

    p0 = run_part0_xi_parseval_and_spectrum(kdata)
    p1 = run_part1_amplification_and_d4(kdata, p0, sieve8, c_lib)
    run_part2_redteam_and_verdict(kdata, p0, p1, c_lib)

    if c_lib is not None and os.name == "nt":
        try:
            import _ctypes
            _ctypes.FreeLibrary(c_lib._handle)
        except Exception:
            pass
    if tmp_c_dir is not None:
        tmp_c_dir.cleanup()

    print(f"ALL ASSERTIONS PASSED (0 mismatches). Total runtime: {time.perf_counter() - t_start:.2f}s (EXIT=0).")


if __name__ == "__main__":
    main()
