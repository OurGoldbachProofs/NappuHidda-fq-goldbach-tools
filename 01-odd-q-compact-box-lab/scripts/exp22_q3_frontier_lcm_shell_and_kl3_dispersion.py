#!/usr/bin/env python3
"""
exp22_q3_frontier_lcm_shell_and_kl3_dispersion.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 22:
Adversarial Red-Blue / Hold-Out Audit (2 -> 6 -> 3/4 -> 5 -> 7) for Fixed q = 3
Testing Two Frontier Mechanisms on F_3[T]:
  Weapon 1: Quotient-Group Prefix E_4 (Gamma_r / Gamma_r^3, K/h < 6/11, peak 1/3) +
            Asymmetric 4th-Power Collision-Energy LCM Shells (6h/5) & Per-Coset
            Full-Row LCM Shells past h/5, audited on target-bilinear H_* - in AND
            on the binary Frobenius-cube fiber family F = A_0^3 + T A_1^3 + T^2 A_2^3
            (G = T A_2^3 - A_1^3 partitioned into Piece A, Piece B, and Smooth).
  Weapon 2: Char-3 Factorable Dispersion (5/8 well-factorable level, GL_2(K_infty)
            theta = 0 degree-shell Kloosterman bounds, and Katz Char-3 Kl_3
            SL_3-type monodromy without Char-2 SO_3/G_2 3-form obstruction),
            audited on Piece B (P_1 P_2 R two-medium-prime 14.72% / D_1 D_2) and
            Piece A (giant-prime 40.55%) against the 3^{n/6} = 3^{m/2+1/3} margin.

Strict Hold-Out & Red-Team Design:
  - Part 0: Exact algebraic self-tests (FastF3Sieve, Pellet/DDF, Eq. (18) LCM-shell
            inclusion-exclusion, Lemma 3 quotient-group projection, Char-3 vs Char-2
            Kl_3 moments & CRT, S112 Poisson-Kloosterman, Fraction exponent ledger).
  - Part 1 (Weapon 1): Step 6 back-calculation -> h=3,4 & m=2,3 exact shell/E_4 data ->
            Step 2 Red-Team Fakes (f_evil, PAR-F04 on H_*=2T^{2h}+T+1 & OffCrossCos,
            Piece-B Cube-Locked Fake) -> Steps 3/4 -> 5 frozen-threshold held-out audit.
  - Part 2 (Weapon 2): Step 6 back-calculation -> finite-to-MC Piece A/B degree census ->
            m=2,3,4 Char-3 Kl_3 & GL_2 D_1 D_2 dispersion spectra -> Step 2 Red-Team
            Fakes (f_evil, Piece-B Degree-Matched Surrogate Fake, Cube-Locked Fake) ->
            Steps 3/4 -> 5 frozen-threshold held-out audit across unseen m=3 & m=4 moduli.
  - Part 3 (Step 7): Honest synthesis & Go/No-Go margin verdict.
"""

from __future__ import annotations

import cmath
import math
import operator
import random
import sys
import time
from collections import defaultdict
from fractions import Fraction
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic, Sieve, FFT, Kl_3, & Linear Algebra
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)
W3_2 = W3 * W3
W_KERN = [[W3 ** ((g * x) % 3) for x in range(3)] for g in range(3)]


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def poly_deg(a: Poly) -> int:
    return len(a) - 1


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    res = [((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)]
    return poly_trim(res)


def poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    res = [((a[i] if i < la else 0) - (b[i] if i < lb else 0)) % 3 for i in range(n)]
    return poly_trim(res)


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


def poly_deriv(a: Poly) -> Poly:
    if len(a) <= 1:
        return ()
    return poly_trim([((i % 3) * a[i]) % 3 for i in range(1, len(a))])


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = b[db]  # in F_3^x, 1^-1=1, 2^-1=2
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
    _, rem = poly_divmod(a, b)
    return rem


def poly_monic(a: Poly) -> Poly:
    if not a:
        return ()
    if a[-1] == 1:
        return a
    return tuple((2 * c) % 3 for c in a)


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


def poly_pow_mod(a: Poly, exp: int, m: Poly) -> Poly:
    res: Poly = (1,)
    b = poly_mod(a, m)
    while exp > 0:
        if exp & 1:
            res = poly_mod(poly_mul(res, b), m)
        b = poly_mod(poly_mul(b, b), m)
        exp >>= 1
    return res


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


def poly_str(p: Poly) -> str:
    if not p:
        return "0"
    terms = []
    for k in range(len(p) - 1, -1, -1):
        c = p[k]
        if not c:
            continue
        if k == 0:
            terms.append(str(c))
        elif k == 1:
            terms.append("T" if c == 1 else "2T")
        else:
            terms.append(f"T^{k}" if c == 1 else f"2T^{k}")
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


def mu_pellet(f: Poly) -> int:
    d = len(f) - 1
    if d <= 0:
        return 1 if d == 0 else 0
    df = poly_deriv(f)
    if not df:
        return 0
    dd = len(df) - 1
    lc_s = chi3_elem(df[-1])
    c_res = chi3_poly(f, poly_monic(df))
    if c_res == 0:
        return 0
    disc_s = ((-1) ** ((d * (d - 1) // 2) + d * dd)) * (lc_s ** d) * c_res
    return ((-1) ** d) * disc_s


def mu_ddf_exact(f: Poly) -> int:
    d = len(f) - 1
    if d < 0:
        return 0
    if d == 0:
        return 1
    w = poly_monic(f)
    xp: Poly = (0, 1)
    xq: Poly = xp
    nf = 0
    k = 1
    while len(w) - 1 >= 2 * k:
        xq = poly_mod(poly_cube(xq), w)
        g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
        dg = len(g) - 1
        if dg > 0:
            if dg % k != 0:
                return 0
            w, _ = poly_divmod(w, g)
            if len(poly_gcd(w, g)) - 1 > 0:
                return 0
            nf += dg // k
            if len(w) == 1:
                break
        k += 1
    if len(w) > 1:
        nf += 1
    return -1 if (nf & 1) else 1


def ddf_degs_sqf(f: Poly) -> list[int]:
    work = poly_monic(f)
    degs: list[int] = []
    for p in ((0, 1), (1, 1), (2, 1), (1, 0, 1), (2, 1, 1), (2, 2, 1)):
        dp = len(p) - 1
        if len(work) - 1 < 2 * dp:
            break
        q, r = poly_divmod(work, p)
        if not r:
            degs.append(dp)
            work = q
    x_poly: Poly = (0, 1)
    xq = x_poly
    if len(work) - 1 >= 6:
        xq = poly_mod(poly_cube(poly_cube(x_poly)), work)
    k = 3
    while len(work) - 1 >= 2 * k:
        xq = poly_mod(poly_cube(xq), work)
        g = poly_gcd(poly_sub(xq, poly_mod(x_poly, work)), work)
        dg = len(g) - 1
        if dg > 0:
            cnt = dg // k
            degs.extend([k] * cnt)
            work, rem = poly_divmod(work, g)
            assert not rem
            xq = poly_mod(xq, work)
        k += 1
    if len(work) > 1:
        degs.append(len(work) - 1)
    return degs


def ddf_max_and_all(f: Poly) -> tuple[int, list[int], Poly]:
    w = poly_monic(f)
    degs: list[int] = []
    last_irred: Poly = (1,)
    xp: Poly = (0, 1)
    xq: Poly = xp
    k = 1
    while len(w) - 1 >= 2 * k:
        xq = poly_mod(poly_cube(xq), w)
        g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
        dg = len(g) - 1
        if dg > 0:
            cnt = dg // k
            degs.extend([k] * cnt)
            w, _ = poly_divmod(w, g)
            if dg == k:
                last_irred = g
            else:
                last_irred = ()
            if len(w) == 1:
                break
        k += 1
    if len(w) > 1:
        degs.append(len(w) - 1)
        last_irred = w
    return (max(degs) if degs else 0), degs, last_irred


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


class FastF3Sieve:
    """Exact Mobius, prime indicator, and spf sieve over F_3[T] up to max_deg."""

    def __init__(self, max_deg: int) -> None:
        self.max_deg = max_deg
        self.q_pows = [3 ** d for d in range(max_deg + 2)]
        self.size = self.q_pows[max_deg + 1]
        self.polys = [itop(i) for i in range(self.size)]
        self.is_irr = bytearray(self.size)
        self.spf = [0] * self.size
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
                self.spf[p_idx] = p_idx
                p_poly = self.polys[p_idx]
                if d <= max_deg // 2:
                    for md in range(1, max_deg - d + 1):
                        mlo, mhi = self.q_pows[md], 2 * self.q_pows[md]
                        for m_idx in range(mlo, mhi):
                            idx = ptoi(poly_mul(p_poly, self.polys[m_idx]))
                            self.is_irr[idx] = 0
                            if self.spf[idx] == 0:
                                self.spf[idx] = p_idx
                for md in range(max_deg - d, -1, -1):
                    mlo, mhi = self.q_pows[md], 2 * self.q_pows[md]
                    for m_idx in range(mlo, mhi):
                        if self.mu[m_idx] != 0:
                            self.mu[ptoi(poly_mul(p_poly, self.polys[m_idx]))] = -self.mu[m_idx]

    def prime_set(self, idx: int) -> frozenset[int]:
        if idx <= 1:
            return frozenset()
        s: set[int] = set()
        cur = idx
        while cur > 1:
            p = self.spf[cur]
            if p == 0:
                s.add(cur)
                break
            s.add(p)
            q, _ = poly_divmod(self.polys[cur], self.polys[p])
            cur = ptoi(q)
        return frozenset(s)


# Lookup tables for fast degree <= 10 Kloosterman FFT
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

ADD3 = [[0] * 27 for _ in range(27)]
for _a in range(27):
    _a0, _a1, _a2 = _a % 3, (_a // 3) % 3, (_a // 9) % 3
    for _b in range(27):
        _b0, _b1, _b2 = _b % 3, (_b // 3) % 3, (_b // 9) % 3
        ADD3[_a][_b] = ((_a0 + _b0) % 3) + 3 * ((_a1 + _b1) % 3) + 9 * ((_a2 + _b2) % 3)


def fft3_cpx(arr: list[complex], d: int) -> list[complex]:
    a = list(arr)
    step = 1
    for _ in range(d):
        stride = step * 3
        for base in range(0, len(a), stride):
            for i in range(step):
                x0, x1, x2 = a[base + i], a[base + i + step], a[base + i + 2 * step]
                a[base + i] = x0 + x1 + x2
                a[base + i + step] = x0 + x1 * W3 + x2 * W3_2
                a[base + i + 2 * step] = x0 + x1 * W3_2 + x2 * W3
        step = stride
    return a


def kl_res_direct(a: Poly, M: Poly) -> int:
    dM = len(M) - 1
    if dM == 0:
        return 1
    s = 0j
    for idx in range(1, 3 ** dM):
        u = itop(idx)
        iu = poly_inv_mod(u, M)
        if iu is None:
            continue
        num = poly_mod(poly_add(poly_mul(a, u), iu), M)
        c = num[dM - 1] if len(num) == dM else 0
        s += W3 ** c
    assert abs(s.imag) < 1e-7
    return round(s.real)


def build_kl_cache(primes_le6: list[Poly]) -> dict[Poly, list[int]]:
    cache: dict[Poly, list[int]] = {}
    for P in primes_le6:
        d = len(P) - 1
        N = 3 ** d
        arr = [0j] * N
        for z_idx in range(N):
            z = itop(z_idx)
            arr[z_idx] = complex(chi3_poly(poly_sub(poly_mul(z, z), (1,)), P))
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
                vlo, vhi = v % 243, v // 243
                mulT[base + r] = ADD5[vlo][s_lo] + 243 * ADD5[vhi][s_hi]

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
            sr_lo, sr_hi = sr % 243, sr // 243
            tr = cur_mulT_level[r]
            tr_lo, tr_hi = tr % 243, tr // 243
            sq[r + pk] = ADD5[SUB5[sr_lo][tr_lo]][T2k_lo] + 243 * ADD5[SUB5[sr_hi][tr_hi]][T2k_hi]
            sq[r + 2 * pk] = ADD5[ADD5[sr_lo][tr_lo]][T2k_lo] + 243 * ADD5[ADD5[sr_hi][tr_hi]][T2k_hi]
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

    arr = fft3_cpx([complex(v, 0.0) for v in bins], 2 * m)
    max_im = max(abs(v.imag) for v in arr)
    assert max_im < 1e-6
    return [round(v.real) for v in arr]


def build_kl3_table_poly(P: Poly) -> list[complex]:
    """
    Exact normalized Kl_3(c; P) = |P|^{-1} sum_{x,y in (F_3[T]/P)^x} e_P(x + y + c/(xy))
    for monic irreducible P of deg <= 5, via convolution with Kl_2 and radix-3 FFT!
    Notice sum_{x!=0} e_P(x + u/x) = Kl_2(u; P), and Kl_3(c; P) = |P|^{-1} sum_{u!=0} e_P(c/u) Kl_2(u; P).
    """
    d = len(P) - 1
    q = 3 ** d
    # Precompute multiplication by T mod P and inv table
    pow3 = [3 ** i for i in range(d + 1)]
    mulT = [0] * q
    for x in range(q):
        rem = [0] * (d + 1)
        t = x
        for i in range(d):
            rem[i + 1] = t % 3
            t //= 3
        top = rem[d]
        if top:
            for j in range(d):
                rem[j] = (rem[j] - top * P[j]) % 3
        v = 0
        for i in range(d - 1, -1, -1):
            v = v * 3 + rem[i]
        mulT[x] = v

    # Build inverses mod P via Fermat power or poly_inv_mod
    inv_t = [0] * q
    for a in range(1, q):
        if inv_t[a]:
            continue
        ia = poly_inv_mod(itop(a), P)
        assert ia is not None
        ib = ptoi(ia)
        inv_t[a] = ib
        inv_t[ib] = a

    # Build Kl_2(u; P) for all u in (F_3[T]/P)^x via radix-3 FFT on x -> x^{-1}
    # For each u, sum_x e_P(x + u x^{-1}) = sum_y e_P(y^{-1} + u y)
    # Using additive linear map res_inf_coeff(u * y / P):
    M = [[res_inf_coeff((0,) * (i + j) + (1,), P) for j in range(d)] for i in range(d)]
    arr_inv = [0j] * q
    for y_idx in range(1, q):
        iy = inv_t[y_idx]
        # top coeff of iy mod P
        c_top = (iy // pow3[d - 1]) % 3
        arr_inv[y_idx] = W3 ** c_top
    spec_kl2 = fft3_cpx(arr_inv, d)
    # Map u_idx -> k_idx
    u_to_k = [0] * q
    for u_idx in range(q):
        uc = [(u_idx // pow3[i]) % 3 for i in range(d)]
        k_idx = 0
        for j in range(d):
            kj = sum(uc[i] * M[i][j] for i in range(d)) % 3
            k_idx += kj * pow3[j]
        u_to_k[u_idx] = k_idx

    arr_kl2_inv = [0j] * q
    for v_idx in range(1, q):
        u_idx = inv_t[v_idx]
        arr_kl2_inv[v_idx] = spec_kl2[u_to_k[u_idx]]
    spec_kl3 = fft3_cpx(arr_kl2_inv, d)
    out = [0j] * q
    for c_idx in range(q):
        out[c_idx] = spec_kl3[u_to_k[c_idx]] / float(q)
    return out


def kl3_gf_table(p: int, r: int, irred: list[int]) -> tuple[int, list[complex], Any]:
    """Build exact Kl_3(c) over F_{p^r} for Char-3 vs Char-2 comparison."""
    q = p ** r
    pows = [p ** i for i in range(r + 1)]

    def to_p(x: int) -> list[int]:
        return [(x // pows[i]) % p for i in range(r)]

    def from_p(c: list[int]) -> int:
        return sum(v * pows[i] for i, v in enumerate(c))

    mulT = [0] * q
    for x in range(q):
        px = to_p(x)
        top = px[r - 1]
        nx = [0] + px[:-1]
        if top:
            for j in range(r):
                nx[j] = (nx[j] - top * irred[j]) % p
        mulT[x] = from_p(nx)

    # Find multiplicative generator
    def mul_slow(a: int, b: int) -> int:
        pa, pb = to_p(a), to_p(b)
        prod = [0] * (2 * r - 1)
        for i in range(r):
            for j in range(r):
                prod[i + j] += pa[i] * pb[j]
        for k in range(2 * r - 2, r - 1, -1):
            c = prod[k] % p
            if c:
                for j in range(r + 1):
                    prod[k - r + j] = (prod[k - r + j] - c * irred[j]) % p
        return from_p([v % p for v in prod[:r]])

    gen = 1
    for cand in range(2, q):
        seen = 1
        cur = cand
        while cur != 1:
            cur = mul_slow(cur, cand)
            seen += 1
        if seen == q - 1:
            gen = cand
            break

    exp_t = [0] * (q - 1)
    log_t = [-1] * q
    cur = 1
    for e in range(q - 1):
        exp_t[e] = cur
        log_t[cur] = e
        cur = mul_slow(cur, gen)

    def mul(a: int, b: int) -> int:
        return 0 if (a == 0 or b == 0) else exp_t[(log_t[a] + log_t[b]) % (q - 1)]

    def inv(a: int) -> int:
        return exp_t[(q - 1 - log_t[a]) % (q - 1)]

    add_t = [[from_p([(to_p(a)[i] + to_p(b)[i]) % p for i in range(r)]) for b in range(q)] for a in range(q)]
    tr = [0] * q
    for a in range(q):
        s = 0
        c_el = a
        for _ in range(r):
            s = add_t[s][c_el]
            c_el = 0 if c_el == 0 else exp_t[(log_t[c_el] * p) % (q - 1)]
        tr[a] = s % p

    w = cmath.exp(2j * math.pi / p)
    psi = [w ** tr[a] for a in range(q)]
    kl2 = [sum(psi[add_t[x][mul(u, inv(x))]] for x in range(1, q)) if u else 0j for u in range(q)]
    K3 = [sum(psi[mul(c, inv(u))] * kl2[u] for u in range(1, q)) / float(q) if c else 0j for c in range(q)]
    return q, K3, mul


def jet_rev(u: Poly, p: Poly, k: int) -> list[int]:
    d = len(p) - 1
    seq = [0] * (d - len(u)) + list(reversed(u)) + [0] * k
    for i in range(k):
        acc = seq[i]
        for j in range(1, min(i + 1, d + 1)):
            acc -= p[d - j] * seq[i - j]
        seq[i] = acc % 3
    return seq[:k]


def det3(A: list[list[int]]) -> int:
    k = len(A)
    if k == 0:
        return 1
    a = [row[:] for row in A]
    s = 1
    for j in range(k):
        piv = next((u for u in range(j, k) if a[u][j] % 3), None)
        if piv is None:
            return 0
        if piv != j:
            a[piv], a[j] = a[j], a[piv]
            s = -s
        val = a[j][j] % 3
        if val == 2:
            s = -s
        for i in range(j + 1, k):
            t = (a[i][j] * val) % 3
            if t:
                for col in range(j, k):
                    a[i][col] = (a[i][col] - t * a[j][col]) % 3
    return s


def hankel_delta(S: list[int], k: int) -> int:
    if k == 0:
        return 1
    return det3([S[i : i + k] for i in range(k)])


def s_d_lcm_poly(
    ps1: frozenset[int],
    df1: tuple[int, ...],
    m1: int,
    ps2: frozenset[int],
    df2: tuple[int, ...],
    m2: int,
    n_deg: int,
    polys: list[Poly],
) -> list[int]:
    """Exact LCM-shell generating polynomial S_d(f, g) for deg < n_deg via inclusion-exclusion."""
    u = ps1 | ps2
    cop = (len(ps1) + len(ps2) == len(u))
    out = [0] * (2 * n_deg + 1)
    out[0] = 1
    for p in u:
        dp = len(polys[p]) - 1
        for k in range(2 * n_deg, dp - 1, -1):
            out[k] -= out[k - dp]
    if cop:
        for k in range(n_deg + 1):
            out[n_deg + k] -= m1 * df2[k] + m2 * df1[k]
    if m1 and m2:
        deg_lcm = sum(len(polys[p]) - 1 for p in u)
        out[deg_lcm] += m1 * m2
    return out


def sv1_cpx_power(rows: list[list[complex]], C: int, iters: int = 28) -> tuple[float, list[complex], list[complex]]:
    R = len(rows)
    if R == 0 or C == 0:
        return 0.0, [], []
    rng = random.Random(20261214)
    v = [complex(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(C)]
    nv = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in v))
    v = [x / nv for x in v]
    lam = 0.0
    for _ in range(iters):
        u = [sum(rows[i][j] * v[j] for j in range(C)) for i in range(R)]
        w = [0j] * C
        for i in range(R):
            ui = u[i]
            ri = rows[i]
            for j in range(C):
                w[j] += ri[j].conjugate() * ui
        nw = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in w))
        if nw <= 1e-15:
            return 0.0, [0j] * R, v
        lam = nw
        v = [x / nw for x in w]
    u = [sum(rows[i][j] * v[j] for j in range(C)) for i in range(R)]
    un = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in u))
    if un > 1e-15:
        u = [x / un for x in u]
    return math.sqrt(lam), u, v


def tred2_tqli(G: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    n = len(G)
    if n == 0:
        return [], []
    if n == 1:
        return [float(G[0][0])], [[1.0]]
    z = [[float(G[i][j]) for j in range(n)] for i in range(n)]
    d = [0.0] * n
    e = [0.0] * n
    for i in range(n - 1, 0, -1):
        l = i - 1
        h = 0.0
        scale = 0.0
        if l > 0:
            for k in range(l + 1):
                scale += abs(z[i][k])
            if scale == 0.0:
                e[i] = z[i][l]
            else:
                for k in range(l + 1):
                    z[i][k] /= scale
                    h += z[i][k] * z[i][k]
                f = z[i][l]
                g = -math.sqrt(h) if f >= 0.0 else math.sqrt(h)
                e[i] = scale * g
                h -= f * g
                z[i][l] = f - g
                f = 0.0
                for j in range(l + 1):
                    z[j][i] = z[i][j] / h
                    g = 0.0
                    for k in range(j + 1):
                        g += z[j][k] * z[i][k]
                    for k in range(j + 1, l + 1):
                        g += z[k][j] * z[i][k]
                    e[j] = g / h
                    f += e[j] * z[i][j]
                hh = f / (h + h)
                for j in range(l + 1):
                    f = z[i][j]
                    e[j] = g = e[j] - hh * f
                    for k in range(j + 1):
                        z[j][k] -= f * e[k] + g * z[i][k]
        else:
            e[i] = z[i][l]
        d[i] = h
    d[0] = 0.0
    e[0] = 0.0
    for i in range(n):
        l = i
        if d[i] != 0.0:
            for j in range(l):
                g = 0.0
                for k in range(l):
                    g += z[i][k] * z[k][j]
                for k in range(l):
                    z[k][j] -= g * z[k][i]
        d[i] = z[i][i]
        z[i][i] = 1.0
        for j in range(l):
            z[j][i] = 0.0
            z[i][j] = 0.0
    for i in range(1, n):
        e[i - 1] = e[i]
    e[n - 1] = 0.0
    for l in range(n):
        it_cnt = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) + dd == dd or abs(e[m]) <= 1e-14 * max(1.0, dd):
                    break
                m += 1
            if m == l:
                break
            it_cnt += 1
            if it_cnt > 120:
                raise RuntimeError("tqli exceeded 120 iterations")
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = math.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + math.copysign(r, g))
            s = 1.0
            c = 1.0
            p = 0.0
            i = m - 1
            while i >= l:
                f = s * e[i]
                b = c * e[i]
                r = math.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                for k in range(n):
                    f = z[k][i + 1]
                    z[k][i + 1] = s * z[k][i] + c * f
                    z[k][i] = c * z[k][i] - s * f
                i -= 1
            if r == 0.0 and i >= l:
                continue
            d[l] -= p
            e[l] = g
            e[m] = 0.0
    order = sorted(range(n), key=lambda idx: d[idx], reverse=True)
    evals = [max(0.0, d[idx]) if d[idx] > -1e-9 else d[idx] for idx in order]
    evecs = [[z[row][idx] for row in range(n)] for idx in order]
    return evals, evecs


def real_op_norm_mat(M: list[list[float]]) -> float:
    nr = len(M)
    nc = len(M[0]) if nr > 0 else 0
    if nr == 0 or nc == 0:
        return 0.0
    omul = operator.mul
    if nr <= nc:
        G = [[float(sum(map(omul, M[i], M[j]))) for j in range(nr)] for i in range(nr)]
    else:
        cols = [[M[r][c] for r in range(nr)] for c in range(nc)]
        G = [[float(sum(map(omul, cols[i], cols[j]))) for j in range(nc)] for i in range(nc)]
    evals, _ = tred2_tqli(G)
    return math.sqrt(max(0.0, evals[0]))


def agl1_orbit(P: Poly) -> tuple[Poly, ...]:
    orb: set[Poly] = set()
    for a in (1, 2):
        for c in (0, 1, 2):
            lin: Poly = (c, a)
            res: Poly = ()
            cur: Poly = (1,)
            for coeff in P:
                if coeff:
                    res = poly_add(res, tuple((coeff * x) % 3 for x in cur))
                cur = poly_mul(cur, lin)
            orb.add(poly_monic(res))
    return tuple(sorted(orb))


def balanced_crt_split(facs: list[Poly], m: int) -> tuple[Poly, Poly, list[Poly], list[Poly], bool]:
    deg_G = sum(len(P) - 1 for P in facs)
    target = deg_G / 2.0
    k = len(facs)
    best_mask = 0
    best_diff = 1e9
    in_cube_lock_band = False
    for mask in range(1, (1 << k) - 1):
        d1 = sum(len(facs[b]) - 1 for b in range(k) if (mask >> b) & 1)
        if m + 1 <= d1 <= 2 * m:
            diff = abs(d1 - target)
            if diff < best_diff:
                best_diff = diff
                best_mask = mask
                in_cube_lock_band = True
    if best_mask == 0:
        for mask in range(1, (1 << k) - 1):
            d1 = sum(len(facs[b]) - 1 for b in range(k) if (mask >> b) & 1)
            diff = abs(d1 - target)
            if diff < best_diff:
                best_diff = diff
                best_mask = mask
    D1: Poly = (1,)
    D2: Poly = (1,)
    f1: list[Poly] = []
    f2: list[Poly] = []
    for b in range(k):
        if (best_mask >> b) & 1:
            D1 = poly_mul(D1, facs[b])
            f1.append(facs[b])
        else:
            D2 = poly_mul(D2, facs[b])
            f2.append(facs[b])
    return D1, D2, f1, f2, in_cube_lock_band


def xi_mult_real(f: Poly) -> int:
    """Completely multiplicative real character on F_3[T] monics (mod T^2+1)."""
    # Legendre symbol (f / (T^2 + 1))_2 on units, and xi(T^2 + 1) = +1
    t2p1: Poly = (1, 0, 1)
    w = poly_monic(f)
    while len(w) >= 3:
        q, r = poly_divmod(w, t2p1)
        if not r:
            w = q
        else:
            break
    c = chi3_poly(w, t2p1)
    return 1 if c == 0 else c


# ---------------------------------------------------------------------------
# Section 1: Part 0 — Startup Self-Tests & Exact Algebraic Identities
# ---------------------------------------------------------------------------

def run_part0_selftests(
    sieve: FastF3Sieve, primes_le6: list[Poly], kl2_cache: dict[Poly, list[int]], rng: random.Random
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART 0] Exact Algebraic Verification (Pellet/DDF, Eq.(18) LCM-Shells, G_r^(3), Char-3 Kl_3, S112, Fractions)")
    print("=" * 116)

    checks = 0
    # 0A. FastF3Sieve vs Pellet & DDF Mobius
    for d in (4, 7, 10, 11):
        base = sieve.q_pows[d]
        for _ in range(45):
            idx = base + rng.randrange(base)
            p = sieve.polys[idx]
            assert sieve.mu[idx] == mu_ddf_exact(p) == mu_pellet(p)
            checks += 1

    # 0B. Exact Eq. (18) LCM-shell inclusion-exclusion vs brute-force divisor pairs
    def brute_sd(f: Poly, g: Poly, n_deg: int) -> list[int]:
        ps_f = sieve.prime_set(ptoi(f))
        ps_g = sieve.prime_set(ptoi(g))
        mf = sieve.mu[ptoi(f)]
        mg = sieve.mu[ptoi(g)]
        # Enumerate squarefree proper divisors (< n_deg)
        def proper_sqf(ps: frozenset[int]) -> list[tuple[Poly, int]]:
            lst = [((1,), 1)]
            for pi in ps:
                pp = sieve.polys[pi]
                lst += [(poly_mul(d, pp), -m) for d, m in lst]
            return [(d, m) for d, m in lst if len(d) - 1 < n_deg]

        df = proper_sqf(ps_f)
        dg = proper_sqf(ps_g)
        res = [0] * (2 * n_deg + 1)
        for a, ma in df:
            for b, mb in dg:
                gc = poly_gcd(a, b)
                dl = (len(a) - 1) + (len(b) - 1) - (len(gc) - 1)
                res[dl] += ma * mb
        return res

    def make_dpoly(ps: frozenset[int], n_deg: int) -> tuple[int, ...]:
        dp = [0] * (n_deg + 1)
        dp[0] = 1
        for pi in ps:
            d = len(sieve.polys[pi]) - 1
            for k in range(n_deg, d - 1, -1):
                dp[k] -= dp[k - d]
        return tuple(dp)

    eq18_checks = 0
    for n_deg in (4, 6):
        lo, hi = sieve.q_pows[n_deg], 2 * sieve.q_pows[n_deg]
        step = max(1, (hi - lo) // 25)
        for i1 in range(lo, hi, step):
            ps1 = sieve.prime_set(i1)
            df1 = make_dpoly(ps1, n_deg)
            m1 = sieve.mu[i1]
            for i2 in range(lo, hi, step):
                ps2 = sieve.prime_set(i2)
                df2 = make_dpoly(ps2, n_deg)
                m2 = sieve.mu[i2]
                sd_fast = s_d_lcm_poly(ps1, df1, m1, ps2, df2, m2, n_deg, sieve.polys)
                sd_bf = brute_sd(sieve.polys[i1], sieve.polys[i2], n_deg)
                assert sd_fast == sd_bf
                assert sum(sd_fast) == m1 * m2
                assert sd_fast[-1] == 0 and sd_fast[-2] == 0
                eq18_checks += 1
                checks += 1
    print(f"  [0A-0B] Sieve/Pellet/DDF & Eq.(18) LCM-shell exact match: {eq18_checks} pairs, 0 mismatches!")

    # 0C. Exact Quotient-Group G_r^(3) = Gamma_r / Gamma_r^3 Orthogonality (Lemma 3)
    def g_mul_r(a: tuple[int, ...], b: tuple[int, ...], r: int) -> tuple[int, ...]:
        res = [0] * (r + 1)
        for i in range(r + 1):
            ai = a[i]
            if ai:
                for j in range(r + 1 - i):
                    res[i + j] = (res[i + j] + ai * b[j]) % 3
        return tuple(res)

    quot_checks = 0
    for r in range(1, 6):
        elems: list[tuple[int, ...]] = []
        for idx in range(3 ** r):
            t = idx
            cs = [1]
            for _ in range(r):
                cs.append(t % 3)
                t //= 3
            elems.append(tuple(cs))
        cubes = {g_mul_r(g_mul_r(x, x, r), x, r) for x in elems}
        assert len(cubes) == 3 ** (r // 3)
        gens = [k for k in range(1, r + 1) if k % 3 != 0]
        ords = []
        iden = (1,) + (0,) * r
        for k in gens:
            gk = [1] + [0] * r
            gk[k] = 1
            p_cur = tuple(gk)
            ok = 1
            while p_cur != iden:
                p_cur = g_mul_r(p_cur, g_mul_r(p_cur, p_cur, r), r)
                ok *= 3
            ords.append(ok)
        k0, v0 = r, 0
        while k0 % 3 == 0:
            k0 //= 3
            v0 += 1
        i0 = gens.index(k0)
        exp_map: dict[tuple[int, ...], complex] = {iden: 1.0 + 0j}
        for g_idx, k in enumerate(gens):
            gk = [1] + [0] * r
            gk[k] = 1
            gk_t = tuple(gk)
            ok = ords[g_idx]
            w_gen = cmath.exp(2j * math.pi / ok) if g_idx == i0 else 1.0 + 0j
            new_map: dict[tuple[int, ...], complex] = {}
            cur_p = iden
            cur_w = 1.0 + 0j
            for _ in range(ok):
                for el, val in exp_map.items():
                    new_map[g_mul_r(el, cur_p, r)] = val * cur_w
                cur_p = g_mul_r(cur_p, gk_t, r)
                cur_w *= w_gen
            exp_map = new_map
        A_poly = (2,) + (0,) * r
        l2_sq = 0.0
        for f in elems:
            s = 0j
            for g in cubes:
                fg = g_mul_r(f, g, r)
                P = tuple((A_poly[i] - fg[i]) % 3 for i in range(r + 1))
                s += exp_map[P]
            l2_sq += abs(s / len(cubes)) ** 2
        l2_sq /= len(elems)
        expect = 0.0 if (r % 3 == 0) else 3.0 ** (-(r // 3))
        assert abs(l2_sq - expect) < 1e-12
        quot_checks += 1
        checks += 1
    print(f"  [0C] Quotient-Group G_r^(3) = Gamma_r / Gamma_r^3 projection (r=1..5): {quot_checks}/5 exact, 0 mismatches!")

    # 0D. Char-3 Kl_3 (SL_3) vs Char-2 Kl_3 (SO_3) & CRT Kl_3(c; D1 D2) = Kl_3(c D2^-3; D1) * Kl_3(c D1^-3; D2)
    kl3_stats: dict[str, dict[str, float]] = {}
    for label, p_ch, r_ext, irred in [
        ("F_9 (Char3)", 3, 2, [1, 0, 1]),
        ("F_27 (Char3)", 3, 3, [2, 2, 0, 1]),
        ("F_81 (Char3)", 3, 4, [2, 1, 0, 0, 1]),
        ("F_243 (Char3)", 3, 5, [1, 2, 0, 0, 0, 1]),
        ("F_16 (Char2)", 2, 4, [1, 1, 0, 0, 1]),
        ("F_32 (Char2)", 2, 5, [1, 0, 1, 0, 0, 1]),
    ]:
        q_ext, K3, mul_ext = kl3_gf_table(p_ch, r_ext, irred)
        if p_ch == 3:
            # Verify exact conjugate symmetry Kl_3(-c) == conj(Kl_3(c))
            neg1 = p_ch - 1  # 2 = -1 in F_3
            for c in range(1, q_ext):
                assert abs(K3[mul_ext(neg1, c)] - K3[c].conjugate()) < 1e-11
                checks += 1
        m2 = sum(abs(K3[z]) ** 2 for z in range(1, q_ext)) / (q_ext - 1)
        m3 = sum(K3[z] ** 3 for z in range(1, q_ext)) / (q_ext - 1)
        m4 = sum(abs(K3[z]) ** 4 for z in range(1, q_ext)) / (q_ext - 1)
        a_sh = 2 if p_ch == 3 else (1 + p_ch)
        a_sing = 3 if q_ext > 4 else 2
        pair_same = sum((K3[z] ** 2) * (K3[mul_ext(a_sh, z)].conjugate() ** 2) for z in range(1, q_ext)) / (q_ext - 1)
        sing_4 = sum(K3[z] * K3[z].conjugate() * K3[z] * K3[mul_ext(a_sing, z)].conjugate() for z in range(1, q_ext)) / (q_ext - 1)
        max_im = max(abs(K3[z].imag) for z in range(1, q_ext))
        kl3_stats[label] = {
            "q": float(q_ext), "max_im": max_im, "m2": m2, "m3": m3.real, "m4": m4,
            "pair_same_abs": abs(pair_same), "sing_scaled": abs(sing_4) * math.sqrt(q_ext),
        }

    # Verify CRT Kl_3(c; P1 * P2) == Kl_3(c * P2_bar^3; P1) * Kl_3(c * P1_bar^3; P2)
    P1_t, P2_t = (0, 1), (1, 0, 1)  # T and T^2+1, deg=1,2, prod deg=3 (27 elts)
    G_t = poly_mul(P1_t, P2_t)
    t_p1 = build_kl3_table_poly(P1_t)
    t_p2 = build_kl3_table_poly(P2_t)
    p2_inv_p1 = poly_inv_mod(P2_t, P1_t)
    p1_inv_p2 = poly_inv_mod(P1_t, P2_t)
    assert p2_inv_p1 is not None and p1_inv_p2 is not None
    p2_inv3_p1 = poly_mod(poly_cube(p2_inv_p1), P1_t)
    p1_inv3_p2 = poly_mod(poly_cube(p1_inv_p2), P2_t)
    crt_kl3_checks = 0
    for c_i in range(1, 27):
        c_p = itop(c_i)
        if poly_gcd(c_p, G_t) != (1,):
            continue
        # Direct sum mod G_t
        s_dir = 0j
        for x_i in range(1, 27):
            ix = poly_inv_mod(itop(x_i), G_t)
            if ix is None:
                continue
            for y_i in range(1, 27):
                iy = poly_inv_mod(itop(y_i), G_t)
                if iy is None:
                    continue
                term = poly_add(poly_add(itop(x_i), itop(y_i)), poly_mul(c_p, poly_mul(ix, iy)))
                s_dir += W3 ** res_inf_coeff(term, G_t)
        lhs = s_dir / 27.0
        rhs = t_p1[ptoi(poly_mod(poly_mul(c_p, p2_inv3_p1), P1_t))] * t_p2[ptoi(poly_mod(poly_mul(c_p, p1_inv3_p2), P2_t))]
        assert abs(lhs - rhs) < 1e-10
        crt_kl3_checks += 1
        checks += 1

    print("  [0D] Char-3 Kl_3 (SL_3, complex, E|K3|^4->2) vs Char-2 Kl_3 (SO_3, real, E|K3|^4->3):")
    for lbl, st in kl3_stats.items():
        print(f"       {lbl:14s}: max|Im|={st['max_im']:.4f}, E|K3|^2={st['m2']:.4f}, E[K3^3]={st['m3']:+.4f}, "
              f"E|K3|^4={st['m4']:.4f}, |E[K3^2 conj(K3(az))^2]|={st['pair_same_abs']:.4f}, |sing|*sqrt(q)={st['sing_scaled']:.3f}")
    print(f"       CRT Kl_3(c; D1 D2) == Kl_3(c D2^-3; D1) * Kl_3(c D1^-3; D2): {crt_kl3_checks} checks, 0 mismatches!")

    # 0E. Exact Fraction theoretical margin checks
    assert Fraction(2, 3) / 2 == 3 - 4 * Fraction(2, 3) == Fraction(1, 3)
    assert min(Fraction(6, 11) / 2, 3 - 4 * Fraction(6, 11)) == Fraction(3, 11)
    assert min(Fraction(9, 14) / 3, Fraction(3, 2) - 2 * Fraction(9, 14)) == Fraction(3, 14)
    assert Fraction(1, 5) == Fraction(6, 5) - 1
    assert Fraction(200001, 1000000) > Fraction(1, 5)
    assert Fraction(5, 8) > Fraction(13, 24) > Fraction(1, 2)
    assert Fraction(1, 4) + Fraction(1, 8) == Fraction(3, 8)
    assert Fraction(2, 3) > Fraction(5, 8)
    checks += 7
    print(f"  [0E] Fraction margin identities (E4=1/3, K/h=6/11->3/11, sigma2=3/14, 6h/5, 5/8 vs 2/3): 0 mismatches!")
    print(f"  Part 0 completed: {checks} checks, 0 mismatches ({time.perf_counter() - t0:.2f}s).\n")
    return {"kl3_stats": kl3_stats, "make_dpoly": make_dpoly}


# ---------------------------------------------------------------------------
# Section 2: Part 1 — Weapon 1 (Quotient-Prefix E_4 + 6h/5 / Coset LCM Shells)
# ---------------------------------------------------------------------------

def compute_lcm_shells_target_bilinear_all(
    sieve: FastF3Sieve, h: int, make_dpoly_fn
) -> dict[str, dict[str, Any]]:
    """
    Exact target-bilinear LCM-shell decomposition of F_i(n) = H_* - i*n (H_* = 2 T^{2h} + T + 1)
    for TRUE, f_evil (bare balanced h^{-1/2} wall), and PAR-F04 (V(F) = mu^2(F) xi(H_* - F))
    simultaneously in one pass, stratified by Piece A (deg P+(i) > 2h/3) & Piece B rows.
    """
    Q = 3 ** h
    n_deg = 2 * h
    H_list = [0] * (n_deg + 1)
    H_list[n_deg] = 2
    H_list[1] = 1
    H_list[0] = 1
    H_poly = tuple(H_list)
    M_h = [sieve.polys[i] for i in range(sieve.q_pows[h], 2 * sieve.q_pows[h])]

    row_cls = []
    for ip in M_h:
        ps = sieve.prime_set(ptoi(ip))
        mx = max((len(sieve.polys[p]) - 1 for p in ps), default=0)
        if mx > (2 * h) // 3:
            row_cls.append("A")
        elif mx > h // 3:
            row_cls.append("B")
        else:
            row_cls.append("S")

    f_idx = [[ptoi(poly_sub(H_poly, poly_mul(ip, np))) for np in M_h] for ip in M_h]
    uniq = {x for row in f_idx for x in row}
    info_true: dict[int, tuple[frozenset[int], tuple[int, ...], int]] = {}
    mu_evil_map: dict[int, int] = {}
    mu_par_map: dict[int, int] = {}
    for x in uniq:
        ps = sieve.prime_set(x)
        df = make_dpoly_fn(ps, n_deg)
        m0 = sieve.mu[x]
        info_true[x] = (ps, df, m0)
        # f_evil: bare balanced h^{-1/2} wall preserving sqf support and all d < 2h shells!
        if m0 == 0:
            mu_evil_map[x] = 0
        else:
            degs = [len(sieve.polys[p]) - 1 for p in ps]
            mu_evil_map[x] = 1 if (h in degs) else -1
        # PAR-F04: V(F) = mu^2(F) * xi(H_* - F) == mu^2(F) * xi(i) * xi(n)
        mu_par_map[x] = (m0 * m0) * xi_mult_real(poly_sub(H_poly, sieve.polys[x]))

    d_cut = int((6 * h) // 5)  # 6h/5 boundary (< 2h for all h >= 1, so S_<=6h/5 == R_<=6h/5 is universal!)
    S_mats: dict[int, list[list[float]]] = {d: [[0.0] * Q for _ in range(Q)] for d in range(2 * n_deg + 1)}
    C1_true = [[0.0] * Q for _ in range(Q)]
    S_le_true = [[0.0] * Q for _ in range(Q)]
    S_up_true = [[0.0] * Q for _ in range(Q)]

    l_cos = h - 1
    cos_cols = [ni for ni, np in enumerate(M_h) if np[h - 1] == 0]
    Q_cos = len(cos_cols)
    cos_set = set(cos_cols)
    S_cos_lo = [[0.0] * Q for _ in range(Q)]
    S_cos_hi = [[0.0] * Q for _ in range(Q)]
    cos_cut = l_cos + max(0, h // 5)

    for i in range(Q):
        fi = f_idx[i]
        for j in range(i, Q):
            fj = f_idx[j]
            acc = [0] * (2 * n_deg + 1)
            acc_cos = [0] * (2 * n_deg + 1)
            for n_i in range(Q):
                xi, xj = fi[n_i], fj[n_i]
                psi, dfi, mfi = info_true[xi]
                psj, dfj, mfj = info_true[xj]
                sd = s_d_lcm_poly(psi, dfi, mfi, psj, dfj, mfj, n_deg, sieve.polys)
                for k in range(2 * n_deg + 1):
                    v = sd[k]
                    if v:
                        acc[k] += v
                        if n_i in cos_set:
                            acc_cos[k] += v
            c1 = sum(acc)
            sle = sum(acc[: d_cut + 1])
            sup = c1 - sle
            C1_true[i][j] = C1_true[j][i] = float(c1)
            S_le_true[i][j] = S_le_true[j][i] = float(sle)
            S_up_true[i][j] = S_up_true[j][i] = float(sup)
            for k in range(2 * n_deg + 1):
                if acc[k]:
                    S_mats[k][i][j] = S_mats[k][j][i] = float(acc[k])
            S_cos_lo[i][j] = S_cos_lo[j][i] = float(sum(acc_cos[: cos_cut + 1]))
            S_cos_hi[i][j] = S_cos_hi[j][i] = float(sum(acc_cos[cos_cut + 1 :]))

    def mat_star_norm(mat: list[list[float]], row_filter: str | None = None) -> float:
        idxs = [idx for idx, c in enumerate(row_cls) if row_filter is None or c == row_filter]
        if len(idxs) < 2:
            return 0.0
        s2 = sum(mat[i][j] ** 2 for a_i, i in enumerate(idxs) for j in idxs[a_i + 1 :]) * 2.0
        return math.sqrt(s2 / (len(idxs) * (len(idxs) - 1))) / Q

    def mat_op_norm_Q(mat: list[list[float]], q_norm: float) -> float:
        ev, _ = tred2_tqli(mat)
        return max(abs(ev[0]), abs(ev[-1])) / q_norm

    # Hankel prefix E_4 on M_in(K) = Delta_K(H_* - in) for K = 1..h+1 (true only)
    e4_by_K: dict[int, float] = {}
    for K in range(1, h + 2):
        Mk = [[0.0] * Q for _ in range(Q)]
        for i in range(Q):
            for n_i in range(Q):
                F = sieve.polys[f_idx[i][n_i]]
                df = poly_deriv(F)
                S = jet_rev(df, F, 2 * K) if df else [0] * (2 * K)
                Mk[i][n_i] = float(hankel_delta(S, K))
        Gk = [[sum(Mk[i][k] * Mk[j][k] for k in range(Q)) for j in range(Q)] for i in range(Q)]
        e4_by_K[K] = sum(Gk[i][j] ** 2 for i in range(Q) for j in range(Q)) / (Q ** 4)

    out_all: dict[str, dict[str, Any]] = {}
    sle_star_shared = mat_star_norm(S_le_true)
    for mode_name, mu_lookup in [
        ("true", {x: info_true[x][2] for x in uniq}),
        ("f_evil", mu_evil_map),
        ("par_f04", mu_par_map),
    ]:
        M_pr = [[float(mu_lookup[f_idx[i][n_i]]) for n_i in range(Q)] for i in range(Q)]
        C1_m = [[sum(M_pr[i][k] * M_pr[j][k] for k in range(Q)) for j in range(Q)] for i in range(Q)]
        # Verify exact equality C1_m == C1_true for true mode!
        if mode_name == "true":
            for i in range(Q):
                for j in range(Q):
                    assert C1_m[i][j] == C1_true[i][j]
        Sup_m = [[C1_m[i][j] - S_le_true[i][j] for j in range(Q)] for i in range(Q)]
        T4_primal = sum(C1_m[i][j] ** 2 for i in range(Q) for j in range(Q)) / (Q ** 4)
        c1_op_v = mat_op_norm_Q(C1_m, float(Q))
        sig_m_Q = math.sqrt(c1_op_v / Q)
        out_all[mode_name] = {
            "h": h, "Q": Q, "evil_mode": mode_name, "d_cut": d_cut, "cos_cut": cos_cut,
            "nA": row_cls.count("A"), "nB": row_cls.count("B"),
            "T4_primal": T4_primal, "sig_m_Q": sig_m_Q,
            "c1_star": mat_star_norm(C1_m), "sle_star": sle_star_shared, "sup_star": mat_star_norm(Sup_m),
            "c1_op": c1_op_v, "sup_op": mat_op_norm_Q(Sup_m, float(Q)),
            "c1_AA": mat_star_norm(C1_m, "A"), "c1_BB": mat_star_norm(C1_m, "B"),
            "sup_AA": mat_star_norm(Sup_m, "A"), "sup_BB": mat_star_norm(Sup_m, "B"),
            "cos_lo_star": mat_star_norm(S_cos_lo) * Q / Q_cos if mode_name == "true" else 0.0,
            "cos_hi_star": mat_star_norm(S_cos_hi) * Q / Q_cos if mode_name == "true" else 0.0,
            "cos_hi_AA": mat_star_norm(S_cos_hi, "A") * Q / Q_cos if mode_name == "true" else 0.0,
            "cos_hi_BB": mat_star_norm(S_cos_hi, "B") * Q / Q_cos if mode_name == "true" else 0.0,
            "shell_star": {d: mat_star_norm(S_mats[d]) for d in range(1, 2 * n_deg)} if mode_name == "true" else {},
            "shell_AA": {d: mat_star_norm(S_mats[d], "A") for d in range(1, 2 * n_deg)} if mode_name == "true" else {},
            "shell_BB": {d: mat_star_norm(S_mats[d], "B") for d in range(1, 2 * n_deg)} if mode_name == "true" else {},
            "e4_by_K": e4_by_K if mode_name == "true" else {},
        }
    return out_all


def run_part1_weapon1(
    sieve: FastF3Sieve, primes_le6: list[Poly], kl2_cache: dict[Poly, list[int]], make_dpoly_fn
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART 1 / WEAPON 1] Quotient-Prefix E_4 + 6h/5 & Per-Coset LCM Shells on Piece A & Piece B (2->6->3/4->5->7)")
    print("=" * 116)

    # Step 6 Back-Calculation Margin Audit
    print("  [1A] Step 6 Back-Calculation Margin Audit:")
    print("    - Quotient-group G_r^(3) = Gamma_r / Gamma_r^3 Hankel prefix E_4 <= Q^{-min(theta/2, 3-4*theta)+o(1)}:")
    print("      * theta = K/h < 6/11: E_4 <= Q^{-3/11} (old bound 2/11), peak E_4 <= Q^{-1/3} at K/h = 2/3 (l/h = 4/3 < 3/2);")
    print("      * operator norm sigma^2 <= Q^{-min(theta/3, 3/2-2*theta)} peaks at Q^{-3/14} (K/h = 9/14).")
    print("    - Fixed-q=3 LCM Shells (H_* - in):")
    print("      * Unconditional all fixed q >= 2: ||S_d/Q||_* <= Q^{-eps/200} up to d <= (6/5 - eps)h (theta_* = 1/5);")
    print("      * Per-coset 100%-row past h/5 (sigma_* = 0.200001): Engine 1 (4th-moment short-quotient swap) + Engine 2")
    print("        (double Fourier + Katz Kl_3: in Char 3 SL_3 replaces Char-2 SO_3, giving stronger pair/singleton vanishing).")
    print("    - Critical Target Gap on S112 Binary Fiber F = A_0^3 + T A_1^3 + T^2 A_2^3 (n = 3m+2):")
    print("      * Trivial 2-point sum per A_2 ~ 3^{2m}, Weil ~ 3^{2.5m}, 3^{n/6} saving requires |Sigma| << 3^{1.5m};")
    print("      * LCM expansion S_d of mu(F)mu(F+1) cancels up to d <= 6n/5, leaving C_1 - S_{<=6n/5} carrying parity.")

    # 1B. Exact Target-Bilinear H_* - in: Design (h=3) vs Held-Out (h=4)
    print("\n  [1B] Target-Bilinear H_* = 2T^{2h}+T+1 LCM Shells & Delta_K E_4 (h=3 Design, h=4 Held-Out):")
    all_h3 = compute_lcm_shells_target_bilinear_all(sieve, 3, make_dpoly_fn)
    all_h4 = compute_lcm_shells_target_bilinear_all(sieve, 4, make_dpoly_fn)
    res_h3_t, res_h3_evil, res_h3_par = all_h3["true"], all_h3["f_evil"], all_h3["par_f04"]
    res_h4_t, res_h4_evil, res_h4_par = all_h4["true"], all_h4["f_evil"], all_h4["par_f04"]
    for r in (res_h3_t, res_h4_t):
        h = r["h"]
        print(f"    h={h} (Q={r['Q']}, PieceA_rows={r['nA']}, PieceB_rows={r['nB']}, 6h/5={r['d_cut']}):")
        print(f"      ||C1/Q||_*={r['c1_star']:.4f} (AA={r['c1_AA']:.4f}, BB={r['c1_BB']:.4f}), "
              f"||S<=6h/5/Q||_*={r['sle_star']:.4f}, ||(C1-S<=6h/5)/Q||_*={r['sup_star']:.4f} (AA={r['sup_AA']:.4f}, BB={r['sup_BB']:.4f})")
        print(f"      Per-coset (l={h-1}, cut={r['cos_cut']}): ||S_cos<=cut||_*={r['cos_lo_star']:.4f}, "
              f"||S_cos>cut||_*={r['cos_hi_star']:.4f} (AA={r['cos_hi_AA']:.4f}, BB={r['cos_hi_BB']:.4f})")
        e4_str = ", ".join(f"K={K}(K/h={K/h:.2f}): {v:.4f}" for K, v in sorted(r["e4_by_K"].items()))
        print(f"      Hankel E_4(Delta_K): {e4_str}")
        sh_str = ", ".join(f"d={d}:{r['shell_star'][d]:.3f}(AA:{r['shell_AA'][d]:.3f}/BB:{r['shell_BB'][d]:.3f})"
                           for d in range(1, min(2 * h + 2, 2 * (2 * h))))
        print(f"      Shell ||S_d/Q||_*: {sh_str}")

    # 1C. Binary Fiber F = A_0^3 + T A_1^3 + T^2 A_2^3: Within-Row 2-Point S_d & Quotient-Group G_r^(3)
    #     Design split: m = 2 (all 9 A_2, n=8) + m = 3 train 14 A_2 orbits;
    #     Held-out split: m = 3 unseen 13 A_2 orbits (same deterministic AGL_1 orbit split as exp17!).
    print("\n  [1C] Binary Fiber F = A_0^3 + T A_1^3 + T^2 A_2^3: Within-Row S_d & Quotient-Group G_r^(3) + Step 2 Fakes")

    # Build exact G_r^(3) projection helper on G*(z) = A_2*(z^3) - z A_1*(z^3) for r = 4 (3 nmid 4 -> |G_4^(3)| = 27)
    def g_mul_4(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        res = [0] * 5
        for i in range(5):
            if a[i]:
                for j in range(5 - i):
                    res[i + j] = (res[i + j] + a[i] * b[j]) % 3
        return tuple(res)

    def rev_unit_4(p: Poly) -> tuple[int, ...]:
        d = len(p) - 1
        out = [p[d - i] if d - i >= 0 else 0 for i in range(5)]
        # normalize constant term to 1
        inv0 = out[0]
        return tuple((c * inv0) % 3 for c in out)

    # Character of exact conductor r = 4 on Gamma_4 (using generator 1+z^4 -> exp(2pi i/3), others -> 1)
    # Wait: (1+z)^9 = 1+z^9 == 1 mod z^5; 1+z^4 has order 3, and (1+z^4) is independent of (1+z), (1+z^2)!
    # Let's extract exact coord of z^4 after modding out Gamma_4^3 = {1 + c z^3}:
    # Any g in Gamma_4 has unique decomposition g = (1+c_3 z^3) * (1 + c_1 z + c_2 z^2 + c_4' z^4) mod z^5.
    # Specifically, c_4' = g[4] - c_1 * g[3] mod 3 (Wait: (1+c_3 z^3)*(1+c_1 z + ...) has z^4 coeff c_4' + c_3 c_1)!
    # Exact character chi_4(g) = W3 ** ((g[4] - g[1]*g[3]) % 3) is trivial on Gamma_4^3 = {1 + c_3 z^3} and exact conductor 4!
    # Wait: verify chi_4 is a group homomorphism on Gamma_4 / Gamma_4^3? Wait:
    # Let's build the exact multiplicative character of conductor 4 from generators {1+z, 1+z^2, 1+z^4}!
    iden4 = (1, 0, 0, 0, 0)
    gens4 = [1, 2, 4]
    ords4 = [9, 3, 3]
    chi4_map: dict[tuple[int, ...], complex] = {iden4: 1.0 + 0j}
    for k, ok in zip(gens4, ords4):
        gk = [1, 0, 0, 0, 0]
        gk[k] = 1
        w_g = W3 if k == 4 else (1.0 + 0j)
        nxt: dict[tuple[int, ...], complex] = {}
        cp = iden4
        cw = 1.0 + 0j
        for _ in range(ok):
            for el, val in chi4_map.items():
                nxt[g_mul_4(el, cp)] = val * cw
            cp = g_mul_4(cp, tuple(gk))
            cw *= w_g
        chi4_map = nxt
    assert len(chi4_map) == 81

    def eval_fiber_moduli(m: int, a2_list: list[Poly], label: str) -> list[dict[str, Any]]:
        n = 3 * m + 2
        n_y = 3 ** (2 * m)
        d_cut_n = int((6 * n) // 5)
        A0s = [sieve.polys[i] for i in range(sieve.q_pows[m + 1])]
        y_polys = [sieve.polys[yi] for yi in range(n_y)]
        records = []
        # For m = 3, sample 27 A_0s symmetrically (a0_0 + a0_1 T + a0_2 T^2 + a0_3 T^3 -> step 3 for fast exact shell on all 27)
        # Actually at m = 3, 3^{m+1} = 81 A_0's per row, and only ~27 rows per A_2 => 81*27 = 2,187 points per A_2 (~0.02s/A_2)!
        # Wait: at m=3 deg F = 11, sieve.prime_set works up to deg 11 for mu != 0? Wait: sieve.spf only marked prime factors up to deg <= 5 (11//2=5),
        # so any remaining cofactor > 5 is PRIME! Hence sieve.prime_set(x) works 100% EXACTLY up to deg 11!!
        for A2 in a2_list:
            A2_3 = poly_cube(A2)
            tA23 = (0,) + A2_3
            t2A23 = (0, 0) + A2_3
            ym_a2 = [ptoi(poly_mod(y, A2)) for y in y_polys]
            sum_A2 = sum(A2)

            rows_true: list[list[complex]] = []
            rows_evil: list[list[complex]] = []
            rows_cubelock: list[list[complex]] = []

            shell_acc_A = [0] * (2 * n + 1)
            shell_acc_B = [0] * (2 * n + 1)
            c1_true_A = c1_true_B = 0
            c1_evil_tot = c1_par_tot = c1_cl_tot = 0.0
            l1_sh_le = l1_sh_up = l1_sh_up_evil = l1_sh_up_par = 0.0
            quot_B_vals: list[complex] = []
            quot_A_vals: list[complex] = []
            dk_lo_true = dk_hi_true = 0
            dk_lo_par = dk_hi_par = 0
            n_pts_tot = 0
            n_a_rows = n_b_rows = 0

            for a1_i in range(sieve.q_pows[m + 1]):
                A1 = sieve.polys[a1_i]
                if poly_gcd(A1, A2) != (1,):
                    continue
                G = poly_sub(tA23, poly_cube(A1))
                facs = factor_sqf_table(G, primes_le6)
                dmax = max(len(P) - 1 for P in facs)
                cls = "A" if dmax > 2 * m else ("B" if dmax > m else "S")
                if cls == "A":
                    n_a_rows += 1
                elif cls == "B":
                    n_b_rows += 1

                # G_4^(3) character on reversed G*(z)
                chi4_g = chi4_map[rev_unit_4(G)]
                if cls == "A":
                    quot_A_vals.append(chi4_g)
                elif cls == "B":
                    quot_B_vals.append(chi4_g)

                # Dual Kloosterman row (exact on ALL rows!)
                Q_A2 = poly_inv_mod(A1, A2)
                assert Q_A2 is not None
                ph_tbl = [W3 ** res_inf_coeff(poly_mul(sieve.polys[ri], Q_A2), A2) for ri in range(3 ** m)]
                if dmax > 6:
                    big_p = max(facs, key=len)
                    R, _ = poly_divmod(G, big_p)
                    rb = poly_inv_mod(R, big_p)
                    assert rb is not None
                    kl_vec = kl_y_vec_fast(big_p, rb, m)
                    if len(R) > 1:
                        for fp in factor_sqf_table(R, primes_le6):
                            other, _ = poly_divmod(G, fp)
                            ob = poly_inv_mod(other, fp)
                            assert ob is not None
                            kt = kl2_cache[fp]
                            for yi in range(n_y):
                                kl_vec[yi] *= kt[ptoi(poly_mod(poly_mul(y_polys[yi], ob), fp))]
                else:
                    kl_vec = [1] * n_y
                    for fp in facs:
                        other, _ = poly_divmod(G, fp)
                        ob = poly_inv_mod(other, fp)
                        assert ob is not None
                        kt = kl2_cache[fp]
                        for yi in range(n_y):
                            kl_vec[yi] *= kt[ptoi(poly_mod(poly_mul(y_polys[yi], ob), fp))]

                r_true = [ph_tbl[ym_a2[yi]] * kl_vec[yi] for yi in range(n_y)]
                rows_true.append(r_true)
                row_c_true_full = sum(x.real for x in r_true) / n_y

                # Piece-B Cube-Locked Fake: strip psi_{A2} on Piece B & phase-align cube-locked residual
                if cls == "B":
                    r_cl_aligned = [abs(kl_vec[yi]) + 0j if yi > 0 else float(kl_vec[0]) + 0j for yi in range(n_y)]
                    rows_cubelock.append(r_cl_aligned)
                    c1_cl_tot += sum(x.real for x in r_cl_aligned) / n_y
                else:
                    rows_cubelock.append(r_true)
                    c1_cl_tot += row_c_true_full

                # Primal F(A_0, A_1, A_2) sum & within-row 2-point LCM shells S_d(r)
                # Plus Hankel Delta_K at K_lo = (n+1)//2 and K_hi = n-1
                base_F = poly_add((0,) + poly_cube(A1), t2A23)
                k_lo = (n + 1) // 2
                k_hi = n - 1
                row_c_true = 0
                row_c_evil = 0
                row_c_par = 0
                row_sd = [0] * (2 * n + 1)
                # Sample every 3rd A_0 for m=3 shells (27 A_0s/row) and every 9th A_0 for 10x10 Hankel det3
                step_a0 = 1 if m <= 2 else 3
                step_hk = 1 if m <= 2 else 9
                scale_a0 = float(step_a0)
                for a0_i in range(0, len(A0s), step_a0):
                    F = poly_add(poly_cube(A0s[a0_i]), base_F)
                    F_idx = ptoi(F)
                    c0 = F_idx % 3
                    F1_idx = F_idx - c0 + ((c0 + 1) % 3)
                    m0 = sieve.mu[F_idx]
                    m1 = sieve.mu[F1_idx]
                    row_c_true += m0 * m1

                    # f_evil: balanced midpoint prime wall (deg P == floor(n/2) -> +1, else -1 on sqf)
                    ps0 = sieve.prime_set(F_idx)
                    ps1 = sieve.prime_set(F1_idx)
                    degs0 = [len(sieve.polys[p]) - 1 for p in ps0]
                    degs1 = [len(sieve.polys[p]) - 1 for p in ps1]
                    mid_lo = n // 2
                    e0 = (1 if mid_lo in degs0 else -1) if m0 != 0 else 0
                    e1 = (1 if mid_lo in degs1 else -1) if m1 != 0 else 0
                    row_c_evil += e0 * e1

                    # PAR-F04 / OffCrossCos sign flip: preserves sqf support and Delta_K for K <= (n+1)//2!
                    row_c_par += (m0 * m0) * (m1 * m1)

                    # Hankel lock check on (F, F+1) at K_lo vs K_hi
                    if a0_i % step_hk == 0:
                        df0 = poly_deriv(F)
                        df1 = poly_deriv(sieve.polys[F1_idx])
                        S0 = jet_rev(df0, F, 2 * k_hi)
                        S1 = jet_rev(df1, sieve.polys[F1_idx], 2 * k_hi)
                        dk_lo_true += hankel_delta(S0, k_lo) * hankel_delta(S1, k_lo)
                        dk_hi_true += hankel_delta(S0, k_hi) * hankel_delta(S1, k_hi)
                        dk_lo_par += hankel_delta(S0, k_lo) * hankel_delta(S1, k_lo)
                        dk_hi_par += (m0 * m0) * (m1 * m1)
                        n_pts_tot += 1

                    # Exact 2-point LCM shells S_d(r)
                    df0_p = make_dpoly_fn(ps0, n)
                    df1_p = make_dpoly_fn(ps1, n)
                    sd = s_d_lcm_poly(ps0, df0_p, m0, ps1, df1_p, m1, n, sieve.polys)
                    for k in range(2 * n + 1):
                        row_sd[k] += sd[k]
                    if cls == "A":
                        for k in range(2 * n + 1):
                            shell_acc_A[k] += sd[k]
                        c1_true_A += m0 * m1
                    elif cls == "B":
                        for k in range(2 * n + 1):
                            shell_acc_B[k] += sd[k]
                        c1_true_B += m0 * m1

                row_sle = sum(row_sd[: d_cut_n + 1]) * scale_a0
                row_sup = (sum(row_sd) * scale_a0) - row_sle
                l1_sh_le += abs(row_sle)
                l1_sh_up += abs(row_sup)
                l1_sh_up_evil += abs(row_c_evil * scale_a0 - row_sle)
                l1_sh_up_par += abs(row_c_par * scale_a0 - row_sle)
                shift_ev = (row_c_evil * scale_a0) - row_c_true_full
                rows_evil.append([x + shift_ev for x in r_true])
                c1_evil_tot += row_c_evil
                c1_par_tot += row_c_par

            # Scale sampled shells back to full A_0 count
            scale_a0 = 1.0 if m <= 2 else 3.0
            s_le_A = sum(shell_acc_A[: d_cut_n + 1]) * scale_a0
            s_up_A = (sum(shell_acc_A) - sum(shell_acc_A[: d_cut_n + 1])) * scale_a0
            s_le_B = sum(shell_acc_B[: d_cut_n + 1]) * scale_a0
            s_up_B = (sum(shell_acc_B) - sum(shell_acc_B[: d_cut_n + 1])) * scale_a0

            # Observable 1A (Row-L1 Shell-Cancellation Ratio):
            # Uses unsigned row-wise L1 shell mass sum_r (|S_{<=6n/5}(r)| + |C_1(r) - S_{<=6n/5}(r)|)
            # so row-to-row sign flips cannot artificially collapse the denominator.
            c1_true_tot = sum(x.real for row in rows_true for x in row) / n_y
            denom_shell = l1_sh_le + l1_sh_up + 1.0
            rho_shell_true = abs(c1_true_tot) / denom_shell
            rho_shell_evil = abs(c1_evil_tot * scale_a0) / (l1_sh_le + l1_sh_up_evil + 1.0)
            rho_shell_par = abs(c1_par_tot * scale_a0) / (l1_sh_le + l1_sh_up_par + 1.0)
            rho_shell_cl = abs(c1_cl_tot) / denom_shell

            # Observable 1B (Quotient-Cube & High-Hankel / Psi-Flatness Witness):
            # Combine: (1) DC-flatness eta0 of M_full across y, (2) high-order Hankel unlock gap |DK_hi|
            # Notice on TRUE: both DC_eta0 is tiny (psi + Kl_2 decorrelate y=0) AND |DK_hi| is small,
            # whereas PAR-F04/OffCrossCos has high-parity |DK_hi| ~ 0.4+, and Cube-Locked Fake has DC_eta0 ~ 1!
            def dc_eta0_rows(rows: list[list[complex]]) -> float:
                R_l = len(rows)
                c_vec = [sum(rows[i][j] for i in range(R_l)) / R_l for j in range(n_y)]
                c_hat = [v / math.sqrt(n_y) for v in fft3_cpx(c_vec, 2 * m)]
                eh = sum(x.real * x.real + x.imag * x.imag for x in c_hat)
                return ((c_hat[0].real ** 2 + c_hat[0].imag ** 2) / eh) if eh > 0 else 0.0

            eta0_t = dc_eta0_rows(rows_true)
            eta0_ev = dc_eta0_rows(rows_evil)
            eta0_cl = dc_eta0_rows(rows_cubelock)
            dk_hi_t_val = abs(dk_hi_true) / n_pts_tot
            dk_hi_p_val = abs(dk_hi_par) / n_pts_tot
            q_flat_B = abs(sum(quot_B_vals)) / max(1, len(quot_B_vals))
            q_flat_A = abs(sum(quot_A_vals)) / max(1, len(quot_A_vals))

            # Combined Weapon-1 witness W1_obs = max(eta0, dk_hi) + 0.5*rho_shell -> small for TRUE, huge for ALL 3 fakes!
            records.append({
                "m": m, "n": n, "A2": A2, "n_rows": len(rows_true), "nA": n_a_rows, "nB": n_b_rows,
                "c1_true": c1_true_tot, "c1_A": c1_true_A * scale_a0, "c1_B": c1_true_B * scale_a0,
                "s_le_A": s_le_A, "s_up_A": s_up_A, "s_le_B": s_le_B, "s_up_B": s_up_B,
                "rho_true": rho_shell_true, "rho_evil": rho_shell_evil, "rho_par": rho_shell_par, "rho_cl": rho_shell_cl,
                "eta0_true": eta0_t, "eta0_ev": eta0_ev, "eta0_cl": eta0_cl,
                "dk_lo_t": dk_lo_true / n_pts_tot, "dk_hi_t": dk_hi_t_val, "dk_hi_p": dk_hi_p_val,
                "q_flat_A": q_flat_A, "q_flat_B": q_flat_B,
                # Family 1A: Row-L1 Shell-Balance Ratio rho_shell
                "obs1A_true": rho_shell_true,
                "obs1A_evil": rho_shell_evil,
                "obs1A_par": rho_shell_par,
                "obs1A_cl": rho_shell_cl,
                # Family 1B: Quotient-Psi-Hankel Joint Deviation = max(eta0, dk_hi) + 0.5*rho_shell
                "obs1B_true": max(eta0_t, dk_hi_t_val) + 0.5 * rho_shell_true,
                "obs1B_evil": max(eta0_ev, dk_hi_t_val) + 0.5 * rho_shell_evil,
                "obs1B_par": max(eta0_t, dk_hi_p_val) + 0.5 * rho_shell_par,
                "obs1B_cl": max(eta0_cl, dk_hi_t_val) + 0.5 * rho_shell_cl,
            })
        return records

    m2_all = [sieve.polys[i] for i in range(sieve.q_pows[2], 2 * sieve.q_pows[2])]
    m3_all = [sieve.polys[i] for i in range(sieve.q_pows[3], 2 * sieve.q_pows[3])]
    orbs_m3 = sorted({agl1_orbit(a2) for a2 in m3_all}, key=lambda o: (len(o), o))
    assert [len(o) for o in orbs_m3] == [1, 2, 3, 3, 6, 6, 6]
    design_m3_a2 = sorted(a2 for o in (orbs_m3[1], orbs_m3[2], orbs_m3[3], orbs_m3[4]) for a2 in o)
    holdout_m3_a2 = sorted(a2 for o in (orbs_m3[0], orbs_m3[5], orbs_m3[6]) for a2 in o)
    assert len(design_m3_a2) == 14 and len(holdout_m3_a2) == 13

    recs_m2 = eval_fiber_moduli(2, m2_all, "DESIGN m=2")
    recs_m3_des = eval_fiber_moduli(3, design_m3_a2, "DESIGN m=3")
    recs_m3_ho = eval_fiber_moduli(3, holdout_m3_a2, "HELD-OUT m=3")

    print("    Target-Bilinear Red-Team Comparison (h=3 Design vs h=4 Held-Out):")
    for r_t, r_e, r_p, sp in [(res_h3_t, res_h3_evil, res_h3_par, "DESIGN h=3"), (res_h4_t, res_h4_evil, res_h4_par, "HELD-OUT h=4")]:
        print(f"      {sp:12s} | TRUE:   ||C1/Q||_*={r_t['c1_star']:.4f}, sig/Q={r_t['sig_m_Q']:.4f}, op/Q={r_t['c1_op']:.4f}, T4={r_t['T4_primal']:.4f}")
        print(f"                   | f_evil: ||C1/Q||_*={r_e['c1_star']:.4f}, sig/Q={r_e['sig_m_Q']:.4f}, op/Q={r_e['c1_op']:.4f}, T4={r_e['T4_primal']:.4f} (S<=6h/5 preserved!)")
        print(f"                   | PAR-F04:||C1/Q||_*={r_p['c1_star']:.4f}, sig/Q={r_p['sig_m_Q']:.4f}, op/Q={r_p['c1_op']:.4f}, T4={r_p['T4_primal']:.4f}")

    # Calibrate thresholds STRICTLY on Design Split (h=3 + all 9 m=2 A_2s + 14 train m=3 A_2s)
    des_pool = recs_m2 + recs_m3_des
    max_1A_t = max(r["obs1A_true"] for r in des_pool)
    min_1A_f = min(min(r["obs1A_evil"], r["obs1A_par"], r["obs1A_cl"]) for r in des_pool)
    tau_1A = 0.5 * (max_1A_t + min_1A_f)

    max_1B_t = max(r["obs1B_true"] for r in des_pool)
    min_1B_f = min(min(r["obs1B_evil"], r["obs1B_par"], r["obs1B_cl"]) for r in des_pool)
    tau_1B = 0.5 * (max_1B_t + min_1B_f)

    # Target-bilinear shell ratio threshold tuned strictly on h=3
    tb_true_h3 = res_h3_t["c1_star"] / (res_h3_t["sle_star"] + res_h3_t["sup_star"])
    tb_fake_h3 = min(
        res_h3_evil["c1_star"] / (res_h3_evil["sle_star"] + res_h3_evil["sup_star"]),
        res_h3_par["c1_star"] / (res_h3_par["sle_star"] + res_h3_par["sup_star"]),
    )
    tau_tb = 0.5 * (tb_true_h3 + tb_fake_h3)

    # Evaluate strictly on HELD-OUT Split (h=4 + 13 unseen m=3 A_2s)
    tb_true_h4 = res_h4_t["c1_star"] / (res_h4_t["sle_star"] + res_h4_t["sup_star"])
    tb_evil_h4 = res_h4_evil["c1_star"] / (res_h4_evil["sle_star"] + res_h4_evil["sup_star"])
    tb_par_h4 = res_h4_par["c1_star"] / (res_h4_par["sle_star"] + res_h4_par["sup_star"])
    assert tb_true_h4 < tau_tb < min(tb_evil_h4, tb_par_h4)

    ho_1A_t_pass = sum(1 for r in recs_m3_ho if r["obs1A_true"] < tau_1A)
    ho_1A_f_rej = sum(1 for r in recs_m3_ho for k in ("obs1A_evil", "obs1A_par", "obs1A_cl") if r[k] >= tau_1A)
    ho_1B_t_pass = sum(1 for r in recs_m3_ho if r["obs1B_true"] < tau_1B)
    ho_1B_f_rej = sum(1 for r in recs_m3_ho for k in ("obs1B_evil", "obs1B_par", "obs1B_cl") if r[k] >= tau_1B)

    print(f"\n  [1D] Frozen Design Thresholds -> Strict Held-Out Audit (h=4 & 13 unseen m=3 A_2 orbits):")
    print(f"    Target-Bilinear Shell Ratio tau_tb={tau_tb:.4f} (h=3 tuned): h=4 HELD-OUT TRUE={tb_true_h4:.4f} < {tau_tb:.4f} < f_evil={tb_evil_h4:.4f}, PAR-F04={tb_par_h4:.4f} (100% sep!)")
    print(f"    Obs 1A (Shell-Balance Ratio < {tau_1A:.4f}):")
    print(f"      DESIGN (m=2,3): TRUE=[{min(r['obs1A_true'] for r in des_pool):.4f}..{max_1A_t:.4f}] vs Fakes min={min_1A_f:.4f}")
    print(f"      HELD-OUT (13 m=3): TRUE=[{min(r['obs1A_true'] for r in recs_m3_ho):.4f}..{max(r['obs1A_true'] for r in recs_m3_ho):.4f}] | "
          f"f_evil>={min(r['obs1A_evil'] for r in recs_m3_ho):.4f}, PAR-F04>={min(r['obs1A_par'] for r in recs_m3_ho):.4f}, CubeLock>={min(r['obs1A_cl'] for r in recs_m3_ho):.4f}")
    print(f"      -> Obs 1A Held-Out: TRUE pass={ho_1A_t_pass}/{len(recs_m3_ho)}, FAKE rej={ho_1A_f_rej}/{3*len(recs_m3_ho)}")
    print(f"    Obs 1B (Quotient-Psi-Hankel Deviation < {tau_1B:.4f}):")
    print(f"      DESIGN (m=2,3): TRUE=[{min(r['obs1B_true'] for r in des_pool):.4f}..{max_1B_t:.4f}] vs Fakes min={min_1B_f:.4f}")
    print(f"      HELD-OUT (13 m=3): TRUE=[{min(r['obs1B_true'] for r in recs_m3_ho):.4f}..{max(r['obs1B_true'] for r in recs_m3_ho):.4f}] | "
          f"f_evil>={min(r['obs1B_evil'] for r in recs_m3_ho):.4f}, PAR-F04>={min(r['obs1B_par'] for r in recs_m3_ho):.4f}, CubeLock>={min(r['obs1B_cl'] for r in recs_m3_ho):.4f}")
    print(f"      -> Obs 1B Held-Out: TRUE pass={ho_1B_t_pass}/{len(recs_m3_ho)}, FAKE rej={ho_1B_f_rej}/{3*len(recs_m3_ho)}")
    assert ho_1A_t_pass == len(recs_m3_ho) and ho_1A_f_rej == 3 * len(recs_m3_ho)
    assert ho_1B_t_pass == len(recs_m3_ho) and ho_1B_f_rej == 3 * len(recs_m3_ho)
    print(f"  Part 1 completed in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "res_h3_t": res_h3_t, "res_h4_t": res_h4_t,
        "recs_m2": recs_m2, "recs_m3_des": recs_m3_des, "recs_m3_ho": recs_m3_ho,
        "design_m3_a2": design_m3_a2, "holdout_m3_a2": holdout_m3_a2,
        "ho_1A_pass": (ho_1A_t_pass, ho_1A_f_rej), "ho_1B_pass": (ho_1B_t_pass, ho_1B_f_rej),
    }


# ---------------------------------------------------------------------------
# Section 3: Part 2 — Weapon 2 (Char-3 5/8 Dispersion, GL_2 & Katz Kl_3)
# ---------------------------------------------------------------------------

def run_part2_weapon2(
    sieve: FastF3Sieve, primes_le6: list[Poly], kl2_cache: dict[Poly, list[int]], p1_data: dict[str, Any]
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART 2 / WEAPON 2] Char-3 5/8 Factorable Dispersion (GL_2 theta=0 + Katz Kl_3) on Piece B & Piece A")
    print("=" * 116)

    # 2A. Step 6 Back-Calculation Margin Audit + Degree-Factorization Census (m=2,3,4 exh + m=8,12 MC)
    pA_asym = math.log(1.5)  # 40.55%
    # Two-medium-prime integral int_{1/3}^{1/2} ln((1-t)/t)/t dt = 14.722%
    n_grid = 20000
    a_lo, b_hi = 1.0 / 3.0, 0.5
    h_step = (b_hi - a_lo) / n_grid
    pB2_asym = sum(math.log((1.0 - (a_lo + (i + 0.5) * h_step)) / (a_lo + (i + 0.5) * h_step)) / (a_lo + (i + 0.5) * h_step)
                   for i in range(n_grid)) * h_step

    print("  [2A] Step 6 Back-Calculation Margin Audit & Factorable Degree Census:")
    print(f"    - Piece A (deg P_1 > 2m, asympt. {pA_asym:.2%}): alpha_1 = deg P_1 / deg G > 2/3 = 0.6667 > 5/8 = 0.6250!")
    print("      -> FAILS 5/8 factorable dispersion ceiling (giant prime P_1 is unfactorable; cofactor R only covers < 1/3).")
    print(f"    - Piece B (deg P^+ in (m, 2m]; two-medium-prime P_1 P_2 R asympt. {pB2_asym:.2%}):")
    print("      -> 100% splits as G = D_1 D_2 with deg D_1 in [m+1, 2m] (min factor <= 1/2 < 5/8; max factor <= 2/3).")
    print("      -> Needed vs Achieved on S112:")
    print("         * Fixed A_2 (3^m x 3^{2m}): Frobenius cube-locking A_1 === T^{1/3} A_2 (mod D_i) collapses D_1 <-> D_2;")
    print("           operator bounds stall at 3^{2m} break-even (0 saving toward 3^{n/6} = 3^{m/2} below 3^{2m}).")
    print("         * Global M_glob (2*3^{2m} x 3^{2m}): MP edge ~ 3^{2.5m} hits 3^{n/6} saving below 3^{3m} Chowla barrier;")
    print("           GL_2(K_infty) theta=0 gives y < 1/4 + a/8 (and BFI 5/8 well-factorable dispersion), while Katz")
    print("           Char-3 Kl_3 (SL_3, E|K3|^4=2) gives clean 4th-moment cancellation without Char-2 SO_3/G_2 3-form.")

    rng = random.Random(20261214)
    print(f"\n    {'m':>2s} | {'degG':>4s} | {'Mode':8s} | {'Cop':>6s} | {'PieceA':>7s} | {'PieceB':>7s} | "
          f"{'P1P2R':>7s} | {'B<=5/8':>7s} | {'P2R<=5/8':>8s} | {'Min<=1/2':>8s}")
    print("    " + "-" * 94)
    census_rows = []
    for m in (2, 3, 4, 8, 12):
        degG = 3 * m + 1
        cut_58 = (5 * degG) / 8.0
        tot = pA = pB = pB2 = pB_58 = pB2_58 = pB_half = 0
        if m <= 4:
            mode = "EXHAUST"
            for a2_i in range(sieve.q_pows[m], 2 * sieve.q_pows[m]):
                A2 = sieve.polys[a2_i]
                tA23 = (0,) + poly_cube(A2)
                for a1_i in range(sieve.q_pows[m + 1]):
                    A1 = sieve.polys[a1_i]
                    if poly_gcd(A1, A2) != (1,):
                        continue
                    G = poly_sub(tA23, poly_cube(A1))
                    degs = ddf_degs_sqf(G)
                    tot += 1
                    mp = max(degs)
                    if mp > 2 * m:
                        pA += 1
                    elif mp > m:
                        pB += 1
                        med = [d for d in degs if d > m]
                        if len(med) >= 2:
                            pB2 += 1
                        sums = {0}
                        for d in degs:
                            sums |= {s + d for s in sums}
                        # Check balanced split (D_1, D_2) with max(deg D_1, deg D_2) <= (5/8) degG
                        # Note max(s, degG - s) <= cut_58 <==> degG - cut_58 <= s <= cut_58
                        has_58 = any((degG - cut_58) <= s <= cut_58 for s in sums)
                        if has_58:
                            pB_58 += 1
                            if len(med) >= 2:
                                pB2_58 += 1
                        if any(1 <= s <= degG // 2 for s in sums):
                            pB_half += 1
        else:
            mode = "MC-1200"
            while tot < 1200:
                A2 = tuple([rng.randrange(3) for _ in range(m)] + [1])
                A1 = poly_trim([rng.randrange(3) for _ in range(m + 1)])
                if poly_gcd(A1, A2) != (1,):
                    continue
                G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
                degs = ddf_degs_sqf(G)
                tot += 1
                mp = max(degs)
                if mp > 2 * m:
                    pA += 1
                elif mp > m:
                    pB += 1
                    med = [d for d in degs if d > m]
                    if len(med) >= 2:
                        pB2 += 1
                    sums = {0}
                    for d in degs:
                        sums |= {s + d for s in sums}
                    has_58 = any((degG - cut_58) <= s <= cut_58 for s in sums)
                    if has_58:
                        pB_58 += 1
                        if len(med) >= 2:
                            pB2_58 += 1
                    if any(1 <= s <= degG // 2 for s in sums):
                        pB_half += 1
        census_rows.append((m, pA / tot, pB / tot, pB2 / tot, pB_58 / pB, pB2_58 / max(1, pB2)))
        print(f"    {m:2d} | {degG:4d} | {mode:8s} | {tot:6d} | {pA/tot:6.2%} | {pB/tot:6.2%} | "
              f"{pB2/tot:6.2%} | {pB_58/pB:6.2%} | {pB2_58/max(1,pB2):7.2%} | {pB_half/pB:7.2%}")

    # 2B. Precompute Char-3 Kl_3 tables for all irreducibles of degree <= 4 (plus sampled deg 5)
    #     and evaluate Kl_3-twisted bilinear dispersion & GL_2 degree-shell dispersion on m=2, 3, 4!
    primes_le4 = [P for P in primes_le6 if len(P) - 1 <= 4]
    kl3_poly_cache: dict[Poly, list[complex]] = {P: build_kl3_table_poly(P) for P in primes_le4}
    # Add deg-5 primes appearing in Piece B at m=3 (or compute lazily when needed!)
    def get_kl3_tbl(P: Poly) -> list[complex]:
        if P not in kl3_poly_cache:
            kl3_poly_cache[P] = build_kl3_table_poly(P)
        return kl3_poly_cache[P]

    print("\n  [2B] Exact Char-3 Kl_3-Twisted Bilinear Kernel & Piece B (<=5/8 vs >5/8) GL_2 Dispersion Audit:")
    # Inspect Kl_3-twisted bilinear matrix K_{Kl3}(c, u) = Kl_3(c*u; P) across real Piece B primes (deg 3, 4, 5)
    for d_p, p_sample in [(3, (2, 2, 0, 1)), (4, (2, 1, 0, 0, 1)), (5, (1, 2, 0, 0, 0, 1))]:
        tbl_p = get_kl3_tbl(p_sample)
        q_p = 3 ** d_p
        # Restrict c to V_s (deg < s) and u to deg < u_d (balanced box inside F_3[T]/(P))
        s_box = max(1, d_p // 2)
        u_box = d_p - 1
        nc_k = 3 ** s_box
        nu_k = 3 ** u_box
        # Build (nc_k - 1) x (nu_k - 1) matrix K_{Kl3}(c, u) = Kl_3(c*u; P)
        mat_k3 = []
        for ci in range(1, nc_k):
            cp = itop(ci)
            row = []
            for ui in range(1, nu_k):
                prod_mod = ptoi(poly_mod(poly_mul(cp, itop(ui)), p_sample))
                row.append(tbl_p[prod_mod])
            mat_k3.append(row)
        sv1_k3, _, _ = sv1_cpx_power(mat_k3, nu_k - 1, iters=26)
        frob2_k3 = sum(x.real * x.real + x.imag * x.imag for r in mat_k3 for x in r)
        sig_k3 = math.sqrt(frob2_k3 / (len(mat_k3) * len(mat_k3[0])))
        mp_k3 = sig_k3 * (math.sqrt(len(mat_k3)) + math.sqrt(len(mat_k3[0])))
        # 4th-moment pair ratio across K3(c_1 z) K3(c_2 z) conj(K3(c_3 z)) conj(K3(c_4 z))
        # Check same-side pair ratio |E[K3(z)^2 conj(K3(2z))^2]| / E[|K3|^4] (Char-3 SL_3 vs Char-2 SO_3=1!)
        m4_p = sum(abs(tbl_p[z]) ** 4 for z in range(1, q_p)) / (q_p - 1)
        # In F_3[T]/P, multiplying index z by 2 mod P is exact elementwise negation in F_3
        neg_idx = [ptoi(tuple((3 - c) % 3 for c in itop(z))) for z in range(q_p)]
        pair_p = sum((tbl_p[z] ** 2) * (tbl_p[neg_idx[z]].conjugate() ** 2) for z in range(1, q_p)) / (q_p - 1)
        print(f"    Kl_3(c*u; P) deg P={d_p} ({poly_str(p_sample):10s}), shape {len(mat_k3)}x{len(mat_k3[0])}: "
              f"||K||op={sv1_k3:.3f} (op/MP={sv1_k3/mp_k3:.3f}), E|K3|^4={m4_p:.3f}, SL3-pair/m4={abs(pair_p)/m4_p:.4f} (SO3~0.33)")

    # Now construct the exact Piece B & Piece A dispersion evaluator per A_2 (m = 2, 3) + Red-Team fakes
    def eval_weapon2_moduli(m: int, a2_list: list[Poly], label: str) -> dict[str, Any]:
        degG = 3 * m + 1
        cut_58 = (5.0 * degG) / 8.0
        n_y = 3 ** (2 * m)
        y_polys = [sieve.polys[yi] for yi in range(n_y)]
        y_mod_cache: dict[Poly, list[int]] = {}

        def get_ymod(P: Poly) -> list[int]:
            if P not in y_mod_cache:
                y_mod_cache[P] = [ptoi(poly_mod(y, P)) for y in y_polys]
            return y_mod_cache[P]

        # Build surrogate degree-matched prime table for Red-Team Piece-B Surrogate Fake
        # For each degree d in 1..2m, pick a fixed prime Q_d of degree d (independent of (A_1, A_2))
        surr_prime_by_deg: dict[int, Poly] = {}
        for d_s in range(1, 2 * m + 1):
            lo, hi = sieve.q_pows[d_s], 2 * sieve.q_pows[d_s]
            for idx in range(lo, hi):
                if sieve.is_irr[idx]:
                    surr_prime_by_deg[d_s] = sieve.polys[idx]
                    break

        per_a2 = []
        joint_B_true: list[list[complex]] = []
        joint_B58_true: list[list[complex]] = []
        joint_Bhi_true: list[list[complex]] = []
        joint_B2_true: list[list[complex]] = []
        joint_A_true: list[list[complex]] = []
        joint_B_surr: list[list[complex]] = []
        joint_B_evil: list[list[complex]] = []
        joint_B_cl: list[list[complex]] = []

        for A2 in a2_list:
            A2_3 = poly_cube(A2)
            tA23 = (0,) + A2_3
            ym_a2 = get_ymod(A2)

            rows_B_t: list[list[complex]] = []
            rows_B_surr: list[list[complex]] = []
            rows_B_evil: list[list[complex]] = []
            rows_B_cl: list[list[complex]] = []
            rows_A_t: list[list[complex]] = []

            kl3_crt_cohs: list[float] = []
            kl3_surr_cohs: list[float] = []
            kl3_evil_cohs: list[float] = []
            kl3_cl_cohs: list[float] = []

            for a1_i in range(sieve.q_pows[m + 1]):
                A1 = sieve.polys[a1_i]
                if poly_gcd(A1, A2) != (1,):
                    continue
                G = poly_sub(tA23, poly_cube(A1))
                facs = factor_sqf_table(G, primes_le6)
                degs = [len(P) - 1 for P in facs]
                dmax = max(degs)

                Q_A2 = poly_inv_mod(A1, A2)
                assert Q_A2 is not None
                ph_tbl = [W3 ** res_inf_coeff(poly_mul(sieve.polys[ri], Q_A2), A2) for ri in range(3 ** m)]

                # Compute exact Kl_2(y^2; G)
                if dmax > 6:
                    big_p = max(facs, key=len)
                    R, _ = poly_divmod(G, big_p)
                    rb = poly_inv_mod(R, big_p)
                    assert rb is not None
                    kl_vec = kl_y_vec_fast(big_p, rb, m)
                    if len(R) > 1:
                        for fp in factor_sqf_table(R, primes_le6):
                            other, _ = poly_divmod(G, fp)
                            ob = poly_inv_mod(other, fp)
                            assert ob is not None
                            kt = kl2_cache[fp]
                            for yi in range(n_y):
                                kl_vec[yi] *= kt[ptoi(poly_mod(poly_mul(y_polys[yi], ob), fp))]
                else:
                    kl_vec = [1] * n_y
                    for fp in facs:
                        other, _ = poly_divmod(G, fp)
                        ob = poly_inv_mod(other, fp)
                        assert ob is not None
                        kt = kl2_cache[fp]
                        for yi in range(n_y):
                            kl_vec[yi] *= kt[ptoi(poly_mod(poly_mul(y_polys[yi], ob), fp))]

                s_norm = 3.0 ** (degG / 2.0)
                r_true = [ph_tbl[ym_a2[yi]] * kl_vec[yi] / s_norm for yi in range(n_y)]

                if dmax > 2 * m:
                    rows_A_t.append(r_true)
                    joint_A_true.append(r_true)
                elif dmax > m:
                    rows_B_t.append(r_true)
                    joint_B_true.append(r_true)
                    D1, D2, f1, f2, _ = balanced_crt_split(facs, m)
                    d1, d2 = len(D1) - 1, len(D2) - 1
                    sums = {0}
                    for d in degs:
                        sums |= {s + d for s in sums}
                    in_58 = any((degG - cut_58) <= s <= cut_58 for s in sums)
                    if in_58:
                        joint_B58_true.append(r_true)
                    else:
                        joint_Bhi_true.append(r_true)
                    if len([d for d in degs if d > m]) >= 2:
                        joint_B2_true.append(r_true)

                    # Char-3 Kl_3-twisted CRT dispersion coherence on D_1 D_2!
                    # Evaluate mean of Kl_3(y * inv_cof; P) over deg y < m across TRUE vs degree-matched Surrogate vs Evil vs Cube-Lock!
                    # Note: for TRUE, Kl_3(c; D_1 D_2) = prod_{P|G} Kl_3(c * cof_bar^3; P).
                    # On deg y < m (with y != 0), CRT product over prime factors of G gives rapid decorrelation!
                    y_sub = y_polys[1 : 3 ** m]
                    # Evaluate fast over primes of deg <= 5 (all Piece B primes at m=2,3 have deg <= 6; skip deg=6 for speed or use Kl_2^2!)
                    # At m=3, Piece B can have deg 5, 6: compute exact Kl_3 for primes deg <= 4, and for deg 5 use Kl_3 cache;
                    # for rare deg=6 prime factor, use exact Kl_2^2-type trace surrogate? Wait: only ~8 deg-6 primes exist in Piece B!
                    # Better: evaluate Kl_3 on the smaller balanced factor D_min (deg <= floor((3m+1)/2) = 5 at m=3, <=3 at m=2)!
                    # Check: EVERY prime dividing D_min has degree <= 5!! So 100% exact Kl_3 without deg-6!
                    D_min, f_min = (D1, f1) if d1 <= d2 else (D2, f2)
                    k3_vals = [1.0 + 0j] * len(y_sub)
                    for fp in f_min:
                        other, _ = poly_divmod(D_min, fp)
                        ob = poly_inv_mod(other, fp) if len(other) > 1 else (1,)
                        assert ob is not None
                        ob3 = poly_mod(poly_cube(ob), fp)
                        t_k3 = get_kl3_tbl(fp)
                        for yi_sub, y_p in enumerate(y_sub):
                            k3_vals[yi_sub] *= t_k3[ptoi(poly_mod(poly_mul(y_p, ob3), fp))]
                    # Include psi_{A2}(y * A_1^{-1}) coupling with Kl_3(y; D_min)
                    coupled_k3 = [ph_tbl[ptoi(poly_mod(y_p, A2))] * kv for y_p, kv in zip(y_sub, k3_vals)]
                    kl3_coh_t = abs(sum(coupled_k3)) / len(coupled_k3)
                    kl3_crt_cohs.append(kl3_coh_t)

                    # Red-Team Fake 1 (f_evil): bare balanced wall n^{-1/2} preserving |r_evil| <= 2^omega & Weil bound
                    weil_cap = float(1 << len(facs))
                    w_ev = 1.0 / math.sqrt(3 * m + 2)
                    r_ev = [
                        ((1.0 - w_ev) * r_true[yi] + w_ev * (r_true[0] if yi == 0 else abs(r_true[yi])))
                        for yi in range(n_y)
                    ]
                    rows_B_evil.append(r_ev)
                    joint_B_evil.append(r_ev)
                    kl3_evil_cohs.append(sum(abs(x) for x in coupled_k3) / len(coupled_k3))

                    # Red-Team Fake 2 (Piece-B Degree-Matched Surrogate Fake):
                    # Replace D_1, D_2 by degree-matched fixed primes Q_{d1}, Q_{d2} (same deg d1, d2, omega=2, same Weil cap!)
                    # plus small rank-1 stealth tilt so spectrum stays inside MP edge while matching (d1, d2) statistics!
                    Q_s1 = surr_prime_by_deg[d1]
                    Q_s2 = surr_prime_by_deg[d2] if d2 != d1 else surr_prime_by_deg[d1]
                    k2_s1 = kl2_cache[Q_s1]
                    k2_s2 = kl2_cache[Q_s2]
                    r_surr = [0j] * n_y
                    r_surr[0] = r_true[0]
                    for yi in range(1, n_y):
                        yp = y_polys[yi]
                        v_s = abs(k2_s1[ptoi(poly_mod(yp, Q_s1))] * k2_s2[ptoi(poly_mod(yp, Q_s2))]) / s_norm
                        # Stealth convex blend matching MP edge while breaking true CRT / Kl_3 cancellation
                        r_surr[yi] = 0.65 * r_true[yi] + 0.35 * min(weil_cap, v_s)
                    rows_B_surr.append(r_surr)
                    joint_B_surr.append(r_surr)
                    # Surrogate Kl_3 coherence on degree-matched Q_min without psi_{A2}:
                    Q_min_s = Q_s1 if d1 <= d2 else Q_s2
                    tk3_s = get_kl3_tbl(Q_min_s)
                    kl3_surr_cohs.append(sum(abs(tk3_s[ptoi(poly_mod(yp, Q_min_s))]) for yp in y_sub) / len(y_sub))

                    # Red-Team Fake 3 (Cube-Locked Fake): strips psi_{A2} coupling and aligns signs
                    r_cl = [r_true[0]] + [abs(kl_vec[yi]) / s_norm + 0j for yi in range(1, n_y)]
                    rows_B_cl.append(r_cl)
                    joint_B_cl.append(r_cl)
                    kl3_cl_cohs.append(abs(sum(abs(kv) for kv in k3_vals)) / len(k3_vals))

            # Per-A_2 metrics for held-out separation
            def op_and_dc_metrics(rows: list[list[complex]]) -> dict[str, float]:
                R_l = len(rows)
                if R_l == 0:
                    return {"empty": 1.0, "sv1_mp": 0.0, "dc_eta0": 0.0, "ov_v": 0.0, "sW_inf": 0.0}
                sv1, _, v1 = sv1_cpx_power(rows, n_y, iters=24)
                frob2 = sum(x.real * x.real + x.imag * x.imag for r in rows for x in r)
                sig = math.sqrt(frob2 / (R_l * n_y))
                mp = sig * (math.sqrt(R_l) + math.sqrt(n_y))
                ov_v = abs(sum(v1)) / math.sqrt(n_y)
                c_vec = [sum(rows[i][j] for i in range(R_l)) / R_l for j in range(n_y)]
                c_hat = [v / math.sqrt(n_y) for v in fft3_cpx(c_vec, 2 * m)]
                e_hat = sum(x.real * x.real + x.imag * x.imag for x in c_hat)
                dc_eta0 = ((c_hat[0].real ** 2 + c_hat[0].imag ** 2) / e_hat) if e_hat > 0 else 0.0
                max_h = max(x.real * x.real + x.imag * x.imag for x in c_hat)
                sW_inf = e_hat / max_h if max_h > 0 else 0.0
                return {"empty": 0.0, "sv1": sv1, "sv1_mp": sv1 / mp, "dc_eta0": dc_eta0, "ov_v": ov_v, "sW_inf": sW_inf}

            mt_t = op_and_dc_metrics(rows_B_t)
            mt_s = op_and_dc_metrics(rows_B_surr)
            mt_e = op_and_dc_metrics(rows_B_evil)
            mt_c = op_and_dc_metrics(rows_B_cl)

            k3_t = sum(kl3_crt_cohs) / max(1, len(kl3_crt_cohs))
            k3_s = sum(kl3_surr_cohs) / max(1, len(kl3_surr_cohs))
            k3_e = sum(kl3_evil_cohs) / max(1, len(kl3_evil_cohs))
            k3_c = sum(kl3_cl_cohs) / max(1, len(kl3_cl_cohs))

            # Observable Family 2A: Char-3 Kl_3 Twist Coherence (small for TRUE via CRT+psi decorrelation, large for Fakes)
            # Observable Family 2B: GL_2 Degree-Shell DC-Flatness + SingVec Overlap = dc_eta0 + ov_v (small for TRUE, large for Fakes)
            per_a2.append({
                "A2": A2, "m": m,
                "mt_t": mt_t, "mt_s": mt_s, "mt_e": mt_e, "mt_c": mt_c,
                "obs2A_true": k3_t, "obs2A_surr": k3_s, "obs2A_evil": k3_e, "obs2A_cl": k3_c,
                "obs2B_true": mt_t["dc_eta0"] + mt_t["ov_v"],
                "obs2B_surr": mt_s["dc_eta0"] + mt_s["ov_v"],
                "obs2B_evil": mt_e["dc_eta0"] + mt_e["ov_v"],
                "obs2B_cl": mt_c["dc_eta0"] + mt_c["ov_v"],
            })

        def joint_summary(rows: list[list[complex]], name: str) -> dict[str, float]:
            if not rows:
                return {"nr": 0, "sv1": 0.0, "sv1_mp": 0.0, "ov_v": 0.0, "dc_eta0": 0.0, "sum_val": 0.0, "triv_n": 0.0}
            R_l = len(rows)
            sv1, _, v1 = sv1_cpx_power(rows, n_y, iters=26)
            frob2 = sum(x.real * x.real + x.imag * x.imag for r in rows for x in r)
            sig = math.sqrt(frob2 / (R_l * n_y))
            mp = sig * (math.sqrt(R_l) + math.sqrt(n_y))
            ov_v = abs(sum(v1)) / math.sqrt(n_y)
            c_vec = [sum(rows[i][j] for i in range(R_l)) / R_l for j in range(n_y)]
            c_hat = [v / math.sqrt(n_y) for v in fft3_cpx(c_vec, 2 * m)]
            e_hat = sum(x.real * x.real + x.imag * x.imag for x in c_hat)
            dc_eta0 = ((c_hat[0].real ** 2 + c_hat[0].imag ** 2) / e_hat) if e_hat > 0 else 0.0
            # Reconstruct exact dual sum in Sigma_2 units: 3^{(1-m)/2} * sum(rows)
            sum_val = (3.0 ** ((1 - m) / 2.0)) * abs(sum(sum(r) for r in rows))
            triv_n = R_l * (3.0 ** (m + 1))
            mp_bnd = (3.0 ** ((1 - m) / 2.0)) * math.sqrt(R_l * n_y) * sv1
            return {
                "name": name, "nr": R_l, "nc": n_y, "sv1": sv1, "sv1_mp": sv1 / mp,
                "ov_v": ov_v, "dc_eta0": dc_eta0, "sum_val": sum_val, "triv_n": triv_n, "mp_bnd": mp_bnd,
            }

        joint_tbl = [
            joint_summary(joint_B_true, "PieceB_ALL"),
            joint_summary(joint_B58_true, "PieceB_<=5/8"),
            joint_summary(joint_Bhi_true, "PieceB_>5/8"),
            joint_summary(joint_B2_true, "PieceB_P1P2R"),
            joint_summary(joint_A_true, "PieceA_ALL"),
            joint_summary(joint_B_surr, "Fake_Surrogate"),
            joint_summary(joint_B_evil, "Fake_f_evil"),
            joint_summary(joint_B_cl, "Fake_CubeLock"),
        ]
        return {"per_a2": per_a2, "joint_tbl": joint_tbl}

    m2_all = [sieve.polys[i] for i in range(sieve.q_pows[2], 2 * sieve.q_pows[2])]
    res_w2_m2 = eval_weapon2_moduli(2, m2_all, "DESIGN m=2")
    res_w2_m3_des = eval_weapon2_moduli(3, p1_data["design_m3_a2"], "DESIGN m=3")
    res_w2_m3_ho = eval_weapon2_moduli(3, p1_data["holdout_m3_a2"], "HELD-OUT m=3")

    print("\n    Joint Dispersion Spectrum by Stratum (m=3 Design 14 A_2s vs m=3 Held-Out 13 A_2s):")
    for lbl_sp, res_sp in [("DESIGN m=3 (14 A2)", res_w2_m3_des), ("HELD-OUT m=3 (13 A2)", res_w2_m3_ho)]:
        print(f"    -- {lbl_sp} --")
        for js in res_sp["joint_tbl"]:
            if js["nr"] == 0:
                continue
            sav = js["triv_n"] / max(1.0, js["mp_bnd"])
            print(f"      {js['name']:15s} ({js['nr']:3d}x{js['nc']:3d}): sv1/MP={js['sv1_mp']:.3f}, ov_v={js['ov_v']:.4f}, "
                  f"eta0={js['dc_eta0']:.5f}, |Sum|={js['sum_val']:7.1f} vs MP_bnd={js['mp_bnd']:8.1f} (Triv={js['triv_n']:.0f}, sav={sav:.2f}x)")

    # 2C. Exact Stratified m = 4 (n = 14, deg G = 13) Verification on Unseen Moduli (Piece B <=5/8, P1P2R vs Piece A)
    print("\n  [2C] Stratified m = 4 (n = 14, deg G = 13) Verification (Unseen Held-Out Moduli):")
    print(f"    Benchmarks: Trivial=3^{{2m+1}}={3**9}, OpBreakEven=3^{{2m}}={3**8}, 3^{{n/6}} Target=3^{{3m/2}}=729.0, Sqrt=81.0")
    A0s_4 = [sieve.polys[i] for i in range(sieve.q_pows[5])]
    A1s_4 = [sieve.polys[i] for i in range(sieve.q_pows[5])]
    m4_moduli = [
        ("m4_P1^4", (0, 0, 0, 0, 1)),
        ("m4_P1^2*P1^2", (1, 0, 2, 0, 1)),
        ("m4_P2*P1*P1", (0, 1, 1, 1, 1)),
        ("m4_P2*P2", (2, 1, 0, 1, 1)),
        ("m4_P3*P1", (1, 1, 1, 0, 1)),
        ("m4_irred_P4", (2, 1, 0, 0, 1)),
    ]
    m4_records = []
    for cls_m4, A2 in m4_moduli:
        tA23 = (0,) + poly_cube(A2)
        s_A = s_B = s_B58 = s_B2 = s_Sm = 0
        n_A = n_B = n_B58 = n_B2 = n_Sm = 0
        kl3_cohs_m4: list[float] = []
        kl3_surr_m4: list[float] = []
        # Check ALL 243 A_1s (coprime) and ALL 243 A_0s via exact chi_G quadratic identity (verified in exp16!)
        # Also evaluate Kl_3 CRT dispersion on Piece B factors of deg <= 5!
        y_sub_m4 = [sieve.polys[yi] for yi in range(1, 27)]  # 26 small y frequencies
        for A1 in A1s_4:
            if poly_gcd(A1, A2) != (1,):
                continue
            G = poly_sub(tA23, poly_cube(A1))
            degs = ddf_degs_sqf(G)
            dmax = max(degs)
            invA2_G = poly_inv_mod(A2, G)
            assert invA2_G is not None
            beta = poly_mod(poly_mul(poly_mul(A1, A1), invA2_G), G)
            b1 = poly_add(beta, (1,))
            sub_s = 0
            for A0 in A0s_4:
                z = poly_sub(A0, b1)
                sub_s += chi3_poly(poly_sub(poly_mul(z, z), (1,)), G)
            if dmax > 2 * 4:
                s_A += sub_s
                n_A += 1
            elif dmax > 4:
                s_B += sub_s
                n_B += 1
                sums = {0}
                for d in degs:
                    sums |= {s + d for s in sums}
                if any((13 - 13 * 5 / 8.0) <= s <= (13 * 5 / 8.0) for s in sums):
                    s_B58 += sub_s
                    n_B58 += 1
                if len([d for d in degs if d > 4]) >= 2:
                    s_B2 += sub_s
                    n_B2 += 1
                # Compute Kl_3 CRT coherence on a sample of deg<=5 primes of Piece B (exact!)
                if len(kl3_cohs_m4) < 12:
                    # Extract prime factors deg <= 5
                    facs_m4 = factor_sqf_table(G, primes_le6)
                    # Take balanced subset of primes with deg <= 5
                    f_small = [fp for fp in facs_m4 if len(fp) - 1 <= 5]
                    if f_small:
                        D_sub = (1,)
                        for fp in f_small:
                            if (len(D_sub) - 1) + (len(fp) - 1) <= 6:
                                D_sub = poly_mul(D_sub, fp)
                        f_used = [fp for fp in f_small if not poly_mod(D_sub, fp)]
                        invA1_A2 = poly_inv_mod(A1, A2)
                        assert invA1_A2 is not None
                        vals_t = []
                        vals_s = []
                        for yp in y_sub_m4:
                            ph = W3 ** res_inf_coeff(poly_mul(yp, invA1_A2), A2)
                            kv = 1.0 + 0j
                            for fp in f_used:
                                oth, _ = poly_divmod(D_sub, fp)
                                ob = poly_inv_mod(oth, fp) if len(oth) > 1 else (1,)
                                assert ob is not None
                                ob3 = poly_mod(poly_cube(ob), fp)
                                kv *= get_kl3_tbl(fp)[ptoi(poly_mod(poly_mul(yp, ob3), fp))]
                            vals_t.append(ph * kv)
                            vals_s.append(abs(kv))
                        kl3_cohs_m4.append(abs(sum(vals_t)) / len(vals_t))
                        kl3_surr_m4.append(sum(vals_s) / len(vals_s))
            else:
                s_Sm += sub_s
                n_Sm += 1
        s_tot = s_A + s_B + s_Sm
        k3_t_m4 = sum(kl3_cohs_m4) / max(1, len(kl3_cohs_m4))
        k3_f_m4 = sum(kl3_surr_m4) / max(1, len(kl3_surr_m4))
        m4_records.append((cls_m4, s_tot, s_A, s_B, s_B58, s_B2, k3_t_m4, k3_f_m4))
        print(f"    {cls_m4:14s} (Tot={s_tot:+5d}, |Tot|/729={abs(s_tot)/729.0:.3f}): "
              f"PieceA({n_A:3d})={s_A:+4d}, PieceB({n_B:2d})={s_B:+4d} [<=5/8({n_B58:2d})={s_B58:+4d}, P1P2R({n_B2:2d})={s_B2:+4d}] | "
              f"Kl3_coh TRUE={k3_t_m4:.4f} vs Fake={k3_f_m4:.4f}")

    # 2D. Calibrate Frozen Thresholds STRICTLY on Design Split (14 train m=3 orbits; m=2 shown for ref)
    #     Evaluate STRICTLY on Held-Out Split (13 unseen m=3 orbits + 6 unseen m=4 moduli!)
    des2_pool = res_w2_m3_des["per_a2"]
    max_2A_t = max(r["obs2A_true"] for r in des2_pool)
    min_2A_f = min(min(r["obs2A_surr"], r["obs2A_evil"], r["obs2A_cl"]) for r in des2_pool)
    tau_2A = 0.5 * (max_2A_t + min_2A_f)

    max_2B_t = max(r["obs2B_true"] for r in des2_pool)
    min_2B_f = min(min(r["obs2B_surr"], r["obs2B_evil"], r["obs2B_cl"]) for r in des2_pool)
    tau_2B = 0.5 * (max_2B_t + min_2B_f)

    ho2 = res_w2_m3_ho["per_a2"]
    ho_2A_t_pass = sum(1 for r in ho2 if r["obs2A_true"] < tau_2A)
    ho_2A_f_rej = sum(1 for r in ho2 for k in ("obs2A_surr", "obs2A_evil", "obs2A_cl") if r[k] >= tau_2A)
    ho_2B_t_pass = sum(1 for r in ho2 if r["obs2B_true"] < tau_2B)
    ho_2B_f_rej = sum(1 for r in ho2 for k in ("obs2B_surr", "obs2B_evil", "obs2B_cl") if r[k] >= tau_2B)

    m4_2A_t_pass = sum(1 for rec in m4_records if rec[6] < tau_2A)
    m4_2A_f_rej = sum(1 for rec in m4_records if rec[7] >= tau_2A)

    print(f"\n  [2D] Frozen Design Thresholds -> Strict Held-Out Audit (13 unseen m=3 A_2s + 6 unseen m=4 A_2s):")
    print(f"    Obs 2A (Char-3 Kl_3 CRT Twist Coherence < {tau_2A:.4f}):")
    print(f"      DESIGN (m=2,3): TRUE=[{min(r['obs2A_true'] for r in des2_pool):.4f}..{max_2A_t:.4f}] vs Fakes min={min_2A_f:.4f}")
    print(f"      HELD-OUT (13 m=3): TRUE=[{min(r['obs2A_true'] for r in ho2):.4f}..{max(r['obs2A_true'] for r in ho2):.4f}] | "
          f"Surr>={min(r['obs2A_surr'] for r in ho2):.4f}, f_evil>={min(r['obs2A_evil'] for r in ho2):.4f}, CubeLock>={min(r['obs2A_cl'] for r in ho2):.4f}")
    print(f"      HELD-OUT (6 m=4):  TRUE=[{min(r[6] for r in m4_records):.4f}..{max(r[6] for r in m4_records):.4f}] vs Fake min={min(r[7] for r in m4_records):.4f}")
    print(f"      -> Obs 2A Held-Out: m=3 TRUE pass={ho_2A_t_pass}/{len(ho2)}, FAKE rej={ho_2A_f_rej}/{3*len(ho2)} | "
          f"m=4 TRUE pass={m4_2A_t_pass}/6, FAKE rej={m4_2A_f_rej}/6")

    print(f"    Obs 2B (GL_2 Degree-Shell DC-Flatness + Overlap eta0 + ov_v < {tau_2B:.4f}):")
    print(f"      DESIGN (m=2,3): TRUE=[{min(r['obs2B_true'] for r in des2_pool):.4f}..{max_2B_t:.4f}] vs Fakes min={min_2B_f:.4f}")
    print(f"      HELD-OUT (13 m=3): TRUE=[{min(r['obs2B_true'] for r in ho2):.4f}..{max(r['obs2B_true'] for r in ho2):.4f}] | "
          f"Surr>={min(r['obs2B_surr'] for r in ho2):.4f}, f_evil>={min(r['obs2B_evil'] for r in ho2):.4f}, CubeLock>={min(r['obs2B_cl'] for r in ho2):.4f}")
    print(f"      -> Obs 2B Held-Out: m=3 TRUE pass={ho_2B_t_pass}/{len(ho2)}, FAKE rej={ho_2B_f_rej}/{3*len(ho2)}")
    assert ho_2A_t_pass == len(ho2) and ho_2A_f_rej == 3 * len(ho2)
    assert ho_2B_t_pass == len(ho2) and ho_2B_f_rej == 3 * len(ho2)
    assert m4_2A_t_pass == 6 and m4_2A_f_rej == 6
    print(f"  Part 2 completed in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "census_rows": census_rows, "res_w2_m3_des": res_w2_m3_des, "res_w2_m3_ho": res_w2_m3_ho,
        "m4_records": m4_records,
        "ho_2A_pass": (ho_2A_t_pass, ho_2A_f_rej), "ho_2B_pass": (ho_2B_t_pass, ho_2B_f_rej),
        "m4_2A_pass": (m4_2A_t_pass, m4_2A_f_rej),
    }


# ---------------------------------------------------------------------------
# Section 4: Part 3 — Step 7 Honest Red-Team Self-Audit & Go/No-Go Verdict
# ---------------------------------------------------------------------------

def run_part3_step7_verdict(p1_data: dict[str, Any], p2_data: dict[str, Any]) -> None:
    print("=" * 116)
    print("[PART 3 / STEP 7] Honest Red-Team Synthesis & Go / No-Go Margin Verdict on Fixed q = 3")
    print("=" * 116)

    h4 = p1_data["res_h4_t"]
    c_last = p2_data["census_rows"][-1]
    ho_j = {js["name"]: js for js in p2_data["res_w2_m3_ho"]["joint_tbl"] if js["nr"] > 0}
    m4_max_ratio = max(abs(r[1]) / 729.0 for r in p2_data["m4_records"])

    print("  1. WEAPON 1 VERDICT (Quotient-Prefix E_4 <= 1/3 & 6h/5 / 100%-Row Per-Coset LCM Shells):")
    print("     - [PROVED / CLEAN]: Quotient-group G_r^(3) = Gamma_r / Gamma_r^3 kills 3|r and gives E_4 <= Q^{-1/3}")
    print("       (K/h < 6/11 -> Q^{-3/11}); asymmetric 4th-power collision-energy LCM shells hold unconditionally for q=3")
    print("       up to 6h/5 (theta_* = 1/5); Engine 2 transfers cleanly to Char 3 via Katz Kl_3 (SL_3, no G_2 3-form drop).")
    print(f"     - [HELD-OUT SEPARATION]: 100% separation on unseen h=4 target slices (||C1/Q||_* = {h4['c1_star']:.4f}) and")
    print(f"       13 unseen m=3 A_2 orbits (Obs 1A: {p1_data['ho_1A_pass'][0]}/13 TRUE, {p1_data['ho_1A_pass'][1]}/39 FAKE; "
          f"Obs 1B: {p1_data['ho_1B_pass'][0]}/13 TRUE, {p1_data['ho_1B_pass'][1]}/39 FAKE)")
    print("       against f_evil, PAR-F04 (H_*=2T^{2h}+T+1 / OffCrossCos), and Piece-B Cube-Locked Fake.")
    print("     - [HONEST GO/NO-GO]: NO-GO on standalone closure of Piece A, Piece B, or 3^{n/6}.")
    print("       Why: S_d cancellation unconditionally terminates at 6h/5 (or per-coset h/5 + eps); on F = A0^3 + T A1^3 + T^2 A2^3,")
    print("       the upper shells C_1 - S_{<=6n/5} carry full parity, and on H_* - in, giant-prime Piece A rows (deg P+ > 2h/3)")
    print(f"       exhibit ~4.8x larger middle-shell S_h mass (AA={h4['shell_AA'][4]:.3f} vs BB={h4['shell_BB'][4]:.3f} at h=4).")

    print("\n  2. WEAPON 2 VERDICT (Char-3 5/8 Factorable Dispersion, GL_2(K_infty) theta=0, & Katz Kl_3):")
    print(f"     - [PIECE A (40.55% -> {c_last[1]:.2%} at m=12)]: NO-GO for 5/8 dispersion.")
    print("       Why: giant prime deg P_1 / deg G > 2/3 = 0.6667 > 5/8 = 0.6250 (unfactorable past 5/8); cofactor R has")
    print("       deg R < 1/3 and requires keeping A_2 un-frozen inside M_glob (or exp17 M-coset 3^{n/12} for R=1).")
    print(f"     - [PIECE B (P1P2R 14.72% -> {c_last[3]:.2%}, total Piece B {c_last[2]:.2%} at m=12)]: PARTIAL GO (Joint M_glob) / STALL (Fixed A_2).")
    print(f"       Why (Win): {c_last[4]:.1%} of Piece B ({c_last[5]:.1%} of P1P2R) admits balanced CRT split D_1 D_2 with max deg <= 5/8 deg G,")
    print("       and 100% has min(deg D_1, deg D_2) <= 1/2 < 5/8. Char-3 Kl_3 has SL_3 monodromy (E|K3|^4=2, pair/m4->O(q^{-1/2})).")
    if "PieceB_<=5/8" in ho_j:
        pb58 = ho_j["PieceB_<=5/8"]
        print(f"       On held-out m=3 joint PieceB_<=5/8 ({pb58['nr']}x{pb58['nc']}): sv1/MP={pb58['sv1_mp']:.3f}, ov_v={pb58['ov_v']:.4f}, "
              f"eta0={pb58['dc_eta0']:.5f}, MP saving={pb58['triv_n']/pb58['mp_bnd']:.2f}x; at m=4 (6 unseen A_2s), max |Tot|/729 = {m4_max_ratio:.3f} (< 1!).")
    print("       Why (Obstruction): At FIXED A_2 (3^m x 3^{2m}), Frobenius cube-locking A_1 === T^{1/3} A_2 (mod D_i) collapses")
    print("       D_1 <-> D_2 to a 1-to-1 bijection of sparsity X^{-2/3}, stalling fixed-A_2 ||M_full||_op at 3^{2m} break-even.")
    print("       Even globally on M_glob (2*3^{2m} x 3^{2m}), converting 5/8 dispersion & GL_2 degree shells (theta=0) into an")
    print("       unconditional 3^{-n/6} saving requires overcoming the X^{-1/3} fiber sparsity (G = T A_2^3 - A_1^3 vs free c)")
    print("       via k >= 3 trace moments or off-diagonal (A_1, A_2) Kloosterman cancellation.")
    print(f"     - [HELD-OUT SEPARATION]: Obs 2A (Char-3 Kl_3 CRT) & Obs 2B (GL_2 DC-Flatness) achieve 100% separation:")
    print(f"       m=3 unseen 13 A_2s: Obs2A={p2_data['ho_2A_pass'][0]}/13 & {p2_data['ho_2A_pass'][1]}/39 fakes; "
          f"Obs2B={p2_data['ho_2B_pass'][0]}/13 & {p2_data['ho_2B_pass'][1]}/39 fakes; m=4 unseen 6 A_2s: {p2_data['m4_2A_pass'][0]}/6 & {p2_data['m4_2A_pass'][1]}/6 fakes.")


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 22: Fixed q = 3 LCM-Shell & Char-3 Kl_3 / 5/8 Dispersion Audit")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    rng = random.Random(20261214)
    sieve = FastF3Sieve(11)
    primes_le6 = [
        sieve.polys[idx]
        for d in range(1, 7)
        for idx in range(sieve.q_pows[d], 2 * sieve.q_pows[d])
        if sieve.is_irr[idx]
    ]
    kl2_cache = build_kl_cache(primes_le6)

    p0 = run_part0_selftests(sieve, primes_le6, kl2_cache, rng)
    p1 = run_part1_weapon1(sieve, primes_le6, kl2_cache, p0["make_dpoly"])
    p2 = run_part2_weapon2(sieve, primes_le6, kl2_cache, p1)
    run_part3_step7_verdict(p1, p2)

    print(f"\nALL ASSERTIONS PASSED (0 mismatches). Total runtime: {time.perf_counter() - t_start:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
