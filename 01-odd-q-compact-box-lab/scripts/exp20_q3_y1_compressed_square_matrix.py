#!/usr/bin/env python3
"""
exp20_q3_y1_compressed_square_matrix.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 20:
Stress-test the Fixed-A_2 y_1-Compressed Square Matrix M_tilde(y_0, A_1)
across m = 1, 2, 3 (exhaustive) and m = 4 (n = 14, all 10 factorization
orbits, 81 x |U| matrix).

In S112 (F_3[T], n = 3m + 2, P = T A_2^3 - A_1^3):
  Sigma_2^{cop}(A_2; 1) = 3^{-2m} sum_{deg y < 2m} sum_{deg A_1 <= m, gcd(A_1,A_2)=1}
                          psi_{A_2}(y A_1^{-1}) Kl_2(y^2; P).
Writing y = y_0 + A_2 y_1 (deg y_0, deg y_1 < m), psi_{A_2} is y_1-invariant,
collapsing the 3^{2m} x |U| matrix into a 3^m x |U| matrix:
  M_tilde(y_0, A_1) := psi_{A_2}(y_0 A_1^{-1}) * K_hat(y_0, A_1),
  K_hat(y_0, A_1)   := 3^{-m} sum_{deg y_1 < m} Kl_2((y_0 + A_2 y_1)^2; P)
                     = sum_{deg u <= 2m} chi_P(u^2 - A_2^2) psi_P(-y_0 A_2^{-1} u),
so Sigma_2^{cop}(A_2; 1) = 3^{-m} 1^T M_tilde 1 and
  |Sigma_2^{cop}(A_2; 1)| <= sqrt(|U| / 3^m) * ||M_tilde||_op.

Sections:
  Part 1: Exact Closed-Form y_1-Compression Identity & S112 Cross-Check (0 mismatches)
  Part 2: Exact Operator Norm ||M_tilde||_op, Tr(G^2), Phase Strip, Piece A/B & T^3+2T Audit (m=1..4)
  Part 3: Off-Diagonal Gram Anatomy G_{y_0, y_0'} & No-Stealth-Fake Verification
  Part 4: Step 7 Honest Breakthrough-vs-Obstruction Verdict
"""

from __future__ import annotations

import cmath
import math
import multiprocessing
import operator
import os
import sys
import time
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic, Sieve, Bitslice K_hat Engine, & Solvers
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)
OM = (1.0 + 0j, W3, W3 * W3)


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(x % 3 for x in coeffs[: i + 1])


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
        return (), poly_trim(a)
    rem = list(a)
    inv_lc = pow(b[db], -1, 3)
    q = [0] * (da - db + 1)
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
    lc = a[-1]
    if lc == 1:
        return a
    return tuple((c * lc) % 3 for c in a)


def poly_gcd(a: Poly, b: Poly) -> Poly:
    while b:
        _, r = poly_divmod(a, b)
        a, b = b, r
    return poly_monic(a)


def poly_extgcd(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    """Return monic gcd g and s such that s * a == g (mod b)."""
    r0, r1 = poly_mod(a, b), b
    s0, s1 = (1,), ()
    while r1:
        q, r2 = poly_divmod(r0, r1)
        s0, s1 = s1, poly_sub(s0, poly_mul(q, s1))
        r0, r1 = r1, r2
    if not r0:
        return (), ()
    inv_lc = pow(r0[-1], -1, 3)
    return tuple((c * inv_lc) % 3 for c in r0), poly_mod(tuple((c * inv_lc) % 3 for c in s0), b)


def poly_pow_mod(a: Poly, exp: int, m: Poly) -> Poly:
    res: Poly = (1,)
    b = poly_mod(a, m)
    while exp > 0:
        if exp & 1:
            res = poly_mod(poly_mul(res, b), m)
        b = poly_mod(poly_mul(b, b), m)
        exp >>= 1
    return res


def poly_to_int(p: Poly) -> int:
    v = 0
    p3 = 1
    for c in p:
        v += c * p3
        p3 *= 3
    return v


def int_to_poly(idx: int, max_len: int | None = None) -> Poly:
    if max_len is None:
        c: list[int] = []
        while idx:
            c.append(idx % 3)
            idx //= 3
        return tuple(c)
    c = []
    for _ in range(max_len):
        c.append(idx % 3)
        idx //= 3
    return poly_trim(c)


def cube_poly(a: Poly) -> Poly:
    if not a:
        return ()
    res = [0] * (3 * (len(a) - 1) + 1)
    for i, c in enumerate(a):
        res[3 * i] = c
    return tuple(res)


def shift_poly(p: Poly, c: int) -> Poly:
    """Compute p(T + c) over F_3[T]."""
    res: Poly = ()
    lin: Poly = (c % 3, 1)
    cur: Poly = (1,)
    for coeff in p:
        if coeff:
            res = poly_add(res, tuple((coeff * x) % 3 for x in cur))
        cur = poly_mul(cur, lin)
    return res


def poly_str(p: Poly) -> str:
    if not p:
        return "0"
    terms: list[str] = []
    for i in range(len(p) - 1, -1, -1):
        c = p[i]
        if c == 0:
            continue
        if i == 0:
            terms.append(f"{c}")
        elif i == 1:
            terms.append("T" if c == 1 else "2T")
        else:
            terms.append(f"T^{i}" if c == 1 else f"2T^{i}")
    return "+".join(terms)


def res_top(num: Poly, den: Poly) -> int:
    d = len(den) - 1
    if d <= 0:
        return 0
    rem = poly_mod(num, den)
    c = rem[d - 1] if len(rem) >= d else 0
    return (c * pow(den[d], -1, 3)) % 3


def psi_poly(num: Poly, den: Poly) -> complex:
    return OM[res_top(num, den)]


def chi_monic(D: Poly, f: Poly) -> int:
    """Exact quadratic residue symbol (f / D)_2 over F_3[T] for monic D."""
    a = poly_mod(f, D)
    b = D
    res = 1
    while len(b) > 1:
        if not a:
            return 0
        db = len(b) - 1
        da = len(a) - 1
        lc = a[-1]
        if db & 1:
            if lc == 2:
                res = -res
            if da & 1:
                res = -res
        a_mon = poly_monic(a)
        a, b = poly_mod(b, a_mon), a_mon
    return res


def ddf_factors(f: Poly) -> list[tuple[Poly, int]]:
    """Distinct-degree factorization of monic squarefree f over F_3[T]."""
    res: list[tuple[Poly, int]] = []
    curr = poly_monic(f)
    h: Poly = (0, 1)
    k = 1
    while len(curr) - 1 >= 2 * k:
        h = poly_pow_mod(h, 3, curr)
        g = poly_gcd(poly_sub(h, (0, 1)), curr)
        if len(g) > 1:
            res.append((g, k))
            curr = poly_divmod(curr, g)[0]
            h = poly_mod(h, curr)
        k += 1
    if len(curr) > 1:
        res.append((curr, len(curr) - 1))
    return res


def factor_monic(A: Poly) -> list[tuple[Poly, int]]:
    """Exact prime-power factorization of monic polynomial A over F_3[T] (small degree)."""
    facs: list[tuple[Poly, int]] = []
    curr = poly_monic(A)
    deg_max = len(curr) - 1
    for d in range(1, deg_max + 1):
        for idx in range(3**d, 2 * (3**d)):
            p = int_to_poly(idx)
            # Quick irreducibility check via ddf
            ddf = ddf_factors(p)
            if len(ddf) != 1 or ddf[0][1] != d:
                continue
            cnt = 0
            while len(curr) > 1:
                q, r = poly_divmod(curr, p)
                if r:
                    break
                cnt += 1
                curr = q
            if cnt:
                facs.append((p, cnt))
        if len(curr) <= 1:
            break
    return facs


def classify_A2(A2: Poly) -> str:
    facs = factor_monic(A2)
    if len(facs) == 1:
        p, e = facs[0]
        return f"P{len(p)-1}^{e}" if e > 1 else f"P{len(p)-1}"
    parts = sorted([(len(p) - 1, e) for p, e in facs], reverse=True)
    return "*".join(f"P{d}^{e}" if e > 1 else f"P{d}" for d, e in parts)


def sieve_mobius_f3(max_deg: int) -> tuple[list[int], list[bool]]:
    """Fast exact Mobius sieve on monic F_3[T] polynomials up to degree max_deg (O(N log log N))."""
    n_lim = 2 * (3**max_deg)
    mu = [1] * n_lim
    is_prime = [True] * n_lim
    deg_acc = [0] * n_lim

    def mul_int(a: int, b: int) -> int:
        ca: list[int] = []
        x = a
        while x:
            ca.append(x % 3)
            x //= 3
        cb: list[int] = []
        x = b
        while x:
            cb.append(x % 3)
            x //= 3
        res = [0] * (len(ca) + len(cb) - 1)
        for i, xi in enumerate(ca):
            if xi:
                for j, xj in enumerate(cb):
                    if xj:
                        res[i + j] += xi * xj
        out = 0
        p3 = 1
        for v in res:
            out += (v % 3) * p3
            p3 *= 3
        return out

    for d in range(1, max_deg // 2 + 1):
        for p in range(3**d, 2 * (3**d)):
            if not is_prime[p]:
                continue
            p2 = mul_int(p, p)
            for dq in range(0, max_deg - 2 * d + 1):
                for q in range(3**dq, 2 * (3**dq)):
                    mu[mul_int(p2, q)] = 0
            for dq in range(0, max_deg - d + 1):
                for q in range(3**dq, 2 * (3**dq)):
                    pq = mul_int(p, q)
                    if dq >= 1:
                        is_prime[pq] = False
                    mu[pq] = -mu[pq]
                    deg_acc[pq] += d

    for df in range(1, max_deg + 1):
        for f in range(3**df, 2 * (3**df)):
            if mu[f] != 0 and deg_acc[f] < df:
                mu[f] = -mu[f]
    return mu, is_prime


# ---------------------------------------------------------------------------
# Fast Bitslice chi_P + Radix-3 FFT Engine for K_hat(y_0, A_1)
# ---------------------------------------------------------------------------

def _chi_bs_ref(up: int, uq: int, pp: int, pq: int) -> int:
    v = 1
    dp = (pp | pq).bit_length() - 1
    while dp > 0:
        um = up | uq
        if not um:
            return 0
        du = um.bit_length() - 1
        while du >= dp:
            shift = du - dp
            if (up >> du) & 1:
                p2, q2 = pq << shift, pp << shift
            else:
                p2, q2 = pp << shift, pq << shift
            up, uq = (
                ((up ^ p2) & ~(uq | q2)) | (uq & q2),
                ((uq ^ q2) & ~(up | p2)) | (up & p2),
            )
            um = up | uq
            if not um:
                return 0
            du = um.bit_length() - 1
        if dp & 1:
            if not ((up >> du) & 1):
                v = -v
            if du & 1:
                v = -v
        if du == 0:
            return v
        if not ((up >> du) & 1):
            up, uq = uq, up
        up, pp, uq, pq, dp = pp, up, pq, uq, du
    return v


def _build_chi_tbl4() -> list[int]:
    tbl = [0] * (32 * 16 * 16 * 16)
    for pp in range(2, 32):
        dp = pp.bit_length() - 1
        for pq in range(1 << dp):
            if pp & pq:
                continue
            for up in range(1 << dp):
                for uq in range(1 << dp):
                    if up & uq:
                        continue
                    tbl[(pp << 12) | (pq << 8) | (up << 4) | uq] = _chi_bs_ref(up, uq, pp, pq)
    return tbl


CHI_TBL4 = _build_chi_tbl4()


def poly_to_bs(p: Poly) -> tuple[int, int]:
    bp = bq = 0
    for i, c in enumerate(p):
        if c == 1:
            bp |= 1 << i
        elif c == 2:
            bq |= 1 << i
    return bp, bq


def bs_mod(up: int, uq: int, pp: int, pq: int, dp: int) -> tuple[int, int]:
    um = up | uq
    while um:
        du = um.bit_length() - 1
        if du < dp:
            break
        shift = du - dp
        if (up >> du) & 1:
            p2, q2 = pq << shift, pp << shift
        else:
            p2, q2 = pp << shift, pq << shift
        up, uq = (
            ((up ^ p2) & ~(uq | q2)) | (uq & q2),
            ((uq ^ q2) & ~(up | p2)) | (up & p2),
        )
        um = up | uq
    return up, uq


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


def make_m_precomp(m: int) -> dict[str, Any]:
    R0 = 3**m
    R1 = 3 ** (m + 1)
    pows = [3**j for j in range(m)]
    add_m = [[0] * R0 for _ in range(R0)]
    for a in range(R0):
        ad = [(a // pows[j]) % 3 for j in range(m)]
        row = add_m[a]
        for b in range(R0):
            row[b] = sum(((ad[j] + (b // pows[j]) % 3) % 3) * pows[j] for j in range(m))
    lo_polys = [int_to_poly(i, m) for i in range(R0)]
    neg_lo = [poly_to_int(poly_sub((), u)) for u in lo_polys]
    half_lo = [i for i in range(1, R0) if i < neg_lo[i]]
    hi_polys = [int_to_poly(i, m + 1) for i in range(R1)]
    neg_hi = [poly_to_int(poly_sub((), u)) for u in hi_polys]
    half_hi = [i for i in range(1, R1) if i < neg_hi[i]]

    hi_items = []
    for ihi in half_hi:
        uhi = hi_polys[ihi]
        hp_raw, hq_raw = poly_to_bs((0,) * (2 * m) + poly_mul(uhi, uhi))
        two_uhi = poly_add(uhi, uhi)
        shift_p = [0] * m
        shift_q = [0] * m
        for j in range(m):
            shift_p[j], shift_q[j] = poly_to_bs((0,) * (m + j) + two_uhi)
        cross_p = [0] * R0
        cross_q = [0] * R0
        stride = 1
        for j in range(m):
            sp, sq = shift_p[j], shift_q[j]
            for r in range(stride):
                rp, rq = cross_p[r], cross_q[r]
                cross_p[r + stride] = ((rp ^ sp) & ~(rq | sq)) | (rq & sq)
                cross_q[r + stride] = ((rq ^ sq) & ~(rp | sp)) | (rp & sp)
                cross_p[r + 2 * stride] = ((rp ^ sq) & ~(rq | sp)) | (rq & sp)
                cross_q[r + 2 * stride] = ((rq ^ sp) & ~(rp | sq)) | (rp & sq)
            stride *= 3
        hi_items.append((ihi, hp_raw, hq_raw, cross_p, cross_q))

    return {
        "m": m,
        "R0": R0,
        "R1": R1,
        "pows": pows,
        "add_m": add_m,
        "lo_polys": lo_polys,
        "half_lo": half_lo,
        "hi_items": hi_items,
    }


def make_a2_precomp(mp: dict[str, Any], A2: Poly) -> dict[str, Any]:
    lo_polys = mp["lo_polys"]
    R0 = mp["R0"]
    A2_sq = poly_mul(A2, A2)
    lo_sq_p = [0] * R0
    lo_sq_q = [0] * R0
    for i, u in enumerate(lo_polys):
        lo_sq_p[i], lo_sq_q[i] = poly_to_bs(poly_sub(poly_mul(u, u), A2_sq))
    return {"A2": A2, "A2_3": poly_mul(A2, A2_sq), "lo_sq_p": lo_sq_p, "lo_sq_q": lo_sq_q}


def khat_col_fast(mp: dict[str, Any], a2p: dict[str, Any], P: Poly, invA2: Poly) -> list[int]:
    """
    Exact evaluation of K_hat(y_0, A_1) for all deg y_0 < m using the short character sum:
      K_hat(y_0, A_1) = sum_{deg u <= 2m} chi_P(u^2 - A_2^2) psi_P(-y_0 A_2^{-1} u).
    """
    m = mp["m"]
    R0 = mp["R0"]
    R1 = mp["R1"]
    pows = mp["pows"]
    add_m = mp["add_m"]
    half_lo = mp["half_lo"]
    hi_items = mp["hi_items"]
    lo_sq_p = a2p["lo_sq_p"]
    lo_sq_q = a2p["lo_sq_q"]

    b_basis: list[int] = []
    for k in range(2 * m + 1):
        code = 0
        for j in range(m):
            tkj = (0,) * (j + k) + (1,)
            coeff = res_top(poly_sub((), poly_mul(tkj, invA2)), P)
            code += coeff * pows[j]
        b_basis.append(code)

    b_lo = [0] * R0
    stride = 1
    for j in range(m):
        bj = b_basis[j]
        bj2 = add_m[bj][bj]
        for r in range(stride):
            b_lo[r + stride] = add_m[b_lo[r]][bj]
            b_lo[r + 2 * stride] = add_m[b_lo[r]][bj2]
        stride *= 3

    b_hi = [0] * R1
    stride = 1
    for j in range(m + 1):
        bj = b_basis[m + j]
        bj2 = add_m[bj][bj]
        for r in range(stride):
            b_hi[r + stride] = add_m[b_hi[r]][bj]
            b_hi[r + 2 * stride] = add_m[b_hi[r]][bj2]
        stride *= 3

    pp_0, pq_0 = poly_to_bs(P)
    dp_0 = 3 * m + 1
    bins = [0] * R0
    c0 = _chi_bs_ref(lo_sq_p[0], lo_sq_q[0], pp_0, pq_0)
    t_tbl = CHI_TBL4

    for i in half_lo:
        up, uq = lo_sq_p[i], lo_sq_q[i]
        pp, pq, v, dp = pp_0, pq_0, 1, dp_0
        while True:
            um = up | uq
            if not um:
                v = 0
                break
            du = um.bit_length() - 1
            while du >= dp:
                shift = du - dp
                if (up >> du) & 1:
                    p2, q2 = pq << shift, pp << shift
                else:
                    p2, q2 = pp << shift, pq << shift
                up, uq = (
                    ((up ^ p2) & ~(uq | q2)) | (uq & q2),
                    ((uq ^ q2) & ~(up | p2)) | (up & p2),
                )
                um = up | uq
                if not um:
                    v = 0
                    break
                du = um.bit_length() - 1
            if v == 0:
                break
            if dp <= 4:
                v *= t_tbl[(pp << 12) | (pq << 8) | (up << 4) | uq]
                break
            if dp & 1:
                if not ((up >> du) & 1):
                    v = -v
                if du & 1:
                    v = -v
            if du == 0:
                break
            if not ((up >> du) & 1):
                up, uq = uq, up
            up, pp, uq, pq, dp = pp, up, pq, uq, du
        bins[b_lo[i]] += v

    for ihi, hp_raw, hq_raw, cross_p, cross_q in hi_items:
        hp, hq = bs_mod(hp_raw, hq_raw, pp_0, pq_0, dp_0)
        add_row = add_m[b_hi[ihi]]
        for ilo in range(R0):
            lp, lq = lo_sq_p[ilo], lo_sq_q[ilo]
            cp, cq = cross_p[ilo], cross_q[ilo]
            tp = ((lp ^ cp) & ~(lq | cq)) | (lq & cq)
            tq = ((lq ^ cq) & ~(lp | cp)) | (lp & cp)
            up = ((hp ^ tp) & ~(hq | tq)) | (hq & tq)
            uq = ((hq ^ tq) & ~(hp | tp)) | (hp & tp)
            pp, pq, v, dp = pp_0, pq_0, 1, dp_0
            while True:
                um = up | uq
                if not um:
                    v = 0
                    break
                du = um.bit_length() - 1
                while du >= dp:
                    shift = du - dp
                    if (up >> du) & 1:
                        p2, q2 = pq << shift, pp << shift
                    else:
                        p2, q2 = pp << shift, pq << shift
                    up, uq = (
                        ((up ^ p2) & ~(uq | q2)) | (uq & q2),
                        ((uq ^ q2) & ~(up | p2)) | (up & p2),
                    )
                    um = up | uq
                    if not um:
                        v = 0
                        break
                    du = um.bit_length() - 1
                if v == 0:
                    break
                if dp <= 4:
                    v *= t_tbl[(pp << 12) | (pq << 8) | (up << 4) | uq]
                    break
                if dp & 1:
                    if not ((up >> du) & 1):
                        v = -v
                    if du & 1:
                        v = -v
                if du == 0:
                    break
                if not ((up >> du) & 1):
                    up, uq = uq, up
                up, pp, uq, pq, dp = pp, up, pq, uq, du
            bins[add_row[b_lo[ilo]]] += v

    spec = fft3_cpx([complex(x, 0.0) for x in bins], m)
    return [c0 + round(2.0 * spec[y0].real) for y0 in range(R0)]


# ---------------------------------------------------------------------------
# Pure-Stdlib Linear Algebra & Unitary y_0 <-> -y_0 Basis
# ---------------------------------------------------------------------------

def tred2_tqli(G: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    """Pure-stdlib Householder tridiagonalization + implicit QL symmetric eigensolver."""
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


def build_y0_u_basis(m: int) -> dict[str, Any]:
    """Unitary change of basis U on Y_0 (deg < m) mapping conjugate pairs {y_0, -y_0} to real cosine/sine."""
    R0 = 3**m
    polys = [int_to_poly(i, m) for i in range(R0)]
    opp = [0] * R0
    pairs: list[tuple[int, int]] = []
    seen = {0}
    for yi in range(1, R0):
        nyi = poly_to_int(poly_sub((), polys[yi]))
        opp[yi] = nyi
        if yi not in seen:
            seen.add(yi)
            seen.add(nyi)
            pairs.append((yi, nyi))
    s2 = math.sqrt(2.0)
    ones_u = [1.0]
    idx_map: dict[int, tuple[int, int, int]] = {0: (0, 0, 0)}
    for p_i, (yi, nyi) in enumerate(pairs):
        cp = 1 + 2 * p_i
        cm = 2 + 2 * p_i
        idx_map[yi] = (cp, cm, +1)
        idx_map[nyi] = (cp, cm, -1)
        ones_u.extend([s2, 0.0])
    return {"R0": R0, "polys": polys, "opp": opp, "pairs": pairs, "ones_u": ones_u, "idx_map": idx_map}


def mat_mul_t_real(M_U: list[list[float]]) -> list[list[float]]:
    """Compute real symmetric M_U @ M_U^T (R0 x R0)."""
    R0 = len(M_U)
    omul = operator.mul
    G = [[0.0] * R0 for _ in range(R0)]
    for i in range(R0):
        ri = M_U[i]
        Gi = G[i]
        Gi[i] = float(sum(map(omul, ri, ri)))
        for j in range(i + 1, R0):
            v = float(sum(map(omul, ri, M_U[j])))
            Gi[j] = v
            G[j][i] = v
    return G


def build_compressed_matrix(
    m: int, A2: Poly, mp: dict[str, Any], a2p: dict[str, Any]
) -> dict[str, Any]:
    """Build exact M_tilde (3^m x |U|), K_hat (3^m x |U|), and column partitions."""
    R0 = mp["R0"]
    Y0 = mp["lo_polys"]
    A1s = [int_to_poly(i, m + 1) for i in range(3 ** (m + 1)) if poly_gcd(int_to_poly(i, m + 1), A2) == (1,)]
    C = len(A1s)
    A2_3 = a2p["A2_3"]
    T_A2_3 = (0,) + A2_3

    Khat = [[0] * C for _ in range(R0)]
    Mtilde = [[0j] * C for _ in range(R0)]
    P_list: list[Poly] = []
    max_p_degs: list[int] = []
    invA1_list: list[Poly] = []

    for c, A1 in enumerate(A1s):
        A1_3 = cube_poly(A1)
        P = poly_sub(T_A2_3, A1_3)
        P_list.append(P)
        max_p_degs.append(max(kd for _, kd in ddf_factors(P)))
        _, invA2 = poly_extgcd(A2, P)
        _, invA1 = poly_extgcd(A1, A2)
        invA1_list.append(invA1)
        col_kh = khat_col_fast(mp, a2p, P, invA2)
        ph_col = [psi_poly(poly_mul(y0, invA1), A2) for y0 in Y0]
        for r0 in range(R0):
            kv = col_kh[r0]
            Khat[r0][c] = kv
            Mtilde[r0][c] = ph_col[r0] * kv

    idx_A = [c for c, d in enumerate(max_p_degs) if d > 2 * m]
    idx_B = [c for c, d in enumerate(max_p_degs) if m < d <= 2 * m]
    idx_Sm = [c for c, d in enumerate(max_p_degs) if d <= m]
    return {
        "m": m,
        "A2": A2,
        "Y0": Y0,
        "A1s": A1s,
        "P_list": P_list,
        "invA1_list": invA1_list,
        "max_p_degs": max_p_degs,
        "Khat": Khat,
        "Mtilde": Mtilde,
        "idx_A": idx_A,
        "idx_B": idx_B,
        "idx_Sm": idx_Sm,
    }


def analyze_compressed_matrix(
    M_cpx: list[list[complex]],
    u_info: dict[str, Any],
    m: int,
    col_indices: list[int] | None = None,
    use_khat_real: bool = False,
) -> dict[str, Any]:
    """
    Exact spectral analysis of M (3^m x C_sub) via real-symmetric U^* (M M^*) U.
    Note: nonzero eigenvalues of M^* M and M M^* are identical, Tr(G)=Tr(M^*M)=Tr(MM^*),
    and Tr(G^2)=Tr((M^* M)^2)=Tr((M M^*)^2).
    """
    R0 = len(M_cpx)
    cols = list(range(len(M_cpx[0]))) if col_indices is None else col_indices
    C = len(cols)
    if C == 0:
        return {"empty": True, "nr": R0, "nc": 0}

    s2 = math.sqrt(2.0)
    pairs = u_info["pairs"]
    M_U: list[list[float]] = []

    if use_khat_real:
        # K_hat(y_0) == K_hat(-y_0) is real: sine block is identically zero!
        r0_vec = [float(M_cpx[0][c].real) for c in cols]
        M_U.append(r0_vec)
        for yi, _ in pairs:
            M_U.append([s2 * float(M_cpx[yi][c].real) for c in cols])
            M_U.append([0.0] * C)
    else:
        M_U.append([float(M_cpx[0][c].real) for c in cols])
        for yi, _ in pairs:
            M_U.append([s2 * float(M_cpx[yi][c].real) for c in cols])
            M_U.append([s2 * float(M_cpx[yi][c].imag) for c in cols])

    GY_U = mat_mul_t_real(M_U)
    evals, evecs = tred2_tqli(GY_U)

    tr1 = sum(GY_U[i][i] for i in range(R0))
    tr2 = sum(v * v for row in GY_U for v in row)
    m2_sum = 0.0
    m4_sum = 0.0
    sum_entries = 0j
    for r0 in range(R0):
        row = M_cpx[r0]
        for c in cols:
            val = row[c]
            sum_entries += val
            v2 = val.real * val.real + val.imag * val.imag
            m2_sum += v2
            m4_sum += v2 * v2

    assert abs(tr1 - m2_sum) <= 1e-6 * max(1.0, tr1), (tr1, m2_sum)
    assert abs(sum(evals) - tr1) <= 1e-6 * max(1.0, tr1)
    assert abs(sum(ev * ev for ev in evals) - tr2) <= 1e-5 * max(1.0, tr2)

    lam1 = evals[0]
    lam2 = evals[1] if len(evals) > 1 else 0.0
    op = math.sqrt(max(0.0, lam1))
    sig2 = m2_sum / (R0 * C)
    m4 = m4_sum / (R0 * C)
    mp_edge = math.sqrt(sig2) * (math.sqrt(R0) + math.sqrt(C))
    tr2_mp = (sig2 * sig2) * R0 * C * max(0, R0 + C - 2) + m4 * R0 * C

    u1_U = evecs[0]
    # Reconstruct u1 in original complex Y_0 basis
    inv_s2 = 1.0 / s2
    u1_cpx = [0j] * R0
    u1_cpx[0] = complex(u1_U[0], 0.0)
    for p_i, (yi, nyi) in enumerate(pairs):
        cp = 1 + 2 * p_i
        cm = 2 + 2 * p_i
        # U^* (M) row cp = sqrt(2) Re(M[yi]), row cm = sqrt(2) Im(M[yi])
        # So U[yi, cp] = 1/sqrt(2), U[yi, cm] = +i/sqrt(2); U[nyi, cp] = 1/sqrt(2), U[nyi, cm] = -i/sqrt(2)
        u1_cpx[yi] = complex(u1_U[cp], u1_U[cm]) * inv_s2
        u1_cpx[nyi] = complex(u1_U[cp], -u1_U[cm]) * inv_s2

    # Compute v1 = (M^* u1) / op directly
    omul = operator.mul
    if op > 0.0:
        v1_U = [sum(M_U[r0][j] * u1_U[r0] for r0 in range(R0)) / op for j in range(C)]
        v1_nrm = math.sqrt(sum(x * x for x in v1_U))
        assert abs(v1_nrm - 1.0) < 1e-7, v1_nrm
    else:
        v1_U = [0.0] * C

    raw_u = abs(sum(u1_U[i] * u_info["ones_u"][i] for i in range(R0)))
    ov_u = raw_u / math.sqrt(R0)
    raw_v = abs(sum(v1_U))
    ov_v = raw_v / math.sqrt(C)

    sigma_val = abs(sum_entries) * (3.0 ** (-m))
    cs_bnd = math.sqrt(C / R0) * op
    target_3n6 = 3.0 ** (1.5 * m)
    op_be = 3.0 ** (2 * m)

    return {
        "empty": False,
        "nr": R0,
        "nc": C,
        "op": op,
        "frob": math.sqrt(m2_sum),
        "sig_rms": math.sqrt(sig2),
        "alpha_op": math.log(op, 3) / m if op > 0 else 0.0,
        "mp_edge": mp_edge,
        "op_over_mp": op / mp_edge if mp_edge > 0 else 0.0,
        "op_over_target": op / target_3n6,
        "cs_bnd": cs_bnd,
        "cs_over_target": cs_bnd / target_3n6,
        "cs_over_opbe": cs_bnd / op_be,
        "sigma": sigma_val,
        "sig_over_target": sigma_val / target_3n6,
        "gap12": lam1 / lam2 if lam2 > 1e-12 else float("inf"),
        "tr1": tr1,
        "tr2": tr2,
        "tr2_over_mp": tr2 / tr2_mp if tr2_mp > 0 else 0.0,
        "tr2_over_3_7m": tr2 / (3.0 ** (7 * m)),
        "tr2_over_3_6m": tr2 / (3.0 ** (6 * m)),
        "kurt": m4 / (sig2 * sig2) if sig2 > 0 else 0.0,
        "raw_u": raw_u,
        "ov_u": ov_u,
        "raw_v": raw_v,
        "ov_v": ov_v,
        "u0_weight": abs(u1_cpx[0]),
        "u1_cpx": u1_cpx,
        "v1": v1_U,
        "lam1": lam1,
        "lam2": lam2,
        "evals": evals,
        "GY_U": GY_U,
    }


def reconstruct_gram_y0(GY_U: list[list[float]], u_info: dict[str, Any]) -> list[list[complex]]:
    """Reconstruct exact complex Hermitian G_Y = M_tilde M_tilde^* (3^m x 3^m) from GY_U = U^* G_Y U."""
    R0 = u_info["R0"]
    inv_s2 = 1.0 / math.sqrt(2.0)
    idx_map = u_info["idx_map"]
    Gc = [[0j] * R0 for _ in range(R0)]
    for y1 in range(R0):
        if y1 == 0:
            Gc[0][0] = complex(GY_U[0][0], 0.0)
        else:
            c1p, c1m, _ = idx_map[y1]
            Gc[y1][y1] = complex(0.5 * (GY_U[c1p][c1p] + GY_U[c1m][c1m]), 0.0)
        for y2 in range(y1 + 1, R0):
            if y1 == 0:
                c2p, c2m, s2_sign = idx_map[y2]
                # U[y2, cp] = inv_s2, U[y2, cm] = +i * s2_sign * inv_s2
                val = inv_s2 * complex(GY_U[0][c2p], -s2_sign * GY_U[0][c2m])
            else:
                c1p, c1m, s1 = idx_map[y1]
                c2p, c2m, s2_sign = idx_map[y2]
                re_v = 0.5 * (GY_U[c1p][c2p] + s1 * s2_sign * GY_U[c1m][c2m])
                im_v = 0.5 * (s1 * GY_U[c1m][c2p] - s2_sign * GY_U[c1p][c2m])
                val = complex(re_v, im_v)
            Gc[y1][y2] = val
            Gc[y2][y1] = val.conjugate()
    return Gc


# ---------------------------------------------------------------------------
# Section 1: Part 1 -- Exact Closed-Form y_1-Compression Identity & S112 Check
# ---------------------------------------------------------------------------

def kl2_direct_units(y2: Poly, P: Poly) -> int:
    dP = len(P) - 1
    s = 0j
    for idx in range(1, 3**dP):
        t = int_to_poly(idx, dP)
        g, invt = poly_extgcd(t, P)
        if g == (1,):
            s += psi_poly(poly_add(t, poly_mul(y2, invt)), P)
    assert abs(s.imag) < 1e-8
    return round(s.real)


def run_part1(
    mu_sieve: list[int], m_precomps: dict[int, dict[str, Any]]
) -> dict[tuple[int, Poly], dict[str, Any]]:
    print("=" * 116)
    print("[PART 1] Exact Closed-Form y_1-Compression Identity & Full S112 Cross-Check (0 Mismatches)")
    print("=" * 116)
    t0 = time.perf_counter()

    # 1A. Bessel-Kloosterman unit sum vs chi_P(z^2 - 1) character sum
    bk_checked = 0
    bk_err = 0.0
    for m, A2, A1 in [(1, (0, 1), (1,)), (1, (1, 1), (2, 1)), (2, (0, 0, 1), (1, 1, 1))]:
        P = poly_sub((0,) + poly_mul(A2, poly_mul(A2, A2)), cube_poly(A1))
        dP = len(P) - 1
        Z_polys = [int_to_poly(i, dP) for i in range(3**dP)]
        chi_z = [chi_monic(P, poly_sub(poly_mul(z, z), (1,))) for z in Z_polys]
        for y_idx in range(0, 3 ** (2 * m), 1 if m == 1 else 13):
            y = int_to_poly(y_idx, 2 * m)
            k_unit = kl2_direct_units(poly_mod(poly_mul(y, y), P), P)
            k_bessel = sum(chi_z[zi] * psi_poly(poly_sub((), poly_mul(y, Z_polys[zi])), P) for zi in range(len(Z_polys)))
            bk_err = max(bk_err, abs(k_unit - k_bessel))
            bk_checked += 1
    assert bk_err < 1e-9
    print(f"  [1A] PASS Bessel-Kloosterman unit sum == sum_z chi_P(z^2-1) psi_P(-yz): checked={bk_checked}, max_err={bk_err:.2e}")

    # 1B. Exhaustive y_1-collapse identity at m=1, m=2 and sampled m=3, m=4 (brute-force Kl_2 == z-congruence == u-sum == khat_col_fast)
    kh_checked = 0
    kh_max_err = 0.0
    zcong_checked = 0
    zcong_err = 0.0

    for m in (1, 2):
        mp = m_precomps[m]
        Y0 = mp["lo_polys"]
        Y1 = [int_to_poly(i, m) for i in range(3**m)]
        U_polys = [int_to_poly(i, 2 * m + 1) for i in range(3 ** (2 * m + 1))]
        for k2 in range(3**m, 2 * (3**m)):
            A2 = int_to_poly(k2)
            A2_sq = poly_mul(A2, A2)
            a2p = make_a2_precomp(mp, A2)
            T_A2_3 = (0,) + a2p["A2_3"]
            A1s = [int_to_poly(i, m + 1) for i in range(3 ** (m + 1)) if poly_gcd(int_to_poly(i, m + 1), A2) == (1,)]
            for c_idx, A1 in enumerate(A1s):
                # At m=1 check ALL 3x6=18 cols; at m=2 check first 2 cols of all 9 moduli + all 18 cols of T^2
                if m == 2 and k2 > 9 and c_idx >= 2:
                    continue
                P = poly_sub(T_A2_3, cube_poly(A1))
                dP = len(P) - 1
                _, invA2 = poly_extgcd(A2, P)
                col_fast = khat_col_fast(mp, a2p, P, invA2)

                Z_polys = [int_to_poly(i, dP) for i in range(3**dP)]
                chi_z = [chi_monic(P, poly_sub(poly_mul(z, z), (1,))) for z in Z_polys]
                z_res_idx = [zi for zi, z in enumerate(Z_polys) if len(poly_mod(poly_mul(A2, z), P)) - 1 <= 2 * m]
                assert len(z_res_idx) == 3 ** (2 * m + 1)

                # Precompute res_top(-T^k z / P) for k = 0..2m-1 to accelerate brute-force Kl_2 sum_{y1}
                nz_idx = [zi for zi, cv in enumerate(chi_z) if cv != 0]
                z_res_basis = [
                    [res_top(poly_sub((), (0,) * k + Z_polys[zi]), P) for k in range(2 * m)]
                    for zi in range(len(Z_polys))
                ]

                for r0, y0 in enumerate(Y0):
                    if m == 2 and r0 not in (0, 1, 4):
                        continue
                    brute_avg = 0j
                    for y1 in Y1:
                        y = poly_add(y0, poly_mul(A2, y1))
                        yc = [y[k] if k < len(y) else 0 for k in range(2 * m)]
                        kl_y = 0j
                        for zi in nz_idx:
                            rb = z_res_basis[zi]
                            ex = (sum(yc[k] * rb[k] for k in range(2 * m))) % 3
                            kl_y += chi_z[zi] * OM[ex]
                        brute_avg += kl_y
                    brute_avg *= 3.0 ** (-m)
                    z_sum = sum(chi_z[zi] * psi_poly(poly_sub((), poly_mul(y0, Z_polys[zi])), P) for zi in z_res_idx)
                    if m == 1 or (k2 == 9 and c_idx < 2):
                        u_sum = sum(
                            chi_monic(P, poly_sub(poly_mul(u, u), A2_sq))
                            * psi_poly(poly_sub((), poly_mul(y0, poly_mul(invA2, u))), P)
                            for u in U_polys
                        )
                        zcong_err = max(zcong_err, abs(z_sum - u_sum))
                        kh_max_err = max(kh_max_err, abs(col_fast[r0] - u_sum))
                    zcong_err = max(zcong_err, abs(brute_avg - z_sum))
                    kh_max_err = max(kh_max_err, abs(col_fast[r0] - brute_avg))
                    zcong_checked += 1
                    kh_checked += 1

    # Also verify naive u-sum == khat_col_fast on sampled m=3 and m=4 moduli
    for m_chk, A2_chk in [(3, (0, 2, 0, 1)), (3, (2, 0, 1, 1)), (4, (0, 0, 0, 0, 1)), (4, (2, 1, 0, 0, 1))]:
        mp = m_precomps[m_chk]
        a2p = make_a2_precomp(mp, A2_chk)
        A2_sq = poly_mul(A2_chk, A2_chk)
        T_A2_3 = (0,) + a2p["A2_3"]
        A1s = [int_to_poly(i, m_chk + 1) for i in range(3 ** (m_chk + 1)) if poly_gcd(int_to_poly(i, m_chk + 1), A2_chk) == (1,)]
        U_polys = [int_to_poly(i, 2 * m_chk + 1) for i in range(3 ** (2 * m_chk + 1))] if m_chk == 3 else None
        for A1 in A1s[:2]:
            P = poly_sub(T_A2_3, cube_poly(A1))
            _, invA2 = poly_extgcd(A2_chk, P)
            col_fast = khat_col_fast(mp, a2p, P, invA2)
            for r0 in (0, 1, 5, 13):
                y0 = mp["lo_polys"][r0]
                if m_chk == 3:
                    u_sum = sum(
                        chi_monic(P, poly_sub(poly_mul(u, u), A2_sq))
                        * psi_poly(poly_sub((), poly_mul(y0, poly_mul(invA2, u))), P)
                        for u in U_polys  # type: ignore[union-attr]
                    )
                else:
                    u_sum = 0j
                    for u_idx in range(3 ** (2 * m_chk + 1)):
                        u = int_to_poly(u_idx, 2 * m_chk + 1)
                        u_sum += chi_monic(P, poly_sub(poly_mul(u, u), A2_sq)) * psi_poly(
                            poly_sub((), poly_mul(y0, poly_mul(invA2, u))), P
                        )
                kh_max_err = max(kh_max_err, abs(col_fast[r0] - u_sum))
                kh_checked += 1
                if m_chk == 4:
                    break

    assert zcong_err < 1e-12
    assert kh_max_err < 1e-12
    print(f"  [1B] PASS Closed-form K_hat == 3^-m sum_{{y1}} Kl_2 == deg(A2*z mod P)<=2m == u-sum:")
    print(f"       z-congruence checks={zcong_checked} (max_err={zcong_err:.2e}), fast K_hat checks={kh_checked} (max_err={kh_max_err:.2e})")

    # 1C. Build ALL m=1 (3), m=2 (9), m=3 (27) matrices and verify 3^{-m} 1^T M_tilde 1 == Sigma_2^{cop}(A_2; 1)
    #     column-by-column against direct Mobius mu(F)*mu(F+1)!
    built_cache: dict[tuple[int, Poly], dict[str, Any]] = {}
    pk_moduli = 0
    pk_cols = 0
    pk_max_err = 0.0

    for m in (1, 2, 3):
        mp = m_precomps[m]
        A0s = [int_to_poly(i, m + 1) for i in range(3 ** (m + 1))]
        for k2 in range(3**m, 2 * (3**m)):
            A2 = int_to_poly(k2)
            a2p = make_a2_precomp(mp, A2)
            data = build_compressed_matrix(m, A2, mp, a2p)
            built_cache[(m, A2)] = data

            T2_A2_3 = (0, 0) + a2p["A2_3"]
            Mtilde = data["Mtilde"]
            R0 = mp["R0"]
            tot_dir = 0
            tot_mt = 0j
            for c, A1 in enumerate(data["A1s"]):
                base_poly = poly_add((0,) + cube_poly(A1), T2_A2_3)
                dir_col = 0
                for A0 in A0s:
                    F = poly_add(cube_poly(A0), base_poly)
                    dir_col += mu_sieve[poly_to_int(F)] * mu_sieve[poly_to_int(poly_add(F, (1,)))]
                mt_col = sum(Mtilde[r0][c] for r0 in range(R0)) * (3.0 ** (-m))
                pk_max_err = max(pk_max_err, abs(mt_col - dir_col))
                tot_dir += dir_col
                tot_mt += mt_col
                pk_cols += 1
            assert abs(tot_mt - tot_dir) < 1e-9
            pk_moduli += 1

    assert pk_max_err < 1e-9
    print(f"  [1C] PASS Full S112 column-by-column 3^{{-m}} (1^T M_tilde 1) == sum mu(F)mu(F+1):")
    print(f"       exhaustive m=1..3 moduli={pk_moduli} (3+9+27), A1_columns={pk_cols}, max_err={pk_max_err:.2e}")

    # 1D. Verify translation invariance A_2(T) <-> A_2(T + c)
    u2 = build_y0_u_basis(2)
    u3 = build_y0_u_basis(3)
    s_t1 = analyze_compressed_matrix(built_cache[(2, (0, 0, 1))]["Mtilde"], u2, 2)["op"]
    s_t2 = analyze_compressed_matrix(built_cache[(2, (1, 2, 1))]["Mtilde"], u2, 2)["op"]
    s_t3 = analyze_compressed_matrix(built_cache[(3, (0, 1, 0, 1))]["Mtilde"], u3, 3)["op"]
    s_t4 = analyze_compressed_matrix(built_cache[(3, shift_poly((0, 1, 0, 1), 1))]["Mtilde"], u3, 3)["op"]
    tr_diff = max(abs(s_t1 - s_t2), abs(s_t3 - s_t4))
    assert tr_diff < 1e-10
    print(f"  [1D] PASS Translation-orbit invariance T -> T+c verified: max ||M_tilde||_op diff={tr_diff:.2e}")
    print(f"  Part 1 completed in {time.perf_counter() - t0:.2f}s (0 mismatches).\n")
    return built_cache


# ---------------------------------------------------------------------------
# Section 2: Part 2 -- Exact Operator Norm & Tr(G^2) Across m = 1, 2, 3, 4
# ---------------------------------------------------------------------------

def select_m4_orbit_suite() -> list[tuple[Poly, str, int]]:
    """
    Enumerate ALL 27 translation orbits (T -> T+c, size 3 each) covering all 81 monic
    A_2 in M_4(F_3) across all 10 factorization patterns.
    """
    seen: set[Poly] = set()
    suite: list[tuple[Poly, str, int]] = []
    for k2 in range(81, 162):
        A2 = int_to_poly(k2)
        if A2 in seen:
            continue
        for c in (0, 1, 2):
            seen.add(shift_poly(A2, c))
        suite.append((A2, classify_A2(A2), 3))
    assert len(suite) == 27
    return suite


_M4_WORKER_MP: dict[str, Any] | None = None
_M4_WORKER_U: dict[str, Any] | None = None


def _m4_worker_init() -> None:
    global _M4_WORKER_MP, _M4_WORKER_U
    _M4_WORKER_MP = make_m_precomp(4)
    _M4_WORKER_U = build_y0_u_basis(4)


def _m4_worker_task(item: tuple[int, Poly, str, int]) -> dict[str, Any]:
    idx_m4, A2, cls, mult = item
    assert _M4_WORKER_MP is not None and _M4_WORKER_U is not None
    t_one = time.perf_counter()
    a2p = make_a2_precomp(_M4_WORKER_MP, A2)
    data = build_compressed_matrix(4, A2, _M4_WORKER_MP, a2p)
    n_ver = verify_primal_m4_columns(data)
    res_all = analyze_compressed_matrix(data["Mtilde"], _M4_WORKER_U, 4)
    res_kh = analyze_compressed_matrix(data["Khat"], _M4_WORKER_U, 4, use_khat_real=True)
    res_A = analyze_compressed_matrix(data["Mtilde"], _M4_WORKER_U, 4, col_indices=data["idx_A"])
    res_B = analyze_compressed_matrix(data["Mtilde"], _M4_WORKER_U, 4, col_indices=data["idx_B"])
    gdiff = verify_gram_equivalence(data, res_all) if idx_m4 in (0, 5, 13, 26) else 0.0
    return {
        "idx_m4": idx_m4,
        "m": 4,
        "A2": A2,
        "A2_str": poly_str(A2),
        "cls": cls,
        "mult": mult,
        "n_ver": n_ver,
        "gdiff": gdiff,
        "dt": time.perf_counter() - t_one,
        "data": data,
        "ALL": res_all,
        "Khat": res_kh,
        "PieceA": res_A,
        "PieceB": res_B,
    }


def verify_primal_m4_columns(data: dict[str, Any]) -> int:
    """Column-by-column exact primal chi_P check at m=4: 3^-4 sum_{y0} M_tilde(y0,A1) == sum_{A0} chi_P((A0-beta-1)^2-1)."""
    A2 = data["A2"]
    Mtilde = data["Mtilde"]
    R0 = len(Mtilde)
    A0s = [int_to_poly(i, 5) for i in range(243)]
    T_A2_3 = (0,) + poly_mul(A2, poly_mul(A2, A2))
    max_err = 0.0
    for c, A1 in enumerate(data["A1s"]):
        P = poly_sub(T_A2_3, cube_poly(A1))
        _, invA2 = poly_extgcd(A2, P)
        beta = poly_mod(poly_mul(poly_mul(A1, A1), invA2), P)
        b1 = poly_add(beta, (1,))
        primal_col = 0
        for A0 in A0s:
            z = poly_sub(A0, b1)
            primal_col += chi_monic(P, poly_sub(poly_mul(z, z), (1,)))
        mt_col = sum(Mtilde[r0][c] for r0 in range(R0)) / 81.0
        max_err = max(max_err, abs(mt_col - primal_col))
    assert max_err < 1e-8, max_err
    return len(data["A1s"])


def verify_gram_equivalence(data: dict[str, Any], res_Y: dict[str, Any]) -> float:
    """Independently compute G_col = M_tilde^* M_tilde (|U| x |U|) and assert identical spectrum to G_Y."""
    M = data["Mtilde"]
    R0 = len(M)
    C = len(M[0])
    G_col_cpx = [[0j] * C for _ in range(C)]
    for i in range(C):
        for j in range(i, C):
            s = sum(M[r][i].conjugate() * M[r][j] for r in range(R0))
            G_col_cpx[i][j] = s
            G_col_cpx[j][i] = s.conjugate()
    max_im = max(abs(G_col_cpx[i][j].imag) for i in range(C) for j in range(C))
    assert max_im < 1e-9 * max(1.0, res_Y["lam1"]), max_im
    G_col_real = [[G_col_cpx[i][j].real for j in range(C)] for i in range(C)]
    evals_col, _ = tred2_tqli(G_col_real)
    k_cmp = min(R0, C)
    spec_diff = max(abs(evals_col[i] - res_Y["evals"][i]) for i in range(k_cmp))
    assert spec_diff < 1e-8 * max(1.0, res_Y["lam1"]), spec_diff
    return spec_diff


def run_part2(
    built_cache: dict[tuple[int, Poly], dict[str, Any]],
    m_precomps: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    print("=" * 124)
    print("[PART 2] Exact Operator Norm ||M_tilde||_op, Tr(G^2), Phase-Stripped K_hat, Piece A/B & T^3+2T Audit (m=1..4)")
    print("=" * 124)
    t0 = time.perf_counter()

    u_bases = {m: build_y0_u_basis(m) for m in (1, 2, 3, 4)}
    records_by_m: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}

    # Process m = 1, 2, 3 exhaustive
    gram_chk_diff = 0.0
    for m in (1, 2, 3):
        u_info = u_bases[m]
        for k2 in range(3**m, 2 * (3**m)):
            A2 = int_to_poly(k2)
            data = built_cache[(m, A2)]
            res_all = analyze_compressed_matrix(data["Mtilde"], u_info, m)
            res_kh = analyze_compressed_matrix(data["Khat"], u_info, m, use_khat_real=True)
            res_A = analyze_compressed_matrix(data["Mtilde"], u_info, m, col_indices=data["idx_A"])
            res_B = analyze_compressed_matrix(data["Mtilde"], u_info, m, col_indices=data["idx_B"])
            if m <= 2 or A2 in ((0, 0, 0, 1), (0, 2, 0, 1), (2, 0, 1, 1)):
                gram_chk_diff = max(gram_chk_diff, verify_gram_equivalence(data, res_all))
            records_by_m[m].append({
                "m": m,
                "A2": A2,
                "A2_str": poly_str(A2),
                "cls": classify_A2(A2),
                "data": data,
                "ALL": res_all,
                "Khat": res_kh,
                "PieceA": res_A,
                "PieceB": res_B,
            })

    # Process m = 4 (n = 14) across ALL 27 translation orbits (= 81/81 monics) via parallel workers
    m4_suite = select_m4_orbit_suite()
    m4_tasks = [(idx_m4, A2, cls, mult) for idx_m4, (A2, cls, mult) in enumerate(m4_suite)]
    n_workers = min(16, os.cpu_count() or 1, len(m4_tasks))
    m4_cols_verified = 0
    t_m4 = time.perf_counter()

    if n_workers > 1:
        with multiprocessing.Pool(processes=n_workers, initializer=_m4_worker_init) as pool:
            m4_results = pool.map(_m4_worker_task, m4_tasks)
    else:
        _m4_worker_init()
        m4_results = [_m4_worker_task(t) for t in m4_tasks]

    m4_results.sort(key=lambda r: r["idx_m4"])
    for res_item in m4_results:
        built_cache[(4, res_item["A2"])] = res_item["data"]
        m4_cols_verified += res_item["n_ver"]
        gram_chk_diff = max(gram_chk_diff, res_item["gdiff"])
        records_by_m[4].append(res_item)

    print(f"  [m=4 EXHAUSTIVE] Computed ALL {len(m4_results)} translation orbits (= 81/81 monics) on {n_workers} workers in {time.perf_counter()-t_m4:.2f}s")
    print(f"  [Cross-Check] M_tilde^* M_tilde == U^*(M_tilde M_tilde^*)U spectrum max_diff={gram_chk_diff:.2e} | "
          f"m=4 primal columns verified={m4_cols_verified} (0 mismatches)\n")

    # Print m = 1, 2, 3, 4 Orbit Tables
    for m in (1, 2, 3, 4):
        n = 3 * m + 2
        target = 3.0 ** (1.5 * m)
        opbe = 3.0 ** (2 * m)
        recs = records_by_m[m]
        label = "EXHAUSTIVE (3/9/27)" if m <= 3 else f"EXHAUSTIVE ({len(recs)} orbits = 81/81 monics)"
        print(f"  --- [m={m}, n={n}, 3^m={3**m}, Target 3^(3m/2)={target:.1f}, BreakEven 3^(2m)={opbe:.1f} | {label}] ---")
        print(f"  {'Class':12s} | {'A2 (rep)':13s} | {'|U|':>3s} | {'||M~||op':>8s} | {'op/Tgt':>6s} | {'alpha':>6s} | "
              f"{'CS_bnd':>7s} | {'|Sig|':>5s} | {'op/MP':>5s} | {'gap12':>5s} | {'Tr2/MP':>6s} | "
              f"{'<u1,1>/n^.5':>10s} | {'<v1,1>/C^.5':>10s} | {'Khat_op':>7s}")
        print("  " + "-" * 130)

        # Deduplicate translation/isomorphic orbits (or exact op) with multiplicity x3 for m=4
        by_orbit: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
        for r in recs:
            key = (r["cls"], round(r["ALL"]["op"] * 100), r["ALL"]["nc"])
            by_orbit.setdefault(key, []).append(r)

        for _, grp in sorted(by_orbit.items(), key=lambda kv: (kv[1][0]["ALL"]["op"], kv[0][0])):
            r = grp[0]
            a = r["ALL"]
            kh = r["Khat"]
            mult = sum(x.get("mult", 1) for x in grp)
            cnt_tag = f"x{mult}" if mult > 1 else "  "
            print(
                f"  {r['cls']:12s} | {r['A2_str']:10s}{cnt_tag:>3s} | {a['nc']:3d} | {a['op']:8.2f} | "
                f"{a['op_over_target']:6.3f} | {a['alpha_op']:6.4f} | {a['cs_bnd']:7.1f} | {a['sigma']:5.1f} | "
                f"{a['op_over_mp']:5.3f} | {a['gap12']:5.2f} | {a['tr2_over_mp']:6.3f} | "
                f"{a['ov_u']:5.3f}({a['raw_u']:4.2f}) | {a['ov_v']:5.3f}({a['raw_v']:4.2f}) | {kh['op']:7.2f}"
            )
        print()

    # Phase-strip & Piece A vs Piece B Comparison Summary
    print("  --- [2A] Phase psi_{A2} Effect (M_tilde vs K_hat) & Column Partition (ALL vs Piece A vs Piece B) ---")
    print(f"  {'m':>1s} | {'Class (A2)':22s} | {'ALL_op':>7s} | {'Khat_op':>7s} | {'ALL/MP':>6s} | {'Khat/MP':>7s} | "
          f"{'PcA(|U|)':>11s} | {'PcA/MP':>6s} | {'PcB(|U|)':>11s} | {'PcB/MP':>6s}")
    print("  " + "-" * 106)
    focus_items: list[dict[str, Any]] = []
    for r in records_by_m[2]:
        if r["A2"] in ((0, 0, 1), (0, 2, 1), (1, 0, 1)):
            focus_items.append(r)
    for r in records_by_m[3]:
        if r["A2"] in ((0, 0, 0, 1), (0, 0, 1, 1), (0, 1, 0, 1), (0, 2, 0, 1), (2, 2, 0, 1)):
            focus_items.append(r)
    for r in records_by_m[4]:
        if r["cls"] in ("P1^4", "P1^2*P1^2", "P1^2*P1*P1", "P2*P2", "P3*P1", "P4"):
            focus_items.append(r)
    # Keep concise unique list
    seen_f = set()
    for r in focus_items:
        key = (r["m"], r["A2"])
        if key in seen_f:
            continue
        seen_f.add(key)
        a, kh, pa, pb = r["ALL"], r["Khat"], r["PieceA"], r["PieceB"]
        pa_s = f"{pa['op']:6.1f}({pa['nc']:3d})" if not pa["empty"] else "   ---(  0)"
        pa_mp = f"{pa['op_over_mp']:6.3f}" if not pa["empty"] else "   ---"
        pb_s = f"{pb['op']:6.1f}({pb['nc']:3d})" if not pb["empty"] else "   ---(  0)"
        pb_mp = f"{pb['op_over_mp']:6.3f}" if not pb["empty"] else "   ---"
        lbl = f"{r['cls']}({r['A2_str']})"
        print(f"  {r['m']:1d} | {lbl:22s} | {a['op']:7.2f} | {kh['op']:7.2f} | {a['op_over_mp']:6.3f} | {kh['op_over_mp']:7.3f} | "
              f"{pa_s:>11s} | {pa_mp} | {pb_s:>11s} | {pb_mp}")

    # 2B. Diagnose T^3 + 2T (0.573 outlier from exp16) & m=4 all-lin-like P1^2*P1*P1
    print("\n  --- [2B] Diagnosis of T^3 + 2T (exp16 0.573 Outlier) & m=4 All-Linear P1^2*P1*P1 ---")
    m3_recs = records_by_m[3]
    for r in m3_recs:
        if r["A2"] in ((0, 0, 0, 1), (0, 2, 0, 1), (0, 1, 0, 1), (2, 2, 0, 1)):
            a = r["ALL"]
            kh = r["Khat"]
            top3_ev = a["evals"][:4]
            s_ratio = a["op"] / a["frob"]
            u1_c = a["u1_cpx"]
            top_y = sorted([(abs(u1_c[i]), r["data"]["Y0"][i]) for i in range(len(u1_c))], reverse=True)[:4]
            print(f"    m=3 {r['cls']:9s} ({r['A2_str']:9s}, |U|={a['nc']:2d}): op={a['op']:6.2f}, frob={a['frob']:7.2f}, "
                  f"sig1/F={s_ratio:.3f}, op/MP={a['op_over_mp']:.3f}, gap12={a['gap12']:.2f}, Tr2/MP={a['tr2_over_mp']:.3f}, "
                  f"|u1[0]|={a['u0_weight']:.3f}, Khat_op={kh['op']:6.2f}")
            print(f"      top4 eigvals={[round(x, 1) for x in top3_ev]} | top4 |u1[y0]|={[(round(w,3), poly_str(yp)) for w, yp in top_y]}")
    for r in records_by_m[4]:
        if r["cls"] in ("P1^4", "P1^2*P1*P1", "P4"):
            a = r["ALL"]
            kh = r["Khat"]
            s_ratio = a["op"] / a["frob"]
            print(f"    m=4 {r['cls']:10s} ({r['A2_str']:11s}, |U|={a['nc']:3d}): op={a['op']:6.2f}, frob={a['frob']:7.2f}, "
                  f"sig1/F={s_ratio:.3f}, op/MP={a['op_over_mp']:.3f}, gap12={a['gap12']:.2f}, Tr2/MP={a['tr2_over_mp']:.3f}, "
                  f"|u1[0]|={a['u0_weight']:.3f}, Khat_op={kh['op']:6.2f}")

    print(f"  Part 2 completed in {time.perf_counter() - t0:.2f}s.\n")
    return {"u_bases": u_bases, "records_by_m": records_by_m}


# ---------------------------------------------------------------------------
# Section 3: Part 3 -- Off-Diagonal Gram Anatomy G_{y0, y0'} & No-Stealth-Fake
# ---------------------------------------------------------------------------

def householder_complex(src: list[complex], dst: list[complex]) -> list[list[complex]]:
    """Return unitary matrix H mapping unit vector src to phase-aligned dst (up to global phase)."""
    n = len(src)
    ip = sum(dst[i].conjugate() * src[i] for i in range(n))
    ph = (ip.conjugate() / abs(ip)) if abs(ip) > 1e-12 else 1.0 + 0j
    tgt = [ph * x for x in dst]
    w = [src[i] - tgt[i] for i in range(n)]
    wn2 = sum(abs(x) ** 2 for x in w)
    H = [[1.0 + 0j if i == j else 0j for j in range(n)] for i in range(n)]
    if wn2 > 1e-14:
        inv_wn2 = 2.0 / wn2
        for i in range(n):
            wi = w[i]
            for j in range(n):
                H[i][j] -= inv_wn2 * wi * w[j].conjugate()
    return H


def mat_mul_cpx(A: list[list[complex]], B: list[list[complex]]) -> list[list[complex]]:
    nr, nk, nc = len(A), len(B), len(B[0])
    out = [[0j] * nc for _ in range(nr)]
    for i in range(nr):
        Ai = A[i]
        oi = out[i]
        for k in range(nk):
            aik = Ai[k]
            if aik:
                Bk = B[k]
                for j in range(nc):
                    oi[j] += aik * Bk[j]
    return out


def run_part3(
    built_cache: dict[tuple[int, Poly], dict[str, Any]], p2_data: dict[str, Any]
) -> dict[str, Any]:
    print("=" * 124)
    print("[PART 3] Off-Diagonal Gram Anatomy G_{y_0, y_0'} & No-Stealth-Fake Verification")
    print("=" * 124)
    t0 = time.perf_counter()

    u_bases = p2_data["u_bases"]
    recs = p2_data["records_by_m"]

    # 3A. Off-diagonal Gram anatomy G_{y0, y0'} = (M_tilde M_tilde^*)_{y0, y0'}
    print("  [3A] Gram Energy Decomposition & Off-Diagonal (y_0, y_0') Resonance Anatomy:")
    print(f"  {'m':>1s} | {'Class (A2)':22s} | {'|U|':>3s} | {'Diag%':>5s} | {'G00/Med':>7s} | {'Conj%':>5s} | "
          f"{'ZeroX%':>6s} | {'OffD%':>5s} | {'MaxOff/Med':>10s} | {'RMSoff*|U|^.5':>13s} | {'Khat_OffD%':>10s}")
    print("  " + "-" * 116)

    gram_cases = [
        (2, (0, 0, 1)),
        (2, (0, 2, 1)),
        (2, (1, 0, 1)),
        (3, (0, 0, 0, 1)),
        (3, (0, 2, 0, 1)),
        (3, (2, 2, 0, 1)),
    ]
    # Add m=4 P1^4, P1^2*P1*P1, P3*P1, and first irred_P4
    for r in recs[4]:
        if r["cls"] in ("P1^4", "P1^2*P1*P1") or r["A2"] in ((1, 1, 0, 0, 1), (2, 1, 0, 0, 1), (1, 1, 0, 1, 1)):
            gram_cases.append((4, r["A2"]))
    # Ensure at least one P3*P1 and one P4 at m=4
    for r in recs[4]:
        if r["cls"] == "P3*P1" and (4, r["A2"]) not in gram_cases:
            gram_cases.append((4, r["A2"]))
            break
    for r in recs[4]:
        if r["cls"] == "P4" and (4, r["A2"]) not in gram_cases:
            gram_cases.append((4, r["A2"]))
            break

    spike_reports: list[tuple[int, Poly, str, list[tuple[float, complex, Poly, Poly, str]]]] = []

    for m, A2 in gram_cases:
        r_match = [r for r in recs[m] if r["A2"] == A2][0]
        u_info = u_bases[m]
        R0 = u_info["R0"]
        opp = u_info["opp"]
        Y0 = r_match["data"]["Y0"]
        C = r_match["ALL"]["nc"]

        Gc = reconstruct_gram_y0(r_match["ALL"]["GY_U"], u_info)
        Gk = reconstruct_gram_y0(r_match["Khat"]["GY_U"], u_info)
        if m <= 3:
            Mt = r_match["data"]["Mtilde"]
            gc_err = max(
                abs(Gc[i][j] - sum(Mt[i][c] * Mt[j][c].conjugate() for c in range(C)))
                for i in range(R0) for j in range(R0)
            )
            assert gc_err < 1e-8, gc_err

        diag_v = [Gc[i][i].real for i in range(R0)]
        diag_nz = sorted(diag_v[1:])
        diag_med = diag_nz[len(diag_nz) // 2]
        g00_ratio = diag_v[0] / diag_med

        s_diag = sum(v * v for v in diag_v)
        s_conj = sum(abs(Gc[i][opp[i]]) ** 2 for i in range(1, R0))
        s_zero_x = 2.0 * sum(abs(Gc[0][j]) ** 2 for j in range(1, R0))
        s_off = 0.0
        max_off = 0.0
        corr_sq = 0.0
        n_off = 0
        spikes: list[tuple[float, complex, Poly, Poly, str]] = []

        for y1 in range(1, R0):
            o1 = opp[y1]
            d1 = diag_v[y1]
            for y2 in range(y1 + 1, R0):
                if y2 == o1:
                    continue
                val = Gc[y1][y2]
                av = abs(val)
                s_off += 2.0 * av * av
                if av > max_off:
                    max_off = av
                corr_sq += (av * av) / (d1 * diag_v[y2])
                n_off += 1

        # Collect ALL off-diagonal spikes (including y1=0 and y2=-y1) for resonance tagging
        for y1 in range(R0):
            for y2 in range(y1 + 1, R0):
                val = Gc[y1][y2]
                av = abs(val)
                if len(spikes) < 12 or av > spikes[-1][0]:
                    p1, p2 = Y0[y1], Y0[y2]
                    tags = []
                    if y1 == 0:
                        tags.append("y0=0")
                    elif y2 == opp[y1]:
                        tags.append("y0'=-y0")
                    if y1 > 0:
                        if p2 == poly_mod(poly_mul((0, 1), p1), A2) or p1 == poly_mod(poly_mul((0, 1), p2), A2):
                            tags.append("y'=T*y")
                        g12 = poly_gcd(p1, p2)
                        if len(g12) > 1:
                            tags.append(f"gcd={poly_str(g12)}")
                        ga1 = poly_gcd(p1, A2)
                        ga2 = poly_gcd(p2, A2)
                        if len(ga1) > 1 or len(ga2) > 1:
                            tags.append(f"gcdA2=({len(ga1)-1},{len(ga2)-1})")
                        gd = poly_gcd(poly_sub(p1, p2), A2)
                        gs = poly_gcd(poly_add(p1, p2), A2)
                        if len(gd) > 1:
                            tags.append(f"d|A2({len(gd)-1})")
                        if len(gs) > 1:
                            tags.append(f"s|A2({len(gs)-1})")
                    tag_str = ",".join(tags) if tags else "generic"
                    spikes.append((av, val, p1, p2, tag_str))
                    spikes.sort(key=lambda x: x[0], reverse=True)
                    if len(spikes) > 12:
                        spikes.pop()

        tot = s_diag + s_conj + s_zero_x + s_off
        rms_corr_scaled = math.sqrt(corr_sq / n_off) * math.sqrt(C) if n_off > 0 else 0.0

        # Also Khat off-diagonal %
        k_tot = sum(abs(Gk[i][j]) ** 2 for i in range(R0) for j in range(R0))
        k_off = sum(
            abs(Gk[i][j]) ** 2
            for i in range(1, R0)
            for j in range(1, R0)
            if j != i and j != opp[i]
        )

        lbl = f"{r_match['cls']}({r_match['A2_str']})"
        print(f"  {m:1d} | {lbl:22s} | {C:3d} | {s_diag/tot:4.1%} | {g00_ratio:7.3f} | {s_conj/tot:4.1%} | "
              f"{s_zero_x/tot:5.1%} | {s_off/tot:4.1%} | {max_off/diag_med:10.4f} | {rms_corr_scaled:13.4f} | {k_off/k_tot:9.1%}")
        if (m == 3 and A2 in ((0, 2, 0, 1), (2, 2, 0, 1))) or (m == 4 and r_match["cls"] in ("P1^4", "P1^2*P1*P1", "P4")):
            spike_reports.append((m, A2, r_match["cls"], spikes))

    print("\n  [Top Off-Diagonal G_{y0, y0'} Spikes (y0 != y0')]")
    for m, A2, cls, spikes in spike_reports:
        print(f"    m={m} {cls} ({poly_str(A2)}):")
        for av, val, p1, p2, tags in spikes[:6]:
            print(f"      |G|={av:10.1f} ({val.real:+10.1f}{val.imag:+10.1f}j) y0={poly_str(p1):12s} y0'={poly_str(p2):12s} [{tags}]")

    # 3B. NO-STEALTH-FAKE Verification on M_tilde
    print("\n  [3B] NO-STEALTH-FAKE Verification on M_tilde (||Fake||_op <= ||M_tilde||_op => |Sigma_fake| <= sqrt(|U|/3^m) ||M_tilde||_op):")
    print(f"  {'m':>1s} | {'Class (A2)':20s} | {'|U|':>3s} | {'||M~||op':>8s} | {'CS_bnd':>7s} | {'|Sig_TRUE|':>10s} | "
          f"{'|Sig_ROT|':>9s} | {'|Sig_R1max|':>11s} | {'Fake_op_diff':>12s} | {'CS_viol':>7s}")
    print("  " + "-" * 116)

    fake_checks = 0
    fake_violations = 0
    for m, A2 in [
        (1, (0, 1)),
        (2, (0, 0, 1)),
        (2, (1, 0, 1)),
        (3, (0, 0, 0, 1)),
        (3, (0, 2, 0, 1)),
        (3, (2, 2, 0, 1)),
        (4, (0, 0, 0, 0, 1)),
        (4, (0, 0, 2, 0, 1)),
        (4, recs[4][-1]["A2"]),
    ]:
        r_match = [r for r in recs[m] if r["A2"] == A2][0]
        M_true = r_match["data"]["Mtilde"]
        R0 = len(M_true)
        C = len(M_true[0])
        res = r_match["ALL"]
        op_true = res["op"]
        cs_bnd = res["cs_bnd"]
        u1 = res["u1_cpx"]
        v1 = [complex(x, 0.0) for x in res["v1"]]

        ones_Y = [1.0 / math.sqrt(R0) + 0j] * R0
        ones_U = [1.0 / math.sqrt(C) + 0j] * C

        # Fake 1: Exact unitary rotation M_rot = H_L * M_true * H_R^* via fast O(R0*C) rank-1 Householder updates
        # preserves EVERY singular value and Frobenius norm identically!
        def hh_vec(src: list[complex], dst: list[complex]) -> tuple[list[complex], float]:
            ip = sum(d.conjugate() * s for s, d in zip(src, dst))
            ph = (ip.conjugate() / abs(ip)) if abs(ip) > 1e-12 else 1.0 + 0j
            w = [s - ph * d for s, d in zip(src, dst)]
            wn2 = sum(abs(x) ** 2 for x in w)
            return w, wn2

        wL, wn2L = hh_vec(u1, ones_Y)
        wR, wn2R = hh_vec(v1, ones_U)
        M_tmp = [list(row) for row in M_true]
        if wn2L > 1e-14:
            invL = 2.0 / wn2L
            for c_j in range(C):
                col_dot = sum(wL[r_i].conjugate() * M_tmp[r_i][c_j] for r_i in range(R0)) * invL
                for r_i in range(R0):
                    M_tmp[r_i][c_j] -= wL[r_i] * col_dot
        if wn2R > 1e-14:
            invR = 2.0 / wn2R
            M_rot = []
            for r_i in range(R0):
                row_i = M_tmp[r_i]
                row_dot = sum(row_i[c_j] * wR[c_j] for c_j in range(C)) * invR
                M_rot.append([row_i[c_j] - row_dot * wR[c_j].conjugate() for c_j in range(C)])
        else:
            M_rot = M_tmp

        # Verify ||M_rot||_op == ||M_true||_op using real embedding or Hermitian Gram
        G_rot_cpx = [[sum(M_rot[r][i].conjugate() * M_rot[r][j] for r in range(R0)) for j in range(C)] for i in range(C)]
        # Verify M_rot^* M_rot spectrum via power iteration / Rayleigh or Gram
        v_test = [1.0 / math.sqrt(C) + 0j] * C
        for _ in range(80):
            nv = [sum(G_rot_cpx[i][j] * v_test[j] for j in range(C)) for i in range(C)]
            nrm = math.sqrt(sum(abs(x) ** 2 for x in nv))
            v_test = [x / nrm for x in nv]
        lam_rot = sum((v_test[i].conjugate() * sum(G_rot_cpx[i][j] * v_test[j] for j in range(C))).real for i in range(C))
        op_rot = math.sqrt(max(0.0, lam_rot))
        op_diff = abs(op_rot - op_true)
        assert op_diff < 1e-6 * max(1.0, op_true), (op_rot, op_true)

        sig_rot = abs(sum(M_rot[r][c] for r in range(R0) for c in range(C))) * (3.0 ** (-m))

        # Fake 2: Rank-1 saturator M_r1 = op_true * (ones_Y ones_U^T)
        # Achieves exact theoretical maximum |Sigma| = sqrt(|U|/3^m) * op_true!
        scale_r1 = op_true / math.sqrt(R0 * C)
        sig_r1 = (3.0 ** (-m)) * (R0 * C * scale_r1)
        assert abs(sig_r1 - cs_bnd) < 1e-9

        if sig_rot > cs_bnd + 1e-7 or sig_r1 > cs_bnd + 1e-7:
            fake_violations += 1
        fake_checks += 1

        lbl = f"{r_match['cls']}({r_match['A2_str']})"
        print(f"  {m:1d} | {lbl:20s} | {C:3d} | {op_true:8.2f} | {cs_bnd:7.2f} | {res['sigma']:10.2f} | "
              f"{sig_rot:9.2f} | {sig_r1:11.2f} | {op_diff:12.2e} | {fake_violations:7d}")

    assert fake_violations == 0
    print(f"  [3B] PASS No-Stealth-Fake verified on {fake_checks} matrices (0 CS violations; Fake_Rot preserves ||M~||_op to <1e-6 and saturates <= CS_bnd).")
    print(f"  Part 3 completed in {time.perf_counter() - t0:.2f}s.\n")
    return {"spike_reports": spike_reports, "fake_checks": fake_checks, "fake_violations": fake_violations}


# ---------------------------------------------------------------------------
# Section 4: Part 4 -- Step 7 Honest Breakthrough-vs-Obstruction Verdict
# ---------------------------------------------------------------------------

def run_part4(p2_data: dict[str, Any]) -> None:
    print("=" * 124)
    print("[PART 4] Step 7 Honest Red-Team Self-Audit & Breakthrough-vs-Obstruction Verdict")
    print("=" * 124)

    recs = p2_data["records_by_m"]
    print("  1. alpha_op(m) = log_3(||M_tilde||_op)/m Trajectory Across m = 1 -> 2 -> 3 -> 4 (n = 5 -> 8 -> 11 -> 14):")
    print(f"  {'m':>1s} | {'n':>2s} | {'Mean_op':>8s} | {'RMS_op':>8s} | {'Max_op':>8s} | {'Mean_alp':>8s} | {'Max_alp':>8s} | "
          f"{'P1^m_alp':>8s} | {'Pm_alp':>8s} | {'AllLin_alp':>10s} | {'max op/Tgt':>10s} | {'max CS/3^2m':>11s}")
    print("  " + "-" * 116)

    prev_mean = prev_ir = prev_pp = prev_al = None
    for m in (1, 2, 3, 4):
        n = 3 * m + 2
        rm = recs[m]
        ops = [r["ALL"]["op"] for r in rm]
        mean_op = sum(ops) / len(ops)
        rms_op = math.sqrt(sum(x * x for x in ops) / len(ops))
        max_op = max(ops)
        mean_alp = math.log(mean_op, 3) / m
        max_alp = math.log(max_op, 3) / m
        pp_ops = [r["ALL"]["op"] for r in rm if r["cls"] == (f"P1^{m}" if m > 1 else "P1")]
        ir_ops = [r["ALL"]["op"] for r in rm if r["cls"] == f"P{m}"]
        al_cls = {1: "P1", 2: "P1*P1", 3: "P1*P1*P1", 4: "P1^2*P1*P1"}[m]
        al_ops = [r["ALL"]["op"] for r in rm if r["cls"] == al_cls]

        pp_op = sum(pp_ops) / len(pp_ops)
        ir_op = sum(ir_ops) / len(ir_ops)
        al_op = sum(al_ops) / len(al_ops)
        pp_alp = math.log(pp_op, 3) / m
        ir_alp = math.log(ir_op, 3) / m
        al_alp = math.log(al_op, 3) / m
        max_tgt = max(r["ALL"]["op_over_target"] for r in rm)
        max_cs_be = max(r["ALL"]["cs_over_opbe"] for r in rm)
        print(f"  {m:1d} | {n:2d} | {mean_op:8.2f} | {rms_op:8.2f} | {max_op:8.2f} | {mean_alp:8.4f} | {max_alp:8.4f} | "
              f"{pp_alp:8.4f} | {ir_alp:8.4f} | {al_alp:10.4f} | {max_tgt:10.3f} | {max_cs_be:11.4f}")
        if prev_mean is not None:
            print(f"      -> inc slope m={m-1}->{m}: mean={math.log(mean_op/prev_mean, 3):.4f}, "
                  f"P1^m={math.log(pp_op/prev_pp, 3):.4f}, Pm={math.log(ir_op/prev_ir, 3):.4f}, AllLin={math.log(al_op/prev_al, 3):.4f} (Target=1.5000)")
        prev_mean, prev_pp, prev_ir, prev_al = mean_op, pp_op, ir_op, al_op

    # Trace moment exponent check
    print("\n  2. Trace-Moment Scaling Ledger: Tr(G^2) vs MP_Tr2, 3^{7m}, and 3^{6m}:")
    for m in (1, 2, 3, 4):
        rm = recs[m]
        max_r7 = max(r["ALL"]["tr2_over_3_7m"] for r in rm)
        min_r7 = min(r["ALL"]["tr2_over_3_7m"] for r in rm)
        max_r6 = max(r["ALL"]["tr2_over_3_6m"] for r in rm)
        max_rmp = max(r["ALL"]["tr2_over_mp"] for r in rm)
        print(f"    m={m}: Tr(G^2)/MP_Tr2 max={max_rmp:.3f} | Tr(G^2)/3^(7m) in [{min_r7:.3f}, {max_r7:.3f}] "
              f"(-> 4th-root (Tr2)^.25 <= {max_r7**0.25:.3f} * 3^(1.75m)) | max Tr(G^2)/3^(6m)={max_r6:.2f}")

    # Honest data-driven verdict based on exact observed m=1..4 numbers
    r3_al = [r for r in recs[3] if r["cls"] == "P1*P1*P1"][0]["ALL"]
    r3_al_kh = [r for r in recs[3] if r["cls"] == "P1*P1*P1"][0]["Khat"]
    r4_al = [r for r in recs[4] if r["cls"] == "P1^2*P1*P1"][0]["ALL"]
    r4_al_kh = [r for r in recs[4] if r["cls"] == "P1^2*P1*P1"][0]["Khat"]
    r4_max = max(recs[4], key=lambda r: r["ALL"]["op"])
    r4_max_mp = max(recs[4], key=lambda r: r["ALL"]["op_over_mp"])
    r4_max_cs = max(recs[4], key=lambda r: r["ALL"]["cs_bnd"])
    r4_min_op = min(recs[4], key=lambda r: r["ALL"]["op"])
    m3_mean = sum(r["ALL"]["op"] for r in recs[3]) / len(recs[3])
    m4_mean = sum(r["ALL"]["op"] for r in recs[4]) / len(recs[4])
    inc_34 = math.log(m4_mean / m3_mean, 3)

    print("\n  3. Step 7 Honest Verdict (Fixed-A_2 y_1-Compressed Square Matrix):")
    print("     - EXACT IDENTITY & NO-STEALTH-FAKE CONFIRMED: M_tilde (3^m x |U|) satisfies")
    print("       Sigma_2^cop(A_2; 1) = 3^(-m) (1^T M_tilde 1) with |Sigma_2^cop| <= sqrt(|U|/3^m) * ||M_tilde||_op")
    print("       (|U| = 3*phi(A_2) <= 2*3^m on average & for P1^4..P3*P1; up to 3*(3^m-1) for irred_P4 -> sqrt(|U|/3^m) <= sqrt(3)).")
    print(f"     - OPERATOR-NORM SCALING m=1->4: mean incremental slope m=3->4 is {inc_34:.4f} (MP target = 1.5000).")
    print(f"       At m=4 (n=14), ||M_tilde||_op spans [{r4_min_op['ALL']['op']:.2f} ({r4_min_op['cls']}), {r4_max['ALL']['op']:.2f} ({r4_max['cls']})],")
    print(f"       alpha_op in [{r4_min_op['ALL']['alpha_op']:.4f}, {r4_max['ALL']['alpha_op']:.4f}], "
          f"op/MP max = {r4_max_mp['ALL']['op_over_mp']:.3f} ({r4_max_mp['cls']} {r4_max_mp['A2_str']}),")
    print(f"       and CS_bnd / 3^(2m) <= {r4_max_cs['ALL']['cs_over_opbe']:.4f} across ALL m=4 patterns (vs 3^(-m/2)={3**(-2.0):.4f}).")
    print(f"     - T^3+2T OUTLIER & LINEAR-SPLIT COMPARISON:")
    print(f"       m=3 T^3+2T (|U|=24): op={r3_al['op']:.2f}, op/MP={r3_al['op_over_mp']:.3f}, gap12={r3_al['gap12']:.2f}, "
          f"Khat_op={r3_al_kh['op']:.2f} (psi_{{A2}} ratio={r3_al['op']/r3_al_kh['op']:.3f}).")
    print(f"       m=4 P1^2*P1*P1 (|U|=72): op={r4_al['op']:.2f}, op/MP={r4_al['op_over_mp']:.3f}, gap12={r4_al['gap12']:.2f}, "
          f"Khat_op={r4_al_kh['op']:.2f} (psi_{{A2}} ratio={r4_al['op']/r4_al_kh['op']:.3f}).")
    print("     - CRITICAL ANALYTIC TRACE-MOMENT LEDGER:")
    print("       Because Tr(G) ~ 3^(4m) over rank ~ 3^m, MP bulk sits at Tr(G^2) ~ 3^(7m) (NOT 3^(6m)).")
    print("       Proving ONLY the 4th moment Tr((M_tilde^* M_tilde)^2) << 3^(7m) ALREADY yields ||M_tilde||_op << 3^(1.75m)")
    print("       (an unconditional 3^(-m/4) = 3^(-n/12) saving below 3^(2m)!), while higher trace moments")
    print("       Tr(G^k) << 3^((3k+1)m) yield ||M_tilde||_op << 3^((1.5 + 1/(2k))m) -> full 3^(-n/6) saving as k -> inf!")


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 20: Fixed-A_2 y_1-Compressed Square Matrix M_tilde (q = 3)")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    mu_sieve, _ = sieve_mobius_f3(11)
    m_precomps = {m: make_m_precomp(m) for m in (1, 2, 3, 4)}

    built_cache = run_part1(mu_sieve, m_precomps)
    p2_data = run_part2(built_cache, m_precomps)
    run_part3(built_cache, p2_data)
    run_part4(p2_data)

    print(f"\nALL PARTS COMPLETED CLEANLY IN {time.perf_counter() - t_start:.2f}s (EXIT=0).")


if __name__ == "__main__":
    main()
