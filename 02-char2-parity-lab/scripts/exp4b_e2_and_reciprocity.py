#!/usr/bin/env python3
"""
exp4b_e2_and_reciprocity.py
Author: nap

Exact verification of:
  1) Exhaustive Char-2 Hasse Parity Law (d = 2..11, 2046 squarefree monic polys):
       mu(f) = (-1)^(deg(f) + floor(deg(f)/4) + e_2(M_g)),
     where g = T * D^(2)(f) / f' mod f and M_g is multiplication by g on F_2[T]/(f).
  2) Char-2 Logarithmic Trace Reciprocity Law (all distinct primes deg <= 6):
       [P, Q]_2 + [Q, P]_2 == (deg P * deg Q) mod 2,
     where [P, Q]_2 = Tr_{F_2[T]/(P) / F_2}(T * Q' / Q).
"""

from __future__ import annotations

import time
from collections import Counter


def poly_deg(f: int) -> int:
    return f.bit_length() - 1


def poly_mul(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        b >>= 1
    return r


def poly_divmod(a: int, b: int) -> tuple[int, int]:
    db = poly_deg(b)
    q = 0
    while a and poly_deg(a) >= db:
        s = poly_deg(a) - db
        q ^= (1 << s)
        a ^= (b << s)
    return q, a


def poly_egcd(a: int, b: int) -> tuple[int, int]:
    u0, u1 = 1, 0
    while b:
        q, r = poly_divmod(a, b)
        a, b = b, r
        u0, u1 = u1, u0 ^ poly_mul(q, u1)
    return a, u0


def poly_deriv(f: int) -> int:
    res = 0
    for k in range(1, poly_deg(f) + 1, 2):
        if (f >> k) & 1:
            res |= (1 << (k - 1))
    return res


def poly_hasse2(f: int) -> int:
    res = 0
    for k in range(2, poly_deg(f) + 1):
        if ((k * (k - 1) // 2) & 1) and ((f >> k) & 1):
            res |= (1 << (k - 2))
    return res


def op_e2(g: int, f: int) -> int:
    d = poly_deg(f)
    cols = [poly_divmod(poly_mul(1 << i, g), f)[1] for i in range(d)]
    e2 = 0
    for i in range(d):
        mii = (cols[i] >> i) & 1
        for j in range(i + 1, d):
            mjj = (cols[j] >> j) & 1
            mij = (cols[j] >> i) & 1
            mji = (cols[i] >> j) & 1
            e2 ^= (mii & mjj) ^ (mij & mji)
    return e2


def poly_trace(g: int, f: int) -> int:
    d = poly_deg(f)
    tr = 0
    for i in range(d):
        _, rem = poly_divmod(poly_mul(1 << i, g), f)
        tr ^= (rem >> i) & 1
    return tr


def main() -> None:
    t0 = time.time()
    MAX_DEG = 11
    N = 1 << (MAX_DEG + 1)
    is_irred = [True] * N
    is_irred[0] = is_irred[1] = False
    for d in range(1, MAX_DEG // 2 + 1):
        for p in range(1 << d, 1 << (d + 1)):
            if is_irred[p]:
                for q in range(p, 1 << (MAX_DEG - d + 1)):
                    prod = poly_mul(p, q)
                    if prod < N:
                        is_irred[prod] = False

    primes = [p for p in range(2, N) if is_irred[p]]
    mu = [0] * N
    mu[1] = 1
    for p in primes:
        dp = poly_deg(p)
        for m in range((1 << (MAX_DEG - dp + 1)) - 1, 0, -1):
            if mu[m]:
                pm = poly_mul(m, p)
                if pm < N:
                    mu[pm] = -mu[m]

    tot_sqf = 0
    mis_sqf = 0
    for d in range(2, MAX_DEG + 1):
        for f in range(1 << d, 1 << (d + 1)):
            if mu[f] == 0:
                continue
            fp = poly_deriv(f)
            d2 = poly_hasse2(f)
            g_gcd, inv = poly_egcd(fp, f)
            assert g_gcd == 1
            g = poly_mul(poly_mul(2, d2), inv)
            e2 = op_e2(g, f)
            pred_mu = -1 if ((d ^ e2 ^ ((d >> 2) & 1)) & 1) else 1
            tot_sqf += 1
            if pred_mu != mu[f]:
                mis_sqf += 1

    print(f"[Hasse D^(2) / e_2 Law] Exhaustive deg 2..{MAX_DEG}: "
          f"{tot_sqf} squarefree monic polys checked, {mis_sqf} mismatches.")
    assert mis_sqf == 0

    primes_deg6 = [p for p in primes if poly_deg(p) <= 6]
    tot_rec = 0
    mis_rec = 0
    by_par = Counter()
    for P in primes_deg6:
        dP = poly_deg(P)
        Pp = poly_deriv(P)
        for Q in primes_deg6:
            if P >= Q:
                continue
            dQ = poly_deg(Q)
            Qp = poly_deriv(Q)
            _, invQ = poly_egcd(Q, P)
            _, invP = poly_egcd(P, Q)
            symPQ = poly_trace(poly_mul(poly_mul(2, Qp), invQ), P)
            symQP = poly_trace(poly_mul(poly_mul(2, Pp), invP), Q)
            lhs = symPQ ^ symQP
            rhs = (dP & 1) & (dQ & 1)
            tot_rec += 1
            if lhs != rhs:
                mis_rec += 1
            by_par[(dP & 1, dQ & 1, lhs)] += 1

    print(f"[Char-2 Log Trace Reciprocity] Exhaustive distinct primes deg <= 6: "
          f"{tot_rec} pairs checked, {mis_rec} mismatches | buckets={dict(sorted(by_par.items()))}")
    assert mis_rec == 0
    print(f"Done in {time.time() - t0:.2f}s (EXIT=0)")


if __name__ == "__main__":
    main()
