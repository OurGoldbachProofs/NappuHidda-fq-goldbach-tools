#!/usr/bin/env python3
"""
exp6_e2_operator_and_coupled_pairs.py
Author: nap

Experiment 6:
  (6A) Coupled 4-power pair parity e_2(Q_f/P_f mod f) XOR e_2(Q_f/P_f mod (f+H0^4))
       over F_2[T] (n = 12, h = (T^2+T)^4) stratified by deg(B_gcd) and F_2[T] fibers.
  (6B) Check exact Part58 divisor-pair correlation [a, c]_2 and Swan parity coupling
       across ab + h = cd in F_2[T] (n = 10).
  (6C) Quantitative threshold sensitivity probe: effect of removing Layer-2 (-K_{X,max}/a)
       via fixed-q divisor bound tau(Q_good) = q^{o_q(d)} at a = 11, 12, 13, 14.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from decimal import Decimal, getcontext

getcontext().prec = 50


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


def poly_gcd(a: int, b: int) -> int:
    while b:
        _, r = poly_divmod(a, b)
        a, b = b, r
    return a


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


def poly_trace(g: int, f: int) -> int:
    d = poly_deg(f)
    tr = 0
    for i in range(d):
        _, rem = poly_divmod(poly_mul(1 << i, g), f)
        tr ^= (rem >> i) & 1
    return tr


def op_e2(g: int, f: int) -> int:
    d = poly_deg(f)
    cols = [poly_divmod(poly_mul(1 << i, g), f)[1] for i in range(d)]
    e2 = 0
    for i in range(d):
        mii = (cols[i] >> i) & 1
        for j in range(i + 1, d):
            e2 ^= (mii & ((cols[j] >> j) & 1)) ^ (((cols[j] >> i) & 1) & ((cols[i] >> j) & 1))
    return e2


def build_mu_lam(max_deg: int) -> tuple[list[int], list[int]]:
    N = 1 << (max_deg + 1)
    is_irred = [True] * N
    is_irred[0] = is_irred[1] = False
    for d in range(1, max_deg // 2 + 1):
        for p in range(1 << d, 1 << (d + 1)):
            if is_irred[p]:
                for q in range(p, 1 << (max_deg - d + 1)):
                    pr = poly_mul(p, q)
                    if pr < N:
                        is_irred[pr] = False
    primes = [p for p in range(2, N) if is_irred[p]]
    mu = [0] * N
    lam = [0] * N
    mu[1] = 1
    for p in primes:
        dp = poly_deg(p)
        pk = p
        while poly_deg(pk) <= max_deg:
            lam[pk] = dp
            pk = poly_mul(pk, p)
        for m in range((1 << (max_deg - dp + 1)) - 1, 0, -1):
            if mu[m]:
                pm = poly_mul(m, p)
                if pm < N:
                    mu[pm] = -mu[m]
    return mu, lam


def test_6a_coupled_4pow(mu: list[int]) -> None:
    print("=== [6A] Coupled 4-Power Pairs (f, f + (T^2+T)^4) Sharing Exact (f', D^(2)f) ===")
    n = 12
    N = 1 << n
    base = 1 << n
    h = 0b100010000  # (T^2 + T)^4 = T^8 + T^4

    by_fiber_corr = defaultdict(int)
    by_fiber_tot = defaultdict(int)
    by_cop_gcd = Counter()
    all_pairs = 0
    for w in range(N):
        f = base + w
        g = f ^ h
        assert poly_deriv(f) == poly_deriv(g)
        assert poly_hasse2(f) == poly_hasse2(g)
        mf, mg = mu[f], mu[g]
        if mf == 0 or mg == 0:
            continue
        all_pairs += 1
        fp = poly_deriv(f)
        d2 = poly_hasse2(f)
        # Compute f'(T) root-half B(T) degree & gcd(f, h)
        gh = poly_gcd(f, h)
        # Note: even bits of w_4..11 vs fiber (w mod H0^4 + ...)
        # Group by deg(gcd(f, h)) and trace Tr_f(f' / D2) or deg(f' mod h)
        by_cop_gcd[(poly_deg(gh), mf * mg)] += 1
        _, rem_fp = poly_divmod(fp, 0b110)  # f' mod (T^2+T)
        by_fiber_corr[(poly_deg(gh), rem_fp)] += mf * mg
        by_fiber_tot[(poly_deg(gh), rem_fp)] += 1

    print(f"Total squarefree pairs at n=12, h=(T^2+T)^4: {all_pairs}")
    print("  By (deg gcd(f, h), mu(f)*mu(g)):")
    for k in sorted(set(x[0] for x in by_cop_gcd)):
        p1 = by_cop_gcd[(k, 1)]
        m1 = by_cop_gcd[(k, -1)]
        print(f"    deg(gcd(f,h))={k}: +1={p1:4d}, -1={m1:4d}, diff={p1-m1:+4d} ({(p1-m1)/max(1,p1+m1):+.4f})")

    # Verify exact e_2 identity on first 200 pairs sharing (fp, d2)
    verified = 0
    for w in range(400):
        f = base + w
        g = f ^ h
        if mu[f] == 0 or mu[g] == 0:
            continue
        fp = poly_deriv(f)
        d2 = poly_hasse2(f)
        num = poly_mul(2, d2)
        _, invf = poly_egcd(fp, f)
        _, invg = poly_egcd(fp, g)
        e2f = op_e2(poly_mul(num, invf), f)
        e2g = op_e2(poly_mul(num, invg), g)
        assert (-1 if ((e2f ^ e2g) & 1) else 1) == mu[f] * mu[g]
        verified += 1
    print(f"  Verified mu(f)*mu(f+H0^4) == (-1)^(e2(Q/P mod f) XOR e2(Q/P mod g)) on {verified} pairs (0 mismatches).")


def test_6b_part58_log_trace_coupling(mu: list[int]) -> None:
    print("\n=== [6B] Part58 Divisor-Pair Reciprocity Coupling [a, c]_2 Across ab + h = cd (n = 10) ===")
    n = 10
    L = 4  # floor(9*10/20) = 4
    N = 1 << n
    base = 1 << n
    h = 0b110  # T^2+T

    # Build exact list of (a, b) per f in M_10 with deg(a) > 4, mu(a) != 0
    divs_gt = [[] for _ in range(N)]
    for k in range(L + 1, n):
        db = n - k
        for a in range(1 << k, 1 << (k + 1)):
            if mu[a] == 0:
                continue
            for b in range(1 << db, 1 << (db + 1)):
                divs_gt[poly_mul(a, b) - base].append((a, k, db))

    # Measure sum mu(a)mu(c) db dd stratified by [a, c]_2 when gcd(a, c) == 1!
    c_cop = Counter()
    c_gcd_gt1 = Counter()
    for w in range(N):
        la = divs_gt[w]
        lc = divs_gt[w ^ h]
        if not la or not lc:
            continue
        for a, da, db in la:
            for c, dc, dd in lc:
                if da + dc <= n:
                    continue
                val = mu[a] * mu[c] * db * dd
                g_ac = poly_gcd(a, c)
                if g_ac == 1:
                    _, inv_c = poly_egcd(c, a)
                    sym = poly_trace(poly_mul(poly_mul(2, poly_deriv(c)), inv_c), a)
                    c_cop[sym] += val
                else:
                    c_gcd_gt1[poly_deg(g_ac)] += val
    print(f"  Coprime (a, c)=1 wall sums split by [a, c]_2 in F_2: [a,c]_2=0 -> {c_cop[0]/N:+.4f}, [a,c]_2=1 -> {c_cop[1]/N:+.4f}")
    print(f"  Non-coprime gcd(a,c)>1 wall sums by deg gcd: " +
          ", ".join(f"deg={k}:{v/N:+.4f}" for k, v in sorted(c_gcd_gt1.items())))


def test_6c_threshold_sensitivity() -> None:
    print("\n=== [6C] Threshold Sensitivity Probe: Removing Layer-2 (-K_{X,max}/a) via tau(Q_good) ===")
    # Grid search optimal delta(a) for a = 11, 12, 13, 14 WITH vs WITHOUT -K_{X,max}/a!
    e_d = Decimal(1).exp()
    ln2_d = Decimal(2).ln()

    for with_kx in [True, False]:
        label = "WITH -K_{X,max}/a (current Lean)" if with_kx else "WITHOUT -K_{X,max}/a (tau(Q_good) upgrade)"
        print(f"\n  Mode: {label}")
        for a in [11, 12, 13, 14]:
            lnq = Decimal(a) * ln2_d
            best = -Decimal(1)
            best_p = None
            for th_i in range(650, 820, 5):
                th = Decimal(th_i) / 1000
                for be_i in range(600, th_i - 5, 5):
                    be = Decimal(be_i) / 1000
                    # Small epsilons scaled tightly
                    for em_i in [1, 2, 5, 10, 20, 35]:
                        em = Decimal(em_i) / 10000
                        if th - em <= be:
                            continue
                        er = Decimal("0.0001")
                        eb = ez = g0 = Decimal("0.0001")
                        ud = eh = Decimal("0.00005")
                        elp = Decimal("0.0005")

                        ths = th / (1 - er)
                        if ths >= 1:
                            continue
                        m_short = (1 - th) * (Decimal("0.5") - ((ths / (1 - ths)) * ln2_d + (e_d * (1 + ths) / (1 - ths)).ln()) / lnq)
                        r1 = be / (th - em)
                        if r1 >= 1:
                            continue
                        m_g1 = (th - be) * (Decimal("0.5") - (e_d * (1 + r1) / (1 - r1)).ln() / lnq)
                        m_tail = Decimal("0.375") * em
                        m_l01 = min(er, eb / 2, ez / 2, ud, eh, g0 / 2, elp)

                        gBm = (1 - th) + em
                        gZm = (1 - be) + em
                        Lm = 1 - gBm - gZm - er
                        D0m = Lm / 4
                        Dpm = D0m - (2 * g0 + eb + ez + em) - ud
                        if Dpm <= 0 or g0 + 3 * elp > Lm / 2:
                            continue
                        m_biv = min(
                            (1 - 3 * gZm - er - ez - 3 * em) / 4,
                            (1 - 3 * gBm - er - eb - 3 * em) / 4,
                            (Lm - max(eb, ez) - 3 * em) / 4,
                        )
                        kxm = (1 + max(gBm, gZm)) / 2
                        m_l2 = (D0m - eh - (kxm / a if with_kx else 0))
                        kd = 1 / Dpm
                        if kd <= 1:
                            continue
                        log_b2 = ln2_d + kd * kd.ln() - (kd - 1) * (kd - 1).ln()
                        m_l3 = Dpm * (Decimal("0.5") - log_b2 / lnq)
                        cur = min(m_short, m_g1, m_tail, m_l01, m_biv, m_l2, m_l3)
                        if cur > best:
                            best = cur
                            best_p = (th, be, em, m_short, m_g1, m_l2, m_l3)
            if best > 0 and best_p is not None:
                th, be, em, ms, mg1, ml2, ml3 = best_p
                print(f"    a={a:2d} (q=2^{a:2d}={1<<a:5d}): BEST delta={float(best):+.6f} "
                      f"[th={th}, be={be}, em={em} | short={float(ms):.5f}, g1={float(mg1):.5f}, l2={float(ml2):.5f}, l3={float(ml3):.5f}]")
            else:
                print(f"    a={a:2d} (q=2^{a:2d}={1<<a:5d}): INFEASIBLE (best={float(best):+.6f})")


def main() -> None:
    t0 = time.time()
    mu, lam = build_mu_lam(12)
    test_6a_coupled_4pow(mu)
    test_6b_part58_log_trace_coupling(mu)
    test_6c_threshold_sensitivity()
    print(f"\nDone in {time.time() - t0:.2f}s (EXIT=0)")


if __name__ == "__main__":
    main()
