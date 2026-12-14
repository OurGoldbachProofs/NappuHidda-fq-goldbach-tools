#!/usr/bin/env python3
"""
exp7_f3_birational_and_tree_parity.py
Author: nap

Odd-q Compact-Box Lab — Experiment 7:
Cross-disciplinary algebraic, additive-combinatorial, and Bruhat-Tits tree
probes on F_3[T] (deg <= 9) and F_5[T] (deg <= 6) to test candidate
odd-characteristic parity-breaking levers:

  1. Birational & Pullback Symmetries:
     (1A) Artin-Schreier pullback F(T^3 - T) over F_3 (deg 1..4 -> deg 3..12),
          contrasted with F(T^3 + T) and F_5 Artin-Schreier F(T^5 - T).
     (1B) Kummer quadratic pullback F(T^2) over F_3 (deg 1..4) and F_5 (deg 1..3),
          exact identity check and shift F(T^2) + h interaction.
     (1C) PGL_2(F_3) (all 48 matrices in GL_2(F_3), deg 2..5) & GL_2(F_5) (deg 2..3)
          Mobius fractional linear transforms: exact sign cocycle audit.
     (1D) Frobenius / Hasse-D^{(p)} multiplication operators M_g over F_3 (deg 2..7),
          exact charpoly collision audit vs Phi_3, Trace-Gram, and M_{f'},
          plus exact F_3-polynomial algebraic degree of mu(f) on F_3^n (n=2..5).

  2. Additive Combinatorics (Gowers U^2, U^3 & Parity Adversaries in F_3^n, n=4,5,6):
     Exact Z[omega] radix-3 FFT computation of ||.||_{U^2} and ||.||_{U^3}
     comparing I_n, Lambda, Sel_R, prime-free Adv_even = (1+lambda)*Sel_R,
     squared nonnegative Adv_even_sq, mu, and lambda, plus 3-AP & twin counts.

  3. Bruhat-Tits Tree / Euclidean Continued-Fraction Sign Cocycle (F_3[T], n=5..8):
     Exact Euclidean resultant chain on (F, F'), quotient-degree profiles,
     R_1 = F mod F' leading-coeff Legendre coupling, shared tree-prefix depth,
     and conditional pair correlation of (F, F+h) for h in {1, T, T^3, T^{n-1}+1}.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict


class FiniteField:
    """Exact prime finite field F_p."""

    def __init__(self, p: int) -> None:
        self.p = p
        self.q = p
        self.name = f"F_{p}"
        self.add_tbl = [[(a + b) % p for b in range(p)] for a in range(p)]
        self.sub_tbl = [[(a - b) % p for b in range(p)] for a in range(p)]
        self.mul_tbl = [[(a * b) % p for b in range(p)] for a in range(p)]
        self.neg_tbl = [(-a) % p for a in range(p)]
        self.inv_tbl = [0] * p
        for a in range(1, p):
            self.inv_tbl[a] = pow(a, p - 2, p)
        self.chi_tbl = [0] * p
        exp = (p - 1) // 2
        for a in range(1, p):
            v = pow(a, exp, p)
            self.chi_tbl[a] = 1 if v == 1 else -1

    def pow_elem(self, a: int, e: int) -> int:
        return pow(a, e, self.p)


# Polynomial represented as tuple[int, ...] low-degree first, leading coeff != 0.
# Zero polynomial is ().
Poly = tuple[int, ...]


def poly_trim(coeffs: list[int]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] == 0:
        i -= 1
    if i < 0:
        return ()
    return tuple(coeffs[: i + 1])


def poly_deg(f: Poly) -> int:
    return len(f) - 1


def poly_add(F: FiniteField, a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    add_t = F.add_tbl
    res = [0] * n
    for i in range(n):
        va = a[i] if i < la else 0
        vb = b[i] if i < lb else 0
        res[i] = add_t[va][vb]
    return poly_trim(res)


def poly_sub(F: FiniteField, a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    sub_t = F.sub_tbl
    res = [0] * n
    for i in range(n):
        va = a[i] if i < la else 0
        vb = b[i] if i < lb else 0
        res[i] = sub_t[va][vb]
    return poly_trim(res)


def poly_scale(F: FiniteField, a: Poly, c: int) -> Poly:
    if c == 0 or not a:
        return ()
    mul_t = F.mul_tbl
    return tuple(mul_t[x][c] for x in a)


def poly_mul(F: FiniteField, a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    la, lb = len(a), len(b)
    res = [0] * (la + lb - 1)
    add_t = F.add_tbl
    mul_t = F.mul_tbl
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj != 0:
                res[i + j] = add_t[res[i + j]][mul_t[ai][bj]]
    return poly_trim(res)


def poly_divmod(F: FiniteField, a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da = len(a) - 1
    db = len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = F.inv_tbl[b[db]]
    mul_t = F.mul_tbl
    sub_t = F.sub_tbl
    for k in range(da - db, -1, -1):
        rc = rem[k + db]
        if rc != 0:
            coeff = mul_t[rc][inv_lc]
            q[k] = coeff
            for j in range(db + 1):
                if b[j] != 0:
                    rem[k + j] = sub_t[rem[k + j]][mul_t[coeff][b[j]]]
    return poly_trim(q), poly_trim(rem)


def poly_mod(F: FiniteField, a: Poly, b: Poly) -> Poly:
    _, r = poly_divmod(F, a, b)
    return r


def poly_monic(F: FiniteField, a: Poly) -> Poly:
    if not a:
        return ()
    lc = a[-1]
    if lc == 1:
        return a
    inv_lc = F.inv_tbl[lc]
    mul_t = F.mul_tbl
    return tuple(mul_t[c][inv_lc] for c in a)


def poly_gcd(F: FiniteField, a: Poly, b: Poly) -> Poly:
    while b:
        _, r = poly_divmod(F, a, b)
        a, b = b, r
    return poly_monic(F, a)


def poly_egcd(F: FiniteField, a: Poly, b: Poly) -> tuple[Poly, Poly, Poly]:
    """Return (g_monic, u, v) with u*a + v*b = g_monic."""
    u0, u1 = (1,), ()
    v0, v1 = (), (1,)
    while b:
        q, r = poly_divmod(F, a, b)
        a, b = b, r
        u0, u1 = u1, poly_sub(F, u0, poly_mul(F, q, u1))
        v0, v1 = v1, poly_sub(F, v0, poly_mul(F, q, v1))
    if not a:
        return (), (), ()
    inv_lc = F.inv_tbl[a[-1]]
    return poly_scale(F, a, inv_lc), poly_scale(F, u0, inv_lc), poly_scale(F, v0, inv_lc)


def poly_eval(F: FiniteField, f: Poly, x: int) -> int:
    res = 0
    mul_t = F.mul_tbl
    add_t = F.add_tbl
    for c in reversed(f):
        res = add_t[mul_t[res][x]][c]
    return res


def poly_compose(F: FiniteField, f: Poly, g: Poly) -> Poly:
    """Compute f(g(T))."""
    if not f:
        return ()
    res: Poly = ()
    for c in reversed(f):
        res = poly_mul(F, res, g)
        if c != 0:
            res = poly_add(F, res, (c,))
    return res


def poly_deriv(F: FiniteField, a: Poly) -> Poly:
    if len(a) <= 1:
        return ()
    p = F.p
    mul_t = F.mul_tbl
    res = [0] * (len(a) - 1)
    for i in range(1, len(a)):
        m = i % p
        if m != 0 and a[i] != 0:
            res[i - 1] = mul_t[m][a[i]]
    return poly_trim(res)


def poly_hasse(F: FiniteField, a: Poly, order: int) -> Poly:
    """Compute order-th Hasse derivative D^{(order)}(a)."""
    if len(a) <= order:
        return ()
    p = F.p
    mul_t = F.mul_tbl
    res = [0] * (len(a) - order)
    for k in range(order, len(a)):
        if a[k] == 0:
            continue
        binom_mod = math.comb(k, order) % p
        if binom_mod != 0:
            res[k - order] = mul_t[binom_mod][a[k]]
    return poly_trim(res)


def poly_pow_mod(F: FiniteField, base: Poly, exp: int, mod_poly: Poly) -> Poly:
    res: Poly = (1,)
    b = poly_mod(F, base, mod_poly)
    while exp > 0:
        if exp & 1:
            res = poly_mod(F, poly_mul(F, res, b), mod_poly)
        b = poly_mod(F, poly_mul(F, b, b), mod_poly)
        exp >>= 1
    return res


def poly_resultant(F: FiniteField, f: Poly, g: Poly) -> int:
    if not f or not g:
        return 0
    df = poly_deg(f)
    dg = poly_deg(g)
    if df == 0 and dg == 0:
        return 1
    if df == 0:
        return F.pow_elem(f[0], dg)
    if dg == 0:
        return F.pow_elem(g[0], df)
    res = 1
    mul_t = F.mul_tbl
    neg_one = F.p - 1
    a, b = f, g
    while True:
        da = poly_deg(a)
        db = poly_deg(b)
        if db == 0:
            return mul_t[res][F.pow_elem(b[0], da)]
        _, r = poly_divmod(F, a, b)
        if not r:
            return 0
        dr = poly_deg(r)
        if (da * db) & 1:
            res = mul_t[res][neg_one]
        res = mul_t[res][F.pow_elem(b[-1], da - dr)]
        a, b = b, r


def poly_discriminant(F: FiniteField, f: Poly) -> int:
    d = poly_deg(f)
    assert d >= 1 and f[-1] == 1
    df = poly_deriv(F, f)
    if not df:
        return 0
    res = poly_resultant(F, f, df)
    if ((d * (d - 1)) // 2) & 1:
        return F.neg_tbl[res]
    return res


def mu_pellet_stickelberger(F: FiniteField, f: Poly) -> int:
    d = poly_deg(f)
    if d < 0:
        return 0
    if d == 0:
        return 1
    df = poly_deriv(F, f)
    if not df or poly_deg(poly_gcd(F, f, df)) > 0:
        return 0
    disc = poly_discriminant(F, f)
    assert disc != 0
    sign_d = -1 if (d & 1) else 1
    return sign_d * F.chi_tbl[disc]


def mu_ddf_exact(F: FiniteField, f: Poly) -> int:
    d = poly_deg(f)
    if d < 0:
        return 0
    if d == 0:
        return 1
    q = F.q
    work = f
    x_poly: Poly = (0, 1)
    x_qpow: Poly = x_poly
    num_factors = 0
    k = 1
    while poly_deg(work) >= 2 * k:
        x_qpow = poly_pow_mod(F, poly_mod(F, x_qpow, work), q, work)
        diff = poly_sub(F, x_qpow, poly_mod(F, x_poly, work))
        g = poly_gcd(F, work, diff)
        dg = poly_deg(g)
        if dg > 0:
            if dg % k != 0:
                return 0
            work, rem = poly_divmod(F, work, g)
            assert not rem
            if poly_deg(poly_gcd(F, work, g)) > 0:
                return 0
            num_factors += dg // k
            if poly_deg(work) == 0:
                break
        k += 1
    if poly_deg(work) > 0:
        num_factors += 1
    return -1 if (num_factors & 1) else 1


def poly_to_int(F: FiniteField, f: Poly) -> int:
    q = F.q
    val = 0
    for c in reversed(f):
        val = val * q + c
    return val


def int_to_poly(F: FiniteField, idx: int) -> Poly:
    if idx == 0:
        return ()
    q = F.q
    coeffs = []
    while idx > 0:
        coeffs.append(idx % q)
        idx //= q
    return tuple(coeffs)


def poly_str(f: Poly) -> str:
    if not f:
        return "0"
    terms = []
    for k in range(len(f) - 1, -1, -1):
        c = f[k]
        if c == 0:
            continue
        if k == 0:
            terms.append(str(c))
        elif k == 1:
            terms.append("T" if c == 1 else f"{c}*T")
        else:
            terms.append(f"T^{k}" if c == 1 else f"{c}*T^{k}")
    return " + ".join(terms) if terms else "0"


def build_arithmetic_tables(
    F: FiniteField, max_deg: int
) -> tuple[list[int], list[int], list[int], list[bool], list[list[Poly]]]:
    """
    Build exact tables indexed by base-q integer encoding for monic polynomials
    of degree 0..max_deg in F[T]:
      mu_tbl[idx], lam_tbl[idx], omega_tbl[idx], is_irred[idx], primes_by_deg[d]
    Non-monic indices have 0 (and is_irred False).
    """
    q = F.q
    N = q ** (max_deg + 1)
    is_irred = [False] * N
    # Mark all monics of deg 1..max_deg initially True, then sieve composites
    pow_q = [q ** d for d in range(max_deg + 2)]
    for d in range(1, max_deg + 1):
        start, end = pow_q[d], 2 * pow_q[d]
        for idx in range(start, end):
            is_irred[idx] = True

    poly_cache = [int_to_poly(F, idx) for idx in range(N)]

    for d in range(1, max_deg // 2 + 1):
        for p_idx in range(pow_q[d], 2 * pow_q[d]):
            if not is_irred[p_idx]:
                continue
            p_poly = poly_cache[p_idx]
            max_q_deg = max_deg - d
            for dq in range(d, max_q_deg + 1):
                q_start = p_idx if dq == d else pow_q[dq]
                q_end = 2 * pow_q[dq]
                for q_idx in range(q_start, q_end):
                    prod_poly = poly_mul(F, p_poly, poly_cache[q_idx])
                    prod_idx = poly_to_int(F, prod_poly)
                    is_irred[prod_idx] = False

    primes_by_deg: list[list[Poly]] = [[] for _ in range(max_deg + 1)]
    primes_idx: list[int] = []
    for d in range(1, max_deg + 1):
        for idx in range(pow_q[d], 2 * pow_q[d]):
            if is_irred[idx]:
                primes_by_deg[d].append(poly_cache[idx])
                primes_idx.append(idx)

    mu_tbl = [0] * N
    lam_tbl = [0] * N
    omega_tbl = [0] * N
    mu_tbl[1] = 1

    # Prime powers for Lambda
    for p_idx in primes_idx:
        p_poly = poly_cache[p_idx]
        dp = poly_deg(p_poly)
        cur = p_poly
        while poly_deg(cur) <= max_deg:
            lam_tbl[poly_to_int(F, cur)] = dp
            cur = poly_mul(F, cur, p_poly)

    # Reverse DP over primes in increasing index order for exact mu and Omega
    for p_idx in primes_idx:
        p_poly = poly_cache[p_idx]
        dp = poly_deg(p_poly)
        max_m_deg = max_deg - dp
        for dm in range(max_m_deg, -1, -1):
            m_start, m_end = pow_q[dm], 2 * pow_q[dm]
            for m_idx in range(m_end - 1, m_start - 1, -1):
                if m_idx > 1 and omega_tbl[m_idx] == 0:
                    continue
                m_poly = poly_cache[m_idx]
                pk = p_poly
                k = 1
                while dp * k + dm <= max_deg:
                    pm_poly = poly_mul(F, m_poly, pk)
                    pm_idx = poly_to_int(F, pm_poly)
                    omega_tbl[pm_idx] = omega_tbl[m_idx] + k
                    mu_tbl[pm_idx] = -mu_tbl[m_idx] if k == 1 else 0
                    pk = poly_mul(F, pk, p_poly)
                    k += 1

    return mu_tbl, lam_tbl, omega_tbl, is_irred, primes_by_deg


def verify_tables(F: FiniteField, mu_tbl: list[int], max_check_deg: int) -> int:
    q = F.q
    checked = 0
    for d in range(1, max_check_deg + 1):
        start, end = q ** d, 2 * (q ** d)
        for idx in range(start, end):
            f = int_to_poly(F, idx)
            m_tbl = mu_tbl[idx]
            m_ps = mu_pellet_stickelberger(F, f)
            m_ddf = mu_ddf_exact(F, f)
            assert m_tbl == m_ps == m_ddf, (
                f"Table mismatch on {F.name} {poly_str(f)}: tbl={m_tbl}, ps={m_ps}, ddf={m_ddf}"
            )
            checked += 1
    return checked


# ==============================================================================
# PART 1: BIRATIONAL & PULLBACK SYMMETRIES
# ==============================================================================

def run_part1_birational(
    F3: FiniteField,
    F5: FiniteField,
    mu3: list[int],
    is_irred3: list[bool],
    primes3: list[list[Poly]],
    mu5: list[int],
) -> None:
    print("\n" + "=" * 78)
    print("PART 1: BIRATIONAL, PULLBACK & OPERATOR SYMMETRIES")
    print("=" * 78)

    # ------------------------------------------------------------------
    # (1A) Artin-Schreier Pullback F(T^3 - T) over F_3
    # ------------------------------------------------------------------
    print("\n--- [1A] Artin-Schreier Pullback F(T^3 - T) vs F(T^3 + T) over F_3 ---")
    as_poly: Poly = (0, 2, 0, 1)      # T^3 - T mod 3
    non_as_poly: Poly = (0, 1, 0, 1)  # T^3 + T mod 3

    for d in [1, 2, 3, 4]:
        sqf_total = 0
        nsqf_total = 0
        as_preserve = 0
        as_flip = 0
        as_zero_on_sqf = 0
        nsqf_became_sqf = 0
        tr0_split = Counter()
        trnz_split = Counter()
        non_as_by_mu = Counter()

        start, end = 3 ** d, 2 * (3 ** d)
        for idx in range(start, end):
            f = int_to_poly(F3, idx)
            mf = mu3[idx]
            g_as = poly_compose(F3, f, as_poly)
            mg_as = mu3[poly_to_int(F3, g_as)] if 3 * d <= 9 else mu_pellet_stickelberger(F3, g_as)
            if 3 * d <= 12 and d == 4:
                # Double-check deg 12 Pellet-Stickelberger with independent DDF
                assert mg_as == mu_ddf_exact(F3, g_as)

            if mf == 0:
                nsqf_total += 1
                if mg_as != 0:
                    nsqf_became_sqf += 1
            else:
                sqf_total += 1
                if mg_as == 0:
                    as_zero_on_sqf += 1
                elif mg_as == mf:
                    as_preserve += 1
                else:
                    as_flip += 1

                # Trace coeff: for monic deg d, sum of roots alpha is -f_{d-1} mod 3
                tr_f = (-f[d - 1]) % 3
                if is_irred3[idx]:
                    # Check whether P(T^3 - T) is irreducible (deg 3d) or splits into 3 factors
                    is_p_as_irred = (
                        is_irred3[poly_to_int(F3, g_as)]
                        if 3 * d <= 9
                        else (poly_deg(poly_gcd(F3, g_as, poly_sub(F3, poly_pow_mod(F3, (0, 1), 3 ** d, g_as), (0, 1)))) == 0)
                    )
                    if tr_f == 0:
                        tr0_split["3_factors" if not is_p_as_irred else "1_irred"] += 1
                    else:
                        trnz_split["3_factors" if not is_p_as_irred else "1_irred"] += 1

                # Compare with non-Artin-Schreier T^3 + T
                g_nas = poly_compose(F3, f, non_as_poly)
                mg_nas = mu3[poly_to_int(F3, g_nas)] if 3 * d <= 9 else mu_pellet_stickelberger(F3, g_nas)
                non_as_by_mu[(mf, mg_nas)] += 1

        print(
            f"  deg(F)={d} (deg(F(T^3-T))={3*d:2d}): sqf={sqf_total:3d} -> "
            f"preserve={as_preserve:3d}, flip={as_flip:3d}, sqf_lost={as_zero_on_sqf} | "
            f"nsqf={nsqf_total:2d} (became_sqf={nsqf_became_sqf})"
        )
        print(
            f"    Irred splitting: Tr=0 -> {dict(tr0_split)}, Tr!=0 -> {dict(trnz_split)} | "
            f"F(T^3+T) pairs (mu(F),mu(G)): {dict(sorted(non_as_by_mu.items()))}"
        )

    # Check Artin-Schreier F(T^5 - T) over F_5 for deg 1..2 (deg 5..10)
    as5_poly: Poly = (0, 4, 0, 0, 0, 1)  # T^5 - T mod 5
    for d in [1, 2]:
        pres5, flip5, sqf5 = 0, 0, 0
        for idx in range(5 ** d, 2 * (5 ** d)):
            f = int_to_poly(F5, idx)
            mf = mu5[idx]
            if mf == 0:
                continue
            sqf5 += 1
            g = poly_compose(F5, f, as5_poly)
            mg = mu5[poly_to_int(F5, g)] if 5 * d <= 6 else mu_pellet_stickelberger(F5, g)
            if mg == mf:
                pres5 += 1
            else:
                flip5 += 1
        print(f"  [F_5 check] F(T^5-T) deg(F)={d} (deg={5*d:2d}): sqf={sqf5:2d}, preserve={pres5}, flip={flip5}")

    # Shift interaction on Artin-Schreier subspace at deg = 9 (F deg 3 -> F(T^3 - T) deg 9)
    print("  Shift correlation E[mu(F(T^3-T)) * mu(F(T^3-T) + h)] over all M_3(F_3) (deg=9, |M_3|=27):")
    shifts_deg9: list[tuple[str, Poly]] = [
        ("1", (1,)),
        ("T", (0, 1)),
        ("T^2 + 1", (1, 0, 1)),
        ("T^3 - T", (0, 2, 0, 1)),
        ("T^3 - T + 1", (1, 2, 0, 1)),
        ("(T^3 - T)^2", (0, 0, 1, 0, 2, 0, 1)),
    ]
    for h_name, h_poly in shifts_deg9:
        tot, sqf_pairs, s_mu = 0, 0, 0
        for idx in range(27, 54):
            f = int_to_poly(F3, idx)
            g = poly_compose(F3, f, as_poly)
            gh = poly_add(F3, g, h_poly)
            mg = mu3[poly_to_int(F3, g)]
            mgh = mu3[poly_to_int(F3, gh)]
            tot += 1
            if mg != 0 and mgh != 0:
                sqf_pairs += 1
                s_mu += mg * mgh
        print(f"    h={h_name:14s}: sqf_pairs={sqf_pairs:2d}/{tot}, sum_mu_prod={s_mu:+3d}, mean={s_mu/tot:+.4f}")

    # ------------------------------------------------------------------
    # (1B) Kummer Quadratic Pullback F(T^2) over F_3 and F_5
    # ------------------------------------------------------------------
    print("\n--- [1B] Kummer Quadratic Pullback F(T^2) over F_3 (deg 1..4) and F_5 (deg 1..3) ---")
    for label, Fq, mu_q, max_d in [("F_3", F3, mu3, 4), ("F_5", F5, mu5, 3)]:
        q = Fq.q
        chi_m1 = Fq.chi_tbl[q - 1]
        t2_poly: Poly = (0, 0, 1)  # T^2
        total_checked = 0
        mismatches = 0
        by_mu_dep = Counter()
        for d in range(1, max_d + 1):
            for idx in range(q ** d, 2 * (q ** d)):
                f = int_to_poly(Fq, idx)
                mf = mu_q[idx]
                g = poly_compose(Fq, f, t2_poly)
                mg = mu_q[poly_to_int(Fq, g)]
                f0 = f[0] if f else 0
                pred = (mf * mf) * ((chi_m1 ** d) * Fq.chi_tbl[f0] if f0 != 0 else 0)
                total_checked += 1
                if mg != pred:
                    mismatches += 1
                if mf != 0 and f0 != 0:
                    by_mu_dep[(mf, mg)] += 1
        print(
            f"  {label} (deg F = 1..{max_d}, deg F(T^2) <= {2*max_d}): "
            f"checked={total_checked}, identity_mismatches={mismatches} | "
            f"(mu(F), mu(F(T^2))) counts={dict(sorted(by_mu_dep.items()))}"
        )

    # Shift interaction F(T^2) + h in F_3 (deg F = 4 -> deg 8) and F_5 (deg F = 3 -> deg 6)
    print("  Kummer Shift F(T^2) + h (F_3 at deg=8, |M_4|=81; F_5 at deg=6, |M_3|=125):")
    for label, Fq, mu_q, d_base, shifts_k in [
        ("F_3", F3, mu3, 4, [("1 (even)", (1,)), ("T (odd)", (0, 1)), ("T+1", (1, 1)), ("T^2 (even)", (0, 0, 1)), ("T^3+T (odd)", (0, 1, 0, 1))]),
        ("F_5", F5, mu5, 3, [("1 (even)", (1,)), ("T (odd)", (0, 1)), ("T+1", (1, 1)), ("T^2 (even)", (0, 0, 1))]),
    ]:
        q = Fq.q
        t2_poly = (0, 0, 1)
        for h_name, h_poly in shifts_k:
            tot, sqf_pairs, s_prod = 0, 0, 0
            by_chi_f0 = Counter()
            for idx in range(q ** d_base, 2 * (q ** d_base)):
                f = int_to_poly(Fq, idx)
                g = poly_compose(Fq, f, t2_poly)
                gh = poly_add(Fq, g, h_poly)
                mg = mu_q[poly_to_int(Fq, g)]
                mgh = mu_q[poly_to_int(Fq, gh)]
                tot += 1
                if mg != 0 and mgh != 0:
                    sqf_pairs += 1
                    s_prod += mg * mgh
                if mgh != 0 and f[0] != 0:
                    by_chi_f0[Fq.chi_tbl[f[0]]] += mgh
            print(
                f"    {label} h={h_name:13s}: sqf_pairs={sqf_pairs:3d}/{tot}, "
                f"E[mu(F(T^2))mu(+h)]={s_prod/tot:+.4f}, "
                f"sum(mu(+h)|chi(F(0))=+1/-1)={{+1:{by_chi_f0[1]:+d}, -1:{by_chi_f0[-1]:+d}}}"
            )

    # ------------------------------------------------------------------
    # (1C) PGL_2(F_3) & GL_2(F_5) Mobius Fractional Linear Transforms
    # ------------------------------------------------------------------
    print("\n--- [1C] GL_2 / PGL_2 Mobius Fractional Linear Transforms ---")

    def mobius_apply(Fq: FiniteField, f: Poly, a: int, b: int, c: int, d_mat: int) -> tuple[Poly, int]:
        """Compute (cT + d)^n * F((aT + b)/(cT + d)) = sum f_k (aT+b)^k (cT+d)^{n-k}."""
        n = poly_deg(f)
        lin1: Poly = poly_trim([b, a])
        lin2: Poly = poly_trim([d_mat, c])
        # Precompute powers of lin1 and lin2
        p1: list[Poly] = [(1,)]
        p2: list[Poly] = [(1,)]
        for _ in range(n):
            p1.append(poly_mul(Fq, p1[-1], lin1))
            p2.append(poly_mul(Fq, p2[-1], lin2))
        acc: Poly = ()
        for k, fk in enumerate(f):
            if fk == 0:
                continue
            term = poly_scale(Fq, poly_mul(Fq, p1[k], p2[n - k]), fk)
            acc = poly_add(Fq, acc, term)
        lc = acc[-1] if acc else 0
        return poly_monic(Fq, acc), lc

    for label, Fq, mu_q, deg_range in [("F_3", F3, mu3, [2, 3, 4, 5]), ("F_5", F5, mu5, [2, 3])]:
        q = Fq.q
        mats: list[tuple[int, int, int, int, int]] = []
        for a in range(q):
            for b in range(q):
                for c in range(q):
                    for dm in range(q):
                        det = (a * dm - b * c) % q
                        if det != 0:
                            mats.append((a, b, c, dm, det))

        tot_tf = 0
        fwd_mismatches = 0
        inv_mismatches = 0
        cocycle_by_det_and_root = Counter()
        lc_weighted_by_det_and_root = Counter()

        for deg_f in deg_range:
            for idx in range(q ** deg_f, 2 * (q ** deg_f)):
                mf = mu_q[idx]
                if mf == 0:
                    continue
                f = int_to_poly(Fq, idx)
                for a, b, c, dm, det in mats:
                    tot_tf += 1
                    # Forward transform: (cT + d)^n * F((aT + b)/(cT + d))
                    fg, lc = mobius_apply(Fq, f, a, b, c, dm)
                    mfg = mu_q[poly_to_int(Fq, fg)]
                    ratio = mfg // mf  # +/- 1
                    is_root_inf = 0 if c == 0 else (1 if poly_eval(Fq, f, Fq.mul_tbl[a][Fq.inv_tbl[c]]) == 0 else 0)
                    pred_fwd = -1 if is_root_inf else 1
                    if ratio != pred_fwd:
                        fwd_mismatches += 1
                    is_neg_dc_root = 0 if c == 0 else (1 if poly_eval(Fq, f, Fq.mul_tbl[Fq.neg_tbl[dm]][Fq.inv_tbl[c]]) == 0 else 0)
                    cocycle_by_det_and_root[(Fq.chi_tbl[det], is_root_inf, is_neg_dc_root, ratio)] += 1
                    lc_weighted_by_det_and_root[(Fq.chi_tbl[det], is_root_inf, ratio * Fq.chi_tbl[lc])] += 1

                    # Dual / right action: (-cT + a)^n * F((dT - b)/(-cT + a)), drops deg iff F(-d/c)=0
                    f_inv_g, _ = mobius_apply(Fq, f, dm, Fq.neg_tbl[b], Fq.neg_tbl[c], a)
                    m_inv_g = mu_q[poly_to_int(Fq, f_inv_g)]
                    pred_inv = -1 if is_neg_dc_root else 1
                    if (m_inv_g // mf) != pred_inv:
                        inv_mismatches += 1

        print(
            f"  {label} (|GL_2|={len(mats)}, degs={deg_range}): total_transforms={tot_tf}, "
            f"fwd_law_mismatches={fwd_mismatches}, inv_law_mismatches={inv_mismatches}"
        )
        print(
            f"    Fwd ratio by (chi(det), F(a/c)==0, F(-d/c)==0, ratio): "
            f"{dict(sorted(cocycle_by_det_and_root.items()))}"
        )
        print(
            f"    Fwd lc-weighted chi(lc)*ratio by (chi(det), F(a/c)==0, val): "
            f"{dict(sorted(lc_weighted_by_det_and_root.items()))}"
        )

    # ------------------------------------------------------------------
    # (1D) Frobenius / Hasse-D^{(3)} Operator Invariants over F_3 (deg 2..7)
    # ------------------------------------------------------------------
    print("\n--- [1D] F_3 Operator Invariants & Exact Polynomial Degree Audit (deg 2..7) ---")

    def mat_mul_mod(Fq: FiniteField, A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
        n = len(A)
        add_t, mul_t = Fq.add_tbl, Fq.mul_tbl
        C = [[0] * n for _ in range(n)]
        for i in range(n):
            Ai = A[i]
            Ci = C[i]
            for k in range(n):
                aik = Ai[k]
                if aik == 0:
                    continue
                Bk = B[k]
                for j in range(n):
                    if Bk[j] != 0:
                        Ci[j] = add_t[Ci[j]][mul_t[aik][Bk[j]]]
        return C

    def mat_det(Fq: FiniteField, M: list[list[int]]) -> int:
        n = len(M)
        A = [row[:] for row in M]
        det = 1
        mul_t, sub_t, inv_t, neg_t = Fq.mul_tbl, Fq.sub_tbl, Fq.inv_tbl, Fq.neg_tbl
        for col in range(n):
            piv = -1
            for r in range(col, n):
                if A[r][col] != 0:
                    piv = r
                    break
            if piv == -1:
                return 0
            if piv != col:
                A[col], A[piv] = A[piv], A[col]
                det = neg_t[det]
            pv = A[col][col]
            det = mul_t[det][pv]
            inv_pv = inv_t[pv]
            for r in range(col + 1, n):
                if A[r][col] != 0:
                    factor = mul_t[A[r][col]][inv_pv]
                    for c in range(col, n):
                        A[r][c] = sub_t[A[r][c]][mul_t[factor][A[col][c]]]
        return det

    def charpoly_coeffs(Fq: FiniteField, M: list[list[int]]) -> tuple[int, ...]:
        """Exact Faddeev-LeVerrier / Hessenberg? No: Lagrange interpolation on d+1?
        Wait: p=3 < d, so compute det(lambda I - M) directly in F_3[lambda] via Faddeev doesn't work when p | k!
        Use exact Krylov / Hessenberg elimination in F_3[T] or polynomial matrix determinant?
        For d <= 7, exact similarity to Frobenius/companion block or bare polynomial det(xI - M) is tiny!"""
        d = len(M)
        # Bare polynomial-matrix Gaussian elimination over F_3[lambda]? Even simpler:
        # Represent entries as small polynomials over F_3? No, determinant via Berkowitz/Samuelson
        # is division-free and works in ANY characteristic!
        # Let's implement clean O(d^4) Samuelson-Berkowitz algorithm (division-free!).
        add_t, mul_t, sub_t = Fq.add_tbl, Fq.mul_tbl, Fq.sub_tbl
        # Berkowitz builds charpoly of leading principal submatrices from 1x1 up to dxd
        # Wait: standard Berkowitz goes bottom-up: p_n(x) = C_n * ... * C_1
        # At step k (submatrix of size m = d - k, k from d-1 down to 0):
        # We maintain vector v of coeffs of current charpoly (deg 0..m-1 -> length m+1, monic).
        # Let's write simple recursive or iterative Berkowitz:
        p = Fq.p
        cur_poly = [1]  # for 0x0 matrix, det(xI - M) = 1
        # Build from size 1 to d (taking top-left kxk submatrices):
        for m in range(1, d + 1):
            # New row r = m-1: C = row(0..m-2) of M[m-1], R = col(0..m-2) of M[:m-1][m-1], a = M[m-1][m-1]
            # Wait: in Berkowitz, Toeplitz matrix T_m maps poly(A_{m-1}) of len m to poly(A_m) of len m+1!
            # Entries of lower-triangular Toeplitz T_m (size (m+1) x m):
            # t_0 = 1, t_1 = -a, t_2 = -(R . C), t_{j} = -(R . A_{m-1}^{j-2} . C) for j >= 2!
            a_mm = M[m - 1][m - 1]
            t_vec = [0] * (m + 1)
            t_vec[0] = 1
            t_vec[1] = Fq.neg_tbl[a_mm]
            if m > 1:
                R = [M[m - 1][j] for j in range(m - 1)]
                C = [M[i][m - 1] for i in range(m - 1)]
                # Iteratively compute v = A_{m-1}^{k} * C
                v = C[:]
                for j in range(2, m + 1):
                    dot = 0
                    for idx_r in range(m - 1):
                        dot = add_t[dot][mul_t[R[idx_r]][v[idx_r]]]
                    t_vec[j] = Fq.neg_tbl[dot]
                    if j < m:
                        nv = [0] * (m - 1)
                        for r_i in range(m - 1):
                            s = 0
                            row_r = M[r_i]
                            for c_i in range(m - 1):
                                s = add_t[s][mul_t[row_r[c_i]][v[c_i]]]
                            nv[r_i] = s
                        v = nv
            # Multiply Toeplitz (m+1) x m by cur_poly (len m): convolution!
            nxt = [0] * (m + 1)
            for i in range(m + 1):
                ti = t_vec[i]
                if ti == 0:
                    continue
                for j in range(m):
                    if i + j <= m:
                        nxt[i + j] = add_t[nxt[i + j]][mul_t[ti][cur_poly[j]]]
            cur_poly = nxt
        # cur_poly is [1, -e_1, +e_2, -e_3, ...]
        return tuple(cur_poly)

    # Sanity-check Berkowitz charpoly against mat_det(M) and -trace(M) on random/sample matrices
    def mult_matrix(Fq: FiniteField, g: Poly, f: Poly) -> list[list[int]]:
        d = poly_deg(f)
        M = [[0] * d for _ in range(d)]
        cur = poly_mod(Fq, g, f)
        for col in range(d):
            for row, val in enumerate(cur):
                M[row][col] = val
            if col + 1 < d:
                # Multiply cur by T mod f
                shifted: Poly = (0,) + cur
                cur = poly_mod(Fq, shifted, f)
        return M

    def frob_matrix(Fq: FiniteField, f: Poly) -> list[list[int]]:
        d = poly_deg(f)
        M = [[0] * d for _ in range(d)]
        t_q = poly_pow_mod(Fq, (0, 1), Fq.q, f)
        cur: Poly = (1,)
        for col in range(d):
            for row, val in enumerate(cur):
                M[row][col] = val
            if col + 1 < d:
                cur = poly_mod(Fq, poly_mul(Fq, cur, t_q), f)
        return M

    def trace_of_mult(M: list[list[int]]) -> int:
        return sum(M[i][i] for i in range(len(M))) % 3

    def trace_gram_matrix(Fq: FiniteField, f: Poly) -> list[list[int]]:
        d = poly_deg(f)
        # Compute Tr(T^k) for k = 0..2d-2 via mult_matrix of T^k
        traces = [0] * (2 * d - 1)
        cur: Poly = (1,)
        for k in range(2 * d - 1):
            Mk = mult_matrix(Fq, cur, f)
            traces[k] = trace_of_mult(Mk)
            cur = poly_mod(Fq, (0,) + cur, f)
        G = [[0] * d for _ in range(d)]
        for i in range(d):
            for j in range(d):
                G[i][j] = traces[i + j]
        return G

    op_names = [
        "Phi_3 (x -> x^3 mod f)",
        "TraceGram Tr(T^(i+j))",
        "M_{f'}",
        "M_{T D^(3)f / f'}",
        "M_{D^(3)f / f'}",
        "M_{T f'' / f'}",
        "M_{f'' / f'}",
        "M_{T^2 f'' / f'}",
    ]
    stat_by_op: dict[str, dict[str, int]] = {
        name: {"tot": 0, "det_zero": 0, "chi_det_eq_chi_disc": 0, "chi_det_eq_neg": 0, "charpoly_collisions": 0}
        for name in op_names
    }

    for d in range(2, 8):
        cp_seen: dict[str, dict[tuple[int, ...], set[int]]] = {name: defaultdict(set) for name in op_names}
        for idx in range(3 ** d, 2 * (3 ** d)):
            mf = mu3[idx]
            if mf == 0:
                continue
            f = int_to_poly(F3, idx)
            chi_disc = (-1 if (d & 1) else 1) * mf  # in {+1, -1}
            fp = poly_deriv(F3, f)
            _, inv_fp, _ = poly_egcd(F3, fp, f)  # inv_fp * fp = 1 mod f
            fpp = poly_deriv(F3, fp)
            d3 = poly_hasse(F3, f, 3)

            g_td3 = poly_mod(F3, poly_mul(F3, (0, 1), poly_mul(F3, d3, inv_fp)), f)
            g_d3 = poly_mod(F3, poly_mul(F3, d3, inv_fp), f)
            g_tfpp = poly_mod(F3, poly_mul(F3, (0, 1), poly_mul(F3, fpp, inv_fp)), f)
            g_fpp = poly_mod(F3, poly_mul(F3, fpp, inv_fp), f)
            g_t2fpp = poly_mod(F3, poly_mul(F3, (0, 0, 1), poly_mul(F3, fpp, inv_fp)), f)

            mats_for_f = [
                ("Phi_3 (x -> x^3 mod f)", frob_matrix(F3, f)),
                ("TraceGram Tr(T^(i+j))", trace_gram_matrix(F3, f)),
                ("M_{f'}", mult_matrix(F3, fp, f)),
                ("M_{T D^(3)f / f'}", mult_matrix(F3, g_td3, f)),
                ("M_{D^(3)f / f'}", mult_matrix(F3, g_d3, f)),
                ("M_{T f'' / f'}", mult_matrix(F3, g_tfpp, f)),
                ("M_{f'' / f'}", mult_matrix(F3, g_fpp, f)),
                ("M_{T^2 f'' / f'}", mult_matrix(F3, g_t2fpp, f)),
            ]

            for name, M in mats_for_f:
                st = stat_by_op[name]
                st["tot"] += 1
                cp = charpoly_coeffs(F3, M)
                det_m = mat_det(F3, M)
                sign_cp_det = (-1 if (d & 1) else 1) * (1 if cp[-1] == 1 else (2 if cp[-1] == 2 else 0))
                assert det_m == (sign_cp_det % 3), f"Berkowitz mismatch on {name}, d={d}"
                if det_m == 0:
                    st["det_zero"] += 1
                else:
                    chi_det = F3.chi_tbl[det_m]
                    if chi_det == chi_disc:
                        st["chi_det_eq_chi_disc"] += 1
                    else:
                        st["chi_det_eq_neg"] += 1
                cp_seen[name][cp].add(chi_disc)

        for name in op_names:
            cols = sum(1 for vals in cp_seen[name].values() if len(vals) > 1)
            stat_by_op[name]["charpoly_collisions"] += cols

    print("  Exhaustive F_3 squarefree deg 2..7 (2,184 polys total):")
    print("  Operator                 |  tot | det=0 | chi(det)=+chi(D) | chi(det)=-chi(D) | charpoly_collisions")
    for name in op_names:
        st = stat_by_op[name]
        print(
            f"  {name:24s} | {st['tot']:4d} | {st['det_zero']:5d} | "
            f"{st['chi_det_eq_chi_disc']:16d} | {st['chi_det_eq_neg']:16d} | {st['charpoly_collisions']:19d}"
        )

    # Check exact F_3-polynomial algebraic degree of mu(f) on M_n(F_3) for n = 2..5
    print("  Reduced F_3-polynomial algebraic degree of mu(f) = (-1)^n * Disc(f) mod (x_j^3 - x_j):")
    for n in [2, 3, 4, 5]:
        N = 3 ** n
        # Build vector of mu(T^n + u) mod 3 for u in 0..3^n-1
        vals = [mu3[N + u] % 3 for u in range(N)]
        # Verify (-1)^n * Disc(f) mod 3 matches mu(f) mod 3 on ALL 3^n monics (incl. non-squarefree!)
        disc_mismatches = 0
        for u in range(N):
            f = int_to_poly(F3, N + u)
            disc_mod3 = ((-1 if (n & 1) else 1) * poly_discriminant(F3, f)) % 3
            if disc_mod3 != vals[u]:
                disc_mismatches += 1
        # Fast 1D ternary transform on each coordinate to recover coefficients of prod_i x_i^{e_i} (e_i in 0,1,2):
        # For 1D g(0), g(1), g(2): g(x) = c0 + c1*x + c2*x^2 mod 3
        # c0 = g(0), c1 = (g(2)*2 + g(1)*1)? Check:
        # g(1) = c0 + c1 + c2; g(2) = c0 + 2c1 + c2 => g(1)-g(2) = 2c1 => c1 = 2(g(1)-g(2)) = (g(2)-g(1)) mod 3!
        # Wait: 2*(g(1)-g(2)) = 2*2c1 = c1 mod 3; and c2 = g(1)+g(2)-2c0 = g(1)+g(2)+c0 mod 3!
        coeffs = vals[:]
        stride = 1
        for _ in range(n):
            block = stride * 3
            for base in range(0, N, block):
                for j in range(stride):
                    g0 = coeffs[base + j]
                    g1 = coeffs[base + j + stride]
                    g2 = coeffs[base + j + 2 * stride]
                    c0 = g0
                    c1 = (g2 - g1) % 3
                    c2 = (g0 + g1 + g2) % 3
                    coeffs[base + j] = c0
                    coeffs[base + j + stride] = c1
                    coeffs[base + j + 2 * stride] = c2
            stride = block
        max_tot_deg = 0
        deg_counts = Counter()
        for idx_m, c in enumerate(coeffs):
            if c == 0:
                continue
            tmp = idx_m
            tot_d = 0
            for _ in range(n):
                tot_d += tmp % 3
                tmp //= 3
            deg_counts[tot_d] += 1
            if tot_d > max_tot_deg:
                max_tot_deg = tot_d
        top_degs = {k: deg_counts[k] for k in sorted(deg_counts) if k >= max(0, max_tot_deg - 3)}
        print(
            f"    n={n}: disc_mod3_all_monics_mismatches={disc_mismatches}, "
            f"max_F3_poly_deg={max_tot_deg} (theoretical 2n-2={2*n-2}, full_space_max={2*n}), "
            f"nz_monomials={sum(deg_counts.values())}/{N}, top_degs={top_degs}"
        )


# ==============================================================================
# PART 2: ADDITIVE COMBINATORICS — GOWERS U^2, U^3 & PARITY ADVERSARIES IN F_3^n
# ==============================================================================

def fft_zomega_f3_flat(ra: list[int], rb: list[int], n: int) -> tuple[list[int], list[int]]:
    """
    Exact radix-3 multidimensional DFT over F_3^n in Z[omega], omega = e^{2*pi*i/3}.
    Element (ra[i], rb[i]) represents ra[i] + rb[i]*omega.
    """
    a = ra[:]
    b = rb[:]
    N = len(a)
    stride = 1
    for _ in range(n):
        block = stride * 3
        for base in range(0, N, block):
            for j in range(stride):
                i0 = base + j
                i1 = i0 + stride
                i2 = i1 + stride
                a0, b0 = a[i0], b[i0]
                a1, b1 = a[i1], b[i1]
                a2, b2 = a[i2], b[i2]
                a[i0] = a0 + a1 + a2
                b[i0] = b0 + b1 + b2
                a[i1] = a0 + (b1 - a1) - b2
                b[i1] = b0 - a1 + (a2 - b2)
                a[i2] = a0 - b1 + (b2 - a2)
                b[i2] = b0 + (a1 - b1) - a2
        stride = block
    return a, b


def gowers_u2_u3_exact(vec_int: list[int], n: int) -> tuple[float, float, float, float]:
    """
    Compute exact:
      - u2_norm = ||phi||_{U^2}
      - u3_norm = ||phi||_{U^3}
      - max_lin_bias = max_{gamma != 0} |hat phi(gamma)| / N
      - three_ap = E_{x,d}[phi(x) phi(x+d) phi(x+2d)]
    for integer-valued phi: F_3^n -> Z, using Z[omega] FFT and h <-> -h symmetry.
    """
    N = 3 ** n
    assert len(vec_int) == N
    zeros = [0] * N
    ha, hb = fft_zomega_f3_flat(vec_int, zeros, n)

    sum_pow4 = 0
    max_nontriv_sq = 0
    sum_cube_real = 0
    for idx in range(N):
        a = ha[idx]
        b = hb[idx]
        norm2 = a * a - a * b + b * b
        sum_pow4 += norm2 * norm2
        if idx != 0 and norm2 > max_nontriv_sq:
            max_nontriv_sq = norm2
        c2 = a * a - b * b
        d2 = 2 * a * b - b * b
        a3 = c2 * a - d2 * b
        b3 = c2 * b + d2 * a - d2 * b
        sum_cube_real += 2 * a3 - b3

    u2_norm = (sum_pow4 / (N ** 4)) ** 0.25
    max_lin_bias = math.sqrt(max_nontriv_sq) / N
    three_ap = (sum_cube_real / 2.0) / (N ** 3)

    add_idx = _get_f3_add_table(n)
    neg_map = _get_f3_neg_table(n)
    sum_u3_num = 0
    for h in range(N):
        nh = neg_map[h]
        if h > nh:
            continue
        mult = 1 if h == nh else 2
        add_h = add_idx[h]
        delta_h = [vec_int[x] * vec_int[add_h[x]] for x in range(N)]
        da, db = fft_zomega_f3_flat(delta_h, zeros, n)
        s4_h = 0
        for idx in range(N):
            a = da[idx]
            b = db[idx]
            n2 = a * a - a * b + b * b
            s4_h += n2 * n2
        sum_u3_num += mult * s4_h

    u3_norm = (sum_u3_num / (N ** 5)) ** 0.125
    return u2_norm, u3_norm, max_lin_bias, three_ap


_F3_ADD_CACHE: dict[int, list[list[int]]] = {}
_F3_NEG_CACHE: dict[int, list[int]] = {}


def _get_f3_neg_table(n: int) -> list[int]:
    if n in _F3_NEG_CACHE:
        return _F3_NEG_CACHE[n]
    add_tbl = _get_f3_add_table(n)
    N = 3 ** n
    neg = [0] * N
    for h in range(N):
        neg[h] = add_tbl[h][h]  # -h = 2*h mod 3
    _F3_NEG_CACHE[n] = neg
    return neg


def _get_f3_add_table(n: int) -> list[list[int]]:
    if n in _F3_ADD_CACHE:
        return _F3_ADD_CACHE[n]
    N = 3 ** n
    digits = []
    for x in range(N):
        d_list = []
        t = x
        for _ in range(n):
            d_list.append(t % 3)
            t //= 3
        digits.append(d_list)
    pows = [3 ** i for i in range(n)]
    tbl = [[0] * N for _ in range(N)]
    for x in range(N):
        dx = digits[x]
        row = tbl[x]
        for y in range(x, N):
            dy = digits[y]
            s = 0
            for k in range(n):
                s += ((dx[k] + dy[k]) % 3) * pows[k]
            row[y] = s
            tbl[y][x] = s
    _F3_ADD_CACHE[n] = tbl
    return tbl


def verify_gowers_bruteforce() -> None:
    """Verify FFT-based U^2, U^3, and 3-AP exactness against brute-force sums at n=2,3."""
    for n in [2, 3]:
        N = 3 ** n
        add_tbl = _get_f3_add_table(n)
        vec = [((x * x + 3 * x + 1) % 7) - 3 for x in range(N)]
        u2_fft, u3_fft, _, ap3_fft = gowers_u2_u3_exact(vec, n)

        # Brute-force U^2
        s_u2 = 0
        for x in range(N):
            for h1 in range(N):
                xh1 = add_tbl[x][h1]
                for h2 in range(N):
                    s_u2 += vec[x] * vec[xh1] * vec[add_tbl[x][h2]] * vec[add_tbl[xh1][h2]]
        u2_bf = (s_u2 / (N ** 3)) ** 0.25
        assert abs(u2_fft - u2_bf) < 1e-12, f"U2 mismatch at n={n}: {u2_fft} vs {u2_bf}"

        # Brute-force 3-AP
        s_ap3 = 0
        for x in range(N):
            for d in range(N):
                xd = add_tbl[x][d]
                x2d = add_tbl[xd][d]
                s_ap3 += vec[x] * vec[xd] * vec[x2d]
        ap3_bf = s_ap3 / (N ** 2)
        assert abs(ap3_fft - ap3_bf) < 1e-12, f"3AP mismatch at n={n}: {ap3_fft} vs {ap3_bf}"

        # Brute-force U^3 at n=2 (N=9 -> 9^4 = 6561) and n=3 (N=27 -> 27^4 = 531441)
        if n <= 3:
            s_u3 = 0
            for x in range(N):
                for h1 in range(N):
                    x1 = add_tbl[x][h1]
                    for h2 in range(N):
                        x2 = add_tbl[x][h2]
                        x12 = add_tbl[x1][h2]
                        p_base = vec[x] * vec[x1] * vec[x2] * vec[x12]
                        if p_base == 0:
                            continue
                        for h3 in range(N):
                            s_u3 += (
                                p_base
                                * vec[add_tbl[x][h3]]
                                * vec[add_tbl[x1][h3]]
                                * vec[add_tbl[x2][h3]]
                                * vec[add_tbl[x12][h3]]
                            )
            u3_bf = (s_u3 / (N ** 4)) ** 0.125
            assert abs(u3_fft - u3_bf) < 1e-12, f"U3 mismatch at n={n}: {u3_fft} vs {u3_bf}"


def run_part2_gowers(
    F3: FiniteField,
    mu3: list[int],
    lam3: list[int],
    omega3: list[int],
    is_irred3: list[bool],
) -> None:
    print("\n" + "=" * 78)
    print("PART 2: ADDITIVE COMBINATORICS — GOWERS U^2, U^3 & PARITY ADVERSARIES IN F_3^n")
    print("=" * 78)
    verify_gowers_bruteforce()
    print("  [Verified] Z[omega] radix-3 FFT U^2, U^3, and 3-AP exact against brute-force at n=2, 3 (0 error).")

    for n in [4, 5, 6, 7]:
        N = 3 ** n
        base = 3 ** n
        add_tbl = _get_f3_add_table(n)
        print(f"\n--- Degree n = {n} (|M_{n}(F_3)| = 3^{n} = {N}) ---")

        vec_I = [0] * N
        vec_Lam = [0] * N
        vec_mu = [0] * N
        vec_liouv = [0] * N

        for w in range(N):
            f_idx = base + w
            if is_irred3[f_idx]:
                vec_I[w] = n
            vec_Lam[w] = lam3[f_idx]
            vec_mu[w] = mu3[f_idx]
            vec_liouv[w] = -1 if (omega3[f_idx] & 1) else 1

        # Build nonnegative prime-free rough-even Selberg adversary:
        # P^-(F) > z_rough (z=1 for n=4,5; z=2 for n=6,7) and Omega(F) even!
        z_rough = 1 if n <= 5 else 2
        small_primes: list[Poly] = []
        for dp_s in range(1, z_rough + 1):
            for p_idx in range(3 ** dp_s, 2 * (3 ** dp_s)):
                if is_irred3[p_idx]:
                    small_primes.append(int_to_poly(F3, p_idx))
        vec_rough_even = [0] * N
        for w in range(N):
            f_idx = base + w
            if vec_liouv[w] == 1:
                f_poly = int_to_poly(F3, f_idx)
                if all(poly_mod(F3, f_poly, sp) != () for sp in small_primes):
                    vec_rough_even[w] = 2 * n

        # Build Selberg weights for both R_std = n // 2 and R_plus = n // 2 + 1
        for R in sorted({n // 2, n // 2 + 1}):
            lam_sel = [0] * N
            for dd in range(0, R + 1):
                w_d = R - dd
                if w_d == 0:
                    continue
                for d_idx in range(3 ** dd, 2 * (3 ** dd)):
                    md = mu3[d_idx]
                    if md == 0:
                        continue
                    d_poly = int_to_poly(F3, d_idx)
                    dq = n - dd
                    for q_idx in range(3 ** dq, 2 * (3 ** dq)):
                        f_poly = poly_mul(F3, d_poly, int_to_poly(F3, q_idx))
                        w = poly_to_int(F3, f_poly) - base
                        lam_sel[w] += md * w_d

            mean_sel = sum(lam_sel) / N
            assert abs(mean_sel - 1.0) < 1e-12, f"Unexpected mean_sel={mean_sel}"

            vec_adv = [(1 + vec_liouv[w]) * lam_sel[w] for w in range(N)]
            vec_sel_sq = [v * v for v in lam_sel]
            vec_adv_sq = [(1 + vec_liouv[w]) * vec_sel_sq[w] for w in range(N)]

            # Check AP match against Lambda on monic moduli g of degree 1..min(2, n-2)
            max_ap_diff_adv = 0.0
            max_ap_diff_sel = 0.0
            max_ap_diff_rough = 0.0
            for dg in [1, 2]:
                if dg >= n - 1:
                    continue
                for g_idx in range(3 ** dg, 2 * (3 ** dg)):
                    g_poly = int_to_poly(F3, g_idx)
                    s_lam = Counter()
                    s_sel = Counter()
                    s_adv = Counter()
                    s_re = Counter()
                    for w in range(N):
                        rem = poly_mod(F3, int_to_poly(F3, base + w), g_poly)
                        rk = poly_to_int(F3, rem)
                        s_lam[rk] += vec_Lam[w]
                        s_sel[rk] += lam_sel[w]
                        s_adv[rk] += vec_adv[w]
                        s_re[rk] += vec_rough_even[w]
                    exp_per_res = N / (3 ** dg)
                    mean_adv = sum(vec_adv) / N
                    mean_re = sum(vec_rough_even) / N
                    for rk in range(3 ** dg):
                        diff_s = abs(s_sel[rk] - s_lam[rk]) / exp_per_res
                        diff_a = abs(s_adv[rk] / mean_adv - s_lam[rk]) / exp_per_res
                        diff_r = abs((s_re[rk] / mean_re if mean_re > 0 else 0.0) - s_lam[rk]) / exp_per_res
                        if diff_s > max_ap_diff_sel:
                            max_ap_diff_sel = diff_s
                        if diff_a > max_ap_diff_adv:
                            max_ap_diff_adv = diff_a
                        if diff_r > max_ap_diff_rough:
                            max_ap_diff_rough = diff_r

            print(
                f"  [Selberg R={R}] E[Lam_sel]={mean_sel:.4f}, E[Adv_even]={sum(vec_adv)/N:.4f}, "
                f"E[RoughEven(z={z_rough})]={sum(vec_rough_even)/N:.4f} | "
                f"max deg<=2 AP diff: Sel={max_ap_diff_sel:.4f}, Adv={max_ap_diff_adv:.4f}, RoughEven={max_ap_diff_rough:.4f}"
            )
            if R == n // 2:
                saved_sel = lam_sel
                saved_adv = vec_adv
                saved_adv_sq = vec_adv_sq
            else:
                saved_sel_plus = lam_sel
                saved_adv_plus = vec_adv

        if n <= 6:
            seqs: list[tuple[str, list[int], bool]] = [
                ("I_n (irred)", vec_I, True),
                ("Lambda", vec_Lam, True),
                (f"Sel_R (R={n//2})", saved_sel, True),
                (f"Adv_even (R={n//2})", saved_adv, True),
                (f"Sel_R (R={n//2+1})", saved_sel_plus, True),
                (f"Adv_even (R={n//2+1})", saved_adv_plus, True),
                (f"Adv_even_sq (R={n//2})", saved_adv_sq, True),
                (f"Adv_rough_even (z={z_rough})", vec_rough_even, True),
                ("mu (zero-mean)", vec_mu, False),
                ("lambda (zero-mean)", vec_liouv, False),
            ]
        else:
            seqs = [
                ("I_n (irred)", vec_I, True),
                ("Lambda", vec_Lam, True),
                (f"Sel_R (R={n//2+1})", saved_sel_plus, True),
                (f"Adv_even (R={n//2+1})", saved_adv_plus, True),
                (f"Adv_rough_even (z={z_rough})", vec_rough_even, True),
                ("mu (zero-mean)", vec_mu, False),
                ("lambda (zero-mean)", vec_liouv, False),
            ]

        print("  Sequence               |   mean   | ||.||_U2 (norm) | ||.||_U3 (norm) | max_lin_bias/E |  3-AP / E^3  | twin(h=1) | twin(h=T)")
        for name, vec, is_pos in seqs:
            mean_v = sum(vec) / N
            u2, u3, lin_b, ap3 = gowers_u2_u3_exact(vec, n)
            t_1 = sum(vec[w] * vec[add_tbl[w][1]] for w in range(N)) / N
            t_T = sum(vec[w] * vec[add_tbl[w][3]] for w in range(N)) / N
            if is_pos and abs(mean_v) > 1e-12:
                print(
                    f"  {name:22s} | {mean_v:8.4f} | {u2/mean_v:15.4f} | {u3/mean_v:15.4f} | "
                    f"{lin_b/mean_v:14.4f} | {ap3/(mean_v**3):12.4f} | {t_1/(mean_v**2):9.4f} | {t_T/(mean_v**2):9.4f}"
                )
            else:
                print(
                    f"  {name:22s} | {mean_v:+8.4f} | {u2:15.4f} | {u3:15.4f} | "
                    f"{lin_b:14.4f} | {ap3:+12.4f} | {t_1:+9.4f} | {t_T:+9.4f}"
                )

        print("  Exact Normalized Difference Norms || phi_norm - psi_norm ||_{U^k}:")
        pairs_diff = [
            ("I_n - Lambda", vec_I, vec_Lam),
            (f"I_n - Sel(R={n//2+1})", vec_I, saved_sel_plus),
            (f"Lam - Sel(R={n//2+1})", vec_Lam, saved_sel_plus),
            (f"I_n - Adv_even(R={n//2+1})", vec_I, saved_adv_plus),
            (f"Lam - Adv_even(R={n//2+1})", vec_Lam, saved_adv_plus),
            (f"Sel - Adv_even(R={n//2+1})", saved_sel_plus, saved_adv_plus),
            (f"I_n - Adv_rough(z={z_rough})", vec_I, vec_rough_even),
        ]
        for pname, va, vb in pairs_diff:
            sa, sb = sum(va), sum(vb)
            diff_int = [sb * va[w] - sa * vb[w] for w in range(N)]
            denom = (sa * sb) / N
            du2, du3, dlin, _ = gowers_u2_u3_exact(diff_int, n)
            print(
                f"    {pname:26s}: U2={du2/denom:.4f}, U3={du3/denom:.4f}, max_lin_bias={dlin/denom:.4f}"
            )

        if n == 4:
            # Skip redundant slow brute-force at n=4 when already verified; keep fast incremental DFS check
            x_coords = []
            for x in range(N):
                t = x
                c_list = []
                for _ in range(4):
                    c_list.append(t % 3)
                    t //= 3
                x_coords.append(tuple(c_list))
            monomials = [(i, j) for i in range(4) for j in range(i, 4)]
            mvals = [[(x_coords[x][i] * x_coords[x][j]) % 3 for x in range(N)] for (i, j) in monomials]
            mean_I_int = sum(vec_I)
            s_adv4 = sum(saved_adv_plus)
            diff_I_Adv = [s_adv4 * vec_I[w] - mean_I_int * saved_adv_plus[w] for w in range(N)]
            denom4 = (mean_I_int * s_adv4) / N
            w_pow_a = [1, 0, -1]
            w_pow_b = [0, 1, -1]
            best_mu_q = 0
            best_diff_q = 0
            q_cur = [0] * N

            def dfs_q(depth: int) -> None:
                nonlocal best_mu_q, best_diff_q
                if depth == 10:
                    ma = [vec_mu[x] * w_pow_a[q_cur[x]] for x in range(N)]
                    mb = [vec_mu[x] * w_pow_b[q_cur[x]] for x in range(N)]
                    oa, ob = fft_zomega_f3_flat(ma, mb, 4)
                    for idx_o in range(N):
                        n2 = oa[idx_o] * oa[idx_o] - oa[idx_o] * ob[idx_o] + ob[idx_o] * ob[idx_o]
                        if n2 > best_mu_q:
                            best_mu_q = n2
                    da_v = [diff_I_Adv[x] * w_pow_a[q_cur[x]] for x in range(N)]
                    db_v = [diff_I_Adv[x] * w_pow_b[q_cur[x]] for x in range(N)]
                    oa, ob = fft_zomega_f3_flat(da_v, db_v, 4)
                    for idx_o in range(N):
                        n2 = oa[idx_o] * oa[idx_o] - oa[idx_o] * ob[idx_o] + ob[idx_o] * ob[idx_o]
                        if n2 > best_diff_q:
                            best_diff_q = n2
                    return
                mv = mvals[depth]
                dfs_q(depth + 1)
                for x in range(N):
                    q_cur[x] = (q_cur[x] + mv[x]) % 3
                dfs_q(depth + 1)
                for x in range(N):
                    q_cur[x] = (q_cur[x] + mv[x]) % 3
                dfs_q(depth + 1)
                for x in range(N):
                    q_cur[x] = (q_cur[x] + mv[x]) % 3

            dfs_q(0)
            print(
                f"  [n=4 Exact Quadratic-Phase Inverse Scan (all 3^14 = 4,782,969 deg<=2 polys)]: "
                f"max|E[mu*w^Q]|={math.sqrt(best_mu_q)/N:.4f}, "
                f"max|E[(I_4/E - Adv_even/E)*w^Q]|={math.sqrt(best_diff_q)/(N*denom4):.4f}"
            )


# ==============================================================================
# PART 3: BRUHAT-TITS TREE / EUCLIDEAN CONTINUED-FRACTION SIGN COCYCLE (F_3[T])
# ==============================================================================

def euclid_chain_f3(
    F3: FiniteField, f: Poly, fp: Poly
) -> tuple[tuple[int, ...], Poly, Poly, int, tuple[Poly, ...]]:
    """
    Run Euclidean algorithm on (A_0, A_1) = (f, f') over F_3[T].
    Returns:
      - q_degs: tuple of quotient degrees (deg Q_1, ..., deg Q_s)
      - q1: first quotient Q_1 = floor(f / f')
      - r1: first remainder R_1 = f mod f'
      - mu_euclid: exact sign computed from Euclidean chain (-1 if non-sqf -> 0)
      - q_list: tuple of quotient polynomials (Q_1, ..., Q_s)
    """
    if not fp:
        return (), (), (), 0, ()
    d = poly_deg(f)
    a, b = f, fp
    q_degs: list[int] = []
    q_list: list[Poly] = []
    res = 1
    mul_t = F3.mul_tbl
    neg_one = 2  # -1 mod 3
    first_step = True
    q1: Poly = ()
    r1: Poly = ()

    while True:
        da = poly_deg(a)
        db = poly_deg(b)
        if db == 0:
            if first_step:
                q, r = poly_divmod(F3, a, b)
                q_degs.append(poly_deg(q))
                q_list.append(q)
                q1 = q
                r1 = r
                first_step = False
            res = mul_t[res][F3.pow_elem(b[0], da)]
            break
        q, r = poly_divmod(F3, a, b)
        q_degs.append(poly_deg(q))
        q_list.append(q)
        if first_step:
            q1 = q
            r1 = r
            first_step = False
        if not r:
            return tuple(q_degs), q1, r1, 0, tuple(q_list)
        dr = poly_deg(r)
        if (da * db) & 1:
            res = mul_t[res][neg_one]
        res = mul_t[res][F3.pow_elem(b[-1], da - dr)]
        a, b = b, r

    disc = res if not (((d * (d - 1)) // 2) & 1) else F3.neg_tbl[res]
    mu_val = (-1 if (d & 1) else 1) * F3.chi_tbl[disc]
    return tuple(q_degs), q1, r1, mu_val, tuple(q_list)


def run_part3_bruhat_tits(F3: FiniteField, mu3: list[int]) -> None:
    print("\n" + "=" * 78)
    print("PART 3: BRUHAT-TITS TREE / EUCLIDEAN CONTINUED-FRACTION SIGN COCYCLE (F_3[T])")
    print("=" * 78)

    for n in [5, 6, 7, 8]:
        N = 3 ** n
        base = 3 ** n
        print(f"\n--- Degree n = {n} (|M_{n}(F_3)| = {N}) ---")

        # Precompute Euclidean data for all monics of degree n
        q_degs_arr: list[tuple[int, ...]] = [()] * N
        q1_arr: list[Poly] = [()] * N
        r1_arr: list[Poly] = [()] * N
        qlist_arr: list[tuple[Poly, ...]] = [()] * N
        chi_lc_r1 = [0] * N
        mu_arr = [0] * N

        euclid_mismatches = 0
        prof_counts = Counter()
        prof_sqf = Counter()
        prof_mu_sum = Counter()
        prof_mu_chir1_sum = Counter()

        for w in range(N):
            f = int_to_poly(F3, base + w)
            fp = poly_deriv(F3, f)
            q_degs, q1, r1, mu_e, q_list = euclid_chain_f3(F3, f, fp)
            mf = mu3[base + w]
            if mu_e != mf:
                euclid_mismatches += 1
            q_degs_arr[w] = q_degs
            q1_arr[w] = q1
            r1_arr[w] = r1
            qlist_arr[w] = q_list
            mu_arr[w] = mf
            chi_r1 = F3.chi_tbl[r1[-1]] if r1 else 0
            chi_lc_r1[w] = chi_r1

            if mf != 0:
                prof_counts[q_degs] += 1
                prof_sqf[q_degs] += 1
                prof_mu_sum[q_degs] += mf
                prof_mu_chir1_sum[q_degs] += mf * chi_r1

        print(f"  [Verified] Euclidean chain sign-cocycle mismatches vs mu_tbl: {euclid_mismatches}/{N}")
        print("  Top Euclidean quotient-degree profiles on squarefree M_n(F_3):")
        print("    profile            | sqf_cnt |   E[mu|prof] | E[mu*chi(lc(R1))|prof]")
        for prof, cnt in prof_counts.most_common(6):
            print(
                f"    {str(prof):18s} | {cnt:7d} | {prof_mu_sum[prof]/cnt:+12.4f} | "
                f"{prof_mu_chir1_sum[prof]/cnt:+24.4f}"
            )

        # Pair correlations (F, F+h) stratified by:
        #   (a) overall squarefree pairs
        #   (b) generic vs non-generic quotient profile
        #   (c) chi_3(lc(R1(F))) * chi_3(lc(R1(F+h))) in {+1, -1}
        #   (d) shared quotient prefix depth L_shared = max k with Q_1..Q_k equal
        #   (e) identical first remainder R_1(F) == R_1(F+h) or deg(R_1(F) - R_1(F+h))
        #   (f) tail jump deg(Q_last) >= 2
        shifts: list[tuple[str, Poly]] = [
            ("1", (1,)),
            ("T", (0, 1)),
            ("T^3", (0, 0, 0, 1)),
            ("T^2 + 1", (1, 0, 1)),
            (f"T^{n-1} + 1", tuple([1] + [0] * (n - 2) + [1])),
        ]
        for h_name, h_poly in shifts:
            tot_sqf = 0
            tot_corr = 0
            by_chi_r1 = Counter()
            by_chi_r1_cnt = Counter()
            by_shared_depth = Counter()
            by_shared_depth_cnt = Counter()
            by_q1_deg = Counter()
            by_q1_deg_cnt = Counter()
            by_generic = Counter()
            by_generic_cnt = Counter()
            by_q2_jump = Counter()
            by_q2_jump_cnt = Counter()
            by_tail_jump = Counter()
            by_tail_jump_cnt = Counter()

            generic_prof = tuple([1] * (n - 1)) if (n % 3 != 0) else tuple([2] + [1] * (n - 3))

            for w in range(N):
                mf = mu_arr[w]
                if mf == 0:
                    continue
                f = int_to_poly(F3, base + w)
                g = poly_add(F3, f, h_poly)
                wg = poly_to_int(F3, g) - base
                mg = mu_arr[wg]
                if mg == 0:
                    continue
                prod = mf * mg
                tot_sqf += 1
                tot_corr += prod

                cr = chi_lc_r1[w] * chi_lc_r1[wg]
                by_chi_r1[cr] += prod
                by_chi_r1_cnt[cr] += 1

                qf, qg = qlist_arr[w], qlist_arr[wg]
                shared = 0
                for a_q, b_q in zip(qf, qg):
                    if a_q == b_q:
                        shared += 1
                    else:
                        break
                by_shared_depth[shared] += prod
                by_shared_depth_cnt[shared] += 1

                dq1_pair = (q_degs_arr[w][0], q_degs_arr[wg][0])
                by_q1_deg[dq1_pair] += prod
                by_q1_deg_cnt[dq1_pair] += 1

                gen_tag = (q_degs_arr[w] == generic_prof, q_degs_arr[wg] == generic_prof)
                by_generic[gen_tag] += prod
                by_generic_cnt[gen_tag] += 1

                q2j_f = q_degs_arr[w][1] >= 2 if len(q_degs_arr[w]) >= 2 else False
                q2j_g = q_degs_arr[wg][1] >= 2 if len(q_degs_arr[wg]) >= 2 else False
                by_q2_jump[(q2j_f, q2j_g)] += prod
                by_q2_jump_cnt[(q2j_f, q2j_g)] += 1

                tj_f = q_degs_arr[w][-1] >= 2
                tj_g = q_degs_arr[wg][-1] >= 2
                by_tail_jump[(tj_f, tj_g)] += prod
                by_tail_jump_cnt[(tj_f, tj_g)] += 1

            print(f"\n  Shift h = {h_name}: sqf_pairs={tot_sqf}/{N}, E[mu(F)mu(F+h)|sqf]={tot_corr/tot_sqf:+.4f} (raw={tot_corr/N:+.4f})")
            s_cr = ", ".join(
                f"{k:+d}:{by_chi_r1[k]/by_chi_r1_cnt[k]:+.4f}({by_chi_r1_cnt[k]})"
                for k in sorted(by_chi_r1_cnt)
            )
            print(f"    by chi(lc(R1(F))*lc(R1(F+h))): {s_cr}")
            s_sh = ", ".join(
                f"L={L}:{by_shared_depth[L]/by_shared_depth_cnt[L]:+.4f}({by_shared_depth_cnt[L]})"
                for L in sorted(by_shared_depth_cnt)
                if by_shared_depth_cnt[L] >= 10
            )
            print(f"    by shared Q-prefix depth (cnt>=10): {s_sh}")
            if n % 3 == 0:
                s_q1 = ", ".join(
                    f"{k}:{by_q1_deg[k]/by_q1_deg_cnt[k]:+.4f}({by_q1_deg_cnt[k]})"
                    for k in sorted(by_q1_deg_cnt)
                    if by_q1_deg_cnt[k] >= 10
                )
                print(f"    by (deg Q1(F), deg Q1(F+h)) (3|n): {s_q1}")
            s_gen = ", ".join(
                f"{k}:{by_generic[k]/by_generic_cnt[k]:+.4f}({by_generic_cnt[k]})"
                for k in sorted(by_generic_cnt)
                if by_generic_cnt[k] >= 10
            )
            print(f"    by (is_generic(F), is_generic(F+h)): {s_gen}")
            s_q2j = ", ".join(
                f"{k}:{by_q2_jump[k]/by_q2_jump_cnt[k]:+.4f}({by_q2_jump_cnt[k]})"
                for k in sorted(by_q2_jump_cnt)
                if by_q2_jump_cnt[k] >= 10
            )
            print(f"    by (deg Q2>=2): {s_q2j}")
            s_tj = ", ".join(
                f"{k}:{by_tail_jump[k]/by_tail_jump_cnt[k]:+.4f}({by_tail_jump_cnt[k]})"
                for k in sorted(by_tail_jump_cnt)
                if by_tail_jump_cnt[k] >= 10
            )
            print(f"    by (deg Q_last>=2): {s_tj}")


def main() -> None:
    t0 = time.time()
    F3 = FiniteField(3)
    F5 = FiniteField(5)

    t1 = time.time()
    mu3, lam3, omega3, is_irred3, primes3 = build_arithmetic_tables(F3, 9)
    n_chk3 = verify_tables(F3, mu3, 5)
    t2 = time.time()
    mu5, lam5, omega5, is_irred5, primes5 = build_arithmetic_tables(F5, 6)
    n_chk5 = verify_tables(F5, mu5, 4)
    t3 = time.time()

    print(
        f"exp7_f3_birational_and_tree_parity.py | "
        f"F_3 tables (deg<=9, verified {n_chk3} polys deg<=5) in {t2-t1:.2f}s | "
        f"F_5 tables (deg<=6, verified {n_chk5} polys deg<=4) in {t3-t2:.2f}s"
    )

    run_part1_birational(F3, F5, mu3, is_irred3, primes3, mu5)
    run_part2_gowers(F3, mu3, lam3, omega3, is_irred3)
    run_part3_bruhat_tits(F3, mu3)

    print("\n" + "=" * 78)
    print(f"Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
