#!/usr/bin/env python3
"""
exp1_odd_q_compact_box_probe.py
Author: nap

Odd-q Compact-Box Lab — Experiment 1:
  1. Exact finite-field and polynomial arithmetic over F_3, F_5, F_7, and F_9 = F_3[x]/(x^2 + 1).
  2. Exact squarefree test, resultant/discriminant Disc_T(f), quadratic character chi_q(Disc(f)),
     and Pellet-Stickelberger formula mu(f) = (-1)^d * chi_q(Disc(f)), exhaustively cross-checked
     against independent Distinct-Degree Factorization (DDF) over all monic polynomials of
     degrees 2..4 in F_3, F_5, F_7, F_9 (0 mismatches).
  3. Gevrey-style smooth cutoffs w_lo(x) on [0, 0.45] (plus piecewise-smooth reference checks),
     Gamma_lo(F) = sum_{E | F} w_lo(deg(E)/n) * mu(F/E), normalized compact box
     K_h(w_lo) = E_{F in M_n}[J_h(F) * Gamma_lo(F) * Gamma_lo(F + h)] stratified by (d1, d2),
     singular series S_q(h), long-axis vs low-diagonal split, and p-th power Frobenius coset
     F_0(T) + w(T^p) cancellation rates over F_3[T] (n=6,7,8,9) and F_5[T] (n=5,6).
"""

from __future__ import annotations

import math
import time
from typing import Callable


class FiniteField:
    """Exact finite field F_p (prime) or F_9 = F_3[x]/(x^2 + 1)."""

    def __init__(self, p: int, r: int = 1) -> None:
        self.p = p
        self.r = r
        self.q = p ** r
        if r == 1:
            self.name = f"F_{p}"
        elif p == 3 and r == 2:
            self.name = "F_9"
        else:
            raise ValueError(f"Unsupported field F_{p}^{r}")
        self._build_tables()

    def _build_tables(self) -> None:
        p, q = self.p, self.q
        self.add_tbl = [[0] * q for _ in range(q)]
        self.sub_tbl = [[0] * q for _ in range(q)]
        self.mul_tbl = [[0] * q for _ in range(q)]
        self.neg_tbl = [0] * q
        if self.r == 1:
            for a in range(q):
                self.neg_tbl[a] = (-a) % p
                for b in range(q):
                    self.add_tbl[a][b] = (a + b) % p
                    self.sub_tbl[a][b] = (a - b) % p
                    self.mul_tbl[a][b] = (a * b) % p
        else:
            # F_9 = F_3[alpha]/(alpha^2 + 1), element idx = a0 + 3*a1
            for a in range(q):
                a0, a1 = a % 3, a // 3
                self.neg_tbl[a] = ((-a0) % 3) + 3 * ((-a1) % 3)
                for b in range(q):
                    b0, b1 = b % 3, b // 3
                    c0 = (a0 + b0) % 3
                    c1 = (a1 + b1) % 3
                    self.add_tbl[a][b] = c0 + 3 * c1
                    d0 = (a0 - b0) % 3
                    d1 = (a1 - b1) % 3
                    self.sub_tbl[a][b] = d0 + 3 * d1
                    # (a0 + a1*alpha)(b0 + b1*alpha) with alpha^2 = -1 mod 3
                    m0 = (a0 * b0 - a1 * b1) % 3
                    m1 = (a0 * b1 + a1 * b0) % 3
                    self.mul_tbl[a][b] = m0 + 3 * m1

        self.inv_tbl = [0] * q
        for a in range(1, q):
            for b in range(1, q):
                if self.mul_tbl[a][b] == 1:
                    self.inv_tbl[a] = b
                    break
            assert self.inv_tbl[a] != 0

        # Quadratic character chi_q(a) = a^((q-1)/2) in {0, +1, -1}
        # Note: p - 1 represents -1 in the prime subfield inside every encoding.
        self.chi_tbl = [0] * q
        exp = (q - 1) // 2
        neg_one = p - 1
        for a in range(1, q):
            v = self.pow_elem(a, exp)
            if v == 1:
                self.chi_tbl[a] = 1
            elif v == neg_one:
                self.chi_tbl[a] = -1
            else:
                raise AssertionError(f"Unexpected chi_q value {v} in {self.name}")

        # Embed small integers mod p into field elements
        self.from_int_tbl = [i % p for i in range(p)]

    def pow_elem(self, a: int, e: int) -> int:
        res = 1
        base = a
        while e > 0:
            if e & 1:
                res = self.mul_tbl[res][base]
            base = self.mul_tbl[base][base]
            e >>= 1
        return res

    def from_int(self, n: int) -> int:
        return n % self.p


# Polynomial representation: tuple[int, ...] with low degree first, leading coeff != 0.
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


def poly_pow_mod(F: FiniteField, base: Poly, exp: int, mod_poly: Poly) -> Poly:
    res: Poly = (1,)
    b = poly_mod(F, base, mod_poly)
    while exp > 0:
        if exp & 1:
            res = poly_mod(F, poly_mul(F, res, b), mod_poly)
        b = poly_mod(F, poly_mul(F, b, b), mod_poly)
        exp >>= 1
    return res


def poly_is_squarefree(F: FiniteField, f: Poly) -> bool:
    if not f:
        return False
    if len(f) == 1:
        return True
    df = poly_deriv(F, f)
    if not df:
        return False
    return poly_deg(poly_gcd(F, f, df)) == 0


def poly_resultant(F: FiniteField, f: Poly, g: Poly) -> int:
    """Exact resultant Res_T(f, g) in F_q using Euclidean recurrence."""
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
            res = mul_t[res][F.pow_elem(b[0], da)]
            return res
        _, r = poly_divmod(F, a, b)
        if not r:
            return 0
        dr = poly_deg(r)
        if (da * db) & 1:
            res = mul_t[res][neg_one]
        res = mul_t[res][F.pow_elem(b[-1], da - dr)]
        a, b = b, r


def poly_discriminant(F: FiniteField, f: Poly) -> int:
    """
    Exact discriminant Disc_T(f) for monic f in F_q[T] of degree d >= 1:
      Disc_T(f) = (-1)^(d*(d-1)/2) * prod_{f(alpha)=0} f'(alpha)
                = (-1)^(d*(d-1)/2) * Res_T(f, f')   (valid even when p | d!).
    """
    d = poly_deg(f)
    if d <= 0:
        raise ValueError("Discriminant requires deg(f) >= 1")
    assert f[-1] == 1, "Expected monic polynomial"
    df = poly_deriv(F, f)
    if not df:
        return 0
    res = poly_resultant(F, f, df)
    if ((d * (d - 1)) // 2) & 1:
        return F.neg_tbl[res]
    return res


def mu_pellet_stickelberger(F: FiniteField, f: Poly) -> int:
    """
    Pellet-Stickelberger Mobius function:
      mu(f) = 0                         if f is not squarefree,
      mu(f) = (-1)^d * chi_q(Disc(f))   if f is monic squarefree of degree d >= 1,
      mu(1) = 1.
    """
    d = poly_deg(f)
    if d < 0:
        return 0
    if d == 0:
        return 1
    if not poly_is_squarefree(F, f):
        return 0
    disc = poly_discriminant(F, f)
    assert disc != 0
    sign_d = -1 if (d & 1) else 1
    return sign_d * F.chi_tbl[disc]


def mu_ddf_exact(F: FiniteField, f: Poly) -> int:
    """
    Independent Mobius computation via Distinct-Degree Factorization (DDF)
    using gcd(f, T^(q^k) - T), without using f' or Disc_T(f).
    """
    d = poly_deg(f)
    if d < 0:
        return 0
    if d == 0:
        return 1
    q = F.q
    work = f
    x_poly: Poly = (0, 1)
    # x_qpow stores T^(q^k) mod work
    x_qpow: Poly = x_poly
    num_factors = 0
    k = 1
    while poly_deg(work) >= 2 * k:
        # Advance T^(q^(k-1)) -> T^(q^k) mod work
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
        # Remaining factor has degree > deg(orig)/2, wait: could it be a square if k stopped early?
        # Wait: if deg(work) < 2*k, then work has NO prime factor of degree < k, so work MUST be irreducible!
        num_factors += 1
    return -1 if (num_factors & 1) else 1


def int_to_poly(F: FiniteField, idx: int) -> Poly:
    if idx == 0:
        return ()
    q = F.q
    coeffs = []
    while idx > 0:
        coeffs.append(idx % q)
        idx //= q
    return tuple(coeffs)


def poly_to_int(F: FiniteField, f: Poly) -> int:
    q = F.q
    val = 0
    for c in reversed(f):
        val = val * q + c
    return val


def poly_to_str(F: FiniteField, f: Poly) -> str:
    if not f:
        return "0"
    terms = []
    for i in range(len(f) - 1, -1, -1):
        c = f[i]
        if c == 0:
            continue
        if F.r == 1:
            c_str = str(c)
        else:
            c0, c1 = c % 3, c // 3
            if c1 == 0:
                c_str = str(c0)
            elif c0 == 0:
                c_str = "a" if c1 == 1 else f"{c1}a"
            else:
                c_str = f"({c0}+{c1}a)"
        if i == 0:
            terms.append(c_str)
        elif i == 1:
            terms.append("T" if c == 1 else f"{c_str}*T")
        else:
            terms.append(f"T^{i}" if c == 1 else f"{c_str}*T^{i}")
    return " + ".join(terms)


# ---------------------------------------------------------------------------
# Fast integer-indexed table builder for F_q[T] up to degree max_deg
# ---------------------------------------------------------------------------

class PolyTable:
    """Precomputed base-q indexed multiplication, gcd, mu, and Lambda tables up to max_deg."""

    def __init__(self, F: FiniteField, max_deg: int) -> None:
        self.F = F
        self.q = F.q
        self.max_deg = max_deg
        self.q_pows = [self.q ** d for d in range(max_deg + 2)]
        self.size = self.q_pows[max_deg + 1]  # all polys of deg <= max_deg
        self.deg_arr = [-1] * self.size
        for d in range(max_deg + 1):
            lo, hi = self.q_pows[d], self.q_pows[d + 1]
            for idx in range(lo, hi):
                self.deg_arr[idx] = d

        # Precompute polynomial tuples for fast ops on small tables
        self.polys: list[Poly] = [int_to_poly(F, idx) for idx in range(self.size)]

        # Build monic prime sieve and exact mu / Lambda for all monic polynomials deg <= max_deg
        self.is_irred = [False] * self.size
        for d in range(1, max_deg + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for idx in range(lo, hi):
                self.is_irred[idx] = True

        self.primes_by_deg: list[list[int]] = [[] for _ in range(max_deg + 1)]
        for d in range(1, max_deg + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for p_idx in range(lo, hi):
                if not self.is_irred[p_idx]:
                    continue
                self.primes_by_deg[d].append(p_idx)
                # Mark multiples p_idx * m as composite
                rem_deg = max_deg - d
                if rem_deg >= 1:
                    p_poly = self.polys[p_idx]
                    for m_d in range(1, rem_deg + 1):
                        mlo, mhi = self.q_pows[m_d], 2 * self.q_pows[m_d]
                        for m_idx in range(mlo, mhi):
                            prod_idx = poly_to_int(F, poly_mul(F, p_poly, self.polys[m_idx]))
                            self.is_irred[prod_idx] = False

        self.mu = [0] * self.size
        self.lam = [0] * self.size
        self.mu[1] = 1
        for d in range(1, max_deg + 1):
            for p_idx in self.primes_by_deg[d]:
                p_poly = self.polys[p_idx]
                # Update mu downwards across monic m of deg <= max_deg - d
                for md in range(max_deg - d, -1, -1):
                    mlo, mhi = self.q_pows[md], 2 * self.q_pows[md]
                    for m_idx in range(mlo, mhi):
                        if self.mu[m_idx] != 0:
                            prod_idx = poly_to_int(F, poly_mul(F, p_poly, self.polys[m_idx]))
                            self.mu[prod_idx] = -self.mu[m_idx]
                # Update Lambda across prime powers p^k
                pk_poly = p_poly
                pk_deg = d
                while pk_deg <= max_deg:
                    pk_idx = poly_to_int(F, pk_poly)
                    self.lam[pk_idx] = d
                    if pk_deg + d > max_deg:
                        break
                    pk_poly = poly_mul(F, pk_poly, p_poly)
                    pk_deg += d

    def mul_idx(self, a_idx: int, b_idx: int) -> int:
        return poly_to_int(self.F, poly_mul(self.F, self.polys[a_idx], self.polys[b_idx]))

    def add_idx(self, a_idx: int, b_idx: int) -> int:
        return poly_to_int(self.F, poly_add(self.F, self.polys[a_idx], self.polys[b_idx]))

    def gcd_idx(self, a_idx: int, b_idx: int) -> int:
        return poly_to_int(self.F, poly_gcd(self.F, self.polys[a_idx], self.polys[b_idx]))


# ---------------------------------------------------------------------------
# Singular series S_q(h) in F_q[T]
# ---------------------------------------------------------------------------

def mobius_int(n: int) -> int:
    if n == 1:
        return 1
    p = 2
    cnt = 0
    while p * p <= n:
        if n % p == 0:
            n //= p
            cnt += 1
            if n % p == 0:
                return 0
        p += 1
    if n > 1:
        cnt += 1
    return -1 if (cnt & 1) else 1


def pi_q_exact(q: int, d: int) -> int:
    """Exact count of monic irreducible polynomials of degree d in F_q[T]."""
    total = 0
    for k in range(1, d + 1):
        if d % k == 0:
            total += mobius_int(d // k) * (q ** k)
    return total // d


def singular_series_fq(F: FiniteField, h: Poly, max_d: int = 40) -> float:
    """
    Exact twin-prime singular series in F_q[T] (odd q >= 3):
      S_q(h) = C_q * prod_{P | h} (|P| - 1) / (|P| - 2),
      where C_q = prod_{d >= 1} (1 - (q^d - 1)^(-2))^(pi_q(d)).
    """
    q = F.q
    c_q = 1.0
    for d in range(1, max_d + 1):
        norm_m1 = (q ** d) - 1
        c_q *= (1.0 - 1.0 / (norm_m1 * norm_m1)) ** pi_q_exact(q, d)

    # Factor h by trial division over monic primes up to deg(h)
    work = poly_monic(F, h)
    dh = poly_deg(work)
    if dh <= 0:
        return c_q
    tbl = PolyTable(F, dh)
    work_idx = poly_to_int(F, work)
    factor = 1.0
    for d in range(1, dh + 1):
        norm = q ** d
        for p_idx in tbl.primes_by_deg[d]:
            _, rem = poly_divmod(F, tbl.polys[work_idx], tbl.polys[p_idx])
            if not rem:
                factor *= (norm - 1.0) / (norm - 2.0)
                while not rem:
                    q_poly, rem = poly_divmod(F, tbl.polys[work_idx], tbl.polys[p_idx])
                    work_idx = poly_to_int(F, q_poly)
                    if poly_deg(tbl.polys[work_idx]) == 0:
                        break
                    _, rem = poly_divmod(F, tbl.polys[work_idx], tbl.polys[p_idx])
        if poly_deg(tbl.polys[work_idx]) == 0:
            break
    return c_q * factor


# ---------------------------------------------------------------------------
# Cutoffs w_lo(x) on [0, 0.45] (delta = 0.05)
# ---------------------------------------------------------------------------

def w_gevrey_exp(x: float, cutoff: float = 0.45) -> float:
    """Normalized Gevrey-style C^infty bump exp(1/c - 1/(c - x)) on [0, c), 0 on [c, inf)."""
    if x < 0.0 or x >= cutoff:
        return 0.0
    return math.exp(1.0 / cutoff - 1.0 / (cutoff - x))


def w_gevrey_bump(x: float, flat_end: float = 0.15, cutoff: float = 0.45) -> float:
    """Standard C^infty Gevrey-2 plateau cutoff: 1 on [0, 0.15], 0 on [0.45, inf)."""
    if x <= flat_end:
        return 1.0
    if x >= cutoff:
        return 0.0
    a = math.exp(-1.0 / (cutoff - x))
    b = math.exp(-1.0 / (x - flat_end))
    return a / (a + b)


def w_piecewise_lin(x: float, cutoff: float = 0.45) -> float:
    """Piecewise-smooth linear tent reference: max(0, 1 - x/0.45)."""
    if x < 0.0 or x >= cutoff:
        return 0.0
    return 1.0 - x / cutoff


def w_hard(x: float, cutoff: float = 0.45) -> float:
    """Sharp indicator reference: 1_{x <= 0.45}."""
    return 1.0 if 0.0 <= x <= cutoff + 1e-12 else 0.0


# ---------------------------------------------------------------------------
# Section 1 & 2 Verification
# ---------------------------------------------------------------------------

def run_part1_part2() -> None:
    print("=" * 88)
    print("[PART 1 & 2] Exact F_q[T] Arithmetic & Pellet-Stickelberger vs DDF Verification")
    print("=" * 88)
    t0 = time.time()
    fields = [FiniteField(3, 1), FiniteField(5, 1), FiniteField(7, 1), FiniteField(3, 2)]

    total_checked = 0
    total_mismatches = 0

    for F in fields:
        q = F.q
        f_checked = 0
        f_mismatches = 0
        sqf_cnt = 0
        p_div_d_checked = 0
        for d in [2, 3, 4]:
            # Iterate all monic polynomials of degree d: lc = 1
            for low in range(q ** d):
                coeffs = []
                tmp = low
                for _ in range(d):
                    coeffs.append(tmp % q)
                    tmp //= q
                coeffs.append(1)
                poly = tuple(coeffs)

                mu_ps = mu_pellet_stickelberger(F, poly)
                mu_dd = mu_ddf_exact(F, poly)
                f_checked += 1
                if d % F.p == 0:
                    p_div_d_checked += 1
                if mu_ps != 0:
                    sqf_cnt += 1
                if mu_ps != mu_dd:
                    f_mismatches += 1
                    print(f"  MISMATCH in {F.name} deg {d}: {poly_to_str(F, poly)} "
                          f"PS={mu_ps} DDF={mu_dd}")

        total_checked += f_checked
        total_mismatches += f_mismatches
        print(f"  {F.name:4s} (p={F.p}, q={F.q}): deg 2..4 monics = {f_checked:5d}, "
              f"sqfree = {sqf_cnt:5d}, p|d cases = {p_div_d_checked:4d}, "
              f"mismatches = {f_mismatches}")

    assert total_mismatches == 0, "Pellet-Stickelberger vs DDF mismatch!"
    print(f"  -> TOTAL exhaustively verified: {total_checked} monics, "
          f"mismatches = {total_mismatches} ({time.time() - t0:.2f}s)\n")


# ---------------------------------------------------------------------------
# Section 3: Compact Box K_h(w_lo), (d1, d2) Matrix, and Frobenius Cosets
# ---------------------------------------------------------------------------

def analyze_case(
    F: FiniteField,
    n: int,
    h_poly: Poly,
    h_label: str,
    tbl: PolyTable,
    cutoffs: list[tuple[str, Callable[[float], float]]],
    delta: float = 0.05,
    print_matrix: bool = True,
) -> dict[str, dict[str, float]]:
    q = F.q
    p = F.p
    L = int(math.floor((0.5 - delta) * n + 1e-12))
    half_n = 0.5 * n
    base = tbl.q_pows[n]
    num_mn = tbl.q_pows[n]  # q^n monic polynomials of degree n
    h_idx = poly_to_int(F, h_poly)
    Sq = singular_series_fq(F, h_poly)

    # Precompute G_d[idx] for idx in 0..num_mn-1 (representing base + idx in M_n)
    # G_d(F) = sum_{E | F, deg E = d} mu(F / E)
    G_by_d = [[0] * num_mn for _ in range(L + 1)]
    for d in range(L + 1):
        gd = G_by_d[d]
        e_lo, e_hi = tbl.q_pows[d], 2 * tbl.q_pows[d]
        qd = n - d
        q_lo, q_hi = tbl.q_pows[qd], 2 * tbl.q_pows[qd]
        for q_idx in range(q_lo, q_hi):
            mq = tbl.mu[q_idx]
            if mq == 0:
                continue
            q_poly = tbl.polys[q_idx]
            for e_idx in range(e_lo, e_hi):
                prod_idx = poly_to_int(F, poly_mul(F, tbl.polys[e_idx], q_poly))
                gd[prod_idx - base] += mq

    # Precompute shifted index F + h -> offset in [0, num_mn)
    # Note: deg(h) < n implies F + h is monic of degree n.
    shift_idx = [0] * num_mn
    coprime_h = [False] * num_mn
    lam_corr_sum = 0.0
    for w in range(num_mn):
        f_idx = base + w
        fh_idx = tbl.add_idx(f_idx, h_idx)
        shift_idx[w] = fh_idx - base
        coprime_h[w] = (tbl.gcd_idx(f_idx, h_idx) == 1)
        lam_corr_sum += tbl.lam[f_idx] * tbl.lam[fh_idx]
    lam_corr_norm = lam_corr_sum / num_mn

    # Exact (d1, d2) stratification matrices for BOTH J_h(F) = 1 and J_h(F) = 1_{gcd(F, h) = 1}
    M_all = [[0.0] * (L + 1) for _ in range(L + 1)]
    M_cop = [[0.0] * (L + 1) for _ in range(L + 1)]
    for d1 in range(L + 1):
        g1 = G_by_d[d1]
        for d2 in range(L + 1):
            g2 = G_by_d[d2]
            s_all = 0
            s_cop = 0
            for w in range(num_mn):
                v = g1[w] * g2[shift_idx[w]]
                if v != 0:
                    s_all += v
                    if coprime_h[w]:
                        s_cop += v
            M_all[d1][d2] = s_all / num_mn
            M_cop[d1][d2] = s_cop / num_mn

    print(f"\n--- {F.name}[T], n={n}, L={L} (delta={delta}), h={h_label} "
          f"[{poly_to_str(F, h_poly)}] ---")
    print(f"    |M_n|={num_mn}, S_q(h)={Sq:.6f}, "
          f"E[Lam(F)Lam(F+h)]/S_q(h)={lam_corr_norm / Sq:.4f}")

    # Evaluate each cutoff
    summary_primary = {}
    for w_name, w_fn in cutoffs:
        w_vals = [w_fn(d / n) for d in range(L + 1)]
        # Direct pointwise verification of Gamma_lo(F) * Gamma_lo(F+h)
        gamma_arr = [0.0] * num_mn
        for w in range(num_mn):
            val = 0.0
            for d in range(L + 1):
                if w_vals[d] != 0.0 and G_by_d[d][w] != 0:
                    val += w_vals[d] * G_by_d[d][w]
            gamma_arr[w] = val

        direct_all = sum(gamma_arr[w] * gamma_arr[shift_idx[w]] for w in range(num_mn)) / num_mn
        direct_cop = sum(
            gamma_arr[w] * gamma_arr[shift_idx[w]] for w in range(num_mn) if coprime_h[w]
        ) / num_mn

        k_all = 0.0
        k_cop = 0.0
        low_diag_signed = 0.0
        low_diag_l1 = 0.0
        upper_signed = 0.0
        upper_l1 = 0.0
        max_axis_signed = [0.0] * (L + 1)
        max_axis_l1 = [0.0] * (L + 1)
        for d1 in range(L + 1):
            for d2 in range(L + 1):
                c_all = w_vals[d1] * w_vals[d2] * M_all[d1][d2]
                c_cop = w_vals[d1] * w_vals[d2] * M_cop[d1][d2]
                k_all += c_all
                k_cop += c_cop
                md = d1 if d1 >= d2 else d2
                max_axis_signed[md] += c_all
                max_axis_l1[md] += abs(c_all)
                if d1 + d2 <= half_n + 1e-12:
                    low_diag_signed += c_all
                    low_diag_l1 += abs(c_all)
                else:
                    upper_signed += c_all
                    upper_l1 += abs(c_all)

        assert abs(k_all - direct_all) < 1e-12, f"Matrix mismatch {k_all} vs {direct_all}"
        assert abs(k_cop - direct_cop) < 1e-12, f"Coprime matrix mismatch {k_cop} vs {direct_cop}"

        ratio_all = (n * n) * abs(k_all) / Sq
        ratio_cop = (n * n) * abs(k_cop) / Sq
        print(f"    cutoff={w_name:14s}: "
              f"K_h(J=1)={k_all:+.6e} (|K|={abs(k_all):.6e}, n^2|K|/S_q={ratio_all:.5f}) | "
              f"K_h(gcd=1)={k_cop:+.6e} (n^2|K|/S_q={ratio_cop:.5f})")
        print(f"      split(J=1): low_diag(d1+d2<={half_n:.1f})={low_diag_signed:+.5e} "
              f"(L1={low_diag_l1:.5e}, n^2*L1/S_q={n*n*low_diag_l1/Sq:.4f}) | "
              f"upper(d1+d2>{half_n:.1f})={upper_signed:+.5e} "
              f"(L1={upper_l1:.5e}, n^2*L1/S_q={n*n*upper_l1/Sq:.4f})")

        if w_name in ("gevrey_exp", "gevrey_bump"):
            summary_primary[w_name] = {
                "Sq": Sq,
                "K_all": k_all,
                "abs_K_all": abs(k_all),
                "norm_ratio_all": ratio_all,
                "K_cop": k_cop,
                "norm_ratio_cop": ratio_cop,
                "low_diag_signed": low_diag_signed,
                "low_diag_l1": low_diag_l1,
                "upper_signed": upper_signed,
                "upper_l1": upper_l1,
            }

    # Print (d1, d2) matrix for gevrey_exp, gevrey_bump, and raw unweighted M_all
    scale = (n * n) / Sq
    if print_matrix:
        for mat_name, w_fn in [
            ("gevrey_exp", cutoffs[0][1]),
            ("gevrey_bump", cutoffs[1][1]),
            ("raw_M_unweighted", lambda _x: 1.0),
        ]:
            w_mat = [w_fn(d / n) for d in range(L + 1)]
            print(f"    Matrix (n^2 / S_q) * w_lo(d1/n)*w_lo(d2/n)*M_all(d1,d2) [{mat_name}]:")
            hdr = "      d1\\d2 | " + " | ".join(f"  d2={d2}   " for d2 in range(L + 1))
            print(hdr)
            for d1 in range(L + 1):
                row_vals = [f"{w_mat[d1] * w_mat[d2] * M_all[d1][d2] * scale:+9.5f}"
                            for d2 in range(L + 1)]
                print(f"      d1={d1}   | " + " | ".join(row_vals))
            if mat_name in ("gevrey_exp", "gevrey_bump"):
                print(f"    Max-axis L1 shares [{mat_name}] (sum_{{max(d1,d2)=m}} n^2|cell|/S_q):")
                for md in range(L + 1):
                    s_md = 0.0
                    l1_md = 0.0
                    for d1 in range(L + 1):
                        for d2 in range(L + 1):
                            if max(d1, d2) == md:
                                c = w_mat[d1] * w_mat[d2] * M_all[d1][d2] * scale
                                s_md += c
                                l1_md += abs(c)
                    print(f"      max(d1,d2)={md}: signed={s_md:+.5f}, L1={l1_md:.5f}")

    # Frobenius p-th power cosets F_0(T) + w(T^p)
    # w(Y) has deg <= K_frob = (n - 1) // p, so dim = K_frob + 1
    k_frob = (n - 1) // p
    coset_dim = k_frob + 1
    coset_size = q ** coset_dim
    # Identify indices (mod p) that form V_Frob: j = 0, p, 2p, ..., k_frob * p
    frob_pos = [k * p for k in range(coset_dim)]
    frob_weights = [q ** pos for pos in frob_pos]
    v_frob_offsets = []
    for c_idx in range(coset_size):
        tmp = c_idx
        off = 0
        for pos_w in frob_weights:
            digit = tmp % q
            tmp //= q
            off += digit * pos_w
        v_frob_offsets.append(off)
    v_frob_set = set(v_frob_offsets)

    # Enumerate coset representatives F_0 in M_n having 0 at all frob_pos
    coset_reps = []
    for w in range(num_mn):
        ok = True
        tmp = w
        for pos in range(n):
            digit = tmp % q
            tmp //= q
            if pos in frob_pos and digit != 0:
                ok = False
                break
        if ok:
            coset_reps.append(w)

    assert len(coset_reps) * coset_size == num_mn
    n_cosets = len(coset_reps)
    sqrt_bench = 1.0 / math.sqrt(coset_size)
    print(f"    Frobenius p-th cosets F_0 + w(T^{p}): dim={coset_dim}, |V|={coset_size}, "
          f"n_cosets={n_cosets} (sqrt|V|^-1={sqrt_bench:.4f}):")

    for w_name, w_fn in [("gevrey_exp", cutoffs[0][1]), ("gevrey_bump", cutoffs[1][1])]:
        w_vec = [w_fn(d / n) for d in range(L + 1)]
        gamma_arr = [0.0] * num_mn
        for w in range(num_mn):
            val = 0.0
            for d in range(L + 1):
                if w_vec[d] != 0.0 and G_by_d[d][w] != 0:
                    val += w_vec[d] * G_by_d[d][w]
            gamma_arr[w] = val

        sum_abs_c = 0.0
        sum_l1_c = 0.0
        max_abs_c = 0.0
        sum_signed_c = 0.0
        for f0 in coset_reps:
            c_val = 0.0
            l1_val = 0.0
            for off in v_frob_offsets:
                w = f0 + off
                ws = shift_idx[w]
                prod_g = gamma_arr[w] * gamma_arr[ws]
                c_val += prod_g
                l1_val += abs(prod_g)
            sum_signed_c += c_val
            sum_abs_c += abs(c_val)
            sum_l1_c += l1_val
            if abs(c_val) > max_abs_c:
                max_abs_c = abs(c_val)

        assert abs(sum_signed_c / num_mn - summary_primary[w_name]["K_all"]) < 1e-12
        mean_abs_c = sum_abs_c / n_cosets
        mean_l1_c = sum_l1_c / n_cosets
        ratio_cancel = mean_abs_c / mean_l1_c if mean_l1_c > 0 else 0.0
        print(f"      Gamma_lo[{w_name:11s}]: mean|sum|={mean_abs_c:.4f}, mean(L1)={mean_l1_c:.4f}, "
              f"|sum|/L1={ratio_cancel:.4f} (cancel={1.0 - ratio_cancel:.2%}), "
              f"max|sum|/|V|={max_abs_c / coset_size:.4f}")
        summary_primary[w_name]["coset_cancel_rate"] = 1.0 - ratio_cancel
        summary_primary[w_name]["coset_abs_over_l1"] = ratio_cancel
        summary_primary[w_name]["coset_size"] = float(coset_size)

    sum_abs_mu = 0.0
    sum_l1_mu = 0.0
    for f0 in coset_reps:
        mu_val = 0.0
        mu_l1 = 0.0
        for off in v_frob_offsets:
            w = f0 + off
            ws = shift_idx[w]
            prod_mu = tbl.mu[base + w] * tbl.mu[base + ws]
            mu_val += prod_mu
            mu_l1 += abs(prod_mu)
        sum_abs_mu += abs(mu_val)
        sum_l1_mu += mu_l1
    mean_abs_mu = sum_abs_mu / n_cosets
    mean_l1_mu = sum_l1_mu / n_cosets
    mu_ratio = mean_abs_mu / mean_l1_mu if mean_l1_mu > 0 else 0.0
    print(f"      pure mu             : mean|sum|={mean_abs_mu:.4f}, mean(L1)={mean_l1_mu:.4f}, "
          f"|sum|/L1={mu_ratio:.4f} (cancel={1.0 - mu_ratio:.2%})")

    return summary_primary


def run_part3() -> None:
    print("=" * 88)
    print("[PART 3] Odd-q Compact Box K_h(w_lo), (d1, d2) Matrix & Frobenius Coset Cancellation")
    print("=" * 88)

    cutoffs: list[tuple[str, Callable[[float], float]]] = [
        ("gevrey_exp", lambda x: w_gevrey_exp(x, 0.45)),
        ("gevrey_bump", lambda x: w_gevrey_bump(x, 0.15, 0.45)),
        ("piecewise_lin", lambda x: w_piecewise_lin(x, 0.45)),
        ("hard_0.45", lambda x: w_hard(x, 0.45)),
    ]

    # Reference checks on cutoff properties
    print("  Cutoff check at x = 0.00, 0.15, 0.30, 0.44, 0.45, 0.50:")
    for w_name, w_fn in cutoffs:
        vals = [w_fn(x) for x in [0.00, 0.15, 0.30, 0.44, 0.45, 0.50]]
        print(f"    {w_name:14s}: " + "  ".join(f"{v:.6f}" for v in vals))

    specs = [
        (FiniteField(3, 1), [6, 7, 8, 9]),
        (FiniteField(5, 1), [5, 6]),
    ]

    summary_rows = []
    for F, n_list in specs:
        max_n = max(n_list)
        t_tbl = time.time()
        tbl = PolyTable(F, max_n)
        # Cross-check PolyTable.mu against mu_pellet_stickelberger on all deg 2..4
        for d in range(2, min(4, max_n) + 1):
            for idx in range(tbl.q_pows[d], 2 * tbl.q_pows[d]):
                assert tbl.mu[idx] == mu_pellet_stickelberger(F, tbl.polys[idx])
        print(f"\n  Built {F.name} table up to deg {max_n} in {time.time() - t_tbl:.3f}s")

        for n in n_list:
            h_const: Poly = (1,)
            h_maxdeg: Poly = tuple([1] + [0] * (n - 2) + [1])  # T^(n-1) + 1
            for h_poly, h_label in [(h_const, "h=1"), (h_maxdeg, f"h=T^{n-1}+1")]:
                res = analyze_case(F, n, h_poly, h_label, tbl, cutoffs, delta=0.05, print_matrix=True)
                summary_rows.append((F.name, n, h_label, res))

    for w_name in ["gevrey_exp", "gevrey_bump"]:
        print("\n" + "=" * 88)
        print(f"[SUMMARY TABLE] Cutoff {w_name} on [0, 0.45]")
        print("=" * 88)
        print(
            f"{'Field':6s} | {'n':>2s} | {'Shift':11s} | {'|K_h(w_lo)|':>12s} | "
            f"{'n^2|K|/S_q':>10s} | {'n^2|K_cop|/S_q':>14s} | "
            f"{'low_L1/S_q*n^2':>14s} | {'upp_L1/S_q*n^2':>14s} | {'Frob_cancel':>11s}"
        )
        print("-" * 110)
        for fname, n, h_label, r_dict in summary_rows:
            r = r_dict[w_name]
            scale = (n * n) / r["Sq"]
            low_norm = r["low_diag_l1"] * scale
            upp_norm = r["upper_l1"] * scale
            print(
                f"{fname:6s} | {n:2d} | {h_label:11s} | {r['abs_K_all']:12.6e} | "
                f"{r['norm_ratio_all']:10.5f} | {r['norm_ratio_cop']:14.5f} | "
                f"{low_norm:14.5f} | {upp_norm:14.5f} | {r['coset_cancel_rate']:10.2%}"
            )


def main() -> None:
    t_start = time.time()
    run_part1_part2()
    run_part3()
    print(f"\nTotal runtime: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
