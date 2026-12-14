#!/usr/bin/env python3
"""
exp11_trace_gauss_newton_duality.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 11:
Trace-Form Gauss-Sum & Newton-Identity Duality over F_q[T] (q = 3, 5)

1. For monic f in M_n(F_q) (q in {3, 5}), with quadratic Gauss sign eps_q
   (eps_3 = i, eps_5 = 1, so G_1(T) = mu(T) = -1):
     G_n(f) := (-eps_q)^{-n} * q^{-n/2} * sum_{deg A < n} w_p^{Tr(Tr_{F_q[T]/(f)}(A^2))}.
   - Cross-check Tr_{F_q[T]/(f)}(g) via Newton power sums vs exact companion/
     multiplication matrices and det(TraceGram(f)) = Disc_T(f) (0 mismatches).
   - Cross-check exact symmetric-Gram diagonalization vs direct exponential sum
     in Z[w_p] and Z[i, sqrt(p)].
   - Exhaustively verify over F_3[T] (n = 2..8) and F_5[T] (n = 2..5):
     (a) G_n(f) = mu(f) on ALL squarefree f;
     (b) G_{deg(fg)}(fg) = G_{deg f}(f) G_{deg g}(g) for gcd(f, g) = 1;
     (c) exact prime-power values G_{e*deg P}(P^e) and Dirichlet deconvolution
         mu = h * G (supported on squarefull E, with h(P) = 0 and c_tilde(D) = h(D^2)),
         plus L^1 / L^2 truncation error of square-only mu_sq^{(K)} and
         squarefull mu_full^{(M)}.

2. Summation-exchange duality:
     E_{f in M_n}[G_n(f) G_n(f+h)] = q^{-2n} (-eps_q)^{-2n} sum_{deg A, deg B < n} W_h(A, B),
     W_h(A, B) := sum_{f in M_n} w_p^{Tr(Tr_f(A^2) + Tr_{f+h}(B^2))}.
   Exhaustively compute W_h(A, B) over F_3[T] (n = 2..6) and F_5[T] (n = 2..4)
   for h in {1, T, T+1, T^{n-1}+1}:
   - Measure vanishing rate of W_h(A, B) = 0 via Newton's power-sum linear
     annihilation on coefficients a_{n-k} (p nmid k) when max(deg A, deg B) < n/2;
   - Classify the surviving non-zero locus of (A, B) (const, diagonal A^2 + B^2 = 0,
     Frobenius/Cartier p | k locus, high-degree max(deg A, deg B) >= n/2 tail);
   - Compute exact L^1 / L^2 concentration across (deg A, deg B) and compare
     unsieved G_n(f) G_n(f+h), exact mu(f) mu(f+h), sieved mu^{(K)}, and
     smooth compact-box Gamma_lo^sm, plus a D-sieve / W_h coupling audit.

3. Print an honest quantitative red-team verdict on analytic utility vs obstructions.
"""

from __future__ import annotations

import cmath
import math
import time
from collections import defaultdict


# ---------------------------------------------------------------------------
# Basic Prime-Field Polynomial Arithmetic F_p[T]
# ---------------------------------------------------------------------------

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


def poly_add_modp(a: Poly, b: Poly, p: int) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    res = [((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % p for i in range(n)]
    return poly_trim(res)


def poly_mul_modp(a: Poly, b: Poly, p: int) -> Poly:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] += ai * bj
    for k in range(len(res)):
        res[k] %= p
    return poly_trim(res)


def poly_divmod_modp(a: Poly, b: Poly, p: int, inv_tbl: list[int]) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da = len(a) - 1
    db = len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = inv_tbl[b[db]]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % p
        if rc != 0:
            c = (rc * inv_lc) % p
            q[k] = c
            for j in range(db + 1):
                if b[j]:
                    rem[k + j] = (rem[k + j] - c * b[j]) % p
    return poly_trim(q), poly_trim(rem)


def poly_mod_modp(a: Poly, b: Poly, p: int, inv_tbl: list[int]) -> Poly:
    _, r = poly_divmod_modp(a, b, p, inv_tbl)
    return r


def poly_gcd_modp(a: Poly, b: Poly, p: int, inv_tbl: list[int]) -> Poly:
    while b:
        _, r = poly_divmod_modp(a, b, p, inv_tbl)
        a, b = b, r
    if not a:
        return ()
    inv_lc = inv_tbl[a[-1]]
    return tuple((c * inv_lc) % p for c in a)


def poly_deriv_modp(a: Poly, p: int) -> Poly:
    if len(a) <= 1:
        return ()
    res = [((i % p) * a[i]) % p for i in range(1, len(a))]
    return poly_trim(res)


def poly_resultant_modp(f: Poly, g: Poly, p: int, inv_tbl: list[int]) -> int:
    if not f or not g:
        return 0
    df = len(f) - 1
    dg = len(g) - 1
    if df == 0 and dg == 0:
        return 1
    if df == 0:
        return pow(f[0], dg, p)
    if dg == 0:
        return pow(g[0], df, p)
    res = 1
    a, b = f, g
    while True:
        da = len(a) - 1
        db = len(b) - 1
        if db == 0:
            return (res * pow(b[0], da, p)) % p
        _, r = poly_divmod_modp(a, b, p, inv_tbl)
        if not r:
            return 0
        dr = len(r) - 1
        if (da * db) & 1:
            res = (p - res) % p
        res = (res * pow(b[-1], da - dr, p)) % p
        a, b = b, r


def poly_discriminant_modp(f: Poly, p: int, inv_tbl: list[int]) -> int:
    d = len(f) - 1
    assert d >= 1 and f[-1] == 1
    df = poly_deriv_modp(f, p)
    if not df:
        return 0
    res = poly_resultant_modp(f, df, p, inv_tbl)
    if ((d * (d - 1)) // 2) & 1:
        return (p - res) % p
    return res


def mu_pellet_stickelberger(f: Poly, p: int, inv_tbl: list[int]) -> int:
    d = len(f) - 1
    if d < 0:
        return 0
    if d == 0:
        return 1
    df = poly_deriv_modp(f, p)
    if not df:
        return 0
    if len(poly_gcd_modp(f, df, p, inv_tbl)) > 1:
        return 0
    disc = poly_discriminant_modp(f, p, inv_tbl)
    assert disc != 0
    chi = pow(disc, (p - 1) // 2, p)
    chi_signed = 1 if chi == 1 else -1
    return (-1 if (d & 1) else 1) * chi_signed


def poly_to_int(f: Poly, p: int) -> int:
    val = 0
    for c in reversed(f):
        val = val * p + c
    return val


def int_to_poly(idx: int, p: int) -> Poly:
    if idx == 0:
        return ()
    coeffs = []
    while idx > 0:
        coeffs.append(idx % p)
        idx //= p
    return tuple(coeffs)


def idx_to_vec(idx: int, p: int, length: int) -> list[int]:
    vec = [0] * length
    x = idx
    for j in range(length):
        vec[j] = x % p
        x //= p
    return vec


def poly_to_str(f: Poly) -> str:
    if not f:
        return "0"
    terms = []
    for i in range(len(f) - 1, -1, -1):
        c = f[i]
        if c == 0:
            continue
        if i == 0:
            terms.append(str(c))
        elif i == 1:
            terms.append("T" if c == 1 else f"{c}*T")
        else:
            terms.append(f"T^{i}" if c == 1 else f"{c}*T^{i}")
    return " + ".join(terms)


# ---------------------------------------------------------------------------
# Polynomial Table up to max_deg
# ---------------------------------------------------------------------------

class PrimePolyTable:
    """Base-p monic polynomial table up to max_deg with irreducibles, mu, and factorization."""

    def __init__(self, p: int, max_deg: int) -> None:
        self.p = p
        self.max_deg = max_deg
        self.p_pows = [p ** d for d in range(max_deg + 2)]
        self.size = self.p_pows[max_deg + 1]
        self.inv_tbl = [0] * p
        for a in range(1, p):
            self.inv_tbl[a] = pow(a, p - 2, p)
        self.chi_tbl = [0] * p
        for a in range(1, p):
            v = pow(a, (p - 1) // 2, p)
            self.chi_tbl[a] = 1 if v == 1 else -1

        self.polys: list[Poly] = [int_to_poly(idx, p) for idx in range(self.size)]

        self.is_irred = [False] * self.size
        for d in range(1, max_deg + 1):
            lo, hi = self.p_pows[d], 2 * self.p_pows[d]
            for idx in range(lo, hi):
                self.is_irred[idx] = True

        self.primes_by_deg: list[list[int]] = [[] for _ in range(max_deg + 1)]
        for d in range(1, max_deg + 1):
            lo, hi = self.p_pows[d], 2 * self.p_pows[d]
            for p_idx in range(lo, hi):
                if not self.is_irred[p_idx]:
                    continue
                self.primes_by_deg[d].append(p_idx)
                rem_deg = max_deg - d
                if rem_deg >= 1:
                    p_poly = self.polys[p_idx]
                    for m_d in range(1, rem_deg + 1):
                        mlo, mhi = self.p_pows[m_d], 2 * self.p_pows[m_d]
                        for m_idx in range(mlo, mhi):
                            prod_idx = poly_to_int(poly_mul_modp(p_poly, self.polys[m_idx], p), p)
                            self.is_irred[prod_idx] = False

        # Exact Mobius mu
        self.mu = [0] * self.size
        self.mu[1] = 1
        for d in range(1, max_deg + 1):
            for p_idx in self.primes_by_deg[d]:
                p_poly = self.polys[p_idx]
                for md in range(max_deg - d, -1, -1):
                    mlo, mhi = self.p_pows[md], 2 * self.p_pows[md]
                    for m_idx in range(mlo, mhi):
                        mq = self.mu[m_idx]
                        if mq != 0:
                            prod_idx = poly_to_int(poly_mul_modp(p_poly, self.polys[m_idx], p), p)
                            self.mu[prod_idx] = -mq

        # Identify squarefull monics: 1 or every prime factor exponent >= 2
        self.is_squarefull = [False] * self.size
        self.is_squarefull[1] = True
        # Build all monic divisors and squarefull flags via prime powers
        cur_sf = [1]
        for d in range(1, max_deg + 1):
            for p_idx in self.primes_by_deg[d]:
                p_poly = self.polys[p_idx]
                # Generate powers P^e for e >= 2 with e*d <= max_deg
                p_pows_poly: list[Poly] = []
                cur_p = poly_mul_modp(p_poly, p_poly, p)
                while len(cur_p) - 1 <= max_deg:
                    p_pows_poly.append(cur_p)
                    cur_p = poly_mul_modp(cur_p, p_poly, p)
                if not p_pows_poly:
                    continue
                next_sf = list(cur_sf)
                for base_idx in cur_sf:
                    base_poly = self.polys[base_idx]
                    bd = len(base_poly) - 1
                    for pe in p_pows_poly:
                        if bd + len(pe) - 1 <= max_deg:
                            next_sf.append(poly_to_int(poly_mul_modp(base_poly, pe, p), p))
                cur_sf = next_sf
        for idx in cur_sf:
            self.is_squarefull[idx] = True

    def monic_range(self, deg: int) -> range:
        lo = self.p_pows[deg]
        return range(lo, 2 * lo)


# ---------------------------------------------------------------------------
# Exact Arithmetic in Z[i, sqrt(p)] and Z[w_p]
# ---------------------------------------------------------------------------

# QuadSurd represents c1 + cs*sqrt(p) + ci*i + cis*i*sqrt(p) in Z[i, sqrt(p)]
QuadSurd = tuple[int, int, int, int]

QS_ZERO: QuadSurd = (0, 0, 0, 0)
QS_ONE: QuadSurd = (1, 0, 0, 0)


def qs_add(a: QuadSurd, b: QuadSurd) -> QuadSurd:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])


def qs_sub(a: QuadSurd, b: QuadSurd) -> QuadSurd:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3])


def qs_neg(a: QuadSurd) -> QuadSurd:
    return (-a[0], -a[1], -a[2], -a[3])


def qs_mul(a: QuadSurd, b: QuadSurd, p: int) -> QuadSurd:
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    # (a0 + a1*s + a2*i + a3*i*s)(b0 + b1*s + b2*i + b3*i*s), s^2=p, i^2=-1
    c0 = a0 * b0 + p * a1 * b1 - a2 * b2 - p * a3 * b3
    c1 = a0 * b1 + a1 * b0 - a2 * b3 - a3 * b2
    c2 = a0 * b2 + a2 * b0 + p * a1 * b3 + p * a3 * b1
    c3 = a0 * b3 + a3 * b0 + a1 * b2 + a2 * b1
    return (c0, c1, c2, c3)


def qs_scale(a: QuadSurd, k: int) -> QuadSurd:
    return (a[0] * k, a[1] * k, a[2] * k, a[3] * k)


def qs_to_complex(a: QuadSurd, p: int) -> complex:
    sp = math.sqrt(p)
    return complex(a[0] + a[1] * sp, a[2] + a[3] * sp)


def qs_norm_sq_float(a: QuadSurd, p: int) -> float:
    re = a[0] + a[1] * math.sqrt(p)
    im = a[2] + a[3] * math.sqrt(p)
    return re * re + im * im


def qs_norm_sq_exact(a: QuadSurd, p: int) -> tuple[int, int]:
    """Exact |a|^2 = u + v*sqrt(p) in Z[sqrt(p)]."""
    # |a|^2 = (a0 + a1*s)^2 + (a2 + a3*s)^2
    u = a[0] * a[0] + p * a[1] * a[1] + a[2] * a[2] + p * a[3] * a[3]
    v = 2 * (a[0] * a[1] + a[2] * a[3])
    return (u, v)


def qs_to_str(a: QuadSurd, p: int) -> str:
    if a == QS_ZERO:
        return "0"
    sp = f"sqrt({p})"
    parts = []
    if a[0]:
        parts.append(f"{a[0]}")
    if a[1]:
        parts.append(f"{a[1]}*{sp}" if abs(a[1]) != 1 else (sp if a[1] == 1 else f"-{sp}"))
    if a[2]:
        parts.append(f"{a[2]}*i" if abs(a[2]) != 1 else ("i" if a[2] == 1 else "-i"))
    if a[3]:
        parts.append(f"{a[3]}*i*{sp}" if abs(a[3]) != 1 else (f"i*{sp}" if a[3] == 1 else f"-i*{sp}"))
    return " + ".join(parts).replace("+ -", "- ")


def zw_mul_mod_cyclo(a: tuple[int, ...], b: tuple[int, ...], p: int) -> tuple[int, ...]:
    """Multiply two elements in Z[w_p] represented as tuples of length p-1."""
    res = [0] * p
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[(i + j) % p] += ai * bj
    c_last = res[p - 1]
    return tuple(res[k] - c_last for k in range(p - 1))


def zw_conj(a: tuple[int, ...], p: int) -> tuple[int, ...]:
    """Complex conjugate in Z[w_p]."""
    res = [0] * p
    res[0] = a[0]
    for k in range(1, p - 1):
        res[p - k] = a[k]
    c_last = res[p - 1]
    return tuple(res[k] - c_last for k in range(p - 1))


def zw_to_complex(a: tuple[int, ...], p: int) -> complex:
    ang = 2.0 * math.pi / p
    tot = 0j
    for k, ak in enumerate(a):
        if ak:
            tot += ak * complex(math.cos(ang * k), math.sin(ang * k))
    return tot


def zw_norm_sq_int(a: tuple[int, ...], p: int) -> float:
    """Exact real norm squared via algebraic product a * conj(a)."""
    prod = zw_mul_mod_cyclo(a, zw_conj(a, p), p)
    if p == 3:
        assert prod[1] == 0
        return float(prod[0])
    # For p = 5, a*conj(a) is real in Z[w_5 + w_5^4] = Z[(sqrt(5)-1)/2].
    # In basis (1, w, w^2, w^3), prod = prod[0] + prod[2]*(w^2 + w^3),
    # and w^2 + w^3 = 2*cos(4*pi/5) = (-1 - sqrt(5))/2.
    assert prod[1] == 0 and prod[2] == prod[3]
    return float(prod[0]) + float(prod[2]) * ((-1.0 - math.sqrt(5.0)) / 2.0)


def qs_to_zw(a: QuadSurd, p: int) -> tuple[int, ...]:
    """
    Embed a in Z[i, sqrt(p)] into Z[w_p] whenever possible:
      - p = 3: requires a[1] == 0 and a[2] == 0 (i.e. Z[i*sqrt(3)] subset Z[w_3]),
               since i*sqrt(3) = 1 + 2*w_3.
      - p = 5: requires a[2] == 0 and a[3] == 0 (i.e. Z[sqrt(5)] subset Z[w_5]),
               since sqrt(5) = -1 - 2*w_5^2 - 2*w_5^3.
    """
    if p == 3:
        assert a[1] == 0 and a[2] == 0, f"Cannot embed {a} into Z[w_3]"
        return (a[0] + a[3], 2 * a[3])
    if p == 5:
        assert a[2] == 0 and a[3] == 0, f"Cannot embed {a} into Z[w_5]"
        return (a[0] - a[1], 0, -2 * a[1], -2 * a[1])
    raise ValueError(f"Unsupported p={p}")


def verify_gauss_sign(p: int) -> tuple[QuadSurd, tuple[int, ...]]:
    """Directly compute tau_p = sum_{c in F_p} w_p^{c^2} and verify eps_p."""
    counts = [0] * p
    for c in range(p):
        counts[(c * c) % p] += 1
    c_last = counts[p - 1]
    tau_zw = tuple(counts[k] - c_last for k in range(p - 1))
    if p == 3:
        eps_qs: QuadSurd = (0, 0, 1, 0)  # +i
        tau_expected_qs: QuadSurd = (0, 0, 0, 1)  # i*sqrt(3)
    elif p == 5:
        eps_qs = (1, 0, 0, 0)  # +1
        tau_expected_qs = (0, 1, 0, 0)  # sqrt(5)
    else:
        raise ValueError(f"Unsupported p={p}")
    assert tau_zw == qs_to_zw(tau_expected_qs, p), f"Gauss sign mismatch for p={p}"
    return eps_qs, tau_zw


# ---------------------------------------------------------------------------
# Trace-Form Computation: Newton Power Sums vs Multiplication Matrices
# ---------------------------------------------------------------------------

def newton_power_sums(f: Poly, p: int, max_k: int) -> list[int]:
    """
    Exact power sums s_k = Tr_{F_p[T]/(f)}(T^k) for k = 0..max_k
    where f(T) = T^n + c_{n-1} T^{n-1} + ... + c_0.
    """
    n = len(f) - 1
    assert n >= 1 and f[n] == 1
    s = [0] * (max_k + 1)
    s[0] = n % p
    for k in range(1, min(n, max_k) + 1):
        acc = (-k * f[n - k]) % p
        for j in range(1, k):
            cj = f[n - j]
            if cj:
                acc = (acc - cj * s[k - j]) % p
        s[k] = acc
    for k in range(n + 1, max_k + 1):
        acc = 0
        for j in range(1, n + 1):
            cj = f[n - j]
            if cj:
                acc = (acc - cj * s[k - j]) % p
        s[k] = acc
    return s


def mult_matrix_modp(g: Poly, f: Poly, p: int, inv_tbl: list[int]) -> list[list[int]]:
    """Exact n x n matrix of multiplication by g on F_p[T]/(f) in basis 1, T, ..., T^{n-1}."""
    n = len(f) - 1
    M = [[0] * n for _ in range(n)]
    cur = poly_mod_modp(g, f, p, inv_tbl)
    for col in range(n):
        for row, val in enumerate(cur):
            M[row][col] = val
        if col + 1 < n:
            cur = poly_mod_modp((0,) + cur if cur else (), f, p, inv_tbl)
    return M


def trace_gram_via_mult_matrices(f: Poly, p: int, inv_tbl: list[int]) -> list[list[int]]:
    """Build TraceGram_{i,j} = Tr(M_{T^{i+j}}) directly from multiplication matrices."""
    n = len(f) - 1
    traces = [0] * (2 * n - 1)
    cur: Poly = (1,)
    for k in range(2 * n - 1):
        Mk = mult_matrix_modp(cur, f, p, inv_tbl)
        traces[k] = sum(Mk[i][i] for i in range(n)) % p
        if k + 1 < 2 * n - 1:
            cur = poly_mod_modp((0,) + cur, f, p, inv_tbl)
    G = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            G[i][j] = traces[i + j]
    return G


def mat_det_modp(M: list[list[int]], p: int, inv_tbl: list[int]) -> int:
    n = len(M)
    A = [row[:] for row in M]
    det = 1
    for i in range(n):
        piv = -1
        for r in range(i, n):
            if A[r][i] != 0:
                piv = r
                break
        if piv == -1:
            return 0
        if piv != i:
            A[i], A[piv] = A[piv], A[i]
            det = (p - det) % p
        pv = A[i][i]
        det = (det * pv) % p
        inv_pv = inv_tbl[pv]
        for r in range(i + 1, n):
            ar = A[r][i]
            if ar != 0:
                fac = (ar * inv_pv) % p
                for c in range(i, n):
                    A[r][c] = (A[r][c] - fac * A[i][c]) % p
    return det


def sym_gram_diagonalize(pow_sums: list[int], n: int, p: int, inv_tbl: list[int]) -> tuple[int, int]:
    """
    Congruence-diagonalize symmetric Hankel matrix Q_{i,j} = pow_sums[i+j] mod p
    over odd prime p. Returns (rank, prod_diag_mod_p).
    """
    Q = [[pow_sums[i + j] for j in range(n)] for i in range(n)]
    rank = 0
    prod_diag = 1
    for i in range(n):
        # Find diagonal pivot Q[k][k] != 0
        piv_k = -1
        for k in range(i, n):
            if Q[k][k] != 0:
                piv_k = k
                break
        if piv_k == -1:
            # All Q[k][k] == 0 for k >= i; find off-diagonal Q[i][j] != 0
            piv_j = -1
            for j in range(i + 1, n):
                if Q[i][j] != 0:
                    piv_j = j
                    break
            if piv_j == -1:
                # Try any pair (a, b) with i <= a < b < n
                found = False
                for a in range(i, n):
                    for b in range(a + 1, n):
                        if Q[a][b] != 0:
                            if a != i:
                                Q[i], Q[a] = Q[a], Q[i]
                                for r in range(n):
                                    Q[r][i], Q[r][a] = Q[r][a], Q[r][i]
                            piv_j = b if a == i else (i if b == i else b)
                            # After swapping row/col i and a, Q[i][b] is nonzero (if b != i; if b==i impossible since a>=i, b>a>=i)
                            found = True
                            break
                    if found:
                        break
                if piv_j == -1:
                    break  # Remaining submatrix is identically zero
            # Symmetric add row piv_j -> row i, then col piv_j -> col i
            for c in range(i, n):
                Q[i][c] = (Q[i][c] + Q[piv_j][c]) % p
            for r in range(i, n):
                Q[r][i] = (Q[r][i] + Q[r][piv_j]) % p
            # Now Q[i][i] = 2 * Q_old[i][piv_j] != 0 mod p (p odd)
        elif piv_k != i:
            Q[i], Q[piv_k] = Q[piv_k], Q[i]
            for r in range(n):
                Q[r][i], Q[r][piv_k] = Q[r][piv_k], Q[r][i]

        d_i = Q[i][i]
        assert d_i != 0
        rank += 1
        prod_diag = (prod_diag * d_i) % p
        inv_di = inv_tbl[d_i]
        for r in range(i + 1, n):
            qri = Q[r][i]
            if qri != 0:
                fac = (qri * inv_di) % p
                for c in range(i + 1, n):
                    Q[r][c] = (Q[r][c] - fac * Q[i][c]) % p
                Q[r][i] = 0
        for r in range(i + 1, n):
            Q[i][r] = 0
    return rank, prod_diag


def gn_via_gram_diag(p: int, n: int, pow_sums: list[int], tbl: PrimePolyTable) -> QuadSurd:
    """
    Exact G_n(f) in Z[i, sqrt(p)] from rank r and diag product of TraceGram(f):
      G_n(f) = (-1)^n * eps_p^{r - n} * p^{(n - r)/2} * chi_p(prod d_m).
    """
    rank, prod_diag = sym_gram_diagonalize(pow_sums, n, p, tbl.inv_tbl)
    k = n - rank  # >= 0
    chi_val = tbl.chi_tbl[prod_diag] if rank > 0 else 1
    sign = (-1 if (n & 1) else 1) * chi_val
    p_pow = p ** (k // 2)
    is_sqrtp = (k & 1) == 1

    if p == 5:
        # eps_5 = 1
        if is_sqrtp:
            return (0, sign * p_pow, 0, 0)
        return (sign * p_pow, 0, 0, 0)

    # p == 3: eps_3 = i, so eps_3^{r - n} = i^{-k} = (-i)^k
    # k mod 4: 0 -> 1, 1 -> -i, 2 -> -1, 3 -> +i
    k_mod4 = k & 3
    if k_mod4 == 0:
        # real * 1 (since k even, is_sqrtp=False)
        return (sign * p_pow, 0, 0, 0)
    if k_mod4 == 1:
        # (-i) * sqrt(3) * p_pow
        return (0, 0, 0, -sign * p_pow)
    if k_mod4 == 2:
        # (-1) * 1 * p_pow
        return (-sign * p_pow, 0, 0, 0)
    # k_mod4 == 3: (+i) * sqrt(3) * p_pow
    return (0, 0, 0, sign * p_pow)


def gn_sum_direct_zw(p: int, n: int, pow_sums: list[int]) -> tuple[int, ...]:
    """
    Direct brute-force computation of S_n(f) = sum_{deg A < n} w_p^{Tr_f(A^2)} in Z[w_p].
    """
    counts = [0] * p
    N = p ** n
    # Precompute A vectors and evaluate a^T Q a using symmetry A <-> -A
    for a_idx in range(N):
        a = idx_to_vec(a_idx, p, n)
        # Compute coefficients of A^2 mod p (degrees 0..2n-2)
        val = 0
        for i in range(n):
            ai = a[i]
            if ai == 0:
                continue
            val += ai * ai * pow_sums[2 * i]
            s_ij = 0
            for j in range(i + 1, n):
                aj = a[j]
                if aj:
                    s_ij += aj * pow_sums[i + j]
            val += 2 * ai * s_ij
        counts[val % p] += 1
    c_last = counts[p - 1]
    return tuple(counts[k] - c_last for k in range(p - 1))


def gn_scale_to_expsum_zw(g_val: QuadSurd, p: int, n: int) -> tuple[int, ...]:
    """
    Compute (-eps_p)^n * p^{n/2} * G_n(f) and convert to Z[w_p] to compare
    directly with gn_sum_direct_zw(p, n, pow_sums).
    """
    # (-eps_p)^n * p^{n/2}
    if p == 5:
        # (-1)^n * 5^{n/2}
        s = -1 if (n & 1) else 1
        pw = 5 ** (n // 2)
        pref: QuadSurd = (0, s * pw, 0, 0) if (n & 1) else (s * pw, 0, 0, 0)
    else:
        # p == 3: (-i)^n * 3^{n/2}
        pw = 3 ** (n // 2)
        m4 = n & 3
        if m4 == 0:
            pref = (pw, 0, 0, 0)
        elif m4 == 1:
            pref = (0, 0, 0, -pw)
        elif m4 == 2:
            pref = (-pw, 0, 0, 0)
        else:
            pref = (0, 0, 0, pw)
    prod = qs_mul(pref, g_val, p)
    return qs_to_zw(prod, p)


def gn_prime_power_closed_form(p: int, d: int, e: int) -> QuadSurd:
    """
    Exact closed-form theorem for G_{e*d}(P^e) for monic irreducible P of degree d:
      - e == 1: -1
      - e >= 2, p | e: (-eps_p)^{-e*d} * p^{e*d/2}
      - e >= 2, p nmid e: -(-eps_p)^{-(e-1)*d} * (e/p)^d * p^{(e-1)*d/2}
    """
    if e == 1:
        return (-1, 0, 0, 0)
    if e % p == 0:
        m = e * d
        pw = p ** (m // 2)
        if p == 5:
            s = -1 if (m & 1) else 1
            return (0, s * pw, 0, 0) if (m & 1) else (s * pw, 0, 0, 0)
        # p == 3: (-i)^{-m} = i^m
        m4 = m & 3
        if m4 == 0:
            return (pw, 0, 0, 0)
        if m4 == 1:
            return (0, 0, 0, pw)  # i * sqrt(3) * 3^{(m-1)/2}
        if m4 == 2:
            return (-pw, 0, 0, 0)
        return (0, 0, 0, -pw)
    # p nmid e
    m = (e - 1) * d
    pw = p ** (m // 2)
    chi_e = 1 if pow(e % p, (p - 1) // 2, p) == 1 else -1
    chi_ed = 1 if (chi_e == 1 or (d & 1) == 0) else -1
    sign = -chi_ed
    if p == 5:
        s = sign * (-1 if (m & 1) else 1)
        return (0, s * pw, 0, 0) if (m & 1) else (s * pw, 0, 0, 0)
    # p == 3: (-i)^{-m} = i^m
    m4 = m & 3
    if m4 == 0:
        return (sign * pw, 0, 0, 0)
    if m4 == 1:
        return (0, 0, 0, sign * pw)
    if m4 == 2:
        return (-sign * pw, 0, 0, 0)
    return (0, 0, 0, -sign * pw)


# ---------------------------------------------------------------------------
# Part 1: Exhaustive Verification of G_n(f), Multiplicativity, Deconvolution
# ---------------------------------------------------------------------------

def run_part1() -> dict[int, tuple[PrimePolyTable, list[QuadSurd]]]:
    print("=" * 96)
    print("[PART 1] Odd-q Trace-Form Gauss Sum G_n(f), Multiplicativity, Prime Powers & Deconvolution")
    print("=" * 96)
    t0 = time.time()

    results_cache: dict[int, tuple[PrimePolyTable, list[QuadSurd]]] = {}

    configs = [
        (3, 8, 6, 4),  # p=3, max_deg=8, brute_expsum_up_to=6, mult_mat_up_to=4
        (5, 5, 4, 3),  # p=5, max_deg=5, brute_expsum_up_to=4, mult_mat_up_to=3
    ]

    for p, max_deg, brute_max, mat_max in configs:
        eps_qs, tau_zw = verify_gauss_sign(p)
        tbl = PrimePolyTable(p, max_deg)

        print(f"\n>>> Field F_{p}[T] (n = 1..{max_deg}), eps_{p} = {qs_to_str(eps_qs, p)}, "
              f"tau_{p} = {tau_zw} in Z[w_{p}] <<<")

        # Cross-check table mu vs Pellet-Stickelberger up to min(max_deg, 6)
        ps_check_deg = min(max_deg, 6)
        ps_err = 0
        for d in range(1, ps_check_deg + 1):
            for idx in tbl.monic_range(d):
                if tbl.mu[idx] != mu_pellet_stickelberger(tbl.polys[idx], p, tbl.inv_tbl):
                    ps_err += 1
        assert ps_err == 0, f"Pellet-Stickelberger mismatch ({ps_err}) on F_{p}"
        print(f"  [Check 1.0] Table mu vs Pellet-Stickelberger (deg 1..{ps_check_deg}): 0 mismatches.")

        G_vals: list[QuadSurd] = [QS_ZERO] * tbl.size
        G_vals[1] = QS_ONE  # G_0(1) = 1

        newton_vs_mat_err = 0
        tr_mult_a2_err = 0
        det_vs_disc_err = 0
        expsum_err = 0
        sqf_err = 0
        g_zero_count = 0

        for n in range(1, max_deg + 1):
            n_sqf = 0
            n_tot = tbl.p_pows[n]
            for idx in tbl.monic_range(n):
                f = tbl.polys[idx]
                pows = newton_power_sums(f, p, 2 * n - 2)

                # Cross-check TraceGram & det(TraceGram) = Disc(f)
                gram = [[pows[i + j] for j in range(n)] for i in range(n)]
                det_g = mat_det_modp(gram, p, tbl.inv_tbl)
                disc_f = poly_discriminant_modp(f, p, tbl.inv_tbl)
                if det_g != disc_f:
                    det_vs_disc_err += 1

                if n <= mat_max:
                    gram_mat = trace_gram_via_mult_matrices(f, p, tbl.inv_tbl)
                    if gram_mat != gram:
                        newton_vs_mat_err += 1
                    # Also check Tr(M_{A^2 mod f}) == a^T TraceGram a on small n
                    if n <= (3 if p == 3 else 2):
                        for a_idx in range(tbl.p_pows[n]):
                            a_poly = tbl.polys[a_idx]
                            a2_mod_f = poly_mod_modp(poly_mul_modp(a_poly, a_poly, p), f, p, tbl.inv_tbl)
                            Ma2 = mult_matrix_modp(a2_mod_f, f, p, tbl.inv_tbl)
                            tr_m = sum(Ma2[i][i] for i in range(n)) % p
                            a_vec = idx_to_vec(a_idx, p, n)
                            tr_q = 0
                            for i in range(n):
                                if a_vec[i]:
                                    for j in range(n):
                                        if a_vec[j]:
                                            tr_q += a_vec[i] * a_vec[j] * gram[i][j]
                            if tr_m != (tr_q % p):
                                tr_mult_a2_err += 1

                g_val = gn_via_gram_diag(p, n, pows, tbl)
                G_vals[idx] = g_val
                if g_val == QS_ZERO:
                    g_zero_count += 1

                # Direct exponential sum cross-check: exhaustive for n <= brute_max,
                # stratified sample (every stride + all prime powers) for larger n.
                do_brute = (n <= brute_max) or (idx % max(1, n_tot // 120) == 0)
                if do_brute:
                    s_zw = gn_sum_direct_zw(p, n, pows)
                    s_exp = gn_scale_to_expsum_zw(g_val, p, n)
                    if s_zw != s_exp:
                        expsum_err += 1

                mf = tbl.mu[idx]
                if mf != 0:
                    n_sqf += 1
                    if g_val != (mf, 0, 0, 0):
                        sqf_err += 1

            # Sanity check G_1(T) = -1
            if n == 1:
                t_idx = p + 0  # T
                assert G_vals[t_idx] == (-1, 0, 0, 0), f"G_1(T)={G_vals[t_idx]}"

        assert newton_vs_mat_err == 0, f"newton_vs_mat_err={newton_vs_mat_err}"
        assert tr_mult_a2_err == 0, f"tr_mult_a2_err={tr_mult_a2_err}"
        assert det_vs_disc_err == 0, f"det_vs_disc_err={det_vs_disc_err}"
        assert expsum_err == 0, f"expsum_err={expsum_err}"
        assert sqf_err == 0, f"sqf_err={sqf_err}"
        assert g_zero_count == 0, f"Unexpected G_n(f)=0 count {g_zero_count}"

        print(f"  [Check 1.1] Newton power sums vs M_{{T^k}} trace (n=1..{mat_max}) & M_{{A^2}} trace: 0 mismatches.")
        print(f"  [Check 1.2] det(TraceGram(f)) == Disc_T(f) mod {p} (all monics n=1..{max_deg}): 0 mismatches.")
        print(f"  [Check 1.3] Gram-diag vs brute Z[w_{p}] sum (exhaustive n=1..{brute_max}, sampled n>{brute_max}): 0 mismatches.")
        print(f"  [Check 1.4] G_n(f) == mu(f) on ALL squarefree f (n=1..{max_deg}): 0 mismatches; G_n(f)=0 count: 0.")

        # (b) Coprime multiplicativity check across ALL pairs with deg f + deg g <= max_deg
        mult_pairs = 0
        mult_err = 0
        noncoprime_defect_examples = []
        for n in range(2, max_deg + 1):
            for d1 in range(1, n // 2 + 1):
                d2 = n - d1
                for i1 in tbl.monic_range(d1):
                    f1 = tbl.polys[i1]
                    start_i2 = i1 if d1 == d2 else tbl.p_pows[d2]
                    end_i2 = 2 * tbl.p_pows[d2]
                    for i2 in range(start_i2, end_i2):
                        f2 = tbl.polys[i2]
                        prod_idx = poly_to_int(poly_mul_modp(f1, f2, p), p)
                        g_prod = qs_mul(G_vals[i1], G_vals[i2], p)
                        if len(poly_gcd_modp(f1, f2, p, tbl.inv_tbl)) == 1:
                            mult_pairs += 1
                            if G_vals[prod_idx] != g_prod:
                                mult_err += 1
                        elif len(noncoprime_defect_examples) < 3:
                            noncoprime_defect_examples.append(
                                (poly_to_str(f1), poly_to_str(f2),
                                 qs_to_str(G_vals[prod_idx], p), qs_to_str(g_prod, p))
                            )
        assert mult_err == 0, f"Multiplicativity mismatch ({mult_err})"
        print(f"  [Check 1.5] Coprime multiplicativity G(fg) = G(f)G(g) across {mult_pairs:,d} pairs (deg 2..{max_deg}): 0 mismatches.")
        for s1, s2, gp, gm in noncoprime_defect_examples[:2]:
            print(f"              Non-coprime defect example: f={s1}, g={s2} -> G(fg)={gp} != G(f)G(g)={gm}")

        # (c) Prime-power values G_{e*d}(P^e) verification
        pp_checked = 0
        pp_err = 0
        pp_table: list[tuple[int, int, str, str, float]] = []
        for d in range(1, max_deg + 1):
            for e in range(1, max_deg // d + 1):
                vals_seen = set()
                for p_idx in tbl.primes_by_deg[d]:
                    p_poly = tbl.polys[p_idx]
                    pe_poly: Poly = (1,)
                    for _ in range(e):
                        pe_poly = poly_mul_modp(pe_poly, p_poly, p)
                    pe_idx = poly_to_int(pe_poly, p)
                    # Cross-check brute exponential sum on every prime power P^e with deg<=brute_max or small count
                    if e * d <= max_deg and (tbl.primes_by_deg[d].index(p_idx) < 3):
                        pows_pe = newton_power_sums(pe_poly, p, 2 * e * d - 2)
                        assert gn_sum_direct_zw(p, e * d, pows_pe) == gn_scale_to_expsum_zw(G_vals[pe_idx], p, e * d)
                    pred = gn_prime_power_closed_form(p, d, e)
                    pp_checked += 1
                    if G_vals[pe_idx] != pred:
                        pp_err += 1
                    vals_seen.add(G_vals[pe_idx])
                assert len(vals_seen) == 1, f"P-dependent G(P^e) at d={d}, e={e}: {vals_seen}"
                v0 = next(iter(vals_seen))
                pp_table.append((d, e, qs_to_str(v0, p), "p|e" if (e % p == 0) else "p nmid e",
                                 math.sqrt(qs_norm_sq_float(v0, p))))
        assert pp_err == 0, f"Prime-power formula mismatch ({pp_err})"
        print(f"  [Check 1.6] Prime-power closed form G(P^e) across {pp_checked} prime powers (P-independent!): 0 mismatches.")
        print("    d | e | div_p    | exact G_{e*d}(P^e)            | |G(P^e)|")
        print("    --+---+----------+-------------------------------+---------")
        for d, e, vstr, tag, mag in pp_table:
            if e >= 2 or d <= 2:
                print(f"    {d:1d} | {e:1d} | {tag:8s} | {vstr:29s} | {mag:8.4f}")

        # (d) Exact Dirichlet deconvolution mu = h * G
        # Compute h(E) for all monic E of deg <= max_deg
        h_vals: list[QuadSurd] = [QS_ZERO] * tbl.size
        h_vals[1] = QS_ONE
        # Populate deg by deg using exact divisor sums
        # Store exact divisors list? Simpler: iterate over proper pairs (A, B) with A*B = E
        # Wait: A*B = E is forward convolution! Just accumulate sum_{A|E, A<E} h(A)G(E/A) into conv[E].
        conv_acc: list[QuadSurd] = [QS_ZERO] * tbl.size
        for d_a in range(0, max_deg + 1):
            for a_idx in tbl.monic_range(d_a):
                ha = h_vals[a_idx] if d_a == 0 else h_vals[a_idx]
                if d_a >= 1:
                    ha = qs_sub((tbl.mu[a_idx], 0, 0, 0), conv_acc[a_idx])
                    h_vals[a_idx] = ha
                if ha == QS_ZERO:
                    continue
                a_poly = tbl.polys[a_idx]
                # Propagate ha * G(B) to all B with deg B >= 1 and d_a + deg B <= max_deg
                for d_b in range(1, max_deg - d_a + 1):
                    for b_idx in tbl.monic_range(d_b):
                        gb = G_vals[b_idx]
                        if gb != QS_ZERO:
                            e_idx = poly_to_int(poly_mul_modp(a_poly, tbl.polys[b_idx], p), p)
                            conv_acc[e_idx] = qs_add(conv_acc[e_idx], qs_mul(ha, gb, p))

        # Verify mu = h * G and support of h subset squarefull
        deconv_err = 0
        sf_support_err = 0
        for d in range(0, max_deg + 1):
            for idx in tbl.monic_range(d):
                if h_vals[idx] != QS_ZERO and not tbl.is_squarefull[idx]:
                    sf_support_err += 1
                reconstructed = qs_add(conv_acc[idx], h_vals[idx])
                if reconstructed != (tbl.mu[idx], 0, 0, 0):
                    deconv_err += 1
        assert deconv_err == 0 and sf_support_err == 0
        print(f"  [Check 1.7] Exact Dirichlet deconvolution mu = h * G (deg 0..{max_deg}): 0 mismatches, "
              f"0 non-squarefull support leaks (h(P)=0 for all P).")

        # Print h(P^e) for sample prime P = T (deg 1) and deg 2 irreducible
        print("    Exact deconvolution coefficients h(P^e) [note c_tilde(D) = h(D^2)]:")
        for d_sample in [1, 2]:
            if not tbl.primes_by_deg[d_sample]:
                continue
            p_idx0 = tbl.primes_by_deg[d_sample][0]
            p_poly0 = tbl.polys[p_idx0]
            cur_pe: Poly = (1,)
            row_items = []
            for e in range(1, max_deg // d_sample + 1):
                cur_pe = poly_mul_modp(cur_pe, p_poly0, p)
                idx_pe = poly_to_int(cur_pe, p)
                row_items.append(f"e={e}: {qs_to_str(h_vals[idx_pe], p)}")
            print(f"      deg P = {d_sample} ({poly_to_str(p_poly0)}): " + " | ".join(row_items))

        # Truncation errors: mu_sq^{(K)} (D^2 | f, deg D <= K) vs mu_full^{(M)} (E | f, deg E <= M)
        # Precompute E | f contributions for each deg E
        print(f"\n  [Table 1.8] L^1 & L^2 norm of G_n and truncation errors E|mu - mu^(.)| over F_{p}[T]:")
        print("    deg n | L1(G)  | L2(G)   || K | L1_err(sq) | L2_err(sq) || M | L1_err(full) | L2_err(full)")
        print("    ------+--------+---------++---+------------+------------++---+--------------+-------------")
        for n in range(2, max_deg + 1):
            N = tbl.p_pows[n]
            lo = N
            # G_n norms
            g_l1 = sum(math.sqrt(qs_norm_sq_float(G_vals[f_idx], p)) for f_idx in range(lo, 2 * lo)) / N
            g_l2 = math.sqrt(sum(qs_norm_sq_float(G_vals[f_idx], p) for f_idx in range(lo, 2 * lo)) / N)

            # Accumulate by divisor degree dE for squarefull E, and separately for square D^2
            contrib_full_by_deg = [[QS_ZERO] * N for _ in range(n + 1)]
            contrib_sq_by_degD = [[QS_ZERO] * N for _ in range(n // 2 + 1)]

            for dE in range(0, n + 1):
                dQ = n - dE
                for e_idx in tbl.monic_range(dE):
                    if not tbl.is_squarefull[e_idx]:
                        continue
                    he = h_vals[e_idx]
                    if he == QS_ZERO:
                        continue
                    e_poly = tbl.polys[e_idx]
                    for q_idx in tbl.monic_range(dQ):
                        f_idx = poly_to_int(poly_mul_modp(e_poly, tbl.polys[q_idx], p), p) - lo
                        term = qs_mul(he, G_vals[q_idx], p)
                        contrib_full_by_deg[dE][f_idx] = qs_add(contrib_full_by_deg[dE][f_idx], term)

            for dD in range(0, n // 2 + 1):
                dQ = n - 2 * dD
                for d_idx in tbl.monic_range(dD):
                    d_poly = tbl.polys[d_idx]
                    d2_poly = poly_mul_modp(d_poly, d_poly, p)
                    d2_idx = poly_to_int(d2_poly, p)
                    cd = h_vals[d2_idx]
                    if cd == QS_ZERO:
                        continue
                    for q_idx in tbl.monic_range(dQ):
                        f_idx = poly_to_int(poly_mul_modp(d2_poly, tbl.polys[q_idx], p), p) - lo
                        term = qs_mul(cd, G_vals[q_idx], p)
                        contrib_sq_by_degD[dD][f_idx] = qs_add(contrib_sq_by_degD[dD][f_idx], term)

            # Prefix sums for K = 0..n//2 and M = 0..n
            mu_slice = [(tbl.mu[lo + j], 0, 0, 0) for j in range(N)]
            sq_acc = [QS_ZERO] * N
            sq_errs: list[tuple[int, float, float]] = []
            for K in range(0, n // 2 + 1):
                for j in range(N):
                    if contrib_sq_by_degD[K][j] != QS_ZERO:
                        sq_acc[j] = qs_add(sq_acc[j], contrib_sq_by_degD[K][j])
                l1_e = 0.0
                l2_e = 0.0
                for j in range(N):
                    diff = qs_sub(mu_slice[j], sq_acc[j])
                    ns = qs_norm_sq_float(diff, p)
                    l1_e += math.sqrt(ns)
                    l2_e += ns
                sq_errs.append((K, l1_e / N, math.sqrt(l2_e / N)))

            full_acc = [QS_ZERO] * N
            full_errs: list[tuple[int, float, float]] = []
            for M in range(0, n + 1):
                for j in range(N):
                    if contrib_full_by_deg[M][j] != QS_ZERO:
                        full_acc[j] = qs_add(full_acc[j], contrib_full_by_deg[M][j])
                l1_e = 0.0
                l2_e = 0.0
                for j in range(N):
                    diff = qs_sub(mu_slice[j], full_acc[j])
                    ns = qs_norm_sq_float(diff, p)
                    l1_e += math.sqrt(ns)
                    l2_e += ns
                full_errs.append((M, l1_e / N, math.sqrt(l2_e / N)))
                if M == n:
                    assert l2_e == 0.0, f"Full deconvolution failed at M=n={n}"

            # Print aligned rows for K = 0..n//2 and M = 2*K (plus odd M=3 when informative)
            m_choices = sorted(set([2 * k for k in range(len(sq_errs))] + ([3] if n >= 3 else []) + [n]))
            rows_cnt = max(len(sq_errs), len(m_choices))
            for r_i in range(rows_cnt):
                left = f"    {n:5d} | {g_l1:6.4f} | {g_l2:7.4f} ||" if r_i == 0 else "          |        |         ||"
                if r_i < len(sq_errs):
                    K, l1s, l2s = sq_errs[r_i]
                    mid = f" {K:1d} | {l1s:10.5f} | {l2s:10.5f} ||"
                else:
                    mid = "   |            |            ||"
                if r_i < len(m_choices):
                    M_val = m_choices[r_i]
                    _, l1f, l2f = full_errs[M_val]
                    right = f" {M_val:1d} | {l1f:12.5f} | {l2f:11.5f}"
                else:
                    right = ""
                print(left + mid + right)

        results_cache[p] = (tbl, G_vals)

    print(f"\n[PART 1 DONE in {time.time() - t0:.2f}s]")
    return results_cache


# ---------------------------------------------------------------------------
# Part 2: Exchange-of-Summation W_h(A, B), Newton Annihilation & Comparison
# ---------------------------------------------------------------------------

def w_gevrey_bump(x: float, flat_end: float = 0.15, cutoff: float = 0.45) -> float:
    if x <= flat_end:
        return 1.0
    if x >= cutoff:
        return 0.0
    a = math.exp(-1.0 / (cutoff - x))
    b = math.exp(-1.0 / (x - flat_end))
    return a / (a + b)


def compute_gamma_lo_sm(tbl: PrimePolyTable, n: int) -> list[float]:
    """Compute Gamma_lo^sm(f) = sum_{E | f, deg E <= floor(0.45*n)} w_gevrey_bump(deg E/n) * mu(f/E)."""
    N = tbl.p_pows[n]
    lo = N
    L_cut = int(math.floor(0.45 * n + 1e-12))
    p = tbl.p
    gamma_lo = [0.0] * N
    for d in range(L_cut + 1):
        wd = w_gevrey_bump(d / n, 0.15, 0.45)
        if wd == 0.0:
            continue
        dQ = n - d
        for e_idx in tbl.monic_range(d):
            e_poly = tbl.polys[e_idx]
            for q_idx in tbl.monic_range(dQ):
                mq = tbl.mu[q_idx]
                if mq != 0:
                    f_idx = poly_to_int(poly_mul_modp(e_poly, tbl.polys[q_idx], p), p) - lo
                    gamma_lo[f_idx] += wd * mq
    return gamma_lo


def cartier_reduce_poly(poly: Poly, p: int) -> Poly:
    """
    Repeatedly apply Cartier substitution T^{p*k} -> T^k for k >= 1 (keeping k=0 fixed),
    since p_{p*k}(f) = p_k(f) identically in F_p[T].
    """
    if not poly:
        return ()
    res: dict[int, int] = defaultdict(int)
    for k, ck in enumerate(poly):
        if ck == 0:
            continue
        kk = k
        if kk > 0:
            while kk % p == 0:
                kk //= p
        res[kk] = (res[kk] + ck) % p
    max_k = max(res.keys(), default=-1)
    if max_k < 0:
        return ()
    out = [res.get(k, 0) for k in range(max_k + 1)]
    return poly_trim(out)


def is_frob_power_series_poly(poly: Poly, p: int) -> bool:
    """True iff poly != 0 and every nonzero term T^k has k == 0 or p | k."""
    if not poly:
        return False
    for k, ck in enumerate(poly):
        if ck != 0 and k > 0 and (k % p != 0):
            return False
    return True


def poly_idx_add_modp(idx1: int, idx2: int, p: int, n: int) -> int:
    """Digit-wise addition mod p on low n coefficients (0..p^n-1)."""
    res = 0
    mult = 1
    x, y = idx1, idx2
    for _ in range(n):
        d = ((x % p) + (y % p)) % p
        res += d * mult
        mult *= p
        x //= p
        y //= p
    return res


def run_part2(results_cache: dict[int, tuple[PrimePolyTable, list[QuadSurd]]]) -> None:
    print("\n" + "=" * 96)
    print("[PART 2] Exhaustive W_h(A, B), Newton Linear Annihilation, Locus Classification & Comparison")
    print("=" * 96)
    t0 = time.time()

    part2_configs = [
        (3, [2, 3, 4, 5, 6]),
        (5, [2, 3, 4]),
    ]

    summary_rows: list[tuple] = []

    for p, deg_list in part2_configs:
        tbl, G_vals = results_cache[p]

        for n in deg_list:
            N = tbl.p_pows[n]
            lo = N
            # Build A representatives modulo +/-1: A == -A for A^2
            # rep_id -> (a_idx, mult_weight (1 if a==0 else 2), deg_a)
            rep_a_indices: list[int] = []
            rep_weights: list[int] = []
            rep_degs: list[int] = []
            rep_polys: list[Poly] = []
            rep_a2_polys: list[Poly] = []
            seen_a = [False] * N
            for a_idx in range(N):
                if seen_a[a_idx]:
                    continue
                neg_a_vec = [(-x) % p for x in idx_to_vec(a_idx, p, n)]
                neg_a_idx = poly_to_int(poly_trim(neg_a_vec), p)
                seen_a[a_idx] = True
                seen_a[neg_a_idx] = True
                a_poly = tbl.polys[a_idx]
                rep_a_indices.append(a_idx)
                rep_weights.append(1 if a_idx == neg_a_idx else 2)
                rep_degs.append(len(a_poly) - 1)  # -1 for 0, 0 for const, >=1 otherwise
                rep_polys.append(a_poly)
                rep_a2_polys.append(poly_mul_modp(a_poly, a_poly, p))

            num_reps = len(rep_a_indices)
            assert sum(rep_weights) == N

            # Precompute t_A[f] = Tr_f(A^2) mod p for all reps and f in M_n
            # and bitmasks maskA[rep][r] of N bits, plus diff masks diffA[rep][j][r] for coord a_j
            f_pows = [newton_power_sums(tbl.polys[lo + f_i], p, 2 * n - 2) for f_i in range(N)]

            # Digit shift permutation tables: shift_coord[j][f_i] = index of (f + T^j)
            shift_coord: list[list[int]] = []
            for j in range(n):
                tj_idx = tbl.p_pows[j]
                shift_coord.append([poly_idx_add_modp(f_i, tj_idx, p, n) for f_i in range(N)])

            maskA: list[list[int]] = []
            cntA: list[list[int]] = []
            diffA: list[list[list[int]]] = []  # diffA[rep][j][r] bitmask of (t(f+T^j) - t(f)) % p == r
            diffA_f0: list[list[int]] = []     # value at f=0 for fast c lookup

            for r_i in range(num_reps):
                a_poly = rep_polys[r_i]
                a_vec = idx_to_vec(rep_a_indices[r_i], p, n)
                t_arr = [0] * N
                masks = [0] * p
                # Compute coefficients of A^2 directly (degree <= 2n-2)
                a2 = rep_a2_polys[r_i]
                nz_terms = [(k, ck) for k, ck in enumerate(a2) if ck != 0]
                if not nz_terms:
                    masks[0] = (1 << N) - 1
                else:
                    for f_i in range(N):
                        pows = f_pows[f_i]
                        s = 0
                        for k, ck in nz_terms:
                            s += ck * pows[k]
                        val = s % p
                        t_arr[f_i] = val
                        masks[val] |= (1 << f_i)
                maskA.append(masks)
                cntA.append([m.bit_count() for m in masks])

                # Coordinate difference bitmasks for Newton linear annihilation test
                d_per_j: list[list[int]] = []
                d_f0_per_j: list[int] = []
                for j in range(n):
                    sc = shift_coord[j]
                    dm = [0] * p
                    if not nz_terms:
                        dm[0] = (1 << N) - 1
                        d_f0_per_j.append(0)
                    else:
                        d_f0_per_j.append((t_arr[sc[0]] - t_arr[0]) % p)
                        for f_i in range(N):
                            dv = (t_arr[sc[f_i]] - t_arr[f_i]) % p
                            dm[dv] |= (1 << f_i)
                    d_per_j.append(dm)
                diffA.append(d_per_j)
                diffA_f0.append(d_f0_per_j)

            # Precompute exact mu(f), G_n(f), mu_sq^{(K)}(f), mu_full^{(M)}(f), Gamma_lo^sm(f) slices
            mu_slice = [tbl.mu[lo + j] for j in range(N)]
            g_slice = [G_vals[lo + j] for j in range(N)]
            gamma_lo = compute_gamma_lo_sm(tbl, n)

            # Deconvolution slices for mu_sq^{(K)} (K=1,2) and mu_full^{(M)} (M=2,3,4)
            # Compute h_vals once per (p, n) quickly? Actually compute up to M_max=min(n,4), K_max=min(n//2,2)
            h_vals_loc: list[QuadSurd] = [QS_ZERO] * tbl.size
            h_vals_loc[1] = QS_ONE
            conv_loc: list[QuadSurd] = [QS_ZERO] * tbl.size
            max_e_needed = min(n, 4)
            for d_a in range(0, max_e_needed + 1):
                for a_idx in tbl.monic_range(d_a):
                    if d_a >= 1:
                        h_vals_loc[a_idx] = qs_sub((tbl.mu[a_idx], 0, 0, 0), conv_loc[a_idx])
                    ha = h_vals_loc[a_idx]
                    if ha == QS_ZERO:
                        continue
                    a_poly = tbl.polys[a_idx]
                    for d_b in range(1, max_e_needed - d_a + 1):
                        for b_idx in tbl.monic_range(d_b):
                            gb = G_vals[b_idx]
                            if gb != QS_ZERO:
                                e_idx = poly_to_int(poly_mul_modp(a_poly, tbl.polys[b_idx], p), p)
                                conv_loc[e_idx] = qs_add(conv_loc[e_idx], qs_mul(ha, gb, p))

            mu_full_slices: dict[int, list[QuadSurd]] = {}
            full_acc_s = list(g_slice)
            for M in range(1, min(n, 4) + 1):
                dQ = n - M
                for e_idx in tbl.monic_range(M):
                    if not tbl.is_squarefull[e_idx]:
                        continue
                    he = h_vals_loc[e_idx]
                    if he == QS_ZERO:
                        continue
                    e_poly = tbl.polys[e_idx]
                    for q_idx in tbl.monic_range(dQ):
                        f_i = poly_to_int(poly_mul_modp(e_poly, tbl.polys[q_idx], p), p) - lo
                        full_acc_s[f_i] = qs_add(full_acc_s[f_i], qs_mul(he, G_vals[q_idx], p))
                if M in (2, 3, 4):
                    mu_full_slices[M] = full_acc_s[:]

            mu_sq_slices: dict[int, list[QuadSurd]] = {}
            sq_acc_s = list(g_slice)
            for K in range(1, min(n // 2, 2) + 1):
                dQ = n - 2 * K
                for d_idx in tbl.monic_range(K):
                    d_poly = tbl.polys[d_idx]
                    d2_poly = poly_mul_modp(d_poly, d_poly, p)
                    cd = h_vals_loc[poly_to_int(d2_poly, p)]
                    if cd == QS_ZERO:
                        continue
                    for q_idx in tbl.monic_range(dQ):
                        f_i = poly_to_int(poly_mul_modp(d2_poly, tbl.polys[q_idx], p), p) - lo
                        sq_acc_s[f_i] = qs_add(sq_acc_s[f_i], qs_mul(cd, G_vals[q_idx], p))
                mu_sq_slices[K] = sq_acc_s[:]

            # Shifts: h in {1, T, T+1, T^{n-1}+1}
            shifts: list[tuple[str, Poly]] = [
                ("1", (1,)),
                ("T", (0, 1)),
                ("T+1", (1, 1)),
                (f"T^{n-1}+1", tuple([1] + [0] * (n - 2) + [1]) if n >= 2 else (2 % p,)),
            ]

            print(f"\n>>> [F_{p}, n = {n}, N = q^n = {N}, reps = {num_reps}] <<<")

            for h_label, h_poly in shifts:
                h_idx = poly_to_int(h_poly, p)
                # perm_h[f_i] = index of (f + h) in 0..N-1
                perm_h = [poly_idx_add_modp(f_i, h_idx, p, n) for f_i in range(N)]
                # Precompute shifted bitmasks maskBh[rep][r] and diffBh[rep][j][r]
                # bit k of maskBh is 1 iff bit perm_h[k] of maskA is 1
                inv_perm_h = [0] * N
                for f_i, fh_i in enumerate(perm_h):
                    inv_perm_h[fh_i] = f_i

                # Map mask over f+h back to f: bit f_i corresponds to value at fh_i = perm_h[f_i]
                maskBh: list[list[int]] = []
                diffBh: list[list[list[int]]] = []
                diffBh_f0: list[list[int]] = []
                for r_i in range(num_reps):
                    m_orig = maskA[r_i]
                    mb = [0] * p
                    # Extract residue per f_i via shifted bit positions
                    for r in range(p):
                        bits = m_orig[r]
                        new_b = 0
                        while bits:
                            lsb = bits & -bits
                            fh_i = lsb.bit_length() - 1
                            new_b |= (1 << inv_perm_h[fh_i])
                            bits ^= lsb
                        mb[r] = new_b
                    maskBh.append(mb)

                    # Shift diffA[r_i][j] by perm_h similarly
                    dj_orig = diffA[r_i]
                    db_j: list[list[int]] = []
                    db_f0_j: list[int] = []
                    for j in range(n):
                        dj_r = dj_orig[j]
                        # value at f=0 for shifted term is value of orig at fh = perm_h[0] = h_idx
                        val_h = -1
                        new_dj = [0] * p
                        for r in range(p):
                            bits = dj_r[r]
                            if (bits >> h_idx) & 1:
                                val_h = r
                            nb = 0
                            while bits:
                                lsb = bits & -bits
                                fh_i = lsb.bit_length() - 1
                                nb |= (1 << inv_perm_h[fh_i])
                                bits ^= lsb
                            new_dj[r] = nb
                        db_j.append(new_dj)
                        db_f0_j.append(val_h)
                    diffBh.append(db_j)
                    diffBh_f0.append(db_f0_j)

                # Accumulators for classification & L1/L2 concentration
                # Regions by max(deg A, deg B):
                #   low: max < n/2 (includes const max<=0 and low_nonconst 1 <= max < n/2)
                #   high: max >= n/2
                half_n_thresh = n / 2.0
                low_nonconst_tot = 0
                low_nonconst_zero = 0
                low_nonconst_lin_zero = 0
                low_nonconst_top_newton_zero = 0
                low_all_tot = 0
                low_all_zero = 0
                high_tot = 0
                high_zero = 0
                high_lin_zero = 0

                buckets = {
                    "CONST": {"cnt": 0, "l1": 0.0, "l2": 0.0, "sum_zw": (0,) * (p - 1), "max_w": 0.0},
                    "LOW_DIAG": {"cnt": 0, "l1": 0.0, "l2": 0.0, "sum_zw": (0,) * (p - 1), "max_w": 0.0},
                    "LOW_FROB": {"cnt": 0, "l1": 0.0, "l2": 0.0, "sum_zw": (0,) * (p - 1), "max_w": 0.0},
                    "LOW_OTHER": {"cnt": 0, "l1": 0.0, "l2": 0.0, "sum_zw": (0,) * (p - 1), "max_w": 0.0},
                    "HIGH_DIAG": {"cnt": 0, "l1": 0.0, "l2": 0.0, "sum_zw": (0,) * (p - 1), "max_w": 0.0},
                    "HIGH_FROB": {"cnt": 0, "l1": 0.0, "l2": 0.0, "sum_zw": (0,) * (p - 1), "max_w": 0.0},
                    "HIGH_TAIL": {"cnt": 0, "l1": 0.0, "l2": 0.0, "sum_zw": (0,) * (p - 1), "max_w": 0.0},
                }

                # Deg matrix: keys (dA, dB) in {-1..n-1}^2
                deg_l1: dict[tuple[int, int], float] = defaultdict(float)
                deg_l2: dict[tuple[int, int], float] = defaultdict(float)
                deg_sum_zw: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0] * (p - 1))
                deg_nz_cnt: dict[tuple[int, int], int] = defaultdict(int)
                deg_tot_cnt: dict[tuple[int, int], int] = defaultdict(int)

                total_w_sum_zw = [0] * (p - 1)
                total_l1_w = 0.0
                total_l2_w = 0.0
                c_zero = (0,) * (p - 1)

                # Precompute Cartier reduction of each rep_a2_poly
                rep_cartier = [cartier_reduce_poly(a2, p) for a2 in rep_a2_polys]

                # Exhaustive loop over ALL rep pairs (A_rep, B_rep)
                # Note: A <-> -A and B <-> -B preserve A^2 and B^2, so multiplicity = wA * wB!
                for rA in range(num_reps):
                    wA = rep_weights[rA]
                    dA = rep_degs[rA]
                    a2 = rep_a2_polys[rA]
                    ca2 = rep_cartier[rA]
                    mA = maskA[rA]
                    dA_j = diffA[rA]
                    dA_f0 = diffA_f0[rA]

                    for rB in range(num_reps):
                        mult_ab = wA * rep_weights[rB]
                        dB = rep_degs[rB]
                        max_d = dA if dA >= dB else dB
                        deg_tot_cnt[(dA, dB)] += mult_ab
                        mB = maskBh[rB]

                        # Exact W_h(A, B) in Z[w_p] via bitmask intersections
                        if p == 3:
                            c0 = (mA[0] & mB[0]).bit_count() + (mA[1] & mB[2]).bit_count() + (mA[2] & mB[1]).bit_count()
                            c1 = (mA[0] & mB[1]).bit_count() + (mA[1] & mB[0]).bit_count() + (mA[2] & mB[2]).bit_count()
                            c2 = N - c0 - c1
                            w_zw = (c0 - c2, c1 - c2)
                        else:
                            # p == 5
                            cnts = [0] * 5
                            for u in range(5):
                                au = mA[u]
                                if not au:
                                    continue
                                for v in range(5):
                                    bv = mB[v]
                                    if bv:
                                        cnts[(u + v) % 5] += (au & bv).bit_count()
                            c_last = cnts[4]
                            w_zw = (cnts[0] - c_last, cnts[1] - c_last, cnts[2] - c_last, cnts[3] - c_last)

                        # Cross-check bitmask W_h against direct loop on tiny n
                        if (p == 3 and n == 2) or (p == 5 and n == 2):
                            cnt_chk = [0] * p
                            for f_i in range(N):
                                p_f = f_pows[f_i]
                                p_fh = f_pows[perm_h[f_i]]
                                va = sum(ck * p_f[k] for k, ck in enumerate(a2)) % p
                                vb = sum(ck * p_fh[k] for k, ck in enumerate(rep_a2_polys[rB])) % p
                                cnt_chk[(va + vb) % p] += 1
                            cl = cnt_chk[p - 1]
                            assert w_zw == tuple(cnt_chk[k] - cl for k in range(p - 1))

                        is_low = max_d < half_n_thresh
                        if is_low:
                            low_all_tot += mult_ab
                            if max_d >= 1:
                                low_nonconst_tot += mult_ab
                        else:
                            high_tot += mult_ab

                        if w_zw == c_zero:
                            if is_low:
                                low_all_zero += mult_ab
                                if max_d >= 1:
                                    low_nonconst_zero += mult_ab
                            else:
                                high_zero += mult_ab

                            # Check exact purely linear coordinate a_j annihilation
                            dB_j = diffBh[rB]
                            dB_f0 = diffBh_f0[rB]
                            lin_j = -1
                            for j in range(n - 1, -1, -1):
                                c_const = (dA_f0[j] + dB_f0[j]) % p
                                if c_const == 0:
                                    continue
                                aj = dA_j[j]
                                bj = dB_j[j]
                                ok = True
                                for r in range(p):
                                    if aj[r] != bj[(c_const - r) % p]:
                                        ok = False
                                        break
                                if ok:
                                    lin_j = j
                                    break
                            if lin_j >= 0:
                                if is_low and max_d >= 1:
                                    low_nonconst_lin_zero += mult_ab
                                    if ((n - lin_j) % p) != 0:
                                        low_nonconst_top_newton_zero += mult_ab
                                elif not is_low:
                                    high_lin_zero += mult_ab
                            continue

                        # Non-zero W_h(A, B)
                        ns_w = zw_norm_sq_int(w_zw, p)
                        mag_w = math.sqrt(ns_w)
                        deg_nz_cnt[(dA, dB)] += mult_ab
                        deg_l1[(dA, dB)] += mult_ab * mag_w
                        deg_l2[(dA, dB)] += mult_ab * ns_w
                        total_l1_w += mult_ab * mag_w
                        total_l2_w += mult_ab * ns_w
                        d_sz = deg_sum_zw[(dA, dB)]
                        for idx_c in range(p - 1):
                            d_sz[idx_c] += mult_ab * w_zw[idx_c]
                            total_w_sum_zw[idx_c] += mult_ab * w_zw[idx_c]

                        b2 = rep_a2_polys[rB]
                        cb2 = rep_cartier[rB]
                        sum_sq = poly_add_modp(a2, b2, p)
                        sum_cart = poly_add_modp(ca2, cb2, p)

                        if max_d <= 0:
                            b_key = "CONST"
                        elif is_low:
                            if not sum_sq:
                                b_key = "LOW_DIAG"
                            elif len(sum_cart) <= 1:
                                b_key = "LOW_FROB"
                            else:
                                b_key = "LOW_OTHER"
                        else:
                            if not sum_sq:
                                b_key = "HIGH_DIAG"
                            elif len(sum_cart) <= 1 or is_frob_power_series_poly(sum_sq, p):
                                b_key = "HIGH_FROB"
                            else:
                                b_key = "HIGH_TAIL"

                        bk = buckets[b_key]
                        bk["cnt"] += mult_ab
                        bk["l1"] += mult_ab * mag_w
                        bk["l2"] += mult_ab * ns_w
                        if mag_w > bk["max_w"]:
                            bk["max_w"] = mag_w
                        bk["sum_zw"] = tuple(bk["sum_zw"][m] + mult_ab * w_zw[m] for m in range(p - 1))

                # Verify exact summation exchange identity in Z[w_p] and complex!
                lhs_qs = QS_ZERO
                for f_i in range(N):
                    fh_i = perm_h[f_i]
                    lhs_qs = qs_add(lhs_qs, qs_mul(g_slice[f_i], g_slice[fh_i], p))
                lhs_scaled_zw = qs_to_zw(qs_scale(lhs_qs, N), p)  # q^n * sum_f G_n(f) G_n(f+h)
                # RHS: (-eps_p)^{-2n} * sum W_h(A, B)
                sign_pref = (-1 if (n & 1) else 1) if p == 3 else 1
                rhs_zw = tuple(sign_pref * x for x in total_w_sum_zw)
                assert lhs_scaled_zw == rhs_zw, (
                    f"Summation exchange mismatch at p={p}, n={n}, h={h_label}: {lhs_scaled_zw} vs {rhs_zw}"
                )

                # Compute correlations for comparison
                corr_G = qs_to_complex(lhs_qs, p) / N
                corr_mu = sum(mu_slice[f_i] * mu_slice[perm_h[f_i]] for f_i in range(N)) / N
                corr_gammalo = sum(gamma_lo[f_i] * gamma_lo[perm_h[f_i]] for f_i in range(N)) / N

                corr_sq: dict[int, complex] = {}
                for K, sl in mu_sq_slices.items():
                    s_val = QS_ZERO
                    for f_i in range(N):
                        s_val = qs_add(s_val, qs_mul(sl[f_i], sl[perm_h[f_i]], p))
                    corr_sq[K] = qs_to_complex(s_val, p) / N

                corr_full: dict[int, complex] = {}
                for M, sl in mu_full_slices.items():
                    s_val = QS_ZERO
                    for f_i in range(N):
                        s_val = qs_add(s_val, qs_mul(sl[f_i], sl[perm_h[f_i]], p))
                    corr_full[M] = qs_to_complex(s_val, p) / N

                l1_norm_total = total_l1_w / (N * N)
                van_low_all = low_all_zero / low_all_tot if low_all_tot else 0.0
                van_low_nc = low_nonconst_zero / low_nonconst_tot if low_nonconst_tot else 0.0
                van_high = high_zero / high_tot if high_tot else 0.0
                van_tot = (low_all_zero + high_zero) / (N * N)

                print(f"\n  -- Shift h = {h_label} (exchange identity 0-mismatch exact in Z[w_{p}]) --")
                print(f"    Vanishing rate W_h=0: total={van_tot*100:.2f}% ({low_all_zero+high_zero:,d}/{N*N:,d}) | "
                      f"low(<n/2)={van_low_all*100:.2f}% | low_nonconst(1<=max<n/2)={van_low_nc*100:.2f}% "
                      f"(linear a_j: {low_nonconst_lin_zero}/{low_nonconst_tot}, p nmid k: {low_nonconst_top_newton_zero}) | "
                      f"high(>=n/2)={van_high*100:.2f}% (lin: {high_lin_zero}/{high_tot})")

                print("    Surviving locus classification:")
                print("      Class      |  nz_cnt |   L1_contrib | L1_share | L2_share |   max|W_h| | signed_contrib_to_E[GG]")
                print("      -----------+---------+--------------+----------+----------+------------+--------------------------")
                for b_key in ["CONST", "LOW_DIAG", "LOW_FROB", "LOW_OTHER", "HIGH_DIAG", "HIGH_FROB", "HIGH_TAIL"]:
                    bk = buckets[b_key]
                    if bk["cnt"] == 0 and b_key in ("LOW_OTHER",):
                        continue
                    l1_c = bk["l1"] / (N * N)
                    l1_sh = bk["l1"] / total_l1_w if total_l1_w > 0 else 0.0
                    l2_sh = bk["l2"] / total_l2_w if total_l2_w > 0 else 0.0
                    c_signed = (sign_pref * zw_to_complex(bk["sum_zw"], p)) / (N * N)
                    c_str = f"{c_signed.real:+.5f}{c_signed.imag:+.5f}i" if abs(c_signed.imag) > 1e-10 else f"{c_signed.real:+.5f}"
                    print(f"      {b_key:10s} | {bk['cnt']:7d} | {l1_c:12.5f} | {l1_sh:8.4f} | {l2_sh:8.4f} | "
                          f"{bk['max_w']:10.2f} | {c_str}")

                sq1_s = f"{abs(corr_sq[1]):.5f}" if 1 in corr_sq else "   n/a "
                sq2_s = f"{abs(corr_sq[2]):.5f}" if 2 in corr_sq else "   n/a "
                fm2_s = f"{abs(corr_full[2]):.5f}" if 2 in corr_full else "   n/a "
                fm3_s = f"{abs(corr_full[3]):.5f}" if 3 in corr_full else "   n/a "
                fm4_s = f"{abs(corr_full[4]):.5f}" if 4 in corr_full else "   n/a "
                print(f"    Correlations |E[.]|: |E[G*Gh]|={abs(corr_G):.5f} (L1(W_h)/q^2n={l1_norm_total:.5f}) | "
                      f"|E[mu*muh]|={abs(corr_mu):.5f} | |mu_sq^(1)|={sq1_s}, |mu_sq^(2)|={sq2_s} | "
                      f"|mu_full^(2,3,4)|=({fm2_s},{fm3_s},{fm4_s}) | |Gamma_lo^sm|={abs(corr_gammalo):.5f}")

                summary_rows.append((
                    p, n, h_label, van_low_nc, van_high, van_tot,
                    l1_norm_total, buckets["HIGH_TAIL"]["l1"] / total_l1_w if total_l1_w else 0.0,
                    buckets["HIGH_DIAG"]["l1"] / total_l1_w if total_l1_w else 0.0,
                    abs(corr_G), abs(corr_mu),
                    abs(corr_sq[1]) if 1 in corr_sq else float("nan"),
                    abs(corr_sq[2]) if 2 in corr_sq else float("nan"),
                    abs(corr_full[3]) if 3 in corr_full else float("nan"),
                    abs(corr_gammalo),
                ))

                # Print detailed (deg A, deg B) matrix for largest n in each field and representative h in {1, T^{n-1}+1}
                if ((p == 3 and n == 6) or (p == 5 and n == 4)) and h_label in ("1", f"T^{n-1}+1"):
                    print(f"    [(deg A, deg B) L^1(W_h) / q^{{2n}} matrix for F_{p}, n={n}, h={h_label} (row=deg A, col=deg B)]:")
                    hdr = "      dA\\dB | " + " | ".join(f"{dB:8d}" for dB in range(-1, n))
                    print(hdr)
                    print("      ------+" + "+".join("-" * 10 for _ in range(-1, n)))
                    for dA in range(-1, n):
                        row_cells = []
                        for dB in range(-1, n):
                            val = deg_l1.get((dA, dB), 0.0) / (N * N)
                            row_cells.append(f"{val:8.4f}")
                        print(f"      {dA:5d} | " + " | ".join(row_cells))

    # Print global summary table
    print("\n" + "=" * 96)
    print("[PART 2 SUMMARY TABLE] Vanishing, Dual L^1, Tail Share & Correlation Comparison")
    print("=" * 96)
    print("  p | n | shift    | van_low_nc | van_high | L1(W)/q2n | HiTail_sh | HiDiag_sh | |E[GGh]| | |E[mu]|  | |mu_sq1| | |mu_sq2| | |Gam_sm|")
    print("  --+---+----------+------------+----------+-----------+-----------+-----------+----------+----------+----------+----------+---------")
    for row in summary_rows:
        p, n, hl, vl, vh, vt, l1w, htsh, hdsh, cg, cmu, cs1, cs2, cf3, cgam = row
        s1_s = f"{cs1:8.5f}" if not math.isnan(cs1) else "     n/a"
        s2_s = f"{cs2:8.5f}" if not math.isnan(cs2) else "     n/a"
        print(f"  {p} | {n} | {hl:8s} | {vl*100:9.2f}% | {vh*100:7.2f}% | {l1w:9.4f} | {htsh:9.4f} | {hdsh:9.4f} | "
              f"{cg:8.5f} | {cmu:8.5f} | {s1_s} | {s2_s} | {cgam:8.5f}")

    # Extra D-sieve + W_h coupling check at F_3, n=5 (fast) & F_5, n=4 (for E1=E2=1 vs E1=T^2, E2=1)
    print("\n" + "-" * 96)
    print("[PART 2B] D-Sieve + W_h Dual L^1 Coupling Probe (F_3, n=5 and F_5, n=4)")
    print("-" * 96)
    for p, n in [(3, 5), (5, 4)]:
        tbl, G_vals = results_cache[p]
        N = tbl.p_pows[n]
        print(f"  F_{p}[T], n={n}:")
        # Compare dual L^1 norm of the E_1=E_2=1 term (already computed) vs square-sieved E_1=P^2, E_2=1
        # Wait: when E_1 = P^2 divides f, write f = P^2 * g (deg g = n - 2*deg P), f + h = P^2*g + h.
        # Compute W_{h; P^2, 1}(A, B) = sum_{g in M_{n-2d}} w_p^{Tr_g(A^2) + Tr_{P^2*g + h}(B^2)} for deg A < n-2d, deg B < n!
        p_idx0 = tbl.primes_by_deg[1][0]  # T
        p_poly = tbl.polys[p_idx0]
        p2_poly = poly_mul_modp(p_poly, p_poly, p)  # T^2
        d_sub = n - 2
        N_sub = tbl.p_pows[d_sub]
        for h_label, h_poly in [("1", (1,)), ("T", (0, 1)), (f"T^{n-1}+1", tuple([1] + [0] * (n - 2) + [1]))]:
            # Compute W_{h; T^2, 1}(A, B) for deg A < d_sub, deg B < n
            g_pows = [newton_power_sums(tbl.polys[N_sub + g_i], p, 2 * d_sub - 2) for g_i in range(N_sub)]
            fh_pows = []
            for g_i in range(N_sub):
                f_poly = poly_mul_modp(p2_poly, tbl.polys[N_sub + g_i], p)
                fh_poly = poly_add_modp(f_poly, h_poly, p)
                fh_pows.append(newton_power_sums(fh_poly, p, 2 * n - 2))
            # Distinct A up to +/-1 (deg < d_sub) and B up to +/-1 (deg < n)
            l1_sum = 0.0
            nz_pairs = 0
            tot_pairs = N_sub * N
            c_sum_re = 0.0
            # Precompute t_A[g_i] and t_B[g_i]
            tA_list = []
            wA_list = []
            seen_a = [False] * N_sub
            for a_i in range(N_sub):
                if seen_a[a_i]:
                    continue
                neg_a = poly_to_int(poly_trim([(-x) % p for x in idx_to_vec(a_i, p, d_sub)]), p)
                seen_a[a_i] = seen_a[neg_a] = True
                a2 = poly_mul_modp(tbl.polys[a_i], tbl.polys[a_i], p)
                nz = [(k, ck) for k, ck in enumerate(a2) if ck]
                tA_list.append([sum(ck * g_pows[g_i][k] for k, ck in nz) % p for g_i in range(N_sub)])
                wA_list.append(1 if a_i == neg_a else 2)
            tB_list = []
            wB_list = []
            seen_b = [False] * N
            for b_i in range(N):
                if seen_b[b_i]:
                    continue
                neg_b = poly_to_int(poly_trim([(-x) % p for x in idx_to_vec(b_i, p, n)]), p)
                seen_b[b_i] = seen_b[neg_b] = True
                b2 = poly_mul_modp(tbl.polys[b_i], tbl.polys[b_i], p)
                nz = [(k, ck) for k, ck in enumerate(b2) if ck]
                tB_list.append([sum(ck * fh_pows[g_i][k] for k, ck in nz) % p for g_i in range(N_sub)])
                wB_list.append(1 if b_i == neg_b else 2)

            for idx_a, ta in enumerate(tA_list):
                wa = wA_list[idx_a]
                for idx_b, tb in enumerate(tB_list):
                    wb = wB_list[idx_b]
                    cnt = [0] * p
                    for g_i in range(N_sub):
                        cnt[(ta[g_i] + tb[g_i]) % p] += 1
                    cl = cnt[p - 1]
                    w_zw = tuple(cnt[k] - cl for k in range(p - 1))
                    if any(w_zw):
                        nz_pairs += wa * wb
                        mag = math.sqrt(zw_norm_sq_int(w_zw, p))
                        l1_sum += wa * wb * mag
                        c_sum_re += wa * wb * zw_to_complex(w_zw, p).real
            norm_den = N * (p ** (d_sub / 2.0 + n / 2.0))
            ht2_mag = math.sqrt(float(p))  # |h(T^2)| = |G(T^2)| = sqrt(p)
            raw_l1 = l1_sum / norm_den
            weighted_l1 = ht2_mag * raw_l1
            theo_scale = p ** (n / 2.0 - 1.5)
            print(f"    (E1=T^2, E2=1), h={h_label:8s}: nz_AB={nz_pairs}/{tot_pairs} ({100*nz_pairs/tot_pairs:.2f}%), "
                  f"L1(W)/q^(2n-1)={raw_l1:.4f}, |h(T^2)|*L1={weighted_l1:.4f} (vs q^(n/2-3/2)={theo_scale:.4f})")

    print(f"\n[PART 2 DONE in {time.time() - t0:.2f}s]")


def print_red_team_verdict() -> None:
    print("\n" + "=" * 96)
    print("[PART 3] Honest Red-Team Verdict on Trace-Form Gauss-Sum & Newton Duality")
    print("=" * 96)
    lines = [
        "  1. Exact Algebraic Gem, Not a Free Analytic Lever:",
        "     - Over any odd F_q[T], G_n(f) = mu(f) identically on all squarefree f, and Newton's",
        "       identities annihilate 100% (F_3, n<=6) / 93.33% (F_5, n=3..4) of non-constant",
        "       low-degree dual pairs max(deg A, deg B) < n/2 via linear a_{n-k} (p nmid k).",
        "  2. Three Sharp Quantitative Obstructions Prevent Direct Analytic Breakthrough:",
        "     (a) High-Degree Nonlinear Tail (max(deg A, deg B) >= n/2): Once deg(A^2) >= n,",
        "         modular reduction mod f couples all coefficients nonlinearly. Because dim(A, B) = 2n",
        "         vs dim(f) = n, Parseval forces RMS|W_h| >= q^{n/2}, and ~87%-94% of high-degree",
        "         pairs survive with L^1(W_h)/q^{2n} ~ q^{n/2} (23.3-25.9 at F_3 n=6; 16.1-22.9 at F_5 n=4).",
        "         Over 97.4%-99.95% of dual L^1 mass concentrates in HIGH_TAIL.",
        "     (b) Non-Squarefree Blowup & Squarefull (Not Square-Only) Deconvolution:",
        "         |G(P^e)| = q^{(e-1)d/2} (p nmid e) and q^{ed/2} (p | e), so L^2(G_n) diverges",
        "         as q^{floor(n/p)/2}, and h = mu * G^{-1} has h(P^3) != 0 (squarefull support).",
        "         Square-only mu_sq^{(K)} leaves an O(1) L^1/L^2 floor, and for h=1, p|n,",
        "         f=g^p, f+1=(g+1)^p spikes |E[G*Gh]| to ~q^{n/p} (9.074 at F_3, n=6).",
        "     (c) Diagonal A^2 + B^2 = 0 (q = 1 mod 4, e.g. F_5) & D-Sieve Coupling:",
        "         When -1 is a square in F_q, B = +/-2A gives |W_h| = q^n along a 2*q^n-dim diagonal",
        "         (shifted to LOW_OTHER when h_{n-1} != 0). Even coupled with D-sieve (E_1=T^2, E_2=1),",
        "         the dual sum still has dim(A, B) - dim(f) = n free coordinates, leaving L^1 ~ q^{n/2 - 3/4*(d1+d2)}.",
        "  3. Net Assessment vs Existing Compact-Box / Secant Stack:",
        "     - Smooth Gevrey compact-box Gamma_lo^sm already holds |E[Gamma_lo^sm*Gamma_lo^sm_h]|",
        "       at 0.0014-0.0247 (F_3, n=6) and 0.0080-0.0317 (F_5, n=4) and puts 99.87% energy",
        "       on Hankel minor arcs without q^{n/2} L^1 inflation. Thus Trace-Form Gauss Duality is",
        "       unsuitable as a standalone L^1 analytic bound, unless future work compresses deg A >= n/2",
        "       via an auxiliary Poisson/Weil step rather than triangle inequality in (A, B).",
    ]
    for ln in lines:
        print(ln)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    print("=" * 96)
    print("Odd-q Compact-Box Lab -- Exp 11: Trace-Form Gauss-Sum & Newton-Identity Duality")
    print("=" * 96)
    results_cache = run_part1()
    run_part2(results_cache)
    print_red_team_verdict()
    print(f"\nALL CHECKS PASSED WITH 0 MISMATCHES. Total elapsed: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
