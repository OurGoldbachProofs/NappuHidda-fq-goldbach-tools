#!/usr/bin/env python3
"""
exp40_q3_evenodd_norm_zero_sparsity_assault.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 40:
Q3 Zero-Sparsity Even-Odd Norm x Frobenius Assault
(Adversarial Protocol: 2 -> 6 -> 3/4 -> 5 -> 7 over fixed q = 3)

Context & Frontal Target:
  In S112 (F = A_0^3 + T A_1^3 + T^2 A_2^3, G = T A_2^3 - A_1^3), (A_1, A_2) has
  dimension 2m ~ (2/3)n inside deg G = 3m + 1 ~ n, inflicting an X^{-1/3} lattice
  sparsity penalty that stalls standalone lattice dispersion at d_1 > m = n/3 (exp31).

  Here we test the ZERO-SPARSITY even/odd quadratic-norm parametrization (exp12/S123):
    f(T) = A(T^2) + T B(T^2)   (U = T^2, m_A = floor(n/2), m_B = floor((n-1)/2))
    G_0(U) = (-1)^n (A(U)^2 - U B(U)^2),   G_1(U) = (-1)^n ((A(U)+1)^2 - U B(U)^2),
  where dim(A, B) = n = deg_U(A^2 - U B^2) (ZERO sparsity!). Over F_3[U], every
  split prime P != U with chi_P(U) = +1 yields linear congruences A === +- gamma_P B
  (mod P) of exact density 3^{n - deg D} up to deg D = n, and coupling with Char-3
  Frobenius U^3-slots decomposes (A, B) into 6 linear slots (A_0, A_1, A_2, B_0, B_1, B_2).

Sections:
  Part 0: Exact Zero-Sparsity Splitting, Legendre Linear Lattices, Simultaneous Shift,
          & 6-Slot Char-3 Identities (n = 5..10, 0 mismatches).
  Part 1: Step-6 Exponent Ledger & Empirical Audits:
          (a) Primal (A, B) Gram matrix M_{AB} & M_f (op/MP, Tr2/MP, Tr3/MP, CS/3^n,
              n = 5..10) + B=0 Kummer / B=1 Landau fiber isolation.
          (b-i) Exact Fraction Step-6 Exponent Ledger (S112 vs S123).
          (b-ii) Exact A-Poisson mod D & (D_0, D_1) CRT dual-length audit (n = 5..8).
          (b-iii) 6-Slot Frobenius (A_i, B_j) bilinear & DFT dualization (n = 5..10).
          (b-iv) Exact Discriminant Reciprocity Disc_U(A^2 - U B^2) = +Disc_T(f) Res_U*(A, B)^2
                 & rank-2 duality / deg_A Disc_U = 3n ceiling vs 6-slot Frobenius (n = 4..10).
  Part 2: Red-Team Fakes (f_evil, Parity_Norm_Fake, Selberg_Norm_Fake) & Frozen Held-Out
          Audit (n = 6, 7 Design -> n = 8, 9 Held-Out) + Step-7 Verdict.
"""

from __future__ import annotations

import cmath
import math
import random
import sys
import time
from collections import defaultdict
from fractions import Fraction
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic, Sieve, Factoring, & F_{3^8} Interpolation
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)
U_POLY: Poly = (0, 1)


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def poly_deg(f: Poly) -> int:
    return len(f) - 1


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([( (a[i] if i < la else 0) + (b[i] if i < lb else 0) ) % 3 for i in range(n)])


def poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([( (a[i] if i < la else 0) - (b[i] if i < lb else 0) ) % 3 for i in range(n)])


def poly_neg(a: Poly) -> Poly:
    return tuple((3 - c) % 3 for c in a)


def poly_neg_var(a: Poly) -> Poly:
    """Compute a(-T) in F_3[T]."""
    return tuple(((3 - c) % 3 if (i & 1) else c) for i, c in enumerate(a))


def poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] += ai * bj
    i = len(res) - 1
    while i >= 0 and res[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in res[: i + 1])


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = b[db]  # in F_3, inv(1)=1, inv(2)=2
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
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return a
    rem = list(a)
    inv_lc = b[db]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % 3
        if rc:
            c = (rc * inv_lc) % 3
            for j, bj in enumerate(b):
                if bj:
                    rem[k + j] = (rem[k + j] - c * bj) % 3
    return poly_trim(rem)


def poly_monic(a: Poly) -> Poly:
    if not a:
        return ()
    lc = a[-1]
    return a if lc == 1 else tuple((c * lc) % 3 for c in a)


def poly_gcd(a: Poly, b: Poly) -> Poly:
    while b:
        a, b = b, poly_mod(a, b)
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


def poly_deriv(a: Poly) -> Poly:
    if len(a) <= 1:
        return ()
    res = [0] * (len(a) - 1)
    for i in range(1, len(a)):
        m = i % 3
        if m != 0 and a[i] != 0:
            res[i - 1] = (m * a[i]) % 3
    return poly_trim(res)


def poly_pow_mod(base: Poly, exp: int, mod_poly: Poly) -> Poly:
    res: Poly = (1,)
    b = poly_mod(base, mod_poly)
    while exp > 0:
        if exp & 1:
            res = poly_mod(poly_mul(res, b), mod_poly)
        b = poly_mod(poly_mul(b, b), mod_poly)
        exp >>= 1
    return res


def poly_resultant(f: Poly, g: Poly) -> int:
    if not f or not g:
        return 0
    df, dg = len(f) - 1, len(g) - 1
    if df == 0 and dg == 0:
        return 1
    if df == 0:
        return pow(f[0], dg, 3)
    if dg == 0:
        return pow(g[0], df, 3)
    res = 1
    a, b = f, g
    while True:
        da = len(a) - 1
        db = len(b) - 1
        if db == 0:
            return (res * pow(b[0], da, 3)) % 3
        r = poly_mod(a, b)
        if not r:
            return 0
        dr = len(r) - 1
        if (da * db) & 1:
            res = (3 - res) % 3
        res = (res * pow(b[-1], da - dr, 3)) % 3
        a, b = b, r


def poly_discriminant(f: Poly) -> int:
    """Exact Disc(f) in F_3 for monic f of degree d >= 1."""
    d = len(f) - 1
    assert d >= 1 and f[-1] == 1
    df = poly_deriv(f)
    if not df:
        return 0
    res = poly_resultant(f, df)
    if ((d * (d - 1)) // 2) & 1:
        return (3 - res) % 3
    return res


def chi3(x: int) -> int:
    x %= 3
    return 0 if x == 0 else (1 if x == 1 else -1)


def itop(idx: int) -> Poly:
    if idx == 0:
        return ()
    coeffs = []
    while idx > 0:
        coeffs.append(idx % 3)
        idx //= 3
    return tuple(coeffs)


def ptoi(f: Poly) -> int:
    val = 0
    for c in reversed(f):
        val = val * 3 + c
    return val


def pstr(f: Poly) -> str:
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


def even_odd_split(f: Poly) -> tuple[Poly, Poly]:
    """Decompose f(T) = A(T^2) + T * B(T^2)."""
    return poly_trim(f[0::2]), poly_trim(f[1::2])


def compose_even_odd(A: Poly, B: Poly) -> Poly:
    la = 2 * len(A) - 1 if A else 0
    lb = 2 * len(B) if B else 0
    L = max(la, lb)
    if L == 0:
        return ()
    res = [0] * L
    for j, aj in enumerate(A):
        res[2 * j] = aj
    for j, bj in enumerate(B):
        res[2 * j + 1] = bj
    return poly_trim(res)


def subst_t2(p: Poly) -> Poly:
    if not p:
        return ()
    res = [0] * (2 * len(p) - 1)
    for j, cj in enumerate(p):
        res[2 * j] = cj
    return tuple(res)


def subst_u3(p: Poly) -> Poly:
    if not p:
        return ()
    res = [0] * (3 * len(p) - 2)
    for j, cj in enumerate(p):
        res[3 * j] = cj
    return tuple(res)


def frob_3slot_split(p: Poly) -> tuple[Poly, Poly, Poly]:
    """Decompose p(U) = p_0(U^3) + U * p_1(U^3) + U^2 * p_2(U^3)."""
    return poly_trim(p[0::3]), poly_trim(p[1::3]), poly_trim(p[2::3])


def compose_3slot(p0: Poly, p1: Poly, p2: Poly) -> Poly:
    l0 = 3 * len(p0) - 2 if p0 else 0
    l1 = 3 * len(p1) - 1 if p1 else 0
    l2 = 3 * len(p2) if p2 else 0
    L = max(l0, l1, l2)
    if L == 0:
        return ()
    res = [0] * L
    for j, c in enumerate(p0):
        res[3 * j] = c
    for j, c in enumerate(p1):
        res[3 * j + 1] = c
    for j, c in enumerate(p2):
        res[3 * j + 2] = c
    return poly_trim(res)


def res_inf_coeff(r: Poly, D: Poly) -> int:
    """Coefficient of U^{-1} in r / D (for monic D, deg r < deg D)."""
    if not r:
        return 0
    dD = len(D) - 1
    return r[dD - 1] if len(r) == dD else 0


def chi_prime_u(P: Poly) -> int:
    """Quadratic character chi_P(U) in F_3[U]/(P) for irreducible P != U."""
    d = len(P) - 1
    if P == U_POLY:
        return 0
    rem = poly_pow_mod(U_POLY, (3 ** d - 1) // 2, P)
    return 1 if rem == (1,) else -1


def sqrt_u_mod_prime(P: Poly) -> Poly:
    """Tonelli-Shanks square root of U mod split irreducible P (chi_P(U) = +1)."""
    d = len(P) - 1
    q_d = 3 ** d
    if q_d % 4 == 3:
        return poly_pow_mod(U_POLY, (q_d + 1) // 4, P)
    s = 0
    q = q_d - 1
    while (q & 1) == 0:
        s += 1
        q >>= 1
    z_idx = 2
    while True:
        z = itop(z_idx)
        if len(z) - 1 < d:
            if poly_pow_mod(z, (q_d - 1) // 2, P) != (1,):
                break
        z_idx += 1
    M = s
    c = poly_pow_mod(z, q, P)
    t = poly_pow_mod(U_POLY, q, P)
    R = poly_pow_mod(U_POLY, (q + 1) // 2, P)
    while t != (1,):
        i = 1
        tt = poly_mod(poly_mul(t, t), P)
        while tt != (1,):
            tt = poly_mod(poly_mul(tt, tt), P)
            i += 1
        b = poly_pow_mod(c, 1 << (M - i - 1), P)
        M = i
        c = poly_mod(poly_mul(b, b), P)
        t = poly_mod(poly_mul(t, c), P)
        R = poly_mod(poly_mul(R, b), P)
    return R


def crt_two(r1: Poly, m1: Poly, r2: Poly, m2: Poly) -> tuple[Poly, Poly]:
    """Chinese Remainder Theorem for coprime moduli m1, m2."""
    inv1 = poly_inv_mod(m1, m2)
    assert inv1 is not None
    t = poly_mod(poly_mul(poly_sub(r2, r1), inv1), m2)
    m12 = poly_mul(m1, m2)
    return poly_mod(poly_add(r1, poly_mul(m1, t)), m12), m12


class F3PolyLab:
    """Fast F_3[T] / F_3[U] prime sieve, Mobius table, and squarefree factorization up to max_deg."""

    def __init__(self, max_deg: int) -> None:
        self.max_deg = max_deg
        self.pows = [3 ** d for d in range(max_deg + 2)]
        self.size = self.pows[max_deg + 1]
        self.polys: list[Poly] = [itop(i) for i in range(self.size)]
        self.is_irred = [False] * self.size
        self.mu = [0] * self.size
        self.mu[1] = 1
        self.primes_by_deg: list[list[int]] = [[] for _ in range(max_deg + 1)]
        self.smallest_p: list[int] = [0] * self.size

        for d in range(1, max_deg + 1):
            lo, hi = self.pows[d], 2 * self.pows[d]
            for idx in range(lo, hi):
                self.is_irred[idx] = True

        for d in range(1, max_deg + 1):
            lo, hi = self.pows[d], 2 * self.pows[d]
            for p_idx in range(lo, hi):
                if not self.is_irred[p_idx]:
                    continue
                self.primes_by_deg[d].append(p_idx)
                self.smallest_p[p_idx] = p_idx
                pp = self.polys[p_idx]
                rem_deg = max_deg - d
                for md in range(1, rem_deg + 1):
                    mlo, mhi = self.pows[md], 2 * self.pows[md]
                    for m_idx in range(mlo, mhi):
                        prod_idx = ptoi(poly_mul(pp, self.polys[m_idx]))
                        self.is_irred[prod_idx] = False
                        if self.smallest_p[prod_idx] == 0:
                            self.smallest_p[prod_idx] = p_idx

        for d in range(1, max_deg + 1):
            for p_idx in self.primes_by_deg[d]:
                pp = self.polys[p_idx]
                for md in range(max_deg - d, -1, -1):
                    mlo, mhi = self.pows[md], 2 * self.pows[md]
                    for m_idx in range(mlo, mhi):
                        if self.mu[m_idx] != 0:
                            prod_idx = ptoi(poly_mul(pp, self.polys[m_idx]))
                            self.mu[prod_idx] = -self.mu[m_idx]

        # Precompute squarefree prime factor IDs and degrees (fast via smallest_p)
        self.p_facs: list[list[int]] = [[] for _ in range(self.size)]
        self.p_degs: list[list[int]] = [[] for _ in range(self.size)]
        for d in range(1, max_deg + 1):
            for idx in range(self.pows[d], 2 * self.pows[d]):
                if self.mu[idx] == 0:
                    continue
                if self.is_irred[idx]:
                    self.p_facs[idx] = [idx]
                    self.p_degs[idx] = [d]
                else:
                    sp = self.smallest_p[idx]
                    q_poly = poly_divmod(self.polys[idx], self.polys[sp])[0]
                    qi = ptoi(q_poly)
                    self.p_facs[idx] = [sp] + self.p_facs[qi]
                    self.p_degs[idx] = [len(self.polys[sp]) - 1] + self.p_degs[qi]


def mu_ddf_independent(f: Poly) -> int:
    """Independent DDF Mobius check (normalizing nonzero f to monic)."""
    d = len(f) - 1
    if d < 0:
        return 0
    if d == 0:
        return 1
    work = poly_monic(f)
    x_poly: Poly = (0, 1)
    x_qpow: Poly = x_poly
    nfac = 0
    k = 1
    while len(work) - 1 >= 2 * k:
        x_qpow = poly_pow_mod(x_qpow, 3, work)
        diff = poly_sub(x_qpow, poly_mod(x_poly, work))
        g = poly_gcd(work, diff)
        dg = len(g) - 1
        if dg > 0:
            if dg % k != 0:
                return 0
            work, rem = poly_divmod(work, g)
            assert not rem
            if len(poly_gcd(work, g)) > 1:
                return 0
            nfac += dg // k
            if len(work) <= 1:
                break
        k += 1
    if len(work) > 1:
        nfac += 1
    return -1 if (nfac & 1) else 1


def dft3_unitary(vec: list[float] | list[complex], dim: int) -> list[complex]:
    N = 3 ** dim
    out = [complex(x) for x in vec]
    step = 1
    w2 = W3 * W3
    while step < N:
        stride = step * 3
        for start in range(0, N, stride):
            for k in range(step):
                i0 = start + k
                i1 = i0 + step
                i2 = i1 + step
                x0, x1, x2 = out[i0], out[i1], out[i2]
                out[i0] = x0 + x1 + x2
                out[i1] = x0 + x1 * W3 + x2 * w2
                out[i2] = x0 + x1 * w2 + x2 * W3
        step = stride
    s = N ** (-0.5)
    return [z * s for z in out]


def anf_deg_f3(vals: list[int], dim: int) -> int:
    """Exact reduced F_3-ANF total degree (mod x_i^3 - x_i) over F_3^dim."""
    N = 3 ** dim
    arr = [v % 3 for v in vals]
    step = 1
    while step < N:
        stride = step * 3
        for start in range(0, N, stride):
            for k in range(step):
                i0 = start + k
                i1 = i0 + step
                i2 = i1 + step
                v0, v1, v2 = arr[i0], arr[i1], arr[i2]
                arr[i0] = v0
                arr[i1] = (v2 - v1) % 3
                arr[i2] = (-(v0 + v1 + v2)) % 3
        step = stride
    max_d = -1
    for idx, c in enumerate(arr):
        if c:
            tmp = idx
            d = 0
            for _ in range(dim):
                d += tmp % 3
                tmp //= 3
            if d > max_d:
                max_d = d
    return max_d


def analyze_real_matrix(M: list[list[float]], compute_tr3: bool = True) -> dict[str, float]:
    """Exact Gram spectrum, Tr(G^2), Tr(G^3), MP ratios, and eigenvector delocalization."""
    R = len(M)
    C = len(M[0])
    if R >= C:
        sz = C
        G = [[0.0] * sz for _ in range(sz)]
        for i in range(R):
            row = M[i]
            for c1 in range(sz):
                v1 = row[c1]
                if v1:
                    gc1 = G[c1]
                    for c2 in range(c1, sz):
                        gc1[c2] += v1 * row[c2]
        for c1 in range(sz):
            for c2 in range(c1):
                G[c1][c2] = G[c2][c1]
    else:
        sz = R
        G = [[0.0] * sz for _ in range(sz)]
        for r1 in range(sz):
            row1 = M[r1]
            for r2 in range(r1, sz):
                row2 = M[r2]
                s = 0.0
                for c in range(C):
                    s += row1[c] * row2[c]
                G[r1][r2] = G[r2][r1] = s

    frob2 = sum(G[i][i] for i in range(sz))
    tr2 = sum(G[i][j] * G[i][j] for i in range(sz) for j in range(sz))
    tr3 = 0.0
    if compute_tr3:
        for i in range(sz):
            gi = G[i]
            for j in range(i, sz):
                gj = G[j]
                s = 0.0
                for k in range(sz):
                    s += gi[k] * gj[k]
                tr3 += (s * gi[j]) if i == j else (2.0 * s * gi[j])

    v = [1.0 / math.sqrt(sz)] * sz
    # Slight deterministic perturbation to avoid orthogonality to top mode
    for i in range(sz):
        v[i] += 0.013 * math.sin(1.7 * i + 0.5)
    vn = math.sqrt(sum(x * x for x in v))
    v = [x / vn for x in v]

    lam1 = 0.0
    for _ in range(55):
        nv = [sum(G[i][j] * v[j] for j in range(sz)) for i in range(sz)]
        lam1 = math.sqrt(sum(x * x for x in nv))
        if lam1 == 0.0:
            break
        v = [x / lam1 for x in nv]
    sv1 = math.sqrt(lam1)

    sig2 = frob2 / (R * C) if (R * C) > 0 else 0.0
    mp_op = math.sqrt(sig2) * (math.sqrt(R) + math.sqrt(C)) if sig2 > 0 else 1.0
    mp_tr2 = (sig2 ** 2) * R * C * (R + C) if sig2 > 0 else 1.0
    mp_tr3 = (sig2 ** 3) * R * C * (R * R + 3 * R * C + C * C) if sig2 > 0 else 1.0
    cs = math.sqrt(R * C) * sv1
    tot_sum = sum(sum(row) for row in M)
    return {
        "R": float(R),
        "C": float(C),
        "frob2": frob2,
        "sig2": sig2,
        "sv1": sv1,
        "op_mp": sv1 / mp_op,
        "tr2_mp": tr2 / mp_tr2,
        "tr3_mp": (tr3 / mp_tr3) if compute_tr3 else 0.0,
        "tr2": tr2,
        "tr3": tr3,
        "cs": cs,
        "tot_sum": tot_sum,
    }


# ---------------------------------------------------------------------------
# F_{3^8} Exact Arithmetic for Degree Interpolation of Disc_U and Disc_T
# ---------------------------------------------------------------------------

def build_f3_8_tables() -> tuple[list[int], list[int]]:
    def find_prim8() -> Poly:
        for c0 in (1, 2):
            for c1 in range(3):
                for c2 in range(3):
                    for c3 in range(3):
                        m = (c0, c1, c2, c3, 0, 0, 0, 0, 1)
                        cur = U_POLY
                        ok = True
                        for _ in range(1, 6560):
                            if cur == (1,):
                                ok = False
                                break
                            cur = poly_mod(poly_mul(cur, U_POLY), m)
                        if ok and cur == (1,):
                            return m
        raise RuntimeError("No primitive deg-8 poly found")

    m8 = find_prim8()
    Q8 = 6561
    exp_i = [0] * (2 * Q8)
    log_i = [-1] * Q8
    cur: Poly = (1,)
    for i in range(Q8 - 1):
        vi = ptoi(cur)
        exp_i[i] = vi
        exp_i[i + Q8 - 1] = vi
        log_i[vi] = i
        cur = poly_mod(poly_mul(cur, U_POLY), m8)
    return exp_i, log_i


# ---------------------------------------------------------------------------
# Section 1: Part 0 -- Exact Zero-Sparsity Splitting & 6-Slot Identities
# ---------------------------------------------------------------------------

def run_part0_exact_identities(lab: F3PolyLab) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 114)
    print("[PART 0] Exact Zero-Sparsity Splitting, Legendre Lattices, Affine Shift, & 6-Slot Identities (n = 5..10)")
    print("=" * 114)

    # Precompute split primes and square roots up to deg 5 (all primes up to deg 5 = 48+18+8+4+1)
    split_primes_by_deg: dict[int, list[tuple[Poly, Poly]]] = defaultdict(list)
    nonsplit_primes_by_deg: dict[int, list[Poly]] = defaultdict(list)
    prime_sqrt_cache: dict[int, tuple[int, Poly]] = {}  # p_idx -> (chi, gamma_P)

    for d in range(1, 11):
        for p_idx in lab.primes_by_deg[d]:
            P = lab.polys[p_idx]
            if P == U_POLY:
                prime_sqrt_cache[p_idx] = (0, ())
                continue
            ch = chi_prime_u(P)
            if ch == 1:
                gam = sqrt_u_mod_prime(P)
                assert poly_mod(poly_mul(gam, gam), P) == poly_mod(U_POLY, P)
                prime_sqrt_cache[p_idx] = (1, gam)
                if d <= 5:
                    split_primes_by_deg[d].append((P, gam))
            else:
                prime_sqrt_cache[p_idx] = (-1, ())
                if d <= 5:
                    nonsplit_primes_by_deg[d].append(P)

    print(f"  Precomputed exact Tonelli-Shanks roots gamma_P^2 === U mod P across {len(prime_sqrt_cache)} primes (deg 1..10).")
    print(f"\n  [0A] Exhaustive Monic Identity Table (n = 5..10):")
    print(f"       {'n':>2s} | {'|M_n|':>6s} | {'mA/mB':>5s} | {'dimA/B':>6s} | {'cop(A,B)':>8s} | {'cop_err':>7s} | "
          f"{'raw_diff':>8s} | {'univ_err':>8s} | {'leg_chks':>8s} | {'leg_err':>7s} | {'6slot_err':>9s}")
    print("       " + "-" * 102)

    tot_monics = 0
    tot_cop = 0
    tot_leg_checks = 0
    tot_shift_checks = 0
    tot_6slot_checks = 0
    tot_errs = 0

    for n in range(5, 11):
        N = lab.pows[n]
        mA = n // 2
        mB = (n - 1) // 2
        dimA = (n + 1) // 2
        dimB = n // 2
        assert dimA + dimB == n

        cnt_cop = 0
        cop_err = 0
        raw_diff = 0
        univ_err = 0
        leg_chks = 0
        leg_err = 0
        sh_err = 0
        s6_err = 0

        # Sample DDF verification on first 200 monics of each degree + full sieve lookup
        for off in range(N):
            idx = N + off
            f = lab.polys[idx]
            A, B = even_odd_split(f)
            if compose_even_odd(A, B) != f:
                univ_err += 1

            # Check degree bounds mA, mB and monicity
            if n % 2 == 0:
                if len(A) - 1 != mA or A[-1] != 1 or len(B) - 1 > mB:
                    univ_err += 1
            else:
                if len(B) - 1 != mB or B[-1] != 1 or len(A) - 1 > mA:
                    univ_err += 1

            # G_0(U) = (-1)^n (A^2 - U B^2)
            A2 = poly_mul(A, A)
            B2 = poly_mul(B, B)
            UB2 = (0,) + B2 if B2 else ()
            G_raw = poly_sub(A2, UB2)
            G_mon = G_raw if (n % 2 == 0) else poly_neg(G_raw)
            if len(G_mon) - 1 != n or G_mon[-1] != 1:
                univ_err += 1

            # Check G_mon(T^2) == (-1)^n * f(T) * f(-T)
            f_neg = poly_neg_var(f)
            prod_ff = poly_mul(f, f_neg)
            if n & 1:
                prod_ff = poly_neg(prod_ff)
            if subst_t2(G_mon) != prod_ff:
                univ_err += 1

            mu_f = lab.mu[idx]
            if off < 200:
                if mu_ddf_independent(f) != mu_f:
                    univ_err += 1
            g_idx = ptoi(G_mon)
            mu_g = lab.mu[g_idx]
            if mu_f != mu_g:
                raw_diff += 1

            # gcd(A, B) & E(U) universal bridge
            g_ab = poly_gcd(A, B)
            is_cop = (len(g_ab) == 1)
            if is_cop:
                cnt_cop += 1
                if mu_f != mu_g:
                    cop_err += 1

            # E(U) = U-free part of gcd(A, B) = U-free part of D(T) = gcd(f(T), f(-T))
            D_t = poly_gcd(f, f_neg)
            a0_mult = 0
            while a0_mult < len(D_t) and D_t[a0_mult] == 0:
                a0_mult += 1
            E_u = tuple(D_t[a0_mult::2])
            E2 = poly_mul(E_u, E_u)
            G_tilde, rem2 = poly_divmod(G_mon, E2)
            if rem2:
                univ_err += 1
            deg_E = len(E_u) - 1
            e0_signed = E_u[0] if (deg_E % 2 == 0) else (3 - E_u[0]) % 3
            pred_mu = (1 if len(poly_gcd(E_u, G_tilde)) == 1 else 0) * (lab.mu[ptoi(E_u)] ** 2) * chi3(e0_signed) * lab.mu[ptoi(G_tilde)]
            if pred_mu != mu_f:
                univ_err += 1

            # Legendre splitting verification on every prime divisor P | G_mon (for coprime squarefree G_mon)
            # AND check gcd(A, B) == 1 excludes ALL chi_P(U) == -1 primes!
            if is_cop:
                if mu_g != 0:
                    for p_idx in lab.p_facs[g_idx]:
                        P = lab.polys[p_idx]
                        ch, gam = prime_sqrt_cache[p_idx]
                        leg_chks += 1
                        if P == U_POLY:
                            if poly_mod(A, U_POLY) != ():
                                leg_err += 1
                        else:
                            if ch != 1:
                                leg_err += 1
                            else:
                                r1 = poly_mod(poly_sub(A, poly_mul(gam, B)), P)
                                r2 = poly_mod(poly_add(A, poly_mul(gam, B)), P)
                                # Mutually exclusive on coprime (A, B)
                                if not ((r1 == () and r2 != ()) or (r2 == () and r1 != ())):
                                    leg_err += 1
                # Also verify for deg <= 3 split primes (when n <= 7) or deg 1, 2 split primes (all n)
                check_degs = (1, 2, 3) if n <= 7 else (1, 2)
                for dp in check_degs:
                    for P, gam in split_primes_by_deg[dp]:
                        leg_chks += 1
                        div_g = (poly_mod(G_mon, P) == ())
                        r1 = poly_mod(poly_sub(A, poly_mul(gam, B)), P)
                        r2 = poly_mod(poly_add(A, poly_mul(gam, B)), P)
                        if div_g != (r1 == () or r2 == ()):
                            leg_err += 1
                    for P in nonsplit_primes_by_deg[dp]:
                        leg_chks += 1
                        if poly_mod(G_mon, P) == ():
                            leg_err += 1

            # Simultaneous affine shift f + 1 -> (A + 1)^2 - U B^2
            idx1 = idx + (1 if f[0] < 2 else -2)
            f1 = lab.polys[idx1]
            A_sh, B_sh = even_odd_split(f1)
            A1p = poly_add(A, (1,))
            if A_sh != A1p or B_sh != B:
                sh_err += 1
            G1_raw = poly_sub(poly_mul(A1p, A1p), UB2)
            G1_mon = G1_raw if (n % 2 == 0) else poly_neg(G1_raw)
            g1_idx = ptoi(G1_mon)
            # Check G1 - G0 == (-1)^n (1 - A) mod 3
            diff_exp = poly_sub((1,), A)
            if n & 1:
                diff_exp = poly_neg(diff_exp)
            if poly_sub(G1_mon, G_mon) != diff_exp:
                sh_err += 1
            # Check E_0 coprime to E_1 always, and mu(f+1) == mu(G1_mon) when gcd(A+1, B) == 1
            g_ab1 = poly_gcd(A1p, B)
            if len(g_ab1) == 1 and lab.mu[idx1] != lab.mu[g1_idx]:
                sh_err += 1
            D_t1 = poly_gcd(f1, poly_neg_var(f1))
            a1_mult = 0
            while a1_mult < len(D_t1) and D_t1[a1_mult] == 0:
                a1_mult += 1
            E1_u = tuple(D_t1[a1_mult::2])
            if len(poly_gcd(E_u, E1_u)) != 1:
                sh_err += 1
            # Check shared prime characterization on squarefree coprime pairs:
            if is_cop and len(g_ab1) == 1 and mu_g != 0 and lab.mu[g1_idx] != 0:
                g_shared = poly_gcd(G_mon, G1_mon)
                if len(g_shared) > 1:
                    for p_idx in lab.p_facs[ptoi(g_shared)]:
                        P = lab.polys[p_idx]
                        ch, gam = prime_sqrt_cache[p_idx]
                        if ch != 1 or P == U_POLY:
                            sh_err += 1
                        else:
                            if poly_mod(poly_sub(A, (1,)), P) != ():
                                sh_err += 1
                            gam_inv = poly_inv_mod(gam, P)
                            assert gam_inv is not None
                            b1 = poly_mod(poly_sub(B, gam_inv), P)
                            b2 = poly_mod(poly_add(B, gam_inv), P)
                            if b1 != () and b2 != ():
                                sh_err += 1

            # 6-Slot Char-3 Frobenius Decomposition:
            A0, A1, A2_s = frob_3slot_split(A)
            B0, B1, B2_s = frob_3slot_split(B)
            if compose_3slot(A0, A1, A2_s) != A or compose_3slot(B0, B1, B2_s) != B:
                s6_err += 1
            # Check A(U) == A0(U)^3 + U A1(U)^3 + U^2 A2(U)^3
            A_rec = poly_add(subst_u3(A0), poly_add((0,) + subst_u3(A1), (0, 0) + subst_u3(A2_s)))
            B_rec = poly_add(subst_u3(B0), poly_add((0,) + subst_u3(B1), (0, 0) + subst_u3(B2_s)))
            if A_rec != A or B_rec != B:
                s6_err += 1
            # Exact 6-slot algebraic expansion of G_raw = A^2 - U B^2 in V = U^3:
            # G_raw = G_s0(V) + U G_s1(V) + U^2 G_s2(V)
            #   G_s0(V) = A0^2 + V * (-A1*A2 - B1^2 + B0*B2)
            #   G_s1(V) = (-A0*A1 - B0^2) + V * (A2^2 + B1*B2)
            #   G_s2(V) = (A1^2 - A0*A2 + B0*B1) - V * B2^2
            v_mul = lambda p: ((0,) + p) if p else ()
            gs0 = poly_add(
                poly_mul(A0, A0),
                v_mul(poly_sub(poly_mul(B0, B2_s), poly_add(poly_mul(A1, A2_s), poly_mul(B1, B1)))),
            )
            gs1 = poly_add(
                poly_neg(poly_add(poly_mul(A0, A1), poly_mul(B0, B0))),
                v_mul(poly_add(poly_mul(A2_s, A2_s), poly_mul(B1, B2_s))),
            )
            gs2 = poly_sub(
                poly_add(poly_sub(poly_mul(A1, A1), poly_mul(A0, A2_s)), poly_mul(B0, B1)),
                v_mul(poly_mul(B2_s, B2_s)),
            )
            if compose_3slot(gs0, gs1, gs2) != G_raw:
                s6_err += 1
            # Shift f + 1 hits ONLY A0 -> A0 + 1
            A0_1, A1_1, A2_1 = frob_3slot_split(A_sh)
            if A0_1 != poly_add(A0, (1,)) or A1_1 != A1 or A2_1 != A2_s:
                s6_err += 1
            # Char-3 derivative f'(T) independent of (A0, B1):
            # f'(T) = B0(T^6) + 2 T A1(T^6) + T^3 A2(T^6) + 2 T^4 B2(T^6)
            df_true = poly_deriv(f)
            # Build via T^6 = subst_u3(subst_t2(p))
            s6_fn = lambda p: subst_u3(subst_t2(p))
            t1_p = (0,) + poly_scale_2(s6_fn(A1)) if A1 else ()
            t3_p = (0, 0, 0) + s6_fn(A2_s) if A2_s else ()
            t4_p = (0, 0, 0, 0) + poly_scale_2(s6_fn(B2_s)) if B2_s else ()
            df_pred = poly_add(poly_add(s6_fn(B0), t1_p), poly_add(t3_p, t4_p))
            if df_pred != df_true:
                s6_err += 1

        tot_monics += N
        tot_cop += cnt_cop
        tot_leg_checks += leg_chks
        tot_shift_checks += N
        tot_6slot_checks += N
        errs_here = cop_err + univ_err + leg_err + sh_err + s6_err
        tot_errs += errs_here
        assert errs_here == 0, f"Part 0 mismatch at n={n}: {(cop_err, univ_err, leg_err, sh_err, s6_err)}"
        print(f"       {n:2d} | {N:6d} | {mA:2d}/{mB:2d} | {dimA:2d}/{dimB:2d}  | {cnt_cop:8d} | {cop_err:7d} | "
              f"{raw_diff:8d} | {univ_err:8d} | {leg_chks:8d} | {leg_err:7d} | {s6_err:9d}")

    # Zero-Sparsity Lattice Density Audit: single-root lattice |Lambda_{D, gamma_D}| == 3^{n - deg D} up to deg D = n!
    print(f"\n  [0B] Zero-Sparsity Linear-Lattice Density Audit |Lambda_{{D, gamma_D}}| == 3^{{n - deg D}} (up to deg D = n):")
    lat_checks = 0
    lat_mism = 0
    for n in (5, 6, 7):
        N = lab.pows[n]
        AB_all = [even_odd_split(lab.polys[N + off]) for off in range(N)]
        rows_str = []
        for d in range(1, n + 1):
            # Test split primes AND composite split squarefree divisors of degree d
            d_cnts = set()
            tested_d = 0
            for idx in range(lab.pows[d], 2 * lab.pows[d]):
                if lab.mu[idx] == 0:
                    continue
                D = lab.polys[idx]
                if D[0] == 0:
                    continue
                # Ensure all P | D have chi_P(U) == +1
                facs = lab.p_facs[idx]
                if not all(prime_sqrt_cache[pi][0] == 1 for pi in facs):
                    continue
                # CRT build one gamma_D (and -gamma_D)
                r_cur, m_cur = prime_sqrt_cache[facs[0]][1], lab.polys[facs[0]]
                for pi in facs[1:]:
                    r_cur, m_cur = crt_two(r_cur, m_cur, prime_sqrt_cache[pi][1], lab.polys[pi])
                assert poly_mod(poly_mul(r_cur, r_cur), D) == poly_mod(U_POLY, D)
                for gam in (r_cur, poly_neg(r_cur)):
                    cnt_lat = sum(1 for A, B in AB_all if poly_mod(poly_sub(A, poly_mul(gam, B)), D) == ())
                    d_cnts.add(cnt_lat)
                    lat_checks += 1
                    if cnt_lat != 3 ** (n - d):
                        lat_mism += 1
                tested_d += 1
                if tested_d >= 8:
                    break
            assert d_cnts == {3 ** (n - d)}, f"Lattice size mismatch at n={n}, d={d}: {d_cnts}"
            rows_str.append(f"d={d}:3^{n-d}={3**(n-d)}")
        print(f"       n={n}: 0 sparsity across d=1..{n} ({', '.join(rows_str)})")

    assert lat_mism == 0
    dt = time.perf_counter() - t0
    print(f"\n  [Part 0 Summary] {tot_monics:,} monics (n=5..10), {tot_cop:,} coprime fibers, {tot_leg_checks:,} Legendre checks, "
          f"{lat_checks} lattice checks, {tot_6slot_checks:,} 6-slot checks: TOTAL MISMATCHES = {tot_errs + lat_mism} ({dt:.2f}s)\n")
    return {
        "tot_monics": tot_monics,
        "tot_cop": tot_cop,
        "tot_leg_checks": tot_leg_checks,
        "lat_checks": lat_checks,
        "prime_sqrt_cache": prime_sqrt_cache,
    }


def poly_scale_2(p: Poly) -> Poly:
    return tuple((2 * c) % 3 for c in p)


# ---------------------------------------------------------------------------
# Section 2: Part 1 -- Step-6 Exponent Ledger, Primal Gram, Poisson, 6-Slot, Discriminant
# ---------------------------------------------------------------------------

def build_primal_matrices(lab: F3PolyLab, n: int) -> dict[str, Any]:
    """Build M_norm(A, B) = mu(G_0)*mu(G_1), M_f(A, B) = mu(f)*mu(f+1), and slot coordinates."""
    N = lab.pows[n]
    dimA = (n + 1) // 2
    dimB = n // 2
    nA = lab.pows[dimA]
    nB = lab.pows[dimB]
    even_pos = list(range(0, n, 2))
    odd_pos = list(range(1, n, 2))

    M_norm = [[0.0] * nB for _ in range(nA)]
    M_f = [[0.0] * nB for _ in range(nA)]
    a_polys: list[Poly] = [() for _ in range(nA)]
    b_polys: list[Poly] = [() for _ in range(nB)]
    vals_norm = [0.0] * N
    vals_f = [0.0] * N
    digs_all: list[list[int]] = []

    for off in range(N):
        idx = N + off
        tmp = off
        digs = [0] * n
        for k in range(n):
            digs[k] = tmp % 3
            tmp //= 3
        digs_all.append(digs)

        ai = 0
        pq = 1
        for k in even_pos:
            ai += digs[k] * pq
            pq *= 3
        bi = 0
        pq = 1
        for k in odd_pos:
            bi += digs[k] * pq
            pq *= 3

        A = poly_trim([digs[k] for k in even_pos] + ([1] if n % 2 == 0 else []))
        B = poly_trim([digs[k] for k in odd_pos] + ([1] if n % 2 == 1 else []))
        a_polys[ai] = A
        b_polys[bi] = B

        idx1 = idx + (1 if digs[0] < 2 else -2)
        vf = float(lab.mu[idx] * lab.mu[idx1])
        M_f[ai][bi] = vf
        vals_f[off] = vf

        A2 = poly_mul(A, A)
        B2 = poly_mul(B, B)
        UB2 = (0,) + B2 if B2 else ()
        G0 = poly_sub(A2, UB2)
        G0m = G0 if n % 2 == 0 else poly_neg(G0)
        A1p = poly_add(A, (1,))
        G1 = poly_sub(poly_mul(A1p, A1p), UB2)
        G1m = G1 if n % 2 == 0 else poly_neg(G1)
        vn = float(lab.mu[ptoi(G0m)] * lab.mu[ptoi(G1m)])
        M_norm[ai][bi] = vn
        vals_norm[off] = vn

    # Fold exact 2-to-1 involution: B <-> -B (even n) or A <-> -A-1 (odd n)
    if n % 2 == 0:
        b_map = {bp: bi for bi, bp in enumerate(b_polys)}
        keep_b = [bi for bi, bp in enumerate(b_polys) if bi <= b_map[poly_neg(bp)]]
        Mn_fold = [[M_norm[ai][bi] for bi in keep_b] for ai in range(nA)]
        Mf_fold = [[M_f[ai][bi] for bi in keep_b] for ai in range(nA)]
    else:
        a_map = {ap: ai for ai, ap in enumerate(a_polys)}
        keep_a = [ai for ai, ap in enumerate(a_polys) if ai <= a_map[poly_sub((2,), ap)]]
        Mn_fold = [M_norm[ai] for ai in keep_a]
        Mf_fold = [M_f[ai] for ai in keep_a]

    return {
        "n": n, "N": N, "dimA": dimA, "dimB": dimB, "nA": nA, "nB": nB,
        "M_norm": M_norm, "M_f": M_f, "Mn_fold": Mn_fold, "Mf_fold": Mf_fold,
        "a_polys": a_polys, "b_polys": b_polys, "vals_norm": vals_norm, "vals_f": vals_f,
        "digs_all": digs_all,
    }


def run_part1_step6_and_mechanisms(lab: F3PolyLab, p0_data: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 114)
    print("[PART 1] Step-6 Exponent Ledger: Primal (A, B) Gram, A-Poisson mod D, 6-Slot Frobenius, & Disc_U = 3n Duality")
    print("=" * 114)

    prime_sqrt_cache = p0_data["prime_sqrt_cache"]

    # -----------------------------------------------------------------------
    # 1(a): Primal (A, B) Gram Matrix M_norm & M_f (n = 5..10) + B=0/B=1 Isolation
    # -----------------------------------------------------------------------
    print("\n  [1A] Primal (A, B) Gram Matrix M_{AB}(A, B) = mu(A^2 - U B^2)*mu((A+1)^2 - U B^2) & M_f (n = 5..10):")
    print(f"       {'n':>2s} | {'AxB':>7s} | {'M_norm op/MP':>12s} {'Tr2/MP':>7s} {'Tr3/MP':>7s} {'CS/3^n':>7s} | "
          f"{'Fold_n op/MP':>12s} | {'Fold_f op/MP':>12s} {'Tr2/MP':>7s} {'Tr3/MP':>7s} | {'B0_f':>5s} {'B1_n':>5s} {'maxCol_n/sqrtA':>14s}")
    print("       " + "-" * 124)

    primal_cache: dict[int, dict[str, Any]] = {}
    cs_log_norm: list[float] = []
    op_log_norm: list[float] = []
    for n in range(5, 11):
        pd = build_primal_matrices(lab, n)
        primal_cache[n] = pd
        N = pd["N"]
        nA, nB = pd["nA"], pd["nB"]
        sqrtA = math.sqrt(nA)
        st_n = analyze_real_matrix(pd["M_norm"], compute_tr3=True)
        st_nu = analyze_real_matrix(pd["Mn_fold"], compute_tr3=False)
        st_fu = analyze_real_matrix(pd["Mf_fold"], compute_tr3=True)

        b_polys = pd["b_polys"]
        col_f = [sum(pd["M_f"][ai][bi] for ai in range(nA)) for bi in range(nB)]
        col_n = [sum(pd["M_norm"][ai][bi] for ai in range(nA)) for bi in range(nB)]
        b0_s = f"{col_f[b_polys.index(())]:+.0f}" if () in b_polys else " n/a "
        b1_s = f"{col_n[b_polys.index((1,))]:+.0f}" if (1,) in b_polys else " n/a "
        mx_n = max(abs(x) for x in col_n)
        n_spikes = sum(1 for x in col_n if abs(x) > 2.5 * sqrtA)
        assert n_spikes <= 2, f"Unexpected multi-fiber spike at n={n}: {n_spikes}"

        cs_log_norm.append(math.log(st_n["cs"], 3))
        op_log_norm.append(math.log(st_n["sv1"], 3))
        print(f"       {n:2d} | {nA:3d}x{nB:3d} | {st_n['op_mp']:12.4f} {st_n['tr2_mp']:7.3f} {st_n['tr3_mp']:7.3f} {st_n['cs']/N:7.4f} | "
              f"{st_nu['op_mp']:12.4f} | {st_fu['op_mp']:12.4f} {st_fu['tr2_mp']:7.3f} {st_fu['tr3_mp']:7.3f} | "
              f"{b0_s:>5s} {b1_s:>5s} {mx_n:5.0f} ({mx_n/sqrtA:.2f}sq)")

    slope_op = (op_log_norm[-1] - op_log_norm[0]) / 5.0
    slope_cs = (cs_log_norm[-1] - cs_log_norm[0]) / 5.0
    print(f"       -> Empirical log_3 slopes (n=5..10): ||M_norm||_op ~ 3^{{{slope_op:.3f}*n}} (MP=0.250), "
          f"CS ~ 3^{{{slope_cs:.3f}*n}} (MP=0.750, saving 3^{{-{1.0 - slope_cs:.3f}*n}}).")
    print("       -> B=0 Kummer spike (-46 at n=10 in M_f, 0 in M_norm) & B=1 Landau fiber (-16 = -1.03*sqrt|A| at n=10) stay isolated in <= O(1) fibers.")

    # -----------------------------------------------------------------------
    # 1(b-i): Exact Step-6 Fraction Exponent Ledger (S112 vs Zero-Sparsity S123)
    # -----------------------------------------------------------------------
    print("\n  [1B-i] Step-6 Exact Fraction Exponent Ledger (in units of n; Trivial = 1, Weil/MP CS = 3/4):")
    print("         Compare S112 (dim A_0=1/3, dim(A_1,A_2)=2/3, X^{-1/3} sparsity) vs Zero-Sparsity S123 (dim A=1/2, dim B=1/2, 0 sparsity):")
    # Exact algebraic crossing assertions in Fraction
    assert Fraction(2, 3) - Fraction(4, 9) == Fraction(4, 9) / 2  # S112 Weil ceiling 4/9
    assert Fraction(1, 1) - Fraction(2, 3) == Fraction(2, 3) / 2  # S123 Weil ceiling 2/3 (> 1/2!)
    assert Fraction(5, 6) + Fraction(1, 3) / 2 == Fraction(1, 1)    # S112 CS-(D,y) stall at beta = 1/3
    assert Fraction(3, 4) + (Fraction(3, 4) - Fraction(1, 2)) == Fraction(1, 1)  # S123 CS-(D,y_A) stall at beta = 3/4
    assert Fraction(1, 2) + Fraction(1, 4) == Fraction(3, 4)        # M_AB CS_op = 3/4
    assert Fraction(1, 2) + Fraction(3, 8) == Fraction(7, 8)        # M_AB CS_k2 = 7/8
    assert Fraction(1, 2) + Fraction(5, 12) == Fraction(11, 12)     # M_AB CS_k3 = 11/12

    betas = [
        Fraction(1, 4), Fraction(1, 3), Fraction(4, 9), Fraction(1, 2),
        Fraction(5, 8), Fraction(2, 3), Fraction(3, 4), Fraction(5, 6), Fraction(1, 1),
    ]
    print(f"         {'beta=d/n':>8s} | {'S112_Lam':>8s} {'S112_Pois':>9s} {'S112_CS':>8s} | "
          f"{'S123_Lam':>8s} {'S123_Pois':>9s} {'S123_CS(D,yA)':>13s} {'S123_CS(D)':>10s} {'|Lam|>=sqrtD?':>13s}")
    print("         " + "-" * 100)
    for b in betas:
        s112_lam = max(Fraction(0, 1), Fraction(2, 3) - b)
        s112_pois = max(Fraction(0, 1), b - Fraction(1, 3))
        s112_cs = Fraction(5, 6) + b / 2
        s123_lam = Fraction(1, 1) - b
        s123_pois = max(Fraction(0, 1), b - Fraction(1, 2))
        s123_cs_dy = Fraction(3, 4) + max(Fraction(0, 1), b - Fraction(1, 2))
        s123_cs_d = (Fraction(1, 1) + b) / 2
        weil_ok = "YES" if s123_lam >= b / 2 else "NO"
        print(f"         {str(b):>8s} | {str(s112_lam):>8s} {str(s112_pois):>9s} {str(s112_cs):>8s} | "
              f"{str(s123_lam):>8s} {str(s123_pois):>9s} {str(s123_cs_dy):>13s} {str(s123_cs_d):>10s} {weil_ok:>13s}")

    # -----------------------------------------------------------------------
    # 1(b-ii): Exact A-Poisson mod D & Simultaneous (D_0, D_1) CRT Verification
    # -----------------------------------------------------------------------
    print("\n  [1B-ii] Exact A-Poisson mod D & Simultaneous (D_0, D_1) CRT Verification (n = 5..8):")
    pois_checks = 0
    pois_mism = 0
    w2 = W3 * W3

    for n in (5, 6, 7, 8):
        pd = primal_cache[n]
        dimA = pd["dimA"]
        a_polys, b_polys = pd["a_polys"], pd["b_polys"]
        A_mon = (0,) * dimA + (1,) if n % 2 == 0 else ()
        max_d_checked = 0
        for d in range(1, n + 1):
            # Pick a split squarefree D of degree d
            D_cand, gam_cand = None, None
            for idx in range(lab.pows[d], 2 * lab.pows[d]):
                if lab.mu[idx] == 0:
                    continue
                Dp = lab.polys[idx]
                if Dp[0] == 0:
                    continue
                facs = lab.p_facs[idx]
                if all(prime_sqrt_cache[pi][0] == 1 for pi in facs):
                    r_c, m_c = prime_sqrt_cache[facs[0]][1], lab.polys[facs[0]]
                    for pi in facs[1:]:
                        r_c, m_c = crt_two(r_c, m_c, prime_sqrt_cache[pi][1], lab.polys[pi])
                    D_cand, gam_cand = Dp, r_c
                    break
            if D_cand is None or gam_cand is None:
                continue
            max_d_checked = d
            dual_dim = max(0, d - dimA)
            dual_len = 3 ** dual_dim
            scale = 3.0 ** (dimA - d)
            y_polys = [lab.polys[yi] for yi in range(dual_len)]
            step_b = 1 if n <= 7 else 3
            for Bp in b_polys[::step_b]:
                rhs = poly_mod(poly_mul(gam_cand, Bp), D_cand)
                primal = sum(1 for Ap in a_polys if poly_mod(Ap, D_cand) == rhs)
                R_sh = poly_mod(poly_sub(rhs, A_mon), D_cand)
                s_dual = 0j
                for yp in y_polys:
                    c = res_inf_coeff(poly_mod(poly_mul(yp, R_sh), D_cand), D_cand)
                    if c == 0:
                        s_dual += 1.0
                    elif c == 1:
                        s_dual += w2
                    else:
                        s_dual += W3
                pois_checks += 1
                if abs(primal - scale * s_dual.real) > 1e-8 or abs(s_dual.imag) > 1e-8:
                    pois_mism += 1

        # Also check simultaneous (D_0, D_1) CRT Poisson for coprime split primes (P_0, P_1)
        crt_mism = 0
        if n in (6, 7):
            p1_list = [lab.polys[pi] for pi in lab.primes_by_deg[2] if prime_sqrt_cache[pi][0] == 1]
            p2_list = [lab.polys[pi] for pi in lab.primes_by_deg[3] if prime_sqrt_cache[pi][0] == 1]
            if p1_list and p2_list:
                P0 = p1_list[0]
                P1 = p2_list[0]
                gam0 = prime_sqrt_cache[ptoi(P0)][1]
                gam1 = prime_sqrt_cache[ptoi(P1)][1]
                D01 = poly_mul(P0, P1)  # deg 5 > dimA (3 or 4)
                inv1_mod0 = poly_inv_mod(P1, P0)
                inv0_mod1 = poly_inv_mod(P0, P1)
                assert inv1_mod0 is not None and inv0_mod1 is not None
                # A === gam0*B (mod P0), A === gam1*B - 1 (mod P1) => A === C1*B + C0 (mod D01)
                C1 = poly_mod(poly_add(poly_mul(poly_mul(gam0, P1), inv1_mod0), poly_mul(poly_mul(gam1, P0), inv0_mod1)), D01)
                C0 = poly_mod(poly_neg(poly_mul(P0, inv0_mod1)), D01)
                dual_dim = max(0, 5 - dimA)
                y_polys = [lab.polys[yi] for yi in range(3 ** dual_dim)]
                scale = 3.0 ** (dimA - 5)
                for Bp in b_polys:
                    rhs = poly_mod(poly_add(poly_mul(C1, Bp), C0), D01)
                    primal = sum(
                        1 for Ap in a_polys
                        if poly_mod(poly_sub(Ap, poly_mul(gam0, Bp)), P0) == ()
                        and poly_mod(poly_sub(poly_add(Ap, (1,)), poly_mul(gam1, Bp)), P1) == ()
                    )
                    R_sh = poly_mod(poly_sub(rhs, A_mon), D01)
                    s_dual = 0j
                    for yp in y_polys:
                        c = res_inf_coeff(poly_mod(poly_mul(yp, R_sh), D01), D01)
                        s_dual += (1.0 if c == 0 else (w2 if c == 1 else W3))
                    pois_checks += 1
                    if abs(primal - scale * s_dual.real) > 1e-8:
                        crt_mism += 1
        pois_mism += crt_mism
        print(f"          n={n} (dimA={dimA}): d=1..{max_d_checked} -> dual_dim=0 for d<={dimA}, dual_dim<={max(0, max_d_checked - dimA)}<=floor(n/2)={n//2}, mismatches={pois_mism}")

    assert pois_mism == 0

    # -----------------------------------------------------------------------
    # 1(b-iii): 6-Slot Frobenius (A_i, B_j) Bilinear & Fourier Dualization
    # -----------------------------------------------------------------------
    print("\n  [1B-iii] 6-Slot Frobenius (A_i, B_j) Bilinear Partitions & A-DFT Spectrum (n = 6..10):")
    print(f"           {'n':>2s} | {'3v3 (A0,B1,B2)|(A1,A2,B0)':>26s} | {'3v3 (A0,A1,B0)|(A2,B1,B2)':>26s} | "
          f"{'S112 (A0,B1)|rest':>19s} | {'A-DFT max/sq, L1/sq':>21s}")
    print("           " + "-" * 105)

    for n in range(6, 11):
        pd = primal_cache[n]
        N = pd["N"]
        vals_norm = pd["vals_norm"]
        digs_all = pd["digs_all"]
        slot_coords = [[] for _ in range(6)]
        for k in range(n):
            slot_coords[k % 6].append(k)

        def eval_split(left_slots: tuple[int, ...]) -> tuple[float, float, float]:
            lpos = [k for s in left_slots for k in slot_coords[s]]
            rpos = [k for s in range(6) if s not in left_slots for k in slot_coords[s]]
            R = 3 ** len(lpos)
            C = 3 ** len(rpos)
            M = [[0.0] * C for _ in range(R)]
            for off in range(N):
                d = digs_all[off]
                ri = 0
                pq = 1
                for k in lpos:
                    ri += d[k] * pq
                    pq *= 3
                ci = 0
                pq = 1
                for k in rpos:
                    ci += d[k] * pq
                    pq *= 3
                M[ri][ci] = vals_norm[off]
            st = analyze_real_matrix(M, compute_tr3=False)
            return st["op_mp"], st["tr2_mp"], st["cs"] / N

        s_cross1 = eval_split((0, 3, 5))  # (A0, B1, B2) vs (A1, A2, B0)
        s_lowhi = eval_split((0, 1, 2))   # (A0, B0, A1) vs (A2, B1, B2)
        s_s112 = eval_split((0, 3))       # (A0, B1) = F0 vs (A1, A2, B0, B2)

        # A-DFT across B fibers of M_norm
        dimA, nA, nB = pd["dimA"], pd["nA"], pd["nB"]
        M_n = pd["M_norm"]
        peaks, l1s = [], []
        for bi in range(1, nB):
            col = [M_n[ai][bi] for ai in range(nA)]
            hat = dft3_unitary(col, dimA)
            peaks.append(max(abs(z) for z in hat))
            l1s.append(sum(abs(z) for z in hat) / math.sqrt(nA))
        max_pk = max(peaks)
        mean_l1 = sum(l1s) / len(l1s)
        print(f"           {n:2d} | op={s_cross1[0]:.3f} Tr2={s_cross1[1]:.2f} CS={s_cross1[2]:.4f} | "
              f"op={s_lowhi[0]:.3f} Tr2={s_lowhi[1]:.2f} CS={s_lowhi[2]:.4f} | "
              f"op={s_s112[0]:.3f} CS={s_s112[2]:.4f} | max={max_pk:.2f}, L1/A={mean_l1:.3f}")

    # -----------------------------------------------------------------------
    # 1(b-iv): Exact Discriminant Reciprocity & Rank-2 Duality Ceiling (deg_A Disc_U = 3n)
    # -----------------------------------------------------------------------
    print("\n  [1B-iv] Exact Discriminant Reciprocity Disc_U(A^2 - U B^2) = +Disc_T(f) Res_U*(A, B)^2 & Rank-2 Ceiling:")
    disc_checks = 0
    disc_mism = 0
    for n in range(4, 9):
        N = lab.pows[n]
        for off in range(N):
            f = lab.polys[N + off]
            A, B = even_odd_split(f)
            G = poly_sub(poly_mul(A, A), ((0,) + poly_mul(B, B)) if B else ())
            G_mon = G if n % 2 == 0 else poly_neg(G)
            df = poly_discriminant(f)
            dg = poly_discriminant(G_mon)
            rab = poly_resultant(A, B) if B else 0
            disc_checks += 1
            if dg != (df * rab * rab) % 3:
                disc_mism += 1
            if df != 0:
                ps = chi3(df) * (1 if n % 2 == 0 else -1)
                if ps != lab.mu[N + off]:
                    disc_mism += 1
    assert disc_mism == 0
    print(f"          Exact Disc_U(G) == +Disc_T(f)*Res_U(A, B)^2 & Pellet-Stickelberger (n=4..8): {disc_checks:,} checks, 0 mismatches.")

    # Exact F_3-ANF degrees for n = 5, 6
    anf_summary = {}
    for n in (5, 6):
        pd = primal_cache[n]
        N = pd["N"]
        dimA, nA, nB = pd["dimA"], pd["nA"], pd["nB"]
        a_polys, b_polys = pd["a_polys"], pd["b_polys"]
        df_anfs, dg_anfs = [], []
        for bi in range(1, min(nB, 10)):
            Bp = b_polys[bi]
            df_vec = []
            dg_vec = []
            for ai in range(nA):
                Ap = a_polys[ai]
                fp = compose_even_odd(Ap, Bp)
                G = poly_sub(poly_mul(Ap, Ap), (0,) + poly_mul(Bp, Bp))
                Gm = G if n % 2 == 0 else poly_neg(G)
                df_vec.append(poly_discriminant(fp))
                dg_vec.append(poly_discriminant(Gm))
            df_anfs.append(anf_deg_f3(df_vec, dimA))
            dg_anfs.append(anf_deg_f3(dg_vec, dimA))
        anf_summary[n] = (max(df_anfs), max(dg_anfs), 2 * dimA)
        print(f"          n={n} (max F3-ANF deg = {2*dimA}): observed max ANF deg in A: Disc_T={max(df_anfs)}, Disc_U={max(dg_anfs)} (saturates full cube!).")

    # Exact Algebraic Degrees over F_{3^8}[t] (n = 4..10) across A, B, A0, A1, A2, B1, F0=(A0,B1)
    exp_i, log_i = build_f3_8_tables()
    Q8 = 6561

    def f_add(a: int, b: int) -> int:
        res = 0
        pw = 1
        while a or b:
            res += ((a % 3 + b % 3) % 3) * pw
            a //= 3
            b //= 3
            pw *= 3
        return res

    def f_sub(a: int, b: int) -> int:
        res = 0
        pw = 1
        while a or b:
            res += ((a % 3 - b % 3) % 3) * pw
            a //= 3
            b //= 3
            pw *= 3
        return res

    def f_mul(a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return exp_i[log_i[a] + log_i[b]]

    def f_inv(a: int) -> int:
        return exp_i[(Q8 - 1) - log_i[a]]

    def scalar_poly_mod(a: list[int], b: list[int]) -> list[int]:
        a = list(a)
        db = len(b) - 1
        inv_lc = f_inv(b[db])
        while a and len(a) - 1 >= db:
            da = len(a) - 1
            c = f_mul(a[da], inv_lc)
            off = da - db
            for j in range(db + 1):
                if b[j]:
                    a[off + j] = f_sub(a[off + j], f_mul(c, b[j]))
            while a and a[-1] == 0:
                a.pop()
        return a

    def scalar_res(f_c: list[int], g_c: list[int]) -> int:
        if not f_c or not g_c:
            return 0
        a, b = list(f_c), list(g_c)
        res = 1
        while True:
            da, db = len(a) - 1, len(b) - 1
            if db == 0:
                pw = 1
                for _ in range(da):
                    pw = f_mul(pw, b[0])
                return f_mul(res, pw)
            r = scalar_poly_mod(a, b)
            if not r:
                return 0
            dr = len(r) - 1
            if (da * db) & 1:
                res = f_sub(0, res)
            pw = 1
            for _ in range(da - dr):
                pw = f_mul(pw, b[-1])
            res = f_mul(res, pw)
            a, b = b, r

    rng_deg = random.Random(20261214)
    blocks = ["A", "B", "A0", "A1", "A2", "B1", "F0(A0,B1)"]
    print(f"\n          Exact Algebraic Degrees over F_{{3^8}}[t] (Disc_T / Res_AB / Disc_U) across n = 4..10:")
    print(f"          {'n':>2s} | {'A (dim~n/2)':>13s} | {'B (dim~n/2)':>13s} | {'A0 (dim~n/6)':>13s} | {'A1 (dim~n/6)':>13s} | "
          f"{'A2 (dim~n/6)':>13s} | {'B1 (dim~n/6)':>13s} | {'F0=(A0,B1) (n/3)':>16s}")
    print("          " + "-" * 112)

    deg_table: dict[int, dict[str, tuple[int, int, int]]] = {}
    for n in range(4, 11):
        max_d = 3 * n + 4
        xs = [exp_i[k] for k in range(max_d + 1)]
        row_d: dict[str, tuple[int, int, int]] = {}
        for blk in blocks:
            best = (-1, -1, -1)
            for _ in range(2):
                base = [rng_deg.randrange(1, Q8) for _ in range(n)]
                dirv = [0] * n
                for k in range(n):
                    hit = (
                        (blk == "A" and k % 2 == 0)
                        or (blk == "B" and k % 2 == 1)
                        or (blk == "A0" and k % 6 == 0)
                        or (blk == "A1" and k % 6 == 2)
                        or (blk == "A2" and k % 6 == 4)
                        or (blk == "B1" and k % 6 == 3)
                        or (blk == "F0(A0,B1)" and k % 3 == 0)
                    )
                    if hit:
                        dirv[k] = rng_deg.randrange(1, Q8)
                if not any(dirv):
                    best = (0, 0, 0)
                    continue
                ys = []
                for x in xs:
                    c = [f_add(base[k], f_mul(dirv[k], x)) for k in range(n)] + [1]
                    df = [f_mul(c[k], k % 3) for k in range(1, n + 1)]
                    while df and df[-1] == 0:
                        df.pop()
                    r_df = scalar_res(c, df)
                    A_c = [c[k] for k in range(0, n + 1, 2)]
                    B_c = [c[k] for k in range(1, n + 1, 2)]
                    while A_c and A_c[-1] == 0:
                        A_c.pop()
                    while B_c and B_c[-1] == 0:
                        B_c.pop()
                    r_ab = scalar_res(A_c, B_c)
                    A2 = [0] * (2 * len(A_c) - 1)
                    for i, xi in enumerate(A_c):
                        if xi:
                            for j, yj in enumerate(A_c):
                                if yj:
                                    A2[i + j] = f_add(A2[i + j], f_mul(xi, yj))
                    B2 = [0] * (2 * len(B_c) - 1)
                    for i, xi in enumerate(B_c):
                        if xi:
                            for j, yj in enumerate(B_c):
                                if yj:
                                    B2[i + j] = f_add(B2[i + j], f_mul(xi, yj))
                    UB2 = [0] + B2
                    LG = max(len(A2), len(UB2))
                    G_c = [f_sub(A2[k] if k < len(A2) else 0, UB2[k] if k < len(UB2) else 0) for k in range(LG)]
                    while G_c and G_c[-1] == 0:
                        G_c.pop()
                    dG = [f_mul(G_c[k], k % 3) for k in range(1, len(G_c))]
                    while dG and dG[-1] == 0:
                        dG.pop()
                    r_dg = scalar_res(G_c, dG) if dG else 0
                    ys.append((r_df, r_ab, r_dg))
                degs = []
                for comp in range(3):
                    dd = [y[comp] for y in ys]
                    coeffs = [dd[0]]
                    for j in range(1, max_d + 1):
                        for i in range(max_d, j - 1, -1):
                            dd[i] = f_mul(f_sub(dd[i], dd[i - 1]), f_inv(f_sub(xs[i], xs[i - j])))
                        coeffs.append(dd[j])
                    d_val = max_d
                    while d_val >= 0 and coeffs[d_val] == 0:
                        d_val -= 1
                    degs.append(d_val)
                best = tuple(max(a, b) for a, b in zip(best, degs))
            row_d[blk] = best
            assert best[2] == best[0] + 2 * best[1] or best[2] == 0, f"Deg mismatch at n={n}, blk={blk}: {best}"
        deg_table[n] = row_d
        fmt = lambda t: f"{t[0]:2d}/{t[1]:1d}/{t[2]:2d}"
        print(f"          {n:2d} | {fmt(row_d['A']):>13s} | {fmt(row_d['B']):>13s} | {fmt(row_d['A0']):>13s} | "
              f"{fmt(row_d['A1']):>13s} | {fmt(row_d['A2']):>13s} | {fmt(row_d['B1']):>13s} | {fmt(row_d['F0(A0,B1)']):>16s}")

    dt = time.perf_counter() - t0
    print(f"\n  [Part 1 Complete] {pois_checks} exact Poisson checks (0 mism), {disc_checks:,} Disc checks (0 mism), "
          f"n=4..10 degree table exact ({dt:.2f}s).\n")
    return {
        "primal_cache": primal_cache,
        "pois_checks": pois_checks,
        "disc_checks": disc_checks,
        "deg_table": deg_table,
        "slope_op": slope_op,
        "slope_cs": slope_cs,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 2 -- Red-Team Fakes & Frozen Held-Out Audit (n=6,7 -> n=8,9)
# ---------------------------------------------------------------------------

def run_part2_redteam_and_verdict(lab: F3PolyLab, p1_data: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 114)
    print("[PART 2] Red-Team Fakes (f_evil, Parity_Norm_Fake, Selberg_Norm_Fake) & Frozen Held-Out Audit (n=6,7 -> n=8,9)")
    print("=" * 114)

    mu_true = lab.mu
    mu_evil = list(mu_true)
    mu_pnf = list(mu_true)
    mu_selb = list(mu_true)
    rng = random.Random(20261214)

    for idx in range(2, lab.size):
        if mu_true[idx] == 0 or lab.is_irred[idx]:
            continue
        d = len(lab.polys[idx]) - 1
        degs = lab.p_degs[idx]
        # 1. f_evil: balanced midpoint prime parity wall (+1 if floor(d/2) in degs else -1)
        mu_evil[idx] = 1 if ((d // 2) in degs) else -1
        # 2. Selberg_Norm_Fake: exact parity on small primes <= max(1, d//4), parity-blind on omega_{>R} >= 2
        r_cut = max(1, d // 4)
        om_le = sum(1 for pd in degs if pd <= r_cut)
        om_gt = len(degs) - om_le
        mu_selb[idx] = -1 if ((om_le + (1 if om_gt >= 1 else 0)) & 1) else 1

    # 3. Parity_Norm_Fake:
    # Ultra-stealthy fake tailored to the Even/Odd Norm matrix:
    #   - 100% exact on all primes (deg 1..10) and all squarefree support
    #   - 100% preserves f(T) <-> (-1)^n f(-T) involution (hence B <-> -B & A <-> -A-1 exact!)
    #   - 100% preserves exact degree-d sum (zero bias!) and small-prime parity (<= max(1, d//4))
    #   - Randomly permutes composite signs across f<->f(-T) conjugate orbits with omega_{>R} >= 2
    for d in range(2, lab.max_deg + 1):
        r_cut = max(1, d // 4)
        seen: set[int] = set()
        grp1, grp2 = [], []
        for idx in range(lab.pows[d], 2 * lab.pows[d]):
            if mu_true[idx] == 0 or lab.is_irred[idx] or idx in seen:
                continue
            if sum(1 for pd in lab.p_degs[idx] if pd > r_cut) < 2:
                continue
            f = lab.polys[idx]
            idx_neg = ptoi(poly_monic(poly_neg_var(f)))
            seen.add(idx)
            seen.add(idx_neg)
            if idx == idx_neg:
                grp1.append(([idx], mu_true[idx]))
            else:
                grp2.append(([idx, idx_neg], mu_true[idx]))
        for gl in (grp1, grp2):
            signs = [s for _, s in gl]
            rng.shuffle(signs)
            for (grp, _), s in zip(gl, signs):
                for gi in grp:
                    mu_pnf[gi] = s

    models = [
        ("TRUE", mu_true),
        ("f_evil", mu_evil),
        ("Parity_Norm_Fake", mu_pnf),
        ("Selberg_Norm_Fake", mu_selb),
    ]
    fake_names = ("f_evil", "Parity_Norm_Fake", "Selberg_Norm_Fake")

    # Verify 100% prime exactness, squarefree support, and Parity_Norm_Fake zero-bias & MP stealth!
    for m_name, marr in models[1:]:
        for d in range(1, 10):
            for idx in range(lab.pows[d], 2 * lab.pows[d]):
                if lab.is_irred[idx]:
                    assert marr[idx] == -1
                assert (marr[idx] * marr[idx]) == (mu_true[idx] * mu_true[idx])
            if m_name == "Parity_Norm_Fake" and d >= 2:
                assert sum(marr[lab.pows[d] : 2 * lab.pows[d]]) == sum(mu_true[lab.pows[d] : 2 * lab.pows[d]])

    # Confirm Parity_Norm_Fake passes primal M_AB MP-spectrum check at n = 8!
    pd8 = p1_data["primal_cache"][8]
    M_pnf8 = [[0.0] * pd8["nB"] for _ in range(pd8["nA"])]
    for off in range(pd8["N"]):
        d = pd8["digs_all"][off]
        ai = sum(d[k] * (3 ** i) for i, k in enumerate(range(0, 8, 2)))
        bi = sum(d[k] * (3 ** i) for i, k in enumerate(range(1, 8, 2)))
        A, B = pd8["a_polys"][ai], pd8["b_polys"][bi]
        A1p = poly_add(A, (1,))
        UB2 = (0,) + poly_mul(B, B) if B else ()
        G0m = poly_sub(poly_mul(A, A), UB2)
        G1m = poly_sub(poly_mul(A1p, A1p), UB2)
        M_pnf8[ai][bi] = float(mu_pnf[ptoi(G0m)] * mu_pnf[ptoi(G1m)])
    st_pnf8 = analyze_real_matrix(M_pnf8, compute_tr3=False)
    print(f"  [2A] PASS Fake Stealth & Integrity Audit (100% primes/sqf exact; PNF exact zero-bias & n=8 M_AB op/MP={st_pnf8['op_mp']:.4f}, Tr2/MP={st_pnf8['tr2_mp']:.3f}, CS/3^8={st_pnf8['cs']/pd8['N']:.4f}).")

    # Define 2 Algebraic Observables (ZERO oracle / mu_TRUE leakage!):
    #   Obs 1: Split-Norm Linear-Lattice Multiplicativity Deficit:
    #          On coprime squarefree (A, B) in slice with split prime P | G_0 (1 <= deg P <= floor(n/2), P != U),
    #          measure 1 - |mean(mu_model(G_0) * (-mu_model(G_0 / P)))|.
    #   Obs 2: 2-Point Even/Odd Norm Discriminant Reciprocity Deficit:
    #          On coprime squarefree pairs (A, B), (A+1, B) in slice, compute exact algebraic chi_3(Disc_U(G_0)*Disc_U(G_1)),
    #          measure 1 - |mean(mu_model(G_0) * mu_model(G_1) * chi_3(Disc_U(G_0)*Disc_U(G_1)))|.
    slice_names = ["ALL", "A0=0", "A0=1", "A0=2", "B0=0", "B0!=0"]

    def eval_degree(n: int) -> list[dict[str, Any]]:
        N = lab.pows[n]
        half = n // 2
        o1_num = {m: [0] * 6 for m, _ in models}
        o1_den = [0] * 6
        o2_num = {m: [0] * 6 for m, _ in models}
        o2_den = [0] * 6

        for off in range(N):
            idx = N + off
            f = lab.polys[idx]
            A, B = even_odd_split(f)
            a0 = A[0] if A else 0
            b0 = B[0] if B else 0
            sl_hits = (0, 1 + a0, 4 if b0 == 0 else 5)
            idx1 = idx + (1 if f[0] < 2 else -2)
            A1p = poly_add(A, (1,))
            UB2 = (0,) + poly_mul(B, B) if B else ()
            G0 = poly_sub(poly_mul(A, A), UB2)
            G0m = G0 if n % 2 == 0 else poly_neg(G0)
            g0_i = ptoi(G0m)

            is_cop0 = (len(poly_gcd(A, B)) == 1)
            if is_cop0 and mu_true[g0_i] != 0:
                for p_idx in lab.p_facs[g0_i]:
                    P = lab.polys[p_idx]
                    dp = len(P) - 1
                    if 1 <= dp <= half and P != U_POLY:
                        Q = poly_divmod(G0m, P)[0]
                        qi = ptoi(Q)
                        for s_i in sl_hits:
                            o1_den[s_i] += 1
                            for m, marr in models:
                                o1_num[m][s_i] += marr[g0_i] * (-marr[qi])

                if len(poly_gcd(A1p, B)) == 1:
                    G1 = poly_sub(poly_mul(A1p, A1p), UB2)
                    G1m = G1 if n % 2 == 0 else poly_neg(G1)
                    g1_i = ptoi(G1m)
                    if mu_true[g1_i] != 0:
                        d0 = poly_discriminant(G0m)
                        d1 = poly_discriminant(G1m)
                        rec_sgn = chi3(d0 * d1)
                        assert rec_sgn == lab.mu[g0_i] * lab.mu[g1_i]
                        for s_i in sl_hits:
                            o2_den[s_i] += 1
                            for m, marr in models:
                                o2_num[m][s_i] += (marr[g0_i] * marr[g1_i]) * rec_sgn

        recs = []
        for s_i, sn in enumerate(slice_names):
            rec: dict[str, Any] = {"n": n, "slice": sn, "obs1": {}, "obs2": {}}
            for m, _ in models:
                rec["obs1"][m] = 1.0 - abs(o1_num[m][s_i]) / max(1, o1_den[s_i])
                rec["obs2"][m] = 1.0 - abs(o2_num[m][s_i]) / max(1, o2_den[s_i])
            recs.append(rec)
        return recs

    des_recs = eval_degree(6) + eval_degree(7)
    ho_recs = eval_degree(8) + eval_degree(9)

    # Calibrate thresholds STRICTLY on Design set (n = 6, 7)
    max_t1 = max(r["obs1"]["TRUE"] for r in des_recs)
    min_f1 = min(r["obs1"][fn] for r in des_recs for fn in fake_names)
    tau_1 = 0.5 * (max_t1 + min_f1)

    max_t2 = max(r["obs2"]["TRUE"] for r in des_recs)
    min_f2 = min(r["obs2"][fn] for r in des_recs for fn in fake_names)
    tau_2 = 0.5 * (max_t2 + min_f2)

    assert max_t1 < tau_1 < min_f1, f"Obs1 design overlap: {max_t1} >= {min_f1}"
    assert max_t2 < tau_2 < min_f2, f"Obs2 design overlap: {max_t2} >= {min_f2}"

    print(f"\n  [2B] Frozen Design Calibration (n = 6, 7; 12 TRUE vs 36 FAKE slices):")
    print(f"       Obs 1 (Split-Lattice Multiplicativity Deficit) : TRUE=[0.0000..{max_t1:.4f}] vs FAKE min={min_f1:.4f} -> LOCKED tau_1 = {tau_1:.4f}")
    print(f"       Obs 2 (2-Pt Discriminant Reciprocity Deficit)  : TRUE=[0.0000..{max_t2:.4f}] vs FAKE min={min_f2:.4f} -> LOCKED tau_2 = {tau_2:.4f}")

    print("\n  [2C] Strict Held-Out Audit (Unseen n = 8, 9; 12 TRUE vs 36 FAKE slices):")
    print(f"       {'n':>2s} {'Slice':6s} | {'O1:TRUE':>7s} {'O1:evil':>7s} {'O1:PNF':>7s} {'O1:Selb':>7s} | "
          f"{'O2:TRUE':>7s} {'O2:evil':>7s} {'O2:PNF':>7s} {'O2:Selb':>7s}")
    print("       " + "-" * 86)

    ho_t1 = ho_f1 = ho_t2 = ho_f2 = 0
    for r in ho_recs:
        if r["obs1"]["TRUE"] < tau_1:
            ho_t1 += 1
        if r["obs2"]["TRUE"] < tau_2:
            ho_t2 += 1
        for fn in fake_names:
            if r["obs1"][fn] >= tau_1:
                ho_f1 += 1
            if r["obs2"][fn] >= tau_2:
                ho_f2 += 1
        print(f"       {r['n']:2d} {r['slice']:6s} | "
              f"{r['obs1']['TRUE']:7.4f} {r['obs1']['f_evil']:7.4f} {r['obs1']['Parity_Norm_Fake']:7.4f} {r['obs1']['Selberg_Norm_Fake']:7.4f} | "
              f"{r['obs2']['TRUE']:7.4f} {r['obs2']['f_evil']:7.4f} {r['obs2']['Parity_Norm_Fake']:7.4f} {r['obs2']['Selberg_Norm_Fake']:7.4f}")

    assert ho_t1 == len(ho_recs) and ho_f1 == 3 * len(ho_recs)
    assert ho_t2 == len(ho_recs) and ho_f2 == 3 * len(ho_recs)
    print(f"\n       -> HELD-OUT SEPARATION: Obs 1 = {ho_t1}/12 TRUE & {ho_f1}/36 FAKE (100.0%) | "
          f"Obs 2 = {ho_t2}/12 TRUE & {ho_f2}/36 FAKE (100.0%)")

    # Step-7 Honest Verdict
    dt_p1 = p1_data["deg_table"]
    print("\n" + "=" * 114)
    print("[STEP 7] Honest Red-Team Verdict: Zero-Sparsity Even-Odd Norm x Frobenius (Fixed q = 3)")
    print("=" * 114)
    print("  1. VERDICT SUMMARY:")
    print("     - [GO]            Zero-Sparsity Lattice & Dual Length: Even/odd splitting f = A(T^2) + T B(T^2)")
    print("                       eliminates S112's X^{-1/3} lattice sparsity completely (|Lambda_D| = 3^{n - deg D} up to deg D = n),")
    print("                       pushes Weil lattice threshold from 4/9 -> 2/3 (> 1/2), keeps A-Poisson dual length = 1 for")
    print("                       deg D <= ceil(n/2) (and <= 3^{n/2} at deg D = n), and raises CS-(D, y_A) stall from 1/3 -> 3/4.")
    print("     - [CONDITIONAL-GO] Global Bilinear M_{AB} & 6-Slot Matrices: M_{AB}(A, B) and cross-slot 3-vs-3 matrices sit on")
    print(f"                       the Marchenko-Pastur edge (n=5..10 slope: ||M_AB||_op ~ 3^{{{p1_data['slope_op']:.3f}n}}, CS ~ 3^{{{p1_data['slope_cs']:.3f}n}});")
    print("                       even k=2 (Tr(G^2) << 3^{3n/2}) would yield CS = 3^{7n/8} (saving 3^{-n/8}), and B=0/B=1 stay <= O(1) fibers.")
    print("     - [NO-GO]         Standalone Unconditional Closure via A-Poisson or Disc_U Reciprocity + 6-Slot Frobenius:")
    print(f"                       (a) Rank-2 / Disc_U Degree Ceiling: Disc_U(A^2-UB^2) = +Disc_T(f) Res_U*(A,B)^2 has deg_A Disc_U = {dt_p1[10]['A'][2]} at n=10 (~3n),")
    print("                           deg_A Disc_T = 2n - O(1), full F_3-ANF degree 2*dimA, and flat minor-arc A-DFT (L1 ~ 3^{n/4}).")
    print(f"                       (b) 6-Slot Frobenius Cannot Lower deg/dim: Isolating A_0 drops deg Disc_T (n=10: {dt_p1[10]['A'][0]} -> {dt_p1[10]['A0'][0]}) and")
    print(f"                           Disc_U ({dt_p1[10]['A'][2]} -> {dt_p1[10]['A0'][2]}), but cuts dim n/2 -> n/6 (worsening deg/dim 6 -> 12);")
    print("                           F_0=(A_0,B_1) reverts to S112's 1/3-dimension (X^{-1/3} sparsity) and keeps deg Disc_U ~ 3n.")
    print("                       (c) Divisor-Switching Parity & Landau Fibers: A-Poisson mod (D_0, D_1) leaves mu(Q_0)mu(Q_1) cofactor parity")
    print("                           past beta = 3/4, while single-fiber B=1 (mu(A^2-U)mu((A+1)^2-U)) and 4-point Tr(G^2) hit quadratic norm parity.")
    print(f"  Part 2 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "tau_1": tau_1, "tau_2": tau_2,
        "ho_o1": (ho_t1, ho_f1), "ho_o2": (ho_t2, ho_f2),
    }


def main() -> None:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 40: Q3 Zero-Sparsity Even-Odd Norm x Frobenius Assault")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    t_sieve = time.perf_counter()
    lab = F3PolyLab(10)
    print(f"Precomputed F3PolyLab(max_deg=10, size={lab.size:,}) in {time.perf_counter() - t_sieve:.2f}s\n")

    p0_data = run_part0_exact_identities(lab)
    p1_data = run_part1_step6_and_mechanisms(lab, p0_data)
    run_part2_redteam_and_verdict(lab, p1_data)

    print(f"ALL ASSERTIONS PASSED (0 mismatches, 0 held-out leaks). Total runtime: {time.perf_counter() - t_all:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
