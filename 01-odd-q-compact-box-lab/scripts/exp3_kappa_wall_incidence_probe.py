#!/usr/bin/env python3
"""
exp3_kappa_wall_incidence_probe.py
Author: nap

Exact Finite-Field Probe of the Kappa-Wall, Incidence Varieties I~_j / (I~_j)_0,
Gysin Compatibility, and True Frobenius Euler Weights over F_3, F_5, F_7.

Investigates whether the Hermite translation barrier
    kappa(L) = max(0, floor(L/2) - 1)
in Proposition 4.1 (`prop:vanishing`) can be broken past j = floor(L/2) toward
floor(2L/3) or L on non-wild fibers {a_i notin F_q[T^p]}, or where sharp new
geometric / cohomological obstructions arise.

Sections:
  [0] Fast exact finite-field F_{p^k} arithmetic (Zech/lookup tables) &
      Pellet-Stickelberger self-checks against polynomial factorization.
  [1] Exact incidence varieties I~_j, I_j, (I~_j)_0, I_j^0 in explicit affine
      coordinates (w, v; x_1..x_j) and invariant quotient coordinates
      (H_A, H_1..H_s), brute-force cross-checks, projective/bihomogeneous
      Bézout verification (Psi^{-1}(0) <-> U), and stratification across:
        (W1) wild p | n_i with a_i in F_q[T^p]
        (W2) wild p | n_i with a_i notin F_q[T^p]
        (F1) Frobenius-degenerate a_i in F_q[T^p], p nmid n_i (incl. p | n_i - 1)
        (NW) generic non-wild a_i notin F_q[T^p], p nmid n_i(n_i - 1)
  [2] Dimension bounds, Gysin point-count defect |I_j| - q^{kr}|I_j^0|,
      and fiber uniformity |I~_{j,v}| across j = 1..L for L in {2, 3, 4}.
  [3] True Kummer character sums S_k(U, L) = sum_{w in U(F_{q^k})} prod mu(f_i(w)),
      Frobenius Euler weights |S_k|/q^{k L/2}, |S_k|/q^{2 k L/3}, |S_k|/q^{3 k L/4},
      exact Pade L-function extraction, and stratified L1/L2 (Parseval) fiber audits.
"""

from __future__ import annotations

import itertools
import math
import time
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Section 0: Fast Exact Finite Field F_{p^k} & Polynomial Arithmetic
# ---------------------------------------------------------------------------

def find_irreducible_poly(p: int, k: int) -> List[int]:
    """Find a monic irreducible polynomial of degree k over F_p (coeff list low->high)."""
    if k == 1:
        return [0, 1]
    # Search T^k + c_1 T + c_0, then general monic
    def poly_mul_p(a: List[int], b: List[int]) -> List[int]:
        out = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    out[i + j] = (out[i + j] + ai * bj) % p
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_mod_p(a: List[int], m: List[int]) -> List[int]:
        r = [c % p for c in a]
        while r and r[-1] == 0:
            r.pop()
        dm = len(m) - 1
        inv_lc = pow(m[-1], p - 2, p)
        while r and len(r) - 1 >= dm:
            c = (r[-1] * inv_lc) % p
            shift = len(r) - 1 - dm
            for i in range(dm + 1):
                r[shift + i] = (r[shift + i] - c * m[i]) % p
            while r and r[-1] == 0:
                r.pop()
        return r

    def poly_gcd_p(a: List[int], b: List[int]) -> List[int]:
        x = poly_mod_p(a, a) if False else [c % p for c in a]
        y = [c % p for c in b]
        while x and x[-1] == 0:
            x.pop()
        while y and y[-1] == 0:
            y.pop()
        while y:
            x, y = y, poly_mod_p(x, y)
        if not x:
            return []
        inv_lc = pow(x[-1], p - 2, p)
        return [(c * inv_lc) % p for c in x]

    def poly_powmod_p(base: List[int], exp: int, mod: List[int]) -> List[int]:
        res = [1]
        cur = poly_mod_p(base, mod)
        e = exp
        while e > 0:
            if e & 1:
                res = poly_mod_p(poly_mul_p(res, cur), mod)
            cur = poly_mod_p(poly_mul_p(cur, cur), mod)
            e >>= 1
        return res

    def is_irred(f: List[int]) -> bool:
        d = len(f) - 1
        x = [0, 1]
        # Rabin irreducibility test
        cur = x[:]
        for _ in range(1, d // 2 + 1):
            cur = poly_powmod_p(cur, p, f)
            diff = [((cur[i] if i < len(cur) else 0) - (x[i] if i < len(x) else 0)) % p for i in range(max(len(cur), len(x)))]
            g = poly_gcd_p(poly_mod_p(diff, f), f)
            if len(g) - 1 > 0:
                return False
        xp = poly_powmod_p(x, pow(p, d), f)
        return xp == x

    for idx in range(p ** k):
        coeffs = []
        v = idx
        for _ in range(k):
            coeffs.append(v % p)
            v //= p
        f = coeffs + [1]
        if f[0] == 0:
            continue
        if is_irred(f):
            return f
    raise RuntimeError(f"No irreducible polynomial found for p={p}, k={k}")


class FiniteField:
    """Fast exact arithmetic for F_{p^k} with integers 0 .. p^k - 1."""

    def __init__(self, p: int, k: int) -> None:
        self.p = p
        self.k = k
        self.q = p ** k
        self.zero = 0
        self.one = 1

        if k == 1:
            self.mod_poly = [0, 1]
            self.add_t = [[(a + b) % p for b in range(p)] for a in range(p)]
            self.sub_t = [[(a - b) % p for b in range(p)] for a in range(p)]
            self.mul_t = [[(a * b) % p for b in range(p)] for a in range(p)]
            self.inv_t = [0] + [pow(a, p - 2, p) for a in range(1, p)]
            self.neg_t = [(-a) % p for a in range(p)]
            self.chi_t = [0] + [1 if pow(a, (p - 1) // 2, p) == 1 else -1 for a in range(1, p)]
            return

        mod = find_irreducible_poly(p, k)
        self.mod_poly = mod
        q = self.q

        def unpack(x: int) -> List[int]:
            out = []
            for _ in range(k):
                out.append(x % p)
                x //= p
            return out

        def pack(vec: Sequence[int]) -> int:
            res = 0
            for c in reversed(vec):
                res = res * p + (c % p)
            return res

        vecs = [unpack(i) for i in range(q)]

        def mul_vecs(u: List[int], v: List[int]) -> List[int]:
            prod = [0] * (2 * k - 1)
            for i, ui in enumerate(u):
                if ui:
                    for j, vj in enumerate(v):
                        prod[i + j] = (prod[i + j] + ui * vj) % p
            for deg in range(2 * k - 2, k - 1, -1):
                c = prod[deg]
                if c:
                    shift = deg - k
                    for m_i, mc in enumerate(mod):
                        prod[shift + m_i] = (prod[shift + m_i] - c * mc) % p
            return prod[:k]

        self.add_t = [[0] * q for _ in range(q)]
        self.sub_t = [[0] * q for _ in range(q)]
        self.mul_t = [[0] * q for _ in range(q)]
        self.neg_t = [0] * q
        for a in range(q):
            va = vecs[a]
            self.neg_t[a] = pack([(-va[i]) % p for i in range(k)])
            for b in range(a, q):
                vb = vecs[b]
                sa = pack([(va[i] + vb[i]) % p for i in range(k)])
                sb1 = pack([(va[i] - vb[i]) % p for i in range(k)])
                sb2 = pack([(vb[i] - va[i]) % p for i in range(k)])
                mp = pack(mul_vecs(va, vb))
                self.add_t[a][b] = self.add_t[b][a] = sa
                self.sub_t[a][b] = sb1
                self.sub_t[b][a] = sb2
                self.mul_t[a][b] = self.mul_t[b][a] = mp

        self.inv_t = [0] * q
        self.chi_t = [0] * q
        half = (q - 1) // 2
        for a in range(1, q):
            # power via mul_t
            # inv: a^(q-2), chi: a^((q-1)/2)
            res = 1
            cur = a
            e = q - 2
            while e > 0:
                if e & 1:
                    res = self.mul_t[res][cur]
                cur = self.mul_t[cur][cur]
                e >>= 1
            self.inv_t[a] = res

            res = 1
            cur = a
            e = half
            while e > 0:
                if e & 1:
                    res = self.mul_t[res][cur]
                cur = self.mul_t[cur][cur]
                e >>= 1
            if res == 1:
                self.chi_t[a] = 1
            elif res == self.neg_t[1]:
                self.chi_t[a] = -1
            else:
                raise RuntimeError("Invalid quadratic character value")

    def embed_prime_poly(self, poly_p: Sequence[int]) -> List[int]:
        """Lift a polynomial over F_p (coeffs in 0..p-1) into F_{p^k}[T]."""
        out = [c % self.p for c in poly_p]
        while out and out[-1] == 0:
            out.pop()
        return out


# Polynomial ops over FiniteField (lists of field elements, low->high, trimmed)

def p_trim(a: List[int]) -> List[int]:
    while a and a[-1] == 0:
        a.pop()
    return a


def p_add(F: FiniteField, a: Sequence[int], b: Sequence[int]) -> List[int]:
    n = max(len(a), len(b))
    add_t = F.add_t
    out = [add_t[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)]
    return p_trim(out)


def p_sub(F: FiniteField, a: Sequence[int], b: Sequence[int]) -> List[int]:
    n = max(len(a), len(b))
    sub_t = F.sub_t
    out = [sub_t[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)]
    return p_trim(out)


def p_mul(F: FiniteField, a: Sequence[int], b: Sequence[int]) -> List[int]:
    if not a or not b:
        return []
    add_t = F.add_t
    mul_t = F.mul_t
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            row = mul_t[ai]
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] = add_t[out[i + j]][row[bj]]
    return p_trim(out)


def p_divmod(F: FiniteField, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    r = list(a)
    p_trim(r)
    db = len(b) - 1
    if len(r) - 1 < db:
        return [], r
    inv_lc = F.inv_t[b[-1]]
    mul_t = F.mul_t
    sub_t = F.sub_t
    q = [0] * (len(r) - db)
    while r and len(r) - 1 >= db:
        shift = len(r) - 1 - db
        c = mul_t[r[-1]][inv_lc]
        q[shift] = c
        row_c = mul_t[c]
        for i, bi in enumerate(b):
            if bi:
                r[shift + i] = sub_t[r[shift + i]][row_c[bi]]
        p_trim(r)
    return p_trim(q), r


def p_gcd(F: FiniteField, a: Sequence[int], b: Sequence[int]) -> List[int]:
    x = list(a)
    y = list(b)
    p_trim(x)
    p_trim(y)
    while y:
        _, r = p_divmod(F, x, y)
        x, y = y, r
    if not x:
        return []
    inv_lc = F.inv_t[x[-1]]
    mul_t = F.mul_t
    return [mul_t[c][inv_lc] for c in x]


def p_deriv(F: FiniteField, a: Sequence[int]) -> List[int]:
    if len(a) <= 1:
        return []
    p = F.p
    mul_t = F.mul_t
    out = []
    for k in range(1, len(a)):
        kp = k % p
        out.append(mul_t[a[k]][kp] if kp else 0)
    return p_trim(out)


def p_eval(F: FiniteField, a: Sequence[int], x: int) -> int:
    add_t = F.add_t
    mul_t = F.mul_t
    res = 0
    for c in reversed(a):
        res = add_t[mul_t[res][x]][c]
    return res


def p_pow_scalar(F: FiniteField, a: int, e: int) -> int:
    res = 1
    cur = a
    mul_t = F.mul_t
    while e > 0:
        if e & 1:
            res = mul_t[res][cur]
        cur = mul_t[cur][cur]
        e >>= 1
    return res


def p_resultant(F: FiniteField, a: Sequence[int], b: Sequence[int]) -> int:
    """Exact resultant Res_T(a, b) in F via Euclidean recursion."""
    fa = list(a)
    fb = list(b)
    p_trim(fa)
    p_trim(fb)
    if not fa or not fb:
        return 0
    mul_t = F.mul_t
    neg_t = F.neg_t
    res = 1
    while len(fb) > 1:
        da = len(fa) - 1
        db = len(fb) - 1
        if da < db:
            if (da & 1) and (db & 1):
                res = neg_t[res]
            fa, fb = fb, fa
            da, db = db, da
        _, r = p_divmod(F, fa, fb)
        if not r:
            return 0
        dr = len(r) - 1
        # Res(fa, fb) = (-1)^(da*db) * lc(fb)^(da - dr) * Res(fb, r)
        if (da & 1) and (db & 1):
            res = neg_t[res]
        res = mul_t[res][p_pow_scalar(F, fb[-1], da - dr)]
        fa, fb = fb, r
    # Now fb is constant nonzero [c]
    da = len(fa) - 1
    res = mul_t[res][p_pow_scalar(F, fb[0], da)]
    return res


def p_disc(F: FiniteField, f: Sequence[int]) -> int:
    """Exact discriminant Disc_T(f) for monic f of degree n >= 1."""
    n = len(f) - 1
    if n <= 1:
        return 1 if n == 1 else 0
    df = p_deriv(F, f)
    if not df:
        return 0
    r = p_resultant(F, f, df)
    if ((n * (n - 1)) // 2) & 1:
        r = F.neg_t[r]
    return r


def mu_pellet(F: FiniteField, f: Sequence[int]) -> int:
    """Exact Mobius mu(f) for monic f via Pellet-Stickelberger: (-1)^n * chi(Disc_T(f))."""
    n = len(f) - 1
    d = p_disc(F, f)
    if d == 0:
        return 0
    s = F.chi_t[d]
    return -s if (n & 1) else s


def mu_direct_factorization(F: FiniteField, f: Sequence[int]) -> int:
    """Independent mu(f) via distinct-degree factorization (for Section 0 self-checks)."""
    df = p_deriv(F, f)
    if not df or len(p_gcd(F, f, df)) > 1:
        return 0
    # Squarefree! Count irreducible factors by distinct-degree factorization
    cur = list(f)
    p_trim(cur)
    k_factors = 0
    d = 1
    # Compute x^(q^d) mod cur iteratively
    xp = [0, 1]
    q = F.q
    def poly_powmod(base: List[int], exp: int, mod: List[int]) -> List[int]:
        res = [1]
        b = p_divmod(F, base, mod)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = p_divmod(F, p_mul(F, res, b), mod)[1]
            b = p_divmod(F, p_mul(F, b, b), mod)[1]
            e >>= 1
        return res

    while len(cur) - 1 >= 2 * d:
        xp = poly_powmod(xp, q, cur)
        g = p_gcd(F, p_sub(F, xp, [0, 1]), cur)
        dg = len(g) - 1
        if dg > 0:
            assert dg % d == 0
            k_factors += dg // d
            cur, _ = p_divmod(F, cur, g)
            xp = p_divmod(F, xp, cur)[1] if len(cur) > 1 else []
        d += 1
    if len(cur) - 1 > 0:
        k_factors += 1
    return -1 if (k_factors & 1) else 1


def p_ext_gcd(F: FiniteField, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
    """Return (g, u, v) with g monic and u*a + v*b = g."""
    r0, r1 = list(a), list(b)
    p_trim(r0)
    p_trim(r1)
    s0, s1 = [1], []
    t0, t1 = [], [1]
    while r1:
        q, r2 = p_divmod(F, r0, r1)
        s2 = p_sub(F, s0, p_mul(F, q, s1))
        t2 = p_sub(F, t0, p_mul(F, q, t1))
        r0, r1 = r1, r2
        s0, s1 = s1, s2
        t0, t1 = t1, t2
    if not r0:
        return [], [], []
    inv_lc = [F.inv_t[r0[-1]]]
    return p_mul(F, r0, inv_lc), p_mul(F, s0, inv_lc), p_mul(F, t0, inv_lc)


def p_mod_inv(F: FiniteField, a: Sequence[int], m: Sequence[int]) -> Optional[List[int]]:
    g, u, _ = p_ext_gcd(F, a, m)
    if g != [1]:
        return None
    _, r = p_divmod(F, u, m)
    return r


def solve_linear_system_mod(F: FiniteField, mat: List[List[int]], rhs: List[int]) -> Tuple[bool, int]:
    """Exact Gaussian elimination over F. Returns (consistent, nullity)."""
    m = len(mat)
    n = len(mat[0]) if m > 0 else 0
    A = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    inv_t = F.inv_t
    mul_t = F.mul_t
    sub_t = F.sub_t
    row = 0
    pivots = 0
    for col in range(n):
        piv = -1
        for r in range(row, m):
            if A[r][col] != 0:
                piv = r
                break
        if piv == -1:
            continue
        A[row], A[piv] = A[piv], A[row]
        inv_p = inv_t[A[row][col]]
        for c in range(col, n + 1):
            A[row][c] = mul_t[A[row][c]][inv_p]
        for r in range(m):
            if r != row and A[r][col] != 0:
                fac = A[r][col]
                row_fac = mul_t[fac]
                for c in range(col, n + 1):
                    A[r][c] = sub_t[A[r][c]][row_fac[A[row][c]]]
        row += 1
        pivots += 1
        if row == m:
            break
    for r in range(row, m):
        if A[r][n] != 0:
            return False, 0
    return True, n - pivots


def int_to_poly(F: FiniteField, idx: int, max_deg_excl: int, monic: bool = False) -> List[int]:
    q = F.q
    coeffs = []
    v = idx
    for _ in range(max_deg_excl):
        coeffs.append(v % q)
        v //= q
    if monic:
        coeffs.append(1)
    return p_trim(coeffs)


def run_section0_self_checks() -> Dict[Tuple[int, int], FiniteField]:
    print("=== [0] Finite Field Arithmetic & Pellet-Stickelberger Self-Checks ===")
    fields: Dict[Tuple[int, int], FiniteField] = {}
    for p in (3, 5, 7):
        max_k = 4 if p == 3 else (3 if p == 5 else 2)
        for k in range(1, max_k + 1):
            fields[(p, k)] = FiniteField(p, k)

    checked = 0
    for (p, k), deg_max in [((3, 1), 5), ((3, 2), 3), ((5, 1), 4), ((5, 2), 2), ((7, 1), 4), ((7, 2), 2)]:
        F = fields[(p, k)]
        for deg in range(2, deg_max + 1):
            limit = min(F.q ** deg, 400)
            for idx in range(limit):
                f = int_to_poly(F, idx, deg, monic=True)
                m1 = mu_pellet(F, f)
                m2 = mu_direct_factorization(F, f)
                if m1 != m2:
                    raise AssertionError(f"Mismatch at p={p},k={k},f={f}: {m1} vs {m2}")
                checked += 1
    print(f"  PASS: {checked:,d} exact Pellet-Stickelberger vs factorization checks (0 mismatches).", flush=True)
    return fields


# ---------------------------------------------------------------------------
# Section 1 & 2: Incidence Varieties I~_j, I_j, (I~_j)_0, I_j^0
# ---------------------------------------------------------------------------

class FamilySpec:
    """Affine family f_i(w) = a_i w + b_i over F_p[T], deg w < L."""

    def __init__(
        self,
        name: str,
        stratum: str,
        p: int,
        L: int,
        a_list: List[List[int]],
        b_list: List[List[int]],
        D_poly: List[int],
    ) -> None:
        self.name = name
        self.stratum = stratum
        self.p = p
        self.L = L
        self.s = len(a_list)
        self.a_list = a_list
        self.b_list = b_list
        self.D_poly = D_poly
        self.n_list = [len(b) - 1 for b in b_list]
        self.r = sum(self.n_list)

        Fp = FiniteField(p, 1)
        # Validate gcd(a_i, b_i) = 1 and deg b_i >= max(2, deg a_i + L)
        for i in range(self.s):
            assert len(b_list[i]) - 1 >= max(2, (len(a_list[i]) - 1) + L), (name, i)
            assert b_list[i][-1] == 1
            assert p_gcd(Fp, a_list[i], b_list[i]) == [1], (name, i)
            assert p_gcd(Fp, a_list[i], D_poly) == [1], (name, i)
        if self.s == 2 and D_poly != [1]:
            det = p_sub(Fp, p_mul(Fp, a_list[0], b_list[1]), p_mul(Fp, a_list[1], b_list[0]))
            assert p_divmod(Fp, det, D_poly)[1] == [], (name, det, D_poly)
        # Compute D_rad = D / gcd(D, D')
        g = p_gcd(Fp, D_poly, p_deriv(Fp, D_poly)) if len(D_poly) > 1 else [1]
        self.D_rad, _ = p_divmod(Fp, D_poly, g)
        if not self.D_rad:
            self.D_rad = [1]
        # Make monic
        inv_lc = Fp.inv_t[self.D_rad[-1]]
        self.D_rad = p_mul(Fp, self.D_rad, [inv_lc])
        self.e_rad = len(self.D_rad) - 1


def eval_family_at_w(F: FiniteField, fam: FamilySpec, w: List[int]) -> List[List[int]]:
    res = []
    for i in range(fam.s):
        ai = F.embed_prime_poly(fam.a_list[i])
        bi = F.embed_prime_poly(fam.b_list[i])
        res.append(p_add(F, p_mul(F, ai, w), bi))
    return res


def brute_force_incidence_counts(
    F: FiniteField, fam: FamilySpec, j: int
) -> Tuple[int, int, int, int, Dict[int, int]]:
    """
    Direct exhaustive enumeration of I~_j, (I~_j)_0, I_j, I_j^0 over F (for small q^{L+r})
    by building Z subset Y x A^1 directly in affine coordinates (w, v; x).
    Also returns fiber count histogram of |(I~_j)_v(F)| across v in V(F).
    """
    L = fam.L
    r = fam.r
    q = F.q
    D_rad = F.embed_prime_poly(fam.D_rad)
    a_emb = [F.embed_prime_poly(a) for a in fam.a_list]

    # Precompute all w in A^L(F)
    w_polys = [int_to_poly(F, idx, L, monic=False) for idx in range(q ** L)]
    v_polys = [int_to_poly(F, idx, r, monic=False) for idx in range(q ** r)]

    Itilde = 0
    Itilde0 = 0
    I_quot = 0
    I0_quot = 0
    fiber_hist: Dict[int, int] = {}

    fact_j = math.factorial(j)
    # Count per v for fiber uniformity
    for iv, v in enumerate(v_polys):
        cnt_v = 0
        for w in w_polys:
            fs = eval_family_at_w(F, fam, w)
            # Check Z_{(w, v)} = {x in A^1(F) : (D_rad(x)=0 and f1(x)=0) or exists i: fi(x)=gi(x)=0}
            gs = [p_add(F, p_deriv(F, fs[i]), p_mul(F, a_emb[i], v)) for i in range(fam.s)]
            z_pts = []
            for x in range(q):
                if fam.e_rad > 0 and p_eval(F, D_rad, x) == 0 and p_eval(F, fs[0], x) == 0:
                    z_pts.append(x)
                else:
                    for i in range(fam.s):
                        if p_eval(F, fs[i], x) == 0 and p_eval(F, gs[i], x) == 0:
                            z_pts.append(x)
                            break
            m = len(z_pts)
            if m >= j:
                perm = math.perm(m, j)
                Itilde += perm
                cnt_v += perm
                if iv == 0:
                    Itilde0 += perm

            # For quotient I_j(F): count degree-j squarefree factors H of gcd-union in F[T]
            # Specifically, total radical Z-polynomial over F_bar:
            # H_tot = lcm(gcd(D_rad, f1), prod_i gcd(f_i, g_i))
            h_a = p_gcd(F, D_rad, fs[0]) if fam.e_rad > 0 else [1]
            # squarefree part of each gcd(f_i, g_i), coprime to D_rad
            h_tot = list(h_a)
            for i in range(fam.s):
                gi_gcd = p_gcd(F, fs[i], gs[i])
                if len(gi_gcd) > 1:
                    # remove factors dividing D_rad
                    while True:
                        common = p_gcd(F, gi_gcd, D_rad)
                        if len(common) <= 1:
                            break
                        gi_gcd, _ = p_divmod(F, gi_gcd, common)
                    # squarefree radical in char p (handles g in F[T^p] where g' == 0)
                    while len(gi_gcd) > 1:
                        dg = p_deriv(F, gi_gcd)
                        if not dg:
                            # gi_gcd = sum c_{m p} T^{m p}; take p-th root of coeffs (c -> c^{q/p})
                            p_root_exp = F.q // F.p
                            gi_gcd = [p_pow_scalar(F, gi_gcd[idx], p_root_exp) for idx in range(0, len(gi_gcd), F.p)]
                            p_trim(gi_gcd)
                            continue
                        sq = p_gcd(F, gi_gcd, dg)
                        if len(sq) > 1:
                            gi_gcd, _ = p_divmod(F, gi_gcd, sq)
                        else:
                            break
                    if len(gi_gcd) > 1:
                        h_tot = p_mul(F, h_tot, gi_gcd)
            # Note: h_tot is squarefree (for small deg, check deg >= j and count degree-j divisors via subsets of factors)
            # Wait: a degree-j divisor of h_tot over F_q exists iff we pick a subset of irreducibles of h_tot summing to deg j!
            deg_tot = len(h_tot) - 1
            if deg_tot >= j:
                # Factor h_tot into irreducibles by DDF + count deg-j divisors (always <= 1 per irred since sqfree)
                irred_degs = []
                cur = h_tot
                d = 1
                xp = [0, 1]
                def powmod_loc(base: List[int], exp: int, mod: List[int]) -> List[int]:
                    res = [1]
                    b = p_divmod(F, base, mod)[1]
                    e = exp
                    while e > 0:
                        if e & 1:
                            res = p_divmod(F, p_mul(F, res, b), mod)[1]
                        b = p_divmod(F, p_mul(F, b, b), mod)[1]
                        e >>= 1
                    return res
                while len(cur) - 1 >= 2 * d:
                    xp = powmod_loc(xp, q, cur)
                    g = p_gcd(F, p_sub(F, xp, [0, 1]), cur)
                    dg = len(g) - 1
                    if dg > 0:
                        for _ in range(dg // d):
                            irred_degs.append(d)
                        cur, _ = p_divmod(F, cur, g)
                        xp = p_divmod(F, xp, cur)[1] if len(cur) > 1 else []
                    d += 1
                if len(cur) - 1 > 0:
                    irred_degs.append(len(cur) - 1)
                # DP for number of subsets summing to j
                dp = [0] * (j + 1)
                dp[0] = 1
                for deg_ir in irred_degs:
                    for s_deg in range(j, deg_ir - 1, -1):
                        dp[s_deg] += dp[s_deg - deg_ir]
                I_quot += dp[j]
                if iv == 0:
                    I0_quot += dp[j]
        fiber_hist[cnt_v] = fiber_hist.get(cnt_v, 0) + 1
    return Itilde, Itilde0, I_quot, I0_quot, fiber_hist


def enumerate_squarefree_monics_by_deg(F: FiniteField, max_j: int) -> Dict[int, List[List[int]]]:
    """Enumerate all monic squarefree polynomials over F of degrees 0..max_j."""
    q = F.q
    res: Dict[int, List[List[int]]] = {0: [[1]]}
    for d in range(1, max_j + 1):
        lst = []
        for idx in range(q ** d):
            f = int_to_poly(F, idx, d, monic=True)
            df = p_deriv(F, f)
            if df and len(p_gcd(F, f, df)) == 1:
                lst.append(f)
            elif not df and d == 1:
                lst.append(f)
        res[d] = lst
    return res


def enumerate_monic_divisors(F: FiniteField, poly: List[int]) -> List[List[int]]:
    """Return all monic divisors of squarefree polynomial `poly` over F."""
    if len(poly) <= 1:
        return [[1]]
    # Factor poly via DDF + Cantor-Zassenhaus / brute force (deg(D_rad) <= 3 here)
    q = F.q
    d = len(poly) - 1
    divs = [[1]]
    for idx in range(1, d + 1):
        for cand_idx in range(q ** idx):
            c = int_to_poly(F, cand_idx, idx, monic=True)
            _, r = p_divmod(F, poly, c)
            if not r:
                divs.append(c)
    return divs


def exact_incidence_counts_via_strata(
    F: FiniteField,
    fam: FamilySpec,
    j: int,
    sqfree_cache: Dict[int, List[List[int]]],
) -> Tuple[int, int, int, int, int, int]:
    """
    Exact counts over F = F_{q^k} for j <= L using CRT/linear-algebra over disjoint strata:
      Returns (Itilde_cnt, Itilde0_cnt, I_cnt, I0_cnt, max_fib_dim, max_fib0_dim).
    Here Itilde_cnt / Itilde0_cnt count ordered F-rational roots (Conf_j(A^1)(F)),
    while I_cnt / I0_cnt count ALL F-rational points of I_j = I~_j / S_j and I_j^0 = (I~_j)_0 / S_j
    (including non-split Galois-conjugate root sets via squarefree H_A, H_1..H_s).
    """
    L = fam.L
    r = fam.r
    q = F.q
    s = fam.s
    D_rad = F.embed_prime_poly(fam.D_rad)
    a_emb = [F.embed_prime_poly(a) for a in fam.a_list]
    b_emb = [F.embed_prime_poly(b) for b in fam.b_list]

    # 1. Exact quotient I_j(F) and I_j^0(F) over (H_A, H_1..H_s)
    D_divs = enumerate_monic_divisors(F, D_rad) if fam.e_rad > 0 else [[1]]
    I_cnt = 0
    I0_cnt = 0
    max_fib_dim = -1
    max_fib0_dim = -1

    # Filter sqfree polynomials coprime to D_rad and a_i
    valid_Hi: List[Dict[int, List[Tuple[List[int], List[int]]]]] = []
    for i in range(s):
        by_deg: Dict[int, List[Tuple[List[int], List[int]]]] = {0: [([1], [])]}
        for d in range(1, j + 1):
            lst_d = []
            for H in sqfree_cache[d]:
                if fam.e_rad > 0 and len(p_gcd(F, H, D_rad)) > 1:
                    continue
                inv_a = p_mod_inv(F, a_emb[i], H)
                if inv_a is None:
                    continue
                # w = -b_i * a_i^{-1} mod H
                _, rem_b = p_divmod(F, b_emb[i], H)
                neg_b = [F.neg_t[c] for c in rem_b]
                _, w_mod_H = p_divmod(F, p_mul(F, neg_b, inv_a), H)
                lst_d.append((H, w_mod_H))
            by_deg[d] = lst_d
        valid_Hi.append(by_deg)

    # Also precompute w_mod_HA for each H_A
    HA_items = []
    for HA in D_divs:
        jA = len(HA) - 1
        if jA > j:
            continue
        if jA == 0:
            HA_items.append((HA, []))
        else:
            inv_a1 = p_mod_inv(F, a_emb[0], HA)
            assert inv_a1 is not None
            _, rem_b1 = p_divmod(F, b_emb[0], HA)
            neg_b1 = [F.neg_t[c] for c in rem_b1]
            _, w_HA = p_divmod(F, p_mul(F, neg_b1, inv_a1), HA)
            HA_items.append((HA, w_HA))

    # Iterate strata (jA, j1, [j2])
    for HA, w_HA in HA_items:
        jA = len(HA) - 1
        jB = j - jA
        if s == 1:
            splits = [(jB,)]
        else:
            splits = [(j1, jB - j1) for j1 in range(jB + 1)]
        for sp in splits:
            if s == 1:
                j1 = sp[0]
                for H1, w1 in valid_Hi[0][j1]:
                    # I_j fiber: deg(HA*H1) = j <= L -> dim_base = j1 (= jB), dim w = L - j, dim v = r - j1
                    dim_w = L - j
                    dim_v = r - j1
                    I_cnt += q ** (dim_w + dim_v)
                    if j1 + dim_w + dim_v > max_fib_dim:
                        max_fib_dim = j1 + dim_w + dim_v

                    # I_j^0 fiber: M = HA * H1^2, deg M = jA + 2*j1
                    H1_sq = p_mul(F, H1, H1)
                    M = p_mul(F, HA, H1_sq) if jA > 0 else H1_sq
                    deg_M = len(M) - 1
                    # w_star = -b_1 * a_1^{-1} mod M (combining HA and H1^2)
                    if j1 == 0:
                        w_star = w_HA
                    else:
                        inv_a1_sq = p_mod_inv(F, a_emb[0], H1_sq)
                        assert inv_a1_sq is not None
                        _, rem_b1_sq = p_divmod(F, b_emb[0], H1_sq)
                        neg_b1_sq = [F.neg_t[c] for c in rem_b1_sq]
                        _, w1_sq = p_divmod(F, p_mul(F, neg_b1_sq, inv_a1_sq), H1_sq)
                        if jA == 0:
                            w_star = w1_sq
                        else:
                            # CRT of w_HA mod HA and w1_sq mod H1_sq
                            inv_HA = p_mod_inv(F, HA, H1_sq)
                            assert inv_HA is not None
                            diff = p_sub(F, w1_sq, w_HA)
                            _, t = p_divmod(F, p_mul(F, diff, inv_HA), H1_sq)
                            w_star = p_add(F, w_HA, p_mul(F, HA, t))
                    if deg_M <= L:
                        f0_dim = L - deg_M
                        I0_cnt += q ** f0_dim
                        if f0_dim > max_fib0_dim:
                            max_fib0_dim = f0_dim
                    else:
                        if len(w_star) <= L:
                            I0_cnt += 1
                            if 0 > max_fib0_dim:
                                max_fib0_dim = 0
            else:
                j1, j2 = sp
                for H1, w1 in valid_Hi[0][j1]:
                    H1_sq = p_mul(F, H1, H1) if j1 > 0 else [1]
                    for H2, w2 in valid_Hi[1][j2]:
                        if j1 > 0 and j2 > 0 and len(p_gcd(F, H1, H2)) > 1:
                            continue
                        # I_j fiber: dim_base = jB, dim w = L - j, dim v = r - jB
                        dim_w = L - j
                        dim_v = r - jB
                        I_cnt += q ** (dim_w + dim_v)
                        if jB + dim_w + dim_v > max_fib_dim:
                            max_fib_dim = jB + dim_w + dim_v

                        # I_j^0 fiber: M = HA * H1^2 * H2^2
                        deg_M = jA + 2 * jB
                        # Quick modular CRT over (HA, H1_sq, H2_sq)
                        mods_w = []
                        if jA > 0:
                            mods_w.append((HA, w_HA))
                        if j1 > 0:
                            inv_a1_sq = p_mod_inv(F, a_emb[0], H1_sq)
                            _, rem_b1_sq = p_divmod(F, b_emb[0], H1_sq)
                            neg_b1_sq = [F.neg_t[c] for c in rem_b1_sq]
                            _, w1_sq = p_divmod(F, p_mul(F, neg_b1_sq, inv_a1_sq), H1_sq)
                            mods_w.append((H1_sq, w1_sq))
                        if j2 > 0:
                            H2_sq = p_mul(F, H2, H2)
                            inv_a2_sq = p_mod_inv(F, a_emb[1], H2_sq)
                            _, rem_b2_sq = p_divmod(F, b_emb[1], H2_sq)
                            neg_b2_sq = [F.neg_t[c] for c in rem_b2_sq]
                            _, w2_sq = p_divmod(F, p_mul(F, neg_b2_sq, inv_a2_sq), H2_sq)
                            mods_w.append((H2_sq, w2_sq))
                        cur_m, cur_w = mods_w[0]
                        for nm, nw in mods_w[1:]:
                            inv_cm = p_mod_inv(F, cur_m, nm)
                            assert inv_cm is not None
                            diff = p_sub(F, nw, cur_w)
                            _, t = p_divmod(F, p_mul(F, diff, inv_cm), nm)
                            cur_w = p_add(F, cur_w, p_mul(F, cur_m, t))
                            cur_m = p_mul(F, cur_m, nm)
                        if deg_M <= L:
                            f0_dim = L - deg_M
                            I0_cnt += q ** f0_dim
                            if f0_dim > max_fib0_dim:
                                max_fib0_dim = f0_dim
                        else:
                            if len(cur_w) <= L:
                                I0_cnt += 1
                                if 0 > max_fib0_dim:
                                    max_fib0_dim = 0

    # 2. Exact ordered split points I~_j(F) and (I~_j)_0(F) over Conf_j(A^1(F))
    Itilde_cnt = 0
    Itilde0_cnt = 0
    if q >= j:
        # Precompute roots of D_rad and a_i in F
        d_roots = {x for x in range(q) if fam.e_rad > 0 and p_eval(F, D_rad, x) == 0}
        a_roots = [
            {x for x in range(q) if p_eval(F, a_emb[i], x) == 0}
            for i in range(s)
        ]
        # Precompute R_i(x) = -b_i(x)/a_i(x) and R_i'(x) = -(b_i/a_i)'(x)
        # Note: (b_i/a_i)' = (b_i' a_i - b_i a_i') / a_i^2
        ap_emb = [p_deriv(F, a_emb[i]) for i in range(s)]
        bp_emb = [p_deriv(F, b_emb[i]) for i in range(s)]
        R_val = [[0] * q for _ in range(s)]
        Rp_val = [[0] * q for _ in range(s)]
        for i in range(s):
            for x in range(q):
                if x in a_roots[i]:
                    continue
                ax = p_eval(F, a_emb[i], x)
                bx = p_eval(F, b_emb[i], x)
                apx = p_eval(F, ap_emb[i], x)
                bpx = p_eval(F, bp_emb[i], x)
                inv_ax = F.inv_t[ax]
                R_val[i][x] = F.neg_t[F.mul_t[bx][inv_ax]]
                # -(b' a - b a') / a^2
                num = F.sub_t[F.mul_t[bpx][ax]][F.mul_t[bx][apx]]
                inv_ax2 = F.mul_t[inv_ax][inv_ax]
                Rp_val[i][x] = F.neg_t[F.mul_t[num][inv_ax2]]

        # Precompute powers x^k for Gaussian matrix in (I~_j)_0
        pows = [[1] * L for _ in range(q)]
        for x in range(q):
            for deg_k in range(1, L):
                pows[x][deg_k] = F.mul_t[pows[x][deg_k - 1]][x]

        # Precompute deriv powers k * x^{k-1}
        dpows = [[0] * L for _ in range(q)]
        p_char = F.p
        for x in range(q):
            for deg_k in range(1, L):
                kp = deg_k % p_char
                if kp:
                    dpows[x][deg_k] = F.mul_t[kp][pows[x][deg_k - 1]]

        # Iterate unordered subsets S subset F of size j (and multiply valid labelings by j!)
        for subset in itertools.combinations(range(q), j):
            # Each x in subset either in d_roots (choice A: i=0) or not (choice i in 0..s-1)
            A_pts = [x for x in subset if x in d_roots]
            B_pts = [x for x in subset if x not in d_roots]
            jA = len(A_pts)
            jB = len(B_pts)
            if s == 1:
                assigns = [(0,) * jB]
            else:
                assigns = list(itertools.product(range(s), repeat=jB))
            for assign in assigns:
                # Check a_i(x) != 0
                ok = True
                for x, i in zip(B_pts, assign):
                    if x in a_roots[i]:
                        ok = False
                        break
                if not ok:
                    continue
                # Ordered points in I~_j: j! choices for ordering subset
                fact_j = math.factorial(j)
                Itilde_cnt += fact_j * (q ** (L - j + r - jB))

                # Build exact Hermite matrix for (I~_j)_0 over F
                mat = []
                rhs = []
                for x in A_pts:
                    mat.append(pows[x][:])
                    rhs.append(R_val[0][x])
                for x, i in zip(B_pts, assign):
                    mat.append(pows[x][:])
                    rhs.append(R_val[i][x])
                    mat.append(dpows[x][:])
                    rhs.append(Rp_val[i][x])
                consistent, nullity = solve_linear_system_mod(F, mat, rhs)
                if consistent:
                    Itilde0_cnt += fact_j * (q ** nullity)

    return Itilde_cnt, Itilde0_cnt, I_cnt, I0_cnt, max_fib_dim, max_fib0_dim


def build_test_families(p: int, L: int) -> List[FamilySpec]:
    """Build stratified test families for (s=1, 2) over F_p at window L."""
    fams: List[FamilySpec] = []
    # 1. Wild (W1): p | n_i and a_i in F_p[T^p] (short-interval T^n + w, n = p * m >= max(L, p))
    n_wild = p * (2 if p == 3 and L <= 3 else (3 if p == 3 else 2 if L <= p else 1))
    while n_wild < max(L, 4):
        n_wild += p
    b_w1 = [0] * n_wild + [1]  # T^{n_wild}
    fams.append(FamilySpec(f"W1_s1_Tn{n_wild}", "W1:p|n,a in Fq[T^p]", p, L, [[1]], [b_w1], [1]))

    # 2. Wild (W2): p | n_i with a_i notin F_p[T^p], e.g. a_1 = T + 1, b_1 = T^{n_w} + 1
    n_w2 = p * 2 if p * 2 >= L + 1 else p * 3
    if n_w2 < L + 1:
        n_w2 += p
    b_w2 = [1] + [0] * (n_w2 - 1) + [1]
    if p_gcd(FiniteField(p, 1), [1, 1], b_w2) == [1]:
        fams.append(FamilySpec(f"W2_s1_a(T+1)_n{n_w2}", "W2:p|n,a notin Fq[T^p]", p, L, [[1, 1]], [b_w2], [1]))
    else:
        b_w2[1] = 1
        fams.append(FamilySpec(f"W2_s1_a(T+1)_n{n_w2}", "W2:p|n,a notin Fq[T^p]", p, L, [[1, 1]], [b_w2], [1]))

    # 3. Frobenius-degenerate (F1_sq): a_1 = 1 in F_p[T^p], p | (n_1 - 1) with n_1 odd (or square disc at L=2)
    n_sq = p + 1
    while n_sq < max(L, 3) or (n_sq % 2 == 0):
        n_sq += p
    b_sq = [0] * n_sq + [1]
    fams.append(FamilySpec(f"F1sq_s1_Tn{n_sq}", "F1:a in Fq[T^p],p|(n-1)odd", p, L, [[1]], [b_sq], [1]))

    # 4. Frobenius-degenerate (F1_gen): a_1 = 1 in F_p[T^p], p nmid n_1(n_1 - 1)
    n_gen = L + 1
    while (n_gen % p == 0) or ((n_gen - 1) % p == 0) or n_gen < 4:
        n_gen += 1
    b_f1g = [0] * n_gen + [1]
    fams.append(FamilySpec(f"F1gen_s1_Tn{n_gen}", "F1:a=1 in Fq[T^p],nonwild", p, L, [[1]], [b_f1g], [1]))

    # 5. Generic non-wild (NW_s1): a_1 = T + 1 notin F_p[T^p], p nmid n_1(n_1 - 1), b_1 = T^{n_nw} + T^2 + 1 (not in F_p[T^p])
    n_nw = L + 2
    while (n_nw % p == 0) or ((n_nw - 1) % p == 0) or n_nw < 4:
        n_nw += 1
    Fp = FiniteField(p, 1)
    a_nw = [1, 1]  # T + 1
    b_nw = [0] * n_nw + [1]
    b_nw[0] = 1
    b_nw[2] = 1
    while p_gcd(Fp, a_nw, b_nw) != [1]:
        b_nw[0] = (b_nw[0] + 1) % p
    fams.append(FamilySpec(f"NW_s1_a(T+1)_n{n_nw}", "NW:a notin Fq[T^p],s=1", p, L, [a_nw], [b_nw], [1]))

    # 6. Case I s=2 non-wild divisor-switching: a_1 = T + 1, a_2 = T + 2 (or T^2 + T + 1), a_1 b_2 - a_2 b_1 = -D
    # Build explicit coprime pair with deg b_1 = n_1 >= L + 1, deg b_2 = n_2 >= L + 1
    a1 = [1, 1]       # T + 1
    a2 = [2, 1]       # T + 2 (note over F_3: T+2 = T-1, coprime to T+1)
    # Choose b_1 monic of degree n_1 >= L + 1, p nmid n_1(n_1-1), coprime to a_1 and D
    n1 = L + 1
    while (n1 % p == 0) or ((n1 - 1) % p == 0) or n1 < 4:
        n1 += 1
    # Want a1*b2 - a2*b1 = -D with D = 1 (or D = T):
    # Pick D = 1 => a2*b1 == 1 mod a1 => b1(-1) = a2(-1)^{-1} = 1^{-1} = 1
    # Take b1 = T^{n1} + c0 so b1(-1) = (-1)^{n1} + c0 == 1 mod p
    c0 = (1 - ((-1) ** n1)) % p
    b1 = [c0] + [0] * (n1 - 1) + [1]
    if b1[0] == 0 and n1 == 4:
        # perturb by (T+1)T^2 so b1(0) != 0 if needed, still gcd(a1,b1)=1 since b1(-1)=1
        pass
    # Solve a1*b2 = a2*b1 - 1
    rhs_b2 = p_sub(Fp, p_mul(Fp, a2, b1), [1])
    b2, rem = p_divmod(Fp, rhs_b2, a1)
    assert rem == []
    assert p_gcd(Fp, a1, b1) == [1] and p_gcd(Fp, a2, b2) == [1]
    fams.append(FamilySpec(f"NW_s2_CaseI_D1_n{n1}", "NW:a notin Fq[T^p],s=2,D=1", p, L, [a1, a2], [b1, b2], [1]))

    # Also Case I s=2 with nontrivial D = T (e_rad = 1): a1 = T+1, a2 = T+2, D = T
    # a2*b1 == T mod (T+1) => b1(-1) = (-1) / 1 = -1 mod p
    c0_D = (-1 - ((-1) ** n1)) % p
    b1_D = [c0_D] + [0] * (n1 - 1) + [1]
    rhs_b2_D = p_sub(Fp, p_mul(Fp, a2, b1_D), [0, 1])
    b2_D, rem_D = p_divmod(Fp, rhs_b2_D, a1)
    assert rem_D == []
    fams.append(FamilySpec(f"NW_s2_CaseI_DT_n{n1}", "NW:a notin Fq[T^p],s=2,D=T", p, L, [a1, a2], [b1_D, b2_D], [0, 1]))

    # 7. Case II s=2 twin shift: f_1 = (T+1)w + b_nw, f_2 = f_1 + 1 (D=1, pairwise coprime)
    b_nw2 = b_nw[:]
    b_nw2[0] = (b_nw2[0] + 1) % p
    if p_gcd(Fp, a_nw, b_nw2) == [1]:
        fams.append(FamilySpec(f"NW_s2_CaseII_h1_n{n_nw}", "NW:a notin Fq[T^p],s=2,CaseII", p, L, [a_nw, a_nw], [b_nw, b_nw2], [1]))

    return fams


# ---------------------------------------------------------------------------
# Section 1B: Bihomogeneous Bezout Embedding Psi^{-1}(0) <-> U Check
# ---------------------------------------------------------------------------

def verify_bihomogeneous_bezout_equivalence(fields: Dict[Tuple[int, int], FiniteField]) -> None:
    print("\n=== [1A] Bihomogeneous Bezout System Psi^{-1}(0) <-> U Verification ===")
    F3 = fields[(3, 1)]
    # Small test: p=3, L=2, s=1, n=3, a1=T+1, b1=T^3+2 => b = 2*3-2 = 4 (coprime to T+1 over F_3)
    fam = FamilySpec("BihomTest", "NW", 3, 2, [[1, 1]], [[2, 0, 0, 1]], [1])
    # Count U(F_3)
    u_cnt = 0
    for w_idx in range(3 ** 2):
        w = int_to_poly(F3, w_idx, 2)
        f1 = eval_family_at_w(F3, fam, w)[0]
        if p_disc(F3, f1) != 0:
            u_cnt += 1
    # Count Psi^{-1}(0) in A^2_w x A^4_{(A0, B0, B1, B2)} (since n=3: A_0 + A_1 T with A_1 = -3 B_2 = 0, deg B <= 2)
    psi_cnt = 0
    for w_idx in range(3 ** 2):
        w = int_to_poly(F3, w_idx, 2)
        f1 = eval_family_at_w(F3, fam, w)[0]
        df1 = p_deriv(F3, f1)
        # Solve A_0 * f1 + (B_0 + B_1 T + B_2 T^2) * df1 = 1 over T^0..T^3
        # Note T^4 coeff: A_1 + 3 B_2 = 0 (since A_1 = (-3 mod 3)*B_2 = 0 identically)
        for aux_idx in range(3 ** 4):
            a0 = aux_idx % 3
            b0 = (aux_idx // 3) % 3
            b1 = (aux_idx // 9) % 3
            b2 = (aux_idx // 27) % 3
            A = p_trim([a0])
            B = p_trim([b0, b1, b2])
            lhs = p_add(F3, p_mul(F3, A, f1), p_mul(F3, B, df1))
            if lhs == [1]:
                psi_cnt += 1
    assert u_cnt == psi_cnt, (u_cnt, psi_cnt)
    print(f"  PASS: p=3, L=2, s=1, n=3 (a_1=T+1): |U(F_3)| = {u_cnt} == |Psi^{{-1}}(0)(F_3)| = {psi_cnt} (b={2*3-2}).", flush=True)

    # Projective boundary w_inf = 0 check for Z_0bar subset P^L_w x P^1_x (f_1(w, w_inf) = a_1 w + w_inf b_1)
    # Along w_inf = 0, double roots occur iff a_1(T) w(T) has a double root (w != 0 in P^{L-1}).
    for label, a1 in [("F1_a1=1", [1]), ("NW_a1=T+1", [1, 1])]:
        L_p = 3
        bnd_pts = 0
        for w_idx in range(1, 3 ** L_p):  # nonzero w in F_3[T]_{<3}
            w = int_to_poly(F3, w_idx, L_p)
            fw = p_mul(F3, a1, w)
            dfw = p_deriv(F3, fw)
            g = p_gcd(F3, fw, dfw) if dfw else fw
            if len(g) > 1:
                bnd_pts += 1
        print(f"  Projective boundary w_inf=0 check (F_3, L=3, {label}): double-root boundary points = {bnd_pts} / {3**L_p - 1} (mod F_3^*: {bnd_pts // 2}).", flush=True)


def run_incidence_probe(fields: Dict[Tuple[int, int], FiniteField]) -> None:
    print("\n=== [1B] Brute-Force Cross-Check: Strata Solver vs Direct Enumeration of Z subset Y x A^1 ===", flush=True)
    F3 = fields[(3, 1)]
    b2_bf, rem_bf = p_divmod(F3, p_sub(F3, p_mul(F3, [2, 1], [2, 0, 0, 1]), [1]), [1, 1])
    assert rem_bf == []
    bf_cases = [
        FamilySpec("BF_W1_L2_n3", "W1", 3, 2, [[1]], [[0, 0, 0, 1]], [1]),
        FamilySpec("BF_NW_L2_n4", "NW", 3, 2, [[1, 1]], [[2, 0, 1, 0, 1]], [1]),
        FamilySpec("BF_s2_L2_D1", "NW_s2", 3, 2, [[1, 1], [2, 1]], [[2, 0, 0, 1], b2_bf], [1]),
    ]
    for fam in bf_cases:
        sq_c = enumerate_squarefree_monics_by_deg(F3, fam.L)
        for j in range(1, fam.L + 1):
            bf_it, bf_it0, bf_iq, bf_iq0, hist = brute_force_incidence_counts(F3, fam, j)
            st_it, st_it0, st_iq, st_iq0, _, _ = exact_incidence_counts_via_strata(F3, fam, j, sq_c)
            assert (bf_it, bf_it0, bf_iq, bf_iq0) == (st_it, st_it0, st_iq, st_iq0), (
                fam.name, j, (bf_it, bf_it0, bf_iq, bf_iq0), (st_it, st_it0, st_iq, st_iq0)
            )
            print(
                f"  BF PASS {fam.name:14s} j={j}: |I~_j|={bf_it:5d}, |(I~_j)_0|={bf_it0:3d}, "
                f"|I_j|={bf_iq:5d}, |I_j^0|={bf_iq0:3d}, v-fibers={dict(sorted(hist.items()))}",
                flush=True,
            )

    print("\n=== [2] Incidence Variety Dimension Jumps, Gysin Ratio, and Fiber Uniformity (L=2,3,4; q=3,5,7) ===", flush=True)
    # Also test fiber uniformity |(I~_j)_v(F_5)| at L=3,4 across NW and F1 families!
    print("  [2A] Exact Dimension & Gysin Ratio Table over F_q and F_{q^2} (and F_{3^3} for L=3):", flush=True)
    print(
        f"  {'p':>2} {'L':>2} {'s':>2} {'r':>2} {'j':>2} {'2j<=L':>5} {'FamName':24s} "
        f"{'Stratum':26s} {'|I_j(Fq)|':>10} {'|I_j^0(Fq)|':>11} {'Ratio_k1':>10} "
        f"{'Ratio_k2':>10} {'algI':>4} {'L+r-j':>5} {'dim~I0':>6} {'L-j':>4}"
    )

    for p in (3, 5, 7):
        F1 = fields[(p, 1)]
        F2 = fields[(p, 2)]
        for L in (2, 3, 4):
            sq1 = enumerate_squarefree_monics_by_deg(F1, L)
            # For F_{p^2}, only enumerate up to L when p^2 <= 25 (or L<=3 for p=7)
            do_k2 = (p == 3) or (p == 5 and L <= 3) or (p == 7 and L <= 2)
            if do_k2:
                sq2 = enumerate_squarefree_monics_by_deg(F2, L)
            else:
                sq2 = {}
            fams = build_test_families(p, L)
            for fam in fams:
                r = fam.r
                for j in range(1, L + 1):
                    it1, it01, iq1, iq01, mfd1, mfd01 = exact_incidence_counts_via_strata(F1, fam, j, sq1)
                    exp_I = L + r - j
                    exp_I0 = L - j
                    alg_I = mfd1
                    assert alg_I <= exp_I, (fam.name, j, alg_I, exp_I)
                    ratio1 = (iq1 / ((p ** r) * iq01)) if iq01 > 0 else float("inf")
                    if do_k2:
                        it2, it02, iq2, iq02, mfd2, mfd02 = exact_incidence_counts_via_strata(F2, fam, j, sq2)
                        ratio2 = (iq2 / (((p ** 2) ** r) * iq02)) if iq02 > 0 else float("inf")
                        dim_I0 = math.log(iq02 / iq01, p) if (iq01 > 0 and iq02 > 0) else (-99.0 if iq02 == 0 else math.log(iq02, p) / 2.0)
                    else:
                        iq2 = iq02 = 0
                        ratio2 = float("nan")
                        dim_I0 = math.log(iq01, p) if iq01 > 0 else -99.0
                    flag_2j = "YES" if 2 * j <= L else "NO"
                    r1_str = f"{ratio1:10.4f}" if iq01 > 0 else "   INF(0!)"
                    r2_str = (f"{ratio2:10.4f}" if iq02 > 0 else "   INF(0!)") if do_k2 else "       N/A"
                    d0_str = f"{dim_I0:6.2f}" if dim_I0 > -50 else " empty"
                    print(
                        f"  {p:2d} {L:2d} {fam.s:2d} {r:2d} {j:2d} {flag_2j:>5s} {fam.name:24s} "
                        f"{fam.stratum:26s} {iq1:10,d} {iq01:11,d} {r1_str} {r2_str} "
                        f"{alg_I:4d} {exp_I:5d} {d0_str} {exp_I0:4d}"
                    )

    # [2B] Detailed Fiber Uniformity Check across v in V(F_p) when 2j > L for NW a_i notin F_p[T^p]
    print("\n  [2B] Fiber Uniformity |(I~_j)_v(F_5)| across v in V(F_5) for NW a_i notin F_5[T^5] vs a_1=1:", flush=True)
    F5 = fields[(5, 1)]
    for fam in [
        FamilySpec("F1_L3_n4_a1", "F1", 5, 3, [[1]], [[0, 0, 0, 0, 1]], [1]),
        FamilySpec("NW_L3_n4_aT+1", "NW", 5, 3, [[1, 1]], [[1, 0, 1, 0, 1]], [1]),
        FamilySpec("NW_L4_n6_aT+1", "NW", 5, 4, [[1, 1]], [[1, 0, 1, 0, 0, 0, 1]], [1]),
    ]:
        L = fam.L
        r = fam.r
        a1 = fam.a_list[0]
        b1 = fam.b_list[0]
        j = L // 2 + 1  # First j breaking 2j <= L!
        v_limit = min(5 ** r, 625)
        w_polys = [int_to_poly(F5, idx, L) for idx in range(5 ** L)]
        counts_by_v = []
        for v_idx in range(v_limit):
            idx = 0 if v_idx == 0 else ((v_idx * 97) % (5 ** r))
            v = int_to_poly(F5, idx, r)
            cnt_v = 0
            for w in w_polys:
                f1 = p_add(F5, p_mul(F5, a1, w), b1)
                g1 = p_add(F5, p_deriv(F5, f1), p_mul(F5, a1, v))
                z_pts = [x for x in range(5) if p_eval(F5, f1, x) == 0 and p_eval(F5, g1, x) == 0]
                if len(z_pts) >= j:
                    cnt_v += math.perm(len(z_pts), j)
            counts_by_v.append((idx, cnt_v))
        vals = [c for _, c in counts_by_v]
        v0_cnt = counts_by_v[0][1]
        print(
            f"    {fam.name:16s} (L={L}, r={r}, j={j}, 2j={2*j}>L): "
            f"|I~_j,0|={v0_cnt}, min_v={min(vals)}, max_v={max(vals)}, distinct_counts={sorted(set(vals))[:12]}",
            flush=True,
        )

    # [2C] k=1,2,3 (F_3, F_9, F_27) Asymptotic Dimension Check on I_j^0 at j = floor(L/2) + 1
    print("\n  [2C] Exact k=1,2,3 (F_3, F_9, F_27) Zero-Section Dimension Check at j = floor(L/2) + 1:", flush=True)
    F3_1, F3_2, F3_3 = fields[(3, 1)], fields[(3, 2)], fields[(3, 3)]
    sq3_1 = enumerate_squarefree_monics_by_deg(F3_1, 3)
    sq3_2 = enumerate_squarefree_monics_by_deg(F3_2, 3)
    sq3_3 = enumerate_squarefree_monics_by_deg(F3_3, 3)
    for L in (3, 4):
        j_test = L // 2 + 1
        for fam in build_test_families(3, L):
            if not fam.name.startswith(("W1", "NW_s1", "NW_s2_CaseI_D1", "NW_s2_CaseII")):
                continue
            if fam.s == 2 and L == 4:
                continue
            _, _, iq1, iq01, _, _ = exact_incidence_counts_via_strata(F3_1, fam, j_test, sq3_1)
            _, _, iq2, iq02, _, _ = exact_incidence_counts_via_strata(F3_2, fam, j_test, sq3_2)
            _, _, iq3, iq03, _, _ = exact_incidence_counts_via_strata(F3_3, fam, j_test, sq3_3)
            d_est = math.log(iq03 / iq02, 3) if (iq02 > 0 and iq03 > 0) else -1.0
            print(
                f"    L={L} j={j_test} {fam.name:22s}: |I_j^0(F3,9,27)|={[iq01, iq02, iq03]}, "
                f"log3(k3/k2)={d_est:.3f} vs L-j={L-j_test} (Ratio_k3={iq3/((27**fam.r)*iq03):.4f})",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Section 3: Exact Kummer Sum S_k(U, L), Frobenius Euler Weights, Pade L-func
# ---------------------------------------------------------------------------

def pade_solve_L_function(S_seq: List[int], q: int, max_deg_total: int) -> Optional[Tuple[List[int], List[int], List[complex]]]:
    """
    Exact rational Pade identification of L(T) = exp(sum_{k>=1} S_k T^k / k) = P_num(T) / P_den(T).
    Returns (P_num, P_den, inv_roots_with_weights) if unique clean Weil fit found.
    Wait: for L=2: L = P_3 / P_2; for L=3: L = P_3 * P_5 / (P_4 * P_6).
    Here we just find minimal-degree rational P(T)/Q(T) matching S_1..S_K with integer coefficients.
    """
    K = len(S_seq)
    # Compute power series c_0..c_K of L(T) = exp(sum S_k T^k / k) using exact Fraction
    c = [Fraction(0)] * (K + 1)
    c[0] = Fraction(1)
    for m in range(1, K + 1):
        acc = Fraction(0)
        for j in range(1, m + 1):
            acc += Fraction(S_seq[j - 1]) * c[m - j]
        c[m] = acc / m

    # Search small total degree d_num + d_den <= K - 1 so there is at least 1 verification term!
    for tot in range(0, min(K, max_deg_total + 1)):
        for d_den in range(tot + 1):
            d_num = tot - d_den
            if d_num + d_den >= K:
                continue
            # Solve sum_{j=0}^{d_den} q_j c_{m - j} = 0 for m = d_num + 1 .. K (with q_0 = 1)
            rows = K - d_num
            if d_den == 0:
                if all(c[m] == 0 for m in range(d_num + 1, K + 1)):
                    p_coeffs = [int(c[m]) for m in range(d_num + 1) if c[m].denominator == 1]
                    if len(p_coeffs) == d_num + 1:
                        return p_coeffs, [1], []
                continue
            # Build exact Fraction linear system for q_1..q_{d_den}
            M = []
            for m in range(d_num + 1, K + 1):
                row = [c[m - j] for j in range(1, d_den + 1)] + [-c[m]]
                M.append(row)
            # Gaussian elimination over Fraction
            nr, nc = len(M), d_den
            r_idx = 0
            for col in range(nc):
                piv = -1
                for rr in range(r_idx, nr):
                    if M[rr][col] != 0:
                        piv = rr
                        break
                if piv == -1:
                    continue
                M[r_idx], M[piv] = M[piv], M[r_idx]
                invp = 1 / M[r_idx][col]
                for cc in range(col, nc + 1):
                    M[r_idx][cc] *= invp
                for rr in range(nr):
                    if rr != r_idx and M[rr][col] != 0:
                        fac = M[rr][col]
                        for cc in range(col, nc + 1):
                            M[rr][cc] -= fac * M[r_idx][cc]
                r_idx += 1
            if r_idx < nc:
                continue
            ok = all(M[rr][nc] == 0 for rr in range(r_idx, nr))
            if not ok:
                continue
            q_frac = [Fraction(1)] + [M[rr][nc] for rr in range(nc)]
            if not all(x.denominator == 1 for x in q_frac):
                continue
            # Compute p_frac
            p_frac = []
            for m in range(d_num + 1):
                val = sum(q_frac[j] * c[m - j] for j in range(min(m, d_den) + 1))
                p_frac.append(val)
            if not all(x.denominator == 1 for x in p_frac):
                continue
            return [int(x) for x in p_frac], [int(x) for x in q_frac], []
    return None


def compute_kummer_sum_exact(F: FiniteField, fam: FamilySpec) -> Tuple[int, int]:
    """
    Compute exact S = sum_{w in U(F)} prod_{i=1}^s mu(f_i(w)) and #U(F).
    Uses Pellet-Stickelberger: mu(f_i) = (-1)^{n_i} chi(Disc_T(f_i)) and checks gcd(f_1, D_rad) = 1.
    Optimized incremental polynomial construction in the inner w_0 loop.
    """
    L = fam.L
    q = F.q
    a_emb = [F.embed_prime_poly(a) for a in fam.a_list]
    b_emb = [F.embed_prime_poly(b) for b in fam.b_list]
    D_rad = F.embed_prime_poly(fam.D_rad)
    has_D = fam.e_rad > 0
    s = fam.s
    sign_prod = -1 if (sum(fam.n_list) & 1) else 1
    chi_t = F.chi_t
    mul_t = F.mul_t
    add_t = F.add_t

    n1 = fam.n_list[0]
    a1_padded = a_emb[0] + [0] * (n1 + 1 - len(a_emb[0]))
    b1_padded = b_emb[0] + [0] * (n1 + 1 - len(b_emb[0]))
    if s == 2:
        n2 = fam.n_list[1]
        a2_padded = a_emb[1] + [0] * (n2 + 1 - len(a_emb[1]))
        b2_padded = b_emb[1] + [0] * (n2 + 1 - len(b_emb[1]))

    u_cnt = 0
    s_sum = 0
    # Split w = w_0 + T * w_hi, iterate w_hi in 0..q^{L-1}-1, then w_0 in 0..q-1
    hi_total = q ** (L - 1)
    for hi_idx in range(hi_total):
        w_hi = int_to_poly(F, hi_idx, L - 1, monic=False)
        w_shifted = [0] + w_hi if w_hi else []
        base_f1 = p_add(F, p_mul(F, a_emb[0], w_shifted), b_emb[0])
        base_f1 = base_f1 + [0] * (n1 + 1 - len(base_f1))
        if s == 2:
            base_f2 = p_add(F, p_mul(F, a_emb[1], w_shifted), b_emb[1])
            base_f2 = base_f2 + [0] * (n2 + 1 - len(base_f2))

        for w0 in range(q):
            if w0 == 0:
                f1 = base_f1[:]
            else:
                row_w0 = mul_t[w0]
                f1 = [add_t[base_f1[t]][row_w0[a1_padded[t]]] for t in range(n1 + 1)]
            if has_D and len(p_gcd(F, f1, D_rad)) > 1:
                continue
            d1 = p_disc(F, f1)
            if d1 == 0:
                continue
            if s == 1:
                u_cnt += 1
                s_sum += sign_prod * chi_t[d1]
            else:
                if w0 == 0:
                    f2 = base_f2[:]
                else:
                    row_w0 = mul_t[w0]
                    f2 = [add_t[base_f2[t]][row_w0[a2_padded[t]]] for t in range(n2 + 1)]
                d2 = p_disc(F, f2)
                if d2 == 0:
                    continue
                u_cnt += 1
                s_sum += sign_prod * chi_t[mul_t[d1][d2]]
    return s_sum, u_cnt


def run_frobenius_weight_probe(fields: Dict[Tuple[int, int], FiniteField]) -> None:
    print("\n=== [3] True Kummer Sum S_k(U, L) & Frobenius Euler Weights (L=2,3,4; q=3,5,7) ===", flush=True)
    print(
        f"  {'p':>2} {'L':>2} {'s':>2} {'FamName':24s} {'Stratum':26s} "
        f"{'S_1..S_K':34s} {'|S|/q^(L/2)':>12} {'|S|/q^(2L/3)':>13} {'|S|/q^(3L/4)':>13} {'Verdict/Pade':26s}",
        flush=True,
    )

    for p in (3, 5, 7):
        for L in (2, 3, 4):
            if p == 3:
                max_k = 4 if L == 2 else (3 if L == 3 else 2)
            elif p == 5:
                max_k = 3 if L == 2 else (2 if L == 3 else 1)
            else:
                max_k = 2 if L == 2 else (1 if L == 3 else 1)

            fams = build_test_families(p, L)
            for fam in fams:
                k_lim = max_k
                # Run extended k on representative strata without excessive runtime
                if p == 5 and L == 4 and fam.name.startswith(("F1gen", "NW_s1", "NW_s2_CaseI_D1")):
                    k_lim = 2
                if p == 7 and L == 3 and fam.name.startswith(("W1", "F1sq", "F1gen", "NW_s1", "NW_s2_CaseI_D1")):
                    k_lim = 2
                S_list = []
                U_list = []
                for k in range(1, k_lim + 1):
                    F = fields[(p, k)]
                    sk, uk = compute_kummer_sum_exact(F, fam)
                    S_list.append(sk)
                    U_list.append(uk)
                if p == 3 and L == 4 and fam.name.startswith(("F1gen", "NW_s1", "NW_s2_CaseI_D1")):
                    F = fields[(3, 3)]
                    sk, uk = compute_kummer_sum_exact(F, fam)
                    S_list.append(sk)
                    U_list.append(uk)
                if p == 3 and L == 3 and fam.name.startswith(("NW_s1", "NW_s2_CaseI_D1", "NW_s2_CaseI_DT")):
                    F = fields[(3, 4)]
                    sk, uk = compute_kummer_sum_exact(F, fam)
                    S_list.append(sk)
                    U_list.append(uk)

                k_last = len(S_list)
                last_half = abs(S_list[-1]) / (p ** (k_last * L / 2.0))
                last_23 = abs(S_list[-1]) / (p ** (k_last * 2.0 * L / 3.0))
                last_34 = abs(S_list[-1]) / (p ** (k_last * 3.0 * L / 4.0))

                if all(v == 0 for v in S_list):
                    verdict = "ACYCLIC (S_k=0)"
                else:
                    pade = pade_solve_L_function(S_list, p, max_deg_total=len(S_list) - 1)
                    if pade is not None:
                        pn, qd, _ = pade
                        verdict = f"L={pn}/{qd}"
                    else:
                        eff = math.log(max(1, abs(S_list[-1])), p) / (k_last * L)
                        verdict = f"eff_wt~{eff:.3f}*L"

                s_str = ",".join(str(v) for v in S_list)
                if len(s_str) > 34:
                    s_str = s_str[:31] + "..."
                print(
                    f"  {p:2d} {L:2d} {fam.s:2d} {fam.name:24s} {fam.stratum:26s} "
                    f"{s_str:34s} {last_half:12.4f} {last_23:13.4f} {last_34:13.4f} {verdict:26s}",
                    flush=True,
                )

    print("\n  [3B] Frobenius-Degenerate a_1=1 (in F_q[T^p]) Non-Wild Weight Anomaly (F_3 L=3 & F_5 L=4):", flush=True)
    for n in (4, 5, 6, 7, 8):
        fam = FamilySpec(f"F3_Tn{n}", "F1", 3, 3, [[1]], [[0] * n + [1]], [1])
        S = [compute_kummer_sum_exact(fields[(3, k)], fam)[0] for k in (1, 2, 3)]
        print(f"    F_3 L=3 a_1=1 T^{n}+w: S_1..S_3={S} (|S_3|/3^(2*3)={abs(S[2])/729:.4f})", flush=True)
    for n in (5, 6, 7, 8, 9):
        fam = FamilySpec(f"F5_Tn{n}", "F1", 5, 4, [[1]], [[0] * n + [1]], [1])
        s1, u1 = compute_kummer_sum_exact(fields[(5, 1)], fam)
        print(f"    F_5 L=4 a_1=1 T^{n}+w: S_1={s1:4d}, #U={u1:3d}", flush=True)


def run_stratified_l1_l2_fiber_audit(fields: Dict[Tuple[int, int], FiniteField]) -> None:
    """
    Stratified exact L_1 and L_2 (Parseval) fiber norms over ALL (B, Q) divisor-switching fibers
    and ALL short-interval fibers of M_n, split by:
      - wild p | n_i or p | (n_i - 1)
      - a_i in F_q[T^p] (Frobenius-degenerate)
      - generic non-wild a_i notin F_q[T^p]
    """
    print("\n=== [4] Stratified L1 / L2 (Parseval) Fiber Audit across M_n ===", flush=True)
    for p, n, L, D_coeffs in [(3, 5, 2, [1]), (3, 6, 3, [1]), (5, 5, 2, [1]), (5, 5, 3, [1])]:
        F = fields[(p, 1)]
        # Short-interval fibers: fix top n - L coeffs, vary bottom L coeffs (a_1 = 1 in F_p[T^p])
        n_fib_si = p ** (n - L)
        si_sums = []
        for top_idx in range(n_fib_si):
            # top coeffs at T^L .. T^{n-1}
            top_vec = int_to_poly(F, top_idx, n - L, monic=True)
            b1 = [0] * L + top_vec
            fam = FamilySpec("SI", "F1", p, L, [[1]], [b1], [1])
            s1, _ = compute_kummer_sum_exact(F, fam)
            si_sums.append(s1)
        l1_si = sum(abs(x) for x in si_sums)
        l2_si = math.sqrt(sum(x * x for x in si_sums))
        max_si = max(abs(x) for x in si_sums)
        print(
            f"  SI (p={p}, n={n}, L={L}, a_1=1 in F_p[T^p]): #fib={n_fib_si:3d}, "
            f"sum_S={sum(si_sums):4d}, L1={l1_si:5d}, L2={l2_si:7.2f}, max|S|={max_si:3d}, "
            f"sigma_L1={1.0 - math.log(max(1, l1_si), p)/n:.4f}"
        )

        # Grid-1 AP fibers: C = Q w + b_1, deg Q = k = n - L, deg B = 0 (or k = n - L - 1, B monic deg 1)
        # Take k = n - L (so C in M_n, Q in M_k coprime to D=1, a_1 = Q, n_1 = n)
        # Wait: in Grid 1, L = j - k, n_1 = j. Here take j = n, k = n - L => L = n - (n - L) = L!
        k_ap = n - L
        q_ap_cnt = p ** k_ap
        ap_deg_sums = {"a_in_FpTp": [], "a_notin_FpTp": []}
        for q_idx in range(q_ap_cnt):
            Q = int_to_poly(F, q_idx, k_ap, monic=True)
            # Check if Q in F_p[T^p]: all coeffs at indices not divisible by p are 0
            in_fp_tp = all(Q[idx] == 0 for idx in range(len(Q)) if idx % p != 0)
            # Fix residue b_1 = T^n + u (with u != 0 mod Q, here B=1, D=1 => u=1 => f_1 = Q w + T^n + ...)
            # Specifically enumerate all r in F_p[T]_{<k_ap} coprime to Q: f_1 = Q*(T^L + w) + r
            # Actually C = u + Q*(T^L + w), u in F_p[T]_{<k_ap} with (u, Q)=1
            for u_idx in range(q_ap_cnt):
                u = int_to_poly(F, u_idx, k_ap, monic=False)
                if p_gcd(F, u, Q) != [1]:
                    continue
                # f_1(w) = Q*w + (Q*T^L + u)
                b1 = p_add(F, [0] * L + Q, u)
                fam = FamilySpec("AP", "AP", p, L, [Q], [b1], [1])
                s1, _ = compute_kummer_sum_exact(F, fam)
                key = "a_in_FpTp" if in_fp_tp else "a_notin_FpTp"
                ap_deg_sums[key].append(s1)
        for key, vals in ap_deg_sums.items():
            if not vals:
                continue
            l1 = sum(abs(x) for x in vals)
            l2 = math.sqrt(sum(x * x for x in vals))
            mx = max(abs(x) for x in vals)
            mean_abs = l1 / len(vals)
            print(
                f"  AP (p={p}, n={n}, L={L}, k={k_ap}, {key:12s}): #fib={len(vals):4d}, "
                f"L1={l1:5d}, L2={l2:7.2f}, mean|S|={mean_abs:5.2f}, max|S|={mx:3d}, max/p^(L/2)={mx/(p**(L/2)):.3f}"
            )


def main() -> None:
    t0 = time.time()
    fields = run_section0_self_checks()
    verify_bihomogeneous_bezout_equivalence(fields)
    run_incidence_probe(fields)
    run_frobenius_weight_probe(fields)
    run_stratified_l1_l2_fiber_audit(fields)
    print(f"\nExp 3 completed cleanly in {time.time() - t0:.2f}s (EXIT=0).")


if __name__ == "__main__":
    main()
