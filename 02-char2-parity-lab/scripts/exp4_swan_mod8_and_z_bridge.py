#!/usr/bin/env python3
"""
exp4_swan_mod8_and_z_bridge.py
Author: nap

Experiment 4: Swan's Discriminant mod 8 Theorem in F_2[T], the algebraic
formula Disc(A~(T^2) + T B~(T^2)) mod 8, and the carry-free Z <-> F_2[T]
Goldbach & Friedlander-Iwaniec (a^2 + b^4) structural bridge.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict


def poly_deg(f: int) -> int:
    return f.bit_length() - 1


def poly_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        b >>= 1
    return res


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


def frobenius_split(f: int) -> tuple[int, int]:
    A = 0
    B = 0
    bit = 0
    while f:
        if f & 1:
            A |= (1 << bit)
        if f & 2:
            B |= (1 << bit)
        f >>= 2
        bit += 1
    return A, B


def build_mu_lam(max_deg: int) -> tuple[list[int], list[int]]:
    N = 1 << (max_deg + 1)
    is_irred = [True] * N
    is_irred[0] = False
    is_irred[1] = False
    for d in range(1, max_deg // 2 + 1):
        for p in range(1 << d, 1 << (d + 1)):
            if not is_irred[p]:
                continue
            for q in range(p, 1 << (max_deg - d + 1)):
                prod = poly_mul(p, q)
                if prod < N:
                    is_irred[prod] = False
    primes = [p for p in range(2, N) if is_irred[p]]
    lam = [0] * N
    mu = [0] * N
    mu[1] = 1
    for p in primes:
        dp = poly_deg(p)
        pk = p
        while poly_deg(pk) <= max_deg:
            lam[pk] = dp
            pk = poly_mul(pk, p)
        for m in range((1 << (max_deg - dp + 1)) - 1, 0, -1):
            if mu[m] != 0:
                pm = poly_mul(m, p)
                if pm < N:
                    mu[pm] = -mu[m]
    return mu, lam


def bareiss_det_int(mat: list[list[int]]) -> int:
    """Exact Bareiss fraction-free determinant of an integer matrix."""
    n = len(mat)
    if n == 0:
        return 1
    M = [row[:] for row in mat]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            swap_r = -1
            for r in range(k + 1, n):
                if M[r][k] != 0:
                    swap_r = r
                    break
            if swap_r == -1:
                return 0
            M[k], M[swap_r] = M[swap_r], M[k]
            sign = -sign
        piv = M[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
            M[i][k] = 0
        prev = piv
    return sign * M[n - 1][n - 1]


def disc_int_lift(coeffs_asc: list[int]) -> int:
    """Exact Disc(f_tilde) over Z for monic f_tilde = sum c_k T^k (c_d = 1)."""
    d = len(coeffs_asc) - 1
    assert coeffs_asc[d] == 1
    if d <= 1:
        return 1
    # f'(T) = sum_{k=1}^d k c_k T^{k-1} of degree d-1
    f_desc = coeffs_asc[::-1]  # length d+1
    fp_desc = [(d - i) * f_desc[i] for i in range(d)]  # length d
    sz = 2 * d - 1
    mat = [[0] * sz for _ in range(sz)]
    # d-1 rows of f
    for r in range(d - 1):
        for j, val in enumerate(f_desc):
            mat[r][r + j] = val
    # d rows of f'
    for r in range(d):
        for j, val in enumerate(fp_desc):
            mat[(d - 1) + r][r + j] = val
    res = bareiss_det_int(mat)
    # Note: Res(f, f') = lc(f)^{d-1} * (-1)^{d(d-1)/2} * Disc(f)
    if ((d * (d - 1)) // 2) & 1:
        return -res
    return res


def poly_bits_asc(f: int) -> list[int]:
    d = poly_deg(f)
    return [(f >> k) & 1 for k in range(d + 1)]


def main() -> None:
    t0 = time.time()
    MAX_DEG = 12
    mu, lam = build_mu_lam(MAX_DEG)
    print(f"Tables built in {time.time() - t0:.2f}s")

    # ------------------------------------------------------------------------
    # [4A] Exact Verification of Swan's Discriminant mod 8 Theorem (deg <= 8)
    # ------------------------------------------------------------------------
    print("\n=== [4A] Exact Verification of Swan's Theorem: (-1)^d * mu(f) = (Disc(f_tilde) / 2) ===")
    checked = 0
    mismatches = 0
    disc_mod8_counts = Counter()
    for d in range(2, 9):
        sgn_d = -1 if (d & 1) else 1
        for f in range(1 << d, 1 << (d + 1)):
            if mu[f] == 0:
                continue
            disc = disc_int_lift(poly_bits_asc(f))
            m8 = disc % 8
            disc_mod8_counts[(d, m8, mu[f])] += 1
            kronecker_2 = 1 if m8 in (1, 7) else (-1 if m8 in (3, 5) else 0)
            checked += 1
            if kronecker_2 != sgn_d * mu[f]:
                mismatches += 1
                print(f"  MISMATCH at deg={d} f={bin(f)}: Disc={disc} (mod 8={m8}) vs (-1)^d*mu={sgn_d*mu[f]}")
    print(f"Verified Swan mod-8 law across ALL {checked} squarefree monic polys (deg 2..8): {mismatches} mismatches!")
    # Show mod 8 residues encountered
    r_set = sorted({m8 for (_, m8, _) in disc_mod8_counts})
    print(f"Observed Disc(f_tilde) mod 8 residues for squarefree 0/1 lifts: {r_set}")

    # ------------------------------------------------------------------------
    # [4B] What IS Disc(A~(T^2) + T B~(T^2)) mod 8?
    # Note: Disc(f_tilde) is congruent mod 8 to something computable from A~, B~!
    # Remember Res(A~ + T*..., B~) over Z! Let's compute Res_Z(A~, B~) AND test Swan's
    # exact parity formula: Swan (1962) Theorem 2 says for trinomials/etc,
    # Wait: for general f_tilde(T) = A_tilde(T^2) + T B_tilde(T^2) mod 2,
    # Notice f'(T) mod 2 = B(T^2), so Res(f_tilde, f'_tilde) mod 8 is close to Res(A~, B~)^2!
    # Wait: Res(A, B)^2 is +-1 mod 8? NO: for any odd integer R = Res(A_tilde, B_tilde),
    # R^2 ≡ 1 (mod 8)!! Wait so the mod-8 residue DOES NOT come from Res(A, B)^2 alone,
    # it comes from the 2-adic cross-terms 2*T*A'(T^2) + 2*T^2*B'(T^2) dividing by 2 inside Subresultant!
    # Let's probe the exact relation between Disc(f_tilde) mod 8 and (A_tilde, B_tilde) mod 4!
    # ------------------------------------------------------------------------
    print("\n=== [4B] Probing 2-adic Disc(A_tilde(T^2) + T B_tilde(T^2)) mod 8 vs Res(A, B) ===")
    # Check small degrees d = 3, 4, 5, 6: compare Disc(f_tilde) mod 8 with Res_Z(A_tilde, B_tilde)
    def res_z(a_asc: list[int], b_asc: list[int]) -> int:
        # Trim trailing zeros
        a = a_asc[:]
        b = b_asc[:]
        while len(a) > 1 and a[-1] == 0:
            a.pop()
        while len(b) > 1 and b[-1] == 0:
            b.pop()
        da, db = len(a) - 1, len(b) - 1
        if da == 0:
            return (a[0] ** db) if db > 0 else 1
        if db == 0:
            return (b[0] ** da) if da > 0 else 1
        sz = da + db
        mat = [[0] * sz for _ in range(sz)]
        ad, bd = a[::-1], b[::-1]
        for r in range(db):
            for j, v in enumerate(ad):
                mat[r][r + j] = v
        for r in range(da):
            for j, v in enumerate(bd):
                mat[db + r][r + j] = v
        return bareiss_det_int(mat)

    rz_hist = Counter()
    for d in range(3, 7):
        for f in range(1 << d, 1 << (d + 1)):
            if mu[f] == 0:
                continue
            A, B = frobenius_split(f)
            disc = disc_int_lift(poly_bits_asc(f))
            rz = res_z(poly_bits_asc(A), poly_bits_asc(B))
            # Check what (disc - rz^2) / 4 mod 2 depends on!
            # Note: since gcd_F2(A, B) = 1, rz is ODD, so rz^2 ≡ 1 (mod 8) ALWAYS!
            assert (rz * rz) % 8 == 1
            bit4 = ((disc - 1) // 4) & 1  # 0 iff Disc≡1 mod 8 (mu=+1), 1 iff Disc≡5 mod 8 (mu=-1)
            rz_hist[(d, rz % 4, bit4)] += 1
    print("  Count of (deg f, Res_Z(A,B) mod 4, mu==-1?) for deg 3..6:")
    for k, v in sorted(rz_hist.items()):
        print(f"    deg={k[0]}, Res(A,B)%4={k[1]}, bit4={k[2]}: {v}")

    # Test ALSO: what if we lift f to Z via f(2), i.e., integer binary evaluation!
    # Check carry-free binary sums in Z vs F_2[T] Goldbach!
    print("\n=== [4C] Carry-Free Binary Slice Z <-> F_2[T] Prime Density & Goldbach ===")
    # Sieve integer primes up to 2^13 = 8192!
    LIM = 1 << 13
    is_int_prime = [True] * LIM
    is_int_prime[0] = is_int_prime[1] = False
    for p in range(2, int(LIM ** 0.5) + 1):
        if is_int_prime[p]:
            for m in range(p * p, LIM, p):
                is_int_prime[m] = False

    # Compare integer primality of f(2) across F_2[T] primes vs composites (deg n = 10, 11, 12)
    for n in [10, 11, 12]:
        f2_primes_count = 0
        f2_p_and_zp = 0
        f2_c_and_zp = 0
        f2_c_count = 0
        for f in range(1 << n, 1 << (n + 1)):
            if (f & 1) == 0:
                continue
            zp = is_int_prime[f]
            if lam[f] == n:
                f2_primes_count += 1
                if zp:
                    f2_p_and_zp += 1
            else:
                f2_c_count += 1
                if zp:
                    f2_c_and_zp += 1
        print(f"  deg={n}: P(f(2) Z-prime | f F_2[T]-prime) = {f2_p_and_zp}/{f2_primes_count} ({f2_p_and_zp/f2_primes_count:.4f}) "
              f"vs (f odd F_2[T]-comp) = {f2_c_and_zp}/{f2_c_count} ({f2_c_and_zp/f2_c_count:.4f})")

    # Carry-free Z Goldbach count vs full Z Goldbach count for target N = 2^n + ... (T(T+1) | N in F_2[T])!
    n = 12
    print(f"\n  Carry-Free Goldbach vs Full Z Goldbach for 12-bit odd-free even N = (T^2+T)*Q(2):")
    for tname, N_poly in [
        ("N = (T^2+T)(T^10+T^7+T+1) = 4550", poly_mul(0b110, 0b10010000011)),
        ("N = (T^2+T)(T^10+T^3+1)   = 6198", poly_mul(0b110, 0b10000001001)),
        ("N = (T^2+T)^2*(T^4+T+1)^2 = 4356", poly_mul(0b10100, 0b100000101)),
    ]:
        z_pairs = 0
        cf_pairs = 0
        f2_and_z_pairs = 0
        for p in range(3, N_poly // 2 + 1, 2):
            q = N_poly - p
            if is_int_prime[p] and is_int_prime[q]:
                z_pairs += 1
                if (p & q) == 0:  # CARRY-FREE: p ^ q == p + q == N_poly!
                    cf_pairs += 1
                    if lam[p] == poly_deg(p) and lam[q] == poly_deg(q):
                        f2_and_z_pairs += 1
        print(f"    {tname}: total Z-Goldbach={z_pairs}, carry-free Z-Goldbach={cf_pairs}, "
              f"simultaneous (F_2[T] & Z)-prime={f2_and_z_pairs}")


if __name__ == "__main__":
    main()
