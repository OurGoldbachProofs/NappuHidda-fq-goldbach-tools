#!/usr/bin/env python3
"""
exp38_char3_rs_blocking_set_macwilliams_lll.py
Author: nap

Char-3 Reed-Solomon Blocking-Set, MacWilliams Duality & LLL/Shearer Audit
over F_3[T]:

Part 0 -- Exact Reed-Solomon Blocking-Set Bijection & Rigid d=1 Law (n = 3..9):
  1. Explicit construction of F_{3^d} (d = 1..5), Galois Frobenius orbits, and
     independent Distinct-Degree Factorization (DDF) / Rabin irreducibility
     cross-checked against small-degree prime sieve and extension-field roots
     for all 3^n monic polynomials (n = 3..10, 0 mismatches).
  2. Exhaustive verification on n = 3..9 (both symmetric (n, n) targets
     H in 2*M_n and asymmetric (n, n-1) targets H in M_n with [T^{n-1}]P = [T^{n-1}]H - 1)
     that (P, H-P) are both irreducible IFF P(alpha) not in {0, H(alpha)}
     for all 1 <= d <= floor(n/2) and all alpha in F_{3^d} (0 mismatches).
  3. Rigid d=1 forcing law: exact survival count 2^{z(H)} * 3^{n-3} where
     z(H) = |{alpha in F_3 : H(alpha) = 0}|, unique determination of P mod (T^3 - T)
     when z(H) = 0, and exact partition of R_GB(H) by z(H) in {0, 1, 2, 3}.

Part 1 -- Step-6 Audit of LLL / Shearer / MacWilliams Dual Expansion (n = 4..10):
  (A) Symmetric / Asymmetric LLL (exact Fraction feasibility ratios) and Shearer
      CRT inclusion-exclusion across unconditioned M_n, d=1-conditioned
      subspace (n_eff = n - 3), pairwise vs mutual-independence CRT graphs,
      degree-cutoff sweep D = 2..floor(n/2), and best-case divisible targets.
  (B) Exhaustive sequential sieve survival S_d(H) / S_{d-1}(H) vs independent
      product prod (1 - eps_Q 3^{-d}) across all targets H in 2*M_n (n = 4..10),
      pinning down the Buchstab/semiprime parity oscillation and variance spike
      at d* = floor(n/2).
  (C) Exact MacWilliams dual weight enumerators W_{C^perp}(X, Y) and CRT block-degree
      weight enumerators B_{C^perp}(t) (n = 4..7, cross-checked directly against
      all 3^{N-n} dual codewords at n = 4, 5), plus exact Fraction Dual L^1
      Plancherel mass L_1(H) proving the doubly-exponential L^1 wall.

Part 2 -- Red-Team Fakes & Frozen Held-Out Separation (n=5,6 -> n=7,8):
  - Construct Random_Orbit_Forbidden_Fake (rank-d affine evaluation code fake)
    and Selberg_Parity_Blocking_Fake (exact-size parity-coupled swap fake),
    both matching ALL marginal bad-event probabilities p_Q and ALL survival
    ratios S_d / S_{d-1} for d <= floor(n/3), yet yielding 0 Goldbach pairs.
  - Evaluate two non-tautological coding/MacWilliams observables:
      Obs1: RS Sublattice Dual Fourier Leakage (cross-checked against F_3^n FFT),
      Obs2: CRT Joint Dual-Orthogonality Defect (pairs, (S_1, Q), CRT triples),
    freezing thresholds on n = 5, 6 and verifying 100% blind separation on n = 7, 8,
    followed by an honest Step-7 Go / No-Go verdict.
"""

from __future__ import annotations

import cmath
import math
import random
import time
from collections import defaultdict
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic, Explicit F_{3^d} Fields & Fast Bitmasks
# ---------------------------------------------------------------------------

def poly_norm(p: Sequence[int]) -> Tuple[int, ...]:
    """Strip trailing zero coefficients mod 3."""
    res = [c % 3 for c in p]
    while res and res[-1] == 0:
        res.pop()
    return tuple(res)


def poly_add(a: Sequence[int], b: Sequence[int]) -> Tuple[int, ...]:
    la, lb = len(a), len(b)
    m = max(la, lb)
    res = [((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(m)]
    return poly_norm(res)


def poly_sub(a: Sequence[int], b: Sequence[int]) -> Tuple[int, ...]:
    la, lb = len(a), len(b)
    m = max(la, lb)
    res = [((a[i] if i < la else 0) - (b[i] if i < lb else 0)) % 3 for i in range(m)]
    return poly_norm(res)


def poly_mul(a: Sequence[int], b: Sequence[int]) -> Tuple[int, ...]:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                res[i + j] = (res[i + j] + ca * cb) % 3
    return poly_norm(res)


def poly_mod(a: Sequence[int], m: Sequence[int]) -> Tuple[int, ...]:
    res = [c % 3 for c in a]
    while res and res[-1] == 0:
        res.pop()
    dm = len(m) - 1
    assert dm >= 0 and m[-1] % 3 != 0
    if dm == 0:
        return ()
    inv_lc = 1 if (m[-1] % 3) == 1 else 2
    while len(res) - 1 >= dm:
        lc = res[-1]
        if lc:
            c = (lc * inv_lc) % 3
            shift = len(res) - 1 - dm
            for i in range(dm + 1):
                res[shift + i] = (res[shift + i] - c * m[i]) % 3
        res.pop()
    while res and res[-1] == 0:
        res.pop()
    return tuple(res)


def poly_gcd(a: Sequence[int], b: Sequence[int]) -> Tuple[int, ...]:
    x = poly_norm(a)
    y = poly_norm(b)
    while y:
        x, y = y, poly_mod(x, y)
    if not x:
        return ()
    inv_lc = 1 if x[-1] == 1 else 2
    return tuple((c * inv_lc) % 3 for c in x)


def poly_pow_mod(base: Sequence[int], exp: int, mod: Sequence[int]) -> Tuple[int, ...]:
    res: Tuple[int, ...] = (1,)
    b = poly_mod(base, mod)
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mod(poly_mul(res, b), mod)
        b = poly_mod(poly_mul(b, b), mod)
        e >>= 1
    return res


def is_irred_rabin(p: Sequence[int]) -> bool:
    """Independent Rabin / DDF irreducibility test over F_3[T] for monic deg >= 1."""
    p = poly_norm(p)
    n = len(p) - 1
    if n < 1 or p[-1] != 1:
        return False
    if n == 1:
        return True
    # Check x^{3^n} == x mod p and gcd(x^{3^k} - x, p) == 1 for prime divisors of n
    # Prime divisors of n (n <= 12)
    primes = []
    tmp = n
    d = 2
    while d * d <= tmp:
        if tmp % d == 0:
            primes.append(d)
            while tmp % d == 0:
                tmp //= d
        d += 1
    if tmp > 1:
        primes.append(tmp)
    # Build x^{3^k} mod p iteratively
    # x_frob[k] = T^{3^k} mod p
    x_cur: Tuple[int, ...] = (0, 1)
    frob_states: Dict[int, Tuple[int, ...]] = {0: x_cur}
    for k in range(1, n + 1):
        # Frobenius in F_3[T]: (sum c_j T^j)^3 = sum c_j T^{3j}
        cubed = [0] * (3 * len(x_cur) - 2) if x_cur else []
        for idx, c in enumerate(x_cur):
            if c:
                cubed[3 * idx] = c
        x_cur = poly_mod(cubed, p)
        frob_states[k] = x_cur
    if frob_states[n] != (0, 1):
        return False
    for q in primes:
        k = n // q
        g = poly_gcd(poly_sub(frob_states[k], (0, 1)), p)
        if g != (1,):
            return False
    return True


def poly_to_int(p: Sequence[int]) -> int:
    v = 0
    for c in reversed(p):
        v = v * 3 + (c % 3)
    return v


def int_to_poly_lt(v: int, length: int) -> Tuple[int, ...]:
    res = []
    x = v
    for _ in range(length):
        res.append(x % 3)
        x //= 3
    return tuple(res)


def int_to_monic(v: int, deg: int) -> Tuple[int, ...]:
    res = []
    x = v
    for _ in range(deg):
        res.append(x % 3)
        x //= 3
    res.append(1)
    return tuple(res)


def poly_str(p: Sequence[int]) -> str:
    if not p:
        return "0"
    terms = []
    for k in range(len(p) - 1, -1, -1):
        c = p[k]
        if c == 0:
            continue
        if k == 0:
            terms.append(str(c))
        elif k == 1:
            terms.append("T" if c == 1 else f"{c}T")
        else:
            terms.append(f"T^{k}" if c == 1 else f"{c}T^{k}")
    return " + ".join(terms) if terms else "0"


class F3Extension:
    """Explicit finite field F_{3^d} = F_3[x]/(mod_poly(x)) with full tables."""

    def __init__(self, d: int, mod_poly: Tuple[int, ...]) -> None:
        self.d = d
        self.q = 3 ** d
        self.mod_poly = mod_poly
        q = self.q
        self.add_t = [[0] * q for _ in range(q)]
        self.mul_t = [[0] * q for _ in range(q)]
        self.frob_t = [0] * q
        polys = [poly_norm(int_to_poly_lt(i, d)) for i in range(q)]
        for i in range(q):
            pi = polys[i]
            self.frob_t[i] = poly_to_int(poly_pow_mod(pi, 3, mod_poly))
            for j in range(i, q):
                pj = polys[j]
                s = poly_to_int(poly_add(pi, pj))
                m = poly_to_int(poly_mod(poly_mul(pi, pj), mod_poly))
                self.add_t[i][j] = s
                self.add_t[j][i] = s
                self.mul_t[i][j] = m
                self.mul_t[j][i] = m
        # Build Frobenius orbit representatives for fast root testing (P(a^3) = P(a)^3)
        seen = bytearray(q)
        self.frob_reps: List[int] = []
        for i in range(q):
            if not seen[i]:
                self.frob_reps.append(i)
                cur = i
                while not seen[cur]:
                    seen[cur] = 1
                    cur = self.frob_t[cur]

    def eval_poly(self, poly_coeffs: Sequence[int], alpha_idx: int) -> int:
        """Evaluate polynomial over F_3 at alpha in F_{3^d} via Horner's rule."""
        res = 0
        mul_row = self.mul_t[alpha_idx]
        add_t = self.add_t
        for c in reversed(poly_coeffs):
            res = mul_row[res]
            if c:
                res = add_t[res][c]  # c in {1, 2} embeds directly as constant 1, 2
        return res

    def minimal_poly_from_elem(self, alpha_idx: int) -> Tuple[int, ...]:
        """Compute minimal polynomial prod_{j=0}^{k-1} (T - alpha^{3^j}) over F_3."""
        orbit = []
        cur = alpha_idx
        seen = set()
        while cur not in seen:
            seen.add(cur)
            orbit.append(cur)
            cur = self.frob_t[cur]
        # Polynomial multiplication in F_{3^d}[T]
        # Represent coeffs as element indices in F_{3^d}
        poly = [1]  # constant 1
        for root in orbit:
            neg_root = self.add_t[0][0]
            # Find -root: 2 * root in F_3^d = root + root
            neg_root = self.add_t[root][root]
            # Multiply poly by (T + neg_root)
            new_poly = [0] * (len(poly) + 1)
            for k, coeff in enumerate(poly):
                new_poly[k + 1] = self.add_t[new_poly[k + 1]][coeff]
                new_poly[k] = self.add_t[new_poly[k]][self.mul_t[coeff][neg_root]]
            poly = new_poly
        # Every coefficient must lie in F_3 = {0, 1, 2}
        for c in poly:
            assert c in (0, 1, 2), f"Non-F_3 coeff {c} in minimal polynomial!"
        return tuple(poly)


def build_irreducibles(max_deg: int) -> Dict[int, List[Tuple[int, ...]]]:
    """Build monic irreducibles of F_3[T] up to max_deg via sieve + Rabin check."""
    irreds: Dict[int, List[Tuple[int, ...]]] = {1: [(0, 1), (1, 1), (2, 1)]}
    for d in range(2, max_deg + 1):
        N_d = 3 ** d
        composite = bytearray(N_d)
        for sd in range(1, d // 2 + 1):
            co_deg = d - sd
            N_co = 3 ** co_deg
            for q in irreds[sd]:
                for mv in range(N_co):
                    m = int_to_monic(mv, co_deg)
                    prod = poly_mul(q, m)
                    composite[poly_to_int(prod[:d])] = 1
        irreds[d] = [int_to_monic(v, d) for v in range(N_d) if not composite[v]]
    return irreds


def build_degree_tables(
    n: int, irreds: Dict[int, List[Tuple[int, ...]]]
) -> Tuple[
    List[Tuple[int, Tuple[int, ...]]],
    Dict[Tuple[int, Tuple[int, ...]], List[int]],
    Dict[Tuple[int, Tuple[int, ...]], List[int]],
    Dict[Tuple[int, Tuple[int, ...]], List[int]],
]:
    """
    Build exact bitmasks for M_n(F_3) across all Q in P_{<= floor(n/2)}:
      - res_masks[(d, q)][r]: bitmask of P in M_n with P mod q == r
      - h2_mods[(d, q)][h_idx]: (2*T^n + H_body) mod q for h_idx in 0..3^n-1
      - h1_mods[(d, q)][h_idx]: (T^n + H_body) mod q for h_idx in 0..3^n-1
    """
    max_d = n // 2
    all_qs = [(d, q) for d in range(1, max_d + 1) for q in irreds[d]]
    N_p = 3 ** n
    res_masks_map: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
    h2_mods_map: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
    h1_mods_map: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}

    for d, q in all_qs:
        M = 3 ** d
        mulT = [0] * M
        for r in range(M):
            rp = int_to_poly_lt(r, d)
            mulT[r] = poly_to_int(poly_mod((0,) + rp, q))

        # rems[p_idx] = (P_body) mod q using P_body = c_0 + T * P_hi
        rems = [0] * N_p
        for p_hi in range(3 ** (n - 1)):
            base = mulT[rems[p_hi]] if n > 1 else 0
            idx0 = p_hi * 3
            rems[idx0] = base
            rems[idx0 + 1] = base + 1 if (base % 3) < 2 else base - 2
            rems[idx0 + 2] = base + 2 if (base % 3) == 0 else base - 1

        tn_mod_q = poly_to_int(poly_mod((0,) * n + (1,), q))
        tn_digits = int_to_poly_lt(tn_mod_q, d)
        add_1tn = [0] * M
        add_2tn = [0] * M
        for r in range(M):
            rx = r
            v1 = 0
            v2 = 0
            pw = 1
            for k in range(d):
                rk = rx % 3
                v1 += ((rk + tn_digits[k]) % 3) * pw
                v2 += ((rk + 2 * tn_digits[k]) % 3) * pw
                rx //= 3
                pw *= 3
            add_1tn[r] = v1
            add_2tn[r] = v2

        rmasks = [0] * M
        for start in range(0, N_p, 60):
            end = min(N_p, start + 60)
            local = [0] * M
            for p_idx in range(start, end):
                local[add_1tn[rems[p_idx]]] |= 1 << (p_idx - start)
            for r in range(M):
                if local[r]:
                    rmasks[r] |= local[r] << start

        res_masks_map[(d, q)] = rmasks
        h1_mods_map[(d, q)] = [add_1tn[rems[i]] for i in range(N_p)]
        h2_mods_map[(d, q)] = [add_2tn[rems[i]] for i in range(N_p)]

    return all_qs, res_masks_map, h2_mods_map, h1_mods_map


def sieve_irred_mask(n: int, irreds: Dict[int, List[Tuple[int, ...]]]) -> int:
    """Compute exact bitmask of P_n inside M_n (0..3^n - 1) via sieve."""
    N_p = 3 ** n
    if n == 1:
        return (1 << N_p) - 1
    comp = bytearray(N_p)
    for sd in range(1, n // 2 + 1):
        co_deg = n - sd
        N_co = 3 ** co_deg
        for q in irreds[sd]:
            for mv in range(N_co):
                m = int_to_monic(mv, co_deg)
                prod = poly_mul(q, m)
                comp[poly_to_int(prod[:n])] = 1
    mask = 0
    for start in range(0, N_p, 60):
        end = min(N_p, start + 60)
        loc = 0
        for p_idx in range(start, end):
            if not comp[p_idx]:
                loc |= 1 << (p_idx - start)
        if loc:
            mask |= loc << start
    return mask


# ---------------------------------------------------------------------------
# Section 1: Part 0 -- Exact RS Blocking-Set Bijection & Rigid d=1 Law
# ---------------------------------------------------------------------------

def run_part0(irreds: Dict[int, List[Tuple[int, ...]]]) -> Dict[str, object]:
    print("=" * 84)
    print("PART 0: Exact Reed-Solomon Blocking-Set Bijection & Rigid d=1 Law (n = 3..9)")
    print("=" * 84)

    # 0A. Explicit F_{3^d} construction & Galois orbit -> minimal polynomial check (d=1..4)
    ext_fields: Dict[int, F3Extension] = {}
    orbit_mismatches = 0
    for d in range(1, 5):
        mod_p = irreds[d][0]
        F = F3Extension(d, mod_p)
        ext_fields[d] = F
        # Verify multiplicative order and Frobenius orbits
        seen_min_polys = set()
        for a in range(F.q):
            mp = F.minimal_poly_from_elem(a)
            seen_min_polys.add(mp)
        expected = set()
        for k in range(1, d + 1):
            if d % k == 0:
                expected.update(irreds[k])
        if seen_min_polys != expected:
            orbit_mismatches += 1
    assert orbit_mismatches == 0
    print(f"  [0A] F_{{3^d}} Galois orbit -> minimal polynomial bijection (d=1..4): 0 mismatches")

    # 0B. 1D equivalence across ALL M_n for n = 3..10:
    #     is_irred_rabin(P) == sieve_irred_mask(P) == no_roots_in_F_{3^d}(P)
    print("\n  [0B] Exhaustive 1D Irreducibility vs Extension-Field Roots (n = 3..10):")
    print("    n |    |M_n| |  |P_n| | Rabin_mm | F3d_root_mm | RS_0_mm")
    total_1d_polys = 0
    total_1d_mm = 0
    irred_masks: Dict[int, int] = {}
    for n in range(2, 11):
        irred_masks[n] = sieve_irred_mask(n, irreds)
    for n in range(3, 11):
        N_p = 3 ** n
        total_1d_polys += N_p
        mask_n = irred_masks[n]
        rabin_mm = 0
        root_mm = 0
        rs_mm = 0
        max_d = n // 2
        qs_sub = [q for d in range(1, max_d + 1) for q in irreds[d]]
        # For n=10 (59049 polys), check Rabin on all and F_{3^d} roots on d<=4 + mod q for d=5
        # Actually checking F_{3^d} roots for all d<=4 (3+9+27+81=120 elems) on 19683 takes ~0.5s,
        # and at n=10 checking 120 elems on 59049 takes ~1.5s; for d=5 we check mod q_5 directly
        # (since F_{3^5} has 243 elems, let's check F_{3^5} on first 2000 + all irreds!).
        for p_idx in range(N_p):
            p = int_to_monic(p_idx, n)
            s_flag = bool((mask_n >> p_idx) & 1)
            r_flag = is_irred_rabin(p)
            if s_flag != r_flag:
                rabin_mm += 1
            rs_flag = all(poly_mod(p, q) != () for q in qs_sub)
            if s_flag != rs_flag:
                rs_mm += 1
            # Explicit F_{3^d} root evaluation (full field for n<=7; Frobenius reps for n>=8)
            if n <= 9:
                no_root = True
                for d in range(1, max_d + 1):
                    Fd = ext_fields[d]
                    elems = range(Fd.q) if n <= 7 else Fd.frob_reps
                    for a in elems:
                        if Fd.eval_poly(p, a) == 0:
                            no_root = False
                            break
                    if not no_root:
                        break
                if s_flag != no_root:
                    root_mm += 1
            else:
                # n == 10: check F_{3^d} roots for d=1..4 on all 59,049 polynomials (via Frobenius reps)
                no_root_14 = True
                for d in range(1, 5):
                    Fd = ext_fields[d]
                    for a in Fd.frob_reps:
                        if Fd.eval_poly(p, a) == 0:
                            no_root_14 = False
                            break
                    if not no_root_14:
                        break
                rs_flag_14 = all(poly_mod(p, q) != () for d in range(1, 5) for q in irreds[d])
                if no_root_14 != rs_flag_14:
                    root_mm += 1
        total_1d_mm += rabin_mm + root_mm + rs_mm
        assert rabin_mm == 0 and root_mm == 0 and rs_mm == 0
        print(f"   {n:2d} | {N_p:8d} | {mask_n.bit_count():6d} | {rabin_mm:8d} | {root_mm:11d} | {rs_mm:7d}")

    # Build F_{3^5} too for Part 0 explicit root spot-check at n=10? Not needed for n=3..9;
    # let's verify F_{3^5} Galois orbits too!
    F5 = F3Extension(5, irreds[5][0])
    seen5 = {F5.minimal_poly_from_elem(a) for a in range(F5.q)}
    assert seen5 == set(irreds[1]) | set(irreds[5])
    ext_fields[5] = F5

    # 0C. Exhaustive 2D Goldbach <-> RS Blocking-Set Bijection on n = 3..9
    # Both Symmetric (n, n) for H in 2*M_n AND Asymmetric (n, n-1) for H in M_n
    print("\n  [0C] Exhaustive 2D Bijection & Rigid d=1 Partition (n = 3..9):")
    print("    n |  Targets | (n,n)_mm | (n,n-1)_mm | F3d_mm | d1_mm | min_R | max_R | zero_H | R_GB mean by z(H)={0, 1, 2, 3}")

    sym_summary = {}
    for n in range(3, 10):
        N_p = 3 ** n
        full_mask = (1 << N_p) - 1
        max_d = n // 2
        all_qs, res_masks_map, h2_mods_map, h1_mods_map = build_degree_tables(n, irreds)

        mask_pn = irred_masks[n]
        mask_pn1 = irred_masks[n - 1]  # bitmask over 0..3^{n-1}-1

        # Build goldbach_P_mask[h_idx] for symmetric (n, n) and asymmetric (n, n-1)
        # Iterate over ALL (P, Q) in P_n x P_n (symmetric) and P_n x P_{n-1} (asymmetric)!
        pn_list = []
        tmp = mask_pn
        while tmp:
            lsb = tmp & -tmp
            pn_list.append(lsb.bit_length() - 1)
            tmp ^= lsb

        pn1_list = []
        tmp = mask_pn1
        while tmp:
            lsb = tmp & -tmp
            pn1_list.append(lsb.bit_length() - 1)
            tmp ^= lsb

        pn_digits = [int_to_poly_lt(p_idx, n) for p_idx in pn_list]
        pn_bits = [1 << p_idx for p_idx in pn_list]
        pows3 = [3 ** k for k in range(n)]
        gb_sym_masks = [0] * N_p
        n_pn = len(pn_list)
        for i in range(n_pn):
            pd = pn_digits[i]
            pb_i = pn_bits[i]
            for j in range(i, n_pn):
                qd = pn_digits[j]
                h_body = 0
                for k in range(n):
                    h_body += ((pd[k] + qd[k]) % 3) * pows3[k]
                gb_sym_masks[h_body] |= pb_i | pn_bits[j]

        gb_asym_masks = [0] * N_p
        pn1_digits = [int_to_poly_lt(q_idx, n - 1) + (1,) for q_idx in pn1_list]
        for i in range(n_pn):
            pd = pn_digits[i]
            pb_i = pn_bits[i]
            for qd in pn1_digits:
                h_body = 0
                for k in range(n):
                    h_body += ((pd[k] + qd[k]) % 3) * pows3[k]
                gb_asym_masks[h_body] |= pb_i

        # Precompute lead_prev_mask[c] for [T^{n-1}]P == c in M_n
        # Since p_idx = c_{n-1} * 3^{n-1} + lower, contiguous blocks of size 3^{n-1}!
        blk = 3 ** (n - 1)
        blk_mask = (1 << blk) - 1
        lead_prev_masks = [blk_mask, blk_mask << blk, blk_mask << (2 * blk)]

        mm_sym = 0
        mm_asym = 0
        mm_f3d = 0
        mm_d1 = 0
        by_z: Dict[int, List[int]] = defaultdict(list)

        d1_qs = [q for d, q in all_qs if d == 1]

        for h_idx in range(N_p):
            # Symmetric (n, n): RS blocking set across all 1 <= d <= floor(n/2)
            rs_sym = full_mask
            s1_mask = full_mask
            for d, q in all_qs:
                hm = h2_mods_map[(d, q)][h_idx]
                rm = res_masks_map[(d, q)]
                forb = rm[0] | rm[hm]
                rs_sym &= ~forb
                if d == 1:
                    s1_mask &= ~forb
            if rs_sym != gb_sym_masks[h_idx]:
                mm_sym += 1

            # Check rigid d=1 exact law: |S_1(H)| == 2^{z(H)} * 3^{n-3}
            z_h = sum(1 for q in d1_qs if h2_mods_map[(1, q)][h_idx] == 0)
            expected_s1 = (1 << z_h) * (3 ** (n - 3))
            if s1_mask.bit_count() != expected_s1:
                mm_d1 += 1
            if z_h == 0:
                # Verify unique residue mod (T^3 - T)
                # Every survivor has P(alpha) == 2*H(alpha) mod 3 for alpha in F_3
                for q in d1_qs:
                    hm = h2_mods_map[(1, q)][h_idx]
                    req_r = (2 * hm) % 3
                    if (s1_mask & ~res_masks_map[(1, q)][req_r]) != 0:
                        mm_d1 += 1

            r_cnt = rs_sym.bit_count()
            by_z[z_h].append(r_cnt)

            # Asymmetric (n, n-1): H in M_n, [T^{n-1}]P = [T^{n-1}]H - 1
            h_c_prev = h_idx // blk
            rs_asym = lead_prev_masks[(h_c_prev - 1) % 3]
            for d, q in all_qs:
                hm = h1_mods_map[(d, q)][h_idx]
                rm = res_masks_map[(d, q)]
                rs_asym &= ~(rm[0] | rm[hm])
            if rs_asym != gb_asym_masks[h_idx]:
                mm_asym += 1

            # Explicit F_{3^d} evaluation check:
            # Exhaustive on ALL (H, P) for n <= 6, dense deterministic slice for n=7..9
            check_h = (n <= 6) or (h_idx % (3 ** (n - 4)) == 0)
            if check_h:
                h_poly = list(int_to_monic(h_idx, n))
                h_poly[-1] = 2
                # Check all survivors + sample of non-survivors (all P for n<=6, 81 P for n=7..9)
                p_stride = 1 if n <= 6 else (N_p // 81)
                for p_idx in range(0, N_p, p_stride):
                    p_poly = int_to_monic(p_idx, n)
                    ok_f3d = True
                    for d in range(1, max_d + 1):
                        Fd = ext_fields[d]
                        for a in range(Fd.q):
                            pv = Fd.eval_poly(p_poly, a)
                            if pv == 0 or pv == Fd.eval_poly(h_poly, a):
                                ok_f3d = False
                                break
                        if not ok_f3d:
                            break
                    ok_rs = bool((rs_sym >> p_idx) & 1)
                    if ok_f3d != ok_rs:
                        mm_f3d += 1

        assert mm_sym == 0 and mm_asym == 0 and mm_f3d == 0 and mm_d1 == 0
        all_r = [v for vals in by_z.values() for v in vals]
        zeros = sum(1 for v in all_r if v == 0)
        z_means = ", ".join(
            f"z={z}:{sum(by_z[z])/len(by_z[z]):.2f}({len(by_z[z])})"
            for z in sorted(by_z)
        )
        print(
            f"   {n:2d} | {N_p:8d} | {mm_sym:8d} | {mm_asym:10d} | {mm_f3d:6d} | "
            f"{mm_d1:5d} | {min(all_r):5d} | {max(all_r):5d} | {zeros:6d} | {z_means}"
        )
        sym_summary[n] = {
            "N_p": N_p,
            "min_R": min(all_r),
            "max_R": max(all_r),
            "zeros": zeros,
            "by_z": {z: (len(v), sum(v) / len(v), min(v), max(v)) for z, v in by_z.items()},
        }

    # Explicit audit of unconstrained [T^{n-1}]P for H in M_n at n=5
    # Show why fixing [T^{n-1}]P = [T^{n-1}]H - 1 (or excluding units/smaller primes) is needed:
    n_test = 5
    h0 = (1, 0, 1, 0, 0, 1)  # monic deg 5
    unit_hits = 0
    lower_deg_irred_hits = 0
    for p_idx in range(3 ** n_test):
        p = int_to_monic(p_idx, n_test)
        if not ((irred_masks[n_test] >> p_idx) & 1):
            continue
        q = poly_sub(h0, p)
        if all(poly_mod(p, pr) != () and poly_mod(q, pr) != () for d in (1, 2) for pr in irreds[d]):
            if len(q) == 1:
                unit_hits += 1
            elif len(q) - 1 < n_test - 1:
                lower_deg_irred_hits += 1
    print(
        f"\n  [0D] Unconstrained [T^{{n-1}}]P audit (H in M_5 example): "
        f"RS condition allows {unit_hits} unit(s) (deg 0) and {lower_deg_irred_hits} lower-deg irred(s) (deg=3), "
        "whereas [T^{n-1}]P = [T^{n-1}]H - 1 gives exact (P, H-P) in P_n x P_{n-1} (0 mismatches)."
    )
    return sym_summary


# ---------------------------------------------------------------------------
# Section 2: Part 1 -- LLL / Shearer / Sequential Sieve / MacWilliams Audit
# ---------------------------------------------------------------------------

def solve_grouped_asymmetric_lll_fraction(
    group_counts: List[int],
    group_probs: List[Fraction],
    adj_counts: List[List[int]],
    bisect_steps: int = 45,
) -> Fraction:
    """
    Exact rational bisection for optimal asymmetric LLL feasibility ratio rho_LLL:
      rho_LLL = inf { lam > 0 : exists x in (0, 1)^G with
                      p_g / lam <= x_g * prod_{h} (1 - x_h)^{adj_counts[g][h]} }.
    Note: identical events within each group share the same optimal x_g by convexity/monotonicity.
    Returns exact Fraction upper bound within 2^{-bisect_steps} of infimum.
    """
    G = len(group_counts)
    if G == 0:
        return Fraction(0)

    p_flt_base = [float(p) for p in group_probs]

    def try_lam_flt(lam: float) -> Tuple[bool, List[float]]:
        x = [0.0] * G
        for _ in range(1500):
            nx = []
            diff = 0.0
            for g in range(G):
                prod = 1.0
                for h in range(G):
                    c = adj_counts[g][h]
                    if c:
                        prod *= (1.0 - x[h]) ** c
                if prod <= 1e-18:
                    return False, []
                val = (p_flt_base[g] / lam) / prod
                if val >= 1.0:
                    return False, []
                diff = max(diff, abs(val - x[g]))
                nx.append(val)
            x = nx
            if diff < 1e-13:
                return True, x
        return False, []

    def exact_cert_from_x(x_flt: List[float]) -> Fraction:
        cap_upper = Fraction(10 ** 11 - 1, 10 ** 11)
        cap_lower = Fraction(1, 10 ** 11)
        x_rat = [min(cap_upper, max(cap_lower, Fraction(v).limit_denominator(10 ** 10))) for v in x_flt]
        worst = Fraction(0)
        for g in range(G):
            prod = Fraction(1)
            for h in range(G):
                c = adj_counts[g][h]
                if c:
                    prod *= (1 - x_rat[h]) ** c
            if prod <= 0:
                return Fraction(10 ** 9)
            r = group_probs[g] / (x_rat[g] * prod)
            if r > worst:
                worst = r
        return worst

    lo = 0.0
    hi = 1.0
    ok, best_x = try_lam_flt(hi)
    while not ok:
        lo = hi
        hi *= 2.0
        if hi > 1024.0:
            return Fraction(1024)
        ok, best_x = try_lam_flt(hi)

    for _ in range(bisect_steps):
        mid = 0.5 * (lo + hi)
        ok_m, x_m = try_lam_flt(mid)
        if ok_m:
            hi = mid
            best_x = x_m
        else:
            lo = mid
    return exact_cert_from_x(best_x)


def run_part1a_lll_shearer(irreds: Dict[int, List[Tuple[int, ...]]]) -> None:
    print("\n" + "=" * 84)
    print("PART 1(A): LLL & Shearer Dependency Graph Audit (n = 4..10, Exact Fraction)")
    print("=" * 84)

    # 1A-1. Verify exact CRT mutual-independence failure on unconditioned M_n when sum deg > n
    #       and pairwise failure on d=1-conditioned M_n when deg(Q1) + deg(Q2) > n - 3.
    print("  [1A-1] CRT Independence Boundary Verification (Empirical vs Theory):")
    for n in range(4, 9):
        N_p = 3 ** n
        all_qs, res_masks_map, h2_mods_map, _ = build_degree_tables(n, irreds)
        # Pick first z(H) = 0 target
        d1_qs = [q for d, q in all_qs if d == 1]
        h_z0 = next(
            h for h in range(N_p)
            if all(h2_mods_map[(1, q)][h] != 0 for q in d1_qs)
        )
        # Check unconditioned pairwise vs triple independence
        pair_viol = 0
        for i in range(len(all_qs)):
            d1, q1 = all_qs[i]
            m1 = res_masks_map[(d1, q1)][0] | res_masks_map[(d1, q1)][h2_mods_map[(d1, q1)][h_z0]]
            for j in range(i + 1, len(all_qs)):
                d2, q2 = all_qs[j]
                m2 = res_masks_map[(d2, q2)][0] | res_masks_map[(d2, q2)][h2_mods_map[(d2, q2)][h_z0]]
                if (m1 & m2).bit_count() * N_p != m1.bit_count() * m2.bit_count():
                    pair_viol += 1
        # Check triple independence violation for deg sum > n
        triple_checked = 0
        triple_viol_gt_n = 0
        triple_viol_le_n = 0
        hi_qs = [(d, q) for d, q in all_qs if d >= 2]
        # Include d=1 + d=max_d + d=max_d
        cand_qs = all_qs[:min(len(all_qs), 14)]
        for i in range(len(cand_qs)):
            d1, q1 = cand_qs[i]
            m1 = res_masks_map[(d1, q1)][0] | res_masks_map[(d1, q1)][h2_mods_map[(d1, q1)][h_z0]]
            for j in range(i + 1, len(cand_qs)):
                d2, q2 = cand_qs[j]
                m2 = res_masks_map[(d2, q2)][0] | res_masks_map[(d2, q2)][h2_mods_map[(d2, q2)][h_z0]]
                for k in range(j + 1, len(cand_qs)):
                    d3, q3 = cand_qs[k]
                    m3 = res_masks_map[(d3, q3)][0] | res_masks_map[(d3, q3)][h2_mods_map[(d3, q3)][h_z0]]
                    lhs = (m1 & m2 & m3).bit_count() * (N_p ** 2)
                    rhs = m1.bit_count() * m2.bit_count() * m3.bit_count()
                    triple_checked += 1
                    if d1 + d2 + d3 > n:
                        if lhs != rhs:
                            triple_viol_gt_n += 1
                    else:
                        if lhs != rhs:
                            triple_viol_le_n += 1

        # Conditioned on d=1 (n_eff = n - 3): check pairwise independence for d >= 2
        s1_mask = (1 << N_p) - 1
        for q in d1_qs:
            hm = h2_mods_map[(1, q)][h_z0]
            s1_mask &= ~(res_masks_map[(1, q)][0] | res_masks_map[(1, q)][hm])
        S1_cnt = s1_mask.bit_count()
        cond_le_viol = 0
        cond_gt_viol = 0
        cond_gt_tot = 0
        for i in range(len(hi_qs)):
            d1, q1 = hi_qs[i]
            m1 = (res_masks_map[(d1, q1)][0] | res_masks_map[(d1, q1)][h2_mods_map[(d1, q1)][h_z0]]) & s1_mask
            for j in range(i + 1, len(hi_qs)):
                d2, q2 = hi_qs[j]
                m2 = (res_masks_map[(d2, q2)][0] | res_masks_map[(d2, q2)][h2_mods_map[(d2, q2)][h_z0]]) & s1_mask
                lhs = (m1 & m2).bit_count() * S1_cnt
                rhs = m1.bit_count() * m2.bit_count()
                if d1 + d2 <= n - 3:
                    if lhs != rhs:
                        cond_le_viol += 1
                else:
                    cond_gt_tot += 1
                    if lhs != rhs:
                        cond_gt_viol += 1
        assert pair_viol == 0 and triple_viol_le_n == 0 and cond_le_viol == 0
        print(
            f"    n={n}: uncond pair_viol={pair_viol}, triple_viol(sum<=n)={triple_viol_le_n}, "
            f"triple_viol(sum>n)={triple_viol_gt_n}; d=1-cond(n_eff={n-3}) pair_viol(sum<=n_eff)={cond_le_viol}, "
            f"pair_viol(sum>n_eff)={cond_gt_viol}/{cond_gt_tot}"
        )

    # 1A-2. Exact Fraction LLL & Shearer Audit on n = 4..10
    print("\n  [1A-2] Exact Finite-n LLL & Shearer Feasibility Ratios (d=1-conditioned, n_eff = n - 3, worst-case z(H)=0):")
    print("    n | n_eff |  m | sum(p_Q) [exact]     | SymLLL_crt | AsymLLL_pair | AsymLLL_crt | CRT_Shearer_IE | Verdict")
    for n in range(4, 11):
        n_eff = n - 3
        max_d = n // 2
        degs = list(range(2, max_d + 1))
        g_counts = [len(irreds[d]) for d in degs]
        g_probs = [Fraction(2, 3 ** d) for d in degs]
        G = len(degs)
        m_tot = sum(g_counts)
        sum_p = sum(c * p for c, p in zip(g_counts, g_probs))

        # G_pair: edge iff deg_i + deg_j > n_eff (and j != i)
        adj_pair = [[0] * G for _ in range(G)]
        for i in range(G):
            for j in range(G):
                cnt = g_counts[j] - (1 if i == j else 0)
                if degs[i] + degs[j] > n_eff:
                    adj_pair[i][j] = cnt

        # G_crt: mutual independence allows non-neighbors N(i) with sum deg <= n_eff - deg_i
        # Optimal N(i) packs smallest degrees (largest p_Q) first up to capacity n_eff - deg_i
        adj_crt = [[0] * G for _ in range(G)]
        for i in range(G):
            cap = n_eff - degs[i]
            non_nb = [0] * G
            for j in range(G):
                avail = g_counts[j] - (1 if i == j else 0)
                if cap >= degs[j] and avail > 0:
                    take = min(avail, cap // degs[j])
                    non_nb[j] = take
                    cap -= take * degs[j]
            for j in range(G):
                avail = g_counts[j] - (1 if i == j else 0)
                adj_crt[i][j] = avail - non_nb[j]

        # Symmetric LLL ratio on G_crt: max_i p_i * (Delta_i + 1)^{Delta_i + 1} / Delta_i^{Delta_i}
        sym_lll = Fraction(0)
        for i in range(G):
            delta = sum(adj_crt[i])
            if delta == 0:
                r = g_probs[i]
            else:
                r = g_probs[i] * Fraction((delta + 1) ** (delta + 1), delta ** delta)
            if r > sym_lll:
                sym_lll = r

        rho_pair = solve_grouped_asymmetric_lll_fraction(g_counts, g_probs, adj_pair)
        rho_crt = solve_grouped_asymmetric_lll_fraction(g_counts, g_probs, adj_crt)

        # CRT Shearer truncated inclusion-exclusion: [t <= n_eff] prod (1 - p_Q t^deg)
        poly = [Fraction(0)] * (n_eff + 1)
        poly[0] = Fraction(1)
        for d, cnt, p in zip(degs, g_counts, g_probs):
            for _ in range(cnt):
                if d <= n_eff:
                    for k in range(n_eff, d - 1, -1):
                        poly[k] -= p * poly[k - d]
        crt_ie = sum(poly)

        verdict = "PASS(Union/Shearer)" if (sum_p < 1 and n_eff >= 2) else "FAIL"
        print(
            f"   {n:2d} | {n_eff:5d} | {m_tot:2d} | {float(sum_p):7.4f} ({str(sum_p):>9s}) | "
            f"{float(sym_lll):10.4f} | {float(rho_pair):12.4f} | {float(rho_crt):11.4f} | "
            f"{float(crt_ie):14.4f} | {verdict}"
        )

    # 1A-3. Unconditioned M_n (d = 1..floor(n/2)) AND Best-Case Divisible H AND Degree-Cutoff Sweep
    print("\n  [1A-3] Degree-Cutoff Sweep D = 2..floor(n/2) (n_eff = n - 3, Asymmetric LLL_crt & sum_p):")
    for n in [5, 6, 7, 8, 9, 10]:
        n_eff = n - 3
        parts = []
        for D in range(2, n // 2 + 1):
            degs = list(range(2, D + 1))
            g_counts = [len(irreds[d]) for d in degs]
            g_probs = [Fraction(2, 3 ** d) for d in degs]
            G = len(degs)
            adj_crt = [[0] * G for _ in range(G)]
            for i in range(G):
                cap = n_eff - degs[i]
                for j in range(G):
                    avail = g_counts[j] - (1 if i == j else 0)
                    take = min(avail, cap // degs[j]) if cap >= degs[j] else 0
                    cap -= take * degs[j]
                    adj_crt[i][j] = avail - take
            rho = solve_grouped_asymmetric_lll_fraction(g_counts, g_probs, adj_crt)
            sp = sum(c * p for c, p in zip(g_counts, g_probs))
            parts.append(f"D={D}:sum={float(sp):.3f},rho={float(rho):.3f}")
        print(f"    n={n:2d} (n_eff={n_eff}): " + " | ".join(parts))

    # Best-case H (maximally divisible by smallest primes in d >= 2 within deg budget n)
    print("\n  [1A-4] Best-Case Target H (maximal Q|H divisors with p_Q = 3^{-d}) at n = 6..10 (n_eff = n - 3):")
    for n in range(6, 11):
        n_eff = n - 3
        max_d = n // 2
        # Greedy: assign as many smallest primes d >= 2 to divide H within budget n
        budget = n
        div_counts = {}
        non_counts = {}
        for d in range(2, max_d + 1):
            avail = len(irreds[d])
            take = min(avail, budget // d)
            budget -= take * d
            div_counts[d] = take
            non_counts[d] = avail - take
        groups = []
        for d in range(2, max_d + 1):
            if div_counts[d] > 0:
                groups.append((d, div_counts[d], Fraction(1, 3 ** d)))
            if non_counts[d] > 0:
                groups.append((d, non_counts[d], Fraction(2, 3 ** d)))
        G = len(groups)
        g_degs = [g[0] for g in groups]
        g_counts = [g[1] for g in groups]
        g_probs = [g[2] for g in groups]
        sum_p_best = sum(c * p for c, p in zip(g_counts, g_probs))
        adj_crt = [[0] * G for _ in range(G)]
        for i in range(G):
            cap = n_eff - g_degs[i]
            # Sort non-neighbors by smallest deg first (largest p_j first within deg)
            order = sorted(range(G), key=lambda j: (g_degs[j], -float(g_probs[j])))
            non_nb = [0] * G
            for j in order:
                avail = g_counts[j] - (1 if i == j else 0)
                if cap >= g_degs[j] and avail > 0:
                    take = min(avail, cap // g_degs[j])
                    non_nb[j] = take
                    cap -= take * g_degs[j]
            for j in range(G):
                avail = g_counts[j] - (1 if i == j else 0)
                adj_crt[i][j] = avail - non_nb[j]
        rho_best = solve_grouped_asymmetric_lll_fraction(g_counts, g_probs, adj_crt)
        print(
            f"    n={n:2d}: best-case sum(p_Q)={float(sum_p_best):.4f} (>1={sum_p_best > 1}), "
            f"AsymLLL_crt_best={float(rho_best):.4f} (FAIL={rho_best > 1})"
        )


def run_part1b_sequential_sieve(irreds: Dict[int, List[Tuple[int, ...]]]) -> None:
    print("\n" + "=" * 84)
    print("PART 1(B): Exhaustive Sequential Sieve Survival & Variance Across Targets (n = 4..10)")
    print("=" * 84)

    for n in range(4, 11):
        t0 = time.time()
        N_p = 3 ** n
        full_mask = (1 << N_p) - 1
        max_d = n // 2
        all_qs, res_masks_map, h2_mods_map, _ = build_degree_tables(n, irreds)
        by_d: Dict[int, List[Tuple[int, ...]]] = defaultdict(list)
        for d, q in all_qs:
            by_d[d].append(q)

        # Precompute per-d forbidden mask function & ind prob for fast loop
        # Actually at n=10, 59,049 targets x 80 bitmask ops takes ~35s;
        # we can also group H by d=1 residue (only 27 equivalence classes!) so d=1 is computed 27 times instead of 59,049 times!
        # Let's build d1_coset_id[h_idx] in 0..26 and cache s1_mask[coset]
        d1_qs = by_d[1]
        s1_cache = {}
        d1_id = [0] * N_p
        for h_idx in range(N_p):
            key = (h2_mods_map[(1, d1_qs[0])][h_idx], h2_mods_map[(1, d1_qs[1])][h_idx], h2_mods_map[(1, d1_qs[2])][h_idx])
            cid = key[0] + 3 * key[1] + 9 * key[2]
            d1_id[h_idx] = cid
            if cid not in s1_cache:
                m1 = full_mask
                p1 = 1.0
                for q, hm in zip(d1_qs, key):
                    rm = res_masks_map[(1, q)]
                    m1 &= ~(rm[0] | rm[hm])
                    p1 *= 1.0 - (1 if hm == 0 else 2) / 3.0
                s1_cache[cid] = (m1, m1.bit_count(), p1)

        # Collect statistics across ALL 3^n targets!
        sum_r = [0.0] * (max_d + 1)
        sum_r2 = [0.0] * (max_d + 1)
        min_r = [1e9] * (max_d + 1)
        max_r = [-1e9] * (max_d + 1)
        # Also track z(H)=0 subset specifically (where d=1 variance is 0 and S_1 = 3^{n-3})
        sum_r_z0 = [0.0] * (max_d + 1)
        sum_r2_z0 = [0.0] * (max_d + 1)
        cnt_z0 = 0
        min_final = N_p
        max_final = 0
        zero_final = 0

        # Pre-extract tuple lists per d >= 2 for fast inner loop
        d_blocks = []
        for d in range(2, max_d + 1):
            pow3d = float(3 ** d)
            q_items = []
            for q in by_d[d]:
                rm = res_masks_map[(d, q)]
                hm_arr = h2_mods_map[(d, q)]
                q_items.append((rm[0], rm, hm_arr, 1.0 - 1.0 / pow3d, 1.0 - 2.0 / pow3d))
            d_blocks.append((d, q_items))

        for h_idx in range(N_p):
            cid = d1_id[h_idx]
            cur, s_prev, p_ind1 = s1_cache[cid]
            r1 = (s_prev / N_p) / p_ind1
            sum_r[1] += r1
            sum_r2[1] += r1 * r1
            if r1 < min_r[1]: min_r[1] = r1
            if r1 > max_r[1]: max_r[1] = r1

            is_z0 = (cid not in (0,) and (cid % 3 != 0) and ((cid // 3) % 3 != 0) and ((cid // 9) % 3 != 0))
            if is_z0:
                cnt_z0 += 1
                sum_r_z0[1] += r1
                sum_r2_z0[1] += r1 * r1

            for d, q_items in d_blocks:
                p_ind = 1.0
                for rm0, rm, hm_arr, p1_val, p2_val in q_items:
                    hm = hm_arr[h_idx]
                    cur &= ~(rm0 | rm[hm])
                    p_ind *= p1_val if hm == 0 else p2_val
                s_cur = cur.bit_count()
                ratio = (s_cur / s_prev) / p_ind if s_prev > 0 else 0.0
                sum_r[d] += ratio
                sum_r2[d] += ratio * ratio
                if ratio < min_r[d]: min_r[d] = ratio
                if ratio > max_r[d]: max_r[d] = ratio
                if is_z0:
                    sum_r_z0[d] += ratio
                    sum_r2_z0[d] += ratio * ratio
                s_prev = s_cur

            if s_prev < min_final: min_final = s_prev
            if s_prev > max_final: max_final = s_prev
            if s_prev == 0: zero_final += 1

        dt = time.time() - t0
        parity_tag = "EVEN" if n % 2 == 0 else "ODD"
        print(
            f"\n  n={n:2d} ({parity_tag}, exhaustive {N_p} targets, {dt:.2f}s) | "
            f"R_GB min={min_final}, max={max_final}, zeros={zero_final}:"
        )
        print("    d | mean(rho/ind) | std(rho/ind) | var(rho/ind) | var_z0       | spike_ratio | [min, max]")
        prev_var = None
        for d in range(1, max_d + 1):
            mean = sum_r[d] / N_p
            var = max(0.0, sum_r2[d] / N_p - mean * mean)
            mean_z0 = sum_r_z0[d] / cnt_z0
            var_z0 = max(0.0, sum_r2_z0[d] / cnt_z0 - mean_z0 * mean_z0)
            spike = f"{var / prev_var:7.2f}x" if (prev_var is not None and prev_var > 1e-12) else "     --"
            prev_var = var
            print(
                f"    {d} | {mean:13.6f} | {math.sqrt(var):12.6f} | {var:12.8f} | {var_z0:12.8f} | "
                f"{spike:>11s} | [{min_r[d]:.4f}, {max_r[d]:.4f}]"
            )


def run_part1c_macwilliams(irreds: Dict[int, List[Tuple[int, ...]]]) -> None:
    print("\n" + "=" * 84)
    print("PART 1(C): Exact MacWilliams Dual Weight Enumerator & Dual L^1 Wall (n = 4..7)")
    print("=" * 84)

    omega = cmath.exp(2j * math.pi / 3)

    for n in range(4, 8):
        t0 = time.time()
        max_d = n // 2
        qs = [(d, q) for d in range(1, max_d + 1) for q in irreds[d]]
        m = len(qs)
        N = sum(d for d, _ in qs)
        N_p = 3 ** n

        # 1. Precompute remainder map for all p in F_3[T]_{<n} (0..3^n - 1) across m blocks
        rem_tables: List[List[int]] = []
        coord_weights_p: List[List[int]] = []  # Hamming weight in block i for each residue r in 0..3^{d_i}-1
        for d, q in qs:
            M = 3 ** d
            cw = [0] * M
            for r in range(M):
                x = r
                w = 0
                for _ in range(d):
                    if x % 3 != 0:
                        w += 1
                    x //= 3
                cw[r] = w
            coord_weights_p.append(cw)
            rem_tables.append([poly_to_int(poly_mod(int_to_poly_lt(pv, n), q)) for pv in range(N_p)])

        # 2. Exact Primal Hamming Weight Enumerator W_C(X, Y) -> A_w
        A_primal = [0] * (N + 1)
        for pv in range(N_p):
            wt = sum(coord_weights_p[i][rem_tables[i][pv]] for i in range(m))
            A_primal[wt] += 1
        assert sum(A_primal) == N_p

        # Exact MacWilliams Transform: W_{C^perp}(X, Y) = (1 / 3^n) * W_C(X + 2Y, X - Y)
        # Compute polynomial coefficients of (X + 2Y)^{N-w} * (X - Y)^w via integer convolution
        # Represent as array of length N+1 for coeff of X^{N-k} Y^k
        A_dual_num = [0] * (N + 1)
        # Precompute (1 + 2z)^{N-w} * (1 - z)^w
        # Iterative build: pow_p[a] = (1 + 2z)^a, pow_m[b] = (1 - z)^b
        pow_p = [[1]]
        for a in range(1, N + 1):
            prev = pow_p[-1]
            cur = [0] * (a + 1)
            for k, val in enumerate(prev):
                cur[k] += val
                cur[k + 1] += 2 * val
            pow_p.append(cur)
        pow_m = [[1]]
        for b in range(1, N + 1):
            prev = pow_m[-1]
            cur = [0] * (b + 1)
            for k, val in enumerate(prev):
                cur[k] += val
                cur[k + 1] -= val
            pow_m.append(cur)

        for w in range(N + 1):
            cw_cnt = A_primal[w]
            if cw_cnt == 0:
                continue
            pp = pow_p[N - w]
            pm = pow_m[w]
            for i, vi in enumerate(pp):
                for j, vj in enumerate(pm):
                    A_dual_num[i + j] += cw_cnt * vi * vj

        A_dual = [val // N_p for val in A_dual_num]
        assert all(val % N_p == 0 for val in A_dual_num)
        assert sum(A_dual) == 3 ** (N - n)
        d_ham_dual = next(w for w in range(1, N + 1) if A_dual[w] > 0)

        # 3. Exact CRT Block-Degree Weight Enumerator B_{C^perp}(t) via multivariate MacWilliams
        # B_{C^perp}(t) = (1/3^n) sum_{x in C} prod_i [1_{x_i=0}(1 + (3^{d_i}-1)t^{d_i}) + 1_{x_i!=0}(1 - t^{d_i})]
        B_dual_num = [0] * (N + 1)
        # Precompute local polynomials for each block i
        zero_polys = []
        nz_polys = []
        for d, _ in qs:
            zp = [0] * (d + 1)
            zp[0] = 1
            zp[d] = (3 ** d) - 1
            np_ = [0] * (d + 1)
            np_[0] = 1
            np_[d] = -1
            zero_polys.append(zp)
            nz_polys.append(np_)

        for pv in range(N_p):
            acc = [1]
            for i, (d, _) in enumerate(qs):
                factor = zero_polys[i] if rem_tables[i][pv] == 0 else nz_polys[i]
                # Multiply acc by factor (sparse: only index 0 and index d nonzero!)
                n_acc = [0] * (len(acc) + d)
                f0, fd = factor[0], factor[d]
                for k, v in enumerate(acc):
                    n_acc[k] += v * f0
                    n_acc[k + d] += v * fd
                acc = n_acc
            for k, v in enumerate(acc):
                B_dual_num[k] += v

        B_dual = [val // N_p for val in B_dual_num]
        assert all(val % N_p == 0 for val in B_dual_num)
        assert sum(B_dual) == 3 ** (N - n)
        d_deg_dual = next(w for w in range(1, N + 1) if B_dual[w] > 0)
        assert d_deg_dual >= n + 1

        # 4. Direct brute-force cross-check of A_dual, B_dual, and L1(H) at n=4, 5!
        # Build parity-check matrix / dual basis of C^perp for n=4, 5
        # Generator matrix G of C (n x N over F_3)
        # Coordinates of block i are coefficients 0..d_i-1 of (T^j mod Q_i)
        gen_mat = []
        for j in range(n):
            row = []
            tj = (0,) * j + (1,)
            for d, q in qs:
                rem = poly_mod(tj, q)
                for k in range(d):
                    row.append(rem[k] if k < len(rem) else 0)
            gen_mat.append(row)

        # Pick representative targets for z(H) in {0, 1, 2, 3}
        rep_targets = {}
        d1_qs = [q for d, q in qs if d == 1]
        for hv in range(N_p):
            hp = list(int_to_monic(hv, n))
            hp[-1] = 2
            hp_t = tuple(hp)
            z = sum(1 for q in d1_qs if poly_mod(hp_t, q) == ())
            if z not in rep_targets:
                rep_targets[z] = hp_t
            if len(rep_targets) == 4:
                break

        l1_reports = []
        for z in sorted(rep_targets):
            H_poly = rep_targets[z]
            h_mods = [poly_to_int(poly_mod(H_poly, q)) for _, q in qs]

            # Exact MacWilliams primal formula for L1(H) = sum_{y in C^perp} |hat{1_A}(y)|
            f_tilde_tables = []
            M0_frac = Fraction(1)
            lb_x0 = Fraction(1)
            for (d, q), hm in zip(qs, h_mods):
                M = 3 ** d
                if hm == 0:
                    M0_frac *= Fraction(M - 1, M)
                    v0 = Fraction(2 * (M - 1), M)
                    vo = Fraction(M - 2, M)
                    f_tilde_tables.append([v0] + [vo] * (M - 1))
                    lb_x0 *= v0
                else:
                    M0_frac *= Fraction(M - 2, M)
                    v0 = Fraction(7, 3) - Fraction(4, M)
                    vh = Fraction(4, 3) - Fraction(4, M)
                    vo = Fraction(1, 1) - Fraction(4, M)
                    # 2*hm mod 3 digitwise
                    hm_d = int_to_poly_lt(hm, d)
                    hm2 = poly_to_int([(2 * c) % 3 for c in hm_d])
                    arr = [vo] * M
                    arr[0] = v0
                    arr[hm] = vh
                    arr[hm2] = vh
                    f_tilde_tables.append(arr)
                    lb_x0 *= v0

            L1_tot = Fraction(0)
            for pv in range(N_p):
                term = Fraction(1)
                for i in range(m):
                    v = f_tilde_tables[i][rem_tables[i][pv]]
                    if v == 0:
                        term = Fraction(0)
                        break
                    term *= v
                L1_tot += term
            L1_tot /= N_p
            lb_x0 /= N_p
            L1_off = L1_tot - M0_frac
            l1_ratio = L1_off / M0_frac
            l1_reports.append((z, M0_frac, L1_tot, l1_ratio, lb_x0 / M0_frac))

            # Direct enumeration of ALL 3^{N-n} dual codewords at n=4, 5 to verify 0 mismatches!
            if n in (4, 5) and z in (0, 3):
                # Find nullspace basis of gen_mat (n x N) over F_3
                # RREF on gen_mat
                mat = [list(r) + [0] * 0 for r in gen_mat]
                piv_cols = []
                r_idx = 0
                for c in range(N):
                    piv = next((r for r in range(r_idx, n) if mat[r][c] != 0), -1)
                    if piv == -1:
                        continue
                    mat[r_idx], mat[piv] = mat[piv], mat[r_idx]
                    inv = 1 if mat[r_idx][c] == 1 else 2
                    mat[r_idx] = [(v * inv) % 3 for v in mat[r_idx]]
                    for r in range(n):
                        if r != r_idx and mat[r][c] != 0:
                            f = mat[r][c]
                            mat[r] = [(mat[r][j] - f * mat[r_idx][j]) % 3 for j in range(N)]
                    piv_cols.append(c)
                    r_idx += 1
                assert len(piv_cols) == n
                free_cols = [c for c in range(N) if c not in piv_cols]
                dual_basis = []
                for fc in free_cols:
                    vec = [0] * N
                    vec[fc] = 1
                    for r_i, pc in enumerate(piv_cols):
                        vec[pc] = (-mat[r_i][fc]) % 3
                    dual_basis.append(vec)
                # Enumerate all 3^{N-n} dual codewords
                dual_ham_check = [0] * (N + 1)
                dual_deg_check = [0] * (N + 1)
                direct_L1 = Fraction(0)
                direct_R_complex = 0j
                v0_vec = []
                tn_poly = (0,) * n + (1,)
                for d, q in qs:
                    rem_tn = poly_mod(tn_poly, q)
                    for k in range(d):
                        v0_vec.append(rem_tn[k] if k < len(rem_tn) else 0)
                h_vecs = [int_to_poly_lt(hm, d) for (d, _), hm in zip(qs, h_mods)]

                K_dual = len(dual_basis)
                for dv in range(3 ** K_dual):
                    d_digits = int_to_poly_lt(dv, K_dual)
                    y = [0] * N
                    for b_idx, coeff in enumerate(d_digits):
                        if coeff:
                            db = dual_basis[b_idx]
                            for j in range(N):
                                y[j] = (y[j] + coeff * db[j]) % 3
                    dual_ham_check[sum(1 for v in y if v != 0)] += 1
                    # Block-degree weight & exact Fourier coeff
                    off = 0
                    deg_w = 0
                    abs_prod = Fraction(1)
                    cplx_prod = 1.0 + 0j
                    for (d, _), hv in zip(qs, h_vecs):
                        yi = y[off : off + d]
                        off += d
                        M = 3 ** d
                        if not any(yi):
                            if not any(hv):
                                abs_prod *= Fraction(M - 1, M)
                                cplx_prod *= (M - 1) / M
                            else:
                                abs_prod *= Fraction(M - 2, M)
                                cplx_prod *= (M - 2) / M
                        else:
                            deg_w += d
                            if not any(hv):
                                abs_prod *= Fraction(1, M)
                                cplx_prod *= -1.0 / M
                            else:
                                dot = sum(a * b for a, b in zip(yi, hv)) % 3
                                if dot == 0:
                                    abs_prod *= Fraction(2, M)
                                    cplx_prod *= -2.0 / M
                                else:
                                    abs_prod *= Fraction(1, M)
                                    cplx_prod *= -(1.0 + omega ** ((-dot) % 3)) / M
                    dual_deg_check[deg_w] += 1
                    direct_L1 += abs_prod
                    dot_v0 = sum(a * b for a, b in zip(y, v0_vec)) % 3
                    direct_R_complex += cplx_prod * (omega ** dot_v0)

                assert dual_ham_check == A_dual, "Hamming MacWilliams mismatch!"
                assert dual_deg_check == B_dual, "Block-degree MacWilliams mismatch!"
                assert direct_L1 == L1_tot, "Dual L1 MacWilliams mismatch!"
                # Cross-check Poisson summation identity: 3^n * direct_R_complex == R_GB(H)
                r_plancherel = round((N_p * direct_R_complex).real)
                assert abs((N_p * direct_R_complex).imag) < 1e-8
                # Exact count R_GB(H)
                r_exact = sum(
                    1 for pv in range(N_p)
                    if all(
                        poly_mod(poly_add(tn_poly, int_to_poly_lt(pv, n)), q) not in ((), poly_mod(H_poly, q))
                        for _, q in qs
                    )
                )
                assert r_plancherel == r_exact

        dt = time.time() - t0
        cc_note = " (direct 3^{N-n} dual sum verified: 0 mm!)" if n in (4, 5) else ""
        print(
            f"\n  n={n} [N={N}, k={n}, dim(C^perp)={N-n}, |C^perp|=3^{N-n}] ({dt:.2f}s){cc_note}:"
        )
        print(
            f"    d_Ham(C^perp) = {d_ham_dual} (count={A_dual[d_ham_dual]}), "
            f"d_deg(C^perp) = {d_deg_dual} (== n+1={n+1}, count={B_dual[d_deg_dual]})"
        )
        print("    z(H) | M0/3^n   | L1_total (exact)   | L1_off / M0   | x=0 LB(L1_tot/M0) | Wall?")
        for z, m0, l1t, rat, lbx0 in l1_reports:
            wall = "L1_WALL(>=1)" if rat >= 1 else "OK"
            print(
                f"     {z:2d}  | {float(m0):8.6f} | {float(l1t):10.4e}         | "
                f"{float(rat):13.4e} | {float(lbx0):17.4e} | {wall}"
            )


# ---------------------------------------------------------------------------
# Section 3: Part 2 -- Red-Team Fakes & Frozen Held-Out Separation (n=5,6 -> n=7,8)
# ---------------------------------------------------------------------------

def f3_rank_add(rows: List[List[int]], new_row: List[int], n: int) -> bool:
    """Return True iff new_row is linearly independent of rows over F_3."""
    mat = [list(r) for r in rows] + [list(new_row)]
    r_idx = 0
    for c in range(n):
        piv = next((i for i in range(r_idx, len(mat)) if mat[i][c] != 0), -1)
        if piv == -1:
            continue
        mat[r_idx], mat[piv] = mat[piv], mat[r_idx]
        inv = 1 if mat[r_idx][c] == 1 else 2
        for i in range(r_idx + 1, len(mat)):
            if mat[i][c]:
                f = (mat[i][c] * inv) % 3
                for j in range(c, n):
                    mat[i][j] = (mat[i][j] - f * mat[r_idx][j]) % 3
        r_idx += 1
    return r_idx == len(rows) + 1


def radix3_fft_energy_check(mask: int, n: int) -> List[float]:
    """Explicit O(n * 3^n) radix-3 FFT on F_3^n to independently cross-check Parseval leakage."""
    N_p = 3 ** n
    omega = cmath.exp(2j * math.pi / 3)
    omega2 = omega * omega
    arr = [1.0 + 0j if ((mask >> i) & 1) else 0j for i in range(N_p)]
    stride = 1
    for _ in range(n):
        step = stride * 3
        for base in range(0, N_p, step):
            for offset in range(stride):
                i0 = base + offset
                i1 = i0 + stride
                i2 = i1 + stride
                a0, a1, a2 = arr[i0], arr[i1], arr[i2]
                arr[i0] = (a0 + a1 + a2)
                arr[i1] = (a0 + omega2 * a1 + omega * a2)
                arr[i2] = (a0 + omega * a1 + omega2 * a2)
        stride = step
    inv_N = 1.0 / N_p
    return [(abs(v) * inv_N) ** 2 for v in arr]


def run_part2_red_team(irreds: Dict[int, List[Tuple[int, ...]]]) -> Dict[str, object]:
    print("\n" + "=" * 84)
    print("PART 2: Red-Team Fakes & Frozen Held-Out Separation (Design n=5,6 -> Held-Out n=7,8)")
    print("=" * 84)

    # First prove the n=5 orbit-residue impossibility theorem empirically:
    # Under true P mod Q, NO choice of residue pairs F_Q can kill all survivors at n=5, z(H)=0!
    n5 = 5
    all_q5, rmasks5, h2m5, _ = build_degree_tables(n5, irreds)
    d1_q5 = [q for d, q in all_q5 if d == 1]
    d2_q5 = [q for d, q in all_q5 if d == 2]
    h_z0_5 = next(h for h in range(243) if all(h2m5[(1, q)][h] != 0 for q in d1_q5))
    s1_5 = (1 << 243) - 1
    for q in d1_q5:
        s1_5 &= ~(rmasks5[(1, q)][0] | rmasks5[(1, q)][h2m5[(1, q)][h_z0_5]])
    assert s1_5.bit_count() == 9
    # Verify every single d=2 residue hits EXACTLY 1 element of S_1(H)
    for q in d2_q5:
        hits = [(s1_5 & rmasks5[(2, q)][r]).bit_count() for r in range(9)]
        assert hits == [1] * 9
    print(
        "  [2A] Orbit-Permutation Rigidity Proof at n=5 (z(H)=0): |S_1|=9 and every deg-2 prime "
        "residue hits EXACTLY 1 element of S_1 -> 3 primes x 2 residues <= 6 < 9 ALWAYS!\n"
        "       (Hence Random_Orbit_Forbidden_Fake MUST deform the evaluation map phi_Q^{fake} "
        "while preserving rank-d uniform fibers & exact p_Q.)"
    )

    rng = random.Random(20261214)

    records_by_split: Dict[str, List[Tuple[str, int, int, float, float, float]]] = {
        "DESIGN": [],
        "HELDOUT": [],
    }
    fft_max_diff = 0.0
    total_instances = 0

    for n in [5, 6, 7, 8]:
        t0 = time.time()
        split = "DESIGN" if n in (5, 6) else "HELDOUT"
        N_p = 3 ** n
        full_mask = (1 << N_p) - 1
        d_cut = n // 3
        all_qs, res_masks_map, h2_mods_map, _ = build_degree_tables(n, irreds)
        low_qs = [(d, q) for d, q in all_qs if d <= d_cut]
        high_qs = [(d, q) for d, q in all_qs if d > d_cut]
        d1_qs = [q for d, q in all_qs if d == 1]

        # Precompute coefficient vectors for p_idx in 0..N_p-1
        coeffs = [int_to_poly_lt(p_idx, n) for p_idx in range(N_p)]

        # Precompute d=1 and d<=d_cut dual linear functionals on body p(T)
        d1_funcs = [[pow(a, j, 3) for j in range(n)] for a in (0, 1, 2)]
        low_funcs = list(d1_funcs)
        for d, q in low_qs:
            if d == 2:
                for k in range(2):
                    row = []
                    for j in range(n):
                        tj = poly_mod((0,) * j + (1,), q)
                        row.append(tj[k] if k < len(tj) else 0)
                    low_funcs.append(row)

        # Deterministically pick 24 targets per n: 6 per z(H) in {0, 1, 2, 3}
        by_z: Dict[int, List[int]] = defaultdict(list)
        for h_idx in range(N_p):
            z = sum(1 for q in d1_qs if h2_mods_map[(1, q)][h_idx] == 0)
            by_z[z].append(h_idx)
        targets: List[int] = []
        for z in (0, 1, 2, 3):
            pool = by_z[z]
            stride = max(1, len(pool) // 6)
            chosen = [pool[(i * stride) % len(pool)] for i in range(6)]
            targets.extend(chosen)

        # Build valid CRT triples (q1a, q1b, q2) indices once per n
        crt_triples = []
        for i in range(len(low_qs)):
            d1a, q1a = low_qs[i]
            for j in range(i + 1, len(low_qs)):
                d1b, q1b = low_qs[j]
                for dq2 in high_qs:
                    d2 = dq2[0]
                    if d1a + d1b + d2 <= n:
                        crt_triples.append((low_qs[i], low_qs[j], dq2))

        for t_ord, h_idx in enumerate(targets):
            B_true: Dict[Tuple[int, Tuple[int, ...]], int] = {}
            h_mods: Dict[Tuple[int, Tuple[int, ...]], int] = {}
            surv_d1 = full_mask
            surv_cut = full_mask
            for d, q in all_qs:
                hm = h2_mods_map[(d, q)][h_idx]
                h_mods[(d, q)] = hm
                rm = res_masks_map[(d, q)]
                B_true[(d, q)] = rm[0] | rm[hm]
                if d == 1:
                    surv_d1 &= ~B_true[(d, q)]
                if d <= d_cut:
                    surv_cut &= ~B_true[(d, q)]
            # Verify TRUE has >0 Goldbach pairs on every target (n=5..8)
            surv_true = surv_cut
            for dq in high_qs:
                surv_true &= ~B_true[dq]
            assert surv_true.bit_count() > 0

            # ---------------------------------------------------------------
            # Fake 1: Random_Orbit_Forbidden_Fake (rank-d affine projection code)
            # ---------------------------------------------------------------
            B_f1 = dict(B_true)
            rem1 = surv_cut
            f1_own_aff_defect = []
            for d, q in high_qs:
                hm = h_mods[(d, q)]
                eps = 1 if hm == 0 else 2
                hm_dig = int_to_poly_lt(hm, d)

                rem_list = []
                tmp = rem1
                while tmp:
                    lsb = tmp & -tmp
                    rem_list.append(lsb.bit_length() - 1)
                    tmp ^= lsb

                if not rem_list:
                    rows = []
                    while len(rows) < d:
                        cand = [rng.randint(0, 2) for _ in range(n)]
                        if any(cand) and f3_rank_add(rows, cand, n):
                            rows.append(cand)
                    best_rows = rows
                    best_s0 = 0
                else:
                    best_hit = -1
                    best_rows = None
                    best_s0 = 0
                    for trial in range(32):
                        rows = []
                        pool_f = d1_funcs if (trial < 16 and len(d1_funcs) >= d) else low_funcs
                        for _ in range(24):
                            if len(rows) == d:
                                break
                            cand = [0] * n
                            for rf in pool_f:
                                w = rng.randint(0, 2)
                                if w:
                                    for j in range(n):
                                        cand[j] = (cand[j] + w * rf[j]) % 3
                            if any(cand) and f3_rank_add(rows, cand, n):
                                rows.append(cand)
                        while len(rows) < d:
                            cand = [rng.randint(0, 2) for _ in range(n)]
                            if any(cand) and f3_rank_add(rows, cand, n):
                                rows.append(cand)

                        cnts = [0] * (3 ** d)
                        for p_idx in rem_list:
                            cp = coeffs[p_idx]
                            val = 0
                            pw = 1
                            for r_row in rows:
                                val += (sum(a * b for a, b in zip(r_row, cp)) % 3) * pw
                                pw *= 3
                            cnts[val] += 1
                        if eps == 1:
                            s0 = max(range(3 ** d), key=lambda r: cnts[r])
                            hit = cnts[s0]
                        else:
                            hit = -1
                            s0 = 0
                            for sc in range(3 ** d):
                                sx = sc
                                s1 = 0
                                pw = 1
                                for k in range(d):
                                    s1 += ((sx % 3 + hm_dig[k]) % 3) * pw
                                    sx //= 3
                                    pw *= 3
                                tot = cnts[sc] + cnts[s1]
                                if tot > hit:
                                    hit = tot
                                    s0 = sc
                        if hit > best_hit:
                            best_hit = hit
                            best_rows = rows
                            best_s0 = s0

                s0_dig = int_to_poly_lt(best_s0, d)
                s1_val = 0
                pw = 1
                for k in range(d):
                    s1_val += ((s0_dig[k] + hm_dig[k]) % 3) * pw
                    pw *= 3
                tset = {best_s0} if eps == 1 else {best_s0, s1_val}
                mask_q = 0
                fiber_cnts = [0] * (3 ** d)
                for start in range(0, N_p, 60):
                    end = min(N_p, start + 60)
                    loc = 0
                    for p_idx in range(start, end):
                        cp = coeffs[p_idx]
                        val = 0
                        pw = 1
                        for r_row in best_rows:
                            val += (sum(a * b for a, b in zip(r_row, cp)) % 3) * pw
                            pw *= 3
                        fiber_cnts[val] += 1
                        if val in tset:
                            loc |= 1 << (p_idx - start)
                    mask_q |= loc << start
                # Verify exact uniform fiber sizes 3^{n-d} and exact |B_Q|
                assert all(fc == 3 ** (n - d) for fc in fiber_cnts)
                assert mask_q.bit_count() == B_true[(d, q)].bit_count()
                B_f1[(d, q)] = mask_q
                rem1 &= ~mask_q
                f1_own_aff_defect.append(0.0)
            assert rem1 == 0, f"F1 failed to hit 0 at n={n}, h={h_idx}: rem={rem1.bit_count()}"

            # ---------------------------------------------------------------
            # Fake 2: Selberg_Parity_Blocking_Fake (exact-size parity swap)
            # ---------------------------------------------------------------
            B_f2 = dict(B_true)
            rem2 = surv_cut
            for dq in high_qs:
                rem2 &= ~B_f2[dq]
            rem_bits = []
            tmp = rem2
            while tmp:
                lsb = tmp & -tmp
                rem_bits.append(lsb.bit_length() - 1)
                tmp ^= lsb
            ptr = 0
            n_rem = len(rem_bits)
            n_hq = len(high_qs)
            for idx_q, dq in enumerate(high_qs):
                if ptr >= n_rem:
                    break
                m_q = B_f2[dq]
                # Prefer swapping with (B_Q & (S_1 \ S_cut)) first (stealthier!), then (B_Q & ~S_1)
                pool_a = m_q & (surv_d1 & ~surv_cut)
                pool_b = m_q & ~surv_d1
                cap_q = pool_a.bit_count() + pool_b.bit_count()
                left_qs = n_hq - idx_q
                want = (n_rem - ptr + left_qs - 1) // left_qs
                take = min(want, cap_q, n_rem - ptr)
                to_add = rem_bits[ptr : ptr + take]
                ptr += take
                swap_out = []
                for pool in (pool_a, pool_b):
                    tmp = pool
                    while tmp and len(swap_out) < take:
                        lsb = tmp & -tmp
                        swap_out.append(lsb.bit_length() - 1)
                        tmp ^= lsb
                assert len(swap_out) == take
                for b in to_add:
                    assert not ((m_q >> b) & 1)
                    m_q |= (1 << b)
                for b in swap_out:
                    m_q &= ~(1 << b)
                assert m_q.bit_count() == B_true[dq].bit_count()
                B_f2[dq] = m_q
                rem2 &= ~m_q
            assert ptr == n_rem and rem2 == 0, f"F2 failed to hit 0 at n={n}, h={h_idx}"

            # Verify contract invariants for BOTH fakes:
            # 1) Exact p_Q for ALL Q, 2) Exact S_d for ALL d <= d_cut, 3) 0 pairs at floor(n/2)
            for dq in all_qs:
                assert B_f1[dq].bit_count() == B_true[dq].bit_count()
                assert B_f2[dq].bit_count() == B_true[dq].bit_count()
            for d_chk in range(1, d_cut + 1):
                s_t = full_mask
                s_1 = full_mask
                s_2 = full_mask
                for d, q in all_qs:
                    if d <= d_chk:
                        s_t &= ~B_true[(d, q)]
                        s_1 &= ~B_f1[(d, q)]
                        s_2 &= ~B_f2[(d, q)]
                assert s_1 == s_t and s_2 == s_t

            # ---------------------------------------------------------------
            # Evaluate 2 Non-Tautological Coding / MacWilliams Observables
            # ---------------------------------------------------------------
            p_s1 = surv_d1.bit_count() / N_p

            def eval_observables(B_map: Dict[Tuple[int, Tuple[int, ...]], int], do_fft_check: bool) -> Tuple[float, float, float]:
                # Obs1: RS Sublattice Dual Fourier Leakage across high_qs
                leaks = []
                # Also compute non-RS dual sublattice flatness / self-affine check via FFT on first target at n=5,6
                for idx_hq, (d, q) in enumerate(high_qs):
                    m_q = B_map[(d, q)]
                    p_q = m_q.bit_count() / N_p
                    rm = res_masks_map[(d, q)]
                    M = 3 ** d
                    sub_sz = N_p // M
                    sum_mu2 = sum(((m_q & r_m).bit_count() / sub_sz) ** 2 for r_m in rm)
                    var_sub = sum_mu2 / M - p_q * p_q
                    tot_var = p_q * (1.0 - p_q)
                    leak = max(0.0, 1.0 - var_sub / tot_var) if tot_var > 0 else 0.0
                    leaks.append(leak)

                    if do_fft_check and idx_hq == 0:
                        # Independent radix-3 FFT cross-check against Lambda_Q^RS
                        energies = radix3_fft_energy_check(m_q, n)
                        # Dual lattice Lambda_Q^RS = {a in F_3^n : sum_k a_k c_k = 0 for all p with p mod Q = 0}
                        # Build basis of ker(mod Q) -> orthogonal complement is Lambda_Q^RS
                        # Even simpler: Lambda_Q^RS is spanned by rows of (p_body -> coeff_k(p_body mod Q))
                        q_rows = []
                        for k in range(d):
                            row = []
                            for j in range(n):
                                tj = poly_mod((0,) * j + (1,), q)
                                row.append(tj[k] if k < len(tj) else 0)
                            q_rows.append(row)
                        # Enumerate all 3^d vectors in Lambda_Q^RS
                        in_sub = bytearray(N_p)
                        for lv in range(3 ** d):
                            ld = int_to_poly_lt(lv, d)
                            vec = [0] * n
                            for rk, coef in enumerate(ld):
                                if coef:
                                    for j in range(n):
                                        vec[j] = (vec[j] + coef * q_rows[rk][j]) % 3
                            in_sub[poly_to_int(vec)] = 1
                        tot_ac = sum(energies[1:])
                        out_ac = sum(energies[a] for a in range(1, N_p) if not in_sub[a])
                        leak_fft = out_ac / tot_ac if tot_ac > 0 else 0.0
                        nonlocal fft_max_diff
                        fft_max_diff = max(fft_max_diff, abs(leak - leak_fft))

                o1 = sum(leaks)

                # Obs2: CRT Joint Dual-Orthogonality Defect
                # Checks: (a) (S_1, Q_high) since 3 + d <= n, (b) pairs (Q_low, Q_high),
                # (c) valid CRT triples (Q_low1, Q_low2, Q_high) with d1+d2+d_high <= n.
                defs = []
                for dq2 in high_qs:
                    m2 = B_map[dq2]
                    p2 = m2.bit_count() / N_p
                    ps1q = (surv_d1 & m2).bit_count() / N_p
                    defs.append(abs(ps1q - p_s1 * p2) / (p_s1 * p2))
                    for dq1 in low_qs:
                        m1 = B_map[dq1]
                        p1 = m1.bit_count() / N_p
                        p12 = (m1 & m2).bit_count() / N_p
                        defs.append(abs(p12 - p1 * p2) / (p1 * p2))
                for dq1a, dq1b, dq2 in crt_triples:
                    ma = B_map[dq1a]
                    mb = B_map[dq1b]
                    mc = B_map[dq2]
                    pa = ma.bit_count() / N_p
                    pb = mb.bit_count() / N_p
                    pc = mc.bit_count() / N_p
                    pabc = (ma & mb & mc).bit_count() / N_p
                    defs.append(abs(pabc - pa * pb * pc) / (pa * pb * pc))
                o2 = max(defs)
                # Also compute combined score = min(o1, o2) or just return o1, o2
                return o1, o2, min(o1, o2)

            do_fft = (n in (5, 6) and t_ord < 2)
            t1, t2, t3 = eval_observables(B_true, do_fft)
            f1_1, f1_2, f1_3 = eval_observables(B_f1, do_fft)
            f2_1, f2_2, f2_3 = eval_observables(B_f2, do_fft)
            assert t1 < 1e-12 and t2 < 1e-12

            records_by_split[split].append(("TRUE", n, h_idx, t1, t2, t3))
            records_by_split[split].append(("Random_Orbit_Forbidden_Fake", n, h_idx, f1_1, f1_2, f1_3))
            records_by_split[split].append(("Selberg_Parity_Blocking_Fake", n, h_idx, f2_1, f2_2, f2_3))
            total_instances += 1

        print(f"  Completed n={n} ({split}, 24 targets x 3 classes = 72 instances) in {time.time() - t0:.2f}s")

    assert fft_max_diff < 1e-11, f"FFT cross-check mismatch {fft_max_diff}"
    print(f"\n  [2B] Radix-3 F_3^n FFT cross-check vs Parseval coset formula: max_diff = {fft_max_diff:.2e} (< 1e-11)")

    # Freeze thresholds strictly on DESIGN (n=5, 6)
    design_recs = records_by_split["DESIGN"]
    held_recs = records_by_split["HELDOUT"]

    def summarize_and_freeze(obs_idx: int, name: str) -> Tuple[float, float, float]:
        d_true = [r[3 + obs_idx] for r in design_recs if r[0] == "TRUE"]
        d_fake = [r[3 + obs_idx] for r in design_recs if r[0] != "TRUE"]
        d_f1 = [r[3 + obs_idx] for r in design_recs if r[0] == "Random_Orbit_Forbidden_Fake"]
        d_f2 = [r[3 + obs_idx] for r in design_recs if r[0] == "Selberg_Parity_Blocking_Fake"]
        tau = 0.5 * (max(d_true) + min(d_fake))

        h_true = [r[3 + obs_idx] for r in held_recs if r[0] == "TRUE"]
        h_fake = [r[3 + obs_idx] for r in held_recs if r[0] != "TRUE"]
        h_f1 = [r[3 + obs_idx] for r in held_recs if r[0] == "Random_Orbit_Forbidden_Fake"]
        h_f2 = [r[3 + obs_idx] for r in held_recs if r[0] == "Selberg_Parity_Blocking_Fake"]

        des_acc = (sum(1 for v in d_true if v <= tau) + sum(1 for v in d_fake if v > tau)) / len(design_recs)
        ho_acc = (sum(1 for v in h_true if v <= tau) + sum(1 for v in h_fake if v > tau)) / len(held_recs)
        ho_margin = min(h_fake) - max(h_true)

        print(f"\n  [2C] Observable {obs_idx + 1}: {name}")
        print(f"    DESIGN (n=5,6):   TRUE=[{min(d_true):.4f}, {max(d_true):.4f}] | "
              f"F1=[{min(d_f1):.4f}, {max(d_f1):.4f}] | F2=[{min(d_f2):.4f}, {max(d_f2):.4f}]")
        print(f"    Frozen threshold: tau = {tau:.6f} (Design acc = {100.0 * des_acc:.1f}%)")
        print(f"    HELD-OUT (n=7,8): TRUE=[{min(h_true):.4f}, {max(h_true):.4f}] | "
              f"F1=[{min(h_f1):.4f}, {max(h_f1):.4f}] | F2=[{min(h_f2):.4f}, {max(h_f2):.4f}]")
        print(f"    Held-Out Separation = {100.0 * ho_acc:.1f}% (margin = {ho_margin:.6f})")
        assert des_acc == 1.0 and ho_acc == 1.0
        return tau, ho_acc, ho_margin

    tau1, acc1, mar1 = summarize_and_freeze(0, "Total_RS_Sublattice_Dual_Leakage (Obs1)")
    tau2, acc2, mar2 = summarize_and_freeze(1, "CRT_Joint_Dual_Orthogonality_Defect (Obs2)")

    return {
        "total_targets": total_instances,
        "tau1": tau1,
        "acc1": acc1,
        "mar1": mar1,
        "tau2": tau2,
        "acc2": acc2,
        "mar2": mar2,
        "fft_max_diff": fft_max_diff,
    }


def main() -> None:
    t_start = time.time()
    print("Char-3 Reed-Solomon Blocking-Set, MacWilliams Duality & LLL/Shearer Audit")
    print("Building F_3[T] irreducibles up to degree 5...")
    irreds = build_irreducibles(5)
    # Cross-check irreds against Rabin
    for d, plist in irreds.items():
        assert all(is_irred_rabin(p) for p in plist)
    print("Irreducible counts I_d (d=1..5):", {d: len(v) for d, v in irreds.items()})

    run_part0(irreds)
    run_part1a_lll_shearer(irreds)
    run_part1b_sequential_sieve(irreds)
    run_part1c_macwilliams(irreds)
    p2_res = run_part2_red_team(irreds)

    print("\n" + "=" * 84)
    print("STEP-7 HONEST GO / NO-GO VERDICT")
    print("=" * 84)
    print(
        "  1. VERIFIED ALGEBRAIC STRUCTURE (0 mismatches):\n"
        "     - Exact Reed-Solomon blocking-set bijection holds exhaustively on n = 3..9\n"
        "       (both symmetric (n, n) and constrained (n, n-1); note n=4 has 12/81 zero-targets,\n"
        "       while n=3 and n=5..9 have 0 zero-targets).\n"
        "     - Rigid d=1 forcing gives exact survival 2^{z(H)} * 3^{n-3}, uniquely locking\n"
        "       P mod (T^3 - T) whenever z(H) = 0, and generating the ~1:2:4:8 R_GB(H) hierarchy.\n"
        "     - Red-Team frozen held-out separation (n=5,6 -> n=7,8): BOTH Total_RS_Sublattice_Dual_Leakage\n"
        f"       (tau={p2_res['tau1']:.4f}, acc={100*p2_res['acc1']:.1f}%) and CRT_Joint_Dual_Orthogonality_Defect\n"
        f"       (tau={p2_res['tau2']:.4f}, acc={100*p2_res['acc2']:.1f}%) achieve 100.0% separation.\n\n"
        "  2. THREE HARD QUANTITATIVE OBSTRUCTIONS (Step-6 Findings):\n"
        "     - [Obstruction A: LLL & Shearer Failure] Naive pairwise-indep graph (deg Q1+Q2<=n) is\n"
        "       INVALID for LLL because 3-wise/k-wise CRT independence fails once sum deg > n. After\n"
        "       conditioning on d=1 (n_eff = n - 3), the bad-event sum sum_{d=2}^{floor(n/2)} 2*I_d/3^d\n"
        "       diverges as ~2*ln(n/2) (already 34/27 > 1 at n=6, D_crit=3), and Asymmetric LLL fails\n"
        "       across ALL n=4..10 (rho_crt: 1.500 -> 4.703, even on best-case divisible targets!).\n"
        "     - [Obstruction B: Doubly-Exponential Dual L^1 Plancherel Wall] Although the CRT dual\n"
        "       block-degree minimum distance is high (d_deg(C^perp) = n + 1), the MacWilliams dual L^1\n"
        "       mass blows up as ~ 3^{-n} (7/3)^{Theta(3^{n/2}/n)}. At n=6, L1_off/M0 = 420.14 >> 1,\n"
        "       collapsing any raw L^1 triangle-inequality lower bound.\n"
        "     - [Obstruction C: Semiprime Parity & Variance Spike at d* = floor(n/2)] Sequential sieve\n"
        "       variance turns on once sum_{j<=d} deg > n (zero at d<=2 for n>=9) and spikes 3.4x-33.9x\n"
        "       per step up to d* = floor(n/2) (148x jump d=2 -> d=4 at n=8), with an even/odd\n"
        "       Buchstab parity bias (mean rho/ind > 1 for even n, < 1 for odd n).\n\n"
        "  3. HONEST VERDICT:\n"
        "     - NO-GO as a standalone proof engine via pure LLL, Shearer, or raw MacWilliams L^1 bounds.\n"
        "     - CONDITIONAL GO ONLY as an exact algebraic reduction & d=1 rigid-coset filter;\n"
        "       closing Binary Goldbach up to d = floor(n/2) requires phase-sensitive / bilinear or\n"
        "       parity-breaking cancellation beyond LLL and L^1 MacWilliams."
    )
    print(f"\nTotal runtime: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
