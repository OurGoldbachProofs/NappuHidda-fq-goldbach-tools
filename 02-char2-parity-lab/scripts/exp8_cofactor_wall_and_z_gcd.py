#!/usr/bin/env python3
"""
exp8_cofactor_wall_and_z_gcd.py
Author: nap

Experiment 8:
  (8A) Extend F_2[T] Part58 coprime-wall stratification (g = gcd(a, c) in {1, T, T+1, T^2+T})
       to n = 15 (L = 6) using (k, r1) <-> (l, r2) involution symmetry, and profile
       the near-diagonal cofactor strip m = k + l - n in {1, 2, 3} vs bulk m >= 4
       across n = 10..15.
  (8B) Integer 1+1 Part58 gcd(a, c) | N stratification at L = floor(N^{0.45}) for
       N in {10000, 30000, 60000, 99990}, plus honest probe of F_2[T]-lift parity
       correlation across true integer Goldbach prime pairs p_1 + p_2 = N.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict


def f2_deg(f: int) -> int:
    return f.bit_length() - 1


def f2_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        b >>= 1
    return res


def f2_divmod(a: int, b: int) -> tuple[int, int]:
    db = f2_deg(b)
    q = 0
    while a and f2_deg(a) >= db:
        s = f2_deg(a) - db
        q ^= 1 << s
        a ^= b << s
    return q, a


def f2_gcd(a: int, b: int) -> int:
    while b:
        _, r = f2_divmod(a, b)
        a, b = b, r
    return a


def build_f2_mu(max_deg: int) -> list[int]:
    N = 1 << (max_deg + 1)
    is_irred = [True] * N
    is_irred[0] = False
    is_irred[1] = False
    for d in range(1, max_deg // 2 + 1):
        for p in range(1 << d, 1 << (d + 1)):
            if not is_irred[p]:
                continue
            for q in range(p, 1 << (max_deg - d + 1)):
                prod = f2_mul(p, q)
                if prod < N:
                    is_irred[prod] = False
    primes = []
    for d in range(1, max_deg + 1):
        for p in range(1 << d, 1 << (d + 1)):
            if is_irred[p]:
                primes.append(p)
    mu = [0] * N
    mu[1] = 1
    for p in primes:
        dp = f2_deg(p)
        limit = 1 << (max_deg - dp + 1)
        for m in range(limit - 1, 0, -1):
            if mu[m] != 0:
                pm = f2_mul(m, p)
                if pm < N:
                    mu[pm] = -mu[m]
    return mu


def run_8a() -> None:
    print("=== [8A] F_2[T] Part58 Coprime Wall n=10..15 & Near-Diagonal (k+l-n) Profile ===")
    t0 = time.time()
    MAX_DEG = 15
    mu = build_f2_mu(MAX_DEG)
    h = 0b110  # T^2 + T
    g_list = [0b1, 0b10, 0b11, 0b110]
    g_names = {0b1: "1", 0b10: "T", 0b11: "T+1", 0b110: "T^2+T"}
    gcd_pair = {(r1, r2): f2_gcd(r1, r2) for r1 in g_list for r2 in g_list}

    for n in [10, 11, 12, 13, 14, 15]:
        L = (9 * n) // 20
        N = 1 << n
        base = 1 << n

        by_k_r: dict[int, dict[int, list[int]]] = {}
        for k in range(L + 1, n):
            db = n - k
            buckets = {r: [0] * N for r in g_list}
            for a in range(1 << k, 1 << (k + 1)):
                ma = mu[a]
                if ma == 0:
                    continue
                w = ma * db
                r = f2_gcd(a, h)
                arr = buckets[r]
                for b in range(1 << db, 1 << (db + 1)):
                    arr[f2_mul(a, b) - base] += w
            by_k_r[k] = buckets

        T_by_g = {g: 0 for g in g_list}
        L1_by_g = {g: 0 for g in g_list}
        T_tot = 0
        L1_tot = 0
        diag_g1 = defaultdict(int)
        diag_g1_L1 = defaultdict(int)
        diag_tot = defaultdict(int)

        # Exploit (k, r1) <-> (l, r2) symmetry via involution w -> w ^ h
        for k in range(L + 1, n):
            for l in range(k, n):
                if k + l <= n:
                    continue
                mult = 1 if k == l else 2
                hook_g = {g: 0 for g in g_list}
                for r1 in g_list:
                    ak = by_k_r[k][r1]
                    for r2 in g_list:
                        cl = by_k_r[l][r2]
                        val = 0
                        for w in range(N):
                            val += ak[w] * cl[w ^ h]
                        hook_g[gcd_pair[(r1, r2)]] += val
                hook_tot = sum(hook_g.values())
                T_tot += mult * hook_tot
                L1_tot += mult * abs(hook_tot)
                for g in g_list:
                    vg = hook_g[g]
                    T_by_g[g] += mult * vg
                    L1_by_g[g] += mult * abs(vg)

                m = k + l - n
                bucket = "m=1..3" if m <= 3 else "m>=4"
                diag_g1[bucket] += mult * hook_g[1]
                diag_g1_L1[bucket] += mult * abs(hook_g[1])
                diag_tot[bucket] += mult * hook_tot

        print(
            f"n={n:2d} (L={L}): "
            f"T_tot/2^n={T_tot/N:+.6f}, L1_tot/2^n={L1_tot/N:.6f} | "
            f"g=1: T={T_by_g[1]/N:+.6f}, L1={L1_by_g[1]/N:.6f} "
            f"[near(1..3): T={diag_g1['m=1..3']/N:+.4f}, L1={diag_g1_L1['m=1..3']/N:.4f}; "
            f"bulk(>=4): T={diag_g1['m>=4']/N:+.4f}, L1={diag_g1_L1['m>=4']/N:.4f}] | "
            f"g=T:{T_by_g[0b10]/N:+.4f} g=h:{T_by_g[0b110]/N:+.4f}"
        )

    print(f"Exp 8A completed in {time.time() - t0:.2f}s")


def build_z_sieve(max_n: int) -> tuple[list[int], list[bool]]:
    mu = [0] * (max_n + 1)
    is_prime = [True] * (max_n + 1)
    is_prime[0] = False
    is_prime[1] = False
    mu[1] = 1
    primes = []
    for i in range(2, max_n + 1):
        if is_prime[i]:
            primes.append(i)
            mu[i] = -1
        for p in primes:
            if i * p > max_n:
                break
            is_prime[i * p] = False
            if i % p == 0:
                mu[i * p] = 0
                break
            mu[i * p] = -mu[i]
    return mu, is_prime


def run_8b() -> None:
    print("\n=== [8B] Integer 1+1 Part58 gcd(a, c) | N Split & F_2[T]-Lift Parity Probe ===")
    t0 = time.time()
    MAX_N = 100000
    mu_z, is_prime = build_z_sieve(MAX_N)
    f2_mu = build_f2_mu(17)  # up to 2^17 - 1 (covers N <= 100000)

    def singular_series_z(N: int) -> float:
        c2 = 1.0
        for p in range(3, 500):
            if is_prime[p]:
                c2 *= 1.0 - 1.0 / ((p - 1) ** 2)
        s = 2.0 * c2
        for p in range(3, 500):
            if is_prime[p] and N % p == 0:
                s *= (p - 1.0) / (p - 2.0)
        return s

    for N in [10000, 30000, 60000, 99990]:
        L = int(N ** 0.45)
        # Build G_>(n) split by small gcd buckets of (a, N):
        # For a > L and ab = n <= N, gcd(a, c) always divides N when ab + cd = N.
        # Group g = gcd(a, c) into exact buckets:
        # '1', '2', 'odd_prime_div_N', 'even_gt2', 'odd_comp_gt1'
        divisors_N = [d for d in range(1, N + 1) if N % d == 0]
        # Only track exact g up to feasible buckets by tagging each n with its gcd(a, N) sum:
        # Actually, since gcd(a, c) = gcd(gcd(a, N), gcd(c, N)) and d(N) <= 128:
        arr_by_r: dict[int, list[float]] = {r: [0.0] * (N + 1) for r in divisors_N}
        for a in range(L + 1, N + 1):
            ma = mu_z[a]
            if ma == 0:
                continue
            r = math.gcd(a, N)
            arr = arr_by_r[r]
            max_b = N // a
            for b in range(2, max_b + 1):
                arr[a * b] += ma * math.log(b)

        # Pair convolution at sum N: sum_{n1 = 1}^{N-1} arr[r1][n1] * arr[r2][N - n1]
        T_by_g: dict[int, float] = defaultdict(float)
        # Optimization: group n1 first only for divisors whose array is nonzero
        nz_divs = [r for r in divisors_N if any(x != 0.0 for x in arr_by_r[r])]
        sparse_by_r = {
            r: [(n1, val) for n1, val in enumerate(arr_by_r[r]) if val != 0.0]
            for r in nz_divs
        }
        for idx1, r1 in enumerate(nz_divs):
            sp1 = sparse_by_r[r1]
            for idx2 in range(idx1, len(nz_divs)):
                r2 = nz_divs[idx2]
                a2 = arr_by_r[r2]
                mult = 1.0 if idx1 == idx2 else 2.0
                val = 0.0
                for n1, v1 in sp1:
                    val += v1 * a2[N - n1]
                T_by_g[math.gcd(r1, r2)] += mult * val

        T_tot = sum(T_by_g.values())
        top_g = sorted(T_by_g.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
        T_g1 = T_by_g.get(1, 0.0)
        T_g2 = T_by_g.get(2, 0.0)
        T_gt2 = T_tot - T_g1 - T_g2
        sn = singular_series_z(N)
        print(
            f"N={N:5d} (L={L:3d}, d(N)={len(divisors_N):3d}, S(N)={sn:.4f}): "
            f"T_>/N={T_tot/N:+.5f} | g=1:{T_g1/N:+.5f}, g=2:{T_g2/N:+.5f}, g>2:{T_gt2/N:+.5f} | "
            f"top_g={[(g, round(v/N, 5)) for g, v in top_g]}"
        )

        # F_2[T] lift parity across Goldbach prime pairs p_1 + p_2 = N (p_1, p_2 odd primes)
        pairs = 0
        lift_prod_sum = 0
        lift_sqf = 0
        carry_sum = 0
        for p1 in range(3, N // 2 + 1, 2):
            p2 = N - p1
            if is_prime[p1] and is_prime[p2]:
                m1 = f2_mu[p1]
                m2 = f2_mu[p2]
                pairs += 1
                if m1 != 0 and m2 != 0:
                    lift_sqf += 1
                    lift_prod_sum += m1 * m2
                # Total binary carries in p1 + p2 = N equals (popcount(p1)+popcount(p2)-popcount(N))
                carry_sum += p1.bit_count() + p2.bit_count() - N.bit_count()
        print(
            f"  Goldbach pairs={pairs}, mean_carries={carry_sum/pairs:.2f}, "
            f"F_2-lift_both_sqf={lift_sqf}/{pairs} ({lift_sqf/pairs:.4f} vs 4/9=0.4444), "
            f"mean_mu_F2(p1)*mu_F2(p2)={lift_prod_sum/pairs:+.5f}"
        )

    print(f"Exp 8B completed in {time.time() - t0:.2f}s")


def main() -> None:
    run_8a()
    run_8b()


if __name__ == "__main__":
    main()
