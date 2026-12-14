#!/usr/bin/env python3
"""
exp9_w_trick_single_wall.py
Author: nap

Experiment 9: W-Trick Pre-Sieving Inside Part58 Single-Wall Reduction
  (9A) F_2[T] (n = 10..15, h = T^2+T, L = floor(9n/20)):
       Compare unrestricted Part58 (W = 1) vs W-unit subspace restrictions
       W = T(T+1) and W = T(T+1)(T^2+T+1) where both f and f+h are coprime to W
       (eliminating all small prime divisors g | W from ab + cd = h without losing primes deg >= 3).
       Report exact T_>^W / MainTerm_W and L1_hook^W / MainTerm_W.
  (9B) Integer 1+1 (N in {30000, 60000, 99990}, all multiples of 30, L = floor(N^{0.45})):
       Compare W = 1, 2, 6, 30 unit subspaces (gcd(n1, W) = gcd(n2, W) = 1),
       measuring T_>^W / MainTerm_W and 6-bin L1_above^W / MainTerm_W.
"""

from __future__ import annotations

import math
import time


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


def build_f2_tables(max_deg: int) -> tuple[list[int], list[list[int]]]:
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
    primes_by_deg: list[list[int]] = [[] for _ in range(max_deg + 1)]
    primes = []
    for d in range(1, max_deg + 1):
        for p in range(1 << d, 1 << (d + 1)):
            if is_irred[p]:
                primes_by_deg[d].append(p)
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
    return mu, primes_by_deg


def singular_series_f2(h: int, primes_by_deg: list[list[int]], max_p_deg: int = 14) -> float:
    s = 1.0
    for d in range(1, max_p_deg + 1):
        norm = 1 << d
        for p in primes_by_deg[d]:
            _, rem = f2_divmod(h, p)
            if rem == 0:
                s /= (1.0 - 1.0 / norm)
            else:
                s *= (1.0 - 1.0 / ((norm - 1) ** 2))
    return s


def run_9a() -> None:
    print("=== [9A] F_2[T] W-Unit Subspace Part58 Single-Wall Reduction (h = T^2+T, n = 10..15) ===")
    t0 = time.time()
    MAX_DEG = 15
    mu, primes_by_deg = build_f2_tables(MAX_DEG)
    h = 0b110  # T(T+1)
    S2_h = singular_series_f2(h, primes_by_deg, 13)
    W_list = [
        ("W=1", 0b1),
        ("W=T(T+1)", 0b110),
        ("W=T(T+1)(T^2+T+1)", 0b10010),
    ]
    print(f"Unrestricted S_2(T^2+T) = {S2_h:.6f}\n")

    for wname, W in W_list:
        print(f"--- {wname} ---")
        for n in [10, 11, 12, 13, 14, 15]:
            L = (9 * n) // 20
            N = 1 << n
            base = 1 << n
            good = [
                1 if (W == 1 or (f2_gcd(base + w, W) == 1 and f2_gcd((base + w) ^ h, W) == 1)) else 0
                for w in range(N)
            ]
            good_cnt = sum(good)

            # Build exact Lambda(f) and G_<=L(f) to cross-check pointwise identity
            lam_arr = [0] * N
            g_le_arr = [0] * N
            by_k: dict[int, list[int]] = {}
            for k in range(0, n):
                db = n - k
                arr = [0] * N
                for a in range(1 << k, 1 << (k + 1)):
                    ma = mu[a]
                    if ma == 0:
                        continue
                    w_val = ma * db
                    for b in range(1 << db, 1 << (db + 1)):
                        idx = f2_mul(a, b) - base
                        lam_arr[idx] += w_val
                        if k <= L:
                            g_le_arr[idx] += w_val
                        else:
                            arr[idx] += w_val
                if k > L:
                    by_k[k] = arr

            if W != 1:
                for arr in by_k.values():
                    for w in range(N):
                        if not good[w]:
                            arr[w] = 0

            exact_lam = 0
            main_le = 0
            for w in range(N):
                if good[w]:
                    wh = w ^ h
                    exact_lam += lam_arr[w] * lam_arr[wh]
                    main_le += lam_arr[w] * g_le_arr[wh] + lam_arr[wh] * g_le_arr[w] - g_le_arr[w] * g_le_arr[wh]

            T_tot = 0
            L1_tot = 0
            for k in range(L + 1, n):
                ak = by_k[k]
                for l in range(k, n):
                    if k + l <= n:
                        continue
                    cl = by_k[l]
                    mult = 1 if k == l else 2
                    val = 0
                    for w in range(N):
                        if good[w]:
                            val += ak[w] * cl[w ^ h]
                    T_tot += mult * val
                    L1_tot += mult * abs(val)

            # Check also the exact lower triangle k + l <= n of G_> * G_>
            T_le_tri = 0
            for k in range(L + 1, n):
                ak = by_k[k]
                for l in range(k, n):
                    if k + l > n:
                        continue
                    cl = by_k[l]
                    mult = 1 if k == l else 2
                    val = 0
                    for w in range(N):
                        if good[w]:
                            val += ak[w] * cl[w ^ h]
                    T_le_tri += mult * val
            assert main_le + T_le_tri + T_tot == exact_lam

            print(
                f"  n={n:2d} (L={L}, good={good_cnt}/{N}): "
                f"Lam={exact_lam/N:.3f}, Main<=L={main_le/N:.3f}, T_<=tri={T_le_tri/N:+.3f}, "
                f"T_>^W/2^n={T_tot/N:+.5f}, L1_hook^W/2^n={L1_tot/N:.5f} ({L1_tot/(N*S2_h):.3f}*S2)"
            )
    print(f"\nExp 9A completed in {time.time() - t0:.2f}s")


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


def run_9b() -> None:
    print("\n=== [9B] Integer 1+1 W-Unit Subspace Part58 Wall (W in {1, 2, 6, 30}) ===")
    t0 = time.time()
    MAX_N = 100000
    mu_z, is_prime = build_z_sieve(MAX_N)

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

    for N in [30000, 60000, 99990]:
        L = int(N ** 0.45)
        sn = singular_series_z(N)
        logN = math.log(N)
        logL = math.log(L)
        nbins = 6
        edges = [logL + (logN - logL) * i / nbins for i in range(nbins + 1)]
        # Map every integer a in (L, N] to its bin 0..5
        bin_of = [-1] * (N + 1)
        for a in range(L + 1, N + 1):
            la = math.log(a)
            b_idx = min(nbins - 1, int((la - logL) / (logN - logL) * nbins))
            bin_of[a] = b_idx

        print(f"\nN = {N} (L = {L}, S(N) = {sn:.4f}):")
        for W in [1, 2, 6, 30]:
            # Because N is divisible by 30, gcd(n1, W) == 1 iff gcd(N - n1, W) == 1.
            # Notice primes > 5 have gcd(p, W) == 1, so MainTerm normalized by N remains S(N)!
            good = [math.gcd(n, W) == 1 for n in range(N + 1)]
            by_bin = [[0.0] * (N + 1) for _ in range(nbins)]
            for a in range(L + 1, N + 1):
                ma = mu_z[a]
                if ma == 0 or not good[a]:
                    continue
                arr = by_bin[bin_of[a]]
                step = a
                for m in range(2 * a, N, step):
                    if good[m]:
                        arr[m] += ma * math.log(m // a)

            T_tot = 0.0
            L1_above = 0.0
            for i in range(nbins):
                ai = by_bin[i]
                for j in range(i, nbins):
                    # Check whether min edge_i + min edge_j > log(N) -> always ac > N,
                    # or evaluate ALL bins strictly with ac > N?
                    # Follow Exp 5 rule: midpoint or pair exact contribution vs 6-bin matrix:
                    aj = by_bin[j]
                    mult = 1.0 if i == j else 2.0
                    val = 0.0
                    for n1 in range(2, N - 1):
                        if good[n1] and ai[n1] != 0.0:
                            val += ai[n1] * aj[N - n1]
                    T_tot += mult * val
                    if edges[i] + edges[j] > logN - 1e-12:
                        L1_above += mult * abs(val)

            print(
                f"  W={W:2d}: T_>^W/N={T_tot/N:+.5f} ({T_tot/(N*sn):+.3f}*S), "
                f"L1_above^W/N={L1_above/N:.5f} ({L1_above/(N*sn):.3f}*S)"
            )

    print(f"\nExp 9B completed in {time.time() - t0:.2f}s")


def main() -> None:
    run_9a()
    run_9b()


if __name__ == "__main__":
    main()
