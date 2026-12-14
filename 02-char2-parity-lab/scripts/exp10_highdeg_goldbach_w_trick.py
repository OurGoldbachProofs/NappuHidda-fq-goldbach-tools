#!/usr/bin/env python3
"""
exp10_highdeg_goldbach_w_trick.py
Author: nap

Experiment 10: High-Degree Binary Goldbach W-Unit Part58 Scaling
  (10A) F_2[T] Binary Goldbach P_1 + P_2 = N (P_1, P_2 in M_n, deg N = n - 1):
        Test both W_2 | N and (T^2+T+1) nmid N across n = 10..15 (L = floor(9n/20))
        for W in {1, T(T+1), T(T+1)(T^2+T+1), W_deg<=3}, verifying exact
        Main<=L + T_<=tri + T_>^W == Exact_Lambda and measuring L1_hook^W / (2^n * S_2(N)).
  (10B) Integer 1+1 W-unit scaling W in {1, 2, 6, 30, 210} at N = 99960 (div by 210)
        and N = 99990 (div by 30, 7 nmid N), checking exact Main<=L + T_<=tri + T_>^W == Exact_Lambda
        and 6-bin L1_above^W / S(N).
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


def make_highdeg_target(n: int, div_by_q2: bool) -> int:
    """Construct monic high-degree Goldbach target h of deg n-1 divisible by T(T+1)."""
    W2 = 0b10010  # T(T+1)(T^2+T+1), deg 4
    W1 = 0b110    # T(T+1), deg 2
    if div_by_q2:
        # deg(W2) = 4, cofactor deg = n - 5
        cof = 1 << (n - 5)
        if n >= 7:
            cof ^= 0b101
        return f2_mul(W2, cof)
    else:
        # Ensure (T^2+T) | h and (T^2+T+1) nmid h
        cof = (1 << (n - 3)) ^ 1
        h = f2_mul(W1, cof)
        if f2_divmod(h, 0b111)[1] == 0:
            h ^= 0b110  # add T^2+T (deg 2, invertible mod T^2+T+1)
        return h


def run_10a() -> None:
    print("=== [10A] High-Degree F_2[T] Binary Goldbach (deg N = n-1) W-Unit Scaling ===")
    t0 = time.time()
    MAX_DEG = 15
    mu, primes_by_deg = build_f2_tables(MAX_DEG)
    W_deg3 = f2_mul(0b10010, f2_mul(0b1011, 0b1101))  # T(T+1)(T^2+T+1)(T^3+T+1)(T^3+T^2+1), deg 10
    W_list = [
        ("W_0=1", 0b1),
        ("W_1=T(T+1)", 0b110),
        ("W_2=W_1*(T^2+T+1)", 0b10010),
        ("W_3=prod_{deg<=3}P", W_deg3),
    ]

    for div_q2, label in [(True, "N_A: deg=n-1, W_2 | N"), (False, "N_B: deg=n-1, (T^2+T)|N, Q2 nmid N")]:
        print(f"\n*** Target family {label} ***")
        for n in [10, 11, 12, 13, 14, 15]:
            L = (9 * n) // 20
            N = 1 << n
            base = 1 << n
            h = make_highdeg_target(n, div_q2)
            assert f2_deg(h) == n - 1
            S2 = singular_series_f2(h, primes_by_deg, 13)

            # Build full Lambda(f), G_<=L(f), and per-k upper vectors G_k(f) once per n
            lam_arr = [0] * N
            g_le_arr = [0] * N
            by_k_full: dict[int, list[int]] = {}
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
                    by_k_full[k] = arr

            print(f"\n  n={n} (L={L}, deg N={f2_deg(h)}, S_2(N)={S2:.5f}):")
            for wname, W in W_list:
                good = [
                    1 if (W == 1 or (f2_gcd(base + w, W) == 1 and f2_gcd((base + w) ^ h, W) == 1)) else 0
                    for w in range(N)
                ]
                good_cnt = sum(good)
                exact_lam = 0
                main_le = 0
                for w in range(N):
                    if good[w]:
                        wh = w ^ h
                        exact_lam += lam_arr[w] * lam_arr[wh]
                        main_le += lam_arr[w] * g_le_arr[wh] + lam_arr[wh] * g_le_arr[w] - g_le_arr[w] * g_le_arr[wh]

                T_tot = 0
                L1_tot = 0
                T_le_tri = 0
                for k in range(L + 1, n):
                    ak = by_k_full[k]
                    for l in range(k, n):
                        cl = by_k_full[l]
                        mult = 1 if k == l else 2
                        val = 0
                        for w in range(N):
                            if good[w]:
                                val += ak[w] * cl[w ^ h]
                        if k + l > n:
                            T_tot += mult * val
                            L1_tot += mult * abs(val)
                        else:
                            T_le_tri += mult * val
                assert main_le + T_le_tri + T_tot == exact_lam
                print(
                    f"    {wname:20s} good={good_cnt:5d}/{N}: "
                    f"Lam={exact_lam/N:.3f}, Main={main_le/N:.3f}, T_<=tri={T_le_tri/N:+.3f}, "
                    f"T_>={T_tot/N:+.5f}, L1={L1_tot/N:.5f} ({L1_tot/(N*S2):.3f}*S2)"
                )

    print(f"\nExp 10A completed in {time.time() - t0:.2f}s")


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


def run_10b() -> None:
    print("\n=== [10B] Integer 1+1 Exact Decomposition & W-Scaling up to W = 210 ===")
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

    for N in [99960, 99990]:
        L = int(N ** 0.45)
        sn = singular_series_z(N)
        logN = math.log(N)
        logL = math.log(L)
        nbins = 6
        edges = [logL + (logN - logL) * i / nbins for i in range(nbins + 1)]

        # Precompute exact Lambda(n), G_<=L(n), and G_{bin}(n) once for this N
        lam = [0.0] * (N + 1)
        g_le = [0.0] * (N + 1)
        by_bin = [[0.0] * (N + 1) for _ in range(nbins)]
        for n in range(2, N):
            if is_prime[n]:
                ln = math.log(n)
                p = n
                while p < N:
                    lam[p] = ln
                    p *= n
        for a in range(1, N + 1):
            ma = mu_z[a]
            if ma == 0:
                continue
            if a <= L:
                for m in range(2 * a, N, a):
                    g_le[m] += ma * math.log(m // a)
            else:
                b_idx = min(nbins - 1, int((math.log(a) - logL) / (logN - logL) * nbins))
                arr = by_bin[b_idx]
                for m in range(2 * a, N, a):
                    arr[m] += ma * math.log(m // a)

        print(f"\nN = {N} (L = {L}, S(N) = {sn:.4f}, 7|N={N%7==0}):")
        for W in [1, 2, 6, 30, 210]:
            good = [math.gcd(n, W) == 1 and math.gcd(N - n, W) == 1 for n in range(N + 1)]
            good_cnt = sum(1 for n in range(2, N - 1) if good[n])
            exact_lam = 0.0
            main_le = 0.0
            for n1 in range(2, N - 1):
                if good[n1]:
                    n2 = N - n1
                    exact_lam += lam[n1] * lam[n2]
                    main_le += lam[n1] * g_le[n2] + lam[n2] * g_le[n1] - g_le[n1] * g_le[n2]

            T_tot = 0.0
            L1_above = 0.0
            for i in range(nbins):
                ai = by_bin[i]
                for j in range(i, nbins):
                    aj = by_bin[j]
                    mult = 1.0 if i == j else 2.0
                    val = 0.0
                    for n1 in range(2, N - 1):
                        if good[n1] and ai[n1] != 0.0:
                            val += ai[n1] * aj[N - n1]
                    T_tot += mult * val
                    if edges[i] + edges[j] > logN - 1e-12:
                        L1_above += mult * abs(val)
            assert abs((main_le + T_tot) - exact_lam) < 1e-5
            print(
                f"  W={W:3d} good={good_cnt:5d}/{N}: "
                f"Lam/N={exact_lam/N:.4f}, Main<=L/N={main_le/N:.4f}, "
                f"T_>^W/N={T_tot/N:+.5f}, L1_above^W/N={L1_above/N:.5f} ({L1_above/(N*sn):.4f}*S)"
            )

    print(f"\nExp 10B completed in {time.time() - t0:.2f}s")


def main() -> None:
    run_10a()
    run_10b()


if __name__ == "__main__":
    main()
