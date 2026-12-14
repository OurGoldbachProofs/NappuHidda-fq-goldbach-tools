#!/usr/bin/env python3
"""
exp11_omega_profile_and_vaughan_w.py
Author: nap

Experiment 11: Exact (Omega(f), Omega(g)) Sign-Structure Audit of W-Tricked Part58
  (11A) Over F_2[T] (n = 12, 14, 15, high-deg Goldbach target N_A with W_2 | N_A, L = floor(9n/20)):
        Stratify T_>^W(n; N_A) by (Omega(f), Omega(f + N_A)) for W = 1 vs W_2 = T(T+1)(T^2+T+1).
        Verify Chen/Selberg semiprime positivity: (Omega=2, Omega=2) yields G_>*G_> > 0.
  (11B) Over Z Binary Goldbach (N = 99960, L = 177):
        Stratify T_>^W(N) by (Omega(n1), Omega(N - n1)) for W = 1, 30, 210, exposing how
        W-unit pre-sieving eliminates Omega >= 4 noise and isolates the semiprime wall.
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


def build_f2_mu_omega(max_deg: int) -> tuple[list[int], list[int]]:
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
    omega = [0] * N  # big Omega (with multiplicity)
    mu[1] = 1
    for p in primes:
        dp = f2_deg(p)
        limit = 1 << (max_deg - dp + 1)
        for m in range(limit - 1, 0, -1):
            if mu[m] != 0:
                pm = f2_mul(m, p)
                if pm < N:
                    mu[pm] = -mu[m]
        # Compute big Omega via prime powers
        pk = p
        while f2_deg(pk) <= max_deg:
            step_lim = 1 << (max_deg - f2_deg(pk) + 1)
            for m in range(1, step_lim):
                omega[f2_mul(m, pk)] += 1
            pk = f2_mul(pk, p)
    return mu, omega


def make_na(n: int) -> int:
    W2 = 0b10010
    cof = 1 << (n - 5)
    if n >= 7:
        cof ^= 0b101
    return f2_mul(W2, cof)


def run_11a() -> None:
    print("=== [11A] F_2[T] High-Deg Goldbach T_>^W Stratified by (Omega(f), Omega(f+N)) ===")
    t0 = time.time()
    MAX_DEG = 15
    mu, omega = build_f2_mu_omega(MAX_DEG)
    W2 = 0b10010  # T(T+1)(T^2+T+1)

    for n in [12, 14, 15]:
        L = (9 * n) // 20
        N = 1 << n
        base = 1 << n
        h = make_na(n)

        # Build G_>_strict(f) for each k > L and sum hooks k+l > n per (omega1, omega2)
        # Wait: sum_{k+l > n} G_k(f) * G_l(f+h) at fixed f depends ONLY on f; let's check both
        # hook-wall total (sum_{k+l>n} G_k G_l) and full G_>^2 per (Omega(f), Omega(f+h)).
        by_k = {}
        g_gt_full = [0] * N
        for k in range(L + 1, n):
            db = n - k
            arr = [0] * N
            for a in range(1 << k, 1 << (k + 1)):
                ma = mu[a]
                if ma == 0:
                    continue
                wv = ma * db
                for b in range(1 << db, 1 << (db + 1)):
                    idx = f2_mul(a, b) - base
                    arr[idx] += wv
                    g_gt_full[idx] += wv
            by_k[k] = arr

        # Compute pointwise strict-wall sum S_strict(w) = sum_{k+l > n} G_k(w) * G_l(w^h)
        s_strict = [0] * N
        for k in range(L + 1, n):
            ak = by_k[k]
            for l in range(L + 1, n):
                if k + l <= n:
                    continue
                cl = by_k[l]
                for w in range(N):
                    av = ak[w]
                    if av:
                        s_strict[w] += av * cl[w ^ h]

        print(f"\n--- n = {n} (L = {L}, deg N_A = {f2_deg(h)}) ---")
        for wname, W in [("W=1", 0b1), ("W_2=T(T+1)(T^2+T+1)", W2)]:
            cells = defaultdict(int)
            cell_cnt = defaultdict(int)
            tot_strict = 0
            for w in range(N):
                f1 = base + w
                f2 = base + (w ^ h)
                if W != 1 and (f2_gcd(f1, W) != 1 or f2_gcd(f2, W) != 1):
                    continue
                o1 = min(omega[f1], 5)
                o2 = min(omega[f2], 5)
                key = (min(o1, o2), max(o1, o2))
                val = s_strict[w]
                cells[key] += val
                cell_cnt[key] += 1
                tot_strict += val
            top = sorted(cells.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
            print(f"  {wname:20s}: T_>^W/2^n = {tot_strict/N:+.5f}")
            for (a, b), val in top:
                lbl = f"({a},{b if b < 5 else '>=5'})"
                print(f"    Omega={lbl:8s}: cnt={cell_cnt[(a,b)]:5d}, contrib/2^n={val/N:+.5f}")

    print(f"\nExp 11A completed in {time.time() - t0:.2f}s")


def build_z_mu_omega(max_n: int) -> tuple[list[int], list[int], list[bool]]:
    mu = [0] * (max_n + 1)
    omega = [0] * (max_n + 1)
    spf = [0] * (max_n + 1)
    is_prime = [True] * (max_n + 1)
    is_prime[0] = False
    is_prime[1] = False
    mu[1] = 1
    primes = []
    for i in range(2, max_n + 1):
        if is_prime[i]:
            primes.append(i)
            mu[i] = -1
            omega[i] = 1
            spf[i] = i
        for p in primes:
            ip = i * p
            if ip > max_n:
                break
            is_prime[ip] = False
            spf[ip] = p
            omega[ip] = omega[i] + 1
            if i % p == 0:
                mu[ip] = 0
                break
            mu[ip] = -mu[i]
    return mu, omega, is_prime


def run_11b() -> None:
    print("\n=== [11B] Integer 1+1 N=99960 (L=177) T_>^W Stratified by (Omega(n1), Omega(n2)) ===")
    t0 = time.time()
    N = 99960
    L = int(N ** 0.45)
    mu_z, omega_z, _ = build_z_mu_omega(N)

    g_gt = [0.0] * (N + 1)
    for a in range(L + 1, N + 1):
        ma = mu_z[a]
        if ma == 0:
            continue
        for m in range(2 * a, N, a):
            g_gt[m] += ma * math.log(m // a)

    for W in [1, 30, 210]:
        cells = defaultdict(float)
        cell_cnt = defaultdict(int)
        tot = 0.0
        for n1 in range(2, N - 1):
            n2 = N - n1
            if W != 1 and (math.gcd(n1, W) != 1 or math.gcd(n2, W) != 1):
                continue
            o1 = min(omega_z[n1], 5)
            o2 = min(omega_z[n2], 5)
            key = (min(o1, o2), max(o1, o2))
            val = g_gt[n1] * g_gt[n2]
            cells[key] += val
            cell_cnt[key] += 1
            tot += val
        top = sorted(cells.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
        print(f"\n  W = {W:3d}: T_>^W / N = {tot / N:+.5f}")
        for (a, b), val in top:
            lbl = f"({a},{b if b < 5 else '>=5'})"
            print(f"    Omega={lbl:8s}: cnt={cell_cnt[(a,b)]:5d}, contrib/N={val/N:+.5f}")

    print(f"\nExp 11B completed in {time.time() - t0:.2f}s")


def main() -> None:
    run_11a()
    run_11b()


if __name__ == "__main__":
    main()
