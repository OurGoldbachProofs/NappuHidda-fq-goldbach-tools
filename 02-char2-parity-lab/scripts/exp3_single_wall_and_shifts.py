#!/usr/bin/env python3
"""
exp3_single_wall_and_shifts.py
Author: nap

Experiment 3: Exact Part58 Single-Wall T_>(n; h), 2D hook matrix T_{k,l}(n; h)
cancellation, Murty-Vatwani parity sum, and Goldbach analog T_>^{GB}(N) over F_2[T].
"""

from __future__ import annotations

import time
from collections import defaultdict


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


def build_tables(max_deg: int) -> tuple[list[int], list[int], list[list[int]]]:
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

    primes_by_deg: list[list[int]] = [[] for _ in range(max_deg + 1)]
    primes = []
    for d in range(1, max_deg + 1):
        for p in range(1 << d, 1 << (d + 1)):
            if is_irred[p]:
                primes_by_deg[d].append(p)
                primes.append(p)

    lam = [0] * N
    mu = [0] * N
    mu[1] = 1
    for p in primes:
        dp = poly_deg(p)
        pk = p
        while poly_deg(pk) <= max_deg:
            lam[pk] = dp
            pk = poly_mul(pk, p)
        limit = 1 << (max_deg - dp + 1)
        for m in range(limit - 1, 0, -1):
            if mu[m] != 0:
                pm = poly_mul(m, p)
                if pm < N:
                    mu[pm] = -mu[m]

    return mu, lam, primes_by_deg


def singular_series_f2(h: int, primes_by_deg: list[list[int]], max_p_deg: int = 12) -> float:
    """High-precision singular series S_2(h) = prod_{P|h} (1-|P|^-1)^-1 prod_{P nmid h} (1-(|P|-1)^-2)."""
    s = 1.0
    for d in range(1, max_p_deg + 1):
        norm = 1 << d
        for p in primes_by_deg[d]:
            _, rem = poly_divmod(h, p)
            if rem == 0:
                s /= (1.0 - 1.0 / norm)
            else:
                s *= (1.0 - 1.0 / ((norm - 1) ** 2))
    return s


def compute_g_weight(mu: list[int], n: int, L: int) -> list[int]:
    """For each f in M_n, compute G_>(f) = sum_{a | f, a monic, deg(a) > L} mu(a) * deg(f/a)."""
    base = 1 << n
    g_arr = [0] * (1 << n)
    for k in range(L + 1, n + 1):
        db = n - k
        b_start, b_end = 1 << db, 1 << (db + 1)
        a_start, a_end = 1 << k, 1 << (k + 1)
        for a in range(a_start, a_end):
            ma = mu[a]
            if ma == 0:
                continue
            w = ma * db
            if w == 0:
                continue
            for b in range(b_start, b_end):
                f = poly_mul(a, b)
                g_arr[f - base] += w
    return g_arr


def compute_hook_decomp(mu: list[int], n: int, L: int) -> dict[int, list[tuple[int, int]]]:
    """For f in M_n, return map: (f - 2^n) -> list of (deg_a, mu(a) * deg(b)) for deg_a > L."""
    # Too much memory for big n if storing lists, so instead compute per-k vectors for n <= 14!
    base = 1 << n
    by_k: dict[int, list[int]] = {}
    for k in range(L + 1, n + 1):
        arr = [0] * (1 << n)
        db = n - k
        for a in range(1 << k, 1 << (k + 1)):
            ma = mu[a]
            if ma == 0:
                continue
            w = ma * db
            if w == 0:
                continue
            for b in range(1 << db, 1 << (db + 1)):
                arr[poly_mul(a, b) - base] += w
        by_k[k] = arr
    return by_k


def main() -> None:
    t0 = time.time()
    MAX_DEG = 15
    mu, lam, primes_by_deg = build_tables(MAX_DEG)
    print(f"Tables built up to deg {MAX_DEG} in {time.time() - t0:.2f}s")

    shifts = [
        ("T^2+T", 0b110),
        ("(T^2+T)^2", 0b10100),
        ("(T^2+T)^4", 0b100010000),
        ("T^3+T+1", 0b1011),
        ("T(T+1)(T^2+T+1)", 0b11110),
    ]
    s_vals = {name: singular_series_f2(h, primes_by_deg, 13) for name, h in shifts}
    print("\nSingular series S_2(h):")
    for name, _ in shifts:
        print(f"  {name:18s}: S_2 = {s_vals[name]:.6f}, -S_2 = {-s_vals[name]:.6f}")

    # ------------------------------------------------------------------------
    # [3A] Part58 T_>(n; h) / 2^n, N_p(n; h), Murty-Vatwani, and 2-pt Chowla
    # ------------------------------------------------------------------------
    print("\n=== [3A] Part58 Single-Wall T_>(n; h) / 2^n Across n = 10..15 and Shifts ===")
    for n in [10, 11, 12, 13, 14]:
        L = (9 * n) // 20
        N = 1 << n
        base = 1 << n
        by_k = compute_hook_decomp(mu, n, L)
        print(f"\n--- n = {n}, L = {L} (deg a, deg c > {L}, k + l > {n}) ---")
        print(f"  {'Shift':18s} | {'T_>/2^n':>9s} | {'-S_2(h)':>8s} | {'slack':>8s} | {'n^2*Np/2^n':>10s} | {'MV/2^n':>8s} | {'Ch/2^n':>8s} | {'L1_hook':>8s}")
        for sname, h in shifts:
            if h >= base:
                continue
            T_gt = 0
            abs_hook_sum = 0
            hook_mat = defaultdict(int)
            for k in range(L + 1, n + 1):
                ak = by_k[k]
                for l in range(L + 1, n + 1):
                    if k + l <= n:
                        continue
                    cl = by_k[l]
                    val = 0
                    for w in range(N):
                        val += ak[w] * cl[w ^ h]
                    hook_mat[(k, l)] = val
                    T_gt += val
                    abs_hook_sum += abs(val)
            # Also exact prime pairs, MV, Chowla
            np_cnt = 0
            mv = 0
            ch = 0
            for w in range(N):
                f = base + w
                g = f ^ h
                if lam[f] == n and lam[g] == n:
                    np_cnt += 1
                mv += lam[f] * mu[g]
                ch += mu[f] * mu[g]
            t_norm = T_gt / N
            s2 = s_vals[sname]
            slack = t_norm + s2
            print(f"  {sname:18s} | {t_norm:+9.4f} | {-s2:8.4f} | {slack:+8.4f} | "
                  f"{(n*n*np_cnt)/N:10.4f} | {mv/N:+8.4f} | {ch/N:+8.4f} | {abs_hook_sum/N:8.4f}")

            # Print 2D hook matrix for n = 14 on T^2+T and (T^2+T)^2!
            if n == 14 and sname in ("T^2+T", "(T^2+T)^2"):
                print(f"    2D Hook Matrix T_{{k,l}}(14; {sname}) / 2^14 (k={L+1}..{n-1}, l={L+1}..{n-1}):")
                ks = list(range(L + 1, n))
                hdr = "      k\\l | " + " ".join(f"{l:7d}" for l in ks)
                print(hdr)
                for k in ks:
                    row = f"      {k:3d} | " + " ".join(
                        f"{hook_mat[(k, l)]/N:+7.3f}" if k + l > n else "      ."
                        for l in ks
                    )
                    print(row)
                # Sum by antidiagonal k + l
                anti = defaultdict(int)
                for (k, l), v in hook_mat.items():
                    anti[k + l] += v
                print("    Antidiagonal sums (k+l): " +
                      ", ".join(f"{s}:{anti[s]/N:+.4f}" for s in sorted(anti) if s < 2 * n))

    # ------------------------------------------------------------------------
    # [3B] Binary Goldbach F + G = N in F_2[T]: Equal-Deg Moving-Shift & Strict-Deg
    # Check T_>^{GB}(N) (ab + cd = N with ab < 2^n, cd in M_n) for N = N_0^2 vs generic N!
    # Also check WHY N(0), N(1) dictate parity-pair obstruction at q = 2!
    # ------------------------------------------------------------------------
    print("\n=== [3B] Binary Goldbach Wall & Strict-Degree R_2(N) over F_2[T] (n = 12) ===")
    n = 12
    N = 1 << n
    base = 1 << n
    L = (9 * n) // 20
    by_k = compute_hook_decomp(mu, n, L)
    # Also compute unweighted-monic-sum G_lt for 1 <= f < 2^n (deg < n)
    # Wait: equal-deg Goldbach F + G = h (F, G in M_n, h nonzero deg < n) IS [3A] since f ^ g = h!
    # Look at strict-degree N in M_12: F in F_2[T]_{<12} \ {0}, G = N ^ F in M_12.
    # For N to allow deg>=2 irreducibles F and G: since P(0)=P(1)=1 for all primes of deg >= 2,
    # if N(0)=0 and N(1)=0 (i.e. (T^2+T) | N!), BOTH F and G=N+F stay coprime to T(T+1)!
    targets = [
        ("T^12", 1 << 12),
        ("(T^6+T+1)^2 [(T^2+T)|/-N]", ((1 << 6) ^ 0b11) * 0),  # placeholder fixed below
        ("T^12+T^2+T [(T^2+T)|N? no]", 0),
    ]
    # Construct crisp representative targets in M_12:
    t_list = [
        ("N=(T(T+1)*(T^5+T^2+1))^2 [sq, (T^2+T)|N]", None),
        ("N=T^12+T^10+T^2+T? [check]", 0b1010000000110),
        ("N=T^12+T^2+T", 0b1000000000110),
        ("N=T^12+T^3+T^2+T+1", 0b1000000001111),
        ("N=(T^6+T^3+T^2+T+1)^2 [(T^2+T)|/-N]", None),
        ("N=(T^6+T+1)^2", None),
    ]
    # Fix exact polys:
    def sq(x: int) -> int:
        r, b = 0, 0
        while x:
            if x & 1:
                r |= (1 << (2 * b))
            x >>= 1; b += 1
        return r

    N_div = sq(0b110 * 0)  # compute poly_mul(0b110, 0b10101)
    # Let's define clean targets of degree 12:
    p_6_t01 = poly_mul(0b110, 0b10101)  # deg 2 * deg 4 = deg 6, divisible by T(T+1)
    # Note (p_6_t01)^2 = deg 12 divisible by T^2(T+1)^2!
    clean_targets = [
        ("T^12 [T|N, (T+1)|/-N]", 1 << 12),
        ("(T(T+1)(T^4+T+1))^2 [sq, (T^2+T)|N]", sq(poly_mul(0b110, 0b10011))),
        ("(T^6+T+1)^2 [sq, (T^2+T)|/-N]", sq(0b1000011)),
        ("T^12+T^6+T^4+T^2 [sq, (T^2+T)|N]", 0b1000001010100),
        ("T^12+T^5+T^2+T+1 [nsq, (T^2+T)|N]", 0b1000000100111),
        ("T^12+T+1 [irred, (T^2+T)|/-N]", 0b1000000000011),
    ]
    print(f"  {'Target N (deg 12)':38s} | {'N%T':>3s} | {'N%(T+1)':>7s} | {'S_2(N)':>7s} | {'R2/2^12':>7s} | {'MV/2^12':>8s} | {'Np(str)':>7s}")
    for tname, Np in clean_targets:
        n0 = Np & 1
        n1 = bin(Np).count("1") & 1
        s2 = singular_series_f2(Np, primes_by_deg, 12)
        r2 = 0
        mv = 0
        np_s = 0
        for F in range(1, base):
            G = Np ^ F
            r2 += lam[F] * lam[G]
            mv += lam[F] * mu[G]
            if lam[G] == n and lam[F] == poly_deg(F):
                np_s += 1
        print(f"  {tname:38s} | {n0:3d} | {n1:7d} | {s2:7.4f} | {r2/N:7.4f} | {mv/N:+8.4f} | {np_s:7d}")


if __name__ == "__main__":
    main()
