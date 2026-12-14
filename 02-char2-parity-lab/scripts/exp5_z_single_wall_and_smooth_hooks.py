#!/usr/bin/env python3
"""
exp5_z_single_wall_and_smooth_hooks.py
Author: nap

Experiment 5:
  (5A) Translate the Part58 Single-Wall Reduction from F_2[T] to Integer Binary Goldbach (1+1)
       at L = N^{9/20} (unconditional under Bombieri-Vinogradov):
       Verify the exact 4-piece decomposition Lambda*Lambda = (Lam*Lam_<= + Lam_<=*Lam - Lam_<=*Lam_<=) + T_<= + T_>
       and inspect the integer 2D log-hook matrix T_{u,v}^Z(N) for checkerboard cancellation.
  (5B) Test smooth cutoff phi(k/n) inside F_2[T] Part58 (n = 14) to measure hook L^1 compression.
  (5C) Probe coupled 4-power Goldbach / twin pairs f, f + H_0^4 sharing identical (f', D^(2)f).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict


def z_sieve_lam_mu(N_max: int) -> tuple[list[float], list[int], list[bool]]:
    is_prime = [True] * (N_max + 1)
    is_prime[0] = is_prime[1] = False
    mu = [1] * (N_max + 1)
    lam = [0.0] * (N_max + 1)
    for p in range(2, N_max + 1):
        if is_prime[p]:
            lp = math.log(p)
            for m in range(p * p, N_max + 1, p):
                is_prime[m] = False
            for m in range(p, N_max + 1, p):
                mu[m] = -mu[m]
            p2 = p * p
            for m in range(p2, N_max + 1, p2):
                mu[m] = 0
            pk = p
            while pk <= N_max:
                lam[pk] = lp
                pk *= p
    mu[0] = 0
    return lam, mu, is_prime


def z_singular_series(N: int, primes_small: list[int]) -> float:
    """2 * prod_{p>2} (1 - 1/(p-1)^2) * prod_{p|N, p>2} (p-1)/(p-2)."""
    C2 = 0.6601618158468696  # Hardy-Littlewood twin-prime constant prod_{p>=3} (1 - 1/(p-1)^2)
    s = 2.0 * C2
    for p in primes_small:
        if p > 2 and N % p == 0:
            s *= (p - 1.0) / (p - 2.0)
    return s


def test_5a_z_single_wall() -> None:
    print("=== [5A] Translating Part58 Single-Wall Reduction to Integer Goldbach (1+1) ===")
    N_LIST = [10000, 30000, 60000, 99990]
    N_MAX = max(N_LIST)
    lam, mu, is_prime = z_sieve_lam_mu(N_MAX)
    primes_small = [p for p in range(2, 400) if is_prime[p]]

    for N in N_LIST:
        L = int(N ** 0.45)
        W = N / (math.log(N) ** 2)  # ac > W wall threshold (also test ac > N directly)
        # Precompute exact G_le[m] and G_gt[m] for 1 <= m < N so G_le + G_gt == lam[m]
        g_le = [0.0] * N
        g_gt = [0.0] * N
        # Also track hook decomposition by dyadic/quantile log-bin of divisor a > L
        n_bins = 6
        logL = math.log(L)
        logN = math.log(N)
        bin_gt = [[0.0] * N for _ in range(n_bins)]

        for a in range(1, N):
            ma = mu[a]
            if ma == 0:
                continue
            b_max = (N - 1) // a
            if a <= L:
                for b in range(1, b_max + 1):
                    g_le[a * b] += ma * math.log(b)
            else:
                idx = min(n_bins - 1, int(n_bins * (math.log(a) - logL) / max(1e-9, logN - logL)))
                for b in range(1, b_max + 1):
                    val = ma * math.log(b)
                    g_gt[a * b] += val
                    bin_gt[idx][a * b] += val

        # Sanity check: g_le[m] + g_gt[m] == lam[m] for all m in 1..N-1
        max_id_err = max(abs((g_le[m] + g_gt[m]) - lam[m]) for m in range(1, N))
        assert max_id_err < 1e-9, f"Identity error {max_id_err}"

        # Compute exact Goldbach sum R_2, low pieces, and wall T_> (splitting ac <= N vs ac > N via direct divisor wall?)
        # Notice: bin_gt splits G_gt by log(a) in (0.45, 1.0]!
        # Let's compute exact 2D hook matrix H_{i,j} = sum_{m+k=N} bin_gt[i][m] * bin_gt[j][k]
        # Note: a in bin i corresponds to log(a)/log(N) in [0.45 + 0.55*i/6, 0.45 + 0.55*(i+1)/6]
        # So the wall condition log(a) + log(c) > log(N) is roughly i + j >= wall_idx, or we can compute exact ac > N!
        R2 = sum(lam[m] * lam[N - m] for m in range(1, N))
        S_LL = sum(lam[m] * g_le[N - m] for m in range(1, N))
        S_le_le = sum(g_le[m] * g_le[N - m] for m in range(1, N))
        T_gg = sum(g_gt[m] * g_gt[N - m] for m in range(1, N))

        # Exact bin matrix H_{i,j}
        H = [[0.0] * n_bins for _ in range(n_bins)]
        for i in range(n_bins):
            bi = bin_gt[i]
            for j in range(n_bins):
                bj = bin_gt[j]
                H[i][j] = sum(bi[m] * bj[N - m] for m in range(1, N))

        # Approximate below-wall (midpoints <= logN) vs above-wall (midpoints > logN)
        t_above = 0.0
        t_below = 0.0
        l1_above = 0.0
        for i in range(n_bins):
            frac_i = 0.45 + 0.55 * (i + 0.5) / n_bins
            for j in range(n_bins):
                frac_j = 0.45 + 0.55 * (j + 0.5) / n_bins
                if frac_i + frac_j > 1.0:
                    t_above += H[i][j]
                    l1_above += abs(H[i][j])
                else:
                    t_below += H[i][j]

        S_N = z_singular_series(N, primes_small)
        print(f"\nN={N:6d} (L={L:4d}, S(N)={S_N:.4f}):")
        print(f"  R2/N={R2/N:.4f}, 2*Lam*G_le/N={2*S_LL/N:.4f}, G_le*G_le/N={S_le_le/N:.4f}, "
              f"2*Lam*G_le - G_le*G_le = {(2*S_LL - S_le_le)/N:.4f}")
        print(f"  T_gg/N={T_gg/N:+.4f} (below_wall/N={t_below/N:+.4f}, above_wall/N={t_above/N:+.4f}, "
              f"L1_above/N={l1_above/N:.4f} vs S(N)={S_N:.4f})")
        if N == 99990:
            print("  2D Integer Log-Hook Matrix H_{i,j}/N (bin i,j in 0..5 spanning [0.45, 1.00]*log N):")
            for i in range(n_bins):
                print("    " + " ".join(f"{H[i][j]/N:+7.3f}" for j in range(n_bins)))


def test_5b_f2_smooth_hooks() -> None:
    print("\n=== [5B] Smooth Divisor Cutoff Compression on F_2[T] Part58 Hooks (n = 14) ===")
    n = 14
    N = 1 << n
    base = 1 << n
    # Sieve mu up to deg 14
    def poly_deg(f: int) -> int: return f.bit_length() - 1
    def poly_mul(a: int, b: int) -> int:
        r = 0
        while b:
            if b & 1: r ^= a
            a <<= 1; b >>= 1
        return r
    is_irred = [True] * (2 * N); is_irred[0] = is_irred[1] = False
    for d in range(1, n // 2 + 1):
        for p in range(1 << d, 1 << (d + 1)):
            if is_irred[p]:
                for q in range(p, 1 << (n - d + 1)):
                    pr = poly_mul(p, q)
                    if pr < 2 * N: is_irred[pr] = False
    primes = [p for p in range(2, 2 * N) if is_irred[p]]
    mu = [0] * (2 * N); mu[1] = 1
    for p in primes:
        dp = poly_deg(p)
        for m in range((1 << (n - dp + 1)) - 1, 0, -1):
            if mu[m]:
                pm = poly_mul(m, p)
                if pm < 2 * N: mu[pm] = -mu[m]

    by_k: dict[int, list[int]] = {}
    for k in range(0, n + 1):
        arr = [0] * N
        db = n - k
        for a in range(1 << k, 1 << (k + 1)):
            ma = mu[a]
            if ma == 0 or db == 0:
                continue
            w = ma * db
            for b in range(1 << db, 1 << (db + 1)):
                arr[poly_mul(a, b) - base] += w
        by_k[k] = arr

    h = 0b110  # T^2 + T
    # Compare hard cutoff L = 6 (weight w(k) = 1 for k > 6) vs smooth ramp w(k) over [5, 8]:
    # Wait: by definition G(f) = sum_{k=0}^n by_k[k][f] = Lambda(f)!
    # Take low-cutoff smoother: phi(k) = 0 (k <= 4), 1/4 (k=5), 1/2 (k=6), 3/4 (k=7), 1 (k>=8)
    # Then complement 1 - phi(k) is smooth low part (still <= deg 7)!
    def eval_weighted_wall(name: str, weights: list[float]) -> None:
        assert len(weights) == n + 1
        # Wall: weighted sum over all (k, l) with w[k]*w[l] != 0
        # Wait: separate high-high sum_{k,l} w[k] w[l] T_{k,l} into k+l <= n vs k+l > n,
        # AND compute L1 norm over k,l vs antidiagonal-summed L1!
        l1_cell = 0.0
        l1_anti = 0.0
        tot = 0.0
        anti = defaultdict(float)
        for k in range(n + 1):
            if weights[k] == 0:
                continue
            ak = by_k[k]
            for l in range(n + 1):
                if weights[l] == 0 or k + l <= n:
                    continue
                cl = by_k[l]
                val = weights[k] * weights[l] * sum(ak[w] * cl[w ^ h] for w in range(N))
                l1_cell += abs(val)
                tot += val
                anti[k + l] += val
        l1_anti = sum(abs(v) for v in anti.values())
        print(f"  {name:32s}: T_>/2^14={tot/N:+.4f}, L1_cell/2^14={l1_cell/N:.4f}, L1_antidiag/2^14={l1_anti/N:.4f}")

    w_hard = [0.0 if k <= 6 else 1.0 for k in range(n + 1)]
    w_ramp = [0.0] * (n + 1)
    for k in range(n + 1):
        if k <= 4: w_ramp[k] = 0.0
        elif k == 5: w_ramp[k] = 0.25
        elif k == 6: w_ramp[k] = 0.50
        elif k == 7: w_ramp[k] = 0.75
        else: w_ramp[k] = 1.0
    w_smooth2 = [0.0] * (n + 1)
    for k in range(n + 1):
        if k <= 3: w_smooth2[k] = 0.0
        elif k == 4: w_smooth2[k] = 0.1
        elif k == 5: w_smooth2[k] = 0.35
        elif k == 6: w_smooth2[k] = 0.65
        elif k == 7: w_smooth2[k] = 0.9
        else: w_smooth2[k] = 1.0

    eval_weighted_wall("Hard cutoff (k > 6)", w_hard)
    eval_weighted_wall("Linear ramp (4..8 -> 0..1)", w_ramp)
    eval_weighted_wall("Smooth S-curve (3..8 -> 0..1)", w_smooth2)


def main() -> None:
    t0 = time.time()
    test_5a_z_single_wall()
    test_5b_f2_smooth_hooks()
    print(f"\nDone in {time.time() - t0:.2f}s (EXIT=0)")


if __name__ == "__main__":
    main()
