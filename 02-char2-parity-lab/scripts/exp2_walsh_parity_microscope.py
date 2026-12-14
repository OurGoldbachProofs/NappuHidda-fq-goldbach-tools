#!/usr/bin/env python3
"""
exp2_walsh_parity_microscope.py
Author: nap

Experiment 2: Exact Fast Walsh-Hadamard Transform (FWHT), Hankel / Berlekamp-Massey
major-arc decomposition, ANF degree, and Gowers U^2 norms on M_n ~ F_2^n comparing:
  - I_n: true monic irreducibles (scaled to mean ~ 1: n * 1_irred)
  - Lambda: true monic von Mangoldt
  - mu: true Mobius
  - Omega2: balanced semiprimes (scaled to mean ~ 1)
  - Adv_even: explicit Selberg even-parity sequence (0 on ALL irreducibles, matched on small moduli)
"""

from __future__ import annotations

import math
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


def build_arithmetic_tables(max_deg: int) -> tuple[list[int], list[int], list[int], list[int]]:
    """Return (mu, lam, big_omega, smallest_prime_deg) for 0 <= f < 2^(max_deg+1)."""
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
    omega_big = [0] * N
    min_p_deg = [0] * N
    mu[1] = 1

    # Prime powers for lam
    for p in primes:
        dp = poly_deg(p)
        pk = p
        while poly_deg(pk) <= max_deg:
            lam[pk] = dp
            pk = poly_mul(pk, p)

    # Reverse-iteration DP over prime powers for exact Omega(f) and mu(f) and P^-(f)
    # Wait: easiest exact way for all f < N: recurse or prime-by-prime reverse DP
    for p in primes:
        dp = poly_deg(p)
        limit = 1 << (max_deg - dp + 1)
        for m in range(limit - 1, 0, -1):
            if m > 1 and omega_big[m] == 0:
                continue
            # Multiply m (which uses only primes < p) by p^k, k >= 1
            pk = p
            k = 1
            while True:
                pm = poly_mul(m, pk)
                if pm >= N:
                    break
                omega_big[pm] = omega_big[m] + k
                min_p_deg[pm] = dp if m == 1 else min_p_deg[m]
                if k == 1:
                    mu[pm] = -mu[m]
                else:
                    mu[pm] = 0
                pk = poly_mul(pk, p)
                k += 1

    return mu, lam, omega_big, min_p_deg


def fwht_int(arr: list[int]) -> list[int]:
    """In-place style fast Walsh-Hadamard transform on integer array of length 2^n."""
    a = arr[:]
    n = len(a)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x = a[j]
                y = a[j + h]
                a[j] = x + y
                a[j + h] = x - y
        h <<= 1
    return a


def anf_deg_fast(bits: list[int], n: int) -> tuple[int, list[int]]:
    """Exact Mobius transform over F_2^n on binary or mod-2 vector; returns (max_deg, deg_hist)."""
    a = [x & 1 for x in bits]
    N = 1 << n
    for i in range(n):
        step = 1 << i
        for mask in range(0, N, step * 2):
            for j in range(mask, mask + step):
                a[j + step] ^= a[j]
    hist = [0] * (n + 1)
    max_d = 0
    for idx, val in enumerate(a):
        if val:
            w = idx.bit_count()
            hist[w] += 1
            if w > max_d:
                max_d = w
    return max_d, hist


def berlekamp_massey_gf2(bits: list[int]) -> int:
    """Linear complexity (Hankel rank / rational denominator deg) of binary sequence over F_2."""
    n = len(bits)
    c = [0] * n
    b = [0] * n
    c[0] = 1
    b[0] = 1
    L = 0
    m = -1
    for N_idx in range(n):
        d = bits[N_idx]
        for i in range(1, L + 1):
            d ^= (c[i] & bits[N_idx - i])
        if d == 1:
            t = c[:]
            shift = N_idx - m
            for i in range(shift, n):
                c[i] ^= b[i - shift]
            if L <= N_idx // 2:
                L = N_idx + 1 - L
                m = N_idx
                b = t
    return L


def parity_dot(a: int, b: int) -> int:
    return (a & b).bit_count() & 1


def main() -> None:
    t0 = time.time()
    MAX_DEG = 14
    mu, lam, omega_big, min_p_deg = build_arithmetic_tables(MAX_DEG)
    print(f"Tables built up to deg {MAX_DEG} in {time.time() - t0:.2f}s")

    for n in [10, 12, 14]:
        N = 1 << n
        base = 1 << n
        print(f"\n============================================================")
        print(f"Degree n = {n} (2^n = {N})")
        print(f"============================================================")

        # Build sequences on M_n (index w in 0..2^n-1 corresponds to f = T^n + w)
        vec_I = [0] * N         # n * 1_irred
        vec_Lam = [0] * N       # Lambda
        vec_mu = [0] * N        # mu
        vec_even_rough = [0] * N  # Explicit parity adversary: rough even-Omega matched by 2*rough
        # Wait: let's construct a genuine Selberg parity adversary on M_n:
        # Take cut z = floor(n/3) (or rough >= 2), weight f by 2 * 1_{Omega(f) even, P^-(f) >= z_cut}
        # Actually, better: use Selberg weight lambda_d on P^-(f) and multiply by (1 + (-1)^Omega(f))!
        # Even simpler and exact: take 2 * Lambda_sieve(f) * 1_{Omega(f) even} where
        # Lambda_sieve(f) = (n/2) * 1_{all prime factors of f have deg > n/3}? No:
        # Compare BOTH:
        #  (A) Selberg-level-R truncated von Mangoldt:
        #      Lam_R(f) = - sum_{d|f, deg d <= R} mu(d) * deg(d)  (wait: wait -sum_{d|f, d<R} mu(d) log d has bad boundary;
        #      use Goldston-Graham-Pintz-Yildirim / Selberg R-weight:
        #      Lam_sel(f) = sum_{d|f, deg d <= R} mu(d) * (R - deg d) normalized to mean 1!)
        #  (B) Parity-flipped Selberg weight: Lam_even(f) = (1 + (-1)^Omega(f)) * Lam_sel(f)
        #      Notice Lam_even(f) == 0 on ALL irreducibles (Omega=1)!
        R = n // 2
        # Compute exact Lam_sel on M_n via divisor sum in O(N log N)? Wait: summing over d < 2^(R+1) and multiples!
        lam_sel_raw = [0] * N
        for d in range(1, 1 << (R + 1)):
            md = mu[d]
            if md == 0:
                continue
            w_d = md * (R - poly_deg(d))
            if w_d == 0:
                continue
            dd = poly_deg(d)
            # Iterate monic multiples f = d * q of degree n => q monic of degree n - dd
            dq = n - dd
            for q in range(1 << dq, 1 << (dq + 1)):
                f = poly_mul(d, q)
                lam_sel_raw[f - base] += w_d

        # Normalize Lam_sel to match mean of Lambda (~ 1) in integer arithmetic?
        # Sum of Lam_sel over M_n = sum_{deg d <= R} mu(d)*(R - deg d)*2^{n-deg d}
        mean_lam = sum(lam[base + w] for w in range(N)) / N
        mean_sel = sum(lam_sel_raw) / N
        # Construct parity-barrier adversary: Adv_even = (1 + lambda(f)) * Lam_sel (exact 0 on primes!)
        # Note: scale by 1000 as floats or integer round? Keep exact floats for comparison,
        # and exact integers for I_n, Lam, mu, and Omega2!
        vec_Om2 = [0] * N
        vec_Adv_even = [0.0] * N
        vec_Sel_ref = [0.0] * N
        scale_sel = mean_lam / mean_sel if mean_sel != 0 else 1.0

        for w in range(N):
            f = base + w
            vec_Lam[w] = lam[f]
            vec_mu[w] = mu[f]
            if omega_big[f] == 1:
                vec_I[w] = n
            if omega_big[f] == 2:
                vec_Om2[w] = n
            sval = lam_sel_raw[w] * scale_sel
            vec_Sel_ref[w] = sval
            liouv = -1 if (omega_big[f] & 1) else 1
            vec_Adv_even[w] = (1 + liouv) * sval  # ZERO on all odd Omega, hence ZERO on all primes!

        # Verify Adv_even matches Lam on small arithmetic progressions (deg g <= n//2 - 1)!
        # Wait: let's check max AP discrepancy for g monic of deg 1..3
        max_ap_diff_adv = 0.0
        for g in [0b10, 0b11, 0b111, 0b1011, 0b1101]:
            dg = poly_deg(g)
            sums_lam = defaultdict(float)
            sums_adv = defaultdict(float)
            sums_sel = defaultdict(float)
            for w in range(N):
                f = base + w
                _, rem = poly_divmod(f, g)
                sums_lam[rem] += vec_Lam[w]
                sums_adv[rem] += vec_Adv_even[w]
                sums_sel[rem] += vec_Sel_ref[w]
            # Normalize by 2^n / phi(g)
            for rem in sums_lam:
                diff = abs(sums_adv[rem] - sums_lam[rem]) / (N / (1 << dg))
                if diff > max_ap_diff_adv:
                    max_ap_diff_adv = diff

        print(f"Means: E[I_n]={sum(vec_I)/N:.4f}, E[Lam]={mean_lam:.4f}, "
              f"E[Adv_even]={sum(vec_Adv_even)/N:.4f}, max deg<=3 AP diff(Adv_even vs Lam)={max_ap_diff_adv:.4f}")

        # FWHT of I_n, Lam, mu, Om2, and Adv_even (convert Adv_even to scaled int * 10000 for FWHT)
        SCALE = 10000
        hat_I = fwht_int(vec_I)
        hat_Lam = fwht_int(vec_Lam)
        hat_mu = fwht_int(vec_mu)
        hat_Om2 = fwht_int(vec_Om2)
        hat_Adv = fwht_int([int(round(x * SCALE)) for x in vec_Adv_even])
        hat_Sel = fwht_int([int(round(x * SCALE)) for x in vec_Sel_ref])

        # Compute Gowers U^2 norm: ||F||_{U^2}^4 / ||1|| = 2^{-3n} sum |hat F(gamma)|^4 / (N * ...)
        def u2_ratio(hat: list[int], scale: float = 1.0) -> float:
            # Normalized by mean^4 * N^4 so constant 1 has ||1||_{U^2} = 1
            mean_val = (hat[0] / scale) / N
            s4 = sum((x / scale) ** 4 for x in hat)
            u2_4 = s4 / (N ** 4)
            return (u2_4 ** 0.25) / abs(mean_val) if abs(mean_val) > 1e-12 else (s4 ** 0.25) / N

        print(f"Normalized Gowers ||F||_U2 (gamma=0 gives ~1 if minor arcs small):")
        print(f"  ||I_n||_U2 / E[I_n]     = {u2_ratio(hat_I):.4f}")
        print(f"  ||Lam||_U2 / E[Lam]     = {u2_ratio(hat_Lam):.4f}")
        print(f"  ||Adv_even||_U2 / E[..] = {u2_ratio(hat_Adv, SCALE):.4f}")
        print(f"  ||Sel_ref||_U2 / E[..]  = {u2_ratio(hat_Sel, SCALE):.4f}")
        print(f"  ||mu||_U2               = {(sum(x**4 for x in hat_mu) / (N**4)) ** 0.25:.4f}")

        # Classify every gamma in 0..2^n-1 by linear complexity L_BM = d_rat(gamma) (Hankel rank of gamma bits)
        # Note: in F_2[T]_{<n}, gamma = sum gamma_k T^k; sequence is [gamma_0, ..., gamma_{n-1}]
        l_bm_list = [0] * N
        frob_even_only = [False] * N
        frob_odd_only = [False] * N
        even_mask = sum(1 << i for i in range(0, n, 2))
        odd_mask = sum(1 << i for i in range(1, n, 2))
        for g in range(N):
            bits = [(g >> k) & 1 for k in range(n)]
            l_bm_list[g] = berlekamp_massey_gf2(bits)
            frob_even_only[g] = (g & odd_mask) == 0
            frob_odd_only[g] = (g & even_mask) == 0

        # Parseval energy distribution by Berlekamp-Massey complexity L = d_rat(gamma)
        print(f"\nParseval Spectrum by Major-Arc Linear Complexity L = BM(gamma) [E_rel = sum |hat|^2 / (N * sum |hat|^2)]:")
        e_I = defaultdict(float)
        e_Lam = defaultdict(float)
        e_mu = defaultdict(float)
        e_Adv = defaultdict(float)
        e_Sel = defaultdict(float)
        cnt_L = defaultdict(int)
        for g in range(N):
            L = l_bm_list[g]
            cnt_L[L] += 1
            e_I[L] += hat_I[g] ** 2
            e_Lam[L] += hat_Lam[g] ** 2
            e_mu[L] += hat_mu[g] ** 2
            e_Adv[L] += (hat_Adv[g] / SCALE) ** 2
            e_Sel[L] += (hat_Sel[g] / SCALE) ** 2

        tot_I = sum(e_I.values())
        tot_Lam = sum(e_Lam.values())
        tot_mu = sum(e_mu.values())
        tot_Adv = sum(e_Adv.values())
        tot_Sel = sum(e_Sel.values())

        print(f"  L  | count |  E(I_n)% |  E(Lam)% |  E(Sel)% |  E(Adv)% |   E(mu)% | max|h_I| | max|h_Adv|")
        for L in sorted(cnt_L.keys()):
            if L <= 5 or L >= n // 2 - 1:
                mI = max(abs(hat_I[g]) for g in range(N) if l_bm_list[g] == L)
                mA = max(abs(hat_Adv[g] / SCALE) for g in range(N) if l_bm_list[g] == L)
                print(f"  {L:2d} | {cnt_L[L]:5d} | {100*e_I[L]/tot_I:7.3f}% | {100*e_Lam[L]/tot_Lam:7.3f}% | "
                      f"{100*e_Sel[L]/tot_Sel:7.3f}% | {100*e_Adv[L]/tot_Adv:7.3f}% | {100*e_mu[L]/tot_mu:7.3f}% | "
                      f"{mI:7.0f} | {mA:9.1f}")

        # Frobenius frequency decomposition: even-only gamma vs odd-only gamma vs mixed
        print(f"\nFrobenius Bit-Support Spectrum of gamma (even-only vs odd-only vs mixed):")
        for tag, pred in [("gamma=0 (DC)", lambda g: g == 0),
                          ("even bits only !=0", lambda g: g != 0 and frob_even_only[g]),
                          ("odd bits only !=0", lambda g: g != 0 and frob_odd_only[g]),
                          ("mixed bits", lambda g: (g & even_mask) != 0 and (g & odd_mask) != 0)]:
            c = sum(1 for g in range(N) if pred(g))
            sI = sum(hat_I[g] ** 2 for g in range(N) if pred(g)) / tot_I
            sA = sum((hat_Adv[g] / SCALE) ** 2 for g in range(N) if pred(g)) / tot_Adv
            smu = sum(hat_mu[g] ** 2 for g in range(N) if pred(g)) / tot_mu
            print(f"  {tag:20s} (cnt={c:5d}): E(I_n)={100*sI:6.2f}%, E(Adv_even)={100*sA:6.2f}%, E(mu)={100*smu:6.2f}%")

        # Compare Parseval twin-prime / shift correlation decomposed by Major (L <= R) vs Minor (L > R)
        # for h = T^2+T, (T^2+T)^2, (T^2+T)^4
        print(f"\nMajor (L <= {R//2}) vs Minor (L > {R//2}) Parseval Shift Correlation (normalized by 2^n):")
        for sname, h in [("T^2+T", 0b110), ("(T^2+T)^2", 0b10100), ("(T^2+T)^4", 0b100010000)]:
            if h >= N:
                continue
            maj_I = sum(hat_I[g] ** 2 * (-1 if parity_dot(g, h) else 1) for g in range(N) if l_bm_list[g] <= R // 2) / (N * N)
            min_I = sum(hat_I[g] ** 2 * (-1 if parity_dot(g, h) else 1) for g in range(N) if l_bm_list[g] > R // 2) / (N * N)
            maj_A = sum((hat_Adv[g] / SCALE) ** 2 * (-1 if parity_dot(g, h) else 1) for g in range(N) if l_bm_list[g] <= R // 2) / (N * N)
            min_A = sum((hat_Adv[g] / SCALE) ** 2 * (-1 if parity_dot(g, h) else 1) for g in range(N) if l_bm_list[g] > R // 2) / (N * N)
            # Also cross-correlation I_n * mu (= Murty-Vatwani) and Lam * Adv_even
            cross_maj = sum(hat_Lam[g] * hat_mu[g] * (-1 if parity_dot(g, h) else 1) for g in range(N) if l_bm_list[g] <= R // 2) / (N * N)
            cross_min = sum(hat_Lam[g] * hat_mu[g] * (-1 if parity_dot(g, h) else 1) for g in range(N) if l_bm_list[g] > R // 2) / (N * N)
            print(f"  {sname:10s}: I_n=(maj={maj_I:+.4f}, min={min_I:+.4f}, tot={maj_I+min_I:+.4f}) | "
                  f"Adv_even=(maj={maj_A:+.4f}, min={min_A:+.4f}, tot={maj_A+min_A:+.4f}) | "
                  f"MV(Lam*mu)=(maj={cross_maj:+.4f}, min={cross_min:+.4f})")

        # Exact ANF degrees of (f -> mu(f) == 1), (f -> 1_irred(f)), and (f -> mu(f)^2 = squarefree)
        if n <= 12:
            d_sqf, hist_sqf = anf_deg_fast([abs(x) for x in vec_mu], n)
            d_irr, hist_irr = anf_deg_fast([1 if x > 0 else 0 for x in vec_I], n)
            d_mu_plus, hist_mup = anf_deg_fast([1 if x == 1 else 0 for x in vec_mu], n)
            print(f"\nANF Degrees on M_{n}:")
            print(f"  1_squarefree: max_deg={d_sqf}, top_weights={hist_sqf[-4:]}")
            print(f"  1_irred     : max_deg={d_irr}, top_weights={hist_irr[-4:]}")
            print(f"  1_{{mu=+1}}   : max_deg={d_mu_plus}, top_weights={hist_mup[-4:]}")


if __name__ == "__main__":
    main()
