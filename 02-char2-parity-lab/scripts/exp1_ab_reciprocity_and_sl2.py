#!/usr/bin/env python3
"""
exp1_ab_reciprocity_and_sl2.py
Author: nap

Experiment 1: Search for exact SL_2(F_2[T]) / Euclidean continued-fraction
reciprocity and shear cocycles of mu(A(T^2) + T B(T^2)) in F_2[T], plus
fixed-B fiber cancellation for h = (T^2 + T)^2 and square Goldbach targets.
"""

from __future__ import annotations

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
    if b == 0:
        raise ZeroDivisionError
    db = poly_deg(b)
    q = 0
    while a and poly_deg(a) >= db:
        shift = poly_deg(a) - db
        q ^= (1 << shift)
        a ^= (b << shift)
    return q, a


def poly_gcd(a: int, b: int) -> int:
    while b:
        _, r = poly_divmod(a, b)
        a, b = b, r
    return a


def poly_sq(a: int) -> int:
    """Frobenius square A(T^2) in F_2[T]."""
    res = 0
    bit = 0
    while a:
        if a & 1:
            res |= (1 << (2 * bit))
        a >>= 1
        bit += 1
    return res


def poly_eval_f4_omega(a: int) -> int:
    """Evaluate a(w) in F_4 = F_2[w]/(w^2 + w + 1) -> {0,1,2,3} where 2=w, 3=w+1."""
    # w^2 = w+1, w^3 = 1
    c0 = 0
    c1 = 0
    idx = 0
    while a:
        if a & 1:
            r = idx % 3
            if r == 0:
                c0 ^= 1
            elif r == 1:
                c1 ^= 1
            else:
                c0 ^= 1
                c1 ^= 1
        a >>= 1
        idx += 1
    return c0 | (c1 << 1)


def frobenius_split(f: int) -> tuple[int, int]:
    """Return (A, B) such that f(T) = A(T^2) + T * B(T^2)."""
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


def combine_ab(A: int, B: int) -> int:
    return poly_sq(A) ^ (poly_sq(B) << 1)


def build_tables(max_deg: int) -> tuple[list[int], list[int], list[list[int]]]:
    """Exact sieve for mu[f] and Lambda[f] for all 0 <= f < 2^(max_deg+1)."""
    N = 1 << (max_deg + 1)
    mu = [0] * N
    lam = [0] * N
    is_irred = [True] * N
    is_irred[0] = False
    is_irred[1] = False
    mu[1] = 1
    primes_by_deg: list[list[int]] = [[] for _ in range(max_deg + 1)]

    # Sieve irreducibles up to max_deg
    for d in range(1, max_deg // 2 + 1):
        start, end = 1 << d, 1 << (d + 1)
        for p in range(start, end):
            if not is_irred[p]:
                continue
            max_q_deg = max_deg - d
            q_end = 1 << (max_q_deg + 1)
            for q in range(p, q_end):
                prod = poly_mul(p, q)
                if prod < N:
                    is_irred[prod] = False

    primes: list[int] = []
    for d in range(1, max_deg + 1):
        for p in range(1 << d, 1 << (d + 1)):
            if is_irred[p]:
                primes_by_deg[d].append(p)
                primes.append(p)

    # Factor-parity & squarefree sieve via BFS over primes (exact multiplicative!)
    # To avoid repeated-prime doubling, build squarefree numbers by prime degree recursion,
    # and fill prime powers for Lambda directly.
    for p in primes:
        dp = poly_deg(p)
        pk = p
        while poly_deg(pk) <= max_deg:
            lam[pk] = dp
            pk = poly_mul(pk, p)

    # Dynamic programming over all irreducibles in increasing integer order for mu:
    mu_arr = [0] * N
    mu_arr[1] = 1
    for p in primes:
        dp = poly_deg(p)
        # Iterate existing squarefree products m with deg(m) <= max_deg - dp
        limit = 1 << (max_deg - dp + 1)
        # Note: since p > all primes used so far when processed in increasing degree?
        # Wait: primes are ordered by degree (and within degree by int), and p is strictly
        # larger than all primes dividing m if we process primes in increasing order?
        # Wait: a prime p of deg 3 could divide nothing in m constructed only from primes < p!
        # Let's check: any prime q < p has already been processed; any prime >= p has NOT.
        # So p CANNOT divide any non-unit product formed strictly from primes < p!
        for m in range(limit - 1, 0, -1):
            if mu_arr[m] != 0:
                pm = poly_mul(m, p)
                if pm < N:
                    mu_arr[pm] = -mu_arr[m]

    # Verify mu_arr against squarefree + small check up to deg 9 via Berlekamp Frobenius rank
    def berlekamp_mu(f: int) -> int:
        if f <= 1:
            return 1 if f == 1 else 0
        A, B = frobenius_split(f)
        if poly_gcd(A, B) != 1:
            return 0
        df = poly_deg(f)
        # Build Frobenius matrix phi(T^k) - T^k for k = 0..df-1
        rows = []
        t2k = 1
        for k in range(df):
            _, rem = poly_divmod(t2k, f)
            rows.append(rem ^ (1 << k))
            t2k <<= 2
        # Gaussian elimination over F_2 (transpose/column basis via bit ops)
        rank = 0
        cur = rows[:]
        for col in range(df):
            piv = -1
            for r in range(rank, df):
                if (cur[r] >> col) & 1:
                    piv = r
                    break
            if piv == -1:
                continue
            cur[rank], cur[piv] = cur[piv], cur[rank]
            for r in range(df):
                if r != rank and ((cur[r] >> col) & 1):
                    cur[r] ^= cur[rank]
            rank += 1
        omega = df - rank
        return -1 if (omega & 1) else 1

    for f in range(1, min(N, 1 << 10)):
        assert mu_arr[f] == berlekamp_mu(f), f"Mismatch at {f}: {mu_arr[f]} vs {berlekamp_mu(f)}"

    return mu_arr, lam, primes_by_deg


def main() -> None:
    t0 = time.time()
    MAX_DEG = 15
    mu, lam, primes_by_deg = build_tables(MAX_DEG)
    print(f"Built exact mu & Lambda tables up to deg {MAX_DEG} in {time.time() - t0:.2f}s "
          f"(pi_2(15)={len(primes_by_deg[15])})")

    # ------------------------------------------------------------------------
    # [1A] Swap Reciprocity: mu(A^2 + T B^2) vs mu(B^2 + T A^2)
    # Compare across ALL coprime pairs (A, B) with deg(A), deg(B) <= 6
    # (Notice deg(A^2 + T B^2) <= 13 <= MAX_DEG!)
    # ------------------------------------------------------------------------
    print("\n=== [1A] Swap Reciprocity: mu(A(T^2) + T B(T^2)) vs mu(B(T^2) + T A(T^2)) ===")
    swap_stats = Counter()
    by_par = defaultdict(Counter)
    by_mod2 = defaultdict(Counter)
    by_mod3 = defaultdict(Counter)
    by_f4 = defaultdict(Counter)
    by_eval1_and_0 = defaultdict(Counter)

    for A in range(1, 1 << 7):
        dA = poly_deg(A)
        a0 = A & 1
        a1 = bin(A).count("1") & 1
        a_t2 = (A >> 1) & 1
        af4 = poly_eval_f4_omega(A)
        for B in range(1, 1 << 7):
            if poly_gcd(A, B) != 1:
                continue
            dB = poly_deg(B)
            f1 = combine_ab(A, B)
            f2 = combine_ab(B, A)
            m1, m2 = mu[f1], mu[f2]
            assert m1 in (-1, 1) and m2 in (-1, 1)
            prod = m1 * m2
            swap_stats[prod] += 1
            b0 = B & 1
            b1 = bin(B).count("1") & 1
            b_t2 = (B >> 1) & 1
            bf4 = poly_eval_f4_omega(B)
            by_par[(dA & 1, dB & 1, a0, b0)][prod] += 1
            by_mod2[(a0, b0, a_t2, b_t2)][prod] += 1
            by_eval1_and_0[(dA & 1, dB & 1, a0, b0, a1, b1)][prod] += 1
            by_f4[(a0, b0, af4, bf4, dA & 1, dB & 1)][prod] += 1
            by_mod3[(A % 4, B % 4, a1, b1)][prod] += 1

    print("Overall swap product counts (+1 vs -1):", dict(swap_stats))
    pure_par = sum(1 for k, v in by_par.items() if len(v) == 1)
    pure_eval = sum(1 for k, v in by_eval1_and_0.items() if len(v) == 1)
    pure_f4 = sum(1 for k, v in by_f4.items() if len(v) == 1)
    print(f"Pure buckets: (dA%2,dB%2,a0,b0)={pure_par}/{len(by_par)}, "
          f"(+a1,b1)={pure_eval}/{len(by_eval1_and_0)}, (+f4)={pure_f4}/{len(by_f4)}")

    # Print sample buckets and test degree-specific + low-deg mod T^k / (T+1)^k laws
    for label, d_test in [("(dA%2,dB%2,a0,b0)", by_par), ("(dA%2,dB%2,a0,b0,a1,b1)", by_eval1_and_0)]:
        mixed = [(k, dict(v)) for k, v in sorted(d_test.items()) if len(v) > 1]
        print(f"  {label}: {len(d_test) - len(mixed)} pure, {len(mixed)} mixed")
        if mixed:
            for k, v in mixed[:6]:
                print("    mixed:", k, v)

    # Test if swap product depends ONLY on (A % M, B % M, dA % k, dB % k) for modulus M
    print("\nTesting exact modular laws for mu(A^2 + T B^2) * mu(B^2 + T A^2):")
    for M_name, M in [
        ("T*(T+1)", 0b110),           # T(T+1) = T^2+T
        ("T^2*(T+1)", 0b1100),        # T^3+T^2
        ("T*(T^2+T+1)", 0b1110),
        ("T^2*(T^2+T+1)", 0b11100),
        ("T^2*(T+1)^2", 0b10100),     # T^4+T^2
        ("T*(T+1)*(T^2+T+1)", 0b10010), # T^4+T
        ("T^2*(T+1)^2*(T^2+T+1)", 0b100100), # T^6+T^2
        ("T*(T^3+T+1)*(T^3+T^2+1)", None),
    ]:
        if M is None:
            continue
        buckets = defaultdict(Counter)
        for A in range(1, 1 << 7):
            dA = poly_deg(A)
            _, rA = poly_divmod(A, M)
            for B in range(1, 1 << 7):
                if poly_gcd(A, B) != 1:
                    continue
                dB = poly_deg(B)
                _, rB = poly_divmod(B, M)
                prod = mu[combine_ab(A, B)] * mu[combine_ab(B, A)]
                buckets[(rA, rB, dA & 1, dB & 1)][prod] += 1
        pure = sum(1 for v in buckets.values() if len(v) == 1)
        print(f"  mod {M_name:24s}: {pure}/{len(buckets)} pure buckets")

    # Wait! What about mu(A^2 + T B^2) * mu(B^2 + T A^2) vs Berlekamp/Swan mod 8 invariant?
    # Note: A(T^2) + T B(T^2) evaluated at infinity vs T:
    # Reverse polynomial! Wait: deg(A^2 + T B^2) = max(2*dA, 2*dB + 1)!
    # Notice if dA <= dB, deg(f1) = 2*dB+1 and deg(f2) = 2*dB (if dA<dB) or 2*dB+1!
    # Also test exact swap where T | A vs T | B vs T nmid AB:
    print("\nBreakdown of mu(A^2+TB^2)*mu(B^2+TA^2) by T|A, T|B, (dA, dB):")
    for case_name, cond in [
        ("T nmid A, T nmid B, dA==dB", lambda A, B: (A & 1) and (B & 1) and poly_deg(A) == poly_deg(B)),
        ("T nmid A, T nmid B, dA!=dB", lambda A, B: (A & 1) and (B & 1) and poly_deg(A) != poly_deg(B)),
        ("T | A (so T nmid B)", lambda A, B: (A & 1) == 0),
        ("T | B (so T nmid A)", lambda A, B: (B & 1) == 0),
    ]:
        cnt = Counter()
        for A in range(1, 1 << 7):
            for B in range(1, 1 << 7):
                if poly_gcd(A, B) == 1 and cond(A, B):
                    cnt[mu[combine_ab(A, B)] * mu[combine_ab(B, A)]] += 1
        print(f"  {case_name:32s}: {dict(cnt)}")

    # What about reciprocity between mu(A^2 + T B^2) and mu(A^2 + (T+1) B^2) or similar?
    # Wait! What IS the inverse of T in SL_2 or T <-> 1/T (polynomial reversal)?!
    # Check reversal: f^*(T) = T^deg(f) f(1/T)! Let's test reversal and T->T+1!
    rev_cnt = Counter()
    shift1_cnt = Counter()
    for A in range(1, 1 << 7):
        for B in range(1, 1 << 7):
            if poly_gcd(A, B) != 1:
                continue
            f = combine_ab(A, B)
            df = poly_deg(f)
            # f*(T) = reverse bits of f
            f_rev = int(bin(f)[2:][::-1], 2)
            if f_rev & 1:  # if constant term nonzero, deg preserved
                rev_cnt[mu[f] * mu[f_rev]] += 1
    print("  mu(f) * mu(f_rev) [T |/- f]:", dict(rev_cnt))

    # ------------------------------------------------------------------------
    # [1B] Shear Cocycle: chi_B(A; u) = mu((A + u B)^2 + T B^2) * mu(A^2 + T B^2)
    # Wait! (A + u B)^2 + T B^2 = A^2 + T B^2 + (u B)^2 = f + u^2 B^2.
    # For fixed irreducible B, test whether chi_B(A; u) depends ONLY on (B, u, A mod B)
    # or also on higher A coefficients / deg A!
    # ------------------------------------------------------------------------
    print("\n=== [1B] Shear Cocycle: chi_B(A; u) for T_u(A,B) = (A+uB, B) ===")
    for B in [0b10, 0b11, 0b111, 0b1011, 0b1101, 0b10011]:  # T, T+1, T^2+T+1, deg 3 irreds, deg 4 irred
        dB = poly_deg(B)
        # Test small shifts u (deg u <= 2) across A of deg 3..5
        # Wait: when deg(A) > deg(u*B), deg(f) doesn't even change!
        pure_modB = 0
        tot_modB = 0
        pure_deg_modB = 0
        tot_deg_modB = 0
        buckets_modB = defaultdict(Counter)
        buckets_deg_modB = defaultdict(Counter)
        for u in range(1, 1 << 3):
            for A in range(1, 1 << 6):
                if poly_gcd(A, B) != 1:
                    continue
                Ap = A ^ poly_mul(u, B)
                f = combine_ab(A, B)
                fp = combine_ab(Ap, B)
                if poly_deg(f) <= MAX_DEG and poly_deg(fp) <= MAX_DEG:
                    s = mu[f] * mu[fp]
                    _, remA = poly_divmod(A, B)
                    buckets_modB[(u, remA)][s] += 1
                    buckets_deg_modB[(u, remA, poly_deg(A))][s] += 1
        pure_modB = sum(1 for v in buckets_modB.values() if len(v) == 1)
        pure_deg_modB = sum(1 for v in buckets_deg_modB.values() if len(v) == 1)
        # Check specifically u = v^2 (square shifts, i.e., 4-power Frobenius shifts!)
        sq_buckets_modB = defaultdict(Counter)
        for v_u in range(1, 4):
            u = poly_sq(v_u)
            for A in range(1, 1 << 6):
                if poly_gcd(A, B) != 1:
                    continue
                Ap = A ^ poly_mul(u, B)
                f = combine_ab(A, B)
                fp = combine_ab(Ap, B)
                if poly_deg(f) <= MAX_DEG and poly_deg(fp) <= MAX_DEG:
                    s = mu[f] * mu[fp]
                    _, remA = poly_divmod(A, B)
                    sq_buckets_modB[(u, remA, poly_deg(A))][s] += 1
        pure_sq = sum(1 for v in sq_buckets_modB.values() if len(v) == 1)
        print(f"  B={bin(B)} (deg={dB}): (u, A%B) pure={pure_modB}/{len(buckets_modB)}, "
              f"(u, A%B, degA) pure={pure_deg_modB}/{len(buckets_deg_modB)}, "
              f"square-u pure={pure_sq}/{len(sq_buckets_modB)}")

    # WAIT A SECOND! Check u = v^2 when deg(v^2 B) < deg A vs arbitrary u!
    # Look back at our Wronskian/Swan theory: for f -> f + u^2 B^2 = (A + uB)^2 + T B^2,
    # Wait: f + M*g^4 is Layer-3 invariant ONLY when deg g^4 < ... AND Wronskian Q_{T^2}(B, f)
    # Wait: here f' = B^2, NOT Q_{T^2} unless we take Z = B! Wait: for u = u0^2,
    # A^2 + T B^2 + u0^4 B^2 = f + B^2 * u0^4, which DOES preserve f' = B^2 and Q_{T^2}(B^2, f)
    # Wait: Q_{T^2}(B, f) = B f' + B' f = B^3 + B'(A^2 + T B^2)! Let's check WHEN chi_B(A; u)
    # is invariant! Could it depend on A mod B^2 or Swan's trace on (u * ... / B)?
    print("\nTesting finer shear invariant A mod B^2 and trace when B is irreducible (B = T^2+T+1, T^3+T+1):")
    for B in [0b111, 0b1011]:
        B2 = poly_mul(B, B)
        b_modB2 = defaultdict(Counter)
        b_modB2_deg = defaultdict(Counter)
        for u in [1, 2, 3]:
            for A in range(1, 1 << 7):
                if poly_gcd(A, B) != 1:
                    continue
                Ap = A ^ poly_mul(u, B)
                f = combine_ab(A, B)
                fp = combine_ab(Ap, B)
                if poly_deg(f) <= MAX_DEG and poly_deg(fp) <= MAX_DEG:
                    s = mu[f] * mu[fp]
                    _, r2 = poly_divmod(A, B2)
                    b_modB2[(u, r2)][s] += 1
                    b_modB2_deg[(u, r2, poly_deg(A))][s] += 1
        p1 = sum(1 for v in b_modB2.values() if len(v) == 1)
        p2 = sum(1 for v in b_modB2_deg.values() if len(v) == 1)
        print(f"  B={bin(B)}: (u, A%B^2) pure={p1}/{len(b_modB2)}, (u, A%B^2, degA) pure={p2}/{len(b_modB2_deg)}")

    # ------------------------------------------------------------------------
    # [1C] CRITICAL DISCOVERY TEST:
    # What IS Swan's formula on (A, B) for f = A(T^2) + T B(T^2)?
    # Recall Berlekamp-Swan: when f is squarefree, mu(f) = (-1)^{deg f} * (-1)^{Tr(residue)}?
    # Better: check EXACTLY what happens when swapping A <-> B in a CONTINUED FRACTION!
    # Wait: if f(T) = A(T^2) + T B(T^2), look at the matrix M = [[A, B], ...]!
    # Actually, let's check BOTH:
    # (i) Does mu(A^2 + T B^2) * mu(B^2 + T A^2) equal a simple function of A, B, Res, Disc,
    #     OR is it genuinely non-local? Wait: check deg 1, 2, 3 examples directly!
    # ------------------------------------------------------------------------
    print("\n=== [1C] Inspecting Exact Swap & Euclidean Cases ===")
    samples = []
    for d in range(1, 4):
        for A in range(1 << d, 1 << (d + 1)):
            for B in range(1 << d, 1 << (d + 1)):
                if poly_gcd(A, B) != 1:
                    continue
                m1 = mu[combine_ab(A, B)]
                m2 = mu[combine_ab(B, A)]
                if len(samples) < 16:
                    samples.append((d, A, B, m1, m2, m1 * m2))
    for d, A, B, m1, m2, pr in samples:
        print(f"  deg={d} A={bin(A)} B={bin(B)} -> mu(A,B)={m1:+d}, mu(B,A)={m2:+d}, prod={pr:+d}")

    # Test ALSO: mu(A^2 + B^2 T) vs mu(A^2 + (T + 1) B^2) vs mu(A^2 + B) [NO squaring on B!]
    # Wait: what about the QUADRATIC RECIPROCITY of irreducibles P, Q in F_2[T]?
    # Wait: in F_q[T] for ODD q, (P|Q)(Q|P) = (-1)^{(q-1)/2 degP degQ}.
    # In char 2, what plays the role of Jacobi symbol? Artin-Schreier / Swan!
    # Specifically, if f = A^2 + T B^2, divide by B^2: f/B^2 = (A/B)^2 + T !
    # Look at (A/B)^2 + T! In the Berlekamp-Swan theorem, the AS rational function IS u^2 + u?!
    # No: for f(T), what is the Berlekamp-Swan differential / Trace invariant?
    # Let's test if mu((A + uB)^2 + T B^2) = mu(A^2 + T B^2) * (-1)^{Tr_{B}(something)} when u is a SQUARE or NON-SQUARE?
    # Wait: look at [1B] output first, AND check [1D] Fixed-B fiber correlations!

    # ------------------------------------------------------------------------
    # [1D] Fixed-B Fiber Correlations:
    # Compare:
    #   (i) h = (T^2 + T)^2 = T^4 + T^2 -> H_0 = T^2 + T, SAME B-fiber!
    #       f(T) + h(T) = (A(T) + H_0(T))^2 + T B(T)^2 !
    #  (ii) h = T^2 + T -> B shifts by 1, A shifts by T!
    # (iii) Square Goldbach N = N_0^2: F + G = N_0^2 -> B_F = B_G = B!
    # Measure BOTH sum mu(F)mu(G) and sum Lambda(F)Lambda(G) broken down by each fixed B!
    # ------------------------------------------------------------------------
    print("\n=== [1D] Fixed-B Fiber Correlations (deg n = 12, 13, 14) ===")
    for n in [12, 13]:
        print(f"\n--- Degree n = {n} ---")
        # For monic f of degree n = 2*k (even): deg A = k (monic), deg B <= k - 1.
        # For monic f of degree n = 2*k + 1 (odd): deg A <= k, deg B = k (monic).
        for shift_name, h in [
            ("T^2+T", 0b110),
            ("(T^2+T)^2", 0b10100),
            ("(T^2+T)^4", 0b100010000),
        ]:
            start_f = 1 << n
            end_f = 1 << (n + 1)
            chowla_sum = 0
            lam_sum = 0
            mv_sum = 0
            irred_pairs = 0
            fiber_mu_sq = 0.0
            fiber_lam_sq = 0.0
            by_B_mu = defaultdict(int)
            by_B_lam = defaultdict(int)
            for f in range(start_f, end_f):
                g = f ^ h
                chowla_sum += mu[f] * mu[g]
                lam_sum += lam[f] * lam[g]
                mv_sum += lam[f] * mu[g]
                if lam[f] == n and lam[g] == n:
                    irred_pairs += 1
                _, Bf = frobenius_split(f)
                by_B_mu[Bf] += mu[f] * mu[g]
                by_B_lam[Bf] += lam[f] * lam[g]
            n_B = len(by_B_mu)
            max_B_mu = max(abs(v) for v in by_B_mu.values())
            mean_abs_B_mu = sum(abs(v) for v in by_B_mu.values()) / n_B
            max_B_lam = max(abs(v) for v in by_B_lam.values())
            print(f"  shift={shift_name:10s}: Chowla={chowla_sum:+7d} (/{2**n}={chowla_sum/(2**n):+.4f}), "
                  f"MV={mv_sum:+8d}, LamLam={lam_sum:9d}, N_p={irred_pairs:5d} | "
                  f"fibers={n_B}, max|B_mu|={max_B_mu}, mean|B_mu|={mean_abs_B_mu:.2f}")

        # Strict-degree Goldbach N_0^2 vs generic N (same singular series or similar)
        if n == 12:
            print("  Binary Goldbach (deg < n, N monic deg 12) for N = N_0^2 vs non-square N:")
            targets = [
                ("N=T^12 (pure pow)", 1 << 12),
                ("N=(T^6+T+1)^2 (irred^2)", poly_sq(0b1000011)),
                ("N=(T^3+T+1)^4", poly_sq(poly_sq(0b1011))),
                ("N=T^12+T+1 (irred)", 0b1000000000011),
                ("N=T^12+T^2+T", 0b1000000000110),
            ]
            for tname, N_poly in targets:
                r2 = 0
                mv = 0
                ch = 0
                np_cnt = 0
                for F in range(1, 1 << n):
                    G = N_poly ^ F
                    r2 += lam[F] * lam[G]
                    mv += lam[F] * mu[G]
                    ch += mu[F] * mu[G]
                    if lam[G] == n and lam[F] == poly_deg(F):
                        np_cnt += 1
                print(f"    {tname:25s}: R2/2^n={r2/(2**n):.4f}, MV/2^n={mv/(2**n):+.4f}, "
                      f"Chowla/2^n={ch/(2**n):+.4f}, N_primes={np_cnt}")


if __name__ == "__main__":
    main()
