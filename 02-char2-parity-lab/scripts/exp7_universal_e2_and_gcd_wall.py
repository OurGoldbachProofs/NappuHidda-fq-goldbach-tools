#!/usr/bin/env python3
"""
exp7_universal_e2_and_gcd_wall.py
Author: nap

Experiment 7:
  (7A) Universal F_{2^a}[T] Hasse-e2 Berlekamp parity law:
         mu(f) = (-1)^{d + a * floor(d / 4) + Tr_{F_{2^a}/F_2}(e_2(M_g))}
       tested exhaustively over F_4[T] (d = 2..5) and F_8[T] (d = 2..4), plus
       algebraic root-set verification of e_2(M_g) = beta(f) + C(d, 4) over F_16.
  (7B) Exact Part58 coprime-wall stratification by g = gcd(a, c) in {1, T, T+1, T^2+T}
       for T_>(n; T^2+T) and L^1_hook / 2^n across n = 10..14 in F_2[T].
"""

from __future__ import annotations

import random
import time
from collections import defaultdict


# ============================================================================
# Part 7A: Finite Fields F_{2^a} and Polynomials over F_{2^a}[T]
# ============================================================================

class GF2Ext:
    def __init__(self, a: int, irred: int) -> None:
        self.a = a
        self.q = 1 << a
        self.irred = irred
        self.mul_table = [[0] * self.q for _ in range(self.q)]
        for x in range(self.q):
            for y in range(self.q):
                self.mul_table[x][y] = self._raw_mul(x, y)
        self.inv_table = [0] * self.q
        for x in range(1, self.q):
            for y in range(1, self.q):
                if self.mul_table[x][y] == 1:
                    self.inv_table[x] = y
                    break
        self.tr_table = [0] * self.q
        for x in range(self.q):
            t = 0
            cur = x
            for _ in range(a):
                t ^= cur
                cur = self.mul_table[cur][cur]
            assert t in (0, 1)
            self.tr_table[x] = t

    def _raw_mul(self, x: int, y: int) -> int:
        res = 0
        for _ in range(self.a):
            if y & 1:
                res ^= x
            x <<= 1
            if x & self.q:
                x ^= self.irred
            y >>= 1
        return res

    def mul(self, x: int, y: int) -> int:
        return self.mul_table[x][y]

    def inv(self, x: int) -> int:
        if x == 0:
            raise ZeroDivisionError("0 has no inverse in GF(2^a)")
        return self.inv_table[x]

    def trace(self, x: int) -> int:
        return self.tr_table[x]


def trim(p: list[int]) -> list[int]:
    i = len(p) - 1
    while i >= 0 and p[i] == 0:
        i -= 1
    return p[: i + 1]


def p_add(a: list[int], b: list[int]) -> list[int]:
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(len(a)):
        out[i] ^= a[i]
    for i in range(len(b)):
        out[i] ^= b[i]
    return trim(out)


def p_mul(F: GF2Ext, a: list[int], b: list[int]) -> list[int]:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    mt = F.mul_table
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        row = mt[ai]
        for j, bj in enumerate(b):
            if bj:
                out[i + j] ^= row[bj]
    return trim(out)


def p_divmod(F: GF2Ext, a: list[int], b: list[int]) -> tuple[list[int], list[int]]:
    a = trim(list(a))
    b = trim(b)
    if not b:
        raise ZeroDivisionError("division by zero poly")
    db = len(b) - 1
    inv_lc = F.inv(b[db])
    if len(a) - 1 < db:
        return [], a
    q = [0] * (len(a) - db)
    mt = F.mul_table
    while a and len(a) - 1 >= db:
        da = len(a) - 1
        shift = da - db
        coef = mt[a[da]][inv_lc]
        q[shift] ^= coef
        row = mt[coef]
        for j, bj in enumerate(b):
            if bj:
                a[j + shift] ^= row[bj]
        a = trim(a)
    return trim(q), a


def p_gcd(F: GF2Ext, a: list[int], b: list[int]) -> list[int]:
    a = trim(a)
    b = trim(b)
    while b:
        _, r = p_divmod(F, a, b)
        a, b = b, r
    if a:
        inv_lc = F.inv(a[-1])
        a = [F.mul(c, inv_lc) for c in a]
    return a


def p_egcd(F: GF2Ext, a: list[int], b: list[int]) -> tuple[list[int], list[int], list[int]]:
    u0, u1 = [1], []
    v0, v1 = [], [1]
    a, b = trim(a), trim(b)
    while b:
        q, r = p_divmod(F, a, b)
        a, b = b, r
        u0, u1 = u1, p_add(u0, p_mul(F, q, u1))
        v0, v1 = v1, p_add(v0, p_mul(F, q, v1))
    if a:
        inv_lc = F.inv(a[-1])
        a = [F.mul(c, inv_lc) for c in a]
        u0 = [F.mul(c, inv_lc) for c in u0]
        v0 = [F.mul(c, inv_lc) for c in v0]
    return a, u0, v0


def p_powmod(F: GF2Ext, base: list[int], exp: int, mod: list[int]) -> list[int]:
    res = [1]
    cur = p_divmod(F, base, mod)[1]
    while exp > 0:
        if exp & 1:
            res = p_divmod(F, p_mul(F, res, cur), mod)[1]
        cur = p_divmod(F, p_mul(F, cur, cur), mod)[1]
        exp >>= 1
    return res


def p_deriv1(f: list[int]) -> list[int]:
    out = []
    for k in range(1, len(f), 2):
        while len(out) < k:
            out.append(0)
        out[k - 1] = f[k]
    return trim(out)


def p_hasse2(f: list[int]) -> list[int]:
    if len(f) <= 2:
        return []
    out = [0] * (len(f) - 2)
    for k in range(2, len(f)):
        if ((k * (k - 1) // 2) & 1) and f[k] != 0:
            out[k - 2] = f[k]
    return trim(out)


def count_irred_ddf(F: GF2Ext, f: list[int]) -> int:
    """Exact number of irreducible factors of squarefree monic f over GF(q) via DDF."""
    rem = list(f)
    h = [0, 1]  # T
    k = 1
    total_r = 0
    q = F.q
    while len(rem) - 1 >= 2 * k:
        h = p_powmod(F, h, q, rem)
        diff = p_add(h, [0, 1])  # h - T
        g = p_gcd(F, diff, rem)
        dg = len(g) - 1
        if dg > 0:
            assert dg % k == 0
            total_r += dg // k
            rem, r = p_divmod(F, rem, g)
            assert not r
            h = p_divmod(F, h, rem)[1] if rem and len(rem) > 1 else []
        k += 1
    if len(rem) > 1:
        total_r += 1
    return total_r


def count_irred_berlekamp(F: GF2Ext, f: list[int]) -> int:
    """Independent cross-check via Berlekamp Frobenius matrix rank."""
    d = len(f) - 1
    q = F.q
    # Build Q - I where col j is T^{j*q} mod f
    mat = [[0] * d for _ in range(d)]
    tq = p_powmod(F, [0, 1], q, f)
    cur = [1]
    for j in range(d):
        for i in range(len(cur)):
            mat[i][j] ^= cur[i]
        mat[j][j] ^= 1
        cur = p_divmod(F, p_mul(F, cur, tq), f)[1]
    # Row-reduce over F_{2^a}
    rank = 0
    for col in range(d):
        piv = -1
        for r in range(rank, d):
            if mat[r][col] != 0:
                piv = r
                break
        if piv == -1:
            continue
        mat[rank], mat[piv] = mat[piv], mat[rank]
        inv_p = F.inv(mat[rank][col])
        for c in range(col, d):
            mat[rank][c] = F.mul(mat[rank][c], inv_p)
        for r in range(d):
            if r != rank and mat[r][col] != 0:
                factor = mat[r][col]
                for c in range(col, d):
                    mat[r][c] ^= F.mul(factor, mat[rank][c])
        rank += 1
    return d - rank


def op_e2_ext(F: GF2Ext, g: list[int], f: list[int]) -> int:
    """Compute e_2(M_g) in F_{2^a} for multiplication by g mod f in basis 1..T^{d-1}."""
    d = len(f) - 1
    cols: list[list[int]] = []
    cur = p_divmod(F, g, f)[1]
    for _ in range(d):
        v = cur + [0] * (d - len(cur))
        cols.append(v[:d])
        cur = p_divmod(F, p_mul(F, cur, [0, 1]), f)[1]
    mt = F.mul_table
    e2 = 0
    for i in range(d):
        mii = cols[i][i]
        row_ii = mt[mii]
        ci = cols[i]
        for j in range(i + 1, d):
            e2 ^= row_ii[cols[j][j]] ^ mt[ci[j]][cols[j][i]]
    return e2


def run_7a() -> None:
    print("=== [7A] Universal F_{2^a}[T] Hasse-e_2 Berlekamp Parity Law ===")
    t0 = time.time()
    fields = [
        ("F_4", GF2Ext(2, 0b111), [2, 3, 4, 5]),
        ("F_8", GF2Ext(3, 0b1011), [2, 3, 4]),
    ]
    for fname, F, degs in fields:
        print(f"\nField {fname} (a={F.a}, q={F.q}):")
        for d in degs:
            total_monic = F.q ** d
            sqf_cnt = 0
            mismatches = 0
            berlekamp_mismatches = 0
            mu_counts = {1: 0, -1: 0}
            for code in range(total_monic):
                f = [0] * (d + 1)
                x = code
                for i in range(d):
                    f[i] = x & (F.q - 1)
                    x >>= F.a
                f[d] = 1
                df = p_deriv1(f)
                gcd_f, inv_df, _ = p_egcd(F, df, f)
                if gcd_f != [1]:
                    continue
                sqf_cnt += 1
                r = count_irred_ddf(F, f)
                if (fname == "F_4" and d <= 4) or (fname == "F_8" and d <= 3):
                    r_b = count_irred_berlekamp(F, f)
                    if r_b != r:
                        berlekamp_mismatches += 1
                mu_exact = -1 if (r & 1) else 1
                mu_counts[mu_exact] += 1

                d2f = p_hasse2(f)
                num = p_mul(F, [0, 1], d2f)  # T * D^{(2)} f
                g = p_divmod(F, p_mul(F, num, inv_df), f)[1]
                e2_val = op_e2_ext(F, g, f)
                tr_e2 = F.trace(e2_val)
                pred_bit = (d + F.a * (d // 4) + tr_e2) & 1
                mu_pred = -1 if pred_bit else 1
                if mu_pred != mu_exact:
                    mismatches += 1

            print(
                f"  d={d}: sqf={sqf_cnt:5d}, mu={{+1:{mu_counts[1]}, -1:{mu_counts[-1]}}}, "
                f"law_mismatches={mismatches}, ddf_vs_berlekamp_mismatches={berlekamp_mismatches}"
            )
            assert mismatches == 0
            assert berlekamp_mismatches == 0

    # Separable root-set identity checks over F_16
    F16 = GF2Ext(4, 0b10011)
    rng = random.Random(20261213)

    # Exhaustive 3-root cancellation check over all triples in F_16
    three_root_fails = 0
    elts = list(range(16))
    for i in range(16):
        for j in range(i + 1, 16):
            for k in range(j + 1, 16):
                a, b, c = elts[i], elts[j], elts[k]
                # For {a,b} with third element c:
                # a/(a+b) * b/(b+c) + a/(a+c) * b/(b+a) + a/(a+c) * b/(b+c) == 0
                t1 = F16.mul(F16.mul(a, F16.inv(a ^ b)), F16.mul(b, F16.inv(b ^ c)))
                t2 = F16.mul(F16.mul(a, F16.inv(a ^ c)), F16.mul(b, F16.inv(b ^ a)))
                t3 = F16.mul(F16.mul(a, F16.inv(a ^ c)), F16.mul(b, F16.inv(b ^ c)))
                if (t1 ^ t2 ^ t3) != 0:
                    three_root_fails += 1

    # Random distinct root sets in F_16 for d = 2..10 checking e_2(M_g) == beta(f) + C(d, 4)
    root_id_checks = 0
    root_id_fails = 0
    for d in range(2, 11):
        trials = 100
        for _ in range(trials):
            roots = rng.sample(elts, d)
            f = [1]
            for rt in roots:
                f = p_mul(F16, f, [rt, 1])
            df = p_deriv1(f)
            gcd_f, inv_df, _ = p_egcd(F16, df, f)
            assert gcd_f == [1]
            g = p_divmod(F16, p_mul(F16, p_mul(F16, [0, 1], p_hasse2(f)), inv_df), f)[1]
            e2_op = op_e2_ext(F16, g, f)

            beta = 0
            for idx1 in range(d):
                for idx2 in range(idx1 + 1, d):
                    x, y = roots[idx1], roots[idx2]
                    dxy = x ^ y
                    beta ^= F16.mul(F16.mul(x, y), F16.inv(F16.mul(dxy, dxy)))
            c4 = (d * (d - 1) * (d - 2) * (d - 3) // 24) & 1
            if e2_op != (beta ^ c4):
                root_id_fails += 1
            root_id_checks += 1

    print(
        f"\nRoot-set algebra over F_16: 3-root_pair_fails={three_root_fails}/560, "
        f"e2_eq_beta_plus_binom4_fails={root_id_fails}/{root_id_checks} "
        f"(elapsed {time.time() - t0:.2f}s)"
    )
    assert three_root_fails == 0
    assert root_id_fails == 0


# ============================================================================
# Part 7B: Part58 Coprime-Wall Stratification over F_2[T]
# ============================================================================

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


def run_7b() -> None:
    print("\n=== [7B] Part58 Coprime-Wall Stratification g = gcd(a, c) for h = T^2 + T ===")
    t0 = time.time()
    MAX_DEG = 14
    mu = build_f2_mu(MAX_DEG)
    h = 0b110  # T^2 + T = T(T+1)
    g_list = [0b1, 0b10, 0b11, 0b110]
    g_names = {0b1: "1", 0b10: "T", 0b11: "T+1", 0b110: "T^2+T"}

    # Precompute gcd(r1, r2) for all r1, r2 dividing h
    gcd_pair = {(r1, r2): f2_gcd(r1, r2) for r1 in g_list for r2 in g_list}

    for n in [10, 11, 12, 13, 14]:
        L = (9 * n) // 20
        N = 1 << n
        base = 1 << n

        # For each k in [L+1, n], split divisor sum by r = gcd(a, T^2+T)
        by_k_r: dict[int, dict[int, list[int]]] = {}
        for k in range(L + 1, n + 1):
            db = n - k
            buckets = {r: [0] * N for r in g_list}
            if db > 0:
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
        T_total = 0
        L1_total = 0
        L1_noncoprime_pooled = 0

        for k in range(L + 1, n + 1):
            for l in range(L + 1, n + 1):
                if k + l <= n:
                    continue
                hook_g = {g: 0 for g in g_list}
                for r1 in g_list:
                    ak = by_k_r[k][r1]
                    for r2 in g_list:
                        cl = by_k_r[l][r2]
                        val = 0
                        for w in range(N):
                            val += ak[w] * cl[w ^ h]
                        hook_g[gcd_pair[(r1, r2)]] += val
                hook_tot = 0
                hook_noncop = 0
                for g in g_list:
                    vg = hook_g[g]
                    T_by_g[g] += vg
                    L1_by_g[g] += abs(vg)
                    hook_tot += vg
                    if g != 0b1:
                        hook_noncop += vg
                T_total += hook_tot
                L1_total += abs(hook_tot)
                L1_noncoprime_pooled += abs(hook_noncop)

        assert T_total == sum(T_by_g.values())
        print(f"\n--- n = {n}, L = {L} ---")
        print(
            f"  {'Sector g=gcd(a,c)':22s} | {'T_>^(g)/2^n':>11s} | {'L1_hook^(g)/2^n':>15s}"
        )
        for g in g_list:
            print(
                f"  g = {g_names[g]:18s} | {T_by_g[g] / N:+11.6f} | {L1_by_g[g] / N:15.6f}"
            )
        T_noncop = sum(T_by_g[g] for g in g_list if g != 1)
        print(
            f"  g != 1 (pooled hook)   | {T_noncop / N:+11.6f} | {L1_noncoprime_pooled / N:15.6f}"
        )
        print(
            f"  TOTAL (all g)          | {T_total / N:+11.6f} | {L1_total / N:15.6f}"
        )

    print(f"\nExp 7B completed in {time.time() - t0:.2f}s")


def main() -> None:
    run_7a()
    run_7b()


if __name__ == "__main__":
    main()
