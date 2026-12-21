#!/usr/bin/env python3
"""Wave S20: Deterministic verification of alien mechanisms and 5-wall atlas over F_5[T], F_7[T].

Author: nap
Pure Python 3 stdlib, deterministic seeds, UTF-8 no-BOM + LF, Zero-PII, relative paths only.
"""

from __future__ import annotations

import cmath
import itertools
import json
import math
import pathlib
import random
import time


# ==============================================================================
# Polynomial arithmetic over F_p[T] (lists of ints mod p, low-to-high, trimmed)
# Zero polynomial is represented as [0].
# ==============================================================================

def p_trim(a: list[int], p: int) -> list[int]:
    out = [x % p for x in a]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def p_deg(a: list[int]) -> int:
    return -1 if (len(a) == 1 and a[0] == 0) else (len(a) - 1)


def p_add(a: list[int], b: list[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    return p_trim([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)], p)


def p_sub(a: list[int], b: list[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    return p_trim([(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(n)], p)


def p_mul(a: list[int], b: list[int], p: int) -> list[int]:
    if (len(a) == 1 and a[0] == 0) or (len(b) == 1 and b[0] == 0):
        return [0]
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] = (r[i + j] + x * y) % p
    return p_trim(r, p)


def p_scale(a: list[int], c: int, p: int) -> list[int]:
    c %= p
    if c == 0:
        return [0]
    return p_trim([(x * c) % p for x in a], p)


def p_shift(a: list[int], k: int) -> list[int]:
    if len(a) == 1 and a[0] == 0:
        return [0]
    return [0] * k + a


def p_divmod(a: list[int], b: list[int], p: int) -> tuple[list[int], list[int]]:
    a = p_trim(a[:], p)
    b = p_trim(b, p)
    db = p_deg(b)
    if db < 0:
        raise ZeroDivisionError("division by zero polynomial")
    inv_lc = pow(b[-1], p - 2, p)
    if p_deg(a) < db:
        return [0], a
    q = [0] * (len(a) - db)
    while p_deg(a) >= db:
        d = len(a) - 1 - db
        c = (a[-1] * inv_lc) % p
        q[d] = c
        for i in range(db + 1):
            a[d + i] = (a[d + i] - c * b[i]) % p
        a = p_trim(a, p)
    return p_trim(q, p), a


def p_gcd(a: list[int], b: list[int], p: int) -> list[int]:
    a, b = p_trim(a, p), p_trim(b, p)
    while p_deg(b) >= 0:
        _, r = p_divmod(a, b, p)
        a, b = b, r
    if p_deg(a) < 0:
        return [0]
    return p_scale(a, pow(a[-1], p - 2, p), p)


def p_deriv(a: list[int], p: int) -> list[int]:
    if len(a) <= 1:
        return [0]
    return p_trim([(i * a[i]) % p for i in range(1, len(a))], p)


def p_eval(a: list[int], x: int, p: int) -> int:
    val = 0
    for c in reversed(a):
        val = (val * x + c) % p
    return val


def p_powmod(base: list[int], exp: int, mod: list[int], p: int) -> list[int]:
    res = [1]
    b = p_divmod(base, mod, p)[1]
    while exp > 0:
        if exp & 1:
            res = p_divmod(p_mul(res, b, p), mod, p)[1]
        b = p_divmod(p_mul(b, b, p), mod, p)[1]
        exp >>= 1
    return res


def p_is_irred(f: list[int], p: int) -> bool:
    d = p_deg(f)
    if d <= 0:
        return False
    if d == 1:
        return True
    xp = [0, 1]
    for _ in range(1, d // 2 + 1):
        xp = p_powmod(xp, p, f, p)
        if p_deg(p_gcd(p_sub(xp, [0, 1], p), f, p)) > 0:
            return False
    return True


def p_res(a: list[int], b: list[int], p: int) -> int:
    a, b = p_trim(a, p), p_trim(b, p)
    da, db = p_deg(a), p_deg(b)
    if da < 0 or db < 0:
        return 0
    if da == 0:
        return pow(a[0], db, p)
    if db == 0:
        return pow(b[0], da, p)
    _, r = p_divmod(a, b, p)
    dr = p_deg(r)
    if dr < 0:
        return 0
    sign = -1 if ((da * db) % 2 == 1) else 1
    return (sign * pow(b[-1], da - dr, p) * p_res(b, r, p)) % p


def p_disc(f: list[int], p: int) -> int:
    d = p_deg(f)
    if d <= 0:
        return 1 if d == 0 else 0
    df = p_deriv(f, p)
    if p_deg(df) < 0:
        return 0
    sign = -1 if ((d * (d - 1) // 2) % 2 == 1) else 1
    return (sign * pow(f[-1], p - 2, p) * p_res(f, df, p)) % p


def chi2(x: int, p: int) -> int:
    x %= p
    if x == 0:
        return 0
    return 1 if pow(x, (p - 1) // 2, p) == 1 else -1


def p_mu_pellet(f: list[int], p: int) -> int:
    """Exact Mobius function for monic f in F_p[T] (odd p) via Pellet."""
    n = p_deg(f)
    assert f[-1] == 1
    dval = p_disc(f, p)
    if dval == 0:
        return 0
    return ((-1) ** n) * chi2(dval, p)


def p_frob(g: list[int], p: int) -> list[int]:
    """g(T^p) over F_p (where c^p = c)."""
    if p_deg(g) <= 0:
        return g[:]
    r = [0] * (p * (len(g) - 1) + 1)
    for i, c in enumerate(g):
        r[p * i] = c % p
    return p_trim(r, p)


def p_compose_poly(f: list[int], g: list[int], p: int) -> list[int]:
    """Evaluate f(g(T)) in F_p[T]."""
    res = [0]
    for c in reversed(f):
        res = p_add(p_mul(res, g, p), [c], p)
    return res


def enum_box(deg_lt: int, p: int) -> list[list[int]]:
    out = []
    for cs in itertools.product(range(p), repeat=deg_lt):
        out.append(p_trim(list(cs), p))
    return out


def enum_monic(d: int, p: int) -> list[list[int]]:
    out = []
    for cs in itertools.product(range(p), repeat=d):
        out.append(list(cs) + [1])
    return out


def is_y_smooth(f: list[int], y: int, p: int, small_primes: list[list[int]] | None = None) -> tuple[int, bool]:
    """Strip primes <= y0 if small_primes given, return (deg_rough, is_y_smooth)."""
    f = p_trim(f, p)
    if p_deg(f) <= 0:
        return 0, True
    f = p_scale(f, pow(f[-1], p - 2, p), p)
    if small_primes is not None:
        for sp in small_primes:
            while len(f) >= len(sp):
                q, r = p_divmod(f, sp, p)
                if p_deg(r) < 0:
                    f = q
                else:
                    break
    deg_r = p_deg(f)
    if deg_r <= y:
        return deg_r, True
    rem = f
    while p_deg(rem) > y:
        g = p_gcd(rem, p_deriv(rem, p), p)
        if p_deg(g) == p_deg(rem):
            rem = [rem[p * i] for i in range((len(rem) - 1) // p + 1)]
            continue
        sf = p_divmod(rem, g, p)[0]
        cur = sf
        xp = [0, 1]
        d = 1
        while p_deg(cur) >= 2 * d and d <= y:
            xp = p_powmod(xp, p, cur, p)
            fac = p_gcd(p_sub(xp, [0, 1], p), cur, p)
            if p_deg(fac) > 0:
                cur = p_divmod(cur, fac, p)[0]
                xp = p_divmod(xp, cur, p)[1]
            d += 1
        if p_deg(cur) > y:
            return deg_r, False
        rem = g
    return deg_r, True


def gf_rank_and_nullity(rows: list[list[int]], ncols: int, p: int) -> tuple[int, list[int]]:
    mat = [r[:] for r in rows]
    nr = len(mat)
    pivs: list[int] = []
    r_idx = 0
    for col in range(ncols):
        piv = -1
        for i in range(r_idx, nr):
            if mat[i][col] % p != 0:
                piv = i
                break
        if piv == -1:
            continue
        mat[r_idx], mat[piv] = mat[piv], mat[r_idx]
        inv = pow(mat[r_idx][col], p - 2, p)
        mat[r_idx] = [(x * inv) % p for x in mat[r_idx]]
        for i in range(nr):
            if i != r_idx and mat[i][col] % p != 0:
                fac = mat[i][col]
                mat[i] = [(mat[i][j] - fac * mat[r_idx][j]) % p for j in range(ncols)]
        pivs.append(col)
        r_idx += 1
    free = [c for c in range(ncols) if c not in pivs]
    return len(free), free


def p_inv_mod(a: list[int], mod: list[int], p: int) -> list[int]:
    r0, r1 = p_trim(mod, p), p_divmod(a, mod, p)[1]
    t0, t1 = [0], [1]
    while p_deg(r1) >= 0:
        q, r2 = p_divmod(r0, r1, p)
        r0, r1 = r1, r2
        t0, t1 = t1, p_sub(t0, p_mul(q, t1, p), p)
    assert p_deg(r0) == 0, "not invertible mod"
    return p_scale(t0, pow(r0[0], p - 2, p), p)


def p_crt(a1: list[int], m1: list[int], a2: list[int], m2: list[int], p: int) -> list[int]:
    inv = p_inv_mod(m1, m2, p)
    k = p_divmod(p_mul(p_sub(a2, a1, p), inv, p), m2, p)[1]
    return p_add(a1, p_mul(m1, k, p), p)


# ==============================================================================
# Suite 1: Iterated q-van der Corput on Frobenius Fibers (Theorem 1)
# ==============================================================================

def suite_1_qvdc() -> dict:
    def check_case(p: int, n: int, m: int, deg_list: list[int], deg_rem: int, require_irred_rem: bool, do_2step: bool, label: str) -> dict:
        rng = random.Random(20261221 + p * 100 + n)
        Hs: list[list[int]] = []
        used: set[tuple[int, ...]] = set()
        for d in deg_list:
            while True:
                cand = [rng.randrange(p) for _ in range(d)] + [1]
                t = tuple(cand)
                if t not in used and p_is_irred(cand, p):
                    Hs.append(cand)
                    used.add(t)
                    break
        prod_H = [1]
        for h in Hs:
            prod_H = p_mul(prod_H, h, p)

        H_rem = None
        if require_irred_rem:
            for _ in range(40000):
                cand = [rng.randrange(p) for _ in range(deg_rem)] + [1]
                if tuple(cand) in used or not p_is_irred(cand, p):
                    continue
                H_try = p_mul(prod_H, cand, p)
                if all(H_try[i] == 0 for i in range(p - 1, len(H_try), p)):
                    H_rem = cand
                    break
        if H_rem is None:
            for _ in range(60000):
                cand = [rng.randrange(p) for _ in range(deg_rem)] + [1]
                if p_deg(p_gcd(cand, p_deriv(cand, p), p)) > 0:
                    continue
                if p_deg(p_gcd(cand, prod_H, p)) > 0:
                    continue
                H_try = p_mul(prod_H, cand, p)
                if all(H_try[i] == 0 for i in range(p - 1, len(H_try), p)):
                    H_rem = cand
                    break
        assert H_rem is not None, f"Failed to find integrable H for {label}"

        H_raw = p_mul(prod_H, H_rem, p)
        IH = [0] * (len(H_raw) + 1)
        for i, c in enumerate(H_raw):
            if c:
                IH[i + 1] = (c * pow((i + 1) % p, p - 2, p)) % p
        inv_lc = pow(IH[-1], p - 2, p)
        IH = p_scale(IH, inv_lc, p)
        H = p_scale(H_raw, inv_lc, p)
        viol = 0
        if p_deriv(IH, p) != H or p_deg(IH) != n or IH[-1] != 1:
            viol += 1

        # Factor H_rem into irreducibles (for exact Frob^{-1} check)
        factors_all = Hs + []
        # Simple factor extraction for H_rem (deg <= 7)
        rem_f = p_scale(H_rem, pow(H_rem[-1], p - 2, p), p)
        d = 1
        while p_deg(rem_f) > 0:
            if 2 * d > p_deg(rem_f):
                factors_all.append(rem_f)
                break
            found = False
            for cand in enum_monic(d, p):
                q_p, r_p = p_divmod(rem_f, cand, p)
                if p_deg(r_p) < 0:
                    factors_all.append(cand)
                    rem_f = q_p
                    found = True
                    break
            if not found:
                d += 1

        # Verify squarefree & pairwise coprime
        prod_check = [1]
        for fac in factors_all:
            if not p_is_irred(fac, p):
                viol += 1
            prod_check = p_mul(prod_check, fac, p)
        if p_scale(prod_check, H[-1], p) != H:
            viol += 1

        # Build CRT inverse-Frobenius root r_H satisfying r_H^p == IH (mod H)
        r_H = [0]
        cur_mod = [1]
        for fac in factors_all:
            df = p_deg(fac)
            ih_mod = p_divmod(IH, fac, p)[1]
            r_fac = p_powmod(ih_mod, p ** (df - 1), fac, p)
            if p_powmod(r_fac, p, fac, p) != ih_mod:
                viol += 1
            r_H = p_crt(r_H, cur_mod, r_fac, fac, p)
            cur_mod = p_mul(cur_mod, fac, p)
        if p_powmod(r_H, p, H, p) != p_divmod(IH, H, p)[1]:
            viol += 1

        # Verify exact Frob_p^{-1} identity and Pellet identity across all G in V_m
        Vm = enum_box(m, p)
        idx_map = {tuple(G + [0] * (m - len(G))): idx for idx, G in enumerate(Vm)}
        s2 = 0
        s3 = 0
        s2_frob = 0
        sign_pellet = ((-1) ** n) * chi2(-1, p) ** (n * (n - 1) // 2)
        for idx, G in enumerate(Vm):
            F = p_add(IH, p_frob(G, p), p)
            c0 = chi2(p_res(F, H, p), p)
            c1 = chi2(p_res(p_add(F, [1], p), H, p), p)
            c2 = chi2(p_res(p_add(F, [2], p), H, p), p)
            # Check Frob^{-1} equality on every G
            f0 = chi2(p_res(p_add(r_H, G, p), H, p), p)
            f1 = chi2(p_res(p_add(p_add(r_H, [1], p), G, p), H, p), p)
            if f0 != c0 or f1 != c1:
                viol += 1
            # Spot-check against full p_mu_pellet on first 20 elements
            if idx < 20:
                if p_mu_pellet(F, p) != sign_pellet * c0:
                    viol += 1
                if p_mu_pellet(p_add(F, [1], p), p) != sign_pellet * c1:
                    viol += 1
            s2 += c0 * c1
            s2_frob += f0 * f1
            s3 += c0 * c1 * c2
        if s2 != s2_frob:
            viol += 1

        # Exact 1-step q-VdC CS bound peeling H1
        H1 = Hs[0]
        H_after1 = [1]
        for h in Hs[1:] + [H_rem]:
            H_after1 = p_mul(H_after1, h, p)
        K1 = enum_box(m - p_deg(H1), p)
        r1_vals = [
            chi2(p_res(p_add(IH, p_frob(G, p), p), H_after1, p), p)
            * chi2(p_res(p_add(p_add(IH, [1], p), p_frob(G, p), p), H_after1, p), p)
            for G in Vm
        ]
        rhs1 = 0
        for k0 in K1:
            sh0 = p_mul(k0, H1, p)
            for k1 in K1:
                sh1 = p_mul(k1, H1, p)
                inner = 0
                for G in Vm:
                    g0 = p_add(G, sh0, p)
                    g1 = p_add(G, sh1, p)
                    inner += r1_vals[idx_map[tuple(g0 + [0] * (m - len(g0)))]] * r1_vals[idx_map[tuple(g1 + [0] * (m - len(g1)))]]
                rhs1 += inner
        b1 = math.sqrt(len(Vm) * rhs1 / (len(K1) ** 2))
        if abs(s2) > b1 + 1e-9 or b1 >= len(Vm):
            viol += 1

        # Exact 2-step q-VdC CS bound peeling H1, H2
        b2 = None
        if do_2step:
            H2 = Hs[1]
            H_after2 = [1]
            for h in Hs[2:] + [H_rem]:
                H_after2 = p_mul(H_after2, h, p)
            K2 = enum_box(m - p_deg(H2), p)
            r2_vals = [
                chi2(p_res(p_add(IH, p_frob(G, p), p), H_after2, p), p)
                * chi2(p_res(p_add(p_add(IH, [1], p), p_frob(G, p), p), H_after2, p), p)
                for G in Vm
            ]
            rhs2 = 0
            for k10 in K1:
                s10 = p_mul(k10, H1, p)
                for k11 in K1:
                    s11 = p_mul(k11, H1, p)
                    for k20 in K2:
                        s20 = p_mul(k20, H2, p)
                        for k21 in K2:
                            s21 = p_mul(k21, H2, p)
                            shs = [p_add(s10, s20, p), p_add(s10, s21, p), p_add(s11, s20, p), p_add(s11, s21, p)]
                            inner = 0
                            for G in Vm:
                                prod_v = 1
                                for sh in shs:
                                    gs = p_add(G, sh, p)
                                    prod_v *= r2_vals[idx_map[tuple(gs + [0] * (m - len(gs)))]]
                                inner += prod_v
                            rhs2 += inner
            b2 = ((len(Vm) ** 3) * rhs2 / ((len(K1) ** 2) * (len(K2) ** 2))) ** 0.25
            if abs(s2) > b2 + 1e-9 or b2 >= len(Vm):
                viol += 1

        return {
            "label": label,
            "p": p, "n": n, "m": m, "Vm_size": len(Vm),
            "deg_H": p_deg(H), "deg_blocks": deg_list, "deg_H_rem": p_deg(H_rem),
            "H_rem_irred": p_is_irred(H_rem, p),
            "S2": s2, "S3": s3, "sqrt_Vm": round(math.sqrt(len(Vm)), 4),
            "K1_size": len(K1),
            "cs_1step_bound": round(b1, 4),
            "cs_2step_bound": round(b2, 4) if b2 is not None else None,
            "violations": viol,
        }

    c_f5 = check_case(5, 16, 3, [2, 2, 2, 2], 7, True, True, "F5_n16_4block")
    c_f7 = check_case(7, 15, 2, [1, 1, 1, 1, 2, 2, 2], 4, False, False, "F7_n15_7block")
    return {
        "suite": "iterated_qvdc_frobenius_fibers",
        "cases": [c_f5, c_f7],
        "total_violations": c_f5["violations"] + c_f7["violations"],
    }


# ==============================================================================
# Suite 2: Quadratic-Pullback Trivialization No-Go Theorem (Mechanism 5)
# ==============================================================================

def suite_2_quadratic_pullback() -> dict:
    p = 5
    rng = random.Random(20260205)
    # Verify exact sum_{c in F_5} chi2(c) chi2(c+1) = -1
    char_sum = sum(chi2(c, p) * chi2(c + 1, p) for c in range(p))
    viol = 0 if char_sum == -1 else 1
    cases = []

    for m in [2, 3, 4]:
        n = 2 * m
        all_F = enum_monic(m, p)
        sample_F = all_F if m <= 3 else rng.sample(all_F, 200)
        exhaustive = (m <= 3)
        disc_mm = 0
        mu_mm = 0
        chowla_sum = 0
        by_f0_sqf: dict[int, list[int]] = {c: [0, 0] for c in range(p)}
        by_f0_chowla: dict[int, list[int]] = {c: [0, 0] for c in range(p)}

        for a in [0, 1]:
            g = [(-a) % p, 1]  # T - a
            g2 = p_mul(g, g, p)  # (T - a)^2
            s_a = 0
            for F in sample_F:
                Fa = p_compose_poly(F, g2, p)
                d_fa = p_disc(Fa, p)
                d_f = p_disc(F, p)
                f0 = F[0] % p
                # Disc(F((T-a)^2)) = (-1)^m * 2^{2m} * F(0) * Disc(F)^2 (mod p)
                rhs_disc = (((-1) ** m) * pow(2, 2 * m, p) * f0 * d_f * d_f) % p
                if d_fa != rhs_disc:
                    disc_mm += 1
                mu_fa = p_mu_pellet(Fa, p)
                mu_f = p_mu_pellet(F, p)
                rhs_mu = ((-1) ** (2 * m)) * chi2(f0, p) * (mu_f * mu_f)
                if mu_fa != rhs_mu:
                    mu_mm += 1
                Fa1 = p_add(Fa, [1], p)
                val = mu_fa * p_mu_pellet(Fa1, p)
                s_a += val
                if a == 0:
                    F1 = p_add(F, [1], p)
                    both_sqf = 1 if (mu_f != 0 and p_mu_pellet(F1, p) != 0) else 0
                    by_f0_sqf[f0][0] += both_sqf
                    by_f0_sqf[f0][1] += 1
                    by_f0_chowla[f0][0] += val
                    by_f0_chowla[f0][1] += 1
            if a == 0:
                chowla_sum = s_a
            else:
                # Shift T -> T - a is an automorphism so sums must match identically
                if s_a != chowla_sum:
                    viol += 1

        viol += disc_mm + mu_mm
        sqf_prob_nonzero_f0 = {}
        for c in range(p):
            hits, tot = by_f0_sqf[c]
            sqf_prob_nonzero_f0[str(c)] = round(hits / tot, 6) if tot > 0 else None
        # Compute theoretical value from c-wise sqf pair density
        theory_avg = sum(
            chi2(c, p) * chi2(c + 1, p) * (by_f0_sqf[c][0] / by_f0_sqf[c][1])
            for c in range(p) if by_f0_sqf[c][1] > 0
        ) / p
        obs_avg = chowla_sum / len(sample_F)
        cases.append({
            "m": m, "n": n, "count": len(sample_F), "exhaustive": exhaustive,
            "disc_mismatches": disc_mm, "mu_mismatches": mu_mm,
            "chowla_sum_a0": chowla_sum,
            "obs_avg_bias": round(obs_avg, 6),
            "exact_decomp_bias": round(theory_avg, 6),
            "minus_1_over_5_times_3_over_5": -0.12,
            "sqf_pair_prob_by_f0": sqf_prob_nonzero_f0,
            "note": "Disc sign factor (-1)^m squares out of chi2 since chi2(-1)=+1 in F_5",
        })

    return {
        "suite": "quadratic_pullback_nogo",
        "char_sum_chi2_c_c1": char_sum,
        "cases": cases,
        "total_violations": viol,
    }


# ==============================================================================
# Suite 3: Exact (G0, G1) Bilinear Separation & Linear-Max Rank Theorem
# ==============================================================================

def power_iter_op_norm(M: list[list[int]], iters: int = 50) -> float:
    m = len(M)
    v = [1.0 / math.sqrt(m)] * m
    nv = 0.0
    for _ in range(iters):
        u = [sum(M[i][j] * v[j] for j in range(m)) for i in range(m)]
        nu = math.sqrt(sum(x * x for x in u))
        if nu == 0.0:
            return 0.0
        u = [x / nu for x in u]
        v = [sum(M[i][j] * u[i] for i in range(m)) for j in range(m)]
        nv = math.sqrt(sum(x * x for x in v))
        if nv == 0.0:
            return 0.0
        v = [x / nv for x in v]
    return nv


def suite_3_bilinear_separation() -> dict:
    p = 5
    rng = random.Random(42)
    viol = 0
    cases = []

    # n=12 (25x25, 3 trials exhaustive 625/625)
    for trial in range(3):
        n, k = 12, 2
        f2 = [rng.randrange(p) for _ in range(k)] + [1]
        f3 = [rng.randrange(p) for _ in range(k)]
        f4 = [rng.randrange(p) for _ in range(k)]
        F0 = p_add(p_add(p_shift(p_frob(f2, p), 2), p_shift(p_frob(f3, p), 3), p), p_shift(p_frob(f4, p), 4), p)
        B0 = p_deriv(F0, p)
        A0 = p_sub(F0, p_shift(B0, 1), p)
        G_list = enum_box(k, p)
        N = len(G_list)
        M = [[0] * N for _ in range(N)]
        mm = 0
        nnz = 0
        for i, g0 in enumerate(G_list):
            u1 = p_add(A0, p_frob(g0, p), p)
            u2 = p_add(u1, [1], p)
            for j, g1 in enumerate(G_list):
                den = p_add(B0, p_frob(g1, p), p)
                rhs = chi2(p_res(u1, den, p), p) * chi2(p_res(u2, den, p), p)
                F = p_add(p_add(F0, p_frob(g0, p), p), p_shift(p_frob(g1, p), 1), p)
                lhs = p_mu_pellet(F, p) * p_mu_pellet(p_add(F, [1], p), p)
                if lhs != rhs:
                    mm += 1
                M[i][j] = rhs
                if rhs != 0:
                    nnz += 1
        viol += mm
        op = power_iter_op_norm(M)
        rho = nnz / (N * N)
        mp_edge = 2.0 * math.sqrt(rho * N)
        cases.append({
            "n": n, "trial": trial, "matrix_dim": N, "checks": N * N, "mismatches": mm,
            "sum": sum(sum(r) for r in M), "rho": round(rho, 4),
            "op_norm": round(op, 4), "mp_edge": round(mp_edge, 4),
            "ratio_to_mp": round(op / mp_edge, 4),
        })

    # n=17 (125x125, spotcheck 25/25)
    n, k = 17, 3
    f2 = [rng.randrange(p) for _ in range(k)] + [1]
    f3 = [rng.randrange(p) for _ in range(k)]
    f4 = [rng.randrange(p) for _ in range(k)]
    F0 = p_add(p_add(p_shift(p_frob(f2, p), 2), p_shift(p_frob(f3, p), 3), p), p_shift(p_frob(f4, p), 4), p)
    B0 = p_deriv(F0, p)
    A0 = p_sub(F0, p_shift(B0, 1), p)
    G_list = enum_box(k, p)
    N = len(G_list)
    M2 = [[0] * N for _ in range(N)]
    mm2 = 0
    nnz2 = 0
    for i, g0 in enumerate(G_list):
        u1 = p_add(A0, p_frob(g0, p), p)
        u2 = p_add(u1, [1], p)
        for j, g1 in enumerate(G_list):
            den = p_add(B0, p_frob(g1, p), p)
            val = chi2(p_res(u1, den, p), p) * chi2(p_res(u2, den, p), p)
            M2[i][j] = val
            if val != 0:
                nnz2 += 1
            if i < 5 and j < 5:
                F = p_add(p_add(F0, p_frob(g0, p), p), p_shift(p_frob(g1, p), 1), p)
                if p_mu_pellet(F, p) * p_mu_pellet(p_add(F, [1], p), p) != val:
                    mm2 += 1
    viol += mm2
    op2 = power_iter_op_norm(M2)
    rho2 = nnz2 / (N * N)
    mp2 = 2.0 * math.sqrt(rho2 * N)
    cases.append({
        "n": n, "trial": 0, "matrix_dim": N, "checks": 25, "mismatches": mm2,
        "sum": sum(sum(r) for r in M2), "rho": round(rho2, 4),
        "op_norm": round(op2, 4), "mp_edge": round(mp2, 4),
        "ratio_to_mp": round(op2 / mp2, 4),
    })

    # Linear-max rank obstruction: exhaustive over all nonzero (a, b) in F_5[T]_{<=1}^2 (624 pairs)
    # a*F + b*F' = sum_{r=0}^4 (a*T^r + r*b*T^{r-1}) * f_r(T^5)
    # Coefficient of f_r vanishes identically iff a*T + r*b == 0 (for r>=1) or a == 0 (for r=0).
    max_killed = 0
    pairs_checked = 0
    polys_le1 = enum_box(2, p)
    for a in polys_le1:
        for b in polys_le1:
            if p_deg(a) < 0 and p_deg(b) < 0:
                continue
            pairs_checked += 1
            killed = 0
            for r in range(p):
                if r == 0:
                    coeff = a
                else:
                    coeff = p_add(p_shift(a, 1), p_scale(b, r, p), p)
                if p_deg(coeff) < 0:
                    killed += 1
            if killed > max_killed:
                max_killed = killed
    if max_killed != 1 or pairs_checked != 624:
        viol += 1

    return {
        "suite": "bilinear_separation_and_rank_max",
        "cases": cases,
        "rank_max_check": {"pairs_checked": pairs_checked, "max_components_killed": max_killed},
        "total_violations": viol,
    }


# ==============================================================================
# Suite 4: Halfway ODE Nullity & Newton-Trace Hankel K_U(V,W) Kill-Test
# ==============================================================================

def newton_power_sums(F: list[int], max_k: int, p: int) -> list[int]:
    n = p_deg(F)
    e = [0] * (n + 1)
    e[0] = 1
    for j in range(1, n + 1):
        e[j] = (((-1) ** j) * F[n - j]) % p
    ps = [0] * (max_k + 1)
    ps[0] = n % p
    for k in range(1, max_k + 1):
        s = 0
        for j in range(1, min(k, n) + 1):
            sign = 1 if (j % 2 == 1) else -1
            s = (s + sign * e[j] * ps[k - j]) % p
        if k <= n:
            sign = 1 if ((k - 1) % 2 == 0) else -1
            s = (s + sign * k * e[k]) % p
        ps[k] = s
    return ps


def suite_4_ode_and_hankel() -> dict:
    p = 5
    rng_ode = random.Random(7)
    viol = 0
    ode_cases = []
    for n in [12, 17, 20, 22]:
        F = [rng_ode.randrange(p) for _ in range(n)] + [1]
        Fp = p_deriv(F, p)
        r0, r1 = F, Fp
        u0, u1 = [1], [0]
        v0, v1 = [0], [1]
        while p_deg(r1) > n // 2:
            q, r2 = p_divmod(r0, r1, p)
            u2 = p_sub(u0, p_mul(q, u1, p), p)
            v2 = p_sub(v0, p_mul(q, v1, p), p)
            r0, r1, u0, u1, v0, v1 = r1, r2, u1, u2, v1, v2
        d_r1, d_r0 = p_deg(r1), p_deg(r0)

        def build_rows(pairs: list[tuple[list[int], list[int], int]]) -> list[list[int]]:
            rows = []
            for (uu, vv, dmax) in pairs:
                mdeg = max(p_deg(uu) + n - 1, p_deg(vv) + n - 2)
                for deg_k in range(dmax + 1, mdeg + 1):
                    row = [0] * n
                    for j in range(n):
                        c = 0
                        if 0 <= deg_k - j < len(uu):
                            c = (c + uu[deg_k - j]) % p
                        if j > 0 and 0 <= deg_k - (j - 1) < len(vv):
                            c = (c + j * vv[deg_k - (j - 1)]) % p
                        row[j] = c
                    rows.append(row)
            return rows

        d1, free1 = gf_rank_and_nullity(build_rows([(u1, v1, d_r1)]), n, p)
        d_both, free_both = gf_rank_and_nullity(build_rows([(u1, v1, d_r1), (u0, v0, d_r0)]), n, p)
        # Check high-degree free indices lie in resonant class j == n mod 5 (spaced by 5)
        high_free = [c for c in free_both if c >= 5]
        resonant_ok = (len(high_free) >= 1) and all((c % p) == (n % p) for c in high_free)
        if not resonant_ok or d1 != d_both:
            viol += 1
        ode_cases.append({
            "n": n, "deg_Fp": p_deg(Fp), "deg_r0_r1": [d_r0, d_r1],
            "deg_u1_v1": [p_deg(u1), p_deg(v1)],
            "nullity_1eq": d1, "nullity_2eq": d_both,
            "free_indices": free_both,
            "resonant_mod5_ok": resonant_ok,
        })

    # Newton-Trace Hankel K_U(V, W) kill-test + finite-difference exactness
    rng_h = random.Random(123)
    zeta = [cmath.exp(2j * math.pi * r / p) for r in range(p)]
    hankel_cases = []
    for (n, m, n_samples) in [(6, 3, 200), (9, 4, 100)]:
        U = [0] * m + [rng_h.randrange(p) for _ in range(n - m)] + [1]
        L_list = enum_box(m, p)
        H_list = [newton_power_sums(p_add(U, L, p), 2 * n - 2, p) for L in L_list]
        H1_list = [newton_power_sums(p_add(p_add(U, L, p), [1], p), 2 * n - 2, p) for L in L_list]
        # Verify exact quadratic in L (3rd finite difference == 0) and exact linear D_F = H_{F+1} - H_F (2nd diff == 0)
        max_diff3_H = 0
        max_diff2_D = 0
        for _ in range(25):
            L0 = [rng_h.randrange(p) for _ in range(m)]
            e1 = [rng_h.randrange(p) for _ in range(m)]
            e2 = [rng_h.randrange(p) for _ in range(m)]
            e3 = [rng_h.randrange(p) for _ in range(m)]
            # 3rd finite diff of H_F
            terms3 = []
            for b1 in (0, 1):
                for b2 in (0, 1):
                    for b3 in (0, 1):
                        Lv = L0[:]
                        for idx in range(m):
                            Lv[idx] = (Lv[idx] + b1 * e1[idx] + b2 * e2[idx] + b3 * e3[idx]) % p
                        sgn = -1 if ((b1 + b2 + b3) % 2 == 1) else 1
                        terms3.append((sgn, newton_power_sums(p_add(U, p_trim(Lv, p), p), 2 * n - 2, p)))
            for k in range(2 * n - 1):
                val = sum(sgn * vec[k] for sgn, vec in terms3) % p
                if val > max_diff3_H:
                    max_diff3_H = val
            # 2nd finite diff of D_F = H_{F+1} - H_F
            terms2 = []
            for b1 in (0, 1):
                for b2 in (0, 1):
                    Lv = L0[:]
                    for idx in range(m):
                        Lv[idx] = (Lv[idx] + b1 * e1[idx] + b2 * e2[idx]) % p
                    F_tmp = p_add(U, p_trim(Lv, p), p)
                    p0 = newton_power_sums(F_tmp, 2 * n - 2, p)
                    p1 = newton_power_sums(p_add(F_tmp, [1], p), 2 * n - 2, p)
                    diff = [(p1[k] - p0[k]) % p for k in range(2 * n - 1)]
                    sgn = -1 if ((b1 + b2) % 2 == 1) else 1
                    terms2.append((sgn, diff))
            for k in range(2 * n - 1):
                val = sum(sgn * vec[k] for sgn, vec in terms2) % p
                if val > max_diff2_D:
                    max_diff2_D = val
        if max_diff3_H != 0 or max_diff2_D != 0:
            viol += 1

        # Sample random (V, W) and compute K_U(V, W)
        nz = 0
        mags = []
        for _ in range(n_samples):
            V = [rng_h.randrange(p) for _ in range(n)]
            W = [rng_h.randrange(p) for _ in range(n)]
            VV = [0] * (2 * n - 1)
            WW = [0] * (2 * n - 1)
            for i in range(n):
                for j in range(n):
                    VV[i + j] = (VV[i + j] + V[i] * V[j]) % p
                    WW[i + j] = (WW[i + j] + W[i] * W[j]) % p
            S = 0j
            for ps, ps1 in zip(H_list, H1_list):
                val = 0
                for k in range(2 * n - 1):
                    val = (val + VV[k] * ps[k] + WW[k] * ps1[k]) % p
                S += zeta[val]
            mag = abs(S)
            mags.append(mag)
            if mag > 1e-6:
                nz += 1
        mean_mag = sum(mags) / len(mags)
        sqrt_L = math.sqrt(len(L_list))
        hankel_cases.append({
            "n": n, "m": m, "L_size": len(L_list), "n_samples": n_samples,
            "max_diff3_H": max_diff3_H, "max_diff2_D": max_diff2_D,
            "pr_nonzero": round(nz / n_samples, 4),
            "mean_abs_K": round(mean_mag, 4),
            "ratio_to_sqrt_L": round(mean_mag / sqrt_L, 4),
        })

    return {
        "suite": "ode_nullity_and_hankel_killtest",
        "ode_cases": ode_cases,
        "hankel_cases": hankel_cases,
        "total_violations": viol,
    }


# ==============================================================================
# Suite 5: Lemma proj p-dim Dual-Space Obstruction & COMP_1poly vs COMP_2poly
# ==============================================================================

def suite_5_lemma_proj_and_dual() -> dict:
    p, n, b, y, y0 = 5, 6, 2, 3, 1
    viol = 0
    small_primes = [f for d in range(1, y0 + 1) for f in enum_monic(d, p) if p_is_irred(f, p)]
    D0 = [0, 1, 1]  # T^2 + T (monic squarefree of deg 2 with T | D0)
    Dp0 = p_deriv(D0, p)

    deg_tot: dict[int, int] = {}
    deg_sm: dict[int, int] = {}
    records = []
    for idx in range(p ** n):
        F = []
        tmp = idx
        for _ in range(n):
            F.append(tmp % p)
            tmp //= p
        F.append(1)
        Fp = p_deriv(F, p)
        k1 = p_sub(p_mul(D0, Fp, p), p_mul(Dp0, F, p), p)
        k2 = p_sub(k1, Dp0, p)
        d1, s1 = is_y_smooth(k1, y, p, small_primes)
        d2, s2 = is_y_smooth(k2, y, p, small_primes)
        records.append((F[0], d1, s1, d2, s2))
        deg_tot[d1] = deg_tot.get(d1, 0) + 1
        if s1:
            deg_sm[d1] = deg_sm.get(d1, 0) + 1
        deg_tot[d2] = deg_tot.get(d2, 0) + 1
        if s2:
            deg_sm[d2] = deg_sm.get(d2, 0) + 1

    prob = {d: (deg_sm.get(d, 0) / deg_tot[d]) for d in deg_tot}
    fourier_summary = {}
    for name, fn in [
        ("RAW_1poly", lambda r: 1.0 if r[2] else 0.0),
        ("COMP_1poly", lambda r: (1.0 / prob[r[1]]) if r[2] else 0.0),
        ("RAW_2poly", lambda r: 1.0 if (r[2] and r[4]) else 0.0),
        ("COMP_2poly", lambda r: (1.0 / (prob[r[1]] * prob[r[3]])) if (r[2] and r[4]) else 0.0),
    ]:
        by_f0 = [0.0] * p
        cnt_f0 = [0] * p
        for r in records:
            by_f0[r[0]] += fn(r)
            cnt_f0[r[0]] += 1
        means = [by_f0[c] / cnt_f0[c] for c in range(p)]
        ov = sum(means) / p
        z = sum(means[c] * cmath.exp(2j * math.pi * c / p) for c in range(p)) / p
        rel_hat = abs(z) / ov if ov > 0 else 0.0
        fourier_summary[name] = {
            "mean": round(ov, 6),
            "by_F0": [round(x, 5) for x in means],
            "rel_hat_F0": round(rel_hat, 6),
        }

    # Check finite-place p-dim dual-space theorem for Q = T - 1, b = 3, all 40 irreducibles in P_3(F_5)
    # Write D(T) = sum_{u=0}^4 T^u d_u(T^5), evaluate v(D) = (d_0(1), ..., d_4(1)) in F_5^5.
    # For rank-1 finite-place functional alpha in F_5^5 (w(T^{u+5a}) = alpha_u * 1^a),
    # w(D * T^{5a}) = sum_u alpha_u d_u(1) = alpha . v(D).
    irreds_3 = [D for D in enum_monic(3, p) if p_is_irred(D, p)]
    hits_dim4 = 0
    for D in irreds_3:
        v = [0] * p
        for u in range(p):
            # d_u(T^5) has coeffs D[u + 5*j]; evaluating at 1 sums them mod 5
            v[u] = sum(D[u + p * j] for j in range((len(D) - 1 - u) // p + 1) if u + p * j < len(D)) % p
        nullity, _ = gf_rank_and_nullity([v], p, p)
        if nullity >= p - 1:
            hits_dim4 += 1
    if len(irreds_3) != 40 or hits_dim4 != 40:
        viol += 1

    # Sanity check: COMP_1poly drops |hat(F0)|/E dramatically vs RAW_1poly
    if fourier_summary["COMP_1poly"]["rel_hat_F0"] >= fourier_summary["RAW_1poly"]["rel_hat_F0"] / 10.0:
        viol += 1

    return {
        "suite": "lemma_proj_dual_and_compensated_weight",
        "params": {"p": p, "n": n, "b": b, "y": y, "y0": y0, "D0": D0, "total_monics": p ** n},
        "fourier_summary": fourier_summary,
        "dual_space_check": {
            "Q": "T-1", "b": 3, "irreds_count": len(irreds_3),
            "hits_with_nullity_ge_4": hits_dim4,
        },
        "total_violations": viol,
    }


def main() -> None:
    t0 = time.perf_counter()
    s1 = suite_1_qvdc()
    s2 = suite_2_quadratic_pullback()
    s3 = suite_3_bilinear_separation()
    s4 = suite_4_ode_and_hankel()
    s5 = suite_5_lemma_proj_and_dual()
    elapsed = round(time.perf_counter() - t0, 3)

    suites = [s1, s2, s3, s4, s5]
    total_violations = sum(s["total_violations"] for s in suites)
    payload = {
        "author": "nap",
        "wave": "S20",
        "elapsed_sec": elapsed,
        "total_violations": total_violations,
        "suites": suites,
    }

    out_path = pathlib.Path(__file__).resolve().parent.parent / "results" / "s20_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"S20_VERIFY_DONE elapsed={elapsed}s total_violations={total_violations}")
    for s in suites:
        print(f"  - {s['suite']}: violations={s['total_violations']}")
    if total_violations != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
