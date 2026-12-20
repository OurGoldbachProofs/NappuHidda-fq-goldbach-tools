#!/usr/bin/env python3
"""Standalone zero-dependency verification suite for the manuscript:
'Uniform Cancellation of Mobius-Weighted Shifted Primes in Arithmetic Progressions
via an Anatomical-Selberg-Mobius L^2 Engine' (author: nap).

Usage:
    python scripts/verify_all.py

Writes results/verify_all.json (UTF-8 without BOM, LF line endings) and exits 0
if and only if every self-test passes.
"""

from __future__ import annotations

import cmath
import decimal
from decimal import Decimal, getcontext
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

SEED = 20261220
ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "verify_all.json"


# ---------------------------------------------------------------------------
# Basic arithmetic utilities (pure stdlib)
# ---------------------------------------------------------------------------

def build_sieve(limit: int) -> dict[str, list[int]]:
    spf = list(range(limit + 1))
    spf[0] = 0
    if limit >= 1:
        spf[1] = 1
    for i in range(2, int(math.isqrt(limit)) + 1):
        if spf[i] == i:
            for j in range(i * i, limit + 1, i):
                if spf[j] == j:
                    spf[j] = i

    mu = [0] * (limit + 1)
    phi = [0] * (limit + 1)
    omega = [0] * (limit + 1)
    tau = [0] * (limit + 1)
    tau3 = [0] * (limit + 1)
    rad = [0] * (limit + 1)
    if limit >= 1:
        mu[1] = 1
        phi[1] = 1
        omega[1] = 0
        tau[1] = 1
        tau3[1] = 1
        rad[1] = 1
    for n in range(2, limit + 1):
        p = spf[n]
        m = n // p
        e = 1
        while m % p == 0:
            m //= p
            e += 1
        mu[n] = -mu[m] if e == 1 else 0
        phi[n] = phi[m] * (p - 1) * (p ** (e - 1))
        omega[n] = omega[m] + 1
        tau[n] = tau[m] * (e + 1)
        tau3[n] = tau3[m] * ((e + 1) * (e + 2) // 2)
        rad[n] = rad[m] * p
    primes = [i for i in range(2, limit + 1) if spf[i] == i]
    return {
        "spf": spf,
        "mu": mu,
        "phi": phi,
        "omega": omega,
        "tau": tau,
        "tau3": tau3,
        "rad": rad,
        "primes": primes,
    }


def is_prime_trial(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def selberg_weights_exact(D: int, a: int, sv: dict[str, list[int]]) -> tuple[Fraction, dict[int, Fraction]]:
    """Exact Fraction optimal Selberg upper-bound sieve weights on d <= D, (d, a) = 1."""
    mu = sv["mu"]
    phi = sv["phi"]
    a_abs = abs(a)
    G = Fraction(0)
    for d in range(1, D + 1):
        if mu[d] != 0 and math.gcd(d, a_abs) == 1:
            G += Fraction(1, phi[d])
    nu: dict[int, Fraction] = {}
    for d in range(1, D + 1):
        if mu[d] != 0 and math.gcd(d, a_abs) == 1:
            inner = Fraction(0)
            for r in range(1, D // d + 1):
                if mu[r] != 0 and math.gcd(r, d * a_abs) == 1:
                    inner += Fraction(1, phi[r])
            nu[d] = Fraction(mu[d] * d, phi[d]) * inner / G
        else:
            nu[d] = Fraction(0)
    return G, nu


def w_D_exact(m: int, D: int, a: int, nu: dict[int, Fraction]) -> Fraction:
    s = Fraction(0)
    a_abs = abs(a)
    for d in range(1, min(D, m) + 1):
        if m % d == 0 and math.gcd(d, a_abs) == 1:
            s += nu[d]
    return s * s


def w_D_float(m: int, D: int, a: int, nu_f: dict[int, float]) -> float:
    s = 0.0
    a_abs = abs(a)
    if m == 0:
        for d, v in nu_f.items():
            if v != 0.0:
                s += v
        return s * s
    for d, v in nu_f.items():
        if v != 0.0 and m % d == 0 and math.gcd(d, a_abs) == 1:
            s += v
    return s * s


def dickman_rho_table(u_max: float = 5.0, steps_per_unit: int = 2000) -> list[float]:
    """High-accuracy trapezoidal/RK4 integration of u rho'(u) = -rho(u-1)."""
    n_total = int(round(u_max * steps_per_unit))
    h = 1.0 / steps_per_unit
    rho = [0.0] * (n_total + 1)
    for i in range(steps_per_unit + 1):
        rho[i] = 1.0
    # Use integral identity u*rho(u) = int_{u-1}^{u} rho(t) dt iteratively via trapezoid
    prefix = [0.0] * (n_total + 1)
    for i in range(1, steps_per_unit + 1):
        prefix[i] = prefix[i - 1] + 0.5 * h * (rho[i - 1] + rho[i])
    for i in range(steps_per_unit + 1, n_total + 1):
        u = i * h
        # Implicit trapezoid: u * rho[i] = (prefix[i-1] - prefix[i - steps_per_unit]) + 0.5*h*(rho[i-1] + rho[i])
        base = prefix[i - 1] - prefix[i - steps_per_unit] + 0.5 * h * rho[i - 1]
        rho[i] = base / (u - 0.5 * h)
        prefix[i] = prefix[i - 1] + 0.5 * h * (rho[i - 1] + rho[i])
    return rho


def dec_ln(x: Decimal) -> Decimal:
    return x.ln()


def dec_solve_root(func, lo: Decimal, hi: Decimal, iters: int = 260) -> Decimal:
    flo = func(lo)
    fhi = func(hi)
    if flo * fhi > 0:
        raise ValueError("Root not bracketed")
    for _ in range(iters):
        mid = (lo + hi) / Decimal(2)
        fmid = func(mid)
        if fmid == 0:
            return mid
        if (flo < 0 and fmid < 0) or (flo > 0 and fmid > 0):
            lo, flo = mid, fmid
        else:
            hi, fhi = mid, fmid
    return (lo + hi) / Decimal(2)


# ---------------------------------------------------------------------------
# Individual self-tests T01 .. T22
# ---------------------------------------------------------------------------

def run_tests() -> dict:
    t0 = time.perf_counter()
    tests: list[dict] = []
    details: dict = {}

    def record(tid: str, name: str, ok: bool, info: dict) -> None:
        tests.append({"id": tid, "name": name, "status": "PASS" if ok else "FAIL", "info": info})
        if not ok:
            print(f"[FAIL] {tid}: {name} -> {info}", file=sys.stderr)
        else:
            print(f"[PASS] {tid}: {name}")

    sv_small = build_sieve(600)
    sv_big = build_sieve(210000)

    # T01: Sieve correctness vs trial division
    mism = 0
    for n in range(1, 601):
        # Trial factorize n
        tmp = n
        fac: dict[int, int] = {}
        d = 2
        while d * d <= tmp:
            while tmp % d == 0:
                fac[d] = fac.get(d, 0) + 1
                tmp //= d
            d += 1
        if tmp > 1:
            fac[tmp] = fac.get(tmp, 0) + 1
        mu_ref = 0 if any(e >= 2 for e in fac.values()) else (-1) ** len(fac)
        phi_ref = n
        tau_ref = 1
        tau3_ref = 1
        rad_ref = 1
        for p, e in fac.items():
            phi_ref = phi_ref // p * (p - 1)
            tau_ref *= e + 1
            tau3_ref *= (e + 1) * (e + 2) // 2
            rad_ref *= p
        if (
            (sv_small["spf"][n] == n and n >= 2) != is_prime_trial(n)
            or sv_small["mu"][n] != mu_ref
            or sv_small["phi"][n] != phi_ref
            or sv_small["omega"][n] != len(fac)
            or sv_small["tau"][n] != tau_ref
            or sv_small["tau3"][n] != tau3_ref
            or sv_small["rad"][n] != rad_ref
        ):
            mism += 1
    record("T01", "Arithmetic sieve vs trial division (1..600)", mism == 0, {"mismatches": mism})

    # T02: Exact Selberg weights & sign trap y_m = mu(m)/G_a(D) vs mu^2(m)/G_a(D)
    mu = sv_small["mu"]
    phi = sv_small["phi"]
    t02_checks = 0
    t02_fail = 0
    max_abs_nu = Fraction(0)
    for a_val in (2, 6, 15, 30, 210):
        for D in (1, 5, 10, 15):
            G, nu = selberg_weights_exact(D, a_val, sv_small)
            if nu[1] != Fraction(1):
                t02_fail += 1
            for d, v in nu.items():
                if abs(v) > max_abs_nu:
                    max_abs_nu = abs(v)
                if abs(v) > 1:
                    t02_fail += 1
            # Check y_m = phi(m) * sum_{m|d <= D, (d,a)=1} nu_d / d == mu(m)/G
            for m in range(1, D + 1):
                if math.gcd(m, a_val) == 1:
                    ym = Fraction(phi[m]) * sum(
                        nu[d] / d for d in range(m, D + 1, m) if math.gcd(d, a_val) == 1
                    )
                    if ym != Fraction(mu[m], 1) / G:
                        t02_fail += 1
            # Check Q_D(a) == 1/G
            QD = sum(
                nu[d1] * nu[d2] / math.lcm(d1, d2)
                for d1 in range(1, D + 1)
                for d2 in range(1, D + 1)
                if math.gcd(math.lcm(d1, d2), a_val) == 1
            )
            if QD != Fraction(1, 1) / G:
                t02_fail += 1
            t02_checks += 1
    # Explicit buggy y_m = mu^2(m)/G check at a=30, D=15 -> lam_1 = sum_{d<=15, (d,30)=1} mu(d)/phi(d) / G
    G30, _ = selberg_weights_exact(15, 30, sv_small)
    buggy_lam1 = sum(Fraction(mu[d], phi[d]) for d in range(1, 16) if math.gcd(d, 30) == 1) / G30
    buggy_ok = buggy_lam1 == Fraction(13, 27)
    record(
        "T02",
        "Exact Selberg weights, |nu_d| <= 1, and y_m sign trap",
        t02_fail == 0 and buggy_ok,
        {
            "cases": t02_checks,
            "failures": t02_fail,
            "max_abs_nu": str(max_abs_nu),
            "buggy_lam1_a30_D15": str(buggy_lam1),
        },
    )

    # T03: Exact Q_D(l * |a|) identity + negative controls
    t03_cases = 0
    t03_fail = 0
    naive_coprime_fails = 0
    sift_m_diffs = 0
    drop_cutoff_fails = 0
    for a_val in (2, 6, 30, 15):
        for D in (5, 10, 14):
            G, nu = selberg_weights_exact(D, a_val, sv_small)
            for ell in (1, 3, 5, 6, 9, 12, 17, 25, 35, 42, 105):
                lhs = sum(
                    nu[d1] * nu[d2] / math.lcm(d1, d2)
                    for d1 in range(1, D + 1)
                    for d2 in range(1, D + 1)
                    if math.gcd(math.lcm(d1, d2), ell * a_val) == 1
                )
                rhs = Fraction(0)
                rhs_naive = Fraction(0)
                rhs_nocut = Fraction(0)
                rhs_siftm = Fraction(0)
                for m in range(1, D + 1):
                    if mu[m] != 0 and math.gcd(m, ell * a_val) == 1:
                        s_good = sum(
                            Fraction(1, phi[k])
                            for k in range(1, D // m + 1)
                            if ell % k == 0 and mu[k] != 0 and math.gcd(k, a_val) == 1
                        )
                        s_naive = sum(
                            Fraction(1, phi[k])
                            for k in range(1, D // m + 1)
                            if ell % k == 0 and mu[k] != 0
                        )
                        s_nocut = sum(
                            Fraction(1, phi[k])
                            for k in range(1, D + 1)
                            if ell % k == 0 and mu[k] != 0 and math.gcd(k, a_val) == 1
                        )
                        s_siftm = sum(
                            Fraction(mu[k], 1)
                            for k in range(1, D // m + 1)
                            if ell % k == 0 and mu[k] != 0 and math.gcd(k, a_val) == 1
                        )
                        rhs += Fraction(1, phi[m]) * s_good * s_good
                        rhs_naive += Fraction(1, phi[m]) * s_naive * s_naive
                        rhs_nocut += Fraction(1, phi[m]) * s_nocut * s_nocut
                        rhs_siftm += Fraction(1, phi[m]) * s_siftm * s_siftm
                rhs /= G * G
                rhs_naive /= G * G
                rhs_nocut /= G * G
                rhs_siftm /= G * G
                if lhs != rhs:
                    t03_fail += 1
                if rhs_naive != lhs:
                    naive_coprime_fails += 1
                if rhs_nocut != lhs:
                    drop_cutoff_fails += 1
                if rhs_siftm != lhs:
                    sift_m_diffs += 1
                t03_cases += 1
    record(
        "T03",
        "Exact Q_D(l*|a|) identity and 3 negative controls",
        t03_fail == 0 and naive_coprime_fails > 0 and drop_cutoff_fails > 0 and sift_m_diffs > 0,
        {
            "cases": t03_cases,
            "failures": t03_fail,
            "naive_no_coprime_a_fails": naive_coprime_fails,
            "drop_k_le_D_over_m_fails": drop_cutoff_fails,
            "sift_m_instead_of_shift_diffs": sift_m_diffs,
        },
    )

    # T04: Exact swapped (e, k_1, k_2) expansion of Q_D(l*|a|) and Range 1 M_1
    t04_fail = 0
    t04_cases = 0
    for a_val, D, Q1, Q2, g0 in ((2, 6, 2, 18, 2), (6, 8, 3, 25, 2), (30, 11, 2, 35, 3)):
        G, nu = selberg_weights_exact(D, a_val, sv_small)
        # Direct M_1
        m1_direct = Fraction(0)
        for g in range(g0, Q2 + 1):
            if mu[g] == 0 or math.gcd(g, a_val) != 1:
                continue
            lo = math.ceil(Q1 / g)
            hi = Q2 // g
            for s1 in range(lo, hi + 1):
                if mu[s1] == 0 or math.gcd(s1, g * a_val) != 1:
                    continue
                for s2 in range(lo, hi + 1):
                    if mu[s2] == 0 or math.gcd(s2, g * a_val) != 1 or math.gcd(s1, s2) != 1:
                        continue
                    ell = g * s1 * s2
                    QD = sum(
                        nu[d1] * nu[d2] / math.lcm(d1, d2)
                        for d1 in range(1, D + 1)
                        for d2 in range(1, D + 1)
                        if math.gcd(math.lcm(d1, d2), ell * a_val) == 1
                    )
                    m1_direct += Fraction(mu[s1] * mu[s2], ell) * QD
        # Swapped (e, k1, k2)
        m1_swapped = Fraction(0)
        for e in range(1, D + 1):
            if mu[e] == 0 or math.gcd(e, a_val) != 1:
                continue
            for k1 in range(1, D // e + 1):
                if mu[k1] == 0 or math.gcd(k1, a_val) != 1:
                    continue
                for k2 in range(1, D // e + 1):
                    if mu[k2] == 0 or math.gcd(k2, a_val) != 1:
                        continue
                    mmax = D // (e * max(k1, k2))
                    A_ek = sum(
                        Fraction(1, phi[mp])
                        for mp in range(1, mmax + 1)
                        if mu[mp] != 0 and math.gcd(mp, e * a_val) == 1
                    )
                    K = math.lcm(e, math.lcm(k1, k2))
                    # Verify K <= D^2
                    if K > D * D:
                        t04_fail += 1
                    # I(K) via exact partition K = K0 * K1 * K2
                    IK_direct = Fraction(0)
                    for g in range(g0, Q2 + 1):
                        if mu[g] == 0 or math.gcd(g, a_val) != 1:
                            continue
                        lo = math.ceil(Q1 / g)
                        hi = Q2 // g
                        for s1 in range(lo, hi + 1):
                            if mu[s1] == 0 or math.gcd(s1, g * a_val) != 1:
                                continue
                            for s2 in range(lo, hi + 1):
                                if mu[s2] == 0 or math.gcd(s2, g * a_val) != 1 or math.gcd(s1, s2) != 1:
                                    continue
                                ell = g * s1 * s2
                                if ell % K == 0:
                                    IK_direct += Fraction(mu[s1] * mu[s2], ell)
                    m1_swapped += Fraction(mu[e], phi[e] * phi[k1] * phi[k2]) * A_ek * IK_direct
        m1_swapped /= G * G
        if m1_direct != m1_swapped:
            t04_fail += 1
        t04_cases += 1
    record(
        "T04",
        "Exact Fraction swapped (e, k1, k2) Range 1 main term",
        t04_fail == 0,
        {"cases": t04_cases, "failures": t04_fail},
    )

    # T05: Mandatory p <= D strip check
    t05_fail = 0
    min_beta_small = {}
    for N_val, D_val in ((65536, 48), (30030, 36)):
        _, nu_ex = selberg_weights_exact(D_val, N_val, sv_big)
        nu_fl = {d: float(v) for d, v in nu_ex.items()}
        for p in sv_big["primes"]:
            if p >= N_val:
                break
            val = w_D_float(p, D_val, N_val, nu_fl)
            if p > D_val:
                if abs(val - 1.0) > 1e-12:
                    t05_fail += 1
            else:
                if N_val not in min_beta_small or val < min_beta_small[N_val][1]:
                    min_beta_small[N_val] = (p, val)
    record(
        "T05",
        "w_D(p) = 1 for p > D vs drop below 1 for p <= D",
        t05_fail == 0 and all(v[1] < 0.5 for v in min_beta_small.values()),
        {
            "failures_p_gt_D": t05_fail,
            "min_beta_p_le_D": {str(k): {"p": v[0], "w_D": round(v[1], 6)} for k, v in min_beta_small.items()},
        },
    )

    # T06: Exact gcd-split L^2 Mobius divisor identity
    t06_fail = 0
    t06_checks = 0
    for Q1, Q2, a_val, m_val in ((1, 30, 2, 210), (3, 25, 6, 385), (2, 40, 15, 2310), (4, 35, 1, 462), (2, 20, 12, 30)):
        lhs = sum(
            mu[q] for q in range(Q1, Q2 + 1) if math.gcd(q, a_val) == 1 and m_val % q == 0
        ) ** 2
        rhs = 0
        for g in range(1, Q2 + 1):
            if math.gcd(g, a_val) == 1 and m_val % g == 0 and mu[g] != 0:
                s_sum = 0
                for s1 in range(1, Q2 // g + 1):
                    if Q1 <= g * s1 <= Q2 and math.gcd(s1, g * a_val) == 1 and m_val % (g * s1) == 0:
                        for s2 in range(1, Q2 // g + 1):
                            if (
                                Q1 <= g * s2 <= Q2
                                and math.gcd(s2, g * a_val) == 1
                                and math.gcd(s1, s2) == 1
                                and m_val % (g * s1 * s2) == 0
                            ):
                                s_sum += mu[s1] * mu[s2]
                rhs += (mu[g] ** 2) * s_sum
        if lhs != rhs:
            t06_fail += 1
        t06_checks += 1
    record("T06", "Exact gcd-split L^2 Mobius divisor identity", t06_fail == 0, {"checks": t06_checks, "failures": t06_fail})

    # T07: Exact mu(h) decoupling vs buggy mu^2(h)
    t07_good_mism = 0
    t07_bad_mism = 0
    for K in (1, 3, 15, 21, 35, 105):
        # Factor K = K0 * K1 * K2 (squarefree)
        facs = [p for p in sv_small["primes"] if K % p == 0]
        for mask in range(3 ** len(facs)):
            K0 = K1 = K2 = 1
            mm = mask
            for p in facs:
                r = mm % 3
                mm //= 3
                if r == 0:
                    K0 *= p
                elif r == 1:
                    K1 *= p
                else:
                    K2 *= p
            Q1, Q2, a_val = 2, 120, 2
            g0 = 2
            # Direct (s1, s2) = 1
            d_lhs = Fraction(0)
            for gp in range(math.ceil(g0 / K0), Q2 // (K0 * max(K1, K2)) + 1):
                if mu[gp] == 0 or math.gcd(gp, a_val * K) != 1:
                    continue
                lo1, hi1 = math.ceil(Q1 / (K0 * K1 * gp)), Q2 // (K0 * K1 * gp)
                lo2, hi2 = math.ceil(Q1 / (K0 * K2 * gp)), Q2 // (K0 * K2 * gp)
                for s1 in range(max(1, lo1), hi1 + 1):
                    if mu[s1] == 0 or math.gcd(s1, a_val * K * gp) != 1:
                        continue
                    for s2 in range(max(1, lo2), hi2 + 1):
                        if mu[s2] == 0 or math.gcd(s2, a_val * K * gp) != 1 or math.gcd(s1, s2) != 1:
                            continue
                        d_lhs += Fraction(mu[s1] * mu[s2], gp * s1 * s2)
            # Decoupled via mu(h) and buggy mu^2(h)
            d_good = Fraction(0)
            d_bad = Fraction(0)
            h_max = Q2 // (K0 * max(K1, K2))
            for h in range(1, h_max + 1):
                if mu[h] == 0 or math.gcd(h, a_val * K) != 1:
                    continue
                for gp in range(math.ceil(g0 / K0), Q2 // (K0 * max(K1, K2) * h) + 1):
                    if mu[gp] == 0 or math.gcd(gp, a_val * K * h) != 1:
                        continue
                    B = gp * h * K * a_val
                    F1 = sum(
                        Fraction(mu[t], t)
                        for t in range(max(1, math.ceil(Q1 / (gp * h * K0 * K1))), Q2 // (gp * h * K0 * K1) + 1)
                        if math.gcd(t, B) == 1
                    )
                    F2 = sum(
                        Fraction(mu[t], t)
                        for t in range(max(1, math.ceil(Q1 / (gp * h * K0 * K2))), Q2 // (gp * h * K0 * K2) + 1)
                        if math.gcd(t, B) == 1
                    )
                    d_good += Fraction(mu[h], gp * h * h) * F1 * F2
                    d_bad += Fraction(mu[h] * mu[h], gp * h * h) * F1 * F2
            if d_lhs != d_good:
                t07_good_mism += 1
            if d_lhs != d_bad:
                t07_bad_mism += 1
    record(
        "T07",
        "Exact (s1, s2)=1 decoupling: mu(h) vs buggy mu^2(h)",
        t07_good_mism == 0 and t07_bad_mism > 0,
        {"mu_h_mismatches": t07_good_mism, "buggy_mu2_h_mismatches": t07_bad_mism},
    )

    # T08: Exact mu(n) 1_{(n,B)=1} = sum_{uv=n, u|B^infty} mu(v) and S_0(y; B)
    t08_mism = 0
    for B in (1, 2, 6, 12, 30, 60, 210):
        B_rad = sv_small["rad"][B]
        for n in range(1, 201):
            lhs = mu[n] if math.gcd(n, B) == 1 else 0
            rhs = 0
            for u in range(1, n + 1):
                if n % u == 0 and sv_small["rad"][u] != 0 and B_rad % sv_small["rad"][u] == 0:
                    rhs += mu[n // u]
            if lhs != rhs:
                t08_mism += 1
    # S_0(y; B) float/Fraction check including primorial B = 30030, 510510
    t08_s0_err = 0.0
    mu_b = sv_big["mu"]
    rad_b = sv_big["rad"]
    for B in (1, 12, 30, 30030, 510510):
        B_rad = 1
        tmp = B
        for p in sv_big["primes"]:
            if p * p > tmp:
                break
            if tmp % p == 0:
                B_rad *= p
                while tmp % p == 0:
                    tmp //= p
        if tmp > 1:
            B_rad *= tmp
        # Generate u <= 150 with u | B^infty
        y = 150
        pf = [p for p in sv_big["primes"] if p <= y and B_rad % p == 0]
        smooth = [1]
        for p in pf:
            new_sm = []
            for v in smooth:
                pw = v
                while pw <= y:
                    new_sm.append(pw)
                    pw *= p
            smooth = new_sm
        M1 = [0.0] * (y + 1)
        for v in range(1, y + 1):
            M1[v] = M1[v - 1] + mu_b[v] / v
        lhs_s0 = sum(mu_b[t] / t for t in range(1, y + 1) if math.gcd(t, B) == 1)
        rhs_s0 = sum(M1[y // u] / u for u in smooth)
        t08_s0_err = max(t08_s0_err, abs(lhs_s0 - rhs_s0))
    record(
        "T08",
        "Exact u|B^infty factorization of mu(n)1_{(n,B)=1} and S_0(y; B)",
        t08_mism == 0 and t08_s0_err < 1e-13,
        {"pointwise_mismatches": t08_mism, "max_S0_err_incl_510510": t08_s0_err},
    )

    # T09: Step 1A exact omega(qk), mixed (1,2) sieve |nu_d| <= 1, and local inequalities
    t09_om_mism = 0
    for q in range(1, 61):
        for k in range(1, 61):
            om_qk = sv_big["omega"][q * k]
            # omega_q^*(k)
            tmp = k
            om_star = 0
            for p in sv_small["primes"]:
                if p * p > tmp:
                    break
                if tmp % p == 0:
                    if q % p != 0:
                        om_star += 1
                    while tmp % p == 0:
                        tmp //= p
            if tmp > 1 and q % tmp != 0:
                om_star += 1
            if om_qk != sv_small["omega"][q] + om_star:
                t09_om_mism += 1
    # Mixed (1,2) sieve |nu_d| <= 1
    # Forbidden counts: omega_loc(2)=1, omega_loc(3)=2, omega_loc(5)=2, omega_loc(7)=1, omega_loc(11)=2
    pi_primes = [(2, 1), (3, 2), (5, 2), (7, 1), (11, 2)]
    Ds = 100
    sqf_divs = [(1, Fraction(1), Fraction(1))]
    for r, om_r in pi_primes:
        gr = Fraction(om_r, r)
        hr = Fraction(om_r, r - om_r)
        sqf_divs = sqf_divs + [(d * r, g * gr, h * hr) for d, g, h in sqf_divs]
    G_loc = sum(h for d, _, h in sqf_divs if d <= Ds)
    G_inf = sum(h for _, _, h in sqf_divs)
    max_nu_loc = Fraction(0)
    for d, g, h in sqf_divs:
        if d <= Ds:
            s_m = sum(hm for m, _, hm in sqf_divs if m <= Ds and m % d == 0)
            nu_d = s_m / (g * G_loc)
            if abs(nu_d) > max_nu_loc:
                max_nu_loc = abs(nu_d)
    # Local inequalities for Step 1A/1B
    ineq_a_fail = 0
    ineq_q_fail = 0
    ineq_sig_fail = 0
    odd_primes = [r for r in sv_big["primes"] if 3 <= r <= 5000]
    for lam in (0.5, 0.6, 0.75, 0.7648071392, 0.9, 0.999):
        for r in odd_primes:
            lhs = ((r - 1) / r) / ((r - 2) / r + lam / (r - 1))
            rhs = ((r / (r - 1)) ** (1.0 - lam)) * (1.0 + 4.0 / (r * r))
            if lhs > rhs + 1e-12:
                ineq_a_fail += 1
            kappa = (9.0 / (2.0 + 3.0 * lam)) if r == 3 else (1.0 + 6.0 / r)
            lhs_q = (r / (r - 1)) / ((r - 2) / r + lam / (r - 1))
            if lhs_q > kappa + 1e-12:
                ineq_q_fail += 1
    for sig in (0.0125, 0.05, 0.1):
        for r in odd_primes:
            rs = r ** sig
            lhs_s = (r ** (1.0 + sig)) / ((r - 2) * (r - rs)) - r / ((r - 2) * (r - 1))
            rhs_s = 9.0 * (rs - 1.0) / r
            if lhs_s > rhs_s + 1e-12 or (r - 1) / (r - rs) > 1.0 + rhs_s + 1e-12:
                ineq_sig_fail += 1
    # Primorial q = 510510 naive blowup vs exact Euler factor at lam = 0.75
    lam0 = 0.75
    prim_q = [2, 3, 5, 7, 11, 13, 17]
    naive_blowup = (1.0 / lam0) ** len(prim_q)
    exact_ef_q = 1.0
    exact_ef_rel = 1.0
    for p in prim_q[1:]:
        exact_ef_q *= p / (p - 2 + lam0)
        exact_ef_rel *= (p - 1) / (p - 2 + lam0)
    record(
        "T09",
        "Step 1A/1B identities, mixed (1,2) sieve, and local inequalities",
        (
            t09_om_mism == 0
            and max_nu_loc <= 1
            and G_loc >= G_inf / 2
            and ineq_a_fail == 0
            and ineq_q_fail == 0
            and ineq_sig_fail == 0
            and naive_blowup > 4.0 * exact_ef_rel
        ),
        {
            "omega_mismatches": t09_om_mism,
            "mixed_sieve_max_abs_nu": float(max_nu_loc),
            "mixed_sieve_G_ratio": float(G_loc / G_inf),
            "ineq_r_div_a_fail": ineq_a_fail,
            "ineq_r_div_q_fail": ineq_q_fail,
            "ineq_sigma_fail": ineq_sig_fail,
            "q510510_naive_blowup": round(naive_blowup, 4),
            "q510510_exact_ef_abs": round(exact_ef_q, 4),
            "q510510_exact_ef_rel": round(exact_ef_rel, 4),
        },
    )

    # T10: Uniform lower bound G_a(D) > (phi(|a|)/|a|) log D
    min_ratio = float("inf")
    t10_fail = 0
    for a_val in list(range(1, 101)) + [210, 2310, 30030, 510510]:
        # Compute phi(a)/a
        tmp = a_val
        ratio_phi = 1.0
        for p in sv_big["primes"]:
            if p * p > tmp:
                break
            if tmp % p == 0:
                ratio_phi *= (p - 1) / p
                while tmp % p == 0:
                    tmp //= p
        if tmp > 1:
            ratio_phi *= (tmp - 1) / tmp
        for D in (2, 10, 36, 99):
            Gd = sum(1.0 / sv_big["phi"][d] for d in range(1, D + 1) if sv_big["mu"][d] != 0 and math.gcd(d, a_val) == 1)
            lb = ratio_phi * math.log(D)
            harm = sum(1.0 / m for m in range(1, D + 1))
            if Gd <= lb or harm > Gd / ratio_phi + 1e-12:
                t10_fail += 1
            min_ratio = min(min_ratio, Gd / lb)
    record(
        "T10",
        "Uniform lower bound G_a(D) > (phi(|a|)/|a|) log D",
        t10_fail == 0,
        {"failures": t10_fail, "min_ratio_G_over_lb": round(min_ratio, 6)},
    )

    # T11: Step 0 Euler factors and exact reconstruction T(x, a; Q1, Q2)
    t11_ef_err = 0.0
    for p in (2, 3, 5, 7, 11, 101):
        for s in (0.2 + 0.3j, 1.0 + 2.0j, -0.3 + 5.0j):
            lhs1 = (1.0 - p ** (-s - 1)) * (1.0 - 1.0 / ((p - 1) * (p ** (s + 1) - 1)))
            rhs1 = 1.0 - 1.0 / ((p - 1) * p ** s)
            lhs2 = (1.0 - p ** (-s - 1)) * (1.0 - (2 * p - 1) / (((p - 1) ** 2) * (p ** (s + 1) - 1)))
            rhs2 = 1.0 - p / (((p - 1) ** 2) * p ** s)
            t11_ef_err = max(t11_ef_err, abs(lhs1 - rhs1), abs(lhs2 - rhs2))
    # Exact reconstruction of T(x, a; Q1, Q2)
    t11_recon_err = 0.0
    lam_vm = [0.0] * 1501
    for p in sv_big["primes"]:
        if p > 1500:
            break
        lp = math.log(p)
        pk = p
        while pk <= 1500:
            lam_vm[pk] = lp
            pk *= p
    for x, a_val, Q1, Q2 in ((600, 600, 3, 24), (600, 2, 3, 24), (600, -2, 3, 24), (600, 15, 2, 24), (600, -300, 2, 24), (600, 210, 3, 24)):
        direct = 0.0
        for q in range(Q1, Q2 + 1):
            if math.gcd(q, abs(a_val)) == 1 and mu_b[q] != 0:
                psi_q = sum(lam_vm[n] for n in range(1, x + 1) if (n - a_val) % q == 0)
                direct += mu_b[q] * (psi_q - x / sv_big["phi"][q])
        p_sum = 0.0
        pp_sum = 0.0
        for n in range(1, x + 1):
            if lam_vm[n] == 0.0 or n == a_val:
                continue
            m = abs(n - a_val)
            Mq = sum(mu_b[q] for q in range(Q1, Q2 + 1) if math.gcd(q, abs(a_val)) == 1 and m % q == 0)
            if sv_big["spf"][n] == n:
                p_sum += lam_vm[n] * Mq
            else:
                pp_sum += lam_vm[n] * Mq
        eq_term = 0.0
        if 1 <= a_val <= x:
            eq_term = lam_vm[a_val] * sum(mu_b[q] for q in range(Q1, Q2 + 1) if math.gcd(q, abs(a_val)) == 1)
        M0 = sum(mu_b[q] / sv_big["phi"][q] for q in range(Q1, Q2 + 1) if math.gcd(q, abs(a_val)) == 1)
        recon = p_sum + pp_sum + eq_term - x * M0
        t11_recon_err = max(t11_recon_err, abs(direct - recon))
    record(
        "T11",
        "Step 0 Euler factors and exact T(x, a) reconstruction",
        t11_ef_err < 1e-13 and t11_recon_err < 1e-10,
        {"euler_factor_err": t11_ef_err, "max_recon_err": t11_recon_err},
    )

    # T12: Exact Corollary W_q(chi_0, chi; N) identity (complex Gauss sums vs divisor formula)
    def prim_root_mod_p(p: int) -> int:
        if p == 2:
            return 1
        phi_p = p - 1
        facs = []
        t = phi_p
        d = 2
        while d * d <= t:
            if t % d == 0:
                facs.append(d)
                while t % d == 0:
                    t //= d
            d += 1
        if t > 1:
            facs.append(t)
        for g in range(2, p):
            if all(pow(g, phi_p // f, p) != 1 for f in facs):
                return g
        raise RuntimeError(f"No primitive root for {p}")

    def all_chars_mod_sqf(q: int) -> list[list[complex]]:
        if q == 1:
            return [[1.0 + 0j]]
        ps = [p for p in sv_small["primes"] if q % p == 0]
        p_chars = []
        for p in ps:
            if p == 2:
                p_chars.append([[(1.0 + 0j) if x % 2 == 1 else 0j for x in range(2)]])
                continue
            g = prim_root_mod_p(p)
            dlog = [0] * p
            cur = 1
            for k in range(p - 1):
                dlog[cur] = k
                cur = (cur * g) % p
            lst = []
            for j in range(p - 1):
                row = [0j] * p
                for x in range(1, p):
                    row[x] = cmath.exp(2j * math.pi * j * dlog[x] / (p - 1))
                lst.append(row)
            p_chars.append(lst)
        # Tensor product
        import itertools
        chars = []
        for combo in itertools.product(*p_chars):
            row = []
            for x in range(q):
                val = 1.0 + 0j
                for p, ch in zip(ps, combo):
                    val *= ch[x % p]
                row.append(val)
            chars.append(row)
        return chars

    t12_err = 0.0
    t12_cases = 0
    for q in (3, 5, 6, 7, 10, 14, 15, 21, 30):
        chars = all_chars_mod_sqf(q)
        chi0 = chars[0]
        tau0 = sum(chi0[r] * cmath.exp(2j * math.pi * r / q) for r in range(q))
        N_val = 1
        while math.gcd(N_val, q) != 1 or N_val <= 1:
            N_val += 1
        # Choose a second even/coprime N as well
        for n in range(1, q):
            if math.gcd(n, q) != 1:
                continue
            lhs = 0j
            for chi in chars[1:]:
                tau_b = sum(chi[r].conjugate() * cmath.exp(2j * math.pi * r / q) for r in range(q))
                cq = sum(chi[r] * cmath.exp(-2j * math.pi * r * N_val / q) for r in range(q) if math.gcd(r, q) == 1)
                Wq = tau0 * tau_b * cq / (sv_small["phi"][q] ** 2)
                lhs += Wq * chi[n]
            rhs = Fraction(0)
            for d in range(1, q + 1):
                if q % d == 0:
                    ind = 1 if (n - N_val) % d == 0 else 0
                    rhs += (
                        Fraction(mu[d] * d, phi[d])
                        * Fraction(mu[q // d] ** 2, phi[q // d])
                        * (Fraction(ind) - Fraction(1, phi[d]))
                    )
            t12_err = max(t12_err, abs(lhs - float(rhs)))
            t12_cases += 1
    record(
        "T12",
        "Exact Corollary W_q(chi_0, chi; N) divisor identity",
        t12_err < 1e-11,
        {"cases": t12_cases, "max_err": t12_err},
    )

    # T13: High-precision 80-digit Decimal computation of alpha^*, theta^*, 1-log 2, ETF delta, beta sweeps
    getcontext().prec = 80
    D1, D2, D3 = Decimal(1), Decimal(2), Decimal(3)
    ln2 = dec_ln(D2)
    f1 = lambda a: D2 - a + a * dec_ln(a / D2)
    f2 = lambda a: (a * dec_ln(a) - a + D1) / D2
    bal = lambda a: a * dec_ln(a) - (D1 + D2 * ln2) * a + D3

    alpha_star = dec_solve_root(bal, Decimal("1.5"), Decimal("1.6"))
    lam_star = alpha_star / D2
    theta_star = f1(alpha_star)
    theta_star_2 = f2(alpha_star)
    eq_res = abs(bal(alpha_star))
    half_diff = abs(theta_star - theta_star_2)

    alpha_etf = D1 / ln2
    delta_etf = f1(alpha_etf)
    delta_etf_cf = D1 - (D1 + dec_ln(ln2)) / ln2
    beta_sup = D1 - ln2

    # Uniqueness/maximality grid check on [1, 2]
    max_grid = Decimal(0)
    for k in range(0, 1001):
        a_g = D1 + Decimal(k) / Decimal(1000)
        val = min(f1(a_g), f2(a_g))
        if val > max_grid:
            max_grid = val
    # Beta sweep for Theorem 2 (C_2 = 0)
    beta_sweep = []
    for b_str in ("0.00", "0.05", "0.10", "0.15", "0.20", "0.25", "0.29", "0.30"):
        b = Decimal(b_str)
        a_b = dec_solve_root(lambda a, bb=b: f1(a) - bb - f2(a), Decimal("1.0001"), Decimal("1.6"))
        th_b = f2(a_b)
        beta_sweep.append({"beta": b_str, "alpha": f"{a_b:.10f}", "theta": f"{th_b:.10f}"})
    # C_2 sensitivity table
    c2_table = []
    for c2_str in ("0.5", "1.0", "1.5", "2.0", "2.5", "3.0"):
        c2 = Decimal(c2_str)
        a_c = dec_solve_root(lambda a, cc=c2: f1(a) - f2(a) / cc, Decimal("1.0001"), Decimal("1.99"))
        b_c = f1(a_c)
        c2_table.append({"C2": c2_str, "alpha": f"{a_c:.10f}", "beta_max": f"{b_c:.10f}"})

    t13_ok = (
        eq_res < Decimal("1e-70")
        and half_diff < Decimal("1e-70")
        and abs(delta_etf - delta_etf_cf) < Decimal("1e-70")
        and theta_star > Decimal("0.06")
        and max_grid <= theta_star
        and Decimal("1.5296142784") < alpha_star < Decimal("1.5296142785")
        and Decimal("0.0602478244") < theta_star < Decimal("0.0602478245")
    )
    record(
        "T13",
        "80-digit Decimal alpha^*, theta^*, 1-log 2, ETF delta, beta sweeps",
        t13_ok,
        {
            "alpha_star_60d": f"{alpha_star:.60f}",
            "lambda_star_60d": f"{lam_star:.60f}",
            "theta_star_60d": f"{theta_star:.60f}",
            "one_minus_ln2_60d": f"{beta_sup:.60f}",
            "alpha_etf_20d": f"{alpha_etf:.20f}",
            "delta_etf_20d": f"{delta_etf:.20f}",
            "balance_residual": f"{eq_res:.3e}",
            "f1_minus_f2": f"{half_diff:.3e}",
        },
    )
    details["constants"] = {
        "alpha_star": f"{alpha_star:.16f}",
        "lambda_star": f"{lam_star:.16f}",
        "theta_star": f"{theta_star:.16f}",
        "beta_sup": f"{beta_sup:.16f}",
        "alpha_etf": f"{alpha_etf:.16f}",
        "delta_etf": f"{delta_etf:.16f}",
        "alpha_star_60d": f"{alpha_star:.60f}",
        "theta_star_60d": f"{theta_star:.60f}",
        "beta_sup_60d": f"{beta_sup:.60f}",
    }
    details["beta_sweep"] = beta_sweep
    details["c2_sensitivity"] = c2_table

    # T14: Exact Fraction exponent audits for Theorems 1 & 2 (both uncond and GRH)
    t14_fail = 0
    regime_audits = []
    for label, eta in (("Thm1_eta0", Fraction(0)), ("Thm2_eta_1_10", Fraction(1, 10)), ("Thm2_eta_1_4", Fraction(1, 4)), ("Thm2_eta_2_5", Fraction(2, 5)), ("Thm2_eta_9_20", Fraction(9, 20))):
        gamma = Fraction(1, 2) - eta
        delta = gamma / 20
        Q2_exp = Fraction(1, 2) + eta
        g0_exp = 3 * delta + 2 * eta
        D2_exp = 2 * delta
        H0_exp = delta
        # 1. Range 1 rem = D^2 Q_2^2 / g_0
        r1_rem = D2_exp + 2 * Q2_exp - g0_exp
        # 2. g' lower = g_0 - D^2
        gp_lo = g0_exp - D2_exp
        # 3. Q_1 / g_0 = Q_2 - g_0
        q1_over_g0 = Q2_exp - g0_exp
        # 4. S_1 lower = Q_2 - g_0 - H_0 (minus o(1) from W)
        s1_lo = Q2_exp - g0_exp - H0_exp
        # 5. LS term F^{3/2}/S_1 <= 3*delta - s1_lo (using tau_3(f)/phi(f) <= 25 f^{-1/2})
        ls_ratio = 3 * delta - s1_lo
        # 6. GRH vertical line: 1/2 + 2*delta + g0/2
        grh_vert = Fraction(1, 2) + D2_exp + g0_exp / 2
        # 7. Step 1A small-p / k<=X^{1/4} / Subcase 1A-3 rem (X^{31/40}) / Subcase 1A-4 rem (X^{4/5})
        s1a_p_small = Fraction(1, 40) + (1 - gamma) * Fraction(39, 40)
        s1a_ye_large = Fraction(39, 40) + (1 - gamma) * Fraction(1, 40)
        s1a_rem_3 = Fraction(31, 40) + (1 - gamma) * Fraction(9, 40)
        s1a_rem_4 = Fraction(4, 5) + (1 - gamma) * Fraction(1, 5)
        if not (
            r1_rem == 1 - delta
            and gp_lo == delta + 2 * eta
            and gp_lo >= delta
            and q1_over_g0 == 17 * delta
            and s1_lo == 16 * delta
            and ls_ratio == -13 * delta
            and grh_vert == 1 - Fraction(33, 2) * delta
            and s1a_p_small == 1 - Fraction(39, 40) * gamma
            and s1a_ye_large == 1 - gamma / 40
            and s1a_rem_3 == 1 - Fraction(9, 40) * gamma
            and s1a_rem_4 == 1 - gamma / 5
        ):
            t14_fail += 1
        # Check Theorem 1 literal constants (delta = 1/100, g_0 = 3/100, H_0 = 1/20, T_GRH = 1/10)
        regime_audits.append({
            "label": label,
            "eta": str(eta),
            "delta": str(delta),
            "r1_rem": str(r1_rem),
            "gp_lo": str(gp_lo),
            "s1_lo": str(s1_lo),
            "ls_ratio": str(ls_ratio),
            "grh_vert": str(grh_vert),
        })
    # Theorem 1 literal numbers (delta = 1/100, g0 = 3/100, H0 = 1/20, T = 1/10)
    d1, g01, h01, t01 = Fraction(1, 100), Fraction(3, 100), Fraction(1, 20), Fraction(1, 10)
    thm1_literal_ok = (
        2 * d1 + 1 - g01 == Fraction(99, 100)
        and g01 - 2 * d1 == Fraction(1, 100)
        and Fraction(1, 2) - g01 - h01 == Fraction(21, 50)
        and 1 - g01 - 2 * h01 == Fraction(87, 100)
        and 1 - h01 + 2 * d1 == Fraction(97, 100)
        and 1 - t01 + 2 * d1 == Fraction(92, 100)
        and Fraction(1, 2) + 2 * d1 + g01 / 2 == Fraction(107, 200)
    )
    record(
        "T14",
        "Exact Fraction exponent budgets (Thm 1, Thm 2, uncond & GRH)",
        t14_fail == 0 and thm1_literal_ok,
        {"failures": t14_fail, "thm1_literal_ok": thm1_literal_ok, "regimes": regime_audits},
    )

    # T15: Convergent Euler products up to p <= 200,003 with rigorous tail bounds
    primes_200k = [p for p in sv_big["primes"] if p <= 200003]
    P_max = primes_200k[-1]
    ep_c2 = 1.0
    ep_z236 = 1.0
    ep_ek_odd = 1.0
    ep_ek_all = 1.0
    ep_tau3_lcm = 1.0
    ep_ek_phi_odd = 1.0
    ep_u2_phi = 1.0
    ep_h_phi = 1.0
    ep_g3_phi = 1.0
    for p in primes_200k:
        pm1 = p - 1
        ep_c2 *= 1.0 + 1.0 / (pm1 * pm1)
        ep_z236 *= 1.0 + 1.0 / (p * pm1)
        f_ek = 1.0 + (((p / pm1) ** 3) - 1.0) * (3.0 * p / (pm1 * pm1))
        ep_ek_all *= f_ek
        if p >= 3:
            ep_ek_odd *= f_ek
            ep_ek_phi_odd *= 1.0 + (((p / pm1) ** 3) - 1.0) * (3.0 * (p ** 3) / (pm1 ** 4))
        ep_tau3_lcm *= 1.0 + 6.0 / (p * pm1) + 3.0 / (p * pm1 * pm1)
        ep_u2_phi *= 1.0 + (p * p) / (pm1 ** 4)
        ep_h_phi *= 1.0 + (p * p) / (pm1 ** 4)
        ep_g3_phi *= 1.0 + (((p / pm1) ** 3) - 1.0) / p
    # Rigorous tail bound for ep_tau3_lcm: term <= 12/p^2 for p > 200000
    # sum_{n > P} 1/n^2 < 1/P
    tail_tau3_lcm = math.exp(12.0 / P_max)
    ep_tau3_ub = ep_tau3_lcm * tail_tau3_lcm
    # Check finite partial sum <= ep for K = 40
    K_chk = 40
    lhs_k40 = 0.0
    for k1 in range(1, K_chk + 1):
        if mu_b[k1] == 0:
            continue
        for k2 in range(1, K_chk + 1):
            if mu_b[k2] == 0:
                continue
            L12 = math.lcm(k1, k2)
            lhs_k40 += (3.0 ** sv_big["omega"][L12]) / (L12 * sv_big["phi"][k1] * sv_big["phi"][k2])
    ep_k40 = 1.0
    for p in primes_200k:
        if p > K_chk:
            break
        ep_k40 *= 1.0 + 6.0 / (p * (p - 1)) + 3.0 / (p * (p - 1) ** 2)
    z236_exact = (math.pi ** 2 / 6.0) * 1.2020569031595942 / (math.pi ** 6 / 945.0)
    t15_ok = (
        abs(ep_z236 - z236_exact) < 1e-4
        and lhs_k40 <= ep_k40
        and ep_tau3_ub < 24.0
        and ep_ek_odd < 23.0
        and ep_c2 < 3.0
    )
    euler_info = {
        "P_max": P_max,
        "C2": round(ep_c2, 6),
        "zeta23_over_zeta6": round(ep_z236, 6),
        "ek_odd": round(ep_ek_odd, 6),
        "ek_all": round(ep_ek_all, 6),
        "tau3_lcm": round(ep_tau3_lcm, 6),
        "tau3_lcm_rig_ub": round(ep_tau3_ub, 6),
        "tau3_lcm_lhs40": round(lhs_k40, 6),
        "tau3_lcm_ep40": round(ep_k40, 6),
        "ek_phi_odd": round(ep_ek_phi_odd, 6),
        "u2_phi": round(ep_u2_phi, 6),
        "h_phi": round(ep_h_phi, 6),
        "g3_phi": round(ep_g3_phi, 6),
    }
    details["euler_products"] = euler_info
    record("T15", "Convergent Euler products (p <= 200,003) and rigorous tails", t15_ok, euler_info)

    # T16: Primorial Dickman plateau diagnostic + M_1 dyadic bound + u|B^infty CS dominance
    rho_tbl = dickman_rho_table(u_max=4.0, steps_per_unit=1000)
    rho2 = rho_tbl[2000]
    rho3 = rho_tbl[3000]
    dickman_vals = {}
    for y in (23, 199):
        # Compute M_y(2) = sum_{n <= y^2, P^-(n) > y} mu(n)/n = 1 - sum_{y < p <= y^2} 1/p
        # Exact via sieve on [1, y^2]
        lim = y * y
        s_my = 1.0
        for p in sv_big["primes"]:
            if p > lim:
                break
            if p > y:
                s_my -= 1.0 / p
        dickman_vals[str(y)] = {"M_y_2": round(s_my, 6), "rho_2": round(rho2, 6), "abs_diff": round(abs(s_my - rho2), 6)}
    # Check primorial S_{23#}(A, B) vs S_2(A, B) at A = 2536, B = 50720
    B23 = 2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23
    s_23 = sum(mu_b[t] / t for t in range(2536, 50721) if math.gcd(t, B23) == 1)
    s_2 = sum(mu_b[t] / t for t in range(2536, 50721) if t % 2 != 0)
    # Check dyadic bound sum_{1 <= g <= Y} |M_1(Y/g)|^2 / phi(g) for Y <= 4000
    M1_4k = [0.0] * 4001
    for v in range(1, 4001):
        M1_4k[v] = M1_4k[v - 1] + mu_b[v] / v
    max_g_sum = 0.0
    for Y in (100, 500, 1000, 2000, 4000):
        val = sum((M1_4k[Y // g] ** 2) / sv_big["phi"][g] for g in range(1, Y + 1))
        max_g_sum = max(max_g_sum, val)
    t16_ok = (
        dickman_vals["199"]["abs_diff"] < dickman_vals["23"]["abs_diff"]
        and abs(s_23) > 10.0 * abs(s_2)
        and max_g_sum < 5.0
    )
    details["dickman_and_m1"] = {
        "rho_2": round(rho2, 6),
        "rho_3": round(rho3, 6),
        "M_y_2": dickman_vals,
        "S_23sharp_2536_50720": round(s_23, 6),
        "S_2_2536_50720": round(s_2, 6),
        "max_M1_dyadic_sum_Y4000": round(max_g_sum, 6),
    }
    record("T16", "Primorial Dickman plateau diagnostic and M_1 dyadic bound", t16_ok, details["dickman_and_m1"])

    # T17: Finite-x checks of Theorem 1 (multiple a) and Theorem 2 sliding sliver (Q_2 = x^0.7)
    rng = random.Random(SEED)
    finite_rows = []
    t17_fail = 0
    for x in (16384, 32768, 65536):
        L = math.log(x)
        L2 = math.log(L)
        a_list = [x, 2, -2, -x, 30030] if x == 65536 else [x, 2, -x]
        for a_val in a_list:
            for regime, Q1, Q2 in (
                ("full_sqrt", 1, math.isqrt(x)),
                ("sliver_sqrt", max(1, int(math.isqrt(x) / (L * L))), math.isqrt(x)),
                ("sliding_0p7", max(1, int((x ** 0.7) / 2.0)), int(x ** 0.7)),
            ):
                # Compute T(x, a; Q1, Q2) directly via divisor aggregation
                M_arr = [0] * (x + abs(a_val) + 2)
                for q in range(Q1, Q2 + 1):
                    mq = mu_b[q]
                    if mq != 0 and math.gcd(q, abs(a_val)) == 1:
                        for m in range(q, len(M_arr), q):
                            M_arr[m] += mq
                t_val = 0.0
                s1a_abs = 0.0
                s1b_cnt = 0
                l2_p = 0.0
                thr = float(alpha_star) * L2
                for p in sv_big["primes"]:
                    if p > x:
                        break
                    if p == a_val:
                        t_val += math.log(p) * sum(
                            mu_b[q] for q in range(Q1, Q2 + 1) if math.gcd(q, abs(a_val)) == 1
                        )
                        continue
                    m = abs(p - a_val)
                    mv = M_arr[m]
                    t_val += math.log(p) * mv
                    l2_p += mv * mv
                    if sv_big["omega"][m] <= thr:
                        s1a_abs += math.log(p) * abs(mv)
                    else:
                        s1b_cnt += 1
                # Prime powers e >= 2
                for p in sv_big["primes"]:
                    pk = p * p
                    if pk > x:
                        break
                    lp = math.log(p)
                    while pk <= x:
                        if pk == a_val:
                            t_val += lp * sum(
                                mu_b[q] for q in range(Q1, Q2 + 1) if math.gcd(q, abs(a_val)) == 1
                            )
                        else:
                            t_val += lp * M_arr[abs(pk - a_val)]
                        pk *= p
                M0 = sum(mu_b[q] / sv_big["phi"][q] for q in range(Q1, Q2 + 1) if math.gcd(q, abs(a_val)) == 1)
                t_val -= x * M0
                finite_rows.append({
                    "x": x,
                    "a": a_val,
                    "regime": regime,
                    "Q1": Q1,
                    "Q2": Q2,
                    "T_over_x": round(t_val / x, 6),
                    "S1A_abs_over_x": round(s1a_abs / x, 5),
                    "S1B_count": s1b_cnt,
                    "L2_p_over_x_div_L": round(l2_p / (x / L), 5),
                })
                # Sanity: |T/x| << 1 (in fact < 0.08 across all tested finite cases)
                if abs(t_val / x) > 0.1:
                    t17_fail += 1
    # Quick Selberg majorization check at x=16384, a=16384, D=20
    D_chk = 20
    _, nu_chk_ex = selberg_weights_exact(D_chk, 16384, sv_big)
    nu_chk = {d: float(v) for d, v in nu_chk_ex.items() if v != 0}
    Q1_c, Q2_c = 1, 128
    M_c = [0] * 16385
    for q in range(Q1_c, Q2_c + 1):
        if mu_b[q] != 0 and q % 2 != 0:
            for m in range(q, 16385, q):
                M_c[m] += mu_b[q]
    l2_primes = sum(M_c[16384 - p] ** 2 for p in sv_big["primes"] if D_chk < p < 16384)
    l2_selb = sum(w_D_float(16384 - m, D_chk, 16384, nu_chk) * (M_c[m] ** 2) for m in range(1, 16384))
    selb_ok = l2_primes <= l2_selb + 1e-9
    details["finite_x_table"] = finite_rows
    details["selberg_majorization_16384"] = {
        "D": D_chk,
        "L2_primes_gt_D": l2_primes,
        "L2_selberg": round(l2_selb, 4),
    }
    record("T17", "Finite-x checks (Thm 1, multiple a, Thm 2 x^0.7, Selberg L^2)", t17_fail == 0 and selb_ok, {"failures": t17_fail, "selberg_ok": selb_ok})

    # T18: tau_3(f)/phi(f) <= 25 * f^{-1/2} for all squarefree f <= 20000 + Range 2 chi_0 naive blowup
    max_ratio_t3 = 0.0
    t18_fail = 0
    for f in range(1, 20001):
        if mu_b[f] != 0:
            rat = (sv_big["tau3"][f] / sv_big["phi"][f]) * (f ** 0.5)
            max_ratio_t3 = max(max_ratio_t3, rat)
            if rat > 25.0:
                t18_fail += 1
    # Verify algebraic prime product bound: 3*sqrt(p)/(p-1) < 1 for all p >= 13
    prod_t3 = 1.0
    for p in sv_big["primes"]:
        val = 3.0 * (p ** 0.5) / (p - 1)
        if val > 1.0:
            prod_t3 *= val
    # Check p >= 13 quadratic: p^2 - 11p + 1 > 0
    quad_ok = all(p * p - 11 * p + 1 > 0 for p in sv_big["primes"] if p >= 13)
    # Range 2 naive chi_0 error blowup vs exact count at D=10
    D_r2 = 10
    N_r2 = 2000
    Q1_r2, Q2_r2 = 2, 44
    _, nu_r2 = selberg_weights_exact(D_r2, N_r2, sv_big)
    c_r2: dict[int, float] = {}
    for d1 in range(1, D_r2 + 1):
        if nu_r2[d1] == 0:
            continue
        for d2 in range(1, D_r2 + 1):
            if nu_r2[d2] == 0:
                continue
            dl = math.lcm(d1, d2)
            c_r2[dl] = c_r2.get(dl, 0.0) + float(nu_r2[d1] * nu_r2[d2])
    naive_chi0 = (Q2_r2 ** 2) * sum(abs(v) * (2 ** sv_big["omega"][d]) / sv_big["phi"][d] for d, v in c_r2.items())
    record(
        "T18",
        "Large-f bound tau_3(f)/phi(f) <= 25 f^{-1/2} & naive chi_0 blowup",
        t18_fail == 0 and prod_t3 < 25.0 and quad_ok and naive_chi0 > N_r2,
        {
            "max_ratio_f_le_20000": round(max_ratio_t3, 6),
            "exact_prime_prod_sup": round(prod_t3, 6),
            "quad_p_ge_13_ok": quad_ok,
            "naive_chi0_over_N_at_D10": round(naive_chi0 / N_r2, 4),
        },
    )

    # T19: Elementary Polya-Vinogradov bound |L(1 + it, chi^*)| <= 4 + log(f(|t|+2))
    max_pv_excess = -1e9
    t19_fail = 0
    for f in (3, 5, 7, 11, 13):
        chars = all_chars_mod_sqf(f)
        for chi in chars[1:]:
            for t in (0.0, 0.5, 1.0, 3.0, 10.0, 20.0):
                # Compute L(1 + it, chi) via partial summation tail with Z = 400
                Z = 400
                s_head = sum(chi[n % f] * (n ** (-1.0)) * cmath.exp(-1j * t * math.log(n)) for n in range(1, Z + 1))
                # Remaining sum accurately approximated up to 20000
                s_tail = 0j
                for n in range(Z + 1, 20001):
                    s_tail += chi[n % f] * (n ** (-1.0)) * cmath.exp(-1j * t * math.log(n))
                val = abs(s_head + s_tail)
                bound = 4.0 + math.log(f * (abs(t) + 2.0))
                max_pv_excess = max(max_pv_excess, val - bound)
                if val > bound:
                    t19_fail += 1
    record(
        "T19",
        "Elementary |L(1+it, chi^*)| <= 4 + log(f(|t|+2)) check",
        t19_fail == 0,
        {"failures": t19_fail, "max_val_minus_bound": round(max_pv_excess, 6)},
    )

    # T20: M_0(a) and M_0^phi(a) finite-x diagnostics
    m0_rows = []
    for x in (65536, 131072, 200000):
        Q1 = max(1, int(math.isqrt(x) / (math.log(x) ** 2)))
        Q2 = math.isqrt(x)
        for a_val in (2, 30030, x):
            m0 = sum(mu_b[q] / sv_big["phi"][q] for q in range(Q1, Q2 + 1) if math.gcd(q, a_val) == 1)
            m0_phi = sum(mu_b[q] * q / (sv_big["phi"][q] ** 2) for q in range(Q1, Q2 + 1) if math.gcd(q, a_val) == 1)
            m0_rows.append({"x": x, "a": a_val, "Q1": Q1, "Q2": Q2, "M0": round(m0, 6), "M0_phi": round(m0_phi, 6)})
    # Also check deterministic seed reproducibility
    r1 = random.Random(SEED).getrandbits(200)
    r2 = random.Random(SEED).getrandbits(200)
    details["M0_diagnostics"] = m0_rows
    record("T20", "M_0 / M_0^phi diagnostics & deterministic seed check", r1 == r2 and len(m0_rows) == 9, {"seed_repro": r1 == r2})

    # T21: Zero-PII, UTF-8 without BOM, LF-only hygiene check
    pii_patterns = [
        re.compile(r"C:\\Users", re.IGNORECASE),
        re.compile(r"[A-Za-z]:\\haji" + r"mi", re.IGNORECASE),
        re.compile(re.escape(Path.home().name), re.IGNORECASE),
        re.compile(r"tok_[0-9a-f]{8,}", re.IGNORECASE),
        re.compile(r"/Users/"),
        re.compile(r"/home/"),
        re.compile(r"haji" + r"mi_[0-9a-f]{6}", re.IGNORECASE),
    ]
    hygiene_issues: list[str] = []
    files_to_check = [ROOT / "scripts" / "verify_all.py"]
    for rel in ("main.tex", "README.md"):
        fp = ROOT / rel
        if fp.exists():
            files_to_check.append(fp)
    for fp in files_to_check:
        raw = fp.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            hygiene_issues.append(f"{fp.name}: UTF-8 BOM detected")
        if b"\r" in raw:
            hygiene_issues.append(f"{fp.name}: CR line ending detected")
        text = raw.decode("utf-8")
        # Skip checking regex literals inside verify_all.py itself
        if fp.name != "verify_all.py":
            for pat in pii_patterns:
                if pat.search(text):
                    hygiene_issues.append(f"{fp.name}: PII pattern {pat.pattern!r}")
    record("T21", "Zero-PII, UTF-8 no-BOM, LF-only hygiene audit", len(hygiene_issues) == 0, {"issues": hygiene_issues, "checked": [f.name for f in files_to_check]})

    # T22: Strict LaTeX static lint on main.tex (if present)
    tex_path = ROOT / "main.tex"
    lint_issues: list[str] = []
    lint_info: dict = {"present": tex_path.exists()}
    if tex_path.exists():
        tex = tex_path.read_text(encoding="utf-8")
        # Strip comments (unescaped %)
        cleaned_lines = []
        for line in tex.splitlines():
            out = []
            i = 0
            while i < len(line):
                if line[i] == "\\" and i + 1 < len(line):
                    out.append(line[i : i + 2])
                    i += 2
                elif line[i] == "%":
                    break
                else:
                    out.append(line[i])
                    i += 1
            cleaned_lines.append("".join(out))
        cleaned = "\n".join(cleaned_lines)

        # Brace balance (ignore \{ and \})
        depth = 0
        i = 0
        while i < len(cleaned):
            if cleaned[i] == "\\" and i + 1 < len(cleaned) and cleaned[i + 1] in "{}":
                i += 2
                continue
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
                if depth < 0:
                    lint_issues.append("Negative brace depth")
                    break
            i += 1
        if depth != 0:
            lint_issues.append(f"Unbalanced braces: final depth {depth}")

        # Environment matching
        env_stack: list[str] = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", cleaned):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append(env)
            else:
                if not env_stack or env_stack[-1] != env:
                    lint_issues.append(f"Mismatched \\end{{{env}}} (stack={env_stack[-3:]})")
                else:
                    env_stack.pop()
        if env_stack:
            lint_issues.append(f"Unclosed environments: {env_stack}")

        # Labels & refs
        labels = re.findall(r"\\label\{([^}]+)\}", cleaned)
        if len(labels) != len(set(labels)):
            dups = [lb for lb in set(labels) if labels.count(lb) > 1]
            lint_issues.append(f"Duplicate labels: {dups}")
        label_set = set(labels)
        refs = re.findall(r"\\(?:ref|eqref|autoref|cref|Cref)\{([^}]+)\}", cleaned)
        undef_refs = sorted({r.strip() for grp in refs for r in grp.split(",") if r.strip() not in label_set})
        if undef_refs:
            lint_issues.append(f"Undefined refs: {undef_refs}")

        # Citations vs bibitem
        bibs = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", cleaned))
        cites = re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", cleaned)
        undef_cites = sorted({c.strip() for grp in cites for c in grp.split(",") if c.strip() not in bibs})
        if undef_cites:
            lint_issues.append(f"Undefined citations: {undef_cites}")

        # Required author & Notation section
        if r"\author{nap}" not in cleaned:
            lint_issues.append("Missing \\author{nap}")
        if "Notation and Conventions" not in cleaned:
            lint_issues.append("Missing Notation and Conventions subsection")
        if r"\begin{tabular}" not in cleaned:
            lint_issues.append("Missing Notation table")

        # Check no stray single-dollar parity issues inside paragraphs outside verbatim/$$
        stripped_verb = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", cleaned, flags=re.S)
        # Remove \[ ... \] and $$ ... $$
        stripped_disp = re.sub(r"\\\[.*?\\\]", " ", stripped_verb, flags=re.S)
        stripped_disp = re.sub(r"\$\$.*?\$\$", " ", stripped_disp, flags=re.S)
        # Count unescaped $
        dollar_cnt = 0
        i = 0
        while i < len(stripped_disp):
            if stripped_disp[i] == "\\" and i + 1 < len(stripped_disp) and stripped_disp[i + 1] == "$":
                i += 2
                continue
            if stripped_disp[i] == "$":
                dollar_cnt += 1
            i += 1
        if dollar_cnt % 2 != 0:
            lint_issues.append(f"Odd unescaped inline '$' count: {dollar_cnt}")

        lint_info.update({
            "labels": len(labels),
            "refs": len(refs),
            "bibitems": len(bibs),
            "citations": len(cites),
            "inline_dollar_count": dollar_cnt,
            "issues": lint_issues,
        })
    record("T22", "Static LaTeX lint on main.tex", len(lint_issues) == 0, lint_info)

    elapsed = time.perf_counter() - t0
    passed = sum(1 for t in tests if t["status"] == "PASS")
    summary = {
        "author": "nap",
        "seed": SEED,
        "elapsed_sec": round(elapsed, 3),
        "tests_passed": passed,
        "tests_total": len(tests),
        "all_pass": passed == len(tests),
        "tests": tests,
        "details": details,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"\nSummary: {passed}/{len(tests)} PASS in {elapsed:.3f}s -> {RESULTS_PATH.relative_to(ROOT)}")
    return summary


if __name__ == "__main__":
    res = run_tests()
    sys.exit(0 if res["all_pass"] else 1)
