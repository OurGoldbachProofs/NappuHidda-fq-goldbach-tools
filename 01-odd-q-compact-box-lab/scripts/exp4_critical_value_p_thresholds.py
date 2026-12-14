#!/usr/bin/env python3
"""
exp4_critical_value_p_thresholds.py
Author: nap

Experiment 4: Prime-by-Prime Threshold Sweep at exp(p) = 2*p/(p - 1) and
Direct Finite-Field Verification of the Critical-Value Map Phi(w).

Part 1 — Exact Prime-by-Prime Threshold Sweep:
  Under improved cohomological vanishing dim Phi^{-1}(v) <= floor(L/p) + 2
  (weight cutoff (L + L/p)/2 => saving (p - 1)/(2p) * L => exponent exp(p) = 2*p/(p - 1)),
  using the exact main.tex formulas (eq:lambda-rho, eq:he-bases, Q_1, Q_mu), compute
  continuous infima Q_0(p) = ceil(Q_{0,cont}(p)) and minimal exponents a_0(p) = ceil(log_p Q_0(p))
  across p in [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 41, 53, 79, 101, 211, 503, 1009, 2003, 5003, 10007]
  and find exact minimal prime fields p_0 (p >= Q_0(p)) for:
    (A) Standard Segre O(1,1) + Hyperplane Excision ((1+2u)^{2 b_bez}) — GB, PP, TP
    (B) Halved Bezout Base ((1+2u)^{b_bez})                              — GB, PP, TP
    (C) Full Bezout-Free Radical-Style Excision ((1+u)^{b_bez})        — GB, PP, TP
    (D) Smooth-Collar [0, 1/2 - delta]^2 corner ceiling q_0^HE(delta; exp(p))
        for delta in {0.05, 0.10, 0.25, 0.40, ->0.50} (l = 2*delta -> 1).

Part 2 — Direct Finite-Field Critical-Value Map Check:
  Over F_3, F_5, F_7 for L in {2, 3, 4}, deg f = n in {5, 6, 7} (non-wild p nmid n and
  wild p | n), and f(w) = f_0(T) + M(T)*w(T) with gcd(M, f_0) = 1, deg M in {0, 1},
  compute exact fiber sizes |Phi^{-1}(v)| for:
    - Phi_mod(w) = f(w) mod f'(w)
    - Phi_res(w) = prod_{f'(beta)=0} (Y - f(beta))  (critical-value multiset / charpoly)
    - Phi_set(w) = rad(Phi_res(w))                   (distinct critical-value set)
  comparing max non-trivial fiber size against q^{floor(L/p)}, q^{floor(L/p)+1}, q^{floor(L/p)+2},
  and exhibiting exact algebraic witnesses explaining +2 vs <= L/p and the wild breakdown.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from decimal import Decimal, getcontext
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple

getcontext().prec = 34

D = Decimal
E_DEC = D(1).exp()
E2_DEC = E_DEC * E_DEC

PRIMES_SWEEP: Tuple[int, ...] = (
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31,
    41, 53, 79, 101, 211, 503, 1009, 2003, 5003, 10007,
)
REGIMES: Tuple[str, ...] = ("A", "B", "C")
PROBLEMS: Tuple[str, ...] = ("GB", "PP", "TP")
DELTAS_D: Tuple[Tuple[str, Fraction], ...] = (
    ("0.05", Fraction(1, 20)),
    ("0.10", Fraction(1, 10)),
    ("0.25", Fraction(1, 4)),
    ("0.40", Fraction(2, 5)),
    ("->0.50", Fraction(1, 2)),
)


# ---------------------------------------------------------------------------
# Part 1: Exact Formulas from main.tex & High-Precision Decimal Solvers
# ---------------------------------------------------------------------------

def lambda_rho_dec(rho: Decimal) -> Decimal:
    """eq:lambda-rho: (4*rho - 2) * ((2*rho)/(2*rho - 1))^{2*rho}."""
    two_rho = D(2) * rho
    return (D(4) * rho - D(2)) * ((two_rho / (two_rho - D(1))) ** two_rho)


def q1_sawin_dec(theta: Decimal) -> Decimal:
    """Q_1(theta) = 4^{1/(1 - theta)} * (1/(1 - theta) - 1/2)^2 * e^2."""
    inv = D(1) / (D(1) - theta)
    return (D(4) ** inv) * ((inv - D("0.5")) ** 2) * E2_DEC


def qmu_sawin_dec(theta: Decimal) -> Decimal:
    """Q_mu(theta) = e^2 * ((1 + theta)/(1 - theta))^2."""
    return E2_DEC * (((D(1) + theta) / (D(1) - theta)) ** 2)


def theta_mu_inv_dec(q: Decimal) -> Decimal:
    """Inverse of Q_mu(theta) = q: (sqrt(q)/e - 1)/(sqrt(q)/e + 1)."""
    r = q.sqrt() / E_DEC
    return (r - D(1)) / (r + D(1))


def m1_exact_dec(u1: Decimal, theta: Decimal, beta: Decimal) -> Decimal:
    """eq:he-bases M_1 = u1^{-1} * (1+2*u1)^{4*theta/(theta-beta)} * (1+u1)^{1/(theta-beta)}."""
    gap = theta - beta
    return (
        (D(1) / u1)
        * ((D(1) + D(2) * u1) ** (D(4) * theta / gap))
        * ((D(1) + u1) ** (D(1) / gap))
    )


def m2_exact_dec(u2: Decimal, theta: Decimal, beta: Decimal) -> Decimal:
    """eq:he-bases M_2 = u2^{-1} * (1+2*u2)^{4 + 4/(theta+beta-1)} * (1+u2)^{1/(theta+beta-1)}."""
    gap = theta + beta - D(1)
    return (
        (D(1) / u2)
        * ((D(1) + D(2) * u2) ** (D(4) + D(4) / gap))
        * ((D(1) + u2) ** (D(1) / gap))
    )


def min_base_float(rb: float, gr: float, regime: str, exp_f: float) -> float:
    """Fast float evaluation of min_{u in (0,1)} [u^{-1} F_bez(u)^{rb} (1+u)^{gr}]^{exp}."""
    if regime == "C":
        k_tot = rb + gr
        u = 1.0 / (k_tot - 1.0)
        return (((1.0 + u) ** k_tot) / u) ** exp_f
    a_exp = 2.0 * rb if regime == "A" else rb
    b_exp = gr
    qa = 2.0 * a_exp + 2.0 * b_exp - 2.0
    qb = 2.0 * a_exp + b_exp - 3.0
    u = (-qb + math.sqrt(qb * qb + 4.0 * qa)) / (2.0 * qa)
    return (((1.0 + 2.0 * u) ** a_exp) * ((1.0 + u) ** b_exp) / u) ** exp_f


def min_base_dec(rb: Decimal, gr: Decimal, regime: str, exp_d: Decimal) -> Decimal:
    """Exact Decimal evaluation of min_{u in (0,1)} [u^{-1} F_bez(u)^{rb} (1+u)^{gr}]^{exp}."""
    if regime == "C":
        k_tot = rb + gr
        u = D(1) / (k_tot - D(1))
        return (((D(1) + u) ** k_tot) / u) ** exp_d
    a_exp = D(2) * rb if regime == "A" else rb
    b_exp = gr
    qa = D(2) * a_exp + D(2) * b_exp - D(2)
    qb = D(2) * a_exp + b_exp - D(3)
    u = (-qb + (qb * qb + D(4) * qa).sqrt()) / (D(2) * qa)
    return (((D(1) + D(2) * u) ** a_exp) * ((D(1) + u) ** b_exp) / u) ** exp_d


def q1_sawin_float(theta: float) -> float:
    inv = 1.0 / (1.0 - theta)
    return (4.0 ** inv) * ((inv - 0.5) ** 2) * (math.e ** 2)


def solve_gb_float(exp_f: float, regime: str) -> Tuple[float, float, float]:
    """Fast float continuous infimum for Uniform GB; returns (Q_0, theta, beta)."""
    def eval_opt_beta_f(th: float) -> Tuple[float, float]:
        blo, bhi = 1.0 - th + 1e-12, th - 1e-12
        for _ in range(58):
            bm = 0.5 * (blo + bhi)
            g1 = min_base_float(2.0 * th / (th - bm), 1.0 / (th - bm), regime, exp_f)
            g2 = min_base_float(2.0 + 2.0 / (th + bm - 1.0), 1.0 / (th + bm - 1.0), regime, exp_f)
            if g1 < g2:
                blo = bm
            else:
                bhi = bm
        bm = 0.5 * (blo + bhi)
        g1 = min_base_float(2.0 * th / (th - bm), 1.0 / (th - bm), regime, exp_f)
        g2 = min_base_float(2.0 + 2.0 / (th + bm - 1.0), 1.0 / (th + bm - 1.0), regime, exp_f)
        return max(g1, g2), bm

    lo_f, hi_f = 0.500001, 0.99
    for _ in range(58):
        mid = 0.5 * (lo_f + hi_f)
        val, _ = eval_opt_beta_f(mid)
        if q1_sawin_float(mid) < val:
            lo_f = mid
        else:
            hi_f = mid
    th_f = 0.5 * (lo_f + hi_f)
    _, be_f = eval_opt_beta_f(th_f)
    return q1_sawin_float(th_f), th_f, be_f


def solve_pp_or_tp_float(exp_f: float, regime: str, is_tp: bool) -> Tuple[float, float]:
    """Fast float continuous infimum for PP/TP; returns (Q_0, theta)."""
    lo_f, hi_f = 0.500001, 0.99
    for _ in range(55):
        mid = 0.5 * (lo_f + hi_f)
        qf = q1_sawin_float(mid)
        rf = math.sqrt(qf) / math.e
        tmu = (rf - 1.0) / (rf + 1.0)
        if mid * (1.0 + tmu) <= 1.0:
            lo_f = mid
        else:
            hi_f = mid
    lo_f = hi_f + 1e-12
    hi_f = 0.99
    for _ in range(58):
        mid = 0.5 * (lo_f + hi_f)
        qf = q1_sawin_float(mid)
        rf = math.sqrt(qf) / math.e
        tmu = (rf - 1.0) / (rf + 1.0)
        l2 = mid * (1.0 + tmu) - 1.0
        gr = 0.0 if is_tp else 1.0 / l2
        g2 = min_base_float(2.0 + 2.0 / l2, gr, regime, exp_f)
        if g2 > qf:
            lo_f = mid
        else:
            hi_f = mid
    th_f = 0.5 * (lo_f + hi_f)
    return q1_sawin_float(th_f), th_f


def solve_gb_threshold(exp_d: Decimal, regime: str) -> Decimal:
    """
    Continuous infimum Q_0^GB for Uniform Goldbach at exponent exp_d under regime A/B/C:
      min_{theta in (1/2, 1), beta in (1-theta, theta)} max(Q_1(theta), B_1^exp, B_2^exp).
    Warm-started from 58-step float bisection, then refined in 34-digit Decimal arithmetic.
    """
    _, th_f, be_f = solve_gb_float(float(exp_d), regime)

    def eval_opt_beta_d(th: Decimal, be_hint: Decimal) -> Decimal:
        blo = max(D(1) - th + D("1e-18"), be_hint - D("1e-10"))
        bhi = min(th - D("1e-18"), be_hint + D("1e-10"))
        while min_base_dec(D(2) * th / (th - blo), D(1) / (th - blo), regime, exp_d) >= min_base_dec(
            D(2) + D(2) / (th + blo - D(1)), D(1) / (th + blo - D(1)), regime, exp_d
        ):
            blo = (D(1) - th + blo) / D(2)
        while min_base_dec(D(2) * th / (th - bhi), D(1) / (th - bhi), regime, exp_d) <= min_base_dec(
            D(2) + D(2) / (th + bhi - D(1)), D(1) / (th + bhi - D(1)), regime, exp_d
        ):
            bhi = (th + bhi) / D(2)
        for _ in range(30):
            bm = (blo + bhi) / D(2)
            g1 = min_base_dec(D(2) * th / (th - bm), D(1) / (th - bm), regime, exp_d)
            g2 = min_base_dec(D(2) + D(2) / (th + bm - D(1)), D(1) / (th + bm - D(1)), regime, exp_d)
            if g1 < g2:
                blo = bm
            else:
                bhi = bm
        bm = (blo + bhi) / D(2)
        return max(
            min_base_dec(D(2) * th / (th - bm), D(1) / (th - bm), regime, exp_d),
            min_base_dec(D(2) + D(2) / (th + bm - D(1)), D(1) / (th + bm - D(1)), regime, exp_d),
        )

    th_hint = D(f"{th_f:.13f}")
    be_hint = D(f"{be_f:.13f}")
    lo = max(D("0.500001"), th_hint - D("1e-11"))
    hi = min(D("0.999"), th_hint + D("1e-11"))
    while q1_sawin_dec(lo) >= eval_opt_beta_d(lo, be_hint):
        lo -= D("1e-9")
    while q1_sawin_dec(hi) <= eval_opt_beta_d(hi, be_hint):
        hi += D("1e-9")
    for _ in range(30):
        mid = (lo + hi) / D(2)
        if q1_sawin_dec(mid) < eval_opt_beta_d(mid, be_hint):
            lo = mid
        else:
            hi = mid
    return q1_sawin_dec((lo + hi) / D(2))


def solve_pp_or_tp_threshold(exp_d: Decimal, regime: str, is_tp: bool) -> Decimal:
    """
    Continuous infimum (eps -> 0+) for Uniform PP (is_tp=False) or Small-Rad TP (is_tp=True).
    Uses float warm-start + direct 1D Decimal theta bisection.
    """
    _, th_f = solve_pp_or_tp_float(float(exp_d), regime, is_tp)
    th_hint = D(f"{th_f:.13f}")
    lo = max(D("0.500001"), th_hint - D("1e-11"))
    hi = min(D("0.999"), th_hint + D("1e-11"))

    def excess(th: Decimal) -> Decimal:
        q = q1_sawin_dec(th)
        tmu = theta_mu_inv_dec(q)
        l2 = th * (D(1) + tmu) - D(1)
        if l2 <= D(0):
            return D("1e99")
        gr = D(0) if is_tp else D(1) / l2
        return min_base_dec(D(2) + D(2) / l2, gr, regime, exp_d) - q

    while excess(lo) <= D(0):
        lo -= D("1e-9")
    while excess(hi) >= D(0):
        hi += D("1e-9")
    for _ in range(32):
        mid = (lo + hi) / D(2)
        if excess(mid) > D(0):
            lo = mid
        else:
            hi = mid
    return q1_sawin_dec((lo + hi) / D(2))


def solve_threshold(problem: str, exp_d: Decimal, regime: str) -> Decimal:
    if problem == "GB":
        return solve_gb_threshold(exp_d, regime)
    if problem == "PP":
        return solve_pp_or_tp_threshold(exp_d, regime, is_tp=False)
    if problem == "TP":
        return solve_pp_or_tp_threshold(exp_d, regime, is_tp=True)
    raise ValueError(f"Unknown problem: {problem}")


def smooth_collar_corner_dec(delta_frac: Fraction, exp_d: Decimal, regime: str = "A") -> Decimal:
    """
    Smooth-collar [0, 1/2 - delta]^2 corner ceiling at L_min/n = l = 2*delta:
      b_bez / L = 2 + 2/l = 2 + 1/delta, e_rad / L = 1/l = 1/(2*delta).
    """
    delta_d = D(delta_frac.numerator) / D(delta_frac.denominator)
    rb = D(2) + D(1) / delta_d
    gr = D(1) / (D(2) * delta_d)
    return min_base_dec(rb, gr, regime, exp_d)


def ceil_dec(val: Decimal) -> int:
    n = int(val)
    return n if val == D(n) else n + 1


def min_exp_a0(p: int, val: Decimal) -> int:
    """Minimal integer a_0 >= 1 such that p^{a_0} >= ceil(val) (and p^{a_0} > val)."""
    a = 1
    pw = p
    while D(pw) <= val:
        a += 1
        pw *= p
    if a > 1:
        assert D(p ** (a - 1)) <= val < D(p ** a)
    else:
        assert D(p) > val
    return a


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def next_prime(n: int) -> int:
    c = max(2, n)
    if c > 2 and c % 2 == 0:
        c += 1
    while not is_prime(c):
        c += 2 if c > 2 else 1
    return c


def prev_prime(n: int) -> int:
    c = n - 1
    while c >= 2 and not is_prime(c):
        c -= 1
    return c


def solve_threshold_float(problem: str, exp_f: float, regime: str) -> float:
    if problem == "GB":
        return solve_gb_float(exp_f, regime)[0]
    if problem == "PP":
        return solve_pp_or_tp_float(exp_f, regime, is_tp=False)[0]
    if problem == "TP":
        return solve_pp_or_tp_float(exp_f, regime, is_tp=True)[0]
    raise ValueError(f"Unknown problem: {problem}")


def find_minimal_prime_field(
    eval_float, eval_dec, x_lo: float = 100.0, x_hi: float = 2.0e6
) -> Tuple[int, Decimal, int, Decimal]:
    """
    Find minimal prime p_0 such that p_0 >= ceil(Q_0(p_0)) (strictly p_0 > Q_0(p_0)),
    using fast float bisection on real x > 1 with exp(x) = 2*x/(x - 1), then exact
    Decimal prime verification on p_0 and its predecessor prime p_prev.
    """
    lo, hi = x_lo, x_hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        exp_mid = (2.0 * mid) / (mid - 1.0)
        if mid < eval_float(exp_mid):
            lo = mid
        else:
            hi = mid
    p_cand = next_prime(max(3, math.floor(lo) - 5))
    while True:
        exp_p = D(2 * p_cand) / D(p_cand - 1)
        q_p = eval_dec(exp_p)
        if D(p_cand) > q_p:
            p_prev = prev_prime(p_cand)
            if p_prev >= 3:
                q_prev = eval_dec(D(2 * p_prev) / D(p_prev - 1))
                if D(p_prev) > q_prev:
                    p_cand = p_prev
                    continue
                return p_cand, q_p, p_prev, q_prev
            return p_cand, q_p, 2, D(0)
        p_cand = next_prime(p_cand + 1)


def run_part1() -> None:
    print("=== [Part 1] Sanity Assertions against main.tex (exp = 4) & Blueprint ===")
    u0_ex = D(3) / D(77)
    th_ex = D(7) / D(8)
    be_ex = D(45) / D(77)
    m1_p4 = m1_exact_dec(u0_ex, th_ex, be_ex) ** 4
    m2_p4 = m2_exact_dec(u0_ex, th_ex, be_ex) ** 4
    q1_ex = q1_sawin_dec(th_ex)
    assert abs(m2_p4 - D("27435715.781")) < D("0.001"), m2_p4
    assert abs(m1_p4 - D("27289278.201")) < D("0.001"), m1_p4
    assert abs(q1_ex - D("27239016.403")) < D("0.001"), q1_ex

    gb_exp4 = solve_threshold("GB", D(4), "A")
    pp_exp4 = solve_threshold("PP", D(4), "A")
    tp_exp4 = solve_threshold("TP", D(4), "A")
    assert ceil_dec(gb_exp4) == 27380116, gb_exp4
    assert ceil_dec(pp_exp4) == 7863767, pp_exp4
    assert ceil_dec(tp_exp4) == 5944234, tp_exp4

    lam4_p4 = lambda_rho_dec(D(4)) ** 4
    lam8_p4 = lambda_rho_dec(D(8)) ** 4
    assert ceil_dec(lam4_p4) == 2755843
    assert ceil_dec(lam8_p4) == 50387561

    sc_005_e4 = smooth_collar_corner_dec(Fraction(1, 20), D(4), "A")
    sc_050_e4 = smooth_collar_corner_dec(Fraction(1, 2), D(4), "A")
    assert abs(sc_005_e4 - D("4843466593.322")) < D("0.01"), sc_005_e4
    assert ceil_dec(sc_050_e4) == 3596764, sc_050_e4

    print(
        f"  main.tex check OK: M2^4={float(m2_p4):.3f}, M1^4={float(m1_p4):.3f}, Q1(7/8)={float(q1_ex):.3f}"
    )
    print(
        f"  exp=4 Infima (Reg A) OK: GB={ceil_dec(gb_exp4):,d}, PP={ceil_dec(pp_exp4):,d}, "
        f"TP={ceil_dec(tp_exp4):,d}; Corner(0.50)={ceil_dec(sc_050_e4):,d}"
    )

    # Compute (A), (B), (C) across all PRIMES_SWEEP + p->inf limit (exp=2)
    results: Dict[Tuple[str, str, int], Tuple[Decimal, int, int]] = {}
    lim_results: Dict[Tuple[str, str], Tuple[Decimal, int]] = {}
    for reg in REGIMES:
        for prob in PROBLEMS:
            for p in PRIMES_SWEEP:
                exp_p = D(2 * p) / D(p - 1)
                q_val = solve_threshold(prob, exp_p, reg)
                results[(reg, prob, p)] = (q_val, ceil_dec(q_val), min_exp_a0(p, q_val))
            q_lim = solve_threshold(prob, D(2), reg)
            lim_results[(reg, prob)] = (q_lim, ceil_dec(q_lim))

    # Print clean summary tables for Regimes (A), (B), (C)
    regime_labels = {
        "A": "(A) Standard Segre O(1,1) + Hyperplane Excision [(1+2u)^{2*b_bez}]",
        "B": "(B) Halved Bezout Base [(1+2u)^{b_bez}, cutting 2*b_bez -> b_bez]",
        "C": "(C) Full Bezout-Free Radical-Style Excision [(1+u)^{b_bez}]",
    }
    for reg in REGIMES:
        print(f"\n--- {regime_labels[reg]} ---")
        print(
            f"  {'p':>6} {'exp(p)':>8} | "
            f"{'GB Q_0(p)':>12} {'a0':>3} | "
            f"{'PP Q_0(p)':>12} {'a0':>3} | "
            f"{'TP Q_0(p)':>12} {'a0':>3}"
        )
        print("  " + "-" * 76)
        for p in PRIMES_SWEEP:
            exp_f = (2.0 * p) / (p - 1)
            _, gb_c, gb_a = results[(reg, "GB", p)]
            _, pp_c, pp_a = results[(reg, "PP", p)]
            _, tp_c, tp_a = results[(reg, "TP", p)]
            print(
                f"  {p:6d} {exp_f:8.4f} | "
                f"{gb_c:12,d} {gb_a:3d} | "
                f"{pp_c:12,d} {pp_a:3d} | "
                f"{tp_c:12,d} {tp_a:3d}"
            )
        _, gb_lc = lim_results[(reg, "GB")]
        _, pp_lc = lim_results[(reg, "PP")]
        _, tp_lc = lim_results[(reg, "TP")]
        print(
            f"  {'p->inf':>6} {2.0:8.4f} | "
            f"{gb_lc:12,d} {'1':>3} | "
            f"{pp_lc:12,d} {'1':>3} | "
            f"{tp_lc:12,d} {'1':>3}"
        )

    # Exact minimal prime fields p_0 across Regimes (A), (B), (C)
    print("\n--- Exact Minimal Prime Fields p_0 where p >= Q_0(p) [a_0(p_0) = 1] ---")
    print(f"  {'Regime':8s} {'Problem':8s} | {'p_0':>8} {'Q_0_cont(p_0)':>14} | {'p_prev':>8} {'Q_0_cont(p_prev)':>16}")
    print("  " + "-" * 74)
    p0_table: Dict[Tuple[str, str], int] = {}
    for reg in REGIMES:
        for prob in PROBLEMS:
            p0, qp0, ppv, qpv = find_minimal_prime_field(
                lambda ex, r=reg, pr=prob: solve_threshold_float(pr, ex, r),
                lambda ex, r=reg, pr=prob: solve_threshold(pr, ex, r),
                x_lo=1000.0,
                x_hi=20000.0,
            )
            assert D(p0) > qp0 and D(ppv) < qpv
            p0_table[(reg, prob)] = p0
            print(
                f"  {reg:8s} {prob:8s} | {p0:8,d} {float(qp0):14,.2f} | {ppv:8,d} {float(qpv):16,.2f}"
            )

    # (D) Smooth-Collar [0, 1/2 - delta]^2 corner ceiling q_0^HE(delta; exp(p))
    print("\n--- (D) Smooth-Collar [0, 1/2 - delta]^2 Corner Ceiling q_0^HE(delta; exp(p)) [Standard HE (A)] ---")
    hdr = f"  {'p':>6} {'exp(p)':>7}"
    for d_lbl, _ in DELTAS_D:
        hdr += f" | {('d=' + d_lbl):>13} {'a0':>3}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    # Print exp=4 reference row
    row_e4 = f"  {'exp=4':>6} {4.0:7.4f}"
    for _, d_frac in DELTAS_D:
        v = smooth_collar_corner_dec(d_frac, D(4), "A")
        row_e4 += f" | {ceil_dec(v):13,d} {'-':>3}"
    print(row_e4)

    for p in PRIMES_SWEEP:
        exp_p = D(2 * p) / D(p - 1)
        row = f"  {p:6d} {float(exp_p):7.4f}"
        for _, d_frac in DELTAS_D:
            v = smooth_collar_corner_dec(d_frac, exp_p, "A")
            vc = ceil_dec(v)
            a0 = min_exp_a0(p, v)
            row += f" | {vc:13,d} {a0:3d}"
        print(row)

    row_lim = f"  {'p->inf':>6} {2.0:7.4f}"
    for _, d_frac in DELTAS_D:
        v = smooth_collar_corner_dec(d_frac, D(2), "A")
        row_lim += f" | {ceil_dec(v):13,d} {'1':>3}"
    print(row_lim)

    print("\n--- (D) Minimal Prime Fields p_0 & Regimes (B)/(C) Corner Ceilings (l = 2*delta) ---")
    print(
        f"  {'delta':>7} {'l=2d':>5} | "
        f"{'p0(A)':>9} {'lim(A)':>10} | "
        f"{'p0(B)':>9} {'lim(B)':>10} | "
        f"{'p0(C)':>9} {'lim(C)':>10}"
    )
    print("  " + "-" * 74)
    for d_lbl, d_frac in DELTAS_D:
        l_val = 2.0 * float(d_frac)
        cols = []
        for reg in REGIMES:
            p0_d, q_d, p_pv, q_pv = find_minimal_prime_field(
                lambda ex, df=d_frac, rg=reg: min_base_float(
                    2.0 + 1.0 / float(df), 1.0 / (2.0 * float(df)), rg, ex
                ),
                lambda ex, df=d_frac, rg=reg: smooth_collar_corner_dec(df, ex, rg),
                x_lo=100.0,
                x_hi=2.0e6,
            )
            assert D(p0_d) > q_d and D(p_pv) < q_pv
            lim_d = ceil_dec(smooth_collar_corner_dec(d_frac, D(2), reg))
            cols.append(f"{p0_d:9,d} {lim_d:10,d}")
        print(f"  {d_lbl:>7} {l_val:5.2f} | " + " | ".join(cols))


# ---------------------------------------------------------------------------
# Part 2: Exact F_p[T] Arithmetic & Critical-Value Map Fiber Probe
# ---------------------------------------------------------------------------

def p_trim(a: List[int]) -> List[int]:
    while a and a[-1] == 0:
        a.pop()
    return a


def p_add(p: int, a: Sequence[int], b: Sequence[int]) -> List[int]:
    n = max(len(a), len(b))
    return p_trim([((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)])


def p_mul(p: int, a: Sequence[int], b: Sequence[int]) -> List[int]:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = (out[i + j] + ai * bj) % p
    return p_trim(out)


def p_divmod(p: int, a: Sequence[int], m: Sequence[int]) -> Tuple[List[int], List[int]]:
    if not m:
        raise ZeroDivisionError("Division by zero polynomial")
    da = len(a) - 1
    dm = len(m) - 1
    if da < dm:
        return [], list(a)
    r = list(a)
    q = [0] * (da - dm + 1)
    inv_lc = pow(m[-1], p - 2, p)
    for k in range(da - dm, -1, -1):
        rc = r[k + dm]
        if rc != 0:
            c = (rc * inv_lc) % p
            q[k] = c
            for j in range(dm + 1):
                r[k + j] = (r[k + j] - c * m[j]) % p
    return p_trim(q), p_trim(r)


def p_mod(p: int, a: Sequence[int], m: Sequence[int]) -> List[int]:
    return p_divmod(p, a, m)[1]


def p_deriv(p: int, a: Sequence[int]) -> List[int]:
    return p_trim([(i * a[i]) % p for i in range(1, len(a))])


def p_gcd(p: int, a: Sequence[int], b: Sequence[int]) -> List[int]:
    aa, bb = list(a), list(b)
    while bb:
        aa, bb = bb, p_mod(p, aa, bb)
    if not aa:
        return []
    inv = pow(aa[-1], p - 2, p)
    return [(c * inv) % p for c in aa]


def p_eval(p: int, a: Sequence[int], x: int) -> int:
    acc = 0
    for c in reversed(a):
        acc = (acc * x + c) % p
    return acc


def p_compose_mod(p: int, poly_y: Sequence[int], inner_t: Sequence[int], mod_t: Sequence[int]) -> List[int]:
    """Evaluate poly_y(inner_t) mod mod_t."""
    acc: List[int] = []
    for c in reversed(poly_y):
        acc = p_mod(p, p_mul(p, acc, inner_t), mod_t)
        if c:
            acc = p_add(p, acc, [c])
    return acc


def p_resultant(p: int, f: Sequence[int], g: Sequence[int]) -> int:
    """Exact resultant Res_T(f, g) in F_p."""
    if not f or not g:
        return 0
    a, b = list(f), list(g)
    df, dg = len(a) - 1, len(b) - 1
    if df == 0 and dg == 0:
        return 1
    if df == 0:
        return pow(a[0], dg, p)
    if dg == 0:
        return pow(b[0], df, p)
    res = 1
    while True:
        da = len(a) - 1
        db = len(b) - 1
        if db == 0:
            return (res * pow(b[0], da, p)) % p
        r = p_mod(p, a, b)
        if not r:
            return 0
        dr = len(r) - 1
        if (da * db) & 1:
            res = (-res) % p
        res = (res * pow(b[-1], da - dr, p)) % p
        a, b = b, r


def critical_value_charpoly(p: int, f: Sequence[int], g: Sequence[int]) -> Tuple[int, ...]:
    """
    Exact monic critical-value polynomial in F_p[Y]:
      P(Y) = prod_{g(beta)=0 (with mult)} (Y - f(beta)) = det(Y*I - M_f)
    on F_p[T]/(g(T)), computed via exact upper-Hessenberg reduction over F_p.
    """
    d = len(g) - 1
    if d <= 0:
        return (1,)
    r = p_mod(p, f, g)
    cols: List[List[int]] = []
    cur = r[:]
    for _ in range(d):
        cols.append([cur[i] if i < len(cur) else 0 for i in range(d)])
        cur = p_mod(p, [0] + cur, g)
    mat = [[cols[j][i] for j in range(d)] for i in range(d)]

    for k in range(d - 1):
        piv = next((i for i in range(k + 1, d) if mat[i][k] != 0), -1)
        if piv == -1:
            continue
        if piv != k + 1:
            mat[k + 1], mat[piv] = mat[piv], mat[k + 1]
            for row in mat:
                row[k + 1], row[piv] = row[piv], row[k + 1]
        inv_p = pow(mat[k + 1][k], p - 2, p)
        for i in range(k + 2, d):
            if mat[i][k] != 0:
                fac = (mat[i][k] * inv_p) % p
                for j in range(k, d):
                    mat[i][j] = (mat[i][j] - fac * mat[k + 1][j]) % p
                for r_i in range(d):
                    mat[r_i][k + 1] = (mat[r_i][k + 1] + fac * mat[r_i][i]) % p

    char_polys: List[List[int]] = [[1]]
    for m in range(1, d + 1):
        term = p_add(p, [0] + char_polys[m - 1], [((-mat[m - 1][m - 1]) * c) % p for c in char_polys[m - 1]])
        acc = term
        prod_sub = 1
        for i in range(m - 2, -1, -1):
            prod_sub = (prod_sub * mat[i + 1][i]) % p
            if prod_sub == 0:
                break
            coeff = (mat[i][m - 1] * prod_sub) % p
            if coeff != 0:
                acc = p_add(p, acc, [(-(coeff * c)) % p for c in char_polys[i]])
        char_polys.append(acc)
    return tuple(char_polys[d])


def poly_radical_fp(p: int, poly: Sequence[int]) -> Tuple[int, ...]:
    """Exact monic squarefree radical over F_p (handles p-th power factors cleanly)."""
    if len(poly) <= 1:
        return tuple(poly)

    def sqf_rad(f: List[int]) -> List[int]:
        if len(f) <= 1:
            return f
        df = p_deriv(p, f)
        if not df:
            return sqf_rad([f[i] for i in range(0, len(f), p)])
        g = p_gcd(p, f, df)
        q, _ = p_divmod(p, f, g)
        rem = g[:]
        while True:
            c = p_gcd(p, rem, q)
            if len(c) <= 1:
                break
            rem, _ = p_divmod(p, rem, c)
        if len(rem) <= 1:
            return q
        return p_mul(p, q, sqf_rad(rem))

    res = sqf_rad(list(poly))
    inv = pow(res[-1], p - 2, p)
    return tuple((c * inv) % p for c in res)


def verify_poly_algebra() -> None:
    """Independent self-checks on critical_value_charpoly and poly_radical_fp."""
    # Check Cayley-Hamilton & Resultant identity P(y) * lc(g)^{deg(f-y)} == (-1)^{deg g} Res(f - y, g)
    test_cases = [
        (3, [1, 2, 0, 1, 0, 1], [1, 0, 2, 1, 1]),
        (5, [2, 1, 3, 0, 4, 1, 1], [1, 0, 2, 0, 0, 1]),
        (7, [1, 3, 2, 5, 1, 0, 1], [3, 4, 3, 2, 5, 6]),
    ]
    for p, f, g in test_cases:
        cp = critical_value_charpoly(p, f, g)
        # Cayley-Hamilton: cp(f) == 0 mod g
        assert p_compose_mod(p, cp, f, g) == []
        # Resultant identity at every y in F_p
        dg = len(g) - 1
        lc_g = g[-1]
        sign = -1 if (dg & 1) else 1
        for y in range(p):
            fy = p_add(p, f, [(-y) % p])
            lhs = (sign * p_resultant(p, fy, g)) % p
            rhs = (pow(lc_g, len(fy) - 1, p) * p_eval(p, cp, y)) % p
            assert lhs == rhs, (p, y, lhs, rhs)

    # Check poly_radical_fp on mixed p-th power polynomials
    # (T - 1) * (T^2 + 1)^3 * (T + 1)^4 over F_3 -> radical (T - 1)(T^2 + 1)(T + 1)
    a = [2, 1]            # T - 1
    b = [1, 0, 1]         # T^2 + 1 (irred over F_3)
    c = [1, 1]            # T + 1
    expected = p_mul(3, p_mul(3, a, b), c)
    inv_lc = pow(expected[-1], 1, 3)
    expected = tuple((x * inv_lc) % 3 for x in expected)
    b3 = p_mul(3, p_mul(3, b, b), b)
    c4 = p_mul(3, p_mul(3, c, c), p_mul(3, c, c))
    mixed = p_mul(3, p_mul(3, a, b3), c4)
    assert poly_radical_fp(3, mixed) == expected


def analyze_family_fibers(p: int, n: int, L: int, m_poly: Sequence[int], f0: Sequence[int]) -> Dict[str, object]:
    """Compute exact fiber counts across all w in F_p[T]_{<L} for f_w = f_0 + M*w."""
    fib_mod: Dict[Tuple[int, ...], int] = Counter()
    fib_res: Dict[Tuple[int, ...], int] = Counter()
    fib_set: Dict[Tuple[int, ...], int] = Counter()
    triv_df0 = 0
    triv_const = 0

    total_w = p ** L
    for idx in range(total_w):
        w = []
        x = idx
        for _ in range(L):
            w.append(x % p)
            x //= p
        p_trim(w)
        fw = p_add(p, f0, p_mul(p, m_poly, w))
        df = p_deriv(p, fw)
        if not df:
            triv_df0 += 1
            continue
        if len(df) == 1:
            triv_const += 1
            continue
        rem = tuple(p_mod(p, fw, df))
        cp = critical_value_charpoly(p, fw, df)
        rp = poly_radical_fp(p, cp)
        fib_mod[rem] += 1
        fib_res[cp] += 1
        fib_set[rp] += 1

    return {
        "max_mod": max(fib_mod.values()) if fib_mod else 0,
        "max_res": max(fib_res.values()) if fib_res else 0,
        "max_set": max(fib_set.values()) if fib_set else 0,
        "n_mod": len(fib_mod),
        "n_res": len(fib_res),
        "triv_df0": triv_df0,
        "triv_const": triv_const,
    }


def coset_representatives(p: int, n: int, L: int, m_poly: Sequence[int], max_cosets: int = 125) -> List[List[int]]:
    """
    Generate coset representatives f0 in M_n / (M * F_p[T]_{<L}) coprime to M.
    Includes canonical structural families (T^n + 1, T^n + T + 1, T^n + T^{n-1} + T + 1, etc.)
    and exhaustive enumeration when p^{n-L} <= max_cosets.
    """
    reps: List[List[int]] = []
    seen = set()

    def add_rep(poly: List[int]) -> None:
        if len(p_gcd(p, poly, m_poly)) > 1:
            return
        t = tuple(poly)
        if t not in seen:
            seen.add(t)
            reps.append(poly)

    # Canonical non-wild / wild probes (especially sparse c_{n-1}=0 vs generic c_{n-1}!=0)
    add_rep([1] + [0] * (n - 1) + [1])                    # T^n + 1
    add_rep([2] + [0] * (n - 1) + [1])                    # T^n + 2
    add_rep([1, 1] + [0] * (n - 2) + [1])                 # T^n + T + 1
    add_rep([1, 0, 1] + [0] * (n - 3) + [1])              # T^n + T^2 + 1
    add_rep([1, 1] + [0] * (n - 3) + [1, 1])              # T^n + T^{n-1} + T + 1
    add_rep([2, 1] + [0] * (n - 3) + [1, 1])              # T^n + T^{n-1} + T + 2

    n_cosets = p ** (n - L)
    if n_cosets <= max_cosets:
        for c_idx in range(n_cosets):
            x = c_idx
            if len(m_poly) == 1:
                top = []
                for _ in range(n - L):
                    top.append(x % p)
                    x //= p
                add_rep([0] * L + top + [1])
            else:
                c0 = x % p
                x //= p
                top = []
                for _ in range(n - L - 1):
                    top.append(x % p)
                    x //= p
                f0 = [c0] + [0] * L + top + [1]
                if len(p_gcd(p, f0, m_poly)) > 1:
                    f0[0] = (f0[0] + 1) % p
                add_rep(f0)
    return reps


def run_part2() -> None:
    print("\n=== [Part 2] Direct Finite-Field Critical-Value Map Check (Phi_mod, Phi_res, Phi_set) ===")
    verify_poly_algebra()
    print("  Algebra self-checks OK (Cayley-Hamilton, Resultant identity Res(f-Y, f'), F_p radical).")

    print(
        f"\n  {'p':>2} {'n':>2} {'Type':4s} {'L':>2} {'M':5s} {'Reps':>4s} | "
        f"{'p^[L/p]':>7} {'p^([L/p]+1)':>11} {'p^([L/p]+2)':>11} | "
        f"{'max_mod':>7} {'max_res':>7} {'max_set':>7} | {'triv(0,c)':>11} {'Status':14s}"
    )
    print("  " + "-" * 118)

    multipliers: Tuple[Tuple[str, List[int]], ...] = (
        ("1", [1]),
        ("T", [0, 1]),
        ("T+1", [1, 1]),
    )
    nw_exceed_Lp = 0
    nw_exceed_Lp1 = 0
    nw_exceed_Lp2 = 0
    wild_exceed_Lp2 = 0

    for p in (3, 5, 7):
        for n in (5, 6, 7):
            wild = (n % p == 0)
            t_lbl = "WILD" if wild else "NW  "
            for L in (2, 3, 4):
                b0 = p ** (L // p)
                b1 = p ** (L // p + 1)
                b2 = p ** (L // p + 2)
                for m_lbl, m_poly in multipliers:
                    reps = coset_representatives(p, n, L, m_poly, max_cosets=125)
                    best_mod = 0
                    best_res = 0
                    best_set = 0
                    max_triv0 = 0
                    max_trivc = 0
                    for f0 in reps:
                        res = analyze_family_fibers(p, n, L, m_poly, f0)
                        best_mod = max(best_mod, int(res["max_mod"]))
                        best_res = max(best_res, int(res["max_res"]))
                        best_set = max(best_set, int(res["max_set"]))
                        max_triv0 = max(max_triv0, int(res["triv_df0"]))
                        max_trivc = max(max_trivc, int(res["triv_const"]))

                    mx_all = max(best_mod, best_res, best_set)
                    if not wild:
                        if mx_all > b0:
                            nw_exceed_Lp += 1
                        if mx_all > b1:
                            nw_exceed_Lp1 += 1
                        if mx_all > b2:
                            nw_exceed_Lp2 += 1
                    else:
                        if mx_all > b2:
                            wild_exceed_Lp2 += 1

                    if mx_all > b2:
                        status = "EXCEED +2"
                    elif mx_all > b1:
                        status = "in (b1, b2]"
                    elif mx_all > b0:
                        status = "in (b0, b1]"
                    else:
                        status = "<= p^[L/p]"

                    triv_str = f"({max_triv0:2d},{max_trivc:3d})"
                    print(
                        f"  {p:2d} {n:2d} {t_lbl} {L:2d} {m_lbl:5s} {len(reps):4d} | "
                        f"{b0:7d} {b1:11d} {b2:11d} | "
                        f"{best_mod:7d} {best_res:7d} {best_set:7d} | {triv_str:>11} {status:14s}"
                    )

    assert nw_exceed_Lp2 == 0, f"Unexpected non-wild fiber exceeded q^(floor(L/p)+2): {nw_exceed_Lp2}"
    assert nw_exceed_Lp > 0 and nw_exceed_Lp1 > 0, "Expected non-wild fibers exceeding floor(L/p) and +1"
    assert wild_exceed_Lp2 > 0, "Expected wild p|n degree-drop fibers exceeding +2"

    # Extended p=3 L=5,6 check + structural dissection of key witnesses
    print("\n--- Extended Non-Wild Probe (p=3, L=5,6) & Structural Origin of (+1) and (+2) ---")
    for n, L in ((7, 5), (8, 5), (8, 6)):
        b0, b1, b2 = 3 ** (L // 3), 3 ** (L // 3 + 1), 3 ** (L // 3 + 2)
        for m_lbl, m_poly in (("1", [1]), ("T", [0, 1])):
            reps = coset_representatives(3, n, L, m_poly, max_cosets=27)
            bm, br, bs = 0, 0, 0
            for f0 in reps:
                res = analyze_family_fibers(3, n, L, m_poly, f0)
                bm = max(bm, int(res["max_mod"]))
                br = max(br, int(res["max_res"]))
                bs = max(bs, int(res["max_set"]))
            assert max(bm, br, bs) <= b2
            print(
                f"  p=3 n={n}(NW) L={L} M={m_lbl:3s} (cosets={len(reps):2d}): "
                f"b0={b0:2d}, b1={b1:2d}, b2={b2:2d} | mod={bm:2d}, res={br:2d}, set={bs:2d}"
            )

    # Dissect explicit witnesses
    print("\n  Explicit Structural Witnesses:")
    w1 = analyze_family_fibers(5, 6, 2, [1], [1, 0, 0, 0, 0, 1, 1])
    assert w1["max_mod"] == 5 and w1["max_res"] == 5
    print(
        f"    [+1 Witness 1] p=5, n=6(NW), L=2, M=1, f0=T^6+T^5+1: "
        f"floor(2/5)=0 (p^0=1), max_mod=max_res={w1['max_mod']} (= p^1) "
        f"from k == n (mod p) cancellation at k=n-p=1 -> f_w mod f_w' = c_0 - c_1."
    )

    w2 = analyze_family_fibers(3, 7, 4, [0, 1], [1, 0, 0, 0, 0, 0, 0, 1])
    assert w2["max_mod"] == 9 and w2["max_res"] == 11
    print(
        f"    [+2 Witness 2] p=3, n=7(NW), L=4, M=T, f0=T^7+1: "
        f"floor(4/3)=1 (p^1=3, p^2=9, p^3=27), max_mod={w2['max_mod']} (1+T*g(T)^3, dim=floor(4/3)+1=2), "
        f"max_res={w2['max_res']} (>9, <=27) adding single-root branch f_w'=(T-alpha)^6."
    )

    w3 = analyze_family_fibers(3, 7, 5, [1], [0, 0, 0, 0, 0, 0, 0, 1])
    assert w3["max_mod"] == 9 and w3["max_res"] == 15
    print(
        f"    [+2 Witness 3] p=3, n=7(NW), L=5, M=1, f0=T^7: "
        f"floor(5/3)=1 (p^2=9, p^3=27), max_mod={w3['max_mod']}, max_res={w3['max_res']} "
        f"(= 9 + 9 - 3 overlap from T*g(T)^3 and (T-alpha)^6 branches)."
    )

    w4 = analyze_family_fibers(7, 6, 4, [0, 1], [1, 0, 0, 0, 0, 0, 1])
    assert w4["max_res"] == 12
    print(
        f"    [+2 Witness 4] p=7, n=6(NW), L=4, M=T, f0=T^6+1: "
        f"floor(4/7)=0 (p^1=7, p^2=49), max_mod={w4['max_mod']}, max_res={w4['max_res']} (>7) "
        f"via multiplicative T -> u*T symmetry (gcd(n, p-1) = gcd(6, 6) = 6)."
    )

    w5 = analyze_family_fibers(5, 5, 4, [1], [1, 1, 0, 0, 0, 1])
    assert w5["max_mod"] == 60 and w5["max_res"] == 40
    print(
        f"    [Wild Breakdown] p=5, n=5(WILD), L=4, M=1, f0=T^5+T+1: "
        f"p^2=25, triv=(df0={w5['triv_df0']}, const={w5['triv_const']}), "
        f"max_mod={w5['max_mod']}, max_res={w5['max_res']}, max_set={w5['max_set']} (ALL > 25!) "
        f"because (T^5)'=0 collapses deg(f_w') <= 2."
    )

    print(
        f"\n  Summary counts across 81 non-wild & wild configurations (p in {{3,5,7}}, n in {{5,6,7}}, L in {{2,3,4}}):\n"
        f"    Non-wild exceeding q^floor(L/p):     {nw_exceed_Lp}\n"
        f"    Non-wild exceeding q^(floor(L/p)+1): {nw_exceed_Lp1}\n"
        f"    Non-wild exceeding q^(floor(L/p)+2): {nw_exceed_Lp2}  [STRICTLY 0!]\n"
        f"    Wild p|n exceeding q^(floor(L/p)+2): {wild_exceed_Lp2}"
    )


def main() -> None:
    t0 = time.time()
    run_part1()
    run_part2()
    print(f"\nExp 4 completed cleanly in {time.time() - t0:.2f}s (EXIT=0).")


if __name__ == "__main__":
    main()
