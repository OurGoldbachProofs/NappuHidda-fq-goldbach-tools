#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exp8_katz_w0perp_and_s99_thresholds.py
======================================
Author: nap
Environment: Pure Python 3 standard library (`python -B -I`), UTF-8 without BOM, LF.
Read-only exploration & quantitative audit script (does not modify external directories).

Quantitatively analyzes and verifies two high-impact odd-characteristic threshold frontiers:
1. Generalizing the W_0^perp Katz Kloosterman bonus (`729/4 = 182.25 -> q = 243 = 3^5` at p = 3)
   across ALL odd primes p in {3, 5, 7, 11, 13, 17, 19} and 1-row (s=1) / 2-row (s=2, using S108's
   frozen dual-conductor dimension m_0 = ceil((n - d - e)/p)) compact-box cells [0, 1/2 - delta]^2.
2. Auditing S99's congruence-subspace polar refinement ((1+2t)/(1+t)^2), Sawin Lemma 8.2,
   and combining OddQSylvesterCert (`Candidate 2A`: rho = s(1 + 1/eta)) + S99 + S110 Global Gysin
   (alpha = 1, exponent 2 vs 4, and per-characteristic alpha(p) = 1 - 1/p) across:
   - Short-Interval s-Point Chowla (s = 1, 2; eta = 1/2, 1/4, 1/8)
   - Uniform Prime Pairs / Equal-Degree Goldbach (1+1)
   - Strict Monic (n-1, n) Strong Binary Goldbach
   - Prime-Shifted Chowla (PC)
   - Theorem 1.3 Smooth-Collar [0, 1/2 - delta]^2 corner ceilings (delta = 0.05..0.50)
   plus exact odd prime power counts q < Q_0 for every frontier.
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from fractions import Fraction
import math
import time
from typing import Callable, Dict, List, Tuple

getcontext().prec = 60

ODD_PRIMES: Tuple[int, ...] = (3, 5, 7, 11, 13, 17, 19)
COLLAR_DELTAS: Tuple[float, ...] = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.499)


# ---------------------------------------------------------------------------
# Basic arithmetic, prime power helpers, and 50-digit Decimal tools
# ---------------------------------------------------------------------------

def is_prime_int(n: int) -> bool:
    """Deterministic trial-division primality check for threshold-scale integers."""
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


def next_prime_gt(x: float) -> int:
    """Smallest prime strictly greater than x."""
    n = int(math.floor(x)) + 1
    if n <= 2:
        return 2
    if n % 2 == 0:
        n += 1
    while not is_prime_int(n):
        n += 2
    return n


def min_prime_power_gt(p: int, threshold: float) -> Tuple[int, int]:
    """Return (a, p^a) for the smallest integer a >= 1 with p^a > threshold."""
    a = 1
    val = p
    while float(val) <= threshold + 1e-12:
        a += 1
        val *= p
    return a, val


def min_prime_power_gt_dec(p: int, threshold: Decimal) -> Tuple[int, int]:
    """Exact Decimal version of minimal (a, p^a) with p^a > threshold."""
    a = 1
    val = p
    while Decimal(val) <= threshold:
        a += 1
        val *= p
    return a, val


def build_odd_prime_power_list(max_limit: int) -> List[int]:
    """Sorted list of all odd prime powers q = p^a <= max_limit (p >= 3, a >= 1)."""
    if max_limit < 3:
        return []
    is_p = bytearray([1]) * (max_limit + 1)
    is_p[0] = 0
    is_p[1] = 0
    r = int(math.isqrt(max_limit))
    for i in range(2, r + 1):
        if is_p[i]:
            step = i
            start = i * i
            is_p[start : max_limit + 1 : step] = bytearray(
                ((max_limit - start) // step) + 1
            )
    powers: List[int] = []
    for p in range(3, max_limit + 1, 2):
        if is_p[p]:
            pw = p
            while pw <= max_limit:
                powers.append(pw)
                pw *= p
    powers.sort()
    return powers


def count_lt(sorted_vals: List[int], q0: float) -> int:
    """Count entries strictly smaller than q0 via binary search."""
    # Find largest integer <= q0 - epsilon (so strict inequality q < q0)
    if q0 <= 3.0:
        return 0
    target = int(math.ceil(q0)) - 1
    lo, hi = 0, len(sorted_vals)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_vals[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def dec_pow_rat(base: Decimal, num: int, den: int) -> Decimal:
    """Compute base^(num/den) to high Decimal precision via exp/ln."""
    if num == 0:
        return Decimal(1)
    return (base.ln() * Decimal(num) / Decimal(den)).exp()


# ---------------------------------------------------------------------------
# Section 1: W_0^perp Katz Kloosterman Bounds across odd p and compact boxes
# ---------------------------------------------------------------------------

def katz_w0perp_exact_dec(N_num: int, K_den_p: int, K_num: int, c_rank: int) -> Tuple[Decimal, Decimal, Fraction]:
    """
    Exact Decimal computation of:
      B_per_K(R, c) = min_{t > 0} (1 + c*t)^R / t = c * R^R / (R - 1)^(R - 1)
    where R = N / K = (N_num * K_den_p) / K_num > 1,
    and threshold q_Katz = B_per_K(R, c)^2 (so q^{K/2} > B^K iff q > B^2).

    Returns (B_per_K_dec, q_Katz_dec, R_exact_frac).
    """
    R_frac = Fraction(N_num * K_den_p, K_num)
    assert R_frac > 1, f"Need R = N/K > 1, got {R_frac}"
    R_dec = Decimal(R_frac.numerator) / Decimal(R_frac.denominator)
    Rm1 = R_dec - Decimal(1)
    # B = c * (R^R / (R-1)^(R-1)) = c * R * (R / (R-1))^(R-1)
    ratio = R_dec / Rm1
    B = Decimal(c_rank) * R_dec * (ratio.ln() * Rm1).exp()
    return B, B * B, R_frac


def katz_w0perp_float(R: float, c_rank: int) -> Tuple[float, float]:
    """Fast log-space float evaluation of (B_per_K, B_per_K^2) for R = N/K > 1."""
    assert R > 1.0
    ln_B = math.log(c_rank) + R * math.log(R) - (R - 1.0) * math.log(R - 1.0)
    B = math.exp(ln_B)
    return B, B * B


def verify_section1_arithmetic_and_generalization() -> None:
    """Verify 729/4 vs 729/16 at p=3, extend across odd p, and sweep compact boxes."""
    print("=" * 98)
    print("SECTION 1: W_0^perp KATZ KLOOSTERMAN BONUS (p = 3..19 & COMPACT-BOX [0, 1/2 - delta]^2)")
    print("=" * 98)

    # 1.1 Exact p=3 reconstruction & disambiguation
    # At p = 3, K = d/3, N = d => R = N/K = 3.
    #   Rank-2 / Kloosterman S83 factor (c = 2): min_{t>0} (1 + 2t)^d / t^(d/3)
    #     t* = 1 / (2*(3-1)) = 1/4  =>  B_per_K = 2 * 3^3 / 2^2 = 27/2 = 13.5
    #     B_per_d = (27/2)^(1/3) = 3 / 2^(1/3)
    #     q > (27/2)^2 = 729/4 = 182.25  =>  minimal 3^a is 3^5 = 243.
    #   Rank-1 / hyperplane Euler char (c = 1): min_{t>0} (1 + t)^d / t^(d/3) ~ binom(d, d/3)
    #     t* = 1 / (3-1) = 1/2  =>  B_per_K = 3^3 / 2^2 = 27/4 = 6.75  (Sawin Lem 8.2 constant)
    #     B_per_d = (27/4)^(1/3) = 3 / 2^(2/3)
    #     q > (27/4)^2 = 729/16 = 45.5625  =>  minimal 3^a is 3^4 = 81 (prime >= 47).
    B_r2, q_r2, R_p3 = katz_w0perp_exact_dec(1, 3, 1, 2)
    B_r1, q_r1, _ = katz_w0perp_exact_dec(1, 3, 1, 1)
    assert R_p3 == Fraction(3, 1)
    assert abs(B_r2 - Decimal("13.5")) < Decimal("1e-50")
    assert abs(q_r2 - Decimal("182.25")) < Decimal("1e-50")
    assert abs(B_r1 - Decimal("6.75")) < Decimal("1e-50")
    assert abs(q_r1 - Decimal("45.5625")) < Decimal("1e-50")
    # Also verify exact numerical identity (3 / 2^(1/3))^3 == 27/2 and (27/2)^2 == 729/4
    cube_r2 = (Decimal(3) / dec_pow_rat(Decimal(2), 1, 3)) ** 3
    cube_r1 = (Decimal(3) / dec_pow_rat(Decimal(2), 2, 3)) ** 3
    assert abs(cube_r2 - Decimal("13.5")) < Decimal("1e-50")
    assert abs(cube_r1 - Decimal("6.75")) < Decimal("1e-50")

    print("\n[1.1] Exact p = 3 Arithmetic & Origin Reconstruction (S109 Duality + Katz Cancellation):")
    print("  Along F = F_0 + w(T^p) (dim W_0 = K = d/p, dim W_0^perp = d - K):")
    print("    S109 prefactor q^{K - d/2} * (Katz W_0^perp bound b_0 * q^{(d-K)/2}) = b_0 * q^{K/2}.")
    print("    Beating |W_0| = q^K requires q^{K/2} > b_0(W_0^perp, K) ~ B_K^K  <=>  q > B_K^2.")
    print("  General formula for R = N/K > 1:")
    print("    min_{t>0} (1 + c*t)^N / t^K  at  t* = 1/(c*(R-1))  gives  B_K(R, c) = c * R^R / (R-1)^(R-1).")
    print(f"    - Rank-2 / Kloosterman S83 (c=2, R=3): B_d = 3/2^(1/3) = (27/2)^(1/3), B_K = 27/2 = {B_r2.normalize()},")
    print(f"      q > (27/2)^2 = 729/4 = {q_r2.normalize()} -> minimal 3^a = 3^5 = {min_prime_power_gt_dec(3, q_r2)[1]}")
    print(f"    - Rank-1 / Hyperplane Euler (c=1, R=3): B_d = 3/2^(2/3) = (27/4)^(1/3), B_K = 27/4 = {B_r1.normalize()},")
    print(f"      q > (27/4)^2 = 729/16 = {q_r1.normalize()} -> minimal 3^a = 3^4 = {min_prime_power_gt_dec(3, q_r1)[1]} (prime {next_prime_gt(float(q_r1))})")
    print("  Note: (27/4)^2 = 729/16 = 45.5625 matches Sawin Lemma 8.2 (t=1), whereas (3/2^(1/3))^3 = 27/2 gives (27/2)^2 = 729/4 = 182.25.")

    # 1.2 Full 1-row (s=1, K = d/p, N = d => R = p) across p in {3..19}
    print("\n[1.2] Generalization across Odd Primes p in {3, 5, 7, 11, 13, 17, 19} (1-row, R = N/K = p):")
    print(
        f"{'p':>3s} | {'B_K(c=1)':>10s} {'q_r1=B^2':>12s} {'min p^a':>11s} | "
        f"{'B_K(c=2)':>10s} {'q_r2=B^2':>12s} {'min p^a':>11s} {'q_r2/(2ep)^2':>12s}"
    )
    print("-" * 98)
    for p in ODD_PRIMES:
        B1, q1, _ = katz_w0perp_exact_dec(1, p, 1, 1)
        B2, q2, _ = katz_w0perp_exact_dec(1, p, 1, 2)
        a1, pa1 = min_prime_power_gt_dec(p, q1)
        a2, pa2 = min_prime_power_gt_dec(p, q2)
        asym = (2.0 * math.e * p) ** 2
        ratio = float(q2) / asym
        # Check exact exponent transition laws:
        if p == 3:
            assert (a2, pa2) == (5, 243) and (a1, pa1) == (4, 81)
        elif p == 5:
            # Verify exact rational (3125/128)^2 = 9765625 / 16384 = 596.04644775390625 < 625 = 5^4
            assert abs(q2 - Decimal("9765625") / Decimal("16384")) < Decimal("1e-50")
            assert (a2, pa2) == (4, 625) and (a1, pa1) == (4, 625)
        else:
            assert a2 == 4, f"Expected a2=4 for p={p}, got {a2}"
            assert a1 == 3, f"Expected a1=3 for p={p}, got {a1}"
        print(
            f"{p:3d} | {float(B1):10.4f} {float(q1):12.4f} {f'{p}^{a1}={pa1}':>11s} | "
            f"{float(B2):10.4f} {float(q2):12.4f} {f'{p}^{a2}={pa2}':>11s} {ratio:12.5f}"
        )
    print("  Key finding: p=3 is the UNIQUE odd prime needing exponent a=5 (3^5 = 243 > 182.25).")
    print("  Already at p=5, q_rank2 = (3125/128)^2 = 596.0464 < 625 = 5^4, and for ALL p >= 5 we have q_rank2 < p^4.")
    print("  For c=1 (hyperplane Euler / binomial), p >= 7 drops to a=3 (7^3=343 > 311.57, 11^3=1331 > 814.03, ...).")

    # 1.3 Compact-Box [0, 1/2 - delta]^2 generalization (1-row and 2-row S108)
    print("\n[1.3] Theorem 1.3 Smooth-Collar Compact-Box [0, 1/2 - delta]^2 Thresholds q_Katz(p, delta):")
    print("  Models compared at worst-case corner (x, y) = (1/2 - delta, 1/2 - delta):")
    print("    * 1-row reduced (X_0 of deg (1-x)n, K = (1-x)n/p): R = p (delta-independent => 243 at p=3).")
    print("    * 1-row unreduced conductor (N = n, K = (1/2 + delta)n/p): R = p / (1/2 + delta).")
    print("    * 2-row S108 full conductor (N = deg(H_A~ H_B~) = 2n, m_0 = 2*delta*n/p): R = p / delta.")
    print("    * 2-row S108 reduced degs (N = (2 - x - y)n = (1 + 2*delta)n, m_0 = 2*delta*n/p): R = (1 + 2*delta)*p / (2*delta).")

    for c_rank, c_label in ((2, "c = 2 (Rank-2 Kloosterman / S83)"), (1, "c = 1 (Rank-1 Hyperplane Euler)")):
        print(f"\n  --- {c_label}: 2-row S108 Full Conductor (R = p / delta) ---")
        hdr = f"{'delta':>6s} | " + " | ".join(f"p={p} q (p^a)" for p in (3, 5, 7, 11, 13))
        print("  " + hdr)
        print("  " + "-" * (len(hdr) + 4))
        for delta in COLLAR_DELTAS:
            cells = []
            for p in (3, 5, 7, 11, 13):
                R = p / delta
                _, qk = katz_w0perp_float(R, c_rank)
                a, pa = min_prime_power_gt(p, qk)
                cells.append(f"{qk:8.1f}({p}^{a})")
            print(f"  {delta:6.3f} | " + " | ".join(f"{c:>13s}" for c in cells))

    print("\n  --- Detailed p = 3, 5, 7 Comparison: 1-row (unreduced) vs 2-row (full & reduced) at c = 2 ---")
    print(
        f"  {'delta':>6s} | {'p=3 1R(N=n)':>15s} {'p=3 2R-red':>15s} {'p=3 2R-full':>15s} | "
        f"{'p=5 2R-full':>15s} {'p=7 2R-full':>15s}"
    )
    print("  " + "-" * 92)
    for delta in COLLAR_DELTAS:
        _, q3_1u = katz_w0perp_float(3.0 / (0.5 + delta), 2)
        _, q3_2r = katz_w0perp_float((1.0 + 2.0 * delta) * 3.0 / (2.0 * delta), 2)
        _, q3_2f = katz_w0perp_float(3.0 / delta, 2)
        _, q5_2f = katz_w0perp_float(5.0 / delta, 2)
        _, q7_2f = katz_w0perp_float(7.0 / delta, 2)
        a3_1u, _ = min_prime_power_gt(3, q3_1u)
        a3_2r, _ = min_prime_power_gt(3, q3_2r)
        a3_2f, _ = min_prime_power_gt(3, q3_2f)
        a5_2f, _ = min_prime_power_gt(5, q5_2f)
        a7_2f, _ = min_prime_power_gt(7, q7_2f)
        print(
            f"  {delta:6.3f} | "
            f"{q3_1u:9.1f}(3^{a3_1u:2d}) {q3_2r:9.1f}(3^{a3_2r:2d}) {q3_2f:9.1f}(3^{a3_2f:2d}) | "
            f"{q5_2f:9.1f}(5^{a5_2f:2d}) {q7_2f:9.1f}(7^{a7_2f:2d})"
        )
    print("  Scaling contrast: Segre O(1,1) corner scales as O(delta^-4) (3.13e9 at delta=0.05), whereas")
    print("  W_0^perp Katz Kloosterman scales as ~(2*e*p/delta)^2 = O(delta^-2) (exact 104,634.0 at p=3, delta=0.05 -> 3^11=177,147),")
    print("  though still requiring large extensions (3^5 = 243 handles 1-row R=p, while 2-row delta=0.05 needs 3^11).")


# ---------------------------------------------------------------------------
# Section 2 & 3: Sawin Q1/Qmu, S83+S99 tau-slice solver, Segre/Sylvester 2A, S110
# ---------------------------------------------------------------------------

def ln_q1_pub(th: float) -> float:
    u = 1.0 / (1.0 - th)
    return u * math.log(4.0) + 2.0 * math.log(u - 0.5) + 2.0


def ln_q1_ex(th: float) -> float:
    return (2.0 / (1.0 - th)) * (
        (1.0 + th) * math.log(1.0 + th)
        - th * math.log(2.0)
        - 2.0 * th * math.log(th)
        - (1.0 - th) * math.log(1.0 - th)
    )


def ln_qmu_pub(th: float) -> float:
    return 2.0 + 2.0 * math.log((1.0 + th) / (1.0 - th))


def ln_qmu_lem82(th: float) -> float:
    return (2.0 / (1.0 - th)) * (
        (1.0 + th) * math.log(1.0 + th)
        - 2.0 * th * math.log(2.0 * th)
        - (1.0 - th) * math.log(1.0 - th)
    )


def inv_ln_func(ln_fn: Callable[[float], float], ln_target: float, lo: float = 0.001, hi: float = 0.9999) -> float:
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if ln_fn(mid) < ln_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ln_lambda1(rho: float) -> float:
    """log(Lambda_1(rho)) = log((4*rho - 2) * (2*rho / (2*rho - 1))^(2*rho))."""
    return math.log(4.0 * rho - 2.0) + 2.0 * rho * (math.log(2.0 * rho) - math.log(2.0 * rho - 1.0))


def ln_min_s99_at_tau(c2: float, c1: float, tau: float, t_max: float = 1.0) -> float:
    """
    Exact analytical minimum over t in (0, t_max] of:
      log( t^{-2} * ((1+2t)^{c2} * (1+t)^{c1})^{2/tau} ).
    Derivative wrt t sets a quadratic equation in t with at most one positive root.
    """
    A = c2 * 2.0 / tau
    B = c1 * 2.0 / tau
    qa = 2.0 * A + 2.0 * B - 4.0
    qb = 2.0 * A + B - 6.0

    def lval(t: float) -> float:
        return -2.0 * math.log(t) + A * math.log(1.0 + 2.0 * t) + B * math.log(1.0 + t)

    best = lval(t_max)
    if abs(qa) < 1e-13:
        if qb > 1e-13:
            t0 = 2.0 / qb
            if 0.0 < t0 <= t_max:
                best = min(best, lval(t0))
    elif qa > 0.0:
        disc = qb * qb + 8.0 * qa
        if disc >= 0.0:
            t0 = (-qb + math.sqrt(disc)) / (2.0 * qa)
            if 0.0 < t0 <= t_max:
                best = min(best, lval(t0))
    else:
        disc = qb * qb + 8.0 * qa
        if disc >= 0.0:
            sd = math.sqrt(disc)
            for sgn in (1.0, -1.0):
                t0 = (-qb + sgn * sd) / (2.0 * qa)
                if 0.0 < t0 <= t_max:
                    best = min(best, lval(t0))
    return best


def ln_eval_s99(
    r: float,
    s: int,
    er: float,
    tau_lo: float,
    use_s99: bool = True,
    E_mode: str = "min",
    t_max: float = 1.0,
) -> float:
    """
    Maximum over tau in [tau_lo, 1] of log(Q_S99(r, s, er, tau)).
    When use_s99=True: multiplies (1+2t)^r by ((1+2t)/(1+t)^2)^E * (1+t)^er.
    Checks endpoints plus 40-point grid in [tau_lo, 1.0] for interior convexity safety.
    """
    if not use_s99:
        E = 0.0
    elif E_mode == "min":
        E = min(max(r - s, 0.0), float(s))
    elif E_mode == "s":
        E = float(s)
    elif E_mode == "r_minus_s":
        E = max(r - s, 0.0)
    elif E_mode == "half_r":
        E = 0.5 * r
    else:
        raise ValueError(f"Unknown E_mode: {E_mode}")
    c2 = r + E
    c1 = -2.0 * E + er
    if tau_lo >= 1.0 - 1e-12:
        return ln_min_s99_at_tau(c2, c1, 1.0, t_max)
    best = ln_min_s99_at_tau(c2, c1, tau_lo, t_max)
    for k in range(1, 41):
        tau = tau_lo + (1.0 - tau_lo) * k / 40.0
        v = ln_min_s99_at_tau(c2, c1, tau, t_max)
        if v > best:
            best = v
    return best


def solve_pp_s99(
    tau_lo: float,
    ln_f1: Callable[[float], float],
    ln_fmu: Callable[[float], float],
    with_erad: bool,
    use_s99: bool = True,
    E_mode: str = "min",
) -> Tuple[float, float, float]:
    """
    Equal-Degree Goldbach / Prime Pairs (1+1) threshold balancing:
      Range 1: Q_1(th) (or Q_mu(th)), Range 2: Q_mu(t1), Range 3: S99 on L_2 = th*(1+t1) - 1.
    Returns (q_val, th, t1).
    """
    lo, hi = 0.40, 0.96
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        lq = ln_f1(mid)
        t1 = inv_ln_func(ln_fmu, lq)
        L2 = mid * (1.0 + t1) - 1.0
        if L2 <= 1e-7:
            lo = mid
            continue
        r = 1.0 + 1.0 / L2
        er = (1.0 / L2) if with_erad else 0.0
        if ln_eval_s99(r, 2, er, tau_lo, use_s99=use_s99, E_mode=E_mode) > lq:
            lo = mid
        else:
            hi = mid
    th = 0.5 * (lo + hi)
    lq = ln_f1(th)
    t1 = inv_ln_func(ln_fmu, lq)
    return math.exp(lq), th, t1


def solve_gb_s99(
    tau_lo: float,
    ln_f1: Callable[[float], float],
    with_erad: bool,
    use_s99: bool = True,
    E_mode: str = "min",
) -> Tuple[float, float, float]:
    """
    Strict Monic (n-1, n) Strong Binary Goldbach balancing Range 1 (theta),
    Grid 1 (L1 = th - beta, s=1), and Grid 2 (L2 = th + beta - 1, s=2).
    Returns (q_val, th, beta).
    """
    def opt_beta(th: float) -> Tuple[float, float]:
        blo = max(1.0 - th + 1e-7, 1e-7)
        bhi = th - 1e-7
        if blo >= bhi:
            return 1e99, 0.5
        for _ in range(55):
            bm = 0.5 * (blo + bhi)
            L1 = th - bm
            L2 = th + bm - 1.0
            er1 = (1.0 / L1) if with_erad else 0.0
            er2 = (1.0 / L2) if with_erad else 0.0
            g1 = ln_eval_s99(th / L1, 1, er1, tau_lo, use_s99=use_s99, E_mode=E_mode)
            g2 = ln_eval_s99(1.0 + 1.0 / L2, 2, er2, tau_lo, use_s99=use_s99, E_mode=E_mode)
            if g1 < g2:
                blo = bm
            else:
                bhi = bm
        bm = 0.5 * (blo + bhi)
        L1 = th - bm
        L2 = th + bm - 1.0
        er1 = (1.0 / L1) if with_erad else 0.0
        er2 = (1.0 / L2) if with_erad else 0.0
        val = max(
            ln_eval_s99(th / L1, 1, er1, tau_lo, use_s99=use_s99, E_mode=E_mode),
            ln_eval_s99(1.0 + 1.0 / L2, 2, er2, tau_lo, use_s99=use_s99, E_mode=E_mode),
        )
        return val, bm

    lo, hi = 0.501, 0.96
    for _ in range(65):
        mid = 0.5 * (lo + hi)
        if ln_f1(mid) < opt_beta(mid)[0]:
            lo = mid
        else:
            hi = mid
    th = 0.5 * (lo + hi)
    _, beta = opt_beta(th)
    return math.exp(ln_f1(th)), th, beta


def solve_pc_s99(
    tau_lo: float,
    ln_fmu: Callable[[float], float],
    with_erad: bool,
    use_s99: bool = True,
    E_mode: str = "min",
) -> Tuple[float, float]:
    """
    Prime-Shifted Chowla (PC) balancing Range 1 Q_mu(th) against Range 2 (r = 1 + 1/th, s=2).
    Returns (q_val, th).
    """
    lo, hi = 0.25, 0.96
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        lq = ln_fmu(mid)
        r = 1.0 + 1.0 / mid
        er = (1.0 / mid) if with_erad else 0.0
        if ln_eval_s99(r, 2, er, tau_lo, use_s99=use_s99, E_mode=E_mode) > lq:
            lo = mid
        else:
            hi = mid
    th = 0.5 * (lo + hi)
    return math.exp(ln_fmu(th)), th


def verify_section2_s99_and_issue1_table() -> Dict[str, float]:
    """Verify Sawin Lemma 8.2 and S99 reproduction of Issue #1 benchmark targets."""
    print("\n" + "=" * 98)
    print("SECTION 2: S99 POLAR REFINEMENT ((1+2t)/(1+t)^2), SAWIN LEMMA 8.2, & ISSUE #1 AUDIT")
    print("=" * 98)

    # Exact Sawin Lemma 8.2 at th = 1/2: ((3/2)^(3/2) / (1^1 * (1/2)^(1/2)))^4 = (27/4)^2 = 729/16 = 45.5625
    qmu_half = math.exp(ln_qmu_lem82(0.5))
    qmu_0913_pub = math.exp(ln_qmu_pub(0.913))
    qmu_0913_82 = math.exp(ln_qmu_lem82(0.913))
    s1_tau1 = math.exp(ln_eval_s99(2.0, 1, 0.0, 1.0, use_s99=True))
    s1_tau05 = math.exp(ln_eval_s99(2.0, 1, 0.0, 0.5, use_s99=True))
    assert abs(qmu_half - 729.0 / 16.0) < 1e-11
    assert abs(s1_tau1 - 729.0 / 16.0) < 1e-11
    assert next_prime_gt(s1_tau1) == 47
    assert next_prime_gt(s1_tau05) == 331

    print("\n[2.1] Exact Sawin Lemma 8.2 & Single Congruence (s = 1, m = L, r = 2, e_rad = 0):")
    print(f"  Q_mu^Lem82(1/2) = {qmu_half:.6f} = (27/4)^2 = 729/16 < 47 (exact match with S99 at tau=1: {s1_tau1:.6f})")
    print(f"  Q_mu at theta=0.913: pub = {qmu_0913_pub:.2f}  ->  Lem 8.2 = {qmu_0913_82:.2f}")
    print(f"  S99 at s=1, m=L, tau=1/2 (kappa = L/2): q = {s1_tau05:.4f} -> next prime = {next_prime_gt(s1_tau05)} (Issue #1: 331)")

    # Reproduce Issue #1 table under E = min(r-s, s) and compare E = r-s, E = 0.5*r
    pp_t1, _, _ = solve_pp_s99(0.5, ln_q1_pub, ln_qmu_pub, True)
    pp_t2, _, _ = solve_pp_s99(0.5, ln_q1_ex, ln_qmu_pub, True)
    pp_t2p, _, _ = solve_pp_s99(0.5, ln_q1_ex, ln_qmu_lem82, True)
    pf_t1, _, _ = solve_pp_s99(0.5, ln_q1_pub, ln_qmu_pub, False)
    pf_t2, _, _ = solve_pp_s99(0.5, ln_q1_ex, ln_qmu_pub, False)
    pf_t3p, _, _ = solve_pp_s99(0.5, ln_q1_ex, ln_qmu_lem82, False)
    gb_t1, _, _ = solve_gb_s99(0.5, ln_q1_pub, True)
    gb_t2, _, _ = solve_gb_s99(0.5, ln_q1_ex, True)
    gb_t3, _, _ = solve_gb_s99(0.5, ln_q1_ex, False)
    pc_t2p, _ = solve_pc_s99(0.5, ln_qmu_lem82, True)
    pc_t3p, _ = solve_pc_s99(0.5, ln_qmu_lem82, False)
    a_inf_pp, _, _ = solve_pp_s99(1.0 - 1.0 / 1163.0, ln_q1_ex, ln_qmu_lem82, False)
    a_inf_gb, _, _ = solve_gb_s99(1.0 - 1.0 / 1163.0, ln_q1_ex, False)

    issue1_rows = [
        ("s=1 (m=L, tau=1/2)", s1_tau05, 331),
        ("1+1 mov Tier 1 (Q1_pub, Qmu_pub)", pp_t1, 3847),
        ("1+1 mov Tier 2 (Q1_ex, Qmu_pub)", pp_t2, 3617),
        ("1+1 mov Tier 2+ (Q1_ex, Qmu_82)", pp_t2p, 3607),
        ("1+1 fix Tier 1 (Q1_pub, Qmu_pub, er=0)", pf_t1, 2557),
        ("1+1 fix Tier 2 (Q1_ex, Qmu_pub, er=0)", pf_t2, 2377),
        ("1+1 Tier 3+* (er=0, Q1_ex, Qmu_82)", pf_t3p, 2371),
        ("GB (n-1,n) Tier 1 (Q1_pub, mov)", gb_t1, 5953),
        ("GB (n-1,n) Tier 2 (Q1_ex, mov)", gb_t2, 5669),
        ("GB (n-1,n) Tier 3* (Q1_ex, er=0)", gb_t3, 2999),
        ("PC Tier 2+ (Qmu_82, mov)", pc_t2p, 787),
        ("PC Tier 3+* (Qmu_82, er=0)", pc_t3p, 479),
        ("alpha(p->1163) 1+1 Tier 3+* (er=0)", a_inf_pp, 1163),
        ("alpha(p->1163) GB Tier 3* (er=0)", a_inf_gb, 1163),
    ]

    print("\n[2.2] Issue #1 Benchmark Reconstruction (E = min(r - s, s), t_max = 1):")
    print(f"  {'Target Case':<40s} | {'S99 Value':>10s} {'Next Prime':>10s} | {'Issue #1':>10s} {'Rel Diff':>9s}")
    print("  " + "-" * 90)
    for label, val, ref in issue1_rows:
        np_val = next_prime_gt(val)
        rel = 100.0 * (val - ref) / ref
        assert abs(rel) < 2.5, f"Unexpected deviation on {label}: {val} vs {ref}"
        print(f"  {label:<40s} | {val:10.2f} {np_val:10d} | {ref:10d} {rel:+8.2f}%")

    print("\n  Per-characteristic alpha(p) = 1 - 1/p check on 1+1 Tier 3+* & GB Tier 3*:")
    for p_chk in (3, 5, 7, 11, 13, 31, 37, 1163):
        tau_p = 1.0 - 1.0 / p_chk
        vp, _, _ = solve_pp_s99(tau_p, ln_q1_ex, ln_qmu_lem82, False)
        vg, _, _ = solve_gb_s99(tau_p, ln_q1_ex, False)
        ap, pap = min_prime_power_gt(p_chk, vp)
        ag, pag = min_prime_power_gt(p_chk, vg)
        print(
            f"    p={p_chk:4d} (tau={tau_p:.5f}): PP_3+*={vp:7.1f} (min p^a={p_chk}^{ap}={pap}), "
            f"GB_3*={vg:7.1f} (min p^a={p_chk}^{ag}={pag})"
        )

    return {
        "s1_tau05": s1_tau05,
        "pp_t1": pp_t1,
        "pp_t2": pp_t2,
        "pp_t2p": pp_t2p,
        "pf_t3p": pf_t3p,
        "gb_t1": gb_t1,
        "gb_t2": gb_t2,
        "gb_t3": gb_t3,
        "pc_t2p": pc_t2p,
        "pc_t3p": pc_t3p,
        "a_inf_pp": a_inf_pp,
        "a_inf_gb": a_inf_gb,
    }


def run_section3_combined_frontier(opp_list: List[int]) -> List[Tuple[str, float, int]]:
    """
    Combine OddQSylvesterCert (Candidate 2A: rho = s(1 + 1/eta)) + S99 + S110 (alpha = 1)
    across Short-Interval Chowla, PP (1+1), Strong GB (n-1,n), PC, and Smooth-Collar [0, 1/2-delta]^2.
    Returns list of milestone (name, float_q, next_prime_q) for Section 4 odd-prime-power audit.
    """
    print("\n" + "=" * 98)
    print("SECTION 3: COMBINED CANDIDATE 2A (OddQSylvesterCert) + S99 + S110 (alpha = 1) FRONTIER AUDIT")
    print("=" * 98)

    milestones: List[Tuple[str, float, int]] = []

    # 3.1 Short-Interval s-Point Chowla
    print("\n[3.1] Short-Interval s-Point Chowla (deg w < L = eta*n):")
    print("  - Segre O(1,1) Standard: rho = 2*s/eta; Candidate 2A (OddQSylvesterCert): rho = s*(1 + 1/eta).")
    print("  - Pure S83 / T-inv S99: r = s/eta, er = 0 (since rad(T^{n-L+1}) = T has deg 1 = o(n)).")
    print(
        f"  {'(s, eta)':<12s} | {'Std(exp=4)':>12s} {'2A(exp=4)':>11s} {'2A(p3,exp3)':>11s} {'2A(S110,e2)':>11s} | "
        f"{'S83(t=.5)':>9s} {'S99(t=.5)':>9s} {'S99(t=2/3)':>10s} {'S99+S110':>9s}"
    )
    print("  " + "-" * 106)
    si_cases = [
        (1, 0.5, "s=1, eta=1/2"),
        (2, 0.5, "s=2, eta=1/2"),
        (1, 0.25, "s=1, eta=1/4"),
        (2, 0.25, "s=2, eta=1/4"),
        (1, 0.125, "s=1, eta=1/8"),
    ]
    for s, eta, lbl in si_cases:
        rho_std = 2.0 * s / eta
        rho_2a = s * (1.0 + 1.0 / eta)
        ln_Lstd = ln_lambda1(rho_std)
        ln_L2a = ln_lambda1(rho_2a)
        q_std_4 = math.exp(4.0 * ln_Lstd)
        q_2a_4 = math.exp(4.0 * ln_L2a)
        q_2a_3 = math.exp(3.0 * ln_L2a)
        q_2a_2 = math.exp(2.0 * ln_L2a)
        r_s = s / eta
        q_s83_5 = math.exp(ln_eval_s99(r_s, s, 0.0, 0.5, use_s99=False))
        q_s99_5 = math.exp(ln_eval_s99(r_s, s, 0.0, 0.5, use_s99=True))
        q_s99_23 = math.exp(ln_eval_s99(r_s, s, 0.0, 2.0 / 3.0, use_s99=True))
        q_s99_1 = math.exp(ln_eval_s99(r_s, s, 0.0, 1.0, use_s99=True))
        if (s, eta) == (1, 0.5):
            assert abs(q_std_4 - 2755842.83) < 0.2
            assert abs(q_2a_4 - 794968.52) < 0.2
            assert abs(q_s99_1 - 45.5625) < 1e-8
            assert next_prime_gt(q_s99_1) == 47
        print(
            f"  {lbl:<12s} | {q_std_4:12.1f} {q_2a_4:11.1f} {q_2a_3:11.1f} {q_2a_2:11.1f} | "
            f"{q_s83_5:9.1f} {q_s99_5:9.1f} {q_s99_23:10.1f} {q_s99_1:9.2f}"
        )
        if (s, eta) == (1, 0.5):
            milestones.append(("SI (1, 1/2) Cand-2A exp=4", q_2a_4, next_prime_gt(q_2a_4)))
            milestones.append(("SI (1, 1/2) Cand-2A + S110", q_2a_2, next_prime_gt(q_2a_2)))
            milestones.append(("SI (1, 1/2) S99 (tau=1/2)", q_s99_5, next_prime_gt(q_s99_5)))
            milestones.append(("SI (1, 1/2) S99 + S110 (tau=1)", q_s99_1, next_prime_gt(q_s99_1)))
        elif (s, eta) == (2, 0.5):
            milestones.append(("SI (2, 1/2) S99 + S110 (tau=1)", q_s99_1, next_prime_gt(q_s99_1)))
        elif (s, eta) == (1, 0.25):
            milestones.append(("SI (1, 1/4) S99 + S110 (tau=1)", q_s99_1, next_prime_gt(q_s99_1)))

    # 3.2 PP (1+1), Strong Goldbach (n-1, n), and PC under tau = 1/2, 2/3, 1 (S110)
    print("\n[3.2] Equal-Degree Goldbach (1+1), Strong Monic (n-1, n) Goldbach, & Prime-Shifted Chowla:")
    print("  Note: Q_1^ex and Q_mu^Lem82 already use alpha = 1 in Ranges 1 & 2, so S110 (tau = 1) unifies Range 3.")
    print(f"  {'Problem & Tier':<42s} | {'tau=1/2 (prov)':>14s} | {'tau=2/3 (p=3)':>14s} | {'tau=1 (S110)':>14s}")
    print("  " + "-" * 94)

    table_32 = [
        ("1+1 mov Tier 1 (Q1_pub, Qmu_pub, er=mov)",
         solve_pp_s99(0.5, ln_q1_pub, ln_qmu_pub, True)[0],
         solve_pp_s99(2/3, ln_q1_pub, ln_qmu_pub, True)[0],
         solve_pp_s99(1.0, ln_q1_pub, ln_qmu_pub, True)[0]),
        ("1+1 mov Tier 2+ (Q1_ex, Qmu_82, er=mov)",
         solve_pp_s99(0.5, ln_q1_ex, ln_qmu_lem82, True)[0],
         solve_pp_s99(2/3, ln_q1_ex, ln_qmu_lem82, True)[0],
         solve_pp_s99(1.0, ln_q1_ex, ln_qmu_lem82, True)[0]),
        ("1+1 mov full-Qmu (Qmu_82, Qmu_82, er=mov)",
         solve_pp_s99(0.5, ln_qmu_lem82, ln_qmu_lem82, True)[0],
         solve_pp_s99(2/3, ln_qmu_lem82, ln_qmu_lem82, True)[0],
         solve_pp_s99(1.0, ln_qmu_lem82, ln_qmu_lem82, True)[0]),
        ("1+1 fix Tier 2+ (Q1_ex, Qmu_82, er=0)",
         solve_pp_s99(0.5, ln_q1_ex, ln_qmu_lem82, False)[0],
         solve_pp_s99(2/3, ln_q1_ex, ln_qmu_lem82, False)[0],
         solve_pp_s99(1.0, ln_q1_ex, ln_qmu_lem82, False)[0]),
        ("1+1 fix full-Qmu (Qmu_82, Qmu_82, er=0)",
         solve_pp_s99(0.5, ln_qmu_lem82, ln_qmu_lem82, False)[0],
         solve_pp_s99(2/3, ln_qmu_lem82, ln_qmu_lem82, False)[0],
         solve_pp_s99(1.0, ln_qmu_lem82, ln_qmu_lem82, False)[0]),
        ("Strong GB (n-1,n) Tier 2 (Q1_ex, mov)",
         solve_gb_s99(0.5, ln_q1_ex, True)[0],
         solve_gb_s99(2/3, ln_q1_ex, True)[0],
         solve_gb_s99(1.0, ln_q1_ex, True)[0]),
        ("Strong GB (n-1,n) Tier 3* (Q1_ex, er=0)",
         solve_gb_s99(0.5, ln_q1_ex, False)[0],
         solve_gb_s99(2/3, ln_q1_ex, False)[0],
         solve_gb_s99(1.0, ln_q1_ex, False)[0]),
        ("Strong GB (n-1,n) full-Qmu (Qmu_82, mov)",
         solve_gb_s99(0.5, ln_qmu_lem82, True)[0],
         solve_gb_s99(2/3, ln_qmu_lem82, True)[0],
         solve_gb_s99(1.0, ln_qmu_lem82, True)[0]),
        ("Strong GB (n-1,n) full-Qmu (Qmu_82, er=0)",
         solve_gb_s99(0.5, ln_qmu_lem82, False)[0],
         solve_gb_s99(2/3, ln_qmu_lem82, False)[0],
         solve_gb_s99(1.0, ln_qmu_lem82, False)[0]),
        ("Prime-Shifted Chowla Tier 2+ (Qmu_82, mov)",
         solve_pc_s99(0.5, ln_qmu_lem82, True)[0],
         solve_pc_s99(2/3, ln_qmu_lem82, True)[0],
         solve_pc_s99(1.0, ln_qmu_lem82, True)[0]),
        ("Prime-Shifted Chowla Tier 3+* (Qmu_82, er=0)",
         solve_pc_s99(0.5, ln_qmu_lem82, False)[0],
         solve_pc_s99(2/3, ln_qmu_lem82, False)[0],
         solve_pc_s99(1.0, ln_qmu_lem82, False)[0]),
    ]
    for lbl, v5, v23, v1 in table_32:
        p5, p23, p1 = next_prime_gt(v5), next_prime_gt(v23), next_prime_gt(v1)
        print(f"  {lbl:<42s} | {v5:7.1f}({p5:4d}) | {v23:7.1f}({p23:4d}) | {v1:7.1f}({p1:4d})")
        if "1+1 mov Tier 2+" in lbl:
            milestones.append(("1+1 mov Tier 2+ + S110", v1, p1))
        elif "1+1 mov full-Qmu" in lbl:
            milestones.append(("1+1 mov full-Qmu + S110", v1, p1))
        elif "1+1 fix full-Qmu" in lbl:
            milestones.append(("1+1 fix full-Qmu + S110", v1, p1))
        elif "Strong GB (n-1,n) Tier 2 (" in lbl:
            milestones.append(("GB (n-1,n) Tier 2 + S110", v1, p1))
        elif "Strong GB (n-1,n) full-Qmu (Qmu_82, mov)" in lbl:
            milestones.append(("GB (n-1,n) full-Qmu mov + S110", v1, p1))
        elif "Prime-Shifted Chowla Tier 2+" in lbl:
            milestones.append(("PC mov + S110", v1, p1))

    # 3.3 Smooth-Collar [0, 1/2 - delta]^2 Corner Thresholds
    print("\n[3.3] Smooth-Collar [0, 1/2 - delta]^2 Corner Ceilings (s = 2, L_min = 2*delta*n, n_i = (1/2+delta)n):")
    print("  Reduced cell ratio r = (1 + 2*delta)/(2*delta) = 1 + 1/(2*delta); Segre rho_HE = (1 + 2*delta)/delta.")
    print(
        f"  {'delta':>6s} | {'Segre(exp4)':>12s} {'Segre+S110':>11s} | "
        f"{'S99(er=0,.5)':>12s} {'S99+S110(0)':>11s} | "
        f"{'S99(mov,.5)':>12s} {'S99+S110(m)':>11s} | {'W0p(p=3,2R)':>11s}"
    )
    print("  " + "-" * 102)
    for delta in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.499):
        rho_he = (1.0 + 2.0 * delta) / delta
        r_red = (1.0 + 2.0 * delta) / (2.0 * delta)
        er_mov = 1.0 / (2.0 * delta)
        ln_Lh = ln_lambda1(rho_he)
        q_he4 = math.exp(4.0 * ln_Lh)
        q_he2 = math.exp(2.0 * ln_Lh)
        q_s0_5 = math.exp(ln_eval_s99(r_red, 2, 0.0, 0.5, True))
        q_s0_1 = math.exp(ln_eval_s99(r_red, 2, 0.0, 1.0, True))
        q_sm_5 = math.exp(ln_eval_s99(r_red, 2, er_mov, 0.5, True))
        q_sm_1 = math.exp(ln_eval_s99(r_red, 2, er_mov, 1.0, True))
        _, q_w0 = katz_w0perp_float(3.0 / delta, 2)
        print(
            f"  {delta:6.3f} | {q_he4:12.1f} {q_he2:11.1f} | "
            f"{q_s0_5:12.1f} {q_s0_1:11.1f} | "
            f"{q_sm_5:12.1f} {q_sm_1:11.1f} | {q_w0:11.1f}"
        )
        if abs(delta - 0.05) < 1e-9:
            milestones.append(("Collar d=0.05 S99 (er=0, tau=.5)", q_s0_5, next_prime_gt(q_s0_5)))
            milestones.append(("Collar d=0.05 S99 (mov, tau=.5)", q_sm_5, next_prime_gt(q_sm_5)))
            milestones.append(("Collar d=0.05 S99+S110 (er=0)", q_s0_1, next_prime_gt(q_s0_1)))
            milestones.append(("Collar d=0.05 S99+S110 (mov)", q_sm_1, next_prime_gt(q_sm_1)))
    return milestones


def run_section4_remaining_odd_prime_powers(
    opp_list: List[int],
    bench: Dict[str, float],
    new_milestones: List[Tuple[str, float, int]],
) -> None:
    """Count exact remaining odd prime powers q = p^a < Q_0 across historical and new frontiers."""
    print("\n" + "=" * 98)
    print("SECTION 4: EXACT REMAINING ODD PRIME POWERS q = p^a < Q_0 (p >= 3, a >= 1)")
    print("=" * 98)

    # Known exact counts verified independently
    assert count_lt(opp_list, 2371) == 373
    assert count_lt(opp_list, 1163) == 207
    assert count_lt(opp_list, 331) == 75
    assert count_lt(opp_list, 243) == 60
    assert count_lt(opp_list, 47) == 16

    published_baselines: List[Tuple[str, float]] = [
        ("Sawin (2024) 1+1 baseline", 27435716.0),
        ("GWX (2026) Strong GB (n-1,n) baseline", 7936316.0),
        ("GWX (2026) 1+1 baseline", 6044486.0),
        ("Standard Segre Short-Interval (1, 1/2)", 2755843.0),
        ("OddQSylvesterCert 2A Short-Int (1, 1/2)", 794969.0),
        ("Issue #1 Strong GB Tier 1 (mov)", 5953.0),
        ("Issue #1 Strong GB Tier 2 (mov)", 5669.0),
        ("Issue #1 1+1 Tier 1 (mov)", 3847.0),
        ("Issue #1 1+1 Tier 2+ (mov, Lem 8.2)", 3607.0),
        ("Issue #1 Strong GB Tier 3* (er=0)", 2999.0),
        ("Issue #1 1+1 Tier 3+* (er=0)", 2371.0),
        ("Issue #1 alpha(p) PP/GB Target", 1163.0),
        ("Issue #1 PC Tier 2+ (mov)", 787.0),
        ("Issue #1 PC Tier 3+* (er=0)", 479.0),
        ("Issue #1 S99 s=1 (m=L, tau=1/2)", 331.0),
        ("p=3 W_0^perp Katz 1-row bonus (729/4)", 243.0),
        ("Sawin Lem 8.2 / S99+S110 s=1 ((27/4)^2)", 47.0),
    ]

    print("\n[4.1] Historical & Issue #1 Frontier Odd Prime-Power Counts (q < Q_0):")
    print(f"  {'Frontier':<42s} | {'Q_0':>12s} | {'Odd p^a < Q_0':>14s} | {'Primes < Q_0':>13s}")
    print("  " + "-" * 89)
    primes_only = [q for q in opp_list if is_prime_int(q)]
    for lbl, q0 in published_baselines:
        c_all = count_lt(opp_list, q0)
        c_pr = count_lt(primes_only, q0)
        print(f"  {lbl:<42s} | {int(q0):12,d} | {c_all:14,d} | {c_pr:13,d}")

    print("\n[4.2] New Combined (Candidate 2A + S99 + S110 / Collar) Frontier Counts:")
    print(f"  {'Frontier':<42s} | {'Real Q_0':>10s} {'p_0':>7s} | {'q < Q_0':>9s} {'q < p_0':>9s}")
    print("  " + "-" * 86)
    for lbl, qreal, p0 in new_milestones:
        c_real = count_lt(opp_list, qreal)
        c_p0 = count_lt(opp_list, float(p0))
        print(f"  {lbl:<42s} | {qreal:10.2f} {p0:7d} | {c_real:9,d} {c_p0:9,d}")


def main() -> None:
    t0 = time.perf_counter()
    verify_section1_arithmetic_and_generalization()
    bench = verify_section2_s99_and_issue1_table()
    opp_list = build_odd_prime_power_list(27_500_000)
    milestones = run_section3_combined_frontier(opp_list)
    run_section4_remaining_odd_prime_powers(opp_list, bench, milestones)
    elapsed = time.perf_counter() - t0
    print(f"\nALL ASSERTIONS PASSED in {elapsed:.3f}s.")


if __name__ == "__main__":
    main()
