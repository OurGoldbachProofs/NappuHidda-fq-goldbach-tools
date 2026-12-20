"""Standardized parity-adversary generators and factorization-leakage audit helper.

Author: nap
Pure Python 3.10+ standard library; zero third-party dependencies.
"""

from __future__ import annotations

import inspect
import math
import random
from typing import Callable

from .fast_arith import FastArithTable


def f2_liouville(
    n_target: int,
    m: int,
    table: FastArithTable,
) -> float:
    """Canonical Goldbach parity adversary f_2(m) = (1 + lambda(N - m)) * Lambda(m).

    Vanishes identically at every prime p = N - m (leaving only even prime powers),
    while staying close to true Lambda on low-modulus Type-I averages.
    """
    rem = n_target - m
    if m < 1 or rem < 1:
        return 0.0
    return (1.0 + table.liouville(rem)) * table.von_mangoldt(m)


def even_omega_mask(m: int, table: FastArithTable) -> float:
    """M1' parity adversary mask a*(m) = 1 + lambda(m) (2 on even Omega, 0 on primes/odd Omega)."""
    if m < 1:
        return 0.0
    return float(1 + table.liouville(m))


def bilin_chi_lambda(
    u: int,
    v: int,
    table: FastArithTable,
    chi_fn: Callable[[int], float] | None = None,
) -> float:
    """Bilinear rank-1 parity spike 1 + chi(u) * chi(v) * lambda(u) * lambda(v).

    Default chi_fn(x) = 1.0 yields the canonical (1 + lambda(u)*lambda(v)) spike.
    """
    if u < 1 or v < 1:
        return 0.0
    base = float(table.liouville(u) * table.liouville(v))
    if chi_fn is not None:
        base *= float(chi_fn(u)) * float(chi_fn(v))
    return 1.0 + base


def random_phase_control(
    indices: list[int],
    seed: int = 42,
    scale: float = 1.0,
) -> dict[int, float]:
    """Deterministic Rademacher +/-scale control dictionary keyed by index."""
    rng = random.Random(seed)
    return {idx: (scale if rng.getrandbits(1) else -scale) for idx in indices}


_LEAKY_MARKERS: tuple[str, ...] = (
    "spf[",
    "is_prime(",
    "is_prime_power(",
    "liouville(",
    "omega_big(",
    ".omega(",
    ".mu(",
    "von_mangoldt(",
    "factorize(",
)


def check_factorization_leakage(
    weight_fn: Callable[[int, int], float],
    target_n: int,
    table: FastArithTable,
    q_modulus: int = 210,
    max_probe: int = 2000,
) -> dict:
    """Audit whether a candidate reflection weight w(N, p) leaks factorization of m = N - p.

    Checks two independent signals:
      1. Behavioral residue-class invariance: genuine pure p-side / congruence-only
         weights (mod q_modulus) take identical values whenever p1 = p2 (mod q_modulus);
         if primes p sharing a residue class mod q_modulus yield different weights OR
         strong separation between prime m = N-p and even-Omega composite m = N-p,
         we flag behavioral dependence on m's factorization (note smooth pure-p weights
         like log(p) vary with p monotonically and are flagged separately from prime/composite jumps).
      2. Static source-marker hint (when inspect.getsource succeeds): warns if the
         function calls factorization primitives on m.
    """
    if target_n < 10 or (target_n & 1) != 0:
        raise ValueError("target_n must be an even integer >= 10")
    upper = min(target_n - 2, max_probe)

    prime_m_vals: list[float] = []
    even_m_vals: list[float] = []
    odd_comp_m_vals: list[float] = []
    by_res: dict[int, set[float]] = {}
    res_groups: dict[int, tuple[list[float], list[float], list[float]]] = {}

    for p in range(2, upper + 1):
        m = target_n - p
        if m < 2:
            continue
        w = float(weight_fn(target_n, p))
        r = p % q_modulus
        if math.gcd(m, q_modulus) == 1:
            by_res.setdefault(r, set()).add(round(w, 12))
        grp = res_groups.setdefault(r, ([], [], []))
        if table.is_prime(m):
            prime_m_vals.append(w)
            grp[0].append(w)
        elif (table.omega_big(m) & 1) == 0:
            even_m_vals.append(w)
            grp[1].append(w)
        else:
            odd_comp_m_vals.append(w)
            grp[2].append(w)

    def _stats(xs: list[float]) -> tuple[float, float]:
        if not xs:
            return 0.0, 0.0
        mean = sum(xs) / len(xs)
        var = sum((x - mean) ** 2 for x in xs) / len(xs)
        return mean, math.sqrt(var)

    mu_p, sd_p = _stats(prime_m_vals)
    mu_e, sd_e = _stats(even_m_vals)
    mu_o, sd_o = _stats(odd_comp_m_vals)

    def _z_gap(m1: float, s1: float, n1: int, m2: float, s2: float, n2: int) -> float:
        if n1 < 5 or n2 < 5:
            return 0.0
        se = math.sqrt((s1 * s1) / n1 + (s2 * s2) / n2)
        return abs(m1 - m2) / se if se > 0 else (float("inf") if abs(m1 - m2) > 1e-12 else 0.0)

    # Within-residue-class demeaned z-score:
    # For any pure congruence weight f(p mod q_modulus), every residue class has constant w,
    # so w - mean_r == 0 identically (zero gap!). Any dependence on m's factorization survives
    # demeaning and pools cleanly across all residue classes even for large q_modulus (e.g. 210).
    res_means: dict[int, float] = {}
    for r, (gp, ge, go) in res_groups.items():
        all_r = gp + ge + go
        if all_r:
            res_means[r] = sum(all_r) / len(all_r)

    dm_p: list[float] = []
    dm_e: list[float] = []
    dm_o: list[float] = []
    for r, (gp, ge, go) in res_groups.items():
        mr = res_means[r]
        if len(gp) + len(ge) + len(go) < 2:
            continue
        dm_p.extend(v - mr for v in gp)
        dm_e.extend(v - mr for v in ge)
        dm_o.extend(v - mr for v in go)

    mp_d, sp_d = _stats(dm_p)
    me_d, se_d = _stats(dm_e)
    mo_d, so_d = _stats(dm_o)
    z_prime_vs_even = _z_gap(mp_d, sp_d, len(dm_p), me_d, se_d, len(dm_e))
    z_prime_vs_odd = _z_gap(mp_d, sp_d, len(dm_p), mo_d, so_d, len(dm_o))
    non_const_residues = sum(1 for vals in by_res.values() if len(vals) > 1)

    source_hits: list[str] = []
    try:
        src = inspect.getsource(weight_fn)
        for mk in _LEAKY_MARKERS:
            if mk in src:
                source_hits.append(mk)
    except (OSError, TypeError):
        pass

    reasons: list[str] = []
    if z_prime_vs_even >= 4.0:
        reasons.append(f"behavioral_prime_vs_even_omega_gap (z={z_prime_vs_even:.2f})")
    if z_prime_vs_odd >= 4.0:
        reasons.append(f"behavioral_prime_vs_odd_comp_gap (z={z_prime_vs_odd:.2f})")
    if source_hits:
        reasons.append(f"source_factorization_markers={source_hits}")

    leaked = bool(reasons)
    if z_prime_vs_even >= 4.0 or z_prime_vs_odd >= 4.0:
        risk_level = "HIGH_LEAK"
    elif source_hits:
        risk_level = "REVIEW_SOURCE_MARKER"
    elif non_const_residues > 0:
        risk_level = "CLEAN_NON_PERIODIC"
    else:
        risk_level = "CLEAN_CONGRUENCE"

    return {
        "leaked": leaked,
        "risk_level": risk_level,
        "reasons": reasons,
        "target_n": target_n,
        "q_modulus": q_modulus,
        "non_const_residue_classes": non_const_residues,
        "counts": {
            "prime_m": len(prime_m_vals),
            "even_omega_m": len(even_m_vals),
            "odd_comp_m": len(odd_comp_m_vals),
        },
        "means": {
            "prime_m": round(mu_p, 6),
            "even_omega_m": round(mu_e, 6),
            "odd_comp_m": round(mu_o, 6),
        },
        "z_prime_vs_even": round(z_prime_vs_even, 3) if math.isfinite(z_prime_vs_even) else "inf",
        "z_prime_vs_odd": round(z_prime_vs_odd, 3) if math.isfinite(z_prime_vs_odd) else "inf",
        "source_markers": source_hits,
    }
