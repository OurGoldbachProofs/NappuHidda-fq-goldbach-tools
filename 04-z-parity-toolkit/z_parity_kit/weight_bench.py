"""Tool 1: Anti-self-deception weight and parity-control benchmark suite.

Author: nap
Evaluates candidate weights on:
  1. Factorization leakage / circularity flag (reads m = N - p factorization?)
  2. Exact (T_w, B_w, G_w), endpoint prime loss, B_w/T_w extremes & N mod 3 split
  3. Rough even-Omega parity control at delta in {0.15, 0.25} with pooled variance,
     finite-population correction, 5-sigma threshold, and log-scale slope
  4. M1' parity adversary blind test (a*(n) = 1 + lambda(n), zero primes)
  5. Same-weight lower-bound applicability warning (w != 1 invalidates w=1 bounds)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .sieve_core import PUBLIC_SAMPLES, SpfSieve


@dataclass(frozen=True)
class WeightSpec:
    """Metadata and callable for a candidate reflection weight w_N(p)."""

    name: str
    description: str
    reads_m_factorization: bool
    is_unit_weight: bool
    is_binary: bool
    fn: Callable[[SpfSieve, int, int, int, int, set[int]], float]


def _make_endpoint_set(sieve: SpfSieve, n: int, z: int) -> set[int]:
    """E_z(N) = {N - q : q <= z prime, q not dividing N, N - q prime}."""
    eps: set[int] = set()
    for q in sieve.primes:
        if q > z:
            break
        if n % q != 0 and n - q >= 2 and sieve.is_prime(n - q):
            eps.add(n - q)
    return eps


def _make_q_product(sieve: SpfSieve, n: int, z: int) -> int:
    q_prod = 1
    for q in sieve.primes:
        if q > z:
            break
        if n % q != 0:
            q_prod *= q
    return q_prod


def _w_unit(sieve: SpfSieve, n: int, p: int, q_prod: int, z: int, eps: set[int]) -> float:
    return 1.0


def _w_mod210(sieve: SpfSieve, n: int, p: int, q_prod: int, z: int, eps: set[int]) -> float:
    m = n - p
    return 1.0 if math.gcd(m, q_prod) == 1 else 0.0


def _w_mod210_ep(sieve: SpfSieve, n: int, p: int, q_prod: int, z: int, eps: set[int]) -> float:
    m = n - p
    # Correct membership check: p in E_z(N) <=> m = q <= z (prime, q not | N, p prime).
    return 1.0 if (math.gcd(m, q_prod) == 1 or p in eps) else 0.0


def _w_c5_mu_z(sieve: SpfSieve, n: int, p: int, q_prod: int, z: int, eps: set[int]) -> float:
    m = n - p
    return 1.0 if (math.gcd(m, q_prod) == 1 or p in eps) else 0.0


def _w_log_p(sieve: SpfSieve, n: int, p: int, q_prod: int, z: int, eps: set[int]) -> float:
    return math.log(p) / math.log(n)


def _w_leaky_lambda_m(sieve: SpfSieve, n: int, p: int, q_prod: int, z: int, eps: set[int]) -> float:
    m = n - p
    ok, base = sieve.is_prime_power(m)
    return (math.log(base) / math.log(n)) if ok else 0.0


def _w_richert_m(sieve: SpfSieve, n: int, p: int, q_prod: int, z: int, eps: set[int]) -> float:
    m = n - p
    if n % 3 != 0 and m % 3 == 0:
        return 0.0
    z0 = max(2, int(n ** 0.15))
    y1 = max(z0 + 1, int(n ** (1.0 / 3.0)))
    if sieve.spf[m] <= z0:
        return 0.0
    x = m
    penalty = 0
    spf = sieve.spf
    while x > 1:
        q = spf[x]
        if z0 <= q < y1:
            penalty += 1
        x //= q
    return max(0.0, 1.0 - 0.5 * penalty)


def build_builtin_weights() -> list[WeightSpec]:
    return [
        WeightSpec("unit", "w(p) = 1 (baseline)", False, True, True, _w_unit),
        WeightSpec("mod210", "Q=210 residue avoidance (no endpoints)", False, False, True, _w_mod210),
        WeightSpec("mod210_endpoint", "Q=210 avoidance + keep p in E_210(N)", False, False, True, _w_mod210_ep),
        WeightSpec("c5_mu_z", "z=floor((ln N)^2) small-prime mask + p in E_z(N)", False, False, True, _w_c5_mu_z),
        WeightSpec("log_p", "pure p-side weight log(p)/log(N)", False, False, False, _w_log_p),
        WeightSpec("leaky_lambda_m", "[NEGATIVE EXAMPLE] Lambda(N-p)/log(N) (circular!)", True, False, False, _w_leaky_lambda_m),
        WeightSpec("richert_m", "[NEGATIVE EXAMPLE] mod-3 + Richert penalty on m", True, False, False, _w_richert_m),
    ]


def _params_for_weight(sieve: SpfSieve, spec: WeightSpec, n: int) -> tuple[int, int, set[int]]:
    if spec.name in ("mod210", "mod210_endpoint"):
        z = 7
        return _make_q_product(sieve, n, z), z, (_make_endpoint_set(sieve, n, z) if spec.name == "mod210_endpoint" else set())
    if spec.name == "c5_mu_z":
        z = max(2, int(math.log(n) ** 2))
        return _make_q_product(sieve, n, z), z, _make_endpoint_set(sieve, n, z)
    return 1, 1, set()


def _ols_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return (num / den) if den > 0 else 0.0


def evaluate_weight(sieve: SpfSieve, spec: WeightSpec, samples: list[int], control_grid: list[int]) -> dict:
    """Run the 5-item anti-self-deception checkup on one weight."""
    sample_rows = []
    max_ratio = -1.0
    min_ratio = 2.0
    total_g_loss = 0.0
    mod3_max: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    lost_points = []

    for n in samples:
        q_prod, z, eps = _params_for_weight(sieve, spec, n)
        tw = bw = gw = 0.0
        g_raw = 0
        lost_m: list[int] = []
        for p in sieve.primes:
            if p > n - 2:
                break
            m = n - p
            w = spec.fn(sieve, n, p, q_prod, z, eps)
            spf_m = sieve.spf[m]
            if spf_m == m:
                g_raw += 1
                gw += w
                tw += w
                if w == 0.0:
                    lost_m.append(m)
            else:
                rem = m // spf_m
                if sieve.spf[rem] == rem:
                    bw += w
                    tw += w
        ratio = (bw / tw) if tw > 0 else 0.0
        g_loss = g_raw - gw
        total_g_loss += abs(g_loss)
        if lost_m:
            lost_points.append({"n": n, "lost_m": lost_m})
        max_ratio = max(max_ratio, ratio)
        min_ratio = min(min_ratio, ratio)
        r3 = n % 3
        if ratio > mod3_max[r3]:
            mod3_max[r3] = ratio
        sample_rows.append({
            "n": n, "t_w": round(tw, 4), "b_w": round(bw, 4), "g_w": round(gw, 4),
            "b_over_t": round(ratio, 6), "g_loss": round(g_loss, 4),
        })

    # Rough even-Omega parity control at delta in {0.15, 0.25}
    controls: dict[str, dict] = {}
    for delta in (0.15, 0.25):
        xs: list[float] = []
        deltas: list[float] = []
        zs: list[float] = []
        pos_5sig = 0
        neg_5sig = 0
        last_detail = None
        for n in control_grid:
            q_prod, z, eps = _params_for_weight(sieve, spec, n)
            y = max(2, int(n ** delta))
            p_vals: list[float] = []
            r_vals: list[float] = []
            for k in range(2, n - 1):
                w = spec.fn(sieve, n, k, q_prod, z, eps)
                if sieve.is_prime(k):
                    p_vals.append(w)
                elif sieve.spf[k] > y and (sieve.omega_big(k) % 2 == 0):
                    r_vals.append(w)
            n_p, n_r = len(p_vals), len(r_vals)
            if n_p < 5 or n_r < 5:
                continue
            m_p = sum(p_vals) / n_p
            m_r = sum(r_vals) / n_r
            diff = m_p - m_r
            n_tot = n_p + n_r
            if spec.is_binary:
                p_bar = (sum(p_vals) + sum(r_vals)) / n_tot
                var_pool = p_bar * (1.0 - p_bar)
            else:
                mu_all = (sum(p_vals) + sum(r_vals)) / n_tot
                var_pool = (sum((v - mu_all) ** 2 for v in p_vals) + sum((v - mu_all) ** 2 for v in r_vals)) / n_tot
            sigma = math.sqrt(var_pool * (n_tot / (n_tot - 1)) * (1.0 / n_p + 1.0 / n_r)) if var_pool > 0 else 0.0
            z_score = (diff / sigma) if sigma > 0 else 0.0
            if z_score > 5.0:
                pos_5sig += 1
            elif z_score < -5.0:
                neg_5sig += 1
            xs.append(math.log(n))
            deltas.append(diff)
            zs.append(z_score)
            last_detail = {
                "n": n, "n_p": n_p, "n_r": n_r,
                "mean_p": round(m_p, 6), "mean_r": round(m_r, 6),
                "delta": round(diff, 6), "sigma": round(sigma, 6), "z": round(z_score, 3),
            }
        controls[f"delta_{delta:.2f}"] = {
            "grid_points": len(deltas),
            "pos_5sigma": pos_5sig,
            "neg_5sigma": neg_5sig,
            "delta_slope_vs_lnN": round(_ols_slope(xs, deltas), 6),
            "z_slope_vs_lnN": round(_ols_slope(xs, zs), 6),
            "max_n_sample": last_detail,
        }

    # M1' parity adversary test on largest sample: a*(k) = 1 + lambda(k) supported on even-Omega integers.
    n_adv = samples[-1]
    q_prod, z, eps = _params_for_weight(sieve, spec, n_adv)
    adv_num = 0.0
    adv_den = 0.0
    for k in range(2, n_adv - 1):
        if sieve.omega_big(k) % 2 == 0 and math.gcd(k, n_adv) == 1:
            w = spec.fn(sieve, n_adv, k, q_prod, z, eps)
            adv_num += 2.0 * w  # a*(k) = 2 on even Omega
            adv_den += 2.0
    adv_mean = (adv_num / adv_den) if adv_den > 0 else 0.0

    # Compare against prime mean on same N (excluding p | N).
    p_sum = 0.0
    p_cnt = 0
    for p in sieve.primes:
        if p > n_adv - 2:
            break
        if n_adv % p != 0:
            p_sum += spec.fn(sieve, n_adv, p, q_prod, z, eps)
            p_cnt += 1
    p_mean_adv = (p_sum / p_cnt) if p_cnt > 0 else 0.0

    warnings: list[str] = []
    if spec.reads_m_factorization:
        warnings.append("CIRCULAR_OR_LEAKY: reads factorization of m = N - p; cannot be used as independent sieve weight")
    if not spec.is_unit_weight:
        warnings.append("WEIGHT_CHANGED: original w=1 lower bounds (e.g. Chen) do NOT transfer; need simultaneous T_w>=L_w & B_w<=U_w<L_w")
    if total_g_loss > 0:
        warnings.append(f"ENDPOINT_LOSS: dropped Goldbach pairs at {len(lost_points)} sample(s)")

    if spec.reads_m_factorization:
        verdict = "REJECT_LEAKY"
    elif controls["delta_0.25"]["pos_5sigma"] > 0 and not spec.is_unit_weight:
        verdict = "INVESTIGATE_SIGNAL"
    else:
        verdict = "PARITY_BLIND_NO_BREAK"

    return {
        "name": spec.name,
        "description": spec.description,
        "reads_m_factorization": spec.reads_m_factorization,
        "verdict": verdict,
        "sample_b_over_t_min": round(min_ratio, 6),
        "sample_b_over_t_max": round(max_ratio, 6),
        "mod3_max_b_over_t": {str(k): round(v, 6) for k, v in mod3_max.items()},
        "total_g_loss": round(total_g_loss, 4),
        "lost_points_preview": lost_points[:5],
        "controls": controls,
        "m1_prime_blind_test": {
            "n": n_adv,
            "prime_mean_w": round(p_mean_adv, 6),
            "even_omega_adv_mean_w": round(adv_mean, 6),
            "gap_prime_minus_adv": round(p_mean_adv - adv_mean, 6),
        },
        "warnings": warnings,
        "samples": sample_rows,
    }


def run_bench(max_n: int = 200000, grid_points: int = 12, include_leaky: bool = True) -> dict:
    """Build sieve and benchmark builtin weights safely within max_n."""
    if max_n < 10008:
        raise ValueError("max_n must be >= 10008")
    sieve = SpfSieve(max_n)
    samples = [n for n in PUBLIC_SAMPLES if n <= max_n]
    if not samples:
        samples = [10008]

    # Log-spaced even grid in [10^4, min(max_n, 2*10^5)] to keep pure-Python runtime crisp.
    grid_hi = min(max_n, 200000)
    control_grid: list[int] = []
    seen: set[int] = set()
    for i in range(grid_points):
        frac = i / max(1, grid_points - 1)
        val = int(round(10000 * ((grid_hi / 10000) ** frac)))
        if val % 2 == 1:
            val += 1
        val = min(val, grid_hi if grid_hi % 2 == 0 else grid_hi - 1)
        if val >= 10000 and val not in seen:
            seen.add(val)
            control_grid.append(val)

    specs = build_builtin_weights()
    if not include_leaky:
        specs = [s for s in specs if not s.reads_m_factorization]
    results = [evaluate_weight(sieve, spec, samples, control_grid) for spec in specs]
    return {
        "max_n": max_n,
        "samples": samples,
        "control_grid_size": len(control_grid),
        "control_grid_range": [control_grid[0], control_grid[-1]] if control_grid else [],
        "note": "Finite numerical diagnostic only (research_reference), NOT an asymptotic proof.",
        "results": results,
    }


def format_bench_report(report: dict) -> str:
    lines = [
        "=== Z Parity Weight Checkup (bench) ===",
        f"Range: max_n={report['max_n']}, samples={len(report['samples'])}, "
        f"control_grid={report['control_grid_size']} points in {report['control_grid_range']}",
        "",
        f"{'Weight':<17} {'B/T range':<19} {'G_loss':>6} {'d0.15(+/-5s)':>13} {'d0.25(+/-5s)':>13} {'Verdict':<22}",
        "-" * 96,
    ]
    for r in report["results"]:
        rng = f"{r['sample_b_over_t_min']:.3f}..{r['sample_b_over_t_max']:.3f}"
        d15 = f"{r['controls']['delta_0.15']['pos_5sigma']}/{r['controls']['delta_0.15']['neg_5sigma']}"
        d25 = f"{r['controls']['delta_0.25']['pos_5sigma']}/{r['controls']['delta_0.25']['neg_5sigma']}"
        lines.append(
            f"{r['name']:<17} {rng:<19} {r['total_g_loss']:>6.1f} {d15:>13} {d25:>13} {r['verdict']:<22}"
        )
        for w in r["warnings"]:
            lines.append(f"  ! {w}")
    lines.append("")
    lines.append(report["note"])
    return "\n".join(lines)
