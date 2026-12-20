"""Command-line interface for NappuHidda-z-parity-toolkit.

Author: nap
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction

from .adversary_suite import check_factorization_leakage, even_omega_mask, f2_liouville
from .cutoff_gap_engine import exact_parity_dual_witness, format_gap_report, run_gap_analysis
from .fast_arith import FastArithTable, r4_exact
from .fq_to_z_diagnostics import format_transfer_report, run_transfer_diagnostics
from .ramanujan_spectral import ramanujan_sum, schatten_s4_bruteforce, schatten_s4_gram
from .sieve_core import SpfSieve, is_prime_trial, least_prime_factor_trial, omega_trial
from .weight_bench import format_bench_report, run_bench


def _run_selftest() -> int:
    checks: list[tuple[str, bool, str]] = []

    # 1. Independent brute-force check on reflected cutoff counts for small even N
    sieve = SpfSieve(400)
    alpha = Fraction(49, 100)
    mismatch = 0
    for n in range(4, 300, 2):
        got = sieve.reflected_cutoff_counts(n, alpha)
        g = b = d_a = e_a = r_a = 0
        for p in range(2, n - 1):
            if not is_prime_trial(p):
                continue
            m = n - p
            om = omega_trial(m)
            lpf = least_prime_factor_trial(m)
            rough = (lpf ** alpha.denominator) >= (n ** alpha.numerator)
            if om == 1:
                g += 1
                if rough:
                    r_a += 1
            elif om == 2:
                b += 1
                if rough:
                    e_a += 1
                    r_a += 1
            elif rough:
                r_a += 1
        d_a = b - e_a
        if (got.t, got.b, got.g, got.d_alpha, got.e_alpha, got.r_alpha) != (g + b, b, g, d_a, e_a, r_a):
            mismatch += 1
    checks.append(("sieve_core_vs_trial_division", mismatch == 0, f"mismatches={mismatch}"))

    # 2. Exact EH tie U_1 - L_1 == 0
    g_data = run_gap_analysis(0.49, 0.999, 0.495, 0.5)
    checks.append(("eh_exact_tie_zero", abs(g_data["EH_exact_tie_diff"]) < 1e-15, f"diff={g_data['EH_exact_tie_diff']:.2e}"))

    # 3. Zero-float Fraction parity dual witness
    w = exact_parity_dual_witness()
    checks.append(("exact_fraction_parity_witness", bool(w["ok"]), f"Delta(p,p)={w['pair_witness_prime_prime']}"))

    # 4. Endpoint preservation check on known Q=210 lossy point N=10012
    b_res = run_bench(max_n=10012, grid_points=2, include_leaky=True)
    by_name = {r["name"]: r for r in b_res["results"]}
    checks.append((
        "mod210_loses_endpoints_and_fix_restores_G",
        by_name["mod210"]["total_g_loss"] > 0 and by_name["mod210_endpoint"]["total_g_loss"] == 0,
        f"mod210_loss={by_name['mod210']['total_g_loss']} fixed_loss={by_name['mod210_endpoint']['total_g_loss']}",
    ))
    checks.append((
        "leaky_weights_flagged_rejected",
        by_name["leaky_lambda_m"]["verdict"] == "REJECT_LEAKY" and by_name["richert_m"]["verdict"] == "REJECT_LEAKY",
        "flagged circular/leaky weights",
    ))

    # 5. Transfer diagnostics sanity
    t_res = run_transfer_diagnostics()
    checks.append((
        "transfer_probes_complete",
        len(t_res["probes"]) == 4 and t_res["verdict_counts"]["transferable"] >= 1,
        f"counts={t_res['verdict_counts']}",
    ))

    # 6. v2.0 modules sanity (fast_arith, ramanujan_spectral, adversary_suite)
    tbl = FastArithTable(500)
    k_small = [[1.0, -2.0, 0.5], [0.25, 3.0, -1.0]]
    s4_diff = abs(schatten_s4_gram(k_small) - schatten_s4_bruteforce(k_small))
    v2_ok = (
        tbl.mu(30) == -1
        and tbl.phi(12) == 4
        and r4_exact(5, tbl) == 48
        and ramanujan_sum(6, 3, tbl) == -2
        and s4_diff < 1e-12
        and f2_liouville(30, 7, tbl) == 0.0
        and even_omega_mask(7, tbl) == 0.0
        and check_factorization_leakage(lambda n, p: float(tbl.liouville(n - p)), 400, tbl, max_probe=350)["leaked"]
    )
    checks.append(("v2_modules_sanity", v2_ok, f"s4_diff={s4_diff:.2e}"))

    all_ok = True
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="z_parity_kit",
        description="Community F_q -> Z transfer diagnostics and integer parity toolkit.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("bench", help="Run anti-self-deception weight & parity-control benchmark")
    pb.add_argument("--max-n", type=int, default=200000)
    pb.add_argument("--grid-points", type=int, default=12)
    pb.add_argument("--no-leaky", action="store_true")
    pb.add_argument("--json", action="store_true")

    pg = sub.add_parser("gap", help="Compute cutoff z=N^alpha parity gap & F_q->Z transfer table")
    pg.add_argument("--alpha", type=float, default=0.49)
    pg.add_argument("--theta", type=float, default=0.999)
    pg.add_argument("--band-b", type=float, default=0.495)
    pg.add_argument("--eta", type=float, default=0.5)
    pg.add_argument("--json", action="store_true")

    pt = sub.add_parser("transfer", help="Run 4-probe F_q[T] -> Z transferability falsifier")
    pt.add_argument("--json", action="store_true")

    sub.add_parser("selftest", help="Run internal self-tests including brute-force verification")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "selftest":
        return _run_selftest()
    if args.cmd == "bench":
        data = run_bench(max_n=args.max_n, grid_points=args.grid_points, include_leaky=not args.no_leaky)
        print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else format_bench_report(data))
        return 0
    if args.cmd == "gap":
        data = run_gap_analysis(alpha=args.alpha, theta=args.theta, band_b=args.band_b, eta=args.eta)
        print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else format_gap_report(data))
        return 0
    if args.cmd == "transfer":
        data = run_transfer_diagnostics()
        print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else format_transfer_report(data))
        return 0
    print(f"Unknown command: {args.cmd}", file=sys.stderr)
    return 2
