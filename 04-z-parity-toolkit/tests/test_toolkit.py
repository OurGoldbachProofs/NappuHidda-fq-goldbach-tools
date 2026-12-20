"""Unit tests for NappuHidda-z-parity-toolkit.

Author: nap
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from z_parity_kit.cutoff_gap_engine import (  # noqa: E402
    exact_parity_dual_witness,
    l_linear_sieve,
    run_gap_analysis,
    type2_subband_margin,
    u_direct_sieve,
)
from z_parity_kit.fq_to_z_diagnostics import run_transfer_diagnostics  # noqa: E402
from z_parity_kit.sieve_core import (  # noqa: E402
    SpfSieve,
    is_prime_trial,
    least_prime_factor_trial,
    omega_trial,
)
from z_parity_kit.weight_bench import run_bench  # noqa: E402


class TestToolkit(unittest.TestCase):
    def test_sieve_core_matches_trial_division(self) -> None:
        sieve = SpfSieve(300)
        for n in range(2, 200):
            self.assertEqual(sieve.is_prime(n), is_prime_trial(n))
            self.assertEqual(sieve.omega_big(n), omega_trial(n))
            self.assertEqual(sieve.spf[n], least_prime_factor_trial(n))

        alpha = Fraction(49, 100)
        for n in range(4, 200, 2):
            got = sieve.reflected_cutoff_counts(n, alpha)
            g = b = e_a = r_a = 0
            for p in range(2, n - 1):
                if not is_prime_trial(p):
                    continue
                m = n - p
                om = omega_trial(m)
                rough = (least_prime_factor_trial(m) ** 100) >= (n ** 49)
                if om == 1:
                    g += 1
                    r_a += int(rough)
                elif om == 2:
                    b += 1
                    if rough:
                        e_a += 1
                        r_a += 1
                elif rough:
                    r_a += 1
            self.assertEqual(got.t, g + b)
            self.assertEqual(got.b, b)
            self.assertEqual(got.g, g)
            self.assertEqual(got.d_alpha, b - e_a)
            self.assertEqual(got.e_alpha, e_a)
            self.assertEqual(got.r_alpha, r_a)

    def test_eh_exact_tie_and_subband_breach(self) -> None:
        for a in (0.35, 0.40, 0.45, 0.48, 0.49, 0.495):
            self.assertAlmostEqual(u_direct_sieve(a, 1.0) - l_linear_sieve(a, 1.0), 0.0, places=14)
        sb = type2_subband_margin(0.49, 0.495, 0.5, 0.999)
        self.assertTrue(sb["breaches_tie"])
        self.assertGreater(sb["net_margin"], 0.006)

    def test_exact_parity_dual_witness(self) -> None:
        w = exact_parity_dual_witness()
        self.assertTrue(w["ok"])
        self.assertEqual(w["pair_witness_prime_prime"], "2")
        self.assertEqual(w["pair_witness_total"], "0")
        self.assertTrue(w["zero_prime_vs_twin_positive_identical_marginals"])

    def test_bench_endpoint_fix_and_leak_detection(self) -> None:
        rep = run_bench(max_n=10012, grid_points=2, include_leaky=True)
        by_name = {r["name"]: r for r in rep["results"]}
        # N=10010 loses m=3, N=10012 loses m=3 and m=5 under mod210 without endpoint preservation.
        self.assertEqual(by_name["mod210"]["total_g_loss"], 3.0)
        self.assertEqual(by_name["mod210_endpoint"]["total_g_loss"], 0.0)
        self.assertEqual(by_name["c5_mu_z"]["total_g_loss"], 0.0)
        self.assertEqual(by_name["leaky_lambda_m"]["verdict"], "REJECT_LEAKY")
        self.assertEqual(by_name["richert_m"]["verdict"], "REJECT_LEAKY")

    def test_transfer_diagnostics(self) -> None:
        data = run_transfer_diagnostics()
        self.assertEqual(len(data["probes"]), 4)
        by_id = {p["probe"]: p for p in data["probes"]}
        self.assertTrue(by_id["1_carry_vs_linear_fiber"]["f3_all_fibers_identical"])
        self.assertEqual(by_id["2_frobenius_derivative_decoupling"]["f3_rate"], 1.0)
        self.assertTrue(by_id["3_kloosterman_complete_vs_incomplete"]["transferable"])
        self.assertFalse(by_id["4_squarefree_moduli_vs_m1_prime"]["transferable"])

    def test_cli_subcommands_exit_zero(self) -> None:
        for args in (
            ["selftest"],
            ["gap", "--alpha", "0.49"],
            ["transfer"],
            ["bench", "--max-n", "10012", "--grid-points", "2"],
        ):
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "z_parity_kit", *args],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"args={args} stderr={proc.stderr}")


if __name__ == "__main__":
    unittest.main()
