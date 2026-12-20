"""Unit tests for z_parity_kit v2.0 modules against brute-force references.

Author: nap
"""

from __future__ import annotations

import cmath
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from z_parity_kit import __version__  # noqa: E402
from z_parity_kit.adversary_suite import (  # noqa: E402
    bilin_chi_lambda,
    check_factorization_leakage,
    even_omega_mask,
    f2_liouville,
    random_phase_control,
)
from z_parity_kit.fast_arith import (  # noqa: E402
    FastArithTable,
    gaussian_norm,
    gaussian_primes_in_box,
    is_gaussian_prime,
    is_prime_fast,
    r4_exact,
    segmented_primes,
)
from z_parity_kit.ramanujan_spectral import (  # noqa: E402
    build_bilinear_matrix,
    maj_q,
    mp_bulk_edge,
    normalized_rayleigh_quotient,
    orthogonalize_matrix,
    power_iter_op_norm,
    ramanujan_sum,
    schatten_s4_bruteforce,
    schatten_s4_gram,
)


def _bf_factor(n: int) -> dict[int, int]:
    out: dict[int, int] = {}
    x = n
    d = 2
    while d * d <= x:
        while x % d == 0:
            out[d] = out.get(d, 0) + 1
            x //= d
        d += 1
    if x > 1:
        out[x] = out.get(x, 0) + 1
    return out


def _bf_r4(n: int) -> int:
    """Brute-force count of integer tuples (a, b, c, d) with a^2+b^2+c^2+d^2 = n."""
    r = math.isqrt(n)
    cnt = 0
    for a in range(-r, r + 1):
        ra = n - a * a
        rb_max = math.isqrt(ra)
        for b in range(-rb_max, rb_max + 1):
            rab = ra - b * b
            rc_max = math.isqrt(rab)
            for c in range(-rc_max, rc_max + 1):
                rem = rab - c * c
                d = math.isqrt(rem)
                if d * d == rem:
                    cnt += 1 if d == 0 else 2
    return cnt


def _bf_ramanujan_sum(q: int, n: int) -> int:
    total = 0j
    for a in range(1, q + 1):
        if math.gcd(a, q) == 1:
            total += cmath.exp(2j * math.pi * a * n / q)
    assert abs(total.imag) < 1e-9
    return round(total.real)


class TestFastArith(unittest.TestCase):
    def test_version_bumped(self) -> None:
        self.assertEqual(__version__, "2.0.0")

    def test_segmented_primes_matches_trial(self) -> None:
        got = segmented_primes(2000, segment_size=128)
        exp = [n for n in range(2, 2001) if is_prime_fast(n)]
        self.assertEqual(got, exp)
        self.assertEqual(segmented_primes(1), [])
        self.assertEqual(segmented_primes(2), [2])

    def test_multiplicative_functions_match_bruteforce(self) -> None:
        tbl = FastArithTable(500)
        self.assertEqual(tbl.primes, segmented_primes(500))
        for n in range(1, 301):
            fac = _bf_factor(n)
            # mu
            if any(e >= 2 for e in fac.values()):
                mu_exp = 0
            else:
                mu_exp = -1 if (len(fac) % 2) else 1
            self.assertEqual(tbl.mu(n), mu_exp)
            # omega & Omega
            om_exp = len(fac)
            big_exp = sum(fac.values())
            self.assertEqual(tbl.omega(n), om_exp)
            self.assertEqual(tbl.omega_big(n), big_exp)
            # lambda
            self.assertEqual(tbl.liouville(n), -1 if (big_exp % 2) else 1)
            # Lambda
            lam_exp = math.log(next(iter(fac))) if len(fac) == 1 else 0.0
            self.assertAlmostEqual(tbl.von_mangoldt(n), lam_exp, places=14)
            # phi
            phi_exp = sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)
            self.assertEqual(tbl.phi(n), phi_exp)
            # tau
            tau_exp = sum(1 for d in range(1, n + 1) if n % d == 0)
            self.assertEqual(tbl.tau(n), tau_exp)

    def test_singular_series_consistency(self) -> None:
        tbl = FastArithTable(200)
        for n in (6, 30, 210, 100):
            c_n = tbl.singular_series(n, include_factor_two=False)
            s_n = tbl.singular_series(n, include_factor_two=True)
            self.assertAlmostEqual(s_n, 2.0 * c_n, places=14)
        # S(6) / S(4) == (3-1)/(3-2) == 2.0
        self.assertAlmostEqual(tbl.singular_series(6) / tbl.singular_series(4), 2.0, places=14)
        # S(30) / S(6) == (5-1)/(5-2) == 4/3
        self.assertAlmostEqual(tbl.singular_series(30) / tbl.singular_series(6), 4.0 / 3.0, places=14)

    def test_r4_matches_bruteforce_tuples(self) -> None:
        tbl = FastArithTable(200)
        for n in range(0, 60):
            self.assertEqual(r4_exact(n, tbl), _bf_r4(n), msg=f"n={n}")
            self.assertEqual(r4_exact(n, None), tbl.r4(n))

    def test_gaussian_primes(self) -> None:
        self.assertFalse(is_gaussian_prime(0, 0))
        self.assertFalse(is_gaussian_prime(1, 0))
        self.assertTrue(is_gaussian_prime(1, 1))
        self.assertEqual(gaussian_norm(1, 1), 2)
        self.assertTrue(is_gaussian_prime(3, 0))
        self.assertTrue(is_gaussian_prime(0, -7))
        self.assertFalse(is_gaussian_prime(5, 0))  # 5 = (2+i)(2-i)
        self.assertTrue(is_gaussian_prime(2, 1))
        box = gaussian_primes_in_box(5, first_quadrant_only=True)
        self.assertIn((1, 1), box)
        self.assertIn((3, 0), box)
        self.assertIn((2, 1), box)
        self.assertNotIn((5, 0), box)


class TestRamanujanSpectral(unittest.TestCase):
    def test_ramanujan_sum_matches_complex_exponential(self) -> None:
        tbl = FastArithTable(100)
        for q in range(1, 25):
            for n in range(0, 25):
                exp = _bf_ramanujan_sum(q, n)
                self.assertEqual(ramanujan_sum(q, n, tbl), exp, msg=f"q={q}, n={n}")
                self.assertEqual(ramanujan_sum(q, n, None), exp, msg=f"q={q}, n={n}")

    def test_maj_q_matches_direct_and_sees_negative(self) -> None:
        tbl = FastArithTable(2000)
        # Direct check at n=1, Q=30, coprime_to=6:
        for n in (1, 5, 7, 11, 13, 35, 77):
            direct = sum(
                (tbl.mu(q) / tbl.phi(q)) * _bf_ramanujan_sum(q, n)
                for q in range(1, 31)
                if math.gcd(q, 6) == 1
            )
            self.assertAlmostEqual(maj_q(n, 30, tbl, coprime_to=6), direct, places=12)
            self.assertAlmostEqual(maj_q(n, 30, None, coprime_to=6), direct, places=12)
        # Known phenomenon: maj_30(m) is negative on ~14.85% of (m, 6)=1
        neg = sum(1 for m in range(1, 1000) if math.gcd(m, 6) == 1 and maj_q(m, 30, tbl, 6) < 0)
        self.assertGreater(neg, 20)

    def test_orthogonalize_and_build_bilinear(self) -> None:
        raw = [[1.0, 2.0, 3.0], [4.0, 10.0, 1.0]]
        ctr = orthogonalize_matrix(raw, center_rows=True, center_cols=True)
        for row in ctr:
            self.assertAlmostEqual(sum(row), 0.0, places=12)
        for j in range(3):
            self.assertAlmostEqual(sum(ctr[i][j] for i in range(2)), 0.0, places=12)

        tbl = FastArithTable(1000)
        rows = [5, 7, 11]
        cols = [5, 7, 11, 13]
        mat = build_bilinear_matrix(
            rows, cols, 210,
            weight_fn=lambda u, v, rem: tbl.von_mangoldt(rem),
            q0=30, scale=1.0, table=tbl, coprime_to=6,
            center_rows=True, center_cols=True,
        )
        self.assertEqual(len(mat), 3)
        self.assertEqual(len(mat[0]), 4)
        for row in mat:
            self.assertAlmostEqual(sum(row), 0.0, places=12)

    def test_schatten_s4_gram_matches_4loop_both_shapes(self) -> None:
        k_wide = [[1.0, -2.0, 0.5, 3.0], [0.25, 1.5, -1.0, 2.0]]
        k_tall = [list(col) for col in zip(*k_wide)]
        for mat in (k_wide, k_tall):
            got = schatten_s4_gram(mat)
            exp = schatten_s4_bruteforce(mat)
            self.assertAlmostEqual(got, exp, places=11)

    def test_power_iter_op_norm_and_rayleigh(self) -> None:
        # Rank-1 outer product u * v^T has exact spectral norm ||u||_2 * ||v||_2 = 5 * 5 = 25.
        u = [3.0, 4.0]
        v = [0.0, 3.0, 4.0]
        rank1 = [[ui * vj for vj in v] for ui in u]
        self.assertAlmostEqual(power_iter_op_norm(rank1), 25.0, places=8)
        self.assertAlmostEqual(normalized_rayleigh_quotient(rank1, u, v), 25.0, places=12)
        self.assertAlmostEqual(normalized_rayleigh_quotient(rank1, [-x for x in u], v, absolute=False), -25.0, places=12)
        # Diagonal matrix spectral norm == max |diag|
        diag = [[2.0, 0.0, 0.0], [0.0, -7.5, 0.0], [0.0, 0.0, 4.0]]
        self.assertAlmostEqual(power_iter_op_norm(diag), 7.5, places=8)
        self.assertAlmostEqual(mp_bulk_edge(4, 9, sigma=2.0), 10.0, places=12)


class TestAdversarySuite(unittest.TestCase):
    def test_adversaries_exact_properties(self) -> None:
        tbl = FastArithTable(500)
        n_target = 210
        # f2_liouville vanishes at every prime p = N - m
        for p in tbl.primes:
            if p >= n_target:
                break
            m = n_target - p
            self.assertEqual(f2_liouville(n_target, m, tbl), 0.0)
        # At m=4 (2^2), N-m=206=2*103 (Omega=2 => lambda=+1), f2 = 2 * log(2)
        self.assertAlmostEqual(f2_liouville(210, 4, tbl), 2.0 * math.log(2.0), places=14)

        # even_omega_mask is 0 on all primes and 2 on all semiprimes
        for p in tbl.primes[:30]:
            self.assertEqual(even_omega_mask(p, tbl), 0.0)
        for s in (4, 6, 9, 10, 14, 15, 25):
            self.assertEqual(even_omega_mask(s, tbl), 2.0)

        # bilin_chi_lambda equals 2 when Omega(u)+Omega(v) even, 0 when odd
        self.assertEqual(bilin_chi_lambda(3, 5, tbl), 2.0)
        self.assertEqual(bilin_chi_lambda(3, 6, tbl), 0.0)
        self.assertEqual(bilin_chi_lambda(3, 5, tbl, chi_fn=lambda x: -1.0 if x == 3 else 1.0), 0.0)

        # random_phase_control is deterministic and takes values in {+scale, -scale}
        idx = list(range(10, 60))
        c1 = random_phase_control(idx, seed=7, scale=3.0)
        c2 = random_phase_control(idx, seed=7, scale=3.0)
        c3 = random_phase_control(idx, seed=8, scale=3.0)
        self.assertEqual(c1, c2)
        self.assertNotEqual(c1, c3)
        self.assertTrue(all(v in (-3.0, 3.0) for v in c1.values()))

    def test_leakage_detector_flags_leaky_and_passes_clean(self) -> None:
        tbl = FastArithTable(3000)

        def clean_mod6(n_val: int, p_val: int) -> float:
            return 1.0 if (p_val % 6 in (1, 5)) else 0.0

        def leaky_m_prime(n_val: int, p_val: int) -> float:
            return 1.0 if tbl.is_prime(n_val - p_val) else 0.0

        def leaky_m_liouville(n_val: int, p_val: int) -> float:
            return float(1 + tbl.liouville(n_val - p_val))

        r_clean = check_factorization_leakage(clean_mod6, 2000, tbl, q_modulus=6, max_probe=1800)
        self.assertFalse(r_clean["leaked"])
        self.assertEqual(r_clean["risk_level"], "CLEAN_CONGRUENCE")

        r_lp = check_factorization_leakage(leaky_m_prime, 2000, tbl, q_modulus=210, max_probe=1800)
        self.assertTrue(r_lp["leaked"])
        self.assertEqual(r_lp["risk_level"], "HIGH_LEAK")

        r_ll = check_factorization_leakage(leaky_m_liouville, 2000, tbl, q_modulus=210, max_probe=1800)
        self.assertTrue(r_ll["leaked"])
        self.assertEqual(r_ll["risk_level"], "HIGH_LEAK")


if __name__ == "__main__":
    unittest.main()
