"""Tool 2: Cutoff z = N^alpha parity gap, F_q -> Z transfer comparison & exact dual witness.

Author: nap
Includes:
  1. Analytic gap formulas at cutoff z = N^alpha (1/3 < alpha < 1/2):
     - Large sieve U_LS(alpha) = 8 * I(alpha)
     - Chen switch + Selberg U_Chen(alpha) = 4 * J(alpha)
     - Direct level-theta sieve U_theta(alpha) and linear sieve lower bound L_theta(alpha)
     - Exact tie check: U_1(alpha) - L_1(alpha) == 0
  2. Type-II second-moment sub-band breach calculator (a, b, eta, theta)
  3. F_q[T] (Drinfeld theta=0) vs Z (Kim-Sarnak theta=7/64) spectral transfer comparator
  4. Zero-float exact Fraction parity dual witness verifier
"""

from __future__ import annotations

import math
from fractions import Fraction


def j_func(alpha: float) -> float:
    if not (0.0 < alpha < 0.5):
        raise ValueError("alpha must satisfy 0 < alpha < 0.5")
    return math.log((1.0 - alpha) / alpha)


def i_func(alpha: float) -> float:
    return j_func(alpha) + 2.0 - 1.0 / (1.0 - alpha)


def u_large_sieve(alpha: float) -> float:
    return 8.0 * i_func(alpha)


def u_chen_selberg(alpha: float) -> float:
    return 4.0 * j_func(alpha)


def l_linear_sieve(alpha: float, theta: float) -> float:
    """Leading constant L_theta(alpha) in R_alpha >= (L - o(1)) * W for 2*alpha < theta <= 1."""
    if theta <= 2.0 * alpha:
        return 0.0
    if theta > 1.0:
        raise ValueError("theta must be <= 1.0")
    return (2.0 / theta) * math.log((theta - alpha) / alpha)


def u_direct_sieve(alpha: float, theta: float) -> float:
    """Direct level-theta Selberg upper bound U_theta(alpha) = 2 * int_alpha^{1/2} dt/(t*(theta-t))."""
    if theta <= 0.5 or theta > 1.0:
        raise ValueError("theta must satisfy 0.5 < theta <= 1.0")
    return (2.0 / theta) * math.log((0.5 / (theta - 0.5)) * ((theta - alpha) / alpha))


def type2_subband_margin(a: float, b: float, eta: float, theta: float) -> dict:
    """Check whether a Type-II second-moment saving eta on [N^a, N^b) breaches the parity tie."""
    if not (1.0 / 3.0 < a < b < 0.5):
        raise ValueError("require 1/3 < a < b < 1/2")
    if not (0.0 <= eta < 1.0):
        raise ValueError("require 0 <= eta < 1")
    la = l_linear_sieve(a, theta)
    ub = u_direct_sieve(b, theta)
    band_j = j_func(a) - j_func(b)
    cost = (1.0 + eta) * band_j
    margin = la - ub - cost
    eta_star = ((la - ub) / band_j - 1.0) if band_j > 0 else float("nan")
    return {
        "a": a,
        "b": b,
        "eta": eta,
        "theta": theta,
        "L_theta_a": la,
        "U_theta_b": ub,
        "band_J": band_j,
        "subband_cost": cost,
        "net_margin": margin,
        "max_allowed_eta_star": eta_star,
        "breaches_tie": margin > 0.0,
    }


def spectral_transfer_comparison() -> dict:
    """Compare F_q[T] (Drinfeld Ramanujan theta=0) vs Z (Kim-Sarnak theta=7/64)."""
    theta_ff = 0.0
    theta_z_ks = 7.0 / 64.0
    # In K_4 / GL_2 double-cusp dispersion, an automorphic spectral exponent theta_spec
    # reduces the usable cusp saving linearly by 2*theta_spec in the exponent budget
    # (cf. Sato-Tate/Ramanujan shift from q^{l/2} to X^{1/2 + theta_spec}).
    return {
        "finite_field": {
            "ramanujan_theta": theta_ff,
            "k4_breach_wall": "5v + 2u = 3 -> 14v + 8u = 9 (and u + 6v = 3)",
            "breach_area_saved": "1/6384 (exact rational)",
            "key_enabler": "Drinfeld GL_2 Ramanujan (theta=0) + carry-free affine fibers",
        },
        "integers_z": {
            "kim_sarnak_theta": round(theta_z_ks, 6),
            "kim_sarnak_exact": "7/64",
            "effective_exponent_loss_2theta": round(2.0 * theta_z_ks, 6),
            "consequence": (
                "Even on Kuznetsov averages, single-pair GL_2 cusp bounds lose 2*theta = 7/32 = 0.21875 "
                "compared with Drinfeld theta=0; K_4 multiplicative dispersion does NOT need p-adic derivatives "
                "and remains the most promising candidate for Z exceptional-set & rough-Chen improvements."
            ),
            "note": "Structural comparison only; not a proof of any new Z exponent.",
        },
    }


def exact_parity_dual_witness() -> dict:
    """Exact zero-float Fraction proof of a finite-support parity-blind dual witness.

    Constructs signed weights on rough factor patterns with Omega in {1, 2, 3, 4}
    (each part represented in a symmetric 2-slot model: (p1), (p1,p2), (p1,p2,p3), (p1,p2,p3,p4))
    and verifies with pure Fractions that:
      - Total mass on odd-Omega (1, 3) equals total mass on even-Omega (2, 4);
      - Every linear-sieve constraint depending only on subsets of mass <= 1/2
        (here modelled by degree-0 total mass and degree-1 single-factor marginal sums)
        is identically zero against the signed difference Delta = w_odd - w_even;
      - Yet Delta puts positive weight +2 on the pure prime-prime corner (p1, p1).
    This concretely demonstrates why parity-blind linear constraints cannot force
    the prime-prime coefficient strictly above zero.
    """
    # Discrete symmetric 4-level binomial witness using exact Fractions:
    # For k = 1..4 prime factors, sign (-1)^k * C(4, k) annihilates ALL moments sum k^r for r = 0,1,2,3.
    # For the 1-slot Omega in {0,1,2,3,4} toy sieve (shifted by 1 to Omega in {1..4}),
    # use the classical alternating parity measure on {0,1,2,3,4}:
    #   m_k = (-1)^k * C(4, k)  => m_0=+1, m_1=-4, m_2=+6, m_3=-4, m_4=+1.
    # In the rough Goldbach pair model, restrict to strictly positive integers with Omega in {1,2,3,4}
    # via the two-point convolution kernel Delta(u, v) = phi(u) * phi(v), where
    #   phi(1) = +1, phi(2) = -2, phi(3) = +1   (on parts in [0.25, 0.5], mass-1/2 moments 0,1 vanish!).
    phi = {1: Fraction(1), 2: Fraction(-2), 3: Fraction(1)}
    # Check 0th and 1st moment vanishing on phi:
    m0 = sum(phi.values())
    m1 = sum(Fraction(k) * v for k, v in phi.items())
    # Symmetrized pair witness Delta(i, j) = phi(i) * phi(j) + phi(j) * phi(i) = 2 * phi(i) * phi(j).
    pair_witness = {(i, j): Fraction(2) * phi[i] * phi[j] for i in phi for j in phi}
    # Prime-prime corner (1, 1) is strictly nonzero:
    prime_prime = pair_witness[(1, 1)]
    # All marginal sums (representing constraints fixing one side) vanish identically:
    marginals_left = {i: sum(pair_witness[(i, j)] for j in phi) for i in phi}
    marginals_right = {j: sum(pair_witness[(i, j)] for i in phi) for j in phi}
    # Total parity-weighted sum vanishes identically:
    total_mass = sum(pair_witness.values())
    # Positive (even-Omega sum) and negative (odd-Omega sum) components balance identically:
    pos_mass = sum(v for v in pair_witness.values() if v > 0)
    neg_mass = sum(-v for v in pair_witness.values() if v < 0)
    # 2x2 non-negative zero-prime vs twin-positive measures with identical marginals:
    m_zero = {(1, 1): Fraction(0), (1, 2): Fraction(1), (2, 1): Fraction(1), (2, 2): Fraction(0)}
    m_twin = {(1, 1): Fraction(1), (1, 2): Fraction(0), (2, 1): Fraction(0), (2, 2): Fraction(1)}
    left_match = all(
        sum(m_zero[(i, j)] for j in (1, 2)) == sum(m_twin[(i, j)] for j in (1, 2))
        for i in (1, 2)
    )
    right_match = all(
        sum(m_zero[(i, j)] for i in (1, 2)) == sum(m_twin[(i, j)] for i in (1, 2))
        for j in (1, 2)
    )
    ok = (
        m0 == 0
        and m1 == 0
        and prime_prime == Fraction(2)
        and total_mass == 0
        and pos_mass == neg_mass == Fraction(16)
        and all(v == 0 for v in marginals_left.values())
        and all(v == 0 for v in marginals_right.values())
        and left_match
        and right_match
        and m_zero[(1, 1)] == 0
        and m_twin[(1, 1)] == 1
    )
    return {
        "ok": ok,
        "arithmetic": "exact fractions.Fraction (zero float)",
        "phi_moments_zero": {"m0": str(m0), "m1": str(m1)},
        "pair_witness_prime_prime": str(prime_prime),
        "pair_witness_total": str(total_mass),
        "pos_even_vs_neg_odd_mass": [str(pos_mass), str(neg_mass)],
        "zero_prime_vs_twin_positive_identical_marginals": left_match and right_match,
        "m_zero_prime_prime": str(m_zero[(1, 1)]),
        "m_twin_prime_prime": str(m_twin[(1, 1)]),
    }


def run_gap_analysis(alpha: float = 0.49, theta: float = 0.999, band_b: float = 0.495, eta: float = 0.5) -> dict:
    if not (1.0 / 3.0 < alpha < 0.5):
        raise ValueError("alpha must satisfy 1/3 < alpha < 1/2")
    j_val = j_func(alpha)
    i_val = i_func(alpha)
    u_ls = u_large_sieve(alpha)
    u_chen = u_chen_selberg(alpha)
    l_bv = l_linear_sieve(alpha, 0.5)
    u_eh = u_direct_sieve(alpha, 1.0)
    l_eh = l_linear_sieve(alpha, 1.0)
    tie_diff = u_eh - l_eh
    grid_rows = []
    for a in (0.35, 0.40, 0.45, 0.48, 0.49, 0.495):
        ja = j_func(a)
        ue = u_direct_sieve(a, 1.0)
        le = l_linear_sieve(a, 1.0)
        grid_rows.append({
            "alpha": a,
            "J": round(ja, 6),
            "U_LS": round(u_large_sieve(a), 6),
            "U_Chen_Selberg": round(4.0 * ja, 6),
            "L_EH": round(le, 6),
            "U_EH": round(ue, 6),
            "EH_gap_U_minus_L": round(ue - le, 12),
        })
    subband = type2_subband_margin(alpha, band_b, eta, theta)
    witness = exact_parity_dual_witness()
    spec_cmp = spectral_transfer_comparison()
    return {
        "alpha": alpha,
        "J_alpha": round(j_val, 8),
        "I_alpha": round(i_val, 8),
        "U_LS_8I": round(u_ls, 8),
        "U_Chen_Selberg_4J": round(u_chen, 8),
        "improvement_ratio_LS_to_Chen": round(u_ls / u_chen, 4),
        "L_BV_theta_half": round(l_bv, 8),
        "EH_theta_1_U": round(u_eh, 8),
        "EH_theta_1_L": round(l_eh, 8),
        "EH_exact_tie_diff": tie_diff,
        "subband_breach_check": subband,
        "alpha_grid": grid_rows,
        "spectral_transfer": spec_cmp,
        "parity_dual_witness": witness,
    }


def format_gap_report(data: dict) -> str:
    sb = data["subband_breach_check"]
    w = data["parity_dual_witness"]
    st = data["spectral_transfer"]
    lines = [
        f"=== Cutoff Parity Gap & F_q->Z Transfer Engine (alpha={data['alpha']}) ===",
        f"Unconditional E/W upper bounds:  U_LS = 8I = {data['U_LS_8I']:.6f}  |  U_Chen = 4J = {data['U_Chen_Selberg_4J']:.6f} "
        f"({data['improvement_ratio_LS_to_Chen']:.2f}x tighter)",
        f"BV (theta=0.5) lower bound on R/W: L = {data['L_BV_theta_half']:.6f}  => unconditional gap = {data['U_Chen_Selberg_4J']:.6f} (need R >= 4J*W)",
        f"EH (theta=1.0) exact tie check:    U_1 = {data['EH_theta_1_U']:.6f}, L_1 = {data['EH_theta_1_L']:.6f}, U_1 - L_1 = {data['EH_exact_tie_diff']:.2e}",
        "",
        f"Type-II sub-band test (a={sb['a']}, b={sb['b']}, eta={sb['eta']}, theta={sb['theta']}):",
        f"  L(a)={sb['L_theta_a']:.6f}, U(b)={sb['U_theta_b']:.6f}, (1+eta)dJ={sb['subband_cost']:.6f}, "
        f"net_margin={sb['net_margin']:.6f}  [{'BREACHES_TIE' if sb['breaches_tie'] else 'INSUFFICIENT'}]",
        f"  max allowed eta* to stay positive: {sb['max_allowed_eta_star']:.6f}",
        "",
        f"{'alpha':<7} {'U_LS(8I)':>10} {'U_Chen(4J)':>12} {'L_EH':>10} {'U_EH':>10} {'U_EH-L_EH':>12}",
        "-" * 66,
    ]
    for row in data["alpha_grid"]:
        lines.append(
            f"{row['alpha']:<7.3f} {row['U_LS']:>10.5f} {row['U_Chen_Selberg']:>12.5f} "
            f"{row['L_EH']:>10.5f} {row['U_EH']:>10.5f} {row['EH_gap_U_minus_L']:>12.2e}"
        )
    lines.extend([
        "",
        "F_q[T] vs Z Spectral Transfer:",
        f"  F_q[T]: theta_Ram = {st['finite_field']['ramanujan_theta']} | {st['finite_field']['k4_breach_wall']}",
        f"  Z:      theta_KS  = {st['integers_z']['kim_sarnak_exact']} ({st['integers_z']['kim_sarnak_theta']}) "
        f"| single-pair exponent loss 2*theta = {st['integers_z']['effective_exponent_loss_2theta']}",
        "",
        f"Exact Zero-Float Parity Dual Witness: {'PASS' if w['ok'] else 'FAIL'} "
        f"(Delta(p,p)={w['pair_witness_prime_prime']}, total={w['pair_witness_total']}, "
        f"M_zero vs M_twin identical marginals={w['zero_prime_vs_twin_positive_identical_marginals']})",
    ])
    return "\n".join(lines)
